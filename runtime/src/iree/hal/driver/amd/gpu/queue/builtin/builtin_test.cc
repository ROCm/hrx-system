// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/builtin.h"

#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>

#include "iree/hal/driver/amd/gpu/queue/aql/materialize.h"
#include "iree/hal/driver/amd/gpu/queue/blit.h"
#include "iree/hal/driver/amd/gpu/queue/builtin/image.h"
#include "iree/hal/driver/amd/gpu/queue/builtin/images.h"
#include "iree/hal/driver/amd/gpu/queue/control_program.h"
#include "iree/hal/driver/amd/gpu/queue/fixup.h"
#include "iree/hal/driver/amd/gpu/queue/grid.h"
#include "iree/hal/driver/amd/gpu/queue/isa.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

// Compare each scalar in launch order to its actual host field. Padding is
// part of the segment size but never a kernel argument.
struct Argument {
  // Byte offset from the start of the native argument block.
  size_t offset;
  // Width of this launch argument in bytes.
  size_t size;
};

using Blit = iree_hal_amd_gpu_blit_arguments_t;
using Fixup = iree_hal_amd_gpu_fixup_arguments_t;
using Materialize = iree_hal_amd_gpu_aql_materialize_arguments_t;
using Profile = iree_hal_amd_gpu_aql_materialize_profile_arguments_t;
using Indirect = iree_hal_amd_gpu_aql_indirect_arguments_t;
using Control = iree_hal_amd_gpu_control_program_arguments_t;
using Grid = iree_hal_amd_gpu_pm4_grid_arguments_t;

#define FIELD(type, field) {offsetof(type, field), sizeof(type::field)}
constexpr Argument kBlit[] = {FIELD(Blit, source),
                              FIELD(Blit, target),
                              FIELD(Blit, length),
                              FIELD(Blit, pattern),
                              FIELD(Blit, fill),
                              FIELD(Blit, source_row_stride),
                              FIELD(Blit, source_slice_stride),
                              FIELD(Blit, target_row_stride),
                              FIELD(Blit, target_slice_stride),
                              FIELD(Blit, row_count),
                              FIELD(Blit, slice_count),
                              FIELD(Blit, groups_y),
                              FIELD(Blit, groups_z)};
constexpr Argument kFixup[] = {FIELD(Fixup, entries), FIELD(Fixup, values),
                               FIELD(Fixup, target), FIELD(Fixup, entry_count)};
static_assert(offsetof(Profile, materialize) == 0);
constexpr Argument kProfile[] = {
    FIELD(Materialize, ring),         FIELD(Materialize, packets),
    FIELD(Materialize, ring_address), FIELD(Materialize, packet_address),
    FIELD(Materialize, ring_mask),    FIELD(Materialize, first),
    FIELD(Materialize, packet_count), FIELD(Profile, signals),
    FIELD(Profile, signal_address)};
constexpr auto kMaterialize =
    std::span(kProfile).first(std::size(kProfile) - 2);
constexpr Argument kIndirect[] = {FIELD(Indirect, packet),
                                  FIELD(Indirect, counts),
                                  FIELD(Indirect, arguments),
                                  FIELD(Indirect, grid_sync),
                                  FIELD(Indirect, header),
                                  FIELD(Indirect, workgroup_size[0]),
                                  FIELD(Indirect, workgroup_size[1]),
                                  FIELD(Indirect, workgroup_size[2]),
                                  FIELD(Indirect, count_destinations[0]),
                                  FIELD(Indirect, count_destinations[1]),
                                  FIELD(Indirect, count_destinations[2])};
constexpr Argument kControl[] = {FIELD(Control, target), FIELD(Control, value),
                                 FIELD(Control, mask), FIELD(Control, opcode)};
constexpr Argument kGrid[] = {FIELD(Grid, rows), FIELD(Grid, arguments),
                              FIELD(Grid, packets)};
#undef FIELD

struct KernelABI {
  // Export name in the linked AMDHSA image.
  const char* name;
  // Corresponding placement input in the native queue program set.
  iree_hal_amd_gpu_builtin_t iree_hal_amd_gpu_builtin_set_t::* member;
  // Native kernarg extent, including trailing padding.
  size_t byte_length;
  // Host fields in the order consumed by the kernel.
  std::span<const Argument> arguments;
  // Required workgroup width. All builtins are one-dimensional.
  uint32_t width;
};

#define QUEUE_EXPORT(name, type, width) \
  {#name, &iree_hal_amd_gpu_builtin_set_t::name, sizeof(type), k##type, width}
constexpr KernelABI kKernels[] = {
    QUEUE_EXPORT(blit, Blit, 64),
    QUEUE_EXPORT(apply_fixups, Fixup, 64),
    QUEUE_EXPORT(materialize, Materialize, 1024),
    QUEUE_EXPORT(patch_indirect, Indirect, 1),
    QUEUE_EXPORT(materialize_profile, Profile, 1024),
    QUEUE_EXPORT(control_device_32, Control, 1),
    QUEUE_EXPORT(control_device_64, Control, 1),
    QUEUE_EXPORT(control_system_32, Control, 1),
    QUEUE_EXPORT(control_system_64, Control, 1),
    QUEUE_EXPORT(prepare_grids, Grid, 3),
};
#undef QUEUE_EXPORT

// AQL carries the shared entries. The separate PM4 image adds one writer.
constexpr size_t kGridIndex = std::size(kKernels) - 1;
static_assert(kKernels[kGridIndex].member ==
              &iree_hal_amd_gpu_builtin_set_t::prepare_grids);

void CheckABI(const KernelABI& abi,
              const iree_hal_amd_gpu_metadata_kernel_t& metadata) {
  EXPECT_EQ(metadata.kernarg_segment_size, abi.byte_length);
  EXPECT_EQ(metadata.kernarg_segment_alignment, 8u);
  EXPECT_FALSE(metadata.has_workgroup_cluster_size);
  EXPECT_FALSE(metadata.uses_dynamic_stack);
  EXPECT_EQ(metadata.private_segment_fixed_size, 0u);
  EXPECT_EQ(metadata.group_segment_fixed_size, 0u);
  ASSERT_TRUE(metadata.has_required_workgroup_size);
  EXPECT_EQ(metadata.required_workgroup_size[0], abi.width);
  EXPECT_EQ(metadata.required_workgroup_size[1], 1u);
  EXPECT_EQ(metadata.required_workgroup_size[2], 1u);
  ASSERT_EQ(metadata.argument_count, abi.arguments.size());
  for (size_t i = 0; i < abi.arguments.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(metadata.arguments[i].offset, abi.arguments[i].offset);
    EXPECT_EQ(metadata.arguments[i].size, abi.arguments[i].size);
  }
  if (std::string_view(abi.name).starts_with("materialize")) {
    const auto packet = iree_hal_amd_gpu_aql_materialize_packet(0, 0, 0);
    EXPECT_EQ(packet.words[1] & 0xFFFFu, abi.width);
    EXPECT_EQ(packet.words[1] >> 16, 1u);
    EXPECT_EQ(packet.words[2], 1u);
    for (size_t i = 0; i < 3; ++i) {
      EXPECT_EQ(packet.words[3 + i], metadata.required_workgroup_size[i]);
    }
  }
}

void CheckImage(const iree_file_toc_t& file) {
  SCOPED_TRACE(file.name);
  iree::hal::amd::gpu::QueueImage source;
  IREE_ASSERT_OK(source.Load(iree_make_const_byte_span(file.data, file.size)));
  const auto& image = source.image;

  std::string_view name(file.name);
  const bool pm4 = name.starts_with("pm4_");
  ASSERT_TRUE(pm4 || name.starts_with("aql_"));
  name.remove_prefix(4);
  ASSERT_TRUE(name.ends_with(".hsaco"));
  name.remove_suffix(6);
  EXPECT_EQ(name, std::string_view(image.target.processor.data,
                                   image.target.processor.size));

  const auto isa = iree_hal_amd_gpu_queue_isa(image.target.version);
  ASSERT_NE(isa, IREE_HAL_AMD_GPU_QUEUE_ISA_UNKNOWN);
  if (pm4) {
    ASSERT_TRUE(iree_hal_amd_gpu_queue_isa_has_pm4(isa));
  }
  const auto* builtins = iree_hal_amd_gpu_builtin_set(image.target.version);
  ASSERT_NE(builtins, nullptr);
  const size_t begin = pm4 ? kGridIndex : 0;
  const size_t end = pm4 ? std::size(kKernels) : kGridIndex;
  ASSERT_EQ(image.metadata.kernel_count, end - begin);
  for (size_t i = begin; i < end; ++i) {
    const auto& abi = kKernels[i];
    SCOPED_TRACE(abi.name);
    auto name = IREE_SV(abi.name);
    size_t ordinal = 0;
    while (
        ordinal < image.metadata.kernel_count &&
        !iree_string_view_equal(image.metadata.kernels[ordinal].name, name)) {
      ++ordinal;
    }
    ASSERT_LT(ordinal, image.metadata.kernel_count);
    const auto& metadata = image.metadata.kernels[ordinal];
    CheckABI(abi, metadata);
    const auto& kernel = image.kernels[ordinal];
    const auto* symbol = iree_hal_amd_gpu_image_find_symbol(&image, name);
    ASSERT_NE(symbol, nullptr);
    ASSERT_EQ(symbol->address.offset, kernel.entry_offset);
    ASSERT_GT(symbol->length, 0u);
    ASSERT_EQ(symbol->length % sizeof(uint32_t), 0u);
    ASSERT_LE(symbol->length, UINT32_MAX);
    const uint8_t* instructions = source.storage.data() + kernel.entry_offset;

    // Every configured processor must match the representative used to
    // generate its queue programs, including all required launch registers.
    const auto* expected = &(builtins->*abi.member);
    const auto* code = iree_hal_amd_gpu_builtin_code(expected);
    EXPECT_EQ(metadata.kernarg_segment_size, expected->argument_length);
    EXPECT_EQ(kernel.compute_pgm_rsrc1, expected->compute_pgm_rsrc1);
    EXPECT_EQ(kernel.compute_pgm_rsrc2, expected->compute_pgm_rsrc2);
    EXPECT_EQ(kernel.compute_pgm_rsrc3, expected->compute_pgm_rsrc3);
    EXPECT_EQ(kernel.code_properties, expected->code_properties);
    EXPECT_EQ(kernel.kernarg_preload, expected->kernarg_preload);
    ASSERT_EQ(symbol->length, expected->code_length);
    EXPECT_EQ(std::memcmp(instructions, code, symbol->length), 0);
  }
}

TEST(BuiltinTest, EmbeddedEntriesMatchSource) {
  const auto count = iree_hal_amd_gpu_builtin_images_size();
  ASSERT_GT(count, 0u);
  const auto* images = iree_hal_amd_gpu_builtin_images_create();
  for (size_t i = 0; i < count; ++i) {
    CheckImage(images[i]);
  }
}

TEST(BuiltinTest, QueueEncodingsAreIndependentOfCompilerSelection) {
  const auto* cdna = iree_hal_amd_gpu_builtin_set({9, 4, 2});
  ASSERT_NE(cdna, nullptr);
  EXPECT_EQ(cdna->prepare_grids.code_length, 0u);
  EXPECT_EQ(iree_hal_amd_gpu_builtin_set({9, 5, 0}), cdna);
  const auto* rdna = iree_hal_amd_gpu_builtin_set({11, 0, 0});
  ASSERT_NE(rdna, nullptr);
  EXPECT_GT(rdna->prepare_grids.code_length, 0u);
  EXPECT_EQ(iree_hal_amd_gpu_builtin_set({11, 5, 0xf}), rdna);
  EXPECT_EQ(iree_hal_amd_gpu_builtin_set({11, 7, 2}), rdna);
  EXPECT_EQ(iree_hal_amd_gpu_builtin_set({9, 0, 8}), nullptr);
  EXPECT_EQ(iree_hal_amd_gpu_builtin_set({11, 1, 0}), nullptr);
}

}  // namespace
