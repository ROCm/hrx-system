// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/pm4/dispatch.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

class DispatchTest : public ::testing::Test {
 protected:
  void SetUp() override {
    function_.base.metadata = &metadata_;
    function_.base.kernarg = &layout_;
  }
  iree_status_t Prepare(
      iree_hal_dispatch_config_t config, iree_hal_dispatch_flags_t flags = 0,
      iree_const_byte_span_t constants = iree_const_byte_span_empty(),
      iree_host_size_t binding_count = 0) {
    return iree_hal_amd_gpu_pm4_dispatch_prepare(
        &function_, 65536, maximum_scratch_wave_byte_length_, config, constants,
        binding_count, flags, &dispatch_);
  }
  // Zero unless the fixture explicitly provisions native private storage.
  uint32_t maximum_scratch_wave_byte_length_ = 0;
  // Normalized image metadata; launch inputs remain public caller values.
  iree_hal_amd_gpu_metadata_kernel_t metadata_ = {};
  // Argument representation used by launch admission.
  iree_hal_amd_gpu_kernarg_layout_t layout_ = {.alignment = 8};
  // Prepared executable function borrowing this fixture's metadata.
  iree_hal_amd_gpu_pm4_function_t function_ = {};
  // Admitted native launch geometry.
  iree_hal_amd_gpu_pm4_dispatch_t dispatch_ = {};
};

TEST_F(DispatchTest, PrivateStorageUsesCompiledWaveWidthAndNativeCapacity) {
  const auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
  function_.launch.requirements =
      IREE_HAL_AMD_GPU_PM4_LAUNCH_REQUIREMENT_SCRATCH;
  metadata_.private_segment_fixed_size = 36;
  function_.launch.wavefront_size_log2 = 5;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Prepare(config));
  maximum_scratch_wave_byte_length_ = 8192;
  IREE_ASSERT_OK(Prepare(config));
  EXPECT_EQ(dispatch_.scratch_wave_byte_length, 1280u);
  function_.launch.wavefront_size_log2 = 6;
  IREE_ASSERT_OK(Prepare(config));
  EXPECT_EQ(dispatch_.scratch_wave_byte_length, 2304u);
  metadata_.private_segment_fixed_size = 129;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, Prepare(config));
  metadata_.private_segment_fixed_size = UINT32_MAX;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, Prepare(config));
  metadata_.private_segment_fixed_size = 64;
  function_.launch.requirements |=
      IREE_HAL_AMD_GPU_PM4_LAUNCH_REQUIREMENT_DYNAMIC_STACK;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Prepare(config));
}

TEST_F(DispatchTest, UnprovisionedRuntimeServicesFailBeforeCapture) {
  const auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
  function_.launch.requirements =
      IREE_HAL_AMD_GPU_PM4_LAUNCH_REQUIREMENT_SCRATCH;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Prepare(config));
  function_.launch.requirements = 0;
  layout_.requirements = IREE_HAL_AMD_GPU_KERNARG_REQUIREMENT_HOSTCALL;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Prepare(config));
  layout_.requirements = 0;
  metadata_.has_workgroup_cluster_size = true;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Prepare(config));
}

TEST_F(DispatchTest, PacketGeometryIncludesExactItemsAndRejectsOverflow) {
  function_.packet_kernel_object = UINT64_C(0x123456780040);
  function_.launch.requirements =
      IREE_HAL_AMD_GPU_PM4_LAUNCH_REQUIREMENT_DISPATCH_POINTER;
  metadata_.group_segment_fixed_size = 128;
  auto config = iree_hal_make_static_dispatch_config(3, 2, 1);
  config.workgroup_size[0] = 32;
  config.workgroup_size[1] = 4;
  config.workgroup_size[2] = 1;
  config.dynamic_workgroup_local_memory = 384;
  IREE_ASSERT_OK(Prepare(config));
  iree_hal_amd_gpu_pm4_dispatch_packet_t packet;
  iree_hal_amd_gpu_pm4_dispatch_emplace_packet(&function_, &dispatch_, 0,
                                               &packet);
  std::array<uint32_t, 16> words;
  memcpy(words.data(), &packet, sizeof(packet));
  EXPECT_EQ(words, (std::array<uint32_t, 16>{0x00020002, 0x00040020, 1, 96, 8,
                                             1, 0, 512, 0x56780040, 0x1234, 0,
                                             0, 0, 0, 0, 0}));
  config.workgroup_count[0] = UINT32_MAX / 32;
  IREE_ASSERT_OK(Prepare(config));
  ++config.workgroup_count[0];
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, Prepare(config));
  config.workitem_count[0] = UINT32_MAX;
  config.workitem_count[1] = 7;
  config.workitem_count[2] = 1;
  const auto exact = IREE_HAL_DISPATCH_FLAG_EXACT_WORKITEM_COUNT;
  IREE_ASSERT_OK(Prepare(config, exact));
  iree_hal_amd_gpu_pm4_dispatch_emplace_packet(&function_, &dispatch_, exact,
                                               &packet);
  EXPECT_EQ(packet.grid_size[0], UINT32_MAX);
  EXPECT_EQ(packet.grid_size[1], 7u);
  EXPECT_EQ(packet.grid_size[2], 1u);
  config.workitem_count[0] = config.workitem_count[1] =
      config.workitem_count[2] = 0;
  const auto indirect = IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS;
  IREE_ASSERT_OK(Prepare(config, indirect));
  iree_hal_amd_gpu_pm4_dispatch_emplace_packet(&function_, &dispatch_, indirect,
                                               &packet);
  EXPECT_EQ(packet.setup, 3u);
  EXPECT_EQ(packet.grid_size[0] | packet.grid_size[1] | packet.grid_size[2],
            0u);
}

TEST_F(DispatchTest, InvocationStoragePreservesArgumentAlignmentAndOwnership) {
  layout_.byte_length = 257;
  for (bool packet : {false, true}) {
    function_.packet_kernel_object = packet ? 1024 : 0;
    for (uint32_t alignment : {8u, 64u, 256u}) {
      layout_.alignment = alignment;
      for (auto parameters : std::array<iree_hal_dispatch_flags_t, 2>{
               0, IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS}) {
        for (auto arguments : std::array<iree_hal_dispatch_flags_t, 4>{
                 0, IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS,
                 IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_ARGUMENTS,
                 IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS}) {
          const auto flags = parameters | arguments;
          const bool external =
              iree_hal_dispatch_uses_indirect_arguments(flags);
          const auto storage =
              iree_hal_amd_gpu_pm4_dispatch_storage(&function_, flags);
          const uint32_t kernarg_length = external ? 0 : 257;
          const uint32_t argument_alignment = external ? 1 : alignment;
          const bool prepare = packet && parameters;
          EXPECT_EQ(storage.alignment, prepare
                                           ? std::max(argument_alignment, 8u)
                                           : argument_alignment);
          EXPECT_EQ(storage.prepare_offset,
                    prepare ? (external ? 0u : 264u) : UINT32_MAX);
          EXPECT_EQ(storage.length,
                    prepare ? storage.prepare_offset + 48 : kernarg_length);
        }
      }
    }
  }
}

TEST_F(DispatchTest, PreparationArgumentsExcludeShaderPackets) {
  function_.packet_kernel_object = UINT64_C(0x123456780040);
  layout_.byte_length = layout_.native_byte_length = 17;
  std::array<uint8_t, 17> constants;
  constants.fill(0x42);
  for (bool external : {false, true}) {
    const auto flags =
        IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS |
        (external ? IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS
                  : IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS);
    IREE_ASSERT_OK(Prepare(iree_hal_make_static_dispatch_config(1, 1, 1), flags,
                           external ? iree_const_byte_span_empty()
                                    : iree_make_const_byte_span(
                                          constants.data(), constants.size()),
                           external ? 1 : 0));
    const auto storage =
        iree_hal_amd_gpu_pm4_dispatch_storage(&function_, flags);
    alignas(64) std::array<uint8_t, 192> bytes;
    bytes.fill(0xCD);
    iree_hal_amd_gpu_dispatch_emplace_arguments(
        &function_.base, &dispatch_.geometry,
        iree_make_const_byte_span(constants.data(), constants.size()), nullptr,
        flags, bytes.data());
    ASSERT_NE(storage.prepare_offset, UINT32_MAX);
    const uint64_t base = 0x60000;
    const uint64_t writer = base + storage.prepare_offset;
    auto* inputs = reinterpret_cast<iree_hal_amd_gpu_pm4_grid_arguments_t*>(
        bytes.data() + storage.prepare_offset);
    iree_hal_amd_gpu_pm4_grid_emplace(writer, 0x40000, external ? 0 : base,
                                      0x80000, {}, inputs);
    if (!external) {
      EXPECT_EQ(memcmp(bytes.data(), constants.data(), constants.size()), 0);
    }
    EXPECT_EQ(inputs->rows, writer + sizeof(*inputs));
    EXPECT_EQ(inputs->arguments, external ? 0 : base);
    EXPECT_EQ(inputs->packets, 0x80000u);
    const auto* row =
        reinterpret_cast<const iree_hal_amd_gpu_pm4_grid_row_t*>(inputs + 1);
    EXPECT_EQ(row->counts, 0x40000u);
    EXPECT_EQ(row->packet_offset, 0u);
    EXPECT_FALSE(iree_hal_amd_gpu_kernarg_grid_present(row->grid));
    for (size_t i = storage.length; i < bytes.size(); ++i) {
      EXPECT_EQ(bytes[i], 0xCD) << i;
    }
    alignas(64) iree_hal_amd_gpu_pm4_dispatch_packet_t packet;
    std::memset(&packet, 0xCD, sizeof(packet));
    iree_hal_amd_gpu_pm4_dispatch_emplace_packet(&function_, &dispatch_, flags,
                                                 &packet);
    EXPECT_EQ(packet.kernel_object, function_.packet_kernel_object);
    EXPECT_EQ(packet.kernarg_address, 0u);
    EXPECT_EQ(packet.completion_signal, 0u);
  }
}

TEST_F(DispatchTest, PreparationProgramEmitsCompleteOrderedLaunch) {
  for (auto gfxip : {iree_hal_amd_gpu_gfxip_version_t{11, 0, 0},
                     {11, 5, 1},
                     {11, 7, 0},
                     {12, 0, 1},
                     {12, 5, 0}}) {
    iree_const_byte_span_t code;
    iree_hal_amd_gpu_image_kernel_t kernel;
    IREE_ASSERT_OK(
        iree_hal_amd_gpu_pm4_grid_program_query(gfxip, &code, &kernel));
    EXPECT_GT(code.data_length, 0u);
    iree_hal_amd_gpu_pm4_launch_t launch;
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_launch_initialize(
        gfxip, 0, &kernel, UINT64_C(0x123456780000), &launch));
    EXPECT_EQ(launch.requirements, 0u);
    EXPECT_EQ(launch.user_data_count, 2u);
    EXPECT_EQ(launch.user_data.kernarg_pointer, 0u);
    std::array<uint32_t, IREE_HAL_AMD_GPU_PM4_DISPATCH_PREPARE_WORDS + 2> words;
    words.fill(0xCAFEBABE);
    auto* end = iree_hal_amd_gpu_pm4_dispatch_emit_prepare(
        words.data() + 1, &launch, UINT64_C(0x56789ABCDEF0), 0x103E0);
    const uint32_t resource1 = kernel.compute_pgm_rsrc1;
    const uint32_t resource3_register =
        gfxip.major == 12 && gfxip.minor == 5 ? 0x223 : 0x228;
    const std::vector<uint32_t> expected = {
        0xC0027602, 0x20C,
        0x34567800, 0x12,
        0xC0027602, 0x212,
        resource1,  kernel.compute_pgm_rsrc2,
        0xC0017602, resource3_register,
        0,          0xC0017602,
        0x215,      0,
        0xC0067602, 0x204,
        0,          0,
        0,          3,
        1,          1,
        0xC0027602, 0x240,
        0x9ABCDEF0, 0x5678,
        0xC0031502, 1,
        1,          1,
        0x8005,     0xC0004600,
        0x80000407, 0xC0065800,
        0,          UINT32_MAX,
        0xFF,       0,
        0,          0xA,
        0x103E0};
    EXPECT_EQ(end - words.data() - 1,
              IREE_HAL_AMD_GPU_PM4_DISPATCH_PREPARE_WORDS);
    EXPECT_EQ(std::vector<uint32_t>(words.data() + 1, end), expected);
    EXPECT_EQ(words[1 + IREE_HAL_AMD_GPU_PM4_GRID_ARGUMENT_WORD], 0x9ABCDEF0u);
    EXPECT_EQ(words[1 + IREE_HAL_AMD_GPU_PM4_GRID_COUNT_WORD], 1u);
    EXPECT_EQ(words.front(), 0xCAFEBABEu);
    EXPECT_EQ(words.back(), 0xCAFEBABEu);
  }
  iree_const_byte_span_t code;
  iree_hal_amd_gpu_image_kernel_t kernel;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      iree_hal_amd_gpu_pm4_grid_program_query({9, 4, 2}, &code, &kernel));
}

TEST_F(DispatchTest, IndirectGeometryIgnoresHostCountsAndRejectsExactItems) {
  auto config =
      iree_hal_make_static_dispatch_config(UINT32_MAX, UINT32_MAX, UINT32_MAX);
  for (int i = 0; i < 3; ++i) {
    metadata_.max_workgroup_count[i] = 1;
  }
  const auto flags = IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS;
  IREE_ASSERT_OK(Prepare(config, flags));
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(dispatch_.geometry.workgroup_count[i], 0u);
  }
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Prepare(config, flags | IREE_HAL_DISPATCH_FLAG_EXACT_WORKITEM_COUNT));
}

TEST_F(DispatchTest, IndirectCountsDescribeOnlyNativeDestinationFields) {
  std::array<iree_hal_amd_gpu_metadata_argument_t, 3> arguments = {};
  const uint32_t offsets[] = {4, 12, 16};
  for (uint32_t i = 0; i < arguments.size(); ++i) {
    arguments[i].kind = static_cast<iree_hal_amd_gpu_metadata_argument_kind_t>(
        IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_HIDDEN_BLOCK_COUNT_X + i);
    arguments[i].offset = offsets[i];
    arguments[i].size = 4;
  }
  metadata_.arguments = arguments.data();
  metadata_.has_argument_metadata = true;
  metadata_.argument_count = arguments.size();
  metadata_.kernarg_segment_size = 20;
  metadata_.kernarg_segment_alignment = 4;
  iree_hal_amd_gpu_kernarg_layout_t* layout = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_kernarg_layout_allocate(
      &metadata_, iree_allocator_system(), &layout));
  function_.base.kernarg = layout;
  const auto flags = IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS;
  const auto storage = iree_hal_amd_gpu_pm4_dispatch_storage(&function_, flags);
  ASSERT_EQ(storage.prepare_offset, 24u);
  EXPECT_EQ(storage.length, 72u);
  alignas(8) std::array<uint8_t, 73> bytes;
  bytes.fill(0xCD);
  auto* inputs = reinterpret_cast<iree_hal_amd_gpu_pm4_grid_arguments_t*>(
      bytes.data() + storage.prepare_offset);
  iree_hal_amd_gpu_pm4_grid_emplace(0x60018, 0x40000, 0x60000, 0, layout->grid,
                                    inputs);
  const auto* row =
      reinterpret_cast<const iree_hal_amd_gpu_pm4_grid_row_t*>(inputs + 1);
  EXPECT_EQ(row->packet_offset, UINT32_MAX);
  EXPECT_EQ(row->argument_offset, 0u);
  EXPECT_EQ(row->grid.end, 0u);
  for (uint32_t i = 0; i < 3; ++i) {
    EXPECT_EQ(row->grid.axes[i], offsets[i] + 1);
  }
  EXPECT_EQ(bytes.back(), 0xCD);
  for (auto external : {IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_ARGUMENTS,
                        IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS}) {
    EXPECT_EQ(
        iree_hal_amd_gpu_pm4_dispatch_storage(&function_, flags | external)
            .length,
        0u);
  }
  EXPECT_EQ(iree_hal_amd_gpu_pm4_dispatch_storage(&function_, 0).length, 20u);
  iree_hal_amd_gpu_kernarg_layout_free(layout);
}

}  // namespace
