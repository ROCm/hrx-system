// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/artifact.h"

#include <string>
#include <vector>

#include "iree/hal/driver/amd/xdna/image/image.h"
#include "iree/hal/driver/amd/xdna/image/target.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/codegen/low/verify.h"
#include "loom/target/arch/amd/xdna/aie4/provider.h"
#include "loom/target/arch/amd/xdna/array/artifact_test_base.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"
#include "loom/testing/diagnostic_matchers.h"

namespace loom {
namespace {

using testing::DiagnosticEmissionCapture;
using testing::ModulePtr;
using ControllerTest =
    testing::XdnaArtifactTestBase<&loom_aie4_target_provider,
                                  &loom_aie4_artifact_backend>;

constexpr char kTarget[] = R"(
aie4.target<array> @device {device_profile = "amd.xdna.aie4:3x6"}
low.func.def retain target<amd.xdna.aie4.array>(@device) abi(array_program)
)";

// Exercise the boundary between entries, page links, and the global relocation
// table. The HAL must accept and load every page with its own zero-filled tail.
TEST_F(ControllerTest, LoadsSparseBindingsAcrossPagesAndEntries) {
  std::string source = std::string(kTarget) + "@stream() asm {\n";
  for (int i = 0; i < 24; ++i) {
    source += "  dma.load 0, " + std::to_string(64 * i) +
              ", 2, 5, 128, 64\n  dma.store 2, " + std::to_string(64 * i) +
              ", 2, 5, 128, 64\n";
  }
  source += R"(  return
}
low.func.def retain target<amd.xdna.aie4.array>(@device) abi(array_program) abi_layout({binding_count = 2}) @reload() asm {
  dma.load 0, 4294967296, 0, 1, 0, 64
  return
}
)";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  bool emitted = false;
  IREE_ASSERT_OK(Compile(module.get(), {}, &compile_report_,
                         iree_allocator_system(), &emitted));
  ASSERT_TRUE(emitted);
  const auto target = iree_hal_amd_xdna_image_target_aie4(3, 6);
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
      artifact_.contents, &target, iree_allocator_system(), &image_));
  const auto* tables = iree_hal_amd_xdna_image_tables(image_);
  ASSERT_EQ(tables->header.entry_count, 2u);
  const auto& stream = tables->entries[0];
  ASSERT_EQ(stream.binding_count, 3u);
  EXPECT_EQ(tables->bindings[1].kind, IREE_XDNA_ELF_BINDING_KIND_NONE);
  EXPECT_EQ(tables->bindings[2].minimum_byte_length, 24u * 64);
  ASSERT_EQ(stream.dynamic_relocation_count, 48u);
  const auto& reload = tables->entries[1];
  ASSERT_EQ(reload.binding_count, 2u);
  EXPECT_EQ(tables->bindings[reload.first_binding + 1].kind,
            IREE_XDNA_ELF_BINDING_KIND_NONE);
  ASSERT_EQ(reload.dynamic_relocation_count, 1u);
  EXPECT_EQ(tables->relocations[reload.first_dynamic_relocation].addend,
            INT64_C(1) << 32);
  const auto& allocation = tables->allocations[0];
  ASSERT_GT(allocation.load_count, 1u);
  std::vector<uint8_t> bytes(allocation.byte_length, 0xa5);
  IREE_ASSERT_OK(
      iree_hal_amd_xdna_image_load_allocation(image_, 0, bytes.data()));
  constexpr uint32_t kPageSize = IREE_XDNA_ELF_CONTROLLER_PAGE_SIZE;
  for (uint32_t page = 0; page < allocation.load_count; ++page) {
    const auto* base = bytes.data() + page * kPageSize;
    const uint16_t length = iree_unaligned_load_le_u16(base + 8);
    ASSERT_LE(length, kPageSize);
    const uint16_t next = page + 1 < allocation.load_count
                              ? iree_unaligned_load_le_u16(base + kPageSize + 8)
                              : 0;
    EXPECT_EQ(iree_unaligned_load_le_u16(base + 10), next);
    EXPECT_EQ(iree_unaligned_load_le_u16(base + 2), page);
    if (length < kPageSize) {
      EXPECT_EQ(base[kPageSize - 1], 0u);
    }
  }
  for (uint32_t i = 0; i < stream.dynamic_relocation_count; ++i) {
    const auto& field =
        tables->relocations[stream.first_dynamic_relocation + i];
    EXPECT_EQ(field.source_ordinal, (i % 2) * 2);
    EXPECT_EQ(field.addend, (i / 2) * 64);
    ASSERT_LE(field.byte_offset + 12, bytes.size());
    // Each address precedes the word count in a shim descriptor.
    EXPECT_EQ(iree_unaligned_load_le_u32(bytes.data() + field.byte_offset + 8),
              16u);
  }
}

TEST_F(ControllerTest, RejectsUnknownLayoutBeforeEmission) {
  const std::string source =
      std::string(kTarget) +
      "abi_layout({foo = 7}) @invalid() asm { return }\n";
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  DiagnosticEmissionCapture capture;
  const loom_low_verify_options_t options = {
      .descriptor_registry = &low_registry_.registry,
      .emitter = capture.emitter(),
      .provider_list = loom_aie4_target_provider.low_verify_provider_list,
  };
  auto scratch = loom_low_verify_scratch_for_module(module.get());
  loom_low_verify_result_t result = {};
  IREE_ASSERT_OK(
      loom_low_verify_module(module.get(), &options, &scratch, &result));
  ASSERT_EQ(capture.emissions.size(), 1u);
  EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_030);
}

TEST_F(ControllerTest, RejectsOutOfPartitionAndOutOfBoundsTransfers) {
  for (const char* instruction : {
           "dma.load 0, 0, 3, 2, 0, 4",
           "dma.store 0, 0, 1, 5, 131068, 8",
           "dma.load 1, 0, 0, 2, 0, 4",
       }) {
    SCOPED_TRACE(instruction);
    const std::string source =
        std::string(kTarget) +
        "abi_layout({binding_count = 1}) @invalid() asm {\n" + instruction +
        "\nreturn\n}\n";
    ModulePtr module;
    IREE_ASSERT_OK(
        ParseModule(iree_make_cstring_view(source.c_str()), &module));
    DiagnosticEmissionCapture capture;
    bool emitted = false;
    IREE_ASSERT_OK(Compile(module.get(), capture.emitter(), nullptr,
                           iree_allocator_system(), &emitted));
    EXPECT_FALSE(emitted);
    ASSERT_EQ(capture.emissions.size(), 1u);
    EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_051);
  }
}

}  // namespace
}  // namespace loom
