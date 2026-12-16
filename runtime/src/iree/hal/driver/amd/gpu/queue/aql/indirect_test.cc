// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/aql/indirect.h"

#include <algorithm>
#include <array>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

TEST(IndirectTest, HiddenCountsUsePreparedOffsetsAndRespectNativeOwnership) {
  const std::array<iree_hal_amd_gpu_metadata_argument_kind_t, 3> kinds = {
      IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_HIDDEN_BLOCK_COUNT_X,
      IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_HIDDEN_BLOCK_COUNT_Y,
      IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_HIDDEN_BLOCK_COUNT_Z};
  for (uint32_t stride : {4u, 13u}) {
    std::array<uint32_t, 3> order = {0, 1, 2};
    do {
      for (uint32_t mask = 0; mask < 8; ++mask) {
        std::vector<iree_hal_amd_gpu_metadata_argument_t> fields;
        std::array<uint32_t, 3> expected = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
        for (uint32_t i = 0; i < 3; ++i) {
          if (!(mask & (1u << order[i]))) {
            continue;
          }
          const uint32_t offset = 8 + i * stride;
          fields.push_back(
              {.offset = offset, .size = 4, .kind = kinds[order[i]]});
          expected[order[i]] = offset;
        }
        const iree_hal_amd_gpu_metadata_kernel_t metadata = {
            .kernarg_segment_size = 40,
            .kernarg_segment_alignment = 8,
            .has_argument_metadata = true,
            .argument_count = fields.size(),
            .arguments = fields.data(),
        };
        iree_hal_amd_gpu_kernarg_layout_t* layout = nullptr;
        IREE_ASSERT_OK(iree_hal_amd_gpu_kernarg_layout_allocate(
            &metadata, iree_allocator_system(), &layout));
        const iree_hal_amd_gpu_dispatch_geometry_t geometry = {
            .workgroup_size = {8, 2, 2},
        };
        for (auto flags : {IREE_HAL_DISPATCH_FLAG_NONE,
                           IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS,
                           IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_ARGUMENTS,
                           IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS}) {
          iree_hal_amd_gpu_aql_indirect_arguments_t arguments;
          iree_hal_amd_gpu_aql_indirect_prepare(
              layout, &geometry, flags, 0x100000000, 0x200000000, 0x300000000,
              0x400000000, 0x12345678, &arguments);
          EXPECT_EQ(arguments.packet, 0x100000000u);
          EXPECT_EQ(arguments.counts, 0x200000000u);
          EXPECT_EQ(arguments.arguments, 0x300000000u);
          EXPECT_EQ(arguments.grid_sync, 0x400000000u);
          EXPECT_EQ(arguments.header, 0x12345678u);
          EXPECT_EQ(arguments.reserved, 0u);
          for (size_t i = 0; i < 3; ++i) {
            EXPECT_EQ(arguments.workgroup_size[i], geometry.workgroup_size[i]);
            EXPECT_EQ(arguments.count_destinations[i],
                      iree_hal_dispatch_uses_indirect_arguments(flags)
                          ? UINT32_MAX
                          : expected[i]);
          }
        }
        iree_hal_amd_gpu_kernarg_layout_free(layout);
      }
    } while (std::next_permutation(order.begin(), order.end()));
  }
}

}  // namespace
