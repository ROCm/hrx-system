// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/blit.h"

#include "iree/testing/gtest.h"

namespace {

TEST(BlitGeometryTest, BulkPrefixUsesOnlyKnownDestinationAlignment) {
  constexpr uint64_t kBulk = 16 * 1024 * 1024;
  EXPECT_EQ(iree_hal_amd_gpu_blit_linear_first_length(kBulk - 1, 3, 4096),
            kBulk - 1);
  EXPECT_EQ(iree_hal_amd_gpu_blit_linear_first_length(kBulk, 3, 4096), 1021u);
  EXPECT_EQ(iree_hal_amd_gpu_blit_linear_first_length(kBulk, 3, 64), 61u);
  EXPECT_EQ(iree_hal_amd_gpu_blit_linear_first_length(kBulk, 64, 64), kBulk);
  EXPECT_EQ(iree_hal_amd_gpu_blit_linear_first_length(kBulk, 3, 1), kBulk);
}

TEST(BlitGeometryTest, ChunkedGridCoversUsefulBytesWithoutPadding) {
  for (uint64_t width : {1u, 15u, 37u}) {
    for (uint64_t rows : {1u, 3u}) {
      for (uint64_t slices : {1u, 4u}) {
        const iree_hal_transfer_region_t region = {
            .row_length = width,
            .row_count = rows,
            .slice_count = slices,
            .source_strides = {width + 7, (width + 7) * rows + 11},
            .target_strides = {width + 13, (width + 13) * rows + 23},
        };
        const uint64_t total = width * rows * slices;
        for (uint64_t capacity : {1u, 13u, 31u, 64u, 4096u}) {
          SCOPED_TRACE(::testing::Message()
                       << width << 'x' << rows << 'x' << slices
                       << " capacity=" << capacity);
          uint64_t cursor = 0;
          while (cursor < total) {
            iree_hal_amd_gpu_blit_arguments_t arguments;
            const uint64_t length = iree_hal_amd_gpu_blit_prepare_region(
                &region, cursor, capacity, &arguments);
            ASSERT_GT(length, 0u);
            ASSERT_LE(length, capacity);
            ASSERT_LE(length, total - cursor);
            EXPECT_LE(iree_hal_amd_gpu_blit_workgroup_count(arguments.length) *
                          arguments.groups_y * arguments.groups_z,
                      256u);
            uint64_t emitted = 0;
            for (uint32_t z = 0; z < arguments.slice_count; ++z) {
              for (uint32_t y = 0; y < arguments.row_count; ++y) {
                for (uint64_t x = 0; x < arguments.length; ++x) {
                  const uint64_t logical = cursor + emitted++;
                  const uint64_t row = logical / width % rows;
                  const uint64_t slice = logical / (width * rows);
                  const uint64_t column = logical % width;
                  EXPECT_EQ(
                      arguments.source + z * arguments.source_slice_stride +
                          y * arguments.source_row_stride + x,
                      slice * region.source_strides.slice_stride +
                          row * region.source_strides.row_stride + column);
                  EXPECT_EQ(
                      arguments.target + z * arguments.target_slice_stride +
                          y * arguments.target_row_stride + x,
                      slice * region.target_strides.slice_stride +
                          row * region.target_strides.row_stride + column);
                }
              }
            }
            EXPECT_EQ(emitted, length);
            cursor += length;
          }
        }
      }
    }
  }
}

TEST(BlitGeometryTest, PublicDimensionsExceedNativeSignedIndices) {
  constexpr uint64_t kCount = UINT64_C(1) << 32;
  iree_hal_transfer_region_t region = {
      .row_length = 1,
      .row_count = kCount + 7,
      .slice_count = 2,
      .source_strides = {2, (kCount + 7) * 2},
      .target_strides = {3, (kCount + 7) * 3},
  };
  uint64_t cursor = 0;
  unsigned chunks = 0;
  while (cursor < region.row_count * region.slice_count) {
    iree_hal_amd_gpu_blit_arguments_t arguments;
    const uint64_t length = iree_hal_amd_gpu_blit_prepare_region(
        &region, cursor, UINT64_MAX, &arguments);
    ASSERT_GT(length, 0u);
    EXPECT_LE(arguments.row_count - 1 + arguments.groups_y,
              uint32_t{INT32_MAX});
    EXPECT_EQ(arguments.source, cursor * 2);
    EXPECT_EQ(arguments.target, cursor * 3);
    cursor += length;
    ++chunks;
  }
  EXPECT_EQ(chunks, 6u);
  region.row_count = 1;
  region.slice_count = kCount + 7;
  region.source_strides.slice_stride = 5;
  region.target_strides.slice_stride = 7;
  cursor = 0;
  chunks = 0;
  while (cursor < region.slice_count) {
    iree_hal_amd_gpu_blit_arguments_t arguments;
    const uint64_t length = iree_hal_amd_gpu_blit_prepare_region(
        &region, cursor, UINT64_MAX, &arguments);
    ASSERT_GT(length, 0u);
    EXPECT_LE(arguments.slice_count - 1 + arguments.groups_z,
              uint32_t{INT32_MAX});
    EXPECT_EQ(arguments.source, cursor * region.source_strides.slice_stride);
    cursor += length;
    ++chunks;
  }
  EXPECT_EQ(chunks, 3u);
}

}  // namespace
