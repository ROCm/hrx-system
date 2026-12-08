// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/storage/rows.h"

#include "loom/runtime/storage/memory_test_fixture.h"

namespace {

using loom_runtime::testing::memory::DeviceMemoryTest;

class RequestRowsTest : public DeviceMemoryTest {
 protected:
  void SetUp() override {
    DeviceMemoryTest::SetUp();
    loom_runtime_rows_initialize(iree_allocator_system(), &rows_);
    IREE_ASSERT_OK(loom_runtime_residency_allocate(
        loom_runtime_pool_residency_cache(storage_owner), execution, 0, nullptr,
        iree_allocator_system(), &residency_));
  }

  void TearDown() override {
    loom_runtime_rows_retire(&rows_, nullptr, nullptr);
    loom_runtime_rows_await_retirement(&rows_);
    IREE_EXPECT_OK(loom_runtime_rows_deinitialize(&rows_));
    loom_runtime_residency_free(residency_);
    DeviceMemoryTest::TearDown();
  }

  void Admit(size_t row, iree_device_size_t length) {
    loom_runtime_residency_admission_t admission;
    IREE_ASSERT_OK(loom_runtime_rows_try_reserve(
        &rows_, row, length, residency_, nullptr, &admission));
    ASSERT_EQ(admission, LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED);
    loom_runtime_memory_operation_await(rows_.backing.operation);
    loom_runtime_rows_complete_backing(&rows_);
  }

  void Grow(size_t row, iree_device_size_t length) {
    loom_runtime_rows_request_length(&rows_, row, length);
    const auto planned = loom_runtime_rows_plan(&rows_)[row];
    EXPECT_GE(planned.length, length);
    loom_runtime_memory_admission_t admission;
    IREE_ASSERT_OK(loom_runtime_rows_try_grow(&rows_, &admission));
    ASSERT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE);
    IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
    loom_runtime_rows_complete_backing(&rows_);
    EXPECT_EQ(rows_.spans[row].offset, planned.offset);
    EXPECT_EQ(rows_.spans[row].length, planned.length);
  }

  void Release(size_t row) {
    IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
    bool complete = false;
    while (!complete) {
      IREE_ASSERT_OK(loom_runtime_rows_release_row(&rows_, row, &complete));
      loom_runtime_memory_operation_await(rows_.backing.operation);
    }
    loom_runtime_residency_release(residency_);
  }

  // Fixed rows and request-sized spans sharing the same device binding.
  loom_runtime_rows_t rows_ = {};
  // One admission pin for each simultaneously resident request.
  loom_runtime_residency_t* residency_ = nullptr;
};

TEST_F(RequestRowsTest, OnlyLiveSpansHaveBacking) {
  const auto mapping =
      loom_runtime_pool_state_geometry(storage_owner).mapping_size;
  const auto maximum = 32 * mapping;
  IREE_ASSERT_OK(loom_runtime_rows_allocate(&rows_, device, storage_owner,
                                            execution, 2, 256, 256, 0, 256,
                                            maximum, 1, nullptr));
  EXPECT_GE(rows_.statistics.reserved_bytes, 2 * maximum);
  EXPECT_EQ(rows_.statistics.committed_bytes, 0u);
  auto* cache = rows_.reservations[LOOM_RUNTIME_ROWS_STREAM];
  auto* buffer = loom_runtime_rows_buffer(&rows_, LOOM_RUNTIME_ROWS_STREAM);
  ASSERT_NO_FATAL_FAILURE(Admit(1, mapping + 256));
  const auto peer = rows_.spans[1];
  EXPECT_EQ(peer.length, mapping + 256);
  EXPECT_TRUE(
      loom_runtime_virtual_buffer_is_backed(cache, peer.offset, peer.length));
  EXPECT_FALSE(loom_runtime_virtual_buffer_is_backed(
      cache, peer.offset + 2 * mapping, 1));
  ASSERT_NO_FATAL_FAILURE(RoundTrip(buffer, peer.offset + mapping, 0x12345678));
  ASSERT_NO_FATAL_FAILURE(Grow(1, 3 * mapping + 256));
  EXPECT_FALSE(loom_runtime_virtual_buffer_is_backed(
      cache, peer.offset + 4 * mapping, 1));
  ASSERT_NO_FATAL_FAILURE(
      RoundTrip(buffer, peer.offset + 3 * mapping, 0x89ABCDEF));
  ASSERT_NO_FATAL_FAILURE(Admit(0, 256));
  const auto first_span = rows_.spans[0];
  EXPECT_LT(first_span.offset, peer.offset);
  EXPECT_LT(rows_.statistics.committed_bytes, maximum);
  ASSERT_NO_FATAL_FAILURE(Release(0));
  EXPECT_FALSE(
      loom_runtime_virtual_buffer_is_backed(cache, first_span.offset, 1));
  ASSERT_NO_FATAL_FAILURE(
      CheckRetained(buffer, peer.offset + mapping, 0x12345678));
  ASSERT_NO_FATAL_FAILURE(Release(1));
  EXPECT_EQ(rows_.statistics.committed_bytes, 0u);
}

TEST_F(RequestRowsTest, GrowSelectedPlanesTogetherAndDiscardUnsubmittedGrowth) {
  const auto page =
      loom_runtime_pool_state_geometry(storage_owner).mapping_size;
  constexpr size_t planes = 3;
  const auto maximum = planes * (7 * page + 256);
  IREE_ASSERT_OK(loom_runtime_rows_allocate(&rows_, device, storage_owner,
                                            execution, 2, 0, 256, 0, 256,
                                            maximum, planes, nullptr));
  auto* root = rows_.reservations[LOOM_RUNTIME_ROWS_STREAM];
  auto* buffer = loom_runtime_rows_buffer(&rows_, LOOM_RUNTIME_ROWS_STREAM);
  for (size_t row = 0; row < 2; ++row) {
    ASSERT_NO_FATAL_FAILURE(Admit(row, planes * 256));
    for (size_t plane = 0; plane < planes; ++plane) {
      const auto base = rows_.spans[row].offset + plane * rows_.plane_stride;
      ASSERT_NO_FATAL_FAILURE(RoundTrip(buffer, base, 100 * row + plane));
      EXPECT_FALSE(loom_runtime_virtual_buffer_is_backed(root, base + page, 1));
    }
  }
  for (size_t row = 0; row < 2; ++row) {
    loom_runtime_rows_request_length(&rows_, row, planes * (page + 256));
  }
  loom_runtime_rows_discard_plan(&rows_);
  EXPECT_EQ(loom_runtime_rows_plan(&rows_)[0].length, planes * 256);
  for (size_t row = 0; row < 2; ++row) {
    loom_runtime_rows_request_length(&rows_, row, planes * (page + 256));
  }
  loom_runtime_rows_plan(&rows_);
  loom_runtime_memory_admission_t admission;
  IREE_ASSERT_OK(loom_runtime_rows_try_grow(&rows_, &admission));
  ASSERT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE);
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  loom_runtime_rows_complete_backing(&rows_);
  for (size_t row = 0; row < 2; ++row) {
    for (size_t plane = 0; plane < planes; ++plane) {
      const auto base = rows_.spans[row].offset + plane * rows_.plane_stride;
      ASSERT_NO_FATAL_FAILURE(CheckRetained(buffer, base, 100 * row + plane));
      ASSERT_NO_FATAL_FAILURE(RoundTrip(buffer, base + page, 500 + plane));
      EXPECT_FALSE(
          loom_runtime_virtual_buffer_is_backed(root, base + 2 * page, 1));
    }
    ASSERT_NO_FATAL_FAILURE(Release(row));
  }
  EXPECT_EQ(rows_.statistics.committed_bytes, 0u);
}

class FixedRequestRowsTest : public RequestRowsTest {
 protected:
  void SetUpPool() override {
    auto* queue = loom_runtime_device_transfer_queue(device);
    const auto* dispatch =
        iree_hal_queue_family(loom_runtime_device_dispatch_queue(device));
    const auto* transfer = iree_hal_queue_family(queue);
    const iree_hal_pool_family_access_t families[] = {
        {
            .family = dispatch,
            .usage =
                IREE_HAL_BUFFER_USAGE_STORAGE | IREE_HAL_BUFFER_USAGE_TRANSFER,
        },
        {.family = transfer, .usage = IREE_HAL_BUFFER_USAGE_TRANSFER},
    };
    const iree_hal_pool_scope_t scope = {
        .family_count = dispatch == transfer ? 1u : 2u,
        .families = families,
    };
    const loom_runtime_pool_options_t options = {};
    IREE_ASSERT_OK(loom_runtime_pool_allocate(
        loom_runtime_device_group(device), scope, queue, &options,
        iree_allocator_system(), &storage_owner));
  }

  void TearDown() override {
    RequestRowsTest::TearDown();
    IREE_EXPECT_OK(loom_runtime_pool_free(storage_owner));
  }
};

TEST_F(FixedRequestRowsTest, GrowingBindingPreservesLiveFixedAndVariableState) {
  constexpr uint64_t kStride = 256;
  constexpr uint64_t kMaximum = 1ULL << 32;
  IREE_ASSERT_OK(loom_runtime_rows_allocate(&rows_, device, storage_owner,
                                            execution, 3, kStride, kStride, 0,
                                            kStride, kMaximum, 4, nullptr));
  ASSERT_NO_FATAL_FAILURE(Admit(0, 512));
  ASSERT_NO_FATAL_FAILURE(Admit(1, 1024));
  auto* buffer = loom_runtime_rows_buffer(&rows_, LOOM_RUNTIME_ROWS_STREAM);
  EXPECT_EQ(iree_hal_buffer_byte_length(buffer), 3 * kStride + 512 + 1024);
  ASSERT_NO_FATAL_FAILURE(RoundTrip(buffer, kStride, 0x11111111));
  ASSERT_NO_FATAL_FAILURE(RoundTrip(buffer, rows_.spans[1].offset, 0x22222222));

  ASSERT_NO_FATAL_FAILURE(
      RoundTrip(buffer, rows_.spans[1].offset + 3 * 256, 0x44444444));
  ASSERT_NO_FATAL_FAILURE(Release(0));
  ASSERT_NO_FATAL_FAILURE(Admit(2, 2048));
  buffer = loom_runtime_rows_buffer(&rows_, LOOM_RUNTIME_ROWS_STREAM);
  EXPECT_EQ(iree_hal_buffer_byte_length(buffer), 3 * kStride + 1024 + 2048);
  EXPECT_EQ(rows_.spans[1].offset, 3 * kStride);
  ASSERT_NO_FATAL_FAILURE(CheckRetained(buffer, kStride, 0x11111111));
  ASSERT_NO_FATAL_FAILURE(
      CheckRetained(buffer, rows_.spans[1].offset, 0x22222222));
  ASSERT_NO_FATAL_FAILURE(
      RoundTrip(buffer, rows_.spans[2].offset + 2 * 512, 0x55555555));
  ASSERT_NO_FATAL_FAILURE(Grow(1, 4096));
  buffer = loom_runtime_rows_buffer(&rows_, LOOM_RUNTIME_ROWS_STREAM);
  ASSERT_NO_FATAL_FAILURE(CheckRetained(buffer, kStride, 0x11111111));
  ASSERT_NO_FATAL_FAILURE(
      CheckRetained(buffer, rows_.spans[1].offset, 0x22222222));
  ASSERT_NO_FATAL_FAILURE(
      RoundTrip(buffer, rows_.spans[1].offset + 3840, 0x33333333));
  ASSERT_NO_FATAL_FAILURE(
      CheckRetained(buffer, rows_.spans[1].offset + 3 * 1024, 0x44444444));
  ASSERT_NO_FATAL_FAILURE(
      CheckRetained(buffer, rows_.spans[2].offset + 2 * 512, 0x55555555));
  ASSERT_NO_FATAL_FAILURE(Release(2));
  ASSERT_NO_FATAL_FAILURE(Release(1));
  EXPECT_EQ(loom_runtime_rows_buffer(&rows_, LOOM_RUNTIME_ROWS_STREAM),
            nullptr);
}

}  // namespace
