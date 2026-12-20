// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/storage/rows.h"

#include "loom/runtime/storage/memory_test_fixture.h"
#include "loom/runtime/testing/storage.h"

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
    if (arena) {
      IREE_EXPECT_OK(loom_runtime_memory_arena_detach(arena));
      IREE_EXPECT_OK(loom_runtime_virtual_buffer_free(first));
      first = nullptr;
    }
    IREE_EXPECT_OK(loom_runtime_rows_deinitialize(&rows_));
    loom_runtime_residency_free(residency_);
    DeviceMemoryTest::TearDown();
  }

  iree_status_t Allocate(loom_runtime_rows_layout_t layout) {
    return loom_runtime::testing::LoadStorage(
        loom_runtime_pool_workspace(storage_owner),
        [&](loom_runtime_storage_load_t* load) {
          return loom_runtime_rows_allocate_layout(
              &rows_, device, storage_owner, execution, layout, arena, load);
        });
  }

  void Admit(size_t row, iree_device_size_t length,
             loom_runtime_virtual_buffer_t* checkpoint = nullptr) {
    loom_runtime_residency_admission_t admission;
    IREE_ASSERT_OK(loom_runtime_rows_try_reserve_state(
        &rows_, row, length, residency_, checkpoint, &admission));
    ASSERT_EQ(admission, LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED);
    IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
    loom_runtime_rows_complete_backing(&rows_);
    loom_runtime_residency_cancel_admission(residency_);
  }

  void Grow(size_t row, iree_device_size_t length) {
    loom_runtime_rows_request_length(&rows_, row, length);
    const auto planned = loom_runtime_rows_plan(&rows_)[row];
    EXPECT_GE(planned.length, length);
    loom_runtime_memory_admission_t admission;
    IREE_ASSERT_OK(loom_runtime_rows_try_grow(&rows_, residency_, &admission));
    ASSERT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE);
    IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
    loom_runtime_rows_complete_backing(&rows_);
    EXPECT_EQ(rows_.growth->spans[row].offset, planned.offset);
    EXPECT_EQ(rows_.growth->spans[row].length, planned.length);
  }

  void Release(size_t row) {
    IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
    bool complete = false;
    while (!complete) {
      IREE_ASSERT_OK(loom_runtime_rows_release_row(&rows_, row, &complete));
      IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
    }
    loom_runtime_residency_release(residency_);
  }

  // Fixed rows and request-sized spans sharing the same device binding.
  loom_runtime_rows_t rows_ = {};
  // One admission pin for each simultaneously resident request.
  loom_runtime_residency_t* residency_ = nullptr;
};

TEST_F(RequestRowsTest, FixedStridesSharePagesWithoutASpanDirectory) {
  IREE_ASSERT_OK(loom_runtime::testing::LoadStorage(
      loom_runtime_pool_workspace(storage_owner),
      [&](loom_runtime_storage_load_t* load) {
        return loom_runtime_rows_allocate(&rows_, device, storage_owner,
                                          execution, 2, 256, 256, 0, 256, load);
      }));
  auto* buffer = loom_runtime_rows_buffer(&rows_, LOOM_RUNTIME_ROWS_STREAM);
  for (size_t row = 0; row < 2; ++row) {
    loom_runtime_residency_admission_t admission;
    IREE_ASSERT_OK(
        loom_runtime_rows_try_reserve(&rows_, row, residency_, &admission));
    ASSERT_EQ(admission, LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED);
    IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
    loom_runtime_rows_complete_backing(&rows_);
    loom_runtime_residency_cancel_admission(residency_);
  }
  EXPECT_EQ(loom_runtime_rows_plan(&rows_), nullptr);
  ASSERT_NO_FATAL_FAILURE(RoundTrip(buffer, 256, 42));
  ASSERT_NO_FATAL_FAILURE(Release(0));
  ASSERT_NO_FATAL_FAILURE(CheckRetained(buffer, 256, 42));
  ASSERT_NO_FATAL_FAILURE(Release(1));
  EXPECT_EQ(rows_.statistics.committed_bytes, 0u);
}

TEST_F(RequestRowsTest, OnlyLiveSpansHaveBacking) {
  const auto mapping =
      loom_runtime_pool_state_geometry(storage_owner).mapping_size;
  const auto maximum = 32 * mapping;
  IREE_ASSERT_OK(Allocate({
      .row_count = 2,
      .input_stride = 256,
      .stream_stride = 256,
      .alignment = 256,
      .variable_capacity = maximum,
      .plane_count = 1,
  }));
  EXPECT_GE(rows_.statistics.reserved_bytes, 2 * maximum);
  EXPECT_EQ(rows_.statistics.committed_bytes, 0u);
  auto* cache = rows_.reservations[LOOM_RUNTIME_ROWS_STREAM];
  auto* buffer = loom_runtime_rows_buffer(&rows_, LOOM_RUNTIME_ROWS_STREAM);
  ASSERT_NO_FATAL_FAILURE(Admit(1, mapping + 256));
  const auto peer = rows_.growth->spans[1];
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
  const auto first_span = rows_.growth->spans[0];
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
  IREE_ASSERT_OK(Allocate({
      .row_count = 2,
      .stream_stride = 256,
      .alignment = 256,
      .variable_capacity = maximum,
      .plane_count = planes,
  }));
  auto* root = rows_.reservations[LOOM_RUNTIME_ROWS_STREAM];
  auto* buffer = loom_runtime_rows_buffer(&rows_, LOOM_RUNTIME_ROWS_STREAM);
  for (size_t row = 0; row < 2; ++row) {
    ASSERT_NO_FATAL_FAILURE(Admit(row, planes * 256));
    for (size_t plane = 0; plane < planes; ++plane) {
      const auto base =
          rows_.growth->spans[row].offset + plane * rows_.growth->plane_stride;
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
  IREE_ASSERT_OK(loom_runtime_rows_try_grow(&rows_, residency_, &admission));
  ASSERT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE);
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  loom_runtime_rows_complete_backing(&rows_);
  for (size_t row = 0; row < 2; ++row) {
    for (size_t plane = 0; plane < planes; ++plane) {
      const auto base =
          rows_.growth->spans[row].offset + plane * rows_.growth->plane_stride;
      ASSERT_NO_FATAL_FAILURE(CheckRetained(buffer, base, 100 * row + plane));
      ASSERT_NO_FATAL_FAILURE(RoundTrip(buffer, base + page, 500 + plane));
      EXPECT_FALSE(
          loom_runtime_virtual_buffer_is_backed(root, base + 2 * page, 1));
    }
    ASSERT_NO_FATAL_FAILURE(Release(row));
  }
  EXPECT_EQ(rows_.statistics.committed_bytes, 0u);
}

TEST_F(RequestRowsTest, CheckpointAndConditioningJoinTheRowAdmission) {
  const auto geometry = loom_runtime_pool_state_geometry(storage_owner);
  const auto page = geometry.mapping_size;
  const auto limit = loom_runtime_memory_pool_limit(pool);
  IREE_ASSERT_OK(
      loom_runtime_memory_arena_allocate(pool, geometry, page + limit, &arena));
  IREE_ASSERT_OK(Allocate({
      .row_count = 2,
      .stream_stride = 256,
      .conditioning_length = page,
      .alignment = 256,
      .variable_capacity = 8 * page,
      .plane_count = 2,
  }));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate_in_arena(
      arena, limit, 256, &statistics[0], &first));
  loom_runtime_residency_admission_t admission;
  IREE_ASSERT_OK(loom_runtime_rows_try_reserve_state(&rows_, 0, 512, residency_,
                                                     first, &admission));
  EXPECT_EQ(admission, LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY);
  EXPECT_FALSE(loom_runtime_residency_is_pinned(residency_));
  EXPECT_TRUE(iree_bitmap_none_set(rows_.rows));
  EXPECT_EQ(rows_.backing.operation, nullptr);
  EXPECT_EQ(rows_.statistics.committed_bytes, 0u);
  EXPECT_EQ(statistics[0].committed_bytes, 0u);

  // Retrying without the optional checkpoint still initializes the model.
  ASSERT_NO_FATAL_FAILURE(Admit(0, 512));
  auto* binding =
      loom_runtime_rows_buffer(&rows_, LOOM_RUNTIME_ROWS_CONDITIONING);
  ASSERT_NO_FATAL_FAILURE(RoundTrip(binding, 0, 17));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_free(first));
  first = nullptr;
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate_in_arena(
      arena, page, 256, &statistics[0], &first));
  ASSERT_NO_FATAL_FAILURE(Admit(1, 512, first));
  const auto checkpoint_offset =
      iree_hal_buffer_virtual_view(loom_runtime_virtual_buffer_handle(first))
          .byte_offset;
  ASSERT_GE(checkpoint_offset, page);
  ASSERT_NO_FATAL_FAILURE(RoundTrip(binding, checkpoint_offset, 23));
  ASSERT_NO_FATAL_FAILURE(Release(0));
  ASSERT_NO_FATAL_FAILURE(Release(1));
  ASSERT_NO_FATAL_FAILURE(CheckRetained(binding, 0, 17));
  ASSERT_NO_FATAL_FAILURE(CheckRetained(binding, checkpoint_offset, 23));
  EXPECT_EQ(rows_.statistics.committed_bytes, page);
  EXPECT_EQ(statistics[0].committed_bytes, page);

  // A queued borrower of the indexed root must retire before arena detach.
  iree_hal_buffer_retain(binding);
  loom_runtime_rows_retire(&rows_, nullptr, nullptr);
  EXPECT_FALSE(loom_runtime_rows_is_retired(&rows_));
  iree_hal_buffer_release(binding);
}

TEST_F(RequestRowsTest, RejectedGrowthPreservesRowsAndBatchWorkspace) {
  const auto scratch = iree_hal_make_pool_reservation_request(kSlabSize, 256);
  IREE_ASSERT_OK(loom_runtime_residency_prepare_invocation(
      residency_, {.scratch = scratch}));
  IREE_ASSERT_OK(Allocate({
      .row_count = 2,
      .stream_stride = 256,
      .alignment = 256,
      .variable_capacity = kSlabSize,
      .plane_count = 1,
  }));
  auto* buffer = loom_runtime_rows_buffer(&rows_, LOOM_RUNTIME_ROWS_STREAM);
  for (size_t row = 0; row < 2; ++row) {
    ASSERT_NO_FATAL_FAILURE(Admit(row, 256));
    ASSERT_NO_FATAL_FAILURE(
        RoundTrip(buffer, rows_.growth->spans[row].offset, 10 + row));
  }
  const auto committed = rows_.statistics.committed_bytes;
  // Both growing rows fit by themselves. With the shared batch working set,
  // they need three slabs plus the fixed row prefix in a three-slab pool.
  for (size_t row = 0; row < 2; ++row) {
    loom_runtime_rows_request_length(&rows_, row, kSlabSize);
  }
  loom_runtime_rows_plan(&rows_);
  loom_runtime_memory_admission_t admission;
  IREE_ASSERT_OK(loom_runtime_rows_try_grow(&rows_, residency_, &admission));
  ASSERT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_CAPACITY);
  EXPECT_EQ(rows_.statistics.committed_bytes, committed);
  EXPECT_EQ(rows_.backing.operation, nullptr);
  EXPECT_EQ(rows_.growth->spans[0].length, 256u);
  EXPECT_EQ(rows_.growth->spans[1].length, 256u);
  loom_runtime_rows_discard_plan(&rows_);
  ASSERT_NO_FATAL_FAILURE(Grow(0, kSlabSize));
  ASSERT_NO_FATAL_FAILURE(
      CheckRetained(buffer, rows_.growth->spans[0].offset, 10));
  ASSERT_NO_FATAL_FAILURE(
      CheckRetained(buffer, rows_.growth->spans[1].offset, 11));
  ASSERT_NO_FATAL_FAILURE(Release(0));
  ASSERT_NO_FATAL_FAILURE(Release(1));
  EXPECT_FALSE(loom_runtime_residency_is_pinned(residency_));
}

class FixedRequestRowsTest : public RequestRowsTest {
 protected:
  void SetUpPool() override {
    storage_owner =
        loom_runtime::testing::memory::memory_test_environment->fixed;
  }
};

TEST_F(FixedRequestRowsTest, GrowingBindingPreservesLiveFixedAndVariableState) {
  constexpr uint64_t kStride = 256;
  constexpr uint64_t kMaximum = 1ULL << 32;
  IREE_ASSERT_OK(Allocate({
      .row_count = 3,
      .input_stride = kStride,
      .stream_stride = kStride,
      .alignment = kStride,
      .variable_capacity = kMaximum,
      .plane_count = 4,
  }));
  ASSERT_NO_FATAL_FAILURE(Admit(0, 512));
  ASSERT_NO_FATAL_FAILURE(Admit(1, 1024));
  auto* buffer = loom_runtime_rows_buffer(&rows_, LOOM_RUNTIME_ROWS_STREAM);
  EXPECT_EQ(iree_hal_buffer_byte_length(buffer), 3 * kStride + 512 + 1024);
  ASSERT_NO_FATAL_FAILURE(RoundTrip(buffer, kStride, 0x11111111));
  ASSERT_NO_FATAL_FAILURE(
      RoundTrip(buffer, rows_.growth->spans[1].offset, 0x22222222));

  ASSERT_NO_FATAL_FAILURE(
      RoundTrip(buffer, rows_.growth->spans[1].offset + 3 * 256, 0x44444444));
  ASSERT_NO_FATAL_FAILURE(Release(0));
  ASSERT_NO_FATAL_FAILURE(Admit(2, 2048));
  buffer = loom_runtime_rows_buffer(&rows_, LOOM_RUNTIME_ROWS_STREAM);
  EXPECT_EQ(iree_hal_buffer_byte_length(buffer), 3 * kStride + 1024 + 2048);
  EXPECT_EQ(rows_.growth->spans[1].offset, 3 * kStride);
  ASSERT_NO_FATAL_FAILURE(CheckRetained(buffer, kStride, 0x11111111));
  ASSERT_NO_FATAL_FAILURE(
      CheckRetained(buffer, rows_.growth->spans[1].offset, 0x22222222));
  ASSERT_NO_FATAL_FAILURE(
      RoundTrip(buffer, rows_.growth->spans[2].offset + 2 * 512, 0x55555555));
  ASSERT_NO_FATAL_FAILURE(Grow(1, 4096));
  buffer = loom_runtime_rows_buffer(&rows_, LOOM_RUNTIME_ROWS_STREAM);
  ASSERT_NO_FATAL_FAILURE(CheckRetained(buffer, kStride, 0x11111111));
  ASSERT_NO_FATAL_FAILURE(
      CheckRetained(buffer, rows_.growth->spans[1].offset, 0x22222222));
  ASSERT_NO_FATAL_FAILURE(
      RoundTrip(buffer, rows_.growth->spans[1].offset + 3840, 0x33333333));
  ASSERT_NO_FATAL_FAILURE(CheckRetained(
      buffer, rows_.growth->spans[1].offset + 3 * 1024, 0x44444444));
  ASSERT_NO_FATAL_FAILURE(CheckRetained(
      buffer, rows_.growth->spans[2].offset + 2 * 512, 0x55555555));
  ASSERT_NO_FATAL_FAILURE(Release(2));
  ASSERT_NO_FATAL_FAILURE(Release(1));
  EXPECT_EQ(loom_runtime_rows_buffer(&rows_, LOOM_RUNTIME_ROWS_STREAM),
            nullptr);
  // Enrollment has no initial KV state even after the last stream retired.
  ASSERT_NO_FATAL_FAILURE(Admit(2, 0));
  buffer = loom_runtime_rows_buffer(&rows_, LOOM_RUNTIME_ROWS_STREAM);
  ASSERT_NO_FATAL_FAILURE(RoundTrip(buffer, 2 * kStride, 1234));
  ASSERT_NO_FATAL_FAILURE(Grow(2, 1024));
  buffer = loom_runtime_rows_buffer(&rows_, LOOM_RUNTIME_ROWS_STREAM);
  ASSERT_NO_FATAL_FAILURE(CheckRetained(buffer, 2 * kStride, 1234));
  ASSERT_NO_FATAL_FAILURE(Release(2));
}

}  // namespace
