// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/service_test_fixture.h"

namespace {

using loom_serve::testing::text::SourceTextServiceTest;

class SourceEncodingExecutionTest : public SourceTextServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = SourceTextServiceTest::ModelOptions();
    options.mode = LOOM_SERVE_TEXT_MODE_ENCODE;
    options.tokenizer_path = iree_string_view_empty();
    return options;
  }

  void TearDown() override {
    // Model retirement must not depend on separately retained outputs.
    SourceTextServiceTest::TearDown();
    for (auto* snapshot : snapshots_) {
      loom_serve_text_capture_snapshot_release(snapshot);
    }
    for (auto* capture : captures_) {
      loom_serve_text_capture_release(capture);
    }
  }

  void Wait(loom_runtime_execution_frontier_t ready) {
    for (size_t i = 0; i < IREE_ARRAYSIZE(ready.semaphores); ++i) {
      IREE_ASSERT_OK(loom_runtime_workspace_wait(
          loom_runtime_pool_workspace(storage_owner_), ready.semaphores[i],
          ready.values[i]));
    }
  }

  static uint32_t Hidden(const std::vector<int32_t>& tokens) {
    uint32_t value = 0;
    for (int32_t token : tokens) {
      value = (5 * value + token + 2) % 97;
    }
    return value;
  }

  static void Check(loom_serve_text_capture_snapshot_t* snapshot, size_t span,
                    uint32_t hidden) {
    const auto bytes = loom_serve_text_capture_snapshot_span(snapshot, span);
    ASSERT_EQ(bytes.data_length, 4u);
    // Source order, not native tensor interpretation: high half precedes low.
    EXPECT_EQ(iree_unaligned_load_le_u16(bytes.data), hidden >> 16);
    EXPECT_EQ(iree_unaligned_load_le_u16(bytes.data + 2), hidden & 0xFFFF);
  }

  // Owned outputs deliberately outlive their producer and subsequent epochs.
  loom_serve_text_capture_t* captures_[2] = {};
  // Owned downloaded payloads survive independent device capture release.
  loom_serve_text_capture_snapshot_t* snapshots_[2] = {};
};

TEST_F(SourceEncodingExecutionTest, KnownInputOutputOutlivesEpochAndModel) {
  EXPECT_EQ(loom_serve_text_model_tokenizer(model_), nullptr);
  const std::vector<int32_t> prefix = {0, 1, 2, 0, 1, 1, 0, 0, 2, 1, 0};
  const loom_serve_text_span_t first = {0, prefix.size(), prefix.data(), 0};
  loom_runtime_execution_frontier_t ready;
  IREE_ASSERT_OK(loom_serve_text_model_submit_epoch(
      model_, 1, &first, nullptr, nullptr, &captures_[0], &ready));
  ASSERT_NO_FATAL_FAILURE(Wait(ready));
  loom_serve_text_result_t progress[2] = {};
  IREE_ASSERT_OK(loom_serve_text_model_complete_epoch(model_, progress));
  EXPECT_EQ(progress[0].consumed_count, 11u);
  EXPECT_EQ(progress[0].known_count, 11u);
  EXPECT_EQ(progress[0].output_count, 0u);
  auto* row = loom_serve_text_model_row(model_, 0);
  EXPECT_EQ(loom_serve_text_row_position(row), 11u);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        loom_serve_text_row_submit_decode(row, &ready));

  const int32_t appended = 1;
  const std::vector<int32_t> peer = {2, 2, 0};
  const loom_serve_text_span_t next[] = {{1, peer.size(), peer.data(), 0},
                                         {0, 1, &appended, 0}};
  IREE_ASSERT_OK(loom_serve_text_model_submit_epoch(
      model_, 2, next, nullptr, nullptr, &captures_[1], &ready));
  ASSERT_NO_FATAL_FAILURE(Wait(ready));
  IREE_ASSERT_OK(loom_serve_text_model_complete_epoch(model_, progress));
  EXPECT_EQ(progress[0].consumed_count, 3u);
  EXPECT_EQ(progress[1].consumed_count, 1u);
  EXPECT_EQ(progress[0].output_count, 0u);
  EXPECT_EQ(progress[1].output_count, 0u);
  EXPECT_EQ(loom_serve_text_row_position(row), 12u);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        loom_serve_text_row_submit_decode(row, &ready));

  // This frees source code, parameters, KV, and reusable residual storage.
  // Only independently allocated captures remain; downloading does not need
  // a model pointer or a live row, and the first epoch was not overwritten.
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  auto* cache = loom_runtime_pool_residency_cache(storage_owner_);
  EXPECT_EQ(loom_runtime_residency_cache_is_pending(cache),
            loom_runtime_pool_memory(storage_owner_) != nullptr);
  for (size_t i = 0; i < 2; ++i) {
    IREE_ASSERT_OK(
        loom_serve_text_capture_download(captures_[i], &snapshots_[i], &ready));
    loom_serve_text_capture_release(captures_[i]);
    captures_[i] = nullptr;
    ASSERT_NO_FATAL_FAILURE(Wait(ready));
  }
  auto full = prefix;
  full.push_back(appended);
  ASSERT_NO_FATAL_FAILURE(Check(snapshots_[0], 0, Hidden(prefix)));
  ASSERT_NO_FATAL_FAILURE(Check(snapshots_[1], 0, Hidden(peer)));
  ASSERT_NO_FATAL_FAILURE(Check(snapshots_[1], 1, Hidden(full)));
}

TEST_F(SourceEncodingExecutionTest, ReservedRowAdmitsOnlyItsChosenDestination) {
  auto* row = loom_serve_text_model_row(model_, 0);
  bool reserved = false;
  IREE_ASSERT_OK(loom_serve_text_row_try_reserve(
      row, LOOM_SERVE_TEXT_RESERVE_FRESH, nullptr, 3, &reserved));
  ASSERT_TRUE(reserved);
  const int32_t token = 1;
  const loom_serve_text_span_t span = {0, 1, &token, 0};
  loom_runtime_execution_frontier_t ready;
  loom_runtime_residency_admission_t admission;
  auto* pool = loom_runtime_pool_memory(storage_owner_);
  loom_runtime_storage_statistics_t statistics = {};
  auto release = [](loom_runtime_virtual_buffer_t* buffer) {
    IREE_EXPECT_OK(loom_runtime_virtual_buffer_free(buffer));
  };
  std::unique_ptr<loom_runtime_virtual_buffer_t, decltype(release)> peer(
      nullptr, release);
  if (pool) {
    ASSERT_NO_FATAL_FAILURE(ResetWorkspaceBacking());
    const uint64_t remaining = loom_runtime_memory_pool_limit(pool) -
                               loom_runtime_memory_pool_live_bytes(pool);
    loom_runtime_virtual_buffer_t* buffer = nullptr;
    IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
        pool, loom_runtime_pool_state_geometry(storage_owner_), remaining, 16,
        &statistics, &buffer));
    peer.reset(buffer);
    IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(buffer, 0, remaining));
    IREE_ASSERT_OK(loom_serve_text_model_try_submit_epoch(
        model_, 1, &span, nullptr, nullptr, &admission, &captures_[0], &ready));
    ASSERT_EQ(admission, LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY);
    EXPECT_EQ(captures_[0], nullptr);
    EXPECT_EQ(loom_serve_text_row_position(row), 0u);
  }
  IREE_ASSERT_OK(loom_serve_text_model_try_submit_snapshot(
      model_, 1, &span, &admission, &snapshots_[0], &ready));
  ASSERT_EQ(admission, LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED);
  ASSERT_NO_FATAL_FAILURE(Wait(ready));
  IREE_ASSERT_OK(loom_serve_text_model_complete_epoch(model_, nullptr));
  if (pool) {
    peer.reset();
    IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));
  }

  // Retire two independent producers under the same live row pin.
  for (auto& capture : captures_) {
    IREE_ASSERT_OK(loom_serve_text_model_submit_epoch(
        model_, 1, &span, nullptr, nullptr, &capture, &ready));
    ASSERT_NO_FATAL_FAILURE(Wait(ready));
    IREE_ASSERT_OK(loom_serve_text_model_complete_epoch(model_, nullptr));
    loom_serve_text_capture_release(capture);
    capture = nullptr;
    EXPECT_FALSE(loom_runtime_residency_cache_is_pending(
        loom_runtime_pool_residency_cache(storage_owner_)));
  }
  EXPECT_EQ(loom_serve_text_row_position(row), 3u);
  ASSERT_NO_FATAL_FAILURE(Check(snapshots_[0], 0, Hidden({1})));
}

TEST_F(SourceEncodingExecutionTest, SelectionRejectsBeforeMutation) {
  const int32_t token = 0;
  loom_runtime_execution_frontier_t ready;
  const auto initial = loom_serve_text_model_pool_usage(model_);
  for (uint32_t flags : {uint32_t{LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT},
                         uint32_t{LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT |
                                  LOOM_SERVICE_TEXT_SPAN_FLAG_PROPOSE}}) {
    const loom_serve_text_span_t span = {0, 1, &token, flags};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_model_submit_epoch(model_, 1, &span, nullptr, nullptr,
                                           &captures_[0], &ready));
    EXPECT_EQ(captures_[0], nullptr);
    EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available,
              initial.available);
    EXPECT_EQ(
        loom_serve_text_row_position(loom_serve_text_model_row(model_, 0)), 0u);
  }
}

}  // namespace
