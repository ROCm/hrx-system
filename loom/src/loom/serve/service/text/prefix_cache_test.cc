// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/prefix_cache.h"

#include <array>

#include "loom/runtime/device/pool.h"
#include "loom/runtime/execution/workspace.h"
#include "loom/serve/service/text/service_test_fixture.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::SourceTextServiceTest;

class PrefixCacheTest : public SourceTextServiceTest {
 protected:
  void TearDown() override {
    loom_serve_text_prefix_cache_reset(&cache_, IREE_STATUS_OK);
    loom_serve_text_prefix_cache_deinitialize(&cache_);
    SourceTextServiceTest::TearDown();
  }

  void InitializeCache(iree_host_size_t capacity) {
    IREE_ASSERT_OK(loom_serve_text_prefix_cache_initialize(
        capacity, host_allocator_, &cache_));
  }

  void PrepareRow(iree_host_size_t index, loom_serve_text_row_t** out_row) {
    *out_row = loom_serve_text_model_row(model_, index);
    bool admitted = false;
    IREE_ASSERT_OK(loom_serve_text_row_try_reserve(
        *out_row, LOOM_SERVE_TEXT_RESERVE_FRESH, nullptr, 32, &admitted));
    ASSERT_TRUE(admitted);
  }

  template <size_t N>
  void Append(loom_serve_text_row_t* row, const std::array<int32_t, N>& tokens,
              iree_host_size_t offset, iree_host_size_t count) {
    IREE_ASSERT_OK(
        loom_serve_text_row_prefill(row, count, tokens.data() + offset));
  }

  template <size_t N>
  void Submit(loom_serve_text_row_t* row, const std::array<int32_t, N>& tokens,
              iree_host_size_t count, iree_host_size_t capture_start,
              iree_host_size_t extension_start,
              loom_serve_text_prefix_request_t* request,
              const loom_serve_text_prefix_entry_t* protected_entry,
              bool* out_submitted, bool* out_evicted) {
    loom_runtime_execution_frontier_t frontier;
    IREE_ASSERT_OK(loom_serve_text_prefix_cache_submit(
        &cache_, &chat_, row, count, tokens.data(), capture_start,
        extension_start, request, protected_entry, out_evicted, &frontier));
    *out_submitted = frontier.semaphores[0] != nullptr;
    if (*out_submitted) {
      for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(frontier.semaphores);
           ++i) {
        IREE_ASSERT_OK(loom_runtime_workspace_wait(
            loom_runtime_pool_workspace(storage_owner_), frontier.semaphores[i],
            frontier.values[i]));
      }
    }
  }

  loom_serve_text_chat_t chat_ = {};
  loom_serve_text_prefix_cache_t cache_ = {};
};

TEST_F(PrefixCacheTest,
       SemanticWindowAdvancesUnsharedFrontierAndReusesLateEndpoint) {
  InitializeCache(1);
  const std::array<int32_t, 14> tokens = {0, 1, 2, 0, 1, 2, 0,
                                          1, 2, 0, 1, 2, 0, 1};
  loom_serve_text_row_t* row = nullptr;
  ASSERT_NO_FATAL_FAILURE(PrepareRow(0, &row));
  loom_serve_text_prefix_request_t request;
  loom_serve_text_prefix_request_initialize(nullptr, &request);
  bool submitted = false, evicted = false;

  Append(row, tokens, 0, 2);
  Submit(row, tokens, 2, 4, 10, &request, nullptr, &submitted, &evicted);
  EXPECT_FALSE(submitted);
  EXPECT_EQ(cache_.count, 0u);

  // The checkpoint is the first natural boundary crossing the semantic
  // threshold, not an extra model traversal at exactly four tokens.
  Append(row, tokens, 2, 3);
  Submit(row, tokens, 5, 4, 10, &request, nullptr, &submitted, &evicted);
  ASSERT_TRUE(submitted);
  ASSERT_EQ(cache_.count, 1u);
  EXPECT_EQ(cache_.entries[0].count, 5u);
  const uint64_t first_incarnation = cache_.entries[0].incarnation;

  Append(row, tokens, 5, 3);
  Submit(row, tokens, 8, 4, 10, &request, nullptr, &submitted, &evicted);
  EXPECT_FALSE(submitted);
  EXPECT_EQ(cache_.entries[0].count, 5u);

  Append(row, tokens, 8, 4);
  Submit(row, tokens, 12, 4, 10, &request, nullptr, &submitted, &evicted);
  ASSERT_TRUE(submitted);
  EXPECT_TRUE(evicted);
  EXPECT_EQ(cache_.entries[0].count, 12u);
  EXPECT_NE(cache_.entries[0].incarnation, first_incarnation);

  auto divergent = tokens;
  divergent[12] = 2;
  loom_serve_text_prefix_entry_t* selected = loom_serve_text_prefix_cache_find(
      &cache_, &chat_, divergent.size(), divergent.data());
  ASSERT_EQ(selected, &cache_.entries[0]);
  EXPECT_EQ(selected->count, 12u);

  // Restore the selected endpoint and branch from it, proving the late record
  // contains the intended model state rather than only matching host metadata.
  loom_serve_text_row_t* branch = loom_serve_text_model_row(model_, 1);
  bool admitted = false;
  IREE_ASSERT_OK(loom_serve_text_row_try_reserve(
      branch, LOOM_SERVE_TEXT_RESERVE_CHECKPOINT, selected->state, 32,
      &admitted));
  ASSERT_TRUE(admitted);
  Append(branch, divergent, 12, 1);
  Oracle oracle;
  for (iree_host_size_t i = 0; i < 13; ++i) {
    oracle.Consume(divergent[i]);
  }
  EXPECT_EQ(loom_serve_text_row_token(branch), oracle.Predict());
}

TEST_F(PrefixCacheTest, SharedOrProtectedRequestFrontierCannotAdvance) {
  const std::array<int32_t, 12> tokens = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2};
  for (bool shared : std::array{false, true}) {
    SCOPED_TRACE(shared ? "shared" : "protected");
    InitializeCache(1);
    loom_serve_text_row_t* row = nullptr;
    ASSERT_NO_FATAL_FAILURE(PrepareRow(shared ? 1 : 0, &row));
    loom_serve_text_prefix_request_t request;
    loom_serve_text_prefix_request_initialize(nullptr, &request);
    bool submitted = false, evicted = false;
    Append(row, tokens, 0, 5);
    Submit(row, tokens, 5, 4, 10, &request, nullptr, &submitted, &evicted);
    ASSERT_TRUE(submitted);
    loom_serve_text_prefix_entry_t* entry = &cache_.entries[0];
    const uint64_t incarnation = entry->incarnation;
    if (shared) {
      loom_serve_text_prefix_cache_touch(&cache_, entry);
    }
    Append(row, tokens, 5, 7);
    Submit(row, tokens, 12, 4, 10, &request, shared ? nullptr : entry,
           &submitted, &evicted);
    EXPECT_FALSE(submitted);
    EXPECT_FALSE(evicted);
    EXPECT_EQ(entry->count, 5u);
    EXPECT_EQ(entry->incarnation, incarnation);

    loom_serve_text_prefix_cache_reset(&cache_, IREE_STATUS_OK);
    loom_serve_text_prefix_cache_deinitialize(&cache_);
    IREE_ASSERT_OK(loom_serve_text_row_reset(row));
  }
}

TEST_F(PrefixCacheTest, EvictedRequestFrontierWaitsForLateThreshold) {
  InitializeCache(1);
  const std::array<int32_t, 12> tokens = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2};
  loom_serve_text_row_t* row = nullptr;
  ASSERT_NO_FATAL_FAILURE(PrepareRow(0, &row));
  loom_serve_text_prefix_request_t request;
  loom_serve_text_prefix_request_initialize(nullptr, &request);
  bool submitted = false, evicted = false;
  Append(row, tokens, 0, 5);
  Submit(row, tokens, 5, 4, 10, &request, nullptr, &submitted, &evicted);
  ASSERT_TRUE(submitted);

  loom_serve_text_prefix_cache_release(&cache_, &cache_.entries[0]);
  Append(row, tokens, 5, 3);
  Submit(row, tokens, 8, 4, 10, &request, nullptr, &submitted, &evicted);
  EXPECT_FALSE(submitted);
  EXPECT_EQ(cache_.count, 0u);

  Append(row, tokens, 8, 4);
  Submit(row, tokens, 12, 4, 10, &request, nullptr, &submitted, &evicted);
  EXPECT_TRUE(submitted);
  EXPECT_EQ(cache_.entries[0].count, 12u);
}

TEST_F(PrefixCacheTest,
       ReincarnatedSlotDoesNotImpersonateRestoredRequestFrontier) {
  InitializeCache(1);
  const std::array<int32_t, 12> tokens = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2};
  loom_serve_text_row_t* producer = nullptr;
  ASSERT_NO_FATAL_FAILURE(PrepareRow(0, &producer));
  loom_serve_text_prefix_request_t producer_request;
  loom_serve_text_prefix_request_initialize(nullptr, &producer_request);
  bool submitted = false, evicted = false;
  Append(producer, tokens, 0, 5);
  Submit(producer, tokens, 5, 4, 10, &producer_request, nullptr, &submitted,
         &evicted);
  ASSERT_TRUE(submitted);
  loom_serve_text_prefix_entry_t* entry = &cache_.entries[0];

  // Admission touches the selected endpoint before the active request records
  // its unowned restored provenance.
  loom_serve_text_prefix_cache_touch(&cache_, entry);
  loom_serve_text_prefix_request_t restored_request;
  loom_serve_text_prefix_request_initialize(entry, &restored_request);
  loom_serve_text_row_t* restored = loom_serve_text_model_row(model_, 1);
  bool admitted = false;
  IREE_ASSERT_OK(loom_serve_text_row_try_reserve(
      restored, LOOM_SERVE_TEXT_RESERVE_CHECKPOINT, entry->state, 32,
      &admitted));
  ASSERT_TRUE(admitted);

  const uint64_t restored_incarnation = entry->incarnation;
  loom_serve_text_prefix_cache_release(&cache_, entry);
  loom_serve_text_row_t* replacement = nullptr;
  ASSERT_NO_FATAL_FAILURE(PrepareRow(2, &replacement));
  loom_serve_text_prefix_request_t replacement_request;
  loom_serve_text_prefix_request_initialize(nullptr, &replacement_request);
  Append(replacement, tokens, 0, 5);
  Submit(replacement, tokens, 5, 4, 10, &replacement_request, nullptr,
         &submitted, &evicted);
  ASSERT_TRUE(submitted);
  ASSERT_NE(entry->incarnation, restored_incarnation);
  const uint64_t replacement_incarnation = entry->incarnation;

  Append(restored, tokens, 5, 7);
  Submit(restored, tokens, 12, 9, 10, &restored_request, nullptr, &submitted,
         &evicted);
  EXPECT_FALSE(submitted);
  EXPECT_FALSE(evicted);
  EXPECT_EQ(entry->count, 5u);
  EXPECT_EQ(entry->incarnation, replacement_incarnation);
}

TEST_F(PrefixCacheTest, CanCaptureFollowsMinimumGainAndSlotOwnership) {
  const std::array<int32_t, 16> tokens = {0, 1, 2, 0, 1, 2, 0, 1,
                                          2, 0, 1, 2, 0, 1, 2, 0};
  // Single-slot cache: cold capture allowed, sub-block gain rejected, sole
  // restored root preserved rather than overwritten.
  InitializeCache(1);
  loom_serve_text_row_t* row = nullptr;
  ASSERT_NO_FATAL_FAILURE(PrepareRow(0, &row));
  loom_serve_text_prefix_request_t cold_request;
  loom_serve_text_prefix_request_initialize(nullptr, &cold_request);
  EXPECT_TRUE(loom_serve_text_prefix_cache_can_capture(
      &cache_, &chat_, 6, tokens.data(), 4, &cold_request, nullptr));

  bool submitted = false, evicted = false;
  Append(row, tokens, 0, 6);
  Submit(row, tokens, 6, 6, 6, &cold_request, nullptr, &submitted, &evicted);
  ASSERT_TRUE(submitted);
  loom_serve_text_prefix_entry_t* root = &cache_.entries[0];

  // Exact duplicate and sub-block gain over an existing ancestor are rejected.
  EXPECT_FALSE(loom_serve_text_prefix_cache_can_capture(
      &cache_, &chat_, 6, tokens.data(), 4, &cold_request, nullptr));
  EXPECT_FALSE(loom_serve_text_prefix_cache_can_capture(
      &cache_, &chat_, 9, tokens.data(), 4, &cold_request, nullptr));
  // Unchanged created entry can advance once gain >= block_size.
  EXPECT_TRUE(loom_serve_text_prefix_cache_can_capture(
      &cache_, &chat_, 10, tokens.data(), 4, &cold_request, nullptr));
  // Protected created entry cannot advance.
  EXPECT_FALSE(loom_serve_text_prefix_cache_can_capture(
      &cache_, &chat_, 10, tokens.data(), 4, &cold_request, root));

  // A follow-up request restoring the sole root in a 1-slot cache must not
  // claim a slot (preserving the sole root).
  loom_serve_text_prefix_cache_touch(&cache_, root);
  loom_serve_text_prefix_request_t follow_request;
  loom_serve_text_prefix_request_initialize(root, &follow_request);
  EXPECT_FALSE(loom_serve_text_prefix_cache_can_capture(
      &cache_, &chat_, 12, tokens.data(), 4, &follow_request, nullptr));

  // Two-slot cache: free slot accepts the follow-up; once full, a restored
  // descendant with an earlier root can advance in place unless shared.
  loom_serve_text_prefix_cache_reset(&cache_, IREE_STATUS_OK);
  loom_serve_text_prefix_cache_deinitialize(&cache_);
  IREE_ASSERT_OK(loom_serve_text_row_reset(row));
  InitializeCache(2);
  ASSERT_NO_FATAL_FAILURE(PrepareRow(0, &row));
  loom_serve_text_prefix_request_initialize(nullptr, &cold_request);
  Append(row, tokens, 0, 5);
  Submit(row, tokens, 5, 5, 5, &cold_request, nullptr, &submitted, &evicted);
  ASSERT_TRUE(submitted);
  root = &cache_.entries[0];

  loom_serve_text_prefix_cache_touch(&cache_, root);
  loom_serve_text_prefix_request_initialize(root, &follow_request);
  EXPECT_TRUE(loom_serve_text_prefix_cache_can_capture(
      &cache_, &chat_, 10, tokens.data(), 4, &follow_request, nullptr));
  Append(row, tokens, 5, 5);
  Submit(row, tokens, 10, 10, 10, &follow_request, nullptr, &submitted,
         &evicted);
  ASSERT_TRUE(submitted);
  ASSERT_EQ(cache_.count, 2u);
  loom_serve_text_prefix_entry_t* tip = &cache_.entries[1];

  loom_serve_text_prefix_cache_touch(&cache_, tip);
  loom_serve_text_prefix_request_t turn3;
  loom_serve_text_prefix_request_initialize(tip, &turn3);
  EXPECT_TRUE(loom_serve_text_prefix_cache_can_capture(
      &cache_, &chat_, 14, tokens.data(), 4, &turn3, nullptr));
  // Sharing tip with another request prevents turn3 from replacing it.
  loom_serve_text_prefix_cache_touch(&cache_, tip);
  EXPECT_FALSE(loom_serve_text_prefix_cache_can_capture(
      &cache_, &chat_, 14, tokens.data(), 4, &turn3, nullptr));
}

}  // namespace
