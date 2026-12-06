// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/serve/service/text/model_instance.h"
#include "loom/serve/service/text/prefix_cache.h"

namespace {

iree_status_t RejectAllocation(void* self, iree_allocator_command_t command,
                               const void* params, void** inout_ptr) {
  ++*static_cast<size_t*>(self);
  return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED);
}

TEST(RawCacheTest, RejectsAdvancedRowBeforeAllocatingOrPinning) {
  constexpr int32_t tokens[] = {0, 1, 2, 0};
  loom_serve_text_state_row_t state = {};
  state.position = IREE_ARRAYSIZE(tokens) + 1;
  loom_serve_text_row_t row = {};
  row.state = &state;
  loom_serve_text_prefix_entry_t entry = {};
  size_t allocations = 0;
  loom_serve_text_prefix_cache_t cache = {
      .host_allocator = {.self = &allocations, .ctl = RejectAllocation},
      .entries = &entry,
      .capacity = 1,
      .serial = 9,
  };
  loom_serve_text_chat_t chat = {};
  bool evicted = true;
  loom_runtime_execution_frontier_t frontier = {};
  frontier.values[0] = 1;
  IREE_ASSERT_OK(loom_serve_text_prefix_cache_submit(
      &cache, &chat, &row, IREE_ARRAYSIZE(tokens), tokens,
      IREE_ARRAYSIZE(tokens), nullptr, &evicted, &frontier));
  EXPECT_EQ(cache.count, 0u);
  EXPECT_EQ(cache.serial, 9u);
  EXPECT_EQ(allocations, 0u);
  EXPECT_EQ(entry.state, nullptr);
  EXPECT_EQ(entry.tokens, nullptr);
  EXPECT_FALSE(evicted);
  for (size_t i = 0; i < IREE_ARRAYSIZE(frontier.values); ++i) {
    EXPECT_EQ(frontier.semaphores[i], nullptr);
    EXPECT_EQ(frontier.values[i], 0u);
  }

  // The matching row remains eligible: it reaches allocation rather than
  // silently discarding a valid capture. A rejecting allocator keeps this
  // control independent of a loaded model or device execution.
  state.position = IREE_ARRAYSIZE(tokens);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_serve_text_prefix_cache_submit(
          &cache, &chat, &row, IREE_ARRAYSIZE(tokens), tokens,
          IREE_ARRAYSIZE(tokens), nullptr, &evicted, &frontier));
  EXPECT_EQ(allocations, 1u);
}

TEST(RawCacheTest, EosPolicyResetsBetweenRequests) {
  loom_serve_text_row_t row = {};
  row.transfer.progress[7] = 1;
  EXPECT_TRUE(loom_serve_text_row_is_eos(&row));
  loom_serve_text_row_set_ignore_eos(&row, true);
  EXPECT_FALSE(loom_serve_text_row_is_eos(&row));
  loom_serve_text_row_set_ignore_eos(&row, false);
  EXPECT_TRUE(loom_serve_text_row_is_eos(&row));
}

}  // namespace
