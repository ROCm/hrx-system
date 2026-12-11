// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/prefix_cache.h"

#include <cstring>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

class PrefixCacheTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(loom_serve_text_prefix_cache_initialize(
        2, iree_allocator_system(), &cache_));
  }

  void TearDown() override {
    loom_serve_text_prefix_cache_reset(&cache_, IREE_STATUS_OK);
    loom_serve_text_prefix_cache_deinitialize(&cache_);
  }

  // Adds a parked frontier of tokens as the newest, with no snapshot.
  void AddParked(const std::vector<int32_t>& tokens) {
    loom_serve_text_prefix_parked_t* parked = nullptr;
    IREE_ASSERT_OK(iree_allocator_malloc(cache_.host_allocator, sizeof(*parked),
                                         (void**)&parked));
    IREE_ASSERT_OK(iree_allocator_malloc(cache_.host_allocator,
                                         tokens.size() * sizeof(int32_t),
                                         (void**)&parked->tokens));
    memcpy(parked->tokens, tokens.data(), tokens.size() * sizeof(int32_t));
    parked->count = tokens.size();
    parked->next = cache_.parked;
    cache_.parked = parked;
  }

  std::vector<iree_host_size_t> ParkedCounts() const {
    std::vector<iree_host_size_t> counts;
    for (const loom_serve_text_prefix_parked_t* parked = cache_.parked; parked;
         parked = parked->next) {
      counts.push_back(parked->count);
    }
    return counts;
  }

  loom_serve_text_prefix_cache_t cache_ = {};
};

// Each epoch of one prompt extends the frontier parked earlier in the same
// prompt, so no epoch before the extension point captures again.
TEST_F(PrefixCacheTest, AParkedAncestorDeclinesCapturesBeforeTheExtension) {
  const std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  AddParked({1, 2, 3});
  const loom_serve_text_chat_t chat = {};
  for (iree_host_size_t count = 4; count < 9; ++count) {
    bool evicted = true;
    loom_runtime_execution_frontier_t frontier = {};
    IREE_ASSERT_OK(loom_serve_text_prefix_cache_submit(
        &cache_, &chat, /*row=*/nullptr, count, tokens.data(),
        /*restored_prefix_count=*/0, /*extension_start=*/9,
        /*protected_entry=*/nullptr, &evicted, &frontier));
    EXPECT_FALSE(evicted);
    EXPECT_EQ(frontier.semaphores[0], nullptr);
    EXPECT_EQ(cache_.count, 0u);
  }
}

// A parked frontier that already reaches the extension point declines it too.
TEST_F(PrefixCacheTest, AParkedAncestorPastTheExtensionDeclinesIt) {
  const std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6};
  AddParked({1, 2, 3, 4, 5});
  const loom_serve_text_chat_t chat = {};
  bool evicted = true;
  loom_runtime_execution_frontier_t frontier = {};
  IREE_ASSERT_OK(loom_serve_text_prefix_cache_submit(
      &cache_, &chat, /*row=*/nullptr, 6, tokens.data(),
      /*restored_prefix_count=*/0, /*extension_start=*/4,
      /*protected_entry=*/nullptr, &evicted, &frontier));
  EXPECT_EQ(frontier.semaphores[0], nullptr);
  EXPECT_EQ(cache_.count, 0u);
}

TEST_F(PrefixCacheTest, ParkedFrontiersAreCappedByCapacityNewestKept) {
  AddParked({1});
  AddParked({1, 2});
  AddParked({1, 2, 3});
  AddParked({1, 2, 3, 4});
  loom_serve_text_prefix_cache_trim_parked(&cache_);
  EXPECT_EQ(ParkedCounts(), (std::vector<iree_host_size_t>{4, 3}));
  loom_serve_text_prefix_cache_trim_parked(&cache_);
  EXPECT_EQ(ParkedCounts(), (std::vector<iree_host_size_t>{4, 3}));
}

}  // namespace
