// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/serve/server/model_registration.h"
#include "loom/serve/service/text/shard.h"

namespace {

TEST(ShardRingFailureTest, OneShardFailureStopsTheRingUntilEveryShardLeaves) {
  loom_serve_shard_ring_t* ring = nullptr;
  IREE_ASSERT_OK(loom_serve_shard_ring_allocate(nullptr, nullptr,
                                                iree_allocator_system(), &ring));
  const auto* vtable = loom_serve_shard_ring_text_vtable();
  iree_host_size_t shard = 0;
  iree_status_code_t code = IREE_STATUS_OK;
  EXPECT_FALSE(vtable->failed(ring, &shard, &code));
  int peer = 0;
  loom_serve_shard_ring_set_member(ring, 0, {.self = &peer});
  loom_serve_shard_ring_set_member(ring, 1, {.self = &peer});
  vtable->fail(ring, 1, IREE_STATUS_RESOURCE_EXHAUSTED);
  vtable->fail(ring, 0, IREE_STATUS_UNAVAILABLE);
  ASSERT_TRUE(vtable->failed(ring, &shard, &code));
  EXPECT_EQ(shard, 1u);
  EXPECT_EQ(code, IREE_STATUS_RESOURCE_EXHAUSTED);
  loom_serve_shard_ring_set_member(ring, 1, {});
  EXPECT_TRUE(vtable->failed(ring, &shard, &code));
  loom_serve_shard_ring_set_member(ring, 0, {});
  EXPECT_FALSE(vtable->failed(ring, &shard, &code));
  loom_serve_shard_ring_free(ring);
}

TEST(ShardRingFailureTest, SuspendingARequestNoShardHoldsLeavesTheRingHealthy) {
  loom_serve_shard_ring_t* ring = nullptr;
  IREE_ASSERT_OK(loom_serve_shard_ring_allocate(
      nullptr, nullptr, iree_allocator_system(), &ring));
  const auto* vtable = loom_serve_shard_ring_text_vtable();
  vtable->suspend(ring, 7, 3, 0);
  uint64_t submission = 0;
  uint64_t beneficiary = 0;
  EXPECT_FALSE(vtable->suspended(ring, 7, 0, &submission, &beneficiary));
  iree_host_size_t shard = 0;
  iree_status_code_t code = IREE_STATUS_OK;
  EXPECT_FALSE(vtable->failed(ring, &shard, &code));
  vtable->resumed(ring, 7, 0);
  loom_serve_shard_ring_free(ring);
}

TEST(ShardRingFailureTest, ASubmissionPlannedDifferentlyFailsTheRing) {
  loom_serve_shard_ring_t* ring = nullptr;
  IREE_ASSERT_OK(loom_serve_shard_ring_allocate(
      nullptr, nullptr, iree_allocator_system(), &ring));
  const auto* vtable = loom_serve_shard_ring_text_vtable();
  int peer = 0;
  loom_serve_shard_ring_set_member(ring, 0, {.self = &peer});
  loom_serve_shard_ring_set_member(ring, 1, {.self = &peer});
  EXPECT_TRUE(vtable->submitted(ring, 0, 1, 41));
  EXPECT_TRUE(vtable->submitted(ring, 1, 1, 41));
  EXPECT_TRUE(vtable->submitted(ring, 1, 2, 42));
  iree_host_size_t shard = 0;
  iree_status_code_t code = IREE_STATUS_OK;
  EXPECT_FALSE(vtable->failed(ring, &shard, &code));
  EXPECT_FALSE(vtable->submitted(ring, 0, 2, 43));
  ASSERT_TRUE(vtable->failed(ring, &shard, &code));
  EXPECT_EQ(shard, 0u);
  EXPECT_EQ(code, IREE_STATUS_DATA_LOSS);
  loom_serve_shard_ring_set_member(ring, 0, {});
  loom_serve_shard_ring_set_member(ring, 1, {});
  EXPECT_FALSE(vtable->failed(ring, &shard, &code));
  EXPECT_TRUE(vtable->submitted(ring, 0, 1, 7));
  EXPECT_TRUE(vtable->submitted(ring, 1, 1, 7));
  loom_serve_shard_ring_free(ring);
}

}  // namespace
