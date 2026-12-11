// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/ring_plan.h"

#include <memory>

#include "iree/testing/gtest.h"

namespace {

class RingPlanTest : public ::testing::Test {
 protected:
  uint64_t Placed(iree_host_size_t shard, uint64_t submission,
                  uint64_t ready) {
    return loom_serve_text_ring_plans_placed(plans_.get(), 2, shard,
                                             submission, ready,
                                             occupants_[shard]);
  }
  bool Submitted(iree_host_size_t shard, uint64_t submission, uint64_t plan,
                 iree_host_size_t* peer) {
    return loom_serve_text_ring_plans_submitted(plans_.get(), shard,
                                                submission, plan, peer);
  }

  std::unique_ptr<loom_serve_text_ring_plans_t> plans_ =
      std::make_unique<loom_serve_text_ring_plans_t>();
  uint64_t occupants_[2][64] = {};
};

// A shard can ask more than once before it submits: it may hold a pass for
// arrivals, defer, or find nothing to run. A peer that closes the pass in
// between has planned the same submission on the answer it got, so the shard
// asking again gets that answer too.
TEST_F(RingPlanTest, AnAskRepeatedAfterAPeerClosedThePassSeesTheSameAnswer) {
  iree_host_size_t peer = 0;
  EXPECT_EQ(Placed(0, 1, 0b1), 0u);
  EXPECT_EQ(Placed(1, 1, 0b1), 0b1u);
  ASSERT_TRUE(Submitted(1, 1, /*plan=*/100, &peer));
  EXPECT_EQ(Placed(0, 1, 0b1), 0b1u);
  EXPECT_TRUE(Submitted(0, 1, /*plan=*/100, &peer));
}

// A shard that submitted on the older answer keeps it for that submission.
TEST_F(RingPlanTest, ASubmissionMadeBeforeAPassClosedKeepsItsAnswer) {
  iree_host_size_t peer = 0;
  EXPECT_EQ(Placed(0, 1, 0b1), 0u);
  ASSERT_TRUE(Submitted(0, 1, /*plan=*/100, &peer));
  EXPECT_EQ(Placed(1, 1, 0b1), 0u);
  EXPECT_TRUE(Submitted(1, 1, /*plan=*/100, &peer));
  EXPECT_EQ(Placed(0, 2, 0b1), 0b1u);
  EXPECT_EQ(Placed(1, 2, 0b1), 0b1u);
}

// A shard with work in flight skips passes its peer plans in. A row both had
// ready enters at the same submission on each, however far apart they ask.
TEST_F(RingPlanTest, AShardAheadAdmitsARowAtTheSubmissionItsPeerDoes) {
  iree_host_size_t peer = 0;
  ASSERT_TRUE(Submitted(0, 4, /*plan=*/40, &peer));
  EXPECT_EQ(Placed(0, 5, 0b1), 0u);
  ASSERT_TRUE(Submitted(0, 5, /*plan=*/50, &peer));
  EXPECT_EQ(Placed(1, 3, 0b1), 0u);
  EXPECT_EQ(Placed(1, 4, 0b1), 0u);
  EXPECT_EQ(Placed(1, 5, 0b1), 0u);
  EXPECT_EQ(Placed(0, 6, 0b1), 0b1u);
  EXPECT_EQ(Placed(1, 6, 0b1), 0b1u);
}

TEST_F(RingPlanTest, ADifferentPlanForTheSameSubmissionNamesItsFirstShard) {
  iree_host_size_t peer = 0;
  ASSERT_TRUE(Submitted(0, 1, 11, &peer));
  EXPECT_FALSE(Submitted(1, 1, 12, &peer));
  EXPECT_EQ(peer, 0u);
  ASSERT_TRUE(Submitted(1, 2, 13, &peer));
  EXPECT_TRUE(Submitted(0, 2, 13, &peer));
}

// A row both shards had ready enters only while it holds the occupant both
// published: a shard that has since moved the row to a new request, or to a
// new residency of the same one, must not enter it on the old publication.
TEST_F(RingPlanTest, ARowEntersOnlyWithTheOccupantEveryShardPublished) {
  occupants_[0][0] = occupants_[1][0] = 7;
  EXPECT_EQ(Placed(0, 1, 0b1), 0u);
  EXPECT_EQ(Placed(1, 1, 0b1), 0b1u);
  occupants_[1][0] = 8;
  EXPECT_EQ(Placed(1, 1, 0b1), 0u);
  EXPECT_EQ(Placed(0, 1, 0b1), 0u);
  occupants_[0][0] = 8;
  EXPECT_EQ(Placed(0, 1, 0b1), 0u);
  EXPECT_EQ(Placed(1, 1, 0b1), 0b1u);
  EXPECT_EQ(Placed(0, 1, 0b1), 0b1u);
}

}  // namespace
