// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/ring_suspension.h"

#include <memory>

#include "iree/testing/gtest.h"

namespace {

constexpr uint64_t kTwoShards = 3;

class RingSuspensionTest : public ::testing::Test {
 protected:
  RingSuspensionTest()
      : suspensions_(std::make_unique<loom_serve_text_ring_suspensions_t>()) {}

  bool Suspended(uint64_t sequence, size_t shard, uint64_t* submission,
                 uint64_t* beneficiary = nullptr) {
    uint64_t ignored = 0;
    return loom_serve_text_ring_suspensions_lookup(
        suspensions_.get(), sequence, shard, submission,
        beneficiary ? beneficiary : &ignored);
  }

  std::unique_ptr<loom_serve_text_ring_suspensions_t> suspensions_;
};

TEST_F(RingSuspensionTest, EveryShardDropsTheRowTwoPastTheFurthestShard) {
  ASSERT_TRUE(loom_serve_text_ring_suspensions_suspend(suspensions_.get(), 7, 9,
                                                       40, kTwoShards));
  for (size_t shard = 0; shard < 2; ++shard) {
    uint64_t submission = 0;
    uint64_t beneficiary = 0;
    ASSERT_TRUE(Suspended(7, shard, &submission, &beneficiary));
    EXPECT_EQ(submission, 42u);
    EXPECT_EQ(beneficiary, 9u);
  }
  uint64_t submission = 0;
  EXPECT_FALSE(Suspended(8, 0, &submission));
  EXPECT_EQ(submission, 0u);
}

TEST_F(RingSuspensionTest, RepeatingASuspensionKeepsTheFirstSubmission) {
  ASSERT_TRUE(loom_serve_text_ring_suspensions_suspend(suspensions_.get(), 7, 9,
                                                       40, kTwoShards));
  ASSERT_TRUE(loom_serve_text_ring_suspensions_suspend(suspensions_.get(), 7,
                                                       11, 41, kTwoShards));
  uint64_t submission = 0;
  uint64_t beneficiary = 0;
  ASSERT_TRUE(Suspended(7, 1, &submission, &beneficiary));
  EXPECT_EQ(submission, 42u);
  EXPECT_EQ(beneficiary, 9u);
}

TEST_F(RingSuspensionTest, AResumedShardSeesNoSuspensionAndTheLastFreesIt) {
  ASSERT_TRUE(loom_serve_text_ring_suspensions_suspend(suspensions_.get(), 7, 9,
                                                       40, kTwoShards));
  loom_serve_text_ring_suspensions_settle(suspensions_.get(), 7, 0, kTwoShards);
  uint64_t submission = 0;
  EXPECT_FALSE(Suspended(7, 0, &submission));
  EXPECT_TRUE(Suspended(7, 1, &submission));
  // Until the peer settles, asking again changes nothing for either shard.
  ASSERT_TRUE(loom_serve_text_ring_suspensions_suspend(suspensions_.get(), 7, 9,
                                                       50, kTwoShards));
  EXPECT_FALSE(Suspended(7, 0, &submission));
  loom_serve_text_ring_suspensions_settle(suspensions_.get(), 7, 1, kTwoShards);
  EXPECT_FALSE(Suspended(7, 1, &submission));
  // Freed: a new suspension of the same request takes a new submission.
  ASSERT_TRUE(loom_serve_text_ring_suspensions_suspend(suspensions_.get(), 7, 9,
                                                       50, kTwoShards));
  ASSERT_TRUE(Suspended(7, 0, &submission));
  EXPECT_EQ(submission, 52u);
}

TEST_F(RingSuspensionTest, AShardThatAlreadyReleasedTheRequestIsSettled) {
  ASSERT_TRUE(loom_serve_text_ring_suspensions_suspend(suspensions_.get(), 7, 9,
                                                       40, /*held=*/1));
  uint64_t submission = 0;
  EXPECT_TRUE(Suspended(7, 0, &submission));
  EXPECT_FALSE(Suspended(7, 1, &submission));
  loom_serve_text_ring_suspensions_settle(suspensions_.get(), 7, 0, kTwoShards);
  ASSERT_TRUE(loom_serve_text_ring_suspensions_suspend(suspensions_.get(), 7, 9,
                                                       60, kTwoShards));
  ASSERT_TRUE(Suspended(7, 1, &submission));
  EXPECT_EQ(submission, 62u);
}

TEST_F(RingSuspensionTest, ARequestNoShardHoldsIsNotRecorded) {
  ASSERT_TRUE(loom_serve_text_ring_suspensions_suspend(suspensions_.get(), 7, 9,
                                                       40, /*held=*/0));
  uint64_t submission = 0;
  EXPECT_FALSE(Suspended(7, 0, &submission));
  EXPECT_FALSE(Suspended(7, 1, &submission));
}

TEST_F(RingSuspensionTest, ReleasingTheRowSettlesLikeAResume) {
  ASSERT_TRUE(loom_serve_text_ring_suspensions_suspend(suspensions_.get(), 7, 9,
                                                       40, kTwoShards));
  ASSERT_TRUE(loom_serve_text_ring_suspensions_suspend(suspensions_.get(), 8, 9,
                                                       40, kTwoShards));
  // Shard 0 resumes request 7 while shard 1 releases it, as a cancellation
  // does; request 8 is untouched.
  loom_serve_text_ring_suspensions_settle(suspensions_.get(), 7, 0, kTwoShards);
  loom_serve_text_ring_suspensions_settle(suspensions_.get(), 7, 1, kTwoShards);
  uint64_t submission = 0;
  EXPECT_FALSE(Suspended(7, 0, &submission));
  EXPECT_FALSE(Suspended(7, 1, &submission));
  EXPECT_TRUE(Suspended(8, 0, &submission));
  EXPECT_TRUE(Suspended(8, 1, &submission));
  loom_serve_text_ring_suspensions_settle(suspensions_.get(), 9, 0, kTwoShards);
}

TEST_F(RingSuspensionTest, AFullTableRecordsNothingAndSaysSo) {
  for (uint64_t i = 1; i <= LOOM_SERVE_TEXT_RING_SUSPENSION_CAPACITY; ++i) {
    ASSERT_TRUE(loom_serve_text_ring_suspensions_suspend(suspensions_.get(), i,
                                                         1000, 40, kTwoShards));
  }
  const uint64_t extra = LOOM_SERVE_TEXT_RING_SUSPENSION_CAPACITY + 1;
  EXPECT_FALSE(loom_serve_text_ring_suspensions_suspend(
      suspensions_.get(), extra, 1000, 40, kTwoShards));
  uint64_t submission = 0;
  EXPECT_FALSE(Suspended(extra, 0, &submission));
  // An existing entry is still found while the table is full.
  EXPECT_TRUE(loom_serve_text_ring_suspensions_suspend(suspensions_.get(), 3,
                                                       1000, 40, kTwoShards));
  loom_serve_text_ring_suspensions_settle(suspensions_.get(), 3, 0, kTwoShards);
  loom_serve_text_ring_suspensions_settle(suspensions_.get(), 3, 1, kTwoShards);
  EXPECT_TRUE(loom_serve_text_ring_suspensions_suspend(
      suspensions_.get(), extra, 1000, 40, kTwoShards));
}

}  // namespace
