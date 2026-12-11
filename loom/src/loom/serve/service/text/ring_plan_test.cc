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
  bool Submitted(iree_host_size_t shard, uint64_t submission, uint64_t plan,
                 iree_host_size_t* peer) {
    return loom_serve_text_ring_plans_submitted(plans_.get(), shard,
                                                submission, plan, peer);
  }

  std::unique_ptr<loom_serve_text_ring_plans_t> plans_ =
      std::make_unique<loom_serve_text_ring_plans_t>();
};

TEST_F(RingPlanTest, ADifferentPlanForTheSameSubmissionNamesItsFirstShard) {
  iree_host_size_t peer = 0;
  ASSERT_TRUE(Submitted(0, 1, 11, &peer));
  EXPECT_FALSE(Submitted(1, 1, 12, &peer));
  EXPECT_EQ(peer, 0u);
  ASSERT_TRUE(Submitted(1, 2, 13, &peer));
  EXPECT_TRUE(Submitted(0, 2, 13, &peer));
}

}  // namespace
