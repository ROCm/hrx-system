// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amdgpu/planning/wait_actions.h"

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/target/arch/amdgpu/planning/wait_plan.h"

namespace loom {
namespace {

class AmdgpuWaitActionsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(32 * 1024, iree_allocator_system(),
                                     &pool_);
    iree_arena_initialize(&pool_, &arena_);
    iree_arena_initialize(&pool_, &transient_arena_);
    loom_amdgpu_wait_actions_initialize(&actions_);
  }

  void TearDown() override {
    iree_arena_deinitialize(&transient_arena_);
    iree_arena_deinitialize(&arena_);
    iree_arena_block_pool_deinitialize(&pool_);
  }

  // Producer i has its own reader at node 256+i. Return the progress the
  // planner can apply there, even if the physical wait moved earlier.
  uint16_t ReadLoad(uint32_t i, uint16_t target_count,
                    bool intervening_only = false,
                    loom_amdgpu_vmem_result_order_class_t order_class =
                        LOOM_AMDGPU_VMEM_RESULT_ORDER_NOSAMPLER) {
    loom_amdgpu_wait_plan_action_t action = {
        .kind = LOOM_AMDGPU_WAIT_PLAN_ACTION_PLANNED,
        .reason = LOOM_AMDGPU_WAIT_PLAN_REASON_SSA_USE,
        .counter_id = LOOM_AMDGPU_WAIT_COUNTER_VMEM_LOAD,
        .target_count = target_count,
        .block_index = 3,
        .node_index = 256 + i,
        .scheduled_ordinal = i,
        .producer_node = i,
        .consumer_node = 256 + i,
        .outstanding_before = 0,
    };
    IREE_EXPECT_OK(loom_amdgpu_wait_actions_append_load(
        &actions_, &action, /*maximum=*/62, order_class, intervening_only,
        &transient_arena_));
    return action.target_count;
  }

  // Shared backing pool for transient and retained action storage.
  iree_arena_block_pool_t pool_;
  // Arena owning the finalized action sequence.
  iree_arena_allocator_t arena_;
  // Arena owning sparse append segments.
  iree_arena_allocator_t transient_arena_;
  // Production action storage exercised by each test.
  loom_amdgpu_wait_actions_t actions_ = {};
};

TEST_F(AmdgpuWaitActionsTest, EmptyStreamPublishesEmptySequence) {
  IREE_ASSERT_OK(loom_amdgpu_wait_actions_finalize(&actions_, &arena_));
  EXPECT_EQ(actions_.actions, nullptr);
  EXPECT_EQ(actions_.action_count, 0u);
  EXPECT_EQ(actions_.hazard_event_count, 0u);
}

TEST_F(AmdgpuWaitActionsTest, FinalSequenceSurvivesTransientSegments) {
  constexpr uint32_t kActionCount = 400;
  iree_host_size_t expected_hazard_count = 0;
  for (uint32_t i = 0; i < kActionCount; ++i) {
    const bool is_planned = i % 3 == 0;
    const loom_amdgpu_wait_plan_action_t action = {
        /*kind=*/is_planned ? LOOM_AMDGPU_WAIT_PLAN_ACTION_PLANNED
                            : LOOM_AMDGPU_WAIT_PLAN_ACTION_EXPLICIT,
        /*reason=*/LOOM_AMDGPU_WAIT_PLAN_REASON_SSA_USE,
        /*counter_id=*/LOOM_AMDGPU_WAIT_COUNTER_VMEM_LOAD,
        /*target_count=*/static_cast<uint16_t>(i),
        /*block_index=*/i / 100,
        /*node_index=*/i,
        /*scheduled_ordinal=*/i % 100,
        /*producer_node=*/i + 1,
        /*consumer_node=*/i + 2,
        /*outstanding_before=*/i + 3,
    };
    if (is_planned) {
      ++expected_hazard_count;
    }
    IREE_ASSERT_OK(
        loom_amdgpu_wait_actions_append(&actions_, &action, &transient_arena_));
  }

  IREE_ASSERT_OK(loom_amdgpu_wait_actions_finalize(&actions_, &arena_));
  iree_arena_reset(&transient_arena_);

  ASSERT_EQ(actions_.action_count, kActionCount);
  EXPECT_EQ(actions_.hazard_event_count, expected_hazard_count);
  for (uint32_t i = 0; i < kActionCount; ++i) {
    SCOPED_TRACE(i);
    const loom_amdgpu_wait_plan_action_t& action = actions_.actions[i];
    EXPECT_EQ(action.target_count, i);
    EXPECT_EQ(action.block_index, i / 100);
    EXPECT_EQ(action.node_index, i);
    EXPECT_EQ(action.scheduled_ordinal, i % 100);
    EXPECT_EQ(action.producer_node, i + 1);
    EXPECT_EQ(action.consumer_node, i + 2);
    EXPECT_EQ(action.outstanding_before, i + 3);
  }
}

TEST_F(AmdgpuWaitActionsTest, EachGroupCoversItsActualReaders) {
  for (auto order : {LOOM_AMDGPU_VMEM_RESULT_ORDER_NOSAMPLER,
                     LOOM_AMDGPU_VMEM_RESULT_ORDER_SAMPLER,
                     LOOM_AMDGPU_VMEM_RESULT_ORDER_BVH}) {
    for (uint16_t count : {5, 8, 16, 31, 62}) {
      SCOPED_TRACE(count);
      loom_amdgpu_wait_actions_initialize(&actions_);
      for (uint16_t i = 0; i <= count; ++i) {
        EXPECT_EQ(ReadLoad(i, count - i, i == 0, order), count - i);
      }
      IREE_ASSERT_OK(loom_amdgpu_wait_actions_finalize(&actions_, &arena_));
      ASSERT_GE(actions_.action_count, 2u);
      EXPECT_LE(actions_.action_count, 5u);
      EXPECT_EQ(actions_.hazard_event_count, actions_.action_count);
      EXPECT_EQ(actions_.actions[0].target_count, count);
      // The first reader owns the insertion, the last owns the threshold.
      uint32_t next = 0;
      for (iree_host_size_t i = 0; i < actions_.action_count; ++i) {
        const auto& action = actions_.actions[i];
        EXPECT_EQ(action.node_index, 256 + next);
        EXPECT_EQ(action.scheduled_ordinal, next);
        EXPECT_GE(action.producer_node, next);
        EXPECT_EQ(action.consumer_node, 256 + action.producer_node);
        EXPECT_EQ(action.target_count, count - action.producer_node);
        next = action.producer_node + 1;
      }
      EXPECT_EQ(next, count + 1u);
    }
  }
}

TEST_F(AmdgpuWaitActionsTest, NewIssuesKeepTheirOwnReaders) {
  ReadLoad(0, 8, /*intervening_only=*/true);
  ReadLoad(1, 7);
  loom_amdgpu_wait_load_prefix_issue(&actions_.loads.prefix,
                                     LOOM_AMDGPU_VMEM_RESULT_ORDER_NOSAMPLER);
  EXPECT_EQ(ReadLoad(2, 7), 7);
  ReadLoad(9, 0);
  IREE_ASSERT_OK(loom_amdgpu_wait_actions_finalize(&actions_, &arena_));
  ASSERT_EQ(actions_.action_count, 3u);
  EXPECT_EQ(actions_.actions[1].target_count, 6);
  EXPECT_EQ(actions_.actions[1].scheduled_ordinal, 1u);
  EXPECT_EQ(actions_.actions[1].producer_node, 2u);
  EXPECT_EQ(actions_.actions[2].target_count, 0);
  EXPECT_EQ(actions_.actions[2].scheduled_ordinal, 9u);
}

TEST_F(AmdgpuWaitActionsTest, EarlierSiteCanExcludeMoreThanTheNativeLimit) {
  ReadLoad(0, 8, /*intervening_only=*/true);
  // Cross a segment boundary while the earlier site is still mutable.
  for (uint32_t i = 0; i < 150; ++i) {
    const loom_amdgpu_wait_plan_action_t other = {
        .kind = LOOM_AMDGPU_WAIT_PLAN_ACTION_EXPLICIT,
        .reason = LOOM_AMDGPU_WAIT_PLAN_REASON_EXPLICIT_PACKET,
        .counter_id = LOOM_AMDGPU_WAIT_COUNTER_LDS,
        .target_count = 0,
        .block_index = 3,
        .node_index = 257 + i,
        .scheduled_ordinal = i + 1,
        .producer_node = LOOM_LOW_SCHEDULE_NODE_NONE,
        .consumer_node = LOOM_LOW_SCHEDULE_NODE_NONE,
        .outstanding_before = 0,
    };
    IREE_ASSERT_OK(
        loom_amdgpu_wait_actions_append(&actions_, &other, &transient_arena_));
  }
  for (uint32_t i = 0; i < 63; ++i) {
    loom_amdgpu_wait_load_prefix_issue(&actions_.loads.prefix,
                                       LOOM_AMDGPU_VMEM_RESULT_ORDER_NOSAMPLER);
  }
  // Reuse the third original destination. Five original requests and all
  // 63 new requests can still be pending when the overwrite executes.
  loom_amdgpu_wait_plan_action_t reuse = {
      .kind = LOOM_AMDGPU_WAIT_PLAN_ACTION_PLANNED,
      .reason = LOOM_AMDGPU_WAIT_PLAN_REASON_READ_RESULT_REUSE,
      .counter_id = LOOM_AMDGPU_WAIT_COUNTER_VMEM_LOAD,
      .target_count = 68,
      .block_index = 3,
      .node_index = 470,
      .scheduled_ordinal = 214,
      .producer_node = 3,
      .consumer_node = 470,
      .outstanding_before = 63,
  };
  IREE_ASSERT_OK(loom_amdgpu_wait_actions_append_load(
      &actions_, &reuse, /*maximum=*/62,
      LOOM_AMDGPU_VMEM_RESULT_ORDER_NOSAMPLER, /*intervening_only=*/false,
      &transient_arena_));
  EXPECT_EQ(reuse.target_count, 68);
  IREE_ASSERT_OK(loom_amdgpu_wait_actions_finalize(&actions_, &arena_));
  ASSERT_EQ(actions_.action_count, 151u);
  EXPECT_EQ(actions_.hazard_event_count, 1u);
  EXPECT_EQ(actions_.actions[0].target_count, 5);
  EXPECT_EQ(actions_.actions[0].scheduled_ordinal, 0u);
  EXPECT_EQ(actions_.actions[0].reason, reuse.reason);
  EXPECT_EQ(actions_.actions[0].producer_node, reuse.producer_node);
  EXPECT_EQ(actions_.actions[0].consumer_node, reuse.consumer_node);
}

TEST_F(AmdgpuWaitActionsTest, AnotherCompletionClassEndsGrouping) {
  ReadLoad(0, 8, /*intervening_only=*/true);
  ReadLoad(1, 7);
  loom_amdgpu_wait_load_prefix_issue(&actions_.loads.prefix,
                                     LOOM_AMDGPU_VMEM_RESULT_ORDER_SAMPLER);
  ReadLoad(2, 6);
  IREE_ASSERT_OK(loom_amdgpu_wait_actions_finalize(&actions_, &arena_));
  ASSERT_EQ(actions_.action_count, 3u);
  EXPECT_EQ(actions_.actions[1].target_count, 7);
  EXPECT_EQ(actions_.actions[2].scheduled_ordinal, 2u);
}

}  // namespace
}  // namespace loom
