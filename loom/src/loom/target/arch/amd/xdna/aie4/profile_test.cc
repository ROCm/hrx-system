// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/profile.h"

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

class Aie4ProfileTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool_);
    iree_arena_initialize(&pool_, &arena_);
  }

  void TearDown() override {
    iree_arena_deinitialize(&arena_);
    iree_arena_block_pool_deinitialize(&pool_);
  }

  // Backing storage for projected facts.
  iree_arena_block_pool_t pool_;
  // Per-test immutable records.
  iree_arena_allocator_t arena_;
};

TEST_F(Aie4ProfileTest, WorkerProjectionKeepsItsExactPartition) {
  const loom_target_profile_t* core = nullptr;
  IREE_ASSERT_OK(loom_aie4_select_profile(IREE_SV("core"), &core));
  loom_target_facts_t* core_requirement = nullptr;
  IREE_ASSERT_OK(
      loom_target_profile_project_facts(core, &arena_, &core_requirement));
  const loom_target_facts_t* previous = nullptr;
  for (auto name : {"1x6", "2x6", "3x6"}) {
    const loom_target_profile_t* profile = nullptr;
    IREE_ASSERT_OK(
        loom_aie4_select_profile(iree_make_cstring_view(name), &profile));
    loom_target_facts_t* facts = nullptr;
    IREE_ASSERT_OK(loom_target_profile_project_facts(profile, &arena_, &facts));
    const loom_target_facts_t* worker = nullptr;
    IREE_ASSERT_OK(
        loom_aie4_target_fact_type.project_worker(facts, &arena_, &worker));
    EXPECT_TRUE(loom_target_facts_satisfy_specialization_requirement(
        worker, core_requirement));
    EXPECT_FALSE(loom_target_facts_satisfy_specialization_requirement(
        facts, core_requirement));
    if (previous) {
      EXPECT_FALSE(loom_target_facts_satisfy_specialization_requirement(
          worker, previous));
    }
    previous = worker;
  }
}

TEST_F(Aie4ProfileTest, UnsupportedPartitionIsNotApproximated) {
  for (auto name : {"0x6", "4x6", "1x10", "array"}) {
    const loom_target_profile_t* profile = nullptr;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_aie4_select_profile(iree_make_cstring_view(name), &profile));
    EXPECT_EQ(profile, nullptr);
  }
}

}  // namespace
