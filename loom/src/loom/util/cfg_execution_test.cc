// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/util/cfg_execution.h"

#include <cstdint>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/util/cfg_dominance.h"
#include "loom/util/cfg_graph_test_util.h"
#include "loom/util/cfg_loop_nest.h"

namespace loom {
namespace {

class CfgExecutionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool_);
    iree_arena_initialize(&pool_, &arena_);
  }
  void TearDown() override {
    iree_arena_deinitialize(&arena_);
    iree_arena_block_pool_deinitialize(&pool_);
  }

  static bool IsModeled(const void* user_data, uint16_t block_index) {
    const auto* modeled = static_cast<const std::vector<uint8_t>*>(user_data);
    return block_index < modeled->size() && (*modeled)[block_index] != 0;
  }

  std::vector<bool> Classify(
      const std::vector<std::vector<uint16_t>>& successors,
      const std::vector<uint16_t>& modeled_selectors = {}) {
    testing::CfgGraph fixture(successors);
    loom_cfg_control_t control = {};
    IREE_EXPECT_OK(loom_cfg_control_build(fixture.get(), &arena_, &control));
    std::vector<uint8_t> modeled(successors.size());
    for (uint16_t block : modeled_selectors) {
      modeled[block] = 1;
    }
    iree_bitmap_t unmodeled = {};
    IREE_EXPECT_OK(loom_cfg_execution_classify_unmodeled_blocks(
        &control, loom_cfg_execution_selector_model_t{IsModeled, &modeled},
        &arena_, &unmodeled));
    std::vector<bool> result(successors.size());
    for (iree_host_size_t i = 0; i < successors.size(); ++i) {
      result[i] = iree_bitmap_test(unmodeled, i);
    }
    iree_arena_reset(&arena_);
    return result;
  }

  void ExpectVisitsOnReturn(
      const std::vector<std::vector<uint16_t>>& successors,
      const std::vector<uint64_t>& expected) {
    testing::CfgGraph fixture(successors);
    loom_cfg_dominance_t dominance;
    IREE_ASSERT_OK(
        loom_cfg_dominance_build(fixture.get(), &arena_, &dominance));
    loom_cfg_loop_nest_t loops;
    IREE_ASSERT_OK(
        loom_cfg_loop_nest_build(fixture.get(), &dominance, &arena_, &loops));
    loom_cfg_control_t control;
    IREE_ASSERT_OK(loom_cfg_control_build(fixture.get(), &arena_, &control));
    std::vector<uint64_t> trips(loops.loop_count, UINT64_MAX);
    std::vector<uint64_t> storage(successors.size());
    loom_cfg_execution_counts_t counts;
    IREE_ASSERT_OK(loom_cfg_execution_counts_calculate(
        &loops, trips.data(), nullptr, &control, &arena_, storage.data(),
        &counts));
    ASSERT_EQ(expected.size(), successors.size());
    for (uint16_t i = 0; i < expected.size(); ++i) {
      SCOPED_TRACE(i);
      EXPECT_EQ(loom_cfg_execution_count_on_return(&counts, i), expected[i]);
      EXPECT_FALSE(loom_cfg_execution_count_is_exact(&counts, i));
    }
  }

  iree_arena_block_pool_t pool_;
  iree_arena_allocator_t arena_;
};

TEST_F(CfgExecutionTest, ReconvergenceEndsSelectorUncertainty) {
  EXPECT_EQ(Classify({{1, 2}, {3}, {3}, {4}, {}}),
            (std::vector<bool>{false, true, true, false, false}));
  EXPECT_EQ(Classify({{1, 2, 3}, {4}, {4}, {4}, {}}),
            (std::vector<bool>{false, true, true, true, false}));
}

TEST_F(CfgExecutionTest, NestedAndSequentialControlStayScoped) {
  // The inner merge remains controlled by the outer selector. Only the outer
  // merge recovers an unconditional execution count.
  EXPECT_EQ(
      Classify({{1, 6}, {2, 3}, {4}, {4}, {5}, {7}, {7}, {}}),
      (std::vector<bool>{false, true, true, true, true, true, true, false}));
  EXPECT_EQ(Classify({{1, 2}, {3}, {3}, {4, 5}, {6}, {6}, {}}),
            (std::vector<bool>{false, true, true, false, true, true, false}));
}

TEST_F(CfgExecutionTest, EarlyExitHasNoFalseReconvergence) {
  EXPECT_EQ(Classify({{1, 2}, {}, {3}, {}}),
            (std::vector<bool>{false, true, true, true}));
}

TEST_F(CfgExecutionTest, ModeledLoopSelectorPreservesBodyCounts) {
  // Block 1 is a fixed-trip loop header. The data-dependent diamond inside its
  // body controls blocks 3 and 4, then reconverges at the latch in block 5.
  EXPECT_EQ(Classify({{1}, {2, 6}, {3, 4}, {5}, {5}, {1}, {}}, {1}),
            (std::vector<bool>{false, false, false, true, true, false, false}));
}

TEST_F(CfgExecutionTest, FixedLoopCountsSurviveConditionalPrefetch) {
  testing::CfgGraph fixture({{1}, {2, 6}, {3, 4}, {5}, {5}, {1}, {}});
  loom_cfg_dominance_t dominance;
  IREE_ASSERT_OK(loom_cfg_dominance_build(fixture.get(), &arena_, &dominance));
  loom_cfg_loop_nest_t loops;
  IREE_ASSERT_OK(
      loom_cfg_loop_nest_build(fixture.get(), &dominance, &arena_, &loops));
  ASSERT_EQ(loops.loop_count, 1u);
  loom_cfg_control_t control;
  IREE_ASSERT_OK(loom_cfg_control_build(fixture.get(), &arena_, &control));
  const uint64_t trips[] = {88};
  uint64_t storage[7];
  loom_cfg_execution_counts_t counts;

  // A whole-function transport path still requires modeled successors only.
  IREE_ASSERT_OK(loom_cfg_execution_counts_calculate(
      &loops, trips, nullptr, nullptr, &arena_, storage, &counts));
  EXPECT_EQ(counts.values, nullptr);
  EXPECT_EQ(counts.path, LOOM_CFG_EXECUTION_PATH_UNPROVEN);

  IREE_ASSERT_OK(loom_cfg_execution_counts_calculate(
      &loops, trips, nullptr, &control, &arena_, storage, &counts));
  ASSERT_NE(counts.values, nullptr);
  EXPECT_EQ(counts.path, LOOM_CFG_EXECUTION_PATH_UNPROVEN);
  const bool exact[] = {true, true, true, false, false, true, true};
  const uint64_t expected[] = {1, 89, 88, 88, 88, 88, 1};
  for (uint16_t i = 0; i < 7; ++i) {
    EXPECT_EQ(loom_cfg_execution_count_is_exact(&counts, i), exact[i]);
    EXPECT_EQ(counts.values[i], expected[i]);
  }
}

TEST_F(CfgExecutionTest, FiniteVariableLoopPreservesSiblingCounts) {
  // Each of two outer iterations clears 0..512 entries, then drains eight
  // records. Block 6 handles an optional field within the drain.
  testing::CfgGraph fixture(
      {{1}, {2, 9}, {3, 4}, {2}, {5, 8}, {6, 7}, {7}, {4}, {1}, {}});
  loom_cfg_dominance_t dominance;
  IREE_ASSERT_OK(loom_cfg_dominance_build(fixture.get(), &arena_, &dominance));
  loom_cfg_loop_nest_t loops;
  IREE_ASSERT_OK(
      loom_cfg_loop_nest_build(fixture.get(), &dominance, &arena_, &loops));
  ASSERT_EQ(loops.loop_count, 3u);
  loom_cfg_control_t control;
  IREE_ASSERT_OK(loom_cfg_control_build(fixture.get(), &arena_, &control));
  uint64_t trips[3];
  const uint16_t outer = loom_cfg_loop_nest_innermost(&loops, 1);
  const uint16_t clear = loom_cfg_loop_nest_innermost(&loops, 2);
  const uint16_t drain = loom_cfg_loop_nest_innermost(&loops, 4);
  ASSERT_LT(outer, IREE_ARRAYSIZE(trips));
  ASSERT_LT(clear, IREE_ARRAYSIZE(trips));
  ASSERT_LT(drain, IREE_ARRAYSIZE(trips));
  trips[outer] = 2;
  trips[clear] = 512;
  trips[drain] = 8;
  bool variable_trips[3] = {};
  variable_trips[clear] = true;
  uint64_t storage[10];
  loom_cfg_execution_counts_t counts;
  IREE_ASSERT_OK(loom_cfg_execution_counts_calculate(
      &loops, trips, variable_trips, &control, &arena_, storage, &counts));
  ASSERT_NE(counts.values, nullptr);
  EXPECT_EQ(counts.path, LOOM_CFG_EXECUTION_PATH_UNPROVEN);
  const bool exact[] = {true, true,  false, false, true,
                        true, false, true,  true,  true};
  const uint64_t bounds[] = {1, 3, 1026, 1024, 18, 16, 16, 16, 2, 1};
  for (uint16_t i = 0; i < 10; ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(loom_cfg_execution_count_is_exact(&counts, i), exact[i]);
    EXPECT_EQ(counts.values[i], bounds[i]);
  }

  // Neither an uncounted clear nor overflow in its outer-loop multiplier
  // proves progress. A returning worker still drains eight records twice.
  for (uint64_t bound : {UINT64_MAX, UINT64_MAX / 2 + 1}) {
    trips[clear] = bound;
    IREE_ASSERT_OK(loom_cfg_execution_counts_calculate(
        &loops, trips, nullptr, &control, &arena_, storage, &counts));
    EXPECT_EQ(counts.path, LOOM_CFG_EXECUTION_PATH_UNBOUNDED);
    EXPECT_FALSE(loom_cfg_execution_count_is_exact(&counts, 5));
    EXPECT_EQ(loom_cfg_execution_count_on_return(&counts, 3), UINT64_MAX);
    EXPECT_EQ(loom_cfg_execution_count_on_return(&counts, 5), 16u);
    EXPECT_EQ(loom_cfg_execution_count_on_return(&counts, 6), UINT64_MAX);
    EXPECT_EQ(loom_cfg_execution_count_on_return(&counts, 7), 16u);
  }

  // A finite variable drain cannot promise eight reads even on return.
  trips[clear] = UINT64_MAX;
  variable_trips[clear] = false;
  variable_trips[drain] = true;
  IREE_ASSERT_OK(loom_cfg_execution_counts_calculate(
      &loops, trips, variable_trips, &control, &arena_, storage, &counts));
  EXPECT_EQ(loom_cfg_execution_count_on_return(&counts, 5), UINT64_MAX);
  EXPECT_EQ(loom_cfg_execution_count_on_return(&counts, 8), 2u);
}

TEST_F(CfgExecutionTest, DistinctLoopExitsReconverge) {
  // The header can leave through 3 and the latch through 4. Both reach 5.
  ExpectVisitsOnReturn({{1}, {2, 3}, {1, 4}, {5}, {5}, {}},
                       {1, UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX, 1});
}

TEST_F(CfgExecutionTest, LoopBypassKeepsTheLocalExitConditional) {
  ExpectVisitsOnReturn({{1, 4}, {2, 3}, {1}, {4}, {}, {4}},
                       {1, UINT64_MAX, UINT64_MAX, UINT64_MAX, 1, 0});
}

TEST_F(CfgExecutionTest, ClosedCycleKeepsTheOtherArmConditional) {
  // Block 2 has one predecessor and no direct control dependence. It can
  // only reach the closed cycle, so it cannot promise a FIFO visit either.
  ExpectVisitsOnReturn({{1, 4}, {2}, {3}, {3}, {}},
                       {1, UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX});
  ExpectVisitsOnReturn({{1}, {1}}, {UINT64_MAX, UINT64_MAX});
}

TEST_F(CfgExecutionTest, IrreducibleLoopHasNoExecutionModel) {
  ExpectVisitsOnReturn({{1, 2}, {2, 3}, {1, 3}, {}},
                       {UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX});
}

TEST_F(CfgExecutionTest, MultiwayLoopHeaderDoesNotCertifyBothBodyPaths) {
  testing::CfgGraph fixture({{1}, {2, 3, 5}, {4}, {4}, {1}, {}});
  loom_cfg_dominance_t dominance;
  IREE_ASSERT_OK(loom_cfg_dominance_build(fixture.get(), &arena_, &dominance));
  loom_cfg_loop_nest_t loops;
  IREE_ASSERT_OK(
      loom_cfg_loop_nest_build(fixture.get(), &dominance, &arena_, &loops));
  ASSERT_EQ(loops.loop_count, 1u);
  loom_cfg_control_t control;
  IREE_ASSERT_OK(loom_cfg_control_build(fixture.get(), &arena_, &control));
  const uint64_t trips[] = {4};
  uint64_t storage[6];
  loom_cfg_execution_counts_t counts;
  IREE_ASSERT_OK(loom_cfg_execution_counts_calculate(
      &loops, trips, nullptr, &control, &arena_, storage, &counts));
  EXPECT_EQ(counts.path, LOOM_CFG_EXECUTION_PATH_UNPROVEN);
  EXPECT_FALSE(loom_cfg_execution_count_is_exact(&counts, 2));
  EXPECT_FALSE(loom_cfg_execution_count_is_exact(&counts, 3));
  EXPECT_TRUE(loom_cfg_execution_count_is_exact(&counts, 5));
}

TEST_F(CfgExecutionTest, SinglePathLoopRetainsWholeTransportProof) {
  testing::CfgGraph fixture({{1}, {2, 3}, {1}, {}});
  loom_cfg_dominance_t dominance;
  IREE_ASSERT_OK(loom_cfg_dominance_build(fixture.get(), &arena_, &dominance));
  loom_cfg_loop_nest_t loops;
  IREE_ASSERT_OK(
      loom_cfg_loop_nest_build(fixture.get(), &dominance, &arena_, &loops));
  ASSERT_EQ(loops.loop_count, 1u);
  const uint64_t trips[] = {64};
  uint64_t storage[4];
  loom_cfg_execution_counts_t counts;
  IREE_ASSERT_OK(loom_cfg_execution_counts_calculate(
      &loops, trips, nullptr, nullptr, &arena_, storage, &counts));
  ASSERT_NE(counts.values, nullptr);
  EXPECT_EQ(counts.path, LOOM_CFG_EXECUTION_PATH_FIXED);
  const uint64_t expected[] = {1, 65, 64, 1};
  for (uint16_t i = 0; i < 4; ++i) {
    EXPECT_TRUE(loom_cfg_execution_count_is_exact(&counts, i));
    EXPECT_EQ(counts.values[i], expected[i]);
  }

  const bool variable_trips[] = {true};
  IREE_ASSERT_OK(loom_cfg_execution_counts_calculate(
      &loops, trips, variable_trips, nullptr, &arena_, storage, &counts));
  EXPECT_EQ(counts.path, LOOM_CFG_EXECUTION_PATH_VARIABLE_TRIPS);
  EXPECT_EQ(counts.values, nullptr);

  const uint64_t unknown_trips[] = {UINT64_MAX};
  IREE_ASSERT_OK(loom_cfg_execution_counts_calculate(
      &loops, unknown_trips, nullptr, nullptr, &arena_, storage, &counts));
  EXPECT_EQ(counts.values, nullptr);

  // Structured exits need no bitmap. The existing bounds distinguish the
  // header and body from the one-time entry and continuation.
  loom_cfg_control_t control;
  IREE_ASSERT_OK(loom_cfg_control_build(fixture.get(), &arena_, &control));
  IREE_ASSERT_OK(loom_cfg_execution_counts_calculate(
      &loops, unknown_trips, nullptr, &control, &arena_, storage, &counts));
  EXPECT_EQ(counts.path, LOOM_CFG_EXECUTION_PATH_UNBOUNDED);
  EXPECT_EQ(counts.unmodeled_blocks.bit_count, 0u);
  EXPECT_EQ(loom_cfg_execution_count_on_return(&counts, 0), 1u);
  EXPECT_EQ(loom_cfg_execution_count_on_return(&counts, 1), UINT64_MAX);
  EXPECT_EQ(loom_cfg_execution_count_on_return(&counts, 2), UINT64_MAX);
  EXPECT_EQ(loom_cfg_execution_count_on_return(&counts, 3), 1u);
  EXPECT_FALSE(loom_cfg_execution_count_is_exact(&counts, 3));
}

TEST_F(CfgExecutionTest, UnavailableControlKeepsReachableBlocksConservative) {
  testing::CfgGraph fixture({{1}, {}, {3}, {}});
  loom_cfg_control_t control = {.graph = fixture.get()};
  iree_bitmap_t unmodeled = {};
  IREE_ASSERT_OK(loom_cfg_execution_classify_unmodeled_blocks(
      &control, loom_cfg_execution_selector_model_t{}, &arena_, &unmodeled));
  EXPECT_TRUE(iree_bitmap_test(unmodeled, 0));
  EXPECT_TRUE(iree_bitmap_test(unmodeled, 1));
  EXPECT_FALSE(iree_bitmap_test(unmodeled, 2));
  EXPECT_FALSE(iree_bitmap_test(unmodeled, 3));
}

static void EnumerateAcyclicPaths(
    const std::vector<std::vector<uint16_t>>& successors, uint16_t block,
    std::vector<bool>* active,
    std::vector<std::vector<bool>>* completed_paths) {
  (*active)[block] = true;
  if (successors[block].empty()) {
    completed_paths->push_back(*active);
  } else {
    for (uint16_t successor : successors[block]) {
      EnumerateAcyclicPaths(successors, successor, active, completed_paths);
    }
  }
  (*active)[block] = false;
}

TEST_F(CfgExecutionTest, ExhaustiveAcyclicGraphsMatchPathMembership) {
  constexpr uint16_t kBlockCount = 5;
  constexpr uint32_t kForwardEdgeCount = kBlockCount * (kBlockCount - 1) / 2;
  for (uint32_t edge_bits = 0; edge_bits < (1u << kForwardEdgeCount);
       ++edge_bits) {
    SCOPED_TRACE(edge_bits);
    std::vector<std::vector<uint16_t>> successors(kBlockCount);
    uint32_t edge_ordinal = 0;
    for (uint16_t source = 0; source < kBlockCount; ++source) {
      for (uint16_t target = source + 1; target < kBlockCount; ++target) {
        if (edge_bits & (1u << edge_ordinal)) {
          successors[source].push_back(target);
        }
        ++edge_ordinal;
      }
    }

    std::vector<bool> active(kBlockCount);
    std::vector<std::vector<bool>> paths;
    EnumerateAcyclicPaths(successors, 0, &active, &paths);
    ASSERT_FALSE(paths.empty());
    std::vector<bool> expected(kBlockCount);
    for (uint16_t block = 0; block < kBlockCount; ++block) {
      bool any = false;
      bool all = true;
      for (const auto& path : paths) {
        any |= path[block];
        all &= path[block];
      }
      expected[block] = any != all;
    }
    EXPECT_EQ(Classify(successors), expected);
  }
}

}  // namespace
}  // namespace loom
