// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amdgpu/planning/wait_frontier.h"

#include <algorithm>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/util/cfg_graph_test_util.h"

namespace loom {
namespace {

using Node = loom_amdgpu_wait_frontier_node_t;

Node Access(bool write, bool refined) {
  Node node = {};
  const auto space =
      loom_amdgpu_wait_memory_space_flag(LOOM_LOW_MEMORY_SPACE_GLOBAL);
  if (write) {
    node.write_counter_mask = LOOM_AMDGPU_WAIT_COUNTER_MASK_VMEM_STORE;
    node.write_space_flags = space;
    node.flags =
        refined ? LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_REFINED_WRITE : 0;
  } else {
    node.read_counter_mask = LOOM_AMDGPU_WAIT_COUNTER_MASK_VMEM_LOAD;
    node.read_space_flags = space;
    node.flags = refined ? LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_REFINED_READ : 0;
  }
  return node;
}

class AmdgpuWaitFrontierTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool_);
    iree_arena_initialize(&pool_, &arena_);
  }

  void TearDown() override {
    iree_arena_deinitialize(&arena_);
    iree_arena_block_pool_deinitialize(&pool_);
  }

  // Each block has one classified memory access. The query starts before
  // predecessor emission, exercising the static state used for unknown edges.
  void ExpectIncoming(const std::vector<Node>& nodes,
                      const std::vector<std::vector<uint16_t>>& successors,
                      uint16_t block_index, uint32_t expected_counters) {
    testing::CfgGraph graph(successors);
    std::vector<loom_low_schedule_block_t> blocks(nodes.size());
    std::vector<uint32_t> indices(nodes.size());
    std::vector<loom_amdgpu_wait_completion_node_t> completions(nodes.size());
    for (uint32_t index = 0; index < nodes.size(); ++index) {
      blocks[index].scheduled_node_start = index;
      blocks[index].scheduled_node_count = 1;
      indices[index] = index;
    }
    const loom_low_schedule_table_t schedule = {
        .blocks = blocks.data(),
        .block_count = blocks.size(),
        .cfg_graph = *graph.get(),
        .node_count = nodes.size(),
        .scheduled_node_indices = indices.data(),
        .scheduled_node_count = indices.size(),
    };
    loom_amdgpu_wait_frontier_t frontier = {};
    IREE_ASSERT_OK(loom_amdgpu_wait_frontier_initialize(
        &schedule, nullptr, nodes.data(), completions.data(), nullptr, 0,
        nullptr, &arena_, &frontier));
    loom_amdgpu_wait_frontier_begin_block(&frontier, block_index);
    EXPECT_EQ(loom_amdgpu_wait_frontier_memory_dependency_mask(
                  &frontier, &nodes[block_index]),
              expected_counters);
  }

  // Backing storage for the bounded frontier summaries.
  iree_arena_block_pool_t pool_;
  // Analysis storage retained through each incoming-state query.
  iree_arena_allocator_t arena_;
};

TEST_F(AmdgpuWaitFrontierTest, RefinedForwardAccessPreservesDisjointProducer) {
  for (bool write : {false, true}) {
    const Node producer = Access(write, true);
    ExpectIncoming({producer, Access(!write, true), Access(!write, false)},
                   {{1}, {2}, {2}}, 2,
                   producer.read_counter_mask | producer.write_counter_mask);
  }
}

TEST_F(AmdgpuWaitFrontierTest, UnrefinedForwardAccessCompletesRefinedProducer) {
  for (bool write : {false, true}) {
    ExpectIncoming(
        {Access(write, true), Access(!write, false), Access(!write, false)},
        {{1}, {2}, {2}}, 2, 0);
  }
}

TEST_F(AmdgpuWaitFrontierTest, RefinedForwardAccessCompletesCoarseProducer) {
  for (bool write : {false, true}) {
    ExpectIncoming(
        {Access(write, false), Access(!write, true), Access(!write, false)},
        {{1}, {2}, {2}}, 2, 0);
  }
}

TEST_F(AmdgpuWaitFrontierTest, BackedgeLosesSourceRefinement) {
  for (bool write : {false, true}) {
    const Node producer = Access(write, true);
    ExpectIncoming({{}, Access(!write, true), producer}, {{1}, {2}, {1}}, 1,
                   producer.read_counter_mask | producer.write_counter_mask);
  }
}

TEST_F(AmdgpuWaitFrontierTest, OrderingCompletesBothRefinedAccessClasses) {
  const Node ordering = {
      .flags = LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_ORDERS_MEMORY,
  };
  for (bool write : {false, true}) {
    ExpectIncoming({Access(write, true), ordering, Access(!write, false)},
                   {{1}, {2}, {2}}, 2, 0);
  }
}

TEST(AmdgpuWaitVmemTest, CountsBothSidesOfBackedgeWithoutTheEndpoints) {
  // A trip from block 3 to block 2 passes through the latch (4) and header
  // (1). The counts in blocks 3 and 2 belong to the caller's local state.
  testing::CfgGraph graph({{1}, {2, 5}, {3}, {4}, {1}, {}});
  loom_amdgpu_wait_vmem_block_t blocks[] = {{},
                                            {.issue_counts = {3}},
                                            {.issue_counts = {11}},
                                            {.issue_counts = {13}},
                                            {.issue_counts = {5}},
                                            {}};
  loom_amdgpu_wait_vmem_propagate_counts(graph.get(), blocks);
  EXPECT_EQ(loom_amdgpu_wait_vmem_intervening_count(
                blocks, 3, 2, LOOM_AMDGPU_VMEM_RESULT_ORDER_NOSAMPLER),
            8u);
  EXPECT_EQ(loom_amdgpu_wait_vmem_intervening_count(
                blocks, 2, 3, LOOM_AMDGPU_VMEM_RESULT_ORDER_NOSAMPLER),
            0u);
}

TEST(AmdgpuWaitVmemTest, JoinsMinimizeEachCompletionClassIndependently) {
  testing::CfgGraph graph({{1, 2}, {3}, {3}, {}});
  loom_amdgpu_wait_vmem_block_t blocks[] = {
      {}, {.issue_counts = {2, 7, 1}}, {.issue_counts = {3, 1, 0}}, {}};
  loom_amdgpu_wait_vmem_propagate_counts(graph.get(), blocks);
  EXPECT_EQ(loom_amdgpu_wait_vmem_intervening_count(
                blocks, 0, 3, LOOM_AMDGPU_VMEM_RESULT_ORDER_NOSAMPLER),
            2u);
  EXPECT_EQ(loom_amdgpu_wait_vmem_intervening_count(
                blocks, 0, 3, LOOM_AMDGPU_VMEM_RESULT_ORDER_SAMPLER),
            1u);
  EXPECT_EQ(loom_amdgpu_wait_vmem_intervening_count(
                blocks, 0, 3, LOOM_AMDGPU_VMEM_RESULT_ORDER_BVH),
            0u);
}

TEST(AmdgpuWaitVmemTest, CountsNeverExceedShortestPath) {
  // Enumerate every directed graph on four blocks without self edges. Check
  // the constant-time lower bound against exact, unsaturated shortest paths
  // that charge only the intermediate blocks. This includes irreducible
  // loops, unreachable predecessors, and non-topological block layouts.
  constexpr uint16_t kBlockCount = 4;
  constexpr uint32_t kEdgeCount = kBlockCount * (kBlockCount - 1);
  constexpr uint32_t kUnreachable = kBlockCount * UINT16_MAX;
  for (uint32_t mask = 0; mask < (1u << kEdgeCount); ++mask) {
    std::vector<std::vector<uint16_t>> successors(kBlockCount);
    uint32_t edges = mask;
    for (uint16_t i = 0; i < kBlockCount; ++i) {
      for (uint16_t j = 0; j < kBlockCount; ++j) {
        if (i == j) {
          continue;
        }
        if (edges & 1u) {
          successors[i].push_back(j);
        }
        edges >>= 1;
      }
    }
    testing::CfgGraph graph(successors);
    loom_amdgpu_wait_vmem_block_t blocks[kBlockCount] = {
        {.issue_counts = {1, 0, UINT16_MAX}},
        {.issue_counts = {1, 3, UINT16_MAX - 3}},
        {.issue_counts = {1, 2, 4}},
        {.issue_counts = {1, 1, 1}},
    };
    loom_amdgpu_wait_vmem_propagate_counts(graph.get(), blocks);
    for (uint32_t slot = 0; slot < LOOM_AMDGPU_WAIT_VMEM_ORDER_COUNT; ++slot) {
      const auto order = static_cast<loom_amdgpu_vmem_result_order_class_t>(
          LOOM_AMDGPU_VMEM_RESULT_ORDER_NOSAMPLER + slot);
      uint32_t distance[kBlockCount][kBlockCount];
      for (uint16_t i = 0; i < kBlockCount; ++i) {
        std::fill_n(distance[i], kBlockCount, kUnreachable);
        for (uint16_t j : successors[i]) {
          distance[i][j] = 0;
        }
      }
      for (uint16_t k = 0; k < kBlockCount; ++k) {
        for (uint16_t i = 0; i < kBlockCount; ++i) {
          for (uint16_t j = 0; j < kBlockCount; ++j) {
            distance[i][j] = std::min(
                distance[i][j],
                distance[i][k] + blocks[k].issue_counts[slot] + distance[k][j]);
          }
        }
      }
      for (uint16_t i = 0; i < kBlockCount; ++i) {
        for (uint16_t j = 0; j < kBlockCount; ++j) {
          if (i == j || distance[i][j] == kUnreachable) {
            continue;
          }
          ASSERT_LE(
              loom_amdgpu_wait_vmem_intervening_count(blocks, i, j, order),
              distance[i][j])
              << "edges " << mask << ", class " << order << ", " << i << " -> "
              << j;
        }
      }
    }
  }
}

}  // namespace
}  // namespace loom
