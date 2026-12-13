// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/task/topology.h"

#include <cstddef>
#include <string>

#if defined(IREE_PLATFORM_WINDOWS)
#include <windows.h>
#endif

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

using namespace iree::testing::status;

TEST(TopologyTest, Lifetime) {
  iree_task_topology_t topology;
  iree_task_topology_initialize(&topology);
  EXPECT_GT(iree_task_topology_group_capacity(&topology), 0);
  EXPECT_EQ(0, iree_task_topology_group_count(&topology));
  iree_task_topology_deinitialize(&topology);
}

TEST(TopologyTest, Empty) {
  iree_task_topology_t topology;
  iree_task_topology_initialize(&topology);

  EXPECT_EQ(0, iree_task_topology_group_count(&topology));
  EXPECT_EQ(IREE_NUMA_NODE_ANY, iree_task_topology_query_numa_node(&topology));
  EXPECT_EQ(NULL, iree_task_topology_get_group(&topology, 0));
  EXPECT_EQ(NULL, iree_task_topology_get_group(&topology, 100));

  iree_task_topology_deinitialize(&topology);
}

TEST(TopologyTest, Parsing) {
  // TODO(benvanik): implement parsing.
}

TEST(TopologyTest, Formatting) {
  // TODO(benvanik): implement formatting.
}

TEST(TopologyTest, Construction) {
  iree_task_topology_t topology;
  iree_task_topology_initialize(&topology);

  EXPECT_EQ(0, iree_task_topology_group_count(&topology));

  for (iree_host_size_t i = 0; i < 8; ++i) {
    iree_task_topology_group_t group;
    iree_task_topology_group_initialize(i, &group);
    IREE_EXPECT_OK(iree_task_topology_push_group(&topology, &group));
    EXPECT_EQ(i + 1, iree_task_topology_group_count(&topology));
  }
  EXPECT_EQ(8, iree_task_topology_group_count(&topology));

  for (iree_host_size_t i = 0; i < 8; ++i) {
    const iree_task_topology_group_t* group =
        iree_task_topology_get_group(&topology, i);
    EXPECT_EQ(i, group->group_index);
  }

  iree_task_topology_deinitialize(&topology);
}

TEST(TopologyTest, MaxCapacity) {
  iree_task_topology_t topology;
  iree_task_topology_initialize(&topology);

  EXPECT_EQ(0, iree_task_topology_group_count(&topology));

  // Fill up to capacity.
  for (iree_host_size_t i = 0; i < iree_task_topology_group_capacity(&topology);
       ++i) {
    iree_task_topology_group_t group;
    iree_task_topology_group_initialize(i, &group);
    IREE_EXPECT_OK(iree_task_topology_push_group(&topology, &group));
    EXPECT_EQ(i + 1, iree_task_topology_group_count(&topology));
  }
  EXPECT_EQ(iree_task_topology_group_capacity(&topology),
            iree_task_topology_group_count(&topology));

  // Try adding one more - it should it fail because we are at capacity.
  iree_task_topology_group_t extra_group;
  iree_task_topology_group_initialize(UINT8_MAX, &extra_group);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_task_topology_push_group(&topology, &extra_group));

  // Confirm that the only groups we have are the valid ones we added above.
  for (iree_host_size_t i = 0; i < 8; ++i) {
    const iree_task_topology_group_t* group =
        iree_task_topology_get_group(&topology, i);
    EXPECT_EQ(i, group->group_index);
  }

  iree_task_topology_deinitialize(&topology);
}

TEST(TopologyTest, FromGroupCount) {
  static constexpr iree_host_size_t kGroupCount = 4;
  iree_task_topology_t topology;
  iree_task_topology_initialize(&topology);

  iree_task_topology_initialize_from_group_count(
      kGroupCount, iree_allocator_system(), &topology);
  EXPECT_LE(iree_task_topology_group_count(&topology),
            iree_task_topology_group_capacity(&topology));
  EXPECT_EQ(iree_task_topology_group_count(&topology), kGroupCount);
  for (iree_host_size_t i = 0; i < kGroupCount; ++i) {
    const iree_task_topology_group_t* group =
        iree_task_topology_get_group(&topology, i);
    EXPECT_EQ(i, group->group_index);
    // Cache sizes should be populated (either from platform queries or
    // conservative fallback values). The minimum acceptable values are the
    // fallback defaults (32KB L1, 128KB L2).
    EXPECT_GE(group->caches.l1_data, 32u * 1024u);
    EXPECT_GE(group->caches.l2_data, 128u * 1024u);
  }

  iree_task_topology_deinitialize(&topology);
}

// Verifies only that the |topology| is usable.
// Checking the exact contents would make the tests machine-dependent.
static void EnsureTopologyValid(iree_host_size_t max_group_count,
                                iree_task_topology_t* topology) {
  EXPECT_LE(iree_task_topology_group_count(topology),
            iree_task_topology_group_capacity(topology));
  EXPECT_LE(iree_task_topology_group_count(topology), max_group_count);
  EXPECT_GE(iree_task_topology_group_count(topology), 1);
  for (iree_host_size_t i = 0; i < iree_task_topology_group_count(topology);
       ++i) {
    const iree_task_topology_group_t* group =
        iree_task_topology_get_group(topology, i);
    EXPECT_EQ(i, group->group_index);
  }
}

TEST(TopologyTest, FromPhysicalCores) {
  static constexpr iree_host_size_t kMaxGroupCount = 4;
  iree_task_topology_t topology;
  iree_task_topology_initialize(&topology);
  IREE_ASSERT_OK(iree_task_topology_initialize_from_physical_cores(
      IREE_TASK_TOPOLOGY_NODE_ID_ANY, IREE_TASK_TOPOLOGY_PERFORMANCE_LEVEL_ANY,
      IREE_TASK_TOPOLOGY_DISTRIBUTION_SCATTER, kMaxGroupCount, nullptr,
      iree_allocator_system(), &topology));
  EnsureTopologyValid(kMaxGroupCount, &topology);
  iree_task_topology_deinitialize(&topology);
}

TEST(TopologyTest, LogicalCpuListExceedsGroupCapacity) {
  std::string ids = "0";
  for (size_t i = 0; i < IREE_TASK_TOPOLOGY_MAX_GROUP_COUNT; ++i) {
    ids += ",0";
  }
  iree_task_topology_t topology;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      iree_task_topology_initialize_from_logical_cpu_set_string(
          iree_make_string_view(ids.data(), ids.size()), iree_allocator_null(),
          &topology));
}

#if defined(IREE_PLATFORM_WINDOWS)
TEST(TopologyTest, PlacementRequiresScratchButUnpinnedGroupsRemainUsable) {
  IREE_ALLOCATOR_INLINE_STORAGE(storage, 1);
  auto allocator = iree_allocator_inline_arena(&storage.header);
  iree_task_topology_t topology;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_task_topology_initialize_from_physical_cores(
                            IREE_TASK_TOPOLOGY_NODE_ID_ANY,
                            IREE_TASK_TOPOLOGY_PERFORMANCE_LEVEL_ANY,
                            IREE_TASK_TOPOLOGY_DISTRIBUTION_SCATTER, 1, nullptr,
                            allocator, &topology));
  EXPECT_EQ(topology.group_count, 0u);
  iree_task_topology_initialize_from_group_count(1, allocator, &topology);
  ASSERT_EQ(topology.group_count, 1u);
  EXPECT_GT(topology.groups[0].caches.l1_data, 0u);
  EXPECT_GT(topology.groups[0].caches.l2_data, 0u);
  iree_task_topology_deinitialize(&topology);
}

TEST(TopologyTest, LogicalCpuSelectsOnlyTheNamedProcessor) {
  PROCESSOR_NUMBER processor;
  GetCurrentProcessorNumberEx(&processor);
  const uint32_t cpu_id = processor.Group * 64u + processor.Number;
  iree_task_topology_t topology;
  IREE_ASSERT_OK(iree_task_topology_initialize_from_logical_cpu_set(
      1, &cpu_id, iree_allocator_system(), &topology));
  ASSERT_EQ(topology.group_count, 1u);
  EXPECT_EQ(topology.groups[0].processor_index, cpu_id);
  const auto& affinity = topology.groups[0].ideal_thread_affinity;
  EXPECT_TRUE(affinity.id_assigned);
  EXPECT_EQ(affinity.group, processor.Group);
  EXPECT_EQ(affinity.id, processor.Number);
  EXPECT_FALSE(affinity.smt);
  iree_task_topology_deinitialize(&topology);
}

TEST(TopologyTest, PhysicalCoreBudgetUsesNativeGroupAndProcessor) {
  PROCESSOR_NUMBER processor;
  GetCurrentProcessorNumberEx(&processor);
  const iree_host_size_t processor_id =
      static_cast<iree_host_size_t>(processor.Group) * 64 + processor.Number;
  ASSERT_LT(processor_id, IREE_THREAD_AFFINITY_MAX_PROCESSOR_COUNT);
  iree_thread_affinity_set_t budget = {};
  iree_bitmap_set(iree_thread_affinity_set_bitmap(&budget), processor_id);
  iree_task_topology_t topology;
  IREE_ASSERT_OK(iree_task_topology_initialize_from_physical_cores(
      IREE_TASK_TOPOLOGY_NODE_ID_ANY, IREE_TASK_TOPOLOGY_PERFORMANCE_LEVEL_ANY,
      IREE_TASK_TOPOLOGY_DISTRIBUTION_SCATTER, 4, &budget,
      iree_allocator_system(), &topology));
  ASSERT_EQ(topology.group_count, 1u);
  const auto& affinity = topology.groups[0].ideal_thread_affinity;
  EXPECT_TRUE(affinity.id_assigned);
  EXPECT_EQ(affinity.group, processor.Group);
  EXPECT_EQ(affinity.id, processor.Number);
  EXPECT_FALSE(affinity.smt);
  iree_task_topology_deinitialize(&topology);
}
#endif  // IREE_PLATFORM_WINDOWS

}  // namespace
