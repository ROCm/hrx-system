// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/allocation/active_capacity.h"

#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace loom {
namespace {

loom_liveness_interval_t Interval(uint32_t start, uint32_t end, uint32_t units,
                                  uint16_t class_id = 0) {
  loom_liveness_interval_t interval = {};
  interval.value_class.type_kind = LOOM_TYPE_REGISTER;
  interval.value_class.register_class_id = class_id;
  interval.start_point = start;
  interval.end_point = end;
  interval.unit_count = units;
  return interval;
}

class LowAllocationActiveCapacityTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool_);
    classes_[1].flags = LOOM_LOW_REG_CLASS_FLAG_PHYSICAL |
                        LOOM_LOW_REG_CLASS_FLAG_EXPLICIT_PHYSICAL_REGISTERS;
    classes_[1].storage.explicit_registers.atomic_unit_count = 2;
    classes_[2].flags = classes_[1].flags;
    classes_[2].storage.explicit_registers.atomic_unit_count = 8;
    // Unused classes do not contribute to the bound.
    classes_[3].flags = classes_[1].flags;
    classes_[3].storage.explicit_registers.atomic_unit_count = 64;
  }
  void TearDown() override { iree_arena_block_pool_deinitialize(&pool_); }

  void ExpectCapacity(std::vector<loom_liveness_interval_t> intervals,
                      size_t expected_units, size_t expected_points,
                      std::vector<std::pair<uint32_t, uint32_t>> edges = {},
                      std::vector<uint32_t> refined_ends = {}) {
    std::vector<uint32_t> interval_indices(intervals.size());
    std::iota(interval_indices.begin(), interval_indices.end(), 0);
    std::vector<loom_low_allocation_unit_liveness_value_t> values;
    std::vector<uint32_t> unit_starts;
    std::vector<uint32_t> unit_ends;
    for (const auto& interval : intervals) {
      if (interval.value_class.type_kind != LOOM_TYPE_REGISTER ||
          interval.unit_count == 0) {
        values.push_back({UINT32_MAX, UINT32_MAX});
        continue;
      }
      values.push_back(
          {static_cast<uint32_t>(unit_ends.size()), interval.start_point});
      unit_starts.insert(unit_starts.end(), interval.unit_count,
                         interval.start_point);
      unit_ends.insert(unit_ends.end(), interval.unit_count,
                       std::max(interval.start_point + 1, interval.end_point));
    }
    if (!refined_ends.empty()) {
      ASSERT_EQ(refined_ends.size(), unit_ends.size());
      unit_ends = std::move(refined_ends);
    }
    loom_liveness_analysis_t liveness = {
        .intervals = intervals.data(),
        .interval_count = intervals.size(),
        .value_count = intervals.size(),
        .value_interval_indices = interval_indices.data(),
    };
    loom_low_allocation_unit_liveness_t unit_liveness = {
        .values = values.data(),
        .start_points = unit_starts.data(),
        .end_points = unit_ends.data(),
        .point_count = unit_ends.size(),
    };

    // Build both adjacency directions used by production placement tables.
    std::sort(edges.begin(), edges.end());
    std::vector<loom_low_placement_relation_t> relations(edges.size());
    std::vector<loom_low_placement_relation_range_t> result_ranges(
        intervals.size());
    std::vector<loom_low_placement_relation_range_t> source_ranges(
        intervals.size());
    std::vector<uint32_t> source_indices(edges.size());
    for (size_t i = 0; i < edges.size(); ++i) {
      auto& relation = relations[i];
      relation.result_ordinal = edges[i].first;
      relation.source_ordinal = edges[i].second;
      auto& range = result_ranges[relation.result_ordinal];
      if (range.count++ == 0) {
        range.start = static_cast<uint32_t>(i);
      }
      source_indices[i] = static_cast<uint32_t>(i);
    }
    std::sort(source_indices.begin(), source_indices.end(),
              [&](uint32_t a, uint32_t b) {
                return relations[a].source_ordinal <
                       relations[b].source_ordinal;
              });
    for (size_t i = 0; i < source_indices.size(); ++i) {
      auto& range = source_ranges[relations[source_indices[i]].source_ordinal];
      if (range.count++ == 0) {
        range.start = static_cast<uint32_t>(i);
      }
    }
    loom_low_placement_table_t placement = {
        .value_count = static_cast<loom_value_ordinal_t>(intervals.size()),
        .relations = relations.data(),
        .relation_count = relations.size(),
        .ranges_by_result_ordinal = result_ranges.data(),
        .ranges_by_source_ordinal = source_ranges.data(),
    };
    placement.relation_indices_by_source_ordinal = source_indices.data();
    loom_low_descriptor_set_t descriptor_set = {
        .reg_classes = classes_,
        .reg_class_count = IREE_ARRAYSIZE(classes_),
    };
    loom_low_allocation_active_capacity_t capacity = {};
    IREE_ASSERT_OK(loom_low_allocation_active_capacity_calculate(
        &descriptor_set, &liveness, &unit_liveness, &placement,
        /*concat_affinity=*/nullptr, &pool_, &capacity));
    EXPECT_EQ(capacity.unit_count, expected_units);
    EXPECT_EQ(capacity.program_point_count, expected_points);
  }

  // Pool shared by the bounded calculation's private scratch arena.
  iree_arena_block_pool_t pool_;
  // Scalar, narrow explicit, wide explicit, and unused explicit classes.
  loom_low_reg_class_t classes_[4] = {};
};

TEST_F(LowAllocationActiveCapacityTest, UsesOverlappingClassWidths) {
  ExpectCapacity({Interval(0, 5, 100), Interval(5, 9, 3, 1),
                  Interval(2, 7, 2, 2), Interval(10, 10, 1)},
                 /*expected_units=*/116, /*expected_points=*/12);
}

TEST_F(LowAllocationActiveCapacityTest, ReservesConnectedResultsEarly) {
  const std::vector<loom_liveness_interval_t> intervals = {
      Interval(0, 2, 1), Interval(6, 10, 2), Interval(3, 5, 16)};
  ExpectCapacity(intervals, /*expected_units=*/16, /*expected_points=*/11);
  ExpectCapacity(intervals, /*expected_units=*/18, /*expected_points=*/11,
                 /*edges=*/{{1, 0}});
}

TEST_F(LowAllocationActiveCapacityTest, CountsConcurrentAddressableUnits) {
  // A pair reserves storage through point 4. The last scalar uses an alias
  // of the same bank and overlaps the pair one point before its definition.
  classes_[0].alias_set_id = 1;
  classes_[3] = classes_[0];
  const loom_liveness_interval_t intervals[] = {
      Interval(0, 3, 2), Interval(1, 7, 1), Interval(1, 7, 1),
      Interval(1, 7, 1, 1), Interval(5, 7, 1, 3)};
  uint32_t indices[] = {0, 1, 2, 3, 4};
  const loom_liveness_analysis_t liveness = {
      .intervals = intervals,
      .interval_count = IREE_ARRAYSIZE(intervals),
      .value_count = IREE_ARRAYSIZE(indices),
      .value_interval_indices = indices,
  };
  loom_low_allocation_unit_liveness_value_t values[] = {
      {0, 0}, {2, 1}, {3, 1}, {4, 1}, {5, 4}};
  uint32_t starts[] = {0, 0, 1, 1, 1, 4};
  uint32_t ends[] = {3, 5, 7, 7, 7, 7};
  const loom_low_allocation_unit_liveness_t unit_liveness = {
      .values = values,
      .start_points = starts,
      .end_points = ends,
      .point_count = IREE_ARRAYSIZE(ends),
  };
  loom_low_placement_operand_constraints_t operands[] = {
      {.addressable_unit_count = 4},
      {},
      {.addressable_unit_count = 8},
      {.addressable_unit_count = 4},
      {.addressable_unit_count = 2}};
  const loom_low_placement_table_t placement = {
      .operand_constraints_by_interval = operands,
  };
  const loom_low_descriptor_set_t descriptor_set = {
      .reg_classes = classes_,
      .reg_class_count = IREE_ARRAYSIZE(classes_),
  };
  loom_low_allocation_active_capacity_t capacity = {};
  IREE_ASSERT_OK(loom_low_allocation_active_capacity_calculate(
      &descriptor_set, &liveness, &unit_liveness, &placement,
      /*concat_affinity=*/nullptr, &pool_, &capacity));
  // All five assignments overlap at point 4, before the last definition.
  EXPECT_EQ(capacity.unit_count, 7u);
  iree_arena_allocator_t scratch;
  iree_arena_initialize(&pool_, &scratch);
  auto expect = [&](uint16_t limit, uint16_t expected) {
    uint16_t units = 0;
    IREE_ASSERT_OK(loom_low_allocation_active_capacity_prefix_units(
        &capacity, &descriptor_set, &liveness, &unit_liveness, &placement,
        /*reg_class_id=*/0, limit, &scratch, &units));
    EXPECT_EQ(units, expected);
    EXPECT_EQ(scratch.used_allocation_size, 0u);
  };
  // The other bank and unrestricted scalar never contribute. Subsets nest.
  expect(2, 1);
  expect(4, 3);
  expect(8, 4);
  operands[0].addressable_unit_count = 2;
  expect(2, 2);  // Three claims cannot require more than the two legal units.
  values[4].acquisition_start_point = starts[5] = 5;
  expect(4, 2);  // Touching lifetimes can reuse the same units.
  // Changing value ordinals preserves interval constraints and storage.
  std::swap(indices[0], indices[1]);
  std::swap(values[0], values[1]);
  expect(4, 2);
  operands[1].addressable_unit_count = 8;
  expect(8, 0);  // Every interval in this bank is already restricted.
  iree_arena_deinitialize(&scratch);
}

TEST_F(LowAllocationActiveCapacityTest, TraversesBothDirectionsAndCycles) {
  // The root has the latest start; a cycle and a reverse edge reach the early
  // definition. Unconnected values retain their own start.
  ExpectCapacity({Interval(8, 10, 4), Interval(4, 6, 2), Interval(0, 2, 1),
                  Interval(3, 5, 8)},
                 /*expected_units=*/14, /*expected_points=*/11,
                 /*edges=*/{{0, 1}, {1, 0}, {2, 1}});
}

TEST_F(LowAllocationActiveCapacityTest, IgnoresNonallocatableComponents) {
  loom_liveness_interval_t nonallocatable = {};
  ExpectCapacity({nonallocatable, nonallocatable, Interval(2, 4, 3)},
                 /*expected_units=*/3, /*expected_points=*/5,
                 /*edges=*/{{0, 1}, {1, 0}});
}

TEST_F(LowAllocationActiveCapacityTest, IncludesRefinedStorageEnds) {
  ExpectCapacity({Interval(0, 2, 2), Interval(3, 5, 4)},
                 /*expected_units=*/6, /*expected_points=*/9,
                 /*edges=*/{}, /*refined_ends=*/{2, 8, 5, 5, 5, 5});
}

TEST_F(LowAllocationActiveCapacityTest, ReleasesBeforeSamePointActivation) {
  ExpectCapacity({Interval(0, 2, 4), Interval(2, 4, 8), Interval(4, 6, 2)},
                 /*expected_units=*/8, /*expected_points=*/7);
  ExpectCapacity({}, /*expected_units=*/0, /*expected_points=*/1);
}

}  // namespace
}  // namespace loom
