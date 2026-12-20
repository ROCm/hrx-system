// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/allocation/search.h"

#include <utility>
#include <vector>

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/codegen/low/allocation/spill_search.h"
#include "loom/codegen/low/rematerialization_facts.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/target/registers.h"
#include "loom/target/residency.h"

namespace loom {
namespace {

TEST(LowAllocationSearchOrderTest, AccountsForOneMissingSpanInItsOwnClass) {
  const iree_string_view_t names[] = {IREE_SVL("a"), IREE_SVL("b")};
  const loom_target_residency_cliff_t direct[] = {{0, 5, 4, 3}};
  const loom_target_residency_cliff_range_t ranges[] = {{0, 1}, {1, 0}};
  const loom_target_residency_derived_resource_t shared = {
      .name = IREE_SVL("shared"),
      .pool_units = 32,
      .allocation_granularity = 1,
      .member_count = 2,
      .cliff_count = 1,
  };
  const loom_target_residency_derived_member_t members[] = {{0, 0, 1},
                                                            {0, 1, 1}};
  const loom_target_residency_cliff_t combined[] = {{0, 8, 4, 2}};
  const loom_target_residency_model_t model = {
      .best_tier = 4,
      .direct_resources = {names, direct, 1, ranges, 2},
      .derived_resources = {&shared, 1, members, 2, combined, 1},
  };
  const uint32_t retained[] = {4, 2};
  const uint32_t one_more[] = {5, 2};
  const uint32_t two_more[] = {6, 2};
  const uint32_t both_grow[] = {5, 3};
  const auto view = loom_target_residency_view(&model, 4);
  auto accepts = [&](uint16_t id, uint32_t width, const uint32_t* candidate) {
    const auto budget = loom_low_allocation_search_prefix_budget(
        view, id, 8, retained, width, 8, 8);
    return loom_low_allocation_search_prefix_preserves_residency(
        view, id, budget, retained, candidate);
  };
  EXPECT_TRUE(accepts(0, 0, retained));
  EXPECT_FALSE(accepts(0, 0, one_more));
  EXPECT_TRUE(accepts(0, 1, one_more));
  EXPECT_FALSE(accepts(1, 1, one_more));
  EXPECT_FALSE(accepts(0, 1, two_more));
  EXPECT_TRUE(accepts(0, 2, two_more));
  // The second extra unit belongs to b. Even a wide spill in a cannot pay
  // for the combined-resource cliff crossed by growing b.
  EXPECT_FALSE(accepts(0, 2, both_grow));

  // A fixed ceiling can hide a cliff. The launch minimum still applies when
  // there is no legal incumbent or a missing span covers the whole increase.
  const auto bounded = loom_target_residency_view_with_bounds(&model, 3, 3);
  const auto limit = loom_low_allocation_search_prefix_budget(
      bounded, 0, 8, retained, 2, 8, 8);
  EXPECT_EQ(limit.max_units, 5u);
  const auto required =
      loom_low_allocation_search_prefix_budget(bounded, 0, 8, nullptr, 0, 8, 8);
  EXPECT_TRUE(loom_low_allocation_search_prefix_preserves_residency(
      bounded, 0, limit, retained, one_more));
  EXPECT_TRUE(loom_low_allocation_search_prefix_preserves_residency(
      bounded, 0, required, nullptr, one_more));
  EXPECT_FALSE(loom_low_allocation_search_prefix_preserves_residency(
      bounded, 0, required, nullptr, two_more));
  EXPECT_FALSE(loom_low_allocation_search_prefix_preserves_residency(
      bounded, 0, limit, retained, two_more));
  EXPECT_TRUE(loom_low_allocation_search_prefix_preserves_residency(
      {}, 0, {}, retained, two_more));
}

TEST(LowAllocationSearchOrderTest, ProtectsTierRecoverableAfterFragmentation) {
  const iree_string_view_t names[] = {IREE_SVL("vector")};
  const loom_target_residency_cliff_t cliffs[] = {{0, 13, 6, 5}};
  const loom_target_residency_cliff_range_t ranges[] = {{0, 1}};
  const loom_target_residency_model_t model = {
      .best_tier = 6,
      .direct_resources = {names, cliffs, 1, ranges, 1},
  };
  const uint32_t retained[] = {15};
  const uint32_t larger[] = {16};
  auto budget_for = [&](uint32_t required, uint32_t shifted) {
    return loom_low_allocation_search_prefix_budget(
        loom_target_residency_view_with_bounds(&model, 6, required), 0,
        /*max_units=*/16, retained, /*memory_spill_units=*/1,
        /*peak_live_units=*/11, shifted);
  };
  // Both colorings appear to reach only tier 5. Tighter packing could
  // reach 6, which may fit another workgroup, so use its last legal unit.
  for (uint32_t required : {0u, 2u, 3u}) {
    const auto view =
        loom_target_residency_view_with_bounds(&model, 6, required);
    const auto budget = budget_for(required, 16);
    EXPECT_EQ(budget.minimum_tier, 6u);
    EXPECT_EQ(budget.max_units, 12u);
    EXPECT_FALSE(loom_low_allocation_search_prefix_preserves_residency(
        view, 0, budget, retained, larger));
  }
  // Both tiers fit one workgroup. The room needed to move first-fit
  // values past the restricted demand still bounds the trial.
  EXPECT_EQ(budget_for(5, 12).max_units, 12u);
  EXPECT_EQ(budget_for(5, 13).max_units, 16u);
  const auto single = loom_target_residency_view_with_bounds(&model, 6, 5);
  EXPECT_TRUE(loom_low_allocation_search_prefix_preserves_residency(
      single, 0, budget_for(5, 13), retained, larger));
}

TEST(LowAllocationSearchOrderTest, VisitsEveryLegalBaseWithAlignedBasesFirst) {
  for (uint32_t required : {1u, 2u, 4u}) {
    for (uint32_t preferred : {required, required * 2, required * 4}) {
      for (uint32_t last_base = 0; last_base < 32; ++last_base) {
        uint64_t visited = 0;
        const uint32_t preferred_count = last_base / preferred + 1;
        for (uint32_t i = 0; i <= last_base / required; ++i) {
          const uint32_t base =
              loom_low_allocation_search_linear_candidate_base(
                  i, last_base, required, preferred);
          ASSERT_LE(base, last_base);
          EXPECT_EQ(base % required, 0u);
          EXPECT_EQ(visited & (UINT64_C(1) << base), 0u);
          EXPECT_EQ(base % preferred == 0, i < preferred_count);
          visited |= UINT64_C(1) << base;
        }
      }
    }
  }
  EXPECT_EQ(loom_low_allocation_search_linear_candidate_base(UINT32_MAX,
                                                             UINT32_MAX, 1, 4),
            UINT32_MAX);
}

class LowAllocationSearchTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &block_pool_);
    iree_arena_initialize(&block_pool_, &arena_);
    loom_context_initialize(iree_allocator_system(), &context_);
    IREE_ASSERT_OK(loom_context_finalize(&context_));
  }

  void TearDown() override {
    iree_arena_deinitialize(&arena_);
    loom_context_deinitialize(&context_);
    iree_arena_block_pool_deinitialize(&block_pool_);
  }

  loom_module_t* AllocateModule() {
    loom_module_t* module = nullptr;
    IREE_CHECK_OK(loom_module_allocate(&context_, IREE_SV("test"), &block_pool_,
                                       nullptr, iree_allocator_system(),
                                       &module));
    return module;
  }

  // Backing blocks for module and allocation scratch.
  iree_arena_block_pool_t block_pool_;
  // Scratch storage for native allocation queries.
  iree_arena_allocator_t arena_;
  // Context shared by the fixture's modules.
  loom_context_t context_;
};

loom_liveness_value_class_t RegisterValueClass(uint64_t descriptor_set_id,
                                               uint16_t register_class_id = 0) {
  loom_liveness_value_class_t value_class = {
      .type_kind = LOOM_TYPE_REGISTER,
      .register_class_id = register_class_id,
      .register_descriptor_set_stable_id = descriptor_set_id,
  };
  return value_class;
}

loom_liveness_interval_t Interval(loom_value_id_t value_id, uint32_t start,
                                  uint32_t end,
                                  loom_liveness_value_class_t value_class,
                                  uint32_t unit_count) {
  loom_liveness_interval_t interval = {
      .value_id = value_id,
      .start_point = start,
      .end_point = end,
      .value_class = value_class,
      .unit_count = unit_count,
  };
  return interval;
}

loom_low_allocation_assignment_t Assignment(
    loom_value_id_t value_id, uint32_t start, uint32_t end,
    loom_liveness_value_class_t value_class, uint32_t location_base,
    uint32_t location_count, uint32_t unit_point_start) {
  loom_low_allocation_assignment_t assignment = {
      .value_id = value_id,
      .descriptor_reg_class_id = value_class.register_class_id,
      .start_point = start,
      .end_point = end,
      .unit_count = location_count,
      .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      .location_base = location_base,
      .location_count = location_count,
      .unit_point_start = unit_point_start,
  };
  return assignment;
}

loom_low_allocation_class_capacity_t Capacity(uint32_t max_units) {
  loom_low_allocation_class_capacity_t capacity = {
      .descriptor_reg_class_id = 0,
      .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      .max_units = max_units,
      .spill_unit_bits = 32,
      .spill_slot_space = LOOM_LOW_SPILL_SLOT_SPACE_UNKNOWN,
      .is_spillable = true,
      .is_bounded = true,
  };
  return capacity;
}

loom_low_descriptor_set_t DescriptorSet(const loom_low_reg_class_t* reg_class,
                                        uint64_t stable_id) {
  loom_low_descriptor_set_t descriptor_set = {
      .stable_id = stable_id,
      .reg_classes = reg_class,
      .reg_class_count = 1,
  };
  return descriptor_set;
}

loom_low_reg_class_t RegClass(uint32_t allocatable_count,
                              loom_low_reg_class_flags_t flags) {
  loom_low_reg_class_t reg_class = {
      .flags = flags,
      .alloc_unit_bits = 32,
      .allocatable_count = (uint16_t)allocatable_count,
      .spill_unit_bits = 32,
      .spill_alignment_log2 = 0x40,
  };
  return reg_class;
}

loom_low_resolved_target_t ResolvedTarget(
    const loom_low_descriptor_set_t* descriptor_set) {
  loom_low_resolved_target_t target = {
      .descriptor_set = descriptor_set,
  };
  target.descriptor_set_key = IREE_SV("test");
  return target;
}

loom_liveness_block_info_t Block(uint32_t start_point, uint32_t end_point) {
  loom_liveness_block_info_t block = {
      .start_point = start_point,
      .end_point = end_point,
  };
  return block;
}

loom_value_id_t DefineValue(loom_module_t* module, uint64_t descriptor_set_id,
                            uint32_t unit_count,
                            uint16_t register_class_id = 0) {
  loom_value_id_t value_id = LOOM_VALUE_ID_INVALID;
  IREE_CHECK_OK(loom_module_define_value(
      module,
      loom_low_register_type(descriptor_set_id, register_class_id, unit_count),
      &value_id));
  return value_id;
}

loom_low_placement_relation_t LocationRelation(
    loom_value_ordinal_t result_ordinal, loom_value_ordinal_t source_ordinal,
    loom_low_placement_relation_kind_t kind, uint32_t location_mask,
    uint16_t priority = 2) {
  loom_low_placement_relation_t relation = {
      .result_ordinal = result_ordinal,
      .source_ordinal = source_ordinal,
      .unit_count = 1,
      .location_mask = location_mask,
      .kind = kind,
      .cause = LOOM_LOW_PLACEMENT_CAUSE_SCHEDULE_PAIR_AFFINITY,
      .flags = LOOM_LOW_PLACEMENT_RELATION_FLAG_PREFERRED,
      .priority = priority,
  };
  return relation;
}

uint32_t FindFreeLocationWithPlacement(
    loom_module_t* module, iree_arena_allocator_t* arena,
    loom_value_id_t candidate_value, loom_value_id_t counterpart_value,
    uint32_t max_units, loom_low_placement_relation_t* relation,
    const loom_low_descriptor_set_t* physical_descriptor_set = nullptr,
    const loom_low_allocation_assignment_t* retained_assignment = nullptr,
    loom_target_residency_view_t residency = {}) {
  loom_module_value_ordinal_scratch_acquire(module);
  loom_module_value_ordinal_scratch_set(module, candidate_value,
                                        /*ordinal=*/0);
  loom_module_value_ordinal_scratch_set(module, counterpart_value,
                                        /*ordinal=*/1);

  const uint64_t descriptor_set_id = 5;
  const loom_liveness_value_class_t value_class =
      RegisterValueClass(descriptor_set_id);
  const loom_liveness_interval_t intervals[] = {
      Interval(candidate_value, /*start=*/2, /*end=*/6, value_class,
               /*unit_count=*/1),
      Interval(counterpart_value, /*start=*/0, /*end=*/1, value_class,
               /*unit_count=*/1),
  };
  const uint32_t interval_indices[] = {0, 1};
  const loom_value_id_t value_ids[] = {candidate_value, counterpart_value};
  const loom_liveness_block_info_t blocks[] = {
      Block(/*start_point=*/0, /*end_point=*/8),
  };
  loom_liveness_analysis_t liveness = {
      .blocks = blocks,
      .block_count = IREE_ARRAYSIZE(blocks),
      .intervals = intervals,
      .interval_count = IREE_ARRAYSIZE(intervals),
      .value_ids = value_ids,
      .value_count = IREE_ARRAYSIZE(value_ids),
      .value_interval_indices = interval_indices,
  };

  loom_low_allocation_unit_liveness_value_t unit_values[] = {{0, 2}, {1, 0}};
  uint32_t unit_end_points[] = {6, 1};
  uint64_t edge_handoff_words[] = {0};
  loom_low_allocation_unit_liveness_t unit_liveness = {
      .values = unit_values,
      .end_points = unit_end_points,
      .point_count = IREE_ARRAYSIZE(unit_end_points),
      .values_with_incomplete_storage_segments = {liveness.value_count,
                                                  edge_handoff_words},
  };

  const loom_low_reg_class_t reg_class =
      RegClass(max_units, LOOM_LOW_REG_CLASS_FLAG_PHYSICAL);
  const loom_low_descriptor_set_t descriptor_set =
      physical_descriptor_set ? *physical_descriptor_set
                              : DescriptorSet(&reg_class, descriptor_set_id);
  const loom_low_resolved_target_t target = ResolvedTarget(&descriptor_set);
  uint32_t max_assigned_location_end_by_reg_class[] = {1};
  loom_low_allocation_target_constraints_t target_constraints = {
      .target = &target,
      .max_assigned_location_end_by_reg_class =
          max_assigned_location_end_by_reg_class,
  };

  const uint32_t counterpart_base =
      physical_descriptor_set
          ? loom_low_descriptor_set_physical_register_candidate(
                physical_descriptor_set, 0, 0)
          : 0;
  const loom_low_allocation_assignment_t assignments[] = {
      Assignment(counterpart_value, /*start=*/0, /*end=*/1, value_class,
                 counterpart_base,
                 /*location_count=*/1,
                 /*unit_point_start=*/1),
  };
  const uint32_t assignment_indices_by_value_ordinal[] = {UINT32_MAX, 0};
  loom_low_allocation_assignment_map_t assignment_map = {
      .module = module,
      .liveness = &liveness,
      .assignments = assignments,
      .assignment_count = IREE_ARRAYSIZE(assignments),
      .assignment_indices_by_value_ordinal =
          assignment_indices_by_value_ordinal,
  };

  loom_low_allocation_active_set_t active_set = {};
  IREE_CHECK_OK(loom_low_allocation_active_set_initialize(
      &descriptor_set, &unit_liveness, /*assignment_capacity=*/1,
      /*program_point_count=*/9, max_units, arena, &active_set));
  loom_low_allocation_storage_lease_state_t storage_leases = {};

  loom_low_placement_relation_range_t result_ranges[2] = {};
  loom_low_placement_relation_range_t source_ranges[2] = {};
  const uint32_t source_relation_indices[] = {0};
  loom_low_placement_table_t placement = {};
  if (relation != nullptr) {
    result_ranges[relation->result_ordinal] = {
        .start = 0,
        .count = 1,
    };
    source_ranges[relation->source_ordinal] = {
        .start = 0,
        .count = 1,
    };
    placement.value_ids = value_ids;
    placement.value_count = IREE_ARRAYSIZE(value_ids);
    placement.relations = relation;
    placement.relation_count = 1;
    placement.location_relation_count = 1;
    placement.ranges_by_result_ordinal = result_ranges;
    placement.relation_indices_by_source_ordinal = source_relation_indices;
    placement.ranges_by_source_ordinal = source_ranges;
  }

  loom_low_allocation_search_context_t context = {
      .module = module,
      .descriptor_set = &descriptor_set,
      .liveness = &liveness,
      .unit_liveness = &unit_liveness,
      .target_constraints = &target_constraints,
      .assignment_map = &assignment_map,
      .placement = &placement,
      .active_set = &active_set,
      .storage_leases = &storage_leases,
      .residency = residency,
  };
  const loom_low_allocation_assignment_t* retained_assignments[] = {
      retained_assignment, &assignments[0]};
  if (retained_assignment != nullptr) {
    context.retained_assignments_by_value_ordinal = retained_assignments;
  }

  const loom_low_placement_value_ref_t refs[] = {
      {0, LOOM_LOW_PLACEMENT_VALUE_RESULT, 0},
      {1, LOOM_LOW_PLACEMENT_VALUE_RESULT, 0},
  };
  loom_low_placement_predicate_t predicate = {
      .result = 0,
      .source = 1,
      .unit_count = 1,
  };
  const loom_low_placement_clause_t clause = {0, 1, 1,
                                              LOOM_LOW_PLACEMENT_CLAUSE_ANY};
  const loom_low_placement_preference_t preference = {refs, &predicate, &clause,
                                                      2, 1};
  loom_low_placement_preference_use_t use = {&preference, 0, 1};
  loom_low_placement_preference_binding_t bindings[2] = {};
  const uint32_t use_indices[] = {0, 0};
  const uint32_t offsets[] = {0, 1, 2};
  loom_low_placement_preference_index_t preferences = {};
  loom_low_allocation_preference_workspace_t workspace = {};
  if (relation &&
      relation->cause == LOOM_LOW_PLACEMENT_CAUSE_SCHEDULE_PAIR_AFFINITY) {
    predicate.kind = relation->kind;
    predicate.location_mask = relation->location_mask;
    use.priority = relation->priority;
    bindings[0] = {relation->result_ordinal, 0};
    bindings[1] = {relation->source_ordinal, 1};
    preferences.uses = &use;
    preferences.bindings = bindings;
    preferences.use_indices = use_indices;
    preferences.offsets_by_origin = offsets;
    preferences.use_count = 1;
    preferences.binding_count = 2;
    preferences.max_incident_use_count = 1;
    preferences.max_incident_binding_count = 2;
    IREE_CHECK_OK(loom_low_allocation_preference_workspace_initialize(
        &preferences, arena, &workspace));
    context.preferences = &preferences;
    context.preference_workspace = &workspace;
  }

  uint32_t location_base = UINT32_MAX;
  if (!loom_low_allocation_search_find_free_location(
          &context, &intervals[0], Capacity(max_units), &location_base)) {
    location_base = UINT32_MAX;
  }

  loom_module_value_ordinal_scratch_clear(module, candidate_value);
  loom_module_value_ordinal_scratch_clear(module, counterpart_value);
  loom_module_value_ordinal_scratch_release(module);
  return location_base;
}

struct StorageLeaseSearchOptions {
  // Optional residency tiers used to decide whether releasing is worthwhile.
  loom_target_residency_view_t residency = {};
  // Width of the candidate register tuple.
  uint32_t unit_count = 1;
  // Base of the single leased register.
  uint32_t lease_base = 0;
  // Registers below this base are unavailable to either release policy.
  uint32_t reserved_prefix = 0;
  // Low registers preferred by other intervals but legal for this one.
  uint16_t prefix_units = 0;
  // Release policy declared by the storage-lease producer.
  loom_low_storage_lease_flags_t lease_flags = 0;
  // Whether the lease protects a pending write from an earlier block.
  bool predecessor_result = false;
};

uint32_t FindFreeLocationWithStorageLease(
    loom_module_t* module, iree_arena_allocator_t* arena,
    const StorageLeaseSearchOptions& options,
    bool use_anonymous_lifetime = false) {
  const uint64_t descriptor_set_id = 29;
  const loom_value_id_t candidate_value =
      DefineValue(module, descriptor_set_id, options.unit_count);
  const loom_value_id_t leased_value =
      DefineValue(module, descriptor_set_id, /*unit_count=*/1);
  loom_module_value_ordinal_scratch_acquire(module);
  loom_module_value_ordinal_scratch_set(module, candidate_value,
                                        /*ordinal=*/0);
  loom_module_value_ordinal_scratch_set(module, leased_value, /*ordinal=*/1);

  const loom_liveness_value_class_t value_class =
      RegisterValueClass(descriptor_set_id);
  const loom_liveness_interval_t intervals[] = {
      Interval(candidate_value, /*start=*/2, /*end=*/4, value_class,
               options.unit_count),
      Interval(leased_value, /*start=*/0, /*end=*/1, value_class,
               /*unit_count=*/1),
  };
  const uint32_t interval_indices[] = {0, 1};
  loom_value_id_t value_ids[] = {candidate_value, leased_value};
  const uint32_t first_block_end = options.predecessor_result ? 2 : 4;
  const loom_liveness_block_info_t blocks[] = {
      Block(/*start_point=*/0, first_block_end),
      Block(first_block_end, /*end_point=*/4),
  };
  loom_liveness_analysis_t liveness = {
      .blocks = blocks,
      .block_count = options.predecessor_result ? 2u : 1u,
      .intervals = intervals,
      .interval_count = IREE_ARRAYSIZE(intervals),
      .value_ids = value_ids,
      .value_count = IREE_ARRAYSIZE(value_ids),
      .value_interval_indices = interval_indices,
  };
  loom_local_value_domain_t value_domain = {
      .module = module,
      .value_ids = value_ids,
      .value_count = IREE_ARRAYSIZE(value_ids),
      .flags = LOOM_LOCAL_VALUE_DOMAIN_FLAG_ACQUIRED,
  };

  loom_low_allocation_unit_liveness_value_t unit_values[] = {
      {0, 2}, {options.unit_count, 0}};
  std::vector<uint32_t> unit_end_points(options.unit_count + 1, 4);
  unit_end_points.back() = 1;
  uint64_t edge_handoff_words[] = {0};
  loom_low_allocation_unit_liveness_t unit_liveness = {
      .values = unit_values,
      .end_points = unit_end_points.data(),
      .point_count = unit_end_points.size(),
      .values_with_incomplete_storage_segments =
          {
              liveness.value_count,
              edge_handoff_words,
          },
  };

  const loom_low_reg_class_t reg_class =
      RegClass(/*allocatable_count=*/0, LOOM_LOW_REG_CLASS_FLAG_PHYSICAL);
  const loom_low_descriptor_set_t descriptor_set =
      DescriptorSet(&reg_class, descriptor_set_id);
  const loom_low_resolved_target_t target = ResolvedTarget(&descriptor_set);
  uint32_t max_assigned_location_end_by_reg_class[] = {options.lease_base + 1};
  loom_low_allocation_target_constraints_t target_constraints = {
      .target = &target,
      .max_assigned_location_end_by_reg_class =
          max_assigned_location_end_by_reg_class,
  };
  loom_low_allocation_resolved_reserved_range_t reserved = {
      0, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, 0,
      options.reserved_prefix};
  if (options.reserved_prefix != 0) {
    target_constraints.reserved_ranges = &reserved;
    target_constraints.reserved_range_count = 1;
  }

  const loom_low_allocation_assignment_t assignments[] = {
      Assignment(leased_value, /*start=*/0, /*end=*/1, value_class,
                 options.lease_base, /*location_count=*/1,
                 /*unit_point_start=*/options.unit_count),
  };
  const uint32_t assignment_indices_by_value_ordinal[] = {UINT32_MAX, 0};
  loom_low_allocation_assignment_map_t assignment_map = {
      .module = module,
      .liveness = &liveness,
      .assignments = assignments,
      .assignment_count = IREE_ARRAYSIZE(assignments),
      .assignment_indices_by_value_ordinal =
          assignment_indices_by_value_ordinal,
  };

  loom_low_allocation_active_set_t active_set = {};
  IREE_CHECK_OK(loom_low_allocation_active_set_initialize(
      &descriptor_set, &unit_liveness, /*assignment_capacity=*/1,
      /*program_point_count=*/5, /*unit_capacity=*/32, arena, &active_set));

  loom_low_schedule_block_t schedule_blocks[2] = {};
  schedule_blocks[0].scheduled_node_count = first_block_end;
  schedule_blocks[1].scheduled_node_start = first_block_end;
  schedule_blocks[1].scheduled_node_count = 4 - first_block_end;
  loom_low_schedule_node_t schedule_nodes[4] = {};
  for (uint32_t i = first_block_end; i < 4; ++i) {
    schedule_nodes[i].block_index = 1;
  }
  uint32_t scheduled_node_indices[] = {0, 1, 2, 3};
  const uint32_t value_producer_nodes[] = {
      LOOM_LOW_SCHEDULE_NODE_NONE,
      LOOM_LOW_SCHEDULE_NODE_NONE,
  };
  loom_low_schedule_table_t schedule = {
      .value_ids = value_ids,
      .value_count = IREE_ARRAYSIZE(value_ids),
      .value_producer_nodes = value_producer_nodes,
      .blocks = schedule_blocks,
      .block_count = liveness.block_count,
      .nodes = schedule_nodes,
      .node_count = IREE_ARRAYSIZE(schedule_nodes),
      .scheduled_node_indices = scheduled_node_indices,
      .scheduled_node_count = IREE_ARRAYSIZE(scheduled_node_indices),
  };
  loom_low_storage_lease_record_t lease_records[] = {{}};
  lease_records[0].kind = options.predecessor_result
                              ? LOOM_LOW_STORAGE_LEASE_RESULT_WRITE
                              : LOOM_LOW_STORAGE_LEASE_SOURCE_READ;
  lease_records[0].flags = options.lease_flags;
  lease_records[0].packet_index = 0;
  lease_records[0].release_scope =
      LOOM_LOW_STORAGE_LEASE_RELEASE_SCOPE_PROGRESS_CLASS;
  loom_low_storage_lease_table_t lease_table = {
      .schedule = &schedule,
      .records = lease_records,
      .record_count = IREE_ARRAYSIZE(lease_records),
  };
  loom_low_allocation_storage_lease_t lease_instances[] = {{}};
  lease_instances[0].lease_record_index = 0;
  lease_instances[0].value_id = leased_value;
  lease_instances[0].start_point = 0;
  lease_instances[0].end_point = 4;
  lease_instances[0].release_action_index =
      LOOM_LOW_STORAGE_RELEASE_ACTION_INDEX_NONE;
  lease_instances[0].descriptor_reg_class_id = 0;
  lease_instances[0].location_kind =
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER;
  lease_instances[0].location_base = options.lease_base;
  lease_instances[0].location_count = 1;
  uint8_t lease_instance_written[] = {1};
  loom_low_allocation_storage_lease_state_t storage_leases = {
      .lease_table = &lease_table,
      .value_domain = &value_domain,
      .unit_liveness = &unit_liveness,
      .instances = lease_instances,
      .instance_written = lease_instance_written,
  };
  storage_leases.pressure_release_record_count = iree_any_bit_set(
      options.lease_flags, LOOM_LOW_STORAGE_LEASE_FLAG_RELEASE_FOR_PRESSURE);

  loom_low_allocation_search_context_t context = {};
  loom_low_placement_table_t placement = {};
  context.placement = &placement;
  context.module = module;
  context.descriptor_set = &descriptor_set;
  context.liveness = &liveness;
  context.unit_liveness = &unit_liveness;
  context.target_constraints = &target_constraints;
  context.residency = options.residency;
  context.packed_prefix = {.descriptor_reg_class_id = 0, .unit_count = 6};
  context.prefix_units = options.prefix_units;
  context.assignment_map = &assignment_map;
  context.active_set = &active_set;
  context.storage_leases = &storage_leases;

  uint32_t location_base = UINT32_MAX;
  if (use_anonymous_lifetime) {
    const loom_low_allocation_search_query_t query = {
        .candidate = Assignment(LOOM_VALUE_ID_INVALID, intervals[0].start_point,
                                intervals[0].end_point, value_class,
                                /*location_base=*/0, intervals[0].unit_count,
                                unit_values[0].unit_point_start),
        .semantic_value_ordinal = LOOM_VALUE_ORDINAL_INVALID,
        .storage_origin = LOOM_LOW_ALLOCATION_STORAGE_ORIGIN_INVALID,
        .alignment = 1,
    };
    EXPECT_TRUE(loom_low_allocation_search_find_physical_location(
        &context, &query, Capacity(/*max_units=*/8), &location_base));
  } else {
    EXPECT_TRUE(loom_low_allocation_search_find_free_location(
        &context, &intervals[0], Capacity(/*max_units=*/8), &location_base));
  }

  loom_module_value_ordinal_scratch_clear(module, candidate_value);
  loom_module_value_ordinal_scratch_clear(module, leased_value);
  loom_module_value_ordinal_scratch_release(module);
  return location_base;
}

uint32_t FindFreeLocationWithStorageLeaseAtResidencyCliff(
    loom_module_t* module, iree_arena_allocator_t* arena, uint32_t cliff_units,
    uint32_t tier_limit = UINT32_MAX) {
  const iree_string_view_t resource_names[] = {IREE_SVL("register")};
  const loom_target_residency_cliff_t cliffs[] = {
      {
          .resource_id = 0,
          .cliff_units = cliff_units,
          .tier_before = 4,
          .tier_after = 2,
      },
  };
  const loom_target_residency_cliff_range_t cliff_ranges[] = {
      {.start = 0, .count = 1},
  };
  const loom_target_residency_model_t residency_model = {
      .best_tier = 4,
      .direct_resources =
          {
              .names = resource_names,
              .cliffs = cliffs,
              .cliff_count = IREE_ARRAYSIZE(cliffs),
              .cliff_ranges = cliff_ranges,
              .resource_count = IREE_ARRAYSIZE(resource_names),
          },
  };
  StorageLeaseSearchOptions options;
  options.residency = loom_target_residency_view(&residency_model, tier_limit);
  return FindFreeLocationWithStorageLease(module, arena, options);
}

TEST_F(LowAllocationSearchTest, PreservesFirstFitWithoutPlacementPreference) {
  loom_module_t* module = AllocateModule();
  const loom_value_id_t candidate_value = DefineValue(module, 5, 1);
  const loom_value_id_t counterpart_value = DefineValue(module, 5, 1);

  EXPECT_EQ(FindFreeLocationWithPlacement(
                module, &arena_, candidate_value, counterpart_value,
                /*max_units=*/4, /*relation=*/nullptr),
            0u);

  loom_module_free(module);
}

TEST_F(LowAllocationSearchTest,
       RetainsLocationInsteadOfSearchingLowerRegisters) {
  loom_module_t* module = AllocateModule();
  const loom_value_id_t candidate_value = DefineValue(module, 5, 1);
  const loom_value_id_t counterpart_value = DefineValue(module, 5, 1);
  const auto retained = Assignment(candidate_value, 2, 6, RegisterValueClass(5),
                                   /*location_base=*/3, /*location_count=*/1,
                                   /*unit_point_start=*/0);

  EXPECT_EQ(FindFreeLocationWithPlacement(
                module, &arena_, candidate_value, counterpart_value,
                /*max_units=*/4, /*relation=*/nullptr,
                /*physical_descriptor_set=*/nullptr, &retained),
            3u);
  // A tighter current budget rejects the replay even though lower locations
  // are free. Choosing another location would not preserve the allocation.
  EXPECT_EQ(FindFreeLocationWithPlacement(
                module, &arena_, candidate_value, counterpart_value,
                /*max_units=*/3, /*relation=*/nullptr,
                /*physical_descriptor_set=*/nullptr, &retained),
            UINT32_MAX);

  loom_module_free(module);
}

TEST_F(LowAllocationSearchTest, ExplicitCandidateOrderAndSoftPreference) {
  loom_module_t* module = AllocateModule();
  const loom_value_id_t candidate_value = DefineValue(module, 5, 1);
  const loom_value_id_t counterpart_value = DefineValue(module, 5, 1);
  loom_low_reg_class_t reg_class =
      RegClass(4, LOOM_LOW_REG_CLASS_FLAG_PHYSICAL |
                      LOOM_LOW_REG_CLASS_FLAG_EXPLICIT_PHYSICAL_REGISTERS);
  const loom_low_physical_register_t registers[] = {
      {0, 0, 1, 0}, {0, 1, 1, 0}, {0, 2, 1, 0}, {0, 3, 1, 0}};
  const uint16_t atomic_units[] = {0, 1, 2, 3};
  reg_class.candidate_lookup.register_count = 4;
  const uint16_t candidate_ordinals[] = {2, 3, 0, 1};
  const uint16_t candidates[] = {2, 3, 0, 1};
  uint16_t allocation_ordinals[] = {0, 1, 2, 3};
  loom_low_descriptor_set_t descriptor_set = DescriptorSet(&reg_class, 5);
  descriptor_set.physical_registers = registers;
  descriptor_set.physical_register_count = IREE_ARRAYSIZE(registers);
  descriptor_set.physical_register_atomic_units = atomic_units;
  descriptor_set.physical_register_atomic_unit_count =
      IREE_ARRAYSIZE(atomic_units);
  descriptor_set.physical_register_candidate_ordinals = candidate_ordinals;
  descriptor_set.physical_register_candidate_ordinal_count =
      IREE_ARRAYSIZE(candidate_ordinals);
  descriptor_set.physical_register_candidate_ids = candidates;
  descriptor_set.physical_register_allocation_ordinals = allocation_ordinals;
  descriptor_set.physical_register_candidate_count = IREE_ARRAYSIZE(candidates);

  EXPECT_EQ(FindFreeLocationWithPlacement(
                module, &arena_, candidate_value, counterpart_value,
                /*max_units=*/4, /*relation=*/nullptr, &descriptor_set),
            2u);
  const iree_string_view_t resource_names[] = {IREE_SVL("register")};
  const loom_target_residency_cliff_t cliffs[] = {{0, 3, 4, 2}};
  const loom_target_residency_cliff_range_t cliff_ranges[] = {{0, 1}};
  const loom_target_residency_model_t residency_model = {
      .best_tier = 4,
      .direct_resources =
          {
              .names = resource_names,
              .cliffs = cliffs,
              .cliff_count = IREE_ARRAYSIZE(cliffs),
              .cliff_ranges = cliff_ranges,
              .resource_count = IREE_ARRAYSIZE(resource_names),
          },
  };
  // Candidate order is a packing preference, not permission to lower the
  // attainable residency tier when a lower-pressure semantic ordinal is free.
  allocation_ordinals[0] = 2;
  allocation_ordinals[1] = 3;
  allocation_ordinals[2] = 0;
  allocation_ordinals[3] = 1;
  EXPECT_EQ(FindFreeLocationWithPlacement(
                module, &arena_, candidate_value, counterpart_value,
                /*max_units=*/4, /*relation=*/nullptr, &descriptor_set),
            0u);
  EXPECT_EQ(FindFreeLocationWithPlacement(
                module, &arena_, candidate_value, counterpart_value,
                /*max_units=*/4, /*relation=*/nullptr, &descriptor_set,
                /*retained_assignment=*/nullptr,
                loom_target_residency_view(&residency_model, 4)),
            2u);
  allocation_ordinals[0] = 0;
  allocation_ordinals[1] = 1;
  allocation_ordinals[2] = 2;
  allocation_ordinals[3] = 3;
  loom_low_placement_relation_t relation = LocationRelation(
      /*result_ordinal=*/0, /*source_ordinal=*/1,
      LOOM_LOW_PLACEMENT_RELATION_DISJOINT_STORAGE, /*location_mask=*/0);
  // The first candidate is legal but has a penalty; the next candidate has
  // disjoint storage from the counterpart. A one-unit budget excludes it.
  EXPECT_EQ(FindFreeLocationWithPlacement(
                module, &arena_, candidate_value, counterpart_value,
                /*max_units=*/4, &relation, &descriptor_set),
            3u);
  EXPECT_EQ(FindFreeLocationWithPlacement(
                module, &arena_, candidate_value, counterpart_value,
                /*max_units=*/1, &relation, &descriptor_set),
            2u);
  // Packing order can prefer a higher semantic ordinal, but it cannot admit
  // that candidate into a smaller authored operand/budget window.
  allocation_ordinals[0] = 1;
  allocation_ordinals[1] = 0;
  EXPECT_EQ(FindFreeLocationWithPlacement(
                module, &arena_, candidate_value, counterpart_value,
                /*max_units=*/4, /*relation=*/nullptr, &descriptor_set),
            3u);
  EXPECT_EQ(FindFreeLocationWithPlacement(
                module, &arena_, candidate_value, counterpart_value,
                /*max_units=*/1, /*relation=*/nullptr, &descriptor_set),
            2u);
  const auto retained = Assignment(candidate_value, 2, 6, RegisterValueClass(5),
                                   /*location_base=*/3, /*location_count=*/1,
                                   /*unit_point_start=*/0);
  EXPECT_EQ(FindFreeLocationWithPlacement(module, &arena_, candidate_value,
                                          counterpart_value,
                                          /*max_units=*/4, /*relation=*/nullptr,
                                          &descriptor_set, &retained),
            3u);
  // Physical IDs retain their declared candidate domains: a valid ID can
  // still lie outside the current allocation window.
  EXPECT_EQ(FindFreeLocationWithPlacement(module, &arena_, candidate_value,
                                          counterpart_value,
                                          /*max_units=*/1, /*relation=*/nullptr,
                                          &descriptor_set, &retained),
            UINT32_MAX);
  loom_module_free(module);
}

TEST_F(LowAllocationSearchTest,
       RejectsRegisterOrdinalWhoseUnassignedPeerIsOccupied) {
  loom_module_t* module = AllocateModule();
  const uint64_t descriptor_set_id = 37;
  const loom_value_id_t candidate_value =
      DefineValue(module, descriptor_set_id, /*unit_count=*/1,
                  /*register_class_id=*/0);
  const loom_value_id_t peer_value =
      DefineValue(module, descriptor_set_id, /*unit_count=*/1,
                  /*register_class_id=*/1);
  const loom_value_id_t blocker_value =
      DefineValue(module, descriptor_set_id, /*unit_count=*/1,
                  /*register_class_id=*/1);
  loom_module_value_ordinal_scratch_acquire(module);
  loom_module_value_ordinal_scratch_set(module, candidate_value,
                                        /*ordinal=*/0);
  loom_module_value_ordinal_scratch_set(module, peer_value, /*ordinal=*/1);
  loom_module_value_ordinal_scratch_set(module, blocker_value, /*ordinal=*/2);

  const loom_liveness_value_class_t candidate_class =
      RegisterValueClass(descriptor_set_id, /*register_class_id=*/0);
  const loom_liveness_value_class_t peer_class =
      RegisterValueClass(descriptor_set_id, /*register_class_id=*/1);
  const loom_liveness_interval_t intervals[] = {
      Interval(candidate_value, /*start=*/2, /*end=*/6, candidate_class,
               /*unit_count=*/1),
      Interval(peer_value, /*start=*/2, /*end=*/6, peer_class,
               /*unit_count=*/1),
      Interval(blocker_value, /*start=*/0, /*end=*/10, peer_class,
               /*unit_count=*/1),
  };
  const uint32_t interval_indices[] = {0, 1, 2};
  const loom_value_id_t value_ids[] = {candidate_value, peer_value,
                                       blocker_value};
  const loom_liveness_block_info_t blocks[] = {
      Block(/*start_point=*/0, /*end_point=*/12),
  };
  const loom_liveness_analysis_t liveness = {
      .blocks = blocks,
      .block_count = IREE_ARRAYSIZE(blocks),
      .intervals = intervals,
      .interval_count = IREE_ARRAYSIZE(intervals),
      .value_ids = value_ids,
      .value_count = IREE_ARRAYSIZE(value_ids),
      .value_interval_indices = interval_indices,
  };
  loom_low_allocation_unit_liveness_value_t unit_values[] = {
      {0, 2}, {1, 2}, {2, 0}};
  uint32_t unit_end_points[] = {6, 6, 10};
  uint64_t edge_handoff_words[] = {0};
  loom_low_allocation_unit_liveness_t unit_liveness = {
      .values = unit_values,
      .end_points = unit_end_points,
      .point_count = IREE_ARRAYSIZE(unit_end_points),
      .values_with_incomplete_storage_segments = {liveness.value_count,
                                                  edge_handoff_words},
  };

  loom_low_reg_class_t reg_classes[] = {
      RegClass(/*allocatable_count=*/2,
               LOOM_LOW_REG_CLASS_FLAG_PHYSICAL |
                   LOOM_LOW_REG_CLASS_FLAG_EXPLICIT_PHYSICAL_REGISTERS),
      RegClass(/*allocatable_count=*/2,
               LOOM_LOW_REG_CLASS_FLAG_PHYSICAL |
                   LOOM_LOW_REG_CLASS_FLAG_EXPLICIT_PHYSICAL_REGISTERS),
  };
  reg_classes[0].physical_register_candidate_start = 0;
  reg_classes[0].candidate_lookup = {
      .ordinal_start = 0,
      .register_base = 0,
      .register_count = 2,
  };
  reg_classes[0].storage.explicit_registers.atomic_unit_count = 1;
  reg_classes[1].physical_register_candidate_start = 2;
  reg_classes[1].candidate_lookup = {
      .ordinal_start = 2,
      .register_base = 2,
      .register_count = 2,
  };
  reg_classes[1].storage.explicit_registers.atomic_unit_count = 1;
  const loom_low_physical_register_t physical_registers[] = {
      {0, 0, 1, 0}, {0, 1, 1, 0}, {0, 2, 1, 0}, {0, 3, 1, 0}};
  const uint16_t physical_atomic_units[] = {0, 1, 2, 3};
  const uint16_t candidate_ordinals[] = {0, 1, 0, 1};
  const uint16_t candidate_ids[] = {0, 1, 2, 3};
  const uint16_t allocation_ordinals[] = {0, 1, 0, 1};
  loom_low_descriptor_set_t descriptor_set = {
      .stable_id = descriptor_set_id,
      .reg_classes = reg_classes,
      .reg_class_count = IREE_ARRAYSIZE(reg_classes),
      .physical_registers = physical_registers,
      .physical_register_count = IREE_ARRAYSIZE(physical_registers),
      .physical_register_candidate_ids = candidate_ids,
      .physical_register_allocation_ordinals = allocation_ordinals,
      .physical_register_candidate_count = IREE_ARRAYSIZE(candidate_ids),
      .physical_register_candidate_ordinals = candidate_ordinals,
      .physical_register_candidate_ordinal_count =
          IREE_ARRAYSIZE(candidate_ordinals),
      .physical_register_atomic_units = physical_atomic_units,
      .physical_register_atomic_unit_count =
          IREE_ARRAYSIZE(physical_atomic_units),
      .physical_register_unit_count = IREE_ARRAYSIZE(physical_atomic_units),
  };
  const loom_low_resolved_target_t target = ResolvedTarget(&descriptor_set);
  uint32_t max_assigned_location_end_by_reg_class[] = {0, 0};
  loom_low_allocation_target_constraints_t target_constraints = {
      .target = &target,
      .max_assigned_location_end_by_reg_class =
          max_assigned_location_end_by_reg_class,
  };

  const loom_low_allocation_assignment_t assignments[] = {
      Assignment(blocker_value, /*start=*/0, /*end=*/10, peer_class,
                 /*location_base=*/2, /*location_count=*/1,
                 /*unit_point_start=*/2),
  };
  const uint32_t assignment_indices_by_value_ordinal[] = {UINT32_MAX,
                                                          UINT32_MAX, 0};
  const loom_low_allocation_assignment_map_t assignment_map = {
      .module = module,
      .liveness = &liveness,
      .assignments = assignments,
      .assignment_count = IREE_ARRAYSIZE(assignments),
      .assignment_indices_by_value_ordinal =
          assignment_indices_by_value_ordinal,
  };
  loom_low_allocation_active_set_t active_set = {};
  IREE_ASSERT_OK(loom_low_allocation_active_set_initialize(
      &descriptor_set, &unit_liveness, /*assignment_capacity=*/1,
      /*program_point_count=*/13,
      /*unit_capacity=*/IREE_ARRAYSIZE(physical_atomic_units), &arena_,
      &active_set));
  loom_low_allocation_active_set_insert(
      &active_set, &descriptor_set, assignments, IREE_ARRAYSIZE(assignments),
      /*assignment_index=*/0);

  loom_low_placement_relation_t relation = {
      .result_ordinal = 0,
      .source_ordinal = 1,
      .unit_count = 1,
      .kind = LOOM_LOW_PLACEMENT_RELATION_SAME_REGISTER_ORDINAL,
      .flags = LOOM_LOW_PLACEMENT_RELATION_FLAG_HARD,
  };
  const loom_low_placement_relation_range_t result_ranges[] = {
      {0, 1}, {0, 0}, {0, 0}};
  const uint32_t source_relation_indices[] = {0};
  const loom_low_placement_relation_range_t source_ranges[] = {
      {0, 0}, {0, 1}, {0, 0}};
  const loom_low_placement_table_t placement = {
      .value_ids = value_ids,
      .value_count = IREE_ARRAYSIZE(value_ids),
      .relations = &relation,
      .relation_count = 1,
      .location_relation_count = 1,
      .hard_location_relation_count = 1,
      .ranges_by_result_ordinal = result_ranges,
      .relation_indices_by_source_ordinal = source_relation_indices,
      .ranges_by_source_ordinal = source_ranges,
  };
  loom_low_allocation_storage_lease_state_t storage_leases = {};
  loom_low_allocation_search_context_t context = {
      .module = module,
      .descriptor_set = &descriptor_set,
      .liveness = &liveness,
      .unit_liveness = &unit_liveness,
      .target_constraints = &target_constraints,
      .assignment_map = &assignment_map,
      .placement = &placement,
      .active_set = &active_set,
      .storage_leases = &storage_leases,
  };

  uint32_t location_base = UINT32_MAX;
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &context, &intervals[0], Capacity(/*max_units=*/2), &location_base));
  // Candidate zero itself is free, but it would commit the unassigned peer to
  // the occupied physical register 2. The complete ordinal-one pair is free.
  EXPECT_EQ(location_base, 1u);

  loom_module_value_ordinal_scratch_clear(module, candidate_value);
  loom_module_value_ordinal_scratch_clear(module, peer_value);
  loom_module_value_ordinal_scratch_clear(module, blocker_value);
  loom_module_value_ordinal_scratch_release(module);
  loom_module_free(module);
}

TEST_F(LowAllocationSearchTest,
       PlannedScalarPackingPreservesWidePressureFrontier) {
  loom_module_t* module = AllocateModule();
  const uint64_t descriptor_set_id = 31;
  const loom_value_id_t scalar_value =
      DefineValue(module, descriptor_set_id, /*unit_count=*/1);
  const loom_value_id_t wide_value =
      DefineValue(module, descriptor_set_id, /*unit_count=*/4);
  const loom_value_id_t unrelated_scalar_value =
      DefineValue(module, descriptor_set_id, /*unit_count=*/1);
  loom_module_value_ordinal_scratch_acquire(module);
  loom_module_value_ordinal_scratch_set(module, scalar_value, /*ordinal=*/0);
  loom_module_value_ordinal_scratch_set(module, wide_value, /*ordinal=*/1);
  loom_module_value_ordinal_scratch_set(module, unrelated_scalar_value,
                                        /*ordinal=*/2);

  const loom_liveness_value_class_t value_class =
      RegisterValueClass(descriptor_set_id);
  const loom_liveness_interval_t intervals[] = {
      Interval(scalar_value, /*start=*/1, /*end=*/8, value_class,
               /*unit_count=*/1),
      Interval(wide_value, /*start=*/0, /*end=*/7, value_class,
               /*unit_count=*/4),
      Interval(unrelated_scalar_value, /*start=*/8, /*end=*/10, value_class,
               /*unit_count=*/1),
  };
  const uint32_t interval_indices[] = {0, 1, 2};
  const loom_value_id_t value_ids[] = {scalar_value, wide_value,
                                       unrelated_scalar_value};
  const loom_liveness_pressure_summary_t pressure_summaries[] = {
      {
          .value_class = value_class,
          .peak_live_units = 5,
      },
  };
  loom_liveness_analysis_t liveness = {
      .intervals = intervals,
      .interval_count = IREE_ARRAYSIZE(intervals),
      .value_ids = value_ids,
      .value_count = IREE_ARRAYSIZE(value_ids),
      .value_interval_indices = interval_indices,
      .pressure_summaries = pressure_summaries,
      .pressure_summary_count = IREE_ARRAYSIZE(pressure_summaries),
  };

  loom_low_allocation_unit_liveness_value_t unit_values[] = {
      {0, 1}, {1, 0}, {5, 8}};
  uint32_t unit_end_points[] = {8, 7, 7, 7, 7, 10};
  uint64_t edge_handoff_words[] = {0};
  loom_low_allocation_unit_liveness_t unit_liveness = {
      .values = unit_values,
      .end_points = unit_end_points,
      .point_count = IREE_ARRAYSIZE(unit_end_points),
      .values_with_incomplete_storage_segments =
          {
              liveness.value_count,
              edge_handoff_words,
          },
  };

  const loom_low_reg_class_t reg_class =
      RegClass(/*allocatable_count=*/8, LOOM_LOW_REG_CLASS_FLAG_PHYSICAL);
  const loom_low_descriptor_set_t descriptor_set =
      DescriptorSet(&reg_class, descriptor_set_id);
  const loom_low_resolved_target_t target = ResolvedTarget(&descriptor_set);
  uint32_t max_assigned_location_end_by_reg_class[] = {0};
  loom_low_allocation_target_constraints_t target_constraints = {
      .target = &target,
      .max_assigned_location_end_by_reg_class =
          max_assigned_location_end_by_reg_class,
  };

  const uint32_t assignment_indices_by_value_ordinal[] = {
      UINT32_MAX,
      UINT32_MAX,
      UINT32_MAX,
  };
  loom_low_allocation_assignment_t assignments[1] = {};
  loom_low_allocation_assignment_map_t assignment_map = {
      .module = module,
      .liveness = &liveness,
      .assignments = assignments,
      .assignment_indices_by_value_ordinal =
          assignment_indices_by_value_ordinal,
  };

  loom_low_allocation_active_set_t active_set = {};
  IREE_ASSERT_OK(loom_low_allocation_active_set_initialize(
      &descriptor_set, &unit_liveness, /*assignment_capacity=*/3,
      /*program_point_count=*/11, /*unit_capacity=*/6, &arena_, &active_set));
  loom_low_allocation_storage_lease_state_t storage_leases = {};
  loom_low_allocation_search_context_t context = {};
  loom_low_placement_table_t placement = {};
  context.placement = &placement;
  context.module = module;
  context.descriptor_set = &descriptor_set;
  context.liveness = &liveness;
  context.unit_liveness = &unit_liveness;
  context.target_constraints = &target_constraints;
  context.assignment_map = &assignment_map;
  context.active_set = &active_set;
  context.storage_leases = &storage_leases;

  // Without packing preferences the lowest legal location is authoritative.
  uint32_t location_base = UINT32_MAX;
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &context, &intervals[0], Capacity(/*max_units=*/8), &location_base));
  EXPECT_EQ(location_base, 0u);

  loom_low_allocation_interval_order_t order = {};
  IREE_ASSERT_OK(loom_low_allocation_interval_order_build(
      &descriptor_set, &liveness, &unit_liveness, &placement, nullptr, &arena_,
      &order));
  IREE_ASSERT_OK(loom_low_allocation_scalar_packing_build(
      &descriptor_set, &liveness, &order,
      /*repair_reg_classes=*/{}, &arena_, &context.scalar_packing));
  location_base = UINT32_MAX;
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &context, &intervals[0], Capacity(/*max_units=*/8), &location_base));
  EXPECT_EQ(location_base, 4u);

  const iree_string_view_t resource_names[] = {IREE_SVL("register")};
  const loom_target_residency_cliff_t cliffs[] = {{0, 5, 4, 2}};
  const loom_target_residency_cliff_range_t cliff_ranges[] = {{0, 1}};
  const loom_target_residency_model_t residency_model = {
      .best_tier = 4,
      .direct_resources =
          {
              .names = resource_names,
              .cliffs = cliffs,
              .cliff_count = IREE_ARRAYSIZE(cliffs),
              .cliff_ranges = cliff_ranges,
              .resource_count = IREE_ARRAYSIZE(resource_names),
          },
  };
  context.residency = loom_target_residency_view(&residency_model, 4);
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &context, &intervals[0], Capacity(/*max_units=*/8), &location_base));
  EXPECT_EQ(location_base, 3u);
  // The repair needs a fifth register to leave four contiguous units below
  // it. Preserving the provisional four-register tier would fragment that
  // span and repeat the failed coloring. A complete alternative is compared
  // only after all intervals have been placed.
  auto packing_context = context;
  packing_context.residency = {};
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &packing_context, &intervals[0], Capacity(/*max_units=*/8),
      &location_base));
  EXPECT_EQ(location_base, 4u);
  auto residency_context = context;
  residency_context.scalar_packing = {};
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &residency_context, &intervals[0], Capacity(/*max_units=*/8),
      &location_base));
  EXPECT_EQ(location_base, 0u);
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &packing_context, &intervals[0], Capacity(/*max_units=*/4),
      &location_base));
  EXPECT_EQ(location_base, 3u);
  context.residency = {};

  // The opposite packing direction is local to scalars whose own live range
  // overlaps a wide value.
  location_base = UINT32_MAX;
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &context, &intervals[2], Capacity(/*max_units=*/8), &location_base));
  EXPECT_EQ(location_base, 0u);

  // Semantic pressure may count aliases separately. A smaller capacity caps
  // the packing preference; concrete storage conflicts decide whether it fits.
  location_base = UINT32_MAX;
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &context, &intervals[0], Capacity(/*max_units=*/4), &location_base));
  EXPECT_EQ(location_base, 3u);

  loom_low_allocation_resolved_reserved_range_t reserved_range = {
      .descriptor_reg_class_id = 0,
      .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      .location_base = 0,
      .location_count = 5,
  };
  target_constraints.reserved_ranges = &reserved_range;
  target_constraints.reserved_range_count = 1;
  location_base = UINT32_MAX;
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &context, &intervals[0], Capacity(/*max_units=*/8), &location_base));
  EXPECT_EQ(location_base, 5u);

  // A hole at the preferred frontier leaves the next lower scalar location
  // preferable to any free location above the frontier.
  reserved_range.location_base = 4;
  reserved_range.location_count = 1;
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &context, &intervals[0], Capacity(/*max_units=*/8), &location_base));
  EXPECT_EQ(location_base, 3u);

  // Exhausting both portions of the search cannot manufacture a candidate.
  reserved_range.location_base = 0;
  reserved_range.location_count = 8;
  EXPECT_FALSE(loom_low_allocation_search_find_free_location(
      &context, &intervals[0], Capacity(/*max_units=*/8), &location_base));

  // Repair fills the legal aggregate gap instead of repeating the ordinary
  // aligned-first choice. A reserved scalar makes the two orders distinct.
  reserved_range.location_count = 1;
  auto ordinary_context = context;
  ordinary_context.scalar_packing = {};
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &ordinary_context, &intervals[1], Capacity(/*max_units=*/8),
      &location_base));
  EXPECT_EQ(location_base, 4u);
  // The ordinary search must also use the unaligned gap when its preferred
  // aligned base would exceed capacity.
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &ordinary_context, &intervals[1], Capacity(/*max_units=*/5),
      &location_base));
  EXPECT_EQ(location_base, 1u);
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &context, &intervals[1], Capacity(/*max_units=*/8), &location_base));
  EXPECT_EQ(location_base, 1u);

  // The preferred descending range intersects an active tuple. Keep the
  // first-fit packing order when active conflicts and reserved gaps alternate.
  assignments[0] = Assignment(wide_value, /*start=*/0, /*end=*/7, value_class,
                              /*location_base=*/1, /*location_count=*/4,
                              /*unit_point_start=*/1);
  assignment_map.assignment_count = 1;
  loom_low_allocation_active_set_insert(&active_set, &descriptor_set,
                                        assignments, /*assignment_count=*/1,
                                        /*assignment_index=*/0);
  reserved_range.location_base = 6;
  reserved_range.location_count = 2;
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &context, &intervals[0], Capacity(/*max_units=*/8), &location_base));
  EXPECT_EQ(location_base, 0u);

  reserved_range.location_base = 0;
  reserved_range.location_count = 1;
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &context, &intervals[0], Capacity(/*max_units=*/8), &location_base));
  EXPECT_EQ(location_base, 5u);
  EXPECT_FALSE(loom_low_allocation_search_find_free_location(
      &context, &intervals[0], Capacity(/*max_units=*/5), &location_base));

  // A tuple's individual units can retire before the whole assignment. The
  // early rejection must honor unit liveness, not its enclosing active extent.
  unit_end_points[3] = 1;
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &context, &intervals[0], Capacity(/*max_units=*/5), &location_base));
  EXPECT_EQ(location_base, 3u);

  loom_module_value_ordinal_scratch_clear(module, scalar_value);
  loom_module_value_ordinal_scratch_clear(module, wide_value);
  loom_module_value_ordinal_scratch_clear(module, unrelated_scalar_value);
  loom_module_value_ordinal_scratch_release(module);
  loom_module_free(module);
}

TEST_F(LowAllocationSearchTest, KeepsReleaseFreeLocationWithoutResidencyModel) {
  loom_module_t* module = AllocateModule();
  EXPECT_EQ(FindFreeLocationWithStorageLease(module, &arena_,
                                             StorageLeaseSearchOptions{}),
            1u);
  loom_module_free(module);
}

TEST_F(LowAllocationSearchTest, SearchesAnonymousLifetimeWithoutSsaIdentity) {
  loom_module_t* module = AllocateModule();
  EXPECT_EQ(FindFreeLocationWithStorageLease(module, &arena_,
                                             StorageLeaseSearchOptions{},
                                             /*use_anonymous_lifetime=*/true),
            1u);
  loom_module_free(module);
}

TEST_F(LowAllocationSearchTest, KeepsReleaseFreeLocationWithinResidencyTier) {
  loom_module_t* module = AllocateModule();
  EXPECT_EQ(FindFreeLocationWithStorageLeaseAtResidencyCliff(module, &arena_,
                                                             /*cliff_units=*/3),
            1u);
  loom_module_free(module);
}

TEST_F(LowAllocationSearchTest, ReleasesStorageLeaseBeforeResidencyCliff) {
  loom_module_t* module = AllocateModule();
  EXPECT_EQ(FindFreeLocationWithStorageLeaseAtResidencyCliff(module, &arena_,
                                                             /*cliff_units=*/2),
            0u);
  loom_module_free(module);
}

TEST_F(LowAllocationSearchTest, KeepsLeaseWhenLaunchAlreadyLimitsResidency) {
  loom_module_t* module = AllocateModule();
  EXPECT_EQ(FindFreeLocationWithStorageLeaseAtResidencyCliff(
                module, &arena_, /*cliff_units=*/2, /*tier_limit=*/2),
            1u);
  EXPECT_EQ(FindFreeLocationWithStorageLeaseAtResidencyCliff(
                module, &arena_, /*cliff_units=*/2, /*tier_limit=*/3),
            0u);
  loom_module_free(module);
}

TEST_F(LowAllocationSearchTest, SkippedResultUsesOnlyFullyReservedLocations) {
  loom_module_t* module = AllocateModule();
  StorageLeaseSearchOptions options;
  options.predecessor_result = true;
  options.lease_flags = LOOM_LOW_STORAGE_LEASE_FLAG_RELEASE_FOR_PRESSURE;
  options.unit_count = 2;
  EXPECT_EQ(FindFreeLocationWithStorageLease(module, &arena_, options), 0u);

  const iree_string_view_t name = IREE_SVL("register");
  const loom_target_residency_cliff_range_t range = {};
  uint16_t granule = 4;
  const loom_target_residency_model_t model = {
      .best_tier = 4,
      .direct_resources =
          {
              .names = &name,
              .cliff_ranges = &range,
              .resource_count = 1,
              .reservation_granules = &granule,
          },
  };
  options.residency = loom_target_residency_view(&model, UINT32_MAX);
  // An aligned pair fits past the write to register zero.
  EXPECT_EQ(FindFreeLocationWithStorageLease(module, &arena_, options), 2u);
  // Only one register remains past the write. The tuple must reuse it.
  options.reserved_prefix = options.lease_base = 2;
  EXPECT_EQ(FindFreeLocationWithStorageLease(module, &arena_, options), 2u);
  // A larger reservation still cannot exceed the eight-register budget.
  granule = 16;
  options.reserved_prefix = options.lease_base = 6;
  EXPECT_EQ(FindFreeLocationWithStorageLease(module, &arena_, options), 6u);
  loom_module_free(module);
}

TEST_F(LowAllocationSearchTest, PressureReleaseComparesLegalMinimaNotPacking) {
  for (uint32_t width : {1u, 2u, 4u}) {
    for (uint32_t reserved_prefix = 0; reserved_prefix <= 8 - width;
         ++reserved_prefix) {
      for (uint32_t lease_base = 0; lease_base < 8; ++lease_base) {
        SCOPED_TRACE(::testing::Message()
                     << "width=" << width << " reserved=" << reserved_prefix
                     << " lease=" << lease_base);
        // Independently enumerate each policy's feasible locations, then its
        // packing choice. A lower preferred base alone cannot justify release
        // when both policies have the same true minimum.
        std::vector<uint32_t> forbidden;
        std::vector<uint32_t> releasable;
        for (uint32_t base = reserved_prefix; base <= 8 - width; ++base) {
          releasable.push_back(base);
          if (lease_base < base || lease_base >= base + width) {
            forbidden.push_back(base);
          }
        }
        const auto& selected =
            forbidden.empty() || releasable.front() < forbidden.front()
                ? releasable
                : forbidden;
        for (uint16_t prefix_units : {0, 1, 3, 6}) {
          SCOPED_TRACE(prefix_units);
          // Prefer bases above the low registers, then aligned tuples.
          // When only low bases fit they must still compete for placement.
          auto rank = [&](uint32_t base) {
            return std::make_pair(base < prefix_units, base % width != 0);
          };
          uint32_t expected = selected.front();
          for (uint32_t base : selected) {
            if (rank(base) < rank(expected)) {
              expected = base;
            }
          }
          StorageLeaseSearchOptions options;
          options.unit_count = width;
          options.lease_base = lease_base;
          options.reserved_prefix = reserved_prefix;
          options.prefix_units = prefix_units;
          options.lease_flags =
              LOOM_LOW_STORAGE_LEASE_FLAG_RELEASE_FOR_PRESSURE;
          loom_module_t* module = AllocateModule();
          EXPECT_EQ(FindFreeLocationWithStorageLease(module, &arena_, options),
                    expected);
          loom_module_free(module);
        }
      }
    }
  }
}

TEST_F(LowAllocationSearchTest, SelectsDifferentMaskedResultLocation) {
  loom_module_t* module = AllocateModule();
  const loom_value_id_t candidate_value = DefineValue(module, 5, 1);
  const loom_value_id_t counterpart_value = DefineValue(module, 5, 1);
  loom_low_placement_relation_t relation = LocationRelation(
      /*result_ordinal=*/0, /*source_ordinal=*/1,
      LOOM_LOW_PLACEMENT_RELATION_DIFFERENT_MASKED_LOCATION,
      /*location_mask=*/1);

  EXPECT_EQ(FindFreeLocationWithPlacement(module, &arena_, candidate_value,
                                          counterpart_value,
                                          /*max_units=*/4, &relation),
            1u);

  loom_module_free(module);
}

TEST_F(LowAllocationSearchTest, SelectsDifferentMaskedSourceLocation) {
  loom_module_t* module = AllocateModule();
  const loom_value_id_t candidate_value = DefineValue(module, 5, 1);
  const loom_value_id_t counterpart_value = DefineValue(module, 5, 1);
  loom_low_placement_relation_t relation = LocationRelation(
      /*result_ordinal=*/1, /*source_ordinal=*/0,
      LOOM_LOW_PLACEMENT_RELATION_DIFFERENT_MASKED_LOCATION,
      /*location_mask=*/1);

  EXPECT_EQ(FindFreeLocationWithPlacement(module, &arena_, candidate_value,
                                          counterpart_value,
                                          /*max_units=*/4, &relation),
            1u);

  loom_module_free(module);
}

TEST_F(LowAllocationSearchTest, SelectsDisjointStorage) {
  loom_module_t* module = AllocateModule();
  const loom_value_id_t candidate_value = DefineValue(module, 5, 1);
  const loom_value_id_t counterpart_value = DefineValue(module, 5, 1);
  loom_low_placement_relation_t relation = LocationRelation(
      /*result_ordinal=*/0, /*source_ordinal=*/1,
      LOOM_LOW_PLACEMENT_RELATION_DISJOINT_STORAGE,
      /*location_mask=*/0, /*priority=*/1);

  EXPECT_EQ(FindFreeLocationWithPlacement(module, &arena_, candidate_value,
                                          counterpart_value,
                                          /*max_units=*/4, &relation),
            1u);

  loom_module_free(module);
}

TEST_F(LowAllocationSearchTest, FallsBackWhenPreferenceCannotBeSatisfied) {
  loom_module_t* module = AllocateModule();
  const loom_value_id_t candidate_value = DefineValue(module, 5, 1);
  const loom_value_id_t counterpart_value = DefineValue(module, 5, 1);
  loom_low_placement_relation_t relation = LocationRelation(
      /*result_ordinal=*/0, /*source_ordinal=*/1,
      LOOM_LOW_PLACEMENT_RELATION_DIFFERENT_MASKED_LOCATION,
      /*location_mask=*/1);

  EXPECT_EQ(FindFreeLocationWithPlacement(module, &arena_, candidate_value,
                                          counterpart_value,
                                          /*max_units=*/1, &relation),
            0u);

  loom_module_free(module);
}

TEST_F(LowAllocationSearchTest, FindsFreeLocationAfterActiveAndReservedRanges) {
  loom_module_t* module = AllocateModule();
  const uint64_t descriptor_set_id = 7;
  const loom_value_id_t candidate_value =
      DefineValue(module, descriptor_set_id, /*unit_count=*/2);
  const loom_value_id_t active_value =
      DefineValue(module, descriptor_set_id, /*unit_count=*/2);
  loom_module_value_ordinal_scratch_acquire(module);
  loom_module_value_ordinal_scratch_set(module, candidate_value,
                                        /*ordinal=*/0);
  loom_module_value_ordinal_scratch_set(module, active_value,
                                        /*ordinal=*/1);

  const loom_liveness_value_class_t value_class =
      RegisterValueClass(descriptor_set_id);
  const loom_liveness_interval_t intervals[] = {
      Interval(candidate_value, /*start=*/2, /*end=*/6, value_class,
               /*unit_count=*/2),
      Interval(active_value, /*start=*/0, /*end=*/10, value_class,
               /*unit_count=*/2),
  };
  const uint32_t interval_indices[] = {0, 1};
  const loom_value_id_t value_ids[] = {candidate_value, active_value};
  const loom_liveness_block_info_t blocks[] = {Block(/*start_point=*/0,
                                                     /*end_point=*/12)};
  loom_liveness_analysis_t liveness = {
      .blocks = blocks,
      .block_count = IREE_ARRAYSIZE(blocks),
      .intervals = intervals,
      .interval_count = IREE_ARRAYSIZE(intervals),
      .value_ids = value_ids,
      .value_count = IREE_ARRAYSIZE(value_ids),
      .value_interval_indices = interval_indices,
  };

  loom_low_allocation_unit_liveness_value_t unit_values[] = {{0, 2}, {2, 0}};
  uint32_t unit_end_points[] = {6, 6, 10, 10};
  uint64_t edge_handoff_words[] = {0};
  loom_low_allocation_unit_liveness_t unit_liveness = {
      .values = unit_values,
      .end_points = unit_end_points,
      .point_count = IREE_ARRAYSIZE(unit_end_points),
      .values_with_incomplete_storage_segments = {liveness.value_count,
                                                  edge_handoff_words},
  };

  const loom_low_reg_class_t reg_class =
      RegClass(/*allocatable_count=*/8, LOOM_LOW_REG_CLASS_FLAG_PHYSICAL);
  const loom_low_descriptor_set_t descriptor_set =
      DescriptorSet(&reg_class, descriptor_set_id);
  const loom_low_resolved_target_t target = ResolvedTarget(&descriptor_set);
  uint32_t max_assigned_location_end_by_reg_class[] = {0};
  loom_low_allocation_resolved_reserved_range_t reserved_ranges[] = {
      {
          .descriptor_reg_class_id = 0,
          .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
          .location_base = 2,
          .location_count = 2,
      },
  };
  loom_low_allocation_target_constraints_t target_constraints = {
      .target = &target,
      .reserved_ranges = reserved_ranges,
      .reserved_range_count = IREE_ARRAYSIZE(reserved_ranges),
      .max_assigned_location_end_by_reg_class =
          max_assigned_location_end_by_reg_class,
  };

  loom_low_allocation_assignment_t assignments[] = {
      Assignment(active_value, /*start=*/0, /*end=*/10, value_class,
                 /*location_base=*/0, /*location_count=*/2,
                 /*unit_point_start=*/2),
  };
  uint32_t assignment_indices_by_value_ordinal[] = {UINT32_MAX, 0};
  loom_low_allocation_assignment_map_t assignment_map = {
      .module = module,
      .liveness = &liveness,
      .assignments = assignments,
      .assignment_count = IREE_ARRAYSIZE(assignments),
      .assignment_indices_by_value_ordinal =
          assignment_indices_by_value_ordinal,
  };

  loom_low_allocation_active_set_t active_set = {};
  IREE_ASSERT_OK(loom_low_allocation_active_set_initialize(
      &descriptor_set, &unit_liveness, /*assignment_capacity=*/1,
      /*program_point_count=*/13, /*unit_capacity=*/8, &arena_, &active_set));
  loom_low_allocation_active_set_insert(
      &active_set, &descriptor_set, assignments, IREE_ARRAYSIZE(assignments),
      /*assignment_index=*/0);

  loom_low_allocation_storage_lease_state_t storage_leases = {};
  loom_low_allocation_search_context_t context = {};
  loom_low_placement_table_t placement = {};
  context.placement = &placement;
  context.module = module;
  context.descriptor_set = &descriptor_set;
  context.liveness = &liveness;
  context.unit_liveness = &unit_liveness;
  context.target_constraints = &target_constraints;
  context.assignment_map = &assignment_map;
  context.active_set = &active_set;
  context.storage_leases = &storage_leases;

  uint32_t location_base = UINT32_MAX;
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &context, &intervals[0], Capacity(/*max_units=*/8), &location_base));
  EXPECT_EQ(location_base, 4u);

  // Only the two-unit gap at an odd base remains below this capacity. Packing
  // preference cannot turn a legal location into register exhaustion.
  reserved_ranges[0].location_count = 3;
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &context, &intervals[0], Capacity(/*max_units=*/7), &location_base));
  EXPECT_EQ(location_base, 5u);
  const loom_low_placement_operand_constraints_t operands[] = {{0, 1, false},
                                                               {0, 0, false}};
  placement.operand_constraints_by_interval = operands;
  EXPECT_FALSE(loom_low_allocation_search_find_free_location(
      &context, &intervals[0], Capacity(/*max_units=*/7), &location_base));
  EXPECT_TRUE(loom_low_allocation_search_find_free_location(
      &context, &intervals[0], Capacity(/*max_units=*/8), &location_base));
  EXPECT_EQ(location_base, 6u);

  loom_module_value_ordinal_scratch_clear(module, candidate_value);
  loom_module_value_ordinal_scratch_clear(module, active_value);
  loom_module_value_ordinal_scratch_release(module);
  loom_module_free(module);
}

TEST_F(LowAllocationSearchTest,
       SelectsActiveSpillVictimSetAfterPressureLeaseRelease) {
  loom_module_t* module = AllocateModule();
  const uint64_t descriptor_set_id = 11;
  const loom_value_id_t candidate_value =
      DefineValue(module, descriptor_set_id, /*unit_count=*/2);
  const loom_value_id_t active_value =
      DefineValue(module, descriptor_set_id, /*unit_count=*/2);
  const loom_value_id_t leased_value =
      DefineValue(module, descriptor_set_id, /*unit_count=*/1);
  loom_module_value_ordinal_scratch_acquire(module);
  loom_module_value_ordinal_scratch_set(module, candidate_value,
                                        /*ordinal=*/0);
  loom_module_value_ordinal_scratch_set(module, active_value,
                                        /*ordinal=*/1);

  const loom_liveness_value_class_t value_class =
      RegisterValueClass(descriptor_set_id);
  const loom_liveness_interval_t intervals[] = {
      Interval(candidate_value, /*start=*/2, /*end=*/6, value_class,
               /*unit_count=*/2),
      Interval(active_value, /*start=*/0, /*end=*/12, value_class,
               /*unit_count=*/2),
  };
  const uint32_t interval_indices[] = {0, 1};
  loom_value_id_t value_ids[] = {candidate_value, active_value};
  const loom_liveness_block_info_t blocks[] = {Block(/*start_point=*/0,
                                                     /*end_point=*/16)};
  loom_liveness_analysis_t liveness = {
      .blocks = blocks,
      .block_count = IREE_ARRAYSIZE(blocks),
      .intervals = intervals,
      .interval_count = IREE_ARRAYSIZE(intervals),
      .value_ids = value_ids,
      .value_count = IREE_ARRAYSIZE(value_ids),
      .value_interval_indices = interval_indices,
  };
  loom_local_value_domain_t value_domain = {
      .module = module,
      .value_ids = value_ids,
      .value_count = IREE_ARRAYSIZE(value_ids),
      .flags = LOOM_LOCAL_VALUE_DOMAIN_FLAG_ACQUIRED,
  };

  loom_low_allocation_unit_liveness_value_t unit_values[] = {{0, 2}, {2, 0}};
  uint32_t unit_end_points[] = {6, 6, 12, 12};
  uint64_t edge_handoff_words[] = {0};
  loom_low_allocation_unit_liveness_t unit_liveness = {
      .values = unit_values,
      .end_points = unit_end_points,
      .point_count = IREE_ARRAYSIZE(unit_end_points),
      .values_with_incomplete_storage_segments = {liveness.value_count,
                                                  edge_handoff_words},
  };

  const loom_low_reg_class_t reg_class =
      RegClass(/*allocatable_count=*/2, LOOM_LOW_REG_CLASS_FLAG_PHYSICAL);
  const loom_low_descriptor_set_t descriptor_set =
      DescriptorSet(&reg_class, descriptor_set_id);
  const loom_low_resolved_target_t target = ResolvedTarget(&descriptor_set);
  uint32_t max_assigned_location_end_by_reg_class[] = {2};
  loom_low_allocation_target_constraints_t target_constraints = {
      .target = &target,
      .max_assigned_location_end_by_reg_class =
          max_assigned_location_end_by_reg_class,
  };

  loom_low_allocation_assignment_t assignments[] = {
      Assignment(active_value, /*start=*/0, /*end=*/12, value_class,
                 /*location_base=*/0, /*location_count=*/2,
                 /*unit_point_start=*/2),
  };
  uint32_t assignment_indices_by_value_ordinal[] = {UINT32_MAX, 0};
  loom_low_allocation_assignment_map_t assignment_map = {
      .module = module,
      .liveness = &liveness,
      .assignments = assignments,
      .assignment_count = IREE_ARRAYSIZE(assignments),
      .assignment_indices_by_value_ordinal =
          assignment_indices_by_value_ordinal,
  };

  loom_low_allocation_active_set_t active_set = {};
  IREE_ASSERT_OK(loom_low_allocation_active_set_initialize(
      &descriptor_set, &unit_liveness, /*assignment_capacity=*/1,
      /*program_point_count=*/17, /*unit_capacity=*/8, &arena_, &active_set));
  loom_low_allocation_active_set_insert(
      &active_set, &descriptor_set, assignments, IREE_ARRAYSIZE(assignments),
      /*assignment_index=*/0);

  loom_low_schedule_block_t schedule_blocks[] = {{}};
  schedule_blocks[0].scheduled_node_start = 0;
  schedule_blocks[0].scheduled_node_count = 3;
  loom_low_schedule_node_t schedule_nodes[3] = {};
  uint32_t scheduled_node_indices[] = {0, 1, 2};
  const uint32_t value_producer_nodes[] = {
      LOOM_LOW_SCHEDULE_NODE_NONE,
      LOOM_LOW_SCHEDULE_NODE_NONE,
  };
  loom_low_schedule_table_t schedule = {
      .value_ids = value_ids,
      .value_count = IREE_ARRAYSIZE(value_ids),
      .value_producer_nodes = value_producer_nodes,
      .blocks = schedule_blocks,
      .block_count = IREE_ARRAYSIZE(schedule_blocks),
      .nodes = schedule_nodes,
      .node_count = IREE_ARRAYSIZE(schedule_nodes),
      .scheduled_node_indices = scheduled_node_indices,
      .scheduled_node_count = IREE_ARRAYSIZE(scheduled_node_indices),
  };
  loom_low_storage_lease_record_t lease_records[] = {{}};
  lease_records[0].packet_index = 0;
  lease_records[0].release_scope =
      LOOM_LOW_STORAGE_LEASE_RELEASE_SCOPE_PROGRESS_CLASS;
  lease_records[0].flags = LOOM_LOW_STORAGE_LEASE_FLAG_RELEASE_FOR_PRESSURE;
  loom_low_storage_lease_table_t lease_table = {
      .schedule = &schedule,
      .records = lease_records,
      .record_count = IREE_ARRAYSIZE(lease_records),
  };
  loom_low_allocation_storage_lease_t lease_instances[] = {{}};
  lease_instances[0].lease_record_index = 0;
  lease_instances[0].value_id = leased_value;
  lease_instances[0].start_point = 0;
  lease_instances[0].end_point = 12;
  lease_instances[0].release_action_index =
      LOOM_LOW_STORAGE_RELEASE_ACTION_INDEX_NONE;
  lease_instances[0].descriptor_reg_class_id = 0;
  lease_instances[0].location_kind =
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER;
  lease_instances[0].location_base = 0;
  lease_instances[0].location_count = 1;
  uint8_t lease_instance_written[] = {1};
  loom_low_allocation_storage_lease_state_t storage_leases = {
      .lease_table = &lease_table,
      .value_domain = &value_domain,
      .unit_liveness = &unit_liveness,
      .instances = lease_instances,
      .instance_written = lease_instance_written,
  };
  loom_low_allocation_spill_plan_traffic_t spill_traffic[] = {
      {
          .store_count = 1,
          .store_bytes = 8,
          .reload_count = 16,
          .reload_bytes = 128,
      },
      {
          .store_count = 1,
          .reload_count = 1,
      },
  };
  loom_low_allocation_search_context_t context = {};
  loom_low_placement_table_t placement = {};
  context.placement = &placement;
  context.module = module;
  context.descriptor_set = &descriptor_set;
  context.liveness = &liveness;
  context.unit_liveness = &unit_liveness;
  context.target_constraints = &target_constraints;
  context.assignment_map = &assignment_map;
  context.active_set = &active_set;
  context.storage_leases = &storage_leases;
  const uint8_t rematerialization_flags[IREE_ARRAYSIZE(spill_traffic)] = {};
  context.rematerialization_flags = rematerialization_flags;
  loom_low_allocation_spill_plan_traffic_t* page = spill_traffic;
  loom_low_allocation_spill_traffic_table_t spill_table = {.pages = &page};
  context.spill_traffic = &spill_table;

  const loom_low_allocation_class_capacity_t capacity = Capacity(
      /*max_units=*/2);
  loom_low_allocation_spill_search_workspace_t workspace = {};
  loom_low_allocation_spill_search_victim_set_t victim_set = {};
  IREE_ASSERT_OK(loom_low_allocation_spill_search_find_victims(
      &context, &intervals[0], &capacity,
      /*interval_requires_register=*/false, &workspace, &arena_, &victim_set));
  ASSERT_TRUE(victim_set.found);
  EXPECT_EQ(victim_set.location_base, 0u);
  ASSERT_EQ(victim_set.assignment_count, 1u);
  EXPECT_EQ(victim_set.assignment_indices[0], 0u);

  bool can_spill = false;
  loom_low_allocation_class_capacity_t spill_capacity = {};
  IREE_ASSERT_OK(loom_low_allocation_spill_search_assignment_capacity(
      &context, &assignments[0], &can_spill, &spill_capacity));
  EXPECT_TRUE(can_spill);
  EXPECT_EQ(spill_capacity.max_units, 2u);

  loom_module_value_ordinal_scratch_clear(module, candidate_value);
  loom_module_value_ordinal_scratch_clear(module, active_value);
  loom_module_value_ordinal_scratch_release(module);
  loom_module_free(module);
}

TEST_F(LowAllocationSearchTest, SelectsLowerTrafficActiveSpillVictimSetTie) {
  loom_module_t* module = AllocateModule();
  const uint64_t descriptor_set_id = 17;
  const loom_value_id_t candidate_value =
      DefineValue(module, descriptor_set_id, /*unit_count=*/2);
  const loom_value_id_t expensive_value =
      DefineValue(module, descriptor_set_id, /*unit_count=*/2);
  const loom_value_id_t cheap_value =
      DefineValue(module, descriptor_set_id, /*unit_count=*/2);
  loom_module_value_ordinal_scratch_acquire(module);
  loom_module_value_ordinal_scratch_set(module, candidate_value,
                                        /*ordinal=*/0);
  loom_module_value_ordinal_scratch_set(module, expensive_value,
                                        /*ordinal=*/1);
  loom_module_value_ordinal_scratch_set(module, cheap_value, /*ordinal=*/2);

  const loom_liveness_value_class_t value_class =
      RegisterValueClass(descriptor_set_id);
  const loom_liveness_interval_t intervals[] = {
      Interval(candidate_value, /*start=*/4, /*end=*/8, value_class,
               /*unit_count=*/2),
      Interval(expensive_value, /*start=*/0, /*end=*/20, value_class,
               /*unit_count=*/2),
      Interval(cheap_value, /*start=*/0, /*end=*/12, value_class,
               /*unit_count=*/2),
  };
  const uint32_t interval_indices[] = {0, 1, 2};
  const loom_value_id_t value_ids[] = {candidate_value, expensive_value,
                                       cheap_value};
  const loom_liveness_block_info_t blocks[] = {Block(/*start_point=*/0,
                                                     /*end_point=*/24)};
  loom_liveness_analysis_t liveness = {
      .blocks = blocks,
      .block_count = IREE_ARRAYSIZE(blocks),
      .intervals = intervals,
      .interval_count = IREE_ARRAYSIZE(intervals),
      .value_ids = value_ids,
      .value_count = IREE_ARRAYSIZE(value_ids),
      .value_interval_indices = interval_indices,
  };

  loom_low_allocation_unit_liveness_value_t unit_values[] = {
      {0, 4}, {2, 0}, {4, 0}};
  uint32_t unit_end_points[] = {8, 8, 20, 20, 12, 12};
  uint64_t edge_handoff_words[] = {0};
  loom_low_allocation_unit_liveness_t unit_liveness = {
      .values = unit_values,
      .end_points = unit_end_points,
      .point_count = IREE_ARRAYSIZE(unit_end_points),
      .values_with_incomplete_storage_segments = {liveness.value_count,
                                                  edge_handoff_words},
  };

  const loom_low_reg_class_t reg_class =
      RegClass(/*allocatable_count=*/4, LOOM_LOW_REG_CLASS_FLAG_PHYSICAL);
  const loom_low_descriptor_set_t descriptor_set =
      DescriptorSet(&reg_class, descriptor_set_id);
  const loom_low_resolved_target_t target = ResolvedTarget(&descriptor_set);
  uint32_t max_assigned_location_end_by_reg_class[] = {4};
  loom_low_allocation_target_constraints_t target_constraints = {
      .target = &target,
      .max_assigned_location_end_by_reg_class =
          max_assigned_location_end_by_reg_class,
  };

  loom_low_allocation_assignment_t assignments[] = {
      Assignment(expensive_value, /*start=*/0, /*end=*/20, value_class,
                 /*location_base=*/0, /*location_count=*/2,
                 /*unit_point_start=*/2),
      Assignment(cheap_value, /*start=*/0, /*end=*/12, value_class,
                 /*location_base=*/2, /*location_count=*/2,
                 /*unit_point_start=*/4),
  };
  uint32_t assignment_indices_by_value_ordinal[] = {UINT32_MAX, 0, 1};
  loom_low_allocation_assignment_map_t assignment_map = {
      .module = module,
      .liveness = &liveness,
      .assignments = assignments,
      .assignment_count = IREE_ARRAYSIZE(assignments),
      .assignment_indices_by_value_ordinal =
          assignment_indices_by_value_ordinal,
  };

  loom_low_allocation_active_set_t active_set = {};
  IREE_ASSERT_OK(loom_low_allocation_active_set_initialize(
      &descriptor_set, &unit_liveness, /*assignment_capacity=*/2,
      /*program_point_count=*/25, /*unit_capacity=*/4, &arena_, &active_set));
  loom_low_allocation_active_set_insert(
      &active_set, &descriptor_set, assignments, IREE_ARRAYSIZE(assignments),
      /*assignment_index=*/0);
  loom_low_allocation_active_set_insert(
      &active_set, &descriptor_set, assignments, IREE_ARRAYSIZE(assignments),
      /*assignment_index=*/1);

  loom_low_allocation_storage_lease_state_t storage_leases = {};
  loom_low_allocation_spill_plan_traffic_t spill_traffic[] = {
      {
          .store_count = 1,
          .store_bytes = 8,
          .reload_count = 16,
          .reload_bytes = 128,
      },
      {
          .store_count = 1,
          .store_bytes = 8,
          .reload_count = 8,
          .reload_bytes = 64,
      },
      {
          .store_count = 1,
          .store_bytes = 8,
          .reload_count = 1,
          .reload_bytes = 8,
      },
  };
  loom_low_allocation_search_context_t context = {};
  loom_low_placement_table_t placement = {};
  context.placement = &placement;
  context.module = module;
  context.descriptor_set = &descriptor_set;
  context.liveness = &liveness;
  context.unit_liveness = &unit_liveness;
  context.target_constraints = &target_constraints;
  context.assignment_map = &assignment_map;
  context.active_set = &active_set;
  context.storage_leases = &storage_leases;
  uint8_t rematerialization_flags[IREE_ARRAYSIZE(spill_traffic)] = {};
  context.rematerialization_flags = rematerialization_flags;
  loom_low_allocation_spill_plan_traffic_t* page = spill_traffic;
  loom_low_allocation_spill_traffic_table_t spill_table = {.pages = &page};
  context.spill_traffic = &spill_table;

  const loom_low_allocation_class_capacity_t capacity = Capacity(
      /*max_units=*/4);
  loom_low_allocation_spill_search_workspace_t workspace = {};
  loom_low_allocation_spill_search_victim_set_t victim_set = {};
  IREE_ASSERT_OK(loom_low_allocation_spill_search_find_victims(
      &context, &intervals[0], &capacity,
      /*interval_requires_register=*/false, &workspace, &arena_, &victim_set));
  ASSERT_TRUE(victim_set.found);
  EXPECT_EQ(victim_set.location_base, 2u);
  ASSERT_EQ(victim_set.assignment_count, 1u);
  EXPECT_EQ(victim_set.assignment_indices[0], 1u);
  EXPECT_EQ(victim_set.minimum_pressure_traffic_bytes, 16u);

  // A few private setups are cheaper than the other victim's spill. Only
  // stable whole-value uses can trade the transfers for repeated writes.
  spill_traffic[1].is_local_leaf = true;
  for (bool has_stable_capture : {false, true}) {
    rematerialization_flags[1] =
        LOOM_LOW_REMATERIALIZATION_VALUE_CLASSIFIED |
        LOOM_LOW_REMATERIALIZATION_VALUE_ELIGIBLE |
        LOOM_LOW_REMATERIALIZATION_VALUE_CLOSED |
        (has_stable_capture ? LOOM_LOW_REMATERIALIZATION_VALUE_STABLE_CAPTURE
                            : 0);
    for (bool has_narrow_uses : {false, true}) {
      spill_traffic[1].has_narrow_uses = has_narrow_uses;
      IREE_ASSERT_OK(loom_low_allocation_spill_search_find_victims(
          &context, &intervals[0], &capacity,
          /*interval_requires_register=*/false, &workspace, &arena_,
          &victim_set));
      ASSERT_TRUE(victim_set.found);
      ASSERT_EQ(victim_set.assignment_count, 1u);
      EXPECT_EQ(victim_set.assignment_indices[0],
                has_stable_capture && !has_narrow_uses ? 0u : 1u);
      EXPECT_EQ(victim_set.minimum_pressure_traffic_bytes,
                has_stable_capture && !has_narrow_uses ? 0u : 16u);
      EXPECT_EQ(spill_traffic[1].store_bytes, 8u);
      EXPECT_EQ(spill_traffic[1].reload_bytes, 64u);
    }
  }
  spill_traffic[1].has_narrow_uses = false;
  const uint8_t reconstructible = rematerialization_flags[1];
  rematerialization_flags[1] = 0;

  // Traffic wins independently of candidate order. Equal traffic retains the
  // longer remaining lifetime even when that candidate is visited second.
  for (bool reverse_locations : {false, true, false}) {
    for (uint32_t i = 0; i < IREE_ARRAYSIZE(assignments); ++i) {
      loom_low_allocation_active_set_remove(&active_set, assignments,
                                            IREE_ARRAYSIZE(assignments), i);
    }
    for (uint32_t i = 0; i < IREE_ARRAYSIZE(assignments); ++i) {
      assignments[i].location_base = (reverse_locations ? 1u - i : i) * 2u;
      loom_low_allocation_active_set_insert(&active_set, &descriptor_set,
                                            assignments,
                                            IREE_ARRAYSIZE(assignments), i);
    }
    for (uint32_t reload_bytes : {8u, 64u, 128u}) {
      spill_traffic[2].reload_count = reload_bytes / 8u;
      spill_traffic[2].reload_bytes = reload_bytes;
      IREE_ASSERT_OK(loom_low_allocation_spill_search_find_victims(
          &context, &intervals[0], &capacity,
          /*interval_requires_register=*/true, &workspace, &arena_,
          &victim_set));
      ASSERT_TRUE(victim_set.found);
      ASSERT_EQ(victim_set.assignment_count, 1u);
      const uint32_t expected_assignment = reload_bytes < 64u ? 1u : 0u;
      EXPECT_EQ(victim_set.assignment_indices[0], expected_assignment);
      EXPECT_EQ(victim_set.location_base,
                assignments[expected_assignment].location_base);
    }

    // A single-use reconstruction only moves the definition. With enough
    // repeated uses it loses to a real spill, even when visited second and
    // pruned early. That alternative still incurs no memory traffic.
    spill_traffic[2].is_local_leaf = true;
    rematerialization_flags[2] = reconstructible;
    for (uint32_t uses : {1u, 512u}) {
      spill_traffic[2].reload_count = uses;
      spill_traffic[2].reload_bytes = uses * 8;
      IREE_ASSERT_OK(loom_low_allocation_spill_search_find_victims(
          &context, &intervals[0], &capacity,
          /*interval_requires_register=*/false, &workspace, &arena_,
          &victim_set));
      ASSERT_TRUE(victim_set.found);
      ASSERT_EQ(victim_set.assignment_count, 1u);
      EXPECT_EQ(victim_set.assignment_indices[0], uses == 1 ? 1u : 0u);
      EXPECT_EQ(victim_set.minimum_pressure_traffic_bytes,
                uses == 1 ? UINT64_MAX : 0u);
    }
    rematerialization_flags[2] = 0;

    // The later, more expensive victim can still win by removing more sustained
    // pressure. Hard register requirements retain absolute-traffic ranking.
    spill_traffic[2].reload_count = 5;
    spill_traffic[2].reload_bytes = 40;
    IREE_ASSERT_OK(loom_low_allocation_spill_search_find_victims(
        &context, &intervals[0], &capacity,
        /*interval_requires_register=*/false, &workspace, &arena_,
        &victim_set));
    EXPECT_EQ(victim_set.minimum_pressure_traffic_bytes, 48u);
    context.use_pressure_efficiency = true;
    for (bool requires_register : {false, true}) {
      IREE_ASSERT_OK(loom_low_allocation_spill_search_find_victims(
          &context, &intervals[0], &capacity, requires_register, &workspace,
          &arena_, &victim_set));
      ASSERT_TRUE(victim_set.found);
      ASSERT_EQ(victim_set.assignment_count, 1u);
      const uint32_t expected_assignment = requires_register ? 1u : 0u;
      EXPECT_EQ(victim_set.assignment_indices[0], expected_assignment);
      EXPECT_EQ(victim_set.location_base,
                assignments[expected_assignment].location_base);
    }
    context.use_pressure_efficiency = false;
  }

  // A heavily reused active value can cost more traffic for the pressure it
  // removes than the incoming interval. Required incoming storage must still
  // evict a physical victim.
  spill_traffic[1].reload_count = 31;
  spill_traffic[1].reload_bytes = 248;
  spill_traffic[2].reload_count = 11;
  spill_traffic[2].reload_bytes = 88;
  spill_traffic[0].reload_count = 1;
  spill_traffic[0].reload_bytes = 8;
  for (bool requires_register : {false, true}) {
    IREE_ASSERT_OK(loom_low_allocation_spill_search_find_victims(
        &context, &intervals[0], &capacity, requires_register, &workspace,
        &arena_, &victim_set));
    EXPECT_EQ(victim_set.found, requires_register);
    // Spilling the incoming value costs 16 bytes. The extra charge for
    // assigning its definition ranks victims but is not actual traffic.
    EXPECT_EQ(victim_set.minimum_pressure_traffic_bytes,
              requires_register ? UINT64_MAX : 16u);
    if (requires_register) {
      ASSERT_EQ(victim_set.assignment_count, 1u);
      EXPECT_EQ(victim_set.assignment_indices[0], 1u);
    }
  }
  // The active value's longer lifetime can justify more total traffic:
  // spilling the incoming definition must not cause repeated short repairs.
  spill_traffic[0].reload_count = 7;
  spill_traffic[0].reload_bytes = 56;
  IREE_ASSERT_OK(loom_low_allocation_spill_search_find_victims(
      &context, &intervals[0], &capacity, /*interval_requires_register=*/false,
      &workspace, &arena_, &victim_set));
  ASSERT_TRUE(victim_set.found);
  EXPECT_EQ(victim_set.assignment_indices[0], 1u);

  // A reconstructible incoming value provides a zero lower bound even
  // when every active victim would require memory.
  rematerialization_flags[0] = LOOM_LOW_REMATERIALIZATION_VALUE_CLASSIFIED |
                               LOOM_LOW_REMATERIALIZATION_VALUE_ELIGIBLE |
                               LOOM_LOW_REMATERIALIZATION_VALUE_CLOSED |
                               LOOM_LOW_REMATERIALIZATION_VALUE_STABLE_CAPTURE;
  IREE_ASSERT_OK(loom_low_allocation_spill_search_find_victims(
      &context, &intervals[0], &capacity, /*interval_requires_register=*/false,
      &workspace, &arena_, &victim_set));
  EXPECT_EQ(victim_set.minimum_pressure_traffic_bytes, 0u);

  loom_module_value_ordinal_scratch_clear(module, candidate_value);
  loom_module_value_ordinal_scratch_clear(module, expensive_value);
  loom_module_value_ordinal_scratch_clear(module, cheap_value);
  loom_module_value_ordinal_scratch_release(module);
  loom_module_free(module);
}

TEST_F(LowAllocationSearchTest, SelectsLowerTrafficOverFewerVictims) {
  loom_module_t* module = AllocateModule();
  const uint64_t descriptor_set_id = 19;
  const loom_value_id_t candidate_value =
      DefineValue(module, descriptor_set_id, /*unit_count=*/2);
  const loom_value_id_t expensive_value =
      DefineValue(module, descriptor_set_id, /*unit_count=*/2);
  const loom_value_id_t cheap_value0 =
      DefineValue(module, descriptor_set_id, /*unit_count=*/1);
  const loom_value_id_t cheap_value1 =
      DefineValue(module, descriptor_set_id, /*unit_count=*/1);
  loom_module_value_ordinal_scratch_acquire(module);
  loom_module_value_ordinal_scratch_set(module, candidate_value,
                                        /*ordinal=*/0);
  loom_module_value_ordinal_scratch_set(module, expensive_value,
                                        /*ordinal=*/1);
  loom_module_value_ordinal_scratch_set(module, cheap_value0, /*ordinal=*/2);
  loom_module_value_ordinal_scratch_set(module, cheap_value1, /*ordinal=*/3);

  const loom_liveness_value_class_t value_class =
      RegisterValueClass(descriptor_set_id);
  const loom_liveness_interval_t intervals[] = {
      Interval(candidate_value, /*start=*/4, /*end=*/8, value_class,
               /*unit_count=*/2),
      Interval(expensive_value, /*start=*/0, /*end=*/28, value_class,
               /*unit_count=*/2),
      Interval(cheap_value0, /*start=*/0, /*end=*/12, value_class,
               /*unit_count=*/1),
      Interval(cheap_value1, /*start=*/0, /*end=*/12, value_class,
               /*unit_count=*/1),
  };
  const uint32_t interval_indices[] = {0, 1, 2, 3};
  const loom_value_id_t value_ids[] = {candidate_value, expensive_value,
                                       cheap_value0, cheap_value1};
  const loom_liveness_block_info_t blocks[] = {Block(/*start_point=*/0,
                                                     /*end_point=*/32)};
  loom_liveness_analysis_t liveness = {
      .blocks = blocks,
      .block_count = IREE_ARRAYSIZE(blocks),
      .intervals = intervals,
      .interval_count = IREE_ARRAYSIZE(intervals),
      .value_ids = value_ids,
      .value_count = IREE_ARRAYSIZE(value_ids),
      .value_interval_indices = interval_indices,
  };

  loom_low_allocation_unit_liveness_value_t unit_values[] = {
      {0, 4}, {2, 0}, {4, 0}, {5, 0}};
  uint32_t unit_end_points[] = {8, 8, 28, 28, 12, 12};
  uint64_t edge_handoff_words[] = {0};
  loom_low_allocation_unit_liveness_t unit_liveness = {
      .values = unit_values,
      .end_points = unit_end_points,
      .point_count = IREE_ARRAYSIZE(unit_end_points),
      .values_with_incomplete_storage_segments = {liveness.value_count,
                                                  edge_handoff_words},
  };

  const loom_low_reg_class_t reg_class =
      RegClass(/*allocatable_count=*/4, LOOM_LOW_REG_CLASS_FLAG_PHYSICAL);
  const loom_low_descriptor_set_t descriptor_set =
      DescriptorSet(&reg_class, descriptor_set_id);
  const loom_low_resolved_target_t target = ResolvedTarget(&descriptor_set);
  uint32_t max_assigned_location_end_by_reg_class[] = {4};
  loom_low_allocation_target_constraints_t target_constraints = {
      .target = &target,
      .max_assigned_location_end_by_reg_class =
          max_assigned_location_end_by_reg_class,
  };

  loom_low_allocation_assignment_t assignments[] = {
      Assignment(expensive_value, /*start=*/0, /*end=*/28, value_class,
                 /*location_base=*/0, /*location_count=*/2,
                 /*unit_point_start=*/2),
      Assignment(cheap_value0, /*start=*/0, /*end=*/12, value_class,
                 /*location_base=*/2, /*location_count=*/1,
                 /*unit_point_start=*/4),
      Assignment(cheap_value1, /*start=*/0, /*end=*/12, value_class,
                 /*location_base=*/3, /*location_count=*/1,
                 /*unit_point_start=*/5),
  };
  uint32_t assignment_indices_by_value_ordinal[] = {UINT32_MAX, 0, 1, 2};
  loom_low_allocation_assignment_map_t assignment_map = {
      .module = module,
      .liveness = &liveness,
      .assignments = assignments,
      .assignment_count = IREE_ARRAYSIZE(assignments),
      .assignment_indices_by_value_ordinal =
          assignment_indices_by_value_ordinal,
  };

  loom_low_allocation_active_set_t active_set = {};
  IREE_ASSERT_OK(loom_low_allocation_active_set_initialize(
      &descriptor_set, &unit_liveness, /*assignment_capacity=*/3,
      /*program_point_count=*/33, /*unit_capacity=*/4, &arena_, &active_set));
  loom_low_allocation_active_set_insert(
      &active_set, &descriptor_set, assignments, IREE_ARRAYSIZE(assignments),
      /*assignment_index=*/0);

  loom_low_allocation_storage_lease_state_t storage_leases = {};
  loom_low_allocation_spill_plan_traffic_t spill_traffic[] = {
      {
          .store_count = 1,
          .store_bytes = 8,
          .reload_count = 16,
          .reload_bytes = 128,
      },
      {
          .store_count = 1,
          .store_bytes = 8,
          .reload_count = 8,
          .reload_bytes = 64,
      },
      {
          .store_count = 1,
          .store_bytes = 4,
          .reload_count = 1,
          .reload_bytes = 4,
      },
      {
          .store_count = 1,
          .store_bytes = 4,
          .reload_count = 1,
          .reload_bytes = 4,
      },
  };
  loom_low_allocation_search_context_t context = {};
  loom_low_placement_table_t placement = {};
  context.placement = &placement;
  context.module = module;
  context.descriptor_set = &descriptor_set;
  context.liveness = &liveness;
  context.unit_liveness = &unit_liveness;
  context.target_constraints = &target_constraints;
  context.assignment_map = &assignment_map;
  context.active_set = &active_set;
  context.storage_leases = &storage_leases;
  const uint8_t rematerialization_flags[IREE_ARRAYSIZE(spill_traffic)] = {};
  context.rematerialization_flags = rematerialization_flags;
  loom_low_allocation_spill_plan_traffic_t* page = spill_traffic;
  loom_low_allocation_spill_traffic_table_t spill_table = {.pages = &page};
  context.spill_traffic = &spill_table;

  // Begin with one active assignment occupying a two-unit budget. Then grow
  // the active set and budget, reusing the workspace for a different victim
  // set.
  const loom_low_allocation_class_capacity_t initial_capacity = Capacity(2);
  loom_low_allocation_spill_search_workspace_t workspace = {};
  loom_low_allocation_spill_search_victim_set_t victim_set = {};
  IREE_ASSERT_OK(loom_low_allocation_spill_search_find_victims(
      &context, &intervals[0], &initial_capacity,
      /*interval_requires_register=*/false, &workspace, &arena_, &victim_set));
  ASSERT_TRUE(victim_set.found);
  EXPECT_EQ(victim_set.location_base, 0u);
  ASSERT_EQ(victim_set.assignment_count, 1u);
  EXPECT_EQ(victim_set.assignment_indices[0], 0u);
  const iree_host_size_t initial_workspace_capacity = workspace.capacity;

  loom_low_allocation_active_set_insert(
      &active_set, &descriptor_set, assignments, IREE_ARRAYSIZE(assignments),
      /*assignment_index=*/1);
  loom_low_allocation_active_set_insert(
      &active_set, &descriptor_set, assignments, IREE_ARRAYSIZE(assignments),
      /*assignment_index=*/2);
  const loom_low_allocation_class_capacity_t capacity = Capacity(4);
  IREE_ASSERT_OK(loom_low_allocation_spill_search_find_victims(
      &context, &intervals[0], &capacity,
      /*interval_requires_register=*/false, &workspace, &arena_, &victim_set));
  EXPECT_GT(workspace.capacity, initial_workspace_capacity);
  const iree_host_size_t workspace_bytes = arena_.used_allocation_size;
  for (int i = 0; i < 16; ++i) {
    ASSERT_TRUE(victim_set.found);
    EXPECT_EQ(victim_set.location_base, 2u);
    ASSERT_EQ(victim_set.assignment_count, 2u);
    EXPECT_EQ(victim_set.assignment_indices[0], 1u);
    EXPECT_EQ(victim_set.assignment_indices[1], 2u);
    IREE_ASSERT_OK(loom_low_allocation_spill_search_find_victims(
        &context, &intervals[0], &capacity,
        /*interval_requires_register=*/false, &workspace, &arena_,
        &victim_set));
    EXPECT_EQ(arena_.used_allocation_size, workspace_bytes);
  }

  // A smaller active set overwrites the previous result without shrinking or
  // allocating. Making its only occupant unspillable must clear that result.
  loom_low_allocation_active_set_remove(&active_set, assignments,
                                        IREE_ARRAYSIZE(assignments), 1);
  loom_low_allocation_active_set_remove(&active_set, assignments,
                                        IREE_ARRAYSIZE(assignments), 2);
  IREE_ASSERT_OK(loom_low_allocation_spill_search_find_victims(
      &context, &intervals[0], &initial_capacity,
      /*interval_requires_register=*/false, &workspace, &arena_, &victim_set));
  ASSERT_TRUE(victim_set.found);
  EXPECT_EQ(victim_set.location_base, 0u);
  ASSERT_EQ(victim_set.assignment_count, 1u);
  EXPECT_EQ(victim_set.assignment_indices[0], 0u);
  EXPECT_EQ(arena_.used_allocation_size, workspace_bytes);

  assignments[0].flags |= LOOM_LOW_ALLOCATION_ASSIGNMENT_FLAG_REQUIRES_REGISTER;
  IREE_ASSERT_OK(loom_low_allocation_spill_search_find_victims(
      &context, &intervals[0], &initial_capacity,
      /*interval_requires_register=*/false, &workspace, &arena_, &victim_set));
  EXPECT_FALSE(victim_set.found);
  EXPECT_EQ(victim_set.assignment_count, 0u);
  EXPECT_EQ(victim_set.assignment_indices, nullptr);
  EXPECT_EQ(arena_.used_allocation_size, workspace_bytes);

  loom_module_value_ordinal_scratch_clear(module, candidate_value);
  loom_module_value_ordinal_scratch_clear(module, expensive_value);
  loom_module_value_ordinal_scratch_clear(module, cheap_value0);
  loom_module_value_ordinal_scratch_clear(module, cheap_value1);
  loom_module_value_ordinal_scratch_release(module);
  loom_module_free(module);
}

}  // namespace
}  // namespace loom
