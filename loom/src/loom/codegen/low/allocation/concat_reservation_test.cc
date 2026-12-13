// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/allocation/concat_reservation.h"

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/codegen/low/allocation/target_constraints.h"
#include "loom/ir/context.h"
#include "loom/ir/local_value_domain.h"
#include "loom/ir/module.h"
#include "loom/ir/types.h"
#include "loom/target/registers.h"
#include "loom/target/residency.h"

namespace loom {
namespace {

TEST(LowAllocationConcatReservationTest, ChoosesOnlyLegalAssemblies) {
  iree_arena_block_pool_t pool;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&pool, &arena);
  loom_context_t ir_context;
  loom_context_initialize(iree_allocator_system(), &ir_context);
  IREE_CHECK_OK(loom_context_finalize(&ir_context));
  loom_module_t* module = nullptr;
  IREE_CHECK_OK(loom_module_allocate(&ir_context, IREE_SV("test"), &pool,
                                     nullptr, iree_allocator_system(),
                                     &module));
  loom_value_id_t value_ids[4];
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(value_ids); ++i) {
    IREE_CHECK_OK(loom_module_define_value(
        module, loom_low_register_type(17, 0, i == 2 ? 4 : 2), &value_ids[i]));
  }
  loom_module_value_ordinal_scratch_acquire(module);
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(value_ids); ++i) {
    loom_module_value_ordinal_scratch_set(module, value_ids[i], i);
  }
  const loom_local_value_domain_t value_domain = {
      .module = module,
      .value_ids = value_ids,
      .value_count = IREE_ARRAYSIZE(value_ids),
      .flags = LOOM_LOCAL_VALUE_DOMAIN_FLAG_ACQUIRED,
  };

  loom_liveness_value_class_t value_class = {
      .type_kind = LOOM_TYPE_REGISTER,
      .register_class_id = 0,
      .register_descriptor_set_stable_id = 17,
  };
  loom_liveness_interval_t intervals[4] = {};
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(intervals); ++i) {
    intervals[i].value_id = value_ids[i];
    intervals[i].value_class = value_class;
    intervals[i].unit_count = i == 2 ? 4 : 2;
  }
  intervals[0].start_point = 2;
  intervals[0].end_point = 4;
  intervals[1].start_point = 3;
  intervals[1].end_point = 4;
  intervals[2].start_point = 4;
  intervals[2].end_point = 10;
  intervals[3].start_point = 5;
  intervals[3].end_point = 14;
  const uint32_t interval_indices[] = {0, 1, 2, 3};
  loom_liveness_analysis_t liveness = {
      .intervals = intervals,
      .interval_count = IREE_ARRAYSIZE(intervals),
      .value_ids = value_ids,
      .value_count = IREE_ARRAYSIZE(value_ids),
      .value_interval_indices = interval_indices,
  };

  loom_low_allocation_unit_liveness_value_t unit_values[] = {
      {0, 2}, {2, 3}, {4, 4}, {8, 5}};
  uint32_t unit_start_points[] = {2, 2, 3, 3, 2, 2, 3, 3, 5, 5};
  uint32_t unit_end_points[] = {4, 4, 4, 4, 10, 10, 10, 10, 14, 14};
  uint64_t incomplete_storage_words[] = {0};
  loom_low_allocation_unit_liveness_t unit_liveness = {
      .values = unit_values,
      .start_points = unit_start_points,
      .end_points = unit_end_points,
      .point_count = IREE_ARRAYSIZE(unit_end_points),
      .values_with_incomplete_storage_segments = {liveness.value_count,
                                                  incomplete_storage_words},
  };

  loom_low_placement_relation_t relations[2] = {};
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(relations); ++i) {
    relations[i].result_ordinal = 2;
    relations[i].source_ordinal = i;
    relations[i].result_unit_offset = i * 2;
    relations[i].unit_count = 2;
    relations[i].kind = LOOM_LOW_PLACEMENT_RELATION_CONTIGUOUS_PART;
    relations[i].cause = LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT;
    relations[i].flags = LOOM_LOW_PLACEMENT_RELATION_FLAG_CAN_ALIAS_STORAGE;
  }
  const loom_low_placement_relation_range_t result_ranges[] = {
      {0, 0}, {0, 0}, {0, 2}, {2, 0}};
  const loom_low_placement_relation_range_t source_ranges[] = {
      {0, 1}, {1, 1}, {2, 0}, {2, 0}};
  const uint32_t source_relations[] = {0, 1};
  loom_low_placement_table_t placement = {
      .value_ids = value_ids,
      .value_count = IREE_ARRAYSIZE(value_ids),
      .relations = relations,
      .relation_count = IREE_ARRAYSIZE(relations),
      .ranges_by_result_ordinal = result_ranges,
      .relation_indices_by_source_ordinal = source_relations,
      .ranges_by_source_ordinal = source_ranges,
  };
  loom_low_placement_operand_constraints_t operands[4] = {};
  operands[0].addressable_unit_count = 16;
  placement.operand_constraints_by_interval = operands;

  loom_low_reg_class_t reg_class = {
      .flags = LOOM_LOW_REG_CLASS_FLAG_PHYSICAL,
      .alloc_unit_bits = 32,
      .allocatable_count = 16,
      .spill_unit_bits = 32,
      .spill_alignment_log2 = 0x40,
  };
  loom_low_descriptor_set_t descriptors = {
      .stable_id = 17,
      .reg_classes = &reg_class,
      .reg_class_count = 1,
  };
  loom_low_resolved_target_t target = {.descriptor_set = &descriptors};
  loom_low_allocation_resolved_reserved_range_t prefix = {
      .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      .location_count = 2,
  };
  uint32_t high_water[] = {6};
  uint32_t constrained_high_water[] = {prefix.location_count};
  loom_low_allocation_target_constraints_t constraints = {
      .module = module,
      .target = &target,
      .reserved_ranges = &prefix,
      .reserved_range_count = 1,
      .max_assigned_location_end_by_reg_class = high_water,
      .max_constrained_location_end_by_reg_class = constrained_high_water,
  };

  loom_low_allocation_assignment_t future = {
      .value_id = value_ids[3],
      .descriptor_reg_class_id = value_class.register_class_id,
      .start_point = 5,
      .end_point = 14,
      .unit_count = 2,
      .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      .location_count = 2,
      .unit_point_start = 8,
  };
  const uint32_t assignment_indices[] = {UINT32_MAX, UINT32_MAX, UINT32_MAX, 0};
  loom_low_allocation_assignment_map_t assignments = {
      .module = module,
      .liveness = &liveness,
      .assignments = &future,
      .assignment_count = 1,
      .assignment_indices_by_value_ordinal = assignment_indices,
  };
  loom_low_allocation_storage_lease_state_t leases = {};
  loom_low_allocation_search_context_t context = {
      .module = module,
      .descriptor_set = &descriptors,
      .liveness = &liveness,
      .unit_liveness = &unit_liveness,
      .target_constraints = &constraints,
      .assignment_map = &assignments,
      .placement = &placement,
      .storage_leases = &leases,
  };
  loom_value_id_t inline_ignored_value_ids[2];
  loom_low_allocation_concat_reservation_sources_t reservation_sources;
  IREE_ASSERT_OK(loom_low_allocation_concat_reservation_prepare_sources(
      &context, &intervals[2], &result_ranges[2], inline_ignored_value_ids,
      IREE_ARRAYSIZE(inline_ignored_value_ids), &arena, &reservation_sources));
  EXPECT_EQ(reservation_sources.source_constraint.kind,
            LOOM_LOW_ALLOCATION_CONCAT_SOURCE_CONSTRAINT_NONE);

  // Source feasibility is retained before candidate search. A fixed source
  // constrains the assembly even before assignment; a committed source has
  // the same requirement. Two compatible two-unit sources anchor base 2.
  // Moving the second source to 6 makes their aggregate impossible.
  for (uint32_t second_base : {4u, 6u}) {
    loom_low_allocation_resolved_fixed_value_t fixed_sources[2] = {};
    for (uint32_t i = 0; i < IREE_ARRAYSIZE(fixed_sources); ++i) {
      fixed_sources[i].assignment = {
          .value_id = value_ids[i],
          .descriptor_reg_class_id = value_class.register_class_id,
          .unit_count = 2,
          .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
          .location_base = i == 0 ? 2u : second_base,
          .location_count = 2,
      };
      fixed_sources[i].value_ordinal = i;
      fixed_sources[i].tied_root_ordinal = i;
      fixed_sources[i].semantic_end_point = intervals[i].end_point;
    }
    uint32_t fixed_indices[] = {1, 2, 0, 0};
    uint32_t fixed_high_water[] = {second_base + 2};
    uint32_t assigned_high_water[] = {0};
    auto source_constraints = constraints;
    source_constraints.fixed_values = fixed_sources;
    source_constraints.fixed_value_count = IREE_ARRAYSIZE(fixed_sources);
    source_constraints.preassigned_fixed_value_count =
        IREE_ARRAYSIZE(fixed_sources);
    source_constraints.fixed_value_domain = &value_domain;
    source_constraints.fixed_value_indices_by_ordinal = fixed_indices;
    source_constraints.max_constrained_location_end_by_reg_class =
        fixed_high_water;
    source_constraints.max_assigned_location_end_by_reg_class =
        assigned_high_water;
    IREE_ASSERT_OK(loom_low_allocation_target_constraints_finalize_fixed_values(
        &source_constraints, &liveness, &unit_liveness, &arena));
    for (bool committed : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "second base=" << second_base
                                        << " committed=" << committed);
      const uint32_t source_assignment_indices[] = {
          committed ? 0u : UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
      auto source_assignments = assignments;
      source_assignments.assignments = &fixed_sources[0].assignment;
      source_assignments.assignment_count = committed ? 1 : 0;
      source_assignments.assignment_indices_by_value_ordinal =
          source_assignment_indices;
      assigned_high_water[0] = committed ? 4 : 0;
      loom_low_allocation_active_set_t source_active_set = {};
      IREE_ASSERT_OK(loom_low_allocation_active_set_initialize(
          &descriptors, &unit_liveness, 1, 16, 16, &arena, &source_active_set));
      if (committed) {
        loom_low_allocation_active_set_insert(
            &source_active_set, &descriptors, source_assignments.assignments,
            source_assignments.assignment_count, 0);
      }
      auto source_context = context;
      source_context.assignment_map = &source_assignments;
      source_context.target_constraints = &source_constraints;
      source_context.active_set = &source_active_set;
      loom_value_id_t ignored_value_ids[2];
      loom_low_allocation_concat_reservation_sources_t sources;
      IREE_ASSERT_OK(loom_low_allocation_concat_reservation_prepare_sources(
          &source_context, &intervals[2], &result_ranges[2], ignored_value_ids,
          IREE_ARRAYSIZE(ignored_value_ids), &arena, &sources));
      EXPECT_EQ(sources.ignored_value_ids, ignored_value_ids);
      ASSERT_EQ(sources.ignored_value_count, 2u);
      EXPECT_EQ(sources.ignored_value_ids[0], value_ids[0]);
      EXPECT_EQ(sources.ignored_value_ids[1], value_ids[1]);
      EXPECT_EQ(
          sources.source_constraint.kind,
          second_base == 4
              ? LOOM_LOW_ALLOCATION_CONCAT_SOURCE_CONSTRAINT_LINEAR_LOCATION
              : LOOM_LOW_ALLOCATION_CONCAT_SOURCE_CONSTRAINT_INCOMPATIBLE);
      if (second_base == 4) {
        EXPECT_EQ(sources.source_constraint.linear_result_location_base, 2u);
      }
      loom_low_allocation_assignment_t reservation;
      const uint32_t source_ordinal = committed ? 1 : 0;
      IREE_ASSERT_OK(loom_low_allocation_concat_reservation_find(
          &source_context, &intervals[source_ordinal],
          &relations[source_ordinal], &intervals[2], &result_ranges[2],
          &sources,
          /*source_has_unique_affinity_path=*/false, &reservation));
      EXPECT_EQ(reservation.value_id, LOOM_VALUE_ID_INVALID);
    }
  }

  const loom_low_placement_value_ref_t values[] = {
      {0, LOOM_LOW_PLACEMENT_VALUE_OPERAND, 0},
      {0, LOOM_LOW_PLACEMENT_VALUE_OPERAND, 1}};
  const loom_low_placement_predicate_t predicate = {
      0, 1, 0, 0, 1, LOOM_LOW_PLACEMENT_RELATION_DIFFERENT_MASKED_LOCATION, 3};
  const loom_low_placement_clause_t clause = {0, 1, 1,
                                              LOOM_LOW_PLACEMENT_CLAUSE_ANY};
  const loom_low_placement_preference_t preference = {values, &predicate,
                                                      &clause, 2, 1};
  const loom_low_placement_preference_use_t use = {&preference, 0, 1, {2, 3}};
  const loom_low_placement_preference_binding_t bindings[] = {{2, 0}, {3, 1}};
  const uint32_t use_indices[] = {0, 0};
  const uint32_t offsets[] = {0, 0, 0, 1, 2};
  loom_low_placement_preference_index_t preferences = {
      .uses = &use,
      .bindings = bindings,
      .use_indices = use_indices,
      .offsets_by_origin = offsets,
      .use_count = 1,
      .binding_count = 2,
      .max_incident_use_count = 1,
      .max_incident_binding_count = 2,
      .max_memo_entry_count = 4,
  };
  loom_low_allocation_preference_workspace_t workspace = {};
  IREE_ASSERT_OK(loom_low_allocation_preference_workspace_initialize(
      &preferences, &arena, &workspace));
  context.preference_workspace = &workspace;

  // The ordinary source fits before the future value, but its whole assembly
  // does not. Repair reserves the first dense span instead of repeating the
  // aligned-first choice. The four-unit aggregate and two-unit future value
  // establish the retained six-unit pressure frontier.
  future.location_base = 5;
  future.start_point = intervals[3].start_point = 5;
  intervals[3].end_point = 14;
  high_water[0] = 7;
  loom_low_allocation_active_set_t repair_active_set = {};
  IREE_ASSERT_OK(loom_low_allocation_active_set_initialize(
      &descriptors, &unit_liveness, 1, 16, 16, &arena, &repair_active_set));
  loom_low_allocation_active_set_insert(&repair_active_set, &descriptors,
                                        &future, 1, 0);
  const uint32_t repair_frontiers[] = {6};
  const uint32_t unaffected[] = {0};
  auto repair_context = context;
  repair_context.active_set = &repair_active_set;
  const uint32_t* frontiers[] = {nullptr, unaffected, repair_frontiers};
  for (const uint32_t* frontier : frontiers) {
    SCOPED_TRACE(frontier);
    repair_context.scalar_packing.frontiers_by_reg_class = frontier;
    loom_low_allocation_assignment_t reservation;
    IREE_ASSERT_OK(loom_low_allocation_concat_reservation_find(
        &repair_context, &intervals[0], &relations[0], &intervals[2],
        &result_ranges[2], &reservation_sources,
        /*source_has_unique_affinity_path=*/false, &reservation));
    EXPECT_EQ(reservation.value_id, value_ids[2]);
    EXPECT_EQ(reservation.location_base,
              frontier == repair_frontiers ? 7u : 8u);
    EXPECT_EQ(reservation.location_count, 4u);
    EXPECT_EQ(assignments.assignment_count, 1u);
  }
  // The source is restricted, but the assembled four-unit result can use
  // the whole bank. Prefer 12 if the result can still leave the requested
  // low registers free. Otherwise base 8 remains legal.
  operands[0].addressable_unit_count = 14;
  repair_context.scalar_packing = {};
  repair_context.packed_prefix = {0, 14};
  for (uint16_t demand : {0, 10, 12, 13}) {
    SCOPED_TRACE(demand);
    repair_context.prefix_units = demand;
    loom_low_allocation_assignment_t reservation;
    IREE_ASSERT_OK(loom_low_allocation_concat_reservation_find(
        &repair_context, &intervals[0], &relations[0], &intervals[2],
        &result_ranges[2], &reservation_sources,
        /*source_has_unique_affinity_path=*/false, &reservation));
    EXPECT_EQ(reservation.value_id, value_ids[2]);
    EXPECT_EQ(reservation.location_base,
              demand == 10 || demand == 12 ? 12u : 8u);
  }
  operands[0].addressable_unit_count = 16;
  high_water[0] = 6;

  // Both two-unit sources fit at 2 and 4 before the future reservation starts.
  // Their four-unit result must also fit from point 4 through point 10. A
  // reservation starting at 10 is disjoint and must not force preferred
  // four-unit alignment on the otherwise valid base-2 assembly.
  for (uint32_t future_base : {2u, 4u}) {
    for (uint32_t future_start : {5u, 10u}) {
      SCOPED_TRACE(::testing::Message() << "future base=" << future_base
                                        << " start=" << future_start);
      future.location_base = future_base;
      future.start_point = future_start;
      intervals[3].start_point = future_start;
      intervals[3].end_point = 14;
      unit_values[3].acquisition_start_point = future_start;
      unit_start_points[8] = unit_start_points[9] = future_start;
      loom_low_allocation_active_set_t active_set = {};
      IREE_CHECK_OK(loom_low_allocation_active_set_initialize(
          &descriptors, &unit_liveness, 1, 16, 16, &arena, &active_set));
      loom_low_allocation_active_set_insert(&active_set, &descriptors, &future,
                                            1, 0);
      context.active_set = &active_set;
      for (bool prefer_aggregate : {false, true}) {
        context.preferences = prefer_aggregate ? &preferences : nullptr;
        loom_low_allocation_assignment_t reservation;
        IREE_EXPECT_OK(loom_low_allocation_concat_reservation_find(
            &context, &intervals[0], &relations[0], &intervals[2],
            &result_ranges[2], &reservation_sources,
            /*source_has_unique_affinity_path=*/false, &reservation));
        if (future_start == 5) {
          EXPECT_EQ(reservation.value_id, value_ids[2]);
          EXPECT_EQ(reservation.location_count, 4u);
          EXPECT_GE(reservation.location_base, prefix.location_count);
          EXPECT_TRUE(reservation.location_base + reservation.location_count <=
                          future_base ||
                      reservation.location_base >=
                          future_base + future.location_count);
        } else if (prefer_aggregate && future_base == 2) {
          // The ordinary base-2 assembly is legal, but its aggregate violates
          // the preference. Base4 wins without changing either live range.
          EXPECT_EQ(reservation.value_id, value_ids[2]);
          EXPECT_EQ(reservation.location_base, 4u);
        } else {
          // Equal preference cost preserves the ordinary packing choice.
          EXPECT_EQ(reservation.value_id, LOOM_VALUE_ID_INVALID);
        }
        EXPECT_EQ(assignments.assignment_count, 1u);

        // A resolved aggregate binding also constrains early reservation.
        // Neither a free source location nor a better preference may move it.
        for (uint32_t fixed_base : {6u, 8u, 12u}) {
          SCOPED_TRACE(::testing::Message() << "fixed base=" << fixed_base);
          loom_low_allocation_resolved_fixed_value_t fixed = {
              .assignment =
                  {
                      .value_id = value_ids[2],
                      .descriptor_reg_class_id = value_class.register_class_id,
                      .unit_count = 4,
                      .location_kind =
                          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
                      .location_base = fixed_base,
                      .location_count = 4,
                  },
              .value_ordinal = 2,
              .tied_root_ordinal = 2,
              .semantic_end_point = intervals[2].end_point,
          };
          uint32_t fixed_indices[] = {0, 0, 1, 0};
          uint32_t fixed_high_water[] = {fixed_base + 4};
          auto fixed_constraints = constraints;
          fixed_constraints.fixed_values = &fixed;
          fixed_constraints.preassigned_fixed_value_count = 1;
          fixed_constraints.fixed_value_count = 1;
          fixed_constraints.fixed_value_domain = &value_domain;
          fixed_constraints.fixed_value_indices_by_ordinal = fixed_indices;
          fixed_constraints.max_constrained_location_end_by_reg_class =
              fixed_high_water;
          IREE_ASSERT_OK(
              loom_low_allocation_target_constraints_finalize_fixed_values(
                  &fixed_constraints, &liveness, &unit_liveness, &arena));
          auto fixed_context = context;
          fixed_context.target_constraints = &fixed_constraints;
          for (uint16_t prefix_units : {0, 10}) {
            SCOPED_TRACE(prefix_units);
            fixed_context.packed_prefix = {0, 12};
            fixed_context.prefix_units = prefix_units;
            IREE_ASSERT_OK(loom_low_allocation_concat_reservation_find(
                &fixed_context, &intervals[0], &relations[0], &intervals[2],
                &result_ranges[2], &reservation_sources,
                /*source_has_unique_affinity_path=*/false, &reservation));
            EXPECT_EQ(reservation.value_id, value_ids[2]);
            EXPECT_EQ(reservation.location_base, fixed_base);
            EXPECT_EQ(reservation.location_count, 4u);
            EXPECT_EQ(assignments.assignment_count, 1u);
          }
        }
      }
    }
  }

  // The zero-cost preferred base 4 crosses the register cliff. Base 3 has
  // the same score while preserving the attainable tier. A launch ceiling
  // at or below the lower tier makes the full domain uniform instead.
  future.location_base = 2;
  high_water[0] = 4;
  loom_low_allocation_active_set_t active_set = {};
  IREE_ASSERT_OK(loom_low_allocation_active_set_initialize(
      &descriptors, &unit_liveness, 1, 16, 16, &arena, &active_set));
  loom_low_allocation_active_set_insert(&active_set, &descriptors, &future, 1,
                                        0);
  context.active_set = &active_set;
  context.preferences = &preferences;
  const iree_string_view_t resource_names[] = {IREE_SVL("register")};
  const loom_target_residency_cliff_t cliffs[] = {{0, 8, 8, 4}};
  const loom_target_residency_cliff_range_t cliff_ranges[] = {{0, 1}};
  loom_target_residency_model_t residency_model = {
      .best_tier = 8,
      .direct_resources = {resource_names, cliffs, 1, cliff_ranges, 1},
  };
  for (uint32_t tier_limit : {8u, 4u, 0u}) {
    context.residency =
        loom_target_residency_view(&residency_model, tier_limit);
    loom_low_allocation_assignment_t reservation;
    IREE_ASSERT_OK(loom_low_allocation_concat_reservation_find(
        &context, &intervals[0], &relations[0], &intervals[2],
        &result_ranges[2], &reservation_sources,
        /*source_has_unique_affinity_path=*/false, &reservation));
    EXPECT_EQ(reservation.value_id, value_ids[2]);
    EXPECT_EQ(reservation.location_base, tier_limit == 8 ? 3u : 4u);
  }

  // A shared register class does not imply the same addressable window. The
  // source can only occupy base 2, while the longer-lived aggregate conflicts
  // there. Its wider result domain cannot justify moving that source above 3.
  operands[0].addressable_unit_count = 4;
  context.residency = {};
  future.location_base = 4;
  future.start_point = intervals[3].start_point = 5;
  unit_start_points[8] = unit_start_points[9] = 5;
  loom_low_allocation_active_set_t window_active_set = {};
  IREE_ASSERT_OK(loom_low_allocation_active_set_initialize(
      &descriptors, &unit_liveness, 1, 16, 16, &arena, &window_active_set));
  loom_low_allocation_active_set_insert(&window_active_set, &descriptors,
                                        &future, 1, 0);
  context.active_set = &window_active_set;
  for (bool prefer_aggregate : {false, true}) {
    SCOPED_TRACE(prefer_aggregate);
    context.preferences = prefer_aggregate ? &preferences : nullptr;
    loom_low_allocation_assignment_t reservation;
    IREE_ASSERT_OK(loom_low_allocation_concat_reservation_find(
        &context, &intervals[0], &relations[0], &intervals[2],
        &result_ranges[2], &reservation_sources,
        /*source_has_unique_affinity_path=*/false, &reservation));
    EXPECT_EQ(reservation.value_id, LOOM_VALUE_ID_INVALID);
  }

  // The first source committed at base 2 while an active sparse value was in
  // a storage gap. After the monotone active-set sweep advances to the second
  // source, the committed placement remains the authoritative assembly fact;
  // reconstructing the first source's earlier lifetime would query history
  // that the sweep has already consumed.
  loom_liveness_segment_t
      sparse_segments[LOOM_LOW_ALLOCATION_LIVE_RANGE_CURSOR_MIN_SEGMENT_COUNT] =
          {{0, 1}};
  for (uint32_t i = 1; i < IREE_ARRAYSIZE(sparse_segments); ++i) {
    sparse_segments[i] = {10 + 2 * i, 11 + 2 * i};
  }
  loom_low_allocation_assignment_t sweep_assignments[] = {
      {
          .value_id = value_ids[0],
          .descriptor_reg_class_id = value_class.register_class_id,
          .start_point = 2,
          .end_point = 4,
          .unit_count = 2,
          .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
          .location_base = 2,
          .location_count = 2,
          .unit_point_start = 0,
      },
      {
          .value_id = value_ids[3],
          .descriptor_reg_class_id = value_class.register_class_id,
          .start_point = 0,
          .end_point = 44,
          .unit_count = 2,
          .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
          .location_base = 2,
          .location_count = 2,
          .unit_point_start = 8,
          .liveness_segments = {0, IREE_ARRAYSIZE(sparse_segments)},
      },
  };
  const uint32_t sweep_assignment_indices[] = {0, UINT32_MAX, UINT32_MAX, 1};
  assignments.assignments = sweep_assignments;
  assignments.assignment_count = IREE_ARRAYSIZE(sweep_assignments);
  assignments.assignment_indices_by_value_ordinal = sweep_assignment_indices;
  intervals[2].end_point = 5;
  intervals[3].start_point = 0;
  intervals[3].end_point = 44;
  unit_values[3].acquisition_start_point = 0;
  unit_start_points[8] = unit_start_points[9] = 0;
  unit_end_points[8] = unit_end_points[9] = 44;
  unit_liveness.storage_segments.entries = sparse_segments;
  operands[0].addressable_unit_count = 16;
  high_water[0] = 6;
  const loom_low_placement_predicate_t same_storage_predicate = {
      0, 1, 0, 0, 1, LOOM_LOW_PLACEMENT_RELATION_SAME_STORAGE, 0};
  const loom_low_placement_preference_t same_storage_preference = {
      values, &same_storage_predicate, &clause, 2, 1};
  const loom_low_placement_preference_use_t same_storage_use = {
      &same_storage_preference, 0, 1, {2, 3}};
  loom_low_placement_preference_index_t same_storage_preferences = preferences;
  same_storage_preferences.uses = &same_storage_use;
  loom_low_allocation_preference_workspace_t same_storage_workspace = {};
  IREE_ASSERT_OK(loom_low_allocation_preference_workspace_initialize(
      &same_storage_preferences, &arena, &same_storage_workspace));
  context.preferences = &same_storage_preferences;
  context.preference_workspace = &same_storage_workspace;
  loom_low_allocation_active_set_t swept_active_set = {};
  IREE_ASSERT_OK(loom_low_allocation_active_set_initialize(
      &descriptors, &unit_liveness, IREE_ARRAYSIZE(sweep_assignments),
      /*program_point_count=*/45, /*unit_capacity=*/16, &arena,
      &swept_active_set));
  loom_low_allocation_active_set_insert(
      &swept_active_set, &descriptors, sweep_assignments,
      IREE_ARRAYSIZE(sweep_assignments), /*assignment_index=*/1);
  loom_low_allocation_active_set_expire(&swept_active_set, sweep_assignments,
                                        IREE_ARRAYSIZE(sweep_assignments),
                                        /*start_point=*/3);
  context.active_set = &swept_active_set;
  IREE_ASSERT_OK(loom_low_allocation_concat_reservation_prepare_sources(
      &context, &intervals[2], &result_ranges[2], inline_ignored_value_ids,
      IREE_ARRAYSIZE(inline_ignored_value_ids), &arena, &reservation_sources));
  loom_low_allocation_assignment_t swept_reservation;
  EXPECT_EQ(reservation_sources.source_constraint.kind,
            LOOM_LOW_ALLOCATION_CONCAT_SOURCE_CONSTRAINT_LINEAR_LOCATION);
  EXPECT_EQ(reservation_sources.source_constraint.linear_result_location_base,
            2u);
  IREE_ASSERT_OK(loom_low_allocation_concat_reservation_find(
      &context, &intervals[1], &relations[1], &intervals[2], &result_ranges[2],
      &reservation_sources, /*source_has_unique_affinity_path=*/false,
      &swept_reservation));
  EXPECT_EQ(swept_reservation.value_id, value_ids[2]);
  EXPECT_EQ(swept_reservation.location_base, 2u);

  for (loom_value_id_t value_id : value_ids) {
    loom_module_value_ordinal_scratch_clear(module, value_id);
  }
  loom_module_value_ordinal_scratch_release(module);
  loom_module_free(module);
  iree_arena_deinitialize(&arena);
  loom_context_deinitialize(&ir_context);
  iree_arena_block_pool_deinitialize(&pool);
}

}  // namespace
}  // namespace loom
