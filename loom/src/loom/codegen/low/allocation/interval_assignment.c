// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/allocation/interval_assignment.h"

#include "iree/base/internal/math.h"
#include "loom/analysis/consumption.h"
#include "loom/codegen/low/allocation/active_capacity.h"
#include "loom/codegen/low/allocation/active_set.h"
#include "loom/codegen/low/allocation/coalescing.h"
#include "loom/codegen/low/allocation/fixed_storage_index.h"
#include "loom/codegen/low/allocation/interval_order.h"
#include "loom/codegen/low/allocation/live_range.h"
#include "loom/codegen/low/allocation/ordinal_recolor.h"
#include "loom/codegen/low/allocation/scalar_packing.h"
#include "loom/codegen/low/allocation/search.h"
#include "loom/codegen/low/allocation/spill_plan.h"
#include "loom/codegen/low/allocation/spill_search.h"
#include "loom/codegen/low/allocation/storage.h"
#include "loom/codegen/low/allocation/write_interference.h"
#include "loom/codegen/low/descriptors.h"
#include "loom/codegen/low/diagnostics.h"
#include "loom/codegen/low/rematerialization_facts.h"
#include "loom/ir/local_value_domain.h"

iree_status_t loom_low_allocation_interval_plan_build(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_liveness_analysis_t* liveness,
    const loom_low_allocation_unit_liveness_t* unit_liveness,
    const loom_low_placement_table_t* placement,
    const loom_low_allocation_concat_affinity_t* concat_affinity,
    const uint16_t* forwarded_argument_numbers, iree_arena_allocator_t* arena,
    loom_low_allocation_interval_plan_t* out_plan) {
  *out_plan = (loom_low_allocation_interval_plan_t){
      .concat_affinity = concat_affinity,
  };
  IREE_RETURN_IF_ERROR(loom_low_allocation_interval_order_build(
      descriptor_set, liveness, unit_liveness, placement,
      forwarded_argument_numbers, arena, &out_plan->order));
  if (out_plan->order.interval_count == 0) {
    return iree_ok_status();
  }
  return loom_low_allocation_active_capacity_calculate(
      descriptor_set, liveness, unit_liveness, placement, concat_affinity,
      arena->block_pool, &out_plan->active_capacity);
}

typedef struct loom_low_allocation_spill_decision_t {
  // Assignment selected for spilling, in decision order.
  uint32_t assignment_index;
  // Register budget active when this spill was selected.
  uint32_t budget_units;
} loom_low_allocation_spill_decision_t;

typedef struct loom_low_allocation_interval_assignment_state_t {
  // Caller-provided facts and mutable owner state.
  const loom_low_allocation_interval_assignment_context_t* context;
  // Attempt-local liveness view. It borrows every input analysis array until a
  // covering spill needs a private copy of the mutable unit end points.
  loom_low_allocation_unit_liveness_t unit_liveness;
  // Owns working indexes and decisions that do not escape assignment.
  iree_arena_allocator_t* scratch_arena;
  // Scalar/aggregate lifetime preferences shared by every location query.
  loom_low_allocation_scalar_packing_t scalar_packing;
  // Operand range receiving priority during a prefix-packing attempt.
  loom_low_allocation_register_prefix_t packed_prefix;
  // Reusable peer snapshots, private to this assignment attempt.
  loom_low_allocation_preference_workspace_t preference_workspace;
  // Reusable consumed-value query for the allocated function body.
  loom_consumption_region_query_t function_consumption_query;
  // Reusable consumed-value query for the current nested relation region.
  loom_consumption_region_query_t nested_consumption_query;
  // Assignment-index window still live at the current interval start.
  loom_low_allocation_active_set_t active;
  // Incoming relations ordered by publication for multiway branch joins.
  loom_low_allocation_branch_sources_t branch_sources;
  // Representative register assignment indexed by exact-storage origin.
  // NULL when every value has independent storage.
  uint32_t* assignment_indices_by_storage_origin;
  // Monotone fixed-claim availability cursor for this assignment attempt.
  loom_low_allocation_fixed_availability_t fixed_availability;
  // Victim-search arrays reused after each selected set has been consumed.
  loom_low_allocation_spill_search_workspace_t search_workspace;
  // Possibly interfering assignment indices reused by relocation queries.
  // Allocated lazily with one entry per allocatable interval.
  uint32_t* relocation_assignment_indices;
  // Explicit scalar classes proved full in the current entry-repair query.
  // Reused scratch words; no result survives an active-assignment change.
  uint64_t* full_entry_class_words;
  // Lazily allocated decision array. Each allocatable interval spills at most
  // once, so the interval count is a fixed upper bound without growth.
  loom_low_allocation_spill_decision_t* spill_decisions;
  // Upper bound for assignments and spill decisions.
  iree_host_size_t interval_count;
  // Next free spill-slot allocation unit.
  uint32_t next_spill_slot;
  // Mutable assignment, spill, and lookup state being built.
  loom_low_allocation_interval_assignment_result_t result;
} loom_low_allocation_interval_assignment_state_t;

static uint32_t
loom_low_allocation_interval_assignment_unit_point_start_for_value_ordinal(
    const loom_low_allocation_interval_assignment_state_t* state,
    loom_value_ordinal_t value_ordinal) {
  return loom_low_allocation_unit_liveness_point_start_for_value_ordinal(
      &state->unit_liveness, state->context->liveness, value_ordinal);
}

static loom_low_allocation_assignment_flags_t
loom_low_allocation_interval_assignment_flags_for_interval(
    const loom_low_allocation_interval_assignment_state_t* state,
    const loom_liveness_interval_t* interval,
    loom_value_ordinal_t value_ordinal) {
  return loom_low_allocation_unit_liveness_assignment_flags(
      &state->unit_liveness, interval, value_ordinal,
      state->context->expanded_execution_values);
}

static uint32_t
loom_low_allocation_interval_assignment_max_unit_end_point_for_interval(
    const loom_low_allocation_interval_assignment_state_t* state,
    const loom_liveness_interval_t* interval,
    loom_value_ordinal_t value_ordinal) {
  const loom_low_allocation_assignment_t candidate = {
      .value_id = interval->value_id,
      .start_point =
          state->unit_liveness.values[value_ordinal].acquisition_start_point,
      .end_point =
          loom_low_allocation_live_range_interval_storage_end_point(interval),
      .unit_count = interval->unit_count,
      .unit_point_start =
          loom_low_allocation_interval_assignment_unit_point_start_for_value_ordinal(
              state, value_ordinal),
  };
  return loom_low_allocation_live_range_assignment_max_unit_end_point(
      state->unit_liveness.end_points, state->unit_liveness.point_count,
      &candidate);
}

static loom_low_allocation_search_context_t
loom_low_allocation_interval_assignment_search_context(
    loom_low_allocation_interval_assignment_state_t* state) {
  return (loom_low_allocation_search_context_t){
      .module = state->context->module,
      .descriptor_set = state->context->target->descriptor_set,
      .liveness = state->context->liveness,
      .unit_liveness = &state->unit_liveness,
      .target_constraints = state->context->target_constraints,
      .residency = state->context->residency,
      .assignment_map = &state->result.assignment_map,
      .retained_assignments_by_value_ordinal =
          state->context->retained_assignments_by_value_ordinal,
      .placement = state->context->placement,
      .concat_affinity = state->context->interval_plan->concat_affinity,
      .preferences = state->context->preferences,
      .preference_workspace = &state->preference_workspace,
      .active_set = &state->active,
      .fixed_availability = state->fixed_availability.group_count != 0
                                ? &state->fixed_availability
                                : NULL,
      .storage_leases = state->context->storage_leases,
      .expanded_execution_values = state->context->expanded_execution_values,
      .rematerialization_flags =
          state->context->spill_analysis->rematerialization_flags,
      .spill_traffic = &state->context->spill_analysis->traffic,
      .use_pressure_efficiency =
          state->context->search_strategy ==
          LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_PRESSURE_EFFICIENCY,
      .scalar_packing = state->scalar_packing,
      .packed_prefix = state->packed_prefix,
      .prefix_units = state->context->prefix_units,
      .physical_domains = state->context->physical_domains,
  };
}

static uint32_t loom_low_allocation_interval_assignment_peak_live_units(
    const loom_liveness_analysis_t* liveness,
    loom_liveness_value_class_t value_class, uint32_t fallback_units) {
  for (iree_host_size_t i = 0; i < liveness->pressure_summary_count; ++i) {
    const loom_liveness_pressure_summary_t* summary =
        &liveness->pressure_summaries[i];
    if (loom_liveness_value_class_equal(summary->value_class, value_class)) {
      return summary->peak_live_units;
    }
  }
  return fallback_units;
}

static bool loom_low_allocation_interval_assignment_repairs_fragmentation(
    const loom_low_allocation_interval_assignment_context_t* context,
    uint16_t descriptor_reg_class_id) {
  if (context->search_strategy !=
      LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_FRAGMENTATION_REPAIR) {
    return false;
  }
  const iree_bitmap_t repair_reg_classes =
      context->fragmentation_repair_reg_classes;
  return repair_reg_classes.bit_count == 0 ||
         iree_bitmap_test(repair_reg_classes, descriptor_reg_class_id);
}

// Incoming locations are preferences for the complete interval, not fixed
// storage. The fragmentation attempt must be free to repack them. Implicit
// instruction writes can also force entry transport even when no other SSA
// value occupies the incoming register.
static bool loom_low_allocation_interval_assignment_find_entry_location(
    loom_low_allocation_interval_assignment_state_t* state,
    loom_low_allocation_search_context_t* search_context,
    const loom_liveness_interval_t* interval,
    loom_value_ordinal_t value_ordinal,
    const loom_low_allocation_class_capacity_t* capacity, uint32_t* out_base) {
  const loom_low_allocation_interval_assignment_context_t* context =
      state->context;
  if (value_ordinal >= context->entry_location_count ||
      loom_low_allocation_interval_assignment_repairs_fragmentation(
          context, interval->value_class.register_class_id)) {
    return false;
  }
  const loom_low_allocation_abi_location_t* entry =
      &context->entry_locations[value_ordinal];
  if (entry->descriptor_reg_class_id != capacity->descriptor_reg_class_id ||
      entry->location_kind != capacity->location_kind) {
    return false;
  }
  const loom_low_descriptor_set_t* descriptors =
      context->target->descriptor_set;
  const loom_low_reg_class_t* reg_class =
      &descriptors->reg_classes[capacity->descriptor_reg_class_id];
  if (loom_low_reg_class_uses_explicit_physical_registers(reg_class)) {
    uint32_t pressure_extent = 0;
    if (!loom_low_allocation_storage_explicit_physical_location(
            descriptors, capacity->descriptor_reg_class_id,
            entry->location_base, interval->unit_count,
            /*out_first_candidate_ordinal=*/NULL, &pressure_extent) ||
        (capacity->is_bounded && pressure_extent > capacity->max_units)) {
      return false;
    }
    if (loom_low_reg_class_uses_contiguous_physical_register_candidates(
            reg_class)) {
      const uint32_t alignment =
          loom_low_allocation_live_range_interval_alignment(
              descriptors, context->liveness,
              context->placement->operand_constraints_by_interval, interval);
      if (entry->location_base % alignment != 0) {
        return false;
      }
    }
  } else {
    const uint32_t alignment =
        loom_low_allocation_live_range_interval_alignment(
            descriptors, context->liveness,
            context->placement->operand_constraints_by_interval, interval);
    if (entry->location_base % alignment != 0 ||
        (capacity->is_bounded &&
         (uint64_t)entry->location_base + interval->unit_count >
             capacity->max_units)) {
      return false;
    }
  }
  if (loom_low_allocation_search_location_conflicts(
          search_context, interval, capacity->descriptor_reg_class_id,
          entry->location_kind, entry->location_base, interval->unit_count,
          /*ignored_value_ids=*/NULL, /*ignored_value_count=*/0,
          /*ignored_storage_lease_value_ids=*/NULL,
          /*ignored_storage_lease_value_count=*/0,
          LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FORBIDDEN,
          /*shared_content=*/NULL)) {
    return false;
  }
  *out_base = entry->location_base;
  return true;
}

static bool loom_low_allocation_interval_assignment_align_up_u32(
    uint32_t value, uint32_t alignment, uint32_t* out_value) {
  if (alignment <= 1) {
    *out_value = value;
    return true;
  }
  const uint32_t remainder = value % alignment;
  if (remainder == 0) {
    *out_value = value;
    return true;
  }
  const uint32_t increment = alignment - remainder;
  if (value > UINT32_MAX - increment) {
    return false;
  }
  *out_value = value + increment;
  return true;
}

static loom_low_allocation_assignment_t
loom_low_allocation_interval_assignment_failure_candidate(
    const loom_low_allocation_interval_assignment_state_t* state,
    const loom_liveness_interval_t* interval,
    loom_value_ordinal_t value_ordinal,
    const loom_low_allocation_class_capacity_t* capacity,
    uint32_t location_base) {
  const loom_liveness_segment_range_t segment_range =
      loom_low_allocation_unit_liveness_storage_segment_range_for_value_ordinal(
          &state->unit_liveness, state->context->liveness, value_ordinal);
  loom_low_allocation_assignment_t candidate = {
      .value_id = interval->value_id,
      .descriptor_reg_class_id = capacity->descriptor_reg_class_id,
      .flags = loom_low_allocation_interval_assignment_flags_for_interval(
          state, interval, value_ordinal),
      .start_point =
          state->unit_liveness.values[value_ordinal].acquisition_start_point,
      .end_point =
          loom_low_allocation_live_range_interval_storage_end_point(interval),
      .liveness_segments = segment_range,
      .unit_count = interval->unit_count,
      .location_kind = capacity->location_kind,
      .location_base = location_base,
      .location_count = interval->unit_count,
      .unit_point_start =
          loom_low_allocation_interval_assignment_unit_point_start_for_value_ordinal(
              state, value_ordinal),
  };
  candidate.end_point =
      loom_low_allocation_interval_assignment_max_unit_end_point_for_interval(
          state, interval, value_ordinal);
  return candidate;
}

// Structural traffic retains its requirement in the value domain. Lowered
// target packets keep it in the repair owner's bitmap across frame builds.
static bool loom_low_allocation_is_spill_traffic(
    const loom_low_allocation_interval_assignment_context_t* context,
    loom_value_id_t value_id, loom_low_register_requirement_t requirement) {
  return requirement == LOOM_LOW_REGISTER_REQUIREMENT_MATERIALIZED_TRAFFIC ||
         (value_id < context->required_register_values.bit_count &&
          iree_bitmap_test(context->required_register_values, value_id));
}

static void loom_low_allocation_interval_assignment_failure_set_conflict(
    const loom_low_allocation_interval_assignment_context_t* context,
    uint32_t assignment_index,
    const loom_low_allocation_assignment_t* assignment,
    loom_low_allocation_failure_t* failure) {
  failure->conflict_assignment_index = assignment_index;
  failure->conflict_value_id = assignment->value_id;
  const loom_value_ordinal_t ordinal = loom_local_value_domain_ordinal(
      context->value_domain, assignment->value_id);
  failure->blocked_by_spill_traffic = loom_low_allocation_is_spill_traffic(
      context, assignment->value_id,
      loom_low_register_requirements_get(context->register_requirements,
                                         ordinal));
  failure->conflict_start_point = assignment->start_point;
  failure->conflict_end_point = assignment->end_point;
  failure->conflict_location_kind = assignment->location_kind;
  failure->conflict_location_base = assignment->location_base;
  failure->conflict_location_count = assignment->location_count;
}

static iree_status_t
loom_low_allocation_interval_assignment_retain_failure_component(
    const loom_low_allocation_interval_assignment_state_t* state,
    loom_value_ordinal_t value_ordinal,
    loom_low_allocation_failure_t* failure) {
  const loom_low_placement_value_component_t component =
      loom_low_placement_hard_register_ordinal_component(
          state->context->placement, value_ordinal);
  if (component.count == 0) {
    return iree_ok_status();
  }
  loom_low_allocation_assignment_t* requirements = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(state->context->arena, component.count,
                                sizeof(*requirements), (void**)&requirements));
  uint32_t count = 0;
  for (uint32_t i = 0; i < component.count; ++i) {
    const loom_value_ordinal_t member = component.members[i];
    const loom_liveness_interval_t* interval =
        loom_liveness_interval_for_value_ordinal(state->context->liveness,
                                                 member);
    // Unused block arguments retain component membership without storage.
    if (interval == NULL) {
      continue;
    }
    const loom_low_allocation_class_capacity_t capacity = {
        .descriptor_reg_class_id = interval->value_class.register_class_id,
        .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
    };
    requirements[count++] =
        loom_low_allocation_interval_assignment_failure_candidate(
            state, interval, member, &capacity, UINT32_MAX);
  }
  failure->component_requirements = requirements;
  failure->component_requirement_count = count;
  return iree_ok_status();
}

static iree_status_t loom_low_allocation_interval_assignment_record_failure(
    loom_low_allocation_interval_assignment_state_t* state,
    const loom_liveness_interval_t* interval,
    loom_value_ordinal_t value_ordinal,
    const loom_low_allocation_class_capacity_t* capacity, uint32_t budget_units,
    bool interval_requires_register, bool is_spill_traffic,
    iree_string_view_t failure_code) {
  loom_low_allocation_failure_t failure = {
      .failure_code = failure_code,
      .op = loom_low_diagnostic_value_origin_op(state->context->module,
                                                interval->value_id,
                                                state->context->function_op),
      .value_id = interval->value_id,
      .value_class = interval->value_class,
      .descriptor_reg_class_id = capacity->descriptor_reg_class_id,
      .is_spill_traffic = is_spill_traffic,
      .start_point =
          state->unit_liveness.values[value_ordinal].acquisition_start_point,
      .end_point =
          loom_low_allocation_interval_assignment_max_unit_end_point_for_interval(
              state, interval, value_ordinal),
      .required_unit_count = interval->unit_count,
      .budget_units = budget_units,
      .peak_live_units =
          loom_low_allocation_interval_assignment_peak_live_units(
              state->context->liveness, interval->value_class,
              interval->unit_count),
      .location_kind = capacity->location_kind,
      .location_base = UINT32_MAX,
      .location_count = 0,
      .blocking_kind = LOOM_LOW_ALLOCATION_FAILURE_BLOCKING_UNKNOWN,
      .conflict_assignment_index = UINT32_MAX,
      .conflict_value_id = LOOM_VALUE_ID_INVALID,
      .conflict_start_point = UINT32_MAX,
      .conflict_end_point = UINT32_MAX,
      .conflict_location_kind = LOOM_LOW_ALLOCATION_LOCATION_UNASSIGNED,
      .conflict_location_base = UINT32_MAX,
      .conflict_location_count = 0,
  };
  IREE_RETURN_IF_ERROR(
      loom_low_allocation_interval_assignment_retain_failure_component(
          state, value_ordinal, &failure));

  if (capacity->is_bounded && interval->unit_count > capacity->max_units) {
    failure.blocking_kind =
        LOOM_LOW_ALLOCATION_FAILURE_BLOCKING_INTERVAL_EXCEEDS_BUDGET;
    state->context->target_constraints->failure = failure;
    return iree_ok_status();
  }

  const uint32_t alignment = loom_low_allocation_live_range_interval_alignment(
      state->context->target->descriptor_set, state->context->liveness,
      state->context->placement->operand_constraints_by_interval, interval);
  const loom_low_reg_class_t* reg_class =
      &state->context->target->descriptor_set
           ->reg_classes[capacity->descriptor_reg_class_id];
  const bool uses_explicit_physical_registers =
      loom_low_reg_class_uses_explicit_physical_registers(reg_class);
  const bool uses_candidate_ordinals =
      uses_explicit_physical_registers &&
      loom_low_reg_class_uses_contiguous_physical_register_candidates(
          reg_class);
  uint32_t last_base = 0;
  if (!uses_explicit_physical_registers && capacity->is_bounded) {
    last_base = capacity->max_units - interval->unit_count;
  } else if (!uses_explicit_physical_registers) {
    const uint32_t search_limit =
        loom_low_allocation_target_constraints_assigned_location_search_limit(
            state->context->target_constraints,
            capacity->descriptor_reg_class_id, capacity->location_kind);
    if (!loom_low_allocation_interval_assignment_align_up_u32(
            search_limit, alignment, &last_base)) {
      failure.blocking_kind =
          LOOM_LOW_ALLOCATION_FAILURE_BLOCKING_NO_ASSIGNABLE_LOCATION;
      state->context->target_constraints->failure = failure;
      return iree_ok_status();
    }
  }

  loom_low_allocation_search_context_t search_context =
      loom_low_allocation_interval_assignment_search_context(state);
  const uint32_t interval_end = failure.end_point;
  const uint32_t explicit_pressure_limit =
      uses_explicit_physical_registers
          ? iree_min((uint32_t)reg_class->allocatable_count,
                     capacity->is_bounded ? capacity->max_units : UINT32_MAX)
          : 0;
  const uint64_t candidate_count =
      uses_explicit_physical_registers
          ? loom_low_allocation_storage_explicit_location_candidate_count(
                state->context->target->descriptor_set,
                capacity->descriptor_reg_class_id, interval->unit_count)
          : (uint64_t)last_base / alignment + 1u;
  for (uint64_t candidate_index = 0; candidate_index < candidate_count;
       ++candidate_index) {
    uint32_t candidate_ordinal = (uint32_t)candidate_index;
    uint32_t base = candidate_ordinal * alignment;
    if (uses_explicit_physical_registers) {
      uint32_t pressure_extent = 0;
      if (!loom_low_allocation_storage_explicit_location_candidate(
              state->context->target->descriptor_set,
              capacity->descriptor_reg_class_id, interval->unit_count,
              (uint32_t)candidate_index, &base, &candidate_ordinal,
              &pressure_extent, /*out_packing_rank=*/NULL) ||
          pressure_extent > explicit_pressure_limit ||
          (uses_candidate_ordinals && base % alignment != 0)) {
        continue;
      }
    }
    loom_low_allocation_assignment_t candidate =
        loom_low_allocation_interval_assignment_failure_candidate(
            state, interval, value_ordinal, capacity, base);
    failure.location_base = base;
    failure.location_count = interval->unit_count;

    bool saw_active_conflict = false;
    for (iree_host_size_t i = 0; i < state->active.count; ++i) {
      const uint32_t assignment_index = state->active.assignment_indices[i];
      IREE_ASSERT_LT(assignment_index, state->result.assignment_count);
      const loom_low_allocation_assignment_t* assignment =
          &state->result.assignments[assignment_index];
      if (!loom_low_allocation_active_assignment_conflicts(
              &state->active.live_range_sweep,
              state->context->target->descriptor_set, &state->unit_liveness,
              state->result.assignments, state->result.assignment_count,
              assignment_index, &candidate,
              /*ignored_value_ids=*/NULL,
              /*ignored_value_count=*/0, /*shared_content=*/NULL)) {
        continue;
      }
      saw_active_conflict = true;
      bool can_spill = false;
      IREE_RETURN_IF_ERROR(loom_low_allocation_spill_search_assignment_capacity(
          &search_context, assignment, &can_spill, NULL));
      const bool blocks_assignment =
          !can_spill || (!interval_requires_register &&
                         assignment->end_point <= interval_end);
      if (blocks_assignment ||
          failure.conflict_value_id == LOOM_VALUE_ID_INVALID) {
        loom_low_allocation_interval_assignment_failure_set_conflict(
            state->context, assignment_index, assignment, &failure);
      }
      if (blocks_assignment) {
        failure.blocking_kind =
            LOOM_LOW_ALLOCATION_FAILURE_BLOCKING_ACTIVE_ASSIGNMENT;
        state->context->target_constraints->failure = failure;
        return iree_ok_status();
      }
    }

    if (loom_low_allocation_target_constraints_fixed_storage_conflicts(
            state->context->target_constraints, &state->unit_liveness,
            &candidate,
            /*ignored_value_ids=*/NULL, /*ignored_value_count=*/0) ||
        loom_low_allocation_target_constraints_reserved_range_conflicts(
            state->context->target_constraints,
            capacity->descriptor_reg_class_id, capacity->location_kind, base,
            interval->unit_count) ||
        loom_low_allocation_storage_lease_state_find_conflict(
            state->context->storage_leases,
            state->context->target->descriptor_set, state->context->liveness,
            &candidate, /*ignored_value_ids=*/NULL,
            /*ignored_value_count=*/0,
            LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FORBIDDEN)) {
      failure.blocking_kind =
          LOOM_LOW_ALLOCATION_FAILURE_BLOCKING_LOCATION_CONSTRAINT;
      state->context->target_constraints->failure = failure;
      return iree_ok_status();
    }

    if (!saw_active_conflict) {
      failure.blocking_kind =
          LOOM_LOW_ALLOCATION_FAILURE_BLOCKING_NO_ASSIGNABLE_LOCATION;
      state->context->target_constraints->failure = failure;
      return iree_ok_status();
    }
  }

  failure.blocking_kind =
      LOOM_LOW_ALLOCATION_FAILURE_BLOCKING_NO_ASSIGNABLE_LOCATION;
  state->context->target_constraints->failure = failure;
  return iree_ok_status();
}

static const loom_low_allocation_assignment_t*
loom_low_allocation_interval_assignment_exact_storage_assignment(
    const loom_low_allocation_interval_assignment_state_t* state,
    loom_value_ordinal_t value_ordinal) {
  const loom_low_placement_table_t* placement = state->context->placement;
  if (state->assignment_indices_by_storage_origin == NULL) {
    return NULL;
  }
  const loom_value_ordinal_t origin =
      placement->tied_storage_origins_by_value_ordinal[value_ordinal];
  const uint32_t assignment_index =
      state->assignment_indices_by_storage_origin[origin];
  if (assignment_index == UINT32_MAX) {
    return NULL;
  }
  const loom_low_allocation_assignment_t* assignment =
      &state->result.assignments[assignment_index];
  return loom_low_allocation_assignment_is_register_like(assignment)
             ? assignment
             : NULL;
}

static iree_status_t loom_low_allocation_interval_assignment_consumption_query(
    loom_low_allocation_interval_assignment_state_t* state,
    const loom_region_t* region, loom_consumption_region_query_t** out_query) {
  if (region == state->context->body) {
    loom_consumption_region_query_t* query = &state->function_consumption_query;
    if (query->region != region) {
      loom_consumption_region_query_initialize_with_cfg_graph(
          state->context->module, region, state->context->function_cfg_graph,
          state->context->liveness, state->context->value_domain,
          state->scratch_arena, query);
    }
    *out_query = query;
    return iree_ok_status();
  }
  loom_consumption_region_query_t* query = &state->nested_consumption_query;
  if (query->region != region) {
    loom_consumption_region_query_initialize(state->context->module, region,
                                             state->scratch_arena, query);
  }
  *out_query = query;
  return iree_ok_status();
}

static iree_status_t
loom_low_allocation_interval_assignment_consumption_query_callback(
    void* user_data, const loom_region_t* region,
    loom_consumption_region_query_t** out_query) {
  return loom_low_allocation_interval_assignment_consumption_query(
      (loom_low_allocation_interval_assignment_state_t*)user_data, region,
      out_query);
}

static iree_status_t loom_low_allocation_interval_assignment_record_spill(
    loom_low_allocation_interval_assignment_state_t* state,
    uint32_t assignment_index,
    const loom_low_allocation_class_capacity_t* capacity,
    uint32_t retained_fixed_value_index_plus_one) {
  const loom_low_allocation_assignment_t* assignment =
      &state->result.assignments[assignment_index];
  const loom_value_ordinal_t value_ordinal = loom_local_value_domain_ordinal(
      state->context->value_domain, assignment->value_id);
  const loom_low_allocation_spill_plan_traffic_t* traffic = NULL;
  IREE_RETURN_IF_ERROR(loom_low_allocation_spill_traffic_table_lookup(
      &state->context->spill_analysis->traffic, value_ordinal, &traffic));
  if (!state->spill_decisions) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->scratch_arena, state->interval_count,
        sizeof(*state->spill_decisions), (void**)&state->spill_decisions));
  }
  state->spill_decisions[state->result.spill_count++] =
      (loom_low_allocation_spill_decision_t){
          .assignment_index = assignment_index,
          .budget_units =
              capacity->is_bounded ? capacity->max_units : UINT32_MAX,
      };
  const loom_low_allocation_spill_analysis_t* analysis =
      state->context->spill_analysis;
  const uint64_t cost = loom_low_allocation_spill_plan_traffic_cost(
      traffic, analysis->rematerialization_flags[value_ordinal]);
  if (cost != 0) {
    state->result.spill_traffic_bytes =
        iree_math_saturating_add_u64(state->result.spill_traffic_bytes, cost);
  } else if (traffic->reload_count > 1) {
    // A stable, closed producer can be rebuilt at each whole-value reload.
    // Subtract the single store width for the definition those writes replace.
    state->result.spill_reconstruction_bytes = iree_math_saturating_add_u64(
        state->result.spill_reconstruction_bytes,
        traffic->reload_bytes - traffic->store_bytes);
  }
  if (analysis->exhausted_prefix.unit_count &&
      loom_low_allocation_storage_reg_classes_share(
          state->context->target->descriptor_set,
          assignment->descriptor_reg_class_id,
          analysis->exhausted_prefix.descriptor_reg_class_id)) {
    if (cost != 0) {
      state->result.prefix_memory_spill_units = iree_max(
          state->result.prefix_memory_spill_units, assignment->unit_count);
    }
    state->result.prefix_spills_reconstructible =
        state->result.prefix_memory_spill_units == 0;
  }
  const uint64_t* spill_traffic_exclusive_limit =
      state->context->spill_traffic_exclusive_limit;
  if (spill_traffic_exclusive_limit &&
      state->result.spill_traffic_bytes >= *spill_traffic_exclusive_limit) {
    state->result.reached_spill_traffic_limit = true;
    return iree_ok_status();
  }
  if (retained_fixed_value_index_plus_one != 0) {
    loom_low_allocation_retained_fixed_values_t* retained =
        &state->result.retained_fixed_values;
    if (retained->next_indices_plus_one == NULL) {
      const iree_host_size_t fixed_value_count =
          state->context->target_constraints->fixed_value_count;
      IREE_RETURN_IF_ERROR(
          iree_arena_allocate_array(state->context->arena, fixed_value_count,
                                    sizeof(*retained->next_indices_plus_one),
                                    (void**)&retained->next_indices_plus_one));
      memset(retained->next_indices_plus_one, 0,
             fixed_value_count * sizeof(*retained->next_indices_plus_one));
    }
    if (retained_fixed_value_index_plus_one != retained->last_index_plus_one &&
        retained->next_indices_plus_one[retained_fixed_value_index_plus_one -
                                        1] == 0) {
      if (retained->last_index_plus_one != 0) {
        retained->next_indices_plus_one[retained->last_index_plus_one - 1] =
            retained_fixed_value_index_plus_one;
      } else {
        retained->first_index_plus_one = retained_fixed_value_index_plus_one;
      }
      retained->last_index_plus_one = retained_fixed_value_index_plus_one;
    }
  }
  return iree_ok_status();
}

static iree_status_t
loom_low_allocation_interval_assignment_ensure_private_unit_end_points(
    loom_low_allocation_interval_assignment_state_t* state) {
  const uint32_t* shared_end_points = state->context->unit_liveness->end_points;
  if (state->unit_liveness.end_points != shared_end_points) {
    return iree_ok_status();
  }
  uint32_t* private_end_points = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      state->context->arena, state->unit_liveness.point_count,
      sizeof(*private_end_points), (void**)&private_end_points));
  memcpy(private_end_points, shared_end_points,
         state->unit_liveness.point_count * sizeof(*private_end_points));
  state->unit_liveness.end_points = private_end_points;
  state->result.unit_end_points = private_end_points;
  return iree_ok_status();
}

// A covering spill materializes an aggregate at its definition instead of
// letting later decomposed reads reach through it to an original source. The
// source keeps its register through that definition, then releases the
// observation-only extension of its physical lifetime. The canonical
// unit-liveness analysis remains shared by alternative assignment attempts.
static iree_status_t
loom_low_allocation_interval_assignment_release_materialized_source(
    loom_low_allocation_interval_assignment_state_t* state,
    loom_value_id_t value_id) {
  const loom_value_ordinal_t value_ordinal =
      loom_local_value_domain_ordinal(state->context->value_domain, value_id);
  const uint32_t assignment_index =
      state->result.assignment_indices_by_value_ordinal[value_ordinal];
  IREE_ASSERT_NE(assignment_index, UINT32_MAX);
  loom_low_allocation_assignment_t* assignment =
      &state->result.assignments[assignment_index];
  IREE_ASSERT_NE(state->active.entries[assignment_index].position, UINT32_MAX);
  const loom_liveness_interval_t* interval =
      loom_liveness_interval_for_value_ordinal(state->context->liveness,
                                               value_ordinal);
  IREE_ASSERT(interval);
  const uint32_t semantic_end =
      loom_low_allocation_live_range_interval_storage_end_point(interval);
  IREE_ASSERT_LE(semantic_end, assignment->end_point);

  IREE_RETURN_IF_ERROR(
      loom_low_allocation_interval_assignment_ensure_private_unit_end_points(
          state));
  loom_low_allocation_active_set_remove(
      &state->active, state->result.assignments, state->result.assignment_count,
      assignment_index);
  assignment->end_point = semantic_end;
  for (uint32_t unit = 0; unit < assignment->unit_count; ++unit) {
    const iree_host_size_t point_index =
        (iree_host_size_t)assignment->unit_point_start + unit;
    IREE_ASSERT_LT(point_index, state->unit_liveness.point_count);
    state->unit_liveness.end_points[point_index] =
        iree_min(state->unit_liveness.end_points[point_index], semantic_end);
  }
  loom_low_allocation_write_interference_reset_inference(
      state->unit_liveness.write_interference);
  return iree_ok_status();
}

static iree_status_t
loom_low_allocation_interval_assignment_spill_active_assignment(
    loom_low_allocation_interval_assignment_state_t* state,
    uint32_t assignment_index,
    const loom_low_allocation_class_capacity_t* capacity) {
  loom_low_allocation_assignment_t* assignment =
      &state->result.assignments[assignment_index];
  if (assignment->unit_count > UINT32_MAX - state->next_spill_slot) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "allocation spill slots exceed uint32_t range");
  }
  loom_low_allocation_active_set_remove(
      &state->active, state->result.assignments, state->result.assignment_count,
      assignment_index);
  assignment->location_kind = LOOM_LOW_ALLOCATION_LOCATION_SPILL_SLOT;
  assignment->location_base = state->next_spill_slot;
  assignment->location_count = assignment->unit_count;
  state->next_spill_slot += assignment->unit_count;
  loom_low_allocation_storage_lease_state_record_spill(
      state->context->storage_leases, state->context->target->descriptor_set,
      assignment,
      loom_local_value_domain_ordinal(state->context->value_domain,
                                      assignment->value_id));
  return loom_low_allocation_interval_assignment_record_spill(
      state, assignment_index, capacity,
      /*retained_fixed_value_index_plus_one=*/0);
}

static bool loom_low_allocation_interval_assignment_can_relocate_value(
    const loom_low_allocation_interval_assignment_state_t* state,
    loom_value_ordinal_t value_ordinal,
    const loom_liveness_interval_t* interval, bool protect_storage) {
  const loom_low_placement_table_t* placement = state->context->placement;
  const loom_low_placement_operand_constraints_t* operand_constraints =
      placement->operand_constraints_by_interval != NULL
          ? &placement->operand_constraints_by_interval
                 [interval - state->context->liveness->intervals]
          : NULL;
  // Moving an independently placed value is a pure recoloring. Structural
  // relations and target-selected address windows require group relocation or
  // state replanning and remain spill candidates here.
  return !(
      loom_low_placement_relation_range_for_value_ordinal(placement,
                                                          value_ordinal)
              .count != 0 ||
      loom_low_placement_relation_range_for_source_value_ordinal(placement,
                                                                 value_ordinal)
              .count != 0 ||
      (protect_storage &&
       (loom_low_allocation_target_constraints_fixed_value_for_value_ordinal(
            state->context->target_constraints, value_ordinal) != NULL ||
        (state->context->storage_transport != NULL &&
         state->context->storage_transport
                 ->bindings_by_value_ordinal[value_ordinal] != UINT32_MAX) ||
        loom_low_allocation_storage_lease_state_value_has_records(
            state->context->storage_leases, state->context->liveness,
            interval->value_id))) ||
      (operand_constraints != NULL &&
       operand_constraints->has_target_address_state));
}

// Moves one independently placed active assignment when its complete lifetime
// fits without reducing the current residency tier. Linear locations use the
// inclusive base range; explicit-register callers search the complete domain.
// |protected_assignment|, when present, reserves a not-yet-published location
// for the current interval. Previously published assignments are checked with
// exact sparse lifetimes because changing the assignment in place changes its
// location before as well as after the current allocation point. Future
// intervals observe the relocated active-unit entry.
static iree_status_t
loom_low_allocation_interval_assignment_try_relocate_independent_assignment(
    loom_low_allocation_interval_assignment_state_t* state,
    const loom_low_allocation_search_context_t* search_context,
    uint32_t assignment_index, uint16_t constrained_reg_class_id,
    uint32_t minimum_base, uint32_t maximum_base,
    const loom_low_allocation_assignment_t* protected_assignment,
    bool* out_relocated) {
  *out_relocated = false;
  loom_low_allocation_assignment_t* assignment =
      &state->result.assignments[assignment_index];
  if (!loom_low_allocation_storage_reg_classes_share(
          state->context->target->descriptor_set,
          assignment->descriptor_reg_class_id, constrained_reg_class_id)) {
    return iree_ok_status();
  }
  // Relocation keeps the current frame, unlike spilling and rebuilding it.
  // Its physical lease index cannot move an already published storage key.
  if (loom_low_allocation_storage_lease_state_value_has_records(
          state->context->storage_leases, state->context->liveness,
          assignment->value_id)) {
    return iree_ok_status();
  }

  const loom_value_ordinal_t value_ordinal = loom_local_value_domain_ordinal(
      state->context->value_domain, assignment->value_id);
  const loom_liveness_interval_t* interval =
      loom_liveness_interval_for_value_ordinal(state->context->liveness,
                                               value_ordinal);
  const loom_low_placement_table_t* placement = state->context->placement;
  loom_low_allocation_class_capacity_t capacity = {0};
  IREE_RETURN_IF_ERROR(loom_low_allocation_target_constraints_interval_capacity(
      state->context->target_constraints, state->context->liveness, placement,
      interval, &capacity));
  const loom_low_reg_class_t* reg_class =
      &state->context->target->descriptor_set
           ->reg_classes[assignment->descriptor_reg_class_id];
  const bool uses_explicit_physical_registers =
      loom_low_reg_class_uses_explicit_physical_registers(reg_class);
  if (!capacity.is_bounded || capacity.max_units <= minimum_base ||
      assignment->location_kind != capacity.location_kind ||
      assignment->location_count > capacity.max_units) {
    return iree_ok_status();
  }

  if (!loom_low_allocation_interval_assignment_can_relocate_value(
          state, value_ordinal, interval, protected_assignment != NULL)) {
    return iree_ok_status();
  }

  const uint32_t alignment = loom_low_allocation_live_range_interval_alignment(
      state->context->target->descriptor_set, state->context->liveness,
      placement->operand_constraints_by_interval, interval);
  uint32_t base = 0;
  if (!loom_low_allocation_interval_assignment_align_up_u32(minimum_base,
                                                            alignment, &base)) {
    return iree_ok_status();
  }
  const uint32_t current_residency_tier =
      loom_low_allocation_search_assignment_residency_tier(search_context,
                                                           assignment);
  loom_low_allocation_write_assignment_map_t write_assignments = {0};
  loom_low_allocation_storage_origin_t write_origin =
      LOOM_LOW_ALLOCATION_STORAGE_ORIGIN_INVALID;
  if (state->unit_liveness.write_interference != NULL) {
    write_assignments = loom_low_allocation_write_assignment_map_from_value_map(
        &state->result.assignment_map);
    write_origin =
        loom_low_allocation_write_interference_storage_origin_for_value_ordinal(
            state->unit_liveness.write_interference, value_ordinal);
  }
  loom_low_allocation_preference_query_t relocation_preferences = {0};
  uint32_t current_preference_penalty = 0;
  if (protected_assignment != NULL) {
    relocation_preferences = loom_low_allocation_preference_prepare(
        state->context->preferences, state->context->placement,
        &state->result.assignment_map, state->context->target_constraints,
        value_ordinal, LOOM_VALUE_ORDINAL_INVALID,
        &state->preference_workspace);
    current_preference_penalty = loom_low_allocation_preference_penalty(
        state->context->target->descriptor_set, &relocation_preferences,
        assignment, NULL);
  }
  const uint32_t last_base =
      iree_min(capacity.max_units - assignment->location_count, maximum_base);
  if (!uses_explicit_physical_registers && base > last_base) {
    return iree_ok_status();
  }
  bool collected_history = false;
  iree_host_size_t relocation_assignment_count = 0;
  const uint64_t candidate_count =
      uses_explicit_physical_registers
          ? loom_low_allocation_storage_explicit_location_candidate_count(
                state->context->target->descriptor_set,
                assignment->descriptor_reg_class_id, assignment->location_count)
          : ((uint64_t)last_base - base) / alignment + 1u;
  const uint32_t first_base = base;
  for (uint64_t i = 0; i < candidate_count; ++i) {
    base = first_base + (uint32_t)(i * alignment);
    if (uses_explicit_physical_registers) {
      uint32_t pressure_extent = 0;
      if (!loom_low_allocation_storage_explicit_location_candidate(
              state->context->target->descriptor_set,
              assignment->descriptor_reg_class_id, assignment->location_count,
              (uint32_t)i, &base, /*out_first_candidate_ordinal=*/NULL,
              &pressure_extent, /*out_packing_rank=*/NULL) ||
          pressure_extent > capacity.max_units ||
          (loom_low_reg_class_uses_contiguous_physical_register_candidates(
               reg_class) &&
           base % alignment != 0)) {
        continue;
      }
    }
    loom_low_allocation_assignment_t candidate = *assignment;
    candidate.location_base = base;
    // The active index can reject interference in the remaining lifetime.
    // Surviving locations still need the complete history, including expired
    // inputs, because recoloring changes the assignment from its beginning.
    loom_low_allocation_assignment_t remaining_candidate = candidate;
    remaining_candidate.start_point =
        iree_max(candidate.start_point, state->active.live_range_sweep.point);
    bool conflicts =
        base == assignment->location_base ||
        loom_low_allocation_active_set_conflicts(
            &state->active, state->context->target->descriptor_set,
            &state->unit_liveness, state->result.assignments,
            state->result.assignment_count, &remaining_candidate,
            &assignment->value_id, 1, /*shared_content=*/NULL) ||
        loom_low_allocation_search_assignment_residency_tier(
            search_context, &candidate) < current_residency_tier ||
        (protected_assignment != NULL &&
         (loom_low_allocation_preference_penalty(
              state->context->target->descriptor_set, &relocation_preferences,
              &candidate, NULL) > current_preference_penalty ||
          loom_low_allocation_live_range_assignments_conflict(
              state->context->target->descriptor_set,
              state->unit_liveness.storage_segments.entries,
              state->unit_liveness.start_points,
              state->unit_liveness.end_points, state->unit_liveness.point_count,
              &candidate, protected_assignment, /*shared_content=*/NULL))) ||
        (state->unit_liveness.write_interference != NULL &&
         loom_low_allocation_write_interference_conflicting_read(
             state->unit_liveness.write_interference, &write_assignments,
             state->unit_liveness.end_points, write_origin,
             &candidate) != LOOM_LOW_ALLOCATION_STORAGE_ORIGIN_INVALID) ||
        loom_low_allocation_target_constraints_fixed_storage_conflicts(
            state->context->target_constraints, &state->unit_liveness,
            &candidate,
            /*ignored_value_ids=*/NULL, /*ignored_value_count=*/0) ||
        loom_low_allocation_target_constraints_reserved_range_conflicts(
            state->context->target_constraints,
            candidate.descriptor_reg_class_id, candidate.location_kind,
            candidate.location_base, candidate.location_count) ||
        loom_low_allocation_storage_lease_state_find_conflict(
            state->context->storage_leases,
            state->context->target->descriptor_set, state->context->liveness,
            &candidate, /*ignored_value_ids=*/NULL,
            /*ignored_value_count=*/0,
            LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FORBIDDEN);
    if (conflicts) {
      continue;
    }
    if (!collected_history) {
      if (state->relocation_assignment_indices == NULL) {
        IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
            state->scratch_arena, state->interval_count,
            sizeof(*state->relocation_assignment_indices),
            (void**)&state->relocation_assignment_indices));
      }
      // Location-independent exclusions remain valid for every trial base.
      for (iree_host_size_t i = 0; i < state->result.assignment_count; ++i) {
        const loom_low_allocation_assignment_t* existing =
            &state->result.assignments[i];
        if (i != assignment_index &&
            loom_low_allocation_assignment_is_register_like(existing) &&
            assignment->start_point < existing->end_point &&
            existing->start_point < assignment->end_point &&
            loom_low_allocation_storage_assignment_classes_share(
                state->context->target->descriptor_set, assignment, existing)) {
          state->relocation_assignment_indices[relocation_assignment_count++] =
              (uint32_t)i;
        }
      }
      collected_history = true;
    }
    for (iree_host_size_t i = 0; !conflicts && i < relocation_assignment_count;
         ++i) {
      conflicts = loom_low_allocation_live_range_assignments_conflict(
          state->context->target->descriptor_set,
          state->unit_liveness.storage_segments.entries,
          state->unit_liveness.start_points, state->unit_liveness.end_points,
          state->unit_liveness.point_count, &candidate,
          &state->result.assignments[state->relocation_assignment_indices[i]],
          /*shared_content=*/NULL);
    }
    if (!conflicts) {
      loom_low_allocation_active_unit_index_remove_assignment(
          &state->active.units, state->result.assignments,
          state->result.assignment_count, assignment_index);
      assignment->location_base = base;
      loom_low_allocation_active_unit_index_insert_assignment(
          &state->active.units, state->context->target->descriptor_set,
          state->result.assignments, state->result.assignment_count,
          assignment_index);
      loom_low_allocation_write_interference_reset_inference(
          state->unit_liveness.write_interference);
      loom_low_allocation_target_constraints_record_location_extent(
          state->context->target_constraints,
          assignment->descriptor_reg_class_id, assignment->location_kind,
          assignment->location_base, assignment->location_count);
      *out_relocated = true;
      return iree_ok_status();
    }
  }
  return iree_ok_status();
}

static loom_low_allocation_assignment_t
loom_low_allocation_interval_assignment_prepare_assignment(
    const loom_low_allocation_interval_assignment_state_t* state,
    const loom_low_allocation_assignment_t* assignment,
    loom_value_ordinal_t value_ordinal) {
  loom_low_allocation_assignment_t stored_assignment = *assignment;
  const loom_liveness_interval_t* interval =
      loom_liveness_interval_for_value_ordinal(state->context->liveness,
                                               value_ordinal);
  IREE_ASSERT_ARGUMENT(interval);
  stored_assignment.flags |=
      loom_low_allocation_interval_assignment_flags_for_interval(
          state, interval, value_ordinal);
  if (stored_assignment.start_point ==
      state->unit_liveness.values[value_ordinal].acquisition_start_point) {
    stored_assignment.liveness_segments =
        loom_low_allocation_unit_liveness_storage_segment_range_for_value_ordinal(
            &state->unit_liveness, state->context->liveness, value_ordinal);
  } else {
    // Optional storage reserved beyond the canonical component lifetime is not
    // represented by its sparse segments. Keep the range empty so conflicts
    // use the conservative linear storage lifetime.
    stored_assignment.liveness_segments = (loom_liveness_segment_range_t){0};
  }
  stored_assignment.unit_point_start =
      loom_low_allocation_interval_assignment_unit_point_start_for_value_ordinal(
          state, value_ordinal);
  stored_assignment.end_point =
      loom_low_allocation_live_range_assignment_max_unit_end_point(
          state->unit_liveness.end_points, state->unit_liveness.point_count,
          &stored_assignment);
  return stored_assignment;
}

// Scalar candidates within one explicit class are disjoint. If each candidate
// is occupied or reserved at this point, a live scalar input cannot move within
// that class. Sparse inputs must reserve storage here before using this proof.
static bool loom_low_allocation_interval_assignment_entry_class_is_full(
    loom_low_allocation_interval_assignment_state_t* state,
    uint32_t assignment_index, iree_bitmap_t full_classes) {
  const loom_low_allocation_assignment_t* input =
      &state->result.assignments[assignment_index];
  const loom_low_descriptor_set_t* descriptors =
      state->context->target->descriptor_set;
  if (input->location_count != 1 ||
      !loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          descriptors, input)) {
    return false;
  }
  // A zero-unit reservation uses its continuous endpoints without an SSA
  // lifetime row, as fixed storage reservations do.
  loom_low_allocation_assignment_t point = {
      .value_id = LOOM_VALUE_ID_INVALID,
      .descriptor_reg_class_id = input->descriptor_reg_class_id,
      .start_point = state->active.live_range_sweep.point,
      .end_point = state->active.live_range_sweep.point + 1,
      .location_kind = input->location_kind,
      .location_base = input->location_base,
      .location_count = 1,
  };
  if (!loom_low_allocation_active_assignment_conflicts(
          &state->active.live_range_sweep, descriptors, &state->unit_liveness,
          state->result.assignments, state->result.assignment_count,
          assignment_index, &point, NULL, 0, /*shared_content=*/NULL)) {
    return false;
  }
  if (iree_bitmap_test(full_classes, input->descriptor_reg_class_id)) {
    return true;
  }
  const uint32_t candidate_count =
      loom_low_allocation_storage_explicit_location_candidate_count(
          descriptors, input->descriptor_reg_class_id, 1);
  for (uint32_t i = 0; i < candidate_count; ++i) {
    loom_low_allocation_storage_explicit_location_candidate(
        descriptors, input->descriptor_reg_class_id, 1, i, &point.location_base,
        NULL, NULL, NULL);
    if (!loom_low_allocation_target_constraints_reserved_range_conflicts(
            state->context->target_constraints, point.descriptor_reg_class_id,
            point.location_kind, point.location_base, 1) &&
        !loom_low_allocation_active_set_conflicts(
            &state->active, descriptors, &state->unit_liveness,
            state->result.assignments, state->result.assignment_count, &point,
            NULL, 0, /*shared_content=*/NULL)) {
      return false;
    }
  }
  iree_bitmap_set(full_classes, input->descriptor_reg_class_id);
  return true;
}

// Incoming ABI locations are movable preferences. When one independent input
// fragments an otherwise legal span, recolor it before committing a spill.
// The relocation owner checks its complete lifetime; entry transport is built
// only after the final assignments, so this introduces no in-body copy.
IREE_ATTRIBUTE_NOINLINE static iree_status_t
loom_low_allocation_interval_assignment_try_relocate_entry_blocker(
    loom_low_allocation_interval_assignment_state_t* state,
    loom_low_allocation_search_context_t* search_context,
    const loom_low_allocation_interval_order_entry_t* entry,
    loom_value_ordinal_t value_ordinal,
    const loom_low_allocation_class_capacity_t* capacity,
    uint32_t* out_location_base, bool* out_relocated) {
  *out_relocated = false;
  const loom_low_allocation_interval_assignment_context_t* context =
      state->context;
  const loom_low_descriptor_set_t* descriptors =
      context->target->descriptor_set;
  const loom_liveness_interval_t* interval = entry->interval;
  const loom_low_reg_class_t* reg_class =
      &descriptors->reg_classes[capacity->descriptor_reg_class_id];
  const bool uses_explicit_physical_registers =
      loom_low_reg_class_uses_explicit_physical_registers(reg_class);
  if (interval->unit_count > capacity->max_units) {
    return iree_ok_status();
  }
  const uint32_t alignment = loom_low_allocation_live_range_interval_alignment(
      descriptors, context->liveness,
      context->placement->operand_constraints_by_interval, interval);
  const uint64_t candidate_count =
      uses_explicit_physical_registers
          ? loom_low_allocation_storage_explicit_location_candidate_count(
                descriptors, capacity->descriptor_reg_class_id,
                interval->unit_count)
          : (uint64_t)(capacity->max_units - interval->unit_count) / alignment +
                1u;
  loom_low_allocation_assignment_t requested = {
      .value_id = interval->value_id,
      .descriptor_reg_class_id = capacity->descriptor_reg_class_id,
      .start_point = entry->acquisition_start_point,
      .end_point =
          loom_low_allocation_live_range_interval_storage_end_point(interval),
      .unit_count = interval->unit_count,
      .location_kind = capacity->location_kind,
      .location_count = interval->unit_count,
  };
  requested = loom_low_allocation_interval_assignment_prepare_assignment(
      state, &requested, value_ordinal);
  const iree_host_size_t class_word_count =
      iree_bitmap_calculate_words(descriptors->reg_class_count);
  if (state->full_entry_class_words == NULL) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->scratch_arena, class_word_count, sizeof(uint64_t),
        (void**)&state->full_entry_class_words));
  }
  memset(state->full_entry_class_words, 0, class_word_count * sizeof(uint64_t));
  const iree_bitmap_t full_classes = {
      .bit_count = descriptors->reg_class_count,
      .words = state->full_entry_class_words,
  };
  for (iree_host_size_t ordinal = 0; ordinal < context->entry_location_count;
       ++ordinal) {
    const uint32_t assignment_index =
        state->result.assignment_indices_by_value_ordinal[ordinal];
    if (context->entry_locations[ordinal].location_kind ==
            LOOM_LOW_ALLOCATION_LOCATION_UNASSIGNED ||
        assignment_index == UINT32_MAX) {
      continue;
    }
    const loom_low_allocation_assignment_t* blocker =
        &state->result.assignments[assignment_index];
    const loom_low_allocation_abi_location_t* incoming =
        &context->entry_locations[ordinal];
    // Immediately spilled inputs never enter the active set. Match the
    // incoming register before reading its initialized membership record.
    if (blocker->descriptor_reg_class_id != incoming->descriptor_reg_class_id ||
        blocker->location_kind != incoming->location_kind ||
        blocker->location_base != incoming->location_base ||
        state->active.entries[assignment_index].position == UINT32_MAX) {
      continue;
    }
    if (!loom_low_allocation_interval_assignment_can_relocate_value(
            state, (loom_value_ordinal_t)ordinal,
            loom_liveness_interval_for_value_ordinal(
                context->liveness, (loom_value_ordinal_t)ordinal),
            /*protect_storage=*/true)) {
      continue;
    }
    if (loom_low_allocation_interval_assignment_entry_class_is_full(
            state, assignment_index, full_classes)) {
      continue;
    }
    for (uint64_t i = 0; i < candidate_count; ++i) {
      requested.location_base = (uint32_t)(i * alignment);
      if (uses_explicit_physical_registers) {
        uint32_t pressure_extent = 0;
        if (!loom_low_allocation_storage_explicit_location_candidate(
                descriptors, capacity->descriptor_reg_class_id,
                interval->unit_count, (uint32_t)i, &requested.location_base,
                /*out_first_candidate_ordinal=*/NULL, &pressure_extent,
                /*out_packing_rank=*/NULL) ||
            pressure_extent > capacity->max_units ||
            (loom_low_reg_class_uses_contiguous_physical_register_candidates(
                 reg_class) &&
             requested.location_base % alignment != 0)) {
          continue;
        }
      }
      if (!loom_low_allocation_active_assignment_conflicts(
              &state->active.live_range_sweep, descriptors,
              &state->unit_liveness, state->result.assignments,
              state->result.assignment_count, assignment_index, &requested,
              NULL, 0, /*shared_content=*/NULL) ||
          loom_low_allocation_search_assignment_conflicts(
              search_context, &requested, /*check_active_assignments=*/true,
              &blocker->value_id, 1, NULL, 0,
              LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FORBIDDEN,
              /*shared_content=*/NULL)) {
        continue;
      }
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_interval_assignment_try_relocate_independent_assignment(
              state, search_context, assignment_index,
              capacity->descriptor_reg_class_id, /*minimum_base=*/0,
              /*maximum_base=*/UINT32_MAX, &requested, out_relocated));
      if (*out_relocated) {
        *out_location_base = requested.location_base;
        return iree_ok_status();
      }
    }
  }
  return iree_ok_status();
}

// Required storage cannot be spilled again, but an independent assignment can
// move within its legal bank. Free one constrained location before searching
// for spillable victims. Both classes use the same linear storage coordinates;
// explicit physical-register domains retain their own placement machinery.
static iree_status_t
loom_low_allocation_interval_assignment_try_relocate_required_blocker(
    loom_low_allocation_interval_assignment_state_t* state,
    loom_low_allocation_search_context_t* search_context,
    const loom_low_allocation_interval_order_entry_t* entry,
    loom_value_ordinal_t value_ordinal,
    const loom_low_allocation_class_capacity_t* capacity,
    uint32_t* out_location_base, bool* out_relocated) {
  *out_relocated = false;
  const loom_low_descriptor_set_t* descriptors =
      state->context->target->descriptor_set;
  const loom_low_reg_class_t* requested_reg_class =
      &descriptors->reg_classes[capacity->descriptor_reg_class_id];
  const bool uses_explicit_physical_registers =
      loom_low_reg_class_uses_explicit_physical_registers(requested_reg_class);
  if (uses_explicit_physical_registers) {
    IREE_RETURN_IF_ERROR(loom_low_allocation_ordinal_recolor_try(
        state->context->value_domain, state->context->storage_transport,
        search_context, &state->result.assignment_map,
        state->result.assignments, state->scratch_arena, entry->interval,
        value_ordinal, capacity, out_location_base, out_relocated));
    if (*out_relocated) {
      return iree_ok_status();
    }
  }
  const loom_liveness_interval_t* interval = entry->interval;
  const uint32_t alignment = loom_low_allocation_live_range_interval_alignment(
      descriptors, state->context->liveness,
      state->context->placement->operand_constraints_by_interval, interval);
  for (iree_host_size_t i = 0; i < state->active.count; ++i) {
    const uint32_t assignment_index = state->active.assignment_indices[i];
    const loom_low_allocation_assignment_t* active =
        &state->result.assignments[assignment_index];
    const loom_low_reg_class_t* active_class =
        &descriptors->reg_classes[active->descriptor_reg_class_id];
    if ((!iree_any_bit_set(
             active->flags,
             LOOM_LOW_ALLOCATION_ASSIGNMENT_FLAG_REQUIRES_REGISTER) &&
         !loom_low_allocation_requires_register_class(
             state->context->target_constraints, active_class)) ||
        !loom_low_allocation_storage_reg_classes_share(
            descriptors, active->descriptor_reg_class_id,
            capacity->descriptor_reg_class_id)) {
      continue;
    }
    const uint32_t candidate_base = active->location_base;
    if (uses_explicit_physical_registers) {
      uint32_t pressure_extent = 0;
      if (!loom_low_allocation_storage_explicit_physical_location(
              descriptors, capacity->descriptor_reg_class_id, candidate_base,
              interval->unit_count,
              /*out_first_candidate_ordinal=*/NULL, &pressure_extent) ||
          pressure_extent > capacity->max_units) {
        continue;
      }
    } else if (candidate_base >= capacity->max_units ||
               candidate_base % alignment != 0 ||
               interval->unit_count > capacity->max_units - candidate_base) {
      continue;
    }
    const loom_value_id_t ignored_value = active->value_id;
    // The old location must become legal by moving this one owner. Check this
    // before mutating any assignment, including fixed and leased reservations.
    if (loom_low_allocation_search_location_conflicts(
            search_context, interval, capacity->descriptor_reg_class_id,
            capacity->location_kind, candidate_base, interval->unit_count,
            &ignored_value, 1, NULL, 0,
            LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FORBIDDEN,
            /*shared_content=*/NULL)) {
      continue;
    }
    const loom_low_allocation_assignment_t requested_assignment = {
        .value_id = interval->value_id,
        .descriptor_reg_class_id = capacity->descriptor_reg_class_id,
        .start_point = entry->acquisition_start_point,
        .end_point =
            loom_low_allocation_live_range_interval_storage_end_point(interval),
        .unit_count = interval->unit_count,
        .location_kind = capacity->location_kind,
        .location_base = candidate_base,
        .location_count = interval->unit_count,
    };
    const loom_low_allocation_assignment_t protected_assignment =
        loom_low_allocation_interval_assignment_prepare_assignment(
            state, &requested_assignment, value_ordinal);
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_interval_assignment_try_relocate_independent_assignment(
            state, search_context, assignment_index,
            capacity->descriptor_reg_class_id,
            uses_explicit_physical_registers ? 0 : capacity->max_units,
            UINT32_MAX, &protected_assignment, out_relocated));
    if (*out_relocated) {
      *out_location_base = candidate_base;
      return iree_ok_status();
    }
  }
  return iree_ok_status();
}

static bool loom_low_allocation_interval_assignment_replays_location(
    const loom_low_allocation_interval_assignment_state_t* state,
    const loom_low_allocation_assignment_t* assignment,
    loom_value_ordinal_t value_ordinal) {
  if (state->context->search_strategy !=
      LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_RETAINED_LOCATIONS) {
    return true;
  }
  IREE_ASSERT_ARGUMENT(state->context->retained_assignments_by_value_ordinal);
  const loom_low_allocation_assignment_t* retained =
      state->context->retained_assignments_by_value_ordinal[value_ordinal];
  return retained != NULL && assignment->unit_count == retained->unit_count &&
         loom_low_allocation_assignment_location_range_equal(assignment,
                                                             retained);
}

// Publishes one value's assignment and attached lease records. Exact-storage
// aliases inherit an existing physical reservation; only fresh acquisitions
// release conflicting leases before reaching this common owner.
static uint32_t loom_low_allocation_interval_assignment_publish_assignment(
    loom_low_allocation_interval_assignment_state_t* state,
    const loom_low_allocation_assignment_t* assignment,
    loom_value_ordinal_t value_ordinal,
    loom_low_register_requirement_t spill_requirement) {
  // Every allocatable interval publishes exactly once into fixed-capacity
  // result storage. Violating either invariant would corrupt the arena tail.
  IREE_ASSERT_LT(state->result.assignment_count, state->interval_count);
  IREE_ASSERT_EQ(
      state->result.assignment_indices_by_value_ordinal[value_ordinal],
      UINT32_MAX);
  if (!loom_low_allocation_interval_assignment_replays_location(
          state, assignment, value_ordinal)) {
    state->result.retained_location_replay_failed = true;
  }
  const uint32_t assignment_index = (uint32_t)state->result.assignment_count;
  state->result.assignments[state->result.assignment_count++] = *assignment;
  if (spill_requirement != LOOM_LOW_REGISTER_REQUIREMENT_NONE ||
      loom_low_allocation_is_spill_traffic(state->context, assignment->value_id,
                                           spill_requirement)) {
    state->result.assignments[assignment_index].flags |=
        LOOM_LOW_ALLOCATION_ASSIGNMENT_FLAG_REQUIRES_REGISTER;
  }
  state->result.assignment_map.assignment_count =
      state->result.assignment_count;
  state->result.assignment_indices_by_value_ordinal[value_ordinal] =
      assignment_index;
  if (state->branch_sources.relation_indices != NULL) {
    const loom_low_placement_table_t* placement = state->context->placement;
    const loom_low_placement_relation_range_t sources =
        placement->ranges_by_source_ordinal[value_ordinal];
    for (uint32_t i = 0; i < sources.count; ++i) {
      const uint32_t relation_index =
          placement->relation_indices_by_source_ordinal[sources.start + i];
      const loom_low_placement_relation_t* relation =
          &placement->relations[relation_index];
      if (relation->cause != LOOM_LOW_PLACEMENT_CAUSE_LOW_BRANCH) {
        continue;
      }
      const loom_low_placement_relation_range_t incoming =
          placement->ranges_by_result_ordinal[relation->result_ordinal];
      if (incoming.count <= 2) {
        continue;
      }
      const uint32_t position =
          state->branch_sources.counts_by_result[relation->result_ordinal]++;
      state->branch_sources.relation_indices[incoming.start + position] =
          relation_index;
    }
  }
  if (state->assignment_indices_by_storage_origin != NULL &&
      loom_low_allocation_assignment_is_register_like(assignment)) {
    const loom_value_ordinal_t origin =
        state->context->placement
            ->tied_storage_origins_by_value_ordinal[value_ordinal];
    uint32_t* representative =
        &state->assignment_indices_by_storage_origin[origin];
    if (*representative == UINT32_MAX ||
        !loom_low_allocation_assignment_is_register_like(
            &state->result.assignments[*representative])) {
      *representative = assignment_index;
    }
  }
  if (state->unit_liveness.write_interference != NULL) {
    const loom_low_allocation_storage_origin_t origin =
        loom_low_allocation_write_interference_storage_origin_for_value_ordinal(
            state->unit_liveness.write_interference, value_ordinal);
    loom_low_allocation_write_interference_note_assignment(
        state->unit_liveness.write_interference, origin, assignment);
  }
  loom_low_allocation_target_constraints_record_location_extent(
      state->context->target_constraints, assignment->descriptor_reg_class_id,
      assignment->location_kind, assignment->location_base,
      assignment->location_count);
  loom_low_allocation_storage_lease_state_record_assignment(
      state->context->storage_leases, state->context->target->descriptor_set,
      state->context->liveness, state->result.assignments, assignment_index,
      value_ordinal);
  // Spill slots are unique, monotonically assigned storage. They cannot
  // conflict with register candidates and need no active-set membership.
  if (loom_low_allocation_assignment_is_register_like(assignment)) {
    loom_low_allocation_active_set_insert(
        &state->active, state->context->target->descriptor_set,
        state->result.assignments, state->result.assignment_count,
        assignment_index);
  }
  return assignment_index;
}

static iree_status_t loom_low_allocation_interval_assignment_append_assignment(
    loom_low_allocation_interval_assignment_state_t* state,
    const loom_low_allocation_assignment_t* assignment,
    loom_low_register_requirement_t spill_requirement,
    const loom_value_id_t* ignored_storage_lease_value_ids,
    uint16_t ignored_storage_lease_value_count,
    uint32_t* out_assignment_index) {
  const loom_value_ordinal_t value_ordinal = loom_local_value_domain_ordinal(
      state->context->value_domain, assignment->value_id);
  const loom_low_allocation_assignment_t stored_assignment =
      loom_low_allocation_interval_assignment_prepare_assignment(
          state, assignment, value_ordinal);
  // Fixed locations are validated when resolved; search and coalescing only
  // select locations within the resolved capacity. Acquiring that selection
  // records completion actions without repeating input-boundary checks.
  IREE_RETURN_IF_ERROR(
      loom_low_allocation_storage_lease_state_record_release_actions(
          state->context->storage_leases,
          state->context->target->descriptor_set, state->context->liveness,
          &stored_assignment, ignored_storage_lease_value_ids,
          ignored_storage_lease_value_count));
  const uint32_t assignment_index =
      loom_low_allocation_interval_assignment_publish_assignment(
          state, &stored_assignment, value_ordinal, spill_requirement);
  if (out_assignment_index) {
    *out_assignment_index = assignment_index;
  }
  return iree_ok_status();
}

static iree_status_t
loom_low_allocation_interval_assignment_append_assignment_callback(
    void* user_data, const loom_low_allocation_assignment_t* assignment,
    const loom_value_id_t* ignored_storage_lease_value_ids,
    uint16_t ignored_storage_lease_value_count) {
  loom_low_allocation_interval_assignment_state_t* state =
      (loom_low_allocation_interval_assignment_state_t*)user_data;
  const loom_low_register_requirement_t spill_requirement =
      loom_low_register_requirements_get(
          state->context->register_requirements,
          loom_local_value_domain_ordinal(state->context->value_domain,
                                          assignment->value_id));
  return loom_low_allocation_interval_assignment_append_assignment(
      state, assignment, spill_requirement, ignored_storage_lease_value_ids,
      ignored_storage_lease_value_count,
      /*out_assignment_index=*/NULL);
}

// Entry coordinates are the natural storage roots for values supplied by the
// invocation ABI. Claim an available coordinate before structural coalescing
// chooses storage for one of its consumers. Later values can then coalesce
// around the published root, while clobbers and interference still make the
// preference movable and produce entry transport when required.
static iree_status_t
loom_low_allocation_interval_assignment_assign_entry_interval(
    loom_low_allocation_interval_assignment_state_t* state,
    const loom_low_allocation_interval_order_entry_t* order_entry,
    loom_value_ordinal_t value_ordinal, bool* out_assigned) {
  *out_assigned = false;
  const loom_low_allocation_interval_assignment_context_t* context =
      state->context;
  if (value_ordinal >= context->entry_location_count ||
      context->entry_locations[value_ordinal].location_kind ==
          LOOM_LOW_ALLOCATION_LOCATION_UNASSIGNED ||
      loom_low_allocation_interval_assignment_repairs_fragmentation(
          context, order_entry->interval->value_class.register_class_id) ||
      loom_low_allocation_target_constraints_fixed_value_for_value_ordinal(
          context->target_constraints, value_ordinal) != NULL) {
    return iree_ok_status();
  }

  loom_low_allocation_class_capacity_t capacity = {0};
  IREE_RETURN_IF_ERROR(loom_low_allocation_target_constraints_interval_capacity(
      context->target_constraints, context->liveness, context->placement,
      order_entry->interval, &capacity));
  loom_low_allocation_search_context_t search_context =
      loom_low_allocation_interval_assignment_search_context(state);
  uint32_t location_base = 0;
  if (!loom_low_allocation_interval_assignment_find_entry_location(
          state, &search_context, order_entry->interval, value_ordinal,
          &capacity, &location_base)) {
    return iree_ok_status();
  }

  const loom_low_allocation_assignment_t assignment = {
      .value_id = order_entry->interval->value_id,
      .descriptor_reg_class_id = capacity.descriptor_reg_class_id,
      .start_point = order_entry->acquisition_start_point,
      .end_point = loom_low_allocation_live_range_interval_storage_end_point(
          order_entry->interval),
      .unit_count = order_entry->interval->unit_count,
      .location_kind = capacity.location_kind,
      .location_base = location_base,
      .location_count = order_entry->interval->unit_count,
  };
  IREE_RETURN_IF_ERROR(
      loom_low_allocation_interval_assignment_append_assignment(
          state, &assignment,
          loom_low_register_requirements_get(context->register_requirements,
                                             value_ordinal),
          /*ignored_storage_lease_value_ids=*/NULL,
          /*ignored_storage_lease_value_count=*/0,
          /*out_assignment_index=*/NULL));
  *out_assigned = true;
  return iree_ok_status();
}

// Relocates the sole single-use independent assignment blocking a single-use
// concat source's retained result slice. The blocker stays within the physical
// extent ordinary allocation would require for the source and does not regress
// its current preference score.
static iree_status_t
loom_low_allocation_interval_assignment_try_relocate_blocker_callback(
    void* user_data, const loom_liveness_interval_t* interval,
    const loom_low_allocation_assignment_t* requested_assignment,
    const loom_value_id_t* ignored_value_ids, uint16_t ignored_value_count,
    const loom_value_id_t* ignored_storage_lease_value_ids,
    uint16_t ignored_storage_lease_value_count, bool* out_relocated) {
  *out_relocated = false;
  loom_low_allocation_interval_assignment_state_t* state =
      (loom_low_allocation_interval_assignment_state_t*)user_data;
  const loom_value_t* requested_value =
      loom_module_value(state->context->module, requested_assignment->value_id);
  if (requested_value->use_count != 1 || ignored_value_count > 1) {
    return iree_ok_status();
  }
  const loom_value_ordinal_t value_ordinal = loom_local_value_domain_ordinal(
      state->context->value_domain, requested_assignment->value_id);
  const loom_low_allocation_assignment_t protected_assignment =
      loom_low_allocation_interval_assignment_prepare_assignment(
          state, requested_assignment, value_ordinal);

  uint32_t conflict_assignment_index = UINT32_MAX;
  for (iree_host_size_t i = 0; i < state->active.count; ++i) {
    const uint32_t assignment_index = state->active.assignment_indices[i];
    if (!loom_low_allocation_active_assignment_conflicts(
            &state->active.live_range_sweep,
            state->context->target->descriptor_set, &state->unit_liveness,
            state->result.assignments, state->result.assignment_count,
            assignment_index, &protected_assignment, ignored_value_ids,
            ignored_value_count, /*shared_content=*/NULL)) {
      continue;
    }
    // Relocating several independent values needs a joint placement decision.
    // Keep this local repair transactional by handling only one blocker.
    if (conflict_assignment_index != UINT32_MAX) {
      return iree_ok_status();
    }
    conflict_assignment_index = assignment_index;
  }
  if (conflict_assignment_index == UINT32_MAX) {
    return iree_ok_status();
  }

  const loom_low_allocation_assignment_t* conflict_assignment =
      &state->result.assignments[conflict_assignment_index];
  const loom_value_t* conflict_value =
      loom_module_value(state->context->module, conflict_assignment->value_id);
  if (loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          state->context->target->descriptor_set, conflict_assignment) ||
      conflict_value->use_count != 1 ||
      conflict_assignment->descriptor_reg_class_id !=
          requested_assignment->descriptor_reg_class_id ||
      conflict_assignment->location_kind !=
          requested_assignment->location_kind ||
      conflict_assignment->location_count !=
          requested_assignment->location_count) {
    return iree_ok_status();
  }
  // Prove that removing this one active value makes the requested location
  // legal before mutating its published assignment.
  loom_value_id_t ignored_with_conflict[2];
  if (ignored_value_count != 0) {
    ignored_with_conflict[0] = ignored_value_ids[0];
  }
  ignored_with_conflict[ignored_value_count] = conflict_assignment->value_id;
  loom_low_allocation_search_context_t search_context =
      loom_low_allocation_interval_assignment_search_context(state);
  if (loom_low_allocation_search_location_conflicts(
          &search_context, interval,
          requested_assignment->descriptor_reg_class_id,
          requested_assignment->location_kind,
          requested_assignment->location_base,
          requested_assignment->location_count, ignored_with_conflict,
          ignored_value_count + 1, ignored_storage_lease_value_ids,
          ignored_storage_lease_value_count,
          LOOM_LOW_ALLOCATION_STORAGE_RELEASE_ALLOWED,
          /*shared_content=*/NULL)) {
    return iree_ok_status();
  }

  loom_low_allocation_class_capacity_t capacity = {0};
  IREE_RETURN_IF_ERROR(loom_low_allocation_target_constraints_interval_capacity(
      state->context->target_constraints, state->context->liveness,
      state->context->placement, interval, &capacity));
  uint32_t fallback_location_base = 0;
  if (!loom_low_allocation_search_find_free_location(
          &search_context, interval, capacity, &fallback_location_base)) {
    return iree_ok_status();
  }
  const uint32_t current_location_end =
      state->context->target_constraints->max_assigned_location_end_by_reg_class
          [requested_assignment->descriptor_reg_class_id];
  const uint32_t fallback_location_end =
      fallback_location_base + requested_assignment->location_count;
  const uint32_t maximum_location_end =
      iree_max(current_location_end, fallback_location_end);
  return loom_low_allocation_interval_assignment_try_relocate_independent_assignment(
      state, &search_context, conflict_assignment_index,
      requested_assignment->descriptor_reg_class_id,
      /*minimum_base=*/0,
      /*maximum_base=*/maximum_location_end -
          conflict_assignment->location_count,
      &protected_assignment, out_relocated);
}

static iree_status_t
loom_low_allocation_interval_assignment_assign_fixed_interval(
    loom_low_allocation_interval_assignment_state_t* state,
    const loom_liveness_interval_t* interval, bool* out_assigned) {
  *out_assigned = false;
  const loom_low_allocation_resolved_fixed_value_t* fixed_value =
      loom_low_allocation_target_constraints_preassigned_fixed_value_for_value(
          state->context->target_constraints, interval->value_id);
  if (!fixed_value) {
    return iree_ok_status();
  }

  loom_low_allocation_search_context_t search_context =
      loom_low_allocation_interval_assignment_search_context(state);
  // A fixed destination may reuse dead storage after releasing an asynchronous
  // lease. The normal append path records the required completion action.
  if (loom_low_allocation_search_assignment_conflicts(
          &search_context, &fixed_value->assignment,
          /*check_active_assignments=*/true,
          /*ignored_value_ids=*/NULL, /*ignored_value_count=*/0,
          /*ignored_storage_lease_value_ids=*/NULL,
          /*ignored_storage_lease_value_count=*/0,
          LOOM_LOW_ALLOCATION_STORAGE_RELEASE_ALLOWED,
          /*shared_content=*/NULL)) {
    return loom_low_allocation_target_constraints_emit_fixed_value_conflict(
        state->context->target_constraints, &fixed_value->assignment);
  }

  IREE_RETURN_IF_ERROR(
      loom_low_allocation_interval_assignment_append_assignment(
          state, &fixed_value->assignment,
          loom_low_register_requirements_get(
              state->context->register_requirements,
              loom_local_value_domain_ordinal(state->context->value_domain,
                                              interval->value_id)),
          /*ignored_storage_lease_value_ids=*/NULL,
          /*ignored_storage_lease_value_count=*/0, NULL));
  *out_assigned = true;
  return iree_ok_status();
}

static iree_status_t
loom_low_allocation_interval_assignment_initialize_result_storage(
    loom_low_allocation_interval_assignment_state_t* state) {
  const loom_low_allocation_interval_plan_t* plan =
      state->context->interval_plan;
  if (state->context->liveness->value_count > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->context->arena, state->context->liveness->value_count,
        sizeof(*state->result.assignment_indices_by_value_ordinal),
        (void**)&state->result.assignment_indices_by_value_ordinal));
    for (iree_host_size_t i = 0; i < state->context->liveness->value_count;
         ++i) {
      state->result.assignment_indices_by_value_ordinal[i] = UINT32_MAX;
    }
    const loom_low_placement_table_t* placement = state->context->placement;
    if (iree_any_bit_set(placement->storage.flags,
                         LOOM_LOW_PLACEMENT_STORAGE_FLAG_MULTIWAY_JOIN)) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          state->scratch_arena, placement->value_count,
          sizeof(*state->branch_sources.counts_by_result),
          (void**)&state->branch_sources.counts_by_result));
      memset(state->branch_sources.counts_by_result, 0,
             placement->value_count *
                 sizeof(*state->branch_sources.counts_by_result));
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          state->scratch_arena, placement->relation_count,
          sizeof(*state->branch_sources.relation_indices),
          (void**)&state->branch_sources.relation_indices));
    }
    if (placement->tied_storage_origins_by_value_ordinal != NULL) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          state->scratch_arena, state->context->liveness->value_count,
          sizeof(*state->assignment_indices_by_storage_origin),
          (void**)&state->assignment_indices_by_storage_origin));
      memset(state->assignment_indices_by_storage_origin, 0xFF,
             state->context->liveness->value_count *
                 sizeof(*state->assignment_indices_by_storage_origin));
    }
  }
  if (plan->order.interval_count > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->context->arena, plan->order.interval_count,
        sizeof(*state->result.assignments),
        (void**)&state->result.assignments));
    IREE_RETURN_IF_ERROR(loom_low_allocation_active_set_initialize(
        state->context->target->descriptor_set, &state->unit_liveness,
        plan->order.interval_count, plan->active_capacity.program_point_count,
        plan->active_capacity.unit_count, state->scratch_arena,
        &state->active));
    IREE_RETURN_IF_ERROR(loom_low_allocation_fixed_availability_initialize(
        state->context->target_constraints, state->scratch_arena,
        &state->fixed_availability));
  }

  state->result.assignment_map = (loom_low_allocation_assignment_map_t){
      .module = state->context->module,
      .liveness = state->context->liveness,
      .assignments = state->result.assignments,
      .assignment_count = 0,
      .assignment_indices_by_value_ordinal =
          state->result.assignment_indices_by_value_ordinal,
  };
  return iree_ok_status();
}

static iree_status_t
loom_low_allocation_interval_assignment_prepare_spill_analysis(
    const loom_low_allocation_interval_assignment_context_t* context) {
  loom_low_allocation_spill_analysis_t* analysis = context->spill_analysis;
  if (analysis->traffic.pages != NULL) {
    return iree_ok_status();
  }
  const loom_low_rematerialization_scope_t scope = {
      .module = context->module,
      .target = context->target,
      .value_ids = context->liveness->value_ids,
      .value_count = context->liveness->value_count,
      .liveness = context->liveness,
      .region = context->body,
  };
  IREE_RETURN_IF_ERROR(loom_low_rematerialization_facts_build(
      &scope, /*reconstruct_constants=*/true, &analysis->arena,
      &analysis->rematerialization_flags));
  return loom_low_allocation_spill_traffic_table_initialize(
      context->value_domain, context->target->descriptor_set,
      context->function_cfg_graph, &context->call_boundaries, &analysis->arena,
      &analysis->traffic);
}

static iree_status_t loom_low_allocation_interval_assignment_assign(
    loom_low_allocation_interval_assignment_state_t* state) {
  const loom_low_allocation_interval_assignment_context_t* context =
      state->context;
  const loom_low_allocation_interval_order_t* order =
      &context->interval_plan->order;
  state->interval_count = order->interval_count;
  if (context->search_strategy ==
      LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_FIRST_FIT) {
    context->spill_analysis->exhausted_prefix =
        (loom_low_allocation_register_prefix_t){0};
    context->spill_analysis->minimum_pressure_traffic_bytes = UINT64_MAX;
  }
  IREE_RETURN_IF_ERROR(
      loom_low_allocation_interval_assignment_initialize_result_storage(state));
  if (order->interval_count == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_low_allocation_preference_workspace_initialize(
      context->preferences, state->scratch_arena,
      &state->preference_workspace));
  if (context->search_strategy ==
      LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_FRAGMENTATION_REPAIR) {
    IREE_RETURN_IF_ERROR(loom_low_allocation_scalar_packing_build(
        context->target->descriptor_set, context->liveness, order,
        context->fragmentation_repair_reg_classes, state->scratch_arena,
        &state->scalar_packing));
  } else if (context->search_strategy ==
             LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_PREFIX_PACKING) {
    state->packed_prefix = context->spill_analysis->exhausted_prefix;
  }

  for (iree_host_size_t i = 0; i < order->interval_count; ++i) {
    if (state->result.retained_location_replay_failed) {
      return iree_ok_status();
    }
    const loom_low_allocation_interval_order_entry_t* entry =
        &order->intervals[i];
    const loom_liveness_interval_t* interval = entry->interval;
    loom_low_allocation_active_set_expire(
        &state->active, state->result.assignments,
        state->result.assignment_count, entry->acquisition_start_point);

    const loom_value_ordinal_t value_ordinal = loom_local_value_domain_ordinal(
        context->value_domain, interval->value_id);
    if (state->result.assignment_indices_by_value_ordinal[value_ordinal] !=
        UINT32_MAX) {
      continue;
    }

    const uint32_t storage_index =
        context->storage_transport
            ? context->storage_transport
                  ->bindings_by_value_ordinal[value_ordinal]
            : UINT32_MAX;
    if (storage_index != UINT32_MAX) {
      const loom_low_allocation_assignment_t stored = {
          .value_id = interval->value_id,
          .descriptor_reg_class_id = interval->value_class.register_class_id,
          .start_point = entry->acquisition_start_point,
          .end_point = interval->end_point,
          .unit_count = interval->unit_count,
          .location_kind = LOOM_LOW_ALLOCATION_LOCATION_STORAGE,
          .location_base =
              context->storage_transport->bindings[storage_index].cell_index,
          .location_count = interval->unit_count,
      };
      const loom_low_allocation_assignment_t assignment =
          loom_low_allocation_interval_assignment_prepare_assignment(
              state, &stored, value_ordinal);
      loom_low_allocation_interval_assignment_publish_assignment(
          state, &assignment, value_ordinal,
          LOOM_LOW_REGISTER_REQUIREMENT_NONE);
      continue;
    }

    const loom_low_allocation_assignment_t* exact_storage =
        loom_low_allocation_interval_assignment_exact_storage_assignment(
            state, value_ordinal);
    if (exact_storage != NULL) {
      // Placement and unit liveness established the whole component's location
      // constraints and reservation before its first member was assigned.
      // Exact-storage members preserve one complete register class and width.
      const loom_low_allocation_assignment_t inherited_assignment = {
          .value_id = interval->value_id,
          .descriptor_reg_class_id = exact_storage->descriptor_reg_class_id,
          .start_point = entry->acquisition_start_point,
          .end_point =
              loom_low_allocation_live_range_interval_storage_end_point(
                  interval),
          .unit_count = interval->unit_count,
          .location_kind = exact_storage->location_kind,
          .location_base = exact_storage->location_base,
          .location_count = exact_storage->location_count,
      };
      const loom_low_allocation_assignment_t assignment =
          loom_low_allocation_interval_assignment_prepare_assignment(
              state, &inherited_assignment, value_ordinal);
      loom_low_allocation_interval_assignment_publish_assignment(
          state, &assignment, value_ordinal,
          loom_low_register_requirements_get(context->register_requirements,
                                             value_ordinal));
      continue;
    }

    bool assigned_entry_interval = false;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_interval_assignment_assign_entry_interval(
            state, entry, value_ordinal, &assigned_entry_interval));
    if (assigned_entry_interval) {
      continue;
    }

    loom_low_allocation_search_context_t search_context =
        loom_low_allocation_interval_assignment_search_context(state);
    const loom_low_allocation_coalescing_try_relocate_blocker_fn_t
        try_relocate_blocker =
            context->search_strategy ==
                    LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_RETAINED_LOCATIONS
                ? NULL
                : loom_low_allocation_interval_assignment_try_relocate_blocker_callback;
    loom_low_allocation_coalescing_context_t coalescing_context = {
        .arena = state->scratch_arena,
        .liveness = context->liveness,
        .schedule = context->schedule,
        .placement = context->placement,
        .concat_affinity = context->interval_plan->concat_affinity,
        .target_constraints = context->target_constraints,
        .assignment_map = &state->result.assignment_map,
        .branch_sources = state->branch_sources.relation_indices != NULL
                              ? &state->branch_sources
                              : NULL,
        .search_context = &search_context,
        .append_assignment =
            loom_low_allocation_interval_assignment_append_assignment_callback,
        .try_relocate_blocker = try_relocate_blocker,
        .consumption_query =
            loom_low_allocation_interval_assignment_consumption_query_callback,
        .user_data = state,
    };

    bool assigned_concat_source_interval = false;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_coalescing_assign_concat_source_interval(
            &coalescing_context, interval, &assigned_concat_source_interval));
    if (assigned_concat_source_interval) {
      continue;
    }

    bool assigned_structural_interval = false;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_coalescing_assign_structural_interval(
            &coalescing_context, interval, &assigned_structural_interval));
    if (assigned_structural_interval) {
      continue;
    }

    // Fixed bindings constrain every candidate but retain the same required
    // ties and structural ownership handoffs as unconstrained values.
    bool assigned_fixed_interval = false;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_interval_assignment_assign_fixed_interval(
            state, interval, &assigned_fixed_interval));
    if (context->target_constraints->error_count != 0) {
      return iree_ok_status();
    }
    if (assigned_fixed_interval) {
      continue;
    }

    loom_low_allocation_class_capacity_t capacity = {0};
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_target_constraints_interval_capacity(
            context->target_constraints, context->liveness, context->placement,
            interval, &capacity));
    if (interval->unit_count > UINT32_MAX - state->next_spill_slot) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "allocation spill slots exceed uint32_t range");
    }

    uint32_t location_base = 0;
    bool assigned = loom_low_allocation_interval_assignment_find_entry_location(
                        state, &search_context, interval, value_ordinal,
                        &capacity, &location_base) ||
                    loom_low_allocation_search_find_free_location(
                        &search_context, interval, capacity, &location_base);
    if (!assigned &&
        context->search_strategy ==
            LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_RETAINED_LOCATIONS) {
      state->result.retained_location_replay_failed = true;
      return iree_ok_status();
    }
    const uint32_t retained_fixed_value_index_plus_one =
        search_context.retained_fixed_value_index_plus_one;
    if (!assigned && context->entry_location_count != 0 &&
        capacity.is_bounded &&
        !loom_low_allocation_interval_assignment_repairs_fragmentation(
            context, interval->value_class.register_class_id)) {
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_interval_assignment_try_relocate_entry_blocker(
              state, &search_context, entry, value_ordinal, &capacity,
              &location_base, &assigned));
    }
    const loom_low_register_requirement_t spill_requirement =
        loom_low_register_requirements_get(context->register_requirements,
                                           value_ordinal);
    const bool is_spill_traffic = loom_low_allocation_is_spill_traffic(
        context, interval->value_id, spill_requirement);
    // A provisional spill shortens the value to its defining write and store.
    // Rebuilding the frame establishes physical leases for that write and
    // each reload; a producer lease does not require a lifetime-wide register.
    const bool requires_register =
        is_spill_traffic ||
        spill_requirement != LOOM_LOW_REGISTER_REQUIREMENT_NONE;
    const bool interval_requires_register =
        !capacity.is_spillable || requires_register;
    if (!assigned && interval_requires_register && capacity.is_bounded) {
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_interval_assignment_try_relocate_required_blocker(
              state, &search_context, entry, value_ordinal, &capacity,
              &location_base, &assigned));
    }
    if (!assigned) {
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_interval_assignment_prepare_spill_analysis(
              context));
      search_context =
          loom_low_allocation_interval_assignment_search_context(state);
      loom_low_allocation_spill_search_victim_set_t victim_set = {0};
      IREE_RETURN_IF_ERROR(loom_low_allocation_spill_search_find_victims(
          &search_context, interval, &capacity, interval_requires_register,
          &state->search_workspace, state->scratch_arena, &victim_set));
      if (context->search_strategy ==
          LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_FIRST_FIT) {
        // The displaced value can have wider access than the requesting
        // operand. Record the request before accounting for any victims.
        loom_low_allocation_spill_analysis_t* analysis =
            context->spill_analysis;
        const bool had_prefix = analysis->exhausted_prefix.unit_count != 0;
        loom_low_allocation_register_prefix_record_miss(
            context->target->descriptor_set, &capacity,
            &analysis->exhausted_prefix);
        if (!had_prefix && analysis->exhausted_prefix.unit_count) {
          analysis->prefix_class_peak_live_units =
              loom_low_allocation_interval_assignment_peak_live_units(
                  context->liveness, interval->value_class,
                  interval->unit_count);
        }
        // Both rankings make identical choices until the first optional,
        // nonzero-cost victim set. Costs already incurred are unavoidable.
        if (analysis->minimum_pressure_traffic_bytes == UINT64_MAX) {
          analysis->minimum_pressure_traffic_bytes =
              iree_math_saturating_add_u64(
                  state->result.spill_traffic_bytes,
                  victim_set.minimum_pressure_traffic_bytes);
        }
      }
      if (victim_set.found) {
        for (uint16_t i = 0; i < victim_set.assignment_count; ++i) {
          const uint32_t victim_index = victim_set.assignment_indices[i];
          const loom_low_allocation_assignment_t* victim =
              &state->result.assignments[victim_index];
          loom_low_allocation_class_capacity_t victim_capacity = {0};
          bool can_spill = false;
          IREE_RETURN_IF_ERROR(
              loom_low_allocation_spill_search_assignment_capacity(
                  &search_context, victim, &can_spill, &victim_capacity));
          if (!can_spill) {
            return iree_make_status(
                IREE_STATUS_FAILED_PRECONDITION,
                "active spill victim set became stale while assigning value %u",
                (unsigned)victim->value_id);
          }
          bool relocated = false;
          if (victim_set.released_value_count == 0 &&
              interval_requires_register && capacity.is_bounded &&
              !loom_low_allocation_storage_assignment_uses_explicit_physical_register(
                  context->target->descriptor_set, victim)) {
            IREE_RETURN_IF_ERROR(
                loom_low_allocation_interval_assignment_try_relocate_independent_assignment(
                    state, &search_context, victim_index,
                    capacity.descriptor_reg_class_id, capacity.max_units,
                    /*maximum_base=*/UINT32_MAX,
                    /*protected_assignment=*/NULL, &relocated));
          }
          if (!relocated) {
            IREE_RETURN_IF_ERROR(
                loom_low_allocation_interval_assignment_spill_active_assignment(
                    state, victim_index, &victim_capacity));
            if (state->result.reached_spill_traffic_limit) {
              return iree_ok_status();
            }
          }
        }
        for (uint16_t i = 0; i < victim_set.released_value_count; ++i) {
          IREE_RETURN_IF_ERROR(
              loom_low_allocation_interval_assignment_release_materialized_source(
                  state, victim_set.released_value_ids[i]));
        }
        location_base = victim_set.location_base;
        assigned = true;
      }
    }
    if (!assigned && (!capacity.is_spillable || requires_register)) {
      const uint32_t budget_units =
          capacity.is_bounded ? capacity.max_units : UINT32_MAX;
      iree_string_view_t failure_code =
          requires_register ? IREE_SV("spill-traffic-register-exhausted")
                            : IREE_SV("unspillable-register-exhausted");
      if (spill_requirement ==
          LOOM_LOW_REGISTER_REQUIREMENT_NESTED_REGION_ARGUMENT) {
        failure_code = IREE_SV("nested-region-argument-register-exhausted");
      } else if (spill_requirement ==
                 LOOM_LOW_REGISTER_REQUIREMENT_NO_OPERAND_USES) {
        failure_code = IREE_SV("unspillable-register-exhausted");
      }
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_interval_assignment_record_failure(
              state, interval, value_ordinal, &capacity, budget_units,
              requires_register, is_spill_traffic, failure_code));
      ++context->target_constraints->error_count;
      return iree_ok_status();
    }

    const loom_low_allocation_assignment_t assignment = {
        .value_id = interval->value_id,
        .descriptor_reg_class_id = capacity.descriptor_reg_class_id,
        .start_point = entry->acquisition_start_point,
        .end_point =
            loom_low_allocation_live_range_interval_storage_end_point(interval),
        .unit_count = interval->unit_count,
        .location_kind = assigned ? capacity.location_kind
                                  : LOOM_LOW_ALLOCATION_LOCATION_SPILL_SLOT,
        .location_base = assigned ? location_base : state->next_spill_slot,
        .location_count = interval->unit_count,
    };

    uint32_t assignment_index = 0;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_interval_assignment_append_assignment(
            state, &assignment, spill_requirement,
            /*ignored_storage_lease_value_ids=*/NULL,
            /*ignored_storage_lease_value_count=*/0, &assignment_index));
    if (!assigned) {
      state->next_spill_slot += interval->unit_count;
      IREE_RETURN_IF_ERROR(loom_low_allocation_interval_assignment_record_spill(
          state, assignment_index, &capacity,
          retained_fixed_value_index_plus_one));
      if (state->result.reached_spill_traffic_limit) {
        return iree_ok_status();
      }
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_low_allocation_interval_assignment_finalize_spills(
    loom_low_allocation_interval_assignment_state_t* state) {
  loom_low_allocation_interval_assignment_result_t* result = &state->result;
  if (!result->spill_count) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      state->context->arena, result->spill_count, sizeof(*result->spill_plans),
      (void**)&result->spill_plans));
  for (iree_host_size_t i = 0; i < result->spill_count; ++i) {
    const loom_low_allocation_spill_decision_t* decision =
        &state->spill_decisions[i];
    const loom_low_allocation_assignment_t* assignment =
        &result->assignments[decision->assignment_index];
    const loom_low_reg_class_t* reg_class =
        &state->context->target->descriptor_set
             ->reg_classes[assignment->descriptor_reg_class_id];
    const loom_value_ordinal_t value_ordinal = loom_local_value_domain_ordinal(
        state->context->value_domain, assignment->value_id);
    const loom_low_allocation_spill_plan_traffic_t* traffic = NULL;
    IREE_RETURN_IF_ERROR(loom_low_allocation_spill_traffic_table_lookup(
        &state->context->spill_analysis->traffic, value_ordinal, &traffic));
    loom_low_allocation_spill_plan_t* plan = &result->spill_plans[i];
    *plan = (loom_low_allocation_spill_plan_t){
        .value_id = assignment->value_id,
        .assignment_index = decision->assignment_index,
        .budget_units = decision->budget_units,
        .slot_index = assignment->location_base,
        .slot_space = (loom_low_spill_slot_space_t)reg_class->spill_slot_space,
        .store_count = traffic->store_count,
        .reload_count = traffic->reload_count,
    };
    IREE_RETURN_IF_ERROR(loom_low_allocation_spill_plan_layout(
        assignment, reg_class, &plan->byte_size, &plan->byte_alignment));
  }
  result->spill_plan_count = result->spill_count;
  return iree_ok_status();
}

iree_status_t loom_low_allocation_interval_assignment_build(
    const loom_low_allocation_interval_assignment_context_t* context,
    iree_arena_allocator_t* scratch_arena,
    loom_low_allocation_interval_assignment_result_t* out_result) {
  *out_result = (loom_low_allocation_interval_assignment_result_t){0};
  const iree_arena_checkpoint_t scratch_checkpoint =
      iree_arena_checkpoint_save(scratch_arena);
  loom_low_allocation_interval_assignment_state_t state = {
      .context = context,
      .unit_liveness = *context->unit_liveness,
      .scratch_arena = scratch_arena,
  };
  state.result.unit_end_points = state.unit_liveness.end_points;
  iree_status_t status = loom_low_allocation_interval_assignment_assign(&state);
  if (iree_status_is_ok(status) && !state.result.reached_spill_traffic_limit) {
    status = loom_low_allocation_interval_assignment_finalize_spills(&state);
  }
  if (iree_status_is_ok(status)) {
    *out_result = state.result;
  }
  loom_low_allocation_write_interference_reset_inference(
      context->unit_liveness->write_interference);
  iree_arena_checkpoint_restore(&scratch_checkpoint);
  return status;
}
