// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/allocation.h"

#include <string.h>

#include "loom/codegen/low/allocation/concat_affinity.h"
#include "loom/codegen/low/allocation/content_identity.h"
#include "loom/codegen/low/allocation/copy_decision.h"
#include "loom/codegen/low/allocation/destructive_reuse.h"
#include "loom/codegen/low/allocation/edge_copy.h"
#include "loom/codegen/low/allocation/interval_assignment.h"
#include "loom/codegen/low/allocation/live_range.h"
#include "loom/codegen/low/allocation/loop_edge_relocation.h"
#include "loom/codegen/low/allocation/numbering.h"
#include "loom/codegen/low/allocation/packet_move.h"
#include "loom/codegen/low/allocation/physical_domains.h"
#include "loom/codegen/low/allocation/placement.h"
#include "loom/codegen/low/allocation/spill_plan.h"
#include "loom/codegen/low/allocation/storage_lease.h"
#include "loom/codegen/low/allocation/target_constraints.h"
#include "loom/codegen/low/allocation/unit_liveness_builder.h"
#include "loom/codegen/low/allocation/write_interference.h"
#include "loom/codegen/low/function.h"
#include "loom/codegen/low/schedule/types.h"
#include "loom/ir/local_value_domain.h"
#include "loom/ir/module.h"
#include "loom/ops/low/ops.h"
#include "loom/target/registers.h"
#include "loom/target/residency.h"

typedef struct loom_low_allocation_build_state_t {
  // Module containing the allocated low function.
  loom_module_t* module;
  // Caller-provided allocation options.
  const loom_low_allocation_options_t* options;
  // Arena owning all table arrays.
  iree_arena_allocator_t* arena;
  // Body region of the low function.
  loom_region_t* body;
  // Low function definition operation being allocated.
  const loom_op_t* function_op;
  // Resolved target selected by the low function.
  loom_low_resolved_target_t target;
  // Resolved target storage budgets, fixed values, and reserved ranges.
  loom_low_allocation_target_constraints_t target_constraints;
  // Liveness analysis for |body|.
  loom_liveness_analysis_t liveness;
  // Function-local placement relations over |liveness|.
  loom_low_placement_table_t placement;
  // Allocation-only instruction preferences shared by assignment attempts.
  loom_low_placement_preference_index_t preferences;
  // Unique concat-chain preferences shared by assignment attempts.
  loom_low_allocation_concat_affinity_t* concat_affinity;
  // Immutable physical candidate preferences shared by assignment attempts.
  loom_low_allocation_physical_domains_t physical_domains;
  // Mutable per-allocation-unit live end points.
  loom_low_allocation_unit_liveness_t unit_liveness;
  // Interval order and active storage bounds shared by all coloring trials.
  loom_low_allocation_interval_plan_t interval_plan;
  // Structural content identity shared by all assignment attempts.
  loom_low_allocation_content_identity_t content_identity;
  // Spill predictions and reconstruction facts shared across coloring trials.
  loom_low_allocation_spill_analysis_t spill_analysis;
  // Completed interval assignment, spill plan, and remark rows.
  loom_low_allocation_interval_assignment_result_t interval_assignment;
  // Mutable low.copy decision plan being built.
  loom_low_allocation_copy_decision_plan_t copy_decision_plan;
  // Allocation-owned final structural moves and reusable sequencing scratch.
  loom_low_allocation_move_plan_t move_plan;
  // Invocation-only transport from incoming ABI locations to assignments.
  loom_low_move_group_t entry_moves;
  // Final argument and result transport for retained calls, in source order.
  loom_low_allocation_call_moves_t* call_moves;
  // Number of initialized call transport records.
  iree_host_size_t call_move_count;
  // Final transport for function exits, in source order.
  loom_low_allocation_exit_moves_t* exit_moves;
  // Number of initialized exit transport records.
  iree_host_size_t exit_move_count;
  // External boundary coordinates retained only through final numbering.
  loom_low_allocation_numbering_anchor_t* boundary_anchors;
  // Number of initialized ranges, including elided identity transfers.
  iree_host_size_t boundary_anchor_count;
  // Mutable branch edge-copy plan being built.
  loom_low_allocation_edge_copy_plan_t edge_copy_plan;
  // Mutable packet-local final move plan being built.
  loom_low_allocation_packet_move_plan_t packet_move_plan;
  // Mutable assignment-backed storage leases and release actions being built.
  loom_low_allocation_storage_lease_state_t storage_leases;
  // Optional retained locations indexed by the current local value ordinal.
  const loom_low_allocation_assignment_t**
      retained_assignments_by_value_ordinal;
} loom_low_allocation_build_state_t;

// Resolves sparse target-owned entry values once into the dense local value
// domain consumed by assignment, numbering, and final move construction.
static iree_status_t loom_low_allocation_resolve_entry_locations(
    const loom_low_function_model_t* model,
    const loom_low_allocation_options_t* source_options,
    iree_arena_allocator_t* arena, loom_low_allocation_options_t* out_options) {
  *out_options = *source_options;
  IREE_ASSERT_NE(source_options->entry_value_count, 0u);
  const loom_local_value_domain_t* value_domain = &model->context.value_domain;
  IREE_ASSERT_LE(source_options->entry_location_count,
                 value_domain->value_count);
  iree_host_size_t location_count = source_options->entry_location_count;
  for (iree_host_size_t i = 0; i < source_options->entry_value_count; ++i) {
    const loom_value_ordinal_t ordinal = loom_local_value_domain_ordinal(
        value_domain, source_options->entry_values[i].value_id);
    location_count = iree_max(location_count, (iree_host_size_t)ordinal + 1);
  }
  loom_low_allocation_abi_location_t* locations = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, location_count, sizeof(*locations), (void**)&locations));
  memset(locations, 0, location_count * sizeof(*locations));
  if (source_options->entry_location_count != 0) {
    memcpy(locations, source_options->entry_locations,
           source_options->entry_location_count * sizeof(*locations));
  }

  for (iree_host_size_t i = 0; i < source_options->entry_value_count; ++i) {
    const loom_low_allocation_entry_value_t* entry =
        &source_options->entry_values[i];
    const loom_value_ordinal_t ordinal =
        loom_local_value_domain_ordinal(value_domain, entry->value_id);
    loom_low_allocation_abi_location_t* location = &locations[ordinal];
    IREE_ASSERT_EQ(location->location_kind,
                   LOOM_LOW_ALLOCATION_LOCATION_UNASSIGNED);
    IREE_ASSERT(entry->location_kind ==
                    LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER ||
                entry->location_kind == LOOM_LOW_ALLOCATION_LOCATION_TARGET_ID);
    const loom_type_t type =
        loom_module_value_type(model->context.module, entry->value_id);
    IREE_ASSERT(loom_low_type_is_register(type));
    *location = (loom_low_allocation_abi_location_t){
        .location_kind = entry->location_kind,
        .descriptor_reg_class_id = loom_low_register_type_class_id(type),
        .location_base = entry->location_base,
    };
  }
  out_options->entry_locations = locations;
  out_options->entry_location_count = location_count;
  return iree_ok_status();
}

static loom_low_allocation_interval_assignment_context_t
loom_low_allocation_make_interval_assignment_context(
    loom_low_allocation_build_state_t* state,
    const loom_low_function_model_t* model,
    loom_low_allocation_search_strategy_t search_strategy,
    iree_bitmap_t fragmentation_repair_reg_classes,
    iree_arena_allocator_t* arena,
    loom_low_allocation_target_constraints_t* target_constraints,
    loom_low_allocation_storage_lease_state_t* storage_leases,
    const uint64_t* spill_traffic_exclusive_limit) {
  return (loom_low_allocation_interval_assignment_context_t){
      .module = state->module,
      .body = state->body,
      .function_op = state->function_op,
      .target = &state->target,
      .liveness = &state->liveness,
      .value_domain = &model->context.value_domain,
      .register_requirements = model->register_requirements,
      .call_boundaries = model->context.requirements.call_boundaries,
      .schedule = state->options->schedule,
      .placement = &state->placement,
      .preferences = &state->preferences,
      .concat_affinity = state->concat_affinity,
      .physical_domains = &state->physical_domains,
      .target_constraints = target_constraints,
      .entry_locations = state->options->entry_locations,
      .entry_location_count = state->options->entry_location_count,
      .storage_transport = state->options->storage_transport,
      .required_register_values = state->options->required_register_values,
      .expanded_execution_values = state->options->expanded_execution_values,
      .retained_assignments_by_value_ordinal =
          state->retained_assignments_by_value_ordinal,
      .unit_liveness = &state->unit_liveness,
      .interval_plan = &state->interval_plan,
      .residency = state->options->residency,
      .storage_leases = storage_leases,
      .arena = arena,
      .spill_analysis = &state->spill_analysis,
      .function_cfg_graph = &model->cfg_graph,
      .spill_traffic_exclusive_limit = spill_traffic_exclusive_limit,
      .fragmentation_repair_reg_classes = fragmentation_repair_reg_classes,
      .search_strategy = search_strategy,
  };
}

// Acceptance objective for an isolated alternative assignment trial.
typedef enum loom_low_allocation_alternative_policy_e {
  // Replace a failing or spilling incumbent with zero spills or strictly lower
  // spill traffic.
  LOOM_LOW_ALLOCATION_ALTERNATIVE_POLICY_SPILL_TRAFFIC = 0,
  // Replace a zero-spill incumbent only when unavoidable instruction numbering
  // cost strictly drops without worsening preferences or register extents.
  LOOM_LOW_ALLOCATION_ALTERNATIVE_POLICY_NUMBERING_COST = 1,
  // Replace a zero-spill incumbent only when whole-model residency strictly
  // improves with zero spills and no per-resource residency tier regression.
  LOOM_LOW_ALLOCATION_ALTERNATIVE_POLICY_RESIDENCY_TIER = 2,
} loom_low_allocation_alternative_policy_t;

// Compares the retained coloring with one isolated alternative assignment. A
// winning alternative retains its owned arrays and recycles the prior state.
static iree_status_t loom_low_allocation_try_alternative_assignment(
    loom_low_allocation_build_state_t* state,
    const loom_low_function_model_t* model,
    const loom_local_value_domain_t* value_domain,
    loom_low_allocation_search_strategy_t search_strategy,
    loom_low_allocation_alternative_policy_t policy,
    loom_target_residency_view_t residency,
    iree_bitmap_t fragmentation_repair_reg_classes,
    const uint32_t* residency_repair_frontiers_by_reg_class,
    const loom_low_allocation_numbering_analysis_t* baseline_numbering,
    const iree_arena_checkpoint_t* assignment_checkpoint,
    iree_arena_allocator_t* decision_arena) {
  iree_arena_allocator_t scratch_arena;
  iree_arena_initialize(state->arena->block_pool, &scratch_arena);

  loom_low_allocation_target_constraints_t scratch_target_constraints =
      state->target_constraints;
  scratch_target_constraints.emitter = (iree_diagnostic_emitter_t){0};
  scratch_target_constraints.error_count = 0;
  scratch_target_constraints.failure = (loom_low_allocation_failure_t){0};
  scratch_target_constraints.max_assigned_location_end_by_reg_class = NULL;
  scratch_target_constraints.max_fixed_location_end_by_reg_class = NULL;

  iree_status_t status = iree_ok_status();
  const iree_host_size_t reg_class_count =
      state->target.descriptor_set->reg_class_count;
  if (reg_class_count != 0) {
    iree_host_size_t location_end_count = 0;
    if (!iree_host_size_checked_mul(reg_class_count, 2, &location_end_count)) {
      status =
          iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                           "register-class extent table exceeds host size");
    }
    uint32_t* location_ends = NULL;
    if (iree_status_is_ok(status)) {
      status = iree_arena_allocate_array(
          &scratch_arena, location_end_count,
          sizeof(*scratch_target_constraints
                      .max_assigned_location_end_by_reg_class),
          (void**)&location_ends);
    }
    if (iree_status_is_ok(status)) {
      memset(location_ends, 0, location_end_count * sizeof(*location_ends));
      scratch_target_constraints.max_assigned_location_end_by_reg_class =
          location_ends;
      scratch_target_constraints.max_fixed_location_end_by_reg_class =
          location_ends + reg_class_count;
    }
  }

  loom_low_allocation_storage_lease_state_t scratch_storage_leases = {0};
  if (iree_status_is_ok(status)) {
    status = loom_low_allocation_storage_lease_state_initialize(
        &state->options->storage_leases, state->module, state->function_op,
        value_domain, &state->liveness, &state->content_identity,
        &state->unit_liveness, &scratch_arena, decision_arena,
        &scratch_storage_leases);
  }

  loom_low_allocation_interval_assignment_result_t scratch_result = {0};
  if (iree_status_is_ok(status)) {
    loom_low_allocation_interval_assignment_context_t scratch_context =
        loom_low_allocation_make_interval_assignment_context(
            state, model, search_strategy, fragmentation_repair_reg_classes,
            &scratch_arena, &scratch_target_constraints,
            &scratch_storage_leases,
            state->target_constraints.error_count == 0
                ? &state->interval_assignment.spill_traffic_bytes
                : NULL);
    scratch_context.residency = residency;
    scratch_context.residency_repair_frontiers_by_reg_class =
        residency_repair_frontiers_by_reg_class;
    status = loom_low_allocation_interval_assignment_build(
        &scratch_context, decision_arena, &scratch_result);
  }
  if (iree_status_is_ok(status)) {
    bool use_repair = false;
    if (policy == LOOM_LOW_ALLOCATION_ALTERNATIVE_POLICY_NUMBERING_COST) {
      if (baseline_numbering != NULL &&
          !scratch_result.reached_spill_traffic_limit &&
          scratch_target_constraints.error_count == 0 &&
          scratch_result.spill_count == 0 &&
          scratch_result.spill_plan_count == 0) {
        const uint32_t* baseline_extents =
            state->target_constraints.max_assigned_location_end_by_reg_class;
        const uint32_t* candidate_extents =
            scratch_target_constraints.max_assigned_location_end_by_reg_class;
        bool preserves_resources = true;
        for (iree_host_size_t i = 0; i < reg_class_count; ++i) {
          preserves_resources &= candidate_extents[i] <= baseline_extents[i];
        }
        loom_low_allocation_numbering_analysis_t candidate_numbering = {0};
        if (preserves_resources) {
          const loom_low_allocation_numbering_context_t numbering_context = {
              .placement = &state->placement,
              .preferences = &state->preferences,
              .target_constraints = &scratch_target_constraints,
              .entry_locations = state->options->entry_locations,
              .entry_location_count = state->options->entry_location_count,
              .unit_liveness = &state->unit_liveness,
              .interval_assignment = &scratch_result,
              .storage_leases = &scratch_storage_leases,
          };
          status = loom_low_allocation_numbering_analyze(
              &numbering_context,
              /*unavoidable_instruction_reg_classes=*/(iree_bitmap_t){0},
              decision_arena, &candidate_numbering);
        }
        use_repair = iree_status_is_ok(status) && preserves_resources &&
                     candidate_numbering.unavoidable_instruction_cost <
                         baseline_numbering->unavoidable_instruction_cost &&
                     candidate_numbering.instruction_cost <=
                         baseline_numbering->instruction_cost &&
                     candidate_numbering.unavoidable_scheduled_pair_cost <=
                         baseline_numbering->unavoidable_scheduled_pair_cost &&
                     candidate_numbering.scheduled_pair_cost <=
                         baseline_numbering->scheduled_pair_cost;
      }
    } else if (policy ==
               LOOM_LOW_ALLOCATION_ALTERNATIVE_POLICY_RESIDENCY_TIER) {
      const loom_target_residency_view_t full_residency =
          state->options->residency;
      if (!scratch_result.reached_spill_traffic_limit &&
          scratch_target_constraints.error_count == 0 &&
          scratch_result.spill_count == 0 &&
          scratch_result.spill_plan_count == 0 &&
          !loom_target_residency_model_is_empty(full_residency.model)) {
        const iree_host_size_t direct_resource_count =
            full_residency.model->direct_resources.resource_count;
        const uint32_t* baseline_extents =
            state->target_constraints.max_assigned_location_end_by_reg_class;
        const uint32_t* candidate_extents =
            scratch_target_constraints.max_assigned_location_end_by_reg_class;
        const uint32_t baseline_tier = loom_target_residency_evaluate_tier(
            full_residency, baseline_extents, direct_resource_count);
        const uint32_t candidate_tier = loom_target_residency_evaluate_tier(
            full_residency, candidate_extents, direct_resource_count);
        use_repair = candidate_tier > baseline_tier &&
                     !loom_target_residency_any_resource_tier_decreases(
                         full_residency, baseline_extents, candidate_extents,
                         direct_resource_count);
      }
    } else {
      use_repair = !scratch_result.reached_spill_traffic_limit &&
                   scratch_target_constraints.error_count == 0 &&
                   (scratch_result.spill_count == 0 ||
                    (state->target_constraints.error_count == 0 &&
                     scratch_result.spill_traffic_bytes <
                         state->interval_assignment.spill_traffic_bytes));
    }
    if (use_repair) {
      iree_arena_checkpoint_restore(assignment_checkpoint);
      iree_arena_transfer(&scratch_arena, state->arena);
      state->target_constraints.error_count = 0;
      state->target_constraints.failure = (loom_low_allocation_failure_t){0};
      state->target_constraints.max_assigned_location_end_by_reg_class =
          scratch_target_constraints.max_assigned_location_end_by_reg_class;
      state->target_constraints.max_fixed_location_end_by_reg_class =
          scratch_target_constraints.max_fixed_location_end_by_reg_class;
      state->storage_leases = scratch_storage_leases;
      state->interval_assignment = scratch_result;
    }
  }

  iree_arena_deinitialize(&scratch_arena);
  return status;
}

// Formal arguments occupy the local value domain's prefix and sparse target
// entry values have already been resolved into the same dense table. Unused
// values have no assignment, and incoming identities need no move workspace.
static const loom_low_allocation_assignment_t*
loom_low_allocation_entry_destination(
    const loom_low_allocation_build_state_t* state, iree_host_size_t ordinal) {
  const loom_low_allocation_abi_location_t* entry =
      &state->options->entry_locations[ordinal];
  const uint32_t assignment_index =
      state->interval_assignment.assignment_indices_by_value_ordinal[ordinal];
  if (entry->location_kind == LOOM_LOW_ALLOCATION_LOCATION_UNASSIGNED ||
      entry->location_kind == LOOM_LOW_ALLOCATION_LOCATION_CALL_STORAGE ||
      assignment_index == UINT32_MAX) {
    return NULL;
  }
  const loom_low_allocation_assignment_t* assignment =
      &state->interval_assignment.assignments[assignment_index];
  return assignment->descriptor_reg_class_id ==
                     entry->descriptor_reg_class_id &&
                 assignment->location_kind == entry->location_kind &&
                 assignment->location_base == entry->location_base
             ? NULL
             : assignment;
}

static iree_status_t loom_low_allocation_build_entry_moves(
    loom_low_allocation_build_state_t* state) {
  iree_host_size_t raw_move_count = 0;
  for (iree_host_size_t i = 0; i < state->options->entry_location_count; ++i) {
    const loom_low_allocation_assignment_t* destination =
        loom_low_allocation_entry_destination(state, i);
    if (destination == NULL) {
      continue;
    }
    const loom_low_allocation_abi_location_t* entry =
        &state->options->entry_locations[i];
    loom_low_allocation_assignment_t source = *destination;
    source.descriptor_reg_class_id = entry->descriptor_reg_class_id;
    source.location_kind = entry->location_kind;
    source.location_base = entry->location_base;
    loom_low_allocation_move_plan_append_assignment(
        &state->move_plan, &source, 0, destination, 0,
        destination->location_count, LOOM_LOW_MOVE_KIND_TRANSFER,
        &raw_move_count);
    loom_low_allocation_target_constraints_record_location_extent(
        &state->target_constraints, source.descriptor_reg_class_id,
        source.location_kind, source.location_base, source.location_count);
  }
  return loom_low_allocation_move_plan_append_group(
      &state->move_plan, state->function_op, /*read_point=*/0,
      /*write_point=*/0, raw_move_count, &state->entry_moves,
      /*out_input_flags=*/NULL);
}

// Physical instruction results retain assignments even when their semantic
// intervals are empty. Boundary transport carries only live values; an empty
// result remains in its ABI destination and is never read by the caller.
static const loom_low_allocation_assignment_t*
loom_low_allocation_live_call_assignment(
    const loom_low_allocation_build_state_t* state,
    loom_value_ordinal_t ordinal) {
  const loom_liveness_interval_t* interval =
      loom_liveness_interval_for_value_ordinal(&state->liveness, ordinal);
  if (!interval || interval->start_point == interval->end_point) {
    return NULL;
  }
  const uint32_t index =
      state->interval_assignment.assignment_indices_by_value_ordinal[ordinal];
  return index == UINT32_MAX ? NULL
                             : &state->interval_assignment.assignments[index];
}

typedef enum loom_low_allocation_boundary_direction_e {
  LOOM_LOW_ALLOCATION_BOUNDARY_DIRECTION_TO_ABI = 0,
  LOOM_LOW_ALLOCATION_BOUNDARY_DIRECTION_FROM_ABI = 1,
} loom_low_allocation_boundary_direction_t;

static iree_host_size_t loom_low_allocation_boundary_unit_count(
    const loom_low_allocation_build_state_t* state,
    const loom_low_allocation_abi_location_t* locations,
    const loom_value_ordinal_t* ordinals, uint16_t count) {
  iree_host_size_t units = 0;
  for (uint16_t i = 0; i < count; ++i) {
    const loom_low_allocation_assignment_t* assignment =
        loom_low_allocation_live_call_assignment(state, ordinals[i]);
    if (locations[i].location_kind != LOOM_LOW_ALLOCATION_LOCATION_UNASSIGNED &&
        assignment) {
      units += assignment->location_count;
    }
  }
  return units;
}

// Keep the status-heavy parallel move builder out of the monolithic allocation
// driver. Call-free functions never execute this path.
IREE_ATTRIBUTE_NOINLINE static iree_status_t
loom_low_allocation_append_boundary_moves(
    loom_low_allocation_build_state_t* state, const loom_op_t* owner_op,
    uint32_t point, const loom_low_allocation_abi_location_t* locations,
    const loom_value_ordinal_t* ordinals, uint16_t count,
    loom_low_allocation_boundary_direction_t direction,
    loom_low_move_group_t* out_group) {
  iree_host_size_t raw_count = 0;
  for (uint16_t i = 0; i < count; ++i) {
    const loom_low_allocation_assignment_t* assignment =
        loom_low_allocation_live_call_assignment(state, ordinals[i]);
    if (locations[i].location_kind == LOOM_LOW_ALLOCATION_LOCATION_UNASSIGNED ||
        !assignment) {
      continue;
    }
    loom_low_allocation_assignment_t boundary = *assignment;
    boundary.descriptor_reg_class_id = locations[i].descriptor_reg_class_id;
    boundary.location_kind = locations[i].location_kind;
    boundary.location_base = locations[i].location_base;
    if (state->boundary_anchors != NULL &&
        boundary.location_kind ==
            LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER) {
      state->boundary_anchors[state->boundary_anchor_count++] =
          (loom_low_allocation_numbering_anchor_t){
              .location = locations[i],
              .unit_count = assignment->location_count,
          };
    }
    loom_low_allocation_target_constraints_record_location_extent(
        &state->target_constraints, boundary.descriptor_reg_class_id,
        boundary.location_kind, boundary.location_base,
        boundary.location_count);
    const bool from_abi =
        direction == LOOM_LOW_ALLOCATION_BOUNDARY_DIRECTION_FROM_ABI;
    const loom_type_t* value_type =
        loom_type_register_value_type(loom_module_value_type(
            state->module, state->liveness.value_ids[ordinals[i]]));
    // Owning callable fields transfer their source on this path even when a
    // mutually exclusive branch has a later use in the linear point order.
    const bool consumes_owner = value_type &&
                                loom_type_is_reference(*value_type) &&
                                loom_type_reference_ownership(*value_type) ==
                                    LOOM_REFERENCE_OWNERSHIP_OWNED;
    // A copying reload leaves its backing cell alive independently of the
    // loaded SSA value. A moving reload carries an explicit consuming transfer.
    const loom_low_storage_transport_t* transport =
        state->options->storage_transport;
    const bool consume_source =
        from_abi ||
        (assignment->location_kind == LOOM_LOW_ALLOCATION_LOCATION_STORAGE
             ? transport
                   ->bindings[transport->bindings_by_value_ordinal[ordinals[i]]]
                   .moves_source
             : (consumes_owner ||
                !loom_low_allocation_live_range_assignment_live_at_point(
                    state->unit_liveness.storage_segments.entries,
                    state->unit_liveness.end_points,
                    state->unit_liveness.point_count, assignment, point)));
    // A surviving pointer carrier anchors the callee's borrow through result
    // publication. Its home is protected by call-clobber liveness, so argument
    // transport need not acquire another owner even when the carrier owns its
    // protection. Last-use carriers and owning fields still transfer.
    const bool borrows_source = !consume_source && value_type &&
                                loom_type_is_reference(*value_type) &&
                                loom_type_reference_ownership(*value_type) ==
                                    LOOM_REFERENCE_OWNERSHIP_BORROWED;
    loom_low_allocation_move_plan_append_assignment(
        &state->move_plan, from_abi ? &boundary : assignment, 0,
        from_abi ? assignment : &boundary, 0, assignment->location_count,
        consume_source   ? LOOM_LOW_MOVE_KIND_TRANSFER
        : borrows_source ? LOOM_LOW_MOVE_KIND_BORROW
                         : LOOM_LOW_MOVE_KIND_COPY,
        &raw_count);
  }
  IREE_RETURN_IF_ERROR(loom_low_allocation_move_plan_append_group(
      &state->move_plan, owner_op, point, point, raw_count, out_group,
      /*out_input_flags=*/NULL));
  return iree_ok_status();
}

// Reads the already collected call sites and their target convention rows.
// Capacity includes whole register views and declared call-packet cells.
static void loom_low_allocation_call_move_capacity(
    const loom_low_allocation_build_state_t* state,
    iree_host_size_t* total_count, iree_host_size_t* group_count,
    iree_host_size_t* boundary_count) {
  const loom_low_schedule_table_t* schedule = state->options->schedule;
  if (!state->options->call_contracts.query || !schedule) {
    return;
  }
  for (iree_host_size_t c = 0; c < schedule->call_node_count; ++c) {
    const loom_low_schedule_node_t* node =
        &schedule->nodes[schedule->call_node_indices[c]];
    const loom_low_call_contract_t* contract =
        state->options->call_contracts.query(
            state->options->call_contracts.user_data,
            loom_low_func_call_callee(node->op));
    for (uint16_t side = 0; side < 2; ++side) {
      const loom_low_allocation_abi_location_t* locations =
          side ? contract->results : contract->arguments;
      const uint16_t count =
          side ? iree_min(node->result_count, contract->result_count)
               : iree_min(node->operand_count, contract->argument_count);
      const loom_value_ordinal_t* ordinals =
          side ? loom_low_schedule_node_const_result_ordinals(node)
               : loom_low_schedule_node_const_operand_ordinals(node);
      const iree_host_size_t units = loom_low_allocation_boundary_unit_count(
          state, locations, ordinals, count);
      *total_count += units;
      *group_count = iree_max(*group_count, units);
      *boundary_count += count;
    }
  }
}

static iree_status_t loom_low_allocation_build_call_moves(
    loom_low_allocation_build_state_t* state) {
  const loom_low_schedule_table_t* schedule = state->options->schedule;
  if (!state->options->call_contracts.query || !schedule ||
      !schedule->call_node_count) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      state->arena, schedule->call_node_count, sizeof(*state->call_moves),
      (void**)&state->call_moves));
  for (iree_host_size_t c = 0; c < schedule->call_node_count; ++c) {
    const uint32_t node_index = schedule->call_node_indices[c];
    const loom_low_schedule_node_t* node = &schedule->nodes[node_index];
    const loom_low_call_contract_t* contract =
        state->options->call_contracts.query(
            state->options->call_contracts.user_data,
            loom_low_func_call_callee(node->op));
    loom_low_allocation_call_moves_t* call =
        &state->call_moves[state->call_move_count++];
    *call = (loom_low_allocation_call_moves_t){
        .source_ordinal = node_index,
        .argument_count = node->operand_count,
        .result_count = node->result_count,
    };
    const loom_liveness_operation_point_t* point = loom_liveness_operation_at(
        &state->liveness,
        state->move_plan.operation_indices_by_source_node[node_index]);
    for (uint16_t side = 0; side < 2; ++side) {
      const loom_low_allocation_abi_location_t* locations =
          side ? contract->results : contract->arguments;
      const uint16_t count =
          side ? iree_min(node->result_count, contract->result_count)
               : iree_min(node->operand_count, contract->argument_count);
      const loom_value_ordinal_t* ordinals =
          side ? loom_low_schedule_node_const_result_ordinals(node)
               : loom_low_schedule_node_const_operand_ordinals(node);
      // The complete move set protects register and packet-cell sources and
      // destinations, including identities and repeated argument sources.
      IREE_RETURN_IF_ERROR(loom_low_allocation_append_boundary_moves(
          state, node->op, point->end_point, locations, ordinals, count,
          side ? LOOM_LOW_ALLOCATION_BOUNDARY_DIRECTION_FROM_ABI
               : LOOM_LOW_ALLOCATION_BOUNDARY_DIRECTION_TO_ABI,
          side ? &call->results : &call->arguments));
    }
  }
  return iree_ok_status();
}

static const loom_low_schedule_node_t* loom_low_allocation_block_exit(
    const loom_low_schedule_table_t* schedule, iree_host_size_t block_index) {
  const loom_low_schedule_block_t* block = &schedule->blocks[block_index];
  if (block->node_count == 0) {
    return NULL;
  }
  const loom_low_schedule_node_t* node =
      &schedule->nodes[block->node_start + block->node_count - 1u];
  return loom_low_return_isa(node->op) ? node : NULL;
}

// Counts final register transport at every function exit. Storage ABI results
// remain target-owned and do not enter the parallel register move group.
static void loom_low_allocation_exit_move_capacity(
    const loom_low_allocation_build_state_t* state,
    iree_host_size_t* total_count, iree_host_size_t* group_count,
    iree_host_size_t* exit_count, iree_host_size_t* boundary_count) {
  const loom_low_schedule_table_t* schedule = state->options->schedule;
  if (!state->options->exit_locations || !schedule) {
    return;
  }
  for (iree_host_size_t block_index = 0; block_index < schedule->block_count;
       ++block_index) {
    const loom_low_schedule_node_t* node =
        loom_low_allocation_block_exit(schedule, block_index);
    if (!node) {
      continue;
    }
    ++*exit_count;
    const uint16_t count = (uint16_t)iree_min(
        node->operand_count, state->options->exit_location_count);
    const loom_value_ordinal_t* ordinals =
        loom_low_schedule_node_const_operand_ordinals(node);
    const iree_host_size_t units = loom_low_allocation_boundary_unit_count(
        state, state->options->exit_locations, ordinals, count);
    *total_count += units;
    *group_count = iree_max(*group_count, units);
    *boundary_count += count;
  }
}

static iree_status_t loom_low_allocation_build_exit_moves(
    loom_low_allocation_build_state_t* state,
    iree_host_size_t exit_move_capacity) {
  const loom_low_schedule_table_t* schedule = state->options->schedule;
  if (exit_move_capacity == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      state->arena, exit_move_capacity, sizeof(*state->exit_moves),
      (void**)&state->exit_moves));
  for (iree_host_size_t block_index = 0; block_index < schedule->block_count;
       ++block_index) {
    const loom_low_schedule_node_t* node =
        loom_low_allocation_block_exit(schedule, block_index);
    if (!node) {
      continue;
    }
    const uint32_t node_index = (uint32_t)(node - schedule->nodes);
    loom_low_allocation_exit_moves_t* exit =
        &state->exit_moves[state->exit_move_count++];
    *exit = (loom_low_allocation_exit_moves_t){
        .source_ordinal = node_index,
        .result_count = node->operand_count,
    };
    if (state->exit_move_count > 1) {
      IREE_ASSERT_LT(
          state->exit_moves[state->exit_move_count - 2].source_ordinal,
          exit->source_ordinal);
    }
    const uint16_t count = (uint16_t)iree_min(
        node->operand_count, state->options->exit_location_count);
    const loom_value_ordinal_t* ordinals =
        loom_low_schedule_node_const_operand_ordinals(node);
    const loom_liveness_operation_point_t* point = loom_liveness_operation_at(
        &state->liveness,
        state->move_plan.operation_indices_by_source_node[node_index]);
    IREE_RETURN_IF_ERROR(loom_low_allocation_append_boundary_moves(
        state, node->op, point->end_point, state->options->exit_locations,
        ordinals, count, LOOM_LOW_ALLOCATION_BOUNDARY_DIRECTION_TO_ABI,
        &exit->results));
  }
  IREE_ASSERT_EQ(state->exit_move_count, exit_move_capacity);
  return iree_ok_status();
}

// Structural moves consume final assignments. Their permutation index and
// sequencing workspace are private to this construction; only completed move
// rows and scratch-write indices survive in the allocation result.
static iree_status_t loom_low_allocation_build_moves(
    loom_low_allocation_build_state_t* state,
    iree_arena_allocator_t* decision_arena) {
  iree_host_size_t entry_unit_count = 0;
  for (iree_host_size_t i = 0; i < state->options->entry_location_count; ++i) {
    const loom_low_allocation_assignment_t* destination =
        loom_low_allocation_entry_destination(state, i);
    if (destination != NULL) {
      entry_unit_count += destination->location_count;
    }
  }
  iree_host_size_t call_unit_count = 0;
  iree_host_size_t call_group_capacity = 0;
  iree_host_size_t boundary_capacity = 0;
  loom_low_allocation_call_move_capacity(
      state, &call_unit_count, &call_group_capacity, &boundary_capacity);
  iree_host_size_t exit_unit_count = 0;
  iree_host_size_t exit_group_capacity = 0;
  iree_host_size_t exit_move_capacity = 0;
  loom_low_allocation_exit_move_capacity(
      state, &exit_unit_count, &exit_group_capacity, &exit_move_capacity,
      &boundary_capacity);
  const bool has_calls = state->options->call_contracts.query &&
                         state->options->schedule &&
                         state->options->schedule->call_node_count;
  if (state->placement.packet_move_group_count == 0 &&
      state->placement.edge_copy_group_count == 0 && entry_unit_count == 0 &&
      !has_calls && exit_move_capacity == 0) {
    return iree_ok_status();
  }
  if (boundary_capacity != 0 && state->preferences.instruction_use_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        decision_arena, boundary_capacity, sizeof(*state->boundary_anchors),
        (void**)&state->boundary_anchors));
  }
  const iree_arena_checkpoint_t scratch_checkpoint =
      iree_arena_checkpoint_save(decision_arena);
  const loom_low_allocation_move_plan_context_t move_plan_context = {
      .storage_spaces = state->options->move_storage_spaces,
      .descriptor_set = state->target.descriptor_set,
      .target_constraints = &state->target_constraints,
      .unit_liveness = &state->unit_liveness,
      .assignment_map = state->interval_assignment.assignment_map,
      .schedule = state->options->schedule,
  };
  const iree_host_size_t move_input_capacity =
      state->placement.branch_unit_count +
      state->placement.packet_move_unit_count + entry_unit_count +
      call_unit_count + exit_unit_count;
  const iree_host_size_t raw_group_capacity =
      iree_max(iree_max(iree_max(state->placement.max_move_group_unit_count,
                                 entry_unit_count),
                        call_group_capacity),
               exit_group_capacity);
  iree_status_t status = loom_low_allocation_move_plan_initialize(
      &move_plan_context, move_input_capacity, raw_group_capacity, state->arena,
      decision_arena, &state->move_plan);
  if (iree_status_is_ok(status) && entry_unit_count != 0) {
    status = loom_low_allocation_build_entry_moves(state);
  }
  if (iree_status_is_ok(status) && state->target_constraints.error_count == 0) {
    status = loom_low_allocation_build_call_moves(state);
  }
  if (iree_status_is_ok(status) && state->target_constraints.error_count == 0) {
    status = loom_low_allocation_build_exit_moves(state, exit_move_capacity);
  }
  if (iree_status_is_ok(status) && state->target_constraints.error_count == 0) {
    const loom_low_allocation_edge_copy_context_t edge_copy_context = {
        .flags = state->options->flags,
        .placement = &state->placement,
        .move_plan = &state->move_plan,
    };
    status = loom_low_allocation_edge_copy_plan_build(
        &edge_copy_context, state->arena, &state->edge_copy_plan);
  }
  if (iree_status_is_ok(status) && state->target_constraints.error_count == 0) {
    const loom_low_allocation_packet_move_context_t packet_move_context = {
        .placement = &state->placement,
        .move_plan = &state->move_plan,
    };
    status = loom_low_allocation_packet_move_plan_build(
        &packet_move_context, state->arena, &state->packet_move_plan);
  }
  iree_arena_checkpoint_restore(&scratch_checkpoint);
  return status;
}

static iree_status_t loom_low_allocation_index_retained_assignments(
    const loom_low_function_model_t* model,
    const loom_low_allocation_table_t* source_table,
    iree_arena_allocator_t* arena, loom_low_allocation_build_state_t* state) {
  IREE_ASSERT_ARGUMENT(source_table);
  IREE_ASSERT(source_table->module == model->context.module);
  IREE_ASSERT(source_table->function_op == model->context.function_op);
  IREE_ASSERT(source_table->target.descriptor_set ==
              model->context.target.descriptor_set);
  const loom_local_value_domain_t* value_domain = &model->context.value_domain;
  if (value_domain->value_count == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, value_domain->value_count,
      sizeof(*state->retained_assignments_by_value_ordinal),
      (void**)&state->retained_assignments_by_value_ordinal));
  memset(state->retained_assignments_by_value_ordinal, 0,
         value_domain->value_count *
             sizeof(*state->retained_assignments_by_value_ordinal));
  for (iree_host_size_t i = 0; i < source_table->assignment_count; ++i) {
    const loom_low_allocation_assignment_t* assignment =
        &source_table->assignments[i];
    const loom_value_ordinal_t value_ordinal =
        loom_local_value_domain_try_ordinal(value_domain, assignment->value_id);
    if (value_ordinal == LOOM_VALUE_ORDINAL_INVALID) {
      continue;
    }
    IREE_ASSERT(state->retained_assignments_by_value_ordinal[value_ordinal] ==
                NULL);
    state->retained_assignments_by_value_ordinal[value_ordinal] = assignment;
  }
  return iree_ok_status();
}

static iree_status_t loom_low_allocate_function_impl(
    const loom_low_function_model_t* model,
    const loom_low_allocation_options_t* options,
    const loom_low_allocation_table_t* retained_location_table,
    iree_arena_allocator_t* arena, loom_low_allocation_table_t* out_table,
    bool* out_locations_replayed) {
  if (out_locations_replayed != NULL) {
    *out_locations_replayed = false;
  }
  *out_table = (loom_low_allocation_table_t){
      .module = model->context.module,
      .function_op = model->context.function_op,
      .entry_preamble_end = model->context.requirements.entry_preamble_end,
      .entry_traffic_end = model->context.requirements.entry_traffic_end,
      .target = model->context.target,
      .storage_layout = model->context.requirements.storage_layout,
      .error_count = model->context.error_count,
      .cfg_graph = model->cfg_graph,
      .loop_forest = model->loop_forest,
  };
  const uint8_t allocation_mode =
      loom_low_function_allocation(model->context.function_op);
  IREE_ASSERT(
      allocation_mode == 0 || allocation_mode == LOOM_LOW_ALLOCATION_VIRTUAL,
      "allocation synthesis requires an admitted virtual function");
  if (model->context.error_count != 0) {
    return iree_ok_status();
  }
  IREE_ASSERT(
      loom_local_value_domain_is_acquired(&model->context.value_domain));
  IREE_ASSERT(iree_any_bit_set(model->context.value_domain.flags,
                               LOOM_LOCAL_VALUE_DOMAIN_FLAG_REGION_TREE));

  iree_arena_allocator_t decision_arena;
  iree_arena_initialize(arena->block_pool, &decision_arena);
  loom_low_allocation_options_t resolved_options;
  iree_status_t status = iree_ok_status();
  if (options->entry_value_count != 0) {
    status = loom_low_allocation_resolve_entry_locations(
        model, options, &decision_arena, &resolved_options);
    options = &resolved_options;
  }
  loom_low_allocation_build_state_t state = {
      .module = model->context.module,
      .options = options,
      .arena = arena,
      .body = model->context.body,
      .function_op = model->context.function_op,
      .target = model->context.target,
  };
  iree_arena_initialize(arena->block_pool, &state.spill_analysis.arena);
  if (iree_status_is_ok(status) && retained_location_table != NULL) {
    status = loom_low_allocation_index_retained_assignments(
        model, retained_location_table, &decision_arena, &state);
  }
  if (iree_status_is_ok(status)) {
    status = loom_low_allocation_target_constraints_initialize(
        model->context.module, model->context.function_op, &state.target,
        options->budgets, options->budget_count, options->reserved_ranges,
        options->reserved_range_count,
        retained_location_table == NULL ? options->emitter
                                        : (iree_diagnostic_emitter_t){0},
        arena, &state.target_constraints);
  }

  const loom_local_value_domain_t* value_domain = &model->context.value_domain;
  const loom_liveness_order_t operation_order =
      options->schedule != NULL ? options->schedule->operation_order
                                : loom_liveness_order_empty();
  if (iree_status_is_ok(status) && state.target_constraints.error_count == 0) {
    status = loom_liveness_analyze_local_value_domain_with_dataflow(
        value_domain, &model->liveness_dataflow, operation_order, arena,
        &state.liveness);
  }
  if (iree_status_is_ok(status) && state.target_constraints.error_count == 0) {
    const loom_low_placement_pair_use_list_t placement_pair_uses =
        options->schedule != NULL ? options->schedule->placement_pair_uses
                                  : loom_low_placement_pair_use_list_empty();
    status = loom_low_allocation_placement_build(
        &state.target_constraints, &model->loop_nest, value_domain,
        model->context.storage_origins, &state.liveness, options->fixed_values,
        options->fixed_value_count, placement_pair_uses,
        options->instruction_preferences, arena, &decision_arena,
        &state.placement, &state.preferences);
  }
  if (iree_status_is_ok(status) && state.target_constraints.error_count == 0) {
    status = loom_low_allocation_unit_liveness_initialize(
        &state.target, &state.placement, value_domain, &state.liveness,
        &model->cfg_graph, &model->loop_nest, options->call_contracts, arena,
        &decision_arena, &state.unit_liveness);
  }
  if (iree_status_is_ok(status) && state.target_constraints.error_count == 0) {
    status = loom_low_allocation_unit_liveness_retain_storage(
        &state.unit_liveness, &state.liveness, &state.placement, arena,
        &decision_arena);
  }
  if (iree_status_is_ok(status) && state.target_constraints.error_count == 0) {
    status = loom_low_allocation_refine_destructive_reuse(
        &state.unit_liveness, &state.liveness, &state.placement, arena);
  }
  if (iree_status_is_ok(status) && state.target_constraints.error_count == 0) {
    status = loom_low_allocation_concat_affinity_build(
        state.target.descriptor_set, &state.placement, &state.liveness,
        &state.unit_liveness, &decision_arena, &state.concat_affinity);
  }
  if (iree_status_is_ok(status) && state.target_constraints.error_count == 0 &&
      (options->storage_leases.record_count != 0 ||
       iree_any_bit_set(state.placement.storage.flags,
                        LOOM_LOW_PLACEMENT_STORAGE_FLAG_CONCAT))) {
    status = loom_low_allocation_content_identity_initialize(
        &state.placement, &state.unit_liveness, &decision_arena,
        &state.content_identity);
    state.unit_liveness.content_identity = &state.content_identity;
  }
  if (iree_status_is_ok(status) && state.target_constraints.error_count == 0) {
    loom_low_allocation_unit_liveness_propagate_storage_relations(
        &state.unit_liveness, &state.placement);
  }
  if (iree_status_is_ok(status) && state.target_constraints.error_count == 0) {
    status = loom_low_allocation_target_constraints_finalize_fixed_values(
        &state.target_constraints, &state.liveness, &state.unit_liveness,
        arena);
  }
  if (iree_status_is_ok(status) && state.target_constraints.error_count == 0) {
    if (state.unit_liveness.write_interference != NULL) {
      for (iree_host_size_t i = 0;
           i < state.target_constraints.fixed_value_count; ++i) {
        const loom_low_allocation_resolved_fixed_value_t* fixed =
            &state.target_constraints.fixed_values[i];
        const loom_low_allocation_storage_origin_t origin =
            loom_low_allocation_write_interference_storage_origin_for_value_ordinal(
                state.unit_liveness.write_interference, fixed->value_ordinal);
        loom_low_allocation_write_interference_note_fixed(
            state.unit_liveness.write_interference, origin, &fixed->assignment);
      }
    }
    status = loom_low_allocation_write_interference_finalize(
        state.unit_liveness.write_interference, &state.liveness,
        &model->cfg_graph, &state.placement, &state.unit_liveness,
        &decision_arena, arena);
  }
  if (iree_status_is_ok(status) && state.target_constraints.error_count == 0) {
    status = loom_low_allocation_physical_domains_build(
        &state.target_constraints, &state.liveness, &state.unit_liveness,
        &state.placement, &decision_arena, &state.physical_domains);
  }
  if (iree_status_is_ok(status) && state.target_constraints.error_count == 0) {
    status = loom_low_allocation_interval_plan_build(
        state.target.descriptor_set, &state.liveness, &state.unit_liveness,
        &state.placement, state.preferences.forwarded_argument_numbers,
        &decision_arena, &state.interval_plan);
  }
  const iree_arena_checkpoint_t interval_assignment_checkpoint =
      iree_arena_checkpoint_save(arena);
  if (iree_status_is_ok(status) && state.target_constraints.error_count == 0) {
    status = loom_low_allocation_storage_lease_state_initialize(
        &options->storage_leases, model->context.module,
        model->context.function_op, value_domain, &state.liveness,
        &state.content_identity, &state.unit_liveness, arena, &decision_arena,
        &state.storage_leases);
  }
  if (iree_status_is_ok(status) && state.target_constraints.error_count == 0) {
    const loom_low_allocation_search_strategy_t search_strategy =
        retained_location_table != NULL
            ? LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_RETAINED_LOCATIONS
            : LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_FIRST_FIT;
    const loom_low_allocation_interval_assignment_context_t
        interval_assignment_context =
            loom_low_allocation_make_interval_assignment_context(
                &state, model, search_strategy,
                /*fragmentation_repair_reg_classes=*/(iree_bitmap_t){0}, arena,
                &state.target_constraints, &state.storage_leases,
                /*spill_traffic_exclusive_limit=*/NULL);
    status = loom_low_allocation_interval_assignment_build(
        &interval_assignment_context, &decision_arena,
        &state.interval_assignment);
  }
  // A complete pressure-efficient coloring must improve predicted spill
  // traffic before replacing first-fit. The comparison attempt stops as soon
  // as it reaches the retained coloring's traffic.
  if (retained_location_table == NULL && iree_status_is_ok(status) &&
      !state.options->has_allocation_repair &&
      ((state.target_constraints.error_count == 0 &&
        state.interval_assignment.spill_count != 0) ||
       loom_low_allocation_failure_is_present(
           &state.target_constraints.failure))) {
    status = loom_low_allocation_try_alternative_assignment(
        &state, model, value_domain,
        LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_PRESSURE_EFFICIENCY,
        LOOM_LOW_ALLOCATION_ALTERNATIVE_POLICY_SPILL_TRAFFIC,
        state.options->residency,
        /*fragmentation_repair_reg_classes=*/(iree_bitmap_t){0},
        /*residency_repair_frontiers_by_reg_class=*/NULL,
        /*baseline_numbering=*/NULL, &interval_assignment_checkpoint,
        &decision_arena);
  }
  // Physical numbering can permute independent ranges but cannot separate
  // overlap-connected aggregates. Recolor a successful first-fit assignment
  // only when that topology fixes a nonzero instruction cost, and retain the
  // alternative only when it lowers that bound without worsening any current
  // preference or register-class extent.
  if (retained_location_table == NULL && iree_status_is_ok(status) &&
      state.target_constraints.error_count == 0 &&
      state.interval_assignment.spill_count == 0 &&
      state.interval_assignment.spill_plan_count == 0 &&
      state.interval_plan.order.has_packable_aggregates &&
      state.preferences.instruction_use_count != 0) {
    const loom_low_allocation_numbering_context_t numbering_context = {
        .placement = &state.placement,
        .preferences = &state.preferences,
        .target_constraints = &state.target_constraints,
        .entry_locations = options->entry_locations,
        .entry_location_count = options->entry_location_count,
        .unit_liveness = &state.unit_liveness,
        .interval_assignment = &state.interval_assignment,
        .storage_leases = &state.storage_leases,
    };
    const iree_host_size_t reg_class_count =
        state.target.descriptor_set->reg_class_count;
    iree_bitmap_t repair_reg_classes = {.bit_count = reg_class_count};
    if (reg_class_count != 0) {
      const iree_host_size_t word_count =
          iree_bitmap_calculate_words(reg_class_count);
      status = iree_arena_allocate_array(&decision_arena, word_count,
                                         sizeof(*repair_reg_classes.words),
                                         (void**)&repair_reg_classes.words);
      if (iree_status_is_ok(status)) {
        memset(repair_reg_classes.words, 0,
               word_count * sizeof(*repair_reg_classes.words));
      }
    }
    loom_low_allocation_numbering_analysis_t baseline_numbering = {0};
    if (iree_status_is_ok(status)) {
      status = loom_low_allocation_numbering_analyze(
          &numbering_context, repair_reg_classes, &decision_arena,
          &baseline_numbering);
    }
    if (iree_status_is_ok(status) &&
        baseline_numbering.unavoidable_instruction_cost != 0 &&
        iree_bitmap_any_set(repair_reg_classes)) {
      status = loom_low_allocation_try_alternative_assignment(
          &state, model, value_domain,
          LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_FRAGMENTATION_REPAIR,
          LOOM_LOW_ALLOCATION_ALTERNATIVE_POLICY_NUMBERING_COST,
          state.options->residency, repair_reg_classes,
          /*residency_repair_frontiers_by_reg_class=*/NULL, &baseline_numbering,
          &interval_assignment_checkpoint, &decision_arena);
    }
  }
  // First-fit can scatter scalar intervals across low registers and push wide
  // aggregates over a residency cliff even when scheduled peak liveness fits in
  // a higher occupancy tier. Recolor zero-spill assignments when fragmentation
  // lost a residency tier, retaining the alternative only when it recovers a
  // strictly higher tier with zero spills and no per-resource tier regression.
  if (retained_location_table == NULL && iree_status_is_ok(status) &&
      state.target_constraints.error_count == 0 &&
      state.interval_assignment.spill_count == 0 &&
      state.interval_assignment.spill_plan_count == 0 &&
      state.interval_plan.order.has_packable_aggregates &&
      !loom_target_residency_model_is_empty(state.options->residency.model)) {
    const loom_target_residency_view_t residency = state.options->residency;
    const iree_host_size_t direct_resource_count =
        residency.model->direct_resources.resource_count;
    const iree_host_size_t reg_class_count =
        state.target.descriptor_set->reg_class_count;
    if (direct_resource_count != 0 &&
        direct_resource_count <= reg_class_count) {
      uint32_t* peak_units = NULL;
      status = iree_arena_allocate_array(&decision_arena, direct_resource_count,
                                         sizeof(*peak_units),
                                         (void**)&peak_units);
      if (iree_status_is_ok(status)) {
        memset(peak_units, 0, direct_resource_count * sizeof(*peak_units));
        for (iree_host_size_t i = 0; i < state.liveness.pressure_summary_count;
             ++i) {
          const loom_liveness_pressure_summary_t* summary =
              &state.liveness.pressure_summaries[i];
          if (summary->value_class.type_kind != LOOM_TYPE_REGISTER) {
            continue;
          }
          const uint16_t class_id = summary->value_class.register_class_id;
          if (class_id < direct_resource_count) {
            peak_units[class_id] = summary->peak_live_units;
          }
        }
        const uint32_t* baseline_extents =
            state.target_constraints.max_assigned_location_end_by_reg_class;
        const uint32_t baseline_tier = loom_target_residency_evaluate_tier(
            residency, baseline_extents, direct_resource_count);
        const uint32_t peak_tier = loom_target_residency_evaluate_tier(
            residency, peak_units, direct_resource_count);
        if (baseline_tier < peak_tier) {
          iree_bitmap_t repair_reg_classes = {.bit_count = reg_class_count};
          const iree_host_size_t word_count =
              iree_bitmap_calculate_words(reg_class_count);
          status = iree_arena_allocate_array(&decision_arena, word_count,
                                             sizeof(*repair_reg_classes.words),
                                             (void**)&repair_reg_classes.words);
          if (iree_status_is_ok(status)) {
            memset(repair_reg_classes.words, 0,
                   word_count * sizeof(*repair_reg_classes.words));
            for (iree_host_size_t c = 0; c < direct_resource_count; ++c) {
              if (baseline_extents[c] > peak_units[c] &&
                  loom_target_residency_evaluate_tier_with_direct_resource_override(
                      residency, peak_units, (uint16_t)c,
                      baseline_extents[c]) < peak_tier) {
                iree_bitmap_set(repair_reg_classes, c);
              }
            }
            if (!iree_bitmap_any_set(repair_reg_classes)) {
              for (iree_host_size_t c = 0; c < direct_resource_count; ++c) {
                if (baseline_extents[c] > peak_units[c]) {
                  iree_bitmap_set(repair_reg_classes, c);
                }
              }
            }
            if (iree_bitmap_any_set(repair_reg_classes)) {
              uint32_t* repair_frontiers = NULL;
              status = iree_arena_allocate_array(
                  &decision_arena, reg_class_count, sizeof(*repair_frontiers),
                  (void**)&repair_frontiers);
              if (iree_status_is_ok(status)) {
                memset(repair_frontiers, 0,
                       reg_class_count * sizeof(*repair_frontiers));
                bool has_frontier = false;
                for (iree_host_size_t c = 0; c < direct_resource_count; ++c) {
                  if (!iree_bitmap_test(repair_reg_classes, c) ||
                      loom_low_reg_class_uses_explicit_physical_registers(
                          &state.target.descriptor_set->reg_classes[c])) {
                    continue;
                  }
                  const loom_target_residency_cliff_range_t range =
                      residency.model->direct_resources.cliff_ranges[c];
                  uint32_t frontier = peak_units[c];
                  if (range.count != 0) {
                    const loom_target_residency_cliff_t* cliffs =
                        &residency.model->direct_resources.cliffs[range.start];
                    const iree_host_size_t cliff_index =
                        loom_target_residency_cliff_start_below_tier(
                            cliffs, range.count, peak_tier);
                    if (cliff_index < range.count &&
                        cliffs[cliff_index].cliff_units > 1) {
                      frontier = cliffs[cliff_index].cliff_units - 1u;
                    }
                  }
                  if (frontier != 0) {
                    repair_frontiers[c] = frontier;
                    has_frontier = true;
                  }
                }
                if (has_frontier) {
                  const loom_target_residency_view_t repair_residency =
                      loom_target_residency_view_with_bounds(
                          residency.model, peak_tier, residency.required_tier);
                  status = loom_low_allocation_try_alternative_assignment(
                      &state, model, value_domain,
                      LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_RESIDENCY_REPAIR,
                      LOOM_LOW_ALLOCATION_ALTERNATIVE_POLICY_RESIDENCY_TIER,
                      repair_residency, repair_reg_classes, repair_frontiers,
                      /*baseline_numbering=*/NULL,
                      &interval_assignment_checkpoint, &decision_arena);
                }
              }
            }
          }
        }
      }
    }
  }
  // Required register values can fail placement through fragmentation just as
  // spillable values can. Their retained failure is provisional until the
  // alternative packing has also been considered.
  if (retained_location_table == NULL && iree_status_is_ok(status) &&
      state.interval_plan.order.has_packable_aggregates &&
      ((state.target_constraints.error_count == 0 &&
        state.interval_assignment.spill_count != 0) ||
       loom_low_allocation_failure_is_present(
           &state.target_constraints.failure))) {
    status = loom_low_allocation_try_alternative_assignment(
        &state, model, value_domain,
        LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_FRAGMENTATION_REPAIR,
        LOOM_LOW_ALLOCATION_ALTERNATIVE_POLICY_SPILL_TRAFFIC,
        state.options->residency,
        /*fragmentation_repair_reg_classes=*/(iree_bitmap_t){0},
        /*residency_repair_frontiers_by_reg_class=*/NULL,
        /*baseline_numbering=*/NULL, &interval_assignment_checkpoint,
        &decision_arena);
  }
  // First preserve the residency-aware packing above. If the initial snapshot
  // still requires memory traffic, compare a packing unconstrained by
  // provisional tiers. Repaired snapshots retain the ordinary packing policy
  // instead of repeating whole-coloring exploration for each inserted spill.
  // Both attempts reuse the same analyses and enforce the same hard capacity;
  // the second may replace the first only by reducing reconstruction-aware
  // spill traffic. A zero-traffic incumbent has nothing left to improve.
  if (retained_location_table == NULL && iree_status_is_ok(status) &&
      !state.options->has_allocation_repair &&
      state.interval_plan.order.has_packable_aggregates &&
      !loom_target_residency_model_is_empty(state.options->residency.model) &&
      ((state.target_constraints.error_count == 0 &&
        state.interval_assignment.spill_traffic_bytes != 0) ||
       loom_low_allocation_failure_is_present(
           &state.target_constraints.failure))) {
    status = loom_low_allocation_try_alternative_assignment(
        &state, model, value_domain,
        LOOM_LOW_ALLOCATION_SEARCH_STRATEGY_FRAGMENTATION_REPAIR,
        LOOM_LOW_ALLOCATION_ALTERNATIVE_POLICY_SPILL_TRAFFIC,
        /*residency=*/(loom_target_residency_view_t){0},
        /*fragmentation_repair_reg_classes=*/(iree_bitmap_t){0},
        /*residency_repair_frontiers_by_reg_class=*/NULL,
        /*baseline_numbering=*/NULL, &interval_assignment_checkpoint,
        &decision_arena);
  }
  // Only reconstruction flags are needed by the next repair. Release spill
  // costs as soon as the last trial has finished comparing assignments.
  uint8_t* rematerialization_flags = NULL;
  if (iree_status_is_ok(status) &&
      state.spill_analysis.rematerialization_flags != NULL) {
    status = iree_arena_allocate_array(arena, value_domain->value_count,
                                       sizeof(*rematerialization_flags),
                                       (void**)&rematerialization_flags);
    if (iree_status_is_ok(status)) {
      memcpy(rematerialization_flags,
             state.spill_analysis.rematerialization_flags,
             value_domain->value_count);
    }
  }
  iree_arena_deinitialize(&state.spill_analysis.arena);

  // Backedge placement belongs to the final physical assignment. Spill repair
  // rewrites the IR and rebuilds the frame, so relocating a provisional spill
  // assignment would be discarded.
  const bool locations_replayed =
      retained_location_table == NULL ||
      (!state.interval_assignment.retained_location_replay_failed &&
       state.target_constraints.error_count == 0 &&
       !loom_low_allocation_failure_is_present(
           &state.target_constraints.failure));
  const bool assignment_is_final =
      locations_replayed && state.interval_assignment.spill_plan_count == 0 &&
      state.interval_assignment.spill_count == 0;
  if (retained_location_table == NULL && iree_status_is_ok(status) &&
      state.target_constraints.error_count == 0 && assignment_is_final) {
    const iree_arena_checkpoint_t relocation_checkpoint =
        iree_arena_checkpoint_save(&decision_arena);
    const loom_low_allocation_loop_edge_relocation_context_t
        loop_edge_relocation_context = {
            .module = state.module,
            .body = state.body,
            .loop_nest = &model->loop_nest,
            .descriptor_set = state.target.descriptor_set,
            .liveness = &state.liveness,
            .value_domain = &model->context.value_domain,
            .placement = &state.placement,
            .target_constraints = &state.target_constraints,
            .unit_liveness = &state.unit_liveness,
            .storage_leases = &state.storage_leases,
            .assignments = state.interval_assignment.assignments,
            .assignment_count = state.interval_assignment.assignment_count,
            .assignment_indices_by_value_ordinal =
                state.interval_assignment.assignment_indices_by_value_ordinal,
            .arena = &decision_arena,
        };
    loom_low_allocation_loop_edge_relocation_result_t
        loop_edge_relocation_result = {0};
    status = loom_low_allocation_loop_edge_relocate(
        &loop_edge_relocation_context, &loop_edge_relocation_result);
    iree_arena_checkpoint_restore(&relocation_checkpoint);
  }
  if (iree_status_is_ok(status) && state.target_constraints.error_count == 0 &&
      locations_replayed) {
    status =
        loom_low_allocation_storage_lease_state_finalize(&state.storage_leases);
  }
  if (iree_status_is_ok(status) && state.target_constraints.error_count == 0 &&
      locations_replayed) {
    const loom_low_allocation_copy_decision_context_t copy_decision_context = {
        .body = state.body,
        .descriptor_set = state.target.descriptor_set,
        .assignment_map = state.interval_assignment.assignment_map,
    };
    status = loom_low_allocation_copy_decision_plan_build(
        &copy_decision_context, arena, &state.copy_decision_plan);
  }
  // Final structural moves also belong to the final physical assignment. A
  // provisional spill assignment may report false cycle-scratch conflicts
  // against registers that repair will release.
  if (iree_status_is_ok(status) && state.target_constraints.error_count == 0 &&
      assignment_is_final) {
    status = loom_low_allocation_build_moves(&state, &decision_arena);
  }
  if (retained_location_table == NULL && iree_status_is_ok(status) &&
      state.target_constraints.error_count == 0 && assignment_is_final) {
    const loom_low_allocation_numbering_context_t numbering_context = {
        .placement = &state.placement,
        .preferences = &state.preferences,
        .target_constraints = &state.target_constraints,
        .entry_locations = options->entry_locations,
        .entry_location_count = options->entry_location_count,
        .unit_liveness = &state.unit_liveness,
        .interval_assignment = &state.interval_assignment,
        .storage_leases = &state.storage_leases,
        .moves = state.move_plan.moves,
        .move_count = state.move_plan.move_count,
        .boundary_anchors = state.boundary_anchors,
        .boundary_anchor_count = state.boundary_anchor_count,
    };
    status = loom_low_allocation_number_registers(&numbering_context,
                                                  &decision_arena);
  }
  if (locations_replayed && iree_status_is_ok(status) &&
      state.target_constraints.error_count == 0 &&
      state.interval_assignment.spill_plan_count != 0) {
    status = loom_liveness_retain_operation_index(&state.liveness, arena);
    if (iree_status_is_ok(status)) {
      status = loom_low_allocation_spill_plan_define_parts(
          value_domain, state.target.descriptor_set,
          state.interval_assignment.assignments,
          state.interval_assignment.spill_plans,
          state.interval_assignment.spill_plan_count, &decision_arena);
    }
  }
  iree_arena_deinitialize(&decision_arena);
  uint32_t* first_storage_release_action_by_node = NULL;
  if (locations_replayed && iree_status_is_ok(status) &&
      state.storage_leases.release_action_count != 0 &&
      iree_any_bit_set(
          options->flags,
          LOOM_LOW_ALLOCATION_FLAG_RETAIN_STORAGE_RELEASE_ACTION_INDEX)) {
    status = loom_low_storage_release_action_index_build(
        state.storage_leases.release_actions,
        state.storage_leases.release_action_count,
        state.storage_leases.lease_table->schedule->node_count, arena,
        &first_storage_release_action_by_node);
  }

  loom_low_allocation_table_t table = {0};
  if (locations_replayed && iree_status_is_ok(status)) {
    table = (loom_low_allocation_table_t){
        .module = model->context.module,
        .function_op = model->context.function_op,
        .entry_preamble_end = model->context.requirements.entry_preamble_end,
        .entry_traffic_end = model->context.requirements.entry_traffic_end,
        .target = state.target,
        .storage_transport = options->storage_transport,
        .storage_layout = model->context.requirements.storage_layout,
        .call_boundaries = model->context.requirements.call_boundaries,
        .liveness = state.liveness,
        .register_requirements = model->register_requirements,
        .rematerialization_flags = rematerialization_flags,
        .storage_segments = state.unit_liveness.storage_segments.entries,
        .placement = state.placement,
        .fixed_values = state.target_constraints.fixed_values,
        .fixed_value_count = state.target_constraints.fixed_value_count,
        .allocation_mode =
            loom_low_function_allocation(model->context.function_op),
        .error_count = state.target_constraints.error_count,
        .assignments = state.interval_assignment.assignments,
        .assignment_count = state.interval_assignment.assignment_count,
        .physical_extents =
            {
                .ends_by_reg_class =
                    state.target_constraints
                        .max_assigned_location_end_by_reg_class,
                .fixed_ends_by_reg_class =
                    state.target_constraints
                        .max_fixed_location_end_by_reg_class,
                .count = state.target.descriptor_set->reg_class_count,
            },
        .assignment_indices_by_value_ordinal =
            state.interval_assignment.assignment_indices_by_value_ordinal,
        .unit_start_points = state.unit_liveness.start_points,
        .unit_end_points = state.interval_assignment.unit_end_points != NULL
                               ? state.interval_assignment.unit_end_points
                               : state.unit_liveness.end_points,
        .unit_point_count = state.unit_liveness.point_count,
        .spill_plans = state.interval_assignment.spill_plans,
        .spill_plan_count = state.interval_assignment.spill_plan_count,
        .retained_fixed_values =
            state.interval_assignment.retained_fixed_values,
        .remarks = state.interval_assignment.remarks,
        .remark_count = state.interval_assignment.remark_count,
        .failure = state.target_constraints.failure,
        .copy_decisions = state.copy_decision_plan.decisions,
        .copy_decision_count = state.copy_decision_plan.decision_count,
        .entry_moves = state.entry_moves,
        .edge_copies = state.edge_copy_plan.copies,
        .edge_copy_count = state.edge_copy_plan.copy_count,
        .first_coalesced_incoming_copy_by_value_ordinal =
            state.edge_copy_plan.first_coalesced_incoming_copy_by_value_ordinal,
        .edge_copy_groups = state.edge_copy_plan.groups,
        .edge_copy_group_count = state.edge_copy_plan.group_count,
        .packet_transfers = state.packet_move_plan.transfers,
        .packet_transfer_count = state.packet_move_plan.transfer_count,
        .packet_move_groups = state.packet_move_plan.groups,
        .packet_move_group_count = state.packet_move_plan.group_count,
        .call_moves = state.call_moves,
        .call_move_count = state.call_move_count,
        .exit_moves = state.exit_moves,
        .exit_move_count = state.exit_move_count,
        .moves = state.move_plan.moves,
        .move_count = state.move_plan.move_count,
        .scratch_move_indices = state.move_plan.scratch_move_indices,
        .move_storage = state.move_plan.storage,
        .move_storage_count = state.move_plan.storage_count,
        .packet_move_count = state.packet_move_plan.move_count,
        .storage_leases = options->storage_leases,
        .storage_lease_instances = state.storage_leases.instances,
        .storage_lease_instance_count = state.storage_leases.instance_count,
        .storage_lease_unit_index = state.storage_leases.unit_index,
        .storage_release_actions = state.storage_leases.release_actions,
        .storage_release_action_count =
            state.storage_leases.release_action_count,
        .first_storage_release_action_by_node =
            first_storage_release_action_by_node,
        .spill_count = state.interval_assignment.spill_count,
        .spill_traffic_bytes = state.interval_assignment.spill_traffic_bytes,
        .coalesced_copy_count = state.copy_decision_plan.coalesced_count,
        .materialized_copy_count = state.copy_decision_plan.materialized_count,
        .reserved_ranges = state.target_constraints.reserved_ranges,
        .reserved_range_count = state.target_constraints.reserved_range_count,
        .cfg_graph = model->cfg_graph,
        .loop_forest = model->loop_forest,
    };
  }
  if (locations_replayed && iree_status_is_ok(status)) {
    *out_table = table;
    if (out_locations_replayed != NULL) {
      *out_locations_replayed = true;
    }
  }
  return status;
}

iree_status_t loom_low_allocate_function(
    const loom_low_function_model_t* model,
    const loom_low_allocation_options_t* options, iree_arena_allocator_t* arena,
    loom_low_allocation_table_t* out_table) {
  return loom_low_allocate_function_impl(model, options, NULL, arena, out_table,
                                         NULL);
}

iree_status_t loom_low_allocation_try_replay_locations(
    const loom_low_function_model_t* model,
    const loom_low_allocation_options_t* options,
    const loom_low_allocation_table_t* source_table,
    iree_arena_allocator_t* arena, loom_low_allocation_table_t* out_table,
    bool* out_replayed) {
  *out_replayed = false;
  IREE_ASSERT_EQ(source_table->error_count, 0u);
  IREE_ASSERT_EQ(source_table->spill_plan_count, 0u);
  IREE_ASSERT_EQ(source_table->spill_count, 0u);
  return loom_low_allocate_function_impl(model, options, source_table, arena,
                                         out_table, out_replayed);
}
