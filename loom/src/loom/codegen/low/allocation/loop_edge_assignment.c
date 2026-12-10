// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/allocation/loop_edge_assignment.h"

#include "loom/codegen/low/allocation/live_range.h"
#include "loom/ir/module.h"

static iree_status_t loom_low_allocation_loop_edge_relocation_consumption_query(
    void* user_data, const loom_region_t* region,
    loom_consumption_region_query_t** out_query) {
  loom_low_allocation_loop_edge_relocation_state_t* state =
      (loom_low_allocation_loop_edge_relocation_state_t*)user_data;
  *out_query = &state->consumption_query;
  return iree_ok_status();
}

loom_low_allocation_edge_alias_context_t
loom_low_allocation_loop_edge_alias_context(
    loom_low_allocation_loop_edge_relocation_state_t* state) {
  return (loom_low_allocation_edge_alias_context_t){
      .placement = state->context->placement,
      .liveness = state->context->liveness,
      .unit_liveness = state->context->unit_liveness,
      .consumption_query =
          loom_low_allocation_loop_edge_relocation_consumption_query,
      .user_data = state,
  };
}

iree_status_t loom_low_allocation_loop_edge_member_fits(
    const loom_low_allocation_loop_edge_relocation_context_t* context,
    const loom_liveness_interval_t* interval,
    const loom_low_allocation_assignment_t* proposed, bool* out_fits) {
  loom_low_allocation_class_capacity_t capacity = {0};
  IREE_RETURN_IF_ERROR(loom_low_allocation_target_constraints_interval_capacity(
      context->target_constraints, context->liveness, context->placement,
      interval, &capacity));
  *out_fits =
      loom_low_allocation_target_constraints_location_range_fits_capacity(
          context->descriptor_set, &capacity, proposed->location_kind,
          proposed->location_base, proposed->location_count) &&
      proposed->location_base %
              loom_low_allocation_live_range_interval_alignment(
                  context->descriptor_set, context->liveness,
                  context->placement->operand_constraints_by_interval,
                  interval) ==
          0;
  return iree_ok_status();
}

bool loom_low_allocation_loop_edge_storage_conflicts(
    const loom_low_allocation_loop_edge_relocation_context_t* context,
    const loom_low_allocation_assignment_t* proposed,
    const loom_value_id_t* ignored_fixed_values,
    iree_host_size_t ignored_fixed_value_count) {
  return loom_low_allocation_target_constraints_fixed_storage_conflicts(
             context->target_constraints, context->unit_liveness, proposed,
             ignored_fixed_values, ignored_fixed_value_count) ||
         loom_low_allocation_target_constraints_reserved_range_conflicts(
             context->target_constraints, proposed->descriptor_reg_class_id,
             proposed->location_kind, proposed->location_base,
             proposed->location_count) ||
         loom_low_allocation_storage_lease_state_find_conflict(
             context->storage_leases, context->descriptor_set,
             context->liveness, proposed, NULL, 0,
             LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FORBIDDEN);
}

static loom_low_allocation_storage_origin_t
loom_low_allocation_loop_edge_write_origin(
    const loom_low_allocation_loop_edge_relocation_state_t* state,
    const loom_low_allocation_assignment_t* assignment) {
  const loom_value_ordinal_t value_ordinal =
      loom_module_value_ordinal_scratch_lookup(state->context->module,
                                               assignment->value_id);
  return loom_low_allocation_write_interference_storage_origin_for_value_ordinal(
      state->context->unit_liveness->write_interference, value_ordinal);
}

bool loom_low_allocation_loop_edge_write_conflicts(
    loom_low_allocation_loop_edge_relocation_state_t* state,
    const loom_low_allocation_loop_edge_candidate_t* candidates,
    iree_host_size_t candidate_count, const uint8_t* enabled,
    const loom_low_allocation_assignment_t* evictions,
    iree_host_size_t eviction_count) {
  if (state->write_proposal.bases == NULL) {
    return false;
  }
  loom_low_allocation_write_interference_t* interference =
      state->context->unit_liveness->write_interference;
  const loom_low_allocation_write_assignment_map_t write_assignments =
      loom_low_allocation_write_assignment_map_from_value_map(
          &state->assignment_map);
  loom_low_allocation_write_proposal_reset(&state->write_proposal);
  for (iree_host_size_t i = 0; i < candidate_count; ++i) {
    if (enabled != NULL && !enabled[i]) {
      continue;
    }
    const uint32_t destination = candidates[i].destination_assignment_index;
    const int64_t offset =
        (int64_t)candidates[i].assignment.location_base -
        state->context->assignments[destination].location_base;
    uint32_t member = destination;
    do {
      const loom_low_allocation_assignment_t* assignment =
          &state->context->assignments[member];
      loom_low_allocation_write_proposal_add(
          interference,
          loom_low_allocation_loop_edge_write_origin(state, assignment),
          assignment, (uint32_t)((int64_t)assignment->location_base + offset),
          &state->write_proposal);
      member = state->groups.next_members[member];
    } while (member != destination);
  }
  for (iree_host_size_t i = 0; i < eviction_count; ++i) {
    loom_low_allocation_write_proposal_add(
        interference,
        loom_low_allocation_loop_edge_write_origin(state, &evictions[i]),
        &evictions[i], evictions[i].location_base, &state->write_proposal);
  }
  return loom_low_allocation_write_proposal_conflicts(
      interference, &write_assignments, &state->write_proposal);
}

void loom_low_allocation_loop_edge_relocation_apply_candidate(
    const loom_low_allocation_loop_edge_relocation_state_t* state,
    const loom_low_allocation_loop_edge_candidate_t* candidate) {
  const int64_t offset =
      (int64_t)candidate->assignment.location_base -
      state->context->assignments[candidate->destination_assignment_index]
          .location_base;
  uint32_t member_index = candidate->destination_assignment_index;
  do {
    loom_low_allocation_assignment_t* member =
        &state->context->assignments[member_index];
    member->location_base = (uint32_t)((int64_t)member->location_base + offset);
    member_index = state->groups.next_members[member_index];
  } while (member_index != candidate->destination_assignment_index);
}
