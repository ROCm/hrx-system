// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/allocation/loop_edge_projection.h"

#include <string.h>

#include "loom/codegen/low/allocation/live_range.h"
#include "loom/codegen/low/allocation/storage.h"
#include "loom/ir/module.h"
#include "loom/ops/low/ops.h"
#include "loom/util/adaptive_sort.h"

// A physical window supplied by lanes of one register group. Keys
// order registers by shared linear storage namespace and then by register.
typedef struct loom_low_projection_window_t {
  // First target register, inclusive.
  uint64_t first;
  // Last target register, inclusive.
  uint64_t last;
  // Index of the translation owning this window.
  uint32_t candidate_index;
} loom_low_projection_window_t;

static bool loom_low_projection_window_less(
    const loom_low_projection_window_t* lhs,
    const loom_low_projection_window_t* rhs) {
  return lhs->first < rhs->first;
}

LOOM_DEFINE_ADAPTIVE_SORT(loom_low_projection_window_sort,
                          loom_low_projection_window_t,
                          loom_low_projection_window_less)

// A header transaction stores one translation per moving component. All source
// registers stay in place, so lookups read the assigned layout until commit.
typedef struct loom_low_projection_plan_t {
  // Assignment, placement, alias, and ownership facts for this function.
  loom_low_allocation_loop_edge_relocation_state_t* state;
  // Block whose arguments receive the projected register lanes.
  const loom_block_t* header;
  // Backedge relations in header argument order.
  const loom_low_placement_relation_t* const* edges;
  // One-based translation index by representative. Zero is unvisited and
  // UINT32_MAX marks a component that cannot be supplied by one register group.
  uint32_t* candidate_numbers;
  // Rigid translations in discovery order.
  loom_low_allocation_loop_edge_candidate_t* candidates;
  // Target windows in physical order during interference checks.
  loom_low_projection_window_t* windows;
  // Number of proposed translations.
  uint32_t count;
} loom_low_projection_plan_t;

static const loom_low_placement_relation_t* loom_low_projection_member_edge(
    const loom_low_projection_plan_t* plan,
    const loom_low_allocation_assignment_t* member) {
  const loom_value_t* value =
      loom_module_value(plan->state->context->module, member->value_id);
  return loom_value_is_block_arg(value) &&
                 loom_value_def_block(value) == plan->header
             ? plan->edges[loom_value_def_index(value)]
             : NULL;
}

// A native result defines a register group. A block argument of the latch
// receives its own group on entry, irrespective of which predecessor supplied
// it. Slices can hand either group to the header without moving its source.
static uint32_t loom_low_projection_producer(
    const loom_low_allocation_loop_edge_relocation_state_t* state,
    const loom_low_placement_relation_t* edge) {
  const loom_low_allocation_loop_edge_relocation_context_t* context =
      state->context;
  const uint32_t* indices = context->assignment_indices_by_value_ordinal;
  const uint32_t source_index = indices[edge->source_ordinal];
  if (!iree_bitmap_test(state->groups.coalesced_scalar_slices, source_index) ||
      !loom_low_placement_relation_can_alias(edge) || edge->unit_count != 1 ||
      edge->source_unit_offset || edge->result_unit_offset) {
    return UINT32_MAX;
  }
  const loom_low_allocation_assignment_t* destination =
      &context->assignments[indices[edge->result_ordinal]];
  const loom_low_allocation_assignment_t* source =
      &context->assignments[source_index];
  if (destination->unit_count != 1 || destination->location_count != 1 ||
      destination->location_kind != source->location_kind ||
      destination->descriptor_reg_class_id != source->descriptor_reg_class_id) {
    return UINT32_MAX;
  }
  const loom_op_t* slice =
      loom_value_def_op(loom_module_value(context->module, source->value_id));
  const loom_value_id_t producer_id = loom_low_slice_source(slice);
  const loom_value_t* producer =
      loom_module_value(context->module, producer_id);
  if (loom_value_is_block_arg(producer)
          ? loom_value_def_block(producer) != edge->op->parent_block
          : !loom_low_op_isa(loom_value_def_op(producer))) {
    return UINT32_MAX;
  }
  return indices[loom_module_value_ordinal_scratch_lookup(context->module,
                                                          producer_id)];
}

static uint64_t loom_low_projection_register_key(
    const loom_low_descriptor_set_t* descriptor_set, uint16_t reg_class,
    uint32_t base) {
  return ((uint64_t)loom_low_reg_class_storage_key(descriptor_set, reg_class)
          << 32) |
         base;
}

// Coalesced non-edge aliases form a connected span. A scalar handoff proves
// exactly one unit of that span. Duplicate lanes cannot cover missing units.
static uint32_t loom_low_projection_collect_group(
    loom_low_projection_plan_t* plan,
    const loom_low_placement_relation_t* anchor, uint32_t producer,
    uint8_t* covered) {
  const loom_low_allocation_loop_edge_relocation_context_t* context =
      plan->state->context;
  const uint32_t* indices = context->assignment_indices_by_value_ordinal;
  const uint32_t destination_index = indices[anchor->result_ordinal];
  const uint32_t source_index = indices[anchor->source_ordinal];
  const loom_low_allocation_assignment_t* destination =
      &context->assignments[destination_index];
  const int64_t shift =
      (int64_t)context->assignments[source_index].location_base -
      destination->location_base;
  uint32_t first = destination->location_base;
  uint64_t end = (uint64_t)first + 1;
  uint32_t member_index = destination_index;
  do {
    const loom_low_allocation_assignment_t* member =
        &context->assignments[member_index];
    if (member->location_kind != destination->location_kind ||
        member->descriptor_reg_class_id !=
            destination->descriptor_reg_class_id ||
        member->unit_count != member->location_count) {
      return 0;
    }
    first = iree_min(first, member->location_base);
    end =
        iree_max(end, (uint64_t)member->location_base + member->location_count);
    member_index = plan->state->groups.next_members[member_index];
  } while (member_index != destination_index);
  const uint64_t width = end - first;
  if (width < 2 || width > plan->header->arg_count) {
    return 0;
  }
  memset(covered, 0, width);
  uint32_t covered_count = 0;
  uint32_t edge_count = 0;
  do {
    const loom_low_allocation_assignment_t* member =
        &context->assignments[member_index];
    const loom_low_placement_relation_t* edge =
        loom_low_projection_member_edge(plan, member);
    if (edge) {
      if (edge != anchor &&
          (loom_low_projection_producer(plan->state, edge) != producer ||
           (int64_t)context->assignments[indices[edge->source_ordinal]]
                       .location_base -
                   member->location_base !=
               shift)) {
        return 0;
      }
      const uint32_t unit = member->location_base - first;
      covered_count += !covered[unit];
      covered[unit] = 1;
      ++edge_count;
    }
    member_index = plan->state->groups.next_members[member_index];
  } while (member_index != destination_index);
  if (covered_count != width) {
    return 0;
  }

  const uint64_t key = loom_low_projection_register_key(
      context->descriptor_set, destination->descriptor_reg_class_id,
      (uint32_t)((int64_t)first + shift));
  plan->windows[plan->count] = (loom_low_projection_window_t){
      .first = key, .last = key + width - 1, .candidate_index = plan->count};
  loom_low_allocation_loop_edge_candidate_t* candidate =
      &plan->candidates[plan->count++];
  *candidate = (loom_low_allocation_loop_edge_candidate_t){
      .destination_assignment_index = destination_index,
      .source_assignment_index = source_index,
      .assignment = *destination};
  candidate->assignment.location_base =
      context->assignments[source_index].location_base;
  return edge_count;
}

static uint32_t loom_low_projection_candidate_number(
    const loom_low_projection_plan_t* plan, uint32_t assignment_index) {
  const uint32_t number =
      plan->candidate_numbers[plan->state->groups
                                  .representatives[assignment_index]];
  return number == UINT32_MAX ? 0 : number;
}

static loom_low_allocation_assignment_t loom_low_projection_translated(
    const loom_low_projection_plan_t* plan, uint32_t assignment_index) {
  const loom_low_allocation_assignment_t* assignments =
      plan->state->context->assignments;
  loom_low_allocation_assignment_t result = assignments[assignment_index];
  const uint32_t number =
      loom_low_projection_candidate_number(plan, assignment_index);
  if (number) {
    const loom_low_allocation_loop_edge_candidate_t* candidate =
        &plan->candidates[number - 1];
    result.location_base +=
        candidate->assignment.location_base -
        assignments[candidate->destination_assignment_index].location_base;
  }
  return result;
}

static bool loom_low_projection_preserves_relation(
    const loom_low_projection_plan_t* plan,
    const loom_low_placement_relation_t* relation, const loom_op_t* backedge) {
  const bool hard =
      iree_any_bit_set(relation->flags, LOOM_LOW_PLACEMENT_RELATION_FLAG_HARD);
  if (!hard &&
      !(relation->cause == LOOM_LOW_PLACEMENT_CAUSE_LOW_BRANCH &&
        relation->op == backedge) &&
      relation->cause != LOOM_LOW_PLACEMENT_CAUSE_SCHEDULE_PAIR_AFFINITY &&
      relation->cause != LOOM_LOW_PLACEMENT_CAUSE_EDGE_PAIR_AFFINITY) {
    return true;
  }
  const loom_low_allocation_loop_edge_relocation_context_t* context =
      plan->state->context;
  const uint32_t destination_index =
      context->assignment_indices_by_value_ordinal[relation->result_ordinal];
  const uint32_t source_index =
      context->assignment_indices_by_value_ordinal[relation->source_ordinal];
  if (destination_index == UINT32_MAX || source_index == UINT32_MAX) {
    return true;
  }
  if (!hard && !loom_low_allocation_storage_placement_relation_satisfied(
                   context->descriptor_set, relation,
                   &context->assignments[destination_index],
                   &context->assignments[source_index])) {
    return true;
  }
  const loom_low_allocation_assignment_t result =
      loom_low_projection_translated(plan, destination_index);
  const loom_low_allocation_assignment_t source =
      loom_low_projection_translated(plan, source_index);
  return loom_low_allocation_storage_placement_relation_satisfied(
      context->descriptor_set, relation, &result, &source);
}

static iree_status_t loom_low_projection_check_members(
    const loom_low_projection_plan_t* plan, const loom_op_t* backedge,
    bool* out_legal) {
  *out_legal = false;
  const loom_low_allocation_loop_edge_relocation_context_t* context =
      plan->state->context;
  const loom_low_placement_table_t* placement = context->placement;
  for (uint32_t i = 0; i < plan->count; ++i) {
    const uint32_t first = plan->candidates[i].destination_assignment_index;
    uint32_t index = first;
    do {
      const loom_low_allocation_assignment_t member =
          loom_low_projection_translated(plan, index);
      const loom_low_placement_relation_t* edge =
          loom_low_projection_member_edge(plan, &member);
      if ((edge && loom_low_projection_candidate_number(
                       plan, context->assignment_indices_by_value_ordinal
                                 [edge->source_ordinal])) ||
          loom_low_allocation_target_constraints_fixed_value_for_value(
              context->target_constraints, member.value_id) ||
          loom_low_allocation_storage_lease_state_value_has_records(
              context->storage_leases, context->liveness, member.value_id) ||
          loom_low_allocation_loop_edge_storage_conflicts(context, &member,
                                                          NULL, 0)) {
        return iree_ok_status();
      }
      const loom_value_ordinal_t ordinal =
          loom_module_value_ordinal_scratch_lookup(context->module,
                                                   member.value_id);
      bool fits = false;
      IREE_RETURN_IF_ERROR(loom_low_allocation_loop_edge_member_fits(
          context,
          loom_liveness_interval_for_value_ordinal(context->liveness, ordinal),
          &member, &fits));
      if (!fits) {
        return iree_ok_status();
      }
      const loom_low_placement_relation_range_t outputs =
          loom_low_placement_relation_range_for_value_ordinal(placement,
                                                              ordinal);
      for (uint32_t j = 0; j < outputs.count; ++j) {
        if (!loom_low_projection_preserves_relation(
                plan, &placement->relations[outputs.start + j], backedge)) {
          return iree_ok_status();
        }
      }
      const loom_low_placement_relation_range_t inputs =
          loom_low_placement_relation_range_for_source_value_ordinal(placement,
                                                                     ordinal);
      for (uint32_t j = 0; j < inputs.count; ++j) {
        if (!loom_low_projection_preserves_relation(
                plan,
                &placement
                     ->relations[placement->relation_indices_by_source_ordinal
                                     [inputs.start + j]],
                backedge)) {
          return iree_ok_status();
        }
      }
      index = plan->state->groups.next_members[index];
    } while (index != first);
  }
  *out_legal = true;
  return iree_ok_status();
}

// A stationary owner need only be tested against components whose proposed
// window intersects its storage. Only an actual backedge counterpart can use
// the path-sensitive handoff exception for a conflicting lifetime.
static iree_status_t loom_low_projection_check_owners(
    const loom_low_projection_plan_t* plan, bool* out_legal) {
  *out_legal = false;
  const loom_low_allocation_loop_edge_relocation_context_t* context =
      plan->state->context;
  const loom_low_allocation_unit_liveness_t* units = context->unit_liveness;
  const loom_low_allocation_edge_alias_context_t alias =
      loom_low_allocation_loop_edge_alias_context(plan->state);
  for (uint32_t owner_index = 0; owner_index < context->assignment_count;
       ++owner_index) {
    const loom_low_allocation_assignment_t* owner =
        &context->assignments[owner_index];
    if (owner->location_kind !=
            LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER ||
        loom_low_projection_candidate_number(plan, owner_index) ||
        loom_low_allocation_storage_assignment_uses_explicit_physical_register(
            context->descriptor_set, owner)) {
      continue;
    }
    const uint64_t first = loom_low_projection_register_key(
        context->descriptor_set, owner->descriptor_reg_class_id,
        owner->location_base);
    const uint64_t last = first + owner->location_count - 1;
    uint32_t lower = 0;
    uint32_t upper = plan->count;
    while (lower < upper) {
      const uint32_t middle = lower + (upper - lower) / 2;
      if (plan->windows[middle].last < first) {
        lower = middle + 1;
      } else {
        upper = middle;
      }
    }
    for (uint32_t window_index = lower;
         window_index < plan->count &&
         plan->windows[window_index].first <= last;
         ++window_index) {
      const uint32_t start =
          plan->candidates[plan->windows[window_index].candidate_index]
              .destination_assignment_index;
      uint32_t member_index = start;
      do {
        const loom_low_allocation_assignment_t member =
            loom_low_projection_translated(plan, member_index);
        if (loom_low_allocation_live_range_assignments_conflict(
                context->descriptor_set, units->storage_segments.entries,
                units->start_points, units->end_points, units->point_count,
                &member, owner, units->content_identity)) {
          const loom_low_placement_relation_t* edge =
              loom_low_projection_member_edge(plan, &member);
          if (!edge || context->assignment_indices_by_value_ordinal
                               [edge->source_ordinal] != owner_index) {
            return iree_ok_status();
          }
          bool allowed = false;
          IREE_RETURN_IF_ERROR(
              loom_low_allocation_edge_alias_allows_counterpart_overlap(
                  &alias,
                  loom_liveness_interval_for_value_ordinal(
                      context->liveness, edge->result_ordinal),
                  edge, owner, 0, 1, &allowed));
          if (!allowed) {
            return iree_ok_status();
          }
        }
        member_index = plan->state->groups.next_members[member_index];
      } while (member_index != start);
    }
  }
  *out_legal = true;
  return iree_ok_status();
}

iree_status_t loom_low_allocation_loop_edge_project_register_lanes(
    loom_low_allocation_loop_edge_relocation_state_t* state,
    const loom_block_t* header, const loom_op_t* backedge,
    const loom_low_placement_relation_t* const* edges,
    iree_host_size_t* out_count) {
  *out_count = 0;
  if (!state->groups.coalesced_scalar_slices.words || header->arg_count < 2) {
    return iree_ok_status();
  }
  const loom_low_allocation_loop_edge_relocation_context_t* context =
      state->context;
  loom_low_projection_plan_t plan = {
      .state = state, .header = header, .edges = edges};
  uint8_t* covered = NULL;
  uint32_t edge_count = 0;
  for (uint16_t i = 0; i < header->arg_count; ++i) {
    const loom_low_placement_relation_t* edge = edges[i];
    if (!edge) {
      continue;
    }
    const uint32_t destination_index =
        context->assignment_indices_by_value_ordinal[edge->result_ordinal];
    const uint32_t source_index =
        context->assignment_indices_by_value_ordinal[edge->source_ordinal];
    if (state->groups.next_members[destination_index] == destination_index ||
        context->assignments[destination_index].location_base ==
            context->assignments[source_index].location_base) {
      continue;
    }
    const uint32_t representative =
        state->groups.representatives[destination_index];
    if (plan.candidate_numbers && plan.candidate_numbers[representative]) {
      continue;
    }
    const uint32_t producer = loom_low_projection_producer(state, edge);
    if (producer == UINT32_MAX) {
      continue;
    }
    if (!plan.candidate_numbers) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          state->scratch_arena, context->assignment_count,
          sizeof(*plan.candidate_numbers), (void**)&plan.candidate_numbers));
      memset(plan.candidate_numbers, 0,
             context->assignment_count * sizeof(*plan.candidate_numbers));
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          state->scratch_arena, header->arg_count / 2, sizeof(*plan.candidates),
          (void**)&plan.candidates));
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          state->scratch_arena, header->arg_count / 2, sizeof(*plan.windows),
          (void**)&plan.windows));
      IREE_RETURN_IF_ERROR(
          iree_arena_allocate_array(state->scratch_arena, header->arg_count,
                                    sizeof(*covered), (void**)&covered));
    }
    const uint32_t supplied =
        loom_low_projection_collect_group(&plan, edge, producer, covered);
    plan.candidate_numbers[representative] = supplied ? plan.count : UINT32_MAX;
    edge_count += supplied;
  }
  if (!edge_count) {
    return iree_ok_status();
  }
  loom_low_projection_window_sort(plan.windows, plan.count);
  for (uint32_t i = 1; i < plan.count; ++i) {
    if (plan.windows[i].first <= plan.windows[i - 1].last) {
      return iree_ok_status();
    }
  }
  bool legal = false;
  IREE_RETURN_IF_ERROR(
      loom_low_projection_check_members(&plan, backedge, &legal));
  if (!legal) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_low_projection_check_owners(&plan, &legal));
  if (!legal || loom_low_allocation_loop_edge_write_conflicts(
                    state, plan.candidates, plan.count, NULL, NULL, 0)) {
    return iree_ok_status();
  }

  for (uint32_t i = 0; i < plan.count; ++i) {
    loom_low_allocation_loop_edge_relocation_apply_candidate(
        state, &plan.candidates[i]);
  }
  *out_count = edge_count;
  return iree_ok_status();
}
