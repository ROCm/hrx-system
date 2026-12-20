// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/allocation/coalescing.h"

#include "loom/codegen/low/allocation/concat_affinity.h"
#include "loom/codegen/low/allocation/concat_reservation.h"
#include "loom/codegen/low/allocation/edge_alias.h"
#include "loom/codegen/low/allocation/live_range.h"
#include "loom/codegen/low/allocation/physical_domains.h"
#include "loom/codegen/low/allocation/storage.h"
#include "loom/codegen/low/schedule/types.h"
#include "loom/codegen/low/storage_relation.h"
#include "loom/ir/module.h"

static bool loom_low_allocation_coalescing_value_ordinal_for_value(
    const loom_low_allocation_coalescing_context_t* context,
    loom_value_id_t value_id, loom_value_ordinal_t* out_value_ordinal) {
  return loom_low_allocation_assignment_map_value_ordinal_for_value(
      context->assignment_map, value_id, out_value_ordinal);
}

static const loom_low_allocation_assignment_t*
loom_low_allocation_coalescing_current_assignment_for_value_ordinal(
    const loom_low_allocation_coalescing_context_t* context,
    loom_value_ordinal_t value_ordinal) {
  return loom_low_allocation_assignment_map_assignment_for_value_ordinal(
      context->assignment_map, value_ordinal, NULL);
}

static iree_status_t loom_low_allocation_coalescing_value_ordinal_for_interval(
    const loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval,
    loom_value_ordinal_t* out_value_ordinal) {
  loom_value_ordinal_t value_ordinal = LOOM_VALUE_ORDINAL_INVALID;
  if (!loom_low_allocation_coalescing_value_ordinal_for_value(
          context, interval->value_id, &value_ordinal)) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "low allocation interval value %u is outside the local value domain",
        (unsigned)interval->value_id);
  }
  *out_value_ordinal = value_ordinal;
  return iree_ok_status();
}

static bool loom_low_allocation_coalescing_unit_ranges_overlap(
    uint32_t lhs_offset, uint32_t lhs_count, uint32_t rhs_offset,
    uint32_t rhs_count, uint32_t* out_overlap_offset) {
  const uint64_t lhs_end = (uint64_t)lhs_offset + lhs_count;
  const uint64_t rhs_end = (uint64_t)rhs_offset + rhs_count;
  const uint32_t overlap_offset =
      lhs_offset > rhs_offset ? lhs_offset : rhs_offset;
  const uint64_t overlap_end = lhs_end < rhs_end ? lhs_end : rhs_end;
  if ((uint64_t)overlap_offset >= overlap_end) {
    return false;
  }
  *out_overlap_offset = overlap_offset;
  return true;
}

// Edge placement may make counterpart values overlap in the linear interval
// space even when the edge handoff makes them mutually exclusive. Reuse is safe
// for yield edges, where the source is consumed by the edge itself. Branch and
// initial scf.for iter_arg edges can forward an outer value that remains live
// after the destination block/loop argument. In those cases overlap is only
// ignorable when the source has no use reachable after the edge handoff.
static iree_status_t
loom_low_allocation_coalescing_can_ignore_relation_counterpart_conflict(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval,
    const loom_low_placement_relation_t* relation,
    const loom_low_allocation_assignment_t* counterpart,
    uint32_t destination_unit_offset, uint32_t destination_unit_count,
    bool* out_can_ignore) {
  *out_can_ignore = false;
  if (!loom_low_allocation_live_range_assignment_overlaps_interval(counterpart,
                                                                   interval)) {
    return iree_ok_status();
  }
  const loom_low_allocation_edge_alias_context_t edge_alias_context = {
      .placement = context->placement,
      .liveness = context->liveness,
      .unit_liveness = context->search_context->unit_liveness,
      .consumption_query = context->consumption_query,
      .user_data = context->user_data,
  };
  bool edge_allows_overlap = false;
  IREE_RETURN_IF_ERROR(
      loom_low_allocation_edge_alias_allows_counterpart_overlap(
          &edge_alias_context, interval, relation, counterpart,
          destination_unit_offset, destination_unit_count,
          &edge_allows_overlap));
  if (edge_allows_overlap ||
      loom_low_placement_cause_is_edge(relation->cause)) {
    *out_can_ignore = edge_allows_overlap;
    return iree_ok_status();
  }
  *out_can_ignore = !loom_low_allocation_live_range_values_overlap(
      context->liveness, interval->value_id, interval->start_point,
      interval->end_point, counterpart->value_id, counterpart->start_point,
      counterpart->end_point);
  return iree_ok_status();
}

static iree_status_t
loom_low_allocation_coalescing_select_ignored_counterpart_value(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval,
    const loom_low_placement_relation_t* relation,
    const loom_low_allocation_assignment_t* counterpart,
    const loom_value_id_t* counterpart_value_id,
    uint32_t destination_unit_offset, uint32_t destination_unit_count,
    const loom_value_id_t** out_ignored_value_ids,
    uint16_t* out_ignored_value_count) {
  *out_ignored_value_ids = NULL;
  *out_ignored_value_count = 0;
  bool can_ignore_counterpart = false;
  IREE_RETURN_IF_ERROR(
      loom_low_allocation_coalescing_can_ignore_relation_counterpart_conflict(
          context, interval, relation, counterpart, destination_unit_offset,
          destination_unit_count, &can_ignore_counterpart));
  if (can_ignore_counterpart) {
    *out_ignored_value_ids = counterpart_value_id;
    *out_ignored_value_count = 1;
  }
  return iree_ok_status();
}

// Returns whether the semantic SSA value itself has a direct use after
// |consuming_op|. Tied-result successors are distinct SSA identities and are
// intentionally not followed.
static iree_status_t
loom_low_allocation_coalescing_value_units_have_direct_use_after_clobber(
    const loom_low_allocation_coalescing_context_t* context,
    const loom_op_t* consuming_op, loom_value_ordinal_t value_ordinal,
    uint32_t unit_offset, uint32_t unit_count, bool* out_has_use) {
  *out_has_use = false;
  const loom_value_id_t value_id =
      loom_low_placement_value_id(context->placement, value_ordinal);
  const loom_low_schedule_node_t* consuming_node =
      context->schedule != NULL
          ? loom_low_schedule_node_for_op(context->schedule, consuming_op)
          : NULL;
  IREE_ASSERT(context->schedule == NULL || consuming_node != NULL);
  loom_consumption_region_query_t* region_query = NULL;
  loom_consumption_use_after_query_t use_after_query = {0};
  bool use_after_query_ready = false;
  const loom_value_t* value =
      loom_module_value(context->placement->module, value_id);
  const loom_use_t* use = NULL;
  loom_value_for_each_use(value, use) {
    const loom_op_t* use_op = loom_use_user_op(*use);
    const uint16_t operand_index = loom_use_operand_index(*use);
    if (!loom_low_storage_operand_may_read_unit_range(
            context->placement->module, use_op, operand_index, unit_offset,
            unit_count)) {
      continue;
    }

    // Pressure scheduling can reorder independent operations within a block,
    // so same-block source order does not establish whether a use observes the
    // pre-clobber value. Cross-block order remains a dynamic CFG question.
    bool use_after_clobber = use_op == consuming_op;
    if (!use_after_clobber &&
        use_op->parent_block == consuming_op->parent_block) {
      if (context->schedule != NULL) {
        const loom_low_schedule_node_t* use_node =
            loom_low_schedule_node_for_op(context->schedule, use_op);
        IREE_ASSERT(use_node != NULL);
        use_after_clobber =
            use_node->scheduled_ordinal >= consuming_node->scheduled_ordinal;
      } else {
        use_after_clobber =
            use_op->block_ordinal >= consuming_op->block_ordinal;
      }
    } else if (!use_after_clobber) {
      if (!use_after_query_ready) {
        IREE_RETURN_IF_ERROR(context->consumption_query(
            context->user_data, consuming_op->parent_block->parent_region,
            &region_query));
        IREE_RETURN_IF_ERROR(loom_consumption_use_after_query_prepare(
            region_query, consuming_op->parent_block,
            consuming_op->block_ordinal + 1, value_id, /*flags=*/0,
            &use_after_query));
        use_after_query_ready = true;
      }
      use_after_clobber =
          loom_consumption_use_after_query_contains(&use_after_query, *use);
    }
    if (use_after_clobber) {
      *out_has_use = true;
      return iree_ok_status();
    }
  }
  return iree_ok_status();
}

// Returns whether the concrete units owned by |value_ordinal| have a use after
// |consuming_op|. Tied results continue the same storage under a new SSA
// identity and are followed transitively.
static iree_status_t
loom_low_allocation_coalescing_storage_units_have_use_after_clobber(
    const loom_low_allocation_coalescing_context_t* context,
    const loom_op_t* consuming_op, loom_value_ordinal_t value_ordinal,
    uint32_t unit_offset, uint32_t unit_count, bool* out_has_use) {
  IREE_RETURN_IF_ERROR(
      loom_low_allocation_coalescing_value_units_have_direct_use_after_clobber(
          context, consuming_op, value_ordinal, unit_offset, unit_count,
          out_has_use));
  if (*out_has_use) {
    return iree_ok_status();
  }

  // A tied result continues to own its operand's concrete units. Follow exact
  // unit mappings so a later use of the newer SSA value still preserves the
  // original copy source. Tied-result relations follow SSA definition order
  // and cannot form cycles.
  const loom_low_placement_relation_range_t tied_range =
      loom_low_placement_relation_range_for_source_value_ordinal(
          context->placement, value_ordinal);
  for (uint32_t i = 0; i < tied_range.count; ++i) {
    const uint32_t relation_index =
        context->placement
            ->relation_indices_by_source_ordinal[tied_range.start + i];
    const loom_low_placement_relation_t* relation =
        &context->placement->relations[relation_index];
    if (relation->cause != LOOM_LOW_PLACEMENT_CAUSE_TIED_RESULT) {
      continue;
    }
    uint32_t overlap_offset = 0;
    if (!loom_low_allocation_coalescing_unit_ranges_overlap(
            unit_offset, unit_count, relation->source_unit_offset,
            relation->unit_count, &overlap_offset)) {
      continue;
    }
    const uint64_t query_end = (uint64_t)unit_offset + unit_count;
    const uint64_t relation_end =
        (uint64_t)relation->source_unit_offset + relation->unit_count;
    const uint32_t overlap_count =
        (uint32_t)((query_end < relation_end ? query_end : relation_end) -
                   overlap_offset);
    const uint32_t result_unit_offset =
        relation->result_unit_offset +
        (overlap_offset - relation->source_unit_offset);
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_coalescing_storage_units_have_use_after_clobber(
            context, consuming_op, relation->result_ordinal, result_unit_offset,
            overlap_count, out_has_use));
    if (*out_has_use) {
      return iree_ok_status();
    }
  }
  return iree_ok_status();
}

static iree_status_t
loom_low_allocation_coalescing_transfer_source_live_at_tied_definition(
    const loom_low_allocation_coalescing_context_t* context,
    const loom_low_placement_relation_t* tied_relation,
    const loom_low_placement_relation_t* copy_relation,
    loom_value_id_t* out_copy_source_id, bool* out_copy_source_live) {
  *out_copy_source_id = LOOM_VALUE_ID_INVALID;
  *out_copy_source_live = false;
  if (!copy_relation) {
    return iree_ok_status();
  }
  *out_copy_source_id = loom_low_placement_value_id(
      context->placement, copy_relation->source_ordinal);

  uint32_t overlap_offset = 0;
  if (!loom_low_allocation_coalescing_unit_ranges_overlap(
          copy_relation->result_unit_offset, copy_relation->unit_count,
          tied_relation->source_unit_offset, tied_relation->unit_count,
          &overlap_offset)) {
    return iree_ok_status();
  }
  const uint64_t copy_end =
      (uint64_t)copy_relation->result_unit_offset + copy_relation->unit_count;
  const uint64_t tied_end =
      (uint64_t)tied_relation->source_unit_offset + tied_relation->unit_count;
  const uint32_t overlap_count =
      (uint32_t)((copy_end < tied_end ? copy_end : tied_end) - overlap_offset);
  const uint32_t source_unit_offset =
      copy_relation->source_unit_offset +
      (overlap_offset - copy_relation->result_unit_offset);
  const loom_liveness_interval_t* tied_result_interval =
      loom_liveness_interval_for_value_ordinal(context->liveness,
                                               tied_relation->result_ordinal);
  IREE_ASSERT_ARGUMENT(tied_result_interval);
  if (!loom_low_allocation_unit_liveness_storage_component_live_at_point(
          context->search_context->unit_liveness, context->liveness,
          context->placement, copy_relation->source_ordinal, source_unit_offset,
          overlap_count, tied_result_interval->start_point)) {
    return iree_ok_status();
  }
  return loom_low_allocation_coalescing_storage_units_have_use_after_clobber(
      context, tied_relation->op, copy_relation->source_ordinal,
      source_unit_offset, overlap_count, out_copy_source_live);
}

static bool loom_low_allocation_coalescing_storage_alias_relation(
    const loom_low_placement_relation_t* relation) {
  if (!loom_low_placement_relation_can_alias(relation)) {
    return false;
  }
  switch (relation->cause) {
    case LOOM_LOW_PLACEMENT_CAUSE_LOW_COPY:
    case LOOM_LOW_PLACEMENT_CAUSE_LOW_MOVE:
    case LOOM_LOW_PLACEMENT_CAUSE_LOW_SLICE:
    case LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT:
      return true;
    default:
      return false;
  }
}

static bool loom_low_allocation_coalescing_value_id_is_listed(
    const loom_value_id_t* value_ids, uint16_t value_count,
    loom_value_id_t value_id) {
  for (uint16_t i = 0; i < value_count; ++i) {
    if (value_ids[i] == value_id) {
      return true;
    }
  }
  return false;
}

static iree_status_t loom_low_allocation_coalescing_append_unique_value_id(
    loom_value_id_t* value_ids, uint16_t value_capacity, uint16_t* value_count,
    loom_value_id_t value_id) {
  if (loom_low_allocation_coalescing_value_id_is_listed(value_ids, *value_count,
                                                        value_id)) {
    return iree_ok_status();
  }
  if (*value_count >= value_capacity) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "low allocation ignored-value list exhausted");
  }
  value_ids[(*value_count)++] = value_id;
  return iree_ok_status();
}

static bool loom_low_allocation_coalescing_try_append_unique_value_id(
    loom_value_id_t* value_ids, uint16_t value_capacity, uint16_t* value_count,
    loom_value_id_t value_id) {
  if (loom_low_allocation_coalescing_value_id_is_listed(value_ids, *value_count,
                                                        value_id)) {
    return true;
  }
  if (*value_count >= value_capacity) {
    return false;
  }
  value_ids[(*value_count)++] = value_id;
  return true;
}

static iree_status_t
loom_low_allocation_coalescing_append_ignored_counterpart_value(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval,
    const loom_low_placement_relation_t* relation,
    const loom_low_allocation_assignment_t* counterpart,
    const loom_value_id_t* counterpart_value_id,
    uint32_t destination_unit_offset, uint32_t destination_unit_count,
    loom_value_id_t* ignored_value_ids, uint16_t ignored_value_capacity,
    uint16_t* ignored_value_count) {
  const loom_value_id_t* selected_value_ids = NULL;
  uint16_t selected_value_count = 0;
  IREE_RETURN_IF_ERROR(
      loom_low_allocation_coalescing_select_ignored_counterpart_value(
          context, interval, relation, counterpart, counterpart_value_id,
          destination_unit_offset, destination_unit_count, &selected_value_ids,
          &selected_value_count));
  for (uint16_t i = 0; i < selected_value_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_allocation_coalescing_append_unique_value_id(
        ignored_value_ids, ignored_value_capacity, ignored_value_count,
        selected_value_ids[i]));
  }
  return iree_ok_status();
}

static bool loom_low_allocation_coalescing_exact_storage_alias_relation(
    const loom_low_allocation_coalescing_context_t* context,
    const loom_low_placement_relation_t* relation) {
  if (!loom_low_placement_relation_can_alias(relation) ||
      relation->kind != LOOM_LOW_PLACEMENT_RELATION_SAME_STORAGE ||
      relation->result_unit_offset != 0 || relation->source_unit_offset != 0) {
    return false;
  }
  const loom_liveness_interval_t* result_interval =
      loom_liveness_interval_for_value_ordinal(context->liveness,
                                               relation->result_ordinal);
  const loom_liveness_interval_t* source_interval =
      loom_liveness_interval_for_value_ordinal(context->liveness,
                                               relation->source_ordinal);
  return result_interval && source_interval &&
         loom_liveness_value_class_equal(result_interval->value_class,
                                         source_interval->value_class) &&
         relation->unit_count == result_interval->unit_count &&
         relation->unit_count == source_interval->unit_count;
}

static iree_status_t
loom_low_allocation_coalescing_try_append_dead_exact_storage_alias(
    loom_low_allocation_coalescing_context_t* context,
    const loom_op_t* anchor_op, uint32_t clobber_point,
    loom_value_ordinal_t alias_ordinal, loom_value_id_t* ignored_value_ids,
    uint16_t ignored_value_capacity, uint16_t* ignored_value_count) {
  const loom_value_id_t alias_id =
      loom_low_placement_value_id(context->placement, alias_ordinal);
  if (loom_low_allocation_coalescing_value_id_is_listed(
          ignored_value_ids, *ignored_value_count, alias_id)) {
    return iree_ok_status();
  }
  const loom_liveness_interval_t* alias_interval =
      loom_liveness_interval_for_value_ordinal(context->liveness,
                                               alias_ordinal);
  if (alias_interval == NULL) {
    return iree_ok_status();
  }
  bool has_use_after_clobber = false;
  if (loom_low_allocation_unit_liveness_storage_component_live_at_point(
          context->search_context->unit_liveness, context->liveness,
          context->placement, alias_ordinal, 0, alias_interval->unit_count,
          clobber_point)) {
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_coalescing_value_units_have_direct_use_after_clobber(
            context, anchor_op, alias_ordinal, 0, alias_interval->unit_count,
            &has_use_after_clobber));
  }
  if (!has_use_after_clobber) {
    loom_low_allocation_coalescing_try_append_unique_value_id(
        ignored_value_ids, ignored_value_capacity, ignored_value_count,
        alias_id);
  }
  return iree_ok_status();
}

static iree_status_t
loom_low_allocation_coalescing_collect_dead_exact_storage_aliases(
    loom_low_allocation_coalescing_context_t* context,
    const loom_op_t* anchor_op, uint32_t clobber_point,
    loom_value_id_t* ignored_value_ids, uint16_t ignored_value_capacity,
    uint16_t* ignored_value_count) {
  for (uint16_t i = 0; i < *ignored_value_count; ++i) {
    loom_value_ordinal_t value_ordinal = LOOM_VALUE_ORDINAL_INVALID;
    if (!loom_low_allocation_coalescing_value_ordinal_for_value(
            context, ignored_value_ids[i], &value_ordinal)) {
      continue;
    }

    const loom_low_placement_relation_range_t result_range =
        loom_low_placement_relation_range_for_value_ordinal(context->placement,
                                                            value_ordinal);
    for (uint32_t j = 0; j < result_range.count; ++j) {
      const loom_low_placement_relation_t* relation =
          &context->placement->relations[result_range.start + j];
      if (!loom_low_allocation_coalescing_exact_storage_alias_relation(
              context, relation)) {
        continue;
      }
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_coalescing_try_append_dead_exact_storage_alias(
              context, anchor_op, clobber_point, relation->source_ordinal,
              ignored_value_ids, ignored_value_capacity, ignored_value_count));
    }

    const loom_low_placement_relation_range_t source_range =
        loom_low_placement_relation_range_for_source_value_ordinal(
            context->placement, value_ordinal);
    for (uint32_t j = 0; j < source_range.count; ++j) {
      const uint32_t relation_index =
          context->placement
              ->relation_indices_by_source_ordinal[source_range.start + j];
      const loom_low_placement_relation_t* relation =
          &context->placement->relations[relation_index];
      if (!loom_low_allocation_coalescing_exact_storage_alias_relation(
              context, relation)) {
        continue;
      }
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_coalescing_try_append_dead_exact_storage_alias(
              context, anchor_op, clobber_point, relation->result_ordinal,
              ignored_value_ids, ignored_value_capacity, ignored_value_count));
    }
  }
  return iree_ok_status();
}

static bool loom_low_allocation_coalescing_assignment_unit_span_fits(
    const loom_low_allocation_assignment_t* assignment, uint32_t unit_offset,
    uint32_t unit_count) {
  return unit_offset <= assignment->location_count &&
         unit_count <= assignment->location_count - unit_offset &&
         assignment->location_base <= UINT32_MAX - unit_offset;
}

// An indirect loop preference can only use free storage. Stronger transfer
// relations may pay for a lease release or move a conflicting assignment.
typedef enum loom_low_coalescing_policy_e {
  LOOM_LOW_COALESCE_IF_FREE,
  LOOM_LOW_COALESCE_ALLOW_RELEASE,
  LOOM_LOW_COALESCE_ALLOW_RELOCATION,
} loom_low_coalescing_policy_t;

static iree_status_t loom_low_allocation_coalescing_append_interval_at_location(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval, uint16_t descriptor_reg_class_id,
    loom_low_allocation_location_kind_t location_kind, uint32_t location_base,
    uint32_t unit_count, const loom_value_id_t* ignored_value_ids,
    uint16_t ignored_value_count,
    const loom_value_id_t* ignored_storage_lease_value_ids,
    uint16_t ignored_storage_lease_value_count,
    loom_low_coalescing_policy_t policy,
    const loom_low_allocation_content_identity_t* shared_content,
    bool* out_assigned) {
  *out_assigned = false;
  if (location_base > UINT32_MAX - unit_count) {
    return iree_ok_status();
  }
  loom_low_allocation_class_capacity_t capacity = {0};
  IREE_RETURN_IF_ERROR(loom_low_allocation_target_constraints_interval_capacity(
      context->target_constraints, context->liveness, context->placement,
      interval, &capacity));
  if (!loom_low_allocation_storage_reg_classes_share(
          context->search_context->descriptor_set,
          capacity.descriptor_reg_class_id, descriptor_reg_class_id)) {
    return iree_ok_status();
  }
  if (!loom_low_allocation_target_constraints_location_range_fits_capacity(
          context->search_context->descriptor_set, &capacity, location_kind,
          location_base, unit_count)) {
    return iree_ok_status();
  }
  const uint32_t alignment = loom_low_allocation_live_range_interval_alignment(
      context->search_context->descriptor_set,
      context->search_context->liveness,
      context->search_context->placement->operand_constraints_by_interval,
      interval);
  const loom_low_reg_class_t* reg_class =
      &context->search_context->descriptor_set
           ->reg_classes[capacity.descriptor_reg_class_id];
  // Physical IDs name declared views; the capacity check validates their
  // ordered units. Only linear register locations have numeric alignment.
  if (!loom_low_reg_class_uses_explicit_physical_registers(reg_class) &&
      location_base % alignment != 0) {
    return iree_ok_status();
  }
  const loom_value_ordinal_t value_ordinal =
      loom_module_value_ordinal_scratch_lookup(context->search_context->module,
                                               interval->value_id);
  const loom_low_allocation_assignment_t assignment = {
      .value_id = interval->value_id,
      .descriptor_reg_class_id = descriptor_reg_class_id,
      .start_point =
          context->search_context->unit_liveness->values[value_ordinal]
              .acquisition_start_point,
      .end_point =
          loom_low_allocation_live_range_interval_storage_end_point(interval),
      .unit_count = interval->unit_count,
      .location_kind = location_kind,
      .location_base = location_base,
      .location_count = unit_count,
  };
  // Coalesced assignments commit through the normal append path, which records
  // release actions for storage leases that can be legally released here.
  bool conflicts = loom_low_allocation_search_location_conflicts(
      context->search_context, interval, descriptor_reg_class_id, location_kind,
      location_base, unit_count, ignored_value_ids, ignored_value_count,
      ignored_storage_lease_value_ids, ignored_storage_lease_value_count,
      policy == LOOM_LOW_COALESCE_IF_FREE
          ? LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FORBIDDEN
          : LOOM_LOW_ALLOCATION_STORAGE_RELEASE_ALLOWED,
      shared_content);
  if (conflicts && policy == LOOM_LOW_COALESCE_ALLOW_RELOCATION &&
      context->try_relocate_blocker != NULL) {
    bool relocated = false;
    IREE_RETURN_IF_ERROR(context->try_relocate_blocker(
        context->user_data, interval, &assignment, ignored_value_ids,
        ignored_value_count, ignored_storage_lease_value_ids,
        ignored_storage_lease_value_count, &relocated));
    conflicts = !relocated;
  }
  if (conflicts) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(context->append_assignment(
      context->user_data, &assignment, ignored_storage_lease_value_ids,
      ignored_storage_lease_value_count));
  *out_assigned = true;
  return iree_ok_status();
}

static iree_status_t loom_low_allocation_coalescing_append_relation_interval(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval,
    const loom_low_placement_relation_t* relation,
    const loom_value_id_t* ignored_value_ids, uint16_t ignored_value_count,
    bool* out_assigned) {
  *out_assigned = false;
  if (relation->result_unit_offset > interval->unit_count ||
      relation->unit_count >
          interval->unit_count - relation->result_unit_offset) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "allocation placement relation exceeds result "
                            "interval units");
  }
  const loom_low_allocation_assignment_t* source_assignment =
      loom_low_allocation_coalescing_current_assignment_for_value_ordinal(
          context, relation->source_ordinal);
  if (!source_assignment) {
    // Interval order can place a result before its source across blocks.
    // Optional coalescing uses only current assignments; final packet moves
    // materialize any transfer left after both values have been allocated.
    return iree_ok_status();
  }
  if (!loom_low_allocation_assignment_is_register_like(source_assignment)) {
    return iree_ok_status();
  }
  if (!loom_low_allocation_coalescing_assignment_unit_span_fits(
          source_assignment, relation->source_unit_offset,
          relation->unit_count)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "allocation placement relation exceeds source "
                            "assignment units");
  }
  uint16_t interval_reg_class_id = LOOM_LOW_REG_CLASS_NONE;
  IREE_RETURN_IF_ERROR(loom_low_allocation_target_constraints_resolve_reg_class(
      context->target_constraints, interval->value_class,
      &interval_reg_class_id, NULL));
  uint32_t result_location_base = 0;
  if (!loom_low_allocation_storage_find_corresponding_subrange_location(
          context->search_context->descriptor_set, interval_reg_class_id,
          source_assignment->location_kind, interval->unit_count,
          relation->result_unit_offset, source_assignment,
          relation->source_unit_offset, relation->unit_count,
          &result_location_base)) {
    return iree_ok_status();
  }
  // Optional copies may override a preference for idle narrower storage when
  // that removes a transfer. They must not consume capacity reserved for an
  // overlapping narrower lifetime.
  if (relation->cause == LOOM_LOW_PLACEMENT_CAUSE_LOW_COPY ||
      relation->cause == LOOM_LOW_PLACEMENT_CAUSE_LOW_MOVE) {
    const loom_low_allocation_physical_domain_row_t domain =
        loom_low_allocation_physical_domains_for_interval(
            context->search_context->physical_domains, context->liveness,
            interval);
    if (domain.penalty_words) {
      const loom_low_descriptor_set_t* descriptor_set =
          context->search_context->descriptor_set;
      const loom_low_reg_class_t* reg_class =
          &descriptor_set->reg_classes[interval_reg_class_id];
      const uint16_t ordinal =
          descriptor_set->physical_register_candidate_ordinals
              [reg_class->candidate_lookup.ordinal_start +
               result_location_base -
               reg_class->candidate_lookup.register_base];
      if (loom_low_allocation_physical_domain_row_candidate_is_reserved(
              domain, ordinal) ||
          loom_low_allocation_physical_domain_row_candidate_breaks_affinity(
              domain, ordinal)) {
        return iree_ok_status();
      }
    }
  }
  const loom_value_id_t* ignored_storage_lease_value_ids = NULL;
  uint16_t ignored_storage_lease_value_count = 0;
  if (loom_low_allocation_coalescing_storage_alias_relation(relation)) {
    ignored_storage_lease_value_ids = ignored_value_ids;
    ignored_storage_lease_value_count = ignored_value_count;
  }
  return loom_low_allocation_coalescing_append_interval_at_location(
      context, interval, interval_reg_class_id,
      source_assignment->location_kind, result_location_base,
      interval->unit_count, ignored_value_ids, ignored_value_count,
      ignored_storage_lease_value_ids, ignored_storage_lease_value_count,
      LOOM_LOW_COALESCE_ALLOW_RELEASE, /*shared_content=*/NULL, out_assigned);
}

static iree_status_t
loom_low_allocation_coalescing_append_relation_interval_if_source_assigned(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval,
    const loom_low_placement_relation_t* relation, bool* out_assigned) {
  *out_assigned = false;
  if (relation->result_unit_offset > interval->unit_count ||
      relation->unit_count >
          interval->unit_count - relation->result_unit_offset) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "allocation placement relation exceeds result "
                            "interval units");
  }
  const loom_low_allocation_assignment_t* source_assignment =
      loom_low_allocation_coalescing_current_assignment_for_value_ordinal(
          context, relation->source_ordinal);
  if (!source_assignment) {
    return iree_ok_status();
  }
  if (!loom_low_allocation_assignment_is_register_like(source_assignment)) {
    return iree_ok_status();
  }
  if (!loom_low_allocation_coalescing_assignment_unit_span_fits(
          source_assignment, relation->source_unit_offset,
          relation->unit_count)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "allocation placement relation exceeds source "
                            "assignment units");
  }
  const loom_value_id_t* ignored_value_ids = NULL;
  uint16_t ignored_value_count = 0;
  const loom_value_id_t source_value_id = source_assignment->value_id;
  IREE_RETURN_IF_ERROR(
      loom_low_allocation_coalescing_select_ignored_counterpart_value(
          context, interval, relation, source_assignment, &source_value_id,
          relation->result_unit_offset, relation->unit_count,
          &ignored_value_ids, &ignored_value_count));
  uint16_t interval_reg_class_id = LOOM_LOW_REG_CLASS_NONE;
  IREE_RETURN_IF_ERROR(loom_low_allocation_target_constraints_resolve_reg_class(
      context->target_constraints, interval->value_class,
      &interval_reg_class_id, NULL));
  uint32_t result_location_base = 0;
  if (!loom_low_allocation_storage_find_corresponding_subrange_location(
          context->search_context->descriptor_set, interval_reg_class_id,
          source_assignment->location_kind, interval->unit_count,
          relation->result_unit_offset, source_assignment,
          relation->source_unit_offset, relation->unit_count,
          &result_location_base)) {
    return iree_ok_status();
  }
  return loom_low_allocation_coalescing_append_interval_at_location(
      context, interval, interval_reg_class_id,
      source_assignment->location_kind, result_location_base,
      interval->unit_count, ignored_value_ids, ignored_value_count,
      /*ignored_storage_lease_value_ids=*/NULL,
      /*ignored_storage_lease_value_count=*/0, LOOM_LOW_COALESCE_ALLOW_RELEASE,
      /*shared_content=*/NULL, out_assigned);
}

static iree_status_t loom_low_allocation_coalescing_assign_relation_interval(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval,
    const loom_low_placement_relation_t* relation, bool* out_assigned) {
  *out_assigned = false;
  const loom_value_id_t source_value_id =
      loom_low_placement_value_id(context->placement, relation->source_ordinal);
  return loom_low_allocation_coalescing_append_relation_interval(
      context, interval, relation, &source_value_id,
      /*ignored_value_count=*/1, out_assigned);
}

static iree_status_t
loom_low_allocation_coalescing_transfer_ignored_aliases_for_tied_consume(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* copy_interval,
    const loom_low_placement_relation_t* copy_relation,
    loom_value_id_t* ignored_value_ids, uint16_t ignored_value_capacity,
    uint16_t* ignored_value_count, bool* out_requires_materialized_storage) {
  *out_requires_materialized_storage = false;
  const loom_value_id_t source_value_id = loom_low_placement_value_id(
      context->placement, copy_relation->source_ordinal);
  IREE_ASSERT_GT(ignored_value_capacity, 0);
  ignored_value_ids[0] = source_value_id;
  *ignored_value_count = 1;

  const loom_low_placement_relation_range_t tied_range =
      loom_low_placement_relation_range_for_source_value_ordinal(
          context->placement, copy_relation->result_ordinal);
  bool has_tied_consume = false;
  for (uint32_t i = 0; i < tied_range.count; ++i) {
    const uint32_t relation_index =
        context->placement
            ->relation_indices_by_source_ordinal[tied_range.start + i];
    const loom_low_placement_relation_t* tied_relation =
        &context->placement->relations[relation_index];
    if (tied_relation->cause != LOOM_LOW_PLACEMENT_CAUSE_TIED_RESULT) {
      continue;
    }
    const loom_low_placement_relation_t* tied_operand_copy_relation =
        loom_low_placement_defining_transfer_for_value_ordinal(
            context->placement, tied_relation->source_ordinal);
    if (tied_operand_copy_relation != copy_relation) {
      continue;
    }
    has_tied_consume = true;
    loom_value_id_t copy_source_id = LOOM_VALUE_ID_INVALID;
    bool copy_source_live = false;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_coalescing_transfer_source_live_at_tied_definition(
            context, tied_relation, copy_relation, &copy_source_id,
            &copy_source_live));
    if (copy_source_live) {
      *out_requires_materialized_storage = true;
      return iree_ok_status();
    }
  }
  if (has_tied_consume) {
    // Ignoring an alias permits the copy to share its location for the copy's
    // entire lifetime. Qualify aliases at the copy definition, before any
    // tied consume can clobber storage needed by another live copy.
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_coalescing_collect_dead_exact_storage_aliases(
            context, copy_relation->op, copy_interval->start_point,
            ignored_value_ids, ignored_value_capacity, ignored_value_count));
  }
  return iree_ok_status();
}

static iree_status_t loom_low_allocation_coalescing_assign_transfer_interval(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval,
    const loom_low_placement_relation_t* relation, bool* out_assigned) {
  *out_assigned = false;
  loom_value_id_t ignored_value_ids[16];
  uint16_t ignored_value_count = 0;
  bool requires_materialized_storage = false;
  IREE_RETURN_IF_ERROR(
      loom_low_allocation_coalescing_transfer_ignored_aliases_for_tied_consume(
          context, interval, relation, ignored_value_ids,
          (uint16_t)IREE_ARRAYSIZE(ignored_value_ids), &ignored_value_count,
          &requires_materialized_storage));
  if (requires_materialized_storage) {
    return iree_ok_status();
  }
  return loom_low_allocation_coalescing_append_relation_interval(
      context, interval, relation, ignored_value_ids, ignored_value_count,
      out_assigned);
}

static iree_status_t
loom_low_allocation_coalescing_assign_edge_destination_interval(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval,
    const loom_low_placement_relation_t* relation, bool* out_assigned) {
  return loom_low_allocation_coalescing_append_relation_interval_if_source_assigned(
      context, interval, relation, out_assigned);
}

static iree_status_t loom_low_allocation_coalescing_assign_concat_interval(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval,
    loom_value_ordinal_t result_ordinal,
    const loom_low_placement_relation_range_t* range, bool* out_assigned) {
  *out_assigned = false;
  if (range->count == 0) {
    return iree_ok_status();
  }

  uint16_t concat_source_count = 0;
  for (uint32_t i = 0; i < range->count; ++i) {
    const loom_low_placement_relation_t* relation =
        &context->placement->relations[range->start + i];
    if (relation->cause != LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT) {
      continue;
    }
    if (!loom_low_placement_relation_can_alias(relation)) {
      return iree_ok_status();
    }
    if (concat_source_count == UINT16_MAX) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "low.concat placement source count exceeds "
                              "uint16_t");
    }
    ++concat_source_count;
  }
  if (concat_source_count == 0) {
    return iree_ok_status();
  }
  const loom_low_placement_relation_range_t edge_source_range =
      loom_low_placement_relation_range_for_source_value_ordinal(
          context->placement, result_ordinal);
  if (edge_source_range.count > UINT16_MAX - concat_source_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "low.concat edge counterpart count exceeds "
                            "uint16_t");
  }
  const uint16_t ignored_value_capacity =
      concat_source_count + (uint16_t)edge_source_range.count;
  loom_value_id_t inline_ignored_value_ids[8];
  loom_value_id_t* ignored_value_ids = inline_ignored_value_ids;
  if (ignored_value_capacity > IREE_ARRAYSIZE(inline_ignored_value_ids)) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        context->arena, ignored_value_capacity, sizeof(*ignored_value_ids),
        (void**)&ignored_value_ids));
  }

  uint16_t interval_reg_class_id = LOOM_LOW_REG_CLASS_NONE;
  IREE_RETURN_IF_ERROR(loom_low_allocation_target_constraints_resolve_reg_class(
      context->target_constraints, interval->value_class,
      &interval_reg_class_id, NULL));
  loom_low_allocation_assignment_t result_assignment = {
      .descriptor_reg_class_id = interval_reg_class_id,
      .location_count = interval->unit_count,
  };
  uint16_t ignored_value_count = 0;
  const loom_low_allocation_assignment_t* first_assignment = NULL;
  for (uint32_t i = 0; i < range->count; ++i) {
    const loom_low_placement_relation_t* relation =
        &context->placement->relations[range->start + i];
    if (relation->cause != LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT) {
      continue;
    }
    const loom_low_allocation_assignment_t* source_assignment =
        loom_low_allocation_coalescing_current_assignment_for_value_ordinal(
            context, relation->source_ordinal);
    // A use in an earlier-listed block can make the concat interval precede
    // its operands. Reserve the result normally; later sources can coalesce
    // into that reservation.
    if (!source_assignment ||
        !loom_low_allocation_assignment_is_register_like(source_assignment)) {
      return iree_ok_status();
    }
    if (!loom_low_allocation_coalescing_assignment_unit_span_fits(
            source_assignment, relation->source_unit_offset,
            relation->unit_count)) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "low.concat placement relation exceeds source "
                              "assignment units");
    }
    if (!first_assignment) {
      result_assignment.location_kind = source_assignment->location_kind;
      if (!loom_low_allocation_storage_find_corresponding_subrange_location(
              context->search_context->descriptor_set, interval_reg_class_id,
              result_assignment.location_kind, interval->unit_count,
              relation->result_unit_offset, source_assignment,
              relation->source_unit_offset, relation->unit_count,
              &result_assignment.location_base)) {
        return iree_ok_status();
      }
      first_assignment = source_assignment;
    }
    // Concat relations cover complete source operands. A matching source can
    // remain live in its result subrange while packet moves fill the other
    // units. Nonmatching sources retain ordinary interference protection.
    if (loom_low_allocation_storage_assignment_subranges_correspond(
            context->search_context->descriptor_set, &result_assignment,
            relation->result_unit_offset, source_assignment,
            relation->source_unit_offset, relation->unit_count)) {
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_coalescing_append_unique_value_id(
              ignored_value_ids, ignored_value_capacity, &ignored_value_count,
              source_assignment->value_id));
    }
  }
  const uint16_t ignored_storage_lease_value_count = ignored_value_count;
  for (uint32_t i = 0; i < edge_source_range.count; ++i) {
    const uint32_t relation_index =
        context->placement
            ->relation_indices_by_source_ordinal[edge_source_range.start + i];
    const loom_low_placement_relation_t* edge_relation =
        &context->placement->relations[relation_index];
    if (edge_relation->kind != LOOM_LOW_PLACEMENT_RELATION_SAME_STORAGE ||
        !loom_low_placement_cause_is_edge(edge_relation->cause) ||
        edge_relation->source_unit_offset != 0 ||
        edge_relation->unit_count != interval->unit_count) {
      continue;
    }
    const loom_low_allocation_assignment_t* destination_assignment =
        loom_low_allocation_coalescing_current_assignment_for_value_ordinal(
            context, edge_relation->result_ordinal);
    if (!destination_assignment ||
        !loom_low_allocation_assignment_is_register_like(
            destination_assignment) ||
        destination_assignment->location_kind !=
            first_assignment->location_kind ||
        destination_assignment->descriptor_reg_class_id !=
            interval->value_class.register_class_id ||
        edge_relation->result_unit_offset != 0 ||
        edge_relation->unit_count != destination_assignment->location_count ||
        !loom_low_allocation_coalescing_assignment_unit_span_fits(
            destination_assignment, edge_relation->result_unit_offset,
            edge_relation->unit_count)) {
      continue;
    }
    if (!loom_low_allocation_storage_assignment_subranges_correspond(
            context->search_context->descriptor_set, &result_assignment,
            edge_relation->source_unit_offset, destination_assignment,
            edge_relation->result_unit_offset, edge_relation->unit_count)) {
      continue;
    }
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_coalescing_append_ignored_counterpart_value(
            context, interval, edge_relation, destination_assignment,
            &destination_assignment->value_id,
            edge_relation->result_unit_offset, edge_relation->unit_count,
            ignored_value_ids, ignored_value_capacity, &ignored_value_count));
  }
  return loom_low_allocation_coalescing_append_interval_at_location(
      context, interval, interval_reg_class_id, first_assignment->location_kind,
      result_assignment.location_base, interval->unit_count, ignored_value_ids,
      ignored_value_count, ignored_value_ids, ignored_storage_lease_value_count,
      LOOM_LOW_COALESCE_ALLOW_RELEASE, /*shared_content=*/NULL, out_assigned);
}

static bool loom_low_allocation_coalescing_relation_source_matches_interval(
    const loom_low_placement_relation_t* relation,
    const loom_liveness_interval_t* interval,
    bool source_has_unique_affinity_path) {
  if (relation->cause != LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT ||
      (!source_has_unique_affinity_path &&
       !loom_low_placement_relation_can_alias(relation))) {
    return false;
  }
  return relation->source_unit_offset <= interval->unit_count &&
         relation->unit_count <=
             interval->unit_count - relation->source_unit_offset;
}

static iree_status_t
loom_low_allocation_coalescing_candidate_location_from_sibling_source(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval,
    const loom_low_placement_relation_t* relation,
    const loom_low_placement_relation_t* sibling_relation,
    const loom_low_allocation_assignment_t* sibling_assignment, bool* out_found,
    uint32_t* out_location_base) {
  *out_found = false;
  const loom_liveness_interval_t* result_interval =
      loom_liveness_interval_for_value_ordinal(context->liveness,
                                               relation->result_ordinal);
  if (result_interval == NULL) {
    return iree_ok_status();
  }
  uint16_t result_reg_class_id = LOOM_LOW_REG_CLASS_NONE;
  IREE_RETURN_IF_ERROR(loom_low_allocation_target_constraints_resolve_reg_class(
      context->target_constraints, result_interval->value_class,
      &result_reg_class_id, NULL));
  uint32_t result_location_base = 0;
  if (!loom_low_allocation_storage_find_corresponding_subrange_location(
          context->search_context->descriptor_set, result_reg_class_id,
          sibling_assignment->location_kind, result_interval->unit_count,
          sibling_relation->result_unit_offset, sibling_assignment,
          sibling_relation->source_unit_offset, sibling_relation->unit_count,
          &result_location_base)) {
    return iree_ok_status();
  }
  const loom_low_allocation_assignment_t result_assignment = {
      .descriptor_reg_class_id = result_reg_class_id,
      .location_kind = sibling_assignment->location_kind,
      .location_base = result_location_base,
      .location_count = result_interval->unit_count,
  };
  uint16_t source_reg_class_id = LOOM_LOW_REG_CLASS_NONE;
  IREE_RETURN_IF_ERROR(loom_low_allocation_target_constraints_resolve_reg_class(
      context->target_constraints, interval->value_class, &source_reg_class_id,
      NULL));
  *out_found = loom_low_allocation_storage_find_corresponding_subrange_location(
      context->search_context->descriptor_set, source_reg_class_id,
      result_assignment.location_kind, interval->unit_count,
      relation->source_unit_offset, &result_assignment,
      relation->result_unit_offset, relation->unit_count, out_location_base);
  return iree_ok_status();
}

static iree_status_t
loom_low_allocation_coalescing_source_location_for_concat_result(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval,
    const loom_low_placement_relation_t* relation,
    const loom_low_allocation_assignment_t* result_assignment,
    uint16_t source_reg_class_id, bool* out_found,
    uint32_t* out_location_base) {
  *out_found = false;
  if (!loom_low_allocation_coalescing_assignment_unit_span_fits(
          result_assignment, relation->result_unit_offset,
          relation->unit_count)) {
    return iree_ok_status();
  }
  *out_found = loom_low_allocation_storage_find_corresponding_subrange_location(
      context->search_context->descriptor_set, source_reg_class_id,
      result_assignment->location_kind, interval->unit_count,
      relation->source_unit_offset, result_assignment,
      relation->result_unit_offset, relation->unit_count, out_location_base);
  return iree_ok_status();
}

static iree_status_t
loom_low_allocation_coalescing_assign_concat_source_from_result(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval,
    const loom_low_placement_relation_t* relation,
    const loom_low_allocation_assignment_t* result_assignment,
    bool* out_assigned) {
  *out_assigned = false;
  if (!loom_low_allocation_assignment_is_register_like(result_assignment) ||
      result_assignment->descriptor_reg_class_id !=
          interval->value_class.register_class_id) {
    return iree_ok_status();
  }
  uint16_t interval_reg_class_id = LOOM_LOW_REG_CLASS_NONE;
  IREE_RETURN_IF_ERROR(loom_low_allocation_target_constraints_resolve_reg_class(
      context->target_constraints, interval->value_class,
      &interval_reg_class_id, NULL));
  uint32_t location_base = 0;
  bool found_location = false;
  IREE_RETURN_IF_ERROR(
      loom_low_allocation_coalescing_source_location_for_concat_result(
          context, interval, relation, result_assignment, interval_reg_class_id,
          &found_location, &location_base));
  if (!found_location) {
    return iree_ok_status();
  }
  const loom_value_id_t result_value_id =
      loom_low_placement_value_id(context->placement, relation->result_ordinal);
  return loom_low_allocation_coalescing_append_interval_at_location(
      context, interval, interval_reg_class_id,
      result_assignment->location_kind, location_base, interval->unit_count,
      &result_value_id,
      /*ignored_value_count=*/1, &result_value_id,
      /*ignored_storage_lease_value_count=*/1,
      LOOM_LOW_COALESCE_ALLOW_RELOCATION,
      context->search_context->unit_liveness->content_identity, out_assigned);
}

static iree_status_t
loom_low_allocation_coalescing_assign_concat_source_from_edge_destination(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval,
    const loom_low_placement_relation_t* concat_relation, bool* out_assigned) {
  *out_assigned = false;
  loom_low_placement_relation_t projected = *concat_relation;
  const bool is_projected = loom_low_allocation_concat_affinity_project(
      context->concat_affinity, &projected);
  concat_relation = &projected;
  const loom_low_placement_relation_range_t source_range =
      loom_low_placement_relation_range_for_source_value_ordinal(
          context->placement, concat_relation->result_ordinal);
  for (uint32_t i = 0; i < source_range.count; ++i) {
    const uint32_t relation_index =
        context->placement
            ->relation_indices_by_source_ordinal[source_range.start + i];
    const loom_low_placement_relation_t* edge_relation =
        &context->placement->relations[relation_index];
    loom_low_placement_relation_t component;
    if (!loom_low_placement_cause_is_edge(edge_relation->cause) ||
        !loom_low_placement_relation_compose(concat_relation, edge_relation,
                                             &component) ||
        component.unit_count != concat_relation->unit_count) {
      continue;
    }

    const loom_low_allocation_assignment_t* destination_assignment =
        loom_low_allocation_coalescing_current_assignment_for_value_ordinal(
            context, edge_relation->result_ordinal);
    const bool uses_loop_location =
        !destination_assignment &&
        iree_any_bit_set(edge_relation->flags,
                         LOOM_LOW_PLACEMENT_RELATION_FLAG_LOOP_UPDATE);
    if (uses_loop_location) {
      // The join has one outgoing edge to the exact tuple on the keep arm.
      // Try that location without reserving the join or ignoring any owner.
      const loom_low_placement_table_t* placement = context->placement;
      const uint32_t outgoing =
          placement->ranges_by_source_ordinal[edge_relation->result_ordinal]
              .start;
      const uint32_t carry =
          placement->relation_indices_by_source_ordinal[outgoing];
      destination_assignment =
          loom_low_allocation_coalescing_current_assignment_for_value_ordinal(
              context, placement->relations[carry].result_ordinal);
    }
    if (!destination_assignment ||
        !loom_low_allocation_assignment_is_register_like(
            destination_assignment) ||
        destination_assignment->descriptor_reg_class_id !=
            interval->value_class.register_class_id) {
      continue;
    }

    if (!loom_low_allocation_coalescing_assignment_unit_span_fits(
            destination_assignment, component.result_unit_offset,
            component.unit_count)) {
      continue;
    }
    uint16_t interval_reg_class_id = LOOM_LOW_REG_CLASS_NONE;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_target_constraints_resolve_reg_class(
            context->target_constraints, interval->value_class,
            &interval_reg_class_id, NULL));
    uint32_t source_location_base = 0;
    if (!loom_low_allocation_storage_find_corresponding_subrange_location(
            context->search_context->descriptor_set, interval_reg_class_id,
            destination_assignment->location_kind, interval->unit_count,
            component.source_unit_offset, destination_assignment,
            component.result_unit_offset, component.unit_count,
            &source_location_base)) {
      continue;
    }
    const loom_value_id_t* ignored_value_ids = NULL;
    uint16_t ignored_value_count = 0;
    const loom_value_id_t destination_value_id =
        destination_assignment->value_id;
    if (!uses_loop_location) {
      // The aggregate can die at the handoff while a component remains live
      // in the destination. Only that component's observations prove overlap.
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_coalescing_select_ignored_counterpart_value(
              context, interval, &component, destination_assignment,
              &destination_value_id, component.result_unit_offset,
              component.unit_count, &ignored_value_ids, &ignored_value_count));
    }
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_coalescing_append_interval_at_location(
            context, interval, interval_reg_class_id,
            destination_assignment->location_kind, source_location_base,
            interval->unit_count, ignored_value_ids, ignored_value_count,
            /*ignored_storage_lease_value_ids=*/NULL,
            /*ignored_storage_lease_value_count=*/0,
            // A transitive preference must not displace an existing tuple's
            // component and disrupt the packing that already fits it.
            uses_loop_location ? LOOM_LOW_COALESCE_IF_FREE
            : is_projected     ? LOOM_LOW_COALESCE_ALLOW_RELEASE
                               : LOOM_LOW_COALESCE_ALLOW_RELOCATION,
            context->search_context->unit_liveness->content_identity,
            out_assigned));
    if (*out_assigned) {
      return iree_ok_status();
    }
  }
  return iree_ok_status();
}

static bool
loom_low_allocation_coalescing_relation_source_matches_edge_interval(
    const loom_low_placement_relation_t* relation,
    const loom_liveness_interval_t* interval) {
  if (!loom_low_placement_cause_is_edge(relation->cause)) {
    return false;
  }
  return relation->source_unit_offset <= interval->unit_count &&
         relation->unit_count <=
             interval->unit_count - relation->source_unit_offset;
}

static bool
loom_low_allocation_coalescing_has_assigned_downstream_edge_destination(
    const loom_low_allocation_coalescing_context_t* context,
    loom_value_ordinal_t source_ordinal) {
  // Destination allocation prefers an already assigned outgoing edge before
  // any incoming edge. Preserve that established owner instead of making an
  // incoming sibling a competing provisional anchor.
  const loom_low_placement_relation_range_t source_range =
      loom_low_placement_relation_range_for_source_value_ordinal(
          context->placement, source_ordinal);
  for (uint32_t i = 0; i < source_range.count; ++i) {
    const uint32_t relation_index =
        context->placement
            ->relation_indices_by_source_ordinal[source_range.start + i];
    const loom_low_placement_relation_t* relation =
        &context->placement->relations[relation_index];
    if (loom_low_placement_cause_is_edge(relation->cause) &&
        loom_low_allocation_coalescing_current_assignment_for_value_ordinal(
            context, relation->result_ordinal) != NULL) {
      return true;
    }
  }
  return false;
}

// A destination can be defined after the edge while sharing storage acquired
// earlier by a required alias. Only the canonical storage lifetime establishes
// whether a reservation is wholly in the future.
static bool loom_low_allocation_coalescing_destination_storage_is_future(
    const loom_low_allocation_coalescing_context_t* context,
    const loom_low_placement_relation_t* relation) {
  const loom_value_ordinal_t* origins =
      context->placement->tied_storage_origins_by_value_ordinal;
  const loom_value_ordinal_t origin = origins != NULL
                                          ? origins[relation->result_ordinal]
                                          : relation->result_ordinal;
  return context->search_context->unit_liveness->values[origin]
             .acquisition_start_point >= relation->write_point;
}

static bool loom_low_allocation_coalescing_is_forward_branch_alias_relation(
    const loom_low_allocation_coalescing_context_t* context,
    const loom_low_placement_relation_t* relation) {
  // Recurrent destinations are acquired before their backedge handoff and are
  // handled by the loop relocation lifecycle. Sibling anchoring applies only
  // when destination acquisition follows the branch handoff. For a loop
  // update the sibling and the downstream owner are the same value.
  return relation->cause == LOOM_LOW_PLACEMENT_CAUSE_LOW_BRANCH &&
         loom_low_allocation_coalescing_exact_storage_alias_relation(
             context, relation) &&
         (iree_any_bit_set(relation->flags,
                           LOOM_LOW_PLACEMENT_RELATION_FLAG_LOOP_UPDATE) ||
          !loom_low_allocation_coalescing_has_assigned_downstream_edge_destination(
              context, relation->result_ordinal)) &&
         loom_low_allocation_coalescing_destination_storage_is_future(context,
                                                                      relation);
}

typedef enum loom_low_allocation_concat_source_result_e {
  LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_UNHANDLED = 0,
  LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_ASSIGNED = 1,
  LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_DEFERRED = 2,
} loom_low_allocation_concat_source_result_t;

static iree_status_t
loom_low_allocation_coalescing_assign_concat_source_relation(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval,
    const loom_low_placement_relation_t* relation,
    bool source_has_unique_affinity_path,
    loom_low_allocation_concat_source_result_t* out_result) {
  *out_result = LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_UNHANDLED;
  if (!loom_low_allocation_coalescing_relation_source_matches_interval(
          relation, interval, source_has_unique_affinity_path)) {
    return iree_ok_status();
  }

  const loom_liveness_interval_t* result_interval =
      loom_liveness_interval_for_value_ordinal(context->liveness,
                                               relation->result_ordinal);
  if (!result_interval ||
      !loom_liveness_value_class_equal(result_interval->value_class,
                                       interval->value_class)) {
    return iree_ok_status();
  }
  const loom_low_placement_relation_range_t result_range =
      loom_low_placement_relation_range_for_value_ordinal(
          context->placement, relation->result_ordinal);
  const bool is_reservation_trigger =
      source_has_unique_affinity_path &&
      !loom_low_placement_relation_can_alias(relation);

  const loom_low_allocation_assignment_t* result_assignment =
      loom_low_allocation_coalescing_current_assignment_for_value_ordinal(
          context, relation->result_ordinal);
  if (result_assignment) {
    if (is_reservation_trigger) {
      *out_result = LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_DEFERRED;
      return iree_ok_status();
    }
    bool assigned = false;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_coalescing_assign_concat_source_from_result(
            context, interval, relation, result_assignment, &assigned));
    if (assigned) {
      *out_result = LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_ASSIGNED;
    }
    return iree_ok_status();
  }

  if (is_reservation_trigger) {
    loom_value_id_t inline_ignored_value_ids[8];
    loom_low_allocation_concat_reservation_sources_t reservation_sources;
    IREE_RETURN_IF_ERROR(loom_low_allocation_concat_reservation_prepare_sources(
        context->search_context, result_interval, &result_range,
        inline_ignored_value_ids, IREE_ARRAYSIZE(inline_ignored_value_ids),
        context->arena, &reservation_sources));
    loom_low_allocation_assignment_t reservation;
    IREE_RETURN_IF_ERROR(loom_low_allocation_concat_reservation_find(
        context->search_context, interval, relation, result_interval,
        &result_range, &reservation_sources,
        /*source_has_unique_affinity_path=*/true, &reservation));
    if (reservation.value_id == LOOM_VALUE_ID_INVALID) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(context->append_assignment(
        context->user_data, &reservation, reservation_sources.ignored_value_ids,
        reservation_sources.ignored_value_count));
    *out_result = LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_DEFERRED;
    return iree_ok_status();
  }

  // An assembly used only by one whole-value edge can reserve that edge's
  // destination directly. Sources retained after the handoff must remain
  // disjoint from the destination, but need no transient aggregate storage:
  // decomposed edge transport reads them from their ordinary assignments.
  const loom_low_placement_relation_t* reservation_edge = NULL;
  const loom_liveness_interval_t* reservation_interval = result_interval;
  const loom_low_allocation_assignment_t* destination_assignment = NULL;
  const loom_low_placement_relation_range_t outgoing =
      loom_low_placement_relation_range_for_source_value_ordinal(
          context->placement, relation->result_ordinal);
  if (outgoing.count == 1) {
    const loom_low_placement_relation_t* edge =
        &context->placement
             ->relations[context->placement->relation_indices_by_source_ordinal
                             [outgoing.start]];
    if (loom_low_placement_cause_is_edge(edge->cause) &&
        edge->source_unit_offset == 0 && edge->result_unit_offset == 0 &&
        edge->unit_count == result_interval->unit_count) {
      const loom_liveness_interval_t* destination =
          loom_liveness_interval_for_value_ordinal(context->liveness,
                                                   edge->result_ordinal);
      destination_assignment =
          loom_low_allocation_coalescing_current_assignment_for_value_ordinal(
              context, edge->result_ordinal);
      if (destination != NULL &&
          destination->unit_count == result_interval->unit_count &&
          loom_liveness_value_class_equal(destination->value_class,
                                          result_interval->value_class) &&
          loom_low_allocation_coalescing_destination_storage_is_future(context,
                                                                       edge) &&
          (destination_assignment != NULL ||
           loom_low_allocation_target_constraints_fixed_value_for_value_ordinal(
               context->target_constraints, edge->result_ordinal) == NULL) &&
          (destination_assignment == NULL ||
           (loom_low_allocation_assignment_is_register_like(
                destination_assignment) &&
            destination_assignment->descriptor_reg_class_id ==
                interval->value_class.register_class_id))) {
        reservation_edge = edge;
        reservation_interval = destination;
      }
    }
  }
  bool can_redirect_reservation =
      reservation_edge != NULL && destination_assignment == NULL &&
      !loom_low_allocation_coalescing_has_assigned_downstream_edge_destination(
          context, reservation_edge->result_ordinal);
  bool can_reserve_destination = reservation_edge != NULL;
  bool has_retained_source = false;
  bool relation_source_retained = false;
  for (uint32_t result_index = 0; result_index < result_range.count;
       ++result_index) {
    const loom_low_placement_relation_t* sibling_relation =
        &context->placement->relations[result_range.start + result_index];
    if (sibling_relation->cause == LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT &&
        iree_any_bit_set(sibling_relation->flags,
                         LOOM_LOW_PLACEMENT_RELATION_FLAG_MATERIALIZE_PART |
                             LOOM_LOW_PLACEMENT_RELATION_FLAG_CAPTURED_PART)) {
      can_redirect_reservation = false;
      can_reserve_destination = false;
    }
    if (reservation_edge != NULL &&
        sibling_relation->cause == LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT &&
        loom_low_allocation_unit_liveness_storage_component_live_at_point(
            context->search_context->unit_liveness, context->liveness,
            context->placement, sibling_relation->source_ordinal,
            sibling_relation->source_unit_offset, sibling_relation->unit_count,
            reservation_edge->write_point)) {
      can_redirect_reservation = false;
      const bool is_relation_source =
          sibling_relation->source_ordinal == relation->source_ordinal;
      if (!can_reserve_destination ||
          (has_retained_source &&
           (!is_relation_source || relation_source_retained))) {
        continue;
      }
      bool source_used_after = reservation_edge->cause ==
                               LOOM_LOW_PLACEMENT_CAUSE_LOW_SCF_LOOP_ENTRY;
      if (!source_used_after) {
        const loom_low_allocation_edge_alias_context_t edge_alias_context = {
            .placement = context->placement,
            .liveness = context->liveness,
            .unit_liveness = context->search_context->unit_liveness,
            .consumption_query = context->consumption_query,
            .user_data = context->user_data,
        };
        IREE_RETURN_IF_ERROR(
            loom_low_allocation_edge_alias_storage_range_used_after_operation(
                &edge_alias_context, reservation_edge->op,
                sibling_relation->source_ordinal,
                sibling_relation->source_unit_offset,
                sibling_relation->unit_count, &source_used_after));
      }
      if (source_used_after) {
        has_retained_source = true;
        relation_source_retained |= is_relation_source;
      }
    }
  }

  bool assigned = false;
  if (!relation_source_retained) {
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_coalescing_assign_concat_source_from_edge_destination(
            context, interval, relation, &assigned));
    if (assigned) {
      *out_result = LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_ASSIGNED;
      return iree_ok_status();
    }
  } else if (destination_assignment != NULL) {
    *out_result = LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_DEFERRED;
    return iree_ok_status();
  }
  // An earlier source of the same assembly may already have reserved the
  // destination. Appending it again would publish a second assignment for the
  // destination value.
  if (can_reserve_destination && has_retained_source &&
      destination_assignment == NULL) {
    loom_low_allocation_class_capacity_t capacity = {0};
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_target_constraints_interval_capacity(
            context->target_constraints, context->liveness, context->placement,
            reservation_interval, &capacity));
    uint32_t location_base = 0;
    if (loom_low_allocation_search_find_free_location(
            context->search_context, reservation_interval, capacity,
            &location_base)) {
      bool reserved = false;
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_coalescing_append_interval_at_location(
              context, reservation_interval, capacity.descriptor_reg_class_id,
              capacity.location_kind, location_base,
              reservation_interval->unit_count,
              /*ignored_value_ids=*/NULL,
              /*ignored_value_count=*/0,
              /*ignored_storage_lease_value_ids=*/NULL,
              /*ignored_storage_lease_value_count=*/0,
              LOOM_LOW_COALESCE_ALLOW_RELEASE,
              context->search_context->unit_liveness->content_identity,
              &reserved));
      if (reserved) {
        if (relation_source_retained) {
          *out_result = LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_DEFERRED;
          return iree_ok_status();
        }
        IREE_RETURN_IF_ERROR(
            loom_low_allocation_coalescing_assign_concat_source_from_edge_destination(
                context, interval, relation, &assigned));
        *out_result = assigned
                          ? LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_ASSIGNED
                          : LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_DEFERRED;
        return iree_ok_status();
      }
    }
    can_redirect_reservation = false;
    reservation_interval = result_interval;
  }

  for (uint32_t result_index = 0; result_index < result_range.count;
       ++result_index) {
    const loom_low_placement_relation_t* sibling_relation =
        &context->placement->relations[result_range.start + result_index];
    if (sibling_relation == relation ||
        sibling_relation->cause != LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT ||
        !loom_low_placement_relation_can_alias(sibling_relation) ||
        sibling_relation->source_ordinal == relation->source_ordinal) {
      continue;
    }
    const loom_low_allocation_assignment_t* sibling_assignment =
        loom_low_allocation_coalescing_current_assignment_for_value_ordinal(
            context, sibling_relation->source_ordinal);
    can_redirect_reservation &= sibling_assignment == NULL;
    if (!sibling_assignment ||
        !loom_low_allocation_assignment_is_register_like(sibling_assignment) ||
        sibling_assignment->descriptor_reg_class_id !=
            interval->value_class.register_class_id ||
        !loom_low_allocation_coalescing_assignment_unit_span_fits(
            sibling_assignment, sibling_relation->source_unit_offset,
            sibling_relation->unit_count)) {
      continue;
    }

    uint32_t location_base = 0;
    bool found_location = false;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_coalescing_candidate_location_from_sibling_source(
            context, interval, relation, sibling_relation, sibling_assignment,
            &found_location, &location_base));
    if (!found_location) {
      continue;
    }
    uint16_t interval_reg_class_id = LOOM_LOW_REG_CLASS_NONE;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_target_constraints_resolve_reg_class(
            context->target_constraints, interval->value_class,
            &interval_reg_class_id, NULL));
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_coalescing_append_interval_at_location(
            context, interval, interval_reg_class_id,
            sibling_assignment->location_kind, location_base,
            interval->unit_count, /*ignored_value_ids=*/NULL,
            /*ignored_value_count=*/0,
            /*ignored_storage_lease_value_ids=*/NULL,
            /*ignored_storage_lease_value_count=*/0,
            LOOM_LOW_COALESCE_ALLOW_RELOCATION,
            context->search_context->unit_liveness->content_identity,
            &assigned));
    if (assigned) {
      *out_result = LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_ASSIGNED;
      return iree_ok_status();
    }
  }

  loom_value_id_t inline_ignored_value_ids[8];
  loom_low_allocation_concat_reservation_sources_t reservation_sources;
  IREE_RETURN_IF_ERROR(loom_low_allocation_concat_reservation_prepare_sources(
      context->search_context, result_interval, &result_range,
      inline_ignored_value_ids, IREE_ARRAYSIZE(inline_ignored_value_ids),
      context->arena, &reservation_sources));
  loom_low_placement_relation_t reservation_relation = *relation;
  if (can_redirect_reservation) {
    reservation_relation.result_ordinal = reservation_edge->result_ordinal;
  } else {
    reservation_interval = result_interval;
  }
  loom_low_allocation_assignment_t reservation;
  IREE_RETURN_IF_ERROR(loom_low_allocation_concat_reservation_find(
      context->search_context, interval, &reservation_relation,
      reservation_interval, &result_range, &reservation_sources,
      source_has_unique_affinity_path, &reservation));
  if (reservation.value_id == LOOM_VALUE_ID_INVALID) {
    return iree_ok_status();
  }
  const bool assigned_source = reservation.value_id == interval->value_id;
  IREE_RETURN_IF_ERROR(context->append_assignment(
      context->user_data, &reservation,
      assigned_source ? NULL : reservation_sources.ignored_value_ids,
      assigned_source ? 0 : reservation_sources.ignored_value_count));
  if (assigned_source) {
    *out_result = LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_ASSIGNED;
    return iree_ok_status();
  }
  result_assignment =
      loom_low_allocation_coalescing_current_assignment_for_value_ordinal(
          context, reservation_relation.result_ordinal);
  IREE_RETURN_IF_ERROR(
      loom_low_allocation_coalescing_assign_concat_source_from_result(
          context, interval, &reservation_relation, result_assignment,
          &assigned));
  if (assigned) {
    *out_result = LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_ASSIGNED;
  }
  return iree_ok_status();
}

iree_status_t loom_low_allocation_coalescing_assign_concat_source_interval(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval, bool* out_assigned) {
  *out_assigned = false;
  loom_value_ordinal_t source_ordinal = LOOM_VALUE_ORDINAL_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_low_allocation_coalescing_value_ordinal_for_interval(
          context, interval, &source_ordinal));
  const loom_low_placement_relation_range_t source_range =
      loom_low_placement_relation_range_for_source_value_ordinal(
          context->placement, source_ordinal);
  bool has_authored_concat_relation = false;
  for (uint32_t source_index = 0; source_index < source_range.count;
       ++source_index) {
    const uint32_t relation_index =
        context->placement
            ->relation_indices_by_source_ordinal[source_range.start +
                                                 source_index];
    const loom_low_placement_relation_t* relation =
        &context->placement->relations[relation_index];
    has_authored_concat_relation |=
        relation->cause == LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT;
    loom_low_allocation_concat_source_result_t result =
        LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_UNHANDLED;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_coalescing_assign_concat_source_relation(
            context, interval, relation,
            /*source_has_unique_affinity_path=*/false, &result));
    if (result != LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_UNHANDLED) {
      *out_assigned =
          result == LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_ASSIGNED;
      return iree_ok_status();
    }
    if (relation->cause != LOOM_LOW_PLACEMENT_CAUSE_TIED_RESULT) {
      continue;
    }
    const loom_low_placement_relation_range_t tied_result_source_range =
        loom_low_placement_relation_range_for_source_value_ordinal(
            context->placement, relation->result_ordinal);
    for (uint32_t tied_source_index = 0;
         tied_source_index < tied_result_source_range.count;
         ++tied_source_index) {
      const uint32_t tied_source_relation_index =
          context->placement->relation_indices_by_source_ordinal
              [tied_result_source_range.start + tied_source_index];
      const loom_low_placement_relation_t* tied_source_relation =
          &context->placement->relations[tied_source_relation_index];
      loom_low_placement_relation_t composed_relation;
      if (!loom_low_placement_relation_compose_tied_concat_source(
              relation, tied_source_relation, &composed_relation)) {
        continue;
      }
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_coalescing_assign_concat_source_relation(
              context, interval, &composed_relation,
              /*source_has_unique_affinity_path=*/false, &result));
      if (result != LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_UNHANDLED) {
        *out_assigned =
            result == LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_ASSIGNED;
        return iree_ok_status();
      }
    }
  }
  if (!has_authored_concat_relation) {
    loom_low_placement_relation_t affinity_relation;
    if (loom_low_allocation_concat_affinity_relation_for_source(
            context->concat_affinity, source_ordinal, &affinity_relation)) {
      loom_low_allocation_concat_source_result_t result =
          LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_UNHANDLED;
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_coalescing_assign_concat_source_relation(
              context, interval, &affinity_relation,
              /*source_has_unique_affinity_path=*/true, &result));
      *out_assigned =
          result == LOOM_LOW_ALLOCATION_CONCAT_SOURCE_RESULT_ASSIGNED;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_low_allocation_coalescing_assign_edge_source_interval(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval,
    loom_value_ordinal_t source_ordinal, bool* out_assigned);

iree_status_t loom_low_allocation_coalescing_assign_structural_interval(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval, bool* out_assigned) {
  *out_assigned = false;
  loom_value_ordinal_t result_ordinal = LOOM_VALUE_ORDINAL_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_low_allocation_coalescing_value_ordinal_for_interval(
          context, interval, &result_ordinal));
  const loom_low_placement_relation_range_t range =
      loom_low_placement_relation_range_for_value_ordinal(context->placement,
                                                          result_ordinal);
  bool considered_edge_source = false;
  for (uint32_t i = 0; i < range.count; ++i) {
    const loom_low_placement_relation_t* relation =
        &context->placement->relations[range.start + i];
    if (!loom_low_placement_relation_can_alias(relation)) {
      continue;
    }
    // A direct transfer can preserve its input without reading it. Choosing
    // a later edge destination instead may force an early move and completion
    // wait. Composites and joins retain downstream affinity: it avoids
    // assembling an intermediate tuple or moving loop storage on a backedge.
    if (!considered_edge_source &&
        (relation->cause == LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT ||
         loom_low_placement_cause_is_edge(relation->cause))) {
      considered_edge_source = true;
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_coalescing_assign_edge_source_interval(
              context, interval, result_ordinal, out_assigned));
      if (*out_assigned) {
        return iree_ok_status();
      }
    }
    switch (relation->cause) {
      case LOOM_LOW_PLACEMENT_CAUSE_LOW_COPY: {
        IREE_RETURN_IF_ERROR(
            loom_low_allocation_coalescing_assign_transfer_interval(
                context, interval, relation, out_assigned));
        if (*out_assigned) {
          return iree_ok_status();
        }
        break;
      }
      case LOOM_LOW_PLACEMENT_CAUSE_LOW_MOVE: {
        IREE_RETURN_IF_ERROR(
            loom_low_allocation_coalescing_assign_transfer_interval(
                context, interval, relation, out_assigned));
        if (*out_assigned) {
          return iree_ok_status();
        }
        break;
      }
      case LOOM_LOW_PLACEMENT_CAUSE_LOW_SLICE: {
        IREE_RETURN_IF_ERROR(
            loom_low_allocation_coalescing_assign_relation_interval(
                context, interval, relation, out_assigned));
        if (*out_assigned) {
          return iree_ok_status();
        }
        break;
      }
      case LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT: {
        IREE_RETURN_IF_ERROR(
            loom_low_allocation_coalescing_assign_concat_interval(
                context, interval, result_ordinal, &range, out_assigned));
        return iree_ok_status();
      }
      case LOOM_LOW_PLACEMENT_CAUSE_LOW_BRANCH: {
        IREE_RETURN_IF_ERROR(
            loom_low_allocation_coalescing_assign_edge_destination_interval(
                context, interval, relation, out_assigned));
        if (*out_assigned) {
          return iree_ok_status();
        }
        break;
      }
      case LOOM_LOW_PLACEMENT_CAUSE_LOW_SCF_LOOP_ENTRY:
      case LOOM_LOW_PLACEMENT_CAUSE_LOW_SCF_YIELD:
      case LOOM_LOW_PLACEMENT_CAUSE_LOW_SCF_CONDITION: {
        IREE_RETURN_IF_ERROR(
            loom_low_allocation_coalescing_assign_edge_destination_interval(
                context, interval, relation, out_assigned));
        if (*out_assigned) {
          return iree_ok_status();
        }
        break;
      }
      default:
        break;
    }
  }
  if (considered_edge_source) {
    return iree_ok_status();
  }
  return loom_low_allocation_coalescing_assign_edge_source_interval(
      context, interval, result_ordinal, out_assigned);
}

static iree_status_t loom_low_allocation_coalescing_assign_edge_source_interval(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval,
    loom_value_ordinal_t source_ordinal, bool* out_assigned) {
  *out_assigned = false;
  const loom_low_placement_relation_range_t source_range =
      loom_low_placement_relation_range_for_source_value_ordinal(
          context->placement, source_ordinal);

  // Forward joins are commonly allocated after all of their incoming values.
  // When another predecessor is already assigned, use its location as the
  // join's provisional anchor instead of independently packing this source.
  // Later allocation of the destination can then preserve both incoming
  // values without an edge copy. Assignment order is the stable chronology of
  // the allocator; relation collection order follows block layout and must not
  // select the anchor.
  const loom_low_allocation_assignment_t* best_sibling_assignment = NULL;
  uint32_t best_assignment_index = UINT32_MAX;
  uint32_t best_location_base = UINT32_MAX;
  loom_low_coalescing_policy_t sibling_policy = LOOM_LOW_COALESCE_IF_FREE;
  loom_low_allocation_preference_query_t sibling_preferences = {0};
  bool sibling_preferences_prepared = false;
  for (uint32_t source_index = 0; source_index < source_range.count;
       ++source_index) {
    const uint32_t relation_index =
        context->placement
            ->relation_indices_by_source_ordinal[source_range.start +
                                                 source_index];
    const loom_low_placement_relation_t* relation =
        &context->placement->relations[relation_index];
    if (!loom_low_allocation_coalescing_relation_source_matches_edge_interval(
            relation, interval)) {
      continue;
    }

    const loom_low_allocation_assignment_t* destination_assignment =
        loom_low_allocation_coalescing_current_assignment_for_value_ordinal(
            context, relation->result_ordinal);
    if (destination_assignment == NULL) {
      if (!loom_low_allocation_coalescing_is_forward_branch_alias_relation(
              context, relation)) {
        continue;
      }
      const loom_low_placement_relation_range_t destination_range =
          loom_low_placement_relation_range_for_value_ordinal(
              context->placement, relation->result_ordinal);
      const loom_low_allocation_branch_sources_t* published =
          destination_range.count > 2 ? context->branch_sources : NULL;
      const uint32_t sibling_count =
          published ? published->counts_by_result[relation->result_ordinal]
                    : destination_range.count;
      for (uint32_t i = 0; i < sibling_count; ++i) {
        const uint32_t slot = destination_range.start + i;
        const loom_low_placement_relation_t* sibling_relation =
            &context->placement
                 ->relations[published ? published->relation_indices[slot]
                                       : slot];
        if (sibling_relation == relation ||
            sibling_relation->cause != LOOM_LOW_PLACEMENT_CAUSE_LOW_BRANCH ||
            !loom_low_allocation_coalescing_exact_storage_alias_relation(
                context, sibling_relation)) {
          continue;
        }
        uint32_t sibling_assignment_index = UINT32_MAX;
        const loom_low_allocation_assignment_t* sibling_assignment =
            loom_low_allocation_assignment_map_assignment_for_value_ordinal(
                context->assignment_map, sibling_relation->source_ordinal,
                &sibling_assignment_index);
        // Assignment indices increase as inputs are published. Locations
        // can still change through relocation or spilling.
        if (sibling_assignment_index > best_assignment_index) {
          if (published) {
            break;
          }
          continue;
        }
        if (!sibling_assignment ||
            !loom_low_allocation_assignment_is_register_like(
                sibling_assignment)) {
          continue;
        }
        uint32_t location_base = UINT32_MAX;
        bool found_location = false;
        IREE_RETURN_IF_ERROR(
            loom_low_allocation_coalescing_candidate_location_from_sibling_source(
                context, interval, relation, sibling_relation,
                sibling_assignment, &found_location, &location_base));
        if (!found_location) {
          continue;
        }
        const loom_low_allocation_assignment_t candidate = {
            .descriptor_reg_class_id = interval->value_class.register_class_id,
            .unit_count = interval->unit_count,
            .location_kind = sibling_assignment->location_kind,
            .location_base = location_base,
            .location_count = interval->unit_count,
        };
        if (!sibling_preferences_prepared) {
          sibling_preferences = loom_low_allocation_preference_prepare(
              context->search_context->preferences, context->placement,
              context->assignment_map, context->target_constraints,
              source_ordinal, LOOM_VALUE_ORDINAL_INVALID,
              context->search_context->preference_workspace);
          sibling_preferences_prepared = true;
        }
        if (loom_low_allocation_preference_penalty(
                context->search_context->descriptor_set, &sibling_preferences,
                &candidate, NULL) != 0 ||
            (sibling_assignment_index == best_assignment_index &&
             location_base >= best_location_base)) {
          continue;
        }
        sibling_policy =
            iree_any_bit_set(relation->flags,
                             LOOM_LOW_PLACEMENT_RELATION_FLAG_LOOP_UPDATE)
                ? LOOM_LOW_COALESCE_IF_FREE
                : LOOM_LOW_COALESCE_ALLOW_RELEASE;
        best_sibling_assignment = sibling_assignment;
        best_assignment_index = sibling_assignment_index;
        best_location_base = location_base;
      }
      continue;
    }

    if (!loom_low_allocation_assignment_is_register_like(
            destination_assignment) ||
        destination_assignment->descriptor_reg_class_id !=
            interval->value_class.register_class_id ||
        !loom_low_allocation_coalescing_assignment_unit_span_fits(
            destination_assignment, relation->result_unit_offset,
            relation->unit_count)) {
      continue;
    }

    uint16_t interval_reg_class_id = LOOM_LOW_REG_CLASS_NONE;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_target_constraints_resolve_reg_class(
            context->target_constraints, interval->value_class,
            &interval_reg_class_id, NULL));
    uint32_t source_location_base = 0;
    if (!loom_low_allocation_storage_find_corresponding_subrange_location(
            context->search_context->descriptor_set, interval_reg_class_id,
            destination_assignment->location_kind, interval->unit_count,
            relation->source_unit_offset, destination_assignment,
            relation->result_unit_offset, relation->unit_count,
            &source_location_base)) {
      continue;
    }
    const loom_value_id_t* ignored_value_ids = NULL;
    uint16_t ignored_value_count = 0;
    const loom_value_id_t destination_value_id =
        destination_assignment->value_id;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_coalescing_select_ignored_counterpart_value(
            context, interval, relation, destination_assignment,
            &destination_value_id, relation->result_unit_offset,
            relation->unit_count, &ignored_value_ids, &ignored_value_count));
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_coalescing_append_interval_at_location(
            context, interval, interval_reg_class_id,
            destination_assignment->location_kind, source_location_base,
            interval->unit_count, ignored_value_ids, ignored_value_count,
            /*ignored_storage_lease_value_ids=*/NULL,
            /*ignored_storage_lease_value_count=*/0,
            LOOM_LOW_COALESCE_ALLOW_RELEASE,
            /*shared_content=*/NULL, out_assigned));
    if (*out_assigned) {
      return iree_ok_status();
    }
  }
  if (best_sibling_assignment != NULL) {
    uint16_t interval_reg_class_id = LOOM_LOW_REG_CLASS_NONE;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_target_constraints_resolve_reg_class(
            context->target_constraints, interval->value_class,
            &interval_reg_class_id, NULL));
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_coalescing_append_interval_at_location(
            context, interval, interval_reg_class_id,
            best_sibling_assignment->location_kind, best_location_base,
            interval->unit_count,
            /*ignored_value_ids=*/NULL,
            /*ignored_value_count=*/0,
            /*ignored_storage_lease_value_ids=*/NULL,
            /*ignored_storage_lease_value_count=*/0, sibling_policy,
            /*shared_content=*/NULL, out_assigned));
  }
  return iree_ok_status();
}
