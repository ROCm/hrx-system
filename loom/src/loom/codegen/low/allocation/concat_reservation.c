// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/allocation/concat_reservation.h"

#include "loom/codegen/low/allocation/live_range.h"
#include "loom/codegen/low/allocation/storage.h"
#include "loom/target/residency.h"

static bool loom_low_allocation_concat_reservation_source_has_unique_affinity(
    const loom_low_allocation_search_context_t* context,
    loom_value_ordinal_t source_ordinal) {
  return loom_low_placement_relation_range_for_source_value_ordinal(
             context->placement, source_ordinal)
             .count == 1;
}

iree_status_t loom_low_allocation_concat_reservation_prepare_sources(
    const loom_low_allocation_search_context_t* context,
    const loom_liveness_interval_t* result_interval,
    const loom_low_placement_relation_range_t* range,
    loom_value_id_t* inline_ignored_value_ids,
    iree_host_size_t inline_ignored_value_capacity,
    iree_arena_allocator_t* arena,
    loom_low_allocation_concat_reservation_sources_t* out_sources) {
  *out_sources = (loom_low_allocation_concat_reservation_sources_t){
      .ignored_value_ids = inline_ignored_value_ids,
  };
  const loom_low_descriptor_set_t* descriptor_set = context->descriptor_set;
  const uint16_t result_reg_class_id =
      result_interval->value_class.register_class_id;
  const loom_low_reg_class_t* result_reg_class =
      &descriptor_set->reg_classes[result_reg_class_id];
  const bool result_is_explicit =
      loom_low_reg_class_uses_explicit_physical_registers(result_reg_class);
  const loom_low_allocation_location_kind_t result_location_kind =
      loom_low_allocation_storage_reg_class_location_kind(result_reg_class);
  for (uint32_t i = 0; i < range->count; ++i) {
    const loom_low_placement_relation_t* relation =
        &context->placement->relations[range->start + i];
    if (relation->cause != LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT ||
        !loom_low_placement_relation_can_alias(relation)) {
      continue;
    }
    const loom_low_allocation_assignment_t* source_assignment =
        loom_low_allocation_assignment_map_assignment_for_value_ordinal(
            context->assignment_map, relation->source_ordinal, NULL);
    if (source_assignment != NULL &&
        !loom_low_allocation_concat_reservation_source_has_unique_affinity(
            context, relation->source_ordinal)) {
      // A committed source shared by multiple placement affinities cannot
      // uniquely anchor this aggregate. Keep it as real interference so the
      // result may assemble elsewhere and materialize only this source.
      continue;
    }
    if (out_sources->ignored_value_count == UINT16_MAX) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "low.concat placement source count exceeds "
                              "uint16_t");
    }
    ++out_sources->ignored_value_count;
    if (out_sources->source_constraint.kind ==
        LOOM_LOW_ALLOCATION_CONCAT_SOURCE_CONSTRAINT_INCOMPATIBLE) {
      continue;
    }
    // Ignoring a source's interference is safe only when the reservation
    // preserves its committed location, including repeated source operands.
    if (source_assignment == NULL) {
      const loom_low_allocation_resolved_fixed_value_t* fixed =
          loom_low_allocation_target_constraints_fixed_value_for_value_ordinal(
              context->target_constraints, relation->source_ordinal);
      source_assignment = fixed != NULL ? &fixed->assignment : NULL;
    }
    if (source_assignment == NULL) {
      continue;
    }
    if (result_is_explicit) {
      out_sources->source_constraint.kind =
          LOOM_LOW_ALLOCATION_CONCAT_SOURCE_CONSTRAINT_EXPLICIT_CANDIDATE;
      continue;
    }
    uint32_t result_location_base = 0;
    if (!loom_low_allocation_storage_find_corresponding_subrange_location(
            descriptor_set, result_reg_class_id, result_location_kind,
            result_interval->unit_count, relation->result_unit_offset,
            source_assignment, relation->source_unit_offset,
            relation->unit_count, &result_location_base) ||
        (out_sources->source_constraint.kind ==
             LOOM_LOW_ALLOCATION_CONCAT_SOURCE_CONSTRAINT_LINEAR_LOCATION &&
         out_sources->source_constraint.linear_result_location_base !=
             result_location_base)) {
      out_sources->source_constraint.kind =
          LOOM_LOW_ALLOCATION_CONCAT_SOURCE_CONSTRAINT_INCOMPATIBLE;
      continue;
    }
    out_sources->source_constraint.kind =
        LOOM_LOW_ALLOCATION_CONCAT_SOURCE_CONSTRAINT_LINEAR_LOCATION;
    out_sources->source_constraint.linear_result_location_base =
        result_location_base;
  }
  loom_value_id_t* ignored_value_ids = inline_ignored_value_ids;
  if (out_sources->ignored_value_count > inline_ignored_value_capacity) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, out_sources->ignored_value_count, sizeof(*ignored_value_ids),
        (void**)&ignored_value_ids));
    out_sources->ignored_value_ids = ignored_value_ids;
  }

  uint16_t ignored_value_index = 0;
  for (uint32_t i = 0; i < range->count; ++i) {
    const loom_low_placement_relation_t* relation =
        &context->placement->relations[range->start + i];
    if (relation->cause != LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT ||
        !loom_low_placement_relation_can_alias(relation)) {
      continue;
    }
    const loom_low_allocation_assignment_t* source_assignment =
        loom_low_allocation_assignment_map_assignment_for_value_ordinal(
            context->assignment_map, relation->source_ordinal, NULL);
    if (source_assignment != NULL &&
        !loom_low_allocation_concat_reservation_source_has_unique_affinity(
            context, relation->source_ordinal)) {
      continue;
    }
    ignored_value_ids[ignored_value_index++] = loom_low_placement_value_id(
        context->placement, relation->source_ordinal);
  }
  return iree_ok_status();
}

static bool loom_low_allocation_concat_reservation_align_up_u32(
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

// Returns whether all concat sources are produced in one compact assembly
// window immediately before the result. Reserving a long-lived result for an
// early source carries its transient pressure through unrelated packets; a
// compact source cluster instead has no useful placement lifetime of its own.
static bool
loom_low_allocation_concat_reservation_sources_form_compact_assembly(
    const loom_low_allocation_search_context_t* context,
    const loom_liveness_interval_t* result_interval,
    const loom_low_placement_relation_range_t* result_range) {
  uint32_t source_count = 0;
  uint32_t earliest_source_start = result_interval->start_point;
  for (uint32_t i = 0; i < result_range->count; ++i) {
    const loom_low_placement_relation_t* relation =
        &context->placement->relations[result_range->start + i];
    if (relation->cause != LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT) {
      continue;
    }
    const loom_liveness_interval_t* source_interval =
        loom_liveness_interval_for_value_ordinal(context->liveness,
                                                 relation->source_ordinal);
    if (source_interval == NULL ||
        source_interval->end_point != result_interval->start_point) {
      return false;
    }
    earliest_source_start =
        iree_min(earliest_source_start, source_interval->start_point);
    ++source_count;
  }
  return source_count != 0 &&
         result_interval->start_point - earliest_source_start <= source_count;
}

// Returns whether immediate hard tied-result sources construct a concat across
// nonconsecutive program points. Reserving those units protects partially
// filled destinations from interleaved temporaries while leaving tightly
// packed source sequences on the ordinary concat path.
static bool
loom_low_allocation_concat_reservation_has_fragmented_tied_source_assembly(
    const loom_low_allocation_search_context_t* context,
    const loom_low_placement_relation_range_t* result_range,
    const uint32_t* result_unit_start_points) {
  uint32_t earliest_start_point = UINT32_MAX;
  uint32_t latest_start_point = 0;
  uint32_t tied_piece_count = 0;
  for (uint32_t i = 0; i < result_range->count; ++i) {
    const loom_low_placement_relation_t* concat_relation =
        &context->placement->relations[result_range->start + i];
    if (concat_relation->cause != LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT) {
      continue;
    }
    const loom_liveness_interval_t* source_interval =
        loom_liveness_interval_for_value_ordinal(
            context->liveness, concat_relation->source_ordinal);
    if (source_interval == NULL) {
      continue;
    }
    const loom_low_placement_relation_range_t source_result_range =
        loom_low_placement_relation_range_for_value_ordinal(
            context->placement, concat_relation->source_ordinal);
    uint32_t piece_start_point = UINT32_MAX;
    for (uint32_t j = 0; j < source_result_range.count; ++j) {
      const loom_low_placement_relation_t* tied_relation =
          &context->placement->relations[source_result_range.start + j];
      loom_low_placement_relation_t composed_relation;
      if (!loom_low_placement_relation_compose_tied_concat_source(
              tied_relation, concat_relation, &composed_relation)) {
        continue;
      }
      if (tied_relation->op == NULL || concat_relation->op == NULL ||
          tied_relation->op->parent_block !=
              concat_relation->op->parent_block) {
        continue;
      }
      for (uint32_t unit_index = 0; unit_index < composed_relation.unit_count;
           ++unit_index) {
        const uint32_t start_point =
            result_unit_start_points[composed_relation.result_unit_offset +
                                     unit_index];
        if (start_point < source_interval->start_point) {
          piece_start_point = iree_min(piece_start_point, start_point);
        }
      }
    }
    if (piece_start_point != UINT32_MAX) {
      earliest_start_point = iree_min(earliest_start_point, piece_start_point);
      latest_start_point = iree_max(latest_start_point, piece_start_point);
      ++tied_piece_count;
    }
  }
  return tied_piece_count != 0 &&
         latest_start_point - earliest_start_point >= tied_piece_count;
}

// Returns whether any source has already committed to a location. Result
// reservations are anticipatory: once allocation has begun assembling the
// sources, sibling coalescing or the materialized-concat path owns the
// remaining placement decision.
static bool loom_low_allocation_concat_reservation_has_assigned_source(
    const loom_low_allocation_search_context_t* context,
    const loom_low_placement_relation_range_t* result_range) {
  for (uint32_t i = 0; i < result_range->count; ++i) {
    const loom_low_placement_relation_t* relation =
        &context->placement->relations[result_range->start + i];
    if (relation->cause == LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT &&
        loom_low_allocation_assignment_map_assignment_for_value_ordinal(
            context->assignment_map, relation->source_ordinal, NULL) != NULL) {
      return true;
    }
  }
  return false;
}

// Derives the complete source assignment whose related subrange corresponds
// unit-for-unit with |result|. This is a whole-value assignment because
// ignoring a fixed source excludes its entire tied storage component from
// conflict queries.
static iree_status_t
loom_low_allocation_concat_reservation_source_assignment_for_result(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_assignment_t* result,
    const loom_low_placement_relation_t* relation,
    const loom_liveness_interval_t* source_interval,
    loom_low_allocation_class_capacity_t* out_capacity,
    loom_low_allocation_assignment_t* out_assignment, bool* out_found) {
  *out_assignment = (loom_low_allocation_assignment_t){0};
  *out_found = false;
  IREE_RETURN_IF_ERROR(loom_low_allocation_target_constraints_interval_capacity(
      context->target_constraints, context->liveness, context->placement,
      source_interval, out_capacity));
  const bool result_is_explicit =
      loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          context->descriptor_set, result);
  uint32_t source_location_base = 0;
  const bool found =
      result_is_explicit && source_interval->unit_count == 1 &&
              out_capacity->descriptor_reg_class_id ==
                  result->descriptor_reg_class_id
          ? loom_low_allocation_storage_assignment_unit_physical_register(
                context->descriptor_set, result, relation->result_unit_offset,
                &source_location_base)
          : loom_low_allocation_storage_find_corresponding_subrange_location(
                context->descriptor_set, out_capacity->descriptor_reg_class_id,
                out_capacity->location_kind, source_interval->unit_count,
                relation->source_unit_offset, result,
                relation->result_unit_offset, relation->unit_count,
                &source_location_base);
  if (!found) {
    return iree_ok_status();
  }
  *out_assignment = (loom_low_allocation_assignment_t){
      .value_id = source_interval->value_id,
      .descriptor_reg_class_id = out_capacity->descriptor_reg_class_id,
      .unit_count = source_interval->unit_count,
      .location_kind = out_capacity->location_kind,
      .location_base = source_location_base,
      .location_count = source_interval->unit_count,
  };
  *out_found = true;
  return iree_ok_status();
}

static iree_status_t loom_low_allocation_concat_reservation_sources_fit(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_assignment_t* result,
    const loom_low_placement_relation_range_t* result_range,
    loom_value_ordinal_t checked_source, bool* out_fit) {
  *out_fit = false;
  const bool is_explicit =
      loom_low_allocation_storage_assignment_uses_explicit_physical_register(
          context->descriptor_set, result);
  for (uint32_t i = 0; i < result_range->count; ++i) {
    const loom_low_placement_relation_t* sibling_relation =
        &context->placement->relations[result_range->start + i];
    if (sibling_relation->cause != LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT ||
        !loom_low_placement_relation_can_alias(sibling_relation) ||
        sibling_relation->source_ordinal == checked_source) {
      continue;
    }
    const loom_liveness_interval_t* sibling_interval =
        loom_liveness_interval_for_value_ordinal(
            context->liveness, sibling_relation->source_ordinal);
    loom_low_allocation_class_capacity_t sibling_capacity = {0};
    loom_low_allocation_assignment_t sibling_assignment = {0};
    bool found_location = false;
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_concat_reservation_source_assignment_for_result(
            context, result, sibling_relation, sibling_interval,
            &sibling_capacity, &sibling_assignment, &found_location));
    const loom_low_allocation_assignment_t* assigned_sibling =
        loom_low_allocation_assignment_map_assignment_for_value_ordinal(
            context->assignment_map, sibling_relation->source_ordinal, NULL);
    if (assigned_sibling != NULL) {
      // The committed assignment is the authoritative placement. Rechecking
      // its original lifetime would ask the monotone active-set sweep about
      // program points it has already consumed.
      if (!found_location ||
          !loom_low_allocation_storage_assignment_locations_correspond(
              context->descriptor_set, assigned_sibling, &sibling_assignment)) {
        return iree_ok_status();
      }
      continue;
    }
    const uint32_t sibling_alignment =
        loom_low_allocation_live_range_interval_alignment(
            context->descriptor_set, context->liveness,
            context->placement->operand_constraints_by_interval,
            sibling_interval);
    const loom_low_allocation_resolved_fixed_value_t* fixed =
        loom_low_allocation_target_constraints_fixed_value_for_value_ordinal(
            context->target_constraints, sibling_relation->source_ordinal);
    if (!found_location ||
        (fixed != NULL &&
         !loom_low_allocation_storage_assignment_locations_correspond(
             context->descriptor_set, &fixed->assignment,
             &sibling_assignment)) ||
        !loom_low_allocation_target_constraints_location_range_fits_capacity(
            context->descriptor_set, &sibling_capacity,
            sibling_assignment.location_kind, sibling_assignment.location_base,
            sibling_interval->unit_count) ||
        (!is_explicit &&
         sibling_assignment.location_base % sibling_alignment != 0) ||
        loom_low_allocation_search_location_conflicts(
            context, sibling_interval, sibling_capacity.descriptor_reg_class_id,
            sibling_assignment.location_kind, sibling_assignment.location_base,
            sibling_interval->unit_count,
            /*ignored_value_ids=*/NULL,
            /*ignored_value_count=*/0,
            /*ignored_storage_lease_value_ids=*/NULL,
            /*ignored_storage_lease_value_count=*/0,
            LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FOR_PRESSURE,
            context->unit_liveness->content_identity)) {
      return iree_ok_status();
    }
  }
  *out_fit = true;
  return iree_ok_status();
}

// Returns whether normal placement of the current source can be extended to
// every sibling source without a materialized concat. This predicts the same
// locations that sibling coalescing will request later. This establishes a
// legal assembly candidate; instruction preferences may still favor another.
static iree_status_t
loom_low_allocation_concat_reservation_default_source_assembles_result(
    loom_low_allocation_search_context_t* context,
    const loom_low_placement_relation_t* relation,
    const loom_liveness_interval_t* result_interval,
    loom_low_allocation_class_capacity_t source_capacity,
    loom_low_allocation_class_capacity_t result_capacity,
    uint32_t source_location_base,
    const loom_low_placement_relation_range_t* result_range,
    bool* out_assembles_result) {
  *out_assembles_result = false;
  if (source_location_base > UINT32_MAX - relation->source_unit_offset) {
    return iree_ok_status();
  }
  const uint32_t source_unit_location =
      source_location_base + relation->source_unit_offset;
  if (source_unit_location < relation->result_unit_offset) {
    return iree_ok_status();
  }
  const uint32_t result_location_base =
      source_unit_location - relation->result_unit_offset;
  const uint32_t result_alignment =
      loom_low_allocation_live_range_interval_alignment(
          context->descriptor_set, context->liveness,
          context->placement->operand_constraints_by_interval, result_interval);
  if (result_location_base % result_alignment != 0 ||
      !loom_low_allocation_storage_reg_classes_share(
          context->descriptor_set, source_capacity.descriptor_reg_class_id,
          result_capacity.descriptor_reg_class_id) ||
      !loom_low_allocation_target_constraints_location_range_fits_capacity(
          context->descriptor_set, &result_capacity,
          source_capacity.location_kind, result_location_base,
          result_interval->unit_count)) {
    return iree_ok_status();
  }
  const loom_low_allocation_assignment_t result = {
      .descriptor_reg_class_id = result_capacity.descriptor_reg_class_id,
      .location_kind = result_capacity.location_kind,
      .location_base = result_location_base,
      .location_count = result_interval->unit_count,
  };
  bool sources_fit = false;
  IREE_RETURN_IF_ERROR(loom_low_allocation_concat_reservation_sources_fit(
      context, &result, result_range, LOOM_VALUE_ORDINAL_INVALID,
      &sources_fit));
  if (!sources_fit) {
    return iree_ok_status();
  }

  // A future reservation can begin after every source has been consumed but
  // still overlap the assembled result. Piece placement alone does not prove
  // that the result can keep the same storage for its longer lifetime.
  *out_assembles_result = !loom_low_allocation_search_location_conflicts(
      context, result_interval, result_capacity.descriptor_reg_class_id,
      source_capacity.location_kind, result_location_base,
      result_interval->unit_count,
      /*ignored_value_ids=*/NULL,
      /*ignored_value_count=*/0,
      /*ignored_storage_lease_value_ids=*/NULL,
      /*ignored_storage_lease_value_count=*/0,
      LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FOR_PRESSURE,
      context->unit_liveness->content_identity);
  return iree_ok_status();
}

// Chooses a concat result span that can also accept the current source slice.
// Scheduled allocation may see scalar concat sources long before the concat op,
// so selecting only for the future result interval can reserve a span that the
// current source cannot occupy without a packet-local move. A propagated
// nonaliasing relation instead uses the source only as an early trigger and
// chooses the future result independently.
static iree_status_t
loom_low_allocation_concat_reservation_find_location_for_source(
    loom_low_allocation_search_context_t* context,
    const loom_liveness_interval_t* source_interval,
    const loom_low_placement_relation_t* relation,
    const loom_liveness_interval_t* result_interval,
    const loom_low_placement_relation_range_t* result_range,
    const loom_low_allocation_concat_reservation_sources_t* sources,
    loom_low_allocation_class_capacity_t source_capacity,
    loom_low_allocation_class_capacity_t capacity,
    uint32_t reservation_start_point,
    loom_low_allocation_assignment_flags_t reservation_flags,
    bool source_has_unique_affinity_path,
    const loom_low_allocation_preference_query_t* preferences,
    uint32_t default_result_location_base, uint32_t minimum_base,
    uint32_t maximum_base, uint32_t* out_result_location_base,
    bool* out_found) {
  *out_found = false;
  const loom_low_reg_class_t* reg_class =
      &context->descriptor_set->reg_classes[capacity.descriptor_reg_class_id];
  const bool is_explicit =
      loom_low_reg_class_uses_explicit_physical_registers(reg_class);
  const bool uses_candidate_ordinals =
      is_explicit &&
      loom_low_reg_class_uses_contiguous_physical_register_candidates(
          reg_class);
  const bool source_can_alias_result =
      loom_low_placement_relation_can_alias(relation);
  const bool inherits_result_location =
      context->placement->relations[result_range->start].result_ordinal !=
      relation->result_ordinal;
  if (is_explicit && !source_has_unique_affinity_path) {
    // A shared or broadcast source cannot independently reserve one assembly.
    // Downstream affinities may inherit a fresh result placement; already
    // assigned edge destinations take precedence in concat coalescing.
    if (loom_low_placement_relation_range_for_source_value_ordinal(
            context->placement, relation->source_ordinal)
            .count != 1) {
      return iree_ok_status();
    }
  }
  if (result_interval->unit_count == 0 ||
      (capacity.is_bounded &&
       result_interval->unit_count > capacity.max_units)) {
    return iree_ok_status();
  }
  if (sources->source_constraint.kind ==
      LOOM_LOW_ALLOCATION_CONCAT_SOURCE_CONSTRAINT_INCOMPATIBLE) {
    return iree_ok_status();
  }
  const bool has_required_result_location =
      sources->source_constraint.kind ==
      LOOM_LOW_ALLOCATION_CONCAT_SOURCE_CONSTRAINT_LINEAR_LOCATION;
  const uint32_t required_result_location_base =
      sources->source_constraint.linear_result_location_base;
  const bool must_verify_sibling_sources =
      inherits_result_location ||
      sources->source_constraint.kind ==
          LOOM_LOW_ALLOCATION_CONCAT_SOURCE_CONSTRAINT_EXPLICIT_CANDIDATE;

  const uint32_t result_alignment =
      loom_low_allocation_live_range_interval_alignment(
          context->descriptor_set, context->liveness,
          context->placement->operand_constraints_by_interval, result_interval);
  const uint32_t source_alignment =
      source_can_alias_result
          ? loom_low_allocation_live_range_interval_alignment(
                context->descriptor_set, context->liveness,
                context->placement->operand_constraints_by_interval,
                source_interval)
          : 1;
  const uint32_t assigned_limit =
      loom_low_allocation_target_constraints_assigned_location_search_limit(
          context->target_constraints, capacity.descriptor_reg_class_id,
          capacity.location_kind);

  uint32_t last_base = 0;
  if (!is_explicit) {
    if (capacity.is_bounded) {
      last_base = capacity.max_units - result_interval->unit_count;
    } else if (!loom_low_allocation_concat_reservation_align_up_u32(
                   assigned_limit, result_alignment, &last_base)) {
      return iree_ok_status();
    }
  }

  loom_low_allocation_assignment_t reservation = {
      .value_id = result_interval->value_id,
      .descriptor_reg_class_id = capacity.descriptor_reg_class_id,
      .start_point = reservation_start_point,
      .end_point = loom_low_allocation_live_range_interval_storage_end_point(
          result_interval),
      .unit_count = result_interval->unit_count,
      .location_kind = capacity.location_kind,
      .location_count = result_interval->unit_count,
      .unit_point_start =
          loom_low_allocation_unit_liveness_point_start_for_value_ordinal(
              context->unit_liveness, context->liveness,
              relation->result_ordinal),
      .flags = reservation_flags,
  };
  if (reservation_start_point ==
      context->unit_liveness->values[relation->result_ordinal]
          .acquisition_start_point) {
    reservation.liveness_segments =
        loom_low_allocation_unit_liveness_storage_segment_range_for_value_ordinal(
            context->unit_liveness, context->liveness,
            relation->result_ordinal);
  }
  reservation.end_point =
      loom_low_allocation_live_range_assignment_max_unit_end_point(
          context->unit_liveness->end_points,
          context->unit_liveness->point_count, &reservation);
  const loom_low_descriptor_set_t* descriptor_set = context->descriptor_set;
  const uint32_t preferred_alignment =
      loom_low_allocation_scalar_packing_frontier(
          &context->scalar_packing, capacity.descriptor_reg_class_id)
          ? result_alignment
          : iree_max(result_alignment,
                     loom_low_reg_class_preferred_unit_alignment(
                         &descriptor_set
                              ->reg_classes[capacity.descriptor_reg_class_id],
                         result_interval->unit_count));
  loom_low_allocation_assignment_t source = {
      .value_id = source_interval->value_id,
      .descriptor_reg_class_id = source_capacity.descriptor_reg_class_id,
      .unit_count = source_interval->unit_count,
      .location_kind = source_capacity.location_kind,
      .location_count = source_interval->unit_count,
  };
  bool found = default_result_location_base != UINT32_MAX &&
               default_result_location_base >= minimum_base &&
               default_result_location_base <= maximum_base;
  uint32_t best_penalty = UINT32_MAX;
  uint32_t best_tier = 0;
  uint32_t tier_limit = 0;
  bool uniform_tier = true;
  if (preferences->use_count != 0 &&
      !loom_target_residency_model_is_empty(context->residency.model)) {
    const uint16_t reg_class_id = capacity.descriptor_reg_class_id;
    const uint32_t* extents =
        context->target_constraints->max_assigned_location_end_by_reg_class;
    tier_limit =
        loom_target_residency_evaluate_tier_with_direct_resource_override(
            context->residency, extents, reg_class_id, extents[reg_class_id]);
    // Residency is nonincreasing in the direct footprint. Equal endpoint
    // tiers therefore cover every legal linear candidate in the domain.
    uniform_tier =
        !is_explicit && capacity.is_bounded &&
        tier_limit ==
            loom_target_residency_evaluate_tier_with_direct_resource_override(
                context->residency, extents, reg_class_id,
                iree_max(extents[reg_class_id], capacity.max_units));
  }
  if (found) {
    reservation.location_base = default_result_location_base;
    source.location_base = default_result_location_base +
                           relation->result_unit_offset -
                           relation->source_unit_offset;
    best_penalty = loom_low_allocation_preference_penalty(
        descriptor_set, preferences, &source, &reservation);
    best_tier = uniform_tier
                    ? tier_limit
                    : loom_low_allocation_search_assignment_residency_tier(
                          context, &reservation);
    *out_result_location_base = default_result_location_base;
    if (best_penalty == 0 && best_tier == tier_limit) {
      *out_found = true;
      return iree_ok_status();
    }
  }
  // Intersect source and result bounds once for their fixed relative offset.
  // A composed tied source need not be contained in the result. Both spans
  // must have representable endpoints even for unbounded register classes.
  const int64_t source_delta = source_can_alias_result
                                   ? (int64_t)relation->result_unit_offset -
                                         (int64_t)relation->source_unit_offset
                                   : 0;
  uint32_t first_base = 0;
  if (!is_explicit) {
    const uint32_t result_limit =
        capacity.is_bounded ? capacity.max_units : UINT32_MAX;
    last_base = iree_min(last_base, result_limit - result_interval->unit_count);
    if (source_can_alias_result) {
      const uint32_t source_limit =
          source_capacity.is_bounded ? source_capacity.max_units : UINT32_MAX;
      if (source_interval->unit_count > source_limit) {
        *out_found = found;
        return iree_ok_status();
      }
      first_base = source_delta < 0 ? (uint32_t)-source_delta : 0;
      const int64_t last_source_base =
          (int64_t)(source_limit - source_interval->unit_count) - source_delta;
      if (last_source_base < first_base) {
        *out_found = found;
        return iree_ok_status();
      }
      last_base =
          (uint32_t)iree_min((uint64_t)last_base, (uint64_t)last_source_base);
    }
    first_base = iree_max(first_base, minimum_base);
    last_base = iree_min(last_base, maximum_base);
    if (last_base < first_base) {
      *out_found = found;
      return iree_ok_status();
    }
  }
  if (has_required_result_location &&
      (required_result_location_base < first_base ||
       required_result_location_base > last_base ||
       required_result_location_base % result_alignment != 0 ||
       !loom_low_allocation_target_constraints_location_range_fits_capacity(
           descriptor_set, &capacity, capacity.location_kind,
           required_result_location_base, result_interval->unit_count))) {
    *out_found = found;
    return iree_ok_status();
  }
  // A join can inherit an already assigned predecessor's layout. Test those
  // candidates before first fit, without publishing the destination until
  // the complete source assembly is also feasible.
  const loom_low_placement_relation_range_t incoming =
      context->placement->relations[result_range->start].result_ordinal !=
              relation->result_ordinal
          ? loom_low_placement_relation_range_for_value_ordinal(
                context->placement, relation->result_ordinal)
          : (loom_low_placement_relation_range_t){0};
  const uint64_t candidate_count =
      has_required_result_location
          ? 1
          : incoming.count +
                (is_explicit
                     ? loom_low_allocation_storage_explicit_location_candidate_count(
                           descriptor_set, capacity.descriptor_reg_class_id,
                           result_interval->unit_count)
                     : (uint64_t)last_base / result_alignment + 1);
  for (uint64_t candidate_index = 0; candidate_index < candidate_count;
       ++candidate_index) {
    uint32_t base = 0;
    if (has_required_result_location) {
      base = required_result_location_base;
    } else if (candidate_index < incoming.count) {
      const loom_low_placement_relation_t* edge =
          &context->placement->relations[incoming.start + candidate_index];
      if (!loom_low_placement_cause_is_edge(edge->cause) ||
          !loom_low_placement_relation_can_alias(edge)) {
        continue;
      }
      const loom_low_allocation_assignment_t* predecessor =
          loom_low_allocation_assignment_map_assignment_for_value_ordinal(
              context->assignment_map, edge->source_ordinal, NULL);
      if (predecessor == NULL ||
          !loom_low_allocation_storage_find_corresponding_subrange_location(
              descriptor_set, capacity.descriptor_reg_class_id,
              capacity.location_kind, result_interval->unit_count,
              edge->result_unit_offset, predecessor, edge->source_unit_offset,
              edge->unit_count, &base) ||
          (!is_explicit && (base < first_base || base > last_base ||
                            base % result_alignment != 0)) ||
          !loom_low_allocation_target_constraints_location_range_fits_capacity(
              descriptor_set, &capacity, capacity.location_kind, base,
              result_interval->unit_count)) {
        continue;
      }
    } else if (is_explicit) {
      const uint64_t explicit_candidate_index =
          candidate_index - incoming.count;
      if (!loom_low_allocation_storage_explicit_location_candidate(
              descriptor_set, capacity.descriptor_reg_class_id,
              result_interval->unit_count, (uint32_t)explicit_candidate_index,
              &base, /*out_first_candidate_ordinal=*/NULL,
              /*out_pressure_extent=*/NULL,
              /*out_packing_rank=*/NULL) ||
          (uses_candidate_ordinals && base % result_alignment != 0) ||
          !loom_low_allocation_target_constraints_location_range_fits_capacity(
              descriptor_set, &capacity, capacity.location_kind, base,
              result_interval->unit_count)) {
        continue;
      }
    } else {
      base = loom_low_allocation_search_linear_candidate_base(
          candidate_index - incoming.count, last_base, result_alignment,
          preferred_alignment);
      if (base < first_base) {
        continue;
      }
    }
    reservation.location_base = base;
    bool source_location_ok = !source_can_alias_result;
    uint32_t source_location_base = 0;
    if (source_can_alias_result && is_explicit) {
      if (source_interval->unit_count == 1) {
        // The declared result view already identifies each direct source
        // unit; physical IDs need not be consecutive or ordered by encoding.
        source_location_ok =
            loom_low_allocation_storage_assignment_unit_physical_register(
                descriptor_set, &reservation, relation->result_unit_offset,
                &source_location_base);
      } else {
        source_location_ok =
            loom_low_allocation_storage_find_corresponding_subrange_location(
                descriptor_set, capacity.descriptor_reg_class_id,
                capacity.location_kind, source_interval->unit_count,
                relation->source_unit_offset, &reservation,
                relation->result_unit_offset, relation->unit_count,
                &source_location_base);
      }
      source_location_ok =
          source_location_ok &&
          loom_low_allocation_target_constraints_location_range_fits_capacity(
              descriptor_set, &source_capacity, source_capacity.location_kind,
              source_location_base, source_interval->unit_count);
    } else if (source_can_alias_result) {
      source_location_base = (uint32_t)((int64_t)base + source_delta);
      source_location_ok = source_location_base % source_alignment == 0;
    }
    if (!source_location_ok) {
      continue;
    }
    uint32_t penalty = 0;
    uint32_t tier = 0;
    if (preferences->use_count != 0) {
      if (source_can_alias_result) {
        source.location_base = source_location_base;
        penalty = loom_low_allocation_preference_penalty(
            descriptor_set, preferences, &source, &reservation);
      } else {
        penalty = loom_low_allocation_preference_penalty(
            descriptor_set, preferences, &reservation, NULL);
      }
      if (found && best_tier == tier_limit && penalty >= best_penalty) {
        continue;
      }
      tier = uniform_tier
                 ? tier_limit
                 : loom_low_allocation_search_assignment_residency_tier(
                       context, &reservation);
      if (found && (tier < best_tier ||
                    (tier == best_tier && penalty >= best_penalty))) {
        continue;
      }
    }
    if (loom_low_allocation_search_assignment_conflicts(
            context, &reservation, /*check_active_assignments=*/true,
            sources->ignored_value_ids, sources->ignored_value_count,
            sources->ignored_value_ids, sources->ignored_value_count,
            LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FOR_PRESSURE,
            context->unit_liveness->content_identity) ||
        (source_can_alias_result &&
         loom_low_allocation_search_location_conflicts(
             context, source_interval, source_capacity.descriptor_reg_class_id,
             source_capacity.location_kind, source_location_base,
             source_interval->unit_count,
             /*ignored_value_ids=*/NULL,
             /*ignored_value_count=*/0,
             /*ignored_storage_lease_value_ids=*/NULL,
             /*ignored_storage_lease_value_count=*/0,
             LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FOR_PRESSURE,
             context->unit_liveness->content_identity))) {
      continue;
    }
    if (must_verify_sibling_sources) {
      bool sources_fit = false;
      IREE_RETURN_IF_ERROR(loom_low_allocation_concat_reservation_sources_fit(
          context, &reservation, result_range, relation->source_ordinal,
          &sources_fit));
      if (!sources_fit) {
        continue;
      }
    }
    found = true;
    best_tier = tier;
    best_penalty = penalty;
    *out_result_location_base = base;
    if (preferences->use_count == 0 ||
        (best_penalty == 0 && best_tier == tier_limit)) {
      *out_found = true;
      return iree_ok_status();
    }
  }
  *out_found = found;
  return iree_ok_status();
}

iree_status_t loom_low_allocation_concat_reservation_find(
    loom_low_allocation_search_context_t* context,
    const loom_liveness_interval_t* source_interval,
    const loom_low_placement_relation_t* relation,
    const loom_liveness_interval_t* result_interval,
    const loom_low_placement_relation_range_t* result_range,
    const loom_low_allocation_concat_reservation_sources_t* sources,
    bool source_has_unique_affinity_path,
    loom_low_allocation_assignment_t* out_assignment) {
  *out_assignment =
      (loom_low_allocation_assignment_t){.value_id = LOOM_VALUE_ID_INVALID};
  const uint32_t result_lifetime =
      result_interval->end_point - result_interval->start_point;
  const bool source_can_alias_result =
      loom_low_placement_relation_can_alias(relation);
  loom_low_allocation_class_capacity_t capacity = {0};
  IREE_RETURN_IF_ERROR(loom_low_allocation_target_constraints_interval_capacity(
      context->target_constraints, context->liveness, context->placement,
      result_interval, &capacity));

  if (sources->ignored_value_count == 0) {
    return iree_ok_status();
  }

  // Reuse the ordinary source choice if both assembly prediction and residency
  // comparison need it. No assignment is published between these decisions.
  enum {
    SOURCE_LOCATION_UNQUERIED,
    SOURCE_LOCATION_UNAVAILABLE,
    SOURCE_LOCATION_AVAILABLE,
  } source_location_state = SOURCE_LOCATION_UNQUERIED;
  uint32_t source_location_base = 0;
  loom_low_allocation_class_capacity_t source_capacity = {0};
  const bool has_preferences =
      (source_can_alias_result && loom_low_allocation_preference_has_uses(
                                      context->preferences, context->placement,
                                      relation->source_ordinal)) ||
      loom_low_allocation_preference_has_uses(
          context->preferences, context->placement, relation->result_ordinal);
  bool default_source_assembles_result = false;

  const bool sources_form_compact_assembly =
      loom_low_allocation_concat_reservation_sources_form_compact_assembly(
          context, result_interval, result_range);
  const uint32_t* result_unit_start_points =
      loom_low_allocation_unit_liveness_start_points_for_value_ordinal(
          context->unit_liveness, context->liveness, relation->result_ordinal);
  IREE_ASSERT(result_unit_start_points != NULL);
  const bool has_fragmented_tied_source_assembly =
      loom_low_allocation_concat_reservation_has_fragmented_tied_source_assembly(
          context, result_range, result_unit_start_points);
  // Scalar sources can cheaply reserve a future aggregate, and packet-local
  // or tied in-place sources must reserve before independently allocated
  // temporaries fragment their required span. Explicit physical views also
  // require choosing the aggregate before its first source: an independently
  // placed vector can occupy the wrong subrange even when all sources fit.
  if (source_can_alias_result && source_interval->unit_count != 1 &&
      result_lifetime != 1) {
    const bool uses_explicit_physical_registers =
        loom_low_reg_class_uses_explicit_physical_registers(
            &context->descriptor_set
                 ->reg_classes[capacity.descriptor_reg_class_id]);
    const bool favor_result_reservation = uses_explicit_physical_registers ||
                                          sources_form_compact_assembly ||
                                          has_fragmented_tied_source_assembly;
    if (loom_low_allocation_concat_reservation_has_assigned_source(
            context, result_range)) {
      return iree_ok_status();
    }
    if (favor_result_reservation && !uses_explicit_physical_registers) {
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_target_constraints_interval_capacity(
              context->target_constraints, context->liveness,
              context->placement, source_interval, &source_capacity));
      source_location_state =
          loom_low_allocation_search_find_free_location(
              context, source_interval, source_capacity, &source_location_base)
              ? SOURCE_LOCATION_AVAILABLE
              : SOURCE_LOCATION_UNAVAILABLE;
      if (source_location_state == SOURCE_LOCATION_AVAILABLE) {
        IREE_RETURN_IF_ERROR(
            loom_low_allocation_concat_reservation_default_source_assembles_result(
                context, relation, result_interval, source_capacity, capacity,
                source_location_base, result_range,
                &default_source_assembles_result));
      }
      if (default_source_assembles_result && !has_preferences) {
        return iree_ok_status();
      }
    } else if (!favor_result_reservation &&
               loom_target_residency_model_is_empty(context->residency.model)) {
      return iree_ok_status();
    }
  }

  // Finish the ordinary query before borrowing aggregate query storage. Both
  // alternatives then score the same merged use set, with no double counting
  // when a preference names both the source and its future aggregate.
  if (source_can_alias_result && has_preferences &&
      source_location_state == SOURCE_LOCATION_UNQUERIED) {
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_target_constraints_interval_capacity(
            context->target_constraints, context->liveness, context->placement,
            source_interval, &source_capacity));
    source_location_state =
        loom_low_allocation_search_find_free_location(
            context, source_interval, source_capacity, &source_location_base)
            ? SOURCE_LOCATION_AVAILABLE
            : SOURCE_LOCATION_UNAVAILABLE;
    if (source_location_state == SOURCE_LOCATION_AVAILABLE &&
        !loom_low_reg_class_uses_explicit_physical_registers(
            &context->descriptor_set
                 ->reg_classes[capacity.descriptor_reg_class_id])) {
      IREE_RETURN_IF_ERROR(
          loom_low_allocation_concat_reservation_default_source_assembles_result(
              context, relation, result_interval, source_capacity, capacity,
              source_location_base, result_range,
              &default_source_assembles_result));
    }
  }
  if (source_can_alias_result &&
      source_location_state == SOURCE_LOCATION_UNQUERIED) {
    IREE_RETURN_IF_ERROR(
        loom_low_allocation_target_constraints_interval_capacity(
            context->target_constraints, context->liveness, context->placement,
            source_interval, &source_capacity));
  }
  const loom_low_allocation_preference_query_t preferences =
      loom_low_allocation_preference_prepare(
          context->preferences, context->placement, context->assignment_map,
          context->target_constraints,
          source_can_alias_result ? relation->source_ordinal
                                  : relation->result_ordinal,
          source_can_alias_result ? relation->result_ordinal
                                  : LOOM_VALUE_ORDINAL_INVALID,
          context->preference_workspace);
  const uint32_t default_result_location_base =
      default_source_assembles_result
          ? source_location_base + relation->source_unit_offset -
                relation->result_unit_offset
          : UINT32_MAX;

  uint32_t reservation_start_point =
      context->unit_liveness->values[relation->result_ordinal]
          .acquisition_start_point;
  loom_low_allocation_assignment_flags_t reservation_flags = 0;
  if (has_fragmented_tied_source_assembly) {
    reservation_flags = LOOM_LOW_ALLOCATION_ASSIGNMENT_FLAG_REFINED_UNIT_STARTS;
    for (uint32_t unit_index = 0; unit_index < result_interval->unit_count;
         ++unit_index) {
      reservation_start_point = iree_min(reservation_start_point,
                                         result_unit_start_points[unit_index]);
    }
  }

  uint32_t result_location_base = 0;
  bool found_result_location = false;
  // An assembly can claim many low registers before its result exists.
  // Prefer higher bases but keep the full legal range, including fixed
  // results or sources that anchor the assembly inside the prefix.
  const uint32_t preferred_minimum =
      loom_low_allocation_search_preferred_minimum(context, &capacity);
  const uint32_t range_count = preferred_minimum ? 2 : 1;
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0;
       i < range_count && !found_result_location && iree_status_is_ok(status);
       ++i) {
    const uint32_t first = i == 0 ? preferred_minimum : 0;
    const uint32_t last = i == 0 ? UINT32_MAX : preferred_minimum - 1;
    status = loom_low_allocation_concat_reservation_find_location_for_source(
        context, source_interval, relation, result_interval, result_range,
        sources, source_capacity, capacity, reservation_start_point,
        reservation_flags, source_has_unique_affinity_path, &preferences,
        default_result_location_base, first, last, &result_location_base,
        &found_result_location);
  }
  IREE_RETURN_IF_ERROR(status);
  if (!found_result_location) {
    return iree_ok_status();
  }
  if (result_location_base == default_result_location_base) {
    return iree_ok_status();
  }

  // Even compact assemblies can cross a residency cliff when preserving a
  // source lease. Compare ordinary placement only when the reservation lowers
  // residency; within the current tier, a second location search has no value.
  // Resources with no direct cliffs or derived consumers cannot lower a tier.
  const loom_target_residency_model_t* residency_model =
      context->residency.model;
  const uint16_t reg_class_id = capacity.descriptor_reg_class_id;
  const uint32_t* current_units_by_reg_class =
      context->target_constraints->max_assigned_location_end_by_reg_class;
  const uint32_t current_location_end =
      current_units_by_reg_class[reg_class_id];
  const loom_low_allocation_assignment_t result_assignment = {
      .descriptor_reg_class_id = reg_class_id,
      .location_kind = capacity.location_kind,
      .location_base = result_location_base,
      .location_count = result_interval->unit_count,
  };
  const uint32_t result_location_end =
      loom_low_allocation_storage_assignment_pressure_extent(
          context->descriptor_set, &result_assignment);
  if (source_can_alias_result && result_location_end > current_location_end &&
      !loom_target_residency_model_is_empty(residency_model) &&
      (loom_target_residency_direct_resource_cliff_range(
           &residency_model->direct_resources, reg_class_id)
               .count != 0 ||
       !loom_target_residency_derived_resource_table_is_empty(
           &residency_model->derived_resources))) {
    const uint32_t current_tier =
        loom_target_residency_evaluate_tier_with_direct_resource_override(
            context->residency, current_units_by_reg_class, reg_class_id,
            current_location_end);
    const uint32_t result_tier =
        loom_target_residency_evaluate_tier_with_direct_resource_override(
            context->residency, current_units_by_reg_class, reg_class_id,
            result_location_end);
    if (result_tier < current_tier &&
        source_location_state == SOURCE_LOCATION_UNQUERIED) {
      source_location_state =
          loom_low_allocation_search_find_free_location(
              context, source_interval, source_capacity, &source_location_base)
              ? SOURCE_LOCATION_AVAILABLE
              : SOURCE_LOCATION_UNAVAILABLE;
    }
    if (result_tier < current_tier &&
        source_location_state == SOURCE_LOCATION_AVAILABLE) {
      const loom_low_allocation_assignment_t source_assignment = {
          .descriptor_reg_class_id = reg_class_id,
          .location_kind = capacity.location_kind,
          .location_base = source_location_base,
          .location_count = source_interval->unit_count,
      };
      const uint32_t source_location_end =
          iree_max(current_location_end,
                   loom_low_allocation_storage_assignment_pressure_extent(
                       context->descriptor_set, &source_assignment));
      if (result_location_end > source_location_end) {
        const uint32_t source_tier =
            loom_target_residency_evaluate_tier_with_direct_resource_override(
                context->residency, current_units_by_reg_class, reg_class_id,
                source_location_end);
        if (result_tier < source_tier) {
          *out_assignment = source_assignment;
          out_assignment->value_id = source_interval->value_id;
          out_assignment->start_point =
              context->unit_liveness->values[relation->source_ordinal]
                  .acquisition_start_point;
          out_assignment->end_point =
              loom_low_allocation_live_range_interval_storage_end_point(
                  source_interval);
          out_assignment->unit_count = source_interval->unit_count;
          return iree_ok_status();
        }
      }
    }
  }

  *out_assignment = (loom_low_allocation_assignment_t){
      .value_id = result_interval->value_id,
      .descriptor_reg_class_id = capacity.descriptor_reg_class_id,
      .start_point = reservation_start_point,
      .end_point = loom_low_allocation_live_range_interval_storage_end_point(
          result_interval),
      .unit_count = result_interval->unit_count,
      .location_kind = capacity.location_kind,
      .location_base = result_location_base,
      .location_count = result_interval->unit_count,
      .flags = reservation_flags,
  };
  return iree_ok_status();
}
