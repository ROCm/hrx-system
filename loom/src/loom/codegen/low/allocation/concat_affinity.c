// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/allocation/concat_affinity.h"

#include <string.h>

#include "loom/codegen/low/allocation/content_identity.h"
#include "loom/util/segmented_storage.h"

// One composed source span inside its terminal concat's storage.
typedef struct loom_low_allocation_concat_span_t {
  // Terminal concat result's local value ordinal.
  loom_value_ordinal_t result_ordinal;
  // First covered allocation unit in the indexed source value.
  uint32_t source_unit_offset;
  // First corresponding allocation unit in the terminal result.
  uint32_t result_unit_offset;
  // Covered unit count; zero means no unique concat destination. A zero span
  // with an invalid result ordinal rejects later propagated candidates.
  uint32_t unit_count;
} loom_low_allocation_concat_span_t;

#define LOOM_LOW_ALLOCATION_CONCAT_SPANS_PER_SEGMENT 1024u

typedef struct loom_low_allocation_concat_use_t {
  // Direct operation uses, saturated at two during construction.
  uint8_t direct_use_count : 2;
  // This value can trigger a reservation but its storage remains observable.
  uint8_t reservation_only : 1;
  // Requested low and high word positions. Conflicting uses set both bits.
  uint8_t pair_positions : 2;
} loom_low_allocation_concat_use_t;

struct loom_low_allocation_concat_affinity_t {
  // Composed spans indexed by local value ordinal in fixed pooled segments.
  loom_segmented_storage_t spans;
  // Per-value use facts shared by path propagation and location selection.
  loom_low_allocation_concat_use_t* uses;
};

static const loom_low_allocation_concat_span_t*
loom_low_allocation_concat_affinity_span(
    const loom_low_allocation_concat_affinity_t* affinity,
    loom_value_ordinal_t value_ordinal) {
  const loom_low_allocation_concat_span_t* segment =
      loom_segmented_storage_const_segment(
          &affinity->spans,
          value_ordinal / LOOM_LOW_ALLOCATION_CONCAT_SPANS_PER_SEGMENT);
  return &segment[value_ordinal % LOOM_LOW_ALLOCATION_CONCAT_SPANS_PER_SEGMENT];
}

static loom_low_allocation_concat_span_t*
loom_low_allocation_concat_affinity_mutable_span(
    loom_low_allocation_concat_affinity_t* affinity,
    loom_value_ordinal_t value_ordinal) {
  loom_low_allocation_concat_span_t* segment = loom_segmented_storage_segment(
      &affinity->spans,
      value_ordinal / LOOM_LOW_ALLOCATION_CONCAT_SPANS_PER_SEGMENT);
  return &segment[value_ordinal % LOOM_LOW_ALLOCATION_CONCAT_SPANS_PER_SEGMENT];
}

static void loom_low_allocation_concat_affinity_merge_span(
    loom_low_allocation_concat_affinity_t* affinity,
    loom_value_ordinal_t value_ordinal, loom_low_allocation_concat_span_t span,
    bool can_alias_storage) {
  loom_low_allocation_concat_span_t* retained =
      loom_low_allocation_concat_affinity_mutable_span(affinity, value_ordinal);
  if (retained->unit_count == 0) {
    if (retained->result_ordinal != LOOM_VALUE_ORDINAL_INVALID) {
      *retained = span;
      if (!can_alias_storage) {
        affinity->uses[value_ordinal].reservation_only = true;
      }
    }
    return;
  }
  if (retained->result_ordinal == span.result_ordinal &&
      retained->source_unit_offset == span.source_unit_offset &&
      retained->result_unit_offset == span.result_unit_offset &&
      retained->unit_count == span.unit_count) {
    if (!can_alias_storage) {
      affinity->uses[value_ordinal].reservation_only = true;
    }
    return;
  }
  *retained = (loom_low_allocation_concat_span_t){
      .result_ordinal = LOOM_VALUE_ORDINAL_INVALID,
  };
}

static void loom_low_allocation_concat_affinity_reject_span(
    loom_low_allocation_concat_affinity_t* affinity,
    loom_value_ordinal_t value_ordinal) {
  *loom_low_allocation_concat_affinity_mutable_span(affinity, value_ordinal) =
      (loom_low_allocation_concat_span_t){
          .result_ordinal = LOOM_VALUE_ORDINAL_INVALID,
      };
}

bool loom_low_allocation_concat_affinity_relation_for_source(
    const loom_low_allocation_concat_affinity_t* affinity,
    loom_value_ordinal_t source_ordinal,
    loom_low_placement_relation_t* out_relation) {
  if (affinity == NULL) {
    return false;
  }
  const loom_low_allocation_concat_span_t* span =
      loom_low_allocation_concat_affinity_span(affinity, source_ordinal);
  if (span->unit_count == 0) {
    return false;
  }
  *out_relation = (loom_low_placement_relation_t){
      .result_ordinal = span->result_ordinal,
      .source_ordinal = source_ordinal,
      .result_unit_offset = span->result_unit_offset,
      .source_unit_offset = span->source_unit_offset,
      .unit_count = span->unit_count,
      .kind = LOOM_LOW_PLACEMENT_RELATION_CONTIGUOUS_PART,
      .cause = LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT,
      .flags = LOOM_LOW_PLACEMENT_RELATION_FLAG_PREFERRED,
      .priority = 1,
      .source_operand_index = LOOM_LOW_PLACEMENT_SOURCE_OPERAND_NONE,
  };
  if (!affinity->uses[source_ordinal].reservation_only) {
    out_relation->flags |= LOOM_LOW_PLACEMENT_RELATION_FLAG_CAN_ALIAS_STORAGE;
  }
  return true;
}

bool loom_low_allocation_concat_affinity_project(
    const loom_low_allocation_concat_affinity_t* affinity,
    loom_low_placement_relation_t* relation) {
  if (affinity == NULL) {
    return false;
  }
  const loom_low_allocation_concat_span_t* span =
      loom_low_allocation_concat_affinity_span(affinity,
                                               relation->result_ordinal);
  if (span->unit_count == 0) {
    return false;
  }
  const loom_low_placement_relation_t parent = {
      .source_ordinal = relation->result_ordinal,
      .result_ordinal = span->result_ordinal,
      .source_unit_offset = span->source_unit_offset,
      .result_unit_offset = span->result_unit_offset,
      .unit_count = span->unit_count,
  };
  loom_low_placement_relation_t composed;
  if (!loom_low_placement_relation_compose(relation, &parent, &composed)) {
    return false;
  }
  relation->result_ordinal = composed.result_ordinal;
  relation->source_unit_offset = composed.source_unit_offset;
  relation->result_unit_offset = composed.result_unit_offset;
  relation->unit_count = composed.unit_count;
  return true;
}

bool loom_low_allocation_concat_affinity_prefers_pair_word(
    const loom_low_allocation_concat_affinity_t* affinity,
    loom_value_ordinal_t value_ordinal, uint32_t base) {
  return affinity &&
         affinity->uses[value_ordinal].pair_positions == (1u << (base & 1u));
}

// Fanout precludes an early aggregate reservation, but several materialized
// pairs can still agree on which word a scalar should occupy.
static void loom_low_allocation_concat_affinity_record_part(
    loom_low_allocation_concat_affinity_t* affinity,
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_liveness_analysis_t* liveness,
    const loom_low_placement_relation_t* part, bool unique) {
  const loom_value_ordinal_t source = part->source_ordinal;
  if (!loom_low_placement_relation_can_alias(part) ||
      iree_any_bit_set(part->flags,
                       LOOM_LOW_PLACEMENT_RELATION_FLAG_CAPTURED_PART)) {
    loom_low_allocation_concat_affinity_reject_span(affinity, source);
    return;
  }
  if (part->unit_count == 1 &&
      iree_any_bit_set(part->flags,
                       LOOM_LOW_PLACEMENT_RELATION_FLAG_MATERIALIZE_PART)) {
    const loom_liveness_interval_t* result =
        loom_liveness_interval_for_value_ordinal(liveness,
                                                 part->result_ordinal);
    if (result->unit_count == 2 &&
        iree_any_bit_set(
            descriptor_set->reg_classes[result->value_class.register_class_id]
                .flags,
            LOOM_LOW_REG_CLASS_FLAG_COMPOSED_EXCHANGE)) {
      affinity->uses[source].pair_positions |= 1u << part->result_unit_offset;
    }
  }
  if (!unique) {
    loom_low_allocation_concat_affinity_reject_span(affinity, source);
    return;
  }
  loom_low_placement_relation_t relation = *part;
  loom_low_allocation_concat_affinity_project(affinity, &relation);
  loom_low_allocation_concat_affinity_merge_span(
      affinity, source,
      (loom_low_allocation_concat_span_t){
          .result_ordinal = relation.result_ordinal,
          .source_unit_offset = relation.source_unit_offset,
          .result_unit_offset = relation.result_unit_offset,
          .unit_count = relation.unit_count,
      },
      /*can_alias_storage=*/true);
}

static bool loom_low_allocation_concat_affinity_storage_handoff_is_disjoint(
    const loom_low_allocation_unit_liveness_t* unit_liveness,
    loom_value_ordinal_t source_ordinal, uint32_t source_unit_count,
    loom_value_ordinal_t result_ordinal, const uint32_t* origins) {
  const uint32_t source_point_start =
      unit_liveness->values[source_ordinal].unit_point_start;
  const uint32_t result_acquisition =
      unit_liveness->values[result_ordinal].acquisition_start_point;
  if (source_point_start == UINT32_MAX || result_acquisition == UINT32_MAX) {
    return false;
  }
  for (uint32_t unit = 0; unit < source_unit_count; ++unit) {
    const uint32_t index = source_point_start + unit;
    if (unit_liveness->end_points[index] > result_acquisition ||
        (origins &&
         unit_liveness->end_points[origins[index]] > result_acquisition)) {
      return false;
    }
  }
  return true;
}

static iree_status_t loom_low_allocation_concat_affinity_propagate_paths(
    loom_low_allocation_concat_affinity_t* affinity,
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_placement_table_t* placement,
    const loom_liveness_analysis_t* liveness,
    const loom_low_allocation_unit_liveness_t* unit_liveness,
    iree_arena_allocator_t* arena) {
  if (liveness->operation_count == 0) {
    return iree_ok_status();
  }

  uint32_t max_operation_point = 0;
  for (iree_host_size_t i = 0; i < liveness->operation_count; ++i) {
    const loom_liveness_operation_point_t* operation =
        loom_liveness_operation_at(liveness, (uint32_t)i);
    max_operation_point = iree_max(max_operation_point, operation->end_point);
    for (uint32_t use_index = 0; use_index < operation->direct_use_count;
         ++use_index) {
      const loom_value_ordinal_t ordinal = loom_liveness_operation_use_ordinal(
          liveness, operation->use_start + use_index);
      if (affinity->uses[ordinal].direct_use_count < 2) {
        ++affinity->uses[ordinal].direct_use_count;
      }
    }
  }

  iree_arena_allocator_t scratch_arena;
  iree_arena_initialize(arena->block_pool, &scratch_arena);
  uint32_t* result_heads_by_point = NULL;
  uint32_t* next_result_by_ordinal = NULL;
  iree_status_t status = iree_arena_allocate_array(
      &scratch_arena, (iree_host_size_t)max_operation_point + 1,
      sizeof(*result_heads_by_point), (void**)&result_heads_by_point);
  if (iree_status_is_ok(status)) {
    status = iree_arena_allocate_array(&scratch_arena, placement->value_count,
                                       sizeof(*next_result_by_ordinal),
                                       (void**)&next_result_by_ordinal);
  }
  if (!iree_status_is_ok(status)) {
    iree_arena_deinitialize(&scratch_arena);
    return status;
  }
  memset(result_heads_by_point, 0xFF,
         ((iree_host_size_t)max_operation_point + 1) *
             sizeof(*result_heads_by_point));
  memset(next_result_by_ordinal, 0xFF,
         placement->value_count * sizeof(*next_result_by_ordinal));

  for (loom_value_ordinal_t ordinal = 0; ordinal < placement->value_count;
       ++ordinal) {
    const loom_liveness_interval_t* interval =
        loom_liveness_interval_for_value_ordinal(liveness, ordinal);
    if (interval == NULL || interval->definition_point == UINT32_MAX ||
        interval->definition_point > max_operation_point) {
      continue;
    }
    next_result_by_ordinal[ordinal] =
        result_heads_by_point[interval->definition_point];
    result_heads_by_point[interval->definition_point] = ordinal;
  }

  for (iree_host_size_t reverse_index = liveness->operation_count;
       reverse_index > 0; --reverse_index) {
    const loom_liveness_operation_point_t* operation =
        loom_liveness_operation_at(liveness, (uint32_t)(reverse_index - 1));
    loom_value_ordinal_t result_ordinal = LOOM_VALUE_ORDINAL_INVALID;
    const loom_low_allocation_concat_span_t* result_span = NULL;
    for (loom_value_ordinal_t ordinal =
             result_heads_by_point[operation->end_point];
         ordinal != LOOM_VALUE_ORDINAL_INVALID;
         ordinal = next_result_by_ordinal[ordinal]) {
      const loom_liveness_interval_t* interval =
          loom_liveness_interval_for_value_ordinal(liveness, ordinal);
      const loom_low_allocation_concat_span_t* span =
          loom_low_allocation_concat_affinity_span(affinity, ordinal);
      const bool whole_span = span->unit_count != 0 &&
                              span->source_unit_offset == 0 &&
                              span->unit_count == interval->unit_count;
      if (!whole_span && !affinity->uses[ordinal].pair_positions) {
        continue;
      }
      if (result_ordinal != LOOM_VALUE_ORDINAL_INVALID) {
        result_ordinal = LOOM_VALUE_ORDINAL_INVALID;
        result_span = NULL;
        break;
      }
      result_ordinal = ordinal;
      result_span = span;
    }
    if (result_span == NULL) {
      continue;
    }

    const loom_liveness_interval_t* result_interval =
        loom_liveness_interval_for_value_ordinal(liveness, result_ordinal);
    const uint8_t positions = affinity->uses[result_ordinal].pair_positions;
    if (positions == 3 ||
        result_interval->value_class.type_kind != LOOM_TYPE_REGISTER) {
      continue;
    }
    const loom_low_reg_class_t* result_class =
        &descriptor_set
             ->reg_classes[result_interval->value_class.register_class_id];
    if (!positions &&
        !loom_low_reg_class_uses_explicit_physical_registers(result_class)) {
      continue;
    }
    // A slice can die here while the word it views remains live. Only a
    // uniquely dying word is likely to hand its position to the result.
    const uint32_t* origins =
        positions ? unit_liveness->content_identity->origins : NULL;
    loom_value_ordinal_t source_ordinal = LOOM_VALUE_ORDINAL_INVALID;
    bool source_can_handoff_storage = false;
    for (uint32_t i = 0; i < operation->direct_use_count; ++i) {
      const loom_value_ordinal_t candidate =
          loom_liveness_operation_use_ordinal(liveness,
                                              operation->use_start + i);
      const loom_liveness_interval_t* source_interval =
          loom_liveness_interval_for_value_ordinal(liveness, candidate);
      if (source_interval == NULL ||
          source_interval->unit_count != result_interval->unit_count ||
          !loom_liveness_value_class_equal(source_interval->value_class,
                                           result_interval->value_class)) {
        continue;
      }
      const bool can_handoff =
          loom_low_allocation_concat_affinity_storage_handoff_is_disjoint(
              unit_liveness, candidate, source_interval->unit_count,
              result_ordinal, origins);
      if (positions && (!can_handoff || source_ordinal == candidate)) {
        continue;
      }
      if (source_ordinal != LOOM_VALUE_ORDINAL_INVALID) {
        source_ordinal = LOOM_VALUE_ORDINAL_INVALID;
        break;
      }
      source_ordinal = candidate;
      source_can_handoff_storage = can_handoff;
    }
    if (source_ordinal == LOOM_VALUE_ORDINAL_INVALID) {
      continue;
    }
    if (positions) {
      affinity->uses[source_ordinal].pair_positions |= positions;
      continue;
    }
    bool can_alias_storage = false;
    if (source_can_handoff_storage) {
      if (affinity->uses[source_ordinal].direct_use_count > 1) {
        can_alias_storage = !affinity->uses[result_ordinal].reservation_only;
      } else {
        // A linear last-use chain has no competing placement to constrain.
        // Acting on every such path turns a copy-elision preference into an
        // early aggregate commitment and can make a feasible allocation fail.
        continue;
      }
    } else if (affinity->uses[source_ordinal].direct_use_count != 1) {
      continue;
    }
    loom_low_allocation_concat_affinity_merge_span(
        affinity, source_ordinal, *result_span, can_alias_storage);
  }

  iree_arena_deinitialize(&scratch_arena);
  return iree_ok_status();
}

iree_status_t loom_low_allocation_concat_affinity_build(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_placement_table_t* placement,
    const loom_liveness_analysis_t* liveness,
    const loom_low_allocation_unit_liveness_t* unit_liveness,
    iree_arena_allocator_t* arena,
    loom_low_allocation_concat_affinity_t** out_affinity) {
  *out_affinity = NULL;
  if (!iree_any_bit_set(placement->storage.flags,
                        LOOM_LOW_PLACEMENT_STORAGE_FLAG_CONCAT)) {
    return iree_ok_status();
  }
  loom_low_allocation_concat_affinity_t* affinity = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, sizeof(*affinity), (void**)&affinity));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, placement->value_count,
                                                 sizeof(*affinity->uses),
                                                 (void**)&affinity->uses));
  memset(affinity->uses, 0, placement->value_count * sizeof(*affinity->uses));
  loom_segmented_storage_initialize(
      iree_min(placement->value_count,
               LOOM_LOW_ALLOCATION_CONCAT_SPANS_PER_SEGMENT) *
          sizeof(loom_low_allocation_concat_span_t),
      iree_alignof(loom_low_allocation_concat_span_t), &affinity->spans);
  const uint32_t segment_count =
      placement->value_count / LOOM_LOW_ALLOCATION_CONCAT_SPANS_PER_SEGMENT +
      (placement->value_count % LOOM_LOW_ALLOCATION_CONCAT_SPANS_PER_SEGMENT !=
       0);
  for (uint32_t i = 0; i < segment_count; ++i) {
    void* segment = NULL;
    IREE_RETURN_IF_ERROR(
        loom_segmented_storage_append(&affinity->spans, arena, &segment));
    memset(segment, 0, affinity->spans.segment_size);
  }
  for (loom_value_ordinal_t cursor = 0;
       cursor < placement->storage_value_order_count; ++cursor) {
    const loom_value_ordinal_t value = placement->storage_value_order[cursor];
    const loom_low_placement_relation_range_t range =
        placement->ranges_by_source_ordinal[value];
    for (uint32_t i = 0; i < range.count; ++i) {
      const uint32_t index =
          placement->relation_indices_by_source_ordinal[range.start + i];
      const loom_low_placement_relation_t* part = &placement->relations[index];
      if (part->cause == LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT) {
        loom_low_allocation_concat_affinity_record_part(
            affinity, descriptor_set, liveness, part, range.count == 1);
      }
    }
  }
  IREE_RETURN_IF_ERROR(loom_low_allocation_concat_affinity_propagate_paths(
      affinity, descriptor_set, placement, liveness, unit_liveness, arena));
  *out_affinity = affinity;
  return iree_ok_status();
}
