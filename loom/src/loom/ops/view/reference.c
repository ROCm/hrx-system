// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/view/reference.h"

#include "iree/base/internal/math.h"
#include "loom/ops/encoding/storage.h"

//===----------------------------------------------------------------------===//
// Reference joins
//===----------------------------------------------------------------------===//

static bool loom_view_query_references(
    const loom_value_fact_table_t* lhs_table, loom_value_facts_t lhs,
    const loom_value_fact_table_t* rhs_table, loom_value_facts_t rhs,
    loom_value_fact_view_reference_t* out_lhs,
    loom_value_fact_view_reference_t* out_rhs) {
  return loom_value_facts_query_view_reference(&lhs_table->context, lhs,
                                               out_lhs) &&
         loom_value_facts_query_view_reference(&rhs_table->context, rhs,
                                               out_rhs);
}

static loom_value_fact_view_reference_t loom_view_join_reference_fields(
    loom_value_fact_view_reference_t lhs,
    loom_value_fact_view_reference_t rhs) {
  if (lhs.byte_origin_value_id == LOOM_VALUE_ID_INVALID ||
      lhs.byte_origin_value_id != rhs.byte_origin_value_id) {
    // The selected address becomes byte zero. Allocation and alias scope may
    // still agree across the two incoming views.
    loom_value_fact_view_rebase_byte_origin(&lhs, LOOM_VALUE_ID_INVALID);
    loom_value_fact_view_rebase_byte_origin(&rhs, LOOM_VALUE_ID_INVALID);
  }
  loom_value_fact_view_reference_t reference = {
      .address_alignment_log2 =
          iree_min(lhs.address_alignment_log2, rhs.address_alignment_log2),
      .root_minimum_alignment_log2 = iree_min(lhs.root_minimum_alignment_log2,
                                              rhs.root_minimum_alignment_log2),
      .may_have_address_window =
          lhs.may_have_address_window || rhs.may_have_address_window,
      .static_element_byte_count = lhs.static_element_byte_count,
      .memory_space = lhs.memory_space == rhs.memory_space
                          ? lhs.memory_space
                          : LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN,
      .root_value_id = lhs.root_value_id == rhs.root_value_id
                           ? lhs.root_value_id
                           : LOOM_VALUE_ID_INVALID,
      .byte_origin_value_id = lhs.byte_origin_value_id,
      .buffer_value_id = lhs.buffer_value_id == rhs.buffer_value_id
                             ? lhs.buffer_value_id
                             : LOOM_VALUE_ID_INVALID,
      .alias_scope_id = lhs.alias_scope_id == rhs.alias_scope_id
                            ? lhs.alias_scope_id
                            : LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE,
      .restrict_access =
          lhs.restrict_access.domain_id == rhs.restrict_access.domain_id &&
                  lhs.restrict_access.scope_id == rhs.restrict_access.scope_id
              ? lhs.restrict_access
              : (loom_value_fact_restrict_access_t){0},
      .nullability = lhs.nullability == rhs.nullability
                         ? lhs.nullability
                         : LOOM_VALUE_FACT_REFERENCE_NULLABILITY_UNKNOWN,
      .origin = loom_value_fact_reference_origin_meet(lhs.origin, rhs.origin),
  };
  lhs.base_byte_offset.extension_id = LOOM_VALUE_FACT_EXTENSION_ID_NONE;
  rhs.base_byte_offset.extension_id = LOOM_VALUE_FACT_EXTENSION_ID_NONE;
  lhs.footprint_byte_length.extension_id = LOOM_VALUE_FACT_EXTENSION_ID_NONE;
  rhs.footprint_byte_length.extension_id = LOOM_VALUE_FACT_EXTENSION_ID_NONE;
  loom_value_facts_meet(&lhs.base_byte_offset, &rhs.base_byte_offset,
                        &reference.base_byte_offset);
  loom_value_facts_meet(&lhs.footprint_byte_length, &rhs.footprint_byte_length,
                        &reference.footprint_byte_length);
  return reference;
}

static iree_status_t loom_view_meet_reference_extension(
    const loom_value_fact_domain_t* domain, const loom_module_t* module,
    loom_type_t type, loom_value_fact_table_t* target,
    const loom_value_fact_table_t* lhs_table, loom_value_facts_t lhs,
    const loom_value_fact_table_t* rhs_table, loom_value_facts_t rhs,
    loom_value_facts_t* inout_facts) {
  (void)domain;
  (void)module;
  (void)type;
  loom_value_fact_view_reference_t lhs_reference = {0};
  loom_value_fact_view_reference_t rhs_reference = {0};
  inout_facts->extension_id = LOOM_VALUE_FACT_EXTENSION_ID_NONE;
  if (!loom_view_query_references(lhs_table, lhs, rhs_table, rhs,
                                  &lhs_reference, &rhs_reference)) {
    return iree_ok_status();
  }
  loom_value_facts_t reference_facts = loom_value_facts_unknown();
  IREE_RETURN_IF_ERROR(loom_value_facts_make_view_reference(
      &target->context,
      loom_view_join_reference_fields(lhs_reference, rhs_reference),
      &reference_facts));
  inout_facts->extension_id = reference_facts.extension_id;
  return iree_ok_status();
}

static loom_value_facts_t loom_view_widen_reference_range(
    loom_value_facts_t previous, loom_value_facts_t next) {
  previous.extension_id = LOOM_VALUE_FACT_EXTENSION_ID_NONE;
  next.extension_id = LOOM_VALUE_FACT_EXTENSION_ID_NONE;
  if (loom_value_facts_equal(previous, next)) {
    return next;
  }
  loom_value_facts_t joined = loom_value_facts_unknown();
  loom_value_facts_meet(&previous, &next, &joined);
  // Range growth does not invalidate divisibility. The joined divisor descends
  // through positive divisors and converges independently of widened bounds.
  // Byte origins are signed displacements, unlike nonnegative footprints.
  // Retain the proven sign while forgetting expanding endpoint magnitudes.
  return loom_value_facts_make(joined.range_lo < 0 ? INT64_MIN : 0,
                               joined.range_hi > 0 ? INT64_MAX : 0,
                               joined.known_divisor);
}

static iree_status_t loom_view_widen_reference_extension(
    const loom_value_fact_domain_t* domain, const loom_module_t* module,
    loom_type_t type, loom_value_fact_table_t* target,
    const loom_value_fact_table_t* previous_table, loom_value_facts_t previous,
    const loom_value_fact_table_t* next_table, loom_value_facts_t next,
    uint32_t feedback_round, loom_value_facts_t* inout_facts) {
  (void)domain;
  (void)module;
  (void)type;
  (void)feedback_round;
  loom_value_fact_view_reference_t previous_reference = {0};
  loom_value_fact_view_reference_t next_reference = {0};
  inout_facts->extension_id = LOOM_VALUE_FACT_EXTENSION_ID_NONE;
  if (!loom_view_query_references(previous_table, previous, next_table, next,
                                  &previous_reference, &next_reference)) {
    return iree_ok_status();
  }
  loom_value_fact_view_reference_t reference =
      loom_view_join_reference_fields(previous_reference, next_reference);
  if (reference.byte_origin_value_id != LOOM_VALUE_ID_INVALID) {
    reference.base_byte_offset = loom_view_widen_reference_range(
        previous_reference.base_byte_offset, next_reference.base_byte_offset);
  }
  reference.footprint_byte_length =
      loom_view_widen_reference_range(previous_reference.footprint_byte_length,
                                      next_reference.footprint_byte_length);
  loom_value_facts_t reference_facts = loom_value_facts_unknown();
  IREE_RETURN_IF_ERROR(loom_value_facts_make_view_reference(
      &target->context, reference, &reference_facts));
  inout_facts->extension_id = reference_facts.extension_id;
  return iree_ok_status();
}

static iree_status_t loom_view_narrow_reference_extension(
    const loom_value_fact_domain_t* domain, const loom_module_t* module,
    loom_type_t type, loom_value_fact_table_t* target,
    const loom_value_fact_table_t* previous_table, loom_value_facts_t previous,
    const loom_value_fact_table_t* next_table, loom_value_facts_t next,
    loom_value_facts_t* inout_facts) {
  (void)domain;
  (void)module;
  (void)type;
  loom_value_fact_view_reference_t reference = {0};
  loom_value_fact_view_reference_t incoming = {0};
  loom_view_query_references(previous_table, previous, next_table, next,
                             &reference, &incoming);
  reference.may_have_address_window |= incoming.may_have_address_window;
  // Offset intervals are comparable only in the same retained coordinate.
  if (reference.byte_origin_value_id != LOOM_VALUE_ID_INVALID &&
      reference.byte_origin_value_id == incoming.byte_origin_value_id) {
    reference.base_byte_offset = loom_value_facts_narrow(
        LOOM_SCALAR_TYPE_I64, reference.base_byte_offset,
        incoming.base_byte_offset);
    reference.root_minimum_alignment_log2 =
        iree_max(reference.root_minimum_alignment_log2,
                 incoming.root_minimum_alignment_log2);
  }
  reference.address_alignment_log2 = iree_max(reference.address_alignment_log2,
                                              incoming.address_alignment_log2);
  reference.footprint_byte_length = loom_value_facts_narrow(
      LOOM_SCALAR_TYPE_OFFSET, reference.footprint_byte_length,
      incoming.footprint_byte_length);
  if (reference.memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN) {
    reference.memory_space = incoming.memory_space;
  }
  if (reference.nullability == LOOM_VALUE_FACT_REFERENCE_NULLABILITY_UNKNOWN) {
    reference.nullability = incoming.nullability;
  }
  loom_value_facts_t narrowed = loom_value_facts_unknown();
  IREE_RETURN_IF_ERROR(loom_value_facts_make_view_reference(
      &target->context, reference, &narrowed));
  inout_facts->extension_id = narrowed.extension_id;
  return iree_ok_status();
}

const loom_value_fact_domain_t loom_view_fact_domain = {
    .meet_extension = loom_view_meet_reference_extension,
    .widen_extension = loom_view_widen_reference_extension,
    .narrow_extension = loom_view_narrow_reference_extension,
};

//===----------------------------------------------------------------------===//
// Address and footprint facts
//===----------------------------------------------------------------------===//

static loom_value_facts_t loom_view_nonnegative_unknown_facts(void) {
  return loom_value_facts_make(0, INT64_MAX, 1);
}

static bool loom_view_facts_are_integer(loom_value_facts_t facts) {
  return !loom_value_facts_is_float(facts);
}

static loom_value_facts_t loom_view_clamp_nonnegative(
    loom_value_facts_t facts) {
  if (!loom_view_facts_are_integer(facts)) {
    return loom_view_nonnegative_unknown_facts();
  }
  if (facts.range_hi < 0) {
    return loom_view_nonnegative_unknown_facts();
  }
  int64_t lower_bound = facts.range_lo < 0 ? 0 : facts.range_lo;
  int64_t upper_bound = facts.range_hi < 0 ? 0 : facts.range_hi;
  int64_t divisor = facts.known_divisor > 0 ? facts.known_divisor : 1;
  return loom_value_facts_make(lower_bound, upper_bound, divisor);
}

static loom_value_facts_t loom_view_muli_nonnegative(loom_value_facts_t lhs,
                                                     loom_value_facts_t rhs) {
  lhs = loom_view_clamp_nonnegative(lhs);
  rhs = loom_view_clamp_nonnegative(rhs);
  loom_value_facts_t result = loom_value_facts_unknown();
  loom_value_facts_muli(&lhs, &rhs, &result);
  return loom_view_clamp_nonnegative(result);
}

static loom_value_facts_t loom_view_addi_nonnegative(loom_value_facts_t lhs,
                                                     loom_value_facts_t rhs) {
  lhs = loom_view_clamp_nonnegative(lhs);
  rhs = loom_view_clamp_nonnegative(rhs);
  loom_value_facts_t result = loom_value_facts_unknown();
  loom_value_facts_addi(&lhs, &rhs, &result);
  return loom_view_clamp_nonnegative(result);
}

static loom_value_facts_t loom_view_scale_by_element_bytes(
    loom_value_facts_t element_facts, int64_t static_element_byte_count) {
  if (loom_value_facts_is_zero(element_facts)) {
    return loom_value_facts_exact_i64(0);
  }
  if (static_element_byte_count < 0) {
    return loom_view_nonnegative_unknown_facts();
  }
  return loom_view_muli_nonnegative(
      element_facts, loom_value_facts_exact_i64(static_element_byte_count));
}

static int64_t loom_view_static_element_byte_count(
    const loom_fact_context_t* context, loom_type_t type) {
  uint32_t bit_count = loom_fact_context_element_bitwidth(context, type);
  if (bit_count <= 0 || (bit_count % 8) != 0) {
    return -1;
  }
  return bit_count / 8;
}

static loom_value_facts_t loom_view_dim_facts(
    const loom_fact_context_t* context, loom_type_t type, uint8_t axis) {
  if (!loom_type_dim_is_dynamic_at(type, axis)) {
    return loom_value_facts_exact_i64(loom_type_dim_static_size_at(type, axis));
  }
  loom_value_id_t dim_value_id = loom_type_dim_value_id_at(type, axis);
  if (!context || !context->table) {
    return loom_view_nonnegative_unknown_facts();
  }
  return loom_view_clamp_nonnegative(
      loom_value_fact_table_lookup(context->table, dim_value_id));
}

static loom_value_facts_t loom_view_element_count_facts(
    const loom_fact_context_t* context, loom_type_t type) {
  loom_value_facts_t element_count = loom_value_facts_exact_i64(1);
  uint8_t rank = loom_type_rank(type);
  for (uint8_t axis = 0; axis < rank; ++axis) {
    loom_value_facts_t dim = loom_view_dim_facts(context, type, axis);
    if (loom_value_facts_is_exact(dim) && dim.range_lo == 0) {
      return loom_value_facts_exact_i64(0);
    }
    element_count = loom_view_muli_nonnegative(element_count, dim);
  }
  return element_count;
}

typedef struct loom_view_address_layout_t {
  // Fact summary for static encodings or SSA encodings with analysis facts.
  loom_value_fact_address_layout_t summary;

  // Caller-owned stride facts used when decoding static strided encodings.
  loom_value_facts_t static_strides[LOOM_ENCODING_ADDRESS_LAYOUT_MAX_RANK];
} loom_view_address_layout_t;

static bool loom_view_address_layout(const loom_fact_context_t* context,
                                     const loom_module_t* module,
                                     loom_type_t view_type,
                                     loom_view_address_layout_t* out_layout) {
  *out_layout = (loom_view_address_layout_t){0};
  return loom_encoding_query_type_address_layout(
      context, module, view_type, out_layout->static_strides,
      IREE_ARRAYSIZE(out_layout->static_strides), &out_layout->summary);
}

static bool loom_view_dense_axis_stride_facts(
    const loom_fact_context_t* context, loom_type_t view_type, uint8_t axis,
    loom_value_facts_t* out_stride) {
  if (axis >= loom_type_rank(view_type)) {
    return false;
  }
  loom_value_facts_t stride = loom_value_facts_exact_i64(1);
  uint8_t rank = loom_type_rank(view_type);
  for (uint8_t suffix_axis = (uint8_t)(axis + 1); suffix_axis < rank;
       ++suffix_axis) {
    stride = loom_view_muli_nonnegative(
        stride, loom_view_dim_facts(context, view_type, suffix_axis));
  }
  *out_stride = stride;
  return true;
}

static bool loom_view_strided_summary_axis_stride_facts(
    loom_value_fact_address_layout_t layout, uint8_t axis,
    loom_value_facts_t* out_stride) {
  if (layout.kind != LOOM_VALUE_FACT_ADDRESS_LAYOUT_STRIDED ||
      axis >= layout.rank || !layout.strides) {
    return false;
  }
  *out_stride = loom_view_clamp_nonnegative(layout.strides[axis]);
  return true;
}

static bool loom_view_axis_stride_facts(const loom_fact_context_t* context,
                                        const loom_module_t* module,
                                        loom_type_t view_type, uint8_t axis,
                                        loom_value_facts_t* out_stride) {
  loom_view_address_layout_t layout = {0};
  if (!loom_view_address_layout(context, module, view_type, &layout)) {
    return false;
  }
  if (layout.summary.kind == LOOM_VALUE_FACT_ADDRESS_LAYOUT_DENSE) {
    return loom_view_dense_axis_stride_facts(context, view_type, axis,
                                             out_stride);
  }
  if (layout.summary.kind == LOOM_VALUE_FACT_ADDRESS_LAYOUT_STRIDED) {
    return loom_view_strided_summary_axis_stride_facts(layout.summary, axis,
                                                       out_stride);
  }
  return false;
}

static loom_value_facts_t loom_view_dense_footprint_facts(
    const loom_fact_context_t* context, loom_type_t view_type,
    int64_t static_element_byte_count) {
  return loom_view_scale_by_element_bytes(
      loom_view_element_count_facts(context, view_type),
      static_element_byte_count);
}

static loom_value_facts_t loom_view_extent_max_index_facts(
    loom_value_facts_t extent_facts) {
  extent_facts = loom_view_clamp_nonnegative(extent_facts);
  int64_t lower_bound =
      extent_facts.range_lo > 0 ? extent_facts.range_lo - 1 : 0;
  int64_t upper_bound =
      extent_facts.range_hi > 0 ? extent_facts.range_hi - 1 : 0;
  return loom_value_facts_make(lower_bound, upper_bound, 1);
}

static loom_value_facts_t loom_view_suffix_footprint_facts(
    const loom_fact_context_t* context, const loom_module_t* module,
    loom_type_t view_type, uint8_t first_axis,
    int64_t static_element_byte_count,
    const loom_value_fact_address_layout_t* address_layout) {
  uint8_t rank = loom_type_rank(view_type);
  loom_value_facts_t max_element_offset = loom_value_facts_exact_i64(0);
  bool may_be_empty = false;
  for (uint8_t axis = first_axis; axis < rank; ++axis) {
    loom_value_facts_t extent = loom_view_dim_facts(context, view_type, axis);
    if (loom_value_facts_is_exact(extent) && extent.range_lo == 0) {
      return loom_value_facts_exact_i64(0);
    }
    if (extent.range_lo == 0) {
      may_be_empty = true;
    }

    loom_value_facts_t stride = loom_value_facts_unknown();
    const bool has_stride =
        address_layout ? loom_view_strided_summary_axis_stride_facts(
                             *address_layout, axis, &stride)
                       : loom_view_axis_stride_facts(context, module, view_type,
                                                     axis, &stride);
    if (!has_stride) {
      return loom_view_nonnegative_unknown_facts();
    }
    loom_value_facts_t contribution = loom_view_muli_nonnegative(
        loom_view_extent_max_index_facts(extent), stride);
    max_element_offset =
        loom_view_addi_nonnegative(max_element_offset, contribution);
  }

  loom_value_facts_t element_span = loom_view_addi_nonnegative(
      max_element_offset, loom_value_facts_exact_i64(1));
  loom_value_facts_t byte_span =
      loom_view_scale_by_element_bytes(element_span, static_element_byte_count);
  if (may_be_empty && byte_span.range_lo > 0) {
    byte_span.range_lo = 0;
    loom_value_facts_recompute_flags(&byte_span);
  }
  return byte_span;
}

static loom_value_facts_t loom_view_footprint_facts(
    const loom_fact_context_t* context, const loom_module_t* module,
    loom_type_t view_type, int64_t static_element_byte_count,
    const loom_value_fact_address_layout_t* address_layout) {
  loom_view_address_layout_t layout = {0};
  if (address_layout) {
    layout.summary = *address_layout;
  } else {
    if (!loom_view_address_layout(context, module, view_type, &layout)) {
      return loom_view_nonnegative_unknown_facts();
    }
  }
  if (layout.summary.kind == LOOM_VALUE_FACT_ADDRESS_LAYOUT_DENSE) {
    return loom_view_dense_footprint_facts(context, view_type,
                                           static_element_byte_count);
  }
  if (layout.summary.kind == LOOM_VALUE_FACT_ADDRESS_LAYOUT_STRIDED) {
    return loom_view_suffix_footprint_facts(context, module, view_type, 0,
                                            static_element_byte_count,
                                            &layout.summary);
  }
  return loom_view_nonnegative_unknown_facts();
}

static bool loom_view_static_or_dynamic_index_facts(
    const loom_fact_context_t* context, loom_attribute_t static_indices,
    loom_value_slice_t dynamic_indices, uint8_t axis,
    loom_value_facts_t* out_index) {
  if (static_indices.kind != LOOM_ATTR_I64_ARRAY ||
      axis >= static_indices.count) {
    return false;
  }
  uint16_t dynamic_ordinal = 0;
  for (uint8_t i = 0; i <= axis; ++i) {
    int64_t static_index = static_indices.i64_array[i];
    if (static_index != INT64_MIN) {
      if (i == axis) {
        *out_index = loom_value_facts_exact_i64(static_index);
        return true;
      }
      continue;
    }
    if (i == axis) {
      if (dynamic_ordinal >= dynamic_indices.count || !context ||
          !context->table) {
        return false;
      }
      loom_value_id_t index_value_id = dynamic_indices.values[dynamic_ordinal];
      *out_index = loom_value_fact_table_lookup(context->table, index_value_id);
      return true;
    }
    ++dynamic_ordinal;
  }
  return false;
}

static bool loom_view_offsets_are_exact_zero(
    const loom_fact_context_t* context, loom_attribute_t static_offsets,
    loom_value_slice_t dynamic_offsets) {
  if (static_offsets.kind != LOOM_ATTR_I64_ARRAY) {
    return false;
  }
  for (uint16_t axis = 0; axis < static_offsets.count; ++axis) {
    loom_value_facts_t offset = loom_value_facts_unknown();
    if (!loom_view_static_or_dynamic_index_facts(
            context, static_offsets, dynamic_offsets, (uint8_t)axis, &offset)) {
      return false;
    }
    if (!loom_value_facts_is_exact(offset) || offset.range_lo != 0) {
      return false;
    }
  }
  return true;
}

static bool loom_view_subview_additional_byte_offset_facts(
    const loom_fact_context_t* context, const loom_module_t* module,
    loom_type_t source_type, loom_attribute_t static_offsets,
    loom_value_slice_t dynamic_offsets, int64_t static_element_byte_count,
    loom_value_facts_t* out_offset) {
  if (static_offsets.kind != LOOM_ATTR_I64_ARRAY ||
      static_offsets.count != loom_type_rank(source_type)) {
    return false;
  }
  if (loom_view_offsets_are_exact_zero(context, static_offsets,
                                       dynamic_offsets)) {
    *out_offset = loom_value_facts_exact_i64(0);
    return true;
  }
  if (static_element_byte_count < 0) {
    return false;
  }

  loom_value_facts_t element_offset = loom_value_facts_exact_i64(0);
  uint8_t rank = loom_type_rank(source_type);
  for (uint8_t axis = 0; axis < rank; ++axis) {
    loom_value_facts_t index = loom_value_facts_unknown();
    if (!loom_view_static_or_dynamic_index_facts(
            context, static_offsets, dynamic_offsets, axis, &index)) {
      return false;
    }
    if (loom_value_facts_is_exact(index) && index.range_lo == 0) {
      continue;
    }

    loom_value_facts_t stride = loom_value_facts_unknown();
    if (!loom_view_axis_stride_facts(context, module, source_type, axis,
                                     &stride)) {
      return false;
    }
    loom_value_facts_t contribution = loom_value_facts_unknown();
    loom_value_facts_muli(&index, &stride, &contribution);
    loom_value_facts_addi(&element_offset, &contribution, &element_offset);
  }

  const loom_value_facts_t element_bytes =
      loom_value_facts_exact_i64(static_element_byte_count);
  loom_value_facts_muli(&element_offset, &element_bytes, out_offset);
  return true;
}

static loom_value_fact_buffer_reference_t loom_view_default_buffer_reference(
    loom_value_id_t buffer_value_id) {
  return (loom_value_fact_buffer_reference_t){
      .maximum_byte_extent = loom_view_nonnegative_unknown_facts(),
      .minimum_alignment = 1,
      .memory_space = LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN,
      .root_value_id = buffer_value_id,
      .byte_origin_value_id = buffer_value_id,
      .alias_scope_id = LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE,
      .nullability = LOOM_VALUE_FACT_REFERENCE_NULLABILITY_UNKNOWN,
  };
}

static loom_value_fact_view_reference_t loom_view_default_view_reference(
    const loom_fact_context_t* context, loom_value_id_t source_value_id,
    loom_type_t source_type) {
  return (loom_value_fact_view_reference_t){
      .base_byte_offset = loom_value_facts_exact_i64(0),
      .footprint_byte_length = loom_view_nonnegative_unknown_facts(),
      .static_element_byte_count =
          loom_view_static_element_byte_count(context, source_type),
      .memory_space = LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN,
      .root_value_id = source_value_id,
      .byte_origin_value_id = source_value_id,
      .buffer_value_id = LOOM_VALUE_ID_INVALID,
      .alias_scope_id = LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE,
      .nullability = LOOM_VALUE_FACT_REFERENCE_NULLABILITY_UNKNOWN,
  };
}

// Resolve implicit self identities while the source SSA value is still known.
// Every projection forwards these identities before changing its byte range.
static loom_value_fact_view_reference_t loom_view_source_reference(
    const loom_fact_context_t* context, loom_value_id_t source_value_id,
    loom_value_facts_t source_facts, loom_type_t source_type) {
  loom_value_fact_view_reference_t reference =
      loom_view_default_view_reference(context, source_value_id, source_type);
  (void)loom_value_facts_query_view_reference(context, source_facts,
                                              &reference);
  reference.root_value_id = loom_value_fact_view_reference_resolve_root_value(
      reference, source_value_id);
  reference.byte_origin_value_id = loom_value_fact_reference_resolve(
      reference.byte_origin_value_id, source_value_id);
  return reference;
}

iree_status_t loom_view_reference_refine_restrict_access(
    loom_fact_context_t* context, loom_value_id_t source_value_id,
    loom_value_facts_t source_facts, loom_type_t source_type,
    loom_value_fact_restrict_access_t restrict_access,
    loom_value_facts_t* out) {
  loom_value_fact_view_reference_t reference = loom_view_source_reference(
      context, source_value_id, source_facts, source_type);
  reference.restrict_access = restrict_access;
  return loom_value_facts_make_view_reference(context, reference, out);
}

static void loom_view_reference_displace(
    loom_value_fact_view_reference_t* reference, loom_value_facts_t offset) {
  loom_value_facts_addi(&reference->base_byte_offset, &offset,
                        &reference->base_byte_offset);
  const uint64_t alignment = loom_value_fact_projected_alignment(
      loom_value_fact_view_root_alignment(reference),
      loom_value_fact_byte_offset_multiple(reference->base_byte_offset),
      loom_value_fact_view_address_alignment(reference),
      loom_value_fact_byte_offset_multiple(offset));
  reference->address_alignment_log2 =
      (uint8_t)iree_math_count_trailing_zeros_u64(alignment);
}

iree_status_t loom_view_reference_refine_alignment(
    loom_fact_context_t* context, loom_value_id_t source_value_id,
    loom_value_facts_t source_facts, loom_type_t source_type,
    uint64_t alignment, loom_value_facts_t* out) {
  loom_value_fact_view_reference_t reference = loom_view_source_reference(
      context, source_value_id, source_facts, source_type);
  reference.address_alignment_log2 =
      iree_max(reference.address_alignment_log2,
               (uint8_t)iree_math_count_trailing_zeros_u64(alignment));
  // Subtracting the displacement proves only the common alignment at byte
  // zero. Preserve that original coordinate for aliases and parameter.base.
  const uint64_t origin_alignment = loom_value_fact_displaced_alignment(
      alignment,
      loom_value_fact_byte_offset_multiple(reference.base_byte_offset));
  reference.root_minimum_alignment_log2 =
      iree_max(reference.root_minimum_alignment_log2,
               (uint8_t)iree_math_count_trailing_zeros_u64(origin_alignment));
  return loom_value_facts_make_view_reference(context, reference, out);
}

iree_status_t loom_view_reference_make_allocation(
    loom_fact_context_t* context, const loom_module_t* module,
    loom_value_id_t result, loom_type_t result_type, uint64_t minimum_alignment,
    loom_value_fact_memory_space_t memory_space, loom_value_facts_t* out) {
  loom_value_fact_view_reference_t reference =
      loom_view_default_view_reference(context, result, result_type);
  reference.footprint_byte_length = loom_view_footprint_facts(
      context, module, result_type, reference.static_element_byte_count,
      /*address_layout=*/NULL);
  reference.root_minimum_alignment_log2 =
      (uint8_t)iree_math_count_trailing_zeros_u64(minimum_alignment);
  reference.address_alignment_log2 = reference.root_minimum_alignment_log2;
  reference.memory_space = memory_space;
  reference.alias_scope_id = result;
  reference.nullability = LOOM_VALUE_FACT_REFERENCE_NULLABILITY_NON_NULL;
  reference.origin = context->reference_origin;
  if (reference.origin.kind != LOOM_VALUE_FACT_REFERENCE_ORIGIN_UNKNOWN) {
    reference.origin.kind = LOOM_VALUE_FACT_REFERENCE_ORIGIN_ALLOCATION;
  }
  IREE_RETURN_IF_ERROR(
      loom_value_facts_make_view_reference(context, reference, out));
  if (memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP) {
    loom_value_facts_mark_workgroup_uniform(out);
  } else {
    loom_value_facts_mark_lane_varying(out);
  }
  return iree_ok_status();
}

iree_status_t loom_view_reference_make_record(loom_fact_context_t* context,
                                              const loom_module_t* module,
                                              loom_value_id_t storage_value_id,
                                              loom_value_facts_t storage_facts,
                                              loom_type_t storage_type,
                                              loom_value_facts_t* out) {
  loom_value_fact_view_reference_t reference = loom_view_source_reference(
      context, storage_value_id, storage_facts, storage_type);
  const loom_value_facts_t last_slot = loom_view_extent_max_index_facts(
      loom_view_dim_facts(context, storage_type, 0));
  const loom_value_facts_t slot =
      loom_value_facts_make(0, last_slot.range_hi, 1);
  loom_value_facts_t stride = loom_value_facts_unknown();
  loom_value_facts_t offset = loom_view_nonnegative_unknown_facts();
  if (loom_view_axis_stride_facts(context, module, storage_type, 0, &stride)) {
    offset = loom_view_scale_by_element_bytes(
        loom_view_muli_nonnegative(slot, stride),
        reference.static_element_byte_count);
  }
  loom_view_reference_displace(&reference, offset);
  reference.footprint_byte_length = loom_view_suffix_footprint_facts(
      context, module, storage_type, 1, reference.static_element_byte_count,
      /*address_layout=*/NULL);
  return loom_value_facts_make_view_reference(context, reference, out);
}

iree_status_t loom_view_reference_make_buffer_view(
    loom_fact_context_t* context, const loom_module_t* module,
    loom_value_id_t buffer_value_id, loom_value_facts_t buffer_facts,
    loom_value_facts_t byte_offset_facts, loom_type_t result_type,
    loom_value_facts_t* out) {
  loom_value_fact_buffer_reference_t buffer_reference =
      loom_view_default_buffer_reference(buffer_value_id);
  (void)loom_value_facts_query_buffer_reference(context, buffer_facts,
                                                &buffer_reference);
  buffer_reference.root_value_id =
      loom_value_fact_buffer_reference_resolve_root_value(buffer_reference,
                                                          buffer_value_id);

  loom_value_fact_view_reference_t view_reference = {0};
  view_reference.base_byte_offset = byte_offset_facts;
  view_reference.base_byte_offset.extension_id =
      LOOM_VALUE_FACT_EXTENSION_ID_NONE;
  view_reference.static_element_byte_count =
      loom_view_static_element_byte_count(context, result_type);
  view_reference.footprint_byte_length = loom_view_footprint_facts(
      context, module, result_type, view_reference.static_element_byte_count,
      /*address_layout=*/NULL);
  view_reference.address_alignment_log2 =
      (uint8_t)iree_math_count_trailing_zeros_u64(
          loom_value_fact_displaced_alignment(
              buffer_reference.minimum_alignment,
              loom_value_fact_byte_offset_multiple(byte_offset_facts)));
  view_reference.root_minimum_alignment_log2 =
      (uint8_t)iree_math_count_trailing_zeros_u64(
          buffer_reference.minimum_alignment);
  view_reference.memory_space = buffer_reference.memory_space;
  view_reference.root_value_id = buffer_reference.root_value_id;
  view_reference.byte_origin_value_id = loom_value_fact_reference_resolve(
      buffer_reference.byte_origin_value_id, buffer_value_id);
  view_reference.buffer_value_id = buffer_value_id;
  view_reference.may_have_address_window =
      buffer_reference.may_have_address_window;
  view_reference.alias_scope_id = buffer_reference.alias_scope_id;
  view_reference.restrict_access = buffer_reference.restrict_access;
  view_reference.nullability = buffer_reference.nullability;
  view_reference.origin = buffer_reference.origin;
  return loom_value_facts_make_view_reference(context, view_reference, out);
}

iree_status_t loom_view_reference_make_unplaced_view(
    loom_fact_context_t* context, const loom_module_t* module,
    loom_value_id_t result_value_id, loom_value_facts_t buffer_facts,
    loom_type_t result_type, loom_value_facts_t* out) {
  loom_value_fact_buffer_reference_t buffer_reference =
      loom_view_default_buffer_reference(LOOM_VALUE_ID_INVALID);
  (void)loom_value_facts_query_buffer_reference(context, buffer_facts,
                                                &buffer_reference);
  loom_value_fact_view_reference_t view_reference =
      loom_view_default_view_reference(context, result_value_id, result_type);
  view_reference.footprint_byte_length = loom_view_footprint_facts(
      context, module, result_type, view_reference.static_element_byte_count,
      /*address_layout=*/NULL);
  view_reference.may_have_address_window =
      buffer_reference.may_have_address_window;
  view_reference.memory_space = buffer_reference.memory_space;
  view_reference.alias_scope_id = buffer_reference.alias_scope_id;
  view_reference.restrict_access = buffer_reference.restrict_access;
  view_reference.nullability = buffer_reference.nullability;
  view_reference.origin = buffer_reference.origin;
  return loom_value_facts_make_view_reference(context, view_reference, out);
}

// Combine the signed offsets before taking their alignment. A displaced
// view and a nonzero index can together reach a more aligned address.
static void loom_view_reference_apply_offsets(
    const loom_fact_context_t* context, const loom_module_t* module,
    loom_type_t source_type, loom_attribute_t static_offsets,
    loom_value_slice_t dynamic_offsets,
    loom_value_fact_view_reference_t* reference) {
  loom_value_facts_t additional_byte_offset = loom_value_facts_unknown();
  if (!loom_view_subview_additional_byte_offset_facts(
          context, module, source_type, static_offsets, dynamic_offsets,
          reference->static_element_byte_count, &additional_byte_offset)) {
    additional_byte_offset = loom_value_facts_unknown();
  }
  loom_view_reference_displace(reference, additional_byte_offset);
}

uint64_t loom_view_reference_indexed_alignment(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    loom_value_id_t view, loom_attribute_t static_indices,
    loom_value_slice_t dynamic_indices) {
  loom_value_fact_view_reference_t reference;
  if (!table ||
      !loom_value_facts_query_view_reference(
          &table->context, loom_value_fact_table_lookup(table, view),
          &reference) ||
      !(reference.root_minimum_alignment_log2 |
        reference.address_alignment_log2)) {
    return 1;
  }
  loom_view_reference_apply_offsets(
      &table->context, module, loom_module_value_type(module, view),
      static_indices, dynamic_indices, &reference);
  return loom_value_fact_view_address_alignment(&reference);
}

iree_status_t loom_view_reference_make_subview(
    loom_fact_context_t* context, const loom_module_t* module,
    loom_value_id_t source_value_id, loom_value_facts_t source_facts,
    loom_attribute_t static_offsets, loom_value_slice_t dynamic_offsets,
    loom_type_t source_type, loom_type_t result_type,
    const loom_value_fact_address_layout_t* result_address_layout,
    loom_value_facts_t* out) {
  loom_value_fact_view_reference_t view_reference = loom_view_source_reference(
      context, source_value_id, source_facts, source_type);
  view_reference.static_element_byte_count =
      loom_view_static_element_byte_count(context, result_type);
  loom_view_reference_apply_offsets(context, module, source_type,
                                    static_offsets, dynamic_offsets,
                                    &view_reference);
  view_reference.footprint_byte_length = loom_view_footprint_facts(
      context, module, result_type, view_reference.static_element_byte_count,
      result_address_layout);
  return loom_value_facts_make_view_reference(context, view_reference, out);
}

iree_status_t loom_view_reference_make_reinterpret(
    loom_fact_context_t* context, const loom_module_t* module,
    loom_value_id_t source_value_id, loom_value_facts_t source_facts,
    loom_type_t source_type, loom_type_t result_type, loom_value_facts_t* out) {
  loom_value_fact_view_reference_t view_reference = loom_view_source_reference(
      context, source_value_id, source_facts, source_type);
  view_reference.static_element_byte_count =
      loom_view_static_element_byte_count(context, result_type);
  view_reference.footprint_byte_length = loom_view_footprint_facts(
      context, module, result_type, view_reference.static_element_byte_count,
      /*address_layout=*/NULL);
  return loom_value_facts_make_view_reference(context, view_reference, out);
}
