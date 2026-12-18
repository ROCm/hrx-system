// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/source_memory_plan.h"

#include <stdint.h>

#include "iree/base/api.h"
#include "iree/base/internal/math.h"
#include "loom/analysis/view_regions.h"
#include "loom/codegen/low/memory_access.h"
#include "loom/ir/facts.h"
#include "loom/ir/integer_cast.h"
#include "loom/ir/module.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/util/fact_cast.h"

static bool loom_low_source_memory_static_view_vector_type(
    loom_type_t view_type, loom_type_t* out_vector_type,
    loom_low_source_memory_access_diagnostic_t* out_diagnostic) {
  *out_vector_type = loom_type_none();
  if (!loom_type_is_view(view_type) ||
      loom_type_rank(view_type) > LOOM_ENCODING_ADDRESS_LAYOUT_MAX_RANK) {
    out_diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_DESCRIBE_FAILED;
    return false;
  }

  const int32_t element_bit_count =
      loom_scalar_type_bitwidth(loom_type_element_type(view_type));
  if (element_bit_count <= 0 || (element_bit_count % 8) != 0) {
    out_diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_ELEMENT_WIDTH;
    return false;
  }

  int64_t lane_count = 1;
  const uint8_t rank = loom_type_rank(view_type);
  for (uint8_t i = 0; i < rank; ++i) {
    if (loom_type_dim_is_dynamic_at(view_type, i)) {
      out_diagnostic->rejection_bits |=
          LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VECTOR_LANE_COUNT;
      return false;
    }
    const int64_t dim_size = loom_type_dim_static_size_at(view_type, i);
    if (dim_size <= 0 ||
        !iree_checked_mul_i64(lane_count, dim_size, &lane_count) ||
        lane_count > UINT32_MAX) {
      out_diagnostic->rejection_bits |=
          LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VECTOR_LANE_COUNT;
      return false;
    }
  }

  *out_vector_type =
      loom_type_shaped_1d(LOOM_TYPE_VECTOR, loom_type_element_type(view_type),
                          loom_dim_pack_static(lane_count), /*encoding_id=*/0);
  return true;
}

static bool loom_low_source_memory_access_exact_i64(loom_value_facts_t facts,
                                                    int64_t* out_value) {
  *out_value = 0;
  if (!loom_value_facts_is_exact(facts) || loom_value_facts_is_float(facts)) {
    return false;
  }
  *out_value = facts.range_lo;
  return true;
}

static bool loom_low_source_memory_access_exact_i64_at(
    const loom_value_facts_t* facts, iree_host_size_t count,
    iree_host_size_t ordinal, int64_t* out_value) {
  *out_value = 0;
  if (ordinal >= count) {
    return false;
  }
  return loom_low_source_memory_access_exact_i64(facts[ordinal], out_value);
}

static bool loom_low_source_memory_access_offset_facts_are_identity_iota(
    const loom_fact_context_t* context, loom_value_facts_t facts,
    uint32_t lane_count) {
  loom_value_fact_vector_iota_t iota = {0};
  if (loom_value_facts_query_vector_iota(context, facts, &iota)) {
    int64_t base = 0;
    int64_t step = 0;
    int64_t lower = 0;
    int64_t upper = 0;
    return loom_low_source_memory_access_exact_i64(iota.base, &base) &&
           loom_low_source_memory_access_exact_i64(iota.step, &step) &&
           base == 0 && step == 1 &&
           loom_value_fact_vector_iota_bounds(iota, lane_count, &lower, &upper);
  }

  loom_value_fact_small_static_lanes_t lanes = {0};
  if (!loom_value_facts_query_small_static_lanes(context, facts, &lanes)) {
    return false;
  }
  for (iree_host_size_t i = 0; i < lanes.count; ++i) {
    int64_t lane_offset = 0;
    if (!loom_low_source_memory_access_exact_i64_at(lanes.lanes, lanes.count, i,
                                                    &lane_offset) ||
        lane_offset != (int64_t)i) {
      return false;
    }
  }
  return true;
}

static loom_low_source_memory_vector_offset_kind_t
loom_low_source_memory_access_vector_offset_kind(
    const loom_value_fact_table_t* fact_table, loom_value_id_t offset_value,
    uint32_t lane_count) {
  if (offset_value == LOOM_VALUE_ID_INVALID) {
    return LOOM_LOW_SOURCE_MEMORY_VECTOR_OFFSET_NONE;
  }
  const loom_value_facts_t facts =
      loom_value_fact_table_lookup(fact_table, offset_value);
  return loom_low_source_memory_access_offset_facts_are_identity_iota(
             &fact_table->context, facts, lane_count)
             ? LOOM_LOW_SOURCE_MEMORY_VECTOR_OFFSET_IDENTITY_IOTA
             : LOOM_LOW_SOURCE_MEMORY_VECTOR_OFFSET_OTHER;
}

static uint32_t loom_low_source_memory_clamp_alignment(uint64_t alignment) {
  if (alignment == 0) {
    return 1;
  }
  // Preserve a power-of-two divisor when narrowing the guarantee. Saturating
  // to UINT32_MAX would introduce odd factors into address-offset GCDs.
  const uint32_t maximum_alignment = UINT32_C(1) << 31;
  return (uint32_t)iree_min(alignment, maximum_alignment);
}

static void loom_low_source_memory_access_finalize(
    loom_low_source_memory_access_plan_t* plan, int64_t view_base_offset,
    uint8_t view_base_term_count) {
  loom_value_fact_uniform_scope_t uniform_scope =
      (loom_value_fact_uniform_scope_t)plan->uniform_scope;
  // Only the low bits constrain power-of-two alignments. Fold all terms into
  // each coordinate's displacement mask while visiting them for uniformity.
  // A view's first-byte guarantee includes its base. A buffer's guarantee
  // applies at byte zero, before the entire displacement.
  const uint32_t static_offset = (uint32_t)plan->static_byte_offset;
  uint32_t dynamic_offsets = 0;
  uint32_t view_offsets = static_offset - (uint32_t)view_base_offset;
  if (plan->materialized_base_region != NULL) {
    dynamic_offsets |= (uint32_t)loom_value_fact_byte_offset_multiple(
        plan->materialized_base_region->base_begin_byte_offset.facts);
  }
  for (uint8_t i = 0; i < plan->dynamic_term_count; ++i) {
    const loom_value_facts_t facts = plan->dynamic_terms[i].byte_facts;
    uniform_scope =
        iree_min(uniform_scope, loom_value_facts_uniform_scope(facts));
    const uint32_t multiple =
        (uint32_t)loom_value_fact_byte_offset_multiple(facts);
    dynamic_offsets |= multiple;
    if (i >= view_base_term_count) {
      view_offsets |= multiple;
    }
  }
  plan->dynamic_displacement_mask = (uint16_t)dynamic_offsets;
  plan->view_displacement_mask = (uint16_t)view_offsets;
  plan->minimum_alignment = (uint32_t)loom_value_fact_projected_alignment(
      plan->root_minimum_alignment, static_offset | dynamic_offsets,
      plan->minimum_alignment, view_offsets);
  if (plan->axis_byte_strides != NULL) {
    for (uint8_t i = 0; i < plan->view_rank; ++i) {
      uniform_scope =
          iree_min(uniform_scope, loom_value_facts_uniform_scope(
                                      plan->axis_byte_strides[i].byte_facts));
    }
  }
  plan->uniform_scope = (uint8_t)uniform_scope;
}

static void loom_low_source_memory_access_dynamic_index_source(
    const loom_value_fact_table_t* fact_table, loom_value_id_t index,
    loom_low_source_memory_dynamic_index_source_t* out_source,
    loom_kernel_dimension_t* out_dimension) {
  static const loom_low_source_memory_dynamic_index_source_t
      kSources[LOOM_VALUE_FACT_TOPOLOGY_VALUE_COUNT_] = {
          [LOOM_VALUE_FACT_TOPOLOGY_VALUE_NONE] =
              LOOM_LOW_SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_VALUE,
          [LOOM_VALUE_FACT_TOPOLOGY_VALUE_WORKITEM_ID] =
              LOOM_LOW_SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_WORKITEM_ID,
          [LOOM_VALUE_FACT_TOPOLOGY_VALUE_WORKGROUP_ID] =
              LOOM_LOW_SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_WORKGROUP_ID,
          [LOOM_VALUE_FACT_TOPOLOGY_VALUE_SUBGROUP_LANE_ID] =
              LOOM_LOW_SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_VALUE,
          [LOOM_VALUE_FACT_TOPOLOGY_VALUE_CLUSTER_ID] =
              LOOM_LOW_SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_VALUE,
          [LOOM_VALUE_FACT_TOPOLOGY_VALUE_CLUSTER_WORKGROUP_ID] =
              LOOM_LOW_SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_VALUE,
      };
  static const loom_kernel_dimension_t
      kDimensions[LOOM_VALUE_FACT_TOPOLOGY_AXIS_COUNT_] = {
          [LOOM_VALUE_FACT_TOPOLOGY_AXIS_X] = LOOM_KERNEL_DIMENSION_X,
          [LOOM_VALUE_FACT_TOPOLOGY_AXIS_Y] = LOOM_KERNEL_DIMENSION_Y,
          [LOOM_VALUE_FACT_TOPOLOGY_AXIS_Z] = LOOM_KERNEL_DIMENSION_Z,
          [LOOM_VALUE_FACT_TOPOLOGY_AXIS_LANE] = LOOM_KERNEL_DIMENSION_COUNT_,
      };
  *out_source = LOOM_LOW_SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_VALUE;
  *out_dimension = LOOM_KERNEL_DIMENSION_COUNT_;
  if (index == LOOM_VALUE_ID_INVALID ||
      !loom_value_fact_table_has_entry(fact_table, index)) {
    return;
  }
  const loom_value_fact_topology_domain_t* domain =
      loom_value_facts_topology_domain(
          loom_value_fact_table_lookup(fact_table, index));
  if (!domain) {
    return;
  }
  *out_source = kSources[domain->value_kind];
  *out_dimension = kDimensions[domain->axis];
  if (*out_dimension == LOOM_KERNEL_DIMENSION_COUNT_) {
    *out_source = LOOM_LOW_SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_VALUE;
  }
}

static bool loom_low_source_memory_access_collect_dynamic_axes(
    loom_attribute_t static_indices, uint8_t* out_dynamic_axes,
    uint8_t* out_dynamic_axis_count) {
  *out_dynamic_axis_count = 0;
  if (static_indices.kind != LOOM_ATTR_I64_ARRAY) {
    return false;
  }
  for (uint16_t i = 0; i < static_indices.count; ++i) {
    if (static_indices.i64_array[i] != INT64_MIN) {
      continue;
    }
    if (*out_dynamic_axis_count >=
            LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_CAPACITY ||
        i > UINT8_MAX) {
      return false;
    }
    out_dynamic_axes[*out_dynamic_axis_count] = (uint8_t)i;
    *out_dynamic_axis_count += 1;
  }
  return true;
}

static bool loom_low_source_memory_access_axis_is_dynamic(
    const uint8_t* dynamic_axes, uint8_t dynamic_axis_count, uint16_t axis) {
  for (uint8_t i = 0; i < dynamic_axis_count; ++i) {
    if (dynamic_axes[i] == axis) {
      return true;
    }
  }
  return false;
}

// Reuse geometry retained for the physical memory consumer. Ordinary accesses
// describe only the axes that contribute to their origin or vector footprint.
static const loom_low_source_memory_axis_byte_stride_t*
loom_low_source_memory_access_axis_stride(
    const loom_value_fact_table_t* fact_table,
    const loom_vector_memory_access_t* vector_access,
    const loom_low_source_memory_axis_byte_stride_t* retained_strides,
    uint8_t axis, loom_low_source_memory_axis_byte_stride_t* scratch) {
  if (retained_strides != NULL) {
    return &retained_strides[axis];
  }
  loom_low_source_memory_query_axis_byte_stride(fact_table, vector_access, axis,
                                                scratch);
  return scratch;
}

static bool loom_low_source_memory_access_static_byte_offset(
    const loom_value_fact_table_t* fact_table,
    const loom_vector_memory_access_t* vector_access,
    const loom_low_source_memory_axis_byte_stride_t* retained_strides,
    loom_attribute_t static_indices, const uint8_t* dynamic_axes,
    uint8_t dynamic_axis_count, uint8_t* out_dynamic_stride_axes,
    uint8_t* out_dynamic_stride_axis_count, int64_t* out_static_byte_offset) {
  *out_static_byte_offset = 0;
  *out_dynamic_stride_axis_count = 0;
  if (static_indices.kind != LOOM_ATTR_I64_ARRAY ||
      static_indices.count != vector_access->view_rank) {
    return false;
  }

  int64_t static_byte_offset = 0;
  for (uint16_t i = 0; i < static_indices.count; ++i) {
    if (loom_low_source_memory_access_axis_is_dynamic(dynamic_axes,
                                                      dynamic_axis_count, i)) {
      if (static_indices.i64_array[i] != INT64_MIN) {
        return false;
      }
      continue;
    }
    if (static_indices.i64_array[i] == INT64_MIN) {
      return false;
    }
    const int64_t coordinate = static_indices.i64_array[i];
    if (coordinate == 0) {
      continue;
    }
    if (coordinate < 0) {
      return false;
    }
    loom_low_source_memory_axis_byte_stride_t scratch;
    const loom_low_source_memory_axis_byte_stride_t* axis_stride =
        loom_low_source_memory_access_axis_stride(
            fact_table, vector_access, retained_strides, (uint8_t)i, &scratch);
    if (axis_stride->kind == LOOM_LOW_SOURCE_MEMORY_AXIS_BYTE_STRIDE_STATIC) {
      if (!iree_checked_mul_add_i64(static_byte_offset, coordinate,
                                    axis_stride->static_byte_coefficient,
                                    &static_byte_offset)) {
        return false;
      }
      continue;
    }
    if (axis_stride->kind != LOOM_LOW_SOURCE_MEMORY_AXIS_BYTE_STRIDE_DYNAMIC ||
        *out_dynamic_stride_axis_count >= vector_access->view_rank) {
      return false;
    }
    out_dynamic_stride_axes[*out_dynamic_stride_axis_count] = (uint8_t)i;
    ++*out_dynamic_stride_axis_count;
  }
  *out_static_byte_offset = static_byte_offset;
  return true;
}

static void loom_low_source_memory_access_fold_exact_dynamic_indices(
    const loom_value_fact_table_t* fact_table,
    loom_value_slice_t dynamic_indices, loom_attribute_t static_indices,
    int64_t* folded_static_indices, uint8_t* dynamic_axes,
    loom_value_id_t* dynamic_index_values, uint8_t* dynamic_axis_count) {
  for (uint16_t i = 0; i < static_indices.count; ++i) {
    folded_static_indices[i] = static_indices.i64_array[i];
  }

  uint8_t folded_dynamic_axis_count = 0;
  const uint8_t original_dynamic_axis_count = *dynamic_axis_count;
  for (uint8_t i = 0; i < original_dynamic_axis_count; ++i) {
    const uint8_t dynamic_axis = dynamic_axes[i];
    const loom_value_id_t dynamic_index = dynamic_indices.values[i];
    int64_t exact_index = 0;
    if (dynamic_axis < static_indices.count &&
        loom_low_source_memory_access_exact_i64(
            loom_value_fact_table_lookup(fact_table, dynamic_index),
            &exact_index) &&
        exact_index != INT64_MIN) {
      folded_static_indices[dynamic_axis] = exact_index;
      continue;
    }
    dynamic_axes[folded_dynamic_axis_count] = dynamic_axis;
    dynamic_index_values[folded_dynamic_axis_count] = dynamic_index;
    ++folded_dynamic_axis_count;
  }
  *dynamic_axis_count = folded_dynamic_axis_count;
}

static bool loom_low_source_memory_access_vector_lane_count(
    loom_type_t vector_type, uint32_t* out_lane_count) {
  *out_lane_count = 0;
  if (!loom_type_is_vector(vector_type) || loom_type_rank(vector_type) != 1 ||
      loom_type_dim_is_dynamic_at(vector_type, 0)) {
    return false;
  }
  const int64_t lane_count = loom_type_dim_static_size_at(vector_type, 0);
  if (lane_count <= 0 || lane_count > UINT32_MAX) {
    return false;
  }
  *out_lane_count = (uint32_t)lane_count;
  return true;
}

static uint8_t loom_low_source_memory_access_axis_from_byte_stride(
    const loom_value_fact_table_t* fact_table,
    const loom_vector_memory_access_t* vector_access, int64_t byte_stride) {
  for (uint8_t axis = 0; axis < vector_access->view_rank; ++axis) {
    loom_low_source_memory_axis_byte_stride_t axis_stride;
    loom_low_source_memory_query_axis_byte_stride(fact_table, vector_access,
                                                  axis, &axis_stride);
    if (axis_stride.kind != LOOM_LOW_SOURCE_MEMORY_AXIS_BYTE_STRIDE_STATIC ||
        axis_stride.static_byte_coefficient != byte_stride) {
      continue;
    }
    return axis;
  }
  return LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_AXIS_NONE;
}

static bool loom_low_source_memory_access_append_dynamic_term(
    loom_low_source_memory_access_plan_t* plan,
    const loom_low_source_memory_dynamic_term_t* term,
    loom_low_source_memory_access_diagnostic_t* diagnostic) {
  if (plan->dynamic_term_count >=
      LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_CAPACITY) {
    diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_DYNAMIC_INDEX_COUNT;
    return false;
  }
  plan->dynamic_terms[plan->dynamic_term_count] = *term;
  ++plan->dynamic_term_count;
  return true;
}

static void loom_low_source_memory_access_append_dynamic_realization(
    loom_low_source_memory_access_plan_t* plan,
    const loom_low_source_memory_dynamic_term_t* term, uint16_t term_mask) {
  IREE_ASSERT_NE(term_mask, 0u);
  IREE_ASSERT_LT(plan->dynamic_realization_count,
                 LOOM_LOW_SOURCE_MEMORY_DYNAMIC_REALIZATION_CAPACITY);
  for (uint8_t i = 0; i < plan->dynamic_realization_count; ++i) {
    IREE_ASSERT_EQ(plan->dynamic_realizations[i].term_mask & term_mask, 0u);
  }
  plan->dynamic_realizations[plan->dynamic_realization_count++] =
      (loom_low_source_memory_dynamic_realization_t){
          .term = *term,
          .term_mask = term_mask,
      };
}

static loom_value_facts_t loom_low_source_memory_access_axis_dimension_facts(
    const loom_value_fact_table_t* fact_table, loom_type_t view_type,
    uint8_t axis) {
  if (!loom_type_dim_is_dynamic_at(view_type, axis)) {
    return loom_value_facts_exact_i64(
        loom_type_dim_static_size_at(view_type, axis));
  }
  const loom_value_id_t dimension_value_id =
      loom_type_dim_value_id_at(view_type, axis);
  return loom_value_facts_non_negative_extent(
      loom_value_fact_table_lookup(fact_table, dimension_value_id));
}

static bool loom_low_source_memory_access_origin_domain_facts(
    const loom_value_fact_table_t* fact_table,
    const loom_vector_memory_access_t* vector_access, uint8_t dynamic_axis,
    loom_value_facts_t* out_facts) {
  *out_facts = loom_value_facts_unknown();

  int64_t extent = 0;
  if (!loom_vector_memory_access_static_axis_extent(vector_access, dynamic_axis,
                                                    &extent) ||
      extent <= 0) {
    return false;
  }

  const loom_value_facts_t dimension_facts =
      loom_low_source_memory_access_axis_dimension_facts(
          fact_table, vector_access->view_type, dynamic_axis);
  if (loom_value_facts_is_float(dimension_facts) ||
      dimension_facts.range_hi == INT64_MAX || dimension_facts.range_hi < 0 ||
      dimension_facts.range_hi < extent) {
    return false;
  }
  *out_facts = loom_value_facts_make(0, dimension_facts.range_hi - extent, 1);
  return true;
}

static loom_value_facts_t loom_low_source_memory_access_intersect_index_facts(
    loom_value_facts_t index_facts, loom_value_facts_t domain_facts) {
  if (loom_value_facts_is_float(index_facts) ||
      loom_value_facts_is_float(domain_facts)) {
    return index_facts;
  }
  const int64_t lower_bound =
      iree_max(index_facts.range_lo, domain_facts.range_lo);
  const int64_t upper_bound =
      iree_min(index_facts.range_hi, domain_facts.range_hi);
  if (lower_bound > upper_bound) {
    return loom_value_facts_unknown();
  }
  return loom_value_facts_clamp_domain(index_facts, domain_facts.range_lo,
                                       domain_facts.range_hi);
}

static int64_t loom_low_source_memory_access_floor_div_i64(int64_t numerator,
                                                           int64_t divisor) {
  IREE_ASSERT_GT(divisor, 0);
  int64_t quotient = numerator / divisor;
  const int64_t remainder = numerator % divisor;
  if (remainder != 0 && numerator < 0) {
    --quotient;
  }
  return quotient;
}

static int64_t loom_low_source_memory_access_ceil_div_i64(int64_t numerator,
                                                          int64_t divisor) {
  IREE_ASSERT_GT(divisor, 0);
  int64_t quotient = numerator / divisor;
  const int64_t remainder = numerator % divisor;
  if (remainder != 0 && numerator > 0) {
    ++quotient;
  }
  return quotient;
}

static bool loom_low_source_memory_access_scale_domain_down(
    int64_t multiplier, int64_t offset,
    loom_value_facts_t* inout_domain_facts) {
  if (multiplier <= 0 || loom_value_facts_is_float(*inout_domain_facts) ||
      inout_domain_facts->range_lo < 0) {
    return false;
  }
  if (multiplier == 1 && offset == 0) {
    return true;
  }
  int64_t scaled_range_lo = 0;
  int64_t scaled_range_hi = 0;
  if (!iree_checked_sub_i64(inout_domain_facts->range_lo, offset,
                            &scaled_range_lo) ||
      !iree_checked_sub_i64(inout_domain_facts->range_hi, offset,
                            &scaled_range_hi)) {
    return false;
  }
  inout_domain_facts->range_lo =
      loom_low_source_memory_access_ceil_div_i64(scaled_range_lo, multiplier);
  inout_domain_facts->range_hi =
      loom_low_source_memory_access_floor_div_i64(scaled_range_hi, multiplier);
  inout_domain_facts->known_divisor = 1;
  return true;
}

static void loom_low_source_memory_dynamic_term_compute_index_byte_facts(
    const loom_value_fact_table_t* fact_table, loom_value_facts_t index_facts,
    int64_t byte_stride, const loom_value_id_t* stride_values,
    uint8_t stride_value_count, loom_value_facts_t* out_facts) {
  const loom_value_facts_t byte_stride_facts =
      loom_value_facts_exact_i64(byte_stride);
  loom_value_facts_muli(&index_facts, &byte_stride_facts, out_facts);
  for (uint8_t i = 0; i < stride_value_count; ++i) {
    loom_value_facts_t stride_facts = loom_value_facts_non_negative_extent(
        loom_value_fact_table_lookup(fact_table, stride_values[i]));
    loom_value_facts_muli(out_facts, &stride_facts, out_facts);
  }
}

static void loom_low_source_memory_dynamic_term_compute_scaled_byte_facts(
    const loom_value_fact_table_t* fact_table, loom_value_id_t index,
    int64_t byte_stride, const loom_value_id_t* stride_values,
    uint8_t stride_value_count, loom_value_facts_t* out_facts) {
  loom_low_source_memory_dynamic_term_compute_index_byte_facts(
      fact_table, loom_value_fact_table_lookup(fact_table, index), byte_stride,
      stride_values, stride_value_count, out_facts);
}

static void loom_low_source_memory_dynamic_term_compute_expression_byte_facts(
    const loom_value_fact_table_t* fact_table,
    const loom_vector_memory_access_t* vector_access,
    loom_value_facts_t expression_facts, uint8_t dynamic_axis,
    int64_t index_offset, int64_t byte_stride,
    const loom_value_id_t* stride_values, uint8_t stride_value_count,
    loom_value_facts_t* out_facts) {
  loom_value_facts_t index_facts = expression_facts;
  loom_value_facts_t domain_facts = loom_value_facts_unknown();
  if (dynamic_axis != LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_AXIS_NONE &&
      loom_low_source_memory_access_origin_domain_facts(
          fact_table, vector_access, dynamic_axis, &domain_facts)) {
    index_facts = loom_low_source_memory_access_intersect_index_facts(
        index_facts, domain_facts);
  }
  if (index_offset != 0) {
    const loom_value_facts_t offset_facts =
        loom_value_facts_exact_i64(index_offset);
    loom_value_facts_subi(&index_facts, &offset_facts, &index_facts);
  }
  loom_low_source_memory_dynamic_term_compute_index_byte_facts(
      fact_table, index_facts, byte_stride, stride_values, stride_value_count,
      out_facts);
}

static void loom_low_source_memory_dynamic_term_compute_byte_facts(
    const loom_value_fact_table_t* fact_table,
    const loom_vector_memory_access_t* vector_access, loom_value_id_t index,
    uint8_t dynamic_axis, int64_t index_multiplier, int64_t index_offset,
    int64_t byte_stride, const loom_value_id_t* stride_values,
    uint8_t stride_value_count, loom_value_facts_t* out_facts) {
  loom_value_facts_t index_facts =
      loom_value_fact_table_lookup(fact_table, index);
  loom_value_facts_t domain_facts = loom_value_facts_unknown();
  if (dynamic_axis != LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_AXIS_NONE &&
      loom_low_source_memory_access_origin_domain_facts(
          fact_table, vector_access, dynamic_axis, &domain_facts)) {
    (void)loom_low_source_memory_access_scale_domain_down(
        index_multiplier, index_offset, &domain_facts);
    index_facts = loom_low_source_memory_access_intersect_index_facts(
        index_facts, domain_facts);
  }
  loom_low_source_memory_dynamic_term_compute_index_byte_facts(
      fact_table, index_facts, byte_stride, stride_values, stride_value_count,
      out_facts);
}

// Appends the dynamic byte contribution of a constant coordinate whose axis
// stride contains runtime factors. Products are commutative, so the first
// runtime factor becomes the term index and the coordinate scales the static
// byte coefficient. This keeps the contribution independently selectable
// without adding a constant-only variant to the dynamic-term representation.
static bool loom_low_source_memory_access_append_dynamic_stride_constant(
    const loom_value_fact_table_t* fact_table, int64_t coordinate,
    int64_t static_byte_coefficient, const loom_value_id_t* stride_values,
    uint8_t stride_value_count, loom_low_source_memory_access_plan_t* plan,
    loom_low_source_memory_access_diagnostic_t* diagnostic) {
  IREE_ASSERT_NE(coordinate, 0);
  IREE_ASSERT_GT(stride_value_count, 0u);

  int64_t byte_stride = 0;
  if (!iree_checked_mul_i64(static_byte_coefficient, coordinate,
                            &byte_stride)) {
    diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_DYNAMIC_STRIDE;
    return false;
  }
  loom_low_source_memory_dynamic_term_t term = {
      .index = stride_values[0],
      .axis = LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_AXIS_NONE,
      .byte_stride = byte_stride,
      .byte_facts = loom_value_facts_unknown(),
      .byte_shift = LOOM_LOW_SOURCE_MEMORY_ACCESS_BYTE_SHIFT_NONE,
      .stride_value_count = (uint8_t)(stride_value_count - 1u),
  };
  loom_low_source_memory_access_dynamic_index_source(
      fact_table, term.index, &term.source, &term.dimension);
  for (uint8_t i = 1; i < stride_value_count; ++i) {
    term.stride_values[i - 1] = stride_values[i];
  }
  (void)loom_low_source_memory_query_byte_shift(term.byte_stride,
                                                &term.byte_shift);
  loom_low_source_memory_dynamic_term_compute_scaled_byte_facts(
      fact_table, term.index, term.byte_stride, term.stride_values,
      term.stride_value_count, &term.byte_facts);
  return loom_low_source_memory_access_append_dynamic_term(plan, &term,
                                                           diagnostic);
}

static bool loom_low_source_memory_access_single_term_dynamic_facts(
    const loom_symbolic_expr_t* expression, loom_value_facts_t* out_facts) {
  *out_facts = loom_value_facts_unknown();
  if (expression->term_count != 1 ||
      loom_value_facts_is_unknown(expression->facts) ||
      loom_value_facts_is_float(expression->facts)) {
    return false;
  }

  loom_value_facts_t byte_facts = expression->facts;
  if (expression->constant != 0) {
    const loom_value_facts_t offset_facts =
        loom_value_facts_exact_i64(expression->constant);
    loom_value_facts_subi(&byte_facts, &offset_facts, &byte_facts);
  }

  *out_facts = byte_facts;
  return true;
}

static void loom_low_source_memory_access_refine_projection_term_byte_facts(
    const loom_value_fact_table_t* fact_table,
    const loom_vector_memory_access_t* vector_access,
    const loom_symbolic_term_t* expression_term, uint8_t dynamic_axis,
    loom_value_facts_t* inout_facts) {
  if (dynamic_axis == LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_AXIS_NONE) {
    return;
  }
  loom_value_facts_t domain_facts = loom_value_facts_unknown();
  if (!loom_low_source_memory_access_origin_domain_facts(
          fact_table, vector_access, dynamic_axis, &domain_facts)) {
    return;
  }
  loom_value_facts_t domain_byte_facts = loom_value_facts_unknown();
  loom_low_source_memory_dynamic_term_compute_index_byte_facts(
      fact_table, domain_facts, expression_term->coefficient,
      /*stride_values=*/NULL, /*stride_value_count=*/0, &domain_byte_facts);
  *inout_facts = loom_low_source_memory_access_intersect_index_facts(
      *inout_facts, domain_byte_facts);
}

loom_value_facts_t loom_low_source_memory_dynamic_offset_facts(
    const loom_low_source_memory_access_plan_t* plan,
    int64_t static_byte_offset) {
  loom_value_facts_t offset_facts =
      loom_value_facts_exact_i64(static_byte_offset);
  uint8_t term_ordinal = 0;
  if (plan->dynamic_view_base_term_count != 0 &&
      !loom_value_facts_is_unknown(plan->dynamic_view_base_byte_facts)) {
    loom_value_facts_addi(&offset_facts, &plan->dynamic_view_base_byte_facts,
                          &offset_facts);
    term_ordinal = plan->dynamic_view_base_term_count;
  }
  const uint16_t prefix_mask =
      term_ordinal == 0 ? 0 : (uint16_t)((1u << term_ordinal) - 1u);
  uint16_t realization_mask = 0;
  for (uint8_t i = 0; i < plan->dynamic_realization_count; ++i) {
    const loom_low_source_memory_dynamic_realization_t* realization =
        &plan->dynamic_realizations[i];
    IREE_ASSERT_EQ(realization->term_mask & prefix_mask, 0u);
    IREE_ASSERT_EQ(realization_mask & realization->term_mask, 0u);
    realization_mask |= realization->term_mask;
    loom_value_facts_addi(&offset_facts, &realization->term.byte_facts,
                          &offset_facts);
  }
  while (term_ordinal < plan->dynamic_term_count) {
    if (!(realization_mask & (1u << term_ordinal))) {
      loom_value_facts_addi(&offset_facts,
                            &plan->dynamic_terms[term_ordinal].byte_facts,
                            &offset_facts);
    }
    ++term_ordinal;
  }
  return offset_facts;
}

bool loom_low_source_memory_dynamic_offset_fits_unsigned_bit_count(
    const loom_low_source_memory_access_plan_t* plan,
    int64_t static_byte_offset, uint8_t bit_count) {
  return loom_value_facts_fit_unsigned_bit_count(
      loom_low_source_memory_dynamic_offset_facts(plan, static_byte_offset),
      bit_count);
}

static uint16_t loom_low_source_memory_expression_component_mask(
    const loom_symbolic_expr_t* expression,
    const loom_symbolic_expr_t* component, uint8_t first_expression_term) {
  if (!loom_symbolic_expr_is_linear(component) || component->constant != 0 ||
      component->term_count == 0 ||
      component->term_count >= expression->term_count) {
    return 0;
  }
  uint16_t mask = 0;
  iree_host_size_t expression_index = 0;
  for (iree_host_size_t component_index = 0;
       component_index < component->term_count; ++component_index) {
    const loom_symbolic_term_t* component_term =
        &component->terms[component_index];
    while (expression_index < expression->term_count &&
           expression->terms[expression_index].value_id <
               component_term->value_id) {
      ++expression_index;
    }
    if (expression_index == expression->term_count ||
        expression->terms[expression_index].value_id !=
            component_term->value_id ||
        expression->terms[expression_index].coefficient !=
            component_term->coefficient) {
      return 0;
    }
    mask |= (uint16_t)(1u << (first_expression_term + expression_index));
    ++expression_index;
  }
  return mask;
}

static void loom_low_source_memory_access_append_expression_realization(
    const loom_value_fact_table_t* fact_table,
    const loom_vector_memory_access_t* vector_access,
    loom_low_source_memory_access_plan_t* plan, loom_value_id_t value_id,
    loom_value_facts_t expression_facts, int64_t expression_constant,
    int64_t expression_byte_stride, uint8_t dynamic_axis,
    const loom_value_id_t* stride_values, uint8_t stride_value_count,
    uint16_t term_mask) {
  uint32_t byte_shift = LOOM_LOW_SOURCE_MEMORY_ACCESS_BYTE_SHIFT_NONE;
  (void)loom_low_source_memory_query_byte_shift(expression_byte_stride,
                                                &byte_shift);
  loom_value_facts_t canonical_byte_facts = loom_value_facts_exact_i64(0);
  for (uint8_t term_ordinal = 0; term_ordinal < plan->dynamic_term_count;
       ++term_ordinal) {
    if (term_mask & (1u << term_ordinal)) {
      loom_value_facts_addi(&canonical_byte_facts,
                            &plan->dynamic_terms[term_ordinal].byte_facts,
                            &canonical_byte_facts);
    }
  }
  loom_value_facts_t expression_byte_facts = loom_value_facts_unknown();
  loom_low_source_memory_dynamic_term_compute_expression_byte_facts(
      fact_table, vector_access, expression_facts, dynamic_axis,
      expression_constant, expression_byte_stride, stride_values,
      stride_value_count, &expression_byte_facts);
  loom_value_facts_t byte_facts =
      loom_low_source_memory_access_intersect_index_facts(
          canonical_byte_facts, expression_byte_facts);
  loom_value_facts_t realization_byte_facts = loom_value_facts_unknown();
  loom_low_source_memory_dynamic_term_compute_scaled_byte_facts(
      fact_table, value_id, expression_byte_stride, stride_values,
      stride_value_count, &realization_byte_facts);
  byte_facts = loom_low_source_memory_access_intersect_index_facts(
      byte_facts, realization_byte_facts);
  loom_low_source_memory_dynamic_term_t term = {
      .index = value_id,
      .axis = dynamic_axis,
      .byte_stride = expression_byte_stride,
      .byte_facts = byte_facts,
      .byte_shift = byte_shift,
      .stride_value_count = stride_value_count,
  };
  loom_low_source_memory_access_dynamic_index_source(
      fact_table, value_id, &term.source, &term.dimension);
  for (uint8_t i = 0; i < stride_value_count; ++i) {
    term.stride_values[i] = stride_values[i];
  }
  loom_low_source_memory_access_append_dynamic_realization(plan, &term,
                                                           term_mask);
}

bool loom_low_source_memory_access_plan_include_root_byte_offset(
    loom_low_source_memory_access_plan_t* plan, uint64_t root_byte_offset) {
  IREE_ASSERT_ARGUMENT(plan);
  if (plan->materialized_base_region != NULL) {
    // The carrier already contains its physical allocation base.
    return true;
  }
  if (root_byte_offset > INT64_MAX) {
    return false;
  }
  int64_t static_byte_offset = 0;
  int64_t physical_root_byte_offset = 0;
  if (!iree_checked_add_i64(plan->static_byte_offset, (int64_t)root_byte_offset,
                            &static_byte_offset) ||
      !iree_checked_add_i64(plan->physical_root_byte_offset,
                            (int64_t)root_byte_offset,
                            &physical_root_byte_offset)) {
    return false;
  }
  plan->static_byte_offset = static_byte_offset;
  plan->physical_root_byte_offset = physical_root_byte_offset;
  return true;
}

static bool loom_low_source_memory_access_exact_positive_i64(
    const loom_value_fact_table_t* fact_table, loom_value_id_t value_id,
    int64_t* out_value) {
  *out_value = 0;
  int64_t value = 0;
  if (!loom_low_source_memory_access_exact_i64(
          loom_value_fact_table_lookup(fact_table, value_id), &value) ||
      value <= 0) {
    return false;
  }
  *out_value = value;
  return true;
}

static bool loom_low_source_memory_access_can_extract_static_index_offset(
    int64_t index_offset) {
  // Static byte offsets are modeled as non-negative target-friendly addends.
  // Keep negative terms in SSA so the derived index carries its range facts.
  return index_offset >= 0;
}

static bool loom_low_source_memory_access_apply_static_index_offset(
    int64_t index_offset, int64_t byte_stride, int64_t static_byte_offset,
    int64_t* out_static_byte_offset) {
  *out_static_byte_offset = static_byte_offset;

  int64_t static_offset_delta = 0;
  int64_t new_static_byte_offset = 0;
  if (!iree_checked_mul_i64(byte_stride, index_offset, &static_offset_delta) ||
      !iree_checked_add_i64(static_byte_offset, static_offset_delta,
                            &new_static_byte_offset)) {
    return false;
  }
  // Leave the original dynamic expression intact if extracting its affine
  // offset would move a non-negative static byte offset outside that domain.
  if (static_byte_offset >= 0 && new_static_byte_offset < 0) {
    return false;
  }
  *out_static_byte_offset = new_static_byte_offset;
  return true;
}

static bool loom_low_source_memory_access_can_expand_index_expression(
    const loom_symbolic_expr_t* expression, bool has_dynamic_stride_constant,
    iree_host_size_t available_term_count) {
  const iree_host_size_t required_term_count =
      expression->term_count + (has_dynamic_stride_constant ? 1u : 0u);
  if (!loom_symbolic_expr_is_linear(expression) ||
      expression->term_count == 0 || required_term_count <= 1 ||
      required_term_count > available_term_count ||
      (!has_dynamic_stride_constant &&
       !loom_low_source_memory_access_can_extract_static_index_offset(
           expression->constant))) {
    return false;
  }
  for (iree_host_size_t i = 0; i < expression->term_count; ++i) {
    if (expression->terms[i].coefficient <= 0) {
      return false;
    }
  }
  return true;
}

static bool loom_low_source_memory_facts_are_stronger(
    loom_value_facts_t candidate, loom_value_facts_t baseline) {
  if (loom_value_facts_is_float(candidate) !=
      loom_value_facts_is_float(baseline)) {
    return false;
  }
  const bool range_no_weaker = candidate.range_lo >= baseline.range_lo &&
                               candidate.range_hi <= baseline.range_hi;
  const bool range_stronger = candidate.range_lo > baseline.range_lo ||
                              candidate.range_hi < baseline.range_hi;
  const bool divisor_no_weaker =
      baseline.known_divisor <= 1 ||
      (candidate.known_divisor >= baseline.known_divisor &&
       (candidate.known_divisor % baseline.known_divisor) == 0);
  const bool divisor_stronger =
      divisor_no_weaker && candidate.known_divisor > baseline.known_divisor;
  return range_no_weaker && divisor_no_weaker &&
         (range_stronger || divisor_stronger);
}

static loom_value_id_t loom_low_source_memory_symbolic_term_materialized_value(
    const loom_value_fact_table_t* fact_table,
    const loom_symbolic_term_t* expression_term) {
  if (expression_term->relation_value_id == LOOM_VALUE_ID_INVALID ||
      expression_term->relation_value_id == expression_term->value_id ||
      !loom_value_fact_table_has_entry(fact_table,
                                       expression_term->relation_value_id) ||
      !loom_value_fact_table_has_entry(fact_table, expression_term->value_id)) {
    return expression_term->value_id;
  }
  return loom_low_source_memory_facts_are_stronger(
             loom_value_fact_table_lookup(fact_table,
                                          expression_term->relation_value_id),
             loom_value_fact_table_lookup(fact_table,
                                          expression_term->value_id))
             ? expression_term->relation_value_id
             : expression_term->value_id;
}

// A bound on an unsigned cast result can prove that the sign bit of its
// input was clear at this access. The proof only runs backwards through a
// cast that retained every input bit. Keep using the result's scoped facts.
static loom_value_id_t loom_low_source_memory_byte_term_index(
    const loom_symbolic_expr_context_t* expression_context,
    loom_value_id_t term_value, loom_value_id_t fact_value) {
  if (term_value == fact_value) {
    return fact_value;
  }
  // Use the immediate input. A composed interpretation may reach past an
  // earlier truncation whose discarded bits are unconstrained.
  const loom_integer_cast_t cast =
      loom_value_fact_table_query_integer_cast(expression_context->fact_table,
                                               term_value)
          .immediate;
  if (cast.kind != LOOM_INTEGER_CAST_UNSIGNED) {
    return fact_value;
  }
  const loom_scalar_type_t source_type = loom_type_element_type(
      loom_module_value_type(expression_context->module, cast.source_value_id));
  if (loom_scalar_type_is_integer(source_type) &&
      loom_scalar_type_bitwidth(source_type) == cast.bit_count &&
      loom_value_facts_unsigned_wrap_is_identity(
          loom_value_fact_table_lookup(expression_context->fact_table,
                                       fact_value),
          cast.bit_count - 1)) {
    return cast.source_value_id;
  }
  return fact_value;
}

// Only terms from a view projection inherit logical axes. Terms in a byte
// position relative to a buffer can have either sign and have no view axis.
static bool loom_low_source_memory_access_add_byte_terms(
    const loom_symbolic_expr_context_t* expression_context,
    const loom_symbolic_expr_t* expression,
    const loom_vector_memory_access_t* projection,
    loom_low_source_memory_access_plan_t* plan,
    loom_low_source_memory_access_diagnostic_t* diagnostic) {
  const loom_value_fact_table_t* fact_table = expression_context->fact_table;
  if (!loom_symbolic_expr_is_linear(expression)) {
    diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VIEW_BASE;
    return false;
  }

  for (iree_host_size_t i = 0; i < expression->term_count; ++i) {
    const loom_symbolic_term_t* expression_term = &expression->terms[i];
    const loom_value_id_t fact_value =
        loom_low_source_memory_symbolic_term_materialized_value(
            fact_table, expression_term);
    loom_low_source_memory_dynamic_term_t term = {
        .index = loom_low_source_memory_byte_term_index(
            expression_context, expression_term->value_id, fact_value),
        .axis = projection
                    ? loom_low_source_memory_access_axis_from_byte_stride(
                          fact_table, projection, expression_term->coefficient)
                    : LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_AXIS_NONE,
        .byte_stride = expression_term->coefficient,
        .byte_shift = LOOM_LOW_SOURCE_MEMORY_ACCESS_BYTE_SHIFT_NONE,
    };
    loom_low_source_memory_access_dynamic_index_source(
        fact_table, fact_value, &term.source, &term.dimension);
    (void)loom_low_source_memory_query_byte_shift(term.byte_stride,
                                                  &term.byte_shift);
    loom_value_facts_t byte_facts = loom_value_facts_unknown();
    if (loom_low_source_memory_access_single_term_dynamic_facts(expression,
                                                                &byte_facts)) {
      if (projection) {
        loom_low_source_memory_access_refine_projection_term_byte_facts(
            fact_table, projection, expression_term, term.axis, &byte_facts);
      }
    } else if (projection) {
      loom_low_source_memory_dynamic_term_compute_byte_facts(
          fact_table, projection, fact_value, term.axis,
          /*index_multiplier=*/1, /*index_offset=*/0, term.byte_stride,
          /*stride_values=*/NULL, /*stride_value_count=*/0, &byte_facts);
    } else {
      loom_low_source_memory_dynamic_term_compute_scaled_byte_facts(
          fact_table, fact_value, term.byte_stride,
          /*stride_values=*/NULL, /*stride_value_count=*/0, &byte_facts);
    }
    term.byte_facts = byte_facts;
    if (!loom_low_source_memory_access_append_dynamic_term(plan, &term,
                                                           diagnostic)) {
      return false;
    }
    if (plan->dynamic_term_count == 1) {
      plan->dynamic_view_base_byte_facts = term.byte_facts;
    } else {
      loom_value_facts_addi(&plan->dynamic_view_base_byte_facts,
                            &term.byte_facts,
                            &plan->dynamic_view_base_byte_facts);
    }
  }
  return true;
}

// The byte position precedes any logical indices. An unexpanded position
// occupies the first address term and is already in its source carrier.
static void loom_low_source_memory_set_byte_position(
    const loom_value_fact_table_t* fact_table, loom_value_id_t value_id,
    loom_value_facts_t facts, loom_low_source_memory_access_plan_t* plan) {
  plan->dynamic_view_base_value_id = value_id;
  plan->dynamic_view_base_numeric_value_id = value_id;
  plan->dynamic_view_base_byte_facts = facts;
  plan->dynamic_view_base_term_count = 1;
  plan->dynamic_term_count = 1;
  loom_low_source_memory_dynamic_term_t* term = &plan->dynamic_terms[0];
  term->index = value_id;
  term->axis = LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_AXIS_NONE;
  term->byte_stride = 1;
  term->byte_shift = 0;
  term->byte_facts = facts;
  loom_low_source_memory_access_dynamic_index_source(
      fact_table, value_id, &term->source, &term->dimension);
}

// A target can use the expanded terms or reuse the materialized position.
static void loom_low_source_memory_retain_byte_position(
    const loom_symbolic_expr_context_t* expression_context,
    const loom_symbolic_expr_t* position, loom_value_id_t position_value_id,
    loom_value_id_t dynamic_value_id,
    loom_low_source_memory_access_plan_t* plan) {
  plan->static_view_base_byte_offset = position->constant;
  plan->dynamic_view_base_term_count = plan->dynamic_term_count;
  if (plan->dynamic_term_count == 0) {
    return;
  }
  // The complete position can carry relational bounds absent from its
  // independent terms. Remove the bias already represented in the plan.
  if (plan->dynamic_term_count >= 2 &&
      !loom_value_facts_is_unknown(position->facts)) {
    loom_value_facts_t dynamic = position->facts;
    const loom_value_facts_t bias =
        loom_value_facts_exact_i64(position->constant);
    loom_value_facts_subi(&dynamic, &bias, &dynamic);
    const loom_value_facts_t refined =
        loom_low_source_memory_access_intersect_index_facts(
            plan->dynamic_view_base_byte_facts, dynamic);
    if (loom_low_source_memory_facts_are_stronger(
            refined, plan->dynamic_view_base_byte_facts)) {
      plan->dynamic_view_base_byte_facts = refined;
    }
  }
  if (position_value_id != LOOM_VALUE_ID_INVALID) {
    // A constant-free prefix in the same coordinate type preserves any
    // conversion required by the target's offset carrier.
    const loom_module_t* module = expression_context->module;
    if (position->constant != 0 && dynamic_value_id != LOOM_VALUE_ID_INVALID &&
        loom_type_equal(loom_module_value_type(module, dynamic_value_id),
                        loom_module_value_type(module, position_value_id))) {
      plan->dynamic_view_base_value_id = dynamic_value_id;
    } else {
      plan->dynamic_view_base_value_id = position_value_id;
      plan->dynamic_view_base_value_static_byte_offset = position->constant;
    }
  } else if (plan->dynamic_term_count == 1 &&
             plan->dynamic_terms[0].byte_stride == 1) {
    plan->dynamic_view_base_value_id = plan->dynamic_terms[0].index;
  }
  const loom_value_id_t prefix = plan->dynamic_view_base_value_id;
  plan->dynamic_view_base_numeric_value_id = prefix;
  if (prefix != LOOM_VALUE_ID_INVALID &&
      loom_type_equal(
          loom_module_value_type(expression_context->module, prefix),
          loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET))) {
    plan->dynamic_view_base_numeric_value_id =
        loom_value_fact_table_query_numeric_identity(
            expression_context->fact_table, prefix);
  }
}

static bool loom_low_source_memory_access_add_view_region_byte_offset(
    const loom_symbolic_expr_context_t* expression_context,
    const loom_vector_memory_access_t* vector_access,
    const loom_view_region_t* view_region,
    loom_low_source_memory_access_plan_t* plan,
    loom_low_source_memory_access_diagnostic_t* diagnostic,
    int64_t* inout_static_byte_offset) {
  const loom_value_fact_table_t* fact_table = expression_context->fact_table;
  const bool materialized_base =
      !loom_symbolic_expr_is_linear(&view_region->begin_byte_offset);
  const loom_symbolic_expr_t* begin = materialized_base
                                          ? &view_region->projection_byte_offset
                                          : &view_region->begin_byte_offset;
  if (!loom_symbolic_expr_is_linear(begin) ||
      (materialized_base &&
       loom_symbolic_expr_is_linear(&view_region->base_begin_byte_offset))) {
    diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VIEW_BASE;
    return false;
  }
  if (view_region->base_view_value_id != LOOM_VALUE_ID_INVALID) {
    plan->base_view_value_id = view_region->base_view_value_id;
  }
  if (materialized_base) {
    // Default regions retain an independently materialized view carrier when
    // its storage-relative origin is known only through facts. A buffer.view
    // instead has an exact SSA byte origin, retained as a linear expression
    // even for nonlinear arithmetic. It must not become its own address base.
    plan->materialized_base_region = view_region;
  }
  // As with logical indices, keep a negative affine constant in the existing
  // SSA origin. Extracting it would violate the nonnegative static-addend
  // contract even when the complete root-relative address is nonnegative.
  if (!materialized_base && begin->constant < 0 &&
      view_region->begin_value_id != LOOM_VALUE_ID_INVALID) {
    loom_low_source_memory_set_byte_position(
        fact_table, view_region->begin_value_id, begin->facts, plan);
    return true;
  }
  int64_t static_byte_offset = 0;
  if (!iree_checked_add_i64(*inout_static_byte_offset, begin->constant,
                            &static_byte_offset)) {
    diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VIEW_BASE_OVERFLOW;
    return false;
  }
  *inout_static_byte_offset = static_byte_offset;

  if ((!materialized_base &&
       !loom_low_source_memory_access_add_byte_terms(
           expression_context, &view_region->base_begin_byte_offset,
           /*projection=*/NULL, plan, diagnostic)) ||
      !loom_low_source_memory_access_add_byte_terms(
          expression_context, &view_region->projection_byte_offset,
          vector_access, plan, diagnostic)) {
    return false;
  }
  const loom_value_id_t position_value_id =
      materialized_base ? LOOM_VALUE_ID_INVALID : view_region->begin_value_id;
  loom_symbolic_expr_summary_t summary;
  loom_value_id_t dynamic_value_id = LOOM_VALUE_ID_INVALID;
  if (position_value_id != LOOM_VALUE_ID_INVALID && begin->constant != 0 &&
      plan->dynamic_term_count != 0 &&
      loom_symbolic_expr_context_try_lookup_summary(
          expression_context, position_value_id, &summary)) {
    dynamic_value_id = summary.materialized_dynamic_value_id;
  }
  loom_low_source_memory_retain_byte_position(
      expression_context, begin, position_value_id, dynamic_value_id, plan);
  return true;
}

static bool loom_low_source_memory_access_add_view_base_byte_offset(
    const loom_view_region_table_t* view_regions,
    const loom_vector_memory_access_t* vector_access,
    loom_value_id_t view_value_id, loom_low_source_memory_access_plan_t* plan,
    loom_low_source_memory_access_diagnostic_t* diagnostic,
    int64_t* inout_static_byte_offset) {
  const loom_module_t* module = view_regions->expression_context->module;
  const loom_value_fact_table_t* fact_table =
      view_regions->expression_context->fact_table;
  const loom_view_region_t* view_region = NULL;
  if (!loom_view_region_table_try_lookup(view_regions, view_value_id,
                                         &view_region)) {
    diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VIEW_SOURCE;
    return false;
  }

  loom_vector_memory_access_t base_vector_access = {0};
  const loom_vector_memory_access_t* view_base_access = vector_access;
  if (view_region->base_view_value_id != LOOM_VALUE_ID_INVALID) {
    const loom_type_t base_view_type =
        loom_module_value_type(module, view_region->base_view_value_id);
    if (!loom_vector_memory_access_describe(
            &fact_table->context, module, base_view_type,
            vector_access->vector_type, &base_vector_access)) {
      diagnostic->rejection_bits |=
          LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VIEW_BASE;
      return false;
    }
    view_base_access = &base_vector_access;
  }
  if (!loom_low_source_memory_access_add_view_region_byte_offset(
          view_regions->expression_context, view_base_access, view_region, plan,
          diagnostic, inout_static_byte_offset)) {
    return false;
  }

  plan->memory_space = view_region->memory_space;
  plan->root_value_id = view_region->root_value_id;
  plan->byte_origin_value_id = view_region->byte_origin_value_id;
  const loom_value_facts_t root_facts = loom_value_fact_table_lookup(
      fact_table, view_region->byte_origin_value_id);
  plan->root_uniform_scope = loom_value_facts_uniform_scope(root_facts);
  loom_value_fact_buffer_reference_t root_reference = {0};
  if (loom_value_facts_query_buffer_reference(&fact_table->context, root_facts,
                                              &root_reference) &&
      root_reference.has_root_symbol) {
    plan->root_symbol = root_reference.root_symbol;
  }
  if (view_region->root_value_id == view_region->byte_origin_value_id &&
      view_region->origin.kind == LOOM_VALUE_FACT_REFERENCE_ORIGIN_ALLOCATION &&
      view_region->memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP) {
    plan->root_uniform_scope = LOOM_VALUE_FACT_UNIFORM_SCOPE_WORKGROUP;
  }
  plan->uniform_scope = (uint8_t)plan->root_uniform_scope;
  if (plan->materialized_base_region != NULL) {
    const loom_value_facts_t base_facts = loom_value_fact_table_lookup(
        fact_table, view_region->base_view_value_id);
    plan->uniform_scope = (uint8_t)iree_min(
        plan->root_uniform_scope, loom_value_facts_uniform_scope(base_facts));
  }
  plan->root_minimum_alignment = loom_low_source_memory_clamp_alignment(
      view_region->root_minimum_alignment);
  plan->minimum_alignment =
      loom_low_source_memory_clamp_alignment(view_region->address_alignment);
  plan->alias_scope_id = view_region->alias_scope_id;
  plan->restrict_access = view_region->restrict_access;
  return true;
}

bool loom_low_source_memory_operation_kind_from_access(
    loom_memory_access_t access,
    loom_low_source_memory_operation_kind_t* out_operation_kind) {
  *out_operation_kind = (loom_low_source_memory_operation_kind_t)
      loom_memory_access_operation_kind(access);
  return *out_operation_kind != LOOM_MEMORY_ACCESS_OPERATION_COUNT_;
}

static loom_type_t loom_low_source_memory_access_payload_vector_type(
    const loom_module_t* module, const loom_op_t* source_op,
    loom_memory_access_t access) {
  const loom_value_id_t value_id = loom_memory_access_value(access);
  if (value_id != LOOM_VALUE_ID_INVALID && value_id < module->values.count) {
    const loom_type_t value_type = loom_module_value_type(module, value_id);
    if (loom_type_is_vector(value_type)) {
      return value_type;
    }
  }
  if (source_op->result_count == 1) {
    const loom_value_id_t result_id = loom_op_const_results(source_op)[0];
    if (result_id < module->values.count) {
      const loom_type_t result_type = loom_module_value_type(module, result_id);
      if (loom_type_is_vector(result_type)) {
        return result_type;
      }
    }
  }
  return loom_type_none();
}

static bool loom_low_source_memory_access_plan_from_components(
    const loom_view_region_table_t* view_regions,
    loom_low_source_memory_operation_kind_t operation_kind,
    loom_value_id_t view_value_id, loom_value_slice_t dynamic_indices,
    loom_attribute_t static_indices, loom_type_t view_type,
    loom_type_t vector_type, const loom_op_t* fragment_op, bool whole_view,
    loom_vector_memory_cache_policy_t cache_policy,
    loom_low_source_memory_axis_byte_stride_t* axis_byte_strides,
    loom_low_source_memory_access_plan_t* out_plan,
    loom_low_source_memory_access_diagnostic_t* out_diagnostic) {
  out_plan->operation_kind = operation_kind;
  out_plan->view_value_id = view_value_id;
  out_plan->base_view_value_id = view_value_id;
  out_plan->root_value_id = LOOM_VALUE_ID_INVALID;
  out_plan->byte_origin_value_id = LOOM_VALUE_ID_INVALID;
  out_plan->root_symbol = loom_symbol_ref_null();
  out_plan->root_minimum_alignment = 1;
  out_plan->alias_scope_id = LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE;
  out_plan->restrict_access = (loom_value_fact_restrict_access_t){0};
  out_plan->dynamic_view_base_value_id = LOOM_VALUE_ID_INVALID;
  out_plan->dynamic_view_base_numeric_value_id = LOOM_VALUE_ID_INVALID;
  out_plan->dynamic_view_base_byte_facts = loom_value_facts_unknown();
  out_plan->minimum_alignment = 1;
  out_plan->cache_policy = cache_policy;
  const loom_module_t* module = view_regions->expression_context->module;
  const loom_value_fact_table_t* fact_table =
      view_regions->expression_context->fact_table;

  loom_vector_memory_access_t vector_access;
  if (!loom_vector_memory_access_describe(&fact_table->context, module,
                                          view_type, vector_type,
                                          &vector_access)) {
    out_diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_DESCRIBE_FAILED;
    return false;
  }
  switch (vector_access.layout_kind) {
    case LOOM_VECTOR_MEMORY_LAYOUT_DENSE:
    case LOOM_VECTOR_MEMORY_LAYOUT_STRIDED:
      break;
    case LOOM_VECTOR_MEMORY_LAYOUT_UNKNOWN:
      out_diagnostic->rejection_bits |=
          LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_LAYOUT;
      return false;
  }
  out_plan->view_rank = vector_access.view_rank;
  out_plan->axis_byte_strides = axis_byte_strides;
  if (axis_byte_strides != NULL) {
    for (uint8_t axis = 0; axis < vector_access.view_rank; ++axis) {
      loom_low_source_memory_query_axis_byte_stride(
          fact_table, &vector_access, axis, &axis_byte_strides[axis]);
    }
  }
  out_plan->address_layout =
      fragment_op
          ? loom_low_source_memory_classify_fragment_layout(
                fact_table, fragment_op, &vector_access, axis_byte_strides)
          : loom_low_source_memory_classify_address_layout(&vector_access);
  if (operation_kind == LOOM_LOW_SOURCE_MEMORY_OPERATION_VIEW_CARRIER) {
    // A view carrier represents its byte-addressed origin, independently of
    // the semantic element type. Canonical byte geometry keeps target rows
    // shared across element widths and permits sub-byte views whose origin is
    // still an exact byte address.
    out_plan->element_byte_count = 1;
  } else {
    if (vector_access.static_element_byte_count <= 0 ||
        vector_access.static_element_byte_count > UINT32_MAX) {
      out_diagnostic->rejection_bits |=
          LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_ELEMENT_WIDTH;
      return false;
    }
    out_plan->element_byte_count =
        (uint32_t)vector_access.static_element_byte_count;
  }
  if (vector_access.vector_rank > 1) {
    out_diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VECTOR_RANK;
    return false;
  }
  if (vector_access.vector_rank == 0) {
    out_plan->vector_lane_count = 1;
  } else if (!loom_low_source_memory_access_vector_lane_count(
                 vector_type, &out_plan->vector_lane_count)) {
    out_diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VECTOR_LANE_COUNT;
    return false;
  }

  if (whole_view) {
    // Flattening a whole view must preserve every axis, not only the final
    // axis used by an indexed vector access.
    if (out_plan->address_layout !=
        LOOM_LOW_SOURCE_MEMORY_ADDRESS_LAYOUT_COMPACT_ROW_MAJOR) {
      out_diagnostic->rejection_bits |=
          LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_LAYOUT;
      return false;
    }
    out_plan->vector_lane_byte_stride = out_plan->element_byte_count;
  } else if (out_plan->vector_lane_count == 1) {
    // A single element is contiguous regardless of the view's axis stride.
    // Its coordinates still use that stride when constructing the address.
    out_plan->vector_lane_byte_stride = out_plan->element_byte_count;
  } else {
    loom_low_source_memory_axis_byte_stride_t scratch;
    const loom_low_source_memory_axis_byte_stride_t* vector_axis_stride =
        loom_low_source_memory_access_axis_stride(
            fact_table, &vector_access, axis_byte_strides,
            vector_access.first_vector_axis, &scratch);
    if (vector_axis_stride->kind ==
        LOOM_LOW_SOURCE_MEMORY_AXIS_BYTE_STRIDE_STATIC) {
      out_plan->vector_lane_byte_stride =
          vector_axis_stride->static_byte_coefficient;
    } else {
      out_diagnostic->rejection_bits |=
          LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VECTOR_AXIS_STRIDE;
      return false;
    }
  }

  uint8_t dynamic_axes[LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_CAPACITY] = {0};
  uint8_t dynamic_axis_count = 0;
  if (!loom_low_source_memory_access_collect_dynamic_axes(
          static_indices, dynamic_axes, &dynamic_axis_count) ||
      dynamic_axis_count != dynamic_indices.count) {
    out_diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_DYNAMIC_INDEX_COUNT;
    return false;
  }
  int64_t folded_static_indices[LOOM_ENCODING_ADDRESS_LAYOUT_MAX_RANK] = {0};
  loom_value_id_t
      dynamic_index_values[LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_CAPACITY] = {0};
  loom_low_source_memory_access_fold_exact_dynamic_indices(
      fact_table, dynamic_indices, static_indices, folded_static_indices,
      dynamic_axes, dynamic_index_values, &dynamic_axis_count);
  static_indices =
      loom_attr_i64_array(folded_static_indices, static_indices.count);

  uint8_t dynamic_stride_axes[LOOM_ENCODING_ADDRESS_LAYOUT_MAX_RANK] = {0};
  uint8_t dynamic_stride_axis_count = 0;
  int64_t static_byte_offset = 0;
  if (!loom_low_source_memory_access_static_byte_offset(
          fact_table, &vector_access, axis_byte_strides, static_indices,
          dynamic_axes, dynamic_axis_count, dynamic_stride_axes,
          &dynamic_stride_axis_count, &static_byte_offset)) {
    out_diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_STATIC_OFFSET;
    return false;
  }
  if (!loom_low_source_memory_access_add_view_base_byte_offset(
          view_regions, &vector_access, view_value_id, out_plan, out_diagnostic,
          &static_byte_offset)) {
    return false;
  }

  // A nonzero static coordinate crossing a runtime physical stride is still a
  // dynamic byte-address term.
  for (uint8_t i = 0; i < dynamic_stride_axis_count; ++i) {
    const uint8_t axis = dynamic_stride_axes[i];
    const int64_t coordinate = static_indices.i64_array[axis];
    loom_low_source_memory_axis_byte_stride_t scratch;
    const loom_low_source_memory_axis_byte_stride_t* axis_stride =
        loom_low_source_memory_access_axis_stride(
            fact_table, &vector_access, axis_byte_strides, axis, &scratch);
    IREE_ASSERT_GT(axis_stride->dynamic_factor_count, 0u);
    if (!loom_low_source_memory_access_append_dynamic_stride_constant(
            fact_table, coordinate, axis_stride->static_byte_coefficient,
            axis_stride->dynamic_factors, axis_stride->dynamic_factor_count,
            out_plan, out_diagnostic)) {
      return false;
    }
  }

  for (uint8_t i = 0; i < dynamic_axis_count; ++i) {
    const uint8_t dynamic_axis = dynamic_axes[i];
    if (dynamic_axis >= vector_access.view_rank) {
      out_diagnostic->rejection_bits |=
          LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_DYNAMIC_AXIS;
      return false;
    }

    loom_low_source_memory_axis_byte_stride_t scratch;
    const loom_low_source_memory_axis_byte_stride_t* axis_stride =
        loom_low_source_memory_access_axis_stride(fact_table, &vector_access,
                                                  axis_byte_strides,
                                                  dynamic_axis, &scratch);
    if (axis_stride->kind != LOOM_LOW_SOURCE_MEMORY_AXIS_BYTE_STRIDE_STATIC &&
        axis_stride->kind != LOOM_LOW_SOURCE_MEMORY_AXIS_BYTE_STRIDE_DYNAMIC) {
      out_diagnostic->rejection_bits |=
          LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_DYNAMIC_STRIDE;
      return false;
    }
    int64_t byte_stride = axis_stride->static_byte_coefficient;
    loom_value_id_t
        stride_values[LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_CAPACITY] = {0};
    const uint8_t stride_value_count = axis_stride->dynamic_factor_count;
    for (uint8_t stride_ordinal = 0; stride_ordinal < stride_value_count;
         ++stride_ordinal) {
      stride_values[stride_ordinal] =
          axis_stride->dynamic_factors[stride_ordinal];
    }

    const loom_value_id_t source_index = dynamic_index_values[i];
    loom_symbolic_term_t source_term = {
        .coefficient = 1,
        .value_id = source_index,
        .relation_value_id = source_index,
    };
    loom_symbolic_expr_summary_t index_summary = {
        .expression =
            {
                .constant = 0,
                .terms = &source_term,
                .term_count = 1,
                .facts = loom_value_fact_table_lookup(fact_table, source_index),
                .flags = LOOM_SYMBOLIC_EXPR_FLAG_LINEAR,
            },
        .materialized_dynamic_value_id = source_index,
    };
    loom_symbolic_expr_summary_t analyzed_summary = {0};
    if (loom_symbolic_expr_context_try_lookup_summary(
            view_regions->expression_context, source_index,
            &analyzed_summary)) {
      // Incoming coordinates are already materialized at the block boundary.
      // Keep that value instead of reconstructing its expression across the
      // CFG edge. Proof consumers still have the complete canonical summary.
      if (loom_value_is_block_arg(loom_module_value(module, source_index))) {
        index_summary.expression.facts = analyzed_summary.expression.facts;
      } else {
        index_summary = analyzed_summary;
      }
    }

    const loom_symbolic_expr_t* index_expression = &index_summary.expression;
    loom_value_id_t dynamic_index = source_index;
    int64_t dynamic_index_multiplier = 1;
    int64_t dynamic_index_offset = 0;
    const int64_t expression_byte_stride = byte_stride;
    if (dynamic_axis_count == 1 && stride_value_count == 0) {
      out_plan->source_index_byte_stride = expression_byte_stride;
    }
    loom_value_facts_t expression_facts = index_expression->facts;

    // A coordinate suffix can become a static byte offset only when its
    // complete axis stride is static. Canonical expansion below retains a
    // suffix crossing runtime extents as an independent dynamic-stride term.
    const int64_t unscaled_static_byte_offset = static_byte_offset;
    if (loom_symbolic_expr_is_linear(index_expression) &&
        index_expression->term_count == 1 &&
        index_expression->terms[0].coefficient > 0 &&
        (index_expression->constant != 0 ||
         index_expression->terms[0].coefficient != 1) &&
        loom_low_source_memory_access_can_extract_static_index_offset(
            index_expression->constant) &&
        (index_expression->constant == 0 || stride_value_count == 0)) {
      int64_t scaled_byte_stride = 0;
      int64_t scaled_static_byte_offset = static_byte_offset;
      if (iree_checked_mul_i64(byte_stride,
                               index_expression->terms[0].coefficient,
                               &scaled_byte_stride) &&
          loom_low_source_memory_access_apply_static_index_offset(
              index_expression->constant, byte_stride, static_byte_offset,
              &scaled_static_byte_offset)) {
        dynamic_index = loom_low_source_memory_symbolic_term_materialized_value(
            fact_table, &index_expression->terms[0]);
        dynamic_index_multiplier = index_expression->terms[0].coefficient;
        dynamic_index_offset = index_expression->constant;
        expression_facts = index_expression->facts;
        byte_stride = scaled_byte_stride;
        static_byte_offset = scaled_static_byte_offset;
      }
      if (static_byte_offset != unscaled_static_byte_offset) {
        out_plan->source_index_static_offset_extracted = true;
      }
    }

    const iree_host_size_t available_term_count =
        LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_CAPACITY -
        out_plan->dynamic_term_count;
    const bool has_dynamic_stride_constant =
        index_expression->constant != 0 && stride_value_count != 0;
    bool expression_expanded =
        loom_low_source_memory_access_can_expand_index_expression(
            index_expression, has_dynamic_stride_constant,
            available_term_count);
    int64_t expanded_static_byte_offset = unscaled_static_byte_offset;
    if (expression_expanded && !has_dynamic_stride_constant) {
      if (!loom_low_source_memory_access_apply_static_index_offset(
              index_expression->constant, expression_byte_stride,
              unscaled_static_byte_offset, &expanded_static_byte_offset)) {
        expression_expanded = false;
      }
    }
    if (expression_expanded) {
      const uint8_t first_expression_term = out_plan->dynamic_term_count;
      if (expanded_static_byte_offset != unscaled_static_byte_offset) {
        out_plan->source_index_static_offset_extracted = true;
      }
      static_byte_offset = expanded_static_byte_offset;
      for (iree_host_size_t term_ordinal = 0;
           term_ordinal < index_expression->term_count; ++term_ordinal) {
        const loom_symbolic_term_t* expression_term =
            &index_expression->terms[term_ordinal];
        const loom_value_id_t materialized_value =
            loom_low_source_memory_symbolic_term_materialized_value(
                fact_table, expression_term);
        int64_t term_byte_stride = 0;
        if (!iree_checked_mul_i64(expression_byte_stride,
                                  expression_term->coefficient,
                                  &term_byte_stride)) {
          out_diagnostic->rejection_bits |=
              LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_DYNAMIC_STRIDE;
          return false;
        }
        uint32_t byte_shift = LOOM_LOW_SOURCE_MEMORY_ACCESS_BYTE_SHIFT_NONE;
        (void)loom_low_source_memory_query_byte_shift(term_byte_stride,
                                                      &byte_shift);
        loom_value_facts_t byte_facts = loom_value_facts_unknown();
        loom_low_source_memory_dynamic_term_compute_scaled_byte_facts(
            fact_table, materialized_value, term_byte_stride, stride_values,
            stride_value_count, &byte_facts);
        loom_low_source_memory_dynamic_term_t term = {
            .index = materialized_value,
            .axis = LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_AXIS_NONE,
            .byte_stride = term_byte_stride,
            .byte_facts = byte_facts,
            .byte_shift = byte_shift,
            .stride_value_count = stride_value_count,
        };
        loom_low_source_memory_access_dynamic_index_source(
            fact_table, materialized_value, &term.source, &term.dimension);
        for (uint8_t stride_ordinal = 0; stride_ordinal < stride_value_count;
             ++stride_ordinal) {
          term.stride_values[stride_ordinal] = stride_values[stride_ordinal];
        }
        if (!loom_low_source_memory_access_append_dynamic_term(
                out_plan, &term, out_diagnostic)) {
          return false;
        }
      }
      // Preserve the largest reusable spelling of the nonconstant expression.
      // An expression already consumed more than once is the best realization.
      // When it is private to this access, prefer the shared strict component
      // retained by symbolic analysis so sibling accesses can reuse it with
      // their distinct canonical suffixes.
      loom_symbolic_expr_summary_t component_summary = {0};
      uint16_t component_mask = 0;
      if (index_summary.materialized_component_value_id !=
              LOOM_VALUE_ID_INVALID &&
          loom_symbolic_expr_context_try_lookup_summary(
              view_regions->expression_context,
              index_summary.materialized_component_value_id,
              &component_summary)) {
        component_mask = loom_low_source_memory_expression_component_mask(
            index_expression, &component_summary.expression,
            first_expression_term);
      }
      const bool complete_expression_is_reused =
          index_summary.materialized_dynamic_value_id !=
              LOOM_VALUE_ID_INVALID &&
          loom_module_value(module, index_summary.materialized_dynamic_value_id)
                  ->use_count > 1;
      if (component_mask != 0 && !complete_expression_is_reused) {
        loom_low_source_memory_access_append_expression_realization(
            fact_table, &vector_access, out_plan,
            index_summary.materialized_component_value_id,
            component_summary.expression.facts,
            component_summary.expression.constant, expression_byte_stride,
            LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_AXIS_NONE, stride_values,
            stride_value_count, component_mask);
      } else if (index_expression->term_count > 1 &&
                 index_summary.materialized_dynamic_value_id !=
                     LOOM_VALUE_ID_INVALID) {
        const uint8_t expression_term_count =
            (uint8_t)(out_plan->dynamic_term_count - first_expression_term);
        const uint16_t expression_term_mask =
            (uint16_t)(((1u << expression_term_count) - 1u)
                       << first_expression_term);
        loom_low_source_memory_access_append_expression_realization(
            fact_table, &vector_access, out_plan,
            index_summary.materialized_dynamic_value_id,
            index_expression->facts, index_expression->constant,
            expression_byte_stride, dynamic_axis, stride_values,
            stride_value_count, expression_term_mask);
      }
      // The retained materialized value excludes expression.constant. Append
      // its dynamic-stride contribution after forming realization masks so no
      // realization claims to replace the suffix.
      if (has_dynamic_stride_constant &&
          !loom_low_source_memory_access_append_dynamic_stride_constant(
              fact_table, index_expression->constant, expression_byte_stride,
              stride_values, stride_value_count, out_plan, out_diagnostic)) {
        return false;
      }
      continue;
    }

    // Keep the exact source coordinate in the access plan when a dynamic index
    // is a simple affine expression of another value. Targets then see the
    // combined byte stride/static offset and do not need to materialize the
    // intermediate index.
    uint32_t byte_shift = LOOM_LOW_SOURCE_MEMORY_ACCESS_BYTE_SHIFT_NONE;
    (void)loom_low_source_memory_query_byte_shift(byte_stride, &byte_shift);
    loom_value_facts_t base_byte_facts = loom_value_facts_unknown();
    loom_low_source_memory_dynamic_term_compute_byte_facts(
        fact_table, &vector_access, dynamic_index, dynamic_axis,
        dynamic_index_multiplier, dynamic_index_offset, byte_stride,
        stride_values, stride_value_count, &base_byte_facts);
    loom_value_facts_t expression_byte_facts = loom_value_facts_unknown();
    loom_low_source_memory_dynamic_term_compute_expression_byte_facts(
        fact_table, &vector_access, expression_facts, dynamic_axis,
        dynamic_index_offset, expression_byte_stride, stride_values,
        stride_value_count, &expression_byte_facts);
    loom_value_facts_t byte_facts =
        loom_low_source_memory_access_intersect_index_facts(
            base_byte_facts, expression_byte_facts);
    loom_low_source_memory_dynamic_term_t term = {
        .index = dynamic_index,
        .axis = dynamic_axis,
        .byte_stride = byte_stride,
        .byte_facts = byte_facts,
        .byte_shift = byte_shift,
        .stride_value_count = stride_value_count,
    };
    loom_low_source_memory_access_dynamic_index_source(
        fact_table, dynamic_index, &term.source, &term.dimension);
    for (uint8_t stride_ordinal = 0; stride_ordinal < stride_value_count;
         ++stride_ordinal) {
      term.stride_values[stride_ordinal] = stride_values[stride_ordinal];
    }
    if (!loom_low_source_memory_access_append_dynamic_term(out_plan, &term,
                                                           out_diagnostic)) {
      return false;
    }
  }
  out_plan->static_byte_offset = static_byte_offset;
  loom_low_source_memory_access_finalize(
      out_plan, out_plan->static_view_base_byte_offset,
      out_plan->dynamic_view_base_term_count);
  if (operation_kind != LOOM_LOW_SOURCE_MEMORY_OPERATION_VIEW_CARRIER &&
      operation_kind != LOOM_LOW_SOURCE_MEMORY_OPERATION_PREFETCH) {
    // An executed typed access requires its declared element alignment. This
    // does not strengthen root or view-origin facts. Carriers, prefetch hints,
    // and inactive masked lanes have no semantic storage access.
    out_plan->minimum_alignment = iree_max(out_plan->minimum_alignment,
                                           loom_type_view_alignment(view_type));
  }
  return true;
}

static bool loom_low_source_memory_access_plan_build_byte_offset_impl(
    const loom_view_region_table_t* view_regions,
    loom_low_source_memory_operation_kind_t operation_kind,
    loom_value_id_t memory_value_id, loom_value_id_t byte_offset_value_id,
    loom_vector_memory_cache_policy_t cache_policy,
    loom_low_source_memory_access_plan_t* out_plan,
    loom_low_source_memory_access_diagnostic_t* out_diagnostic) {
  const loom_module_t* module = view_regions->expression_context->module;
  const loom_value_fact_table_t* fact_table =
      view_regions->expression_context->fact_table;
  if (memory_value_id >= module->values.count ||
      byte_offset_value_id >= module->values.count) {
    out_diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VIEW_SOURCE;
    return false;
  }

  loom_value_fact_buffer_reference_t reference = {0};
  if (!loom_value_facts_query_buffer_reference(
          &fact_table->context,
          loom_value_fact_table_lookup(fact_table, memory_value_id),
          &reference)) {
    out_diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VIEW_SOURCE;
    return false;
  }

  *out_plan = (loom_low_source_memory_access_plan_t){
      .operation_kind = operation_kind,
      .view_value_id = memory_value_id,
      .base_view_value_id = memory_value_id,
      .memory_space = reference.memory_space,
      .address_layout = LOOM_LOW_SOURCE_MEMORY_ADDRESS_LAYOUT_COMPACT_ROW_MAJOR,
      .root_value_id = loom_value_fact_buffer_reference_resolve_root_value(
          reference, memory_value_id),
      .byte_origin_value_id = loom_value_fact_reference_resolve(
          reference.byte_origin_value_id, memory_value_id),
      .root_symbol = reference.has_root_symbol ? reference.root_symbol
                                               : loom_symbol_ref_null(),
      .root_minimum_alignment =
          loom_low_source_memory_clamp_alignment(reference.minimum_alignment),
      .alias_scope_id = reference.alias_scope_id,
      .restrict_access = reference.restrict_access,
      .element_byte_count = 1,
      .vector_lane_count = 1,
      .vector_lane_byte_stride = 1,
      .vector_offset_kind = LOOM_LOW_SOURCE_MEMORY_VECTOR_OFFSET_NONE,
      .dynamic_view_base_value_id = LOOM_VALUE_ID_INVALID,
      .dynamic_view_base_numeric_value_id = LOOM_VALUE_ID_INVALID,
      .dynamic_view_base_byte_facts = loom_value_facts_unknown(),
      .minimum_alignment = 1,
      .cache_policy = cache_policy,
  };

  out_plan->root_uniform_scope = loom_value_facts_uniform_scope(
      loom_value_fact_table_lookup(fact_table, out_plan->byte_origin_value_id));
  out_plan->uniform_scope = (uint8_t)out_plan->root_uniform_scope;
  const loom_value_facts_t byte_offset_facts =
      loom_value_fact_table_lookup(fact_table, byte_offset_value_id);
  int64_t static_byte_offset = 0;
  loom_symbolic_expr_summary_t summary;
  if (loom_value_facts_as_exact_i64(byte_offset_facts, &static_byte_offset) &&
      loom_low_source_memory_access_can_extract_static_index_offset(
          static_byte_offset)) {
    out_plan->static_byte_offset = static_byte_offset;
    out_plan->static_view_base_byte_offset = static_byte_offset;
  } else if (!loom_value_is_block_arg(
                 loom_module_value(module, byte_offset_value_id)) &&
             loom_symbolic_expr_context_try_lookup_summary(
                 view_regions->expression_context, byte_offset_value_id,
                 &summary) &&
             loom_symbolic_expr_is_linear(&summary.expression) &&
             loom_low_source_memory_access_can_extract_static_index_offset(
                 summary.expression.constant) &&
             summary.expression.term_count <=
                 LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_CAPACITY) {
    out_plan->static_byte_offset = summary.expression.constant;
    if (!loom_low_source_memory_access_add_byte_terms(
            view_regions->expression_context, &summary.expression,
            /*projection=*/NULL, out_plan, out_diagnostic)) {
      return false;
    }
    loom_low_source_memory_retain_byte_position(
        view_regions->expression_context, &summary.expression,
        byte_offset_value_id, summary.materialized_dynamic_value_id, out_plan);
  } else {
    // Incoming block arguments already have a carrier. Keep the complete
    // position here too when its terms or bias cannot fit the address plan.
    loom_low_source_memory_set_byte_position(fact_table, byte_offset_value_id,
                                             byte_offset_facts, out_plan);
  }
  loom_low_source_memory_access_finalize(out_plan, /*view_base_offset=*/0,
                                         /*view_base_term_count=*/0);
  return true;
}

static void loom_low_source_memory_access_refine_root_bounds(
    const loom_value_fact_table_t* fact_table,
    loom_low_source_memory_access_plan_t* plan) {
  if (plan->materialized_base_region ||
      plan->dynamic_view_base_term_count == 0 ||
      plan->dynamic_view_base_term_count != plan->dynamic_term_count) {
    return;
  }
  // The promise bounds the complete access relative to its allocation start.
  // Sharing an allocation with another handle does not equate their addresses.
  loom_value_fact_buffer_reference_t buffer;
  if (plan->root_value_id != plan->byte_origin_value_id ||
      !loom_value_facts_query_buffer_reference(
          &fact_table->context,
          loom_value_fact_table_lookup(fact_table, plan->byte_origin_value_id),
          &buffer)) {
    return;
  }
  // Different callers may supply different sizes. Every defined access lies
  // below their common upper bound. An unknown extent supplies no bound.
  const loom_value_facts_t extent = buffer.maximum_byte_extent;
  int64_t lower_bound = 0;
  int64_t upper_bound = 0;
  if (extent.range_hi > 0 &&
      (extent.range_hi < INT64_MAX || loom_value_facts_is_exact(extent)) &&
      iree_checked_sub_i64(0, plan->static_byte_offset, &lower_bound) &&
      iree_checked_sub_i64(extent.range_hi - 1, plan->static_byte_offset,
                           &upper_bound)) {
    plan->dynamic_view_base_byte_facts =
        loom_low_source_memory_access_intersect_index_facts(
            plan->dynamic_view_base_byte_facts,
            loom_value_facts_make(lower_bound, upper_bound, 1));
  }
}

static void loom_low_source_memory_access_retain_semantics(
    const loom_view_region_table_t* view_regions, loom_memory_access_t access,
    loom_low_source_memory_access_plan_t* plan) {
  const loom_memory_access_flags_t source_access_flags =
      loom_memory_access_flags(access);
  plan->alias_type = loom_memory_access_alias_type(
      view_regions->expression_context->module, access);
  plan->access_flags =
      source_access_flags & ~(LOOM_MEMORY_ACCESS_FLAG_ROOT_IN_BOUNDS |
                              LOOM_MEMORY_ACCESS_FLAG_TYPE_DISJOINT);
  if (iree_any_bit_set(source_access_flags,
                       LOOM_MEMORY_ACCESS_FLAG_ROOT_IN_BOUNDS)) {
    loom_low_source_memory_access_refine_root_bounds(
        view_regions->expression_context->fact_table, plan);
  }
  plan->reads_entry_contents =
      loom_view_region_table_reads_entry_contents(view_regions, access.op);
  const loom_memory_access_operation_kind_t operation_kind =
      (loom_memory_access_operation_kind_t)plan->operation_kind;
  if (!loom_memory_access_operation_kind_is_atomic(operation_kind)) {
    return;
  }
  const bool is_cmpxchg =
      operation_kind == LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_CMPXCHG;
  plan->atomic.ordering = loom_attr_as_enum(
      is_cmpxchg ? loom_memory_access_atomic_success_ordering(access)
                 : loom_memory_access_atomic_ordering(access));
  plan->atomic.failure_ordering =
      is_cmpxchg ? loom_attr_as_enum(
                       loom_memory_access_atomic_failure_ordering(access))
                 : plan->atomic.ordering;
  plan->atomic.scope =
      loom_attr_as_enum(loom_memory_access_atomic_scope(access));
}

bool loom_low_source_memory_access_plan_build(
    const loom_view_region_table_t* view_regions, const loom_op_t* source_op,
    loom_low_source_memory_axis_byte_stride_t* axis_byte_strides,
    loom_low_source_memory_access_plan_t* out_plan,
    loom_low_source_memory_access_diagnostic_t* out_diagnostic) {
  *out_plan = (loom_low_source_memory_access_plan_t){0};
  *out_diagnostic = (loom_low_source_memory_access_diagnostic_t){0};
  const loom_module_t* module = view_regions->expression_context->module;
  const loom_value_fact_table_t* fact_table =
      view_regions->expression_context->fact_table;

  loom_memory_access_t access = loom_memory_access_cast(module, source_op);
  if (!loom_memory_access_isa(access)) {
    loom_value_id_t carrier_view_value_id = LOOM_VALUE_ID_INVALID;
    if (loom_buffer_view_isa(source_op)) {
      carrier_view_value_id = loom_buffer_view_result(source_op);
    } else if (loom_view_subview_isa(source_op)) {
      carrier_view_value_id = loom_view_subview_result(source_op);
    }
    if (carrier_view_value_id != LOOM_VALUE_ID_INVALID) {
      return loom_low_source_memory_access_plan_build_view_origin(
          view_regions, carrier_view_value_id, out_plan, out_diagnostic);
    }
    out_diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_UNSUPPORTED_OP;
    return false;
  }

  loom_low_source_memory_operation_kind_t operation_kind =
      LOOM_LOW_SOURCE_MEMORY_OPERATION_LOAD;
  if (!loom_low_source_memory_operation_kind_from_access(access,
                                                         &operation_kind)) {
    out_diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_UNSUPPORTED_OP;
    return false;
  }
  const loom_value_id_t view_value_id = loom_memory_access_view(access);
  if (view_value_id >= module->values.count) {
    out_diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VIEW_SOURCE;
    return false;
  }

  loom_vector_memory_cache_policy_t cache_policy = {0};
  if (!loom_vector_memory_cache_policy_from_op(module, source_op,
                                               &cache_policy)) {
    out_diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_CACHE_POLICY;
    return false;
  }

  const loom_value_id_t byte_offset_value_id =
      loom_memory_access_byte_offset(access);
  if (byte_offset_value_id != LOOM_VALUE_ID_INVALID) {
    const bool built =
        loom_low_source_memory_access_plan_build_byte_offset_impl(
            view_regions, operation_kind, view_value_id, byte_offset_value_id,
            cache_policy, out_plan, out_diagnostic);
    if (built) {
      loom_low_source_memory_access_retain_semantics(view_regions, access,
                                                     out_plan);
    }
    return built;
  }

  // A fragment addresses one origin. Its logical shape determines the
  // footprint and the target distributes that footprint across payload lanes.
  const bool is_fragment =
      loom_vector_memory_op_footprint_kind(module, source_op) ==
      LOOM_VECTOR_MEMORY_FOOTPRINT_FRAGMENT;
  const loom_type_t vector_type =
      is_fragment ? loom_type_none()
                  : loom_low_source_memory_access_payload_vector_type(
                        module, source_op, access);
  const bool built = loom_low_source_memory_access_plan_from_components(
      view_regions, operation_kind, view_value_id,
      loom_memory_access_dynamic_indices(access),
      loom_memory_access_static_indices(access),
      loom_module_value_type(module, view_value_id), vector_type,
      is_fragment ? source_op : NULL, /*whole_view=*/false, cache_policy,
      axis_byte_strides, out_plan, out_diagnostic);
  if (built) {
    loom_low_source_memory_access_retain_semantics(view_regions, access,
                                                   out_plan);
    out_plan->vector_offset_kind =
        loom_low_source_memory_access_vector_offset_kind(
            fact_table, loom_memory_access_offsets(access),
            out_plan->vector_lane_count);
  }
  return built;
}

bool loom_low_source_memory_access_plan_build_indexed(
    const loom_view_region_table_t* view_regions,
    loom_low_source_memory_operation_kind_t operation_kind,
    loom_value_id_t view_value_id, loom_value_slice_t dynamic_indices,
    loom_attribute_t static_indices, loom_type_t vector_type,
    loom_vector_memory_cache_policy_t cache_policy,
    loom_low_source_memory_axis_byte_stride_t* axis_byte_strides,
    loom_low_source_memory_access_plan_t* out_plan,
    loom_low_source_memory_access_diagnostic_t* out_diagnostic) {
  *out_plan = (loom_low_source_memory_access_plan_t){0};
  *out_diagnostic = (loom_low_source_memory_access_diagnostic_t){0};
  const loom_module_t* module = view_regions->expression_context->module;
  if (view_value_id >= module->values.count) {
    out_diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VIEW_SOURCE;
    return false;
  }
  return loom_low_source_memory_access_plan_from_components(
      view_regions, operation_kind, view_value_id, dynamic_indices,
      static_indices, loom_module_value_type(module, view_value_id),
      vector_type, /*fragment_op=*/NULL, /*whole_view=*/false, cache_policy,
      axis_byte_strides, out_plan, out_diagnostic);
}

bool loom_low_source_memory_access_plan_build_view_origin(
    const loom_view_region_table_t* view_regions, loom_value_id_t view_value_id,
    loom_low_source_memory_access_plan_t* out_plan,
    loom_low_source_memory_access_diagnostic_t* out_diagnostic) {
  *out_plan = (loom_low_source_memory_access_plan_t){0};
  *out_diagnostic = (loom_low_source_memory_access_diagnostic_t){0};
  const loom_module_t* module = view_regions->expression_context->module;
  if (view_value_id >= module->values.count) {
    out_diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VIEW_SOURCE;
    return false;
  }

  const loom_type_t view_type = loom_module_value_type(module, view_value_id);
  if (!loom_type_is_view(view_type)) {
    out_diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VIEW_SOURCE;
    return false;
  }
  int64_t zero_indices[LOOM_ENCODING_ADDRESS_LAYOUT_MAX_RANK] = {0};
  const loom_attribute_t static_indices =
      loom_attr_i64_array(zero_indices, loom_type_rank(view_type));
  const loom_vector_memory_cache_policy_t cache_policy = {0};
  return loom_low_source_memory_access_plan_from_components(
      view_regions, LOOM_LOW_SOURCE_MEMORY_OPERATION_VIEW_CARRIER,
      view_value_id, (loom_value_slice_t){0}, static_indices, view_type,
      loom_type_none(), /*fragment_op=*/NULL, /*whole_view=*/false,
      cache_policy,
      /*axis_byte_strides=*/NULL, out_plan, out_diagnostic);
}

bool loom_low_source_memory_access_plan_build_view(
    const loom_view_region_table_t* view_regions,
    loom_low_source_memory_operation_kind_t operation_kind,
    loom_value_id_t view_value_id,
    loom_vector_memory_cache_policy_t cache_policy,
    loom_low_source_memory_access_plan_t* out_plan,
    loom_low_source_memory_access_diagnostic_t* out_diagnostic) {
  *out_plan = (loom_low_source_memory_access_plan_t){0};
  *out_diagnostic = (loom_low_source_memory_access_diagnostic_t){0};
  const loom_module_t* module = view_regions->expression_context->module;
  if (view_value_id >= module->values.count) {
    out_diagnostic->rejection_bits |=
        LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VIEW_SOURCE;
    return false;
  }

  const loom_type_t result_view_type =
      loom_module_value_type(module, view_value_id);
  loom_type_t vector_type = loom_type_none();
  if (!loom_low_source_memory_static_view_vector_type(
          result_view_type, &vector_type, out_diagnostic)) {
    return false;
  }

  loom_value_id_t access_view_id = view_value_id;
  loom_value_slice_t dynamic_indices = {0};
  int64_t zero_indices[LOOM_ENCODING_ADDRESS_LAYOUT_MAX_RANK] = {0};
  loom_attribute_t static_indices =
      loom_attr_i64_array(zero_indices, loom_type_rank(result_view_type));

  return loom_low_source_memory_access_plan_from_components(
      view_regions, operation_kind, access_view_id, dynamic_indices,
      static_indices, result_view_type, vector_type, /*fragment_op=*/NULL,
      /*whole_view=*/true, cache_policy, /*axis_byte_strides=*/NULL, out_plan,
      out_diagnostic);
}

loom_low_source_memory_rejection_reason_t
loom_low_source_memory_access_rejection_reason(
    loom_low_source_memory_access_rejection_flags_t rejection_bits) {
  const uint32_t known_rejection_bits =
      rejection_bits &
      ((LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_CACHE_POLICY << 1) - 1);
  if (known_rejection_bits == 0) {
    return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_REPRESENTABILITY;
  }
  return (loom_low_source_memory_rejection_reason_t)
      iree_math_count_trailing_zeros_u32(known_rejection_bits);
}

iree_string_view_t loom_low_source_memory_access_rejection_key(
    loom_low_source_memory_access_rejection_flags_t rejection_bits) {
  switch (loom_low_source_memory_access_rejection_reason(rejection_bits)) {
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_UNSUPPORTED_OP:
      return IREE_SV("source_memory.unsupported_op");
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DESCRIBE_FAILED:
      return IREE_SV("source_memory.describe_failed");
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_LAYOUT:
      return IREE_SV("source_memory.layout");
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ELEMENT_WIDTH:
      return IREE_SV("source_memory.element_width");
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VECTOR_RANK:
      return IREE_SV("source_memory.vector_rank");
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VECTOR_LANE_COUNT:
      return IREE_SV("source_memory.vector_lane_count");
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VECTOR_AXIS_STRIDE:
      return IREE_SV("source_memory.vector_axis_stride");
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_STATIC_OFFSET:
      return IREE_SV("source_memory.static_offset");
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_INDEX_COUNT:
      return IREE_SV("source_memory.dynamic_index_count");
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_AXIS:
      return IREE_SV("source_memory.dynamic_axis");
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_STRIDE:
      return IREE_SV("source_memory.dynamic_stride");
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VIEW_SOURCE:
      return IREE_SV("source_memory.view_source");
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VIEW_BASE:
      return IREE_SV("source_memory.view_base");
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VIEW_BASE_OVERFLOW:
      return IREE_SV("source_memory.view_base_overflow");
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_CACHE_POLICY:
      return IREE_SV("source_memory.cache_policy");
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_REPRESENTABILITY:
      return IREE_SV("source_memory.representability");
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_OPERATION_KIND:
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ROOT_VALUE:
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ROOT_KIND:
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_MEMORY_SPACE:
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ELEMENT_BYTE_COUNT:
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VECTOR_LANE_BYTE_STRIDE:
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_MINIMUM_ALIGNMENT:
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_SOURCE_INDEX_PRESERVATION:
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_VIEW_BASE_TERM_COUNT:
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_STRIDE_VALUES:
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_INDEX_SOURCE:
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ADDRESS_LAYOUT:
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_BYTE_OFFSET_WIDTH:
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ADDRESS_MATERIALIZATION:
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_UNIFORMITY:
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ELEMENT_STRIDE:
    case LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_COUNT:
      break;
  }
  return IREE_SV("source_memory.representability");
}
