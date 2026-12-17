// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/memory_root_bounds.h"

#include "loom/error/error_catalog.h"
#include "loom/error/parameter.h"
#include "loom/ir/context.h"

bool loom_memory_root_bounds_query(
    const loom_value_fact_table_t* fact_table,
    const loom_vector_memory_footprint_t* footprint,
    loom_memory_root_bounds_t* out_bounds) {
  if (footprint->vector_access.static_element_byte_count <= 0 ||
      iree_any_bit_set(loom_memory_access_flags(footprint->access),
                       LOOM_MEMORY_ACCESS_FLAG_ROOT_IN_BOUNDS)) {
    return false;
  }
  const loom_fact_context_t* context = &fact_table->context;
  loom_value_fact_view_reference_t view_reference;
  if (!loom_value_facts_query_view_reference(
          context, loom_value_fact_table_lookup(fact_table, footprint->view),
          &view_reference)) {
    return false;
  }
  const loom_value_id_t byte_origin = loom_value_fact_reference_resolve(
      view_reference.byte_origin_value_id, footprint->view);
  loom_value_fact_buffer_reference_t root_reference;
  if (!loom_value_facts_query_buffer_reference(
          context, loom_value_fact_table_lookup(fact_table, byte_origin),
          &root_reference) ||
      !root_reference.has_byte_bounds) {
    return false;
  }
  const loom_value_facts_t extent = root_reference.maximum_byte_extent;
  out_bounds->byte_extent =
      extent.range_hi < INT64_MAX || loom_value_facts_is_exact(extent)
          ? extent.range_hi
          : -1;
  out_bounds->base_byte_offset = view_reference.base_byte_offset;
  return true;
}

iree_status_t loom_memory_root_bounds_verify(
    const loom_memory_root_bounds_t* bounds,
    const loom_vector_memory_footprint_t* footprint,
    loom_memory_element_bounds_t elements, iree_diagnostic_emitter_t emitter,
    bool* out_failed) {
  // Evaluate the endpoints independently. An unbounded end must not erase
  // a finite lower bound or cause a signed displacement to wrap.
  const int64_t width = footprint->vector_access.static_element_byte_count;
  int64_t first = 0;
  if (!iree_checked_mul_add_i64(bounds->base_byte_offset.range_lo,
                                elements.first, width, &first)) {
    first = INT64_MIN;
  }
  int64_t end = 0;
  bool exceeds_extent = false;
  if (bounds->byte_extent >= 0) {
    int64_t element_end = 0;
    if (!iree_checked_add_i64(elements.last, 1, &element_end) ||
        !iree_checked_mul_add_i64(bounds->base_byte_offset.range_hi,
                                  element_end, width, &end)) {
      end = INT64_MAX;
      exceeds_extent = true;
    } else {
      exceeds_extent = end > bounds->byte_extent;
    }
  }
  *out_failed = exceeds_extent || first < 0;
  if (!*out_failed) {
    return iree_ok_status();
  }

  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_op_vtable_name(footprint->access.op_vtable)),
      loom_param_i64(exceeds_extent ? end : first),
      loom_param_i64(bounds->byte_extent),
  };
  const loom_error_def_t* error =
      exceeds_extent ? LOOM_ERR_SUBRANGE_026 : LOOM_ERR_SUBRANGE_029;
  loom_diagnostic_emission_t emission = {
      .op = footprint->access.op,
      .error = error,
      .params = params,
      .param_count = error->param_count,
  };
  return iree_diagnostic_emit(emitter, &emission);
}
