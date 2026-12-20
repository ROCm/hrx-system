// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/memory_root_bounds.h"

#include "loom/analysis/symbolic_expr_proof.h"
#include "loom/error/error_catalog.h"
#include "loom/error/parameter.h"
#include "loom/ir/context.h"
#include "loom/target/facts.h"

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
  loom_value_id_t byte_origin = footprint->view;
  loom_value_facts_t byte_offset;
  if (loom_type_is_buffer(footprint->view_type)) {
    byte_offset = loom_value_fact_table_lookup(
        fact_table, loom_memory_access_byte_offset(footprint->access));
  } else {
    loom_value_fact_view_reference_t view_reference;
    if (!loom_value_facts_query_view_reference(
            context, loom_value_fact_table_lookup(fact_table, footprint->view),
            &view_reference)) {
      return false;
    }
    byte_origin = loom_value_fact_reference_resolve(
        view_reference.byte_origin_value_id, footprint->view);
    byte_offset = view_reference.base_byte_offset;
  }
  loom_value_fact_buffer_reference_t root_reference;
  if (!loom_value_facts_query_buffer_reference(
          context, loom_value_fact_table_lookup(fact_table, byte_origin),
          &root_reference) ||
      !root_reference.has_byte_bounds) {
    return false;
  }
  const loom_value_facts_t extent = root_reference.maximum_byte_extent;
  out_bounds->minimum_byte_offset = byte_offset.range_lo;
  out_bounds->maximum_byte_offset = byte_offset.range_hi;
  out_bounds->byte_extent =
      extent.range_hi < INT64_MAX || loom_value_facts_is_exact(extent)
          ? extent.range_hi
          : -1;
  return true;
}

iree_status_t loom_memory_root_bounds_verify(
    loom_symbolic_expr_context_t* context,
    const loom_memory_root_bounds_t* bounds,
    const loom_vector_memory_footprint_t* footprint,
    loom_memory_element_bounds_t elements, iree_diagnostic_emitter_t emitter,
    bool* out_failed) {
  // Evaluate the endpoints independently. An unbounded end must not erase
  // a finite lower bound or cause a signed displacement to wrap.
  const int64_t width = footprint->vector_access.static_element_byte_count;
  int64_t first = 0;
  if (!iree_checked_mul_add_i64(bounds->minimum_byte_offset, elements.first,
                                width, &first)) {
    first = INT64_MIN;
  }
  int64_t end = 0;
  bool exceeds_extent = false;
  if (bounds->byte_extent >= 0) {
    int64_t element_end = 0;
    const bool has_end = iree_checked_add_i64(elements.last, 1, &element_end);
    if (!has_end || !iree_checked_mul_add_i64(bounds->maximum_byte_offset,
                                              element_end, width, &end)) {
      end = INT64_MAX;
      exceeds_extent = true;
    } else {
      exceeds_extent = end > bounds->byte_extent;
    }
    // A data-dependent displacement can lose its correlation with the
    // allocation size or a branch condition. When execution checks the
    // actual bytes, reject only footprints that cannot fit even at the
    // earliest displacement. This does not establish an in-bounds fact.
    if (exceeds_extent && has_end &&
        bounds->minimum_byte_offset != bounds->maximum_byte_offset) {
      const loom_target_facts_t* target =
          loom_value_fact_table_block_target_facts(
              context->fact_table, footprint->access.op->parent_block);
      int64_t earliest_end = 0;
      if (target && target->storage.snapshot.checks_buffer_bounds &&
          iree_checked_mul_add_i64(bounds->minimum_byte_offset, element_end,
                                   width, &earliest_end) &&
          earliest_end <= bounds->byte_extent) {
        exceeds_extent = false;
      }
    }
  }
  // A clipped copy can reach the end of the buffer on some lanes and
  // transfer a full chunk on others. Use the live offset expression when
  // independent intervals would reject a physical byte.
  bool precedes_origin = first < 0;
  if ((precedes_origin || exceeds_extent) &&
      loom_type_is_buffer(footprint->view_type)) {
    loom_symbolic_expr_t byte = {0};
    IREE_RETURN_IF_ERROR(loom_symbolic_expr_from_value(
        context, loom_memory_access_byte_offset(footprint->access), &byte));
    loom_symbolic_expr_t bound = {0};
    loom_symbolic_proof_result_t proof;
    if (precedes_origin) {
      loom_symbolic_expr_constant(0, &bound);
      IREE_RETURN_IF_ERROR(
          loom_symbolic_expr_prove_le(context, &bound, &byte, &proof));
      precedes_origin = proof != LOOM_SYMBOLIC_PROOF_TRUE;
    }
    if (exceeds_extent) {
      loom_symbolic_expr_constant(bounds->byte_extent - 1, &bound);
      IREE_RETURN_IF_ERROR(
          loom_symbolic_expr_prove_le(context, &byte, &bound, &proof));
      exceeds_extent = proof != LOOM_SYMBOLIC_PROOF_TRUE;
    }
  }
  *out_failed = exceeds_extent || precedes_origin;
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
