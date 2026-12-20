// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/array/kernel_binding.h"

#include "loom/analysis/symbolic_expr.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"

// For records M and F, d = addr(M) - addr(F) must satisfy
// F.begin - M.end < d < F.end - M.begin. Both origins and transfer
// boundaries are aligned. Bias the first possible d to zero and compare
// unsigned so a distant allocation can't match on its low address bits.
static iree_status_t loom_xdna_kernel_pair_position(
    loom_builder_t* builder, loom_xdna_kernel_binding_pair_t* pair,
    uint32_t alignment, loom_location_id_t location) {
  const int64_t first =
      pair->fixed->transfer_begin - pair->mobile->transfer_end + alignment;
  const int64_t end = pair->fixed->transfer_end - pair->mobile->transfer_begin;
  const loom_type_t wide = loom_type_scalar(LOOM_SCALAR_TYPE_I64);
  const loom_type_t word = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  const loom_type_t offset = loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET);
  loom_op_t *delta, *bias, *relative, *extent, *overlap;
  IREE_RETURN_IF_ERROR(loom_scalar_subi_build(builder, 0, pair->mobile_address,
                                              pair->fixed_address, wide,
                                              location, &delta));
  IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
      builder, loom_attr_i64(-first), wide, location, &bias));
  IREE_RETURN_IF_ERROR(loom_scalar_addi_build(
      builder, 0, loom_scalar_subi_result(delta),
      loom_scalar_constant_result(bias), wide, location, &relative));
  IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
      builder, loom_attr_i64(end - first), wide, location, &extent));
  IREE_RETURN_IF_ERROR(loom_scalar_cmpi_build(
      builder, LOOM_SCALAR_CMPI_PREDICATE_ULT,
      loom_scalar_addi_result(relative), loom_scalar_constant_result(extent),
      location, &overlap));
  pair->overlap = loom_scalar_cmpi_result(overlap);

  // The overlap test uses all address bits. Local offsets fit in one word.
  // Byte zero of M is at pivot + d on overlap and zero otherwise.
  loom_op_t *low, *base, *displaced, *zero, *selected, *cast, *bounded;
  IREE_RETURN_IF_ERROR(loom_scalar_trunci_build(
      builder, loom_scalar_addi_result(relative), wide, word, location, &low));
  IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
      builder, loom_attr_i64(pair->pivot + first), word, location, &base));
  IREE_RETURN_IF_ERROR(loom_scalar_addi_build(
      builder, 0, loom_scalar_trunci_result(low),
      loom_scalar_constant_result(base), word, location, &displaced));
  IREE_RETURN_IF_ERROR(loom_scalar_constant_build(builder, loom_attr_i64(0),
                                                  word, location, &zero));
  IREE_RETURN_IF_ERROR(loom_scf_select_build(
      builder, pair->overlap, loom_scalar_addi_result(displaced),
      loom_scalar_constant_result(zero), word, location, &selected));
  IREE_RETURN_IF_ERROR(loom_index_cast_build(builder,
                                             loom_scf_select_result(selected),
                                             word, offset, location, &cast));
  const loom_value_id_t position = loom_index_cast_result(cast);
  const loom_predicate_t predicates[] = {
      {.kind = LOOM_PREDICATE_RANGE,
       .arg_count = 3,
       .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_CONST,
                    LOOM_PRED_ARG_CONST},
       .args = {position, 0, pair->pivot + end - alignment}},
      {.kind = LOOM_PREDICATE_MULTIPLE_OF,
       .arg_count = 2,
       .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_CONST},
       .args = {position, alignment}},
  };
  IREE_RETURN_IF_ERROR(loom_index_assume_build(
      builder, &position, 1, predicates, IREE_ARRAYSIZE(predicates), &offset, 1,
      location, &bounded));
  pair->position = loom_index_assume_results(bounded).values[0];
  return iree_ok_status();
}

// The shifted record is above its home slot and can partially cover it.
// Load each group before storing it. Walk down for ingress and up for egress.
static iree_status_t loom_xdna_kernel_pair_move(
    loom_builder_t* builder, const loom_xdna_kernel_binding_pair_t* pair,
    bool ingress, loom_location_id_t location) {
  const loom_xdna_kernel_binding_plan_t* mobile = pair->mobile;
  const uint32_t words =
      (uint32_t)(mobile->transfer_end - mobile->transfer_begin) / 4u;
  // Use the largest power-of-two group up to four words that divides the
  // record. No padding or masked write is needed at either boundary.
  const uint32_t lanes = iree_min(4u, words & (0u - words));
  const loom_type_t view = loom_type_shaped_1d(
      LOOM_TYPE_VIEW, LOOM_SCALAR_TYPE_I32, loom_dim_pack_static(words), 0);
  const loom_type_t vector = loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_I32, loom_dim_pack_static(lanes), 0);
  loom_op_t *branch, *home, *displaced, *shifted;
  IREE_RETURN_IF_ERROR(loom_scf_if_build(builder, 0, pair->overlap, NULL, 0,
                                         NULL, 0, location, &branch));
  const loom_builder_ip_t saved = loom_builder_enter_region(
      builder, branch, loom_scf_if_then_region(branch));
  IREE_RETURN_IF_ERROR(loom_buffer_view_build(builder, mobile->local_buffer,
                                              mobile->record_offset, view,
                                              location, &home));
  IREE_RETURN_IF_ERROR(loom_index_add_build(
      builder, mobile->record_offset, pair->position,
      loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET), location, &displaced));
  IREE_RETURN_IF_ERROR(loom_buffer_view_build(builder, mobile->local_buffer,
                                              loom_index_add_result(displaced),
                                              view, location, &shifted));
  const loom_value_id_t source =
      loom_buffer_view_result(ingress ? home : shifted);
  const loom_value_id_t target =
      loom_buffer_view_result(ingress ? shifted : home);

  // Emit one group directly. Larger records keep a bounded-size loop.
  const bool looped = words > lanes;
  loom_value_id_t cursor = LOOM_VALUE_ID_INVALID;
  loom_builder_ip_t branch_ip = {0};
  if (looped) {
    const loom_type_t index = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
    loom_op_t *origin, *limit, *stride, *loop;
    IREE_RETURN_IF_ERROR(loom_index_constant_build(builder, loom_attr_i64(0),
                                                   index, location, &origin));
    IREE_RETURN_IF_ERROR(loom_index_constant_build(
        builder, loom_attr_i64(words), index, location, &limit));
    IREE_RETURN_IF_ERROR(loom_index_constant_build(
        builder, loom_attr_i64(lanes), index, location, &stride));
    IREE_RETURN_IF_ERROR(loom_scf_for_build(
        builder, 0, loom_index_constant_result(origin),
        loom_index_constant_result(limit), loom_index_constant_result(stride),
        NULL, 0, NULL, NULL, 0, LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID, 0,
        0, location, &loop));
    branch_ip =
        loom_builder_enter_region(builder, loop, loom_scf_for_body(loop));
    cursor = loom_region_entry_arg_id(loom_scf_for_body(loop), 0);
    if (ingress) {
      loom_op_t *last, *descending;
      IREE_RETURN_IF_ERROR(loom_index_constant_build(
          builder, loom_attr_i64(words - lanes), index, location, &last));
      IREE_RETURN_IF_ERROR(
          loom_index_sub_build(builder, loom_index_constant_result(last),
                               cursor, index, location, &descending));
      cursor = loom_index_sub_result(descending);
    }
  }
  const int64_t coordinate = looped ? INT64_MIN : 0;
  loom_op_t *load, *store, *yield;
  IREE_RETURN_IF_ERROR(loom_vector_load_build(builder, 0, 0, source, &cursor,
                                              looped, &coordinate, 1, 0, 0,
                                              vector, location, &load));
  IREE_RETURN_IF_ERROR(loom_vector_store_build(
      builder, 0, 0, loom_vector_load_result(load), target, &cursor, looped,
      &coordinate, 1, 0, 0, location, &store));
  if (looped) {
    IREE_RETURN_IF_ERROR(
        loom_scf_yield_build(builder, NULL, 0, location, &yield));
    loom_builder_restore(builder, branch_ip);
  }
  IREE_RETURN_IF_ERROR(
      loom_scf_yield_build(builder, NULL, 0, location, &yield));
  loom_builder_restore(builder, saved);
  return iree_ok_status();
}

iree_status_t loom_xdna_kernel_pair_prepare(
    loom_rewriter_t* rewriter, loom_xdna_kernel_binding_pair_t* pair,
    uint32_t address_alignment, loom_location_id_t location) {
  loom_builder_t* builder = &rewriter->builder;
  IREE_RETURN_IF_ERROR(loom_xdna_kernel_pair_position(
      builder, pair, address_alignment, location));
  if (pair->mobile->input_channel != LOOM_VALUE_ID_INVALID) {
    IREE_RETURN_IF_ERROR(
        loom_xdna_kernel_pair_move(builder, pair, true, location));
  }
  const loom_type_t offset = loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET);
  loom_op_t* pivot;
  IREE_RETURN_IF_ERROR(loom_index_constant_build(
      builder, loom_attr_i64(pair->pivot), offset, location, &pivot));
  // Only a base with an explicit SSA displacement is a buffer.view.
  // Its subviews and refinements already inherit the adjusted base.
  for (iree_host_size_t i = 0; i < pair->region_count; ++i) {
    const loom_view_region_t* region = &pair->regions[i];
    if (region->view_value_id != region->base_view_value_id ||
        region->begin_value_id == LOOM_VALUE_ID_INVALID) {
      continue;
    }
    loom_value_id_t base;
    if (region->byte_origin_value_id == pair->mobile->source_argument) {
      base = pair->position;
    } else if (region->byte_origin_value_id == pair->fixed->source_argument) {
      base = loom_index_constant_result(pivot);
    } else {
      continue;
    }
    loom_op_t* view = loom_value_def_op(
        loom_module_value(builder->module, region->view_value_id));
    loom_builder_set_before(builder, view);
    const loom_type_t type =
        loom_module_value_type(builder->module, region->begin_value_id);
    if (loom_type_element_type(type) == LOOM_SCALAR_TYPE_INDEX) {
      loom_op_t* cast;
      IREE_RETURN_IF_ERROR(loom_index_cast_build(builder, base, offset, type,
                                                 view->location, &cast));
      base = loom_index_cast_result(cast);
    }
    if (!loom_symbolic_expr_is_constant(&region->begin_byte_offset) ||
        region->begin_byte_offset.constant != 0) {
      loom_op_t* begin;
      IREE_RETURN_IF_ERROR(loom_index_add_build(
          builder, base, region->begin_value_id, type, view->location, &begin));
      base = loom_index_add_result(begin);
    }
    IREE_RETURN_IF_ERROR(loom_rewriter_set_operand(rewriter, view, 1, base));
  }
  return iree_ok_status();
}

iree_status_t loom_xdna_kernel_pair_finish(
    loom_builder_t* builder, const loom_xdna_kernel_binding_pair_t* pair,
    loom_location_id_t location) {
  if (iree_any_bit_set(pair->mobile->access, LOOM_VIEW_ACCESS_WRITE)) {
    return loom_xdna_kernel_pair_move(builder, pair, false, location);
  }
  return iree_ok_status();
}
