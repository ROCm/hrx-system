// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie/vector_scalarization.h"

#include "loom/transforms/vector/shape_legalization.h"
#include "loom/transforms/vector/target_legalization.h"

iree_status_t loom_aie_legalize_linear_vector_shape(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
  };
  bool rewritten = false;
  if (loom_vector_extract_isa(op)) {
    if (!loom_target_legalization_op_has_source_vector_carriers(context, op)) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(
        loom_vector_static_shape_rewrite_op(context, op, &rewritten));
  } else {
    // Preserve constructor lanes for source cleanup. The generic rule
    // already handles rank-one construction after that cleanup.
    const loom_value_id_t result = loom_vector_from_elements_result(op);
    const loom_type_t type = loom_module_value_type(context->module, result);
    if (context->mode != LOOM_TARGET_LEGALIZATION_MODE_FINAL ||
        loom_type_rank(type) == 1 ||
        !loom_target_legalization_has_source_vector_carrier(context, type,
                                                            result)) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_vector_from_elements_linearize_rewrite_op(
        context->rewriter, op, &rewritten));
  }
  if (rewritten) {
    out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  }
  return iree_ok_status();
}

// Only homogeneous unary or binary operations reach this policy. Give a store
// first claim on the full graph. If a tuple escapes, partition the producer
// while the separate consumers can still use its contiguous result intervals.
iree_status_t loom_aie_legalize_indexed_lanes(
    uint32_t max_unrolled_lanes, loom_target_legalization_context_t* context,
    loom_op_t* op, loom_target_legalizer_result_t* out_result) {
  if ((context->mode != LOOM_TARGET_LEGALIZATION_MODE_FINAL &&
       op->result_count == 1) ||
      context->source_function_has_unsupported_vector_carrier) {
    return loom_vector_legalize_bounded_lanes(max_unrolled_lanes, context, op,
                                              out_result);
  }
  const loom_type_t type =
      loom_module_value_type(context->module, loom_op_const_results(op)[0]);
  const uint32_t bits = loom_scalar_type_bitwidth(loom_type_element_type(type));
  uint64_t lanes = 0;
  if (loom_type_static_element_count(type, &lanes) && lanes &&
      lanes <= UINT32_MAX) {
    uint32_t capacity =
        context->vector_packet_policy->maximum_indexed_bit_count / bits;
    // Both cores index X/Y registers. AIE2P can also index a larger
    // accumulator, but only for payloads with an accumulator carrier.
    if (capacity > 1024u / bits && lanes > 1024u / bits &&
        !loom_target_legalization_has_source_vector_carrier(
            context,
            loom_type_shaped_1d(LOOM_TYPE_VECTOR, loom_type_element_type(type),
                                loom_dim_pack_static(capacity), 0),
            LOOM_VALUE_ID_INVALID)) {
      capacity = 1024u / bits;
    }
    if (lanes > capacity || loom_type_rank(type) > 1) {
      bool rewritten = false;
      IREE_RETURN_IF_ERROR(loom_vector_static_shape_project_lanes(
          context, op, (uint32_t)lanes, capacity, &rewritten));
      *out_result = (loom_target_legalizer_result_t){
          .action = rewritten ? LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN
                              : LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT};
      return iree_ok_status();
    }
  }
  return loom_vector_legalize_bounded_lanes(max_unrolled_lanes, context, op,
                                            out_result);
}

// Even narrow scalar division expands into estimates and corrections.
// Reuse the divider and its scalar registers across all lanes of the packet.
iree_status_t loom_aie_legalize_lane_division(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  const loom_scalar_type_t element = loom_type_element_type(
      loom_module_value_type(context->module, loom_op_const_results(op)[0]));
  const uint32_t limit = element == LOOM_SCALAR_TYPE_I64 ? 1 : 4;
  return loom_aie_legalize_indexed_lanes(limit, context, op, out_result);
}

// Sixteen independent single-word counts leave room for a second input in
// the 32 scalar registers. Products, shifts, and doubleword counts need
// more temporaries. Keep those packed above four lanes.
iree_status_t loom_aie_legalize_lane_arithmetic(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  uint32_t limit = 4;
  if (op->operand_count == 1) {
    const loom_type_t type =
        loom_module_value_type(context->module, loom_op_const_results(op)[0]);
    limit = loom_type_element_type(type) == LOOM_SCALAR_TYPE_I64 ? 4 : 16;
  }
  return loom_aie_legalize_indexed_lanes(limit, context, op, out_result);
}

// For short BF16 results, scalar conversions avoid padding and extracting
// a full F32 packet. The more expensive unsigned word conversion crosses
// over earlier. FP8 packing pays for itself as soon as it has two lanes.
iree_status_t loom_aie_legalize_lane_integer_to_float(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  const loom_type_t type =
      loom_module_value_type(context->module, loom_op_const_results(op)[0]);
  uint32_t limit = 1;
  if (loom_type_element_type(type) == LOOM_SCALAR_TYPE_BF16) {
    const bool unsigned_word =
        op->kind == LOOM_OP_VECTOR_UITOFP &&
        loom_type_element_type(loom_module_value_type(
            context->module, loom_op_const_operands(op)[0])) ==
            LOOM_SCALAR_TYPE_I32;
    limit = unsigned_word ? 2 : 4;
  }
  if (loom_type_rank(type) != 1 ||
      loom_type_dim(type, 0) > loom_dim_pack_static(limit)) {
    *out_result = (loom_target_legalizer_result_t){
        .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
    };
    return iree_ok_status();
  }
  return loom_vector_legalize_bounded_lanes(limit, context, op, out_result);
}
