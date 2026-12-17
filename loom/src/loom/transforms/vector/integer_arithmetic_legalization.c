// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/integer_arithmetic_legalization.h"

#include "loom/ir/module.h"
#include "loom/ops/vector/combining.h"
#include "loom/ops/vector/ops.h"
#include "loom/transforms/vector/target_legalization.h"

static iree_status_t loom_vector_replace_integer_results(
    loom_rewriter_t* rewriter, loom_op_t* op, loom_value_id_t checkpoint,
    const loom_value_id_t* replacements,
    loom_target_legalizer_result_t* out_result) {
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, replacements, op->result_count, checkpoint));
  IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_and_erase(
      rewriter, op, replacements, op->result_count));
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN,
  };
  return iree_ok_status();
}

static loom_type_t loom_vector_integer_predicate_type(loom_type_t type) {
  type.header =
      loom_type_make_header(loom_type_kind(type), LOOM_SCALAR_TYPE_I1,
                            loom_type_rank(type), loom_type_flags(type));
  return type;
}

// Keep the ordering decision in the target's predicate representation. Both
// extrema of a pair use the same comparison and exchange the selected arms.
iree_status_t loom_vector_legalize_integer_extrema(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  if (context->mode != LOOM_TARGET_LEGALIZATION_MODE_FINAL ||
      context->policy == LOOM_TARGET_LEGALIZATION_POLICY_REFERENCE_ONLY ||
      context->source_function_has_unsupported_vector_carrier ||
      context->vector_packet_policy == NULL ||
      context->vector_packet_policy->native_lane_count_count == 0) {
    return loom_vector_legalize_bounded_lanes(UINT32_MAX, context, op,
                                              out_result);
  }
  const bool is_minimum =
      loom_vector_minsi_isa(op) || loom_vector_minui_isa(op);
  const bool is_signed = loom_vector_minsi_isa(op) || loom_vector_maxsi_isa(op);
  // Use one predicate for the unordered pair, including min(a, b) and
  // max(b, a). The SSA numbers only break the symmetry between the inputs.
  const loom_value_id_t* operands = loom_op_const_operands(op);
  const loom_value_id_t lhs = iree_min(operands[0], operands[1]);
  const loom_value_id_t rhs = iree_max(operands[0], operands[1]);
  const loom_type_t type = loom_module_value_type(context->module, lhs);
  const loom_type_t predicate_type = loom_vector_integer_predicate_type(type);
  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* comparison = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
      builder,
      is_signed ? LOOM_VECTOR_CMPI_PREDICATE_SLT
                : LOOM_VECTOR_CMPI_PREDICATE_ULT,
      lhs, rhs, type, predicate_type, op->location, &comparison));
  loom_op_t* selection = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_select_build(
      builder, loom_vector_cmpi_result(comparison), is_minimum ? lhs : rhs,
      is_minimum ? rhs : lhs, type, op->location, &selection));
  loom_value_id_t replacement = loom_vector_select_result(selection);
  return loom_vector_replace_integer_results(rewriter, op, checkpoint,
                                             &replacement, out_result);
}

iree_status_t loom_vector_legalize_signed_unary(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  const loom_value_id_t input = loom_op_const_operands(op)[0];
  const loom_type_t type = loom_module_value_type(context->module, input);

  loom_value_id_t replacement = input;
  if (loom_type_element_type(type) != LOOM_SCALAR_TYPE_I1) {
    loom_op_t* zero_op = NULL;
    IREE_RETURN_IF_ERROR(
        loom_vector_splati_build(builder, 0, type, op->location, &zero_op));
    const loom_value_id_t zero = loom_vector_splati_result(zero_op);

    if (!loom_vector_signi_isa(op)) {
      loom_op_t* negation_op = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_subi_build(builder, /*instance_flags=*/0,
                                                  zero, input, type,
                                                  op->location, &negation_op));
      replacement = loom_vector_subi_result(negation_op);
    }

    if (!loom_vector_negi_isa(op)) {
      const loom_type_t predicate_type =
          loom_vector_integer_predicate_type(type);
      loom_op_t* negative_op = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
          builder, LOOM_VECTOR_CMPI_PREDICATE_SLT, input, zero, type,
          predicate_type, op->location, &negative_op));

      loom_value_id_t nonnegative = input;
      if (loom_vector_signi_isa(op)) {
        loom_op_t* one_op = NULL;
        IREE_RETURN_IF_ERROR(
            loom_vector_splati_build(builder, 1, type, op->location, &one_op));
        loom_op_t* minus_one_op = NULL;
        IREE_RETURN_IF_ERROR(loom_vector_splati_build(
            builder, -1, type, op->location, &minus_one_op));
        loom_op_t* nonzero_op = NULL;
        IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
            builder, LOOM_VECTOR_CMPI_PREDICATE_NE, input, zero, type,
            predicate_type, op->location, &nonzero_op));
        loom_op_t* positive_op = NULL;
        IREE_RETURN_IF_ERROR(loom_vector_select_build(
            builder, loom_vector_cmpi_result(nonzero_op),
            loom_vector_splati_result(one_op), zero, type, op->location,
            &positive_op));
        nonnegative = loom_vector_select_result(positive_op);
        replacement = loom_vector_splati_result(minus_one_op);
      }

      // Comparisons and selection preserve byte lanes and qword lanes even on
      // targets without packed arithmetic byte shifts or signed qword min/max.
      loom_op_t* select_op = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_select_build(
          builder, loom_vector_cmpi_result(negative_op), replacement,
          nonnegative, type, op->location, &select_op));
      replacement = loom_vector_select_result(select_op);
    }
  }

  return loom_vector_replace_integer_results(rewriter, op, checkpoint,
                                             &replacement, out_result);
}

// Native carry/borrow contracts retain first claim. The reference form
// remains vector-shaped so targets can select their ordinary add/sub and
// comparison instructions without scalarizing profitable packet carriers.
iree_status_t loom_vector_legalize_unsigned_carry_borrow(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  const bool is_subtraction = loom_vector_subborrowui_isa(op);
  const loom_value_id_t lhs = loom_op_const_operands(op)[0];
  const loom_value_id_t rhs = loom_op_const_operands(op)[1];
  const loom_type_t value_type =
      loom_module_value_type(context->module, loom_op_const_results(op)[0]);
  const loom_type_t predicate_type =
      loom_module_value_type(context->module, loom_op_const_results(op)[1]);
  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);

  loom_value_id_t replacements[2] = {
      LOOM_VALUE_ID_INVALID,
      LOOM_VALUE_ID_INVALID,
  };
  if (loom_type_element_type(value_type) == LOOM_SCALAR_TYPE_I1) {
    // One-bit modular addition and subtraction both produce XOR. Their carry
    // and borrow are respectively lhs AND rhs and rhs AND (lhs XOR rhs).
    loom_op_t* value_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_xori_build(builder, lhs, rhs, value_type,
                                                op->location, &value_op));
    replacements[0] = loom_vector_xori_result(value_op);
    loom_op_t* predicate_op = NULL;
    IREE_RETURN_IF_ERROR(
        loom_vector_andi_build(builder, is_subtraction ? rhs : lhs,
                               is_subtraction ? replacements[0] : rhs,
                               predicate_type, op->location, &predicate_op));
    replacements[1] = loom_vector_andi_result(predicate_op);
  } else {
    loom_op_t* arithmetic = NULL;
    if (is_subtraction) {
      IREE_RETURN_IF_ERROR(loom_vector_subi_build(builder, /*instance_flags=*/0,
                                                  lhs, rhs, value_type,
                                                  op->location, &arithmetic));
      replacements[0] = loom_vector_subi_result(arithmetic);
    } else {
      IREE_RETURN_IF_ERROR(loom_vector_addi_build(builder, /*instance_flags=*/0,
                                                  lhs, rhs, value_type,
                                                  op->location, &arithmetic));
      replacements[0] = loom_vector_addi_result(arithmetic);
    }
    loom_op_t* comparison = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
        builder, LOOM_VECTOR_CMPI_PREDICATE_ULT,
        is_subtraction ? lhs : replacements[0], is_subtraction ? rhs : lhs,
        value_type, predicate_type, op->location, &comparison));
    replacements[1] = loom_vector_cmpi_result(comparison);
  }
  return loom_vector_replace_integer_results(rewriter, op, checkpoint,
                                             replacements, out_result);
}

// Retain vector operations so a target can select a packed multiply and add.
// Overflow facts on the fused result do not transfer to the two operations.
iree_status_t loom_vector_legalize_integer_multiply_add(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  // On indexed targets the product can require a different packet width
  // from the sum. Expose both before the store partitions the expression.
  if (context->mode != LOOM_TARGET_LEGALIZATION_MODE_FINAL &&
      (!context->vector_packet_policy ||
       !context->vector_packet_policy->maximum_indexed_bit_count)) {
    out_result->action = LOOM_TARGET_LEGALIZER_ACTION_DEFER;
    return iree_ok_status();
  }
  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  const loom_type_t type =
      loom_module_value_type(context->module, loom_vector_fmai_result(op));
  // Combining operations also preserve packed predicates as AND and XOR.
  loom_value_id_t product = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_combining_build(
      builder, LOOM_COMBINING_KIND_MULI, /*fastmath_flags=*/0,
      loom_vector_fmai_a(op), loom_vector_fmai_b(op), type, op->location,
      &product));
  loom_value_id_t replacement = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_combining_build(
      builder, LOOM_COMBINING_KIND_ADDI, /*fastmath_flags=*/0,
      loom_vector_fmai_c(op), product, type, op->location, &replacement));
  return loom_vector_replace_integer_results(rewriter, op, checkpoint,
                                             &replacement, out_result);
}
