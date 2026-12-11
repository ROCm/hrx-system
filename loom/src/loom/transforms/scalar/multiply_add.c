// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/scalar/multiply_add.h"

#include "loom/ir/module.h"
#include "loom/ops/scalar/ops.h"
#include "loom/rewrite/rewriter.h"

bool loom_scalar_match_multiply_add(
    const loom_module_t* module, const loom_op_t* multiply_op,
    loom_scalar_multiply_add_match_t* out_match) {
  *out_match = (loom_scalar_multiply_add_match_t){0};
  if (!loom_scalar_muli_isa(multiply_op) ||
      loom_scalar_muli_overflow(multiply_op) != 0) {
    return false;
  }

  const loom_value_id_t product = loom_scalar_muli_result(multiply_op);
  const loom_value_t* product_value = loom_module_value(module, product);
  const loom_use_t* product_use = loom_value_single_use(product_value);
  if (product_use == NULL || loom_value_has_attribute_uses(product_value) ||
      loom_module_value_has_type_uses(module, product)) {
    return false;
  }
  loom_op_t* add_op = loom_use_user_op(*product_use);
  if (!loom_scalar_addi_isa(add_op) || loom_scalar_addi_overflow(add_op) != 0) {
    return false;
  }
  const loom_value_id_t addend = loom_scalar_addi_lhs(add_op) == product
                                     ? loom_scalar_addi_rhs(add_op)
                                     : loom_scalar_addi_lhs(add_op);
  *out_match = (loom_scalar_multiply_add_match_t){
      .multiply_op = (loom_op_t*)multiply_op,
      .add_op = add_op,
      .addend = addend,
  };
  return true;
}

iree_status_t loom_scalar_fuse_multiply_add_match(
    loom_rewriter_t* rewriter, const loom_scalar_multiply_add_match_t* match) {
  loom_builder_set_before(&rewriter->builder, match->add_op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  const loom_value_id_t result = loom_scalar_addi_result(match->add_op);
  loom_op_t* replacement_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_fmai_build(
      &rewriter->builder, /*instance_flags=*/0,
      loom_scalar_muli_lhs(match->multiply_op),
      loom_scalar_muli_rhs(match->multiply_op), match->addend,
      loom_module_value_type(rewriter->module, result), match->add_op->location,
      &replacement_op));
  loom_value_id_t replacement = loom_scalar_fmai_result(replacement_op);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, match->add_op, &replacement, 1, value_checkpoint));
  IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_and_erase(
      rewriter, match->add_op, &replacement, 1));
  return loom_rewriter_erase(rewriter, match->multiply_op);
}

iree_status_t loom_scalar_fuse_multiply_add(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
  };
  loom_scalar_multiply_add_match_t match;
  if (!loom_scalar_match_multiply_add(context->module, op, &match)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_scalar_fuse_multiply_add_match(context->rewriter, &match));
  out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  return iree_ok_status();
}

iree_status_t loom_scalar_split_multiply_add(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  if (context->mode != LOOM_TARGET_LEGALIZATION_MODE_FINAL) {
    *out_result = (loom_target_legalizer_result_t){
        .action = LOOM_TARGET_LEGALIZER_ACTION_DEFER,
    };
    return iree_ok_status();
  }

  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  const loom_type_t result_type =
      loom_module_value_type(context->module, loom_scalar_fmai_result(op));

  // Fused no-wrap facts do not prove that the decomposed multiply and add can
  // each carry independent no-wrap flags, so the reference split is
  // conservative.
  loom_op_t* product_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_muli_build(
      &rewriter->builder, 0, loom_scalar_fmai_a(op), loom_scalar_fmai_b(op),
      result_type, op->location, &product_op));
  loom_op_t* add_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_addi_build(
      &rewriter->builder, 0, loom_scalar_fmai_c(op),
      loom_scalar_muli_result(product_op), result_type, op->location, &add_op));

  loom_value_id_t replacement = loom_scalar_addi_result(add_op);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN,
  };
  return iree_ok_status();
}
