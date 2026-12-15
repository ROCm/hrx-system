// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/elementwise_fold.h"

#include "loom/ir/module.h"
#include "loom/ops/builder.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/scalar/compare.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/rewrite/rewriter.h"
#include "loom/util/fact_extensions.h"

static_assert(LOOM_SCALAR_FASTMATHFLAGS_CONTRACT ==
                  LOOM_VECTOR_FASTMATHFLAGS_CONTRACT,
              "scalar and vector contraction permissions must agree");

iree_status_t loom_addf_build_contraction(loom_op_t* op,
                                          loom_rewriter_t* rewriter,
                                          loom_value_id_t* out_value) {
  *out_value = LOOM_VALUE_ID_INVALID;
  if (!(op->instance_flags & LOOM_SCALAR_FASTMATHFLAGS_CONTRACT)) {
    return iree_ok_status();
  }
  const bool vector = loom_vector_addf_isa(op);
  const loom_op_kind_t multiply =
      vector ? LOOM_OP_VECTOR_MULF : LOOM_OP_SCALAR_MULF;
  const loom_value_id_t* operands = loom_op_const_operands(op);
  for (uint16_t i = 0; i < 2; ++i) {
    const loom_value_t* value =
        loom_module_value(rewriter->module, operands[i]);
    const loom_op_t* product =
        loom_rewriter_value_defining_op(rewriter, operands[i]);
    if (!product || product->kind != multiply ||
        !loom_value_has_single_use(value) ||
        !(product->instance_flags & LOOM_SCALAR_FASTMATHFLAGS_CONTRACT)) {
      continue;
    }
    const uint8_t flags = op->instance_flags & product->instance_flags;
    const loom_type_t type =
        loom_module_value_type(rewriter->module, loom_op_const_results(op)[0]);
    if (!loom_rewriter_prefers_fma(rewriter, type, flags)) {
      return iree_ok_status();
    }
    const loom_value_id_t* factors = loom_op_const_operands(product);
    const loom_value_id_t addend = operands[1 - i];
    loom_builder_set_before(&rewriter->builder, op);
    const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
    loom_op_t* fused = NULL;
    IREE_RETURN_IF_ERROR(
        vector ? loom_vector_fmaf_build(&rewriter->builder, flags, factors[0],
                                        factors[1], addend, type, op->location,
                                        &fused)
               : loom_scalar_fmaf_build(&rewriter->builder, flags, factors[0],
                                        factors[1], addend, type, op->location,
                                        &fused));
    *out_value = loom_op_results(fused)[0];
    return loom_rewriter_preserve_result_names_on_new_values(
        rewriter, op, out_value, 1, checkpoint);
  }
  return iree_ok_status();
}

iree_status_t loom_select_combine_integer_extremum(loom_op_t* op,
                                                   loom_rewriter_t* rewriter,
                                                   bool* out_changed) {
  *out_changed = false;
  // Both select operations take the predicate followed by the two arms.
  const loom_value_id_t* operands = loom_op_const_operands(op);
  const loom_op_t* comparison =
      loom_rewriter_value_defining_op(rewriter, operands[0]);
  if (!comparison ||
      !(loom_scalar_cmpi_isa(comparison) || loom_vector_cmpi_isa(comparison) ||
        loom_index_cmp_isa(comparison))) {
    return iree_ok_status();
  }
  // A shared lane mask or address comparison can be cheaper than forming
  // an independent wide ordering decision for each selected value.
  if (!loom_scalar_cmpi_isa(comparison) &&
      !loom_value_has_single_use(
          loom_module_value(rewriter->module, operands[0]))) {
    return iree_ok_status();
  }
  const loom_value_id_t* inputs = loom_op_const_operands(comparison);
  const loom_value_id_t true_value = operands[1];
  const loom_value_id_t false_value = operands[2];
  const loom_type_t type = loom_module_value_type(rewriter->module, true_value);
  if (!loom_type_equal(type,
                       loom_module_value_type(rewriter->module, inputs[0]))) {
    return iree_ok_status();
  }
  const bool reversed =
      loom_rewriter_values_equal(rewriter, true_value, inputs[1]) &&
      loom_rewriter_values_equal(rewriter, false_value, inputs[0]);
  if (!reversed &&
      !(loom_rewriter_values_equal(rewriter, true_value, inputs[0]) &&
        loom_rewriter_values_equal(rewriter, false_value, inputs[1]))) {
    return iree_ok_status();
  }

  // Strict and inclusive order select the same bits on ties. Use the actual
  // arms to retain any local refinements of the inputs to the comparison.
  loom_op_kind_t kind;
  if (loom_index_cmp_isa(comparison)) {
    // Only signed logical coordinates have address-domain extrema.
    if (loom_type_element_type(type) != LOOM_SCALAR_TYPE_INDEX) {
      return iree_ok_status();
    }
    switch (loom_index_cmp_predicate(comparison)) {
      case LOOM_INDEX_CMP_PREDICATE_SLT:
      case LOOM_INDEX_CMP_PREDICATE_SLE:
        kind = reversed ? LOOM_OP_INDEX_MAX : LOOM_OP_INDEX_MIN;
        break;
      case LOOM_INDEX_CMP_PREDICATE_SGT:
      case LOOM_INDEX_CMP_PREDICATE_SGE:
        kind = reversed ? LOOM_OP_INDEX_MIN : LOOM_OP_INDEX_MAX;
        break;
      default:
        return iree_ok_status();
    }
  } else {
    // Scalar and vector comparisons share the CmpIPredicate definition.
    const bool vector = loom_vector_cmpi_isa(comparison);
    uint8_t predicate = vector ? loom_vector_cmpi_predicate(comparison)
                               : loom_scalar_cmpi_predicate(comparison);
    if (reversed) {
      predicate = loom_scalar_cmpi_swapped_predicate(predicate);
    }
    switch ((loom_scalar_cmpi_predicate_t)predicate) {
      case LOOM_SCALAR_CMPI_PREDICATE_SLT:
      case LOOM_SCALAR_CMPI_PREDICATE_SLE:
        kind = vector ? LOOM_OP_VECTOR_MINSI : LOOM_OP_SCALAR_MINSI;
        break;
      case LOOM_SCALAR_CMPI_PREDICATE_SGT:
      case LOOM_SCALAR_CMPI_PREDICATE_SGE:
        kind = vector ? LOOM_OP_VECTOR_MAXSI : LOOM_OP_SCALAR_MAXSI;
        break;
      case LOOM_SCALAR_CMPI_PREDICATE_ULT:
      case LOOM_SCALAR_CMPI_PREDICATE_ULE:
        kind = vector ? LOOM_OP_VECTOR_MINUI : LOOM_OP_SCALAR_MINUI;
        break;
      case LOOM_SCALAR_CMPI_PREDICATE_UGT:
      case LOOM_SCALAR_CMPI_PREDICATE_UGE:
        kind = vector ? LOOM_OP_VECTOR_MAXUI : LOOM_OP_SCALAR_MAXUI;
        break;
      default:
        return iree_ok_status();
    }
  }
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* extremum = NULL;
  IREE_RETURN_IF_ERROR(
      loom_builder_build_binary_op(&rewriter->builder, kind, 0, true_value,
                                   false_value, type, op->location, &extremum));
  loom_value_id_t replacement = loom_op_results(extremum)[0];
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  *out_changed = true;
  return iree_ok_status();
}

loom_value_id_t loom_select_forwarded_value(const loom_op_t* op,
                                            const loom_rewriter_t* rewriter) {
  const bool vector = loom_vector_select_isa(op);
  const loom_value_id_t true_value = vector ? loom_vector_select_true_value(op)
                                            : loom_scf_select_true_value(op);
  const loom_value_id_t false_value = vector
                                          ? loom_vector_select_false_value(op)
                                          : loom_scf_select_false_value(op);
  if (true_value == false_value) {
    return true_value;
  }
  const loom_value_id_t condition =
      vector ? loom_vector_select_condition(op) : loom_scf_select_condition(op);
  loom_value_facts_t facts = loom_rewriter_value_facts(rewriter, condition);
  if (vector && (!rewriter->fact_table ||
                 facts.extension_id == LOOM_VALUE_FACT_EXTENSION_ID_NONE ||
                 !loom_value_facts_query_all_equal_element(
                     &rewriter->fact_table->context, facts, &facts))) {
    return LOOM_VALUE_ID_INVALID;
  }
  bool selected = false;
  if (!loom_value_facts_as_exact_bool(facts, &selected)) {
    return LOOM_VALUE_ID_INVALID;
  }
  return selected ? true_value : false_value;
}
