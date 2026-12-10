// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/elementwise_fold.h"

#include "loom/ir/module.h"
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
