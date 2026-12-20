// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ir/facts.h"
#include "loom/ir/module.h"
#include "loom/ops/error/ops.h"
#include "loom/rewrite/rewriter.h"

static const loom_op_t* loom_error_definition(const loom_module_t* module,
                                              loom_value_id_t cause) {
  const loom_value_t* value = loom_module_value(module, cause);
  return loom_value_is_block_arg(value) ? NULL : loom_value_def_op(value);
}

// Only the projection is an exact integer. Keeping the cause intact preserves
// its message and origin for other users of the same value.
iree_status_t loom_error_code_facts(loom_fact_context_t* context,
                                    const loom_module_t* module,
                                    const loom_op_t* op,
                                    const loom_value_facts_t* operand_facts,
                                    loom_value_facts_t* result_facts) {
  const loom_op_t* definition =
      loom_error_definition(module, loom_error_code_cause(op));
  if (loom_error_none_isa(definition)) {
    result_facts[0] = loom_value_facts_exact_i64(IREE_STATUS_OK);
  } else if (loom_error_constant_isa(definition)) {
    result_facts[0] =
        loom_value_facts_exact_i64(loom_error_constant_code(definition));
  } else {
    result_facts[0] = loom_value_facts_unknown();
  }
  return iree_ok_status();
}

iree_status_t loom_error_compare_none_facts(
    loom_fact_context_t* context, const loom_module_t* module,
    const loom_op_t* op, const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts) {
  const loom_op_t* definition =
      loom_error_definition(module, loom_error_compare_none_cause(op));
  if (loom_error_none_isa(definition)) {
    result_facts[0] = loom_value_facts_exact_i64(1);
  } else if (loom_error_constant_isa(definition) ||
             loom_error_require_isa(definition)) {
    result_facts[0] = loom_value_facts_exact_i64(0);
  } else {
    result_facts[0] = loom_value_facts_unknown();
  }
  return iree_ok_status();
}

iree_status_t loom_error_join_canonicalize(loom_op_t* op,
                                           loom_rewriter_t* rewriter) {
  const loom_value_id_t first = loom_error_join_first(op);
  const loom_value_id_t second = loom_error_join_second(op);
  if (loom_error_none_isa(loom_rewriter_value_defining_op(rewriter, first))) {
    return loom_rewriter_replace_all_uses_and_erase(rewriter, op, &second, 1);
  }
  if (loom_error_none_isa(loom_rewriter_value_defining_op(rewriter, second))) {
    return loom_rewriter_replace_all_uses_and_erase(rewriter, op, &first, 1);
  }
  return iree_ok_status();
}

// An inactive tuple has no signature or ordinals of its own. Preserve only
// fields required by live transports and their dependent types.
iree_status_t loom_error_poison_canonicalize(loom_op_t* op,
                                             loom_rewriter_t* rewriter) {
  if (loom_rewriter_is_trivially_dead(rewriter, op)) {
    return loom_rewriter_erase(rewriter, op);
  }
  return loom_rewriter_prune_unused_results(rewriter, op, NULL);
}
