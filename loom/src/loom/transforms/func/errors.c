// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/func/errors.h"

#include "loom/analysis/error_flow.h"
#include "loom/error/error_catalog.h"
#include "loom/error/parameter.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/error/ops.h"
#include "loom/ops/mutation.h"
#include "loom/ops/ref/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/rewrite/rewriter.h"
#include "loom/util/walk.h"

static const loom_pass_info_t loom_simplify_errors_info = {
    .name = IREE_SVL("simplify-errors"),
    .description = IREE_SVL("Remove redundant handlers and sequence cleanup."),
    .kind = LOOM_PASS_MODULE,
};

const loom_pass_info_t* loom_simplify_errors_pass_info(void) {
  return &loom_simplify_errors_info;
}

static bool loom_error_handler_forwards(loom_region_t* handler) {
  const loom_block_t* block = loom_region_entry_block(handler);
  return block->first_op == block->last_op &&
         loom_scf_throw_isa(block->last_op) &&
         loom_scf_throw_cause(block->last_op) == loom_block_arg_id(block, 0);
}

// Yield transfers an owner, but the source and result of a borrowed handle
// have independent lifetimes. If either carries an explicit retirement or
// storage identity, keep those names distinct before executing cleanup.
static iree_status_t loom_error_preserve_borrows(loom_rewriter_t* rewriter,
                                                 const loom_op_t* scope,
                                                 loom_op_t* yield) {
  loom_module_t* module = rewriter->module;
  for (uint16_t i = 0; i < scope->result_count; ++i) {
    const loom_value_id_t source_id = loom_op_const_operands(yield)[i];
    const loom_type_t type = loom_module_value_type(module, source_id);
    if (!loom_type_is_reference(type) ||
        loom_type_reference_ownership(type) !=
            LOOM_REFERENCE_OWNERSHIP_BORROWED) {
      continue;
    }
    const loom_value_t* source = loom_module_value(module, source_id);
    const loom_value_t* result =
        loom_module_value(module, loom_op_const_results(scope)[i]);
    if (loom_value_has_single_use(source) || loom_value_has_no_uses(result) ||
        (!loom_value_ownership_use_count(source) &&
         !loom_value_ownership_use_count(result))) {
      continue;
    }
    loom_builder_set_before(&rewriter->builder, yield);
    loom_op_t* duplicate = NULL;
    IREE_RETURN_IF_ERROR(loom_ref_duplicate_build(&rewriter->builder,
                                                  &source_id, 1, &type, 1,
                                                  yield->location, &duplicate));
    IREE_RETURN_IF_ERROR(loom_rewriter_set_operand(
        rewriter, yield, i, loom_op_const_results(duplicate)[0]));
  }
  return iree_ok_status();
}

static iree_status_t loom_simplify_error_scope(
    loom_rewriter_t* rewriter, const loom_error_scope_t* scope) {
  loom_op_t* op = scope->op;
  loom_region_t* handler = loom_scf_try_handler(op);
  loom_region_t* cleanup = loom_scf_try_cleanup(op);
  loom_op_t* body_end = loom_region_entry_block(loom_scf_try_body(op))->last_op;
  loom_op_t* cleanup_end =
      cleanup ? loom_region_entry_block(cleanup)->last_op : NULL;
  const bool needs_handler =
      handler && scope->body.witness && !loom_error_handler_forwards(handler);
  const bool needs_cleanup =
      cleanup_end && (cleanup_end->prev_op || !loom_scf_yield_isa(cleanup_end));

  // A nonempty finally can follow the body only if every nonterminal path
  // reaches its yield. An early return would skip cleanup, and a pending
  // raise must survive any second raise from cleanup.
  const bool can_sequence =
      !needs_cleanup || (!scope->body.witness && !scope->body_returns &&
                         loom_scf_yield_isa(cleanup_end));
  if (!needs_handler && can_sequence && loom_scf_yield_isa(body_end)) {
    IREE_RETURN_IF_ERROR(loom_error_preserve_borrows(rewriter, op, body_end));
    IREE_RETURN_IF_ERROR(
        loom_rewriter_move_block_prefix_before(rewriter, body_end, op));
    if (needs_cleanup) {
      IREE_RETURN_IF_ERROR(
          loom_rewriter_move_block_prefix_before(rewriter, cleanup_end, op));
    }
    return loom_rewriter_replace_all_uses_and_erase(
        rewriter, op, loom_op_const_operands(body_end), op->result_count);
  }

  // A surviving try must keep at least one clause. SSA visibility makes
  // each removed region closed with respect to arguments and result uses.
  if (handler && cleanup) {
    if (!needs_handler) {
      loom_op_erase_closed_region(rewriter->module, op,
                                  loom_scf_try_handler_REGION_INDEX);
      rewriter->flags |= LOOM_REWRITER_FLAG_CHANGED;
    } else if (!needs_cleanup) {
      loom_op_erase_closed_region(rewriter->module, op,
                                  loom_scf_try_cleanup_REGION_INDEX);
      rewriter->flags |= LOOM_REWRITER_FLAG_CHANGED;
    }
  }
  return iree_ok_status();
}

iree_status_t loom_simplify_errors_run(loom_pass_t* pass,
                                       loom_module_t* module) {
  if (!module->may_have_ordered_regions) {
    return iree_ok_status();
  }
  loom_error_flow_t flow;
  IREE_RETURN_IF_ERROR(
      loom_error_flow_build(module, NULL, 0, pass->arena, &flow));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, pass->arena);
  // Each rewrite preserves escaping raises and reachable returns. Visit
  // children first so parent facts stay valid even when a whole clause dies.
  iree_status_t status = iree_ok_status();
  for (loom_error_scope_t* scope = flow.scopes;
       scope && iree_status_is_ok(status); scope = scope->previous) {
    status = loom_simplify_error_scope(&rewriter, scope);
  }
  if (rewriter.flags & LOOM_REWRITER_FLAG_CHANGED) {
    loom_pass_mark_changed(pass);
  }
  loom_rewriter_deinitialize(&rewriter);
  return status;
}

static const loom_pass_info_t loom_lower_error_codes_info = {
    .name = IREE_SVL("lower-error-codes"),
    .description = IREE_SVL("Represent portable errors as i32 codes."),
    .kind = LOOM_PASS_MODULE,
};

const loom_pass_info_t* loom_lower_error_codes_pass_info(void) {
  return &loom_lower_error_codes_info;
}

static bool loom_error_keeps_representation(const loom_module_t* module,
                                            const bool* selected,
                                            const loom_op_t* op) {
  const loom_func_like_t function = loom_func_like_const_cast(module, op);
  return loom_func_like_isa(function) &&
         (loom_func_like_repr_contract(function) != LOOM_STRING_ID_INVALID ||
          (selected && !selected[loom_func_like_callee(function).symbol_id]));
}

typedef struct loom_error_exit_check_t {
  // Callable versions selected for numeric projection, or NULL for all.
  const bool* selected;
  // Non-NULL for numeric projection, which also checks callable contracts.
  const loom_module_t* numeric_module;
  // First operation whose outcome cannot be represented by this pass.
  const loom_op_t* unsupported;
} loom_error_exit_check_t;

static iree_status_t loom_find_exceptional_exit(
    void* user_data, loom_op_t* op, const loom_walk_context_t* context,
    loom_walk_result_t* out_result) {
  loom_error_exit_check_t* check = user_data;
  bool requires_raise_abi = false;
  if (check->numeric_module) {
    if (context->depth == 0 &&
        loom_error_keeps_representation(check->numeric_module, check->selected,
                                        op)) {
      *out_result = LOOM_WALK_SKIP;
      return iree_ok_status();
    }
    const loom_func_like_t function =
        loom_func_like_cast(check->numeric_module, op);
    requires_raise_abi =
        loom_error_poison_isa(op) || loom_error_require_isa(op) ||
        (loom_func_like_isa(function) &&
         (loom_func_like_declares_throws(function) ||
          loom_func_like_raised_result(function) != UINT16_MAX));
  }
  if (requires_raise_abi || loom_scf_try_isa(op) || loom_scf_throw_isa(op)) {
    check->unsupported = op;
    *out_result = LOOM_WALK_ABORT;
  } else {
    *out_result =
        check->numeric_module || loom_op_regions_have_observable_effects(op)
            ? LOOM_WALK_CONTINUE
            : LOOM_WALK_SKIP;
  }
  return iree_ok_status();
}

bool loom_module_contains_error_type(const loom_module_t* module) {
  return loom_module_lookup_topological_type_id(module, loom_type_error(), NULL,
                                                0) != LOOM_TYPE_ID_INVALID;
}

iree_status_t loom_diagnose_exceptional_exit(loom_pass_t* pass,
                                             const loom_module_t* module,
                                             const loom_op_t* exit) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_op_name(module, exit)),
      loom_param_string(pass->info->name),
  };
  loom_diagnostic_emission_t emission = {
      .op = exit,
      .error = LOOM_ERR_LOWERING_076,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params),
  };
  return iree_diagnostic_emit(pass->diagnostic_emitter, &emission);
}

static iree_status_t loom_check_error_exits(loom_pass_t* pass,
                                            loom_module_t* module,
                                            loom_region_t* region, bool numeric,
                                            const bool* selected) {
  loom_error_exit_check_t check = {.numeric_module = numeric ? module : NULL,
                                   .selected = selected};
  loom_walk_result_t walk_result;
  IREE_RETURN_IF_ERROR(loom_walk_region(
      module, region, LOOM_WALK_PRE_ORDER,
      (loom_walk_callback_t){loom_find_exceptional_exit, &check},
      &walk_result));
  return check.unsupported
             ? loom_diagnose_exceptional_exit(pass, module, check.unsupported)
             : iree_ok_status();
}

iree_status_t loom_require_normal_exits(loom_pass_t* pass,
                                        loom_module_t* module,
                                        loom_region_t* region) {
  // A throw consumes an error. A try/finally may contain no error value.
  if (!loom_region_has_observable_effects(region) ||
      (!module->may_have_ordered_regions &&
       !loom_module_contains_error_type(module))) {
    return iree_ok_status();
  }
  return loom_check_error_exits(pass, module, region, /*numeric=*/false, NULL);
}

static iree_status_t loom_lower_error_code_types(loom_rewriter_t* rewriter,
                                                 const loom_value_id_t* values,
                                                 uint16_t count) {
  for (uint16_t i = 0; i < count; ++i) {
    if (values[i] != LOOM_VALUE_ID_INVALID &&
        loom_type_is_error(
            loom_module_value_type(rewriter->module, values[i]))) {
      IREE_RETURN_IF_ERROR(loom_rewriter_set_value_type(
          rewriter, values[i], loom_type_scalar(LOOM_SCALAR_TYPE_I32)));
    }
  }
  return iree_ok_status();
}

typedef struct loom_error_projection_t {
  // Updates the scalar operations and signature types in place.
  loom_rewriter_t* rewriter;
  // Callable versions selected for numeric projection, or NULL for all.
  const bool* selected;
} loom_error_projection_t;

static iree_status_t loom_lower_error_code_op(
    void* user_data, loom_op_t* op, const loom_walk_context_t* context,
    loom_walk_result_t* out_result) {
  *out_result = LOOM_WALK_CONTINUE;
  const loom_error_projection_t* projection = user_data;
  loom_rewriter_t* rewriter = projection->rewriter;
  if (context->depth == 0 && loom_error_keeps_representation(
                                 rewriter->module, projection->selected, op)) {
    *out_result = LOOM_WALK_SKIP;
    return iree_ok_status();
  }
  // Declarations own their arguments as operands. An operand can also
  // precede its definition in physical CFG block order. Convert on first
  // contact so every replacement is already well typed.
  if (op == context->block->first_op) {
    IREE_RETURN_IF_ERROR(loom_lower_error_code_types(
        rewriter, context->block->arg_ids, context->block->arg_count));
  }
  IREE_RETURN_IF_ERROR(loom_lower_error_code_types(
      rewriter, loom_op_const_operands(op), op->operand_count));
  IREE_RETURN_IF_ERROR(loom_lower_error_code_types(
      rewriter, loom_op_const_results(op), op->result_count));

  int32_t code = 0;
  switch (op->kind) {
    case LOOM_OP_ERROR_CODE: {
      const loom_value_id_t cause = loom_error_code_cause(op);
      return loom_rewriter_replace_all_uses_and_erase(rewriter, op, &cause, 1);
    }
    case LOOM_OP_ERROR_CONSTANT:
      code = loom_error_constant_code(op);
      break;
    case LOOM_OP_ERROR_NONE:
    case LOOM_OP_ERROR_COMPARE_NONE:
    case LOOM_OP_ERROR_JOIN:
      break;
    default:
      return iree_ok_status();
  }

  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  const loom_type_t type = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_op_t* literal = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
      &rewriter->builder, loom_attr_i64(code), type, op->location, &literal));
  loom_value_id_t result = loom_scalar_constant_result(literal);
  if (loom_error_compare_none_isa(op)) {
    loom_op_t* empty = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_cmpi_build(
        &rewriter->builder, LOOM_SCALAR_CMPI_PREDICATE_EQ,
        loom_error_compare_none_cause(op), result, op->location, &empty));
    result = loom_scalar_cmpi_result(empty);
  } else if (loom_error_join_isa(op)) {
    const loom_value_id_t first = loom_error_join_first(op);
    const loom_value_id_t second = loom_error_join_second(op);
    loom_op_t* nonempty = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_cmpi_build(
        &rewriter->builder, LOOM_SCALAR_CMPI_PREDICATE_NE, first, result,
        op->location, &nonempty));
    loom_op_t* selected = NULL;
    IREE_RETURN_IF_ERROR(loom_scf_select_build(
        &rewriter->builder, loom_scalar_cmpi_result(nonempty), first, second,
        type, op->location, &selected));
    result = loom_scf_select_result(selected);
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &result, 1, checkpoint));
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, &result, 1);
}

iree_status_t loom_lower_error_codes_run(loom_pass_t* pass,
                                         loom_module_t* module) {
  return loom_project_error_values(pass, module, NULL);
}

iree_status_t loom_project_error_values(loom_pass_t* pass,
                                        loom_module_t* module,
                                        const bool* selected) {
  // The interner also contains the types of bodyless signature arguments.
  const bool has_error = loom_module_contains_error_type(module);
  if (!has_error && !module->may_have_throws &&
      !module->may_have_ordered_regions) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_simplify_errors_run(pass, module));
  IREE_RETURN_IF_ERROR(loom_check_error_exits(pass, module, module->body,
                                              /*numeric=*/true, selected));
  if (!has_error || loom_pass_has_error_diagnostics(pass)) {
    return iree_ok_status();
  }
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, pass->arena);
  loom_error_projection_t projection = {&rewriter, selected};
  loom_walk_result_t walk_result;
  iree_status_t status = loom_walk_region(
      module, module->body, LOOM_WALK_PRE_ORDER,
      (loom_walk_callback_t){loom_lower_error_code_op, &projection},
      &walk_result);
  if (rewriter.flags & LOOM_REWRITER_FLAG_CHANGED) {
    loom_pass_mark_changed(pass);
  }
  loom_rewriter_deinitialize(&rewriter);
  return status;
}
