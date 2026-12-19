// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/lower/participation.h"

#include "loom/analysis/control_uniformity.h"
#include "loom/codegen/low/lower/context.h"

loom_control_participant_zeros_t loom_low_lower_source_participant_zeros(
    const loom_low_lower_context_t* context, const loom_op_t* source_op) {
  const loom_control_participant_table_t* table =
      context->function_analysis.participant_zeros;
  return table ? loom_control_participant_table_lookup(table,
                                                       source_op->parent_block)
               : 0;
}

static iree_status_t loom_low_lower_participation_initialize(
    loom_low_lower_context_t* context) {
  const loom_control_participation_t* subgroup =
      context->function_analysis.subgroup_participation;
  loom_region_t* body = loom_func_like_body(context->source_function);
  loom_low_lower_participation_t* blocks = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(&context->analysis_arena, body->block_count,
                                sizeof(*blocks), (void**)&blocks));
  loom_block_t* block = NULL;
  loom_region_for_each_block(body, block) {
    loom_low_lower_participation_t* participation =
        &blocks[block->region_index];
    *participation = (loom_low_lower_participation_t){0};
    if (loom_control_participation_is_full(subgroup, block->first_op)) {
      participation->kind = LOOM_LOW_LOWER_PARTICIPATION_FULL;
      continue;
    }
    loom_condition_assumption_t condition;
    if (!loom_control_participation_prove_single_entry(subgroup, block,
                                                       &condition)) {
      continue;
    }
    loom_condition_integer_comparison_t comparison;
    const loom_value_t* selector =
        loom_module_value(context->module, condition.condition);
    if (loom_value_is_block_arg(selector) ||
        !loom_condition_integer_comparison_describe(
            context->module, loom_value_def_op(selector), &comparison)) {
      continue;
    }
    loom_symbolic_expr_context_t* expressions =
        loom_low_lower_context_symbolic_expr_context(context);
    loom_low_lower_participation_condition_t* retained = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate(
        &context->analysis_arena, sizeof(*retained), (void**)&retained));
    *retained = (loom_low_lower_participation_condition_t){
        .comparison = comparison,
        .assumed_truth = condition.assumed_truth,
    };
    IREE_RETURN_IF_ERROR(loom_symbolic_expr_from_value(
        expressions, comparison.lhs, &retained->lhs.expression));
    retained->lhs.projection = loom_symbolic_expr_lookup_projection(
        expressions, &retained->lhs.expression);
    IREE_RETURN_IF_ERROR(loom_symbolic_expr_from_value(
        expressions, comparison.rhs, &retained->rhs.expression));
    retained->rhs.projection = loom_symbolic_expr_lookup_projection(
        expressions, &retained->rhs.expression);
    participation->kind = LOOM_LOW_LOWER_PARTICIPATION_COMPARISON;
    participation->condition = retained;
  }
  context->function_analysis.block_participation = blocks;
  return iree_ok_status();
}

iree_status_t loom_low_lower_source_subgroup_participation(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_participation_t* out_participation) {
  const loom_control_participation_t* subgroup =
      context->function_analysis.subgroup_participation;
  *out_participation = (loom_low_lower_participation_t){0};
  if (!subgroup) {
    return iree_ok_status();
  }
  const loom_block_t* block = source_op->parent_block;
  if (block->parent_region != loom_func_like_body(context->source_function)) {
    if (loom_control_participation_is_full(subgroup, source_op)) {
      out_participation->kind = LOOM_LOW_LOWER_PARTICIPATION_FULL;
    }
    return iree_ok_status();
  }
  // A prior exit changes even a precisely known entry subset.
  if (subgroup->partial_block_count &&
      loom_control_participation_follows_exit(subgroup, source_op)) {
    return iree_ok_status();
  }
  if (!context->function_analysis.block_participation) {
    IREE_RETURN_IF_ERROR(loom_low_lower_participation_initialize(context));
  }
  *out_participation =
      context->function_analysis.block_participation[block->region_index];
  return iree_ok_status();
}
