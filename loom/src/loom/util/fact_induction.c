// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/util/fact_induction.h"

#include <string.h>

#include "loom/analysis/condition_facts.h"
#include "loom/analysis/integer_relation.h"
#include "loom/ir/module.h"
#include "loom/ops/cfg/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/target/facts.h"
#include "loom/util/fact_cfg.h"
#include "loom/util/fact_table.h"

static const loom_op_t* loom_value_fact_induction_defining_op(
    const loom_module_t* module, loom_value_id_t value_id) {
  const loom_value_t* value = loom_module_value(module, value_id);
  return loom_value_is_block_arg(value) ? NULL : loom_value_def_op(value);
}

static bool loom_value_fact_induction_is_invariant(
    const loom_module_t* module, const loom_cfg_loop_nest_t* loops,
    uint16_t loop_index, loom_value_id_t value_id) {
  const loom_value_t* value = loom_module_value(module, value_id);
  const loom_block_t* block = NULL;
  if (loom_value_is_block_arg(value)) {
    block = loom_value_def_block(value);
  } else {
    const loom_op_t* op = loom_value_def_op(value);
    if (iree_any_bit_set(op->traits, LOOM_TRAIT_CONSTANT_LIKE)) {
      return true;
    }
    block = op->parent_block;
  }
  return block->parent_region != loops->graph->region ||
         !loom_cfg_loop_nest_contains(loops, loop_index, block->region_index);
}

typedef struct loom_value_fact_induction_guard_t {
  // Header argument controlling the recurrence.
  loom_value_id_t counter;
  // Invariant update operand when the guard observes the next state.
  loom_value_id_t step;
  // Whether the observed next state subtracts |step|.
  bool subtract_step;
  // Whether the guard tests an ordered bound rather than inequality.
  bool ordered;
} loom_value_fact_induction_guard_t;

static bool loom_value_fact_induction_update(const loom_op_t* op,
                                             bool* out_subtract) {
  if (loom_index_add_isa(op) || loom_scalar_addi_isa(op)) {
    *out_subtract = false;
    return true;
  }
  if (loom_index_sub_isa(op) || loom_scalar_subi_isa(op)) {
    *out_subtract = true;
    return true;
  }
  return false;
}

static bool loom_value_fact_induction_guard_match(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_block_t* header, loom_value_id_t candidate,
    loom_value_fact_induction_guard_t* out_guard) {
  const loom_value_id_t identity =
      loom_value_fact_table_query_identity(table, candidate);
  const loom_value_t* value = loom_module_value(module, identity);
  if (loom_value_is_block_arg(value) && loom_value_def_block(value) == header &&
      loom_type_is_scalar(loom_module_value_type(module, identity))) {
    *out_guard = (loom_value_fact_induction_guard_t){
        .counter = identity,
        .step = LOOM_VALUE_ID_INVALID,
    };
    return true;
  }

  const loom_op_t* update =
      loom_value_fact_induction_defining_op(module, identity);
  bool subtract_step = false;
  if (!update || !loom_value_fact_induction_update(update, &subtract_step)) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(update);
  const loom_value_id_t lhs =
      loom_value_fact_table_query_identity(table, operands[0]);
  const loom_value_id_t rhs =
      loom_value_fact_table_query_identity(table, operands[1]);
  loom_value_id_t counter = lhs;
  loom_value_id_t step = operands[1];
  value = loom_module_value(module, counter);
  if ((!loom_value_is_block_arg(value) ||
       loom_value_def_block(value) != header) &&
      !subtract_step) {
    counter = rhs;
    step = operands[0];
    value = loom_module_value(module, counter);
  }
  if (!loom_value_is_block_arg(value) ||
      loom_value_def_block(value) != header ||
      !loom_type_is_scalar(loom_module_value_type(module, counter))) {
    return false;
  }
  *out_guard = (loom_value_fact_induction_guard_t){
      .counter = counter,
      .step = step,
      .subtract_step = subtract_step,
  };
  return true;
}

static bool loom_value_fact_induction_relation(
    const loom_module_t* module, const loom_op_t* compare,
    loom_condition_integer_comparison_t* out_comparison,
    loom_symbolic_integer_relation_t* out_relation, bool* out_unsigned_order) {
  return loom_condition_integer_comparison_describe(module, compare,
                                                    out_comparison) &&
         loom_condition_integer_comparison_relation(
             out_comparison, out_relation, out_unsigned_order);
}

static bool loom_value_fact_induction_comparison(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_op_t* compare, const loom_block_t* header, bool continue_on_true,
    loom_value_fact_induction_guard_t* out_guard, loom_value_id_t* out_bound,
    loom_loop_bound_flags_t* out_flags) {
  loom_condition_integer_comparison_t comparison;
  loom_symbolic_integer_relation_t relation;
  bool unsigned_order;
  if (!loom_value_fact_induction_relation(module, compare, &comparison,
                                          &relation, &unsigned_order)) {
    return false;
  }
  if (!continue_on_true) {
    relation = loom_symbolic_integer_relation_invert(relation);
  }
  loom_loop_bound_flags_t bound_flags =
      unsigned_order ? LOOM_LOOP_BOUND_NONE : LOOM_LOOP_BOUND_SIGNED;
  switch (relation) {
    case LOOM_SYMBOLIC_INTEGER_RELATION_NE:
    case LOOM_SYMBOLIC_INTEGER_RELATION_LT:
      break;
    case LOOM_SYMBOLIC_INTEGER_RELATION_LE:
      bound_flags |= LOOM_LOOP_BOUND_INCLUSIVE;
      break;
    case LOOM_SYMBOLIC_INTEGER_RELATION_GT:
      bound_flags |= LOOM_LOOP_BOUND_DESCENDING;
      break;
    case LOOM_SYMBOLIC_INTEGER_RELATION_GE:
      bound_flags |= LOOM_LOOP_BOUND_DESCENDING | LOOM_LOOP_BOUND_INCLUSIVE;
      break;
    default:
      return false;
  }
  loom_value_fact_induction_guard_t guard;
  loom_value_id_t bound = comparison.rhs;
  if (!loom_value_fact_induction_guard_match(table, module, header,
                                             comparison.lhs, &guard)) {
    if (!loom_value_fact_induction_guard_match(table, module, header,
                                               comparison.rhs, &guard)) {
      return false;
    }
    bound = comparison.lhs;
    bound_flags ^= LOOM_LOOP_BOUND_DESCENDING;
  }
  guard.ordered = relation != LOOM_SYMBOLIC_INTEGER_RELATION_NE;
  *out_guard = guard;
  *out_bound = bound;
  *out_flags = bound_flags;
  return true;
}

static bool loom_value_fact_induction_steps_equal(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    loom_value_id_t lhs, bool lhs_subtract, loom_value_id_t rhs,
    bool rhs_subtract) {
  if (lhs_subtract != rhs_subtract) {
    return false;
  }
  if (loom_value_fact_table_query_identity(table, lhs) ==
      loom_value_fact_table_query_identity(table, rhs)) {
    return true;
  }
  // Retained equations may outlive current numeric facts. Only immutable
  // literals can prove equality between distinct SSA inputs.
  const loom_value_fact_recurrence_operand_t lhs_operand =
      loom_value_fact_recurrence_operand_make(table, module, lhs);
  const loom_value_fact_recurrence_operand_t rhs_operand =
      loom_value_fact_recurrence_operand_make(table, module, rhs);
  return lhs_operand.is_literal && rhs_operand.is_literal &&
         lhs_operand.literal == rhs_operand.literal;
}

// The CFG refers to the header argument directly. In a structured loop the
// condition may forward that argument in any position of the body tuple.
static bool loom_value_fact_induction_carries(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_recurrence_scope_t* scope, loom_value_id_t operand,
    loom_value_id_t counter) {
  operand = loom_value_fact_table_query_identity(table, operand);
  if (!scope->forwarding_block) {
    return operand == counter;
  }
  const loom_value_t* value = loom_module_value(module, operand);
  return loom_value_is_block_arg(value) &&
         loom_value_def_block(value) == scope->forwarding_block &&
         loom_value_fact_table_query_identity(
             table,
             scope->forwarding_values.values[loom_value_def_index(value)]) ==
             counter;
}

// Returns the other input of a binary update rooted at the carried value.
static loom_value_id_t loom_value_fact_induction_other_operand(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_recurrence_scope_t* scope, const loom_op_t* update,
    loom_value_id_t counter) {
  const loom_value_id_t* operands = loom_op_const_operands(update);
  if (loom_value_fact_induction_carries(table, module, scope, operands[0],
                                        counter)) {
    return operands[1];
  }
  if (iree_any_bit_set(update->traits, LOOM_TRAIT_COMMUTATIVE) &&
      loom_value_fact_induction_carries(table, module, scope, operands[1],
                                        counter)) {
    return operands[0];
  }
  return LOOM_VALUE_ID_INVALID;
}

// Both inputs to the AND must come from the same carried mask. Numeric facts
// from the first visit cannot prove that an operand is one on every backedge.
static bool loom_value_fact_induction_clears_bit(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_recurrence_scope_t* scope, const loom_op_t* update,
    loom_value_id_t counter) {
  const loom_value_id_t below = loom_value_fact_induction_other_operand(
      table, module, scope, update, counter);
  if (below == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  const loom_op_t* decrement = loom_value_fact_induction_defining_op(
      module, loom_value_fact_table_query_identity(table, below));
  bool subtract;
  if (!decrement || !loom_value_fact_induction_update(decrement, &subtract)) {
    return false;
  }
  const loom_value_id_t amount = loom_value_fact_induction_other_operand(
      table, module, scope, decrement, counter);
  const loom_value_fact_recurrence_operand_t step =
      loom_value_fact_recurrence_operand_make(table, module, amount);
  return step.is_literal && step.literal == (subtract ? 1 : -1);
}

// CFG and structured loops use the same normalized guard and backedge
// equations. Their owners supply the two boundary tuples and capture scope.
static loom_value_fact_induction_t loom_value_fact_induction_match(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_recurrence_scope_t* scope, const loom_block_t* header,
    const loom_value_id_t* initial, const loom_value_id_t* backedge,
    loom_value_id_t condition, const loom_op_t* compare, bool continue_on_true,
    loom_value_fact_induction_flags_t flags) {
  const loom_value_fact_induction_t unknown = {.value = LOOM_VALUE_ID_INVALID};
  loom_value_fact_induction_guard_t guard;
  loom_value_id_t bound;
  loom_loop_bound_flags_t bound_flags;
  if (!compare) {
    // For a one-bit mask x != 0 becomes x and x & (x - 1) becomes
    // false. The backedge itself must supply the immutable zero.
    const loom_value_t* predicate = loom_module_value(module, condition);
    if (!continue_on_true || !loom_value_is_block_arg(predicate) ||
        loom_value_def_block(predicate) != header) {
      return unknown;
    }
    guard = (loom_value_fact_induction_guard_t){.counter = condition,
                                                .step = LOOM_VALUE_ID_INVALID};
    bound = backedge[loom_value_def_index(predicate)];
    bound_flags = LOOM_LOOP_BOUND_NONE;
  } else if (!loom_value_fact_induction_comparison(
                 table, module, compare, header, continue_on_true, &guard,
                 &bound, &bound_flags)) {
    return unknown;
  }
  const loom_value_id_t counter = guard.counter;
  const uint16_t slot =
      loom_value_def_index(loom_module_value(module, counter));
  if ((!scope->forwarding_block &&
       !scope->is_invariant(
           scope->user_data,
           loom_value_fact_table_query_identity(table, initial[slot]))) ||
      !scope->is_invariant(
          scope->user_data,
          loom_value_fact_table_query_identity(table, bound)) ||
      (guard.step != LOOM_VALUE_ID_INVALID &&
       !scope->is_invariant(
           scope->user_data,
           loom_value_fact_table_query_identity(table, guard.step)))) {
    return unknown;
  }
  loom_value_fact_induction_t induction = {
      .value = counter,
      .next_value = backedge[slot],
      .initial_value =
          loom_value_fact_recurrence_operand_make(table, module, initial[slot]),
      .bound = loom_value_fact_recurrence_operand_make(table, module, bound),
      .step = {.value = LOOM_VALUE_ID_INVALID},
      .bound_flags = bound_flags,
      .flags = flags,
  };
  if (!compare) {
    induction.update = LOOM_VALUE_FACT_INDUCTION_UPDATE_CLEAR_LOWEST_BIT;
    return induction.bound.is_literal && induction.bound.literal == 0
               ? induction
               : unknown;
  }
  const loom_value_id_t next =
      loom_value_fact_table_query_identity(table, induction.next_value);
  const loom_op_t* update = loom_value_fact_induction_defining_op(module, next);
  bool subtract_step = false;
  if (!update || !loom_value_fact_induction_update(update, &subtract_step)) {
    // "x != 0" and unsigned "x > 0" have the same continuation domain.
    const bool nonzero =
        guard.step == LOOM_VALUE_ID_INVALID && induction.bound.is_literal &&
        induction.bound.literal == 0 &&
        (!guard.ordered || bound_flags == LOOM_LOOP_BOUND_DESCENDING);
    if (update && nonzero) {
      const loom_value_id_t* operands = loom_op_const_operands(update);
      if ((loom_index_shrui_isa(update) || loom_scalar_shrui_isa(update)) &&
          loom_value_fact_induction_carries(table, module, scope, operands[0],
                                            counter) &&
          scope->is_invariant(
              scope->user_data,
              loom_value_fact_table_query_identity(table, operands[1]))) {
        induction.step =
            loom_value_fact_recurrence_operand_make(table, module, operands[1]);
        induction.bound_flags = LOOM_LOOP_BOUND_NONE;
        induction.update = LOOM_VALUE_FACT_INDUCTION_UPDATE_SHRUI_TO_ZERO;
        return induction;
      }
      if ((loom_index_andi_isa(update) || loom_scalar_andi_isa(update)) &&
          loom_value_fact_induction_clears_bit(table, module, scope, update,
                                               counter)) {
        induction.bound_flags = LOOM_LOOP_BOUND_NONE;
        induction.update = LOOM_VALUE_FACT_INDUCTION_UPDATE_CLEAR_LOWEST_BIT;
        return induction;
      }
    }
    // A false ordered guard can still prove zero trips after a dead increment
    // folds away. A next-state guard needs the matching backedge update.
    return guard.ordered && guard.step == LOOM_VALUE_ID_INVALID ? induction
                                                                : unknown;
  }
  if (!guard.ordered) {
    return unknown;
  }

  const loom_value_id_t step = loom_value_fact_induction_other_operand(
      table, module, scope, update, counter);
  if (step == LOOM_VALUE_ID_INVALID ||
      !scope->is_invariant(scope->user_data,
                           loom_value_fact_table_query_identity(table, step))) {
    return guard.step == LOOM_VALUE_ID_INVALID ? induction : unknown;
  }
  if (guard.step != LOOM_VALUE_ID_INVALID &&
      !loom_value_fact_induction_steps_equal(table, module, guard.step,
                                             guard.subtract_step, step,
                                             subtract_step)) {
    return unknown;
  }
  induction.step = loom_value_fact_recurrence_operand_make(table, module, step);
  if (subtract_step) {
    induction.flags |= LOOM_VALUE_FACT_INDUCTION_SUBTRACT_STEP;
  }
  if (guard.step != LOOM_VALUE_ID_INVALID) {
    induction.flags |= LOOM_VALUE_FACT_INDUCTION_GUARD_USES_NEXT;
  }
  return induction;
}

typedef struct loom_value_fact_cfg_loop_scope_t {
  // Module defining the queried values.
  const loom_module_t* module;
  // Natural-loop membership established by the CFG owner.
  const loom_cfg_loop_nest_t* loops;
  // Loop whose captures are invariant.
  uint16_t loop_index;
} loom_value_fact_cfg_loop_scope_t;

static bool loom_value_fact_cfg_loop_scope_is_invariant(void* user_data,
                                                        loom_value_id_t value) {
  const loom_value_fact_cfg_loop_scope_t* scope = user_data;
  return loom_value_fact_induction_is_invariant(scope->module, scope->loops,
                                                scope->loop_index, value);
}

static loom_value_fact_induction_t loom_value_fact_induction_recognize(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_cfg_loop_nest_t* loops, uint16_t loop_index) {
  const loom_value_fact_induction_t unknown = {
      .value = LOOM_VALUE_ID_INVALID,
  };
  const loom_cfg_natural_loop_t* loop = &loops->loops[loop_index];
  if (loop->entries.count != 1 || loop->backedges.count != 1) {
    return unknown;
  }
  const loom_cfg_graph_t* graph = loops->graph;
  const loom_block_t* header = graph->blocks[loop->header_index].block;
  const loom_op_t* terminator = header->last_op;
  if (!loom_cfg_cond_br_isa(terminator)) {
    return unknown;
  }
  const bool continue_on_true = loom_cfg_loop_nest_contains(
      loops, loop_index, loom_cfg_cond_br_true_dest(terminator)->region_index);
  const bool continue_on_false = loom_cfg_loop_nest_contains(
      loops, loop_index, loom_cfg_cond_br_false_dest(terminator)->region_index);
  if (continue_on_true == continue_on_false) {
    return unknown;
  }
  const loom_value_id_t condition = loom_value_fact_table_query_identity(
      table, loom_cfg_cond_br_condition(terminator));
  const loom_op_t* compare =
      loom_value_fact_induction_defining_op(module, condition);
  int64_t condition_value = 0;
  if (compare && iree_any_bit_set(compare->traits, LOOM_TRAIT_CONSTANT_LIKE) &&
      loom_value_facts_as_exact_i64(
          loom_value_fact_table_lookup(table, condition), &condition_value) &&
      ((condition_value != 0) != continue_on_true)) {
    return (loom_value_fact_induction_t){
        .value = LOOM_VALUE_ID_INVALID,
        .flags = LOOM_VALUE_FACT_INDUCTION_EXITS_AT_HEADER,
    };
  }
  const loom_cfg_edge_info_t* entry = &graph->edges[loop->entries.unique_index];
  const loom_cfg_edge_info_t* backedge =
      &graph->edges[loop->backedges.unique_index];
  const loom_op_t* entry_branch =
      graph->blocks[entry->source_block_index].block->last_op;
  const loom_op_t* backedge_branch =
      graph->blocks[backedge->source_block_index].block->last_op;
  if (!loom_cfg_br_isa(entry_branch) || !loom_cfg_br_isa(backedge_branch)) {
    return unknown;
  }
  loom_value_fact_cfg_loop_scope_t owner = {
      .module = module, .loops = loops, .loop_index = loop_index};
  const loom_value_fact_recurrence_scope_t scope = {
      .user_data = &owner,
      .is_invariant = loom_value_fact_cfg_loop_scope_is_invariant,
  };
  return loom_value_fact_induction_match(
      table, module, &scope, header, loom_cfg_br_args(entry_branch).values,
      loom_cfg_br_args(backedge_branch).values, condition, compare,
      continue_on_true,
      loop->exits.count > 1 ? LOOM_VALUE_FACT_INDUCTION_MAY_EXIT_EARLY
                            : LOOM_VALUE_FACT_INDUCTION_NONE);
}

// A value visible at this single-block boundary is either a local definition
// or a dominating capture. Literal constants remain invariant inside a region.
static bool loom_value_fact_loop_is_invariant(const loom_module_t* module,
                                              loom_loop_like_t loop,
                                              loom_value_id_t value_id) {
  const loom_value_t* value = loom_module_value(module, value_id);
  const loom_block_t* block = NULL;
  if (loom_value_is_block_arg(value)) {
    block = loom_value_def_block(value);
  } else {
    const loom_op_t* op = loom_value_def_op(value);
    if (iree_any_bit_set(op->traits, LOOM_TRAIT_CONSTANT_LIKE)) {
      return true;
    }
    block = op->parent_block;
  }
  return block->parent_region != loom_loop_like_condition_region(loop) &&
         block->parent_region != loom_loop_like_body(loop);
}

typedef struct loom_value_fact_loop_scope_t {
  // Module defining the queried values.
  const loom_module_t* module;
  // Structured loop whose captures are invariant.
  loom_loop_like_t loop;
} loom_value_fact_loop_scope_t;

static bool loom_value_fact_loop_scope_is_invariant(void* user_data,
                                                    loom_value_id_t value) {
  const loom_value_fact_loop_scope_t* scope = user_data;
  return loom_value_fact_loop_is_invariant(scope->module, scope->loop, value);
}

static loom_value_fact_recurrence_scope_t loom_value_fact_loop_scope(
    loom_value_fact_loop_scope_t* owner, loom_loop_like_exits_t exits) {
  const loom_block_t* body = exits.yield->parent_block;
  return (loom_value_fact_recurrence_scope_t){
      .user_data = owner,
      .is_invariant = loom_value_fact_loop_scope_is_invariant,
      .forwarding_block = exits.condition ? body : NULL,
      .forwarding_values =
          exits.condition
              ? (loom_value_slice_t){loom_op_operands(exits.condition) + 1,
                                     body->arg_count}
              : (loom_value_slice_t){0},
  };
}

loom_value_fact_induction_t loom_value_fact_condition_loop_induction(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    loom_loop_like_t loop, loom_loop_like_exits_t exits, loom_value_id_t guard,
    bool guard_truth) {
  const loom_value_fact_induction_t unknown = {
      .value = LOOM_VALUE_ID_INVALID,
  };
  const loom_op_t* condition = exits.condition;
  const loom_op_t* yield = exits.yield;
  const loom_block_t* before = condition->parent_block;
  const loom_value_slice_t initial = loom_loop_like_iter_args(loop);
  const loom_value_id_t selector = loom_value_fact_table_query_identity(
      table, loom_op_const_operands(condition)[0]);
  const loom_op_t* compare =
      loom_value_fact_induction_defining_op(module, guard);
  int64_t condition_value = 0;
  if (compare && iree_any_bit_set(compare->traits, LOOM_TRAIT_CONSTANT_LIKE) &&
      loom_value_facts_as_exact_i64(loom_value_fact_table_lookup(table, guard),
                                    &condition_value) &&
      ((condition_value != 0) != guard_truth)) {
    return (loom_value_fact_induction_t){
        .value = LOOM_VALUE_ID_INVALID,
        .flags = LOOM_VALUE_FACT_INDUCTION_EXITS_AT_HEADER,
    };
  }
  if (compare && compare->parent_block != before) {
    return unknown;
  }
  loom_value_fact_loop_scope_t owner = {.module = module, .loop = loop};
  const loom_value_fact_recurrence_scope_t scope =
      loom_value_fact_loop_scope(&owner, exits);
  return loom_value_fact_induction_match(
      table, module, &scope, before, initial.values,
      loom_op_const_operands(yield), guard, compare, guard_truth,
      guard != selector || !guard_truth
          ? LOOM_VALUE_FACT_INDUCTION_MAY_EXIT_EARLY
          : LOOM_VALUE_FACT_INDUCTION_NONE);
}

iree_status_t loom_value_fact_loop_build_recurrences(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    loom_loop_like_t loop, loom_loop_like_exits_t exits,
    iree_arena_allocator_t* arena, loom_value_fact_recurrence_set_t* out_set) {
  *out_set = (loom_value_fact_recurrence_set_t){0};
  loom_op_t* yield = exits.yield;
  loom_op_t* condition = exits.condition;
  const loom_block_t* body = yield->parent_block;
  const loom_block_t* header = condition ? condition->parent_block : body;
  const loom_value_slice_t initial = loom_loop_like_iter_args(loop);
  loom_value_fact_loop_scope_t owner = {.module = module, .loop = loop};
  const loom_value_fact_recurrence_scope_t scope =
      loom_value_fact_loop_scope(&owner, exits);
  const uint16_t argument_offset =
      loop.vtable->iv_block_arg_index == LOOM_BLOCK_ARG_INDEX_NONE
          ? 0
          : (uint16_t)loop.vtable->iv_block_arg_index + 1;
  return loom_value_fact_recurrence_set_build(
      table, module, header, argument_offset, initial,
      (loom_value_slice_t){loom_op_operands(yield), initial.count}, &scope,
      arena, out_set);
}

iree_status_t loom_value_fact_cfg_build_recurrences(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_cfg_region_t* region, uint16_t block_index,
    iree_arena_allocator_t* arena) {
  const uint16_t loop_index =
      loom_cfg_loop_nest_innermost(&region->loops, block_index);
  if (loop_index == LOOM_CFG_LOOP_NEST_NONE ||
      region->loops.loops[loop_index].header_index != block_index) {
    return iree_ok_status();
  }
  loom_value_fact_recurrence_set_t* set = &region->recurrences[loop_index];
  *set = (loom_value_fact_recurrence_set_t){0};
  region->inductions[loop_index] = loom_value_fact_induction_recognize(
      table, module, &region->loops, loop_index);
  if (region->inductions[loop_index].value == LOOM_VALUE_ID_INVALID) {
    return iree_ok_status();
  }
  const loom_cfg_natural_loop_t* loop = &region->loops.loops[loop_index];
  const loom_cfg_edge_info_t* entry =
      &region->graph.edges[loop->entries.unique_index];
  const loom_cfg_edge_info_t* backedge =
      &region->graph.edges[loop->backedges.unique_index];
  loom_value_fact_cfg_loop_scope_t owner = {
      .module = module,
      .loops = &region->loops,
      .loop_index = loop_index,
  };
  const loom_value_fact_recurrence_scope_t scope = {
      .user_data = &owner,
      .is_invariant = loom_value_fact_cfg_loop_scope_is_invariant,
  };
  return loom_value_fact_recurrence_set_build(
      table, module, region->graph.blocks[block_index].block, 0,
      loom_cfg_br_args(
          region->graph.blocks[entry->source_block_index].block->last_op),
      loom_cfg_br_args(
          region->graph.blocks[backedge->source_block_index].block->last_op),
      &scope, arena, set);
}

void loom_value_fact_cfg_update_induction(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_cfg_region_t* region, uint16_t block_index) {
  const uint16_t loop_index =
      loom_cfg_loop_nest_innermost(&region->loops, block_index);
  if (loop_index == LOOM_CFG_LOOP_NEST_NONE ||
      region->loops.loops[loop_index].header_index != block_index) {
    return;
  }
  region->inductions[loop_index] = loom_value_fact_induction_recognize(
      table, module, &region->loops, loop_index);
}

loom_value_facts_t loom_value_fact_induction_step_facts(
    const loom_value_fact_table_t* table,
    const loom_value_fact_induction_t* induction) {
  loom_value_facts_t step =
      loom_value_fact_recurrence_operand_facts(table, induction->step);
  if (iree_any_bit_set(induction->flags,
                       LOOM_VALUE_FACT_INDUCTION_SUBTRACT_STEP)) {
    // Exact deltas describe raw carrier addition. The minimum i64 value is
    // its own modular negation; negating a range instead requires a complete
    // mathematical interval and uses the ordinary overflow semantics.
    if (loom_value_facts_is_exact(step)) {
      step = loom_value_facts_exact_i64(
          step.range_lo == INT64_MIN ? INT64_MIN : -step.range_lo);
    } else {
      loom_value_facts_negi(&step, &step);
    }
  }
  return step;
}

static uint8_t loom_value_fact_induction_bitwidth(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_induction_t* induction) {
  const loom_scalar_type_t scalar_type =
      loom_type_element_type(loom_module_value_type(module, induction->value));
  if (scalar_type != LOOM_SCALAR_TYPE_INDEX &&
      scalar_type != LOOM_SCALAR_TYPE_OFFSET) {
    return (uint8_t)loom_scalar_type_bitwidth(scalar_type);
  }
  const loom_value_t* induction_value =
      loom_module_value(module, induction->value);
  const loom_target_facts_t* target_facts =
      loom_value_fact_table_block_target_facts(
          table, loom_value_def_block(induction_value));
  const loom_target_snapshot_t* target =
      target_facts ? &target_facts->storage.snapshot : NULL;
  if (induction->update != LOOM_VALUE_FACT_INDUCTION_UPDATE_ADDITIVE &&
      (!target || loom_target_snapshot_maximum_index_bitwidth(target) !=
                      target->index_bitwidth)) {
    // Logical bit operations can see a wider computed index. Without one
    // selected width the sign extension bits are only potentially present.
    return 0;
  }
  if (!target) {
    return (uint8_t)loom_scalar_type_bitwidth(scalar_type);
  }
  return scalar_type == LOOM_SCALAR_TYPE_INDEX ? target->index_bitwidth
                                               : target->offset_bitwidth;
}

bool loom_value_fact_induction_final_outcome(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_induction_t* induction, loom_value_id_t condition,
    bool* out_truth) {
  if (induction->value == LOOM_VALUE_ID_INVALID ||
      induction->update != LOOM_VALUE_FACT_INDUCTION_UPDATE_ADDITIVE ||
      iree_any_bit_set(induction->flags,
                       LOOM_VALUE_FACT_INDUCTION_GUARD_USES_NEXT)) {
    return false;
  }
  const loom_op_t* compare = loom_value_fact_induction_defining_op(
      module, loom_value_fact_table_query_identity(table, condition));
  loom_condition_integer_comparison_t comparison;
  loom_symbolic_integer_relation_t relation;
  bool unsigned_order;
  if (!compare ||
      !loom_value_fact_induction_relation(module, compare, &comparison,
                                          &relation, &unsigned_order)) {
    return false;
  }
  // The backedge substitutes the next value into the header's test. Strip
  // declared aliases such as an index.assume on just one of the two bounds.
  const loom_value_id_t next =
      loom_value_fact_table_query_identity(table, induction->next_value);
  const loom_value_id_t bound =
      loom_value_fact_table_query_identity(table, induction->bound.value);
  const loom_value_id_t lhs =
      loom_value_fact_table_query_identity(table, comparison.lhs);
  const loom_value_id_t rhs =
      loom_value_fact_table_query_identity(table, comparison.rhs);
  if (lhs == bound && rhs == next) {
    relation = loom_symbolic_integer_relation_swap(relation);
  } else if (lhs != next || rhs != bound) {
    return false;
  }
  const bool header_unsigned =
      !iree_any_bit_set(induction->bound_flags, LOOM_LOOP_BOUND_SIGNED);
  if (unsigned_order != header_unsigned &&
      relation != LOOM_SYMBOLIC_INTEGER_RELATION_EQ &&
      relation != LOOM_SYMBOLIC_INTEGER_RELATION_NE) {
    // Signed and unsigned order agree within one carrier sign partition.
    const uint8_t width =
        loom_value_fact_induction_bitwidth(table, module, induction);
    const loom_value_facts_t values =
        loom_value_fact_table_lookup(table, induction->next_value);
    const loom_value_facts_t bounds =
        loom_value_fact_recurrence_operand_facts(table, induction->bound);
    if (!loom_value_facts_fit_signed_bit_count(values, width) ||
        !loom_value_facts_fit_signed_bit_count(bounds, width) ||
        !((values.range_lo >= 0 && bounds.range_lo >= 0) ||
          (values.range_hi < 0 && bounds.range_hi < 0))) {
      return false;
    }
  }

  // If every continuing state selects one outcome, the other outcome
  // precludes another trip. For example, equality alone proves that a
  // strict header test will fail, but cannot exclude an inclusive guard.
  loom_integer_order_outcome_bits_t continuing =
      iree_any_bit_set(induction->bound_flags, LOOM_LOOP_BOUND_DESCENDING)
          ? LOOM_INTEGER_ORDER_OUTCOME_BIT_GREATER
          : LOOM_INTEGER_ORDER_OUTCOME_BIT_LESS;
  if (iree_any_bit_set(induction->bound_flags, LOOM_LOOP_BOUND_INCLUSIVE)) {
    continuing |= LOOM_INTEGER_ORDER_OUTCOME_BIT_EQUAL;
  }
  bool continuing_truth;
  if (!loom_symbolic_integer_relation_resolve(continuing, relation,
                                              &continuing_truth)) {
    return false;
  }
  *out_truth = !continuing_truth;
  return true;
}

loom_loop_recurrence_facts_t loom_value_fact_induction_facts(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_induction_t* induction) {
  const loom_loop_recurrence_facts_t unknown = {
      .values = loom_value_facts_unknown(),
      .body_values = loom_value_facts_unknown(),
      .exit_value = loom_value_facts_unknown(),
  };
  if (iree_any_bit_set(induction->flags,
                       LOOM_VALUE_FACT_INDUCTION_EXITS_AT_HEADER)) {
    return (loom_loop_recurrence_facts_t){
        .values = loom_value_facts_unknown(),
        .body_values = loom_value_facts_unknown(),
        .exit_value = loom_value_facts_unknown(),
        .trip_count_kind = LOOM_LOOP_TRIP_COUNT_EXACT,
    };
  }
  if (induction->value == LOOM_VALUE_ID_INVALID) {
    return unknown;
  }
  const loom_value_facts_t initial =
      loom_value_fact_recurrence_operand_facts(table, induction->initial_value);
  const uint8_t bitwidth =
      loom_value_fact_induction_bitwidth(table, module, induction);
  loom_loop_recurrence_facts_t result;
  if (induction->update == LOOM_VALUE_FACT_INDUCTION_UPDATE_CLEAR_LOWEST_BIT) {
    result = loom_loop_domain_clear_lowest_bit_facts(bitwidth ? bitwidth : 64,
                                                     initial);
  } else if (induction->update ==
             LOOM_VALUE_FACT_INDUCTION_UPDATE_SHRUI_TO_ZERO) {
    const loom_value_facts_t shift =
        loom_value_fact_recurrence_operand_facts(table, induction->step);
    result = loom_loop_domain_shrui_to_zero_recurrence_facts(
        bitwidth ? bitwidth : 64, initial, shift);
  } else {
    const loom_value_facts_t bound =
        loom_value_fact_recurrence_operand_facts(table, induction->bound);
    const loom_value_facts_t step =
        loom_value_fact_induction_step_facts(table, induction);
    result = iree_any_bit_set(induction->flags,
                              LOOM_VALUE_FACT_INDUCTION_GUARD_USES_NEXT)
                 ? loom_loop_domain_next_guard_recurrence_facts(
                       induction->bound_flags, bitwidth, initial, bound, step)
                 : loom_loop_domain_recurrence_facts(
                       induction->bound_flags, bitwidth, initial, bound, step);
  }
  if (!bitwidth && initial.range_lo < 0 &&
      result.trip_count_kind == LOOM_LOOP_TRIP_COUNT_EXACT) {
    result.trip_count_kind = LOOM_LOOP_TRIP_COUNT_BOUNDED;
  }
  if (iree_any_bit_set(induction->flags,
                       LOOM_VALUE_FACT_INDUCTION_MAY_EXIT_EARLY) &&
      result.trip_count != 0) {
    result.trip_count_kind = LOOM_LOOP_TRIP_COUNT_BOUNDED;
    result.exit_value = result.values;
  }
  return result;
}

iree_status_t loom_value_fact_induction_trip_bounds(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_induction_t* inductions, iree_host_size_t loop_count,
    iree_arena_allocator_t* arena, const uint64_t** out_bounds,
    const bool** out_variable_trips) {
  *out_bounds = NULL;
  *out_variable_trips = NULL;
  if (!loop_count) {
    return iree_ok_status();
  }
  uint64_t* bounds;
  bool* variable_trips = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, loop_count, sizeof(*bounds), (void**)&bounds));
  for (iree_host_size_t i = 0; i < loop_count; ++i) {
    const loom_loop_recurrence_facts_t recurrence =
        loom_value_fact_induction_facts(table, module, &inductions[i]);
    bounds[i] = recurrence.trip_count_kind == LOOM_LOOP_TRIP_COUNT_UNKNOWN
                    ? UINT64_MAX
                    : recurrence.trip_count;
    if (recurrence.trip_count_kind == LOOM_LOOP_TRIP_COUNT_BOUNDED) {
      if (!variable_trips) {
        IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
            arena, loop_count, sizeof(*variable_trips),
            (void**)&variable_trips));
        memset(variable_trips, 0, loop_count * sizeof(*variable_trips));
      }
      variable_trips[i] = true;
    }
  }
  *out_bounds = bounds;
  *out_variable_trips = variable_trips;
  return iree_ok_status();
}
