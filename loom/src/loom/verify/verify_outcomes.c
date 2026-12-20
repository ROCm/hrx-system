// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/error_flow.h"
#include "loom/error/error_catalog.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/callable_effects.h"
#include "loom/ops/cfg/ops.h"
#include "loom/ops/error/ops.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/signature_flags.h"
#include "loom/util/cfg_dominance.h"
#include "loom/verify/verify_diagnostics.h"
#include "loom/verify/verify_state.h"

// Ordinary call results are available on success. A branch or return may
// carry otherwise inactive fields with their cause. Follow just those fields
// through SSA use lists. This proof has no entries in the optimizer's facts.
typedef struct loom_outcome_source_t {
  // Producer of possibly unavailable results.
  const loom_op_t* op;
  // Marked call result, or UINT16_MAX for a poison tuple.
  uint16_t raised;
  // Next producer recorded during structural verification.
  struct loom_outcome_source_t* next;
} loom_outcome_source_t;

typedef struct loom_outcome_cfg_t {
  // Structural verifier's borrowed edges and block indexes.
  loom_cfg_graph_t graph;
  // Structural verifier's borrowed dominator intervals.
  loom_cfg_dominance_t dominance;
  // Other CFGs containing an outcome or testing a captured error.
  struct loom_outcome_cfg_t* next;
} loom_outcome_cfg_t;

iree_status_t loom_verify_record_outcome(loom_verify_state_t* state,
                                         const loom_op_t* op, uint16_t raised) {
  loom_outcome_source_t* source = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(&state->arena, sizeof(*source), (void**)&source));
  *source = (loom_outcome_source_t){
      .op = op, .raised = raised, .next = state->outcomes.sources};
  state->outcomes.sources = source;
  state->region_scope.has_outcomes = true;
  return iree_ok_status();
}

iree_status_t loom_verify_record_outcome_cfg(
    loom_verify_state_t* state, const loom_cfg_graph_t* graph,
    const loom_cfg_dominance_t* dominance) {
  loom_outcome_cfg_t* cfg = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(&state->arena, sizeof(*cfg), (void**)&cfg));
  *cfg = (loom_outcome_cfg_t){
      .graph = *graph, .dominance = *dominance, .next = state->outcomes.cfgs};
  state->outcomes.cfgs = cfg;
  return iree_ok_status();
}

typedef struct loom_outcome_test_t {
  // Region containing the test.
  const loom_outcome_cfg_t* cfg;
  // Dominated success and failure entries, or UINT16_MAX for a bypass.
  uint16_t entry[2];
  // Other tests of the same error value.
  struct loom_outcome_test_t* next;
} loom_outcome_test_t;

typedef struct loom_outcome_value_t {
  // The error guarding this ordinary field, plus one. Zero means unrestricted.
  uint32_t guard;
  // Canonical error ID plus one for identical block arguments, or zero.
  uint32_t alias;
  // Last tuple on which the error was forwarded.
  const loom_op_t* branch;
  // SSA identity on the far side of that branch.
  loom_value_id_t renamed;
  // Most recent error argument with this first input, plus one.
  uint32_t alias_candidate;
  // CFG supplying this block argument's incoming errors.
  const loom_outcome_cfg_t* cfg;
  // Branch entries proving emptiness or nonemptiness of this error.
  loom_outcome_test_t* tests;
  // State of the nonempty proof, demanded only by error.poison.
  struct loom_outcome_requirement_t* requirement;
} loom_outcome_value_t;

#define LOOM_OUTCOME_PAGE_SIZE 64u

typedef struct loom_outcome_proof_t {
  // Immutable verified operations and their SSA users.
  const loom_module_t* module;
  // Diagnostic sink and scratch for this verification.
  loom_verify_state_t* state;
  // Sparse pages covering only errors and guarded ordinary values.
  loom_outcome_value_t** pages;
  // Queue of ordinary fields reached once by guarded forwarding.
  loom_value_id_t* fields;
  // Number of fields in the worklist.
  iree_host_size_t count;
  // Allocated capacity of the worklist.
  iree_host_size_t capacity;
} loom_outcome_proof_t;

static loom_outcome_value_t* loom_outcome_find(
    const loom_outcome_proof_t* proof, loom_value_id_t id) {
  loom_outcome_value_t* page = proof->pages[id / LOOM_OUTCOME_PAGE_SIZE];
  return page ? &page[id % LOOM_OUTCOME_PAGE_SIZE] : NULL;
}

static iree_status_t loom_outcome_require(loom_outcome_proof_t* proof,
                                          loom_value_id_t id,
                                          loom_outcome_value_t** out_entry) {
  loom_outcome_value_t** page = &proof->pages[id / LOOM_OUTCOME_PAGE_SIZE];
  if (!*page) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(&proof->state->arena, LOOM_OUTCOME_PAGE_SIZE,
                                  sizeof(**page), (void**)page));
    memset(*page, 0, LOOM_OUTCOME_PAGE_SIZE * sizeof(**page));
  }
  *out_entry = &(*page)[id % LOOM_OUTCOME_PAGE_SIZE];
  return iree_ok_status();
}

static const loom_op_t* loom_outcome_definition(
    const loom_outcome_proof_t* proof, loom_value_id_t id) {
  const loom_value_t* value = loom_module_value(proof->module, id);
  return loom_value_is_block_arg(value) ? NULL : loom_value_def_op(value);
}

static loom_value_id_t loom_outcome_identity(const loom_outcome_proof_t* proof,
                                             loom_value_id_t id) {
  const loom_outcome_value_t* entry = loom_outcome_find(proof, id);
  return entry && entry->alias ? entry->alias - 1 : id;
}

// Only a direct comparison of the tested cause with success establishes
// availability. Testing another error with the same code proves nothing.
static loom_value_id_t loom_outcome_comparison(
    const loom_outcome_proof_t* proof, loom_value_id_t condition,
    bool* out_true_is_raised) {
  const loom_op_t* cmp = loom_outcome_definition(proof, condition);
  if (loom_error_compare_none_isa(cmp)) {
    *out_true_is_raised = false;
    return loom_outcome_identity(proof, loom_error_compare_none_cause(cmp));
  }
  if (!loom_scalar_cmpi_isa(cmp)) {
    return LOOM_VALUE_ID_INVALID;
  }
  const uint8_t predicate = loom_scalar_cmpi_predicate(cmp);
  if (predicate != LOOM_SCALAR_CMPI_PREDICATE_EQ &&
      predicate != LOOM_SCALAR_CMPI_PREDICATE_NE) {
    return LOOM_VALUE_ID_INVALID;
  }
  const loom_op_t* code =
      loom_outcome_definition(proof, loom_scalar_cmpi_lhs(cmp));
  const loom_op_t* zero =
      loom_outcome_definition(proof, loom_scalar_cmpi_rhs(cmp));
  if (loom_error_code_isa(zero)) {
    const loom_op_t* tmp = zero;
    zero = code;
    code = tmp;
  }
  if (!loom_error_code_isa(code) || !loom_scalar_constant_isa(zero) ||
      loom_attr_as_i64(loom_scalar_constant_value(zero)) != 0) {
    return LOOM_VALUE_ID_INVALID;
  }
  *out_true_is_raised = predicate == LOOM_SCALAR_CMPI_PREDICATE_NE;
  return loom_outcome_identity(proof, loom_error_code_cause(code));
}

static iree_status_t loom_outcome_index_test(loom_outcome_proof_t* proof,
                                             const loom_outcome_cfg_t* cfg,
                                             const loom_op_t* branch) {
  bool raised = false;
  const loom_value_id_t cause = loom_outcome_comparison(
      proof, loom_cfg_cond_br_condition(branch), &raised);
  if (cause == LOOM_VALUE_ID_INVALID ||
      loom_cfg_cond_br_true_dest(branch) ==
          loom_cfg_cond_br_false_dest(branch)) {
    return iree_ok_status();
  }
  loom_outcome_value_t* entry = NULL;
  IREE_RETURN_IF_ERROR(loom_outcome_require(proof, cause, &entry));
  loom_outcome_test_t* test = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(&proof->state->arena, sizeof(*test), (void**)&test));
  test->cfg = cfg;
  test->next = entry->tests;
  entry->tests = test;
  test->entry[raised] = loom_cfg_cond_br_true_dest(branch)->region_index;
  test->entry[!raised] = loom_cfg_cond_br_false_dest(branch)->region_index;
  for (uint16_t i = 0; i < 2; ++i) {
    if (cfg->dominance.entry_predecessors[test->entry[i]] !=
        branch->parent_block->region_index) {
      test->entry[i] = UINT16_MAX;
    }
  }
  return iree_ok_status();
}

static bool loom_outcome_tested(const loom_outcome_proof_t* proof,
                                loom_value_id_t cause,
                                const loom_block_t* block, bool raised) {
  const loom_outcome_value_t* entry = loom_outcome_find(proof, cause);
  for (; block;) {
    const loom_region_t* region = block->parent_region;
    for (const loom_outcome_test_t* t = entry ? entry->tests : NULL; t;
         t = t->next) {
      if (region == t->cfg->graph.region && t->entry[raised] != UINT16_MAX &&
          loom_cfg_dominance_block_dominates(
              &t->cfg->dominance, t->entry[raised], block->region_index)) {
        return true;
      }
    }
    const loom_op_t* owner = region ? region->parent_op : NULL;
    if (!owner) {
      break;
    }
    if (loom_scf_if_isa(owner)) {
      bool when_true = false;
      if (loom_outcome_comparison(proof, loom_scf_if_condition(owner),
                                  &when_true) == cause &&
          (region == loom_scf_if_then_region(owner)) == (when_true == raised)) {
        return true;
      }
    }
    block = owner->parent_block;
  }
  return false;
}

// Bind duplicate error arguments to the same proof identity only if every
// predecessor supplies the same value in both positions. A backedge may
// preserve each argument. Comparing two equal numeric codes is insufficient.
static bool loom_outcome_aliases(const loom_cfg_graph_t* graph,
                                 const loom_block_t* block, uint16_t lhs,
                                 uint16_t rhs) {
  loom_cfg_edge_index_span_t parents =
      loom_cfg_graph_predecessor_edges(graph, block->region_index);
  for (iree_host_size_t i = 0; i < parents.count; ++i) {
    const loom_cfg_edge_info_t* edge = &graph->edges[parents.values[i]];
    if (!graph->blocks[edge->source_block_index].reachable) {
      continue;
    }
    if (!loom_cfg_br_isa(edge->terminator)) {
      return false;
    }
    const loom_value_id_t* args = loom_op_const_operands(edge->terminator);
    if (args[lhs] != args[rhs] &&
        (args[lhs] != loom_block_arg_id(block, lhs) ||
         args[rhs] != loom_block_arg_id(block, rhs))) {
      return false;
    }
  }
  return true;
}

static iree_status_t loom_outcome_index_cfg(loom_outcome_proof_t* proof,
                                            const loom_outcome_cfg_t* cfg) {
  const loom_cfg_graph_t* graph = &cfg->graph;
  for (iree_host_size_t b = 1; b < graph->reverse_postorder.count; ++b) {
    const uint16_t index = graph->reverse_postorder.values[b];
    const loom_block_t* block = graph->blocks[index].block;
    const loom_cfg_edge_index_span_t parents =
        loom_cfg_graph_predecessor_edges(graph, index);
    const loom_op_t* first = NULL;
    for (iree_host_size_t p = 0; p < parents.count; ++p) {
      const loom_cfg_edge_info_t* edge = &graph->edges[parents.values[p]];
      if (graph->blocks[edge->source_block_index].reachable &&
          !loom_cfg_dominance_block_dominates(&cfg->dominance, index,
                                              edge->source_block_index)) {
        first = edge->terminator;
        break;
      }
    }
    for (uint16_t i = 0; i < block->arg_count; ++i) {
      const loom_value_id_t id = loom_block_arg_id(block, i);
      if (!loom_type_is_error(loom_module_value_type(proof->module, id))) {
        continue;
      }
      loom_outcome_value_t* entry = NULL;
      IREE_RETURN_IF_ERROR(loom_outcome_require(proof, id, &entry));
      entry->cfg = cfg;
      if (!loom_cfg_br_isa(first)) {
        continue;
      }
      const loom_value_id_t incoming = loom_op_const_operands(first)[i];
      loom_outcome_value_t* input = NULL;
      IREE_RETURN_IF_ERROR(loom_outcome_require(proof, incoming, &input));
      if (input->alias_candidate) {
        const loom_value_id_t other = input->alias_candidate - 1;
        const loom_value_t* arg = loom_module_value(proof->module, other);
        if (loom_value_def_block(arg) == block &&
            loom_outcome_aliases(graph, block, i, loom_value_def_index(arg))) {
          entry->alias = 1 + loom_outcome_identity(proof, other);
        }
      }
      input->alias_candidate = id + 1;
    }
  }
  for (iree_host_size_t b = 0; b < graph->reverse_postorder.count; ++b) {
    const loom_op_t* op =
        graph->blocks[graph->reverse_postorder.values[b]].block->last_op;
    if (loom_cfg_cond_br_isa(op)) {
      IREE_RETURN_IF_ERROR(loom_outcome_index_test(proof, cfg, op));
    }
  }
  return iree_ok_status();
}

// A poison producer needs a nonempty cause. At a shared catch this may be
// an argument supplied by several failing calls. Follow the incoming values
// once and propagate possible emptiness back out. A merge can be empty if
// any input can be. A join can be empty only if both inputs can be. Starting
// with the actual sources handles cycles without assuming a backedge is a
// second initialization or recursively walking an unbounded CFG.
typedef struct loom_outcome_requirement_t {
  // Error whose unconditional nonemptiness is demanded.
  loom_value_id_t cause;
  // Number of possibly empty inputs needed to disprove the requirement.
  uint8_t remaining;
  // Next entry in the discovery or invalidation queue.
  struct loom_outcome_requirement_t* next;
  // Consumers depending on this error.
  struct loom_outcome_dependent_t* dependents;
} loom_outcome_requirement_t;

typedef struct loom_outcome_dependent_t {
  // The merge or join requiring this input.
  loom_outcome_requirement_t* consumer;
  // Next consumer of the same input.
  struct loom_outcome_dependent_t* next;
} loom_outcome_dependent_t;

static bool loom_outcome_nonempty_at(const loom_outcome_proof_t* proof,
                                     loom_value_id_t id,
                                     const loom_block_t* block) {
  return loom_error_has_nonempty_origin(proof->module, id) ||
         loom_outcome_tested(proof, id, block, true);
}

static iree_status_t loom_outcome_demand(loom_outcome_proof_t* proof,
                                         loom_value_id_t id,
                                         const loom_block_t* block,
                                         loom_outcome_requirement_t* consumer,
                                         loom_outcome_requirement_t** work) {
  id = loom_outcome_identity(proof, id);
  if (loom_outcome_nonempty_at(proof, id, block)) {
    return iree_ok_status();
  }
  loom_outcome_value_t* entry = NULL;
  IREE_RETURN_IF_ERROR(loom_outcome_require(proof, id, &entry));
  if (!entry->requirement) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate(&proof->state->arena,
                                             sizeof(*entry->requirement),
                                             (void**)&entry->requirement));
    *entry->requirement =
        (loom_outcome_requirement_t){.cause = id, .next = *work};
    *work = entry->requirement;
  }
  if (consumer) {
    loom_outcome_dependent_t* dependent = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate(
        &proof->state->arena, sizeof(*dependent), (void**)&dependent));
    *dependent = (loom_outcome_dependent_t){
        .consumer = consumer, .next = entry->requirement->dependents};
    entry->requirement->dependents = dependent;
  }
  return iree_ok_status();
}

static iree_status_t loom_outcome_solve_nonempty(
    loom_outcome_proof_t* proof, loom_outcome_requirement_t* work) {
  loom_outcome_requirement_t* empty = NULL;
  while (work) {
    loom_outcome_requirement_t* node = work;
    work = node->next;
    const loom_outcome_cfg_t* cfg = loom_outcome_find(proof, node->cause)->cfg;
    const loom_op_t* def = loom_outcome_definition(proof, node->cause);
    if (cfg) {
      const loom_value_t* argument =
          loom_module_value(proof->module, node->cause);
      const uint16_t index = loom_value_def_index(argument);
      const loom_cfg_edge_index_span_t parents =
          loom_cfg_graph_predecessor_edges(
              &cfg->graph, loom_value_def_block(argument)->region_index);
      node->remaining = 1;
      for (iree_host_size_t i = 0; i < parents.count; ++i) {
        const loom_cfg_edge_info_t* edge = &cfg->graph.edges[parents.values[i]];
        if (!cfg->graph.blocks[edge->source_block_index].reachable) {
          continue;
        }
        if (!loom_cfg_br_isa(edge->terminator)) {
          node->remaining = 0;
          break;
        }
        IREE_RETURN_IF_ERROR(loom_outcome_demand(
            proof, loom_op_const_operands(edge->terminator)[index],
            edge->terminator->parent_block, node, &work));
      }
    } else if (loom_error_join_isa(def)) {
      node->remaining = 2;
      for (uint16_t i = 0; i < 2; ++i) {
        IREE_RETURN_IF_ERROR(
            loom_outcome_demand(proof, loom_op_const_operands(def)[i],
                                def->parent_block, node, &work));
      }
    }
    if (!node->remaining) {
      node->next = empty;
      empty = node;
    }
  }
  while (empty) {
    loom_outcome_requirement_t* node = empty;
    empty = node->next;
    for (const loom_outcome_dependent_t* d = node->dependents; d; d = d->next) {
      if (d->consumer->remaining && --d->consumer->remaining == 0) {
        d->consumer->next = empty;
        empty = d->consumer;
      }
    }
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Transport and observation
//===----------------------------------------------------------------------===//

static void loom_outcome_invalid(loom_outcome_proof_t* proof,
                                 const loom_op_t* op, uint16_t operand,
                                 iree_string_view_t reason) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_op_name(proof->module, op)),
      loom_param_string(reason)};
  if (operand != UINT16_MAX) {
    params[1] = loom_param_with_field_ref(
        params[1],
        loom_diagnostic_field_ref(LOOM_DIAGNOSTIC_FIELD_OPERAND, operand));
  }
  loom_verify_emit_structured(proof->state, op, LOOM_ERR_STRUCTURE_072, params,
                              IREE_ARRAYSIZE(params));
}

static iree_status_t loom_outcome_protect(loom_outcome_proof_t* proof,
                                          const loom_op_t* op,
                                          loom_value_id_t value,
                                          loom_value_id_t cause) {
  cause = loom_outcome_identity(proof, cause);
  loom_outcome_value_t* entry = NULL;
  IREE_RETURN_IF_ERROR(loom_outcome_require(proof, value, &entry));
  if (entry->guard) {
    if (entry->guard != cause + 1) {
      loom_outcome_invalid(
          proof, op, UINT16_MAX,
          IREE_SV("merges inactive fields without a common cause"));
    }
    return iree_ok_status();
  }
  if (proof->count == proof->capacity) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        &proof->state->arena, proof->count, proof->count + 1,
        sizeof(*proof->fields), &proof->capacity, (void**)&proof->fields));
  }
  proof->fields[proof->count++] = value;
  entry->guard = cause + 1;
  return iree_ok_status();
}

static loom_value_id_t loom_outcome_cause(const loom_outcome_source_t* source) {
  return source->raised == UINT16_MAX
             ? loom_error_poison_cause(source->op)
             : loom_op_const_results(source->op)[source->raised];
}

static iree_status_t loom_outcome_seed(loom_outcome_proof_t* proof,
                                       const loom_error_flow_t* flow) {
  loom_outcome_requirement_t* work = NULL;
  const loom_outcome_source_t* sources = proof->state->outcomes.sources;
  for (const loom_outcome_source_t* s = sources; s; s = s->next) {
    if (loom_func_call_isa(s->op) &&
        loom_error_flow_returns_empty_raise(
            flow, loom_func_call_callee(s->op).symbol_id)) {
      continue;
    }
    const loom_value_id_t cause = loom_outcome_cause(s);
    if (s->raised == UINT16_MAX) {
      if (!s->op->result_count || s->op->tied_result_count) {
        loom_outcome_invalid(proof, s->op, UINT16_MAX,
                             IREE_SV("requires one or more untied results"));
      }
      IREE_RETURN_IF_ERROR(
          loom_outcome_demand(proof, cause, s->op->parent_block, NULL, &work));
    }
    for (uint16_t i = 0; i < s->op->result_count; ++i) {
      if (i == s->raised) {
        continue;
      }
      IREE_RETURN_IF_ERROR(loom_outcome_protect(
          proof, s->op, loom_op_const_results(s->op)[i], cause));
    }
  }
  if (!work) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_outcome_solve_nonempty(proof, work));
  for (const loom_outcome_source_t* s = sources; s; s = s->next) {
    if (s->raised != UINT16_MAX) {
      continue;
    }
    const loom_value_id_t cause =
        loom_outcome_identity(proof, loom_outcome_cause(s));
    const loom_outcome_value_t* entry = loom_outcome_find(proof, cause);
    if (entry && entry->requirement && !entry->requirement->remaining &&
        !loom_outcome_nonempty_at(proof, cause, s->op->parent_block)) {
      loom_outcome_invalid(proof, s->op, 0,
                           IREE_SV("requires a provably nonempty cause"));
    }
  }
  return iree_ok_status();
}

// When the error is not renamed, an argument may still use a cause that
// strictly dominates the destination. In particular, a backedge cannot
// certify last iteration's field with a new call in the loop header.
static bool loom_outcome_survives_edge(const loom_outcome_proof_t* proof,
                                       loom_value_id_t cause,
                                       const loom_block_t* dest) {
  const loom_value_t* value = loom_module_value(proof->module, cause);
  const loom_block_t* block = loom_value_is_block_arg(value)
                                  ? loom_value_def_block(value)
                                  : loom_value_def_op(value)->parent_block;
  if (block->parent_region != dest->parent_region) {
    return true;
  }
  if (block == dest) {
    return false;
  }
  for (const loom_outcome_cfg_t* cfg = proof->state->outcomes.cfgs; cfg;
       cfg = cfg->next) {
    if (cfg->graph.region == block->parent_region) {
      return loom_cfg_dominance_block_dominates(
          &cfg->dominance, block->region_index, dest->region_index);
    }
  }
  return false;
}

static iree_status_t loom_outcome_forward(loom_outcome_proof_t* proof,
                                          const loom_op_t* branch,
                                          uint16_t index,
                                          loom_value_id_t cause) {
  loom_outcome_value_t* entry = NULL;
  IREE_RETURN_IF_ERROR(loom_outcome_require(proof, cause, &entry));
  const loom_block_t* dest = loom_cfg_br_dest(branch);
  if (entry->branch != branch) {
    entry->branch = branch;
    entry->renamed = LOOM_VALUE_ID_INVALID;
    const loom_value_id_t* operands = loom_op_const_operands(branch);
    for (uint16_t i = 0; i < branch->operand_count; ++i) {
      if (loom_outcome_identity(proof, operands[i]) == cause) {
        entry->renamed = loom_block_arg_id(dest, i);
        break;
      }
    }
    if (entry->renamed == LOOM_VALUE_ID_INVALID &&
        loom_outcome_survives_edge(proof, cause, dest)) {
      entry->renamed = cause;
    }
  }
  if (entry->renamed == LOOM_VALUE_ID_INVALID) {
    loom_outcome_invalid(
        proof, branch, index,
        IREE_SV("forwards an inactive field without its cause"));
    return iree_ok_status();
  }
  return loom_outcome_protect(proof, branch, loom_block_arg_id(dest, index),
                              entry->renamed);
}

static bool loom_outcome_return_matches(const loom_outcome_proof_t* proof,
                                        const loom_op_t* op, uint16_t index,
                                        loom_value_id_t cause) {
  const loom_op_t* owner = op->parent_op;
  while (!loom_op_vtable(proof->module, owner)->func_like) {
    owner = owner->parent_op;
  }
  const uint16_t raised = loom_func_like_raised_result(
      loom_func_like_const_cast(proof->module, owner));
  return raised != UINT16_MAX && index != raised &&
         loom_outcome_identity(proof, loom_op_const_operands(op)[raised]) ==
             cause;
}

static iree_status_t loom_outcome_follow(loom_outcome_proof_t* proof,
                                         loom_value_id_t id) {
  const loom_value_t* value = loom_module_value(proof->module, id);
  const loom_value_id_t cause = loom_outcome_find(proof, id)->guard - 1;
  // Projection and forwarding can make the address fully known while
  // leaving only a dependent extent guarded. Constructing that descriptor
  // is still transport. Later observations need the same success proof.
  loom_type_use_iterator_t users;
  loom_module_value_type_users(proof->module, id, &users);
  for (loom_value_id_t user = loom_type_users_next(&users);
       user != LOOM_VALUE_ID_INVALID; user = loom_type_users_next(&users)) {
    const loom_op_t* carrier = loom_outcome_definition(proof, user);
    if (loom_buffer_view_isa(carrier) &&
        !loom_outcome_tested(proof, cause, carrier->parent_block, false)) {
      IREE_RETURN_IF_ERROR(loom_outcome_protect(proof, carrier, user, cause));
    }
  }
  const loom_use_t* use = NULL;
  loom_value_for_each_use(value, use) {
    const loom_op_t* op = loom_use_user_op(*use);
    const uint16_t index = loom_use_operand_index(*use);
    if (loom_outcome_tested(proof, cause, op->parent_block, false)) {
      continue;
    }
    // Ending a lifetime consumes the handle without observing its payload.
    // On a rejected edge its physical carrier may already be empty.
    if (!op->result_count &&
        loom_op_semantics(proof->module, op).lifetime_effects_only) {
      continue;
    }
    if (loom_value_duplication_isa(proof->module, op)) {
      IREE_RETURN_IF_ERROR(loom_outcome_protect(
          proof, op, loom_op_const_results(op)[index], cause));
      continue;
    }
    switch (op->kind) {
      case LOOM_OP_CFG_BR: {
        IREE_RETURN_IF_ERROR(loom_outcome_forward(proof, op, index, cause));
        continue;
      }
      case LOOM_OP_BUFFER_VIEW: {
        // Reassembly after boundary projection does not access memory.
        IREE_RETURN_IF_ERROR(loom_outcome_protect(
            proof, op, loom_buffer_view_result(op), cause));
        continue;
      }
      case LOOM_OP_FUNC_RETURN:
        if (loom_outcome_return_matches(proof, op, index, cause)) {
          continue;
        }
        break;
    }
    loom_outcome_invalid(proof, op, index,
                         IREE_SV("uses an ordinary result without proving "
                                 "its raised error is empty"));
  }
  return iree_ok_status();
}

// Check type references after forwarding reaches its fixed point. A live
// dependent field can retain a sibling extent, but cannot lend the inactive
// extent to an unrelated value or operation attribute.
static void loom_outcome_check_references(loom_outcome_proof_t* proof,
                                          loom_value_id_t id) {
  const loom_value_id_t cause = loom_outcome_find(proof, id)->guard - 1;
  loom_type_use_iterator_t uses;
  loom_module_value_type_users(proof->module, id, &uses);
  for (loom_value_id_t user = loom_type_users_next(&uses);
       user != LOOM_VALUE_ID_INVALID; user = loom_type_users_next(&uses)) {
    const loom_outcome_value_t* entry = loom_outcome_find(proof, user);
    if (entry && entry->guard == cause + 1) {
      continue;
    }
    const loom_value_t* carrier = loom_module_value(proof->module, user);
    const loom_op_t* definition = loom_outcome_definition(proof, user);
    const loom_block_t* block =
        definition ? definition->parent_block : loom_value_def_block(carrier);
    if (!loom_outcome_tested(proof, cause, block, false)) {
      loom_outcome_invalid(
          proof, definition ? definition : block->parent_region->parent_op,
          UINT16_MAX, IREE_SV("uses an inactive field in an unrelated type"));
    }
  }
  if (!loom_value_has_attribute_uses(loom_module_value(proof->module, id))) {
    return;
  }
  loom_attribute_users_begin(&proof->module->type_uses, id, &uses);
  for (loom_attribute_user_t user = loom_attribute_users_next(&uses); user.op;
       user = loom_attribute_users_next(&uses)) {
    if (!loom_outcome_tested(proof, cause, user.op->parent_block, false)) {
      loom_outcome_invalid(proof, user.op, UINT16_MAX,
                           IREE_SV("uses an inactive field in an attribute"));
    }
  }
}

iree_status_t loom_verify_outcomes(loom_verify_state_t* state,
                                   const loom_error_flow_t* flow) {
  loom_outcome_proof_t proof = {.module = state->module, .state = state};
  const iree_host_size_t page_count = iree_host_size_ceil_div(
      state->module->values.count, LOOM_OUTCOME_PAGE_SIZE);
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      &state->arena, page_count, sizeof(*proof.pages), (void**)&proof.pages));
  memset(proof.pages, 0, page_count * sizeof(*proof.pages));
  for (const loom_outcome_cfg_t* cfg = state->outcomes.cfgs; cfg;
       cfg = cfg->next) {
    IREE_RETURN_IF_ERROR(loom_outcome_index_cfg(&proof, cfg));
  }
  IREE_RETURN_IF_ERROR(loom_outcome_seed(&proof, flow));
  for (iree_host_size_t i = 0;
       i < proof.count && !loom_verify_at_error_limit(state); ++i) {
    IREE_RETURN_IF_ERROR(loom_outcome_follow(&proof, proof.fields[i]));
  }
  for (iree_host_size_t i = 0;
       i < proof.count && !loom_verify_at_error_limit(state); ++i) {
    loom_outcome_check_references(&proof, proof.fields[i]);
  }
  return loom_verify_pending_diagnostic_status(state);
}
