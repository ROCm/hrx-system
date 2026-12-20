// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/error_flow.h"

#include <string.h>

#include "iree/base/bitmap.h"
#include "loom/ops/callable_effects.h"
#include "loom/ops/error/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/type_builders.h"

typedef struct loom_error_caller_t {
  // Next call to the same definition.
  struct loom_error_caller_t* next;
  // Local witness if this callee raises.
  const loom_op_t* call;
  // Lexical destination within the caller, or NULL at function scope.
  loom_error_clause_t* clause;
  // Graph node of the caller, stable across rooted discovery.
  uint16_t caller;
} loom_error_caller_t;

typedef struct loom_error_function_t {
  // First local site from which a raise can escape this function.
  const loom_op_t* witness;
  // All distinct sites that call this definition.
  loom_error_caller_t* callers;
  // Next newly raising function to visit, or UINT16_MAX.
  uint16_t next;
  // Terminating return of this callable, also used in nested exit regions.
  loom_op_kind_t return_kind;
  // Marked result if every return supplies error.none, else UINT16_MAX.
  uint16_t empty_result;
  // Control lowering needs the source loop facts for this function.
  bool needs_loop_facts;
} loom_error_function_t;

typedef struct loom_error_discovery_t {
  // Storage for the graph and its consumers.
  iree_arena_allocator_t* arena;
  // Facts being computed.
  loom_error_flow_t* flow;
  // Allocated function slots during rooted discovery.
  iree_host_size_t capacity;
  // Active path in preorder, ending at the innermost try clause.
  loom_error_clause_t* clause;
  // Allocated only for lowering a join with a known nonempty input.
  iree_bitmap_t nonempty_joins;
  // Optional projection for control lowering.
  loom_error_sites_t* sites;
  // Allocated capacity of the returned owner list.
  iree_host_size_t owner_capacity;
  // Allocated capacity of the competing transfer list.
  iree_host_size_t move_capacity;
  // Worklist of definitions whose escaping witness was just established.
  uint16_t pending;
} loom_error_discovery_t;

// Facts only transition from empty to a witness. Each clause propagates at
// most once and each raising function notifies each of its callers once.
static void loom_error_propagate(loom_error_discovery_t* discovery,
                                 uint16_t node_index,
                                 loom_error_clause_t* clause,
                                 const loom_op_t* witness) {
  while (clause) {
    if (clause->witness) {
      return;
    }
    clause->witness = witness;
    loom_error_scope_t* scope = clause->scope;
    // Either the body or the handler may be discovered to raise first.
    // Only their conjunction lets a raise escape a protected body.
    if (clause == &scope->body && loom_scf_try_handler(scope->op)) {
      witness = scope->handler.witness;
      if (!witness) {
        return;
      }
    } else if (clause == &scope->handler && !scope->body.witness) {
      return;
    }
    clause = scope->enclosing;
  }
  loom_error_function_t* function = &discovery->flow->functions[node_index];
  if (function->witness) {
    return;
  }
  function->witness = witness;
  function->next = discovery->pending;
  discovery->pending = node_index;
}

static iree_status_t loom_error_admit(void* user_data, uint16_t node_index,
                                      loom_func_like_t function) {
  loom_error_discovery_t* discovery = user_data;
  IREE_RETURN_IF_ERROR(iree_arena_grow_array(
      discovery->arena, node_index, node_index + 1,
      sizeof(*discovery->flow->functions), &discovery->capacity,
      (void**)&discovery->flow->functions));
  discovery->flow->functions[node_index] = (loom_error_function_t){
      .return_kind = function.vtable->return_terminator,
      .empty_result = loom_func_like_raised_result(function),
  };
  return iree_ok_status();
}

// The verifier prohibits function returns anywhere in a finally.
static void loom_error_record_return(loom_error_clause_t* clause) {
  loom_error_scope_t* scope = clause->scope;
  if (clause == &scope->body) {
    scope->body_returns = true;
  } else {
    scope->handler_returns = true;
  }
}

// An empty error can be supplied as data. Retain the guarantee of literals
// and catch inputs through joins during the same source traversal. Scope
// lowering consumes the answer after moving the catch block.
static bool loom_error_nonempty(const loom_error_discovery_t* discovery,
                                loom_value_id_t value) {
  return loom_error_has_nonempty_origin(discovery->flow->graph.module, value) ||
         (discovery->nonempty_joins.words &&
          iree_bitmap_test(discovery->nonempty_joins, value));
}

static iree_status_t loom_error_record_join(loom_error_discovery_t* discovery,
                                            const loom_op_t* op) {
  if (!loom_error_nonempty(discovery, loom_error_join_first(op)) &&
      !loom_error_nonempty(discovery, loom_error_join_second(op))) {
    return iree_ok_status();
  }
  iree_bitmap_t* joins = &discovery->nonempty_joins;
  if (!joins->words) {
    joins->bit_count = discovery->flow->graph.module->values.count;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        discovery->arena, iree_bitmap_calculate_words(joins->bit_count),
        sizeof(*joins->words), (void**)&joins->words));
    iree_bitmap_reset_all(*joins);
  }
  iree_bitmap_set(*joins, loom_error_join_result(op));
  return iree_ok_status();
}

static bool loom_error_has_owned_result(const loom_module_t* module,
                                        const loom_op_t* op) {
  const loom_value_id_t* results = loom_op_const_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    if (loom_ref_type_isa(loom_module_value_type(module, results[i]))) {
      return true;
    }
  }
  return false;
}

// A verified return can only use an owner from a region visible at the
// return. Record the innermost protected clause containing the definition.
// Outside that clause its enclosing cleanups cannot capture the owner.
static uint32_t loom_error_owner_origin(const loom_error_clause_t* clause,
                                        const loom_block_t* block) {
  const loom_op_t* op = block->parent_region->parent_op;
  while (op && !loom_scf_try_isa(op)) {
    op = op->parent_op;
  }
  if (!op) {
    return UINT32_MAX;
  }
  while (clause->scope->op != op) {
    clause = clause->scope->enclosing;
  }
  return clause->scope->ordinal;
}

// A transfer to another call or region competes with an early return.
// Other moves and releases already have consuming use tags.
static iree_status_t loom_error_record_owners(loom_error_discovery_t* discovery,
                                              const loom_error_clause_t* clause,
                                              loom_op_t* op,
                                              loom_call_like_t call,
                                              bool returning) {
  const loom_module_t* module = discovery->flow->graph.module;
  loom_error_sites_t* sites = discovery->sites;
  const bool transfers = loom_call_like_isa(call) || op->region_count ||
                         iree_any_bit_set(op->traits, LOOM_TRAIT_TERMINATOR);
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    const loom_value_id_t* operand = &loom_op_const_operands(op)[i];
    const loom_value_t* value = loom_module_value(module, *operand);
    if (!loom_ref_type_isa(value->type) ||
        (!returning && value->use_count < 2)) {
      continue;
    }
    if (!transfers) {
      const loom_use_t use =
          loom_value_uses(value)[loom_op_operand_use_indices(op)[i]];
      if (!iree_any_bit_set(loom_use_flags(use), LOOM_USE_FLAG_CONSUMES)) {
        continue;
      }
    }
    const loom_block_t* block = loom_value_is_block_arg(value)
                                    ? loom_value_def_block(value)
                                    : loom_value_def_op(value)->parent_block;
    if (block == op->parent_block) {
      continue;
    }
    if (returning) {
      IREE_RETURN_IF_ERROR(iree_arena_grow_array(
          discovery->arena, sites->owner_count, sites->owner_count + 1,
          sizeof(*sites->owners), &discovery->owner_capacity,
          (void**)&sites->owners));
      sites->owners[sites->owner_count++] = (loom_error_owner_t){
          .returned = operand,
          .source = *operand,
          .origin = loom_error_owner_origin(clause, block)};
    } else {
      IREE_RETURN_IF_ERROR(iree_arena_grow_array(
          discovery->arena, sites->move_count, sites->move_count + 1,
          sizeof(*sites->moves), &discovery->move_capacity,
          (void**)&sites->moves));
      sites->moves[sites->move_count++] =
          (loom_error_move_t){.source = *operand, .clause = clause};
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_error_collect(void* user_data, uint16_t node_index,
                                        loom_op_t* op, loom_call_like_t call,
                                        const loom_walk_context_t* context) {
  loom_error_discovery_t* discovery = user_data;
  loom_error_flow_t* flow = discovery->flow;
  const loom_module_t* module = flow->graph.module;

  // A walk may leave several nested scopes or enter a sibling clause. Use
  // the walker's depth and region, including depth zero at each new root.
  loom_error_clause_t* clause = discovery->clause;
  while (clause && clause->scope->depth >= context->depth) {
    clause = clause->scope->enclosing;
  }
  if (clause && context->parent_op == clause->scope->op) {
    loom_error_scope_t* scope = clause->scope;
    if (context->region == loom_scf_try_body(scope->op)) {
      clause = &scope->body;
    } else if (context->region == loom_scf_try_handler(scope->op)) {
      clause = &scope->handler;
    } else {
      clause = &scope->cleanup;
    }
  }
  discovery->clause = clause;
  if (clause && clause->scope->caller_returns_owner) {
    IREE_RETURN_IF_ERROR(loom_error_record_owners(
        discovery, clause, op, call,
        op->kind == flow->functions[node_index].return_kind));
  }

  loom_symbol_id_t callee_id = LOOM_SYMBOL_ID_INVALID;
  bool transfer = false;
  if (loom_scf_try_isa(op)) {
    loom_error_scope_t* scope = NULL;
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate(discovery->arena, sizeof(*scope), (void**)&scope));
    *scope = (loom_error_scope_t){
        .op = op,
        .previous = flow->scopes,
        .ordinal = flow->scope_count++,
        .caller = flow->graph.nodes[node_index].symbol_id,
        .enclosing = clause,
        .depth = context->depth,
        .body = {.scope = scope},
        .handler = {.scope = scope},
        .cleanup = {.scope = scope},
    };
    if (discovery->sites) {
      // Each caller's scopes arrive together. Only functions returning an
      // owner need to track competing moves during the body walk.
      scope->caller_returns_owner =
          scope->previous && scope->previous->caller == scope->caller
              ? scope->previous->caller_returns_owner
              : loom_error_has_owned_result(
                    module, module->symbols.entries[scope->caller].defining_op);
      scope->yields_owner = loom_error_has_owned_result(module, op);
    }
    flow->scopes = scope;
    discovery->clause = &scope->body;
  } else if (op->kind == flow->functions[node_index].return_kind &&
             (context->depth == 0 ||
              loom_region_allows_return(module, context->region))) {
    loom_error_function_t* function = &flow->functions[node_index];
    if (function->empty_result != UINT16_MAX) {
      const loom_value_t* cause = loom_module_value(
          module, loom_op_const_operands(op)[function->empty_result]);
      if (loom_value_is_block_arg(cause) ||
          !loom_error_none_isa(loom_value_def_op(cause))) {
        function->empty_result = UINT16_MAX;
      }
    }
    if (clause) {
      loom_error_record_return(clause);
    }
    transfer = true;
  } else if (loom_call_like_isa(call)) {
    if (!loom_callable_effects_may_raise(module, op)) {
      return iree_ok_status();
    }
    transfer = true;
    const loom_symbol_id_t callee = loom_call_like_callee(call).symbol_id;
    callee_id = callee;
    // Until expansion, every source site must honor its declared contract.
    // Only the simultaneous rewrite of calls and definitions can replace
    // that contract with a proof about the selected callee body.
    const loom_call_graph_node_t* node =
        discovery->sites ? loom_call_graph_node(&flow->graph, callee) : NULL;
    if (node) {
      loom_error_function_t* function =
          &flow->functions[node - flow->graph.nodes];
      loom_error_caller_t* site = NULL;
      IREE_RETURN_IF_ERROR(
          iree_arena_allocate(discovery->arena, sizeof(*site), (void**)&site));
      *site = (loom_error_caller_t){.next = function->callers,
                                    .call = op,
                                    .clause = clause,
                                    .caller = node_index};
      function->callers = site;
    } else {
      loom_error_propagate(discovery, node_index, clause, op);
    }
  } else if (loom_scf_throw_isa(op) ||
             (iree_any_bit_set(op->traits, LOOM_TRAIT_CALLABLE_BOUNDARY) &&
              loom_callable_effects_may_raise(module, op))) {
    transfer = true;
    loom_error_propagate(discovery, node_index, clause, op);
  }
  if (!discovery->sites) {
    return iree_ok_status();
  }
  if (loom_scf_for_isa(op) || loom_scf_while_isa(op)) {
    flow->functions[node_index].needs_loop_facts = true;
  }
  if (loom_error_join_isa(op)) {
    return loom_error_record_join(discovery, op);
  }
  if (transfer) {
    loom_error_site_t* site = NULL;
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate(discovery->arena, sizeof(*site), (void**)&site));
    const loom_symbol_id_t caller = flow->graph.nodes[node_index].symbol_id;
    *site = (loom_error_site_t){
        .op = op,
        .clause = clause,
        .callee = callee_id,
        .checks_cause =
            loom_scf_throw_isa(op) &&
            !loom_error_nonempty(discovery, loom_scf_throw_cause(op)),
        .previous = discovery->sites->callers[caller]};
    discovery->sites->callers[caller] = site;
  }
  return iree_ok_status();
}

static iree_status_t loom_error_flow_collect(const loom_module_t* module,
                                             const loom_symbol_id_t* roots,
                                             iree_host_size_t root_count,
                                             iree_arena_allocator_t* arena,
                                             loom_error_flow_t* out_flow,
                                             loom_error_sites_t* out_sites) {
  *out_flow = (loom_error_flow_t){0};
  loom_error_discovery_t discovery = {.arena = arena,
                                      .flow = out_flow,
                                      .sites = out_sites,
                                      .pending = UINT16_MAX};
  const loom_call_graph_options_t options = {
      .roots = roots,
      .root_count = root_count,
      .visitor = {.user_data = &discovery,
                  .function = loom_error_admit,
                  .operation = loom_error_collect},
      .include_static_calls = true,
  };
  IREE_RETURN_IF_ERROR(
      loom_call_graph_build(module, &options, arena, &out_flow->graph));
  while (discovery.pending != UINT16_MAX) {
    loom_error_function_t* function = &out_flow->functions[discovery.pending];
    discovery.pending = function->next;
    for (loom_error_caller_t* site = function->callers; site;
         site = site->next) {
      loom_error_propagate(&discovery, site->caller, site->clause, site->call);
    }
  }
  // Reachability of a nested catch is only known at the fixed point. Its
  // returns, like those of the body, owe cleanup in all enclosing scopes.
  for (loom_error_scope_t* scope = out_flow->scopes; scope;
       scope = scope->previous) {
    if (scope->enclosing && (scope->body_returns ||
                             (scope->body.witness && scope->handler_returns))) {
      loom_error_record_return(scope->enclosing);
    }
  }
  return iree_ok_status();
}

iree_status_t loom_error_flow_build(const loom_module_t* module,
                                    const loom_symbol_id_t* roots,
                                    iree_host_size_t root_count,
                                    iree_arena_allocator_t* arena,
                                    loom_error_flow_t* out_flow) {
  return loom_error_flow_collect(module, roots, root_count, arena, out_flow,
                                 NULL);
}

iree_status_t loom_error_flow_build_sites(const loom_module_t* module,
                                          iree_arena_allocator_t* arena,
                                          loom_error_flow_t* out_flow,
                                          loom_error_sites_t* out_sites) {
  *out_sites = (loom_error_sites_t){0};
  const iree_host_size_t count = module->symbols.count;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, count, sizeof(*out_sites->callers), (void**)&out_sites->callers));
  memset(out_sites->callers, 0, count * sizeof(*out_sites->callers));
  return loom_error_flow_collect(module, NULL, 0, arena, out_flow, out_sites);
}

bool loom_error_flow_needs_loop_facts(const loom_error_flow_t* flow,
                                      loom_symbol_id_t symbol_id) {
  const loom_call_graph_node_t* node =
      loom_call_graph_node(&flow->graph, symbol_id);
  return flow->functions[node - flow->graph.nodes].needs_loop_facts;
}

bool loom_error_flow_returns_empty_raise(const loom_error_flow_t* flow,
                                         loom_symbol_id_t symbol_id) {
  const loom_call_graph_node_t* node =
      loom_call_graph_node(&flow->graph, symbol_id);
  return node &&
         flow->functions[node - flow->graph.nodes].empty_result != UINT16_MAX;
}

const loom_op_t* loom_error_flow_escape(const loom_error_flow_t* flow,
                                        loom_symbol_id_t symbol_id) {
  const loom_call_graph_node_t* node =
      loom_call_graph_node(&flow->graph, symbol_id);
  return flow->functions[node - flow->graph.nodes].witness;
}
