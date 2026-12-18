// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/error_flow.h"

#include "loom/ops/callable_effects.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scf/ops.h"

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
  const loom_region_descriptor_t* body = loom_func_like_body_region_descriptor(
      discovery->flow->graph.module, function);
  discovery->flow->functions[node_index] = (loom_error_function_t){
      .return_kind = body ? body->terminator : LOOM_OP_KIND_UNKNOWN,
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

  if (loom_scf_try_isa(op)) {
    loom_error_scope_t* scope = NULL;
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate(discovery->arena, sizeof(*scope), (void**)&scope));
    *scope = (loom_error_scope_t){
        .op = op,
        .previous = flow->scopes,
        .enclosing = clause,
        .depth = context->depth,
        .body = {.scope = scope},
        .handler = {.scope = scope},
        .cleanup = {.scope = scope},
    };
    flow->scopes = scope;
    discovery->clause = &scope->body;
  } else if (clause && op->kind == flow->functions[node_index].return_kind) {
    loom_error_record_return(clause);
  } else if (loom_call_like_isa(call)) {
    const loom_symbol_id_t callee = loom_call_like_callee(call).symbol_id;
    const loom_call_graph_node_t* node =
        loom_call_graph_node(&flow->graph, callee);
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
    } else if (loom_callable_effects_may_raise(module, op)) {
      loom_error_propagate(discovery, node_index, clause, op);
    }
  } else if (loom_scf_throw_isa(op) ||
             (iree_any_bit_set(op->traits, LOOM_TRAIT_CALLABLE_BOUNDARY) &&
              loom_callable_effects_may_raise(module, op))) {
    loom_error_propagate(discovery, node_index, clause, op);
  }
  return iree_ok_status();
}

iree_status_t loom_error_flow_build(const loom_module_t* module,
                                    const loom_symbol_id_t* roots,
                                    iree_host_size_t root_count,
                                    iree_arena_allocator_t* arena,
                                    loom_error_flow_t* out_flow) {
  *out_flow = (loom_error_flow_t){0};
  loom_error_discovery_t discovery = {
      .arena = arena, .flow = out_flow, .pending = UINT16_MAX};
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

const loom_op_t* loom_error_flow_escape(const loom_error_flow_t* flow,
                                        loom_symbol_id_t symbol_id) {
  const loom_call_graph_node_t* node =
      loom_call_graph_node(&flow->graph, symbol_id);
  return flow->functions[node - flow->graph.nodes].witness;
}
