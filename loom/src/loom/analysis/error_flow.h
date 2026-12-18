// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_ANALYSIS_ERROR_FLOW_H_
#define LOOM_ANALYSIS_ERROR_FLOW_H_

#include "loom/util/call_graph.h"

#ifdef __cplusplus
extern "C" {
#endif

// A witness is a local call or throw from which a deliberate raise can reach
// the end of a clause. NULL proves that none can leave it. A catch witness
// is conditional on entry to the handler.
typedef struct loom_error_clause_t {
  // First site known to raise out of this clause.
  const loom_op_t* witness;
  // Try containing the clause.
  struct loom_error_scope_t* scope;
} loom_error_clause_t;

typedef struct loom_error_scope_t {
  // Protected source operation.
  loom_op_t* op;
  // Preceding scope in discovery order. Children precede parents on this list.
  struct loom_error_scope_t* previous;
  // Containing clause, or NULL for a function boundary.
  loom_error_clause_t* enclosing;
  // Preorder nesting depth of the try operation.
  uint16_t depth;
  // A return can leave the function from the body, bypassing its yield.
  bool body_returns;
  // A return can leave the function if the catch is entered.
  bool handler_returns;
  // Incoming raises visible to this scope's catch.
  loom_error_clause_t body;
  // Raises from handling a cause, routed outside this catch.
  loom_error_clause_t handler;
  // Raises from finally, also routed outside this catch.
  loom_error_clause_t cleanup;
} loom_error_scope_t;

typedef struct loom_error_flow_t {
  // Symbol-to-definition index and transitive call graph.
  loom_call_graph_t graph;
  // Functions and their local witnesses, indexed by graph node.
  struct loom_error_function_t* functions;
  // Protected scopes in reverse preorder, ready for inside-out rewriting.
  loom_error_scope_t* scopes;
} loom_error_flow_t;

// Collects lexical destinations during shared call graph discovery, then
// propagates raises to a fixed point. NULL roots select all definitions.
// Results borrow verified source operations and live in |arena|. Mutation of
// the source or its symbol bindings invalidates the snapshot.
iree_status_t loom_error_flow_build(const loom_module_t* module,
                                    const loom_symbol_id_t* roots,
                                    iree_host_size_t root_count,
                                    iree_arena_allocator_t* arena,
                                    loom_error_flow_t* out_flow);

// Returns a local escaping site in an admitted definition, or NULL when
// deliberate raises cannot escape. Ordinary error results, terminal failures,
// and suspension have no bearing on this fact.
const loom_op_t* loom_error_flow_escape(const loom_error_flow_t* flow,
                                        loom_symbol_id_t symbol_id);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_ANALYSIS_ERROR_FLOW_H_
