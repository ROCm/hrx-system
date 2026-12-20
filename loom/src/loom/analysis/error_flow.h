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
  // Preorder index used to associate stable lowering destinations.
  uint32_t ordinal;
  // Symbol of the enclosing definition, stable when its header changes.
  loom_symbol_id_t caller;
  // Preorder nesting depth of the try operation.
  uint16_t depth;
  // A return can leave the function from the body, bypassing its yield.
  bool body_returns;
  // A return can leave the function if the catch is entered.
  bool handler_returns;
  // With sites, the enclosing callable has at least one owning ref result.
  bool caller_returns_owner;
  // With sites, this try has at least one owning ref result.
  bool yields_owner;
  // Incoming raises visible to this scope's catch.
  loom_error_clause_t body;
  // Raises from handling a cause, routed outside this catch.
  loom_error_clause_t handler;
  // Raises from finally, also routed outside this catch.
  loom_error_clause_t cleanup;
} loom_error_scope_t;

// Optional projection of lexical destinations. Needed by control lowering,
// never allocated by the verifier or the non-raising scope simplifier.
typedef struct loom_error_site_t {
  // Nonlocal transfer whose lexical destination survives CFG expansion.
  loom_op_t* op;
  // Enclosing try clause, or NULL for a function boundary.
  const loom_error_clause_t* clause;
  // Symbol of a possibly raising call, or LOOM_SYMBOL_ID_INVALID.
  loom_symbol_id_t callee;
  // A throw that may see an empty error needs a terminal runtime check.
  bool checks_cause;
  // Previous site in discovery order.
  struct loom_error_site_t* previous;
} loom_error_site_t;

// A protected return keeps its operands when structured control is flattened.
// A competing yield can be pruned and rebuilt, so its use is indexed by the
// original identity of the returned owner.
typedef struct loom_error_owner_t {
  // The return operand follows SSA replacements until the edge is lowered.
  const loom_value_id_t* returned;
  // Value shared with any competing moves at discovery.
  loom_value_id_t source;
  // Defining scope ordinal, or UINT32_MAX outside protected regions.
  uint32_t origin;
} loom_error_owner_t;

typedef struct loom_error_move_t {
  // Original identity of a consumed owner.
  loom_value_id_t source;
  // The protected clause containing this use.
  const loom_error_clause_t* clause;
} loom_error_move_t;

typedef struct loom_error_sites_t {
  // Nonlocal transfers in reverse lexical order for each caller symbol.
  loom_error_site_t** callers;
  // Owners returned from a protected clause.
  loom_error_owner_t* owners;
  // Number of returned owners.
  iree_host_size_t owner_count;
  // Competing transfers in callers returning owners.
  loom_error_move_t* moves;
  // Number of competing transfers.
  iree_host_size_t move_count;
} loom_error_sites_t;

typedef struct loom_error_flow_t {
  // Symbol-to-definition index and transitive call graph.
  loom_call_graph_t graph;
  // Functions and their local witnesses, indexed by graph node.
  struct loom_error_function_t* functions;
  // Number of distinct scope ordinals.
  uint32_t scope_count;
  // Protected scopes in reverse preorder, ready for inside-out rewriting.
  loom_error_scope_t* scopes;
} loom_error_flow_t;

// Collects lexical destinations using the declared throws contract of
// each call, independent of its implementation. NULL roots select all bodies.
// Results borrow verified source operations and live in |arena|. Mutation of
// the source or its symbol bindings invalidates the snapshot.
iree_status_t loom_error_flow_build(const loom_module_t* module,
                                    const loom_symbol_id_t* roots,
                                    iree_host_size_t root_count,
                                    iree_arena_allocator_t* arena,
                                    loom_error_flow_t* out_flow);

// During ABI expansion all calls and definitions change together. Solve
// visible throws bodies to a fixed point to elide impossible raise edges,
// retaining the lexical transfers the rewrite needs.
iree_status_t loom_error_flow_build_sites(const loom_module_t* module,
                                          iree_arena_allocator_t* arena,
                                          loom_error_flow_t* out_flow,
                                          loom_error_sites_t* out_sites);

// In a site projection, a counted or condition loop needs the original
// function facts before expansion splits protected control transfers.
bool loom_error_flow_needs_loop_facts(const loom_error_flow_t* flow,
                                      loom_symbol_id_t symbol_id);

// True only for a visible definition whose explicit raised field is
// error.none on every return. Opaque and unmarked callees have no such proof.
bool loom_error_flow_returns_empty_raise(const loom_error_flow_t* flow,
                                         loom_symbol_id_t symbol_id);

// Returns a local escaping site in an admitted definition, or NULL when
// deliberate raises cannot escape. Ordinary error results, terminal failures,
// and suspension have no bearing on this fact.
const loom_op_t* loom_error_flow_escape(const loom_error_flow_t* flow,
                                        loom_symbol_id_t symbol_id);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_ANALYSIS_ERROR_FLOW_H_
