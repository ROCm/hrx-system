// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Symbolic linear expressions over Loom SSA values.
//
// The representation is intentionally narrow and exact:
//
//   constant + sum(coefficient_i * %value_i)
//
// Terms are normalized by value ID, duplicate terms are combined, and zero
// coefficients are removed. Unsupported or nonlinear producer ops do not make
// analysis fail; the defining SSA result remains a symbolic variable and range
// facts stay attached. This lets consumers such as view alias analysis prove
// the common affine cases while preserving a conservative escape hatch.
// Integer and address casts expand through their input only when its range
// proves the cast preserves numeric value; truncation and unsigned
// reinterpretation otherwise retain the cast result as a symbolic variable.
// Fixed-width arithmetic expands only when its mathematical range fits the
// result domain or an explicit no-signed-wrap contract permits the relation.
// Unsigned offset arithmetic likewise must fit its selected carrier. Left
// shifts additionally require a valid exact shift amount.
// Potentially wrapping results remain independent symbols, so integer-order
// proofs cannot cancel arithmetic across a modular boundary. A separate
// optional congruence retains periodic relationships for disjointness queries
// without weakening these exact-expression and materialization contracts.
// Memoized summaries also retain exact nonnegative quotient/remainder
// projections for numeric equality and coordinate evaluation. The original
// quotient or remainder remains the materialized SSA term.
// Exact products similarly retain factor identities for numeric proofs without
// replacing materialized terms or distributing affine sums.
//
// Storage is caller-owned. The context memoizes value-to-expression queries and
// owns a reusable scratch term buffer so fixed-point analyses can query without
// allocating on every comparison. Reset the context memo when the module,
// fact table, or active condition fact set changes.

#ifndef LOOM_ANALYSIS_SYMBOLIC_EXPR_H_
#define LOOM_ANALYSIS_SYMBOLIC_EXPR_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/analysis/condition_fact_scope.h"
#include "loom/ir/facts.h"
#include "loom/ir/ir.h"
#include "loom/ir/module.h"
#include "loom/util/fact_observation.h"
#include "loom/util/fact_table.h"

#ifdef __cplusplus
extern "C" {
#endif

// Default cap on terms retained in one symbolic expression.
#define LOOM_SYMBOLIC_EXPR_DEFAULT_TERM_LIMIT 64

typedef struct loom_symbolic_expr_memo_entry_t loom_symbolic_expr_memo_entry_t;
typedef struct loom_symbolic_expr_memo_chunk_t loom_symbolic_expr_memo_chunk_t;
typedef struct loom_symbolic_expr_materialization_t
    loom_symbolic_expr_materialization_t;
typedef struct loom_symbolic_congruence_t loom_symbolic_congruence_t;
typedef struct loom_symbolic_projection_t loom_symbolic_projection_t;
typedef struct loom_symbolic_product_t loom_symbolic_product_t;
typedef struct loom_integer_cast_t loom_integer_cast_t;
typedef struct loom_cfg_value_identity_table_t loom_cfg_value_identity_table_t;
// A single coefficient times an SSA value.
typedef struct loom_symbolic_term_t {
  // Signed coefficient multiplying value_id.
  int64_t coefficient;

  // SSA value used for algebraic identity and cancellation.
  loom_value_id_t value_id;

  // Equal SSA value preserving scoped relation provenance for fact queries,
  // scaled predicate proofs, and value replacement. Normalized terms always
  // have a valid value ID.
  loom_value_id_t relation_value_id;
} loom_symbolic_term_t;

// Flags describing which parts of a symbolic expression are usable.
enum loom_symbolic_expr_flag_bits_e {
  // The expression's terms exactly model the represented value.
  LOOM_SYMBOLIC_EXPR_FLAG_LINEAR = 1u << 0,

  // Canonical terms do not independently carry all complete-expression facts;
  // relation_value_id exactly materializes the fact-bearing value.
  LOOM_SYMBOLIC_EXPR_FLAG_RELATION_VALUE = 1u << 1,
};
typedef uint32_t loom_symbolic_expr_flags_t;

// A normalized symbolic linear expression with conservative value facts.
typedef struct loom_symbolic_expr_t {
  // Constant term in the expression.
  int64_t constant;

  // Normalized term array owned by the symbolic expression context arena.
  const loom_symbolic_term_t* terms;

  // Number of entries in terms.
  iree_host_size_t term_count;

  // Conservative facts for the expression value.
  loom_value_facts_t facts;

  // Bitfield of loom_symbolic_expr_flag_bits_e.
  loom_symbolic_expr_flags_t flags;

  // Equal SSA value retaining facts unavailable from independent canonical
  // terms in a completed expression. Meaningful only with
  // LOOM_SYMBOLIC_EXPR_FLAG_RELATION_VALUE.
  loom_value_id_t relation_value_id;

  // Optional producer-owned modular guarantee in addition to the exact terms.
  // This never substitutes for an exact address or integer-order expression.
  const loom_symbolic_congruence_t* congruence;
} loom_symbolic_expr_t;

// Stable summary for one analyzed SSA value.
typedef struct loom_symbolic_expr_summary_t {
  // Normalized symbolic expression for the value.
  loom_symbolic_expr_t expression;

  // SSA value exactly materializing expression's nonconstant terms, or
  // LOOM_VALUE_ID_INVALID when no such value was retained during expansion.
  loom_value_id_t materialized_dynamic_value_id;

  // Shared SSA value exactly materializing a strict, constant-free subset of
  // expression terms, or LOOM_VALUE_ID_INVALID when none was retained.
  loom_value_id_t materialized_component_value_id;

  // Optional exact digit function for this value. Materialized expression
  // terms remain unchanged; proof consumers may query this retained relation.
  const loom_symbolic_projection_t* projection;

  // Optional exact signed or unsigned interpretation of source payload bits.
  // Materialized expression terms remain unchanged.
  const loom_integer_cast_t* integer_cast;
} loom_symbolic_expr_summary_t;

// Memoized condition-refined facts for one SSA value. This state is owned by
// loom_symbolic_expr_context_t and retained across context resets.
typedef struct loom_symbolic_expr_condition_fact_memo_entry_t {
  // Memo state: zero is empty, one is visiting, and two is ready.
  uint8_t state;

  // Maximum producer depth represented by facts.
  uint8_t depth;

  // Cached facts when state is ready.
  loom_value_facts_t facts;
} loom_symbolic_expr_condition_fact_memo_entry_t;

typedef struct loom_symbolic_scope_t loom_symbolic_scope_t;

// Per-analysis state for symbolic expression queries.
typedef struct loom_symbolic_expr_context_t {
  // Module containing SSA value definitions queried by the context.
  const loom_module_t* module;

  // Optional active domain mapping module value IDs to compact local ordinals.
  loom_local_value_domain_t* value_domain;

  // Private compact indexing for a hypothetical proof, or NULL for the
  // canonical context's ordinary module/local-domain indexing.
  loom_symbolic_scope_t* scoped_storage;

  // Dense facts used to seed ranges, exact constants, and divisibility.
  const loom_value_fact_table_t* fact_table;
#ifndef NDEBUG
  // Captured fact generation; resetting the memo retires its dependent results.
  loom_value_fact_observation_t fact_observation;
#endif

  // Optional direct CFG representatives for block argument expansion.
  const loom_cfg_value_identity_table_t* value_identities;

  // Optional lexical condition scope applied during branch-sensitive proofs.
  // Reset the context after changing this pointer or referenced facts.
  const loom_condition_fact_scope_t* condition_scope;

  // Reusable traversal state for branch-sensitive fact queries.
  loom_condition_query_t condition_query;

  // Arena used for memo entries, retained term arrays, and scratch growth.
  iree_arena_allocator_t* arena;

  // Maximum number of terms retained before degrading to facts-only.
  iree_host_size_t maximum_term_count;

  // Live memo payloads reused across resets. Index cells are invalidated at
  // reset; payload chunks retain their high-water capacity.
  struct {
    // Stable live entry by storage ordinal, or NULL when absent.
    loom_symbolic_expr_memo_entry_t** entries;
    // Number of initialized ordinal index cells.
    iree_host_size_t capacity;
    // First reusable chunk containing entries and their owning ordinals.
    loom_symbolic_expr_memo_chunk_t* first;
    // Chunk containing the live tail, used only while count is nonzero.
    loom_symbolic_expr_memo_chunk_t* current;
    // Number of initialized payload slots in the current epoch.
    uint32_t count;
  } memo;

  // Sparse materialization pairs owned by READY_COMPONENT memo entries. Most
  // expressions need no row and retain the compact base memo payload.
  struct {
    // Arena-owned records indexed by READY_COMPONENT memo entries.
    loom_symbolic_expr_materialization_t* values;
    // Number of records populated in the current epoch.
    iree_host_size_t count;
    // Allocated record count, retained across context resets.
    iree_host_size_t capacity;
  } materializations;

  // Exact digit proofs owned by this context. Only projected values allocate
  // records; their memo slots retain indices into this array.
  struct {
    // Arena-owned records; growth preserves previously returned summaries.
    loom_symbolic_projection_t* values;
    // Number of records populated in the current epoch.
    iree_host_size_t count;
    // Allocated record count, retained across context resets.
    iree_host_size_t capacity;
  } projections;

  // Exact integer cast functions owned by this context. Only casts that are
  // not numeric identities allocate records; their memo slots retain indices.
  struct {
    // Arena-owned records; growth preserves previously returned summaries.
    loom_integer_cast_t* values;
    // Number of records populated in the current epoch.
    iree_host_size_t count;
    // Allocated record count, retained across context resets.
    iree_host_size_t capacity;
  } integer_casts;

  // Exact products owned by this context. Their memo slots retain indices into
  // this sparse array without widening every memoized value.
  struct {
    // Arena-owned records; growth preserves previously returned summaries.
    loom_symbolic_product_t* values;
    // Number of records populated in the current epoch.
    iree_host_size_t count;
    // Allocated record count, retained across context resets.
    iree_host_size_t capacity;
  } products;

  // Condition-refined fact memo entries indexed by storage ordinal.
  loom_symbolic_expr_condition_fact_memo_entry_t* condition_fact_memo_entries;

  // Allocated condition-refined fact memo entry count.
  iree_host_size_t condition_fact_memo_capacity;

  // Storage ordinals whose condition-fact memo entries are live.
  loom_value_ordinal_t* touched_condition_fact_memo_ordinals;

  // Number of populated entries in touched_condition_fact_memo_ordinals.
  iree_host_size_t touched_condition_fact_memo_ordinal_count;

  // Allocated entry count in touched_condition_fact_memo_ordinals.
  iree_host_size_t touched_condition_fact_memo_ordinal_capacity;

  // Reusable term buffer for normalization and comparison.
  loom_symbolic_term_t* scratch_terms;

  // Allocated scratch term count.
  iree_host_size_t scratch_term_capacity;
} loom_symbolic_expr_context_t;

static inline bool loom_symbolic_expr_is_linear(
    const loom_symbolic_expr_t* expression) {
  return iree_any_bit_set(expression->flags, LOOM_SYMBOLIC_EXPR_FLAG_LINEAR);
}

static inline bool loom_symbolic_expr_is_constant(
    const loom_symbolic_expr_t* expression) {
  return loom_symbolic_expr_is_linear(expression) &&
         expression->term_count == 0;
}

static inline bool loom_symbolic_expr_has_relation_value(
    const loom_symbolic_expr_t* expression) {
  return iree_any_bit_set(expression->flags,
                          LOOM_SYMBOLIC_EXPR_FLAG_RELATION_VALUE);
}

// Initializes a symbolic expression context. The caller owns |arena| and may
// reset it only after all expressions produced by this context are dead. When
// provided, |value_domain| must remain acquired for the context lifetime and
// may be extended by queries that encounter rewrite-created values.
void loom_symbolic_expr_context_initialize(
    const loom_module_t* module, loom_local_value_domain_t* value_domain,
    const loom_value_fact_table_t* fact_table, iree_arena_allocator_t* arena,
    loom_symbolic_expr_context_t* out_context);

// Clears memoized expressions and condition-refined facts while retaining
// scratch and memo capacity. Invalidates every summary and borrowed record
// from this context. The owner resets after changing source facts or scope;
// speculative proofs preserve the owner's epoch.
void loom_symbolic_expr_context_reset(loom_symbolic_expr_context_t* context);

// Copies a previously computed value summary without expanding |value_id| or
// mutating the context. Returns false when the value has not been computed
// since the last reset.
bool loom_symbolic_expr_context_try_lookup_summary(
    const loom_symbolic_expr_context_t* context, loom_value_id_t value_id,
    loom_symbolic_expr_summary_t* out_summary);

// If both retained bounds have the form a*x + c with the same a*x,
// returns that common term and the two constant offsets. The term is
// borrowed until context reset. Missing or incomparable bounds return NULL.
const loom_symbolic_term_t* loom_symbolic_expr_lookup_relative_bounds(
    const loom_symbolic_expr_context_t* context, loom_value_id_t lower_bound,
    loom_value_id_t upper_bound, int64_t* out_lower, int64_t* out_upper);

// Returns the retained exact digit proof for an expression containing one
// unscaled SSA term and no constant. Reads its canonical term's memo entry;
// does not expand source IR or allocate storage.
const loom_symbolic_projection_t* loom_symbolic_expr_lookup_projection(
    const loom_symbolic_expr_context_t* context,
    const loom_symbolic_expr_t* expression);

// Returns the retained integer-cast function for |value_id|, or NULL when the
// value has no such proof in the current context epoch. Does not expand source
// IR or allocate storage.
const loom_integer_cast_t* loom_symbolic_expr_lookup_integer_cast(
    const loom_symbolic_expr_context_t* context, loom_value_id_t value_id);

// Returns the exact product retained for a canonical expression term, or NULL
// when no product was computed in this epoch. Does not expand source IR or
// allocate storage; constant scaling stays in the expression's coefficient.
const loom_symbolic_product_t* loom_symbolic_expr_lookup_product(
    const loom_symbolic_expr_context_t* context, loom_value_id_t value_id);

// Constructs a facts-only expression. This is the conservative result for
// unsupported nonlinear arithmetic when no precise SSA variable is available.
void loom_symbolic_expr_unknown(loom_value_facts_t facts,
                                loom_symbolic_expr_t* out_expression);

// Constructs an exact constant expression.
void loom_symbolic_expr_constant(int64_t value,
                                 loom_symbolic_expr_t* out_expression);

// Retains an expression and its term/congruence storage in |arena|. Captured
// variable identities keep their original evaluation namespace; the source
// context and its arena may expire after this copy.
iree_status_t loom_symbolic_expr_clone(const loom_symbolic_expr_t* input,
                                       iree_arena_allocator_t* arena,
                                       loom_symbolic_expr_t* output);

// Constructs an exact symbolic variable expression for |value_id| using any
// facts available in the context.
iree_status_t loom_symbolic_expr_value(loom_symbolic_expr_context_t* context,
                                       loom_value_id_t value_id,
                                       loom_symbolic_expr_t* out_expression);

// Returns the memoized symbolic expression for an SSA value.
iree_status_t loom_symbolic_expr_from_value(
    loom_symbolic_expr_context_t* context, loom_value_id_t value_id,
    loom_symbolic_expr_t* out_expression);

// Computes left + right.
iree_status_t loom_symbolic_expr_add(
    loom_symbolic_expr_context_t* context,
    const loom_symbolic_expr_t* left_expression,
    const loom_symbolic_expr_t* right_expression,
    loom_symbolic_expr_t* out_expression);

// Computes left - right.
iree_status_t loom_symbolic_expr_sub(
    loom_symbolic_expr_context_t* context,
    const loom_symbolic_expr_t* left_expression,
    const loom_symbolic_expr_t* right_expression,
    loom_symbolic_expr_t* out_expression);

// Computes expression * multiplier.
iree_status_t loom_symbolic_expr_mul_i64(loom_symbolic_expr_context_t* context,
                                         const loom_symbolic_expr_t* expression,
                                         int64_t multiplier,
                                         loom_symbolic_expr_t* out_expression);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_ANALYSIS_SYMBOLIC_EXPR_H_
