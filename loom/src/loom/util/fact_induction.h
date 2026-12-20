// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Recurrence equations shared by CFG and structured condition-loop facts.

#ifndef LOOM_UTIL_FACT_INDUCTION_H_
#define LOOM_UTIL_FACT_INDUCTION_H_

#include "loom/analysis/loop_domain.h"
#include "loom/ir/ir.h"
#include "loom/ops/op_defs.h"
#include "loom/util/fact_recurrence.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_value_fact_table_t loom_value_fact_table_t;

// Retained control and update semantics of an induction equation.
enum loom_value_fact_induction_flag_bits_e {
  LOOM_VALUE_FACT_INDUCTION_NONE = 0,
  // The literal header condition selects the exit; no backedge executes.
  LOOM_VALUE_FACT_INDUCTION_EXITS_AT_HEADER = 1u << 0,
  // The backedge subtracts the retained step operand instead of adding it.
  LOOM_VALUE_FACT_INDUCTION_SUBTRACT_STEP = 1u << 1,
  // Other exits may retire the loop before its controlling header exit.
  LOOM_VALUE_FACT_INDUCTION_MAY_EXIT_EARLY = 1u << 2,
  // The header guard compares the next state produced by the backedge update
  // instead of the current header argument.
  LOOM_VALUE_FACT_INDUCTION_GUARD_USES_NEXT = 1u << 3,
  // In a two-state structured loop the other argument counts cleared bits.
  LOOM_VALUE_FACT_INDUCTION_COUNTS_BITS = 1u << 4,
};
typedef uint8_t loom_value_fact_induction_flags_t;

// Update family recognized for a controlling loop recurrence.
enum loom_value_fact_induction_update_e {
  // Add or subtract an invariant step under an ordered comparison guard.
  LOOM_VALUE_FACT_INDUCTION_UPDATE_ADDITIVE = 0,
  // Logically shift right by an invariant amount while the state is nonzero.
  LOOM_VALUE_FACT_INDUCTION_UPDATE_SHRUI_TO_ZERO = 1,
  // Clear one low set bit of the nonzero state on every backedge.
  LOOM_VALUE_FACT_INDUCTION_UPDATE_CLEAR_LOWEST_BIT = 2,
};
typedef uint8_t loom_value_fact_induction_update_t;

// A recognized header-tested recurrence. Its inputs are invariant within the
// loop. An additive guard may observe either the current header value or the
// next state produced by the same update. Bit recurrences test the current
// state for zero. Additional exits preserve only the iteration bound.
// The owning fact solver refreshes this equation after semantic edits; numeric
// queries consume current table entries, never cached counts.
typedef struct loom_value_fact_induction_t {
  // Header argument, or INVALID for an unrecognized or literal exit guard.
  loom_value_id_t value;
  // Exact backedge operand for the recognized header argument.
  loom_value_id_t next_value;
  // Value entering the header from outside the loop.
  loom_value_fact_recurrence_operand_t initial_value;
  // Invariant operand tested by the header guard. Bit recurrences retain
  // the literal zero establishing their nonzero continuation guard.
  loom_value_fact_recurrence_operand_t bound;
  // Invariant additive step or logical-right-shift amount. Bit clearing
  // needs no step. A false entry guard alone can establish zero trips.
  loom_value_fact_recurrence_operand_t step;
  // Signedness, direction and inclusivity of an additive guard.
  loom_loop_bound_flags_t bound_flags;
  // Header termination and backedge operation semantics.
  loom_value_fact_induction_flags_t flags;
  // Backedge update family governing numeric evaluation.
  loom_value_fact_induction_update_t update;
} loom_value_fact_induction_t;

// Identifies the outcome of |condition| that precludes another body execution.
// The condition must test the exact backedge value against the header bound.
bool loom_value_fact_induction_final_outcome(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_induction_t* induction, loom_value_id_t condition,
    bool* out_truth);

// Returns the current additive delta, interpreting the retained backedge sign.
// The induction must use the additive update family. Exact deltas retain
// modular i64 bits; ranged deltas use mathematical bounds.
loom_value_facts_t loom_value_fact_induction_step_facts(
    const loom_value_fact_table_t* table,
    const loom_value_fact_induction_t* induction);

// Evaluates a retained recurrence against current facts and target carriers.
// Bounded inputs can establish conservative recurrence envelopes; exact-count
// consumers distinguish those results from constant execution counts.
loom_loop_recurrence_facts_t loom_value_fact_induction_facts(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_induction_t* induction);

// Evaluates each retained equation once. Bounds are exact counts, finite
// maxima, or UINT64_MAX for an unknown count. Only a finite variable count
// needs a precision flag. Both arrays belong to arena and variable_trips is
// NULL when no loop has a finite variable count.
iree_status_t loom_value_fact_induction_trip_bounds(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_induction_t* inductions, iree_host_size_t loop_count,
    iree_arena_allocator_t* arena, const uint64_t** out_bounds,
    const bool** out_variable_trips);

// Recognizes a necessary guard's recurrence at a verified LoopLike boundary.
// The summary owner supplies both normal exits and a structurally implied
// guard with its truth, after computing declared SSA aliases. If the guard
// differs from the selector, the count is an upper bound. Queries consume
// the retained equation.
loom_value_fact_induction_t loom_value_fact_condition_loop_induction(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    loom_loop_like_t loop, loom_loop_like_exits_t exits, loom_value_id_t guard,
    bool guard_truth);

// Builds additive state equations after the loop body has established its SSA
// identities. Counted loops use the body boundary; condition loops use the
// header boundary and its declared forwarding into the body.
iree_status_t loom_value_fact_loop_build_recurrences(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    loom_loop_like_t loop, loom_loop_like_exits_t exits,
    iree_arena_allocator_t* arena, loom_value_fact_recurrence_set_t* out_set);

// Publishes the current equation with the condition region's fact-scope
// lifetime. Recomputing a structured summary replaces the previous equation.
iree_status_t loom_value_fact_table_set_condition_induction(
    loom_value_fact_table_t* table, const loom_region_t* condition_region,
    loom_value_fact_induction_t induction);

// Returns the published equation, or NULL before this region is summarized.
const loom_value_fact_induction_t*
loom_value_fact_table_lookup_condition_induction(
    const loom_value_fact_table_t* table,
    const loom_region_t* condition_region);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_UTIL_FACT_INDUCTION_H_
