// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Dialect-independent loop-domain proofs. Callers supply bound facts or
// concrete integer recurrences; this component owns their numeric semantics.

#ifndef LOOM_ANALYSIS_LOOP_DOMAIN_H_
#define LOOM_ANALYSIS_LOOP_DOMAIN_H_

#include "iree/base/api.h"
#include "loom/ir/facts.h"
#include "loom/ir/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

// Half-open counted range [lower_bound, upper_bound) with a positive step.
// SSA value IDs keep the domain independent of the operation defining it.
typedef struct loom_loop_domain_t {
  // Inclusive lower bound of the counted loop domain.
  loom_value_id_t lower_bound;
  // Exclusive upper bound of the counted loop domain.
  loom_value_id_t upper_bound;
  // Positive step between consecutive induction values.
  loom_value_id_t step;
} loom_loop_domain_t;

// Exact nonempty counted range. The final increment need not be representable.
typedef struct loom_counted_range_t {
  // Initial induction value, inclusive.
  int64_t first;
  // Positive difference between consecutive induction values.
  int64_t step;
  // Positive number of iterations.
  int64_t trip_count;
} loom_counted_range_t;

// Projection of one executed induction onto a linear address. The
// displacement of the lowest-addressed iteration is folded into the base.
typedef struct loom_counted_axis_t {
  // Nonnegative distance in address units between successive offsets.
  int64_t stride;
  // Number of offsets, including the first.
  int64_t count;
} loom_counted_axis_t;

// Projects coefficient*i in either direction. A singleton contributes only
// to |inout_base| and does not need a representable terminal increment.
bool loom_counted_range_project(const loom_counted_range_t* range,
                                int64_t coefficient, int64_t* inout_base,
                                loom_counted_axis_t* out_axis);

// Exact union of equal-width intervals, relative to the lowest address.
typedef struct loom_counted_rows_t {
  // Number of consecutive address units in each row.
  int64_t width;
  // Distance between row starts, or zero for a single dense interval.
  int64_t stride;
  // Start of the final row, inclusive. Zero for a single interval.
  int64_t last_offset;
} loom_counted_rows_t;

// Projects |width| consecutive units over independent axes. Reorders the
// caller's scratch by physical stride. Overlapping intervals can form a
// dense row. Any gaps must repeat uniformly, without enumerating iterations.
bool loom_counted_axes_project_rows(loom_counted_axis_t* axes,
                                    iree_host_size_t axis_count, int64_t width,
                                    loom_counted_rows_t* out_rows);

// Maps each induction value i to |width| consecutive units beginning at
// base + coefficient*i, where width is positive. Succeeds when they cover
// one interval exactly once, in either direction. The result is its lowest
// offset and length. The caller owns bounds relative to the underlying storage.
bool loom_counted_range_dense_interval(const loom_counted_range_t* range,
                                       int64_t base, int64_t coefficient,
                                       int64_t width, int64_t* out_begin,
                                       int64_t* out_length);

// Returns true when every value admitted by the domain facts produces zero
// iterations. The proof requires a positive integer step and lower_bound >=
// upper_bound for the complete fact ranges.
bool loom_loop_domain_proven_empty(loom_value_facts_t lower_bound,
                                   loom_value_facts_t upper_bound,
                                   loom_value_facts_t step);

// Returns true when every value admitted by the domain facts produces at least
// one iteration. The proof requires a positive integer step and lower_bound <
// upper_bound for the complete fact ranges.
bool loom_loop_domain_proven_nonempty(loom_value_facts_t lower_bound,
                                      loom_value_facts_t upper_bound,
                                      loom_value_facts_t step);

// Returns true when every admitted domain executes zero or one iteration. Uses
// the largest bound distance and smallest positive step, without requiring an
// exact step or a representable terminal induction value.
bool loom_loop_domain_proven_at_most_once(loom_value_facts_t lower_bound,
                                          loom_value_facts_t upper_bound,
                                          loom_value_facts_t step);

// Bound comparison semantics for a header-tested integer recurrence.
enum loom_loop_bound_flag_bits_e {
  // Unsigned ascending exclusive comparison: induction value < bound.
  LOOM_LOOP_BOUND_NONE = 0,
  // Use signed two's-complement order for the induction value and bound.
  LOOM_LOOP_BOUND_SIGNED = 1u << 0,
  // Include equality in the continuing comparison (<= or >=).
  LOOM_LOOP_BOUND_INCLUSIVE = 1u << 1,
  // Continue while the induction value > bound instead of < bound.
  LOOM_LOOP_BOUND_DESCENDING = 1u << 2,
};
typedef uint8_t loom_loop_bound_flags_t;

// Counts body executions of a header-tested loop whose backedge adds |step| to
// the induction value. |bound_flags| selects signed/unsigned, ascending/
// descending, and exclusive/inclusive comparison with |bound|. The initial
// value, bound, and additive step are raw carrier bits; only their low
// |bitwidth| bits participate. |bitwidth| is the verified carrier width in
// [1, 64].
//
// A false initial guard proves zero trips independently of the step. Nonempty
// loops require a recurrence advancing toward the bound without wrapping in
// the comparison's ordered carrier domain, including the terminal increment.
// This differs from the mathematical cardinality of a counted range: a finite
// range may still require an overflowing terminal increment in a lowered loop.
// Returns false when this proof cannot establish an exact count; it does not
// imply that the loop is infinite. |out_trip_count| is zero on failure.
bool loom_loop_domain_trip_count(loom_loop_bound_flags_t bound_flags,
                                 uint8_t bitwidth, uint64_t initial_value,
                                 uint64_t bound, uint64_t step,
                                 uint64_t* out_trip_count);

// Precision of a proven body execution count.
enum loom_loop_trip_count_kind_e {
  // No finite execution count is proven.
  LOOM_LOOP_TRIP_COUNT_UNKNOWN = 0,
  // The count is an inclusive upper bound, without a positive lower bound.
  LOOM_LOOP_TRIP_COUNT_BOUNDED,
  // Every represented execution has exactly the supplied count.
  LOOM_LOOP_TRIP_COUNT_EXACT,
};
typedef uint8_t loom_loop_trip_count_kind_t;

// Source-integer facts for a recurrence over a finite loop domain.
typedef struct loom_loop_recurrence_facts_t {
  // Inclusive range of all header observations, including the exit state.
  // Unknown when the source-integer recurrence is unproven.
  loom_value_facts_t values;
  // Inclusive range observed on entry to the body, excluding the terminal
  // value. Unknown for zero trips or an unproven source-integer recurrence.
  loom_value_facts_t body_values;
  // Range of exit states, including zero-trip exits. A sole exit can fix
  // the final state even when the trip count varies. Additional exits must
  // include the intervening header observations.
  loom_value_facts_t exit_value;
  // Maximum body execution count for BOUNDED, exact count for EXACT, and zero
  // for UNKNOWN. A proven zero maximum is represented as EXACT.
  uint64_t trip_count;
  // Count precision, independent of whether source-integer ranges are proven.
  loom_loop_trip_count_kind_t trip_count_kind;
} loom_loop_recurrence_facts_t;

// Proves the finite recurrence produced by a header-tested loop that continues
// while its current fixed-width integer state is nonzero and updates that
// state with a logical right shift. |shift| must be one exact amount in
// [1, bitwidth); otherwise no execution count or ranges are proven.
//
// Exact initial values produce exact execution counts. Ranged initial values
// produce an inclusive upper bound derived from the greatest possible active
// bit. Header facts include the terminal zero, body facts contain only nonzero
// observations, and the exit is exactly zero. Inputs and results use Loom's
// signed fact representation for the |bitwidth|-bit raw carrier.
loom_loop_recurrence_facts_t loom_loop_domain_shrui_to_zero_recurrence_facts(
    uint8_t bitwidth, loom_value_facts_t initial_values,
    loom_value_facts_t shift);

// While x != 0, x & (x - 1) clears exactly its lowest set bit. The body
// executes popcount(initial) times and the sole exit observes zero. Ranged
// inputs bound the count by the number of potentially active bit positions.
loom_loop_recurrence_facts_t loom_loop_domain_clear_lowest_bit_facts(
    uint8_t bitwidth, loom_value_facts_t initial_values);

// Evaluates initial_values + iteration * step for the supplied exact trip
// count. |initial_values| contains integer range and divisibility facts. The
// header includes iterations [0, trip_count], the body [0, trip_count), and
// the exit only trip_count. A zero-trip body has unknown facts.
//
// Returns true when every represented initial value and every resulting state
// fit the mathematical signed i64 source domain. On failure all three ranges
// are unknown; the supplied trip count remains known. The result retains only
// numeric range and divisibility facts, not context-local extensions or
// distribution. This proof neither establishes a loop's trip count nor selects
// overflow semantics. Target-carrier representability remains with the caller.
bool loom_loop_domain_additive_recurrence_facts(
    loom_value_facts_t initial_values, int64_t step, uint64_t trip_count,
    loom_loop_recurrence_facts_t* out_facts);

// Evaluates the same finite recurrence for an invariant integer step with
// range and divisibility facts. Every combination of initial value and step
// must fit; correlations between them are not represented. The endpoints bound
// the range, while step.known_divisor covers the admitted interior values.
// Exact steps use additive_recurrence_facts directly, and a zero-trip loop does
// not require a known step. Failure and output scope match that evaluator.
bool loom_loop_domain_additive_range_facts(
    loom_value_facts_t initial_values, loom_value_facts_t step,
    uint64_t trip_count, loom_loop_recurrence_facts_t* out_facts);

// Proves execution counts and source-integer ranges for a header-tested loop.
// Exact initial and bound values use trip_count's raw-carrier semantics. Ranged
// operands must fit the carrier without truncation and describe contiguous
// comparison-order intervals. Nonempty ranged loops require an exact step
// matching the selected direction and prove every possible terminal increment
// remains in the carrier. A descending step is a negative additive delta,
// including INT64_MIN when the carrier can represent it.
// An unsigned operand range crossing the sign discontinuity is unproven.
//
// Count knowledge does not imply source-integer ranges: unsigned order can
// cross the sign bit, and a modular increment can have the opposite source
// sign. Source ranges require representable signed initial values and deltas
// matching the selected direction. A bounded count's exit range is its whole
// header envelope. A zero-trip header and exit contain only the initial values;
// no body range is established, and the proof does not require a known step.
loom_loop_recurrence_facts_t loom_loop_domain_recurrence_facts(
    loom_loop_bound_flags_t bound_flags, uint8_t bitwidth,
    loom_value_facts_t initial_values, loom_value_facts_t bounds,
    loom_value_facts_t step);

// Proves a recurrence whose header guard compares the next state after one
// application of |step|. Body and exit ranges remain observations of the
// carried header value; only execution-count evaluation is advanced. Exact
// operands use carrier-modular addition, while ranged operands must establish
// a contiguous advanced interval without carrier truncation.
loom_loop_recurrence_facts_t loom_loop_domain_next_guard_recurrence_facts(
    loom_loop_bound_flags_t bound_flags, uint8_t bitwidth,
    loom_value_facts_t initial_values, loom_value_facts_t bounds,
    loom_value_facts_t step);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_ANALYSIS_LOOP_DOMAIN_H_
