// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/internal/math.h"
#include "loom/ir/facts.h"

//===----------------------------------------------------------------------===//
// Transfer functions: min / max
//===----------------------------------------------------------------------===//

static void loom_value_facts_extrema_range(const loom_value_facts_t* lhs,
                                           const loom_value_facts_t* rhs,
                                           int64_t lo, int64_t hi,
                                           loom_value_facts_t* out) {
  *out =
      loom_value_facts_make(lo, hi, loom_value_facts_common_divisor(lhs, rhs));
  out->flags |= loom_value_facts_common_integer_predicates(lhs, rhs);
  loom_value_facts_propagate_binary_distribution(*lhs, *rhs, out);
}

static void loom_value_facts_minimum_range(const loom_value_facts_t* lhs,
                                           const loom_value_facts_t* rhs,
                                           loom_value_facts_t* out) {
  loom_value_facts_extrema_range(lhs, rhs,
                                 iree_min(lhs->range_lo, rhs->range_lo),
                                 iree_min(lhs->range_hi, rhs->range_hi), out);
}

static void loom_value_facts_maximum_range(const loom_value_facts_t* lhs,
                                           const loom_value_facts_t* rhs,
                                           loom_value_facts_t* out) {
  loom_value_facts_extrema_range(lhs, rhs,
                                 iree_max(lhs->range_lo, rhs->range_lo),
                                 iree_max(lhs->range_hi, rhs->range_hi), out);
}

void loom_value_facts_minsi(const loom_value_facts_t* lhs,
                            const loom_value_facts_t* rhs, int32_t bit_count,
                            loom_value_facts_t* out) {
  const loom_value_facts_t lhs_facts = *lhs;
  const loom_value_facts_t rhs_facts = *rhs;
  // Boolean facts store true as 1, while signed i1 orders it below false.
  if (bit_count == 1) {
    loom_value_facts_maximum_range(&lhs_facts, &rhs_facts, out);
  } else {
    loom_value_facts_minimum_range(&lhs_facts, &rhs_facts, out);
  }
}

void loom_value_facts_maxsi(const loom_value_facts_t* lhs,
                            const loom_value_facts_t* rhs, int32_t bit_count,
                            loom_value_facts_t* out) {
  const loom_value_facts_t lhs_facts = *lhs;
  const loom_value_facts_t rhs_facts = *rhs;
  if (bit_count == 1) {
    loom_value_facts_minimum_range(&lhs_facts, &rhs_facts, out);
  } else {
    loom_value_facts_maximum_range(&lhs_facts, &rhs_facts, out);
  }
}

static void loom_value_facts_unsigned_extrema(loom_value_facts_t lhs,
                                              loom_value_facts_t rhs,
                                              bool minimum,
                                              loom_value_facts_t* out) {
  // Signed and unsigned order agree within either signed half.
  if ((lhs.range_lo >= 0 && rhs.range_lo >= 0) ||
      (lhs.range_hi < 0 && rhs.range_hi < 0)) {
    if (minimum) {
      loom_value_facts_minimum_range(&lhs, &rhs, out);
    } else {
      loom_value_facts_maximum_range(&lhs, &rhs, out);
    }
    return;
  }
  // A nonnegative operand caps an unsigned minimum. A negative operand
  // floors an unsigned maximum. If its peer crosses zero, the result can
  // extend to the edge of that half (0 or -1), but never out of it.
  const bool lhs_bounds = minimum ? lhs.range_lo >= 0 : lhs.range_hi < 0;
  const bool rhs_bounds = minimum ? rhs.range_lo >= 0 : rhs.range_hi < 0;
  if (lhs_bounds || rhs_bounds) {
    const loom_value_facts_t* bound = lhs_bounds ? &lhs : &rhs;
    const loom_value_facts_t* peer = lhs_bounds ? &rhs : &lhs;
    if (minimum ? peer->range_hi < 0 : peer->range_lo >= 0) {
      *out = *bound;
      return;
    }
    loom_value_facts_extrema_range(&lhs, &rhs, minimum ? 0 : bound->range_lo,
                                   minimum ? bound->range_hi : -1, out);
    return;
  }
  loom_value_facts_extrema_range(&lhs, &rhs,
                                 iree_min(lhs.range_lo, rhs.range_lo),
                                 iree_max(lhs.range_hi, rhs.range_hi), out);
}

void loom_value_facts_minui(const loom_value_facts_t* lhs,
                            const loom_value_facts_t* rhs,
                            loom_value_facts_t* out) {
  loom_value_facts_unsigned_extrema(*lhs, *rhs, true, out);
}

void loom_value_facts_maxui(const loom_value_facts_t* lhs,
                            const loom_value_facts_t* rhs,
                            loom_value_facts_t* out) {
  loom_value_facts_unsigned_extrema(*lhs, *rhs, false, out);
}
