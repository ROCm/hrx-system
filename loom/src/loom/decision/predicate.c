// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/decision/predicate.h"

#include "loom/ir/float_facts.h"
#include "loom/ir/float_format.h"

static loom_decision_truth_t loom_decision_truth_from_bool(bool value) {
  return value ? LOOM_DECISION_TRUTH_TRUE : LOOM_DECISION_TRUTH_FALSE;
}

static bool loom_decision_operands_have_same_identity(
    const loom_decision_predicate_operand_t* lhs,
    const loom_decision_predicate_operand_t* rhs) {
  return lhs->identity != LOOM_DECISION_OPERAND_IDENTITY_NONE &&
         lhs->identity == rhs->identity;
}

static bool loom_decision_facts_are_exact_zero(loom_value_facts_t facts) {
  int64_t value = 0;
  return loom_value_facts_as_exact_i64(facts, &value) && value == 0;
}

// Converts one sign-stable fact interval into monotonically ordered unsigned
// carrier payloads. A signed interval crossing zero represents two disjoint
// unsigned intervals and cannot be bounded without losing information.
static bool loom_decision_predicate_unsigned_bounds(loom_value_facts_t facts,
                                                    uint64_t* out_lower,
                                                    uint64_t* out_upper) {
  if (loom_value_facts_is_float(facts) ||
      (facts.range_lo < 0 && facts.range_hi >= 0)) {
    return false;
  }
  *out_lower = (uint64_t)facts.range_lo;
  *out_upper = (uint64_t)facts.range_hi;
  return true;
}

static loom_decision_truth_t loom_decision_predicate_evaluate_unsigned_relation(
    loom_predicate_kind_t predicate_kind,
    const loom_decision_predicate_operand_t* lhs,
    const loom_decision_predicate_operand_t* rhs) {
  if (loom_decision_operands_have_same_identity(lhs, rhs)) {
    switch (predicate_kind) {
      case LOOM_PREDICATE_ULE:
      case LOOM_PREDICATE_UGE:
        return LOOM_DECISION_TRUTH_TRUE;
      case LOOM_PREDICATE_ULT:
      case LOOM_PREDICATE_UGT:
        return LOOM_DECISION_TRUTH_FALSE;
      default:
        IREE_ASSERT_UNREACHABLE("expected an unsigned relation predicate");
        IREE_BUILTIN_UNREACHABLE();
    }
  }

  uint64_t lhs_lower = 0;
  uint64_t lhs_upper = 0;
  uint64_t rhs_lower = 0;
  uint64_t rhs_upper = 0;
  if (!loom_decision_predicate_unsigned_bounds(lhs->facts, &lhs_lower,
                                               &lhs_upper) ||
      !loom_decision_predicate_unsigned_bounds(rhs->facts, &rhs_lower,
                                               &rhs_upper)) {
    return LOOM_DECISION_TRUTH_UNKNOWN;
  }
  switch (predicate_kind) {
    case LOOM_PREDICATE_ULT:
      if (lhs_upper < rhs_lower) {
        return LOOM_DECISION_TRUTH_TRUE;
      }
      if (lhs_lower >= rhs_upper) {
        return LOOM_DECISION_TRUTH_FALSE;
      }
      return LOOM_DECISION_TRUTH_UNKNOWN;
    case LOOM_PREDICATE_ULE:
      if (lhs_upper <= rhs_lower) {
        return LOOM_DECISION_TRUTH_TRUE;
      }
      if (lhs_lower > rhs_upper) {
        return LOOM_DECISION_TRUTH_FALSE;
      }
      return LOOM_DECISION_TRUTH_UNKNOWN;
    case LOOM_PREDICATE_UGT:
      if (lhs_lower > rhs_upper) {
        return LOOM_DECISION_TRUTH_TRUE;
      }
      if (lhs_upper <= rhs_lower) {
        return LOOM_DECISION_TRUTH_FALSE;
      }
      return LOOM_DECISION_TRUTH_UNKNOWN;
    case LOOM_PREDICATE_UGE:
      if (lhs_lower >= rhs_upper) {
        return LOOM_DECISION_TRUTH_TRUE;
      }
      if (lhs_upper < rhs_lower) {
        return LOOM_DECISION_TRUTH_FALSE;
      }
      return LOOM_DECISION_TRUTH_UNKNOWN;
    default:
      IREE_ASSERT_UNREACHABLE("expected an unsigned relation predicate");
      IREE_BUILTIN_UNREACHABLE();
  }
}

static IREE_ATTRIBUTE_ALWAYS_INLINE loom_decision_truth_t
loom_decision_predicate_evaluate_integer_relation(
    loom_predicate_kind_t predicate_kind,
    const loom_decision_predicate_operand_t* lhs,
    const loom_decision_predicate_operand_t* rhs) {
  if (loom_decision_operands_have_same_identity(lhs, rhs)) {
    switch (predicate_kind) {
      case LOOM_PREDICATE_EQ:
      case LOOM_PREDICATE_LE:
      case LOOM_PREDICATE_GE:
        return LOOM_DECISION_TRUTH_TRUE;
      case LOOM_PREDICATE_NE:
      case LOOM_PREDICATE_LT:
      case LOOM_PREDICATE_GT:
        return LOOM_DECISION_TRUTH_FALSE;
      default:
        IREE_ASSERT_UNREACHABLE("expected an integer relation predicate");
        IREE_BUILTIN_UNREACHABLE();
    }
  }

  switch (predicate_kind) {
    case LOOM_PREDICATE_EQ:
      if ((loom_value_facts_is_non_zero(lhs->facts) &&
           loom_decision_facts_are_exact_zero(rhs->facts)) ||
          (loom_value_facts_is_non_zero(rhs->facts) &&
           loom_decision_facts_are_exact_zero(lhs->facts))) {
        return LOOM_DECISION_TRUTH_FALSE;
      }
      if (lhs->facts.range_lo == lhs->facts.range_hi &&
          rhs->facts.range_lo == rhs->facts.range_hi &&
          lhs->facts.range_lo == rhs->facts.range_lo) {
        return LOOM_DECISION_TRUTH_TRUE;
      }
      if (lhs->facts.range_hi < rhs->facts.range_lo ||
          rhs->facts.range_hi < lhs->facts.range_lo) {
        return LOOM_DECISION_TRUTH_FALSE;
      }
      return LOOM_DECISION_TRUTH_UNKNOWN;
    case LOOM_PREDICATE_NE:
      if ((loom_value_facts_is_non_zero(lhs->facts) &&
           loom_decision_facts_are_exact_zero(rhs->facts)) ||
          (loom_value_facts_is_non_zero(rhs->facts) &&
           loom_decision_facts_are_exact_zero(lhs->facts))) {
        return LOOM_DECISION_TRUTH_TRUE;
      }
      if (lhs->facts.range_hi < rhs->facts.range_lo ||
          rhs->facts.range_hi < lhs->facts.range_lo) {
        return LOOM_DECISION_TRUTH_TRUE;
      }
      if (lhs->facts.range_lo == lhs->facts.range_hi &&
          rhs->facts.range_lo == rhs->facts.range_hi &&
          lhs->facts.range_lo == rhs->facts.range_lo) {
        return LOOM_DECISION_TRUTH_FALSE;
      }
      return LOOM_DECISION_TRUTH_UNKNOWN;
    case LOOM_PREDICATE_LT:
      if (lhs->facts.range_hi < rhs->facts.range_lo) {
        return LOOM_DECISION_TRUTH_TRUE;
      }
      if (lhs->facts.range_lo >= rhs->facts.range_hi) {
        return LOOM_DECISION_TRUTH_FALSE;
      }
      return LOOM_DECISION_TRUTH_UNKNOWN;
    case LOOM_PREDICATE_LE:
      if (lhs->facts.range_hi <= rhs->facts.range_lo) {
        return LOOM_DECISION_TRUTH_TRUE;
      }
      if (lhs->facts.range_lo > rhs->facts.range_hi) {
        return LOOM_DECISION_TRUTH_FALSE;
      }
      return LOOM_DECISION_TRUTH_UNKNOWN;
    case LOOM_PREDICATE_GT:
      if (lhs->facts.range_lo > rhs->facts.range_hi) {
        return LOOM_DECISION_TRUTH_TRUE;
      }
      if (lhs->facts.range_hi <= rhs->facts.range_lo) {
        return LOOM_DECISION_TRUTH_FALSE;
      }
      return LOOM_DECISION_TRUTH_UNKNOWN;
    case LOOM_PREDICATE_GE:
      if (lhs->facts.range_lo >= rhs->facts.range_hi) {
        return LOOM_DECISION_TRUTH_TRUE;
      }
      if (lhs->facts.range_hi < rhs->facts.range_lo) {
        return LOOM_DECISION_TRUTH_FALSE;
      }
      return LOOM_DECISION_TRUTH_UNKNOWN;
    default:
      IREE_ASSERT_UNREACHABLE("expected an integer relation predicate");
      IREE_BUILTIN_UNREACHABLE();
  }
}

// Signed ranks collapse both zeros and compare subnormals independently of
// the host floating-point mode. Numeric intervals can then use the same
// relation evaluator as integer predicates.
static int64_t loom_decision_float_rank(int64_t bits) {
  return bits < 0 ? INT64_MIN - bits : bits;
}

static loom_decision_predicate_operand_t loom_decision_float_ranks(
    const loom_decision_predicate_operand_t* operand) {
  const loom_float_interval_t interval =
      loom_value_facts_float_interval(LOOM_SCALAR_TYPE_F64, &operand->facts);
  loom_decision_predicate_operand_t ranks = {
      .facts =
          loom_value_facts_make(loom_decision_float_rank(interval.lower),
                                loom_decision_float_rank(interval.upper), 1),
      .identity = operand->identity,
  };
  ranks.facts.flags |= operand->facts.flags & LOOM_VALUE_FACT_NON_ZERO;
  return ranks;
}

static loom_decision_truth_t loom_decision_predicate_evaluate_float_relation(
    loom_predicate_kind_t kind, const loom_decision_predicate_operand_t* lhs,
    const loom_decision_predicate_operand_t* rhs) {
  const loom_decision_truth_t unordered =
      loom_decision_truth_from_bool(kind == LOOM_PREDICATE_NE);
  if (loom_value_facts_is_nan(lhs->facts) ||
      loom_value_facts_is_nan(rhs->facts)) {
    return unordered;
  }
  if (!loom_value_facts_is_float(lhs->facts)) {
    const loom_decision_predicate_operand_t* tmp = lhs;
    lhs = rhs;
    rhs = tmp;
    kind = loom_predicate_swap_relation(kind);
  }
  const loom_decision_predicate_operand_t left_ranks =
      loom_decision_float_ranks(lhs);
  loom_decision_predicate_operand_t right_ranks;
  bool may_be_unordered = !loom_value_facts_is_not_nan(lhs->facts);
  if (loom_value_facts_is_float(rhs->facts)) {
    right_ranks = loom_decision_float_ranks(rhs);
    const bool rhs_may_be_nan = !loom_value_facts_is_not_nan(rhs->facts);
    may_be_unordered = loom_decision_operands_have_same_identity(lhs, rhs)
                           ? may_be_unordered && rhs_may_be_nan
                           : may_be_unordered || rhs_may_be_nan;
  } else {
    int64_t literal;
    if (!loom_value_facts_as_exact_i64(rhs->facts, &literal)) {
      return LOOM_DECISION_TRUTH_UNKNOWN;
    }
    uint64_t bound;
    if (!loom_float_predicate_literal_bound(
            LOOM_SCALAR_TYPE_F64, kind, LOOM_PRED_ARG_CONST, literal, &bound)) {
      return unordered;
    }
    if (kind == LOOM_PREDICATE_LT) {
      kind = LOOM_PREDICATE_LE;
    }
    if (kind == LOOM_PREDICATE_GT) {
      kind = LOOM_PREDICATE_GE;
    }
    right_ranks = (loom_decision_predicate_operand_t){
        .facts = loom_value_facts_exact_i64(
            loom_decision_float_rank((int64_t)bound)),
        .identity = LOOM_DECISION_OPERAND_IDENTITY_NONE,
    };
  }
  const loom_decision_truth_t numeric =
      loom_decision_predicate_evaluate_integer_relation(kind, &left_ranks,
                                                        &right_ranks);
  return may_be_unordered && numeric != unordered ? LOOM_DECISION_TRUTH_UNKNOWN
                                                  : numeric;
}

static loom_decision_truth_t loom_decision_predicate_evaluate_relation(
    loom_predicate_kind_t kind, const loom_decision_predicate_operand_t* lhs,
    const loom_decision_predicate_operand_t* rhs) {
  return (loom_value_facts_is_float(lhs->facts) ||
          loom_value_facts_is_float(rhs->facts))
             ? loom_decision_predicate_evaluate_float_relation(kind, lhs, rhs)
             : loom_decision_predicate_evaluate_integer_relation(kind, lhs,
                                                                 rhs);
}

static loom_decision_truth_t loom_decision_predicate_evaluate_multiple(
    const loom_decision_predicate_operand_t* value,
    const loom_decision_predicate_operand_t* divisor) {
  int64_t exact_divisor = 0;
  if (loom_value_facts_is_float(value->facts) ||
      !loom_value_facts_as_exact_i64(divisor->facts, &exact_divisor) ||
      exact_divisor <= 0) {
    return LOOM_DECISION_TRUTH_UNKNOWN;
  }

  int64_t exact_value = 0;
  if (loom_value_facts_as_exact_i64(value->facts, &exact_value)) {
    return loom_decision_truth_from_bool(exact_value % exact_divisor == 0);
  }
  if (loom_value_facts_divisible_by(value->facts, exact_divisor)) {
    return LOOM_DECISION_TRUTH_TRUE;
  }
  if ((value->facts.range_lo > 0 && value->facts.range_hi < exact_divisor) ||
      (value->facts.range_hi < 0 && value->facts.range_lo > -exact_divisor)) {
    return LOOM_DECISION_TRUTH_FALSE;
  }
  return LOOM_DECISION_TRUTH_UNKNOWN;
}

static loom_decision_truth_t loom_decision_predicate_evaluate_power_of_two(
    const loom_decision_predicate_operand_t* value) {
  if (loom_value_facts_is_float(value->facts)) {
    return LOOM_DECISION_TRUTH_UNKNOWN;
  }
  if (loom_value_facts_is_power_of_two(value->facts)) {
    return LOOM_DECISION_TRUTH_TRUE;
  }
  if (loom_value_facts_is_exact(value->facts) || value->facts.range_hi < 1) {
    return LOOM_DECISION_TRUTH_FALSE;
  }
  return LOOM_DECISION_TRUTH_UNKNOWN;
}

static loom_decision_truth_t loom_decision_predicate_evaluate_range(
    const loom_decision_predicate_operand_t* value,
    const loom_decision_predicate_operand_t* lower,
    const loom_decision_predicate_operand_t* upper) {
  if (loom_value_facts_is_float(value->facts)) {
    const loom_decision_truth_t low =
        loom_decision_predicate_evaluate_float_relation(LOOM_PREDICATE_GE,
                                                        value, lower);
    const loom_decision_truth_t high =
        loom_decision_predicate_evaluate_float_relation(LOOM_PREDICATE_LE,
                                                        value, upper);
    if (low == LOOM_DECISION_TRUTH_FALSE || high == LOOM_DECISION_TRUTH_FALSE) {
      return LOOM_DECISION_TRUTH_FALSE;
    }
    return low == LOOM_DECISION_TRUTH_TRUE && high == LOOM_DECISION_TRUTH_TRUE
               ? LOOM_DECISION_TRUTH_TRUE
               : LOOM_DECISION_TRUTH_UNKNOWN;
  }
  int64_t lower_bound = 0;
  int64_t upper_bound = 0;
  if (!loom_value_facts_as_exact_i64(lower->facts, &lower_bound) ||
      !loom_value_facts_as_exact_i64(upper->facts, &upper_bound)) {
    return LOOM_DECISION_TRUTH_UNKNOWN;
  }
  if (lower_bound > upper_bound) {
    return LOOM_DECISION_TRUTH_FALSE;
  }
  if (value->facts.range_lo >= lower_bound &&
      value->facts.range_hi <= upper_bound) {
    return LOOM_DECISION_TRUTH_TRUE;
  }
  if (value->facts.range_hi < lower_bound ||
      value->facts.range_lo > upper_bound) {
    return LOOM_DECISION_TRUTH_FALSE;
  }
  return LOOM_DECISION_TRUTH_UNKNOWN;
}

static loom_decision_truth_t loom_decision_predicate_evaluate_not_nan(
    const loom_decision_predicate_operand_t* value) {
  if (loom_value_facts_is_not_nan(value->facts)) {
    return LOOM_DECISION_TRUTH_TRUE;
  }
  if (loom_value_facts_is_nan(value->facts)) {
    return LOOM_DECISION_TRUTH_FALSE;
  }
  return LOOM_DECISION_TRUTH_UNKNOWN;
}

static loom_decision_truth_t loom_decision_predicate_evaluate_not_inf(
    const loom_decision_predicate_operand_t* value) {
  if (loom_value_facts_is_not_inf(value->facts)) {
    return LOOM_DECISION_TRUTH_TRUE;
  }
  if (loom_value_facts_is_inf(value->facts)) {
    return LOOM_DECISION_TRUTH_FALSE;
  }
  return LOOM_DECISION_TRUTH_UNKNOWN;
}

static loom_decision_truth_t loom_decision_predicate_evaluate_finite(
    const loom_decision_predicate_operand_t* value) {
  if (loom_value_facts_is_finite(value->facts) ||
      (loom_value_facts_is_not_nan(value->facts) &&
       loom_value_facts_is_not_inf(value->facts))) {
    return LOOM_DECISION_TRUTH_TRUE;
  }
  if (loom_value_facts_is_nan(value->facts) ||
      loom_value_facts_is_inf(value->facts)) {
    return LOOM_DECISION_TRUTH_FALSE;
  }
  return LOOM_DECISION_TRUTH_UNKNOWN;
}

extern IREE_ATTRIBUTE_ALWAYS_INLINE loom_decision_truth_t
loom_decision_predicate_evaluate(
    loom_predicate_kind_t predicate_kind,
    const loom_decision_predicate_operand_t operands[3]) {
  switch (predicate_kind) {
    case LOOM_PREDICATE_EQ:
    case LOOM_PREDICATE_NE:
    case LOOM_PREDICATE_LT:
    case LOOM_PREDICATE_LE:
    case LOOM_PREDICATE_GT:
    case LOOM_PREDICATE_GE:
      return loom_decision_predicate_evaluate_relation(
          predicate_kind, &operands[0], &operands[1]);
    case LOOM_PREDICATE_ULT:
    case LOOM_PREDICATE_ULE:
    case LOOM_PREDICATE_UGT:
    case LOOM_PREDICATE_UGE:
      return loom_decision_predicate_evaluate_unsigned_relation(
          predicate_kind, &operands[0], &operands[1]);
    case LOOM_PREDICATE_MULTIPLE_OF:
      return loom_decision_predicate_evaluate_multiple(&operands[0],
                                                       &operands[1]);
    case LOOM_PREDICATE_POWER_OF_TWO:
      return loom_decision_predicate_evaluate_power_of_two(&operands[0]);
    case LOOM_PREDICATE_RANGE:
      return loom_decision_predicate_evaluate_range(&operands[0], &operands[1],
                                                    &operands[2]);
    case LOOM_PREDICATE_NOT_NAN:
      return loom_decision_predicate_evaluate_not_nan(&operands[0]);
    case LOOM_PREDICATE_NOT_INF:
      return loom_decision_predicate_evaluate_not_inf(&operands[0]);
    case LOOM_PREDICATE_FINITE:
      return loom_decision_predicate_evaluate_finite(&operands[0]);
    case LOOM_PREDICATE_COUNT_:
      IREE_ASSERT_UNREACHABLE("invalid decision predicate kind");
      IREE_BUILTIN_UNREACHABLE();
  }
  IREE_ASSERT_UNREACHABLE("invalid decision predicate kind");
  IREE_BUILTIN_UNREACHABLE();
}
