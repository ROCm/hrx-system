// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/scalar/compare.h"

#include "loom/ir/float_facts.h"
#include "loom/ops/scalar/ops.h"

bool loom_scalar_cmpi_same_value_result(uint8_t predicate, bool* out_result) {
  switch ((loom_scalar_cmpi_predicate_t)predicate) {
    case LOOM_SCALAR_CMPI_PREDICATE_EQ:
    case LOOM_SCALAR_CMPI_PREDICATE_SLE:
    case LOOM_SCALAR_CMPI_PREDICATE_SGE:
    case LOOM_SCALAR_CMPI_PREDICATE_ULE:
    case LOOM_SCALAR_CMPI_PREDICATE_UGE:
      *out_result = true;
      return true;
    case LOOM_SCALAR_CMPI_PREDICATE_NE:
    case LOOM_SCALAR_CMPI_PREDICATE_SLT:
    case LOOM_SCALAR_CMPI_PREDICATE_SGT:
    case LOOM_SCALAR_CMPI_PREDICATE_ULT:
    case LOOM_SCALAR_CMPI_PREDICATE_UGT:
      *out_result = false;
      return true;
    default:
      return false;
  }
}

uint8_t loom_scalar_cmpi_swapped_predicate(uint8_t predicate) {
  switch ((loom_scalar_cmpi_predicate_t)predicate) {
    case LOOM_SCALAR_CMPI_PREDICATE_SLT:
      return LOOM_SCALAR_CMPI_PREDICATE_SGT;
    case LOOM_SCALAR_CMPI_PREDICATE_SLE:
      return LOOM_SCALAR_CMPI_PREDICATE_SGE;
    case LOOM_SCALAR_CMPI_PREDICATE_SGT:
      return LOOM_SCALAR_CMPI_PREDICATE_SLT;
    case LOOM_SCALAR_CMPI_PREDICATE_SGE:
      return LOOM_SCALAR_CMPI_PREDICATE_SLE;
    case LOOM_SCALAR_CMPI_PREDICATE_ULT:
      return LOOM_SCALAR_CMPI_PREDICATE_UGT;
    case LOOM_SCALAR_CMPI_PREDICATE_ULE:
      return LOOM_SCALAR_CMPI_PREDICATE_UGE;
    case LOOM_SCALAR_CMPI_PREDICATE_UGT:
      return LOOM_SCALAR_CMPI_PREDICATE_ULT;
    case LOOM_SCALAR_CMPI_PREDICATE_UGE:
      return LOOM_SCALAR_CMPI_PREDICATE_ULE;
    case LOOM_SCALAR_CMPI_PREDICATE_EQ:
    case LOOM_SCALAR_CMPI_PREDICATE_NE:
    default:
      return predicate;
  }
}

uint8_t loom_scalar_cmpi_range_predicate(loom_scalar_type_t type,
                                         uint8_t predicate) {
  if (type == LOOM_SCALAR_TYPE_I1 &&
      predicate >= LOOM_SCALAR_CMPI_PREDICATE_SLT &&
      predicate <= LOOM_SCALAR_CMPI_PREDICATE_SGE) {
    return loom_scalar_cmpi_swapped_predicate(predicate);
  }
  return predicate;
}

uint8_t loom_scalar_cmpi_normalize_boolean(uint8_t predicate,
                                           loom_value_id_t* lhs,
                                           loom_value_id_t* rhs) {
  if (predicate == LOOM_SCALAR_CMPI_PREDICATE_EQ ||
      predicate == LOOM_SCALAR_CMPI_PREDICATE_NE) {
    return predicate;
  }
  predicate = loom_scalar_cmpi_range_predicate(LOOM_SCALAR_TYPE_I1, predicate);
  if (predicate == LOOM_SCALAR_CMPI_PREDICATE_SGT ||
      predicate == LOOM_SCALAR_CMPI_PREDICATE_SGE ||
      predicate == LOOM_SCALAR_CMPI_PREDICATE_UGT ||
      predicate == LOOM_SCALAR_CMPI_PREDICATE_UGE) {
    const loom_value_id_t swap = *lhs;
    *lhs = *rhs;
    *rhs = swap;
  }
  const bool strict = predicate == LOOM_SCALAR_CMPI_PREDICATE_SLT ||
                      predicate == LOOM_SCALAR_CMPI_PREDICATE_SGT ||
                      predicate == LOOM_SCALAR_CMPI_PREDICATE_ULT ||
                      predicate == LOOM_SCALAR_CMPI_PREDICATE_UGT;
  return strict ? LOOM_SCALAR_CMPI_PREDICATE_ULT
                : LOOM_SCALAR_CMPI_PREDICATE_ULE;
}

static bool loom_scalar_cmpi_facts_are_non_overlapping(
    const loom_value_facts_t* lhs_facts, const loom_value_facts_t* rhs_facts) {
  return lhs_facts->range_hi < rhs_facts->range_lo ||
         rhs_facts->range_hi < lhs_facts->range_lo;
}

static bool loom_scalar_signed_cmpi_facts_result(
    uint8_t predicate, const loom_value_facts_t* lhs_facts,
    const loom_value_facts_t* rhs_facts, bool* out_result) {
  if (loom_value_facts_is_float(*lhs_facts) ||
      loom_value_facts_is_float(*rhs_facts)) {
    return false;
  }
  switch ((loom_scalar_cmpi_predicate_t)predicate) {
    case LOOM_SCALAR_CMPI_PREDICATE_EQ:
      if (loom_value_facts_is_exact(*lhs_facts) &&
          loom_value_facts_is_exact(*rhs_facts) &&
          lhs_facts->range_lo == rhs_facts->range_lo) {
        *out_result = true;
        return true;
      }
      if (loom_scalar_cmpi_facts_are_non_overlapping(lhs_facts, rhs_facts)) {
        *out_result = false;
        return true;
      }
      return false;
    case LOOM_SCALAR_CMPI_PREDICATE_NE:
      if (loom_value_facts_is_exact(*lhs_facts) &&
          loom_value_facts_is_exact(*rhs_facts) &&
          lhs_facts->range_lo == rhs_facts->range_lo) {
        *out_result = false;
        return true;
      }
      if (loom_scalar_cmpi_facts_are_non_overlapping(lhs_facts, rhs_facts)) {
        *out_result = true;
        return true;
      }
      return false;
    case LOOM_SCALAR_CMPI_PREDICATE_SLT:
      if (lhs_facts->range_hi < rhs_facts->range_lo) {
        *out_result = true;
        return true;
      }
      if (lhs_facts->range_lo >= rhs_facts->range_hi) {
        *out_result = false;
        return true;
      }
      return false;
    case LOOM_SCALAR_CMPI_PREDICATE_SLE:
      if (lhs_facts->range_hi <= rhs_facts->range_lo) {
        *out_result = true;
        return true;
      }
      if (lhs_facts->range_lo > rhs_facts->range_hi) {
        *out_result = false;
        return true;
      }
      return false;
    case LOOM_SCALAR_CMPI_PREDICATE_SGT:
      if (lhs_facts->range_lo > rhs_facts->range_hi) {
        *out_result = true;
        return true;
      }
      if (lhs_facts->range_hi <= rhs_facts->range_lo) {
        *out_result = false;
        return true;
      }
      return false;
    case LOOM_SCALAR_CMPI_PREDICATE_SGE:
      if (lhs_facts->range_lo >= rhs_facts->range_hi) {
        *out_result = true;
        return true;
      }
      if (lhs_facts->range_hi < rhs_facts->range_lo) {
        *out_result = false;
        return true;
      }
      return false;
    default:
      return false;
  }
}

static bool loom_scalar_unsigned_cmpi_facts_result(
    loom_scalar_type_t type, uint8_t predicate,
    const loom_value_facts_t* lhs_facts, const loom_value_facts_t* rhs_facts,
    bool* out_result) {
  uint8_t predicate_kind;
  switch ((loom_scalar_cmpi_predicate_t)predicate) {
    case LOOM_SCALAR_CMPI_PREDICATE_ULT:
      predicate_kind = LOOM_PREDICATE_ULT;
      break;
    case LOOM_SCALAR_CMPI_PREDICATE_ULE:
      predicate_kind = LOOM_PREDICATE_ULE;
      break;
    case LOOM_SCALAR_CMPI_PREDICATE_UGT:
      predicate_kind = LOOM_PREDICATE_UGT;
      break;
    case LOOM_SCALAR_CMPI_PREDICATE_UGE:
      predicate_kind = LOOM_PREDICATE_UGE;
      break;
    default:
      return false;
  }
  return loom_value_facts_unsigned_comparison_result(
      predicate_kind, (uint8_t)loom_scalar_type_bitwidth(type), lhs_facts,
      rhs_facts, out_result);
}

bool loom_scalar_cmpi_result_from_facts(loom_scalar_type_t type,
                                        uint8_t predicate,
                                        const loom_value_facts_t* lhs_facts,
                                        const loom_value_facts_t* rhs_facts,
                                        bool* out_result) {
  predicate = loom_scalar_cmpi_range_predicate(type, predicate);
  return loom_scalar_signed_cmpi_facts_result(predicate, lhs_facts, rhs_facts,
                                              out_result) ||
         loom_scalar_unsigned_cmpi_facts_result(type, predicate, lhs_facts,
                                                rhs_facts, out_result);
}

// Each pair of IEEE operands has exactly one of these four relations.
enum {
  LOOM_CMPF_LT = 1u << 0,
  LOOM_CMPF_EQ = 1u << 1,
  LOOM_CMPF_GT = 1u << 2,
  LOOM_CMPF_UNORDERED = 1u << 3,
  LOOM_CMPF_ORDERED = LOOM_CMPF_LT | LOOM_CMPF_EQ | LOOM_CMPF_GT,
};

static const uint8_t kCmpfTrueRelations[LOOM_SCALAR_CMPF_PREDICATE_COUNT_] = {
    [LOOM_SCALAR_CMPF_PREDICATE_OEQ] = LOOM_CMPF_EQ,
    [LOOM_SCALAR_CMPF_PREDICATE_OGT] = LOOM_CMPF_GT,
    [LOOM_SCALAR_CMPF_PREDICATE_OGE] = LOOM_CMPF_GT | LOOM_CMPF_EQ,
    [LOOM_SCALAR_CMPF_PREDICATE_OLT] = LOOM_CMPF_LT,
    [LOOM_SCALAR_CMPF_PREDICATE_OLE] = LOOM_CMPF_LT | LOOM_CMPF_EQ,
    [LOOM_SCALAR_CMPF_PREDICATE_ONE] = LOOM_CMPF_LT | LOOM_CMPF_GT,
    [LOOM_SCALAR_CMPF_PREDICATE_ORD] = LOOM_CMPF_ORDERED,
    [LOOM_SCALAR_CMPF_PREDICATE_UEQ] = LOOM_CMPF_UNORDERED | LOOM_CMPF_EQ,
    [LOOM_SCALAR_CMPF_PREDICATE_UGT] = LOOM_CMPF_UNORDERED | LOOM_CMPF_GT,
    [LOOM_SCALAR_CMPF_PREDICATE_UGE] =
        LOOM_CMPF_UNORDERED | LOOM_CMPF_GT | LOOM_CMPF_EQ,
    [LOOM_SCALAR_CMPF_PREDICATE_ULT] = LOOM_CMPF_UNORDERED | LOOM_CMPF_LT,
    [LOOM_SCALAR_CMPF_PREDICATE_ULE] =
        LOOM_CMPF_UNORDERED | LOOM_CMPF_LT | LOOM_CMPF_EQ,
    [LOOM_SCALAR_CMPF_PREDICATE_UNE] =
        LOOM_CMPF_UNORDERED | LOOM_CMPF_LT | LOOM_CMPF_GT,
    [LOOM_SCALAR_CMPF_PREDICATE_UNO] = LOOM_CMPF_UNORDERED,
};

static bool loom_cmpf_prove(uint8_t predicate, uint8_t possible,
                            bool* out_result) {
  const uint8_t accepted = possible & kCmpfTrueRelations[predicate];
  if (accepted && accepted != possible) {
    return false;
  }
  *out_result = accepted != 0;
  return true;
}

bool loom_scalar_cmpf_constant_result(uint8_t predicate, loom_value_id_t lhs,
                                      loom_value_id_t rhs, uint8_t fastmath,
                                      bool* out_result) {
  const bool no_nan =
      iree_any_bit_set(fastmath, LOOM_SCALAR_FASTMATHFLAGS_NNAN);
  if (lhs != rhs && !no_nan) {
    return false;
  }
  uint8_t possible = lhs == rhs ? LOOM_CMPF_EQ : LOOM_CMPF_ORDERED;
  if (!no_nan) {
    possible |= LOOM_CMPF_UNORDERED;
  }
  return loom_cmpf_prove(predicate, possible, out_result);
}

static bool loom_cmpf_operand_bounds(loom_scalar_type_t type,
                                     const loom_value_facts_t* facts,
                                     double* lo, double* hi) {
  if (!loom_value_facts_as_float_range(type, facts, lo, hi)) {
    // A signed infinity is an exact value outside the finite interval domain.
    if (!loom_value_facts_as_exact_float(type, *facts, lo)) {
      return false;
    }
    *hi = *lo;
  }
  // Comparisons use the target's native floating-point environment. Include
  // zero whenever a subnormal operand could flush before the comparison.
  if (!loom_value_facts_is_not_subnormal(*facts)) {
    if (*lo > 0.0) {
      *lo = 0.0;
    }
    if (*hi < 0.0) {
      *hi = 0.0;
    }
  }
  return true;
}

bool loom_scalar_cmpf_result_from_facts(loom_scalar_type_t type,
                                        uint8_t predicate,
                                        const loom_value_facts_t* lhs,
                                        const loom_value_facts_t* rhs,
                                        bool* out_result) {
  if (loom_value_facts_is_nan(*lhs) || loom_value_facts_is_nan(*rhs)) {
    return loom_cmpf_prove(predicate, LOOM_CMPF_UNORDERED, out_result);
  }
  if (!loom_value_facts_is_not_nan(*lhs) ||
      !loom_value_facts_is_not_nan(*rhs)) {
    return false;
  }
  uint8_t possible = LOOM_CMPF_ORDERED;
  double lhs_lo, lhs_hi, rhs_lo, rhs_hi;
  if (loom_cmpf_operand_bounds(type, lhs, &lhs_lo, &lhs_hi) &&
      loom_cmpf_operand_bounds(type, rhs, &rhs_lo, &rhs_hi)) {
    possible = (lhs_lo < rhs_hi ? LOOM_CMPF_LT : 0) |
               (lhs_hi > rhs_lo ? LOOM_CMPF_GT : 0) |
               (lhs_lo <= rhs_hi && rhs_lo <= lhs_hi ? LOOM_CMPF_EQ : 0);
  }
  return loom_cmpf_prove(predicate, possible, out_result);
}
