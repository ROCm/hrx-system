// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/compensated.h"

// Keep each operation separately rounded except where a fused residual is
// explicitly constructed. Each step operates on scalar or vector lanes.
#define LOOM_STEP(op, lhs, rhs, result)                             \
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(           \
      evaluation, LOOM_MATH_EVALUATION_BINARY_##op, &(lhs), &(rhs), \
      &(result)))

iree_status_t loom_math_compensated_product(loom_math_evaluation_t* evaluation,
                                            loom_math_evaluation_value_t a,
                                            loom_math_evaluation_value_t b,
                                            bool fused,
                                            loom_math_expansion_t* out) {
  LOOM_STEP(MULF, a, b, out->high);
  if (fused) {
    loom_math_evaluation_value_t negated;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
        evaluation, LOOM_MATH_EVALUATION_UNARY_NEGF, &out->high, &negated));
    return loom_math_evaluation_build_fma(evaluation, &a, &b, &negated,
                                          &out->low);
  }
  // The high halves have an exactly representable product. Subtract the
  // rounded full product from it before accumulating the three cross terms.
  loom_math_evaluation_value_t ah, al, bh, bl, residual, term;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_product_head(evaluation, &a, &ah));
  LOOM_STEP(SUBF, a, ah, al);
  if (a.accumulator == b.accumulator) {
    bh = ah;
    bl = al;
  } else {
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_product_head(evaluation, &b, &bh));
    LOOM_STEP(SUBF, b, bh, bl);
  }
  LOOM_STEP(MULF, ah, bh, residual);
  LOOM_STEP(SUBF, residual, out->high, residual);
  LOOM_STEP(MULF, al, bh, term);
  LOOM_STEP(ADDF, residual, term, residual);
  LOOM_STEP(MULF, ah, bl, term);
  LOOM_STEP(ADDF, residual, term, residual);
  LOOM_STEP(MULF, al, bl, term);
  LOOM_STEP(ADDF, residual, term, out->low);
  return iree_ok_status();
}

iree_status_t loom_math_compensated_add(loom_math_evaluation_t* evaluation,
                                        loom_math_expansion_t a,
                                        loom_math_expansion_t b,
                                        loom_math_expansion_t* out) {
  loom_math_evaluation_value_t lost, low;
  LOOM_STEP(ADDF, a.high, b.high, out->high);
  LOOM_STEP(SUBF, a.high, out->high, lost);
  LOOM_STEP(ADDF, lost, b.high, lost);
  if (a.low.accumulator == LOOM_VALUE_ID_INVALID) {
    low = b.low;
  } else {
    LOOM_STEP(ADDF, a.low, b.low, low);
  }
  LOOM_STEP(ADDF, lost, low, out->low);
  return iree_ok_status();
}

iree_status_t loom_math_compensated_multiply(loom_math_evaluation_t* evaluation,
                                             loom_math_expansion_t a,
                                             loom_math_expansion_t b,
                                             bool fused,
                                             loom_math_expansion_t* out) {
  IREE_RETURN_IF_ERROR(
      loom_math_compensated_product(evaluation, a.high, b.high, fused, out));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &a.low, &b.high, &out->low, &out->low));
  if (b.low.accumulator != LOOM_VALUE_ID_INVALID) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
        evaluation, &a.high, &b.low, &out->low, &out->low));
  }
  return iree_ok_status();
}

#undef LOOM_STEP
