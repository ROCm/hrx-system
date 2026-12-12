// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/trigonometry.h"

typedef loom_math_evaluation_value_t loom_math_value_t;

iree_status_t loom_math_build_preserved_trigonometric(
    loom_target_math_op_t math_op, loom_op_kind_t source_kind,
    loom_math_evaluation_t* evaluation, loom_math_value_t* out_value) {
  loom_op_t* projection = NULL;
  IREE_RETURN_IF_ERROR(loom_builder_build_unary_op(
      &evaluation->rewriter->builder, source_kind, evaluation->fastmath_flags,
      evaluation->input.accumulator, evaluation->value_type,
      evaluation->location, &projection));
  loom_math_value_t result =
      loom_math_evaluation_value_from_id(loom_op_results(projection)[0]);
  const bool is_cosine = math_op == LOOM_TARGET_MATH_OP_COSF ||
                         math_op == LOOM_TARGET_MATH_OP_COSTURNSF ||
                         math_op == LOOM_TARGET_MATH_OP_COSPIF;
  loom_math_value_t zero;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 0.0, &zero));
  loom_math_value_t signed_zero = zero;
  if (!is_cosine) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_COPYSIGNF, &zero,
        &evaluation->input, &signed_zero));
  }
  return loom_math_evaluation_build_preserved_zero(evaluation, &result,
                                                   &signed_zero, out_value);
}

static iree_status_t loom_math_trigonometric_select_cardinal(
    loom_math_evaluation_t* evaluation, const loom_math_value_t* magnitude,
    double cardinal, const loom_math_value_t* cardinal_value,
    const loom_math_value_t* ordinary_value, loom_math_value_t* out_value) {
  loom_math_value_t bound;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, cardinal, &bound));
  loom_value_id_t condition;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_equal(
      evaluation, magnitude, &bound, &condition));
  return loom_math_evaluation_build_select(
      evaluation, condition, cardinal_value, ordinary_value, out_value);
}

iree_status_t loom_math_build_trigonometric(loom_target_math_op_t math_op,
                                            loom_math_evaluation_t* evaluation,
                                            loom_math_value_t* out_value) {
  const bool is_cosine = math_op == LOOM_TARGET_MATH_OP_COSF ||
                         math_op == LOOM_TARGET_MATH_OP_COSTURNSF;
  const loom_math_evaluation_unary_op_t native_op =
      is_cosine ? LOOM_MATH_EVALUATION_UNARY_COSF
                : LOOM_MATH_EVALUATION_UNARY_SINF;
  if (math_op == LOOM_TARGET_MATH_OP_SINF ||
      math_op == LOOM_TARGET_MATH_OP_COSF) {
    return loom_math_evaluation_build_unary(evaluation, native_op,
                                            &evaluation->input, out_value);
  }

  // Subtract the nearest integer before scaling. The residual lies in
  // [-0.5, 0.5], and large finite inputs with no fraction reduce exactly to
  // zero. Scaling the original input would lose phase or overflow.
  loom_math_value_t integral;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_ROUNDEVENF, &evaluation->input,
      &integral));
  loom_math_value_t residual;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_SUBF, &evaluation->input,
      &integral, &residual));
  loom_math_value_t two_pi;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, 0x1.921fb54442d18p+2, &two_pi));
  loom_math_value_t angle;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &residual, &two_pi,
      &angle));
  loom_math_value_t result;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_unary(evaluation, native_op, &angle, &result));

  loom_math_value_t magnitude;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_ABSF, &residual, &magnitude));
  loom_math_value_t zero;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 0.0, &zero));
  loom_math_value_t unit;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 1.0, &unit));
  if (is_cosine) {
    loom_math_value_t negative_unit;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, -1.0, &negative_unit));
    IREE_RETURN_IF_ERROR(loom_math_trigonometric_select_cardinal(
        evaluation, &magnitude, 0.0, &unit, &result, &result));
    IREE_RETURN_IF_ERROR(loom_math_trigonometric_select_cardinal(
        evaluation, &magnitude, 0.5, &negative_unit, &result, &result));
    IREE_RETURN_IF_ERROR(loom_math_trigonometric_select_cardinal(
        evaluation, &magnitude, 0.25, &zero, &result, &result));
  } else {
    loom_math_value_t signed_zero;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_COPYSIGNF, &zero,
        &evaluation->input, &signed_zero));
    loom_math_value_t signed_unit;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_COPYSIGNF, &unit, &residual,
        &signed_unit));
    IREE_RETURN_IF_ERROR(loom_math_trigonometric_select_cardinal(
        evaluation, &magnitude, 0.0, &signed_zero, &result, &result));
    IREE_RETURN_IF_ERROR(loom_math_trigonometric_select_cardinal(
        evaluation, &magnitude, 0.5, &signed_zero, &result, &result));
    IREE_RETURN_IF_ERROR(loom_math_trigonometric_select_cardinal(
        evaluation, &magnitude, 0.25, &signed_unit, &result, &result));
  }

  return loom_math_evaluation_build_finite_result(evaluation, &result,
                                                  out_value);
}

// Each subtraction is exact on the half of the interval where its result
// is selected. In particular, a tiny angle never passes through 0.25 - x.
static iree_status_t loom_math_fold_turns(loom_math_evaluation_t* evaluation,
                                          loom_math_value_t* value,
                                          loom_math_value_t* period,
                                          loom_math_value_t* midpoint,
                                          loom_value_id_t* out_first_half,
                                          loom_math_value_t* out_distance) {
  loom_math_value_t reflected;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_SUBF, period, value, &reflected));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      evaluation, midpoint, value, out_first_half));
  return loom_math_evaluation_build_select(evaluation, *out_first_half, value,
                                           &reflected, out_distance);
}

// On d in [0, 1/8], sin(2*pi*d) = d*(2*pi + d^2*S(d^2)) and
// cos(2*pi*d) = 1 + d^2*C(d^2). The tails interpolate their Taylor series
// at Chebyshev nodes on [0, 1/64]. The split 2*pi retains the linear term's
// low bits even when the target rounds the final multiply and add separately.
static const double kTurnsSineTail[] = {
    -0x1.4abbce625be53p+5, 0x1.466bc6775aae1p+6,  -0x1.32d2cce62b872p+6,
    0x1.50783486facaap+5,  -0x1.e3074d2614b2dp+3, 0x1.e8f036bcd3237p+1,
    -0x1.6cc577dadd922p-1,
};
static const double kTurnsCosineTail[] = {
    -0x1.3bd3cc9be45dep+4, 0x1.03c1f081b5ac4p+6,  -0x1.55d3c7e3cbff7p+6,
    0x1.e1f506891ae95p+5,  -0x1.a6d1f2a086c90p+4, 0x1.f9d3870871194p+2,
    -0x1.b6de8b8e9ba08p+0, 0x1.1e745e5e09f6dp-2,
};

iree_status_t loom_math_build_folded_turns(loom_target_math_op_t math_op,
                                           loom_math_evaluation_t* source,
                                           loom_math_value_t* out_value) {
  // Reassociation across the fold or the split slope would discard phase.
  loom_math_evaluation_t arithmetic = *source;
  arithmetic.fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_NONE;
  arithmetic.recipe_fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_NONE;
  loom_math_evaluation_t* evaluation = &arithmetic;
  const bool half_turns = math_op == LOOM_TARGET_MATH_OP_SINPIF ||
                          math_op == LOOM_TARGET_MATH_OP_COSPIF;
  const double period = half_turns ? 2.0 : 1.0;
  loom_math_value_t half_period, quarter_period, eighth_period;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, period * 0.5, &half_period));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, period * 0.25, &quarter_period));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, period * 0.125, &eighth_period));

  // Only the nearest whole turn needs a converted phase. Subtract it in
  // authored units so the smallest half-turn inputs survive the reduction.
  loom_math_value_t whole_turns = evaluation->input;
  if (half_turns) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &whole_turns,
        &quarter_period, &whole_turns));
  }
  loom_math_value_t integral, residual, magnitude;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_ROUNDEVENF, &whole_turns,
      &integral));
  if (half_turns) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_ADDF, &integral, &integral,
        &integral));
  }
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_SUBF, &evaluation->input,
      &integral, &residual));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_ABSF, &residual, &magnitude));
  loom_value_id_t first_quarter, first_octant;
  loom_math_value_t quadrant_distance, distance;
  IREE_RETURN_IF_ERROR(loom_math_fold_turns(
      evaluation, &magnitude, &half_period, &quarter_period, &first_quarter,
      &quadrant_distance));
  IREE_RETURN_IF_ERROR(loom_math_fold_turns(evaluation, &quadrant_distance,
                                            &quarter_period, &eighth_period,
                                            &first_octant, &distance));

  // Both units use the same polynomial in whole turns. Only the higher-order
  // terms may underflow here; the leading sine term uses the original distance.
  loom_math_value_t turns_distance = distance;
  if (half_turns) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &distance,
        &quarter_period, &turns_distance));
  }
  loom_math_value_t square, sine_tail, cosine_tail;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &turns_distance,
      &turns_distance, &square));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(
      evaluation, &square, kTurnsSineTail, IREE_ARRAYSIZE(kTurnsSineTail),
      &sine_tail));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(
      evaluation, &square, kTurnsCosineTail, IREE_ARRAYSIZE(kTurnsCosineTail),
      &cosine_tail));

  loom_math_value_t slope, two_pi_low, one;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, half_turns ? 0x1.921fb54442d18p+1 : 0x1.921fb54442d18p+2,
      &slope));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, 0x1.1a62633145c07p-52, &two_pi_low));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 1.0, &one));
  loom_math_value_t correction, sine, cosine;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &square, &sine_tail, &two_pi_low, &correction));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &turns_distance,
      &correction, &correction));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &distance, &slope, &correction, &sine));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &square, &cosine_tail, &one, &cosine));

  const bool is_sine = math_op == LOOM_TARGET_MATH_OP_SINTURNSF ||
                       math_op == LOOM_TARGET_MATH_OP_SINPIF;
  loom_math_value_t absolute, sign;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, first_octant, is_sine ? &sine : &cosine,
      is_sine ? &cosine : &sine, &absolute));
  if (is_sine) {
    // At an integral half-turn sine takes the sign of the original phase.
    loom_math_value_t zero;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, 0.0, &zero));
    loom_value_id_t at_cardinal;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_equal(
        evaluation, &quadrant_distance, &zero, &at_cardinal));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, at_cardinal, &evaluation->input, &residual, &sign));
  } else {
    loom_math_value_t negative_one;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, -1.0, &negative_one));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, first_quarter, &one, &negative_one, &sign));
  }
  loom_math_value_t signed_value;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_COPYSIGNF, &absolute, &sign,
      &signed_value));
  return loom_math_evaluation_build_finite_result(evaluation, &signed_value,
                                                  out_value);
}
