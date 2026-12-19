// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/activation.h"

#include <math.h>

#include "loom/transforms/math/exponential.h"
#include "loom/transforms/math/inverse_hyperbolic.h"
#include "loom/transforms/math/packet_arithmetic.h"

typedef loom_math_evaluation_value_t loom_math_value_t;

// Even the largest F32 weight times exp(-195) rounds to zero.
// For an unweighted exponential exp(-105) already rounds to zero.
static const double kWeightedTailLimit = 195.0;
static const double kSoftplusTailLimit = 105.0;

#define LOOM_CONSTANT(value, result) \
  IREE_RETURN_IF_ERROR(              \
      loom_math_evaluation_build_constant(evaluation, (value), &(result)))
#define LOOM_UNARY(op, input, result)                    \
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary( \
      evaluation, LOOM_MATH_EVALUATION_UNARY_##op, &(input), &(result)))
#define LOOM_BINARY(op, lhs, rhs, result)                           \
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(           \
      evaluation, LOOM_MATH_EVALUATION_BINARY_##op, &(lhs), &(rhs), \
      &(result)))
#define LOOM_MADD(lhs, rhs, addend, result)                     \
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add( \
      evaluation, &(lhs), &(rhs), &(addend), &(result)))
#define LOOM_COMPARE(predicate, lhs, rhs, condition)                \
  IREE_RETURN_IF_ERROR(loom_math_packet_compare_encodings(          \
      evaluation, LOOM_VECTOR_CMPI_PREDICATE_##predicate, lhs, rhs, \
      &(condition)))
#define LOOM_SELECT(condition, lhs, rhs, result)          \
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select( \
      evaluation, condition, &(lhs), &(rhs), &(result)))

iree_status_t loom_math_prepare_sigmoid_packet(
    loom_math_evaluation_t* evaluation, loom_target_math_op_t operation,
    float scale, loom_value_id_t operands[2]) {
  loom_math_value_t weight = evaluation->input, argument = weight;
  if (operation == LOOM_TARGET_MATH_OP_LOGISTICF) {
    LOOM_CONSTANT(1.0, weight);
  } else if (isnan(scale)) {
    LOOM_CONSTANT(NAN, argument);
  } else if (scale == 0.0f) {
    // Both signs of zero give probability 1/2 except at infinity or NaN.
    loom_math_value_t zero;
    LOOM_CONSTANT(0, zero);
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_finite_result(evaluation, &zero, &argument));
  } else if (operation == LOOM_TARGET_MATH_OP_GELUF_TANH ||
             fabsf(scale) != 1.0f) {
    loom_math_value_t magnitude, infinity;
    LOOM_UNARY(ABSF, weight, magnitude);
    LOOM_CONSTANT(INFINITY, infinity);
    if (isinf(scale)) {
      loom_math_value_t zero, nan;
      loom_value_id_t origin;
      LOOM_CONSTANT(0, zero);
      LOOM_CONSTANT(NAN, nan);
      LOOM_COMPARE(EQ, magnitude, zero, origin);
      LOOM_SELECT(origin, nan, infinity, argument);
    } else {
      const bool cubic = operation == LOOM_TARGET_MATH_OP_GELUF_TANH;
      double slope = fabs((double)scale);
      loom_math_value_t x = magnitude;
      // Keep BF16 product components normal. For a large scale even
      // a subnormal input can give a significant argument.
      if (slope < 0x1p-80 || slope > 0x1p80) {
        const int shift = slope < 1 ? -80 : 80;
        loom_math_value_t exponent;
        LOOM_CONSTANT(shift, exponent);
        IREE_RETURN_IF_ERROR(loom_math_evaluation_build_integral_scale(
            evaluation, x, exponent, &x));
        slope = ldexp(slope, -shift);
      }
      IREE_RETURN_IF_ERROR(loom_math_evaluation_build_capped_magnitude(
          evaluation, &x, cubic ? 16 : kWeightedTailLimit / slope, &x));
      const uint8_t flags = evaluation->fastmath_flags;
      evaluation->fastmath_flags =
          LOOM_MATH_PACKET_FINITE | LOOM_TARGET_MATH_FASTMATH_FLAG_AFN;
      loom_math_value_t factor;
      if (cubic) {
        // 1+tanh(u) = 2*sigmoid(2u).
        const double sqrt_8_over_pi = 1.59576912160573071176;
        loom_math_value_t square, linear, coefficient;
        LOOM_CONSTANT(sqrt_8_over_pi, linear);
        LOOM_CONSTANT(sqrt_8_over_pi * 0.044715, coefficient);
        LOOM_BINARY(MULF, x, x, square);
        LOOM_MADD(square, coefficient, linear, factor);
      } else {
        LOOM_CONSTANT(slope, factor);
      }
      LOOM_BINARY(MULF, x, factor, argument);
      evaluation->fastmath_flags = flags;
    }
    loom_value_id_t exceptional;
    LOOM_COMPARE(UGE, magnitude, infinity, exceptional);
    LOOM_SELECT(exceptional, magnitude, argument, argument);
    LOOM_BINARY(COPYSIGNF, argument, weight, argument);
  }
  if (scale < 0.0f) {
    LOOM_UNARY(NEGF, argument, argument);
  }
  operands[0] = weight.accumulator;
  operands[1] = argument.accumulator;
  return iree_ok_status();
}

iree_status_t loom_math_build_activation_packet(
    loom_math_evaluation_t* evaluation, bool weighted,
    loom_math_value_t* out_value) {
  loom_math_value_t argument =
      weighted ? evaluation->secondary_input : evaluation->input;
  loom_math_value_t magnitude, zero, bounded;
  LOOM_UNARY(ABSF, argument, magnitude);
  LOOM_CONSTANT(0.0, zero);
  loom_value_id_t fading;
  LOOM_COMPARE(SLT, argument, zero, fading);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_capped_magnitude(
      evaluation, &magnitude,
      weighted ? kWeightedTailLimit : kSoftplusTailLimit, &bounded));
  evaluation->fastmath_flags =
      LOOM_MATH_PACKET_FINITE | LOOM_TARGET_MATH_FASTMATH_FLAG_AFN;
  loom_math_value_t grid, residual;
  IREE_RETURN_IF_ERROR(loom_math_packet_reduce_exponential(evaluation, bounded,
                                                           &grid, &residual));

  // Write exp(-|argument|) = 2^-k * N/D. Combining the diagonal Pade
  // approximant for exp(-r) with sigmoid leaves just one reciprocal.
  // At half ln(2) the relative truncation error is below 7e-9 for
  // degree three and 7.1e-6 for degree two.
  loom_math_value_t square, even, odd, offset, slope;
  LOOM_BINARY(MULF, residual, residual, square);
  if (loom_math_is_narrow_packet(evaluation)) {
    LOOM_CONSTANT(12, offset);
    LOOM_CONSTANT(6, slope);
    LOOM_BINARY(ADDF, square, offset, even);
  } else {
    loom_math_value_t quadratic;
    LOOM_CONSTANT(120, offset);
    LOOM_CONSTANT(60, slope);
    LOOM_CONSTANT(12, quadratic);
    LOOM_MADD(square, quadratic, offset, even);
    LOOM_BINARY(ADDF, square, slope, slope);
  }
  LOOM_BINARY(MULF, residual, slope, odd);
  loom_math_value_t numerator, denominator, scale, tail;
  LOOM_BINARY(SUBF, even, odd, numerator);
  LOOM_BINARY(ADDF, even, odd, denominator);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_shifted_encoding(
      evaluation, &grid, 23, &scale));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
      evaluation, &numerator, &scale, &tail));
  // A subnormal addend cannot affect D. Clamp negative encodings
  // before reinterpreting the shifted numerator as a float.
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_clamped_encoding(
      evaluation, &tail, 0, INT32_MAX, &tail));
  loom_math_value_t dividend, divisor, factor;
  if (weighted) {
    // The positive branch uses D. The negative branch uses N and
    // applies 2^-k after multiplication so a large weight retains
    // its normal tail even when the probability alone underflows.
    LOOM_SELECT(fading, numerator, denominator, dividend);
  } else {
    // log1p(t) = 2*atanh(u/2), u = 2*t/(2+t), t = 2^-k * N/D.
    LOOM_BINARY(ADDF, numerator, numerator, dividend);
    LOOM_BINARY(ADDF, denominator, denominator, denominator);
  }
  LOOM_BINARY(ADDF, denominator, tail, divisor);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_bounded_ratio(
      evaluation, dividend, divisor, &factor));
  loom_math_value_t result;
  if (weighted) {
    LOOM_SELECT(fading, scale, zero, scale);
    loom_math_value_t weight = evaluation->input, absolute_weight;
    evaluation->fastmath_flags = 0;
    LOOM_UNARY(ABSF, weight, absolute_weight);
    evaluation->fastmath_flags =
        LOOM_MATH_PACKET_FINITE | LOOM_TARGET_MATH_FASTMATH_FLAG_AFN;
    IREE_RETURN_IF_ERROR(loom_math_packet_scale_weight(
        evaluation, absolute_weight, factor, scale, &result));
    evaluation->fastmath_flags = 0;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_minimum_encoding(
        evaluation, &result, &absolute_weight, false, &result));
    LOOM_BINARY(COPYSIGNF, result, weight, result);
  } else {
    loom_math_value_t u, correction, increment, positive;
    IREE_RETURN_IF_ERROR(
        loom_math_packet_scale_down(evaluation, factor, grid, &u));
    LOOM_BINARY(MULF, u, u, square);
    IREE_RETURN_IF_ERROR(
        loom_math_build_atanh_correction(evaluation, &square, &correction));
    LOOM_BINARY(MULF, square, correction, increment);
    LOOM_MADD(u, increment, u, result);
    // Below 2^-12, u rounds to log1p(t). Keep its original bits even
    // when the multiplier or adder flushes subnormal lanes.
    loom_math_value_t limit;
    loom_value_id_t tiny;
    LOOM_CONSTANT(0x1p-12, limit);
    LOOM_COMPARE(ULT, u, limit, tiny);
    LOOM_SELECT(tiny, u, result, result);
    LOOM_BINARY(ADDF, bounded, result, positive);
    LOOM_SELECT(fading, result, positive, result);
  }
  evaluation->fastmath_flags = 0;
  loom_math_value_t cutoff, infinity, nan;
  loom_value_id_t saturated, unordered;
  // Above 18 the correction is less than half an ulp of the weight
  // (or the positive softplus input). Preserve the exact input bits.
  LOOM_CONSTANT(18.0, cutoff);
  LOOM_COMPARE(SGE, argument, cutoff, saturated);
  LOOM_SELECT(saturated, evaluation->input, result, result);
  LOOM_CONSTANT(INFINITY, infinity);
  LOOM_COMPARE(UGT, magnitude, infinity, unordered);
  LOOM_CONSTANT(NAN, nan);
  LOOM_SELECT(unordered, nan, result, *out_value);
  return iree_ok_status();
}
