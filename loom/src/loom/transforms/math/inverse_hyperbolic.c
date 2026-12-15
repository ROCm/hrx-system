// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/inverse_hyperbolic.h"

#include <math.h>

typedef loom_math_evaluation_value_t loom_math_value_t;

static const double kLn2 = 0.69314718055994530942;

// Ascending Horner coefficients for the odd functions divided by x at
// z = x*x. For n coefficients, interpolate the ratio P at the Chebyshev
// nodes (1 + cos((2*k+1)*pi/(2*n))) / 8, 0 <= k < n. On [0, 1/4] the
// interpolation error is at most 2*(1/16)^n * max|P^(n)|/n!. The bounds
// below include rounding the coefficients to binary32 before evaluation.

// asinh(x)/x = integral_0^1 (1+z*t*t)^(-1/2) dt. Error < 5e-9.
static const double kAsinhRatio[] = {
    1.0, -0.166666329, 0.0749838054, -0.0443583205, 0.0280601978, -0.0130744148,
};

// atanh(x)/x = integral_0^1 1/(1-z*t*t) dt. Error < 1e-8.
static const double kAtanhRatio[] = {
    1.0,         0.333332866,  0.200028807, 0.142181724,
    0.118521303, 0.0505098104, 0.177671432,
};

static iree_status_t loom_math_build_small_odd(
    loom_math_evaluation_t* evaluation, loom_math_value_t* magnitude,
    const double* coefficients, int coefficient_count,
    loom_math_value_t* out_value) {
  loom_math_value_t square;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, magnitude, magnitude,
      &square));
  loom_math_value_t ratio;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(
      evaluation, &square, coefficients, coefficient_count, &ratio));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, magnitude, &ratio,
      out_value));
  // For |x| < 2^-12, both odd functions round back to x in binary32.
  // Return the input directly so a flushing multiply cannot erase its
  // subnormal payload. Widened binary16 and FP8 inputs are already normal.
  const loom_scalar_type_t source =
      loom_type_element_type(evaluation->source_result_type);
  if (source != LOOM_SCALAR_TYPE_F32 && source != LOOM_SCALAR_TYPE_BF16) {
    return iree_ok_status();
  }
  loom_math_value_t threshold;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 0x1p-12, &threshold));
  loom_value_id_t above_tiny;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      evaluation, magnitude, &threshold, &above_tiny));
  return loom_math_evaluation_build_select(evaluation, above_tiny, out_value,
                                           &evaluation->input, out_value);
}

// log(x + root) = ln(2)*log2((x + root)/2) + ln(2). The regular
// branch has (x + root)/2 >= 0.8. For x >= 4096, substituting x for
// the half-sum avoids overflow and costs less than 1.5e-8 absolute
// error. The comparison mask dies before the logarithm.
static iree_status_t loom_math_build_regular_asinh(
    loom_math_evaluation_t* evaluation, loom_math_value_t* input,
    loom_math_value_t* out_value) {
  loom_math_value_t one;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 1.0, &one));
  loom_math_value_t radicand;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, input, input, &one, &radicand));
  loom_math_value_t root;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_SQRTF, &radicand, &root));
  loom_math_value_t sum;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_ADDF, input, &root, &sum));
  loom_math_value_t half;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 0.5, &half));
  loom_math_value_t half_sum;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &sum, &half, &half_sum));
  loom_math_value_t threshold;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 4096.0, &threshold));
  loom_value_id_t large;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      evaluation, input, &threshold, &large));
  loom_math_value_t argument;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, large, input, &half_sum, &argument));
  loom_math_value_t log2;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_LOG2F, &argument, &log2));
  loom_math_value_t ln2;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, kLn2, &ln2));
  return loom_math_evaluation_build_multiply_add(evaluation, &log2, &ln2, &ln2,
                                                 out_value);
}

static iree_status_t loom_math_build_asinh(loom_math_evaluation_t* evaluation,
                                           loom_math_value_t* out_value) {
  loom_math_value_t magnitude;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_ABSF, &evaluation->input,
      &magnitude));
  loom_math_value_t small_result;
  IREE_RETURN_IF_ERROR(
      loom_math_build_small_odd(evaluation, &magnitude, kAsinhRatio,
                                IREE_ARRAYSIZE(kAsinhRatio), &small_result));
  loom_math_value_t regular_result;
  IREE_RETURN_IF_ERROR(
      loom_math_build_regular_asinh(evaluation, &magnitude, &regular_result));
  loom_math_value_t threshold;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 0.5, &threshold));
  loom_value_id_t regular;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      evaluation, &magnitude, &threshold, &regular));
  loom_math_value_t result;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, regular, &regular_result, &small_result, &result));
  return loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_COPYSIGNF, &result,
      &evaluation->input, out_value);
}

// Fold the external factor into log2's base conversion.
static iree_status_t loom_math_build_scaled_log(
    loom_math_evaluation_t* evaluation, loom_math_value_t* argument,
    double factor, loom_math_value_t* out_value) {
  loom_math_value_t log2;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_LOG2F, argument, &log2));
  loom_math_value_t scale;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, factor * kLn2, &scale));
  return loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &log2, &scale, out_value);
}

static iree_status_t loom_math_build_acosh(loom_math_evaluation_t* evaluation,
                                           loom_math_value_t* out_value) {
  // With z = (x-1)/2, acosh(x) = 2*asinh(sqrt(z)). Near one, z is
  // exact and we reuse the polynomial for asinh(u)/u at u*u = z.
  // Otherwise sqrt(z) + sqrt(1+z) is finite through FLT_MAX.
  loom_math_value_t half;
  loom_math_value_t negative_half;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 0.5, &half));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, -0.5, &negative_half));
  loom_math_value_t square;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &evaluation->input, &half, &negative_half, &square));
  loom_math_value_t root;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_SQRTF, &square, &root));
  loom_math_value_t ratio;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(
      evaluation, &square, kAsinhRatio, IREE_ARRAYSIZE(kAsinhRatio), &ratio));
  loom_math_value_t twice_root;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_ADDF, &root, &root, &twice_root));
  loom_math_value_t near_result;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &twice_root, &ratio,
      &near_result));
  loom_math_value_t one;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 1.0, &one));
  loom_math_value_t radicand;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_ADDF, &square, &one, &radicand));
  loom_math_value_t upper_root;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_SQRTF, &radicand, &upper_root));
  loom_math_value_t sum;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_ADDF, &root, &upper_root, &sum));
  loom_math_value_t regular_result;
  IREE_RETURN_IF_ERROR(
      loom_math_build_scaled_log(evaluation, &sum, 2.0, &regular_result));
  loom_math_value_t threshold;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 0.25, &threshold));
  loom_value_id_t regular;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      evaluation, &square, &threshold, &regular));
  loom_math_value_t result;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, regular, &regular_result, &near_result, &result));
  // Shader square roots can be undefined on negative inputs.
  loom_math_value_t zero;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 0.0, &zero));
  loom_value_id_t in_domain;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      evaluation, &square, &zero, &in_domain));
  loom_math_value_t nan_value;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, NAN, &nan_value));
  return loom_math_evaluation_build_select(evaluation, in_domain, &result,
                                           &nan_value, out_value);
}

static iree_status_t loom_math_build_atanh(loom_math_evaluation_t* evaluation,
                                           loom_math_value_t* out_value) {
  loom_math_value_t magnitude;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_ABSF, &evaluation->input,
      &magnitude));
  loom_math_value_t small_result;
  IREE_RETURN_IF_ERROR(
      loom_math_build_small_odd(evaluation, &magnitude, kAtanhRatio,
                                IREE_ARRAYSIZE(kAtanhRatio), &small_result));
  loom_math_value_t one;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 1.0, &one));
  // In the regular interval [1/2, 1), the denominator is exact and
  // in [2^-24, 1/2]. A target can use reciprocal multiplication inside
  // this AFN recipe without needing reciprocal permission on user division.
  loom_math_value_t numerator;
  loom_math_value_t denominator;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_ADDF, &one, &magnitude,
      &numerator));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_SUBF, &one, &magnitude,
      &denominator));
  loom_math_value_t ratio;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_DIVF, &numerator, &denominator,
      &ratio));
  loom_math_value_t regular_result;
  IREE_RETURN_IF_ERROR(
      loom_math_build_scaled_log(evaluation, &ratio, 0.5, &regular_result));
  loom_math_value_t half;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 0.5, &half));
  loom_value_id_t regular;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      evaluation, &magnitude, &half, &regular));
  loom_math_value_t result;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, regular, &regular_result, &small_result, &result));
  // Logarithm primitives may only define nonnegative arguments. Preserve
  // atanh's domain independently of their result for a negative ratio.
  loom_value_id_t in_domain;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      evaluation, &one, &magnitude, &in_domain));
  loom_math_value_t nan_value;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, NAN, &nan_value));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, in_domain, &result, &nan_value, &result));
  return loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_COPYSIGNF, &result,
      &evaluation->input, out_value);
}

iree_status_t loom_math_build_inverse_hyperbolic(
    loom_target_math_op_t math_op, loom_math_evaluation_t* evaluation,
    loom_math_evaluation_value_t* out_value) {
  switch (math_op) {
    case LOOM_TARGET_MATH_OP_ASINHF:
      return loom_math_build_asinh(evaluation, out_value);
    case LOOM_TARGET_MATH_OP_ACOSHF:
      return loom_math_build_acosh(evaluation, out_value);
    case LOOM_TARGET_MATH_OP_ATANHF:
      return loom_math_build_atanh(evaluation, out_value);
    default:
      IREE_ASSERT_UNREACHABLE("recipe selected non-inverse-hyperbolic op");
      IREE_BUILTIN_UNREACHABLE();
  }
}
