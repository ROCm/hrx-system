// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/inverse_hyperbolic.h"

#include <float.h>
#include <math.h>

#include "loom/transforms/math/exponent.h"
#include "loom/transforms/math/exponential.h"
#include "loom/transforms/math/packet_arithmetic.h"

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
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_sqrt_or_nan(evaluation, &square, &root));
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
  return loom_math_evaluation_build_select(evaluation, regular, &regular_result,
                                           &near_result, out_value);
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

// Interpolate (atanh(v)/v - 1)/v^2 at n Chebyshev roots in [0, 1/9].
// Its integral is int_0^1 w^2/(1 - v^2*w^2) dw. The interpolation error
// relative to atanh(v) is bounded by
//   (2/9) * (9/8)^(n+1) / ((2*n+3) * 36^n)
// before rounding. Scale coefficient i by 4^(-1-i) to use t = 2v.
iree_status_t loom_math_build_atanh_correction(
    loom_math_evaluation_t* evaluation, loom_math_value_t* square,
    loom_math_value_t* out_value) {
  static const double kBinary32[] = {
      0x1.555556p-4,  0x1.9998d4p-7,  0x1.24c926p-9,
      0x1.bc8cf8p-12, 0x1.dba260p-14,
  };
  static const double kBinary64[] = {
      0x1.5555555555555p-4,  0x1.999999999a3ddp-7,  0x1.24924923d44c6p-9,
      0x1.c71c727143318p-12, 0x1.745cf0b0e03bdp-14, 0x1.3b18b294bebf9p-16,
      0x1.10ac75dc602b1p-18, 0x1.eb905e8575054p-21, 0x1.687a6e7c95176p-23,
      0x1.4b0a26c5f2af0p-24,
  };
  const bool wide =
      loom_type_element_type(evaluation->value_type) == LOOM_SCALAR_TYPE_F64;
  // On |v| <= 1/3, the omitted terms change atanh(v)/v by < 0.000215.
  const int count = wide ? IREE_ARRAYSIZE(kBinary64)
                    : loom_math_is_narrow_packet(evaluation)
                        ? 2
                        : IREE_ARRAYSIZE(kBinary32);
  return loom_math_evaluation_build_polynomial(
      evaluation, square, wide ? kBinary64 : kBinary32, count, out_value);
}

#define LOOM_INVERSE_STEP(op, lhs, rhs, result)                     \
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(           \
      evaluation, LOOM_MATH_EVALUATION_BINARY_##op, &(lhs), &(rhs), \
      &(result)))

// Add the low bits of the interval center to the polynomial correction
// first. k times the leading part of ln(2) is exactly representable.
static iree_status_t loom_math_reconstruct_inverse(
    loom_math_evaluation_t* evaluation, double step, loom_math_value_t k,
    loom_math_value_t leading, loom_math_value_t factor,
    loom_math_value_t correction, loom_math_value_t* out_value) {
  const bool wide =
      loom_type_element_type(evaluation->value_type) == LOOM_SCALAR_TYPE_F64;
  // Split products add separately. Keep the third center just below 2
  // so adding a small negative residual retains a result bit there.
  const bool split = loom_math_packet_uses_split_products(evaluation);
  const double high_part = split ? 21.0 / 32.0 : loom_math_ln2_high(wide);
  const double low_part = split ? kLn2 - high_part : loom_math_ln2_low(wide);
  loom_math_value_t high, low;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, step * high_part, &high));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, step * low_part, &low));
  LOOM_INVERSE_STEP(MULF, k, low, low);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &factor, &correction, &low, &low));
  LOOM_INVERSE_STEP(ADDF, leading, low, low);
  return loom_math_evaluation_build_multiply_add(evaluation, &k, &high, &low,
                                                 out_value);
}

// For x > 1/4 let p = 2^k normalize 1-x to [1, 2). Else p = 1.
// d = p*x - (p-1) is exact even without FMA. Then
//   atanh(x) = k*ln(2)/2 + atanh((x+d)/(2+x-d)).
// The residual has magnitude <= 1/3 even for the last value below one.
static iree_status_t loom_math_build_reduced_atanh(
    loom_math_evaluation_t* evaluation, bool wide, loom_math_value_t x,
    loom_math_value_t one, loom_math_value_t* out_value) {
  const bool split = loom_math_packet_uses_split_products(evaluation);
  loom_math_value_t quarter, gap, binade;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 0.25, &quarter));
  loom_value_id_t reduce;
  if (loom_math_is_callable_packet(evaluation)) {
    IREE_RETURN_IF_ERROR(loom_math_packet_compare_encodings(
        evaluation, LOOM_VECTOR_CMPI_PREDICATE_UGT, x, quarter, &reduce));
  } else {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater(
        evaluation, &x, &quarter, &reduce));
  }
  if (split) {
    // Aligning x with 1 can discard the entire gap at nextDown(1).
    // Both half steps retain the 2^-24 grid immediately below 1.
    loom_math_value_t half;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, 0.5, &half));
    LOOM_INVERSE_STEP(SUBF, half, x, gap);
    LOOM_INVERSE_STEP(ADDF, half, gap, gap);
  } else {
    LOOM_INVERSE_STEP(SUBF, one, x, gap);
  }
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_select(evaluation, reduce, &gap, &one, &gap));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_masked_encoding(
      evaluation, &gap, -(INT64_C(1) << (wide ? 52 : 23)), &binade));
  // Subtract the biased exponent from one bias to get k, or from
  // twice the bias to get the encoding of p directly.
  loom_math_value_t field, k;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
      evaluation, &one, &binade, &field));
  IREE_RETURN_IF_ERROR(loom_math_build_exponent_count(evaluation, field, &k));
  loom_math_value_t d, two, numerator, denominator, v;
  if (split) {
    // Scale the encodings exactly and form d = (px-p/4) + (1-3p/4).
    // Neither subtraction aligns the result to p's coarser grid.
    loom_math_value_t offset, scaled, left, right, three_quarters;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, 0.75, &three_quarters));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
        evaluation, &binade, &one, &offset));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
        evaluation, &x, &offset, &scaled));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
        evaluation, &quarter, &offset, &left));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
        evaluation, &three_quarters, &offset, &right));
    LOOM_INVERSE_STEP(SUBF, scaled, left, left);
    LOOM_INVERSE_STEP(SUBF, one, right, right);
    LOOM_INVERSE_STEP(ADDF, left, right, d);
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_select(evaluation, reduce, &d, &x, &d));
  } else {
    loom_math_value_t ceiling, p;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
        evaluation, wide ? 0x1p1023 : 0x1p127, &ceiling));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
        evaluation, &ceiling, &binade, &p));
    LOOM_INVERSE_STEP(SUBF, one, p, d);
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_multiply_add(evaluation, &p, &x, &d, &d));
  }
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 2, &two));
  LOOM_INVERSE_STEP(ADDF, x, d, numerator);
  LOOM_INVERSE_STEP(SUBF, x, d, denominator);
  LOOM_INVERSE_STEP(ADDF, two, denominator, denominator);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_bounded_ratio(
      evaluation, numerator, denominator, &v));
  loom_math_value_t t, square, correction, cubic;
  LOOM_INVERSE_STEP(ADDF, v, v, t);
  LOOM_INVERSE_STEP(MULF, t, t, square);
  IREE_RETURN_IF_ERROR(
      loom_math_build_atanh_correction(evaluation, &square, &correction));
  LOOM_INVERSE_STEP(MULF, v, square, cubic);
  return loom_math_reconstruct_inverse(evaluation, 0.5, k, v, cubic, correction,
                                       out_value);
}

// With a = x * 2^-k and q = 2^(-2k), the scaled sinh and cosh of
// k*ln(2) are s = (1-q)/2 and c = (1+q)/2. The difference identities give
//   asinh(x) = k*ln(2) + 2*atanh((a-s)/(sqrt(a*a+q)+c)),
//   acosh(x) = k*ln(2) + 2*atanh((a-c)/(sqrt(a*a-q)+s)).
// Choose k by moving the binade boundary to 5/16 or 13/32. Scaling the
// argument in its encoding keeps the largest finite inputs usable.
static iree_status_t loom_math_build_centered_inverse(
    loom_math_evaluation_t* evaluation, bool wide, bool acosh,
    loom_math_value_t x, loom_math_value_t one, loom_math_value_t* out_value) {
  const bool packet = loom_math_is_callable_packet(evaluation);
  const bool linear_root =
      acosh && loom_math_packet_uses_split_products(evaluation);
  loom_math_value_t origin, boundary, field, k, a, q;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, acosh ? 0.40625 : 0.3125, &origin));
  // Keep acosh in its first interval past cosh(1/2) ~= 1.1276.
  // Switching at 9/8 loses two neighbors below 1/2 without FMA.
  const double first_acosh = linear_root ? 1.0 + 17.0 / 128.0 : 1.15625;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, acosh ? first_acosh : 0.625, &boundary));
  loom_value_id_t reduce;
  if (packet) {
    IREE_RETURN_IF_ERROR(loom_math_packet_compare_encodings(
        evaluation, LOOM_VECTOR_CMPI_PREDICATE_UGE, x, boundary, &reduce));
  } else {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
        evaluation, &x, &boundary, &reduce));
  }
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(evaluation, reduce, &x,
                                                         &origin, &field));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
      evaluation, &field, &origin, &field));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_masked_encoding(
      evaluation, &field, -(INT64_C(1) << (wide ? 52 : 23)), &field));
  IREE_RETURN_IF_ERROR(loom_math_build_exponent_count(evaluation, field, &k));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
      evaluation, &x, &field, &a));
  // Cap k at the fraction bit count for q alone. The limits encode 52
  // and 23 in the exponent field. This keeps q normal with absolute
  // error at most epsilon squared, even for the last finite binade.
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_capped_magnitude(
      evaluation, &field, wide ? 0x1p-971 : 0x1p-104, &field));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_shifted_encoding(
      evaluation, &field, 1, &field));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
      evaluation, &one, &field, &q));

  loom_math_value_t half, s, c, delta, numerator, radicand;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 0.5, &half));
  if (loom_math_packet_uses_split_products(evaluation)) {
    // Reuse the bounded exponent to form q/2 without two split products.
    loom_math_value_t half_q;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
        evaluation, &half, &field, &half_q));
    LOOM_INVERSE_STEP(SUBF, half, half_q, s);
    LOOM_INVERSE_STEP(ADDF, half, half_q, c);
  } else {
    loom_math_value_t negative_half;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, -0.5, &negative_half));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
        evaluation, &q, &negative_half, &half, &s));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
        evaluation, &q, &half, &half, &c));
  }
  if (linear_root) {
    // When a < 1/2 <= c, align both coordinates below 1/2 to
    // preserve the low bit of a. At k = 0 this still gives x - 1.
    loom_math_value_t quarter, shifted_center;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, 0.25, &quarter));
    LOOM_INVERSE_STEP(SUBF, a, quarter, delta);
    LOOM_INVERSE_STEP(SUBF, c, quarter, shifted_center);
    LOOM_INVERSE_STEP(SUBF, delta, shifted_center, delta);
  } else {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_SUBF, &a, acosh ? &c : &s,
        &delta));
  }
  LOOM_INVERSE_STEP(ADDF, delta, delta, numerator);
  if (acosh) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
        evaluation, LOOM_MATH_EVALUATION_UNARY_NEGF, &q, &q));
  }
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &a, &a, &q, &radicand));

  loom_math_value_t adjustment;
  if (linear_root) {
    // For d = x-1 < 17/128, write d = n*2^-23. Then 15n < 2^24,
    // so 15d/8 is exact in F32 and its root stays below acosh(x).
    loom_math_value_t scale, linear;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, 15.0 / 8.0, &scale));
    LOOM_INVERSE_STEP(MULF, delta, scale, linear);
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, reduce, &radicand, &linear, &radicand));
  } else if (acosh) {
    // Near one, sqrt(x*x-1) can cross a power of two before acosh(x),
    // doubling its rounding error. With d = x-1 and u = d/2 use
    // R = (1-u)*sqrt(x*x-1), below the answer. Form its square around
    // the exact 2d, then recover t = R/(1-u*u) and t-R = t*u*u.
    loom_math_value_t u, weight, delta_square, near_square;
    LOOM_INVERSE_STEP(MULF, delta, half, u);
    LOOM_INVERSE_STEP(MULF, u, u, adjustment);
    LOOM_INVERSE_STEP(SUBF, one, u, weight);
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
        evaluation, &u, &weight, &one, &weight));
    LOOM_INVERSE_STEP(MULF, delta, delta, delta_square);
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
        evaluation, LOOM_MATH_EVALUATION_UNARY_NEGF, &delta_square,
        &delta_square));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
        evaluation, &delta_square, &weight, &numerator, &near_square));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, reduce, &radicand, &near_square, &radicand));
  } else {
    // At k = 0, t = x*(1-t*t/4). Keep x exact as the leading term.
    loom_math_value_t negative_quarter;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
        evaluation, -0.25, &negative_quarter));
    LOOM_INVERSE_STEP(MULF, a, negative_quarter, adjustment);
  }
  loom_math_value_t root, denominator;
  if (packet) {
    // asinh has a < 5/8 and q <= 1. Reduced acosh has a < 13/16
    // and a > sqrt(q). Only the unreduced endpoint can give zero.
    IREE_RETURN_IF_ERROR(loom_math_packet_sqrt(evaluation, radicand, &root));
  } else {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
        evaluation, LOOM_MATH_EVALUATION_UNARY_SQRTF, &radicand, &root));
  }
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_ADDF, &root, acosh ? &s : &c,
      &denominator));
  if (linear_root) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, reduce, &denominator, &one, &denominator));
  } else if (acosh) {
    loom_math_value_t near_denominator;
    LOOM_INVERSE_STEP(SUBF, one, adjustment, near_denominator);
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, reduce, &numerator, &root, &numerator));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, reduce, &denominator, &near_denominator, &denominator));
  }
  loom_math_value_t t, square, leading, correction;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_bounded_ratio(
      evaluation, numerator, denominator, &t));
  LOOM_INVERSE_STEP(MULF, t, t, square);
  IREE_RETURN_IF_ERROR(
      loom_math_build_atanh_correction(evaluation, &square, &correction));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, reduce, &t, acosh ? &root : &a, &leading));
  if (linear_root) {
    // Interpolate acosh(1+d)/sqrt(15d/8) - 1 at the four Chebyshev
    // roots on [0, 17/128]. The last term contributes < 0.000013.
    static const double kNearAcosh[] = {
        0x1.0ca944p-5,
        -0x1.6085f4p-4,
        0x1.3c9feep-6,
        -0x1.59bb5cp-8,
    };
    const int count =
        loom_math_is_narrow_packet(evaluation) ? 3 : IREE_ARRAYSIZE(kNearAcosh);
    loom_math_value_t near_correction;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(
        evaluation, &delta, kNearAcosh, count, &near_correction));
    LOOM_INVERSE_STEP(MULF, square, correction, correction);
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, reduce, &correction, &near_correction, &correction));
    return loom_math_reconstruct_inverse(evaluation, 1, k, leading, leading,
                                         correction, out_value);
  }
  loom_math_value_t zero;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 0, &zero));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, reduce, &zero, &adjustment, &adjustment));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, acosh ? &square : &t, &correction, &adjustment, &correction));
  return loom_math_reconstruct_inverse(
      evaluation, 1, k, leading, acosh ? t : square, correction, out_value);
}

iree_status_t loom_math_build_reduced_inverse_hyperbolic(
    loom_target_math_op_t math_op, loom_math_evaluation_t* evaluation,
    loom_math_value_t* out_value) {
  const bool wide =
      loom_type_element_type(evaluation->value_type) == LOOM_SCALAR_TYPE_F64;
  const bool acosh = math_op == LOOM_TARGET_MATH_OP_ACOSHF;
  const bool atanh = math_op == LOOM_TARGET_MATH_OP_ATANHF;
  const bool packet = loom_math_is_callable_packet(evaluation);
  loom_math_value_t x = evaluation->input, one, result;
  if (!acosh) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
        evaluation, LOOM_MATH_EVALUATION_UNARY_ABSF, &x, &x));
  }
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 1, &one));
  loom_math_value_t bounded = x;
  if (packet) {
    // Range reduction must see a finite, in-domain argument in every
    // lane. Classify poles, invalid inputs and tiny results from x.
    if (acosh) {
      IREE_RETURN_IF_ERROR(loom_math_evaluation_build_clamped_encoding(
          evaluation, &x, 0x3F800000, 0x7F7FFFFF, &bounded));
    } else {
      IREE_RETURN_IF_ERROR(loom_math_evaluation_build_capped_magnitude(
          evaluation, &x, atanh ? 0x1.fffffep-1 : FLT_MAX, &bounded));
    }
    evaluation->fastmath_flags =
        LOOM_MATH_PACKET_FINITE | LOOM_TARGET_MATH_FASTMATH_FLAG_AFN;
  }
  if (atanh) {
    IREE_RETURN_IF_ERROR(
        loom_math_build_reduced_atanh(evaluation, wide, bounded, one, &result));
  } else {
    IREE_RETURN_IF_ERROR(loom_math_build_centered_inverse(
        evaluation, wide, acosh, bounded, one, &result));
  }
  evaluation->fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_NONE;
  if (atanh || acosh) {
    loom_math_value_t infinity;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, INFINITY, &infinity));
    loom_value_id_t endpoint;
    if (packet) {
      IREE_RETURN_IF_ERROR(loom_math_packet_compare_encodings(
          evaluation, LOOM_VECTOR_CMPI_PREDICATE_EQ, x, atanh ? one : infinity,
          &endpoint));
    } else {
      IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_equal(
          evaluation, &x, atanh ? &one : &infinity, &endpoint));
    }
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, endpoint, &infinity, &result, &result));
  }
  if (!acosh) {
    // The tiny odd results round directly to the signed input, even on
    // targets where an arithmetic operation would flush a subnormal.
    LOOM_INVERSE_STEP(COPYSIGNF, result, evaluation->input, result);
    loom_value_id_t regular;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_finite_interval(
        evaluation, &x, wide ? 0x1p-27 : 0x1p-12, &regular));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, regular, &result, &evaluation->input, &result));
  }
  if (atanh || acosh) {
    loom_math_value_t nan;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, NAN, &nan));
    loom_value_id_t valid;
    if (packet) {
      IREE_RETURN_IF_ERROR(loom_math_evaluation_build_magnitude_interval(
          evaluation, &x, acosh ? 1.0 : 0.0, acosh ? INFINITY : 1.0, &valid));
    } else {
      IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
          evaluation, acosh ? &x : &one, acosh ? &one : &x, &valid));
    }
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, valid, &result, &nan, &result));
  }
  *out_value = result;
  return iree_ok_status();
}

#undef LOOM_INVERSE_STEP
