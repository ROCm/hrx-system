// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/exponential.h"

#include <math.h>

#include "iree/math/logarithm.h"
#include "iree/math/scaling.h"
#include "loom/ir/float_facts.h"
#include "loom/transforms/math/packet_arithmetic.h"
#include "loom/util/numeric_format.h"

typedef loom_math_evaluation_value_t loom_math_exponential_value_t;

static const double kLog2E = 0x1.71547652b82fep0;

iree_status_t loom_math_build_gradual_exp2_f32(
    loom_math_evaluation_t* evaluation, loom_value_facts_t input_facts,
    loom_math_evaluation_value_t* out_value) {
  // Only exponents strictly between these endpoints can change when the
  // instruction flushes. At -150 ordinary exp2 rounds to even zero.
  const double minimum_normal_exponent = -126.0;
  double lower_bound, upper_bound;
  if (loom_value_facts_is_non_negative(input_facts) ||
      (loom_value_facts_as_float_range(LOOM_SCALAR_TYPE_F32, &input_facts,
                                       &lower_bound, &upper_bound) &&
       (lower_bound >= minimum_normal_exponent || upper_bound <= -150.0))) {
    return loom_math_evaluation_build_unary(evaluation,
                                            LOOM_MATH_EVALUATION_UNARY_EXP2F,
                                            &evaluation->input, out_value);
  }
  // Native exp2 is accurate in the normal range but flushes smaller results.
  // For x in [-150, -126), x + 64 is exact and its exponential is normal.
  // Multiplication by 2^-64 then rounds in the destination subnormal range.
  loom_math_exponential_value_t lower, offset, scale, one;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, minimum_normal_exponent, &lower));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 64.0, &offset));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 0x1p-64, &scale));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 1.0, &one));
  loom_value_id_t normal;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      evaluation, &evaluation->input, &lower, &normal));
  loom_math_exponential_value_t shifted, argument, factor, power;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_ADDF, &evaluation->input, &offset,
      &shifted));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, normal, &evaluation->input, &shifted, &argument));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, normal, &one, &scale, &factor));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_EXP2F, &argument, &power));
  return loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &power, &factor, out_value);
}

// With g(r) = (expm1(r) - r)/r^2, interpolate g at the Chebyshev roots on
// [-0.347, 0.347]. For n nodes the absolute error in r^2*g(r) is bounded
// by 2*exp(R)*R^2*(R/2)^n/(n+2)!, R = 0.347, before coefficient rounding.
// Keeping the linear term separate retains small differences near zero.
static const double* loom_math_exponential_coefficients(bool wide,
                                                        int* out_count) {
  static const double kBinary32[] = {
      0x1p-1, 0x1.5554dcp-3, 0x1.555518p-5, 0x1.120c00p-7, 0x1.6d119ap-10,
  };
  static const double kBinary64[] = {
      0x1p-1,
      0x1.5555555555557p-3,
      0x1.5555555555556p-5,
      0x1.11111111100b6p-7,
      0x1.6c16c16c162bfp-10,
      0x1.a01a01abfc8ddp-13,
      0x1.a01a01a6e448ep-16,
      0x1.71de01f07539bp-19,
      0x1.27e4db3f36203p-22,
      0x1.af4e70dd7207dp-26,
      0x1.1f7350a074034p-29,
  };
  *out_count = wide ? IREE_ARRAYSIZE(kBinary64) : IREE_ARRAYSIZE(kBinary32);
  return wide ? kBinary64 : kBinary32;
}

iree_status_t loom_math_exponential_correction(
    loom_math_evaluation_t* evaluation, loom_math_exponential_value_t* residual,
    loom_math_exponential_value_t* out_value) {
  const bool wide =
      loom_type_element_type(evaluation->value_type) == LOOM_SCALAR_TYPE_F64;
  int count;
  const double* coefficients = loom_math_exponential_coefficients(wide, &count);
  if (loom_math_packet_uses_split_products(evaluation) &&
      loom_type_element_type(evaluation->source_result_type) !=
          LOOM_SCALAR_TYPE_F32) {
    // On the reduced interval the sixth-order term contributes less
    // than 2.5e-6 to exp(r), below the precision of a two-part product.
    count = 4;
  }
  loom_math_exponential_value_t polynomial;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(
      evaluation, residual, coefficients, count, &polynomial));
  loom_math_exponential_value_t square;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, residual, residual,
      &square));
  return loom_math_evaluation_build_binary(evaluation,
                                           LOOM_MATH_EVALUATION_BINARY_MULF,
                                           &square, &polynomial, out_value);
}

#define LOOM_EXP_STEP(op, lhs, rhs, result)                         \
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(           \
      evaluation, LOOM_MATH_EVALUATION_BINARY_##op, &(lhs), &(rhs), \
      &(result)))

iree_status_t loom_math_build_exponential_product(
    loom_math_evaluation_t* evaluation, loom_math_exponential_value_t exponent,
    loom_math_expansion_t logarithm, bool fused, double max_abs_product,
    loom_math_exponential_value_t* out_value) {
  const bool wide =
      loom_type_element_type(evaluation->value_type) == LOOM_SCALAR_TYPE_F64;
  const loom_scalar_type_t destination =
      loom_type_element_type(evaluation->source_result_type);
  loom_numeric_float_encoding_t encoding;
  loom_numeric_float_encoding(destination, &encoding);
  const int bias = (int)(encoding.one_magnitude >> encoding.mantissa_bit_count);
  const int half_minimum = -bias - encoding.mantissa_bit_count;
  loom_math_expansion_t product;
  IREE_RETURN_IF_ERROR(loom_math_compensated_product(
      evaluation, exponent, logarithm.high, fused, &product));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &exponent, &logarithm.low, &product.low, &product.low));
  loom_math_exponential_value_t zero;
  // A full binade of headroom puts every result strictly in the destination's
  // normal range, including the low word and rounding of the integer scale.
  const bool normal_result = max_abs_product <= bias - 2;
  if (!normal_result) {
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, 0.0, &zero));
    // Every finite, nonzero result has a log2 well inside this interval. Beyond
    // it the low word cannot change the outcome, and a unit significand scaled
    // by +/-limit rounds to the required infinity or zero.
    loom_math_exponential_value_t limit, magnitude, saturation_scale;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
        evaluation, wide ? 2048.0 : 256.0, &limit));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
        evaluation, LOOM_MATH_EVALUATION_UNARY_ABSF, &product.high,
        &magnitude));
    loom_value_id_t in_range;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
        evaluation, &limit, &magnitude, &in_range));
    // Replace both words together. An overflowing high word can leave a NaN
    // correction, whereas an out-of-range exponent needs zero remainder.
    LOOM_EXP_STEP(COPYSIGNF, limit, product.high, saturation_scale);
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, in_range, &product.high, &saturation_scale, &product.high));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, in_range, &product.low, &zero, &product.low));
  }
  loom_math_exponential_value_t scale, fraction;
  // Subtracting the nearest integer from the high word is exact. The low
  // word then contributes at the precision of the fractional remainder.
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_ROUNDEVENF, &product.high,
      &scale));
  LOOM_EXP_STEP(SUBF, product.high, scale, fraction);
  LOOM_EXP_STEP(ADDF, fraction, product.low, fraction);
  loom_math_exponential_value_t residual, ln_two, correction, one, term, result;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, 0x1.62e42fefa39efp-1, &ln_two));
  LOOM_EXP_STEP(MULF, fraction, ln_two, residual);
  IREE_RETURN_IF_ERROR(
      loom_math_exponential_correction(evaluation, &residual, &correction));
  LOOM_EXP_STEP(ADDF, residual, correction, term);
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 1, &one));
  LOOM_EXP_STEP(ADDF, one, term, result);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_integral_scale(
      evaluation, result, scale, &result));
  if (normal_result) {
    *out_value = result;
    return iree_ok_status();
  }
  // The rounded significand can be exactly one on both sides of the
  // zero/minimum-subnormal midpoint. The reduced argument still has its sign.
  loom_math_exponential_value_t boundary, smallest, edge;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, half_minimum, &boundary));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, iree_math_ldexp_f64(1, half_minimum + 1), &smallest));
  loom_value_id_t at_boundary, nonpositive;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_equal(
      evaluation, &scale, &boundary, &at_boundary));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      evaluation, &zero, &fraction, &nonpositive));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, nonpositive, &zero, &smallest, &edge));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, at_boundary, &edge, &result, out_value));
  if (loom_scalar_type_bitwidth(destination) < 32 &&
      encoding.special_layout == LOOM_NUMERIC_FLOAT_SPECIAL_LAYOUT_IEEE) {
    // A wide result can also round exactly to the narrow overflow midpoint.
    // Only that single carrier value needs a decision before the final cast.
    const double unit = iree_math_ldexp_f64(1, bias + 1);
    const double half_ulp =
        iree_math_ldexp_f64(1, -encoding.mantissa_bit_count - 2);
    loom_math_exponential_value_t midpoint, cutoff, largest;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
        evaluation, unit * (1.0 - half_ulp), &midpoint));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
        evaluation, iree_math_log2_f64(1.0 - half_ulp), &cutoff));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
        evaluation, unit * (1.0 - 2.0 * half_ulp), &largest));
    loom_value_id_t ambiguous, overflows;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_equal(
        evaluation, out_value, &midpoint, &ambiguous));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
        evaluation, &fraction, &cutoff, &overflows));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, overflows, &midpoint, &largest, &edge));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, ambiguous, &edge, out_value, out_value));
  }
  return iree_ok_status();
}

// The leading product is exact throughout the finite reconstruction range.
static iree_status_t loom_math_exponential_residual(
    loom_math_evaluation_t* evaluation, bool wide, double step,
    loom_math_exponential_value_t input, loom_math_exponential_value_t exponent,
    loom_math_exponential_value_t* out_residual) {
  const double leading = step * loom_math_ln2_high(wide);
  const double trailing = step * loom_math_ln2_low(wide);
  if (loom_math_packet_uses_split_products(evaluation)) {
    return loom_math_packet_reduce_multiple(evaluation, input, exponent,
                                            (float)leading, (float)trailing,
                                            out_residual);
  }
  loom_math_exponential_value_t high, low;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, -leading, &high));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, -trailing, &low));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &exponent, &high, &input, out_residual));
  return loom_math_evaluation_build_multiply_add(evaluation, &exponent, &low,
                                                 out_residual, out_residual);
}

iree_status_t loom_math_packet_reduce_exponential(
    loom_math_evaluation_t* evaluation, loom_math_exponential_value_t input,
    loom_math_exponential_value_t* out_grid,
    loom_math_exponential_value_t* out_residual) {
  // The F32 spacing doubles at 2^24. Place k=256 there so that every
  // integer selected for the split reduction is exactly representable in
  // BF16. Only subnormal weighted results need the last, coarser centers.
  const bool split = loom_math_packet_uses_split_products(evaluation);
  loom_math_exponential_value_t slope, origin, k;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, kLog2E, &slope));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, split ? 0x1p24 - 256 : 0x1.8p23, &origin));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &input, &slope, &origin, out_grid));
  LOOM_EXP_STEP(SUBF, *out_grid, origin, k);
  if (split) {
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, 0x1.8p23, &origin));
    LOOM_EXP_STEP(ADDF, k, origin, *out_grid);
  }
  return loom_math_exponential_residual(evaluation, false, 1.0, input, k,
                                        out_residual);
}

// For x <= 0, exp(x) = 2^(k+64) * (2^-64 * exp(x - k*ln(2))).
// Both factors stay normal even when the product is subnormal. Include
// the bias and the shift in the rounding grid to get k and its exponent
// field from the same addition.
iree_status_t loom_math_exponential_nonpositive(
    loom_math_evaluation_t* evaluation, loom_math_exponential_value_t argument,
    bool native_exp2, loom_math_exponential_value_t* out_value) {
  const bool wide =
      loom_type_element_type(evaluation->value_type) == LOOM_SCALAR_TYPE_F64;
  loom_math_exponential_value_t floor, input, log2_e, grid, rounded;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, wide ? -746.0 : -105.0, &floor));
  loom_value_id_t below;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater(
      evaluation, &floor, &argument, &below));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, below, &floor, &argument, &input));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, kLog2E, &log2_e));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, wide ? 0x1.8p52 + 1023 + 64 : 0x1.8p23 + 127 + 64, &grid));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &input, &log2_e, &grid, &rounded));
  loom_math_exponential_value_t exponent, residual, factor;
  LOOM_EXP_STEP(SUBF, rounded, grid, exponent);
  IREE_RETURN_IF_ERROR(loom_math_exponential_residual(
      evaluation, wide, 1.0, input, exponent, &residual));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_shifted_encoding(
      evaluation, &rounded, wide ? 52 : 23, &factor));

  loom_math_exponential_value_t unit, significand;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 0x1p-64, &unit));
  if (native_exp2) {
    // Convert only the reduced argument to base two. Rounding x*log2(e)
    // directly would grow the relative error with the depth of the tail.
    loom_math_exponential_value_t power, reduced;
    LOOM_EXP_STEP(MULF, residual, log2_e, power);
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
        evaluation, LOOM_MATH_EVALUATION_UNARY_EXP2F, &power, &reduced));
    LOOM_EXP_STEP(MULF, reduced, unit, significand);
  } else {
    loom_math_exponential_value_t correction, difference;
    IREE_RETURN_IF_ERROR(
        loom_math_exponential_correction(evaluation, &residual, &correction));
    LOOM_EXP_STEP(ADDF, residual, correction, difference);
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
        evaluation, &difference, &unit, &unit, &significand));
  }
  return loom_math_evaluation_build_binary(evaluation,
                                           LOOM_MATH_EVALUATION_BINARY_MULF,
                                           &significand, &factor, out_value);
}

// Reduce x to an integral power of two and a natural-log residual near zero.
static iree_status_t loom_math_exponential_reduce(
    loom_math_evaluation_t* arithmetic, loom_target_math_op_t math_op,
    bool wide, loom_math_exponential_value_t* out_exponent,
    loom_math_exponential_value_t* out_residual) {
  const bool base_two = math_op == LOOM_TARGET_MATH_OP_EXP2F;
  const double lower = math_op == LOOM_TARGET_MATH_OP_EXPM1F
                           ? (wide ? -40.0 : -20.0)
                       : base_two ? (wide ? -1076.0 : -151.0)
                                  : (wide ? -746.0 : -105.0);
  const double upper =
      base_two ? (wide ? 1024.0 : 128.0) : (wide ? 710.0 : 89.0);
  loom_math_exponential_value_t input;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_clamp(
      arithmetic, &arithmetic->input, lower, upper, &input));
  loom_math_exponential_value_t scaled = input;
  if (!base_two) {
    loom_math_exponential_value_t log2_e;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(arithmetic, kLog2E, &log2_e));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        arithmetic, LOOM_MATH_EVALUATION_BINARY_MULF, &input, &log2_e,
        &scaled));
  }
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      arithmetic, LOOM_MATH_EVALUATION_UNARY_ROUNDEVENF, &scaled,
      out_exponent));
  if (base_two) {
    // The fractional exponent is exact. One multiply converts it to the
    // polynomial's natural-log interval.
    loom_math_exponential_value_t fraction, ln_two;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        arithmetic, LOOM_MATH_EVALUATION_BINARY_SUBF, &input, out_exponent,
        &fraction));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
        arithmetic, 0x1.62e42fefa39efp-1, &ln_two));
    return loom_math_evaluation_build_binary(arithmetic,
                                             LOOM_MATH_EVALUATION_BINARY_MULF,
                                             &fraction, &ln_two, out_residual);
  }
  return loom_math_exponential_residual(arithmetic, wide, 1.0, input,
                                        *out_exponent, out_residual);
}

// Write |x| = k*ln(2) + r. If exp(r) = 1 + r + t*(P(t) + r*Q(t)),
// t = r*r, then
//
//   sinh(|x|) = 2^(k-1) * [(A + B*r) + t*(A*P(t) + B*r*Q(t))]
//
// with w = 2^(-2k), A = 1 - w and B = 1 + w. Exchanging A and B
// gives cosh. For k=0, sinh has A=0 and retains the small odd terms
// without subtracting rounded exponentials.
static iree_status_t loom_math_build_hyperbolic(
    loom_math_evaluation_t* evaluation, bool wide, bool odd,
    loom_math_exponential_value_t* out_value) {
  loom_math_exponential_value_t magnitude, input, log2_e, scaled, grid, rounded;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_ABSF, &evaluation->input,
      &magnitude));
  // Both endpoints are in the first overflowing binade of exp(x)/2.
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_capped_magnitude(
      evaluation, &magnitude, wide ? 710.5 : 89.5, &input));
  // Select the original bits for tiny odd results, even on a flushing
  // target. Testing the interval now shortens the magnitude's live range.
  const double minimum = odd ? (wide ? 0x1p-27 : 0x1p-12) : 0.0;
  loom_value_id_t regular;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_finite_interval(
      evaluation, &magnitude, minimum, &regular));
  // The unsigned cap also bounds unordered inputs. Only the final exponent
  // adjustment can overflow, so all intermediate BF16 components are finite.
  const bool split = loom_math_packet_uses_split_products(evaluation);
  if (split) {
    evaluation->fastmath_flags |= LOOM_MATH_PACKET_FINITE;
  }
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, kLog2E, &log2_e));
  LOOM_EXP_STEP(MULF, input, log2_e, scaled);
  // Rounding on the unit grid gives both the floating integer and its
  // bits for exponent adjustment without a float-to-integer conversion.
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, wide ? 0x1.8p52 : 0x1.8p23, &grid));
  LOOM_EXP_STEP(ADDF, scaled, grid, rounded);
  loom_math_exponential_value_t exponent, residual, field;
  LOOM_EXP_STEP(SUBF, rounded, grid, exponent);
  IREE_RETURN_IF_ERROR(loom_math_exponential_residual(
      evaluation, wide, 1.0, input, exponent, &residual));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_shifted_encoding(
      evaluation, &rounded, wide ? 52 : 23, &field));

  // Subtract 2k exponent units from 1. Cap k at 13 or 28 for the
  // weight alone. Beyond that point 1 +/- 2^(-2k) both round to 1.
  const loom_math_evaluation_binary_op_t even_op =
      odd ? LOOM_MATH_EVALUATION_BINARY_SUBF : LOOM_MATH_EVALUATION_BINARY_ADDF;
  const loom_math_evaluation_binary_op_t odd_op =
      odd ? LOOM_MATH_EVALUATION_BINARY_ADDF : LOOM_MATH_EVALUATION_BINARY_SUBF;
  loom_math_exponential_value_t one, bounded_field, decrement, weight, a;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 1.0, &one));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_capped_magnitude(
      evaluation, &field, wide ? 0x1p-995 : 0x1p-114, &bounded_field));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_shifted_encoding(
      evaluation, &bounded_field, 1, &decrement));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
      evaluation, &one, &decrement, &weight));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(evaluation, even_op,
                                                         &one, &weight, &a));

  loom_math_exponential_value_t linear, leading;
  if (split) {
    // (1 +/- w)*v = v +/- w*v. Adjusting the exponent of v replaces
    // two split multiplies in the linear and even terms.
    // Clip the decrement for r at |r| to preserve its sign at zero.
    // For k=0 the shift is zero. For k>0 a subnormal w*r is immaterial
    // beside A >= 3/4.
    loom_math_exponential_value_t absolute, shift, weighted;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
        evaluation, LOOM_MATH_EVALUATION_UNARY_ABSF, &residual, &absolute));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_minimum_encoding(
        evaluation, &absolute, &decrement, /*is_signed=*/false, &shift));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
        evaluation, &residual, &shift, &weighted));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, odd_op, &residual, &weighted, &linear));
  } else {
    loom_math_exponential_value_t b;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(evaluation, odd_op,
                                                           &one, &weight, &b));
    LOOM_EXP_STEP(MULF, b, residual, linear);
  }
  LOOM_EXP_STEP(ADDF, linear, a, leading);

  int count;
  const double* coefficients = loom_math_exponential_coefficients(wide, &count);
  if (split && loom_type_element_type(evaluation->source_result_type) !=
                   LOOM_SCALAR_TYPE_F32) {
    // The omitted fifth- and sixth-order terms contribute less than 4.5e-5
    // to exp(r) on the reduced interval.
    count = 3;
  }
  loom_math_exponential_value_t square, even_terms, odd_terms;
  LOOM_EXP_STEP(MULF, residual, residual, square);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_strided_polynomial(
      evaluation, &square, coefficients, (count + 1) / 2, 2, &even_terms));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_strided_polynomial(
      evaluation, &square, coefficients + 1, count / 2, 2, &odd_terms));
  loom_math_exponential_value_t correction, result;
  if (split) {
    // P >= 1/2, so w*P always stays normal.
    loom_math_exponential_value_t weighted;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
        evaluation, &even_terms, &decrement, &weighted));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, even_op, &even_terms, &weighted, &correction));
  } else {
    LOOM_EXP_STEP(MULF, a, even_terms, correction);
  }
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &linear, &odd_terms, &correction, &correction));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &square, &correction, &leading, &result));
  evaluation->fastmath_flags &= ~LOOM_MATH_PACKET_FINITE;

  // The smallest normal encodes one exponent unit. Subtract (1-k) units
  // from the significand, retaining finite values even when 2^(k-1)
  // itself overflows. A carry into the all-ones exponent saturates.
  loom_math_exponential_value_t unit, adjustment;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, wide ? 0x1p-1022 : 0x1p-126, &unit));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
      evaluation, &unit, &field, &adjustment));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
      evaluation, &result, &adjustment, &result));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_capped_magnitude(
      evaluation, &result, INFINITY, &result));
  if (odd) {
    LOOM_EXP_STEP(COPYSIGNF, result, evaluation->input, result);
  }
  // Outside the interval sinh returns x, while cosh returns |x|.
  return loom_math_evaluation_build_select(
      evaluation, regular, &result, odd ? &evaluation->input : &magnitude,
      out_value);
}

// Write x = k*ln(2)/2 + r, p = 2^-k, and t = tanh(r). The addition
// formula gives tanh(x) = B + p*((3-p)*t-B)/(1+p+B*t) for B = 1-p.
// This reduces to t when k = 0. Delay the first change of center to
// bound the error in the correction subtracted from B.
iree_status_t loom_math_build_reduced_tanh(
    loom_math_evaluation_t* evaluation,
    loom_math_exponential_value_t* out_value) {
  const bool wide =
      loom_type_element_type(evaluation->value_type) == LOOM_SCALAR_TYPE_F64;
  loom_math_exponential_value_t magnitude, input;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_ABSF, &evaluation->input,
      &magnitude));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_capped_magnitude(
      evaluation, &magnitude, wide ? 22 : 11, &input));

  // The cap bounds the polynomial even for unordered lanes. Restore
  // exceptional and signed tiny results from the original bits below.
  const bool packet = loom_math_is_callable_packet(evaluation);
  const bool split = loom_math_packet_uses_split_products(evaluation);
  const bool inline_f32 = !packet && !wide;
  if (packet) {
    evaluation->fastmath_flags =
        LOOM_MATH_PACKET_FINITE | LOOM_TARGET_MATH_FASTMATH_FLAG_AFN;
  }

  // Packets and F64 bias the intervals by 3/8. Inline F32 division can
  // use an approximate reciprocal. A bias of 11/16 delays k=1 until
  // x = 19*ln(2)/32, where tanh(x) > 3/8. While the result is below
  // 1/2, the correction to B=1/2 is then smaller than 1/8.
  // F32 spacing is one below 2^24 and two above. Adding 11/16 at that
  // origin rounds back to 2^24, so even at x=0 the index stays nonnegative.
  const double origin =
      inline_f32 ? 0x1p24 : (wide ? 0x1.8p52 + 1023 : 0x1.8p23 + 127);
  loom_math_exponential_value_t slope, shift, grid, scaled, rounded;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, -2 * kLog2E, &slope));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, inline_f32 ? 0.6875 : 0.375, &shift));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, origin, &grid));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &input, &slope, &shift, &scaled));
  LOOM_EXP_STEP(ADDF, grid, scaled, rounded);
  loom_math_exponential_value_t k, power, residual;
  LOOM_EXP_STEP(SUBF, grid, rounded, k);
  if (inline_f32) {
    // Rebase 2^24-k to 2^23+(127-k) so its low bits encode p's exponent.
    loom_math_exponential_value_t rebias;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, 0x1p23 - 127, &rebias));
    LOOM_EXP_STEP(SUBF, rounded, rebias, rounded);
  }
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_shifted_encoding(
      evaluation, &rounded, wide ? 52 : 23, &power));
  if (inline_f32) {
    // The F32 value nearest ln(2)/2 has error < 2^-29 and three trailing
    // zero bits. Products through k=11 are exact even without contraction.
    // Later intervals attenuate the reduction error by tanh'(x) < 4*2^-k.
    loom_math_exponential_value_t negative_step;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
        evaluation, -0x1.62e43p-2, &negative_step));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
        evaluation, &k, &negative_step, &input, &residual));
  } else {
    IREE_RETURN_IF_ERROR(loom_math_exponential_residual(evaluation, wide, 0.5,
                                                        input, k, &residual));
  }

  // Interpolate (tanh(r)/r-1)/r^2 at the Chebyshev roots in r^2. The
  // delayed F32 interval needs [0, 11/64]. Packets and F64 use [0, 3/32].
  static const double kBinary32[] = {
      -0x1.555552p-2,
      0x1.110be8p-3,
      -0x1.b7bc10p-5,
      0x1.38ceb4p-6,
  };
  static const double kPacket[] = {
      -0x1.555556p-2,
      0x1.11102ep-3,
      -0x1.b95cbap-5,
      0x1.4c7168p-6,
  };
  static const double kBinary64[] = {
      -0x1.5555555555555p-2,  0x1.11111111109ddp-3,  -0x1.ba1ba1b88787bp-5,
      0x1.664f47748f652p-6,   -0x1.226ddc79d094dp-7, 0x1.d6b3f367974a5p-9,
      -0x1.7a745e1ff6089p-10, 0x1.0a4aca7fd3ab7p-11,
  };
  loom_math_exponential_value_t square, cubic, polynomial, t;
  LOOM_EXP_STEP(MULF, residual, residual, square);
  // Omitting the last two packet terms changes t/r by less than 0.000047.
  const int count = wide ? IREE_ARRAYSIZE(kBinary64)
                    : loom_math_is_narrow_packet(evaluation)
                        ? 2
                        : IREE_ARRAYSIZE(kBinary32);
  const double* coefficients =
      wide ? kBinary64 : (packet ? kPacket : kBinary32);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(
      evaluation, &square, coefficients, count, &polynomial));
  LOOM_EXP_STEP(MULF, square, residual, cubic);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &cubic, &polynomial, &residual, &t));

  loom_math_exponential_value_t one, center, intercept, factor;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 1, &one));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, split ? 3.25 : 3, &factor));
  LOOM_EXP_STEP(SUBF, one, power, center);
  loom_math_exponential_value_t offset = power;
  if (split) {
    // When an adder aligns operands to the coarser exponent, subtracting
    // from B = 1/2 can lose a bit of a result just above 1/4. Recenter at
    // 1 - 5p/4 instead. The same denominator now divides
    // p * ((13/4 - 5p/4) * t + 5p/4 - 3/4).
    loom_math_exponential_value_t scale, bias;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, 1.25, &scale));
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, 0.75, &bias));
    LOOM_EXP_STEP(MULF, scale, power, offset);
    LOOM_EXP_STEP(SUBF, offset, bias, intercept);
  } else {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
        evaluation, LOOM_MATH_EVALUATION_UNARY_NEGF, &center, &intercept));
  }
  LOOM_EXP_STEP(SUBF, factor, offset, factor);
  loom_math_exponential_value_t numerator, denominator, result;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &factor, &t, &intercept, &numerator));
  LOOM_EXP_STEP(MULF, power, numerator, numerator);
  LOOM_EXP_STEP(ADDF, one, power, denominator);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &center, &t, &denominator, &denominator));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_bounded_ratio(
      evaluation, numerator, denominator, &result));
  if (split) {
    // (5/8 - 5p/4) vanishes at k = 1 and stays below 1 even as the
    // result saturates. The first interval needs no reconstruction.
    loom_math_exponential_value_t tail;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, 0.625, &tail));
    LOOM_EXP_STEP(SUBF, tail, offset, tail);
    LOOM_EXP_STEP(ADDF, result, tail, result);
    LOOM_EXP_STEP(ADDF, result, shift, result);
    loom_value_id_t first;
    IREE_RETURN_IF_ERROR(loom_math_packet_compare_encodings(
        evaluation, LOOM_VECTOR_CMPI_PREDICATE_EQ, power, one, &first));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, first, &t, &result, &result));
  } else {
    LOOM_EXP_STEP(ADDF, center, result, result);
  }
  evaluation->fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_NONE;
  LOOM_EXP_STEP(COPYSIGNF, result, evaluation->input, result);
  // Tiny inputs round to themselves. NaNs are unordered and take the
  // same path. Either infinity uses the signed saturated result.
  loom_value_id_t regular;
  if (packet) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_magnitude_interval(
        evaluation, &magnitude, 0x1p-12, INFINITY, &regular));
  } else {
    loom_math_exponential_value_t tiny;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
        evaluation, wide ? 0x1p-27 : 0x1p-12, &tiny));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
        evaluation, &magnitude, &tiny, &regular));
  }
  return loom_math_evaluation_build_select(evaluation, regular, &result,
                                           &evaluation->input, out_value);
}
#undef LOOM_EXP_STEP

static iree_status_t loom_math_exponential_select_constants(
    loom_math_evaluation_t* arithmetic, loom_value_id_t condition,
    double true_value, double false_value,
    loom_math_exponential_value_t* out_value) {
  loom_math_exponential_value_t on_true, on_false;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(arithmetic, true_value, &on_true));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(arithmetic, false_value, &on_false));
  return loom_math_evaluation_build_select(arithmetic, condition, &on_true,
                                           &on_false, out_value);
}

iree_status_t loom_math_exponential_prepare_scale(
    loom_math_evaluation_t* evaluation, loom_math_exponential_value_t* exponent,
    loom_math_exponential_value_t* lhs, loom_math_exponential_value_t* rhs,
    loom_math_exponential_value_t* one,
    loom_math_exponential_scale_t* out_scale) {
  // Express small results in units of the smallest normal.
  const bool wide =
      loom_type_element_type(evaluation->value_type) == LOOM_SCALAR_TYPE_F64;
  loom_math_exponential_value_t shift, zero, offset, power;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, wide ? 1022.0 : 126.0, &shift));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 0.0, &zero));
  loom_value_id_t small;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      evaluation, lhs, rhs, &small));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, small, &shift, &zero, &offset));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_ADDF, exponent, &offset, &power));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_normal_power_of_two(
      evaluation, &power, &out_scale->factor));
  return loom_math_evaluation_build_select(evaluation, small, one, &zero,
                                           &out_scale->bias);
}

iree_status_t loom_math_exponential_apply_scale(
    loom_math_evaluation_t* evaluation, loom_math_exponential_scale_t* scale,
    loom_math_exponential_value_t* significand,
    loom_math_exponential_value_t* out_value) {
  // Adding one rounds on the subnormal grid. Subtracting its encoding restores
  // the result even on hardware that flushes floating-point subnormals.
  loom_math_exponential_value_t result;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &scale->factor, significand, &scale->bias, &result));
  return loom_math_evaluation_build_subtract_encodings(evaluation, &result,
                                                       &scale->bias, out_value);
}

static iree_status_t loom_math_exponential_reconstruct_approximate(
    loom_math_evaluation_t* arithmetic, bool wide,
    loom_math_exponential_value_t* exponent,
    loom_math_exponential_value_t* residual,
    loom_math_exponential_value_t* correction,
    loom_math_exponential_value_t* out_value) {
  // Splitting the exponent at zero keeps both factors normal across the
  // whole range. Approximate evaluation permits the last multiply to flush.
  const double split = wide ? 512.0 : 64.0;
  loom_math_exponential_value_t zero;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(arithmetic, 0.0, &zero));
  loom_value_id_t upper_half;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      arithmetic, exponent, &zero, &upper_half));
  loom_math_exponential_value_t shift, tail, main_exponent, scale, reduced,
      result;
  IREE_RETURN_IF_ERROR(loom_math_exponential_select_constants(
      arithmetic, upper_half, split, -split, &shift));
  IREE_RETURN_IF_ERROR(loom_math_exponential_select_constants(
      arithmetic, upper_half, wide ? 0x1p512 : 0x1p64,
      wide ? 0x1p-512 : 0x1p-64, &tail));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      arithmetic, LOOM_MATH_EVALUATION_BINARY_SUBF, exponent, &shift,
      &main_exponent));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_normal_power_of_two(
      arithmetic, &main_exponent, &scale));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      arithmetic, LOOM_MATH_EVALUATION_BINARY_ADDF, residual, correction,
      &reduced));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      arithmetic, &scale, &reduced, &scale, &result));
  return loom_math_evaluation_build_binary(
      arithmetic, LOOM_MATH_EVALUATION_BINARY_MULF, &result, &tail, out_value);
}

iree_status_t loom_math_build_exponential(
    loom_target_math_op_t math_op, loom_math_evaluation_t* evaluation,
    loom_math_exponential_value_t* out_value) {
  // Source permissions do not apply to the range-reduction intermediates.
  // Reassociation would erase the split correction and small differences.
  loom_math_evaluation_t arithmetic = *evaluation;
  arithmetic.fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_NONE;
  arithmetic.recipe_fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_NONE;
  const bool wide =
      loom_type_element_type(arithmetic.value_type) == LOOM_SCALAR_TYPE_F64;
  if (math_op == LOOM_TARGET_MATH_OP_SINHF ||
      math_op == LOOM_TARGET_MATH_OP_COSHF) {
    if (loom_math_is_callable_packet(evaluation)) {
      arithmetic.fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_AFN;
    }
    return loom_math_build_hyperbolic(
        &arithmetic, wide, math_op == LOOM_TARGET_MATH_OP_SINHF, out_value);
  }
  const bool base_two = math_op == LOOM_TARGET_MATH_OP_EXP2F;
  const bool difference = math_op == LOOM_TARGET_MATH_OP_EXPM1F;
  loom_math_exponential_value_t exponent, residual;
  IREE_RETURN_IF_ERROR(loom_math_exponential_reduce(&arithmetic, math_op, wide,
                                                    &exponent, &residual));
  loom_math_exponential_value_t correction;
  IREE_RETURN_IF_ERROR(
      loom_math_exponential_correction(&arithmetic, &residual, &correction));

  if (!difference &&
      (evaluation->fastmath_flags & LOOM_TARGET_MATH_FASTMATH_FLAG_AFN)) {
    return loom_math_exponential_reconstruct_approximate(
        &arithmetic, wide, &exponent, &residual, &correction, out_value);
  }
  loom_math_exponential_value_t one;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(&arithmetic, 1.0, &one));
  // The last reduction cell can have k = emax + 1. Build a normal scale
  // and apply its factor of two separately so the last finite results survive.
  loom_math_exponential_value_t upper_exponent, two, tail, main_exponent;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      &arithmetic, wide ? 1023.0 : 127.0, &upper_exponent));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(&arithmetic, 2.0, &two));
  loom_value_id_t fits;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      &arithmetic, &upper_exponent, &exponent, &fits));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      &arithmetic, fits, &exponent, &upper_exponent, &main_exponent));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_select(&arithmetic, fits, &one, &two, &tail));
  loom_math_exponential_value_t result;
  if (difference) {
    // (scale * r + (scale - 1) + scale * correction) * tail.
    // When tail is two, scale is so large that scale - 1 and scale - 1/2
    // both round to scale.
    // In the first positive reduction cell 2*r cancels part of one.
    // Add the nonlinear correction after that cancellation. Rounding it
    // into r first would lose precision in the difference.
    loom_math_exponential_value_t scale, addend;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_normal_power_of_two(
        &arithmetic, &main_exponent, &scale));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        &arithmetic, LOOM_MATH_EVALUATION_BINARY_SUBF, &scale, &one, &addend));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
        &arithmetic, &scale, &residual, &addend, &result));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
        &arithmetic, &scale, &correction, &result, &result));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        &arithmetic, LOOM_MATH_EVALUATION_BINARY_MULF, &result, &tail,
        &result));
    // In this interval expm1 rounds to the input. Selecting the source value
    // also preserves subnormal bits and negative zero under flush-to-zero.
    loom_math_exponential_value_t magnitude, threshold;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
        &arithmetic, LOOM_MATH_EVALUATION_UNARY_ABSF, &arithmetic.input,
        &magnitude));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
        &arithmetic, wide ? 0x1p-54 : 0x1p-25, &threshold));
    loom_value_id_t tiny;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
        &arithmetic, &threshold, &magnitude, &tiny));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        &arithmetic, tiny, &arithmetic.input, &result, &result));
  } else {
    // For exp the threshold is log(min_normal) rounded toward -infinity.
    const double minimum_exponent = wide ? -1022.0 : -126.0;
    loom_math_exponential_value_t threshold;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(&arithmetic,
                                            base_two ? minimum_exponent
                                            : wide   ? -0x1.6232bdd7abcd3p+9
                                                     : -0x1.5d58ap+6,
                                            &threshold));
    loom_math_exponential_scale_t scale;
    IREE_RETURN_IF_ERROR(loom_math_exponential_prepare_scale(
        &arithmetic, &main_exponent, &threshold, &arithmetic.input, &one,
        &scale));
    loom_math_exponential_value_t reduced, mantissa;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        &arithmetic, LOOM_MATH_EVALUATION_BINARY_ADDF, &residual, &correction,
        &reduced));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        &arithmetic, LOOM_MATH_EVALUATION_BINARY_ADDF, &one, &reduced,
        &mantissa));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        &arithmetic, LOOM_MATH_EVALUATION_BINARY_MULF, &mantissa, &tail,
        &mantissa));
    IREE_RETURN_IF_ERROR(loom_math_exponential_apply_scale(&arithmetic, &scale,
                                                           &mantissa, &result));
  }
  *out_value = result;
  return iree_ok_status();
}
