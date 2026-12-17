// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/inverse_trigonometry.h"

#include <math.h>

#include "loom/transforms/math/packet_arithmetic.h"

typedef loom_math_evaluation_value_t loom_math_value_t;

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
#define LOOM_SELECT(condition, lhs, rhs, result)          \
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select( \
      evaluation, (condition), &(lhs), &(rhs), &(result)))

static const double kHalfPi = 0x1.921fb54442d18p+0;

// Residual after the leading constant rounds to the working precision.
static double loom_math_half_pi_tail(loom_scalar_type_t element) {
  return element == LOOM_SCALAR_TYPE_F64 ? 0x1.1a62633145c07p-54
                                         : -0x1.777a5cp-25;
}

// Both reduced angles have the form r + r*z*P(z), z = r*r. Fix the
// leading coefficient at one and interpolate (f(sqrt(z))/sqrt(z)-1)/z
// at the largest n of n+1 Chebyshev roots on [0, 1] for atan and [0, 1/4]
// for asin. Narrow sources use shorter polynomials in binary32 lanes.
#define LOOM_CORRECTION(name, element, square, result)           \
  do {                                                           \
    const double* coefficients = k##name##32;                    \
    int count = IREE_ARRAYSIZE(k##name##32);                     \
    if ((element) == LOOM_SCALAR_TYPE_F64) {                     \
      coefficients = k##name##64;                                \
      count = IREE_ARRAYSIZE(k##name##64);                       \
    } else if ((element) != LOOM_SCALAR_TYPE_F32) {              \
      coefficients = k##name##Narrow;                            \
      count = IREE_ARRAYSIZE(k##name##Narrow);                   \
    }                                                            \
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(  \
        evaluation, &(square), coefficients, count, &(result))); \
    LOOM_BINARY(MULF, square, result, result);                   \
  } while (0)

// Finite, nonzero FP8 and F16 coordinates and their ratios are normal in F32.
static bool loom_math_angle_has_wide_exponent(loom_scalar_type_t element) {
  return element == LOOM_SCALAR_TYPE_F32 || element == LOOM_SCALAR_TYPE_F64 ||
         element == LOOM_SCALAR_TYPE_BF16;
}

// All comparisons order nonnegative magnitudes, except 0 > x when
// selecting a quadrant. The encoding comparison also sees the sign of -0.
// A packet checks its domain explicitly because NaNs sort above infinity.
static iree_status_t loom_math_angle_greater(loom_math_evaluation_t* evaluation,
                                             const loom_math_value_t* left,
                                             const loom_math_value_t* right,
                                             loom_value_id_t* out_condition) {
  if (loom_math_is_callable_packet(evaluation)) {
    return loom_math_packet_compare_encodings(evaluation,
                                              LOOM_VECTOR_CMPI_PREDICATE_SGT,
                                              *left, *right, out_condition);
  }
  return loom_math_evaluation_build_ordered_greater(evaluation, left, right,
                                                    out_condition);
}

static iree_status_t loom_math_angle_equal(loom_math_evaluation_t* evaluation,
                                           const loom_math_value_t* left,
                                           const loom_math_value_t* right,
                                           loom_value_id_t* out_condition) {
  if (loom_math_is_callable_packet(evaluation)) {
    return loom_math_packet_compare_encodings(evaluation,
                                              LOOM_VECTOR_CMPI_PREDICATE_EQ,
                                              *left, *right, out_condition);
  }
  return loom_math_evaluation_build_ordered_equal(evaluation, left, right,
                                                  out_condition);
}

static iree_status_t loom_math_angle_domain(loom_math_evaluation_t* evaluation,
                                            loom_math_value_t magnitude,
                                            double limit,
                                            loom_math_value_t* value) {
  if (loom_math_is_callable_packet(evaluation)) {
    loom_math_value_t bound, nan;
    LOOM_CONSTANT(limit, bound);
    LOOM_CONSTANT(NAN, nan);
    loom_value_id_t invalid;
    IREE_RETURN_IF_ERROR(
        loom_math_angle_greater(evaluation, &magnitude, &bound, &invalid));
    LOOM_SELECT(invalid, nan, *value, *value);
  }
  return iree_ok_status();
}

// Both odd functions round to x for |x| < 2^-27, even in binary64. A floating
// addition of the vanishing correction may otherwise flush a subnormal x.
static iree_status_t loom_math_finish_odd_angle(
    loom_math_evaluation_t* evaluation, loom_math_value_t magnitude,
    loom_math_value_t result, loom_math_value_t* out_value) {
  if ((loom_math_is_callable_packet(evaluation) ||
       evaluation->rewriter->math_policy->may_flush_subnormals) &&
      loom_math_angle_has_wide_exponent(
          loom_type_element_type(evaluation->source_result_type))) {
    loom_math_value_t threshold;
    LOOM_CONSTANT(0x1p-27, threshold);
    loom_value_id_t tiny;
    IREE_RETURN_IF_ERROR(
        loom_math_angle_greater(evaluation, &threshold, &magnitude, &tiny));
    LOOM_SELECT(tiny, evaluation->input, result, result);
  }
  return loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_COPYSIGNF, &result,
      &evaluation->input, out_value);
}

static iree_status_t loom_math_build_reduced_atan(
    loom_math_evaluation_t* evaluation, loom_math_value_t ratio,
    loom_math_value_t* out_value) {
  static const double kAtanNarrow[] = {-0x1.5504bap-2, 0x1.90b1e2p-3,
                                       -0x1.efcfb6p-4, 0x1.d3fd44p-5,
                                       -0x1.b42982p-7};
  static const double kAtan32[] = {
      -0x1.5554b4p-2, 0x1.997214p-3, -0x1.22d588p-3, 0x1.b34c0cp-4,
      -0x1.320fc8p-4, 0x1.5a708cp-5, -0x1.03134ap-6, 0x1.6cf57ap-9};
  static const double kAtan64[] = {
      -0x1.555555555551p-2,   0x1.9999999993ea7p-3,  -0x1.2492492336bcdp-3,
      0x1.c71c7170ad99dp-4,   -0x1.745d10b63e422p-4, 0x1.3b135bf328969p-4,
      -0x1.110dfe5b0979p-4,   0x1.e1b7f58059943p-5,  -0x1.ae4e9585214adp-5,
      0x1.82a694199aeb6p-5,   -0x1.591e869f77da1p-5, 0x1.2b249323f0b3ep-5,
      -0x1.e6bff5a9299e2p-6,  0x1.64578397acc3p-6,   -0x1.c055fd017236cp-7,
      0x1.cda147965984fp-8,   -0x1.6ff5a35bb5d2bp-9, 0x1.a5a2d529b923ap-11,
      -0x1.32e8233c2d9d1p-13, 0x1.a86319a61958ap-17};
  const loom_scalar_type_t element =
      loom_type_element_type(evaluation->source_result_type);
  if (loom_math_packet_uses_split_products(evaluation)) {
    // The reduced slope lies in [0, 1]. Cap even unordered encodings so
    // every polynomial factor and its BF16 residuals are finite. The
    // original coordinates still govern the quadrant and NaN result.
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_capped_magnitude(
        evaluation, &ratio, 1.0, &ratio));
    evaluation->fastmath_flags |= LOOM_MATH_PACKET_FINITE;
  }
  loom_math_value_t square, correction;
  LOOM_BINARY(MULF, ratio, ratio, square);
  LOOM_CORRECTION(Atan, element, square, correction);
  LOOM_MADD(ratio, correction, ratio, *out_value);
  evaluation->fastmath_flags &= ~LOOM_MATH_PACKET_FINITE;
  return iree_ok_status();
}

// Only inputs with magnitude above one use the reciprocal.
// If the reciprocal underflows, the angle already rounds to pi/2.
static iree_status_t loom_math_build_atan(loom_math_evaluation_t* evaluation,
                                          loom_math_value_t* out_value) {
  const loom_scalar_type_t element =
      loom_type_element_type(evaluation->source_result_type);
  loom_math_value_t magnitude, unit, reciprocal, ratio, angle;
  LOOM_UNARY(ABSF, evaluation->input, magnitude);
  LOOM_CONSTANT(1.0, unit);
  if (loom_math_is_callable_packet(evaluation)) {
    IREE_RETURN_IF_ERROR(loom_math_packet_reciprocal(
        evaluation, magnitude, LOOM_MATH_PACKET_RECIPROCAL_ZERO_TAIL,
        &reciprocal));
  } else {
    LOOM_BINARY(DIVF, unit, magnitude, reciprocal);
  }
  loom_value_id_t steep;
  IREE_RETURN_IF_ERROR(
      loom_math_angle_greater(evaluation, &magnitude, &unit, &steep));
  LOOM_SELECT(steep, reciprocal, magnitude, ratio);
  IREE_RETURN_IF_ERROR(loom_math_build_reduced_atan(evaluation, ratio, &angle));
  loom_math_value_t high, low, reflected;
  LOOM_CONSTANT(kHalfPi, high);
  LOOM_CONSTANT(loom_math_half_pi_tail(element), low);
  LOOM_BINARY(SUBF, low, angle, reflected);
  LOOM_BINARY(ADDF, high, reflected, reflected);
  LOOM_SELECT(steep, reflected, angle, angle);
  if (loom_math_packet_uses_split_products(evaluation) &&
      element == LOOM_SCALAR_TYPE_F32) {
    // The split product can put the polynomial on the low side of the
    // rounding boundary at one. Restore the correctly rounded diagonal.
    loom_value_id_t equal;
    IREE_RETURN_IF_ERROR(
        loom_math_angle_equal(evaluation, &magnitude, &unit, &equal));
    loom_math_value_t diagonal;
    LOOM_CONSTANT(0.5 * kHalfPi, diagonal);
    LOOM_SELECT(equal, diagonal, angle, angle);
  }
  IREE_RETURN_IF_ERROR(
      loom_math_angle_domain(evaluation, magnitude, INFINITY, &angle));
  return loom_math_finish_odd_angle(evaluation, magnitude, angle, out_value);
}

// Scale a subnormal coordinate without performing arithmetic on it. Its
// encoding counts minimum-subnormal units. The binade just below |upper|
// spaces the same count of units exactly 2^(2p) times farther apart, where p
// is the significand precision including the implicit bit.
static iree_status_t loom_math_scale_phase_coordinate(
    loom_math_evaluation_t* evaluation, loom_math_value_t normal,
    loom_math_value_t upper, loom_math_value_t scale,
    loom_math_value_t* coordinate) {
  loom_math_value_t biased, tiny, scaled;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
      evaluation, &upper, coordinate, &biased));
  LOOM_BINARY(SUBF, upper, biased, tiny);
  LOOM_BINARY(MULF, *coordinate, scale, scaled);
  loom_value_id_t subnormal;
  IREE_RETURN_IF_ERROR(
      loom_math_angle_greater(evaluation, &normal, coordinate, &subnormal));
  return loom_math_evaluation_build_select(evaluation, subnormal, &tiny,
                                           &scaled, coordinate);
}

static iree_status_t loom_math_build_atan2(loom_math_evaluation_t* evaluation,
                                           loom_math_value_t* out_value) {
  const loom_scalar_type_t element =
      loom_type_element_type(evaluation->source_result_type);
  const bool wide = element == LOOM_SCALAR_TYPE_F64;
  const bool wide_exponent = loom_math_angle_has_wide_exponent(element);
  const bool packet = loom_math_is_callable_packet(evaluation);
  const bool gradual = !packet && wide_exponent &&
                       evaluation->rewriter->math_policy->may_flush_subnormals;
  loom_math_value_t x, y, zero, unit;
  LOOM_UNARY(ABSF, evaluation->secondary_input, x);
  LOOM_UNARY(ABSF, evaluation->input, y);
  LOOM_CONSTANT(0.0, zero);
  LOOM_CONSTANT(1.0, unit);

  loom_math_value_t normal, threshold, down;
  if (gradual) {
    // Compute 2^p times the ratio so every representable angle has a normal
    // quotient. First scale both coordinates by 2^(2p) if the smaller is
    // below 2^p times minimum normal. Even the least subnormal divisor then
    // remains normal after division by 2^p. If the larger overflows here its
    // ratio with the smaller already rounds to zero.
    loom_math_value_t upper, boost, least, scale;
    LOOM_CONSTANT(wide ? 0x1p-1022 : 0x1p-126, normal);
    LOOM_CONSTANT(wide ? 0x1p-969 : 0x1p-102, threshold);
    LOOM_CONSTANT(wide ? 0x1p-915 : 0x1p-77, upper);
    LOOM_CONSTANT(wide ? 0x1p106 : 0x1p48, boost);
    LOOM_CONSTANT(wide ? 0x1p-53 : 0x1p-24, down);
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_minimum_encoding(
        evaluation, &x, &y, /*is_signed=*/false, &least));
    loom_value_id_t small;
    IREE_RETURN_IF_ERROR(
        loom_math_angle_greater(evaluation, &threshold, &least, &small));
    LOOM_SELECT(small, boost, unit, scale);
    IREE_RETURN_IF_ERROR(
        loom_math_scale_phase_coordinate(evaluation, normal, upper, scale, &x));
    IREE_RETURN_IF_ERROR(
        loom_math_scale_phase_coordinate(evaluation, normal, upper, scale, &y));
  }

  // Exchange the two magnitudes together. An unordered pair keeps both
  // operands in the division, propagating a NaN from either coordinate.
  loom_value_id_t steep, equal, x_is_zero;
  IREE_RETURN_IF_ERROR(loom_math_angle_greater(evaluation, &y, &x, &steep));
  IREE_RETURN_IF_ERROR(loom_math_angle_equal(evaluation, &y, &x, &equal));
  if (!packet) {
    IREE_RETURN_IF_ERROR(
        loom_math_angle_equal(evaluation, &x, &zero, &x_is_zero));
  }
  loom_math_value_t numerator, denominator;
  LOOM_SELECT(steep, x, y, numerator);
  LOOM_SELECT(steep, y, x, denominator);
  if (gradual) {
    LOOM_BINARY(MULF, denominator, down, denominator);
  } else if (!packet && wide_exponent && !wide &&
             (evaluation->recipe_fastmath_flags &
              LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP)) {
    // Keep the binary32 divisor and its reciprocal normal. Scaling down
    // cannot erase a significant numerator when the divisor is at least 2^64.
    loom_math_value_t boundary, up, down_scale, scale;
    LOOM_CONSTANT(0x1p64, boundary);
    LOOM_CONSTANT(0x1p32, up);
    LOOM_CONSTANT(0x1p-32, down_scale);
    loom_value_id_t large;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
        evaluation, &denominator, &boundary, &large));
    LOOM_SELECT(large, down_scale, up, scale);
    LOOM_BINARY(MULF, numerator, scale, numerator);
    LOOM_BINARY(MULF, denominator, scale, denominator);
  }
  loom_math_value_t quotient, ratio;
  // At the origin the reduced angle is zero. Equal nonzero magnitudes,
  // including two infinities, describe a diagonal.
  if (packet) {
    IREE_RETURN_IF_ERROR(loom_math_packet_phase_ratio(
        evaluation, numerator, denominator, wide_exponent, &quotient));
    // Normalization also replaces the encodings of zero and infinity.
    loom_math_value_t infinity;
    LOOM_CONSTANT(INFINITY, infinity);
    loom_value_id_t axis, infinite;
    IREE_RETURN_IF_ERROR(
        loom_math_angle_equal(evaluation, &numerator, &zero, &axis));
    IREE_RETURN_IF_ERROR(
        loom_math_angle_equal(evaluation, &denominator, &infinity, &infinite));
    LOOM_SELECT(infinite, zero, quotient, quotient);
    LOOM_SELECT(equal, unit, quotient, quotient);
    LOOM_SELECT(axis, zero, quotient, quotient);
  } else {
    LOOM_BINARY(DIVF, numerator, denominator, quotient);
    loom_math_value_t diagonal = unit;
    if (gradual) {
      LOOM_CONSTANT(wide ? 0x1p53 : 0x1p24, diagonal);
    }
    LOOM_SELECT(x_is_zero, zero, diagonal, diagonal);
    LOOM_SELECT(equal, diagonal, quotient, quotient);
  }
  ratio = quotient;
  if (gradual) {
    LOOM_BINARY(MULF, quotient, down, ratio);
  }
  loom_math_value_t angle;
  IREE_RETURN_IF_ERROR(loom_math_build_reduced_atan(evaluation, ratio, &angle));

  // Let s be the sign of x (including -0). The angle's magnitude is
  // |atan(r) - k*pi/2|. On steep rays k = s, else k = 1-s, i.e. zero
  // on the right and two on the left. Copying y's sign takes the absolute
  // value and restores the side of the branch cut in one operation.
  if (loom_math_packet_uses_split_products(evaluation)) {
    // Applying the sign first avoids multiplying either part of pi/2.
    loom_math_value_t high, low, signed_angle, vertical, pi, horizontal;
    LOOM_CONSTANT(kHalfPi, high);
    LOOM_CONSTANT(loom_math_half_pi_tail(element), low);
    LOOM_BINARY(COPYSIGNF, angle, evaluation->secondary_input, signed_angle);
    LOOM_BINARY(SUBF, low, signed_angle, vertical);
    LOOM_BINARY(ADDF, high, vertical, vertical);
    LOOM_CONSTANT(2.0 * kHalfPi, pi);
    LOOM_BINARY(SUBF, pi, angle, horizontal);
    loom_value_id_t negative;
    IREE_RETURN_IF_ERROR(loom_math_angle_greater(
        evaluation, &zero, &evaluation->secondary_input, &negative));
    LOOM_SELECT(negative, horizontal, angle, horizontal);
    LOOM_SELECT(steep, vertical, horizontal, angle);
  } else {
    loom_math_value_t sign, horizontal, axis, high, low;
    LOOM_BINARY(COPYSIGNF, unit, evaluation->secondary_input, sign);
    LOOM_BINARY(SUBF, unit, sign, horizontal);
    LOOM_SELECT(steep, sign, horizontal, axis);
    LOOM_CONSTANT(-kHalfPi, high);
    LOOM_CONSTANT(-loom_math_half_pi_tail(element), low);
    LOOM_MADD(axis, low, angle, angle);
    LOOM_MADD(axis, high, angle, angle);
  }
  if (packet && wide_exponent) {
    // Near the positive horizontal axis the normalized ratio already
    // contains the correctly scaled subnormal encoding.
    loom_math_value_t threshold, magnitude;
    LOOM_CONSTANT(0x1p-27, threshold);
    LOOM_UNARY(ABSF, angle, magnitude);
    loom_value_id_t tiny;
    IREE_RETURN_IF_ERROR(
        loom_math_angle_greater(evaluation, &threshold, &magnitude, &tiny));
    LOOM_SELECT(tiny, ratio, angle, angle);
  }
  IREE_RETURN_IF_ERROR(
      loom_math_angle_domain(evaluation, denominator, INFINITY, &angle));
  if (gradual) {
    // Only points near the +x axis can have a subnormal angle. atan(r) rounds
    // to r. Adding the scaled minimum normal rounds the lifted quotient
    // on the subnormal grid, then integer subtraction removes the bias.
    loom_math_value_t magnitude, biased, tiny;
    LOOM_UNARY(ABSF, angle, magnitude);
    loom_value_id_t small;
    IREE_RETURN_IF_ERROR(
        loom_math_angle_greater(evaluation, &normal, &magnitude, &small));
    LOOM_BINARY(ADDF, threshold, quotient, biased);
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
        evaluation, &biased, &threshold, &tiny));
    LOOM_SELECT(small, tiny, angle, angle);
  }
  return loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_COPYSIGNF, &angle,
      &evaluation->input, out_value);
}

// Use asin(x) in the center and acos(|x|) = 2*asin(sqrt((1-|x|)/2))
// near either endpoint. Both arguments of asin have magnitude at most 1/2,
// and the half-angle identity keeps the relative error small near acos(1).
static iree_status_t loom_math_build_asin_acos(
    loom_target_math_op_t math_op, loom_math_evaluation_t* evaluation,
    loom_math_value_t* out_value) {
  static const double kAsinNarrow[] = {0x1.55a13cp-3, 0x1.26106ep-4,
                                       0x1.07ae1p-4};
  static const double kAsin32[] = {0x1.5555d4p-3, 0x1.32ff92p-4, 0x1.74a92cp-5,
                                   0x1.8adef8p-6, 0x1.5a4ebep-5};
  static const double kAsin64[] = {
      0x1.555555555535dp-3, 0x1.3333333371bafp-4,  0x1.6db6db4151785p-5,
      0x1.f1c72c6a33dd8p-6, 0x1.6e89f2845477bp-6,  0x1.1c6bdd8c3f67ap-6,
      0x1.c6ffc28719805p-7, 0x1.8ead9dfd40a38p-7,  0x1.acbdf776acacp-8,
      0x1.3f352f389759ep-6, -0x1.08844e5fff635p-6, 0x1.04f172390140ep-5};
  const loom_scalar_type_t element =
      loom_type_element_type(evaluation->source_result_type);
  const bool packet = loom_math_is_callable_packet(evaluation);
  const bool split = loom_math_packet_uses_split_products(evaluation);
  loom_math_value_t magnitude, half, minus_half;
  LOOM_UNARY(ABSF, evaluation->input, magnitude);
  LOOM_CONSTANT(0.5, half);
  if (!packet) {
    LOOM_CONSTANT(-0.5, minus_half);
  }
  loom_value_id_t outer;
  IREE_RETURN_IF_ERROR(
      loom_math_angle_greater(evaluation, &magnitude, &half, &outer));

  // Select the squared argument before evaluating the shared polynomial.
  // The square root and polynomial are independent. Packets restore NaNs
  // from the original magnitude, so both split products can stay bounded.
  loom_math_value_t bounded = magnitude;
  if (split) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_capped_magnitude(
        evaluation, &magnitude, 1.0, &bounded));
    evaluation->fastmath_flags |= LOOM_MATH_PACKET_FINITE;
  }
  loom_math_value_t inner_square, outer_square, square, root, twice_root;
  LOOM_BINARY(MULF, bounded, bounded, inner_square);
  if (packet) {
    // Reflect [1/2, 1] into [1/2, 1/4] in the encoding domain.
    // Subtracting 1/4 in that binade produces (1-|x|)/2 exactly,
    // even when an arithmetic aligner would drop the last bit near 1.
    loom_math_value_t bias, quarter;
    LOOM_CONSTANT(0x1p125, bias);
    LOOM_CONSTANT(0.25, quarter);
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
        evaluation, &bias, &bounded, &outer_square));
    LOOM_BINARY(SUBF, outer_square, quarter, outer_square);
  } else {
    LOOM_MADD(minus_half, magnitude, half, outer_square);
  }
  LOOM_SELECT(outer, outer_square, inner_square, square);
  if (packet) {
    IREE_RETURN_IF_ERROR(
        loom_math_packet_sqrt(evaluation, outer_square, &root));
  } else {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_sqrt_or_nan(
        evaluation, &outer_square, &root));
  }
  LOOM_BINARY(ADDF, root, root, twice_root);
  loom_math_value_t correction, center, high, low;
  LOOM_CORRECTION(Asin, element, square, correction);
  loom_math_value_t term;
  if (split) {
    // Only one correction product is used by either reconstruction.
    loom_math_value_t argument;
    LOOM_SELECT(outer, twice_root, evaluation->input, argument);
    LOOM_BINARY(MULF, argument, correction, term);
    LOOM_BINARY(ADDF, term, argument, center);
    evaluation->fastmath_flags &= ~LOOM_MATH_PACKET_FINITE;
  } else {
    LOOM_MADD(evaluation->input, correction, evaluation->input, center);
  }
  LOOM_CONSTANT(kHalfPi, high);
  LOOM_CONSTANT(loom_math_half_pi_tail(element), low);

  if (math_op == LOOM_TARGET_MATH_OP_ASINF) {
    // Subtract the leading term before folding in the small residual.
    loom_math_value_t edge, negative, tail, angle;
    LOOM_BINARY(SUBF, high, twice_root, edge);
    if (split) {
      LOOM_BINARY(SUBF, low, term, tail);
    } else {
      LOOM_UNARY(NEGF, twice_root, negative);
      LOOM_MADD(negative, correction, low, tail);
    }
    LOOM_BINARY(ADDF, edge, tail, edge);
    LOOM_SELECT(outer, edge, center, angle);
    IREE_RETURN_IF_ERROR(
        loom_math_angle_domain(evaluation, magnitude, 1.0, &angle));
    return loom_math_finish_odd_angle(evaluation, magnitude, angle, out_value);
  }

  loom_math_value_t edge = center, pi, reflected, zero;
  LOOM_BINARY(SUBF, low, center, center);
  LOOM_BINARY(ADDF, high, center, center);
  if (!split) {
    LOOM_MADD(twice_root, correction, twice_root, edge);
  }
  LOOM_CONSTANT(2.0 * kHalfPi, pi);
  LOOM_BINARY(SUBF, pi, edge, reflected);
  LOOM_CONSTANT(0.0, zero);
  loom_value_id_t negative;
  IREE_RETURN_IF_ERROR(loom_math_angle_greater(evaluation, &zero,
                                               &evaluation->input, &negative));
  LOOM_SELECT(negative, reflected, edge, edge);
  LOOM_SELECT(outer, edge, center, *out_value);
  return loom_math_angle_domain(evaluation, magnitude, 1.0, out_value);
}

iree_status_t loom_math_build_inverse_trigonometry(
    loom_target_math_op_t math_op, loom_math_evaluation_t* evaluation,
    loom_math_evaluation_value_t* out_value) {
  // Even finite source coordinates can have infinite reciprocals or form
  // 0/0 at the origin. Keep signed zeros and preserve the order of the
  // corrections while retaining target permissions for division and sqrt.
  loom_math_evaluation_t arithmetic = *evaluation;
  arithmetic.fastmath_flags = loom_math_is_callable_packet(evaluation)
                                  ? LOOM_TARGET_MATH_FASTMATH_FLAG_AFN
                                  : LOOM_TARGET_MATH_FASTMATH_FLAG_NONE;
  if (math_op == LOOM_TARGET_MATH_OP_ATANF) {
    return loom_math_build_atan(&arithmetic, out_value);
  }
  if (math_op == LOOM_TARGET_MATH_OP_ATAN2F) {
    return loom_math_build_atan2(&arithmetic, out_value);
  }
  return loom_math_build_asin_acos(math_op, &arithmetic, out_value);
}
