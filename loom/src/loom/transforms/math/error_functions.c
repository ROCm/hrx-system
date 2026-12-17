// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/error_functions.h"

#include <math.h>

#include "loom/transforms/math/exponential.h"
#include "loom/transforms/math/packet_arithmetic.h"

typedef loom_math_evaluation_value_t loom_math_erf_value_t;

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
#define LOOM_POLYNOMIAL(name, input, result)                            \
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(           \
      evaluation, &(input), wide ? k##name##64 : k##name##32,           \
      wide ? IREE_ARRAYSIZE(k##name##64) : IREE_ARRAYSIZE(k##name##32), \
      &(result)))

// Saturate where the result already rounds to its limiting value. An
// unordered input falls through so both polynomials propagate NaNs.
static iree_status_t loom_math_bounded_magnitude(
    loom_math_evaluation_t* evaluation, double limit,
    loom_math_erf_value_t* out_value) {
  loom_math_erf_value_t magnitude, upper;
  LOOM_UNARY(ABSF, evaluation->input, magnitude);
  LOOM_CONSTANT(limit, upper);
  loom_value_id_t above;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater(
      evaluation, &magnitude, &upper, &above));
  return loom_math_evaluation_build_select(evaluation, above, &upper,
                                           &magnitude, out_value);
}

// A single odd rational suffices when the final lane is narrow or the source
// permits approximation. Interpolate erf(sqrt(t))/sqrt(t) with degrees 5/5
// at Chebyshev roots in t/(t+12) on [0, 4/7]. Both chains are positive,
// including at zero. Bound t and saturate the final signed product at one.
static iree_status_t loom_math_build_compact_erf(
    loom_math_evaluation_t* evaluation, loom_math_erf_value_t* out_value) {
  static const double kNumerator[] = {0x1.20dd74p+0,  0x1.8c3272p-3,
                                      0x1.b2c8d6p-5,  0x1.fbd432p-9,
                                      0x1.295152p-12, 0x1.0968ecp-19};
  static const double kDenominator[] = {0x1p+0,        0x1.02724cp-1,
                                        0x1.d8436ap-4, 0x1.f1c7dcp-7,
                                        0x1.35cdap-10, 0x1.38a0cep-15};
  loom_math_erf_value_t square, numerator, denominator, ratio, value;
  LOOM_BINARY(MULF, evaluation->input, evaluation->input, square);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_capped_magnitude(
      evaluation, &square, 16.0, &square));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(
      evaluation, &square, kNumerator, IREE_ARRAYSIZE(kNumerator), &numerator));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(
      evaluation, &square, kDenominator, IREE_ARRAYSIZE(kDenominator),
      &denominator));
  LOOM_BINARY(DIVF, numerator, denominator, ratio);
  LOOM_BINARY(MULF, evaluation->input, ratio, value);
  return loom_math_evaluation_build_clamp(evaluation, &value, -1.0, 1.0,
                                          out_value);
}

// Near zero, interpolate erf(x)/x - 1 at Chebyshev roots in x^2 on
// [0, (9/8)^2]. The leading x keeps relative accuracy down to zero.
// Above 9/8, interpolate the fourth root of erfc(x) on [9/8, limit].
// Taking two squares damps the absolute error as erf approaches one.
// The origins of the two power series are 1 and 3/2 respectively.
static iree_status_t loom_math_erf_magnitude(loom_math_evaluation_t* evaluation,
                                             loom_math_erf_value_t magnitude,
                                             bool wide, bool narrow,
                                             loom_math_erf_value_t* out_value) {
  static const double kOrigin32[] = {
      -0x1.422616p-3, -0x1.b5dbp-3,    0x1.cf6c42p-5, -0x1.9b4762p-7,
      0x1.324df4p-9,  -0x1.7209eap-12, 0x1.27c552p-14};
  static const double kOrigin64[] = {
      -0x1.4226162fbddd5p-3,  -0x1.b5db0451254fp-3,   0x1.cf6d2bc57861ap-5,
      -0x1.9b3c1054f1f7ep-7,  0x1.31cd0cec1a8fdp-9,   -0x1.84227ca681e5dp-12,
      0x1.ac25114c13b01p-15,  -0x1.a0dfc8b82e7e1p-18, 0x1.6aecd83176384p-21,
      -0x1.1d79eae1130e7p-24, 0x1.9bde0527495abp-28,  -0x1.f9460d83eac0ap-32,
      0x1.d099ba92f597cp-35};
  static const double kRoot32[] = {
      0x1.b75f8p-2,    -0x1.816b06p-2, 0x1.1bf99ep-4,  0x1.0df3ccp-5,
      -0x1.995e88p-7,  -0x1.a4ee5p-10, 0x1.44642ap-10, -0x1.a028bap-20,
      -0x1.a34af8p-14, 0x1.80d2ap-16,  -0x1.d0123p-20};
  static const double kRoot64[] = {
      0x1.b75f7f049192cp-2,   -0x1.816b095d576c5p-2,  0x1.1bf9c0fed9dfep-4,
      0x1.0df534be4bf67p-5,   -0x1.9976857bb634ep-7,  -0x1.a4b7eb8875d5cp-10,
      0x1.4767193ba8112p-10,  -0x1.c0549ffb98ba9p-16, -0x1.37d33cd9e5de2p-14,
      0x1.184a3179a115cp-17,  0x1.751c05d3d70e7p-19,  -0x1.157db21afc8e6p-21,
      -0x1.6d638dd192deap-24, 0x1.8e1be679e697cp-26,  0x1.5f2a96c18d71ep-29,
      -0x1.408a9db9970c1p-30, 0x1.90e9da3076948p-35,  0x1.5fca3e81e0b0cp-36,
      -0x1.01f1a44d33fbfp-39, 0x1.8856aa48be4e5p-42,  -0x1.8fa9e4e96234cp-42,
      0x1.12d31c78018c6p-43,  -0x1.93ec6480d171cp-46, 0x1.6e10cb584109dp-49,
      -0x1.a07dbaef37692p-53, 0x1.1471dd687e593p-57,  -0x1.49f8e849fe6fbp-63};
  loom_math_erf_value_t unit, minus_one, origin, argument, central;
  LOOM_CONSTANT(-1.0, minus_one);
  LOOM_MADD(magnitude, magnitude, minus_one, argument);
  LOOM_POLYNOMIAL(Origin, argument, central);
  if (loom_math_is_callable_packet(evaluation)) {
    IREE_RETURN_IF_ERROR(loom_math_packet_correct_magnitude(
        evaluation, magnitude, central, &central));
  } else if (evaluation->rewriter->math_policy->may_flush_subnormals) {
    // For a small normal input the correction alone can be subnormal.
    // Scale both terms so even a split multiply and add retains it.
    loom_math_erf_value_t up, down, scaled;
    LOOM_CONSTANT(8.0, up);
    LOOM_CONSTANT(0.125, down);
    LOOM_BINARY(MULF, magnitude, up, scaled);
    LOOM_MADD(central, scaled, scaled, central);
    LOOM_BINARY(MULF, central, down, central);
  } else {
    LOOM_MADD(central, magnitude, magnitude, central);
  }

  loom_math_erf_value_t root, negative, outer;
  LOOM_CONSTANT(1.5, origin);
  LOOM_BINARY(SUBF, magnitude, origin, argument);
  if (narrow) {
    // On [9/8, 3] five terms suffice after taking the fourth power.
    // All narrower formats round erf(3) to one.
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(
        evaluation, &argument, kRoot32, 5, &root));
  } else {
    LOOM_POLYNOMIAL(Root, argument, root);
  }
  LOOM_BINARY(MULF, root, root, root);
  LOOM_UNARY(NEGF, root, negative);
  LOOM_CONSTANT(1.0, unit);
  LOOM_MADD(negative, root, unit, outer);

  loom_math_erf_value_t boundary;
  LOOM_CONSTANT(1.125, boundary);
  loom_value_id_t outside;
  if (loom_math_is_callable_packet(evaluation)) {
    IREE_RETURN_IF_ERROR(loom_math_packet_compare_encodings(
        evaluation, LOOM_VECTOR_CMPI_PREDICATE_UGT, magnitude, boundary,
        &outside));
  } else {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater(
        evaluation, &magnitude, &boundary, &outside));
  }
  return loom_math_evaluation_build_select(evaluation, outside, &outer,
                                           &central, out_value);
}

// Reduce -x^2 (or -x^2/2 for a GELU packet) to k*ln(2) + r.
// Packets return 0x1.8p23 - k for a direct exponent-field adjustment.
static iree_status_t loom_math_reduce_negative_square(
    loom_math_evaluation_t* evaluation, bool wide, bool fused, bool halved,
    loom_math_erf_value_t magnitude, loom_math_erf_value_t* out_exponent,
    loom_math_erf_value_t* out_residual) {
  const bool packet = loom_math_is_callable_packet(evaluation);
  const bool split = loom_math_packet_uses_split_products(evaluation);
  const double ln2_high = wide ? 0x1.62e42fep-1 : 0x1.62e4p-1;
  const double ln2_low = wide ? 0x1.f473de6af278fp-30 : 0x1.7f7d1cp-20;
  loom_math_erf_value_t factor = magnitude;
  if (halved && fused) {
    loom_math_erf_value_t half;
    LOOM_CONSTANT(0.5, half);
    LOOM_BINARY(MULF, magnitude, half, factor);
  }
  loom_math_erf_value_t square, rate, exponent, high, low, residual;
  LOOM_BINARY(MULF, magnitude, factor, square);
  if (halved && split) {
    // Split the common factor just once. Where the squared magnitude
    // leaves the normal range the Gaussian already rounds to one.
    loom_math_erf_value_t unit, shift;
    LOOM_CONSTANT(0x1p-126, unit);
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_minimum_encoding(
        evaluation, &square, &unit, /*is_signed=*/false, &shift));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
        evaluation, &square, &shift, &square));
  }
  const double log2_e = 1.44269504088896340736;
  LOOM_CONSTANT(packet ? log2_e : -log2_e, rate);
  LOOM_BINARY(MULF, square, rate, exponent);
  if (packet) {
    loom_math_erf_value_t grid;
    LOOM_CONSTANT(0x1.8p23, grid);
    LOOM_BINARY(ADDF, exponent, grid, *out_exponent);
    LOOM_BINARY(SUBF, grid, *out_exponent, exponent);
  } else {
    LOOM_UNARY(ROUNDEVENF, exponent, exponent);
    *out_exponent = exponent;
  }
  if (!split) {
    LOOM_CONSTANT(-ln2_high, high);
    LOOM_BINARY(MULF, exponent, high, high);
  }
  // For unfused erfc, h - x^2 = (h - head^2) + (head - x)*(head + x).
  // The weighted and narrow packets only need the rounded square.
  const bool correct_square =
      !fused && !halved &&
      (!split || loom_type_element_type(evaluation->source_result_type) ==
                     LOOM_SCALAR_TYPE_F32);
  loom_math_erf_value_t head;
  if (correct_square) {
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_product_head(evaluation, &magnitude, &head));
    LOOM_BINARY(MULF, head, head, square);
  }
  if (split) {
    // k fits one BF16 and k*ln2_high is exact on the square's grid.
    LOOM_UNARY(NEGF, square, square);
    IREE_RETURN_IF_ERROR(loom_math_packet_reduce_multiple(
        evaluation, square, exponent, (float)ln2_high, (float)ln2_low,
        &residual));
  } else if (fused) {
    loom_math_erf_value_t negative;
    LOOM_UNARY(NEGF, magnitude, negative);
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_fma(
        evaluation, &negative, &factor, &high, &residual));
  } else {
    LOOM_BINARY(SUBF, high, square, residual);
  }
  if (correct_square) {
    loom_math_erf_value_t difference, sum;
    LOOM_BINARY(SUBF, head, magnitude, difference);
    LOOM_BINARY(ADDF, head, magnitude, sum);
    LOOM_MADD(difference, sum, residual, residual);
  }
  if (!split) {
    LOOM_CONSTANT(-ln2_low, low);
    LOOM_MADD(exponent, low, residual, residual);
  }
  *out_residual = residual;
  return iree_ok_status();
}

// The rational denominators have constant term one and positive
// coefficients. Both the bounded denominator and its inverse are normal.
static iree_status_t loom_math_erf_ratio(loom_math_evaluation_t* evaluation,
                                         loom_math_erf_value_t numerator,
                                         loom_math_erf_value_t denominator,
                                         loom_math_erf_value_t* out_ratio) {
  if (loom_math_is_callable_packet(evaluation)) {
    loom_math_erf_value_t inverse;
    IREE_RETURN_IF_ERROR(loom_math_packet_reciprocal(
        evaluation, denominator, LOOM_MATH_PACKET_RECIPROCAL_NORMAL, &inverse));
    LOOM_BINARY(MULF, numerator, inverse, *out_ratio);
  } else {
    LOOM_BINARY(DIVF, numerator, denominator, *out_ratio);
  }
  return iree_ok_status();
}

// Interpolate erfcx(x) = exp(x^2)*erfc(x) by N(x)/D(x) with D(0) = 1.
// Sample the Chebyshev roots in x/(x+s) on [0, limit/(limit+s)]:
// (degree N, degree D, s, limit) = (4,5,2,11) or (10,11,3,28).
// Store J = (x+9/16)*N - 5/8*D so only the small remainder J/D incurs
// the rounding errors of two Horner chains and a divide.
static iree_status_t loom_math_erfc_tail(loom_math_evaluation_t* evaluation,
                                         loom_math_erf_value_t magnitude,
                                         bool wide, bool refine,
                                         loom_math_erf_value_t* out_tail) {
  static const double kRemainder32[] = {-0x1.fffffep-5, 0x1.bd223p-3,
                                        0x1.305826p-3,  0x1.073556p-5,
                                        -0x1.9d2b58p-8, -0x1.cdf842p-9};
  static const double kRemainder64[] = {-0x1p-4,
                                        0x1.2f1e6f18a232bp-3,
                                        0x1.66fe0130294bfp-2,
                                        0x1.472f300b871f1p-2,
                                        0x1.5642062f38fe9p-3,
                                        0x1.af5d7003adb91p-5,
                                        0x1.04a260178bdc4p-7,
                                        -0x1.e19039a1a7dc3p-11,
                                        -0x1.a454d962216fp-11,
                                        -0x1.a6c00d7cddf61p-13,
                                        -0x1.bdb1f21f47e7ep-16,
                                        -0x1.ab0c7d16abc7bp-20};
  static const double kDenominator32[] = {0x1p+0,        0x1.2ef924p+1,
                                          0x1.337efep+1, 0x1.533796p+0,
                                          0x1.9fb332p-2, 0x1.dada7ep-5};
  static const double kDenominator64[] = {0x1p+0,
                                          0x1.bcfd0254a2166p+1,
                                          0x1.69ef216754db1p+2,
                                          0x1.6c658bc149727p+2,
                                          0x1.f9cb267a96bdcp+1,
                                          0x1.fd91c8ddc5944p+0,
                                          0x1.7d813f213780ep-1,
                                          0x1.aa453da9b0b0ep-3,
                                          0x1.5e1e32985b2b9p-5,
                                          0x1.9567640890566p-8,
                                          0x1.2c9ed78ccf6bp-11,
                                          0x1.b6ea0236a98c2p-16};
  const bool packet = loom_math_is_callable_packet(evaluation);
  const bool fused = packet ? !loom_math_packet_uses_split_products(evaluation)
                            : loom_rewriter_prefers_fma(
                                  evaluation->rewriter, evaluation->value_type,
                                  LOOM_TARGET_MATH_FASTMATH_FLAG_CONTRACT);
  loom_math_erf_value_t numerator, denominator, remainder;
  LOOM_POLYNOMIAL(Remainder, magnitude, numerator);
  LOOM_POLYNOMIAL(Denominator, magnitude, denominator);
  IREE_RETURN_IF_ERROR(
      loom_math_erf_ratio(evaluation, numerator, denominator, &remainder));

  loom_math_erf_value_t exponent, residual, growth, reduced, exponential, one;
  IREE_RETURN_IF_ERROR(loom_math_reduce_negative_square(
      evaluation, wide, fused, /*halved=*/false, magnitude, &exponent,
      &residual));
  IREE_RETURN_IF_ERROR(
      loom_math_exponential_correction(evaluation, &residual, &growth));
  LOOM_CONSTANT(1.0, one);
  LOOM_BINARY(ADDF, residual, growth, reduced);
  LOOM_BINARY(ADDF, one, reduced, exponential);

  loom_math_erf_value_t offset, base, divisor, reciprocal, significand;
  LOOM_CONSTANT(0.5625, offset);
  LOOM_CONSTANT(0.625, base);
  LOOM_BINARY(ADDF, magnitude, offset, divisor);
  if (packet) {
    IREE_RETURN_IF_ERROR(loom_math_packet_reciprocal(
        evaluation, divisor, LOOM_MATH_PACKET_RECIPROCAL_NORMAL, &reciprocal));
  } else {
    LOOM_BINARY(DIVF, one, divisor, reciprocal);
  }
  LOOM_BINARY(ADDF, base, remainder, significand);
  LOOM_BINARY(MULF, significand, exponential, significand);
  LOOM_BINARY(MULF, significand, reciprocal, significand);
  if (refine) {
    // Correct a half-width quotient t. The residual is
    // 5/8 - t*(x+9/16) + 5/8*(r+growth) + (J/D)*exp(r).
    // Keep the denominator's two terms and the small corrections separate
    // until the leading terms cancel.
    loom_math_erf_value_t head, negative, difference;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_product_head(
        evaluation, &significand, &head));
    LOOM_UNARY(NEGF, head, negative);
    LOOM_MADD(negative, offset, base, difference);
    if (fused) {
      IREE_RETURN_IF_ERROR(loom_math_evaluation_build_fma(
          evaluation, &negative, &magnitude, &difference, &difference));
      LOOM_MADD(base, residual, difference, difference);
    } else {
      loom_math_erf_value_t high, low;
      IREE_RETURN_IF_ERROR(loom_math_evaluation_build_product_head(
          evaluation, &magnitude, &high));
      LOOM_BINARY(SUBF, magnitude, high, low);
      LOOM_MADD(negative, high, difference, difference);
      LOOM_MADD(base, residual, difference, difference);
      LOOM_MADD(negative, low, difference, difference);
    }
    LOOM_MADD(base, growth, difference, difference);
    LOOM_MADD(remainder, exponential, difference, difference);
    LOOM_MADD(difference, reciprocal, head, significand);
  }

  if (packet) {
    return loom_math_packet_scale_down(evaluation, significand, exponent,
                                       out_tail);
  }
  // The first representable x for which erfc(x) < min_normal.
  loom_math_erf_value_t threshold;
  LOOM_CONSTANT(wide ? 0x1.a8b12fc6e4892p+4 : 0x1.2639cp+3, threshold);
  loom_math_exponential_scale_t scale;
  IREE_RETURN_IF_ERROR(loom_math_exponential_prepare_scale(
      evaluation, &exponent, &magnitude, &threshold, &one, &scale));
  return loom_math_exponential_apply_scale(evaluation, &scale, &significand,
                                           out_tail);
}

static iree_status_t loom_math_reflect_erfc(loom_math_evaluation_t* evaluation,
                                            loom_math_erf_value_t tail,
                                            loom_math_erf_value_t* out_value) {
  loom_math_erf_value_t zero, two, reflected;
  LOOM_CONSTANT(0.0, zero);
  LOOM_CONSTANT(2.0, two);
  LOOM_BINARY(SUBF, two, tail, reflected);
  loom_value_id_t negative;
  if (loom_math_is_callable_packet(evaluation)) {
    IREE_RETURN_IF_ERROR(loom_math_packet_compare_encodings(
        evaluation, LOOM_VECTOR_CMPI_PREDICATE_SLT, evaluation->input, zero,
        &negative));
  } else {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater(
        evaluation, &zero, &evaluation->input, &negative));
  }
  return loom_math_evaluation_build_select(evaluation, negative, &reflected,
                                           &tail, out_value);
}

// For |x| <= 15 (binary32) or 39.5 (binary64), exp(-x^2/4) and its
// power-of-two scale are normal. This avoids full-range exponential
// reconstruction. The argument error is proportional to x^2.
static iree_status_t loom_math_gelu_half_exponential(
    loom_math_evaluation_t* evaluation, loom_math_erf_value_t magnitude,
    loom_math_erf_value_t* out_value) {
  loom_math_erf_value_t square, rate, power;
  LOOM_BINARY(MULF, magnitude, magnitude, square);
  LOOM_CONSTANT(-0.25 * 1.44269504088896340736, rate);
  LOOM_BINARY(MULF, square, rate, power);
  if (evaluation->recipe_fastmath_flags & LOOM_TARGET_MATH_FASTMATH_FLAG_AFN) {
    return loom_math_evaluation_build_unary(
        evaluation, LOOM_MATH_EVALUATION_UNARY_EXP2F, &power, out_value);
  }
  loom_math_erf_value_t exponent, fraction, ln2, residual, growth, scale;
  LOOM_UNARY(ROUNDEVENF, power, exponent);
  LOOM_BINARY(SUBF, power, exponent, fraction);
  LOOM_CONSTANT(0.69314718055994530942, ln2);
  LOOM_BINARY(MULF, fraction, ln2, residual);
  IREE_RETURN_IF_ERROR(
      loom_math_exponential_correction(evaluation, &residual, &growth));
  LOOM_BINARY(ADDF, residual, growth, growth);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_normal_power_of_two(
      evaluation, &exponent, &scale));
  return loom_math_evaluation_build_multiply_add(evaluation, &growth, &scale,
                                                 &scale, out_value);
}

// GELU(x) = max(x,-0) - |x|*erfc(|x|/sqrt(2))/2. Fold -1/2 and
// 1/sqrt(2) into the coefficients of the erfcx interpolant. Coefficients
// in each polynomial have one sign, so neither Horner chain cancels.
// Approximate binary32 and narrow results use (3,4,1,11).
static iree_status_t loom_math_gelu_ratio(loom_math_evaluation_t* evaluation,
                                          loom_math_erf_value_t magnitude,
                                          bool wide, bool compact,
                                          loom_math_erf_value_t* out_ratio) {
  static const double kWeighted32[] = {-0x1p-1, -0x1.c06bacp-2, -0x1.76836ep-3,
                                       -0x1.4ba90cp-5, -0x1.0be90ap-8};
  static const double kWeighted64[] = {-0x1p-1,
                                       -0x1.a90cd112220b1p-1,
                                       -0x1.5dc0ae5d91c7dp-1,
                                       -0x1.70add8d06fdc5p-2,
                                       -0x1.11202ed8ab2ccp-3,
                                       -0x1.27d7bc7e21032p-5,
                                       -0x1.d9e4758245c8dp-8,
                                       -0x1.157ad47ac5483p-10,
                                       -0x1.c87b62a0571bap-14,
                                       -0x1.dfb88b2efd77cp-18,
                                       -0x1.ef42f3217e763p-23};
  static const double kWeightedFast[] = {-0x1p-1, -0x1.60507cp-2,
                                         -0x1.bed264p-4, -0x1.dc8edap-7};
  static const double kDivisor32[] = {0x1p+0,        0x1.ac7804p+0,
                                      0x1.337efep+0, 0x1.dfb9bap-2,
                                      0x1.9fb332p-4, 0x1.4fc5aap-7};
  static const double kDivisor64[] = {0x1p+0,
                                      0x1.3aa77d5861dedp+1,
                                      0x1.69ef216754db1p+1,
                                      0x1.01aad7943781bp+1,
                                      0x1.f9cb267a96bdcp-1,
                                      0x1.6851ed64c73bfp-2,
                                      0x1.7d813f213780ep-4,
                                      0x1.2d6b32a435f6dp-6,
                                      0x1.5e1e32985b2b9p-9,
                                      0x1.1ea9f07b116e2p-12,
                                      0x1.2c9ed78ccf6bp-16,
                                      0x1.365bf031ebd9fp-21};
  static const double kDivisorFast[] = {0x1p+0, 0x1.7c6a4ap+0, 0x1.cec5c8p-1,
                                        0x1.17a926p-2, 0x1.2ab68p-5};
  loom_math_erf_value_t numerator, denominator;
  if (compact) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(
        evaluation, &magnitude, kWeightedFast, IREE_ARRAYSIZE(kWeightedFast),
        &numerator));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(
        evaluation, &magnitude, kDivisorFast, IREE_ARRAYSIZE(kDivisorFast),
        &denominator));
  } else {
    LOOM_POLYNOMIAL(Weighted, magnitude, numerator);
    LOOM_POLYNOMIAL(Divisor, magnitude, denominator);
  }
  return loom_math_erf_ratio(evaluation, numerator, denominator, out_ratio);
}

static iree_status_t loom_math_build_gelu_erf(
    loom_math_evaluation_t* evaluation, bool wide, bool compact, bool gradual,
    loom_math_erf_value_t* out_value) {
  loom_math_erf_value_t magnitude, ratio;
  LOOM_UNARY(ABSF, evaluation->input, magnitude);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_capped_magnitude(
      evaluation, &magnitude, wide ? 39.5 : 15.0, &magnitude));
  IREE_RETURN_IF_ERROR(
      loom_math_gelu_ratio(evaluation, magnitude, wide, compact, &ratio));
  // Apply half of the exponential to each factor. The tail can become
  // subnormal only after weighting, when the factors are multiplied.
  loom_math_erf_value_t half, weight, correction;
  IREE_RETURN_IF_ERROR(
      loom_math_gelu_half_exponential(evaluation, magnitude, &half));
  LOOM_BINARY(MULF, magnitude, half, weight);
  LOOM_BINARY(MULF, ratio, half, correction);

  // The original input contributes the linear term and propagates NaNs.
  // On the negative side, adding -0 preserves an underflowed -0.
  loom_math_erf_value_t negative_zero, linear;
  LOOM_CONSTANT(-0.0, negative_zero);
  loom_value_id_t negative;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater(
      evaluation, &negative_zero, &evaluation->input, &negative));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, negative, &negative_zero, &evaluation->input, &linear));
  LOOM_MADD(weight, correction, linear, *out_value);
  if (gradual) {
    // Below the normal boundary, keep the entire weighted tail in units
    // of min_normal. Adding -1 places it on the subnormal grid. Removing
    // the positive unit's encoding retains the sign, including at zero.
    loom_math_erf_value_t threshold, scale, unit, bias, scaled, tail;
    LOOM_CONSTANT(wide ? -0x1.2ced4c5dd8ab5p+5 : -0x1.a4ae0ep+3, threshold);
    LOOM_CONSTANT(wide ? 0x1p1022 : 0x1p126, scale);
    LOOM_CONSTANT(1.0, unit);
    LOOM_CONSTANT(-1.0, bias);
    LOOM_BINARY(MULF, weight, scale, scaled);
    LOOM_MADD(scaled, correction, bias, tail);
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_subtract_encodings(
        evaluation, &tail, &unit, &tail));
    loom_value_id_t small;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
        evaluation, &threshold, &evaluation->input, &small));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
        evaluation, small, &tail, out_value, out_value));
  }
  return iree_ok_status();
}

// GELU needs |x|*erfcx(|x|/sqrt(2))*exp(-x^2/2)/2. Narrow erfc can
// use the same interpolant at sqrt(2)*|x| and double the ratio. Keep
// its original argument for the exponent so that rescaling cannot
// magnify an error in the square. Both tails need only one reciprocal.
static iree_status_t loom_math_packet_gaussian_tail(
    loom_math_evaluation_t* evaluation, loom_math_erf_value_t magnitude,
    bool weighted, bool narrow, loom_math_erf_value_t* out_tail) {
  const bool split = loom_math_packet_uses_split_products(evaluation);
  loom_math_erf_value_t argument = magnitude;
  if (!weighted) {
    loom_math_erf_value_t root_two;
    LOOM_CONSTANT(0x1.6a09e6p+0, root_two);
    LOOM_BINARY(MULF, magnitude, root_two, argument);
  }
  loom_math_erf_value_t ratio, exponent, residual, growth, one, factor;
  IREE_RETURN_IF_ERROR(loom_math_gelu_ratio(
      evaluation, argument, /*wide=*/false, narrow || split, &ratio));
  IREE_RETURN_IF_ERROR(loom_math_reduce_negative_square(
      evaluation, /*wide=*/false, /*fused=*/!split, /*halved=*/weighted,
      magnitude, &exponent, &residual));
  // Only the small exp(r)-1-r correction can use two components on
  // both narrow and F32 packets. Keep the rational and square at the
  // requested precision, especially in the negative tail.
  loom_math_evaluation_t correction = *evaluation;
  if (split) {
    correction.source_result_type = loom_math_evaluation_type_with_element(
        correction.source_result_type, LOOM_SCALAR_TYPE_BF16);
  }
  IREE_RETURN_IF_ERROR(
      loom_math_exponential_correction(&correction, &residual, &growth));
  LOOM_CONSTANT(1.0, one);
  LOOM_BINARY(ADDF, residual, growth, factor);
  LOOM_BINARY(ADDF, one, factor, factor);
  LOOM_UNARY(NEGF, ratio, ratio);
  if (!weighted) {
    LOOM_BINARY(ADDF, ratio, ratio, ratio);
  }
  LOOM_BINARY(MULF, ratio, factor, factor);
  if (weighted) {
    LOOM_BINARY(MULF, factor, magnitude, factor);
  }
  return loom_math_packet_scale_down(evaluation, factor, exponent, out_tail);
}

static iree_status_t loom_math_packet_gelu_result(
    loom_math_evaluation_t* evaluation, loom_math_erf_value_t magnitude,
    loom_math_erf_value_t tail, loom_math_erf_value_t* out_result) {
  loom_math_erf_value_t zero, positive, result;
  LOOM_CONSTANT(0.0, zero);
  loom_value_id_t negative;
  IREE_RETURN_IF_ERROR(loom_math_packet_compare_encodings(
      evaluation, LOOM_VECTOR_CMPI_PREDICATE_SLT, evaluation->input, zero,
      &negative));
  LOOM_BINARY(SUBF, evaluation->input, tail, positive);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, negative, &tail, &positive, &result));

  // For |x| < 2^-25 the quadratic term can only break a tie on the
  // subnormal grid. It increases the magnitude for positive inputs and
  // decreases it for negative inputs.
  loom_math_erf_value_t limit, half;
  LOOM_CONSTANT(0x1p-25, limit);
  loom_value_id_t tiny;
  IREE_RETURN_IF_ERROR(loom_math_packet_compare_encodings(
      evaluation, LOOM_VECTOR_CMPI_PREDICATE_ULT, magnitude, limit, &tiny));
  IREE_RETURN_IF_ERROR(
      loom_math_packet_half_magnitude(evaluation, magnitude, negative, &half));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, tiny, &half, &result, &result));
  LOOM_BINARY(COPYSIGNF, result, evaluation->input, *out_result);
  return iree_ok_status();
}

// An unsigned cap maps every encoding into the interpolation interval,
// even NaNs and infinities. Only this interior can assume finite terms.
static iree_status_t loom_math_build_error_packet(
    loom_target_math_op_t math_op, loom_math_evaluation_t* evaluation,
    bool narrow, loom_math_erf_value_t* out_value) {
  const bool erf = math_op == LOOM_TARGET_MATH_OP_ERFF;
  const bool erfc = math_op == LOOM_TARGET_MATH_OP_ERFCF;
  const double limit = erf ? (narrow ? 3.0 : 4.0) : erfc ? 11.0 : 15.0;
  evaluation->fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_AFN;
  evaluation->recipe_fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_NONE;
  loom_math_erf_value_t magnitude, bounded, value;
  LOOM_UNARY(ABSF, evaluation->input, magnitude);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_capped_magnitude(
      evaluation, &magnitude, limit, &bounded));
  if (loom_math_packet_uses_split_products(evaluation)) {
    evaluation->fastmath_flags |= LOOM_MATH_PACKET_FINITE;
  }
  if (erf) {
    IREE_RETURN_IF_ERROR(loom_math_erf_magnitude(
        evaluation, bounded, /*wide=*/false, narrow, &value));
  } else if (erfc && !narrow) {
    IREE_RETURN_IF_ERROR(loom_math_erfc_tail(
        evaluation, bounded, /*wide=*/false, /*refine=*/true, &value));
  } else {
    IREE_RETURN_IF_ERROR(loom_math_packet_gaussian_tail(
        evaluation, bounded, /*weighted=*/!erfc, narrow, &value));
  }
  evaluation->fastmath_flags &= ~LOOM_MATH_PACKET_FINITE;
  if (erf) {
    LOOM_BINARY(COPYSIGNF, value, evaluation->input, value);
  } else if (erfc) {
    IREE_RETURN_IF_ERROR(loom_math_reflect_erfc(evaluation, value, &value));
  } else {
    IREE_RETURN_IF_ERROR(
        loom_math_packet_gelu_result(evaluation, magnitude, value, &value));
  }
  loom_math_erf_value_t infinity;
  LOOM_CONSTANT(INFINITY, infinity);
  loom_value_id_t unordered;
  IREE_RETURN_IF_ERROR(loom_math_packet_compare_encodings(
      evaluation, LOOM_VECTOR_CMPI_PREDICATE_UGT, magnitude, infinity,
      &unordered));
  return loom_math_evaluation_build_select(
      evaluation, unordered, &evaluation->input, &value, out_value);
}

// In the first binade erf(x) rounds as (2/sqrt(pi))*x and GELU(x) as
// x/2 to within one least subnormal. Either transition can straddle the
// normal boundary, including when rounding a binary32 result to bfloat16.
static iree_status_t loom_math_preserve_tiny_error_function(
    loom_math_evaluation_t* evaluation, bool wide, bool gelu,
    loom_math_erf_value_t* value) {
  loom_math_erf_value_t magnitude, limit, tiny;
  LOOM_UNARY(ABSF, evaluation->input, magnitude);
  LOOM_CONSTANT((wide ? 0x1p-1022 : 0x1p-126) * (gelu ? 2.0 : 1.0), limit);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_tiny_product(
      evaluation, &magnitude, gelu ? 0.5 : 1.12837916709551257390, &tiny));
  LOOM_BINARY(COPYSIGNF, tiny, evaluation->input, tiny);
  loom_value_id_t small;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater(
      evaluation, &limit, &magnitude, &small));
  return loom_math_evaluation_build_select(evaluation, small, &tiny, value,
                                           value);
}

iree_status_t loom_math_build_error_function(
    loom_target_math_op_t math_op, loom_math_evaluation_t* evaluation,
    loom_math_evaluation_value_t* out_value) {
  const bool wide =
      loom_type_element_type(evaluation->value_type) == LOOM_SCALAR_TYPE_F64;
  const loom_scalar_type_t element =
      loom_type_element_type(evaluation->source_result_type);
  const bool narrow = loom_scalar_type_bitwidth(element) < 32;
  const bool approximate =
      evaluation->fastmath_flags & LOOM_TARGET_MATH_FASTMATH_FLAG_AFN;
  // Keep the rounding points of the range reduction and correction.
  // Target permissions cover normalized quotients and GELU's bounded exp2.
  loom_math_evaluation_t arithmetic = *evaluation;
  if (loom_math_is_callable_packet(evaluation)) {
    return loom_math_build_error_packet(math_op, &arithmetic, narrow,
                                        out_value);
  }
  arithmetic.fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_NONE;
  if (math_op == LOOM_TARGET_MATH_OP_ERFCF) {
    arithmetic.recipe_fastmath_flags &= LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP;
    loom_math_erf_value_t magnitude, tail;
    IREE_RETURN_IF_ERROR(loom_math_bounded_magnitude(
        &arithmetic, wide ? 28.0 : 11.0, &magnitude));
    IREE_RETURN_IF_ERROR(loom_math_erfc_tail(&arithmetic, magnitude, wide,
                                             !approximate && !narrow, &tail));
    return loom_math_reflect_erfc(&arithmetic, tail, out_value);
  }
  const bool gelu = math_op == LOOM_TARGET_MATH_OP_GELUF_ERF;
  const bool compact = !wide && (approximate || narrow);
  const bool preserve_tiny =
      evaluation->rewriter->math_policy->may_flush_subnormals &&
      (!narrow || element == LOOM_SCALAR_TYPE_BF16);
  if (gelu) {
    // Even with AFN, flushing the correction in a split x - x/2 can
    // incorrectly return a normal x. Handle the first binade for both
    // permissions. Only the final negative tail can flush, and only when
    // the source cannot round a subnormal accumulator back to normal.
    const bool gradual = preserve_tiny && (!approximate || narrow);
    IREE_RETURN_IF_ERROR(loom_math_build_gelu_erf(&arithmetic, wide, compact,
                                                  gradual, out_value));
  } else if (compact) {
    arithmetic.recipe_fastmath_flags &= LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP;
    IREE_RETURN_IF_ERROR(loom_math_build_compact_erf(&arithmetic, out_value));
  } else {
    arithmetic.recipe_fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_NONE;
    loom_math_erf_value_t magnitude, value;
    IREE_RETURN_IF_ERROR(
        loom_math_bounded_magnitude(&arithmetic, wide ? 6.0 : 4.0, &magnitude));
    IREE_RETURN_IF_ERROR(loom_math_erf_magnitude(&arithmetic, magnitude, wide,
                                                 /*narrow=*/false, &value));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        &arithmetic, LOOM_MATH_EVALUATION_BINARY_COPYSIGNF, &value,
        &arithmetic.input, out_value));
  }
  if (preserve_tiny) {
    IREE_RETURN_IF_ERROR(loom_math_preserve_tiny_error_function(
        &arithmetic, wide, gelu, out_value));
  }
  return iree_ok_status();
}
