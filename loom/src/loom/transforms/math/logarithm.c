// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/logarithm.h"

#include <math.h>

#include "loom/ops/scalar/ops.h"
#include "loom/ops/vector/ops.h"

typedef loom_math_evaluation_value_t loom_math_logarithm_value_t;

static iree_status_t loom_math_logarithm_decompose(
    loom_math_evaluation_t* evaluation, loom_math_logarithm_value_t* input,
    loom_math_logarithm_value_t* out_fraction,
    loom_math_logarithm_value_t* out_exponent) {
  loom_value_id_t exponent;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_frexp(
      evaluation, input, out_fraction, &exponent));
  const loom_type_t float_type = evaluation->value_type;
  const loom_type_t exponent_type =
      loom_module_value_type(evaluation->rewriter->module, exponent);
  loom_op_t* converted = NULL;
  IREE_RETURN_IF_ERROR((loom_type_is_vector(float_type)
                            ? loom_vector_sitofp_build
                            : loom_scalar_sitofp_build)(
      &evaluation->rewriter->builder, exponent, exponent_type, float_type,
      evaluation->location, &converted));
  *out_exponent =
      loom_math_evaluation_value_from_id(loom_op_results(converted)[0]);
  return iree_ok_status();
}

// With m in [sqrt(1/2),sqrt(2)), the odd series for log(m) converges on
// z = ((m-1)/(m+1))² <= 0.02944. The coefficients interpolate
// (atanh(s)/s-1)/z at the Chebyshev nodes of that interval. The linear
// term is kept out of the polynomial so it retains the quotient residual.
static const double kLogarithmTailF32[] = {
    0x1.55555cp-2,
    0x1.997c30p-3,
    0x1.2ee610p-3,
};
static const double kLogarithmTailF64[] = {
    0x1.5555555555555p-2, 0x1.9999999999a38p-3, 0x1.2492492476cccp-3,
    0x1.c71c720159177p-4, 0x1.745cf9048dd95p-4, 0x1.3b1c355a8f7a2p-4,
    0x1.0fbe95d716020p-4, 0x1.0c039c49989c6p-4,
};

// In LOG_UNIT through LOG_EXPONENT_TAIL order: log_b(e), its leading
// half-significand and residual, and the leading and residual parts of
// log_b(2). Each residual is rounded independently. Multiplying the exponent
// by its leading coefficient is exact. Rows are natural, binary, and decimal.
static const double kLogarithmBases[][2][5] = {
    {{1, 1, 0, 0x1.62e4p-1, 0x1.7f7d1cp-20},
     {1, 1, 0, 0x1.62e42fefa3000p-1, 0x1.3de6af278ece6p-42}},
    {{0x1.715476p0, 0x1.714p0, 0x1.47652cp-12, 1, 0},
     {0x1.71547652b82fep0, 0x1.715476p0, 0x1.4ae0bf85ddf44p-26, 1, 0}},
    {{0x1.bcb7b2p-2, 0x1.bcap-2, 0x1.7b1526p-14, 0x1.344p-2, 0x1.3509f8p-18},
     {0x1.bcb7b1526e50ep-2, 0x1.bcb7b1p-2, 0x1.49b9438ca9aaep-28,
      0x1.34413509f7000p-2, 0x1.3fde623e2566bp-43}},
};

static iree_status_t loom_math_logarithm_polynomial(
    loom_math_evaluation_t* evaluation, loom_math_logarithm_value_t* square,
    loom_math_logarithm_value_t* out_value) {
  const bool wide =
      loom_type_element_type(evaluation->value_type) == LOOM_SCALAR_TYPE_F64;
  return loom_math_evaluation_build_polynomial(
      evaluation, square, wide ? kLogarithmTailF64 : kLogarithmTailF32,
      wide ? IREE_ARRAYSIZE(kLogarithmTailF64)
           : IREE_ARRAYSIZE(kLogarithmTailF32),
      out_value);
}

// Fixed SSA expressions use three bytes per step. Named operands expose the
// rounding points shared by every base, precision, and lane shape.
#define LOOM_LOGARITHM_STEPS(_)                                              \
  /* dh + dl represents the exact value 2 + numerator. */                    \
  _(RECIPROCAL, DIVF, ONE, DENOMINATOR)                                      \
  _(ESTIMATE, MULF, NUMERATOR, RECIPROCAL)                                   \
  _(DH, HEAD, DENOMINATOR, DENOMINATOR)                                      \
  _(D_ERROR, SUBF, TWO, DH)                                                  \
  _(DL, ADDF, D_ERROR, NUMERATOR)                                            \
  /* n - sh*dh is exact by Sterbenz; recover the rest with the same inverse. \
   */                                                                        \
  _(SH, HEAD, ESTIMATE, ESTIMATE)                                            \
  _(HEAD_PRODUCT, MULF, SH, DH)                                              \
  _(REMAINDER, SUBF, NUMERATOR, HEAD_PRODUCT)                                \
  _(LOW_PRODUCT, MULF, SH, DL)                                               \
  _(RESIDUAL, SUBF, REMAINDER, LOW_PRODUCT)                                  \
  _(SL, MULF, RESIDUAL, RECIPROCAL)                                          \
  _(QUOTIENT, ADDF, SH, SL)                                                  \
  _(SQUARE, MULF, QUOTIENT, QUOTIENT)                                        \
  _(POLYNOMIAL, HORNER, SQUARE, SQUARE)                                      \
  _(TWICE_QUOTIENT, ADDF, QUOTIENT, QUOTIENT)                                \
  _(CUBIC, MULF, TWICE_QUOTIENT, SQUARE)                                     \
  _(SERIES_TAIL, MULF, CUBIC, POLYNOMIAL)                                    \
  /* Both products contributing to SUM are exact. |EXP| >= |MANTISSA| for */ \
  /* nonzero exponents, so FastTwoSum recovers the rounding of their sum. */ \
  _(TWICE_SH, ADDF, SH, SH)                                                  \
  _(TWICE_SL, ADDF, SL, SL)                                                  \
  _(MANTISSA, MULF, TWICE_SH, UNIT_HEAD)                                     \
  _(EXP, MULF, EXPONENT, EXPONENT_HEAD)                                      \
  _(SUM, ADDF, EXP, MANTISSA)                                                \
  _(DIFFERENCE, SUBF, EXP, SUM)                                              \
  _(SUM_ERROR, ADDF, DIFFERENCE, MANTISSA)                                   \
  _(BASIS_ERROR, MULF, TWICE_SH, UNIT_TAIL)                                  \
  _(QUOTIENT_ERROR, MULF, TWICE_SL, UNIT)                                    \
  _(LINEAR_TAIL, ADDF, QUOTIENT_ERROR, BASIS_ERROR)                          \
  _(NONLINEAR_TAIL, MULF, SERIES_TAIL, UNIT)                                 \
  _(MANTISSA_TAIL, ADDF, NONLINEAR_TAIL, LINEAR_TAIL)                        \
  _(EXP_TAIL, MULF, EXPONENT, EXPONENT_TAIL)                                 \
  _(ADJUSTMENT, ADDF, EXP_TAIL, CORRECTION)                                  \
  _(TAIL, ADDF, ADJUSTMENT, MANTISSA_TAIL)                                   \
  _(SUM_TAIL, ADDF, SUM_ERROR, TAIL)                                         \
  _(RESULT, ADDF, SUM, SUM_TAIL)

typedef enum loom_math_logarithm_slot_e {
  LOG_ONE,
  LOG_TWO,
  LOG_NUMERATOR,
  LOG_DENOMINATOR,
  LOG_EXPONENT,
  LOG_CORRECTION,
  LOG_UNIT,
  LOG_UNIT_HEAD,
  LOG_UNIT_TAIL,
  LOG_EXPONENT_HEAD,
  LOG_EXPONENT_TAIL,
#define LOOM_LOGARITHM_SLOT(name, op, lhs, rhs) LOG_##name,
  LOOM_LOGARITHM_STEPS(LOOM_LOGARITHM_SLOT)
#undef LOOM_LOGARITHM_SLOT
      LOG_SLOT_COUNT
} loom_math_logarithm_slot_t;

enum {
  LOG_ADDF = LOOM_MATH_EVALUATION_BINARY_ADDF,
  LOG_SUBF = LOOM_MATH_EVALUATION_BINARY_SUBF,
  LOG_MULF = LOOM_MATH_EVALUATION_BINARY_MULF,
  LOG_DIVF = LOOM_MATH_EVALUATION_BINARY_DIVF,
  LOG_HEAD = LOOM_MATH_EVALUATION_BINARY_COPYSIGNF + 1,
  LOG_HORNER,
};

static const uint8_t kLogarithmSteps[][3] = {
#define LOOM_LOGARITHM_STEP(name, op, lhs, rhs) \
  {LOG_##op, LOG_##lhs, LOG_##rhs},
    LOOM_LOGARITHM_STEPS(LOOM_LOGARITHM_STEP)
#undef LOOM_LOGARITHM_STEP
};
#undef LOOM_LOGARITHM_STEPS

static iree_status_t loom_math_logarithm_compensated(
    loom_target_math_op_t math_op, loom_math_evaluation_t* evaluation,
    loom_math_logarithm_value_t numerator,
    loom_math_logarithm_value_t denominator,
    loom_math_logarithm_value_t exponent,
    loom_math_logarithm_value_t correction,
    loom_math_logarithm_value_t* out_value) {
  const bool wide =
      loom_type_element_type(evaluation->value_type) == LOOM_SCALAR_TYPE_F64;
  const size_t base = math_op == LOOM_TARGET_MATH_OP_LOG2F    ? 1
                      : math_op == LOOM_TARGET_MATH_OP_LOG10F ? 2
                                                              : 0;
  const double* basis = kLogarithmBases[base][wide];
  loom_math_logarithm_value_t slots[LOG_SLOT_COUNT];
  slots[LOG_NUMERATOR] = numerator;
  slots[LOG_DENOMINATOR] = denominator;
  slots[LOG_EXPONENT] = exponent;
  slots[LOG_CORRECTION] = correction;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 1.0, &slots[LOG_ONE]));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 2.0, &slots[LOG_TWO]));
  // A zero coefficient removes its entire term. Keep zero as an absent
  // term and one as the shared identity, so the rewriter only builds the
  // arithmetic of the selected base. Classification handles nonfinite inputs.
  iree_status_t status = iree_ok_status();
  for (size_t i = 0;
       i < IREE_ARRAYSIZE(kLogarithmBases[0][0]) && iree_status_is_ok(status);
       ++i) {
    if (basis[i] == 0.0) {
      slots[LOG_UNIT + i] = loom_math_evaluation_value_invalid();
    } else if (basis[i] == 1.0) {
      slots[LOG_UNIT + i] = slots[LOG_ONE];
    } else {
      status = loom_math_evaluation_build_constant(evaluation, basis[i],
                                                   &slots[LOG_UNIT + i]);
    }
  }
  for (size_t i = 0;
       i < IREE_ARRAYSIZE(kLogarithmSteps) && iree_status_is_ok(status); ++i) {
    const uint8_t* step = kLogarithmSteps[i];
    loom_math_logarithm_value_t* lhs = &slots[step[1]];
    loom_math_logarithm_value_t* rhs = &slots[step[2]];
    loom_math_logarithm_value_t* result = &slots[LOG_RECIPROCAL + i];
    if (step[0] == LOG_MULF &&
        (rhs->accumulator == LOOM_VALUE_ID_INVALID ||
         rhs->accumulator == slots[LOG_ONE].accumulator)) {
      *result = rhs->accumulator == LOOM_VALUE_ID_INVALID ? *rhs : *lhs;
      continue;
    }
    if (step[0] == LOG_ADDF && (lhs->accumulator == LOOM_VALUE_ID_INVALID ||
                                rhs->accumulator == LOOM_VALUE_ID_INVALID)) {
      *result = lhs->accumulator == LOOM_VALUE_ID_INVALID ? *rhs : *lhs;
      continue;
    }
    switch (step[0]) {
      case LOG_HEAD:
        status =
            loom_math_evaluation_build_product_head(evaluation, lhs, result);
        break;
      case LOG_HORNER:
        status = loom_math_logarithm_polynomial(evaluation, lhs, result);
        break;
      default:
        status = loom_math_evaluation_build_binary(evaluation, step[0], lhs,
                                                   rhs, result);
        break;
    }
  }
  IREE_RETURN_IF_ERROR(status);
  *out_value = slots[LOG_RESULT];
  return iree_ok_status();
}

static iree_status_t loom_math_logarithm_approximate(
    loom_target_math_op_t math_op, loom_math_evaluation_t* evaluation,
    loom_math_logarithm_value_t numerator,
    loom_math_logarithm_value_t denominator,
    loom_math_logarithm_value_t exponent,
    loom_math_logarithm_value_t* out_value) {
  loom_math_logarithm_value_t reduced, square, logarithm;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_DIVF, &numerator, &denominator,
      &reduced));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &reduced, &reduced,
      &square));
  loom_math_logarithm_value_t polynomial, twice_reduced, cubic;
  IREE_RETURN_IF_ERROR(
      loom_math_logarithm_polynomial(evaluation, &square, &polynomial));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_ADDF, &reduced, &reduced,
      &twice_reduced));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &twice_reduced, &square,
      &cubic));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &cubic, &polynomial, &twice_reduced, &logarithm));
  loom_math_logarithm_value_t scale, result;
  if (math_op == LOOM_TARGET_MATH_OP_LOG2F) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
        evaluation, 1.4426950408889634074, &scale));
    // Reconstructing in base two preserves exact powers of two.
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
        evaluation, &logarithm, &scale, &exponent, &result));
  } else {
    const bool base_ten = math_op == LOOM_TARGET_MATH_OP_LOG10F;
    if (base_ten) {
      IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
          evaluation, 0.4342944819032518277, &scale));
      IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
          evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &logarithm, &scale,
          &logarithm));
    }
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
        evaluation, base_ten ? 0.3010299956639811952 : 0.6931471805599453094,
        &scale));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
        evaluation, &exponent, &scale, &logarithm, &result));
  }

  *out_value = result;
  return iree_ok_status();
}

static iree_status_t loom_math_logarithm_classify(
    loom_math_evaluation_t* evaluation, loom_math_logarithm_value_t fraction,
    loom_math_logarithm_value_t result,
    loom_math_logarithm_value_t* out_value) {
  // Classify the normalized fraction, not the original input: a floating
  // comparison against a subnormal input may otherwise mistake it for zero.
  loom_math_logarithm_value_t zero, infinity, negative_infinity, nan;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 0.0, &zero));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, INFINITY, &infinity));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, -INFINITY, &negative_infinity));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, NAN, &nan));
  loom_value_id_t nonnegative, is_zero, is_infinite;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      evaluation, &fraction, &zero, &nonnegative));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_equal(
      evaluation, &fraction, &zero, &is_zero));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_equal(
      evaluation, &fraction, &infinity, &is_infinite));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, nonnegative, &result, &nan, &result));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, is_zero, &negative_infinity, &result, &result));
  return loom_math_evaluation_build_select(evaluation, is_infinite, &infinity,
                                           &result, out_value);
}

static iree_status_t loom_math_logarithm_center(
    loom_math_evaluation_t* evaluation, loom_math_logarithm_value_t fraction,
    loom_math_logarithm_value_t* exponent,
    loom_math_logarithm_value_t* out_mantissa) {
  loom_math_logarithm_value_t one, threshold, doubled, decremented;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 1.0, &one));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, 0.7071067811865475244, &threshold));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_ADDF, &fraction, &fraction,
      &doubled));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_SUBF, exponent, &one,
      &decremented));
  loom_value_id_t upper_half;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      evaluation, &fraction, &threshold, &upper_half));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, upper_half, &fraction, &doubled, out_mantissa));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      evaluation, upper_half, exponent, &decremented, exponent));
  return iree_ok_status();
}

static iree_status_t loom_math_logarithm_reduce(
    loom_math_evaluation_t* evaluation, loom_math_logarithm_value_t input,
    loom_math_logarithm_value_t* fraction,
    loom_math_logarithm_value_t* exponent,
    loom_math_logarithm_value_t* numerator,
    loom_math_logarithm_value_t* denominator) {
  IREE_RETURN_IF_ERROR(
      loom_math_logarithm_decompose(evaluation, &input, fraction, exponent));
  loom_math_logarithm_value_t one, mantissa;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 1.0, &one));
  IREE_RETURN_IF_ERROR(
      loom_math_logarithm_center(evaluation, *fraction, exponent, &mantissa));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_SUBF, &mantissa, &one,
      numerator));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_ADDF, &mantissa, &one,
      denominator));
  return iree_ok_status();
}

// For s=(m-1)/(m+1), z=s*s, log2(m)=2/ln(2)*s*(1+z/3+z*z*Q(z)/3).
// Q interpolates 3/5 + 3*z/7 + ... at Chebyshev nodes on the same
// centered interval as log. The first two coefficients below carry their
// residuals separately: exponent multiplication amplifies their rounding.
iree_status_t loom_math_build_extended_log2(
    loom_math_evaluation_t* evaluation, loom_math_logarithm_value_t magnitude,
    bool fused, loom_math_expansion_t* out) {
  static const double kTail32[] = {
      0x1.333334p-1,
      0x1.b6dbd6p-2,
      0x1.5510b0p-2,
      0x1.25b04ep-2,
  };
  static const double kTail64[] = {
      0x1.3333333333333p-1, 0x1.b6db6db6db7b2p-2, 0x1.555555552ffeap-2,
      0x1.1745d19beb580p-2, 0x1.d89d60bf76d8fp-3, 0x1.99a52aec35745p-3,
      0x1.679daf3d0d998p-3, 0x1.6821d31d0095ap-3,
  };
  const bool wide =
      loom_type_element_type(evaluation->value_type) == LOOM_SCALAR_TYPE_F64;
  loom_math_logarithm_value_t fraction, exponent, numerator, denominator;
  IREE_RETURN_IF_ERROR(loom_math_logarithm_reduce(
      evaluation, magnitude, &fraction, &exponent, &numerator, &denominator));

#define LOOM_LOG_STEP(op, lhs, rhs, result)                         \
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(           \
      evaluation, LOOM_MATH_EVALUATION_BINARY_##op, &(lhs), &(rhs), \
      &(result)))
  loom_math_logarithm_value_t one, two, inverse, denominator_error, tmp;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 1, &one));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 2, &two));
  LOOM_LOG_STEP(SUBF, denominator, two, tmp);
  LOOM_LOG_STEP(SUBF, numerator, tmp, denominator_error);
  // The centered mantissa puts d in [1 + sqrt(1/2), 1 + sqrt(2)].
  // This quadratic has relative error below 0.0013 there: its residual
  // 1 - d*p(d) is the shifted third Chebyshev polynomial, scaled to 1 at
  // d=0. Newton steps square that error before quotient error recovery.
  static const double kReciprocal[] = {
      0x1.7a4e362d364a6p+0, -0x1.71e431e019c40p-1, 0x1.deab9f5bac12fp-4};
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(
      evaluation, &denominator, kReciprocal, IREE_ARRAYSIZE(kReciprocal),
      &inverse));
  loom_math_logarithm_value_t negative_denominator;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_NEGF, &denominator,
      &negative_denominator));
  for (int i = 0; i < (wide ? 3 : 2); ++i) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
        evaluation, &negative_denominator, &inverse, &one, &tmp));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
        evaluation, &tmp, &inverse, &inverse, &inverse));
  }
  loom_math_expansion_t quotient, square;
  LOOM_LOG_STEP(MULF, numerator, inverse, quotient.high);
  // Recover n - q*(d + d_error). The first subtraction must retain the
  // multiplication residual even on targets without a fused multiply-add.
  loom_math_logarithm_value_t negative_quotient;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_NEGF, &quotient.high,
      &negative_quotient));
  if (fused) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_fma(
        evaluation, &negative_quotient, &denominator, &numerator, &tmp));
  } else {
    loom_math_expansion_t product;
    IREE_RETURN_IF_ERROR(loom_math_compensated_product(
        evaluation, quotient.high, denominator, false, &product));
    LOOM_LOG_STEP(SUBF, numerator, product.high, tmp);
    LOOM_LOG_STEP(SUBF, tmp, product.low, tmp);
  }
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &negative_quotient, &denominator_error, &tmp, &tmp));
  LOOM_LOG_STEP(MULF, tmp, inverse, quotient.low);
  IREE_RETURN_IF_ERROR(loom_math_compensated_product(
      evaluation, quotient.high, quotient.high, fused, &square));
  LOOM_LOG_STEP(ADDF, quotient.high, quotient.high, tmp);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &tmp, &quotient.low, &square.low, &square.low));

  loom_math_expansion_t linear, cubic, series;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, 0x1.71547652b82fep+1, &linear.high));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, wide ? 0x1.777d0ffda0d24p-55 : 0x1.4ae0c0p-25, &linear.low));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, 0x1.ec709dc3a03fdp-1, &cubic.high));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, wide ? 0x1.d27f05548af0cp-55 : -0x1.e2fe02p-28, &cubic.low));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(
      evaluation, &square.high, wide ? kTail64 : kTail32,
      wide ? IREE_ARRAYSIZE(kTail64) : IREE_ARRAYSIZE(kTail32), &tmp));
  LOOM_LOG_STEP(MULF, tmp, cubic.high, series.high);
  series.low = loom_math_evaluation_value_invalid();
  IREE_RETURN_IF_ERROR(loom_math_compensated_multiply(evaluation, square,
                                                      series, fused, &series));
  IREE_RETURN_IF_ERROR(
      loom_math_compensated_add(evaluation, cubic, series, &series));
  IREE_RETURN_IF_ERROR(loom_math_compensated_multiply(evaluation, square,
                                                      series, fused, &series));
  IREE_RETURN_IF_ERROR(
      loom_math_compensated_add(evaluation, linear, series, &series));
  IREE_RETURN_IF_ERROR(loom_math_compensated_multiply(evaluation, quotient,
                                                      series, fused, &series));
#undef LOOM_LOG_STEP
  return loom_math_compensated_add(
      evaluation,
      (loom_math_expansion_t){.high = exponent,
                              .low = loom_math_evaluation_value_invalid()},
      series, out);
}

static iree_status_t loom_math_logarithm_base(
    loom_target_math_op_t math_op, loom_math_evaluation_t* evaluation,
    loom_math_logarithm_value_t input, loom_math_logarithm_value_t correction,
    bool approximate, bool positive_finite,
    loom_math_logarithm_value_t* out_value) {
  loom_math_logarithm_value_t fraction, exponent, numerator, denominator,
      result;
  IREE_RETURN_IF_ERROR(loom_math_logarithm_reduce(
      evaluation, input, &fraction, &exponent, &numerator, &denominator));
  if (approximate) {
    IREE_RETURN_IF_ERROR(loom_math_logarithm_approximate(
        math_op, evaluation, numerator, denominator, exponent, &result));
    if (math_op == LOOM_TARGET_MATH_OP_LOG1PF) {
      IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
          evaluation, LOOM_MATH_EVALUATION_BINARY_ADDF, &result, &correction,
          &result));
    }
  } else {
    IREE_RETURN_IF_ERROR(loom_math_logarithm_compensated(
        math_op, evaluation, numerator, denominator, exponent, correction,
        &result));
  }
  if (positive_finite) {
    *out_value = result;
    return iree_ok_status();
  }
  return loom_math_logarithm_classify(evaluation, fraction, result, out_value);
}

iree_status_t loom_math_build_logarithm(
    loom_target_math_op_t math_op, loom_math_evaluation_t* evaluation,
    bool positive_finite, loom_math_logarithm_value_t* out_value) {
  const bool approximate = iree_any_bit_set(evaluation->fastmath_flags,
                                            LOOM_TARGET_MATH_FASTMATH_FLAG_AFN);
  loom_math_evaluation_t arithmetic = *evaluation;
  arithmetic.fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_NONE;
  arithmetic.recipe_fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_NONE;
  if (math_op != LOOM_TARGET_MATH_OP_LOG1PF) {
    return loom_math_logarithm_base(math_op, &arithmetic, arithmetic.input,
                                    loom_math_evaluation_value_invalid(),
                                    approximate, positive_finite, out_value);
  }

  // Recover the rounding of u = 1 + x with FastTwoSum, choosing the larger
  // addend first. log1p(x) = log(u) + log1p(lost/u); the omitted quadratic
  // term is below source precision. If u rounds to one, return x verbatim.
  loom_math_logarithm_value_t one, sum, increment, lost_small, recovered_one,
      lost_large, lost, correction, result;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(&arithmetic, 1, &one));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      &arithmetic, LOOM_MATH_EVALUATION_BINARY_ADDF, &one, &arithmetic.input,
      &sum));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      &arithmetic, LOOM_MATH_EVALUATION_BINARY_SUBF, &sum, &one, &increment));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      &arithmetic, LOOM_MATH_EVALUATION_BINARY_SUBF, &arithmetic.input,
      &increment, &lost_small));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      &arithmetic, LOOM_MATH_EVALUATION_BINARY_SUBF, &sum, &arithmetic.input,
      &recovered_one));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      &arithmetic, LOOM_MATH_EVALUATION_BINARY_SUBF, &one, &recovered_one,
      &lost_large));
  loom_value_id_t large;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      &arithmetic, &arithmetic.input, &one, &large));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_select(
      &arithmetic, large, &lost_large, &lost_small, &lost));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      &arithmetic, LOOM_MATH_EVALUATION_BINARY_DIVF, &lost, &sum, &correction));
  IREE_RETURN_IF_ERROR(loom_math_logarithm_base(math_op, &arithmetic, sum,
                                                correction, approximate,
                                                positive_finite, &result));
  loom_value_id_t rounded_to_one;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_equal(
      &arithmetic, &sum, &one, &rounded_to_one));
  return loom_math_evaluation_build_select(
      &arithmetic, rounded_to_one, &arithmetic.input, &result, out_value);
}
