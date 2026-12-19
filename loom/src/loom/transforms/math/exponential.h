// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_MATH_EXPONENTIAL_H_
#define LOOM_TRANSFORMS_MATH_EXPONENTIAL_H_

#include "loom/ir/facts.h"
#include "loom/transforms/math/compensated.h"

#ifdef __cplusplus
extern "C" {
#endif

// The leading part times any binary32 or binary64 exponent is exact.
// Round the residual independently in the same working precision.
static inline double loom_math_ln2_high(bool wide) {
  return wide ? 0x1.62e42fep-1 : 0x1.62e4p-1;
}

static inline double loom_math_ln2_low(bool wide) {
  return wide ? 0x1.f473de6af278fp-30 : 0x1.7f7d1cp-20;
}

// Scales native exp2 when the input can produce a subnormal result.
iree_status_t loom_math_build_gradual_exp2_f32(
    loom_math_evaluation_t* evaluation, loom_value_facts_t input_facts,
    loom_math_evaluation_value_t* out_value);

// Evaluates exp(argument) for a nonpositive argument or NaN. Native exp2
// may evaluate the reduced binary32 significand when the policy supplies it.
iree_status_t loom_math_exponential_nonpositive(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t argument,
    bool native_exp2, loom_math_evaluation_value_t* out_value);

// Reduces 0 <= x <= 195 to k*ln(2) + r. The low bits of the grid encode
// the nonnegative k, including the tail where a finite F32 weight times
// exp(-x) can still be subnormal.
iree_status_t loom_math_packet_reduce_exponential(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t input,
    loom_math_evaluation_value_t* out_grid,
    loom_math_evaluation_value_t* out_residual);

// Returns exp(r) - 1 - r on the reduced interval |r| <= 0.347.
iree_status_t loom_math_exponential_correction(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* residual,
    loom_math_evaluation_value_t* out_value);

// A normal power of two and the translation of the subnormal grid.
typedef struct loom_math_exponential_scale_t {
  // 2^exponent, in units of min_normal for small results.
  loom_math_evaluation_value_t factor;
  // One for small results and zero otherwise.
  loom_math_evaluation_value_t bias;
} loom_math_exponential_scale_t;

// The ordered predicate lhs >= rhs marks results at or below min_normal. The
// exponent after shifting those lanes must be in the normal range.
iree_status_t loom_math_exponential_prepare_scale(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* exponent,
    loom_math_evaluation_value_t* lhs, loom_math_evaluation_value_t* rhs,
    loom_math_evaluation_value_t* one,
    loom_math_exponential_scale_t* out_scale);

// Rounds a positive significand times 2^exponent including gradual underflow.
iree_status_t loom_math_exponential_apply_scale(
    loom_math_evaluation_t* evaluation, loom_math_exponential_scale_t* scale,
    loom_math_evaluation_value_t* significand,
    loom_math_evaluation_value_t* out_value);

// Computes 2^(exponent*logarithm), deferring rounding of the product until
// after subtraction of the integer scale. Logarithm is an extended log2.
// max_abs_product bounds the magnitude of the product, or is infinity.
iree_status_t loom_math_build_exponential_product(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t exponent,
    loom_math_expansion_t logarithm, bool fused, double max_abs_product,
    loom_math_evaluation_value_t* out_value);

// Evaluates ordinary tanh about multiples of half log(2).
iree_status_t loom_math_build_reduced_tanh(
    loom_math_evaluation_t* evaluation,
    loom_math_evaluation_value_t* out_value);

// Evaluates exp, exp2, expm1, sinh, or cosh in binary32 or binary64.
// Scale factors retain gradual underflow and the last finite binade.
// The expm1 and sinh reconstructions also preserve small differences.
iree_status_t loom_math_build_exponential(
    loom_target_math_op_t math_op, loom_math_evaluation_t* evaluation,
    loom_math_evaluation_value_t* out_value);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_MATH_EXPONENTIAL_H_
