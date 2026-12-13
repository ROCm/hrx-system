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

// Scales native exp2 when the input can produce a subnormal result.
iree_status_t loom_math_build_gradual_exp2_f32(
    loom_math_evaluation_t* evaluation, loom_value_facts_t input_facts,
    loom_math_evaluation_value_t* out_value);

// Computes 2^(exponent*logarithm), deferring rounding of the product until
// after subtraction of the integer scale. Logarithm is an extended log2.
// max_abs_product bounds the magnitude of the product, or is infinity.
iree_status_t loom_math_build_exponential_product(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t exponent,
    loom_math_expansion_t logarithm, bool fused, double max_abs_product,
    loom_math_evaluation_value_t* out_value);

// Evaluates exp, exp2, or expm1 in binary32 or binary64. Normal scale factors
// retain gradual underflow and finite overflow-edge results. expm1 reconstructs
// the difference without cancellation near zero.
iree_status_t loom_math_build_exponential(
    loom_target_math_op_t math_op, loom_math_evaluation_t* evaluation,
    loom_math_evaluation_value_t* out_value);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_MATH_EXPONENTIAL_H_
