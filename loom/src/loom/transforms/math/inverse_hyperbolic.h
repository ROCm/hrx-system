// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_MATH_INVERSE_HYPERBOLIC_H_
#define LOOM_TRANSFORMS_MATH_INVERSE_HYPERBOLIC_H_

#include "loom/transforms/math/evaluation.h"

#ifdef __cplusplus
extern "C" {
#endif

// Evaluates approximate asinh, acosh, or atanh in f32 lanes.
// The evaluation owns source import/export, including narrow source formats.
iree_status_t loom_math_build_inverse_hyperbolic(
    loom_target_math_op_t math_op, loom_math_evaluation_t* evaluation,
    loom_math_evaluation_value_t* out_value);

// Returns P(t²) where 2 atanh(t/2) = t + t³ P(t²), |t| <= 2/3.
iree_status_t loom_math_build_atanh_correction(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* square,
    loom_math_evaluation_value_t* out_value);

// Reduces the three inverse functions to a multiple of ln(2) and a
// bounded atanh residual in binary32 or binary64.
iree_status_t loom_math_build_reduced_inverse_hyperbolic(
    loom_target_math_op_t math_op, loom_math_evaluation_t* evaluation,
    loom_math_evaluation_value_t* out_value);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_MATH_INVERSE_HYPERBOLIC_H_
