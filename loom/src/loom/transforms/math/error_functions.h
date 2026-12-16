// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_MATH_ERROR_FUNCTIONS_H_
#define LOOM_TRANSFORMS_MATH_ERROR_FUNCTIONS_H_

#include "loom/transforms/math/evaluation.h"

#ifdef __cplusplus
extern "C" {
#endif

// Evaluates erf, erfc, or erf-based GELU in binary32 or binary64 lanes.
// The evaluation owns source import/export, including narrow source formats.
iree_status_t loom_math_build_error_function(
    loom_target_math_op_t math_op, loom_math_evaluation_t* evaluation,
    loom_math_evaluation_value_t* out_value);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_MATH_ERROR_FUNCTIONS_H_
