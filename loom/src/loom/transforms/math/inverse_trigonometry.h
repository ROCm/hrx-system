// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_MATH_INVERSE_TRIGONOMETRY_H_
#define LOOM_TRANSFORMS_MATH_INVERSE_TRIGONOMETRY_H_

#include "loom/transforms/math/evaluation.h"

#ifdef __cplusplus
extern "C" {
#endif

// Evaluates asin, acos, atan, or atan2 in radians. For atan2 the two imported
// coordinates are y then x, including their signs on the negative real axis.
iree_status_t loom_math_build_inverse_trigonometry(
    loom_target_math_op_t math_op, loom_math_evaluation_t* evaluation,
    loom_math_evaluation_value_t* out_value);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_MATH_INVERSE_TRIGONOMETRY_H_
