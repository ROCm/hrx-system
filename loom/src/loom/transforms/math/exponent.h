// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_MATH_EXPONENT_H_
#define LOOM_TRANSFORMS_MATH_EXPONENT_H_

#include "loom/target/legalization.h"
#include "loom/transforms/math/evaluation.h"

#ifdef __cplusplus
extern "C" {
#endif

// Exact scalar/vector exponent decomposition and scaling after native
// contract rejection. Narrow floating formats share the F32 realization.
iree_status_t loom_math_legalize_exponent(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

// Replaces a positive magnitude with its significand in [1, 2). The
// biased exponent stays in its IEEE field position and may be negative.
iree_status_t loom_math_split_binade(loom_math_evaluation_t* evaluation,
                                     loom_math_evaluation_value_t* value,
                                     loom_value_id_t* out_exponent);

// Converts a nonnegative count held in the IEEE exponent field into the
// evaluation precision. The caller already removed the exponent bias.
iree_status_t loom_math_build_exponent_count(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t field,
    loom_math_evaluation_value_t* out_count);

// Builds the signed real cube root in the selected arithmetic domain.
iree_status_t loom_math_build_cube_root(
    loom_target_math_recipe_t recipe, loom_math_evaluation_t* evaluation,
    loom_math_evaluation_value_t* out_value);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_MATH_EXPONENT_H_
