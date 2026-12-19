// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_MATH_ACTIVATION_H_
#define LOOM_TRANSFORMS_MATH_ACTIVATION_H_

#include "loom/transforms/math/evaluation.h"

#ifdef __cplusplus
extern "C" {
#endif

// Four unary activations use the same binary weight * sigmoid(argument)
// packet. All formula-specific work, including the authored scale, belongs
// to the caller.
static inline bool loom_math_is_sigmoid_packet(
    loom_target_math_recipe_t recipe, loom_target_math_op_t operation) {
  return recipe == LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_ACTIVATION &&
         operation != LOOM_TARGET_MATH_OP_SOFTPLUSF;
}

iree_status_t loom_math_prepare_sigmoid_packet(
    loom_math_evaluation_t* evaluation, loom_target_math_op_t operation,
    float scale, loom_value_id_t operands[2]);

// Reconstructs softplus or the weighted sigmoid, postponing underflow
// until the final result is available.
iree_status_t loom_math_build_activation_packet(
    loom_math_evaluation_t* evaluation, bool weighted,
    loom_math_evaluation_value_t* out_value);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_MATH_ACTIVATION_H_
