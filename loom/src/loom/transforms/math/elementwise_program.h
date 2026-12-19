// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Shared straight-line instruction programs for scalar and vector math.

#ifndef LOOM_TRANSFORMS_MATH_ELEMENTWISE_PROGRAM_H_
#define LOOM_TRANSFORMS_MATH_ELEMENTWISE_PROGRAM_H_

#include "iree/base/api.h"
#include "loom/ir/facts.h"
#include "loom/transforms/math/evaluation.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum loom_math_approximate_f32_op_e {
  // Full-domain approximation of 2^x.
  LOOM_MATH_APPROXIMATE_F32_OP_EXP2 = 0,
  // Full-domain approximation of sin(2*pi*x).
  LOOM_MATH_APPROXIMATE_F32_OP_SIN_TURNS = 1,
  // Full-domain approximation of cos(2*pi*x).
  LOOM_MATH_APPROXIMATE_F32_OP_COS_TURNS = 2,
  LOOM_MATH_APPROXIMATE_F32_OP_COUNT_ = 3,
} loom_math_approximate_f32_op_t;

// Builds one approximation in the scalar or vector evaluation lane domain.
iree_status_t loom_math_approximate_f32_build(
    loom_math_evaluation_t* evaluation, loom_math_approximate_f32_op_t op,
    loom_math_evaluation_value_t* out_value);

// Evaluates binary32 sine and cosine in radians, turns, or half-turns using
// integer lanes of the source shape.
iree_status_t loom_math_build_fixed_trigonometry(
    loom_target_math_op_t math_op, loom_math_evaluation_t* evaluation,
    loom_math_evaluation_value_t* out_value);

// Composes a required single-rounding FMA after native contract selection.
iree_status_t loom_math_build_fma(loom_math_evaluation_t* evaluation,
                                  const loom_target_math_policy_table_t* table,
                                  const loom_target_bundle_t* target_bundle,
                                  const loom_value_id_t operands[3],
                                  loom_value_id_t* out_value);

// Optional target realization of a finite positive magnitude. The common
// signed-power program still owns every endpoint, parity, and sign decision.
typedef iree_status_t (*loom_math_finite_power_fn_t)(
    void* user_data, loom_math_evaluation_t* evaluation,
    loom_math_evaluation_value_t magnitude,
    loom_math_evaluation_value_t* out_value);

// Specializes the signed power recipe to facts shared by every operand lane.
iree_status_t loom_math_build_power(loom_math_evaluation_t* evaluation,
                                    loom_value_facts_t base,
                                    loom_value_facts_t exponent,
                                    bool approximate,
                                    loom_math_finite_power_fn_t finite_power,
                                    void* user_data,
                                    loom_math_evaluation_value_t* out_value);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_MATH_ELEMENTWISE_PROGRAM_H_
