// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_MATH_FIXED_POWER_H_
#define LOOM_TRANSFORMS_MATH_FIXED_POWER_H_

#include "loom/ops/power.h"
#include "loom/transforms/math/evaluation.h"

#ifdef __cplusplus
extern "C" {
#endif

// Evaluates a short dyadic power in binary32 or binary64. The base facts
// describe the authored value before any widening selected by the policy.
iree_status_t loom_math_build_fixed_power(
    loom_math_evaluation_t* evaluation, loom_power_degree_t degree,
    loom_value_facts_t base_facts, loom_math_evaluation_value_t* out_value);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_MATH_FIXED_POWER_H_
