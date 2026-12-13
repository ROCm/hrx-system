// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_MATH_COMPENSATED_H_
#define LOOM_TRANSFORMS_MATH_COMPENSATED_H_

#include "loom/transforms/math/evaluation.h"

#ifdef __cplusplus
extern "C" {
#endif

// Two source-width terms whose sum carries bits beyond a single lane.
typedef struct loom_math_expansion_t {
  // Rounded leading term.
  loom_math_evaluation_value_t high;
  // Additive rounding error and lower-order terms, or invalid for an exact
  // scalar.
  loom_math_evaluation_value_t low;
} loom_math_expansion_t;

// Computes a*b and its product residual for normalized, finite factors.
// Uses the target's contracted form when available, otherwise split factors.
iree_status_t loom_math_compensated_product(loom_math_evaluation_t* evaluation,
                                            loom_math_evaluation_value_t a,
                                            loom_math_evaluation_value_t b,
                                            bool fused,
                                            loom_math_expansion_t* out);

// Adds two expansions, with |a.high| >= |b.high| or a.high == 0. The
// leading addend may be an exact scalar.
iree_status_t loom_math_compensated_add(loom_math_evaluation_t* evaluation,
                                        loom_math_expansion_t a,
                                        loom_math_expansion_t b,
                                        loom_math_expansion_t* out);

// Multiplies two expansions, retaining first-order cross products. The
// right operand may be an exact scalar.
iree_status_t loom_math_compensated_multiply(loom_math_evaluation_t* evaluation,
                                             loom_math_expansion_t a,
                                             loom_math_expansion_t b,
                                             bool fused,
                                             loom_math_expansion_t* out);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_MATH_COMPENSATED_H_
