// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Legalize-math recipe handlers.

#ifndef LOOM_TRANSFORMS_MATH_PATTERNS_H_
#define LOOM_TRANSFORMS_MATH_PATTERNS_H_

#include "iree/base/api.h"
#include "loom/ops/power.h"
#include "loom/ops/vector/fragment.h"
#include "loom/pass/types.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/math_policy.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_math_legalize_recipe_context_t {
  // Pass invocation using the recipe.
  loom_pass_t* pass;
  // Module being rewritten.
  loom_module_t* module;
  // Target-policy query that selected this recipe.
  loom_target_math_query_t query;
  // Target-policy decision that selected this recipe.
  loom_target_math_policy_decision_t decision;
  // Borrowed source matrix coordinates, or NULL for scalar and vector lanes.
  const loom_vector_fragment_fact_t* matrix;
  // Reduced constant exponent selected for the fixed-power recipe.
  loom_power_degree_t power_degree;
} loom_math_legalize_recipe_context_t;

// Builds the selected elementwise recipe immediately before its source.
// Returns LOOM_VALUE_ID_INVALID when the recipe has no implementation.
iree_status_t loom_math_legalize_build_elementwise_recipe(
    const loom_math_legalize_recipe_context_t* context, loom_op_t* op,
    loom_rewriter_t* rewriter, loom_value_id_t* out_value);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_MATH_PATTERNS_H_
