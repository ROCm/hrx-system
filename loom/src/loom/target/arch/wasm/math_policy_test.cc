// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/wasm/math_policy.h"

#include <string_view>

#include "iree/testing/gtest.h"
#include "loom/ir/types.h"
#include "loom/target/math_policy.h"
#include "loom/target/types.h"

namespace {

TEST(MathPolicyTest, ElementaryFamilies) {
  loom_target_math_policy_registry_t registry = {};
  loom_wasm_math_policy_registry_initialize(&registry);
  const auto* policy = loom_target_math_policy_registry_lookup(
      &registry, UINT64_C(0x49e70aa103499a7e));
  ASSERT_NE(policy, nullptr);
  const loom_target_config_t config = {};
  const loom_target_bundle_t bundle = {.config = &config};
  for (auto operation :
       {LOOM_TARGET_MATH_OP_EXPF, LOOM_TARGET_MATH_OP_EXP2F,
        LOOM_TARGET_MATH_OP_EXPM1F, LOOM_TARGET_MATH_OP_LOGISTICF,
        LOOM_TARGET_MATH_OP_SOFTPLUSF, LOOM_TARGET_MATH_OP_SILUF,
        LOOM_TARGET_MATH_OP_SINHF, LOOM_TARGET_MATH_OP_COSHF,
        LOOM_TARGET_MATH_OP_GELUF_TANH, LOOM_TARGET_MATH_OP_GELUF_LOGISTIC,
        LOOM_TARGET_MATH_OP_TANHF, LOOM_TARGET_MATH_OP_SINF,
        LOOM_TARGET_MATH_OP_COSF, LOOM_TARGET_MATH_OP_TANF,
        LOOM_TARGET_MATH_OP_ASINHF, LOOM_TARGET_MATH_OP_ACOSHF,
        LOOM_TARGET_MATH_OP_ATANHF}) {
    SCOPED_TRACE(operation);
    const auto activation_recipe =
        operation == LOOM_TARGET_MATH_OP_LOGISTICF ||
                operation == LOOM_TARGET_MATH_OP_SOFTPLUSF
            ? LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_ACTIVATION
        : operation == LOOM_TARGET_MATH_OP_SILUF
            ? LOOM_TARGET_MATH_RECIPE_SILU_LOGISTIC_F32
        : operation == LOOM_TARGET_MATH_OP_GELUF_TANH
            ? LOOM_TARGET_MATH_RECIPE_GELU_TANH_F32
        : operation == LOOM_TARGET_MATH_OP_GELUF_LOGISTIC
            ? LOOM_TARGET_MATH_RECIPE_GELU_LOGISTIC_F32
        : operation == LOOM_TARGET_MATH_OP_TANHF
            ? LOOM_TARGET_MATH_RECIPE_TANH_RATIONAL_F32
            : LOOM_TARGET_MATH_RECIPE_UNKNOWN;

    const bool inverse = operation == LOOM_TARGET_MATH_OP_ASINHF ||
                         operation == LOOM_TARGET_MATH_OP_ACOSHF ||
                         operation == LOOM_TARGET_MATH_OP_ATANHF;
    const bool radians = operation == LOOM_TARGET_MATH_OP_SINF ||
                         operation == LOOM_TARGET_MATH_OP_COSF ||
                         operation == LOOM_TARGET_MATH_OP_TANF;
    for (auto element : {LOOM_SCALAR_TYPE_F8E4M3, LOOM_SCALAR_TYPE_F8E5M2,
                         LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_BF16,
                         LOOM_SCALAR_TYPE_F32, LOOM_SCALAR_TYPE_F64}) {
      SCOPED_TRACE(element);
      for (int lanes : {0, 1, 2, 3, 4, 8, 16, 32, 65}) {
        SCOPED_TRACE(lanes);
        for (auto flags : {LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                           LOOM_TARGET_MATH_FASTMATH_FLAG_CONTRACT,
                           LOOM_TARGET_MATH_FASTMATH_FLAG_AFN,
                           LOOM_TARGET_MATH_FASTMATH_FLAG_FAST}) {
          SCOPED_TRACE(flags);
          const loom_target_math_query_t query = {
              .target_bundle = &bundle,
              .math_op = static_cast<loom_target_math_op_t>(operation),
              .lane_domain = lanes ? LOOM_TARGET_MATH_LANE_DOMAIN_VECTOR
                                   : LOOM_TARGET_MATH_LANE_DOMAIN_SCALAR,
              .value_type =
                  lanes ? loom_type_shaped_1d(LOOM_TYPE_VECTOR, element,
                                              loom_dim_pack_static(lanes), 0)
                        : loom_type_scalar(element),
              .element_type = static_cast<loom_scalar_type_t>(element),
              .fastmath_flags =
                  static_cast<loom_target_math_fastmath_flags_t>(flags),
          };
          loom_target_math_policy_decision_t decision = {};
          loom_target_math_policy_query(policy, &query, &decision);
          if (activation_recipe != LOOM_TARGET_MATH_RECIPE_UNKNOWN) {
            if (operation == LOOM_TARGET_MATH_OP_TANHF &&
                (element == LOOM_SCALAR_TYPE_F64 ||
                 !(flags & LOOM_TARGET_MATH_FASTMATH_FLAG_AFN))) {
              EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
            } else if (element == LOOM_SCALAR_TYPE_F64) {
              EXPECT_EQ(decision.action,
                        LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
              EXPECT_EQ(decision.recipe,
                        LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_ACTIVATION);
              EXPECT_EQ(decision.evaluation.kind,
                        LOOM_TARGET_MATH_EVALUATION_SOURCE);
              EXPECT_EQ(decision.recipe_fastmath_flags, 0);
            } else {
              EXPECT_EQ(decision.action,
                        LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
              EXPECT_EQ(decision.recipe, activation_recipe);
              EXPECT_EQ(decision.evaluation.kind,
                        LOOM_TARGET_MATH_EVALUATION_WIDENED);
              EXPECT_EQ(decision.evaluation.accumulator_element_type,
                        LOOM_SCALAR_TYPE_F32);
              EXPECT_EQ(decision.recipe_fastmath_flags, 0);
            }
            continue;
          }

          if (inverse) {
            if (element == LOOM_SCALAR_TYPE_F64 ||
                !(flags & LOOM_TARGET_MATH_FASTMATH_FLAG_AFN)) {
              EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
              const auto key = loom_target_math_policy_constraint_key(
                  policy, decision.constraint);
              EXPECT_EQ(std::string_view(key.data, key.size),
                        element == LOOM_SCALAR_TYPE_F64
                            ? "math.inverse_hyperbolic.f32_evaluation"
                            : "math.inverse_hyperbolic.afn");
              continue;
            }
            EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
            EXPECT_EQ(decision.recipe,
                      LOOM_TARGET_MATH_RECIPE_INVERSE_HYPERBOLIC_F32);
            EXPECT_EQ(decision.recipe_fastmath_flags, 0);
            if (element == LOOM_SCALAR_TYPE_F32) {
              EXPECT_EQ(decision.evaluation.kind,
                        LOOM_TARGET_MATH_EVALUATION_SOURCE);
            } else {
              EXPECT_EQ(decision.evaluation.kind,
                        LOOM_TARGET_MATH_EVALUATION_WIDENED);
              EXPECT_EQ(decision.evaluation.accumulator_element_type,
                        LOOM_SCALAR_TYPE_F32);
            }
            continue;
          }
          if (radians && element == LOOM_SCALAR_TYPE_F64) {
            EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
            const auto key = loom_target_math_policy_constraint_key(
                policy, decision.constraint);
            EXPECT_EQ(std::string_view(key.data, key.size),
                      "math.radians.requires_binary32_evaluation");
            continue;
          }
          EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
          const auto exponential =
              element == LOOM_SCALAR_TYPE_F32 || element == LOOM_SCALAR_TYPE_F64
                  ? LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_EXPONENTIAL
                  : LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND;
          EXPECT_EQ(decision.recipe,
                    radians ? LOOM_TARGET_MATH_RECIPE_FIXED_RADIANS_F32
                            : exponential);
          EXPECT_EQ(decision.recipe_fastmath_flags, 0);
        }
      }
    }
  }
}

}  // namespace
