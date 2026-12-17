// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/spirv/math_policy.h"

#include <string_view>

#include "iree/testing/gtest.h"
#include "loom/ir/types.h"
#include "loom/target/arch/spirv/features.h"
#include "loom/target/math_policy.h"
#include "loom/target/types.h"

namespace {

TEST(MathPolicyTest, TrigonometryFamily) {
  loom_target_math_policy_registry_t registry = {};
  loom_spirv_math_policy_registry_initialize(&registry);
  const auto* policy = loom_target_math_policy_registry_lookup(
      &registry, UINT64_C(0x5b86e123b2b92ba9));
  ASSERT_NE(policy, nullptr);
  const loom_target_config_t config = {
      .contract_feature_bits = LOOM_SPIRV_FEATURE_FLOAT64,
  };
  const loom_target_bundle_t bundle = {.config = &config};
  const loom_scalar_type_t elements[] = {
      LOOM_SCALAR_TYPE_F8E4M3, LOOM_SCALAR_TYPE_F8E5M2, LOOM_SCALAR_TYPE_F16,
      LOOM_SCALAR_TYPE_BF16,   LOOM_SCALAR_TYPE_F32,    LOOM_SCALAR_TYPE_F64,
  };
  const loom_target_math_op_t operations[] = {
      LOOM_TARGET_MATH_OP_SINF,      LOOM_TARGET_MATH_OP_COSF,
      LOOM_TARGET_MATH_OP_TANF,      LOOM_TARGET_MATH_OP_SINTURNSF,
      LOOM_TARGET_MATH_OP_COSTURNSF, LOOM_TARGET_MATH_OP_SINPIF,
      LOOM_TARGET_MATH_OP_COSPIF,
  };
  for (auto operation : operations) {
    SCOPED_TRACE(operation);
    for (auto element : elements) {
      SCOPED_TRACE(element);
      for (int lanes : {0, 1, 2, 3, 4, 8, 16, 32}) {
        SCOPED_TRACE(lanes);
        for (bool approximate : {false, true}) {
          SCOPED_TRACE(approximate);
          const loom_target_math_query_t query = {
              .target_bundle = &bundle,
              .math_op = operation,
              .lane_domain = lanes ? LOOM_TARGET_MATH_LANE_DOMAIN_VECTOR
                                   : LOOM_TARGET_MATH_LANE_DOMAIN_SCALAR,
              .value_type =
                  lanes ? loom_type_shaped_1d(LOOM_TYPE_VECTOR, element,
                                              loom_dim_pack_static(lanes), 0)
                        : loom_type_scalar(element),
              .element_type = element,
              .fastmath_flags = static_cast<loom_target_math_fastmath_flags_t>(
                  approximate ? LOOM_TARGET_MATH_FASTMATH_FLAG_AFN
                              : LOOM_TARGET_MATH_FASTMATH_FLAG_NONE),
          };
          loom_target_math_policy_decision_t decision = {};
          loom_target_math_policy_query(policy, &query, &decision);
          const bool tangent = operation == LOOM_TARGET_MATH_OP_TANF;
          const bool radians = tangent ||
                               operation == LOOM_TARGET_MATH_OP_SINF ||
                               operation == LOOM_TARGET_MATH_OP_COSF;
          if (radians && (tangent || !approximate) &&
              element != LOOM_SCALAR_TYPE_F64) {
            for (uint64_t features :
                 {UINT64_C(0),
                  static_cast<uint64_t>(LOOM_SPIRV_FEATURE_INT64)}) {
              SCOPED_TRACE(features);
              const loom_target_config_t word_config = {
                  .contract_feature_bits = features,
              };
              const loom_target_bundle_t word_bundle = {.config = &word_config};
              auto word_query = query;
              word_query.target_bundle = &word_bundle;
              loom_target_math_policy_decision_t word_decision = {};
              loom_target_math_policy_query(policy, &word_query,
                                            &word_decision);
              if (features) {
                EXPECT_EQ(word_decision.recipe,
                          LOOM_TARGET_MATH_RECIPE_FIXED_RADIANS_F32);
              } else {
                EXPECT_EQ(word_decision.action,
                          LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
                const auto key = loom_target_math_policy_constraint_key(
                    policy, word_decision.constraint);
                EXPECT_EQ(std::string_view(key.data, key.size),
                          "math.radians.requires_int64");
              }
            }
            continue;
          }
          if (radians && element == LOOM_SCALAR_TYPE_F64) {
            EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
            continue;
          }
          const bool native = radians && (element == LOOM_SCALAR_TYPE_F16 ||
                                          element == LOOM_SCALAR_TYPE_F32);
          if (native) {
            EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
            continue;
          }
          EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
          if (radians || (element == LOOM_SCALAR_TYPE_F32 && approximate)) {
            const auto expected =
                operation == LOOM_TARGET_MATH_OP_SINPIF
                    ? LOOM_TARGET_MATH_RECIPE_SIN_TURNS_F32
                : operation == LOOM_TARGET_MATH_OP_COSPIF
                    ? LOOM_TARGET_MATH_RECIPE_COS_TURNS_F32
                    : LOOM_TARGET_MATH_RECIPE_TRIGONOMETRIC_F32;
            EXPECT_EQ(decision.recipe, expected);
            EXPECT_EQ(decision.evaluation.accumulator_element_type,
                      LOOM_SCALAR_TYPE_F32);
          } else if (element == LOOM_SCALAR_TYPE_F32 ||
                     element == LOOM_SCALAR_TYPE_F64) {
            EXPECT_EQ(decision.recipe, LOOM_TARGET_MATH_RECIPE_FOLDED_TURNS);
            EXPECT_EQ(decision.evaluation.accumulator_element_type,
                      LOOM_SCALAR_TYPE_F64);
            const uint64_t feature_sets[] = {
                0, LOOM_SPIRV_FEATURE_INT64,
                LOOM_SPIRV_FEATURE_INT64 | LOOM_SPIRV_FEATURE_FLOAT64};
            for (uint64_t features : feature_sets) {
              SCOPED_TRACE(features);
              const loom_target_config_t word_config = {
                  .contract_feature_bits = features,
              };
              const loom_target_bundle_t word_bundle = {.config = &word_config};
              auto word_query = query;
              word_query.target_bundle = &word_bundle;
              loom_target_math_policy_decision_t word_decision = {};
              loom_target_math_policy_query(policy, &word_query,
                                            &word_decision);
              if (features & LOOM_SPIRV_FEATURE_FLOAT64) {
                EXPECT_EQ(word_decision.recipe,
                          LOOM_TARGET_MATH_RECIPE_FOLDED_TURNS);
              } else if (element == LOOM_SCALAR_TYPE_F32 &&
                         (features & LOOM_SPIRV_FEATURE_INT64)) {
                EXPECT_EQ(word_decision.recipe,
                          LOOM_TARGET_MATH_RECIPE_FIXED_TURNS_F32);
              } else {
                EXPECT_EQ(word_decision.action,
                          LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
                const auto key = loom_target_math_policy_constraint_key(
                    policy, word_decision.constraint);
                EXPECT_EQ(std::string_view(key.data, key.size),
                          element == LOOM_SCALAR_TYPE_F32
                              ? "math.turns.requires_float64_or_int64"
                              : "math.turns.requires_float64");
              }
            }
          } else {
            EXPECT_EQ(decision.recipe, LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND);
          }
          EXPECT_EQ(decision.recipe_fastmath_flags, 0);
        }
      }
    }
  }
}

TEST(MathPolicyTest, ActivationAndInverseAngleFamilies) {
  loom_target_math_policy_registry_t registry = {};
  loom_spirv_math_policy_registry_initialize(&registry);
  const auto* policy = loom_target_math_policy_registry_lookup(
      &registry, UINT64_C(0x5b86e123b2b92ba9));
  ASSERT_NE(policy, nullptr);
  const loom_target_config_t config = {};
  const loom_target_bundle_t bundle = {.config = &config};
  struct Operation {
    // Semantic operation queried with each source format and lane shape.
    loom_target_math_op_t operation;
    // Formula evaluated at binary32 for narrow and single-precision inputs.
    loom_target_math_recipe_t recipe;
    // Binary64 formula, also used for ordinary hyperbolic functions.
    loom_target_math_recipe_t f64_recipe = recipe;
  };
  const Operation operations[] = {
      {LOOM_TARGET_MATH_OP_LOGISTICF, LOOM_TARGET_MATH_RECIPE_LOGISTIC_EXP2_F32,
       LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_ACTIVATION},
      {LOOM_TARGET_MATH_OP_SILUF, LOOM_TARGET_MATH_RECIPE_SILU_LOGISTIC_F32,
       LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_ACTIVATION},
      {LOOM_TARGET_MATH_OP_SOFTPLUSF, LOOM_TARGET_MATH_RECIPE_SOFTPLUS_EXP2_F32,
       LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_ACTIVATION},
      {LOOM_TARGET_MATH_OP_GELUF_TANH, LOOM_TARGET_MATH_RECIPE_GELU_TANH_F32,
       LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_ACTIVATION},
      {LOOM_TARGET_MATH_OP_GELUF_LOGISTIC,
       LOOM_TARGET_MATH_RECIPE_GELU_LOGISTIC_F32,
       LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_ACTIVATION},
      {LOOM_TARGET_MATH_OP_ERFF, LOOM_TARGET_MATH_RECIPE_ERF},
      {LOOM_TARGET_MATH_OP_ERFCF, LOOM_TARGET_MATH_RECIPE_SCALED_ERFC},
      {LOOM_TARGET_MATH_OP_GELUF_ERF, LOOM_TARGET_MATH_RECIPE_SCALED_ERFC},
      {LOOM_TARGET_MATH_OP_ASINF, LOOM_TARGET_MATH_RECIPE_INVERSE_TRIGONOMETRY},
      {LOOM_TARGET_MATH_OP_ACOSF, LOOM_TARGET_MATH_RECIPE_INVERSE_TRIGONOMETRY},
      {LOOM_TARGET_MATH_OP_ATANF, LOOM_TARGET_MATH_RECIPE_INVERSE_TRIGONOMETRY},
      {LOOM_TARGET_MATH_OP_ATAN2F,
       LOOM_TARGET_MATH_RECIPE_INVERSE_TRIGONOMETRY},
      {LOOM_TARGET_MATH_OP_TANHF, LOOM_TARGET_MATH_RECIPE_TANH_LOGISTIC_F32,
       LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_HYPERBOLIC},
      {LOOM_TARGET_MATH_OP_ASINHF,
       LOOM_TARGET_MATH_RECIPE_INVERSE_HYPERBOLIC_F32,
       LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_HYPERBOLIC},
      {LOOM_TARGET_MATH_OP_ACOSHF,
       LOOM_TARGET_MATH_RECIPE_INVERSE_HYPERBOLIC_F32,
       LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_HYPERBOLIC},
      {LOOM_TARGET_MATH_OP_ATANHF,
       LOOM_TARGET_MATH_RECIPE_INVERSE_HYPERBOLIC_F32,
       LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_HYPERBOLIC},
  };
  const loom_scalar_type_t elements[] = {
      LOOM_SCALAR_TYPE_F8E4M3, LOOM_SCALAR_TYPE_F8E5M2, LOOM_SCALAR_TYPE_F16,
      LOOM_SCALAR_TYPE_BF16,   LOOM_SCALAR_TYPE_F32,    LOOM_SCALAR_TYPE_F64,
  };
  const loom_target_math_fastmath_flags_t fastmath_flags[] = {
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
      LOOM_TARGET_MATH_FASTMATH_FLAG_AFN,
      LOOM_TARGET_MATH_FASTMATH_FLAG_FAST,
  };
  for (const auto& operation : operations) {
    SCOPED_TRACE(operation.operation);
    const bool inverse_angle =
        operation.recipe == LOOM_TARGET_MATH_RECIPE_INVERSE_TRIGONOMETRY;
    for (auto element : elements) {
      SCOPED_TRACE(element);
      const bool wide = element == LOOM_SCALAR_TYPE_F64;
      const bool hyperbolic = operation.f64_recipe ==
                              LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_HYPERBOLIC;
      for (int shape = 0; shape < 5; ++shape) {
        SCOPED_TRACE(shape);
        const loom_target_math_lane_domain_t lane_domain =
            shape == 0 ? LOOM_TARGET_MATH_LANE_DOMAIN_SCALAR
                       : LOOM_TARGET_MATH_LANE_DOMAIN_VECTOR;
        loom_type_t value_type = loom_type_scalar(element);
        switch (shape) {
          case 1:
            value_type = loom_type_shaped_1d(LOOM_TYPE_VECTOR, element,
                                             loom_dim_pack_static(1), 0);
            break;
          case 2:
            value_type = loom_type_shaped_1d(LOOM_TYPE_VECTOR, element,
                                             loom_dim_pack_static(3), 0);
            break;
          case 3:
            value_type = loom_type_shaped_1d(LOOM_TYPE_VECTOR, element,
                                             loom_dim_pack_static(16), 0);
            break;
          case 4:
            value_type = loom_type_shaped_2d(LOOM_TYPE_VECTOR, element,
                                             loom_dim_pack_static(2),
                                             loom_dim_pack_static(3), 0);
            break;
          default:
            break;
        }
        for (auto flags : fastmath_flags) {
          SCOPED_TRACE(flags);
          const loom_target_math_query_t query = {
              .target_bundle = &bundle,
              .math_op = operation.operation,
              .lane_domain = lane_domain,
              .value_type = value_type,
              .element_type = element,
              .fastmath_flags = flags,
          };
          loom_target_math_policy_decision_t decision = {};
          loom_target_math_policy_query(policy, &query, &decision);
          const bool reduced =
              hyperbolic && !(flags & LOOM_TARGET_MATH_FASTMATH_FLAG_AFN);
          const auto recipe =
              wide || reduced ? operation.f64_recipe : operation.recipe;
          EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
          EXPECT_EQ(decision.recipe, recipe);
          if (wide) {
            EXPECT_EQ(decision.recipe_fastmath_flags,
                      inverse_angle ? LOOM_TARGET_MATH_FASTMATH_FLAG_AFN
                                    : LOOM_TARGET_MATH_FASTMATH_FLAG_NONE);
            EXPECT_EQ(decision.evaluation.kind,
                      LOOM_TARGET_MATH_EVALUATION_SOURCE);
            continue;
          }
          const bool inverse =
              recipe == LOOM_TARGET_MATH_RECIPE_INVERSE_HYPERBOLIC_F32;
          EXPECT_EQ(decision.recipe_fastmath_flags,
                    reduced || inverse
                        ? LOOM_TARGET_MATH_FASTMATH_FLAG_NONE
                        : LOOM_TARGET_MATH_FASTMATH_FLAG_AFN |
                              LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP);
          EXPECT_EQ(decision.evaluation.accumulator_element_type,
                    LOOM_SCALAR_TYPE_F32);
          EXPECT_EQ(decision.evaluation.kind,
                    inverse && element == LOOM_SCALAR_TYPE_F32
                        ? LOOM_TARGET_MATH_EVALUATION_SOURCE
                        : LOOM_TARGET_MATH_EVALUATION_WIDENED);
        }
      }
    }
  }
}

TEST(MathPolicyTest, BinaryArithmeticFamily) {
  loom_target_math_policy_registry_t registry = {};
  loom_spirv_math_policy_registry_initialize(&registry);
  const auto* policy = loom_target_math_policy_registry_lookup(
      &registry, UINT64_C(0x5b86e123b2b92ba9));
  ASSERT_NE(policy, nullptr);
  const loom_target_config_t config = {
      .contract_feature_bits = LOOM_SPIRV_FEATURE_INT8,
  };
  const loom_target_config_t storage_only_config = {
      .contract_feature_bits = LOOM_SPIRV_FEATURE_STORAGE_BUFFER_8BIT_ACCESS,
  };
  const loom_target_bundle_t storage_only = {.config = &storage_only_config};
  const loom_target_bundle_t bundle = {.config = &config};
  for (loom_scalar_type_t type = LOOM_SCALAR_TYPE_F8E4M3;
       type <= LOOM_SCALAR_TYPE_F64; ++type) {
    SCOPED_TRACE(type);
    for (int lanes : {0, 1, 3, 8}) {
      SCOPED_TRACE(lanes);
      for (auto operation : {LOOM_TARGET_MATH_OP_ADDF, LOOM_TARGET_MATH_OP_SUBF,
                             LOOM_TARGET_MATH_OP_MULF, LOOM_TARGET_MATH_OP_DIVF,
                             LOOM_TARGET_MATH_OP_REMF}) {
        SCOPED_TRACE(operation);
        loom_target_math_query_t query = {
            .target_bundle = &bundle,
            .math_op = operation,
            .lane_domain = lanes ? LOOM_TARGET_MATH_LANE_DOMAIN_VECTOR
                                 : LOOM_TARGET_MATH_LANE_DOMAIN_SCALAR,
            .value_type =
                lanes ? loom_type_shaped_1d(LOOM_TYPE_VECTOR, type,
                                            loom_dim_pack_static(lanes), 0)
                      : loom_type_scalar(type),
            .element_type = type,
        };
        loom_target_math_policy_decision_t decision = {};
        loom_target_math_policy_query(policy, &query, &decision);
        const bool remainder = operation == LOOM_TARGET_MATH_OP_REMF;
        const bool native = !remainder && (type == LOOM_SCALAR_TYPE_F16 ||
                                           type == LOOM_SCALAR_TYPE_F32 ||
                                           type == LOOM_SCALAR_TYPE_F64);
        EXPECT_EQ(decision.action,
                  native ? LOOM_TARGET_MATH_POLICY_ACTION_KEEP
                         : LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
        if (remainder) {
          EXPECT_EQ(decision.recipe, LOOM_TARGET_MATH_RECIPE_REMAINDER_U32);
        } else if (type == LOOM_SCALAR_TYPE_BF16) {
          EXPECT_EQ(decision.recipe, LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND);
        } else if (!native) {
          EXPECT_EQ(decision.recipe,
                    LOOM_TARGET_MATH_RECIPE_FP8_FINITE_ARITHMETIC);
        }
        const auto supported_action = decision.action;
        query.target_bundle = &storage_only;
        loom_target_math_policy_query(policy, &query, &decision);
        if (operation != LOOM_TARGET_MATH_OP_REMF &&
            (type == LOOM_SCALAR_TYPE_F8E4M3 ||
             type == LOOM_SCALAR_TYPE_F8E5M2)) {
          EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
        } else {
          EXPECT_EQ(decision.action, supported_action);
        }
      }
    }
  }
}

TEST(MathPolicyTest, Fp8SpecialValuesAndQuotientRounding) {
  loom_target_math_policy_registry_t registry = {};
  loom_spirv_math_policy_registry_initialize(&registry);
  const auto* policy = loom_target_math_policy_registry_lookup(
      &registry, UINT64_C(0x5b86e123b2b92ba9));
  ASSERT_NE(policy, nullptr);
  constexpr uint64_t kPreserve =
      LOOM_SPIRV_FEATURE_FLOAT32_SIGNED_ZERO_INF_NAN_PRESERVE;
  constexpr uint8_t kRelaxed = LOOM_TARGET_MATH_FASTMATH_FLAG_NNAN |
                               LOOM_TARGET_MATH_FASTMATH_FLAG_NINF |
                               LOOM_TARGET_MATH_FASTMATH_FLAG_NSZ;
  constexpr auto kFinite = LOOM_TARGET_MATH_RECIPE_FP8_FINITE_ARITHMETIC;
  constexpr auto kWide = LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND;
  constexpr auto kQuotient = LOOM_TARGET_MATH_RECIPE_FP8_QUOTIENT_F32;
  constexpr auto kRemainder = LOOM_TARGET_MATH_RECIPE_REMAINDER_U32;
  struct {
    // Additional float controls available for the widened operation.
    uint64_t controls;
    // Permissions on the source operation.
    loom_target_math_fastmath_flags_t permissions;
    // Selected recipes for add/subtract/multiply, divide, and remainder.
    loom_target_math_recipe_t recipes[3];
  } cases[] = {
      {0,
       LOOM_TARGET_MATH_FASTMATH_FLAG_CONTRACT,
       {kFinite, kFinite, kRemainder}},
      {0, LOOM_TARGET_MATH_FASTMATH_FLAG_NNAN, {kFinite, kFinite, kRemainder}},
      {0, kRelaxed, {kWide, kQuotient, kRemainder}},
      {kPreserve, 0, {kWide, kQuotient, kRemainder}},
      {kPreserve,
       LOOM_TARGET_MATH_FASTMATH_FLAG_FAST,
       {kWide, kQuotient, kRemainder}},
  };
  constexpr loom_target_math_op_t kOperations[] = {
      LOOM_TARGET_MATH_OP_ADDF, LOOM_TARGET_MATH_OP_SUBF,
      LOOM_TARGET_MATH_OP_MULF, LOOM_TARGET_MATH_OP_DIVF,
      LOOM_TARGET_MATH_OP_REMF};
  for (const auto& row : cases) {
    SCOPED_TRACE(row.controls);
    SCOPED_TRACE(+row.permissions);
    const loom_target_config_t config = {
        .contract_feature_bits = LOOM_SPIRV_FEATURE_INT8 | row.controls,
    };
    const loom_target_bundle_t bundle = {.config = &config};
    for (const auto op : kOperations) {
      SCOPED_TRACE(+op);
      for (const auto type :
           {LOOM_SCALAR_TYPE_F8E4M3, LOOM_SCALAR_TYPE_F8E5M2}) {
        SCOPED_TRACE(type);
        for (int lanes : {0, 1, 3, 8}) {
          SCOPED_TRACE(lanes);
          const loom_target_math_query_t query = {
              .target_bundle = &bundle,
              .math_op = op,
              .lane_domain = lanes ? LOOM_TARGET_MATH_LANE_DOMAIN_VECTOR
                                   : LOOM_TARGET_MATH_LANE_DOMAIN_SCALAR,
              .value_type =
                  lanes ? loom_type_shaped_1d(LOOM_TYPE_VECTOR, type,
                                              loom_dim_pack_static(lanes), 0)
                        : loom_type_scalar(type),
              .element_type = static_cast<loom_scalar_type_t>(type),
              .fastmath_flags = row.permissions,
          };
          loom_target_math_policy_decision_t decision = {};
          loom_target_math_policy_query(policy, &query, &decision);
          EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
          const size_t family = op == LOOM_TARGET_MATH_OP_DIVF   ? 1
                                : op == LOOM_TARGET_MATH_OP_REMF ? 2
                                                                 : 0;
          EXPECT_EQ(decision.recipe, row.recipes[family]);
        }
      }
    }
  }
}

TEST(MathPolicyTest, ExponentialFamily) {
  loom_target_math_policy_registry_t registry = {};
  loom_spirv_math_policy_registry_initialize(&registry);
  ASSERT_GT(registry.entry_count, 0);
  const loom_target_config_t config = {};
  const loom_target_bundle_t bundle = {.config = &config};
  for (iree_host_size_t i = 0; i < registry.entry_count; ++i) {
    const auto& entry = registry.entries[i];
    SCOPED_TRACE(entry.contract_set_stable_id);
    for (auto operation :
         {LOOM_TARGET_MATH_OP_EXPF, LOOM_TARGET_MATH_OP_EXP2F,
          LOOM_TARGET_MATH_OP_EXPM1F, LOOM_TARGET_MATH_OP_SINHF,
          LOOM_TARGET_MATH_OP_COSHF}) {
      SCOPED_TRACE(operation);
      for (auto element : {LOOM_SCALAR_TYPE_F8E4M3, LOOM_SCALAR_TYPE_F8E5M2,
                           LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_BF16,
                           LOOM_SCALAR_TYPE_F32, LOOM_SCALAR_TYPE_F64}) {
        SCOPED_TRACE(element);
        for (int lanes : {0, 1, 2, 3, 4, 8, 16, 32, 65}) {
          SCOPED_TRACE(lanes);
          for (auto flags : {LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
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
            loom_target_math_policy_query(entry.policy, &query, &decision);
            if (element == LOOM_SCALAR_TYPE_F32 &&
                (operation == LOOM_TARGET_MATH_OP_EXP2F ||
                 operation == LOOM_TARGET_MATH_OP_EXPF) &&
                (flags & LOOM_TARGET_MATH_FASTMATH_FLAG_AFN)) {
              EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
            } else {
              EXPECT_EQ(decision.action,
                        LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
              EXPECT_EQ(
                  decision.recipe,
                  loom_scalar_type_bitwidth(element) < 32
                      ? LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND
                      : LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_EXPONENTIAL);
            }
            EXPECT_EQ(decision.recipe_fastmath_flags, 0);
          }
        }
      }
    }
  }
}

}  // namespace
