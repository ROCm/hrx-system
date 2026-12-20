// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amdgpu/math_policy.h"

#include <cmath>
#include <limits>

#include "iree/base/internal/math.h"
#include "iree/testing/gtest.h"
#include "loom/ir/types.h"
#include "loom/target/math_policy.h"
#include "loom/target/types.h"

namespace {

// Packet legalization owns shape changes. Native element arithmetic must not
// acquire a widening/rounding recipe solely because the vector has a tail or
// multiple dimensions.
TEST(MathPolicyTest, NativeArithmeticPreservesElementPrecision) {
  loom_target_math_policy_registry_t registry = {};
  loom_amdgpu_math_policy_registry_initialize(&registry);
  ASSERT_GT(registry.entry_count, 0);
  const loom_target_config_t config = {};
  const loom_target_bundle_t bundle = {.config = &config};
  for (iree_host_size_t i = 0; i < registry.entry_count; ++i) {
    const auto& entry = registry.entries[i];
    SCOPED_TRACE(entry.contract_set_stable_id);
    for (auto operation : {LOOM_TARGET_MATH_OP_ADDF, LOOM_TARGET_MATH_OP_SUBF,
                           LOOM_TARGET_MATH_OP_MULF}) {
      SCOPED_TRACE(operation);
      for (loom_scalar_type_t element :
           {LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_F32, LOOM_SCALAR_TYPE_F64}) {
        SCOPED_TRACE(element);
        for (auto type :
             {loom_type_scalar(element),
              loom_type_shaped_1d(LOOM_TYPE_VECTOR, element, 1, 0),
              loom_type_shaped_1d(LOOM_TYPE_VECTOR, element, 2, 0),
              loom_type_shaped_1d(LOOM_TYPE_VECTOR, element, 3, 0),
              loom_type_shaped_1d(LOOM_TYPE_VECTOR, element, 65, 0),
              loom_type_shaped_2d(LOOM_TYPE_VECTOR, element, 4, 13, 0),
              loom_type_shaped_2d(LOOM_TYPE_VECTOR, element, 3, 43, 0)}) {
          SCOPED_TRACE(loom_type_rank(type));
          const loom_target_math_query_t query = {
              .target_bundle = &bundle,
              .math_op = static_cast<loom_target_math_op_t>(operation),
              .lane_domain = loom_type_is_vector(type)
                                 ? LOOM_TARGET_MATH_LANE_DOMAIN_VECTOR
                                 : LOOM_TARGET_MATH_LANE_DOMAIN_SCALAR,
              .value_type = type,
              .element_type = element,
          };
          loom_target_math_policy_decision_t decision = {};
          loom_target_math_policy_query(entry.policy, &query, &decision);
          EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
        }
      }
    }
  }
}

// Both native instructions flush binary32 subnormal inputs and may err by one
// binary32 ULP. Check the two ends of that interval against the ordinary
// widened calculation for every finite positive source encoding.
template <typename Bits>
bool RootEstimateRoundsOnce(bool reciprocal, float (*decode)(Bits),
                            Bits (*encode)(float)) {
  constexpr uint32_t sign_bit = 1u << (std::numeric_limits<Bits>::digits - 1);
  for (uint32_t bits = 1; bits < sign_bit; ++bits) {
    const float input = decode(static_cast<Bits>(bits));
    if (!std::isfinite(input)) {
      break;
    }
    if (input < std::numeric_limits<float>::min()) {
      return false;
    }
    const double root = std::sqrt(static_cast<double>(input));
    const double exact = reciprocal ? 1.0 / root : root;
    const float rounded_root = std::sqrt(input);
    const Bits expected =
        encode(reciprocal ? 1.0f / rounded_root : rounded_root);
    const double ulp = std::ldexp(
        1.0, std::ilogb(exact) - (std::numeric_limits<float>::digits - 1));
    if (encode(static_cast<float>(exact - ulp)) != expected ||
        encode(static_cast<float>(exact + ulp)) != expected) {
      return false;
    }
  }
  return true;
}

TEST(MathPolicyTest, NarrowRootEstimateErrorFitsResultRounding) {
  loom_target_math_policy_registry_t registry = {};
  loom_amdgpu_math_policy_registry_initialize(&registry);
  ASSERT_GT(registry.entry_count, 0);
  const loom_target_config_t config = {};
  const loom_target_bundle_t bundle = {.config = &config};
  for (auto operation :
       {LOOM_TARGET_MATH_OP_SQRTF, LOOM_TARGET_MATH_OP_RSQRTF}) {
    SCOPED_TRACE(operation);
    const auto check = [&](loom_scalar_type_t element, auto decode,
                           auto encode) {
      SCOPED_TRACE(element);
      const bool exact = RootEstimateRoundsOnce(
          operation == LOOM_TARGET_MATH_OP_RSQRTF, decode, encode);
      for (iree_host_size_t i = 0; i < registry.entry_count; ++i) {
        const auto& entry = registry.entries[i];
        for (auto type :
             {loom_type_scalar(element),
              loom_type_shaped_1d(LOOM_TYPE_VECTOR, element, 3, 0)}) {
          const loom_target_math_query_t query = {
              .target_bundle = &bundle,
              .math_op = static_cast<loom_target_math_op_t>(operation),
              .lane_domain = loom_type_is_vector(type)
                                 ? LOOM_TARGET_MATH_LANE_DOMAIN_VECTOR
                                 : LOOM_TARGET_MATH_LANE_DOMAIN_SCALAR,
              .value_type = type,
              .element_type = element,
          };
          loom_target_math_policy_decision_t decision = {};
          loom_target_math_policy_query(entry.policy, &query, &decision);
          EXPECT_EQ(decision.recipe, LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND);
          EXPECT_EQ(decision.recipe_fastmath_flags,
                    exact ? LOOM_TARGET_MATH_FASTMATH_FLAG_AFN
                          : LOOM_TARGET_MATH_FASTMATH_FLAG_NONE);
        }
      }
    };
    check(LOOM_SCALAR_TYPE_F16, iree_math_f16_to_f32, iree_math_f32_to_f16);
    check(LOOM_SCALAR_TYPE_BF16, iree_math_bf16_to_f32, iree_math_f32_to_bf16);
    check(LOOM_SCALAR_TYPE_F8E4M3, iree_math_f8e4m3fn_to_f32,
          iree_math_f32_to_f8e4m3fn);
    check(LOOM_SCALAR_TYPE_F8E5M2, iree_math_f8e5m2_to_f32,
          iree_math_f32_to_f8e5m2);
  }
}

// Extreme binary32 result permitted for a one-ULP native instruction.
// Round the interval out in binary64, then in to the binary32 lattice.
float NativeEndpoint(double value, int side) {
  const double ulp =
      value == 0.0 ? 0x1p-149 : std::ldexp(1.0, std::ilogb(value) - 23);
  const double bound = std::nextafter(
      value + side * ulp, side * std::numeric_limits<double>::infinity());
  const float endpoint = static_cast<float>(bound);
  return side * (endpoint - bound) > 0
             ? std::nextafter(endpoint, static_cast<float>(value))
             : endpoint;
}

// The log2/exp2 recipe is monotone in both native results. Check its
// extremes without computing a reference cube root. Cubing either adjacent
// narrow midpoint needs at most 36 significand bits, so both comparisons
// are exact in binary64. The sign is restored after evaluating the magnitude.
TEST(MathPolicyTest, NarrowCubeRootErrorFitsResultRounding) {
  const auto check = [](auto decode, auto encode, float shift, float scale) {
    using Bits = decltype(encode(0.0f));
    constexpr uint32_t sign_bit = 1u << (std::numeric_limits<Bits>::digits - 1);
    for (uint32_t bits = 1; bits < sign_bit; ++bits) {
      const double input = decode(static_cast<Bits>(bits));
      if (!std::isfinite(input)) {
        break;
      }
      // The ordinary log2 lowering scales binary32 subnormals first.
      const int correction = input < 0x1p-126 ? 24 : 0;
      const double log_input = std::log2(std::ldexp(input, correction));
      for (int side : {-1, 1}) {
        const float logarithm =
            NativeEndpoint(log_input, side) - static_cast<float>(correction);
        const float exponent = std::fma(logarithm, 1.0f / 3.0f, shift);
        const double power = std::exp2(static_cast<double>(exponent));
        const Bits result = encode(NativeEndpoint(power, side) * scale);
        const double root = decode(result);
        const double lower =
            (decode(static_cast<Bits>(result - 1)) + root) * 0.5;
        const double upper =
            (decode(static_cast<Bits>(result + 1)) + root) * 0.5;
        ASSERT_GT(input, lower * lower * lower) << "input bits " << bits;
        ASSERT_LT(input, upper * upper * upper) << "input bits " << bits;
      }
    }
  };
  check(iree_math_f8e4m3fn_to_f32, iree_math_f32_to_f8e4m3fn, 0.0f, 1.0f);
  check(iree_math_f8e5m2_to_f32, iree_math_f32_to_f8e5m2, 0.0f, 1.0f);
  check(iree_math_f16_to_f32, iree_math_f32_to_f16, 1.0f, 0x1.000004p-1f);
  check(iree_math_bf16_to_f32, iree_math_f32_to_bf16, 0x1p-18f, 1.0f);
}

TEST(MathPolicyTest, IntegralRounding) {
  loom_target_math_policy_registry_t registry = {};
  loom_amdgpu_math_policy_registry_initialize(&registry);
  ASSERT_GT(registry.entry_count, 0);
  const loom_target_config_t config = {};
  const loom_target_bundle_t bundle = {.config = &config};
  for (iree_host_size_t i = 0; i < registry.entry_count; ++i) {
    const auto& entry = registry.entries[i];
    SCOPED_TRACE(entry.contract_set_stable_id);
    for (auto operation :
         {LOOM_TARGET_MATH_OP_CEILF, LOOM_TARGET_MATH_OP_FLOORF,
          LOOM_TARGET_MATH_OP_TRUNCF, LOOM_TARGET_MATH_OP_ROUNDEVENF,
          LOOM_TARGET_MATH_OP_ROUNDF}) {
      SCOPED_TRACE(operation);
      for (loom_scalar_type_t element :
           {LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_F32, LOOM_SCALAR_TYPE_F64,
            LOOM_SCALAR_TYPE_BF16, LOOM_SCALAR_TYPE_F8E4M3,
            LOOM_SCALAR_TYPE_F8E5M2}) {
        SCOPED_TRACE(element);
        for (auto type :
             {loom_type_scalar(element),
              loom_type_shaped_1d(LOOM_TYPE_VECTOR, element, 3, 0)}) {
          for (auto flags : {LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                             LOOM_TARGET_MATH_FASTMATH_FLAG_CONTRACT,
                             LOOM_TARGET_MATH_FASTMATH_FLAG_AFN,
                             LOOM_TARGET_MATH_FASTMATH_FLAG_FAST}) {
            SCOPED_TRACE(flags);
            const loom_target_math_query_t query = {
                .target_bundle = &bundle,
                .math_op = static_cast<loom_target_math_op_t>(operation),
                .lane_domain = loom_type_is_vector(type)
                                   ? LOOM_TARGET_MATH_LANE_DOMAIN_VECTOR
                                   : LOOM_TARGET_MATH_LANE_DOMAIN_SCALAR,
                .value_type = type,
                .element_type = element,
                .fastmath_flags =
                    static_cast<loom_target_math_fastmath_flags_t>(flags),
            };
            loom_target_math_policy_decision_t decision = {};
            loom_target_math_policy_query(entry.policy, &query, &decision);
            const bool strict_away =
                operation == LOOM_TARGET_MATH_OP_ROUNDF &&
                !(flags & LOOM_TARGET_MATH_FASTMATH_FLAG_AFN);
            if (loom_scalar_type_bitwidth(element) < 32 &&
                (element != LOOM_SCALAR_TYPE_F16 || strict_away)) {
              EXPECT_EQ(decision.recipe,
                        LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND);
            } else if (strict_away) {
              EXPECT_EQ(decision.recipe, LOOM_TARGET_MATH_RECIPE_ROUND_AWAY);
            } else {
              EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
            }
          }
        }
      }
    }
  }
}

TEST(MathPolicyTest, ExponentialAndActivationFamilies) {
  loom_target_math_policy_registry_t registry = {};
  loom_amdgpu_math_policy_registry_initialize(&registry);
  ASSERT_GT(registry.entry_count, 0);
  const loom_target_config_t config = {};
  const loom_target_bundle_t bundle = {.config = &config};
  for (iree_host_size_t i = 0; i < registry.entry_count; ++i) {
    const auto& entry = registry.entries[i];
    SCOPED_TRACE(entry.contract_set_stable_id);
    for (auto operation :
         {LOOM_TARGET_MATH_OP_EXPF, LOOM_TARGET_MATH_OP_EXP2F,
          LOOM_TARGET_MATH_OP_EXPM1F, LOOM_TARGET_MATH_OP_LOGISTICF,
          LOOM_TARGET_MATH_OP_SOFTPLUSF, LOOM_TARGET_MATH_OP_SILUF,
          LOOM_TARGET_MATH_OP_SINHF, LOOM_TARGET_MATH_OP_COSHF,
          LOOM_TARGET_MATH_OP_GELUF_TANH, LOOM_TARGET_MATH_OP_GELUF_LOGISTIC,
          LOOM_TARGET_MATH_OP_TANHF, LOOM_TARGET_MATH_OP_ASINHF,
          LOOM_TARGET_MATH_OP_ACOSHF, LOOM_TARGET_MATH_OP_ATANHF}) {
      SCOPED_TRACE(operation);
      const auto activation_recipe =
          operation == LOOM_TARGET_MATH_OP_LOGISTICF
              ? LOOM_TARGET_MATH_RECIPE_LOGISTIC_EXP2_F32
          : operation == LOOM_TARGET_MATH_OP_SOFTPLUSF
              ? LOOM_TARGET_MATH_RECIPE_SOFTPLUS_EXP2_F32
          : operation == LOOM_TARGET_MATH_OP_SILUF
              ? LOOM_TARGET_MATH_RECIPE_SILU_LOGISTIC_F32
          : operation == LOOM_TARGET_MATH_OP_GELUF_TANH
              ? LOOM_TARGET_MATH_RECIPE_GELU_TANH_F32
          : operation == LOOM_TARGET_MATH_OP_GELUF_LOGISTIC
              ? LOOM_TARGET_MATH_RECIPE_GELU_LOGISTIC_F32
          : operation == LOOM_TARGET_MATH_OP_TANHF
              ? LOOM_TARGET_MATH_RECIPE_TANH_LOGISTIC_F32
              : LOOM_TARGET_MATH_RECIPE_UNKNOWN;

      const bool inverse = operation == LOOM_TARGET_MATH_OP_ASINHF ||
                           operation == LOOM_TARGET_MATH_OP_ACOSHF ||
                           operation == LOOM_TARGET_MATH_OP_ATANHF;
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
            if (inverse ||
                activation_recipe != LOOM_TARGET_MATH_RECIPE_UNKNOWN) {
              const bool wide = element == LOOM_SCALAR_TYPE_F64;
              const bool hyperbolic =
                  inverse || operation == LOOM_TARGET_MATH_OP_TANHF;
              const bool reduced =
                  hyperbolic &&
                  (wide || !(flags & LOOM_TARGET_MATH_FASTMATH_FLAG_AFN));
              const auto recipe =
                  reduced   ? LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_HYPERBOLIC
                  : wide    ? LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_ACTIVATION
                  : inverse ? LOOM_TARGET_MATH_RECIPE_INVERSE_HYPERBOLIC_F32
                            : activation_recipe;
              EXPECT_EQ(decision.action,
                        LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
              EXPECT_EQ(decision.recipe, recipe);
              const bool direct_inverse =
                  inverse && !reduced && element == LOOM_SCALAR_TYPE_F32;
              const bool exact_division =
                  wide || reduced ||
                  (direct_inverse && operation != LOOM_TARGET_MATH_OP_ATANHF);
              const auto recipe_flags =
                  exact_division ? LOOM_TARGET_MATH_FASTMATH_FLAG_NONE
                  : inverse      ? LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP
                                 : LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP |
                                       LOOM_TARGET_MATH_FASTMATH_FLAG_AFN;
              EXPECT_EQ(decision.recipe_fastmath_flags, recipe_flags);
              if (wide || direct_inverse) {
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
            if (element == LOOM_SCALAR_TYPE_F32 &&
                operation == LOOM_TARGET_MATH_OP_EXP2F) {
              if (flags & LOOM_TARGET_MATH_FASTMATH_FLAG_AFN) {
                EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
              } else {
                EXPECT_EQ(decision.action,
                          LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
                EXPECT_EQ(decision.recipe,
                          LOOM_TARGET_MATH_RECIPE_GRADUAL_EXP2_F32);
                EXPECT_EQ(decision.recipe_fastmath_flags,
                          LOOM_TARGET_MATH_FASTMATH_FLAG_AFN);
              }
              continue;
            } else {
              EXPECT_EQ(decision.action,
                        LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
              EXPECT_EQ(
                  decision.recipe,
                  loom_scalar_type_bitwidth(element) < 32
                      ? LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND
                  : element == LOOM_SCALAR_TYPE_F32 &&
                          operation == LOOM_TARGET_MATH_OP_EXPF &&
                          (flags & LOOM_TARGET_MATH_FASTMATH_FLAG_AFN)
                      ? LOOM_TARGET_MATH_RECIPE_EXP_EXP2_F32
                      : LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_EXPONENTIAL);
            }
            EXPECT_EQ(decision.recipe_fastmath_flags, 0);
          }
        }
      }
    }
  }
}

TEST(MathPolicyTest, FullRangeRadians) {
  loom_target_math_policy_registry_t registry = {};
  loom_amdgpu_math_policy_registry_initialize(&registry);
  const loom_target_config_t config = {};
  const loom_target_bundle_t bundle = {.config = &config};
  ASSERT_GT(registry.entry_count, 0);
  for (iree_host_size_t i = 0; i < registry.entry_count; ++i) {
    const auto& entry = registry.entries[i];
    SCOPED_TRACE(entry.contract_set_stable_id);
    for (auto operation : {LOOM_TARGET_MATH_OP_SINF, LOOM_TARGET_MATH_OP_COSF,
                           LOOM_TARGET_MATH_OP_TANF}) {
      for (loom_scalar_type_t element :
           {LOOM_SCALAR_TYPE_F8E4M3, LOOM_SCALAR_TYPE_F8E5M2,
            LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_BF16, LOOM_SCALAR_TYPE_F32,
            LOOM_SCALAR_TYPE_F64}) {
        for (auto type :
             {loom_type_scalar(element),
              loom_type_shaped_1d(LOOM_TYPE_VECTOR, element, 4, 0)}) {
          for (auto flags : {LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                             LOOM_TARGET_MATH_FASTMATH_FLAG_AFN}) {
            for (uint8_t required :
                 {0, static_cast<int>(
                         LOOM_TARGET_MATH_REQUIREMENT_FLAG_PRESERVE)}) {
              const loom_target_math_query_t query = {
                  .target_bundle = &bundle,
                  .math_op = static_cast<loom_target_math_op_t>(operation),
                  .lane_domain = loom_type_is_vector(type)
                                     ? LOOM_TARGET_MATH_LANE_DOMAIN_VECTOR
                                     : LOOM_TARGET_MATH_LANE_DOMAIN_SCALAR,
                  .value_type = type,
                  .element_type = element,
                  .fastmath_flags =
                      static_cast<loom_target_math_fastmath_flags_t>(flags),
                  .requirement_flags = required,
              };
              loom_target_math_policy_decision_t decision = {};
              loom_target_math_policy_query(entry.policy, &query, &decision);
              if (element != LOOM_SCALAR_TYPE_F32 &&
                  element != LOOM_SCALAR_TYPE_F64) {
                EXPECT_EQ(decision.recipe,
                          LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND);
                continue;
              }
              const bool native_approximation =
                  element == LOOM_SCALAR_TYPE_F32 &&
                  operation != LOOM_TARGET_MATH_OP_TANF &&
                  (flags & LOOM_TARGET_MATH_FASTMATH_FLAG_AFN);
              const auto expected =
                  !native_approximation
                      ? LOOM_TARGET_MATH_RECIPE_REDUCED_RADIANS
                  : operation == LOOM_TARGET_MATH_OP_SINF
                      ? LOOM_TARGET_MATH_RECIPE_SIN_TURNS_F32
                      : LOOM_TARGET_MATH_RECIPE_COS_TURNS_F32;
              EXPECT_EQ(decision.recipe, expected);
            }
          }
        }
      }
    }
  }
}

}  // namespace
