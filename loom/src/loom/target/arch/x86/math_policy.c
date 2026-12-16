// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/x86/math_policy.h"

#include <stddef.h>

#include "loom/target/arch/x86/feature_bits.h"
#include "loom/transforms/math/library/sincos.h"

enum loom_x86_math_policy_feature_bits_e {
  LOOM_X86_MATH_POLICY_FEATURE_NONE = 0u,
  LOOM_X86_MATH_POLICY_FEATURE_AVX2 = 1u << 0,
  LOOM_X86_MATH_POLICY_FEATURE_AVX512 = 1u << 1,
  LOOM_X86_MATH_POLICY_FEATURE_TARGET_FP16 = 1u << 2,
};

enum loom_x86_math_feature_class_e {
  LOOM_X86_MATH_FEATURE_CLASS_NONE = 0,
  LOOM_X86_MATH_FEATURE_CLASS_AVX2 = 1,
  LOOM_X86_MATH_FEATURE_CLASS_AVX512 = 2,
  LOOM_X86_MATH_FEATURE_CLASS_TARGET_FP16 = 3,
  LOOM_X86_MATH_FEATURE_CLASS_TARGET_FP16_VL = 4,
};

static const loom_target_math_policy_feature_bits_t
    kX86MathPolicyFeatureMasks[] = {
        [LOOM_X86_MATH_FEATURE_CLASS_AVX2 - 1] =
            LOOM_X86_MATH_POLICY_FEATURE_AVX2,
        [LOOM_X86_MATH_FEATURE_CLASS_AVX512 - 1] =
            LOOM_X86_MATH_POLICY_FEATURE_AVX512,
        [LOOM_X86_MATH_FEATURE_CLASS_TARGET_FP16 - 1] =
            LOOM_X86_MATH_POLICY_FEATURE_TARGET_FP16,
        [LOOM_X86_MATH_FEATURE_CLASS_TARGET_FP16_VL - 1] =
            LOOM_X86_MATH_POLICY_FEATURE_TARGET_FP16,
};

static const uint64_t kX86MathTargetFeatureMasks[] = {
    [LOOM_X86_MATH_FEATURE_CLASS_AVX2 - 1] = 0,
    [LOOM_X86_MATH_FEATURE_CLASS_AVX512 - 1] = 0,
    [LOOM_X86_MATH_FEATURE_CLASS_TARGET_FP16 - 1] =
        LOOM_X86_FEATURE_AVX512_FP16,
    [LOOM_X86_MATH_FEATURE_CLASS_TARGET_FP16_VL - 1] =
        LOOM_X86_FEATURE_AVX512_FP16 | LOOM_X86_FEATURE_AVX512_VL,
};

#define LOOM_X86_MATH_CONSTRAINTS(_)                                         \
  _(RECIPE_EXTENDED_POWER, recipe_extended_power,                            \
    "math.recipe.extended_power")                                            \
  _(ACTIVATION_EXACT_F32, activation_exact_f32, "math.activation.exact_f32") \
  _(ELEMENT_F32, element_f32, "math.element.f32")                            \
  _(ELEMENT_NATIVE_FLOAT, element_native_float, "math.element.native_float") \
  _(OP_NATIVE_FLOAT, op_native_float, "math.op.native_float")                \
  _(OP_NATIVE_RSQRT_ESTIMATE, op_native_rsqrt_estimate,                      \
    "math.op.native_rsqrt_estimate")                                         \
  _(OP_SUPPORTED, op_supported, "math.op.supported")                         \
  _(RECIPE_REMAINDER_U32, recipe_remainder_u32, "math.recipe.remainder_u32") \
  _(RECIPE_REMAINDER_U64, recipe_remainder_u64, "math.recipe.remainder_u64") \
  _(RECIPE_WIDEN_F32_ROUND, recipe_widen_f32_round,                          \
    "math.recipe.widen_f32_round")                                           \
  _(RECIPE_ROUND_AWAY, recipe_round_away, "math.recipe.round_away")          \
  _(RECIPE_APPROXIMATE_COS_TURNS_F32, recipe_approximate_cos_turns_f32,      \
    "math.recipe.approximate_cos_turns_f32")                                 \
  _(RECIPE_APPROXIMATE_EXP2_F32, recipe_approximate_exp2_f32,                \
    "math.recipe.approximate_exp2_f32")                                      \
  _(RECIPE_RANGE_REDUCED_EXPONENTIAL, recipe_range_reduced_exponential,      \
    "math.recipe.range_reduced_exponential")                                 \
  _(RECIPE_FOLDED_TURNS, recipe_folded_turns, "math.recipe.folded_turns")    \
  _(RECIPE_REDUCED_RADIANS, recipe_reduced_radians,                          \
    "math.recipe.reduced_radians")                                           \
  _(RECIPE_RANGE_REDUCED_LOGARITHM, recipe_range_reduced_logarithm,          \
    "math.recipe.range_reduced_logarithm")                                   \
  _(RECIPE_APPROXIMATE_SIN_TURNS_F32, recipe_approximate_sin_turns_f32,      \
    "math.recipe.approximate_sin_turns_f32")                                 \
  _(RECIPE_COS_TURNS_F32, recipe_cos_turns_f32, "math.recipe.cos_turns_f32") \
  _(RECIPE_EXP_EXP2_F32, recipe_exp_exp2_f32, "math.recipe.exp_exp2_f32")    \
  _(RECIPE_INVERSE_TRIGONOMETRY, recipe_inverse_trigonometry,                \
    "math.recipe.inverse_trigonometry")                                      \
  _(RECIPE_ERF, recipe_erf, "math.recipe.erf")                               \
  _(RECIPE_SCALED_ERFC, recipe_scaled_erfc, "math.recipe.scaled_erfc")       \
  _(RECIPE_GELU_LOGISTIC_F32, recipe_gelu_logistic_f32,                      \
    "math.recipe.gelu_logistic_f32")                                         \
  _(RECIPE_GELU_TANH_F32, recipe_gelu_tanh_f32, "math.recipe.gelu_tanh_f32") \
  _(RECIPE_LOGISTIC_EXP2_F32, recipe_logistic_exp2_f32,                      \
    "math.recipe.logistic_exp2_f32")                                         \
  _(RECIPE_RSQRT_NEWTON_ONE, recipe_rsqrt_newton_one,                        \
    "math.recipe.rsqrt_newton_one")                                          \
  _(RECIPE_RSQRT_NEWTON_TWO, recipe_rsqrt_newton_two,                        \
    "math.recipe.rsqrt_newton_two")                                          \
  _(RECIPE_RSQRT_SQRT_DIV, recipe_rsqrt_sqrt_div,                            \
    "math.recipe.rsqrt_sqrt_div")                                            \
  _(RECIPE_SILU_LOGISTIC_F32, recipe_silu_logistic_f32,                      \
    "math.recipe.silu_logistic_f32")                                         \
  _(RECIPE_SIN_TURNS_F32, recipe_sin_turns_f32, "math.recipe.sin_turns_f32") \
  _(RECIPE_TANH_RATIONAL_F32, recipe_tanh_rational_f32,                      \
    "math.recipe.tanh_rational_f32")                                         \
  _(ACTIVATION_AFN, activation_afn, "math.activation.afn")                   \
  _(INVERSE_HYPERBOLIC_AFN, inverse_hyperbolic_afn,                          \
    "math.inverse_hyperbolic.afn")                                           \
  _(INVERSE_HYPERBOLIC_F32_EVALUATION, inverse_hyperbolic_f32_evaluation,    \
    "math.inverse_hyperbolic.f32_evaluation")                                \
  _(RECIPE_INVERSE_HYPERBOLIC_F32, recipe_inverse_hyperbolic_f32,            \
    "math.recipe.inverse_hyperbolic_f32")

enum loom_x86_math_constraint_e {
  LOOM_X86_MATH_CONSTRAINT_NONE = 0,
#define LOOM_X86_MATH_CONSTRAINT_ENUM(name, field, value) \
  LOOM_X86_MATH_CONSTRAINT_##name,
  LOOM_X86_MATH_CONSTRAINTS(LOOM_X86_MATH_CONSTRAINT_ENUM)
#undef LOOM_X86_MATH_CONSTRAINT_ENUM
      LOOM_X86_MATH_CONSTRAINT_COUNT_,
};

typedef struct loom_x86_math_constraint_strings_t {
#define LOOM_X86_MATH_CONSTRAINT_FIELD(name, field, value) \
  char field[sizeof(value)];
  LOOM_X86_MATH_CONSTRAINTS(LOOM_X86_MATH_CONSTRAINT_FIELD)
#undef LOOM_X86_MATH_CONSTRAINT_FIELD
} loom_x86_math_constraint_strings_t;

static const loom_x86_math_constraint_strings_t kX86MathConstraintStrings = {
#define LOOM_X86_MATH_CONSTRAINT_VALUE(name, field, value) .field = value,
    LOOM_X86_MATH_CONSTRAINTS(LOOM_X86_MATH_CONSTRAINT_VALUE)
#undef LOOM_X86_MATH_CONSTRAINT_VALUE
};

static const loom_string_ref_t
    kX86MathConstraints[LOOM_X86_MATH_CONSTRAINT_COUNT_ - 1] = {
#define LOOM_X86_MATH_CONSTRAINT_REF(name, field, value)                      \
  [LOOM_X86_MATH_CONSTRAINT_##name - 1] =                                     \
      LOOM_STRING_REF(0, offsetof(loom_x86_math_constraint_strings_t, field), \
                      sizeof(value) - 1),
        LOOM_X86_MATH_CONSTRAINTS(LOOM_X86_MATH_CONSTRAINT_REF)
#undef LOOM_X86_MATH_CONSTRAINT_REF
};

#undef LOOM_X86_MATH_CONSTRAINTS

enum loom_x86_math_evaluation_e {
  LOOM_X86_MATH_EVALUATION_WIDENED_F64 = 1,
  LOOM_X86_MATH_EVALUATION_WIDENED_F32,
};

static const loom_target_math_evaluation_t kX86MathEvaluations[] = {
    [LOOM_X86_MATH_EVALUATION_WIDENED_F64 - 1] =
        {
            .kind = LOOM_TARGET_MATH_EVALUATION_WIDENED,
            .accumulator_element_type = LOOM_SCALAR_TYPE_F64,
        },
    [LOOM_X86_MATH_EVALUATION_WIDENED_F32 - 1] =
        {
            .kind = LOOM_TARGET_MATH_EVALUATION_WIDENED,
            .accumulator_element_type = LOOM_SCALAR_TYPE_F32,
        },
};

#define LOOM_X86_MATH_DIRECT_RULE(element_types_, required_fastmath_flags_,   \
                                  recipe_, native_required_fastmath_flags_,   \
                                  constraint_, permission_constraint_)        \
  LOOM_TARGET_MATH_POLICY_DIRECT_RULE(                                        \
      element_types_, LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,                   \
      required_fastmath_flags_, recipe_, LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, \
      native_required_fastmath_flags_, 0, constraint_, permission_constraint_)

#define LOOM_X86_MATH_APPROXIMATE_RULE(op_, recipe_, recipe_constraint_,      \
                                       exact_constraint_)                     \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_X86_MATH_DIRECT_RULE(                    \
      LOOM_SCALAR_TYPE_SET_F32, LOOM_TARGET_MATH_FASTMATH_FLAG_AFN,           \
      LOOM_TARGET_MATH_RECIPE_##recipe_, LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, \
      LOOM_X86_MATH_CONSTRAINT_##recipe_constraint_,                          \
      LOOM_X86_MATH_CONSTRAINT_##exact_constraint_)

#define LOOM_X86_MATH_F32_RECIPE_RULE(op_, recipe_, required_, permission_)   \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_TARGET_MATH_POLICY_DIRECT_RULE(          \
      LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_FLOAT_LE16,             \
      LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,                                   \
      LOOM_TARGET_MATH_FASTMATH_FLAG_##required_,                             \
      LOOM_TARGET_MATH_RECIPE_##recipe_, LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                                    \
      LOOM_X86_MATH_EVALUATION_WIDENED_F32,                                   \
      LOOM_X86_MATH_CONSTRAINT_RECIPE_##recipe_,                              \
      LOOM_X86_MATH_CONSTRAINT_##permission_)

#define LOOM_X86_MATH_REJECT_F32_RULE(op_, constraint_)              \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_X86_MATH_DIRECT_RULE(           \
      LOOM_SCALAR_TYPE_SET_F32, LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, \
      LOOM_TARGET_MATH_POLICY_RECIPE_REJECT,                         \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                           \
      LOOM_X86_MATH_CONSTRAINT_##constraint_, LOOM_X86_MATH_CONSTRAINT_NONE)

static const loom_target_math_policy_direct_rule_t
    kX86MathDirectRules[LOOM_TARGET_MATH_OP_COUNT] = {
        [LOOM_TARGET_MATH_OP_REMF] = LOOM_X86_MATH_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_FLOAT & ~LOOM_SCALAR_TYPE_SET_F16,
            LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
            LOOM_TARGET_MATH_RECIPE_REMAINDER_U32,
            LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
            LOOM_X86_MATH_CONSTRAINT_RECIPE_REMAINDER_U32,
            LOOM_X86_MATH_CONSTRAINT_NONE),
#define LOOM_X86_MATH_NATIVE_RULE(op_)                                      \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_X86_MATH_DIRECT_RULE(                  \
      LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64,                  \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, LOOM_TARGET_MATH_RECIPE_UNKNOWN, \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                                  \
      LOOM_X86_MATH_CONSTRAINT_OP_NATIVE_FLOAT, LOOM_X86_MATH_CONSTRAINT_NONE)
        LOOM_X86_MATH_NATIVE_RULE(ADDF),
        LOOM_X86_MATH_NATIVE_RULE(SUBF),
        LOOM_X86_MATH_NATIVE_RULE(MULF),
        LOOM_X86_MATH_NATIVE_RULE(DIVF),
        LOOM_X86_MATH_NATIVE_RULE(SQRTF),
        LOOM_X86_MATH_NATIVE_RULE(CEILF),
        LOOM_X86_MATH_NATIVE_RULE(FLOORF),
        LOOM_X86_MATH_NATIVE_RULE(ROUNDEVENF),
        LOOM_X86_MATH_NATIVE_RULE(TRUNCF),
#undef LOOM_X86_MATH_NATIVE_RULE
        [LOOM_TARGET_MATH_OP_RSQRTF] = LOOM_X86_MATH_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_F32,
            LOOM_TARGET_MATH_FASTMATH_FLAG_AFN |
                LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP,
            LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
            LOOM_X86_MATH_CONSTRAINT_OP_NATIVE_RSQRT_ESTIMATE,
            LOOM_X86_MATH_CONSTRAINT_NONE),
        LOOM_X86_MATH_APPROXIMATE_RULE(LOGISTICF, LOGISTIC_EXP2_F32,
                                       RECIPE_LOGISTIC_EXP2_F32,
                                       ACTIVATION_EXACT_F32),
        LOOM_X86_MATH_F32_RECIPE_RULE(ASINF, INVERSE_TRIGONOMETRY, NONE, NONE),
        LOOM_X86_MATH_F32_RECIPE_RULE(ACOSF, INVERSE_TRIGONOMETRY, NONE, NONE),
        LOOM_X86_MATH_F32_RECIPE_RULE(ATANF, INVERSE_TRIGONOMETRY, NONE, NONE),
        LOOM_X86_MATH_F32_RECIPE_RULE(ATAN2F, INVERSE_TRIGONOMETRY, NONE, NONE),
        LOOM_X86_MATH_F32_RECIPE_RULE(ERFF, ERF, NONE, NONE),
        LOOM_X86_MATH_F32_RECIPE_RULE(ERFCF, SCALED_ERFC, NONE, NONE),
        LOOM_X86_MATH_F32_RECIPE_RULE(GELUF_ERF, SCALED_ERFC, NONE, NONE),
        LOOM_X86_MATH_F32_RECIPE_RULE(SILUF, SILU_LOGISTIC_F32, AFN,
                                      ACTIVATION_AFN),
        LOOM_X86_MATH_APPROXIMATE_RULE(EXPF, EXP_EXP2_F32, RECIPE_EXP_EXP2_F32,
                                       NONE),
        LOOM_X86_MATH_F32_RECIPE_RULE(GELUF_TANH, GELU_TANH_F32, AFN,
                                      ACTIVATION_AFN),
        LOOM_X86_MATH_F32_RECIPE_RULE(GELUF_LOGISTIC, GELU_LOGISTIC_F32, AFN,
                                      ACTIVATION_AFN),
        LOOM_X86_MATH_APPROXIMATE_RULE(SINF, SIN_TURNS_F32,
                                       RECIPE_SIN_TURNS_F32, NONE),
        LOOM_X86_MATH_APPROXIMATE_RULE(SINPIF, SIN_TURNS_F32,
                                       RECIPE_SIN_TURNS_F32, NONE),
        LOOM_X86_MATH_APPROXIMATE_RULE(COSF, COS_TURNS_F32,
                                       RECIPE_COS_TURNS_F32, NONE),
        LOOM_X86_MATH_APPROXIMATE_RULE(COSPIF, COS_TURNS_F32,
                                       RECIPE_COS_TURNS_F32, NONE),
        LOOM_X86_MATH_APPROXIMATE_RULE(SINTURNSF, APPROXIMATE_SIN_TURNS_F32,
                                       RECIPE_APPROXIMATE_SIN_TURNS_F32, NONE),
        LOOM_X86_MATH_APPROXIMATE_RULE(COSTURNSF, APPROXIMATE_COS_TURNS_F32,
                                       RECIPE_APPROXIMATE_COS_TURNS_F32, NONE),
        LOOM_X86_MATH_F32_RECIPE_RULE(TANHF, TANH_RATIONAL_F32, AFN,
                                      ACTIVATION_AFN),
        LOOM_X86_MATH_APPROXIMATE_RULE(EXP2F, APPROXIMATE_EXP2_F32,
                                       RECIPE_APPROXIMATE_EXP2_F32, NONE),
        LOOM_X86_MATH_REJECT_F32_RULE(SOFTPLUSF, OP_SUPPORTED),
#define LOOM_X86_MATH_LOGARITHM_RULE(op_)                      \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_X86_MATH_DIRECT_RULE(     \
      LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64,     \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                     \
      LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_LOGARITHM,         \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                     \
      LOOM_X86_MATH_CONSTRAINT_RECIPE_RANGE_REDUCED_LOGARITHM, \
      LOOM_X86_MATH_CONSTRAINT_NONE)
        LOOM_X86_MATH_LOGARITHM_RULE(LOGF),
        LOOM_X86_MATH_LOGARITHM_RULE(LOG2F),
        LOOM_X86_MATH_LOGARITHM_RULE(LOG10F),
        LOOM_X86_MATH_LOGARITHM_RULE(LOG1PF),
#undef LOOM_X86_MATH_LOGARITHM_RULE
#define LOOM_X86_MATH_INVERSE_RULE(op_)                         \
  LOOM_X86_MATH_APPROXIMATE_RULE(op_, INVERSE_HYPERBOLIC_F32,   \
                                 RECIPE_INVERSE_HYPERBOLIC_F32, \
                                 INVERSE_HYPERBOLIC_AFN)
        LOOM_X86_MATH_INVERSE_RULE(ASINHF),
        LOOM_X86_MATH_INVERSE_RULE(ACOSHF),
        LOOM_X86_MATH_INVERSE_RULE(ATANHF),
#undef LOOM_X86_MATH_INVERSE_RULE
        [LOOM_TARGET_MATH_OP_POWF] = LOOM_X86_MATH_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_FLOAT, LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
            LOOM_TARGET_MATH_RECIPE_EXTENDED_POWER,
            LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
            LOOM_X86_MATH_CONSTRAINT_RECIPE_EXTENDED_POWER,
            LOOM_X86_MATH_CONSTRAINT_NONE),
        [LOOM_TARGET_MATH_OP_ROUNDF] = LOOM_X86_MATH_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64,
            LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
            LOOM_TARGET_MATH_RECIPE_ROUND_AWAY,
            LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
            LOOM_X86_MATH_CONSTRAINT_RECIPE_ROUND_AWAY,
            LOOM_X86_MATH_CONSTRAINT_NONE),
};

#undef LOOM_X86_MATH_REJECT_F32_RULE
#undef LOOM_X86_MATH_F32_RECIPE_RULE
#undef LOOM_X86_MATH_APPROXIMATE_RULE
#undef LOOM_X86_MATH_DIRECT_RULE

#define LOOM_X86_MATH_MATCH(element_types_, lane_domains_, shape_,    \
                            minimum_lane_count_, maximum_lane_count_, \
                            required_fastmath_flags_, feature_class_) \
  {                                                                   \
      .element_types = (element_types_),                              \
      .minimum_lane_count = (minimum_lane_count_),                    \
      .maximum_lane_count = (maximum_lane_count_),                    \
      .lane_domains = (lane_domains_),                                \
      .shape = (shape_),                                              \
      .required_fastmath_flags = (required_fastmath_flags_),          \
      .feature_class = (feature_class_),                              \
  }

enum loom_x86_math_rule_e {
  LOOM_X86_MATH_RULE_F16_REMAINDER = 0,
  // Native/widen and widen/folded turns form overlapping two-rule spans.
  LOOM_X86_MATH_RULE_NATIVE_FP16,
  LOOM_X86_MATH_RULE_WIDEN_NARROW,
  LOOM_X86_MATH_RULE_FOLDED_TURNS,
  LOOM_X86_MATH_RULE_REDUCED_RADIANS,
  LOOM_X86_MATH_RULE_RSQRT_ESTIMATE_F64,
  LOOM_X86_MATH_RULE_RSQRT_ESTIMATE_F16,
  LOOM_X86_MATH_RULE_RSQRT_REFINE_F32,
  LOOM_X86_MATH_RULE_RSQRT_REFINE_F64,
  LOOM_X86_MATH_RULE_RSQRT_REWRITE_F32,
  LOOM_X86_MATH_RULE_RSQRT_REWRITE_F64_NATIVE,
  LOOM_X86_MATH_RULE_RSQRT_REWRITE_F64,
  // Narrow roots and exponentials share the final f32 evaluation boundary.
  LOOM_X86_MATH_RULE_ROOT_EXP_WIDEN,
  LOOM_X86_MATH_RULE_EXPONENTIAL,
  LOOM_X86_MATH_RULE_INVERSE_NARROW,
  LOOM_X86_MATH_RULE_INVERSE_TRIGONOMETRY_F64,
  LOOM_X86_MATH_RULE_ERF_F64,
  LOOM_X86_MATH_RULE_SCALED_ERFC_F64,
  LOOM_X86_MATH_RULE_COUNT_,
};

static const loom_target_math_policy_rule_t
    kX86MathRules[LOOM_X86_MATH_RULE_COUNT_] = {
#define LOOM_X86_MATH_F64_RECIPE_RULE(recipe_, flags_)                  \
  [LOOM_X86_MATH_RULE_##recipe_##_F64] = {                              \
      .match = {.element_types = LOOM_SCALAR_TYPE_SET_F64,              \
                .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL},  \
      .recipe = LOOM_TARGET_MATH_RECIPE_##recipe_,                      \
      .recipe_fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_##flags_, \
      .decision_constraint = LOOM_X86_MATH_CONSTRAINT_RECIPE_##recipe_, \
  }
        LOOM_X86_MATH_F64_RECIPE_RULE(INVERSE_TRIGONOMETRY, NONE),
        LOOM_X86_MATH_F64_RECIPE_RULE(ERF, NONE),
        LOOM_X86_MATH_F64_RECIPE_RULE(SCALED_ERFC, NONE),
#undef LOOM_X86_MATH_F64_RECIPE_RULE
        [LOOM_X86_MATH_RULE_F16_REMAINDER] =
            {
                .match =
                    LOOM_X86_MATH_MATCH(LOOM_SCALAR_TYPE_SET_F16,
                                        LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                                        LOOM_TARGET_MATH_POLICY_SHAPE_ANY, 0, 0,
                                        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                                        LOOM_X86_MATH_FEATURE_CLASS_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_REMAINDER_U64,
                .decision_constraint =
                    LOOM_X86_MATH_CONSTRAINT_RECIPE_REMAINDER_U64,
            },
        [LOOM_X86_MATH_RULE_NATIVE_FP16] =
            {
                .match = LOOM_X86_MATH_MATCH(
                    LOOM_SCALAR_TYPE_SET_F16,
                    LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                    LOOM_TARGET_MATH_POLICY_SHAPE_ANY, 0, 0,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                    LOOM_X86_MATH_FEATURE_CLASS_TARGET_FP16),
                .decision_constraint = LOOM_X86_MATH_CONSTRAINT_OP_NATIVE_FLOAT,
            },
        [LOOM_X86_MATH_RULE_WIDEN_NARROW] =
            {
                .match =
                    LOOM_X86_MATH_MATCH(LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
                                        LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                                        LOOM_TARGET_MATH_POLICY_SHAPE_ANY, 0, 0,
                                        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                                        LOOM_X86_MATH_FEATURE_CLASS_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND,
                .decision_constraint =
                    LOOM_X86_MATH_CONSTRAINT_RECIPE_WIDEN_F32_ROUND,
            },
        [LOOM_X86_MATH_RULE_FOLDED_TURNS] =
            {
                .match = LOOM_X86_MATH_MATCH(
                    LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64,
                    LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                    LOOM_TARGET_MATH_POLICY_SHAPE_ANY, 0, 0,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                    LOOM_X86_MATH_FEATURE_CLASS_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_FOLDED_TURNS,
                .evaluation = LOOM_X86_MATH_EVALUATION_WIDENED_F64,
                .decision_constraint =
                    LOOM_X86_MATH_CONSTRAINT_RECIPE_FOLDED_TURNS,
            },
        [LOOM_X86_MATH_RULE_REDUCED_RADIANS] =
            {
                .match = LOOM_X86_MATH_MATCH(
                    LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64,
                    LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                    LOOM_TARGET_MATH_POLICY_SHAPE_STATIC_ELEMENTS, 0, 0,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                    LOOM_X86_MATH_FEATURE_CLASS_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_REDUCED_RADIANS,
                .decision_constraint =
                    LOOM_X86_MATH_CONSTRAINT_RECIPE_REDUCED_RADIANS,
            },
        [LOOM_X86_MATH_RULE_RSQRT_ESTIMATE_F64] =
            {
                .match =
                    LOOM_X86_MATH_MATCH(LOOM_SCALAR_TYPE_SET_F64,
                                        LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                                        LOOM_TARGET_MATH_POLICY_SHAPE_ANY, 0, 0,
                                        LOOM_TARGET_MATH_FASTMATH_FLAG_AFN |
                                            LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP,
                                        LOOM_X86_MATH_FEATURE_CLASS_AVX512),
                .decision_constraint =
                    LOOM_X86_MATH_CONSTRAINT_OP_NATIVE_RSQRT_ESTIMATE,
            },
        [LOOM_X86_MATH_RULE_RSQRT_ESTIMATE_F16] =
            {
                .match = LOOM_X86_MATH_MATCH(
                    LOOM_SCALAR_TYPE_SET_F16,
                    LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                    LOOM_TARGET_MATH_POLICY_SHAPE_ANY, 0, 0,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_AFN,
                    LOOM_X86_MATH_FEATURE_CLASS_TARGET_FP16),
                .decision_constraint =
                    LOOM_X86_MATH_CONSTRAINT_OP_NATIVE_RSQRT_ESTIMATE,
            },
        [LOOM_X86_MATH_RULE_RSQRT_REFINE_F32] =
            {
                .match =
                    LOOM_X86_MATH_MATCH(LOOM_SCALAR_TYPE_SET_F32,
                                        LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                                        LOOM_TARGET_MATH_POLICY_SHAPE_ANY, 0, 0,
                                        LOOM_TARGET_MATH_FASTMATH_FLAG_AFN,
                                        LOOM_X86_MATH_FEATURE_CLASS_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_RSQRT_NEWTON_ONE,
                .recipe_fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_AFN |
                                         LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP,
                .native_required_fastmath_flags =
                    LOOM_TARGET_MATH_FASTMATH_FLAG_AFN |
                    LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP,
                .decision_constraint =
                    LOOM_X86_MATH_CONSTRAINT_RECIPE_RSQRT_NEWTON_ONE,
            },
        [LOOM_X86_MATH_RULE_RSQRT_REFINE_F64] =
            {
                .match =
                    LOOM_X86_MATH_MATCH(LOOM_SCALAR_TYPE_SET_F64,
                                        LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                                        LOOM_TARGET_MATH_POLICY_SHAPE_ANY, 0, 0,
                                        LOOM_TARGET_MATH_FASTMATH_FLAG_AFN,
                                        LOOM_X86_MATH_FEATURE_CLASS_AVX512),
                .recipe = LOOM_TARGET_MATH_RECIPE_RSQRT_NEWTON_TWO,
                .recipe_fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_AFN |
                                         LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP,
                .native_required_fastmath_flags =
                    LOOM_TARGET_MATH_FASTMATH_FLAG_AFN |
                    LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP,
                .decision_constraint =
                    LOOM_X86_MATH_CONSTRAINT_RECIPE_RSQRT_NEWTON_TWO,
            },
        [LOOM_X86_MATH_RULE_RSQRT_REWRITE_F32] =
            {
                .match =
                    LOOM_X86_MATH_MATCH(LOOM_SCALAR_TYPE_SET_F32,
                                        LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                                        LOOM_TARGET_MATH_POLICY_SHAPE_ANY, 0, 0,
                                        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                                        LOOM_X86_MATH_FEATURE_CLASS_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_RSQRT_SQRT_DIV,
                .native_required_fastmath_flags =
                    LOOM_TARGET_MATH_FASTMATH_FLAG_AFN |
                    LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP,
                .decision_constraint =
                    LOOM_X86_MATH_CONSTRAINT_RECIPE_RSQRT_SQRT_DIV,
            },
        [LOOM_X86_MATH_RULE_RSQRT_REWRITE_F64_NATIVE] =
            {
                .match =
                    LOOM_X86_MATH_MATCH(LOOM_SCALAR_TYPE_SET_F64,
                                        LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                                        LOOM_TARGET_MATH_POLICY_SHAPE_ANY, 0, 0,
                                        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                                        LOOM_X86_MATH_FEATURE_CLASS_AVX512),
                .recipe = LOOM_TARGET_MATH_RECIPE_RSQRT_SQRT_DIV,
                .native_required_fastmath_flags =
                    LOOM_TARGET_MATH_FASTMATH_FLAG_AFN |
                    LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP,
                .decision_constraint =
                    LOOM_X86_MATH_CONSTRAINT_RECIPE_RSQRT_SQRT_DIV,
            },
        [LOOM_X86_MATH_RULE_RSQRT_REWRITE_F64] =
            {
                .match =
                    LOOM_X86_MATH_MATCH(LOOM_SCALAR_TYPE_SET_F64,
                                        LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                                        LOOM_TARGET_MATH_POLICY_SHAPE_ANY, 0, 0,
                                        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                                        LOOM_X86_MATH_FEATURE_CLASS_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_RSQRT_SQRT_DIV,
                .decision_constraint =
                    LOOM_X86_MATH_CONSTRAINT_RECIPE_RSQRT_SQRT_DIV,
            },
        [LOOM_X86_MATH_RULE_ROOT_EXP_WIDEN] =
            {
                .match =
                    LOOM_X86_MATH_MATCH(LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
                                        LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                                        LOOM_TARGET_MATH_POLICY_SHAPE_ANY, 0, 0,
                                        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                                        LOOM_X86_MATH_FEATURE_CLASS_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND,
                .decision_constraint =
                    LOOM_X86_MATH_CONSTRAINT_RECIPE_WIDEN_F32_ROUND,
            },
        [LOOM_X86_MATH_RULE_EXPONENTIAL] =
            {
                .match = LOOM_X86_MATH_MATCH(
                    LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64,
                    LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                    LOOM_TARGET_MATH_POLICY_SHAPE_ANY, 0, 0,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                    LOOM_X86_MATH_FEATURE_CLASS_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_EXPONENTIAL,
                .decision_constraint =
                    LOOM_X86_MATH_CONSTRAINT_RECIPE_RANGE_REDUCED_EXPONENTIAL,
            },
        [LOOM_X86_MATH_RULE_INVERSE_NARROW] =
            {
                .match =
                    LOOM_X86_MATH_MATCH(LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
                                        LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                                        LOOM_TARGET_MATH_POLICY_SHAPE_ANY, 0, 0,
                                        LOOM_TARGET_MATH_FASTMATH_FLAG_AFN,
                                        LOOM_X86_MATH_FEATURE_CLASS_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_INVERSE_HYPERBOLIC_F32,
                .evaluation = LOOM_X86_MATH_EVALUATION_WIDENED_F32,
                .decision_constraint =
                    LOOM_X86_MATH_CONSTRAINT_RECIPE_INVERSE_HYPERBOLIC_F32,
                .permission_constraint =
                    LOOM_X86_MATH_CONSTRAINT_INVERSE_HYPERBOLIC_AFN,
            },
};

#define LOOM_X86_MATH_SPAN(start_, count_, fallback_) \
  {                                                   \
      .rule_start = (start_),                         \
      .rule_count = (count_),                         \
      .fallback_constraint = (fallback_),             \
  }

static const loom_target_math_policy_rule_span_t
    kX86MathOperationSpans[LOOM_TARGET_MATH_OP_COUNT] = {
#define LOOM_X86_MATH_F64_RECIPE_SPAN(op_, recipe_)             \
  [LOOM_TARGET_MATH_OP_##op_] =                                 \
      LOOM_X86_MATH_SPAN(LOOM_X86_MATH_RULE_##recipe_##_F64, 1, \
                         LOOM_X86_MATH_CONSTRAINT_ELEMENT_NATIVE_FLOAT)
        LOOM_X86_MATH_F64_RECIPE_SPAN(ASINF, INVERSE_TRIGONOMETRY),
        LOOM_X86_MATH_F64_RECIPE_SPAN(ACOSF, INVERSE_TRIGONOMETRY),
        LOOM_X86_MATH_F64_RECIPE_SPAN(ATANF, INVERSE_TRIGONOMETRY),
        LOOM_X86_MATH_F64_RECIPE_SPAN(ATAN2F, INVERSE_TRIGONOMETRY),
        LOOM_X86_MATH_F64_RECIPE_SPAN(ERFF, ERF),
        LOOM_X86_MATH_F64_RECIPE_SPAN(ERFCF, SCALED_ERFC),
        LOOM_X86_MATH_F64_RECIPE_SPAN(GELUF_ERF, SCALED_ERFC),
#undef LOOM_X86_MATH_F64_RECIPE_SPAN
#define LOOM_X86_MATH_INVERSE_SPAN          \
  LOOM_X86_MATH_SPAN(                       \
      LOOM_X86_MATH_RULE_INVERSE_NARROW, 1, \
      LOOM_X86_MATH_CONSTRAINT_INVERSE_HYPERBOLIC_F32_EVALUATION)
        [LOOM_TARGET_MATH_OP_ASINHF] = LOOM_X86_MATH_INVERSE_SPAN,
        [LOOM_TARGET_MATH_OP_ACOSHF] = LOOM_X86_MATH_INVERSE_SPAN,
        [LOOM_TARGET_MATH_OP_ATANHF] = LOOM_X86_MATH_INVERSE_SPAN,
#undef LOOM_X86_MATH_INVERSE_SPAN
        [LOOM_TARGET_MATH_OP_REMF] =
            LOOM_X86_MATH_SPAN(LOOM_X86_MATH_RULE_F16_REMAINDER, 1,
                               LOOM_X86_MATH_CONSTRAINT_OP_SUPPORTED),
#define LOOM_X86_MATH_NATIVE_SPAN(op_)                      \
  [LOOM_TARGET_MATH_OP_##op_] =                             \
      LOOM_X86_MATH_SPAN(LOOM_X86_MATH_RULE_NATIVE_FP16, 1, \
                         LOOM_X86_MATH_CONSTRAINT_ELEMENT_NATIVE_FLOAT)
        LOOM_X86_MATH_NATIVE_SPAN(ADDF),
        LOOM_X86_MATH_NATIVE_SPAN(SUBF),
        LOOM_X86_MATH_NATIVE_SPAN(MULF),
#undef LOOM_X86_MATH_NATIVE_SPAN
#define LOOM_X86_MATH_NATIVE_OR_WIDEN_SPAN(op_)             \
  [LOOM_TARGET_MATH_OP_##op_] =                             \
      LOOM_X86_MATH_SPAN(LOOM_X86_MATH_RULE_NATIVE_FP16, 2, \
                         LOOM_X86_MATH_CONSTRAINT_ELEMENT_NATIVE_FLOAT)
        LOOM_X86_MATH_NATIVE_OR_WIDEN_SPAN(DIVF),
        LOOM_X86_MATH_NATIVE_OR_WIDEN_SPAN(SQRTF),
        LOOM_X86_MATH_NATIVE_OR_WIDEN_SPAN(CEILF),
        LOOM_X86_MATH_NATIVE_OR_WIDEN_SPAN(FLOORF),
        LOOM_X86_MATH_NATIVE_OR_WIDEN_SPAN(ROUNDEVENF),
        LOOM_X86_MATH_NATIVE_OR_WIDEN_SPAN(TRUNCF),
#undef LOOM_X86_MATH_NATIVE_OR_WIDEN_SPAN
        [LOOM_TARGET_MATH_OP_ROUNDF] =
            LOOM_X86_MATH_SPAN(LOOM_X86_MATH_RULE_WIDEN_NARROW, 1,
                               LOOM_X86_MATH_CONSTRAINT_ELEMENT_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_RSQRTF] =
            LOOM_X86_MATH_SPAN(LOOM_X86_MATH_RULE_RSQRT_ESTIMATE_F64,
                               LOOM_X86_MATH_RULE_ROOT_EXP_WIDEN -
                                   LOOM_X86_MATH_RULE_RSQRT_ESTIMATE_F64 + 1,
                               LOOM_X86_MATH_CONSTRAINT_ELEMENT_NATIVE_FLOAT),
#define LOOM_X86_MATH_F32_SPAN(op_) \
  [LOOM_TARGET_MATH_OP_##op_] =     \
      LOOM_X86_MATH_SPAN(0, 0, LOOM_X86_MATH_CONSTRAINT_ELEMENT_F32)
        LOOM_X86_MATH_F32_SPAN(LOGISTICF),
        LOOM_X86_MATH_F32_SPAN(SILUF),
        LOOM_X86_MATH_F32_SPAN(SOFTPLUSF),
        LOOM_X86_MATH_F32_SPAN(GELUF_TANH),
        LOOM_X86_MATH_F32_SPAN(GELUF_LOGISTIC),
        LOOM_X86_MATH_F32_SPAN(TANHF),
#undef LOOM_X86_MATH_F32_SPAN
#define LOOM_X86_MATH_PERIODIC_SPAN(op_)                     \
  [LOOM_TARGET_MATH_OP_##op_] =                              \
      LOOM_X86_MATH_SPAN(LOOM_X86_MATH_RULE_WIDEN_NARROW, 2, \
                         LOOM_X86_MATH_CONSTRAINT_ELEMENT_NATIVE_FLOAT)
        LOOM_X86_MATH_PERIODIC_SPAN(SINTURNSF),
        LOOM_X86_MATH_PERIODIC_SPAN(COSTURNSF),
        LOOM_X86_MATH_PERIODIC_SPAN(SINPIF),
        LOOM_X86_MATH_PERIODIC_SPAN(COSPIF),
#undef LOOM_X86_MATH_PERIODIC_SPAN
        [LOOM_TARGET_MATH_OP_SINF] =
            LOOM_X86_MATH_SPAN(LOOM_X86_MATH_RULE_REDUCED_RADIANS, 1,
                               LOOM_X86_MATH_CONSTRAINT_ELEMENT_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_COSF] =
            LOOM_X86_MATH_SPAN(LOOM_X86_MATH_RULE_REDUCED_RADIANS, 1,
                               LOOM_X86_MATH_CONSTRAINT_ELEMENT_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_EXPF] =
            LOOM_X86_MATH_SPAN(LOOM_X86_MATH_RULE_ROOT_EXP_WIDEN, 2,
                               LOOM_X86_MATH_CONSTRAINT_ELEMENT_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_EXP2F] =
            LOOM_X86_MATH_SPAN(LOOM_X86_MATH_RULE_ROOT_EXP_WIDEN, 2,
                               LOOM_X86_MATH_CONSTRAINT_ELEMENT_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_EXPM1F] =
            LOOM_X86_MATH_SPAN(LOOM_X86_MATH_RULE_ROOT_EXP_WIDEN, 2,
                               LOOM_X86_MATH_CONSTRAINT_ELEMENT_NATIVE_FLOAT),
#define LOOM_X86_MATH_LOGARITHM_SPAN(op_)                    \
  [LOOM_TARGET_MATH_OP_##op_] =                              \
      LOOM_X86_MATH_SPAN(LOOM_X86_MATH_RULE_WIDEN_NARROW, 1, \
                         LOOM_X86_MATH_CONSTRAINT_ELEMENT_NATIVE_FLOAT)
        LOOM_X86_MATH_LOGARITHM_SPAN(LOGF),
        LOOM_X86_MATH_LOGARITHM_SPAN(LOG2F),
        LOOM_X86_MATH_LOGARITHM_SPAN(LOG10F),
        LOOM_X86_MATH_LOGARITHM_SPAN(LOG1PF),
#undef LOOM_X86_MATH_LOGARITHM_SPAN
};

#undef LOOM_X86_MATH_SPAN

static const loom_target_math_policy_match_t kX86MathFmaForms[] = {
    LOOM_X86_MATH_MATCH(LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64,
                        LOOM_TARGET_MATH_LANE_DOMAIN_SET_SCALAR,
                        LOOM_TARGET_MATH_POLICY_SHAPE_ANY, 0, 0,
                        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                        LOOM_X86_MATH_FEATURE_CLASS_NONE),
    LOOM_X86_MATH_MATCH(
        LOOM_SCALAR_TYPE_SET_F32, LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
        LOOM_TARGET_MATH_POLICY_SHAPE_RANK_ONE, 2, 2,
        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, LOOM_X86_MATH_FEATURE_CLASS_AVX2),
    LOOM_X86_MATH_MATCH(
        LOOM_SCALAR_TYPE_SET_F32, LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
        LOOM_TARGET_MATH_POLICY_SHAPE_RANK_ONE, 4, 4,
        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, LOOM_X86_MATH_FEATURE_CLASS_AVX2),
    LOOM_X86_MATH_MATCH(
        LOOM_SCALAR_TYPE_SET_F32, LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
        LOOM_TARGET_MATH_POLICY_SHAPE_RANK_ONE, 8, 8,
        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, LOOM_X86_MATH_FEATURE_CLASS_AVX2),
    LOOM_X86_MATH_MATCH(
        LOOM_SCALAR_TYPE_SET_F64, LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
        LOOM_TARGET_MATH_POLICY_SHAPE_RANK_ONE, 1, 1,
        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, LOOM_X86_MATH_FEATURE_CLASS_AVX2),
    LOOM_X86_MATH_MATCH(
        LOOM_SCALAR_TYPE_SET_F64, LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
        LOOM_TARGET_MATH_POLICY_SHAPE_RANK_ONE, 2, 2,
        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, LOOM_X86_MATH_FEATURE_CLASS_AVX2),
    LOOM_X86_MATH_MATCH(
        LOOM_SCALAR_TYPE_SET_F64, LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
        LOOM_TARGET_MATH_POLICY_SHAPE_RANK_ONE, 4, 4,
        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, LOOM_X86_MATH_FEATURE_CLASS_AVX2),
    LOOM_X86_MATH_MATCH(LOOM_SCALAR_TYPE_SET_F32,
                        LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
                        LOOM_TARGET_MATH_POLICY_SHAPE_RANK_ONE, 16, 16,
                        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                        LOOM_X86_MATH_FEATURE_CLASS_AVX512),
    LOOM_X86_MATH_MATCH(LOOM_SCALAR_TYPE_SET_F64,
                        LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
                        LOOM_TARGET_MATH_POLICY_SHAPE_RANK_ONE, 8, 8,
                        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                        LOOM_X86_MATH_FEATURE_CLASS_AVX512),
    LOOM_X86_MATH_MATCH(LOOM_SCALAR_TYPE_SET_F16,
                        LOOM_TARGET_MATH_LANE_DOMAIN_SET_SCALAR,
                        LOOM_TARGET_MATH_POLICY_SHAPE_ANY, 0, 0,
                        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                        LOOM_X86_MATH_FEATURE_CLASS_TARGET_FP16),
    LOOM_X86_MATH_MATCH(LOOM_SCALAR_TYPE_SET_F16,
                        LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
                        LOOM_TARGET_MATH_POLICY_SHAPE_RANK_ONE, 2, 2,
                        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                        LOOM_X86_MATH_FEATURE_CLASS_TARGET_FP16_VL),
    LOOM_X86_MATH_MATCH(LOOM_SCALAR_TYPE_SET_F16,
                        LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
                        LOOM_TARGET_MATH_POLICY_SHAPE_RANK_ONE, 4, 4,
                        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                        LOOM_X86_MATH_FEATURE_CLASS_TARGET_FP16_VL),
    LOOM_X86_MATH_MATCH(LOOM_SCALAR_TYPE_SET_F16,
                        LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
                        LOOM_TARGET_MATH_POLICY_SHAPE_RANK_ONE, 8, 8,
                        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                        LOOM_X86_MATH_FEATURE_CLASS_TARGET_FP16_VL),
    LOOM_X86_MATH_MATCH(LOOM_SCALAR_TYPE_SET_F16,
                        LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
                        LOOM_TARGET_MATH_POLICY_SHAPE_RANK_ONE, 16, 16,
                        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                        LOOM_X86_MATH_FEATURE_CLASS_TARGET_FP16_VL),
    LOOM_X86_MATH_MATCH(LOOM_SCALAR_TYPE_SET_F16,
                        LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
                        LOOM_TARGET_MATH_POLICY_SHAPE_RANK_ONE, 32, 32,
                        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                        LOOM_X86_MATH_FEATURE_CLASS_TARGET_FP16),
};

#undef LOOM_X86_MATH_MATCH

static const loom_target_math_policy_table_t kX86MathPolicyTable = {
    .source_functions = loom_math_sincos_library,
    .operation_spans = kX86MathOperationSpans,
    .rules = kX86MathRules,
    .evaluations = kX86MathEvaluations,
    .fma_forms = kX86MathFmaForms,
    .fma_form_count = IREE_ARRAYSIZE(kX86MathFmaForms),
    .default_constraint = LOOM_X86_MATH_CONSTRAINT_OP_SUPPORTED,
    .constraints = kX86MathConstraints,
    .constraint_strings =
        {
            .data = {(const char*)&kX86MathConstraintStrings},
            .data_length = {sizeof(kX86MathConstraintStrings)},
        },
    .target_feature_masks = kX86MathTargetFeatureMasks,
    .policy_feature_masks = kX86MathPolicyFeatureMasks,
};

static const loom_target_math_policy_t kX86Avx2MathPolicy = {
    .name = IREE_SVL("x86-math"),
    .direct_rules = kX86MathDirectRules,
    .table = &kX86MathPolicyTable,
    .feature_bits = LOOM_X86_MATH_POLICY_FEATURE_AVX2,
    .recipe_shape = LOOM_TARGET_MATH_RECIPE_SHAPE_POWER_OF_TWO,
    .f32_recipe_lanes = 8,
    .f64_recipe_lanes = 4,
};

static const loom_target_math_policy_t kX86Avx512MathPolicy = {
    .name = IREE_SVL("x86-math"),
    .direct_rules = kX86MathDirectRules,
    .table = &kX86MathPolicyTable,
    .feature_bits = LOOM_X86_MATH_POLICY_FEATURE_AVX2 |
                    LOOM_X86_MATH_POLICY_FEATURE_AVX512 |
                    LOOM_X86_MATH_POLICY_FEATURE_TARGET_FP16,
    .recipe_shape = LOOM_TARGET_MATH_RECIPE_SHAPE_POWER_OF_TWO,
    .f32_recipe_lanes = 16,
    .f64_recipe_lanes = 8,
};

static const loom_target_math_policy_registry_entry_t kX86MathPolicyEntries[] =
    {
        {/*.contract_set_stable_id=*/UINT64_C(0x06092b7cdc8ed7f3),
         /*.policy=*/&kX86Avx512MathPolicy},
        {/*.contract_set_stable_id=*/UINT64_C(0x34e8f11d46a8a495),
         /*.policy=*/&kX86Avx2MathPolicy},
        {/*.contract_set_stable_id=*/UINT64_C(0x4a4769fa07a2ddeb),
         /*.policy=*/&kX86Avx2MathPolicy},
        {/*.contract_set_stable_id=*/UINT64_C(0x6ebbd729aef5811e),
         /*.policy=*/&kX86Avx2MathPolicy},
        {/*.contract_set_stable_id=*/UINT64_C(0x7ddea86e8df4a0d5),
         /*.policy=*/&kX86Avx512MathPolicy},
};

void loom_x86_math_policy_registry_initialize(
    loom_target_math_policy_registry_t* out_registry) {
  loom_target_math_policy_registry_initialize_from_entries(
      kX86MathPolicyEntries, IREE_ARRAYSIZE(kX86MathPolicyEntries),
      out_registry);
}
