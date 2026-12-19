// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/spirv/math_policy.h"

#include <stddef.h>

#include "loom/target/arch/spirv/features.h"

#define LOOM_SPIRV_MATH_CONSTRAINTS(_)                                       \
  _(RECIPE_EXTENDED_POWER, recipe_extended_power,                            \
    "math.recipe.extended_power")                                            \
  _(ELEMENT_F16_F32_F64, element_f16_f32_f64, "math.element.f16_f32_f64")    \
  _(RECIPE_FP8_FINITE_ARITHMETIC, recipe_fp8_finite_arithmetic,              \
    "math.recipe.fp8_finite_arithmetic")                                     \
  _(RECIPE_FP8_QUOTIENT_F32, recipe_fp8_quotient_f32,                        \
    "math.recipe.fp8_quotient_f32")                                          \
  _(FP8_REQUIRES_INT8, fp8_requires_int8, "math.fp8.requires_int8")          \
  _(RECIPE_RANGE_REDUCED_HYPERBOLIC, recipe_range_reduced_hyperbolic,        \
    "math.recipe.range_reduced_hyperbolic")                                  \
  _(OP_NATIVE_ARITHMETIC, op_native_arithmetic, "math.op.native_arithmetic") \
  _(RECIPE_RANGE_REDUCED_EXPONENTIAL, recipe_range_reduced_exponential,      \
    "math.recipe.range_reduced_exponential")                                 \
  _(RECIPE_INVERSE_HYPERBOLIC_F32, recipe_inverse_hyperbolic_f32,            \
    "math.recipe.inverse_hyperbolic_f32")                                    \
  _(RECIPE_INVERSE_TRIGONOMETRY, recipe_inverse_trigonometry,                \
    "math.recipe.inverse_trigonometry")                                      \
  _(RECIPE_RANGE_REDUCED_ACTIVATION, recipe_range_reduced_activation,        \
    "math.recipe.range_reduced_activation")                                  \
  _(RECIPE_CUBE_ROOT, recipe_cube_root, "math.recipe.cube_root")             \
  _(RECIPE_ERF, recipe_erf, "math.recipe.erf")                               \
  _(RECIPE_SCALED_ERFC, recipe_scaled_erfc, "math.recipe.scaled_erfc")       \
  _(RECIPE_GELU_LOGISTIC_F32, recipe_gelu_logistic_f32,                      \
    "math.recipe.gelu_logistic_f32")                                         \
  _(RECIPE_GELU_TANH_F32, recipe_gelu_tanh_f32, "math.recipe.gelu_tanh_f32") \
  _(RECIPE_LOGISTIC_EXP2_F32, recipe_logistic_exp2_f32,                      \
    "math.recipe.logistic_exp2_f32")                                         \
  _(RECIPE_SILU_LOGISTIC_F32, recipe_silu_logistic_f32,                      \
    "math.recipe.silu_logistic_f32")                                         \
  _(RECIPE_SOFTPLUS_EXP2_F32, recipe_softplus_exp2_f32,                      \
    "math.recipe.softplus_exp2_f32")                                         \
  _(RECIPE_TANH_LOGISTIC_F32, recipe_tanh_logistic_f32,                      \
    "math.recipe.tanh_logistic_f32")                                         \
  _(RECIPE_TRIGONOMETRIC_F32, recipe_trigonometric_f32,                      \
    "math.recipe.trigonometric_f32")                                         \
  _(RECIPE_FIXED_RADIANS_F32, recipe_fixed_radians_f32,                      \
    "math.recipe.fixed_radians_f32")                                         \
  _(RECIPE_FIXED_TURNS_F32, recipe_fixed_turns_f32,                          \
    "math.recipe.fixed_turns_f32")                                           \
  _(RECIPE_FOLDED_TURNS, recipe_folded_turns, "math.recipe.folded_turns")    \
  _(RECIPE_RANGE_REDUCED_LOGARITHM, recipe_range_reduced_logarithm,          \
    "math.recipe.range_reduced_logarithm")                                   \
  _(RECIPE_REMAINDER_U32, recipe_remainder_u32, "math.recipe.remainder_u32") \
  _(RECIPE_WIDEN_F32_ROUND, recipe_widen_f32_round,                          \
    "math.recipe.widen_f32_round")                                           \
  _(ROOT_AFN_FLOAT, root_afn_float, "math.root.afn_float")                   \
  _(ROOT_ROUNDED, root_rounded, "math.root.rounded")                         \
  _(ROOT_F64_WORD, root_f64_word, "math.root.requires_float64_int64")        \
  _(ROUNDING, rounding, "math.rounding")                                     \
  _(TRANSCENDENTAL_AFN, transcendental_afn, "math.transcendental.afn")       \
  _(TRANSCENDENTAL_AFN_F32, transcendental_afn_f32,                          \
    "math.transcendental.afn_f32")                                           \
  _(TRANSCENDENTAL_F32, transcendental_f32, "math.transcendental.f32")       \
  _(TRIGONOMETRIC_F32_EVALUATION, trigonometric_f32_evaluation,              \
    "math.trigonometric.f32_evaluation")                                     \
  _(TRIGONOMETRIC_F16_F32, trigonometric_f16_f32,                            \
    "math.trigonometric.f16_f32")                                            \
  _(RADIANS_F32_WORD, radians_f32_word, "math.radians.requires_int64")       \
  _(TURNS_F32_WORD, turns_f32_word, "math.turns.requires_float64_or_int64")  \
  _(TURNS_REQUIRES_FLOAT64, turns_requires_float64,                          \
    "math.turns.requires_float64")

enum loom_spirv_math_constraint_e {
  LOOM_SPIRV_MATH_CONSTRAINT_NONE = 0,
#define LOOM_SPIRV_MATH_CONSTRAINT_ENUM(name, field, value) \
  LOOM_SPIRV_MATH_CONSTRAINT_##name,
  LOOM_SPIRV_MATH_CONSTRAINTS(LOOM_SPIRV_MATH_CONSTRAINT_ENUM)
#undef LOOM_SPIRV_MATH_CONSTRAINT_ENUM
      LOOM_SPIRV_MATH_CONSTRAINT_COUNT_,
};

typedef struct loom_spirv_math_constraint_strings_t {
#define LOOM_SPIRV_MATH_CONSTRAINT_FIELD(name, field, value) \
  char field[sizeof(value)];
  LOOM_SPIRV_MATH_CONSTRAINTS(LOOM_SPIRV_MATH_CONSTRAINT_FIELD)
#undef LOOM_SPIRV_MATH_CONSTRAINT_FIELD
} loom_spirv_math_constraint_strings_t;

static const loom_spirv_math_constraint_strings_t kSpirvMathConstraintStrings =
    {
#define LOOM_SPIRV_MATH_CONSTRAINT_VALUE(name, field, value) .field = value,
        LOOM_SPIRV_MATH_CONSTRAINTS(LOOM_SPIRV_MATH_CONSTRAINT_VALUE)
#undef LOOM_SPIRV_MATH_CONSTRAINT_VALUE
};

static const loom_string_ref_t
    kSpirvMathConstraints[LOOM_SPIRV_MATH_CONSTRAINT_COUNT_ - 1] = {
#define LOOM_SPIRV_MATH_CONSTRAINT_REF(name, field, value)      \
  [LOOM_SPIRV_MATH_CONSTRAINT_##name - 1] = LOOM_STRING_REF(    \
      0, offsetof(loom_spirv_math_constraint_strings_t, field), \
      sizeof(value) - 1),
        LOOM_SPIRV_MATH_CONSTRAINTS(LOOM_SPIRV_MATH_CONSTRAINT_REF)
#undef LOOM_SPIRV_MATH_CONSTRAINT_REF
};

#undef LOOM_SPIRV_MATH_CONSTRAINTS

enum loom_spirv_math_evaluation_e {
  LOOM_SPIRV_MATH_EVALUATION_NONE = 0,
  LOOM_SPIRV_MATH_EVALUATION_SOURCE_F32 = 1,
  LOOM_SPIRV_MATH_EVALUATION_WIDENED_F32 = 2,
  LOOM_SPIRV_MATH_EVALUATION_WIDENED_F64,
};

static const loom_target_math_evaluation_t kSpirvMathEvaluations[] = {
    [LOOM_SPIRV_MATH_EVALUATION_SOURCE_F32 - 1] =
        {
            .kind = LOOM_TARGET_MATH_EVALUATION_SOURCE,
            .accumulator_element_type = LOOM_SCALAR_TYPE_F32,
        },
    [LOOM_SPIRV_MATH_EVALUATION_WIDENED_F32 - 1] =
        {
            .kind = LOOM_TARGET_MATH_EVALUATION_WIDENED,
            .accumulator_element_type = LOOM_SCALAR_TYPE_F32,
        },
    [LOOM_SPIRV_MATH_EVALUATION_WIDENED_F64 - 1] =
        {
            .kind = LOOM_TARGET_MATH_EVALUATION_WIDENED,
            .accumulator_element_type = LOOM_SCALAR_TYPE_F64,
        },
};

#define LOOM_SPIRV_MATH_ARCP_AFN \
  (LOOM_TARGET_MATH_FASTMATH_FLAG_AFN | LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP)

#define LOOM_SPIRV_MATH_DIRECT_RULE(element_types_, required_fastmath_flags_, \
                                    recipe_, evaluation_, constraint_,        \
                                    permission_constraint_)                   \
  LOOM_TARGET_MATH_POLICY_DIRECT_RULE(                                        \
      element_types_, LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,                   \
      required_fastmath_flags_, recipe_, LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, evaluation_, constraint_,          \
      permission_constraint_)

static const loom_target_math_policy_direct_rule_t
    kSpirvMathDirectRules[LOOM_TARGET_MATH_OP_COUNT] = {
#define LOOM_SPIRV_MATH_F32_RECIPE_RULE(op_, recipe_)                         \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_TARGET_MATH_POLICY_DIRECT_RULE(          \
      LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_FLOAT_LE16,             \
      LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,                                   \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, LOOM_TARGET_MATH_RECIPE_##recipe_, \
      LOOM_SPIRV_MATH_ARCP_AFN, LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,          \
      LOOM_SPIRV_MATH_EVALUATION_WIDENED_F32,                                 \
      LOOM_SPIRV_MATH_CONSTRAINT_RECIPE_##recipe_,                            \
      LOOM_SPIRV_MATH_CONSTRAINT_NONE)
        LOOM_SPIRV_MATH_F32_RECIPE_RULE(ASINF, INVERSE_TRIGONOMETRY),
        LOOM_SPIRV_MATH_F32_RECIPE_RULE(ACOSF, INVERSE_TRIGONOMETRY),
        LOOM_SPIRV_MATH_F32_RECIPE_RULE(ATANF, INVERSE_TRIGONOMETRY),
        LOOM_SPIRV_MATH_F32_RECIPE_RULE(ATAN2F, INVERSE_TRIGONOMETRY),
        LOOM_SPIRV_MATH_F32_RECIPE_RULE(ERFF, ERF),
        LOOM_SPIRV_MATH_F32_RECIPE_RULE(ERFCF, SCALED_ERFC),
        LOOM_SPIRV_MATH_F32_RECIPE_RULE(GELUF_ERF, SCALED_ERFC),
        LOOM_SPIRV_MATH_F32_RECIPE_RULE(LOGISTICF, LOGISTIC_EXP2_F32),
        LOOM_SPIRV_MATH_F32_RECIPE_RULE(SOFTPLUSF, SOFTPLUS_EXP2_F32),
        LOOM_SPIRV_MATH_F32_RECIPE_RULE(SILUF, SILU_LOGISTIC_F32),
        LOOM_SPIRV_MATH_F32_RECIPE_RULE(GELUF_TANH, GELU_TANH_F32),
        LOOM_SPIRV_MATH_F32_RECIPE_RULE(GELUF_LOGISTIC, GELU_LOGISTIC_F32),
#undef LOOM_SPIRV_MATH_F32_RECIPE_RULE
        [LOOM_TARGET_MATH_OP_CBRTF] = LOOM_SPIRV_MATH_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
            LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
            LOOM_TARGET_MATH_RECIPE_CUBE_ROOT,
            LOOM_SPIRV_MATH_EVALUATION_WIDENED_F32,
            LOOM_SPIRV_MATH_CONSTRAINT_RECIPE_CUBE_ROOT,
            LOOM_SPIRV_MATH_CONSTRAINT_NONE),
        [LOOM_TARGET_MATH_OP_POWF] = LOOM_SPIRV_MATH_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_FLOAT, LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
            LOOM_TARGET_MATH_RECIPE_EXTENDED_POWER,
            LOOM_SPIRV_MATH_EVALUATION_NONE,
            LOOM_SPIRV_MATH_CONSTRAINT_RECIPE_EXTENDED_POWER,
            LOOM_SPIRV_MATH_CONSTRAINT_NONE),
        [LOOM_TARGET_MATH_OP_ADDF] = LOOM_SPIRV_MATH_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_F16 | LOOM_SCALAR_TYPE_SET_F32 |
                LOOM_SCALAR_TYPE_SET_F64,
            LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
            LOOM_TARGET_MATH_RECIPE_UNKNOWN, LOOM_SPIRV_MATH_EVALUATION_NONE,
            LOOM_SPIRV_MATH_CONSTRAINT_OP_NATIVE_ARITHMETIC,
            LOOM_SPIRV_MATH_CONSTRAINT_NONE),
        [LOOM_TARGET_MATH_OP_SUBF] = LOOM_SPIRV_MATH_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_F16 | LOOM_SCALAR_TYPE_SET_F32 |
                LOOM_SCALAR_TYPE_SET_F64,
            LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
            LOOM_TARGET_MATH_RECIPE_UNKNOWN, LOOM_SPIRV_MATH_EVALUATION_NONE,
            LOOM_SPIRV_MATH_CONSTRAINT_OP_NATIVE_ARITHMETIC,
            LOOM_SPIRV_MATH_CONSTRAINT_NONE),
        [LOOM_TARGET_MATH_OP_MULF] = LOOM_SPIRV_MATH_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_F16 | LOOM_SCALAR_TYPE_SET_F32 |
                LOOM_SCALAR_TYPE_SET_F64,
            LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
            LOOM_TARGET_MATH_RECIPE_UNKNOWN, LOOM_SPIRV_MATH_EVALUATION_NONE,
            LOOM_SPIRV_MATH_CONSTRAINT_OP_NATIVE_ARITHMETIC,
            LOOM_SPIRV_MATH_CONSTRAINT_NONE),
        [LOOM_TARGET_MATH_OP_DIVF] = LOOM_SPIRV_MATH_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_F16 | LOOM_SCALAR_TYPE_SET_F32 |
                LOOM_SCALAR_TYPE_SET_F64,
            LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
            LOOM_TARGET_MATH_RECIPE_UNKNOWN, LOOM_SPIRV_MATH_EVALUATION_NONE,
            LOOM_SPIRV_MATH_CONSTRAINT_OP_NATIVE_ARITHMETIC,
            LOOM_SPIRV_MATH_CONSTRAINT_NONE),
        [LOOM_TARGET_MATH_OP_REMF] = LOOM_SPIRV_MATH_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_FLOAT, LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
            LOOM_TARGET_MATH_RECIPE_REMAINDER_U32,
            LOOM_SPIRV_MATH_EVALUATION_NONE,
            LOOM_SPIRV_MATH_CONSTRAINT_RECIPE_REMAINDER_U32,
            LOOM_SPIRV_MATH_CONSTRAINT_NONE),
#define LOOM_SPIRV_MATH_TRIGONOMETRIC_RULE(op_)                            \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_SPIRV_MATH_DIRECT_RULE(               \
      LOOM_SCALAR_TYPE_SET_F16 | LOOM_SCALAR_TYPE_SET_F32,                 \
      LOOM_TARGET_MATH_FASTMATH_FLAG_AFN, LOOM_TARGET_MATH_RECIPE_UNKNOWN, \
      LOOM_SPIRV_MATH_EVALUATION_NONE,                                     \
      LOOM_SPIRV_MATH_CONSTRAINT_TRIGONOMETRIC_F16_F32,                    \
      LOOM_SPIRV_MATH_CONSTRAINT_NONE)
        LOOM_SPIRV_MATH_TRIGONOMETRIC_RULE(SINF),
        LOOM_SPIRV_MATH_TRIGONOMETRIC_RULE(COSF),
#undef LOOM_SPIRV_MATH_TRIGONOMETRIC_RULE
#define LOOM_SPIRV_MATH_TURNS_RULE(op_, recipe_)                    \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_SPIRV_MATH_DIRECT_RULE(        \
      LOOM_SCALAR_TYPE_SET_F32, LOOM_TARGET_MATH_FASTMATH_FLAG_AFN, \
      LOOM_TARGET_MATH_RECIPE_##recipe_,                            \
      LOOM_SPIRV_MATH_EVALUATION_SOURCE_F32,                        \
      LOOM_SPIRV_MATH_CONSTRAINT_RECIPE_TRIGONOMETRIC_F32,          \
      LOOM_SPIRV_MATH_CONSTRAINT_NONE)
        LOOM_SPIRV_MATH_TURNS_RULE(SINTURNSF, TRIGONOMETRIC_F32),
        LOOM_SPIRV_MATH_TURNS_RULE(COSTURNSF, TRIGONOMETRIC_F32),
        LOOM_SPIRV_MATH_TURNS_RULE(SINPIF, SIN_TURNS_F32),
        LOOM_SPIRV_MATH_TURNS_RULE(COSPIF, COS_TURNS_F32),
#undef LOOM_SPIRV_MATH_TURNS_RULE
        [LOOM_TARGET_MATH_OP_EXP2F] = LOOM_SPIRV_MATH_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_F32, LOOM_TARGET_MATH_FASTMATH_FLAG_AFN,
            LOOM_TARGET_MATH_RECIPE_UNKNOWN, LOOM_SPIRV_MATH_EVALUATION_NONE,
            LOOM_SPIRV_MATH_CONSTRAINT_TRANSCENDENTAL_AFN_F32,
            LOOM_SPIRV_MATH_CONSTRAINT_NONE),
        [LOOM_TARGET_MATH_OP_EXPF] = LOOM_SPIRV_MATH_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_F32, LOOM_TARGET_MATH_FASTMATH_FLAG_AFN,
            LOOM_TARGET_MATH_RECIPE_UNKNOWN, LOOM_SPIRV_MATH_EVALUATION_NONE,
            LOOM_SPIRV_MATH_CONSTRAINT_TRANSCENDENTAL_AFN_F32,
            LOOM_SPIRV_MATH_CONSTRAINT_NONE),
        [LOOM_TARGET_MATH_OP_LOGF] = LOOM_SPIRV_MATH_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_F32, LOOM_TARGET_MATH_FASTMATH_FLAG_AFN,
            LOOM_TARGET_MATH_RECIPE_UNKNOWN, LOOM_SPIRV_MATH_EVALUATION_NONE,
            LOOM_SPIRV_MATH_CONSTRAINT_TRANSCENDENTAL_AFN_F32,
            LOOM_SPIRV_MATH_CONSTRAINT_NONE),
        [LOOM_TARGET_MATH_OP_LOG2F] = LOOM_SPIRV_MATH_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_F32, LOOM_TARGET_MATH_FASTMATH_FLAG_AFN,
            LOOM_TARGET_MATH_RECIPE_UNKNOWN, LOOM_SPIRV_MATH_EVALUATION_NONE,
            LOOM_SPIRV_MATH_CONSTRAINT_TRANSCENDENTAL_AFN_F32,
            LOOM_SPIRV_MATH_CONSTRAINT_NONE),
        [LOOM_TARGET_MATH_OP_SQRTF] = LOOM_SPIRV_MATH_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_F16 | LOOM_SCALAR_TYPE_SET_F32 |
                LOOM_SCALAR_TYPE_SET_F64,
            LOOM_TARGET_MATH_FASTMATH_FLAG_AFN, LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_SPIRV_MATH_EVALUATION_NONE,
            LOOM_SPIRV_MATH_CONSTRAINT_ROOT_AFN_FLOAT,
            LOOM_SPIRV_MATH_CONSTRAINT_NONE),
        [LOOM_TARGET_MATH_OP_RSQRTF] = LOOM_SPIRV_MATH_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_F16 | LOOM_SCALAR_TYPE_SET_F32 |
                LOOM_SCALAR_TYPE_SET_F64,
            LOOM_TARGET_MATH_FASTMATH_FLAG_AFN, LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_SPIRV_MATH_EVALUATION_NONE,
            LOOM_SPIRV_MATH_CONSTRAINT_ROOT_AFN_FLOAT,
            LOOM_SPIRV_MATH_CONSTRAINT_NONE),
#define LOOM_SPIRV_MATH_ROUNDING_RULE(op_)                              \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_SPIRV_MATH_DIRECT_RULE(            \
      LOOM_SCALAR_TYPE_SET_FLOAT, LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,  \
      LOOM_TARGET_MATH_RECIPE_UNKNOWN, LOOM_SPIRV_MATH_EVALUATION_NONE, \
      LOOM_SPIRV_MATH_CONSTRAINT_ROUNDING, LOOM_SPIRV_MATH_CONSTRAINT_NONE)
        LOOM_SPIRV_MATH_ROUNDING_RULE(CEILF),
        LOOM_SPIRV_MATH_ROUNDING_RULE(FLOORF),
        LOOM_SPIRV_MATH_ROUNDING_RULE(ROUNDF),
        LOOM_SPIRV_MATH_ROUNDING_RULE(ROUNDEVENF),
        LOOM_SPIRV_MATH_ROUNDING_RULE(TRUNCF),
#undef LOOM_SPIRV_MATH_ROUNDING_RULE
#define LOOM_SPIRV_MATH_INVERSE_RULE(op_)                           \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_SPIRV_MATH_DIRECT_RULE(        \
      LOOM_SCALAR_TYPE_SET_F32, LOOM_TARGET_MATH_FASTMATH_FLAG_AFN, \
      LOOM_TARGET_MATH_RECIPE_INVERSE_HYPERBOLIC_F32,               \
      LOOM_SPIRV_MATH_EVALUATION_SOURCE_F32,                        \
      LOOM_SPIRV_MATH_CONSTRAINT_RECIPE_INVERSE_HYPERBOLIC_F32,     \
      LOOM_SPIRV_MATH_CONSTRAINT_NONE)
        LOOM_SPIRV_MATH_INVERSE_RULE(ASINHF),
        LOOM_SPIRV_MATH_INVERSE_RULE(ACOSHF),
        LOOM_SPIRV_MATH_INVERSE_RULE(ATANHF),
#undef LOOM_SPIRV_MATH_INVERSE_RULE
        [LOOM_TARGET_MATH_OP_TANHF] = LOOM_TARGET_MATH_POLICY_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
            LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
            LOOM_TARGET_MATH_FASTMATH_FLAG_AFN,
            LOOM_TARGET_MATH_RECIPE_TANH_LOGISTIC_F32, LOOM_SPIRV_MATH_ARCP_AFN,
            LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
            LOOM_SPIRV_MATH_EVALUATION_WIDENED_F32,
            LOOM_SPIRV_MATH_CONSTRAINT_RECIPE_TANH_LOGISTIC_F32,
            LOOM_SPIRV_MATH_CONSTRAINT_NONE),
};

#undef LOOM_SPIRV_MATH_DIRECT_RULE

#define LOOM_SPIRV_MATH_MATCH(element_types_, required_fastmath_flags_) \
  {                                                                     \
      .element_types = (element_types_),                                \
      .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,             \
      .shape = LOOM_TARGET_MATH_POLICY_SHAPE_ANY,                       \
      .required_fastmath_flags = (required_fastmath_flags_),            \
  }

enum loom_spirv_math_feature_class_e {
  LOOM_SPIRV_MATH_FEATURE_CLASS_NONE = 0,
  LOOM_SPIRV_MATH_FEATURE_CLASS_FLOAT64,
  LOOM_SPIRV_MATH_FEATURE_CLASS_INT64,
  LOOM_SPIRV_MATH_FEATURE_CLASS_FLOAT64_INT64,
  LOOM_SPIRV_MATH_FEATURE_CLASS_INT8,
  LOOM_SPIRV_MATH_FEATURE_CLASS_INT16,
  LOOM_SPIRV_MATH_FEATURE_CLASS_FP8_PRESERVE,
  LOOM_SPIRV_MATH_FEATURE_CLASS_WIDE_FMA_F16,
  LOOM_SPIRV_MATH_FEATURE_CLASS_WIDE_FMA_F32,
};

static const uint64_t kSpirvMathTargetFeatureMasks[] = {
    [LOOM_SPIRV_MATH_FEATURE_CLASS_INT64 - 1] = LOOM_SPIRV_FEATURE_INT64,
    [LOOM_SPIRV_MATH_FEATURE_CLASS_FLOAT64 - 1] = LOOM_SPIRV_FEATURE_FLOAT64,
    [LOOM_SPIRV_MATH_FEATURE_CLASS_FLOAT64_INT64 - 1] =
        LOOM_SPIRV_FEATURE_FLOAT64 | LOOM_SPIRV_FEATURE_INT64,
    [LOOM_SPIRV_MATH_FEATURE_CLASS_INT8 - 1] = LOOM_SPIRV_FEATURE_INT8,
    [LOOM_SPIRV_MATH_FEATURE_CLASS_INT16 - 1] = LOOM_SPIRV_FEATURE_INT16,
    [LOOM_SPIRV_MATH_FEATURE_CLASS_FP8_PRESERVE - 1] =
        LOOM_SPIRV_FEATURE_INT8 |
        LOOM_SPIRV_FEATURE_FLOAT32_SIGNED_ZERO_INF_NAN_PRESERVE,
    // All nonzero finite products and sums are normal in the wider format.
    // Both formats need round-to-nearest and preservation of special values.
    [LOOM_SPIRV_MATH_FEATURE_CLASS_WIDE_FMA_F16 - 1] =
        LOOM_SPIRV_FEATURE_FLOAT16 |
        LOOM_SPIRV_FEATURE_FLOAT16_DENORM_PRESERVE |
        LOOM_SPIRV_FEATURE_FLOAT16_ROUNDING_RTE |
        LOOM_SPIRV_FEATURE_FLOAT32_ROUNDING_RTE |
        LOOM_SPIRV_FEATURE_FLOAT16_SIGNED_ZERO_INF_NAN_PRESERVE |
        LOOM_SPIRV_FEATURE_FLOAT32_SIGNED_ZERO_INF_NAN_PRESERVE,
    [LOOM_SPIRV_MATH_FEATURE_CLASS_WIDE_FMA_F32 - 1] =
        LOOM_SPIRV_FEATURE_FLOAT64 |
        LOOM_SPIRV_FEATURE_FLOAT32_DENORM_PRESERVE |
        LOOM_SPIRV_FEATURE_FLOAT32_ROUNDING_RTE |
        LOOM_SPIRV_FEATURE_FLOAT64_ROUNDING_RTE |
        LOOM_SPIRV_FEATURE_FLOAT32_SIGNED_ZERO_INF_NAN_PRESERVE |
        LOOM_SPIRV_FEATURE_FLOAT64_SIGNED_ZERO_INF_NAN_PRESERVE,
};

enum loom_spirv_math_rule_e {
  LOOM_SPIRV_MATH_RULE_ARITHMETIC_BF16 = 0,
  LOOM_SPIRV_MATH_RULE_ARITHMETIC_FP8_RELAXED,
  LOOM_SPIRV_MATH_RULE_ARITHMETIC_FP8_NATIVE,
  LOOM_SPIRV_MATH_RULE_ARITHMETIC_FP8_PORTABLE,
  LOOM_SPIRV_MATH_RULE_DIVISION_BF16,
  LOOM_SPIRV_MATH_RULE_DIVISION_FP8_RELAXED,
  LOOM_SPIRV_MATH_RULE_DIVISION_FP8_NATIVE,
  LOOM_SPIRV_MATH_RULE_DIVISION_FP8_PORTABLE,
  // Each operation family owns a contiguous span, including its narrow row.
  LOOM_SPIRV_MATH_RULE_LOGARITHM,
  LOOM_SPIRV_MATH_RULE_LOGARITHM_NARROW,
  LOOM_SPIRV_MATH_RULE_TURNS_NARROW,
  LOOM_SPIRV_MATH_RULE_FOLDED_TURNS,
  LOOM_SPIRV_MATH_RULE_FIXED_TURNS_F32,
  LOOM_SPIRV_MATH_RULE_TURNS_F32_WORD,
  LOOM_SPIRV_MATH_RULE_EXPONENTIAL,
  LOOM_SPIRV_MATH_RULE_EXPONENTIAL_NARROW,
  LOOM_SPIRV_MATH_RULE_ROUNDED_ROOT_F32,
  LOOM_SPIRV_MATH_RULE_ROUNDED_ROOT_F64,
  LOOM_SPIRV_MATH_RULE_ROUNDED_ROOT_NARROW,
  LOOM_SPIRV_MATH_RULE_INVERSE_NARROW,
  LOOM_SPIRV_MATH_RULE_RANGE_REDUCED_HYPERBOLIC_F32,
  LOOM_SPIRV_MATH_RULE_RANGE_REDUCED_HYPERBOLIC_F64,
  LOOM_SPIRV_MATH_RULE_TRIGONOMETRIC_NARROW,
  LOOM_SPIRV_MATH_RULE_FIXED_RADIANS_F32,
  LOOM_SPIRV_MATH_RULE_RADIANS_F32_WORD,
  LOOM_SPIRV_MATH_RULE_INVERSE_TRIGONOMETRY_F64,
  LOOM_SPIRV_MATH_RULE_CUBE_ROOT_F64,
  LOOM_SPIRV_MATH_RULE_ERF_F64,
  LOOM_SPIRV_MATH_RULE_SCALED_ERFC_F64,
  LOOM_SPIRV_MATH_RULE_RANGE_REDUCED_ACTIVATION_F64,
  LOOM_SPIRV_MATH_RULE_COUNT_,
};

static const loom_target_math_policy_rule_t
    kSpirvMathRules[LOOM_SPIRV_MATH_RULE_COUNT_] = {
#define LOOM_SPIRV_MATH_F64_RECIPE_RULE(recipe_, flags_)                  \
  [LOOM_SPIRV_MATH_RULE_##recipe_##_F64] = {                              \
      .match = {.element_types = LOOM_SCALAR_TYPE_SET_F64,                \
                .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL},    \
      .recipe = LOOM_TARGET_MATH_RECIPE_##recipe_,                        \
      .recipe_fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_##flags_,   \
      .decision_constraint = LOOM_SPIRV_MATH_CONSTRAINT_RECIPE_##recipe_, \
  }
        LOOM_SPIRV_MATH_F64_RECIPE_RULE(INVERSE_TRIGONOMETRY, AFN),
        LOOM_SPIRV_MATH_F64_RECIPE_RULE(CUBE_ROOT, NONE),
        LOOM_SPIRV_MATH_F64_RECIPE_RULE(ERF, NONE),
        LOOM_SPIRV_MATH_F64_RECIPE_RULE(SCALED_ERFC, NONE),
        LOOM_SPIRV_MATH_F64_RECIPE_RULE(RANGE_REDUCED_ACTIVATION, NONE),
        LOOM_SPIRV_MATH_F64_RECIPE_RULE(RANGE_REDUCED_HYPERBOLIC, NONE),
#undef LOOM_SPIRV_MATH_F64_RECIPE_RULE
#define LOOM_SPIRV_BF16_ROW(family)                                 \
  [LOOM_SPIRV_MATH_RULE_##family##_BF16] = {                        \
      .match = LOOM_SPIRV_MATH_MATCH(LOOM_SCALAR_TYPE_SET_BF16, 0), \
      .recipe = LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND,            \
      .decision_constraint =                                        \
          LOOM_SPIRV_MATH_CONSTRAINT_RECIPE_WIDEN_F32_ROUND,        \
  }
#define LOOM_SPIRV_FP8_ROW(row, features, permissions, recipe_key)           \
  [LOOM_SPIRV_MATH_RULE_##row] = {                                           \
      .match = {.element_types = LOOM_SCALAR_TYPE_SET_8BIT_FLOAT,            \
                .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,        \
                .feature_class = LOOM_SPIRV_MATH_FEATURE_CLASS_##features,   \
                .required_fastmath_flags = (permissions)},                   \
      .recipe = LOOM_TARGET_MATH_RECIPE_##recipe_key,                        \
      .decision_constraint = LOOM_SPIRV_MATH_CONSTRAINT_RECIPE_##recipe_key, \
  }
#define LOOM_SPIRV_RELAXED_SPECIALS                                            \
  (LOOM_TARGET_MATH_FASTMATH_FLAG_NNAN | LOOM_TARGET_MATH_FASTMATH_FLAG_NINF | \
   LOOM_TARGET_MATH_FASTMATH_FLAG_NSZ)
        LOOM_SPIRV_BF16_ROW(ARITHMETIC),
        LOOM_SPIRV_FP8_ROW(ARITHMETIC_FP8_RELAXED, INT8,
                           LOOM_SPIRV_RELAXED_SPECIALS, WIDEN_F32_ROUND),
        LOOM_SPIRV_FP8_ROW(ARITHMETIC_FP8_NATIVE, FP8_PRESERVE, 0,
                           WIDEN_F32_ROUND),
        LOOM_SPIRV_FP8_ROW(ARITHMETIC_FP8_PORTABLE, INT8, 0,
                           FP8_FINITE_ARITHMETIC),
        LOOM_SPIRV_BF16_ROW(DIVISION),
        LOOM_SPIRV_FP8_ROW(DIVISION_FP8_RELAXED, INT8,
                           LOOM_SPIRV_RELAXED_SPECIALS, FP8_QUOTIENT_F32),
        LOOM_SPIRV_FP8_ROW(DIVISION_FP8_NATIVE, FP8_PRESERVE, 0,
                           FP8_QUOTIENT_F32),
        LOOM_SPIRV_FP8_ROW(DIVISION_FP8_PORTABLE, INT8, 0,
                           FP8_FINITE_ARITHMETIC),
#undef LOOM_SPIRV_RELAXED_SPECIALS
#undef LOOM_SPIRV_FP8_ROW
#undef LOOM_SPIRV_BF16_ROW
#define LOOM_SPIRV_WIDEN_NARROW_ROW(family)                               \
  [LOOM_SPIRV_MATH_RULE_##family##_NARROW] = {                            \
      .match = LOOM_SPIRV_MATH_MATCH(LOOM_SCALAR_TYPE_SET_FLOAT_LE16, 0), \
      .recipe = LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND,                  \
      .decision_constraint =                                              \
          LOOM_SPIRV_MATH_CONSTRAINT_RECIPE_WIDEN_F32_ROUND,              \
  }
        [LOOM_SPIRV_MATH_RULE_LOGARITHM] =
            {
                .match = LOOM_SPIRV_MATH_MATCH(
                    LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_LOGARITHM,
                .decision_constraint =
                    LOOM_SPIRV_MATH_CONSTRAINT_RECIPE_RANGE_REDUCED_LOGARITHM,
            },
        LOOM_SPIRV_WIDEN_NARROW_ROW(LOGARITHM),
        LOOM_SPIRV_WIDEN_NARROW_ROW(TURNS),
        [LOOM_SPIRV_MATH_RULE_FOLDED_TURNS] =
            {
                .match =
                    {
                        .element_types =
                            LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64,
                        .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                        .shape = LOOM_TARGET_MATH_POLICY_SHAPE_ANY,
                        .feature_class = LOOM_SPIRV_MATH_FEATURE_CLASS_FLOAT64,
                    },
                .recipe = LOOM_TARGET_MATH_RECIPE_FOLDED_TURNS,
                .evaluation = LOOM_SPIRV_MATH_EVALUATION_WIDENED_F64,
                .decision_constraint =
                    LOOM_SPIRV_MATH_CONSTRAINT_RECIPE_FOLDED_TURNS,
            },
        [LOOM_SPIRV_MATH_RULE_FIXED_RADIANS_F32] =
            {
                .match =
                    {
                        .element_types = LOOM_SCALAR_TYPE_SET_F32 |
                                         LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
                        .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                        .feature_class = LOOM_SPIRV_MATH_FEATURE_CLASS_INT64,
                    },
                .recipe = LOOM_TARGET_MATH_RECIPE_FIXED_RADIANS_F32,
                .evaluation = LOOM_SPIRV_MATH_EVALUATION_WIDENED_F32,
                .decision_constraint =
                    LOOM_SPIRV_MATH_CONSTRAINT_RECIPE_FIXED_RADIANS_F32,
            },
        [LOOM_SPIRV_MATH_RULE_FIXED_TURNS_F32] =
            {
                .match =
                    {
                        .element_types = LOOM_SCALAR_TYPE_SET_F32,
                        .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                        .feature_class = LOOM_SPIRV_MATH_FEATURE_CLASS_INT64,
                    },
                .recipe = LOOM_TARGET_MATH_RECIPE_FIXED_TURNS_F32,
                .decision_constraint =
                    LOOM_SPIRV_MATH_CONSTRAINT_RECIPE_FIXED_TURNS_F32,
            },
        [LOOM_SPIRV_MATH_RULE_RADIANS_F32_WORD] =
            {
                .match = LOOM_SPIRV_MATH_MATCH(
                    LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
                    0),
                .recipe = LOOM_TARGET_MATH_POLICY_RECIPE_REJECT,
                .decision_constraint =
                    LOOM_SPIRV_MATH_CONSTRAINT_RADIANS_F32_WORD,
            },
        [LOOM_SPIRV_MATH_RULE_TURNS_F32_WORD] =
            {
                .match = LOOM_SPIRV_MATH_MATCH(LOOM_SCALAR_TYPE_SET_F32, 0),
                .recipe = LOOM_TARGET_MATH_POLICY_RECIPE_REJECT,
                .decision_constraint =
                    LOOM_SPIRV_MATH_CONSTRAINT_TURNS_F32_WORD,
            },
        [LOOM_SPIRV_MATH_RULE_EXPONENTIAL] =
            {
                .match = LOOM_SPIRV_MATH_MATCH(
                    LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_EXPONENTIAL,
                .decision_constraint =
                    LOOM_SPIRV_MATH_CONSTRAINT_RECIPE_RANGE_REDUCED_EXPONENTIAL,
            },
        LOOM_SPIRV_WIDEN_NARROW_ROW(EXPONENTIAL),
        [LOOM_SPIRV_MATH_RULE_ROUNDED_ROOT_F32] =
            {
                .match = LOOM_SPIRV_MATH_MATCH(LOOM_SCALAR_TYPE_SET_F32, 0),
                .decision_constraint = LOOM_SPIRV_MATH_CONSTRAINT_ROOT_ROUNDED,
            },
        [LOOM_SPIRV_MATH_RULE_ROUNDED_ROOT_F64] =
            {
                .match =
                    {
                        .element_types = LOOM_SCALAR_TYPE_SET_F64,
                        .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                        .shape = LOOM_TARGET_MATH_POLICY_SHAPE_ANY,
                        .feature_class =
                            LOOM_SPIRV_MATH_FEATURE_CLASS_FLOAT64_INT64,
                    },
                .decision_constraint = LOOM_SPIRV_MATH_CONSTRAINT_ROOT_ROUNDED,
            },
        LOOM_SPIRV_WIDEN_NARROW_ROW(ROUNDED_ROOT),
#undef LOOM_SPIRV_WIDEN_NARROW_ROW
        [LOOM_SPIRV_MATH_RULE_INVERSE_NARROW] =
            {
                .match =
                    LOOM_SPIRV_MATH_MATCH(LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
                                          LOOM_TARGET_MATH_FASTMATH_FLAG_AFN),
                .recipe = LOOM_TARGET_MATH_RECIPE_INVERSE_HYPERBOLIC_F32,
                .evaluation = LOOM_SPIRV_MATH_EVALUATION_WIDENED_F32,
                .decision_constraint =
                    LOOM_SPIRV_MATH_CONSTRAINT_RECIPE_INVERSE_HYPERBOLIC_F32,
            },
        [LOOM_SPIRV_MATH_RULE_RANGE_REDUCED_HYPERBOLIC_F32] =
            {
                .match = {.element_types = LOOM_SCALAR_TYPE_SET_F32 |
                                           LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
                          .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL},
                .recipe = LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_HYPERBOLIC,
                .evaluation = LOOM_SPIRV_MATH_EVALUATION_WIDENED_F32,
                .decision_constraint =
                    LOOM_SPIRV_MATH_CONSTRAINT_RECIPE_RANGE_REDUCED_HYPERBOLIC,
            },
        [LOOM_SPIRV_MATH_RULE_TRIGONOMETRIC_NARROW] =
            {
                .match =
                    LOOM_SPIRV_MATH_MATCH(LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
                                          LOOM_TARGET_MATH_FASTMATH_FLAG_AFN),
                .recipe = LOOM_TARGET_MATH_RECIPE_TRIGONOMETRIC_F32,
                .evaluation = LOOM_SPIRV_MATH_EVALUATION_WIDENED_F32,
                .decision_constraint =
                    LOOM_SPIRV_MATH_CONSTRAINT_RECIPE_TRIGONOMETRIC_F32,
            },
};

#undef LOOM_SPIRV_MATH_MATCH

#define LOOM_SPIRV_MATH_SPAN(start_, count_, fallback_) \
  {                                                     \
      .rule_start = (start_),                           \
      .rule_count = (count_),                           \
      .fallback_constraint = (fallback_),               \
  }

#define LOOM_SPIRV_MATH_RANGE(first_, last_, fallback_)                 \
  LOOM_SPIRV_MATH_SPAN(                                                 \
      LOOM_SPIRV_MATH_RULE_##first_,                                    \
      LOOM_SPIRV_MATH_RULE_##last_ - LOOM_SPIRV_MATH_RULE_##first_ + 1, \
      LOOM_SPIRV_MATH_CONSTRAINT_##fallback_)

static const loom_target_math_policy_rule_span_t
    kSpirvMathOperationSpans[LOOM_TARGET_MATH_OP_COUNT] = {
#define LOOM_SPIRV_MATH_F64_RECIPE_SPAN(op_, recipe_)               \
  [LOOM_TARGET_MATH_OP_##op_] =                                     \
      LOOM_SPIRV_MATH_SPAN(LOOM_SPIRV_MATH_RULE_##recipe_##_F64, 1, \
                           LOOM_SPIRV_MATH_CONSTRAINT_ELEMENT_F16_F32_F64)
        LOOM_SPIRV_MATH_F64_RECIPE_SPAN(ASINF, INVERSE_TRIGONOMETRY),
        LOOM_SPIRV_MATH_F64_RECIPE_SPAN(ACOSF, INVERSE_TRIGONOMETRY),
        LOOM_SPIRV_MATH_F64_RECIPE_SPAN(ATANF, INVERSE_TRIGONOMETRY),
        LOOM_SPIRV_MATH_F64_RECIPE_SPAN(ATAN2F, INVERSE_TRIGONOMETRY),
        LOOM_SPIRV_MATH_F64_RECIPE_SPAN(CBRTF, CUBE_ROOT),
        LOOM_SPIRV_MATH_F64_RECIPE_SPAN(ERFF, ERF),
        LOOM_SPIRV_MATH_F64_RECIPE_SPAN(ERFCF, SCALED_ERFC),
        LOOM_SPIRV_MATH_F64_RECIPE_SPAN(GELUF_ERF, SCALED_ERFC),
        LOOM_SPIRV_MATH_F64_RECIPE_SPAN(LOGISTICF, RANGE_REDUCED_ACTIVATION),
        LOOM_SPIRV_MATH_F64_RECIPE_SPAN(SOFTPLUSF, RANGE_REDUCED_ACTIVATION),
        LOOM_SPIRV_MATH_F64_RECIPE_SPAN(SILUF, RANGE_REDUCED_ACTIVATION),
        LOOM_SPIRV_MATH_F64_RECIPE_SPAN(GELUF_TANH, RANGE_REDUCED_ACTIVATION),
        LOOM_SPIRV_MATH_F64_RECIPE_SPAN(GELUF_LOGISTIC,
                                        RANGE_REDUCED_ACTIVATION),
#undef LOOM_SPIRV_MATH_F64_RECIPE_SPAN
#define LOOM_SPIRV_MATH_BINARY_ARITHMETIC(op, family, count)            \
  [LOOM_TARGET_MATH_OP_##op] =                                          \
      LOOM_SPIRV_MATH_SPAN(LOOM_SPIRV_MATH_RULE_##family##_BF16, count, \
                           LOOM_SPIRV_MATH_CONSTRAINT_FP8_REQUIRES_INT8)
        LOOM_SPIRV_MATH_BINARY_ARITHMETIC(ADDF, ARITHMETIC, 4),
        LOOM_SPIRV_MATH_BINARY_ARITHMETIC(SUBF, ARITHMETIC, 4),
        LOOM_SPIRV_MATH_BINARY_ARITHMETIC(MULF, ARITHMETIC, 4),
        LOOM_SPIRV_MATH_BINARY_ARITHMETIC(DIVF, DIVISION, 4),
#undef LOOM_SPIRV_MATH_BINARY_ARITHMETIC
#define LOOM_SPIRV_MATH_EXPONENTIAL_SPAN(op)          \
  [LOOM_TARGET_MATH_OP_##op] = LOOM_SPIRV_MATH_RANGE( \
      EXPONENTIAL, EXPONENTIAL_NARROW, ELEMENT_F16_F32_F64)
        LOOM_SPIRV_MATH_EXPONENTIAL_SPAN(EXPF),
        LOOM_SPIRV_MATH_EXPONENTIAL_SPAN(EXP2F),
        LOOM_SPIRV_MATH_EXPONENTIAL_SPAN(EXPM1F),
        LOOM_SPIRV_MATH_EXPONENTIAL_SPAN(SINHF),
        LOOM_SPIRV_MATH_EXPONENTIAL_SPAN(COSHF),
#undef LOOM_SPIRV_MATH_EXPONENTIAL_SPAN
        [LOOM_TARGET_MATH_OP_LOGF] = LOOM_SPIRV_MATH_RANGE(
            LOGARITHM, LOGARITHM_NARROW, ELEMENT_F16_F32_F64),
        [LOOM_TARGET_MATH_OP_LOG2F] = LOOM_SPIRV_MATH_RANGE(
            LOGARITHM, LOGARITHM_NARROW, ELEMENT_F16_F32_F64),
        [LOOM_TARGET_MATH_OP_LOG10F] = LOOM_SPIRV_MATH_RANGE(
            LOGARITHM, LOGARITHM_NARROW, ELEMENT_F16_F32_F64),
        [LOOM_TARGET_MATH_OP_LOG1PF] = LOOM_SPIRV_MATH_RANGE(
            LOGARITHM, LOGARITHM_NARROW, ELEMENT_F16_F32_F64),
        [LOOM_TARGET_MATH_OP_SQRTF] = LOOM_SPIRV_MATH_RANGE(
            ROUNDED_ROOT_F32, ROUNDED_ROOT_NARROW, ROOT_F64_WORD),
        [LOOM_TARGET_MATH_OP_RSQRTF] = LOOM_SPIRV_MATH_RANGE(
            ROUNDED_ROOT_F32, ROUNDED_ROOT_NARROW, ROOT_F64_WORD),
        [LOOM_TARGET_MATH_OP_SINF] = LOOM_SPIRV_MATH_RANGE(
            TRIGONOMETRIC_NARROW, RADIANS_F32_WORD, TRIGONOMETRIC_F16_F32),
        [LOOM_TARGET_MATH_OP_COSF] = LOOM_SPIRV_MATH_RANGE(
            TRIGONOMETRIC_NARROW, RADIANS_F32_WORD, TRIGONOMETRIC_F16_F32),
        [LOOM_TARGET_MATH_OP_TANF] = LOOM_SPIRV_MATH_RANGE(
            FIXED_RADIANS_F32, RADIANS_F32_WORD, TRIGONOMETRIC_F16_F32),
#define LOOM_SPIRV_MATH_PERIODIC_SPAN(op_)             \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_SPIRV_MATH_RANGE( \
      TURNS_NARROW, TURNS_F32_WORD, TURNS_REQUIRES_FLOAT64)
        LOOM_SPIRV_MATH_PERIODIC_SPAN(SINTURNSF),
        LOOM_SPIRV_MATH_PERIODIC_SPAN(COSTURNSF),
        LOOM_SPIRV_MATH_PERIODIC_SPAN(SINPIF),
        LOOM_SPIRV_MATH_PERIODIC_SPAN(COSPIF),
#undef LOOM_SPIRV_MATH_PERIODIC_SPAN
#define LOOM_SPIRV_MATH_INVERSE_SPAN(op_)                          \
  [LOOM_TARGET_MATH_OP_##op_] =                                    \
      LOOM_SPIRV_MATH_SPAN(LOOM_SPIRV_MATH_RULE_INVERSE_NARROW, 3, \
                           LOOM_SPIRV_MATH_CONSTRAINT_ELEMENT_F16_F32_F64)
        LOOM_SPIRV_MATH_INVERSE_SPAN(ASINHF),
        LOOM_SPIRV_MATH_INVERSE_SPAN(ACOSHF),
        LOOM_SPIRV_MATH_INVERSE_SPAN(ATANHF),
#undef LOOM_SPIRV_MATH_INVERSE_SPAN
        [LOOM_TARGET_MATH_OP_TANHF] = LOOM_SPIRV_MATH_RANGE(
            RANGE_REDUCED_HYPERBOLIC_F32, RANGE_REDUCED_HYPERBOLIC_F64,
            ELEMENT_F16_F32_F64),
};

#undef LOOM_SPIRV_MATH_RANGE
#undef LOOM_SPIRV_MATH_SPAN
#undef LOOM_SPIRV_MATH_ARCP_AFN

static const loom_target_math_policy_table_t kSpirvMathPolicyTable = {
    .operation_spans = kSpirvMathOperationSpans,
    .integer_fma_types = LOOM_SCALAR_TYPE_SET_FLOAT,
    .encoded_i8_feature_class = LOOM_SPIRV_MATH_FEATURE_CLASS_INT8,
    .encoded_i16_feature_class = LOOM_SPIRV_MATH_FEATURE_CLASS_INT16,
    .wide_fma_f16_feature_class = LOOM_SPIRV_MATH_FEATURE_CLASS_WIDE_FMA_F16,
    .wide_fma_f32_feature_class = LOOM_SPIRV_MATH_FEATURE_CLASS_WIDE_FMA_F32,
    .residue_fma_f32_feature_class = LOOM_SPIRV_MATH_FEATURE_CLASS_INT64,
    .rules = kSpirvMathRules,
    .default_constraint = LOOM_SPIRV_MATH_CONSTRAINT_OP_NATIVE_ARITHMETIC,
    .constraints = kSpirvMathConstraints,
    .constraint_strings =
        {
            .data = {(const char*)&kSpirvMathConstraintStrings},
            .data_length = {sizeof(kSpirvMathConstraintStrings)},
        },
    .evaluations = kSpirvMathEvaluations,
    .target_feature_masks = kSpirvMathTargetFeatureMasks,
};

static const loom_target_math_policy_t kSpirvMathPolicy = {
    .name = IREE_SVL("spirv-math"),
    .direct_rules = kSpirvMathDirectRules,
    .table = &kSpirvMathPolicyTable,
    .recipe_shape = LOOM_TARGET_MATH_RECIPE_SHAPE_FLAT,
    .f32_recipe_lanes = 4,
    .f64_recipe_lanes = 4,
    .scale_product = LOOM_TARGET_MATH_SCALE_PRODUCT_FIXED_POINT,
    .opaque_matrix_components = true,
    .may_flush_subnormals = true,
    .sqrt_negative_is_undefined = true,
};

static const loom_target_math_policy_registry_entry_t
    kSpirvMathPolicyEntries[] = {
        {/*.contract_set_stable_id=*/UINT64_C(0x5b86e123b2b92ba9),
         /*.policy=*/&kSpirvMathPolicy},
};

void loom_spirv_math_policy_registry_initialize(
    loom_target_math_policy_registry_t* out_registry) {
  loom_target_math_policy_registry_initialize_from_entries(
      kSpirvMathPolicyEntries, IREE_ARRAYSIZE(kSpirvMathPolicyEntries),
      out_registry);
}
