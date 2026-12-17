// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/wasm/math_policy.h"

#include <stddef.h>

#define LOOM_WASM_MATH_CONSTRAINTS(_)                                        \
  _(RECIPE_EXTENDED_POWER, recipe_extended_power,                            \
    "math.recipe.extended_power")                                            \
  _(RECIPE_RANGE_REDUCED_ACTIVATION, recipe_range_reduced_activation,        \
    "math.recipe.range_reduced_activation")                                  \
  _(RECIPE_RANGE_REDUCED_EXPONENTIAL, recipe_range_reduced_exponential,      \
    "math.recipe.range_reduced_exponential")                                 \
  _(ELEMENT_NATIVE_FLOAT, element_native_float, "math.element.native_float") \
  _(OP_NATIVE_FLOAT, op_native_float, "math.op.native_float")                \
  _(RECIPE_SILU_LOGISTIC_F32, recipe_silu_logistic_f32,                      \
    "math.recipe.silu_logistic_f32")                                         \
  _(RECIPE_GELU_TANH_F32, recipe_gelu_tanh_f32, "math.recipe.gelu_tanh_f32") \
  _(RECIPE_INVERSE_TRIGONOMETRY, recipe_inverse_trigonometry,                \
    "math.recipe.inverse_trigonometry")                                      \
  _(RECIPE_CUBE_ROOT, recipe_cube_root, "math.recipe.cube_root")             \
  _(RECIPE_ERF, recipe_erf, "math.recipe.erf")                               \
  _(RECIPE_SCALED_ERFC, recipe_scaled_erfc, "math.recipe.scaled_erfc")       \
  _(RECIPE_GELU_LOGISTIC_F32, recipe_gelu_logistic_f32,                      \
    "math.recipe.gelu_logistic_f32")                                         \
  _(RECIPE_TANH_RATIONAL_F32, recipe_tanh_rational_f32,                      \
    "math.recipe.tanh_rational_f32")                                         \
  _(OP_SUPPORTED, op_supported, "math.op.supported")                         \
  _(RECIPE_ROUND_AWAY, recipe_round_away, "math.recipe.round_away")          \
  _(RECIPE_RSQRT_SQRT_DIV, recipe_rsqrt_sqrt_div,                            \
    "math.recipe.rsqrt_sqrt_div")                                            \
  _(RECIPE_FIXED_RADIANS_F32, recipe_fixed_radians_f32,                      \
    "math.recipe.fixed_radians_f32")                                         \
  _(RADIANS_BINARY32, radians_binary32,                                      \
    "math.radians.requires_binary32_evaluation")                             \
  _(RECIPE_FOLDED_TURNS, recipe_folded_turns, "math.recipe.folded_turns")    \
  _(RECIPE_RANGE_REDUCED_LOGARITHM, recipe_range_reduced_logarithm,          \
    "math.recipe.range_reduced_logarithm")                                   \
  _(RECIPE_REMAINDER_U32, recipe_remainder_u32, "math.recipe.remainder_u32") \
  _(RECIPE_WIDEN_F32_ROUND, recipe_widen_f32_round,                          \
    "math.recipe.widen_f32_round")                                           \
  _(RECIPE_RANGE_REDUCED_HYPERBOLIC, recipe_range_reduced_hyperbolic,        \
    "math.recipe.range_reduced_hyperbolic")                                  \
  _(RECIPE_INVERSE_HYPERBOLIC_F32, recipe_inverse_hyperbolic_f32,            \
    "math.recipe.inverse_hyperbolic_f32")

enum loom_wasm_math_constraint_e {
  LOOM_WASM_MATH_CONSTRAINT_NONE = 0,
#define LOOM_WASM_MATH_CONSTRAINT_ENUM(name, field, value) \
  LOOM_WASM_MATH_CONSTRAINT_##name,
  LOOM_WASM_MATH_CONSTRAINTS(LOOM_WASM_MATH_CONSTRAINT_ENUM)
#undef LOOM_WASM_MATH_CONSTRAINT_ENUM
      LOOM_WASM_MATH_CONSTRAINT_COUNT_,
};

typedef struct loom_wasm_math_constraint_strings_t {
#define LOOM_WASM_MATH_CONSTRAINT_FIELD(name, field, value) \
  char field[sizeof(value)];
  LOOM_WASM_MATH_CONSTRAINTS(LOOM_WASM_MATH_CONSTRAINT_FIELD)
#undef LOOM_WASM_MATH_CONSTRAINT_FIELD
} loom_wasm_math_constraint_strings_t;

static const loom_wasm_math_constraint_strings_t kWasmMathConstraintStrings = {
#define LOOM_WASM_MATH_CONSTRAINT_VALUE(name, field, value) .field = value,
    LOOM_WASM_MATH_CONSTRAINTS(LOOM_WASM_MATH_CONSTRAINT_VALUE)
#undef LOOM_WASM_MATH_CONSTRAINT_VALUE
};

static const loom_string_ref_t
    kWasmMathConstraints[LOOM_WASM_MATH_CONSTRAINT_COUNT_ - 1] = {
#define LOOM_WASM_MATH_CONSTRAINT_REF(name, field, value)                      \
  [LOOM_WASM_MATH_CONSTRAINT_##name - 1] =                                     \
      LOOM_STRING_REF(0, offsetof(loom_wasm_math_constraint_strings_t, field), \
                      sizeof(value) - 1),
        LOOM_WASM_MATH_CONSTRAINTS(LOOM_WASM_MATH_CONSTRAINT_REF)
#undef LOOM_WASM_MATH_CONSTRAINT_REF
};

#undef LOOM_WASM_MATH_CONSTRAINTS

#define LOOM_WASM_MATH_DIRECT_RULE(element_types_, recipe_, evaluation_, \
                                   constraint_)                          \
  LOOM_TARGET_MATH_POLICY_DIRECT_RULE(                                   \
      element_types_, LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,              \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, recipe_,                      \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                               \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, evaluation_, constraint_,     \
      LOOM_WASM_MATH_CONSTRAINT_NONE)

#define LOOM_WASM_NATIVE_FLOAT_TYPES \
  (LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64)

enum loom_wasm_math_evaluation_e {
  LOOM_WASM_MATH_EVALUATION_NONE = 0,
  LOOM_WASM_MATH_EVALUATION_WIDENED_F32 = 1,
  LOOM_WASM_MATH_EVALUATION_WIDENED_F64,
};

static const loom_target_math_evaluation_t kWasmMathEvaluations[] = {
    [LOOM_WASM_MATH_EVALUATION_WIDENED_F32 - 1] =
        {
            .kind = LOOM_TARGET_MATH_EVALUATION_WIDENED,
            .accumulator_element_type = LOOM_SCALAR_TYPE_F32,
        },
    [LOOM_WASM_MATH_EVALUATION_WIDENED_F64 - 1] =
        {
            .kind = LOOM_TARGET_MATH_EVALUATION_WIDENED,
            .accumulator_element_type = LOOM_SCALAR_TYPE_F64,
        },
};

static const loom_target_math_policy_direct_rule_t
    kWasmMathDirectRules[LOOM_TARGET_MATH_OP_COUNT] = {
        [LOOM_TARGET_MATH_OP_POWF] = LOOM_WASM_MATH_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_FLOAT, LOOM_TARGET_MATH_RECIPE_EXTENDED_POWER,
            LOOM_WASM_MATH_EVALUATION_NONE,
            LOOM_WASM_MATH_CONSTRAINT_RECIPE_EXTENDED_POWER),
        [LOOM_TARGET_MATH_OP_REMF] = LOOM_WASM_MATH_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_FLOAT, LOOM_TARGET_MATH_RECIPE_REMAINDER_U32,
            LOOM_WASM_MATH_EVALUATION_NONE,
            LOOM_WASM_MATH_CONSTRAINT_RECIPE_REMAINDER_U32),
#define LOOM_WASM_MATH_LOGARITHM_RULE(op_)                  \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_WASM_MATH_DIRECT_RULE( \
      LOOM_WASM_NATIVE_FLOAT_TYPES,                         \
      LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_LOGARITHM,      \
      LOOM_WASM_MATH_EVALUATION_NONE,                       \
      LOOM_WASM_MATH_CONSTRAINT_RECIPE_RANGE_REDUCED_LOGARITHM)
        LOOM_WASM_MATH_LOGARITHM_RULE(LOGF),
        LOOM_WASM_MATH_LOGARITHM_RULE(LOG2F),
        LOOM_WASM_MATH_LOGARITHM_RULE(LOG10F),
        LOOM_WASM_MATH_LOGARITHM_RULE(LOG1PF),
#undef LOOM_WASM_MATH_LOGARITHM_RULE
#define LOOM_WASM_MATH_INVERSE_RULE(op_)                                   \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_TARGET_MATH_POLICY_DIRECT_RULE(       \
      LOOM_SCALAR_TYPE_SET_F32, LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,      \
      LOOM_TARGET_MATH_FASTMATH_FLAG_AFN,                                  \
      LOOM_TARGET_MATH_RECIPE_INVERSE_HYPERBOLIC_F32,                      \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                                 \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, LOOM_WASM_MATH_EVALUATION_NONE, \
      LOOM_WASM_MATH_CONSTRAINT_RECIPE_INVERSE_HYPERBOLIC_F32,             \
      LOOM_WASM_MATH_CONSTRAINT_NONE)
        LOOM_WASM_MATH_INVERSE_RULE(ASINHF),
        LOOM_WASM_MATH_INVERSE_RULE(ACOSHF),
        LOOM_WASM_MATH_INVERSE_RULE(ATANHF),
#undef LOOM_WASM_MATH_INVERSE_RULE
#define LOOM_WASM_MATH_F32_RECIPE_RULE(op_, recipe_, required_)               \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_TARGET_MATH_POLICY_DIRECT_RULE(          \
      LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_FLOAT_LE16,             \
      LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,                                   \
      LOOM_TARGET_MATH_FASTMATH_FLAG_##required_,                             \
      LOOM_TARGET_MATH_RECIPE_##recipe_, LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                                    \
      LOOM_WASM_MATH_EVALUATION_WIDENED_F32,                                  \
      LOOM_WASM_MATH_CONSTRAINT_RECIPE_##recipe_,                             \
      LOOM_WASM_MATH_CONSTRAINT_NONE)
        LOOM_WASM_MATH_F32_RECIPE_RULE(ASINF, INVERSE_TRIGONOMETRY, NONE),
        LOOM_WASM_MATH_F32_RECIPE_RULE(ACOSF, INVERSE_TRIGONOMETRY, NONE),
        LOOM_WASM_MATH_F32_RECIPE_RULE(ATANF, INVERSE_TRIGONOMETRY, NONE),
        LOOM_WASM_MATH_F32_RECIPE_RULE(ATAN2F, INVERSE_TRIGONOMETRY, NONE),
        LOOM_WASM_MATH_F32_RECIPE_RULE(CBRTF, CUBE_ROOT, NONE),
        LOOM_WASM_MATH_F32_RECIPE_RULE(ERFF, ERF, NONE),
        LOOM_WASM_MATH_F32_RECIPE_RULE(ERFCF, SCALED_ERFC, NONE),
        LOOM_WASM_MATH_F32_RECIPE_RULE(GELUF_ERF, SCALED_ERFC, NONE),
        LOOM_WASM_MATH_F32_RECIPE_RULE(LOGISTICF, RANGE_REDUCED_ACTIVATION,
                                       NONE),
        LOOM_WASM_MATH_F32_RECIPE_RULE(SOFTPLUSF, RANGE_REDUCED_ACTIVATION,
                                       NONE),
        LOOM_WASM_MATH_F32_RECIPE_RULE(SILUF, SILU_LOGISTIC_F32, NONE),
        LOOM_WASM_MATH_F32_RECIPE_RULE(GELUF_TANH, GELU_TANH_F32, NONE),
        LOOM_WASM_MATH_F32_RECIPE_RULE(GELUF_LOGISTIC, GELU_LOGISTIC_F32, NONE),
        LOOM_WASM_MATH_F32_RECIPE_RULE(TANHF, TANH_RATIONAL_F32, AFN),
#undef LOOM_WASM_MATH_F32_RECIPE_RULE
#define LOOM_WASM_MATH_RADIAN_RULE(op_)                           \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_WASM_MATH_DIRECT_RULE(       \
      LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_FLOAT_LE16, \
      LOOM_TARGET_MATH_RECIPE_FIXED_RADIANS_F32,                  \
      LOOM_WASM_MATH_EVALUATION_WIDENED_F32,                      \
      LOOM_WASM_MATH_CONSTRAINT_RECIPE_FIXED_RADIANS_F32)
        LOOM_WASM_MATH_RADIAN_RULE(SINF),
        LOOM_WASM_MATH_RADIAN_RULE(COSF),
        LOOM_WASM_MATH_RADIAN_RULE(TANF),
#undef LOOM_WASM_MATH_RADIAN_RULE
#define LOOM_WASM_MATH_PERIODIC_RULE(op_)                                 \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_WASM_MATH_DIRECT_RULE(               \
      LOOM_WASM_NATIVE_FLOAT_TYPES, LOOM_TARGET_MATH_RECIPE_FOLDED_TURNS, \
      LOOM_WASM_MATH_EVALUATION_WIDENED_F64,                              \
      LOOM_WASM_MATH_CONSTRAINT_RECIPE_FOLDED_TURNS)
        LOOM_WASM_MATH_PERIODIC_RULE(SINTURNSF),
        LOOM_WASM_MATH_PERIODIC_RULE(COSTURNSF),
        LOOM_WASM_MATH_PERIODIC_RULE(SINPIF),
        LOOM_WASM_MATH_PERIODIC_RULE(COSPIF),
#undef LOOM_WASM_MATH_PERIODIC_RULE
#define LOOM_WASM_MATH_EXPONENTIAL_RULE(op_)                \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_WASM_MATH_DIRECT_RULE( \
      LOOM_WASM_NATIVE_FLOAT_TYPES,                         \
      LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_EXPONENTIAL,    \
      LOOM_WASM_MATH_EVALUATION_NONE,                       \
      LOOM_WASM_MATH_CONSTRAINT_RECIPE_RANGE_REDUCED_EXPONENTIAL)
        LOOM_WASM_MATH_EXPONENTIAL_RULE(EXPF),
        LOOM_WASM_MATH_EXPONENTIAL_RULE(EXP2F),
        LOOM_WASM_MATH_EXPONENTIAL_RULE(EXPM1F),
        LOOM_WASM_MATH_EXPONENTIAL_RULE(SINHF),
        LOOM_WASM_MATH_EXPONENTIAL_RULE(COSHF),
#undef LOOM_WASM_MATH_EXPONENTIAL_RULE
        [LOOM_TARGET_MATH_OP_ADDF] = LOOM_WASM_MATH_DIRECT_RULE(
            LOOM_WASM_NATIVE_FLOAT_TYPES, LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_WASM_MATH_EVALUATION_NONE,
            LOOM_WASM_MATH_CONSTRAINT_OP_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_SUBF] = LOOM_WASM_MATH_DIRECT_RULE(
            LOOM_WASM_NATIVE_FLOAT_TYPES, LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_WASM_MATH_EVALUATION_NONE,
            LOOM_WASM_MATH_CONSTRAINT_OP_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_MULF] = LOOM_WASM_MATH_DIRECT_RULE(
            LOOM_WASM_NATIVE_FLOAT_TYPES, LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_WASM_MATH_EVALUATION_NONE,
            LOOM_WASM_MATH_CONSTRAINT_OP_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_DIVF] = LOOM_WASM_MATH_DIRECT_RULE(
            LOOM_WASM_NATIVE_FLOAT_TYPES, LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_WASM_MATH_EVALUATION_NONE,
            LOOM_WASM_MATH_CONSTRAINT_OP_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_CEILF] = LOOM_WASM_MATH_DIRECT_RULE(
            LOOM_WASM_NATIVE_FLOAT_TYPES, LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_WASM_MATH_EVALUATION_NONE,
            LOOM_WASM_MATH_CONSTRAINT_OP_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_FLOORF] = LOOM_WASM_MATH_DIRECT_RULE(
            LOOM_WASM_NATIVE_FLOAT_TYPES, LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_WASM_MATH_EVALUATION_NONE,
            LOOM_WASM_MATH_CONSTRAINT_OP_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_ROUNDEVENF] = LOOM_WASM_MATH_DIRECT_RULE(
            LOOM_WASM_NATIVE_FLOAT_TYPES, LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_WASM_MATH_EVALUATION_NONE,
            LOOM_WASM_MATH_CONSTRAINT_OP_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_ROUNDF] = LOOM_WASM_MATH_DIRECT_RULE(
            LOOM_WASM_NATIVE_FLOAT_TYPES, LOOM_TARGET_MATH_RECIPE_ROUND_AWAY,
            LOOM_WASM_MATH_EVALUATION_NONE,
            LOOM_WASM_MATH_CONSTRAINT_RECIPE_ROUND_AWAY),
        [LOOM_TARGET_MATH_OP_TRUNCF] = LOOM_WASM_MATH_DIRECT_RULE(
            LOOM_WASM_NATIVE_FLOAT_TYPES, LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_WASM_MATH_EVALUATION_NONE,
            LOOM_WASM_MATH_CONSTRAINT_OP_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_SQRTF] = LOOM_WASM_MATH_DIRECT_RULE(
            LOOM_WASM_NATIVE_FLOAT_TYPES, LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_WASM_MATH_EVALUATION_NONE,
            LOOM_WASM_MATH_CONSTRAINT_OP_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_RSQRTF] = LOOM_WASM_MATH_DIRECT_RULE(
            LOOM_WASM_NATIVE_FLOAT_TYPES,
            LOOM_TARGET_MATH_RECIPE_RSQRT_SQRT_DIV,
            LOOM_WASM_MATH_EVALUATION_NONE,
            LOOM_WASM_MATH_CONSTRAINT_RECIPE_RSQRT_SQRT_DIV),
};

#undef LOOM_WASM_MATH_DIRECT_RULE

#define LOOM_WASM_MATH_NARROW_MATCH(required_fastmath_flags_) \
  {                                                           \
      .element_types = LOOM_SCALAR_TYPE_SET_FLOAT_LE16,       \
      .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,   \
      .shape = LOOM_TARGET_MATH_POLICY_SHAPE_ANY,             \
      .required_fastmath_flags = (required_fastmath_flags_),  \
  }

enum loom_wasm_math_rule_e {
  LOOM_WASM_MATH_RULE_WIDEN_F32_NARROW = 0,
  LOOM_WASM_MATH_RULE_ROUND_AWAY_NARROW,
  LOOM_WASM_MATH_RULE_INVERSE_NARROW,
  LOOM_WASM_MATH_RULE_RANGE_REDUCED_HYPERBOLIC_F32,
  LOOM_WASM_MATH_RULE_RANGE_REDUCED_HYPERBOLIC_F64,
  LOOM_WASM_MATH_RULE_INVERSE_TRIGONOMETRY_F64,
  LOOM_WASM_MATH_RULE_CUBE_ROOT_F64,
  LOOM_WASM_MATH_RULE_ERF_F64,
  LOOM_WASM_MATH_RULE_SCALED_ERFC_F64,
  LOOM_WASM_MATH_RULE_RANGE_REDUCED_ACTIVATION_F64,
  LOOM_WASM_MATH_RULE_COUNT_,
};

static const loom_target_math_policy_rule_t
    kWasmMathRules[LOOM_WASM_MATH_RULE_COUNT_] = {
#define LOOM_WASM_MATH_F64_RECIPE_RULE(recipe_, flags_)                  \
  [LOOM_WASM_MATH_RULE_##recipe_##_F64] = {                              \
      .match = {.element_types = LOOM_SCALAR_TYPE_SET_F64,               \
                .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL},   \
      .recipe = LOOM_TARGET_MATH_RECIPE_##recipe_,                       \
      .recipe_fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_##flags_,  \
      .decision_constraint = LOOM_WASM_MATH_CONSTRAINT_RECIPE_##recipe_, \
  }
        LOOM_WASM_MATH_F64_RECIPE_RULE(INVERSE_TRIGONOMETRY, NONE),
        LOOM_WASM_MATH_F64_RECIPE_RULE(CUBE_ROOT, NONE),
        LOOM_WASM_MATH_F64_RECIPE_RULE(ERF, NONE),
        LOOM_WASM_MATH_F64_RECIPE_RULE(SCALED_ERFC, NONE),
        LOOM_WASM_MATH_F64_RECIPE_RULE(RANGE_REDUCED_ACTIVATION, NONE),
        LOOM_WASM_MATH_F64_RECIPE_RULE(RANGE_REDUCED_HYPERBOLIC, NONE),
#undef LOOM_WASM_MATH_F64_RECIPE_RULE
        [LOOM_WASM_MATH_RULE_WIDEN_F32_NARROW] =
            {
                .match = LOOM_WASM_MATH_NARROW_MATCH(
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND,
                .decision_constraint =
                    LOOM_WASM_MATH_CONSTRAINT_RECIPE_WIDEN_F32_ROUND,
            },
        [LOOM_WASM_MATH_RULE_ROUND_AWAY_NARROW] =
            {
                .match = LOOM_WASM_MATH_NARROW_MATCH(
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_ROUND_AWAY,
                .evaluation = LOOM_WASM_MATH_EVALUATION_WIDENED_F32,
                .decision_constraint =
                    LOOM_WASM_MATH_CONSTRAINT_RECIPE_ROUND_AWAY,
            },
        [LOOM_WASM_MATH_RULE_INVERSE_NARROW] =
            {
                .match = LOOM_WASM_MATH_NARROW_MATCH(
                    LOOM_TARGET_MATH_FASTMATH_FLAG_AFN),
                .recipe = LOOM_TARGET_MATH_RECIPE_INVERSE_HYPERBOLIC_F32,
                .evaluation = LOOM_WASM_MATH_EVALUATION_WIDENED_F32,
                .decision_constraint =
                    LOOM_WASM_MATH_CONSTRAINT_RECIPE_INVERSE_HYPERBOLIC_F32,
            },
        [LOOM_WASM_MATH_RULE_RANGE_REDUCED_HYPERBOLIC_F32] =
            {
                .match = {.element_types = LOOM_SCALAR_TYPE_SET_F32 |
                                           LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
                          .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL},
                .recipe = LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_HYPERBOLIC,
                .evaluation = LOOM_WASM_MATH_EVALUATION_WIDENED_F32,
                .decision_constraint =
                    LOOM_WASM_MATH_CONSTRAINT_RECIPE_RANGE_REDUCED_HYPERBOLIC,
            },
};

#undef LOOM_WASM_MATH_NARROW_MATCH

#define LOOM_WASM_MATH_SPAN(start_, count_, fallback_) \
  {                                                    \
      .rule_start = (start_),                          \
      .rule_count = (count_),                          \
      .fallback_constraint = (fallback_),              \
  }

#define LOOM_WASM_MATH_WIDEN_F32_SPAN                          \
  LOOM_WASM_MATH_SPAN(LOOM_WASM_MATH_RULE_WIDEN_F32_NARROW, 1, \
                      LOOM_WASM_MATH_CONSTRAINT_ELEMENT_NATIVE_FLOAT)

#define LOOM_WASM_MATH_ROUND_AWAY_SPAN                          \
  LOOM_WASM_MATH_SPAN(LOOM_WASM_MATH_RULE_ROUND_AWAY_NARROW, 1, \
                      LOOM_WASM_MATH_CONSTRAINT_ELEMENT_NATIVE_FLOAT)

static const loom_target_math_policy_rule_span_t
    kWasmMathOperationSpans[LOOM_TARGET_MATH_OP_COUNT] = {
#define LOOM_WASM_MATH_F64_RECIPE_SPAN(op_, recipe_)              \
  [LOOM_TARGET_MATH_OP_##op_] =                                   \
      LOOM_WASM_MATH_SPAN(LOOM_WASM_MATH_RULE_##recipe_##_F64, 1, \
                          LOOM_WASM_MATH_CONSTRAINT_ELEMENT_NATIVE_FLOAT)
        LOOM_WASM_MATH_F64_RECIPE_SPAN(ASINF, INVERSE_TRIGONOMETRY),
        LOOM_WASM_MATH_F64_RECIPE_SPAN(ACOSF, INVERSE_TRIGONOMETRY),
        LOOM_WASM_MATH_F64_RECIPE_SPAN(ATANF, INVERSE_TRIGONOMETRY),
        LOOM_WASM_MATH_F64_RECIPE_SPAN(ATAN2F, INVERSE_TRIGONOMETRY),
        LOOM_WASM_MATH_F64_RECIPE_SPAN(CBRTF, CUBE_ROOT),
        LOOM_WASM_MATH_F64_RECIPE_SPAN(ERFF, ERF),
        LOOM_WASM_MATH_F64_RECIPE_SPAN(ERFCF, SCALED_ERFC),
        LOOM_WASM_MATH_F64_RECIPE_SPAN(GELUF_ERF, SCALED_ERFC),
        LOOM_WASM_MATH_F64_RECIPE_SPAN(LOGISTICF, RANGE_REDUCED_ACTIVATION),
        LOOM_WASM_MATH_F64_RECIPE_SPAN(SOFTPLUSF, RANGE_REDUCED_ACTIVATION),
        LOOM_WASM_MATH_F64_RECIPE_SPAN(SILUF, RANGE_REDUCED_ACTIVATION),
        LOOM_WASM_MATH_F64_RECIPE_SPAN(GELUF_TANH, RANGE_REDUCED_ACTIVATION),
        LOOM_WASM_MATH_F64_RECIPE_SPAN(GELUF_LOGISTIC,
                                       RANGE_REDUCED_ACTIVATION),
#undef LOOM_WASM_MATH_F64_RECIPE_SPAN
#define LOOM_WASM_MATH_INVERSE_SPAN                          \
  LOOM_WASM_MATH_SPAN(LOOM_WASM_MATH_RULE_INVERSE_NARROW, 3, \
                      LOOM_WASM_MATH_CONSTRAINT_ELEMENT_NATIVE_FLOAT)
        [LOOM_TARGET_MATH_OP_ASINHF] = LOOM_WASM_MATH_INVERSE_SPAN,
        [LOOM_TARGET_MATH_OP_ACOSHF] = LOOM_WASM_MATH_INVERSE_SPAN,
        [LOOM_TARGET_MATH_OP_ATANHF] = LOOM_WASM_MATH_INVERSE_SPAN,
#undef LOOM_WASM_MATH_INVERSE_SPAN
        [LOOM_TARGET_MATH_OP_TANHF] = LOOM_WASM_MATH_SPAN(
            LOOM_WASM_MATH_RULE_RANGE_REDUCED_HYPERBOLIC_F32, 2,
            LOOM_WASM_MATH_CONSTRAINT_ELEMENT_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_SINF] = LOOM_WASM_MATH_SPAN(
            0, 0, LOOM_WASM_MATH_CONSTRAINT_RADIANS_BINARY32),
        [LOOM_TARGET_MATH_OP_COSF] = LOOM_WASM_MATH_SPAN(
            0, 0, LOOM_WASM_MATH_CONSTRAINT_RADIANS_BINARY32),
        [LOOM_TARGET_MATH_OP_TANF] = LOOM_WASM_MATH_SPAN(
            0, 0, LOOM_WASM_MATH_CONSTRAINT_RADIANS_BINARY32),
        [LOOM_TARGET_MATH_OP_SINTURNSF] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_COSTURNSF] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_SINPIF] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_COSPIF] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_LOGF] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_LOG2F] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_LOG10F] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_LOG1PF] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_EXPF] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_EXP2F] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_EXPM1F] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_SINHF] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_COSHF] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_ADDF] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_SUBF] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_MULF] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_DIVF] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_CEILF] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_FLOORF] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_ROUNDEVENF] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_ROUNDF] = LOOM_WASM_MATH_ROUND_AWAY_SPAN,
        [LOOM_TARGET_MATH_OP_TRUNCF] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_SQRTF] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
        [LOOM_TARGET_MATH_OP_RSQRTF] = LOOM_WASM_MATH_WIDEN_F32_SPAN,
};

#undef LOOM_WASM_MATH_WIDEN_F32_SPAN
#undef LOOM_WASM_MATH_ROUND_AWAY_SPAN
#undef LOOM_WASM_MATH_SPAN
#undef LOOM_WASM_NATIVE_FLOAT_TYPES

static const loom_target_math_policy_table_t kWasmMathPolicyTable = {
    .operation_spans = kWasmMathOperationSpans,
    .integer_fma_types =
        LOOM_SCALAR_TYPE_SET_8BIT_FLOAT | LOOM_SCALAR_TYPE_SET_F64,
    .wide_fma_types =
        LOOM_SCALAR_TYPE_SET_16BIT_FLOAT | LOOM_SCALAR_TYPE_SET_F32,
    .rules = kWasmMathRules,
    .evaluations = kWasmMathEvaluations,
    .default_constraint = LOOM_WASM_MATH_CONSTRAINT_OP_SUPPORTED,
    .constraints = kWasmMathConstraints,
    .constraint_strings =
        {
            .data = {(const char*)&kWasmMathConstraintStrings},
            .data_length = {sizeof(kWasmMathConstraintStrings)},
        },
};

static const loom_target_math_policy_t kWasmMathPolicy = {
    .name = IREE_SVL("wasm-math"),
    .direct_rules = kWasmMathDirectRules,
    .table = &kWasmMathPolicyTable,
    .recipe_shape = LOOM_TARGET_MATH_RECIPE_SHAPE_FLAT,
    .f32_recipe_lanes = 4,
    .f64_recipe_lanes = 2,
};

static const loom_target_math_policy_registry_entry_t kWasmMathPolicyEntries[] =
    {
        {/*.contract_set_stable_id=*/UINT64_C(0x49e70aa103499a7e),
         /*.policy=*/&kWasmMathPolicy},
};

void loom_wasm_math_policy_registry_initialize(
    loom_target_math_policy_registry_t* out_registry) {
  loom_target_math_policy_registry_initialize_from_entries(
      kWasmMathPolicyEntries, IREE_ARRAYSIZE(kWasmMathPolicyEntries),
      out_registry);
}
