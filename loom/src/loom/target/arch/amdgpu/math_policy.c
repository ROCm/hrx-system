// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amdgpu/math_policy.h"

#include <stddef.h>

#include "loom/target/arch/amdgpu/lower/kinds.h"
#include "loom/target/arch/amdgpu/target_info_defs.h"
#include "loom/transforms/math/library/sincos.h"

enum loom_amdgpu_math_policy_feature_bits_e {
  LOOM_AMDGPU_MATH_POLICY_FEATURE_NONE = 0u,
  LOOM_AMDGPU_MATH_POLICY_FEATURE_NATIVE_PACKED_BF16 = 1u << 0,
};

enum loom_amdgpu_math_feature_class_e {
  LOOM_AMDGPU_MATH_FEATURE_CLASS_NONE = 0,
  LOOM_AMDGPU_MATH_FEATURE_CLASS_NATIVE_PACKED_BF16 = 1,
};

static const loom_target_math_policy_feature_bits_t
    kAmdgpuMathPolicyFeatureMasks[] = {
        [LOOM_AMDGPU_MATH_FEATURE_CLASS_NATIVE_PACKED_BF16 - 1] =
            LOOM_AMDGPU_MATH_POLICY_FEATURE_NATIVE_PACKED_BF16,
};

#define LOOM_AMDGPU_MATH_CONSTRAINTS(_)                                      \
  _(RECIPE_EXTENDED_POWER, recipe_extended_power,                            \
    "math.recipe.extended_power")                                            \
  _(BASIC_KEEP, basic_keep, "math.basic.keep")                               \
  _(ELEMENT_NATIVE_FLOAT, element_native_float, "math.element.native_float") \
  _(RECIPE_RANGE_REDUCED_HYPERBOLIC, recipe_range_reduced_hyperbolic,        \
    "math.recipe.range_reduced_hyperbolic")                                  \
  _(OP_NATIVE_F32, op_native_f32, "math.op.native_f32")                      \
  _(OP_NATIVE_ROUNDING, op_native_rounding, "math.op.native_rounding")       \
  _(OP_NATIVE_ROUND_AFN, op_native_round_afn, "math.op.native_round_afn")    \
  _(OP_NATIVE_PACKED_BF16, op_native_packed_bf16, "math.op.native_pk_bf16")  \
  _(OP_NATIVE_RSQRT_AFN, op_native_rsqrt_afn, "math.op.native_rsqrt_afn")    \
  _(OP_NATIVE_SQRT, op_native_sqrt, "math.op.native_sqrt")                   \
  _(OP_SUPPORTED, op_supported, "math.op.supported")                         \
  _(RECIPE_COS_TURNS_F32, recipe_cos_turns_f32, "math.recipe.cos_turns_f32") \
  _(RECIPE_RANGE_REDUCED_EXPONENTIAL, recipe_range_reduced_exponential,      \
    "math.recipe.range_reduced_exponential")                                 \
  _(RECIPE_GRADUAL_EXP2_F32, recipe_gradual_exp2_f32,                        \
    "math.recipe.gradual_exp2_f32")                                          \
  _(RECIPE_EXP_EXP2_F32, recipe_exp_exp2_f32, "math.recipe.exp_exp2_f32")    \
  _(RECIPE_INVERSE_TRIGONOMETRY, recipe_inverse_trigonometry,                \
    "math.recipe.inverse_trigonometry")                                      \
  _(RECIPE_RANGE_REDUCED_ACTIVATION, recipe_range_reduced_activation,        \
    "math.recipe.range_reduced_activation")                                  \
  _(RECIPE_CUBE_ROOT, recipe_cube_root, "math.recipe.cube_root")             \
  _(RECIPE_CUBE_ROOT_LOG2_EXP2_F32, recipe_cube_root_log2_exp2_f32,          \
    "math.recipe.cube_root_log2_exp2_f32")                                   \
  _(RECIPE_ERF, recipe_erf, "math.recipe.erf")                               \
  _(RECIPE_SCALED_ERFC, recipe_scaled_erfc, "math.recipe.scaled_erfc")       \
  _(RECIPE_GELU_LOGISTIC_F32, recipe_gelu_logistic_f32,                      \
    "math.recipe.gelu_logistic_f32")                                         \
  _(RECIPE_GELU_TANH_F32, recipe_gelu_tanh_f32, "math.recipe.gelu_tanh_f32") \
  _(RECIPE_INVERSE_HYPERBOLIC_F32, recipe_inverse_hyperbolic_f32,            \
    "math.recipe.inverse_hyperbolic_f32")                                    \
  _(RECIPE_LOG_LOG2_F32, recipe_log_log2_f32, "math.recipe.log_log2_f32")    \
  _(RECIPE_LOGISTIC_EXP2_F32, recipe_logistic_exp2_f32,                      \
    "math.recipe.logistic_exp2_f32")                                         \
  _(RECIPE_POW_LOG2_EXP2_F32, recipe_pow_log2_exp2_f32,                      \
    "math.recipe.pow_log2_exp2_f32")                                         \
  _(RECIPE_ROUND_AWAY, recipe_round_away, "math.recipe.round_away")          \
  _(RECIPE_RSQRT_SQRT_DIV, recipe_rsqrt_sqrt_div,                            \
    "math.recipe.rsqrt_sqrt_div")                                            \
  _(RECIPE_SILU_LOGISTIC_F32, recipe_silu_logistic_f32,                      \
    "math.recipe.silu_logistic_f32")                                         \
  _(RECIPE_SIN_TURNS_F32, recipe_sin_turns_f32, "math.recipe.sin_turns_f32") \
  _(RECIPE_SOFTPLUS_EXP2_F32, recipe_softplus_exp2_f32,                      \
    "math.recipe.softplus_exp2_f32")                                         \
  _(RECIPE_TANH_LOGISTIC_F32, recipe_tanh_logistic_f32,                      \
    "math.recipe.tanh_logistic_f32")                                         \
  _(RECIPE_REDUCED_RADIANS, recipe_reduced_radians,                          \
    "math.recipe.reduced_radians")                                           \
  _(RECIPE_FOLDED_TURNS, recipe_folded_turns, "math.recipe.folded_turns")    \
  _(RECIPE_RANGE_REDUCED_LOGARITHM, recipe_range_reduced_logarithm,          \
    "math.recipe.range_reduced_logarithm")                                   \
  _(RECIPE_REMAINDER_U32, recipe_remainder_u32, "math.recipe.remainder_u32") \
  _(RECIPE_WIDEN_F32_ROUND, recipe_widen_f32_round,                          \
    "math.recipe.widen_f32_round")

enum loom_amdgpu_math_constraint_e {
  LOOM_AMDGPU_MATH_CONSTRAINT_NONE = 0,
#define LOOM_AMDGPU_MATH_CONSTRAINT_ENUM(name, field, value) \
  LOOM_AMDGPU_MATH_CONSTRAINT_##name,
  LOOM_AMDGPU_MATH_CONSTRAINTS(LOOM_AMDGPU_MATH_CONSTRAINT_ENUM)
#undef LOOM_AMDGPU_MATH_CONSTRAINT_ENUM
      LOOM_AMDGPU_MATH_CONSTRAINT_COUNT_,
};

typedef struct loom_amdgpu_math_constraint_strings_t {
#define LOOM_AMDGPU_MATH_CONSTRAINT_FIELD(name, field, value) \
  char field[sizeof(value)];
  LOOM_AMDGPU_MATH_CONSTRAINTS(LOOM_AMDGPU_MATH_CONSTRAINT_FIELD)
#undef LOOM_AMDGPU_MATH_CONSTRAINT_FIELD
} loom_amdgpu_math_constraint_strings_t;

static const loom_amdgpu_math_constraint_strings_t
    kAmdgpuMathConstraintStrings = {
#define LOOM_AMDGPU_MATH_CONSTRAINT_VALUE(name, field, value) .field = value,
        LOOM_AMDGPU_MATH_CONSTRAINTS(LOOM_AMDGPU_MATH_CONSTRAINT_VALUE)
#undef LOOM_AMDGPU_MATH_CONSTRAINT_VALUE
};

static const loom_string_ref_t
    kAmdgpuMathConstraints[LOOM_AMDGPU_MATH_CONSTRAINT_COUNT_ - 1] = {
#define LOOM_AMDGPU_MATH_CONSTRAINT_REF(name, field, value)      \
  [LOOM_AMDGPU_MATH_CONSTRAINT_##name - 1] = LOOM_STRING_REF(    \
      0, offsetof(loom_amdgpu_math_constraint_strings_t, field), \
      sizeof(value) - 1),
        LOOM_AMDGPU_MATH_CONSTRAINTS(LOOM_AMDGPU_MATH_CONSTRAINT_REF)
#undef LOOM_AMDGPU_MATH_CONSTRAINT_REF
};

#undef LOOM_AMDGPU_MATH_CONSTRAINTS

static_assert(LOOM_AMDGPU_MATH_CONSTRAINT_COUNT_ - 1 <= UINT8_MAX,
              "AMDGPU math constraints must fit in one byte");
static_assert(LOOM_AMDGPU_MAX_PACKED_16BIT_FLOAT_LANES <= UINT8_MAX,
              "AMDGPU math lane bounds must fit in one byte");

enum loom_amdgpu_math_evaluation_e {
  LOOM_AMDGPU_MATH_EVALUATION_NONE = 0,
  LOOM_AMDGPU_MATH_EVALUATION_SOURCE_F32 = 1,
  LOOM_AMDGPU_MATH_EVALUATION_WIDENED_F32 = 2,
  LOOM_AMDGPU_MATH_EVALUATION_WIDENED_F64,
};

static const loom_target_math_evaluation_t kAmdgpuMathEvaluations[] = {
    [LOOM_AMDGPU_MATH_EVALUATION_SOURCE_F32 - 1] =
        {
            .packet_lane_count = LOOM_AMDGPU_MAX_MEMORY_32BIT_LANES,
            .kind = LOOM_TARGET_MATH_EVALUATION_SOURCE,
            .accumulator_element_type = LOOM_SCALAR_TYPE_F32,
        },
    [LOOM_AMDGPU_MATH_EVALUATION_WIDENED_F32 - 1] =
        {
            .packet_lane_count = LOOM_AMDGPU_MAX_MEMORY_32BIT_LANES,
            .kind = LOOM_TARGET_MATH_EVALUATION_WIDENED,
            .accumulator_element_type = LOOM_SCALAR_TYPE_F32,
        },
    [LOOM_AMDGPU_MATH_EVALUATION_WIDENED_F64 - 1] =
        {
            .kind = LOOM_TARGET_MATH_EVALUATION_WIDENED,
            .accumulator_element_type = LOOM_SCALAR_TYPE_F64,
        },
};

#define LOOM_AMDGPU_MATH_FASTMATH_NONE LOOM_TARGET_MATH_FASTMATH_FLAG_NONE
#define LOOM_AMDGPU_MATH_FASTMATH_ARCP LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP
#define LOOM_AMDGPU_MATH_FASTMATH_AFN LOOM_TARGET_MATH_FASTMATH_FLAG_AFN
#define LOOM_AMDGPU_MATH_FASTMATH_ARCP_AFN \
  (LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP | LOOM_TARGET_MATH_FASTMATH_FLAG_AFN)

// A one-ULP binary32 native estimate rounds exactly for both FP8 roots and
// for binary16 reciprocal root. Binary16 sqrt can straddle a rounding
// boundary. Bfloat16 subnormals can reach the native instruction as binary32
// subnormals, which it flushes. Those two cases use ordinary binary32 math.
#define LOOM_AMDGPU_MATH_RULES(_)                                              \
  _(BINARY_NATIVE_BF16, LOOM_SCALAR_TYPE_SET_BF16, VECTOR, RANK_ONE_EVEN, 1,   \
    LOOM_AMDGPU_MAX_PACKED_16BIT_FLOAT_LANES, NONE, NATIVE_PACKED_BF16,        \
    UNKNOWN, NONE, NONE, NONE, OP_NATIVE_PACKED_BF16, NONE)                    \
  _(BINARY_WIDEN, LOOM_SCALAR_TYPE_SET_8BIT_FLOAT | LOOM_SCALAR_TYPE_SET_BF16, \
    ALL, ANY, 0, 0, NONE, NONE, WIDEN_F32_ROUND, NONE, NONE, NONE,             \
    RECIPE_WIDEN_F32_ROUND, NONE)                                              \
  _(LOGARITHM, LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64, ALL, ANY,  \
    0, 0, NONE, NONE, RANGE_REDUCED_LOGARITHM, NONE, NONE, NONE,               \
    RECIPE_RANGE_REDUCED_LOGARITHM, NONE)                                      \
  _(WIDEN_NARROW, LOOM_SCALAR_TYPE_SET_FLOAT_LE16, ALL, ANY, 0, 0, NONE, NONE, \
    WIDEN_F32_ROUND, NONE, NONE, NONE, RECIPE_WIDEN_F32_ROUND, NONE)           \
  _(FOLDED_TURNS, LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64, ALL,    \
    ANY, 0, 0, NONE, NONE, FOLDED_TURNS, NONE, NONE, WIDENED_F64,              \
    RECIPE_FOLDED_TURNS, NONE)                                                 \
  _(ANGLE_NARROW, LOOM_SCALAR_TYPE_SET_FLOAT_LE16, ALL, ANY, 0, 0, NONE, NONE, \
    INVERSE_TRIGONOMETRY, ARCP_AFN, NONE, WIDENED_F32,                         \
    RECIPE_INVERSE_TRIGONOMETRY, NONE)                                         \
  _(ANGLE_F64, LOOM_SCALAR_TYPE_SET_F64, ALL, ANY, 0, 0, NONE, NONE,           \
    INVERSE_TRIGONOMETRY, NONE, NONE, NONE, RECIPE_INVERSE_TRIGONOMETRY, NONE) \
  _(CUBE_ROOT_NARROW, LOOM_SCALAR_TYPE_SET_FLOAT_LE16, ALL, ANY, 0, 0, NONE,   \
    NONE, CUBE_ROOT_LOG2_EXP2_F32, AFN, NONE, WIDENED_F32,                     \
    RECIPE_CUBE_ROOT_LOG2_EXP2_F32, NONE)                                      \
  _(CUBE_ROOT_F64, LOOM_SCALAR_TYPE_SET_F64, ALL, ANY, 0, 0, NONE, NONE,       \
    CUBE_ROOT, NONE, NONE, NONE, RECIPE_CUBE_ROOT, NONE)                       \
  _(ERF_NARROW, LOOM_SCALAR_TYPE_SET_FLOAT_LE16, ALL, ANY, 0, 0, NONE, NONE,   \
    ERF, ARCP, NONE, WIDENED_F32, RECIPE_ERF, NONE)                            \
  _(ERF_F64, LOOM_SCALAR_TYPE_SET_F64, ALL, ANY, 0, 0, NONE, NONE, ERF, NONE,  \
    NONE, NONE, RECIPE_ERF, NONE)                                              \
  _(RANGE_REDUCED_ACTIVATION_F64, LOOM_SCALAR_TYPE_SET_F64, ALL, ANY, 0, 0,    \
    NONE, NONE, RANGE_REDUCED_ACTIVATION, NONE, NONE, NONE,                    \
    RECIPE_RANGE_REDUCED_ACTIVATION, NONE)                                     \
  _(SCALED_ERFC_NARROW, LOOM_SCALAR_TYPE_SET_FLOAT_LE16, ALL, ANY, 0, 0, NONE, \
    NONE, SCALED_ERFC, ARCP_AFN, NONE, WIDENED_F32, RECIPE_SCALED_ERFC, NONE)  \
  _(SCALED_ERFC_F64, LOOM_SCALAR_TYPE_SET_F64, ALL, ANY, 0, 0, NONE, NONE,     \
    SCALED_ERFC, NONE, NONE, NONE, RECIPE_SCALED_ERFC, NONE)                   \
  _(RSQRT_VECTOR_F64, LOOM_SCALAR_TYPE_SET_F64, VECTOR, ANY, 0, 0, NONE, NONE, \
    UNKNOWN, NONE, AFN, NONE, OP_SUPPORTED, NONE)                              \
  _(RSQRT_REWRITE, LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64, ALL,   \
    ANY, 0, 0, NONE, NONE, RSQRT_SQRT_DIV, NONE, AFN, NONE,                    \
    RECIPE_RSQRT_SQRT_DIV, NONE)                                               \
  _(ROOT_F16_RSQ, LOOM_SCALAR_TYPE_SET_F16, ALL, ANY, 0, 0, NONE, NONE,        \
    WIDEN_F32_ROUND, AFN, NONE, NONE, RECIPE_WIDEN_F32_ROUND, NONE)            \
  _(ROOT_FP8, LOOM_SCALAR_TYPE_SET_8BIT_FLOAT, ALL, ANY, 0, 0, NONE, NONE,     \
    WIDEN_F32_ROUND, AFN, NONE, NONE, RECIPE_WIDEN_F32_ROUND, NONE)            \
  _(ROOT_NARROW, LOOM_SCALAR_TYPE_SET_FLOAT_LE16, ALL, ANY, 0, 0, NONE, NONE,  \
    WIDEN_F32_ROUND, NONE, NONE, NONE, RECIPE_WIDEN_F32_ROUND, NONE)           \
  _(REDUCED_RADIANS, LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64, ALL, \
    STATIC_ELEMENTS, 0, 0, NONE, NONE, REDUCED_RADIANS, NONE, NONE, NONE,      \
    RECIPE_REDUCED_RADIANS, NONE)                                              \
  _(EXTENDED_POWER, LOOM_SCALAR_TYPE_SET_FLOAT, ALL, ANY, 0, 0, NONE, NONE,    \
    EXTENDED_POWER, NONE, NONE, NONE, RECIPE_EXTENDED_POWER, NONE)             \
  _(GRADUAL_EXP2_F32, LOOM_SCALAR_TYPE_SET_F32, ALL, ANY, 0, 0, NONE, NONE,    \
    GRADUAL_EXP2_F32, AFN, AFN, NONE, RECIPE_GRADUAL_EXP2_F32, NONE)           \
  _(EXPONENTIAL, LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64, ALL,     \
    ANY, 0, 0, NONE, NONE, RANGE_REDUCED_EXPONENTIAL, NONE, NONE, NONE,        \
    RECIPE_RANGE_REDUCED_EXPONENTIAL, NONE)                                    \
  _(ROUNDING_NARROW, LOOM_SCALAR_TYPE_SET_FLOAT_LE16, ALL, ANY, 0, 0, NONE,    \
    NONE, WIDEN_F32_ROUND, NONE, NONE, NONE, RECIPE_WIDEN_F32_ROUND, NONE)     \
  _(ROUND_REWRITE, LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64, ALL,   \
    ANY, 0, 0, NONE, NONE, ROUND_AWAY, NONE, AFN, NONE, RECIPE_ROUND_AWAY,     \
    NONE)                                                                      \
  _(INVERSE_NARROW, LOOM_SCALAR_TYPE_SET_FLOAT_LE16, ALL, ANY, 0, 0, AFN,      \
    NONE, INVERSE_HYPERBOLIC_F32, ARCP, NONE, WIDENED_F32,                     \
    RECIPE_INVERSE_HYPERBOLIC_F32, NONE)                                       \
  _(HYPERBOLIC_F32,                                                            \
    LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_FLOAT_LE16, ALL, ANY, 0,   \
    0, NONE, NONE, RANGE_REDUCED_HYPERBOLIC, NONE, NONE, WIDENED_F32,          \
    RECIPE_RANGE_REDUCED_HYPERBOLIC, NONE)                                     \
  _(HYPERBOLIC_F64, LOOM_SCALAR_TYPE_SET_F64, ALL, ANY, 0, 0, NONE, NONE,      \
    RANGE_REDUCED_HYPERBOLIC, NONE, NONE, NONE,                                \
    RECIPE_RANGE_REDUCED_HYPERBOLIC, NONE)

enum loom_amdgpu_math_rule_e {
#define LOOM_AMDGPU_MATH_RULE_ENUM(name, element_types, lane_domains, shape,  \
                                   minimum_lane_count, maximum_lane_count,    \
                                   required_fastmath, feature_class, recipe,  \
                                   recipe_fastmath, native_required_fastmath, \
                                   evaluation, decision, permission)          \
  LOOM_AMDGPU_MATH_RULE_##name,
  LOOM_AMDGPU_MATH_RULES(LOOM_AMDGPU_MATH_RULE_ENUM)
#undef LOOM_AMDGPU_MATH_RULE_ENUM
      LOOM_AMDGPU_MATH_RULE_COUNT_,
};

static const loom_target_math_policy_rule_t
    kAmdgpuMathRules[LOOM_AMDGPU_MATH_RULE_COUNT_] = {
#define LOOM_AMDGPU_MATH_RULE_ROW(                                           \
    name_, element_types_, lane_domains_, shape_, minimum_lane_count_,       \
    maximum_lane_count_, required_fastmath_, feature_class_, recipe_,        \
    recipe_fastmath_, native_required_fastmath_, evaluation_, decision_,     \
    permission_)                                                             \
  [LOOM_AMDGPU_MATH_RULE_##name_] = {                                        \
      .match =                                                               \
          {                                                                  \
              .element_types = (element_types_),                             \
              .minimum_lane_count = (minimum_lane_count_),                   \
              .maximum_lane_count = (maximum_lane_count_),                   \
              .lane_domains =                                                \
                  LOOM_TARGET_MATH_LANE_DOMAIN_SET_##lane_domains_,          \
              .shape = LOOM_TARGET_MATH_POLICY_SHAPE_##shape_,               \
              .required_fastmath_flags =                                     \
                  LOOM_AMDGPU_MATH_FASTMATH_##required_fastmath_,            \
              .feature_class =                                               \
                  LOOM_AMDGPU_MATH_FEATURE_CLASS_##feature_class_,           \
          },                                                                 \
      .recipe = LOOM_TARGET_MATH_RECIPE_##recipe_,                           \
      .recipe_fastmath_flags = LOOM_AMDGPU_MATH_FASTMATH_##recipe_fastmath_, \
      .native_required_fastmath_flags =                                      \
          LOOM_AMDGPU_MATH_FASTMATH_##native_required_fastmath_,             \
      .evaluation = LOOM_AMDGPU_MATH_EVALUATION_##evaluation_,               \
      .decision_constraint = LOOM_AMDGPU_MATH_CONSTRAINT_##decision_,        \
      .permission_constraint = LOOM_AMDGPU_MATH_CONSTRAINT_##permission_,    \
  },
        LOOM_AMDGPU_MATH_RULES(LOOM_AMDGPU_MATH_RULE_ROW)
#undef LOOM_AMDGPU_MATH_RULE_ROW
};

#undef LOOM_AMDGPU_MATH_RULES

// The four hardware directions are exact. Only AFN permits ties-away to
// use nearest-even directly. Strict ties-away uses the shared correction in
// F32 or F64. Every narrower input and its rounded integer fit exactly in F32.
#define LOOM_AMDGPU_NATIVE_ROUND_TYPE_MASK               \
  (LOOM_SCALAR_TYPE_SET_F16 | LOOM_SCALAR_TYPE_SET_F32 | \
   LOOM_SCALAR_TYPE_SET_F64)

#define LOOM_AMDGPU_MATH_DIRECT_RULES(_)                                       \
  _(REMF, LOOM_SCALAR_TYPE_SET_FLOAT, NONE, REMAINDER_U32, NONE, NONE,         \
    RECIPE_REMAINDER_U32, NONE)                                                \
  _(LOGISTICF, LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_FLOAT_LE16,     \
    NONE, LOGISTIC_EXP2_F32, ARCP_AFN, WIDENED_F32, RECIPE_LOGISTIC_EXP2_F32,  \
    NONE)                                                                      \
  _(SILUF, LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_FLOAT_LE16, NONE,   \
    SILU_LOGISTIC_F32, ARCP_AFN, WIDENED_F32, RECIPE_SILU_LOGISTIC_F32, NONE)  \
  _(SOFTPLUSF, LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_FLOAT_LE16,     \
    NONE, SOFTPLUS_EXP2_F32, ARCP_AFN, WIDENED_F32, RECIPE_SOFTPLUS_EXP2_F32,  \
    NONE)                                                                      \
  _(EXPF, LOOM_SCALAR_TYPE_SET_F32, AFN, EXP_EXP2_F32, NONE, NONE,             \
    RECIPE_EXP_EXP2_F32, NONE)                                                 \
  _(ASINF, LOOM_SCALAR_TYPE_SET_F32, NONE, INVERSE_TRIGONOMETRY, ARCP_AFN,     \
    SOURCE_F32, RECIPE_INVERSE_TRIGONOMETRY, NONE)                             \
  _(ACOSF, LOOM_SCALAR_TYPE_SET_F32, NONE, INVERSE_TRIGONOMETRY, ARCP_AFN,     \
    SOURCE_F32, RECIPE_INVERSE_TRIGONOMETRY, NONE)                             \
  _(ATANF, LOOM_SCALAR_TYPE_SET_F32, NONE, INVERSE_TRIGONOMETRY, ARCP_AFN,     \
    SOURCE_F32, RECIPE_INVERSE_TRIGONOMETRY, NONE)                             \
  _(ATAN2F, LOOM_SCALAR_TYPE_SET_F32, NONE, INVERSE_TRIGONOMETRY, ARCP_AFN,    \
    SOURCE_F32, RECIPE_INVERSE_TRIGONOMETRY, NONE)                             \
  _(CBRTF, LOOM_SCALAR_TYPE_SET_F32, NONE, CUBE_ROOT, NONE, SOURCE_F32,        \
    RECIPE_CUBE_ROOT, NONE)                                                    \
  _(ERFF, LOOM_SCALAR_TYPE_SET_F32, NONE, ERF, ARCP, SOURCE_F32, RECIPE_ERF,   \
    NONE)                                                                      \
  _(ERFCF, LOOM_SCALAR_TYPE_SET_F32, NONE, SCALED_ERFC, ARCP_AFN, SOURCE_F32,  \
    RECIPE_SCALED_ERFC, NONE)                                                  \
  _(GELUF_ERF, LOOM_SCALAR_TYPE_SET_F32, NONE, SCALED_ERFC, ARCP_AFN,          \
    SOURCE_F32, RECIPE_SCALED_ERFC, NONE)                                      \
  _(GELUF_TANH, LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_FLOAT_LE16,    \
    NONE, GELU_TANH_F32, ARCP_AFN, WIDENED_F32, RECIPE_GELU_TANH_F32, NONE)    \
  _(GELUF_LOGISTIC,                                                            \
    LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_FLOAT_LE16, NONE,          \
    GELU_LOGISTIC_F32, ARCP_AFN, WIDENED_F32, RECIPE_GELU_LOGISTIC_F32, NONE)  \
  _(ADDF,                                                                      \
    LOOM_SCALAR_TYPE_SET_F16 | LOOM_SCALAR_TYPE_SET_F32 |                      \
        LOOM_SCALAR_TYPE_SET_F64,                                              \
    NONE, UNKNOWN, NONE, NONE, BASIC_KEEP, NONE)                               \
  _(SUBF,                                                                      \
    LOOM_SCALAR_TYPE_SET_F16 | LOOM_SCALAR_TYPE_SET_F32 |                      \
        LOOM_SCALAR_TYPE_SET_F64,                                              \
    NONE, UNKNOWN, NONE, NONE, BASIC_KEEP, NONE)                               \
  _(MULF,                                                                      \
    LOOM_SCALAR_TYPE_SET_F16 | LOOM_SCALAR_TYPE_SET_F32 |                      \
        LOOM_SCALAR_TYPE_SET_F64,                                              \
    NONE, UNKNOWN, NONE, NONE, BASIC_KEEP, NONE)                               \
  _(DIVF, LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64, NONE, UNKNOWN,  \
    NONE, NONE, BASIC_KEEP, NONE)                                              \
  _(LOGF, LOOM_SCALAR_TYPE_SET_F32, AFN, LOG_LOG2_F32, NONE, NONE,             \
    RECIPE_LOG_LOG2_F32, NONE)                                                 \
  _(LOG2F, LOOM_SCALAR_TYPE_SET_F32, AFN, UNKNOWN, NONE, NONE, OP_NATIVE_F32,  \
    NONE)                                                                      \
  _(SINF, LOOM_SCALAR_TYPE_SET_F32, AFN, SIN_TURNS_F32, NONE, NONE,            \
    RECIPE_SIN_TURNS_F32, NONE)                                                \
  _(SINPIF, LOOM_SCALAR_TYPE_SET_F32, AFN, SIN_TURNS_F32, NONE, NONE,          \
    RECIPE_SIN_TURNS_F32, NONE)                                                \
  _(COSF, LOOM_SCALAR_TYPE_SET_F32, AFN, COS_TURNS_F32, NONE, NONE,            \
    RECIPE_COS_TURNS_F32, NONE)                                                \
  _(COSPIF, LOOM_SCALAR_TYPE_SET_F32, AFN, COS_TURNS_F32, NONE, NONE,          \
    RECIPE_COS_TURNS_F32, NONE)                                                \
  _(SINTURNSF, LOOM_SCALAR_TYPE_SET_F32, AFN, UNKNOWN, NONE, NONE,             \
    OP_NATIVE_F32, NONE)                                                       \
  _(COSTURNSF, LOOM_SCALAR_TYPE_SET_F32, AFN, UNKNOWN, NONE, NONE,             \
    OP_NATIVE_F32, NONE)                                                       \
  _(TANHF, LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_FLOAT_LE16, AFN,    \
    TANH_LOGISTIC_F32, ARCP_AFN, WIDENED_F32, RECIPE_TANH_LOGISTIC_F32, NONE)  \
  _(POWF, LOOM_SCALAR_TYPE_SET_F32, AFN, POW_LOG2_EXP2_F32, NONE, NONE,        \
    RECIPE_POW_LOG2_EXP2_F32, NONE)                                            \
  _(CEILF, LOOM_AMDGPU_NATIVE_ROUND_TYPE_MASK, NONE, UNKNOWN, NONE, NONE,      \
    OP_NATIVE_ROUNDING, NONE)                                                  \
  _(FLOORF, LOOM_AMDGPU_NATIVE_ROUND_TYPE_MASK, NONE, UNKNOWN, NONE, NONE,     \
    OP_NATIVE_ROUNDING, NONE)                                                  \
  _(ROUNDF, LOOM_AMDGPU_NATIVE_ROUND_TYPE_MASK, AFN, UNKNOWN, NONE, NONE,      \
    OP_NATIVE_ROUND_AFN, NONE)                                                 \
  _(ROUNDEVENF, LOOM_AMDGPU_NATIVE_ROUND_TYPE_MASK, NONE, UNKNOWN, NONE, NONE, \
    OP_NATIVE_ROUNDING, NONE)                                                  \
  _(TRUNCF, LOOM_AMDGPU_NATIVE_ROUND_TYPE_MASK, NONE, UNKNOWN, NONE, NONE,     \
    OP_NATIVE_ROUNDING, NONE)                                                  \
  _(SQRTF, LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64, NONE, UNKNOWN, \
    NONE, NONE, OP_NATIVE_SQRT, NONE)                                          \
  _(RSQRTF, LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64, AFN, UNKNOWN, \
    NONE, NONE, OP_NATIVE_RSQRT_AFN, NONE)                                     \
  _(EXP2F, LOOM_SCALAR_TYPE_SET_F32, AFN, UNKNOWN, NONE, NONE, OP_NATIVE_F32,  \
    NONE)                                                                      \
  _(ASINHF, LOOM_SCALAR_TYPE_SET_F32, AFN, INVERSE_HYPERBOLIC_F32, NONE,       \
    SOURCE_F32, RECIPE_INVERSE_HYPERBOLIC_F32, NONE)                           \
  _(ACOSHF, LOOM_SCALAR_TYPE_SET_F32, AFN, INVERSE_HYPERBOLIC_F32, NONE,       \
    SOURCE_F32, RECIPE_INVERSE_HYPERBOLIC_F32, NONE)                           \
  _(ATANHF, LOOM_SCALAR_TYPE_SET_F32, AFN, INVERSE_HYPERBOLIC_F32, ARCP,       \
    SOURCE_F32, RECIPE_INVERSE_HYPERBOLIC_F32, NONE)

static const loom_target_math_policy_direct_rule_t
    kAmdgpuMathDirectRules[LOOM_TARGET_MATH_OP_COUNT] = {
#define LOOM_AMDGPU_MATH_DIRECT_RULE_ROW(                               \
    op_, element_types_, required_fastmath_, recipe_, recipe_fastmath_, \
    evaluation_, decision_, permission_)                                \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_TARGET_MATH_POLICY_DIRECT_RULE(    \
      element_types_, LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,             \
      LOOM_AMDGPU_MATH_FASTMATH_##required_fastmath_,                   \
      LOOM_TARGET_MATH_RECIPE_##recipe_,                                \
      LOOM_AMDGPU_MATH_FASTMATH_##recipe_fastmath_,                     \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                              \
      LOOM_AMDGPU_MATH_EVALUATION_##evaluation_,                        \
      LOOM_AMDGPU_MATH_CONSTRAINT_##decision_,                          \
      LOOM_AMDGPU_MATH_CONSTRAINT_##permission_),
        LOOM_AMDGPU_MATH_DIRECT_RULES(LOOM_AMDGPU_MATH_DIRECT_RULE_ROW)
#undef LOOM_AMDGPU_MATH_DIRECT_RULE_ROW
};

#undef LOOM_AMDGPU_MATH_DIRECT_RULES
#undef LOOM_AMDGPU_NATIVE_ROUND_TYPE_MASK
#undef LOOM_AMDGPU_MATH_FASTMATH_ARCP_AFN
#undef LOOM_AMDGPU_MATH_FASTMATH_AFN
#undef LOOM_AMDGPU_MATH_FASTMATH_ARCP
#undef LOOM_AMDGPU_MATH_FASTMATH_NONE

// Operations can share overlapping rule spans. Name both endpoints of
// each range to catch accidental insertions when building the compiler.
#define LOOM_AMDGPU_MATH_SPANS(SINGLE, RANGE)                            \
  SINGLE(LOGISTICF, RANGE_REDUCED_ACTIVATION_F64, OP_SUPPORTED)          \
  SINGLE(SILUF, RANGE_REDUCED_ACTIVATION_F64, OP_SUPPORTED)              \
  SINGLE(SOFTPLUSF, RANGE_REDUCED_ACTIVATION_F64, OP_SUPPORTED)          \
  RANGE(EXPF, EXPONENTIAL, ROUNDING_NARROW, 2, OP_SUPPORTED)             \
  RANGE(ASINF, ANGLE_NARROW, ANGLE_F64, 2, OP_SUPPORTED)                 \
  RANGE(ACOSF, ANGLE_NARROW, ANGLE_F64, 2, OP_SUPPORTED)                 \
  RANGE(ATANF, ANGLE_NARROW, ANGLE_F64, 2, OP_SUPPORTED)                 \
  RANGE(ATAN2F, ANGLE_NARROW, ANGLE_F64, 2, OP_SUPPORTED)                \
  RANGE(CBRTF, CUBE_ROOT_NARROW, CUBE_ROOT_F64, 2, OP_SUPPORTED)         \
  RANGE(ERFF, ERF_NARROW, ERF_F64, 2, OP_SUPPORTED)                      \
  RANGE(ERFCF, SCALED_ERFC_NARROW, SCALED_ERFC_F64, 2, OP_SUPPORTED)     \
  RANGE(GELUF_ERF, SCALED_ERFC_NARROW, SCALED_ERFC_F64, 2, OP_SUPPORTED) \
  SINGLE(GELUF_TANH, RANGE_REDUCED_ACTIVATION_F64, OP_SUPPORTED)         \
  SINGLE(GELUF_LOGISTIC, RANGE_REDUCED_ACTIVATION_F64, OP_SUPPORTED)     \
  RANGE(ADDF, BINARY_NATIVE_BF16, BINARY_WIDEN, 2, BASIC_KEEP)           \
  RANGE(SUBF, BINARY_NATIVE_BF16, BINARY_WIDEN, 2, BASIC_KEEP)           \
  RANGE(MULF, BINARY_NATIVE_BF16, BINARY_WIDEN, 2, BASIC_KEEP)           \
  SINGLE(DIVF, WIDEN_NARROW, BASIC_KEEP)                                 \
  RANGE(LOGF, LOGARITHM, WIDEN_NARROW, 2, OP_SUPPORTED)                  \
  RANGE(LOG2F, LOGARITHM, WIDEN_NARROW, 2, OP_SUPPORTED)                 \
  RANGE(LOG10F, LOGARITHM, WIDEN_NARROW, 2, OP_SUPPORTED)                \
  RANGE(LOG1PF, LOGARITHM, WIDEN_NARROW, 2, OP_SUPPORTED)                \
  RANGE(SINF, ROOT_NARROW, REDUCED_RADIANS, 2, ELEMENT_NATIVE_FLOAT)     \
  RANGE(COSF, ROOT_NARROW, REDUCED_RADIANS, 2, ELEMENT_NATIVE_FLOAT)     \
  RANGE(TANF, ROOT_NARROW, REDUCED_RADIANS, 2, ELEMENT_NATIVE_FLOAT)     \
  RANGE(SINTURNSF, WIDEN_NARROW, FOLDED_TURNS, 2, OP_SUPPORTED)          \
  RANGE(SINPIF, WIDEN_NARROW, FOLDED_TURNS, 2, OP_SUPPORTED)             \
  RANGE(COSTURNSF, WIDEN_NARROW, FOLDED_TURNS, 2, OP_SUPPORTED)          \
  RANGE(COSPIF, WIDEN_NARROW, FOLDED_TURNS, 2, OP_SUPPORTED)             \
  RANGE(TANHF, HYPERBOLIC_F32, HYPERBOLIC_F64, 2, OP_SUPPORTED)          \
  SINGLE(POWF, EXTENDED_POWER, OP_SUPPORTED)                             \
  SINGLE(CEILF, ROUNDING_NARROW, OP_SUPPORTED)                           \
  SINGLE(FLOORF, ROUNDING_NARROW, OP_SUPPORTED)                          \
  RANGE(ROUNDF, ROUNDING_NARROW, ROUND_REWRITE, 2, OP_SUPPORTED)         \
  SINGLE(ROUNDEVENF, ROUNDING_NARROW, OP_SUPPORTED)                      \
  SINGLE(TRUNCF, ROUNDING_NARROW, OP_SUPPORTED)                          \
  RANGE(SQRTF, ROOT_FP8, ROOT_NARROW, 2, ELEMENT_NATIVE_FLOAT)           \
  RANGE(RSQRTF, RSQRT_VECTOR_F64, ROOT_NARROW, 5, ELEMENT_NATIVE_FLOAT)  \
  RANGE(EXP2F, GRADUAL_EXP2_F32, ROUNDING_NARROW, 3, OP_SUPPORTED)       \
  RANGE(EXPM1F, EXPONENTIAL, ROUNDING_NARROW, 2, OP_SUPPORTED)           \
  RANGE(SINHF, EXPONENTIAL, ROUNDING_NARROW, 2, OP_SUPPORTED)            \
  RANGE(COSHF, EXPONENTIAL, ROUNDING_NARROW, 2, OP_SUPPORTED)            \
  RANGE(ASINHF, INVERSE_NARROW, HYPERBOLIC_F64, 3, OP_SUPPORTED)         \
  RANGE(ACOSHF, INVERSE_NARROW, HYPERBOLIC_F64, 3, OP_SUPPORTED)         \
  RANGE(ATANHF, INVERSE_NARROW, HYPERBOLIC_F64, 3, OP_SUPPORTED)

#define LOOM_AMDGPU_MATH_SKIP(...)
#define LOOM_AMDGPU_MATH_CHECK_RANGE(op, first, last, count, fallback) \
  static_assert(LOOM_AMDGPU_MATH_RULE_##last ==                        \
                    LOOM_AMDGPU_MATH_RULE_##first + (count) - 1,       \
                #op " requires contiguous rules from " #first " to " #last);
LOOM_AMDGPU_MATH_SPANS(LOOM_AMDGPU_MATH_SKIP, LOOM_AMDGPU_MATH_CHECK_RANGE)
#undef LOOM_AMDGPU_MATH_CHECK_RANGE
#undef LOOM_AMDGPU_MATH_SKIP

static const loom_target_math_policy_rule_span_t
    kAmdgpuMathOperationSpans[LOOM_TARGET_MATH_OP_COUNT] = {
#define LOOM_AMDGPU_MATH_SPAN_ROW(op_, start_, count_, fallback_)     \
  [LOOM_TARGET_MATH_OP_##op_] = {                                     \
      .rule_start = (start_),                                         \
      .rule_count = (count_),                                         \
      .fallback_constraint = LOOM_AMDGPU_MATH_CONSTRAINT_##fallback_, \
  },
#define LOOM_AMDGPU_MATH_SINGLE(op, rule, fallback) \
  LOOM_AMDGPU_MATH_SPAN_ROW(op, LOOM_AMDGPU_MATH_RULE_##rule, 1, fallback)
#define LOOM_AMDGPU_MATH_RANGE(op, first, last, count, fallback) \
  LOOM_AMDGPU_MATH_SPAN_ROW(op, LOOM_AMDGPU_MATH_RULE_##first, count, fallback)
        LOOM_AMDGPU_MATH_SPANS(LOOM_AMDGPU_MATH_SINGLE, LOOM_AMDGPU_MATH_RANGE)
#undef LOOM_AMDGPU_MATH_RANGE
#undef LOOM_AMDGPU_MATH_SINGLE
#undef LOOM_AMDGPU_MATH_SPAN_ROW
};

#undef LOOM_AMDGPU_MATH_SPANS

static const loom_target_math_policy_match_t kAmdgpuMathFmaForms[] = {
    {
        .element_types = LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64,
        .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
        .shape = LOOM_TARGET_MATH_POLICY_SHAPE_ANY,
    },
    {
        .element_types = LOOM_SCALAR_TYPE_SET_F16,
        .minimum_lane_count = 1,
        .maximum_lane_count = LOOM_AMDGPU_MAX_PACKED_16BIT_FLOAT_LANES,
        .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
        .shape = LOOM_TARGET_MATH_POLICY_SHAPE_RANK_ONE_EVEN,
    },
    {
        .element_types = LOOM_SCALAR_TYPE_SET_BF16,
        .minimum_lane_count = 1,
        .maximum_lane_count = LOOM_AMDGPU_MAX_PACKED_16BIT_FLOAT_LANES,
        .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
        .shape = LOOM_TARGET_MATH_POLICY_SHAPE_RANK_ONE_EVEN,
        .feature_class = LOOM_AMDGPU_MATH_FEATURE_CLASS_NATIVE_PACKED_BF16,
    },
};

static const loom_target_math_policy_table_t kAmdgpuMathPolicyTable = {
    .source_functions = loom_math_sincos_library,
    .operation_spans = kAmdgpuMathOperationSpans,
    .rules = kAmdgpuMathRules,
    .fma_forms = kAmdgpuMathFmaForms,
    .fma_form_count = IREE_ARRAYSIZE(kAmdgpuMathFmaForms),
    .integer_fma_types = LOOM_SCALAR_TYPE_SET_8BIT_FLOAT,
    .wide_fma_types = LOOM_SCALAR_TYPE_SET_BF16,
    .f16_extension_types = LOOM_SCALAR_TYPE_SET_F8E5M2,
    .default_constraint = LOOM_AMDGPU_MATH_CONSTRAINT_OP_SUPPORTED,
    .constraints = kAmdgpuMathConstraints,
    .constraint_strings =
        {
            .data = {(const char*)&kAmdgpuMathConstraintStrings},
            .data_length = {sizeof(kAmdgpuMathConstraintStrings)},
        },
    .evaluations = kAmdgpuMathEvaluations,
    .policy_feature_masks = kAmdgpuMathPolicyFeatureMasks,
};

// Two-input recipes can exhaust the mask registers even when both inputs
// fit. Evaluate each pair of memory packets together. Larger vectors stay
// intact for the store planner to stream.
#define LOOM_AMDGPU_MATH_CAPTURE                                \
  {                                                             \
      .source_lanes = LOOM_AMDGPU_MAX_SCALARIZED_32BIT_LANES,   \
      .widened_lanes = LOOM_AMDGPU_MAX_VECTOR_STORAGE_ELEMENTS, \
  }

static const loom_target_math_policy_t kAmdgpuMathPolicy = {
    .name = IREE_SVL("amdgpu-math"),
    .direct_rules = kAmdgpuMathDirectRules,
    .table = &kAmdgpuMathPolicyTable,
    .recipe_shape = LOOM_TARGET_MATH_RECIPE_SHAPE_FLAT,
    .binary_capture = LOOM_AMDGPU_MATH_CAPTURE,
};

// A wave64 predicate occupies a pair of scalar registers per lane. Keep
// the independent memory transfers, and evaluate expensive recipes a few
// lanes at a time before their masks and temporaries exhaust the registers.
static const loom_target_math_policy_t kAmdgpuWave64MathPolicy = {
    .name = IREE_SVL("amdgpu-math"),
    .direct_rules = kAmdgpuMathDirectRules,
    .table = &kAmdgpuMathPolicyTable,
    .recipe_shape = LOOM_TARGET_MATH_RECIPE_SHAPE_FLAT,
    .unary_capture = LOOM_AMDGPU_MATH_CAPTURE,
    .binary_capture = LOOM_AMDGPU_MATH_CAPTURE,
};

static const loom_target_math_policy_t kAmdgpuNativePackedBf16MathPolicy = {
    .name = IREE_SVL("amdgpu-native-packed-bf16-math"),
    .direct_rules = kAmdgpuMathDirectRules,
    .table = &kAmdgpuMathPolicyTable,
    .feature_bits = LOOM_AMDGPU_MATH_POLICY_FEATURE_NATIVE_PACKED_BF16,
    .recipe_shape = LOOM_TARGET_MATH_RECIPE_SHAPE_FLAT,
    .binary_capture = LOOM_AMDGPU_MATH_CAPTURE,
};

#undef LOOM_AMDGPU_MATH_CAPTURE

static const loom_target_math_policy_registry_entry_t
    kAmdgpuMathPolicyEntries[] = {
#define LOOM_AMDGPU_TARGET_DESCRIPTOR_SET(                                      \
    symbol_suffix, bundle_name, snapshot_name, key, stable_id,                  \
    descriptor_set_flags, wavefront_size, workgroup_storage_byte_limit)         \
  {                                                                             \
      .contract_set_stable_id = stable_id,                                      \
      .policy =                                                                 \
          ((descriptor_set_flags &                                              \
            LOOM_AMDGPU_DESCRIPTOR_SET_INFO_FLAG_NATIVE_PACKED_BF16_ARITHMETIC) \
               ? &kAmdgpuNativePackedBf16MathPolicy                             \
           : wavefront_size == 64 ? &kAmdgpuWave64MathPolicy                    \
                                  : &kAmdgpuMathPolicy),                        \
  },
#include "loom/target/arch/amdgpu/target_records_tables.inl"
#undef LOOM_AMDGPU_TARGET_DESCRIPTOR_SET
};

void loom_amdgpu_math_policy_registry_initialize(
    loom_target_math_policy_registry_t* out_registry) {
  loom_target_math_policy_registry_initialize_from_entries(
      kAmdgpuMathPolicyEntries, IREE_ARRAYSIZE(kAmdgpuMathPolicyEntries),
      out_registry);
}
