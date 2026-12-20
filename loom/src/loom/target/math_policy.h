// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Target math legalization policy.
//
// Semantic math ops carry source-level intent such as logistic, SiLU, softplus,
// and GELU formula families. Targets decide whether those ops can remain in IR,
// must rewrite through a target-independent recipe, or are illegal for the
// selected contract set. The policy surface is intentionally target-neutral:
// target packages contribute compact contract-key tables without leaking
// backend descriptors into the math pass.

#ifndef LOOM_TARGET_MATH_POLICY_H_
#define LOOM_TARGET_MATH_POLICY_H_

#include "iree/base/api.h"
#include "loom/ir/scalar_type.h"
#include "loom/ir/types.h"
#include "loom/pass/environment.h"
#include "loom/pass/types.h"
#include "loom/target/types.h"
#include "loom/util/string_pool.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_target_math_source_function_t
    loom_target_math_source_function_t;
typedef struct loom_target_math_policy_t loom_target_math_policy_t;
typedef struct loom_target_math_policy_registry_t
    loom_target_math_policy_registry_t;
typedef struct loom_target_compile_report_t loom_target_compile_report_t;

typedef enum loom_target_math_op_e {
  LOOM_TARGET_MATH_OP_UNKNOWN = 0,
  LOOM_TARGET_MATH_OP_LOGISTICF = 1,
  LOOM_TARGET_MATH_OP_SILUF = 2,
  LOOM_TARGET_MATH_OP_SOFTPLUSF = 3,
  LOOM_TARGET_MATH_OP_EXPF = 4,
  LOOM_TARGET_MATH_OP_ERFF = 5,
  LOOM_TARGET_MATH_OP_GELUF_ERF = 6,
  LOOM_TARGET_MATH_OP_GELUF_TANH = 7,
  LOOM_TARGET_MATH_OP_GELUF_LOGISTIC = 8,
  LOOM_TARGET_MATH_OP_ADDF = 9,
  LOOM_TARGET_MATH_OP_MULF = 10,
  LOOM_TARGET_MATH_OP_LOGF = 11,
  LOOM_TARGET_MATH_OP_LOG2F = 12,
  LOOM_TARGET_MATH_OP_SINF = 13,
  LOOM_TARGET_MATH_OP_COSF = 14,
  LOOM_TARGET_MATH_OP_SINTURNSF = 15,
  LOOM_TARGET_MATH_OP_COSTURNSF = 16,
  LOOM_TARGET_MATH_OP_TANHF = 17,
  LOOM_TARGET_MATH_OP_POWF = 18,
  LOOM_TARGET_MATH_OP_CEILF = 19,
  LOOM_TARGET_MATH_OP_FLOORF = 20,
  LOOM_TARGET_MATH_OP_ROUNDF = 21,
  LOOM_TARGET_MATH_OP_ROUNDEVENF = 22,
  LOOM_TARGET_MATH_OP_TRUNCF = 23,
  LOOM_TARGET_MATH_OP_SUBF = 24,
  LOOM_TARGET_MATH_OP_SQRTF = 25,
  LOOM_TARGET_MATH_OP_RSQRTF = 26,
  LOOM_TARGET_MATH_OP_EXP2F = 27,
  LOOM_TARGET_MATH_OP_ASINHF = 28,
  LOOM_TARGET_MATH_OP_ACOSHF = 29,
  LOOM_TARGET_MATH_OP_ATANHF = 30,
  LOOM_TARGET_MATH_OP_DIVF = 31,
  LOOM_TARGET_MATH_OP_CBRTF = 32,
  LOOM_TARGET_MATH_OP_LOG10F = 33,
  LOOM_TARGET_MATH_OP_LOG1PF = 34,
  LOOM_TARGET_MATH_OP_EXPM1F = 35,
  LOOM_TARGET_MATH_OP_SINHF = 36,
  LOOM_TARGET_MATH_OP_COSHF = 37,
  LOOM_TARGET_MATH_OP_ASINF = 38,
  LOOM_TARGET_MATH_OP_ACOSF = 39,
  LOOM_TARGET_MATH_OP_ATANF = 40,
  LOOM_TARGET_MATH_OP_ATAN2F = 41,
  LOOM_TARGET_MATH_OP_TANF = 42,
  LOOM_TARGET_MATH_OP_ERFCF = 43,
  LOOM_TARGET_MATH_OP_REMF = 44,
  LOOM_TARGET_MATH_OP_SINPIF = 45,
  LOOM_TARGET_MATH_OP_COSPIF = 46,
} loom_target_math_op_t;

// Number of operation ordinals available to operation-indexed policy tables.
#define LOOM_TARGET_MATH_OP_COUNT ((int)LOOM_TARGET_MATH_OP_COSPIF + 1)

typedef enum loom_target_math_lane_domain_e {
  LOOM_TARGET_MATH_LANE_DOMAIN_UNKNOWN = 0,
  LOOM_TARGET_MATH_LANE_DOMAIN_SCALAR = 1,
  LOOM_TARGET_MATH_LANE_DOMAIN_VECTOR = 2,
} loom_target_math_lane_domain_t;

// Number of lane-domain ordinals available to name tables.
#define LOOM_TARGET_MATH_LANE_DOMAIN_COUNT \
  ((int)LOOM_TARGET_MATH_LANE_DOMAIN_VECTOR + 1)

typedef uint8_t loom_target_math_lane_domain_set_t;
enum loom_target_math_lane_domain_set_bits_e {
  LOOM_TARGET_MATH_LANE_DOMAIN_SET_NONE = 0u,
  LOOM_TARGET_MATH_LANE_DOMAIN_SET_SCALAR =
      1u << LOOM_TARGET_MATH_LANE_DOMAIN_SCALAR,
  LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR =
      1u << LOOM_TARGET_MATH_LANE_DOMAIN_VECTOR,
  LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL =
      LOOM_TARGET_MATH_LANE_DOMAIN_SET_SCALAR |
      LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
};

// Mirrors the scalar/vector FastMathFlags bit layout so target policy decisions
// can be projected into generated source ops without per-dialect tables.
typedef enum loom_target_math_fastmath_flag_bits_e {
  LOOM_TARGET_MATH_FASTMATH_FLAG_NONE = 0u,
  LOOM_TARGET_MATH_FASTMATH_FLAG_REASSOC = 1u << 0,
  LOOM_TARGET_MATH_FASTMATH_FLAG_NNAN = 1u << 1,
  LOOM_TARGET_MATH_FASTMATH_FLAG_NINF = 1u << 2,
  LOOM_TARGET_MATH_FASTMATH_FLAG_NSZ = 1u << 3,
  LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP = 1u << 4,
  LOOM_TARGET_MATH_FASTMATH_FLAG_CONTRACT = 1u << 5,
  LOOM_TARGET_MATH_FASTMATH_FLAG_AFN = 1u << 6,
  LOOM_TARGET_MATH_FASTMATH_FLAG_FAST = 0x7Fu,
} loom_target_math_fastmath_flag_bits_t;
typedef uint8_t loom_target_math_fastmath_flags_t;

// Positive source requirements, independent of fast-math permissions.
typedef uint8_t loom_target_math_requirement_flags_t;
enum loom_target_math_requirement_flag_bits_e {
  // Preserve trigonometric zero signs. Matches the source TrigonometryMathFlags
  // bit.
  LOOM_TARGET_MATH_REQUIREMENT_FLAG_PRESERVE = 1u << 7,
};

// Mirrors the scalar/vector FloatConversionFlags bit layout so target-selected
// evaluation policies can be projected into generated conversion ops.
typedef enum loom_target_math_float_conversion_flag_bits_e {
  LOOM_TARGET_MATH_FLOAT_CONVERSION_FLAG_NONE = 0u,
  LOOM_TARGET_MATH_FLOAT_CONVERSION_FLAG_DAZ = 1u << 0,
  LOOM_TARGET_MATH_FLOAT_CONVERSION_FLAG_FTZ = 1u << 1,
} loom_target_math_float_conversion_flag_bits_t;
typedef uint8_t loom_target_math_float_conversion_flags_t;

typedef uint8_t loom_target_math_policy_action_t;
enum loom_target_math_policy_action_e {
  LOOM_TARGET_MATH_POLICY_ACTION_UNKNOWN = 0,
  LOOM_TARGET_MATH_POLICY_ACTION_KEEP = 1,
  LOOM_TARGET_MATH_POLICY_ACTION_REWRITE = 2,
  LOOM_TARGET_MATH_POLICY_ACTION_REJECT = 3,
};

typedef uint8_t loom_target_math_recipe_t;
enum loom_target_math_recipe_e {
  LOOM_TARGET_MATH_RECIPE_UNKNOWN = 0,
  LOOM_TARGET_MATH_RECIPE_LOGISTIC_EXP2_F32 = 1,
  LOOM_TARGET_MATH_RECIPE_SILU_LOGISTIC_F32 = 2,
  LOOM_TARGET_MATH_RECIPE_SOFTPLUS_EXP2_F32 = 3,
  LOOM_TARGET_MATH_RECIPE_EXP_EXP2_F32 = 4,
  LOOM_TARGET_MATH_RECIPE_GELU_TANH_F32 = 5,
  LOOM_TARGET_MATH_RECIPE_GELU_LOGISTIC_F32 = 6,
  LOOM_TARGET_MATH_RECIPE_ERF = 7,
  LOOM_TARGET_MATH_RECIPE_SCALED_ERFC = 8,
  LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND = 9,
  LOOM_TARGET_MATH_RECIPE_LOG_LOG2_F32 = 10,
  LOOM_TARGET_MATH_RECIPE_SIN_TURNS_F32 = 11,
  LOOM_TARGET_MATH_RECIPE_COS_TURNS_F32 = 12,
  LOOM_TARGET_MATH_RECIPE_TANH_LOGISTIC_F32 = 13,
  LOOM_TARGET_MATH_RECIPE_POW_LOG2_EXP2_F32 = 14,
  LOOM_TARGET_MATH_RECIPE_ROUND_AWAY = 15,
  LOOM_TARGET_MATH_RECIPE_LOGISTIC_TANH_F32 = 16,
  LOOM_TARGET_MATH_RECIPE_RSQRT_SQRT_DIV = 17,
  LOOM_TARGET_MATH_RECIPE_APPROXIMATE_EXP2_F32 = 18,
  LOOM_TARGET_MATH_RECIPE_APPROXIMATE_SIN_TURNS_F32 = 19,
  LOOM_TARGET_MATH_RECIPE_APPROXIMATE_COS_TURNS_F32 = 20,
  LOOM_TARGET_MATH_RECIPE_INVERSE_HYPERBOLIC_F32 = 21,
  LOOM_TARGET_MATH_RECIPE_RSQRT_NEWTON_ONE = 22,
  LOOM_TARGET_MATH_RECIPE_RSQRT_NEWTON_TWO = 23,
  LOOM_TARGET_MATH_RECIPE_TRIGONOMETRIC_F32 = 24,
  LOOM_TARGET_MATH_RECIPE_PRESERVE_TRIGONOMETRIC_ZEROS = 25,
  LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_LOGARITHM = 26,
  LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_EXPONENTIAL = 27,
  LOOM_TARGET_MATH_RECIPE_FOLDED_TURNS = 28,
  // Evaluate FP8 division with a guarded intermediate rounding precision.
  LOOM_TARGET_MATH_RECIPE_FP8_QUOTIENT_F32 = 29,
  // Use only finite nonzero F32 operands and reconstruct FP8 special results.
  LOOM_TARGET_MATH_RECIPE_FP8_FINITE_ARITHMETIC = 30,
  // Reduce exact significands using at most 32-bit unsigned division.
  LOOM_TARGET_MATH_RECIPE_REMAINDER_U32 = 31,
  LOOM_TARGET_MATH_RECIPE_REDUCED_RADIANS = 32,
  // Reduce exact counts of binary16 minimum subnormals in one 64-bit word.
  LOOM_TARGET_MATH_RECIPE_REMAINDER_U64 = 33,
  // Rescale native binary32 exp2 when its output would be subnormal.
  LOOM_TARGET_MATH_RECIPE_GRADUAL_EXP2_F32 = 34,
  // Evaluate a small dyadic power whose exponent was proved constant.
  LOOM_TARGET_MATH_RECIPE_FIXED_POWER = 35,
  // Use a native binary64 operation and round directly to a narrow result.
  LOOM_TARGET_MATH_RECIPE_WIDEN_F64_ROUND = 36,
  // Carry extra precision through the logarithm and exponent product.
  LOOM_TARGET_MATH_RECIPE_EXTENDED_POWER = 37,
  // Recover the correctly rounded square root from the integer significand.
  LOOM_TARGET_MATH_RECIPE_RESTORING_SQRT_F32 = 38,
  // Round the integer-significand quotient once, including gradual underflow.
  LOOM_TARGET_MATH_RECIPE_RESTORING_DIV_F32 = 39,
  // Reduce periodic f32 phases exactly and evaluate their first octant in
  // integer lanes.
  LOOM_TARGET_MATH_RECIPE_FIXED_TURNS_F32 = 40,
  // Reduce radians in Q62 and evaluate one quarter wave in integer lanes.
  LOOM_TARGET_MATH_RECIPE_FIXED_RADIANS_F32 = 41,
  // Round to an integral value in the original sign-magnitude encoding.
  LOOM_TARGET_MATH_RECIPE_ROUND_INTEGRAL = 42,
  // Form the binary64 rounding mask with a 32-bit variable shift.
  LOOM_TARGET_MATH_RECIPE_ROUND_INTEGRAL_U32 = 43,
  // Evaluate the bounded rational approximation to binary32 tanh.
  LOOM_TARGET_MATH_RECIPE_TANH_RATIONAL_F32 = 44,
  // Reduce inverse angles to an octant or a complementary half-angle.
  LOOM_TARGET_MATH_RECIPE_INVERSE_TRIGONOMETRY = 45,
  // Divide the binary exponent into thirds and correct a centered significand.
  LOOM_TARGET_MATH_RECIPE_CUBE_ROOT = 46,
  // Reduce sigmoid, its weighted forms and softplus to a bounded exponential.
  LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_ACTIVATION = 47,
  // Reduce tanh, asinh, acosh, and atanh about multiples of log(2)/2.
  LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_HYPERBOLIC = 48,
  // Round a product once using a required FMA with a negative-zero addend.
  LOOM_TARGET_MATH_RECIPE_MUL_FMA = 49,
  // Round narrow cube roots with F32 log2 and exp2 accurate to one ULP.
  LOOM_TARGET_MATH_RECIPE_CUBE_ROOT_LOG2_EXP2_F32 = 50,
};

// Number of recipe ordinals available to recipe-indexed metadata tables.
#define LOOM_TARGET_MATH_RECIPE_COUNT \
  ((int)LOOM_TARGET_MATH_RECIPE_CUBE_ROOT_LOG2_EXP2_F32 + 1)

// Reserved byte selecting REJECT in a policy rule instead of a recipe.
#define LOOM_TARGET_MATH_POLICY_RECIPE_REJECT UINT8_MAX

// Representation used to evaluate a target-neutral math recipe.
typedef uint8_t loom_target_math_evaluation_kind_t;
enum loom_target_math_evaluation_kind_e {
  // Evaluate every value in the authored scalar or vector representation.
  LOOM_TARGET_MATH_EVALUATION_SOURCE = 0,
  // Evaluate one vector packet with narrow grouped products accumulated into
  // wider lanes. Products use vector.dot2f's two-input grouping.
  LOOM_TARGET_MATH_EVALUATION_GROUPED_PRODUCT = 1,
  // Preserve scalar/vector shape while evaluating in wider element lanes.
  // Operands are extended once and the result is rounded once on export.
  LOOM_TARGET_MATH_EVALUATION_WIDENED = 2,
  // Evaluate a fixed-width F32 packet in a shared private function. The
  // product type describes the available multiplier, not the source precision.
  LOOM_TARGET_MATH_EVALUATION_CALLABLE_PACKET = 3,
};

// Subnormal permissions applied at the representation boundaries of a
// target-selected math evaluation.
typedef struct loom_target_math_evaluation_conversion_t {
  // Permissions used when importing authored operands into accumulator lanes.
  loom_target_math_float_conversion_flags_t input_flags;
  // Permissions used when rounding accumulator values into product lanes.
  loom_target_math_float_conversion_flags_t product_flags;
  // Permissions used when restoring accumulator values to the authored type.
  loom_target_math_float_conversion_flags_t result_flags;
} loom_target_math_evaluation_conversion_t;

typedef struct loom_target_math_evaluation_t {
  // Physical lanes of a fixed packet, or the preferred width of an
  // ordinary recipe when the policy limits captured per-thread inputs.
  uint16_t packet_lane_count;
  // Evaluation mechanism selected for the recipe.
  loom_target_math_evaluation_kind_t kind;
  // Element type to which multiplication operands are rounded.
  loom_scalar_type_t product_element_type;
  // Element type used for constants, sums, and nonlinear primitives.
  loom_scalar_type_t accumulator_element_type;
  // Conversion policy for the evaluation's representation boundaries.
  loom_target_math_evaluation_conversion_t conversion;
} loom_target_math_evaluation_t;

typedef struct loom_target_math_query_t {
  // Resolved target bundle owning the policy decision.
  const loom_target_bundle_t* target_bundle;
  // Semantic math operation requested by the source op.
  loom_target_math_op_t math_op;
  // Whether the source op computes one scalar lane or a vector of lanes.
  loom_target_math_lane_domain_t lane_domain;
  // Full source value type carried by the op result.
  loom_type_t value_type;
  // Scalar element type of |value_type|.
  loom_scalar_type_t element_type;
  // Fast-math permission bits projected into the target-neutral bit layout.
  loom_target_math_fastmath_flags_t fastmath_flags;
  // Positive requirements retained independently of approximation permissions.
  loom_target_math_requirement_flags_t requirement_flags;
} loom_target_math_query_t;

typedef struct loom_target_math_policy_decision_t {
  // Action selected by the target policy.
  loom_target_math_policy_action_t action;
  // Recipe selected when |action| is REWRITE.
  loom_target_math_recipe_t recipe;
  // Extra fast-math permissions the selected target recipe may use internally.
  // Recipe builders apply these only to generated operations covered by the
  // recipe's error contract.
  loom_target_math_fastmath_flags_t recipe_fastmath_flags;
  // Source fast-math permissions required to select an available target-native
  // form instead of this decision. Zero means no native alternative is known.
  loom_target_math_fastmath_flags_t native_required_fastmath_flags;
  // Representation used while evaluating the selected recipe. A zero-
  // initialized descriptor preserves the authored source representation.
  loom_target_math_evaluation_t evaluation;
  // One-based policy constraint ordinal for diagnostics, or zero.
  uint8_t constraint;
} loom_target_math_policy_decision_t;

// Interpretation of the lane-count bounds in a policy rule.
typedef uint8_t loom_target_math_policy_shape_t;
enum loom_target_math_policy_shape_e {
  // Match without inspecting the value shape.
  LOOM_TARGET_MATH_POLICY_SHAPE_ANY = 0,
  // Match a scalar as one lane or a static rank-one vector by lane count.
  LOOM_TARGET_MATH_POLICY_SHAPE_RANK_ONE = 1,
  // Match a scalar as one lane or a static vector by total element count.
  LOOM_TARGET_MATH_POLICY_SHAPE_STATIC_ELEMENTS = 2,
  // Match a static rank-one vector with an even lane count.
  LOOM_TARGET_MATH_POLICY_SHAPE_RANK_ONE_EVEN = 3,
};

typedef uint8_t loom_target_math_policy_feature_bits_t;

// Query-dependent predicates shared by operation and FMA policy rows.
typedef struct loom_target_math_policy_match_t {
  // Scalar element types accepted by the row.
  loom_scalar_type_set_t element_types;
  // Inclusive lower lane-count bound for shape-aware rows.
  uint8_t minimum_lane_count;
  // Inclusive upper lane-count bound, or zero when unbounded.
  uint8_t maximum_lane_count;
  // Scalar/vector source domains accepted by the row.
  loom_target_math_lane_domain_set_t lane_domains;
  // Interpretation of the lane-count bounds.
  loom_target_math_policy_shape_t shape;
  // Source fast-math permissions required by the row.
  loom_target_math_fastmath_flags_t required_fastmath_flags;
  // One-based policy/target feature-mask class required by the row, or zero.
  uint8_t feature_class;
} loom_target_math_policy_match_t;

// Contiguous rule range selected directly by a math operation ordinal.
typedef struct loom_target_math_policy_rule_span_t {
  // First row in the policy rule table.
  uint16_t rule_start;
  // Number of ordered rows belonging to the operation.
  uint8_t rule_count;
  // One-based constraint ordinal reported when no row matches.
  uint8_t fallback_constraint;
} loom_target_math_policy_rule_span_t;

// Match and result bytes loaded together for the common direct query path.
typedef struct loom_target_math_policy_direct_header_t {
  // Element types occupy bits 0-15, lane domains bits 16-23, and required
  // fast-math permissions bits 24-31.
  uint32_t match;
  // Action selected by the row.
  loom_target_math_policy_action_t action;
  // Rewrite recipe selected by the row, or UNKNOWN.
  loom_target_math_recipe_t recipe;
  // Extra fast-math permissions granted inside the selected recipe.
  loom_target_math_fastmath_flags_t recipe_fastmath_flags;
  // Permissions required to select a known native alternative.
  loom_target_math_fastmath_flags_t native_required_fastmath_flags;
} loom_target_math_policy_direct_header_t;

// Direct operation decision for the common element/lane/permission-only path.
// Rows requiring shape or target-feature matching use ordered policy rules.
typedef struct loom_target_math_policy_direct_rule_t {
  // Match and decision bytes consumed by every successful direct query.
  iree_alignas(16) loom_target_math_policy_direct_header_t header;
  // One-based evaluation descriptor ordinal, or zero for source evaluation.
  uint8_t evaluation;
  // One-based constraint ordinal naming the selected decision.
  uint8_t decision_constraint;
  // Immediate rejection constraint when required permissions are absent.
  uint8_t permission_constraint;
} loom_target_math_policy_direct_rule_t;

#define LOOM_TARGET_MATH_POLICY_DIRECT_RULE(                               \
    element_types_, lane_domains_, required_fastmath_flags_, recipe_,      \
    recipe_fastmath_flags_, native_required_fastmath_flags_, evaluation_,  \
    decision_constraint_, permission_constraint_)                          \
  {                                                                        \
      .header =                                                            \
          {                                                                \
              .match = (uint32_t)(element_types_) |                        \
                       ((uint32_t)(lane_domains_) << 16) |                 \
                       ((uint32_t)(required_fastmath_flags_) << 24),       \
              .action = (recipe_) == LOOM_TARGET_MATH_POLICY_RECIPE_REJECT \
                            ? LOOM_TARGET_MATH_POLICY_ACTION_REJECT        \
                        : (recipe_) == LOOM_TARGET_MATH_RECIPE_UNKNOWN     \
                            ? LOOM_TARGET_MATH_POLICY_ACTION_KEEP          \
                            : LOOM_TARGET_MATH_POLICY_ACTION_REWRITE,      \
              .recipe = (recipe_) == LOOM_TARGET_MATH_POLICY_RECIPE_REJECT \
                            ? LOOM_TARGET_MATH_RECIPE_UNKNOWN              \
                            : (recipe_),                                   \
              .recipe_fastmath_flags = (recipe_fastmath_flags_),           \
              .native_required_fastmath_flags =                            \
                  (native_required_fastmath_flags_),                       \
          },                                                               \
      .evaluation = (evaluation_),                                         \
      .decision_constraint = (decision_constraint_),                       \
      .permission_constraint = (permission_constraint_),                   \
  }

// One ordered target math policy rule. Enum-valued fields use byte storage so
// target tables remain compact; generation and checked-in initializers own
// their validity. A zero recipe keeps the source operation, an ordinary recipe
// rewrites it, and the packed rejection sentinel rejects it.
typedef struct loom_target_math_policy_rule_t {
  // Query predicates selecting the rule.
  loom_target_math_policy_match_t match;
  // Rewrite recipe selected by the rule, or UNKNOWN to keep the operation.
  uint8_t recipe;
  // Extra fast-math permissions granted inside the selected recipe.
  loom_target_math_fastmath_flags_t recipe_fastmath_flags;
  // Permissions required to select a known native alternative.
  loom_target_math_fastmath_flags_t native_required_fastmath_flags;
  // One-based evaluation descriptor ordinal, or zero for source evaluation.
  uint8_t evaluation;
  // One-based constraint ordinal naming the selected decision.
  uint8_t decision_constraint;
  // Constraint selected when the element type does not match, or zero.
  uint8_t element_constraint;
  // Constraint selected when the value shape does not match, or zero.
  uint8_t shape_constraint;
  // Immediate rejection constraint when required permissions are absent. Zero
  // continues to the next ordered rule.
  uint8_t permission_constraint;
} loom_target_math_policy_rule_t;

// Immutable data interpreted by the shared target math policy query.
typedef struct loom_target_math_policy_table_t {
  // Dense operation-ordinal lookup into |rules|.
  const loom_target_math_policy_rule_span_t* operation_spans;
  // Ordered policy rules referenced by |operation_spans|.
  const loom_target_math_policy_rule_t* rules;
  // FMA preference forms scanned in declaration order.
  const loom_target_math_policy_match_t* fma_forms;
  // Number of rows in |fma_forms|.
  uint16_t fma_form_count;
  // Prefer scalar products and FMAs up to this many F32 lanes. Larger
  // whole groups fill one packet. Zero disables this grouping.
  uint8_t scalar_f32_product_lanes;
  // Maximum width of integer FMA intermediates. Zero keeps all lanes.
  uint8_t integer_fma_packet_lanes;
  // Required FMA forms composed from integer lanes after native selection.
  loom_scalar_type_set_t integer_fma_types;
  // Required FMA forms composed in a wider floating-point format. Neither
  // set authorizes contracting an ordinary multiply and add.
  loom_scalar_type_set_t wide_fma_types;
  // Encodings with a cheaper, exact extension to F32 through F16.
  loom_scalar_type_set_t f16_extension_types;
  // Lanes in a widening integer packet for exact F32 multiplication.
  // Zero leaves ordinary products to native or scalar selection.
  uint8_t integer_product_packet_lanes;
  // Unroll at most this many ordered integer-composed FMAs in a dot.
  // Zero imposes no limit. Native scalar FMAs remain unrolled.
  uint8_t integer_dot_unroll_lanes;
  // Optional requirement for I8 arithmetic on encoded floating values.
  // An absent feature promotes the signed encodings to I32.
  uint8_t encoded_i8_feature_class;
  // Corresponding requirement for I16 arithmetic on encoded floats.
  uint8_t encoded_i16_feature_class;
  // One-based feature class for optional F16 arithmetic widened to F32.
  // Zero leaves widening to wide_fma_types. Optional programs quiet NaNs.
  uint8_t wide_fma_f16_feature_class;
  // Corresponding feature class for widening F32 arithmetic to F64.
  uint8_t wide_fma_f32_feature_class;
  // Additional class that permits rounding a full F32 product via its
  // wide encoding. Proven narrow products need no integer correction.
  uint8_t residue_fma_f32_feature_class;
  // One-based constraint ordinal reported for operations without a span.
  uint8_t default_constraint;
  // Source permissions required before ordered-rule and fallback queries.
  loom_target_math_fastmath_flags_t required_fastmath_flags;
  // Rejection constraint used when ordered-rule permissions are absent.
  uint8_t permission_constraint;
  // One-based diagnostic constraint strings referenced by rules and spans.
  const loom_string_ref_t* constraints;
  // Packed target-owned diagnostic constraint strings.
  loom_string_pool_t constraint_strings;
  // One-based evaluation descriptors referenced by rules.
  const loom_target_math_evaluation_t* evaluations;
  // Optional private functions indexed by loom_target_math_source_id_t.
  const loom_target_math_source_function_t* source_functions;
  // One-based target feature masks referenced by rule matches.
  const uint64_t* target_feature_masks;
  // One-based policy feature masks referenced by rule matches.
  const loom_target_math_policy_feature_bits_t* policy_feature_masks;
} loom_target_math_policy_table_t;

// Lane layout for elementwise math recipes with integer or mask intermediates.
typedef uint8_t loom_target_math_recipe_shape_t;
enum loom_target_math_recipe_shape_e {
  // Preserve the authored axes and let target legalization choose packets.
  LOOM_TARGET_MATH_RECIPE_SHAPE_SOURCE = 0,
  // Flatten ordinary vectors. Any short packet can use its exact lane count.
  LOOM_TARGET_MATH_RECIPE_SHAPE_FLAT = 1,
  // Flatten ordinary vectors and decompose short packets into powers of two.
  LOOM_TARGET_MATH_RECIPE_SHAPE_POWER_OF_TWO = 2,
};

// When an input fits in registers, its arithmetic can still need smaller
// packets. A nonzero limit uses the evaluation's packet width up to that
// many flat input lanes and leaves larger inputs for the streaming planner.
typedef struct loom_target_math_capture_t {
  // Maximum lanes per operand evaluated in the source format.
  uint8_t source_lanes;
  // Maximum lanes per operand evaluated in a wider format.
  uint8_t widened_lanes;
} loom_target_math_capture_t;

// How to apply a block scale when the product has a proven narrow range.
typedef uint8_t loom_target_math_scale_product_t;
enum loom_target_math_scale_product_e {
  // Ordinary multiplication, subject to may_flush_subnormals.
  LOOM_TARGET_MATH_SCALE_PRODUCT_F32 = 0,
  // AFN multiplication is exact for normal products of narrow factors.
  LOOM_TARGET_MATH_SCALE_PRODUCT_NORMAL_F32 = 1,
  // Multiply bounded BF16 factors with a widening product.
  LOOM_TARGET_MATH_SCALE_PRODUCT_WIDEN_BF16 = 2,
  // Carry signs and specials in integers when float modes are optional.
  LOOM_TARGET_MATH_SCALE_PRODUCT_FIXED_POINT = 3,
};

struct loom_target_math_policy_t {
  // Stable policy name used in diagnostics.
  iree_string_view_t name;
  // Dense operation-ordinal decisions for the common query path.
  const loom_target_math_policy_direct_rule_t* direct_rules;
  // Immutable target rule table.
  const loom_target_math_policy_table_t* table;
  // Target-owned feature bits consumed by table rule predicates.
  loom_target_math_policy_feature_bits_t feature_bits;
  // Layout for ordinary vector arithmetic within a selected recipe.
  loom_target_math_recipe_shape_t recipe_shape;
  // Preferred F32 accumulator width in lanes. Zero keeps all lanes together.
  uint8_t f32_recipe_lanes;
  // Preferred F64 accumulator width in lanes. Zero keeps all lanes together.
  uint8_t f64_recipe_lanes;
  // Additional requirement for the table's exact extensions through F16.
  uint8_t f16_extension_feature_class;
  // Per-thread limits for one input. Zero uses the preferred SIMD widths.
  loom_target_math_capture_t unary_capture;
  // Per-thread limits when two input vectors must stay live together.
  loom_target_math_capture_t binary_capture;
  // Preferred arithmetic for block-scaled decoding.
  loom_target_math_scale_product_t scale_product;
  // Matrix component ownership is opaque. Select whole-matrix operations
  // before expanding recipes on the scalar inside the native traversal.
  bool opaque_matrix_components;
  // Ordinary lane adds and multiplies may flush subnormal operands or results.
  bool may_flush_subnormals;
  // A native square root may produce an arbitrary value for a negative input.
  bool sqrt_negative_is_undefined;
};

typedef struct loom_target_math_policy_registry_entry_t {
  // Stable target contract-set identity that selects |policy|.
  uint64_t contract_set_stable_id;
  // Borrowed math policy used for matching target bundles.
  const loom_target_math_policy_t* policy;
} loom_target_math_policy_registry_entry_t;

struct loom_target_math_policy_registry_t {
  // Borrowed contract-set identity to policy table linked into the target
  // package.
  const loom_target_math_policy_registry_entry_t* entries;
  // Number of rows in |entries|.
  iree_host_size_t entry_count;
};

// Capability type for loom_target_math_pass_capability_t.
extern const loom_pass_environment_capability_type_t
    loom_target_math_pass_capability_type;

typedef struct loom_target_math_pass_capability_t {
  // Base capability header. Must remain the first field.
  loom_pass_environment_capability_t base;
  // Linked target math policy registry.
  const loom_target_math_policy_registry_t* policy_registry;
  // Optional caller-owned compile report receiving math legalization rows.
  loom_target_compile_report_t* compile_report;
} loom_target_math_pass_capability_t;

// Initializes |out_registry| from a target-owned entry table. The table is
// borrowed and must outlive |out_registry|.
void loom_target_math_policy_registry_initialize_from_entries(
    const loom_target_math_policy_registry_entry_t* entries,
    iree_host_size_t entry_count,
    loom_target_math_policy_registry_t* out_registry);

// Looks up the math policy for |contract_set_stable_id|, or returns NULL when
// no row matches.
const loom_target_math_policy_t* loom_target_math_policy_registry_lookup(
    const loom_target_math_policy_registry_t* registry,
    uint64_t contract_set_stable_id);

// Looks up the math policy for |bundle|'s target-contract identity, or returns
// NULL when no row matches.
const loom_target_math_policy_t*
loom_target_math_policy_registry_lookup_for_bundle(
    const loom_target_math_policy_registry_t* registry,
    const loom_target_bundle_t* bundle);

// Tests a one-based feature class against the policy and bound target.
// Class zero has no requirements.
bool loom_target_math_policy_match_features(
    const loom_target_math_policy_t* policy,
    const loom_target_bundle_t* target_bundle, uint8_t feature_class);

// Selects an arithmetic word for a floating-point integer encoding. Targets
// without byte or halfword arithmetic compute those encodings in I32.
loom_scalar_type_t loom_target_math_policy_encoding_word(
    const loom_target_math_policy_t* policy,
    const loom_target_bundle_t* target_bundle, loom_scalar_type_t integer_type);

// Applies |policy| to |query|.
void loom_target_math_policy_query(
    const loom_target_math_policy_t* policy,
    const loom_target_math_query_t* query,
    loom_target_math_policy_decision_t* out_decision);

// Whether this scalar or vector operation can be realized at the given width
// with these permissions. An unbound target cannot promise a realization.
bool loom_target_math_policy_supports(
    const loom_target_math_policy_t* policy,
    const loom_target_bundle_t* target_bundle, loom_target_math_op_t math_op,
    loom_type_t value_type, loom_target_math_fastmath_flags_t fastmath_flags);

// Resolves a decision's one-based policy constraint ordinal to its stable key.
// Returns an empty view for ordinal zero.
iree_string_view_t loom_target_math_policy_constraint_key(
    const loom_target_math_policy_t* policy, uint8_t constraint);

// Returns true when the policy prefers contracting a multiply/add over
// |value_type| into FMA.
bool loom_target_math_policy_prefers_fma(
    const loom_target_math_policy_t* policy,
    const loom_target_bundle_t* target_bundle, loom_type_t value_type,
    loom_target_math_fastmath_flags_t fastmath_flags);

// A partial F32 packet made of several complete groups is cheaper to
// evaluate once than to replay separately for each smaller transfer.
static inline uint8_t loom_target_math_product_padding_lanes(
    const loom_target_math_policy_table_t* table, loom_scalar_type_t element,
    uint64_t lanes) {
  const uint8_t width = table->integer_product_packet_lanes;
  const uint8_t group = table->scalar_f32_product_lanes;
  if (!group || element != LOOM_SCALAR_TYPE_F32 || lanes <= group ||
      lanes >= width || lanes % group != 0) {
    return 0;
  }
  return (uint8_t)(width - lanes);
}

// Returns the assembly spelling for |math_op| used in diagnostics.
iree_string_view_t loom_target_math_op_name(loom_target_math_op_t math_op);

// Returns the assembly spelling for |domain| used in diagnostics.
iree_string_view_t loom_target_math_lane_domain_name(
    loom_target_math_lane_domain_t domain);

// Returns the assembly spelling for |recipe| used in diagnostics.
iree_string_view_t loom_target_math_recipe_name(
    loom_target_math_recipe_t recipe);

// Creates a borrowed target-math pass capability.
loom_target_math_pass_capability_t loom_target_math_pass_capability_make(
    const loom_target_math_policy_registry_t* policy_registry,
    loom_target_compile_report_t* compile_report);

// Looks up the target math capability from |environment|. Returns NULL when
// absent.
const loom_target_math_pass_capability_t*
loom_target_math_pass_capability_from_environment(
    const loom_pass_environment_t* environment);

// Looks up the target math capability from |pass->environment|. Returns NULL
// when absent.
const loom_target_math_pass_capability_t*
loom_target_math_pass_capability_from_pass(const loom_pass_t* pass);

// Returns the policy registry selected by |capability|, or NULL.
const loom_target_math_policy_registry_t*
loom_target_math_pass_capability_policy_registry(
    const loom_target_math_pass_capability_t* capability);

// Returns the optional compile report selected by |capability|, or NULL.
loom_target_compile_report_t* loom_target_math_pass_capability_compile_report(
    const loom_target_math_pass_capability_t* capability);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_MATH_POLICY_H_
