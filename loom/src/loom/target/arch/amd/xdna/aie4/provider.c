// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/provider.h"

#include "loom/target/arch/amd/xdna/aie4/array_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/lower.h"
#include "loom/target/arch/amd/xdna/aie4/pipeline.h"
#include "loom/target/arch/amd/xdna/aie4/profile.h"
#include "loom/target/arch/amd/xdna/aie4/target.h"
#include "loom/target/arch/amd/xdna/array/verify.h"
#include "loom/target/math_policy.h"
#include "loom/transforms/math/callable.h"

#define LOOM_AIE4_MATH_CONSTRAINTS(_)                                      \
  _(FLOAT_LE32, float_le32, "math.element.float_le32")                     \
  _(FIXED_RADIANS_F32, fixed_radians_f32, "math.recipe.fixed_radians_f32") \
  _(INVERSE_TRIGONOMETRY, inverse_trigonometry,                            \
    "math.recipe.inverse_trigonometry")                                    \
  _(RANGE_REDUCED_ACTIVATION, range_reduced_activation,                    \
    "math.recipe.range_reduced_activation")                                \
  _(RANGE_REDUCED_EXPONENTIAL, range_reduced_exponential,                  \
    "math.recipe.range_reduced_exponential")                               \
  _(RANGE_REDUCED_HYPERBOLIC, range_reduced_hyperbolic,                    \
    "math.recipe.range_reduced_hyperbolic")                                \
  _(CUBE_ROOT, cube_root, "math.recipe.cube_root")                         \
  _(ERF, erf, "math.recipe.erf")                                           \
  _(SCALED_ERFC, scaled_erfc, "math.recipe.scaled_erfc")                   \
  _(SUPPORTED, supported, "math.op.supported")                             \
  _(F32_PACKET, f32_packet, "math.shape.aie4_f32_arithmetic")              \
  _(AFN, afn, "math.subnormal.afn")                                        \
  _(MUL_FMA, mul_fma, "math.recipe.mul_fma")                               \
  _(F32_SCALAR, f32_scalar, "math.shape.f32_scalar")                       \
  _(ROOT, root, "math.root.afn")                                           \
  _(QUOTIENT, quotient, "math.div.afn_arcp")                               \
  _(REMAINDER_U32, remainder_u32, "math.recipe.remainder_u32")             \
  _(ROUND_INTEGRAL, round_integral, "math.recipe.round_integral")

enum loom_aie4_math_constraint_e {
  LOOM_AIE4_MATH_NONE = 0,
#define LOOM_AIE4_MATH_ENUM(name, field, value) LOOM_AIE4_MATH_##name,
  LOOM_AIE4_MATH_CONSTRAINTS(LOOM_AIE4_MATH_ENUM)
#undef LOOM_AIE4_MATH_ENUM
};

enum loom_aie4_math_rule_e {
  LOOM_AIE4_MATH_RULE_F32_ARITHMETIC,
  LOOM_AIE4_MATH_RULE_F32_PRODUCT,
  LOOM_AIE4_MATH_RULE_F32_ROOT,
  LOOM_AIE4_MATH_RULE_F32_QUOTIENT,
  LOOM_AIE4_MATH_RULE_REMAINDER_U32,
  LOOM_AIE4_MATH_RULE_VECTOR_REMAINDER,
  LOOM_AIE4_MATH_RULE_INTEGRAL,
  LOOM_AIE4_MATH_RULE_ANGLE,
  LOOM_AIE4_MATH_RULE_RADIANS,
  LOOM_AIE4_MATH_RULE_ACTIVATION,
  LOOM_AIE4_MATH_RULE_HYPERBOLIC,
  LOOM_AIE4_MATH_RULE_REDUCED_HYPERBOLIC,
  LOOM_AIE4_MATH_RULE_CUBE_ROOT,
  LOOM_AIE4_MATH_RULE_ERF,
  LOOM_AIE4_MATH_RULE_SCALED_ERFC,
};
#define LOOM_AIE4_MATH_SPAN(first_, count_) \
  {.rule_start = LOOM_AIE4_MATH_RULE_##first_, .rule_count = (count_)}
static const loom_target_math_policy_rule_span_t
    kSpans[LOOM_TARGET_MATH_OP_COUNT] = {
        [LOOM_TARGET_MATH_OP_TANF] = LOOM_AIE4_MATH_SPAN(RADIANS, 1),
        [LOOM_TARGET_MATH_OP_ASINF] = LOOM_AIE4_MATH_SPAN(ANGLE, 1),
        [LOOM_TARGET_MATH_OP_ACOSF] = LOOM_AIE4_MATH_SPAN(ANGLE, 1),
        [LOOM_TARGET_MATH_OP_ATANF] = LOOM_AIE4_MATH_SPAN(ANGLE, 1),
        [LOOM_TARGET_MATH_OP_ATAN2F] = LOOM_AIE4_MATH_SPAN(ANGLE, 1),
        [LOOM_TARGET_MATH_OP_ASINHF] =
            LOOM_AIE4_MATH_SPAN(REDUCED_HYPERBOLIC, 1),
        [LOOM_TARGET_MATH_OP_ACOSHF] =
            LOOM_AIE4_MATH_SPAN(REDUCED_HYPERBOLIC, 1),
        [LOOM_TARGET_MATH_OP_ATANHF] =
            LOOM_AIE4_MATH_SPAN(REDUCED_HYPERBOLIC, 1),
        [LOOM_TARGET_MATH_OP_TANHF] =
            LOOM_AIE4_MATH_SPAN(REDUCED_HYPERBOLIC, 1),
        [LOOM_TARGET_MATH_OP_SINHF] = LOOM_AIE4_MATH_SPAN(HYPERBOLIC, 1),
        [LOOM_TARGET_MATH_OP_COSHF] = LOOM_AIE4_MATH_SPAN(HYPERBOLIC, 1),
        [LOOM_TARGET_MATH_OP_CBRTF] = LOOM_AIE4_MATH_SPAN(CUBE_ROOT, 1),
        [LOOM_TARGET_MATH_OP_ERFF] = LOOM_AIE4_MATH_SPAN(ERF, 1),
        [LOOM_TARGET_MATH_OP_ERFCF] = LOOM_AIE4_MATH_SPAN(SCALED_ERFC, 1),
        [LOOM_TARGET_MATH_OP_SILUF] = LOOM_AIE4_MATH_SPAN(ACTIVATION, 1),
        [LOOM_TARGET_MATH_OP_SOFTPLUSF] = LOOM_AIE4_MATH_SPAN(ACTIVATION, 1),
        [LOOM_TARGET_MATH_OP_LOGISTICF] = LOOM_AIE4_MATH_SPAN(ACTIVATION, 1),
        [LOOM_TARGET_MATH_OP_GELUF_TANH] = LOOM_AIE4_MATH_SPAN(ACTIVATION, 1),
        [LOOM_TARGET_MATH_OP_GELUF_LOGISTIC] =
            LOOM_AIE4_MATH_SPAN(ACTIVATION, 1),
        [LOOM_TARGET_MATH_OP_GELUF_ERF] = LOOM_AIE4_MATH_SPAN(SCALED_ERFC, 1),
        [LOOM_TARGET_MATH_OP_ADDF] = {.rule_start =
                                          LOOM_AIE4_MATH_RULE_F32_ARITHMETIC,
                                      .rule_count = 1,
                                      .fallback_constraint =
                                          LOOM_AIE4_MATH_AFN},
        [LOOM_TARGET_MATH_OP_SUBF] = {.rule_start =
                                          LOOM_AIE4_MATH_RULE_F32_ARITHMETIC,
                                      .rule_count = 1,
                                      .fallback_constraint =
                                          LOOM_AIE4_MATH_AFN},
        [LOOM_TARGET_MATH_OP_MULF] = LOOM_AIE4_MATH_SPAN(F32_ARITHMETIC, 2),
        [LOOM_TARGET_MATH_OP_DIVF] = LOOM_AIE4_MATH_SPAN(F32_QUOTIENT, 1),
        [LOOM_TARGET_MATH_OP_SQRTF] = LOOM_AIE4_MATH_SPAN(F32_ROOT, 1),
        [LOOM_TARGET_MATH_OP_RSQRTF] = LOOM_AIE4_MATH_SPAN(F32_ROOT, 1),
        [LOOM_TARGET_MATH_OP_REMF] = LOOM_AIE4_MATH_SPAN(REMAINDER_U32, 2),
        [LOOM_TARGET_MATH_OP_CEILF] = LOOM_AIE4_MATH_SPAN(INTEGRAL, 1),
        [LOOM_TARGET_MATH_OP_FLOORF] = LOOM_AIE4_MATH_SPAN(INTEGRAL, 1),
        [LOOM_TARGET_MATH_OP_ROUNDF] = LOOM_AIE4_MATH_SPAN(INTEGRAL, 1),
        [LOOM_TARGET_MATH_OP_ROUNDEVENF] = LOOM_AIE4_MATH_SPAN(INTEGRAL, 1),
        [LOOM_TARGET_MATH_OP_TRUNCF] = LOOM_AIE4_MATH_SPAN(INTEGRAL, 1),
};
#undef LOOM_AIE4_MATH_SPAN

typedef struct loom_aie4_math_constraint_strings_t {
#define LOOM_AIE4_MATH_FIELD(name, field, value) char field[sizeof(value)];
  LOOM_AIE4_MATH_CONSTRAINTS(LOOM_AIE4_MATH_FIELD)
#undef LOOM_AIE4_MATH_FIELD
} loom_aie4_math_constraint_strings_t;

static const loom_aie4_math_constraint_strings_t kNames = {
#define LOOM_AIE4_MATH_VALUE(name, field, value) .field = value,
    LOOM_AIE4_MATH_CONSTRAINTS(LOOM_AIE4_MATH_VALUE)
#undef LOOM_AIE4_MATH_VALUE
};
static const loom_string_ref_t kConstraints[] = {
#define LOOM_AIE4_MATH_REF(name, field, value)                                 \
  [LOOM_AIE4_MATH_##name - 1] =                                                \
      LOOM_STRING_REF(0, offsetof(loom_aie4_math_constraint_strings_t, field), \
                      sizeof(value) - 1),
    LOOM_AIE4_MATH_CONSTRAINTS(LOOM_AIE4_MATH_REF)
#undef LOOM_AIE4_MATH_REF
};
#undef LOOM_AIE4_MATH_CONSTRAINTS

static const loom_target_math_source_function_t
    kSourceFunctions[LOOM_TARGET_MATH_SOURCE_POLICY_COUNT] = {
        [LOOM_TARGET_MATH_SOURCE_PACKET] = {.materialize =
                                                loom_math_materialize_packet},
};

static const loom_target_math_evaluation_t kEvaluations[] = {
    {.kind = LOOM_TARGET_MATH_EVALUATION_CALLABLE_PACKET,
     .packet_lane_count = 16,
     .product_element_type = LOOM_SCALAR_TYPE_F32,
     .accumulator_element_type = LOOM_SCALAR_TYPE_F32},
};

static const loom_target_math_policy_rule_t kRules[] = {
#define LOOM_AIE4_MATH_PACKET_RULE(recipe_)                                  \
  {.match = {.element_types =                                                \
                 LOOM_SCALAR_TYPE_SET_FLOAT_LE16 | LOOM_SCALAR_TYPE_SET_F32, \
             .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,           \
             .shape = LOOM_TARGET_MATH_POLICY_SHAPE_ANY},                    \
   .recipe = LOOM_TARGET_MATH_RECIPE_##recipe_,                              \
   .evaluation = 1,                                                          \
   .decision_constraint = LOOM_AIE4_MATH_##recipe_,                          \
   .element_constraint = LOOM_AIE4_MATH_FLOAT_LE32}
    [LOOM_AIE4_MATH_RULE_ANGLE] =
        LOOM_AIE4_MATH_PACKET_RULE(INVERSE_TRIGONOMETRY),
    [LOOM_AIE4_MATH_RULE_RADIANS] =
        LOOM_AIE4_MATH_PACKET_RULE(FIXED_RADIANS_F32),
    [LOOM_AIE4_MATH_RULE_REDUCED_HYPERBOLIC] =
        LOOM_AIE4_MATH_PACKET_RULE(RANGE_REDUCED_HYPERBOLIC),
    [LOOM_AIE4_MATH_RULE_ACTIVATION] =
        LOOM_AIE4_MATH_PACKET_RULE(RANGE_REDUCED_ACTIVATION),
    [LOOM_AIE4_MATH_RULE_HYPERBOLIC] =
        LOOM_AIE4_MATH_PACKET_RULE(RANGE_REDUCED_EXPONENTIAL),
    [LOOM_AIE4_MATH_RULE_CUBE_ROOT] = LOOM_AIE4_MATH_PACKET_RULE(CUBE_ROOT),
    [LOOM_AIE4_MATH_RULE_ERF] = LOOM_AIE4_MATH_PACKET_RULE(ERF),
    [LOOM_AIE4_MATH_RULE_SCALED_ERFC] = LOOM_AIE4_MATH_PACKET_RULE(SCALED_ERFC),
#undef LOOM_AIE4_MATH_PACKET_RULE
    // Check arithmetic permissions on the logical shape. Packetization
    // splits wide vectors at the 32-lane limit of the native Y operations.
    [LOOM_AIE4_MATH_RULE_F32_ARITHMETIC] =
        {.match = {.element_types = LOOM_SCALAR_TYPE_SET_F32,
                   .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                   .shape = LOOM_TARGET_MATH_POLICY_SHAPE_STATIC_ELEMENTS,
                   .minimum_lane_count = 1,
                   .required_fastmath_flags =
                       LOOM_TARGET_MATH_FASTMATH_FLAG_AFN},
         .element_constraint = LOOM_AIE4_MATH_F32_PACKET,
         .shape_constraint = LOOM_AIE4_MATH_F32_PACKET},
    [LOOM_AIE4_MATH_RULE_F32_PRODUCT] =
        {.match = {.element_types = LOOM_SCALAR_TYPE_SET_F32,
                   .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                   .shape = LOOM_TARGET_MATH_POLICY_SHAPE_STATIC_ELEMENTS,
                   .minimum_lane_count = 1},
         .recipe = LOOM_TARGET_MATH_RECIPE_MUL_FMA,
         .decision_constraint = LOOM_AIE4_MATH_MUL_FMA},
    [LOOM_AIE4_MATH_RULE_F32_ROOT] =
        {.match = {.element_types = LOOM_SCALAR_TYPE_SET_F32,
                   .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_SCALAR,
                   .shape = LOOM_TARGET_MATH_POLICY_SHAPE_ANY,
                   .required_fastmath_flags =
                       LOOM_TARGET_MATH_FASTMATH_FLAG_AFN},
         .element_constraint = LOOM_AIE4_MATH_F32_SCALAR,
         .shape_constraint = LOOM_AIE4_MATH_F32_SCALAR,
         .permission_constraint = LOOM_AIE4_MATH_ROOT},
    [LOOM_AIE4_MATH_RULE_F32_QUOTIENT] =
        {.match = {.element_types = LOOM_SCALAR_TYPE_SET_F32,
                   .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_SCALAR,
                   .shape = LOOM_TARGET_MATH_POLICY_SHAPE_ANY,
                   .required_fastmath_flags =
                       LOOM_TARGET_MATH_FASTMATH_FLAG_AFN |
                       LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP},
         .element_constraint = LOOM_AIE4_MATH_F32_SCALAR,
         .shape_constraint = LOOM_AIE4_MATH_F32_SCALAR,
         .permission_constraint = LOOM_AIE4_MATH_QUOTIENT},
    [LOOM_AIE4_MATH_RULE_REMAINDER_U32] =
        {.match = {.element_types = LOOM_SCALAR_TYPE_SET_FLOAT,
                   .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_SCALAR,
                   .shape = LOOM_TARGET_MATH_POLICY_SHAPE_ANY},
         .recipe = LOOM_TARGET_MATH_RECIPE_REMAINDER_U32,
         .decision_constraint = LOOM_AIE4_MATH_REMAINDER_U32},
    [LOOM_AIE4_MATH_RULE_VECTOR_REMAINDER] =
        {.match = {.element_types = LOOM_SCALAR_TYPE_SET_FLOAT,
                   .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
                   .shape = LOOM_TARGET_MATH_POLICY_SHAPE_ANY}},
    [LOOM_AIE4_MATH_RULE_INTEGRAL] =
        {.match = {.element_types = LOOM_SCALAR_TYPE_SET_FLOAT,
                   .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                   .shape = LOOM_TARGET_MATH_POLICY_SHAPE_ANY},
         .recipe = LOOM_TARGET_MATH_RECIPE_ROUND_INTEGRAL,
         .decision_constraint = LOOM_AIE4_MATH_ROUND_INTEGRAL},
};
static const loom_target_math_policy_table_t kMathTable = {
    .operation_spans = kSpans,
    .fma_forms = &kRules[LOOM_AIE4_MATH_RULE_F32_ARITHMETIC].match,
    .fma_form_count = 1,
    .integer_fma_types =
        LOOM_SCALAR_TYPE_SET_FLOAT_LE16 | LOOM_SCALAR_TYPE_SET_F32,
    .scalar_f32_product_lanes = 2,
    .integer_fma_packet_lanes = 32,
    // The exact product occupies 64 bits per lane in a 1024-bit carrier.
    .integer_product_packet_lanes = 16,
    .integer_dot_unroll_lanes = 4,
    .source_functions = kSourceFunctions,
    .evaluations = kEvaluations,
    .rules = kRules,
    .default_constraint = LOOM_AIE4_MATH_SUPPORTED,
    .constraints = kConstraints,
    .constraint_strings = {.data = {(const char*)&kNames},
                           .data_length = {sizeof(kNames)}}};

static void loom_aie4_initialize_math_policy(
    loom_target_math_policy_registry_t* out_registry) {
  static const loom_target_math_policy_t kPolicy = {
      .name = IREE_SVL("aie4-math"),
      .table = &kMathTable,
      .scale_product = LOOM_TARGET_MATH_SCALE_PRODUCT_NORMAL_F32,
  };
  static const loom_target_math_policy_registry_entry_t kEntry = {
      .contract_set_stable_id = AIE4_CORE_DESCRIPTOR_SET_ID,
      .policy = &kPolicy};
  loom_target_math_policy_registry_initialize_from_entries(&kEntry, 1,
                                                           out_registry);
}

static iree_status_t loom_aie4_verify_entry(
    const loom_low_verify_provider_t* provider,
    loom_low_verify_context_t* context, void** out_provider_state) {
  *out_provider_state = NULL;
  bool valid = false;
  IREE_RETURN_IF_ERROR(loom_xdna_array_verify_abi_layout(context, &valid));
  if (!valid) {
    return iree_ok_status();
  }
  return loom_xdna_array_verify_empty_signature(context, provider->name);
}

static const loom_low_verify_provider_t kEntryVerifier = {
    .name = IREE_SVL("aie4-controller"),
    .scope = {.descriptor_set_stable_id = AIE4_ARRAY_DESCRIPTOR_SET_ID},
    .begin_function = loom_aie4_verify_entry,
};
static const loom_low_verify_provider_t* const kVerifiers[] = {&kEntryVerifier};

static const loom_target_legalizer_provider_t* const kLegalizers[] = {
    &loom_aie4_core_legalizer};

const loom_target_provider_t loom_aie4_target_provider = {
    .legalizer_provider_list = {.values = kLegalizers,
                                .count = IREE_ARRAYSIZE(kLegalizers)},
    .low_verify_provider_list =
        {
            .values = kVerifiers,
            .count = IREE_ARRAYSIZE(kVerifiers),
        },
    .initialize_low_descriptor_registry = loom_aie4_initialize_descriptors,
    .initialize_low_lower_policy_registry =
        loom_aie4_low_lower_policy_registry_initialize,
    .initialize_math_policy_registry = loom_aie4_initialize_math_policy,
    .pass_registry = &loom_aie4_pipeline_pass_registry,
    .contribute_pipeline = loom_aie4_contribute_pipeline,
    .requires_worker_preparation = true,
    .profile_type = &loom_aie4_target_profile_type,
    .materialize_definition = loom_aie4_materialize_definition,
    .register_context = loom_aie4_register_context,
    .select_profile = loom_aie4_select_profile,
    .target_fact_type = &loom_aie4_target_fact_type,
};
