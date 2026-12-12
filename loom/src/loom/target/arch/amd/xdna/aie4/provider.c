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
#include "loom/target/low_descriptor_registry.h"
#include "loom/target/math_policy.h"

static void loom_aie4_initialize_descriptors(
    loom_target_low_descriptor_registry_t* out_registry) {
  static const loom_low_descriptor_set_provider_t kSets[] = {
      loom_aie4_core_descriptor_set, loom_aie4_array_descriptor_set};
  loom_target_low_descriptor_registry_initialize_from_tables(
      kSets, IREE_ARRAYSIZE(kSets), out_registry);
}

enum loom_aie4_math_rule_e {
  LOOM_AIE4_MATH_RULE_F32_ARITHMETIC,
  LOOM_AIE4_MATH_RULE_FP8_REMAINDER,
  LOOM_AIE4_MATH_RULE_FP8_VECTOR_REMAINDER,
};
static const loom_target_math_policy_rule_span_t
    kSpans[LOOM_TARGET_MATH_OP_COUNT] = {
        [LOOM_TARGET_MATH_OP_ADDF] = {.rule_count = 1},
        [LOOM_TARGET_MATH_OP_SUBF] = {.rule_count = 1},
        [LOOM_TARGET_MATH_OP_MULF] = {.rule_count = 1},
        [LOOM_TARGET_MATH_OP_REMF] = {.rule_start =
                                          LOOM_AIE4_MATH_RULE_FP8_REMAINDER,
                                      .rule_count = 2},
};
enum loom_aie4_math_constraint_e {
  LOOM_AIE4_MATH_SUPPORTED = 1,
  LOOM_AIE4_MATH_F32_PACKET,
  LOOM_AIE4_MATH_AFN,
  LOOM_AIE4_MATH_FP8_REMAINDER,
};
static const loom_target_math_policy_rule_t kRules[] = {
    // One native F32 operation updates a scalar or up to 32 lanes in Y.
    // FMA has its own source operation and needs no math rewrite.
    [LOOM_AIE4_MATH_RULE_F32_ARITHMETIC] =
        {.match = {.element_types = LOOM_SCALAR_TYPE_SET_F32,
                   .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
                   .shape = LOOM_TARGET_MATH_POLICY_SHAPE_STATIC_ELEMENTS,
                   .minimum_lane_count = 1,
                   .maximum_lane_count = 32,
                   .required_fastmath_flags =
                       LOOM_TARGET_MATH_FASTMATH_FLAG_AFN},
         .element_constraint = LOOM_AIE4_MATH_F32_PACKET,
         .shape_constraint = LOOM_AIE4_MATH_F32_PACKET,
         .permission_constraint = LOOM_AIE4_MATH_AFN},
    [LOOM_AIE4_MATH_RULE_FP8_REMAINDER] =
        {.match = {.element_types = LOOM_SCALAR_TYPE_SET_8BIT_FLOAT,
                   .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_SCALAR,
                   .shape = LOOM_TARGET_MATH_POLICY_SHAPE_ANY},
         .recipe = LOOM_TARGET_MATH_RECIPE_FP8_REMAINDER,
         .decision_constraint = LOOM_AIE4_MATH_FP8_REMAINDER},
    [LOOM_AIE4_MATH_RULE_FP8_VECTOR_REMAINDER] =
        {.match = {.element_types = LOOM_SCALAR_TYPE_SET_8BIT_FLOAT,
                   .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
                   .shape = LOOM_TARGET_MATH_POLICY_SHAPE_ANY}},
};
#define LOOM_AIE4_MATH_OPERATION "math.op.supported"
#define LOOM_AIE4_MATH_SHAPE "math.shape.aie4_f32_arithmetic"
#define LOOM_AIE4_MATH_PERMISSION "math.subnormal.afn"
#define LOOM_AIE4_MATH_REMAINDER "math.recipe.fp8_remainder"
static const char kNames[] = LOOM_AIE4_MATH_OPERATION LOOM_AIE4_MATH_SHAPE
    LOOM_AIE4_MATH_PERMISSION LOOM_AIE4_MATH_REMAINDER;
static const loom_string_ref_t kConstraints[] = {
    LOOM_STRING_REF(0, 0, sizeof(LOOM_AIE4_MATH_OPERATION) - 1),
    LOOM_STRING_REF(0, sizeof(LOOM_AIE4_MATH_OPERATION) - 1,
                    sizeof(LOOM_AIE4_MATH_SHAPE) - 1),
    LOOM_STRING_REF(0,
                    sizeof(LOOM_AIE4_MATH_OPERATION LOOM_AIE4_MATH_SHAPE) - 1,
                    sizeof(LOOM_AIE4_MATH_PERMISSION) - 1),
    LOOM_STRING_REF(0,
                    sizeof(LOOM_AIE4_MATH_OPERATION LOOM_AIE4_MATH_SHAPE
                               LOOM_AIE4_MATH_PERMISSION) -
                        1,
                    sizeof(LOOM_AIE4_MATH_REMAINDER) - 1),
};
#undef LOOM_AIE4_MATH_REMAINDER
#undef LOOM_AIE4_MATH_OPERATION
#undef LOOM_AIE4_MATH_SHAPE
#undef LOOM_AIE4_MATH_PERMISSION
static const loom_target_math_policy_table_t kMathTable = {
    .operation_spans = kSpans,
    .rules = kRules,
    .default_constraint = LOOM_AIE4_MATH_SUPPORTED,
    .constraints = kConstraints,
    .constraint_strings = {.data = {kNames}, .data_length = {sizeof(kNames)}}};

static void loom_aie4_initialize_math_policy(
    loom_target_math_policy_registry_t* out_registry) {
  static const loom_target_math_policy_t kPolicy = {
      .name = IREE_SVL("aie4-math"), .table = &kMathTable};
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
    .requires_lexical_worker_preparation = true,
    .profile_type = &loom_aie4_target_profile_type,
    .materialize_definition = loom_aie4_materialize_definition,
    .register_context = loom_aie4_register_context,
    .select_profile = loom_aie4_select_profile,
    .target_fact_type = &loom_aie4_target_fact_type,
};
