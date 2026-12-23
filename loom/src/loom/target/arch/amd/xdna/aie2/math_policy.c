// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/math_policy.h"

#include <stddef.h>

#include "loom/ir/scalar_type.h"

// The verified AIE2 floating subset is exact sign-bit manipulation plus
// native F32 accumulator add/sub on one 16-lane packet. The accumulator adder
// flushes subnormal results and rounds the smaller operand before addition, so
// native selection requires explicit AFN permission. Every other math family
// is rejected instead of falling through to an AIE2P-only recipe.
enum loom_aie2_math_constraint_e {
  LOOM_AIE2_MATH_CONSTRAINT_NONE = 0,
  LOOM_AIE2_MATH_CONSTRAINT_AFN = 1,
  LOOM_AIE2_MATH_CONSTRAINT_F32X16 = 2,
  LOOM_AIE2_MATH_CONSTRAINT_UNSUPPORTED = 3,
};

enum loom_aie2_math_rule_e {
  LOOM_AIE2_MATH_RULE_ADDF = 0,
  LOOM_AIE2_MATH_RULE_SUBF = 1,
  LOOM_AIE2_MATH_RULE_COUNT_ = 2,
};

static const loom_target_math_policy_rule_t kAie2MathRules[] = {
    [LOOM_AIE2_MATH_RULE_ADDF] =
        {
            .match =
                {
                    .element_types = LOOM_SCALAR_TYPE_SET_F32,
                    .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
                    .shape = LOOM_TARGET_MATH_POLICY_SHAPE_STATIC_ELEMENTS,
                    .minimum_lane_count = 16,
                    .maximum_lane_count = 16,
                    .required_fastmath_flags =
                        LOOM_TARGET_MATH_FASTMATH_FLAG_AFN,
                },
            .decision_constraint = LOOM_AIE2_MATH_CONSTRAINT_F32X16,
            .element_constraint = LOOM_AIE2_MATH_CONSTRAINT_UNSUPPORTED,
            .shape_constraint = LOOM_AIE2_MATH_CONSTRAINT_F32X16,
            .permission_constraint = LOOM_AIE2_MATH_CONSTRAINT_AFN,
        },
    [LOOM_AIE2_MATH_RULE_SUBF] =
        {
            .match =
                {
                    .element_types = LOOM_SCALAR_TYPE_SET_F32,
                    .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
                    .shape = LOOM_TARGET_MATH_POLICY_SHAPE_STATIC_ELEMENTS,
                    .minimum_lane_count = 16,
                    .maximum_lane_count = 16,
                    .required_fastmath_flags =
                        LOOM_TARGET_MATH_FASTMATH_FLAG_AFN,
                },
            .decision_constraint = LOOM_AIE2_MATH_CONSTRAINT_F32X16,
            .element_constraint = LOOM_AIE2_MATH_CONSTRAINT_UNSUPPORTED,
            .shape_constraint = LOOM_AIE2_MATH_CONSTRAINT_F32X16,
            .permission_constraint = LOOM_AIE2_MATH_CONSTRAINT_AFN,
        },
};

static const loom_target_math_policy_rule_span_t
    kAie2MathOperationSpans[LOOM_TARGET_MATH_OP_COUNT] = {
        [LOOM_TARGET_MATH_OP_ADDF] =
            {
                .rule_start = LOOM_AIE2_MATH_RULE_ADDF,
                .rule_count = 1,
                .fallback_constraint = LOOM_AIE2_MATH_CONSTRAINT_UNSUPPORTED,
            },
        [LOOM_TARGET_MATH_OP_SUBF] =
            {
                .rule_start = LOOM_AIE2_MATH_RULE_SUBF,
                .rule_count = 1,
                .fallback_constraint = LOOM_AIE2_MATH_CONSTRAINT_UNSUPPORTED,
            },
        [LOOM_TARGET_MATH_OP_MULF] =
            {
                .rule_start = 0,
                .rule_count = 0,
                .fallback_constraint = LOOM_AIE2_MATH_CONSTRAINT_UNSUPPORTED,
            },
        [LOOM_TARGET_MATH_OP_DIVF] =
            {
                .rule_start = 0,
                .rule_count = 0,
                .fallback_constraint = LOOM_AIE2_MATH_CONSTRAINT_UNSUPPORTED,
            },
        [LOOM_TARGET_MATH_OP_REMF] =
            {
                .rule_start = 0,
                .rule_count = 0,
                .fallback_constraint = LOOM_AIE2_MATH_CONSTRAINT_UNSUPPORTED,
            },
};

static const char kAie2MathConstraintAfn[] = "math.subnormal.afn";
static const char kAie2MathConstraintF32X16[] = "math.shape.aie2_f32x16";
static const char kAie2MathConstraintUnsupported[] = "math.op.unsupported";

typedef struct loom_aie2_math_constraint_strings_t {
  char afn[sizeof(kAie2MathConstraintAfn)];
  char f32x16[sizeof(kAie2MathConstraintF32X16)];
  char unsupported[sizeof(kAie2MathConstraintUnsupported)];
} loom_aie2_math_constraint_strings_t;

static const loom_aie2_math_constraint_strings_t kAie2MathConstraintStrings = {
    .afn = "math.subnormal.afn",
    .f32x16 = "math.shape.aie2_f32x16",
    .unsupported = "math.op.unsupported",
};

static const loom_string_ref_t kAie2MathConstraintRefs[] = {
    LOOM_STRING_REF(0, offsetof(loom_aie2_math_constraint_strings_t, afn),
                    sizeof(kAie2MathConstraintAfn) - 1),
    LOOM_STRING_REF(0, offsetof(loom_aie2_math_constraint_strings_t, f32x16),
                    sizeof(kAie2MathConstraintF32X16) - 1),
    LOOM_STRING_REF(0,
                    offsetof(loom_aie2_math_constraint_strings_t, unsupported),
                    sizeof(kAie2MathConstraintUnsupported) - 1),
};

static const loom_target_math_policy_table_t kAie2MathPolicyTable = {
    .operation_spans = kAie2MathOperationSpans,
    .rules = kAie2MathRules,
    .default_constraint = LOOM_AIE2_MATH_CONSTRAINT_UNSUPPORTED,
    .constraints = kAie2MathConstraintRefs,
    .constraint_strings =
        {
            .data = {(const char*)&kAie2MathConstraintStrings},
            .data_length = {sizeof(kAie2MathConstraintStrings)},
        },
};

static const loom_target_math_policy_t kAie2MathPolicy = {
    .name = IREE_SVL("aie2-math"),
    .table = &kAie2MathPolicyTable,
};

static const loom_target_math_policy_registry_entry_t kAie2MathPolicyEntries[] =
    {
        {
            .contract_set_stable_id = UINT64_C(0x2f95b9f3837247d0),
            .policy = &kAie2MathPolicy,
        },
};

void loom_aie2_math_policy_registry_initialize(
    loom_target_math_policy_registry_t* out_registry) {
  loom_target_math_policy_registry_initialize_from_entries(
      kAie2MathPolicyEntries, IREE_ARRAYSIZE(kAie2MathPolicyEntries),
      out_registry);
}
