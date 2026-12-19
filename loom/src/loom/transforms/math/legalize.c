// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/legalize.h"

#include <string.h>

#include "iree/base/internal/math.h"
#include "loom/error/error_catalog.h"
#include "loom/ir/context.h"
#include "loom/ir/float_facts.h"
#include "loom/ir/module.h"
#include "loom/ir/scalar_type.h"
#include "loom/ops/combining.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/pass/options.h"
#include "loom/pass/pipeline.h"
#include "loom/pass/registry.h"
#include "loom/pass/value_facts.h"
#include "loom/rewrite/greedy.h"
#include "loom/target/math_policy.h"
#include "loom/target/pass_environment.h"
#include "loom/target/reporting/report.h"
#include "loom/transforms/math/elementwise_program.h"
#include "loom/transforms/math/evaluation.h"
#include "loom/transforms/math/exponent.h"
#include "loom/transforms/math/narrow_arithmetic.h"
#include "loom/transforms/math/patterns.h"
#include "loom/transforms/vector/packet_legalization.h"
#include "loom/transforms/vector/packet_plan.h"
#include "loom/util/numeric_format.h"

//===----------------------------------------------------------------------===//
// Statistics
//===----------------------------------------------------------------------===//

static const loom_pass_option_def_t kMathLegalizeOptions[] = {
    {IREE_SVL("max-iterations"),
     IREE_SVL("Maximum number of worklist iterations.")},
};

#define LOOM_MATH_LEGALIZE_STATISTICS(V, statistics_type) \
  V(statistics_type, ops_rewritten, "ops-rewritten",      \
    "Number of math operations rewritten.")

LOOM_PASS_STATISTICS_DEFINE(loom_math_legalize_statistics,
                            loom_math_legalize_statistics_t,
                            LOOM_MATH_LEGALIZE_STATISTICS)

static const loom_pass_info_t loom_math_legalize_pass_info_storage = {
    .name = IREE_SVL("legalize-math"),
    .description = IREE_SVL("Rewrite semantic math ops to target-ready IR."),
    .kind = LOOM_PASS_FUNCTION,
    .option_defs = kMathLegalizeOptions,
    .option_count = IREE_ARRAYSIZE(kMathLegalizeOptions),
    .statistic_layout = &loom_math_legalize_statistics_layout,
};

const loom_pass_info_t* loom_math_legalize_pass_info(void) {
  return &loom_math_legalize_pass_info_storage;
}

typedef struct loom_math_legalize_options_t {
  // Maximum number of fixed-point iterations. Zero selects the default.
  uint32_t max_iterations;
} loom_math_legalize_options_t;

typedef struct loom_math_packet_store_t {
  // Next store to partition after pending value substitutions have committed.
  struct loom_math_packet_store_t* next;
  // Memory consumer of a wide fixed-packet operation.
  loom_op_t* op;
  // Size of one packet at the authored precision.
  uint16_t packet_bits;
} loom_math_packet_store_t;

typedef struct loom_math_legalize_state_t {
  // Current pass invocation.
  loom_pass_t* pass;
  // Module being rewritten.
  loom_module_t* module;
  // Function-like op currently being rewritten.
  loom_func_like_t function;
  // Function target facts selected for |function|.
  const loom_target_facts_t* target_facts;
  // Target math policy selected for |function|, or NULL when unavailable.
  const loom_target_math_policy_t* policy;
  // Optional target compile report receiving math legalization rows.
  loom_target_compile_report_t* compile_report;
  // Collect consuming stores during the first semantic rewrite sweep.
  loom_math_packet_store_t** packet_stores;
} loom_math_legalize_state_t;

#define LOOM_MATH_LEGALIZE_FASTMATH_FLAG_ASSERT(dialect, flag) \
  static_assert(LOOM_##dialect##_FASTMATHFLAGS_##flag ==       \
                    LOOM_TARGET_MATH_FASTMATH_FLAG_##flag,     \
                #dialect " fastmath flag " #flag " must match target math")

LOOM_MATH_LEGALIZE_FASTMATH_FLAG_ASSERT(SCALAR, REASSOC);
LOOM_MATH_LEGALIZE_FASTMATH_FLAG_ASSERT(SCALAR, NNAN);
LOOM_MATH_LEGALIZE_FASTMATH_FLAG_ASSERT(SCALAR, NINF);
LOOM_MATH_LEGALIZE_FASTMATH_FLAG_ASSERT(SCALAR, NSZ);
LOOM_MATH_LEGALIZE_FASTMATH_FLAG_ASSERT(SCALAR, ARCP);
LOOM_MATH_LEGALIZE_FASTMATH_FLAG_ASSERT(SCALAR, CONTRACT);
LOOM_MATH_LEGALIZE_FASTMATH_FLAG_ASSERT(SCALAR, AFN);
LOOM_MATH_LEGALIZE_FASTMATH_FLAG_ASSERT(SCALAR, FAST);
LOOM_MATH_LEGALIZE_FASTMATH_FLAG_ASSERT(VECTOR, REASSOC);
LOOM_MATH_LEGALIZE_FASTMATH_FLAG_ASSERT(VECTOR, NNAN);
LOOM_MATH_LEGALIZE_FASTMATH_FLAG_ASSERT(VECTOR, NINF);
LOOM_MATH_LEGALIZE_FASTMATH_FLAG_ASSERT(VECTOR, NSZ);
LOOM_MATH_LEGALIZE_FASTMATH_FLAG_ASSERT(VECTOR, ARCP);
LOOM_MATH_LEGALIZE_FASTMATH_FLAG_ASSERT(VECTOR, CONTRACT);
LOOM_MATH_LEGALIZE_FASTMATH_FLAG_ASSERT(VECTOR, AFN);
LOOM_MATH_LEGALIZE_FASTMATH_FLAG_ASSERT(VECTOR, FAST);

#undef LOOM_MATH_LEGALIZE_FASTMATH_FLAG_ASSERT

static_assert(LOOM_SCALAR_TRIGONOMETRYMATHFLAGS_PRESERVE ==
                      LOOM_TARGET_MATH_REQUIREMENT_FLAG_PRESERVE &&
                  LOOM_VECTOR_TRIGONOMETRYMATHFLAGS_PRESERVE ==
                      LOOM_TARGET_MATH_REQUIREMENT_FLAG_PRESERVE,
              "trigonometric preservation must match target math");

static loom_target_math_fastmath_flags_t loom_math_legalize_fastmath_flags(
    uint8_t source_flags) {
  uint8_t permissions = source_flags & LOOM_TARGET_MATH_FASTMATH_FLAG_FAST;
  if (iree_any_bit_set(source_flags,
                       LOOM_TARGET_MATH_REQUIREMENT_FLAG_PRESERVE)) {
    permissions &= ~LOOM_TARGET_MATH_FASTMATH_FLAG_NSZ;
  }
  return permissions;
}

static iree_status_t loom_math_legalize_parse_option(void* user_data,
                                                     iree_string_view_t name,
                                                     iree_string_view_t value) {
  loom_math_legalize_options_t* options =
      (loom_math_legalize_options_t*)user_data;
  if (iree_string_view_equal(name, IREE_SV("max-iterations"))) {
    if (options->max_iterations != 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "duplicate option 'max-iterations' for pass 'legalize-math'");
    }
    IREE_RETURN_IF_ERROR(loom_pass_option_parse_uint32(
        IREE_SV("legalize-math"), name, value, &options->max_iterations));
    if (options->max_iterations == 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "pass 'legalize-math' option 'max-iterations' "
                              "must be greater than 0");
    }
    return iree_ok_status();
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "unknown option '%.*s' for pass 'legalize-math'",
                          (int)name.size, name.data);
}

iree_status_t loom_math_legalize_create(loom_pass_t* pass,
                                        iree_string_view_t options_string) {
  loom_math_legalize_options_t* options = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(pass->instance_arena,
                                           sizeof(*options), (void**)&options));
  memset(options, 0, sizeof(*options));
  if (pass->decoded_options) {
    for (uint16_t i = 0; i < pass->decoded_options->option_count; ++i) {
      const loom_pass_decoded_option_t* option =
          &pass->decoded_options->options[i];
      if (!option->present) {
        continue;
      }
      if (iree_string_view_equal(option->schema->name,
                                 IREE_SV("max-iterations"))) {
        options->max_iterations = option->uint32_value;
        continue;
      }
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "unknown decoded option '%.*s' for pass 'legalize-math'",
          (int)option->schema->name.size, option->schema->name.data);
    }
  } else {
    IREE_RETURN_IF_ERROR(
        loom_pass_options_parse(pass->info->name, options_string,
                                (loom_pass_option_parse_callback_t){
                                    .fn = loom_math_legalize_parse_option,
                                    .user_data = options,
                                }));
  }
  pass->state = options;
  return iree_ok_status();
}

static loom_target_math_op_t loom_math_legalize_scalar_geluf_op(
    const loom_op_t* op) {
  switch (loom_scalar_geluf_variant(op)) {
    case LOOM_SCALAR_GELUF_VARIANT_ERF:
      return LOOM_TARGET_MATH_OP_GELUF_ERF;
    case LOOM_SCALAR_GELUF_VARIANT_TANH:
      return LOOM_TARGET_MATH_OP_GELUF_TANH;
    case LOOM_SCALAR_GELUF_VARIANT_LOGISTIC:
      return LOOM_TARGET_MATH_OP_GELUF_LOGISTIC;
    case LOOM_SCALAR_GELUF_VARIANT_COUNT_:
      break;
  }
  return LOOM_TARGET_MATH_OP_UNKNOWN;
}

static loom_target_math_op_t loom_math_legalize_vector_geluf_op(
    const loom_op_t* op) {
  switch (loom_vector_geluf_variant(op)) {
    case LOOM_VECTOR_GELUF_VARIANT_ERF:
      return LOOM_TARGET_MATH_OP_GELUF_ERF;
    case LOOM_VECTOR_GELUF_VARIANT_TANH:
      return LOOM_TARGET_MATH_OP_GELUF_TANH;
    case LOOM_VECTOR_GELUF_VARIANT_LOGISTIC:
      return LOOM_TARGET_MATH_OP_GELUF_LOGISTIC;
    case LOOM_VECTOR_GELUF_VARIANT_COUNT_:
      break;
  }
  return LOOM_TARGET_MATH_OP_UNKNOWN;
}

// Scalar and vector operations share one semantic policy key; lane shape is
// carried independently by the result type in the policy query.
static loom_target_math_op_t loom_math_legalize_op_kind(const loom_op_t* op) {
  switch (op->kind) {
    case LOOM_OP_SCALAR_EXP2F:
    case LOOM_OP_VECTOR_EXP2F:
      return LOOM_TARGET_MATH_OP_EXP2F;
    case LOOM_OP_SCALAR_EXPF:
    case LOOM_OP_VECTOR_EXPF:
      return LOOM_TARGET_MATH_OP_EXPF;
    case LOOM_OP_SCALAR_LOGF:
    case LOOM_OP_VECTOR_LOGF:
      return LOOM_TARGET_MATH_OP_LOGF;
    case LOOM_OP_SCALAR_LOG2F:
    case LOOM_OP_VECTOR_LOG2F:
      return LOOM_TARGET_MATH_OP_LOG2F;
    case LOOM_OP_SCALAR_ASINF:
    case LOOM_OP_VECTOR_ASINF:
      return LOOM_TARGET_MATH_OP_ASINF;
    case LOOM_OP_SCALAR_ACOSF:
    case LOOM_OP_VECTOR_ACOSF:
      return LOOM_TARGET_MATH_OP_ACOSF;
    case LOOM_OP_SCALAR_ATANF:
    case LOOM_OP_VECTOR_ATANF:
      return LOOM_TARGET_MATH_OP_ATANF;
    case LOOM_OP_SCALAR_ATAN2F:
    case LOOM_OP_VECTOR_ATAN2F:
      return LOOM_TARGET_MATH_OP_ATAN2F;
    case LOOM_OP_SCALAR_SINHF:
    case LOOM_OP_VECTOR_SINHF:
      return LOOM_TARGET_MATH_OP_SINHF;
    case LOOM_OP_SCALAR_COSHF:
    case LOOM_OP_VECTOR_COSHF:
      return LOOM_TARGET_MATH_OP_COSHF;
    case LOOM_OP_SCALAR_TANHF:
    case LOOM_OP_VECTOR_TANHF:
      return LOOM_TARGET_MATH_OP_TANHF;
    case LOOM_OP_SCALAR_ASINHF:
    case LOOM_OP_VECTOR_ASINHF:
      return LOOM_TARGET_MATH_OP_ASINHF;
    case LOOM_OP_SCALAR_ACOSHF:
    case LOOM_OP_VECTOR_ACOSHF:
      return LOOM_TARGET_MATH_OP_ACOSHF;
    case LOOM_OP_SCALAR_ATANHF:
    case LOOM_OP_VECTOR_ATANHF:
      return LOOM_TARGET_MATH_OP_ATANHF;
    case LOOM_OP_SCALAR_POWF:
    case LOOM_OP_VECTOR_POWF:
      return LOOM_TARGET_MATH_OP_POWF;
    case LOOM_OP_SCALAR_CEILF:
    case LOOM_OP_VECTOR_CEILF:
      return LOOM_TARGET_MATH_OP_CEILF;
    case LOOM_OP_SCALAR_FLOORF:
    case LOOM_OP_VECTOR_FLOORF:
      return LOOM_TARGET_MATH_OP_FLOORF;
    case LOOM_OP_SCALAR_ROUNDF:
    case LOOM_OP_VECTOR_ROUNDF:
      return LOOM_TARGET_MATH_OP_ROUNDF;
    case LOOM_OP_SCALAR_ROUNDEVENF:
    case LOOM_OP_VECTOR_ROUNDEVENF:
      return LOOM_TARGET_MATH_OP_ROUNDEVENF;
    case LOOM_OP_SCALAR_TRUNCF:
    case LOOM_OP_VECTOR_TRUNCF:
      return LOOM_TARGET_MATH_OP_TRUNCF;
    case LOOM_OP_SCALAR_SQRTF:
    case LOOM_OP_VECTOR_SQRTF:
      return LOOM_TARGET_MATH_OP_SQRTF;
    case LOOM_OP_SCALAR_RSQRTF:
    case LOOM_OP_VECTOR_RSQRTF:
      return LOOM_TARGET_MATH_OP_RSQRTF;
    case LOOM_OP_SCALAR_LOG10F:
    case LOOM_OP_VECTOR_LOG10F:
      return LOOM_TARGET_MATH_OP_LOG10F;
    case LOOM_OP_SCALAR_EXPM1F:
    case LOOM_OP_VECTOR_EXPM1F:
      return LOOM_TARGET_MATH_OP_EXPM1F;
    case LOOM_OP_SCALAR_LOG1PF:
    case LOOM_OP_VECTOR_LOG1PF:
      return LOOM_TARGET_MATH_OP_LOG1PF;
    case LOOM_OP_SCALAR_CBRTF:
    case LOOM_OP_VECTOR_CBRTF:
      return LOOM_TARGET_MATH_OP_CBRTF;
    case LOOM_OP_SCALAR_SINF:
    case LOOM_OP_VECTOR_SINF:
      return LOOM_TARGET_MATH_OP_SINF;
    case LOOM_OP_SCALAR_COSF:
    case LOOM_OP_VECTOR_COSF:
      return LOOM_TARGET_MATH_OP_COSF;
    case LOOM_OP_SCALAR_SINTURNSF:
    case LOOM_OP_VECTOR_SINTURNSF:
      return LOOM_TARGET_MATH_OP_SINTURNSF;
    case LOOM_OP_SCALAR_COSTURNSF:
    case LOOM_OP_VECTOR_COSTURNSF:
      return LOOM_TARGET_MATH_OP_COSTURNSF;
    case LOOM_OP_SCALAR_SINPIF:
    case LOOM_OP_VECTOR_SINPIF:
      return LOOM_TARGET_MATH_OP_SINPIF;
    case LOOM_OP_SCALAR_COSPIF:
    case LOOM_OP_VECTOR_COSPIF:
      return LOOM_TARGET_MATH_OP_COSPIF;
    case LOOM_OP_SCALAR_TANF:
    case LOOM_OP_VECTOR_TANF:
      return LOOM_TARGET_MATH_OP_TANF;
    case LOOM_OP_SCALAR_ERFCF:
    case LOOM_OP_VECTOR_ERFCF:
      return LOOM_TARGET_MATH_OP_ERFCF;
    case LOOM_OP_SCALAR_ERFF:
    case LOOM_OP_VECTOR_ERFF:
      return LOOM_TARGET_MATH_OP_ERFF;
    case LOOM_OP_SCALAR_LOGISTICF:
    case LOOM_OP_VECTOR_LOGISTICF:
      return LOOM_TARGET_MATH_OP_LOGISTICF;
    case LOOM_OP_SCALAR_SILUF:
    case LOOM_OP_VECTOR_SILUF:
      return LOOM_TARGET_MATH_OP_SILUF;
    case LOOM_OP_SCALAR_SOFTPLUSF:
    case LOOM_OP_VECTOR_SOFTPLUSF:
      return LOOM_TARGET_MATH_OP_SOFTPLUSF;
    case LOOM_OP_SCALAR_ADDF:
    case LOOM_OP_VECTOR_ADDF:
      return LOOM_TARGET_MATH_OP_ADDF;
    case LOOM_OP_SCALAR_SUBF:
    case LOOM_OP_VECTOR_SUBF:
      return LOOM_TARGET_MATH_OP_SUBF;
    case LOOM_OP_SCALAR_MULF:
    case LOOM_OP_VECTOR_MULF:
      return LOOM_TARGET_MATH_OP_MULF;
    case LOOM_OP_SCALAR_DIVF:
    case LOOM_OP_VECTOR_DIVF:
      return LOOM_TARGET_MATH_OP_DIVF;
    case LOOM_OP_SCALAR_REMF:
    case LOOM_OP_VECTOR_REMF:
      return LOOM_TARGET_MATH_OP_REMF;
    case LOOM_OP_SCALAR_GELUF:
      return loom_math_legalize_scalar_geluf_op(op);
    case LOOM_OP_VECTOR_GELUF:
      return loom_math_legalize_vector_geluf_op(op);
    default:
      return LOOM_TARGET_MATH_OP_UNKNOWN;
  }
}

static bool loom_math_legalize_query_for_op(
    const loom_module_t* module, const loom_op_t* op,
    const loom_target_bundle_t* target_bundle,
    loom_target_math_query_t* out_query) {
  const loom_target_math_op_t math_op = loom_math_legalize_op_kind(op);
  if (math_op == LOOM_TARGET_MATH_OP_UNKNOWN) {
    return false;
  }
  const loom_type_t result_type =
      loom_module_value_type(module, loom_op_results(op)[0]);
  *out_query = (loom_target_math_query_t){
      .target_bundle = target_bundle,
      .math_op = math_op,
      .lane_domain = loom_type_is_scalar(result_type)
                         ? LOOM_TARGET_MATH_LANE_DOMAIN_SCALAR
                         : LOOM_TARGET_MATH_LANE_DOMAIN_VECTOR,
      .value_type = result_type,
      .element_type = loom_type_element_type(result_type),
      .fastmath_flags = loom_math_legalize_fastmath_flags(op->instance_flags),
      .requirement_flags =
          op->instance_flags & LOOM_TARGET_MATH_REQUIREMENT_FLAG_PRESERVE,
  };
  return true;
}

static const loom_target_math_source_function_t* loom_math_recipe_source(
    const loom_target_math_policy_t* policy,
    const loom_target_math_query_t* query,
    const loom_target_math_policy_decision_t* decision,
    loom_target_math_source_id_t* out_definition) {
  if (!policy->table || !policy->table->source_functions) {
    return NULL;
  }
  if (decision->evaluation.kind ==
      LOOM_TARGET_MATH_EVALUATION_CALLABLE_PACKET) {
    *out_definition = LOOM_TARGET_MATH_SOURCE_PACKET;
    return &policy->table->source_functions[*out_definition];
  }
  switch (decision->recipe) {
    case LOOM_TARGET_MATH_RECIPE_REDUCED_RADIANS:
      *out_definition = query->element_type == LOOM_SCALAR_TYPE_F32
                            ? LOOM_TARGET_MATH_SOURCE_SINCOS_F32
                            : LOOM_TARGET_MATH_SOURCE_SINCOS_F64;
      break;
    case LOOM_TARGET_MATH_RECIPE_RESTORING_DIV_F32:
      *out_definition = LOOM_TARGET_MATH_SOURCE_DIV_F32;
      break;
    case LOOM_TARGET_MATH_RECIPE_RESTORING_SQRT_F32:
      *out_definition = LOOM_TARGET_MATH_SOURCE_SQRT_F32;
      break;
    case LOOM_TARGET_MATH_RECIPE_EXTENDED_POWER:
      *out_definition = LOOM_TARGET_MATH_SOURCE_POWER_F32;
      break;
    default:
      return NULL;
  }
  const loom_target_math_source_function_t* function =
      &policy->table->source_functions[*out_definition];
  return function->materialize ? function : NULL;
}

const loom_target_math_source_function_t* loom_math_source_function_query(
    const loom_module_t* module, const loom_op_t* op,
    const loom_target_bundle_t* bundle,
    const loom_target_math_policy_registry_t* policies,
    loom_target_math_source_binding_t* out_binding) {
  const loom_target_math_policy_t* policy =
      loom_target_math_policy_registry_lookup_for_bundle(policies, bundle);
  if (!policy || !policy->table || !policy->table->source_functions) {
    return NULL;
  }
  if (!loom_math_legalize_query_for_op(module, op, bundle,
                                       &out_binding->query)) {
    return NULL;
  }
  loom_target_math_policy_query(policy, &out_binding->query,
                                &out_binding->decision);
  return loom_math_recipe_source(policy, &out_binding->query,
                                 &out_binding->decision,
                                 &out_binding->definition);
}

static iree_string_view_t loom_math_legalize_function_name(
    const loom_math_legalize_state_t* state) {
  const loom_symbol_ref_t callee = loom_func_like_callee(state->function);
  if (!loom_symbol_ref_is_valid(callee) || callee.module_id != 0 ||
      callee.symbol_id >= state->module->symbols.count) {
    return iree_string_view_empty();
  }
  const loom_symbol_t* symbol =
      &state->module->symbols.entries[callee.symbol_id];
  if (symbol->name_id >= state->module->strings.count) {
    return iree_string_view_empty();
  }
  return loom_string_table_get(&state->module->strings, symbol->name_id);
}

static iree_string_view_t loom_math_legalize_constraint_key(
    const loom_math_legalize_state_t* state,
    const loom_target_math_policy_decision_t* decision) {
  return state->policy && decision ? loom_target_math_policy_constraint_key(
                                         state->policy, decision->constraint)
                                   : iree_string_view_empty();
}

static iree_status_t loom_math_legalize_record_report_row(
    loom_math_legalize_state_t* state, const loom_op_t* op,
    const loom_target_math_query_t* query,
    const loom_target_math_policy_decision_t* decision,
    loom_target_compile_report_math_action_t action, uint64_t created_op_count,
    uint64_t erased_op_count) {
  if (state->compile_report == NULL) {
    return iree_ok_status();
  }
  const loom_target_math_policy_decision_t empty_decision = {0};
  if (decision == NULL) {
    decision = &empty_decision;
  }
  const loom_target_bundle_storage_t* target_storage =
      &state->target_facts->storage;
  const loom_target_compile_report_math_row_t row = {
      .function_name = loom_math_legalize_function_name(state),
      .source_op_name = loom_op_name(state->module, op),
      .source_op_kind = op->kind,
      .target_bundle_name = target_storage->bundle.name,
      .target_config_name = target_storage->bundle.config
                                ? target_storage->bundle.config->name
                                : iree_string_view_empty(),
      .policy_name =
          state->policy ? state->policy->name : iree_string_view_empty(),
      .constraint_key = loom_math_legalize_constraint_key(state, decision),
      .math_op = query->math_op,
      .lane_domain = query->lane_domain,
      .element_type = query->element_type,
      .action = action,
      .recipe = decision->recipe,
      .source_fastmath_flags = query->fastmath_flags,
      .recipe_fastmath_flags = decision->recipe_fastmath_flags,
      .native_required_fastmath_flags =
          decision->native_required_fastmath_flags,
      .created_op_count = created_op_count,
      .erased_op_count = erased_op_count,
  };
  return loom_target_compile_report_record_math_row(state->compile_report,
                                                    &row);
}

static iree_status_t loom_math_legalize_emit(
    loom_math_legalize_state_t* state, const loom_op_t* op,
    const loom_error_def_t* error, const loom_diagnostic_param_t* params,
    iree_host_size_t param_count) {
  const loom_diagnostic_emission_t emission = {
      .op = op,
      .error = error,
      .params = params,
      .param_count = param_count,
  };
  return iree_diagnostic_emit(state->pass->diagnostic_emitter, &emission);
}

static iree_status_t loom_math_legalize_emit_missing_policy(
    loom_math_legalize_state_t* state, const loom_op_t* op) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(loom_op_name(state->module, op)),
      loom_param_string(state->pass->info->name),
      loom_param_string(
          state->target_facts->storage.config.contract_set.spelling),
  };
  return loom_math_legalize_emit(state, op, LOOM_ERR_LOWERING_034, params,
                                 IREE_ARRAYSIZE(params));
}

static iree_string_view_t loom_math_legalize_scalar_type_name(
    loom_scalar_type_t type) {
  const char* name = loom_scalar_type_name(type);
  return name ? iree_make_cstring_view(name) : IREE_SV("unknown");
}

static iree_status_t loom_math_legalize_emit_missing_recipe(
    loom_math_legalize_state_t* state, const loom_op_t* op,
    const loom_target_math_query_t* query,
    const loom_target_math_policy_decision_t* decision) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(loom_op_name(state->module, op)),
      loom_param_string(state->pass->info->name),
      loom_param_string(state->policy->name),
      loom_param_string(loom_target_math_recipe_name(decision->recipe)),
      loom_param_string(loom_target_math_op_name(query->math_op)),
      loom_param_string(loom_target_math_lane_domain_name(query->lane_domain)),
      loom_param_string(
          loom_math_legalize_scalar_type_name(query->element_type)),
      loom_param_string(loom_math_legalize_constraint_key(state, decision)),
  };
  return loom_math_legalize_emit(state, op, LOOM_ERR_LOWERING_035, params,
                                 IREE_ARRAYSIZE(params));
}

static iree_status_t loom_math_legalize_emit_rejected(
    loom_math_legalize_state_t* state, const loom_op_t* op,
    const loom_target_math_query_t* query,
    const loom_target_math_policy_decision_t* decision) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(loom_op_name(state->module, op)),
      loom_param_string(state->pass->info->name),
      loom_param_string(state->policy->name),
      loom_param_string(loom_target_math_op_name(query->math_op)),
      loom_param_string(loom_target_math_lane_domain_name(query->lane_domain)),
      loom_param_string(
          loom_math_legalize_scalar_type_name(query->element_type)),
      loom_param_string(loom_math_legalize_constraint_key(state, decision)),
  };
  return loom_math_legalize_emit(state, op, LOOM_ERR_LOWERING_036, params,
                                 IREE_ARRAYSIZE(params));
}

static bool loom_math_legalize_policy_action_is_known(
    loom_target_math_policy_action_t action) {
  switch (action) {
    case LOOM_TARGET_MATH_POLICY_ACTION_KEEP:
    case LOOM_TARGET_MATH_POLICY_ACTION_REWRITE:
    case LOOM_TARGET_MATH_POLICY_ACTION_REJECT:
      return true;
    case LOOM_TARGET_MATH_POLICY_ACTION_UNKNOWN:
      return false;
  }
  return false;
}

// Let the memory planner see the original lane correspondence before
// expanding inline products or emitting calls that clobber live packets.
static loom_op_t* loom_math_packet_store_root(const loom_module_t* module,
                                              loom_op_t* op, loom_type_t type,
                                              uint16_t width) {
  uint32_t count;
  if (!loom_vector_packet_static_lane_count(type, &count) ||
      count < 2u * width) {
    return NULL;
  }
  const loom_value_t* value = loom_module_value(module, loom_op_results(op)[0]);
  const loom_use_t* use = loom_value_single_use(value);
  return use && loom_use_user_op(*use)->kind == LOOM_OP_VECTOR_STORE
             ? loom_use_user_op(*use)
             : NULL;
}

static iree_status_t loom_math_partition_stores(
    loom_rewriter_t* rewriter, loom_math_packet_store_t* stores,
    loom_greedy_rewrite_result_t* result) {
  loom_motion_read_barrier_table_t* read_barriers = NULL;
  for (loom_math_packet_store_t* store = stores; store; store = store->next) {
    bool changed;
    IREE_RETURN_IF_ERROR(loom_vector_packet_partition_computation_store(
        rewriter, store->op, store->packet_bits, &read_barriers, &changed));
    if (changed) {
      IREE_RETURN_IF_ERROR(loom_rewriter_propagate_value_facts(rewriter));
      loom_greedy_rewrite_result_record_change(
          result, rewriter, LOOM_GREEDY_REWRITE_CHANGE_FLAG_COUNT_MODIFIED_OP);
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_math_legalize_build_value(
    loom_math_legalize_state_t* state, loom_rewriter_t* rewriter, loom_op_t* op,
    loom_value_id_t* out_value) {
  *out_value = LOOM_VALUE_ID_INVALID;
  if (loom_pass_has_error_diagnostics(state->pass)) {
    return iree_ok_status();
  }

  loom_target_math_query_t query = {0};
  if (!loom_math_legalize_query_for_op(
          state->module, op, loom_target_facts_bundle(state->target_facts),
          &query)) {
    return iree_ok_status();
  }

  if (state->policy == NULL) {
    IREE_RETURN_IF_ERROR(loom_math_legalize_record_report_row(
        state, op, &query, /*decision=*/NULL,
        LOOM_TARGET_COMPILE_REPORT_MATH_ACTION_MISSING_POLICY,
        /*created_op_count=*/0, /*erased_op_count=*/0));
    return loom_math_legalize_emit_missing_policy(state, op);
  }

  loom_vector_fragment_fact_t matrix_storage;
  const loom_vector_fragment_fact_t* matrix = loom_math_evaluation_query_matrix(
      rewriter, query.lane_domain, op, &matrix_storage);
  if (matrix && state->policy->opaque_matrix_components) {
    // Mixed-type intermediates have no common matrix component numbering.
    // Lower the named operation at its native boundary and legalize scalar
    // intermediates where each component is individually addressable.
    return iree_ok_status();
  }
  loom_target_math_policy_decision_t decision = {0};
  loom_target_math_policy_query(state->policy, &query, &decision);
  if (!loom_math_legalize_policy_action_is_known(decision.action)) {
    IREE_ASSERT_UNREACHABLE("target math policy returned unknown action");
    IREE_BUILTIN_UNREACHABLE();
  }

  loom_power_degree_t degree = {0};
  if (query.math_op == LOOM_TARGET_MATH_OP_POWF &&
      (decision.action == LOOM_TARGET_MATH_POLICY_ACTION_REJECT ||
       decision.recipe == LOOM_TARGET_MATH_RECIPE_EXTENDED_POWER)) {
    const loom_scalar_type_t accumulator =
        loom_scalar_type_bitwidth(query.element_type) < 32
            ? LOOM_SCALAR_TYPE_F32
            : query.element_type;
    bool fixed = loom_powf_query_degree(op, rewriter, &degree);
    if (fixed && degree.root_count &&
        decision.recipe == LOOM_TARGET_MATH_RECIPE_EXTENDED_POWER) {
      // A short root/product chain is useful only if its ordinary square
      // root is available at this shape and precision. Otherwise the same
      // compensated power that accepts a loaded exponent handles this degree.
      fixed = loom_target_math_policy_supports(
          state->policy, query.target_bundle, LOOM_TARGET_MATH_OP_SQRTF,
          loom_math_evaluation_type_with_element(query.value_type, accumulator),
          0);
    }
    if (fixed) {
      decision = (loom_target_math_policy_decision_t){
          .action = LOOM_TARGET_MATH_POLICY_ACTION_REWRITE,
          .recipe = LOOM_TARGET_MATH_RECIPE_FIXED_POWER,
      };
    }
    if (decision.action == LOOM_TARGET_MATH_POLICY_ACTION_REWRITE &&
        accumulator != query.element_type) {
      decision.evaluation.kind = LOOM_TARGET_MATH_EVALUATION_WIDENED;
      decision.evaluation.accumulator_element_type = accumulator;
    }
  }
  if (decision.action == LOOM_TARGET_MATH_POLICY_ACTION_REJECT) {
    IREE_RETURN_IF_ERROR(loom_math_legalize_record_report_row(
        state, op, &query, &decision,
        LOOM_TARGET_COMPILE_REPORT_MATH_ACTION_REJECTED,
        /*created_op_count=*/0, /*erased_op_count=*/0));
    return loom_math_legalize_emit_rejected(state, op, &query, &decision);
  }

  // Realize the positive source requirement around an otherwise ordinary
  // trigonometric op. Its native evaluation is selected by the same policy
  // after this requirement has been consumed, without target-specific repairs.
  if (iree_any_bit_set(query.requirement_flags,
                       LOOM_TARGET_MATH_REQUIREMENT_FLAG_PRESERVE)) {
    decision = (loom_target_math_policy_decision_t){
        .action = LOOM_TARGET_MATH_POLICY_ACTION_REWRITE,
        .recipe = LOOM_TARGET_MATH_RECIPE_PRESERVE_TRIGONOMETRIC_ZEROS,
    };
  } else if (decision.action == LOOM_TARGET_MATH_POLICY_ACTION_KEEP) {
    return iree_ok_status();
  }

  if (state->packet_stores &&
      loom_math_evaluation_has_fixed_width(decision.evaluation.kind)) {
    const uint16_t width = decision.evaluation.packet_lane_count;
    loom_op_t* root =
        loom_math_packet_store_root(state->module, op, query.value_type, width);
    if (root) {
      loom_math_packet_store_t* store;
      IREE_RETURN_IF_ERROR(
          iree_arena_allocate(rewriter->arena, sizeof(*store), (void**)&store));
      *store = (loom_math_packet_store_t){
          .next = *state->packet_stores,
          .op = root,
          .packet_bits = width * loom_scalar_type_bitwidth(query.element_type)};
      *state->packet_stores = store;
      return iree_ok_status();
    }
  }

  // The module pass publishes the private function once after all workers
  // have selected their short recipes, including roots created by power.
  loom_target_math_source_id_t definition;
  if (loom_math_recipe_source(state->policy, &query, &decision, &definition)) {
    return iree_ok_status();
  }
  const loom_math_legalize_recipe_context_t context = {
      .pass = state->pass,
      .module = state->module,
      .query = query,
      .decision = decision,
      .matrix = matrix,
      .power_degree = degree,
  };
  const uint64_t created_op_count_before = rewriter->created_op_count;
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_elementwise_recipe(
      &context, op, rewriter, out_value));
  if (*out_value == LOOM_VALUE_ID_INVALID) {
    IREE_RETURN_IF_ERROR(loom_math_legalize_record_report_row(
        state, op, &query, &decision,
        LOOM_TARGET_COMPILE_REPORT_MATH_ACTION_MISSING_RECIPE,
        /*created_op_count=*/0, /*erased_op_count=*/0));
    return loom_math_legalize_emit_missing_recipe(state, op, &query, &decision);
  }
  IREE_RETURN_IF_ERROR(loom_math_legalize_record_report_row(
      state, op, &query, &decision,
      LOOM_TARGET_COMPILE_REPORT_MATH_ACTION_REWRITTEN,
      rewriter->created_op_count - created_op_count_before,
      /*erased_op_count=*/1));
  return iree_ok_status();
}

static iree_status_t loom_math_legalize_prepare_value(
    void* user_data, loom_rewriter_t* rewriter, loom_op_t* op,
    iree_arena_allocator_t* arena, loom_rewrite_action_t** out_action) {
  loom_value_id_t value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_math_legalize_build_value(user_data, rewriter, op, &value));
  return loom_greedy_prepare_substitution(value, arena, out_action);
}

static iree_status_t loom_math_target_legalize_arithmetic(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
  };
  if (!context->rewriter->math_policy) {
    return iree_ok_status();
  }
  loom_math_legalize_state_t state = {
      .pass = context->pass,
      .module = context->module,
      .function = context->function,
      .target_facts = context->target_facts,
      .policy = context->rewriter->math_policy,
      .compile_report = loom_target_math_pass_capability_compile_report(
          loom_target_math_pass_capability_from_pass(context->pass)),
  };
  loom_value_id_t value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_math_legalize_build_value(&state, context->rewriter, op, &value));
  if (value != LOOM_VALUE_ID_INVALID) {
    IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_and_erase(
        context->rewriter, op, &value, 1));
    out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  }
  return iree_ok_status();
}

typedef iree_status_t (*loom_math_conversion_builder_fn_t)(
    loom_builder_t* builder, loom_value_id_t input, loom_type_t input_type,
    loom_type_t result_type, loom_location_id_t location, loom_op_t** out_op);
typedef iree_status_t (*loom_math_binary_builder_fn_t)(
    loom_builder_t* builder, loom_value_id_t lhs, loom_value_id_t rhs,
    loom_type_t result_type, loom_location_id_t location, loom_op_t** out_op);
typedef iree_status_t (*loom_math_integer_constant_builder_fn_t)(
    loom_builder_t* builder, int64_t value, loom_type_t result_type,
    loom_location_id_t location, loom_op_t** out_op);

typedef struct loom_math_sign_builders_t {
  // Builds an equal-width integer/floating-point representation change.
  loom_math_conversion_builder_fn_t bitcast;
  // Builds the sign or magnitude mask.
  loom_math_integer_constant_builder_fn_t constanti;
  // Clears all bits outside the selected mask.
  loom_math_binary_builder_fn_t bitwise_and;
  // Joins the magnitude and sign fields.
  loom_math_binary_builder_fn_t bitwise_or;
  // Toggles the sign field.
  loom_math_binary_builder_fn_t bitwise_xor;
} loom_math_sign_builders_t;

static iree_status_t loom_math_build_conversion(
    loom_math_conversion_builder_fn_t build, loom_builder_t* builder,
    loom_location_id_t location, loom_value_id_t input, loom_type_t input_type,
    loom_type_t result_type, loom_value_id_t* out_result) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(
      build(builder, input, input_type, result_type, location, &op));
  *out_result = loom_op_results(op)[0];
  return iree_ok_status();
}

static iree_status_t loom_math_build_binary(
    loom_math_binary_builder_fn_t build, loom_builder_t* builder,
    loom_location_id_t location, loom_value_id_t lhs, loom_value_id_t rhs,
    loom_type_t result_type, loom_value_id_t* out_result) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(build(builder, lhs, rhs, result_type, location, &op));
  *out_result = loom_op_results(op)[0];
  return iree_ok_status();
}

static iree_status_t loom_math_build_integer_constant(
    loom_math_integer_constant_builder_fn_t build, loom_builder_t* builder,
    loom_location_id_t location, loom_type_t result_type, int64_t value,
    loom_value_id_t* out_result) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(build(builder, value, result_type, location, &op));
  *out_result = loom_op_results(op)[0];
  return iree_ok_status();
}

static iree_status_t loom_math_build_scalar_integer_constant(
    loom_builder_t* builder, int64_t value, loom_type_t result_type,
    loom_location_id_t location, loom_op_t** out_op) {
  return loom_scalar_constant_build(builder, loom_attr_i64(value), result_type,
                                    location, out_op);
}

// Builds exact signum from the encoded sign and magnitude fields. The unsigned
// range predicates accept every nonzero value through the format's numeric
// upper bound, including infinity for IEEE formats. NaNs and both signed zeros
// therefore select canonical positive zero. Keeping the range test
// comparison-only also supports vector i64 targets that lack packed integer
// arithmetic.
static iree_status_t loom_math_build_float_signum(
    loom_builder_t* builder, loom_location_id_t location,
    loom_value_id_t input_bits, loom_type_t integer_type,
    const loom_math_sign_builders_t* builders,
    const loom_numeric_float_encoding_t* encoding,
    loom_value_id_t* out_result) {
  const bool is_vector = loom_type_is_vector(integer_type);
  loom_type_t predicate_type = integer_type;
  predicate_type.header = loom_type_make_header(
      loom_type_kind(integer_type), LOOM_SCALAR_TYPE_I1,
      loom_type_rank(integer_type), loom_type_flags(integer_type));

  loom_value_id_t magnitude_mask = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_math_build_integer_constant(
      builders->constanti, builder, location, integer_type,
      (int64_t)encoding->magnitude_mask, &magnitude_mask));
  loom_value_id_t magnitude = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_math_build_binary(
      builders->bitwise_and, builder, location, input_bits, magnitude_mask,
      integer_type, &magnitude));

  loom_value_id_t zero = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_math_build_integer_constant(
      builders->constanti, builder, location, integer_type, 0, &zero));
  const uint64_t maximum_numeric_magnitude =
      encoding->special_layout == LOOM_NUMERIC_FLOAT_SPECIAL_LAYOUT_FINITE_NAN
          ? encoding->special_magnitude - 1
          : encoding->special_magnitude;
  loom_value_id_t numeric_bound = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_math_build_integer_constant(
      builders->constanti, builder, location, integer_type,
      (int64_t)maximum_numeric_magnitude, &numeric_bound));
  loom_op_t* nonzero_op = NULL;
  loom_op_t* numeric_op = NULL;
  if (is_vector) {
    IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
        builder, LOOM_VECTOR_CMPI_PREDICATE_UGT, magnitude, zero, integer_type,
        predicate_type, location, &nonzero_op));
    IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
        builder, LOOM_VECTOR_CMPI_PREDICATE_ULE, magnitude, numeric_bound,
        integer_type, predicate_type, location, &numeric_op));
  } else {
    IREE_RETURN_IF_ERROR(
        loom_scalar_cmpi_build(builder, LOOM_SCALAR_CMPI_PREDICATE_UGT,
                               magnitude, zero, location, &nonzero_op));
    IREE_RETURN_IF_ERROR(loom_scalar_cmpi_build(
        builder, LOOM_SCALAR_CMPI_PREDICATE_ULE, magnitude, numeric_bound,
        location, &numeric_op));
  }
  const int32_t bit_width =
      loom_scalar_type_bitwidth(loom_type_element_type(integer_type));
  const int64_t sign_mask =
      bit_width == 64 ? INT64_MIN : -(INT64_C(1) << (bit_width - 1));
  loom_value_id_t sign_mask_value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_math_build_integer_constant(
      builders->constanti, builder, location, integer_type, sign_mask,
      &sign_mask_value));
  loom_value_id_t sign = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_math_build_binary(builders->bitwise_and, builder, location,
                             input_bits, sign_mask_value, integer_type, &sign));
  loom_value_id_t one_magnitude = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_math_build_integer_constant(
      builders->constanti, builder, location, integer_type,
      (int64_t)encoding->one_magnitude, &one_magnitude));
  loom_value_id_t signed_one = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_math_build_binary(builders->bitwise_or, builder,
                                              location, sign, one_magnitude,
                                              integer_type, &signed_one));
  loom_op_t* numeric_select_op = NULL;
  loom_op_t* nonzero_select_op = NULL;
  if (is_vector) {
    IREE_RETURN_IF_ERROR(loom_vector_select_build(
        builder, loom_op_results(numeric_op)[0], signed_one, zero, integer_type,
        location, &numeric_select_op));
    IREE_RETURN_IF_ERROR(
        loom_vector_select_build(builder, loom_op_results(nonzero_op)[0],
                                 loom_op_results(numeric_select_op)[0], zero,
                                 integer_type, location, &nonzero_select_op));
  } else {
    IREE_RETURN_IF_ERROR(loom_scf_select_build(
        builder, loom_op_results(numeric_op)[0], signed_one, zero, integer_type,
        location, &numeric_select_op));
    IREE_RETURN_IF_ERROR(
        loom_scf_select_build(builder, loom_op_results(nonzero_op)[0],
                              loom_op_results(numeric_select_op)[0], zero,
                              integer_type, location, &nonzero_select_op));
  }
  *out_result = loom_op_results(nonzero_select_op)[0];
  return iree_ok_status();
}

// Exact sign-bit operations preserve zero, infinity, subnormal, and NaN payload
// encodings. Signum instead classifies the encoded magnitude and returns
// canonical signed one or positive zero. Target contracts are queried before
// these portable recipes, so native scalar and packed vector forms remain
// preferred wherever they exist.
static iree_status_t loom_math_target_legalize_float_sign(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
  };

  const loom_value_id_t input = loom_op_operands(op)[0];
  const loom_type_t float_type = loom_module_value_type(context->module, input);
  const loom_scalar_type_t float_element = loom_type_element_type(float_type);
  const int32_t bit_width = loom_scalar_type_bitwidth(float_element);
  const loom_scalar_type_t integer_element =
      bit_width == 8    ? LOOM_SCALAR_TYPE_I8
      : bit_width == 16 ? LOOM_SCALAR_TYPE_I16
      : bit_width == 32 ? LOOM_SCALAR_TYPE_I32
                        : LOOM_SCALAR_TYPE_I64;
  loom_type_t integer_type = float_type;
  integer_type.header = loom_type_make_header(
      loom_type_kind(float_type), integer_element, loom_type_rank(float_type),
      loom_type_flags(float_type));

  const bool is_vector = loom_type_is_vector(float_type);
  const loom_math_sign_builders_t builders = is_vector
      ? (loom_math_sign_builders_t){
            .bitcast = loom_vector_bitcast_build,
            .constanti = loom_vector_splati_build,
            .bitwise_and = loom_vector_andi_build,
            .bitwise_or = loom_vector_ori_build,
            .bitwise_xor = loom_vector_xori_build,
        }
      : (loom_math_sign_builders_t){
            .bitcast = loom_scalar_bitcast_build,
            .constanti = loom_math_build_scalar_integer_constant,
            .bitwise_and = loom_scalar_andi_build,
            .bitwise_or = loom_scalar_ori_build,
            .bitwise_xor = loom_scalar_xori_build,
        };
  const int64_t sign_mask =
      bit_width == 64 ? INT64_MIN : -(INT64_C(1) << (bit_width - 1));
  const int64_t magnitude_mask =
      bit_width == 64 ? INT64_MAX : (INT64_C(1) << (bit_width - 1)) - 1;

  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_value_id_t input_bits = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_math_build_conversion(builders.bitcast, builder, op->location, input,
                                 float_type, integer_type, &input_bits));

  const bool is_absolute = loom_scalar_absf_isa(op) || loom_vector_absf_isa(op);
  const bool is_negate = loom_scalar_negf_isa(op) || loom_vector_negf_isa(op);
  const bool is_signum = loom_scalar_signf_isa(op) || loom_vector_signf_isa(op);
  loom_value_id_t result_bits = LOOM_VALUE_ID_INVALID;
  if (is_signum) {
    loom_numeric_float_encoding_t encoding;
    const bool has_encoding =
        loom_numeric_float_encoding(float_element, &encoding);
    IREE_ASSERT(has_encoding);
    (void)has_encoding;
    IREE_RETURN_IF_ERROR(loom_math_build_float_signum(
        builder, op->location, input_bits, integer_type, &builders, &encoding,
        &result_bits));
  } else if (is_absolute || is_negate) {
    loom_value_id_t mask = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_math_build_integer_constant(
        builders.constanti, builder, op->location, integer_type,
        is_absolute ? magnitude_mask : sign_mask, &mask));
    IREE_RETURN_IF_ERROR(loom_math_build_binary(
        is_absolute ? builders.bitwise_and : builders.bitwise_xor, builder,
        op->location, input_bits, mask, integer_type, &result_bits));
  } else {
    loom_value_id_t sign_bits = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_math_build_conversion(
        builders.bitcast, builder, op->location, loom_op_operands(op)[1],
        float_type, integer_type, &sign_bits));
    loom_value_id_t mask = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_math_build_integer_constant(
        builders.constanti, builder, op->location, integer_type, magnitude_mask,
        &mask));
    loom_value_id_t magnitude_bits = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_math_build_binary(builders.bitwise_and, builder,
                                                op->location, input_bits, mask,
                                                integer_type, &magnitude_bits));
    IREE_RETURN_IF_ERROR(loom_math_build_integer_constant(
        builders.constanti, builder, op->location, integer_type, sign_mask,
        &mask));
    IREE_RETURN_IF_ERROR(loom_math_build_binary(builders.bitwise_and, builder,
                                                op->location, sign_bits, mask,
                                                integer_type, &sign_bits));
    IREE_RETURN_IF_ERROR(loom_math_build_binary(
        builders.bitwise_or, builder, op->location, magnitude_bits, sign_bits,
        integer_type, &result_bits));
  }

  loom_value_id_t replacement = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_math_build_conversion(
      builders.bitcast, builder, op->location, result_bits, integer_type,
      float_type, &replacement));
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  return iree_ok_status();
}

// An ordinary register-sized payload can be reduced in power-of-two
// packets. A zero ceiling delegates the shape to the target packet planner.
static uint32_t loom_math_extremum_packet_width(
    const loom_target_legalization_context_t* context, loom_type_t input) {
  const loom_target_vector_packet_policy_t* policy =
      context->vector_packet_policy;
  const uint32_t bits = policy ? policy->maximum_unpacketized_bit_count : 0;
  if (!bits || bits == LOOM_TARGET_VECTOR_PACKET_UNBOUNDED_BIT_COUNT) {
    return 0;
  }
  return bits / loom_scalar_type_bitwidth(loom_type_element_type(input));
}

bool loom_math_match_extremum_reduction(
    const loom_target_legalizer_entry_t* entry,
    const loom_target_legalization_context_t* context, const loom_op_t* op) {
  (void)entry;
  if (!loom_combining_kind_is_float_extremum(loom_vector_reduce_kind(op))) {
    return false;
  }
  const loom_type_t input =
      loom_module_value_type(context->module, loom_vector_reduce_input(op));
  // A short fold costs less than mapping the seed and reversing the
  // final key. An empty reduction also preserves the seed unchanged.
  uint32_t count;
  if (!loom_vector_packet_static_lane_count(input, &count) || count < 8) {
    return false;
  }
  // A relaxed, balanced tree on full words can compare the original
  // floating lanes without NaN or signed-zero handling at each level.
  const uint8_t relaxed = LOOM_VECTOR_FASTMATHFLAGS_REASSOC |
                          LOOM_VECTOR_FASTMATHFLAGS_NNAN |
                          LOOM_VECTOR_FASTMATHFLAGS_NSZ;
  if (iree_all_bits_set(op->instance_flags, relaxed) &&
      loom_scalar_type_bitwidth(loom_type_element_type(input)) >= 32 &&
      iree_math_is_power_of_two_i64(count)) {
    return false;
  }
  const uint32_t width = loom_math_extremum_packet_width(context, input);
  return !width || count <= width * LOOM_VECTOR_PACKET_STATIC_OP_LIMIT;
}

loom_op_kind_t loom_math_extremum_bound_op(const loom_rewriter_t* rewriter,
                                           const loom_op_t* op,
                                           loom_type_t type,
                                           loom_combining_kind_t kind) {
  const bool minimum = loom_combining_kind_is_minimum_float_extremum(kind);
  const bool vector = loom_type_is_vector(type);
  for (uint32_t i = 0; i < 2; ++i) {
    const loom_value_facts_t facts = loom_rewriter_float_element_facts(
        rewriter, loom_op_const_operands(op)[i], type);
    // NaN normalization can change the sign bit of the bound.
    if (!iree_any_bit_set(op->instance_flags, LOOM_SCALAR_FASTMATHFLAGS_NNAN) &&
        !loom_value_facts_is_not_nan(facts)) {
      continue;
    }
    switch (loom_float_sign_from_facts(loom_type_element_type(type), &facts)) {
      case LOOM_FLOAT_SIGN_POSITIVE:
        // Signed order puts negatives below the bound and sorts positives
        // by magnitude. It also puts -0 below +0.
        return minimum ? (vector ? LOOM_OP_VECTOR_MINSI : LOOM_OP_SCALAR_MINSI)
                       : (vector ? LOOM_OP_VECTOR_MAXSI : LOOM_OP_SCALAR_MAXSI);
      case LOOM_FLOAT_SIGN_NEGATIVE:
        // Reversed unsigned order puts positives above the bound and sorts
        // two negatives by decreasing magnitude, again keeping -0 below +0.
        return minimum ? (vector ? LOOM_OP_VECTOR_MAXUI : LOOM_OP_SCALAR_MAXUI)
                       : (vector ? LOOM_OP_VECTOR_MINUI : LOOM_OP_SCALAR_MINUI);
      case LOOM_FLOAT_SIGN_EITHER:
        break;
    }
  }
  return LOOM_OP_KIND_UNKNOWN;
}

iree_status_t loom_math_legalize_encoded_extremum(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  const loom_type_t type =
      loom_module_value_type(context->module, loom_op_const_operands(op)[0]);
  loom_value_id_t replacement;
  const uint32_t width = loom_vector_reduce_isa(op)
                             ? loom_math_extremum_packet_width(context, type)
                             : 0;
  IREE_RETURN_IF_ERROR(loom_math_build_encoded_extremum(rewriter, op, type,
                                                        width, &replacement));
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  return iree_ok_status();
}

// Only query contracts that could need an FMA rewrite. Targets with native
// F32 and F64 omit those types even when they need composition for FP8.
static bool loom_math_matches_composed_fma(
    const loom_target_legalizer_entry_t* entry,
    const loom_target_legalization_context_t* context, const loom_op_t* op) {
  (void)entry;
  const loom_target_math_policy_t* policy = context->math_policy;
  if (!policy || !policy->table) {
    return false;
  }
  // A rejected vector shape can still be partitioned into native packets.
  // Leave it intact through early legalization and boundary projection.
  if (loom_vector_fmaf_isa(op) &&
      context->mode == LOOM_TARGET_LEGALIZATION_MODE_EAGER &&
      context->policy != LOOM_TARGET_LEGALIZATION_POLICY_REFERENCE_ONLY) {
    return false;
  }
  const loom_type_t type =
      loom_module_value_type(context->module, loom_op_const_operands(op)[0]);
  // A constrained target streams wide stores before this expansion. Never
  // replicate the full integer recipe over an unpartitioned wide carrier.
  if (policy->table->integer_fma_packet_lanes && loom_type_rank(type) == 1 &&
      loom_type_dim(type, 0) > policy->table->integer_fma_packet_lanes) {
    return false;
  }
  return loom_scalar_type_set_contains(
      policy->table->integer_fma_types | policy->table->wide_fma_types,
      loom_type_element_type(type));
}

static iree_status_t loom_math_legalize_fma(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  loom_rewriter_t* rewriter = context->rewriter;
  const loom_type_t type =
      loom_module_value_type(context->module, loom_op_results(op)[0]);
  const loom_scalar_type_t element = loom_type_element_type(type);
  const loom_target_math_policy_table_t* table = context->math_policy->table;
  uint8_t inactive_lanes = 0;
  // A rejected singleton has a scalar lane program, which may have native
  // fusion. Without a vector contract the lane legalizer does not run.
  if (context->contract_query_result->outcome ==
          LOOM_TARGET_CONTRACT_QUERY_UNSUPPORTED &&
      loom_type_rank(type) == 1) {
    uint64_t lanes = loom_type_dim(type, 0);
    const uint8_t scalar_lanes =
        element == LOOM_SCALAR_TYPE_F32 ? table->scalar_f32_fma_lanes : 0;
    if (scalar_lanes) {
      // A sole static extract demands only one scalar product.
      const loom_use_t* use = loom_value_single_use(
          loom_module_value(context->module, loom_op_const_results(op)[0]));
      if (use && loom_vector_extract_isa(loom_use_user_op(*use)) &&
          loom_vector_extract_indices(loom_use_user_op(*use)).count == 0) {
        lanes = 1;
      }
    }
    if (lanes == 1 || lanes <= scalar_lanes) {
      out_result->action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT;
      return iree_ok_status();
    }
    inactive_lanes = loom_target_math_fma_padding_lanes(table, element, lanes);
  }
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_math_evaluation_t evaluation = {
      .rewriter = rewriter,
      .value_type = type,
      .fastmath_flags = loom_math_legalize_fastmath_flags(op->instance_flags),
      .location = op->location,
  };
  const loom_value_id_t* operands = loom_op_const_operands(op);
  loom_value_id_t padded[3];
  if (inactive_lanes) {
    evaluation.value_type = loom_type_shaped_1d(
        LOOM_TYPE_VECTOR, element, table->integer_fma_packet_lanes, 0);
    memcpy(padded, operands, sizeof(padded));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_pad_packet(
        &evaluation, inactive_lanes, IREE_ARRAYSIZE(padded), padded));
    operands = padded;
  }
  loom_value_id_t result;
  IREE_RETURN_IF_ERROR(loom_math_build_fma(
      &evaluation, table, loom_target_legalization_context_bundle(context),
      operands, &result));
  if (inactive_lanes) {
    const int64_t offset = 0;
    loom_op_t* slice = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_slice_build(&rewriter->builder, result,
                                                 NULL, 0, &offset, 1, type,
                                                 op->location, &slice));
    result = loom_vector_slice_result(slice);
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &result, 1, checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &result, 1));
  out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  return iree_ok_status();
}

// Keep required fusion, exact sign/exponent operations and arithmetic from
// reference rewrites in the target fixed point. Native contracts remain
// preferred, including packed BF16.
static const loom_target_legalizer_rule_t kMathLegalizerRules[] = {
    {
        .root_kind = LOOM_OP_SCALAR_FMAF,
        .match = loom_math_matches_composed_fma,
        .legalize = loom_math_legalize_fma,
    },
    {
        .root_kind = LOOM_OP_VECTOR_FMAF,
        .match = loom_math_matches_composed_fma,
        .legalize = loom_math_legalize_fma,
    },
    {
        .root_kind = LOOM_OP_SCALAR_LDEXPF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT,
        .legalize = loom_math_legalize_exponent,
    },
    {
        .root_kind = LOOM_OP_SCALAR_FREXPF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT,
        .legalize = loom_math_legalize_exponent,
    },
    {
        .root_kind = LOOM_OP_VECTOR_LDEXPF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT,
        .legalize = loom_math_legalize_exponent,
    },
    {
        .root_kind = LOOM_OP_VECTOR_FREXPF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT,
        .legalize = loom_math_legalize_exponent,
    },
    {
        .root_kind = LOOM_OP_SCALAR_ABSF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT,
        .legalize = loom_math_target_legalize_float_sign,
    },
    {
        .root_kind = LOOM_OP_SCALAR_NEGF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT,
        .legalize = loom_math_target_legalize_float_sign,
    },
    {
        .root_kind = LOOM_OP_SCALAR_COPYSIGNF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT,
        .legalize = loom_math_target_legalize_float_sign,
    },
    {
        .root_kind = LOOM_OP_SCALAR_SIGNF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT,
        .legalize = loom_math_target_legalize_float_sign,
    },
    {
        .root_kind = LOOM_OP_VECTOR_ABSF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT,
        .legalize = loom_math_target_legalize_float_sign,
    },
    {
        .root_kind = LOOM_OP_VECTOR_NEGF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT,
        .legalize = loom_math_target_legalize_float_sign,
    },
    {
        .root_kind = LOOM_OP_VECTOR_COPYSIGNF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT,
        .legalize = loom_math_target_legalize_float_sign,
    },
    {
        .root_kind = LOOM_OP_VECTOR_SIGNF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT,
        .legalize = loom_math_target_legalize_float_sign,
    },
    {
        // A target can expose scalar reciprocal roots while legalizing a
        // vector. Apply the same rounding policy as for an authored scalar.
        .root_kind = LOOM_OP_SCALAR_RSQRTF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_F64,
        .legalize = loom_math_target_legalize_arithmetic,
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
    },
    {
        .root_kind = LOOM_OP_SCALAR_ADDF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
        .legalize = loom_math_target_legalize_arithmetic,
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
    },
    {
        .root_kind = LOOM_OP_SCALAR_SUBF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
        .legalize = loom_math_target_legalize_arithmetic,
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
    },
    {
        .root_kind = LOOM_OP_SCALAR_MULF,
        .first_operand_element_types =
            LOOM_SCALAR_TYPE_SET_FLOAT_LE16 | LOOM_SCALAR_TYPE_SET_F32,
        .legalize = loom_math_target_legalize_arithmetic,
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
    },
    {
        .root_kind = LOOM_OP_SCALAR_DIVF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
        .legalize = loom_math_target_legalize_arithmetic,
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
    },
    {
        .root_kind = LOOM_OP_SCALAR_REMF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT,
        .legalize = loom_math_target_legalize_arithmetic,
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
    },
    {
        .root_kind = LOOM_OP_VECTOR_ADDF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
        .legalize = loom_math_target_legalize_arithmetic,
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
    },
    {
        .root_kind = LOOM_OP_VECTOR_SUBF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
        .legalize = loom_math_target_legalize_arithmetic,
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
    },
    {
        .root_kind = LOOM_OP_VECTOR_MULF,
        .first_operand_element_types =
            LOOM_SCALAR_TYPE_SET_FLOAT_LE16 | LOOM_SCALAR_TYPE_SET_F32,
        .legalize = loom_math_target_legalize_arithmetic,
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
    },
    {
        .root_kind = LOOM_OP_VECTOR_DIVF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
        .legalize = loom_math_target_legalize_arithmetic,
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
    },
    {
        .root_kind = LOOM_OP_VECTOR_REMF,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_FLOAT,
        .legalize = loom_math_target_legalize_arithmetic,
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
    },
};

static const loom_target_legalizer_provider_t kMathLegalizerProvider = {
    .name = IREE_SVL("math"),
    .scope = LOOM_LOW_DESCRIPTOR_SCOPE_SHARED,
    .strategy = LOOM_TARGET_LEGALIZER_STRATEGY_REFERENCE,
    .rules = kMathLegalizerRules,
    .rule_count = IREE_ARRAYSIZE(kMathLegalizerRules),
};

const loom_target_legalizer_provider_t* loom_math_target_legalizer_provider(
    void) {
  return &kMathLegalizerProvider;
}

iree_status_t loom_math_legalize_function(
    loom_pass_t* pass, loom_module_t* module, loom_func_like_t function,
    const loom_target_facts_t* target_facts, uint32_t max_iterations,
    int64_t* out_rewritten) {
  const loom_target_math_pass_capability_t* math_capability =
      loom_target_math_pass_capability_from_pass(pass);
  const loom_target_math_policy_registry_t* policy_registry =
      loom_target_math_pass_capability_policy_registry(math_capability);
  loom_target_compile_report_t* compile_report =
      loom_target_math_pass_capability_compile_report(math_capability);
  const loom_target_math_policy_t* policy =
      policy_registry ? loom_target_math_policy_registry_lookup_for_bundle(
                            policy_registry, &target_facts->storage.bundle)
                      : NULL;
  loom_math_packet_store_t* packet_stores = NULL;
  loom_math_legalize_state_t state = {
      .pass = pass,
      .module = module,
      .function = function,
      .target_facts = target_facts,
      .policy = policy,
      .compile_report = compile_report,
      .packet_stores = &packet_stores,
  };
  loom_value_fact_table_t* fact_table = NULL;
  IREE_RETURN_IF_ERROR(loom_pass_value_facts_acquire(
      pass, module,
      loom_pass_value_fact_scope_function_for_target(function, target_facts),
      &fact_table));
  iree_arena_allocator_t scratch;
  iree_arena_initialize(pass->arena->block_pool, &scratch);
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, &scratch);
  loom_rewriter_attach_value_facts(&rewriter, fact_table);
  rewriter.math_policy = policy;
  rewriter.math_target_bundle = loom_target_facts_bundle(target_facts);
  loom_greedy_rewrite_result_t result = {0};
  if (!max_iterations) {
    max_iterations = LOOM_GREEDY_REWRITE_DEFAULT_MAX_ITERATIONS;
  }
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0; i < max_iterations && iree_status_is_ok(status); ++i) {
    const int64_t previous = result.ops_modified;
    status = loom_greedy_rewrite_values(
        &rewriter, loom_func_like_body(function),
        loom_math_legalize_prepare_value, &state, &result);
    state.packet_stores = NULL;
    if (packet_stores && iree_status_is_ok(status)) {
      // All pending substitutions have committed. Legalize the narrower
      // producers in the next sweep, or the original if a read barrier
      // required the planner to preserve the snapshot.
      status = loom_math_partition_stores(&rewriter, packet_stores, &result);
      packet_stores = NULL;
      continue;
    }
    if (result.ops_modified == previous) {
      break;
    }
  }
  loom_rewriter_deinitialize(&rewriter);
  iree_arena_deinitialize(&scratch);
  if (!iree_status_is_ok(status)) {
    loom_pass_value_fact_owner_invalidate(pass->value_facts);
    return status;
  }

  if (result.changed) {
    loom_pass_mark_changed(pass);
  }
  *out_rewritten = result.ops_modified;
  return iree_ok_status();
}

iree_status_t loom_math_legalize_run(loom_pass_t* pass, loom_module_t* module,
                                     loom_func_like_t function) {
  if (!loom_func_like_body(function)) {
    return iree_ok_status();
  }
  bool target_resolved = false;
  const loom_target_facts_t* target_facts = NULL;
  IREE_RETURN_IF_ERROR(loom_target_pass_resolve_function_facts(
      pass, module, function, &target_resolved, &target_facts));
  if (!target_resolved) {
    return iree_ok_status();
  }
  const loom_math_legalize_options_t* options = pass->state;
  int64_t rewritten = 0;
  IREE_RETURN_IF_ERROR(loom_math_legalize_function(
      pass, module, function, target_facts,
      options ? options->max_iterations : 0, &rewritten));
  loom_math_legalize_statistics(pass)->ops_rewritten += rewritten;
  return iree_ok_status();
}
