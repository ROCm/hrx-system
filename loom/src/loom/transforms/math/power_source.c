// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/power_source.h"

#include <math.h>

#include "iree/math/logarithm.h"
#include "loom/ir/float_facts.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/transforms/math/elementwise_program.h"
#include "loom/transforms/math/exponential.h"
#include "loom/transforms/math/library/elementwise.h"
#include "loom/transforms/math/logarithm.h"

static const uint8_t kDivF32[] = {
#include "loom/transforms/math/library/div_f32.inl"
};

static const uint8_t kSqrtF32[] = {
#include "loom/transforms/math/library/sqrt_f32.inl"
};

static const uint8_t kAddF32[] = {
#include "loom/transforms/math/library/add_f32.inl"
};

// The tile's native call boundary owns exactly one copy of each software
// operation. Preserve it through inlining, even for a one-operation source
// body: a correctly rounded product expands during target lowering.
static iree_status_t loom_math_begin_scalar_function(
    loom_module_t* module, loom_target_math_source_cache_t* functions,
    uint16_t argument_count, loom_location_id_t location,
    loom_builder_t* builder, loom_symbol_ref_t* out_symbol,
    loom_region_t** out_body) {
  IREE_RETURN_IF_ERROR(
      loom_math_source_new_symbol(module, functions, out_symbol));
  loom_builder_restore(builder,
                       (loom_builder_ip_t){.block = loom_module_block(module)});
  const loom_type_t type = loom_type_scalar(LOOM_SCALAR_TYPE_F32);
  const loom_type_t types[] = {type, type, type};
  loom_op_t* function = NULL;
  IREE_RETURN_IF_ERROR(loom_func_def_build(
      builder,
      LOOM_FUNC_DEF_BUILD_FLAG_HAS_EFFECT_CONTRACT |
          LOOM_FUNC_DEF_BUILD_FLAG_HAS_INLINE_POLICY,
      0, 0, 0, 0, LOOM_CALLABLE_EFFECT_CONTRACT_READONLY, 0,
      LOOM_INLINE_POLICY_NOINLINE, loom_symbol_ref_null(), loom_attr_absent(),
      0, loom_named_attr_slice_empty(), LOOM_STRING_ID_INVALID,
      loom_named_attr_slice_empty(), *out_symbol, types, argument_count,
      iree_const_byte_span_empty(), &type, 1, NULL, 0,
      (loom_parameterized_attr_array_t){0}, NULL, 0, location, &function));
  *out_body = loom_func_def_body(function);
  loom_builder_enter_region(builder, function, *out_body);
  return iree_ok_status();
}

static iree_status_t loom_math_publish_product(
    loom_module_t* module, loom_target_math_source_cache_t* functions,
    bool fused, loom_location_id_t location, loom_builder_t* builder,
    loom_symbol_ref_t* out_symbol) {
  loom_region_t* body = NULL;
  IREE_RETURN_IF_ERROR(loom_math_begin_scalar_function(
      module, functions, fused ? 3 : 2, location, builder, out_symbol, &body));
  const loom_type_t type = loom_type_scalar(LOOM_SCALAR_TYPE_F32);
  const loom_value_id_t lhs = loom_region_entry_arg_id(body, 0);
  const loom_value_id_t rhs = loom_region_entry_arg_id(body, 1);
  loom_op_t* product = NULL;
  if (fused) {
    IREE_RETURN_IF_ERROR(loom_scalar_fmaf_build(
        builder, 0, lhs, rhs, loom_region_entry_arg_id(body, 2), type, location,
        &product));
  } else {
    IREE_RETURN_IF_ERROR(
        loom_scalar_mulf_build(builder, 0, lhs, rhs, type, location, &product));
  }
  loom_op_t* terminator = NULL;
  return loom_func_return_build(builder, loom_op_results(product), 1, location,
                                &terminator);
}

static loom_math_scalar_arithmetic_t loom_math_power_arithmetic(
    const loom_target_math_source_cache_t* functions) {
  return (loom_math_scalar_arithmetic_t){
      .add = functions->scalars[LOOM_TARGET_MATH_SOURCE_ADD_F32],
      .multiply = functions->scalars[LOOM_TARGET_MATH_SOURCE_MULTIPLY_F32],
      .fused_multiply_add = functions->scalars[LOOM_TARGET_MATH_SOURCE_FMA_F32],
  };
}

typedef struct loom_math_power_call_t {
  // Shared definitions of the module receiving this call.
  loom_target_math_source_cache_t* functions;
  // Absolute binary32 base, if all input lanes have the same known value.
  const double* known_magnitude;
  // Static number of lanes sharing the scalar implementation.
  uint16_t lane_count;
} loom_math_power_call_t;

static iree_status_t loom_math_call_exponential_product(
    loom_math_evaluation_t* evaluation, const loom_math_power_call_t* call,
    loom_math_expansion_t logarithm, loom_math_evaluation_value_t* out) {
  const loom_value_id_t operands[] = {evaluation->secondary_input.accumulator,
                                      logarithm.high.accumulator,
                                      logarithm.low.accumulator};
  loom_value_id_t result;
  IREE_RETURN_IF_ERROR(loom_math_apply_elementwise(
      evaluation->rewriter->module, call->functions,
      &evaluation->rewriter->builder,
      LOOM_TARGET_MATH_SOURCE_EXPONENTIAL_PRODUCT_F32, operands,
      IREE_ARRAYSIZE(operands), evaluation->value_type, call->lane_count, 0,
      evaluation->location, evaluation->rewriter->arena, &result));
  *out = loom_math_evaluation_value_from_id(result);
  return iree_ok_status();
}

// All finite magnitudes share exp2(y * log2(|x|)). A known |x| supplies
// the high and low words of its logarithm directly to the exponential.
static iree_status_t loom_math_publish_power_part(
    loom_rewriter_t* rewriter, loom_target_math_source_cache_t* functions,
    loom_target_math_source_id_t definition, loom_location_id_t location) {
  const bool exponential =
      definition == LOOM_TARGET_MATH_SOURCE_EXPONENTIAL_PRODUCT_F32;
  loom_region_t* body = NULL;
  IREE_RETURN_IF_ERROR(loom_math_begin_scalar_function(
      rewriter->module, functions, exponential ? 3 : 2, location,
      &rewriter->builder, &functions->scalars[definition], &body));
  const loom_math_scalar_arithmetic_t arithmetic =
      loom_math_power_arithmetic(functions);
  loom_math_evaluation_t evaluation;
  loom_math_evaluation_initialize_scalar_function(
      rewriter, loom_type_scalar(LOOM_SCALAR_TYPE_F32),
      loom_region_entry_arg_id(body, 0), loom_region_entry_arg_id(body, 1),
      &arithmetic, location, &evaluation);
  loom_math_expansion_t logarithm;
  loom_math_evaluation_value_t value;
  if (exponential) {
    logarithm.high = evaluation.secondary_input;
    logarithm.low =
        loom_math_evaluation_value_from_id(loom_region_entry_arg_id(body, 2));
    IREE_RETURN_IF_ERROR(loom_math_build_exponential_product(
        &evaluation, evaluation.input, logarithm, true, INFINITY, &value));
  } else {
    IREE_RETURN_IF_ERROR(loom_math_build_extended_log2(
        &evaluation, evaluation.input, true, &logarithm));
    const loom_math_power_call_t call = {.functions = functions,
                                         .lane_count = 1};
    IREE_RETURN_IF_ERROR(loom_math_call_exponential_product(&evaluation, &call,
                                                            logarithm, &value));
  }
  loom_op_t* terminator = NULL;
  return loom_func_return_build(&rewriter->builder, &value.accumulator, 1,
                                location, &terminator);
}

static iree_status_t loom_math_require_power_part(
    loom_module_t* module, loom_target_math_source_cache_t* functions,
    loom_target_math_source_id_t definition, loom_location_id_t location,
    iree_arena_allocator_t* arena) {
  if (loom_symbol_ref_is_valid(functions->scalars[definition])) {
    return iree_ok_status();
  }
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, arena);
  iree_status_t status = iree_ok_status();
  if (!loom_symbol_ref_is_valid(
          functions
              ->scalars[LOOM_TARGET_MATH_SOURCE_EXPONENTIAL_PRODUCT_F32])) {
    status = loom_math_source_clone_scalar(
        module, functions, iree_make_const_byte_span(kAddF32, sizeof(kAddF32)),
        location, arena, &functions->scalars[LOOM_TARGET_MATH_SOURCE_ADD_F32]);
    if (iree_status_is_ok(status)) {
      status = loom_math_publish_product(
          module, functions, false, location, &rewriter.builder,
          &functions->scalars[LOOM_TARGET_MATH_SOURCE_MULTIPLY_F32]);
    }
    if (iree_status_is_ok(status)) {
      status = loom_math_publish_product(
          module, functions, true, location, &rewriter.builder,
          &functions->scalars[LOOM_TARGET_MATH_SOURCE_FMA_F32]);
    }
    if (iree_status_is_ok(status)) {
      status = loom_math_publish_power_part(
          &rewriter, functions, LOOM_TARGET_MATH_SOURCE_EXPONENTIAL_PRODUCT_F32,
          location);
    }
  }
  if (iree_status_is_ok(status) &&
      definition == LOOM_TARGET_MATH_SOURCE_FINITE_POWER_F32) {
    status = loom_math_publish_power_part(&rewriter, functions, definition,
                                          location);
  }
  loom_rewriter_deinitialize(&rewriter);
  return status;
}

static iree_status_t loom_math_power_magnitude(
    void* user_data, loom_math_evaluation_t* evaluation,
    loom_math_evaluation_value_t magnitude, loom_math_evaluation_value_t* out) {
  const loom_math_power_call_t* call = user_data;
  loom_rewriter_t* rewriter = evaluation->rewriter;
  // The signed-power domain selects zero, infinity, and NaN separately.
  // Unit magnitude to any finite exponent is exactly one.
  if (call->known_magnitude &&
      (*call->known_magnitude == 0.0 || *call->known_magnitude == 1.0 ||
       !isfinite(*call->known_magnitude))) {
    return loom_math_evaluation_build_constant(evaluation, 1.0, out);
  }
  IREE_RETURN_IF_ERROR(loom_math_require_power_part(
      rewriter->module, call->functions,
      call->known_magnitude ? LOOM_TARGET_MATH_SOURCE_EXPONENTIAL_PRODUCT_F32
                            : LOOM_TARGET_MATH_SOURCE_FINITE_POWER_F32,
      evaluation->location, rewriter->arena));
  if (call->known_magnitude) {
    const double log2_value = iree_math_log2_f64(*call->known_magnitude);
    const float high = (float)log2_value;
    loom_math_expansion_t logarithm;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, high, &logarithm.high));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
        evaluation, (float)(log2_value - high), &logarithm.low));
    return loom_math_call_exponential_product(evaluation, call, logarithm, out);
  }

  const loom_value_id_t operands[] = {magnitude.accumulator,
                                      evaluation->secondary_input.accumulator};
  loom_value_id_t result;
  IREE_RETURN_IF_ERROR(loom_math_apply_elementwise(
      rewriter->module, call->functions, &rewriter->builder,
      LOOM_TARGET_MATH_SOURCE_FINITE_POWER_F32, operands,
      IREE_ARRAYSIZE(operands), evaluation->value_type, call->lane_count, 0,
      evaluation->location, rewriter->arena, &result));
  *out = loom_math_evaluation_value_from_id(result);
  return iree_ok_status();
}

static iree_status_t loom_math_publish_power(
    loom_module_t* module, loom_target_math_source_cache_t* functions,
    iree_const_byte_span_t bytecode, loom_location_id_t location,
    iree_arena_allocator_t* arena, loom_symbol_ref_t* out_scalar) {
  IREE_RETURN_IF_ERROR(loom_math_require_power_part(
      module, functions, LOOM_TARGET_MATH_SOURCE_EXPONENTIAL_PRODUCT_F32,
      location, arena));
  const loom_math_scalar_arithmetic_t arithmetic =
      loom_math_power_arithmetic(functions);
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, arena);
  loom_region_t* body = NULL;
  iree_status_t status = loom_math_begin_scalar_function(
      module, functions, 2, location, &rewriter.builder, out_scalar, &body);
  if (iree_status_is_ok(status)) {
    loom_math_evaluation_t evaluation;
    loom_math_evaluation_initialize_scalar_function(
        &rewriter, loom_type_scalar(LOOM_SCALAR_TYPE_F32),
        loom_region_entry_arg_id(body, 0), loom_region_entry_arg_id(body, 1),
        &arithmetic, location, &evaluation);
    loom_math_power_call_t call = {.functions = functions, .lane_count = 1};
    loom_math_evaluation_value_t value;
    status = loom_math_build_power(&evaluation, loom_value_facts_unknown(),
                                   loom_value_facts_unknown(), false,
                                   loom_math_power_magnitude, &call, &value);
    if (iree_status_is_ok(status)) {
      loom_op_t* terminator = NULL;
      status = loom_func_return_build(&rewriter.builder, &value.accumulator, 1,
                                      location, &terminator);
    }
  }
  loom_rewriter_deinitialize(&rewriter);
  return status;
}

static iree_status_t loom_math_materialize_power(
    loom_pass_t* pass, loom_rewriter_t* rewriter,
    loom_target_math_source_cache_t* functions, loom_op_t* op,
    loom_target_math_source_id_t definition, iree_const_byte_span_t bytecode,
    uint16_t projection) {
  const loom_value_id_t* operands = loom_op_const_operands(op);
  const loom_type_t type =
      loom_module_value_type(rewriter->module, operands[0]);
  const loom_value_facts_t base =
      loom_rewriter_float_element_facts(rewriter, operands[0], type);
  const loom_value_facts_t exponent =
      loom_rewriter_float_element_facts(rewriter, operands[1], type);
  double base_value = 0.0;
  const bool known_base =
      loom_value_facts_as_exact_float(LOOM_SCALAR_TYPE_F32, base, &base_value);
  const uint8_t permissions =
      op->instance_flags & LOOM_TARGET_MATH_FASTMATH_FLAG_FAST;
  // Only numeric facts that simplify the signed-power domain justify emitting
  // it at the call site. Loaded operands can also carry distribution facts.
  const bool specialize_domain =
      known_base || loom_value_facts_is_positive(base) ||
      loom_value_facts_float_sign_clear(base) ||
      loom_value_facts_is_finite(base) ||
      loom_value_facts_is_finite(exponent) ||
      loom_value_facts_float_integral_when_finite(exponent) ||
      (loom_value_facts_is_not_nan(base) &&
       loom_value_facts_is_not_nan(exponent)) ||
      (permissions & LOOM_TARGET_MATH_FASTMATH_FLAG_NNAN);
  uint64_t lane_count = 1;
  if (!specialize_domain ||
      (loom_type_is_vector(type) &&
       (!loom_type_static_element_count(type, &lane_count) || !lane_count ||
        lane_count > UINT16_MAX))) {
    return loom_math_materialize_elementwise(pass, rewriter, functions, op,
                                             definition, bytecode, projection,
                                             loom_math_publish_power);
  }
  const loom_target_math_query_t query = {
      .fastmath_flags = permissions,
      .lane_domain = loom_type_is_vector(type)
                         ? LOOM_TARGET_MATH_LANE_DOMAIN_VECTOR
                         : LOOM_TARGET_MATH_LANE_DOMAIN_SCALAR,
  };
  const loom_target_math_policy_decision_t decision = {0};
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_builder_set_before(&rewriter->builder, op);
  loom_math_evaluation_t evaluation;
  loom_vector_fragment_fact_t matrix_storage;
  const loom_vector_fragment_fact_t* matrix = loom_math_evaluation_query_matrix(
      rewriter, query.lane_domain, op, &matrix_storage);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_initialize(
      rewriter->module, &query, &decision, matrix, op, rewriter, &evaluation));
  const double magnitude = fabs(base_value);
  loom_math_power_call_t call = {
      .functions = functions,
      .known_magnitude = known_base ? &magnitude : NULL,
      .lane_count = (uint16_t)lane_count};
  loom_math_evaluation_value_t value;
  IREE_RETURN_IF_ERROR(loom_math_build_power(&evaluation, base, exponent, false,
                                             loom_math_power_magnitude, &call,
                                             &value));
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &value.accumulator, 1, checkpoint));
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op,
                                                  &value.accumulator, 1);
}

const loom_target_math_source_function_t
    loom_math_callable_power_library[LOOM_TARGET_MATH_SOURCE_POLICY_COUNT] = {
        [LOOM_TARGET_MATH_SOURCE_DIV_F32] =
            {.bytecode = {kDivF32, sizeof(kDivF32)},
             .materialize = loom_math_materialize_embedded},
        [LOOM_TARGET_MATH_SOURCE_SQRT_F32] =
            {.bytecode = {kSqrtF32, sizeof(kSqrtF32)},
             .materialize = loom_math_materialize_embedded},
        [LOOM_TARGET_MATH_SOURCE_POWER_F32] = {.materialize =
                                                   loom_math_materialize_power},
};
