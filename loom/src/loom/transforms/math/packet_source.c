// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/func/ops.h"
#include "loom/transforms/math/activation.h"
#include "loom/transforms/math/callable.h"
#include "loom/transforms/math/library/elementwise.h"
#include "loom/transforms/math/patterns.h"

// Callable policies select a precision and product for each operation.
// Packet bodies are independent of source rank, length, and permissions.
// Both FP8 formats and F16 have narrow significands and normal F32 ratios.
// BF16 needs the same exponent range as F32 with a narrow significand.
static iree_status_t loom_math_require_packet_function(
    loom_rewriter_t* rewriter, loom_target_math_source_cache_t* functions,
    loom_op_t* op, const loom_math_legalize_recipe_context_t* context,
    loom_symbol_ref_t* out_symbol) {
  const loom_target_math_evaluation_t descriptor = context->decision.evaluation;
  // Fixed-point radians use integer products at full reduction precision.
  // Source formats and floating-point multipliers can share the same body.
  const bool fixed =
      context->decision.recipe == LOOM_TARGET_MATH_RECIPE_FIXED_RADIANS_F32;
  const bool sigmoid = loom_math_is_sigmoid_packet(context->decision.recipe,
                                                   context->query.math_op);
  const loom_target_math_op_t math_op =
      sigmoid ? LOOM_TARGET_MATH_OP_SILUF : context->query.math_op;
  const bool split =
      !fixed && descriptor.product_element_type == LOOM_SCALAR_TYPE_BF16;
  loom_scalar_type_t element =
      fixed ? descriptor.accumulator_element_type : context->query.element_type;
  if (math_op == LOOM_TARGET_MATH_OP_SINHF ||
      math_op == LOOM_TARGET_MATH_OP_COSHF) {
    // All sources use the full exponent range. Only split products have
    // a shorter narrow-significand variant. Key and build the same body
    // regardless of which source type first requested it.
    element = split && element != LOOM_SCALAR_TYPE_F32 ? LOOM_SCALAR_TYPE_BF16
                                                       : LOOM_SCALAR_TYPE_F32;
  } else if ((context->decision.recipe == LOOM_TARGET_MATH_RECIPE_ERF ||
              context->decision.recipe ==
                  LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_ACTIVATION ||
              context->decision.recipe ==
                  LOOM_TARGET_MATH_RECIPE_RANGE_REDUCED_HYPERBOLIC ||
              context->decision.recipe ==
                  LOOM_TARGET_MATH_RECIPE_SCALED_ERFC) &&
             element != LOOM_SCALAR_TYPE_F32) {
    // These recipes use the full exponent range with a shorter polynomial
    // for every narrow destination. Only callers round to their own format.
    element = LOOM_SCALAR_TYPE_BF16;
  }
  // Domain zero holds scalar adapters, 1..3 native products and 4..6 split
  // products. Each domain holds (operation, physical width) keys.
  const uint8_t precision = element == LOOM_SCALAR_TYPE_F32    ? 2
                            : element == LOOM_SCALAR_TYPE_BF16 ? 1
                                                               : 0;
  const uint8_t domain = 1 + 3 * split + precision;
  static_assert(LOOM_TARGET_MATH_OP_COUNT <= 256, "24-bit packet ordinal");
  const uint32_t key = ((uint32_t)math_op << 16) | descriptor.packet_lane_count;
  uint32_t symbol_id;
  if (loom_ordinal_map_lookup(&functions->vectors, domain, key, &symbol_id)) {
    *out_symbol = (loom_symbol_ref_t){.module_id = 0, .symbol_id = symbol_id};
    return iree_ok_status();
  }

  const loom_type_t type =
      loom_type_shaped_1d(LOOM_TYPE_VECTOR, descriptor.accumulator_element_type,
                          descriptor.packet_lane_count, 0);
  loom_region_t* body;
  const uint16_t arity = sigmoid ? 2 : op->operand_count;
  IREE_RETURN_IF_ERROR(loom_math_begin_private_function(
      rewriter->module, functions, type, LOOM_CALLABLE_EFFECT_CONTRACT_PURE,
      arity, op->location, &rewriter->builder, out_symbol, &body));
  loom_value_id_t inputs[2];
  for (uint16_t i = 0; i < arity; ++i) {
    inputs[i] = loom_region_entry_arg_id(body, i);
  }
  loom_math_evaluation_t evaluation;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_initialize(
      rewriter, op, inputs, type, 0, &context->decision, NULL, &evaluation));
  // Only the caller converts representations. The selected precision
  // determines the polynomial and exponent range inside the shared body.
  evaluation.source_result_type =
      loom_math_evaluation_type_with_element(type, element);
  if (sigmoid) {
    // The authored op is unary. The caller supplies the second input
    // so every scale and formula can use the same binary packet.
    evaluation.secondary_input = loom_math_evaluation_value_from_id(inputs[1]);
  }
  loom_math_evaluation_value_t value;
  IREE_RETURN_IF_ERROR(loom_math_legalize_build_evaluated_recipe(
      context, op, rewriter, &evaluation, &value));
  loom_op_t* terminator;
  IREE_RETURN_IF_ERROR(loom_func_return_build(
      &rewriter->builder, &value.accumulator, 1, op->location, &terminator));
  return loom_ordinal_map_insert(&functions->vectors, domain, key,
                                 out_symbol->symbol_id);
}

iree_status_t loom_math_materialize_packet(
    loom_pass_t* pass, loom_rewriter_t* rewriter,
    loom_target_math_source_cache_t* functions, loom_op_t* op,
    const loom_target_math_source_binding_t* binding,
    iree_const_byte_span_t bytecode) {
  loom_math_legalize_recipe_context_t context = {.pass = pass,
                                                 .module = rewriter->module,
                                                 .query = binding->query,
                                                 .decision = binding->decision};
  IREE_RETURN_IF_ERROR(loom_math_require_packet_function(
      rewriter, functions, op, &context, &context.packet_function));

  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value;
  IREE_RETURN_IF_ERROR(loom_math_legalize_evaluate_shaped(
      &context, op, rewriter, binding->lane_count,
      binding->decision.evaluation.packet_lane_count, false, &value));
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &value, 1, checkpoint));
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, &value, 1);
}
