// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/symmetric_quantization.h"

#include <stdint.h>

#include "loom/ir/module.h"
#include "loom/ir/types.h"
#include "loom/ops/vector/ops.h"
#include "loom/rewrite/rewriter.h"

typedef struct loom_vector_binary32_fields_t {
  loom_value_id_t significand;
  loom_value_id_t exponent;
} loom_vector_binary32_fields_t;

static loom_type_t loom_vector_same_shape_with_element_type(
    loom_type_t type, loom_scalar_type_t element_type) {
  return loom_type_shaped_1d(LOOM_TYPE_VECTOR, element_type,
                             (uint64_t)loom_type_dim_static_size_at(type, 0),
                             0);
}

static iree_status_t loom_vector_build_splati_value(
    loom_builder_t* builder, int64_t value, loom_type_t type,
    loom_location_id_t location, loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_vector_splati_build(builder, value, type, location, &op));
  *out_value = loom_vector_splati_result(op);
  return iree_ok_status();
}

static iree_status_t loom_vector_build_splatf_value(
    loom_builder_t* builder, double value, loom_type_t type,
    loom_location_id_t location, loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_vector_splatf_build(builder, value, type, location, &op));
  *out_value = loom_vector_splatf_result(op);
  return iree_ok_status();
}

static iree_status_t loom_vector_binary32_fields_build(
    loom_builder_t* builder, loom_value_id_t input, loom_type_t float_type,
    loom_type_t integer_type, loom_type_t predicate_type,
    loom_location_id_t location, loom_vector_binary32_fields_t* out_fields) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(builder, input, float_type,
                                                 integer_type, location, &op));
  const loom_value_id_t bits = loom_vector_bitcast_result(op);

  loom_value_id_t exponent_shift = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_build_splati_value(
      builder, 23, integer_type, location, &exponent_shift));
  IREE_RETURN_IF_ERROR(loom_vector_shrui_build(builder, bits, exponent_shift,
                                               integer_type, location, &op));
  const loom_value_id_t field = loom_vector_shrui_result(op);

  loom_value_id_t zero = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_build_splati_value(builder, 0, integer_type,
                                                      location, &zero));
  IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
      builder, LOOM_VECTOR_CMPI_PREDICATE_NE, field, zero, integer_type,
      predicate_type, location, &op));
  const loom_value_id_t normal = loom_vector_cmpi_result(op);

  loom_value_id_t leading_bit = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_build_splati_value(
      builder, 8388608, integer_type, location, &leading_bit));
  IREE_RETURN_IF_ERROR(loom_vector_select_build(
      builder, normal, leading_bit, zero, integer_type, location, &op));
  const loom_value_id_t implicit = loom_vector_select_result(op);

  loom_value_id_t fraction_mask = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_build_splati_value(
      builder, 8388607, integer_type, location, &fraction_mask));
  IREE_RETURN_IF_ERROR(loom_vector_andi_build(builder, bits, fraction_mask,
                                              integer_type, location, &op));
  const loom_value_id_t fraction = loom_vector_andi_result(op);
  IREE_RETURN_IF_ERROR(loom_vector_ori_build(builder, implicit, fraction,
                                             integer_type, location, &op));
  out_fields->significand = loom_vector_ori_result(op);

  loom_value_id_t one = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_vector_build_splati_value(builder, 1, integer_type, location, &one));
  IREE_RETURN_IF_ERROR(loom_vector_maxui_build(builder, field, one,
                                               integer_type, location, &op));
  out_fields->exponent = loom_vector_maxui_result(op);
  return iree_ok_status();
}

static iree_status_t loom_vector_expand_scales(loom_builder_t* builder,
                                               loom_value_id_t scales,
                                               loom_type_t scale_type,
                                               loom_type_t input_type,
                                               loom_location_id_t location,
                                               loom_value_id_t* out_scales) {
  if (loom_type_equal(scale_type, input_type)) {
    *out_scales = scales;
    return iree_ok_status();
  }
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_vector_broadcast_build(builder, scales, input_type, location, &op));
  *out_scales = loom_vector_broadcast_result(op);
  return iree_ok_status();
}

static iree_status_t loom_vector_replace_symmetric_quantize(
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_value_id_t codes, loom_value_id_t scales,
    loom_value_id_t value_checkpoint) {
  const loom_value_id_t replacements[] = {codes, scales};
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      context->rewriter, op, replacements, IREE_ARRAYSIZE(replacements),
      value_checkpoint));
  return loom_rewriter_replace_all_uses_and_erase(
      context->rewriter, op, replacements, IREE_ARRAYSIZE(replacements));
}

iree_status_t loom_vector_symmetric_quantize_direct_rewrite(
    loom_target_legalization_context_t* context, loom_op_t* op) {
  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  const loom_location_id_t location = op->location;

  const loom_value_id_t input = loom_vector_symmetric_quantize_input(op);
  const loom_value_id_t maximum = loom_vector_symmetric_quantize_maximum(op);
  const loom_type_t input_type = loom_module_value_type(context->module, input);
  const loom_type_t scale_type =
      loom_module_value_type(context->module, maximum);
  const loom_type_t codes_type = loom_module_value_type(
      context->module, loom_vector_symmetric_quantize_codes(op));
  const loom_type_t integer_type = loom_vector_same_shape_with_element_type(
      input_type, LOOM_SCALAR_TYPE_I32);
  const loom_type_t predicate_type =
      loom_vector_same_shape_with_element_type(input_type, LOOM_SCALAR_TYPE_I1);
  loom_value_id_t limit = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_build_splatf_value(
      builder, 127.0, scale_type, location, &limit));
  loom_op_t* emitted = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_divf_build(builder, /*instance_flags=*/0,
                                              maximum, limit, scale_type,
                                              location, &emitted));
  const loom_value_id_t scales = loom_vector_divf_result(emitted);

  loom_value_id_t expanded_scales = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_expand_scales(
      builder, scales, scale_type, input_type, location, &expanded_scales));
  loom_value_id_t zero = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_build_splatf_value(builder, 0.0, input_type,
                                                      location, &zero));
  IREE_RETURN_IF_ERROR(loom_vector_divf_build(builder, /*instance_flags=*/0,
                                              input, expanded_scales,
                                              input_type, location, &emitted));
  const loom_value_id_t quotient = loom_vector_divf_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_cmpf_build(
      builder, /*instance_flags=*/0, LOOM_VECTOR_CMPF_PREDICATE_ONE,
      expanded_scales, zero, input_type, predicate_type, location, &emitted));
  const loom_value_id_t nonzero = loom_vector_cmpf_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_select_build(
      builder, nonzero, quotient, zero, input_type, location, &emitted));
  const loom_value_id_t safe_quotient = loom_vector_select_result(emitted);

  // Target legalization runs after semantic math legalization. Spell exact
  // round-to-nearest-away with target-native arithmetic here instead of
  // introducing a late vector.roundf that would escape its owning pass.
  IREE_RETURN_IF_ERROR(loom_vector_fptosi_build(
      builder, safe_quotient, input_type, integer_type, location, &emitted));
  const loom_value_id_t truncated = loom_vector_fptosi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_sitofp_build(
      builder, truncated, integer_type, input_type, location, &emitted));
  const loom_value_id_t truncated_float = loom_vector_sitofp_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_subf_build(builder, /*instance_flags=*/0,
                                              safe_quotient, truncated_float,
                                              input_type, location, &emitted));
  const loom_value_id_t remainder = loom_vector_subf_result(emitted);

  loom_value_id_t half = LOOM_VALUE_ID_INVALID;
  loom_value_id_t negative_half = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_build_splatf_value(builder, 0.5, input_type,
                                                      location, &half));
  IREE_RETURN_IF_ERROR(loom_vector_build_splatf_value(
      builder, -0.5, input_type, location, &negative_half));
  IREE_RETURN_IF_ERROR(loom_vector_cmpf_build(
      builder, /*instance_flags=*/0, LOOM_VECTOR_CMPF_PREDICATE_OGE, remainder,
      half, input_type, predicate_type, location, &emitted));
  const loom_value_id_t rounds_up = loom_vector_cmpf_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_cmpf_build(
      builder, /*instance_flags=*/0, LOOM_VECTOR_CMPF_PREDICATE_OLE, remainder,
      negative_half, input_type, predicate_type, location, &emitted));
  const loom_value_id_t rounds_down = loom_vector_cmpf_result(emitted);

  loom_value_id_t integer_zero = LOOM_VALUE_ID_INVALID;
  loom_value_id_t integer_one = LOOM_VALUE_ID_INVALID;
  loom_value_id_t integer_negative_one = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_build_splati_value(builder, 0, integer_type,
                                                      location, &integer_zero));
  IREE_RETURN_IF_ERROR(loom_vector_build_splati_value(builder, 1, integer_type,
                                                      location, &integer_one));
  IREE_RETURN_IF_ERROR(loom_vector_build_splati_value(
      builder, -1, integer_type, location, &integer_negative_one));
  IREE_RETURN_IF_ERROR(loom_vector_select_build(builder, rounds_up, integer_one,
                                                integer_zero, integer_type,
                                                location, &emitted));
  const loom_value_id_t positive_adjustment =
      loom_vector_select_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_select_build(
      builder, rounds_down, integer_negative_one, positive_adjustment,
      integer_type, location, &emitted));
  const loom_value_id_t adjustment = loom_vector_select_result(emitted);
  IREE_RETURN_IF_ERROR(
      loom_vector_addi_build(builder, /*instance_flags=*/0, truncated,
                             adjustment, integer_type, location, &emitted));
  const loom_value_id_t rounded = loom_vector_addi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_trunci_build(
      builder, rounded, integer_type, codes_type, location, &emitted));
  const loom_value_id_t codes = loom_vector_trunci_result(emitted);

  return loom_vector_replace_symmetric_quantize(context, op, codes, scales,
                                                value_checkpoint);
}

static iree_status_t loom_vector_symmetric_quantize_reference_scale(
    loom_builder_t* builder, loom_value_id_t maximum, loom_type_t scale_type,
    loom_location_id_t location, loom_value_id_t* out_scales) {
  const loom_type_t integer_type = loom_vector_same_shape_with_element_type(
      scale_type, LOOM_SCALAR_TYPE_I32);
  const loom_type_t predicate_type =
      loom_vector_same_shape_with_element_type(scale_type, LOOM_SCALAR_TYPE_I1);
  loom_vector_binary32_fields_t fields = {0};
  IREE_RETURN_IF_ERROR(loom_vector_binary32_fields_build(
      builder, maximum, scale_type, integer_type, predicate_type, location,
      &fields));

  loom_value_id_t one = LOOM_VALUE_ID_INVALID;
  loom_value_id_t fraction_bits = LOOM_VALUE_ID_INVALID;
  loom_value_id_t upper_threshold = LOOM_VALUE_ID_INVALID;
  loom_value_id_t upper_shift = LOOM_VALUE_ID_INVALID;
  loom_value_id_t lower_shift = LOOM_VALUE_ID_INVALID;
  loom_value_id_t rounding_offset = LOOM_VALUE_ID_INVALID;
  loom_value_id_t divisor = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_vector_build_splati_value(builder, 1, integer_type, location, &one));
  IREE_RETURN_IF_ERROR(loom_vector_build_splati_value(
      builder, 23, integer_type, location, &fraction_bits));
  IREE_RETURN_IF_ERROR(loom_vector_build_splati_value(
      builder, 16646144, integer_type, location, &upper_threshold));
  IREE_RETURN_IF_ERROR(loom_vector_build_splati_value(builder, 6, integer_type,
                                                      location, &upper_shift));
  IREE_RETURN_IF_ERROR(loom_vector_build_splati_value(builder, 7, integer_type,
                                                      location, &lower_shift));
  IREE_RETURN_IF_ERROR(loom_vector_build_splati_value(
      builder, 63, integer_type, location, &rounding_offset));
  IREE_RETURN_IF_ERROR(loom_vector_build_splati_value(
      builder, 127, integer_type, location, &divisor));

  loom_op_t* emitted = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
      builder, LOOM_VECTOR_CMPI_PREDICATE_UGE, fields.significand,
      upper_threshold, integer_type, predicate_type, location, &emitted));
  const loom_value_id_t upper = loom_vector_cmpi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_select_build(builder, upper, upper_shift,
                                                lower_shift, integer_type,
                                                location, &emitted));
  const loom_value_id_t normal_shift = loom_vector_select_result(emitted);
  IREE_RETURN_IF_ERROR(
      loom_vector_subi_build(builder, /*instance_flags=*/0, fields.exponent,
                             one, integer_type, location, &emitted));
  const loom_value_id_t exponent_base = loom_vector_subi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_minui_build(
      builder, normal_shift, exponent_base, integer_type, location, &emitted));
  const loom_value_id_t shift = loom_vector_minui_result(emitted);
  IREE_RETURN_IF_ERROR(
      loom_vector_shli_build(builder, /*instance_flags=*/0, fields.significand,
                             shift, integer_type, location, &emitted));
  const loom_value_id_t numerator = loom_vector_shli_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_addi_build(
      builder, /*instance_flags=*/0, numerator, rounding_offset, integer_type,
      location, &emitted));
  const loom_value_id_t nearest = loom_vector_addi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_divui_build(
      builder, nearest, divisor, integer_type, location, &emitted));
  const loom_value_id_t quotient = loom_vector_divui_result(emitted);
  IREE_RETURN_IF_ERROR(
      loom_vector_subi_build(builder, /*instance_flags=*/0, exponent_base,
                             shift, integer_type, location, &emitted));
  const loom_value_id_t new_exponent = loom_vector_subi_result(emitted);
  IREE_RETURN_IF_ERROR(
      loom_vector_shli_build(builder, /*instance_flags=*/0, new_exponent,
                             fraction_bits, integer_type, location, &emitted));
  const loom_value_id_t position = loom_vector_shli_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_addi_build(builder, /*instance_flags=*/0,
                                              quotient, position, integer_type,
                                              location, &emitted));
  const loom_value_id_t scale_bits = loom_vector_addi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(
      builder, scale_bits, integer_type, scale_type, location, &emitted));
  *out_scales = loom_vector_bitcast_result(emitted);
  return iree_ok_status();
}

static iree_status_t loom_vector_symmetric_quantize_reference_codes(
    loom_builder_t* builder, loom_value_id_t input,
    loom_value_id_t expanded_scales, loom_type_t input_type,
    loom_type_t codes_type, loom_location_id_t location,
    loom_value_id_t* out_codes) {
  const loom_type_t integer_type = loom_vector_same_shape_with_element_type(
      input_type, LOOM_SCALAR_TYPE_I32);
  const loom_type_t predicate_type =
      loom_vector_same_shape_with_element_type(input_type, LOOM_SCALAR_TYPE_I1);

  loom_op_t* emitted = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_absf_build(
      builder, /*instance_flags=*/0, input, input_type, location, &emitted));
  const loom_value_id_t magnitude = loom_vector_absf_result(emitted);
  loom_vector_binary32_fields_t input_fields = {0};
  loom_vector_binary32_fields_t scale_fields = {0};
  IREE_RETURN_IF_ERROR(loom_vector_binary32_fields_build(
      builder, magnitude, input_type, integer_type, predicate_type, location,
      &input_fields));
  IREE_RETURN_IF_ERROR(loom_vector_binary32_fields_build(
      builder, expanded_scales, input_type, integer_type, predicate_type,
      location, &scale_fields));

  loom_value_id_t zero = LOOM_VALUE_ID_INVALID;
  loom_value_id_t one = LOOM_VALUE_ID_INVALID;
  loom_value_id_t shift_mask = LOOM_VALUE_ID_INVALID;
  loom_value_id_t shift_bias = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_build_splati_value(builder, 0, integer_type,
                                                      location, &zero));
  IREE_RETURN_IF_ERROR(
      loom_vector_build_splati_value(builder, 1, integer_type, location, &one));
  IREE_RETURN_IF_ERROR(loom_vector_build_splati_value(builder, 31, integer_type,
                                                      location, &shift_mask));
  IREE_RETURN_IF_ERROR(loom_vector_build_splati_value(builder, 8, integer_type,
                                                      location, &shift_bias));

  IREE_RETURN_IF_ERROR(loom_vector_subi_build(
      builder, /*instance_flags=*/0, input_fields.exponent,
      scale_fields.exponent, integer_type, location, &emitted));
  const loom_value_id_t exponent_delta = loom_vector_subi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_addi_build(builder, /*instance_flags=*/0,
                                              exponent_delta, one, integer_type,
                                              location, &emitted));
  const loom_value_id_t shift = loom_vector_addi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
      builder, LOOM_VECTOR_CMPI_PREDICATE_SGE, shift, zero, integer_type,
      predicate_type, location, &emitted));
  const loom_value_id_t at_least_half_binade = loom_vector_cmpi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
      builder, LOOM_VECTOR_CMPI_PREDICATE_NE, scale_fields.significand, zero,
      integer_type, predicate_type, location, &emitted));
  const loom_value_id_t nonzero = loom_vector_cmpi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_andi_build(builder, at_least_half_binade,
                                              nonzero, predicate_type, location,
                                              &emitted));
  const loom_value_id_t live = loom_vector_andi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_andi_build(
      builder, shift, shift_mask, integer_type, location, &emitted));
  const loom_value_id_t amount = loom_vector_andi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_shli_build(
      builder, /*instance_flags=*/0, input_fields.significand, amount,
      integer_type, location, &emitted));
  const loom_value_id_t shifted = loom_vector_shli_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_select_build(
      builder, live, shifted, zero, integer_type, location, &emitted));
  const loom_value_id_t twice = loom_vector_select_result(emitted);
  IREE_RETURN_IF_ERROR(
      loom_vector_maxui_build(builder, scale_fields.significand, one,
                              integer_type, location, &emitted));
  const loom_value_id_t positive_divisor = loom_vector_maxui_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_uitofp_build(
      builder, positive_divisor, integer_type, input_type, location, &emitted));
  const loom_value_id_t denominator = loom_vector_uitofp_result(emitted);
  loom_value_id_t half = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_build_splatf_value(builder, 0.5, input_type,
                                                      location, &half));
  IREE_RETURN_IF_ERROR(loom_vector_divf_build(builder, /*instance_flags=*/0,
                                              half, denominator, input_type,
                                              location, &emitted));
  const loom_value_id_t reciprocal = loom_vector_divf_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_uitofp_build(
      builder, twice, integer_type, input_type, location, &emitted));
  const loom_value_id_t numerator = loom_vector_uitofp_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_mulf_build(builder, /*instance_flags=*/0,
                                              numerator, reciprocal, input_type,
                                              location, &emitted));
  const loom_value_id_t approximate = loom_vector_mulf_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_fptoui_build(
      builder, approximate, input_type, integer_type, location, &emitted));
  const loom_value_id_t lower = loom_vector_fptoui_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_ctlzi_build(builder, lower, integer_type,
                                               location, &emitted));
  const loom_value_id_t leading = loom_vector_ctlzi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_subi_build(builder, /*instance_flags=*/0,
                                              leading, shift_bias, integer_type,
                                              location, &emitted));
  const loom_value_id_t tolerance_shift = loom_vector_subi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_shrui_build(
      builder, scale_fields.significand, tolerance_shift, integer_type,
      location, &emitted));
  const loom_value_id_t allowance = loom_vector_shrui_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_shli_build(builder, /*instance_flags=*/0,
                                              lower, one, integer_type,
                                              location, &emitted));
  const loom_value_id_t doubled = loom_vector_shli_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_ori_build(builder, doubled, one,
                                             integer_type, location, &emitted));
  const loom_value_id_t odd = loom_vector_ori_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_muli_build(
      builder, /*instance_flags=*/0, odd, scale_fields.significand,
      integer_type, location, &emitted));
  const loom_value_id_t boundary = loom_vector_muli_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_subi_build(builder, /*instance_flags=*/0,
                                              boundary, allowance, integer_type,
                                              location, &emitted));
  const loom_value_id_t threshold = loom_vector_subi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
      builder, LOOM_VECTOR_CMPI_PREDICATE_UGE, twice, threshold, integer_type,
      predicate_type, location, &emitted));
  const loom_value_id_t round_up = loom_vector_cmpi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_select_build(
      builder, round_up, one, zero, integer_type, location, &emitted));
  const loom_value_id_t increment = loom_vector_select_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_addi_build(builder, /*instance_flags=*/0,
                                              lower, increment, integer_type,
                                              location, &emitted));
  const loom_value_id_t nearest = loom_vector_addi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_select_build(
      builder, nonzero, nearest, zero, integer_type, location, &emitted));
  const loom_value_id_t code_or_zero = loom_vector_select_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(
      builder, input, input_type, integer_type, location, &emitted));
  const loom_value_id_t signed_bits = loom_vector_bitcast_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
      builder, LOOM_VECTOR_CMPI_PREDICATE_SLT, signed_bits, zero, integer_type,
      predicate_type, location, &emitted));
  const loom_value_id_t negative = loom_vector_cmpi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_negi_build(
      builder, code_or_zero, integer_type, location, &emitted));
  const loom_value_id_t negated = loom_vector_negi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_select_build(builder, negative, negated,
                                                code_or_zero, integer_type,
                                                location, &emitted));
  const loom_value_id_t signed_code = loom_vector_select_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_trunci_build(
      builder, signed_code, integer_type, codes_type, location, &emitted));
  *out_codes = loom_vector_trunci_result(emitted);
  return iree_ok_status();
}

iree_status_t loom_vector_symmetric_quantize_reference_rewrite(
    loom_target_legalization_context_t* context, loom_op_t* op) {
  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  const loom_location_id_t location = op->location;

  const loom_value_id_t input = loom_vector_symmetric_quantize_input(op);
  const loom_value_id_t maximum = loom_vector_symmetric_quantize_maximum(op);
  const loom_type_t input_type = loom_module_value_type(context->module, input);
  const loom_type_t scale_type =
      loom_module_value_type(context->module, maximum);
  const loom_type_t codes_type = loom_module_value_type(
      context->module, loom_vector_symmetric_quantize_codes(op));
  loom_value_id_t scales = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_symmetric_quantize_reference_scale(
      builder, maximum, scale_type, location, &scales));
  loom_value_id_t expanded_scales = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_expand_scales(
      builder, scales, scale_type, input_type, location, &expanded_scales));
  loom_value_id_t codes = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_symmetric_quantize_reference_codes(
      builder, input, expanded_scales, input_type, codes_type, location,
      &codes));
  return loom_vector_replace_symmetric_quantize(context, op, codes, scales,
                                                value_checkpoint);
}
