// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/float8_legalization.h"

#include "loom/ops/vector/ops.h"
#include "loom/util/fact_table.h"
#include "loom/util/numeric_format.h"

// Each intermediate has the authored shape. Packet selection remains with the
// target, including vector casts that process multiple lanes per instruction.
static loom_type_t loom_float8_retype(loom_type_t type,
                                      loom_scalar_type_t element) {
  type.header = loom_type_make_header(
      LOOM_TYPE_VECTOR, element, loom_type_rank(type), loom_type_flags(type));
  return type;
}

// Dense BF8 also names the E5M2 carrier. Only IEEE E4M3 and the
// unsigned-zero formats change the interpretation of their carrier bits.
static bool loom_float8_matches_carrier(
    const loom_numeric_format_info_t* format) {
  return format->format != LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E4M3 &&
         !iree_any_bit_set(format->flags,
                           LOOM_NUMERIC_FORMAT_FLAG_UNSIGNED_ZERO);
}

#define LOOM_FP8_VALUE(name, kind, ...)                                        \
  loom_op_t* name##_op;                                                        \
  IREE_RETURN_IF_ERROR(                                                        \
      loom_vector_##kind##_build(builder, __VA_ARGS__, location, &name##_op)); \
  const loom_value_id_t name = loom_vector_##kind##_result(name##_op)

iree_status_t loom_vector_decode_float8(
    loom_builder_t* builder, loom_location_id_t location,
    const loom_numeric_format_info_t* format, loom_value_id_t input,
    loom_type_t carrier, loom_type_t result, loom_value_id_t* out_value) {
  if (loom_float8_matches_carrier(format)) {
    LOOM_FP8_VALUE(value, extf, 0, input, carrier, result);
    *out_value = value;
    return iree_ok_status();
  }

  loom_numeric_float_encoding_t wide;
  loom_numeric_float_encoding(loom_type_element_type(result), &wide);
  const loom_type_t bits = loom_float8_retype(result, wide.integer_type);
  const loom_type_t byte = loom_float8_retype(carrier, LOOM_SCALAR_TYPE_I8);
  const loom_type_t mask = loom_float8_retype(carrier, LOOM_SCALAR_TYPE_I1);
  LOOM_FP8_VALUE(raw, bitcast, input, carrier, byte);
  LOOM_FP8_VALUE(magnitude_mask, splati, 0x7F, byte);
  LOOM_FP8_VALUE(magnitude, andi, raw, magnitude_mask, byte);
  LOOM_FP8_VALUE(nan, splati, wide.special_magnitude | wide.quiet_nan_bit,
                 bits);

  loom_value_id_t decoded;
  if (format->format == LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E4M3) {
    // IEEE E4M3 reserves the top exponent. Its FN carrier agrees below
    // 0x78 and gives us the sign of infinity at 0x78 and 0xF8.
    LOOM_FP8_VALUE(value, extf, 0, input, carrier, result);
    LOOM_FP8_VALUE(original, bitcast, value, result, bits);
    LOOM_FP8_VALUE(limit, splati, 0x78, byte);
    LOOM_FP8_VALUE(special, cmpi, LOOM_VECTOR_CMPI_PREDICATE_UGE, magnitude,
                   limit, byte, mask);
    LOOM_FP8_VALUE(infinite, cmpi, LOOM_VECTOR_CMPI_PREDICATE_EQ, magnitude,
                   limit, byte, mask);
    LOOM_FP8_VALUE(infinity, splati, wide.special_magnitude, bits);
    LOOM_FP8_VALUE(sign_mask, splati, ~(int64_t)wide.magnitude_mask, bits);
    LOOM_FP8_VALUE(sign, andi, original, sign_mask, bits);
    LOOM_FP8_VALUE(signed_infinity, ori, sign, infinity, bits);
    LOOM_FP8_VALUE(exception, select, infinite, signed_infinity, nan, bits);
    LOOM_FP8_VALUE(ieee, select, special, exception, original, bits);
    decoded = ieee;
  } else {
    // FNUZ adds one to the exponent bias. Subtract one binade in byte
    // space for exponent >= 2, making even the top binade finite. For
    // exponents 0 and 1, halve after widening to retain every low bit.
    const int64_t unit = INT64_C(1) << format->mantissa_bit_count;
    LOOM_FP8_VALUE(bias, splati, unit, byte);
    LOOM_FP8_VALUE(limit, splati, 2 * unit, byte);
    LOOM_FP8_VALUE(large, cmpi, LOOM_VECTOR_CMPI_PREDICATE_UGE, magnitude,
                   limit, byte, mask);
    LOOM_FP8_VALUE(rebiased, subi, 0, raw, bias, byte);
    LOOM_FP8_VALUE(adjusted, select, large, rebiased, raw, byte);
    LOOM_FP8_VALUE(payload, bitcast, adjusted, byte, carrier);
    LOOM_FP8_VALUE(value, extf, 0, payload, carrier, result);
    LOOM_FP8_VALUE(original, bitcast, value, result, bits);
    LOOM_FP8_VALUE(wide_mask, splati, wide.magnitude_mask, bits);
    LOOM_FP8_VALUE(absolute, andi, original, wide_mask, bits);
    loom_value_id_t decrement;
    if (format->direct_scalar_type == LOOM_SCALAR_TYPE_F8E5M2 &&
        loom_type_element_type(result) == LOOM_SCALAR_TYPE_F16) {
      // F16 has the E5M2 bias. Here the wide magnitude is an even
      // multiple of the smallest subnormal, including across exponent 1.
      LOOM_FP8_VALUE(shift, splati, 1, bits);
      LOOM_FP8_VALUE(half, shrui, absolute, shift, bits);
      decrement = half;
    } else {
      LOOM_FP8_VALUE(step, splati, INT64_C(1) << wide.mantissa_bit_count, bits);
      LOOM_FP8_VALUE(nonzero_step, minui, absolute, step, bits);
      decrement = nonzero_step;
    }
    LOOM_FP8_VALUE(smaller, subi, 0, original, decrement, bits);
    LOOM_FP8_VALUE(finite, select, large, original, smaller, bits);
    LOOM_FP8_VALUE(nan_code, splati, INT8_MIN, byte);
    LOOM_FP8_VALUE(is_nan, cmpi, LOOM_VECTOR_CMPI_PREDICATE_EQ, raw, nan_code,
                   byte, mask);
    LOOM_FP8_VALUE(fnuz, select, is_nan, nan, finite, bits);
    decoded = fnuz;
  }
  LOOM_FP8_VALUE(output, bitcast, decoded, bits, result);
  *out_value = output;
  return iree_ok_status();
}

static iree_status_t loom_float8_encode(
    loom_builder_t* builder, loom_location_id_t location,
    const loom_numeric_format_info_t* format, loom_value_id_t input,
    loom_type_t source, loom_type_t carrier, loom_value_id_t* out_value) {
  if (loom_float8_matches_carrier(format)) {
    LOOM_FP8_VALUE(value, fptrunc, 0, input, source, carrier);
    *out_value = value;
    return iree_ok_status();
  }

  const loom_type_t byte = loom_float8_retype(carrier, LOOM_SCALAR_TYPE_I8);
  const loom_type_t mask = loom_float8_retype(carrier, LOOM_SCALAR_TYPE_I1);
  LOOM_FP8_VALUE(magnitude_mask, splati, 0x7F, byte);
  loom_value_id_t encoded;
  if (format->format == LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E4M3) {
    // Nearest-even rounding agrees up to the overflow midpoint. Codes
    // 0x78..0x7E then map to infinity, while 0x7F remains a signed NaN.
    LOOM_FP8_VALUE(value, fptrunc, 0, input, source, carrier);
    LOOM_FP8_VALUE(raw, bitcast, value, carrier, byte);
    LOOM_FP8_VALUE(magnitude, andi, raw, magnitude_mask, byte);
    LOOM_FP8_VALUE(limit, splati, 0x78, byte);
    LOOM_FP8_VALUE(offset, subi, 0, magnitude, limit, byte);
    LOOM_FP8_VALUE(range, splati, 0x7F - 0x78, byte);
    LOOM_FP8_VALUE(overflow, cmpi, LOOM_VECTOR_CMPI_PREDICATE_ULT, offset,
                   range, byte, mask);
    LOOM_FP8_VALUE(exponent_mask, splati, -8, byte);
    LOOM_FP8_VALUE(infinity, andi, raw, exponent_mask, byte);
    LOOM_FP8_VALUE(ieee, select, overflow, infinity, raw, byte);
    encoded = ieee;
  } else {
    // Below one, double before rounding to retain the smaller FNUZ
    // subnormals. Above it, adjust the rounded byte: doubling first would
    // lose the top finite values to saturation in the carrier.
    loom_numeric_float_encoding_t wide;
    loom_numeric_float_encoding(loom_type_element_type(source), &wide);
    const loom_type_t bits = loom_float8_retype(source, wide.integer_type);
    LOOM_FP8_VALUE(original, bitcast, input, source, bits);
    LOOM_FP8_VALUE(wide_mask, splati, wide.magnitude_mask, bits);
    LOOM_FP8_VALUE(absolute, andi, original, wide_mask, bits);
    LOOM_FP8_VALUE(one, splati, wide.one_magnitude, bits);
    LOOM_FP8_VALUE(large, cmpi, LOOM_VECTOR_CMPI_PREDICATE_UGE, absolute, one,
                   bits, mask);
    LOOM_FP8_VALUE(step, splati, INT64_C(1) << wide.mantissa_bit_count, bits);
    loom_value_id_t increment = step;
    if (format->direct_scalar_type == LOOM_SCALAR_TYPE_F8E5M2 &&
        loom_type_element_type(source) == LOOM_SCALAR_TYPE_F16) {
      // Only E5M2FNUZ can round an F16 subnormal to a nonzero code.
      LOOM_FP8_VALUE(bounded, minui, absolute, step, bits);
      increment = bounded;
    }
    LOOM_FP8_VALUE(doubled, addi, 0, original, increment, bits);
    LOOM_FP8_VALUE(adjusted, select, large, original, doubled, bits);
    LOOM_FP8_VALUE(value, bitcast, adjusted, bits, source);
    LOOM_FP8_VALUE(rounded, fptrunc, 0, value, source, carrier);
    LOOM_FP8_VALUE(raw, bitcast, rounded, carrier, byte);
    LOOM_FP8_VALUE(magnitude, andi, raw, magnitude_mask, byte);
    LOOM_FP8_VALUE(sign, xori, raw, magnitude, byte);
    const int64_t unit = INT64_C(1) << format->mantissa_bit_count;
    LOOM_FP8_VALUE(bias, splati, unit, byte);
    LOOM_FP8_VALUE(limit, splati, 0x7F - unit, byte);
    LOOM_FP8_VALUE(clamped, minui, magnitude, limit, byte);
    LOOM_FP8_VALUE(rebiased, addi, 0, clamped, bias, byte);
    LOOM_FP8_VALUE(upper, ori, rebiased, sign, byte);

    // The negative-zero code is the sole NaN. Both rounded zeros store
    // zero, and any NaN produced by the carrier stores 0x80.
    LOOM_FP8_VALUE(nan_code, splati, INT8_MIN, byte);
    LOOM_FP8_VALUE(negative_zero, cmpi, LOOM_VECTOR_CMPI_PREDICATE_EQ, raw,
                   nan_code, byte, mask);
    LOOM_FP8_VALUE(zero, splati, 0, byte);
    LOOM_FP8_VALUE(lower, select, negative_zero, zero, raw, byte);
    LOOM_FP8_VALUE(finite, select, large, upper, lower, byte);
    LOOM_FP8_VALUE(
        non_nan, splati,
        format->direct_scalar_type == LOOM_SCALAR_TYPE_F8E5M2 ? 0x7C : 0x7E,
        byte);
    LOOM_FP8_VALUE(is_nan, cmpi, LOOM_VECTOR_CMPI_PREDICATE_UGT, magnitude,
                   non_nan, byte, mask);
    LOOM_FP8_VALUE(fnuz, select, is_nan, nan_code, finite, byte);
    encoded = fnuz;
  }
  LOOM_FP8_VALUE(output, bitcast, encoded, byte, carrier);
  *out_value = output;
  return iree_ok_status();
}

#undef LOOM_FP8_VALUE

iree_status_t loom_vector_legalize_float8(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
  };
  const bool decode = entry->root_kind == LOOM_OP_VECTOR_DECODE;
  if (op->operand_count != 2) {
    return iree_ok_status();
  }

  const loom_value_id_t input = loom_op_operands(op)[0];
  const loom_type_t source = loom_module_value_type(context->module, input);
  const loom_type_t result =
      loom_module_value_type(context->module, loom_op_results(op)[0]);
  const loom_scalar_type_set_t result_types =
      decode ? LOOM_SCALAR_TYPE_SET_16BIT_FLOAT | LOOM_SCALAR_TYPE_SET_F32
             : LOOM_SCALAR_TYPE_SET_8BIT_FLOAT;
  uint64_t lane_count;
  if (!loom_scalar_type_set_contains(result_types,
                                     loom_type_element_type(result)) ||
      !loom_type_shape_equals(source, result) ||
      !loom_type_static_element_count(source, &lane_count)) {
    return iree_ok_status();
  }

  loom_rewriter_t* rewriter = context->rewriter;
  loom_value_fact_encoding_summary_t summary;
  if (!loom_value_facts_query_encoding_summary(
          &context->fact_table->context,
          loom_rewriter_value_facts(rewriter, loom_op_operands(op)[1]),
          &summary)) {
    return iree_ok_status();
  }
  const loom_value_fact_encoded_operand_schema_t* schema =
      &summary.storage_schema.encoded_operand;
  const loom_numeric_format_info_t* format;
  if (schema->payload_packing != LOOM_VALUE_FACT_PAYLOAD_PACKING_DENSE_LANES ||
      schema->payload_element_count != lane_count ||
      schema->affine_policy != LOOM_VALUE_FACT_AFFINE_POLICY_NONE ||
      schema->codebook_policy != LOOM_VALUE_FACT_CODEBOOK_POLICY_NONE ||
      schema->sparsity_policy != LOOM_VALUE_FACT_SPARSITY_POLICY_NONE ||
      loom_value_fact_encoded_operand_schema_has_scale(*schema) ||
      !loom_numeric_format_info(schema->element_format, &format) ||
      format->direct_scalar_type !=
          loom_type_element_type(decode ? source : result)) {
    return iree_ok_status();
  }
  if (!decode) {
    loom_value_fact_rounding_policy_flags_t supported =
        LOOM_VALUE_FACT_ROUNDING_POLICY_NEAREST_EVEN;
    if (iree_any_bit_set(format->flags, LOOM_NUMERIC_FORMAT_FLAG_FINITE_ONLY)) {
      supported |= LOOM_VALUE_FACT_ROUNDING_POLICY_FINITE_ONLY;
    }
    if (schema->rounding_policy & ~supported) {
      return iree_ok_status();
    }
  }

  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_value_id_t replacement;
  if (decode) {
    IREE_RETURN_IF_ERROR(loom_vector_decode_float8(
        builder, op->location, format, input, source, result, &replacement));
  } else {
    IREE_RETURN_IF_ERROR(loom_float8_encode(
        builder, op->location, format, input, source, result, &replacement));
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  return iree_ok_status();
}
