// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/exponent.h"

#include <string.h>

#include "loom/ir/module.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/rewrite/rewriter.h"
#include "loom/transforms/math/packet_arithmetic.h"

typedef struct loom_math_exponent_builder_t {
  // Insertion point and allocation owner for the replacement expression.
  loom_builder_t* builder;
  // Authored location shared by the replacement operations.
  loom_location_id_t location;
  // Scalar or vector floating representation of the working value.
  loom_type_t float_type;
  // Equal-width integer representation used to manipulate IEEE fields.
  loom_type_t bits_type;
  // Signed exponent representation, preserving the source lane shape.
  loom_type_t exponent_type;
  // Scalar or vector predicate representation.
  loom_type_t predicate_type;
  // Whether each operation acts on a vector of independent lanes.
  bool is_vector;
  // Number of explicit significand bits in the working IEEE representation.
  int32_t fraction_bits;
  // Bias of the working IEEE exponent field.
  int32_t bias;
} loom_math_exponent_builder_t;

static loom_math_exponent_builder_t loom_math_exponent_builder(
    loom_rewriter_t* rewriter, loom_location_id_t location, loom_type_t type) {
  const bool wide = loom_type_element_type(type) == LOOM_SCALAR_TYPE_F64;
  return (loom_math_exponent_builder_t){
      .builder = &rewriter->builder,
      .location = location,
      .float_type = type,
      .bits_type = loom_math_evaluation_type_with_element(
          type, wide ? LOOM_SCALAR_TYPE_I64 : LOOM_SCALAR_TYPE_I32),
      .exponent_type =
          loom_math_evaluation_type_with_element(type, LOOM_SCALAR_TYPE_I32),
      .predicate_type =
          loom_math_evaluation_type_with_element(type, LOOM_SCALAR_TYPE_I1),
      .is_vector = loom_type_is_vector(type),
      .fraction_bits = wide ? 52 : 23,
      .bias = wide ? 1023 : 127,
  };
}

// Exponent recipes use the same small set of elementwise operations. The table
// carries scalar/vector selection and arity; construction consumes these
// trusted contracts without per-operation dispatch or builder wrappers.
#define LOOM_MATH_EXPONENT_OPS(_)     \
  _(CONSTANT, CONSTANT, SPLATI, 0, 1) \
  _(BITCAST, BITCAST, BITCAST, 1, 0)  \
  _(EXTSI, EXTSI, EXTSI, 1, 0)        \
  _(TRUNCI, TRUNCI, TRUNCI, 1, 0)     \
  _(SITOFP, SITOFP, SITOFP, 1, 0)     \
  _(CTLZI, CTLZI, CTLZI, 1, 0)        \
  _(ADDI, ADDI, ADDI, 2, 0)           \
  _(MULI, MULI, MULI, 2, 0)           \
  _(SUBI, SUBI, SUBI, 2, 0)           \
  _(ANDI, ANDI, ANDI, 2, 0)           \
  _(ORI, ORI, ORI, 2, 0)              \
  _(SHLI, SHLI, SHLI, 2, 0)           \
  _(SHRUI, SHRUI, SHRUI, 2, 0)        \
  _(MINSI, MINSI, MINSI, 2, 0)        \
  _(MAXSI, MAXSI, MAXSI, 2, 0)        \
  _(CMPI, CMPI, CMPI, 2, 1)

typedef enum loom_math_exponent_opcode_e {
#define LOOM_MATH_EXPONENT_ENUM(name, scalar, vector, operands, attributes) \
  LOOM_MATH_EXPONENT_##name,
  LOOM_MATH_EXPONENT_OPS(LOOM_MATH_EXPONENT_ENUM)
#undef LOOM_MATH_EXPONENT_ENUM
      LOOM_MATH_EXPONENT_SELECT,
} loom_math_exponent_opcode_t;

typedef struct loom_math_exponent_descriptor_t {
  // Operation kind in the scalar and vector lane domains, respectively.
  loom_op_kind_t kinds[2];
  // Fixed number of input values.
  uint8_t operand_count;
  // Fixed number of attributes.
  uint8_t attribute_count;
} loom_math_exponent_descriptor_t;

static const loom_math_exponent_descriptor_t kExponentDescriptors[] = {
#define LOOM_MATH_EXPONENT_ROW(name, scalar, vector, operands, attributes) \
  [LOOM_MATH_EXPONENT_##                                                   \
      name] = {{LOOM_OP_SCALAR_##scalar, LOOM_OP_VECTOR_##vector},         \
               operands,                                                   \
               attributes},
    LOOM_MATH_EXPONENT_OPS(LOOM_MATH_EXPONENT_ROW)
#undef LOOM_MATH_EXPONENT_ROW
        [LOOM_MATH_EXPONENT_SELECT] =
            {{LOOM_OP_SCF_SELECT, LOOM_OP_VECTOR_SELECT}, 3, 0},
};
#undef LOOM_MATH_EXPONENT_OPS

static iree_status_t loom_math_exponent_emit(
    loom_math_exponent_builder_t* builder, loom_math_exponent_opcode_t opcode,
    loom_type_t type, loom_value_id_t first, loom_value_id_t second,
    loom_value_id_t third, loom_attribute_t attribute,
    loom_value_id_t* out_value) {
  const loom_math_exponent_descriptor_t* descriptor =
      &kExponentDescriptors[opcode];
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_builder_allocate_op(
      builder->builder, descriptor->kinds[builder->is_vector],
      descriptor->operand_count, 1, 0, 0, descriptor->attribute_count,
      builder->location, &op));
  const loom_value_id_t operands[] = {first, second, third};
  memcpy(loom_op_operands(op), operands,
         descriptor->operand_count * sizeof(*operands));
  if (descriptor->attribute_count) {
    loom_op_attrs(op)[0] = attribute;
  }
  IREE_RETURN_IF_ERROR(loom_builder_define_value(builder->builder, type,
                                                 &loom_op_results(op)[0]));
  IREE_RETURN_IF_ERROR(loom_builder_finalize_op(builder->builder, op));
  *out_value = loom_op_results(op)[0];
  return iree_ok_status();
}

static iree_status_t loom_math_exponent_constant(
    loom_math_exponent_builder_t* builder, loom_type_t type, int64_t value,
    loom_value_id_t* out_value) {
  if (loom_type_element_type(type) == LOOM_SCALAR_TYPE_I32) {
    value = (int32_t)value;
  }
  return loom_math_exponent_emit(builder, LOOM_MATH_EXPONENT_CONSTANT, type, 0,
                                 0, 0, loom_attr_i64(value), out_value);
}

static iree_status_t loom_math_exponent_unary(
    loom_math_exponent_builder_t* builder, loom_math_exponent_opcode_t opcode,
    loom_type_t type, loom_value_id_t input, loom_value_id_t* out_value) {
  return loom_math_exponent_emit(builder, opcode, type, input, 0, 0,
                                 (loom_attribute_t){0}, out_value);
}

static iree_status_t loom_math_exponent_binary(
    loom_math_exponent_builder_t* builder, loom_math_exponent_opcode_t opcode,
    loom_type_t type, loom_value_id_t lhs, loom_value_id_t rhs,
    loom_value_id_t* out_value) {
  return loom_math_exponent_emit(builder, opcode, type, lhs, rhs, 0,
                                 (loom_attribute_t){0}, out_value);
}

static iree_status_t loom_math_exponent_compare(
    loom_math_exponent_builder_t* builder, uint8_t predicate,
    loom_value_id_t lhs, loom_value_id_t rhs, loom_value_id_t* out_value) {
  return loom_math_exponent_emit(builder, LOOM_MATH_EXPONENT_CMPI,
                                 builder->predicate_type, lhs, rhs, 0,
                                 loom_attr_enum(predicate), out_value);
}

static iree_status_t loom_math_exponent_select(
    loom_math_exponent_builder_t* builder, loom_type_t type,
    loom_value_id_t condition, loom_value_id_t true_value,
    loom_value_id_t false_value, loom_value_id_t* out_value) {
  return loom_math_exponent_emit(builder, LOOM_MATH_EXPONENT_SELECT, type,
                                 condition, true_value, false_value,
                                 (loom_attribute_t){0}, out_value);
}

// Integer normalization preserves subnormal inputs even when the target's
// ordinary floating arithmetic flushes them. Both exponent operations consume
// the same normalized fraction and biased exponent.
typedef struct loom_math_exponent_parts_t {
  // Original floating bit pattern, including exceptional payloads.
  loom_value_id_t bits;
  // Original sign bit.
  loom_value_id_t sign;
  // Normalized fraction with its implicit leading bit removed.
  loom_value_id_t fraction;
  // Biased exponent after subnormal normalization, in the integer bit domain.
  loom_value_id_t exponent;
  // Whether the original input is zero, infinity, or NaN.
  loom_value_id_t exceptional;
} loom_math_exponent_parts_t;

static iree_status_t loom_math_exponent_normalize(
    loom_math_exponent_builder_t* builder, loom_value_id_t input,
    loom_math_exponent_parts_t* out_parts) {
  const int32_t fraction_bits = builder->fraction_bits;
  const uint64_t sign_mask =
      fraction_bits == 52 ? UINT64_C(1) << 63 : UINT64_C(1) << 31;
  const loom_type_t type = builder->bits_type;
  loom_value_id_t sign_mask_value, magnitude_mask, magnitude, fraction_mask;
  IREE_RETURN_IF_ERROR(loom_math_exponent_unary(
      builder, LOOM_MATH_EXPONENT_BITCAST, type, input, &out_parts->bits));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_constant(builder, type, sign_mask, &sign_mask_value));
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(builder, type, sign_mask - 1,
                                                   &magnitude_mask));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_ANDI, type, out_parts->bits, sign_mask_value,
      &out_parts->sign));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_binary(builder, LOOM_MATH_EXPONENT_ANDI, type,
                                out_parts->bits, magnitude_mask, &magnitude));
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(
      builder, type, (UINT64_C(1) << fraction_bits) - 1, &fraction_mask));

  loom_value_id_t zero, one, shift, normal_leading, leading, normalization;
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(builder, type, 0, &zero));
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(builder, type, 1, &one));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_constant(builder, type, fraction_bits, &shift));
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(
      builder, type, (fraction_bits == 52 ? 63 : 31) - fraction_bits,
      &normal_leading));
  IREE_RETURN_IF_ERROR(loom_math_exponent_unary(
      builder, LOOM_MATH_EXPONENT_CTLZI, type, magnitude, &leading));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_binary(builder, LOOM_MATH_EXPONENT_SUBI, type, leading,
                                normal_leading, &normalization));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_binary(builder, LOOM_MATH_EXPONENT_MAXSI, type,
                                normalization, zero, &normalization));
  loom_value_id_t normalized;
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_binary(builder, LOOM_MATH_EXPONENT_SHLI, type,
                                magnitude, normalization, &normalized));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_ANDI, type, normalized, fraction_mask,
      &out_parts->fraction));
  loom_value_id_t encoded;
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_SHRUI, type, magnitude, shift, &encoded));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_MAXSI, type, encoded, one, &encoded));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_binary(builder, LOOM_MATH_EXPONENT_SUBI, type, encoded,
                                normalization, &out_parts->exponent));

  loom_value_id_t infinity, is_zero, is_special;
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(
      builder, type, (uint64_t)(2 * builder->bias + 1) << fraction_bits,
      &infinity));
  IREE_RETURN_IF_ERROR(loom_math_exponent_compare(
      builder, LOOM_SCALAR_CMPI_PREDICATE_EQ, magnitude, zero, &is_zero));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_compare(builder, LOOM_SCALAR_CMPI_PREDICATE_UGE,
                                 magnitude, infinity, &is_special));
  return loom_math_exponent_binary(builder, LOOM_MATH_EXPONENT_ORI,
                                   builder->predicate_type, is_zero, is_special,
                                   &out_parts->exceptional);
}

static iree_status_t loom_math_exponent_decompose(
    loom_math_exponent_builder_t* builder,
    const loom_math_exponent_parts_t* parts, loom_value_id_t* out_fraction,
    loom_value_id_t* out_exponent) {
  const loom_type_t type = builder->bits_type;
  loom_value_id_t half, fraction, bias, exponent, zero;
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(
      builder, type, (uint64_t)(builder->bias - 1) << builder->fraction_bits,
      &half));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_ORI, type, parts->fraction, half, &fraction));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_ORI, type, fraction, parts->sign, &fraction));
  IREE_RETURN_IF_ERROR(loom_math_exponent_select(
      builder, type, parts->exceptional, parts->bits, fraction, &fraction));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_unary(builder, LOOM_MATH_EXPONENT_BITCAST,
                               builder->float_type, fraction, out_fraction));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_constant(builder, type, builder->bias - 1, &bias));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_binary(builder, LOOM_MATH_EXPONENT_SUBI, type,
                                parts->exponent, bias, &exponent));
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(builder, type, 0, &zero));
  IREE_RETURN_IF_ERROR(loom_math_exponent_select(
      builder, type, parts->exceptional, zero, exponent, &exponent));
  if (builder->fraction_bits == 52) {
    IREE_RETURN_IF_ERROR(
        loom_math_exponent_unary(builder, LOOM_MATH_EXPONENT_TRUNCI,
                                 builder->exponent_type, exponent, &exponent));
  }
  *out_exponent = exponent;
  return iree_ok_status();
}

static iree_status_t loom_math_exponent_scale(
    loom_math_exponent_builder_t* builder,
    const loom_math_exponent_parts_t* parts, loom_value_id_t exponent,
    loom_value_id_t* out_value) {
  const loom_type_t type = builder->bits_type;
  if (builder->fraction_bits == 52) {
    IREE_RETURN_IF_ERROR(loom_math_exponent_unary(
        builder, LOOM_MATH_EXPONENT_EXTSI, type, exponent, &exponent));
  }
  // Beyond these bounds every finite nonzero value has overflowed or rounded
  // to zero. Bound before adding so INT32_MIN/MAX cannot wrap the exponent.
  loom_value_id_t lower, upper;
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_constant(builder, type, -4096, &lower));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_constant(builder, type, 4096, &upper));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_MAXSI, type, exponent, lower, &exponent));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_MINSI, type, exponent, upper, &exponent));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_binary(builder, LOOM_MATH_EXPONENT_ADDI, type,
                                parts->exponent, exponent, &exponent));
  loom_value_id_t zero, one, shift, hidden, significand;
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(builder, type, 0, &zero));
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(builder, type, 1, &one));
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(
      builder, type, builder->fraction_bits, &shift));
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(
      builder, type, UINT64_C(1) << builder->fraction_bits, &hidden));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_binary(builder, LOOM_MATH_EXPONENT_ORI, type,
                                parts->fraction, hidden, &significand));
  loom_value_id_t normal_bits;
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_SHLI, type, exponent, shift, &normal_bits));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_binary(builder, LOOM_MATH_EXPONENT_ORI, type,
                                normal_bits, parts->fraction, &normal_bits));

  // Add half a discarded unit minus one, plus the retained low bit. This
  // rounds once to nearest-even, including ties to zero and to minimum normal.
  loom_value_id_t maximum_shift, right_shift, half_shift, half, rounding_bias;
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(
      builder, type, builder->fraction_bits + 2, &maximum_shift));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_SUBI, type, one, exponent, &right_shift));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_MAXSI, type, right_shift, one, &right_shift));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_binary(builder, LOOM_MATH_EXPONENT_MINSI, type,
                                right_shift, maximum_shift, &right_shift));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_SUBI, type, right_shift, one, &half_shift));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_SHLI, type, one, half_shift, &half));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_SUBI, type, half, one, &rounding_bias));
  loom_value_id_t retained, low_bit, rounded;
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_binary(builder, LOOM_MATH_EXPONENT_SHRUI, type,
                                significand, right_shift, &retained));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_ANDI, type, retained, one, &low_bit));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_binary(builder, LOOM_MATH_EXPONENT_ADDI, type,
                                significand, rounding_bias, &rounded));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_ADDI, type, rounded, low_bit, &rounded));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_SHRUI, type, rounded, right_shift, &rounded));
  loom_value_id_t is_normal, result;
  IREE_RETURN_IF_ERROR(loom_math_exponent_compare(
      builder, LOOM_SCALAR_CMPI_PREDICATE_SGT, exponent, zero, &is_normal));
  IREE_RETURN_IF_ERROR(loom_math_exponent_select(
      builder, type, is_normal, normal_bits, rounded, &result));

  loom_value_id_t maximum_exponent, infinity, overflow;
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(
      builder, type, 2 * builder->bias + 1, &maximum_exponent));
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(
      builder, type,
      (uint64_t)(2 * builder->bias + 1) << builder->fraction_bits, &infinity));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_compare(builder, LOOM_SCALAR_CMPI_PREDICATE_SGE,
                                 exponent, maximum_exponent, &overflow));
  IREE_RETURN_IF_ERROR(loom_math_exponent_select(builder, type, overflow,
                                                 infinity, result, &result));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_ORI, type, result, parts->sign, &result));
  IREE_RETURN_IF_ERROR(loom_math_exponent_select(
      builder, type, parts->exceptional, parts->bits, result, &result));
  return loom_math_exponent_unary(builder, LOOM_MATH_EXPONENT_BITCAST,
                                  builder->float_type, result, out_value);
}

iree_status_t loom_math_legalize_exponent(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  const loom_type_t source_type =
      loom_module_value_type(context->module, loom_op_results(op)[0]);
  const loom_scalar_type_t element = loom_type_element_type(source_type);
  const bool is_vector = loom_type_is_vector(source_type);
  // A scalar-only packet policy consumes the semantic lane program directly.
  // Expanding it into vector integer arithmetic here would prevent later lane
  // lowering from selecting the target's scalar exponent instructions.
  const loom_target_vector_packet_policy_t* packet_policy =
      context->vector_packet_policy;
  if (is_vector && packet_policy &&
      packet_policy->native_bit_count_count == 0 &&
      packet_policy->native_lane_count_count == 0) {
    out_result->action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT;
    return iree_ok_status();
  }
  const bool is_scale =
      loom_scalar_ldexpf_isa(op) || loom_vector_ldexpf_isa(op);
  loom_value_id_t results[2] = {0};
  if (loom_scalar_type_bitwidth(element) < 32) {
    const loom_type_t working_type = loom_math_evaluation_type_with_element(
        source_type, LOOM_SCALAR_TYPE_F32);
    loom_op_t* extended = NULL;
    IREE_RETURN_IF_ERROR(
        (is_vector ? loom_vector_extf_build : loom_scalar_extf_build)(
            &rewriter->builder, 0, loom_op_operands(op)[0], source_type,
            working_type, op->location, &extended));
    loom_value_id_t input = loom_op_results(extended)[0];
    loom_op_t* widened = NULL;
    if (is_scale) {
      IREE_RETURN_IF_ERROR(
          (is_vector ? loom_vector_ldexpf_build : loom_scalar_ldexpf_build)(
              &rewriter->builder, input, loom_op_operands(op)[1], working_type,
              op->location, &widened));
    } else {
      if (is_vector) {
        const loom_type_t result_types[] = {
            working_type, loom_math_evaluation_type_with_element(
                              source_type, LOOM_SCALAR_TYPE_I32)};
        IREE_RETURN_IF_ERROR(loom_vector_frexpf_build(
            &rewriter->builder, input, result_types, op->location, &widened));
      } else {
        IREE_RETURN_IF_ERROR(loom_scalar_frexpf_build(
            &rewriter->builder, input, working_type, op->location, &widened));
      }
      results[1] = loom_op_results(widened)[1];
    }
    loom_op_t* narrowed = NULL;
    IREE_RETURN_IF_ERROR(
        (is_vector ? loom_vector_fptrunc_build : loom_scalar_fptrunc_build)(
            &rewriter->builder, 0, loom_op_results(widened)[0], working_type,
            source_type, op->location, &narrowed));
    results[0] = loom_op_results(narrowed)[0];
  } else {
    loom_math_exponent_builder_t builder =
        loom_math_exponent_builder(rewriter, op->location, source_type);
    loom_math_exponent_parts_t parts;
    IREE_RETURN_IF_ERROR(loom_math_exponent_normalize(
        &builder, loom_op_operands(op)[0], &parts));
    if (is_scale) {
      IREE_RETURN_IF_ERROR(loom_math_exponent_scale(
          &builder, &parts, loom_op_operands(op)[1], &results[0]));
    } else {
      IREE_RETURN_IF_ERROR(loom_math_exponent_decompose(
          &builder, &parts, &results[0], &results[1]));
    }
  }
  const uint16_t result_count = is_scale ? 1 : 2;
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, results, result_count, checkpoint));
  IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_and_erase(
      rewriter, op, results, result_count));
  out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  return iree_ok_status();
}

// With the exponent still in its field position, a negative biased
// exponent wraps into the sign bit. Consumers use wrapping arithmetic
// until they have selected a representable output exponent.
typedef struct loom_math_binade_t {
  // Normalized encoding of the nonnegative argument.
  loom_value_id_t bits;
  // Floating unit used for exact significand subtraction.
  loom_math_evaluation_value_t one;
  // Exponent bias in field units, also the encoding of one.
  loom_value_id_t one_bits;
} loom_math_binade_t;

// A subnormal encodes an integer count of units of 2^(1-bias-f).
// Adding that count to the encoding of one and subtracting one exactly
// gives a normal in units of 2^-f. Restore the missing exponent in bits.
static iree_status_t loom_math_exponent_binade(
    loom_math_exponent_builder_t* builder, loom_math_evaluation_t* evaluation,
    loom_value_id_t magnitude, bool normalize_tiny,
    loom_math_binade_t* out_binade) {
  const loom_type_t type = builder->bits_type;
  IREE_RETURN_IF_ERROR(loom_math_exponent_unary(
      builder, LOOM_MATH_EXPONENT_BITCAST, type, magnitude, &out_binade->bits));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 1.0, &out_binade->one));
  IREE_RETURN_IF_ERROR(loom_math_exponent_unary(
      builder, LOOM_MATH_EXPONENT_BITCAST, type, out_binade->one.accumulator,
      &out_binade->one_bits));
  if (!normalize_tiny) {
    return iree_ok_status();
  }

  const int64_t unit = INT64_C(1) << builder->fraction_bits;
  loom_value_id_t minimum, adjustment, biased, lifted, tiny;
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_constant(builder, type, unit, &minimum));
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(
      builder, type, (builder->bias - 1) * unit, &adjustment));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_ADDI, type, out_binade->one_bits,
      out_binade->bits, &biased));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_unary(builder, LOOM_MATH_EXPONENT_BITCAST,
                               builder->float_type, biased, &lifted));
  loom_math_evaluation_value_t value =
      loom_math_evaluation_value_from_id(lifted);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_SUBF, &value, &out_binade->one,
      &value));
  IREE_RETURN_IF_ERROR(loom_math_exponent_unary(
      builder, LOOM_MATH_EXPONENT_BITCAST, type, value.accumulator, &biased));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      builder, LOOM_MATH_EXPONENT_SUBI, type, biased, adjustment, &biased));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_compare(builder, LOOM_SCALAR_CMPI_PREDICATE_ULT,
                                 out_binade->bits, minimum, &tiny));
  return loom_math_exponent_select(builder, type, tiny, biased,
                                   out_binade->bits, &out_binade->bits);
}

iree_status_t loom_math_split_binade(loom_math_evaluation_t* evaluation,
                                     loom_math_evaluation_value_t* value,
                                     loom_value_id_t* out_exponent) {
  loom_math_exponent_builder_t builder = loom_math_exponent_builder(
      evaluation->rewriter, evaluation->location, evaluation->value_type);
  loom_math_binade_t binade;
  IREE_RETURN_IF_ERROR(loom_math_exponent_binade(
      &builder, evaluation, value->accumulator, true, &binade));
  const loom_type_t type = builder.bits_type;
  const int64_t unit = INT64_C(1) << builder.fraction_bits;
  loom_value_id_t exponent_mask, fraction_mask, fraction;
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_constant(&builder, type, -unit, &exponent_mask));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_binary(&builder, LOOM_MATH_EXPONENT_ANDI, type,
                                binade.bits, exponent_mask, out_exponent));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_constant(&builder, type, unit - 1, &fraction_mask));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_binary(&builder, LOOM_MATH_EXPONENT_ANDI, type,
                                binade.bits, fraction_mask, &fraction));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_binary(&builder, LOOM_MATH_EXPONENT_ORI, type,
                                fraction, binade.one_bits, &fraction));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_unary(&builder, LOOM_MATH_EXPONENT_BITCAST,
                               builder.float_type, fraction, &fraction));
  *value = loom_math_evaluation_value_from_id(fraction);
  return iree_ok_status();
}

iree_status_t loom_math_build_exponent_count(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t field,
    loom_math_evaluation_value_t* out_count) {
  loom_math_exponent_builder_t builder = loom_math_exponent_builder(
      evaluation->rewriter, evaluation->location, evaluation->value_type);
  loom_value_id_t bits, shift, count;
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_unary(&builder, LOOM_MATH_EXPONENT_BITCAST,
                               builder.bits_type, field.accumulator, &bits));
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(
      &builder, builder.bits_type, builder.fraction_bits, &shift));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_binary(&builder, LOOM_MATH_EXPONENT_SHRUI,
                                builder.bits_type, bits, shift, &count));
  // Narrow before conversion to keep the binary64 path in SIMD lanes.
  if (builder.fraction_bits == 52) {
    IREE_RETURN_IF_ERROR(
        loom_math_exponent_unary(&builder, LOOM_MATH_EXPONENT_TRUNCI,
                                 builder.exponent_type, count, &count));
  }
  IREE_RETURN_IF_ERROR(loom_math_exponent_unary(
      &builder, LOOM_MATH_EXPONENT_SITOFP, builder.float_type, count, &count));
  *out_count = loom_math_evaluation_value_from_id(count);
  return iree_ok_status();
}

// Write |x| = 2^e (1+t) with a <= 1+t < 2a, where a is the
// nearest representable value to 2/3. Keeping e in field units lets
// one wrapping multiply split it into a quotient and a remainder.
static iree_status_t loom_math_cube_root_reduce(
    loom_math_evaluation_t* evaluation, loom_value_id_t magnitude,
    loom_math_evaluation_value_t* out_t,
    loom_math_evaluation_value_t* out_scale) {
  loom_math_exponent_builder_t builder = loom_math_exponent_builder(
      evaluation->rewriter, evaluation->location, evaluation->value_type);
  const bool wide = builder.fraction_bits == 52;
  const loom_scalar_type_t source =
      loom_type_element_type(evaluation->source_result_type);
  // Every finite nonzero FP8 or F16 value is normal when widened to F32.
  loom_math_binade_t binade;
  IREE_RETURN_IF_ERROR(loom_math_exponent_binade(
      &builder, evaluation, magnitude,
      wide || source == LOOM_SCALAR_TYPE_F32 || source == LOOM_SCALAR_TYPE_BF16,
      &binade));
  const loom_type_t type = builder.bits_type;
  loom_value_id_t origin, mask, exponent, fraction;
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(
      &builder, type, wide ? INT64_C(0x3fe5555555555555) : 0x3f2aaaab,
      &origin));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      &builder, LOOM_MATH_EXPONENT_SUBI, type, binade.bits, origin, &exponent));
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(
      &builder, type, -(INT64_C(1) << builder.fraction_bits), &mask));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      &builder, LOOM_MATH_EXPONENT_ANDI, type, exponent, mask, &exponent));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_binary(&builder, LOOM_MATH_EXPONENT_SUBI, type,
                                binade.bits, exponent, &fraction));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_unary(&builder, LOOM_MATH_EXPONENT_BITCAST,
                               builder.float_type, fraction, &fraction));
  *out_t = loom_math_evaluation_value_from_id(fraction);
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_SUBF, out_t, &binade.one, out_t));

  // Let e = 3q+r, 0 <= r < 3. In field units the modulus M is 512 or
  // 4096. Multiplying by the inverse of 3 gives h = q + r*inverse mod M.
  // Even including subnormals, q ranges from -50 to 42 for F32 and
  // -358 to 341 for F64. Thus |q| < M/8. Adding one or two inverses
  // shifts q by about +/-M/3 to distinct sides of the central interval.
  loom_value_id_t inverse, h, upper, lower, above, below;
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_constant(&builder, type, wide ? 2731 : 171, &inverse));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      &builder, LOOM_MATH_EXPONENT_MULI, type, exponent, inverse, &h));
  const int64_t threshold = INT64_C(1) << (wide ? 61 : 29);
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_constant(&builder, type, threshold, &upper));
  IREE_RETURN_IF_ERROR(
      loom_math_exponent_constant(&builder, type, -threshold, &lower));
  IREE_RETURN_IF_ERROR(loom_math_exponent_compare(
      &builder, LOOM_SCALAR_CMPI_PREDICATE_SGT, h, upper, &above));
  IREE_RETURN_IF_ERROR(loom_math_exponent_compare(
      &builder, LOOM_SCALAR_CMPI_PREDICATE_SLT, h, lower, &below));

  // Add bits(2^(r/3)) - ((r*inverse) << fraction_bits) to the field
  // product to obtain the rounded, normal 2^(e/3). The upper interval
  // has r=1 in F32 and r=2 in F64. The central interval always has r=0.
  loom_value_id_t upper_offset, lower_offset, offset, scale;
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(
      &builder, type, wide ? -INT64_C(0x15669a015ac291c3) : -0x15debae8,
      &upper_offset));
  IREE_RETURN_IF_ERROR(loom_math_exponent_constant(
      &builder, type, wide ? -INT64_C(0x6abbd75d06728d75) : -0x6b34d00b,
      &lower_offset));
  IREE_RETURN_IF_ERROR(loom_math_exponent_select(
      &builder, type, above, upper_offset, binade.one_bits, &offset));
  IREE_RETURN_IF_ERROR(loom_math_exponent_select(
      &builder, type, below, lower_offset, offset, &offset));
  IREE_RETURN_IF_ERROR(loom_math_exponent_binary(
      &builder, LOOM_MATH_EXPONENT_ADDI, type, h, offset, &scale));
  IREE_RETURN_IF_ERROR(loom_math_exponent_unary(
      &builder, LOOM_MATH_EXPONENT_BITCAST, builder.float_type, scale, &scale));
  *out_scale = loom_math_evaluation_value_from_id(scale);
  return iree_ok_status();
}

// Round 2^(log2(|x|)/3) directly to the source format. Nonzero finite
// roots are normal in F32. Zero and infinity pass through -inf and +inf
// in log2, so restoring the input sign also handles signed zero.
static iree_status_t loom_math_cube_root_log2_exp2(
    loom_math_evaluation_t* evaluation, loom_scalar_type_t source,
    loom_math_evaluation_value_t* magnitude,
    loom_math_evaluation_value_t* out_value) {
  loom_math_evaluation_value_t logarithm, third, exponent, root;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_LOG2F, magnitude, &logarithm));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 0x1.555556p-2, &third));
  if (source == LOOM_SCALAR_TYPE_F16 || source == LOOM_SCALAR_TYPE_BF16) {
    // Some roots lie just above a narrow rounding midpoint. For BF16 a
    // small bias keeps the entire one-ULP log2/exp2 error interval within
    // the correct bin. For F16, shift the exponent by one before rounding
    // so the smallest difficult inputs have finer exponent spacing.
    loom_math_evaluation_value_t shift;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
        evaluation, source == LOOM_SCALAR_TYPE_F16 ? 1.0 : 0x1p-18, &shift));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_fma(
        evaluation, &logarithm, &third, &shift, &exponent));
  } else {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &logarithm, &third,
        &exponent));
  }
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_EXP2F, &exponent, &root));
  if (source == LOOM_SCALAR_TYPE_F16) {
    // Undo the exponent shift. Intersecting the valid scale intervals
    // for all F16 inputs leaves exactly one F32 multiplier, two ULPs
    // above 1/2. The AMDGPU math policy test checks the cubed midpoints.
    loom_math_evaluation_value_t scale;
    IREE_RETURN_IF_ERROR(
        loom_math_evaluation_build_constant(evaluation, 0x1.000004p-1, &scale));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &root, &scale, &root));
  }
  return loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_COPYSIGNF, &root,
      &evaluation->input, out_value);
}

iree_status_t loom_math_build_cube_root(
    loom_target_math_recipe_t recipe, loom_math_evaluation_t* evaluation,
    loom_math_evaluation_value_t* out_value) {
  // Interpolate ((1+t)^(1/3)-1)/t at cos(pi*(i+1/2)/n)/3, using
  // the limit 1/3 at zero. The separate leading term preserves powers
  // of eight exactly. Coefficients are in ascending power order.
  static const double kNarrow[] = {0x1.555556p-2, -0x1.d5dd8cp-4,
                                   0x1.07b70ap-4};
  static const double kSingle[] = {
      0x1.555554p-2, -0x1.c71c6ep-4, 0x1.f9b95cp-5, -0x1.512898p-5,
      0x1.ea71c8p-6, -0x1.7d1658p-6, 0x1.6ecdfep-6, -0x1.33ac62p-6,
  };
  static const double kDouble[] = {
      0x1.5555555555555p-2,  -0x1.c71c71c71c781p-4, 0x1.f9add3c0ca515p-5,
      -0x1.511e8d2b171ccp-5, 0x1.ee7113503929cp-6,  -0x1.8090d642a550cp-6,
      0x1.3750ad771f359p-6,  -0x1.036ddcb24e1d5p-6, 0x1.b9fd8960b918dp-7,
      -0x1.7f11bb2c60b5p-7,  0x1.50a3241da4d3bp-7,  -0x1.2afb92103bd94p-7,
      0x1.0c4eca54a5112p-7,  -0x1.ec713b2025c9fp-8, 0x1.c0d9bdf545932p-8,
      -0x1.62698c2315fdcp-8, 0x1.45bcf9f8d16fep-8,  -0x1.171a1f21ad963p-7,
      0x1.04666ada5d21dp-7,
  };
  const loom_scalar_type_t source =
      loom_type_element_type(evaluation->source_result_type);
  const bool wide = source == LOOM_SCALAR_TYPE_F64;
  const bool narrow = !wide && source != LOOM_SCALAR_TYPE_F32;
  const double* coefficients = wide ? kDouble : narrow ? kNarrow : kSingle;
  const int count = wide     ? IREE_ARRAYSIZE(kDouble)
                    : narrow ? IREE_ARRAYSIZE(kNarrow)
                             : IREE_ARRAYSIZE(kSingle);

  // Source permissions must not reassociate the exact normalization.
  loom_math_evaluation_t arithmetic = *evaluation;
  arithmetic.fastmath_flags = loom_math_is_callable_packet(evaluation)
                                  ? LOOM_TARGET_MATH_FASTMATH_FLAG_AFN
                                  : LOOM_TARGET_MATH_FASTMATH_FLAG_NONE;
  arithmetic.recipe_fastmath_flags = LOOM_TARGET_MATH_FASTMATH_FLAG_NONE;
  loom_math_evaluation_value_t magnitude;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      &arithmetic, LOOM_MATH_EVALUATION_UNARY_ABSF, &arithmetic.input,
      &magnitude));
  if (recipe == LOOM_TARGET_MATH_RECIPE_CUBE_ROOT_LOG2_EXP2_F32) {
    arithmetic.recipe_fastmath_flags = evaluation->recipe_fastmath_flags;
    return loom_math_cube_root_log2_exp2(&arithmetic, source, &magnitude,
                                         out_value);
  }
  loom_value_id_t regular;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_finite_interval(
      &arithmetic, &magnitude, wide ? 0x1p-1074 : 0x1p-149, &regular));

  // Scale only the correction t*P(t), leaving the rounded leading term
  // intact. Both fused and separately rounded products are supported.
  loom_math_evaluation_value_t t, scale, polynomial, scaled, result;
  IREE_RETURN_IF_ERROR(loom_math_cube_root_reduce(
      &arithmetic, magnitude.accumulator, &t, &scale));
  // Even for exceptional encodings the centered fraction lies in [a, 2a)
  // and the divided exponent is small. All BF16 components are finite.
  if (loom_math_packet_uses_split_products(&arithmetic)) {
    arithmetic.fastmath_flags |= LOOM_MATH_PACKET_FINITE;
  }
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_polynomial(
      &arithmetic, &t, coefficients, count, &polynomial));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      &arithmetic, LOOM_MATH_EVALUATION_BINARY_MULF, &scale, &t, &scaled));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      &arithmetic, &scaled, &polynomial, &scale, &result));
  arithmetic.fastmath_flags &= ~LOOM_MATH_PACKET_FINITE;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      &arithmetic, LOOM_MATH_EVALUATION_BINARY_COPYSIGNF, &result,
      &arithmetic.input, &result));
  return loom_math_evaluation_build_select(&arithmetic, regular, &result,
                                           &arithmetic.input, out_value);
}
