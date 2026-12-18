// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/evaluation.h"

#include <float.h>
#include <math.h>

#include "iree/base/internal/math.h"
#include "iree/math/float_bits.h"
#include "loom/ir/attribute.h"
#include "loom/ir/module.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/fragment.h"
#include "loom/ops/vector/ops.h"
#include "loom/transforms/math/packet_arithmetic.h"

static_assert(LOOM_TARGET_MATH_FLOAT_CONVERSION_FLAG_DAZ ==
                  LOOM_SCALAR_FLOATCONVERSIONFLAGS_DAZ,
              "math and scalar conversion input flags must match");
static_assert(LOOM_TARGET_MATH_FLOAT_CONVERSION_FLAG_FTZ ==
                  LOOM_SCALAR_FLOATCONVERSIONFLAGS_FTZ,
              "math and scalar conversion result flags must match");
static_assert(LOOM_TARGET_MATH_FLOAT_CONVERSION_FLAG_DAZ ==
                  LOOM_VECTOR_FLOATCONVERSIONFLAGS_DAZ,
              "math and vector conversion input flags must match");
static_assert(LOOM_TARGET_MATH_FLOAT_CONVERSION_FLAG_FTZ ==
                  LOOM_VECTOR_FLOATCONVERSIONFLAGS_FTZ,
              "math and vector conversion result flags must match");

typedef iree_status_t (*loom_math_evaluation_constantf_build_fn_t)(
    loom_builder_t* builder, double value, loom_type_t result_type,
    loom_location_id_t location, loom_op_t** out_op);

typedef iree_status_t (*loom_math_evaluation_constanti_build_fn_t)(
    loom_builder_t* builder, int64_t value, loom_type_t result_type,
    loom_location_id_t location, loom_op_t** out_op);

typedef iree_status_t (*loom_math_evaluation_unary_build_fn_t)(
    loom_builder_t* builder, uint8_t instance_flags, loom_value_id_t input,
    loom_type_t result_type, loom_location_id_t location, loom_op_t** out_op);

typedef iree_status_t (*loom_math_evaluation_binary_build_fn_t)(
    loom_builder_t* builder, uint8_t instance_flags, loom_value_id_t lhs,
    loom_value_id_t rhs, loom_type_t result_type, loom_location_id_t location,
    loom_op_t** out_op);

typedef iree_status_t (*loom_math_evaluation_cmpf_build_fn_t)(
    loom_builder_t* builder, uint8_t instance_flags, uint8_t predicate,
    loom_value_id_t lhs, loom_value_id_t rhs, loom_type_t operand_type,
    loom_type_t result_type, loom_location_id_t location, loom_op_t** out_op);

typedef iree_status_t (*loom_math_evaluation_select_build_fn_t)(
    loom_builder_t* builder, loom_value_id_t condition,
    loom_value_id_t true_value, loom_value_id_t false_value,
    loom_type_t result_type, loom_location_id_t location, loom_op_t** out_op);

typedef iree_status_t (*loom_math_evaluation_ternary_build_fn_t)(
    loom_builder_t* builder, uint8_t instance_flags, loom_value_id_t a,
    loom_value_id_t b, loom_value_id_t c, loom_type_t result_type,
    loom_location_id_t location, loom_op_t** out_op);

typedef iree_status_t (*loom_math_evaluation_clampf_build_fn_t)(
    loom_builder_t* builder, uint8_t mode, uint8_t instance_flags,
    loom_value_id_t value, loom_value_id_t lower, loom_value_id_t upper,
    loom_type_t result_type, loom_location_id_t location, loom_op_t** out_op);

typedef iree_status_t (*loom_math_evaluation_cast_build_fn_t)(
    loom_builder_t* builder, uint8_t instance_flags, loom_value_id_t input,
    loom_type_t input_type, loom_type_t result_type,
    loom_location_id_t location, loom_op_t** out_op);

struct loom_math_evaluation_lane_ops_t {
  // Builds a uniform scalar or vector floating-point constant.
  loom_math_evaluation_constantf_build_fn_t constantf;
  // Builds a uniform scalar or vector integer constant.
  loom_math_evaluation_constanti_build_fn_t constanti;
  // Builds lane-wise floating-point addition.
  loom_math_evaluation_binary_build_fn_t addf;
  // Builds lane-wise floating-point subtraction.
  loom_math_evaluation_binary_build_fn_t subf;
  // Builds lane-wise floating-point multiplication.
  loom_math_evaluation_binary_build_fn_t mulf;
  // Builds lane-wise floating-point division.
  loom_math_evaluation_binary_build_fn_t divf;
  // Builds lane-wise fused multiply-add.
  loom_math_evaluation_ternary_build_fn_t fmaf;
  // Builds lane-wise floating-point clamp.
  loom_math_evaluation_clampf_build_fn_t clampf;
  // Builds a lane-wise floating-point comparison.
  loom_math_evaluation_cmpf_build_fn_t cmpf;
  // Ordered-greater-or-equal predicate for the selected dialect.
  uint8_t cmpf_ordered_greater_equal_predicate;
  // Ordered-equal predicate for the selected dialect.
  uint8_t cmpf_ordered_equal_predicate;
  // Selects values in the scalar or vector lane domain.
  loom_math_evaluation_select_build_fn_t select;
  // Builds lane-wise floating-point negation.
  loom_math_evaluation_unary_build_fn_t negf;
  // Builds lane-wise floating-point absolute value.
  loom_math_evaluation_unary_build_fn_t absf;
  // Builds lane-wise floating-point copysign.
  loom_math_evaluation_binary_build_fn_t copysignf;
  // Builds lane-wise base-2 exponential.
  loom_math_evaluation_unary_build_fn_t exp2f;
  // Builds lane-wise base-2 logarithm.
  loom_math_evaluation_unary_build_fn_t log2f;
  // Builds lane-wise sine over turns.
  loom_math_evaluation_unary_build_fn_t sinturnsf;
  // Builds lane-wise cosine over turns.
  loom_math_evaluation_unary_build_fn_t costurnsf;
  // Builds lane-wise logistic.
  loom_math_evaluation_unary_build_fn_t logisticf;
  // Builds lane-wise hyperbolic tangent.
  loom_math_evaluation_unary_build_fn_t tanhf;
  // Builds a lane-wise floating-point square root.
  loom_math_evaluation_unary_build_fn_t sqrtf;
  // Builds a lane-wise floating-point reciprocal square root.
  loom_math_evaluation_unary_build_fn_t rsqrtf;
  // Builds lane-wise sine over radians.
  loom_math_evaluation_unary_build_fn_t sinf;
  // Builds lane-wise cosine over radians.
  loom_math_evaluation_unary_build_fn_t cosf;
  // Builds lane-wise rounding to the nearest even integer.
  loom_math_evaluation_unary_build_fn_t roundevenf;
};

static iree_status_t loom_math_evaluation_scalar_clampf_build(
    loom_builder_t* builder, uint8_t mode, uint8_t instance_flags,
    loom_value_id_t value, loom_value_id_t lower, loom_value_id_t upper,
    loom_type_t result_type, loom_location_id_t location, loom_op_t** out_op) {
  return loom_scalar_clampf_build(builder, (loom_scalar_clampf_mode_t)mode,
                                  instance_flags, value, lower, upper,
                                  result_type, location, out_op);
}

static iree_status_t loom_math_evaluation_vector_clampf_build(
    loom_builder_t* builder, uint8_t mode, uint8_t instance_flags,
    loom_value_id_t value, loom_value_id_t lower, loom_value_id_t upper,
    loom_type_t result_type, loom_location_id_t location, loom_op_t** out_op) {
  return loom_vector_clampf_build(builder, (loom_vector_clampf_mode_t)mode,
                                  instance_flags, value, lower, upper,
                                  result_type, location, out_op);
}

static iree_status_t loom_math_evaluation_scalar_copysignf_build(
    loom_builder_t* builder, uint8_t instance_flags, loom_value_id_t lhs,
    loom_value_id_t rhs, loom_type_t result_type, loom_location_id_t location,
    loom_op_t** out_op) {
  return loom_scalar_copysignf_build(builder, instance_flags, lhs, rhs,
                                     result_type, location, out_op);
}

static iree_status_t loom_math_evaluation_scalar_cmpf_build(
    loom_builder_t* builder, uint8_t instance_flags, uint8_t predicate,
    loom_value_id_t lhs, loom_value_id_t rhs, loom_type_t operand_type,
    loom_type_t result_type, loom_location_id_t location, loom_op_t** out_op) {
  (void)operand_type;
  (void)result_type;
  return loom_scalar_cmpf_build(builder, instance_flags,
                                (loom_scalar_cmpf_predicate_t)predicate, lhs,
                                rhs, location, out_op);
}

static iree_status_t loom_math_evaluation_vector_cmpf_build(
    loom_builder_t* builder, uint8_t instance_flags, uint8_t predicate,
    loom_value_id_t lhs, loom_value_id_t rhs, loom_type_t operand_type,
    loom_type_t result_type, loom_location_id_t location, loom_op_t** out_op) {
  return loom_vector_cmpf_build(builder, instance_flags, predicate, lhs, rhs,
                                operand_type, result_type, location, out_op);
}

static iree_status_t loom_math_evaluation_scalar_constantf_build(
    loom_builder_t* builder, double value, loom_type_t result_type,
    loom_location_id_t location, loom_op_t** out_op) {
  return loom_scalar_constant_build(builder, loom_attr_f64(value), result_type,
                                    location, out_op);
}

static iree_status_t loom_math_evaluation_scalar_constanti_build(
    loom_builder_t* builder, int64_t value, loom_type_t result_type,
    loom_location_id_t location, loom_op_t** out_op) {
  return loom_scalar_constant_build(builder, loom_attr_i64(value), result_type,
                                    location, out_op);
}

static const loom_math_evaluation_lane_ops_t kScalarLaneOps = {
    .constantf = loom_math_evaluation_scalar_constantf_build,
    .constanti = loom_math_evaluation_scalar_constanti_build,
    .addf = loom_scalar_addf_build,
    .subf = loom_scalar_subf_build,
    .mulf = loom_scalar_mulf_build,
    .divf = loom_scalar_divf_build,
    .fmaf = loom_scalar_fmaf_build,
    .clampf = loom_math_evaluation_scalar_clampf_build,
    .cmpf = loom_math_evaluation_scalar_cmpf_build,
    .cmpf_ordered_greater_equal_predicate = LOOM_SCALAR_CMPF_PREDICATE_OGE,
    .cmpf_ordered_equal_predicate = LOOM_SCALAR_CMPF_PREDICATE_OEQ,
    .select = loom_scf_select_build,
    .negf = loom_scalar_negf_build,
    .absf = loom_scalar_absf_build,
    .copysignf = loom_math_evaluation_scalar_copysignf_build,
    .exp2f = loom_scalar_exp2f_build,
    .log2f = loom_scalar_log2f_build,
    .sinturnsf = loom_scalar_sinturnsf_build,
    .costurnsf = loom_scalar_costurnsf_build,
    .logisticf = loom_scalar_logisticf_build,
    .tanhf = loom_scalar_tanhf_build,
    .sqrtf = loom_scalar_sqrtf_build,
    .rsqrtf = loom_scalar_rsqrtf_build,
    .sinf = loom_scalar_sinf_build,
    .cosf = loom_scalar_cosf_build,
    .roundevenf = loom_scalar_roundevenf_build,
};

static const loom_math_evaluation_lane_ops_t kVectorLaneOps = {
    .constantf = loom_vector_splatf_build,
    .constanti = loom_vector_splati_build,
    .addf = loom_vector_addf_build,
    .subf = loom_vector_subf_build,
    .mulf = loom_vector_mulf_build,
    .divf = loom_vector_divf_build,
    .fmaf = loom_vector_fmaf_build,
    .clampf = loom_math_evaluation_vector_clampf_build,
    .cmpf = loom_math_evaluation_vector_cmpf_build,
    .cmpf_ordered_greater_equal_predicate = LOOM_VECTOR_CMPF_PREDICATE_OGE,
    .cmpf_ordered_equal_predicate = LOOM_VECTOR_CMPF_PREDICATE_OEQ,
    .select = loom_vector_select_build,
    .negf = loom_vector_negf_build,
    .absf = loom_vector_absf_build,
    .copysignf = loom_vector_copysignf_build,
    .exp2f = loom_vector_exp2f_build,
    .log2f = loom_vector_log2f_build,
    .sinturnsf = loom_vector_sinturnsf_build,
    .costurnsf = loom_vector_costurnsf_build,
    .logisticf = loom_vector_logisticf_build,
    .tanhf = loom_vector_tanhf_build,
    .sqrtf = loom_vector_sqrtf_build,
    .rsqrtf = loom_vector_rsqrtf_build,
    .sinf = loom_vector_sinf_build,
    .cosf = loom_vector_cosf_build,
    .roundevenf = loom_vector_roundevenf_build,
};

static loom_type_t loom_math_evaluation_packet_type(
    loom_scalar_type_t element_type, uint64_t element_count) {
  return loom_type_shaped_1d(LOOM_TYPE_VECTOR, element_type, element_count, 0);
}

static uint8_t loom_math_evaluation_clampf_mode(uint8_t fastmath_flags) {
  const uint8_t number_flags =
      LOOM_SCALAR_FASTMATHFLAGS_NNAN | LOOM_SCALAR_FASTMATHFLAGS_NSZ;
  return (fastmath_flags & number_flags) == number_flags
             ? LOOM_SCALAR_CLAMPF_MODE_NUMBER
             : LOOM_SCALAR_CLAMPF_MODE_ORDERED;
}

static iree_status_t loom_math_evaluation_build_cast(
    loom_builder_t* builder, uint8_t instance_flags, loom_value_id_t input,
    loom_type_t input_type, loom_type_t result_type,
    loom_location_id_t location, loom_value_id_t* out_value) {
  if (loom_type_equal(input_type, result_type)) {
    *out_value = input;
    return iree_ok_status();
  }

  const bool is_vector = loom_type_is_vector(input_type);
  const loom_scalar_type_t input_element = loom_type_element_type(input_type);
  const loom_scalar_type_t result_element = loom_type_element_type(result_type);
  const int32_t input_width = loom_scalar_type_bitwidth(input_element);
  const int32_t result_width = loom_scalar_type_bitwidth(result_element);
  if (input_width == result_width) {
    const loom_type_t intermediate_type =
        loom_math_evaluation_type_with_element(input_type,
                                               LOOM_SCALAR_TYPE_F32);
    const uint8_t input_flags =
        instance_flags & LOOM_TARGET_MATH_FLOAT_CONVERSION_FLAG_DAZ;
    const uint8_t result_flags =
        instance_flags & LOOM_TARGET_MATH_FLOAT_CONVERSION_FLAG_FTZ;
    loom_value_id_t intermediate = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_cast(
        builder, input_flags, input, input_type, intermediate_type, location,
        &intermediate));
    return loom_math_evaluation_build_cast(builder, result_flags, intermediate,
                                           intermediate_type, result_type,
                                           location, out_value);
  }

  const loom_math_evaluation_cast_build_fn_t build =
      input_width < result_width
          ? (is_vector ? loom_vector_extf_build : loom_scalar_extf_build)
          : (is_vector ? loom_vector_fptrunc_build : loom_scalar_fptrunc_build);
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(build(builder, instance_flags, input, input_type,
                             result_type, location, &op));
  *out_value = loom_op_results(op)[0];
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_reshape(loom_builder_t* builder,
                                           loom_value_id_t input,
                                           loom_type_t input_type,
                                           loom_type_t result_type,
                                           loom_location_id_t location,
                                           loom_value_id_t* out_value) {
  if (loom_type_equal(input_type, result_type)) {
    *out_value = input;
    return iree_ok_status();
  }
  loom_op_t* bitcast = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(
      builder, input, input_type, result_type, location, &bitcast));
  *out_value = loom_vector_bitcast_result(bitcast);
  return iree_ok_status();
}

uint32_t loom_math_packet_count(uint32_t count, uint32_t width,
                                bool power_of_two) {
  const uint32_t tail = count % width;
  return count / width +
         (power_of_two ? iree_math_count_ones_u32(tail) : (tail != 0));
}

uint32_t loom_math_packet_size(uint32_t remaining, uint32_t width,
                               bool power_of_two) {
  if (remaining >= width) {
    return width;
  }
  if (!power_of_two) {
    return remaining;
  }
  return UINT32_C(1) << (31 - iree_math_count_leading_zeros_u32(remaining));
}

iree_status_t loom_math_packet_operands(loom_builder_t* builder,
                                        const loom_op_t* op,
                                        const loom_value_id_t* operands,
                                        loom_type_t type, int64_t offset,
                                        loom_value_id_t* out_inputs) {
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    if (loom_type_is_scalar(type)) {
      loom_op_t* extract = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_extract_build(builder, operands[i], NULL,
                                                     0, &offset, 1, type,
                                                     op->location, &extract));
      out_inputs[i] = loom_vector_extract_result(extract);
    } else {
      loom_op_t* slice = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_slice_build(builder, operands[i], NULL,
                                                   0, &offset, 1, type,
                                                   op->location, &slice));
      out_inputs[i] = loom_vector_slice_result(slice);
    }
  }
  return iree_ok_status();
}

iree_status_t loom_math_packet_concat(loom_builder_t* builder,
                                      const loom_op_t* op, loom_type_t type,
                                      uint32_t packet_count,
                                      const loom_value_id_t* packets,
                                      loom_value_id_t* out_result) {
  loom_op_t* concat = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_concat_build(
      builder, 0, packets, packet_count, type, op->location, &concat));
  *out_result = loom_vector_concat_result(concat);
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_pad_packet(
    const loom_math_evaluation_t* evaluation, uint64_t inactive_lanes,
    uint16_t input_count, loom_value_id_t* inputs) {
  loom_builder_t* builder = &evaluation->rewriter->builder;
  const loom_type_t padding_type = loom_math_evaluation_packet_type(
      loom_type_element_type(evaluation->value_type), inactive_lanes);
  loom_op_t* padding_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_splatf_build(
      builder, 0.0, padding_type, evaluation->location, &padding_op));
  for (uint16_t i = 0; i < input_count; ++i) {
    const loom_value_id_t pieces[] = {inputs[i],
                                      loom_vector_splatf_result(padding_op)};
    loom_op_t* concat_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_concat_build(
        builder, 0, pieces, IREE_ARRAYSIZE(pieces), evaluation->value_type,
        evaluation->location, &concat_op));
    inputs[i] = loom_vector_concat_result(concat_op);
  }
  return iree_ok_status();
}

static iree_status_t loom_math_evaluation_import_packet(
    loom_math_evaluation_t* evaluation, loom_value_id_t source,
    loom_math_evaluation_value_t* out_value) {
  loom_builder_t* builder = &evaluation->rewriter->builder;
  const loom_type_t source_type = evaluation->source_result_type;
  const loom_scalar_type_t source_element = loom_type_element_type(source_type);
  if (loom_type_is_scalar(source_type)) {
    const loom_type_t source_packet_type = loom_math_evaluation_packet_type(
        source_element, evaluation->descriptor.packet_lane_count);
    loom_op_t* splat_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_splat_build(
        builder, source, source_packet_type, evaluation->location, &splat_op));
    loom_value_id_t accumulator = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_cast(
        builder, evaluation->descriptor.conversion.input_flags,
        loom_vector_splat_result(splat_op), source_packet_type,
        evaluation->value_type, evaluation->location, &accumulator));
    *out_value = loom_math_evaluation_value_from_id(accumulator);
    return iree_ok_status();
  }

  const loom_type_t flat_source_type = loom_math_evaluation_packet_type(
      source_element, evaluation->source_element_count);
  loom_value_id_t flat_source = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_reshape(
      builder, source, source_type, flat_source_type, evaluation->location,
      &flat_source));

  const loom_type_t flat_accumulator_type = loom_math_evaluation_packet_type(
      evaluation->descriptor.accumulator_element_type,
      evaluation->source_element_count);
  loom_value_id_t flat_accumulator = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_cast(
      builder, evaluation->descriptor.conversion.input_flags, flat_source,
      flat_source_type, flat_accumulator_type, evaluation->location,
      &flat_accumulator));
  const uint64_t inactive_lanes = evaluation->descriptor.packet_lane_count -
                                  evaluation->source_element_count;
  if (inactive_lanes) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_pad_packet(
        evaluation, inactive_lanes, 1, &flat_accumulator));
  }
  *out_value = loom_math_evaluation_value_from_id(flat_accumulator);
  return iree_ok_status();
}

static void loom_math_evaluation_begin(
    loom_rewriter_t* rewriter, loom_value_id_t source_input,
    loom_type_t source_result_type, uint8_t fastmath_flags,
    uint8_t recipe_fastmath_flags, loom_target_math_evaluation_t descriptor,
    loom_location_id_t location, loom_math_evaluation_t* out_evaluation) {
  *out_evaluation = (loom_math_evaluation_t){
      .source_input = source_input,
      .input = loom_math_evaluation_value_invalid(),
      .secondary_input = loom_math_evaluation_value_invalid(),
      .source_result_type = source_result_type,
      .value_type = source_result_type,
      .matrix = {.blocks = LOOM_VALUE_ID_INVALID,
                 .rows = LOOM_VALUE_ID_INVALID,
                 .columns = LOOM_VALUE_ID_INVALID},
      .fastmath_flags = fastmath_flags,
      .recipe_fastmath_flags =
          recipe_fastmath_flags & LOOM_TARGET_MATH_FASTMATH_FLAG_FAST,
      .location = location,
      .descriptor = descriptor,
      .lane_ops =
          loom_type_is_scalar(source_result_type) &&
                  descriptor.kind !=
                      LOOM_TARGET_MATH_EVALUATION_GROUPED_PRODUCT &&
                  descriptor.kind != LOOM_TARGET_MATH_EVALUATION_CALLABLE_PACKET
              ? &kScalarLaneOps
              : &kVectorLaneOps,
      .rewriter = rewriter,
      .zero_accumulator = LOOM_VALUE_ID_INVALID,
      .zero_product = LOOM_VALUE_ID_INVALID,
  };
}

void loom_math_evaluation_initialize_scalar_function(
    loom_rewriter_t* rewriter, loom_type_t type, loom_value_id_t lhs,
    loom_value_id_t rhs, const loom_math_scalar_arithmetic_t* arithmetic,
    loom_location_id_t location, loom_math_evaluation_t* out_evaluation) {
  loom_math_evaluation_begin(rewriter, lhs, type, 0, 0,
                             (loom_target_math_evaluation_t){
                                 .kind = LOOM_TARGET_MATH_EVALUATION_SOURCE},
                             location, out_evaluation);
  out_evaluation->input = loom_math_evaluation_value_from_id(lhs);
  out_evaluation->secondary_input = loom_math_evaluation_value_from_id(rhs);
  out_evaluation->scalar_arithmetic = arithmetic;
}

const loom_vector_fragment_fact_t* loom_math_evaluation_query_matrix(
    const loom_rewriter_t* rewriter, loom_target_math_lane_domain_t lane_domain,
    const loom_op_t* op, loom_vector_fragment_fact_t* storage) {
  if (lane_domain != LOOM_TARGET_MATH_LANE_DOMAIN_VECTOR ||
      !rewriter->fact_table) {
    return NULL;
  }
  const loom_value_facts_t facts =
      loom_rewriter_value_facts(rewriter, loom_op_const_operands(op)[0]);
  return loom_vector_fragment_fact_query_value_facts(
             &rewriter->fact_table->context, facts, storage) &&
                 loom_vector_fragment_fact_has_matrix_shape(*storage)
             ? storage
             : NULL;
}

iree_status_t loom_math_evaluation_initialize(
    loom_rewriter_t* rewriter, const loom_op_t* op,
    const loom_value_id_t* operands, loom_type_t source_result_type,
    uint8_t fastmath_flags, const loom_target_math_policy_decision_t* decision,
    const loom_vector_fragment_fact_t* matrix,
    loom_math_evaluation_t* out_evaluation) {
  IREE_ASSERT(op->operand_count >= 1 && op->result_count == 1);
  loom_math_evaluation_begin(rewriter, operands[0], source_result_type,
                             fastmath_flags, decision->recipe_fastmath_flags,
                             decision->evaluation, op->location,
                             out_evaluation);

  // Scalar recipes and grouped-product packets have their own lane domains.
  // Other vector recipes preserve the source matrix coordinates even when
  // their arithmetic widens the component type. Constants must name that same
  // logical matrix; an ordinary splat alone only describes a thread's payload.
  if (matrix &&
      decision->evaluation.kind !=
          LOOM_TARGET_MATH_EVALUATION_GROUPED_PRODUCT &&
      (matrix->role_flags == LOOM_VECTOR_FRAGMENT_ROLE_FLAG_LHS ||
       matrix->role_flags == LOOM_VECTOR_FRAGMENT_ROLE_FLAG_RHS ||
       loom_vector_fragment_fact_is_accumulator_like(*matrix))) {
    out_evaluation->matrix.blocks =
        loom_vector_fragment_fact_block_value(*matrix);
    out_evaluation->matrix.rows = loom_vector_fragment_fact_row_value(*matrix);
    out_evaluation->matrix.columns =
        loom_vector_fragment_fact_column_value(*matrix);
    out_evaluation->matrix.role =
        matrix->role_flags == LOOM_VECTOR_FRAGMENT_ROLE_FLAG_LHS
            ? LOOM_VECTOR_ROLE_LHS
        : matrix->role_flags == LOOM_VECTOR_FRAGMENT_ROLE_FLAG_RHS
            ? LOOM_VECTOR_ROLE_RHS
            : LOOM_VECTOR_ROLE_INIT;
  }

  switch (decision->evaluation.kind) {
    case LOOM_TARGET_MATH_EVALUATION_SOURCE:
      out_evaluation->input = loom_math_evaluation_value_from_id(operands[0]);
      if (op->operand_count >= 2) {
        out_evaluation->secondary_input =
            loom_math_evaluation_value_from_id(operands[1]);
      }
      return iree_ok_status();

    case LOOM_TARGET_MATH_EVALUATION_WIDENED: {
      out_evaluation->value_type = loom_math_evaluation_type_with_element(
          source_result_type, decision->evaluation.accumulator_element_type);
      loom_value_id_t input = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_math_evaluation_build_cast(
          &rewriter->builder, decision->evaluation.conversion.input_flags,
          operands[0], source_result_type, out_evaluation->value_type,
          op->location, &input));
      out_evaluation->input = loom_math_evaluation_value_from_id(input);
      if (op->operand_count >= 2) {
        loom_value_id_t secondary = LOOM_VALUE_ID_INVALID;
        IREE_RETURN_IF_ERROR(loom_math_evaluation_build_cast(
            &rewriter->builder, decision->evaluation.conversion.input_flags,
            operands[1], source_result_type, out_evaluation->value_type,
            op->location, &secondary));
        out_evaluation->secondary_input =
            loom_math_evaluation_value_from_id(secondary);
      }
      return iree_ok_status();
    }

    case LOOM_TARGET_MATH_EVALUATION_GROUPED_PRODUCT:
    case LOOM_TARGET_MATH_EVALUATION_CALLABLE_PACKET: {
      const loom_target_math_evaluation_t* descriptor = &decision->evaluation;
      IREE_ASSERT(descriptor->accumulator_element_type == LOOM_SCALAR_TYPE_F32);
      IREE_ASSERT(descriptor->packet_lane_count > 0);
      out_evaluation->value_type = loom_math_evaluation_packet_type(
          descriptor->accumulator_element_type, descriptor->packet_lane_count);
      out_evaluation->product_type = loom_math_evaluation_packet_type(
          descriptor->product_element_type, descriptor->packet_lane_count);
      out_evaluation->paired_product_type = loom_math_evaluation_packet_type(
          descriptor->product_element_type,
          (uint64_t)descriptor->packet_lane_count * 2);
      if (loom_type_is_scalar(source_result_type)) {
        out_evaluation->source_element_count = 1;
      } else {
        const bool has_static_element_count = loom_type_static_element_count(
            source_result_type, &out_evaluation->source_element_count);
        IREE_ASSERT(has_static_element_count &&
                    out_evaluation->source_element_count >= 1 &&
                    out_evaluation->source_element_count <=
                        descriptor->packet_lane_count);
      }
      IREE_RETURN_IF_ERROR(loom_math_evaluation_import_packet(
          out_evaluation, operands[0], &out_evaluation->input));
      if (op->operand_count >= 2) {
        IREE_RETURN_IF_ERROR(loom_math_evaluation_import_packet(
            out_evaluation, operands[1], &out_evaluation->secondary_input));
      }
      return iree_ok_status();
    }
  }
  IREE_ASSERT_UNREACHABLE("math recipe selected unknown evaluation kind");
  IREE_BUILTIN_UNREACHABLE();
}

static iree_status_t loom_math_evaluation_build_zero(
    loom_math_evaluation_t* evaluation, loom_type_t type,
    loom_value_id_t* inout_value) {
  if (*inout_value != LOOM_VALUE_ID_INVALID) {
    return iree_ok_status();
  }
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_splatf_build(
      &evaluation->rewriter->builder, 0.0, type, evaluation->location, &op));
  *inout_value = loom_vector_splatf_result(op);
  return iree_ok_status();
}

static iree_status_t loom_math_evaluation_materialize_product(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* value) {
  if (value->product != LOOM_VALUE_ID_INVALID) {
    return iree_ok_status();
  }
  loom_builder_t* builder = &evaluation->rewriter->builder;
  loom_value_id_t narrow = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_cast(
      builder, evaluation->descriptor.conversion.product_flags,
      value->accumulator, evaluation->value_type, evaluation->product_type,
      evaluation->location, &narrow));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_zero(
      evaluation, evaluation->product_type, &evaluation->zero_product));
  loom_op_t* interleave_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_interleave_build(
      builder, 0, narrow, evaluation->zero_product,
      evaluation->paired_product_type, evaluation->location, &interleave_op));
  value->product = loom_vector_interleave_result(interleave_op);
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_export(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* value, loom_value_id_t* out_value) {
  if (evaluation->descriptor.kind == LOOM_TARGET_MATH_EVALUATION_SOURCE) {
    *out_value = value->accumulator;
    return iree_ok_status();
  }
  if (evaluation->descriptor.kind == LOOM_TARGET_MATH_EVALUATION_WIDENED) {
    return loom_math_evaluation_build_cast(
        &evaluation->rewriter->builder,
        evaluation->descriptor.conversion.result_flags, value->accumulator,
        evaluation->value_type, evaluation->source_result_type,
        evaluation->location, out_value);
  }

  loom_builder_t* builder = &evaluation->rewriter->builder;
  const loom_scalar_type_t source_element =
      loom_type_element_type(evaluation->source_result_type);
  if (loom_type_is_scalar(evaluation->source_result_type)) {
    loom_value_id_t packet = value->accumulator;
    loom_type_t packet_type = evaluation->value_type;
    if (source_element != evaluation->descriptor.accumulator_element_type) {
      packet_type = loom_math_evaluation_packet_type(
          source_element, evaluation->descriptor.packet_lane_count);
      IREE_RETURN_IF_ERROR(loom_math_evaluation_build_cast(
          builder, evaluation->descriptor.conversion.result_flags,
          value->accumulator, evaluation->value_type, packet_type,
          evaluation->location, &packet));
    }
    const int64_t static_index = 0;
    loom_op_t* extract_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_extract_build(
        builder, packet, NULL, 0, &static_index, 1,
        evaluation->source_result_type, evaluation->location, &extract_op));
    *out_value = loom_vector_extract_result(extract_op);
    return iree_ok_status();
  }

  loom_value_id_t flat_value = value->accumulator;
  loom_type_t flat_value_type = evaluation->value_type;
  if (evaluation->source_element_count !=
      evaluation->descriptor.packet_lane_count) {
    flat_value_type = loom_math_evaluation_packet_type(
        evaluation->descriptor.accumulator_element_type,
        evaluation->source_element_count);
    const int64_t static_offset = 0;
    loom_op_t* slice_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_slice_build(
        builder, flat_value, NULL, 0, &static_offset, 1, flat_value_type,
        evaluation->location, &slice_op));
    flat_value = loom_vector_slice_result(slice_op);
  }

  const loom_type_t flat_source_type = loom_math_evaluation_packet_type(
      source_element, evaluation->source_element_count);
  loom_value_id_t flat_source = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_cast(
      builder, evaluation->descriptor.conversion.result_flags, flat_value,
      flat_value_type, flat_source_type, evaluation->location, &flat_source));
  return loom_math_evaluation_reshape(builder, flat_source, flat_source_type,
                                      evaluation->source_result_type,
                                      evaluation->location, out_value);
}

iree_status_t loom_math_evaluation_build_i32_constant(
    loom_math_evaluation_t* evaluation, int32_t value,
    loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(evaluation->lane_ops->constanti(
      &evaluation->rewriter->builder, value,
      loom_math_evaluation_type_with_element(evaluation->value_type,
                                             LOOM_SCALAR_TYPE_I32),
      evaluation->location, &op));
  *out_value = loom_op_results(op)[0];
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_build_constant(
    loom_math_evaluation_t* evaluation, double value,
    loom_math_evaluation_value_t* out_value) {
  if (isnan(value)) {
    // Semantic math recipes promise a canonical arithmetic NaN, not the host
    // compiler's implementation-defined NAN sign or payload.
    value = iree_math_f64_canonical_nan();
  }
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(evaluation->lane_ops->constantf(
      &evaluation->rewriter->builder, value, evaluation->value_type,
      evaluation->location, &op));
  if (evaluation->matrix.rows != LOOM_VALUE_ID_INVALID) {
    const loom_vector_fragment_build_flags_t flags =
        evaluation->matrix.blocks == LOOM_VALUE_ID_INVALID
            ? 0
            : LOOM_VECTOR_FRAGMENT_BUILD_FLAG_HAS_BLOCKS;
    IREE_RETURN_IF_ERROR(loom_vector_fragment_build(
        &evaluation->rewriter->builder, flags, evaluation->matrix.role,
        loom_op_results(op)[0], evaluation->matrix.blocks,
        evaluation->matrix.rows, evaluation->matrix.columns, NULL, 0, NULL, 0,
        evaluation->value_type, evaluation->location, &op));
  }
  *out_value = loom_math_evaluation_value_from_id(loom_op_results(op)[0]);
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_build_unary(
    loom_math_evaluation_t* evaluation,
    loom_math_evaluation_unary_op_t unary_op,
    const loom_math_evaluation_value_t* input,
    loom_math_evaluation_value_t* out_value) {
  loom_math_evaluation_unary_build_fn_t build = NULL;
  switch (unary_op) {
    case LOOM_MATH_EVALUATION_UNARY_NEGF:
      build = evaluation->lane_ops->negf;
      break;
    case LOOM_MATH_EVALUATION_UNARY_ABSF:
      build = evaluation->lane_ops->absf;
      break;
    case LOOM_MATH_EVALUATION_UNARY_EXP2F:
      build = evaluation->lane_ops->exp2f;
      break;
    case LOOM_MATH_EVALUATION_UNARY_LOG2F:
      build = evaluation->lane_ops->log2f;
      break;
    case LOOM_MATH_EVALUATION_UNARY_SINTURNSF:
      build = evaluation->lane_ops->sinturnsf;
      break;
    case LOOM_MATH_EVALUATION_UNARY_COSTURNSF:
      build = evaluation->lane_ops->costurnsf;
      break;
    case LOOM_MATH_EVALUATION_UNARY_LOGISTICF:
      build = evaluation->lane_ops->logisticf;
      break;
    case LOOM_MATH_EVALUATION_UNARY_TANHF:
      build = evaluation->lane_ops->tanhf;
      break;
    case LOOM_MATH_EVALUATION_UNARY_SQRTF:
      build = evaluation->lane_ops->sqrtf;
      break;
    case LOOM_MATH_EVALUATION_UNARY_RSQRTF:
      build = evaluation->lane_ops->rsqrtf;
      break;
    case LOOM_MATH_EVALUATION_UNARY_SINF:
      build = evaluation->lane_ops->sinf;
      break;
    case LOOM_MATH_EVALUATION_UNARY_COSF:
      build = evaluation->lane_ops->cosf;
      break;
    case LOOM_MATH_EVALUATION_UNARY_ROUNDEVENF:
      build = evaluation->lane_ops->roundevenf;
      break;
  }
  IREE_ASSERT(build != NULL);
  uint8_t recipe_fastmath_flags =
      evaluation->recipe_fastmath_flags & LOOM_TARGET_MATH_FASTMATH_FLAG_AFN;
  if (unary_op == LOOM_MATH_EVALUATION_UNARY_RSQRTF) {
    recipe_fastmath_flags |=
        evaluation->recipe_fastmath_flags & LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP;
  }
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(build(&evaluation->rewriter->builder,
                             evaluation->fastmath_flags | recipe_fastmath_flags,
                             input->accumulator, evaluation->value_type,
                             evaluation->location, &op));
  *out_value = loom_math_evaluation_value_from_id(loom_op_results(op)[0]);
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_build_sqrt_or_nan(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* input,
    loom_math_evaluation_value_t* out_value) {
  loom_math_evaluation_value_t root;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_SQRTF, input, &root));
  if (!evaluation->rewriter->math_policy->sqrt_negative_is_undefined) {
    *out_value = root;
    return iree_ok_status();
  }
  loom_math_evaluation_value_t zero, nan_value;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, 0.0, &zero));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, NAN, &nan_value));
  loom_value_id_t in_domain;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_ordered_greater_equal(
      evaluation, input, &zero, &in_domain));
  return loom_math_evaluation_build_select(evaluation, in_domain, &root,
                                           &nan_value, out_value);
}

static iree_status_t loom_math_evaluation_build_grouped_product(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* lhs,
    loom_math_evaluation_value_t* rhs, loom_value_id_t accumulator,
    loom_math_evaluation_value_t* out_value) {
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_materialize_product(evaluation, lhs));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_materialize_product(evaluation, rhs));
  loom_op_t* dot_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_dot2f_build(
      &evaluation->rewriter->builder, lhs->product, rhs->product, accumulator,
      evaluation->value_type, evaluation->location, &dot_op));
  *out_value =
      loom_math_evaluation_value_from_id(loom_vector_dot2f_result(dot_op));
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_call(
    loom_math_evaluation_t* evaluation, loom_symbol_ref_t callee,
    const loom_value_id_t* operands, uint16_t operand_count,
    loom_math_evaluation_value_t* out_value) {
  loom_op_t* call = NULL;
  IREE_RETURN_IF_ERROR(loom_func_call_build(
      &evaluation->rewriter->builder,
      LOOM_FUNC_CALL_BUILD_FLAG_HAS_EFFECT_CONTRACT,
      loom_math_is_callable_packet(evaluation)
          ? LOOM_CALLABLE_EFFECT_CONTRACT_PURE
          : LOOM_CALLABLE_EFFECT_CONTRACT_READONLY,
      0, 0, callee, operands, operand_count, &evaluation->value_type, 1, NULL,
      0, evaluation->location, &call));
  *out_value = loom_math_evaluation_value_from_id(loom_op_results(call)[0]);
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_build_binary(
    loom_math_evaluation_t* evaluation,
    loom_math_evaluation_binary_op_t binary_op,
    loom_math_evaluation_value_t* lhs, loom_math_evaluation_value_t* rhs,
    loom_math_evaluation_value_t* out_value) {
  if (evaluation->scalar_arithmetic &&
      binary_op <= LOOM_MATH_EVALUATION_BINARY_MULF) {
    loom_value_id_t operands[] = {lhs->accumulator, rhs->accumulator};
    if (binary_op == LOOM_MATH_EVALUATION_BINARY_SUBF) {
      loom_math_evaluation_value_t negative;
      IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
          evaluation, LOOM_MATH_EVALUATION_UNARY_NEGF, rhs, &negative));
      operands[1] = negative.accumulator;
    }
    const loom_symbol_ref_t callee =
        binary_op == LOOM_MATH_EVALUATION_BINARY_MULF
            ? evaluation->scalar_arithmetic->multiply
            : evaluation->scalar_arithmetic->add;
    return loom_math_evaluation_call(evaluation, callee, operands, 2,
                                     out_value);
  }
  if (binary_op == LOOM_MATH_EVALUATION_BINARY_MULF &&
      loom_math_packet_uses_split_products(evaluation)) {
    return loom_math_packet_split_product(evaluation, *lhs, *rhs, out_value);
  }
  if (binary_op == LOOM_MATH_EVALUATION_BINARY_MULF &&
      evaluation->descriptor.kind ==
          LOOM_TARGET_MATH_EVALUATION_GROUPED_PRODUCT) {
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_zero(
        evaluation, evaluation->value_type, &evaluation->zero_accumulator));
    return loom_math_evaluation_build_grouped_product(
        evaluation, lhs, rhs, evaluation->zero_accumulator, out_value);
  }

  loom_math_evaluation_binary_build_fn_t build = NULL;
  uint8_t fastmath_flags = evaluation->fastmath_flags;
  switch (binary_op) {
    case LOOM_MATH_EVALUATION_BINARY_ADDF:
      build = evaluation->lane_ops->addf;
      break;
    case LOOM_MATH_EVALUATION_BINARY_SUBF:
      build = evaluation->lane_ops->subf;
      break;
    case LOOM_MATH_EVALUATION_BINARY_MULF:
      build = evaluation->lane_ops->mulf;
      break;
    case LOOM_MATH_EVALUATION_BINARY_DIVF:
      build = evaluation->lane_ops->divf;
      fastmath_flags |= evaluation->recipe_fastmath_flags;
      break;
    case LOOM_MATH_EVALUATION_BINARY_COPYSIGNF:
      build = evaluation->lane_ops->copysignf;
      break;
  }
  IREE_ASSERT(build != NULL);
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(build(
      &evaluation->rewriter->builder, fastmath_flags, lhs->accumulator,
      rhs->accumulator, evaluation->value_type, evaluation->location, &op));
  *out_value = loom_math_evaluation_value_from_id(loom_op_results(op)[0]);
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_build_bounded_ratio(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t numerator,
    loom_math_evaluation_value_t denominator,
    loom_math_evaluation_value_t* out_value) {
  if (!loom_math_is_callable_packet(evaluation)) {
    return loom_math_evaluation_build_binary(
        evaluation, LOOM_MATH_EVALUATION_BINARY_DIVF, &numerator, &denominator,
        out_value);
  }
  loom_math_evaluation_value_t inverse;
  IREE_RETURN_IF_ERROR(loom_math_packet_reciprocal(
      evaluation, denominator, LOOM_MATH_PACKET_RECIPROCAL_NORMAL, &inverse));
  return loom_math_evaluation_build_binary(evaluation,
                                           LOOM_MATH_EVALUATION_BINARY_MULF,
                                           &numerator, &inverse, out_value);
}

iree_status_t loom_math_evaluation_build_multiply_add(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* lhs,
    loom_math_evaluation_value_t* rhs,
    loom_math_evaluation_value_t* accumulator,
    loom_math_evaluation_value_t* out_value) {
  if (evaluation->scalar_arithmetic ||
      (loom_math_is_callable_packet(evaluation) &&
       !loom_math_packet_uses_split_products(evaluation))) {
    return loom_math_evaluation_build_fma(evaluation, lhs, rhs, accumulator,
                                          out_value);
  }
  loom_math_evaluation_t arithmetic = *evaluation;
  arithmetic.fastmath_flags |= LOOM_TARGET_MATH_FASTMATH_FLAG_CONTRACT;
  loom_math_evaluation_value_t product;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      &arithmetic, LOOM_MATH_EVALUATION_BINARY_MULF, lhs, rhs, &product));
  return loom_math_evaluation_build_binary(&arithmetic,
                                           LOOM_MATH_EVALUATION_BINARY_ADDF,
                                           &product, accumulator, out_value);
}

iree_status_t loom_math_evaluation_build_strided_polynomial(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* argument,
    const double* coefficients, int coefficient_count, int stride,
    loom_math_evaluation_value_t* out_value) {
  int term = (coefficient_count - 1) * stride;
  // In a split dot product the last pair reuses the leading and residual
  // parts of the left operand. Keep that pair invariant between terms.
  const bool split = loom_math_packet_uses_split_products(evaluation);
  loom_math_evaluation_value_t* lhs = split ? argument : out_value;
  loom_math_evaluation_value_t* rhs = split ? out_value : argument;
  iree_status_t status = loom_math_evaluation_build_constant(
      evaluation, coefficients[term], out_value);
  while (term > 0 && iree_status_is_ok(status)) {
    loom_math_evaluation_value_t coefficient;
    term -= stride;
    status = loom_math_evaluation_build_constant(evaluation, coefficients[term],
                                                 &coefficient);
    if (iree_status_is_ok(status)) {
      status = loom_math_evaluation_build_multiply_add(evaluation, lhs, rhs,
                                                       &coefficient, out_value);
    }
  }
  return status;
}

iree_status_t loom_math_evaluation_build_fma(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* lhs,
    loom_math_evaluation_value_t* rhs,
    const loom_math_evaluation_value_t* accumulator,
    loom_math_evaluation_value_t* out_value) {
  if (evaluation->scalar_arithmetic) {
    const loom_value_id_t operands[] = {lhs->accumulator, rhs->accumulator,
                                        accumulator->accumulator};
    return loom_math_evaluation_call(
        evaluation, evaluation->scalar_arithmetic->fused_multiply_add, operands,
        IREE_ARRAYSIZE(operands), out_value);
  }
  if (evaluation->descriptor.kind ==
      LOOM_TARGET_MATH_EVALUATION_GROUPED_PRODUCT) {
    return loom_math_evaluation_build_grouped_product(
        evaluation, lhs, rhs, accumulator->accumulator, out_value);
  }
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(evaluation->lane_ops->fmaf(
      &evaluation->rewriter->builder, evaluation->fastmath_flags,
      lhs->accumulator, rhs->accumulator, accumulator->accumulator,
      evaluation->value_type, evaluation->location, &op));
  *out_value = loom_math_evaluation_value_from_id(loom_op_results(op)[0]);
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_build_clamp(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* value,
    double lower, double upper, loom_math_evaluation_value_t* out_value) {
  loom_math_evaluation_value_t lower_value;
  loom_math_evaluation_value_t upper_value;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, lower, &lower_value));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, upper, &upper_value));
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(evaluation->lane_ops->clampf(
      &evaluation->rewriter->builder,
      loom_math_evaluation_clampf_mode(evaluation->fastmath_flags),
      evaluation->fastmath_flags, value->accumulator, lower_value.accumulator,
      upper_value.accumulator, evaluation->value_type, evaluation->location,
      &op));
  *out_value = loom_math_evaluation_value_from_id(loom_op_results(op)[0]);
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_build_integral_scale(
    loom_math_evaluation_t* evaluation,
    loom_math_evaluation_value_t significand,
    loom_math_evaluation_value_t exponent,
    loom_math_evaluation_value_t* out_value) {
  const loom_type_t type = evaluation->value_type;
  const loom_type_t integer_type =
      loom_math_evaluation_type_with_element(type, LOOM_SCALAR_TYPE_I32);
  const bool vector = loom_type_is_vector(type);
  loom_op_t* integer = NULL;
  IREE_RETURN_IF_ERROR(
      (vector ? loom_vector_fptosi_build : loom_scalar_fptosi_build)(
          &evaluation->rewriter->builder, exponent.accumulator, type,
          integer_type, evaluation->location, &integer));
  loom_op_t* scaled = NULL;
  IREE_RETURN_IF_ERROR(
      (vector ? loom_vector_ldexpf_build : loom_scalar_ldexpf_build)(
          &evaluation->rewriter->builder, significand.accumulator,
          loom_op_results(integer)[0], type, evaluation->location, &scaled));
  *out_value = loom_math_evaluation_value_from_id(loom_op_results(scaled)[0]);
  return iree_ok_status();
}

static iree_status_t loom_math_evaluation_build_comparison(
    loom_math_evaluation_t* evaluation, uint8_t predicate,
    const loom_math_evaluation_value_t* lhs,
    const loom_math_evaluation_value_t* rhs, loom_value_id_t* out_value) {
  const loom_type_t mask_type = loom_math_evaluation_type_with_element(
      evaluation->value_type, LOOM_SCALAR_TYPE_I1);
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(evaluation->lane_ops->cmpf(
      &evaluation->rewriter->builder, evaluation->fastmath_flags, predicate,
      lhs->accumulator, rhs->accumulator, evaluation->value_type, mask_type,
      evaluation->location, &op));
  *out_value = loom_op_results(op)[0];
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_build_ordered_greater_equal(
    loom_math_evaluation_t* evaluation, const loom_math_evaluation_value_t* lhs,
    const loom_math_evaluation_value_t* rhs, loom_value_id_t* out_value) {
  return loom_math_evaluation_build_comparison(
      evaluation, evaluation->lane_ops->cmpf_ordered_greater_equal_predicate,
      lhs, rhs, out_value);
}

iree_status_t loom_math_evaluation_build_ordered_greater(
    loom_math_evaluation_t* evaluation, const loom_math_evaluation_value_t* lhs,
    const loom_math_evaluation_value_t* rhs, loom_value_id_t* out_value) {
  const uint8_t predicate = loom_type_is_vector(evaluation->value_type)
                                ? LOOM_VECTOR_CMPF_PREDICATE_OGT
                                : LOOM_SCALAR_CMPF_PREDICATE_OGT;
  return loom_math_evaluation_build_comparison(evaluation, predicate, lhs, rhs,
                                               out_value);
}

iree_status_t loom_math_evaluation_build_ordered_equal(
    loom_math_evaluation_t* evaluation, const loom_math_evaluation_value_t* lhs,
    const loom_math_evaluation_value_t* rhs, loom_value_id_t* out_value) {
  return loom_math_evaluation_build_comparison(
      evaluation, evaluation->lane_ops->cmpf_ordered_equal_predicate, lhs, rhs,
      out_value);
}

// The recipes manipulating IEEE encodings evaluate in binary32 or binary64.
static loom_type_t loom_math_evaluation_encoding_type(
    const loom_math_evaluation_t* evaluation) {
  return loom_math_evaluation_type_with_element(
      evaluation->value_type,
      loom_type_element_type(evaluation->value_type) == LOOM_SCALAR_TYPE_F64
          ? LOOM_SCALAR_TYPE_I64
          : LOOM_SCALAR_TYPE_I32);
}

static iree_status_t loom_math_evaluation_bitcast(
    loom_math_evaluation_t* evaluation, loom_value_id_t input,
    loom_type_t source_type, loom_type_t result_type,
    loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR((loom_type_is_vector(source_type)
                            ? loom_vector_bitcast_build
                            : loom_scalar_bitcast_build)(
      &evaluation->rewriter->builder, input, source_type, result_type,
      evaluation->location, &op));
  *out_value = loom_op_results(op)[0];
  return iree_ok_status();
}

typedef iree_status_t (*loom_math_evaluation_integer_binary_fn_t)(
    loom_builder_t*, loom_value_id_t, loom_value_id_t, loom_type_t,
    loom_location_id_t, loom_op_t**);

static iree_status_t loom_math_evaluation_encoding_binary(
    loom_math_evaluation_t* evaluation, loom_type_t type, loom_value_id_t input,
    loom_math_evaluation_integer_binary_fn_t build, int64_t immediate,
    loom_value_id_t* out_value) {
  loom_builder_t* builder = &evaluation->rewriter->builder;
  loom_op_t* constant = NULL;
  IREE_RETURN_IF_ERROR(evaluation->lane_ops->constanti(
      builder, immediate, type, evaluation->location, &constant));
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(build(builder, input, loom_op_results(constant)[0], type,
                             evaluation->location, &op));
  *out_value = loom_op_results(op)[0];
  return iree_ok_status();
}

// frexp owns exact normalization, including subnormals on targets whose
// ordinary floating arithmetic flushes them. Keep that operation visible to
// target legalization instead of introducing another IEEE decoder here.
iree_status_t loom_math_evaluation_build_frexp(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* input,
    loom_math_evaluation_value_t* out_fraction, loom_value_id_t* out_exponent) {
  loom_builder_t* builder = &evaluation->rewriter->builder;
  const loom_type_t float_type = evaluation->value_type;
  const loom_type_t exponent_type =
      loom_math_evaluation_type_with_element(float_type, LOOM_SCALAR_TYPE_I32);
  const bool is_vector = loom_type_is_vector(float_type);
  loom_op_t* decomposed = NULL;
  if (is_vector) {
    const loom_type_t result_types[] = {float_type, exponent_type};
    IREE_RETURN_IF_ERROR(
        loom_vector_frexpf_build(builder, input->accumulator, result_types,
                                 evaluation->location, &decomposed));
  } else {
    IREE_RETURN_IF_ERROR(
        loom_scalar_frexpf_build(builder, input->accumulator, float_type,
                                 evaluation->location, &decomposed));
  }
  *out_fraction =
      loom_math_evaluation_value_from_id(loom_op_results(decomposed)[0]);
  *out_exponent = loom_op_results(decomposed)[1];
  return iree_ok_status();
}

// Truncating the low half of the significand makes the product of two heads
// exactly representable. Integer masks preserve signed zero and require no
// particular rounding mode or fused instruction on the target.
iree_status_t loom_math_evaluation_build_product_head(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* value,
    loom_math_evaluation_value_t* out_value) {
  const bool wide =
      loom_type_element_type(evaluation->value_type) == LOOM_SCALAR_TYPE_F64;
  return loom_math_evaluation_build_masked_encoding(
      evaluation, value, wide ? -INT64_C(134217728) : -INT64_C(4096),
      out_value);
}

iree_status_t loom_math_evaluation_build_normal_power_of_two(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* exponent,
    loom_math_evaluation_value_t* out_value) {
  const bool wide =
      loom_type_element_type(evaluation->value_type) == LOOM_SCALAR_TYPE_F64;
  // Adding an exact integer to 1.5*2^p puts it in the low significand bits.
  // Include the exponent bias in the same exact sum before shifting it into
  // the exponent field.
  loom_math_evaluation_value_t magic, biased;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_constant(
      evaluation, wide ? 0x1.8p52 + 1023 : 0x1.8p23 + 127, &magic));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_ADDF, exponent, &magic, &biased));
  return loom_math_evaluation_build_shifted_encoding(evaluation, &biased,
                                                     wide ? 52 : 23, out_value);
}

iree_status_t loom_math_evaluation_build_shifted_encoding(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* input, uint8_t count,
    loom_math_evaluation_value_t* out_value) {
  const loom_type_t type = loom_math_evaluation_encoding_type(evaluation);
  loom_value_id_t bits;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_bitcast(
      evaluation, input->accumulator, evaluation->value_type, type, &bits));
  loom_builder_t* builder = &evaluation->rewriter->builder;
  loom_op_t* shift = NULL;
  IREE_RETURN_IF_ERROR(evaluation->lane_ops->constanti(
      builder, count, type, evaluation->location, &shift));
  loom_op_t* encoded = NULL;
  IREE_RETURN_IF_ERROR((loom_type_is_vector(type) ? loom_vector_shli_build
                                                  : loom_scalar_shli_build)(
      builder, 0, bits, loom_op_results(shift)[0], type, evaluation->location,
      &encoded));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_bitcast(evaluation, loom_op_results(encoded)[0],
                                   type, evaluation->value_type, &bits));
  *out_value = loom_math_evaluation_value_from_id(bits);
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_build_subtract_encodings(
    loom_math_evaluation_t* evaluation, const loom_math_evaluation_value_t* lhs,
    const loom_math_evaluation_value_t* rhs,
    loom_math_evaluation_value_t* out_value) {
  const loom_type_t type = loom_math_evaluation_encoding_type(evaluation);
  loom_value_id_t left_bits, right_bits, result;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_bitcast(
      evaluation, lhs->accumulator, evaluation->value_type, type, &left_bits));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_bitcast(
      evaluation, rhs->accumulator, evaluation->value_type, type, &right_bits));
  loom_op_t* difference = NULL;
  IREE_RETURN_IF_ERROR((loom_type_is_vector(type) ? loom_vector_subi_build
                                                  : loom_scalar_subi_build)(
      &evaluation->rewriter->builder, 0, left_bits, right_bits, type,
      evaluation->location, &difference));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_bitcast(evaluation, loom_op_results(difference)[0],
                                   type, evaluation->value_type, &result));
  *out_value = loom_math_evaluation_value_from_id(result);
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_build_tiny_product(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* magnitude, double slope,
    loom_math_evaluation_value_t* out_value) {
  // The first normal binade has the same spacing as the subnormals.
  // Throughout both, the unsigned encoding is an exactly representable
  // count of that spacing. No floating operation consumes a subnormal.
  const loom_type_t type = evaluation->value_type;
  const loom_type_t word_type = loom_math_evaluation_encoding_type(evaluation);
  const bool vector = loom_type_is_vector(type);
  loom_builder_t* builder = &evaluation->rewriter->builder;
  loom_value_id_t bits;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_bitcast(
      evaluation, magnitude->accumulator, type, word_type, &bits));
  loom_op_t* counts = NULL;
  IREE_RETURN_IF_ERROR(
      (vector ? loom_vector_uitofp_build : loom_scalar_uitofp_build)(
          builder, bits, word_type, type, evaluation->location, &counts));
  loom_math_evaluation_value_t scaled =
      loom_math_evaluation_value_from_id(loom_op_results(counts)[0]);
  loom_math_evaluation_value_t factor;
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_build_constant(evaluation, slope, &factor));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &scaled, &factor, &scaled));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_unary(
      evaluation, LOOM_MATH_EVALUATION_UNARY_ROUNDEVENF, &scaled, &scaled));
  loom_op_t* rounded = NULL;
  IREE_RETURN_IF_ERROR(
      (vector ? loom_vector_fptoui_build : loom_scalar_fptoui_build)(
          builder, scaled.accumulator, type, word_type, evaluation->location,
          &rounded));
  loom_value_id_t result;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_bitcast(
      evaluation, loom_op_results(rounded)[0], word_type, type, &result));
  *out_value = loom_math_evaluation_value_from_id(result);
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_build_minimum_encoding(
    loom_math_evaluation_t* evaluation, const loom_math_evaluation_value_t* lhs,
    const loom_math_evaluation_value_t* rhs, bool is_signed,
    loom_math_evaluation_value_t* out_value) {
  const loom_type_t type = loom_math_evaluation_encoding_type(evaluation);
  const bool vector = loom_type_is_vector(type);
  loom_value_id_t left_bits, right_bits, result;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_bitcast(
      evaluation, lhs->accumulator, evaluation->value_type, type, &left_bits));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_bitcast(
      evaluation, rhs->accumulator, evaluation->value_type, type, &right_bits));
  loom_math_evaluation_integer_binary_fn_t build =
      is_signed ? (vector ? loom_vector_minsi_build : loom_scalar_minsi_build)
                : (vector ? loom_vector_minui_build : loom_scalar_minui_build);
  loom_op_t* minimum = NULL;
  IREE_RETURN_IF_ERROR(build(&evaluation->rewriter->builder, left_bits,
                             right_bits, type, evaluation->location, &minimum));
  IREE_RETURN_IF_ERROR(
      loom_math_evaluation_bitcast(evaluation, loom_op_results(minimum)[0],
                                   type, evaluation->value_type, &result));
  *out_value = loom_math_evaluation_value_from_id(result);
  return iree_ok_status();
}

static iree_status_t loom_math_evaluation_transform_encoding(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* input,
    loom_math_evaluation_integer_binary_fn_t operation, int64_t operand,
    loom_math_evaluation_value_t* out_value) {
  const loom_type_t type = loom_math_evaluation_encoding_type(evaluation);
  loom_value_id_t bits, result;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_bitcast(
      evaluation, input->accumulator, evaluation->value_type, type, &bits));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_encoding_binary(
      evaluation, type, bits, operation, operand, &bits));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_bitcast(
      evaluation, bits, type, evaluation->value_type, &result));
  *out_value = loom_math_evaluation_value_from_id(result);
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_build_capped_magnitude(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* magnitude, double limit,
    loom_math_evaluation_value_t* out_value) {
  // Build the uniform limit directly in the integer domain. A bitcast of
  // a floating-point splat would require separate component legalization.
  const loom_type_t type = evaluation->value_type;
  const int64_t ceiling = loom_type_element_type(type) == LOOM_SCALAR_TYPE_F64
                              ? (int64_t)iree_math_f64_to_bits(limit)
                              : iree_math_f32_to_bits((float)limit);
  return loom_math_evaluation_transform_encoding(evaluation, magnitude,
                                                 loom_type_is_vector(type)
                                                     ? loom_vector_minui_build
                                                     : loom_scalar_minui_build,
                                                 ceiling, out_value);
}

iree_status_t loom_math_evaluation_build_masked_encoding(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* input, int64_t mask,
    loom_math_evaluation_value_t* out_value) {
  return loom_math_evaluation_transform_encoding(
      evaluation, input,
      loom_type_is_vector(evaluation->value_type) ? loom_vector_andi_build
                                                  : loom_scalar_andi_build,
      mask, out_value);
}

iree_status_t loom_math_evaluation_build_clamped_encoding(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* input, int64_t lower, int64_t upper,
    loom_math_evaluation_value_t* out_value) {
  const loom_type_t type = loom_math_evaluation_encoding_type(evaluation);
  const bool vector = loom_type_is_vector(type);
  loom_value_id_t bits, result;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_bitcast(
      evaluation, input->accumulator, evaluation->value_type, type, &bits));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_encoding_binary(
      evaluation, type, bits,
      vector ? loom_vector_maxsi_build : loom_scalar_maxsi_build, lower,
      &bits));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_encoding_binary(
      evaluation, type, bits,
      vector ? loom_vector_minsi_build : loom_scalar_minsi_build, upper,
      &bits));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_bitcast(
      evaluation, bits, type, evaluation->value_type, &result));
  *out_value = loom_math_evaluation_value_from_id(result);
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_build_preserved_zero(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* input,
    const loom_math_evaluation_value_t* signed_zero,
    loom_math_evaluation_value_t* out_value) {
  const int32_t bit_width =
      loom_scalar_type_bitwidth(loom_type_element_type(evaluation->value_type));
  const loom_scalar_type_t integer_element =
      bit_width == 8    ? LOOM_SCALAR_TYPE_I8
      : bit_width == 16 ? LOOM_SCALAR_TYPE_I16
      : bit_width == 32 ? LOOM_SCALAR_TYPE_I32
                        : LOOM_SCALAR_TYPE_I64;
  const loom_type_t integer_type = loom_math_evaluation_type_with_element(
      evaluation->value_type, integer_element);
  const loom_type_t mask_type = loom_math_evaluation_type_with_element(
      evaluation->value_type, LOOM_SCALAR_TYPE_I1);
  loom_builder_t* builder = &evaluation->rewriter->builder;
  loom_op_t* mask_op = NULL;
  IREE_RETURN_IF_ERROR(evaluation->lane_ops->constanti(
      builder, (int64_t)((UINT64_C(1) << (bit_width - 1)) - 1), integer_type,
      evaluation->location, &mask_op));
  loom_op_t* zero_op = NULL;
  IREE_RETURN_IF_ERROR(evaluation->lane_ops->constanti(
      builder, 0, integer_type, evaluation->location, &zero_op));
  const bool vector = loom_type_is_vector(evaluation->value_type);
  loom_value_id_t bits, zero_bits, result;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_bitcast(
      evaluation, input->accumulator, evaluation->value_type, integer_type,
      &bits));
  loom_op_t *magnitude = NULL, *condition = NULL, *selected = NULL;
  IREE_RETURN_IF_ERROR(
      (vector ? loom_vector_andi_build : loom_scalar_andi_build)(
          builder, bits, loom_op_results(mask_op)[0], integer_type,
          evaluation->location, &magnitude));
  if (vector) {
    IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
        builder, LOOM_VECTOR_CMPI_PREDICATE_EQ, loom_op_results(magnitude)[0],
        loom_op_results(zero_op)[0], integer_type, mask_type,
        evaluation->location, &condition));
  } else {
    IREE_RETURN_IF_ERROR(loom_scalar_cmpi_build(
        builder, LOOM_SCALAR_CMPI_PREDICATE_EQ, loom_op_results(magnitude)[0],
        loom_op_results(zero_op)[0], evaluation->location, &condition));
  }
  IREE_RETURN_IF_ERROR(loom_math_evaluation_bitcast(
      evaluation, signed_zero->accumulator, evaluation->value_type,
      integer_type, &zero_bits));
  IREE_RETURN_IF_ERROR(evaluation->lane_ops->select(
      builder, loom_op_results(condition)[0], zero_bits, bits, integer_type,
      evaluation->location, &selected));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_bitcast(
      evaluation, loom_op_results(selected)[0], integer_type,
      evaluation->value_type, &result));
  *out_value = loom_math_evaluation_value_from_id(result);
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_build_finite_result(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* finite_result,
    loom_math_evaluation_value_t* out_value) {
  loom_builder_t* builder = &evaluation->rewriter->builder;
  loom_op_t* finite = NULL;
  if (loom_type_is_vector(evaluation->value_type)) {
    const loom_type_t mask_type = loom_math_evaluation_type_with_element(
        evaluation->value_type, LOOM_SCALAR_TYPE_I1);
    IREE_RETURN_IF_ERROR(
        loom_vector_isfinitef_build(builder, evaluation->input.accumulator,
                                    mask_type, evaluation->location, &finite));
  } else {
    IREE_RETURN_IF_ERROR(loom_scalar_isfinitef_build(
        builder, evaluation->input.accumulator, evaluation->location, &finite));
  }
  const loom_type_t integer_type =
      loom_math_evaluation_encoding_type(evaluation);
  const int64_t nan_bits =
      loom_type_element_type(integer_type) == LOOM_SCALAR_TYPE_I64
          ? IREE_MATH_F64_CANONICAL_NAN
          : IREE_MATH_F32_CANONICAL_NAN;
  loom_op_t* nan = NULL;
  IREE_RETURN_IF_ERROR(evaluation->lane_ops->constanti(
      builder, nan_bits, integer_type, evaluation->location, &nan));
  loom_value_id_t bits, result;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_bitcast(
      evaluation, finite_result->accumulator, evaluation->value_type,
      integer_type, &bits));
  loom_op_t* selected = NULL;
  IREE_RETURN_IF_ERROR(evaluation->lane_ops->select(
      builder, loom_op_results(finite)[0], bits, loom_op_results(nan)[0],
      integer_type, evaluation->location, &selected));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_bitcast(
      evaluation, loom_op_results(selected)[0], integer_type,
      evaluation->value_type, &result));
  *out_value = loom_math_evaluation_value_from_id(result);
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_build_magnitude_interval(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* input, double minimum, double maximum,
    loom_value_id_t* out_condition) {
  const bool wide =
      loom_type_element_type(evaluation->value_type) == LOOM_SCALAR_TYPE_F64;
  const int64_t lower = wide ? (int64_t)iree_math_f64_to_bits(minimum)
                             : iree_math_f32_to_bits((float)minimum);
  const int64_t upper = wide ? (int64_t)iree_math_f64_to_bits(maximum)
                             : iree_math_f32_to_bits((float)maximum);
  loom_builder_t* builder = &evaluation->rewriter->builder;
  const bool is_scalar_condition = loom_type_is_scalar(evaluation->value_type);
  const loom_type_t integer_type =
      loom_math_evaluation_encoding_type(evaluation);
  const loom_type_t mask_type = loom_math_evaluation_type_with_element(
      evaluation->value_type, LOOM_SCALAR_TYPE_I1);
  loom_op_t* minimum_op = NULL;
  if (lower) {
    IREE_RETURN_IF_ERROR(evaluation->lane_ops->constanti(
        builder, lower, integer_type, evaluation->location, &minimum_op));
  }
  loom_op_t* span_op = NULL;
  IREE_RETURN_IF_ERROR(evaluation->lane_ops->constanti(
      builder, upper - lower, integer_type, evaluation->location, &span_op));

  loom_value_id_t bits;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_bitcast(
      evaluation, input->accumulator, evaluation->value_type, integer_type,
      &bits));
  if (lower) {
    loom_op_t* offset_op = NULL;
    IREE_RETURN_IF_ERROR(
        (is_scalar_condition ? loom_scalar_subi_build : loom_vector_subi_build)(
            builder, 0, bits, loom_op_results(minimum_op)[0], integer_type,
            evaluation->location, &offset_op));
    bits = loom_op_results(offset_op)[0];
  }
  loom_op_t* condition_op = NULL;
  if (is_scalar_condition) {
    IREE_RETURN_IF_ERROR(loom_scalar_cmpi_build(
        builder, LOOM_SCALAR_CMPI_PREDICATE_ULE, bits,
        loom_op_results(span_op)[0], evaluation->location, &condition_op));
  } else {
    IREE_RETURN_IF_ERROR(
        loom_vector_cmpi_build(builder, LOOM_VECTOR_CMPI_PREDICATE_ULE, bits,
                               loom_op_results(span_op)[0], integer_type,
                               mask_type, evaluation->location, &condition_op));
  }
  *out_condition = loom_op_results(condition_op)[0];
  return iree_ok_status();
}

iree_status_t loom_math_evaluation_build_finite_interval(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* input, double minimum,
    loom_value_id_t* out_condition) {
  const bool wide =
      loom_type_element_type(evaluation->value_type) == LOOM_SCALAR_TYPE_F64;
  return loom_math_evaluation_build_magnitude_interval(
      evaluation, input, minimum, wide ? DBL_MAX : FLT_MAX, out_condition);
}

iree_status_t loom_math_evaluation_build_select(
    loom_math_evaluation_t* evaluation, loom_value_id_t condition,
    const loom_math_evaluation_value_t* true_value,
    const loom_math_evaluation_value_t* false_value,
    loom_math_evaluation_value_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(evaluation->lane_ops->select(
      &evaluation->rewriter->builder, condition, true_value->accumulator,
      false_value->accumulator, evaluation->value_type, evaluation->location,
      &op));
  *out_value = loom_math_evaluation_value_from_id(loom_op_results(op)[0]);
  return iree_ok_status();
}
