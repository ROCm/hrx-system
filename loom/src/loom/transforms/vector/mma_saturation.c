// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/mma_saturation.h"

#include "loom/ir/module.h"
#include "loom/ir/scalar_type.h"
#include "loom/ops/vector/fragment.h"
#include "loom/ops/vector/ops.h"
#include "loom/util/fact_table.h"
#include "loom/util/numeric_format.h"

typedef struct loom_vector_mma_integer_t {
  // Width of each logical integer, independent of its storage word.
  int32_t width;
  // Unsigned interpretation of the logical operand.
  bool is_unsigned;
} loom_vector_mma_integer_t;

// Only plain integer payloads have a magnitude bound determined by their
// element format alone. Scales, offsets and codebooks change that bound.
static bool loom_vector_mma_integer_operand(
    loom_rewriter_t* rewriter, loom_value_id_t value,
    loom_vector_fragment_fact_t* out_fact,
    loom_vector_mma_integer_t* out_integer) {
  const loom_scalar_type_t element_type =
      loom_type_element_type(loom_module_value_type(rewriter->module, value));
  if (!loom_scalar_type_is_integer(element_type) ||
      !loom_vector_fragment_fact_query_value_facts(
          &rewriter->fact_table->context,
          loom_rewriter_value_facts(rewriter, value), out_fact) ||
      out_fact->auxiliary.present_keys != 0) {
    return false;
  }
  if (!iree_any_bit_set(out_fact->flags,
                        LOOM_VECTOR_FRAGMENT_FACT_FLAG_HAS_SCHEMA)) {
    *out_integer = (loom_vector_mma_integer_t){
        .width = loom_scalar_type_bitwidth(element_type),
    };
    return true;
  }
  const loom_value_fact_encoded_operand_schema_t schema =
      out_fact->encoded_operand;
  const loom_value_fact_encoded_operand_schema_t plain = {
      .element_format = schema.element_format,
      .payload_packing = schema.payload_packing,
      .payload_register_count = schema.payload_register_count,
      .payload_element_count = schema.payload_element_count,
  };
  const loom_numeric_format_info_t* format = NULL;
  if (!loom_value_fact_encoded_operand_schema_equal(schema, plain) ||
      !loom_numeric_format_info(schema.element_format, &format) ||
      (format->kind != LOOM_NUMERIC_FORMAT_KIND_SIGNED_INTEGER &&
       format->kind != LOOM_NUMERIC_FORMAT_KIND_UNSIGNED_INTEGER)) {
    return false;
  }
  *out_integer = (loom_vector_mma_integer_t){
      .width = format->storage_bit_count,
      .is_unsigned = format->kind == LOOM_NUMERIC_FORMAT_KIND_UNSIGNED_INTEGER,
  };
  return true;
}

static uint64_t loom_vector_mma_max_magnitude(loom_vector_mma_integer_t type) {
  return type.is_unsigned ? UINT64_MAX >> (64 - type.width)
                          : UINT64_C(1) << (type.width - 1);
}

typedef struct loom_vector_mma_saturation_plan_t {
  // Shape and interpretation retained by the result fragment.
  loom_vector_fragment_fact_t init;
  // Signed upper bound of a result lane. The lower bound is -1 - maximum.
  int64_t maximum;
  // Wider signed accumulator if the dot itself may wrap, otherwise NONE.
  loom_scalar_type_t wide_type;
  // Two unsigned inputs can only overflow toward the upper bound.
  bool nonnegative_dot;
} loom_vector_mma_saturation_plan_t;

static loom_contract_rejection_bits_t loom_vector_mma_plan_saturation(
    loom_rewriter_t* rewriter, const loom_op_t* op,
    loom_vector_mma_saturation_plan_t* out_plan) {
  loom_vector_fragment_fact_t input;
  loom_vector_mma_integer_t lhs, rhs, accumulator;
  if (!loom_vector_mma_integer_operand(rewriter, loom_vector_mma_lhs(op),
                                       &input, &lhs)) {
    return LOOM_CONTRACT_REJECTION_NUMERIC;
  }
  int64_t k_max = 0;
  if (!loom_value_facts_as_non_negative_i64_maximum(
          loom_rewriter_value_facts(
              rewriter, loom_vector_fragment_fact_column_value(input)),
          &k_max)) {
    return LOOM_CONTRACT_REJECTION_CAPABILITY;
  }
  const loom_value_id_t init = loom_vector_mma_init(op);
  const loom_scalar_type_t element_type =
      loom_type_element_type(loom_module_value_type(rewriter->module, init));
  if (!loom_vector_mma_integer_operand(rewriter, loom_vector_mma_rhs(op),
                                       &input, &rhs) ||
      !loom_vector_mma_integer_operand(rewriter, init, &out_plan->init,
                                       &accumulator) ||
      !loom_vector_fragment_fact_is_accumulator_like(out_plan->init) ||
      accumulator.is_unsigned || accumulator.width == 1 ||
      accumulator.width != loom_scalar_type_bitwidth(element_type)) {
    return LOOM_CONTRACT_REJECTION_NUMERIC;
  }
  out_plan->nonnegative_dot = lhs.is_unsigned && rhs.is_unsigned;
  const int64_t maximum = INT64_MAX >> (64 - accumulator.width);
  out_plan->maximum = maximum;
  const uint64_t lhs_limit = loom_vector_mma_max_magnitude(lhs);
  const uint64_t rhs_limit = loom_vector_mma_max_magnitude(rhs);
  // Dividing the available range avoids overflowing host arithmetic. A
  // wider lane must accommodate both the dot and the original addend.
  if ((uint64_t)k_max <= (uint64_t)maximum / lhs_limit / rhs_limit) {
    out_plan->wide_type = LOOM_SCALAR_TYPE_NONE;
  } else if (maximum < INT32_MAX &&
             (uint64_t)k_max <=
                 (uint64_t)(INT32_MAX - maximum) / lhs_limit / rhs_limit) {
    out_plan->wide_type = LOOM_SCALAR_TYPE_I32;
  } else if ((uint64_t)k_max <=
             (uint64_t)(INT64_MAX - maximum) / lhs_limit / rhs_limit) {
    out_plan->wide_type = LOOM_SCALAR_TYPE_I64;
  } else {
    return LOOM_CONTRACT_REJECTION_CAPABILITY;
  }
  return LOOM_CONTRACT_REJECTION_NONE;
}

loom_contract_rejection_bits_t loom_vector_mma_saturation_rejection_bits(
    loom_rewriter_t* rewriter, const loom_op_t* op) {
  loom_vector_mma_saturation_plan_t plan;
  return loom_vector_mma_plan_saturation(rewriter, op, &plan);
}

static iree_status_t loom_vector_mma_build_accumulator(
    loom_builder_t* builder, const loom_vector_fragment_fact_t* fact,
    loom_vector_role_t role, loom_value_id_t data, loom_type_t type,
    loom_location_id_t location, loom_value_id_t* out_result) {
  // The widened addend has a new lane width. The final fragment has the
  // original width and can retain the explicit result schema.
  const bool has_schema =
      role == LOOM_VECTOR_ROLE_RESULT &&
      iree_any_bit_set(fact->flags,
                       LOOM_VECTOR_FRAGMENT_FACT_FLAG_HAS_SCHEMA_VALUE);
  loom_named_value_t schema = {0};
  if (has_schema) {
    IREE_RETURN_IF_ERROR(loom_builder_intern_string(builder, IREE_SV("schema"),
                                                    &schema.name_id));
    schema.value_id = fact->schema_value_id;
  }
  loom_op_t* fragment = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_fragment_build(
      builder,
      fact->shape_rank == 3 ? LOOM_VECTOR_FRAGMENT_BUILD_FLAG_HAS_BLOCKS : 0,
      role, data, loom_vector_fragment_fact_block_value(*fact),
      loom_vector_fragment_fact_row_value(*fact),
      loom_vector_fragment_fact_column_value(*fact),
      has_schema ? &schema : NULL, has_schema ? 1 : 0, NULL, 0, type, location,
      &fragment));
  *out_result = loom_vector_fragment_result(fragment);
  return iree_ok_status();
}

// When the dot may wrap on its own, form the entire sum in a wider lane.
// Clipping partial sums could lose terms that later cancel.
static iree_status_t loom_vector_mma_widen_accumulation(
    loom_rewriter_t* rewriter, loom_op_t* op,
    const loom_vector_fragment_fact_t* fact, loom_type_t type,
    loom_scalar_type_t wide_element_type, int64_t maximum,
    loom_value_id_t* out_result) {
  loom_type_t wide_type = type;
  wide_type.header =
      loom_type_make_header(loom_type_kind(type), wide_element_type,
                            loom_type_rank(type), loom_type_flags(type));
  loom_builder_t* builder = &rewriter->builder;
  const loom_location_id_t location = op->location;
  loom_op_t* emitted = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_extsi_build(
      builder, loom_vector_mma_init(op), type, wide_type, location, &emitted));
  loom_value_id_t init = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_mma_build_accumulator(
      builder, fact, LOOM_VECTOR_ROLE_INIT, loom_vector_extsi_result(emitted),
      wide_type, location, &init));
  IREE_RETURN_IF_ERROR(loom_vector_mma_build(
      builder, loom_vector_mma_flags(op) & ~LOOM_VECTOR_MMAFLAGS_SATURATE,
      loom_vector_mma_lhs(op), loom_vector_mma_rhs(op), init, wide_type,
      location, &emitted));
  const loom_value_id_t sum = loom_vector_mma_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_splati_build(builder, -1 - maximum,
                                                wide_type, location, &emitted));
  IREE_RETURN_IF_ERROR(
      loom_vector_maxsi_build(builder, sum, loom_vector_splati_result(emitted),
                              wide_type, location, &emitted));
  const loom_value_id_t lower_bounded = loom_vector_maxsi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_splati_build(builder, maximum, wide_type,
                                                location, &emitted));
  IREE_RETURN_IF_ERROR(loom_vector_minsi_build(
      builder, lower_bounded, loom_vector_splati_result(emitted), wide_type,
      location, &emitted));
  IREE_RETURN_IF_ERROR(
      loom_vector_trunci_build(builder, loom_vector_minsi_result(emitted),
                               wide_type, type, location, &emitted));
  return loom_vector_mma_build_accumulator(
      builder, fact, LOOM_VECTOR_ROLE_RESULT,
      loom_vector_trunci_result(emitted), type, location, out_result);
}

iree_status_t loom_vector_mma_expand_saturation(loom_rewriter_t* rewriter,
                                                loom_op_t* op,
                                                loom_value_id_t* out_result) {
  *out_result = LOOM_VALUE_ID_INVALID;
  const loom_value_id_t lhs = loom_vector_mma_lhs(op);
  const loom_value_id_t rhs = loom_vector_mma_rhs(op);
  const loom_value_id_t init = loom_vector_mma_init(op);
  const loom_type_t type = loom_module_value_type(rewriter->module, init);
  loom_vector_mma_saturation_plan_t plan;
  if (loom_vector_mma_plan_saturation(rewriter, op, &plan) !=
      LOOM_CONTRACT_REJECTION_NONE) {
    return iree_ok_status();
  }
  if (plan.wide_type != LOOM_SCALAR_TYPE_NONE) {
    return loom_vector_mma_widen_accumulation(rewriter, op, &plan.init, type,
                                              plan.wide_type, plan.maximum,
                                              out_result);
  }

  loom_builder_t* builder = &rewriter->builder;
  const loom_location_id_t location = op->location;
  loom_op_t* emitted = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_mma_build(
      builder, loom_vector_mma_flags(op) & ~LOOM_VECTOR_MMAFLAGS_SATURATE, lhs,
      rhs, init, type, location, &emitted));
  const loom_value_id_t sum = loom_vector_mma_result(emitted);
  if (iree_any_bit_set(plan.init.flags,
                       LOOM_VECTOR_FRAGMENT_FACT_FLAG_ALL_ZERO)) {
    *out_result = sum;
    return iree_ok_status();
  }

  // The dot fits but init + dot can overflow. A nonnegative dot overflows
  // exactly when the wrapped sum is smaller than init. A negative dot
  // underflows exactly when that comparison is false.
  loom_type_t predicate_type = type;
  predicate_type.header =
      loom_type_make_header(loom_type_kind(type), LOOM_SCALAR_TYPE_I1,
                            loom_type_rank(type), loom_type_flags(type));
  IREE_RETURN_IF_ERROR(
      loom_vector_cmpi_build(builder, LOOM_VECTOR_CMPI_PREDICATE_SLT, sum, init,
                             type, predicate_type, location, &emitted));
  const loom_value_id_t smaller = loom_vector_cmpi_result(emitted);
  IREE_RETURN_IF_ERROR(loom_vector_splati_build(builder, plan.maximum, type,
                                                location, &emitted));
  IREE_RETURN_IF_ERROR(loom_vector_select_build(
      builder, smaller, loom_vector_splati_result(emitted), sum, type, location,
      &emitted));
  loom_value_id_t clamped = loom_vector_select_result(emitted);
  if (!plan.nonnegative_dot) {
    // Modular subtraction recovers the exact signed dot even if intermediate
    // terms overflowed and canceled. Two unsigned operands need no sign test.
    IREE_RETURN_IF_ERROR(loom_vector_subi_build(
        builder, /*instance_flags=*/0, sum, init, type, location, &emitted));
    const loom_value_id_t dot = loom_vector_subi_result(emitted);
    IREE_RETURN_IF_ERROR(
        loom_vector_splati_build(builder, 0, type, location, &emitted));
    IREE_RETURN_IF_ERROR(
        loom_vector_cmpi_build(builder, LOOM_VECTOR_CMPI_PREDICATE_SLT, dot,
                               loom_vector_splati_result(emitted), type,
                               predicate_type, location, &emitted));
    const loom_value_id_t negative = loom_vector_cmpi_result(emitted);
    IREE_RETURN_IF_ERROR(loom_vector_splati_build(builder, -1 - plan.maximum,
                                                  type, location, &emitted));
    IREE_RETURN_IF_ERROR(loom_vector_select_build(
        builder, smaller, sum, loom_vector_splati_result(emitted), type,
        location, &emitted));
    IREE_RETURN_IF_ERROR(loom_vector_select_build(
        builder, negative, loom_vector_select_result(emitted), clamped, type,
        location, &emitted));
    clamped = loom_vector_select_result(emitted);
  }

  return loom_vector_mma_build_accumulator(builder, &plan.init,
                                           LOOM_VECTOR_ROLE_RESULT, clamped,
                                           type, location, out_result);
}
