// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/scalar/canonicalize.h"

#include "iree/base/internal/math.h"
#include "loom/ir/float_facts.h"
#include "loom/ir/module.h"
#include "loom/ops/elementwise_fold.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/power.h"
#include "loom/ops/scalar/combining.h"
#include "loom/ops/scalar/ops.h"
#include "loom/rewrite/rewriter.h"

//===----------------------------------------------------------------------===//
// Utilities
//===----------------------------------------------------------------------===//

static loom_type_t loom_scalar_single_result_type(loom_rewriter_t* rewriter,
                                                  const loom_op_t* op) {
  return loom_module_value_type(rewriter->module, loom_op_const_results(op)[0]);
}

static bool loom_scalar_op_has_no_instance_flags(const loom_op_t* op) {
  return op->instance_flags == 0;
}

static bool loom_scalar_query_exact_i64(loom_rewriter_t* rewriter,
                                        loom_value_id_t value_id,
                                        int64_t* out_value) {
  return loom_value_facts_as_exact_i64(
      loom_rewriter_value_facts(rewriter, value_id), out_value);
}

static bool loom_scalar_query_exact_raw_bits(loom_rewriter_t* rewriter,
                                             loom_value_id_t value_id,
                                             int32_t bit_count,
                                             uint64_t* out_bits) {
  return loom_value_facts_as_exact_raw_bits(
      loom_rewriter_value_facts(rewriter, value_id), bit_count, out_bits);
}

static bool loom_scalar_query_power_of_two_bits(loom_rewriter_t* rewriter,
                                                loom_value_id_t value_id,
                                                uint64_t* out_bits) {
  const loom_type_t type = loom_module_value_type(rewriter->module, value_id);
  const int32_t bit_count =
      loom_scalar_type_bitwidth(loom_type_element_type(type));
  return loom_value_facts_as_exact_raw_bits(
             loom_rewriter_value_facts(rewriter, value_id), bit_count,
             out_bits) &&
         *out_bits != 0 && (*out_bits & (*out_bits - 1)) == 0;
}

static bool loom_scalar_value_facts_are_exact_i64(loom_rewriter_t* rewriter,
                                                  loom_value_id_t value_id,
                                                  int64_t expected_value) {
  int64_t actual_value = 0;
  return loom_scalar_query_exact_i64(rewriter, value_id, &actual_value) &&
         actual_value == expected_value;
}

static bool loom_scalar_value_facts_are_non_negative(loom_rewriter_t* rewriter,
                                                     loom_value_id_t value_id) {
  return loom_value_facts_is_non_negative(
      loom_rewriter_value_facts(rewriter, value_id));
}

static bool loom_scalar_value_facts_are_non_zero(loom_rewriter_t* rewriter,
                                                 loom_value_id_t value_id) {
  return loom_value_facts_is_non_zero(
      loom_rewriter_value_facts(rewriter, value_id));
}

static bool loom_scalar_query_exact_float(loom_rewriter_t* rewriter,
                                          loom_value_id_t value_id,
                                          double* out_value) {
  loom_value_facts_t facts = loom_rewriter_value_facts(rewriter, value_id);
  loom_type_t type = loom_module_value_type(rewriter->module, value_id);
  return loom_type_is_scalar(type) &&
         loom_value_facts_as_exact_float(loom_type_element_type(type), facts,
                                         out_value);
}

static bool loom_scalar_value_facts_are_exact_float(loom_rewriter_t* rewriter,
                                                    loom_value_id_t value_id,
                                                    double expected_value) {
  double actual_value = 0.0;
  return loom_scalar_query_exact_float(rewriter, value_id, &actual_value) &&
         actual_value == expected_value;
}

static bool loom_scalar_fastmath_has_all(const loom_op_t* op, uint8_t flags) {
  return (op->instance_flags & flags) == flags;
}

static bool loom_scalar_type_is_i1(loom_type_t type) {
  return loom_type_is_scalar(type) &&
         loom_type_element_type(type) == LOOM_SCALAR_TYPE_I1;
}

static float loom_scalar_divide_f32(float lhs, float rhs) { return lhs / rhs; }
static double loom_scalar_divide_f64(double lhs, double rhs) {
  return lhs / rhs;
}

static iree_status_t loom_scalar_replace_single_result_with_value(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t replacement) {
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement,
                                                  1);
}

static iree_status_t loom_scalar_replace_single_result_with_i64_constant(
    loom_op_t* op, loom_rewriter_t* rewriter, int64_t value) {
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_value_id_t replacement = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_rewriter_build_constant(rewriter, loom_value_facts_exact_i64(value),
                                   loom_scalar_single_result_type(rewriter, op),
                                   op->location, &replacement));
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_scalar_replace_single_result_with_value(op, rewriter,
                                                      replacement);
}

static iree_status_t loom_scalar_replace_single_result_with_float_constant(
    loom_op_t* op, loom_rewriter_t* rewriter, double value) {
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_value_id_t replacement = LOOM_VALUE_ID_INVALID;
  loom_type_t result_type = loom_scalar_single_result_type(rewriter, op);
  IREE_RETURN_IF_ERROR(loom_rewriter_build_constant(
      rewriter,
      loom_value_facts_exact_float(loom_type_element_type(result_type), value),
      result_type, op->location, &replacement));
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_scalar_replace_single_result_with_value(op, rewriter,
                                                      replacement);
}

static iree_status_t loom_scalar_replace_mulf_with_negated_constant(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t input,
    double constant_value) {
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_type_t result_type = loom_scalar_single_result_type(rewriter, op);
  loom_scalar_type_t scalar_type = loom_type_element_type(result_type);

  loom_value_id_t negated_constant = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_rewriter_build_constant(
      rewriter, loom_value_facts_exact_float(scalar_type, -constant_value),
      result_type, op->location, &negated_constant));

  loom_op_t* replacement_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_mulf_build(
      &rewriter->builder, loom_scalar_mulf_fastmath(op), input,
      negated_constant, result_type, op->location, &replacement_op));
  loom_value_id_t replacement = loom_scalar_mulf_result(replacement_op);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_scalar_replace_single_result_with_value(op, rewriter,
                                                      replacement);
}

static iree_status_t loom_scalar_replace_divf_with_reciprocal_mulf(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t lhs,
    double divisor_value) {
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_type_t result_type = loom_scalar_single_result_type(rewriter, op);
  loom_scalar_type_t scalar_type = loom_type_element_type(result_type);

  loom_value_facts_t one_facts = loom_value_facts_exact_float(scalar_type, 1.0);
  loom_value_facts_t divisor_facts =
      loom_value_facts_exact_float(scalar_type, divisor_value);
  loom_value_facts_t reciprocal_facts = loom_value_facts_unknown();
  loom_value_facts_eval_float_binary(scalar_type, &one_facts, &divisor_facts,
                                     /*f32_fn=*/loom_scalar_divide_f32,
                                     /*f64_fn=*/loom_scalar_divide_f64,
                                     &reciprocal_facts);

  loom_value_id_t reciprocal = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_rewriter_build_constant(
      rewriter, reciprocal_facts, result_type, op->location, &reciprocal));

  loom_op_t* replacement_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_mulf_build(
      &rewriter->builder, loom_scalar_divf_fastmath(op), lhs, reciprocal,
      result_type, op->location, &replacement_op));
  loom_value_id_t replacement = loom_scalar_mulf_result(replacement_op);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_scalar_replace_single_result_with_value(op, rewriter,
                                                      replacement);
}

static iree_status_t loom_scalar_materialize_or_reuse_integer_constant(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t candidate,
    uint64_t raw_bits, loom_type_t type, loom_value_id_t* out_value_id) {
  // Unsigned intermediates preserve wrapping arithmetic even at 64 bits.
  // Normalize to the declared width, keeping logical i1's zero/one spelling.
  const int32_t bit_width =
      loom_scalar_type_bitwidth(loom_type_element_type(type));
  const loom_value_facts_t facts =
      bit_width == 1
          ? loom_value_facts_exact_i64(raw_bits & 1)
          : loom_value_facts_make_signed_raw_bits(raw_bits, bit_width);
  int64_t candidate_value = 0;
  if (candidate != LOOM_VALUE_ID_INVALID &&
      loom_scalar_query_exact_i64(rewriter, candidate, &candidate_value) &&
      candidate_value == facts.range_lo) {
    *out_value_id = candidate;
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(loom_rewriter_build_constant(
      rewriter, facts, type, op->location, out_value_id));
  return iree_ok_status();
}

static iree_status_t loom_scalar_replace_single_result_with_binary_op(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_op_kind_t kind,
    uint8_t instance_flags, loom_value_id_t lhs, loom_value_id_t rhs) {
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_type_t result_type = loom_scalar_single_result_type(rewriter, op);

  loom_op_t* replacement_op = NULL;
  switch (kind) {
    case LOOM_OP_SCALAR_ADDI: {
      IREE_RETURN_IF_ERROR(
          loom_scalar_addi_build(&rewriter->builder, instance_flags, lhs, rhs,
                                 result_type, op->location, &replacement_op));
      break;
    }
    case LOOM_OP_SCALAR_SUBI: {
      IREE_RETURN_IF_ERROR(
          loom_scalar_subi_build(&rewriter->builder, instance_flags, lhs, rhs,
                                 result_type, op->location, &replacement_op));
      break;
    }
    case LOOM_OP_SCALAR_MULI: {
      IREE_RETURN_IF_ERROR(
          loom_scalar_muli_build(&rewriter->builder, instance_flags, lhs, rhs,
                                 result_type, op->location, &replacement_op));
      break;
    }
    case LOOM_OP_SCALAR_DIVUI: {
      IREE_RETURN_IF_ERROR(loom_scalar_divui_build(&rewriter->builder, lhs, rhs,
                                                   result_type, op->location,
                                                   &replacement_op));
      break;
    }
    case LOOM_OP_SCALAR_REMUI: {
      IREE_RETURN_IF_ERROR(loom_scalar_remui_build(&rewriter->builder, lhs, rhs,
                                                   result_type, op->location,
                                                   &replacement_op));
      break;
    }
    case LOOM_OP_SCALAR_ADDF: {
      IREE_RETURN_IF_ERROR(
          loom_scalar_addf_build(&rewriter->builder, instance_flags, lhs, rhs,
                                 result_type, op->location, &replacement_op));
      break;
    }
    case LOOM_OP_SCALAR_MULF: {
      IREE_RETURN_IF_ERROR(
          loom_scalar_mulf_build(&rewriter->builder, instance_flags, lhs, rhs,
                                 result_type, op->location, &replacement_op));
      break;
    }
    case LOOM_OP_SCALAR_SHLI: {
      IREE_RETURN_IF_ERROR(
          loom_scalar_shli_build(&rewriter->builder, instance_flags, lhs, rhs,
                                 result_type, op->location, &replacement_op));
      break;
    }
    case LOOM_OP_SCALAR_SHRUI: {
      IREE_RETURN_IF_ERROR(loom_scalar_shrui_build(&rewriter->builder, lhs, rhs,
                                                   result_type, op->location,
                                                   &replacement_op));
      break;
    }
    case LOOM_OP_SCALAR_SHRSI: {
      IREE_RETURN_IF_ERROR(loom_scalar_shrsi_build(&rewriter->builder, lhs, rhs,
                                                   result_type, op->location,
                                                   &replacement_op));
      break;
    }
    case LOOM_OP_SCALAR_ANDI: {
      IREE_RETURN_IF_ERROR(loom_scalar_andi_build(&rewriter->builder, lhs, rhs,
                                                  result_type, op->location,
                                                  &replacement_op));
      break;
    }
    case LOOM_OP_SCALAR_ORI: {
      IREE_RETURN_IF_ERROR(loom_scalar_ori_build(&rewriter->builder, lhs, rhs,
                                                 result_type, op->location,
                                                 &replacement_op));
      break;
    }
    case LOOM_OP_SCALAR_XORI: {
      IREE_RETURN_IF_ERROR(loom_scalar_xori_build(&rewriter->builder, lhs, rhs,
                                                  result_type, op->location,
                                                  &replacement_op));
      break;
    }
    case LOOM_OP_SCALAR_ROTLI: {
      IREE_RETURN_IF_ERROR(loom_scalar_rotli_build(&rewriter->builder, lhs, rhs,
                                                   result_type, op->location,
                                                   &replacement_op));
      break;
    }
    case LOOM_OP_SCALAR_ROTRI: {
      IREE_RETURN_IF_ERROR(loom_scalar_rotri_build(&rewriter->builder, lhs, rhs,
                                                   result_type, op->location,
                                                   &replacement_op));
      break;
    }
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unsupported replacement scalar op kind %u",
                              (unsigned)kind);
  }

  loom_value_id_t replacement = loom_op_const_results(replacement_op)[0];
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_scalar_replace_single_result_with_value(op, rewriter,
                                                      replacement);
}

static iree_status_t loom_scalar_replace_single_result_with_integer_negation(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t input) {
  // Cleanup also runs after target legalization. Preserve its arithmetic
  // primitives instead of recreating a negi that needs another legalization.
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t zero = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_materialize_or_reuse_integer_constant(
      op, rewriter, LOOM_VALUE_ID_INVALID, 0,
      loom_scalar_single_result_type(rewriter, op), &zero));
  return loom_scalar_replace_single_result_with_binary_op(
      op, rewriter, LOOM_OP_SCALAR_SUBI, /*instance_flags=*/0, zero, input);
}

static iree_status_t loom_scalar_replace_single_result_with_negf(
    loom_op_t* op, loom_rewriter_t* rewriter, uint8_t instance_flags,
    loom_value_id_t input) {
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_type_t result_type = loom_scalar_single_result_type(rewriter, op);

  loom_op_t* replacement_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scalar_negf_build(&rewriter->builder, instance_flags, input,
                             result_type, op->location, &replacement_op));

  loom_value_id_t replacement = loom_op_const_results(replacement_op)[0];
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_scalar_replace_single_result_with_value(op, rewriter,
                                                      replacement);
}

static iree_status_t loom_scalar_replace_single_result_with_addi(
    loom_op_t* op, loom_rewriter_t* rewriter, uint8_t instance_flags,
    loom_value_id_t lhs, loom_value_id_t rhs) {
  return loom_scalar_replace_single_result_with_binary_op(
      op, rewriter, LOOM_OP_SCALAR_ADDI, instance_flags, lhs, rhs);
}

static iree_status_t loom_scalar_replace_single_result_with_muli(
    loom_op_t* op, loom_rewriter_t* rewriter, uint8_t instance_flags,
    loom_value_id_t lhs, loom_value_id_t rhs) {
  return loom_scalar_replace_single_result_with_binary_op(
      op, rewriter, LOOM_OP_SCALAR_MULI, instance_flags, lhs, rhs);
}

static iree_status_t loom_scalar_replace_single_result_with_scaled_shift(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_op_kind_t kind,
    uint8_t instance_flags, loom_value_id_t value, int64_t shift,
    loom_value_id_t reusable_constant) {
  loom_type_t result_type = loom_scalar_single_result_type(rewriter, op);
  int32_t bitwidth =
      loom_scalar_type_bitwidth(loom_type_element_type(result_type));
  if (shift < 0 || bitwidth <= 0 || shift >= bitwidth) {
    return iree_ok_status();
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t shift_value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_materialize_or_reuse_integer_constant(
      op, rewriter, reusable_constant, shift, result_type, &shift_value));
  return loom_scalar_replace_single_result_with_binary_op(
      op, rewriter, kind, instance_flags, value, shift_value);
}

// An integer add or scale with one known operand.
typedef struct loom_scalar_integer_term_t {
  // Input to which the offset or scale applies.
  loom_value_id_t input;
  // Original constant operand, available for reuse when building the result.
  loom_value_id_t constant;
  // Wrapping offset or multiplier. A left shift by s has multiplier 2^s.
  uint64_t value;
} loom_scalar_integer_term_t;

static bool loom_scalar_match_commutative_constant(
    loom_rewriter_t* rewriter, const loom_op_t* op,
    loom_scalar_integer_term_t* out_term) {
  const loom_value_id_t* operands = loom_op_const_operands(op);
  int64_t value = 0;
  if (loom_scalar_query_exact_i64(rewriter, operands[1], &value)) {
    *out_term =
        (loom_scalar_integer_term_t){operands[0], operands[1], (uint64_t)value};
    return true;
  }
  if (loom_scalar_query_exact_i64(rewriter, operands[0], &value)) {
    *out_term =
        (loom_scalar_integer_term_t){operands[1], operands[0], (uint64_t)value};
    return true;
  }
  return false;
}

// Embedded references also retain the intermediate after its operand use moves.
static bool loom_scalar_can_retire(loom_rewriter_t* rewriter,
                                   loom_value_id_t result) {
  const loom_value_t* value = loom_module_value(rewriter->module, result);
  return loom_value_has_single_use(value) &&
         !loom_value_has_attribute_uses(value) &&
         !loom_module_value_has_type_uses(rewriter->module, result);
}

static bool loom_scalar_match_wrapping_bias(
    loom_rewriter_t* rewriter, const loom_op_t* op,
    loom_scalar_integer_term_t* out_bias) {
  return op && loom_scalar_addi_isa(op) &&
         loom_scalar_op_has_no_instance_flags(op) &&
         loom_scalar_match_commutative_constant(rewriter, op, out_bias);
}

static bool loom_scalar_signed_integer_extremes(loom_type_t type,
                                                int64_t* out_minimum,
                                                int64_t* out_maximum) {
  int32_t bitwidth = loom_scalar_type_bitwidth(loom_type_element_type(type));
  if (bitwidth <= 1 || bitwidth > 64) {
    return false;
  }
  if (bitwidth == 64) {
    *out_minimum = INT64_MIN;
    *out_maximum = INT64_MAX;
    return true;
  }
  *out_minimum = -(((int64_t)1) << (bitwidth - 1));
  *out_maximum = (((int64_t)1) << (bitwidth - 1)) - 1;
  return true;
}

static bool loom_scalar_unsigned_integer_maximum(loom_type_t type,
                                                 int64_t* out_maximum) {
  int32_t bitwidth = loom_scalar_type_bitwidth(loom_type_element_type(type));
  if (bitwidth <= 0 || bitwidth >= 63) {
    return false;
  }
  *out_maximum = (((int64_t)1) << bitwidth) - 1;
  return true;
}

static bool loom_scalar_integer_value_is_all_ones(loom_type_t type,
                                                  int64_t value) {
  if (value == -1) {
    return true;
  }
  int64_t maximum = 0;
  return loom_scalar_unsigned_integer_maximum(type, &maximum) &&
         value == maximum;
}

static bool loom_scalar_integer_value_is_low_bit_mask(int64_t value,
                                                      uint8_t* out_bit_count) {
  *out_bit_count = 0;
  if (value <= 0) {
    return false;
  }
  const uint64_t unsigned_value = (uint64_t)value;
  if (((unsigned_value + 1) & unsigned_value) != 0) {
    return false;
  }
  *out_bit_count =
      (uint8_t)iree_math_count_trailing_zeros_u64(unsigned_value + 1);
  return *out_bit_count != 0;
}

static bool loom_scalar_value_facts_fit_low_bit_mask(loom_rewriter_t* rewriter,
                                                     loom_value_id_t value_id,
                                                     int64_t mask_value) {
  uint8_t bit_count = 0;
  if (!loom_scalar_integer_value_is_low_bit_mask(mask_value, &bit_count)) {
    return false;
  }
  return loom_value_facts_fit_unsigned_bit_count(
      loom_rewriter_value_facts(rewriter, value_id), bit_count);
}

static bool loom_scalar_shift_amount_is_valid(loom_type_t type,
                                              int64_t amount) {
  int32_t bitwidth = loom_scalar_type_bitwidth(loom_type_element_type(type));
  return amount >= 0 && bitwidth > 0 && amount < bitwidth;
}

static bool loom_scalar_normalize_rotate_amount(loom_type_t type,
                                                int64_t amount,
                                                int64_t* out_amount) {
  int32_t bitwidth = loom_scalar_type_bitwidth(loom_type_element_type(type));
  if (bitwidth <= 0) {
    return false;
  }
  *out_amount = amount % bitwidth;
  if (*out_amount < 0) {
    *out_amount += bitwidth;
  }
  return true;
}

static iree_status_t loom_scalar_replace_single_result_with_cast_op(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_op_kind_t kind,
    loom_value_id_t input, loom_type_t input_type) {
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t value_checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_type_t result_type = loom_scalar_single_result_type(rewriter, op);

  loom_op_t* replacement_op = NULL;
  switch (kind) {
    case LOOM_OP_SCALAR_EXTF: {
      IREE_RETURN_IF_ERROR(loom_scalar_extf_build(
          &rewriter->builder, /*instance_flags=*/0, input, input_type,
          result_type, op->location, &replacement_op));
      break;
    }
    case LOOM_OP_SCALAR_FPTRUNC: {
      IREE_RETURN_IF_ERROR(loom_scalar_fptrunc_build(
          &rewriter->builder, /*instance_flags=*/0, input, input_type,
          result_type, op->location, &replacement_op));
      break;
    }
    case LOOM_OP_SCALAR_EXTSI: {
      IREE_RETURN_IF_ERROR(
          loom_scalar_extsi_build(&rewriter->builder, input, input_type,
                                  result_type, op->location, &replacement_op));
      break;
    }
    case LOOM_OP_SCALAR_EXTUI: {
      IREE_RETURN_IF_ERROR(
          loom_scalar_extui_build(&rewriter->builder, input, input_type,
                                  result_type, op->location, &replacement_op));
      break;
    }
    case LOOM_OP_SCALAR_TRUNCI: {
      IREE_RETURN_IF_ERROR(
          loom_scalar_trunci_build(&rewriter->builder, input, input_type,
                                   result_type, op->location, &replacement_op));
      break;
    }
    case LOOM_OP_SCALAR_BITCAST: {
      IREE_RETURN_IF_ERROR(loom_scalar_bitcast_build(
          &rewriter->builder, input, input_type, result_type, op->location,
          &replacement_op));
      break;
    }
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unsupported replacement scalar cast kind %u",
                              (unsigned)kind);
  }

  loom_value_id_t replacement = loom_op_const_results(replacement_op)[0];
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_scalar_replace_single_result_with_value(op, rewriter,
                                                      replacement);
}

static bool loom_scalar_op_is_float_rounding(const loom_op_t* op) {
  switch (op->kind) {
    case LOOM_OP_SCALAR_CEILF:
    case LOOM_OP_SCALAR_FLOORF:
    case LOOM_OP_SCALAR_ROUNDF:
    case LOOM_OP_SCALAR_ROUNDEVENF:
    case LOOM_OP_SCALAR_TRUNCF:
      return true;
    default:
      return false;
  }
}

//===----------------------------------------------------------------------===//
// Integer arithmetic
//===----------------------------------------------------------------------===//

// Match the other input of an unflagged binary producer. Only subtraction
// requires the canceled term on the right. Keep the actual producer's
// operand slot even when an alias proves the equality.
static const loom_value_id_t* loom_scalar_match_other_operand(
    const loom_rewriter_t* rewriter, const loom_op_t* producer,
    loom_op_kind_t kind, loom_value_id_t term) {
  if (!producer || producer->kind != kind ||
      !loom_scalar_op_has_no_instance_flags(producer)) {
    return NULL;
  }
  const loom_value_id_t* inputs = loom_op_const_operands(producer);
  if (kind != LOOM_OP_SCALAR_SUBI &&
      loom_rewriter_values_equal(rewriter, inputs[0], term)) {
    return &inputs[1];
  }
  return loom_rewriter_values_equal(rewriter, inputs[1], term) ? &inputs[0]
                                                               : NULL;
}

// (x - y) + y, (x + y) - y, and (x ^ y) ^ y including commuted forms.
static const loom_value_id_t* loom_scalar_match_inverse_operand(
    const loom_rewriter_t* rewriter, const loom_op_t* op, const loom_op_t* lhs,
    const loom_op_t* rhs) {
  if (!loom_scalar_op_has_no_instance_flags(op)) {
    return NULL;
  }
  const loom_op_kind_t kind =
      op->kind == LOOM_OP_SCALAR_ADDI   ? LOOM_OP_SCALAR_SUBI
      : op->kind == LOOM_OP_SCALAR_SUBI ? LOOM_OP_SCALAR_ADDI
                                        : LOOM_OP_SCALAR_XORI;
  const loom_value_id_t* operands = loom_op_const_operands(op);
  const loom_value_id_t* source =
      loom_scalar_match_other_operand(rewriter, lhs, kind, operands[1]);
  if (source || op->kind == LOOM_OP_SCALAR_SUBI) {
    return source;
  }
  return loom_scalar_match_other_operand(rewriter, rhs, kind, operands[0]);
}

const loom_value_id_t* loom_scalar_match_local_inverse(
    const loom_rewriter_t* rewriter, const loom_op_t* op) {
  const loom_value_id_t* operands = loom_op_const_operands(op);
  const loom_op_t* lhs = loom_rewriter_value_defining_op(rewriter, operands[0]);
  const loom_op_t* rhs =
      op->kind == LOOM_OP_SCALAR_SUBI
          ? NULL
          : loom_rewriter_value_defining_op(rewriter, operands[1]);
  return loom_scalar_match_inverse_operand(
      rewriter, op, lhs && lhs->parent_block == op->parent_block ? lhs : NULL,
      rhs && rhs->parent_block == op->parent_block ? rhs : NULL);
}

// Reductions and pointwise arithmetic have the same truth table on i1.
// Keep no-wrap requirements on their source operation.
static bool loom_scalar_is_modular_i1(loom_op_t* op,
                                      loom_rewriter_t* rewriter) {
  return !op->instance_flags &&
         loom_scalar_type_is_i1(loom_scalar_single_result_type(rewriter, op));
}

static iree_status_t loom_scalar_canonicalize_i1_arithmetic(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_combining_kind_t kind) {
  const loom_value_id_t* operands = loom_op_const_operands(op);
  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t replacement = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_combining_build(
      &rewriter->builder, kind, /*fastmath_flags=*/0, operands[0], operands[1],
      loom_type_scalar(LOOM_SCALAR_TYPE_I1), op->location, &replacement));
  IREE_RETURN_IF_ERROR(loom_rewriter_copy_value_name(
      rewriter, loom_op_const_results(op)[0], replacement));
  return loom_scalar_replace_single_result_with_value(op, rewriter,
                                                      replacement);
}

iree_status_t loom_scalar_addi_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  if (loom_scalar_is_modular_i1(op, rewriter)) {
    return loom_scalar_canonicalize_i1_arithmetic(op, rewriter,
                                                  LOOM_COMBINING_KIND_ADDI);
  }
  loom_value_id_t lhs = loom_scalar_addi_lhs(op);
  loom_value_id_t rhs = loom_scalar_addi_rhs(op);
  if (loom_scalar_value_facts_are_exact_i64(rewriter, lhs, 0)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, rhs);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, rhs, 0)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }

  const loom_op_t* lhs_def = loom_rewriter_value_defining_op(rewriter, lhs);
  const loom_op_t* rhs_def = loom_rewriter_value_defining_op(rewriter, rhs);
  const loom_value_id_t* source =
      loom_scalar_match_inverse_operand(rewriter, op, lhs_def, rhs_def);
  if (source) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, *source);
  }

  int64_t rhs_constant = 0;
  if (!loom_scalar_query_exact_i64(rewriter, rhs, &rhs_constant)) {
    if (loom_scalar_query_exact_i64(rewriter, lhs, &rhs_constant)) {
      return loom_scalar_replace_single_result_with_addi(
          op, rewriter, loom_scalar_addi_overflow(op), rhs, lhs);
    }
    if (!loom_scalar_op_has_no_instance_flags(op)) {
      return iree_ok_status();
    }

    // Move an inner bias past a dynamic term: (x + c) + y -> (x + y) + c.
    // This exposes constants to the adjacent-add combination below.
    loom_scalar_integer_term_t bias;
    loom_value_id_t other = rhs;
    if (!loom_scalar_match_wrapping_bias(rewriter, lhs_def, &bias) ||
        !loom_scalar_can_retire(rewriter, lhs)) {
      if (!loom_scalar_match_wrapping_bias(rewriter, rhs_def, &bias) ||
          !loom_scalar_can_retire(rewriter, rhs)) {
        return iree_ok_status();
      }
      other = lhs;
    }
    loom_builder_set_before(&rewriter->builder, op);
    loom_op_t* sum_op = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_addi_build(
        &rewriter->builder, /*overflow=*/0, bias.input, other,
        loom_scalar_single_result_type(rewriter, op), op->location, &sum_op));
    return loom_scalar_replace_single_result_with_addi(
        op, rewriter, /*instance_flags=*/0, loom_scalar_addi_result(sum_op),
        bias.constant);
  }

  loom_scalar_integer_term_t bias;
  if (!loom_scalar_op_has_no_instance_flags(op) ||
      !loom_scalar_match_wrapping_bias(rewriter, lhs_def, &bias)) {
    return iree_ok_status();
  }
  uint64_t combined_constant = bias.value + (uint64_t)rhs_constant;
  if (combined_constant == 0) {
    return loom_scalar_replace_single_result_with_value(op, rewriter,
                                                        bias.input);
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t constant = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_materialize_or_reuse_integer_constant(
      op, rewriter, bias.constant, combined_constant,
      loom_scalar_single_result_type(rewriter, op), &constant));
  return loom_scalar_replace_single_result_with_addi(
      op, rewriter, /*instance_flags=*/0, bias.input, constant);
}

iree_status_t loom_scalar_subi_build_value(loom_op_t* op,
                                           loom_rewriter_t* rewriter,
                                           loom_value_id_t* out_value) {
  *out_value = LOOM_VALUE_ID_INVALID;
  loom_value_id_t lhs = loom_scalar_subi_lhs(op);
  loom_value_id_t rhs = loom_scalar_subi_rhs(op);
  if (loom_scalar_value_facts_are_exact_i64(rewriter, rhs, 0)) {
    *out_value = lhs;
    return iree_ok_status();
  }
  if (loom_rewriter_values_equal(rewriter, lhs, rhs)) {
    loom_builder_set_before(&rewriter->builder, op);
    const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
    IREE_RETURN_IF_ERROR(loom_rewriter_build_constant(
        rewriter, loom_value_facts_exact_i64(0),
        loom_scalar_single_result_type(rewriter, op), op->location, out_value));
    return loom_rewriter_preserve_result_names_on_new_values(
        rewriter, op, out_value, 1, checkpoint);
  }

  const loom_value_id_t* source = loom_scalar_match_inverse_operand(
      rewriter, op, loom_rewriter_value_defining_op(rewriter, lhs), NULL);
  if (source) {
    *out_value = *source;
    return iree_ok_status();
  }

  int64_t rhs_constant = 0;
  if (!loom_scalar_op_has_no_instance_flags(op) ||
      !loom_scalar_query_exact_i64(rewriter, rhs, &rhs_constant)) {
    return iree_ok_status();
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t negated_rhs = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_materialize_or_reuse_integer_constant(
      op, rewriter, LOOM_VALUE_ID_INVALID, UINT64_C(0) - (uint64_t)rhs_constant,
      loom_scalar_single_result_type(rewriter, op), &negated_rhs));
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* sum = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_addi_build(
      &rewriter->builder, 0, lhs, negated_rhs,
      loom_scalar_single_result_type(rewriter, op), op->location, &sum));
  *out_value = loom_scalar_addi_result(sum);
  return loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, out_value, 1, checkpoint);
}

iree_status_t loom_scalar_subi_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  // Every one-bit integer is its own additive inverse modulo two.
  if (loom_scalar_is_modular_i1(op, rewriter)) {
    return loom_scalar_canonicalize_i1_arithmetic(op, rewriter,
                                                  LOOM_COMBINING_KIND_ADDI);
  }
  loom_value_id_t value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_subi_build_value(op, rewriter, &value));
  return value != LOOM_VALUE_ID_INVALID
             ? loom_scalar_replace_single_result_with_value(op, rewriter, value)
             : iree_ok_status();
}

static bool loom_scalar_match_scale(loom_rewriter_t* rewriter,
                                    const loom_op_t* op, int32_t width,
                                    loom_scalar_integer_term_t* out_scale) {
  if (loom_scalar_muli_isa(op)) {
    return loom_scalar_match_commutative_constant(rewriter, op, out_scale);
  }
  if (!loom_scalar_shli_isa(op)) {
    return false;
  }
  int64_t amount = 0;
  if (!loom_scalar_query_exact_i64(rewriter, loom_scalar_shli_rhs(op),
                                   &amount) ||
      amount < 0 || amount >= width) {
    return false;
  }
  *out_scale = (loom_scalar_integer_term_t){loom_scalar_shli_lhs(op),
                                            loom_scalar_shli_rhs(op),
                                            UINT64_C(1) << amount};
  return true;
}

// Compose (x*a + c)*b as x*(a*b) + c*b modulo the declared width.
// Treating shifts as scales keeps strength reduction from hiding the next
// adjacent product. A shared or flagged intermediate ends the match.
static iree_status_t loom_scalar_scale_canonicalize(loom_op_t* op,
                                                    loom_rewriter_t* rewriter) {
  const loom_type_t type = loom_scalar_single_result_type(rewriter, op);
  const int32_t width = loom_scalar_type_bitwidth(loom_type_element_type(type));
  loom_scalar_integer_term_t outer;
  if (!loom_scalar_match_scale(rewriter, op, width, &outer)) {
    return iree_ok_status();
  }
  if (outer.value == 1) {
    return loom_scalar_replace_single_result_with_value(op, rewriter,
                                                        outer.input);
  }
  if (outer.value == 0 ||
      loom_scalar_value_facts_are_exact_i64(rewriter, outer.input, 0)) {
    return loom_scalar_replace_single_result_with_i64_constant(op, rewriter, 0);
  }
  if (!loom_scalar_op_has_no_instance_flags(op)) {
    return iree_ok_status();
  }

  loom_value_id_t input = outer.input;
  const loom_op_t* producer = loom_rewriter_value_defining_op(rewriter, input);
  loom_scalar_integer_term_t bias;
  const bool has_bias =
      loom_scalar_match_wrapping_bias(rewriter, producer, &bias) &&
      loom_scalar_can_retire(rewriter, input);
  if (has_bias) {
    input = bias.input;
    producer = loom_rewriter_value_defining_op(rewriter, input);
  }
  loom_scalar_integer_term_t inner;
  const bool composed =
      producer && loom_scalar_op_has_no_instance_flags(producer) &&
      loom_scalar_match_scale(rewriter, producer, width, &inner) &&
      loom_scalar_can_retire(rewriter, input);
  if (composed) {
    input = inner.input;
  } else if (loom_scalar_shli_isa(op)) {
    // A lone shift is already strength-reduced.
    return iree_ok_status();
  }

  const uint64_t factor = iree_math_mask_low_bits_u64(
      composed ? inner.value * outer.value : outer.value, width);
  if (!has_bias && factor == iree_math_mask_low_bits_u64(UINT64_MAX, width)) {
    return loom_scalar_replace_single_result_with_integer_negation(op, rewriter,
                                                                   input);
  }
  if (!has_bias && factor && !(factor & (factor - 1))) {
    return loom_scalar_replace_single_result_with_scaled_shift(
        op, rewriter, LOOM_OP_SCALAR_SHLI, /*instance_flags=*/0, input,
        iree_math_floor_log2_u64(factor), outer.constant);
  }
  if (!composed && !has_bias) {
    return iree_ok_status();
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t multiplier = outer.constant;
  if (composed) {
    IREE_RETURN_IF_ERROR(loom_scalar_materialize_or_reuse_integer_constant(
        op, rewriter, inner.constant, factor, type, &multiplier));
  }
  if (!has_bias) {
    return loom_scalar_replace_single_result_with_muli(
        op, rewriter, /*instance_flags=*/0, input, multiplier);
  }
  loom_value_id_t offset = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_materialize_or_reuse_integer_constant(
      op, rewriter, bias.constant, bias.value * outer.value, type, &offset));
  loom_op_t* product = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_muli_build(&rewriter->builder,
                                              /*overflow=*/0, input, multiplier,
                                              type, op->location, &product));
  return loom_scalar_replace_single_result_with_addi(
      op, rewriter, /*instance_flags=*/0, loom_scalar_muli_result(product),
      offset);
}

iree_status_t loom_scalar_muli_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  if (loom_scalar_is_modular_i1(op, rewriter)) {
    return loom_scalar_canonicalize_i1_arithmetic(op, rewriter,
                                                  LOOM_COMBINING_KIND_MULI);
  }
  return loom_scalar_scale_canonicalize(op, rewriter);
}

iree_status_t loom_scalar_shli_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  return loom_scalar_scale_canonicalize(op, rewriter);
}

iree_status_t loom_scalar_divsi_canonicalize(loom_op_t* op,
                                             loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_scalar_divsi_lhs(op);
  loom_value_id_t rhs = loom_scalar_divsi_rhs(op);
  if (loom_rewriter_values_equal(rewriter, lhs, rhs) &&
      (loom_scalar_value_facts_are_non_zero(rewriter, lhs) ||
       loom_scalar_value_facts_are_non_zero(rewriter, rhs))) {
    return loom_scalar_replace_single_result_with_i64_constant(op, rewriter, 1);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, lhs, 0) &&
      loom_scalar_value_facts_are_non_zero(rewriter, rhs)) {
    return loom_scalar_replace_single_result_with_i64_constant(op, rewriter, 0);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, rhs, 1)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, rhs, -1)) {
    return loom_scalar_replace_single_result_with_integer_negation(op, rewriter,
                                                                   lhs);
  }
  if (loom_scalar_value_facts_are_non_negative(rewriter, lhs) &&
      loom_scalar_value_facts_are_non_negative(rewriter, rhs)) {
    return loom_scalar_replace_single_result_with_binary_op(
        op, rewriter, LOOM_OP_SCALAR_DIVUI, /*instance_flags=*/0, lhs, rhs);
  }
  return iree_ok_status();
}

iree_status_t loom_scalar_divui_canonicalize(loom_op_t* op,
                                             loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_scalar_divui_lhs(op);
  loom_value_id_t rhs = loom_scalar_divui_rhs(op);
  if (loom_rewriter_values_equal(rewriter, lhs, rhs) &&
      (loom_scalar_value_facts_are_non_zero(rewriter, lhs) ||
       loom_scalar_value_facts_are_non_zero(rewriter, rhs))) {
    return loom_scalar_replace_single_result_with_i64_constant(op, rewriter, 1);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, lhs, 0) &&
      loom_scalar_value_facts_are_non_zero(rewriter, rhs)) {
    return loom_scalar_replace_single_result_with_i64_constant(op, rewriter, 0);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, rhs, 1)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }

  uint64_t divisor = 0;
  if (loom_scalar_query_power_of_two_bits(rewriter, rhs, &divisor)) {
    return loom_scalar_replace_single_result_with_scaled_shift(
        op, rewriter, LOOM_OP_SCALAR_SHRUI, /*instance_flags=*/0, lhs,
        iree_math_floor_log2_u64(divisor), rhs);
  }

  return iree_ok_status();
}

typedef iree_status_t (*loom_scalar_divrem_component_builder_t)(
    loom_builder_t* builder, loom_value_id_t lhs, loom_value_id_t rhs,
    loom_type_t result_type, loom_location_id_t location, loom_op_t** out_op);

static iree_status_t loom_scalar_divrem_canonicalize(
    loom_op_t* op, loom_rewriter_t* rewriter,
    loom_scalar_divrem_component_builder_t quotient_builder,
    loom_scalar_divrem_component_builder_t remainder_builder) {
  const loom_value_id_t* old_results = loom_op_const_results(op);
  const bool quotient_used =
      loom_module_value_has_uses(rewriter->module, old_results[0]);
  const bool remainder_used =
      loom_module_value_has_uses(rewriter->module, old_results[1]);
  int64_t exact_divisor = 0;
  if (quotient_used && remainder_used &&
      !loom_scalar_query_exact_i64(rewriter, loom_op_const_operands(op)[1],
                                   &exact_divisor)) {
    return iree_ok_status();
  }

  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  const loom_value_id_t* operands = loom_op_const_operands(op);
  const loom_type_t result_type =
      loom_module_value_type(rewriter->module, old_results[0]);
  loom_value_id_t replacements[2] = {LOOM_VALUE_ID_INVALID,
                                     LOOM_VALUE_ID_INVALID};
  if (quotient_used) {
    loom_op_t* quotient_op = NULL;
    IREE_RETURN_IF_ERROR(quotient_builder(&rewriter->builder, operands[0],
                                          operands[1], result_type,
                                          op->location, &quotient_op));
    replacements[0] = loom_op_results(quotient_op)[0];
  }
  if (remainder_used) {
    loom_op_t* remainder_op = NULL;
    IREE_RETURN_IF_ERROR(remainder_builder(&rewriter->builder, operands[0],
                                           operands[1], result_type,
                                           op->location, &remainder_op));
    replacements[1] = loom_op_results(remainder_op)[0];
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, replacements, IREE_ARRAYSIZE(replacements),
      value_checkpoint));
  if (quotient_used) {
    IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_with(
        rewriter, old_results[0], replacements[0]));
  }
  if (remainder_used) {
    IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_with(
        rewriter, old_results[1], replacements[1]));
  }
  return loom_rewriter_erase(rewriter, op);
}

iree_status_t loom_scalar_divremsi_canonicalize(loom_op_t* op,
                                                loom_rewriter_t* rewriter) {
  return loom_scalar_divrem_canonicalize(op, rewriter, loom_scalar_divsi_build,
                                         loom_scalar_remsi_build);
}

iree_status_t loom_scalar_divremui_canonicalize(loom_op_t* op,
                                                loom_rewriter_t* rewriter) {
  return loom_scalar_divrem_canonicalize(op, rewriter, loom_scalar_divui_build,
                                         loom_scalar_remui_build);
}

iree_status_t loom_scalar_remsi_canonicalize(loom_op_t* op,
                                             loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_scalar_remsi_lhs(op);
  loom_value_id_t rhs = loom_scalar_remsi_rhs(op);
  if (loom_rewriter_values_equal(rewriter, lhs, rhs) &&
      (loom_scalar_value_facts_are_non_zero(rewriter, lhs) ||
       loom_scalar_value_facts_are_non_zero(rewriter, rhs))) {
    return loom_scalar_replace_single_result_with_i64_constant(op, rewriter, 0);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, lhs, 0) &&
      loom_scalar_value_facts_are_non_zero(rewriter, rhs)) {
    return loom_scalar_replace_single_result_with_i64_constant(op, rewriter, 0);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, rhs, 1)) {
    return loom_scalar_replace_single_result_with_i64_constant(op, rewriter, 0);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, rhs, -1)) {
    return loom_scalar_replace_single_result_with_i64_constant(op, rewriter, 0);
  }
  if (loom_scalar_value_facts_are_non_negative(rewriter, lhs) &&
      loom_scalar_value_facts_are_non_negative(rewriter, rhs)) {
    return loom_scalar_replace_single_result_with_binary_op(
        op, rewriter, LOOM_OP_SCALAR_REMUI, /*instance_flags=*/0, lhs, rhs);
  }
  return iree_ok_status();
}

iree_status_t loom_scalar_remui_canonicalize(loom_op_t* op,
                                             loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_scalar_remui_lhs(op);
  loom_value_id_t rhs = loom_scalar_remui_rhs(op);
  if (loom_rewriter_values_equal(rewriter, lhs, rhs) &&
      (loom_scalar_value_facts_are_non_zero(rewriter, lhs) ||
       loom_scalar_value_facts_are_non_zero(rewriter, rhs))) {
    return loom_scalar_replace_single_result_with_i64_constant(op, rewriter, 0);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, lhs, 0) &&
      loom_scalar_value_facts_are_non_zero(rewriter, rhs)) {
    return loom_scalar_replace_single_result_with_i64_constant(op, rewriter, 0);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, rhs, 1)) {
    return loom_scalar_replace_single_result_with_i64_constant(op, rewriter, 0);
  }
  if (loom_value_facts_remui_is_identity(
          loom_rewriter_value_facts(rewriter, lhs),
          loom_rewriter_value_facts(rewriter, rhs),
          loom_scalar_type_bitwidth(loom_type_element_type(
              loom_scalar_single_result_type(rewriter, op))))) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }

  uint64_t divisor = 0;
  if (!loom_scalar_query_power_of_two_bits(rewriter, rhs, &divisor)) {
    return iree_ok_status();
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t mask_value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_materialize_or_reuse_integer_constant(
      op, rewriter, LOOM_VALUE_ID_INVALID, divisor - 1,
      loom_scalar_single_result_type(rewriter, op), &mask_value));
  return loom_scalar_replace_single_result_with_binary_op(
      op, rewriter, LOOM_OP_SCALAR_ANDI, /*instance_flags=*/0, lhs, mask_value);
}

iree_status_t loom_scalar_ceildivsi_canonicalize(loom_op_t* op,
                                                 loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_scalar_ceildivsi_lhs(op);
  loom_value_id_t rhs = loom_scalar_ceildivsi_rhs(op);
  if (loom_scalar_value_facts_are_exact_i64(rewriter, lhs, 0) &&
      loom_scalar_value_facts_are_non_zero(rewriter, rhs)) {
    return loom_scalar_replace_single_result_with_i64_constant(op, rewriter, 0);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, rhs, 1)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }
  return iree_ok_status();
}

iree_status_t loom_scalar_ceildivui_canonicalize(loom_op_t* op,
                                                 loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_scalar_ceildivui_lhs(op);
  loom_value_id_t rhs = loom_scalar_ceildivui_rhs(op);
  if (loom_scalar_value_facts_are_exact_i64(rewriter, lhs, 0) &&
      loom_scalar_value_facts_are_non_zero(rewriter, rhs)) {
    return loom_scalar_replace_single_result_with_i64_constant(op, rewriter, 0);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, rhs, 1)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }
  return iree_ok_status();
}

iree_status_t loom_scalar_floordivsi_canonicalize(loom_op_t* op,
                                                  loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_scalar_floordivsi_lhs(op);
  loom_value_id_t rhs = loom_scalar_floordivsi_rhs(op);
  if (loom_scalar_value_facts_are_exact_i64(rewriter, lhs, 0) &&
      loom_scalar_value_facts_are_non_zero(rewriter, rhs)) {
    return loom_scalar_replace_single_result_with_i64_constant(op, rewriter, 0);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, rhs, 1)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }
  return iree_ok_status();
}

iree_status_t loom_scalar_negi_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  loom_op_t* input_def =
      loom_rewriter_value_defining_op(rewriter, loom_scalar_negi_input(op));
  if (!input_def || !loom_scalar_negi_isa(input_def)) {
    return iree_ok_status();
  }
  return loom_scalar_replace_single_result_with_value(
      op, rewriter, loom_scalar_negi_input(input_def));
}

iree_status_t loom_scalar_absi_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  loom_value_id_t input = loom_scalar_absi_input(op);
  if (loom_scalar_value_facts_are_non_negative(rewriter, input)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, input);
  }

  loom_op_t* input_def = loom_rewriter_value_defining_op(rewriter, input);
  if (!input_def) {
    return iree_ok_status();
  }
  if (loom_scalar_absi_isa(input_def)) {
    return loom_scalar_replace_single_result_with_value(
        op, rewriter, loom_scalar_absi_result(input_def));
  }
  if (loom_scalar_negi_isa(input_def)) {
    IREE_RETURN_IF_ERROR(loom_rewriter_set_operand(
        rewriter, op, 0, loom_scalar_negi_input(input_def)));
  }
  return iree_ok_status();
}

static iree_status_t loom_scalar_signed_minmax_canonicalize(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t lhs,
    loom_value_id_t rhs, bool is_minimum) {
  if (lhs == rhs) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }
  if (loom_scalar_type_is_i1(loom_scalar_single_result_type(rewriter, op))) {
    return loom_scalar_canonicalize_i1_arithmetic(
        op, rewriter,
        is_minimum ? LOOM_COMBINING_KIND_MINSI : LOOM_COMBINING_KIND_MAXSI);
  }

  int64_t minimum = 0;
  int64_t maximum = 0;
  if (!loom_scalar_signed_integer_extremes(
          loom_scalar_single_result_type(rewriter, op), &minimum, &maximum)) {
    return iree_ok_status();
  }

  int64_t lhs_value = 0;
  if (loom_scalar_query_exact_i64(rewriter, lhs, &lhs_value)) {
    if (lhs_value == (is_minimum ? minimum : maximum)) {
      return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
    }
    if (lhs_value == (is_minimum ? maximum : minimum)) {
      return loom_scalar_replace_single_result_with_value(op, rewriter, rhs);
    }
  }
  int64_t rhs_value = 0;
  if (loom_scalar_query_exact_i64(rewriter, rhs, &rhs_value)) {
    if (rhs_value == (is_minimum ? minimum : maximum)) {
      return loom_scalar_replace_single_result_with_value(op, rewriter, rhs);
    }
    if (rhs_value == (is_minimum ? maximum : minimum)) {
      return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
    }
  }
  return iree_ok_status();
}

iree_status_t loom_scalar_minsi_canonicalize(loom_op_t* op,
                                             loom_rewriter_t* rewriter) {
  return loom_scalar_signed_minmax_canonicalize(
      op, rewriter, loom_scalar_minsi_lhs(op), loom_scalar_minsi_rhs(op),
      /*is_minimum=*/true);
}

iree_status_t loom_scalar_maxsi_canonicalize(loom_op_t* op,
                                             loom_rewriter_t* rewriter) {
  return loom_scalar_signed_minmax_canonicalize(
      op, rewriter, loom_scalar_maxsi_lhs(op), loom_scalar_maxsi_rhs(op),
      /*is_minimum=*/false);
}

static iree_status_t loom_scalar_unsigned_minmax_canonicalize(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t lhs,
    loom_value_id_t rhs, bool is_minimum) {
  if (lhs == rhs) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }

  const loom_type_t type = loom_scalar_single_result_type(rewriter, op);
  if (loom_scalar_type_is_i1(type)) {
    return loom_scalar_canonicalize_i1_arithmetic(
        op, rewriter,
        is_minimum ? LOOM_COMBINING_KIND_MINUI : LOOM_COMBINING_KIND_MAXUI);
  }

  int64_t lhs_value = 0;
  if (loom_scalar_query_exact_i64(rewriter, lhs, &lhs_value)) {
    if (lhs_value == 0) {
      return loom_scalar_replace_single_result_with_value(
          op, rewriter, is_minimum ? lhs : rhs);
    }
    if (loom_scalar_integer_value_is_all_ones(type, lhs_value)) {
      return loom_scalar_replace_single_result_with_value(
          op, rewriter, is_minimum ? rhs : lhs);
    }
  }
  int64_t rhs_value = 0;
  if (loom_scalar_query_exact_i64(rewriter, rhs, &rhs_value)) {
    if (rhs_value == 0) {
      return loom_scalar_replace_single_result_with_value(
          op, rewriter, is_minimum ? rhs : lhs);
    }
    if (loom_scalar_integer_value_is_all_ones(type, rhs_value)) {
      return loom_scalar_replace_single_result_with_value(
          op, rewriter, is_minimum ? lhs : rhs);
    }
  }
  return iree_ok_status();
}

iree_status_t loom_scalar_minui_canonicalize(loom_op_t* op,
                                             loom_rewriter_t* rewriter) {
  return loom_scalar_unsigned_minmax_canonicalize(
      op, rewriter, loom_scalar_minui_lhs(op), loom_scalar_minui_rhs(op),
      /*is_minimum=*/true);
}

iree_status_t loom_scalar_maxui_canonicalize(loom_op_t* op,
                                             loom_rewriter_t* rewriter) {
  return loom_scalar_unsigned_minmax_canonicalize(
      op, rewriter, loom_scalar_maxui_lhs(op), loom_scalar_maxui_rhs(op),
      /*is_minimum=*/false);
}

iree_status_t loom_scalar_fmai_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  loom_value_id_t a = loom_scalar_fmai_a(op);
  loom_value_id_t b = loom_scalar_fmai_b(op);
  loom_value_id_t c = loom_scalar_fmai_c(op);

  if (loom_scalar_value_facts_are_exact_i64(rewriter, a, 0) ||
      loom_scalar_value_facts_are_exact_i64(rewriter, b, 0)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, c);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, c, 0)) {
    return loom_scalar_replace_single_result_with_muli(
        op, rewriter, loom_scalar_fmai_overflow(op), a, b);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, a, 1)) {
    return loom_scalar_replace_single_result_with_addi(
        op, rewriter, loom_scalar_fmai_overflow(op), b, c);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, b, 1)) {
    return loom_scalar_replace_single_result_with_addi(
        op, rewriter, loom_scalar_fmai_overflow(op), a, c);
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Floating-point arithmetic
//===----------------------------------------------------------------------===//

iree_status_t loom_scalar_addf_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_scalar_addf_lhs(op);
  loom_value_id_t rhs = loom_scalar_addf_rhs(op);

  loom_value_id_t value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_addf_build_contraction(op, rewriter, &value));
  if (value != LOOM_VALUE_ID_INVALID) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, value);
  }

  if (!loom_scalar_fastmath_has_all(op, LOOM_SCALAR_FASTMATHFLAGS_NSZ)) {
    return iree_ok_status();
  }
  if (loom_scalar_value_facts_are_exact_float(rewriter, lhs, 0.0)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, rhs);
  }
  if (loom_scalar_value_facts_are_exact_float(rewriter, rhs, 0.0)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }
  return iree_ok_status();
}

iree_status_t loom_scalar_subf_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  if (!loom_scalar_fastmath_has_all(op, LOOM_SCALAR_FASTMATHFLAGS_NSZ)) {
    return iree_ok_status();
  }
  loom_value_id_t rhs = loom_scalar_subf_rhs(op);
  if (loom_scalar_value_facts_are_exact_float(rewriter, rhs, 0.0)) {
    return loom_scalar_replace_single_result_with_value(
        op, rewriter, loom_scalar_subf_lhs(op));
  }
  const uint8_t neg_flags =
      LOOM_SCALAR_FASTMATHFLAGS_NNAN | LOOM_SCALAR_FASTMATHFLAGS_NSZ;
  loom_value_id_t lhs = loom_scalar_subf_lhs(op);
  if (loom_scalar_fastmath_has_all(op, neg_flags) &&
      loom_scalar_value_facts_are_exact_float(rewriter, lhs, 0.0)) {
    return loom_scalar_replace_single_result_with_negf(
        op, rewriter, loom_scalar_subf_fastmath(op), rhs);
  }
  return iree_ok_status();
}

iree_status_t loom_scalar_mulf_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_scalar_mulf_lhs(op);
  loom_value_id_t rhs = loom_scalar_mulf_rhs(op);
  if (loom_scalar_value_facts_are_exact_float(rewriter, lhs, 1.0)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, rhs);
  }
  if (loom_scalar_value_facts_are_exact_float(rewriter, rhs, 1.0)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }

  loom_op_t* lhs_def = loom_rewriter_value_defining_op(rewriter, lhs);
  double rhs_value = 0.0;
  if (lhs_def && loom_scalar_negf_isa(lhs_def) &&
      loom_scalar_query_exact_float(rewriter, rhs, &rhs_value)) {
    return loom_scalar_replace_mulf_with_negated_constant(
        op, rewriter, loom_scalar_negf_input(lhs_def), rhs_value);
  }
  loom_op_t* rhs_def = loom_rewriter_value_defining_op(rewriter, rhs);
  double lhs_value = 0.0;
  if (rhs_def && loom_scalar_negf_isa(rhs_def) &&
      loom_scalar_query_exact_float(rewriter, lhs, &lhs_value)) {
    return loom_scalar_replace_mulf_with_negated_constant(
        op, rewriter, loom_scalar_negf_input(rhs_def), lhs_value);
  }

  const uint8_t zero_flags = LOOM_SCALAR_FASTMATHFLAGS_NNAN |
                             LOOM_SCALAR_FASTMATHFLAGS_NINF |
                             LOOM_SCALAR_FASTMATHFLAGS_NSZ;
  if (!loom_scalar_fastmath_has_all(op, zero_flags)) {
    return iree_ok_status();
  }
  if (loom_scalar_value_facts_are_exact_float(rewriter, lhs, 0.0) ||
      loom_scalar_value_facts_are_exact_float(rewriter, rhs, 0.0)) {
    return loom_scalar_replace_single_result_with_float_constant(op, rewriter,
                                                                 0.0);
  }
  return iree_ok_status();
}

iree_status_t loom_scalar_divf_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_scalar_divf_lhs(op);
  loom_value_id_t rhs = loom_scalar_divf_rhs(op);
  if (loom_scalar_value_facts_are_exact_float(rewriter, rhs, 1.0)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }
  if (!loom_scalar_fastmath_has_all(op, LOOM_SCALAR_FASTMATHFLAGS_ARCP)) {
    return iree_ok_status();
  }
  double divisor_value = 0.0;
  if (loom_scalar_query_exact_float(rewriter, rhs, &divisor_value)) {
    return loom_scalar_replace_divf_with_reciprocal_mulf(op, rewriter, lhs,
                                                         divisor_value);
  }
  return iree_ok_status();
}

iree_status_t loom_scalar_negf_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  loom_op_t* input_def =
      loom_rewriter_value_defining_op(rewriter, loom_scalar_negf_input(op));
  if (!input_def || !loom_scalar_negf_isa(input_def)) {
    return iree_ok_status();
  }
  return loom_scalar_replace_single_result_with_value(
      op, rewriter, loom_scalar_negf_input(input_def));
}

iree_status_t loom_scalar_absf_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  loom_value_id_t input = loom_scalar_absf_input(op);
  loom_op_t* input_def = loom_rewriter_value_defining_op(rewriter, input);
  if (!input_def) {
    return iree_ok_status();
  }
  if (loom_scalar_absf_isa(input_def)) {
    return loom_scalar_replace_single_result_with_value(
        op, rewriter, loom_scalar_absf_result(input_def));
  }
  if (loom_scalar_negf_isa(input_def)) {
    IREE_RETURN_IF_ERROR(loom_rewriter_set_operand(
        rewriter, op, 0, loom_scalar_negf_input(input_def)));
  }
  return iree_ok_status();
}

iree_status_t loom_scalar_copysignf_canonicalize(loom_op_t* op,
                                                 loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_scalar_copysignf_lhs(op);
  loom_value_id_t rhs = loom_scalar_copysignf_rhs(op);
  if (lhs == rhs) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }
  return iree_ok_status();
}

iree_status_t loom_scalar_clampf_canonicalize(loom_op_t* op,
                                              loom_rewriter_t* rewriter) {
  loom_value_facts_t facts =
      loom_rewriter_value_facts(rewriter, loom_scalar_clampf_result(op));
  loom_type_t result_type = loom_scalar_single_result_type(rewriter, op);
  double value = 0.0;
  if (loom_value_facts_as_exact_float(loom_type_element_type(result_type),
                                      facts, &value)) {
    return loom_scalar_replace_single_result_with_float_constant(op, rewriter,
                                                                 value);
  }
  return iree_ok_status();
}

iree_status_t loom_scalar_fmaf_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  loom_value_id_t a = loom_scalar_fmaf_a(op);
  loom_value_id_t b = loom_scalar_fmaf_b(op);
  loom_value_id_t c = loom_scalar_fmaf_c(op);

  const uint8_t zero_flags = LOOM_SCALAR_FASTMATHFLAGS_NNAN |
                             LOOM_SCALAR_FASTMATHFLAGS_NINF |
                             LOOM_SCALAR_FASTMATHFLAGS_NSZ;
  if (loom_scalar_fastmath_has_all(op, zero_flags) &&
      (loom_scalar_value_facts_are_exact_float(rewriter, a, 0.0) ||
       loom_scalar_value_facts_are_exact_float(rewriter, b, 0.0))) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, c);
  }
  if (loom_scalar_fastmath_has_all(op, LOOM_SCALAR_FASTMATHFLAGS_NSZ) &&
      loom_scalar_value_facts_are_exact_float(rewriter, c, 0.0)) {
    return loom_scalar_replace_single_result_with_binary_op(
        op, rewriter, LOOM_OP_SCALAR_MULF, loom_scalar_fmaf_fastmath(op), a, b);
  }
  if (loom_scalar_value_facts_are_exact_float(rewriter, a, 1.0)) {
    return loom_scalar_replace_single_result_with_binary_op(
        op, rewriter, LOOM_OP_SCALAR_ADDF, loom_scalar_fmaf_fastmath(op), b, c);
  }
  if (loom_scalar_value_facts_are_exact_float(rewriter, b, 1.0)) {
    return loom_scalar_replace_single_result_with_binary_op(
        op, rewriter, LOOM_OP_SCALAR_ADDF, loom_scalar_fmaf_fastmath(op), a, c);
  }
  return iree_ok_status();
}

iree_status_t loom_scalar_powf_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  return loom_powf_canonicalize(op, rewriter);
}

static iree_status_t loom_scalar_rounding_canonicalize(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t input) {
  loom_op_t* input_def = loom_rewriter_value_defining_op(rewriter, input);
  if (!input_def || !loom_scalar_op_is_float_rounding(input_def)) {
    return iree_ok_status();
  }
  return loom_scalar_replace_single_result_with_value(op, rewriter, input);
}

iree_status_t loom_scalar_ceilf_canonicalize(loom_op_t* op,
                                             loom_rewriter_t* rewriter) {
  return loom_scalar_rounding_canonicalize(op, rewriter,
                                           loom_scalar_ceilf_input(op));
}

iree_status_t loom_scalar_floorf_canonicalize(loom_op_t* op,
                                              loom_rewriter_t* rewriter) {
  return loom_scalar_rounding_canonicalize(op, rewriter,
                                           loom_scalar_floorf_input(op));
}

iree_status_t loom_scalar_roundf_canonicalize(loom_op_t* op,
                                              loom_rewriter_t* rewriter) {
  return loom_scalar_rounding_canonicalize(op, rewriter,
                                           loom_scalar_roundf_input(op));
}

iree_status_t loom_scalar_roundevenf_canonicalize(loom_op_t* op,
                                                  loom_rewriter_t* rewriter) {
  return loom_scalar_rounding_canonicalize(op, rewriter,
                                           loom_scalar_roundevenf_input(op));
}

iree_status_t loom_scalar_truncf_canonicalize(loom_op_t* op,
                                              loom_rewriter_t* rewriter) {
  return loom_scalar_rounding_canonicalize(op, rewriter,
                                           loom_scalar_truncf_input(op));
}

//===----------------------------------------------------------------------===//
// Bitwise
//===----------------------------------------------------------------------===//

loom_value_id_t loom_scalar_xori_complement_mask(
    const loom_rewriter_t* rewriter, loom_value_id_t value,
    loom_value_id_t input) {
  const loom_value_id_t* mask = loom_scalar_match_other_operand(
      rewriter, loom_rewriter_value_defining_op(rewriter, value),
      LOOM_OP_SCALAR_XORI, input);
  int64_t bits = 0;
  if (!mask ||
      !loom_value_facts_as_exact_i64(loom_rewriter_value_facts(rewriter, *mask),
                                     &bits) ||
      !loom_scalar_integer_value_is_all_ones(
          loom_module_value_type(rewriter->module, *mask), bits)) {
    return LOOM_VALUE_ID_INVALID;
  }
  return *mask;
}

static bool loom_scalar_match_xori_with_exact_operand(
    loom_rewriter_t* rewriter, loom_value_id_t value, int32_t bit_count,
    loom_value_id_t* out_input, loom_value_id_t* out_constant,
    uint64_t* out_constant_bits) {
  loom_op_t* defining_op = loom_rewriter_value_defining_op(rewriter, value);
  if (!defining_op || !loom_scalar_xori_isa(defining_op)) {
    return false;
  }

  loom_value_id_t lhs = loom_scalar_xori_lhs(defining_op);
  loom_value_id_t rhs = loom_scalar_xori_rhs(defining_op);
  uint64_t lhs_bits = 0;
  uint64_t rhs_bits = 0;
  const bool lhs_is_exact =
      loom_scalar_query_exact_raw_bits(rewriter, lhs, bit_count, &lhs_bits);
  const bool rhs_is_exact =
      loom_scalar_query_exact_raw_bits(rewriter, rhs, bit_count, &rhs_bits);
  if (lhs_is_exact == rhs_is_exact) {
    return false;
  }

  *out_input = lhs_is_exact ? rhs : lhs;
  *out_constant = lhs_is_exact ? lhs : rhs;
  *out_constant_bits = lhs_is_exact ? lhs_bits : rhs_bits;
  return true;
}

static iree_status_t loom_scalar_push_andi_through_constant_xori(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t input,
    loom_value_id_t xor_constant, uint64_t xor_constant_bits,
    loom_value_id_t mask, uint64_t mask_bits) {
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  const loom_type_t result_type = loom_scalar_single_result_type(rewriter, op);

  loom_op_t* masked_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_andi_build(
      &rewriter->builder, input, mask, result_type, op->location, &masked_op));
  loom_value_id_t replacement = loom_scalar_andi_result(masked_op);

  const uint64_t masked_constant_bits = xor_constant_bits & mask_bits;
  if (masked_constant_bits != 0) {
    const loom_value_id_t constant_candidate =
        masked_constant_bits == mask_bits ? mask : xor_constant;
    loom_value_id_t masked_constant = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_scalar_materialize_or_reuse_integer_constant(
        op, rewriter, constant_candidate, masked_constant_bits, result_type,
        &masked_constant));
    loom_op_t* xor_op = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_xori_build(&rewriter->builder, replacement,
                                                masked_constant, result_type,
                                                op->location, &xor_op));
    replacement = loom_scalar_xori_result(xor_op);
  }

  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  return loom_scalar_replace_single_result_with_value(op, rewriter,
                                                      replacement);
}

iree_status_t loom_scalar_andi_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_scalar_andi_lhs(op);
  loom_value_id_t rhs = loom_scalar_andi_rhs(op);
  if (lhs == rhs) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, lhs, 0) ||
      loom_scalar_value_facts_are_exact_i64(rewriter, rhs, 0)) {
    return loom_scalar_replace_single_result_with_i64_constant(op, rewriter, 0);
  }
  loom_type_t type = loom_scalar_single_result_type(rewriter, op);
  int64_t lhs_value = 0;
  if (loom_scalar_query_exact_i64(rewriter, lhs, &lhs_value)) {
    if (loom_scalar_integer_value_is_all_ones(type, lhs_value)) {
      return loom_scalar_replace_single_result_with_value(op, rewriter, rhs);
    }
    if (loom_scalar_value_facts_fit_low_bit_mask(rewriter, rhs, lhs_value)) {
      return loom_scalar_replace_single_result_with_value(op, rewriter, rhs);
    }
  }
  int64_t rhs_value = 0;
  if (loom_scalar_query_exact_i64(rewriter, rhs, &rhs_value)) {
    if (loom_scalar_integer_value_is_all_ones(type, rhs_value)) {
      return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
    }
    if (loom_scalar_value_facts_fit_low_bit_mask(rewriter, lhs, rhs_value)) {
      return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
    }
  }

  const int32_t bit_count =
      loom_scalar_type_bitwidth(loom_type_element_type(type));
  loom_value_id_t input = LOOM_VALUE_ID_INVALID;
  loom_value_id_t xor_constant = LOOM_VALUE_ID_INVALID;
  uint64_t xor_constant_bits = 0;
  uint64_t mask_bits = 0;
  if (loom_scalar_query_exact_raw_bits(rewriter, rhs, bit_count, &mask_bits) &&
      loom_scalar_match_xori_with_exact_operand(rewriter, lhs, bit_count,
                                                &input, &xor_constant,
                                                &xor_constant_bits)) {
    return loom_scalar_push_andi_through_constant_xori(
        op, rewriter, input, xor_constant, xor_constant_bits, rhs, mask_bits);
  }
  if (loom_scalar_query_exact_raw_bits(rewriter, lhs, bit_count, &mask_bits) &&
      loom_scalar_match_xori_with_exact_operand(rewriter, rhs, bit_count,
                                                &input, &xor_constant,
                                                &xor_constant_bits)) {
    return loom_scalar_push_andi_through_constant_xori(
        op, rewriter, input, xor_constant, xor_constant_bits, lhs, mask_bits);
  }
  if (loom_scalar_complement_mask(rewriter, lhs, rhs) !=
      LOOM_VALUE_ID_INVALID) {
    return loom_scalar_replace_single_result_with_i64_constant(op, rewriter, 0);
  }
  return iree_ok_status();
}

iree_status_t loom_scalar_ori_canonicalize(loom_op_t* op,
                                           loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_scalar_ori_lhs(op);
  loom_value_id_t rhs = loom_scalar_ori_rhs(op);
  if (lhs == rhs) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, lhs, 0)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, rhs);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, rhs, 0)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }
  loom_type_t type = loom_scalar_single_result_type(rewriter, op);
  int64_t lhs_value = 0;
  if (loom_scalar_query_exact_i64(rewriter, lhs, &lhs_value) &&
      loom_scalar_integer_value_is_all_ones(type, lhs_value)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }
  int64_t rhs_value = 0;
  if (loom_scalar_query_exact_i64(rewriter, rhs, &rhs_value) &&
      loom_scalar_integer_value_is_all_ones(type, rhs_value)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, rhs);
  }
  const loom_value_id_t mask = loom_scalar_complement_mask(rewriter, lhs, rhs);
  if (mask != LOOM_VALUE_ID_INVALID) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, mask);
  }
  return iree_ok_status();
}

iree_status_t loom_scalar_xori_canonicalize(loom_op_t* op,
                                            loom_rewriter_t* rewriter) {
  loom_value_id_t lhs = loom_scalar_xori_lhs(op);
  loom_value_id_t rhs = loom_scalar_xori_rhs(op);
  if (loom_rewriter_values_equal(rewriter, lhs, rhs)) {
    return loom_scalar_replace_single_result_with_i64_constant(op, rewriter, 0);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, lhs, 0)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, rhs);
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, rhs, 0)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }

  const loom_value_id_t* source = loom_scalar_match_inverse_operand(
      rewriter, op, loom_rewriter_value_defining_op(rewriter, lhs),
      loom_rewriter_value_defining_op(rewriter, rhs));
  return source ? loom_scalar_replace_single_result_with_value(op, rewriter,
                                                               *source)
                : iree_ok_status();
}

static iree_status_t loom_scalar_right_shift_canonicalize(
    loom_op_t* op, loom_rewriter_t* rewriter) {
  const loom_value_id_t lhs = loom_op_const_operands(op)[0];
  const loom_value_id_t rhs = loom_op_const_operands(op)[1];
  const loom_type_t type = loom_scalar_single_result_type(rewriter, op);
  int64_t amount = 0;
  const bool has_amount = loom_scalar_query_exact_i64(rewriter, rhs, &amount);
  if (has_amount && amount == 0) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }
  if (loom_scalar_shrsi_isa(op) &&
      loom_scalar_value_facts_are_non_negative(rewriter, lhs)) {
    return loom_scalar_replace_single_result_with_binary_op(
        op, rewriter, LOOM_OP_SCALAR_SHRUI, /*instance_flags=*/0, lhs, rhs);
  }
  if (!has_amount || !loom_scalar_shift_amount_is_valid(type, amount)) {
    return iree_ok_status();
  }
  if (loom_scalar_value_facts_are_exact_i64(rewriter, lhs, 0)) {
    return loom_scalar_replace_single_result_with_i64_constant(op, rewriter, 0);
  }
  const loom_op_t* inner = loom_rewriter_value_defining_op(rewriter, lhs);
  if (!inner || inner->kind != op->kind ||
      !loom_scalar_can_retire(rewriter, lhs)) {
    return iree_ok_status();
  }
  int64_t inner_amount = 0;
  if (!loom_scalar_query_exact_i64(rewriter, loom_op_const_operands(inner)[1],
                                   &inner_amount) ||
      !loom_scalar_shift_amount_is_valid(type, inner_amount)) {
    return iree_ok_status();
  }
  return loom_scalar_replace_single_result_with_scaled_shift(
      op, rewriter, op->kind, /*instance_flags=*/0,
      loom_op_const_operands(inner)[0], inner_amount + amount, rhs);
}

iree_status_t loom_scalar_shrsi_canonicalize(loom_op_t* op,
                                             loom_rewriter_t* rewriter) {
  return loom_scalar_right_shift_canonicalize(op, rewriter);
}

iree_status_t loom_scalar_shrui_canonicalize(loom_op_t* op,
                                             loom_rewriter_t* rewriter) {
  return loom_scalar_right_shift_canonicalize(op, rewriter);
}

static iree_status_t loom_scalar_rotation_canonicalize(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t lhs,
    loom_value_id_t rhs) {
  int64_t amount = 0;
  if (!loom_scalar_query_exact_i64(rewriter, rhs, &amount)) {
    return iree_ok_status();
  }
  if (amount == 0) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }
  loom_type_t type = loom_scalar_single_result_type(rewriter, op);
  int64_t normalized_amount = 0;
  if (!loom_scalar_normalize_rotate_amount(type, amount, &normalized_amount)) {
    return iree_ok_status();
  }
  if (normalized_amount == 0) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, lhs);
  }
  if (normalized_amount == amount) {
    return iree_ok_status();
  }

  loom_builder_set_before(&rewriter->builder, op);
  loom_value_id_t normalized_value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_materialize_or_reuse_integer_constant(
      op, rewriter, rhs, normalized_amount, type, &normalized_value));
  return loom_rewriter_set_operand(rewriter, op, /*operand_index=*/1,
                                   normalized_value);
}

iree_status_t loom_scalar_rotli_canonicalize(loom_op_t* op,
                                             loom_rewriter_t* rewriter) {
  return loom_scalar_rotation_canonicalize(
      op, rewriter, loom_scalar_rotli_lhs(op), loom_scalar_rotli_rhs(op));
}

iree_status_t loom_scalar_rotri_canonicalize(loom_op_t* op,
                                             loom_rewriter_t* rewriter) {
  return loom_scalar_rotation_canonicalize(
      op, rewriter, loom_scalar_rotri_lhs(op), loom_scalar_rotri_rhs(op));
}

//===----------------------------------------------------------------------===//
// Conversions
//===----------------------------------------------------------------------===//

iree_status_t loom_scalar_fptrunc_canonicalize(loom_op_t* op,
                                               loom_rewriter_t* rewriter) {
  loom_value_id_t input = loom_scalar_fptrunc_input(op);
  loom_op_t* input_def = loom_rewriter_value_defining_op(rewriter, input);
  // Relaxed narrowing permits preserving the original value. The widening
  // must remain exact so its other users observe the same value.
  if (input_def && loom_scalar_extf_isa(input_def) &&
      input_def->instance_flags == 0) {
    loom_value_id_t inner_input = loom_scalar_extf_input(input_def);
    if (loom_type_equal(loom_module_value_type(rewriter->module, inner_input),
                        loom_scalar_single_result_type(rewriter, op))) {
      return loom_scalar_replace_single_result_with_value(op, rewriter,
                                                          inner_input);
    }
  }
  return iree_ok_status();
}

iree_status_t loom_scalar_trunci_canonicalize(loom_op_t* op,
                                              loom_rewriter_t* rewriter) {
  loom_value_id_t input = loom_scalar_trunci_input(op);
  loom_type_t result_type = loom_scalar_single_result_type(rewriter, op);
  loom_op_t* input_def = loom_rewriter_value_defining_op(rewriter, input);
  if (input_def && loom_scalar_extsi_isa(input_def)) {
    loom_value_id_t inner_input = loom_scalar_extsi_input(input_def);
    if (loom_type_equal(loom_module_value_type(rewriter->module, inner_input),
                        result_type)) {
      return loom_scalar_replace_single_result_with_value(op, rewriter,
                                                          inner_input);
    }
  }
  if (input_def && loom_scalar_extui_isa(input_def)) {
    loom_value_id_t inner_input = loom_scalar_extui_input(input_def);
    if (loom_type_equal(loom_module_value_type(rewriter->module, inner_input),
                        result_type)) {
      return loom_scalar_replace_single_result_with_value(op, rewriter,
                                                          inner_input);
    }
  }
  return iree_ok_status();
}

iree_status_t loom_scalar_bitcast_canonicalize(loom_op_t* op,
                                               loom_rewriter_t* rewriter) {
  loom_value_id_t input = loom_scalar_bitcast_input(op);
  loom_type_t input_type = loom_module_value_type(rewriter->module, input);
  loom_type_t result_type = loom_scalar_single_result_type(rewriter, op);
  if (loom_type_equal(input_type, result_type)) {
    return loom_scalar_replace_single_result_with_value(op, rewriter, input);
  }

  loom_op_t* input_def = loom_rewriter_value_defining_op(rewriter, input);
  if (!input_def || !loom_scalar_bitcast_isa(input_def)) {
    return iree_ok_status();
  }
  loom_value_id_t inner_input = loom_scalar_bitcast_input(input_def);
  if (!loom_type_equal(loom_module_value_type(rewriter->module, inner_input),
                       result_type)) {
    return iree_ok_status();
  }
  return loom_scalar_replace_single_result_with_value(op, rewriter,
                                                      inner_input);
}
