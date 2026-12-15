// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/scalar/wide_division_legalization.h"

#include <stdint.h>

#include "iree/base/internal/math.h"
#include "loom/ops/builder.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/transforms/scalar/division_refinement.h"
#include "loom/util/fact_table.h"
#include "loom/util/predicate_facts.h"

typedef enum loom_scalar_wide_division_result_e {
  LOOM_SCALAR_WIDE_DIVISION_QUOTIENT,
  LOOM_SCALAR_WIDE_DIVISION_REMAINDER,
  LOOM_SCALAR_WIDE_DIVISION_PAIR,
} loom_scalar_wide_division_result_t;

typedef struct loom_scalar_wide_division_match_t {
  // Original full-width dividend.
  loom_value_id_t dividend;
  // Original nonzero divisor.
  loom_value_id_t divisor;
  // Original i64 or index type shared by the operands and results.
  loom_type_t source_type;
  // Source operation's quotient, remainder, or fused result contract.
  loom_scalar_wide_division_result_t result;
  // Whether source operands use signed, truncation-toward-zero semantics.
  bool is_signed;
  // Whether the dividend's unsigned magnitude fits a single i32 word.
  bool word_dividend;
  // Unsigned magnitude of a known divisor, or zero for a runtime value.
  uint64_t constant_divisor;
  // Positive word divisor bound, or zero for an unrestricted divisor.
  uint32_t divisor_maximum;
  // Largest safe remainder recurrence chunk derived from divisor_maximum.
  uint8_t chunk_width;
} loom_scalar_wide_division_match_t;

static bool loom_scalar_match_wide_division(
    const loom_target_legalization_context_t* context, const loom_op_t* op,
    loom_scalar_wide_division_match_t* out_match) {
  loom_scalar_wide_division_result_t result;
  switch (op->kind) {
    case LOOM_OP_SCALAR_DIVSI:
    case LOOM_OP_SCALAR_DIVUI:
    case LOOM_OP_INDEX_DIV:
      result = LOOM_SCALAR_WIDE_DIVISION_QUOTIENT;
      break;
    case LOOM_OP_SCALAR_REMSI:
    case LOOM_OP_SCALAR_REMUI:
    case LOOM_OP_INDEX_REM:
      result = LOOM_SCALAR_WIDE_DIVISION_REMAINDER;
      break;
    case LOOM_OP_SCALAR_DIVREMSI:
    case LOOM_OP_SCALAR_DIVREMUI:
    case LOOM_OP_INDEX_DIVREM:
      result = LOOM_SCALAR_WIDE_DIVISION_PAIR;
      break;
    default:
      return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(op);
  const loom_type_t source_type =
      loom_module_value_type(context->module, operands[0]);
  const loom_scalar_type_t element_type = loom_type_element_type(source_type);
  if (!loom_type_is_scalar(source_type) ||
      (element_type != LOOM_SCALAR_TYPE_I64 &&
       element_type != LOOM_SCALAR_TYPE_INDEX)) {
    return false;
  }
  const loom_value_facts_t divisor_facts =
      context->fact_table
          ? loom_value_fact_table_lookup(context->fact_table, operands[1])
          : loom_value_facts_unknown();
  // A target can reserve constants for a late Low plan. Otherwise an
  // unhandled pair first becomes a quotient and a multiply-subtract, so
  // only its quotient needs the exact-divisor expansion. Index division
  // uses the target's address width.
  int64_t exact_divisor = 0;
  if (loom_value_facts_as_exact_i64(divisor_facts, &exact_divisor) &&
      (element_type == LOOM_SCALAR_TYPE_INDEX || exact_divisor == 0 ||
       result == LOOM_SCALAR_WIDE_DIVISION_PAIR ||
       context->wide_division_strategy ==
           LOOM_TARGET_WIDE_DIVISION_CONSTANT_PLAN)) {
    return false;
  }
  const loom_value_facts_t dividend_facts =
      context->fact_table
          ? loom_value_fact_table_lookup(context->fact_table, operands[0])
          : loom_value_facts_unknown();
  if (element_type == LOOM_SCALAR_TYPE_INDEX) {
    if (!loom_value_facts_is_non_negative(dividend_facts) ||
        !loom_value_facts_is_positive(divisor_facts)) {
      return false;
    }
  }
  const bool is_signed = loom_scalar_divsi_isa(op) ||
                         loom_scalar_remsi_isa(op) ||
                         loom_scalar_divremsi_isa(op);
  const uint32_t divisor_maximum =
      !is_signed && loom_value_facts_is_positive(divisor_facts) &&
              loom_value_facts_fit_unsigned_bit_count(divisor_facts, 32)
          ? (uint32_t)divisor_facts.range_hi
          : 0;
  *out_match = (loom_scalar_wide_division_match_t){
      .dividend = operands[0],
      .divisor = operands[1],
      .source_type = source_type,
      .result = result,
      .is_signed = is_signed,
      .constant_divisor = is_signed ? iree_math_magnitude_i64(exact_divisor)
                                    : (uint64_t)exact_divisor,
      .word_dividend =
          is_signed
              ? dividend_facts.range_lo >= -(int64_t)UINT32_MAX &&
                    dividend_facts.range_hi <= UINT32_MAX
              : loom_value_facts_fit_unsigned_bit_count(dividend_facts, 32),
      .divisor_maximum = divisor_maximum,
      .chunk_width = divisor_maximum <= 1
                         ? 0
                         : (uint8_t)iree_math_count_leading_zeros_u32(
                               divisor_maximum - 1u),
  };
  return true;
}

static bool loom_scalar_match_wide_division_rule(
    const loom_target_legalizer_entry_t* entry,
    const loom_target_legalization_context_t* context, const loom_op_t* op) {
  (void)entry;
  loom_scalar_wide_division_match_t match;
  return loom_scalar_match_wide_division(context, op, &match);
}

// Keep the two most frequent constructors out of line. Inlining duplicates
// their result access and error handling at every arithmetic step.
IREE_ATTRIBUTE_NOINLINE static iree_status_t
loom_scalar_wide_division_build_constant(loom_builder_t* builder, int64_t value,
                                         loom_scalar_type_t element_type,
                                         loom_location_id_t location,
                                         loom_value_id_t* out_value) {
  loom_op_t* constant_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
      builder, loom_attr_i64(value), loom_type_scalar(element_type), location,
      &constant_op));
  *out_value = loom_scalar_constant_result(constant_op);
  return iree_ok_status();
}

// All arithmetic here uses wrapping semantics. Shifts, masks, and the
// quotient recurrence share the same two-operand scalar operation shape.
IREE_ATTRIBUTE_NOINLINE static iree_status_t
loom_scalar_wide_division_build_binary(loom_builder_t* builder,
                                       loom_op_kind_t kind, loom_value_id_t lhs,
                                       loom_value_id_t rhs, loom_type_t type,
                                       loom_location_id_t location,
                                       loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_builder_build_binary_op(
      builder, kind, /*instance_flags=*/0, lhs, rhs, type, location, &op));
  *out_value = loom_op_results(op)[0];
  return iree_ok_status();
}

static iree_status_t loom_scalar_wide_division_build_immediate(
    loom_builder_t* builder, loom_op_kind_t kind, loom_value_id_t lhs,
    int64_t immediate, loom_type_t type, loom_location_id_t location,
    loom_value_id_t* out_value) {
  loom_value_id_t rhs = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_constant(
      builder, immediate, loom_type_element_type(type), location, &rhs));
  return loom_scalar_wide_division_build_binary(builder, kind, lhs, rhs, type,
                                                location, out_value);
}

static iree_status_t loom_scalar_wide_division_build_compare(
    loom_builder_t* builder, loom_scalar_cmpi_predicate_t predicate,
    loom_value_id_t lhs, loom_value_id_t rhs, loom_location_id_t location,
    loom_value_id_t* out_condition) {
  loom_op_t* compare_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_cmpi_build(builder, predicate, lhs, rhs,
                                              location, &compare_op));
  *out_condition = loom_scalar_cmpi_result(compare_op);
  return iree_ok_status();
}

static iree_status_t loom_scalar_wide_division_build_select(
    loom_builder_t* builder, loom_value_id_t condition,
    loom_value_id_t true_value, loom_value_id_t false_value, loom_type_t type,
    loom_location_id_t location, loom_value_id_t* out_value) {
  loom_op_t* select_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_select_build(
      builder, condition, true_value, false_value, type, location, &select_op));
  *out_value = loom_scf_select_result(select_op);
  return iree_ok_status();
}

static iree_status_t loom_scalar_wide_division_build_divrem(
    loom_builder_t* builder, loom_value_id_t dividend, loom_value_id_t divisor,
    loom_location_id_t location, loom_value_id_t* out_quotient,
    loom_value_id_t* out_remainder) {
  const loom_type_t result_types[2] = {
      loom_type_scalar(LOOM_SCALAR_TYPE_I32),
      loom_type_scalar(LOOM_SCALAR_TYPE_I32),
  };
  loom_op_t* division_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_divremui_build(
      builder, dividend, divisor, result_types, location, &division_op));
  *out_quotient = loom_scalar_divremui_quotient(division_op);
  *out_remainder = loom_scalar_divremui_remainder(division_op);
  return iree_ok_status();
}

static iree_status_t loom_scalar_wide_division_cast_input_to_i64(
    loom_builder_t* builder, loom_value_id_t input, loom_type_t input_type,
    loom_location_id_t location, loom_value_id_t* out_value) {
  if (loom_type_element_type(input_type) == LOOM_SCALAR_TYPE_I64) {
    *out_value = input;
    return iree_ok_status();
  }
  loom_op_t* cast_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_cast_build(
      builder, input, input_type, loom_type_scalar(LOOM_SCALAR_TYPE_I64),
      location, &cast_op));
  *out_value = loom_index_cast_result(cast_op);
  return iree_ok_status();
}

static iree_status_t loom_scalar_wide_division_build_assume_range(
    loom_builder_t* builder, loom_value_id_t value, int64_t minimum,
    int64_t maximum, loom_type_t type, loom_location_id_t location,
    loom_value_id_t* out_value) {
  const loom_predicate_t range = {
      .kind = LOOM_PREDICATE_RANGE,
      .arg_count = 3,
      .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_CONST,
                   LOOM_PRED_ARG_CONST},
      .args = {value, minimum, maximum},
  };
  loom_op_t* assume_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_assume_build(
      builder, &value, 1, &range, 1, &type, 1, location, &assume_op));
  *out_value = loom_scalar_assume_results(assume_op).values[0];
  return iree_ok_status();
}

static iree_status_t loom_scalar_wide_division_extract_word(
    loom_builder_t* builder, loom_value_id_t value, uint32_t offset,
    loom_location_id_t location, loom_value_id_t* out_value) {
  loom_op_t* extract_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_bitfield_extractu_build(
      builder, value, offset, /*width=*/32,
      loom_type_scalar(LOOM_SCALAR_TYPE_I32), location, &extract_op));
  *out_value = loom_scalar_bitfield_extractu_result(extract_op);
  return iree_ok_status();
}

static iree_status_t loom_scalar_wide_division_extend_word(
    loom_builder_t* builder, loom_value_id_t value, loom_location_id_t location,
    loom_value_id_t* out_value) {
  loom_op_t* extend_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_extui_build(
      builder, value, loom_type_scalar(LOOM_SCALAR_TYPE_I32),
      loom_type_scalar(LOOM_SCALAR_TYPE_I64), location, &extend_op));
  *out_value = loom_scalar_extui_result(extend_op);
  return iree_ok_status();
}

static iree_status_t loom_scalar_wide_division_build_word_dividend(
    loom_builder_t* builder, loom_value_id_t dividend, loom_value_id_t divisor,
    loom_location_id_t location, loom_value_id_t* out_quotient,
    loom_value_id_t* out_remainder) {
  const loom_type_t word_type = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_value_id_t numerator = LOOM_VALUE_ID_INVALID;
  loom_value_id_t low = LOOM_VALUE_ID_INVALID;
  loom_value_id_t high = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extract_word(
      builder, dividend, 0, location, &numerator));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extract_word(
      builder, divisor, 0, location, &low));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extract_word(
      builder, divisor, 32, location, &high));
  loom_value_id_t zero = LOOM_VALUE_ID_INVALID;
  loom_value_id_t one = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_constant(
      builder, 0, LOOM_SCALAR_TYPE_I32, location, &zero));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_constant(
      builder, 1, LOOM_SCALAR_TYPE_I32, location, &one));
  loom_value_id_t wide_divisor = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_compare(
      builder, LOOM_SCALAR_CMPI_PREDICATE_NE, high, zero, location,
      &wide_divisor));
  // A nonzero high word makes the divisor larger than the dividend. Its low
  // word may be zero, so use a harmless word division for that discarded path.
  // A zero source divisor still reaches division by zero, preserving its
  // execution condition instead of silently making it a defined operation.
  loom_value_id_t word_divisor = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_select(
      builder, wide_divisor, one, low, word_type, location, &word_divisor));
  loom_value_id_t quotient = LOOM_VALUE_ID_INVALID;
  loom_value_id_t remainder = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_divrem(
      builder, numerator, word_divisor, location, &quotient, &remainder));
  if (out_quotient) {
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_select(
        builder, wide_divisor, zero, quotient, word_type, location, &quotient));
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extend_word(
        builder, quotient, location, out_quotient));
  }
  if (out_remainder) {
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_select(
        builder, wide_divisor, numerator, remainder, word_type, location,
        &remainder));
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extend_word(
        builder, remainder, location, out_remainder));
  }
  return iree_ok_status();
}

static iree_status_t loom_scalar_wide_division_join_words(
    loom_builder_t* builder, loom_value_id_t low, loom_value_id_t high,
    loom_location_id_t location, loom_value_id_t* out_value) {
  const loom_type_t i64_type = loom_type_scalar(LOOM_SCALAR_TYPE_I64);
  IREE_RETURN_IF_ERROR(
      loom_scalar_wide_division_extend_word(builder, low, location, &low));
  IREE_RETURN_IF_ERROR(
      loom_scalar_wide_division_extend_word(builder, high, location, &high));
  loom_value_id_t shift = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_constant(
      builder, 32, LOOM_SCALAR_TYPE_I64, location, &shift));
  loom_value_id_t upper = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_SHLI, high, shift, i64_type, location, &upper));
  return loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_ORI, upper, low, i64_type, location, out_value);
}

static iree_status_t loom_scalar_wide_division_split_inputs(
    loom_builder_t* builder, const loom_scalar_wide_division_match_t* match,
    loom_location_id_t location, loom_value_id_t* out_low,
    loom_value_id_t* out_high, loom_value_id_t* out_divisor) {
  const loom_type_t i32_type = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  const loom_type_t i64_type = loom_type_scalar(LOOM_SCALAR_TYPE_I64);
  loom_value_id_t dividend = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_cast_input_to_i64(
      builder, match->dividend, match->source_type, location, &dividend));
  loom_value_id_t divisor = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_cast_input_to_i64(
      builder, match->divisor, match->source_type, location, &divisor));

  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extract_word(
      builder, dividend, 0, location, out_low));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extract_word(
      builder, dividend, 32, location, out_high));

  loom_op_t* divisor_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_trunci_build(
      builder, divisor, i64_type, i32_type, location, &divisor_op));
  *out_divisor = loom_scalar_trunci_result(divisor_op);
  if (match->divisor_maximum <= INT32_MAX) {
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_assume_range(
        builder, *out_divisor, 1, match->divisor_maximum, i32_type, location,
        out_divisor));
  } else {
    // Truncation preserves nonzero for a word divisor, but the complete
    // unsigned word domain cannot be expressed as a positive i32 range.
    const loom_predicate_t nonzero = {
        .kind = LOOM_PREDICATE_NE,
        .arg_count = 2,
        .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_CONST,
                     LOOM_PRED_ARG_NONE},
        .args = {*out_divisor, 0, 0},
    };
    loom_op_t* assume_op = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_assume_build(builder, out_divisor, 1,
                                                  &nonzero, 1, &i32_type, 1,
                                                  location, &assume_op));
    *out_divisor = loom_scalar_assume_results(assume_op).values[0];
  }
  return iree_ok_status();
}

static iree_status_t loom_scalar_wide_division_build_bounded(
    loom_builder_t* builder, const loom_scalar_wide_division_match_t* match,
    loom_location_id_t location, loom_value_id_t* out_remainder) {
  const loom_type_t i32_type = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  // Reduce the high word first, then consume the low word from most to least
  // significant chunk. The fact-derived width guarantees
  //   remainder * 2^width + chunk <= UINT32_MAX
  // for every step, so each recurrence is an exact i32 remainder on targets
  // without a native wide operation.
  loom_value_id_t low = LOOM_VALUE_ID_INVALID;
  loom_value_id_t high = LOOM_VALUE_ID_INVALID;
  loom_value_id_t divisor = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_split_inputs(
      builder, match, location, &low, &high, &divisor));

  loom_value_id_t remainder = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_REMUI, high, divisor, i32_type, location,
      &remainder));
  uint32_t remaining_width = 32;
  while (remaining_width != 0) {
    const bool is_first_chunk = remaining_width == 32;
    const uint32_t width = iree_min(remaining_width, match->chunk_width);
    remaining_width -= width;

    loom_value_id_t chunk = low;
    if (remaining_width != 0) {
      IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_immediate(
          builder, LOOM_OP_SCALAR_SHRUI, chunk, remaining_width, i32_type,
          location, &chunk));
    }
    if (!is_first_chunk) {
      const uint32_t mask = (UINT32_C(1) << width) - 1u;
      IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_immediate(
          builder, LOOM_OP_SCALAR_ANDI, chunk, mask, i32_type, location,
          &chunk));
    }

    loom_value_id_t shifted_remainder = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_immediate(
        builder, LOOM_OP_SCALAR_SHLI, remainder, width, i32_type, location,
        &shifted_remainder));
    loom_value_id_t combined = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, LOOM_OP_SCALAR_ADDI, shifted_remainder, chunk, i32_type,
        location, &combined));
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, LOOM_OP_SCALAR_REMUI, combined, divisor, i32_type, location,
        &remainder));
  }
  *out_remainder = remainder;
  return iree_ok_status();
}

static iree_status_t loom_scalar_wide_division_build_halfwords(
    loom_builder_t* builder, loom_value_id_t value,
    loom_value_id_t halfword_mask, loom_value_id_t halfword_shift,
    loom_location_id_t location, loom_value_id_t* out_low,
    loom_value_id_t* out_high) {
  const loom_type_t i32_type = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_ANDI, value, halfword_mask, i32_type, location,
      out_low));
  return loom_scalar_wide_division_build_binary(builder, LOOM_OP_SCALAR_SHRUI,
                                                value, halfword_shift, i32_type,
                                                location, out_high);
}

static iree_status_t loom_scalar_wide_division_correct_digit(
    loom_builder_t* builder, loom_value_id_t divisor_high,
    loom_value_id_t divisor_low, loom_value_id_t next_digit,
    loom_value_id_t halfword_base, loom_value_id_t one,
    loom_value_id_t halfword_shift, loom_location_id_t location,
    loom_value_id_t* inout_quotient, loom_value_id_t* inout_remainder) {
  // Correct a base-2^16 quotient estimate. Normalization permits at most two
  // decrements in total. The explicit quotient >= base case handles estimate
  // overflow; two guarded passes implement the low-divisor-half test. Once the
  // partial remainder reaches the base, the estimate is known safe and the
  // remaining correction selects are inert.
  const loom_type_t i32_type = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_value_id_t decremented = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_SUBI, *inout_quotient, one, i32_type, location,
      &decremented));
  loom_value_id_t increased_remainder = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_ADDI, *inout_remainder, divisor_high, i32_type,
      location, &increased_remainder));
  loom_value_id_t estimate_overflow = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_compare(
      builder, LOOM_SCALAR_CMPI_PREDICATE_UGE, *inout_quotient, halfword_base,
      location, &estimate_overflow));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_select(
      builder, estimate_overflow, decremented, *inout_quotient, i32_type,
      location, inout_quotient));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_select(
      builder, estimate_overflow, increased_remainder, *inout_remainder,
      i32_type, location, inout_remainder));

  for (uint32_t i = 0; i < 2; ++i) {
    loom_value_id_t product = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, LOOM_OP_SCALAR_MULI, *inout_quotient, divisor_low, i32_type,
        location, &product));
    loom_value_id_t shifted_remainder = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, LOOM_OP_SCALAR_SHLI, *inout_remainder, halfword_shift,
        i32_type, location, &shifted_remainder));
    loom_value_id_t comparison_limit = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, LOOM_OP_SCALAR_ADDI, shifted_remainder, next_digit, i32_type,
        location, &comparison_limit));
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, LOOM_OP_SCALAR_SUBI, *inout_quotient, one, i32_type, location,
        &decremented));
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, LOOM_OP_SCALAR_ADDI, *inout_remainder, divisor_high, i32_type,
        location, &increased_remainder));
    loom_value_id_t product_too_large = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_compare(
        builder, LOOM_SCALAR_CMPI_PREDICATE_UGT, product, comparison_limit,
        location, &product_too_large));
    loom_value_id_t corrected_quotient = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_select(
        builder, product_too_large, decremented, *inout_quotient, i32_type,
        location, &corrected_quotient));
    loom_value_id_t corrected_remainder = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_select(
        builder, product_too_large, increased_remainder, *inout_remainder,
        i32_type, location, &corrected_remainder));
    loom_value_id_t correction_active = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_compare(
        builder, LOOM_SCALAR_CMPI_PREDICATE_ULT, *inout_remainder,
        halfword_base, location, &correction_active));
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_select(
        builder, correction_active, corrected_quotient, *inout_quotient,
        i32_type, location, inout_quotient));
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_select(
        builder, correction_active, corrected_remainder, *inout_remainder,
        i32_type, location, inout_remainder));
  }
  return iree_ok_status();
}

static iree_status_t loom_scalar_wide_division_estimate_digit(
    loom_builder_t* builder, loom_value_id_t dividend,
    loom_value_id_t divisor_high, loom_value_id_t divisor_low,
    loom_value_id_t next_digit, loom_value_id_t halfword_base,
    loom_value_id_t one, loom_value_id_t halfword_shift,
    loom_location_id_t location, loom_value_id_t* out_quotient) {
  loom_value_id_t quotient = LOOM_VALUE_ID_INVALID;
  loom_value_id_t remainder = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_divrem(
      builder, dividend, divisor_high, location, &quotient, &remainder));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_correct_digit(
      builder, divisor_high, divisor_low, next_digit, halfword_base, one,
      halfword_shift, location, &quotient, &remainder));
  *out_quotient = quotient;
  return iree_ok_status();
}

static iree_status_t loom_scalar_wide_division_build_normalized_pair(
    loom_builder_t* builder, loom_value_id_t low, loom_value_id_t reduced_high,
    loom_value_id_t divisor, loom_location_id_t location,
    loom_value_id_t* out_normalization_shift,
    loom_value_id_t* out_normalized_divisor,
    loom_value_id_t* out_normalized_low, loom_value_id_t* out_normalized_high) {
  const loom_type_t i32_type = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  const loom_type_t i64_type = loom_type_scalar(LOOM_SCALAR_TYPE_I64);
  loom_op_t* count_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scalar_ctlzi_build(builder, divisor, i32_type, location, &count_op));
  *out_normalization_shift = loom_scalar_ctlzi_result(count_op);
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_SHLI, divisor, *out_normalization_shift, i32_type,
      location, out_normalized_divisor));

  loom_value_id_t reduced_dividend = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_join_words(
      builder, low, reduced_high, location, &reduced_dividend));
  loom_value_id_t wide_shift = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extend_word(
      builder, *out_normalization_shift, location, &wide_shift));
  loom_value_id_t normalized_dividend = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_SHLI, reduced_dividend, wide_shift, i64_type,
      location, &normalized_dividend));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extract_word(
      builder, normalized_dividend, 0, location, out_normalized_low));
  return loom_scalar_wide_division_extract_word(
      builder, normalized_dividend, 32, location, out_normalized_high);
}

static iree_status_t loom_scalar_wide_division_build_word_divrem(
    loom_builder_t* builder, loom_value_id_t low, loom_value_id_t high,
    loom_value_id_t divisor, loom_location_id_t location,
    loom_value_id_t* out_quotient, loom_value_id_t* out_remainder) {
  // Reduce the high word first, making the remaining quotient fit one word.
  // Its two base-2^16 digits use exact u32 division and fixed corrections.
  // A remainder-only caller does not materialize the quotient's word assembly.
  const loom_type_t i32_type = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_value_id_t quotient_upper = LOOM_VALUE_ID_INVALID;
  loom_value_id_t reduced_high = LOOM_VALUE_ID_INVALID;
  if (out_quotient) {
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_divrem(
        builder, high, divisor, location, &quotient_upper, &reduced_high));
  } else {
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, LOOM_OP_SCALAR_REMUI, high, divisor, i32_type, location,
        &reduced_high));
  }

  loom_value_id_t normalization_shift = LOOM_VALUE_ID_INVALID;
  loom_value_id_t normalized_divisor = LOOM_VALUE_ID_INVALID;
  loom_value_id_t normalized_low = LOOM_VALUE_ID_INVALID;
  loom_value_id_t normalized_high = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_normalized_pair(
      builder, low, reduced_high, divisor, location, &normalization_shift,
      &normalized_divisor, &normalized_low, &normalized_high));

  loom_value_id_t halfword_mask = LOOM_VALUE_ID_INVALID;
  loom_value_id_t halfword_base = LOOM_VALUE_ID_INVALID;
  loom_value_id_t halfword_shift = LOOM_VALUE_ID_INVALID;
  loom_value_id_t one = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_constant(
      builder, UINT16_MAX, LOOM_SCALAR_TYPE_I32, location, &halfword_mask));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_constant(
      builder, UINT32_C(1) << 16, LOOM_SCALAR_TYPE_I32, location,
      &halfword_base));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_constant(
      builder, 16, LOOM_SCALAR_TYPE_I32, location, &halfword_shift));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_constant(
      builder, 1, LOOM_SCALAR_TYPE_I32, location, &one));

  loom_value_id_t divisor_low = LOOM_VALUE_ID_INVALID;
  loom_value_id_t divisor_high = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_halfwords(
      builder, normalized_divisor, halfword_mask, halfword_shift, location,
      &divisor_low, &divisor_high));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_assume_range(
      builder, divisor_high, UINT16_C(1) << 15, UINT16_MAX, i32_type, location,
      &divisor_high));
  loom_value_id_t low_low = LOOM_VALUE_ID_INVALID;
  loom_value_id_t low_high = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_halfwords(
      builder, normalized_low, halfword_mask, halfword_shift, location,
      &low_low, &low_high));

  loom_value_id_t quotient_high = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_estimate_digit(
      builder, normalized_high, divisor_high, divisor_low, low_high,
      halfword_base, one, halfword_shift, location, &quotient_high));
  loom_value_id_t shifted_high = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_SHLI, normalized_high, halfword_shift, i32_type,
      location, &shifted_high));
  loom_value_id_t middle_source = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_ADDI, shifted_high, low_high, i32_type, location,
      &middle_source));
  loom_value_id_t high_product = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_MULI, quotient_high, normalized_divisor, i32_type,
      location, &high_product));
  loom_value_id_t middle = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_SUBI, middle_source, high_product, i32_type,
      location, &middle));

  loom_value_id_t quotient_low = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_estimate_digit(
      builder, middle, divisor_high, divisor_low, low_low, halfword_base, one,
      halfword_shift, location, &quotient_low));
  loom_value_id_t shifted_middle = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_SHLI, middle, halfword_shift, i32_type, location,
      &shifted_middle));
  loom_value_id_t remainder_source = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_ADDI, shifted_middle, low_low, i32_type, location,
      &remainder_source));
  loom_value_id_t low_product = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_MULI, quotient_low, normalized_divisor, i32_type,
      location, &low_product));
  loom_value_id_t normalized_remainder = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_SUBI, remainder_source, low_product, i32_type,
      location, &normalized_remainder));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_SHRUI, normalized_remainder, normalization_shift,
      i32_type, location, out_remainder));
  if (out_quotient) {
    loom_value_id_t shifted_quotient = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_immediate(
        builder, LOOM_OP_SCALAR_SHLI, quotient_high, 16, i32_type, location,
        &shifted_quotient));
    loom_value_id_t quotient_lower = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, LOOM_OP_SCALAR_ORI, shifted_quotient, quotient_low, i32_type,
        location, &quotient_lower));
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_join_words(
        builder, quotient_lower, quotient_upper, location, out_quotient));
  }
  return iree_ok_status();
}

static iree_status_t loom_scalar_wide_division_build_general(
    loom_builder_t* builder, loom_value_id_t dividend, loom_value_id_t divisor,
    loom_location_id_t location, loom_value_id_t* out_quotient,
    loom_value_id_t* out_remainder) {
  // Let s = clz(high(divisor)), including s=32 for a one-word divisor.
  // Dividing dividend >> (32-s) by high(divisor << s) gives an estimate
  // that is exact for word divisors and at most one high otherwise. Both
  // domains share the same normalized two-by-one word division, with no
  // runtime branch or bit-at-a-time loop.
  const loom_type_t i32_type = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  const loom_type_t i64_type = loom_type_scalar(LOOM_SCALAR_TYPE_I64);
  loom_value_id_t high = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extract_word(
      builder, divisor, 32, location, &high));
  loom_op_t* count_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scalar_ctlzi_build(builder, high, i32_type, location, &count_op));
  loom_value_id_t shift = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extend_word(
      builder, loom_scalar_ctlzi_result(count_op), location, &shift));
  loom_value_id_t normalized_divisor = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_SHLI, divisor, shift, i64_type, location,
      &normalized_divisor));
  loom_value_id_t divisor_word = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extract_word(
      builder, normalized_divisor, 32, location, &divisor_word));
  loom_value_id_t divisor_low = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extract_word(
      builder, normalized_divisor, 0, location, &divisor_low));

  loom_value_id_t word_width = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_constant(
      builder, 32, LOOM_SCALAR_TYPE_I64, location, &word_width));
  loom_value_id_t right_shift = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_SUBI, word_width, shift, i64_type, location,
      &right_shift));
  loom_value_id_t upper = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_SHRUI, dividend, right_shift, i64_type, location,
      &upper));
  // Preserve the bounded division as source IR so targets with a native
  // two-word divider can select it. The portable fallback handles this
  // strictly narrower divisor domain directly, without renormalizing it.
  loom_value_id_t extended_divisor = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extend_word(
      builder, divisor_word, location, &extended_divisor));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_assume_range(
      builder, extended_divisor, 1, UINT32_MAX, i64_type, location,
      &extended_divisor));
  const loom_type_t division_types[2] = {i64_type, i64_type};
  loom_op_t* division_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scalar_divremui_build(builder, upper, extended_divisor,
                                 division_types, location, &division_op));
  loom_value_id_t quotient = loom_scalar_divremui_quotient(division_op);
  loom_value_id_t remainder = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extract_word(
      builder, loom_scalar_divremui_remainder(division_op), 0, location,
      &remainder));

  // For a full-width divisor, write divisor = K*v+r with K=2^(32-s),
  // v>=2^31 and r<K. The real quotient estimate exceeds the exact ratio by
  // less than 4*(K-1)/K^2 <= 1. The low-word product test therefore needs
  // only one decrement. For a word divisor its low normalized word is zero,
  // making the same test false even when the quotient occupies two words.
  loom_value_id_t quotient_low = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extract_word(
      builder, quotient, 0, location, &quotient_low));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extend_word(
      builder, quotient_low, location, &quotient_low));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extend_word(
      builder, divisor_low, location, &divisor_low));
  loom_value_id_t low_product = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_MULI, quotient_low, divisor_low, i64_type,
      location, &low_product));
  loom_value_id_t shifted_dividend = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_SHLI, dividend, shift, i64_type, location,
      &shifted_dividend));
  loom_value_id_t next_word = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extract_word(
      builder, shifted_dividend, 0, location, &next_word));
  loom_value_id_t limit = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_join_words(
      builder, next_word, remainder, location, &limit));
  loom_value_id_t overestimate = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_compare(
      builder, LOOM_SCALAR_CMPI_PREDICATE_UGT, low_product, limit, location,
      &overestimate));
  loom_op_t* correction_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_extui_build(
      builder, overestimate, loom_type_scalar(LOOM_SCALAR_TYPE_I1), i64_type,
      location, &correction_op));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_SUBI, quotient,
      loom_scalar_extui_result(correction_op), i64_type, location,
      out_quotient));
  if (out_remainder) {
    loom_value_id_t product = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, LOOM_OP_SCALAR_MULI, *out_quotient, divisor, i64_type,
        location, &product));
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, LOOM_OP_SCALAR_SUBI, dividend, product, i64_type, location,
        out_remainder));
  }
  return iree_ok_status();
}

// A serial word divider needs an instruction per quotient bit. For an
// unrestricted doubleword divisor, align the operands once and visit only
// the bits of the actual quotient. The body has three live doublewords.
static iree_status_t loom_scalar_wide_division_build_restoring(
    loom_builder_t* builder, loom_value_id_t dividend, loom_value_id_t divisor,
    loom_location_id_t location, loom_value_id_t* out_quotient,
    loom_value_id_t* out_remainder) {
  const loom_type_t wide = loom_type_scalar(LOOM_SCALAR_TYPE_I64);
  const loom_type_t index = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  loom_op_t *dividend_zeros = NULL, *divisor_zeros = NULL, *common = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_ctlzi_build(builder, dividend, wide,
                                               location, &dividend_zeros));
  IREE_RETURN_IF_ERROR(loom_scalar_ctlzi_build(builder, divisor, wide, location,
                                               &divisor_zeros));
  IREE_RETURN_IF_ERROR(loom_scalar_minui_build(
      builder, loom_scalar_ctlzi_result(dividend_zeros),
      loom_scalar_ctlzi_result(divisor_zeros), wide, location, &common));
  loom_value_id_t distance = LOOM_VALUE_ID_INVALID, top = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_SUBI, loom_scalar_ctlzi_result(divisor_zeros),
      loom_scalar_minui_result(common), wide, location, &distance));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_SHLI, divisor, distance, wide, location, &top));

  loom_op_t *begin = NULL, *step = NULL, *count = NULL, *end = NULL;
  IREE_RETURN_IF_ERROR(loom_index_constant_build(builder, loom_attr_i64(0),
                                                 index, location, &begin));
  IREE_RETURN_IF_ERROR(loom_index_constant_build(builder, loom_attr_i64(1),
                                                 index, location, &step));
  IREE_RETURN_IF_ERROR(
      loom_index_cast_build(builder, distance, wide, index, location, &count));
  IREE_RETURN_IF_ERROR(loom_index_add_build(
      builder, loom_index_cast_result(count), loom_index_constant_result(step),
      index, location, &end));
  loom_value_id_t bit = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_constant(
      builder, 1, LOOM_SCALAR_TYPE_I64, location, &bit));

  loom_value_id_t carried[3] = {dividend, top, LOOM_VALUE_ID_INVALID};
  const iree_host_size_t carry_count = out_quotient ? 3 : 2;
  if (out_quotient) {
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_constant(
        builder, 0, LOOM_SCALAR_TYPE_I64, location, &carried[2]));
  }
  loom_op_t* loop = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_for_build(
      builder, /*build_flags=*/0, loom_index_constant_result(begin),
      loom_index_add_result(end), loom_index_constant_result(step), carried,
      carry_count, NULL, NULL, 0, LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID,
      0, 0, location, &loop));
  loom_region_t* body = loom_scf_for_body(loop);
  const loom_builder_ip_t saved =
      loom_builder_enter_region(builder, loop, body);
  const loom_value_id_t residual = loom_region_entry_arg_id(body, 1);
  const loom_value_id_t digit = loom_region_entry_arg_id(body, 2);
  loom_value_id_t take = LOOM_VALUE_ID_INVALID,
                  difference = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_compare(
      builder, LOOM_SCALAR_CMPI_PREDICATE_UGE, residual, digit, location,
      &take));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_SUBI, residual, digit, wide, location,
      &difference));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_select(
      builder, take, difference, residual, wide, location, &carried[0]));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
      builder, LOOM_OP_SCALAR_SHRUI, digit, bit, wide, location, &carried[1]));
  if (out_quotient) {
    loom_op_t* next_bit = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_extui_build(
        builder, take, loom_type_scalar(LOOM_SCALAR_TYPE_I1), wide, location,
        &next_bit));
    loom_value_id_t doubled = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, LOOM_OP_SCALAR_SHLI, loom_region_entry_arg_id(body, 3), bit,
        wide, location, &doubled));
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, LOOM_OP_SCALAR_ORI, doubled,
        loom_scalar_extui_result(next_bit), wide, location, &carried[2]));
    *out_quotient = loom_op_results(loop)[2];
  }
  loom_op_t* yield_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scf_yield_build(builder, carried, carry_count, location, &yield_op));
  loom_builder_restore(builder, saved);
  *out_remainder = loom_op_results(loop)[0];
  return iree_ok_status();
}

// Let W = 2^32 and m = floor((2^64 - 1) / d). For d >= W, m fits a
// word. The estimate high64(n*m) is at most one short of n/d because
// 0 < 2^64 - m*d <= d. Its product with d fits exactly, so the residual
// both decides the correction and supplies the remainder.
static iree_status_t loom_scalar_wide_division_build_reciprocal(
    loom_builder_t* builder, loom_value_id_t dividend, loom_value_id_t divisor,
    const loom_scalar_wide_division_match_t* match, loom_location_id_t location,
    loom_value_id_t* out_value) {
  const uint64_t magnitude = match->constant_divisor;
  const loom_type_t type = loom_type_scalar(LOOM_SCALAR_TYPE_I64);
  if (iree_is_power_of_two_uint64(magnitude)) {
    const bool quotient = match->result == LOOM_SCALAR_WIDE_DIVISION_QUOTIENT;
    return loom_scalar_wide_division_build_immediate(
        builder, quotient ? LOOM_OP_SCALAR_SHRUI : LOOM_OP_SCALAR_ANDI,
        dividend,
        quotient ? (int64_t)iree_math_floor_log2_u64(magnitude)
                 : (int64_t)(magnitude - 1),
        type, location, out_value);
  }

  // For d > 2^63 the quotient is just the comparison n >= d.
  loom_value_id_t estimate = LOOM_VALUE_ID_INVALID;
  loom_value_id_t residual = dividend;
  if (magnitude <= INT64_MAX) {
    const uint64_t multiplier = UINT64_MAX / magnitude;
    loom_value_id_t factor = LOOM_VALUE_ID_INVALID;
    loom_value_id_t shift = LOOM_VALUE_ID_INVALID;
    loom_value_id_t high = LOOM_VALUE_ID_INVALID;
    loom_value_id_t upper = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_constant(
        builder, (int64_t)multiplier, LOOM_SCALAR_TYPE_I64, location, &factor));
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_constant(
        builder, 32, LOOM_SCALAR_TYPE_I64, location, &shift));
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, LOOM_OP_SCALAR_SHRUI, dividend, shift, type, location, &high));
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, LOOM_OP_SCALAR_MULI, high, factor, type, location, &upper));

    // Rounding n down to a word boundary discards at most W-1. Include
    // the low product's carry only if that loss plus the reciprocal error
    // (2^64 - m*d) could exceed d and require a second correction.
    const uint64_t reciprocal_error = UINT64_MAX % magnitude + 1;
    if (reciprocal_error + UINT32_MAX > magnitude) {
      loom_value_id_t low = LOOM_VALUE_ID_INVALID;
      loom_value_id_t low_product = LOOM_VALUE_ID_INVALID;
      loom_value_id_t carry = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_immediate(
          builder, LOOM_OP_SCALAR_ANDI, dividend, UINT32_MAX, type, location,
          &low));
      IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
          builder, LOOM_OP_SCALAR_MULI, low, factor, type, location,
          &low_product));
      IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
          builder, LOOM_OP_SCALAR_SHRUI, low_product, shift, type, location,
          &carry));
      IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
          builder, LOOM_OP_SCALAR_ADDI, upper, carry, type, location, &upper));
    }
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, LOOM_OP_SCALAR_SHRUI, upper, shift, type, location,
        &estimate));
    loom_value_id_t product = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, LOOM_OP_SCALAR_MULI, estimate, divisor, type, location,
        &product));
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, LOOM_OP_SCALAR_SUBI, dividend, product, type, location,
        &residual));
  }
  loom_value_id_t correct = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_compare(
      builder, LOOM_SCALAR_CMPI_PREDICATE_UGE, residual, divisor, location,
      &correct));
  if (match->result == LOOM_SCALAR_WIDE_DIVISION_QUOTIENT) {
    loom_op_t* increment = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_extui_build(
        builder, correct, loom_type_scalar(LOOM_SCALAR_TYPE_I1), type, location,
        &increment));
    *out_value = loom_scalar_extui_result(increment);
    if (estimate != LOOM_VALUE_ID_INVALID) {
      IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
          builder, LOOM_OP_SCALAR_ADDI, estimate, *out_value, type, location,
          out_value));
    }
  } else {
    loom_value_id_t reduced = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, LOOM_OP_SCALAR_SUBI, residual, divisor, type, location,
        &reduced));
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_select(
        builder, correct, reduced, residual, type, location, out_value));
  }
  return iree_ok_status();
}

static iree_status_t loom_scalar_wide_division_build_results(
    loom_builder_t* builder, const loom_scalar_wide_division_match_t* match,
    loom_target_wide_division_strategy_t strategy, loom_location_id_t location,
    loom_value_id_t* out_results) {
  const bool has_quotient =
      match->result != LOOM_SCALAR_WIDE_DIVISION_REMAINDER;
  const bool has_remainder =
      match->result != LOOM_SCALAR_WIDE_DIVISION_QUOTIENT;
  loom_value_id_t dividend = LOOM_VALUE_ID_INVALID;
  loom_value_id_t divisor = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_cast_input_to_i64(
      builder, match->dividend, match->source_type, location, &dividend));
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_cast_input_to_i64(
      builder, match->divisor, match->source_type, location, &divisor));
  loom_value_id_t dividend_sign = LOOM_VALUE_ID_INVALID;
  loom_value_id_t divisor_sign = LOOM_VALUE_ID_INVALID;
  if (match->is_signed) {
    IREE_RETURN_IF_ERROR(loom_scalar_division_build_magnitude(
        builder, dividend, loom_type_scalar(LOOM_SCALAR_TYPE_I64), location,
        &dividend_sign, &dividend));
    IREE_RETURN_IF_ERROR(loom_scalar_division_build_magnitude(
        builder, divisor, loom_type_scalar(LOOM_SCALAR_TYPE_I64), location,
        &divisor_sign, &divisor));
  }
  loom_value_id_t quotient = LOOM_VALUE_ID_INVALID;
  loom_value_id_t remainder = LOOM_VALUE_ID_INVALID;
  if (match->constant_divisor > UINT32_MAX) {
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_reciprocal(
        builder, dividend, divisor, match, location,
        has_quotient ? &quotient : &remainder));
  } else if (match->constant_divisor && match->is_signed) {
    // Reuse the target's unsigned word division and shift/mask reductions.
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_binary(
        builder, has_quotient ? LOOM_OP_SCALAR_DIVUI : LOOM_OP_SCALAR_REMUI,
        dividend, divisor, match->source_type, location,
        has_quotient ? &quotient : &remainder));
  } else if (match->word_dividend) {
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_word_dividend(
        builder, dividend, divisor, location, has_quotient ? &quotient : NULL,
        has_remainder ? &remainder : NULL));
  } else if (match->divisor_maximum) {
    loom_value_id_t low = LOOM_VALUE_ID_INVALID;
    loom_value_id_t high = LOOM_VALUE_ID_INVALID;
    loom_value_id_t divisor_word = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_split_inputs(
        builder, match, location, &low, &high, &divisor_word));
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_word_divrem(
        builder, low, high, divisor_word, location,
        has_quotient ? &quotient : NULL, &remainder));
    if (has_remainder) {
      IREE_RETURN_IF_ERROR(loom_scalar_wide_division_extend_word(
          builder, remainder, location, &remainder));
    }
  } else if (strategy == LOOM_TARGET_WIDE_DIVISION_SHIFT_SUBTRACT) {
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_restoring(
        builder, dividend, divisor, location, has_quotient ? &quotient : NULL,
        &remainder));
  } else {
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_general(
        builder, dividend, divisor, location, &quotient,
        has_remainder ? &remainder : NULL));
  }
  IREE_RETURN_IF_ERROR(loom_scalar_division_refine_unsigned_results(
      builder, dividend, divisor, loom_type_scalar(LOOM_SCALAR_TYPE_I64),
      match->is_signed, location, has_quotient ? &quotient : NULL,
      has_remainder ? &remainder : NULL));
  if (match->is_signed) {
    if (has_quotient) {
      loom_op_t* quotient_sign_op = NULL;
      IREE_RETURN_IF_ERROR(loom_scalar_xori_build(
          builder, dividend_sign, divisor_sign,
          loom_type_scalar(LOOM_SCALAR_TYPE_I64), location, &quotient_sign_op));
      IREE_RETURN_IF_ERROR(loom_scalar_division_apply_sign(
          builder, quotient, loom_scalar_xori_result(quotient_sign_op),
          loom_type_scalar(LOOM_SCALAR_TYPE_I64), location, &quotient));
    }
    if (has_remainder) {
      const loom_value_id_t magnitude = remainder;
      IREE_RETURN_IF_ERROR(loom_scalar_division_apply_sign(
          builder, magnitude, dividend_sign,
          loom_type_scalar(LOOM_SCALAR_TYPE_I64), location, &remainder));
      // Restoring either sign cannot exceed the nonnegative magnitude. Keep
      // its divisor bound usable even when the dividend's sign is unknown.
      const loom_predicate_t predicate = {
          .kind = LOOM_PREDICATE_LE,
          .arg_count = 2,
          .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_VALUE},
          .args = {remainder, magnitude},
      };
      const loom_type_t type = loom_type_scalar(LOOM_SCALAR_TYPE_I64);
      loom_op_t* assumption = NULL;
      IREE_RETURN_IF_ERROR(loom_scalar_assume_build(builder, &remainder, 1,
                                                    &predicate, 1, &type, 1,
                                                    location, &assumption));
      remainder = loom_op_const_results(assumption)[0];
    }
  }
  uint32_t result_count = 0;
  if (has_quotient) {
    out_results[result_count++] = quotient;
  }
  if (has_remainder) {
    out_results[result_count++] = remainder;
  }
  return iree_ok_status();
}

static iree_status_t loom_scalar_wide_division_publish_result(
    loom_builder_t* builder, const loom_scalar_wide_division_match_t* match,
    loom_value_id_t remainder, loom_location_id_t location,
    loom_value_id_t* out_result) {
  const loom_type_t i32_type = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  const loom_type_t i64_type = loom_type_scalar(LOOM_SCALAR_TYPE_I64);
  loom_op_t* extension_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_extui_build(
      builder, remainder, i32_type, i64_type, location, &extension_op));
  loom_value_id_t extended = loom_scalar_extui_result(extension_op);
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_assume_range(
      builder, extended, 0, (int64_t)match->divisor_maximum - 1, i64_type,
      location, &extended));
  loom_value_id_t divisor = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scalar_wide_division_cast_input_to_i64(
      builder, match->divisor, match->source_type, location, &divisor));
  IREE_RETURN_IF_ERROR(loom_scalar_division_refine_unsigned_results(
      builder, LOOM_VALUE_ID_INVALID, divisor, i64_type,
      /*signed_magnitudes=*/false, location, NULL, &extended));
  if (loom_type_element_type(match->source_type) == LOOM_SCALAR_TYPE_I64) {
    *out_result = extended;
    return iree_ok_status();
  }
  loom_op_t* cast_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_cast_build(
      builder, extended, i64_type, match->source_type, location, &cast_op));
  *out_result = loom_index_cast_result(cast_op);
  return iree_ok_status();
}

static iree_status_t loom_scalar_legalize_wide_division(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
  };
  loom_scalar_wide_division_match_t match;
  if (!loom_scalar_match_wide_division(context, op, &match)) {
    return iree_ok_status();
  }
  // Authored loop expansion can expose a word-bounded initial value and carry
  // that bound through successive quotients. Keep the wide operation intact
  // until that boundary instead of cloning its full-width decomposition.
  if (context->mode == LOOM_TARGET_LEGALIZATION_MODE_EAGER &&
      !match.word_dividend) {
    out_result->action = LOOM_TARGET_LEGALIZER_ACTION_DEFER;
    return iree_ok_status();
  }
  if (!match.word_dividend) {
    // A queued division can publish a word-extended result before this use is
    // expanded. Let its rewrite requeue this consumer. Only wait for a source
    // operation that still needs legalization: a native predecessor need not
    // rewrite or notify its users at all.
    const loom_op_t* producer =
        loom_rewriter_value_defining_op(context->rewriter, match.dividend);
    loom_scalar_wide_division_match_t producer_match;
    if (producer &&
        iree_any_bit_set(producer->flags, LOOM_OP_FLAG_ON_WORKLIST) &&
        loom_scalar_match_wide_division(context, producer, &producer_match)) {
      loom_target_contract_query_result_t producer_contract =
          loom_target_contract_query_result_empty();
      IREE_RETURN_IF_ERROR(loom_target_legalization_query_contract(
          context, producer, &producer_contract));
      if (producer_contract.outcome == LOOM_TARGET_CONTRACT_QUERY_UNHANDLED ||
          producer_contract.outcome == LOOM_TARGET_CONTRACT_QUERY_UNSUPPORTED) {
        out_result->action = LOOM_TARGET_LEGALIZER_ACTION_DEFER;
        return iree_ok_status();
      }
    }
  }

  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_value_id_t replacements[2] = {
      LOOM_VALUE_ID_INVALID,
      LOOM_VALUE_ID_INVALID,
  };
  const uint32_t result_count =
      match.result == LOOM_SCALAR_WIDE_DIVISION_PAIR ? 2 : 1;
  if (match.result == LOOM_SCALAR_WIDE_DIVISION_REMAINDER &&
      match.divisor_maximum && !match.word_dividend) {
    loom_value_id_t remainder = LOOM_VALUE_ID_INVALID;
    if (match.chunk_width >= 4) {
      IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_bounded(
          &rewriter->builder, &match, op->location, &remainder));
    } else {
      loom_value_id_t low = LOOM_VALUE_ID_INVALID;
      loom_value_id_t high = LOOM_VALUE_ID_INVALID;
      loom_value_id_t divisor = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_scalar_wide_division_split_inputs(
          &rewriter->builder, &match, op->location, &low, &high, &divisor));
      IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_word_divrem(
          &rewriter->builder, low, high, divisor, op->location,
          /*out_quotient=*/NULL, &remainder));
    }
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_publish_result(
        &rewriter->builder, &match, remainder, op->location, &replacements[0]));
  } else {
    IREE_RETURN_IF_ERROR(loom_scalar_wide_division_build_results(
        &rewriter->builder, &match, context->wide_division_strategy,
        op->location, replacements));
    const loom_type_t i64_type = loom_type_scalar(LOOM_SCALAR_TYPE_I64);
    for (uint32_t i = 0; i < result_count; ++i) {
      // Retain the original operation's facts instead of requiring later
      // stages to rediscover bounds through the arithmetic decomposition.
      if (context->fact_table) {
        loom_predicate_t
            predicates[LOOM_VALUE_FACT_INTEGER_REFINEMENT_CAPACITY];
        const uint16_t count = loom_value_facts_export_integer_refinements(
            replacements[i], loom_value_facts_unknown(),
            loom_value_fact_table_lookup(context->fact_table,
                                         loom_op_const_results(op)[i]),
            predicates, IREE_ARRAYSIZE(predicates));
        if (count) {
          loom_op_t* assume_op = NULL;
          IREE_RETURN_IF_ERROR(loom_scalar_assume_build(
              &rewriter->builder, &replacements[i], 1, predicates, count,
              &i64_type, 1, op->location, &assume_op));
          replacements[i] = loom_scalar_assume_results(assume_op).values[0];
        }
      }
      if (loom_type_element_type(match.source_type) == LOOM_SCALAR_TYPE_INDEX) {
        loom_op_t* cast_op = NULL;
        IREE_RETURN_IF_ERROR(
            loom_index_cast_build(&rewriter->builder, replacements[i], i64_type,
                                  match.source_type, op->location, &cast_op));
        replacements[i] = loom_index_cast_result(cast_op);
      }
    }
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, replacements, result_count, checkpoint));
  IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_and_erase(
      rewriter, op, replacements, result_count));
  out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  return iree_ok_status();
}

// An unhandled fused operation may decompose to a native quotient. Its
// generic decomposition retains precedence unless the target explicitly owns
// and rejects the fused contract. Missing scalar contracts use this fallback.
static const loom_target_legalizer_rule_t kWideDivisionLegalizerRules[] = {
    {
        .root_kind = LOOM_OP_SCALAR_DIVSI,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_I64,
        .match = loom_scalar_match_wide_division_rule,
        .legalize = loom_scalar_legalize_wide_division,
    },
    {
        .root_kind = LOOM_OP_SCALAR_DIVUI,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_I64,
        .match = loom_scalar_match_wide_division_rule,
        .legalize = loom_scalar_legalize_wide_division,
    },
    {
        .root_kind = LOOM_OP_SCALAR_REMSI,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_I64,
        .match = loom_scalar_match_wide_division_rule,
        .legalize = loom_scalar_legalize_wide_division,
    },
    {
        .root_kind = LOOM_OP_SCALAR_REMUI,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_I64,
        .match = loom_scalar_match_wide_division_rule,
        .legalize = loom_scalar_legalize_wide_division,
    },
    {
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
        .root_kind = LOOM_OP_SCALAR_DIVREMSI,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_I64,
        .match = loom_scalar_match_wide_division_rule,
        .legalize = loom_scalar_legalize_wide_division,
    },
    {
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
        .root_kind = LOOM_OP_SCALAR_DIVREMUI,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_I64,
        .match = loom_scalar_match_wide_division_rule,
        .legalize = loom_scalar_legalize_wide_division,
    },
    {
        .root_kind = LOOM_OP_INDEX_DIV,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_INDEX,
        .match = loom_scalar_match_wide_division_rule,
        .legalize = loom_scalar_legalize_wide_division,
    },
    {
        .root_kind = LOOM_OP_INDEX_REM,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_INDEX,
        .match = loom_scalar_match_wide_division_rule,
        .legalize = loom_scalar_legalize_wide_division,
    },
    {
        .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
        .root_kind = LOOM_OP_INDEX_DIVREM,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_INDEX,
        .match = loom_scalar_match_wide_division_rule,
        .legalize = loom_scalar_legalize_wide_division,
    },
};

static const loom_target_legalizer_provider_t kWideDivisionLegalizerProvider = {
    .name = IREE_SVL("wide-integer-division"),
    .scope = LOOM_LOW_DESCRIPTOR_SCOPE_SHARED,
    .strategy = LOOM_TARGET_LEGALIZER_STRATEGY_REFERENCE,
    .rules = kWideDivisionLegalizerRules,
    .rule_count = IREE_ARRAYSIZE(kWideDivisionLegalizerRules),
};

const loom_target_legalizer_provider_t*
loom_scalar_wide_division_legalizer_provider(void) {
  return &kWideDivisionLegalizerProvider;
}
