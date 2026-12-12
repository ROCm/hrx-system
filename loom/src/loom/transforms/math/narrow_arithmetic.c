// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/narrow_arithmetic.h"

#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/util/numeric_format.h"

typedef struct loom_math_narrow_lanes_t {
  // Insertion point for the replacement expression.
  loom_builder_t* builder;
  // Location of the source arithmetic.
  loom_location_id_t location;
  // Scalar or vector source floating type.
  loom_type_t narrow;
  // Same-shape F32 arithmetic type.
  loom_type_t wide;
  // Same-width integer representation of the source float.
  loom_type_t bits_type;
  // Integer type used to evaluate the recipe, with the source lane shape.
  loom_type_t word;
  // Per-lane comparison result.
  loom_type_t predicate;
  // Whether the source operation has a vector lane domain.
  bool vector;
} loom_math_narrow_lanes_t;

static loom_type_t loom_math_narrow_retype(loom_type_t type,
                                           loom_scalar_type_t element) {
  type.header =
      loom_type_make_header(loom_type_kind(type), element, loom_type_rank(type),
                            loom_type_flags(type));
  return type;
}

static loom_math_narrow_lanes_t loom_math_narrow_lanes(
    loom_builder_t* builder, const loom_op_t* op, loom_type_t narrow,
    loom_scalar_type_t bits_element, loom_scalar_type_t word_element) {
  return (loom_math_narrow_lanes_t){
      .builder = builder,
      .location = op->location,
      .narrow = narrow,
      .wide = loom_math_narrow_retype(narrow, LOOM_SCALAR_TYPE_F32),
      .bits_type = loom_math_narrow_retype(narrow, bits_element),
      .word = loom_math_narrow_retype(narrow, word_element),
      .predicate = loom_math_narrow_retype(narrow, LOOM_SCALAR_TYPE_I1),
      .vector = loom_type_is_vector(narrow),
  };
}

#define LOOM_MATH_NARROW_KIND(lanes, name) \
  ((lanes)->vector ? LOOM_OP_VECTOR_##name : LOOM_OP_SCALAR_##name)

static iree_status_t loom_math_narrow_constant(
    const loom_math_narrow_lanes_t* lanes, loom_type_t type, int64_t value,
    loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  if (lanes->vector) {
    IREE_RETURN_IF_ERROR(loom_vector_splati_build(lanes->builder, value, type,
                                                  lanes->location, &op));
  } else {
    IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
        lanes->builder, loom_attr_i64(value), type, lanes->location, &op));
  }
  *out_value = loom_op_results(op)[0];
  return iree_ok_status();
}

static iree_status_t loom_math_narrow_cast(
    const loom_math_narrow_lanes_t* lanes, loom_op_kind_t kind,
    loom_value_id_t input, loom_type_t type, loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_builder_build_unary_op(
      lanes->builder, kind, 0, input, type, lanes->location, &op));
  *out_value = loom_op_results(op)[0];
  return iree_ok_status();
}

static iree_status_t loom_math_narrow_binary(
    const loom_math_narrow_lanes_t* lanes, loom_op_kind_t kind, uint8_t flags,
    loom_value_id_t lhs, loom_value_id_t rhs, loom_type_t type,
    loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_builder_build_binary_op(
      lanes->builder, kind, flags, lhs, rhs, type, lanes->location, &op));
  *out_value = loom_op_results(op)[0];
  return iree_ok_status();
}

static iree_status_t loom_math_narrow_compare(
    const loom_math_narrow_lanes_t* lanes, uint8_t predicate,
    loom_value_id_t lhs, loom_value_id_t rhs, loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_builder_build_comparison_op(
      lanes->builder, LOOM_MATH_NARROW_KIND(lanes, CMPI), 0, predicate, lhs,
      rhs, lanes->predicate, lanes->location, &op));
  *out_value = loom_op_results(op)[0];
  return iree_ok_status();
}

static iree_status_t loom_math_narrow_select(
    const loom_math_narrow_lanes_t* lanes, loom_value_id_t condition,
    loom_value_id_t if_true, loom_value_id_t if_false, loom_type_t type,
    loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(
      (lanes->vector ? loom_vector_select_build : loom_scf_select_build)(
          lanes->builder, condition, if_true, if_false, type, lanes->location,
          &op));
  *out_value = loom_op_results(op)[0];
  return iree_ok_status();
}

// All integer reduction steps operate on the same scalar or vector word type.
#define LOOM_MATH_NARROW_WORD(lanes, name, lhs, rhs, result)                 \
  loom_math_narrow_binary(lanes, LOOM_MATH_NARROW_KIND(lanes, name), 0, lhs, \
                          rhs, (lanes)->word, result)

// The exponent field e=0 shares the scale of e=1. Subtracting just the
// excess exponent field leaves the significand, including its implicit bit
// for normal values. E4M3FN needs at most 14 << 14 units, E5M2 at most
// 7 << 29. Both bounds fit uint32_t.
static iree_status_t loom_math_fp8_units(const loom_math_narrow_lanes_t* lanes,
                                         loom_value_id_t magnitude,
                                         loom_value_id_t mantissa_bits,
                                         loom_value_id_t one,
                                         loom_value_id_t* out_units) {
  loom_value_id_t exponent, scale, shift, exponent_field, significand;
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SHRUI, magnitude, mantissa_bits, &exponent));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, MAXUI, exponent, one, &scale));
  IREE_RETURN_IF_ERROR(LOOM_MATH_NARROW_WORD(lanes, SUBI, scale, one, &shift));
  IREE_RETURN_IF_ERROR(LOOM_MATH_NARROW_WORD(lanes, SHLI, shift, mantissa_bits,
                                             &exponent_field));
  IREE_RETURN_IF_ERROR(LOOM_MATH_NARROW_WORD(lanes, SUBI, magnitude,
                                             exponent_field, &significand));
  return LOOM_MATH_NARROW_WORD(lanes, SHLI, significand, shift, out_units);
}

iree_status_t loom_math_build_fp8_remainder(
    loom_builder_t* builder, const loom_op_t* op,
    const loom_target_math_query_t* query, loom_value_id_t* out_result) {
  const loom_math_narrow_lanes_t storage =
      loom_math_narrow_lanes(builder, op, query->value_type,
                             LOOM_SCALAR_TYPE_I8, LOOM_SCALAR_TYPE_I32);
  const loom_math_narrow_lanes_t* lanes = &storage;
  loom_numeric_float_encoding_t encoding;
  loom_numeric_float_encoding(query->element_type, &encoding);
  const bool has_infinity =
      encoding.special_layout == LOOM_NUMERIC_FLOAT_SPECIAL_LAYOUT_IEEE;
  loom_value_id_t mantissa_bits, zero, one, magnitude_mask, sign_mask;
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->word, encoding.mantissa_bit_count, &mantissa_bits));
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(lanes, lanes->word, 0, &zero));
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(lanes, lanes->word, 1, &one));
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->word, (int64_t)encoding.magnitude_mask, &magnitude_mask));
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->word, (int64_t)(encoding.magnitude_mask + 1), &sign_mask));

  loom_value_id_t bits[2], magnitude[2], units[2];
  for (int i = 0; i < 2; ++i) {
    loom_value_id_t byte;
    IREE_RETURN_IF_ERROR(loom_math_narrow_cast(
        lanes, LOOM_MATH_NARROW_KIND(lanes, BITCAST),
        loom_op_const_operands(op)[i], lanes->bits_type, &byte));
    IREE_RETURN_IF_ERROR(
        loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, EXTUI), byte,
                              lanes->word, &bits[i]));
    IREE_RETURN_IF_ERROR(LOOM_MATH_NARROW_WORD(lanes, ANDI, bits[i],
                                               magnitude_mask, &magnitude[i]));
    IREE_RETURN_IF_ERROR(loom_math_fp8_units(lanes, magnitude[i], mantissa_bits,
                                             one, &units[i]));
  }

  // E5M2 infinity decodes to 2^32, hence zero in the word carrier. A
  // divisor larger than every finite magnitude gives finite % infinity its
  // original magnitude and keeps the integer remainder defined for % zero.
  loom_value_id_t zero_units, maximum, divisor, remainder;
  IREE_RETURN_IF_ERROR(loom_math_narrow_compare(
      lanes, LOOM_SCALAR_CMPI_PREDICATE_EQ, units[1], zero, &zero_units));
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, lanes->word, -1, &maximum));
  IREE_RETURN_IF_ERROR(loom_math_narrow_select(
      lanes, zero_units, maximum, units[1], lanes->word, &divisor));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, REMUI, units[0], divisor, &remainder));

  // The remainder is no larger than the smaller operand magnitude and is a
  // multiple of its spacing. Normalization therefore shifts out only zeros.
  // For zero, ctlz returns 32 and the shift clamps to zero.
  loom_value_id_t leading_zeros, headroom, shift, exponent_field, significand;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, CTLZI),
                            remainder, lanes->word, &leading_zeros));
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->word, 31 - encoding.mantissa_bit_count, &headroom));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SUBI, headroom, leading_zeros, &shift));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, MAXSI, shift, zero, &shift));
  IREE_RETURN_IF_ERROR(LOOM_MATH_NARROW_WORD(lanes, SHLI, shift, mantissa_bits,
                                             &exponent_field));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SHRUI, remainder, shift, &significand));
  loom_value_id_t result, sign;
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, ADDI, exponent_field, significand, &result));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, ANDI, bits[0], sign_mask, &sign));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, ORI, result, sign, &result));

  // A dividend must be finite. Valid divisor magnitudes form the closed
  // interval [1, last_numeric], including infinity for E5M2.
  loom_value_id_t first_special, last_numeric, biased_divisor;
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->word, (int64_t)encoding.special_magnitude, &first_special));
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->word, (int64_t)encoding.special_magnitude - !has_infinity,
      &last_numeric));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SUBI, magnitude[1], one, &biased_divisor));
  loom_value_id_t invalid_lhs, invalid_rhs, invalid;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_compare(lanes, LOOM_SCALAR_CMPI_PREDICATE_UGE,
                               magnitude[0], first_special, &invalid_lhs));
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_compare(lanes, LOOM_SCALAR_CMPI_PREDICATE_UGE,
                               biased_divisor, last_numeric, &invalid_rhs));
  IREE_RETURN_IF_ERROR(loom_math_narrow_binary(
      lanes, LOOM_MATH_NARROW_KIND(lanes, ORI), 0, invalid_lhs, invalid_rhs,
      lanes->predicate, &invalid));
  loom_value_id_t quiet_nan, byte;
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->word,
      (int64_t)(encoding.special_magnitude | encoding.quiet_nan_bit),
      &quiet_nan));
  IREE_RETURN_IF_ERROR(loom_math_narrow_select(lanes, invalid, quiet_nan,
                                               result, lanes->word, &result));
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, TRUNCI), result,
                            lanes->bits_type, &byte));
  return loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, BITCAST),
                               byte, lanes->narrow, out_result);
}

#undef LOOM_MATH_NARROW_WORD

// A finite nonzero FP8 magnitude lies in [2^-16, 2^16). Replacing zero
// by 2^-48 and infinity by 2^48 preserves the rounded FP8 magnitude for
// ordinary operations involving either class. Even their extreme quotient
// or product stays normal and finite in F32. The byte-domain predicate
// supplies NaN for the cases where extended-real arithmetic is undefined.
static iree_status_t loom_math_fp8_finite_operand(
    const loom_math_narrow_lanes_t* lanes, loom_value_id_t wide,
    loom_value_id_t* out_value) {
  loom_value_id_t bits;
  IREE_RETURN_IF_ERROR(loom_math_narrow_cast(
      lanes, LOOM_MATH_NARROW_KIND(lanes, BITCAST), wide, lanes->word, &bits));
  loom_value_id_t magnitude_mask;
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(lanes, lanes->word, INT32_MAX,
                                                 &magnitude_mask));
  loom_value_id_t sign_mask;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, lanes->word, INT32_MIN, &sign_mask));
  loom_value_id_t minimum;
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->word, 0x27800000 /* 2^-48 */, &minimum));
  loom_value_id_t maximum;
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->word, 0x57800000 /* 2^48 */, &maximum));
  loom_value_id_t magnitude;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_binary(lanes, LOOM_MATH_NARROW_KIND(lanes, ANDI), 0,
                              bits, magnitude_mask, lanes->word, &magnitude));
  loom_value_id_t sign;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_binary(lanes, LOOM_MATH_NARROW_KIND(lanes, ANDI), 0,
                              bits, sign_mask, lanes->word, &sign));
  loom_value_id_t lower_bounded;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_binary(lanes, LOOM_MATH_NARROW_KIND(lanes, MAXSI), 0,
                              magnitude, minimum, lanes->word, &lower_bounded));
  loom_value_id_t bounded;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_binary(lanes, LOOM_MATH_NARROW_KIND(lanes, MINSI), 0,
                              lower_bounded, maximum, lanes->word, &bounded));
  loom_value_id_t signed_bits;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_binary(lanes, LOOM_MATH_NARROW_KIND(lanes, ORI), 0, sign,
                              bounded, lanes->word, &signed_bits));
  return loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, BITCAST),
                               signed_bits, lanes->wide, out_value);
}

static iree_status_t loom_math_fp8_invalid(
    const loom_math_narrow_lanes_t* lanes, loom_target_math_op_t operation,
    const loom_numeric_float_encoding_t* encoding,
    const loom_value_id_t operands[2], loom_value_id_t* out_condition) {
  const bool has_infinity =
      encoding->special_layout != LOOM_NUMERIC_FLOAT_SPECIAL_LAYOUT_FINITE_NAN;
  loom_value_id_t mask;
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->bits_type, (int64_t)encoding->magnitude_mask, &mask));
  loom_value_id_t last_numeric;
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->bits_type,
      (int64_t)encoding->special_magnitude - !has_infinity, &last_numeric));
  loom_value_id_t bits[2], magnitudes[2];
  for (int i = 0; i < 2; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, BITCAST),
                              operands[i], lanes->bits_type, &bits[i]));
    IREE_RETURN_IF_ERROR(loom_math_narrow_binary(
        lanes, LOOM_MATH_NARROW_KIND(lanes, ANDI), 0, bits[i], mask,
        lanes->bits_type, &magnitudes[i]));
  }
  loom_value_id_t largest;
  IREE_RETURN_IF_ERROR(loom_math_narrow_binary(
      lanes, LOOM_MATH_NARROW_KIND(lanes, MAXUI), 0, magnitudes[0],
      magnitudes[1], lanes->bits_type, &largest));
  loom_value_id_t any_nan;
  IREE_RETURN_IF_ERROR(loom_math_narrow_compare(
      lanes, LOOM_SCALAR_CMPI_PREDICATE_UGT, largest, last_numeric, &any_nan));
  // Finite-only addition, subtraction, and multiplication can only yield
  // NaN when an operand is NaN.
  if (!has_infinity && operation != LOOM_TARGET_MATH_OP_DIVF) {
    *out_condition = any_nan;
    return iree_ok_status();
  }
  loom_value_id_t zero;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, lanes->bits_type, 0, &zero));
  loom_value_id_t invalid;
  if (operation == LOOM_TARGET_MATH_OP_DIVF && !has_infinity) {
    IREE_RETURN_IF_ERROR(loom_math_narrow_compare(
        lanes, LOOM_SCALAR_CMPI_PREDICATE_EQ, largest, zero, &invalid));
  } else {
    loom_value_id_t smallest;
    IREE_RETURN_IF_ERROR(loom_math_narrow_binary(
        lanes, LOOM_MATH_NARROW_KIND(lanes, MINUI), 0, magnitudes[0],
        magnitudes[1], lanes->bits_type, &smallest));
    if (operation == LOOM_TARGET_MATH_OP_MULF) {
      loom_value_id_t any_zero;
      IREE_RETURN_IF_ERROR(loom_math_narrow_compare(
          lanes, LOOM_SCALAR_CMPI_PREDICATE_EQ, smallest, zero, &any_zero));
      loom_value_id_t any_infinity;
      IREE_RETURN_IF_ERROR(
          loom_math_narrow_compare(lanes, LOOM_SCALAR_CMPI_PREDICATE_EQ,
                                   largest, last_numeric, &any_infinity));
      IREE_RETURN_IF_ERROR(loom_math_narrow_binary(
          lanes, LOOM_MATH_NARROW_KIND(lanes, ANDI), 0, any_zero, any_infinity,
          lanes->predicate, &invalid));
    } else {
      loom_value_id_t both_infinite;
      IREE_RETURN_IF_ERROR(
          loom_math_narrow_compare(lanes, LOOM_SCALAR_CMPI_PREDICATE_EQ,
                                   smallest, last_numeric, &both_infinite));
      if (operation == LOOM_TARGET_MATH_OP_DIVF) {
        loom_value_id_t both_zero;
        IREE_RETURN_IF_ERROR(loom_math_narrow_compare(
            lanes, LOOM_SCALAR_CMPI_PREDICATE_EQ, largest, zero, &both_zero));
        IREE_RETURN_IF_ERROR(loom_math_narrow_binary(
            lanes, LOOM_MATH_NARROW_KIND(lanes, ORI), 0, both_zero,
            both_infinite, lanes->predicate, &invalid));
      } else {
        loom_value_id_t sign_difference;
        IREE_RETURN_IF_ERROR(loom_math_narrow_binary(
            lanes, LOOM_MATH_NARROW_KIND(lanes, XORI), 0, bits[0], bits[1],
            lanes->bits_type, &sign_difference));
        const uint8_t predicate = operation == LOOM_TARGET_MATH_OP_ADDF
                                      ? LOOM_SCALAR_CMPI_PREDICATE_SLT
                                      : LOOM_SCALAR_CMPI_PREDICATE_SGE;
        loom_value_id_t cancels;
        IREE_RETURN_IF_ERROR(loom_math_narrow_compare(
            lanes, predicate, sign_difference, zero, &cancels));
        IREE_RETURN_IF_ERROR(loom_math_narrow_binary(
            lanes, LOOM_MATH_NARROW_KIND(lanes, ANDI), 0, both_infinite,
            cancels, lanes->predicate, &invalid));
      }
    }
  }
  return loom_math_narrow_binary(lanes, LOOM_MATH_NARROW_KIND(lanes, ORI), 0,
                                 any_nan, invalid, lanes->predicate,
                                 out_condition);
}

// Ratios of FP8 significands have a denominator of at most 15. After
// normalization a non-midpoint differs from an FP8 midpoint by at least
// 1/(15*31) of its magnitude. Twelve fraction bits retain that distinction
// while absorbing the few F32 ULPs permitted for native division at an exact
// midpoint. The final FP8 conversion owns round-to-nearest, ties-to-even.
static iree_status_t loom_math_fp8_round_quotient(
    const loom_math_narrow_lanes_t* lanes, bool finite, loom_value_id_t value,
    loom_value_id_t* out_value) {
  loom_value_id_t bits;
  IREE_RETURN_IF_ERROR(loom_math_narrow_cast(
      lanes, LOOM_MATH_NARROW_KIND(lanes, BITCAST), value, lanes->word, &bits));
  loom_value_id_t round_bias;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, lanes->word, 1 << 10, &round_bias));
  loom_value_id_t round_mask;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, lanes->word, -(1 << 11), &round_mask));
  loom_value_id_t biased;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_binary(lanes, LOOM_MATH_NARROW_KIND(lanes, ADDI), 0,
                              bits, round_bias, lanes->word, &biased));
  loom_value_id_t rounded;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_binary(lanes, LOOM_MATH_NARROW_KIND(lanes, ANDI), 0,
                              biased, round_mask, lanes->word, &rounded));
  if (!finite) {
    // A NaN may carry its only nonzero payload bit in the discarded field.
    loom_value_id_t mask;
    IREE_RETURN_IF_ERROR(
        loom_math_narrow_constant(lanes, lanes->word, INT32_MAX, &mask));
    loom_value_id_t magnitude;
    IREE_RETURN_IF_ERROR(
        loom_math_narrow_binary(lanes, LOOM_MATH_NARROW_KIND(lanes, ANDI), 0,
                                bits, mask, lanes->word, &magnitude));
    loom_value_id_t infinity;
    IREE_RETURN_IF_ERROR(
        loom_math_narrow_constant(lanes, lanes->word, 0x7F800000, &infinity));
    loom_value_id_t is_nan;
    IREE_RETURN_IF_ERROR(loom_math_narrow_compare(
        lanes, LOOM_SCALAR_CMPI_PREDICATE_UGT, magnitude, infinity, &is_nan));
    IREE_RETURN_IF_ERROR(loom_math_narrow_select(lanes, is_nan, bits, rounded,
                                                 lanes->word, &rounded));
  }
  return loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, BITCAST),
                               rounded, lanes->wide, out_value);
}

iree_status_t loom_math_build_fp8_arithmetic(
    loom_builder_t* builder, const loom_op_t* op,
    const loom_target_math_query_t* query, loom_target_math_recipe_t recipe,
    const loom_value_id_t wide_operands[2], loom_value_id_t* out_result) {
  const loom_math_narrow_lanes_t storage =
      loom_math_narrow_lanes(builder, op, query->value_type,
                             LOOM_SCALAR_TYPE_I8, LOOM_SCALAR_TYPE_I32);
  const loom_math_narrow_lanes_t* lanes = &storage;
  const bool finite = recipe == LOOM_TARGET_MATH_RECIPE_FP8_FINITE_ARITHMETIC;
  loom_value_id_t lhs = wide_operands[0], rhs = wide_operands[1];
  if (finite) {
    IREE_RETURN_IF_ERROR(loom_math_fp8_finite_operand(lanes, lhs, &lhs));
    IREE_RETURN_IF_ERROR(loom_math_fp8_finite_operand(lanes, rhs, &rhs));
  }
  loom_value_id_t value;
  IREE_RETURN_IF_ERROR(loom_math_narrow_binary(
      lanes, op->kind, op->instance_flags, lhs, rhs, lanes->wide, &value));
  if (query->math_op == LOOM_TARGET_MATH_OP_DIVF &&
      !(query->fastmath_flags & LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP)) {
    IREE_RETURN_IF_ERROR(
        loom_math_fp8_round_quotient(lanes, finite, value, &value));
  } else if (finite && (query->math_op == LOOM_TARGET_MATH_OP_ADDF ||
                        query->math_op == LOOM_TARGET_MATH_OP_SUBF)) {
    // Only exact cancellation of opposite finite values reaches F32 zero.
    // Same-sign source zeros still have nonzero, signed finite proxies.
    loom_value_id_t bits;
    IREE_RETURN_IF_ERROR(
        loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, BITCAST),
                              value, lanes->word, &bits));
    loom_value_id_t mask;
    IREE_RETURN_IF_ERROR(
        loom_math_narrow_constant(lanes, lanes->word, INT32_MAX, &mask));
    loom_value_id_t magnitude;
    IREE_RETURN_IF_ERROR(
        loom_math_narrow_binary(lanes, LOOM_MATH_NARROW_KIND(lanes, ANDI), 0,
                                bits, mask, lanes->word, &magnitude));
    loom_value_id_t zero;
    IREE_RETURN_IF_ERROR(
        loom_math_narrow_constant(lanes, lanes->word, 0, &zero));
    loom_value_id_t is_zero;
    IREE_RETURN_IF_ERROR(loom_math_narrow_compare(
        lanes, LOOM_SCALAR_CMPI_PREDICATE_EQ, magnitude, zero, &is_zero));
    loom_value_id_t normalized;
    IREE_RETURN_IF_ERROR(loom_math_narrow_select(lanes, is_zero, zero, bits,
                                                 lanes->word, &normalized));
    IREE_RETURN_IF_ERROR(
        loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, BITCAST),
                              normalized, lanes->wide, &value));
  }
  loom_value_id_t narrow;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, FPTRUNC), value,
                            lanes->narrow, &narrow));
  if (!finite) {
    *out_result = narrow;
    return iree_ok_status();
  }
  loom_numeric_float_encoding_t encoding;
  loom_numeric_float_encoding(query->element_type, &encoding);
  loom_value_id_t invalid;
  IREE_RETURN_IF_ERROR(loom_math_fp8_invalid(
      lanes, query->math_op, &encoding, loom_op_const_operands(op), &invalid));
  loom_value_id_t result_bits;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, BITCAST),
                            narrow, lanes->bits_type, &result_bits));
  loom_value_id_t quiet_nan;
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->bits_type,
      (int64_t)(encoding.special_magnitude | encoding.quiet_nan_bit),
      &quiet_nan));
  loom_value_id_t result;
  IREE_RETURN_IF_ERROR(loom_math_narrow_select(
      lanes, invalid, quiet_nan, result_bits, lanes->bits_type, &result));
  return loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, BITCAST),
                               result, lanes->narrow, out_result);
}

#undef LOOM_MATH_NARROW_KIND
