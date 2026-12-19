// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/narrow_arithmetic.h"

#include "iree/base/internal/math.h"
#include "loom/ops/scalar/combining.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/combining.h"
#include "loom/ops/vector/ops.h"
#include "loom/transforms/math/evaluation.h"
#include "loom/transforms/math/legalize.h"
#include "loom/transforms/vector/packet_plan.h"
#include "loom/util/numeric_format.h"

typedef struct loom_math_narrow_lanes_t {
  // Insertion point for the replacement expression.
  loom_builder_t* builder;
  // Location of the source arithmetic.
  loom_location_id_t location;
  // Scalar or vector source floating type.
  loom_type_t source;
  // Same-shape F32 arithmetic type.
  loom_type_t f32;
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
    loom_builder_t* builder, const loom_op_t* op, loom_type_t source,
    loom_scalar_type_t bits_element, loom_scalar_type_t word_element) {
  return (loom_math_narrow_lanes_t){
      .builder = builder,
      .location = op->location,
      .source = source,
      .f32 = loom_math_narrow_retype(source, LOOM_SCALAR_TYPE_F32),
      .bits_type = loom_math_narrow_retype(source, bits_element),
      .word = loom_math_narrow_retype(source, word_element),
      .predicate = loom_math_narrow_retype(source, LOOM_SCALAR_TYPE_I1),
      .vector = loom_type_is_vector(source),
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

// Extrema sign-extend the encoding to preserve signed order and the all-ones
// NaN sentinel. Remainders zero-extend it to operate on the magnitude.
static iree_status_t loom_math_narrow_to_word(
    const loom_math_narrow_lanes_t* lanes, loom_op_kind_t extend,
    loom_value_id_t input, loom_value_id_t* out_value) {
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, BITCAST), input,
                            lanes->bits_type, out_value));
  if (loom_type_element_type(lanes->word) ==
      loom_type_element_type(lanes->bits_type)) {
    return iree_ok_status();
  }
  return loom_math_narrow_cast(lanes, extend, *out_value, lanes->word,
                               out_value);
}

static iree_status_t loom_math_narrow_from_word(
    const loom_math_narrow_lanes_t* lanes, loom_value_id_t word,
    loom_value_id_t* out_value) {
  if (loom_type_element_type(lanes->word) !=
      loom_type_element_type(lanes->bits_type)) {
    IREE_RETURN_IF_ERROR(
        loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, TRUNCI), word,
                              lanes->bits_type, &word));
  }
  return loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, BITCAST),
                               word, lanes->source, out_value);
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

// All integer arithmetic steps operate on the same scalar or vector word type.
#define LOOM_MATH_NARROW_WORD(lanes, name, lhs, rhs, result)                 \
  loom_math_narrow_binary(lanes, LOOM_MATH_NARROW_KIND(lanes, name), 0, lhs, \
                          rhs, (lanes)->word, result)

// Two-word ordering creates comparisons and predicate logic for both
// halves. Keep those temporaries local to one 512-bit packet.
#define LOOM_MATH_EXTREMUM_DOUBLEWORD_LANES 8u

// A target may expose narrow storage without arithmetic of the same width.
static loom_scalar_type_t loom_math_extremum_word(
    const loom_rewriter_t* rewriter, loom_scalar_type_t bits) {
  const loom_target_math_policy_t* policy = rewriter->math_policy;
  if (!policy || !policy->table) {
    return bits;
  }
  const uint8_t feature_class =
      bits == LOOM_SCALAR_TYPE_I8    ? policy->table->encoded_i8_feature_class
      : bits == LOOM_SCALAR_TYPE_I16 ? policy->table->encoded_i16_feature_class
                                     : 0;
  if (feature_class &&
      !loom_target_math_policy_match_features(
          policy, rewriter->math_target_bundle, feature_class)) {
    return LOOM_SCALAR_TYPE_I32;
  }
  return bits;
}

// Place every NaN at one end of the sign-magnitude order. For minimum,
// a negative NaN wins and a positive NaN loses to every number. Maximum
// reverses those roles. Both sentinels have an all-ones magnitude, so
// even an all-NaN reduction returns a quiet NaN.
static iree_status_t loom_math_extremum_normalize(
    const loom_math_narrow_lanes_t* lanes,
    const loom_numeric_float_encoding_t* encoding, loom_combining_kind_t kind,
    loom_value_id_t magnitude_mask, uint32_t count, loom_value_id_t* words) {
  const bool finite_only =
      encoding->special_layout == LOOM_NUMERIC_FLOAT_SPECIAL_LAYOUT_FINITE_NAN;
  loom_value_id_t last_numeric;
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->word, (int64_t)encoding->special_magnitude - finite_only,
      &last_numeric));
  loom_value_id_t magnitudes[2], is_nan[2];
  for (uint32_t i = 0; i < count; ++i) {
    IREE_RETURN_IF_ERROR(LOOM_MATH_NARROW_WORD(lanes, ANDI, words[i],
                                               magnitude_mask, &magnitudes[i]));
  }
  for (uint32_t i = 0; i < count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_math_narrow_compare(lanes, LOOM_SCALAR_CMPI_PREDICATE_SGT,
                                 magnitudes[i], last_numeric, &is_nan[i]));
  }
  loom_value_id_t quiet_nan = magnitude_mask;
  if (kind == LOOM_COMBINING_KIND_MINIMUMF ||
      kind == LOOM_COMBINING_KIND_MAXNUMF) {
    IREE_RETURN_IF_ERROR(
        loom_math_narrow_constant(lanes, lanes->word, -1, &quiet_nan));
  }
  for (uint32_t i = 0; i < count; ++i) {
    IREE_RETURN_IF_ERROR(loom_math_narrow_select(
        lanes, is_nan[i], quiet_nan, words[i], lanes->word, &words[i]));
  }
  return iree_ok_status();
}

// Sign-magnitude encodings sort as signed integers except when both
// operands are negative. Reversing that comparison also reverses equality,
// which selects identical bits. Opposite zeros already have the IEEE order.
static iree_status_t loom_math_extremum_packet(
    loom_builder_t* builder, const loom_op_t* op, loom_type_t type,
    const loom_numeric_float_encoding_t* encoding, loom_scalar_type_t word,
    loom_combining_kind_t kind, loom_op_kind_t bound_op,
    const loom_value_id_t operands[2], loom_value_id_t* out_result) {
  const loom_math_narrow_lanes_t layout =
      loom_math_narrow_lanes(builder, op, type, encoding->integer_type, word);
  const loom_math_narrow_lanes_t* lanes = &layout;
  const bool minimum = loom_combining_kind_is_minimum_float_extremum(kind);
  loom_value_id_t words[2];
  for (uint32_t i = 0; i < 2; ++i) {
    IREE_RETURN_IF_ERROR(loom_math_narrow_to_word(
        lanes, LOOM_MATH_NARROW_KIND(lanes, EXTSI), operands[i], &words[i]));
  }
  if (!iree_any_bit_set(op->instance_flags, LOOM_SCALAR_FASTMATHFLAGS_NNAN)) {
    loom_value_id_t magnitude_mask;
    IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
        lanes, lanes->word, (int64_t)encoding->magnitude_mask,
        &magnitude_mask));
    IREE_RETURN_IF_ERROR(loom_math_extremum_normalize(
        lanes, encoding, kind, magnitude_mask, 2, words));
  }
  const loom_value_id_t lhs = words[0], rhs = words[1];
  if (bound_op != LOOM_OP_KIND_UNKNOWN) {
    loom_value_id_t ordered;
    IREE_RETURN_IF_ERROR(loom_math_narrow_binary(lanes, bound_op, 0, lhs, rhs,
                                                 lanes->word, &ordered));
    return loom_math_narrow_from_word(lanes, ordered, out_result);
  }
  loom_value_id_t zero, common_bits;
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(lanes, lanes->word, 0, &zero));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, ANDI, lhs, rhs, &common_bits));
  loom_value_id_t raw_less, both_negative, less;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_compare(lanes, LOOM_SCALAR_CMPI_PREDICATE_SLT,
                               common_bits, zero, &both_negative));
  IREE_RETURN_IF_ERROR(loom_math_narrow_compare(
      lanes, LOOM_SCALAR_CMPI_PREDICATE_SLT, lhs, rhs, &raw_less));
  IREE_RETURN_IF_ERROR(loom_math_narrow_binary(
      lanes, LOOM_MATH_NARROW_KIND(lanes, XORI), 0, raw_less, both_negative,
      lanes->predicate, &less));
  loom_value_id_t ordered;
  IREE_RETURN_IF_ERROR(loom_math_narrow_select(lanes, less, minimum ? lhs : rhs,
                                               minimum ? rhs : lhs, lanes->word,
                                               &ordered));
  return loom_math_narrow_from_word(lanes, ordered, out_result);
}

// Flip the magnitude of a negative word to map sign-magnitude order to
// signed integer order. In particular -0 maps to -1, just below +0.
// Applying the same transformation again restores the floating encoding.
static iree_status_t loom_math_extremum_reverse_negative(
    const loom_math_narrow_lanes_t* lanes, loom_value_id_t bits,
    loom_value_id_t mask, loom_value_id_t zero, loom_value_id_t* out_value) {
  loom_value_id_t negative, flipped;
  IREE_RETURN_IF_ERROR(loom_math_narrow_compare(
      lanes, LOOM_SCALAR_CMPI_PREDICATE_SLT, bits, zero, &negative));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, XORI, bits, mask, &flipped));
  return loom_math_narrow_select(lanes, negative, flipped, bits, lanes->word,
                                 out_value);
}

typedef struct loom_math_extremum_key_t {
  // Integer order of one scalar or packet of floats.
  loom_value_id_t value;
  // All magnitude bits, excluding the sign.
  loom_value_id_t mask;
  // Zero for signed comparisons in the key's lane shape.
  loom_value_id_t zero;
} loom_math_extremum_key_t;

static iree_status_t loom_math_extremum_key(
    const loom_math_narrow_lanes_t* lanes, const loom_op_t* op,
    const loom_numeric_float_encoding_t* encoding, loom_value_id_t input,
    loom_math_extremum_key_t* key) {
  loom_value_id_t bits;
  IREE_RETURN_IF_ERROR(loom_math_narrow_to_word(
      lanes, LOOM_MATH_NARROW_KIND(lanes, EXTSI), input, &bits));
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->word, (int64_t)encoding->magnitude_mask, &key->mask));
  if (!iree_any_bit_set(op->instance_flags, LOOM_VECTOR_FASTMATHFLAGS_NNAN)) {
    IREE_RETURN_IF_ERROR(loom_math_extremum_normalize(
        lanes, encoding, loom_vector_reduce_kind(op), key->mask, 1, &bits));
  }
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, lanes->word, 0, &key->zero));
  return loom_math_extremum_reverse_negative(lanes, bits, key->mask, key->zero,
                                             &key->value);
}

// Map the seed and each input lane once. Signed min/max is associative and
// gives the same result as a strict left fold, including opposite zeros.
static iree_status_t loom_math_extremum_reduce(
    loom_builder_t* builder, const loom_op_t* op, loom_type_t type,
    const loom_numeric_float_encoding_t* encoding, loom_scalar_type_t word,
    uint32_t packet_width, loom_value_id_t* out_result) {
  const loom_combining_kind_t integer_kind =
      loom_combining_kind_is_minimum_float_extremum(loom_vector_reduce_kind(op))
          ? LOOM_COMBINING_KIND_MINSI
          : LOOM_COMBINING_KIND_MAXSI;
  const loom_math_narrow_lanes_t scalar = loom_math_narrow_lanes(
      builder, op, loom_type_scalar(loom_type_element_type(type)),
      encoding->integer_type, word);
  loom_math_extremum_key_t seed;
  IREE_RETURN_IF_ERROR(loom_math_extremum_key(
      &scalar, op, encoding, loom_vector_reduce_init(op), &seed));
  loom_value_id_t best = seed.value;

  // Slice before classifying so even a partial register tail can use packed
  // integer reduction contracts. Targets that plan packets from memory roots
  // keep the entire input connected to its producers.
  const uint32_t count = (uint32_t)loom_type_dim_static_size_at(type, 0);
  if (!packet_width && word == LOOM_SCALAR_TYPE_I64 &&
      count <= LOOM_MATH_EXTREMUM_DOUBLEWORD_LANES *
                   LOOM_VECTOR_PACKET_STATIC_OP_LIMIT) {
    packet_width = LOOM_MATH_EXTREMUM_DOUBLEWORD_LANES;
  }
  for (uint32_t base = 0; base < count;) {
    uint32_t size = count;
    if (packet_width) {
      const uint32_t limit = iree_min(count - base, packet_width);
      size = 1u << (31 - iree_math_count_leading_zeros_u32(limit));
    }
    loom_type_t packet_type = type;
    loom_value_id_t input = loom_vector_reduce_input(op);
    if (size != count) {
      const int64_t offset = base;
      packet_type = loom_vector_packet_type(type, size);
      loom_op_t* slice = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_slice_build(builder, input, NULL, 0,
                                                   &offset, 1, packet_type,
                                                   op->location, &slice));
      input = loom_vector_slice_result(slice);
    }
    const loom_math_narrow_lanes_t packet = loom_math_narrow_lanes(
        builder, op, packet_type, encoding->integer_type, word);
    loom_math_extremum_key_t key;
    IREE_RETURN_IF_ERROR(
        loom_math_extremum_key(&packet, op, encoding, input, &key));
    loom_op_t* reduced = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_reduce_build(builder, integer_kind, 0,
                                                  key.value, best, scalar.word,
                                                  op->location, &reduced));
    best = loom_vector_reduce_result(reduced);
    base += size;
  }
  loom_value_id_t bits;
  IREE_RETURN_IF_ERROR(loom_math_extremum_reverse_negative(
      &scalar, best, seed.mask, seed.zero, &bits));
  return loom_math_narrow_from_word(&scalar, bits, out_result);
}

iree_status_t loom_math_build_encoded_extremum(loom_rewriter_t* rewriter,
                                               const loom_op_t* op,
                                               loom_type_t type,
                                               uint32_t reduction_packet_width,
                                               loom_value_id_t* out_result) {
  loom_builder_t* builder = &rewriter->builder;
  loom_numeric_float_encoding_t encoding;
  loom_numeric_float_encoding(loom_type_element_type(type), &encoding);
  const loom_scalar_type_t word =
      loom_math_extremum_word(rewriter, encoding.integer_type);
  if (loom_vector_reduce_isa(op)) {
    return loom_math_extremum_reduce(builder, op, type, &encoding, word,
                                     reduction_packet_width, out_result);
  }
  const loom_combining_kind_t kind =
      loom_type_is_vector(type)
          ? loom_vector_float_extremum_combining_kind(op->kind)
          : loom_scalar_float_extremum_combining_kind(op->kind);
  const loom_value_id_t* operands = loom_op_const_operands(op);
  const loom_op_kind_t bound_op =
      loom_math_extremum_bound_op(rewriter, op, type, kind);

  // A pointwise operation keeps a short tail whole.
  const uint32_t width = LOOM_MATH_EXTREMUM_DOUBLEWORD_LANES;
  uint32_t count;
  if (encoding.integer_type != LOOM_SCALAR_TYPE_I64 ||
      !loom_vector_packet_static_lane_count(type, &count) || count <= width ||
      count > width * LOOM_VECTOR_PACKET_STATIC_OP_LIMIT) {
    return loom_math_extremum_packet(builder, op, type, &encoding, word, kind,
                                     bound_op, operands, out_result);
  }

  loom_value_id_t packets[LOOM_VECTOR_PACKET_STATIC_OP_LIMIT];
  uint32_t packet_count = 0;
  for (uint32_t base = 0; base < count; base += width) {
    const loom_type_t packet_type =
        loom_vector_packet_type(type, iree_min(count - base, width));
    loom_value_id_t inputs[2];
    IREE_RETURN_IF_ERROR(loom_math_packet_operands(builder, op, operands,
                                                   packet_type, base, inputs));
    IREE_RETURN_IF_ERROR(loom_math_extremum_packet(
        builder, op, packet_type, &encoding, word, kind, bound_op, inputs,
        &packets[packet_count++]));
  }
  return loom_math_packet_concat(builder, op, type, packet_count, packets,
                                 out_result);
}

// In the binade with unbiased exponent e, adjacent integers are 2^(p-e)
// encodings apart, where p is the stored fraction width. At e >= p the
// spacing is one, so every bit (including infinities and NaNs) passes through.
// Results below one are selected separately and need only defined shifts.
static iree_status_t loom_math_integral_spacing(
    const loom_math_narrow_lanes_t* lanes,
    const loom_numeric_float_encoding_t* encoding, bool split_word,
    loom_type_t count_type, loom_value_id_t magnitude, loom_value_id_t zero,
    loom_value_id_t one, loom_value_id_t* out_spacing) {
  const uint32_t fraction_width = encoding->mantissa_bit_count;
  const int64_t integral_exponent =
      (int64_t)(encoding->one_magnitude >> fraction_width) + fraction_width;
  if (lanes->vector && (encoding->integer_type == LOOM_SCALAR_TYPE_I8 ||
                        encoding->integer_type == LOOM_SCALAR_TYPE_I16)) {
    // Byte and halfword packets have cheap lane comparisons. Selecting
    // their two to ten powers of two avoids widening or scalarizing shifts.
    loom_value_id_t spacing = one;
    for (uint32_t bit = 1; bit <= fraction_width; ++bit) {
      loom_value_id_t limit, below, power;
      IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
          lanes, lanes->word, (integral_exponent - bit + 1) << fraction_width,
          &limit));
      IREE_RETURN_IF_ERROR(loom_math_narrow_compare(
          lanes, LOOM_SCALAR_CMPI_PREDICATE_ULT, magnitude, limit, &below));
      IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
          lanes, lanes->word, INT64_C(1) << bit, &power));
      IREE_RETURN_IF_ERROR(loom_math_narrow_select(lanes, below, power, spacing,
                                                   lanes->word, &spacing));
    }
    *out_spacing = spacing;
    return iree_ok_status();
  }

  loom_value_id_t fraction_bits, exponent;
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->word, fraction_width, &fraction_bits));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SHRUI, magnitude, fraction_bits, &exponent));

  // Only the exponent and the variable shift use the narrower word.
  if (split_word) {
    IREE_RETURN_IF_ERROR(
        loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, TRUNCI),
                              exponent, count_type, &exponent));
    IREE_RETURN_IF_ERROR(
        loom_math_narrow_constant(lanes, count_type, 0, &zero));
  }
  loom_value_id_t first_integral, count;
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, count_type, integral_exponent, &first_integral));
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_binary(lanes, LOOM_MATH_NARROW_KIND(lanes, SUBI), 0,
                              first_integral, exponent, count_type, &count));
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_binary(lanes, LOOM_MATH_NARROW_KIND(lanes, MAXSI), 0,
                              count, zero, count_type, &count));
  // Mask the shift even for magnitudes below one. For a pair of words,
  // the count also determines which word receives the single set bit.
  const uint32_t shift_bits =
      loom_scalar_type_bitwidth(loom_type_element_type(count_type));
  loom_value_id_t mask, shift, power;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, count_type, shift_bits - 1, &mask));
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_binary(lanes, LOOM_MATH_NARROW_KIND(lanes, ANDI), 0,
                              count, mask, count_type, &shift));
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_binary(lanes, LOOM_MATH_NARROW_KIND(lanes, SHLI), 0, one,
                              shift, count_type, &power));
  if (!split_word) {
    *out_spacing = power;
    return iree_ok_status();
  }

  // Place the power of two in the low or high word of the binary64 lane.
  loom_value_id_t word_bits, high_half, low, high;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, count_type, 32, &word_bits));
  IREE_RETURN_IF_ERROR(loom_math_narrow_compare(
      lanes, LOOM_SCALAR_CMPI_PREDICATE_UGE, count, word_bits, &high_half));
  IREE_RETURN_IF_ERROR(loom_math_narrow_cast(
      lanes, LOOM_MATH_NARROW_KIND(lanes, EXTUI), power, lanes->word, &low));
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, lanes->word, 32, &word_bits));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SHLI, low, word_bits, &high));
  return loom_math_narrow_select(lanes, high_half, high, low, lanes->word,
                                 out_spacing);
}

// The lowest retained bit gives the parity of the integral part. For
// magnitudes in [1, 2) the odd exponent bias supplies the implicit one.
static iree_status_t loom_math_integral_nearest(
    const loom_math_narrow_lanes_t* lanes, bool even, loom_value_id_t bits,
    loom_value_id_t spacing, loom_value_id_t discard_mask, loom_value_id_t zero,
    loom_value_id_t* out_increment) {
  // Doubling the remainder keeps narrow packets in their native lanes.
  // With spacing one, nothing is discarded and the comparison is false.
  loom_value_id_t remainder, doubled;
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, ANDI, bits, discard_mask, &remainder));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, ADDI, remainder, remainder, &doubled));
  // Round away on ties if twice the remainder reaches the spacing.
  // An even lower neighbor instead requires it to exceed the spacing.
  loom_value_id_t threshold = discard_mask;
  if (even) {
    loom_value_id_t parity, odd;
    IREE_RETURN_IF_ERROR(
        LOOM_MATH_NARROW_WORD(lanes, ANDI, bits, spacing, &parity));
    IREE_RETURN_IF_ERROR(loom_math_narrow_compare(
        lanes, LOOM_SCALAR_CMPI_PREDICATE_NE, parity, zero, &odd));
    IREE_RETURN_IF_ERROR(loom_math_narrow_select(
        lanes, odd, discard_mask, spacing, lanes->word, &threshold));
  }
  return loom_math_narrow_compare(lanes, LOOM_SCALAR_CMPI_PREDICATE_UGT,
                                  doubled, threshold, out_increment);
}

static iree_status_t loom_math_integral_packet(
    loom_builder_t* builder, const loom_op_t* op, loom_type_t type,
    const loom_numeric_float_encoding_t* encoding, loom_target_math_op_t mode,
    bool split_word, loom_value_id_t input, loom_value_id_t* out_result) {
  const loom_math_narrow_lanes_t layout = loom_math_narrow_lanes(
      builder, op, type, encoding->integer_type, encoding->integer_type);
  const loom_math_narrow_lanes_t* lanes = &layout;
  const loom_op_kind_t bitcast = LOOM_MATH_NARROW_KIND(lanes, BITCAST);
  const int64_t sign_bit = ~(int64_t)encoding->magnitude_mask;
  const loom_type_t count_type =
      split_word ? loom_math_narrow_retype(lanes->source, LOOM_SCALAR_TYPE_I32)
                 : lanes->word;
  loom_value_id_t bits, zero, one, one_bits, sign_mask;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_cast(lanes, bitcast, input, lanes->word, &bits));
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(lanes, lanes->word, 0, &zero));
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(lanes, count_type, 1, &one));
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->word, (int64_t)encoding->one_magnitude, &one_bits));
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, lanes->word, sign_bit, &sign_mask));

  // Reuse the sign to form the magnitude without a second mask splat.
  loom_value_id_t sign, magnitude, spacing, keep_mask;
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, ANDI, bits, sign_mask, &sign));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, XORI, bits, sign, &magnitude));
  IREE_RETURN_IF_ERROR(loom_math_integral_spacing(
      lanes, encoding, split_word, count_type, magnitude, zero, one, &spacing));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SUBI, zero, spacing, &keep_mask));

  // Masking selects the neighbor toward zero. Adding spacing - 1 first
  // selects the neighbor away from zero and leaves exact integers alone.
  // All five modes can share both neighbors after common subexpression
  // elimination. Below one the neighbors are signed zero and signed one.
  loom_value_id_t rounded, small = sign;
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, ANDI, bits, keep_mask, &rounded));
  if (mode != LOOM_TARGET_MATH_OP_TRUNCF) {
    if (split_word) {
      IREE_RETURN_IF_ERROR(
          loom_math_narrow_constant(lanes, lanes->word, 1, &one));
    }
    loom_value_id_t discard_mask, advance, small_advance;
    IREE_RETURN_IF_ERROR(
        LOOM_MATH_NARROW_WORD(lanes, SUBI, spacing, one, &discard_mask));
    if (mode == LOOM_TARGET_MATH_OP_CEILF ||
        mode == LOOM_TARGET_MATH_OP_FLOORF) {
      // Signed > 0 selects positive inputs. Unsigned > sign_bit selects
      // negative inputs. Both exclude the two zeros.
      const bool ceil = mode == LOOM_TARGET_MATH_OP_CEILF;
      IREE_RETURN_IF_ERROR(
          loom_math_narrow_compare(lanes,
                                   ceil ? LOOM_SCALAR_CMPI_PREDICATE_SGT
                                        : LOOM_SCALAR_CMPI_PREDICATE_UGT,
                                   bits, ceil ? zero : sign_mask, &advance));
      small_advance = advance;
    } else {
      const bool even = mode == LOOM_TARGET_MATH_OP_ROUNDEVENF;
      const uint64_t half_magnitude =
          encoding->one_magnitude -
          (UINT64_C(1) << encoding->mantissa_bit_count);
      loom_value_id_t half;
      IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
          lanes, lanes->word, (int64_t)half_magnitude, &half));
      IREE_RETURN_IF_ERROR(
          loom_math_narrow_compare(lanes,
                                   even ? LOOM_SCALAR_CMPI_PREDICATE_UGT
                                        : LOOM_SCALAR_CMPI_PREDICATE_UGE,
                                   magnitude, half, &small_advance));
      IREE_RETURN_IF_ERROR(loom_math_integral_nearest(
          lanes, even, bits, spacing, discard_mask, zero, &advance));
    }
    loom_value_id_t signed_one, advanced;
    IREE_RETURN_IF_ERROR(
        LOOM_MATH_NARROW_WORD(lanes, ORI, sign, one_bits, &signed_one));
    IREE_RETURN_IF_ERROR(loom_math_narrow_select(
        lanes, small_advance, signed_one, sign, lanes->word, &small));
    IREE_RETURN_IF_ERROR(
        LOOM_MATH_NARROW_WORD(lanes, ADDI, bits, discard_mask, &advanced));
    IREE_RETURN_IF_ERROR(
        LOOM_MATH_NARROW_WORD(lanes, ANDI, advanced, keep_mask, &advanced));
    IREE_RETURN_IF_ERROR(loom_math_narrow_select(
        lanes, advance, advanced, rounded, lanes->word, &rounded));
  }
  loom_value_id_t below_one;
  IREE_RETURN_IF_ERROR(loom_math_narrow_compare(
      lanes, LOOM_SCALAR_CMPI_PREDICATE_ULT, magnitude, one_bits, &below_one));
  IREE_RETURN_IF_ERROR(loom_math_narrow_select(lanes, below_one, small, rounded,
                                               lanes->word, &rounded));
  return loom_math_narrow_cast(lanes, bitcast, rounded, type, out_result);
}

iree_status_t loom_math_build_integral_rounding(
    loom_builder_t* builder, const loom_op_t* op,
    const loom_target_math_query_t* query, loom_target_math_recipe_t recipe,
    loom_value_id_t* out_result) {
  loom_numeric_float_encoding_t encoding;
  loom_numeric_float_encoding(query->element_type, &encoding);
  const loom_type_t type = query->value_type;
  const bool split_word = recipe == LOOM_TARGET_MATH_RECIPE_ROUND_INTEGRAL_U32;
  const loom_value_id_t input = loom_op_const_operands(op)[0];

  // Bound scalarized shifts to 512-bit groups. For a single group of
  // word pairs, forming both neighbors needs room for two sets of word
  // transfers. Truncation needs only one and can keep the group whole.
  // For multiple groups, use the full width to limit setup duplication.
  uint32_t count = 0;
  uint32_t width = 0;
  if ((split_word || query->element_type == LOOM_SCALAR_TYPE_F32) &&
      loom_vector_packet_static_lane_count(type, &count)) {
    const uint32_t full_width = split_word ? 8u : 16u;
    if (count >= 2 * full_width) {
      width = full_width;
    } else if (split_word && query->math_op != LOOM_TARGET_MATH_OP_TRUNCF &&
               count >= full_width) {
      width = full_width / 2;
    }
  }
  if (!width || loom_math_packet_count(count, width, /*power_of_two=*/true) >
                    LOOM_VECTOR_PACKET_STATIC_OP_LIMIT) {
    return loom_math_integral_packet(builder, op, type, &encoding,
                                     query->math_op, split_word, input,
                                     out_result);
  }
  loom_value_id_t packets[LOOM_VECTOR_PACKET_STATIC_OP_LIMIT];
  uint32_t packet_count = 0;
  for (uint32_t base = 0; base < count;) {
    const uint32_t size =
        loom_math_packet_size(count - base, width, /*power_of_two=*/true);
    const loom_type_t packet_type = loom_vector_packet_type(type, size);
    loom_value_id_t lane_group;
    IREE_RETURN_IF_ERROR(loom_math_packet_operands(
        builder, op, &input, packet_type, base, &lane_group));
    IREE_RETURN_IF_ERROR(loom_math_integral_packet(
        builder, op, packet_type, &encoding, query->math_op, split_word,
        lane_group, &packets[packet_count++]));
    base += size;
  }
  return loom_math_packet_concat(builder, op, type, packet_count, packets,
                                 out_result);
}

// A finite magnitude is significand << shift in minimum-subnormal units.
// Exponent fields zero and one share a scale. Subtracting the excess
// exponent field keeps the implicit significand bit exactly when present.
typedef struct loom_math_remainder_parts_t {
  // Unsigned significand, including the implicit bit of a normal number.
  loom_value_id_t significand;
  // Number of powers of two above the minimum subnormal unit.
  loom_value_id_t shift;
} loom_math_remainder_parts_t;

static iree_status_t loom_math_remainder_decode(
    const loom_math_narrow_lanes_t* lanes, loom_value_id_t magnitude,
    loom_value_id_t mantissa_bits, loom_value_id_t one,
    loom_math_remainder_parts_t* out_parts) {
  loom_value_id_t exponent, scale, exponent_field;
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SHRUI, magnitude, mantissa_bits, &exponent));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, MAXUI, exponent, one, &scale));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SUBI, scale, one, &out_parts->shift));
  IREE_RETURN_IF_ERROR(LOOM_MATH_NARROW_WORD(lanes, SHLI, out_parts->shift,
                                             mantissa_bits, &exponent_field));
  return LOOM_MATH_NARROW_WORD(lanes, SUBI, magnitude, exponent_field,
                               &out_parts->significand);
}

// FP8 magnitudes fit in 32 bits and binary16 magnitudes fit in 40 bits.
// The target supplies a word large enough for a single division.
static iree_status_t loom_math_remainder_units(
    const loom_math_narrow_lanes_t* lanes, const loom_value_id_t units[2],
    loom_value_id_t mantissa_bits, uint32_t headroom_bits, loom_value_id_t zero,
    loom_value_id_t* out_magnitude) {
  // E5M2 infinity decodes to 2^32, hence zero in a 32-bit word. A
  // sentinel above every finite magnitude preserves finite % infinity and
  // keeps the integer division defined for a zero divisor.
  loom_value_id_t zero_units, maximum, divisor, remainder;
  IREE_RETURN_IF_ERROR(loom_math_narrow_compare(
      lanes, LOOM_SCALAR_CMPI_PREDICATE_EQ, units[1], zero, &zero_units));
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, lanes->word, -1, &maximum));
  IREE_RETURN_IF_ERROR(loom_math_narrow_select(
      lanes, zero_units, maximum, units[1], lanes->word, &divisor));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, REMUI, units[0], divisor, &remainder));
  // The remainder is representable in the source format. Right shifting
  // removes only trailing zeros. For zero, the shift clamps to zero.
  loom_value_id_t leading_zeros, headroom, shift, exponent_field, significand;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, CTLZI),
                            remainder, lanes->word, &leading_zeros));
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, lanes->word, headroom_bits, &headroom));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SUBI, headroom, leading_zeros, &shift));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, MAXSI, shift, zero, &shift));
  IREE_RETURN_IF_ERROR(LOOM_MATH_NARROW_WORD(lanes, SHLI, shift, mantissa_bits,
                                             &exponent_field));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SHRUI, remainder, shift, &significand));
  return LOOM_MATH_NARROW_WORD(lanes, ADDI, exponent_field, significand,
                               out_magnitude);
}

static iree_status_t loom_math_remainder_encode(
    const loom_math_narrow_lanes_t* lanes, loom_value_id_t residue,
    loom_value_id_t scale, loom_value_id_t mantissa_bits,
    loom_value_id_t headroom, loom_value_id_t zero,
    loom_value_id_t* out_magnitude) {
  // Normalize a nonzero residue until its leading bit reaches the implicit
  // bit position or the scale reaches the minimum subnormal unit.
  loom_value_id_t zeros, shift, exponent_field, significand, encoded;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, CTLZI), residue,
                            lanes->word, &zeros));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SUBI, zeros, headroom, &shift));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, MINUI, shift, scale, &shift));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SUBI, scale, shift, &exponent_field));
  IREE_RETURN_IF_ERROR(LOOM_MATH_NARROW_WORD(lanes, SHLI, exponent_field,
                                             mantissa_bits, &exponent_field));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SHLI, residue, shift, &significand));
  IREE_RETURN_IF_ERROR(LOOM_MATH_NARROW_WORD(lanes, ADDI, exponent_field,
                                             significand, &encoded));
  loom_value_id_t exact_multiple;
  IREE_RETURN_IF_ERROR(loom_math_narrow_compare(
      lanes, LOOM_SCALAR_CMPI_PREDICATE_EQ, residue, zero, &exact_multiple));
  return loom_math_narrow_select(lanes, exact_multiple, zero, encoded,
                                 lanes->word, out_magnitude);
}

// Binary16 has at most 11 significand bits and 29 bits of scale separation.
// Reduce after the first 21 shifts so both dividend stages fit in one u32.
// The residue is in units of the divisor's spacing.
static iree_status_t loom_math_remainder_chunks(
    const loom_math_narrow_lanes_t* lanes,
    const loom_math_remainder_parts_t parts[2],
    const loom_value_id_t magnitude[2], loom_value_id_t mantissa_bits,
    uint32_t headroom_bits, loom_value_id_t zero, loom_value_id_t one,
    loom_value_id_t* out_magnitude) {
  loom_value_id_t gap, headroom, first_shift, second_shift, divisor, residue;
  IREE_RETURN_IF_ERROR(LOOM_MATH_NARROW_WORD(lanes, MAXUI, parts[0].shift,
                                             parts[1].shift, &gap));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SUBI, gap, parts[1].shift, &gap));
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, lanes->word, headroom_bits, &headroom));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, MINUI, gap, headroom, &first_shift));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SUBI, gap, first_shift, &second_shift));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, MAXUI, parts[1].significand, one, &divisor));
  IREE_RETURN_IF_ERROR(LOOM_MATH_NARROW_WORD(lanes, SHLI, parts[0].significand,
                                             first_shift, &residue));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, REMUI, residue, divisor, &residue));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SHLI, residue, second_shift, &residue));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, REMUI, residue, divisor, &residue));
  loom_value_id_t encoded, smaller;
  IREE_RETURN_IF_ERROR(loom_math_remainder_encode(
      lanes, residue, parts[1].shift, mantissa_bits, headroom, zero, &encoded));
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_compare(lanes, LOOM_SCALAR_CMPI_PREDICATE_ULT,
                               magnitude[0], magnitude[1], &smaller));
  return loom_math_narrow_select(lanes, smaller, magnitude[0], encoded,
                                 lanes->word, out_magnitude);
}

// Estimate floor(2^(W-1) / D) from below. D is the normalized
// divisor, rounded up when only its upper significand bits are used.
// No division uses more than 32 bits, including for binary64.
static iree_status_t loom_math_remainder_inverse(
    const loom_math_narrow_lanes_t* lanes, loom_value_id_t divisor,
    loom_value_id_t one, loom_value_id_t discard,
    loom_value_id_t* out_inverse) {
  loom_value_id_t top = divisor, denominator = divisor;
  if (discard != LOOM_VALUE_ID_INVALID) {
    IREE_RETURN_IF_ERROR(
        LOOM_MATH_NARROW_WORD(lanes, SHRUI, divisor, discard, &top));
    IREE_RETURN_IF_ERROR(
        LOOM_MATH_NARROW_WORD(lanes, ADDI, top, one, &denominator));
  }

  const loom_type_t seed_type =
      loom_math_narrow_retype(lanes->word, LOOM_SCALAR_TYPE_I32);
  loom_value_id_t numerator;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, seed_type, INT32_MIN, &numerator));
  if (loom_type_element_type(lanes->word) == LOOM_SCALAR_TYPE_I32) {
    return LOOM_MATH_NARROW_WORD(lanes, DIVUI, numerator, denominator,
                                 out_inverse);
  }

  // D = top + 1, so ceil(D / 2^16) = (top >> 16) + 1.
  // With seed = floor(2^31 / ceil(D / 2^16)), the relative error
  // of seed << 16 is < 2^-14. One Newton step squares that error.
  // E = 2^47 - seed*D is nonnegative and seed*E fits a word.
  loom_value_id_t seed_shift, fraction_bits, scaled_one, upper, small_divisor,
      seed;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, lanes->word, 16, &seed_shift));
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, lanes->word, 31, &fraction_bits));
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->word, INT64_C(1) << 47, &scaled_one));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SHRUI, top, seed_shift, &upper));
  IREE_RETURN_IF_ERROR(LOOM_MATH_NARROW_WORD(lanes, ADDI, upper, one, &upper));
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, TRUNCI), upper,
                            seed_type, &small_divisor));
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_binary(lanes, LOOM_MATH_NARROW_KIND(lanes, DIVUI), 0,
                              numerator, small_divisor, seed_type, &seed));
  IREE_RETURN_IF_ERROR(loom_math_narrow_cast(
      lanes, LOOM_MATH_NARROW_KIND(lanes, EXTUI), seed, lanes->word, &seed));
  loom_value_id_t error, adjustment, scaled;
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, MULI, seed, denominator, &error));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SUBI, scaled_one, error, &error));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, MULI, seed, error, &adjustment));
  IREE_RETURN_IF_ERROR(LOOM_MATH_NARROW_WORD(lanes, SHRUI, adjustment,
                                             fraction_bits, &adjustment));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SHLI, seed, seed_shift, &scaled));
  return LOOM_MATH_NARROW_WORD(lanes, ADDI, scaled, adjustment, out_inverse);
}

// Reduce (r << shift) modulo d. The initial significand r is < 2d.
// With the chosen shift bound, the quotient estimate is low by at
// most one. The true difference is in [0, 2d), so its two terms can
// wrap in the word without changing the result.
static iree_status_t loom_math_remainder_step(
    const loom_math_narrow_lanes_t* lanes, loom_region_t* before,
    loom_value_id_t zero, loom_value_id_t limit, loom_value_id_t point,
    loom_value_id_t discard, loom_value_id_t divisor, loom_value_id_t inverse) {
  const loom_value_id_t distance = loom_region_entry_arg_id(before, 0);
  const loom_value_id_t residue = loom_region_entry_arg_id(before, 1);
  loom_value_id_t shift, down, top = residue, quotient;
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, MINUI, distance, limit, &shift));
  IREE_RETURN_IF_ERROR(LOOM_MATH_NARROW_WORD(lanes, SUBI, point, shift, &down));
  if (discard != LOOM_VALUE_ID_INVALID) {
    IREE_RETURN_IF_ERROR(
        LOOM_MATH_NARROW_WORD(lanes, SHRUI, residue, discard, &top));
  }
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, MULI, top, inverse, &quotient));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SHRUI, quotient, down, &quotient));
  loom_value_id_t scaled, multiple, difference, corrected, next;
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SHLI, residue, shift, &scaled));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, MULI, quotient, divisor, &multiple));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SUBI, scaled, multiple, &difference));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SUBI, difference, divisor, &corrected));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, MINUI, difference, corrected, &next));

  // Once a lane finishes, reducing its residue with shift zero is
  // the identity. Only the continuation test crosses lanes.
  loom_value_id_t remaining, more;
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SUBI, distance, shift, &remaining));
  IREE_RETURN_IF_ERROR(loom_math_narrow_compare(
      lanes, LOOM_SCALAR_CMPI_PREDICATE_NE, remaining, zero, &more));
  if (lanes->vector) {
    loom_op_t* initial = NULL;
    const loom_type_t predicate = loom_type_scalar(LOOM_SCALAR_TYPE_I1);
    IREE_RETURN_IF_ERROR(loom_scalar_constant_build(lanes->builder,
                                                    loom_attr_i64(0), predicate,
                                                    lanes->location, &initial));
    loom_op_t* any = NULL;
    IREE_RETURN_IF_ERROR(
        loom_vector_reduce_build(lanes->builder, LOOM_COMBINING_KIND_ORI, 0,
                                 more, loom_scalar_constant_result(initial),
                                 predicate, lanes->location, &any));
    more = loom_vector_reduce_result(any);
  }
  const loom_value_id_t forwarded[] = {remaining, next};
  loom_op_t* condition = NULL;
  return loom_scf_condition_build(lanes->builder, more, forwarded, 2,
                                  lanes->location, &condition);
}

// Normalize even a subnormal divisor to p bits. The exponent gap can
// then be retired several bits at a time, with one reciprocal shared
// by all iterations. A post-test loop also reduces equal exponents.
static iree_status_t loom_math_remainder_wide(
    const loom_math_narrow_lanes_t* lanes,
    const loom_math_remainder_parts_t parts[2], loom_value_id_t inactive,
    loom_value_id_t mantissa_bits, uint32_t headroom_bits, loom_value_id_t zero,
    loom_value_id_t one, loom_value_id_t* out_magnitude) {
  loom_value_id_t divisor, headroom, extra, gap;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, lanes->word, headroom_bits, &headroom));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, MAXUI, parts[1].significand, one, &divisor));
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, CTLZI), divisor,
                            lanes->word, &extra));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SUBI, extra, headroom, &extra));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SHLI, divisor, extra, &divisor));
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SUBI, parts[0].shift, parts[1].shift, &gap));
  IREE_RETURN_IF_ERROR(LOOM_MATH_NARROW_WORD(lanes, ADDI, gap, extra, &gap));
  loom_value_id_t initial;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_select(lanes, inactive, zero, gap, lanes->word, &gap));
  IREE_RETURN_IF_ERROR(loom_math_narrow_select(
      lanes, inactive, zero, parts[0].significand, lanes->word, &initial));

  // For r/d < 2, rounding r down and d up to S leading bits loses
  // less than 3*2^(1-S) in the ratio (zero for BF16). Truncating the
  // reciprocal loses < 2^(S+1-W) more. The binary64 Newton step adds
  // < 2^-27. These bounds sum to less than 2^-chunk for shifts up
  // to 23 (BF16), 13 (F32), or 26 (F64) bits. Scaling by 2^chunk
  // therefore costs at most one in the integer quotient.
  const uint32_t word_bits =
      loom_scalar_type_bitwidth(loom_type_element_type(lanes->word));
  const uint32_t precision = word_bits - headroom_bits;
  const uint32_t kept = iree_min(precision, word_bits / 2);
  const uint32_t chunk = kept == precision ? word_bits - precision - 1
                                           : kept - (word_bits == 64 ? 6 : 3);
  loom_value_id_t discard = LOOM_VALUE_ID_INVALID, point, limit, inverse;
  if (kept < precision) {
    IREE_RETURN_IF_ERROR(loom_math_narrow_constant(lanes, lanes->word,
                                                   precision - kept, &discard));
  }
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, lanes->word, word_bits - 1, &point));
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, lanes->word, chunk, &limit));
  IREE_RETURN_IF_ERROR(
      loom_math_remainder_inverse(lanes, divisor, one, discard, &inverse));

  loom_builder_t* builder = lanes->builder;
  const loom_value_id_t inputs[] = {gap, initial};
  loom_op_t* loop = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_while_build(builder, inputs, 2, NULL, NULL, 2,
                                            NULL, 0, lanes->location, &loop));
  loom_region_t* before = loom_scf_while_before(loop);
  const loom_builder_ip_t saved =
      loom_builder_enter_region(builder, loop, before);
  iree_status_t status = loom_math_remainder_step(
      lanes, before, zero, limit, point, discard, divisor, inverse);
  if (iree_status_is_ok(status)) {
    loom_region_t* after = loom_scf_while_after(loop);
    loom_builder_enter_region(builder, loop, after);
    const loom_value_id_t forwarded[] = {loom_region_entry_arg_id(after, 0),
                                         loom_region_entry_arg_id(after, 1)};
    loom_op_t* yield = NULL;
    status =
        loom_scf_yield_build(builder, forwarded, 2, lanes->location, &yield);
  }
  loom_builder_restore(builder, saved);
  IREE_RETURN_IF_ERROR(status);
  loom_value_id_t residue = loom_scf_while_results(loop).values[1];
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, SHRUI, residue, extra, &residue));
  return loom_math_remainder_encode(lanes, residue, parts[1].shift,
                                    mantissa_bits, headroom, zero,
                                    out_magnitude);
}

typedef enum loom_math_remainder_method_e {
  // Whole counts of minimum subnormals fit in one word.
  LOOM_MATH_REMAINDER_UNITS,
  // Binary16 fits in two successive 32-bit reductions.
  LOOM_MATH_REMAINDER_CHUNKS,
  // Larger exponent gaps need a variable number of steps.
  LOOM_MATH_REMAINDER_RECIPROCAL,
} loom_math_remainder_method_t;

static iree_status_t loom_math_remainder_packet(
    const loom_math_narrow_lanes_t* lanes,
    const loom_numeric_float_encoding_t* encoding,
    loom_math_remainder_method_t method, const loom_value_id_t operands[2],
    loom_value_id_t* out_result) {
  const loom_scalar_type_t word_element = loom_type_element_type(lanes->word);
  const bool has_infinity =
      encoding->special_layout == LOOM_NUMERIC_FLOAT_SPECIAL_LAYOUT_IEEE;
  const uint32_t headroom_bits = loom_scalar_type_bitwidth(word_element) - 1 -
                                 encoding->mantissa_bit_count;
  loom_value_id_t mantissa_bits, zero, one, magnitude_mask, sign_mask;
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->word, encoding->mantissa_bit_count, &mantissa_bits));
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(lanes, lanes->word, 0, &zero));
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(lanes, lanes->word, 1, &one));
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->word, (int64_t)encoding->magnitude_mask, &magnitude_mask));
  const int64_t sign_bit = word_element == encoding->integer_type
                               ? ~(int64_t)encoding->magnitude_mask
                               : (int64_t)(encoding->magnitude_mask + 1);
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_constant(lanes, lanes->word, sign_bit, &sign_mask));
  loom_value_id_t bits[2], magnitude[2], units[2];
  loom_math_remainder_parts_t parts[2];
  for (int i = 0; i < 2; ++i) {
    IREE_RETURN_IF_ERROR(loom_math_narrow_to_word(
        lanes, LOOM_MATH_NARROW_KIND(lanes, EXTUI), operands[i], &bits[i]));
    IREE_RETURN_IF_ERROR(LOOM_MATH_NARROW_WORD(lanes, ANDI, bits[i],
                                               magnitude_mask, &magnitude[i]));
    IREE_RETURN_IF_ERROR(loom_math_remainder_decode(
        lanes, magnitude[i], mantissa_bits, one, &parts[i]));
    if (method == LOOM_MATH_REMAINDER_UNITS) {
      // Consume this operand's scale before opening the next live range.
      IREE_RETURN_IF_ERROR(LOOM_MATH_NARROW_WORD(
          lanes, SHLI, parts[i].significand, parts[i].shift, &units[i]));
    }
  }
  loom_value_id_t result = bits[0], sign;
  loom_value_id_t smaller = LOOM_VALUE_ID_INVALID;
  if (method == LOOM_MATH_REMAINDER_UNITS) {
    IREE_RETURN_IF_ERROR(loom_math_remainder_units(
        lanes, units, mantissa_bits, headroom_bits, zero, &result));
  } else if (method == LOOM_MATH_REMAINDER_CHUNKS) {
    IREE_RETURN_IF_ERROR(
        loom_math_remainder_chunks(lanes, parts, magnitude, mantissa_bits,
                                   headroom_bits, zero, one, &result));
  }
  IREE_RETURN_IF_ERROR(
      LOOM_MATH_NARROW_WORD(lanes, ANDI, bits[0], sign_mask, &sign));
  if (method == LOOM_MATH_REMAINDER_RECIPROCAL) {
    // Finish exceptional and smaller magnitudes before the reduction. The
    // loop needs only this signed prefix and can release both input encodings.
    IREE_RETURN_IF_ERROR(
        loom_math_narrow_compare(lanes, LOOM_SCALAR_CMPI_PREDICATE_ULT,
                                 magnitude[0], magnitude[1], &smaller));
    IREE_RETURN_IF_ERROR(loom_math_narrow_select(lanes, smaller, result, sign,
                                                 lanes->word, &result));
  } else {
    IREE_RETURN_IF_ERROR(
        LOOM_MATH_NARROW_WORD(lanes, ORI, result, sign, &result));
  }

  // A dividend must be finite. Valid divisor magnitudes form the closed
  // interval [1, last_numeric], including infinity in IEEE formats.
  loom_value_id_t first_special, last_numeric, biased_divisor;
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->word, (int64_t)encoding->special_magnitude,
      &first_special));
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->word, (int64_t)encoding->special_magnitude - !has_infinity,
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
  loom_value_id_t quiet_nan;
  IREE_RETURN_IF_ERROR(loom_math_narrow_constant(
      lanes, lanes->word,
      (int64_t)(encoding->special_magnitude | encoding->quiet_nan_bit),
      &quiet_nan));
  IREE_RETURN_IF_ERROR(loom_math_narrow_select(lanes, invalid, quiet_nan,
                                               result, lanes->word, &result));
  if (method == LOOM_MATH_REMAINDER_RECIPROCAL) {
    loom_value_id_t inactive, reduced;
    IREE_RETURN_IF_ERROR(
        loom_math_narrow_binary(lanes, LOOM_MATH_NARROW_KIND(lanes, ORI), 0,
                                smaller, invalid, lanes->predicate, &inactive));
    IREE_RETURN_IF_ERROR(loom_math_remainder_wide(lanes, parts, inactive,
                                                  mantissa_bits, headroom_bits,
                                                  zero, one, &reduced));
    IREE_RETURN_IF_ERROR(
        LOOM_MATH_NARROW_WORD(lanes, ORI, result, reduced, &result));
  }
  return loom_math_narrow_from_word(lanes, result, out_result);
}

iree_status_t loom_math_build_remainder(loom_builder_t* builder,
                                        const loom_op_t* op,
                                        const loom_target_math_query_t* query,
                                        loom_target_math_recipe_t recipe,
                                        loom_value_id_t* out_result) {
  loom_numeric_float_encoding_t encoding;
  loom_numeric_float_encoding(query->element_type, &encoding);
  const bool wide_divide = recipe == LOOM_TARGET_MATH_RECIPE_REMAINDER_U64;
  const loom_scalar_type_t word =
      wide_divide || query->element_type == LOOM_SCALAR_TYPE_F64
          ? LOOM_SCALAR_TYPE_I64
          : LOOM_SCALAR_TYPE_I32;
  const loom_math_remainder_method_t method =
      wide_divide || encoding.integer_type == LOOM_SCALAR_TYPE_I8
          ? LOOM_MATH_REMAINDER_UNITS
      : query->element_type == LOOM_SCALAR_TYPE_F16
          ? LOOM_MATH_REMAINDER_CHUNKS
          : LOOM_MATH_REMAINDER_RECIPROCAL;
  const loom_value_id_t* operands = loom_op_const_operands(op);
  const loom_type_t type = query->value_type;

  // Each reciprocal loop runs as long as its slowest lane. Limit the
  // reduction and its loop-carried values to 256-bit power-of-two groups.
  // This also avoids scalarizing odd tails and holding every predicate of
  // a long vector live across the loop. The fixed-width recipes have no
  // cross-lane test and keep their original shapes.
  const uint32_t width = word == LOOM_SCALAR_TYPE_I64 ? 4 : 8;
  uint32_t count;
  if (method != LOOM_MATH_REMAINDER_RECIPROCAL ||
      !loom_vector_packet_static_lane_count(type, &count) ||
      (count <= width && iree_is_power_of_two_uint64(count)) ||
      loom_math_packet_count(count, width, /*power_of_two=*/true) >
          LOOM_VECTOR_PACKET_STATIC_OP_LIMIT) {
    const loom_math_narrow_lanes_t lanes =
        loom_math_narrow_lanes(builder, op, type, encoding.integer_type, word);
    return loom_math_remainder_packet(&lanes, &encoding, method, operands,
                                      out_result);
  }

  loom_value_id_t packets[LOOM_VECTOR_PACKET_STATIC_OP_LIMIT];
  uint32_t packet_count = 0;
  for (uint32_t base = 0; base < count;) {
    const uint32_t size =
        loom_math_packet_size(count - base, width, /*power_of_two=*/true);
    const loom_type_t packet_type = loom_vector_packet_type(type, size);
    loom_value_id_t inputs[2];
    IREE_RETURN_IF_ERROR(loom_math_packet_operands(builder, op, operands,
                                                   packet_type, base, inputs));
    const loom_math_narrow_lanes_t lanes = loom_math_narrow_lanes(
        builder, op, packet_type, encoding.integer_type, word);
    IREE_RETURN_IF_ERROR(loom_math_remainder_packet(
        &lanes, &encoding, method, inputs, &packets[packet_count++]));
    base += size;
  }
  return loom_math_packet_concat(builder, op, type, packet_count, packets,
                                 out_result);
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
                               signed_bits, lanes->f32, out_value);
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
                               rounded, lanes->f32, out_value);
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
      lanes, op->kind, op->instance_flags, lhs, rhs, lanes->f32, &value));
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
                              normalized, lanes->f32, &value));
  }
  loom_value_id_t narrow;
  IREE_RETURN_IF_ERROR(
      loom_math_narrow_cast(lanes, LOOM_MATH_NARROW_KIND(lanes, FPTRUNC), value,
                            lanes->source, &narrow));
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
                               result, lanes->source, out_result);
}

#undef LOOM_MATH_NARROW_KIND
