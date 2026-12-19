// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/packet_arithmetic.h"

#include "iree/base/internal/math.h"
#include "loom/ops/scalar/ops.h"
#include "loom/transforms/math/exponent.h"

typedef loom_math_evaluation_value_t loom_math_value_t;

// The builders all have one result in the packet's source location.
#define LOOM_VECTOR(name, result, ...)                                       \
  do {                                                                       \
    loom_op_t* op = NULL;                                                    \
    IREE_RETURN_IF_ERROR(                                                    \
        loom_vector_##name##_build(&evaluation->rewriter->builder,           \
                                   __VA_ARGS__, evaluation->location, &op)); \
    (result) = loom_vector_##name##_result(op);                              \
  } while (0)

static loom_type_t loom_math_packet_i32(
    const loom_math_evaluation_t* evaluation) {
  return loom_math_evaluation_type_with_element(evaluation->value_type,
                                                LOOM_SCALAR_TYPE_I32);
}

#define LOOM_COMPARE(predicate, lhs, rhs, result)                            \
  LOOM_VECTOR(cmpi, result, predicate, lhs, rhs,                             \
              loom_math_packet_i32(evaluation),                              \
              loom_math_evaluation_type_with_element(evaluation->value_type, \
                                                     LOOM_SCALAR_TYPE_I1))

iree_status_t loom_math_packet_compare_encodings(
    loom_math_evaluation_t* evaluation, uint8_t predicate,
    loom_math_value_t lhs, loom_math_value_t rhs,
    loom_value_id_t* out_condition) {
  const loom_type_t integer = loom_math_packet_i32(evaluation);
  loom_value_id_t left, right;
  LOOM_VECTOR(bitcast, left, lhs.accumulator, evaluation->value_type, integer);
  LOOM_VECTOR(bitcast, right, rhs.accumulator, evaluation->value_type, integer);
  LOOM_COMPARE(predicate, left, right, *out_condition);
  return iree_ok_status();
}

typedef struct loom_math_split_factor_t {
  // Leading BF16 approximation.
  loom_value_id_t high;
  // First residual rounded to BF16.
  loom_value_id_t low;
  // Second residual for F32 results.
  loom_value_id_t tail;
} loom_math_split_factor_t;

static bool loom_math_packet_full_precision(
    const loom_math_evaluation_t* evaluation) {
  return loom_type_element_type(evaluation->source_result_type) ==
         LOOM_SCALAR_TYPE_F32;
}

static iree_status_t loom_math_split_factor(loom_math_evaluation_t* evaluation,
                                            loom_value_id_t value,
                                            loom_math_split_factor_t* out) {
  const loom_type_t wide = evaluation->value_type;
  const loom_type_t narrow = evaluation->product_type;
  const uint8_t flags = evaluation->descriptor.conversion.product_flags;
  const uint8_t residual_flags =
      evaluation->fastmath_flags & LOOM_MATH_PACKET_FINITE;
  loom_value_id_t extended, residual;
  LOOM_VECTOR(fptrunc, out->high, flags, value, wide, narrow);
  LOOM_VECTOR(extf, extended, flags, out->high, narrow, wide);
  LOOM_VECTOR(subf, residual, residual_flags, value, extended, wide);
  LOOM_VECTOR(fptrunc, out->low, flags, residual, wide, narrow);
  out->tail = LOOM_VALUE_ID_INVALID;
  if (loom_math_packet_full_precision(evaluation)) {
    LOOM_VECTOR(extf, extended, flags, out->low, narrow, wide);
    LOOM_VECTOR(subf, residual, residual_flags, residual, extended, wide);
    LOOM_VECTOR(fptrunc, out->tail, flags, residual, wide, narrow);
  }
  return iree_ok_status();
}

// For F32, keep all six products a_i*b_j with i+j <= 2, numbering
// components from the most significant. Narrow results use all four
// high/low products. Accumulate smaller terms first and reuse the last
// left pair for both rows of the high/low product.
static iree_status_t loom_math_split_dot(loom_math_evaluation_t* evaluation,
                                         loom_math_split_factor_t a,
                                         loom_math_split_factor_t b,
                                         loom_value_id_t* out) {
  const loom_type_t type = evaluation->value_type;
  const loom_type_t pair = evaluation->paired_product_type;
  if (evaluation->zero_accumulator == LOOM_VALUE_ID_INVALID) {
    LOOM_VECTOR(splatf, evaluation->zero_accumulator, 0.0, type);
  }
  loom_value_id_t sum = evaluation->zero_accumulator;
  loom_value_id_t left, right;
  if (loom_math_packet_full_precision(evaluation)) {
    LOOM_VECTOR(interleave, left, 0, a.tail, a.high, pair);
    LOOM_VECTOR(interleave, right, 0, b.high, b.tail, pair);
    LOOM_VECTOR(dot2f, sum, left, right, sum, type);
  }
  LOOM_VECTOR(interleave, left, 0, a.low, a.high, pair);
  LOOM_VECTOR(interleave, right, 0, b.low, b.low, pair);
  LOOM_VECTOR(dot2f, sum, left, right, sum, type);
  LOOM_VECTOR(interleave, right, 0, b.high, b.high, pair);
  LOOM_VECTOR(dot2f, sum, left, right, sum, type);
  *out = sum;
  return iree_ok_status();
}

iree_status_t loom_math_packet_split_product(loom_math_evaluation_t* evaluation,
                                             loom_math_value_t lhs,
                                             loom_math_value_t rhs,
                                             loom_math_value_t* out_result) {
  loom_math_split_factor_t a;
  IREE_RETURN_IF_ERROR(loom_math_split_factor(evaluation, lhs.accumulator, &a));
  loom_math_split_factor_t b = a;
  if (rhs.accumulator != lhs.accumulator) {
    IREE_RETURN_IF_ERROR(
        loom_math_split_factor(evaluation, rhs.accumulator, &b));
  }
  loom_value_id_t product;
  IREE_RETURN_IF_ERROR(loom_math_split_dot(evaluation, a, b, &product));
  *out_result = loom_math_evaluation_value_from_id(product);
  return iree_ok_status();
}

// The duplicated integer multiplies both components of a constant in one
// dot product. Split the constants at construction time.
static iree_status_t loom_math_packet_integer_multiple(
    loom_math_evaluation_t* evaluation, loom_value_id_t integer_pair,
    float coefficient, loom_value_id_t* out_product) {
  const float high = iree_math_round_to_nearest_bf16(coefficient);
  const float low = iree_math_round_to_nearest_bf16(coefficient - high);
  loom_value_id_t leading, trailing, pair;
  LOOM_VECTOR(splatf, leading, high, evaluation->product_type);
  LOOM_VECTOR(splatf, trailing, low, evaluation->product_type);
  LOOM_VECTOR(interleave, pair, 0, leading, trailing,
              evaluation->paired_product_type);
  LOOM_VECTOR(dot2f, *out_product, integer_pair, pair,
              evaluation->zero_accumulator, evaluation->value_type);
  return iree_ok_status();
}

iree_status_t loom_math_packet_reduce_multiple(
    loom_math_evaluation_t* evaluation, loom_math_value_t x,
    loom_math_value_t k, float high, float low,
    loom_math_value_t* out_residual) {
  const loom_type_t type = evaluation->value_type;
  loom_value_id_t integer, pair, half, tail;
  LOOM_VECTOR(fptrunc, integer, evaluation->descriptor.conversion.product_flags,
              k.accumulator, type, evaluation->product_type);
  LOOM_VECTOR(interleave, pair, 0, integer, integer,
              evaluation->paired_product_type);
  if (evaluation->zero_accumulator == LOOM_VALUE_ID_INVALID) {
    LOOM_VECTOR(splatf, evaluation->zero_accumulator, 0.0, type);
  }
  IREE_RETURN_IF_ERROR(
      loom_math_packet_integer_multiple(evaluation, pair, -0.5f * high, &half));
  // An adder aligning both operands to the coarser exponent can drop a bit
  // of x when k*high lies in the next binade. Each half fits on x's
  // precision grid. The first difference is still a multiple of that
  // spacing, so aligning it with the other half loses no significant bit.
  loom_value_id_t residual;
  LOOM_VECTOR(addf, residual, evaluation->fastmath_flags, x.accumulator, half,
              type);
  LOOM_VECTOR(addf, residual, evaluation->fastmath_flags, residual, half, type);
  IREE_RETURN_IF_ERROR(
      loom_math_packet_integer_multiple(evaluation, pair, -low, &tail));
  LOOM_VECTOR(addf, residual, evaluation->fastmath_flags, residual, tail, type);
  *out_residual = loom_math_evaluation_value_from_id(residual);
  return iree_ok_status();
}

// Targets with a narrow vector multiplier can still have full-precision
// scalar inverse and square root instructions. Only that primitive needs
// individual lanes. The polynomial and range reduction stay vectorized.
static iree_status_t loom_math_packet_scalar_primitive(
    loom_math_evaluation_t* evaluation, bool reciprocal,
    loom_math_value_t input, loom_math_value_t* out_result) {
  loom_builder_t* builder = &evaluation->rewriter->builder;
  const loom_type_t type = loom_type_scalar(LOOM_SCALAR_TYPE_F32);
  const uint16_t count = evaluation->descriptor.packet_lane_count;
  loom_value_id_t* lanes = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      evaluation->rewriter->arena, count, sizeof(*lanes), (void**)&lanes));
  loom_value_id_t unit = LOOM_VALUE_ID_INVALID;
  if (reciprocal) {
    loom_op_t* constant;
    IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
        builder, loom_attr_f64(1.0), type, evaluation->location, &constant));
    unit = loom_scalar_constant_result(constant);
  }
  for (int64_t i = 0; i < count; ++i) {
    loom_value_id_t lane;
    LOOM_VECTOR(extract, lane, input.accumulator, NULL, 0, &i, 1, type);
    loom_op_t* result;
    if (reciprocal) {
      IREE_RETURN_IF_ERROR(loom_scalar_divf_build(
          builder, LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP, unit, lane, type,
          evaluation->location, &result));
    } else {
      IREE_RETURN_IF_ERROR(
          loom_scalar_sqrtf_build(builder, LOOM_TARGET_MATH_FASTMATH_FLAG_AFN,
                                  lane, type, evaluation->location, &result));
    }
    lanes[i] = loom_op_results(result)[0];
  }
  loom_value_id_t value;
  LOOM_VECTOR(from_elements, value, lanes, count, evaluation->value_type);
  *out_result = loom_math_evaluation_value_from_id(value);
  return iree_ok_status();
}

// The reflected binary32 encoding seeds the reciprocal within 5.1% on
// normal binades. Each Newton step squares its relative error. Two steps
// suffice for narrow significands or a subsequent quotient correction.
iree_status_t loom_math_packet_reciprocal(
    loom_math_evaluation_t* evaluation, loom_math_value_t input,
    loom_math_packet_reciprocal_mode_t mode, loom_math_value_t* out_result) {
  if (loom_math_packet_uses_split_products(evaluation)) {
    return loom_math_packet_scalar_primitive(evaluation, true, input,
                                             out_result);
  }
  const loom_type_t type = evaluation->value_type;
  const loom_type_t integer = loom_math_packet_i32(evaluation);
  const uint8_t flags = evaluation->fastmath_flags;
  loom_value_id_t bits, bias, seed, inverse, unit, negative;
  LOOM_VECTOR(bitcast, bits, input.accumulator, type, integer);
  LOOM_VECTOR(splati, bias, 0x7ef311c3, integer);
  LOOM_VECTOR(subi, seed, 0, bias, bits, integer);
  LOOM_VECTOR(bitcast, inverse, seed, integer, type);
  LOOM_VECTOR(negf, negative, 0, input.accumulator, type);
  LOOM_VECTOR(splatf, unit, 1.0, type);
  const int steps = loom_math_packet_full_precision(evaluation) &&
                            mode != LOOM_MATH_PACKET_RECIPROCAL_QUOTIENT
                        ? 3
                        : 2;
  for (int i = 0; i < steps; ++i) {
    loom_value_id_t error;
    LOOM_VECTOR(fmaf, error, flags, negative, inverse, unit, type);
    LOOM_VECTOR(fmaf, inverse, flags, inverse, error, inverse, type);
  }
  if (mode == LOOM_MATH_PACKET_RECIPROCAL_ZERO_TAIL) {
    // Only unary atan can have such a large divisor. Its angle already
    // rounds to pi/2 before the seed leaves the normal range.
    loom_value_id_t limit, large, zero;
    LOOM_VECTOR(splati, limit, 0x7e800000, integer);
    LOOM_COMPARE(LOOM_VECTOR_CMPI_PREDICATE_UGT, bits, limit, large);
    LOOM_VECTOR(splatf, zero, 0.0, type);
    LOOM_VECTOR(select, inverse, large, zero, inverse, type);
  }
  *out_result = loom_math_evaluation_value_from_id(inverse);
  return iree_ok_status();
}

iree_status_t loom_math_packet_sqrt(loom_math_evaluation_t* evaluation,
                                    loom_math_value_t input,
                                    loom_math_value_t* out_result) {
  if (loom_math_packet_uses_split_products(evaluation)) {
    return loom_math_packet_scalar_primitive(evaluation, false, input,
                                             out_result);
  }
  // Refine a reciprocal square root, then correct the root by
  // (x - root^2)/(2*root). At x = 0 the seed stays finite and the root
  // and residual are both zero.
  const loom_type_t type = evaluation->value_type;
  const loom_type_t integer = loom_math_packet_i32(evaluation);
  const uint8_t flags = evaluation->fastmath_flags;
  loom_value_id_t bits, bias, shift, seed, inverse, half, minus_half;
  LOOM_VECTOR(bitcast, bits, input.accumulator, type, integer);
  LOOM_VECTOR(splati, bias, 0x5f375a86, integer);
  LOOM_VECTOR(splati, shift, 1, integer);
  LOOM_VECTOR(shrui, bits, bits, shift, integer);
  LOOM_VECTOR(subi, seed, 0, bias, bits, integer);
  LOOM_VECTOR(bitcast, inverse, seed, integer, type);
  LOOM_VECTOR(splatf, half, 0.5, type);
  LOOM_VECTOR(splatf, minus_half, -0.5, type);
  const int steps = loom_math_packet_full_precision(evaluation) ? 2 : 1;
  for (int i = 0; i < steps; ++i) {
    loom_value_id_t product, factor, error;
    LOOM_VECTOR(mulf, product, flags, input.accumulator, inverse, type);
    LOOM_VECTOR(mulf, factor, flags, minus_half, inverse, type);
    LOOM_VECTOR(fmaf, error, flags, product, factor, half, type);
    LOOM_VECTOR(fmaf, inverse, flags, error, inverse, inverse, type);
  }
  loom_value_id_t root, negative, residual, factor;
  LOOM_VECTOR(mulf, root, flags, input.accumulator, inverse, type);
  LOOM_VECTOR(negf, negative, 0, root, type);
  LOOM_VECTOR(fmaf, residual, flags, negative, root, input.accumulator, type);
  LOOM_VECTOR(mulf, factor, flags, half, inverse, type);
  LOOM_VECTOR(fmaf, root, flags, residual, factor, root, type);
  *out_result = loom_math_evaluation_value_from_id(root);
  return iree_ok_status();
}

// Adjust the exponent of a normal magnitude. Below minimum normal, lift by
// 2^24 and round on the grid at 2^-102. Removing that bias in the integer
// domain yields the subnormal encoding, including a carry to minimum normal.
static iree_status_t loom_math_packet_apply_decrement(
    loom_math_evaluation_t* evaluation, loom_value_id_t value,
    loom_value_id_t decrement, loom_math_value_t* out_result) {
  const loom_type_t type = evaluation->value_type;
  const loom_type_t integer = loom_math_packet_i32(evaluation);
  loom_value_id_t bits, lift, zero, lifted, bias, sum, bias_bits;
  LOOM_VECTOR(bitcast, bits, value, type, integer);
  LOOM_VECTOR(subi, bits, 0, bits, decrement, integer);
  LOOM_VECTOR(splati, lift, 24 << 23, integer);
  LOOM_VECTOR(splati, zero, 0, integer);
  LOOM_VECTOR(addi, lifted, 0, bits, lift, integer);
  LOOM_VECTOR(maxsi, lifted, zero, lifted, integer);
  LOOM_VECTOR(bitcast, sum, lifted, integer, type);
  LOOM_VECTOR(splatf, bias, 0x1p-102, type);
  // Unselected lanes are integer encodings outside the subnormal grid.
  const uint8_t flags = evaluation->fastmath_flags & ~LOOM_MATH_PACKET_FINITE;
  LOOM_VECTOR(addf, sum, flags, sum, bias, type);
  LOOM_VECTOR(bitcast, lifted, sum, type, integer);
  LOOM_VECTOR(bitcast, bias_bits, bias, type, integer);
  LOOM_VECTOR(subi, lifted, 0, lifted, bias_bits, integer);
  loom_value_id_t minimum, tiny;
  LOOM_VECTOR(splati, minimum, 1 << 23, integer);
  LOOM_COMPARE(LOOM_VECTOR_CMPI_PREDICATE_SLT, bits, minimum, tiny);
  LOOM_VECTOR(select, bits, tiny, lifted, bits, integer);
  LOOM_VECTOR(bitcast, value, bits, integer, type);
  *out_result = loom_math_evaluation_value_from_id(value);
  return iree_ok_status();
}

iree_status_t loom_math_packet_phase_ratio(loom_math_evaluation_t* evaluation,
                                           loom_math_value_t smaller,
                                           loom_math_value_t larger,
                                           bool wide_exponent,
                                           loom_math_value_t* out_result) {
  const loom_type_t type = evaluation->value_type;
  const uint8_t flags = evaluation->fastmath_flags;
  const bool split = loom_math_packet_uses_split_products(evaluation);
  loom_math_value_t numerator = smaller, denominator = larger;
  loom_value_id_t numerator_exponent, denominator_exponent;
  if (wide_exponent) {
    IREE_RETURN_IF_ERROR(
        loom_math_split_binade(evaluation, &numerator, &numerator_exponent));
    IREE_RETURN_IF_ERROR(loom_math_split_binade(evaluation, &denominator,
                                                &denominator_exponent));
    // Normalization replaces both exponent fields with that of one,
    // even for exceptional coordinates. Splitting either significand
    // or the inverse divisor cannot overflow BF16.
    if (split) {
      evaluation->fastmath_flags |= LOOM_MATH_PACKET_FINITE;
    }
  }
  loom_math_value_t inverse, quotient;
  IREE_RETURN_IF_ERROR(loom_math_packet_reciprocal(
      evaluation, denominator, LOOM_MATH_PACKET_RECIPROCAL_QUOTIENT, &inverse));
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &numerator, &inverse,
      &quotient));
  evaluation->fastmath_flags = flags;
  loom_value_id_t ratio = quotient.accumulator;
  if (loom_math_packet_full_precision(evaluation) && !split) {
    loom_value_id_t negative, residual;
    LOOM_VECTOR(negf, negative, 0, denominator.accumulator, type);
    LOOM_VECTOR(fmaf, residual, flags, negative, ratio, numerator.accumulator,
                type);
    LOOM_VECTOR(fmaf, ratio, flags, residual, inverse.accumulator, ratio, type);
  }
  if (wide_exponent) {
    loom_value_id_t decrement;
    LOOM_VECTOR(subi, decrement, 0, denominator_exponent, numerator_exponent,
                loom_math_packet_i32(evaluation));
    return loom_math_packet_apply_decrement(evaluation, ratio, decrement,
                                            out_result);
  }
  *out_result = loom_math_evaluation_value_from_id(ratio);
  return iree_ok_status();
}

iree_status_t loom_math_packet_correct_magnitude(
    loom_math_evaluation_t* evaluation, loom_math_value_t x,
    loom_math_value_t correction, loom_math_value_t* out_result) {
  // The subnormal lift is only meaningful in the first binade. Keep its
  // unselected subtraction outside the proof for the bounded polynomial.
  const uint8_t flags = evaluation->fastmath_flags;
  evaluation->fastmath_flags &= ~LOOM_MATH_PACKET_FINITE;
  loom_value_id_t exponent;
  IREE_RETURN_IF_ERROR(loom_math_split_binade(evaluation, &x, &exponent));
  evaluation->fastmath_flags = flags;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_multiply_add(
      evaluation, &correction, &x, &x, &x));
  const loom_type_t integer = loom_math_packet_i32(evaluation);
  loom_value_id_t bias, decrement;
  LOOM_VECTOR(splati, bias, 127 << 23, integer);
  LOOM_VECTOR(subi, decrement, 0, bias, exponent, integer);
  return loom_math_packet_apply_decrement(evaluation, x.accumulator, decrement,
                                          out_result);
}

iree_status_t loom_math_packet_scale_down(loom_math_evaluation_t* evaluation,
                                          loom_math_value_t x,
                                          loom_math_value_t grid,
                                          loom_math_value_t* out_result) {
  const loom_type_t integer = loom_math_packet_i32(evaluation);
  loom_value_id_t bits, shift, decrement;
  LOOM_VECTOR(bitcast, bits, grid.accumulator, evaluation->value_type, integer);
  LOOM_VECTOR(splati, shift, 23, integer);
  LOOM_VECTOR(shli, decrement, 0, bits, shift, integer);
  return loom_math_packet_apply_decrement(evaluation, x.accumulator, decrement,
                                          out_result);
}

iree_status_t loom_math_packet_scale_weight(loom_math_evaluation_t* evaluation,
                                            loom_math_value_t magnitude,
                                            loom_math_value_t factor,
                                            loom_math_value_t decrement,
                                            loom_math_value_t* out_result) {
  const uint8_t flags = evaluation->fastmath_flags;
  evaluation->fastmath_flags &= ~LOOM_MATH_PACKET_FINITE;
  loom_value_id_t exponent;
  IREE_RETURN_IF_ERROR(
      loom_math_split_binade(evaluation, &magnitude, &exponent));
  evaluation->fastmath_flags = flags;
  loom_math_value_t product;
  IREE_RETURN_IF_ERROR(loom_math_evaluation_build_binary(
      evaluation, LOOM_MATH_EVALUATION_BINARY_MULF, &magnitude, &factor,
      &product));
  // k can exceed 255. Saturate well below the last representable
  // subnormal before combining the two exponents in signed arithmetic.
  const loom_type_t integer = loom_math_packet_i32(evaluation);
  loom_value_id_t bits, extent, limit, bias, shift;
  LOOM_VECTOR(bitcast, bits, decrement.accumulator, evaluation->value_type,
              integer);
  LOOM_VECTOR(splati, extent, 32 << 23, integer);
  LOOM_VECTOR(addi, limit, 0, exponent, extent, integer);
  LOOM_VECTOR(minui, bits, bits, limit, integer);
  LOOM_VECTOR(splati, bias, 127 << 23, integer);
  LOOM_VECTOR(subi, shift, 0, bias, exponent, integer);
  LOOM_VECTOR(addi, shift, 0, shift, bits, integer);
  return loom_math_packet_apply_decrement(evaluation, product.accumulator,
                                          shift, out_result);
}

iree_status_t loom_math_packet_half_magnitude(
    loom_math_evaluation_t* evaluation, loom_math_value_t x,
    loom_value_id_t round_down, loom_math_value_t* out_result) {
  const loom_type_t integer = loom_math_packet_i32(evaluation);
  loom_value_id_t bits, one, ceiling, rounded, unit, lowered, result;
  LOOM_VECTOR(bitcast, bits, x.accumulator, evaluation->value_type, integer);
  LOOM_VECTOR(splati, one, 1, integer);
  LOOM_VECTOR(addi, ceiling, 0, bits, one, integer);
  LOOM_VECTOR(select, rounded, round_down, bits, ceiling, integer);
  LOOM_VECTOR(shrui, rounded, rounded, one, integer);
  // b-2^23 >= b/2 once b >= 2^24. Above the first normal binade
  // decrementing the exponent gives the exact half.
  LOOM_VECTOR(splati, unit, 1 << 23, integer);
  LOOM_VECTOR(subi, lowered, 0, bits, unit, integer);
  LOOM_VECTOR(maxsi, bits, rounded, lowered, integer);
  LOOM_VECTOR(bitcast, result, bits, integer, evaluation->value_type);
  *out_result = loom_math_evaluation_value_from_id(result);
  return iree_ok_status();
}
