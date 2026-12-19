// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Bounded F32 arithmetic inside fixed-width callable math recipes.

#ifndef LOOM_TRANSFORMS_MATH_PACKET_ARITHMETIC_H_
#define LOOM_TRANSFORMS_MATH_PACKET_ARITHMETIC_H_

#include "loom/transforms/math/evaluation.h"

#ifdef __cplusplus
extern "C" {
#endif

static inline bool loom_math_is_callable_packet(
    const loom_math_evaluation_t* evaluation) {
  return evaluation->descriptor.kind ==
         LOOM_TARGET_MATH_EVALUATION_CALLABLE_PACKET;
}

static inline bool loom_math_packet_uses_split_products(
    const loom_math_evaluation_t* evaluation) {
  return loom_math_is_callable_packet(evaluation) &&
         evaluation->descriptor.product_element_type == LOOM_SCALAR_TYPE_BF16;
}

// The private body works in F32 even when every caller rounds back to a
// narrow format. Its source type records the required result precision.
static inline bool loom_math_is_narrow_packet(
    const loom_math_evaluation_t* evaluation) {
  return loom_math_is_callable_packet(evaluation) &&
         loom_type_element_type(evaluation->source_result_type) !=
             LOOM_SCALAR_TYPE_F32;
}

// Packet bodies start without source permissions. Set these flags only where
// the recipe bounds both the F32 factors and their BF16 approximations.
#define LOOM_MATH_PACKET_FINITE \
  (LOOM_TARGET_MATH_FASTMATH_FLAG_NNAN | LOOM_TARGET_MATH_FASTMATH_FLAG_NINF)

// Compares signed encodings. For magnitudes these keys order subnormals
// exactly and place NaNs above infinity. Compared to zero they retain -0.
iree_status_t loom_math_packet_compare_encodings(
    loom_math_evaluation_t* evaluation, uint8_t predicate,
    loom_math_evaluation_value_t lhs, loom_math_evaluation_value_t rhs,
    loom_value_id_t* out_condition);

// Multiplies bounded F32 operands with two or three BF16 components.
iree_status_t loom_math_packet_split_product(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t lhs,
    loom_math_evaluation_value_t rhs, loom_math_evaluation_value_t* out_result);

// Reduces x by k*(high+low). The integer k fits in one BF16, and k*high
// is exact in F32. Split the high subtraction to retain the low bits of x.
iree_status_t loom_math_packet_reduce_multiple(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t x,
    loom_math_evaluation_value_t k, float high, float low,
    loom_math_evaluation_value_t* out_residual);

typedef enum loom_math_packet_reciprocal_mode_e {
  // Both the divisor and its reciprocal stay in the normal range.
  LOOM_MATH_PACKET_RECIPROCAL_NORMAL,
  // The consumer can neglect a reciprocal below the normal range.
  LOOM_MATH_PACKET_RECIPROCAL_ZERO_TAIL,
  // One fewer step when the caller refines the quotient directly.
  LOOM_MATH_PACKET_RECIPROCAL_QUOTIENT,
} loom_math_packet_reciprocal_mode_t;

iree_status_t loom_math_packet_reciprocal(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t input,
    loom_math_packet_reciprocal_mode_t mode,
    loom_math_evaluation_value_t* out_result);

// Square root on [0, 3/2]. Nonzero arguments are normal.
iree_status_t loom_math_packet_sqrt(loom_math_evaluation_t* evaluation,
                                    loom_math_evaluation_value_t input,
                                    loom_math_evaluation_value_t* out_result);

// Returns the ratio of ordered nonnegative magnitudes. The caller owns
// diagonals, the origin, and non-finite inputs.
iree_status_t loom_math_packet_phase_ratio(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t smaller,
    loom_math_evaluation_value_t larger, bool wide_exponent,
    loom_math_evaluation_value_t* out_result);

// Computes x + correction*x in x's binade, including gradual underflow.
iree_status_t loom_math_packet_correct_magnitude(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t x,
    loom_math_evaluation_value_t correction,
    loom_math_evaluation_value_t* out_result);

// Rounds x*2^-k including subnormals. The positive scale k is encoded
// in the low bits of the grid value 0x1.8p23 + k.
iree_status_t loom_math_packet_scale_down(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t x,
    loom_math_evaluation_value_t grid,
    loom_math_evaluation_value_t* out_result);

// Multiplies a magnitude by a bounded normal factor and applies 2^-k.
// The unsigned decrement holds k in the F32 exponent field position.
iree_status_t loom_math_packet_scale_weight(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t magnitude,
    loom_math_evaluation_value_t factor, loom_math_evaluation_value_t decrement,
    loom_math_evaluation_value_t* out_result);

// Rounds half a magnitude. On the subnormal grid, |round_down| chooses
// which way to break ties.
iree_status_t loom_math_packet_half_magnitude(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t x,
    loom_value_id_t round_down, loom_math_evaluation_value_t* out_result);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_MATH_PACKET_ARITHMETIC_H_
