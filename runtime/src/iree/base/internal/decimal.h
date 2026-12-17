// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_BASE_INTERNAL_DECIMAL_H_
#define IREE_BASE_INTERNAL_DECIMAL_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// The exact decimal coefficient of a finite binary64 value or a midpoint
// between consecutive values. The largest fractional coefficient is bounded by
// (2^54 - 1) * 5^1075, which has 768 digits. Integers need at most 309.
#define IREE_DECIMAL_LIMB_BASE UINT32_C(1000000000)
#define IREE_DECIMAL_LIMB_DIGITS 9
#define IREE_DECIMAL_MAX_LIMBS 86

typedef struct iree_decimal_coefficient_t {
  // Little-endian base-10^9 limbs.
  uint32_t limbs[IREE_DECIMAL_MAX_LIMBS];
  // Number of populated limbs, including one for zero.
  int limb_count;
} iree_decimal_coefficient_t;

// Expands a positive binary32 or binary64 value or rounding midpoint.
// Returns the scale such that |significand| * 2^|binary_exponent| equals
// |out_coefficient| * 10^-scale.
int iree_decimal_expand_binary(uint64_t significand, int binary_exponent,
                               iree_decimal_coefficient_t* out_coefficient);

// Returns the number of decimal digits in |coefficient|.
int iree_decimal_digit_count(const iree_decimal_coefficient_t* coefficient);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_BASE_INTERNAL_DECIMAL_H_
