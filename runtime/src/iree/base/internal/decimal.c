// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/internal/decimal.h"

#include "iree/base/assert.h"
#include "iree/base/internal/math.h"

// Multiplies by less than the limb base, so the final carry fits in one limb.
static void iree_decimal_multiply(iree_decimal_coefficient_t* coefficient,
                                  uint32_t multiplier) {
  uint64_t carry = 0;
  for (int i = 0; i < coefficient->limb_count; ++i) {
    const uint64_t product =
        (uint64_t)coefficient->limbs[i] * multiplier + carry;
    coefficient->limbs[i] = (uint32_t)(product % IREE_DECIMAL_LIMB_BASE);
    carry = product / IREE_DECIMAL_LIMB_BASE;
  }
  if (carry != 0) {
    IREE_ASSERT_LT(coefficient->limb_count, IREE_DECIMAL_MAX_LIMBS);
    coefficient->limbs[coefficient->limb_count++] = (uint32_t)carry;
  }
}

int iree_decimal_expand_binary(uint64_t significand, int binary_exponent,
                               iree_decimal_coefficient_t* out_coefficient) {
  // Cancel powers of two before expanding a fractional value.
  const int trailing_zeros = iree_math_count_trailing_zeros_u64(significand);
  significand >>= trailing_zeros;
  binary_exponent += trailing_zeros;

  out_coefficient->limb_count = 0;
  do {
    out_coefficient->limbs[out_coefficient->limb_count++] =
        (uint32_t)(significand % IREE_DECIMAL_LIMB_BASE);
    significand /= IREE_DECIMAL_LIMB_BASE;
  } while (significand != 0);

  // 2^29 and 5^12 are the largest powers below the limb base.
  if (binary_exponent >= 0) {
    while (binary_exponent > 0) {
      const int shift = iree_min(binary_exponent, 29);
      iree_decimal_multiply(out_coefficient, UINT32_C(1) << shift);
      binary_exponent -= shift;
    }
    return 0;
  }

  // 2^-k = 5^k * 10^-k.
  static const uint32_t powers_of_five[] = {
      1,     5,      25,      125,     625,      3125,     15625,
      78125, 390625, 1953125, 9765625, 48828125, 244140625};
  const int scale = -binary_exponent;
  int remaining = scale;
  while (remaining > 0) {
    const int power = iree_min(remaining, 12);
    iree_decimal_multiply(out_coefficient, powers_of_five[power]);
    remaining -= power;
  }
  return scale;
}

int iree_decimal_digit_count(const iree_decimal_coefficient_t* coefficient) {
  const int last = coefficient->limb_count - 1;
  uint32_t leading_limb = coefficient->limbs[last];
  int count = last * IREE_DECIMAL_LIMB_DIGITS + 1;
  while (leading_limb >= 10) {
    leading_limb /= 10;
    ++count;
  }
  return count;
}
