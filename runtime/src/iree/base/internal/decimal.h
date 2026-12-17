// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_BASE_INTERNAL_DECIMAL_H_
#define IREE_BASE_INTERNAL_DECIMAL_H_

#include <stdbool.h>
#include <stdint.h>

#include "iree/base/config.h"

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

// Syntax for a complete decimal spelling, without surrounding whitespace.
// JSON requires an integer part without leading zeros and digits after a
// decimal point. Only C permits a leading plus sign.
typedef enum iree_decimal_syntax_e {
  IREE_DECIMAL_SYNTAX_C,
  IREE_DECIMAL_SYNTAX_JSON,
} iree_decimal_syntax_t;

typedef enum iree_decimal_format_e {
  IREE_DECIMAL_BINARY32,
  IREE_DECIMAL_BINARY64,
} iree_decimal_format_t;

typedef enum iree_decimal_result_e {
  IREE_DECIMAL_INVALID,
  IREE_DECIMAL_OK,
  IREE_DECIMAL_UNDERFLOW,
  IREE_DECIMAL_OVERFLOW,
} iree_decimal_result_t;

// Scans a JSON number prefix without converting it. On success |out_length|
// delimits the prefix. On failure it identifies the first missing digit.
bool iree_decimal_scan_json(const char* data, iree_host_size_t length,
                            iree_host_size_t* out_length);

// Rounds a complete decimal directly to |format|, nearest with ties to even.
// Only INVALID leaves |out_bits| untouched. UNDERFLOW indicates a nonzero
// magnitude rounded to zero and OVERFLOW indicates infinity. The sign is
// preserved in all cases. Binary32 results occupy the low 32 bits.
iree_decimal_result_t iree_decimal_parse(const char* data,
                                         iree_host_size_t length,
                                         iree_decimal_syntax_t syntax,
                                         iree_decimal_format_t format,
                                         uint64_t* out_bits);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_BASE_INTERNAL_DECIMAL_H_
