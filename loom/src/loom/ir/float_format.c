// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ir/float_format.h"

#include "iree/base/internal/math.h"
#include "iree/math/float_bits.h"

// Floating type ordinals are in increasing order of maximum finite magnitude.
const loom_float_format_t* loom_float_format(loom_scalar_type_t scalar_type) {
  static const loom_float_format_t formats[] = {
      /*f8E4M3=*/{4, -6, 0x1.Cp8},
      /*f8E5M2=*/{3, -14, 0x1.Cp15},
      /*f16=*/{11, -14, 0x1.FFCp15},
      /*bf16=*/{8, -126, 0x1.FEp127},
      /*f32=*/{24, -126, 0x1.FFFFFEp127},
      /*f64=*/{53, -1022, 0x1.FFFFFFFFFFFFFp1023},
  };
  static_assert(IREE_ARRAYSIZE(formats) ==
                    LOOM_SCALAR_TYPE_F64 - LOOM_SCALAR_TYPE_F8E4M3 + 1,
                "each floating type needs a format");
  return &formats[scalar_type - LOOM_SCALAR_TYPE_F8E4M3];
}

double loom_float_format_decode(loom_scalar_type_t type, uint64_t bits) {
  switch (type) {
    case LOOM_SCALAR_TYPE_F8E4M3:
      return iree_math_f8e4m3fn_to_f64((uint8_t)bits);
    case LOOM_SCALAR_TYPE_F8E5M2:
      return iree_math_f8e5m2_to_f64((uint8_t)bits);
    case LOOM_SCALAR_TYPE_F16:
      return iree_math_f16_to_f64((uint16_t)bits);
    case LOOM_SCALAR_TYPE_BF16:
      return iree_math_bf16_to_f64((uint16_t)bits);
    case LOOM_SCALAR_TYPE_F32:
      return iree_math_make_f64_from_f32_bits((uint32_t)bits);
    case LOOM_SCALAR_TYPE_F64:
      return iree_math_f64_from_bits(bits);
    default:
      IREE_ASSERT_UNREACHABLE("expected a floating scalar");
      IREE_BUILTIN_UNREACHABLE();
  }
}

// Nonnegative encodings count consecutive representable values beginning at
// zero. Split the exact dyadic magnitude (significand * 2^exponent) into a
// count of destination steps and a remainder. The remainder distinguishes a
// threshold between two steps even for an integer too wide for binary64.
static int64_t loom_float_floor_magnitude(const loom_float_format_t* format,
                                          uint64_t significand, int exponent,
                                          int64_t max_finite, bool* inexact) {
  if (!significand) {
    return 0;
  }
  const int top = 63 - (int)iree_math_count_leading_zeros_u64(significand);
  const int binade = iree_max(top + exponent, format->minimum_normal_exponent);
  const int fraction_bits = format->precision - 1;
  const int discard = binade - fraction_bits - exponent;
  uint64_t steps = 0;
  if (discard <= 0) {
    steps = significand << -discard;
  } else if (discard < 64) {
    steps = significand >> discard;
    *inexact = (steps << discard) != significand;
  } else {
    *inexact = true;
  }
  steps += (uint64_t)(binade - format->minimum_normal_exponent)
           << fraction_bits;
  if (steps > (uint64_t)max_finite) {
    *inexact = true;
    return max_finite;
  }
  return (int64_t)steps;
}

bool loom_float_predicate_literal_bound(loom_scalar_type_t type,
                                        loom_predicate_kind_t relation,
                                        loom_predicate_arg_tag_t tag,
                                        int64_t payload, uint64_t* out_bits) {
  const loom_float_format_t* format = loom_float_format(type);
  const uint64_t sign = UINT64_C(1) << (loom_scalar_type_bitwidth(type) - 1);
  const bool has_infinity = type != LOOM_SCALAR_TYPE_F8E4M3;
  const int64_t maximum =
      (int64_t)(sign -
                (has_infinity ? UINT64_C(1) << (format->precision - 1) : 2));
  const uint64_t magnitude = (uint64_t)payload & INT64_MAX;
  bool inexact = false;
  int64_t floor_magnitude;
  if (tag == LOOM_PRED_ARG_F64 && magnitude >= IREE_MATH_F64_INFINITY) {
    if (magnitude != IREE_MATH_F64_INFINITY) {
      return false;
    }
    // A finite-only format has a virtual step beyond either endpoint.
    floor_magnitude = maximum + !has_infinity;
  } else {
    uint64_t significand = payload < 0 ? -(uint64_t)payload : (uint64_t)payload;
    int exponent = 0;
    if (tag == LOOM_PRED_ARG_F64) {
      const int biased = (int)(magnitude >> 52);
      significand = magnitude & (IREE_MATH_F64_MIN_NORMAL - 1);
      if (biased) {
        significand |= IREE_MATH_F64_MIN_NORMAL;
      }
      exponent = iree_max(biased, 1) - 1075;
    }
    floor_magnitude = loom_float_floor_magnitude(
        format, significand, exponent, maximum - has_infinity, &inexact);
  }
  // Signed ranks merge the two zero encodings and increase by exactly one
  // between adjacent numbers, including the transitions to either infinity.
  const int64_t floor_rank =
      payload < 0 ? -floor_magnitude - inexact : floor_magnitude;
  const int64_t ceil_rank = floor_rank + inexact;
  int64_t bound = 0;
  switch (relation) {
    case LOOM_PREDICATE_LT:
      bound = ceil_rank - 1;
      break;
    case LOOM_PREDICATE_LE:
      bound = floor_rank;
      break;
    case LOOM_PREDICATE_GT:
      bound = floor_rank + 1;
      break;
    case LOOM_PREDICATE_GE:
      bound = ceil_rank;
      break;
    default:  // EQ or NE: find the encoding equal to the literal, if any.
      if (inexact) {
        return false;
      }
      bound = floor_rank;
      break;
  }
  const bool lower =
      relation == LOOM_PREDICATE_GE || relation == LOOM_PREDICATE_GT;
  if (bound > maximum) {
    if (lower || relation == LOOM_PREDICATE_EQ ||
        relation == LOOM_PREDICATE_NE) {
      return false;
    }
    bound = maximum;
  } else if (bound < -maximum) {
    if (!lower) {
      return false;
    }
    bound = -maximum;
  }
  // A closed zero endpoint includes both signs.
  const bool negative = bound < 0 || (bound == 0 && lower);
  const uint64_t bits =
      (negative ? sign : 0) | (uint64_t)(bound < 0 ? -bound : bound);
  *out_bits = bits;
  return true;
}
