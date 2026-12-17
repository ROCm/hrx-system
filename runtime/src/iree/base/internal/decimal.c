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

//===----------------------------------------------------------------------===//
// Decimal to binary
//===----------------------------------------------------------------------===//

// A nonzero decimal magnitude with leading decimal exponent h has the form
// (prefix + tail) * 10^(h - prefix_length + 1), with 0 <= tail < 1.
typedef struct iree_decimal_digits_t {
  // First 19 significant digits or the entire significand if shorter.
  uint64_t prefix;
  // Decimal power of the leading significant digit.
  int64_t exponent;
  // Number of digits in |prefix|, excluding leading zeros.
  int prefix_length;
  // Whether there are nonzero digits beyond |prefix|.
  bool has_tail;
  // First nonzero digit in the borrowed spelling.
  const char* first;
  // One past the prefix or, if present, the last nonzero tail digit.
  const char* end;
} iree_decimal_digits_t;

static bool iree_decimal_is_digit(char c) { return c >= '0' && c <= '9'; }

// Accumulates the integral and fractional digits into a single prefix.
static inline const char* iree_decimal_read_digits(
    const char* cursor, const char* end, iree_decimal_digits_t* digits) {
  if (!digits) {
    while (cursor != end && iree_decimal_is_digit(*cursor)) {
      ++cursor;
    }
    return cursor;
  }
  if (!digits->prefix) {
    while (cursor != end && *cursor == '0') {
      ++cursor;
    }
    digits->first = cursor;
  }
  const char* start = cursor;
  const int remaining = 19 - digits->prefix_length;
  const char* limit = end - cursor > remaining ? cursor + remaining : end;
  while (cursor != limit && iree_decimal_is_digit(*cursor)) {
    digits->prefix = digits->prefix * 10 + (uint32_t)(*cursor++ - '0');
  }
  if (cursor != start) {
    digits->prefix_length += (int)(cursor - start);
    digits->end = cursor;
  }
  while (cursor != end && iree_decimal_is_digit(*cursor)) {
    if (*cursor++ != '0') {
      digits->has_tail = true;
      digits->end = cursor;
    }
  }
  return cursor;
}

// Cancel opposing powers before clamping. The decimal point displacement
// can be as large as the input. The explicit exponent can be larger still.
static int iree_decimal_add_exponent(int64_t leading, uint64_t exponent,
                                     bool negative) {
  const bool fractional = leading < 0;
  const uint64_t displacement = (uint64_t)(fractional ? -leading : leading);
  if (fractional == negative) {
    exponent = iree_min(exponent, 325) + iree_min(displacement, 325);
  } else if (exponent >= displacement) {
    exponent -= displacement;
  } else {
    exponent = displacement - exponent;
    negative = fractional;
  }
  const int magnitude = (int)iree_min(exponent, 325);
  return negative ? -magnitude : magnitude;
}

// Specialize the shared grammar at its two call sites so that finding a
// JSON number prefix (digits == NULL) only scans for the ends of digit runs.
static IREE_ATTRIBUTE_ALWAYS_INLINE bool iree_decimal_scan(
    const char* data, iree_host_size_t length, iree_decimal_syntax_t syntax,
    iree_decimal_digits_t* digits, iree_host_size_t* out_length) {
  if (!length || !data) {
    *out_length = 0;
    return false;
  }
  const char* const end = data + length;
  const bool json = syntax == IREE_DECIMAL_SYNTAX_JSON;
  const char* start = data;
  if (*start == '-' || (!json && *start == '+')) {
    ++start;
  }

  // A JSON integer starting with zero consists of that one digit.
  const char* point = json && start != end && *start == '0'
                          ? start + 1
                          : iree_decimal_read_digits(start, end, digits);
  const char* cursor = point;
  const bool has_fraction = point != end && *point == '.';
  if (point == start && (json || !has_fraction)) {
    *out_length = (iree_host_size_t)(cursor - data);
    return false;
  }
  if (has_fraction) {
    cursor = iree_decimal_read_digits(point + 1, end, digits);
    if (cursor == point + 1 && (json || point == start)) {
      *out_length = (iree_host_size_t)(cursor - data);
      return false;
    }
  }

  // Before the point the units place has exponent zero. After it the
  // intervening '.' accounts for the extra byte.
  if (digits && digits->prefix) {
    digits->exponent = (point - digits->first) - (digits->first < point);
  }
  if (cursor != end && (*cursor == 'e' || *cursor == 'E')) {
    ++cursor;
    bool negative = false;
    if (cursor != end && (*cursor == '-' || *cursor == '+')) {
      negative = *cursor++ == '-';
    }
    if (cursor == end || !iree_decimal_is_digit(*cursor)) {
      *out_length = (iree_host_size_t)(cursor - data);
      return false;
    }
    // An exponent overflowing uint64_t exceeds any digit displacement in
    // this span. Saturate its magnitude but still validate every byte.
    uint64_t exponent = 0;
    do {
      if (digits) {
        const uint32_t digit = (uint32_t)(*cursor - '0');
        exponent = exponent <= (UINT64_MAX - digit) / 10 ? exponent * 10 + digit
                                                         : UINT64_MAX;
      }
      ++cursor;
    } while (cursor != end && iree_decimal_is_digit(*cursor));
    if (digits) {
      digits->exponent =
          iree_decimal_add_exponent(digits->exponent, exponent, negative);
    }
  }
  *out_length = (iree_host_size_t)(cursor - data);
  return true;
}

bool iree_decimal_scan_json(const char* data, iree_host_size_t length,
                            iree_host_size_t* out_length) {
  return iree_decimal_scan(data, length, IREE_DECIMAL_SYNTAX_JSON,
                           /*digits=*/NULL, out_length);
}

// Compare the original spelling with a binary midpoint in decimal. Equal
// leading exponents align the most significant digits. Pad the shorter
// coefficient with zeros. After the last midpoint limb, the borrowed range
// alone tells us if there are any remaining nonzero digits.
static IREE_ATTRIBUTE_NOINLINE int iree_decimal_compare_midpoint(
    const iree_decimal_digits_t* digits, uint64_t significand,
    int binary_exponent) {
  iree_decimal_coefficient_t midpoint;
  const int scale =
      iree_decimal_expand_binary(significand, binary_exponent, &midpoint);
  const int digit_count = iree_decimal_digit_count(&midpoint);
  const int midpoint_exponent = digit_count - scale - 1;
  if (digits->exponent != midpoint_exponent) {
    return digits->exponent < midpoint_exponent ? -1 : 1;
  }

  // Only the bounded prefix can end in zeros. A retained tail always
  // ends with a nonzero digit.
  const char* end = digits->end;
  while (end[-1] == '0' || end[-1] == '.') {
    --end;
  }
  const char* cursor = digits->first;
  int width =
      digit_count - (midpoint.limb_count - 1) * IREE_DECIMAL_LIMB_DIGITS;
  for (int i = midpoint.limb_count - 1; i >= 0; --i) {
    uint32_t limb = 0;
    for (int j = 0; j < width; ++j) {
      limb *= 10;
      if (cursor < end) {
        if (*cursor == '.') {
          ++cursor;
        }
        limb += (uint32_t)(*cursor++ - '0');
      }
    }
    if (limb != midpoint.limbs[i]) {
      return limb < midpoint.limbs[i] ? -1 : 1;
    }
    width = IREE_DECIMAL_LIMB_DIGITS;
  }
  return cursor < end ? 1 : 0;
}

// A normalized lower bound on 10^k. Choose e so that 2^(e-1) <= 10^k < 2^e,
// then store floor(10^k * 2^(64-e)). Both constants are defined by integer
// arithmetic, even for negative k.
typedef struct iree_decimal_power_t {
  // The fraction in [1/2, 1), scaled by 2^64 and rounded down.
  uint64_t fraction;
  // Binary exponent e applied to the unscaled fraction.
  int exponent;
} iree_decimal_power_t;

// Powers for k = -1, -2, ..., -31.
static const iree_decimal_power_t iree_decimal_negative_powers[] = {
    {UINT64_C(0xCCCCCCCCCCCCCCCC), -3},   {UINT64_C(0xA3D70A3D70A3D70A), -6},
    {UINT64_C(0x83126E978D4FDF3B), -9},   {UINT64_C(0xD1B71758E219652B), -13},
    {UINT64_C(0xA7C5AC471B478423), -16},  {UINT64_C(0x8637BD05AF6C69B5), -19},
    {UINT64_C(0xD6BF94D5E57A42BC), -23},  {UINT64_C(0xABCC77118461CEFC), -26},
    {UINT64_C(0x89705F4136B4A597), -29},  {UINT64_C(0xDBE6FECEBDEDD5BE), -33},
    {UINT64_C(0xAFEBFF0BCB24AAFE), -36},  {UINT64_C(0x8CBCCC096F5088CB), -39},
    {UINT64_C(0xE12E13424BB40E13), -43},  {UINT64_C(0xB424DC35095CD80F), -46},
    {UINT64_C(0x901D7CF73AB0ACD9), -49},  {UINT64_C(0xE69594BEC44DE15B), -53},
    {UINT64_C(0xB877AA3236A4B449), -56},  {UINT64_C(0x9392EE8E921D5D07), -59},
    {UINT64_C(0xEC1E4A7DB69561A5), -63},  {UINT64_C(0xBCE5086492111AEA), -66},
    {UINT64_C(0x971DA05074DA7BEE), -69},  {UINT64_C(0xF1C90080BAF72CB1), -73},
    {UINT64_C(0xC16D9A0095928A27), -76},  {UINT64_C(0x9ABE14CD44753B52), -79},
    {UINT64_C(0xF79687AED3EEC551), -83},  {UINT64_C(0xC612062576589DDA), -86},
    {UINT64_C(0x9E74D1B791E07E48), -89},  {UINT64_C(0xFD87B5F28300CA0D), -93},
    {UINT64_C(0xCAD2F7F5359A3B3E), -96},  {UINT64_C(0xA2425FF75E14FC31), -99},
    {UINT64_C(0x81CEB32C4B43FCF4), -102},
};

// Powers for k = -320, -288, ..., 320.
static const iree_decimal_power_t iree_decimal_coarse_powers[] = {
    {UINT64_C(0xFD00B897478238D0), -1063}, {UINT64_C(0x9BECCE62836AC577), -956},
    {UINT64_C(0xC0314325637A1939), -850},  {UINT64_C(0xECE53CEC4A314EBD), -744},
    {UINT64_C(0x91FF83775423CC06), -637},  {UINT64_C(0xB3F4E093DB73A093), -531},
    {UINT64_C(0xDDD0467C64BCE4A0), -425},  {UINT64_C(0x88B402F7FD75539B), -318},
    {UINT64_C(0xA87FEA27A539E9A5), -212},  {UINT64_C(0xCFB11EAD453994BA), -106},
    {UINT64_C(0x8000000000000000), 1},     {UINT64_C(0x9DC5ADA82B70B59D), 107},
    {UINT64_C(0xC2781F49FFCFA6D5), 213},   {UINT64_C(0xEFB3AB16C59B14A2), 319},
    {UINT64_C(0x93BA47C980E98CDF), 426},   {UINT64_C(0xB616A12B7FE617AA), 532},
    {UINT64_C(0xE070F78D3927556A), 638},   {UINT64_C(0x8A5296FFE33CC92F), 745},
    {UINT64_C(0xAA7EEBFB9DF9DE8D), 851},   {UINT64_C(0xD226FC195C6A2F8C), 957},
    {UINT64_C(0x81842F29F2CCE375), 1064},
};

typedef struct iree_decimal_bound_t {
  // Lower bound on the magnitude, in units of 2^exponent.
  uint64_t significand;
  // Binary power of one unit in the integer significand.
  int exponent;
  // Zero if exact, otherwise a strict upper bound on the error in units.
  uint32_t error;
} iree_decimal_bound_t;

// Multiplication by a fraction less than one contracts the existing error.
// Rounding the factor down costs less than one unit because the significand
// is less than 2^64. Discarding the low half of the product costs <1 more.
static void iree_decimal_scale(iree_decimal_power_t power,
                               iree_decimal_bound_t* bound) {
  uint64_t low;
  iree_math_mul_u64_to_u128(bound->significand, power.fraction,
                            &bound->significand, &low);
  bound->exponent += power.exponent;
  bound->error += 2;
}

static uint64_t iree_decimal_round(const iree_decimal_digits_t* digits,
                                   iree_decimal_format_t format,
                                   uint64_t infinity) {
  const bool narrow = format == IREE_DECIMAL_BINARY32;
  if (digits->exponent > (narrow ? 38 : 308)) {
    return infinity;
  }
  if (digits->exponent < (narrow ? -46 : -324)) {
    return 0;
  }
  const int fraction_bits = narrow ? 23 : 52;
  const int bias = narrow ? 127 : 1023;

  // A nonzero tail means the prefix is at least 10^18, so at most 4 bits
  // of normalization and less than 16 units of initial error are possible.
  const int shift = iree_math_count_leading_zeros_u64(digits->prefix);
  iree_decimal_bound_t bound = {
      .significand = digits->prefix << shift,
      .exponent = -shift,
      .error = digits->has_tail ? UINT32_C(1) << shift : 0,
  };

  // The scale is in [-342, 308]. Split it as 32 * coarse - remainder.
  // A common short fraction needs just one multiplication.
  const int power = (int)digits->exponent - digits->prefix_length + 1;
  const int remainder = (uint32_t)(-power) % 32;
  const int coarse = (power + remainder) / 32;
  if (remainder != 0) {
    iree_decimal_scale(iree_decimal_negative_powers[remainder - 1], &bound);
  }
  if (coarse != 0) {
    iree_decimal_scale(iree_decimal_coarse_powers[coarse + 10], &bound);
  }

  // Each fraction is at least 1/2. After at most two products we retain at
  // least 62 bits, with error <20 units. Even for binary64, adjacent floats
  // are at least 2^9 units apart. Spacing never decreases as we move up to
  // the next power of two. Only the midpoint above the truncated result can
  // separate our lower bound from the correctly rounded answer.
  const int leading = bound.exponent + 63 -
                      iree_math_count_leading_zeros_u64(bound.significand);
  if (leading > bias) {
    return infinity;
  }
  const int exponent = iree_max(leading, 1 - bias);
  const int unit_exponent = exponent - fraction_bits;
  const int discarded = unit_exponent - bound.exponent;
  // Even before truncation the scaled magnitude is strictly less than 2^64.
  if (discarded > 64) {
    return 0;
  }
  const uint64_t half = UINT64_C(1) << (discarded - 1);
  const uint64_t truncated = (bound.significand >> (discarded - 1)) >> 1;
  const uint64_t residue = bound.significand & (half | (half - 1));
  int comparison = (residue > half) - (residue < half);
  // For a residue above half the unsigned distance wraps to at least
  // 2^63, always outside the interval. Use one comparison either way.
  if (IREE_UNLIKELY(half - residue < bound.error)) {
    comparison = iree_decimal_compare_midpoint(digits, 2 * truncated + 1,
                                               unit_exponent - 1);
  }
  const bool round_up = comparison > 0 || (comparison == 0 && (truncated & 1));
  // The implicit leading bit contributes one to the exponent field. Addition
  // also carries correctly from subnormal to normal and from finite to
  // infinity.
  return ((uint64_t)(exponent + bias - 1) << fraction_bits) + truncated +
         round_up;
}

iree_decimal_result_t iree_decimal_parse(const char* data,
                                         iree_host_size_t length,
                                         iree_decimal_syntax_t syntax,
                                         iree_decimal_format_t format,
                                         uint64_t* out_bits) {
  iree_decimal_digits_t digits = {0};
  iree_host_size_t consumed = 0;
  if (!iree_decimal_scan(data, length, syntax, &digits, &consumed) ||
      consumed != length) {
    return IREE_DECIMAL_INVALID;
  }
  const bool negative = *data == '-';
  const bool narrow = format == IREE_DECIMAL_BINARY32;
  const uint64_t sign = (uint64_t)negative << (narrow ? 31 : 63);
  if (digits.prefix == 0) {
    *out_bits = sign;
    return IREE_DECIMAL_OK;
  }
  const uint64_t infinity =
      narrow ? UINT64_C(0x7F800000) : UINT64_C(0x7FF0000000000000);
  const uint64_t magnitude = iree_decimal_round(&digits, format, infinity);
  *out_bits = sign | magnitude;
  if (!magnitude) {
    return IREE_DECIMAL_UNDERFLOW;
  }
  if (magnitude == infinity) {
    return IREE_DECIMAL_OVERFLOW;
  }
  return IREE_DECIMAL_OK;
}
