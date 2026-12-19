// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Fuzz target for Unicode utilities: UTF-8 decoding/validation, category
// classification, and case mapping. Includes invariant assertions
// that crash on consistency violations.
//
// See https://iree.dev/developers/debugging/fuzzing/ for build and run info.

#include <stddef.h>
#include <stdint.h>

#include "iree/base/internal/unicode.h"

// Invariant assertion that crashes on failure.
// We use __builtin_trap() to get a clean crash for the fuzzer to detect.
#define FUZZ_ASSERT(condition) \
  do {                         \
    if (!(condition)) {        \
      __builtin_trap();        \
    }                          \
  } while (0)

// Check one interval against point lookups, with at most 256 scalars per
// input. Include boundaries and the hole in the scalar domain.
static void CheckCategoryInterval(uint32_t key) {
  const uint32_t first = (key >> 8) % (IREE_UNICODE_MAX_CODEPOINT + 1);
  const uint32_t last = first + (key & 0xFF);
  uint32_t expected = 0;
  for (uint32_t c = first; c <= last; ++c) {
    if (c >= 0x80 && c <= IREE_UNICODE_MAX_CODEPOINT &&
        (c < 0xD800 || c > 0xDFFF)) {
      expected |= iree_unicode_category(c);
    }
  }
  expected &= ~IREE_UNICODE_CATEGORY_MARK_NONSPACING;
  FUZZ_ASSERT(iree_unicode_non_ascii_categories(first, last) == expected);
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  iree_string_view_t input =
      iree_make_string_view(reinterpret_cast<const char*>(data), size);

  // Normalization needs the exact end of the run, even on malformed input.
  size_t ascii_size = 0;
  while (ascii_size < size && data[ascii_size] < 0x80) {
    ++ascii_size;
  }
  FUZZ_ASSERT(iree_unicode_ascii_prefix_length(input.data, size) == ascii_size);
  if (size >= 2) {
    uint8_t a = data[size - 2] & 0x7F;
    uint8_t b = data[size - 1] & 0x7F;
    uint8_t first = iree_min(a, b);
    uint8_t last = iree_max(a, b);
    size_t end = 0;
    while (end < size && data[end] >= first && data[end] <= last) {
      ++end;
    }
    FUZZ_ASSERT(iree_unicode_ascii_range_prefix_length(input.data, size, first,
                                                       last) == end);
  }

  // Test UTF-8 validation and counting.
  const bool valid_utf8 = iree_unicode_utf8_validate(input);
  (void)iree_unicode_utf8_codepoint_count(input);

  // Test incomplete tail detection.
  (void)iree_unicode_utf8_incomplete_tail_length(input.data, input.size);

  // Decode all codepoints and test classification/transformation functions.
  bool roundtrips = true;
  iree_host_size_t position = 0;
  while (position < input.size) {
    const iree_host_size_t start_position = position;
    uint32_t codepoint = iree_unicode_utf8_decode(input, &position);

    // Category classification.
    (void)iree_unicode_category(codepoint);
    (void)iree_unicode_is_letter(codepoint);
    (void)iree_unicode_is_mark(codepoint);
    (void)iree_unicode_is_number(codepoint);
    (void)iree_unicode_is_punctuation(codepoint);
    (void)iree_unicode_is_symbol(codepoint);
    (void)iree_unicode_is_separator(codepoint);
    (void)iree_unicode_is_other(codepoint);
    (void)iree_unicode_is_whitespace(codepoint);
    (void)iree_unicode_is_control(codepoint);
    (void)iree_unicode_is_hiragana(codepoint);
    (void)iree_unicode_is_katakana(codepoint);
    (void)iree_unicode_is_hangul(codepoint);

    // Case mapping.
    uint32_t lower_out[2];
    uint32_t upper_out[3];
    (void)iree_unicode_to_lower(codepoint, lower_out);
    (void)iree_unicode_to_upper(codepoint, upper_out);

    // Malformed bytes decode to U+FFFD. Only valid input roundtrips exactly.
    char encoded[IREE_UNICODE_UTF8_MAX_BYTE_LENGTH];
    int length = iree_unicode_utf8_encode(codepoint, encoded);
    FUZZ_ASSERT(length == iree_unicode_utf8_encoded_length(codepoint));
    roundtrips &= iree_string_view_equal(
        iree_make_string_view(input.data + start_position,
                              position - start_position),
        iree_make_string_view(encoded, static_cast<iree_host_size_t>(length)));
  }
  FUZZ_ASSERT(valid_utf8 == roundtrips);

  //===--------------------------------------------------------------------===//
  // Direct codepoint testing (raw byte interpretation)
  //===--------------------------------------------------------------------===//
  // Interpret every 4 bytes as a raw uint32_t codepoint to test the full
  // codepoint space including invalid ranges (>0x10FFFF, surrogates).
  for (size_t i = 0; i + 4 <= size; i += 4) {
    uint32_t codepoint = (static_cast<uint32_t>(data[i]) << 24) |
                         (static_cast<uint32_t>(data[i + 1]) << 16) |
                         (static_cast<uint32_t>(data[i + 2]) << 8) |
                         static_cast<uint32_t>(data[i + 3]);
    if (i == 0) {
      CheckCategoryInterval(codepoint);
    }

    // Exactly one major category applies, even for invalid codepoints.
    // A historical nonspacing mark also belongs to the major Mark category.
    const uint32_t category = iree_unicode_category(codepoint);
    const uint32_t major = category & ~IREE_UNICODE_CATEGORY_MARK_NONSPACING;
    FUZZ_ASSERT(major != 0 && (major & (major - 1)) == 0);
    FUZZ_ASSERT(category == major || major == IREE_UNICODE_CATEGORY_MARK);
    FUZZ_ASSERT(iree_unicode_is_whitespace(codepoint) ==
                (major == IREE_UNICODE_CATEGORY_SEPARATOR ||
                 (codepoint >= '\t' && codepoint <= '\r') ||
                 codepoint == 0x85));
    const bool digit = iree_unicode_is_digit(codepoint);
    FUZZ_ASSERT(!iree_unicode_is_decimal(codepoint) || digit);
    FUZZ_ASSERT(!digit || major == IREE_UNICODE_CATEGORY_NUMBER);
    (void)iree_unicode_is_control(codepoint);
    (void)iree_unicode_is_hiragana(codepoint);
    (void)iree_unicode_is_katakana(codepoint);
    (void)iree_unicode_is_hangul(codepoint);

    // Test case mapping.
    uint32_t lower_out[2];
    iree_host_size_t lower_count = iree_unicode_to_lower(codepoint, lower_out);
    uint32_t upper_out[3];
    iree_host_size_t upper_count = iree_unicode_to_upper(codepoint, upper_out);

    // Invariant: case mapping idempotency.
    // Applying the same case operation twice should yield the same result.
    // For lowercase: each output codepoint should lowercase to itself.
    for (iree_host_size_t i = 0; i < lower_count; ++i) {
      uint32_t lower2_out[2];
      iree_host_size_t lower2_count =
          iree_unicode_to_lower(lower_out[i], lower2_out);
      FUZZ_ASSERT(lower2_count == 1);
      FUZZ_ASSERT(lower2_out[0] == lower_out[i]);
    }
    for (iree_host_size_t i = 0; i < upper_count; ++i) {
      uint32_t upper2_out[3];
      iree_host_size_t upper2_count =
          iree_unicode_to_upper(upper_out[i], upper2_out);
      FUZZ_ASSERT(upper2_count == 1);
      FUZZ_ASSERT(upper2_out[0] == upper_out[i]);
    }

    // Invariant: encode/decode roundtrip for valid codepoints.
    int encoded_length = iree_unicode_utf8_encoded_length(codepoint);
    if (encoded_length > 0) {
      char encode_buffer[4];
      int actual_length = iree_unicode_utf8_encode(codepoint, encode_buffer);

      // Invariant: encoded_length and encode must agree.
      FUZZ_ASSERT(encoded_length == actual_length);

      // Decode what we just encoded and verify roundtrip.
      iree_string_view_t encoded = iree_make_string_view(
          encode_buffer, static_cast<iree_host_size_t>(actual_length));
      iree_host_size_t decode_position = 0;
      uint32_t decoded = iree_unicode_utf8_decode(encoded, &decode_position);

      // Invariant: roundtrip must recover the original codepoint.
      FUZZ_ASSERT(decoded == codepoint);
      FUZZ_ASSERT(decode_position ==
                  static_cast<iree_host_size_t>(actual_length));
    }
  }

  return 0;
}
