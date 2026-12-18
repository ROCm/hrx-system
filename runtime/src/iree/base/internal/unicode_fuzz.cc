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

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  iree_string_view_t input =
      iree_make_string_view(reinterpret_cast<const char*>(data), size);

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
  // This exercises table lookup binary search with boundary values.
  for (size_t i = 0; i + 4 <= size; i += 4) {
    uint32_t codepoint = (static_cast<uint32_t>(data[i]) << 24) |
                         (static_cast<uint32_t>(data[i + 1]) << 16) |
                         (static_cast<uint32_t>(data[i + 2]) << 8) |
                         static_cast<uint32_t>(data[i + 3]);

    // Test all classification functions on arbitrary codepoint values.
    iree_unicode_category_t category = iree_unicode_category(codepoint);
    bool is_letter = iree_unicode_is_letter(codepoint);
    bool is_mark = iree_unicode_is_mark(codepoint);
    bool is_number = iree_unicode_is_number(codepoint);
    bool is_decimal = iree_unicode_is_decimal(codepoint);
    bool is_digit = iree_unicode_is_digit(codepoint);
    bool is_punctuation = iree_unicode_is_punctuation(codepoint);
    bool is_symbol = iree_unicode_is_symbol(codepoint);
    bool is_separator = iree_unicode_is_separator(codepoint);
    bool is_other = iree_unicode_is_other(codepoint);
    (void)iree_unicode_is_whitespace(codepoint);
    (void)iree_unicode_is_control(codepoint);
    (void)iree_unicode_is_hiragana(codepoint);
    (void)iree_unicode_is_katakana(codepoint);
    (void)iree_unicode_is_hangul(codepoint);

    // Invariant: category classification consistency.
    // If is_X returns true, the corresponding category bit must be set.
    if (is_letter) {
      FUZZ_ASSERT((category & IREE_UNICODE_CATEGORY_LETTER) != 0);
    }
    if (is_mark) {
      FUZZ_ASSERT((category & IREE_UNICODE_CATEGORY_MARK) != 0);
    }
    if (is_number) {
      FUZZ_ASSERT((category & IREE_UNICODE_CATEGORY_NUMBER) != 0);
    }
    FUZZ_ASSERT(!is_decimal || is_digit);
    FUZZ_ASSERT(!is_digit || is_number);
    if (is_punctuation) {
      FUZZ_ASSERT((category & IREE_UNICODE_CATEGORY_PUNCTUATION) != 0);
    }
    if (is_symbol) {
      FUZZ_ASSERT((category & IREE_UNICODE_CATEGORY_SYMBOL) != 0);
    }
    if (is_separator) {
      FUZZ_ASSERT((category & IREE_UNICODE_CATEGORY_SEPARATOR) != 0);
    }
    if (is_other) {
      FUZZ_ASSERT((category & IREE_UNICODE_CATEGORY_OTHER) != 0);
    }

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
