// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Unicode utilities for text processing.
//
// Provides UTF-8 encoding/decoding, Unicode category classification, and
// case mapping. See unicode_normalization.h for normalization and
// unicode_grapheme.h for extended grapheme cluster boundaries.

#ifndef IREE_BASE_INTERNAL_UNICODE_H_
#define IREE_BASE_INTERNAL_UNICODE_H_

#include "iree/base/api.h"
#include "iree/base/internal/math.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// Constants
//===----------------------------------------------------------------------===//

// Unicode replacement character (U+FFFD), returned for invalid sequences.
#define IREE_UNICODE_REPLACEMENT_CHAR 0xFFFDu

// Maximum codepoint value (U+10FFFF).
#define IREE_UNICODE_MAX_CODEPOINT 0x10FFFFu

// Maximum bytes required to encode any Unicode codepoint in UTF-8.
// Codepoints U+10000..U+10FFFF require 4 bytes: 11110xxx 10xxxxxx 10xxxxxx
// 10xxxxxx
#define IREE_UNICODE_UTF8_MAX_BYTE_LENGTH 4

//===----------------------------------------------------------------------===//
// UTF-8 Codec
//===----------------------------------------------------------------------===//

// Reads the first scalar in |size| available bytes. Returns its encoded width
// or zero for empty, truncated, or malformed input. On failure |out_codepoint|
// receives U+FFFD. A literal U+FFFD has width three.
//
// Check the continuation bits (10xxxxxx) together for each width. The lower
// bounds exclude overlong encodings. After that check only three-byte sequences
// can encode surrogates and only four-byte sequences can exceed U+10FFFF.
static IREE_ATTRIBUTE_ALWAYS_INLINE iree_host_size_t
iree_unicode_utf8_decode_sequence(const uint8_t* bytes, iree_host_size_t size,
                                  uint32_t* out_codepoint) {
  if (!size) {
    *out_codepoint = IREE_UNICODE_REPLACEMENT_CHAR;
    return 0;
  }
  const uint32_t first = bytes[0];
  if (first < 0x80) {
    *out_codepoint = first;
    return 1;
  }
  // Stray continuation bytes and overlong two-byte leads have no width.
  if (IREE_UNLIKELY(first < 0xC2)) {
    *out_codepoint = IREE_UNICODE_REPLACEMENT_CHAR;
    return 0;
  }
  if (first < 0xE0) {
    if (IREE_LIKELY(size >= 2 && (bytes[1] & 0xC0) == 0x80)) {
      *out_codepoint = ((first & 0x1F) << 6) | (bytes[1] & 0x3F);
      return 2;
    }
  } else if (first < 0xF0) {
    if (IREE_LIKELY(size >= 3)) {
      const uint32_t tail = iree_unaligned_load_le_u16(bytes + 1);
      // Each half of the second byte's continuation range rules out one
      // lead. E0 80..9F is overlong and ED A0..BF encodes a surrogate.
      // Callers that only need the width can skip assembling the scalar.
      const uint32_t forbidden_lead = (tail & 0x20) ? 0xED : 0xE0;
      if (IREE_LIKELY((tail & 0xC0C0) == 0x8080 && first != forbidden_lead)) {
        *out_codepoint = ((first & 0x0F) << 12) | ((tail & 0x3F) << 6) |
                         ((tail >> 8) & 0x3F);
        return 3;
      }
    }
  } else if (size >= 4) {
    const uint32_t word = iree_unaligned_load_le_u32(bytes);
    // Include bit 3 so every illegal lead F5..FF produces a value above
    // U+10FFFF. Dropping it would let F8..FC alias F0..F4.
    const uint32_t scalar =
        ((first & 0x0F) << 18) | (((word >> 8) & 0x3F) << 12) |
        (((word >> 16) & 0x3F) << 6) | ((word >> 24) & 0x3F);
    if (IREE_LIKELY((word & 0xC0C0C000u) == 0x80808000u && scalar >= 0x10000 &&
                    scalar <= IREE_UNICODE_MAX_CODEPOINT)) {
      *out_codepoint = scalar;
      return 4;
    }
  }
  *out_codepoint = IREE_UNICODE_REPLACEMENT_CHAR;
  return 0;
}

// Decodes one codepoint from |text| starting at |*position|. Advances past
// the decoded sequence, or returns U+FFFD and advances by one malformed byte.
// At end of input returns U+FFFD without advancing.
//
// Example:
//   iree_host_size_t position = 0;
//   while (position < text.size) {
//     uint32_t codepoint = iree_unicode_utf8_decode(text, &position);
//     // process codepoint...
//   }
static IREE_ATTRIBUTE_ALWAYS_INLINE uint32_t
iree_unicode_utf8_decode(iree_string_view_t text, iree_host_size_t* position) {
  if (*position >= text.size) {
    return IREE_UNICODE_REPLACEMENT_CHAR;
  }
  uint32_t codepoint;
  const iree_host_size_t length = iree_unicode_utf8_decode_sequence(
      (const uint8_t*)text.data + *position, text.size - *position, &codepoint);
  *position += length ? length : 1;
  return codepoint;
}

// Encodes a single codepoint to UTF-8, writing to |out_buffer|.
// Returns the number of bytes written (1-4), or 0 if |codepoint| is invalid.
// |out_buffer| must have space for at least 4 bytes.
int iree_unicode_utf8_encode(uint32_t codepoint, char* out_buffer);

// Returns the number of bytes needed to encode |codepoint| in UTF-8 (1-4),
// or 0 if |codepoint| is invalid.
int iree_unicode_utf8_encoded_length(uint32_t codepoint);

// Returns the expected UTF-8 sequence length (1-4) from the leading bits of
// |byte|. Continuation bytes and bytes 0xF8-0xFF yield 1. The length alone
// does not establish that the sequence is valid.
static inline iree_host_size_t iree_unicode_utf8_sequence_length(uint8_t byte) {
  if ((byte & 0x80) == 0) {
    return 1;  // ASCII: 0xxxxxxx
  }
  if ((byte & 0xE0) == 0xC0) {
    return 2;  // 2-byte: 110xxxxx
  }
  if ((byte & 0xF0) == 0xE0) {
    return 3;  // 3-byte: 1110xxxx
  }
  if ((byte & 0xF8) == 0xF0) {
    return 4;  // 4-byte: 11110xxx
  }
  return 1;  // Invalid/continuation byte: advance by 1
}

// True when |bytes[0..length)| encodes exactly one Unicode scalar.
static inline bool iree_unicode_utf8_is_valid_sequence(
    const uint8_t* bytes, iree_host_size_t length) {
  uint32_t codepoint;
  return length && length <= IREE_UNICODE_UTF8_MAX_BYTE_LENGTH &&
         iree_unicode_utf8_decode_sequence(bytes, length, &codepoint) == length;
}

// Returns the number of codepoints in a UTF-8 string.
// Each invalid byte is counted as one codepoint (replacement character).
iree_host_size_t iree_unicode_utf8_codepoint_count(iree_string_view_t text);

// Returns the length in bytes of the ASCII prefix, rounded down to whole
// 64-bit words. A non-ASCII byte can occur anywhere in the next word.
static inline iree_host_size_t iree_unicode_ascii_word_prefix_length(
    const char* data, iree_host_size_t size) {
  const uint64_t high_bits = UINT64_C(0x8080808080808080);
  const iree_host_size_t block_size = 64;
  iree_host_size_t position = 0;
  if (size >= block_size) {
    // Short runs such as punctuation between multibyte scalars end in
    // the first few words. Stop there without scanning a whole block.
    while (position < block_size &&
           !(iree_unaligned_load_le_u64(data + position) & high_bits)) {
      position += sizeof(uint64_t);
    }
    if (position < block_size) {
      return position;
    }

    // On long runs, combine independent loads into one test per block.
    const iree_host_size_t block_end = size - size % block_size;
    while (position < block_end) {
      uint64_t bits = 0;
      for (iree_host_size_t i = 0; i < block_size; i += sizeof(uint64_t)) {
        bits |= iree_unaligned_load_le_u64(data + position + i);
      }
      if (bits & high_bits) {
        break;
      }
      position += block_size;
    }
  }
  // Locate the first mixed word in the last block or short span.
  const iree_host_size_t word_end = size - size % sizeof(uint64_t);
  while (position < word_end &&
         !(iree_unaligned_load_le_u64(data + position) & high_bits)) {
    position += sizeof(uint64_t);
  }
  return position;
}

// Returns the length in bytes of the ASCII prefix of |data[0..size)|.
// Embedded NULs are ordinary ASCII. Loads stay within the supplied span.
static inline iree_host_size_t iree_unicode_ascii_prefix_length(
    const char* data, iree_host_size_t size) {
  iree_host_size_t position = iree_unicode_ascii_word_prefix_length(data, size);
  while (position < size && (uint8_t)data[position] < 0x80) {
    ++position;
  }
  return position;
}

// Counts leading bytes in the inclusive range [first, last] within ASCII.
static inline iree_host_size_t iree_unicode_ascii_range_prefix_length(
    const char* data, iree_host_size_t size, uint8_t first, uint8_t last) {
  const uint64_t lanes = UINT64_C(0x0101010101010101);
  iree_host_size_t position = 0;
  while (size - position >= sizeof(uint64_t)) {
    uint64_t word = iree_unaligned_load_le_u64(data + position);
    // In-range bytes neither borrow nor carry into the next lane. The
    // first high bit marks a non-ASCII byte, underflow below first, or
    // overflow past last. Only that first lane is reliable.
    uint64_t outside =
        (word | (word - lanes * first) | (word + lanes * (0x7F - last))) &
        (lanes * 0x80);
    if (outside) {
      return position + iree_math_count_trailing_zeros_u64(outside) / 8;
    }
    position += sizeof(uint64_t);
  }
  while (position < size && (uint8_t)data[position] >= first &&
         (uint8_t)data[position] <= last) {
    ++position;
  }
  return position;
}

// Validates that |text| contains only valid UTF-8 sequences.
// Returns true if valid, false if any invalid sequences are found.
bool iree_unicode_utf8_validate(iree_string_view_t text);

// Returns the number of trailing bytes that form an incomplete UTF-8 sequence.
// Used to detect multi-byte UTF-8 characters split across buffer boundaries.
//
// When processing UTF-8 in fixed-size buffers, the last few bytes may be the
// start of a multi-byte sequence whose continuation bytes haven't arrived yet.
// This function detects such incomplete tails so callers can:
// 1. Flush only complete bytes
// 2. Carry over incomplete bytes to the next buffer
//
// Returns 0 if the buffer ends with complete sequences (or is empty).
// Returns 1-3 if the last 1-3 bytes form an incomplete sequence.
//
// Example: Buffer ending with [0xC3] returns 1 (start of 2-byte sequence).
// Example: Buffer ending with [0xE2, 0x80] returns 2 (incomplete 3-byte seq).
iree_host_size_t iree_unicode_utf8_incomplete_tail_length(
    const char* data, iree_host_size_t size);

//===----------------------------------------------------------------------===//
// Unicode Categories
//===----------------------------------------------------------------------===//

// General category flags.
// Bits 0-6 encode the major category (first letter of Unicode 15.1
// General_Category). Bit 7 records Unicode 8.0 Mn (Nonspacing Mark) for
// BERT accent stripping, independently of newer major categories.
typedef enum iree_unicode_category_e {
  IREE_UNICODE_CATEGORY_NONE = 0,
  IREE_UNICODE_CATEGORY_LETTER = 1 << 0,       // L (Lu, Ll, Lt, Lm, Lo)
  IREE_UNICODE_CATEGORY_MARK = 1 << 1,         // M (Mn, Mc, Me)
  IREE_UNICODE_CATEGORY_NUMBER = 1 << 2,       // N (Nd, Nl, No)
  IREE_UNICODE_CATEGORY_PUNCTUATION = 1 << 3,  // P (Pc, Pd, Ps, Pe, Pi, Pf, Po)
  IREE_UNICODE_CATEGORY_SYMBOL = 1 << 4,       // S (Sm, Sc, Sk, So)
  IREE_UNICODE_CATEGORY_SEPARATOR = 1 << 5,    // Z (Zs, Zl, Zp)
  IREE_UNICODE_CATEGORY_OTHER = 1 << 6,        // C (Cc, Cf, Cs, Co, Cn)
  // Marks assigned Mn in Unicode 8.0 carry this flag alongside MARK.
  // U+111C9, for example, carries only MARK. Regex sees a mark while
  // BERT preserves the character for its punctuation splitter.
  IREE_UNICODE_CATEGORY_MARK_NONSPACING = 1 << 7,
} iree_unicode_category_t;

// Returns one major category and the independent nonspacing mark flag.
// Surrogates, unassigned codepoints, and out-of-range values return Other.
iree_unicode_category_t iree_unicode_category(uint32_t codepoint);

// Union of the major category bits of all non-ASCII Unicode scalars in
// the inclusive interval [first, last]. Unassigned scalars belong to Other.
// Empty intervals, including surrogate-only intervals, have no categories.
// The independent MARK_NONSPACING flag is excluded.
iree_unicode_category_t iree_unicode_non_ascii_categories(uint32_t first,
                                                          uint32_t last);

// Returns true if |codepoint| is a letter (L category).
static inline bool iree_unicode_is_letter(uint32_t codepoint) {
  return (iree_unicode_category(codepoint) & IREE_UNICODE_CATEGORY_LETTER) != 0;
}

// Returns true if |codepoint| is a combining mark (M category: Mn, Mc, Me).
static inline bool iree_unicode_is_mark(uint32_t codepoint) {
  return (iree_unicode_category(codepoint) & IREE_UNICODE_CATEGORY_MARK) != 0;
}

// Returns true if |codepoint| is a nonspacing mark in Unicode 8.0.
// Like unicode_categories 0.1.1, BERT's accent stripping uses only Mn.
// It preserves spacing combining marks (Mc), enclosing marks (Me), and
// characters first assigned Mn in later Unicode versions.
static inline bool iree_unicode_is_mark_nonspacing(uint32_t codepoint) {
  return (iree_unicode_category(codepoint) &
          IREE_UNICODE_CATEGORY_MARK_NONSPACING) != 0;
}

// Returns true if |codepoint| is a number (N category).
static inline bool iree_unicode_is_number(uint32_t codepoint) {
  return (iree_unicode_category(codepoint) & IREE_UNICODE_CATEGORY_NUMBER) != 0;
}

// Returns true for Unicode Numeric_Type=Decimal (General_Category=Nd).
// This includes decimal digits in all scripts, not just ASCII 0-9.
bool iree_unicode_is_decimal(uint32_t codepoint);

// Returns true for Unicode Numeric_Type=Decimal or Digit. This includes
// superscripts and circled digits, but excludes fractions and Roman numerals.
// Equivalent to Python's str.isdigit() for a single codepoint.
bool iree_unicode_is_digit(uint32_t codepoint);

// Returns true if |codepoint| is punctuation (P category).
static inline bool iree_unicode_is_punctuation(uint32_t codepoint) {
  return (iree_unicode_category(codepoint) &
          IREE_UNICODE_CATEGORY_PUNCTUATION) != 0;
}

// Returns true if |codepoint| is a symbol (S category).
static inline bool iree_unicode_is_symbol(uint32_t codepoint) {
  return (iree_unicode_category(codepoint) & IREE_UNICODE_CATEGORY_SYMBOL) != 0;
}

// Returns true if |codepoint| is a separator (Z category).
static inline bool iree_unicode_is_separator(uint32_t codepoint) {
  return (iree_unicode_category(codepoint) & IREE_UNICODE_CATEGORY_SEPARATOR) !=
         0;
}

// Returns true if |codepoint| is in the Other category (C - control, format,
// surrogate, private use, unassigned).
static inline bool iree_unicode_is_other(uint32_t codepoint) {
  return (iree_unicode_category(codepoint) & IREE_UNICODE_CATEGORY_OTHER) != 0;
}

// Binary search fallback for whitespace lookup (defined in unicode.c).
bool iree_unicode_whitespace_lookup(uint32_t codepoint);

// Returns true if |codepoint| has the White_Space property.
// This is a derived property that includes more than just the Z category.
static IREE_ATTRIBUTE_ALWAYS_INLINE bool iree_unicode_is_whitespace(
    uint32_t codepoint) {
  if (codepoint == ' ' || codepoint == '\t' || codepoint == '\n' ||
      codepoint == '\r' || codepoint == '\f' || codepoint == '\v') {
    return true;
  }
  if (codepoint >= 0x80) {
    if (codepoint == 0x85 || codepoint == 0xA0) {
      return true;
    }
    if (codepoint < 0x1680 || codepoint > 0x3000) {
      return false;
    }
    return iree_unicode_whitespace_lookup(codepoint);
  }
  return false;
}

// Returns true if |codepoint| is a control character (Cc category).
bool iree_unicode_is_control(uint32_t codepoint);

// Returns true if |codepoint| is a zero-width or invisible format character
// that should be stripped during BERT-style text cleaning.
//
// These are Unicode Format (Cf) category characters that are invisible and
// used for text layout/formatting rather than content. HuggingFace's BERT
// tokenizer strips these along with control characters when clean_text=true.
//
// Includes:
//   - U+200B-U+200F: Zero-width space, joiners, directional marks
//   - U+202A-U+202E: Directional formatting (LRE, RLE, PDF, LRO, RLO)
//   - U+2060-U+2064: Word joiner, invisible operators
//   - U+FEFF: Byte Order Mark (also zero-width no-break space)
//
// Does NOT include:
//   - U+00A0 (NBSP) - visible whitespace
//   - U+3000 (Ideographic Space) - visible CJK whitespace
//   - Combining marks - handled separately by accent stripping
bool iree_unicode_is_invisible_format(uint32_t codepoint);

// Returns true if |codepoint| is a Han (Chinese) character.
// This includes CJK Unified Ideographs and related blocks used for Chinese,
// Japanese Kanji, and Korean Hanja. Does NOT include Hiragana, Katakana, or
// Hangul (use the specific predicates for those scripts).
bool iree_unicode_is_han(uint32_t codepoint);

// Returns true if |codepoint| is Hiragana (U+3040-U+309F).
bool iree_unicode_is_hiragana(uint32_t codepoint);

// Returns true if |codepoint| is Katakana (U+30A0-U+30FF, U+31F0-U+31FF).
bool iree_unicode_is_katakana(uint32_t codepoint);

// Returns true if |codepoint| is Hangul (Korean).
// Includes Hangul Syllables, Jamo, and Compatibility Jamo blocks.
bool iree_unicode_is_hangul(uint32_t codepoint);

//===----------------------------------------------------------------------===//
// Case Mapping
//===----------------------------------------------------------------------===//

// Eight-byte entry in a direction-specific simple case mapping table.
typedef struct iree_unicode_case_mapping_simple_t {
  // Source codepoint, the search key within the table.
  uint32_t codepoint;
  // Corresponding uppercase or lowercase codepoint.
  uint32_t target;
} iree_unicode_case_mapping_simple_t;

// Returns the number of lowercase codepoints written to |out| (1 or 2).
// |out| must have space for at least 2 codepoints.
//
// For U+0130 (İ, Latin Capital Letter I With Dot Above), returns 2 codepoints:
// [U+0069, U+0307] (i + combining dot above). This is the ONLY unconditional
// 1:N lowercase mapping in Unicode (per SpecialCasing.txt).
//
// For all other codepoints, returns 1 codepoint (the lowercase equivalent,
// or the input unchanged if it has no lowercase mapping).
iree_host_size_t iree_unicode_to_lower(uint32_t codepoint, uint32_t out[2]);

// Returns the number of uppercase codepoints written to |out| (1, 2, or 3).
// |out| must have space for at least 3 codepoints. Implements the unconditional
// full uppercase mappings from UnicodeData.txt and SpecialCasing.txt, including
// expansions such as U+00DF (ß) to "SS". Locale-specific rules are not applied.
// Codepoints with no uppercase mapping are returned unchanged.
iree_host_size_t iree_unicode_to_upper(uint32_t codepoint, uint32_t out[3]);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_BASE_INTERNAL_UNICODE_H_
