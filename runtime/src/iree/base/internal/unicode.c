// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/internal/unicode.h"

#include "iree/base/internal/unicode_category_tables.h"

//===----------------------------------------------------------------------===//
// Table declarations (defined in unicode_tables.c)
//===----------------------------------------------------------------------===//

extern const uint32_t iree_unicode_whitespace_codepoints[];
extern const iree_host_size_t iree_unicode_whitespace_count;

extern const iree_unicode_case_mapping_simple_t
    iree_unicode_lowercase_mappings[];
extern const iree_host_size_t iree_unicode_lowercase_mappings_count;

extern const iree_unicode_case_mapping_simple_t
    iree_unicode_uppercase_mappings[];
extern const iree_host_size_t iree_unicode_uppercase_mappings_count;

//===----------------------------------------------------------------------===//
// UTF-8 Codec
//===----------------------------------------------------------------------===//

int iree_unicode_utf8_encode(uint32_t codepoint, char* out_buffer) {
  if (codepoint > IREE_UNICODE_MAX_CODEPOINT ||
      (codepoint >= 0xD800 && codepoint <= 0xDFFF)) {
    return 0;
  }

  uint8_t* buffer = (uint8_t*)out_buffer;
  if (codepoint < 0x80) {
    buffer[0] = (uint8_t)codepoint;
    return 1;
  } else if (codepoint < 0x800) {
    buffer[0] = (uint8_t)(0xC0 | (codepoint >> 6));
    buffer[1] = (uint8_t)(0x80 | (codepoint & 0x3F));
    return 2;
  } else if (codepoint < 0x10000) {
    buffer[0] = (uint8_t)(0xE0 | (codepoint >> 12));
    buffer[1] = (uint8_t)(0x80 | ((codepoint >> 6) & 0x3F));
    buffer[2] = (uint8_t)(0x80 | (codepoint & 0x3F));
    return 3;
  } else {
    buffer[0] = (uint8_t)(0xF0 | (codepoint >> 18));
    buffer[1] = (uint8_t)(0x80 | ((codepoint >> 12) & 0x3F));
    buffer[2] = (uint8_t)(0x80 | ((codepoint >> 6) & 0x3F));
    buffer[3] = (uint8_t)(0x80 | (codepoint & 0x3F));
    return 4;
  }
}

int iree_unicode_utf8_encoded_length(uint32_t codepoint) {
  if (codepoint > IREE_UNICODE_MAX_CODEPOINT ||
      (codepoint >= 0xD800 && codepoint <= 0xDFFF)) {
    return 0;
  }
  if (codepoint < 0x80) {
    return 1;
  }
  if (codepoint < 0x800) {
    return 2;
  }
  if (codepoint < 0x10000) {
    return 3;
  }
  return 4;
}

iree_host_size_t iree_unicode_utf8_codepoint_count(iree_string_view_t text) {
  iree_host_size_t count = 0;
  iree_host_size_t position = 0;
  while (position < text.size) {
    iree_unicode_utf8_decode(text, &position);
    ++count;
  }
  return count;
}

bool iree_unicode_utf8_validate(iree_string_view_t text) {
  const uint8_t* bytes = (const uint8_t*)text.data;
  iree_host_size_t position = 0;
  while (position < text.size) {
    if (bytes[position] < 0x80) {
      position += iree_unicode_ascii_prefix_length(text.data + position,
                                                   text.size - position);
      continue;
    }

    const iree_host_size_t length =
        iree_unicode_utf8_sequence_length(bytes[position]);
    if (text.size - position < length ||
        !iree_unicode_utf8_is_valid_sequence(bytes + position, length)) {
      return false;
    }
    position += length;
  }
  return true;
}

iree_host_size_t iree_unicode_utf8_incomplete_tail_length(
    const char* data, iree_host_size_t size) {
  if (size == 0) {
    return 0;
  }

  // Scan backwards to find a lead byte (max 3 bytes back since longest
  // sequence is 4 bytes and we need at least 1 byte present).
  iree_host_size_t scan_limit = size < 4 ? size : 4;
  for (iree_host_size_t i = 1; i <= scan_limit; ++i) {
    uint8_t byte = (uint8_t)data[size - i];

    // Continuation bytes (10xxxxxx) are not lead bytes - keep scanning.
    if ((byte & 0xC0) == 0x80) {
      continue;
    }

    // Found a lead byte. Use the sequence length helper.
    iree_host_size_t expected_length = iree_unicode_utf8_sequence_length(byte);

    // Available bytes from lead to end of buffer.
    iree_host_size_t available = i;
    if (available < expected_length) {
      // Incomplete - return number of bytes in the partial sequence.
      return available;
    }
    // Complete sequence - no incomplete tail.
    return 0;
  }

  // Scanned 4 bytes of continuations with no lead byte - malformed, treat as
  // complete to avoid infinite loops.
  return 0;
}

//===----------------------------------------------------------------------===//
// Binary search helpers
//===----------------------------------------------------------------------===//

// Binary search for codepoint in whitespace list.
bool iree_unicode_whitespace_lookup(uint32_t codepoint) {
  iree_host_size_t low = 0;
  iree_host_size_t high = iree_unicode_whitespace_count;
  while (low < high) {
    iree_host_size_t mid = low + (high - low) / 2;
    uint32_t mid_value = iree_unicode_whitespace_codepoints[mid];
    if (codepoint < mid_value) {
      high = mid;
    } else if (codepoint > mid_value) {
      low = mid + 1;
    } else {
      return true;
    }
  }
  return false;
}

// Binary search for codepoint in lowercase mappings.
static const iree_unicode_case_mapping_simple_t* iree_unicode_lowercase_lookup(
    uint32_t codepoint) {
  iree_host_size_t low = 0;
  iree_host_size_t high = iree_unicode_lowercase_mappings_count;
  while (low < high) {
    iree_host_size_t mid = low + (high - low) / 2;
    const iree_unicode_case_mapping_simple_t* mapping =
        &iree_unicode_lowercase_mappings[mid];
    if (codepoint < mapping->codepoint) {
      high = mid;
    } else if (codepoint > mapping->codepoint) {
      low = mid + 1;
    } else {
      return mapping;
    }
  }
  return NULL;
}

// Binary search for codepoint in uppercase mappings.
static const iree_unicode_case_mapping_simple_t* iree_unicode_uppercase_lookup(
    uint32_t codepoint) {
  iree_host_size_t low = 0;
  iree_host_size_t high = iree_unicode_uppercase_mappings_count;
  while (low < high) {
    iree_host_size_t mid = low + (high - low) / 2;
    const iree_unicode_case_mapping_simple_t* mapping =
        &iree_unicode_uppercase_mappings[mid];
    if (codepoint < mapping->codepoint) {
      high = mid;
    } else if (codepoint > mapping->codepoint) {
      low = mid + 1;
    } else {
      return mapping;
    }
  }
  return NULL;
}

//===----------------------------------------------------------------------===//
// Unicode Categories
//===----------------------------------------------------------------------===//

// The first 4096 codepoints index packed words directly. This includes every
// two-byte UTF-8 character and many South and Southeast Asian scripts. Higher
// codepoints share identical pages, blocks, and words throughout Unicode.
static inline uint32_t iree_unicode_shared_block(uint32_t codepoint) {
  const uint32_t page =
      (codepoint - IREE_CATEGORY_DIRECT_LIMIT) / IREE_CATEGORY_PAGE_SIZE;
  const uint32_t slot =
      (codepoint % IREE_CATEGORY_PAGE_SIZE) / IREE_CATEGORY_BLOCK_SIZE;
  return iree_category_block_ids[iree_category_page_ids[page]][slot];
}

static inline uint64_t iree_unicode_category_word(uint32_t codepoint) {
  uint32_t index = codepoint / IREE_CATEGORY_WORD_SIZE;
  if (codepoint >= IREE_CATEGORY_DIRECT_LIMIT) {
    const uint32_t slot =
        (codepoint % IREE_CATEGORY_BLOCK_SIZE) / IREE_CATEGORY_WORD_SIZE;
    index = iree_category_word_ids[iree_unicode_shared_block(codepoint)][slot];
  }
  return iree_category_words[index];
}

// A word packs 16 three-bit ordinals and their major-category union in bits
// 48..54. Ordinals 0..6 are major bit positions. All Unicode 8.0 nonspacing
// marks still belong to Mark in 15.1, so ordinal 7 represents both flags.
static inline uint32_t iree_unicode_word_flags(uint64_t word,
                                               uint32_t codepoint) {
  const uint32_t shift = 3 * (codepoint % IREE_CATEGORY_WORD_SIZE);
  const uint32_t ordinal = (uint32_t)(word >> shift) & 7u;
  return ordinal == 7 ? IREE_UNICODE_CATEGORY_MARK |
                            IREE_UNICODE_CATEGORY_MARK_NONSPACING
                      : 1u << ordinal;
}

iree_unicode_category_t iree_unicode_category(uint32_t codepoint) {
  if (codepoint >= IREE_CATEGORY_DIRECT_LIMIT) {
    if (codepoint > IREE_UNICODE_MAX_CODEPOINT) {
      return IREE_UNICODE_CATEGORY_OTHER;
    }
    // Basic Han ideographs and the two long runs of kana are all letters.
    // Avoid the dependent table loads for ordinary Chinese and Japanese text.
    if ((codepoint >= 0x4E00 && codepoint <= 0x9FFF) ||
        (codepoint >= 0x3041 && codepoint <= 0x3096) ||
        (codepoint >= 0x30A1 && codepoint <= 0x30FA)) {
      return IREE_UNICODE_CATEGORY_LETTER;
    }
  }
  return (iree_unicode_category_t)iree_unicode_word_flags(
      iree_unicode_category_word(codepoint), codepoint);
}

// Major categories in a nonempty [first, end) within one page. The page
// mask is exact for every subrange of a uniform page, including the
// surrogate page where there are no Unicode scalars.
static uint32_t iree_unicode_partial_page_categories(uint32_t first,
                                                     uint32_t end) {
  const uint8_t possible =
      iree_category_page_masks[first / IREE_CATEGORY_PAGE_SIZE];
  if (!(possible & (possible - 1))) {
    return possible;
  }

  uint32_t mask = 0;
  while (first < end && mask != possible) {
    if (first % IREE_CATEGORY_BLOCK_SIZE == 0 &&
        end - first >= IREE_CATEGORY_BLOCK_SIZE) {
      // Direct blocks precede the shared blocks in the mask table.
      const uint32_t block =
          first < IREE_CATEGORY_DIRECT_LIMIT
              ? first / IREE_CATEGORY_BLOCK_SIZE
              : IREE_CATEGORY_DIRECT_LIMIT / IREE_CATEGORY_BLOCK_SIZE +
                    iree_unicode_shared_block(first);
      mask |= iree_category_block_masks[block];
      first += IREE_CATEGORY_BLOCK_SIZE;
      continue;
    }
    const uint64_t word = iree_unicode_category_word(first);
    const uint32_t present = (uint32_t)(word >> 48);
    const uint32_t word_end = iree_min(
        end, (first / IREE_CATEGORY_WORD_SIZE + 1) * IREE_CATEGORY_WORD_SIZE);
    if (word_end - first == IREE_CATEGORY_WORD_SIZE) {
      mask |= present;
    } else {
      // Only the two clipped words need individual categories. Stop once
      // no more bits from this word can contribute to the union.
      for (; first < word_end && (present & ~mask); ++first) {
        mask |= iree_unicode_word_flags(word, first) & present;
      }
    }
    first = word_end;
  }
  return mask;
}

// Keep the range reduction out of the regex compiler's state-building loops.
IREE_ATTRIBUTE_NOINLINE
iree_unicode_category_t iree_unicode_non_ascii_categories(uint32_t first,
                                                          uint32_t last) {
  first = iree_max(first, 0x80u);
  const uint32_t end = iree_min(last, IREE_UNICODE_MAX_CODEPOINT) + 1;
  if (first >= end) {
    return IREE_UNICODE_CATEGORY_NONE;
  }

  // Peel the partial pages and reduce a contiguous byte per full page.
  uint32_t mask = 0;
  if (first % IREE_CATEGORY_PAGE_SIZE != 0) {
    const uint32_t boundary =
        (first / IREE_CATEGORY_PAGE_SIZE + 1) * IREE_CATEGORY_PAGE_SIZE;
    mask = iree_unicode_partial_page_categories(first, iree_min(end, boundary));
    first = boundary;
  }
  for (; first + IREE_CATEGORY_PAGE_SIZE <= end;
       first += IREE_CATEGORY_PAGE_SIZE) {
    mask |= iree_category_page_masks[first / IREE_CATEGORY_PAGE_SIZE];
  }
  if (first < end) {
    mask |= iree_unicode_partial_page_categories(first, end);
  }
  return (iree_unicode_category_t)mask;
}

bool iree_unicode_is_control(uint32_t codepoint) {
  // Cc category: C0 controls (0x00-0x1F), DEL (0x7F), C1 controls (0x80-0x9F).
  return codepoint <= 0x1F || (codepoint >= 0x7F && codepoint <= 0x9F);
}

bool iree_unicode_is_invisible_format(uint32_t codepoint) {
  // Zero-width and invisible Unicode Format (Cf) characters that should be
  // stripped during BERT-style text cleaning. These characters are used for
  // text layout/formatting but have no visible representation.
  //
  // HuggingFace's BERT tokenizer strips these when clean_text=true.
  switch (codepoint) {
    // Zero-width characters (U+200B-U+200F).
    case 0x200B:  // Zero Width Space (ZWSP)
    case 0x200C:  // Zero Width Non-Joiner (ZWNJ)
    case 0x200D:  // Zero Width Joiner (ZWJ)
    case 0x200E:  // Left-to-Right Mark (LRM)
    case 0x200F:  // Right-to-Left Mark (RLM)
    // Directional formatting (U+202A-U+202E).
    case 0x202A:  // Left-to-Right Embedding (LRE)
    case 0x202B:  // Right-to-Left Embedding (RLE)
    case 0x202C:  // Pop Directional Formatting (PDF)
    case 0x202D:  // Left-to-Right Override (LRO)
    case 0x202E:  // Right-to-Left Override (RLO)
    // Word joiner and invisible operators (U+2060-U+2064).
    case 0x2060:  // Word Joiner (WJ)
    case 0x2061:  // Function Application (invisible)
    case 0x2062:  // Invisible Times
    case 0x2063:  // Invisible Separator
    case 0x2064:  // Invisible Plus
    // Byte Order Mark (U+FEFF).
    case 0xFEFF:  // BOM / Zero Width No-Break Space (ZWNBSP)
      return true;
    default:
      return false;
  }
}

bool iree_unicode_is_han(uint32_t codepoint) {
  // Han (Chinese) characters: CJK Unified Ideographs and related blocks.
  return (codepoint >= 0x4E00 &&
          codepoint <= 0x9FFF) ||  // CJK Unified Ideographs
         (codepoint >= 0x3400 && codepoint <= 0x4DBF) ||    // CJK Extension A
         (codepoint >= 0x20000 && codepoint <= 0x2A6DF) ||  // CJK Extension B
         (codepoint >= 0x2A700 && codepoint <= 0x2B73F) ||  // CJK Extension C
         (codepoint >= 0x2B740 && codepoint <= 0x2B81F) ||  // CJK Extension D
         (codepoint >= 0x2B820 && codepoint <= 0x2CEAF) ||  // CJK Extension E
         (codepoint >= 0xF900 &&
          codepoint <= 0xFAFF) ||  // CJK Compatibility Ideographs
         (codepoint >= 0x2F800 &&
          codepoint <= 0x2FA1F);  // CJK Compat Ideographs Supp
}

bool iree_unicode_is_hiragana(uint32_t codepoint) {
  return codepoint >= 0x3040 && codepoint <= 0x309F;
}

bool iree_unicode_is_katakana(uint32_t codepoint) {
  return (codepoint >= 0x30A0 && codepoint <= 0x30FF) ||  // Katakana
         (codepoint >= 0x31F0 && codepoint <= 0x31FF);  // Katakana Phonetic Ext
}

bool iree_unicode_is_hangul(uint32_t codepoint) {
  return (codepoint >= 0xAC00 && codepoint <= 0xD7AF) ||  // Hangul Syllables
         (codepoint >= 0x1100 && codepoint <= 0x11FF) ||  // Hangul Jamo
         (codepoint >= 0x3130 && codepoint <= 0x318F);    // Hangul Compat Jamo
}

//===----------------------------------------------------------------------===//
// Numeric Properties
//===----------------------------------------------------------------------===//

// Unicode 15.1 Decimal ranges each contain ten consecutive codepoints, except
// the adjacent five mathematical digit sets handled arithmetically below.
// ASCII is handled without referencing this table. These private tables are
// reachable only through their property functions so unused properties can be
// removed along with their data by the linker.
static const uint32_t iree_unicode_decimal_starts[] = {
    0x00660, 0x006F0, 0x007C0, 0x00966, 0x009E6, 0x00A66, 0x00AE6, 0x00B66,
    0x00BE6, 0x00C66, 0x00CE6, 0x00D66, 0x00DE6, 0x00E50, 0x00ED0, 0x00F20,
    0x01040, 0x01090, 0x017E0, 0x01810, 0x01946, 0x019D0, 0x01A80, 0x01A90,
    0x01B50, 0x01BB0, 0x01C40, 0x01C50, 0x0A620, 0x0A8D0, 0x0A900, 0x0A9D0,
    0x0A9F0, 0x0AA50, 0x0ABF0, 0x0FF10, 0x104A0, 0x10D30, 0x11066, 0x110F0,
    0x11136, 0x111D0, 0x112F0, 0x11450, 0x114D0, 0x11650, 0x116C0, 0x11730,
    0x118E0, 0x11950, 0x11C50, 0x11D50, 0x11DA0, 0x11F50, 0x16A60, 0x16AC0,
    0x16B50, 0x1E140, 0x1E2F0, 0x1E4F0, 0x1E950, 0x1FBF0,
};

bool iree_unicode_is_decimal(uint32_t codepoint) {
  if (codepoint < 0x80) {
    return codepoint >= '0' && codepoint <= '9';
  }
  if (codepoint >= 0x1D7CE && codepoint <= 0x1D7FF) {
    return true;
  }
  iree_host_size_t low = 0;
  iree_host_size_t high = IREE_ARRAYSIZE(iree_unicode_decimal_starts);
  while (low < high) {
    iree_host_size_t mid = low + (high - low) / 2;
    uint32_t start = iree_unicode_decimal_starts[mid];
    if (codepoint < start) {
      high = mid;
    } else if (codepoint - start < 10) {
      return true;
    } else {
      low = mid + 1;
    }
  }
  return false;
}

typedef struct iree_unicode_digit_range_t {
  // First codepoint with Numeric_Type=Digit in the inclusive range.
  uint32_t start;
  // Last codepoint in the inclusive range.
  uint32_t end;
} iree_unicode_digit_range_t;

// Unicode 15.1 Numeric_Type=Digit, excluding the Decimal ranges shared above.
static const iree_unicode_digit_range_t iree_unicode_digit_ranges[] = {
    {0x000B2, 0x000B3}, {0x000B9, 0x000B9}, {0x01369, 0x01371},
    {0x019DA, 0x019DA}, {0x02070, 0x02070}, {0x02074, 0x02079},
    {0x02080, 0x02089}, {0x02460, 0x02468}, {0x02474, 0x0247C},
    {0x02488, 0x02490}, {0x024EA, 0x024EA}, {0x024F5, 0x024FD},
    {0x024FF, 0x024FF}, {0x02776, 0x0277E}, {0x02780, 0x02788},
    {0x0278A, 0x02792}, {0x10A40, 0x10A43}, {0x10E60, 0x10E68},
    {0x11052, 0x1105A}, {0x1F100, 0x1F10A},
};

bool iree_unicode_is_digit(uint32_t codepoint) {
  if (iree_unicode_is_decimal(codepoint)) {
    return true;
  }
  iree_host_size_t low = 0;
  iree_host_size_t high = IREE_ARRAYSIZE(iree_unicode_digit_ranges);
  while (low < high) {
    iree_host_size_t mid = low + (high - low) / 2;
    const iree_unicode_digit_range_t* range = &iree_unicode_digit_ranges[mid];
    if (codepoint < range->start) {
      high = mid;
    } else if (codepoint > range->end) {
      low = mid + 1;
    } else {
      return true;
    }
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Case Mapping
//===----------------------------------------------------------------------===//

iree_host_size_t iree_unicode_to_lower(uint32_t codepoint, uint32_t out[2]) {
  // Fast path for ASCII (most common case).
  if (codepoint >= 'A' && codepoint <= 'Z') {
    out[0] = codepoint + ('a' - 'A');
    return 1;
  }
  if (codepoint < 0x80) {
    out[0] = codepoint;
    return 1;
  }

  // Special case: U+0130 (İ) → i + combining dot (U+0069 U+0307).
  // This is the ONLY unconditional 1:N lowercase mapping in Unicode.
  // See: https://www.unicode.org/Public/UCD/latest/ucd/SpecialCasing.txt
  if (codepoint == 0x0130) {
    out[0] = 0x0069;  // LATIN SMALL LETTER I
    out[1] = 0x0307;  // COMBINING DOT ABOVE
    return 2;
  }

  // Table lookup for non-ASCII.
  const iree_unicode_case_mapping_simple_t* mapping =
      iree_unicode_lowercase_lookup(codepoint);
  if (mapping) {
    out[0] = mapping->target;
    return 1;
  }
  out[0] = codepoint;
  return 1;
}

typedef struct iree_unicode_uppercase_expansion_t {
  // Codepoint with an unconditional expanding uppercase mapping.
  uint16_t codepoint;
  // Two or three uppercase codepoints; the unused third element is zero.
  uint16_t values[3];
} iree_unicode_uppercase_expansion_t;

// Unicode 15.1 SpecialCasing.txt unconditional expansions outside the regular
// Greek iota-subscript blocks handled below. All source/output codepoints fit
// in the BMP, so storing u16 values halves the sparse exception payload.
static const iree_unicode_uppercase_expansion_t
    iree_unicode_uppercase_expansions[] = {
        {0x00DF, {0x0053, 0x0053, 0x0000}}, {0x0149, {0x02BC, 0x004E, 0x0000}},
        {0x01F0, {0x004A, 0x030C, 0x0000}}, {0x0390, {0x0399, 0x0308, 0x0301}},
        {0x03B0, {0x03A5, 0x0308, 0x0301}}, {0x0587, {0x0535, 0x0552, 0x0000}},
        {0x1E96, {0x0048, 0x0331, 0x0000}}, {0x1E97, {0x0054, 0x0308, 0x0000}},
        {0x1E98, {0x0057, 0x030A, 0x0000}}, {0x1E99, {0x0059, 0x030A, 0x0000}},
        {0x1E9A, {0x0041, 0x02BE, 0x0000}}, {0x1F50, {0x03A5, 0x0313, 0x0000}},
        {0x1F52, {0x03A5, 0x0313, 0x0300}}, {0x1F54, {0x03A5, 0x0313, 0x0301}},
        {0x1F56, {0x03A5, 0x0313, 0x0342}}, {0x1FB2, {0x1FBA, 0x0399, 0x0000}},
        {0x1FB3, {0x0391, 0x0399, 0x0000}}, {0x1FB4, {0x0386, 0x0399, 0x0000}},
        {0x1FB6, {0x0391, 0x0342, 0x0000}}, {0x1FB7, {0x0391, 0x0342, 0x0399}},
        {0x1FBC, {0x0391, 0x0399, 0x0000}}, {0x1FC2, {0x1FCA, 0x0399, 0x0000}},
        {0x1FC3, {0x0397, 0x0399, 0x0000}}, {0x1FC4, {0x0389, 0x0399, 0x0000}},
        {0x1FC6, {0x0397, 0x0342, 0x0000}}, {0x1FC7, {0x0397, 0x0342, 0x0399}},
        {0x1FCC, {0x0397, 0x0399, 0x0000}}, {0x1FD2, {0x0399, 0x0308, 0x0300}},
        {0x1FD3, {0x0399, 0x0308, 0x0301}}, {0x1FD6, {0x0399, 0x0342, 0x0000}},
        {0x1FD7, {0x0399, 0x0308, 0x0342}}, {0x1FE2, {0x03A5, 0x0308, 0x0300}},
        {0x1FE3, {0x03A5, 0x0308, 0x0301}}, {0x1FE4, {0x03A1, 0x0313, 0x0000}},
        {0x1FE6, {0x03A5, 0x0342, 0x0000}}, {0x1FE7, {0x03A5, 0x0308, 0x0342}},
        {0x1FF2, {0x1FFA, 0x0399, 0x0000}}, {0x1FF3, {0x03A9, 0x0399, 0x0000}},
        {0x1FF4, {0x038F, 0x0399, 0x0000}}, {0x1FF6, {0x03A9, 0x0342, 0x0000}},
        {0x1FF7, {0x03A9, 0x0342, 0x0399}}, {0x1FFC, {0x03A9, 0x0399, 0x0000}},
        {0xFB00, {0x0046, 0x0046, 0x0000}}, {0xFB01, {0x0046, 0x0049, 0x0000}},
        {0xFB02, {0x0046, 0x004C, 0x0000}}, {0xFB03, {0x0046, 0x0046, 0x0049}},
        {0xFB04, {0x0046, 0x0046, 0x004C}}, {0xFB05, {0x0053, 0x0054, 0x0000}},
        {0xFB06, {0x0053, 0x0054, 0x0000}}, {0xFB13, {0x0544, 0x0546, 0x0000}},
        {0xFB14, {0x0544, 0x0535, 0x0000}}, {0xFB15, {0x0544, 0x053B, 0x0000}},
        {0xFB16, {0x054E, 0x0546, 0x0000}}, {0xFB17, {0x0544, 0x053D, 0x0000}},
};

iree_host_size_t iree_unicode_to_upper(uint32_t codepoint, uint32_t out[3]) {
  // Fast path for ASCII.
  if (codepoint >= 'a' && codepoint <= 'z') {
    out[0] = codepoint - ('a' - 'A');
    return 1;
  }
  if (codepoint < 0x80) {
    out[0] = codepoint;
    return 1;
  }

  // Each sixteen-codepoint block has matching lower/titlecase halves. The
  // low three bits select the breathing/accent combination; all append iota.
  // This covers 48 mappings without storing either mirrored half in a table.
  if (codepoint >= 0x1F80 && codepoint <= 0x1FAF) {
    uint32_t base = codepoint < 0x1F90   ? 0x1F08
                    : codepoint < 0x1FA0 ? 0x1F28
                                         : 0x1F68;
    out[0] = base + (codepoint & 7);
    out[1] = 0x0399;
    return 2;
  }

  iree_host_size_t low = 0;
  iree_host_size_t high = IREE_ARRAYSIZE(iree_unicode_uppercase_expansions);
  while (low < high) {
    iree_host_size_t mid = low + (high - low) / 2;
    const iree_unicode_uppercase_expansion_t* expansion =
        &iree_unicode_uppercase_expansions[mid];
    if (codepoint < expansion->codepoint) {
      high = mid;
    } else if (codepoint > expansion->codepoint) {
      low = mid + 1;
    } else {
      out[0] = expansion->values[0];
      out[1] = expansion->values[1];
      if (expansion->values[2] == 0) {
        return 2;
      }
      out[2] = expansion->values[2];
      return 3;
    }
  }
  const iree_unicode_case_mapping_simple_t* mapping =
      iree_unicode_uppercase_lookup(codepoint);
  out[0] = mapping ? mapping->target : codepoint;
  return 1;
}
