// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/regex/internal/lexer.h"

#include <string.h>

#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/regex/exec.h"

//===----------------------------------------------------------------------===//
// Character Class Range Utilities
//===----------------------------------------------------------------------===//

// Inserts a codepoint range into the ranges array, maintaining sorted order
// by start codepoint. Returns true on success, false if the array is full.
// Sorted ranges enable early-exit optimization: if codepoint < ranges[i].start,
// it cannot match any subsequent range.
static bool iree_tokenizer_regex_insert_sorted_range(
    iree_tokenizer_regex_codepoint_range_t* ranges, uint8_t* range_count,
    uint32_t start, uint32_t end) {
  if (*range_count >= IREE_TOKENIZER_UTIL_REGEX_MAX_CHAR_CLASS_RANGES) {
    return false;
  }

  // Find insertion point to maintain sorted order by start.
  uint8_t insert_pos = 0;
  while (insert_pos < *range_count && ranges[insert_pos].start < start) {
    ++insert_pos;
  }

  // Shift existing ranges to make room.
  for (uint8_t i = *range_count; i > insert_pos; --i) {
    ranges[i] = ranges[i - 1];
  }

  // Insert new range.
  ranges[insert_pos].start = start;
  ranges[insert_pos].end = end;
  ++(*range_count);
  return true;
}

static void iree_tokenizer_regex_lexer_scan(
    iree_tokenizer_regex_lexer_t* lexer);

//===----------------------------------------------------------------------===//
// Lexer Initialization
//===----------------------------------------------------------------------===//

void iree_tokenizer_regex_lexer_initialize(
    iree_tokenizer_regex_lexer_t* lexer, iree_string_view_t pattern,
    iree_tokenizer_regex_compile_flags_t flags) {
  IREE_TRACE_ZONE_BEGIN(z0);
  memset(lexer, 0, sizeof(*lexer));
  lexer->input = pattern;
  lexer->flags = flags;
  lexer->position = 0;
  lexer->has_peeked = false;
  IREE_TRACE_ZONE_END(z0);
}

//===----------------------------------------------------------------------===//
// Lexer API
//===----------------------------------------------------------------------===//

const iree_tokenizer_regex_token_t* iree_tokenizer_regex_lexer_peek(
    iree_tokenizer_regex_lexer_t* lexer) {
  if (!lexer->has_peeked) {
    iree_tokenizer_regex_lexer_scan(lexer);
    lexer->has_peeked = true;
  }
  return &lexer->current;
}

void iree_tokenizer_regex_lexer_advance(iree_tokenizer_regex_lexer_t* lexer) {
  if (!lexer->has_peeked) {
    iree_tokenizer_regex_lexer_scan(lexer);
  }
  lexer->has_peeked = false;
}

iree_host_size_t iree_tokenizer_regex_lexer_position(
    const iree_tokenizer_regex_lexer_t* lexer) {
  return lexer->position;
}

//===----------------------------------------------------------------------===//
// Internal Helpers
//===----------------------------------------------------------------------===//

// Returns an unsigned pattern byte or -1 at end of input. Zero is a
// literal U+0000, including in patterns unescaped from JSON.
static inline int iree_tokenizer_regex_lexer_peek_char(
    const iree_tokenizer_regex_lexer_t* lexer) {
  if (lexer->position == lexer->input.size) {
    return -1;
  }
  return (uint8_t)lexer->input.data[lexer->position];
}

// Sets the current token to an error.
static void iree_tokenizer_regex_lexer_set_error(
    iree_tokenizer_regex_lexer_t* lexer, iree_host_size_t position,
    const char* message) {
  lexer->current.type = IREE_TOKENIZER_UTIL_REGEX_TOKEN_ERROR;
  lexer->current.position = position;
  lexer->current.length = position < lexer->input.size ? 1 : 0;
  lexer->current.value.error_message = message;
}

// Sets the current token to a simple token type.
static void iree_tokenizer_regex_lexer_set_simple(
    iree_tokenizer_regex_lexer_t* lexer, iree_tokenizer_regex_token_type_t type,
    iree_host_size_t position, iree_host_size_t length) {
  lexer->current.type = type;
  lexer->current.position = position;
  lexer->current.length = length;
}

// ASCII has direct byte transitions. The other DFA byte values represent
// Unicode properties, so a non-ASCII literal requires an exact scalar range.
static void iree_tokenizer_regex_lexer_set_literal(
    iree_tokenizer_regex_lexer_t* lexer, uint32_t codepoint,
    iree_host_size_t position, iree_host_size_t length) {
  lexer->current.position = position;
  lexer->current.length = length;
  if (codepoint < 0x80) {
    lexer->current.type = IREE_TOKENIZER_UTIL_REGEX_TOKEN_LITERAL;
    lexer->current.value.literal = (uint8_t)codepoint;
  } else {
    lexer->current.type = IREE_TOKENIZER_UTIL_REGEX_TOKEN_CHAR_CLASS;
    memset(&lexer->current.value.char_class, 0,
           sizeof(lexer->current.value.char_class));
    lexer->current.value.char_class.range_count = 1;
    lexer->current.value.char_class.ranges[0].start = codepoint;
    lexer->current.value.char_class.ranges[0].end = codepoint;
  }
}

// Consume one scalar, distinguishing malformed input (one byte replaced)
// from an explicitly encoded U+FFFD (three bytes consumed).
static bool iree_tokenizer_regex_lexer_consume_scalar(
    iree_tokenizer_regex_lexer_t* lexer, uint32_t* out_codepoint) {
  iree_host_size_t start = lexer->position;
  uint32_t codepoint = iree_unicode_utf8_decode(lexer->input, &lexer->position);
  if (codepoint == IREE_UNICODE_REPLACEMENT_CHAR &&
      lexer->position - start == 1) {
    iree_tokenizer_regex_lexer_set_error(lexer, start,
                                         "invalid UTF-8 in regex pattern");
    return false;
  }
  *out_codepoint = codepoint;
  return true;
}

//===----------------------------------------------------------------------===//
// Escape Sequence Handling
//===----------------------------------------------------------------------===//

// Parses control characters and four-digit Unicode escapes identically
// inside and outside a character class.
static bool iree_tokenizer_regex_lexer_parse_scalar_escape(
    iree_tokenizer_regex_lexer_t* lexer, int escape, iree_host_size_t start,
    uint32_t* out_codepoint) {
  switch (escape) {
    // Escaped metacharacters denote themselves.
    case '\\':
    case '.':
    case '^':
    case '$':
    case '|':
    case '*':
    case '+':
    case '?':
    case '(':
    case ')':
    case '[':
    case ']':
    case '{':
    case '}':
    case '-':
    case '/':
      *out_codepoint = (uint32_t)escape;
      return true;
    case '0':
      *out_codepoint = 0;
      return true;
    case 'a':
      *out_codepoint = '\a';
      return true;
    case 'e':
      *out_codepoint = 0x1B;
      return true;
    case 'f':
      *out_codepoint = '\f';
      return true;
    case 'n':
      *out_codepoint = '\n';
      return true;
    case 'r':
      *out_codepoint = '\r';
      return true;
    case 't':
      *out_codepoint = '\t';
      return true;
    case 'v':
      *out_codepoint = '\v';
      return true;
    case 'u': {
      // Two bytes require all four characters to be hex digits.
      uint8_t bytes[2];
      if (lexer->input.size - lexer->position < 4 ||
          !iree_string_view_parse_hex_bytes(
              iree_make_string_view(lexer->input.data + lexer->position, 4),
              sizeof(bytes), bytes)) {
        iree_tokenizer_regex_lexer_set_error(
            lexer, start, "invalid \\u escape: expected 4 hex digits");
        return false;
      }
      lexer->position += 4;
      uint32_t codepoint = (uint32_t)bytes[0] << 8 | bytes[1];
      if (codepoint >= 0xD800 && codepoint <= 0xDFFF) {
        iree_tokenizer_regex_lexer_set_error(
            lexer, start, "surrogate codepoints (U+D800-U+DFFF) not allowed");
        return false;
      }
      *out_codepoint = codepoint;
      return true;
    }
    default:
      iree_tokenizer_regex_lexer_set_error(lexer, start,
                                           "unknown escape sequence");
      return false;
  }
}

// Maps shorthand escapes both inside and outside character classes.
static bool iree_tokenizer_regex_lexer_try_shorthand(
    int escape, iree_tokenizer_regex_shorthand_t* out_shorthand) {
  switch (escape) {
    case 'd':
      *out_shorthand = IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_d;
      return true;
    case 'D':
      *out_shorthand = IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_D;
      return true;
    case 'w':
      *out_shorthand = IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_w;
      return true;
    case 'W':
      *out_shorthand = IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_W;
      return true;
    case 's':
      *out_shorthand = IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_s;
      return true;
    case 'S':
      *out_shorthand = IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_S;
      return true;
    default:
      return false;
  }
}

// Standalone properties and class members use the same bitmap and Unicode
// category transitions. Tokenizers such as o200k also name subcategories in
// classes, which the current DFA alphabet represents by the general category.
static bool iree_tokenizer_regex_lexer_add_property(
    iree_tokenizer_regex_lexer_t* lexer, iree_host_size_t start,
    bool in_class) {
  if (iree_tokenizer_regex_lexer_peek_char(lexer) != '{') {
    iree_tokenizer_regex_lexer_set_error(lexer, start,
                                         "expected '{' after \\p");
    return false;
  }
  ++lexer->position;
  const iree_host_size_t name_start = lexer->position;
  while (lexer->position < lexer->input.size &&
         lexer->input.data[lexer->position] != '}') {
    ++lexer->position;
  }
  if (lexer->position == lexer->input.size) {
    iree_tokenizer_regex_lexer_set_error(lexer, start, "unterminated \\p{...}");
    return false;
  }
  iree_string_view_t name = iree_make_string_view(
      lexer->input.data + name_start, lexer->position - name_start);
  ++lexer->position;

  static const struct {
    // One-letter Unicode general category name.
    char name;
    // Major Unicode category shared by ASCII and non-ASCII members.
    uint8_t category;
    // Recognized second letters for bracketed subcategories.
    char suffixes[8];
  } properties[] = {
      {'L', IREE_UNICODE_CATEGORY_LETTER, "ultmoc"},
      {'N', IREE_UNICODE_CATEGORY_NUMBER, "dlo"},
      {'P', IREE_UNICODE_CATEGORY_PUNCTUATION, "cdseifo"},
      {'M', IREE_UNICODE_CATEGORY_MARK, "nce"},
      {'S', IREE_UNICODE_CATEGORY_SYMBOL, "mcko"},
      {'Z', IREE_UNICODE_CATEGORY_SEPARATOR, "slp"},
      {'C', IREE_UNICODE_CATEGORY_OTHER, "cfson"},
  };
  iree_host_size_t i = 0;
  while (i < IREE_ARRAYSIZE(properties)) {
    if (name.size && name.data[0] == properties[i].name) {
      if (name.size == 1) {
        break;
      }
      if (in_class && name.size == 2) {
        uint8_t suffix = (uint8_t)name.data[1];
        if (suffix >= 'A' && suffix <= 'Z') {
          suffix += 'a' - 'A';
        }
        if (suffix && strchr(properties[i].suffixes, suffix)) {
          break;
        }
      }
    }
    ++i;
  }
  if (i == IREE_ARRAYSIZE(properties)) {
    iree_tokenizer_regex_lexer_set_error(lexer, name_start,
                                         "unknown Unicode property");
    return false;
  }

  if (name.size != 1 &&
      iree_any_bit_set(lexer->flags,
                       IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_STRICT)) {
    iree_tokenizer_regex_lexer_set_error(
        lexer, name_start, "exact Unicode subcategories are unsupported");
    return false;
  }

  for (uint32_t c = 0; c < 0x80; ++c) {
    if (iree_unicode_category(c) & properties[i].category) {
      iree_tokenizer_regex_class_add_ascii(&lexer->current.value.char_class,
                                           (uint8_t)c);
    }
  }
  lexer->current.value.char_class.pseudo_mask |= properties[i].category;
  if (properties[i].category == IREE_UNICODE_CATEGORY_OTHER) {
    // NEL is both a control character and whitespace.
    lexer->current.value.char_class.pseudo_mask |=
        1u << (IREE_TOKENIZER_UTIL_REGEX_PSEUDO_NEL - 0x80);
  }
  return true;
}

// The DFA and lookahead predicate use ASCII digits and word characters.
// Both external dialects require Unicode sets, including in brackets.
static bool iree_tokenizer_regex_lexer_check_shorthand(
    iree_tokenizer_regex_lexer_t* lexer, iree_host_size_t start,
    iree_tokenizer_regex_shorthand_t shorthand) {
  if (iree_any_bit_set(lexer->flags,
                       IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_STRICT) &&
      shorthand != IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_s &&
      shorthand != IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_S) {
    iree_tokenizer_regex_lexer_set_error(
        lexer, start, "Unicode word and digit shorthands are unsupported");
    return false;
  }
  return true;
}

// Parses an escaped atom following the backslash.
static void iree_tokenizer_regex_lexer_parse_escape(
    iree_tokenizer_regex_lexer_t* lexer, iree_host_size_t start) {
  int c = iree_tokenizer_regex_lexer_peek_char(lexer);
  if (c < 0) {
    iree_tokenizer_regex_lexer_set_error(lexer, start, "trailing backslash");
    return;
  }
  ++lexer->position;

  iree_tokenizer_regex_shorthand_t shorthand;
  if (c == 'A' || c == 'z') {
    iree_tokenizer_regex_lexer_set_simple(
        lexer,
        c == 'A' ? IREE_TOKENIZER_UTIL_REGEX_TOKEN_CARET
                 : IREE_TOKENIZER_UTIL_REGEX_TOKEN_DOLLAR,
        start, 2);
  } else if (iree_tokenizer_regex_lexer_try_shorthand(c, &shorthand)) {
    if (!iree_tokenizer_regex_lexer_check_shorthand(lexer, start, shorthand)) {
      return;
    }
    iree_tokenizer_regex_lexer_set_simple(
        lexer, IREE_TOKENIZER_UTIL_REGEX_TOKEN_SHORTHAND, start, 2);
    lexer->current.value.shorthand = shorthand;
  } else if (c == 'p') {
    memset(&lexer->current.value.char_class, 0,
           sizeof(lexer->current.value.char_class));
    if (iree_tokenizer_regex_lexer_add_property(lexer, start, false)) {
      iree_tokenizer_regex_lexer_set_simple(
          lexer, IREE_TOKENIZER_UTIL_REGEX_TOKEN_CHAR_CLASS, start,
          lexer->position - start);
    }
  } else if (c == 'P') {
    iree_tokenizer_regex_lexer_set_error(lexer, start,
                                         "\\P{} not supported, use [^\\p{}]");
  } else {
    uint32_t codepoint;
    if (iree_tokenizer_regex_lexer_parse_scalar_escape(lexer, c, start,
                                                       &codepoint)) {
      iree_tokenizer_regex_lexer_set_literal(lexer, codepoint, start,
                                             lexer->position - start);
    }
  }
}

//===----------------------------------------------------------------------===//
// Character Class Handling
//===----------------------------------------------------------------------===//

// Compile a shorthand in isolation before taking its union with the class.
// In particular, a complement applies only to this member of the class.
// Non-ASCII codepoints use the pseudo-byte alphabet instead of the bitmap.
void iree_tokenizer_regex_class_add_shorthand(
    iree_tokenizer_regex_char_class_t* members,
    iree_tokenizer_regex_shorthand_t shorthand) {
  iree_tokenizer_regex_char_class_t member = {0};
  bool complement = false;
  switch (shorthand) {
    case IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_d:
    case IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_D:
      complement = shorthand == IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_D;
      for (int c = '0'; c <= '9'; ++c) {
        iree_tokenizer_regex_class_add_ascii(&member, (uint8_t)c);
      }
      break;
    case IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_w:
    case IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_W:
      complement = shorthand == IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_W;
      for (int c = 'a'; c <= 'z'; ++c) {
        iree_tokenizer_regex_class_add_ascii(&member, (uint8_t)c);
      }
      for (int c = 'A'; c <= 'Z'; ++c) {
        iree_tokenizer_regex_class_add_ascii(&member, (uint8_t)c);
      }
      for (int c = '0'; c <= '9'; ++c) {
        iree_tokenizer_regex_class_add_ascii(&member, (uint8_t)c);
      }
      iree_tokenizer_regex_class_add_ascii(&member, '_');
      break;
    case IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_s:
    case IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_S:
      complement = shorthand == IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_S;
      iree_tokenizer_regex_class_add_ascii(&member, ' ');
      for (int c = '\t'; c <= '\r'; ++c) {
        iree_tokenizer_regex_class_add_ascii(&member, (uint8_t)c);
      }
      member.pseudo_mask =
          IREE_UNICODE_CATEGORY_SEPARATOR |
          (1u << (IREE_TOKENIZER_UTIL_REGEX_PSEUDO_NEL - 0x80));
      break;
  }
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(member.ascii); ++i) {
    members->ascii[i] |= complement ? ~member.ascii[i] : member.ascii[i];
  }
  members->pseudo_mask |=
      complement ? (uint8_t)~member.pseudo_mask : member.pseudo_mask;
}

// Read one range endpoint. Punctuation in a class can also be escaped
// when it has no special meaning (as in SigLIP patterns).
static bool iree_tokenizer_regex_lexer_read_class_scalar(
    iree_tokenizer_regex_lexer_t* lexer, uint32_t* out_codepoint) {
  if (iree_tokenizer_regex_lexer_peek_char(lexer) != '\\') {
    return iree_tokenizer_regex_lexer_consume_scalar(lexer, out_codepoint);
  }
  const iree_host_size_t start = lexer->position++;
  int c = iree_tokenizer_regex_lexer_peek_char(lexer);
  if (c < 0) {
    iree_tokenizer_regex_lexer_set_error(lexer, start,
                                         "trailing backslash in char class");
    return false;
  }
  ++lexer->position;
  if ((c >= '!' && c <= '/') || (c >= ':' && c <= '@') ||
      (c >= '[' && c <= '`') || (c >= '{' && c <= '~')) {
    *out_codepoint = (uint32_t)c;
    return true;
  }
  return iree_tokenizer_regex_lexer_parse_scalar_escape(lexer, c, start,
                                                        out_codepoint);
}

// A terminal '-' is a literal. Elsewhere it can join two scalars.
static bool iree_tokenizer_regex_lexer_at_range(
    const iree_tokenizer_regex_lexer_t* lexer) {
  return iree_tokenizer_regex_lexer_peek_char(lexer) == '-' &&
         lexer->position + 1 < lexer->input.size &&
         lexer->input.data[lexer->position + 1] != ']';
}

// Consume a singleton or both endpoints of a range. No pending scalar
// survives across a class member, so nested unions and sets cannot turn
// an unrelated member into the start of a range.
static bool iree_tokenizer_regex_lexer_add_class_member(
    iree_tokenizer_regex_lexer_t* lexer) {
  const iree_host_size_t start = lexer->position;
  iree_tokenizer_regex_char_class_t* members = &lexer->current.value.char_class;
  if (lexer->input.data[start] == '\\' && start + 1 < lexer->input.size) {
    int escape = (uint8_t)lexer->input.data[start + 1];
    iree_tokenizer_regex_shorthand_t shorthand;
    if (escape == 'p' ||
        iree_tokenizer_regex_lexer_try_shorthand(escape, &shorthand)) {
      lexer->position += 2;
      if (escape == 'p') {
        if (!iree_tokenizer_regex_lexer_add_property(lexer, start, true)) {
          return false;
        }
      } else {
        if (!iree_tokenizer_regex_lexer_check_shorthand(lexer, start,
                                                        shorthand)) {
          return false;
        }
        iree_tokenizer_regex_class_add_shorthand(members, shorthand);
      }
      if (iree_tokenizer_regex_lexer_at_range(lexer)) {
        iree_tokenizer_regex_lexer_set_error(lexer, start,
                                             "expected scalar range endpoint");
        return false;
      }
      return true;
    }
  }

  uint32_t first;
  if (!iree_tokenizer_regex_lexer_read_class_scalar(lexer, &first)) {
    return false;
  }
  uint32_t last = first;
  if (iree_tokenizer_regex_lexer_at_range(lexer)) {
    const iree_host_size_t end_start = ++lexer->position;
    if (lexer->input.data[end_start] == '[') {
      iree_tokenizer_regex_lexer_set_error(lexer, end_start,
                                           "expected scalar range endpoint");
      return false;
    }
    if (!iree_tokenizer_regex_lexer_read_class_scalar(lexer, &last)) {
      return false;
    }
    if (last < first) {
      iree_tokenizer_regex_lexer_set_error(lexer, end_start, "invalid range");
      return false;
    }
    if (first < 0x80 && last >= 0x80) {
      iree_tokenizer_regex_lexer_set_error(
          lexer, end_start,
          "range between ASCII and Unicode characters not supported");
      return false;
    }
  }
  if (first < 0x80) {
    for (uint32_t c = first; c <= last; ++c) {
      iree_tokenizer_regex_class_add_ascii(members, (uint8_t)c);
    }
  } else if (!iree_tokenizer_regex_insert_sorted_range(
                 members->ranges, &members->range_count, first, last)) {
    iree_tokenizer_regex_lexer_set_error(
        lexer, start, "character class has too many Unicode ranges");
    return false;
  }
  return true;
}

// Union the members following the opening '['. Treat ']' at the start
// of the class as a literal, e.g. []a]. Nested classes are pure unions.
static void iree_tokenizer_regex_lexer_parse_char_class(
    iree_tokenizer_regex_lexer_t* lexer, iree_host_size_t start) {
  memset(&lexer->current.value.char_class, 0,
         sizeof(lexer->current.value.char_class));
  const bool negated = iree_tokenizer_regex_lexer_peek_char(lexer) == '^';
  if (negated) {
    ++lexer->position;
  }

  const iree_host_size_t first_member = lexer->position;
  iree_host_size_t depth = 1;
  while (depth) {
    int c = iree_tokenizer_regex_lexer_peek_char(lexer);
    if (c < 0) {
      iree_tokenizer_regex_lexer_set_error(lexer, start,
                                           "unterminated character class");
      break;
    } else if (c == ']' && lexer->position != first_member) {
      ++lexer->position;
      --depth;
    } else if (c == '[') {
      ++lexer->position;
      if (iree_tokenizer_regex_lexer_peek_char(lexer) == '^') {
        iree_tokenizer_regex_lexer_set_error(
            lexer, lexer->position - 1,
            "negated character class inside character class not supported");
        break;
      }
      ++depth;
    } else if (!iree_tokenizer_regex_lexer_add_class_member(lexer)) {
      break;
    }
  }
  if (depth) {
    return;
  }

  lexer->current.value.char_class.negated = negated;
  iree_tokenizer_regex_lexer_set_simple(
      lexer, IREE_TOKENIZER_UTIL_REGEX_TOKEN_CHAR_CLASS, start,
      lexer->position - start);
}

//===----------------------------------------------------------------------===//
// Quantifier Handling
//===----------------------------------------------------------------------===//

// Record the same bounds and modifier for shorthand and braced quantifiers.
// Execution uses longest matches. Compile-time rewrites that depend on
// ordinary greedy repetition must still distinguish lazy and possessive syntax.
static void iree_tokenizer_regex_lexer_finish_quantifier(
    iree_tokenizer_regex_lexer_t* lexer, iree_host_size_t start, uint16_t min,
    uint16_t max) {
  int modifier = iree_tokenizer_regex_lexer_peek_char(lexer);
  bool greedy = modifier != '+' && modifier != '?';
  if (!greedy) {
    if (iree_any_bit_set(lexer->flags,
                         IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_STRICT)) {
      iree_tokenizer_regex_lexer_set_error(
          lexer, start,
          "lazy, possessive, and nested repetition is unsupported");
      return;
    }
    ++lexer->position;
  }
  lexer->current.type = IREE_TOKENIZER_UTIL_REGEX_TOKEN_QUANTIFIER;
  lexer->current.position = start;
  lexer->current.length = lexer->position - start;
  lexer->current.value.quantifier.min = min;
  lexer->current.value.quantifier.max = max;
  lexer->current.value.quantifier.greedy = greedy;
}

// Parses a non-empty ASCII count. UINT16_MAX represents an open upper
// bound and cannot be supplied as a literal.
static bool iree_tokenizer_regex_lexer_parse_count(
    iree_tokenizer_regex_lexer_t* lexer, uint16_t* out_count) {
  const iree_host_size_t start = lexer->position;
  uint32_t count = 0;
  int c = iree_tokenizer_regex_lexer_peek_char(lexer);
  while (c >= '0' && c <= '9') {
    count = count * 10 + (uint32_t)(c - '0');
    if (count >= UINT16_MAX) {
      break;
    }
    ++lexer->position;
    c = iree_tokenizer_regex_lexer_peek_char(lexer);
  }
  if (count >= UINT16_MAX) {
    iree_tokenizer_regex_lexer_set_error(lexer, start,
                                         "quantifier count too large");
    return false;
  } else if (lexer->position == start) {
    iree_tokenizer_regex_lexer_set_error(lexer, start,
                                         "expected decimal quantifier count");
    return false;
  }
  *out_count = (uint16_t)count;
  return true;
}

// Parses a quantifier {n}, {n,}, or {n,m} following '{'.
static void iree_tokenizer_regex_lexer_parse_quantifier(
    iree_tokenizer_regex_lexer_t* lexer, iree_host_size_t start_pos) {
  uint16_t min = 0;
  if (!iree_tokenizer_regex_lexer_parse_count(lexer, &min)) {
    return;
  }
  uint16_t max = min;
  if (iree_tokenizer_regex_lexer_peek_char(lexer) == ',') {
    ++lexer->position;
    if (iree_tokenizer_regex_lexer_peek_char(lexer) == '}') {
      max = UINT16_MAX;
    } else if (!iree_tokenizer_regex_lexer_parse_count(lexer, &max)) {
      return;
    }
    if (max < min) {
      iree_tokenizer_regex_lexer_set_error(lexer, start_pos,
                                           "quantifier max < min");
      return;
    }
  }

  if (iree_tokenizer_regex_lexer_peek_char(lexer) != '}') {
    iree_tokenizer_regex_lexer_set_error(lexer, start_pos,
                                         "expected '}' in quantifier");
    return;
  }
  ++lexer->position;

  iree_tokenizer_regex_lexer_finish_quantifier(lexer, start_pos, min, max);
}

//===----------------------------------------------------------------------===//
// Main Scanner
//===----------------------------------------------------------------------===//

static void iree_tokenizer_regex_lexer_scan(
    iree_tokenizer_regex_lexer_t* lexer) {
  iree_host_size_t start_pos = lexer->position;
  int c = iree_tokenizer_regex_lexer_peek_char(lexer);

  if (c < 0) {
    iree_tokenizer_regex_lexer_set_simple(
        lexer, IREE_TOKENIZER_UTIL_REGEX_TOKEN_EOF, start_pos, 0);
    return;
  }

  if (c >= 0x80) {
    uint32_t codepoint;
    if (iree_tokenizer_regex_lexer_consume_scalar(lexer, &codepoint)) {
      iree_tokenizer_regex_lexer_set_literal(lexer, codepoint, start_pos,
                                             lexer->position - start_pos);
    }
    return;
  }

  ++lexer->position;

  switch (c) {
    // Simple meta-characters.
    case '.':
      iree_tokenizer_regex_lexer_set_simple(
          lexer, IREE_TOKENIZER_UTIL_REGEX_TOKEN_DOT, start_pos, 1);
      return;
    case '^':
    case '$':
      if (iree_any_bit_set(lexer->flags,
                           IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_MULTILINE)) {
        iree_tokenizer_regex_lexer_set_error(
            lexer, start_pos,
            "line anchors are unsupported (absolute anchors are \\A and \\z)");
        return;
      }
      iree_tokenizer_regex_lexer_set_simple(
          lexer,
          c == '^' ? IREE_TOKENIZER_UTIL_REGEX_TOKEN_CARET
                   : IREE_TOKENIZER_UTIL_REGEX_TOKEN_DOLLAR,
          start_pos, 1);
      return;
    case '|':
      iree_tokenizer_regex_lexer_set_simple(
          lexer, IREE_TOKENIZER_UTIL_REGEX_TOKEN_PIPE, start_pos, 1);
      return;
    case '*':
      iree_tokenizer_regex_lexer_finish_quantifier(lexer, start_pos, 0,
                                                   UINT16_MAX);
      return;
    case '+':
      iree_tokenizer_regex_lexer_finish_quantifier(lexer, start_pos, 1,
                                                   UINT16_MAX);
      return;
    case '?':
      iree_tokenizer_regex_lexer_finish_quantifier(lexer, start_pos, 0, 1);
      return;
    case ')':
      iree_tokenizer_regex_lexer_set_simple(
          lexer, IREE_TOKENIZER_UTIL_REGEX_TOKEN_RPAREN, start_pos, 1);
      return;

    // Opening parenthesis - check for special groups.
    case '(': {
      int next = iree_tokenizer_regex_lexer_peek_char(lexer);
      if (next == '?') {
        ++lexer->position;
        int spec = iree_tokenizer_regex_lexer_peek_char(lexer);
        if (spec == ':') {
          ++lexer->position;
          iree_tokenizer_regex_lexer_set_simple(
              lexer, IREE_TOKENIZER_UTIL_REGEX_TOKEN_GROUP_NC, start_pos, 3);
          return;
        } else if (spec == '!') {
          ++lexer->position;
          iree_tokenizer_regex_lexer_set_simple(
              lexer, IREE_TOKENIZER_UTIL_REGEX_TOKEN_GROUP_NEG_LA, start_pos,
              3);
          return;
        } else if (spec == 'i') {
          ++lexer->position;
          if (iree_tokenizer_regex_lexer_peek_char(lexer) == ':') {
            ++lexer->position;
            iree_tokenizer_regex_lexer_set_simple(
                lexer, IREE_TOKENIZER_UTIL_REGEX_TOKEN_GROUP_CASE_I, start_pos,
                4);
            return;
          }
          // Just (?i without colon - error.
          iree_tokenizer_regex_lexer_set_error(lexer, start_pos,
                                               "expected ':' after (?i");
          return;
        } else {
          iree_tokenizer_regex_lexer_set_error(lexer, start_pos,
                                               "unknown group type (?");
          return;
        }
      }
      iree_tokenizer_regex_lexer_set_simple(
          lexer, IREE_TOKENIZER_UTIL_REGEX_TOKEN_LPAREN, start_pos, 1);
      return;
    }

    // Character class.
    case '[':
      iree_tokenizer_regex_lexer_parse_char_class(lexer, start_pos);
      return;

    // Quantifier.
    case '{':
      iree_tokenizer_regex_lexer_parse_quantifier(lexer, start_pos);
      return;

    // Escape sequence.
    case '\\':
      iree_tokenizer_regex_lexer_parse_escape(lexer, start_pos);
      return;

    // Regular literal character.
    default:
      iree_tokenizer_regex_lexer_set_literal(lexer, (uint8_t)c, start_pos, 1);
      return;
  }
}
