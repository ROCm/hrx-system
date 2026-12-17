// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_UTIL_REGEX_INTERNAL_LEXER_H_
#define IREE_TOKENIZER_UTIL_REGEX_INTERNAL_LEXER_H_

#include "iree/base/api.h"
#include "iree/tokenizer/regex/exec.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// Token Types
//===----------------------------------------------------------------------===//

typedef enum iree_tokenizer_regex_token_type_e {
  // Literal ASCII byte, including U+0000.
  IREE_TOKENIZER_UTIL_REGEX_TOKEN_LITERAL,

  // Meta-characters.
  IREE_TOKENIZER_UTIL_REGEX_TOKEN_DOT,     // .
  IREE_TOKENIZER_UTIL_REGEX_TOKEN_CARET,   // ^
  IREE_TOKENIZER_UTIL_REGEX_TOKEN_DOLLAR,  // $
  IREE_TOKENIZER_UTIL_REGEX_TOKEN_PIPE,    // |

  // Grouping.
  IREE_TOKENIZER_UTIL_REGEX_TOKEN_LPAREN,  // (
  IREE_TOKENIZER_UTIL_REGEX_TOKEN_RPAREN,  // )
  IREE_TOKENIZER_UTIL_REGEX_TOKEN_LBRACE,  // {
  IREE_TOKENIZER_UTIL_REGEX_TOKEN_RBRACE,  // }

  // Special group types (detected by lexer).
  IREE_TOKENIZER_UTIL_REGEX_TOKEN_GROUP_NC,      // (?:
  IREE_TOKENIZER_UTIL_REGEX_TOKEN_GROUP_CASE_I,  // (?i:
  IREE_TOKENIZER_UTIL_REGEX_TOKEN_GROUP_NEG_LA,  // (?!

  // A class, Unicode property, or exact non-ASCII scalar.
  IREE_TOKENIZER_UTIL_REGEX_TOKEN_CHAR_CLASS,

  // Shorthand classes (\d, \D, \w, \W, \s, \S).
  IREE_TOKENIZER_UTIL_REGEX_TOKEN_SHORTHAND,

  // Quantifier *, +, ?, {n}, {n,}, or {n,m}.
  IREE_TOKENIZER_UTIL_REGEX_TOKEN_QUANTIFIER,

  // End of input.
  IREE_TOKENIZER_UTIL_REGEX_TOKEN_EOF,

  // Lexer error (message in error field).
  IREE_TOKENIZER_UTIL_REGEX_TOKEN_ERROR,
} iree_tokenizer_regex_token_type_t;

//===----------------------------------------------------------------------===//
// Token Structure
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_regex_token_t {
  // Discriminant for the token payload.
  iree_tokenizer_regex_token_type_t type;
  // Starting byte offset in the original UTF-8 pattern.
  iree_host_size_t position;
  // Number of pattern bytes represented by the token.
  iree_host_size_t length;

  union {
    // ASCII scalar for TOKEN_LITERAL.
    uint8_t literal;

    // For TOKEN_SHORTHAND: which shorthand class.
    iree_tokenizer_regex_shorthand_t shorthand;

    // For TOKEN_QUANTIFIER: min and max bounds.
    struct {
      // Minimum number of repetitions.
      uint16_t min;
      // Maximum number of repetitions, or UINT16_MAX if unbounded.
      uint16_t max;
      // True for ordinary greedy syntax, without a lazy or possessive modifier.
      bool greedy;
    } quantifier;

    // For TOKEN_CHAR_CLASS: bitmap + pseudo-byte mask + exact codepoint ranges.
    struct {
      // Byte transition bitmap. ASCII uses the low 128 bits.
      uint8_t bitmap[32];
      // Category transitions for non-ASCII input.
      uint16_t pseudo_mask;
      // Number of exact codepoint ranges.
      uint8_t range_count;
      // True for a complemented class.
      bool negated;
      // Inclusive, sorted non-ASCII intervals.
      iree_tokenizer_regex_codepoint_range_t
          ranges[IREE_TOKENIZER_UTIL_REGEX_MAX_CHAR_CLASS_RANGES];
    } char_class;

    // For TOKEN_ERROR: error message (static string).
    const char* error_message;
  } value;
} iree_tokenizer_regex_token_t;

//===----------------------------------------------------------------------===//
// Lexer State
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_regex_lexer_t {
  // Borrowed pattern bytes.
  iree_string_view_t input;
  // First unscanned byte or input.size at the end.
  iree_host_size_t position;
  // Most recently scanned token.
  iree_tokenizer_regex_token_t current;
  // Whether current is still available to the parser.
  bool has_peeked;
} iree_tokenizer_regex_lexer_t;

//===----------------------------------------------------------------------===//
// Lexer API
//===----------------------------------------------------------------------===//

// Unions the given shorthand into an initialized ASCII and Unicode class.
void iree_tokenizer_regex_bitmap_add_shorthand(
    uint8_t bitmap[32], uint16_t* pseudo_mask,
    iree_tokenizer_regex_shorthand_t shorthand);

// Initializes the lexer with the given pattern.
void iree_tokenizer_regex_lexer_initialize(iree_tokenizer_regex_lexer_t* lexer,
                                           iree_string_view_t pattern);

// Peeks at the current token without consuming it.
// Returns pointer to internal token; valid until next peek/advance.
const iree_tokenizer_regex_token_t* iree_tokenizer_regex_lexer_peek(
    iree_tokenizer_regex_lexer_t* lexer);

// Advances past the current token.
void iree_tokenizer_regex_lexer_advance(iree_tokenizer_regex_lexer_t* lexer);

// Returns the current position in the input for error reporting.
iree_host_size_t iree_tokenizer_regex_lexer_position(
    const iree_tokenizer_regex_lexer_t* lexer);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_UTIL_REGEX_INTERNAL_LEXER_H_
