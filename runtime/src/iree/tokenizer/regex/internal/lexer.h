// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_UTIL_REGEX_INTERNAL_LEXER_H_
#define IREE_TOKENIZER_UTIL_REGEX_INTERNAL_LEXER_H_

#include "iree/base/api.h"
#include "iree/tokenizer/regex/exec.h"
#include "iree/tokenizer/regex/flags.h"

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

// Inclusive non-ASCII endpoints from the pattern.
typedef struct iree_tokenizer_regex_codepoint_range_t {
  // First scalar in the range.
  uint32_t start;
  // Last scalar in the range.
  uint32_t end;
} iree_tokenizer_regex_codepoint_range_t;

// Bounds the representation of one parsed class. A DFA state can combine
// many such classes and has no corresponding limit on its interval count.
#define IREE_TOKENIZER_UTIL_REGEX_MAX_CHAR_CLASS_RANGES 10

// Positive members are unioned before the whole class is complemented.
// The lexer, parser, and NFA builder carry the same predicate.
typedef struct iree_tokenizer_regex_char_class_t {
  // Membership bits for ASCII codepoints 0-63 and 64-127.
  uint64_t ascii[2];
  // Membership bits for the non-ASCII category columns.
  uint8_t pseudo_mask;
  // Whether to exclude the union, after expanding ASCII case.
  bool negated;
  // Number of populated ranges.
  uint8_t range_count;
  // Exact intervals in ascending order of their start.
  iree_tokenizer_regex_codepoint_range_t
      ranges[IREE_TOKENIZER_UTIL_REGEX_MAX_CHAR_CLASS_RANGES];
} iree_tokenizer_regex_char_class_t;

static inline void iree_tokenizer_regex_class_add_ascii(
    iree_tokenizer_regex_char_class_t* members, uint8_t byte) {
  members->ascii[byte / 64] |= 1ULL << (byte % 64);
}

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

    // Union of class members and the class complement flag.
    iree_tokenizer_regex_char_class_t char_class;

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
  // Dialect requirements checked while classifying each token.
  iree_tokenizer_regex_compile_flags_t flags;
  // Whether current is still available to the parser.
  bool has_peeked;
} iree_tokenizer_regex_lexer_t;

//===----------------------------------------------------------------------===//
// Lexer API
//===----------------------------------------------------------------------===//

// Unions the given shorthand into an initialized ASCII and Unicode class.
void iree_tokenizer_regex_class_add_shorthand(
    iree_tokenizer_regex_char_class_t* members,
    iree_tokenizer_regex_shorthand_t shorthand);

// Initializes the lexer with the given pattern.
void iree_tokenizer_regex_lexer_initialize(
    iree_tokenizer_regex_lexer_t* lexer, iree_string_view_t pattern,
    iree_tokenizer_regex_compile_flags_t flags);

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
