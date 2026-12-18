// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_UTIL_REGEX_INTERNAL_AST_H_
#define IREE_TOKENIZER_UTIL_REGEX_INTERNAL_AST_H_

#include "iree/base/api.h"
#include "iree/tokenizer/regex/internal/lexer.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// AST Node Types
//===----------------------------------------------------------------------===//

typedef enum iree_tokenizer_regex_ast_type_e {
  // Leaf nodes.
  IREE_TOKENIZER_UTIL_REGEX_AST_EMPTY,       // Empty expression.
  IREE_TOKENIZER_UTIL_REGEX_AST_LITERAL,     // ASCII literal.
  IREE_TOKENIZER_UTIL_REGEX_AST_DOT,         // . (any character except newline)
  IREE_TOKENIZER_UTIL_REGEX_AST_CHAR_CLASS,  // Character class [abc].
  IREE_TOKENIZER_UTIL_REGEX_AST_SHORTHAND,   // \d, \w, \s, etc.
  IREE_TOKENIZER_UTIL_REGEX_AST_ANCHOR_START,  // ^
  IREE_TOKENIZER_UTIL_REGEX_AST_ANCHOR_END,    // $

  // Compound nodes.
  IREE_TOKENIZER_UTIL_REGEX_AST_CONCAT,         // AB (sequence).
  IREE_TOKENIZER_UTIL_REGEX_AST_ALTERNATION,    // A|B.
  IREE_TOKENIZER_UTIL_REGEX_AST_QUANTIFIER,     // A*, A+, A?, A{n,m}.
  IREE_TOKENIZER_UTIL_REGEX_AST_GROUP,          // (?:A) or (A).
  IREE_TOKENIZER_UTIL_REGEX_AST_NEG_LOOKAHEAD,  // (?!A).
} iree_tokenizer_regex_ast_type_t;

//===----------------------------------------------------------------------===//
// AST Node Structure
//===----------------------------------------------------------------------===//

// A terminal alternation needs separate priorities only when its paths
// disagree about the next character.
#define IREE_TOKENIZER_REGEX_MIXED_LOOKAHEAD UINT8_MAX

typedef struct iree_tokenizer_regex_lookahead_t {
  // Executor predicate type, or MIXED for an ordered alternation.
  uint8_t type;
  // Literal or shorthand to exclude, or zero for NONE and MIXED.
  uint8_t data;
} iree_tokenizer_regex_lookahead_t;

typedef struct iree_tokenizer_regex_ast_node_t {
  // Kind of expression stored in data.
  iree_tokenizer_regex_ast_type_t type;
  // ASCII case folding within this lexical scope.
  bool case_insensitive;
  // Predicate at this expression's exit, propagated through groups.
  iree_tokenizer_regex_lookahead_t lookahead;
  // Byte offset of the expression for diagnostics.
  iree_host_size_t source_position;

  union {
    // AST_LITERAL: ASCII scalar.
    uint8_t literal;

    // AST_DOT: no extra data.

    // Class membership before lexical case expansion.
    iree_tokenizer_regex_char_class_t char_class;

    // AST_SHORTHAND: which shorthand class.
    uint8_t shorthand;  // iree_tokenizer_regex_shorthand_t

    // AST_CONCAT, AST_ALTERNATION: list of children.
    struct {
      // Source-ordered expressions owned by the compiler arena.
      struct iree_tokenizer_regex_ast_node_t** children;
      // Number of live children.
      iree_host_size_t child_count;
      // Allocated slots in children during parsing.
      iree_host_size_t child_capacity;
      // Set during planning for choices that need distinct accept states.
      bool ordered;
    } compound;

    // AST_QUANTIFIER: child + bounds.
    struct {
      struct iree_tokenizer_regex_ast_node_t* child;
      uint16_t min;
      uint16_t max;  // UINT16_MAX = unbounded.
      bool greedy;   // No lazy or possessive modifier.
    } quantifier;

    // AST_GROUP: child node.
    struct iree_tokenizer_regex_ast_node_t* group_child;

    // AST_NEG_LOOKAHEAD: the lookahead expression.
    // Only literal and shorthand checks remain after parsing.
    struct iree_tokenizer_regex_ast_node_t* lookahead_child;
  } data;
} iree_tokenizer_regex_ast_node_t;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_UTIL_REGEX_INTERNAL_AST_H_
