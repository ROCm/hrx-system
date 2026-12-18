// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_UTIL_REGEX_INTERNAL_NFA_H_
#define IREE_TOKENIZER_UTIL_REGEX_INTERNAL_NFA_H_

#include "iree/base/api.h"
#include "iree/tokenizer/regex/exec.h"
#include "iree/tokenizer/regex/internal/ast.h"
#include "iree/tokenizer/regex/internal/lexer.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// NFA State Types
//===----------------------------------------------------------------------===//

enum iree_tokenizer_regex_nfa_state_type_e {
  // Epsilon transition(s) - no input consumed.
  IREE_TOKENIZER_UTIL_REGEX_NFA_EPSILON,
  // Consume a scalar matching a literal, dot, shorthand, or character class.
  IREE_TOKENIZER_UTIL_REGEX_NFA_MATCH_CLASS,
  // Accepting state.
  IREE_TOKENIZER_UTIL_REGEX_NFA_ACCEPT,
  // Start anchor (^).
  IREE_TOKENIZER_UTIL_REGEX_NFA_ANCHOR_START,
  // End anchor ($).
  IREE_TOKENIZER_UTIL_REGEX_NFA_ANCHOR_END,
  // Cross this assertion when the following character passes its predicate.
  IREE_TOKENIZER_UTIL_REGEX_NFA_LOOKAHEAD,
};
typedef uint8_t iree_tokenizer_regex_nfa_state_type_t;

// Branch indices share a byte with the absence marker.
#define IREE_TOKENIZER_UTIL_REGEX_MAX_ALTERNATION_BRANCHES \
  IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH

//===----------------------------------------------------------------------===//
// NFA State Structure
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_regex_nfa_state_t {
  // Type of outgoing edge.
  iree_tokenizer_regex_nfa_state_type_t type;
  // Earliest terminal priority reachable through this continuation.
  uint8_t first_branch;
  // Index used by the subset construction.
  uint32_t id;

  union {
    // NFA_EPSILON: up to 2 epsilon transitions.
    struct {
      struct iree_tokenizer_regex_nfa_state_t* out1;
      struct iree_tokenizer_regex_nfa_state_t* out2;
    } epsilon;

    // One predicate for all consuming edges.
    struct {
      // Destination before epsilon closure.
      struct iree_tokenizer_regex_nfa_state_t* out;
      // Class membership after expanding the lexical case flag.
      iree_tokenizer_regex_char_class_t members;
    } match_class;

    struct {
      // Continuation when the next scalar passes, or at end of input.
      struct iree_tokenizer_regex_nfa_state_t* out;
      // A single literal or shorthand.
      iree_tokenizer_regex_lookahead_t predicate;
    } lookahead;

    // NFA_ANCHOR_START, NFA_ANCHOR_END: next state.
    struct iree_tokenizer_regex_nfa_state_t* anchor_out;
  } data;
} iree_tokenizer_regex_nfa_state_t;

//===----------------------------------------------------------------------===//
// NFA Structure
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_regex_nfa_t {
  // Entry point of the complete expression.
  iree_tokenizer_regex_nfa_state_t* start;
  // Contiguous arena storage indexed by state ID.
  iree_tokenizer_regex_nfa_state_t* states;
  // Number of initialized entries in states.
  uint32_t state_count;
  // Number of slots reserved by the expansion plan.
  uint32_t state_capacity;
  // Number of distinct acceptance priorities.
  uint8_t branch_count;
  // Whether any edge matches non-ASCII input.
  bool uses_unicode;
  // Whether the initial position can enable additional paths.
  bool has_start_anchor;
} iree_tokenizer_regex_nfa_t;

//===----------------------------------------------------------------------===//
// NFA API
//===----------------------------------------------------------------------===//

// Sizing and emission use the same decomposition of a repeat. A bounded
// repeat forks around each optional copy. An open repeat has one fork for
// the loop, which shares its body with the last required copy if present.
typedef struct iree_tokenizer_regex_repeat_t {
  // Number of copies of the child expression.
  uint16_t copies;
  // Number of trailing copies with a fork.
  uint16_t forks;
  // The last copy can return to itself.
  bool loop;
} iree_tokenizer_regex_repeat_t;

static inline iree_tokenizer_regex_repeat_t iree_tokenizer_regex_repeat(
    const iree_tokenizer_regex_ast_node_t* node) {
  const uint16_t minimum = node->data.quantifier.min;
  const uint16_t maximum = node->data.quantifier.max;
  iree_tokenizer_regex_repeat_t repeat;
  repeat.loop = maximum == UINT16_MAX;
  repeat.copies = repeat.loop ? iree_max(minimum, 1) : maximum;
  repeat.forks = repeat.loop ? 1 : maximum - minimum;
  return repeat;
}

// Emits the planned expression into an empty |nfa| with its state storage
// allocated. Planning bounds the states and acceptance priorities, removes
// group and identity wrappers, and marks terminal choices that need ordering.
void iree_tokenizer_regex_nfa_build(const iree_tokenizer_regex_ast_node_t* ast,
                                    iree_tokenizer_regex_nfa_t* nfa);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_UTIL_REGEX_INTERNAL_NFA_H_
