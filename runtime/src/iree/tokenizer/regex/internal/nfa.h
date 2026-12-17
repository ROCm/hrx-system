// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_UTIL_REGEX_INTERNAL_NFA_H_
#define IREE_TOKENIZER_UTIL_REGEX_INTERNAL_NFA_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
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
  // All allocated states indexed by ID.
  iree_tokenizer_regex_nfa_state_t** states;
  // Number of allocated states.
  uint32_t state_count;
  // Capacity of the state pointer array.
  iree_host_size_t state_capacity;
  // Number of distinct acceptance priorities.
  uint8_t branch_count;
  // Whether any edge matches non-ASCII input.
  bool uses_unicode;
  // Whether the initial position can enable additional paths.
  bool has_start_anchor;

  // Allocator for state storage.
  iree_arena_allocator_t* arena;
} iree_tokenizer_regex_nfa_t;

//===----------------------------------------------------------------------===//
// NFA API
//===----------------------------------------------------------------------===//

// Builds an NFA from an AST using Thompson's construction.
//
// |ast| is the root AST node.
// |arena| is used for all NFA state allocations.
// |out_nfa| receives the constructed NFA.
//
// Returns:
//   - IREE_STATUS_OK on success.
//   - IREE_STATUS_RESOURCE_EXHAUSTED if memory allocation fails.
iree_status_t iree_tokenizer_regex_nfa_build(
    const iree_tokenizer_regex_ast_node_t* ast, iree_arena_allocator_t* arena,
    iree_tokenizer_regex_nfa_t* out_nfa);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_UTIL_REGEX_INTERNAL_NFA_H_
