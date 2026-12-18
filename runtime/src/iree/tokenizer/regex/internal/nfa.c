// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/regex/internal/nfa.h"

#include <stdint.h>
#include <string.h>

#include "iree/tokenizer/regex/internal/lexer.h"

//===----------------------------------------------------------------------===//
// State Emission
//===----------------------------------------------------------------------===//

static iree_tokenizer_regex_nfa_state_t* iree_tokenizer_regex_nfa_emit(
    iree_tokenizer_regex_nfa_t* nfa, iree_tokenizer_regex_nfa_state_type_t type,
    uint8_t first_branch) {
  IREE_ASSERT_LT(nfa->state_count, nfa->state_capacity);
  iree_tokenizer_regex_nfa_state_t* state = &nfa->states[nfa->state_count];
  memset(state, 0, sizeof(*state));
  state->type = type;
  state->first_branch = first_branch;
  state->id = nfa->state_count++;
  return state;
}

static iree_tokenizer_regex_nfa_state_t* iree_tokenizer_regex_nfa_accept(
    iree_tokenizer_regex_nfa_t* nfa) {
  return iree_tokenizer_regex_nfa_emit(
      nfa, IREE_TOKENIZER_UTIL_REGEX_NFA_ACCEPT, nfa->branch_count++);
}

//===----------------------------------------------------------------------===//
// Thompson construction
//===----------------------------------------------------------------------===//

// Build toward a known continuation. Every edge inherits its earliest
// reachable priority at construction, including a loop with a known exit.
static iree_tokenizer_regex_nfa_state_t* iree_tokenizer_regex_nfa_build_node(
    iree_tokenizer_regex_nfa_t* nfa,
    const iree_tokenizer_regex_ast_node_t* node,
    iree_tokenizer_regex_nfa_state_t* next);

static iree_tokenizer_regex_nfa_state_t* iree_tokenizer_regex_nfa_build_class(
    iree_tokenizer_regex_nfa_t* nfa,
    const iree_tokenizer_regex_ast_node_t* node,
    iree_tokenizer_regex_nfa_state_t* next) {
  iree_tokenizer_regex_nfa_state_t* state = iree_tokenizer_regex_nfa_emit(
      nfa, IREE_TOKENIZER_UTIL_REGEX_NFA_MATCH_CLASS, next->first_branch);
  state->data.match_class.out = next;
  iree_tokenizer_regex_char_class_t* members = &state->data.match_class.members;
  switch (node->type) {
    case IREE_TOKENIZER_UTIL_REGEX_AST_LITERAL:
      iree_tokenizer_regex_class_add_ascii(members, node->data.literal);
      break;
    case IREE_TOKENIZER_UTIL_REGEX_AST_DOT:
      iree_tokenizer_regex_class_add_ascii(members, '\n');
      iree_tokenizer_regex_class_add_ascii(members, '\r');
      members->negated = true;
      break;
    case IREE_TOKENIZER_UTIL_REGEX_AST_CHAR_CLASS:
      *members = node->data.char_class;
      break;
    case IREE_TOKENIZER_UTIL_REGEX_AST_SHORTHAND:
      iree_tokenizer_regex_class_add_shorthand(
          members, (iree_tokenizer_regex_shorthand_t)node->data.shorthand);
      break;
    default:
      IREE_BUILTIN_UNREACHABLE();
  }

  if (node->case_insensitive) {
    // Both 26-letter runs occupy the second ASCII word.
    const uint64_t letters = ((members->ascii[1] >> ('A' - 64)) |
                              (members->ascii[1] >> ('a' - 64))) &
                             ((1u << 26) - 1);
    members->ascii[1] |= (letters << ('A' - 64)) | (letters << ('a' - 64));
  }
  nfa->uses_unicode |=
      members->range_count != 0 ||
      members->pseudo_mask != (members->negated ? UINT8_MAX : 0);
  return state;
}

// Visit siblings in source order. Nested ordered alternatives reserve their
// own priorities before the next sibling. All other paths share the suffix.
static iree_tokenizer_regex_nfa_state_t*
iree_tokenizer_regex_nfa_build_alternation(
    iree_tokenizer_regex_nfa_t* nfa,
    const iree_tokenizer_regex_ast_node_t* node,
    iree_tokenizer_regex_nfa_state_t* next) {
  const iree_host_size_t count = node->data.compound.child_count;
  iree_tokenizer_regex_nfa_state_t* start = NULL;
  iree_tokenizer_regex_nfa_state_t** tail = &start;
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (node->data.compound.ordered && i > 0) {
      next = iree_tokenizer_regex_nfa_accept(nfa);
    }
    iree_tokenizer_regex_nfa_state_t** entry = tail;
    if (i + 1 < count) {
      *tail = iree_tokenizer_regex_nfa_emit(
          nfa, IREE_TOKENIZER_UTIL_REGEX_NFA_EPSILON, next->first_branch);
      entry = &(*tail)->data.epsilon.out1;
      tail = &(*tail)->data.epsilon.out2;
    }
    *entry = iree_tokenizer_regex_nfa_build_node(
        nfa, node->data.compound.children[i], next);
  }
  return start;
}

static iree_tokenizer_regex_nfa_state_t*
iree_tokenizer_regex_nfa_build_quantifier(
    iree_tokenizer_regex_nfa_t* nfa,
    const iree_tokenizer_regex_ast_node_t* node,
    iree_tokenizer_regex_nfa_state_t* next) {
  const iree_tokenizer_regex_ast_node_t* child = node->data.quantifier.child;
  const iree_tokenizer_regex_repeat_t repeat =
      iree_tokenizer_regex_repeat(node);
  iree_tokenizer_regex_nfa_state_t* start = next;
  if (repeat.loop) {
    // The last required copy and all further copies share the loop body.
    iree_tokenizer_regex_nfa_state_t* loop = iree_tokenizer_regex_nfa_emit(
        nfa, IREE_TOKENIZER_UTIL_REGEX_NFA_EPSILON, next->first_branch);
    loop->data.epsilon.out2 = next;
    loop->data.epsilon.out1 =
        iree_tokenizer_regex_nfa_build_node(nfa, child, loop);
    start = node->data.quantifier.min ? loop->data.epsilon.out1 : loop;
  } else {
    for (uint16_t i = 0; i < repeat.forks; ++i) {
      iree_tokenizer_regex_nfa_state_t* split = iree_tokenizer_regex_nfa_emit(
          nfa, IREE_TOKENIZER_UTIL_REGEX_NFA_EPSILON, next->first_branch);
      split->data.epsilon.out2 = next;
      split->data.epsilon.out1 =
          iree_tokenizer_regex_nfa_build_node(nfa, child, start);
      start = split;
    }
  }
  // Prepend the required copies that have no fork.
  for (uint16_t i = repeat.forks; i < repeat.copies; ++i) {
    start = iree_tokenizer_regex_nfa_build_node(nfa, child, start);
  }
  return start;
}

static iree_tokenizer_regex_nfa_state_t* iree_tokenizer_regex_nfa_build_node(
    iree_tokenizer_regex_nfa_t* nfa,
    const iree_tokenizer_regex_ast_node_t* node,
    iree_tokenizer_regex_nfa_state_t* next) {
  switch (node->type) {
    case IREE_TOKENIZER_UTIL_REGEX_AST_EMPTY:
      return next;
    case IREE_TOKENIZER_UTIL_REGEX_AST_LITERAL:
    case IREE_TOKENIZER_UTIL_REGEX_AST_DOT:
    case IREE_TOKENIZER_UTIL_REGEX_AST_CHAR_CLASS:
    case IREE_TOKENIZER_UTIL_REGEX_AST_SHORTHAND:
      return iree_tokenizer_regex_nfa_build_class(nfa, node, next);
    case IREE_TOKENIZER_UTIL_REGEX_AST_ANCHOR_START:
    case IREE_TOKENIZER_UTIL_REGEX_AST_ANCHOR_END: {
      const bool start =
          node->type == IREE_TOKENIZER_UTIL_REGEX_AST_ANCHOR_START;
      nfa->has_start_anchor |= start;
      iree_tokenizer_regex_nfa_state_t* anchor = iree_tokenizer_regex_nfa_emit(
          nfa,
          start ? IREE_TOKENIZER_UTIL_REGEX_NFA_ANCHOR_START
                : IREE_TOKENIZER_UTIL_REGEX_NFA_ANCHOR_END,
          next->first_branch);
      anchor->data.anchor_out = next;
      return anchor;
    }
    case IREE_TOKENIZER_UTIL_REGEX_AST_NEG_LOOKAHEAD: {
      // The next character does not exist at $, so every negative test passes.
      if (next->type == IREE_TOKENIZER_UTIL_REGEX_NFA_ANCHOR_END) {
        return next;
      }
      iree_tokenizer_regex_nfa_state_t* test = iree_tokenizer_regex_nfa_emit(
          nfa, IREE_TOKENIZER_UTIL_REGEX_NFA_LOOKAHEAD, next->first_branch);
      test->data.lookahead.out = next;
      test->data.lookahead.predicate = node->lookahead;
      return test;
    }
    case IREE_TOKENIZER_UTIL_REGEX_AST_CONCAT:
      for (iree_host_size_t i = node->data.compound.child_count; i > 0; --i) {
        next = iree_tokenizer_regex_nfa_build_node(
            nfa, node->data.compound.children[i - 1], next);
      }
      return next;
    case IREE_TOKENIZER_UTIL_REGEX_AST_ALTERNATION:
      return iree_tokenizer_regex_nfa_build_alternation(nfa, node, next);
    case IREE_TOKENIZER_UTIL_REGEX_AST_QUANTIFIER:
      return iree_tokenizer_regex_nfa_build_quantifier(nfa, node, next);
    case IREE_TOKENIZER_UTIL_REGEX_AST_GROUP:
      IREE_BUILTIN_UNREACHABLE();
  }
  IREE_BUILTIN_UNREACHABLE();
}

void iree_tokenizer_regex_nfa_build(const iree_tokenizer_regex_ast_node_t* ast,
                                    iree_tokenizer_regex_nfa_t* nfa) {
  iree_tokenizer_regex_nfa_state_t* accept =
      iree_tokenizer_regex_nfa_accept(nfa);
  nfa->start = iree_tokenizer_regex_nfa_build_node(nfa, ast, accept);
}
