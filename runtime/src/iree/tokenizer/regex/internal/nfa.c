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
// State Allocation
//===----------------------------------------------------------------------===//

static iree_status_t iree_tokenizer_regex_nfa_state_allocate(
    iree_tokenizer_regex_nfa_t* nfa, iree_tokenizer_regex_nfa_state_type_t type,
    uint8_t first_branch, iree_tokenizer_regex_nfa_state_t** out_state) {
  if (nfa->state_count == UINT32_MAX) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "NFA state indices exhausted");
  }
  IREE_RETURN_IF_ERROR(iree_arena_grow_array(
      nfa->arena, nfa->state_count, nfa->state_count + 1, sizeof(*nfa->states),
      &nfa->state_capacity, (void**)&nfa->states));
  iree_tokenizer_regex_nfa_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(nfa->arena, sizeof(*state), (void**)&state));
  memset(state, 0, sizeof(*state));
  state->type = type;
  state->first_branch = first_branch;
  state->id = nfa->state_count;
  nfa->states[nfa->state_count++] = state;
  *out_state = state;
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_regex_nfa_accept(
    iree_tokenizer_regex_nfa_t* nfa,
    iree_tokenizer_regex_nfa_state_t** out_state) {
  if (nfa->branch_count == IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "too many ordered regex alternatives");
  }
  return iree_tokenizer_regex_nfa_state_allocate(
      nfa, IREE_TOKENIZER_UTIL_REGEX_NFA_ACCEPT, nfa->branch_count++,
      out_state);
}

//===----------------------------------------------------------------------===//
// Thompson construction
//===----------------------------------------------------------------------===//

// Build toward a known continuation. Every edge inherits its earliest
// reachable priority at construction, including a loop with a known exit.
// Only terminal alternatives can allocate separate accepting continuations.
static iree_status_t iree_tokenizer_regex_nfa_build_node(
    iree_tokenizer_regex_nfa_t* nfa,
    const iree_tokenizer_regex_ast_node_t* node,
    iree_tokenizer_regex_nfa_state_t* next, bool terminal,
    iree_tokenizer_regex_nfa_state_t** out_start);

static iree_status_t iree_tokenizer_regex_nfa_build_class(
    iree_tokenizer_regex_nfa_t* nfa,
    const iree_tokenizer_regex_ast_node_t* node,
    iree_tokenizer_regex_nfa_state_t* next,
    iree_tokenizer_regex_nfa_state_t** out_start) {
  iree_tokenizer_regex_nfa_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(iree_tokenizer_regex_nfa_state_allocate(
      nfa, IREE_TOKENIZER_UTIL_REGEX_NFA_MATCH_CLASS, next->first_branch,
      &state));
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
  *out_start = state;
  return iree_ok_status();
}

// Visit siblings in source order. Nested ordered alternatives reserve their
// own priorities before the next sibling. All other paths share the suffix.
static iree_status_t iree_tokenizer_regex_nfa_build_alternation(
    iree_tokenizer_regex_nfa_t* nfa,
    const iree_tokenizer_regex_ast_node_t* node,
    iree_tokenizer_regex_nfa_state_t* next, bool terminal,
    iree_tokenizer_regex_nfa_state_t** out_start) {
  const iree_host_size_t count = node->data.compound.child_count;
  if (count > IREE_TOKENIZER_UTIL_REGEX_MAX_ALTERNATION_BRANCHES) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "too many regex alternatives (%" PRIhsz ")", count);
  }
  const bool ordered =
      terminal && node->lookahead.type == IREE_TOKENIZER_REGEX_MIXED_LOOKAHEAD;
  iree_tokenizer_regex_nfa_state_t** tail = out_start;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    if (ordered && i > 0) {
      status = iree_tokenizer_regex_nfa_accept(nfa, &next);
      if (!iree_status_is_ok(status)) {
        break;
      }
    }
    iree_tokenizer_regex_nfa_state_t** entry = tail;
    if (i + 1 < count) {
      status = iree_tokenizer_regex_nfa_state_allocate(
          nfa, IREE_TOKENIZER_UTIL_REGEX_NFA_EPSILON, next->first_branch, tail);
      if (!iree_status_is_ok(status)) {
        break;
      }
      entry = &(*tail)->data.epsilon.out1;
      tail = &(*tail)->data.epsilon.out2;
    }
    status = iree_tokenizer_regex_nfa_build_node(
        nfa, node->data.compound.children[i], next, terminal, entry);
  }
  return status;
}

static iree_status_t iree_tokenizer_regex_nfa_build_quantifier(
    iree_tokenizer_regex_nfa_t* nfa,
    const iree_tokenizer_regex_ast_node_t* node,
    iree_tokenizer_regex_nfa_state_t* next, bool terminal,
    iree_tokenizer_regex_nfa_state_t** out_start) {
  const iree_tokenizer_regex_ast_node_t* child = node->data.quantifier.child;
  uint16_t required = node->data.quantifier.min;
  const uint16_t maximum = node->data.quantifier.max;
  if (required == 1 && maximum == 1) {
    return iree_tokenizer_regex_nfa_build_node(nfa, child, next, terminal,
                                               out_start);
  }
  iree_tokenizer_regex_nfa_state_t* start = next;
  iree_status_t status = iree_ok_status();
  if (maximum == UINT16_MAX) {
    // The last required copy and all further copies share the loop body.
    iree_tokenizer_regex_nfa_state_t* loop = NULL;
    IREE_RETURN_IF_ERROR(iree_tokenizer_regex_nfa_state_allocate(
        nfa, IREE_TOKENIZER_UTIL_REGEX_NFA_EPSILON, next->first_branch, &loop));
    loop->data.epsilon.out2 = next;
    IREE_RETURN_IF_ERROR(iree_tokenizer_regex_nfa_build_node(
        nfa, child, loop, false, &loop->data.epsilon.out1));
    start = required ? loop->data.epsilon.out1 : loop;
    if (required) {
      --required;
    }
  } else {
    for (uint16_t i = required; i < maximum && iree_status_is_ok(status); ++i) {
      iree_tokenizer_regex_nfa_state_t* split = NULL;
      status = iree_tokenizer_regex_nfa_state_allocate(
          nfa, IREE_TOKENIZER_UTIL_REGEX_NFA_EPSILON, next->first_branch,
          &split);
      if (!iree_status_is_ok(status)) {
        break;
      }
      split->data.epsilon.out2 = next;
      status = iree_tokenizer_regex_nfa_build_node(nfa, child, start, false,
                                                   &split->data.epsilon.out1);
      start = split;
    }
  }
  for (uint16_t i = 0; i < required && iree_status_is_ok(status); ++i) {
    status =
        iree_tokenizer_regex_nfa_build_node(nfa, child, start, false, &start);
  }
  *out_start = start;
  return status;
}

static iree_status_t iree_tokenizer_regex_nfa_build_node(
    iree_tokenizer_regex_nfa_t* nfa,
    const iree_tokenizer_regex_ast_node_t* node,
    iree_tokenizer_regex_nfa_state_t* next, bool terminal,
    iree_tokenizer_regex_nfa_state_t** out_start) {
  switch (node->type) {
    case IREE_TOKENIZER_UTIL_REGEX_AST_EMPTY:
      *out_start = next;
      return iree_ok_status();
    case IREE_TOKENIZER_UTIL_REGEX_AST_LITERAL:
    case IREE_TOKENIZER_UTIL_REGEX_AST_DOT:
    case IREE_TOKENIZER_UTIL_REGEX_AST_CHAR_CLASS:
    case IREE_TOKENIZER_UTIL_REGEX_AST_SHORTHAND:
      return iree_tokenizer_regex_nfa_build_class(nfa, node, next, out_start);
    case IREE_TOKENIZER_UTIL_REGEX_AST_ANCHOR_START:
    case IREE_TOKENIZER_UTIL_REGEX_AST_ANCHOR_END: {
      const bool start =
          node->type == IREE_TOKENIZER_UTIL_REGEX_AST_ANCHOR_START;
      nfa->has_start_anchor |= start;
      IREE_RETURN_IF_ERROR(iree_tokenizer_regex_nfa_state_allocate(
          nfa,
          start ? IREE_TOKENIZER_UTIL_REGEX_NFA_ANCHOR_START
                : IREE_TOKENIZER_UTIL_REGEX_NFA_ANCHOR_END,
          next->first_branch, out_start));
      (*out_start)->data.anchor_out = next;
      return iree_ok_status();
    }
    case IREE_TOKENIZER_UTIL_REGEX_AST_NEG_LOOKAHEAD:
      // The next character does not exist at $, so every negative test passes.
      if (next->type == IREE_TOKENIZER_UTIL_REGEX_NFA_ANCHOR_END) {
        *out_start = next;
        return iree_ok_status();
      }
      IREE_RETURN_IF_ERROR(iree_tokenizer_regex_nfa_state_allocate(
          nfa, IREE_TOKENIZER_UTIL_REGEX_NFA_LOOKAHEAD, next->first_branch,
          out_start));
      (*out_start)->data.lookahead.out = next;
      (*out_start)->data.lookahead.predicate = node->lookahead;
      return iree_ok_status();
    case IREE_TOKENIZER_UTIL_REGEX_AST_GROUP:
      return iree_tokenizer_regex_nfa_build_node(nfa, node->data.group_child,
                                                 next, terminal, out_start);
    case IREE_TOKENIZER_UTIL_REGEX_AST_CONCAT: {
      iree_status_t status = iree_ok_status();
      iree_tokenizer_regex_nfa_state_t* start = next;
      for (iree_host_size_t i = node->data.compound.child_count;
           i > 0 && iree_status_is_ok(status); --i) {
        status = iree_tokenizer_regex_nfa_build_node(
            nfa, node->data.compound.children[i - 1], start,
            terminal && start == next, &start);
      }
      *out_start = start;
      return status;
    }
    case IREE_TOKENIZER_UTIL_REGEX_AST_ALTERNATION:
      return iree_tokenizer_regex_nfa_build_alternation(nfa, node, next,
                                                        terminal, out_start);
    case IREE_TOKENIZER_UTIL_REGEX_AST_QUANTIFIER:
      return iree_tokenizer_regex_nfa_build_quantifier(nfa, node, next,
                                                       terminal, out_start);
  }
  IREE_BUILTIN_UNREACHABLE();
}

iree_status_t iree_tokenizer_regex_nfa_build(
    const iree_tokenizer_regex_ast_node_t* ast, iree_arena_allocator_t* arena,
    iree_tokenizer_regex_nfa_t* out_nfa) {
  memset(out_nfa, 0, sizeof(*out_nfa));
  out_nfa->arena = arena;
  iree_tokenizer_regex_nfa_state_t* accept = NULL;
  IREE_RETURN_IF_ERROR(iree_tokenizer_regex_nfa_accept(out_nfa, &accept));
  return iree_tokenizer_regex_nfa_build_node(out_nfa, ast, accept, true,
                                             &out_nfa->start);
}
