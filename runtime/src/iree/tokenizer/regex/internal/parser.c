// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/regex/internal/parser.h"

#include <string.h>

#include "iree/tokenizer/regex/internal/lexer.h"

//===----------------------------------------------------------------------===//
// Parser State
//===----------------------------------------------------------------------===//

// Maximum nesting depth for groups to prevent stack overflow.
// Deeply nested patterns like ((((a)))) repeated many times would exhaust
// the call stack during recursive descent parsing.
#define IREE_TOKENIZER_UTIL_REGEX_MAX_NESTING_DEPTH 100

typedef struct iree_tokenizer_regex_parser_t {
  iree_tokenizer_regex_lexer_t lexer;
  iree_arena_allocator_t* arena;
  // User-facing: position in pattern.
  iree_tokenizer_regex_parse_error_t error;
  // Non-OK on any error (owns allocation).
  iree_status_t status;
  bool case_insensitive;  // Inside (?i:...).
  uint32_t depth;         // Nesting depth.
  // An assertion requiring a compile-time proof before NFA construction.
  iree_tokenizer_regex_ast_node_t* complex_lookahead;
} iree_tokenizer_regex_parser_t;

static iree_tokenizer_regex_ast_node_t*
iree_tokenizer_regex_parser_parse_alternation(
    iree_tokenizer_regex_parser_t* parser);

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

// Sets parser error from a syntax issue (populates user-facing error info).
// Only captures the first error; subsequent errors are ignored.
static void iree_tokenizer_regex_parser_set_error(
    iree_tokenizer_regex_parser_t* parser, iree_host_size_t position,
    const char* message) {
  if (iree_status_is_ok(parser->status)) {
    parser->error.position = position;
    parser->error.length = position < parser->lexer.input.size ? 1 : 0;
    parser->error.message = message;
    parser->status =
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "parse error at position %zu: %s", position, message);
  }
}

// Sets parser error from an internal failure (e.g., allocation).
// Transfers ownership of the status to the parser.
// Only captures the first error; subsequent errors are freed.
static void iree_tokenizer_regex_parser_set_status(
    iree_tokenizer_regex_parser_t* parser, iree_status_t status) {
  if (iree_status_is_ok(parser->status)) {
    parser->status = status;
  } else {
    iree_status_ignore(status);
  }
}

// Allocates an AST node from the arena.
static iree_tokenizer_regex_ast_node_t*
iree_tokenizer_regex_parser_node_allocate(iree_tokenizer_regex_parser_t* parser,
                                          iree_tokenizer_regex_ast_type_t type,
                                          iree_host_size_t position) {
  iree_tokenizer_regex_ast_node_t* node = NULL;
  iree_status_t status =
      iree_arena_allocate(parser->arena, sizeof(*node), (void**)&node);
  if (!iree_status_is_ok(status)) {
    iree_tokenizer_regex_parser_set_status(parser, status);
    return NULL;
  }
  memset(node, 0, sizeof(*node));
  node->type = type;
  node->source_position = position;
  node->case_insensitive = parser->case_insensitive;
  return node;
}

// Peeks at current token.
static const iree_tokenizer_regex_token_t* iree_tokenizer_regex_parser_peek(
    iree_tokenizer_regex_parser_t* parser) {
  return iree_tokenizer_regex_lexer_peek(&parser->lexer);
}

// Advances past current token.
static void iree_tokenizer_regex_parser_advance(
    iree_tokenizer_regex_parser_t* parser) {
  iree_tokenizer_regex_lexer_advance(&parser->lexer);
}

// Checks if current token is of given type.
static bool iree_tokenizer_regex_parser_check(
    iree_tokenizer_regex_parser_t* parser,
    iree_tokenizer_regex_token_type_t type) {
  return iree_tokenizer_regex_parser_peek(parser)->type == type;
}

// Consumes token if it matches, returns true if consumed.
static bool iree_tokenizer_regex_parser_match(
    iree_tokenizer_regex_parser_t* parser,
    iree_tokenizer_regex_token_type_t type) {
  if (iree_tokenizer_regex_parser_check(parser, type)) {
    iree_tokenizer_regex_parser_advance(parser);
    return true;
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Compound Node Helpers
//===----------------------------------------------------------------------===//

// Adds a child to a compound node (CONCAT or ALTERNATION).
static bool iree_tokenizer_regex_parser_add_child(
    iree_tokenizer_regex_parser_t* parser,
    iree_tokenizer_regex_ast_node_t* parent,
    iree_tokenizer_regex_ast_node_t* child) {
  // An empty term in a sequence cannot hide the preceding lookahead.
  // In an alternation the same empty term is still a viable path.
  if (parent->type == IREE_TOKENIZER_UTIL_REGEX_AST_CONCAT &&
      child->type == IREE_TOKENIZER_UTIL_REGEX_AST_EMPTY) {
    return true;
  }

  iree_host_size_t count = parent->data.compound.child_count;
  iree_host_size_t capacity = parent->data.compound.child_capacity;

  if (count >= capacity) {
    // Grow capacity.
    iree_host_size_t new_capacity;
    if (capacity == 0) {
      new_capacity = 4;
    } else if (capacity > IREE_HOST_SIZE_MAX / 2) {
      iree_tokenizer_regex_parser_set_status(
          parser, iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                   "AST child capacity overflow: %" PRIhsz
                                   " children cannot be doubled",
                                   capacity));
      return false;
    } else {
      new_capacity = capacity * 2;
    }
    // Guard against allocation size overflow.
    if (new_capacity >
        IREE_HOST_SIZE_MAX / sizeof(iree_tokenizer_regex_ast_node_t*)) {
      iree_tokenizer_regex_parser_set_status(
          parser, iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                   "AST child allocation overflow: %" PRIhsz
                                   " * sizeof(node*)",
                                   new_capacity));
      return false;
    }
    iree_tokenizer_regex_ast_node_t** new_children = NULL;
    iree_status_t status = iree_arena_allocate(
        parser->arena, new_capacity * sizeof(iree_tokenizer_regex_ast_node_t*),
        (void**)&new_children);
    if (!iree_status_is_ok(status)) {
      iree_tokenizer_regex_parser_set_status(parser, status);
      return false;
    }
    if (parent->data.compound.children) {
      memcpy(new_children, parent->data.compound.children,
             count * sizeof(iree_tokenizer_regex_ast_node_t*));
    }
    parent->data.compound.children = new_children;
    parent->data.compound.child_capacity = new_capacity;
  }

  parent->data.compound.children[count] = child;
  parent->data.compound.child_count = count + 1;
  return true;
}

//===----------------------------------------------------------------------===//
// Grammar: atom
//===----------------------------------------------------------------------===//

// atom -> literal | charclass | shorthand | unicode | '.' | '^' | '$' | group

static iree_tokenizer_regex_ast_node_t* iree_tokenizer_regex_parser_parse_atom(
    iree_tokenizer_regex_parser_t* parser) {
  const iree_tokenizer_regex_token_t* tok =
      iree_tokenizer_regex_parser_peek(parser);

  switch (tok->type) {
    case IREE_TOKENIZER_UTIL_REGEX_TOKEN_LITERAL: {
      iree_tokenizer_regex_ast_node_t* node =
          iree_tokenizer_regex_parser_node_allocate(
              parser, IREE_TOKENIZER_UTIL_REGEX_AST_LITERAL, tok->position);
      if (!node) {
        return NULL;
      }
      node->data.literal = tok->value.literal;
      iree_tokenizer_regex_parser_advance(parser);
      return node;
    }

    case IREE_TOKENIZER_UTIL_REGEX_TOKEN_DOT: {
      iree_tokenizer_regex_ast_node_t* node =
          iree_tokenizer_regex_parser_node_allocate(
              parser, IREE_TOKENIZER_UTIL_REGEX_AST_DOT, tok->position);
      iree_tokenizer_regex_parser_advance(parser);
      return node;
    }

    case IREE_TOKENIZER_UTIL_REGEX_TOKEN_CARET: {
      iree_tokenizer_regex_ast_node_t* node =
          iree_tokenizer_regex_parser_node_allocate(
              parser, IREE_TOKENIZER_UTIL_REGEX_AST_ANCHOR_START,
              tok->position);
      iree_tokenizer_regex_parser_advance(parser);
      return node;
    }

    case IREE_TOKENIZER_UTIL_REGEX_TOKEN_DOLLAR: {
      iree_tokenizer_regex_ast_node_t* node =
          iree_tokenizer_regex_parser_node_allocate(
              parser, IREE_TOKENIZER_UTIL_REGEX_AST_ANCHOR_END, tok->position);
      iree_tokenizer_regex_parser_advance(parser);
      return node;
    }

    case IREE_TOKENIZER_UTIL_REGEX_TOKEN_CHAR_CLASS: {
      iree_tokenizer_regex_ast_node_t* node =
          iree_tokenizer_regex_parser_node_allocate(
              parser, IREE_TOKENIZER_UTIL_REGEX_AST_CHAR_CLASS, tok->position);
      if (!node) {
        return NULL;
      }
      node->data.char_class = tok->value.char_class;
      iree_tokenizer_regex_parser_advance(parser);
      return node;
    }

    case IREE_TOKENIZER_UTIL_REGEX_TOKEN_SHORTHAND: {
      iree_tokenizer_regex_ast_node_t* node =
          iree_tokenizer_regex_parser_node_allocate(
              parser, IREE_TOKENIZER_UTIL_REGEX_AST_SHORTHAND, tok->position);
      if (!node) {
        return NULL;
      }
      node->data.shorthand = (uint8_t)tok->value.shorthand;
      iree_tokenizer_regex_parser_advance(parser);
      return node;
    }

    // All parenthesized expressions share the grammar and nesting limit.
    case IREE_TOKENIZER_UTIL_REGEX_TOKEN_LPAREN:
    case IREE_TOKENIZER_UTIL_REGEX_TOKEN_GROUP_NC:
    case IREE_TOKENIZER_UTIL_REGEX_TOKEN_GROUP_CASE_I:
    case IREE_TOKENIZER_UTIL_REGEX_TOKEN_GROUP_NEG_LA: {
      iree_host_size_t position = tok->position;
      bool lookahead =
          tok->type == IREE_TOKENIZER_UTIL_REGEX_TOKEN_GROUP_NEG_LA;
      if (parser->depth >= IREE_TOKENIZER_UTIL_REGEX_MAX_NESTING_DEPTH) {
        iree_tokenizer_regex_parser_set_error(
            parser, position,
            "maximum nesting depth exceeded (100 levels); simplify pattern");
        return NULL;
      }
      bool outer_case_insensitive = parser->case_insensitive;
      bool case_insensitive =
          outer_case_insensitive ||
          tok->type == IREE_TOKENIZER_UTIL_REGEX_TOKEN_GROUP_CASE_I;
      iree_tokenizer_regex_parser_advance(parser);
      ++parser->depth;
      parser->case_insensitive = case_insensitive;
      iree_tokenizer_regex_ast_node_t* inner =
          iree_tokenizer_regex_parser_parse_alternation(parser);
      parser->case_insensitive = outer_case_insensitive;
      --parser->depth;
      if (!inner) {
        return NULL;
      }
      if (!iree_tokenizer_regex_parser_match(
              parser, IREE_TOKENIZER_UTIL_REGEX_TOKEN_RPAREN)) {
        iree_tokenizer_regex_parser_set_error(
            parser, position,
            lookahead ? "unbalanced parentheses in lookahead"
                      : "unbalanced parentheses");
        return NULL;
      }
      if (!lookahead && inner->type == IREE_TOKENIZER_UTIL_REGEX_AST_EMPTY) {
        return inner;
      }
      iree_tokenizer_regex_ast_node_t* node =
          iree_tokenizer_regex_parser_node_allocate(
              parser,
              lookahead ? IREE_TOKENIZER_UTIL_REGEX_AST_NEG_LOOKAHEAD
                        : IREE_TOKENIZER_UTIL_REGEX_AST_GROUP,
              position);
      if (!node) {
        return NULL;
      }
      node->case_insensitive = case_insensitive;
      if (lookahead) {
        node->data.lookahead_child = inner;
        if (inner->type == IREE_TOKENIZER_UTIL_REGEX_AST_LITERAL) {
          const uint8_t folded = inner->data.literal | 0x20;
          if (inner->case_insensitive && folded >= 'a' && folded <= 'z') {
            node->lookahead.type =
                IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_FOLDED_CHAR;
            node->lookahead.data = folded;
          } else {
            node->lookahead.type = IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_CHAR;
            node->lookahead.data = inner->data.literal;
          }
        } else if (inner->type == IREE_TOKENIZER_UTIL_REGEX_AST_SHORTHAND) {
          node->lookahead.type =
              IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_SHORTHAND;
          node->lookahead.data = inner->data.shorthand;
        } else if (!parser->complex_lookahead) {
          parser->complex_lookahead = node;
        }
      } else {
        node->lookahead = inner->lookahead;
        node->data.group_child = inner;
      }
      return node;
    }

    case IREE_TOKENIZER_UTIL_REGEX_TOKEN_ERROR:
      iree_tokenizer_regex_parser_set_error(parser, tok->position,
                                            tok->value.error_message);
      return NULL;

    default:
      // Not an atom - return NULL to signal end of sequence.
      return NULL;
  }
}

//===----------------------------------------------------------------------===//
// Grammar: quantified
//===----------------------------------------------------------------------===//

// quantified -> atom quantifier?

static iree_tokenizer_regex_ast_node_t*
iree_tokenizer_regex_parser_parse_quantified(
    iree_tokenizer_regex_parser_t* parser) {
  iree_tokenizer_regex_ast_node_t* atom =
      iree_tokenizer_regex_parser_parse_atom(parser);
  if (!atom) {
    return NULL;
  }

  const iree_tokenizer_regex_token_t* tok =
      iree_tokenizer_regex_parser_peek(parser);
  if (tok->type != IREE_TOKENIZER_UTIL_REGEX_TOKEN_QUANTIFIER) {
    return atom;
  }

  // Neither zero copies nor copies of an unconditional empty expression
  // can consume input or impose an assertion. Fold before repeat expansion.
  if (!tok->value.quantifier.max ||
      atom->type == IREE_TOKENIZER_UTIL_REGEX_AST_EMPTY) {
    iree_tokenizer_regex_parser_advance(parser);
    return iree_tokenizer_regex_parser_node_allocate(
        parser, IREE_TOKENIZER_UTIL_REGEX_AST_EMPTY, atom->source_position);
  }

  // Directly quantifying an already quantified group is outside the
  // supported grammar. A compound group can still contain quantified terms.
  if (atom->type == IREE_TOKENIZER_UTIL_REGEX_AST_GROUP &&
      atom->data.group_child->type ==
          IREE_TOKENIZER_UTIL_REGEX_AST_QUANTIFIER) {
    iree_tokenizer_regex_parser_set_error(
        parser, atom->source_position,
        "nested quantifiers like (a+)+ are unsupported");
    return NULL;
  }

  iree_tokenizer_regex_ast_node_t* node =
      iree_tokenizer_regex_parser_node_allocate(
          parser, IREE_TOKENIZER_UTIL_REGEX_AST_QUANTIFIER,
          atom->source_position);
  if (!node) {
    return NULL;
  }
  node->lookahead = atom->lookahead;
  node->data.quantifier.child = atom;
  node->data.quantifier.min = tok->value.quantifier.min;
  node->data.quantifier.max = tok->value.quantifier.max;
  node->data.quantifier.greedy = tok->value.quantifier.greedy;
  iree_tokenizer_regex_parser_advance(parser);
  return node;
}

//===----------------------------------------------------------------------===//
// Grammar: concat
//===----------------------------------------------------------------------===//

// concat -> quantified+

static iree_tokenizer_regex_ast_node_t*
iree_tokenizer_regex_parser_parse_concat(
    iree_tokenizer_regex_parser_t* parser) {
  iree_tokenizer_regex_ast_node_t* first =
      iree_tokenizer_regex_parser_parse_quantified(parser);
  if (!first) {
    if (!iree_status_is_ok(parser->status)) {
      return NULL;
    }
    // An empty sequence is valid, for example at an alternation boundary.
    return iree_tokenizer_regex_parser_node_allocate(
        parser, IREE_TOKENIZER_UTIL_REGEX_AST_EMPTY,
        iree_tokenizer_regex_lexer_position(&parser->lexer));
  }

  // Parse additional items. CONCAT node is allocated lazily only when we
  // actually have multiple items - this avoids wasting arena space when
  // the peek below shows a non-terminator but the subsequent parse fails.
  iree_tokenizer_regex_ast_node_t* concat = NULL;
  while (true) {
    const iree_tokenizer_regex_token_t* tok =
        iree_tokenizer_regex_parser_peek(parser);
    if (tok->type == IREE_TOKENIZER_UTIL_REGEX_TOKEN_EOF ||
        tok->type == IREE_TOKENIZER_UTIL_REGEX_TOKEN_PIPE ||
        tok->type == IREE_TOKENIZER_UTIL_REGEX_TOKEN_RPAREN) {
      break;
    }

    iree_tokenizer_regex_ast_node_t* item =
        iree_tokenizer_regex_parser_parse_quantified(parser);
    if (!item) {
      if (!iree_status_is_ok(parser->status)) {
        return NULL;
      }
      break;
    }

    // Lazy allocation: create CONCAT only when we confirm a second item.
    if (!concat) {
      concat = iree_tokenizer_regex_parser_node_allocate(
          parser, IREE_TOKENIZER_UTIL_REGEX_AST_CONCAT, first->source_position);
      if (!concat) {
        return NULL;
      }
      if (!iree_tokenizer_regex_parser_add_child(parser, concat, first)) {
        return NULL;
      }
    }
    if (!iree_tokenizer_regex_parser_add_child(parser, concat, item)) {
      return NULL;
    }
  }

  // Return a lone term directly. If every term was empty the first
  // already represents the whole sequence.
  if (!concat || !concat->data.compound.child_count) {
    return first;
  }

  // A lookahead terminates a branch. Trailing $ anchors are assertions,
  // so they do not hide the predicate from an enclosing alternation.
  bool at_end = true;
  for (iree_host_size_t i = concat->data.compound.child_count; i > 0; --i) {
    const iree_tokenizer_regex_ast_node_t* child =
        concat->data.compound.children[i - 1];
    if (child->type == IREE_TOKENIZER_UTIL_REGEX_AST_ANCHOR_END) {
      continue;
    }
    if (at_end) {
      concat->lookahead = child->lookahead;
      at_end = false;
    } else if (child->type == IREE_TOKENIZER_UTIL_REGEX_AST_NEG_LOOKAHEAD) {
      iree_tokenizer_regex_parser_set_error(
          parser, child->source_position,
          "negative lookahead must be at end of pattern or branch");
      return NULL;
    }
  }

  return concat;
}

//===----------------------------------------------------------------------===//
// Grammar: alternation
//===----------------------------------------------------------------------===//

// alternation -> concat ('|' concat)*

static iree_tokenizer_regex_ast_node_t*
iree_tokenizer_regex_parser_parse_alternation(
    iree_tokenizer_regex_parser_t* parser) {
  iree_tokenizer_regex_ast_node_t* first =
      iree_tokenizer_regex_parser_parse_concat(parser);
  if (!first) {
    return NULL;
  }

  if (!iree_tokenizer_regex_parser_check(
          parser, IREE_TOKENIZER_UTIL_REGEX_TOKEN_PIPE)) {
    // No alternation.
    return first;
  }

  // Multiple alternatives - create ALTERNATION node.
  iree_tokenizer_regex_ast_node_t* alt =
      iree_tokenizer_regex_parser_node_allocate(
          parser, IREE_TOKENIZER_UTIL_REGEX_AST_ALTERNATION,
          first->source_position);
  if (!alt) {
    return NULL;
  }

  bool all_empty = first->type == IREE_TOKENIZER_UTIL_REGEX_AST_EMPTY;
  alt->lookahead = first->lookahead;
  if (!iree_tokenizer_regex_parser_add_child(parser, alt, first)) {
    return NULL;
  }

  while (iree_tokenizer_regex_parser_match(
      parser, IREE_TOKENIZER_UTIL_REGEX_TOKEN_PIPE)) {
    iree_tokenizer_regex_ast_node_t* branch =
        iree_tokenizer_regex_parser_parse_concat(parser);
    if (!branch) {
      return NULL;
    }
    all_empty &= branch->type == IREE_TOKENIZER_UTIL_REGEX_AST_EMPTY;
    if (branch->lookahead.type != alt->lookahead.type ||
        branch->lookahead.data != alt->lookahead.data) {
      alt->lookahead.type = IREE_TOKENIZER_REGEX_MIXED_LOOKAHEAD;
      alt->lookahead.data = 0;
    }
    if (!iree_tokenizer_regex_parser_add_child(parser, alt, branch)) {
      return NULL;
    }
  }

  return all_empty ? first : alt;
}

//===----------------------------------------------------------------------===//
// Maximal runs
//===----------------------------------------------------------------------===//

// Groups carry no capture state. Case flags already belong to their leaves.
static iree_tokenizer_regex_ast_node_t* iree_tokenizer_regex_ungroup(
    iree_tokenizer_regex_ast_node_t* node) {
  while (node->type == IREE_TOKENIZER_UTIL_REGEX_AST_GROUP) {
    node = node->data.group_child;
  }
  return node;
}

// Compare finite literal sequences term by term, starting at the last byte.
// Every spelling must end at the same positive occurrence count of that
// marker. Variable-length terms may repeat other bytes, but never the marker.
// No spelling can then be a prefix of another, even if the caller enables
// global case folding after parsing.
static bool iree_tokenizer_regex_same_run_unit(
    const iree_tokenizer_regex_ast_node_t* unit,
    const iree_tokenizer_regex_ast_node_t* assertion) {
  if (unit->type != IREE_TOKENIZER_UTIL_REGEX_AST_CONCAT ||
      assertion->type != IREE_TOKENIZER_UTIL_REGEX_AST_CONCAT ||
      unit->data.compound.child_count != assertion->data.compound.child_count) {
    return false;
  }

  uint8_t marker = 0;
  const iree_host_size_t count = unit->data.compound.child_count;
  for (iree_host_size_t i = count; i > 0; --i) {
    const iree_tokenizer_regex_ast_node_t* lhs =
        iree_tokenizer_regex_ungroup(unit->data.compound.children[i - 1]);
    const iree_tokenizer_regex_ast_node_t* rhs =
        iree_tokenizer_regex_ungroup(assertion->data.compound.children[i - 1]);
    uint16_t min = 1, max = 1;
    if (lhs->type == IREE_TOKENIZER_UTIL_REGEX_AST_QUANTIFIER &&
        rhs->type == IREE_TOKENIZER_UTIL_REGEX_AST_QUANTIFIER) {
      min = lhs->data.quantifier.min;
      max = lhs->data.quantifier.max;
      if (!lhs->data.quantifier.greedy || !rhs->data.quantifier.greedy ||
          max == UINT16_MAX || min != rhs->data.quantifier.min ||
          max != rhs->data.quantifier.max) {
        return false;
      }
      lhs = iree_tokenizer_regex_ungroup(lhs->data.quantifier.child);
      rhs = iree_tokenizer_regex_ungroup(rhs->data.quantifier.child);
    }
    if (lhs->type != IREE_TOKENIZER_UTIL_REGEX_AST_LITERAL ||
        rhs->type != IREE_TOKENIZER_UTIL_REGEX_AST_LITERAL ||
        lhs->case_insensitive != rhs->case_insensitive ||
        lhs->data.literal != rhs->data.literal || lhs->data.literal >= 0x80) {
      return false;
    }
    uint8_t byte = lhs->data.literal;
    if (byte >= 'A' && byte <= 'Z') {
      byte += 'a' - 'A';
    }
    if (i == count) {
      if (min == 0 || min != max) {
        return false;
      }
      marker = byte;
    } else if (min != max && byte == marker) {
      return false;
    }
  }
  return true;
}

// A standalone greedy run of a prefix-free unit stops exactly when no next
// unit matches. For example, (?:\r?\n)+(?!\r?\n) can use the run's DFA,
// including its pending CR transition. A suffix or competing branch could
// require backtracking or a branch priority, so only rewrite the entire AST.
static iree_tokenizer_regex_ast_node_t* iree_tokenizer_regex_maximal_run(
    iree_tokenizer_regex_ast_node_t* root,
    const iree_tokenizer_regex_ast_node_t* lookahead) {
  root = iree_tokenizer_regex_ungroup(root);
  if (root->type != IREE_TOKENIZER_UTIL_REGEX_AST_CONCAT ||
      root->data.compound.child_count != 2 ||
      iree_tokenizer_regex_ungroup(root->data.compound.children[1]) !=
          lookahead) {
    return NULL;
  }
  iree_tokenizer_regex_ast_node_t* run =
      iree_tokenizer_regex_ungroup(root->data.compound.children[0]);
  if (run->type != IREE_TOKENIZER_UTIL_REGEX_AST_QUANTIFIER ||
      !run->data.quantifier.greedy || !run->data.quantifier.min ||
      run->data.quantifier.max != UINT16_MAX) {
    return NULL;
  }
  return iree_tokenizer_regex_same_run_unit(
             iree_tokenizer_regex_ungroup(run->data.quantifier.child),
             iree_tokenizer_regex_ungroup(lookahead->data.lookahead_child))
             ? run
             : NULL;
}

//===----------------------------------------------------------------------===//
// Public API
//===----------------------------------------------------------------------===//

iree_status_t iree_tokenizer_regex_parse(
    iree_string_view_t pattern, iree_tokenizer_regex_compile_flags_t flags,
    iree_arena_allocator_t* arena, iree_tokenizer_regex_ast_node_t** out_ast,
    iree_tokenizer_regex_parse_error_t* out_error) {
  if (!arena) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "arena is NULL");
  }
  if (!out_ast) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "out_ast is NULL");
  }
  *out_ast = NULL;

  iree_tokenizer_regex_parser_t parser;
  memset(&parser, 0, sizeof(parser));  // Zeroes status to iree_ok_status().
  iree_tokenizer_regex_lexer_initialize(&parser.lexer, pattern, flags);
  parser.arena = arena;
  parser.case_insensitive = iree_any_bit_set(
      flags, IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_CASE_INSENSITIVE);

  iree_tokenizer_regex_ast_node_t* ast =
      iree_tokenizer_regex_parser_parse_alternation(&parser);

  // Check for any error (syntax or internal).
  if (!iree_status_is_ok(parser.status)) {
    if (out_error) {
      *out_error = parser.error;
    }
    return parser.status;  // Transfer ownership to caller.
  }

  if (!ast) {
    // Should not happen if status is OK - indicates a bug in the parser.
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "parser returned NULL without setting error");
  }

  // Verify we consumed all input.
  if (!iree_tokenizer_regex_parser_check(&parser,
                                         IREE_TOKENIZER_UTIL_REGEX_TOKEN_EOF)) {
    const iree_tokenizer_regex_token_t* tok =
        iree_tokenizer_regex_parser_peek(&parser);
    if (out_error) {
      out_error->position = tok->position;
      out_error->length = tok->length;
      out_error->message = "unexpected token";
    }
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unexpected token at position %zu", tok->position);
  }

  if (parser.complex_lookahead) {
    ast = iree_tokenizer_regex_maximal_run(ast, parser.complex_lookahead);
    if (!ast) {
      iree_host_size_t position = parser.complex_lookahead->source_position;
      const char* message =
          "negative lookahead requires a single literal or shorthand, or "
          "the same literal sequence as a standalone maximal run";
      if (out_error) {
        out_error->position = position;
        out_error->length = 3;
        out_error->message = message;
      }
      return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                              "unsupported pattern at position %zu: %s",
                              position, message);
    }
  }

  *out_ast = ast;
  return iree_ok_status();
}
