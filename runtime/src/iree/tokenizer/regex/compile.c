// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/regex/compile.h"

#include <string.h>

#include "iree/base/internal/arena.h"
#include "iree/tokenizer/regex/internal/ast.h"
#include "iree/tokenizer/regex/internal/dfa.h"
#include "iree/tokenizer/regex/internal/lexer.h"
#include "iree/tokenizer/regex/internal/nfa.h"
#include "iree/tokenizer/regex/internal/parser.h"

//===----------------------------------------------------------------------===//
// Construction budget
//===----------------------------------------------------------------------===//

// The arena and the serialized table coexist until the end of compilation.
// Charge requests at the block allocator, including oversized blocks and
// space abandoned when an array grows. No budget is reserved up front.
#define IREE_TOKENIZER_REGEX_COMPILE_BYTES (32u * 1024u * 1024u)
#define IREE_TOKENIZER_REGEX_NFA_MAX_STATES \
  (IREE_TOKENIZER_REGEX_COMPILE_BYTES /     \
   sizeof(iree_tokenizer_regex_nfa_state_t))

static const char kAllocationLimit[] =
    "regex compilation exceeds the 32 MiB allocation budget";

typedef struct iree_tokenizer_regex_budget_t {
  // Owns all the allocations, including the table returned to the caller.
  iree_allocator_t allocator;
  // Unspent bytes for this invocation.
  iree_host_size_t remaining;
  // Distinguishes a budget refusal from a failure in the caller's allocator.
  bool exhausted;
} iree_tokenizer_regex_budget_t;

static iree_status_t IREE_API_PTR
iree_tokenizer_regex_budget_ctl(void* self, iree_allocator_command_t command,
                                const void* params, void** inout_ptr) {
  iree_tokenizer_regex_budget_t* budget = (iree_tokenizer_regex_budget_t*)self;
  if (command == IREE_ALLOCATOR_COMMAND_MALLOC ||
      command == IREE_ALLOCATOR_COMMAND_CALLOC ||
      command == IREE_ALLOCATOR_COMMAND_REALLOC) {
    const iree_host_size_t size =
        ((const iree_allocator_alloc_params_t*)params)->byte_length;
    if (size > budget->remaining) {
      budget->exhausted = true;
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "%s (%" PRIhsz " bytes requested, %" PRIhsz
                              " remaining)",
                              kAllocationLimit, size, budget->remaining);
    }
    budget->remaining -= size;
  }
  return budget->allocator.ctl(budget->allocator.self, command, params,
                               inout_ptr);
}

//===----------------------------------------------------------------------===//
// Expansion and match length
//===----------------------------------------------------------------------===//

// Lengths count consumed symbols and saturate at the DFA state limit.
// An assertion or an empty class can make a syntactically long arm
// unreachable, so only proven lengths can constrain the final row count.
typedef struct iree_tokenizer_regex_extent_t {
  // Upper bound on emitted states, excluding the initial accept. Includes
  // every lookahead even if the builder can elide it before an end anchor.
  uint32_t states;
  // Shortest accepted length when productive.
  uint32_t shortest;
  // Longest accepted length when productive and finite.
  uint32_t longest;
  // Every arm has a witness and none depends on surrounding input.
  bool productive;
  // All repeats have a finite upper bound.
  bool finite;
  // The entire expression is a conjunction of mandatory zero-width tests.
  bool assertions;
} iree_tokenizer_regex_extent_t;

typedef struct iree_tokenizer_regex_plan_t {
  // Initial accept plus one for each additional ordered terminal path.
  uint32_t branch_count;
  // First resource constraint violated by a live expression.
  iree_tokenizer_regex_compile_error_t error;
} iree_tokenizer_regex_plan_t;

static void iree_tokenizer_regex_plan_error(
    iree_tokenizer_regex_plan_t* plan,
    const iree_tokenizer_regex_ast_node_t* node, const char* message) {
  plan->error = (iree_tokenizer_regex_compile_error_t){
      .position = node->source_position, .length = 1, .message = message};
}

// A single definitely present symbol suffices. ASCII folding only adds bits
// in the second word before negation. Leave ambiguous complements unproved.
static bool iree_tokenizer_regex_class_has_witness(
    const iree_tokenizer_regex_ast_node_t* node) {
  const iree_tokenizer_regex_char_class_t* members = &node->data.char_class;
  if (!members->negated) {
    return members->ascii[0] || members->ascii[1] || members->pseudo_mask ||
           members->range_count;
  }
  return members->ascii[0] != UINT64_MAX ||
         (!node->case_insensitive && members->ascii[1] != UINT64_MAX) ||
         (!members->range_count && members->pseudo_mask != UINT8_MAX);
}

// All these edges consume one ASCII byte and lead to the same continuation.
// Keep lexical case flags local. No guarded or empty arm is absorbed.
static bool iree_tokenizer_regex_combine_literals(
    iree_tokenizer_regex_ast_node_t* node) {
  uint64_t ascii[2] = {0};
  const bool fold = node->data.compound.children[0]->case_insensitive;
  for (iree_host_size_t i = 0; i < node->data.compound.child_count; ++i) {
    const iree_tokenizer_regex_ast_node_t* child =
        node->data.compound.children[i];
    if (child->type != IREE_TOKENIZER_UTIL_REGEX_AST_LITERAL ||
        child->case_insensitive != fold) {
      return false;
    }
    const uint8_t byte = child->data.literal;
    ascii[byte / 64] |= UINT64_C(1) << (byte % 64);
  }
  node->type = IREE_TOKENIZER_UTIL_REGEX_AST_CHAR_CLASS;
  node->case_insensitive = fold;
  memset(&node->data.char_class, 0, sizeof(node->data.char_class));
  memcpy(node->data.char_class.ascii, ascii, sizeof(ascii));
  return true;
}

// Visit each live expression once, after zero counts and maximal runs have
// been reduced. A group has no capture and its leaves already carry its flags.
// Only terminal choices can allocate separate priorities. A repeated
// expression shares its continuation across all copies.
static iree_tokenizer_regex_extent_t iree_tokenizer_regex_plan_node(
    iree_tokenizer_regex_ast_node_t** entry, bool terminal,
    iree_tokenizer_regex_plan_t* plan) {
  while ((*entry)->type == IREE_TOKENIZER_UTIL_REGEX_AST_GROUP) {
    *entry = (*entry)->data.group_child;
  }
  iree_tokenizer_regex_ast_node_t* node = *entry;
  const uint32_t length_limit = IREE_TOKENIZER_UTIL_REGEX_DFA_MAX_STATES;
  iree_tokenizer_regex_extent_t extent = {.productive = true, .finite = true};
  switch (node->type) {
    case IREE_TOKENIZER_UTIL_REGEX_AST_EMPTY:
      return extent;
    case IREE_TOKENIZER_UTIL_REGEX_AST_LITERAL:
    case IREE_TOKENIZER_UTIL_REGEX_AST_DOT:
    case IREE_TOKENIZER_UTIL_REGEX_AST_CHAR_CLASS:
    case IREE_TOKENIZER_UTIL_REGEX_AST_SHORTHAND:
      extent.states = extent.shortest = extent.longest = 1;
      extent.productive =
          node->type != IREE_TOKENIZER_UTIL_REGEX_AST_CHAR_CLASS ||
          iree_tokenizer_regex_class_has_witness(node);
      return extent;
    case IREE_TOKENIZER_UTIL_REGEX_AST_ANCHOR_START:
    case IREE_TOKENIZER_UTIL_REGEX_AST_ANCHOR_END:
    case IREE_TOKENIZER_UTIL_REGEX_AST_NEG_LOOKAHEAD:
      extent.states = 1;
      extent.productive = false;
      extent.assertions = true;
      return extent;
    case IREE_TOKENIZER_UTIL_REGEX_AST_QUANTIFIER: {
      const iree_tokenizer_regex_repeat_t repeat =
          iree_tokenizer_regex_repeat(node);
      const bool once = !repeat.forks && repeat.copies == 1;
      extent = iree_tokenizer_regex_plan_node(&node->data.quantifier.child,
                                              terminal && once, plan);
      // Repeating an assertion at the same position cannot change its
      // result. Keep optional paths and choices with distinct tests intact.
      if (once || (extent.assertions && !repeat.forks)) {
        *entry = node->data.quantifier.child;
        return extent;
      }
      // The largest product is a bounded child times a 16-bit repeat.
      const uint64_t states =
          (uint64_t)extent.states * repeat.copies + repeat.forks;
      extent.states =
          (uint32_t)iree_min(states, IREE_TOKENIZER_REGEX_NFA_MAX_STATES);
      extent.shortest =
          iree_min(node->data.quantifier.min * extent.shortest, length_limit);
      extent.longest = iree_min(repeat.copies * extent.longest, length_limit);
      extent.finite &= !repeat.loop;
      extent.assertions = false;
      break;
    }
    case IREE_TOKENIZER_UTIL_REGEX_AST_ALTERNATION:
    case IREE_TOKENIZER_UTIL_REGEX_AST_CONCAT: {
      const bool choice =
          node->type == IREE_TOKENIZER_UTIL_REGEX_AST_ALTERNATION;
      const iree_host_size_t count = node->data.compound.child_count;
      if (choice &&
          count > IREE_TOKENIZER_UTIL_REGEX_MAX_ALTERNATION_BRANCHES) {
        iree_tokenizer_regex_plan_error(plan, node,
                                        "too many regex alternatives");
        break;
      }
      extent.assertions = !choice;
      if (choice) {
        extent.states = (uint32_t)count - 1;
        extent.shortest = length_limit;
        node->data.compound.ordered =
            terminal &&
            node->lookahead.type == IREE_TOKENIZER_REGEX_MIXED_LOOKAHEAD;
        if (node->data.compound.ordered) {
          plan->branch_count += extent.states;
          if (plan->branch_count >
              IREE_TOKENIZER_UTIL_REGEX_MAX_ALTERNATION_BRANCHES) {
            iree_tokenizer_regex_plan_error(
                plan, node, "too many ordered regex alternatives");
            break;
          }
          extent.states *= 2;  // One fork and one accept per extra arm.
        }
      }
      for (iree_host_size_t i = 0; i < count && !plan->error.message; ++i) {
        iree_tokenizer_regex_extent_t child = iree_tokenizer_regex_plan_node(
            &node->data.compound.children[i],
            terminal && (choice || i + 1 == count), plan);
        extent.states = (uint32_t)iree_min(extent.states + child.states,
                                           IREE_TOKENIZER_REGEX_NFA_MAX_STATES);
        extent.productive &= child.productive;
        extent.finite &= child.finite;
        extent.assertions &= child.assertions;
        if (choice) {
          extent.shortest = iree_min(extent.shortest, child.shortest);
          extent.longest = iree_max(extent.longest, child.longest);
        } else {
          extent.shortest =
              iree_min(extent.shortest + child.shortest, length_limit);
          extent.longest =
              iree_min(extent.longest + child.longest, length_limit);
        }
      }
      if (choice && !plan->error.message &&
          iree_tokenizer_regex_combine_literals(node)) {
        extent.states = 1;
      }
      break;
    }
    case IREE_TOKENIZER_UTIL_REGEX_AST_GROUP:
      IREE_BUILTIN_UNREACHABLE();
  }

  // Every live expression has at least one copy. Reserve the initial
  // accept and retain the innermost source position that crosses the limit.
  if (!plan->error.message &&
      extent.states >= IREE_TOKENIZER_REGEX_NFA_MAX_STATES) {
    iree_tokenizer_regex_plan_error(
        plan, node, "expanded regex exceeds the 32 MiB construction budget");
  }
  return extent;
}

static iree_status_t iree_tokenizer_regex_expand(
    iree_tokenizer_regex_ast_node_t* ast, iree_arena_allocator_t* arena,
    iree_tokenizer_regex_nfa_t* out_nfa,
    iree_tokenizer_regex_compile_error_t* out_error) {
  iree_tokenizer_regex_plan_t plan = {.branch_count = 1};
  const iree_tokenizer_regex_extent_t extent =
      iree_tokenizer_regex_plan_node(&ast, /*terminal=*/true, &plan);
  if (plan.error.message) {
    *out_error = plan.error;
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "%s at byte %" PRIhsz, out_error->message,
                            out_error->position);
  }

  // A shortest accepting walk cannot contain a cycle. Neither can a longest
  // accepting walk in a finite language. Each needs length + 1 distinct rows.
  if (extent.productive &&
      (extent.shortest >= IREE_TOKENIZER_UTIL_REGEX_DFA_MAX_STATES ||
       (extent.finite &&
        extent.longest >= IREE_TOKENIZER_UTIL_REGEX_DFA_MAX_STATES))) {
    out_error->position = ast->source_position;
    out_error->message = "match length requires too many DFA states";
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "%s (%d max)",
                            out_error->message,
                            IREE_TOKENIZER_UTIL_REGEX_DFA_MAX_STATES);
  }

  out_nfa->state_capacity = extent.states + 1;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, out_nfa->state_capacity,
                                                 sizeof(*out_nfa->states),
                                                 (void**)&out_nfa->states));
  iree_tokenizer_regex_nfa_build(ast, out_nfa);
  IREE_ASSERT_EQ(out_nfa->branch_count, plan.branch_count);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Compilation Pipeline
//===----------------------------------------------------------------------===//

static iree_status_t iree_tokenizer_regex_compile_tables(
    iree_string_view_t pattern, iree_tokenizer_regex_compile_flags_t flags,
    iree_allocator_t allocator, uint8_t** out_dfa_data,
    iree_host_size_t* out_dfa_size, iree_tokenizer_regex_dfa_t* out_dfa,
    iree_tokenizer_regex_compile_error_t* out_error) {
  IREE_ASSERT_ARGUMENT(out_dfa_data);
  IREE_ASSERT_ARGUMENT(out_dfa_size);
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, (int64_t)pattern.size);

  *out_dfa_data = NULL;
  *out_dfa_size = 0;
  iree_tokenizer_regex_compile_error_t error = {0};
  if (pattern.size == 0 || !pattern.data) {
    error.message = pattern.size == 0 ? "empty pattern not allowed"
                                      : "non-empty pattern requires data";
    if (out_error) {
      *out_error = error;
    }
    IREE_RETURN_AND_END_ZONE(z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                                  "%s", error.message));
  }

  iree_tokenizer_regex_budget_t budget = {
      .allocator = allocator, .remaining = IREE_TOKENIZER_REGEX_COMPILE_BYTES};
  const iree_allocator_t budget_allocator = {
      .self = &budget,
      .ctl = allocator.ctl ? iree_tokenizer_regex_budget_ctl : NULL};
  iree_arena_block_pool_t block_pool;
  iree_arena_block_pool_initialize(/*block_size=*/16384, budget_allocator,
                                   &block_pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool, &arena);

  iree_tokenizer_regex_ast_node_t* ast = NULL;
  iree_tokenizer_regex_parse_error_t parse_error = {0};
  iree_status_t status =
      iree_tokenizer_regex_parse(pattern, flags, &arena, &ast, &parse_error);
  if (!iree_status_is_ok(status)) {
    error.position = parse_error.position;
    error.length = parse_error.length;
    error.message =
        parse_error.message ? parse_error.message : "AST construction failed";
  }

  iree_tokenizer_regex_nfa_t nfa = {0};
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_regex_expand(ast, &arena, &nfa, &error);
    if (!iree_status_is_ok(status) && !error.message) {
      error.message = "NFA construction failed";
    }
  }

  iree_tokenizer_regex_dfa_build_t dfa = {0};
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_regex_dfa_build(&nfa, &arena, &dfa);
    if (!iree_status_is_ok(status)) {
      error.message = "DFA construction failed";
    }
  }

  // The initial row owns the first slice of the interval table.
  if (iree_status_is_ok(status)) {
    error.message = iree_tokenizer_regex_start_error(
        &dfa.start->row, &dfa.unanchored_start->row, dfa.ranges,
        dfa.start->range_limit);
    if (error.message) {
      status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "%s", error.message);
    }
  }

  // The optional view points into the final allocation. Nothing in the
  // arena or the budget allocator escapes with it.
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_regex_dfa_serialize(
        &dfa, budget_allocator, out_dfa_data, out_dfa_size, out_dfa);
    if (!iree_status_is_ok(status)) {
      error.message = "DFA serialization failed";
    }
  }
  if (budget.exhausted) {
    status =
        iree_status_annotate(status, iree_make_cstring_view(error.message));
    error.message = kAllocationLimit;
  }
  if (out_error) {
    *out_error = error;
  }

  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&block_pool);

  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t iree_tokenizer_regex_compile(
    iree_string_view_t pattern, iree_tokenizer_regex_compile_flags_t flags,
    iree_allocator_t allocator, uint8_t** out_dfa_data,
    iree_host_size_t* out_dfa_size,
    iree_tokenizer_regex_compile_error_t* out_error) {
  return iree_tokenizer_regex_compile_tables(pattern, flags, allocator,
                                             out_dfa_data, out_dfa_size,
                                             /*out_dfa=*/NULL, out_error);
}

iree_status_t iree_tokenizer_regex_compile_and_load(
    iree_string_view_t pattern, iree_tokenizer_regex_compile_flags_t flags,
    iree_allocator_t allocator, iree_tokenizer_regex_dfa_t* out_dfa,
    uint8_t** out_dfa_storage,
    iree_tokenizer_regex_compile_error_t* out_error) {
  IREE_ASSERT_ARGUMENT(out_dfa);
  memset(out_dfa, 0, sizeof(*out_dfa));
  iree_host_size_t size = 0;
  return iree_tokenizer_regex_compile_tables(
      pattern, flags, allocator, out_dfa_storage, &size, out_dfa, out_error);
}

//===----------------------------------------------------------------------===//
// Composition of isolated splits
//===----------------------------------------------------------------------===//

// Each set spans two 64-bit words of ASCII and one of Unicode categories.
typedef struct iree_tokenizer_regex_alphabet_t {
  // Consumed or overridden columns, including interior symbols of a match.
  uint64_t columns[3];
  // Columns that can take a nonaccepting row into an accepting row.
  uint64_t accepting[3];
  // Whether ending a span can change a decision ($ or lookahead).
  bool conditional;
} iree_tokenizer_regex_alphabet_t;

static IREE_ATTRIBUTE_COLD bool iree_tokenizer_regex_split_alphabet(
    const iree_tokenizer_regex_dfa_t* dfa,
    iree_tokenizer_regex_alphabet_t* alphabet) {
  const iree_tokenizer_regex_dfa_header_t* header = dfa->header;
  // Row zero must apply everywhere and be private to the start of a match.
  // An edge back to it would let one pattern continue in the other.
  if (header->start_state || header->unanchored_start_state ||
      (header->flags & IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_ANCHORED) ||
      iree_tokenizer_regex_dfa_is_accepting(dfa, 0)) {
    return false;
  }
  memset(alphabet, 0, sizeof(*alphabet));
  for (uint16_t i = 0; i < header->num_states; ++i) {
    const iree_tokenizer_regex_dfa_row_t* row = &dfa->rows[i];
    const bool accepting = iree_tokenizer_regex_dfa_is_accepting(dfa, i);
    alphabet->conditional |= row->fallback_branch != row->end_branch;
    for (uint32_t c = 0; c < IREE_TOKENIZER_UTIL_REGEX_COLUMN_COUNT; ++c) {
      const uint16_t target = row->transitions[c];
      if (target == 0) {
        return false;
      }
      if (target < IREE_TOKENIZER_UTIL_REGEX_SPAN_END) {
        const uint64_t bit = UINT64_C(1) << (c % 64);
        alphabet->columns[c / 64] |= bit;
        if (!accepting && iree_tokenizer_regex_dfa_is_accepting(dfa, target)) {
          alphabet->accepting[c / 64] |= bit;
        }
      }
    }
    if (!dfa->ranges) {
      continue;
    }
    for (uint32_t j = dfa->range_indices[i]; j < dfa->range_indices[i + 1];
         ++j) {
      const iree_tokenizer_regex_dfa_range_transition_t* range =
          &dfa->ranges[j];
      // Even exclusions override the dense columns of a shared start row.
      const uint8_t categories =
          iree_tokenizer_regex_range_categories(range->start, range->end);
      alphabet->columns[2] |= categories;
      for (uint32_t c = 0; c < IREE_TOKENIZER_UTIL_REGEX_PSEUDO_COUNT; ++c) {
        const uint16_t target = range->targets[c];
        if (target == 0) {
          return false;
        }
        if (!accepting && target < IREE_TOKENIZER_UTIL_REGEX_SPAN_END &&
            iree_tokenizer_regex_dfa_is_accepting(dfa, target)) {
          alphabet->accepting[2] |= categories & (1u << c);
        }
      }
    }
  }
  return true;
}

static bool iree_tokenizer_regex_disjoint(const uint64_t a[3],
                                          const uint64_t b[3]) {
  return !(a[0] & b[0]) && !(a[1] & b[1]) && !(a[2] & b[2]);
}

// A match must begin at every occurrence of these columns outside a match.
// For example, [0-9]{1,3} covers digits, but [0-9]{2,3} leaves single digits
// in its gaps. Exact intervals can also leave holes in a category.
static bool iree_tokenizer_regex_covers_alphabet(
    const iree_tokenizer_regex_dfa_t* dfa, const uint64_t columns[3]) {
  if (dfa->ranges) {
    return false;
  }
  for (uint32_t c = 0; c < IREE_TOKENIZER_UTIL_REGEX_COLUMN_COUNT; ++c) {
    if (columns[c / 64] & (UINT64_C(1) << (c % 64))) {
      const uint16_t target = dfa->rows[0].transitions[c];
      if (target == IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION ||
          !iree_tokenizer_regex_dfa_is_accepting(dfa, target)) {
        return false;
      }
    }
  }
  return true;
}

// Independent splits with disjoint alphabets commute. Prefer moving a
// covering split past them so its short matches can bypass a later matcher.
// Every match of that matcher must enter an accepting row at least once.
// If this takes a column outside the covered alphabet, it can only split
// the earlier matcher's gaps. Within those gaps its transitions are intact.
static iree_host_size_t iree_tokenizer_regex_split_partner(
    const iree_tokenizer_regex_dfa_t* const* patterns,
    iree_host_size_t pattern_count) {
  iree_tokenizer_regex_alphabet_t first;
  if (pattern_count < 2 ||
      !iree_tokenizer_regex_split_alphabet(patterns[0], &first) ||
      first.conditional) {
    return 0;
  }
  const bool covers =
      iree_tokenizer_regex_covers_alphabet(patterns[0], first.columns);
  iree_host_size_t partner = 0;
  for (iree_host_size_t i = 1; i < pattern_count; ++i) {
    iree_tokenizer_regex_alphabet_t next;
    if (!iree_tokenizer_regex_split_alphabet(patterns[i], &next)) {
      break;
    }
    if (!next.conditional &&
        iree_tokenizer_regex_disjoint(first.columns, next.columns)) {
      partner = 1;
      if (covers) {
        continue;
      }
    } else if (covers &&
               iree_tokenizer_regex_disjoint(first.columns, next.accepting)) {
      partner = i;
    }
    break;
  }
  return partner;
}

// The first pattern has priority at a shared start. Stop the second
// pattern before that same symbol, resolving any lookahead as at EOF.
// For disjoint patterns all those edges are already dead.
static void iree_tokenizer_regex_remap_transitions(uint32_t count,
                                                   const uint16_t* starts,
                                                   uint32_t offset, bool shared,
                                                   uint16_t stop,
                                                   uint16_t* targets) {
  for (uint32_t i = 0; i < count; ++i) {
    if (starts[i] != IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION) {
      targets[i] = shared ? starts[i] : stop;
    } else if (targets[i] < IREE_TOKENIZER_UTIL_REGEX_SPAN_END) {
      targets[i] = (uint16_t)(targets[i] + offset);
    }
  }
}

IREE_ATTRIBUTE_COLD iree_status_t iree_tokenizer_regex_try_combine_isolated(
    const iree_tokenizer_regex_dfa_t* const* patterns,
    iree_host_size_t pattern_count, iree_allocator_t allocator,
    iree_host_size_t* out_partner, iree_tokenizer_regex_dfa_t* out_dfa,
    uint8_t** out_dfa_storage) {
  *out_partner = 0;
  memset(out_dfa, 0, sizeof(*out_dfa));
  *out_dfa_storage = NULL;

  const iree_host_size_t partner =
      iree_tokenizer_regex_split_partner(patterns, pattern_count);
  if (!partner) {
    return iree_ok_status();
  }
  const iree_tokenizer_regex_dfa_t* first = patterns[0];
  const iree_tokenizer_regex_dfa_t* second = patterns[partner];

  // The combined table needs one start row and both sets of continuations.
  const uint32_t first_count = first->header->num_states;
  const uint32_t second_count = second->header->num_states;
  const uint32_t offset = first_count - 1;
  const uint32_t count = offset + second_count;
  if (count > IREE_TOKENIZER_UTIL_REGEX_DFA_MAX_STATES) {
    return iree_ok_status();
  }
  const iree_tokenizer_regex_dfa_flags_t flags =
      first->header->flags | second->header->flags;
  const iree_tokenizer_regex_dfa_layout_t layout =
      iree_tokenizer_regex_dfa_layout((uint16_t)count, flags);
  const uint32_t first_ranges =
      first->ranges ? first->range_indices[first_count] : 0;
  const uint32_t second_ranges =
      second->ranges ? second->range_indices[second_count] : 0;
  const uint64_t size =
      layout.ranges +
      ((uint64_t)first_ranges + second_ranges) * sizeof(*first->ranges);
  if (size > IREE_TOKENIZER_REGEX_COMPILE_BYTES) {
    return iree_ok_status();
  }

  uint8_t* data = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(allocator, (iree_host_size_t)size, (void**)&data));
  iree_tokenizer_regex_dfa_header_t* header =
      (iree_tokenizer_regex_dfa_header_t*)data;
  *header = *first->header;
  header->flags = flags;
  header->num_states = (uint16_t)count;
  header->num_accepting += second->header->num_accepting;
  // The first symbol selects one pattern. Its priorities never compete
  // with the other's, so all branch indices remain local to that pattern.
  header->num_branches =
      iree_max(first->header->num_branches, second->header->num_branches);
  iree_tokenizer_regex_dfa_row_t* rows =
      (iree_tokenizer_regex_dfa_row_t*)(header + 1);
  uint32_t* indices = first_ranges || second_ranges
                          ? (uint32_t*)(data + layout.range_indices)
                          : NULL;
  iree_tokenizer_regex_dfa_range_transition_t* ranges =
      indices
          ? (iree_tokenizer_regex_dfa_range_transition_t*)(data + layout.ranges)
          : NULL;

  // Emit each row with its Unicode intervals. Both inputs contribute to
  // row zero. Only the second pattern's private states change numbers.
  uint32_t i = 0, j = 0;
  for (uint32_t state = 0; state < count; ++state) {
    uint32_t first_end = i, second_end = j;
    uint16_t stop = IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION;
    if (state < first_count) {
      rows[state] = first->rows[state];
      if (first_ranges) {
        first_end = first->range_indices[state + 1];
      }
    }
    if (!state || state >= first_count) {
      const uint32_t source = state ? state - offset : 0;
      const iree_tokenizer_regex_dfa_row_t* row = &second->rows[source];
      rows[state] = *row;
      if (!state) {
        rows[0].live_branch =
            iree_min(first->rows[0].live_branch, row->live_branch);
      } else if (row->end_branch != row->fallback_branch) {
        stop = IREE_TOKENIZER_UTIL_REGEX_SPAN_END;
      }
      iree_tokenizer_regex_remap_transitions(
          IREE_TOKENIZER_UTIL_REGEX_COLUMN_COUNT, first->rows[0].transitions,
          offset, state == 0, stop, rows[state].transitions);
      if (second_ranges) {
        second_end = second->range_indices[source + 1];
      }
    }
    // Only disjoint splits can both contribute intervals to the shared
    // row. For ordered splits the first pattern is dense, so apply its
    // priority to each exact override from the second as well.
    while (i < first_end || j < second_end) {
      iree_tokenizer_regex_dfa_range_transition_t* range = &ranges[i + j];
      if (j == second_end ||
          (i < first_end && first->ranges[i].start < second->ranges[j].start)) {
        *range = first->ranges[i++];
      } else {
        *range = second->ranges[j++];
        iree_tokenizer_regex_remap_transitions(
            IREE_TOKENIZER_UTIL_REGEX_PSEUDO_COUNT,
            first->rows[0].transitions + 0x80, offset, state == 0, stop,
            range->targets);
      }
    }
    if (indices) {
      indices[state + 1] = i + j;
    }
  }
  *out_dfa = (iree_tokenizer_regex_dfa_t){.header = header,
                                          .rows = rows,
                                          .range_indices = indices,
                                          .ranges = ranges};
  iree_tokenizer_regex_dfa_prepare(out_dfa);
  *out_partner = partner;
  *out_dfa_storage = data;
  return iree_ok_status();
}
