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

iree_status_t iree_tokenizer_regex_compile(
    iree_string_view_t pattern, iree_tokenizer_regex_compile_flags_t flags,
    iree_allocator_t allocator, uint8_t** out_dfa_data,
    iree_host_size_t* out_dfa_size,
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
  iree_status_t status = iree_tokenizer_regex_parse(
      pattern,
      (flags & IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_CASE_INSENSITIVE) != 0,
      &arena, &ast, &parse_error);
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

  // Only the bytes escape this call. The caller frees them directly through
  // the same allocator to which the budget forwarded the allocation.
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_regex_dfa_serialize(&dfa, budget_allocator,
                                                out_dfa_data, out_dfa_size);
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

iree_status_t iree_tokenizer_regex_compile_and_load(
    iree_string_view_t pattern, iree_tokenizer_regex_compile_flags_t flags,
    iree_allocator_t allocator, iree_tokenizer_regex_dfa_t* out_dfa,
    uint8_t** out_dfa_storage,
    iree_tokenizer_regex_compile_error_t* out_error) {
  IREE_ASSERT_ARGUMENT(out_dfa);
  IREE_ASSERT_ARGUMENT(out_dfa_storage);

  *out_dfa_storage = NULL;
  memset(out_dfa, 0, sizeof(*out_dfa));

  // Compile.
  uint8_t* dfa_data = NULL;
  iree_host_size_t dfa_size = 0;
  IREE_RETURN_IF_ERROR(iree_tokenizer_regex_compile(
      pattern, flags, allocator, &dfa_data, &dfa_size, out_error));

  // Load.
  iree_status_t status = iree_tokenizer_regex_dfa_load(
      iree_make_const_byte_span(dfa_data, dfa_size), out_dfa);
  if (!iree_status_is_ok(status)) {
    if (out_error) {
      out_error->message = "DFA loading failed";
    }
    memset(out_dfa, 0, sizeof(*out_dfa));
    iree_allocator_free(allocator, dfa_data);
    return status;
  }

  *out_dfa_storage = dfa_data;
  return iree_ok_status();
}
