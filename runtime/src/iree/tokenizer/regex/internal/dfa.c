// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/regex/internal/dfa.h"

#include <string.h>

#include "iree/base/internal/math.h"
#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/regex/internal/lexer.h"

//===----------------------------------------------------------------------===//
// NFA State Set Operations
//===----------------------------------------------------------------------===//

static iree_status_t iree_tokenizer_regex_nfa_state_set_init(
    iree_arena_allocator_t* arena, uint32_t nfa_state_count,
    iree_tokenizer_regex_nfa_state_set_t* out_set) {
  out_set->capacity = 1 + (nfa_state_count - 1) / 64;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      arena, out_set->capacity * sizeof(uint64_t), (void**)&out_set->bits));
  memset(out_set->bits, 0, out_set->capacity * sizeof(uint64_t));
  return iree_ok_status();
}

static void iree_tokenizer_regex_nfa_state_set_clear(
    iree_tokenizer_regex_nfa_state_set_t* set) {
  memset(set->bits, 0, set->capacity * sizeof(uint64_t));
}

static void iree_tokenizer_regex_nfa_state_set_add(
    iree_tokenizer_regex_nfa_state_set_t* set, uint32_t state_id) {
  set->bits[state_id / 64] |= 1ULL << (state_id % 64);
}

static bool iree_tokenizer_regex_nfa_state_set_contains(
    const iree_tokenizer_regex_nfa_state_set_t* set, uint32_t state_id) {
  return (set->bits[state_id / 64] & (1ULL << (state_id % 64))) != 0;
}

static bool iree_tokenizer_regex_nfa_state_set_equals(
    const iree_tokenizer_regex_nfa_state_set_t* a,
    const iree_tokenizer_regex_nfa_state_set_t* b) {
  return memcmp(a->bits, b->bits, a->capacity * sizeof(uint64_t)) == 0;
}

static void iree_tokenizer_regex_nfa_state_set_copy(
    iree_tokenizer_regex_nfa_state_set_t* dst,
    const iree_tokenizer_regex_nfa_state_set_t* src) {
  memcpy(dst->bits, src->bits, src->capacity * sizeof(uint64_t));
}

// FNV-1a hash for state sets.
static uint64_t iree_tokenizer_regex_nfa_state_set_hash(
    const iree_tokenizer_regex_nfa_state_set_t* set) {
  uint64_t hash = 14695981039346656037ULL;  // FNV offset basis
  const uint8_t* bytes = (const uint8_t*)set->bits;
  iree_host_size_t byte_count = set->capacity * sizeof(uint64_t);
  for (iree_host_size_t i = 0; i < byte_count; ++i) {
    hash ^= bytes[i];
    hash *= 1099511628211ULL;  // FNV prime
  }
  return hash;
}

//===----------------------------------------------------------------------===//
// Epsilon Closure
//===----------------------------------------------------------------------===//

// A closure may traverse ^ only at the initial position and $ only when
// checking acceptance at the end of the input.
enum iree_tokenizer_regex_closure_flag_bits_e {
  IREE_TOKENIZER_REGEX_CLOSURE_START = 1u << 0,
  IREE_TOKENIZER_REGEX_CLOSURE_END = 1u << 1,
  IREE_TOKENIZER_REGEX_CLOSURE_LOOKAHEAD = 1u << 2,
};

static void iree_tokenizer_regex_enqueue(
    const iree_tokenizer_regex_nfa_state_t* successor,
    iree_tokenizer_regex_nfa_state_set_t* visited, uint32_t* worklist,
    uint32_t* tail) {
  if (!iree_tokenizer_regex_nfa_state_set_contains(visited, successor->id)) {
    iree_tokenizer_regex_nfa_state_set_add(visited, successor->id);
    worklist[(*tail)++] = successor->id;
  }
}

// Close the entire union of destinations. Marking a state on enqueue
// bounds the workspace to one entry per NFA state, even with cycles or
// multiple edges leading to the same destination.
static uint8_t iree_tokenizer_regex_epsilon_closure(
    const iree_tokenizer_regex_nfa_t* nfa,
    const iree_tokenizer_regex_nfa_state_set_t* input, uint32_t flags,
    uint32_t* worklist, iree_tokenizer_regex_nfa_state_set_t* output) {
  iree_tokenizer_regex_nfa_state_set_copy(output, input);
  uint32_t tail = 0;
  for (uint32_t i = 0; i < input->capacity; ++i) {
    uint64_t bits = input->bits[i];
    while (bits) {
      worklist[tail++] = 64 * i + iree_math_count_trailing_zeros_u64(bits);
      bits &= bits - 1;
    }
  }

  uint8_t branch = IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH;
  for (uint32_t head = 0; head < tail; ++head) {
    const iree_tokenizer_regex_nfa_state_t* state =
        &nfa->states[worklist[head]];
    switch (state->type) {
      case IREE_TOKENIZER_UTIL_REGEX_NFA_EPSILON:
        iree_tokenizer_regex_enqueue(state->data.epsilon.out1, output, worklist,
                                     &tail);
        iree_tokenizer_regex_enqueue(state->data.epsilon.out2, output, worklist,
                                     &tail);
        break;
      case IREE_TOKENIZER_UTIL_REGEX_NFA_ANCHOR_START:
        if (flags & IREE_TOKENIZER_REGEX_CLOSURE_START) {
          iree_tokenizer_regex_enqueue(state->data.anchor_out, output, worklist,
                                       &tail);
        }
        break;
      case IREE_TOKENIZER_UTIL_REGEX_NFA_ANCHOR_END:
        if (flags & IREE_TOKENIZER_REGEX_CLOSURE_END) {
          iree_tokenizer_regex_enqueue(state->data.anchor_out, output, worklist,
                                       &tail);
        }
        break;
      case IREE_TOKENIZER_UTIL_REGEX_NFA_LOOKAHEAD:
        if (flags & IREE_TOKENIZER_REGEX_CLOSURE_LOOKAHEAD) {
          iree_tokenizer_regex_enqueue(state->data.lookahead.out, output,
                                       worklist, &tail);
        }
        break;
      case IREE_TOKENIZER_UTIL_REGEX_NFA_ACCEPT:
        branch = iree_min(branch, state->first_branch);
        break;
      case IREE_TOKENIZER_UTIL_REGEX_NFA_MATCH_CLASS:
        break;
    }
  }
  return branch;
}

//===----------------------------------------------------------------------===//
// DFA State Management
//===----------------------------------------------------------------------===//

// Hash table bucket for state set deduplication.
typedef struct iree_tokenizer_regex_dfa_state_bucket_t {
  iree_tokenizer_regex_dfa_state_t* state;
  struct iree_tokenizer_regex_dfa_state_bucket_t* next;
} iree_tokenizer_regex_dfa_state_bucket_t;

// Hash table for finding existing DFA states by NFA state set.
typedef struct iree_tokenizer_regex_dfa_state_map_t {
  iree_tokenizer_regex_dfa_state_bucket_t** buckets;
  uint32_t bucket_count;
  uint32_t state_count;
  iree_arena_allocator_t* arena;
} iree_tokenizer_regex_dfa_state_map_t;

static iree_status_t iree_tokenizer_regex_dfa_state_map_init(
    iree_arena_allocator_t* arena, uint32_t bucket_count,
    iree_tokenizer_regex_dfa_state_map_t* out_map) {
  out_map->bucket_count = bucket_count;
  out_map->state_count = 0;
  out_map->arena = arena;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      arena, bucket_count * sizeof(iree_tokenizer_regex_dfa_state_bucket_t*),
      (void**)&out_map->buckets));
  memset(out_map->buckets, 0,
         bucket_count * sizeof(iree_tokenizer_regex_dfa_state_bucket_t*));
  return iree_ok_status();
}

// Resizes the hash table to the given bucket count.
// Old bucket array is abandoned (arena handles deallocation).
static iree_status_t iree_tokenizer_regex_dfa_state_map_resize(
    iree_tokenizer_regex_dfa_state_map_t* map, uint32_t new_bucket_count) {
  iree_tokenizer_regex_dfa_state_bucket_t** new_buckets;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      map->arena,
      new_bucket_count * sizeof(iree_tokenizer_regex_dfa_state_bucket_t*),
      (void**)&new_buckets));
  memset(new_buckets, 0,
         new_bucket_count * sizeof(iree_tokenizer_regex_dfa_state_bucket_t*));

  // Rehash all entries from old buckets.
  for (uint32_t i = 0; i < map->bucket_count; ++i) {
    iree_tokenizer_regex_dfa_state_bucket_t* bucket = map->buckets[i];
    while (bucket) {
      iree_tokenizer_regex_dfa_state_bucket_t* next = bucket->next;
      uint64_t hash =
          iree_tokenizer_regex_nfa_state_set_hash(&bucket->state->nfa_states);
      uint32_t new_index = hash % new_bucket_count;
      bucket->next = new_buckets[new_index];
      new_buckets[new_index] = bucket;
      bucket = next;
    }
  }

  map->buckets = new_buckets;
  map->bucket_count = new_bucket_count;
  return iree_ok_status();
}

static iree_tokenizer_regex_dfa_state_t*
iree_tokenizer_regex_dfa_state_map_find(
    iree_tokenizer_regex_dfa_state_map_t* map,
    const iree_tokenizer_regex_nfa_state_set_t* nfa_states) {
  uint64_t hash = iree_tokenizer_regex_nfa_state_set_hash(nfa_states);
  uint32_t bucket_idx = hash % map->bucket_count;

  iree_tokenizer_regex_dfa_state_bucket_t* bucket = map->buckets[bucket_idx];
  while (bucket) {
    if (iree_tokenizer_regex_nfa_state_set_equals(&bucket->state->nfa_states,
                                                  nfa_states)) {
      return bucket->state;
    }
    bucket = bucket->next;
  }
  return NULL;
}

static iree_status_t iree_tokenizer_regex_dfa_state_map_insert(
    iree_tokenizer_regex_dfa_state_map_t* map,
    iree_tokenizer_regex_dfa_state_t* state) {
  // Resize if load factor exceeds 0.75 (state_count * 4 > bucket_count * 3).
  if (map->state_count * 4 > map->bucket_count * 3) {
    IREE_RETURN_IF_ERROR(
        iree_tokenizer_regex_dfa_state_map_resize(map, map->bucket_count * 2));
  }

  uint64_t hash = iree_tokenizer_regex_nfa_state_set_hash(&state->nfa_states);
  uint32_t bucket_idx = hash % map->bucket_count;

  iree_tokenizer_regex_dfa_state_bucket_t* new_bucket;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      map->arena, sizeof(iree_tokenizer_regex_dfa_state_bucket_t),
      (void**)&new_bucket));
  new_bucket->state = state;
  new_bucket->next = map->buckets[bucket_idx];
  map->buckets[bucket_idx] = new_bucket;
  ++map->state_count;
  return iree_ok_status();
}

// Creates a new DFA state with the given NFA state set.
static iree_status_t iree_tokenizer_regex_dfa_state_allocate(
    iree_arena_allocator_t* arena,
    const iree_tokenizer_regex_nfa_state_set_t* nfa_states, uint16_t id,
    iree_tokenizer_regex_dfa_state_t** out_state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_regex_dfa_state_t* state;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_arena_allocate(arena, sizeof(iree_tokenizer_regex_dfa_state_t),
                              (void**)&state));

  memset(state, 0, sizeof(*state));
  state->id = id;
  memset(state->row.transitions, 0xFF, sizeof(state->row.transitions));

  state->nfa_states.capacity = nfa_states->capacity;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_arena_allocate(arena, nfa_states->capacity * sizeof(uint64_t),
                              (void**)&state->nfa_states.bits));
  iree_tokenizer_regex_nfa_state_set_copy(&state->nfa_states, nfa_states);

  *out_state = state;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Subset Construction
//===----------------------------------------------------------------------===//

// A consuming edge of the current DFA state.
typedef struct iree_tokenizer_regex_edge_t {
  // Class and destination borrowed from the NFA.
  const iree_tokenizer_regex_nfa_state_t* state;
  // Matching symbols within the current ASCII word or Unicode interval.
  uint64_t symbols;
} iree_tokenizer_regex_edge_t;

// Reusable scratch for subset construction, independent of the width of a
// Unicode interval and bounded by the NFA size.
typedef struct iree_tokenizer_regex_subset_t {
  // Immutable predicates and epsilon edges.
  const iree_tokenizer_regex_nfa_t* nfa;
  // DFA under construction.
  iree_tokenizer_regex_dfa_build_t* dfa;
  // Interned closures.
  iree_tokenizer_regex_dfa_state_map_t map;
  // Consuming edges of the current state.
  iree_tokenizer_regex_edge_t* edges;
  // Number of populated edges.
  uint32_t edge_count;
  // First edge reached only after a negative lookahead succeeds.
  uint32_t conditional_begin;
  // Symbols excluded on those edges, if any.
  iree_tokenizer_regex_char_class_t excluded;
  // Destinations reached by one input symbol.
  iree_tokenizer_regex_nfa_state_set_t move;
  // Scratch for interning moves and resolving assertions.
  iree_tokenizer_regex_nfa_state_set_t closure;
  // One slot for each NFA state visited during closure.
  uint32_t* worklist;
} iree_tokenizer_regex_subset_t;

// Intern the closure with $ and lookahead blocked. Its earliest acceptance
// is unconditional, even if other paths have outstanding assertions.
static iree_status_t iree_tokenizer_regex_intern_move(
    iree_tokenizer_regex_subset_t* subset, uint32_t flags,
    iree_tokenizer_regex_dfa_state_t** out_state) {
  const iree_tokenizer_regex_nfa_t* nfa = subset->nfa;
  iree_tokenizer_regex_dfa_build_t* dfa = subset->dfa;
  uint8_t accept = iree_tokenizer_regex_epsilon_closure(
      nfa, &subset->move, flags, subset->worklist, &subset->closure);
  iree_tokenizer_regex_dfa_state_t* state =
      iree_tokenizer_regex_dfa_state_map_find(&subset->map, &subset->closure);
  if (!state) {
    if (dfa->state_count >= IREE_TOKENIZER_UTIL_REGEX_DFA_MAX_STATES) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "DFA state limit exceeded (%d max)",
                              IREE_TOKENIZER_UTIL_REGEX_DFA_MAX_STATES);
    }
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        dfa->arena, dfa->state_count, dfa->state_count + 1,
        sizeof(*dfa->states), &dfa->state_capacity, (void**)&dfa->states));
    IREE_RETURN_IF_ERROR(iree_tokenizer_regex_dfa_state_allocate(
        dfa->arena, &subset->closure, (uint16_t)dfa->state_count, &state));
    state->row.fallback_branch = accept;
    // A lookahead may conceal ^ until the row is expanded. Even when
    // the ordinary closure is identical, an anchored start is unique to
    // position zero and must not be reused by later moves.
    if (!nfa->has_start_anchor ||
        !(flags & IREE_TOKENIZER_REGEX_CLOSURE_START)) {
      IREE_RETURN_IF_ERROR(
          iree_tokenizer_regex_dfa_state_map_insert(&subset->map, state));
    }
    dfa->states[dfa->state_count++] = state;
  }
  *out_state = state;
  return iree_ok_status();
}

// Partition up to 64 input symbols by the set of consuming edges they
// satisfy. Symbols that agree on every predicate share one closure. A
// symbol satisfying no predicates keeps its initial NO_TRANSITION.
static iree_status_t iree_tokenizer_regex_build_transitions(
    iree_tokenizer_regex_subset_t* subset, uint64_t symbols,
    uint16_t* targets) {
  iree_status_t status = iree_ok_status();
  while (symbols && iree_status_is_ok(status)) {
    const uint64_t first = symbols & (~symbols + 1);
    uint64_t equivalent = symbols;
    iree_tokenizer_regex_nfa_state_set_clear(&subset->move);
    for (uint32_t i = 0; i < subset->edge_count; ++i) {
      const iree_tokenizer_regex_edge_t* edge = &subset->edges[i];
      if (edge->symbols & first) {
        equivalent &= edge->symbols;
        iree_tokenizer_regex_nfa_state_set_add(
            &subset->move, edge->state->data.match_class.out->id);
      } else {
        equivalent &= ~edge->symbols;
      }
    }
    symbols &= ~equivalent;
    iree_tokenizer_regex_dfa_state_t* target = NULL;
    status = iree_tokenizer_regex_intern_move(subset, 0, &target);
    if (iree_status_is_ok(status)) {
      while (equivalent) {
        targets[iree_math_count_trailing_zeros_u64(equivalent)] = target->id;
        equivalent &= equivalent - 1;
      }
    }
  }
  return status;
}

// Return the last codepoint for which this edge's range membership is
// unchanged. A positive range hit matches every category. Negation applies
// to that union, so an excluded scalar overrides even a dense category hit.
static uint32_t iree_tokenizer_regex_edge_interval(
    iree_tokenizer_regex_edge_t* edge, uint32_t first, bool* has_exact) {
  const iree_tokenizer_regex_char_class_t* members =
      &edge->state->data.match_class.members;
  uint8_t mask = members->pseudo_mask;
  uint32_t last = IREE_UNICODE_MAX_CODEPOINT;
  for (uint8_t i = 0; i < members->range_count; ++i) {
    const iree_tokenizer_regex_codepoint_range_t* range = &members->ranges[i];
    if (first < range->start) {
      last = range->start - 1;
      break;
    }
    if (first <= range->end) {
      last = range->end;
      mask = UINT8_MAX;
      *has_exact = true;
      break;
    }
  }
  edge->symbols = members->negated ? (uint8_t)~mask : mask;
  return last;
}

// Append in state and scalar order. Adjacent intervals with identical
// destinations are indistinguishable to the executor.
static iree_status_t iree_tokenizer_regex_append_range(
    iree_tokenizer_regex_dfa_build_t* dfa, uint32_t state_begin,
    const iree_tokenizer_regex_dfa_range_transition_t* range) {
  if (dfa->range_count > state_begin) {
    iree_tokenizer_regex_dfa_range_transition_t* previous =
        &dfa->ranges[dfa->range_count - 1];
    if (previous->end + 1 == range->start &&
        memcmp(previous->targets, range->targets, sizeof(range->targets)) ==
            0) {
      previous->end = range->end;
      return iree_ok_status();
    }
  }
  if (dfa->range_count == UINT32_MAX) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "DFA range directory overflows 32 bits");
  }
  IREE_RETURN_IF_ERROR(iree_arena_grow_array(
      dfa->arena, dfa->range_count, dfa->range_count + 1, sizeof(*dfa->ranges),
      &dfa->range_capacity, (void**)&dfa->ranges));
  dfa->ranges[dfa->range_count++] = *range;
  return iree_ok_status();
}

// Walk only endpoints of active edges. In each gap the category predicates
// are the same, so each dense column is built at most once. Exact intervals
// have their own destinations, which may explicitly be NO_TRANSITION.
static iree_status_t iree_tokenizer_regex_build_unicode(
    iree_tokenizer_regex_subset_t* subset,
    iree_tokenizer_regex_dfa_state_t* state) {
  const uint32_t range_begin = subset->dfa->range_count;
  uint8_t dense_categories = 0;
  uint32_t first = 0x80;
  iree_status_t status = iree_ok_status();
  while (first <= IREE_UNICODE_MAX_CODEPOINT && iree_status_is_ok(status)) {
    uint32_t last = IREE_UNICODE_MAX_CODEPOINT;
    bool has_exact = false;
    bool category_dependent = false;
    uint8_t live = 0;
    for (uint32_t i = 0; i < subset->edge_count; ++i) {
      iree_tokenizer_regex_edge_t* edge = &subset->edges[i];
      uint32_t end =
          iree_tokenizer_regex_edge_interval(edge, first, &has_exact);
      if (i >= subset->conditional_begin) {
        edge->symbols &= (uint8_t)~subset->excluded.pseudo_mask;
      }
      last = iree_min(last, end);
      live |= (uint8_t)edge->symbols;
      category_dependent |= edge->symbols && edge->symbols != UINT8_MAX;
    }
    // A partition boundary at U+E000 leaves U+DFFF on its left.
    if (last == 0xDFFF) {
      last = 0xD7FF;
    }
    if (has_exact || dense_categories != UINT8_MAX) {
      // Impossible intersections can invent conflicting lookahead paths.
      // If no predicate distinguishes categories, one closure suffices.
      const uint8_t possible =
          category_dependent
              ? iree_tokenizer_regex_range_categories(first, last)
              : UINT8_MAX;
      if (has_exact) {
        iree_tokenizer_regex_dfa_range_transition_t range;
        range.start = first;
        range.end = last;
        memset(range.targets, 0xFF, sizeof(range.targets));
        status = iree_tokenizer_regex_build_transitions(subset, live & possible,
                                                        range.targets);
        if (iree_status_is_ok(status)) {
          status = iree_tokenizer_regex_append_range(subset->dfa, range_begin,
                                                     &range);
        }
      } else {
        status = iree_tokenizer_regex_build_transitions(
            subset, live & possible & ~dense_categories,
            state->row.transitions + 0x80);
        dense_categories |= possible;
      }
    }
    first = last == 0xD7FF ? 0xE000 : last + 1;
  }
  return status;
}

// Collect the unconditional edges first. A passing negative lookahead
// may also enable consuming edges (for example, another iteration of a
// group). They must test the same next scalar as the accepting paths.
static iree_status_t iree_tokenizer_regex_prepare_row(
    iree_tokenizer_regex_subset_t* subset,
    iree_tokenizer_regex_dfa_state_t* state) {
  iree_tokenizer_regex_dfa_row_t* row = &state->row;
  const uint32_t flags =
      state == subset->dfa->start ? IREE_TOKENIZER_REGEX_CLOSURE_START : 0;
  uint8_t live_branch = IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH;
  row->accept_branch = row->fallback_branch;
  bool has_end = false;
  bool conflicting = false;
  iree_tokenizer_regex_lookahead_t predicate = {0};
  subset->edge_count = 0;
  for (int pass = 0; pass < 2; ++pass) {
    if (pass) {
      subset->conditional_begin = subset->edge_count;
      if (predicate.type == IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NONE) {
        break;
      }
      row->accept_branch = iree_tokenizer_regex_epsilon_closure(
          subset->nfa, &state->nfa_states,
          flags | IREE_TOKENIZER_REGEX_CLOSURE_LOOKAHEAD, subset->worklist,
          &subset->closure);
    }
    for (uint32_t i = 0; i < state->nfa_states.capacity; ++i) {
      uint64_t bits = state->nfa_states.bits[i];
      if (pass) {
        bits = subset->closure.bits[i] & ~bits;
      }
      while (bits) {
        const uint32_t id = 64 * i + iree_math_count_trailing_zeros_u64(bits);
        bits &= bits - 1;
        const iree_tokenizer_regex_nfa_state_t* source =
            &subset->nfa->states[id];
        switch (source->type) {
          case IREE_TOKENIZER_UTIL_REGEX_NFA_MATCH_CLASS:
            live_branch = iree_min(live_branch, source->first_branch);
            subset->edges[subset->edge_count++].state = source;
            break;
          case IREE_TOKENIZER_UTIL_REGEX_NFA_ANCHOR_END:
            has_end = true;
            break;
          case IREE_TOKENIZER_UTIL_REGEX_NFA_LOOKAHEAD: {
            // This terminal path cannot change the winner.
            if (source->data.lookahead.out->type ==
                    IREE_TOKENIZER_UTIL_REGEX_NFA_ACCEPT &&
                source->first_branch >= row->fallback_branch) {
              break;
            }
            const iree_tokenizer_regex_lookahead_t test =
                source->data.lookahead.predicate;
            if (predicate.type == IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NONE) {
              predicate = test;
            } else {
              conflicting |=
                  predicate.type != test.type || predicate.data != test.data;
            }
            break;
          }
        }
      }
    }
  }
  const bool conditional_edges = subset->edge_count > subset->conditional_begin;
  const bool conditional_accept = row->accept_branch != row->fallback_branch;
  if (conflicting && (conditional_edges || conditional_accept)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "alternation branches have conflicting lookaheads");
  }
  if (conditional_accept) {
    row->lookahead_type = predicate.type;
    row->lookahead_data = predicate.data;
  }
  if (conditional_edges) {
    memset(&subset->excluded, 0, sizeof(subset->excluded));
    if (predicate.type == IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_SHORTHAND) {
      iree_tokenizer_regex_class_add_shorthand(
          &subset->excluded, (iree_tokenizer_regex_shorthand_t)predicate.data);
    } else {
      iree_tokenizer_regex_class_add_ascii(&subset->excluded, predicate.data);
      if (predicate.type ==
          IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_FOLDED_CHAR) {
        iree_tokenizer_regex_class_add_ascii(&subset->excluded,
                                             predicate.data - 0x20);
      }
    }
  }

  // At end of input every negative lookahead succeeds and $ can enable
  // acceptance, but never a consuming edge.
  row->end_branch = has_end ? iree_tokenizer_regex_epsilon_closure(
                                  subset->nfa, &state->nfa_states,
                                  flags | IREE_TOKENIZER_REGEX_CLOSURE_END |
                                      IREE_TOKENIZER_REGEX_CLOSURE_LOOKAHEAD,
                                  subset->worklist, &subset->closure)
                            : row->accept_branch;
  row->live_branch = iree_min(live_branch, row->end_branch);
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_regex_build_row(
    iree_tokenizer_regex_subset_t* subset,
    iree_tokenizer_regex_dfa_state_t* state) {
  IREE_RETURN_IF_ERROR(iree_tokenizer_regex_prepare_row(subset, state));
  if (subset->nfa->has_start_anchor && state == subset->dfa->unanchored_start) {
    subset->dfa->anchored = !subset->edge_count;
  }
  if (!subset->edge_count) {
    return iree_ok_status();
  }

  iree_status_t status = iree_ok_status();
  for (int word = 0; word < 2 && iree_status_is_ok(status); ++word) {
    uint64_t symbols = 0;
    for (uint32_t i = 0; i < subset->edge_count; ++i) {
      iree_tokenizer_regex_edge_t* edge = &subset->edges[i];
      const iree_tokenizer_regex_char_class_t* members =
          &edge->state->data.match_class.members;
      const uint64_t mask = members->ascii[word];
      edge->symbols = members->negated ? ~mask : mask;
      if (i >= subset->conditional_begin) {
        edge->symbols &= ~subset->excluded.ascii[word];
      }
      symbols |= edge->symbols;
    }
    status = iree_tokenizer_regex_build_transitions(
        subset, symbols, state->row.transitions + 64 * word);
  }
  if (iree_status_is_ok(status) && subset->dfa->uses_unicode) {
    status = iree_tokenizer_regex_build_unicode(subset, state);
  }
  return status;
}

iree_status_t iree_tokenizer_regex_dfa_build(
    const iree_tokenizer_regex_nfa_t* nfa, iree_arena_allocator_t* arena,
    iree_tokenizer_regex_dfa_build_t* out_dfa) {
  memset(out_dfa, 0, sizeof(*out_dfa));
  out_dfa->arena = arena;
  out_dfa->uses_unicode = nfa->uses_unicode;
  out_dfa->branch_count = nfa->branch_count;
  iree_tokenizer_regex_subset_t subset = {.nfa = nfa, .dfa = out_dfa};
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_regex_dfa_state_map_init(arena, 1024, &subset.map));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, nfa->state_count,
                                                 sizeof(*subset.worklist),
                                                 (void**)&subset.worklist));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, nfa->state_count, sizeof(*subset.edges), (void**)&subset.edges));
  IREE_RETURN_IF_ERROR(iree_tokenizer_regex_nfa_state_set_init(
      arena, nfa->state_count, &subset.move));
  IREE_RETURN_IF_ERROR(iree_tokenizer_regex_nfa_state_set_init(
      arena, nfa->state_count, &subset.closure));

  iree_tokenizer_regex_nfa_state_set_add(&subset.move, nfa->start->id);
  IREE_RETURN_IF_ERROR(iree_tokenizer_regex_intern_move(
      &subset, IREE_TOKENIZER_REGEX_CLOSURE_START, &out_dfa->start));
  out_dfa->unanchored_start = out_dfa->start;
  if (nfa->has_start_anchor) {
    // At later positions only paths that do not cross ^ can start a match.
    IREE_RETURN_IF_ERROR(iree_tokenizer_regex_intern_move(
        &subset, 0, &out_dfa->unanchored_start));
  }

  // Interning appends newly discovered states to this worklist.
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0; i < out_dfa->state_count && iree_status_is_ok(status);
       ++i) {
    status = iree_tokenizer_regex_build_row(&subset, out_dfa->states[i]);
    out_dfa->states[i]->range_limit = out_dfa->range_count;
  }
  return status;
}

//===----------------------------------------------------------------------===//
// Serialization
//===----------------------------------------------------------------------===//

iree_status_t iree_tokenizer_regex_dfa_serialize(
    const iree_tokenizer_regex_dfa_build_t* dfa, iree_allocator_t allocator,
    uint8_t** out_data, iree_host_size_t* out_size,
    iree_tokenizer_regex_dfa_t* out_dfa) {
  // State IDs are bounded by construction. All fixed sections are sized
  // by the state count. Check the variable range extent before allocating.
  const uint16_t num_states = (uint16_t)dfa->state_count;
  iree_tokenizer_regex_dfa_flags_t flags =
      IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_NONE;
  if (dfa->uses_unicode) {
    flags |= IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_UNICODE;
  }
  if (dfa->range_count) {
    flags |= IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_HAS_RANGES;
  }
  if (dfa->anchored) {
    flags |= IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_ANCHORED;
  }
  const iree_tokenizer_regex_dfa_layout_t layout =
      iree_tokenizer_regex_dfa_layout(num_states, flags);
  iree_host_size_t total_size = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      layout.ranges, &total_size,
      IREE_STRUCT_FIELD(dfa->range_count,
                        iree_tokenizer_regex_dfa_range_transition_t, NULL)));

  uint8_t* data;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(allocator, total_size, (void**)&data));
  iree_tokenizer_regex_dfa_header_t* header =
      (iree_tokenizer_regex_dfa_header_t*)data;
  header->magic = IREE_TOKENIZER_UTIL_REGEX_DFA_MAGIC;
  header->version = IREE_TOKENIZER_UTIL_REGEX_DFA_VERSION;
  header->flags = flags;
  header->num_states = num_states;
  header->num_branches = dfa->branch_count;
  header->start_state = dfa->start->id;
  header->unanchored_start_state = dfa->unanchored_start->id;

  // Copy the compiled rows verbatim. The allocator initializes index zero
  // and any padding before the directory.
  iree_tokenizer_regex_dfa_row_t* rows =
      (iree_tokenizer_regex_dfa_row_t*)(header + 1);
  uint32_t* indices =
      dfa->range_count ? (uint32_t*)(data + layout.range_indices) : NULL;
  iree_tokenizer_regex_dfa_range_transition_t* ranges =
      dfa->range_count
          ? (iree_tokenizer_regex_dfa_range_transition_t*)(data + layout.ranges)
          : NULL;
  for (uint32_t i = 0; i < num_states; ++i) {
    rows[i] = dfa->states[i]->row;
    if (rows[i].end_branch != IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH) {
      ++header->num_accepting;
    }
    if (indices) {
      indices[i + 1] = dfa->states[i]->range_limit;
    }
  }
  if (ranges) {
    memcpy(ranges, dfa->ranges, total_size - layout.ranges);
  }

  if (out_dfa) {
    *out_dfa = (iree_tokenizer_regex_dfa_t){.header = header,
                                            .rows = rows,
                                            .range_indices = indices,
                                            .ranges = ranges};
    iree_tokenizer_regex_dfa_prepare(out_dfa);
  }
  *out_data = data;
  *out_size = total_size;
  return iree_ok_status();
}
