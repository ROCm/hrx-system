// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_UTIL_REGEX_INTERNAL_DFA_H_
#define IREE_TOKENIZER_UTIL_REGEX_INTERNAL_DFA_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "iree/tokenizer/regex/exec.h"
#include "iree/tokenizer/regex/internal/nfa.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// DFA State Set (for subset construction)
//===----------------------------------------------------------------------===//

// A set of NFA states, represented as a bitset.
// Used during subset construction to track which NFA states are active.
typedef struct iree_tokenizer_regex_nfa_state_set_t {
  // Bitset storage (1 bit per NFA state).
  uint64_t* bits;
  // Number of uint64_t elements in bits array.
  uint32_t capacity;
} iree_tokenizer_regex_nfa_state_set_t;

//===----------------------------------------------------------------------===//
// DFA State
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_regex_dfa_state_t {
  // Index of this state in the binary.
  uint16_t id;

  // Combined transitions and acceptance priorities, copied to the DFA.
  iree_tokenizer_regex_dfa_row_t row;

  // Exclusive end of this state's slice in the DFA-wide range array.
  uint32_t range_limit;

  // The NFA state set this DFA state represents (for deduplication).
  iree_tokenizer_regex_nfa_state_set_t nfa_states;
} iree_tokenizer_regex_dfa_state_t;

//===----------------------------------------------------------------------===//
// DFA Structure
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_regex_dfa_build_t {
  // All DFA states.
  iree_tokenizer_regex_dfa_state_t** states;
  // Number of interned states.
  uint32_t state_count;
  // Allocated slots in states.
  iree_host_size_t state_capacity;

  // Sorted, disjoint Unicode intervals grouped by state.
  iree_tokenizer_regex_dfa_range_transition_t* ranges;
  // Populated intervals across all states.
  uint32_t range_count;
  // Allocated slots in ranges.
  iree_host_size_t range_capacity;

  // Start state for position 0 (includes anchored paths).
  iree_tokenizer_regex_dfa_state_t* start;
  // Start state for position > 0 (excludes ^ paths).
  // May be same as start if pattern has no start anchor.
  iree_tokenizer_regex_dfa_state_t* unanchored_start;

  // Number of distinct acceptance priorities.
  uint8_t branch_count;
  // Whether every match must begin at absolute byte zero.
  bool anchored;
  // Whether the pattern contains non-ASCII predicates.
  bool uses_unicode;

  // Arena for allocations.
  iree_arena_allocator_t* arena;
} iree_tokenizer_regex_dfa_build_t;

//===----------------------------------------------------------------------===//
// DFA Construction API
//===----------------------------------------------------------------------===//

// Bound subset construction even when a small pattern induces an exponential
// number of distinct closures. Each state gets one table row.
#define IREE_TOKENIZER_UTIL_REGEX_DFA_MAX_STATES 5000

// Builds a DFA from an NFA using subset construction.
//
// |nfa| is the source NFA.
// |arena| is used for all DFA allocations.
// |out_dfa| receives the constructed DFA.
//
// Returns:
//   - IREE_STATUS_OK on success.
//   - IREE_STATUS_RESOURCE_EXHAUSTED if state limit exceeded or memory fails.
iree_status_t iree_tokenizer_regex_dfa_build(
    const iree_tokenizer_regex_nfa_t* nfa, iree_arena_allocator_t* arena,
    iree_tokenizer_regex_dfa_build_t* out_dfa);

//===----------------------------------------------------------------------===//
// DFA Serialization API
//===----------------------------------------------------------------------===//

// Serializes a DFA to the binary format defined in exec.h.
//
// |dfa| is the DFA to serialize.
// |allocator| is used to allocate the output buffer.
// |out_data| receives the serialized data.
// |out_size| receives the size of serialized data.
// |out_dfa|, if non-NULL, receives a view borrowing only |out_data|.
//
// Returns:
//   - IREE_STATUS_OK on success.
//   - IREE_STATUS_RESOURCE_EXHAUSTED if memory allocation fails.
iree_status_t iree_tokenizer_regex_dfa_serialize(
    const iree_tokenizer_regex_dfa_build_t* dfa, iree_allocator_t allocator,
    uint8_t** out_data, iree_host_size_t* out_size,
    iree_tokenizer_regex_dfa_t* out_dfa);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_UTIL_REGEX_INTERNAL_DFA_H_
