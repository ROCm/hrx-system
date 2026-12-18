// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Prefix trie for incremental vocabulary matching in BPE and Unigram.
//
// A single traversal of L bytes from a starting position finds all matching
// prefixes in O(L) time. Hashing each prefix separately takes O(L²).
//
// The trie is built from a token array and string table without retaining
// either input. A double array provides O(1) state transitions via:
//   next_state = base[current_state] + byte
//   valid = (check[next_state] == current_state)
//
// A slot packs the transition, parent, and token in eight bytes. Tries
// exceeding the packed state or token range use four more bytes per slot.
//
// Usage:
//   iree_tokenizer_vocab_trie_t* trie = NULL;
//   iree_tokenizer_vocab_trie_build(tokens, count, string_table, false,
//       allocator, &trie);
//
//   // Traverse from each position to find all matching tokens
//   iree_tokenizer_trie_cursor_t cursor;
//   iree_tokenizer_trie_cursor_reset(&cursor, trie);
//   for (size_t i = 0; i < input_length; ++i) {
//     if (!iree_tokenizer_trie_cursor_advance(&cursor, input[i])) break;
//     int32_t token_id = iree_tokenizer_trie_cursor_token_id(&cursor);
//     if (token_id >= 0) { /* found a matching token */ }
//   }
//
//   iree_tokenizer_vocab_trie_free(trie);

#ifndef IREE_TOKENIZER_VOCAB_TRIE_H_
#define IREE_TOKENIZER_VOCAB_TRIE_H_

#include "iree/base/api.h"
#include "iree/tokenizer/vocab/token.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// Vocab Trie Structure
//===----------------------------------------------------------------------===//

// The base and parent each occupy the low bits of a word. A common mask
// covers both packed and full-width transitions without variable shifts.
// In packed slots the two high fields together store token ID + 1.
#define IREE_TOKENIZER_TRIE_STATE_BITS 22
#define IREE_TOKENIZER_TRIE_ID_BITS (32 - IREE_TOKENIZER_TRIE_STATE_BITS)
typedef struct iree_tokenizer_trie_slot_t {
  // Transition offset and low token bits.
  uint32_t base;
  // Parent and high token bits.
  uint32_t check;
} iree_tokenizer_trie_slot_t;

// Double-array trie for vocabulary prefix matching.
// State transitions are O(1): next = base[state] + byte, valid if
// check[next] == state.
typedef struct iree_tokenizer_vocab_trie_t {
  // Allocator owning the single slab containing this object and its arrays.
  iree_allocator_t allocator;
  // Maximum token length in bytes.
  iree_host_size_t max_depth;
  // Number of nodes (states).
  iree_host_size_t node_count;
  // Number of slots, including gaps.
  iree_host_size_t array_size;
  // Mask for a state field. All ones denotes an absent parent.
  uint32_t state_mask;
  // Token IDs by slot for full-width transitions, or NULL for packed slots.
  int32_t* outputs;
  // Sibling groups arranged for a direct byte-indexed transition.
  iree_tokenizer_trie_slot_t slots[];
} iree_tokenizer_vocab_trie_t;

// Builds an immutable prefix trie for the original model vocabulary.
// Unused and added-only entries contribute no prefixes or terminal IDs.
//
// The trie owns its lookup arrays and does not retain |tokens| or
// |string_table|. Both inputs need only remain valid for the duration of this
// call. Temporary construction storage is released before returning, including
// on failure.
//
// |tokens| is the array of token entries.
// |token_count| is the number of tokens in the array.
// |string_table| contains the UTF-8 string data referenced by tokens.
// With |byte_level| enabled, keys are the input bytes represented by the
// GPT-2 alphabet. Spellings outside that alphabet cannot match. With it
// disabled, keys are the spelling bytes themselves, including embedded NULs.
// |allocator| is used for trie storage allocation.
// |out_trie| receives the built trie on success or NULL on failure.
iree_status_t iree_tokenizer_vocab_trie_build(
    const iree_tokenizer_token_t* tokens, iree_host_size_t token_count,
    iree_const_byte_span_t string_table, bool byte_level,
    iree_allocator_t allocator, iree_tokenizer_vocab_trie_t** out_trie);

// Frees a trie built by iree_tokenizer_vocab_trie_build.
void iree_tokenizer_vocab_trie_free(iree_tokenizer_vocab_trie_t* trie);

// Returns the maximum token length (trie depth) in bytes.
// This is useful for bounding traversal or allocating buffers.
static inline iree_host_size_t iree_tokenizer_vocab_trie_max_depth(
    const iree_tokenizer_vocab_trie_t* trie) {
  return trie ? trie->max_depth : 0;
}

// Returns the number of nodes in the trie.
// Useful for memory analysis and debugging.
static inline iree_host_size_t iree_tokenizer_vocab_trie_node_count(
    const iree_tokenizer_vocab_trie_t* trie) {
  return trie ? trie->node_count : 0;
}

//===----------------------------------------------------------------------===//
// Cursor-based Traversal
//===----------------------------------------------------------------------===//

// Cursor for incremental trie traversal.
//
// Cursors are lightweight, stack-allocated, and require no cleanup.
// They maintain position state during byte-by-byte traversal of the trie.
//
// Example usage for finding all matching tokens from a position:
//   iree_tokenizer_trie_cursor_t cursor;
//   iree_tokenizer_trie_cursor_reset(&cursor, trie);
//   for (size_t i = 0; i < input_length; ++i) {
//     if (!iree_tokenizer_trie_cursor_advance(&cursor, input[i])) break;
//     int32_t token_id = iree_tokenizer_trie_cursor_token_id(&cursor);
//     if (token_id >= 0) {
//       // Found token ending at position i+1
//     }
//   }
typedef struct iree_tokenizer_trie_cursor_t {
  // Borrowed trie, which must outlive traversal.
  const iree_tokenizer_vocab_trie_t* trie;
  // Current state (0 = root).
  uint32_t node_index;
  // Number of bytes consumed.
  iree_host_size_t depth;
} iree_tokenizer_trie_cursor_t;

// Returns the current traversal depth (bytes consumed).
static inline iree_host_size_t iree_tokenizer_trie_cursor_depth(
    const iree_tokenizer_trie_cursor_t* cursor) {
  return cursor->depth;
}

// Resets the cursor to the trie root.
// Must be called before first use or to restart traversal.
static IREE_ATTRIBUTE_ALWAYS_INLINE void iree_tokenizer_trie_cursor_reset(
    iree_tokenizer_trie_cursor_t* cursor,
    const iree_tokenizer_vocab_trie_t* trie) {
  cursor->trie = trie;
  cursor->node_index = 0;  // Root state.
  cursor->depth = 0;
}

// Advances the cursor by one byte.
//
// Returns true if an edge exists for |byte| and the cursor was advanced.
// Returns false if no edge exists; cursor state is unchanged.
//
// When false is returned, no further tokens can match from this position,
// and the caller should stop traversing.
//
// The base selects a slot in O(1) and the parent distinguishes siblings
// from other groups sharing the same range.
static IREE_ATTRIBUTE_ALWAYS_INLINE bool iree_tokenizer_trie_cursor_advance(
    iree_tokenizer_trie_cursor_t* cursor, uint8_t byte) {
  const iree_tokenizer_vocab_trie_t* trie = cursor->trie;
  if (IREE_UNLIKELY(!trie)) {
    return false;
  }

  // Even a probe beyond the final state fits in uint32_t.
  const uint32_t current = cursor->node_index;
  const uint32_t next = (trie->slots[current].base & trie->state_mask) + byte;
  if (next >= trie->array_size ||
      (trie->slots[next].check & trie->state_mask) != current) {
    return false;
  }

  cursor->node_index = next;
  ++cursor->depth;
  return true;
}

// Returns the token ID if current position is a word boundary, -1 otherwise.
//
// A word boundary means a vocabulary token ends exactly at this position.
// Multiple tokens may share prefixes, so this can return valid IDs at
// multiple depths during a single traversal.
static IREE_ATTRIBUTE_ALWAYS_INLINE int32_t iree_tokenizer_trie_cursor_token_id(
    const iree_tokenizer_trie_cursor_t* cursor) {
  const iree_tokenizer_vocab_trie_t* trie = cursor->trie;
  if (IREE_UNLIKELY(!trie)) {
    return -1;
  }
  if (IREE_UNLIKELY(trie->outputs)) {
    return trie->outputs[cursor->node_index];
  }
  const iree_tokenizer_trie_slot_t slot = trie->slots[cursor->node_index];
  const uint32_t low = slot.base >> IREE_TOKENIZER_TRIE_STATE_BITS;
  const uint32_t high = slot.check >> IREE_TOKENIZER_TRIE_STATE_BITS;
  return (int32_t)((high << IREE_TOKENIZER_TRIE_ID_BITS) | low) - 1;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_VOCAB_TRIE_H_
