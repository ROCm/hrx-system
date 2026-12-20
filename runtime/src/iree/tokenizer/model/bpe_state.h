// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// BPE model tables, reusable encoding state, and their representation
// contracts.

#ifndef IREE_TOKENIZER_MODEL_BPE_STATE_H_
#define IREE_TOKENIZER_MODEL_BPE_STATE_H_

#include <string.h>

#include "iree/base/api.h"
#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/model/bpe.h"
#include "iree/tokenizer/model/bpe_heap.h"
#include "iree/tokenizer/vocab/vocab_merge_hash.h"
#include "iree/tokenizer/vocab/vocab_trie.h"

#ifdef __cplusplus
extern "C" {
#endif

// A merged token covers a contiguous run of initial symbols. Its first slot
// holds the token and its byte span. Both ends store the run length so either
// neighbor is reachable in constant time without moving queued candidates.
typedef struct iree_tokenizer_bpe_symbol_t {
  // Vocabulary ID, or -1 after this node is merged into its predecessor.
  int32_t token_id;
  // Inclusive byte position relative to the start of the symbol input.
  uint32_t start_byte;
  // Exclusive byte position relative to the start of the symbol input.
  uint32_t end_byte;
  // Number of initial symbols in this run, valid at its first and last slots.
  uint32_t run_length;
} iree_tokenizer_bpe_symbol_t;

// Inverse merge entry: for a token formed by a merge, stores its constituents.
// Character atoms and unreachable entries have zero ranks and no operands.
typedef struct iree_tokenizer_bpe_split_entry_t {
  union {
    // Left operand of the canonical token's final merge.
    uint32_t left_id;
    // For an atom, possible preceding atoms inside vocabulary spellings.
    uint32_t predecessors;
  };
  // Low bits hold the right operand of this token's canonical merge. High
  // bits summarize rules with this token on the left, even for atoms.
  uint32_t right_and_partners;
  // One-based priority barrier before the left boundary reaches this token.
  uint32_t left_boundary_rank;
  // One-based priority barrier before the right boundary reaches this token.
  uint32_t right_boundary_rank;
} iree_tokenizer_bpe_split_entry_t;

// Collisions conservatively keep the two atoms in the same segment.
static inline uint32_t iree_tokenizer_bpe_predecessor_bit(int32_t token) {
  return UINT32_C(1) << ((uint32_t)token % 32);
}

// A rule (left, right) sets one bit on left. Scale the low five bits of
// the right ID into [0, 32 - id_bit_count) without a variable division.
// Counting from the high bit keeps all buckets above the operand ID.
static inline uint32_t iree_tokenizer_bpe_partner_bit(uint32_t right,
                                                      uint32_t id_bit_count) {
  const uint32_t bucket = (right % 32) * (32 - id_bit_count) / 32;
  return UINT32_C(0x80000000) >> bucket;
}

// Both boundaries include the final merge rank. One also includes the
// larger operand rank, so their maximum covers the entire history even
// when an operand formed at a later priority than the final merge.
static inline uint32_t iree_tokenizer_bpe_effective_rank(
    iree_tokenizer_bpe_split_entry_t split) {
  return iree_max(split.left_boundary_rank, split.right_boundary_rank);
}

// A token on the backtracking stack. Spans start after any omitted prefix
// and fit in 16 bits because backtrack_stack_capacity is at most 4095.
typedef struct iree_tokenizer_bpe_backtrack_entry_t {
  // Vocabulary token ID.
  int32_t token_id;
  // Inclusive byte offset within the window.
  uint16_t start_byte;
  // Exclusive byte offset within the window.
  uint16_t end_byte;
} iree_tokenizer_bpe_backtrack_entry_t;

//===----------------------------------------------------------------------===//
// Backtrack Tables (Model-Side)
//===----------------------------------------------------------------------===//

// Precomputed tables for the O(n) backtracking algorithm.
// Built once during model allocation, read-only after construction.
// All tables are indexed by token ID and sized to vocab_capacity.
typedef struct iree_tokenizer_bpe_backtrack_tables_t {
  // Canonical final merge and priority barriers per token. Owns the allocation
  // containing all three columns.
  iree_tokenizer_bpe_split_entry_t* split_table;
  // Longest proper prefix token, or UINT32_MAX.
  uint32_t* next_prefix_match;
  // Bit per token reachable from the model's initial symbols.
  uint64_t* token_reachable;
} iree_tokenizer_bpe_backtrack_tables_t;

//===----------------------------------------------------------------------===//
// BPE Model Structure
//===----------------------------------------------------------------------===//

// How the backtracker can account for an input atom with no literal ID.
enum iree_tokenizer_bpe_missing_atom_e {
  // An unknown or fallback symbol may fuse or participate in a merge.
  IREE_TOKENIZER_BPE_MISSING_EXPLICIT,
  // Each byte maps to an ID that cannot merge with either neighbor.
  IREE_TOKENIZER_BPE_MISSING_ISOLATED_BYTES,
  // No replacement ID exists. The adjacent symbols become neighbors.
  IREE_TOKENIZER_BPE_MISSING_DROP,
};
typedef uint8_t iree_tokenizer_bpe_missing_atom_t;

typedef struct iree_tokenizer_bpe_model_t {
  // Shared model interface, at offset zero.
  iree_tokenizer_model_t base;
  // Owns the model and its immutable tables.
  iree_allocator_t allocator;
  // Borrowed vocabulary, which outlives the model and its states.
  const iree_tokenizer_vocab_t* vocab;

  // Owned prefix trie keyed by the bytes received from the segmenter.
  iree_tokenizer_vocab_trie_t* trie;

  // Merge hash table for O(1) merge lookup (owned).
  iree_tokenizer_vocab_merge_hash_t* merge_hash;

  // Configuration flags (see iree_tokenizer_bpe_flag_bits_t).
  iree_tokenizer_bpe_flags_t flags;

  // Missing-atom behavior before any end-of-word suffix is applied.
  iree_tokenizer_bpe_missing_atom_t missing_atom;

  // Bits required for a vocabulary ID (1..31). Sizes both the immutable
  // merge partner sets and the per-encoder boundary cache entries.
  uint8_t id_bit_count;

  // End-of-word suffix (e.g., "</w>" for CLIP).
  // Empty if not used. Appended to each segment before tokenization.
  char end_of_word_suffix[16];
  // Number of valid suffix bytes.
  iree_host_size_t end_of_word_suffix_length;

  // Precomputed byte fallback token IDs for each byte value.
  // Maps byte N to the token ID for "<0xNN>" (the byte-level fallback token).
  // -1 if no such token exists. Built during model construction to avoid
  // snprintf + vocab hash lookup per unknown byte during encoding.
  int32_t byte_fallback_token[256];

  // Owned canonical histories indexed by vocabulary ID.
  iree_tokenizer_bpe_backtrack_tables_t backtrack_tables;

  // Maximum number of input bytes the backtrack stack can cover at once.
  iree_host_size_t backtrack_stack_capacity;
  // Number of uint64_t words in the boundary-search bitfield.
  iree_host_size_t backtrack_bitfield_capacity;
  // Byte offset of compact tokens from the state base.
  iree_host_size_t backtrack_stack_offset;
  // Byte offset of boundary-search bits from the state base.
  iree_host_size_t backtrack_bitfield_offset;

  // Byte offset of the word cache in each state, or zero if disabled.
  iree_host_size_t word_cache_offset;

  // Byte offset of pair cache entries from the state base.
  iree_host_size_t pair_cache_offset;
} iree_tokenizer_bpe_model_t;

//===----------------------------------------------------------------------===//
// BPE State Structure
//===----------------------------------------------------------------------===//

// Only the final stack or symbol results can drain without input. An
// interior prefix needs the caller to resubmit the unconsumed segment.
typedef enum iree_tokenizer_bpe_phase_e {
  IREE_TOKENIZER_BPE_PHASE_SEGMENT_START = 0,
  // An interior prefix drained. Resume at base.input_position even when
  // the caller retains and resubmits the entire word.
  IREE_TOKENIZER_BPE_PHASE_CONTINUE,
  IREE_TOKENIZER_BPE_PHASE_BACKTRACK_EMIT,
  IREE_TOKENIZER_BPE_PHASE_SYMBOL_EMIT,
} iree_tokenizer_bpe_phase_t;

// Caller-provided fixed state with optional owned overflow workspace.
typedef struct iree_tokenizer_bpe_state_t {
  // Shared state interface and borrowed model, at offset zero.
  iree_tokenizer_model_state_t base;

  // Caller-supplied allocator for reusable overflow workspace.
  iree_allocator_t workspace_allocator;

  // Current encoding phase (see iree_tokenizer_bpe_phase_t).
  iree_tokenizer_bpe_phase_t phase;
  // Input bytes covered by an interior result, or zero at the true word end.
  // The symbol queue bounds these positions to 32 bits.
  uint32_t prefix_length;

  // Next compact token or live symbol to emit, according to phase.
  uint32_t emit_index;
  // Exclusive end of the compact token stack or initial symbol array.
  uint32_t emit_end;
  // Each bit names a word of search boundaries cleared during backtracking.
  // Only those words must be restored to UINT64_MAX before the next search.
  uint64_t backtrack_dirty_mask;

  // Symbol capacity owned by workspace_allocator, retained across resets.
  // Zero when explicit merges borrow the backtracking stack.
  uint32_t owned_symbol_capacity;
  // Active symbols followed by space for two merge candidates per symbol.
  iree_tokenizer_bpe_symbol_t* symbols;

  // Trailing buffers (accessed via model offsets):
  // - iree_tokenizer_bpe_backtrack_entry_t backtrack_stack[stack_capacity]
  // - uint64_t backtrack_bitfield[bitfield_capacity]
  // - iree_tokenizer_bpe_word_cache_t (optional)
  // - uint32_t or uint64_t pair_cache[IREE_TOKENIZER_BPE_PAIR_COUNT]
} iree_tokenizer_bpe_state_t;

//===----------------------------------------------------------------------===//
// Pair Validation Cache
//===----------------------------------------------------------------------===//

// Each direct-mapped slot holds (key << 1) | boundary_valid. The high bit
// stays clear so all ones denotes an empty slot at either width. Keeping 4096
// slots limits collisions on multilingual text while using 16 KiB for IDs
// through 21 bits and 32 KiB for the full nonnegative int32_t range.
#define IREE_TOKENIZER_BPE_PAIR_INDEX_BITS 12
#define IREE_TOKENIZER_BPE_PAIR_COUNT (1u << IREE_TOKENIZER_BPE_PAIR_INDEX_BITS)
#define IREE_TOKENIZER_BPE_COMPACT_ID_BITS \
  ((30 + IREE_TOKENIZER_BPE_PAIR_INDEX_BITS) / 2)

static inline uint32_t iree_tokenizer_bpe_pair_cache_size(
    uint32_t id_bit_count) {
  return IREE_TOKENIZER_BPE_PAIR_COUNT *
         (id_bit_count <= IREE_TOKENIZER_BPE_COMPACT_ID_BITS
              ? sizeof(uint32_t)
              : sizeof(uint64_t));
}

static inline uint32_t iree_tokenizer_bpe_pair_cache_index(uint32_t left,
                                                           uint32_t right) {
  return ((left * 0x9E3779B9u) ^ right) & (IREE_TOKENIZER_BPE_PAIR_COUNT - 1);
}

// The slot index is low12(hash(left)) XOR low12(right). For the same slot
// and left ID the low 12 right bits must match. The 30 key bits can therefore
// compare two 21-bit IDs exactly by storing all of left and the rest of right.
static inline uint64_t iree_tokenizer_bpe_pair_cache_key(uint32_t left,
                                                         uint32_t right,
                                                         bool compact) {
  if (IREE_LIKELY(compact)) {
    return (left << (IREE_TOKENIZER_BPE_COMPACT_ID_BITS -
                     IREE_TOKENIZER_BPE_PAIR_INDEX_BITS)) |
           (right >> IREE_TOKENIZER_BPE_PAIR_INDEX_BITS);
  }
  return ((uint64_t)left << 31) | right;
}

//===----------------------------------------------------------------------===//
// Whole-Word Cache
//===----------------------------------------------------------------------===//

// Single-ID words of up to eight input bytes fit entirely in the index.
// Other spellings and ID lists share a ring. Its capacity bounds both the
// input length and the token count in a resident entry to 16 bits.
#define IREE_TOKENIZER_BPE_WORD_INDEX_BITS 10

typedef struct iree_tokenizer_bpe_word_entry_t {
  // First eight input bytes, padded with zeros for shorter words.
  uint64_t prefix;
  // Byte length of the complete segment, or zero for an empty slot.
  uint16_t length;
  // Number of output IDs, possibly zero after omitting unknown symbols.
  uint16_t count;
  // Single ID for an inline word, otherwise a logical byte position in data.
  uint32_t value;
} iree_tokenizer_bpe_word_entry_t;

typedef struct iree_tokenizer_bpe_word_cache_t {
  // Direct-mapped slots. A hit always compares the entire spelling.
  iree_tokenizer_bpe_word_entry_t
      entries[1 << IREE_TOKENIZER_BPE_WORD_INDEX_BITS];
  // Contiguous records of token IDs followed by input bytes beyond the prefix.
  uint8_t data[8 * 1024];
  // Exclusive logical end of the bytes written to the ring.
  uint32_t end;
} iree_tokenizer_bpe_word_cache_t;

static inline void iree_tokenizer_bpe_word_cache_clear(
    iree_tokenizer_bpe_word_cache_t* cache) {
  memset(cache->entries, 0, sizeof(cache->entries));
  cache->end = 0;
}

//===----------------------------------------------------------------------===//
// State Buffer Accessors
//===----------------------------------------------------------------------===//

static inline iree_tokenizer_bpe_backtrack_entry_t*
iree_tokenizer_bpe_state_backtrack_stack(
    iree_tokenizer_bpe_state_t* state,
    const iree_tokenizer_bpe_model_t* model) {
  return (iree_tokenizer_bpe_backtrack_entry_t*)((uint8_t*)state +
                                                 model->backtrack_stack_offset);
}

static inline uint64_t* iree_tokenizer_bpe_state_backtrack_bitfield(
    iree_tokenizer_bpe_state_t* state,
    const iree_tokenizer_bpe_model_t* model) {
  return (uint64_t*)((uint8_t*)state + model->backtrack_bitfield_offset);
}

static inline iree_tokenizer_bpe_word_cache_t*
iree_tokenizer_bpe_state_word_cache(iree_tokenizer_bpe_state_t* state,
                                    const iree_tokenizer_bpe_model_t* model) {
  return model->word_cache_offset
             ? (iree_tokenizer_bpe_word_cache_t*)((uint8_t*)state +
                                                  model->word_cache_offset)
             : NULL;
}

static inline void* iree_tokenizer_bpe_state_pair_cache(
    iree_tokenizer_bpe_state_t* state,
    const iree_tokenizer_bpe_model_t* model) {
  return (uint8_t*)state + model->pair_cache_offset;
}

//===----------------------------------------------------------------------===//
// Bitfield Helpers
//===----------------------------------------------------------------------===//

// Bitfield helpers: the bitfield uses one bit per byte position.
// Initialized to all-ones (optimistic: all positions assumed reachable).
// Bits are cleared when backtracking proves a position is unreachable.

static inline bool iree_tokenizer_bpe_bitfield_is_set(
    const uint64_t* bitfield, iree_host_size_t position) {
  return (bitfield[position / 64] >> (position % 64)) & 1;
}

static inline void iree_tokenizer_bpe_bitfield_clear(
    uint64_t* bitfield, uint64_t* dirty_mask, iree_host_size_t position) {
  iree_host_size_t word_index = position / 64;
  bitfield[word_index] &= ~((uint64_t)1 << (position % 64));
  *dirty_mask |= (uint64_t)1 << word_index;
}

//===----------------------------------------------------------------------===//
// Initial Symbols
//===----------------------------------------------------------------------===//

// Character models start with complete UTF-8 codepoints. Invalid bytes remain
// individual atoms; raw byte vocabulary entries cannot split a valid codepoint.
static inline iree_host_size_t iree_tokenizer_bpe_character_length(
    const uint8_t* data, iree_host_size_t size) {
  uint32_t codepoint;
  const iree_host_size_t length =
      iree_unicode_utf8_decode_sequence(data, size, &codepoint);
  return length ? length : 1;
}

// During a forward trie walk, only the last byte of an initial character
// may end a token. ASCII can never be part of a multibyte codepoint.
static inline bool iree_tokenizer_bpe_ends_character(
    const uint8_t* data, iree_host_size_t size, iree_host_size_t position,
    iree_host_size_t* character_end) {
  if (data[position] < 0x80) {
    return true;
  }
  if (position >= *character_end) {
    *character_end = position + iree_tokenizer_bpe_character_length(
                                    data + position, size - position);
  }
  return position + 1 == *character_end;
}

//===----------------------------------------------------------------------===//
// Table Construction (bpe_tables.c)
//===----------------------------------------------------------------------===//

// Builds histories on an unpublished model. The model owns any installed
// storage even if allocating the temporary merge workspace fails.
iree_status_t iree_tokenizer_bpe_build_backtrack_tables(
    iree_tokenizer_bpe_model_t* model);

// Tests whether the spelling merges to this token from the initial symbols.
static inline bool iree_tokenizer_bpe_is_token_reachable(
    const iree_tokenizer_bpe_model_t* model, uint32_t token) {
  return iree_any_bit_set(model->backtrack_tables.token_reachable[token / 64],
                          1ull << (token % 64));
}

//===----------------------------------------------------------------------===//
// Backtracking Algorithm (bpe_backtrack.c)
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_bpe_prefix_t {
  // Matched vocabulary ID, or -1 if no prefix matches.
  int32_t token_id;
  // Number of input bytes matched, bounded by the vocabulary spelling length.
  uint32_t length;
} iree_tokenizer_bpe_prefix_t;

// Finds the longest reachable prefix ending on an initial-symbol boundary.
// Only an exact whole-segment match may bypass merge ordering.
iree_tokenizer_bpe_prefix_t iree_tokenizer_bpe_match_prefix(
    const iree_tokenizer_bpe_model_t* model, const uint8_t* data,
    iree_host_size_t size, bool ignore_merges);

// Finds an interior boundary that no merge can cross for any continuation.
iree_host_size_t iree_tokenizer_bpe_find_split(
    const iree_tokenizer_bpe_model_t* model, iree_string_view_t input);

// Starts with the prefix found by the whole-segment lookup and populates
// the backtrack stack if the input can be covered by reachable tokens.
bool iree_tokenizer_bpe_backtrack_encode(
    const iree_tokenizer_bpe_model_t* model, iree_tokenizer_bpe_state_t* state,
    const uint8_t* segment_data, iree_host_size_t segment_size,
    iree_tokenizer_bpe_prefix_t candidate);

// Populates the stack with an independently encodable prefix of the
// remaining nonempty input. With open input the cut must hold for every
// continuation, even when all offered bytes fit the stack. Returns zero
// when the proof fails. Whole-word overrides only apply to complete words.
iree_host_size_t iree_tokenizer_bpe_backtrack_window(
    const iree_tokenizer_bpe_model_t* model, iree_tokenizer_bpe_state_t* state,
    const uint8_t* data, iree_host_size_t size, bool complete);

// Resolves a complete span by merging its surviving initial symbols in rank
// order. Results remain in the state so they can drain across output calls.
iree_status_t iree_tokenizer_bpe_encode_symbols(
    const iree_tokenizer_bpe_model_t* model, iree_tokenizer_bpe_state_t* state,
    iree_string_view_t segment);

//===----------------------------------------------------------------------===//
// Encoding State Machine (bpe_encode.c)
//===----------------------------------------------------------------------===//

// Encodes segments to tokens using the resumable state machine.
// These functions implement the iree_tokenizer_model_vtable_t interface.
iree_status_t iree_tokenizer_bpe_state_encode(
    iree_tokenizer_model_state_t* state,
    iree_const_byte_span_t transform_buffer,
    iree_tokenizer_segment_list_t segments,
    iree_tokenizer_token_output_t output,
    iree_host_size_t* out_segments_consumed, iree_host_size_t* out_token_count);

iree_status_t iree_tokenizer_bpe_state_finalize(
    iree_tokenizer_model_state_t* state, iree_tokenizer_token_output_t output,
    iree_host_size_t* out_token_count);

bool iree_tokenizer_bpe_state_has_pending(
    const iree_tokenizer_model_state_t* state);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_MODEL_BPE_STATE_H_
