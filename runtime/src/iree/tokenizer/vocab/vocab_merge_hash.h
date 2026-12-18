// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_VOCAB_MERGE_HASH_H_
#define IREE_TOKENIZER_VOCAB_MERGE_HASH_H_

#include "iree/base/api.h"
#include "iree/tokenizer/vocab/vocab.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// iree_tokenizer_vocab_merge_hash_t
//===----------------------------------------------------------------------===//

// Result of a merge hash lookup containing the merge rank and result token.
typedef struct iree_tokenizer_merge_hash_result_t {
  // Merge priority where 0 is highest priority (applied first).
  // Set to UINT32_MAX if no merge exists for the given pair.
  uint32_t rank;
  // Token ID produced by merging the left and right tokens.
  // Only valid when rank != UINT32_MAX.
  int32_t result_id;
} iree_tokenizer_merge_hash_result_t;

// Returns a result indicating no merge exists for a token pair.
static inline iree_tokenizer_merge_hash_result_t
iree_tokenizer_merge_hash_result_none(void) {
  iree_tokenizer_merge_hash_result_t result = {UINT32_MAX, -1};
  return result;
}

// Returns true if the result indicates a valid merge exists.
static inline bool iree_tokenizer_merge_hash_result_is_valid(
    iree_tokenizer_merge_hash_result_t result) {
  return result.rank != UINT32_MAX;
}

// Immutable index from a pair of adjacent tokens to a BPE merge rule. The
// vocabulary already holds the operands and any explicit ranks in insertion
// order. Only the probe slots and resolved result IDs belong to the model.
typedef struct iree_tokenizer_vocab_merge_hash_t {
  // Allocator owning the index and its embedded arrays.
  iree_allocator_t allocator;
  // Borrowed pairs in rule order.
  const iree_tokenizer_merge_t* rules;
  // Borrowed priorities, or NULL when rule order determines priority.
  const uint32_t* ranks;
  // Resolved ID of each rule's concatenated spelling, indexed by ordinal.
  int32_t* results;
  // Power-of-two slot count minus one. Every rule ordinal fits in these bits.
  iree_host_size_t slot_mask;
  // Rule ordinal in the low bits, hash in the rest. The table has more
  // slots than rules, so UINT32_MAX is always available to mark an empty slot.
  uint32_t slots[];
} iree_tokenizer_vocab_merge_hash_t;

// Builds a merge hash table from a vocabulary's merge rules.
// Each entry takes its explicit rank or the rule's insertion index. Explicitly
// ranked pairs must be unique. Both operands and their concatenation must be
// nonempty model vocabulary tokens. The vocabulary must outlive the index.
// On failure, |out_hash| is NULL.
iree_status_t iree_tokenizer_vocab_merge_hash_build(
    const iree_tokenizer_vocab_t* vocab, iree_allocator_t allocator,
    iree_tokenizer_vocab_merge_hash_t** out_hash);

// Packs two token IDs into a single 64-bit key for hash lookup.
static inline uint64_t iree_tokenizer_merge_hash_pack_key(int32_t left_id,
                                                          int32_t right_id) {
  return ((uint64_t)(uint32_t)left_id << 32) | (uint64_t)(uint32_t)right_id;
}

// Murmur3 64-bit finalizer: excellent mixing for packed integer keys.
// Our keys are (left_id << 32) | right_id where IDs are typically 0-50000.
// The XOR-shift-multiply pattern mixes all 64 bits thoroughly.
static inline iree_host_size_t iree_tokenizer_merge_hash_fn(uint64_t key) {
  uint64_t x = key;
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return (iree_host_size_t)x;
}

// Find the matching pair or an empty slot. The high hash bits reject most
// misses without accessing the rule array. An exact pair check decides hits.
static inline iree_host_size_t iree_tokenizer_merge_hash_probe(
    const iree_tokenizer_vocab_merge_hash_t* hash, uint64_t key,
    iree_host_size_t digest) {
  iree_host_size_t index = digest & hash->slot_mask;
  uint32_t mask = (uint32_t)hash->slot_mask;
  uint32_t slot;
  while ((slot = hash->slots[index]) != UINT32_MAX) {
    if (((slot ^ (uint32_t)digest) & ~mask) == 0) {
      iree_tokenizer_merge_t rule = hash->rules[slot & mask];
      if (iree_tokenizer_merge_hash_pack_key(rule.left_id, rule.right_id) ==
          key) {
        break;
      }
    }
    index = (index + 1) & hash->slot_mask;
  }
  return index;
}

// Looks up a merge by token pair, returning the rank and result token.
// Returns a result with rank=UINT32_MAX if no merge exists for the pair.
// Inlined for performance - called frequently in BPE pair validation.
static IREE_ATTRIBUTE_ALWAYS_INLINE iree_tokenizer_merge_hash_result_t
iree_tokenizer_vocab_merge_hash_lookup(
    const iree_tokenizer_vocab_merge_hash_t* hash, int32_t left_token_id,
    int32_t right_token_id) {
  if (!hash) {
    return iree_tokenizer_merge_hash_result_none();
  }

  uint64_t key =
      iree_tokenizer_merge_hash_pack_key(left_token_id, right_token_id);
  iree_host_size_t index = iree_tokenizer_merge_hash_probe(
      hash, key, iree_tokenizer_merge_hash_fn(key));
  uint32_t slot = hash->slots[index];
  if (slot == UINT32_MAX) {
    return iree_tokenizer_merge_hash_result_none();
  }
  uint32_t ordinal = slot & (uint32_t)hash->slot_mask;
  iree_tokenizer_merge_hash_result_t result = {
      hash->ranks ? hash->ranks[ordinal] : ordinal,
      hash->results[ordinal],
  };
  return result;
}

// Frees a merge hash table and all associated memory.
void iree_tokenizer_vocab_merge_hash_free(
    iree_tokenizer_vocab_merge_hash_t* hash);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_VOCAB_MERGE_HASH_H_
