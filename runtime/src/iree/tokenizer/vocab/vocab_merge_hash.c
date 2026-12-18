// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/vocab/vocab_merge_hash.h"

#include "iree/base/api.h"
#include "iree/tokenizer/vocab/vocab_storage.h"

//===----------------------------------------------------------------------===//
// Implementation
//===----------------------------------------------------------------------===//

iree_status_t iree_tokenizer_vocab_merge_hash_build(
    const iree_tokenizer_vocab_t* vocab, iree_allocator_t allocator,
    iree_tokenizer_vocab_merge_hash_t** out_hash) {
  IREE_ASSERT_ARGUMENT(vocab);
  IREE_ASSERT_ARGUMENT(out_hash);
  *out_hash = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_host_size_t merge_count = vocab->merge_count;
  if (merge_count > (IREE_HOST_SIZE_MAX - 6) / 10) {
    IREE_RETURN_AND_END_ZONE(
        z0,
        iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                         "too many BPE merge rules: %" PRIhsz, merge_count));
  }
  // Round to a power of two with at most 70% of the slots occupied.
  // One empty slot lets a vocabulary without merges use the same lookup.
  iree_host_size_t min_capacity = (merge_count * 10 + 6) / 7;
  iree_host_size_t capacity = 1;
  while (capacity < min_capacity) {
    capacity *= 2;
  }

  // The sparse probe array indexes a dense column of result IDs.
  iree_host_size_t total_size = 0;
  iree_host_size_t results_offset = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, IREE_STRUCT_LAYOUT(
              sizeof(iree_tokenizer_vocab_merge_hash_t), &total_size,
              IREE_STRUCT_FIELD_FAM(capacity, uint32_t),
              IREE_STRUCT_FIELD(merge_count, int32_t, &results_offset)));

  iree_tokenizer_vocab_merge_hash_t* hash = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc_uninitialized(allocator, total_size,
                                              (void**)&hash));

  hash->allocator = allocator;
  hash->rules = vocab->merges;
  hash->ranks = vocab->merge_ranks;
  hash->results = (int32_t*)((uint8_t*)hash + results_offset);
  hash->slot_mask = capacity - 1;
  memset(hash->slots, 0xFF, capacity * sizeof(*hash->slots));

  if (merge_count == 0) {
    *out_hash = hash;
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }

  // A valid merge result is a vocabulary token, so one maximum-length token
  // buffer can resolve every rule. Keep the scratch allocation out of the loop.
  iree_host_size_t max_length = iree_tokenizer_vocab_max_token_length(vocab);
  char* concat_buffer = NULL;
  iree_status_t status = iree_allocator_malloc_uninitialized(
      allocator, iree_max(max_length, 1), (void**)&concat_buffer);

  // Validate the model's rules before publishing the immutable table. A found
  // entry must always contain a valid result ID for the encoding hot path.
  const iree_tokenizer_token_t* tokens = iree_tokenizer_vocab_tokens(vocab);
  for (iree_host_size_t i = 0; i < merge_count && iree_status_is_ok(status);
       ++i) {
    iree_tokenizer_merge_t merge = hash->rules[i];
    iree_string_view_t left_text =
        iree_tokenizer_vocab_token_text(vocab, merge.left_id);
    iree_string_view_t right_text =
        iree_tokenizer_vocab_token_text(vocab, merge.right_id);
    if (left_text.size == 0 || right_text.size == 0 ||
        iree_any_bit_set(tokens[merge.left_id].attributes |
                             tokens[merge.right_id].attributes,
                         IREE_TOKENIZER_TOKEN_ATTR_ADDED_ONLY)) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "BPE merge %" PRIhsz
          " references missing or empty model token (%" PRIu32 ", %" PRIu32 ")",
          i, merge.left_id, merge.right_id);
      continue;
    }

    int32_t result_id = -1;
    if (left_text.size <= max_length - right_text.size) {
      iree_host_size_t concat_length = left_text.size + right_text.size;
      memcpy(concat_buffer, left_text.data, left_text.size);
      memcpy(concat_buffer + left_text.size, right_text.data, right_text.size);
      result_id = iree_tokenizer_vocab_lookup(
          vocab, iree_make_string_view(concat_buffer, concat_length));
    }
    if (result_id < 0 ||
        iree_any_bit_set(tokens[result_id].attributes,
                         IREE_TOKENIZER_TOKEN_ATTR_ADDED_ONLY)) {
      status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                           "BPE merge %" PRIhsz " result for tokens (%" PRIu32
                           ", %" PRIu32 ") is absent from the model vocabulary",
                           i, merge.left_id, merge.right_id);
      continue;
    }

    hash->results[i] = result_id;
    uint64_t key =
        iree_tokenizer_merge_hash_pack_key(merge.left_id, merge.right_id);
    iree_host_size_t digest = iree_tokenizer_merge_hash_fn(key);
    iree_host_size_t index = iree_tokenizer_merge_hash_probe(hash, key, digest);
    if (hash->slots[index] != UINT32_MAX) {
      // Ordered rules give the first occurrence priority. Explicitly
      // ranked rules must assign a single priority to each pair.
      if (hash->ranks) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "duplicate ranked BPE pair (%" PRIu32
                                  ", %" PRIu32 ") at index %" PRIhsz,
                                  merge.left_id, merge.right_id, i);
      }
      continue;
    }
    hash->slots[index] = (uint32_t)(digest & ~hash->slot_mask) | (uint32_t)i;
  }

  iree_allocator_free(allocator, concat_buffer);
  if (iree_status_is_ok(status)) {
    *out_hash = hash;
  } else {
    iree_tokenizer_vocab_merge_hash_free(hash);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

void iree_tokenizer_vocab_merge_hash_free(
    iree_tokenizer_vocab_merge_hash_t* hash) {
  if (!hash) {
    return;
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_allocator_free(hash->allocator, hash);
  IREE_TRACE_ZONE_END(z0);
}
