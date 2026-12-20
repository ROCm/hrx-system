// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Immutable vocabulary storage transferred from the vocabulary builder.

#ifndef IREE_TOKENIZER_VOCAB_STORAGE_H_
#define IREE_TOKENIZER_VOCAB_STORAGE_H_

#include "iree/base/api.h"
#include "iree/tokenizer/vocab/vocab.h"
#include "iree/tokenizer/vocab/vocab_hash.h"

#ifdef __cplusplus
extern "C" {
#endif

// Sealing embeds the immutable token columns and spelling index here.
// Merge rules can still be appended and are transferred separately at build.
struct iree_tokenizer_vocab_t {
  // Allocator owning all vocabulary storage.
  iree_allocator_t allocator;

  // Embedded records indexed by ID. Gaps have ATTR_UNUSED set.
  const iree_tokenizer_token_t* tokens;
  // Embedded scores indexed by ID, or NULL if all scores are positive zero.
  const double* scores;
  // Actual number of tokens (excludes gaps).
  iree_host_size_t token_count;
  // Highest valid token ID (-1 if empty).
  int32_t max_token_id;
  // The model uses undecorated ByteLevel input and covers all 256 bytes.
  bool has_byte_alphabet;

  // Embedded spelling bytes referenced by the records.
  const uint8_t* string_data;
  // Length of the string table in bytes.
  iree_host_size_t string_size;

  // Hash table embedded in the vocabulary allocation.
  const iree_tokenizer_vocab_hash_t* hash;

  // Special token IDs.
  iree_tokenizer_special_ids_t special_ids;
  // Encoding fallback, independent of the declared unknown-token role.
  int32_t model_unknown_id;

  // BPE merge rules (owned, NULL for non-BPE vocabs).
  iree_tokenizer_merge_t* merges;
  // Number of merge rules.
  iree_host_size_t merge_count;

  // Maximum token text length in bytes across all tokens.
  // Computed during vocab build by tracking max(string_length).
  // Useful for buffer sizing and BPE window bounds.
  iree_host_size_t max_token_length;

  // Owned rank per merge, or NULL when insertion order determines priority.
  uint32_t* merge_ranks;
};

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_VOCAB_STORAGE_H_
