// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Builder for constructing vocabularies from external data sources.
//
// Example importing |count| spellings and scores in token ID order.
//
//   *out_vocab = NULL;
//   iree_tokenizer_vocab_builder_t* builder = NULL;
//   IREE_RETURN_IF_ERROR(
//       iree_tokenizer_vocab_builder_allocate(count, allocator, &builder));
//   iree_status_t status = iree_ok_status();
//   for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
//     status = iree_tokenizer_vocab_builder_add_token(
//         builder, spellings[i], scores[i], attributes[i]);
//   }
//   if (iree_status_is_ok(status)) {
//     status = iree_tokenizer_vocab_builder_set_special_token(
//         builder, IREE_TOKENIZER_SPECIAL_TOKEN_UNK, unknown_id);
//   }
//   if (iree_status_is_ok(status)) {
//     status = iree_tokenizer_vocab_builder_build(builder, out_vocab);
//   }
//   if (!iree_status_is_ok(status)) {
//     iree_tokenizer_vocab_builder_free(builder);
//   }
//   return status;

#ifndef IREE_TOKENIZER_VOCAB_BUILDER_H_
#define IREE_TOKENIZER_VOCAB_BUILDER_H_

#include "iree/base/api.h"
#include "iree/tokenizer/vocab/vocab.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// Vocab Builder
//===----------------------------------------------------------------------===//

// Opaque builder type for constructing vocabularies.
typedef struct iree_tokenizer_vocab_builder_t iree_tokenizer_vocab_builder_t;

// Allocates an empty vocab builder.
//
// |capacity_hint| pre-sizes internal arrays to avoid reallocation during
// token addition. Use 0 if the final size is unknown.
// |allocator| is used for all allocations during building.
// |out_builder| receives the allocated builder on success.
iree_status_t iree_tokenizer_vocab_builder_allocate(
    iree_host_size_t capacity_hint, iree_allocator_t allocator,
    iree_tokenizer_vocab_builder_t** out_builder);

// Adds a token to the vocabulary with implicit sequential ID.
//
// Tokens are assigned IDs in the order added (0, 1, 2, ...).
// Use this for sources where tokens are already ordered by ID.
//
// |text| is the token string (copied into the builder's string table).
// |score| is the Unigram log-probability score (use 0.0 for
// WordPiece/unscored). |attrs| are attribute flags for the token.
iree_status_t iree_tokenizer_vocab_builder_add_token(
    iree_tokenizer_vocab_builder_t* builder, iree_string_view_t text,
    double score, iree_tokenizer_token_attr_t attrs);

// Adds a token with an explicit ID (for out-of-order insertion).
//
// Use this when importing from sources where tokens aren't ordered by ID
// (e.g., JSON objects). Can be mixed freely with add_token() - the builder
// orders nonsequential IDs when sealing the vocabulary.
//
// |token_id| is the target ID for this token.
// |text| is the token string (copied into the builder's string table).
// |score| is the Unigram log-probability score (use 0.0 for
// WordPiece/unscored). |attrs| are attribute flags for the token.
iree_status_t iree_tokenizer_vocab_builder_add_token_with_id(
    iree_tokenizer_vocab_builder_t* builder, int32_t token_id,
    iree_string_view_t text, double score, iree_tokenizer_token_attr_t attrs);

// Sets a special token ID.
//
// Can be called even after the token set is sealed. Multiple calls for the
// same type overwrite the previous value. UNK also configures the model
// fallback for vocabularies consumed by BPE, WordPiece, and WordLevel.
// It must name a model token. Use bind_role for a metadata-only UNK.
// To skip the token during decode, also give it the SPECIAL attribute before
// sealing the token set.
//
// |type| identifies which special token (UNK, BOS, EOS, etc.).
// |token_id| is the ID of the token to mark as special (-1 to clear).
iree_status_t iree_tokenizer_vocab_builder_set_special_token(
    iree_tokenizer_vocab_builder_t* builder,
    iree_tokenizer_special_token_t type, int32_t token_id);

// Sets attributes on an existing token by ID.
//
// Use this to update attributes on a token that was already added.
// This is useful for fallback special token detection where the token is
// added first and then later discovered to be a special token.
//
// |token_id| is the target ID of the token to update.
// |attrs| are attribute flags to OR into the token's existing attributes.
//
// Returns NOT_FOUND if the token ID hasn't been added to the builder yet.
iree_status_t iree_tokenizer_vocab_builder_add_token_attrs(
    iree_tokenizer_vocab_builder_t* builder, int32_t token_id,
    iree_tokenizer_token_attr_t attrs);

// Overlays an added token on the model vocabulary. An existing ID keeps
// its spelling, score, and the flags describing that spelling (ADDED_ONLY
// and PREDECODED). Other attributes accumulate. A new ID is inserted
// with |attrs| and ADDED_ONLY.
//
// Use this when merging tokens from multiple sources where some tokens may
// already exist in the vocabulary (e.g., special tokens that may or may not
// overlap with the base vocabulary).
//
// |token_id| is the target ID for this token.
// |text| is the token string (only used if inserting; copied into string
// table). |score| is the Unigram log-probability score (only used if
// inserting). |attrs| are attribute flags to set/add on the token.
iree_status_t iree_tokenizer_vocab_builder_ensure_token(
    iree_tokenizer_vocab_builder_t* builder, int32_t token_id,
    iree_string_view_t text, double score, iree_tokenizer_token_attr_t attrs);

// Seals the token set and builds its text-to-ID lookup index.
//
// Sealing is idempotent. Tokens and their attributes may no longer be added or
// changed after this call succeeds. Merge rules and special token IDs remain
// mutable until build(). Sealing packs the initialized records, spelling
// bytes, and lookup index into their final allocation and releases the
// builder's spare capacity. Failure leaves the token set mutable.
iree_status_t iree_tokenizer_vocab_builder_seal_tokens(
    iree_tokenizer_vocab_builder_t* builder);

// Looks up a token in a sealed builder.
// Returns the token ID if found, or -1 if absent.
// The token set must have been sealed successfully before calling this.
int32_t iree_tokenizer_vocab_builder_lookup(
    const iree_tokenizer_vocab_builder_t* builder, iree_string_view_t text);

// Looks up an original model spelling in a sealed builder. Returns -1 for
// absent, unused, or added-only entries. Attributes overlaid on a model
// entry preserve its membership in the model.
int32_t iree_tokenizer_vocab_builder_lookup_model_token(
    const iree_tokenizer_vocab_builder_t* builder, iree_string_view_t text);

// Borrows an original model spelling by ID from a sealed builder. Absent,
// unused, and added-only IDs return an empty view. The spelling remains
// valid until the builder is freed or, after build(), the vocabulary is freed.
iree_string_view_t iree_tokenizer_vocab_builder_model_token_text(
    const iree_tokenizer_vocab_builder_t* builder, int32_t token_id);

// Records on a sealed builder that the model uses undecorated ByteLevel
// input and supplies an original vocabulary token for every byte.
void iree_tokenizer_vocab_builder_set_byte_alphabet(
    iree_tokenizer_vocab_builder_t* builder);

// Binds a declared role to a spelling in the sealed vocabulary. This
// metadata controls neither the model's unknown fallback nor token
// attributes. In particular, a role alone never causes decode filtering.
iree_status_t iree_tokenizer_vocab_builder_bind_role(
    iree_tokenizer_vocab_builder_t* builder,
    iree_tokenizer_special_token_t role, iree_string_view_t spelling);

// Adds a BPE merge rule with its insertion index as its rank (0 first).
// The result is the vocabulary token whose spelling is the concatenation of
// the left and right spellings.
iree_status_t iree_tokenizer_vocab_builder_add_merge(
    iree_tokenizer_vocab_builder_t* builder, uint32_t left_id,
    uint32_t right_id);

// Adds a BPE rule with an explicit rank in [0, UINT32_MAX). Lower ranks
// merge first. Among equally ranked adjacent pairs, the leftmost wins after
// each merge. Every pair must be unique when using explicit ranks.
//
// To import score-based BPE, assign a rank to each distinct result score in
// descending order and use it for every eligible decomposition of that result.
// Rules added with add_merge() still take their insertion index as their rank.
iree_status_t iree_tokenizer_vocab_builder_add_merge_with_rank(
    iree_tokenizer_vocab_builder_t* builder, uint32_t left_id,
    uint32_t right_id, uint32_t rank);

// Finalizes the vocabulary and transfers ownership.
//
// On success the builder is freed and must not be used again. On failure
// the caller still owns the builder. A failed seal leaves the token set
// mutable. If special ID validation fails, the tokens are sealed but the
// caller can correct the special IDs and retry build().
//
// |out_vocab| receives the constructed vocabulary on success or NULL on error.
iree_status_t iree_tokenizer_vocab_builder_build(
    iree_tokenizer_vocab_builder_t* builder,
    iree_tokenizer_vocab_t** out_vocab);

// Frees a builder without building a vocabulary.
//
// Call this when abandoning construction, including after a failed build().
// After a successful build() the builder is already freed.
void iree_tokenizer_vocab_builder_free(iree_tokenizer_vocab_builder_t* builder);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_VOCAB_BUILDER_H_
