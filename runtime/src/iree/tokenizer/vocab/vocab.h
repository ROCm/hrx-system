// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Immutable vocabulary for tokenization.
//
// A vocab contains a token array (ID → text mapping), a string table, and a
// hash table for fast lookup (text → ID). Vocabs are constructed via
// iree_tokenizer_vocab_builder and are immutable after construction.
//
// Ownership Model:
// Vocabs use single-owner semantics with ownership transfer (not reference
// counting). A vocab is typically built once and then transferred to a
// tokenizer via iree_tokenizer_*_allocate(), which takes ownership. After
// transfer, the caller must not use the vocab pointer - the tokenizer owns it
// and will free it when the tokenizer is freed. This design avoids the
// overhead of atomic reference counting for objects that are not shared.

#ifndef IREE_TOKENIZER_VOCAB_H_
#define IREE_TOKENIZER_VOCAB_H_

#include "iree/base/api.h"
#include "iree/tokenizer/vocab/token.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// Vocab
//===----------------------------------------------------------------------===//

// Opaque immutable vocabulary type.
// Constructed via iree_tokenizer_vocab_builder_build().
typedef struct iree_tokenizer_vocab_t iree_tokenizer_vocab_t;

// Returns the highest ID with this spelling, or -1 if absent.
int32_t iree_tokenizer_vocab_lookup(const iree_tokenizer_vocab_t* vocab,
                                    iree_string_view_t text);

// Looks up a spelling in the original model vocabulary. Supplemental
// entries can share a spelling with a model token. Only the latter can
// participate in model encoding. Returns the highest matching model ID,
// or -1 if absent.
int32_t iree_tokenizer_vocab_lookup_model_token(
    const iree_tokenizer_vocab_t* vocab, iree_string_view_t text);

// Resolves the model's <0x00> through <0xFF> byte fallback spellings.
// Missing entries are -1. Each encoder checks that a whole sequence of
// bytes has fallback IDs before emitting any of them.
void iree_tokenizer_vocab_resolve_byte_fallback(
    const iree_tokenizer_vocab_t* vocab, int32_t out_ids[256]);

// Returns the spelling of a token, including a non-NULL view for a token
// with an empty spelling. A missing ID (gap or out of range) returns NULL
// data and zero length.
iree_string_view_t iree_tokenizer_vocab_token_text(
    const iree_tokenizer_vocab_t* vocab, int32_t token_id);

// Like token_text, with supplemental IDs treated as missing.
iree_string_view_t iree_tokenizer_vocab_model_token_text(
    const iree_tokenizer_vocab_t* vocab, int32_t token_id);

// Returns the score for a token ID (Unigram log probability, 0.0 for unscored).
// Returns 0.0 if token_id is out of range.
double iree_tokenizer_vocab_token_score(const iree_tokenizer_vocab_t* vocab,
                                        int32_t token_id);

// Returns the attributes for a token ID.
// Returns ATTR_NONE if token_id is out of range.
iree_tokenizer_token_attr_t iree_tokenizer_vocab_token_attrs(
    const iree_tokenizer_vocab_t* vocab, int32_t token_id);

// Returns the capacity of the vocabulary (max_token_id + 1).
// This is the size of the token array, suitable for bounds checking and
// iteration. For sparse vocabularies, this may be larger than the actual
// token count due to gap slots marked ATTR_UNUSED.
iree_host_size_t iree_tokenizer_vocab_capacity(
    const iree_tokenizer_vocab_t* vocab);

// Returns the number of active tokens in the vocabulary.
// For sparse vocabularies, this excludes gap slots (ATTR_UNUSED entries).
iree_host_size_t iree_tokenizer_vocab_token_count(
    const iree_tokenizer_vocab_t* vocab);

// Returns the token array for building index structures (trie, etc.).
// The returned pointer is valid for the lifetime of the vocab.
// Models that need to build their own index structures (e.g., BPE trie for
// greedy encoding) use these accessors instead of the storage representation.
const iree_tokenizer_token_t* iree_tokenizer_vocab_tokens(
    const iree_tokenizer_vocab_t* vocab);

// Returns the encoding fallback, or -1 when the model declares none.
int32_t iree_tokenizer_vocab_model_unknown_id(
    const iree_tokenizer_vocab_t* vocab);

// True if the importer established that each byte reaching the BPE model
// starts as a token. Merges cannot bridge a run of missing bytes, though
// an unresolved segment can still exceed the initial encoder workspace.
bool iree_tokenizer_vocab_has_byte_alphabet(
    const iree_tokenizer_vocab_t* vocab);

// Returns the special token roles. The unknown role normally names the
// model fallback, but explicit metadata can bind it independently.
iree_tokenizer_special_ids_t iree_tokenizer_vocab_special_ids(
    const iree_tokenizer_vocab_t* vocab);

// Returns the number of BPE merge rules (0 for non-BPE vocabs).
iree_host_size_t iree_tokenizer_vocab_merge_count(
    const iree_tokenizer_vocab_t* vocab);

// Returns the string table as a byte span for building index structures.
// The returned span is valid for the lifetime of the vocab.
iree_const_byte_span_t iree_tokenizer_vocab_string_table(
    const iree_tokenizer_vocab_t* vocab);

// Returns a merge rule by insertion index.
// Returns {0, 0} if the index is out of range or vocab has no merges.
iree_tokenizer_merge_t iree_tokenizer_vocab_merge(
    const iree_tokenizer_vocab_t* vocab, iree_host_size_t index);

// Returns the BPE ranks in insertion order. NULL means to use each rule's
// index as its rank. Lower ranks win. The array, if present, contains one
// entry per merge and is borrowed for the lifetime of the vocabulary.
const uint32_t* iree_tokenizer_vocab_merge_ranks(
    const iree_tokenizer_vocab_t* vocab);

// Returns the maximum token text length in bytes.
// This is the longest string_length across all tokens in the vocabulary.
// Useful for buffer sizing (e.g., BPE sliding window bounds).
iree_host_size_t iree_tokenizer_vocab_max_token_length(
    const iree_tokenizer_vocab_t* vocab);

// Frees a vocabulary.
//
// Note: This is typically called by iree_tokenizer_free() when the tokenizer
// owns the vocab. Direct calls are only needed when a vocab is created but
// not transferred to a tokenizer (e.g., on error paths before allocation).
void iree_tokenizer_vocab_free(iree_tokenizer_vocab_t* vocab);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_VOCAB_H_
