// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/vocab/vocab.h"

#include "iree/base/api.h"
#include "iree/tokenizer/vocab/vocab_hash.h"
#include "iree/tokenizer/vocab/vocab_storage.h"

//===----------------------------------------------------------------------===//
// Implementation
//===----------------------------------------------------------------------===//

int32_t iree_tokenizer_vocab_lookup(const iree_tokenizer_vocab_t* vocab,
                                    iree_string_view_t text) {
  if (!vocab) {
    return -1;
  }
  return iree_tokenizer_vocab_hash_lookup(vocab->hash, text);
}

int32_t iree_tokenizer_vocab_lookup_model_token(
    const iree_tokenizer_vocab_t* vocab, iree_string_view_t text) {
  return iree_tokenizer_vocab_hash_lookup_excluding(
      vocab ? vocab->hash : NULL, text, IREE_TOKENIZER_TOKEN_ATTR_ADDED_ONLY);
}

void iree_tokenizer_vocab_resolve_byte_fallback(
    const iree_tokenizer_vocab_t* vocab, int32_t out_ids[256]) {
  static const char digits[] = "0123456789ABCDEF";
  char spelling[] = "<0x00>";
  for (unsigned byte = 0; byte < 256; ++byte) {
    spelling[3] = digits[byte >> 4];
    spelling[4] = digits[byte & 15];
    out_ids[byte] = iree_tokenizer_vocab_lookup_model_token(
        vocab, iree_make_string_view(spelling, sizeof(spelling) - 1));
  }
}

static iree_string_view_t iree_tokenizer_vocab_text_excluding(
    const iree_tokenizer_vocab_t* vocab, int32_t token_id,
    iree_tokenizer_token_attr_t excluded_attrs) {
  if (!vocab || token_id < 0 || token_id > vocab->max_token_id) {
    return iree_string_view_empty();
  }
  const iree_tokenizer_token_t* token = &vocab->tokens[token_id];
  if (iree_any_bit_set(token->attributes, excluded_attrs)) {
    return iree_string_view_empty();
  }
  return iree_make_string_view(
      (const char*)vocab->string_data + token->string_offset,
      token->string_length);
}

iree_string_view_t iree_tokenizer_vocab_token_text(
    const iree_tokenizer_vocab_t* vocab, int32_t token_id) {
  return iree_tokenizer_vocab_text_excluding(vocab, token_id,
                                             IREE_TOKENIZER_TOKEN_ATTR_UNUSED);
}

iree_string_view_t iree_tokenizer_vocab_model_token_text(
    const iree_tokenizer_vocab_t* vocab, int32_t token_id) {
  return iree_tokenizer_vocab_text_excluding(
      vocab, token_id,
      IREE_TOKENIZER_TOKEN_ATTR_UNUSED | IREE_TOKENIZER_TOKEN_ATTR_ADDED_ONLY);
}

double iree_tokenizer_vocab_token_score(const iree_tokenizer_vocab_t* vocab,
                                        int32_t token_id) {
  if (!vocab || !vocab->scores || token_id < 0 ||
      token_id > vocab->max_token_id) {
    return 0.0f;
  }
  return vocab->scores[token_id];
}

iree_tokenizer_token_attr_t iree_tokenizer_vocab_token_attrs(
    const iree_tokenizer_vocab_t* vocab, int32_t token_id) {
  if (!vocab || token_id < 0 || token_id > vocab->max_token_id) {
    return IREE_TOKENIZER_TOKEN_ATTR_NONE;
  }
  return vocab->tokens[token_id].attributes;
}

iree_host_size_t iree_tokenizer_vocab_capacity(
    const iree_tokenizer_vocab_t* vocab) {
  // Returns array size (max_token_id + 1) for bounds checking.
  // This may be larger than actual token count for sparse vocabs.
  return vocab ? (iree_host_size_t)(vocab->max_token_id + 1) : 0;
}

iree_host_size_t iree_tokenizer_vocab_token_count(
    const iree_tokenizer_vocab_t* vocab) {
  return vocab ? vocab->token_count : 0;
}

const iree_tokenizer_token_t* iree_tokenizer_vocab_tokens(
    const iree_tokenizer_vocab_t* vocab) {
  return vocab ? vocab->tokens : NULL;
}

int32_t iree_tokenizer_vocab_model_unknown_id(
    const iree_tokenizer_vocab_t* vocab) {
  return vocab ? vocab->model_unknown_id : -1;
}

bool iree_tokenizer_vocab_has_byte_alphabet(
    const iree_tokenizer_vocab_t* vocab) {
  return vocab && vocab->has_byte_alphabet;
}

iree_tokenizer_special_ids_t iree_tokenizer_vocab_special_ids(
    const iree_tokenizer_vocab_t* vocab) {
  if (!vocab) {
    return iree_tokenizer_special_ids_none();
  }
  return vocab->special_ids;
}

iree_host_size_t iree_tokenizer_vocab_merge_count(
    const iree_tokenizer_vocab_t* vocab) {
  return vocab ? vocab->merge_count : 0;
}

iree_const_byte_span_t iree_tokenizer_vocab_string_table(
    const iree_tokenizer_vocab_t* vocab) {
  if (!vocab) {
    iree_const_byte_span_t empty = iree_const_byte_span_empty();
    return empty;
  }
  iree_const_byte_span_t span = {vocab->string_data, vocab->string_size};
  return span;
}

iree_tokenizer_merge_t iree_tokenizer_vocab_merge(
    const iree_tokenizer_vocab_t* vocab, iree_host_size_t index) {
  iree_tokenizer_merge_t empty = {0, 0};
  if (!vocab || !vocab->merges || index >= vocab->merge_count) {
    return empty;
  }
  return vocab->merges[index];
}

const uint32_t* iree_tokenizer_vocab_merge_ranks(
    const iree_tokenizer_vocab_t* vocab) {
  return vocab ? vocab->merge_ranks : NULL;
}

iree_host_size_t iree_tokenizer_vocab_max_token_length(
    const iree_tokenizer_vocab_t* vocab) {
  IREE_ASSERT_ARGUMENT(vocab);
  return vocab->max_token_length;
}

void iree_tokenizer_vocab_free(iree_tokenizer_vocab_t* vocab) {
  if (!vocab) {
    return;
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_allocator_t allocator = vocab->allocator;

  // Merge columns outlive token sealing and are owned separately.
  iree_allocator_free(allocator, vocab->merges);
  iree_allocator_free(allocator, vocab->merge_ranks);
  iree_allocator_free(allocator, vocab);
  IREE_TRACE_ZONE_END(z0);
}
