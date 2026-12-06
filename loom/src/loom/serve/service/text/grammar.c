// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string.h>

#include "iree/tokenizer/vocab/vocab.h"
#include "loom/serve/service/text/grammar_internal.h"

void loom_serve_text_grammar_free(loom_serve_text_grammar_t* grammar) {
  if (!grammar) {
    return;
  }
  iree_allocator_t host_allocator = grammar->host_allocator;
  uint32_t* active_mask = grammar->active_mask;
  if (grammar->vtable && grammar->vtable->destroy) {
    grammar->vtable->destroy(grammar);
  }
  iree_allocator_free(host_allocator, active_mask);
  iree_allocator_free(host_allocator, grammar);
}

const uint32_t* loom_serve_text_grammar_compute_mask(
    loom_serve_text_grammar_t* grammar) {
  grammar->vtable->fill_mask(grammar, grammar->active_mask);
  const iree_host_size_t vocab_size =
      (iree_host_size_t)grammar->model_vocab_size;
  const iree_host_size_t mask_words = grammar->mask_words;
  const iree_host_size_t rem_bits = vocab_size & 31u;
  if (mask_words && rem_bits) {
    grammar->active_mask[mask_words - 1] &= (1u << rem_bits) - 1u;
  }
  if (grammar->eos_token >= 0 &&
      grammar->eos_token < grammar->model_vocab_size) {
    const uint32_t eos_id = (uint32_t)grammar->eos_token;
    if (grammar->vtable->allows_eos(grammar)) {
      grammar->active_mask[eos_id >> 5] |= (1u << (eos_id & 31u));
    } else {
      grammar->active_mask[eos_id >> 5] &= ~(1u << (eos_id & 31u));
    }
  }
  return grammar->active_mask;
}

static iree_status_t loom_serve_text_grammar_token_slice(
    const loom_serve_text_grammar_t* grammar, int32_t token_id,
    iree_string_view_t* out_bytes, bool* out_is_byte_token,
    bool* out_is_excluded) {
  const loom_runtime_vocab_mask_cache_t* cache = grammar->vocab_cache;
  *out_bytes = iree_string_view_empty();
  *out_is_byte_token = false;
  *out_is_excluded = false;
  if (token_id < 0 || (iree_host_size_t)token_id >= cache->vocab_capacity) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "token id %d out of grammar vocab bounds",
                            token_id);
  }
  const uint32_t uid = (uint32_t)token_id;
  *out_is_excluded =
      (cache->excluded_bitmap[uid >> 5] & (1u << (uid & 31u))) != 0;
  *out_is_byte_token = loom_runtime_vocab_mask_cache_is_byte_token(cache, uid);
  if (grammar->is_first_token && cache->position_sensitive &&
      !*out_is_byte_token) {
    *out_bytes =
        iree_tokenizer_vocab_table_first_token_text(cache->tokenizer, token_id);
  } else {
    const uint32_t start = cache->offsets[uid];
    const uint32_t end = cache->offsets[uid + 1];
    *out_bytes =
        iree_make_string_view((const char*)(cache->data + start), end - start);
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_grammar_advance_token(
    loom_serve_text_grammar_t* grammar, int32_t token_id) {
  if (token_id == grammar->eos_token) {
    if (!grammar->vtable->allows_eos(grammar)) {
      return iree_make_status(IREE_STATUS_INTERNAL,
                              "grammar rejected EOS before root completion");
    }
    return iree_ok_status();
  }
  iree_string_view_t bytes;
  bool is_byte_token = false;
  bool is_excluded = false;
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_token_slice(
      grammar, token_id, &bytes, &is_byte_token, &is_excluded));
  if (is_excluded || bytes.size == 0) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "grammar received excluded or empty token %d",
                            token_id);
  }
  IREE_RETURN_IF_ERROR(
      grammar->vtable->step_bytes(grammar, bytes, is_byte_token));
  grammar->accepted_hash =
      loom_grammar_fnv1a_append(grammar->accepted_hash, bytes.data, bytes.size);
  grammar->accepted_byte_count += bytes.size;
  grammar->is_first_token = false;
  return iree_ok_status();
}

bool loom_serve_text_grammar_allows_eos(
    const loom_serve_text_grammar_t* grammar) {
  return grammar && grammar->vtable->allows_eos(grammar);
}

bool loom_serve_text_grammar_matches_content(
    const loom_serve_text_grammar_t* grammar, iree_string_view_t content) {
  if (!grammar) {
    return true;
  }
  if (content.size != grammar->accepted_byte_count) {
    return false;
  }
  const uint64_t hash = loom_grammar_fnv1a_append(LOOM_GRAMMAR_FNV1A_OFFSET,
                                                  content.data, content.size);
  return hash == grammar->accepted_hash;
}

void loom_serve_text_grammar_format_state(
    const loom_serve_text_grammar_t* grammar, char* buffer,
    iree_host_size_t capacity) {
  if (!capacity) {
    return;
  }
  if (!grammar) {
    buffer[0] = '\0';
    return;
  }
  grammar->vtable->format_state(grammar, buffer, capacity);
}

bool loom_serve_text_grammar_accepts_bytes(
    const loom_serve_text_grammar_t* grammar, iree_string_view_t bytes,
    bool is_byte_token) {
  return grammar &&
         grammar->vtable->accepts_bytes(grammar, bytes, is_byte_token);
}

iree_status_t loom_serve_text_grammar_advance_bytes(
    loom_serve_text_grammar_t* grammar, iree_string_view_t bytes,
    bool is_byte_token) {
  if (!grammar) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "null grammar");
  }
  IREE_RETURN_IF_ERROR(
      grammar->vtable->step_bytes(grammar, bytes, is_byte_token));
  grammar->accepted_hash =
      loom_grammar_fnv1a_append(grammar->accepted_hash, bytes.data, bytes.size);
  grammar->accepted_byte_count += bytes.size;
  grammar->is_first_token = false;
  return iree_ok_status();
}

void loom_grammar_patch_first_tokens(const loom_serve_text_grammar_t* base,
                                     loom_grammar_token_accept_fn_t accepts,
                                     const void* state, uint32_t* out_mask) {
  const loom_runtime_vocab_mask_cache_t* cache = base->vocab_cache;
  if (!cache->position_sensitive) {
    return;
  }
  const uint32_t vocab_limit =
      (uint32_t)(cache->vocab_capacity <
                         (iree_host_size_t)base->model_vocab_size
                     ? cache->vocab_capacity
                     : (iree_host_size_t)base->model_vocab_size);
  const uint32_t* diff_ids = cache->first_token_diff_ids;
  const iree_host_size_t diff_count = cache->first_token_diff_count;
  for (iree_host_size_t k = 0; k < diff_count; ++k) {
    const uint32_t id = diff_ids[k];
    if (id >= vocab_limit ||
        loom_runtime_vocab_mask_cache_is_byte_token(cache, id)) {
      continue;
    }
    const iree_string_view_t first =
        iree_tokenizer_vocab_table_first_token_text(cache->tokenizer,
                                                    (int32_t)id);
    if (accepts(state, (const uint8_t*)first.data, first.size, false)) {
      loom_grammar_set_bit(out_mask, id);
    } else {
      loom_grammar_clear_bit(out_mask, id);
    }
  }
}
