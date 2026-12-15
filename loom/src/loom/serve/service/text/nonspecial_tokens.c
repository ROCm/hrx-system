// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/nonspecial_tokens.h"

#include <string.h>

#include "iree/base/internal/json.h"
#include "iree/tokenizer/vocab/vocab.h"

static iree_status_t loom_serve_text_nonspecial_tokens_count(
    void* self, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  if (type != IREE_JSON_VALUE_TYPE_STRING) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "nonspecial_tokens must contain token strings");
  }
  *(iree_host_size_t*)self = index + 1;
  return iree_ok_status();
}

static iree_status_t loom_serve_text_nonspecial_tokens_resolve_one(
    void* self, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_text_nonspecial_tokens_t* tokens = self;
  char* name = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(tokens->host_allocator,
                                             value.size + 1, (void**)&name));
  iree_host_size_t length = 0;
  iree_status_t status =
      iree_json_unescape_string(value, value.size, name, &length);
  if (iree_status_is_ok(status)) {
    const iree_string_view_t token_name = iree_make_string_view(name, length);
    tokens->ids[index] = iree_tokenizer_vocab_lookup(tokens->vocab, token_name);
    if (tokens->ids[index] < 0) {
      status = iree_make_status(
          IREE_STATUS_NOT_FOUND,
          "nonspecial token '%.*s' is not in the tokenizer vocabulary",
          (int)token_name.size, token_name.data);
    }
  }
  iree_allocator_free(tokens->host_allocator, name);
  return status;
}

iree_status_t loom_serve_text_nonspecial_tokens_resolve(
    const iree_tokenizer_t* tokenizer, iree_string_view_t names,
    iree_allocator_t host_allocator,
    loom_serve_text_nonspecial_tokens_t* out_tokens) {
  *out_tokens = (loom_serve_text_nonspecial_tokens_t){
      .host_allocator = host_allocator,
      .vocab = iree_tokenizer_vocab(tokenizer)};
  if (iree_string_view_is_empty(names)) {
    return iree_ok_status();
  }
  iree_host_size_t count = 0;
  IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
      names, loom_serve_text_nonspecial_tokens_count, &count));
  if (!count) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(host_allocator, count,
                                                   sizeof(*out_tokens->ids),
                                                   (void**)&out_tokens->ids));
  out_tokens->count = count;
  iree_status_t status = iree_json_enumerate_array_typed(
      names, loom_serve_text_nonspecial_tokens_resolve_one, out_tokens);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_nonspecial_tokens_deinitialize(out_tokens);
  }
  return status;
}

void loom_serve_text_nonspecial_tokens_deinitialize(
    loom_serve_text_nonspecial_tokens_t* tokens) {
  iree_allocator_free(tokens->host_allocator, tokens->ids);
  memset(tokens, 0, sizeof(*tokens));
}

bool loom_serve_text_nonspecial_tokens_hides(
    const loom_serve_text_nonspecial_tokens_t* tokens, int32_t token) {
  if (!iree_any_bit_set(iree_tokenizer_vocab_token_attrs(tokens->vocab, token),
                        IREE_TOKENIZER_TOKEN_ATTR_SPECIAL)) {
    return false;
  }
  for (iree_host_size_t i = 0; i < tokens->count; ++i) {
    if (tokens->ids[i] == token) {
      return false;
    }
  }
  return true;
}
