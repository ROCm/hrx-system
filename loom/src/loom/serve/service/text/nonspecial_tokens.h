// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_NONSPECIAL_TOKENS_H_
#define LOOM_SERVE_SERVICE_TEXT_NONSPECIAL_TOKENS_H_

#include "iree/base/api.h"
#include "iree/tokenizer/tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

// Tokens the tokenizer marks special but the model program must read as text,
// such as chat message markers. Every other special token stays hidden from
// decoded output. The tokenizer must outlive the set.
typedef struct loom_serve_text_nonspecial_tokens_t {
  // Allocator owning ids.
  iree_allocator_t host_allocator;
  // Vocabulary the ids were resolved against.
  const iree_tokenizer_vocab_t* vocab;
  // Number of resolved token IDs.
  iree_host_size_t count;
  // Owned token IDs in listing order.
  int32_t* ids;
} loom_serve_text_nonspecial_tokens_t;

// Resolves |names| against the tokenizer vocabulary. |names| is a JSON array of
// token strings, or empty for none. A token absent from the vocabulary fails
// with NOT_FOUND naming it. Non-string elements fail with INVALID_ARGUMENT.
iree_status_t loom_serve_text_nonspecial_tokens_resolve(
    const iree_tokenizer_t* tokenizer, iree_string_view_t names,
    iree_allocator_t host_allocator,
    loom_serve_text_nonspecial_tokens_t* out_tokens);

// Releases the set. Zero-initialized state is accepted.
void loom_serve_text_nonspecial_tokens_deinitialize(
    loom_serve_text_nonspecial_tokens_t* tokens);

// Returns true when decoding drops |token|: the tokenizer marks it special and
// it is not listed. Tokens outside the vocabulary are not special.
bool loom_serve_text_nonspecial_tokens_hides(
    const loom_serve_text_nonspecial_tokens_t* tokens, int32_t token);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_NONSPECIAL_TOKENS_H_
