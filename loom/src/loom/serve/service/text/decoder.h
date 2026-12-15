// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_DECODER_H_
#define LOOM_SERVE_SERVICE_TEXT_DECODER_H_

#include "iree/tokenizer/tokenizer.h"
#include "loom/serve/service/text/chat.h"

#ifdef __cplusplus
extern "C" {
#endif

// One row's streaming tokenizer. Only the active request owns decoded bytes
// and special token spans. Reusing storage across requests retains neither.
typedef struct loom_serve_text_decoder_t {
  // Borrowed tokenizer shared by the model.
  const iree_tokenizer_t* tokenizer;
  // Preallocated state reused between requests and text segments.
  iree_byte_span_t storage;
  // Active segment within storage, or null between requests.
  iree_tokenizer_decode_state_t* state;
  // Borrowed destination for control spans, null for raw or byte-only output.
  loom_serve_text_chat_t* controls;
} loom_serve_text_decoder_t;

// Allocates decoder storage once. The tokenizer outlives the decoder.
iree_status_t loom_serve_text_decoder_initialize(
    const iree_tokenizer_t* tokenizer, iree_allocator_t host_allocator,
    loom_serve_text_decoder_t* out_decoder);
void loom_serve_text_decoder_deinitialize(loom_serve_text_decoder_t* decoder,
                                          iree_allocator_t host_allocator);

// Begins a request. Pass null for raw completions. Otherwise the chat policy
// selects how to handle special tokens and outlives the active decoder.
iree_status_t loom_serve_text_decoder_begin(loom_serve_text_decoder_t* decoder,
                                            loom_serve_text_chat_t* chat);
// Drops the active segment, including any unflushed bytes.
void loom_serve_text_decoder_end(loom_serve_text_decoder_t* decoder);

// Appends selected response tokens in order. The caller accounts for the
// physical end token separately.
iree_status_t loom_serve_text_decoder_append(loom_serve_text_decoder_t* decoder,
                                             iree_host_size_t count,
                                             const int32_t* tokens,
                                             iree_string_builder_t* response);

// Flushes the final text segment before interpreting the complete response.
iree_status_t loom_serve_text_decoder_finalize(
    loom_serve_text_decoder_t* decoder, iree_string_builder_t* response);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_DECODER_H_
