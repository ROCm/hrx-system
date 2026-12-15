// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/decoder.h"

#include "iree/tokenizer/vocab/vocab.h"

iree_status_t loom_serve_text_decoder_initialize(
    const iree_tokenizer_t* tokenizer, iree_allocator_t host_allocator,
    loom_serve_text_decoder_t* out_decoder) {
  *out_decoder = (loom_serve_text_decoder_t){.tokenizer = tokenizer};
  iree_byte_span_t* storage = &out_decoder->storage;
  IREE_RETURN_IF_ERROR(iree_tokenizer_decode_state_calculate_size(
      tokenizer, &storage->data_length));
  return iree_allocator_malloc(host_allocator, storage->data_length,
                               (void**)&storage->data);
}

void loom_serve_text_decoder_deinitialize(loom_serve_text_decoder_t* decoder,
                                          iree_allocator_t host_allocator) {
  loom_serve_text_decoder_end(decoder);
  iree_allocator_free(host_allocator, decoder->storage.data);
  *decoder = (loom_serve_text_decoder_t){0};
}

iree_status_t loom_serve_text_decoder_begin(loom_serve_text_decoder_t* decoder,
                                            loom_serve_text_chat_t* chat) {
  // Only byte-oriented chat delegates filtering to the tokenizer. Token-aware
  // policies intercept specials before the tokenizer sees them.
  decoder->controls = chat && chat->policy->has_output_controls ? chat : NULL;
  const iree_tokenizer_decode_flags_t flags =
      chat && !decoder->controls
          ? IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS
          : IREE_TOKENIZER_DECODE_FLAG_NONE;
  return iree_tokenizer_decode_state_initialize(
      decoder->tokenizer, flags, decoder->storage, &decoder->state);
}

void loom_serve_text_decoder_end(loom_serve_text_decoder_t* decoder) {
  iree_tokenizer_decode_state_deinitialize(decoder->state);
  decoder->state = NULL;
  decoder->controls = NULL;
}

iree_status_t loom_serve_text_decoder_finalize(
    loom_serve_text_decoder_t* decoder, iree_string_builder_t* output) {
  iree_status_t status = iree_ok_status();
  iree_host_size_t minimum_capacity =
      IREE_TOKENIZER_DECODE_OUTPUT_RECOMMENDED_SIZE;
  bool complete = false;
  while (iree_status_is_ok(status) && !complete) {
    char* text = NULL;
    iree_host_size_t capacity = 0;
    status = iree_string_builder_reserve_for_append(output, minimum_capacity,
                                                    &text, &capacity);
    if (iree_status_is_ok(status)) {
      iree_host_size_t length = 0;
      status = iree_tokenizer_decode_state_finalize(
          decoder->state, iree_make_mutable_string_view(text, capacity),
          &length);
      // Finalize allocates nothing: exhausted output credit retains a tail
      // after this written prefix. Drain it before publishing completion.
      complete = !iree_status_is_resource_exhausted(status);
      if (!complete) {
        iree_status_free(status);
        status = iree_ok_status();
        if (!length) {
          minimum_capacity = capacity + 1;
        }
      }
      if (iree_status_is_ok(status)) {
        iree_string_builder_commit_append(output, length);
      }
    }
  }
  return status;
}

static iree_status_t loom_serve_text_decode_token(
    loom_serve_text_decoder_t* decoder, int32_t token,
    iree_string_builder_t* output) {
  iree_host_size_t consumed = 0;
  iree_host_size_t minimum_capacity =
      IREE_TOKENIZER_DECODE_OUTPUT_RECOMMENDED_SIZE;
  iree_status_t status = iree_ok_status();
  while (!consumed && iree_status_is_ok(status)) {
    char* text = NULL;
    iree_host_size_t capacity = 0;
    status = iree_string_builder_reserve_for_append(output, minimum_capacity,
                                                    &text, &capacity);
    iree_host_size_t length = 0;
    if (iree_status_is_ok(status)) {
      status = iree_tokenizer_decode_state_feed(
          decoder->state, iree_tokenizer_make_token_id_list(&token, 1),
          iree_make_mutable_string_view(text, capacity), &consumed, &length);
    }
    if (iree_status_is_ok(status)) {
      iree_string_builder_commit_append(output, length);
      // A complete token spelling may require more than the usual chunk. Grow
      // only when fresh output credit could not make any progress.
      if (!consumed && !length) {
        minimum_capacity = capacity + 1;
      }
    }
  }
  return status;
}

// A control separates independently decoded text segments. Drain any
// buffered byte sequence before recording the control's absolute position.
static iree_status_t loom_serve_text_decode_control(
    loom_serve_text_decoder_t* decoder, int32_t token,
    iree_string_view_t spelling, iree_string_builder_t* response) {
  IREE_RETURN_IF_ERROR(loom_serve_text_decoder_finalize(decoder, response));
  iree_tokenizer_decode_state_deinitialize(decoder->state);
  IREE_RETURN_IF_ERROR(iree_tokenizer_decode_state_initialize(
      decoder->tokenizer, IREE_TOKENIZER_DECODE_FLAG_NONE, decoder->storage,
      &decoder->state));
  const iree_host_size_t begin = iree_string_builder_size(response);
  IREE_RETURN_IF_ERROR(iree_string_builder_append_string(response, spelling));
  return loom_serve_text_chat_append_control(
      decoder->controls, token, begin, iree_string_builder_size(response));
}

iree_status_t loom_serve_text_decoder_append(loom_serve_text_decoder_t* decoder,
                                             iree_host_size_t count,
                                             const int32_t* tokens,
                                             iree_string_builder_t* response) {
  const iree_tokenizer_vocab_t* vocabulary =
      decoder->controls ? iree_tokenizer_vocab(decoder->tokenizer) : NULL;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    const int32_t token = tokens[i];
    if (vocabulary &&
        iree_any_bit_set(iree_tokenizer_vocab_token_attrs(vocabulary, token),
                         IREE_TOKENIZER_TOKEN_ATTR_SPECIAL)) {
      status = loom_serve_text_decode_control(
          decoder, token, iree_tokenizer_vocab_token_text(vocabulary, token),
          response);
    } else {
      status = loom_serve_text_decode_token(decoder, token, response);
    }
  }
  return status;
}
