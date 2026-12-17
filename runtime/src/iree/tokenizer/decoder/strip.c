// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/decoder/strip.h"

#include <string.h>

//===----------------------------------------------------------------------===//
// Strip Decoder Implementation
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_decoder_strip_t {
  // Immutable decoder interface.
  iree_tokenizer_decoder_t base;
  // Owns this decoder.
  iree_allocator_t allocator;
  // Literal prefix to strip.
  char content[IREE_TOKENIZER_DECODER_STRIP_MAX_CONTENT_LENGTH];
  // Byte length of the prefix.
  iree_host_size_t content_length;
  // Maximum occurrences removed from each input string.
  iree_host_size_t start_count;
} iree_tokenizer_decoder_strip_t;

typedef struct iree_tokenizer_decoder_strip_state_t {
  // Input cursor and strip configuration.
  iree_tokenizer_decoder_state_t base;
  // Remaining prefix occurrences to remove in this string.
  iree_host_size_t remaining;
} iree_tokenizer_decoder_strip_state_t;

static const iree_tokenizer_decoder_vtable_t
    iree_tokenizer_decoder_strip_vtable;

iree_status_t iree_tokenizer_decoder_strip_allocate(
    iree_string_view_t content, iree_host_size_t start_count,
    iree_host_size_t stop_count, iree_allocator_t allocator,
    iree_tokenizer_decoder_t** out_decoder) {
  IREE_ASSERT_ARGUMENT(out_decoder);
  *out_decoder = NULL;

  if (content.size == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Strip content must not be empty");
  }
  if (content.size > IREE_TOKENIZER_DECODER_STRIP_MAX_CONTENT_LENGTH) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Strip content length (%zu) exceeds maximum (%d)",
                            content.size,
                            IREE_TOKENIZER_DECODER_STRIP_MAX_CONTENT_LENGTH);
  }
  if (stop_count > 0) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "Strip decoder with stop_count > 0 not supported (requires buffering)");
  }

  IREE_TRACE_ZONE_BEGIN(z0);

  iree_tokenizer_decoder_strip_t* decoder = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(allocator, sizeof(*decoder), (void**)&decoder));

  iree_tokenizer_decoder_initialize(
      &decoder->base, &iree_tokenizer_decoder_strip_vtable,
      sizeof(iree_tokenizer_decoder_strip_state_t),
      IREE_TOKENIZER_DECODER_CAPABILITY_STATELESS);
  decoder->allocator = allocator;

  memcpy(decoder->content, content.data, content.size);
  decoder->content_length = content.size;
  decoder->start_count = start_count;

  *out_decoder = &decoder->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_decoder_strip_destroy(
    iree_tokenizer_decoder_t* base_decoder) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_decoder_strip_t* decoder =
      (iree_tokenizer_decoder_strip_t*)base_decoder;
  iree_allocator_t allocator = decoder->allocator;
  iree_allocator_free(allocator, decoder);
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_tokenizer_decoder_strip_state_initialize(
    const iree_tokenizer_decoder_t* base_decoder, void* storage,
    iree_tokenizer_decoder_state_t** out_state) {
  const iree_tokenizer_decoder_strip_t* decoder =
      (const iree_tokenizer_decoder_strip_t*)base_decoder;
  iree_tokenizer_decoder_strip_state_t* state =
      (iree_tokenizer_decoder_strip_state_t*)storage;

  memset(state, 0, sizeof(*state));
  state->base.decoder = base_decoder;

  state->remaining = decoder->start_count;
  *out_state = &state->base;
  return iree_ok_status();
}

static void iree_tokenizer_decoder_strip_state_deinitialize(
    iree_tokenizer_decoder_state_t* state) {}

static iree_host_size_t iree_tokenizer_decoder_strip_prefix(
    const iree_tokenizer_decoder_strip_t* decoder, iree_string_view_t input,
    iree_host_size_t* remaining) {
  iree_host_size_t position = 0;
  while (*remaining && input.size - position >= decoder->content_length) {
    if (memcmp(input.data + position, decoder->content,
               decoder->content_length) != 0) {
      *remaining = 0;
      break;
    }
    position += decoder->content_length;
    --*remaining;
  }
  return position;
}

static iree_status_t iree_tokenizer_decoder_strip_step(
    iree_tokenizer_decoder_state_t* base_state, iree_string_view_t input,
    iree_tokenizer_decoder_boundary_t boundary,
    iree_mutable_string_view_t output, iree_tokenizer_decoder_step_t* step) {
  iree_tokenizer_decoder_strip_state_t* state =
      (iree_tokenizer_decoder_strip_state_t*)base_state;
  const iree_tokenizer_decoder_strip_t* decoder =
      (const iree_tokenizer_decoder_strip_t*)base_state->decoder;
  step->consumed =
      iree_tokenizer_decoder_strip_prefix(decoder, input, &state->remaining);
  if (state->remaining && boundary == IREE_TOKENIZER_DECODER_CONTINUE) {
    return iree_ok_status();  // The input edge owns any incomplete prefix.
  }
  iree_status_t status = iree_tokenizer_decoder_copy_fragment(
      base_state, input, boundary, output, step);
  if (step->consumed_end) {
    state->remaining = decoder->start_count;
  }
  return status;
}

static iree_status_t iree_tokenizer_decoder_strip_state_finalize(
    iree_tokenizer_decoder_state_t* state, iree_mutable_string_view_t output,
    iree_host_size_t* out_written) {
  // No buffered data to flush for start-only stripping.
  *out_written = 0;
  return iree_ok_status();
}

static bool iree_tokenizer_decoder_strip_state_has_pending(
    const iree_tokenizer_decoder_state_t* state) {
  // Start-only stripping never has pending data.
  return false;
}

static void iree_tokenizer_decoder_strip_predecode(
    const iree_tokenizer_decoder_t* base_decoder, bool first,
    iree_mutable_string_view_t scratch, iree_tokenizer_decoder_form_t* form) {
  const iree_tokenizer_decoder_strip_t* decoder =
      (const iree_tokenizer_decoder_strip_t*)base_decoder;
  iree_host_size_t remaining = decoder->start_count;
  const iree_host_size_t prefix =
      iree_tokenizer_decoder_strip_prefix(decoder, form->bytes, &remaining);
  form->bytes.data += prefix;
  form->bytes.size -= prefix;
}

static const iree_tokenizer_decoder_vtable_t
    iree_tokenizer_decoder_strip_vtable = {
        .destroy = iree_tokenizer_decoder_strip_destroy,
        .state_initialize = iree_tokenizer_decoder_strip_state_initialize,
        .state_deinitialize = iree_tokenizer_decoder_strip_state_deinitialize,
        .state_process = iree_tokenizer_decoder_process_strings,
        .state_finalize = iree_tokenizer_decoder_strip_state_finalize,
        .state_has_pending = iree_tokenizer_decoder_strip_state_has_pending,
        .predecode = iree_tokenizer_decoder_strip_predecode,
        .state_step = iree_tokenizer_decoder_strip_step,
};
