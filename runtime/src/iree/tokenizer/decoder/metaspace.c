// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/decoder/metaspace.h"

#include <string.h>

#include "iree/base/internal/unicode.h"

typedef struct iree_tokenizer_decoder_metaspace_t {
  // Common decoder interface.
  iree_tokenizer_decoder_t base;
  // Owns this decoder.
  iree_allocator_t allocator;
  // Encoded marker, possibly U+0000.
  char replacement_utf8[4];
  // Byte length of the marker.
  uint8_t replacement_utf8_length;
  // Whether to remove a marker at the start of the stream.
  bool strip_leading_marker;
} iree_tokenizer_decoder_metaspace_t;

typedef struct iree_tokenizer_decoder_metaspace_state_t {
  // Common decoder state.
  iree_tokenizer_decoder_state_t base;
  // Next byte of the token the caller will resubmit if the output fills.
  iree_host_size_t token_offset;
  // Encoded marker, copied at initialization.
  char replacement_utf8[4];
  // Byte length of the marker.
  uint8_t replacement_utf8_length;
  // Cleared at the start of the first nonempty token.
  bool strip_leading_marker;
} iree_tokenizer_decoder_metaspace_state_t;

static const iree_tokenizer_decoder_vtable_t
    iree_tokenizer_decoder_metaspace_vtable;

iree_status_t iree_tokenizer_decoder_metaspace_allocate(
    uint32_t replacement_codepoint,
    iree_tokenizer_decoder_metaspace_prepend_scheme_t prepend_scheme,
    iree_allocator_t allocator, iree_tokenizer_decoder_t** out_decoder) {
  IREE_ASSERT_ARGUMENT(out_decoder);
  *out_decoder = NULL;
  if ((unsigned)prepend_scheme >
      IREE_TOKENIZER_DECODER_METASPACE_PREPEND_FIRST) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid Metaspace prepend scheme");
  }
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_tokenizer_decoder_metaspace_t* decoder = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(allocator, sizeof(*decoder), (void**)&decoder));

  iree_tokenizer_decoder_capability_t capabilities =
      IREE_TOKENIZER_DECODER_CAPABILITY_STATELESS;
  const bool strip_leading_marker =
      prepend_scheme != IREE_TOKENIZER_DECODER_METASPACE_PREPEND_NEVER;
  if (strip_leading_marker) {
    capabilities |= IREE_TOKENIZER_DECODER_CAPABILITY_POSITION_SENSITIVE;
  }
  iree_tokenizer_decoder_initialize(
      &decoder->base, &iree_tokenizer_decoder_metaspace_vtable,
      sizeof(iree_tokenizer_decoder_metaspace_state_t), capabilities);
  decoder->allocator = allocator;
  decoder->strip_leading_marker = strip_leading_marker;

  // Pre-encode the replacement character to UTF-8.
  iree_status_t status = iree_ok_status();
  int encoded_length = iree_unicode_utf8_encode(replacement_codepoint,
                                                decoder->replacement_utf8);
  if (encoded_length <= 0) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "invalid replacement codepoint");
  } else {
    decoder->replacement_utf8_length = (uint8_t)encoded_length;
  }

  if (iree_status_is_ok(status)) {
    *out_decoder = &decoder->base;
  } else {
    iree_allocator_free(allocator, decoder);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void iree_tokenizer_decoder_metaspace_destroy(
    iree_tokenizer_decoder_t* decoder) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_decoder_metaspace_t* self =
      (iree_tokenizer_decoder_metaspace_t*)decoder;
  iree_allocator_t allocator = self->allocator;
  iree_allocator_free(allocator, self);
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_tokenizer_decoder_metaspace_state_initialize(
    const iree_tokenizer_decoder_t* decoder, void* storage,
    iree_tokenizer_decoder_state_t** out_state) {
  const iree_tokenizer_decoder_metaspace_t* self =
      (const iree_tokenizer_decoder_metaspace_t*)decoder;
  iree_tokenizer_decoder_metaspace_state_t* state =
      (iree_tokenizer_decoder_metaspace_state_t*)storage;

  memset(state, 0, sizeof(*state));
  state->base.decoder = decoder;

  // Copy config to state for cache-friendly hot path.
  memcpy(state->replacement_utf8, self->replacement_utf8,
         self->replacement_utf8_length);
  state->replacement_utf8_length = self->replacement_utf8_length;
  state->strip_leading_marker = self->strip_leading_marker;

  *out_state = &state->base;
  return iree_ok_status();
}

static void iree_tokenizer_decoder_metaspace_state_deinitialize(
    iree_tokenizer_decoder_state_t* state) {}

static iree_status_t iree_tokenizer_decoder_metaspace_state_process(
    iree_tokenizer_decoder_state_t* base_state,
    iree_tokenizer_string_list_t token_strings,
    iree_mutable_string_view_t output, iree_host_size_t* out_strings_consumed,
    iree_host_size_t* out_bytes_written) {
  iree_tokenizer_decoder_metaspace_state_t* state =
      (iree_tokenizer_decoder_metaspace_state_t*)base_state;
  const char* marker = state->replacement_utf8;
  const iree_host_size_t marker_length = state->replacement_utf8_length;

  iree_host_size_t consumed = 0;
  iree_host_size_t written = 0;
  while (consumed < token_strings.count && written < output.size) {
    const iree_string_view_t token = token_strings.values[consumed];
    iree_host_size_t position = state->token_offset;
    if (state->strip_leading_marker && token.size) {
      if (token.size >= marker_length &&
          memcmp(token.data, marker, marker_length) == 0) {
        position = marker_length;
      }
      state->strip_leading_marker = false;
    }
    while (position < token.size && written < output.size) {
      const char* source = token.data + position;
      const iree_host_size_t remaining = token.size - position;
      if (source[0] == marker[0] && remaining >= marker_length &&
          memcmp(source, marker, marker_length) == 0) {
        output.data[written++] = ' ';
        position += marker_length;
      } else {
        // Scan only bytes that can be copied this call. The first byte of
        // a UTF-8 marker is never a continuation byte.
        iree_host_size_t length = iree_min(remaining, output.size - written);
        const char* next =
            (const char*)memchr(source + 1, marker[0], length - 1);
        if (next) {
          length = (iree_host_size_t)(next - source);
        }
        // Sequence decoders can run shrinking transforms in place.
        memmove(output.data + written, source, length);
        written += length;
        position += length;
      }
    }
    if (position != token.size) {
      state->token_offset = position;
      break;
    }
    ++consumed;
    state->token_offset = 0;
  }

  *out_strings_consumed = consumed;
  *out_bytes_written = written;
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_decoder_metaspace_state_finalize(
    iree_tokenizer_decoder_state_t* state, iree_mutable_string_view_t output,
    iree_host_size_t* out_written) {
  *out_written = 0;
  return iree_ok_status();
}

static bool iree_tokenizer_decoder_metaspace_state_has_pending(
    const iree_tokenizer_decoder_state_t* state) {
  return false;
}

static const iree_tokenizer_decoder_vtable_t
    iree_tokenizer_decoder_metaspace_vtable = {
        .destroy = iree_tokenizer_decoder_metaspace_destroy,
        .state_initialize = iree_tokenizer_decoder_metaspace_state_initialize,
        .state_deinitialize =
            iree_tokenizer_decoder_metaspace_state_deinitialize,
        .state_process = iree_tokenizer_decoder_metaspace_state_process,
        .state_finalize = iree_tokenizer_decoder_metaspace_state_finalize,
        .state_has_pending = iree_tokenizer_decoder_metaspace_state_has_pending,
        .flags = IREE_TOKENIZER_DECODER_FLAG_SHRINKING,
};
