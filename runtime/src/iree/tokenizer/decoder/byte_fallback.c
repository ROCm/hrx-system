// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/decoder/byte_fallback.h"

#include <stdbool.h>
#include <string.h>

#include "iree/tokenizer/decoder/utf8.h"

//===----------------------------------------------------------------------===//
// ByteFallback Decoder Implementation
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_decoder_byte_fallback_t {
  // Immutable token decoder interface.
  iree_tokenizer_decoder_t base;
  // Allocator owning this decoder.
  iree_allocator_t allocator;
} iree_tokenizer_decoder_byte_fallback_t;

// Streaming state for ByteFallback decoder.
typedef struct iree_tokenizer_decoder_byte_fallback_state_t {
  // Token decoder interface and immutable configuration back-pointer.
  iree_tokenizer_decoder_state_t base;
  // UTF-8 prefix shared by consecutive byte tokens.
  iree_tokenizer_utf8_state_t stream;
  // A run of byte tags produces one logical output string.
  bool in_run;
  // A fragment already ruled out <0xHH> for the current input string.
  bool literal;
} iree_tokenizer_decoder_byte_fallback_state_t;

static const iree_tokenizer_decoder_vtable_t
    iree_tokenizer_decoder_byte_fallback_vtable;

iree_status_t iree_tokenizer_decoder_byte_fallback_allocate(
    iree_allocator_t allocator, iree_tokenizer_decoder_t** out_decoder) {
  IREE_ASSERT_ARGUMENT(out_decoder);
  *out_decoder = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_tokenizer_decoder_byte_fallback_t* decoder = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(allocator, sizeof(*decoder), (void**)&decoder));

  iree_tokenizer_decoder_initialize(
      &decoder->base, &iree_tokenizer_decoder_byte_fallback_vtable,
      sizeof(iree_tokenizer_decoder_byte_fallback_state_t),
      IREE_TOKENIZER_DECODER_CAPABILITY_STATELESS_EXCEPT_BYTE_TOKENS);
  decoder->allocator = allocator;

  *out_decoder = &decoder->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_decoder_byte_fallback_destroy(
    iree_tokenizer_decoder_t* decoder) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_decoder_byte_fallback_t* self =
      (iree_tokenizer_decoder_byte_fallback_t*)decoder;
  iree_allocator_t allocator = self->allocator;
  iree_allocator_free(allocator, self);
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_tokenizer_decoder_byte_fallback_state_initialize(
    const iree_tokenizer_decoder_t* decoder, void* storage,
    iree_tokenizer_decoder_state_t** out_state) {
  iree_tokenizer_decoder_byte_fallback_state_t* state =
      (iree_tokenizer_decoder_byte_fallback_state_t*)storage;
  memset(state, 0, sizeof(*state));
  state->base.decoder = decoder;
  state->stream.replace_each_byte = true;
  *out_state = &state->base;
  return iree_ok_status();
}

static void iree_tokenizer_decoder_byte_fallback_state_deinitialize(
    iree_tokenizer_decoder_state_t* state) {}

// Parses a token matching the `<0xHH>` pattern.
// Returns true if the token matches, with the byte value in |out_byte|.
static bool iree_tokenizer_decoder_byte_fallback_parse_byte_token(
    iree_string_view_t token, uint8_t* out_byte) {
  if (token.size != 6 || memcmp(token.data, "<0x", 3) != 0 ||
      token.data[5] != '>') {
    return false;
  }
  // Hugging Face parses the two characters as an unsigned hexadecimal byte.
  // A leading plus is legal, but neither whitespace nor a radix prefix is.
  const char digits[2] = {token.data[3] == '+' ? '0' : token.data[3],
                          token.data[4]};
  return iree_string_view_parse_hex_bytes(
      iree_make_string_view(digits, sizeof(digits)), 1, out_byte);
}

// A tag occupies exactly one complete input string. Short fragments remain
// on the upstream edge until a string end or a seventh byte disambiguates
// them. Each byte can emit immediately, but only a literal or EOF closes
// the run. Reporting its end separately lets a consumer finish the run
// before seeing the literal (which may itself be empty).
static iree_status_t iree_tokenizer_decoder_byte_fallback_step(
    iree_tokenizer_decoder_state_t* base_state, iree_string_view_t input,
    iree_tokenizer_decoder_boundary_t boundary,
    iree_mutable_string_view_t output, iree_tokenizer_decoder_step_t* step) {
  iree_tokenizer_decoder_byte_fallback_state_t* state =
      (iree_tokenizer_decoder_byte_fallback_state_t*)base_state;
  if (!state->literal && boundary == IREE_TOKENIZER_DECODER_CONTINUE &&
      input.size <= 6) {
    return iree_ok_status();
  }
  uint8_t byte = 0;
  if (!state->literal && boundary == IREE_TOKENIZER_DECODER_END_STRING &&
      iree_tokenizer_decoder_byte_fallback_parse_byte_token(input, &byte)) {
    if (iree_tokenizer_utf8_feed(&state->stream, byte, output,
                                 &step->written)) {
      state->in_run = true;
      step->consumed = input.size;
      step->consumed_end = true;
    }
  } else if (state->in_run) {
    if (iree_tokenizer_utf8_flush(&state->stream, output, &step->written)) {
      state->in_run = false;
      step->emitted_end = true;
      step->consumed_end = boundary == IREE_TOKENIZER_DECODER_END_STREAM;
    }
  } else if (boundary == IREE_TOKENIZER_DECODER_END_STREAM) {
    step->consumed_end = true;
  } else {
    iree_host_size_t count = iree_min(input.size, output.size);
    if (count) {
      memcpy(output.data, input.data, count);
    }
    step->consumed = count;
    step->written = count;
    step->consumed_end =
        count == input.size && boundary == IREE_TOKENIZER_DECODER_END_STRING;
    step->emitted_end = step->consumed_end;
    state->literal = !step->consumed_end;
  }
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_decoder_byte_fallback_state_finalize(
    iree_tokenizer_decoder_state_t* base_state,
    iree_mutable_string_view_t output, iree_host_size_t* out_written) {
  iree_tokenizer_decoder_byte_fallback_state_t* state =
      (iree_tokenizer_decoder_byte_fallback_state_t*)base_state;

  *out_written = 0;
  if (!iree_tokenizer_utf8_flush(&state->stream, output, out_written)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "output buffer too small for pending bytes");
  }
  return iree_ok_status();
}

static bool iree_tokenizer_decoder_byte_fallback_state_has_pending(
    const iree_tokenizer_decoder_state_t* base_state) {
  const iree_tokenizer_decoder_byte_fallback_state_t* state =
      (const iree_tokenizer_decoder_byte_fallback_state_t*)base_state;
  return state->stream.pending_count != 0;
}

static void iree_tokenizer_decoder_byte_fallback_predecode(
    const iree_tokenizer_decoder_t* base_decoder, bool first,
    iree_mutable_string_view_t scratch, iree_tokenizer_decoder_form_t* form) {
  if (iree_tokenizer_decoder_byte_fallback_parse_byte_token(
          form->bytes, (uint8_t*)scratch.data)) {
    form->bytes = iree_make_string_view(scratch.data, 1);
    form->is_raw = true;
  }
}

static const iree_tokenizer_decoder_vtable_t
    iree_tokenizer_decoder_byte_fallback_vtable = {
        .destroy = iree_tokenizer_decoder_byte_fallback_destroy,
        .state_initialize =
            iree_tokenizer_decoder_byte_fallback_state_initialize,
        .state_deinitialize =
            iree_tokenizer_decoder_byte_fallback_state_deinitialize,
        .state_process = iree_tokenizer_decoder_process_strings,
        .state_finalize = iree_tokenizer_decoder_byte_fallback_state_finalize,
        .state_has_pending =
            iree_tokenizer_decoder_byte_fallback_state_has_pending,
        .predecode = iree_tokenizer_decoder_byte_fallback_predecode,
        .state_step = iree_tokenizer_decoder_byte_fallback_step,
};

//===----------------------------------------------------------------------===//
// Joined Logical String
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_byte_fallback_text_t {
  // Continuing-text interface for one logical string.
  iree_tokenizer_normalizer_t base;
  // Allocator owning the immutable object.
  iree_allocator_t allocator;
} iree_tokenizer_byte_fallback_text_t;

typedef struct iree_tokenizer_byte_fallback_text_state_t {
  // Interface and immutable configuration back-pointer.
  iree_tokenizer_normalizer_state_t base;
  // Prefix retained until exact <0xHH> recognition is resolved.
  char prefix[6];
  // Number of retained prefix bytes, at most six.
  uint8_t prefix_length;
  // First retained byte not yet emitted after recognition fails.
  uint8_t prefix_position;
  // True once the logical string cannot be a byte token.
  bool literal;
} iree_tokenizer_byte_fallback_text_state_t;

static const iree_tokenizer_normalizer_vtable_t
    iree_tokenizer_byte_fallback_text_vtable;

iree_status_t iree_tokenizer_decoder_byte_fallback_allocate_text_transform(
    iree_allocator_t allocator, iree_tokenizer_normalizer_t** out_transform) {
  *out_transform = NULL;
  iree_tokenizer_byte_fallback_text_t* transform = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(allocator, sizeof(*transform), (void**)&transform));
  iree_tokenizer_normalizer_initialize(
      &transform->base, &iree_tokenizer_byte_fallback_text_vtable,
      sizeof(iree_tokenizer_byte_fallback_text_state_t));
  transform->allocator = allocator;
  *out_transform = &transform->base;
  return iree_ok_status();
}

static void iree_tokenizer_byte_fallback_text_destroy(
    iree_tokenizer_normalizer_t* base_transform) {
  iree_tokenizer_byte_fallback_text_t* transform =
      (iree_tokenizer_byte_fallback_text_t*)base_transform;
  iree_allocator_free(transform->allocator, transform);
}

static iree_status_t iree_tokenizer_byte_fallback_text_initialize(
    const iree_tokenizer_normalizer_t* transform, void* storage,
    iree_tokenizer_normalizer_state_t** out_state) {
  iree_tokenizer_byte_fallback_text_state_t* state =
      (iree_tokenizer_byte_fallback_text_state_t*)storage;
  memset(state, 0, sizeof(*state));
  state->base.normalizer = transform;
  *out_state = &state->base;
  return iree_ok_status();
}

static void iree_tokenizer_byte_fallback_text_deinitialize(
    iree_tokenizer_normalizer_state_t* state) {}

static iree_host_size_t iree_tokenizer_byte_fallback_text_drain(
    iree_tokenizer_byte_fallback_text_state_t* state,
    iree_mutable_string_view_t output) {
  const iree_host_size_t count =
      iree_min(output.size, state->prefix_length - state->prefix_position);
  if (count > 0) {
    memcpy(output.data, state->prefix + state->prefix_position, count);
    state->prefix_position += (uint8_t)count;
  }
  return count;
}

static iree_status_t iree_tokenizer_byte_fallback_text_process(
    iree_tokenizer_normalizer_state_t* base_state, iree_string_view_t input,
    iree_mutable_string_view_t output, iree_tokenizer_normalizer_flags_t flags,
    iree_host_size_t* IREE_RESTRICT out_consumed,
    iree_host_size_t* IREE_RESTRICT out_written) {
  iree_tokenizer_byte_fallback_text_state_t* state =
      (iree_tokenizer_byte_fallback_text_state_t*)base_state;
  *out_consumed = 0;
  *out_written = 0;
  // Before EOF, at most six bytes can still form a byte token. Any seventh
  // byte resolves the whole string to literal text, regardless of chunks.
  if (!state->literal) {
    const iree_host_size_t count =
        iree_min(input.size, sizeof(state->prefix) - state->prefix_length);
    if (count > 0) {
      memcpy(state->prefix + state->prefix_length, input.data, count);
      state->prefix_length += (uint8_t)count;
      *out_consumed = count;
    }
    if (count == input.size) {
      return iree_ok_status();
    }
    input = iree_string_view_substr(input, count, IREE_HOST_SIZE_MAX);
    state->literal = true;
  }
  *out_written = iree_tokenizer_byte_fallback_text_drain(state, output);
  // Spare output space implies the entire prefix has drained.
  const iree_host_size_t count =
      iree_min(input.size, output.size - *out_written);
  if (count > 0) {
    memcpy(output.data + *out_written, input.data, count);
    *out_written += count;
    *out_consumed += count;
  }
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_byte_fallback_text_finalize(
    iree_tokenizer_normalizer_state_t* base_state,
    iree_mutable_string_view_t output,
    iree_host_size_t* IREE_RESTRICT out_written) {
  iree_tokenizer_byte_fallback_text_state_t* state =
      (iree_tokenizer_byte_fallback_text_state_t*)base_state;
  if (!state->literal) {
    uint8_t byte = 0;
    if (iree_tokenizer_decoder_byte_fallback_parse_byte_token(
            iree_make_string_view(state->prefix, state->prefix_length),
            &byte)) {
      if (byte < 0x80) {
        state->prefix[0] = (char)byte;
        state->prefix_length = 1;
      } else {
        memcpy(state->prefix, "\xEF\xBF\xBD", 3);
        state->prefix_length = 3;
      }
    }
    state->literal = true;
  }
  *out_written = iree_tokenizer_byte_fallback_text_drain(state, output);
  return iree_ok_status();
}

static bool iree_tokenizer_byte_fallback_text_has_pending(
    const iree_tokenizer_normalizer_state_t* base_state) {
  const iree_tokenizer_byte_fallback_text_state_t* state =
      (const iree_tokenizer_byte_fallback_text_state_t*)base_state;
  return state->prefix_position < state->prefix_length;
}

static const iree_tokenizer_normalizer_vtable_t
    iree_tokenizer_byte_fallback_text_vtable = {
        .destroy = iree_tokenizer_byte_fallback_text_destroy,
        .state_initialize = iree_tokenizer_byte_fallback_text_initialize,
        .state_deinitialize = iree_tokenizer_byte_fallback_text_deinitialize,
        .state_process = iree_tokenizer_byte_fallback_text_process,
        .state_finalize = iree_tokenizer_byte_fallback_text_finalize,
        .state_has_pending = iree_tokenizer_byte_fallback_text_has_pending,
};
