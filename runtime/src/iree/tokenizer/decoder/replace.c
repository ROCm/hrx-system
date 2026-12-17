// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/decoder/replace.h"

#include <string.h>

//===----------------------------------------------------------------------===//
// Replace Decoder Implementation
//===----------------------------------------------------------------------===//

// Literal substitutions can carry a partial match over a string fragment.
#define IREE_TOKENIZER_DECODER_REPLACE_MAX_PATTERN_LENGTH 16

typedef struct iree_tokenizer_decoder_replace_t {
  // Immutable token decoder interface.
  iree_tokenizer_decoder_t base;
  // Owns this decoder.
  iree_allocator_t allocator;
  // Literal pattern (may contain NUL).
  char pattern[IREE_TOKENIZER_DECODER_REPLACE_MAX_PATTERN_LENGTH];
  // Replacement bytes, at most as long as the pattern.
  char content[IREE_TOKENIZER_DECODER_REPLACE_MAX_PATTERN_LENGTH];
  // Byte length of the pattern.
  uint8_t pattern_length;
  // Byte length of the replacement. Zero deletes each match.
  uint8_t content_length;
  // Metaspace prepend schemes delete matches in the first string.
  bool omit_first;
} iree_tokenizer_decoder_replace_t;

typedef struct iree_tokenizer_decoder_replace_state_t {
  // Token cursor and reference to the substitution.
  iree_tokenizer_decoder_state_t base;
  // Bytes already emitted for a match still owned by the input edge.
  uint8_t content_offset;
  // Cleared at the first string end, even if that string is empty.
  bool omit;
} iree_tokenizer_decoder_replace_state_t;

static const iree_tokenizer_decoder_vtable_t
    iree_tokenizer_decoder_replace_vtable;

iree_status_t iree_tokenizer_decoder_replace_allocate(
    iree_string_view_t pattern, iree_string_view_t content,
    iree_allocator_t allocator, iree_tokenizer_decoder_t** out_decoder) {
  return iree_tokenizer_decoder_replace_allocate_positional(
      pattern, content, /*omit_first=*/false, allocator, out_decoder);
}

iree_status_t iree_tokenizer_decoder_replace_allocate_positional(
    iree_string_view_t pattern, iree_string_view_t content, bool omit_first,
    iree_allocator_t allocator, iree_tokenizer_decoder_t** out_decoder) {
  IREE_ASSERT_ARGUMENT(out_decoder);
  *out_decoder = NULL;

  if (pattern.size == 0 || !pattern.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Replace pattern must not be empty");
  }
  if (content.size > 0 && !content.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "non-empty replace content requires data");
  }
  if (pattern.size < content.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Replace pattern length (%zu) must be >= content "
                            "length (%zu) for shrinking decoder",
                            pattern.size, content.size);
  }
  if (pattern.size > IREE_TOKENIZER_DECODER_REPLACE_MAX_PATTERN_LENGTH) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Replace pattern length (%zu) exceeds maximum (%d)",
                            pattern.size,
                            IREE_TOKENIZER_DECODER_REPLACE_MAX_PATTERN_LENGTH);
  }

  IREE_TRACE_ZONE_BEGIN(z0);

  iree_tokenizer_decoder_replace_t* decoder = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(allocator, sizeof(*decoder), (void**)&decoder));

  iree_tokenizer_decoder_initialize(
      &decoder->base, &iree_tokenizer_decoder_replace_vtable,
      sizeof(iree_tokenizer_decoder_replace_state_t),
      IREE_TOKENIZER_DECODER_CAPABILITY_STATELESS |
          (omit_first ? IREE_TOKENIZER_DECODER_CAPABILITY_POSITION_SENSITIVE
                      : 0));
  decoder->allocator = allocator;

  memcpy(decoder->pattern, pattern.data, pattern.size);
  decoder->pattern_length = (uint8_t)pattern.size;
  if (content.size > 0) {
    memcpy(decoder->content, content.data, content.size);
  }
  decoder->content_length = (uint8_t)content.size;
  decoder->omit_first = omit_first;

  *out_decoder = &decoder->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_decoder_replace_destroy(
    iree_tokenizer_decoder_t* base_decoder) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_decoder_replace_t* decoder =
      (iree_tokenizer_decoder_replace_t*)base_decoder;
  iree_allocator_t allocator = decoder->allocator;
  iree_allocator_free(allocator, decoder);
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_tokenizer_decoder_replace_state_initialize(
    const iree_tokenizer_decoder_t* base_decoder, void* storage,
    iree_tokenizer_decoder_state_t** out_state) {
  const iree_tokenizer_decoder_replace_t* decoder =
      (const iree_tokenizer_decoder_replace_t*)base_decoder;
  iree_tokenizer_decoder_replace_state_t* state =
      (iree_tokenizer_decoder_replace_state_t*)storage;

  memset(state, 0, sizeof(*state));
  state->base.decoder = base_decoder;

  state->omit = decoder->omit_first;
  *out_state = &state->base;
  return iree_ok_status();
}

static void iree_tokenizer_decoder_replace_state_deinitialize(
    iree_tokenizer_decoder_state_t* state) {}

// Leave an unresolved pattern prefix on the input edge. Complete strings
// never need overlap, and adjacent strings can never complete a match.
static void iree_tokenizer_decoder_replace_apply(
    const iree_tokenizer_decoder_replace_t* decoder, bool omit,
    iree_string_view_t input, bool complete, iree_mutable_string_view_t output,
    uint8_t* content_offset, iree_tokenizer_decoder_step_t* step) {
  const iree_host_size_t pattern_length = decoder->pattern_length;
  const iree_host_size_t content_length = omit ? 0 : decoder->content_length;
  while (step->consumed < input.size) {
    const char* source = input.data + step->consumed;
    iree_host_size_t remaining = input.size - step->consumed;
    iree_host_size_t capacity = output.size - step->written;
    if (source[0] == decoder->pattern[0]) {
      if (remaining < pattern_length && !complete) {
        break;
      }
      if (remaining >= pattern_length &&
          memcmp(source, decoder->pattern, pattern_length) == 0) {
        iree_host_size_t count =
            iree_min(content_length - *content_offset, capacity);
        if (count) {
          memcpy(output.data + step->written,
                 decoder->content + *content_offset, count);
          step->written += count;
          *content_offset += (uint8_t)count;
        }
        if (*content_offset < content_length) {
          break;
        }
        *content_offset = 0;
        step->consumed += pattern_length;
        continue;
      }
    }
    if (!capacity) {
      break;
    }
    iree_host_size_t count = iree_min(remaining, capacity);
    const char* next =
        (const char*)memchr(source + 1, decoder->pattern[0], count - 1);
    if (next) {
      count = (iree_host_size_t)(next - source);
    }
    memmove(output.data + step->written, source, count);
    step->consumed += count;
    step->written += count;
  }
}

static iree_status_t iree_tokenizer_decoder_replace_step(
    iree_tokenizer_decoder_state_t* base_state, iree_string_view_t input,
    iree_tokenizer_decoder_boundary_t boundary,
    iree_mutable_string_view_t output, iree_tokenizer_decoder_step_t* step) {
  iree_tokenizer_decoder_replace_state_t* state =
      (iree_tokenizer_decoder_replace_state_t*)base_state;
  const iree_tokenizer_decoder_replace_t* decoder =
      (const iree_tokenizer_decoder_replace_t*)base_state->decoder;
  iree_tokenizer_decoder_replace_apply(
      decoder, state->omit, input, boundary != IREE_TOKENIZER_DECODER_CONTINUE,
      output, &state->content_offset, step);
  if (step->consumed == input.size &&
      boundary != IREE_TOKENIZER_DECODER_CONTINUE) {
    step->consumed_end = true;
    step->emitted_end = boundary == IREE_TOKENIZER_DECODER_END_STRING;
    state->omit = false;
  }
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_decoder_replace_state_finalize(
    iree_tokenizer_decoder_state_t* state, iree_mutable_string_view_t output,
    iree_host_size_t* out_written) {
  *out_written = 0;
  return iree_ok_status();
}

static bool iree_tokenizer_decoder_replace_state_has_pending(
    const iree_tokenizer_decoder_state_t* state) {
  return false;
}

static void iree_tokenizer_decoder_replace_predecode(
    const iree_tokenizer_decoder_t* base_decoder, bool first,
    iree_mutable_string_view_t scratch, iree_tokenizer_decoder_form_t* form) {
  const iree_tokenizer_decoder_replace_t* decoder =
      (const iree_tokenizer_decoder_replace_t*)base_decoder;
  if (!memchr(form->bytes.data, decoder->pattern[0], form->bytes.size)) {
    return;  // Borrow unchanged vocabulary bytes.
  }
  uint8_t content_offset = 0;
  iree_tokenizer_decoder_step_t step = {0};
  iree_tokenizer_decoder_replace_apply(decoder, first && decoder->omit_first,
                                       form->bytes, true, scratch,
                                       &content_offset, &step);
  form->bytes = iree_make_string_view(scratch.data, step.written);
}

static const iree_tokenizer_decoder_vtable_t
    iree_tokenizer_decoder_replace_vtable = {
        .destroy = iree_tokenizer_decoder_replace_destroy,
        .state_initialize = iree_tokenizer_decoder_replace_state_initialize,
        .state_deinitialize = iree_tokenizer_decoder_replace_state_deinitialize,
        .state_process = iree_tokenizer_decoder_process_strings,
        .state_finalize = iree_tokenizer_decoder_replace_state_finalize,
        .state_has_pending = iree_tokenizer_decoder_replace_state_has_pending,
        .predecode = iree_tokenizer_decoder_replace_predecode,
        .state_step = iree_tokenizer_decoder_replace_step,
};
