// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/segmenter/whitespace.h"

#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/segmenter/delimiter.h"
#include "iree/tokenizer/word.h"

//===----------------------------------------------------------------------===//
// Whitespace Segmenter Implementation
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_segmenter_whitespace_t {
  // Segmenter vtable and caller storage requirement.
  iree_tokenizer_segmenter_t base;
  // Owns the immutable segmenter.
  iree_allocator_t allocator;
  // Also cut between Unicode word and symbol runs.
  bool split_words;
} iree_tokenizer_segmenter_whitespace_t;

typedef struct iree_tokenizer_segmenter_whitespace_state_t {
  // Back-reference to the immutable configuration.
  iree_tokenizer_segmenter_state_t base;
  // The scan can run past the beginning of the uncommitted segment.
  iree_tokenizer_delimiter_state_t delivery;
  // Whether the open segment contains word characters in split_words mode.
  bool in_word;
} iree_tokenizer_segmenter_whitespace_state_t;

static const iree_tokenizer_segmenter_vtable_t
    iree_tokenizer_segmenter_whitespace_vtable;

iree_status_t iree_tokenizer_segmenter_whitespace_allocate(
    bool split_words, iree_allocator_t allocator,
    iree_tokenizer_segmenter_t** out_segmenter) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_ASSERT_ARGUMENT(out_segmenter);
  *out_segmenter = NULL;

  iree_tokenizer_segmenter_whitespace_t* segmenter = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_allocator_malloc(allocator, sizeof(*segmenter), (void**)&segmenter));

  iree_tokenizer_segmenter_initialize(
      &segmenter->base, &iree_tokenizer_segmenter_whitespace_vtable,
      sizeof(iree_tokenizer_segmenter_whitespace_state_t));
  segmenter->allocator = allocator;
  segmenter->split_words = split_words;

  *out_segmenter = &segmenter->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_segmenter_whitespace_destroy(
    iree_tokenizer_segmenter_t* segmenter) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_segmenter_whitespace_t* self =
      (iree_tokenizer_segmenter_whitespace_t*)segmenter;
  iree_allocator_t allocator = self->allocator;
  iree_allocator_free(allocator, self);
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_tokenizer_segmenter_whitespace_state_initialize(
    const iree_tokenizer_segmenter_t* segmenter, void* storage,
    iree_tokenizer_segmenter_state_t** out_state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_segmenter_whitespace_state_t* state =
      (iree_tokenizer_segmenter_whitespace_state_t*)storage;
  state->base.segmenter = segmenter;
  iree_tokenizer_delimiter_initialize(&state->delivery,
                                      IREE_TOKENIZER_UTIL_REGEX_SPLIT_REMOVED,
                                      /*invert=*/false);
  state->in_word = false;
  *out_state = &state->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_segmenter_whitespace_state_deinitialize(
    iree_tokenizer_segmenter_state_t* state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  (void)state;
  IREE_TRACE_ZONE_END(z0);
}

// Whitespace closes the run and is discarded. A change between word and
// symbol starts a new run *at* the boundary. When output fills, leave the
// closing scalar and the classification of the open run intact for retry.
static void iree_tokenizer_whitespace_scan(
    iree_tokenizer_segmenter_whitespace_state_t* self, iree_string_view_t input,
    iree_tokenizer_delimiter_emitter_t* emitter) {
  const iree_tokenizer_segmenter_whitespace_t* segmenter =
      (const iree_tokenizer_segmenter_whitespace_t*)self->base.segmenter;
  iree_tokenizer_delimiter_state_t* delivery = &self->delivery;
  iree_host_size_t position = delivery->scan_end - emitter->origin;
  delivery->suspended = false;
  while (position < input.size) {
    const iree_host_size_t start = position;
    const uint32_t codepoint = iree_unicode_utf8_decode(input, &position);
    const bool space = iree_unicode_is_whitespace(codepoint);
    const bool word =
        segmenter->split_words && !space &&
        iree_tokenizer_is_word(codepoint, IREE_TOKENIZER_WORD_UNICODE_16);
    if (space || word != self->in_word) {
      if (!iree_tokenizer_delimiter_emit_through(emitter,
                                                 emitter->origin + start)) {
        position = start;
        delivery->suspended = true;
        break;
      }
      if (space) {
        delivery->committed_end = emitter->origin + position;
      }
      self->in_word = word;
    }
  }
  delivery->scan_end = emitter->origin + position;
}

static iree_status_t iree_tokenizer_segmenter_whitespace_state_process(
    iree_tokenizer_segmenter_state_t* state, iree_string_view_t input,
    iree_tokenizer_segment_output_t output, iree_host_size_t* out_consumed,
    iree_host_size_t* out_segment_count) {
  iree_tokenizer_segmenter_whitespace_state_t* self =
      (iree_tokenizer_segmenter_whitespace_state_t*)state;
  *out_consumed = 0;
  *out_segment_count = 0;
  if (!input.size || !output.capacity) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_delimiter_check_input(&self->delivery, input.size));
  iree_tokenizer_delimiter_emitter_t emitter = {
      .state = &self->delivery,
      .output = output,
      .origin = self->delivery.input_base,
  };
  input.size -=
      iree_unicode_utf8_incomplete_tail_length(input.data, input.size);
  iree_tokenizer_whitespace_scan(self, input, &emitter);
  *out_consumed = iree_tokenizer_delimiter_consume(&self->delivery);
  *out_segment_count = emitter.count;
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_segmenter_whitespace_state_finalize(
    iree_tokenizer_segmenter_state_t* state, iree_string_view_t remaining_input,
    iree_tokenizer_segment_output_t output,
    iree_host_size_t* out_segment_count) {
  iree_tokenizer_segmenter_whitespace_state_t* self =
      (iree_tokenizer_segmenter_whitespace_state_t*)state;
  *out_segment_count = 0;
  IREE_RETURN_IF_ERROR(iree_tokenizer_delimiter_check_input(
      &self->delivery, remaining_input.size));
  iree_tokenizer_delimiter_emitter_t emitter = {
      .state = &self->delivery,
      .output = output,
      .origin = self->delivery.input_base,
  };
  iree_tokenizer_whitespace_scan(self, remaining_input, &emitter);
  if (iree_tokenizer_delimiter_finalize(&emitter)) {
    self->in_word = false;
  }
  *out_segment_count = emitter.count;
  return iree_ok_status();
}

static iree_host_size_t iree_tokenizer_segmenter_whitespace_state_prefix(
    iree_tokenizer_segmenter_state_t* state, iree_host_size_t limit) {
  iree_tokenizer_segmenter_whitespace_state_t* self =
      (iree_tokenizer_segmenter_whitespace_state_t*)state;
  return iree_tokenizer_delimiter_prefix(&self->delivery,
                                         self->delivery.scan_end, limit);
}

static bool iree_tokenizer_segmenter_whitespace_state_has_pending(
    const iree_tokenizer_segmenter_state_t* state) {
  const iree_tokenizer_segmenter_whitespace_state_t* self =
      (const iree_tokenizer_segmenter_whitespace_state_t*)state;
  return self->delivery.scan_end != self->delivery.committed_end;
}

static const iree_tokenizer_segmenter_vtable_t
    iree_tokenizer_segmenter_whitespace_vtable = {
        .destroy = iree_tokenizer_segmenter_whitespace_destroy,
        .state_initialize =
            iree_tokenizer_segmenter_whitespace_state_initialize,
        .state_deinitialize =
            iree_tokenizer_segmenter_whitespace_state_deinitialize,
        .state_process = iree_tokenizer_segmenter_whitespace_state_process,
        .state_finalize = iree_tokenizer_segmenter_whitespace_state_finalize,
        .state_has_pending =
            iree_tokenizer_segmenter_whitespace_state_has_pending,
        .state_prefix = iree_tokenizer_segmenter_whitespace_state_prefix,
};
