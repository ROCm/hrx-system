// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/segmenter/punctuation.h"

#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/segmenter/delimiter.h"
#include "iree/tokenizer/segmenter/punctuation_class.h"

//===----------------------------------------------------------------------===//
// Lifecycle
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_segmenter_punctuation_t {
  // Segmenter vtable and required state size.
  iree_tokenizer_segmenter_t base;
  // Owns the immutable segmenter.
  iree_allocator_t allocator;
  // Delimiter policy applied to each punctuation character.
  iree_tokenizer_regex_split_behavior_t behavior;
} iree_tokenizer_segmenter_punctuation_t;

typedef struct iree_tokenizer_segmenter_punctuation_state_t {
  // Back-reference to the immutable configuration.
  iree_tokenizer_segmenter_state_t base;
  // Byte positions and delimiter delivery policy.
  iree_tokenizer_delimiter_state_t delivery;
} iree_tokenizer_segmenter_punctuation_state_t;

static const iree_tokenizer_segmenter_vtable_t
    iree_tokenizer_segmenter_punctuation_vtable;

iree_status_t iree_tokenizer_segmenter_punctuation_allocate(
    iree_tokenizer_regex_split_behavior_t behavior, iree_allocator_t allocator,
    iree_tokenizer_segmenter_t** out_segmenter) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_ASSERT_ARGUMENT(out_segmenter);
  *out_segmenter = NULL;

  iree_tokenizer_segmenter_punctuation_t* segmenter = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_allocator_malloc(allocator, sizeof(*segmenter), (void**)&segmenter));

  iree_tokenizer_segmenter_initialize(
      &segmenter->base, &iree_tokenizer_segmenter_punctuation_vtable,
      sizeof(iree_tokenizer_segmenter_punctuation_state_t));
  segmenter->allocator = allocator;
  segmenter->behavior = behavior;

  *out_segmenter = &segmenter->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_segmenter_punctuation_destroy(
    iree_tokenizer_segmenter_t* segmenter) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_segmenter_punctuation_t* self =
      (iree_tokenizer_segmenter_punctuation_t*)segmenter;
  iree_allocator_t allocator = self->allocator;
  iree_allocator_free(allocator, self);
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_tokenizer_segmenter_punctuation_state_initialize(
    const iree_tokenizer_segmenter_t* segmenter, void* storage,
    iree_tokenizer_segmenter_state_t** out_state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  const iree_tokenizer_segmenter_punctuation_t* self =
      (const iree_tokenizer_segmenter_punctuation_t*)segmenter;
  iree_tokenizer_segmenter_punctuation_state_t* state =
      (iree_tokenizer_segmenter_punctuation_state_t*)storage;
  state->base.segmenter = segmenter;
  iree_tokenizer_delimiter_initialize(&state->delivery, self->behavior,
                                      /*invert=*/false);
  *out_state = &state->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_segmenter_punctuation_state_deinitialize(
    iree_tokenizer_segmenter_state_t* state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  (void)state;
  IREE_TRACE_ZONE_END(z0);
}

//===----------------------------------------------------------------------===//
// Punctuation scan
//===----------------------------------------------------------------------===//

// Punctuation consumes one scalar per delimiter. Leave the scan position
// on that scalar if delivery needs another slot. On reentry only the
// uncommitted part of the delimiter and its preceding gap remains.
static void iree_tokenizer_punctuation_scan(
    iree_string_view_t input, iree_tokenizer_delimiter_emitter_t* emitter) {
  iree_tokenizer_delimiter_state_t* state = emitter->state;
  iree_host_size_t position = state->scan_end - emitter->origin;
  state->suspended = false;
  while (position < input.size) {
    const iree_host_size_t start = position;
    const uint32_t codepoint = iree_unicode_utf8_decode(input, &position);
    if (iree_tokenizer_is_punctuation(codepoint) &&
        !iree_tokenizer_delimiter_match(emitter, emitter->origin + start,
                                        emitter->origin + position)) {
      position = start;
      state->suspended = true;
      break;
    }
  }
  state->scan_end = emitter->origin + position;
}

static iree_status_t iree_tokenizer_segmenter_punctuation_state_process(
    iree_tokenizer_segmenter_state_t* state, iree_string_view_t input,
    iree_tokenizer_segment_output_t output, iree_host_size_t* out_consumed,
    iree_host_size_t* out_segment_count) {
  iree_tokenizer_segmenter_punctuation_state_t* self =
      (iree_tokenizer_segmenter_punctuation_state_t*)state;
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
  iree_tokenizer_punctuation_scan(input, &emitter);
  *out_consumed = iree_tokenizer_delimiter_consume(&self->delivery);
  *out_segment_count = emitter.count;
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_segmenter_punctuation_state_finalize(
    iree_tokenizer_segmenter_state_t* state, iree_string_view_t remaining_input,
    iree_tokenizer_segment_output_t output,
    iree_host_size_t* out_segment_count) {
  iree_tokenizer_segmenter_punctuation_state_t* self =
      (iree_tokenizer_segmenter_punctuation_state_t*)state;
  *out_segment_count = 0;
  IREE_RETURN_IF_ERROR(iree_tokenizer_delimiter_check_input(
      &self->delivery, remaining_input.size));
  iree_tokenizer_delimiter_emitter_t emitter = {
      .state = &self->delivery,
      .output = output,
      .origin = self->delivery.input_base,
  };
  iree_tokenizer_punctuation_scan(remaining_input, &emitter);
  iree_tokenizer_delimiter_finalize(&emitter);
  *out_segment_count = emitter.count;
  return iree_ok_status();
}

static bool iree_tokenizer_segmenter_punctuation_state_has_pending(
    const iree_tokenizer_segmenter_state_t* state) {
  const iree_tokenizer_segmenter_punctuation_state_t* self =
      (const iree_tokenizer_segmenter_punctuation_state_t*)state;
  return iree_tokenizer_delimiter_has_pending(&self->delivery);
}

//===----------------------------------------------------------------------===//
// VTable
//===----------------------------------------------------------------------===//

static const iree_tokenizer_segmenter_vtable_t
    iree_tokenizer_segmenter_punctuation_vtable = {
        .destroy = iree_tokenizer_segmenter_punctuation_destroy,
        .state_initialize =
            iree_tokenizer_segmenter_punctuation_state_initialize,
        .state_deinitialize =
            iree_tokenizer_segmenter_punctuation_state_deinitialize,
        .state_process = iree_tokenizer_segmenter_punctuation_state_process,
        .state_finalize = iree_tokenizer_segmenter_punctuation_state_finalize,
        .state_has_pending =
            iree_tokenizer_segmenter_punctuation_state_has_pending,
};
