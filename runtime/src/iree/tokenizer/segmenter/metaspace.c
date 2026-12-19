// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/segmenter/metaspace.h"

#include <string.h>

#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/segmenter/delimiter.h"

typedef struct iree_tokenizer_segmenter_metaspace_t {
  // Segmenter vtable and caller storage requirement.
  iree_tokenizer_segmenter_t base;
  // Owns the immutable segmenter.
  iree_allocator_t allocator;
  // UTF-8 spelling of the marker, including a literal U+0000.
  uint8_t replacement_bytes[4];
  // Encoded length in bytes, or zero when splitting is disabled.
  uint8_t replacement_length;
} iree_tokenizer_segmenter_metaspace_t;

typedef struct iree_tokenizer_segmenter_metaspace_state_t {
  // Back-reference to the immutable marker.
  iree_tokenizer_segmenter_state_t base;
  // The scanner may run ahead of the last complete word.
  iree_tokenizer_delimiter_state_t delivery;
} iree_tokenizer_segmenter_metaspace_state_t;

static const iree_tokenizer_segmenter_vtable_t
    iree_tokenizer_segmenter_metaspace_vtable;

iree_status_t iree_tokenizer_segmenter_metaspace_allocate(
    uint32_t replacement_codepoint, bool split_enabled,
    iree_allocator_t allocator, iree_tokenizer_segmenter_t** out_segmenter) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_ASSERT_ARGUMENT(out_segmenter);
  *out_segmenter = NULL;

  char marker[4];
  const uint8_t length =
      (uint8_t)iree_unicode_utf8_encode(replacement_codepoint, marker);
  if (length == 0) {
    IREE_RETURN_AND_END_ZONE(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "invalid replacement codepoint U+%04X",
                             replacement_codepoint));
  }

  iree_tokenizer_segmenter_metaspace_t* segmenter = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_allocator_malloc(allocator, sizeof(*segmenter), (void**)&segmenter));
  iree_tokenizer_segmenter_initialize(
      &segmenter->base, &iree_tokenizer_segmenter_metaspace_vtable,
      sizeof(iree_tokenizer_segmenter_metaspace_state_t));
  segmenter->allocator = allocator;
  memcpy(segmenter->replacement_bytes, marker, length);
  segmenter->replacement_length = split_enabled ? length : 0;
  *out_segmenter = &segmenter->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_segmenter_metaspace_destroy(
    iree_tokenizer_segmenter_t* segmenter) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_segmenter_metaspace_t* self =
      (iree_tokenizer_segmenter_metaspace_t*)segmenter;
  iree_allocator_t allocator = self->allocator;
  iree_allocator_free(allocator, self);
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_tokenizer_segmenter_metaspace_state_initialize(
    const iree_tokenizer_segmenter_t* segmenter, void* storage,
    iree_tokenizer_segmenter_state_t** out_state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_segmenter_metaspace_state_t* state =
      (iree_tokenizer_segmenter_metaspace_state_t*)storage;
  state->base.segmenter = segmenter;
  iree_tokenizer_delimiter_initialize(
      &state->delivery, IREE_TOKENIZER_UTIL_REGEX_SPLIT_MERGED_WITH_NEXT,
      /*invert=*/false);
  *out_state = &state->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_segmenter_metaspace_state_deinitialize(
    iree_tokenizer_segmenter_state_t* state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  (void)state;
  IREE_TRACE_ZONE_END(z0);
}

// A marker is one UTF-8 scalar. Its leading byte cannot occur in the
// continuation bytes, so valid occurrences never overlap. A short suffix
// starting with the leading byte waits for more input, or becomes ordinary
// text at the real end of the span.
static void iree_tokenizer_metaspace_scan(
    const iree_tokenizer_segmenter_metaspace_t* segmenter,
    iree_string_view_t input, bool final,
    iree_tokenizer_delimiter_emitter_t* emitter) {
  iree_tokenizer_delimiter_state_t* state = emitter->state;
  state->suspended = false;
  const iree_host_size_t length = segmenter->replacement_length;
  if (!length) {
    state->scan_end = emitter->origin + input.size;
    return;
  }
  iree_host_size_t position = state->scan_end - emitter->origin;
  while (position < input.size) {
    const char* marker =
        memchr(input.data + position, segmenter->replacement_bytes[0],
               input.size - position);
    if (!marker) {
      position = input.size;
      break;
    }
    position = (iree_host_size_t)(marker - input.data);
    if (input.size - position < length) {
      if (final) {
        position = input.size;
      }
      break;
    }
    if (memcmp(marker, segmenter->replacement_bytes, length)) {
      ++position;
      continue;
    }
    // The marker belongs to the new segment. If the preceding segment
    // doesn't fit, retry this marker without rescanning the word.
    if (!iree_tokenizer_delimiter_emit_through(emitter,
                                               emitter->origin + position)) {
      state->suspended = true;
      break;
    }
    position += length;
  }
  state->scan_end = emitter->origin + position;
}

static iree_status_t iree_tokenizer_segmenter_metaspace_state_process(
    iree_tokenizer_segmenter_state_t* state, iree_string_view_t input,
    iree_tokenizer_segment_output_t output, iree_host_size_t* out_consumed,
    iree_host_size_t* out_segment_count) {
  iree_tokenizer_segmenter_metaspace_state_t* self =
      (iree_tokenizer_segmenter_metaspace_state_t*)state;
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
  iree_tokenizer_metaspace_scan(
      (const iree_tokenizer_segmenter_metaspace_t*)state->segmenter, input,
      /*final=*/false, &emitter);
  *out_consumed = iree_tokenizer_delimiter_consume(&self->delivery);
  *out_segment_count = emitter.count;
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_segmenter_metaspace_state_finalize(
    iree_tokenizer_segmenter_state_t* state, iree_string_view_t remaining_input,
    iree_tokenizer_segment_output_t output,
    iree_host_size_t* out_segment_count) {
  iree_tokenizer_segmenter_metaspace_state_t* self =
      (iree_tokenizer_segmenter_metaspace_state_t*)state;
  *out_segment_count = 0;
  IREE_RETURN_IF_ERROR(iree_tokenizer_delimiter_check_input(
      &self->delivery, remaining_input.size));
  iree_tokenizer_delimiter_emitter_t emitter = {
      .state = &self->delivery,
      .output = output,
      .origin = self->delivery.input_base,
  };
  iree_tokenizer_metaspace_scan(
      (const iree_tokenizer_segmenter_metaspace_t*)state->segmenter,
      remaining_input, /*final=*/true, &emitter);
  iree_tokenizer_delimiter_finalize(&emitter);
  *out_segment_count = emitter.count;
  return iree_ok_status();
}

static iree_host_size_t iree_tokenizer_segmenter_metaspace_state_take_prefix(
    iree_tokenizer_segmenter_state_t* state) {
  iree_tokenizer_segmenter_metaspace_state_t* self =
      (iree_tokenizer_segmenter_metaspace_state_t*)state;
  return iree_tokenizer_delimiter_take_prefix(&self->delivery,
                                              self->delivery.scan_end);
}

static bool iree_tokenizer_segmenter_metaspace_state_has_pending(
    const iree_tokenizer_segmenter_state_t* state) {
  const iree_tokenizer_segmenter_metaspace_state_t* self =
      (const iree_tokenizer_segmenter_metaspace_state_t*)state;
  return self->delivery.suspended ||
         self->delivery.committed_end != self->delivery.scan_end;
}

//===----------------------------------------------------------------------===//
// VTable
//===----------------------------------------------------------------------===//

static const iree_tokenizer_segmenter_vtable_t
    iree_tokenizer_segmenter_metaspace_vtable = {
        .destroy = iree_tokenizer_segmenter_metaspace_destroy,
        .state_initialize = iree_tokenizer_segmenter_metaspace_state_initialize,
        .state_deinitialize =
            iree_tokenizer_segmenter_metaspace_state_deinitialize,
        .state_process = iree_tokenizer_segmenter_metaspace_state_process,
        .state_finalize = iree_tokenizer_segmenter_metaspace_state_finalize,
        .state_has_pending =
            iree_tokenizer_segmenter_metaspace_state_has_pending,
        .state_take_prefix =
            iree_tokenizer_segmenter_metaspace_state_take_prefix,
};
