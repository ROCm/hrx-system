// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/segmenter/whitespace.h"

#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/segmenter/delimiter.h"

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

// Unicode 16.0 word characters are Alphabetic, M, Nd, Pc and Join_Control.
// The shared Unicode 15.1 tables already cover L, M and Nd. These disjoint
// ranges add the other Alphabetic characters (including letter numbers),
// connectors, join controls and newly assigned letters, marks and digits.
// DerivedCoreProperties.txt, UnicodeData.txt and PropList.txt define the
// union. ASCII underscore is handled with the other ASCII word characters.
typedef struct iree_tokenizer_word_range_t {
  // First scalar in this run.
  uint32_t start : 20;
  // Number of consecutive scalars (at most 3995).
  uint32_t length : 12;
} iree_tokenizer_word_range_t;

static const iree_tokenizer_word_range_t iree_tokenizer_word_ranges[] = {
    {0x0897, 1},   {0x16EE, 3},   {0x1C89, 2},    {0x200C, 2},
    {0x203F, 2},   {0x2054, 1},   {0x2160, 35},   {0x2185, 4},
    {0x24B6, 52},  {0x3007, 1},   {0x3021, 9},    {0x3038, 3},
    {0xA6E6, 10},  {0xA7CB, 3},   {0xA7DA, 3},    {0xFE33, 2},
    {0xFE4D, 3},   {0xFF3F, 1},   {0x10140, 53},  {0x10341, 1},
    {0x1034A, 1},  {0x103D1, 5},  {0x105C0, 52},  {0x10D40, 38},
    {0x10D69, 5},  {0x10D6F, 23}, {0x10EC2, 3},   {0x10EFC, 1},
    {0x11380, 10}, {0x1138B, 1},  {0x1138E, 1},   {0x11390, 38},
    {0x113B7, 10}, {0x113C2, 1},  {0x113C5, 1},   {0x113C7, 4},
    {0x113CC, 8},  {0x113E1, 2},  {0x116D0, 20},  {0x11BC0, 33},
    {0x11BF0, 10}, {0x11F5A, 1},  {0x12400, 111}, {0x13460, 3995},
    {0x16100, 58}, {0x16D40, 45}, {0x16D70, 10},  {0x18CFF, 1},
    {0x1CCF0, 10}, {0x1E5D0, 43}, {0x1F130, 26},  {0x1F150, 26},
    {0x1F170, 26},
};

static bool iree_tokenizer_whitespace_is_word(uint32_t codepoint) {
  if (codepoint < 0x80) {
    return (codepoint >= 'a' && codepoint <= 'z') ||
           (codepoint >= 'A' && codepoint <= 'Z') ||
           (codepoint >= '0' && codepoint <= '9') || codepoint == '_';
  }
  iree_unicode_category_t category = iree_unicode_category(codepoint);
  if (category & (IREE_UNICODE_CATEGORY_LETTER | IREE_UNICODE_CATEGORY_MARK)) {
    return true;
  }
  if ((category & IREE_UNICODE_CATEGORY_NUMBER) &&
      iree_unicode_is_decimal(codepoint)) {
    return true;
  }
  iree_host_size_t low = 0;
  iree_host_size_t high = IREE_ARRAYSIZE(iree_tokenizer_word_ranges);
  while (low < high) {
    iree_host_size_t middle = (low + high) / 2;
    const iree_tokenizer_word_range_t* range =
        &iree_tokenizer_word_ranges[middle];
    if (codepoint < range->start) {
      high = middle;
    } else if (codepoint - range->start < range->length) {
      return true;
    } else {
      low = middle + 1;
    }
  }
  return false;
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
    const bool word = segmenter->split_words && !space &&
                      iree_tokenizer_whitespace_is_word(codepoint);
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

static iree_host_size_t iree_tokenizer_segmenter_whitespace_state_take_prefix(
    iree_tokenizer_segmenter_state_t* state) {
  iree_tokenizer_segmenter_whitespace_state_t* self =
      (iree_tokenizer_segmenter_whitespace_state_t*)state;
  return iree_tokenizer_delimiter_take_prefix(&self->delivery,
                                              self->delivery.scan_end);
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
        .state_take_prefix =
            iree_tokenizer_segmenter_whitespace_state_take_prefix,
};
