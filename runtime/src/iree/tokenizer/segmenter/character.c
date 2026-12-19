// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/segmenter/character.h"

#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/segmenter/delimiter.h"

//===----------------------------------------------------------------------===//
// Lifecycle
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_segmenter_character_t {
  // Segmenter vtable and required state size.
  iree_tokenizer_segmenter_t base;
  // Owns the immutable segmenter.
  iree_allocator_t allocator;
  // Delimiter set chosen once when importing the model.
  uint8_t set;
  // BERT drops whitespace between words. Other modes keep it in the gap.
  bool remove_whitespace;
  // Delivery policy applied to each matching scalar.
  iree_tokenizer_regex_split_behavior_t behavior;
} iree_tokenizer_segmenter_character_t;

typedef struct iree_tokenizer_segmenter_character_state_t {
  // Back-reference to the immutable configuration.
  iree_tokenizer_segmenter_state_t base;
  // Byte positions and delimiter delivery policy.
  iree_tokenizer_delimiter_state_t delivery;
} iree_tokenizer_segmenter_character_state_t;

static const iree_tokenizer_segmenter_vtable_t
    iree_tokenizer_segmenter_character_vtable;

static iree_status_t iree_tokenizer_segmenter_character_allocate(
    uint8_t set, iree_tokenizer_regex_split_behavior_t behavior,
    bool remove_whitespace, iree_allocator_t allocator,
    iree_tokenizer_segmenter_t** out_segmenter) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_ASSERT_ARGUMENT(out_segmenter);
  *out_segmenter = NULL;

  iree_tokenizer_segmenter_character_t* segmenter = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_allocator_malloc(allocator, sizeof(*segmenter), (void**)&segmenter));

  iree_tokenizer_segmenter_initialize(
      &segmenter->base, &iree_tokenizer_segmenter_character_vtable,
      sizeof(iree_tokenizer_segmenter_character_state_t));
  segmenter->allocator = allocator;
  segmenter->set = set;
  segmenter->remove_whitespace = remove_whitespace;
  segmenter->behavior = behavior;

  *out_segmenter = &segmenter->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

iree_status_t iree_tokenizer_segmenter_bert_allocate(
    iree_tokenizer_punctuation_set_t punctuation, iree_allocator_t allocator,
    iree_tokenizer_segmenter_t** out_segmenter) {
  return iree_tokenizer_segmenter_character_allocate(
      punctuation, IREE_TOKENIZER_UTIL_REGEX_SPLIT_ISOLATED,
      /*remove_whitespace=*/true, allocator, out_segmenter);
}

iree_status_t iree_tokenizer_segmenter_punctuation_allocate(
    iree_tokenizer_punctuation_set_t punctuation,
    iree_tokenizer_regex_split_behavior_t behavior, iree_allocator_t allocator,
    iree_tokenizer_segmenter_t** out_segmenter) {
  return iree_tokenizer_segmenter_character_allocate(
      punctuation, behavior, /*remove_whitespace=*/false, allocator,
      out_segmenter);
}

iree_status_t iree_tokenizer_segmenter_digits_allocate(
    iree_tokenizer_number_set_t numbers, bool individual_digits,
    iree_allocator_t allocator, iree_tokenizer_segmenter_t** out_segmenter) {
  return iree_tokenizer_segmenter_character_allocate(
      numbers,
      individual_digits ? IREE_TOKENIZER_UTIL_REGEX_SPLIT_ISOLATED
                        : IREE_TOKENIZER_UTIL_REGEX_SPLIT_CONTIGUOUS,
      /*remove_whitespace=*/false, allocator, out_segmenter);
}

static void iree_tokenizer_segmenter_character_destroy(
    iree_tokenizer_segmenter_t* segmenter) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_segmenter_character_t* self =
      (iree_tokenizer_segmenter_character_t*)segmenter;
  iree_allocator_t allocator = self->allocator;
  iree_allocator_free(allocator, self);
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_tokenizer_segmenter_character_state_initialize(
    const iree_tokenizer_segmenter_t* segmenter, void* storage,
    iree_tokenizer_segmenter_state_t** out_state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  const iree_tokenizer_segmenter_character_t* self =
      (const iree_tokenizer_segmenter_character_t*)segmenter;
  iree_tokenizer_segmenter_character_state_t* state =
      (iree_tokenizer_segmenter_character_state_t*)storage;
  state->base.segmenter = segmenter;
  iree_tokenizer_delimiter_initialize(&state->delivery, self->behavior,
                                      /*invert=*/false);
  *out_state = &state->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_segmenter_character_state_deinitialize(
    iree_tokenizer_segmenter_state_t* state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  (void)state;
  IREE_TRACE_ZONE_END(z0);
}

//===----------------------------------------------------------------------===//
// Unicode character classes
//===----------------------------------------------------------------------===//

// Maximal runs whose P or N membership differs from unicode.h's Unicode
// 15.1 categories in at least one set. For a hit, the mask is the entire
// membership across all four sets. This handles additions and removals.
typedef struct iree_tokenizer_character_range_t {
  // First scalar in the run.
  uint32_t start : 19;
  // Number of consecutive scalars, including start.
  uint32_t length : 9;
  // Punctuation and number sets containing this run.
  uint32_t sets : 4;
} iree_tokenizer_character_range_t;

static bool iree_tokenizer_character_lookup(uint32_t codepoint, uint8_t set) {
  enum {
    P8 = IREE_TOKENIZER_PUNCTUATION_8,
    P16 = IREE_TOKENIZER_PUNCTUATION_16,
    N18 = IREE_TOKENIZER_NUMBER_18,
    N = IREE_TOKENIZER_NUMBER_17 | IREE_TOKENIZER_NUMBER_18,
  };
  static const iree_tokenizer_character_range_t ranges[] = {
      {0x061D, 1, P16},   {0x09FD, 1, P16},   {0x0A76, 1, P16},
      {0x0C77, 1, P16},   {0x0C84, 1, P16},   {0x166D, 1, P8},
      {0x1B4E, 2, P16},   {0x1B7D, 3, P16},   {0x2E43, 13, P16},
      {0x2E52, 12, P16},  {0x10D40, 10, N},   {0x10D6E, 1, P16},
      {0x10EAD, 1, P16},  {0x10F55, 5, P16},  {0x10F86, 4, P16},
      {0x111C9, 1, P8},   {0x113D4, 2, P16},  {0x113D7, 2, P16},
      {0x1144B, 5, P16},  {0x1145A, 2, P16},  {0x1145D, 1, P16},
      {0x11660, 13, P16}, {0x116B9, 1, P16},  {0x116D0, 20, N},
      {0x1183B, 1, P16},  {0x11944, 3, P16},  {0x119E2, 1, P16},
      {0x11A3F, 8, P16},  {0x11A9A, 3, P16},  {0x11A9E, 5, P16},
      {0x11B00, 10, P16}, {0x11BE1, 1, P16},  {0x11BF0, 10, N},
      {0x11C41, 5, P16},  {0x11C70, 2, P16},  {0x11DE0, 10, N},
      {0x11EF7, 2, P16},  {0x11F43, 13, P16}, {0x11FFF, 1, P16},
      {0x1246F, 1, N18},  {0x12475, 11, N18}, {0x12550, 311, N18},
      {0x12FF1, 2, P16},  {0x16130, 10, N},   {0x16D6D, 3, P16},
      {0x16D70, 10, N},   {0x16E97, 4, P16},  {0x16FE2, 1, P16},
      {0x16FF4, 3, N},    {0x1CCF0, 10, N},   {0x1E5F1, 10, N},
      {0x1E5FF, 1, P16},  {0x1E95E, 2, P16},
  };
  // The changed ranges are concentrated in two bands. The rest, including
  // Latin-1, CJK punctuation and fullwidth digits, use the base categories.
  if ((codepoint >= 0x061D && codepoint <= 0x2E5D) ||
      (codepoint >= 0x10D40 && codepoint <= 0x1E95F)) {
    iree_host_size_t low = 0;
    iree_host_size_t high = IREE_ARRAYSIZE(ranges);
    while (low < high) {
      iree_host_size_t mid = low + (high - low) / 2;
      iree_tokenizer_character_range_t range = ranges[mid];
      if (codepoint < range.start) {
        high = mid;
      } else if (codepoint - range.start >= range.length) {
        low = mid + 1;
      } else {
        return (range.sets & set) != 0;
      }
    }
  }
  const iree_unicode_category_t category =
      (set & N) ? IREE_UNICODE_CATEGORY_NUMBER
                : IREE_UNICODE_CATEGORY_PUNCTUATION;
  return (iree_unicode_category(codepoint) & category) != 0;
}

static inline bool iree_tokenizer_character_matches(uint32_t codepoint,
                                                    uint8_t set) {
  const bool numbers =
      (set & (IREE_TOKENIZER_NUMBER_17 | IREE_TOKENIZER_NUMBER_18)) != 0;
  if (codepoint < 0x80) {
    if (numbers) {
      return codepoint >= '0' && codepoint <= '9';
    }
    return (codepoint >= '!' && codepoint <= '/') ||
           (codepoint >= ':' && codepoint <= '@') ||
           (codepoint >= '[' && codepoint <= '`') ||
           (codepoint >= '{' && codepoint <= '~');
  }
  if ((codepoint >= 0x100 && codepoint < 0x037E) || codepoint > 0x1FBF9) {
    return false;
  }
  // Only two punctuation marks in the kana and basic ideograph range.
  if (!numbers && codepoint >= 0x3040 && codepoint <= 0x9FFF) {
    return codepoint == 0x30A0 || codepoint == 0x30FB;
  }
  return iree_tokenizer_character_lookup(codepoint, set);
}

//===----------------------------------------------------------------------===//
// Character scan
//===----------------------------------------------------------------------===//

// Scan each scalar once across feeds. A single match may close a gap and
// emit the delimiter itself. If either part needs another output slot,
// revisit this scalar with the gap's committed prefix already accounted for.
static void iree_tokenizer_character_scan(
    const iree_tokenizer_segmenter_character_t* segmenter,
    iree_string_view_t input, iree_tokenizer_delimiter_emitter_t* emitter) {
  iree_tokenizer_delimiter_state_t* state = emitter->state;
  iree_host_size_t position = state->scan_end - emitter->origin;
  state->suspended = false;
  while (position < input.size) {
    const iree_host_size_t start = position;
    const uint32_t codepoint = iree_unicode_utf8_decode(input, &position);
    bool delivered = true;
    if (segmenter->remove_whitespace && iree_unicode_is_whitespace(codepoint)) {
      delivered = iree_tokenizer_delimiter_emit_through(
          emitter, emitter->origin + start);
      if (delivered) {
        state->committed_end = emitter->origin + position;
      }
    } else if (iree_tokenizer_character_matches(codepoint, segmenter->set)) {
      delivered = iree_tokenizer_delimiter_match(
          emitter, emitter->origin + start, emitter->origin + position);
    } else if (state->behavior == IREE_TOKENIZER_UTIL_REGEX_SPLIT_CONTIGUOUS &&
               state->pending_end > state->committed_end) {
      // The first non-delimiter closes a run. Release it without waiting
      // for another delimiter or the end of the input span.
      delivered =
          iree_tokenizer_delimiter_emit_through(emitter, state->pending_end);
    } else {
      // Once in a gap, adjacent ASCII letters only advance the byte cursor.
      // They never match punctuation, digits, or whitespace.
      while (position < input.size) {
        const uint32_t lower = (uint8_t)input.data[position] | 0x20u;
        if (lower < 'a' || lower > 'z') {
          break;
        }
        ++position;
      }
    }
    if (!delivered) {
      position = start;
      state->suspended = true;
      break;
    }
  }
  state->scan_end = emitter->origin + position;
}

static iree_status_t iree_tokenizer_segmenter_character_state_process(
    iree_tokenizer_segmenter_state_t* state, iree_string_view_t input,
    iree_tokenizer_segment_output_t output, iree_host_size_t* out_consumed,
    iree_host_size_t* out_segment_count) {
  iree_tokenizer_segmenter_character_state_t* self =
      (iree_tokenizer_segmenter_character_state_t*)state;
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
  iree_tokenizer_character_scan(
      (const iree_tokenizer_segmenter_character_t*)state->segmenter, input,
      &emitter);
  *out_consumed = iree_tokenizer_delimiter_consume(&self->delivery);
  *out_segment_count = emitter.count;
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_segmenter_character_state_finalize(
    iree_tokenizer_segmenter_state_t* state, iree_string_view_t remaining_input,
    iree_tokenizer_segment_output_t output,
    iree_host_size_t* out_segment_count) {
  iree_tokenizer_segmenter_character_state_t* self =
      (iree_tokenizer_segmenter_character_state_t*)state;
  *out_segment_count = 0;
  IREE_RETURN_IF_ERROR(iree_tokenizer_delimiter_check_input(
      &self->delivery, remaining_input.size));
  iree_tokenizer_delimiter_emitter_t emitter = {
      .state = &self->delivery,
      .output = output,
      .origin = self->delivery.input_base,
  };
  iree_tokenizer_character_scan(
      (const iree_tokenizer_segmenter_character_t*)state->segmenter,
      remaining_input, &emitter);
  iree_tokenizer_delimiter_finalize(&emitter);
  *out_segment_count = emitter.count;
  return iree_ok_status();
}

static iree_host_size_t iree_tokenizer_segmenter_character_state_take_prefix(
    iree_tokenizer_segmenter_state_t* state) {
  iree_tokenizer_segmenter_character_state_t* self =
      (iree_tokenizer_segmenter_character_state_t*)state;
  return iree_tokenizer_delimiter_take_prefix(&self->delivery,
                                              self->delivery.scan_end);
}

static bool iree_tokenizer_segmenter_character_state_has_pending(
    const iree_tokenizer_segmenter_state_t* state) {
  const iree_tokenizer_segmenter_character_state_t* self =
      (const iree_tokenizer_segmenter_character_state_t*)state;
  return self->delivery.suspended ||
         self->delivery.committed_end != self->delivery.scan_end;
}

//===----------------------------------------------------------------------===//
// VTable
//===----------------------------------------------------------------------===//

static const iree_tokenizer_segmenter_vtable_t
    iree_tokenizer_segmenter_character_vtable = {
        .destroy = iree_tokenizer_segmenter_character_destroy,
        .state_initialize = iree_tokenizer_segmenter_character_state_initialize,
        .state_deinitialize =
            iree_tokenizer_segmenter_character_state_deinitialize,
        .state_process = iree_tokenizer_segmenter_character_state_process,
        .state_finalize = iree_tokenizer_segmenter_character_state_finalize,
        .state_has_pending =
            iree_tokenizer_segmenter_character_state_has_pending,
        .state_take_prefix =
            iree_tokenizer_segmenter_character_state_take_prefix,
};
