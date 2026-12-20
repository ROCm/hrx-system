// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/segmenter/split.h"

#include <string.h>

#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/segmenter/delimiter.h"

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_segmenter_split_t {
  // Segmenter vtable and required state size.
  iree_tokenizer_segmenter_t base;
  // Owns the segmenter and any compiled regex storage.
  iree_allocator_t allocator;
  // Handling of delimiters before inversion.
  iree_tokenizer_regex_split_behavior_t behavior;
  // Whether gaps are delimiters.
  bool invert;
  // Selects literal matching in place of the regex cursor.
  bool is_literal;
  union {
    struct {
      // Borrows the compiled tables in dfa_data.
      iree_tokenizer_regex_dfa_t dfa;
      // Owned compiled tables.
      uint8_t* dfa_data;
    } regex;
    struct {
      // Nonempty literal stored in the segmenter allocation.
      iree_string_view_t pattern;
      // Length of the next viable prefix on a mismatch, indexed by the
      // last matched byte. Complete matches never overlap.
      const iree_host_size_t* prefix_lengths;
    } literal;
  };
} iree_tokenizer_segmenter_split_t;

typedef struct iree_tokenizer_segmenter_split_state_t {
  // Back-reference to the immutable segmenter configuration.
  iree_tokenizer_segmenter_state_t base;
  // Byte positions and delimiter delivery policy.
  iree_tokenizer_delimiter_state_t delivery;
  union {
    // Borrows text only for the duration of each call.
    iree_tokenizer_regex_cursor_t regex;
    // Matched prefix length. The full length means delivery is suspended.
    iree_host_size_t literal_matched;
  };
} iree_tokenizer_segmenter_split_state_t;

//===----------------------------------------------------------------------===//
// Matchers
//===----------------------------------------------------------------------===//

static iree_status_t iree_tokenizer_split_match_callback(
    void* user_data, iree_tokenizer_regex_match_t match) {
  iree_tokenizer_delimiter_emitter_t* emitter =
      (iree_tokenizer_delimiter_emitter_t*)user_data;
  if (!iree_tokenizer_delimiter_match(emitter, match.start, match.end)) {
    return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
  }
  return iree_ok_status();
}

// A failed literal prefix can end with the start of another match. Follow
// successively shorter prefixes without rereading the preceding input.
static inline iree_host_size_t iree_tokenizer_split_literal_extend(
    const char* pattern, const iree_host_size_t* prefix_lengths,
    iree_host_size_t matched, char byte) {
  while (matched && pattern[matched] != byte) {
    matched = prefix_lengths[matched - 1];
  }
  return matched + (pattern[matched] == byte);
}

static bool iree_tokenizer_split_literal_scan(
    const iree_tokenizer_segmenter_split_t* segmenter,
    iree_tokenizer_segmenter_split_state_t* state, iree_string_view_t input,
    iree_tokenizer_delimiter_emitter_t* emitter) {
  const iree_string_view_t pattern = segmenter->literal.pattern;
  iree_host_size_t matched = state->literal_matched;
  iree_host_size_t position = state->delivery.scan_end - emitter->origin;
  while (true) {
    if (matched == pattern.size) {
      const iree_host_size_t end = emitter->origin + position;
      if (!iree_tokenizer_delimiter_match(emitter, end - matched, end)) {
        break;
      }
      matched = 0;
    }
    if (position == input.size) {
      break;
    }
    if (!matched) {
      const char* found =
          memchr(input.data + position, pattern.data[0], input.size - position);
      if (!found) {
        position = input.size;
        break;
      }
      position = (iree_host_size_t)(found - input.data) + 1;
      matched = 1;
    } else {
      matched = iree_tokenizer_split_literal_extend(
          pattern.data, segmenter->literal.prefix_lengths, matched,
          input.data[position++]);
    }
  }
  state->literal_matched = matched;
  state->delivery.scan_end = emitter->origin + position;
  return matched != pattern.size;
}

// On output exhaustion the matcher keeps the confirmed delimiter and
// scan_end points just after it. Reentry resumes delivery before scanning
// any new input, even if this call supplied the last bytes of the span.
static iree_status_t iree_tokenizer_split_scan(
    iree_tokenizer_segmenter_split_state_t* state, iree_string_view_t input,
    bool final, iree_tokenizer_delimiter_emitter_t* emitter) {
  const iree_tokenizer_segmenter_split_t* segmenter =
      (const iree_tokenizer_segmenter_split_t*)state->base.segmenter;
  iree_tokenizer_delimiter_state_t* delivery = &state->delivery;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_delimiter_check_input(delivery, input.size));
  if (segmenter->is_literal) {
    delivery->suspended =
        !iree_tokenizer_split_literal_scan(segmenter, state, input, emitter);
    return iree_ok_status();
  }

  // Only the end of the span can make a truncated sequence malformed.
  // The next view contains these uncommitted bytes again.
  if (!final) {
    input.size -=
        iree_unicode_utf8_incomplete_tail_length(input.data, input.size);
  }
  const iree_host_size_t prefix = delivery->scan_end - delivery->input_base;
  iree_status_t status = iree_tokenizer_regex_cursor_advance(
      &segmenter->regex.dfa, &state->regex, input, delivery->input_base, prefix,
      final, iree_tokenizer_split_match_callback, emitter);
  if (iree_status_is_resource_exhausted(status)) {
    iree_status_ignore(status);
    delivery->suspended = true;
    delivery->scan_end = state->regex.match_end;
  } else {
    IREE_RETURN_IF_ERROR(status);
    delivery->suspended = false;
    delivery->scan_end = delivery->input_base + input.size;
  }
  return iree_ok_status();
}

// The earliest possible delimiter starts at the retained literal prefix or
// regex candidate. With no candidate the gap extends to the scan position.
static inline iree_host_size_t iree_tokenizer_split_gap_end(
    const iree_tokenizer_segmenter_split_state_t* state) {
  const iree_tokenizer_segmenter_split_t* segmenter =
      (const iree_tokenizer_segmenter_split_t*)state->base.segmenter;
  if (segmenter->is_literal) {
    return state->delivery.scan_end - state->literal_matched;
  }
  return iree_tokenizer_regex_cursor_has_pending(&state->regex)
             ? state->regex.match_start
             : state->delivery.scan_end;
}

//===----------------------------------------------------------------------===//
// Vtable Implementation
//===----------------------------------------------------------------------===//

static const iree_tokenizer_segmenter_vtable_t
    iree_tokenizer_segmenter_split_vtable;

const iree_tokenizer_regex_dfa_t* iree_tokenizer_segmenter_split_isolated_dfa(
    const iree_tokenizer_segmenter_t* segmenter) {
  if (segmenter->vtable != &iree_tokenizer_segmenter_split_vtable) {
    return NULL;
  }
  const iree_tokenizer_segmenter_split_t* split =
      (const iree_tokenizer_segmenter_split_t*)segmenter;
  // Inversion exchanges matches and gaps. Isolated emits both either way.
  return !split->is_literal &&
                 split->behavior == IREE_TOKENIZER_UTIL_REGEX_SPLIT_ISOLATED
             ? &split->regex.dfa
             : NULL;
}

iree_status_t iree_tokenizer_segmenter_split_allocate(
    iree_tokenizer_regex_dfa_t dfa, uint8_t* dfa_data,
    iree_tokenizer_regex_split_behavior_t behavior, bool invert,
    iree_allocator_t allocator, iree_tokenizer_segmenter_t** out_segmenter) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_ASSERT_ARGUMENT(dfa_data);
  IREE_ASSERT_ARGUMENT(out_segmenter);
  *out_segmenter = NULL;

  iree_tokenizer_segmenter_split_t* segmenter = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_allocator_malloc(allocator, sizeof(*segmenter), (void**)&segmenter));

  iree_tokenizer_segmenter_initialize(
      &segmenter->base, &iree_tokenizer_segmenter_split_vtable,
      sizeof(iree_tokenizer_segmenter_split_state_t));
  segmenter->allocator = allocator;
  segmenter->behavior = behavior;
  segmenter->invert = invert;
  segmenter->is_literal = false;
  segmenter->regex.dfa = dfa;
  segmenter->regex.dfa_data = dfa_data;
  *out_segmenter = &segmenter->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

iree_status_t iree_tokenizer_segmenter_split_literal_allocate(
    iree_string_view_t pattern, iree_tokenizer_regex_split_behavior_t behavior,
    bool invert, iree_allocator_t allocator,
    iree_tokenizer_segmenter_t** out_segmenter) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_ASSERT_ARGUMENT(out_segmenter);
  *out_segmenter = NULL;

  if (pattern.size == 0) {
    IREE_RETURN_AND_END_ZONE(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "literal split pattern cannot be empty"));
  }

  // Store the literal and its Knuth-Morris-Pratt failure links together.
  // A one-byte delimiter needs neither a failure link nor a second allocation.
  iree_host_size_t total_size = 0;
  iree_host_size_t prefixes_offset = 0;
  iree_host_size_t pattern_offset = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, IREE_STRUCT_LAYOUT(
              sizeof(iree_tokenizer_segmenter_split_t), &total_size,
              IREE_STRUCT_FIELD(pattern.size - 1, iree_host_size_t,
                                &prefixes_offset),
              IREE_STRUCT_FIELD(pattern.size, char, &pattern_offset)));
  iree_tokenizer_segmenter_split_t* segmenter = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(allocator, total_size, (void**)&segmenter));

  char* bytes = (char*)segmenter + pattern_offset;
  memcpy(bytes, pattern.data, pattern.size);
  iree_host_size_t* prefixes =
      (iree_host_size_t*)((uint8_t*)segmenter + prefixes_offset);
  if (pattern.size > 1) {
    prefixes[0] = 0;
    for (iree_host_size_t i = 1; i < pattern.size - 1; ++i) {
      prefixes[i] = iree_tokenizer_split_literal_extend(
          bytes, prefixes, prefixes[i - 1], bytes[i]);
    }
  }
  iree_tokenizer_segmenter_initialize(
      &segmenter->base, &iree_tokenizer_segmenter_split_vtable,
      sizeof(iree_tokenizer_segmenter_split_state_t));
  segmenter->allocator = allocator;
  segmenter->behavior = behavior;
  segmenter->invert = invert;
  segmenter->is_literal = true;
  segmenter->literal.pattern = iree_make_string_view(bytes, pattern.size);
  segmenter->literal.prefix_lengths = prefixes;
  *out_segmenter = &segmenter->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_segmenter_split_destroy(
    iree_tokenizer_segmenter_t* segmenter) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_segmenter_split_t* self =
      (iree_tokenizer_segmenter_split_t*)segmenter;
  iree_allocator_t allocator = self->allocator;
  if (!self->is_literal) {
    iree_allocator_free(allocator, self->regex.dfa_data);
  }
  iree_allocator_free(allocator, self);
  IREE_TRACE_ZONE_END(z0);
}

// Returns the matcher to a known byte position without touching output
// progress. A completed span starts fresh. A forced flush continues the span.
static void iree_tokenizer_split_reset_matcher(
    iree_tokenizer_segmenter_split_state_t* state, iree_host_size_t position) {
  const iree_tokenizer_segmenter_split_t* segmenter =
      (const iree_tokenizer_segmenter_split_t*)state->base.segmenter;
  if (segmenter->is_literal) {
    state->literal_matched = 0;
  } else {
    iree_tokenizer_regex_cursor_reset(&state->regex, &segmenter->regex.dfa,
                                      position);
  }
}

static iree_status_t iree_tokenizer_segmenter_split_state_initialize(
    const iree_tokenizer_segmenter_t* segmenter, void* storage,
    iree_tokenizer_segmenter_state_t** out_state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  const iree_tokenizer_segmenter_split_t* self =
      (const iree_tokenizer_segmenter_split_t*)segmenter;
  iree_tokenizer_segmenter_split_state_t* state =
      (iree_tokenizer_segmenter_split_state_t*)storage;
  state->base.segmenter = segmenter;
  iree_tokenizer_delimiter_initialize(&state->delivery, self->behavior,
                                      self->invert);
  iree_tokenizer_split_reset_matcher(state, 0);
  *out_state = &state->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_segmenter_split_state_deinitialize(
    iree_tokenizer_segmenter_state_t* state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  (void)state;
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_tokenizer_segmenter_split_state_process(
    iree_tokenizer_segmenter_state_t* state, iree_string_view_t input,
    iree_tokenizer_segment_output_t output, iree_host_size_t* out_consumed,
    iree_host_size_t* out_segment_count) {
  iree_tokenizer_segmenter_split_state_t* self =
      (iree_tokenizer_segmenter_split_state_t*)state;
  *out_consumed = 0;
  *out_segment_count = 0;
  if (!input.size || !output.capacity) {
    return iree_ok_status();
  }

  iree_tokenizer_delimiter_emitter_t emitter = {
      .state = &self->delivery,
      .output = output,
      .origin = self->delivery.input_base,
  };
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_split_scan(self, input, /*final=*/false, &emitter));
  if (self->delivery.discard_gaps) {
    // Inverted REMOVED can release an unfinished gap immediately.
    self->delivery.committed_end = iree_tokenizer_split_gap_end(self);
  } else if (self->delivery.behavior ==
                 IREE_TOKENIZER_UTIL_REGEX_SPLIT_CONTIGUOUS &&
             self->delivery.pending_end > self->delivery.committed_end &&
             self->delivery.pending_end < iree_tokenizer_split_gap_end(self)) {
    // A confirmed gap closes the run even if no more delimiters arrive.
    self->delivery.suspended = !iree_tokenizer_delimiter_emit_through(
        &emitter, self->delivery.pending_end);
  }
  *out_consumed = iree_tokenizer_delimiter_consume(&self->delivery);
  *out_segment_count = emitter.count;
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_segmenter_split_state_finalize(
    iree_tokenizer_segmenter_state_t* state, iree_string_view_t remaining_input,
    iree_tokenizer_segment_output_t output,
    iree_host_size_t* out_segment_count) {
  iree_tokenizer_segmenter_split_state_t* self =
      (iree_tokenizer_segmenter_split_state_t*)state;
  *out_segment_count = 0;
  iree_tokenizer_delimiter_emitter_t emitter = {
      .state = &self->delivery,
      .output = output,
      .origin = self->delivery.input_base,
  };
  IREE_RETURN_IF_ERROR(iree_tokenizer_split_scan(self, remaining_input,
                                                 /*final=*/true, &emitter));
  if (iree_tokenizer_delimiter_finalize(&emitter)) {
    iree_tokenizer_split_reset_matcher(self, 0);
  }
  *out_segment_count = emitter.count;
  return iree_ok_status();
}

static bool iree_tokenizer_segmenter_split_state_has_pending(
    const iree_tokenizer_segmenter_state_t* state) {
  const iree_tokenizer_segmenter_split_state_t* self =
      (const iree_tokenizer_segmenter_split_state_t*)state;
  const iree_tokenizer_segmenter_split_t* segmenter =
      (const iree_tokenizer_segmenter_split_t*)state->segmenter;
  return iree_tokenizer_delimiter_has_pending(&self->delivery) ||
         (!segmenter->is_literal &&
          iree_tokenizer_regex_cursor_has_pending(&self->regex));
}

static iree_host_size_t iree_tokenizer_segmenter_split_state_prefix(
    iree_tokenizer_segmenter_state_t* state, iree_host_size_t limit) {
  iree_tokenizer_segmenter_split_state_t* self =
      (iree_tokenizer_segmenter_split_state_t*)state;
  const iree_tokenizer_segmenter_split_t* segmenter =
      (const iree_tokenizer_segmenter_split_t*)state->segmenter;
  iree_tokenizer_delimiter_state_t* delivery = &self->delivery;
  const iree_host_size_t gap_end = iree_tokenizer_split_gap_end(self);
  // An accepted regex match can still extend, but no continuation can
  // move its endpoint backwards. Include it only if it belongs to the
  // first retained segment. Never lend speculative lookahead or a match
  // the delimiter policy will discard.
  const bool retained =
      delivery->behavior != IREE_TOKENIZER_UTIL_REGEX_SPLIT_REMOVED ||
      delivery->discard_gaps;
  const bool same_segment =
      gap_end == delivery->committed_end ||
      delivery->behavior ==
          IREE_TOKENIZER_UTIL_REGEX_SPLIT_MERGED_WITH_PREVIOUS ||
      (delivery->behavior == IREE_TOKENIZER_UTIL_REGEX_SPLIT_CONTIGUOUS &&
       gap_end == delivery->pending_end);
  if (retained && same_segment && !segmenter->is_literal &&
      self->regex.best_branch != IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH) {
    iree_host_size_t prefix =
        iree_tokenizer_delimiter_prefix(delivery, self->regex.match_end, limit);
    // Deliver only the suffix still borrowed, preserving the DFA state,
    // the accepted endpoint, and the original span's anchor context.
    self->regex.match_start =
        iree_max(self->regex.match_start, delivery->input_base);
    return prefix;
  }
  return iree_tokenizer_delimiter_prefix(delivery, gap_end, limit);
}

static iree_status_t iree_tokenizer_segmenter_split_state_flush(
    iree_tokenizer_segmenter_state_t* state,
    iree_tokenizer_segment_output_t output, iree_host_size_t* out_segment_count,
    iree_host_size_t* out_bytes_committed) {
  iree_tokenizer_segmenter_split_state_t* self =
      (iree_tokenizer_segmenter_split_state_t*)state;
  const iree_tokenizer_segmenter_split_t* segmenter =
      (const iree_tokenizer_segmenter_split_t*)state->segmenter;
  *out_segment_count = 0;
  *out_bytes_committed = self->delivery.committed_end;
  if (!output.capacity) {
    return iree_ok_status();
  }

  iree_tokenizer_delimiter_emitter_t emitter = {
      .state = &self->delivery,
      .output = output,
      .origin = 0,
  };
  // More input is possible. Only an already confirmed candidate may be
  // delivered here. Never resolve a pending $ or lookahead as if at EOF.
  const iree_host_size_t end = self->delivery.scan_end;
  bool delivered = true;
  if (segmenter->is_literal) {
    if (self->literal_matched == segmenter->literal.pattern.size) {
      delivered = iree_tokenizer_delimiter_match(
          &emitter, end - self->literal_matched, end);
    }
  } else if (self->regex.best_branch != IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH) {
    delivered = iree_tokenizer_delimiter_match(
        &emitter, self->regex.match_start, self->regex.match_end);
  }
  if (delivered) {
    // The match is retired even when the trailing gap needs another slot.
    iree_tokenizer_split_reset_matcher(self, end);
    delivered = iree_tokenizer_delimiter_finish(&emitter);
  }
  self->delivery.suspended = !delivered;
  self->delivery.input_base = self->delivery.committed_end;
  *out_segment_count = emitter.count;
  *out_bytes_committed = self->delivery.committed_end;
  return iree_ok_status();
}

static const iree_tokenizer_segmenter_vtable_t
    iree_tokenizer_segmenter_split_vtable = {
        .destroy = iree_tokenizer_segmenter_split_destroy,
        .state_initialize = iree_tokenizer_segmenter_split_state_initialize,
        .state_deinitialize = iree_tokenizer_segmenter_split_state_deinitialize,
        .state_process = iree_tokenizer_segmenter_split_state_process,
        .state_finalize = iree_tokenizer_segmenter_split_state_finalize,
        .state_has_pending = iree_tokenizer_segmenter_split_state_has_pending,
        .state_flush = iree_tokenizer_segmenter_split_state_flush,
        .state_prefix = iree_tokenizer_segmenter_split_state_prefix,
};
