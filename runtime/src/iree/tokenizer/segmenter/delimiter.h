// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Segment delivery shared by pre-tokenizers that recognize delimiters.

#ifndef IREE_TOKENIZER_SEGMENTER_DELIMITER_H_
#define IREE_TOKENIZER_SEGMENTER_DELIMITER_H_

#include "iree/tokenizer/regex/exec.h"
#include "iree/tokenizer/segmenter.h"

// Positions are byte offsets in one input span. A matcher can scan ahead
// of the first byte whose segment boundary is still undecided.
typedef struct iree_tokenizer_delimiter_state_t {
  // Origin of the caller's retained input view. Fixed throughout finalize.
  iree_host_size_t input_base;
  // Next absolute byte to examine, including when resuming a match.
  iree_host_size_t scan_end;
  // First byte neither emitted nor discarded.
  iree_host_size_t committed_end;
  // End of a delimiter run held for CONTIGUOUS or MERGED_WITH_NEXT.
  iree_host_size_t pending_end;
  // Physical merge direction after applying inversion.
  iree_tokenizer_regex_split_behavior_t behavior;
  // Inverted REMOVED releases gaps and emits only matches.
  bool discard_gaps;
  // A confirmed segment did not fit in the latest output batch.
  bool suspended;
} iree_tokenizer_delimiter_state_t;

// Starts a new span without changing how delimiters are handled.
static inline void iree_tokenizer_delimiter_reset(
    iree_tokenizer_delimiter_state_t* state) {
  state->input_base = 0;
  state->scan_end = 0;
  state->committed_end = 0;
  state->pending_end = 0;
  state->suspended = false;
}

static inline void iree_tokenizer_delimiter_initialize(
    iree_tokenizer_delimiter_state_t* state,
    iree_tokenizer_regex_split_behavior_t behavior, bool invert) {
  // When gaps are delimiters, a gap joined to the next match is a match
  // joined to the preceding gap. Segment order and runs are unchanged.
  if (invert) {
    if (behavior == IREE_TOKENIZER_UTIL_REGEX_SPLIT_MERGED_WITH_NEXT) {
      behavior = IREE_TOKENIZER_UTIL_REGEX_SPLIT_MERGED_WITH_PREVIOUS;
    } else if (behavior ==
               IREE_TOKENIZER_UTIL_REGEX_SPLIT_MERGED_WITH_PREVIOUS) {
      behavior = IREE_TOKENIZER_UTIL_REGEX_SPLIT_MERGED_WITH_NEXT;
    }
  }
  state->behavior = behavior;
  state->discard_gaps =
      invert && behavior == IREE_TOKENIZER_UTIL_REGEX_SPLIT_REMOVED;
  iree_tokenizer_delimiter_reset(state);
}

static inline bool iree_tokenizer_delimiter_has_pending(
    const iree_tokenizer_delimiter_state_t* state) {
  return state->suspended || state->committed_end < state->pending_end;
}

// The next view must begin with the entire uncommitted prefix.
static inline iree_status_t iree_tokenizer_delimiter_check_input(
    const iree_tokenizer_delimiter_state_t* state,
    iree_host_size_t input_length) {
  const iree_host_size_t prefix = state->scan_end - state->input_base;
  if (IREE_UNLIKELY(input_length < prefix)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "segmenter input omitted %" PRIhsz
                            " retained bytes",
                            prefix - input_length);
  }
  if (IREE_UNLIKELY(input_length > IREE_HOST_SIZE_MAX - state->input_base)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "input span exceeds segment offset range");
  }
  return iree_ok_status();
}

// Release a committed prefix. Finalize keeps its input origin until all
// batches have arrived and only process advances it between batches.
static inline iree_host_size_t iree_tokenizer_delimiter_consume(
    iree_tokenizer_delimiter_state_t* state) {
  const iree_host_size_t consumed = state->committed_end - state->input_base;
  state->input_base = state->committed_end;
  return consumed;
}

// A stalled matcher knows that bytes through |end| belong to its next
// segment. Lend the prefix to the next child, retaining one byte so the
// true boundary will still arrive as a nonempty segment. Scan positions
// and the matcher's context stay relative to the original span.
static inline iree_host_size_t iree_tokenizer_delimiter_prefix(
    iree_tokenizer_delimiter_state_t* state, iree_host_size_t end,
    iree_host_size_t limit) {
  if (end <= state->committed_end) {
    return 0;
  }
  const iree_host_size_t available = end - 1 - state->committed_end;
  state->committed_end += iree_min(available, limit);
  iree_tokenizer_delimiter_consume(state);
  return available;
}

// A batch may end between two segments from the same match. Committing
// each slot separately makes revisiting that match idempotent.
typedef struct iree_tokenizer_delimiter_emitter_t {
  // Persistent position and delimiter policy.
  iree_tokenizer_delimiter_state_t* state;
  // Caller-provided output slots.
  iree_tokenizer_segment_output_t output;
  // Byte offset of the caller's input view, or zero for absolute offsets.
  iree_host_size_t origin;
  // Number of slots written in this batch.
  iree_host_size_t count;
} iree_tokenizer_delimiter_emitter_t;

static inline bool iree_tokenizer_delimiter_emit_through(
    iree_tokenizer_delimiter_emitter_t* emitter, iree_host_size_t end) {
  const iree_host_size_t start = emitter->state->committed_end;
  if (end <= start) {
    return true;
  }
  if (emitter->count == emitter->output.capacity) {
    return false;
  }
  iree_tokenizer_segment_t* segment = &emitter->output.values[emitter->count++];
  segment->start = start - emitter->origin;
  segment->end = end - emitter->origin;
  emitter->state->committed_end = end;
  return true;
}

// Accepts one nonempty match in input order. If a slot was unavailable,
// repeat with this same match and new output before advancing the matcher.
static inline bool iree_tokenizer_delimiter_match(
    iree_tokenizer_delimiter_emitter_t* emitter, iree_host_size_t start,
    iree_host_size_t end) {
  iree_tokenizer_delimiter_state_t* state = emitter->state;
  switch (state->behavior) {
    case IREE_TOKENIZER_UTIL_REGEX_SPLIT_REMOVED:
      if (state->discard_gaps) {
        state->committed_end = start;
        return iree_tokenizer_delimiter_emit_through(emitter, end);
      }
      if (!iree_tokenizer_delimiter_emit_through(emitter, start)) {
        return false;
      }
      state->committed_end = end;
      return true;
    case IREE_TOKENIZER_UTIL_REGEX_SPLIT_ISOLATED:
      return iree_tokenizer_delimiter_emit_through(emitter, start) &&
             iree_tokenizer_delimiter_emit_through(emitter, end);
    case IREE_TOKENIZER_UTIL_REGEX_SPLIT_MERGED_WITH_PREVIOUS:
      return iree_tokenizer_delimiter_emit_through(emitter, end);
    case IREE_TOKENIZER_UTIL_REGEX_SPLIT_MERGED_WITH_NEXT:
      // The previous delimiter and any following gap form one segment.
      if (!iree_tokenizer_delimiter_emit_through(emitter, start)) {
        return false;
      }
      state->pending_end = end;
      return true;
    case IREE_TOKENIZER_UTIL_REGEX_SPLIT_CONTIGUOUS:
      // Only a nonempty gap closes the previous delimiter run.
      if (start != state->pending_end &&
          (!iree_tokenizer_delimiter_emit_through(emitter,
                                                  state->pending_end) ||
           !iree_tokenizer_delimiter_emit_through(emitter, start))) {
        return false;
      }
      state->pending_end = end;
      return true;
  }
  IREE_BUILTIN_UNREACHABLE();
}

// Completes pending runs, including those ending exactly at the boundary.
static inline bool iree_tokenizer_delimiter_finish(
    iree_tokenizer_delimiter_emitter_t* emitter) {
  iree_tokenizer_delimiter_state_t* state = emitter->state;
  if (state->discard_gaps) {
    state->committed_end = state->scan_end;
    return true;
  }
  if (state->behavior == IREE_TOKENIZER_UTIL_REGEX_SPLIT_CONTIGUOUS &&
      !iree_tokenizer_delimiter_emit_through(emitter, state->pending_end)) {
    return false;
  }
  return iree_tokenizer_delimiter_emit_through(emitter, state->scan_end);
}

// Completes a span only when the matcher and its trailing segments have
// both drained. Otherwise the next batch still uses the same input origin.
static inline bool iree_tokenizer_delimiter_finalize(
    iree_tokenizer_delimiter_emitter_t* emitter) {
  if (emitter->state->suspended || !iree_tokenizer_delimiter_finish(emitter)) {
    emitter->state->suspended = true;
    return false;
  }
  iree_tokenizer_delimiter_reset(emitter->state);
  return true;
}

#endif  // IREE_TOKENIZER_SEGMENTER_DELIMITER_H_
