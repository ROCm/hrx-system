// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_INPUT_TOKENS_H_
#define IREE_TOKENIZER_INPUT_TOKENS_H_

#include <string.h>

#include "iree/base/api.h"
#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/postprocessor.h"
#include "iree/tokenizer/special_tokens.h"

// Enough room to resolve any spelling and its right neighbor.
#define IREE_TOKENIZER_MATCH_LOOKAHEAD \
  (UINT8_MAX + IREE_UNICODE_UTF8_MAX_BYTE_LENGTH)

// State at the first position not yet ruled out as a spelling start. This
// frontier can run ahead of the bytes released to the next pipeline stage.
typedef struct iree_tokenizer_match_cursor_t {
  // Searched trailing whitespace that a later spelling might still claim.
  iree_host_size_t whitespace;
  // Unicode scalar immediately before the frontier, or zero at span start.
  uint32_t previous;
  // The preceding spelling claims whitespace up to the next nonspace.
  bool stripping;
} iree_tokenizer_match_cursor_t;

// Only dictionaries with contextual flags need this state.
typedef struct iree_tokenizer_input_context_t {
  // Matching before normalization, across all input feeds.
  iree_tokenizer_match_cursor_t raw;
  // Matching within the normalized span between two raw tokens.
  iree_tokenizer_match_cursor_t normalized;
  // Released raw bytes still awaiting normalization.
  iree_host_size_t raw_ordinary;
  // Raw bytes retained at the far end of transform_buffer across feeds.
  iree_host_size_t raw_space_length;
  // Previously withheld raw whitespace now draining to the normalizer.
  iree_host_size_t raw_remaining;
  // Rewritten whitespace still hidden from the segmenter.
  iree_host_size_t piece_pending;
} iree_tokenizer_input_context_t;

// Search complete scalars after |searched|. Discard |out_skip| bytes claimed
// by a preceding token. Ordinary text ends at match.offset - whitespace.
iree_tokenizer_special_token_match_t iree_tokenizer_match_context(
    const iree_tokenizer_special_tokens_t* tokens,
    iree_tokenizer_match_cursor_t* cursor, iree_string_view_t input,
    iree_host_size_t searched, bool span_complete, iree_host_size_t* out_skip);

// Retain the search frontier in logical normalized positions, including
// any confirmed spelling waiting for earlier segments to drain. Return
// positions relative to |input|, even after its storage moves.
static inline iree_tokenizer_special_token_match_t
iree_tokenizer_match_normalized(const iree_tokenizer_special_tokens_t* tokens,
                                iree_tokenizer_input_context_t* context,
                                iree_tokenizer_special_token_match_t* frontier,
                                iree_string_view_t input,
                                iree_host_size_t start, bool span_complete,
                                iree_host_size_t* out_skip) {
  iree_host_size_t searched = frontier->offset - start;
  *out_skip = 0;
  if (frontier->complete) {
    iree_tokenizer_special_token_match_t match = *frontier;
    match.offset = searched;
    return match;
  }
  iree_tokenizer_special_token_match_t match;
  if (context) {
    match = iree_tokenizer_match_context(tokens, &context->normalized, input,
                                         searched, span_complete, out_skip);
  } else {
    match = iree_tokenizer_special_tokens_find(
        tokens, iree_string_view_substr(input, searched, IREE_HOST_SIZE_MAX),
        span_complete);
    match.offset += searched;
  }
  *frontier = match;
  frontier->offset += start;
  return match;
}

// Extends |window| past producer credit only if a whitespace run reaches
// that far. Records the ordinary prefix for subsequent producer pulls.
iree_tokenizer_special_token_match_t iree_tokenizer_match_raw(
    const iree_tokenizer_special_tokens_t* tokens,
    iree_tokenizer_input_context_t* context, iree_string_view_t input,
    iree_string_view_t* window, bool span_complete, iree_host_size_t* out_skip);

// The spelling, including any trailing space of its own, now precedes the
// next search. A right strip can span arbitrarily many subsequent feeds.
void iree_tokenizer_match_commit(const iree_tokenizer_special_tokens_t* tokens,
                                 iree_tokenizer_match_cursor_t* cursor,
                                 uint32_t index, iree_string_view_t spelling);

// Emits the accepted token and any identical copies that fit. Only an
// unconditional leaf can supply a nonempty suffix.
iree_host_size_t iree_tokenizer_emit_added_tokens(
    iree_tokenizer_postprocessor_encode_state_t* postprocessor,
    iree_tokenizer_token_id_t id, iree_string_view_t spelling,
    iree_string_view_t suffix, iree_tokenizer_token_output_t output,
    iree_host_size_t first);

// A split spelling can be replayed from the tokenizer. Its right neighbor
// can end mid-scalar and is the only part that cannot be borrowed.
typedef struct iree_tokenizer_raw_input_t {
  // Immutable spelling, or a suffix left over when a shorter entry won.
  const char* spelling;
  // Bytes to replay from spelling.
  uint8_t spelling_length;
  // Number of valid bytes in tail.
  uint8_t tail_length;
  // Partial UTF-8 scalar immediately following the borrowed bytes.
  char tail[IREE_UNICODE_UTF8_MAX_BYTE_LENGTH - 1];
  // Batch input or finalization supplies the whole remaining sequence.
  bool complete;
} iree_tokenizer_raw_input_t;

static inline iree_host_size_t iree_tokenizer_raw_prefix_size(
    const iree_tokenizer_raw_input_t* prefix) {
  return prefix->spelling_length + prefix->tail_length;
}

// Most feeds borrow the caller's entire input. Join a split spelling with
// just enough new input to decide it or to recover its bytes as ordinary text.
static inline iree_string_view_t iree_tokenizer_raw_input_view(
    const iree_tokenizer_raw_input_t* prefix, iree_string_view_t chunk,
    char joined[IREE_TOKENIZER_MATCH_LOOKAHEAD]) {
  iree_host_size_t retained = iree_tokenizer_raw_prefix_size(prefix);
  if (!retained) {
    return chunk;
  }
  if (prefix->spelling_length) {
    memcpy(joined, prefix->spelling, prefix->spelling_length);
  }
  memcpy(joined + prefix->spelling_length, prefix->tail, prefix->tail_length);
  iree_host_size_t appended =
      iree_min(chunk.size, IREE_TOKENIZER_MATCH_LOOKAHEAD - retained);
  if (appended) {
    memcpy(joined + retained, chunk.data, appended);
  }
  return iree_make_string_view(joined, retained + appended);
}

// Retain the unresolved suffix after any whitespace has been saved. The
// caller may discard accepted bytes, including part of a right neighbor.
static inline void iree_tokenizer_raw_input_retain(
    iree_tokenizer_raw_input_t* prefix, iree_string_view_t* chunk,
    const iree_tokenizer_special_tokens_t* tokens,
    iree_tokenizer_special_token_match_t match, iree_string_view_t raw,
    iree_host_size_t window_size) {
  iree_host_size_t retained = iree_tokenizer_raw_prefix_size(prefix);
  prefix->spelling_length = (uint8_t)(window_size - match.offset);
  if (prefix->spelling_length) {
    prefix->spelling =
        iree_tokenizer_special_tokens_content(tokens, match.index).data;
  }
  // An unresolved search reached the end of the feed. Only a clipped
  // UTF-8 tail can remain beyond the spelling.
  IREE_ASSERT(raw.size - window_size <= sizeof(prefix->tail));
  prefix->tail_length = (uint8_t)(raw.size - window_size);
  if (prefix->tail_length) {
    memcpy(prefix->tail, raw.data + window_size, prefix->tail_length);
  }
  if (raw.size > retained) {
    *chunk = iree_string_view_remove_prefix(*chunk, raw.size - retained);
  }
}

// Consume in logical order, leaving any remainder eligible for another match.
static inline void iree_tokenizer_raw_input_consume(
    iree_tokenizer_raw_input_t* prefix, iree_string_view_t* chunk,
    iree_host_size_t length) {
  if (prefix->spelling_length) {
    uint8_t count = (uint8_t)iree_min(length, prefix->spelling_length);
    prefix->spelling += count;
    prefix->spelling_length -= count;
    length -= count;
  }
  if (prefix->tail_length && length) {
    uint8_t count = (uint8_t)iree_min(length, prefix->tail_length);
    prefix->tail_length -= count;
    memmove(prefix->tail, prefix->tail + count, prefix->tail_length);
    length -= count;
  }
  if (length) {
    *chunk = iree_string_view_remove_prefix(*chunk, length);
  }
}

#endif  // IREE_TOKENIZER_INPUT_TOKENS_H_
