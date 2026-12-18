// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_PIECE_STATE_H_
#define IREE_TOKENIZER_PIECE_STATE_H_

#include "iree/tokenizer/piece.h"

// Only streams with a piece normalizer need a window between the normalizer
// and the transform ring. It holds a full added-token prefix (at most 255
// bytes) plus another batch, even when the prefix ends in a partial scalar.
typedef struct iree_tokenizer_piece_state_t {
  // Logical input position of bytes[begin], used by normalized token matching.
  iree_host_size_t position;
  // First normalized byte still needed.
  uint16_t begin;
  // One past the last normalized byte.
  uint16_t end;
  // UTF-8 encoding of the marker, prepared once per stream.
  char marker[4];
  // Byte length of the encoded marker.
  uint8_t marker_length;
  // Whether the next word needs a marker unless it already starts with one.
  bool prefix;
  // Whether Unicode whitespace now separates words instead of leading the
  // piece.
  bool in_word;
  // Normalized bytes awaiting added-token matching or transformation.
  char bytes[512];
} iree_tokenizer_piece_state_t;

void iree_tokenizer_piece_state_initialize(
    const iree_tokenizer_piece_normalizer_t* normalizer,
    iree_tokenizer_piece_state_t* state);

// Starts a new piece after an added token. Bytes after the spelling may
// already be in the window and belong to this piece.
static inline void iree_tokenizer_piece_state_begin(
    const iree_tokenizer_piece_normalizer_t* normalizer,
    iree_tokenizer_piece_state_t* state) {
  state->prefix = normalizer->prepend == IREE_TOKENIZER_PREPEND_ALWAYS;
  state->in_word = false;
}

static inline void iree_tokenizer_piece_state_consume(
    iree_tokenizer_piece_state_t* state, iree_host_size_t length) {
  state->position += length;
  state->begin += (uint16_t)length;
  if (state->begin == state->end) {
    state->begin = state->end = 0;
  }
}

// Returns the writable suffix, compacting a split spelling when necessary.
iree_mutable_string_view_t iree_tokenizer_piece_state_output(
    iree_tokenizer_piece_state_t* state);

// Rewrites the prefix released by the matcher. A marker may be emitted
// separately under backpressure. A split ends the preceding segmenter span
// before the next word can contribute any bytes to it.
iree_host_size_t iree_tokenizer_piece_state_process(
    const iree_tokenizer_piece_normalizer_t* normalizer,
    iree_tokenizer_piece_state_t* state, iree_string_view_t input,
    iree_mutable_string_view_t output, bool has_pending_text,
    iree_host_size_t* out_written, bool* out_split);

#endif  // IREE_TOKENIZER_PIECE_STATE_H_
