// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/piece_state.h"

#include <string.h>

#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/input_tokens.h"

void iree_tokenizer_piece_state_initialize(
    const iree_tokenizer_piece_normalizer_t* normalizer,
    iree_tokenizer_piece_state_t* state) {
  state->position = 0;
  state->begin = state->end = 0;
  state->marker_length =
      (uint8_t)iree_unicode_utf8_encode(normalizer->replacement, state->marker);
  state->prefix = normalizer->prepend != IREE_TOKENIZER_PREPEND_NEVER;
  state->in_word = false;
}

iree_mutable_string_view_t iree_tokenizer_piece_state_output(
    iree_tokenizer_piece_state_t* state) {
  // Even the longest single-word spelling needs its full right neighbor.
  if (state->begin > sizeof(state->bytes) - IREE_TOKENIZER_MATCH_LOOKAHEAD) {
    state->end -= state->begin;
    memmove(state->bytes, state->bytes + state->begin, state->end);
    state->begin = 0;
  }
  return iree_make_mutable_string_view(state->bytes + state->end,
                                       sizeof(state->bytes) - state->end);
}

iree_host_size_t iree_tokenizer_piece_state_process(
    const iree_tokenizer_piece_normalizer_t* normalizer,
    iree_tokenizer_piece_state_t* state, iree_string_view_t input,
    iree_mutable_string_view_t output, bool span_open,
    iree_host_size_t* out_written, bool* out_split) {
  *out_split = false;
  const bool unicode =
      normalizer->whitespace != IREE_TOKENIZER_WHITESPACE_ONLY_SPACE;
  iree_host_size_t read = 0;
  iree_host_size_t written = 0;
  while (read < input.size) {
    iree_host_size_t next = read;
    uint32_t scalar = iree_unicode_utf8_decode(input, &next);
    if (unicode && iree_unicode_is_whitespace(scalar)) {
      // Defer the separator until the next word. Leading and trailing runs
      // can be arbitrarily long without retaining any whitespace.
      if (normalizer->whitespace == IREE_TOKENIZER_WHITESPACE_SPLIT) {
        if (written || span_open) {
          *out_split = true;
          break;
        }
        state->prefix = normalizer->prepend == IREE_TOKENIZER_PREPEND_ALWAYS;
      } else {
        state->prefix |= state->in_word;
      }
      state->in_word = false;
      read = next;
      continue;
    }

    const bool replace = !unicode && scalar == ' ';
    if (replace || (state->prefix && scalar != normalizer->replacement)) {
      if (output.size - written < state->marker_length) {
        break;
      }
      memcpy(output.data + written, state->marker, state->marker_length);
      written += state->marker_length;
      state->prefix = false;
      if (replace) {
        read = next;
        continue;
      }
    }

    // Only the first scalar can trigger a prefix. Extend the copy up to
    // the next possible separator without crossing the output limit.
    if (!unicode) {
      iree_host_size_t count =
          iree_min(input.size - read, output.size - written);
      const char* space = memchr(input.data + read, ' ', count);
      next = space ? (iree_host_size_t)(space - input.data) : read + count;
      // Only an output cut before a continuation byte can split a scalar.
      // A space ends the run even if the preceding bytes are malformed.
      if (next < input.size && ((uint8_t)input.data[next] & 0xC0) == 0x80) {
        next -= iree_unicode_utf8_incomplete_tail_length(input.data + read,
                                                         next - read);
      }
    } else if (scalar < 0x80) {
      // ASCII above space contains no Unicode whitespace.
      iree_host_size_t limit =
          read + iree_min(input.size - read, output.size - written);
      if (next < limit) {
        next += iree_unicode_ascii_range_prefix_length(
            input.data + next, limit - next, 0x21, 0x7F);
      }
    }
    if (next == read || next - read > output.size - written) {
      break;
    }
    memcpy(output.data + written, input.data + read, next - read);
    written += next - read;
    read = next;
    state->prefix = false;
    state->in_word = true;
  }
  *out_written = written;
  iree_tokenizer_piece_state_consume(state, read);
  return read;
}
