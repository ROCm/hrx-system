// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/decoder/utf8.h"

#include <string.h>

// Complete the replacement before accepting another byte. A retry must
// never start in the middle of a character.
static bool iree_tokenizer_utf8_replace(iree_mutable_string_view_t output,
                                        iree_host_size_t* position) {
  if (output.size - *position < 3) {
    return false;
  }
  memcpy(output.data + *position, "\xEF\xBF\xBD", 3);
  *position += 3;
  return true;
}

bool iree_tokenizer_utf8_flush(iree_tokenizer_utf8_state_t* state,
                               iree_mutable_string_view_t output,
                               iree_host_size_t* position) {
  if (!state->pending_count) {
    return true;
  }
  state->width = 0;
  if (!state->replace_each_byte) {
    state->pending_count = 1;
  }
  while (state->pending_count &&
         iree_tokenizer_utf8_replace(output, position)) {
    --state->pending_count;
  }
  return state->pending_count == 0;
}

bool iree_tokenizer_utf8_feed(iree_tokenizer_utf8_state_t* state, uint8_t byte,
                              iree_mutable_string_view_t output,
                              iree_host_size_t* position) {
  if (state->pending_count) {
    const uint8_t lead = state->pending[0];
    const uint8_t length = state->width;
    // Unicode Table 3-7 restricts the second byte to exclude overlong
    // encodings (E0, F0), surrogates (ED) and values above U+10FFFF (F4).
    const bool continuation =
        length != 0 && (byte & 0xC0) == 0x80 &&
        (state->pending_count > 1 ||
         !((lead == 0xE0 && byte < 0xA0) || (lead == 0xED && byte > 0x9F) ||
           (lead == 0xF0 && byte < 0x90) || (lead == 0xF4 && byte > 0x8F)));
    if (continuation) {
      if (state->pending_count + 1 < length) {
        state->pending[state->pending_count++] = byte;
        return true;
      }
      if (output.size - *position < length) {
        return false;
      }
      // The complete character has a one- to three-byte prefix. Keep
      // these stores inline even when the prefix length varies.
      char* character = output.data + *position;
      character[0] = (char)lead;
      if (length >= 3) {
        character[1] = (char)state->pending[1];
      }
      if (length == 4) {
        character[2] = (char)state->pending[2];
      }
      character[length - 1] = (char)byte;
      *position += length;
      state->pending_count = 0;
      return true;
    }
    if (!iree_tokenizer_utf8_flush(state, output, position)) {
      return false;
    }
  }

  // The byte that interrupted a prefix starts its own character.
  if (byte < 0x80) {
    if (*position == output.size) {
      return false;
    }
    output.data[(*position)++] = (char)byte;
  } else if (byte < 0xC2 || byte > 0xF4) {
    return iree_tokenizer_utf8_replace(output, position);
  } else {
    state->pending[0] = byte;
    state->pending_count = 1;
    state->width = byte < 0xE0 ? 2 : byte < 0xF0 ? 3 : 4;
  }
  return true;
}
