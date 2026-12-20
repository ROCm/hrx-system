// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_RAW_INPUT_H_
#define IREE_TOKENIZER_RAW_INPUT_H_

#include <string.h>

#include "iree/base/api.h"
#include "iree/base/internal/unicode.h"

// A split spelling can be replayed from the tokenizer. Its right neighbor
// can end mid-scalar and is the only part that cannot be borrowed.
typedef struct iree_tokenizer_raw_prefix_t {
  // Immutable spelling, or a suffix left over when a shorter entry won.
  const char* spelling;
  // Bytes to replay from spelling.
  uint8_t spelling_length;
  // Number of valid bytes in tail.
  uint8_t tail_length;
  // Partial UTF-8 scalar immediately following the borrowed bytes.
  char tail[IREE_UNICODE_UTF8_MAX_BYTE_LENGTH - 1];
} iree_tokenizer_raw_prefix_t;

static inline iree_host_size_t iree_tokenizer_raw_prefix_size(
    const iree_tokenizer_raw_prefix_t* prefix) {
  return prefix->spelling_length + prefix->tail_length;
}

// Enough room to resolve any spelling and its right neighbor.
#define IREE_TOKENIZER_RAW_LOOKAHEAD \
  (UINT8_MAX + IREE_UNICODE_UTF8_MAX_BYTE_LENGTH)

// Most feeds borrow the caller's entire input. Join a split spelling with
// just enough new input to decide it or to recover its bytes as ordinary text.
static inline iree_string_view_t iree_tokenizer_raw_input(
    const iree_tokenizer_raw_prefix_t* prefix, iree_string_view_t chunk,
    char joined[IREE_TOKENIZER_RAW_LOOKAHEAD]) {
  iree_host_size_t retained = iree_tokenizer_raw_prefix_size(prefix);
  if (!retained) {
    return chunk;
  }
  if (prefix->spelling_length) {
    memcpy(joined, prefix->spelling, prefix->spelling_length);
  }
  memcpy(joined + prefix->spelling_length, prefix->tail, prefix->tail_length);
  iree_host_size_t appended =
      iree_min(chunk.size, IREE_TOKENIZER_RAW_LOOKAHEAD - retained);
  if (appended) {
    memcpy(joined + retained, chunk.data, appended);
  }
  return iree_make_string_view(joined, retained + appended);
}

// Consume in logical order, leaving any remainder eligible for another match.
static inline void iree_tokenizer_raw_input_consume(
    iree_tokenizer_raw_prefix_t* prefix, iree_string_view_t* chunk,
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

#endif  // IREE_TOKENIZER_RAW_INPUT_H_
