// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_WORD_H_
#define IREE_TOKENIZER_WORD_H_

#include "iree/base/api.h"
#include "iree/base/internal/unicode.h"

#ifdef __cplusplus
extern "C" {
#endif

// Steps back one scalar in a nonempty prefix. As in forward decoding,
// each malformed byte is a replacement character.
static inline uint32_t iree_tokenizer_previous_scalar(const char* data,
                                                      iree_host_size_t* end) {
  iree_host_size_t start = --*end;
  uint8_t last = (uint8_t)data[start];
  if (last < 0x80) {
    return last;
  }
  while (start && *end - start < IREE_UNICODE_UTF8_MAX_BYTE_LENGTH - 1 &&
         ((uint8_t)data[start] & 0xC0) == 0x80) {
    --start;
  }
  uint32_t scalar;
  iree_host_size_t length = *end - start + 1;
  if (iree_unicode_utf8_decode_sequence((const uint8_t*)data + start, length,
                                        &scalar) != length) {
    return IREE_UNICODE_REPLACEMENT_CHAR;
  }
  *end = start;
  return scalar;
}

typedef enum iree_tokenizer_word_class_e {
  // Whitespace segmentation in both JSON schemas and 1.0 added tokens.
  IREE_TOKENIZER_WORD_UNICODE_16,
  // Word boundaries for added tokens in schema 2.0.
  IREE_TOKENIZER_WORD_ADDED_V2,
} iree_tokenizer_word_class_t;

bool iree_tokenizer_is_non_ascii_word(uint32_t codepoint,
                                      iree_tokenizer_word_class_t word_class);

// Whether a Unicode scalar belongs to the given word class.
static inline bool iree_tokenizer_is_word(
    uint32_t codepoint, iree_tokenizer_word_class_t word_class) {
  if (codepoint < 0x80) {
    return (codepoint >= 'a' && codepoint <= 'z') ||
           (codepoint >= 'A' && codepoint <= 'Z') ||
           (codepoint >= '0' && codepoint <= '9') || codepoint == '_';
  }
  return iree_tokenizer_is_non_ascii_word(codepoint, word_class);
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_WORD_H_
