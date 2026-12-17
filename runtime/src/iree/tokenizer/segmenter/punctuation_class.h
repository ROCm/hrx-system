// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_SEGMENTER_PUNCTUATION_CLASS_H_
#define IREE_TOKENIZER_SEGMENTER_PUNCTUATION_CLASS_H_

#include "iree/base/internal/unicode.h"

#ifdef __cplusplus
extern "C" {
#endif

// Searches Unicode 8.0 category P outside the fast paths below.
bool iree_tokenizer_lookup_punctuation(uint32_t codepoint);

// BertPreTokenizer and Punctuation both use Rust's ASCII punctuation
// (including symbols like '+') and unicode_categories 0.1.1. For example,
// U+2E4E is punctuation in current Unicode but was unassigned in Unicode 8.0.
static inline bool iree_tokenizer_is_punctuation(uint32_t codepoint) {
  if (codepoint < 0x80) {
    return (codepoint >= '!' && codepoint <= '/') ||
           (codepoint >= ':' && codepoint <= '@') ||
           (codepoint >= '[' && codepoint <= '`') ||
           (codepoint >= '{' && codepoint <= '~');
  }
  if (codepoint <= 0xFF) {
    return iree_unicode_is_punctuation(codepoint);
  }
  // Extended Latin and supplementary ideographs are outside the remaining runs.
  if (codepoint < 0x037E || codepoint > 0x1DA8B) {
    return false;
  }
  // The range covering kana and the basic CJK ideographs has two delimiters.
  if (codepoint >= 0x3040 && codepoint <= 0x9FFF) {
    return codepoint == 0x30A0 || codepoint == 0x30FB;
  }
  return iree_tokenizer_lookup_punctuation(codepoint);
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_SEGMENTER_PUNCTUATION_CLASS_H_
