// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Segmenters with single Unicode scalars as delimiters. A feed may end
// inside a scalar or a run. Both resume against the unconsumed input.

#ifndef IREE_TOKENIZER_SEGMENTER_CHARACTER_H_
#define IREE_TOKENIZER_SEGMENTER_CHARACTER_H_

#include "iree/base/api.h"
#include "iree/tokenizer/regex/exec.h"
#include "iree/tokenizer/segmenter.h"

#ifdef __cplusplus
extern "C" {
#endif

// ASCII punctuation (including symbols such as '+') and General_Category P
// at the indicated Unicode version. Sets differ on both additions and
// reclassifications, e.g. U+166D changed from punctuation to a symbol.
typedef enum iree_tokenizer_punctuation_set_e {
  IREE_TOKENIZER_PUNCTUATION_8 = 1u << 0,
  IREE_TOKENIZER_PUNCTUATION_16 = 1u << 1,
} iree_tokenizer_punctuation_set_t;

// General_Category N includes decimal digits, letter numbers and other
// numbers. Unicode 18 adds archaic cuneiform numerals.
typedef enum iree_tokenizer_number_set_e {
  IREE_TOKENIZER_NUMBER_17 = 1u << 2,
  IREE_TOKENIZER_NUMBER_18 = 1u << 3,
} iree_tokenizer_number_set_t;

// Drops Unicode whitespace and isolates each punctuation character.
// BertNormalizer handles CJK isolation by surrounding ideographs with
// spaces before this stage when handle_chinese_chars is enabled.
//
//   "Hello, world!" -> ["Hello", ",", "world", "!"]
//   "don't"         -> ["don", "'", "t"]
iree_status_t iree_tokenizer_segmenter_bert_allocate(
    iree_tokenizer_punctuation_set_t punctuation, iree_allocator_t allocator,
    iree_tokenizer_segmenter_t** out_segmenter);

// Splits at punctuation according to |behavior|. Whitespace stays in the
// surrounding text.
//
//   ISOLATED (default)     "Hey friend!" -> ["Hey friend", "!"]
//   REMOVED                "Hey friend!" -> ["Hey friend"]
//   MERGED_WITH_PREVIOUS   "a.b"         -> ["a.", "b"]
//   MERGED_WITH_NEXT       "a.b"         -> ["a", ".b"]
//   CONTIGUOUS             "a...b"       -> ["a", "...", "b"]
iree_status_t iree_tokenizer_segmenter_punctuation_allocate(
    iree_tokenizer_punctuation_set_t punctuation,
    iree_tokenizer_regex_split_behavior_t behavior, iree_allocator_t allocator,
    iree_tokenizer_segmenter_t** out_segmenter);

// Splits text into runs of numbers and non-numbers, retaining all input.
// With |individual_digits| each numeric scalar forms its own segment.
//
//   individual_digits=false   "abc123def" -> ["abc", "123", "def"]
//   individual_digits=true    "abc123def" -> ["abc", "1", "2", "3", "def"]
iree_status_t iree_tokenizer_segmenter_digits_allocate(
    iree_tokenizer_number_set_t numbers, bool individual_digits,
    iree_allocator_t allocator, iree_tokenizer_segmenter_t** out_segmenter);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_SEGMENTER_CHARACTER_H_
