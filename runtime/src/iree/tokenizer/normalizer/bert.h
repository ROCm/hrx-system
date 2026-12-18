// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_NORMALIZER_BERT_H_
#define IREE_TOKENIZER_NORMALIZER_BERT_H_

#include "iree/base/api.h"
#include "iree/tokenizer/normalizer.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// BERT Normalizer Configuration
//===----------------------------------------------------------------------===//

// Configuration flags for the BERT normalizer.
// These match HuggingFace's BertNormalizer parameters.
typedef uint32_t iree_tokenizer_bert_normalizer_flags_t;

enum iree_tokenizer_bert_normalizer_flag_bits_e {
  IREE_TOKENIZER_BERT_NORMALIZER_FLAG_NONE = 0,

  // clean_text: Remove control characters and normalize whitespace.
  //   - Filters U+FFFD and Unicode 8.0 control, format and private-use
  //     characters, including NUL but excluding tab, LF and CR.
  //   - Preserves unassigned codepoints.
  //   - Maps remaining whitespace to ASCII space.
  IREE_TOKENIZER_BERT_NORMALIZER_FLAG_CLEAN_TEXT = 1u << 0,

  // handle_chinese_chars: Add spaces around CJK ideographs.
  //   - Inserts space before AND after each CJK character
  //   - Follows BertNormalizer's CJK ranges, including Extension E from
  //     U+2B920 onward
  //   - Does not affect Japanese hiragana/katakana or Korean hangul
  IREE_TOKENIZER_BERT_NORMALIZER_FLAG_HANDLE_CHINESE_CHARS = 1u << 1,

  // strip_accents: Remove combining marks after NFD decomposition.
  //   - Decomposes and orders the cleaned stream using Unicode 17.0.
  //   - Removes only Unicode 8.0 Mn (Nonspacing Mark) characters.
  //     Standalone StripAccents filters all three mark categories.
  IREE_TOKENIZER_BERT_NORMALIZER_FLAG_STRIP_ACCENTS = 1u << 2,

  // lowercase: Convert text to lowercase.
  //   - Uses Unicode lowercase mappings, including expansions such as
  //     U+0130 to i followed by a combining dot when accents are retained.
  IREE_TOKENIZER_BERT_NORMALIZER_FLAG_LOWERCASE = 1u << 3,
};

// Default BERT normalizer flags matching HuggingFace's
// BertNormalizer::default(). Note: HuggingFace's default has strip_accents=None
// (defaults to lowercase value), so with lowercase=true, strip_accents is also
// true.
#define IREE_TOKENIZER_BERT_NORMALIZER_FLAG_DEFAULT           \
  (IREE_TOKENIZER_BERT_NORMALIZER_FLAG_CLEAN_TEXT |           \
   IREE_TOKENIZER_BERT_NORMALIZER_FLAG_HANDLE_CHINESE_CHARS | \
   IREE_TOKENIZER_BERT_NORMALIZER_FLAG_STRIP_ACCENTS |        \
   IREE_TOKENIZER_BERT_NORMALIZER_FLAG_LOWERCASE)

//===----------------------------------------------------------------------===//
// BERT Normalizer
//===----------------------------------------------------------------------===//

// Allocates a BERT normalizer with the specified configuration flags.
//
// The BERT normalizer combines multiple transformations in a single pass.
// As in Hugging Face's BertNormalizer, the order is clean_text →
// handle_chinese_chars → strip_accents → lowercase.
//
// Example usage:
//   // Standard BERT (cased model, no lowercasing or accent stripping):
//   flags = IREE_TOKENIZER_BERT_NORMALIZER_FLAG_CLEAN_TEXT |
//           IREE_TOKENIZER_BERT_NORMALIZER_FLAG_HANDLE_CHINESE_CHARS;
//
//   // Standard BERT (uncased model, with lowercasing and accent stripping):
//   flags = IREE_TOKENIZER_BERT_NORMALIZER_FLAG_DEFAULT;
//
// Output expansion: The BERT normalizer can expand output due to:
//   - CJK spacing: each CJK char becomes " X " (adds 2 bytes per char)
//   - NFD decomposition: precomposed chars expand to base + marks
//   - Lowercase expansion: İ → i + combining dot above (rare)
//
// State holds partial UTF-8 output. With strip_accents, it also keeps 30
// surviving nonstarters available for reordering. Already ordered runs and
// discarded accents have no length limit. An inversion past marks already
// delivered to the caller returns RESOURCE_EXHAUSTED.
iree_status_t iree_tokenizer_normalizer_bert_allocate(
    iree_tokenizer_bert_normalizer_flags_t flags, iree_allocator_t allocator,
    iree_tokenizer_normalizer_t** out_normalizer);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_NORMALIZER_BERT_H_
