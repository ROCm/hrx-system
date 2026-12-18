// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_PIECE_H_
#define IREE_TOKENIZER_PIECE_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Piece normalization rewrites the ordinary text between added tokens. It
// runs after raw and normalized token matching and before segmentation.
typedef uint8_t iree_tokenizer_prepend_scheme_t;
enum iree_tokenizer_prepend_scheme_e {
  IREE_TOKENIZER_PREPEND_NEVER = 0,
  IREE_TOKENIZER_PREPEND_FIRST,
  IREE_TOKENIZER_PREPEND_ALWAYS,
};

typedef uint8_t iree_tokenizer_whitespace_match_t;
enum iree_tokenizer_whitespace_match_e {
  IREE_TOKENIZER_WHITESPACE_NONE = 0,
  IREE_TOKENIZER_WHITESPACE_ONLY_SPACE,
  IREE_TOKENIZER_WHITESPACE_ANY_UNICODE,
  // Each Unicode whitespace-delimited word is itself a separate piece.
  IREE_TOKENIZER_WHITESPACE_SPLIT,
};

// Zero initialization disables piece normalization.
typedef struct iree_tokenizer_piece_normalizer_t {
  // Unicode scalar used to mark spaces or word starts.
  uint32_t replacement;
  // Whether to prefix every piece, only the piece opening the sequence, or
  // none.
  iree_tokenizer_prepend_scheme_t prepend;
  // Replace each ASCII space or delimit words on runs of Unicode whitespace.
  iree_tokenizer_whitespace_match_t whitespace;
} iree_tokenizer_piece_normalizer_t;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_PIECE_H_
