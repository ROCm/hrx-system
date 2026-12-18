// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Whitespace segmenter for pre-tokenization.
//
// WhitespaceSplit drops Unicode whitespace and emits non-whitespace runs.
// Whitespace additionally separates runs of word characters and symbols.
// For example, "a_!? b" becomes ["a_!?", "b"] under WhitespaceSplit and
// ["a_", "!?", "b"] under Whitespace.
//
// The caller retains an incomplete segment until a boundary or finalize.
// The scanner remembers the end of the complete scalars already examined,
// so a long word arriving in small chunks is scanned only once.

#ifndef IREE_TOKENIZER_SEGMENTER_WHITESPACE_H_
#define IREE_TOKENIZER_SEGMENTER_WHITESPACE_H_

#include "iree/base/api.h"
#include "iree/tokenizer/segmenter.h"

#ifdef __cplusplus
extern "C" {
#endif

// Allocates a Unicode whitespace segmenter. Set |split_words| to cut at
// word/symbol transitions as well.
iree_status_t iree_tokenizer_segmenter_whitespace_allocate(
    bool split_words, iree_allocator_t allocator,
    iree_tokenizer_segmenter_t** out_segmenter);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_SEGMENTER_WHITESPACE_H_
