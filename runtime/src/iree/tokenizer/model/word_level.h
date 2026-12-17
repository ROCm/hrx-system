// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_MODEL_WORD_LEVEL_H_
#define IREE_TOKENIZER_MODEL_WORD_LEVEL_H_

#include "iree/tokenizer/model.h"
#include "iree/tokenizer/vocab/vocab.h"

#ifdef __cplusplus
extern "C" {
#endif

// Creates a WordLevel model borrowing |vocab|, which must outlive it. Each
// complete segment selects one model token or the model's configured unknown.
// With |byte_level_input|, segment bytes use the GPT-2 alphabet for lookup.
iree_status_t iree_tokenizer_word_level_model_allocate(
    const iree_tokenizer_vocab_t* vocab, bool byte_level_input,
    iree_allocator_t allocator, iree_tokenizer_model_t** out_model);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_MODEL_WORD_LEVEL_H_
