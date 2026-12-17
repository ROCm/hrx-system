// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_DECODER_BYTE_LEVEL_H_
#define IREE_TOKENIZER_DECODER_BYTE_LEVEL_H_

#include "iree/base/api.h"
#include "iree/tokenizer/decoder.h"
#include "iree/tokenizer/normalizer.h"

#ifdef __cplusplus
extern "C" {
#endif

// Allocates a ByteLevel decoder that reverses GPT-2's byte-to-unicode mapping.
//
// GPT-2/RoBERTa tokenizers encode arbitrary bytes as Unicode codepoints:
// - Shifted range (0x100-0x143): Control chars, space, DEL, C1, NBSP, soft
// hyphen
// - Identity range (0x21-0x7E, 0xA1-0xAC, 0xAE-0xFF): Map to themselves
//
// If every codepoint belongs to the alphabet, the token contributes the
// mapped bytes. Otherwise it contributes its original UTF-8 spelling in
// full, including any characters that also belong to the alphabet. The
// concatenated stream replaces each maximal malformed UTF-8 subpart once.
//
// Reverse mapping shrinks valid mapped text. Invalid raw bytes may expand to
// three-byte replacements. Short writes stop at character boundaries.
iree_status_t iree_tokenizer_decoder_byte_level_allocate(
    iree_allocator_t allocator, iree_tokenizer_decoder_t** out_decoder);

// Allocates the scalar mapping over a continuing stream after fusion. Input
// chunks end at scalar boundaries and have no token boundaries. Unmapped
// scalars pass through and mapped bytes accumulate across calls.
iree_status_t iree_tokenizer_decoder_byte_level_allocate_text_transform(
    iree_allocator_t allocator, iree_tokenizer_normalizer_t** out_transform);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_DECODER_BYTE_LEVEL_H_
