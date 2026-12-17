// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_DECODER_BYTE_FALLBACK_H_
#define IREE_TOKENIZER_DECODER_BYTE_FALLBACK_H_

#include "iree/base/api.h"
#include "iree/tokenizer/decoder.h"
#include "iree/tokenizer/normalizer.h"

#ifdef __cplusplus
extern "C" {
#endif

// Parses a token matching `<0xHH>`. The two-character hexadecimal field
// accepts either case of digit and an optional leading plus.
// Returns true if the token matches, with the byte value in |out_byte|.
bool iree_tokenizer_decoder_byte_fallback_parse_byte_token(
    iree_string_view_t token, uint8_t* out_byte);

// Allocates a ByteFallback decoder for byte-level tokenizers.
//
// Transforms tokens matching the pattern `<0xHH>` (where HH is a hex byte)
// back into raw bytes, validating UTF-8 sequences. Non-matching tokens pass
// through unchanged.
//
// Example token sequence: ["Hello", "<0xC3>", "<0xA9>", "!"]
//   -> "Helloé!" (where é is U+00E9, UTF-8 encoded as C3 A9)
//
// Each malformed byte emits U+FFFD, including unfinished bytes at the end
// of a run. A later error leaves earlier complete characters intact.
iree_status_t iree_tokenizer_decoder_byte_fallback_allocate(
    iree_allocator_t allocator, iree_tokenizer_decoder_t** out_decoder);

// Allocates the same transformation for a single joined logical string.
// Only an entire string equal to <0xHH> is decoded. A six-byte prefix remains
// retained until EOF or a following byte proves that the string is literal.
iree_status_t iree_tokenizer_decoder_byte_fallback_allocate_text_transform(
    iree_allocator_t allocator, iree_tokenizer_normalizer_t** out_transform);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_DECODER_BYTE_FALLBACK_H_
