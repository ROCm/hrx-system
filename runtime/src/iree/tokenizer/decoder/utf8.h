// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_DECODER_UTF8_H_
#define IREE_TOKENIZER_DECODER_UTF8_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Incremental UTF-8 decoding. Zero initialization selects one replacement
// per maximal subpart (ByteLevel). ByteFallback replaces each invalid byte.
// Both policies preserve complete characters and retry an interrupting byte
// after draining all replacements for the preceding prefix.
typedef struct iree_tokenizer_utf8_state_t {
  // All but the last byte of a UTF-8 character, in source order.
  uint8_t pending[3];
  // Prefix bytes retained or replacements still due. Zero means idle.
  uint8_t pending_count;
  // While pending, the character width or zero to drain replacements.
  uint8_t width;
  // True to replace each invalid byte. Fixed for the lifetime of a stream.
  bool replace_each_byte;
} iree_tokenizer_utf8_state_t;

// Appends complete characters at |*position|, advancing it for every byte
// written. False means retry |byte| with more space. Even then the call may
// have emitted replacements for the prefix interrupted by |byte|.
bool iree_tokenizer_utf8_feed(iree_tokenizer_utf8_state_t* state, uint8_t byte,
                              iree_mutable_string_view_t output,
                              iree_host_size_t* position);

// Ends a byte run. Insufficient space returns false with a complete output
// prefix and retains the balance for a retry. Flushing an empty state is
// a no-op.
bool iree_tokenizer_utf8_flush(iree_tokenizer_utf8_state_t* state,
                               iree_mutable_string_view_t output,
                               iree_host_size_t* position);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_DECODER_UTF8_H_
