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

// Incremental lossy UTF-8 decoding with one replacement per maximal subpart.
// Every retained byte belongs to a valid, incomplete prefix. A byte that
// interrupts the prefix starts a new sequence. Zero initialization starts
// an empty stream.
typedef struct iree_tokenizer_utf8_state_t {
  // All but the last byte of a UTF-8 character, in source order.
  uint8_t pending[3];
  // Number of retained bytes, zero when no sequence is incomplete.
  uint8_t pending_count;
} iree_tokenizer_utf8_state_t;

// Appends complete characters at |*position|, advancing it for every byte
// written. False means retry |byte| with more space. Even then the call may
// have written a replacement for a prefix interrupted by |byte|.
bool iree_tokenizer_utf8_feed(iree_tokenizer_utf8_state_t* state, uint8_t byte,
                              iree_mutable_string_view_t output,
                              iree_host_size_t* position);

// Ends the byte stream, replacing any incomplete prefix once. Insufficient
// output credit returns false without discarding the prefix. Repeated
// successful flushes produce no output until another byte is accepted.
bool iree_tokenizer_utf8_flush(iree_tokenizer_utf8_state_t* state,
                               iree_mutable_string_view_t output,
                               iree_host_size_t* position);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_DECODER_UTF8_H_
