// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_DECODER_STRIP_H_
#define IREE_TOKENIZER_DECODER_STRIP_H_

#include "iree/base/api.h"
#include "iree/tokenizer/decoder.h"

#ifdef __cplusplus
extern "C" {
#endif

// Maximum content length supported by Strip decoder.
// Common tokenizers use a single space. Eight bytes also cover multi-byte
// patterns.
#define IREE_TOKENIZER_DECODER_STRIP_MAX_CONTENT_LENGTH 8

// Allocates a Strip decoder for individual logical strings.
//
// Strips up to |start_count| occurrences of |content| at the beginning
// of each string. This includes a run of bytes from a preceding ByteFallback
// stage, even when that run spans multiple calls.
//
// |stop_count| > 0 returns UNIMPLEMENTED. Strip following Fuse uses the
// continuing text normalizer, which also supports suffix stripping.
//
// For example, content=" ", start=1, stop=0 strips one leading space.
iree_status_t iree_tokenizer_decoder_strip_allocate(
    iree_string_view_t content, iree_host_size_t start_count,
    iree_host_size_t stop_count, iree_allocator_t allocator,
    iree_tokenizer_decoder_t** out_decoder);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_DECODER_STRIP_H_
