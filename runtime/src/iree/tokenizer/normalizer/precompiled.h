// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_NORMALIZER_PRECOMPILED_H_
#define IREE_TOKENIZER_NORMALIZER_PRECOMPILED_H_

#include "iree/base/api.h"
#include "iree/tokenizer/normalizer.h"

#ifdef __cplusplus
extern "C" {
#endif

// Allocates a Precompiled (SentencePiece) normalizer from binary charsmap data.
//
// The precompiled normalizer uses a double-array trie for fast prefix matching
// of Unicode sequences to replacement strings. SentencePiece supplies the
// substitutions (typically derived from NFKC), and the consumer determines
// which input sequences are eligible.
//
// Hugging Face Precompiled looks up a whole extended grapheme when its UTF-8
// length is less than six bytes. The first matching trie prefix replaces the
// entire grapheme. A miss or a longer grapheme causes independent lookups of
// each scalar, preserving unmapped scalars. No key crosses a grapheme boundary.
//
// BINARY FORMAT (precompiled_charsmap after base64 decoding):
//   [4 bytes: trie_size (little-endian uint32, size in bytes)]
//   [trie_size bytes: double-array trie units (uint32[])]
//   [remaining bytes: NUL-terminated replacement string pool]
//
// The normalizer owns a copy of the data. Streaming retains at most five
// bytes of input, the grapheme context, and a view into unwritten output.
// Grapheme and replacement lengths do not determine the state size.
//
// Parameters:
//   charsmap: Raw binary blob (after base64 decoding from JSON).
//   allocator: Allocator for the normalizer and its internal data.
//   out_normalizer: Receives the allocated normalizer on success.
//
// Returns IREE_STATUS_INVALID_ARGUMENT if the format is invalid.
iree_status_t iree_tokenizer_precompiled_normalizer_allocate(
    iree_const_byte_span_t charsmap, iree_allocator_t allocator,
    iree_tokenizer_normalizer_t** out_normalizer);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_NORMALIZER_PRECOMPILED_H_
