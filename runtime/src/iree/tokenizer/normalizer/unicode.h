// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_NORMALIZER_UNICODE_H_
#define IREE_TOKENIZER_NORMALIZER_UNICODE_H_

#include "iree/tokenizer/normalizer.h"

#ifdef __cplusplus
extern "C" {
#endif

// Unicode 17.0 normalization forms (UAX #15). Each returns an immutable
// shared normalizer. Free or transfer it to a builder or sequence as usual.
// All stream state lives in caller storage. A run of more than 63 nonstarters
// after decomposition returns IREE_STATUS_RESOURCE_EXHAUSTED.

// Canonical decomposition and ordering (é -> e + combining acute).
iree_tokenizer_normalizer_t* iree_tokenizer_normalizer_nfd(void);

// Canonical decomposition, ordering, and recomposition (e + acute -> é).
iree_tokenizer_normalizer_t* iree_tokenizer_normalizer_nfc(void);

// Compatibility decomposition and ordering (ﬁ -> fi, é -> e + acute).
iree_tokenizer_normalizer_t* iree_tokenizer_normalizer_nfkd(void);

// Compatibility decomposition and ordering, then canonical recomposition
// (fullwidth Ａ + combining ring -> Å).
iree_tokenizer_normalizer_t* iree_tokenizer_normalizer_nfkc(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_NORMALIZER_UNICODE_H_
