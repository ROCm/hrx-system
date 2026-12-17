// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_BASE_INTERNAL_UNICODE_GRAPHEME_H_
#define IREE_BASE_INTERNAL_UNICODE_GRAPHEME_H_

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Forward traversal of Unicode 17.0 extended grapheme clusters (UAX #29).
// Initialize to zero at the start of each independent text stream.
typedef struct iree_unicode_grapheme_state_t {
  // Class of the suffix relevant to the next boundary, including context
  // such as an unpaired regional indicator or a linked Indic consonant.
  uint8_t suffix;
} iree_unicode_grapheme_state_t;

// Consumes one Unicode scalar value and returns true if it starts a cluster.
// The first scalar always starts a cluster. The end of text always ends one.
bool iree_unicode_grapheme_advance(iree_unicode_grapheme_state_t* state,
                                   uint32_t codepoint);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_BASE_INTERNAL_UNICODE_GRAPHEME_H_
