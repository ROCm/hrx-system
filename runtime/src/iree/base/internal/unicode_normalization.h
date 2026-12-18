// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_BASE_INTERNAL_UNICODE_NORMALIZATION_H_
#define IREE_BASE_INTERNAL_UNICODE_NORMALIZATION_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Normalization forms from Unicode 17.0 (UAX #15). All four recursively
// decompose the input and stably order nonstarters by canonical combining
// class. The K forms include compatibility mappings such as ﬁ -> fi. The C
// forms then compose unblocked pairs such as e + combining acute -> é.
typedef enum iree_unicode_normalization_form_e {
  IREE_UNICODE_NFD,
  IREE_UNICODE_NFC,
  IREE_UNICODE_NFKD,
  IREE_UNICODE_NFKC,
} iree_unicode_normalization_form_t;

// Maximum number of scalars in one complete canonical (NFD) decomposition.
#define IREE_UNICODE_MAX_CANONICAL_DECOMPOSITION 4

// Fully decomposes one scalar, including algorithmic Hangul syllables.
// |out_scalars| must have space for IREE_UNICODE_MAX_CANONICAL_DECOMPOSITION
// scalars. Returns the number written, including one for an unchanged scalar.
iree_host_size_t iree_unicode_decompose(uint32_t scalar, uint32_t* out_scalars);

// Consecutive nonstarters may need to move ahead of all prior marks. This
// bound accommodates Stream-Safe Text (at most 30 such scalars after NFKD)
// as well as substantially longer sequences, without allocating or silently
// inserting a combining grapheme joiner.
#define IREE_UNICODE_MAX_NONSTARTERS 63

// Initialize to zero for a new UTF-8 stream. Never retains client buffers.
// The open sequence consists of an optional starter followed by ordered
// nonstarters. A closed sequence must drain before accepting more input.
typedef struct iree_unicode_normalization_state_t {
  // Zero if absent, otherwise the starter scalar plus one (U+0000 is valid).
  uint32_t starter;
  // Next immutable expansion entry for an accepted scalar, or zero.
  uint16_t expansion;
  // Number of valid entries in marks.
  uint8_t mark_count;
  // Next mark to emit after the starter has drained.
  uint8_t mark_position;
  // Bytes already written from the current scalar or Hangul syllable.
  uint8_t byte_position;
  // True if a closed sequence has only partially reached the output.
  bool draining;
  // Indices into the shared table in stable combining-class order.
  uint16_t marks[IREE_UNICODE_MAX_NONSTARTERS];
} iree_unicode_normalization_state_t;

static inline bool iree_unicode_normalization_has_pending(
    const iree_unicode_normalization_state_t* state) {
  return state->starter || state->mark_count || state->expansion;
}

// Accepts whole input scalars and writes up to |output.size| bytes. Input
// boundaries must not split valid UTF-8. A malformed byte becomes U+FFFD.
// Repeat with the unconsumed suffix and the same form. Set |final| on the
// last chunk or on a subsequent empty input and drain until nothing is
// pending. The drained state can then begin another stream.
// Returns RESOURCE_EXHAUSTED if the decomposed nonstarter run exceeds
// IREE_UNICODE_MAX_NONSTARTERS. Output exhaustion is ordinary backpressure.
iree_status_t iree_unicode_normalize(
    iree_unicode_normalization_state_t* state,
    iree_unicode_normalization_form_t form, iree_string_view_t input,
    iree_mutable_string_view_t output, bool final,
    iree_host_size_t* IREE_RESTRICT out_consumed,
    iree_host_size_t* IREE_RESTRICT out_written);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_BASE_INTERNAL_UNICODE_NORMALIZATION_H_
