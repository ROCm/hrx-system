// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/normalizer/unicode.h"

#include <string.h>

#include "iree/base/internal/unicode_normalization.h"

typedef struct iree_tokenizer_normalizer_unicode_t {
  // Shared normalizer interface.
  iree_tokenizer_normalizer_t base;
  // Decomposition and composition rules for every stream of this form.
  iree_unicode_normalization_form_t form;
} iree_tokenizer_normalizer_unicode_t;

typedef struct iree_tokenizer_normalizer_unicode_state_t {
  // Back-pointer to the shared normalizer.
  iree_tokenizer_normalizer_state_t base;
  // Open sequence and any partially emitted expansion.
  iree_unicode_normalization_state_t stream;
} iree_tokenizer_normalizer_unicode_state_t;

static void iree_tokenizer_normalizer_unicode_destroy(
    iree_tokenizer_normalizer_t* normalizer) {
  // All four descriptors have static storage duration.
}

static iree_status_t iree_tokenizer_normalizer_unicode_state_initialize(
    const iree_tokenizer_normalizer_t* normalizer, void* storage,
    iree_tokenizer_normalizer_state_t** out_state) {
  iree_tokenizer_normalizer_unicode_state_t* state =
      (iree_tokenizer_normalizer_unicode_state_t*)storage;
  memset(state, 0, sizeof(*state));
  state->base.normalizer = normalizer;
  *out_state = &state->base;
  return iree_ok_status();
}

static void iree_tokenizer_normalizer_unicode_state_deinitialize(
    iree_tokenizer_normalizer_state_t* state) {}

static iree_status_t iree_tokenizer_normalizer_unicode_state_process(
    iree_tokenizer_normalizer_state_t* base_state, iree_string_view_t input,
    iree_mutable_string_view_t output, iree_tokenizer_normalizer_flags_t flags,
    iree_host_size_t* IREE_RESTRICT out_consumed,
    iree_host_size_t* IREE_RESTRICT out_written) {
  iree_tokenizer_normalizer_unicode_state_t* state =
      (iree_tokenizer_normalizer_unicode_state_t*)base_state;
  const iree_tokenizer_normalizer_unicode_t* normalizer =
      (const iree_tokenizer_normalizer_unicode_t*)base_state->normalizer;
  return iree_unicode_normalize(&state->stream, normalizer->form, input, output,
                                /*final=*/false, out_consumed, out_written);
}

static iree_status_t iree_tokenizer_normalizer_unicode_state_finalize(
    iree_tokenizer_normalizer_state_t* base_state,
    iree_mutable_string_view_t output,
    iree_host_size_t* IREE_RESTRICT out_written) {
  iree_tokenizer_normalizer_unicode_state_t* state =
      (iree_tokenizer_normalizer_unicode_state_t*)base_state;
  const iree_tokenizer_normalizer_unicode_t* normalizer =
      (const iree_tokenizer_normalizer_unicode_t*)base_state->normalizer;
  iree_host_size_t consumed = 0;
  return iree_unicode_normalize(&state->stream, normalizer->form,
                                iree_string_view_empty(), output,
                                /*final=*/true, &consumed, out_written);
}

static bool iree_tokenizer_normalizer_unicode_state_has_pending(
    const iree_tokenizer_normalizer_state_t* base_state) {
  const iree_tokenizer_normalizer_unicode_state_t* state =
      (const iree_tokenizer_normalizer_unicode_state_t*)base_state;
  return iree_unicode_normalization_has_pending(&state->stream);
}

static const iree_tokenizer_normalizer_vtable_t
    iree_tokenizer_normalizer_unicode_vtable = {
        .destroy = iree_tokenizer_normalizer_unicode_destroy,
        .state_initialize = iree_tokenizer_normalizer_unicode_state_initialize,
        .state_deinitialize =
            iree_tokenizer_normalizer_unicode_state_deinitialize,
        .state_process = iree_tokenizer_normalizer_unicode_state_process,
        .state_finalize = iree_tokenizer_normalizer_unicode_state_finalize,
        .state_has_pending =
            iree_tokenizer_normalizer_unicode_state_has_pending,
};

#define IREE_TOKENIZER_UNICODE_NORMALIZER(form)         \
  {{&iree_tokenizer_normalizer_unicode_vtable,          \
    sizeof(iree_tokenizer_normalizer_unicode_state_t)}, \
   form}

iree_tokenizer_normalizer_t* iree_tokenizer_normalizer_nfd(void) {
  static iree_tokenizer_normalizer_unicode_t normalizer =
      IREE_TOKENIZER_UNICODE_NORMALIZER(IREE_UNICODE_NFD);
  return &normalizer.base;
}

iree_tokenizer_normalizer_t* iree_tokenizer_normalizer_nfc(void) {
  static iree_tokenizer_normalizer_unicode_t normalizer =
      IREE_TOKENIZER_UNICODE_NORMALIZER(IREE_UNICODE_NFC);
  return &normalizer.base;
}

iree_tokenizer_normalizer_t* iree_tokenizer_normalizer_nfkd(void) {
  static iree_tokenizer_normalizer_unicode_t normalizer =
      IREE_TOKENIZER_UNICODE_NORMALIZER(IREE_UNICODE_NFKD);
  return &normalizer.base;
}

iree_tokenizer_normalizer_t* iree_tokenizer_normalizer_nfkc(void) {
  static iree_tokenizer_normalizer_unicode_t normalizer =
      IREE_TOKENIZER_UNICODE_NORMALIZER(IREE_UNICODE_NFKC);
  return &normalizer.base;
}
