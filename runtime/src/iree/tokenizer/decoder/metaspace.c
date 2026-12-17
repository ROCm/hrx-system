// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/decoder/metaspace.h"

#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/decoder/replace.h"

iree_status_t iree_tokenizer_decoder_metaspace_allocate(
    uint32_t replacement_codepoint,
    iree_tokenizer_decoder_metaspace_prepend_scheme_t prepend_scheme,
    iree_allocator_t allocator, iree_tokenizer_decoder_t** out_decoder) {
  IREE_ASSERT_ARGUMENT(out_decoder);
  *out_decoder = NULL;
  if ((unsigned)prepend_scheme >
      IREE_TOKENIZER_DECODER_METASPACE_PREPEND_FIRST) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid Metaspace prepend scheme");
  }
  char marker[4];
  int length = iree_unicode_utf8_encode(replacement_codepoint, marker);
  if (length <= 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid replacement codepoint");
  }
  // Metaspace is a literal substitution with two possible first forms.
  // The prepend schemes delete every marker from the first logical string.
  return iree_tokenizer_decoder_replace_allocate_positional(
      iree_make_string_view(marker, (iree_host_size_t)length), IREE_SV(" "),
      prepend_scheme != IREE_TOKENIZER_DECODER_METASPACE_PREPEND_NEVER,
      allocator, out_decoder);
}
