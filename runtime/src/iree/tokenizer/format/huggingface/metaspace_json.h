// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_FORMAT_HUGGINGFACE_METASPACE_JSON_H_
#define IREE_TOKENIZER_FORMAT_HUGGINGFACE_METASPACE_JSON_H_

#include "iree/base/api.h"
#include "iree/tokenizer/format/huggingface/reader.h"
#include "iree/tokenizer/piece.h"

#ifdef __cplusplus
extern "C" {
#endif

// Configuration shared by the Metaspace pre-tokenizer and decoder.
typedef struct iree_tokenizer_huggingface_metaspace_t {
  // Unicode scalar substituted for a space during encoding.
  uint32_t replacement;
  // Which ordinary pieces request a leading marker.
  iree_tokenizer_prepend_scheme_t prepend;
  // Whether to split encoded text at marker boundaries.
  bool split;
} iree_tokenizer_huggingface_metaspace_t;

// Parses the independent schema 2.0 piece normalizer.
iree_status_t iree_tokenizer_huggingface_parse_piece_normalizer(
    iree_string_view_t component,
    iree_tokenizer_piece_normalizer_t* out_options);

// Parses a Metaspace component in either role, including legacy prefix options.
iree_status_t iree_tokenizer_huggingface_parse_metaspace(
    iree_tokenizer_huggingface_version_t version, iree_string_view_t component,
    iree_tokenizer_huggingface_metaspace_t* out_options);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_FORMAT_HUGGINGFACE_METASPACE_JSON_H_
