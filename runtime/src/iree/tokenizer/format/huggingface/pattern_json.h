// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_FORMAT_HUGGINGFACE_PATTERN_JSON_H_
#define IREE_TOKENIZER_FORMAT_HUGGINGFACE_PATTERN_JSON_H_

#include "iree/base/api.h"
#include "iree/tokenizer/format/huggingface/reader.h"
#include "iree/tokenizer/regex/flags.h"

#ifdef __cplusplus
extern "C" {
#endif

// Common representation of Split and Replace patterns in tokenizer.json.
typedef struct iree_tokenizer_huggingface_pattern_t {
  // Nonempty JSON string content borrowed from the component configuration.
  iree_string_view_t escaped;
  // True for the Regex alternative and false for the literal String.
  bool is_regex;
  // Native compile policy selected by the explicit 2.0 syntax tag.
  iree_tokenizer_regex_compile_flags_t flags;
} iree_tokenizer_huggingface_pattern_t;

// Reads the required pattern member and validates its single alternative.
// The consumer unescapes it into storage sized for the selected operation.
iree_status_t iree_tokenizer_huggingface_lookup_pattern(
    iree_tokenizer_huggingface_version_t version, iree_string_view_t component,
    iree_tokenizer_huggingface_pattern_t* out_pattern);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_FORMAT_HUGGINGFACE_PATTERN_JSON_H_
