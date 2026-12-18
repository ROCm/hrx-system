// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_REGEX_FLAGS_H_
#define IREE_TOKENIZER_REGEX_FLAGS_H_

#include "iree/base/api.h"

typedef enum iree_tokenizer_regex_compile_flag_bits_e {
  IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_NONE = 0,
  // Enable case-insensitive matching for the entire pattern.
  // This expands all ASCII letter transitions to include both cases.
  // Only affects ASCII letters (a-z, A-Z), not Unicode letters.
  IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_CASE_INSENSITIVE = 1 << 0,
  // Require Unicode word/digit classes and exact general subcategories.
  // Reject shorthand, property, and repetition forms that the native DFA
  // would approximate. Used for explicitly tagged external regexes.
  IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_STRICT = 1 << 1,
  // The source treats ^ and $ as line boundaries. Only absolute anchors
  // (\A and \z) are representable, so line anchors fail at compilation.
  IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_MULTILINE = 1 << 2,
} iree_tokenizer_regex_compile_flag_bits_t;
typedef uint32_t iree_tokenizer_regex_compile_flags_t;

#endif  // IREE_TOKENIZER_REGEX_FLAGS_H_
