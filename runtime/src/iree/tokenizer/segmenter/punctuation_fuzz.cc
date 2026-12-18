// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Exercise all delimiter policies on arbitrary byte boundaries, including
// inside UTF-8 punctuation and between a delimiter and its preceding gap.

#include "iree/base/api.h"
#include "iree/tokenizer/segmenter/character.h"
#include "iree/tokenizer/segmenter/delimiter_fuzz.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size < 2 || size > 16 * 1024) {
    return 0;
  }
  const auto behavior = static_cast<iree_tokenizer_regex_split_behavior_t>(
      data[0] % (IREE_TOKENIZER_UTIL_REGEX_SPLIT_CONTIGUOUS + 1));
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_CHECK_OK(iree_tokenizer_segmenter_punctuation_allocate(
      (data[0] & 0x80) ? IREE_TOKENIZER_PUNCTUATION_16
                       : IREE_TOKENIZER_PUNCTUATION_8,
      behavior, iree_allocator_system(), &segmenter));
  const auto input =
      iree_make_string_view(reinterpret_cast<const char*>(data + 2), size - 2);
  iree::tokenizer::testing::FuzzDelimiter(
      segmenter, input, data[1],
      behavior != IREE_TOKENIZER_UTIL_REGEX_SPLIT_REMOVED);
  iree_tokenizer_segmenter_free(segmenter);
  return 0;
}
