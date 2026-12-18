// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Compare whole and streamed spans across BERT punctuation sets and dropped
// space runs. Input may split a scalar and output may fill between a gap and a
// delimiter.

#include "iree/base/api.h"
#include "iree/tokenizer/segmenter/character.h"
#include "iree/tokenizer/segmenter/delimiter_fuzz.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size < 2 || size > 16 * 1024) {
    return 0;
  }
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_CHECK_OK(iree_tokenizer_segmenter_bert_allocate(
      data[0] & 1 ? IREE_TOKENIZER_PUNCTUATION_16
                  : IREE_TOKENIZER_PUNCTUATION_8,
      iree_allocator_system(), &segmenter));
  const auto input =
      iree_make_string_view(reinterpret_cast<const char*>(data + 2), size - 2);
  iree::tokenizer::testing::FuzzDelimiter(segmenter, input, data[1],
                                          /*preserves_input=*/false);
  iree_tokenizer_segmenter_free(segmenter);
  return 0;
}
