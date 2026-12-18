// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Compare complete and streamed spans for both whitespace policies. The
// schedule can split UTF-8 scalars, exhaust output at a word boundary, or
// leave an arbitrary suffix to the finalizer.

#include "iree/base/api.h"
#include "iree/tokenizer/segmenter/delimiter_fuzz.h"
#include "iree/tokenizer/segmenter/whitespace.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size < 2 || size > 16 * 1024) {
    return 0;
  }
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_CHECK_OK(iree_tokenizer_segmenter_whitespace_allocate(
      /*split_words=*/(data[0] & 1) != 0, iree_allocator_system(), &segmenter));
  const auto input =
      iree_make_string_view(reinterpret_cast<const char*>(data + 2), size - 2);
  iree::tokenizer::testing::FuzzDelimiter(segmenter, input, data[1],
                                          /*preserves_input=*/false);
  iree_tokenizer_segmenter_free(segmenter);
  return 0;
}
