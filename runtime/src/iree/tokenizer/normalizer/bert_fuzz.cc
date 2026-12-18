// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/api.h"
#include "iree/tokenizer/normalizer.h"
#include "iree/tokenizer/normalizer/bert.h"
#include "iree/tokenizer/normalizer/normalizer_fuzz_util.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (!size) {
    return 0;
  }
  // Four policy bits cover all BERT configurations. Only accent stripping
  // can exhaust storage, when an inversion crosses already emitted marks.
  auto flags = data[0] & IREE_TOKENIZER_BERT_NORMALIZER_FLAG_DEFAULT;
  iree_tokenizer_normalizer_t* normalizer = nullptr;
  IREE_CHECK_OK(iree_tokenizer_normalizer_bert_allocate(
      flags, iree_allocator_system(), &normalizer));
  iree_string_view_t input = {reinterpret_cast<const char*>(data + 1),
                              size - 1};
  iree::tokenizer::testing::CheckStreaming(
      normalizer, input, 1u + (data[0] >> 6), 1u + ((data[0] >> 4) & 3),
      (flags & IREE_TOKENIZER_BERT_NORMALIZER_FLAG_STRIP_ACCENTS) != 0);
  iree_tokenizer_normalizer_free(normalizer);
  return 0;
}
