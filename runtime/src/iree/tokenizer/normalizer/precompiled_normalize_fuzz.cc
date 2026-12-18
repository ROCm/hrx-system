// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Compare Precompiled normalization with and without backpressure. Chunks
// end on scalar boundaries, including one-byte recovery for malformed UTF-8.

#include "iree/base/api.h"
#include "iree/tokenizer/normalizer/normalizer_fuzz_util.h"
#include "iree/tokenizer/normalizer/precompiled.h"
#include "iree/tokenizer/normalizer/precompiled_test_util.h"

static iree_tokenizer_normalizer_t* g_normalizer;

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  auto data = iree::tokenizer::testing::MakeCharsmap({
      {"\r\n", "\n"},
      {"o\u0301", "ó"},
      {"ｏ", "o"},
      {"ｏ\u0301", "ó"},
      {"𝖔", "o"},
      {"𝖔\u0301", "ó"},
      {"\u0300", ""},
      {"\u0301", "acute"},
      {"ﬁ", "fi"},
      {"ﬂ", "fl"},
      {"\uFFFD", "?"},
      {"\u0600a", "1"},
  });
  IREE_CHECK_OK(iree_tokenizer_precompiled_normalizer_allocate(
      {data.data(), data.size()}, iree_allocator_system(), &g_normalizer));
  return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (!size) {
    return 0;
  }
  iree_string_view_t input = {reinterpret_cast<const char*>(data + 1),
                              size - 1};
  iree::tokenizer::testing::CheckStreaming(
      g_normalizer, input, 1u + (data[0] >> 3), 1u + (data[0] & 7));
  return 0;
}
