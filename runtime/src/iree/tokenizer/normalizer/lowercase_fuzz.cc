// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/api.h"
#include "iree/tokenizer/normalizer.h"
#include "iree/tokenizer/normalizer/lowercase.h"
#include "iree/tokenizer/normalizer/normalizer_fuzz_util.h"

static iree_tokenizer_normalizer_t* g_normalizer;

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  IREE_CHECK_OK(iree_tokenizer_normalizer_lowercase_allocate(
      iree_allocator_system(), &g_normalizer));
  return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (!size) {
    return 0;
  }
  // Lowercase can expand a scalar and emit it across short writes.
  iree_string_view_t input = {reinterpret_cast<const char*>(data), size};
  iree::tokenizer::testing::CheckStreaming(
      g_normalizer, input, 1u + (data[0] >> 3), 1u + (data[0] & 7));
  return 0;
}
