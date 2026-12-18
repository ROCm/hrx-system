// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/api.h"
#include "iree/tokenizer/normalizer.h"
#include "iree/tokenizer/normalizer/normalizer_fuzz_util.h"
#include "iree/tokenizer/normalizer/strip_accents.h"

static iree_tokenizer_normalizer_t* g_normalizer;

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  IREE_CHECK_OK(iree_tokenizer_normalizer_strip_accents_allocate(
      iree_allocator_system(), &g_normalizer));
  return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (!size) {
    return 0;
  }
  // StripAccents filters all mark categories without NFD and copies surviving
  // scalars whole. Grant at least four bytes so a scalar always fits.
  iree_string_view_t input = {reinterpret_cast<const char*>(data), size};
  iree::tokenizer::testing::CheckStreaming(
      g_normalizer, input, 1u + (data[0] >> 3), 4u + (data[0] & 7));
  return 0;
}
