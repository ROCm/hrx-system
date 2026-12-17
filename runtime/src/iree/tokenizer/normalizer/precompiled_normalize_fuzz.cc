// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Compare Precompiled normalization with and without backpressure. Chunks
// end on scalar boundaries, including one-byte recovery for malformed UTF-8.

#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/base/internal/unicode.h"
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

static std::string Normalize(iree_string_view_t input, size_t chunk,
                             size_t capacity) {
  std::vector<uint8_t> storage(
      iree_tokenizer_normalizer_state_size(g_normalizer));
  iree_tokenizer_normalizer_state_t* state = nullptr;
  IREE_CHECK_OK(iree_tokenizer_normalizer_state_initialize(
      g_normalizer, storage.data(), &state));

  std::string result;
  std::vector<char> buffer(capacity);
  size_t position = 0;
  size_t end = 0;
  while (position < input.size) {
    if (!chunk) {
      end = input.size;
    } else if (end == position) {
      for (size_t i = 0; i < chunk && end < input.size; ++i) {
        iree_unicode_utf8_decode(input, &end);
      }
    }
    size_t consumed = 0, written = 0;
    IREE_CHECK_OK(iree_tokenizer_normalizer_state_process(
        state, {input.data + position, end - position},
        {buffer.data(), capacity}, IREE_TOKENIZER_NORMALIZER_FLAG_NONE,
        &consumed, &written));
    if ((!written && !consumed) || consumed > end - position ||
        written > capacity) {
      iree_abort();
    }
    result.append(buffer.data(), written);
    position += consumed;
    if (chunk) {
      IREE_CHECK_OK(iree_tokenizer_normalizer_state_process(
          state, {}, {buffer.data(), capacity},
          IREE_TOKENIZER_NORMALIZER_FLAG_NONE, &consumed, &written));
      if (consumed || written > capacity) {
        iree_abort();
      }
      result.append(buffer.data(), written);
    }
  }
  bool pending = true;
  while (pending) {
    size_t written = 0;
    IREE_CHECK_OK(iree_tokenizer_normalizer_state_finalize(
        state, {buffer.data(), capacity}, &written));
    pending = iree_tokenizer_normalizer_state_has_pending(state);
    if (written > capacity || (pending && !written)) {
      iree_abort();
    }
    result.append(buffer.data(), written);
  }
  iree_tokenizer_normalizer_state_deinitialize(state);
  return result;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (!size) {
    return 0;
  }
  iree_string_view_t input = {(const char*)data + 1, size - 1};
  if (Normalize(input, 0, 4096) !=
      Normalize(input, 1u + (data[0] >> 3), 1u + (data[0] & 7))) {
    iree_abort();
  }
  return 0;
}
