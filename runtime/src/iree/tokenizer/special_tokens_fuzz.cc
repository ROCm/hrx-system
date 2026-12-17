// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Differential fuzzing of literal matching across arbitrary byte windows.

#include <stddef.h>
#include <stdint.h>

#include <cstdlib>

#include "iree/base/api.h"
#include "iree/tokenizer/special_tokens.h"

// Marker families, accepting prefixes, and suffixes starting inside them.
static const iree_string_view_t kSpellings[] = {
    IREE_SVL("<|endoftext|>"),
    IREE_SVL("<|startoftext|>"),
    IREE_SVL("<|pad|>"),
    IREE_SVL("<|im_start|>"),
    IREE_SVL("<|im_end|>"),
    IREE_SVL("[CLS]"),
    IREE_SVL("[SEP]"),
    IREE_SVL("[MASK]"),
    IREE_SVL("[PAD]"),
    IREE_SVL("[UNK]"),
    IREE_SVL("<s>"),
    IREE_SVL("</s>"),
    IREE_SVL("<"),
    IREE_SVL("a"),
    IREE_SVL("ab"),
    IREE_SVL("abc"),
    IREE_SVL("abcde"),
    IREE_SVL("bcd"),
    IREE_SVL("cdef"),
    IREE_SVL("é"),
    IREE_SVL("é🙂"),
    IREE_SVL("🙂a"),
};

static iree_tokenizer_special_tokens_t g_tokens;

extern "C" int LLVMFuzzerInitialize(int* argc, char*** argv) {
  (void)argc;
  (void)argv;
  iree_tokenizer_special_tokens_builder_t builder;
  iree_tokenizer_special_tokens_builder_initialize(iree_allocator_system(),
                                                   &builder);
  for (size_t i = 0; i < IREE_ARRAYSIZE(kSpellings); ++i) {
    IREE_CHECK_OK(iree_tokenizer_special_tokens_builder_add(
        &builder, kSpellings[i], (iree_tokenizer_token_id_t)i,
        IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));
  }
  IREE_CHECK_OK(iree_tokenizer_special_tokens_builder_build(
      &builder, iree_allocator_system(), &g_tokens));
  iree_tokenizer_special_tokens_builder_deinitialize(&builder);
  return 0;
}

// Use the original, unordered spellings as the oracle. Every released byte
// must be safe, including bytes before a still-viable prefix.
static size_t CheckWindow(iree_string_view_t input, bool final) {
  auto match = iree_tokenizer_special_tokens_find(&g_tokens, input, final);
  size_t position = 0;
  int32_t longest = -1;
  bool pending = false;
  while (position < input.size) {
    auto tail = iree_string_view_substr(input, position, IREE_HOST_SIZE_MAX);
    for (size_t i = 0; i < IREE_ARRAYSIZE(kSpellings); ++i) {
      auto spelling = kSpellings[i];
      if (spelling.size <= tail.size) {
        if (iree_string_view_starts_with(tail, spelling) &&
            (longest < 0 || spelling.size > kSpellings[longest].size)) {
          longest = (int32_t)i;
        }
      } else if (!final && iree_string_view_starts_with(spelling, tail)) {
        pending = true;
      }
    }
    if (longest >= 0 || pending) {
      break;
    }
    ++position;
  }
  if (position != match.offset ||
      (!pending && longest >= 0) != match.complete) {
    std::abort();
  }
  if (match.complete) {
    if (g_tokens.ids[match.index] != longest) {
      std::abort();
    }
    position += kSpellings[longest].size;
  } else if (pending) {
    auto tail = iree_string_view_substr(input, position, IREE_HOST_SIZE_MAX);
    auto spelling =
        iree_tokenizer_special_tokens_content(&g_tokens, match.index);
    if (spelling.size <= tail.size ||
        !iree_string_view_starts_with(spelling, tail)) {
      std::abort();
    }
  }
  return position;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  size_t position = 0;
  size_t end = 0;
  while (position < size) {
    if (end < size) {
      end += iree_min(size - end, 1u + data[end] % 16u);
    }
    auto input = iree_make_string_view(
        reinterpret_cast<const char*>(data + position), end - position);
    position += CheckWindow(input, end == size);
  }
  return 0;
}
