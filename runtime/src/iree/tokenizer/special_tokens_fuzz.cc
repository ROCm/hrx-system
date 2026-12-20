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
// must be safe, including bytes before a still-viable prefix. Ties between
// viable continuations resolve lexically, then by insertion order.
static size_t CheckWindow(const iree_tokenizer_special_tokens_t* tokens,
                          const iree_string_view_t* spellings,
                          iree_string_view_t input, bool final) {
  auto match = iree_tokenizer_special_tokens_find(tokens, input, final);
  size_t position = 0;
  int32_t best = -1;
  while (position < input.size) {
    auto tail = iree_string_view_substr(input, position, IREE_HOST_SIZE_MAX);
    for (size_t i = 0; i < tokens->count; ++i) {
      const auto spelling = spellings[i];
      if ((final && spelling.size > tail.size) ||
          memcmp(spelling.data, tail.data,
                 iree_min(spelling.size, tail.size)) != 0) {
        continue;
      }
      if (best < 0 || spelling.size > spellings[best].size ||
          (spelling.size == spellings[best].size &&
           memcmp(spelling.data, spellings[best].data, spelling.size) < 0)) {
        best = (int32_t)i;
      }
    }
    if (best >= 0) {
      break;
    }
    ++position;
  }
  bool complete = best >= 0 && spellings[best].size <= input.size - position;
  if (position != match.offset || complete != match.complete) {
    std::abort();
  }
  if (best >= 0 &&
      (match.index >= tokens->count || tokens->ids[match.index] != best ||
       !iree_string_view_equal(
           iree_tokenizer_special_tokens_content(tokens, match.index),
           spellings[best]))) {
    std::abort();
  }
  // All entries here are unconditional. Even a complete spelling cannot
  // be repeated by equality alone if a later copy could extend farther.
  bool repeatable = complete;
  for (size_t i = 0; repeatable && i < tokens->count; ++i) {
    repeatable = spellings[i].size <= spellings[best].size ||
                 !iree_string_view_starts_with(spellings[i], spellings[best]);
  }
  if (match.repeatable != repeatable) {
    std::abort();
  }
  return complete ? position + spellings[best].size : position;
}

static void CheckWindows(const iree_tokenizer_special_tokens_t* tokens,
                         const iree_string_view_t* spellings,
                         const uint8_t* data, size_t size) {
  size_t position = 0;
  size_t end = 0;
  while (position < size) {
    if (end < size) {
      end += iree_min(size - end, 1u + data[end] % 16u);
    }
    auto input = iree_make_string_view(
        reinterpret_cast<const char*>(data + position), end - position);
    position += CheckWindow(tokens, spellings, input, end == size);
  }
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  CheckWindows(&g_tokens, kSpellings, data, size);
  // Slices of the text produce hits as well as arbitrary forks, repeated
  // prefixes, identical entries, and embedded zero bytes.
  iree_string_view_t spellings[32];
  const size_t count = iree_min(size / 2, IREE_ARRAYSIZE(spellings));
  iree_tokenizer_special_tokens_builder_t builder;
  iree_tokenizer_special_tokens_builder_initialize(iree_allocator_system(),
                                                   &builder);
  for (size_t i = 0; i < count; ++i) {
    const size_t start = data[2 * i] % size;
    const size_t extent = iree_min(size - start, (size_t)UINT8_MAX);
    const size_t length = 1 + data[2 * i + 1] % extent;
    spellings[i] = iree_make_string_view(
        reinterpret_cast<const char*>(data + start), length);
    IREE_CHECK_OK(iree_tokenizer_special_tokens_builder_add(
        &builder, spellings[i], (iree_tokenizer_token_id_t)i,
        IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));
  }
  iree_tokenizer_special_tokens_t tokens;
  IREE_CHECK_OK(iree_tokenizer_special_tokens_builder_build(
      &builder, iree_allocator_system(), &tokens));
  iree_tokenizer_special_tokens_builder_deinitialize(&builder);
  CheckWindows(&tokens, spellings, data, size);
  iree_tokenizer_special_tokens_deinitialize(&tokens);
  return 0;
}
