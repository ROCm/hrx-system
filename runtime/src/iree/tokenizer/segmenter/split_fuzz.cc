// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Fuzz reentry after an incomplete match or a full output batch. Exercise
// each pattern with every delimiter policy and its inverse.

#include <iterator>

#include "iree/base/api.h"
#include "iree/tokenizer/regex/compile.h"
#include "iree/tokenizer/segmenter/delimiter_fuzz.h"
#include "iree/tokenizer/segmenter/split.h"

namespace {

constexpr const char* kRegexes[] = {
    R"(\s+)",
    R"([.,!?;:])",
    R"([\u0080-\u00FF]x|\p{L}y)",
    R"([^é]+)",
    R"(éx$|é(?!q)|\p{L}x)",
    R"(ab+c|b+)",
    R"(^ab|a[bc]*z|bc$)",
};
constexpr const char* kLiterals[] = {",", "aab", "▁▁x"};
constexpr size_t kPolicyCount =
    (IREE_TOKENIZER_UTIL_REGEX_SPLIT_CONTIGUOUS + 1) * 2;
iree_tokenizer_segmenter_t*
    segmenters[(std::size(kRegexes) + std::size(kLiterals)) * kPolicyCount];

}  // namespace

extern "C" int LLVMFuzzerInitialize(int* argc, char*** argv) {
  const auto allocator = iree_allocator_system();
  for (size_t i = 0; i < std::size(segmenters); ++i) {
    const size_t pattern = i / kPolicyCount;
    const auto behavior = static_cast<iree_tokenizer_regex_split_behavior_t>(
        (i % kPolicyCount) / 2);
    const bool invert = i & 1;
    if (pattern < std::size(kRegexes)) {
      iree_tokenizer_regex_dfa_t dfa;
      uint8_t* storage = nullptr;
      IREE_CHECK_OK(iree_tokenizer_regex_compile_and_load(
          iree_make_cstring_view(kRegexes[pattern]),
          IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_NONE, allocator, &dfa,
          &storage, nullptr));
      IREE_CHECK_OK(iree_tokenizer_segmenter_split_allocate(
          dfa, storage, behavior, invert, allocator, &segmenters[i]));
    } else {
      IREE_CHECK_OK(iree_tokenizer_segmenter_split_literal_allocate(
          iree_make_cstring_view(kLiterals[pattern - std::size(kRegexes)]),
          behavior, invert, allocator, &segmenters[i]));
    }
  }
  return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size < 2 || size > 16 * 1024) {
    return 0;
  }
  const size_t index = data[0] % std::size(segmenters);
  const bool preserves_input =
      (index % kPolicyCount) / 2 != IREE_TOKENIZER_UTIL_REGEX_SPLIT_REMOVED;
  const auto input =
      iree_make_string_view(reinterpret_cast<const char*>(data + 2), size - 2);
  iree::tokenizer::testing::FuzzDelimiter(segmenters[index], input, data[1],
                                          preserves_input);
  return 0;
}
