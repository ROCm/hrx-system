// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Compare a lazy, possibly nested Sequence with eagerly splitting every
// complete segment before starting the next stage.

#include <algorithm>
#include <array>
#include <vector>

#include "iree/tokenizer/regex/compile.h"
#include "iree/tokenizer/segmenter/character.h"
#include "iree/tokenizer/segmenter/delimiter_fuzz.h"
#include "iree/tokenizer/segmenter/metaspace.h"
#include "iree/tokenizer/segmenter/sequence.h"
#include "iree/tokenizer/segmenter/split.h"
#include "iree/tokenizer/segmenter/whitespace.h"

namespace {

struct Chain {
  // Owns all the children, including any nested sequence.
  iree_tokenizer_segmenter_t* sequence;
  // Same individual matchers, in flattened order, for the eager reference.
  std::array<iree_tokenizer_segmenter_t*, 4> stages;
};
constexpr size_t kPolicies =
    (IREE_TOKENIZER_UTIL_REGEX_SPLIT_CONTIGUOUS + 1) * 2;
std::array<Chain, 4 * kPolicies> chains;

using Segments = std::vector<iree_tokenizer_segment_t>;

Segments SplitEachSpan(iree_tokenizer_segmenter_t* stage,
                       iree_string_view_t input, const Segments& spans) {
  const auto allocator = iree_allocator_system();
  void* storage = nullptr;
  IREE_CHECK_OK(iree_allocator_malloc(
      allocator, iree_tokenizer_segmenter_state_size(stage), &storage));
  iree_tokenizer_segmenter_state_t* state = nullptr;
  IREE_CHECK_OK(
      iree_tokenizer_segmenter_state_initialize(stage, storage, &state));
  Segments next;
  for (auto span : spans) {
    const auto text =
        iree_string_view_substr(input, span.start, span.end - span.start);
    const size_t start = next.size();
    next.resize(start + text.size);
    size_t count = 0;
    IREE_CHECK_OK(iree_tokenizer_segmenter_state_finalize(
        state, text,
        iree_tokenizer_make_segment_output(next.data() + start, text.size),
        &count));
    if (count > text.size ||
        iree_tokenizer_segmenter_state_has_pending(state)) {
      iree_abort();
    }
    next.resize(start + count);
    for (size_t i = start; i < next.size(); ++i) {
      next[i].start += span.start;
      next[i].end += span.start;
    }
  }
  iree_tokenizer_segmenter_state_deinitialize(state);
  iree_allocator_free(allocator, storage);
  return next;
}

}  // namespace

extern "C" int LLVMFuzzerInitialize(int* argc, char*** argv) {
  const auto allocator = iree_allocator_system();
  for (size_t i = 0; i < chains.size(); ++i) {
    const size_t order = i / kPolicies;
    const auto policy =
        static_cast<iree_tokenizer_regex_split_behavior_t>((i % kPolicies) / 2);
    auto& stages = chains[i].stages;
    IREE_CHECK_OK(iree_tokenizer_segmenter_split_literal_allocate(
        IREE_SV("ab c"), policy, i & 1, allocator, &stages[0]));
    iree_tokenizer_regex_dfa_t dfa;
    uint8_t* tables = nullptr;
    IREE_CHECK_OK(iree_tokenizer_regex_compile_and_load(
        IREE_SV(R"(^ab|a[bc]*z|bc$|é(?!q)|[0-9]{1,3})"),
        IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_NONE, allocator, &dfa, &tables,
        nullptr));
    IREE_CHECK_OK(iree_tokenizer_segmenter_split_allocate(
        dfa, tables, policy, !(i & 1), allocator, &stages[1]));
    if (order & 1) {
      IREE_CHECK_OK(iree_tokenizer_segmenter_punctuation_allocate(
          IREE_TOKENIZER_PUNCTUATION_16, policy, allocator, &stages[2]));
    } else {
      IREE_CHECK_OK(iree_tokenizer_segmenter_whitespace_allocate(
          i & 1, allocator, &stages[2]));
    }
    IREE_CHECK_OK(iree_tokenizer_segmenter_metaspace_allocate(
        IREE_TOKENIZER_METASPACE_DEFAULT_REPLACEMENT, true, allocator,
        &stages[3]));

    // Move each matcher through the first, last and intermediate positions.
    std::rotate(stages.begin(), stages.begin() + order, stages.end());
    auto children = stages;
    size_t count = children.size();
    if (order) {
      const size_t at = order - 1;
      IREE_CHECK_OK(iree_tokenizer_segmenter_sequence_allocate(
          stages.data() + at, 2, allocator, &children[at]));
      std::copy(stages.begin() + at + 2, stages.end(),
                children.begin() + at + 1);
      --count;
    }
    IREE_CHECK_OK(iree_tokenizer_segmenter_sequence_allocate(
        children.data(), count, allocator, &chains[i].sequence));
  }
  return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size < 2 || size > 4096) {
    return 0;
  }
  const auto& chain = chains[data[0] % chains.size()];
  const auto input =
      iree_make_string_view(reinterpret_cast<const char*>(data + 2), size - 2);
  Segments expected;
  if (input.size) {
    expected.push_back({0, input.size});
  }
  for (auto* stage : chain.stages) {
    expected = SplitEachSpan(stage, input, expected);
  }
  iree::tokenizer::testing::FuzzDelimiter(chain.sequence, input, data[1],
                                          /*preserves_input=*/false, &expected);
  return 0;
}
