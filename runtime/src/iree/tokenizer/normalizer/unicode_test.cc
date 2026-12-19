// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/normalizer/unicode.h"

#include <string>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/normalizer/normalizer_test_util.h"

namespace iree::tokenizer {
namespace {

void ExpectStream(iree_tokenizer_normalizer_t* normalizer,
                  const std::string& input, const std::string& expected,
                  bool pending = true) {
  testing::ScopedNormalizer owner(normalizer);
  testing::TestWithAllChunkSizes(normalizer, input, expected, pending);
  testing::TestLimitedOutputCapacity(normalizer, input, expected);
}

TEST(UnicodeNormalizerTest, AllFormsWithShortReadsAndWrites) {
  // Leading marks reorder. The two starters in ﬁ and the three Jamo of 각
  // may drain across several output buffers. A later dot below moves ahead
  // of the one hidden inside Ḋ, even across separate process calls.
  const std::string input = "\u0315\u0300ﬁ각Ḋ\u0323";
  ExpectStream(iree_tokenizer_normalizer_nfc(), input,
               "\u0300\u0315ﬁ각Ḍ\u0307");
  ExpectStream(iree_tokenizer_normalizer_nfd(), input,
               "\u0300\u0315ﬁ\u1100\u1161\u11A8D\u0323\u0307");
  ExpectStream(iree_tokenizer_normalizer_nfkc(), input,
               "\u0300\u0315fi각Ḍ\u0307");
  ExpectStream(iree_tokenizer_normalizer_nfkd(), input,
               "\u0300\u0315fi\u1100\u1161\u11A8D\u0323\u0307");
}

TEST(UnicodeNormalizerTest, BoundariesBetweenAsciiAndMultibyteScalars) {
  // Copy multiple ASCII blocks, keeping the final 'e' open for composition.
  const std::string ascii = std::string(128, 'a') + '\0' + "quick brown fox";
  ExpectStream(iree_tokenizer_normalizer_nfc(), "", "", /*pending=*/false);
  ExpectStream(iree_tokenizer_normalizer_nfc(),
               "\u1100\u1161\u11A8中\U0002F9BA" + ascii + "e\u0301👍🏽",
               "각中蛢" + ascii + "é👍🏽");
  // Malformed UTF-8 consumes exactly one byte per replacement.
  ExpectStream(iree_tokenizer_normalizer_nfd(), "\xC0\x80\xF6@A",
               "\uFFFD\uFFFD\uFFFD@A", /*pending=*/false);
}

TEST(UnicodeNormalizerTest, OnlyComposableAsciiNeedsLookahead) {
  // The overlay can arrive in the next chunk. The final punctuation is
  // already stable and reaches the caller without a finalize step.
  ExpectStream(iree_tokenizer_normalizer_nfc(), "=\u0338?", "≠?",
               /*pending=*/false);
  ExpectStream(iree_tokenizer_normalizer_nfkc(), "<\u0338=", "≮=");
  ExpectStream(iree_tokenizer_normalizer_nfkd(), "=", "=", /*pending=*/false);
}

TEST(UnicodeNormalizerTest, AcceptedExpansionOutlivesInput) {
  testing::ScopedNormalizer normalizer(iree_tokenizer_normalizer_nfkc());
  testing::ScopedNormalizerState state(normalizer.get());
  std::string input = "\uFDFA";  // Longest compatibility expansion, 18 scalars.
  char byte;
  iree_host_size_t consumed = 0, written = 0;
  IREE_ASSERT_OK(iree_tokenizer_normalizer_state_process(
      state.get(), {input.data(), input.size()}, {&byte, 1},
      IREE_TOKENIZER_NORMALIZER_FLAG_NONE, &consumed, &written));
  ASSERT_EQ(consumed, input.size());
  ASSERT_EQ(written, 1u);
  input.assign(input.size(), '?');
  // Another stream can finish and release its handle during the expansion.
  ExpectStream(iree_tokenizer_normalizer_nfkc(), "Ａ\u030A", "Å");
  std::string actual(1, byte);
  while (iree_tokenizer_normalizer_state_has_pending(state.get())) {
    IREE_ASSERT_OK(iree_tokenizer_normalizer_state_finalize(
        state.get(), {&byte, 1}, &written));
    ASSERT_EQ(written, 1u);
    actual += byte;
  }
  EXPECT_EQ(actual, "صلى الله عليه وسلم");
}

}  // namespace
}  // namespace iree::tokenizer
