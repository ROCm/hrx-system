// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/normalizer/precompiled.h"

#include <cstdint>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/normalizer/normalizer_test_util.h"
#include "iree/tokenizer/normalizer/precompiled_test_util.h"

namespace iree::tokenizer {
namespace {

using testing::MakeCharsmap;
using testing::ScopedNormalizer;
using testing::TestLimitedOutputCapacity;
using testing::TestWithAllChunkSizes;

//===----------------------------------------------------------------------===//
// Test Data Helpers
//===----------------------------------------------------------------------===//

// Builds a minimal precompiled charsmap with an empty trie (passthrough).
std::vector<uint8_t> MakeEmptyTrieCharsmap() {
  // Format: [4 bytes: trie_size=0]
  return {0, 0, 0, 0};
}

iree_const_byte_span_t ToSpan(const std::vector<uint8_t>& data) {
  return iree_make_const_byte_span(data.data(), data.size());
}

//===----------------------------------------------------------------------===//
// Test fixture for precompiled normalizer tests.
//===----------------------------------------------------------------------===//

class PrecompiledNormalizerTest : public ::testing::Test {
 protected:
  void CreateNormalizer(const std::vector<uint8_t>& charsmap) {
    iree_tokenizer_normalizer_t* raw_normalizer = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_precompiled_normalizer_allocate(
        ToSpan(charsmap), iree_allocator_system(), &raw_normalizer));
    normalizer_ = ScopedNormalizer(raw_normalizer);
  }

  iree_tokenizer_normalizer_t* normalizer() { return normalizer_.get(); }

 private:
  ScopedNormalizer normalizer_;
};

//===----------------------------------------------------------------------===//
// Format Validation
//===----------------------------------------------------------------------===//

TEST(PrecompiledNormalizerValidationTest, RejectsTooShort) {
  std::vector<uint8_t> data = {0, 0, 0};  // Only 3 bytes, need at least 4.
  iree_tokenizer_normalizer_t* normalizer = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_tokenizer_precompiled_normalizer_allocate(
          ToSpan(data), iree_allocator_system(), &normalizer));
}

TEST(PrecompiledNormalizerValidationTest, RejectsUnalignedTrieSize) {
  // Trie size = 5 (not multiple of 4)
  std::vector<uint8_t> data = {5, 0, 0, 0, 0, 0, 0, 0, 0};
  iree_tokenizer_normalizer_t* normalizer = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_tokenizer_precompiled_normalizer_allocate(
          ToSpan(data), iree_allocator_system(), &normalizer));
}

TEST(PrecompiledNormalizerValidationTest, RejectsTrieSizeExceedingData) {
  // Trie size = 1000 but only have 8 bytes total
  std::vector<uint8_t> data = {0xE8, 0x03, 0, 0, 0, 0, 0, 0};
  iree_tokenizer_normalizer_t* normalizer = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_tokenizer_precompiled_normalizer_allocate(
          ToSpan(data), iree_allocator_system(), &normalizer));
}

//===----------------------------------------------------------------------===//
// Empty Trie Passthrough
//===----------------------------------------------------------------------===//

TEST_F(PrecompiledNormalizerTest, EmptyTriePassthrough) {
  CreateNormalizer(MakeEmptyTrieCharsmap());
  const std::string input = std::string(100, 'X') + "こんにちは";
  TestWithAllChunkSizes(normalizer(), input, input, false);
  TestLimitedOutputCapacity(normalizer(), input, input);
}

//===----------------------------------------------------------------------===//
// Prefix and grapheme boundaries
//===----------------------------------------------------------------------===//

TEST_F(PrecompiledNormalizerTest, IndependentMappings) {
  CreateNormalizer(MakeCharsmap(
      {{"X", "Y"}, {"ﬁ", "fi"}, {"ﬂ", "fl"}, {"あ", "ア"}, {"!", ""}}));
  TestWithAllChunkSizes(normalizer(), "", "", false);
  TestWithAllChunkSizes(normalizer(), "Xﬁﬂ!日あXX", "Yfifl日アYY", true);
  TestLimitedOutputCapacity(normalizer(), "Xﬁﬂ!日あXX", "Yfifl日アYY");
}

TEST_F(PrecompiledNormalizerTest, KeysCannotCrossGraphemes) {
  // Adjacent letters are separate clusters. CRLF is a single cluster.
  CreateNormalizer(MakeCharsmap({{"AB", "X"}, {"\r\n", "\n"}}));
  TestWithAllChunkSizes(normalizer(), "AB\r\nAB\rA", "AB\nAB\rA", true);
}

TEST_F(PrecompiledNormalizerTest, FirstPrefixReplacesShortGrapheme) {
  // Plain o + acute has no shorter match. Fullwidth o + acute is
  // five bytes and takes the first result, dropping the accent.
  CreateNormalizer(MakeCharsmap(
      {{"o\u0301", "ó"}, {"ｏ", "o"}, {"ｏ\u0301", "ó"}, {"\x7F", "!"}}));
  // The last printable byte of a run may begin the next key.
  const std::string input = "the radio\u0301 ｏ\u0301 ends here~\x7F";
  const std::string expected = "the radió o ends here~!";
  TestWithAllChunkSizes(normalizer(), input, expected, true);
  TestLimitedOutputCapacity(normalizer(), input, expected);
}

TEST_F(PrecompiledNormalizerTest, SixBytesForcesScalarLookups) {
  // The Fraktur letter and acute together occupy exactly six bytes.
  CreateNormalizer(MakeCharsmap({{"𝖔", "o"}, {"𝖔\u0301", "ó"}}));
  TestWithAllChunkSizes(normalizer(), "𝖔\u0301", "o\u0301", true);
  TestLimitedOutputCapacity(normalizer(), "𝖔\u0301", "o\u0301");
}

TEST_F(PrecompiledNormalizerTest, ShortMissMapsRemainingScalars) {
  CreateNormalizer(MakeCharsmap({{"\u0301", "acute"}, {"\u0308", ""}}));
  TestWithAllChunkSizes(normalizer(), "a\u0301\u0308", "aacute", true);
  TestLimitedOutputCapacity(normalizer(), "a\u0301\u0308", "aacute");
}

TEST_F(PrecompiledNormalizerTest, CombiningClassZeroDoesNotEndGrapheme) {
  // A spacing mark extends the previous letter. An Arabic number sign
  // prepends to the next. Neither has a nonzero canonical combining class.
  CreateNormalizer(MakeCharsmap({{"a\u0903", "1"}, {"\u0600b", "2"}}));
  TestWithAllChunkSizes(normalizer(), "a\u0903\u0600b", "12", true);
}

TEST_F(PrecompiledNormalizerTest, ScalarModeSurvivesLongGrapheme) {
  // After the cluster crosses the threshold, none of its later pairs
  // can match, even when split across process or finalize calls.
  CreateNormalizer(MakeCharsmap({{"a\u0301", "á"}, {"\u0301\u0301", "x"}}));
  std::string cluster = "a";
  for (int i = 0; i < 40; ++i) {
    cluster += "\u0301";
  }
  TestWithAllChunkSizes(normalizer(), cluster + "a\u0301", cluster + "á", true);
  TestLimitedOutputCapacity(normalizer(), cluster + "a\u0301", cluster + "á");
}

TEST_F(PrecompiledNormalizerTest, ReplacementOutlivesIndividualWrites) {
  const std::string expansion(300, 'x');
  CreateNormalizer(MakeCharsmap({{"A", expansion}}));
  TestLimitedOutputCapacity(normalizer(), "AA", expansion + expansion);
}

TEST_F(PrecompiledNormalizerTest, InvalidBytesAreReplacementScalars) {
  CreateNormalizer(MakeCharsmap({{"\uFFFD", "?"}}));
  TestLimitedOutputCapacity(normalizer(), "\xC0\x80", "??");
}

TEST(PrecompiledNormalizerValidationTest, InvalidReplacementPool) {
  auto data = MakeCharsmap({{"a", "b"}});
  iree_tokenizer_normalizer_t* normalizer = nullptr;
  data.back() = 'x';
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_tokenizer_precompiled_normalizer_allocate(
          ToSpan(data), iree_allocator_system(), &normalizer));
  data.back() = 0;
  data[data.size() - 2] = 0xC0;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_tokenizer_precompiled_normalizer_allocate(
          ToSpan(data), iree_allocator_system(), &normalizer));
}

TEST(PrecompiledNormalizerValidationTest, MissingLeafAndInvalidOffsets) {
  auto data = MakeCharsmap({{"a", "bc"}});
  // The root's edges occupy [256, 512). The first child's leaf is at 512.
  for (uint32_t unit : {0u, 0x80000001u, 0x80000003u}) {
    iree_unaligned_store_le_u32(data.data() + 4 + 512 * sizeof(uint32_t), unit);
    iree_tokenizer_normalizer_t* normalizer = nullptr;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        iree_tokenizer_precompiled_normalizer_allocate(
            ToSpan(data), iree_allocator_system(), &normalizer));
  }
}

}  // namespace
}  // namespace iree::tokenizer
