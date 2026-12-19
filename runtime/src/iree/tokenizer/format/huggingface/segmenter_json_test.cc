// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/format/huggingface/segmenter_json.h"

#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/segmenter/segmenter_test_util.h"

namespace {

class SegmenterJsonTest : public ::testing::Test {
 protected:
  const iree_tokenizer_huggingface_reader_t reader_ = {
      iree_allocator_system(), IREE_TOKENIZER_HUGGINGFACE_V1, {}};
  iree_tokenizer_huggingface_pre_tokenizer_info_t info_ = {};
};

//===----------------------------------------------------------------------===//
// Null / Passthrough
//===----------------------------------------------------------------------===//

TEST_F(SegmenterJsonTest, NullPreTokenizer) {
  info_.flags = IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_BYTE_LEVEL;
  info_.piece_normalizer.replacement = '#';
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV("null"), &reader_, &segmenter, &info_));
  EXPECT_EQ(segmenter, nullptr);
  EXPECT_EQ(info_.flags, IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE);
  EXPECT_EQ(info_.piece_normalizer.replacement, 0u);
}

//===----------------------------------------------------------------------===//
// Character boundaries
//===----------------------------------------------------------------------===//

TEST_F(SegmenterJsonTest, CharacterClassesFollowTheReferenceRelease) {
  auto check = [&](const char* json, const char* text,
                   const std::vector<std::string>& legacy,
                   const std::vector<std::string>& current) {
    SCOPED_TRACE(json);
    for (auto version :
         {IREE_TOKENIZER_HUGGINGFACE_V1, IREE_TOKENIZER_HUGGINGFACE_V2}) {
      auto reader = reader_;
      reader.version = version;
      iree_tokenizer_segmenter_t* segmenter = nullptr;
      IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
          iree_make_cstring_view(json), &reader, &segmenter, &info_));
      EXPECT_TRUE(iree_any_bit_set(
          info_.flags,
          IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_WORD_LEVEL_SPLIT));
      iree::tokenizer::testing::TestLimitedOutputCapacity(
          segmenter, iree_make_cstring_view(text),
          version == IREE_TOKENIZER_HUGGINGFACE_V1 ? legacy : current);
      iree_tokenizer_segmenter_free(segmenter);
    }
  };
  // U+2E4E became punctuation. U+166D changed from punctuation to a symbol.
  check(R"({"type":"BertPreTokenizer"})", "\u2e4ea \u166db",
        {"\u2e4ea", "\u166d", "b"}, {"\u2e4e", "a", "\u166db"});
  for (const char* json : {R"({"type":"Punctuation"})",
                           R"({"type":"Punctuation","behavior":"Isolated"})"}) {
    check(json, "a\u2e4eb", {"a\u2e4eb"}, {"a", "\u2e4e", "b"});
  }
  check(R"({"type":"Punctuation","behavior":"Removed"})", "a\u2e4eb",
        {"a\u2e4eb"}, {"a", "b"});
  // The merge and contiguous modes still use the older category set.
  check(R"({"type":"Punctuation","behavior":"MergedWithPrevious"})",
        "a\u2e4eb.c", {"a\u2e4eb.", "c"}, {"a\u2e4eb.", "c"});
  check(R"({"type":"Punctuation","behavior":"MergedWithNext"})", "a\u2e4eb.c",
        {"a\u2e4eb", ".c"}, {"a\u2e4eb", ".c"});
  check(R"({"type":"Punctuation","behavior":"Contiguous"})", "a\u2e4eb!!",
        {"a\u2e4eb", "!!"}, {"a\u2e4eb", "!!"});
  // Decimal digits, letter numbers and other numbers can share one run.
  // U+12550 is an archaic cuneiform numeral added in Unicode 18.
  check(R"({"type":"Digits","individual_digits":false})", "a٣Ⅳ²\U00012550b",
        {"a", "٣Ⅳ²", "\U00012550b"}, {"a", "٣Ⅳ²\U00012550", "b"});
  check(R"({"type":"Digits","individual_digits":true})", "a٣Ⅳ²\U00012550b",
        {"a", "٣", "Ⅳ", "²", "\U00012550b"},
        {"a", "٣", "Ⅳ", "²", "\U00012550", "b"});
}

TEST_F(SegmenterJsonTest, PunctuationUnknownBehavior) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_tokenizer_huggingface_parse_segmenter(
          IREE_SV(R"({"type":"Punctuation","behavior":"Unknown"})"), &reader_,
          &segmenter, &info_));
  EXPECT_EQ(segmenter, nullptr);
}

//===----------------------------------------------------------------------===//
// Metaspace Pre-Tokenizer
//===----------------------------------------------------------------------===//

TEST_F(SegmenterJsonTest, MetaspaceMissingReplacementError) {
  // replacement is required (char, no serde default in HF).
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      iree_tokenizer_huggingface_parse_segmenter(
          IREE_SV(R"({"type":"Metaspace"})"), &reader_, &segmenter, &info_));
}

TEST_F(SegmenterJsonTest, MetaspaceFullConfig) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Metaspace","replacement":"\u2581",)"
              R"("prepend_scheme":"first","split":false})"),
      &reader_, &segmenter, &info_));
  EXPECT_EQ(segmenter, nullptr);
  EXPECT_EQ(info_.piece_normalizer.prepend, IREE_TOKENIZER_PREPEND_FIRST);
  EXPECT_EQ(info_.piece_normalizer.whitespace,
            IREE_TOKENIZER_WHITESPACE_ONLY_SPACE);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, MetaspacePrependNever) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Metaspace","replacement":"\u2581",)"
              R"("prepend_scheme":"never","split":true})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  EXPECT_EQ(info_.piece_normalizer.prepend, IREE_TOKENIZER_PREPEND_NEVER);
  EXPECT_EQ(info_.piece_normalizer.whitespace,
            IREE_TOKENIZER_WHITESPACE_ONLY_SPACE);
  iree_tokenizer_segmenter_free(segmenter);
}

//===----------------------------------------------------------------------===//
// ByteLevel Pre-Tokenizer
//===----------------------------------------------------------------------===//

TEST_F(SegmenterJsonTest, ByteLevelMissingFieldsError) {
  // add_prefix_space and trim_offsets are required (no serde default in HF).
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      iree_tokenizer_huggingface_parse_segmenter(
          IREE_SV(R"({"type":"ByteLevel"})"), &reader_, &segmenter, &info_));
}

TEST_F(SegmenterJsonTest, ByteLevelDefault) {
  // Default: use_regex=true, creates Split segmenter with GPT-2 pattern.
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"ByteLevel","add_prefix_space":false,)"
              R"("trim_offsets":false,"use_regex":true})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  EXPECT_TRUE(iree_any_bit_set(
      info_.flags, IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_BYTE_LEVEL));
  EXPECT_EQ(info_.piece_normalizer.whitespace, IREE_TOKENIZER_WHITESPACE_NONE);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, ByteLevelUseRegexFalse) {
  // use_regex=false means passthrough (no segmenter).
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"ByteLevel","add_prefix_space":false,)"
              R"("trim_offsets":false,"use_regex":false})"),
      &reader_, &segmenter, &info_));
  EXPECT_EQ(segmenter, nullptr);
}

TEST_F(SegmenterJsonTest, ByteLevelAddPrefixSpace) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"ByteLevel","add_prefix_space":true,)"
              R"("trim_offsets":false})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  EXPECT_TRUE(iree_any_bit_set(
      info_.flags, IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_BYTE_LEVEL));
  EXPECT_EQ(info_.piece_normalizer.prepend, IREE_TOKENIZER_PREPEND_ALWAYS);
  EXPECT_EQ(info_.piece_normalizer.replacement, uint32_t{' '});
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, ByteLevelFullConfig) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"ByteLevel","add_prefix_space":false,)"
              R"("trim_offsets":false,"use_regex":true})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  EXPECT_TRUE(iree_any_bit_set(
      info_.flags, IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_BYTE_LEVEL));
  EXPECT_EQ(info_.piece_normalizer.whitespace, IREE_TOKENIZER_WHITESPACE_NONE);
  iree_tokenizer_segmenter_free(segmenter);
}

//===----------------------------------------------------------------------===//
// Split Pre-Tokenizer
//===----------------------------------------------------------------------===//

TEST_F(SegmenterJsonTest, SplitBasicRegex) {
  // Simple whitespace-splitting regex with Removed behavior.
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Split","pattern":{"Regex":"\\s+"},)"
              R"("behavior":"Removed","invert":false})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SplitBehaviorIsolated) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Split","pattern":{"Regex":"\\s+"},)"
              R"("behavior":"Isolated","invert":false})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SplitBehaviorMergedWithPrevious) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Split","pattern":{"Regex":"\\s+"},)"
              R"("behavior":"MergedWithPrevious","invert":false})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SplitBehaviorMergedWithNext) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Split","pattern":{"Regex":"\\s+"},)"
              R"("behavior":"MergedWithNext","invert":false})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SplitBehaviorContiguous) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Split","pattern":{"Regex":"\\s+"},)"
              R"("behavior":"Contiguous","invert":false})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SplitInvertTrue) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Split","pattern":{"Regex":"\\s+"},)"
              R"("behavior":"Isolated","invert":true})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SplitUnicodeRegex) {
  // Unicode property escape requiring JSON unescaping (\\p -> \p).
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Split","pattern":{"Regex":"\\p{L}+"},)"
              R"("behavior":"Isolated","invert":false})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SplitLlama3Pattern) {
  // Llama-3 style pattern with multiple alternations and Unicode properties.
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(
          R"({"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|)"
          R"([^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+)"
          R"([\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},)"
          R"("behavior":"Isolated","invert":false})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SplitMissingInvertError) {
  // invert is required (no serde default in HF).
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      iree_tokenizer_huggingface_parse_segmenter(
          IREE_SV(R"({"type":"Split","pattern":{"Regex":"\\s+"},)"
                  R"("behavior":"Removed"})"),
          &reader_, &segmenter, &info_));
  EXPECT_EQ(segmenter, nullptr);
}

TEST_F(SegmenterJsonTest, SplitMissingPattern) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      iree_tokenizer_huggingface_parse_segmenter(
          IREE_SV(R"({"type":"Split","behavior":"Isolated","invert":false})"),
          &reader_, &segmenter, &info_));
  EXPECT_EQ(segmenter, nullptr);
}

TEST_F(SegmenterJsonTest, SplitMissingBehavior) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      iree_tokenizer_huggingface_parse_segmenter(
          IREE_SV(
              R"({"type":"Split","pattern":{"Regex":"\\s+"},"invert":false})"),
          &reader_, &segmenter, &info_));
  EXPECT_EQ(segmenter, nullptr);
}

TEST_F(SegmenterJsonTest, SplitUnknownBehavior) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_tokenizer_huggingface_parse_segmenter(
          IREE_SV(R"({"type":"Split","pattern":{"Regex":"\\s+"},)"
                  R"("behavior":"Unknown","invert":false})"),
          &reader_, &segmenter, &info_));
  EXPECT_EQ(segmenter, nullptr);
}

TEST_F(SegmenterJsonTest, SplitInvalidRegex) {
  // Unmatched parenthesis is an invalid regex.
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_tokenizer_huggingface_parse_segmenter(
          IREE_SV(R"({"type":"Split","pattern":{"Regex":"(abc"},)"
                  R"("behavior":"Isolated","invert":false})"),
          &reader_, &segmenter, &info_));
  EXPECT_EQ(segmenter, nullptr);
}

TEST_F(SegmenterJsonTest, SplitStringPatternBasic) {
  // Literal string pattern: split on space delimiter.
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Split","pattern":{"String":" "},)"
              R"("behavior":"Isolated","invert":false})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SplitStringPatternRemoved) {
  // String pattern with Removed behavior.
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Split","pattern":{"String":","},)"
              R"("behavior":"Removed","invert":false})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SplitStringPatternMergedWithPrevious) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Split","pattern":{"String":":"},)"
              R"("behavior":"MergedWithPrevious","invert":false})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SplitStringPatternMergedWithNext) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Split","pattern":{"String":"-"},)"
              R"("behavior":"MergedWithNext","invert":false})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SplitStringPatternContiguous) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Split","pattern":{"String":"\n"},)"
              R"("behavior":"Contiguous","invert":false})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SplitStringPatternInvert) {
  // String pattern with invert=true.
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Split","pattern":{"String":" "},)"
              R"("behavior":"Removed","invert":true})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SplitStringPatternMultiByte) {
  // Multi-byte UTF-8 pattern (U+2581 LOWER ONE EIGHTH BLOCK, 3 bytes).
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Split","pattern":{"String":"\u2581"},)"
              R"("behavior":"Isolated","invert":false})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SplitStringPatternMultiChar) {
  // Multi-character pattern.
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Split","pattern":{"String":"<|endoftext|>"},)"
              R"("behavior":"Isolated","invert":false})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SplitStringPatternEscapedChars) {
  // JSON escaped characters (tab and backslash).
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Split","pattern":{"String":"\t"},)"
              R"("behavior":"Removed","invert":false})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SplitStringPatternEmpty) {
  // Empty string pattern should be rejected.
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_tokenizer_huggingface_parse_segmenter(
          IREE_SV(R"({"type":"Split","pattern":{"String":""},)"
                  R"("behavior":"Isolated","invert":false})"),
          &reader_, &segmenter, &info_));
  EXPECT_EQ(segmenter, nullptr);
}

TEST_F(SegmenterJsonTest, SplitEmptyPatternObject) {
  // Pattern object with neither Regex nor String.
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_tokenizer_huggingface_parse_segmenter(
                            IREE_SV(R"({"type":"Split","pattern":{},)"
                                    R"("behavior":"Isolated","invert":false})"),
                            &reader_, &segmenter, &info_));
  EXPECT_EQ(segmenter, nullptr);
}

//===----------------------------------------------------------------------===//
// Sequence Pre-Tokenizer
//===----------------------------------------------------------------------===//

TEST_F(SegmenterJsonTest, SequenceTwoChildren) {
  // Two Metaspace children -> produces a Sequence segmenter.
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Sequence","pretokenizers":[)"
              R"({"type":"Metaspace","replacement":"\u2581","split":true},)"
              R"({"type":"Metaspace","replacement":"\u2581","split":true}]})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SequenceMixedChildren) {
  // Split + Metaspace children (real-world Llama-3 pattern).
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Sequence","pretokenizers":[)"
              R"({"type":"Split","pattern":{"Regex":"\\s+"},)"
              R"("behavior":"Isolated","invert":false},)"
              R"({"type":"Metaspace","replacement":"\u2581","split":true}]})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SequenceSingleChildUnwrapped) {
  // Single non-NULL child -> returned directly without Sequence wrapper.
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Sequence","pretokenizers":[)"
              R"({"type":"Metaspace","replacement":"\u2581","split":true}]})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SequenceEmptyArray) {
  // Empty pretokenizers array -> passthrough (NULL).
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Sequence","pretokenizers":[]})"), &reader_,
      &segmenter, &info_));
  EXPECT_EQ(segmenter, nullptr);
}

TEST_F(SegmenterJsonTest, SequenceAllChildrenNull) {
  // All children parse to NULL (ByteLevel with use_regex=false) -> NULL result.
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Sequence","pretokenizers":[)"
              R"({"type":"ByteLevel","add_prefix_space":false,)"
              R"("trim_offsets":false,"use_regex":false},)"
              R"({"type":"ByteLevel","add_prefix_space":false,)"
              R"("trim_offsets":false,"use_regex":false}]})"),
      &reader_, &segmenter, &info_));
  EXPECT_EQ(segmenter, nullptr);
}

TEST_F(SegmenterJsonTest, SequenceNullChildrenSkipped) {
  // Mix of NULL and non-NULL children. Only the non-NULL child survives,
  // so the single-child optimization applies (returned directly).
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Sequence","pretokenizers":[)"
              R"({"type":"ByteLevel","add_prefix_space":false,)"
              R"("trim_offsets":false,"use_regex":false},)"
              R"({"type":"Metaspace","replacement":"\u2581","split":true},)"
              R"({"type":"ByteLevel","add_prefix_space":false,)"
              R"("trim_offsets":false,"use_regex":false}]})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SequenceNullChildrenWithTwoNonNull) {
  // Two non-NULL children among NULL ones -> creates Sequence.
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Sequence","pretokenizers":[)"
              R"({"type":"ByteLevel","add_prefix_space":false,)"
              R"("trim_offsets":false,"use_regex":false},)"
              R"({"type":"Metaspace","replacement":"\u2581","split":true},)"
              R"({"type":"ByteLevel","add_prefix_space":false,)"
              R"("trim_offsets":false,"use_regex":false},)"
              R"({"type":"Metaspace","replacement":"\u2581","split":false}]})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, SequenceMissingPretokenizers) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      iree_tokenizer_huggingface_parse_segmenter(
          IREE_SV(R"({"type":"Sequence"})"), &reader_, &segmenter, &info_));
  EXPECT_EQ(segmenter, nullptr);
}

TEST_F(SegmenterJsonTest, SequenceChildParseError) {
  // Child with unsupported type should propagate the error and clean up
  // any already-parsed children.
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      iree_tokenizer_huggingface_parse_segmenter(
          IREE_SV(R"({"type":"Sequence","pretokenizers":[)"
                  R"({"type":"Metaspace","replacement":"\u2581","split":true},)"
                  R"({"type":"Unsupported"}]})"),
          &reader_, &segmenter, &info_));
  EXPECT_EQ(segmenter, nullptr);
}

TEST_F(SegmenterJsonTest, SequenceTooManyChildren) {
  // Exceed IREE_TOKENIZER_SEGMENTER_SEQUENCE_MAX_DEPTH (8) children.
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_tokenizer_huggingface_parse_segmenter(
          IREE_SV(R"({"type":"Sequence","pretokenizers":[)"
                  R"({"type":"Metaspace","replacement":"\u2581"},)"
                  R"({"type":"Metaspace","replacement":"\u2581"},)"
                  R"({"type":"Metaspace","replacement":"\u2581"},)"
                  R"({"type":"Metaspace","replacement":"\u2581"},)"
                  R"({"type":"Metaspace","replacement":"\u2581"},)"
                  R"({"type":"Metaspace","replacement":"\u2581"},)"
                  R"({"type":"Metaspace","replacement":"\u2581"},)"
                  R"({"type":"Metaspace","replacement":"\u2581"},)"
                  R"({"type":"Metaspace","replacement":"\u2581"}]})"),
          &reader_, &segmenter, &info_));
  EXPECT_EQ(segmenter, nullptr);
}

TEST_F(SegmenterJsonTest, SequenceWithSplitChild) {
  // Split + ByteLevel (common pattern in modern tokenizers like cl100k_base).
  // ByteLevel flag must propagate through Sequence.
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Sequence","pretokenizers":[)"
              R"({"type":"Split","pattern":{"Regex":"\\p{L}+"},)"
              R"("behavior":"Isolated","invert":false},)"
              R"({"type":"ByteLevel","add_prefix_space":false,)"
              R"("trim_offsets":false,"use_regex":true}]})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  EXPECT_TRUE(iree_any_bit_set(
      info_.flags, IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_BYTE_LEVEL));
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, IndependentSplitsPreserveLaterSpanBoundaries) {
  auto reader = reader_;
  reader.version = IREE_TOKENIZER_HUGGINGFACE_V2;
  iree::tokenizer::testing::ScopedSegmenter segmenter;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Sequence","pretokenizers":[
        {"type":"Split","pattern":{"Regex":{"pattern":"\\p{N}{1,3}","syntax":"fancy_regex"}}},
        {"type":"Split","pattern":{"Regex":{"pattern":"[一-龥]+","syntax":"oniguruma"}},"invert":true},
        {"type":"Split","pattern":{"Regex":{"pattern":"^.","syntax":"fancy_regex"}}}
      ]})"),
      &reader, segmenter.put(), &info_));
  // The final matcher sees a new start in every gap and isolated run.
  const auto input = IREE_SV("abc1²345一二三xy");
  const std::vector<std::string> spans = {"a", "bc", "1",    "²3", "4",
                                          "5", "一", "二三", "x",  "y"};
  iree::tokenizer::testing::TestWithAllChunkSizes(
      segmenter.get(), input, spans,
      /*expect_pending_after_process=*/true);
  iree::tokenizer::testing::TestLimitedOutputCapacity(segmenter.get(), input,
                                                      spans);
  iree::tokenizer::testing::TestZeroCapacityOutput(segmenter.get(), input);
  EXPECT_FALSE(iree_any_bit_set(
      info_.flags, IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_BYTE_LEVEL));
}

TEST_F(SegmenterJsonTest, OrderedSplitsKeepLookaheadInsideEachSpan) {
  auto reader = reader_;
  reader.version = IREE_TOKENIZER_HUGGINGFACE_V2;
  iree::tokenizer::testing::ScopedSegmenter segmenter;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Sequence","pretokenizers":[
        {"type":"Split","pattern":{"Regex":{"pattern":"\\p{N}{1,2}","syntax":"fancy_regex"}}},
        {"type":"Split","pattern":{"Regex":{"pattern":"[é·]+","syntax":"fancy_regex"}}},
        {"type":"Split","pattern":{"Regex":{"pattern":"[^\\p{L}\\s]?\\p{L}+|\\s+(?!\\S)|\\s+","syntax":"fancy_regex"}}}
      ]})"),
      &reader, segmenter.put(), &info_));
  // Both spaces are trailing. '3' cannot prefix 'b'. The last matcher
  // still subdivides the middle match, isolated from the surrounding words.
  const auto input = IREE_SV("go  2²3bé·éz");
  const std::vector<std::string> spans = {"go", "  ", "2²", "3",
                                          "b",  "é",  "·é", "z"};
  iree::tokenizer::testing::TestWithAllChunkSizes(
      segmenter.get(), input, spans, /*expect_pending_after_process=*/true);
  iree::tokenizer::testing::TestLimitedOutputCapacity(segmenter.get(), input,
                                                      spans);
}

TEST_F(SegmenterJsonTest, ConflictingMetaspaceMarkers) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      iree_tokenizer_huggingface_parse_segmenter(
          IREE_SV(R"({"type":"Sequence","pretokenizers":[)"
                  R"({"type":"Metaspace","replacement":"\u0000"},)"
                  R"({"type":"Sequence","pretokenizers":[)"
                  R"({"type":"Metaspace","replacement":"#"})"
                  R"(]}]})"),
          &reader_, &segmenter, &info_));
  EXPECT_EQ(segmenter, nullptr);
}

TEST_F(SegmenterJsonTest, LegacyFalseWithNeverPreservesMarker) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Metaspace","replacement":"\u0061",)"
              R"("add_prefix_space":false,"prepend_scheme":"never"})"),
      &reader_, &segmenter, &info_));
  EXPECT_EQ(info_.piece_normalizer.replacement, uint32_t{'a'});
  EXPECT_EQ(info_.piece_normalizer.prepend, IREE_TOKENIZER_PREPEND_NEVER);
  iree_tokenizer_segmenter_free(segmenter);
}

TEST_F(SegmenterJsonTest, MetaspacePrependDefault) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Metaspace","replacement":"\u2581","split":true})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  EXPECT_EQ(info_.piece_normalizer.prepend, IREE_TOKENIZER_PREPEND_ALWAYS);
  EXPECT_EQ(info_.piece_normalizer.whitespace,
            IREE_TOKENIZER_WHITESPACE_ONLY_SPACE);
  iree_tokenizer_segmenter_free(segmenter);
}

//===----------------------------------------------------------------------===//
// Whitespace Pre-Tokenizer
//===----------------------------------------------------------------------===//

TEST_F(SegmenterJsonTest, WhitespaceSeparatesWordAndSymbolRuns) {
  const auto input = IREE_SV("a_!?\u00a0b");
  for (bool split_words : {false, true}) {
    iree_tokenizer_segmenter_t* segmenter = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
        split_words ? IREE_SV(R"({"type":"Whitespace"})")
                    : IREE_SV(R"({"type":"WhitespaceSplit"})"),
        &reader_, &segmenter, &info_));
    EXPECT_TRUE(iree_any_bit_set(
        info_.flags,
        IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_WORD_LEVEL_SPLIT));
    const std::vector<std::string> expected =
        split_words ? std::vector<std::string>{"a_", "!?", "b"}
                    : std::vector<std::string>{"a_!?", "b"};
    iree::tokenizer::testing::TestWithAllChunkSizes(
        segmenter, input, expected,
        /*expect_pending_after_process=*/true);
    iree_tokenizer_segmenter_free(segmenter);
  }
}

TEST_F(SegmenterJsonTest, WhitespaceInSequence) {
  // Whitespace can be used as a child in Sequence.
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_segmenter(
      IREE_SV(R"({"type":"Sequence","pretokenizers":[)"
              R"({"type":"Whitespace"},)"
              R"({"type":"Punctuation"}]})"),
      &reader_, &segmenter, &info_));
  EXPECT_NE(segmenter, nullptr);
  iree_tokenizer_segmenter_free(segmenter);
}

//===----------------------------------------------------------------------===//
// Error Cases
//===----------------------------------------------------------------------===//

TEST_F(SegmenterJsonTest, UnsupportedPreTokenizerType) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED,
                        iree_tokenizer_huggingface_parse_segmenter(
                            IREE_SV(R"({"type":"SomeUnimplementedType"})"),
                            &reader_, &segmenter, &info_));
  EXPECT_EQ(segmenter, nullptr);
}

TEST_F(SegmenterJsonTest, MissingTypeField) {
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        iree_tokenizer_huggingface_parse_segmenter(
                            IREE_SV(R"({"not_type":"ByteLevel"})"), &reader_,
                            &segmenter, &info_));
  EXPECT_EQ(segmenter, nullptr);
}

}  // namespace
