// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/model/wordpiece.h"

#include <string>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/model/model_test_util.h"

namespace iree::tokenizer {
namespace {

using testing::EncodeAndFinalize;
using testing::EncodeResult;
using testing::EncodeWithOffsetsAndFinalize;
using testing::ScopedModel;
using testing::ScopedModelState;
using testing::ScopedVocab;
using testing::ScopedVocabBuilder;
using testing::TestEncode;
using testing::TestLimitedOutputCapacity;

//===----------------------------------------------------------------------===//
// Test fixture for WordPiece model tests.
//===----------------------------------------------------------------------===//

class WordPieceModelTest : public ::testing::Test {
 protected:
  // Helper to create model from vocab builder with default settings.
  void CreateModel(ScopedVocabBuilder& builder,
                   iree_string_view_t prefix = IREE_SV("##"),
                   iree_host_size_t max_chars = 100) {
    vocab_ = ScopedVocab(builder.Build());
    iree_tokenizer_model_t* raw_model = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_wordpiece_model_allocate(
        vocab_.get(), prefix, max_chars, IREE_TOKENIZER_WORDPIECE_FLAG_NONE,
        iree_allocator_system(), &raw_model));
    model_ = ScopedModel(raw_model);
  }

  iree_tokenizer_model_t* model() { return model_.get(); }

 private:
  // Order matters: vocab_ destroyed after model_ (reverse declaration order).
  ScopedVocab vocab_;
  ScopedModel model_;
};

//===----------------------------------------------------------------------===//
// Lifecycle
//===----------------------------------------------------------------------===//

TEST_F(WordPieceModelTest, CreateAndDestroy) {
  ScopedVocabBuilder builder;
  builder.AddToken(0, "a");
  builder.AddToken(1, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 1);

  CreateModel(builder);
  EXPECT_NE(model(), nullptr);
}

TEST_F(WordPieceModelTest, UnlimitedWordsCommitOnlyAfterMatchingEntireWord) {
  ScopedVocabBuilder builder;
  builder.AddToken(0, "a");
  builder.AddToken(1, "##a");
  builder.AddToken(2, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 2);
  CreateModel(builder, IREE_SV("##"), IREE_HOST_SIZE_MAX);

  std::string word(101, 'a');
  std::vector<iree_tokenizer_token_id_t> expected(word.size(), 1);
  expected[0] = 0;
  TestLimitedOutputCapacity(model(), word, {{0, word.size()}}, expected);
  word += 'x';
  TestLimitedOutputCapacity(model(), word, {{0, word.size()}}, {2});
}

TEST_F(WordPieceModelTest, RequiresUnkToken) {
  ScopedVocabBuilder builder;
  builder.AddToken(0, "a");
  // No UNK token set.
  auto* vocab = builder.Build();
  iree_tokenizer_model_t* raw_model = nullptr;
  iree_status_t status = iree_tokenizer_wordpiece_model_allocate(
      vocab, IREE_SV("##"), 100, IREE_TOKENIZER_WORDPIECE_FLAG_NONE,
      iree_allocator_system(), &raw_model);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
  iree_tokenizer_vocab_free(vocab);
}

//===----------------------------------------------------------------------===//
// No-ops
//===----------------------------------------------------------------------===//

TEST_F(WordPieceModelTest, EmptySegment) {
  ScopedVocabBuilder builder;
  builder.AddToken(0, "a");
  builder.AddToken(1, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 1);

  CreateModel(builder);

  std::vector<iree_tokenizer_segment_t> segments = {{0, 0}};
  auto tokens = EncodeAndFinalize(model(), "", segments,
                                  /*expect_pending_after_encode=*/false);
  EXPECT_TRUE(tokens.empty());
}

//===----------------------------------------------------------------------===//
// Basic Functionality
//===----------------------------------------------------------------------===//

// All expectations verified against HuggingFace tokenizers library:
//   from tokenizers.models import WordPiece
//   model = WordPiece(vocab, unk_token="[UNK]",
//                     continuing_subword_prefix="##",
//                     max_input_chars_per_word=100)
//   model.tokenize(word)

TEST_F(WordPieceModelTest, SingleCharToken) {
  ScopedVocabBuilder builder;
  builder.AddToken(0, "a");
  builder.AddToken(1, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 1);

  CreateModel(builder);

  TestEncode(model(), "a", {0}, /*expect_pending_after_encode=*/false);
}

TEST_F(WordPieceModelTest, WholeWordMatch) {
  ScopedVocabBuilder builder;
  builder.AddToken(0, "hello");
  builder.AddToken(1, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 1);

  CreateModel(builder);

  TestEncode(model(), "hello", {0}, /*expect_pending_after_encode=*/false);
}

TEST_F(WordPieceModelTest, SubwordSplit) {
  // HuggingFace: "unaffable" -> ["un", "##aff", "##able"]
  ScopedVocabBuilder builder;
  builder.AddToken(0, "un");
  builder.AddToken(1, "##aff");
  builder.AddToken(2, "##able");
  builder.AddToken(3, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 3);

  CreateModel(builder);

  TestEncode(model(), "unaffable", {0, 1, 2},
             /*expect_pending_after_encode=*/false);
}

TEST_F(WordPieceModelTest, UnknownWord) {
  // Word not in vocab and no valid subword decomposition -> [UNK]
  ScopedVocabBuilder builder;
  builder.AddToken(0, "hello");
  builder.AddToken(1, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 1);

  CreateModel(builder);

  TestEncode(model(), "xyz", {1}, /*expect_pending_after_encode=*/false);
}

TEST_F(WordPieceModelTest, PartiallyUnknownWord) {
  // First subword matches but continuation fails -> entire word is [UNK].
  ScopedVocabBuilder builder;
  builder.AddToken(0, "hel");
  builder.AddToken(1, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 1);
  // No "##lo" token, so "hello" fails after matching "hel".

  CreateModel(builder);

  TestEncode(model(), "hello", {1}, /*expect_pending_after_encode=*/false);
}

TEST_F(WordPieceModelTest, MaxInputCharsPerWord) {
  // Word exceeding max_input_chars_per_word -> [UNK]
  ScopedVocabBuilder builder;
  builder.AddToken(0, "a");
  builder.AddToken(1, "##a");
  builder.AddToken(2, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 2);

  // Set max to 3 characters.
  CreateModel(builder, IREE_SV("##"), /*max_chars=*/3);

  // "aaaa" is 4 chars, exceeds max of 3 -> [UNK]
  TestEncode(model(), "aaaa", {2}, /*expect_pending_after_encode=*/false);

  // "aaa" is exactly 3 chars -> should tokenize normally.
  TestEncode(model(), "aaa", {0, 1, 1},
             /*expect_pending_after_encode=*/false);
}

TEST_F(WordPieceModelTest, VocabularyBoundAndSupplementalSpelling) {
  ScopedVocabBuilder builder;
  builder.AddToken(0, "é");
  builder.AddToken(1, "##é");
  builder.AddToken(2, "[UNK]");
  builder.AddToken(3, "éé", IREE_TOKENIZER_TOKEN_ATTR_ADDED_ONLY);
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 2);
  CreateModel(builder);

  // The longest spelling is five bytes, in the middle of the third é.
  // The two-character spelling belongs only to the added-token matcher.
  TestLimitedOutputCapacity(model(), "ééé", {{0, 6}}, {0, 1, 1});
}

TEST_F(WordPieceModelTest, GreedyLongestMatch) {
  // Greedy takes longest match at each position.
  ScopedVocabBuilder builder;
  builder.AddToken(0, "a");
  builder.AddToken(1, "ab");
  builder.AddToken(2, "##c");
  builder.AddToken(3, "##cd");
  builder.AddToken(4, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 4);

  CreateModel(builder);

  // "abcd": greedy picks "ab" (longest at pos 0), then "##cd" (longest at pos
  // 2).
  TestEncode(model(), "abcd", {1, 3}, /*expect_pending_after_encode=*/false);
}

TEST_F(WordPieceModelTest, AllSingleChars) {
  // Each character is its own token.
  ScopedVocabBuilder builder;
  builder.AddToken(0, "h");
  builder.AddToken(1, "##e");
  builder.AddToken(2, "##l");
  builder.AddToken(3, "##o");
  builder.AddToken(4, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 4);

  CreateModel(builder);

  TestEncode(model(), "hello", {0, 1, 2, 2, 3},
             /*expect_pending_after_encode=*/false);
}

//===----------------------------------------------------------------------===//
// Multi-segment Encoding
//===----------------------------------------------------------------------===//

TEST_F(WordPieceModelTest, MultipleSegments) {
  ScopedVocabBuilder builder;
  builder.AddToken(0, "hello");
  builder.AddToken(1, "world");
  builder.AddToken(2, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 2);

  CreateModel(builder);

  std::string text = "helloworld";
  std::vector<iree_tokenizer_segment_t> segments = {{0, 5}, {5, 10}};
  auto tokens = EncodeAndFinalize(model(), text, segments,
                                  /*expect_pending_after_encode=*/false);
  ASSERT_EQ(tokens.size(), 2u);
  EXPECT_EQ(tokens[0], 0);  // "hello"
  EXPECT_EQ(tokens[1], 1);  // "world"
}

TEST_F(WordPieceModelTest, MultipleSegmentsWithUnknown) {
  ScopedVocabBuilder builder;
  builder.AddToken(0, "hello");
  builder.AddToken(1, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 1);

  CreateModel(builder);

  std::string text = "helloxyz";
  std::vector<iree_tokenizer_segment_t> segments = {{0, 5}, {5, 8}};
  auto tokens = EncodeAndFinalize(model(), text, segments,
                                  /*expect_pending_after_encode=*/false);
  ASSERT_EQ(tokens.size(), 2u);
  EXPECT_EQ(tokens[0], 0);  // "hello"
  EXPECT_EQ(tokens[1], 1);  // "xyz" -> [UNK]
}

//===----------------------------------------------------------------------===//
// UTF-8 Handling
//===----------------------------------------------------------------------===//

TEST_F(WordPieceModelTest, MultibyteContinuationPrefix) {
  ScopedVocabBuilder builder;
  builder.AddToken(0, "caf");
  builder.AddToken(1, "▁é");
  builder.AddToken(2, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 2);
  CreateModel(builder, IREE_SV("▁"));

  // Only the two bytes of é come from the input.
  auto result = EncodeWithOffsetsAndFinalize(
      model(), "café", /*expect_pending_after_encode=*/false);
  EXPECT_EQ(result.tokens, (std::vector<int32_t>{0, 1}));
  ASSERT_EQ(result.offsets.size(), 2u);
  EXPECT_EQ(result.offsets[0].end, 3u);
  EXPECT_EQ(result.offsets[1].start, 3u);
  EXPECT_EQ(result.offsets[1].end, 5u);
}

TEST_F(WordPieceModelTest, MaxInputCharsCountsCharactersNotBytes) {
  // max_input_chars_per_word counts Unicode characters, not bytes.
  ScopedVocabBuilder builder;
  builder.AddToken(0, "é");
  builder.AddToken(1, "##水");
  builder.AddToken(2, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 2);

  // Max 2 characters.
  CreateModel(builder, IREE_SV("##"), /*max_chars=*/2);

  // The first two bytes of 水 decode individually to U+FFFD if treated
  // as final. The partial word can still fit the two-character limit.
  ScopedModelState state(model());
  auto word = IREE_SV("é水");
  iree_tokenizer_segment_t segment = {0, word.size - 1};
  auto segments = iree_tokenizer_make_segment_list(&segment, 1);
  segments.last_is_partial = true;
  int32_t ids[2];
  auto output = iree_tokenizer_make_token_output(ids, nullptr, nullptr, 2);
  size_t consumed = 0, count = 0;
  IREE_ASSERT_OK(iree_tokenizer_model_state_encode(
      state.get(), iree_make_const_byte_span(word.data, segment.end), segments,
      output, &consumed, &count));
  EXPECT_EQ(state.get()->input_position, 0u);
  EXPECT_EQ(count, 0u);
  segment.end = word.size;
  segments.last_is_partial = false;
  IREE_ASSERT_OK(iree_tokenizer_model_state_encode(
      state.get(), iree_make_const_byte_span(word.data, word.size), segments,
      output, &consumed, &count));
  ASSERT_EQ(count, 2u);
  EXPECT_EQ(ids[0], 0);
  EXPECT_EQ(ids[1], 1);

  // Three individually matchable characters still force a single unknown.
  TestEncode(model(), "é水水", {2},
             /*expect_pending_after_encode=*/false);
}

//===----------------------------------------------------------------------===//
// Offset Tracking
//===----------------------------------------------------------------------===//

TEST_F(WordPieceModelTest, OffsetsTrackBytePositions) {
  ScopedVocabBuilder builder;
  builder.AddToken(0, "un");
  builder.AddToken(1, "##aff");
  builder.AddToken(2, "##able");
  builder.AddToken(3, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 3);

  CreateModel(builder);

  auto result =
      EncodeWithOffsetsAndFinalize(model(), "unaffable",
                                   /*expect_pending_after_encode=*/false);
  ASSERT_EQ(result.tokens.size(), 3u);
  EXPECT_EQ(result.tokens[0], 0);  // "un"
  EXPECT_EQ(result.tokens[1], 1);  // "##aff"
  EXPECT_EQ(result.tokens[2], 2);  // "##able"

  // Offsets are byte positions in the input.
  ASSERT_EQ(result.offsets.size(), 3u);
  EXPECT_EQ(result.offsets[0].start, 0u);
  EXPECT_EQ(result.offsets[0].end, 2u);  // "un"
  EXPECT_EQ(result.offsets[1].start, 2u);
  EXPECT_EQ(result.offsets[1].end, 5u);  // "aff"
  EXPECT_EQ(result.offsets[2].start, 5u);
  EXPECT_EQ(result.offsets[2].end, 9u);  // "able"
}

TEST_F(WordPieceModelTest, LateMissWritesOnlyTheUnknownSpan) {
  ScopedVocabBuilder builder;
  builder.AddToken(0, "[UNK]");
  builder.AddToken(1, "x");
  builder.AddToken(2, "##y");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 0);
  CreateModel(builder);
  ScopedModelState state(model());
  iree_tokenizer_segment_t segment = {0, 3};
  int32_t ids[2];
  iree_tokenizer_offset_t offsets[2] = {{}, {SIZE_MAX, SIZE_MAX}};
  size_t consumed = 0, written = 0;
  IREE_ASSERT_OK(iree_tokenizer_model_state_encode(
      state.get(), iree_make_const_byte_span("xyz", 3),
      iree_tokenizer_make_segment_list(&segment, 1),
      iree_tokenizer_make_token_output(ids, offsets, nullptr, 2), &consumed,
      &written));
  EXPECT_EQ(consumed, 1u);
  ASSERT_EQ(written, 1u);
  EXPECT_EQ(ids[0], 0);
  EXPECT_EQ(offsets[0].start, 0u);
  EXPECT_EQ(offsets[0].end, 3u);
  // A subsequent raw added token leaves this slot as supplied by the caller.
  EXPECT_EQ(offsets[1].start, SIZE_MAX);
  EXPECT_EQ(offsets[1].end, SIZE_MAX);
}

//===----------------------------------------------------------------------===//
// Output Buffer Handling
//===----------------------------------------------------------------------===//

TEST_F(WordPieceModelTest, LimitedOutputCapacity) {
  ScopedVocabBuilder builder;
  builder.AddToken(0, "h");
  builder.AddToken(1, "##e");
  builder.AddToken(2, "##l");
  builder.AddToken(3, "##o");
  builder.AddToken(4, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 4);

  CreateModel(builder);

  std::vector<iree_tokenizer_segment_t> segments = {{0, 5}};
  TestLimitedOutputCapacity(model(), "hello", segments, {0, 1, 2, 2, 3});
}

TEST_F(WordPieceModelTest, LimitedOutputCapacityMultiSegment) {
  ScopedVocabBuilder builder;
  builder.AddToken(0, "a");
  builder.AddToken(1, "##b");
  builder.AddToken(2, "c");
  builder.AddToken(3, "##d");
  builder.AddToken(4, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 4);

  CreateModel(builder);

  std::vector<iree_tokenizer_segment_t> segments = {{0, 2}, {2, 4}};
  TestLimitedOutputCapacity(model(), "abcd", segments, {0, 1, 2, 3});
}

//===----------------------------------------------------------------------===//
// Custom Prefix
//===----------------------------------------------------------------------===//

TEST_F(WordPieceModelTest, EmptyPrefixUsesBareContinuation) {
  ScopedVocabBuilder builder;
  builder.AddToken(0, "caf");
  builder.AddToken(1, "é");
  builder.AddToken(2, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 2);
  ScopedVocab vocab(builder.Build());
  iree_tokenizer_model_t* raw_model = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_tokenizer_wordpiece_model_allocate(
                            vocab.get(), iree_make_string_view(nullptr, 1), 100,
                            IREE_TOKENIZER_WORDPIECE_FLAG_NONE,
                            iree_allocator_system(), &raw_model));
  ASSERT_EQ(raw_model, nullptr);
  for (auto prefix : {iree_string_view_empty(), IREE_SV("")}) {
    IREE_ASSERT_OK(iree_tokenizer_wordpiece_model_allocate(
        vocab.get(), prefix, 100, IREE_TOKENIZER_WORDPIECE_FLAG_NONE,
        iree_allocator_system(), &raw_model));
    ScopedModel model(raw_model);
    TestEncode(model.get(), "café", {0, 1},
               /*expect_pending_after_encode=*/false);
  }
}

TEST_F(WordPieceModelTest, LongerPrefix) {
  // Non-standard but valid prefix.
  ScopedVocabBuilder builder;
  builder.AddToken(0, "hel");
  builder.AddToken(1, "###lo");
  builder.AddToken(2, "[UNK]");
  builder.SetSpecialToken(IREE_TOKENIZER_SPECIAL_TOKEN_UNK, 2);

  CreateModel(builder, IREE_SV("###"));

  TestEncode(model(), "hello", {0, 1},
             /*expect_pending_after_encode=*/false);
}

}  // namespace
}  // namespace iree::tokenizer
