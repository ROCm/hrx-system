// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string>
#include <utility>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"

namespace {

class TokenizerInputTokensTest : public ::testing::Test {
 protected:
  void SetUp() override {
    static constexpr char kJson[] = R"({
      "normalizer":{"type":"Lowercase"},
      "added_tokens":[
        {"id":10,"content":"<R>","single_word":false,"lstrip":false,
         "rstrip":false,"normalized":false,"special":true},
        {"id":11,"content":"<S>","single_word":false,"lstrip":true,
         "rstrip":true,"normalized":false,"special":true},
        {"id":12,"content":"<n>","single_word":false,"lstrip":false,
         "rstrip":false,"normalized":true,"special":true},
        {"id":13,"content":"<t>","single_word":false,"lstrip":true,
         "rstrip":true,"normalized":true,"special":true},
        {"id":14,"content":"ab","single_word":false,"lstrip":false,
         "rstrip":false,"normalized":false,"special":false},
        {"id":15,"content":"abé中","single_word":false,"lstrip":false,
         "rstrip":false,"normalized":false,"special":false},
        {"id":16,"content":"é🙂","single_word":false,"lstrip":false,
         "rstrip":false,"normalized":false,"special":false},
        {"id":17,"content":"qbéc","single_word":false,"lstrip":false,
         "rstrip":false,"normalized":false,"special":false},
        {"id":18,"content":"bé","single_word":false,"lstrip":false,
         "rstrip":false,"normalized":false,"special":false},
        {"id":19,"content":"bc","single_word":false,"lstrip":false,
         "rstrip":false,"normalized":true,"special":false},
        {"id":20,"content":"bc中","single_word":false,"lstrip":false,
         "rstrip":false,"normalized":true,"special":false},
        {"id":21,"content":"中a","single_word":false,"lstrip":false,
         "rstrip":false,"normalized":false,"special":false},
        {"id":22,"content":"abé中🙂","single_word":false,"lstrip":false,
         "rstrip":false,"normalized":false,"special":false}],
      "model":{"type":"BPE","vocab":{
        " ":0,"a":1,"b":2,"c":3,"<":4,">":5,"q":6,"é":7,"中":8,"🙂":9,
        "\u2003":23,"\t":24},
        "merges":[]}})";
    IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
        IREE_SV(kJson), iree_allocator_system(), &tokenizer_));
    iree_host_size_t state_size = 0;
    IREE_ASSERT_OK(
        iree_tokenizer_encode_state_calculate_size(tokenizer_, &state_size));
    state_storage_.resize(state_size);
    // The smallest legal transform buffer fits one four-byte character.
    transform_storage_.resize(8);
    IREE_ASSERT_OK(iree_tokenizer_encode_state_initialize(
        tokenizer_,
        iree_make_byte_span(state_storage_.data(), state_storage_.size()),
        iree_make_byte_span(transform_storage_.data(),
                            transform_storage_.size()),
        iree_tokenizer_offset_run_list_empty(), IREE_TOKENIZER_ENCODE_FLAG_NONE,
        iree_allocator_system(), &state_));
  }

  void TearDown() override {
    iree_tokenizer_encode_state_deinitialize(state_);
    iree_tokenizer_free(tokenizer_);
  }

  void Finalize(std::vector<int32_t>* tokens) {
    do {
      int32_t token = -1;
      iree_host_size_t count = 0;
      IREE_ASSERT_OK(iree_tokenizer_encode_state_finalize(
          state_, iree_tokenizer_make_token_output(&token, nullptr, nullptr, 1),
          &count));
      ASSERT_TRUE(count || !iree_tokenizer_encode_state_has_pending(state_));
      if (count) {
        tokens->push_back(token);
      }
    } while (iree_tokenizer_encode_state_has_pending(state_));
    EXPECT_FALSE(iree_tokenizer_encode_state_has_pending(state_));
  }

  // Immutable parsed tokenizer, owned until fixture teardown.
  iree_tokenizer_t* tokenizer_ = nullptr;
  // Stream state borrowing the storage below.
  iree_tokenizer_encode_state_t* state_ = nullptr;
  // Caller-owned pipeline state storage.
  std::vector<uint8_t> state_storage_;
  // Caller-owned initial storage for transformed bytes.
  std::vector<uint8_t> transform_storage_;
};

TEST_F(TokenizerInputTokensTest, AcceptedMatchWaitsForOutputCredit) {
  for (const auto& item :
       {std::make_pair("<R>", 10), std::make_pair("<N>", 12)}) {
    SCOPED_TRACE(item.first);
    IREE_ASSERT_OK(iree_tokenizer_encode_state_reset(
        state_, IREE_TOKENIZER_ENCODE_FLAG_NONE));
    int32_t output = -1;
    iree_host_size_t consumed = 0;
    iree_host_size_t count = 0;
    IREE_ASSERT_OK(iree_tokenizer_encode_state_feed(
        state_, iree_make_cstring_view(item.first),
        iree_tokenizer_make_token_output(&output, nullptr, nullptr, 0),
        &consumed, &count));
    EXPECT_EQ(consumed, 3u);
    EXPECT_EQ(count, 0u);
    EXPECT_EQ(output, -1);
    EXPECT_TRUE(iree_tokenizer_encode_state_has_pending(state_));

    // Finalization supplies the first output slot; no new input is necessary.
    std::vector<int32_t> tokens;
    Finalize(&tokens);
    EXPECT_EQ(tokens, (std::vector<int32_t>{item.second}));
  }
}

TEST_F(TokenizerInputTokensTest, OnlyUnambiguousLiteralRunsRepeat) {
  // The second "ab" and the second normalized "bc" have longer matches.
  std::string text = "ababé中BCBC中";
  std::vector<int32_t> expected = {14, 15, 19, 20};
  for (int i = 0; i < 19; ++i) {
    text += "<N>";
  }
  expected.insert(expected.end(), 19, 12);
  for (int i = 0; i < 23; ++i) {
    text += "é🙂";
  }
  expected.insert(expected.end(), 23, 16);
  text += "é<R>";
  expected.insert(expected.end(), {7, 10});

  std::vector<int32_t> ids(expected.size());
  iree_host_size_t count = 0;
  IREE_ASSERT_OK(iree_tokenizer_encode(
      tokenizer_, iree_make_string_view(text.data(), text.size()),
      IREE_TOKENIZER_ENCODE_FLAG_NONE,
      iree_tokenizer_make_token_output(ids.data(), nullptr, nullptr,
                                       ids.size()),
      iree_allocator_system(), &count));
  EXPECT_EQ(count, expected.size());
  EXPECT_EQ(ids, expected);
}

TEST_F(TokenizerInputTokensTest, RawPositionsSurviveDeferredMatches) {
  using Positions = std::vector<std::pair<uint64_t, uint64_t>>;
  Positions positions;
  iree_tokenizer_encode_state_observe_raw_tokens(
      state_,
      [](void* user_data, const iree_tokenizer_raw_token_run_t* run) {
        auto& positions = *static_cast<Positions*>(user_data);
        for (size_t i = 0; i < run->count; ++i) {
          positions.emplace_back(run->byte_offset + i * run->byte_length,
                                 run->token_offset + i);
        }
      },
      &positions);

  // "abé" is still a possible longer spelling. The next feed resolves
  // "ab" and recovers the retained "é" as part of the next token.
  std::vector<int32_t> tokens;
  for (const char* part : {"É<N>abé", "🙂é🙂 \u2003", "<S> ", " ab"}) {
    auto text = iree_make_cstring_view(part);
    while (text.size) {
      int32_t ids[2];
      iree_host_size_t consumed = 0, count = 0;
      IREE_ASSERT_OK(iree_tokenizer_encode_state_feed(
          state_, text,
          iree_tokenizer_make_token_output(ids, nullptr, nullptr, 2), &consumed,
          &count));
      ASSERT_TRUE(consumed || count);
      text = iree_string_view_remove_prefix(text, consumed);
      tokens.insert(tokens.end(), ids, ids + count);
    }
  }
  // The final "ab" only resolves at the end of input.
  Finalize(&tokens);
  EXPECT_EQ(tokens, (std::vector<int32_t>{7, 12, 14, 16, 16, 11, 14}));
  // Strips change the number of output tokens but never the byte origin.
  EXPECT_EQ(positions, (Positions{{5, 2}, {7, 3}, {13, 4}, {23, 5}, {28, 6}}));
}

TEST_F(TokenizerInputTokensTest,
       PartitionedMatchesPreserveOrderUnderShortCredit) {
  struct TestCase {
    // Full input, partitioned at every possible byte boundary below.
    const char* input;
    // Exact expected model and extracted-token IDs in input order.
    std::vector<int32_t> expected;
  } cases[] = {
      {"<R>", {10}},
      {"<R><S>", {10, 11}},
      {"<S><R>", {11, 10}},
      {"<R><S><S><R>", {10, 11, 11, 10}},
      {"a<R>b<S>c", {1, 10, 2, 11, 3}},
      {"<Q><R>", {4, 6, 5, 10}},
      {"<R><", {10, 4}},
      {"<N>", {12}},
      {"<N><T>", {12, 13}},
      {"<T><N>", {13, 12}},
      {"a<N>b<T>c", {1, 12, 2, 13, 3}},
      {"<N><R><T><S>", {12, 10, 13, 11}},
      {"É", {7}},
      {"中", {8}},
      {"🙂", {9}},
      {"aÉ<N>中<R>🙂b", {1, 7, 12, 8, 10, 9, 2}},
      // A run may end at any accepting prefix or continue past it.
      {"ab", {14}},
      {"abé", {14, 7}},
      {"abé中", {15}},
      {"abé中🙂", {22}},
      {"abé中ab", {15, 14}},
      // A later match can begin inside a rejected or overshot prefix.
      {"abé🙂", {14, 16}},
      {"qbé", {6, 18}},
      {"qbéab", {6, 18, 14}},
      {"qbéc", {17}},
      // A possible raw match pauses normalization. Only a confirmed raw
      // match ends the normalized span.
      {"BC", {19}},
      {"BC中", {20}},
      {"BC中a", {19, 21}},
      {"BC<R>中", {19, 10, 8}},
      {"BC中qbé", {20, 6, 18}},
      // Strips can cross feeds on either side, in either matching stage.
      {"a \u2003<S>\t b", {1, 11, 2}},
      {"a\t\u2003<T> \u2003c", {1, 13, 3}},
      // Unclaimed runs must retain their exact bytes and order.
      {" \t\u2003<R>\u2003\t ", {0, 24, 23, 10, 23, 24, 0}},
      {"a\t \u2003<", {1, 24, 0, 23, 4}},
  };
  for (const auto& item : cases) {
    const std::string text = item.input;
    SCOPED_TRACE(text);
    for (size_t split = 0; split <= text.size(); ++split) {
      SCOPED_TRACE(split);
      IREE_ASSERT_OK(iree_tokenizer_encode_state_reset(
          state_, IREE_TOKENIZER_ENCODE_FLAG_NONE));
      std::string input = text;
      std::vector<int32_t> tokens;
      size_t position = 0;
      for (size_t end : {split, input.size()}) {
        size_t capacity = 0;
        bool made_progress = true;
        while (made_progress) {
          int32_t output = 0;
          iree_host_size_t consumed = 0;
          iree_host_size_t count = 0;
          IREE_ASSERT_OK(iree_tokenizer_encode_state_feed(
              state_,
              iree_make_string_view(input.data() + position, end - position),
              iree_tokenizer_make_token_output(&output, nullptr, nullptr,
                                               capacity),
              &consumed, &count));
          // Once consumed, input belongs to the caller again. Matches which
          // span feeds must recover without reading those bytes.
          ASSERT_LE(consumed, end - position);
          input.replace(position, consumed, consumed, '?');
          position += consumed;
          if (count > 0) {
            tokens.push_back(output);
          }
          made_progress = consumed > 0 || count > 0 || capacity == 0;
          capacity = 1;
        }
      }
      EXPECT_EQ(position, input.size());
      Finalize(&tokens);
      EXPECT_EQ(tokens, item.expected);
    }
  }
}

TEST_F(TokenizerInputTokensTest, CompleteInputRejectsTruncatedUTF8) {
  std::vector<uint8_t> batch_state(state_storage_.size());
  std::vector<uint8_t> batch_transform(transform_storage_.size());
  for (const std::string codepoint : {"é", "中", "🙂"}) {
    for (size_t length = 1; length < codepoint.size(); ++length) {
      SCOPED_TRACE(codepoint);
      SCOPED_TRACE(length);
      int32_t output[16] = {};
      iree_tokenizer_token_output_t token_output =
          iree_tokenizer_make_token_output(output, nullptr, nullptr,
                                           IREE_ARRAYSIZE(output));
      iree_string_view_t input =
          iree_make_string_view(codepoint.data(), length);
      iree_host_size_t count = 0;
      IREE_EXPECT_STATUS_IS(
          IREE_STATUS_INVALID_ARGUMENT,
          iree_tokenizer_encode(tokenizer_, input,
                                IREE_TOKENIZER_ENCODE_FLAG_NONE, token_output,
                                iree_allocator_system(), &count));
      iree_tokenizer_encode_batch_item_t item = {
          .text = input,
          .output = token_output,
      };
      IREE_EXPECT_STATUS_IS(
          IREE_STATUS_INVALID_ARGUMENT,
          iree_tokenizer_encode_batch(
              tokenizer_, &item, 1, IREE_TOKENIZER_ENCODE_FLAG_NONE,
              iree_make_byte_span(batch_state.data(), batch_state.size()),
              iree_make_byte_span(batch_transform.data(),
                                  batch_transform.size()),
              iree_tokenizer_offset_run_list_empty(), iree_allocator_system()));
    }
  }
}

// A token beyond the writable region can still strip whitespace inside it.
// All of the input is in a single borrowed feed, including the right boundary.
TEST(TokenizerInputTokens, RawLookaheadAtWritableBoundary) {
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      IREE_SV(R"({"model":{"type":"BPE","merges":[],
        "vocab":{"a":0," ":1,"\u2003":2,"<":3,"m":4}},
        "added_tokens":[
          {"id":5,"content":"<m>","lstrip":true,"normalized":false,
           "rstrip":false,"special":true,"single_word":true},
          {"id":6,"content":"<n>","lstrip":false,"normalized":false,
           "rstrip":false,"special":true,"single_word":false}]})"),
      iree_allocator_system(), &tokenizer));
  iree_host_size_t state_size = 0;
  IREE_ASSERT_OK(
      iree_tokenizer_encode_state_calculate_size(tokenizer, &state_size));
  std::vector<uint8_t> storage(state_size);
  uint8_t transform[8] = {};
  auto check = [&](iree_string_view_t text, std::vector<int32_t> expected) {
    std::vector<int32_t> actual(text.size);
    iree_tokenizer_encode_batch_item_t item = {
        .text = text,
        .output = iree_tokenizer_make_token_output(actual.data(), nullptr,
                                                   nullptr, actual.size()),
    };
    IREE_ASSERT_OK(iree_tokenizer_encode_batch(
        tokenizer, &item, 1, IREE_TOKENIZER_ENCODE_FLAG_NONE,
        iree_make_byte_span(storage.data(), storage.size()),
        iree_make_byte_span(transform, sizeof(transform)),
        iree_tokenizer_offset_run_list_empty(), iree_allocator_null()));
    actual.resize(item.out_token_count);
    EXPECT_EQ(actual, expected);
  };
  // The first EM SPACE straddles the four writable bytes. The token
  // starts beyond even a full spelling of lookahead.
  check(IREE_SV("aa\u2003 \u2003 <m>"), {0, 0, 5});
  check(IREE_SV("aa\u2003 \u2003 <n>"), {0, 0, 2, 1, 2, 1, 6});
  // A rejected prefix stops a later token from stripping any earlier text.
  check(IREE_SV("aa\u2003 \u2003 <m <m>"), {0, 0, 2, 1, 2, 1, 3, 4, 5});
  iree_tokenizer_free(tokenizer);
}

TEST(TokenizerInputTokens, PassthroughPreservesRecoveredBytesAtEnd) {
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      IREE_SV(R"({"model":{"type":"BPE","merges":[],"byte_fallback":true,
        "vocab":{"a":0,"<0xF0>":1,"<0x9F>":2}},
        "added_tokens":[{"id":3,"content":"a🙂","single_word":false,
          "lstrip":false,"rstrip":false,"normalized":false,"special":true}]})"),
      iree_allocator_system(), &tokenizer));
  // With no Unicode normalizer, a byte fallback model can encode a truncated
  // sequence. Holding a possible raw token until EOF must preserve the bytes.
  for (auto flags : {IREE_TOKENIZER_ENCODE_FLAG_NONE,
                     IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING}) {
    int32_t tokens[3] = {};
    iree_host_size_t count = 0;
    IREE_EXPECT_OK(iree_tokenizer_encode(
        tokenizer, IREE_SV("a\xf0\x9f"), flags,
        iree_tokenizer_make_token_output(tokens, nullptr, nullptr, 3),
        iree_allocator_system(), &count));
    EXPECT_EQ(count, 3u);
    EXPECT_EQ(tokens[0], 0);
    EXPECT_EQ(tokens[1], 1);
    EXPECT_EQ(tokens[2], 2);
  }
  iree_tokenizer_free(tokenizer);
}

}  // namespace
