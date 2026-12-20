// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <array>
#include <memory>
#include <string>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "iree/tokenizer/model.h"
#include "iree/tokenizer/tokenizer.h"
#include "iree/tokenizer/tokenizer_test_util.h"

namespace {

struct ModelCase {
  // Serialized model; every case uses identity normalization.
  const char* model;
  // Expected IDs for an initial "a", a continuation "a", and "é".
  std::array<int32_t, 3> ids;
};

const ModelCase kModels[] = {
    {R"({"type":"BPE","vocab":{"a":0,"é":1},"merges":[]})", {0, 0, 1}},
    {R"({"type":"Unigram","unk_id":0,"vocab":[["<unk>",0],["a",-1],["é",-1]]})",
     {1, 1, 2}},
    {R"({"type":"WordPiece","unk_token":"[UNK]","vocab":{"[UNK]":0,"a":1,"##a":2,"é":3}})",
     {1, 2, 3}},
};

// Collects the actual stream while input arrivals and output credit vary
// independently. An incomplete UTF-8 suffix stays offered until more arrives.
void ExpectStreamingOffsets(iree_tokenizer_encode_state_t* state,
                            const ModelCase& model, size_t input_width,
                            size_t output_capacity) {
  std::string text;
  std::vector<int32_t> expected_ids;
  std::vector<iree_tokenizer_offset_t> expected_offsets;
  for (int i = 0; i < 16; ++i) {
    // First reclaim a prefix of the 16-byte window. Then present one word
    // wider than the window beginning at logical byte 30.
    int word_length = i == 5 ? 19 : 2;
    for (int j = 0; j < word_length; ++j) {
      expected_ids.push_back(model.ids[j == 0 ? 0 : 1]);
      expected_offsets.push_back({text.size(), text.size() + 1});
      text += 'a';
    }
    expected_ids.push_back(model.ids[2]);
    expected_offsets.push_back({text.size() + 1, text.size() + 3});
    text += " é ";
  }
  std::array<int32_t, 8> tokens;
  std::array<iree_tokenizer_offset_t, 8> offsets;
  auto output = iree_tokenizer_make_token_output(tokens.data(), offsets.data(),
                                                 nullptr, output_capacity);
  auto no_credit_output = output;
  no_credit_output.capacity = 0;
  std::vector<int32_t> actual_ids;
  std::vector<iree_tokenizer_offset_t> actual_offsets;
  size_t position = 0;
  size_t available = 0;
  while (position < text.size()) {
    available = std::min(text.size(), available + input_width);
    while (position < available) {
      auto input =
          iree_make_string_view(text.data() + position, available - position);
      // With no output credit, accepted input stays owned by the encoder.
      iree_host_size_t consumed = 0, count = 0;
      IREE_ASSERT_OK(iree_tokenizer_encode_state_feed(
          state, input, no_credit_output, &consumed, &count));
      ASSERT_EQ(count, 0u);
      ASSERT_LE(consumed, input.size);
      size_t buffered = consumed;
      position += consumed;
      input =
          iree_make_string_view(text.data() + position, available - position);
      IREE_ASSERT_OK(iree_tokenizer_encode_state_feed(state, input, output,
                                                      &consumed, &count));
      actual_ids.insert(actual_ids.end(), tokens.begin(),
                        tokens.begin() + count);
      actual_offsets.insert(actual_offsets.end(), offsets.begin(),
                            offsets.begin() + count);
      position += consumed;
      if (!buffered && !consumed && !count) {
        ASSERT_LT(available, text.size());
        break;
      }
    }
  }
  do {
    iree_host_size_t count = 0;
    IREE_ASSERT_OK(
        iree_tokenizer_encode_state_finalize(state, no_credit_output, &count));
    ASSERT_EQ(count, 0u);
    IREE_ASSERT_OK(iree_tokenizer_encode_state_finalize(state, output, &count));
    actual_ids.insert(actual_ids.end(), tokens.begin(), tokens.begin() + count);
    actual_offsets.insert(actual_offsets.end(), offsets.begin(),
                          offsets.begin() + count);
  } while (iree_tokenizer_encode_state_has_pending(state));
  EXPECT_EQ(actual_ids, expected_ids);
  ASSERT_EQ(actual_offsets.size(), expected_offsets.size());
  for (size_t i = 0; i < expected_offsets.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(actual_offsets[i].start, expected_offsets[i].start);
    EXPECT_EQ(actual_offsets[i].end, expected_offsets[i].end);
  }
}

TEST(TokenizerOffsetsTest, LogicalPositionsSurviveReclamationGrowthAndReset) {
  for (const auto& model : kModels) {
    SCOPED_TRACE(model.model);
    std::string json = std::string("{\"model\":") + model.model +
                       R"(,"pre_tokenizer":{"type":"WhitespaceSplit"}})";
    iree_tokenizer_t* tokenizer = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
        iree_make_string_view(json.data(), json.size()),
        iree_allocator_system(), &tokenizer));
    iree::tokenizer::testing::TokenizerPtr owner(tokenizer);
    auto flags = IREE_TOKENIZER_ENCODE_FLAG_TRACK_OFFSETS;
    IREE_ASSERT_OK_AND_ASSIGN(
        auto storage, iree::tokenizer::testing::EncodeStateStorage::Allocate(
                          tokenizer, 32, 64, flags));
    auto* state = storage.state();
    for (size_t input_width : {1, 7, 31}) {
      for (size_t output_capacity : {1, 3, 8}) {
        SCOPED_TRACE(input_width);
        SCOPED_TRACE(output_capacity);
        IREE_ASSERT_OK(iree_tokenizer_encode_state_reset(state, flags));
        ExpectStreamingOffsets(state, model, input_width, output_capacity);
      }
    }
  }
}

TEST(TokenizerOffsetsTest, ModelRetainsOffsetsAcrossBufferRelocation) {
  for (const auto& model : kModels) {
    SCOPED_TRACE(model.model);
    std::string json = std::string("{\"model\":") + model.model + "}";
    iree_tokenizer_builder_t builder;
    iree_tokenizer_builder_initialize(iree_allocator_system(), &builder);
    IREE_ASSERT_OK(iree_tokenizer_parse_huggingface_json(
        iree_make_string_view(json.data(), json.size()), &builder));
    std::unique_ptr<iree_tokenizer_builder_t,
                    decltype(&iree_tokenizer_builder_deinitialize)>
        builder_owner(&builder, iree_tokenizer_builder_deinitialize);
    std::vector<uint8_t> storage(
        iree_tokenizer_model_state_size(builder.model));
    iree_tokenizer_model_state_t* state = nullptr;
    iree_tokenizer_model_state_initialize(builder.model, storage.data(),
                                          iree_allocator_system(), &state);
    std::unique_ptr<iree_tokenizer_model_state_t,
                    decltype(&iree_tokenizer_model_state_deinitialize)>
        state_owner(state, iree_tokenizer_model_state_deinitialize);
    iree_tokenizer_segment_t segment = {4096, 4098};
    auto segments = iree_tokenizer_make_segment_list(&segment, 1);
    const char* buffers[] = {"xaa", "zzzaa"};
    const size_t origins[] = {4095, 4093};
    for (size_t i = 0; i < 2; ++i) {
      segments.buffer_offset = origins[i];
      auto buffer = iree_make_cstring_view(buffers[i]);
      int32_t token = -1;
      iree_tokenizer_offset_t offset = {};
      iree_host_size_t consumed = 0, count = 0;
      IREE_ASSERT_OK(iree_tokenizer_model_state_encode(
          state, iree_make_const_byte_span(buffer.data, buffer.size), segments,
          iree_tokenizer_make_token_output(&token, &offset, nullptr, 1),
          &consumed, &count));
      ASSERT_EQ(count, 1u);
      EXPECT_EQ(token, model.ids[i]);
      EXPECT_EQ(offset.start, 4096u + i);
      EXPECT_EQ(offset.end, 4097u + i);
      EXPECT_EQ(consumed, i == 1 ? 1u : 0u);
    }
  }
}

TEST(TokenizerOffsetsTest, UnigramReclaimsAnOpenWordInCallerStorage) {
  auto json = IREE_SV(R"({
    "model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0],["éa",-1]]},
    "pre_tokenizer":{"type":"WhitespaceSplit"},
    "added_tokens":[{"id":2,"content":"<s>","normalized":true,"special":true,
                     "single_word":false,"lstrip":false,"rstrip":false}]
  })");
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      json, iree_allocator_system(), &tokenizer));
  iree::tokenizer::testing::TokenizerPtr owner(tokenizer);
  auto flags = IREE_TOKENIZER_ENCODE_FLAG_TRACK_OFFSETS;
  IREE_ASSERT_OK_AND_ASSIGN(
      auto storage, iree::tokenizer::testing::EncodeStateStorage::Allocate(
                        tokenizer, 16, 0, flags, iree_allocator_null()));
  auto input = IREE_SV("éaéaéaéaéaéa<s>éa ");
  int32_t token = -1;
  iree_tokenizer_offset_t offset;
  auto output = iree_tokenizer_make_token_output(&token, &offset, nullptr, 1);
  size_t consumed = 0, count = 0;
  // Deliver one piece before seeing the word boundary. Cancel while the
  // first borrowed prefix (ending inside the third 'é') is still queued.
  IREE_ASSERT_OK(iree_tokenizer_encode_state_feed(storage.state(), input,
                                                  output, &consumed, &count));
  ASSERT_EQ(count, 1u);
  EXPECT_EQ(token, 1);
  EXPECT_LT(consumed, 18u);
  IREE_ASSERT_OK(iree_tokenizer_encode_state_reset(storage.state(), flags));
  // Replay with one slot at a time. The added token must follow every
  // preceding piece, and the next word starts at its logical byte offset.
  for (size_t i = 0; i < 8; ++i) {
    IREE_ASSERT_OK(iree_tokenizer_encode_state_feed(storage.state(), input,
                                                    output, &consumed, &count));
    input = iree_string_view_remove_prefix(input, consumed);
    ASSERT_EQ(count, 1u);
    EXPECT_EQ(token, i == 6 ? 2 : 1);
    if (i != 6) {
      EXPECT_EQ(offset.start, 3 * i);
      EXPECT_EQ(offset.end, 3 * i + 3);
    }
  }
  EXPECT_EQ(input.size, 0u);
  IREE_ASSERT_OK(
      iree_tokenizer_encode_state_finalize(storage.state(), output, &count));
  EXPECT_EQ(count, 0u);
  EXPECT_FALSE(iree_tokenizer_encode_state_has_pending(storage.state()));
}

TEST(TokenizerOffsetsTest, OverlongWordsKeepTheirOriginalSpan) {
  for (const char* model :
       {R"("type":"WordLevel")",
        R"("type":"WordPiece","max_input_chars_per_word":2)"}) {
    SCOPED_TRACE(model);
    std::string json =
        std::string(
            R"({"pre_tokenizer":{"type":"WhitespaceSplit"},"model":{)") +
        model + R"(,"unk_token":"?","vocab":{"?":0,"a":1}}})";
    iree_tokenizer_t* tokenizer = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
        iree_make_cstring_view(json.c_str()), iree_allocator_system(),
        &tokenizer));
    iree::tokenizer::testing::TokenizerPtr owner(tokenizer);
    auto flags = IREE_TOKENIZER_ENCODE_FLAG_TRACK_OFFSETS;
    IREE_ASSERT_OK_AND_ASSIGN(
        auto storage, iree::tokenizer::testing::EncodeStateStorage::Allocate(
                          tokenizer, 16, 0, flags, iree_allocator_null()));
    int32_t id;
    iree_tokenizer_offset_t span;
    auto output = iree_tokenizer_make_token_output(&id, &span, nullptr, 1);
    size_t consumed = 0, count = 0;
    // Cancel after releasing bytes but before learning the word's end.
    auto word = IREE_SV("aaaaaaaaaaaaaaaaa");
    IREE_ASSERT_OK(iree_tokenizer_encode_state_feed(storage.state(), word,
                                                    output, &consumed, &count));
    EXPECT_EQ(consumed, word.size);
    EXPECT_EQ(count, 0u);
    IREE_ASSERT_OK(iree_tokenizer_encode_state_reset(storage.state(), flags));

    // One ID per call. The last 'a' of the long word could match alone.
    auto text = IREE_SV("a aaaaaaaaaaaaaaaaa a ");
    const iree_tokenizer_offset_t expected[] = {{0, 1}, {2, 19}, {20, 21}};
    for (const auto& range : expected) {
      IREE_ASSERT_OK(iree_tokenizer_encode_state_feed(
          storage.state(), text, output, &consumed, &count));
      text = iree_string_view_remove_prefix(text, consumed);
      ASSERT_EQ(count, 1u);
      EXPECT_EQ(id, range.start == 2 ? 0 : 1);
      EXPECT_EQ(span.start, range.start);
      EXPECT_EQ(span.end, range.end);
    }
    EXPECT_EQ(text.size, 0u);
    IREE_ASSERT_OK(
        iree_tokenizer_encode_state_finalize(storage.state(), output, &count));
    EXPECT_EQ(count, 0u);
  }
}

TEST(TokenizerOffsetsTest, UnresolvedUnigramPathOutlivesInitialBuffer) {
  auto json = IREE_SV(R"({"model":{"type":"Unigram","unk_id":0,
    "byte_fallback":false,"vocab":[["<unk>",0],["a",-1],["aa",-1.5]]}})");
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      json, iree_allocator_system(), &tokenizer));
  std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> owner(
      tokenizer, iree_tokenizer_free);
  IREE_ASSERT_OK_AND_ASSIGN(
      auto storage, iree::tokenizer::testing::EncodeStateStorage::Allocate(
                        tokenizer, 16, 0, IREE_TOKENIZER_ENCODE_FLAG_NONE));
  std::string text(257, 'a');
  size_t position = 0, tokens = 0;
  int32_t token = -1;
  iree_tokenizer_offset_t offset = {};
  auto output = iree_tokenizer_make_token_output(&token, &offset, nullptr, 1);
  while (position < text.size()) {
    size_t consumed = 0, count = 0;
    IREE_ASSERT_OK(iree_tokenizer_encode_state_feed(
        storage.state(),
        iree_make_string_view(text.data() + position, text.size() - position),
        output, &consumed, &count));
    ASSERT_GT(consumed, 0u);
    EXPECT_EQ(count, 0u);
    position += consumed;
  }
  do {
    size_t count = 0;
    IREE_ASSERT_OK(
        iree_tokenizer_encode_state_finalize(storage.state(), output, &count));
    if (count) {
      EXPECT_EQ(token, tokens == 0 ? 1 : 2);
      EXPECT_EQ(offset.start, tokens == 0 ? 0 : tokens * 2 - 1);
      EXPECT_EQ(offset.end, tokens * 2 + 1);
      ++tokens;
    }
  } while (iree_tokenizer_encode_state_has_pending(storage.state()));
  EXPECT_EQ(tokens, 129u);
}

}  // namespace
