// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Exercises iree_tokenizer_query_vocab_table and
// iree_tokenizer_vocab_table_first_token_text across decoder families.

#include <cstdint>
#include <string>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/decoder/byte_fallback.h"
#include "iree/tokenizer/decoder/byte_level.h"
#include "iree/tokenizer/decoder/ctc.h"
#include "iree/tokenizer/decoder/metaspace.h"
#include "iree/tokenizer/decoder/sequence.h"
#include "iree/tokenizer/normalizer/lowercase.h"
#include "iree/tokenizer/tokenizer.h"
#include "iree/tokenizer/tokenizer_test_util.h"
#include "iree/tokenizer/vocab/vocab.h"

namespace iree::tokenizer {
namespace {

std::string SpanString(const iree_tokenizer_vocab_table_view_t& view,
                       int32_t token_id) {
  const uint32_t begin = view.offsets[token_id];
  const uint32_t end = view.offsets[token_id + 1];
  return std::string(reinterpret_cast<const char*>(view.data + begin),
                     end - begin);
}

bool BitSet(const uint8_t* bitmap, int32_t bit_index) {
  return (bitmap[bit_index / 8] & (1u << (bit_index % 8))) != 0;
}

bool IsRawToken(const iree_tokenizer_vocab_table_view_t& view, int32_t id) {
  if (!view.raw_bitmap) {
    return false;
  }
  const uint32_t bit = static_cast<uint32_t>(id) - view.raw_first_id;
  return bit < view.raw_id_span &&
         BitSet(view.raw_bitmap, static_cast<int32_t>(bit));
}

TEST(TokenizerVocabTableTest, NullTokenizerProducesEmptyView) {
  iree_tokenizer_vocab_table_view_t view;
  iree_tokenizer_query_vocab_table(nullptr, &view);
  EXPECT_FALSE(view.exact_predecoded);
  EXPECT_EQ(view.vocab_capacity, 0u);
  EXPECT_EQ(view.vocab, nullptr);
  EXPECT_EQ(view.raw_first_id, 0u);
  EXPECT_EQ(view.raw_id_span, 0u);
  EXPECT_EQ(view.raw_bitmap, nullptr);
  EXPECT_EQ(iree_tokenizer_vocab_table_first_token_text(nullptr, 0).size, 0u);
}

TEST(TokenizerVocabTableTest, ByteLevelPartialUtf8AndSpecialVsControl) {
  testing::ScopedVocabBuilder vocab_builder;
  // 0: ordinary ByteLevel space + "hi" (U+0120 = Ġ -> ' ')
  vocab_builder.AddToken(0, "\xC4\xA0hi");
  // 1: newline (U+010A = Ċ -> '\n')
  vocab_builder.AddToken(1, "\xC4\x8A");
  // 2: partial UTF-8 lead byte 0xC3 (U+00C3 = Ã)
  vocab_builder.AddToken(2, "\xC3\x83");
  // 3: special token (excluded by SKIP_SPECIAL_TOKENS)
  vocab_builder.AddToken(3, "<|eos|>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  // 4: control-only token (NOT excluded by SKIP_SPECIAL_TOKENS)
  vocab_builder.AddToken(4, "<ctrl>", IREE_TOKENIZER_TOKEN_ATTR_CONTROL);
  // Gap at ID 5, literal at ID 6 (tests unused slot + sparse capacity).
  vocab_builder.AddToken(6, "ok");

  auto vocab = vocab_builder.Build();
  testing::ScopedBuilder builder;
  iree_tokenizer_builder_set_segmenter(builder.get(),
                                       testing::CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(
      builder.get(), testing::CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(builder.get(), vocab.release());
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), &decoder));
  iree_tokenizer_builder_set_decoder(builder.get(), decoder);

  testing::TokenizerPtr tokenizer(testing::BuildTokenizer(builder.get()));
  iree_tokenizer_vocab_table_view_t view;
  iree_tokenizer_query_vocab_table(tokenizer.get(), &view);

  ASSERT_TRUE(view.exact_predecoded);
  EXPECT_FALSE(view.position_sensitive);
  EXPECT_TRUE(view.needs_byte_accumulator);
  EXPECT_EQ(view.vocab_capacity, 7u);
  ASSERT_NE(view.vocab, nullptr);
  ASSERT_NE(view.raw_bitmap, nullptr);
  EXPECT_GT(view.raw_id_span, 0u);

  EXPECT_EQ(SpanString(view, 0), " hi");
  EXPECT_FALSE(IsRawToken(view, 0));
  EXPECT_EQ(SpanString(view, 1), "\n");
  EXPECT_FALSE(IsRawToken(view, 1));
  EXPECT_EQ(SpanString(view, 2), std::string("\xC3", 1));
  EXPECT_TRUE(IsRawToken(view, 2));

  EXPECT_TRUE(iree_any_bit_set(iree_tokenizer_vocab_token_attrs(view.vocab, 3),
                               IREE_TOKENIZER_TOKEN_ATTR_SPECIAL));
  EXPECT_FALSE(iree_any_bit_set(iree_tokenizer_vocab_token_attrs(view.vocab, 4),
                                IREE_TOKENIZER_TOKEN_ATTR_SPECIAL));
  EXPECT_TRUE(iree_any_bit_set(iree_tokenizer_vocab_token_attrs(view.vocab, 5),
                               IREE_TOKENIZER_TOKEN_ATTR_UNUSED));
  EXPECT_EQ(SpanString(view, 5), "");
  EXPECT_EQ(SpanString(view, 6), "ok");
  // Position-independent first_token_text matches ordinary span.
  iree_string_view_t first_0 =
      iree_tokenizer_vocab_table_first_token_text(tokenizer.get(), 0);
  EXPECT_EQ(std::string(first_0.data, first_0.size), " hi");
}

TEST(TokenizerVocabTableTest, MetaspaceFirstTokensAndByteFallbackGaps) {
  testing::ScopedVocabBuilder vocab_builder;
  vocab_builder.AddToken(0, "▁");       // pos0 "", ordinary " "
  vocab_builder.AddToken(1, "▁hello");  // pos0 "hello", ordinary " hello"
  // Contiguous ByteFallback range with a literal non-byte token gap at ID 4.
  vocab_builder.AddToken(2, "<0x00>");
  vocab_builder.AddToken(3, "<0x20>");
  vocab_builder.AddToken(4, "\t");
  vocab_builder.AddToken(5, "<0xC2>");
  vocab_builder.AddToken(6, "<0xB3>");
  vocab_builder.AddToken(7, "<0xFF>");

  auto vocab = vocab_builder.Build();
  testing::ScopedBuilder builder;
  iree_tokenizer_builder_set_segmenter(builder.get(),
                                       testing::CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(
      builder.get(), testing::CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(builder.get(), vocab.release());

  iree_tokenizer_decoder_t* metaspace = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_metaspace_allocate(
      0x2581u, IREE_TOKENIZER_DECODER_METASPACE_PREPEND_ALWAYS,
      iree_allocator_system(), &metaspace));
  iree_tokenizer_decoder_t* byte_fallback = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_fallback_allocate(
      iree_allocator_system(), &byte_fallback));
  iree_tokenizer_decoder_t* children[] = {metaspace, byte_fallback};
  iree_tokenizer_decoder_t* seq = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_sequence_allocate(
      children, IREE_ARRAYSIZE(children), iree_allocator_system(), &seq));
  iree_tokenizer_builder_set_decoder(builder.get(), seq);

  testing::TokenizerPtr tokenizer(testing::BuildTokenizer(builder.get()));
  iree_tokenizer_vocab_table_view_t view;
  iree_tokenizer_query_vocab_table(tokenizer.get(), &view);

  ASSERT_TRUE(view.exact_predecoded);
  EXPECT_TRUE(view.position_sensitive);
  EXPECT_TRUE(view.needs_byte_accumulator);
  ASSERT_NE(view.raw_bitmap, nullptr);
  EXPECT_EQ(view.raw_first_id, 2u);
  EXPECT_EQ(view.raw_id_span, 6u);

  EXPECT_TRUE(IsRawToken(view, 2));   // ID 2 (<0x00>)
  EXPECT_TRUE(IsRawToken(view, 3));   // ID 3 (<0x20>)
  EXPECT_FALSE(IsRawToken(view, 4));  // ID 4 (\t gap)
  EXPECT_TRUE(IsRawToken(view, 5));   // ID 5 (<0xC2>)
  EXPECT_TRUE(IsRawToken(view, 6));   // ID 6 (<0xB3>)
  EXPECT_TRUE(IsRawToken(view, 7));   // ID 7 (<0xFF>)

  EXPECT_EQ(SpanString(view, 0), " ");
  EXPECT_EQ(SpanString(view, 1), " hello");
  EXPECT_EQ(SpanString(view, 2), std::string("\x00", 1));
  EXPECT_EQ(SpanString(view, 3), " ");
  EXPECT_EQ(SpanString(view, 4), "\t");
  EXPECT_EQ(SpanString(view, 7), std::string("\xFF", 1));

  iree_string_view_t first_space =
      iree_tokenizer_vocab_table_first_token_text(tokenizer.get(), 0);
  EXPECT_EQ(std::string(first_space.data, first_space.size), "");
  iree_string_view_t first_word =
      iree_tokenizer_vocab_table_first_token_text(tokenizer.get(), 1);
  EXPECT_EQ(std::string(first_word.data, first_word.size), "hello");
  iree_string_view_t first_raw =
      iree_tokenizer_vocab_table_first_token_text(tokenizer.get(), 2);
  EXPECT_EQ(std::string(first_raw.data, first_raw.size),
            std::string("\x00", 1));
}

TEST(TokenizerVocabTableTest, DecodeTransformDisablesExactPredecoded) {
  testing::ScopedVocabBuilder vocab_builder;
  vocab_builder.AddToken(0, "Hello");
  auto vocab = vocab_builder.Build();

  testing::ScopedBuilder builder;
  iree_tokenizer_builder_set_segmenter(builder.get(),
                                       testing::CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(
      builder.get(), testing::CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(builder.get(), vocab.release());
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), &decoder));
  iree_tokenizer_builder_set_decoder(builder.get(), decoder);
  iree_tokenizer_normalizer_t* transform = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_normalizer_lowercase_allocate(
      iree_allocator_system(), &transform));
  iree_tokenizer_builder_set_decode_transform(builder.get(), transform);

  testing::TokenizerPtr tokenizer(testing::BuildTokenizer(builder.get()));
  iree_tokenizer_vocab_table_view_t view;
  iree_tokenizer_query_vocab_table(tokenizer.get(), &view);

  EXPECT_FALSE(view.exact_predecoded);
  EXPECT_EQ(view.vocab_capacity, 1u);
  EXPECT_EQ(view.offsets, nullptr);
  EXPECT_EQ(
      iree_tokenizer_vocab_table_first_token_text(tokenizer.get(), 0).size, 0u);
}

TEST(TokenizerVocabTableTest, StatefulDecoderDisablesExactPredecoded) {
  testing::ScopedVocabBuilder vocab_builder;
  vocab_builder.AddToken(0, "<pad>");
  vocab_builder.AddToken(1, "h");
  auto vocab = vocab_builder.Build();

  testing::ScopedBuilder builder;
  iree_tokenizer_builder_set_segmenter(builder.get(),
                                       testing::CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(
      builder.get(), testing::CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(builder.get(), vocab.release());
  iree_tokenizer_decoder_t* ctc = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_ctc_allocate(
      IREE_SV("<pad>"), IREE_SV("|"), false, iree_allocator_system(), &ctc));
  iree_tokenizer_builder_set_decoder(builder.get(), ctc);

  testing::TokenizerPtr tokenizer(testing::BuildTokenizer(builder.get()));
  iree_tokenizer_vocab_table_view_t view;
  iree_tokenizer_query_vocab_table(tokenizer.get(), &view);

  EXPECT_FALSE(view.exact_predecoded);
  EXPECT_EQ(view.vocab_capacity, 2u);
  EXPECT_EQ(view.offsets, nullptr);
}

}  // namespace
}  // namespace iree::tokenizer
