// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Tests the public decode API, including table construction, vocabulary lookup
// and state retained across feeds. Tests in decoder/ exercise the transforms
// on token strings in isolation.
//
// When comparing an ID sequence with Hugging Face, specify the skip policy.
// The default decode flags here include special tokens.
//
//   from tokenizers import Tokenizer
//   tok = Tokenizer.from_file("tokenizer.json")
//   tok.decode(ids, skip_special_tokens=False)

#include <initializer_list>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/decoder/byte_fallback.h"
#include "iree/tokenizer/decoder/byte_level.h"
#include "iree/tokenizer/decoder/ctc.h"
#include "iree/tokenizer/decoder/metaspace.h"
#include "iree/tokenizer/decoder/replace.h"
#include "iree/tokenizer/decoder/sequence.h"
#include "iree/tokenizer/decoder/wordpiece.h"
#include "iree/tokenizer/tokenizer.h"
#include "iree/tokenizer/tokenizer_test_util.h"

namespace iree {
namespace tokenizer {
namespace {

using testing::CreateBPEModelIgnoreMerges;
using testing::DecodeStateStorage;
using testing::ScopedBuilder;
using testing::ScopedVocab;
using testing::ScopedVocabBuilder;
using testing::TokenizerPtr;

ScopedVocab MakeVocab(std::initializer_list<const char*> tokens) {
  ScopedVocabBuilder builder;
  int32_t id = 0;
  for (const char* token : tokens) {
    builder.AddToken(id++, token);
  }
  return builder.Build();
}

TokenizerPtr BuildForDecode(ScopedVocab vocab,
                            iree_tokenizer_decoder_t* decoder,
                            iree_tokenizer_normalizer_t* transform = nullptr,
                            iree_host_size_t string_batch_size = 0) {
  ScopedBuilder builder;
  iree_tokenizer_builder_set_model(builder.get(),
                                   CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(builder.get(), vocab.release());
  iree_tokenizer_builder_set_decoder(builder.get(), decoder);
  iree_tokenizer_builder_set_decode_transform(builder.get(), transform);
  if (string_batch_size) {
    iree_tokenizer_builder_set_string_batch_size(builder.get(),
                                                 string_batch_size);
  }
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_CHECK_OK(iree_tokenizer_builder_build(builder.get(), &tokenizer));
  return TokenizerPtr(tokenizer);
}

iree_tokenizer_decoder_t* ByteLevel() {
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_CHECK_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), &decoder));
  return decoder;
}

iree_tokenizer_decoder_t* Metaspace(
    iree_tokenizer_decoder_metaspace_prepend_scheme_t scheme =
        IREE_TOKENIZER_DECODER_METASPACE_PREPEND_ALWAYS) {
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_CHECK_OK(iree_tokenizer_decoder_metaspace_allocate(
      0x2581, scheme, iree_allocator_system(), &decoder));
  return decoder;
}

iree_tokenizer_decoder_t* Ctc(bool cleanup) {
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_CHECK_OK(iree_tokenizer_decoder_ctc_allocate(
      IREE_SV("<pad>"), IREE_SV("|"), cleanup, iree_allocator_system(),
      &decoder));
  return decoder;
}

iree_tokenizer_decoder_t* Sequence(iree_tokenizer_decoder_t* first,
                                   iree_tokenizer_decoder_t* second) {
  iree_tokenizer_decoder_t* children[] = {first, second};
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_CHECK_OK(iree_tokenizer_decoder_sequence_allocate(
      children, IREE_ARRAYSIZE(children), iree_allocator_system(), &decoder));
  return decoder;
}

void ExpectDecode(
    const TokenizerPtr& tokenizer, const std::vector<int32_t>& ids,
    const char* expected,
    iree_tokenizer_decode_flags_t flags = IREE_TOKENIZER_DECODE_FLAG_NONE) {
  SCOPED_TRACE(::testing::PrintToString(ids));
  IREE_ASSERT_OK_AND_ASSIGN(std::string text,
                            testing::Decode(tokenizer.get(), ids, flags));
  EXPECT_EQ(text, expected);
}

//===----------------------------------------------------------------------===//
// Stateful Decoders
//===----------------------------------------------------------------------===//

class TokenizerStatefulDecodeTest : public ::testing::Test {
 protected:
  // CTC retains the current run of repeated tokens until a change or EOF.
  TokenizerPtr tokenizer = BuildForDecode(
      MakeVocab({"a", "b", "|", "<pad>", "é", "🦜"}), Ctc(/*cleanup=*/true));
};

TEST_F(TokenizerStatefulDecodeTest, CompleteOutputAtEveryCapacity) {
  struct Case {
    // Complete sequence, including repeated CTC alignment IDs.
    std::vector<int32_t> ids;
    // Exact output after deduplication and delimiter replacement.
    std::string expected;
  };
  const Case cases[] = {{{}, ""},
                        {{3, 3}, ""},
                        {{0, 0, 2, 1, 1}, "a b"},
                        {{4, 4, 2, 5, 5}, "é 🦜"},
                        {std::vector<int32_t>(300, 0), "a"}};
  for (const auto& test : cases) {
    for (size_t capacity = 0; capacity <= test.expected.size() + 2;
         ++capacity) {
      SCOPED_TRACE(::testing::Message()
                   << "expected=" << test.expected << " capacity=" << capacity);
      char output[32] = {};
      iree_host_size_t written = 0;
      auto status = iree_tokenizer_decode(
          tokenizer.get(), {test.ids.size(), test.ids.data()},
          IREE_TOKENIZER_DECODE_FLAG_NONE, {output, capacity},
          iree_allocator_system(), &written);
      if (capacity < test.expected.size()) {
        IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
        EXPECT_EQ(written, 0u);
      } else {
        IREE_ASSERT_OK(status);
        EXPECT_EQ(std::string(output, written), test.expected);
      }
    }
  }
}

TEST_F(TokenizerStatefulDecodeTest, FinalizeDrainsQueuedStringsAndResumes) {
  const int32_t ids[] = {0, 0, 2, 1, 1, 2, 4, 4, 2, 5, 5};
  const std::string expected = "a b é 🦜";
  IREE_ASSERT_OK_AND_ASSIGN(auto state,
                            DecodeStateStorage::Allocate(tokenizer.get()));
  char output[32] = {};
  iree_host_size_t consumed = 0;
  iree_host_size_t written = 0;
  // A zero-byte destination can still accept IDs into the lookup batch.
  // Finalization must drain those strings before giving CTC end of input.
  IREE_ASSERT_OK(iree_tokenizer_decode_state_feed(
      state.state(), {IREE_ARRAYSIZE(ids), ids}, {output, 0}, &consumed,
      &written));
  ASSERT_EQ(consumed, IREE_ARRAYSIZE(ids));
  ASSERT_EQ(written, 0u);
  std::string text;
  for (size_t capacity : {0, 1, 2, 4, 16}) {
    auto status = iree_tokenizer_decode_state_finalize(
        state.state(), {output, capacity}, &written);
    text.append(output, written);
    IREE_EXPECT_STATUS_IS(text.size() == expected.size()
                              ? IREE_STATUS_OK
                              : IREE_STATUS_RESOURCE_EXHAUSTED,
                          status);
    EXPECT_EQ(text, expected.substr(0, text.size()));
  }
  EXPECT_EQ(text, expected);
  IREE_ASSERT_OK(iree_tokenizer_decode_state_finalize(
      state.state(), {output, sizeof(output)}, &written));
  EXPECT_EQ(written, 0u);
}

TEST_F(TokenizerStatefulDecodeTest, BatchFailurePreservesCompletedItems) {
  const int32_t ids[] = {0, 0, 2, 1, 1};
  iree_host_size_t state_size = 0;
  IREE_ASSERT_OK(
      iree_tokenizer_decode_state_calculate_size(tokenizer.get(), &state_size));
  std::vector<uint8_t> storage(state_size);
  for (size_t capacity : {0, 1, 2, 3, 4}) {
    char output[3][4] = {};
    iree_tokenizer_decode_batch_item_t items[] = {
        {{IREE_ARRAYSIZE(ids), ids}, {output[0], 3}, 0},
        {{IREE_ARRAYSIZE(ids), ids}, {output[1], capacity}, 0},
        {{IREE_ARRAYSIZE(ids), ids}, {output[2], 3}, 0}};
    auto status = iree_tokenizer_decode_batch(
        tokenizer.get(), items, IREE_ARRAYSIZE(items),
        IREE_TOKENIZER_DECODE_FLAG_NONE,
        iree_make_byte_span(storage.data(), storage.size()));
    IREE_EXPECT_STATUS_IS(
        capacity < 3 ? IREE_STATUS_RESOURCE_EXHAUSTED : IREE_STATUS_OK, status);
    EXPECT_EQ(std::string(output[0], items[0].out_text_length), "a b");
    if (capacity < 3) {
      EXPECT_EQ(items[2].out_text_length, 0u);
    } else {
      EXPECT_EQ(std::string(output[1], items[1].out_text_length), "a b");
      EXPECT_EQ(std::string(output[2], items[2].out_text_length), "a b");
    }
  }
}

TEST(TokenizerDecodeTest, EmptyFeedResumesTokenInputForJoinedText) {
  // Fill the joined-text buffer before giving the caller any output space.
  // CTC queues strings, while ByteLevel stalls in the middle of a raw token.
  const std::string first(63, 'a');
  const std::string second(63, 'b');
  for (bool byte_level : {false, true}) {
    SCOPED_TRACE(byte_level ? "ByteLevel" : "CTC");
    std::vector<int32_t> ids = {0, 1, 0, 1};
    std::string expected = first + second + first + second;
    if (byte_level) {
      ids.insert(ids.end(), {3, 4});
      expected += "éabcdefghijklmnop";
    } else {
      ids.insert(ids.end(), {0, 1, 0, 2});
      expected += first + second + first;
    }
    iree_tokenizer_normalizer_t* transform = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_decoder_byte_fallback_allocate_text_transform(
        iree_allocator_system(), &transform));
    auto tokenizer = BuildForDecode(
        MakeVocab(
            {first.c_str(), second.c_str(), "<pad>", "Ã", "©abcdefghijklmnop"}),
        byte_level ? ByteLevel() : Ctc(/*cleanup=*/false), transform);
    IREE_ASSERT_OK_AND_ASSIGN(auto state,
                              DecodeStateStorage::Allocate(tokenizer.get()));

    std::vector<char> output(expected.size());
    iree_host_size_t consumed = 0;
    iree_host_size_t written = 0;
    IREE_ASSERT_OK(iree_tokenizer_decode_state_feed(
        state.state(), {ids.size(), ids.data()}, {output.data(), 0}, &consumed,
        &written));
    ASSERT_EQ(consumed, ids.size());
    ASSERT_EQ(written, 0u);
    IREE_ASSERT_OK(iree_tokenizer_decode_state_feed(
        state.state(), iree_tokenizer_token_id_list_empty(),
        {output.data(), output.size()}, &consumed, &written));
    EXPECT_EQ(consumed, 0u);
    EXPECT_EQ(std::string(output.data(), written), expected);
    IREE_ASSERT_OK(iree_tokenizer_decode_state_finalize(
        state.state(), {output.data(), output.size()}, &written));
    EXPECT_EQ(written, 0u);
  }
}

TEST(TokenizerDecodeTest, SequenceTransformsFinalCtcRun) {
  // CTC collapses the repeated "a" across feeds and holds "|" until EOF.
  // Only the downstream Replace sees the space emitted for that delimiter.
  iree_tokenizer_decoder_t* replace = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_replace_allocate(
      IREE_SV(" "), IREE_SV("_"), iree_allocator_system(), &replace));
  auto tokenizer = BuildForDecode(MakeVocab({"a", "|"}),
                                  Sequence(Ctc(/*cleanup=*/true), replace));
  IREE_ASSERT_OK_AND_ASSIGN(auto state,
                            DecodeStateStorage::Allocate(tokenizer.get()));
  const int32_t ids[] = {0, 0, 1};
  char output[4];
  iree_host_size_t consumed = 0;
  iree_host_size_t written = 0;
  IREE_ASSERT_OK(iree_tokenizer_decode_state_feed(
      state.state(), {1, ids}, {output, sizeof(output)}, &consumed, &written));
  EXPECT_EQ(consumed, 1u);
  EXPECT_EQ(written, 0u);
  IREE_ASSERT_OK(iree_tokenizer_decode_state_feed(state.state(), {2, ids + 1},
                                                  {output, sizeof(output)},
                                                  &consumed, &written));
  EXPECT_EQ(consumed, 2u);
  EXPECT_EQ(std::string(output, written), "a");
  IREE_ASSERT_OK(iree_tokenizer_decode_state_finalize(
      state.state(), {output, sizeof(output)}, &written));
  EXPECT_EQ(std::string(output, written), "_");
}

//===----------------------------------------------------------------------===//
// ByteLevel Decoder (GPT-2)
//===----------------------------------------------------------------------===//

// GPT-2 spells each byte as a Unicode code point. Bytes 0x21-0x7E,
// 0xA1-0xAC and 0xAE-0xFF map to themselves. The rest use U+0100-U+0143.
// For example, Ġ (U+0120) is a space, Ċ (U+010A) is a newline, and
// Ã© maps back to the two UTF-8 bytes C3 A9 of é.
TEST(TokenizerDecodeTest, ByteLevelPreservesWhitespaceInEveryPosition) {
  auto tokenizer = BuildForDecode(
      MakeVocab({"Hello", ",", "Ġworld", "!", "Ġ", "Ċ", "cafÃ©"}), ByteLevel());
  ExpectDecode(tokenizer, {}, "");
  ExpectDecode(tokenizer, {2}, " world");
  ExpectDecode(tokenizer, {0, 1, 2, 3}, "Hello, world!");
  ExpectDecode(tokenizer, {4, 5, 6}, " \ncafé");
}

TEST(TokenizerDecodeTest, ByteLevelJoinsUtf8AcrossTokens) {
  // Predecoding "Ã" and "ĳ" in isolation would replace both halves of Ñ
  // with U+FFFD. The raw token bitmap sends their bytes C3 and 91 to
  // the same accumulator. IDs 0 and 7 exercise both ends of a bitmap byte.
  // ID 8 is an ordinary predecoded token in the next byte.
  ScopedVocabBuilder vocab;
  vocab.AddToken(0, "Ã");
  vocab.AddToken(1, "oÃ");
  vocab.AddToken(7, "ĳ");
  vocab.AddToken(8, "o");
  vocab.AddToken(9, "ĳo");
  auto tokenizer = BuildForDecode(vocab.Build(), ByteLevel());
  ExpectDecode(tokenizer, {0, 7}, "Ñ");
  ExpectDecode(tokenizer, {0, 7, 8}, "Ño");
  // A leading-byte check misses ID 1 because it starts with ASCII. The
  // trial decode leaves C3 pending, so this ID needs the accumulator too.
  ExpectDecode(tokenizer, {1, 7}, "oÑ");
  ExpectDecode(tokenizer, {0, 9}, "Ño");
  ExpectDecode(tokenizer, {8}, "o");
}

TEST(TokenizerDecodeTest, ByteLevelReplacesAnUnfinishedCharacterOnce) {
  ScopedVocabBuilder vocab;
  vocab.AddToken(0, "âĹ");  // E2 97, the spelling of GPT-2 ID 15926.
  vocab.AddToken(1, "Ģ");   // 80 completes ◀.
  vocab.AddToken(3, "!", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  auto tokenizer = BuildForDecode(vocab.Build(), ByteLevel());
  ExpectDecode(tokenizer, {0}, "�");
  ExpectDecode(tokenizer, {0, 3, 1}, "�!�");
  ExpectDecode(tokenizer, {0, 2, 1}, "◀");  // ID 2 is unused.
  ExpectDecode(tokenizer, {0, 3, 1}, "◀",
               IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS);
}

TEST(TokenizerDecodeTest, ByteLevelPreservesWholeLiteralTokens) {
  auto tokenizer = BuildForDecode(
      MakeVocab({"Ã", "©😀", "😀©", "©", "Ġhello😀"}), ByteLevel());
  ExpectDecode(tokenizer, {0, 1, 0, 2, 0, 3, 4}, "�©😀�😀©éĠhello😀");
}

TEST(TokenizerDecodeTest, ByteLevelCompactsTransformedSpellingInPlace) {
  iree_tokenizer_decoder_t* replace = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_replace_allocate(
      IREE_SV("▁"), IREE_SV("Ġ"), iree_allocator_system(), &replace));
  auto tokenizer =
      BuildForDecode(MakeVocab({"▁hello"}), Sequence(replace, ByteLevel()));
  ExpectDecode(tokenizer, {0}, " hello");
}

TEST(TokenizerDecodeTest, ByteLevelResumesInMiddleOfToken) {
  // "ĳo" supplies 91 6F. Its first byte completes Ñ, filling the two-byte
  // output buffer before the decoder can emit the trailing "o".
  auto tokenizer = BuildForDecode(MakeVocab({"Ã", "ĳo", "!"}), ByteLevel());
  const int32_t ids[] = {0, 1, 2};
  for (bool empty_feed : {false, true}) {
    SCOPED_TRACE(empty_feed);
    IREE_ASSERT_OK_AND_ASSIGN(auto state,
                              DecodeStateStorage::Allocate(tokenizer.get()));
    char output[8];
    iree_host_size_t consumed = 0;
    iree_host_size_t written = 0;
    IREE_ASSERT_OK(iree_tokenizer_decode_state_feed(
        state.state(), {2, ids}, {output, 2}, &consumed, &written));
    EXPECT_EQ(consumed, 2u);
    EXPECT_EQ(std::string(output, written), "Ñ");

    const iree_tokenizer_token_id_list_t remaining = {
        IREE_ARRAYSIZE(ids) - consumed, ids + consumed};
    if (empty_feed) {
      IREE_ASSERT_OK(iree_tokenizer_decode_state_feed(
          state.state(), iree_tokenizer_token_id_list_empty(),
          {output, sizeof(output)}, &consumed, &written));
      EXPECT_EQ(consumed, 0u);
      EXPECT_EQ(std::string(output, written), "o");
    }
    IREE_ASSERT_OK(iree_tokenizer_decode_state_feed(state.state(), remaining,
                                                    {output, sizeof(output)},
                                                    &consumed, &written));
    EXPECT_EQ(consumed, remaining.count);
    EXPECT_EQ(std::string(output, written), empty_feed ? "!" : "o!");
    IREE_ASSERT_OK(iree_tokenizer_decode_state_finalize(
        state.state(), {output, sizeof(output)}, &written));
    EXPECT_EQ(written, 0u);
  }
}

TEST(TokenizerDecodeTest, ByteLevelFinalizesFromFirstByteOfSlab) {
  // 80 E2 97 starts with an invalid byte and ends in an unfinished character.
  auto tokenizer = BuildForDecode(MakeVocab({"ĢâĹ"}), ByteLevel());
  IREE_ASSERT_OK_AND_ASSIGN(auto state,
                            DecodeStateStorage::Allocate(tokenizer.get()));
  const int32_t id = 0;
  char output[3];
  iree_host_size_t consumed = 0;
  iree_host_size_t written = 0;
  IREE_ASSERT_OK(iree_tokenizer_decode_state_feed(
      state.state(), {1, &id}, {output, 0}, &consumed, &written));
  ASSERT_EQ(consumed, 1u);
  EXPECT_EQ(written, 0u);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_tokenizer_decode_state_finalize(
                            state.state(), {output, sizeof(output)}, &written));
  EXPECT_EQ(std::string(output, written), "�");
  IREE_ASSERT_OK(iree_tokenizer_decode_state_finalize(
      state.state(), {output, sizeof(output)}, &written));
  EXPECT_EQ(std::string(output, written), "�");
}

//===----------------------------------------------------------------------===//
// Position-Sensitive Decoders
//===----------------------------------------------------------------------===//

// T5/SentencePiece uses ▁ (U+2581) for spaces. With PREPEND_ALWAYS the
// first-position form drops the leading marker. Each ExpectDecode starts a
// new stream, so the same ID can select either form from a shared table.
TEST(TokenizerDecodeTest, MetaspaceStripsOnlyTheInitialSpace) {
  auto tokenizer = BuildForDecode(
      MakeVocab({"▁Hello", ",", "▁world", "!", "Hello"}), Metaspace());
  ExpectDecode(tokenizer, {0, 1, 2, 3}, "Hello, world!");
  ExpectDecode(tokenizer, {2, 0, 2}, "world Hello world");
  ExpectDecode(tokenizer, {4, 2}, "Hello world");
  ExpectDecode(tokenizer, {0}, "Hello");

  auto never =
      BuildForDecode(MakeVocab({"▁Hello"}),
                     Metaspace(IREE_TOKENIZER_DECODER_METASPACE_PREPEND_NEVER));
  ExpectDecode(never, {0}, " Hello");
}

TEST(TokenizerDecodeTest, MetaspacePositionSurvivesFeedBoundary) {
  auto tokenizer =
      BuildForDecode(MakeVocab({"▁Hello", "▁world"}),
                     Metaspace(IREE_TOKENIZER_DECODER_METASPACE_PREPEND_FIRST));
  IREE_ASSERT_OK_AND_ASSIGN(auto state,
                            DecodeStateStorage::Allocate(tokenizer.get()));
  char output[16];
  iree_host_size_t written = 0;
  for (int32_t id : {0, 1}) {
    iree_host_size_t consumed = 0;
    IREE_ASSERT_OK(iree_tokenizer_decode_state_feed(state.state(), {1, &id},
                                                    {output, sizeof(output)},
                                                    &consumed, &written));
    EXPECT_EQ(consumed, 1u);
    EXPECT_EQ(std::string(output, written), id == 0 ? "Hello" : " world");
  }
  IREE_ASSERT_OK(iree_tokenizer_decode_state_finalize(
      state.state(), {output, sizeof(output)}, &written));
  EXPECT_EQ(written, 0u);
}

TEST(TokenizerDecodeTest, WordPieceContinuationsAndPunctuation) {
  // In a BERT sequence, whole words gain a leading space and continuations
  // lose "##" and join directly. An initial continuation keeps its prefix.
  // Punctuation loses its preceding space only when cleanup is enabled.
  for (bool cleanup : {false, true}) {
    SCOPED_TRACE(cleanup);
    iree_tokenizer_decoder_t* decoder = nullptr;
    iree_tokenizer_decoder_wordpiece_config_t config = {
        .prefix = IREE_SV("##"),
        .cleanup = cleanup,
    };
    IREE_ASSERT_OK(iree_tokenizer_decoder_wordpiece_allocate(
        config, iree_allocator_system(), &decoder));
    auto tokenizer = BuildForDecode(
        MakeVocab({"hello", ",", "world", "!", "un", "##believ", "##able"}),
        decoder);
    ExpectDecode(tokenizer, {0, 2}, "hello world");
    ExpectDecode(tokenizer, {4, 5, 6, 2}, "unbelievable world");
    ExpectDecode(tokenizer, {5, 6}, "##believable");
    ExpectDecode(tokenizer, {0, 1, 2, 3},
                 cleanup ? "hello, world!" : "hello , world !");
  }
}

//===----------------------------------------------------------------------===//
// Predecoded State and Output Capacity
//===----------------------------------------------------------------------===//

TEST(TokenizerDecodeTest, PredecodedStateOmitsStringBatch) {
  // ByteLevel reads from the shared table. Only a decoder that queues
  // vocabulary strings, such as CTC, needs extra space in each stream when
  // the lookup batch grows. Compare sizes without fixing a struct layout.
  auto state_size = [](iree_tokenizer_decoder_t* decoder,
                       iree_host_size_t batch_size) {
    auto tokenizer = BuildForDecode(MakeVocab({"a"}), decoder,
                                    /*transform=*/nullptr, batch_size);
    iree_host_size_t size = 0;
    IREE_CHECK_OK(
        iree_tokenizer_decode_state_calculate_size(tokenizer.get(), &size));
    return size;
  };
  EXPECT_EQ(state_size(ByteLevel(), 1), state_size(ByteLevel(), 64));
  EXPECT_LT(state_size(Ctc(false), 1), state_size(Ctc(false), 64));
}

TEST(TokenizerDecodeTest, InvalidIDsPreservePositionAndPendingBytes) {
  auto words = BuildForDecode(MakeVocab({"▁hello", "▁world"}), Metaspace());
  auto bytes = BuildForDecode(MakeVocab({"Ã", "©"}), ByteLevel());
  for (int32_t id : {INT32_MIN, -1, 2, INT32_MAX}) {
    ExpectDecode(words, {id, 0, id, 1, id}, "hello world");
    ExpectDecode(bytes, {id, 0, id, 1, id}, "é",
                 IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS);
  }
}

TEST(TokenizerDecodeTest, SparseVocabGapIDs) {
  // Holes inside the vocabulary have equal adjacent offsets in the
  // predecoded table. IDs 3 and 7 contribute no bytes.
  ScopedVocabBuilder vocab;
  vocab.AddToken(0, "zero");
  vocab.AddToken(5, "five");
  vocab.AddToken(10, "ten");
  auto tokenizer = BuildForDecode(vocab.Build(), ByteLevel());
  ExpectDecode(tokenizer, {0, 3, 5, 7, 10}, "zerofiveten");
}

TEST(TokenizerDecodeTest, RetryWithRoomForWholeToken) {
  // A predecoded spelling is copied whole. After an exact fit for "abc",
  // a buffer one byte short must leave the next ID available for retry.
  const std::string word(512, 'x');
  auto tokenizer =
      BuildForDecode(MakeVocab({"abc", word.c_str()}), ByteLevel());
  IREE_ASSERT_OK_AND_ASSIGN(auto state,
                            DecodeStateStorage::Allocate(tokenizer.get()));
  const int32_t ids[] = {0, 1};
  char output[512];
  iree_host_size_t consumed = 0;
  iree_host_size_t written = 0;
  IREE_ASSERT_OK(iree_tokenizer_decode_state_feed(
      state.state(), {2, ids}, {output, 3}, &consumed, &written));
  ASSERT_EQ(consumed, 1u);
  EXPECT_EQ(std::string(output, written), "abc");

  IREE_ASSERT_OK(iree_tokenizer_decode_state_feed(state.state(), {1, ids + 1},
                                                  {output, sizeof(output) - 1},
                                                  &consumed, &written));
  ASSERT_EQ(consumed, 0u);
  ASSERT_EQ(written, 0u);
  IREE_ASSERT_OK(iree_tokenizer_decode_state_feed(state.state(), {1, ids + 1},
                                                  {output, sizeof(output)},
                                                  &consumed, &written));
  EXPECT_EQ(consumed, 1u);
  EXPECT_EQ(std::string(output, written), word);
  IREE_ASSERT_OK(iree_tokenizer_decode_state_finalize(
      state.state(), {output, sizeof(output)}, &written));
  EXPECT_EQ(written, 0u);

  // One-shot decode cannot return a partially decoded sequence.
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      iree_tokenizer_decode(
          tokenizer.get(), {2, ids}, IREE_TOKENIZER_DECODE_FLAG_NONE,
          {output, sizeof(output)}, iree_allocator_system(), &written));
  EXPECT_EQ(written, 0u);
}

TEST(TokenizerDecodeTest, NoDecoderFailsWithPrecondition) {
  auto tokenizer = BuildForDecode(MakeVocab({"hello"}), nullptr);
  IREE_ASSERT_OK_AND_ASSIGN(auto state,
                            DecodeStateStorage::Allocate(tokenizer.get()));
  const int32_t id = 0;
  char output[8];
  iree_host_size_t consumed = 0;
  iree_host_size_t written = 0;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        iree_tokenizer_decode_state_feed(
                            state.state(), {1, &id}, {output, sizeof(output)},
                            &consumed, &written));
}

//===----------------------------------------------------------------------===//
// Skipping Special Tokens
//===----------------------------------------------------------------------===//

TEST(TokenizerDecodeTest, SkipSpecialTokensPreservesControlTokens) {
  ScopedVocabBuilder vocab;
  vocab.AddToken(0, "<s>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  vocab.AddToken(1, "Hello");
  vocab.AddToken(2, "<sep>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  vocab.AddToken(3, "Ġworld");
  vocab.AddToken(4, "</s>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  vocab.AddToken(5, "<ctrl>", IREE_TOKENIZER_TOKEN_ATTR_CONTROL);
  auto tokenizer = BuildForDecode(vocab.Build(), ByteLevel());
  auto skip = IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS;
  ExpectDecode(tokenizer, {0, 1, 2, 3, 4}, "<s>Hello<sep> world</s>");
  ExpectDecode(tokenizer, {0, 1, 2, 3, 4}, "Hello world", skip);
  ExpectDecode(tokenizer, {0, 2, 4}, "", skip);
  ExpectDecode(tokenizer, {1, 5, 4}, "Hello<ctrl>", skip);

  const int32_t ids[] = {0, 1, 4};
  for (auto flags : {IREE_TOKENIZER_DECODE_FLAG_NONE, skip}) {
    char output[16];
    iree_host_size_t written = 0;
    IREE_ASSERT_OK(iree_tokenizer_decode(
        tokenizer.get(), {IREE_ARRAYSIZE(ids), ids}, flags,
        {output, sizeof(output)}, iree_allocator_system(), &written));
    EXPECT_EQ(std::string(output, written),
              flags == skip ? "Hello" : "<s>Hello</s>");
  }
}

TEST(TokenizerDecodeTest, SkippedTokensPreserveMetaspaceFirstPosition) {
  // A visible BOS occupies the first position. Skipping it makes ▁Hello
  // the first token, so only then does its leading space disappear.
  ScopedVocabBuilder vocab;
  vocab.AddToken(0, "<s>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  vocab.AddToken(1, "▁Hello");
  vocab.AddToken(2, "▁world");
  vocab.AddToken(3, "</s>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  auto tokenizer = BuildForDecode(vocab.Build(), Metaspace());
  ExpectDecode(tokenizer, {0, 1, 2, 3}, "<s> Hello world</s>");
  ExpectDecode(tokenizer, {0, 1, 2, 3}, "Hello world",
               IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS);
}

//===----------------------------------------------------------------------===//
// ByteFallback in a Decoder Sequence
//===----------------------------------------------------------------------===//

// A Gemma-style Sequence(Replace, ByteFallback) can predecode ordinary
// tokens with ▁ replaced by a space. The <0xHH> tokens take a different
// path through the inline UTF-8 accumulator.
iree_tokenizer_decoder_t* ByteFallbackSequence() {
  iree_tokenizer_decoder_t* replace = nullptr;
  IREE_CHECK_OK(iree_tokenizer_decoder_replace_allocate(
      IREE_SV("▁"), IREE_SV(" "), iree_allocator_system(), &replace));
  iree_tokenizer_decoder_t* fallback = nullptr;
  IREE_CHECK_OK(iree_tokenizer_decoder_byte_fallback_allocate(
      iree_allocator_system(), &fallback));
  return Sequence(replace, fallback);
}

TEST(TokenizerDecodeTest, ByteFallbackDecodesOneThroughFourByteCharacters) {
  auto tokenizer = BuildForDecode(
      MakeVocab({"<0x41>", "<0xC3>", "<0xA9>", "<0xE2>", "<0x9C>", "<0x93>",
                 "<0xF0>", "<0x9F>", "<0x98>", "<0x80>"}),
      ByteFallbackSequence());
  ExpectDecode(tokenizer, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, "Aé✓😀");
}

TEST(TokenizerDecodeTest, ByteFallbackMixedWithOrdinaryTokens) {
  // A tab inside the byte token ID range has its bitmap bit clear.
  auto tokenizer = BuildForDecode(
      MakeVocab({"caf", "<0xC3>", "\t", "<0xA9>", "▁is", "▁good"}),
      ByteFallbackSequence());
  ExpectDecode(tokenizer, {4, 5}, " is good");
  ExpectDecode(tokenizer, {0, 1, 3, 4, 5}, "café is good");
  ExpectDecode(tokenizer, {0, 2}, "caf\t");
  // An ordinary token or EOF interrupts C3. A second C3 also interrupts
  // it, but starts a new sequence that A9 can complete.
  ExpectDecode(tokenizer, {1, 5}, "� good");
  ExpectDecode(tokenizer, {0, 1}, "caf�");
  ExpectDecode(tokenizer, {1, 1, 3}, "�é");
}

TEST(TokenizerDecodeTest, ByteFallbackAliasesCanSpanMoreThan256Ids) {
  ScopedVocabBuilder vocab;
  vocab.AddToken(3, "<0xC3>");
  vocab.AddToken(4, "<0xA9>");
  vocab.AddToken(259, "<0xa9>");
  auto tokenizer = BuildForDecode(vocab.Build(), ByteFallbackSequence());
  ExpectDecode(tokenizer, {3, 4, 3, 258, 259}, "éé");  // Skip unused ID 258.
  ExpectDecode(tokenizer, {259}, "�");
}

TEST(TokenizerDecodeTest, FinalizeResumesAfterPartialByteFallbackFlush) {
  ScopedVocabBuilder vocab;
  vocab.AddToken(0, "<0xF0>", IREE_TOKENIZER_TOKEN_ATTR_BYTE);
  vocab.AddToken(1, "<0x9F>", IREE_TOKENIZER_TOKEN_ATTR_BYTE);
  auto tokenizer = BuildForDecode(vocab.Build(), ByteFallbackSequence());
  IREE_ASSERT_OK_AND_ASSIGN(auto state,
                            DecodeStateStorage::Allocate(tokenizer.get()));
  const int32_t ids[] = {0, 1};
  char output[5];
  iree_host_size_t consumed = 0;
  iree_host_size_t written = 0;
  IREE_ASSERT_OK(iree_tokenizer_decode_state_feed(
      state.state(), {2, ids}, {output, sizeof(output)}, &consumed, &written));
  EXPECT_EQ(consumed, 2u);
  EXPECT_EQ(written, 0u);

  // F0 9F starts a four-byte character. EOF emits one U+FFFD per buffered
  // byte. Only one three-byte replacement fits in this five-byte buffer.
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_tokenizer_decode_state_finalize(
                            state.state(), {output, sizeof(output)}, &written));
  EXPECT_EQ(std::string(output, written), "�");
  IREE_ASSERT_OK(iree_tokenizer_decode_state_finalize(
      state.state(), {output, sizeof(output)}, &written));
  EXPECT_EQ(std::string(output, written), "�");
  IREE_ASSERT_OK(iree_tokenizer_decode_state_finalize(
      state.state(), {output, sizeof(output)}, &written));
  EXPECT_EQ(written, 0u);
}

}  // namespace
}  // namespace tokenizer
}  // namespace iree
