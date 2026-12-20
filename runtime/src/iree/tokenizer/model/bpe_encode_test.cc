// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/model/bpe.h"
#include "iree/tokenizer/model/bpe_state.h"
#include "iree/tokenizer/model/model_test_util.h"

namespace iree::tokenizer {
namespace {

TEST(BPEEncodeTest, PartialSpanRemainsWithCallerUntilComplete) {
  testing::ScopedVocabBuilder builder;
  builder.AddToken(0, "a");
  builder.AddToken(1, "b");
  builder.AddToken(2, "ab");
  testing::ScopedVocab vocab(builder.Build());
  iree_tokenizer_model_t* raw_model = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_bpe_model_allocate(
      vocab.get(), IREE_TOKENIZER_BPE_FLAG_IGNORE_MERGES,
      iree_allocator_system(), &raw_model));
  testing::ScopedModel model(raw_model);
  testing::ScopedModelState state(model.get());

  // Even an unknown-only prefix cannot establish a complete segment. The
  // caller retains it until a true boundary arrives.
  const uint8_t input[] = {'?', 'a', 'b'};
  iree_tokenizer_segment_t segment = {0, 1};
  auto segments = iree_tokenizer_make_segment_list(&segment, 1);
  segments.last_is_partial = true;
  int32_t tokens[2];
  size_t consumed = 0, written = 0;
  IREE_ASSERT_OK(iree_tokenizer_model_state_encode(
      state.get(), iree_make_const_byte_span(input, sizeof(input)), segments,
      iree_tokenizer_make_token_output(tokens, nullptr, nullptr, 2), &consumed,
      &written));
  EXPECT_EQ(consumed, 0u);
  EXPECT_EQ(written, 0u);
  EXPECT_EQ(state.get()->input_position, segment.start);

  // Complete the original span before supplying the next segment.
  segment = {0, 1};
  segments.last_is_partial = false;
  IREE_ASSERT_OK(iree_tokenizer_model_state_encode(
      state.get(), iree_make_const_byte_span(input, sizeof(input)), segments,
      iree_tokenizer_make_token_output(tokens, nullptr, nullptr, 2), &consumed,
      &written));
  EXPECT_EQ(consumed, 1u);
  EXPECT_EQ(written, 0u);

  segment = {1, 3};
  IREE_ASSERT_OK(iree_tokenizer_model_state_encode(
      state.get(), iree_make_const_byte_span(input, sizeof(input)), segments,
      iree_tokenizer_make_token_output(tokens, nullptr, nullptr, 2), &consumed,
      &written));
  EXPECT_EQ(consumed, 1u);
  ASSERT_EQ(written, 1u);
  EXPECT_EQ(tokens[0], 2);
}

TEST(BPEEncodeTest, OnlyLeadingMissingAtomsRetireWithoutSymbols) {
  testing::ScopedVocabBuilder builder;
  for (const char* spelling : {"a", "b", "ab"}) {
    builder.AddToken(spelling);
  }
  builder.AddMerge(0, 1);
  testing::ScopedVocab vocab(builder.Build());
  const std::string text = "xxxxxxxxéa" + std::string(8192, '?') + "b";
  for (auto flags : {IREE_TOKENIZER_BPE_FLAG_NONE,
                     IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT}) {
    SCOPED_TRACE(flags);
    iree_tokenizer_model_t* raw_model = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_bpe_model_allocate(
        vocab.get(), flags, iree_allocator_system(), &raw_model));
    testing::ScopedModel model(raw_model);
    testing::ScopedModelState state(model.get(), iree_allocator_null());

    // The open prefix ends in é. Leave one atom for a nonempty ending.
    iree_tokenizer_segment_t segment = {0, 10};
    auto segments = iree_tokenizer_make_segment_list(&segment, 1);
    segments.last_is_partial = true;
    int32_t id;
    iree_tokenizer_offset_t offset;
    auto output = iree_tokenizer_make_token_output(&id, &offset, nullptr, 1);
    size_t consumed = 0, written = 0;
    IREE_ASSERT_OK(iree_tokenizer_model_state_encode(
        state.get(), iree_make_const_byte_span(text.data(), segment.end),
        segments, output, &consumed, &written));
    EXPECT_EQ(consumed, 0u);
    EXPECT_EQ(written, 0u);
    const size_t start = state.get()->input_position;
    ASSERT_EQ(start,
              flags == IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT ? 9u : 8u);

    // Discard the released prefix. The interior gap exceeds the stack,
    // but its two surviving atoms fit and merge across the entire gap.
    segment = {start, text.size()};
    segments.buffer_offset = start;
    segments.last_is_partial = false;
    IREE_ASSERT_OK(iree_tokenizer_model_state_encode(
        state.get(),
        iree_make_const_byte_span(text.data() + start, text.size() - start),
        segments, output, &consumed, &written));
    EXPECT_EQ(consumed, 1u);
    ASSERT_EQ(written, 1u);
    EXPECT_EQ(id, 2);
    EXPECT_EQ(offset.start, 10u);
    EXPECT_EQ(offset.end, text.size());
  }
}

TEST(BPEEncodeTest, LaterPriorityChainChangesTheFirstToken) {
  testing::ScopedVocabBuilder builder;
  std::string input = "abcdefghijklmnopqrstuvwx";
  for (size_t i = 0; i < input.size(); ++i) {
    builder.AddToken(static_cast<int32_t>(i), input.substr(i, 1).c_str());
  }
  for (size_t i = 0; i + 1 < input.size(); ++i) {
    builder.AddToken(static_cast<int32_t>(input.size() + i),
                     input.substr(i, 2).c_str());
  }
  for (size_t i = input.size() - 1; i > 0; --i) {
    builder.AddMerge(static_cast<uint32_t>(i - 1), static_cast<uint32_t>(i));
  }
  testing::ScopedVocab vocab(builder.Build());
  iree_tokenizer_model_t* raw_model = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_bpe_model_allocate(
      vocab.get(), 0, iree_allocator_system(), &raw_model));
  testing::ScopedModel model(raw_model);
  testing::ScopedModelState state(model.get());
  int32_t tokens[24];
  size_t consumed = 0, written = 0;
  iree_tokenizer_segment_t segment = {0, input.size() - 1};
  auto segments = iree_tokenizer_make_segment_list(&segment, 1);
  segments.last_is_partial = true;
  IREE_ASSERT_OK(iree_tokenizer_model_state_encode(
      state.get(), iree_make_const_byte_span(input.data(), input.size()),
      segments, iree_tokenizer_make_token_output(tokens, nullptr, nullptr, 24),
      &consumed, &written));
  EXPECT_EQ(written, 0u);
  EXPECT_EQ(consumed, 0u);
  EXPECT_EQ(state.get()->input_position, segment.start);
  // Even after eleven longest-token lengths, one more character changes the
  // first token from "a" to "ab" by reversing every adjacent priority choice.
  segment.end = input.size();
  segments.last_is_partial = false;
  IREE_ASSERT_OK(iree_tokenizer_model_state_encode(
      state.get(), iree_make_const_byte_span(input.data(), input.size()),
      segments, iree_tokenizer_make_token_output(tokens, nullptr, nullptr, 24),
      &consumed, &written));
  ASSERT_EQ(written, 12u);
  for (size_t i = 0; i < written; ++i) {
    EXPECT_EQ(tokens[i], static_cast<int32_t>(24 + 2 * i));
  }

  // Put the same last letter just beyond the first backtracking window.
  // Nothing in the alternating chain can be published from that window.
  std::string padding(2048 - (input.size() - 1), 'x');
  std::vector<int32_t> expected(padding.size(), 23);
  expected.insert(expected.end(), tokens, tokens + written);
  testing::TestEncode(model.get(), padding + input, expected, false);
}

TEST(BPEEncodeTest, LongWordResumesAcrossProvenBoundariesWithoutGrowth) {
  testing::ScopedVocabBuilder builder;
  for (const char* spelling : {"a", "aa", "aaaa", "aaaaaa", "x"}) {
    builder.AddToken(spelling);
  }
  builder.AddMerge(0, 0);
  builder.AddMerge(1, 1);
  builder.AddMerge(2, 1);
  testing::ScopedVocab vocab(builder.Build());
  iree_tokenizer_model_t* raw_model = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_bpe_model_allocate(
      vocab.get(), 0, iree_allocator_system(), &raw_model));
  testing::ScopedModel model(raw_model);
  testing::ScopedModelState state(model.get(), iree_allocator_null());

  // "aaaa" could take a following "aa", and "aa" can precede "a".
  // That "a" cannot survive before another "a". Only the last token
  // gets six bytes. Interrupt at every ID, including at window edges.
  const size_t count = 1800;
  std::string text(4 * count + 2, 'a');
  const size_t origin = SIZE_MAX - text.size();
  iree_tokenizer_segment_t segment = {origin, origin + 4096};
  auto segments = iree_tokenizer_make_segment_list(&segment, 1);
  segments.buffer_offset = origin;
  segments.last_is_partial = true;
  const auto input = iree_make_const_byte_span(text.data(), text.size());
  int32_t id;
  iree_tokenizer_offset_t offset;
  auto output = iree_tokenizer_make_token_output(&id, &offset, nullptr, 1);
  size_t consumed = 0, written = 0;
  for (size_t i = 0; i < count; ++i) {
    if (iree_tokenizer_model_state_has_pending(state.get())) {
      IREE_ASSERT_OK(
          iree_tokenizer_model_state_finalize(state.get(), output, &written));
    } else {
      IREE_ASSERT_OK(iree_tokenizer_model_state_encode(
          state.get(), input, segments, output, &consumed, &written));
      ASSERT_EQ(consumed, i + 1 == count ? 1u : 0u);
    }
    ASSERT_EQ(written, 1u);
    ASSERT_EQ(id, i + 1 == count ? 3 : 2);
    ASSERT_EQ(offset.start, origin + 4 * i);
    ASSERT_EQ(offset.end, i + 1 == count ? SIZE_MAX : offset.start + 4);
    if (segments.last_is_partial) {
      size_t released = state.get()->input_position - segment.start;
      if (released) {
        // Close the word at a later position once the first proof drains.
        ASSERT_EQ(released, offset.end - origin);
        segment = {offset.end, SIZE_MAX};
        segments.last_is_partial = false;
      }
    }
  }
  EXPECT_FALSE(segments.last_is_partial);
  EXPECT_FALSE(iree_tokenizer_model_state_has_pending(state.get()));

  // With 12 bytes of lookahead the first two 2036-byte prefixes are
  // identical. The 'x' in the second lookahead changes its last ID.
  const size_t per_run = 1018;
  const std::string run(4 * per_run + 2, 'a');
  std::vector<int32_t> expected(2 * per_run + 1, 2);
  expected[per_run - 1] = 3;
  expected[per_run] = 4;
  expected.back() = 3;
  testing::TestEncode(model.get(), run + "x" + run, expected, false);

  // An interrupted interior window still borrows the rest of this word.
  iree_tokenizer_model_state_reset(state.get());
  segment.start = origin;
  IREE_ASSERT_OK(iree_tokenizer_model_state_encode(
      state.get(), input, segments, output, &consumed, &written));
  ASSERT_EQ(consumed, 0u);
  segment.end = origin + 1;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_tokenizer_model_state_encode(state.get(), input, segments, output,
                                        &consumed, &written));
}

TEST(BPEEncodeTest, RepeatedByteWindowsIncludeTheRightAtom) {
  testing::ScopedVocabBuilder builder;
  for (const char* spelling : {"a", "b", "ab"}) {
    builder.AddToken(spelling);
  }
  builder.AddMerge(0, 1);
  testing::ScopedVocab vocab(builder.Build());
  iree_tokenizer_model_t* raw_model = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_bpe_model_allocate(
      vocab.get(), IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT,
      iree_allocator_system(), &raw_model));
  testing::ScopedModel model(raw_model);

  // The first window splits after 2047 'a' bytes. The same prefix in
  // the next window is reusable only if its last 'a' cannot merge with 'b'.
  const std::string prefix(2 * 2047, 'a');
  std::vector<int32_t> expected(prefix.size() + 1, 0);
  expected.back() = 2;
  testing::TestEncode(model.get(), prefix + "ab", expected, false);
  expected.back() = 0;
  expected[prefix.size() - 1] = 2;
  testing::TestEncode(model.get(), prefix + "ba", expected, false);
}

TEST(BPEEncodeTest, OnlyTheTrueEndingReceivesTheSuffix) {
  testing::ScopedVocabBuilder builder;
  for (const char* spelling : {"€", "x</w>", "€x</w>"}) {
    builder.AddToken(spelling);
  }
  builder.AddMerge(0, 1);
  testing::ScopedVocab vocab(builder.Build());
  iree_tokenizer_model_t* raw_model = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_bpe_model_allocate(
      vocab.get(), 0, iree_allocator_system(), &raw_model));
  testing::ScopedModel model(raw_model);
  IREE_ASSERT_OK(iree_tokenizer_bpe_model_set_end_of_word_suffix(
      model.get(), IREE_SV("</w>")));
  testing::ScopedModelState state(model.get(), iree_allocator_null());

  // The stack window ends inside a scalar. In the final window '?' has
  // no spelling and is omitted, so the last € merges with the suffixed x.
  std::string text;
  const size_t scalars = 1400;
  for (size_t i = 0; i < scalars; ++i) {
    text += "€";
  }
  text += "?x";
  iree_tokenizer_segment_t segment = {0, text.size()};
  std::vector<int32_t> ids(scalars);
  std::vector<iree_tokenizer_offset_t> offsets(scalars);
  size_t consumed = 0, written = 0;
  IREE_ASSERT_OK(iree_tokenizer_model_state_encode(
      state.get(), iree_make_const_byte_span(text.data(), text.size()),
      iree_tokenizer_make_segment_list(&segment, 1),
      iree_tokenizer_make_token_output(ids.data(), offsets.data(), nullptr,
                                       ids.size()),
      &consumed, &written));
  ASSERT_EQ(consumed, 1u);
  ASSERT_EQ(written, scalars);
  for (size_t i = 0; i < scalars; ++i) {
    ASSERT_EQ(ids[i], i + 1 == scalars ? 2 : 0);
    ASSERT_EQ(offsets[i].start, 3 * i);
    ASSERT_EQ(offsets[i].end, i + 1 == scalars ? text.size() : 3 * i + 3);
  }
}

TEST(BPEEncodeTest, ExplicitSymbolsUseCallerAllocationBudget) {
  testing::ScopedVocabBuilder builder;
  builder.AddToken(0, "a");
  builder.AddToken(1, "aa");
  builder.AddMerge(0, 0);
  testing::ScopedVocab vocab(builder.Build());
  iree_tokenizer_model_t* raw_model = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_bpe_model_allocate(
      vocab.get(), 0, iree_allocator_system(), &raw_model));
  testing::ScopedModel model(raw_model);
  size_t requested_size = 0;
  auto allocate = [](void* self, iree_allocator_command_t command,
                     const void* params,
                     void** inout_pointer) -> iree_status_t {
    if (command == IREE_ALLOCATOR_COMMAND_FREE) {
      auto allocator = iree_allocator_system();
      return allocator.ctl(allocator.self, command, params, inout_pointer);
    }
    *static_cast<size_t*>(self) =
        static_cast<const iree_allocator_alloc_params_t*>(params)->byte_length;
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "request workspace budget exhausted");
  };
  testing::ScopedModelState state(model.get(),
                                  iree_allocator_t{&requested_size, allocate});
  // A missing atom disappears and exposes a merge across the gap.
  // This segment needs explicit symbols before any output can be delivered.
  // Deny the request there without committing its full backing in the test.
  const size_t large_workspace_size = 128 * 1024 * 1024;
  const size_t bytes_per_symbol = sizeof(iree_tokenizer_bpe_symbol_t) +
                                  2 * sizeof(iree_tokenizer_bpe_heap_entry_t);
  // One more live 'a' than the budget allows, plus the omitted '?'.
  std::string input(large_workspace_size / bytes_per_symbol + 2, 'a');
  input[1] = '?';
  iree_tokenizer_segment_t segment = {0, input.size()};
  size_t consumed = 0, written = 0;
  int32_t token;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      iree_tokenizer_model_state_encode(
          state.get(), iree_make_const_byte_span(input.data(), input.size()),
          iree_tokenizer_make_segment_list(&segment, 1),
          iree_tokenizer_make_token_output(&token, nullptr, nullptr, 1),
          &consumed, &written));
  EXPECT_EQ(consumed, 0u);
  EXPECT_EQ(written, 0u);
  EXPECT_GT(requested_size, large_workspace_size);
}

TEST(BPEEncodeTest, SymbolGrowthAccountsForByteLevelFallbackAndSuffix) {
  testing::ScopedVocabBuilder builder;
  for (const char* spelling :
       {"a", "a!!", "<0xC4>", "<0xA0>", "<0x21>", "<0xC4><0xA0>",
        "<0x21><0x21>", "<0xC4><0xA0><0x21><0x21>"}) {
    builder.AddToken(spelling);
  }
  builder.AddMerge(2, 3);
  builder.AddMerge(4, 4);
  builder.AddMerge(5, 6);
  testing::ScopedVocab vocab(builder.Build());
  for (bool fallback : {false, true}) {
    SCOPED_TRACE(fallback);
    iree_tokenizer_model_t* raw_model = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_bpe_model_allocate(
        vocab.get(),
        IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT |
            (fallback ? IREE_TOKENIZER_BPE_FLAG_NONE
                      : IREE_TOKENIZER_BPE_FLAG_NO_BYTE_FALLBACK),
        iree_allocator_system(), &raw_model));
    testing::ScopedModel model(raw_model);
    IREE_ASSERT_OK(iree_tokenizer_bpe_model_set_end_of_word_suffix(
        model.get(), IREE_SV("!!")));
    testing::ScopedModelState fixed(model.get(), iree_allocator_null());
    testing::ScopedModelState growing(model.get());

    // Fill the inline 512-symbol budget, then cross it and grow the owned
    // storage across a reset. The final a!! is one token. Each missing Ġ
    // falls back to C4 A0, plus 21 21 once at the end. Merging the final
    // two pairs must retain a one-byte span.
    const size_t limit = fallback ? 255 : 512;
    for (size_t length : {limit, limit + 1, 2 * (limit + 1)}) {
      SCOPED_TRACE(length);
      auto* state = length == limit ? fixed.get() : growing.get();
      std::string input(length, fallback ? ' ' : 'a');
      iree_tokenizer_segment_t segment = {0, input.size()};
      std::vector<int32_t> ids(input.size());
      std::vector<iree_tokenizer_offset_t> offsets(input.size());
      size_t consumed = 0, written = 0;
      IREE_ASSERT_OK(iree_tokenizer_model_state_encode(
          state, iree_make_const_byte_span(input.data(), input.size()),
          iree_tokenizer_make_segment_list(&segment, 1),
          iree_tokenizer_make_token_output(ids.data(), offsets.data(), nullptr,
                                           ids.size()),
          &consumed, &written));
      ASSERT_EQ(consumed, 1u);
      ASSERT_EQ(written, input.size());
      const int32_t ordinary = fallback ? 5 : 0;
      const int32_t last = fallback ? 7 : 1;
      for (size_t i = 0; i < written; ++i) {
        ASSERT_EQ(ids[i], i + 1 == written ? last : ordinary);
        ASSERT_EQ(offsets[i].start, i);
        ASSERT_EQ(offsets[i].end, i + 1);
      }
      iree_tokenizer_model_state_reset(state);
    }
  }
}

TEST(BPEEncodeTest, CharacterAtomsDoNotSplitIntoRawByteTokens) {
  testing::ScopedVocabBuilder builder;
  builder.AddToken(0, "a");
  builder.AddToken(1, "\xC3");
  builder.AddToken(2, "\xA9");
  builder.AddToken(3, "\xE2");
  builder.AddToken(4, "\x82");
  builder.AddToken(5, "\xAC");
  builder.AddToken(6, "\xF0");
  builder.AddToken(7, "\x9F");
  builder.AddToken(8, "\x98");
  builder.AddToken(9, "\x80");
  testing::ScopedVocab vocab(builder.Build());
  iree_tokenizer_model_t* raw_model = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_bpe_model_allocate(
      vocab.get(), IREE_TOKENIZER_BPE_FLAG_NONE, iree_allocator_system(),
      &raw_model));
  testing::ScopedModel model(raw_model);

  // These complete characters have no atom or byte-fallback spelling. Raw
  // invalid-byte tokens in the vocabulary do not change their atomization.
  testing::TestEncode(model.get(),
                      "a\xC3\xA9"
                      "a",
                      {0, 0}, false);
  testing::TestEncode(model.get(),
                      "a\xE2\x82\xAC"
                      "a",
                      {0, 0}, false);
  testing::TestEncode(model.get(),
                      "a\xF0\x9F\x98\x80"
                      "a",
                      {0, 0}, false);
  // An invalid sequence still uses individual byte atoms.
  testing::TestEncode(model.get(),
                      "a\xC3"
                      "a",
                      {0, 1, 0}, false);
  // Repeating an invalid lead byte stops where it forms a complete é.
  testing::TestEncode(model.get(), "\xC3\xC3\xC3\xA9", {1, 1}, false);
}

TEST(BPEEncodeTest, BacktrackPrefixesEndAtAtomBoundaries) {
  testing::ScopedVocabBuilder builder;
  builder.AddToken(0, "a");
  builder.AddToken(1, "\xC3\xA9");
  builder.AddToken(2, "b");
  builder.AddToken(3, "a\xC3\xA9");
  builder.AddToken(4,
                   "\xC3\xA9"
                   "b");
  builder.AddToken(5, "a\xC3");
  builder.AddToken(6, "\xC3");
  builder.AddToken(7, "\xA9");
  builder.AddMerge(1, 2);
  builder.AddMerge(0, 1);
  builder.AddMerge(0, 6);
  testing::ScopedVocab vocab(builder.Build());
  for (auto flags : {IREE_TOKENIZER_BPE_FLAG_NONE,
                     IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT}) {
    iree_tokenizer_model_t* raw_model = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_bpe_model_allocate(
        vocab.get(), flags, iree_allocator_system(), &raw_model));
    testing::ScopedModel model(raw_model);
    // The longest initial match, aé, loses to the earlier é+b merge. Its
    // proper-prefix chain must jump to a, never the incomplete a+C3 spelling.
    testing::TestEncode(model.get(),
                        flags ? "a\xE9"
                                "b"
                              : "a\xC3\xA9"
                                "b",
                        {0, 4}, false);
  }
}

}  // namespace
}  // namespace iree::tokenizer
