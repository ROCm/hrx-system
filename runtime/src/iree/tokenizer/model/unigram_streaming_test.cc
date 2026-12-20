// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <array>
#include <string>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/model/model_test_util.h"
#include "iree/tokenizer/model/unigram.h"

namespace iree::tokenizer::testing {
namespace {

// Every arrival replaces the borrowed allocation. Only unreclaimed bytes remain
// available, so retained paths and output cannot borrow an earlier allocation.
void ExpectStream(iree_tokenizer_model_t* model, const std::string& text,
                  const std::vector<int32_t>& expected_ids,
                  const std::vector<iree_tokenizer_offset_t>& expected_offsets,
                  size_t input_width, size_t credit, bool ambiguous,
                  iree_allocator_t workspace = iree_allocator_system()) {
  ScopedModelState owner(model, workspace);
  auto* state = owner.get();
  const size_t origin = 4096;
  size_t accepted = 0, available = 0, emitted = 0;
  std::array<int32_t, 3> tokens;
  std::array<iree_tokenizer_offset_t, 3> offsets;
  auto output = iree_tokenizer_make_token_output(tokens.data(), offsets.data(),
                                                 nullptr, credit);
  size_t consumed = 0;
  while (!consumed) {
    available = std::min(text.size(), available + input_width);
    std::string borrowed = text.substr(accepted, available - accepted);
    iree_tokenizer_segment_t segment = {origin + accepted, origin + available};
    auto segments = iree_tokenizer_make_segment_list(&segment, 1);
    segments.buffer_offset = segment.start;
    // Close and drain the segment after the model owns every input byte.
    segments.last_is_partial = accepted < text.size();
    auto input =
        segments.last_is_partial
            ? iree_make_const_byte_span(borrowed.data(), borrowed.size())
            : iree_const_byte_span_empty();
    size_t count = 0;
    IREE_ASSERT_OK(iree_tokenizer_model_state_encode(
        state, input, segments, output, &consumed, &count));
    ASSERT_LE(consumed, segments.last_is_partial ? 0u : 1u);
    if (ambiguous && segments.last_is_partial) {
      EXPECT_EQ(count, 0u);
    }
    ASSERT_LE(count, credit);
    ASSERT_LE(count, expected_ids.size() - emitted);
    for (size_t i = 0; i < count; ++i, ++emitted) {
      EXPECT_EQ(tokens[i], expected_ids[emitted]);
      EXPECT_EQ(offsets[i].start, origin + expected_offsets[emitted].start);
      EXPECT_EQ(offsets[i].end, origin + expected_offsets[emitted].end);
    }
    size_t reclaimed = state->input_position - segment.start;
    ASSERT_LE(reclaimed, borrowed.size());
    ASSERT_GT(reclaimed + count + consumed, 0u);
    accepted += reclaimed;
  }
  EXPECT_EQ(emitted, expected_ids.size());
  EXPECT_FALSE(iree_tokenizer_model_state_has_pending(state));
}

TEST(UnigramStreamingTest, CompactOnlyUnbranchedRepeats) {
  ScopedVocabBuilder builder;
  builder.AddTokenWithScore(0, "?", 0.0);
  builder.AddTokenWithScore(1, "a", -1.0);
  builder.AddTokenWithScore(2, "aa", -1.5);
  builder.AddTokenWithScore(3, "aab", -1.0);
  builder.AddTokenWithScore(4, "abc", -1.0);
  builder.AddTokenWithScore(5, "bcd", -1.0);
  builder.AddTokenWithScore(6, "cd", -1.0);
  ScopedVocab vocab(builder.Build());
  iree_tokenizer_model_t* raw_model = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_unigram_model_allocate(
      vocab.get(), 0, -11.5, IREE_TOKENIZER_UNIGRAM_FLAG_NO_BYTE_FALLBACK,
      iree_allocator_system(), &raw_model));
  ScopedModel model(raw_model);
  // An odd length puts the single 'a' first. Until the true end both
  // paths must survive even when the caller discards all input bytes.
  for (size_t length : {17, 18}) {
    std::vector<int32_t> ids;
    std::vector<iree_tokenizer_offset_t> offsets;
    size_t position = 0;
    if (length % 2) {
      ids.push_back(1);
      offsets.push_back({0, 1});
      position = 1;
    }
    for (; position < length; position += 2) {
      ids.push_back(2);
      offsets.push_back({position, position + 2});
    }
    for (size_t width : {1, 7, 31}) {
      for (size_t credit : {1, 3}) {
        SCOPED_TRACE(length);
        SCOPED_TRACE(width);
        SCOPED_TRACE(credit);
        ExpectStream(model.get(), std::string(length, 'a'), ids, offsets, width,
                     credit, /*ambiguous=*/true, iree_allocator_null());
      }
    }
  }
  // After 'aa aa', byte 2 still owns the 'aab' edge. The 'abc' and 'bcd'
  // edges keep other paths live until 'cd' makes 'aa aab cd' the winner.
  ExpectStream(model.get(), "aaaabcd", {2, 3, 6}, {{0, 2}, {2, 5}, {5, 7}},
               /*input_width=*/1, /*credit=*/1, /*ambiguous=*/false);
}

TEST(UnigramStreamingTest, LongestPieceWrapsFrontierAcrossSplitScalars) {
  ScopedVocabBuilder builder;
  builder.AddTokenWithScore(0, "<unk>", 0.0);
  builder.AddTokenWithScore(1, "é猫", -1.0);
  ScopedVocab vocab(builder.Build());
  iree_tokenizer_model_t* raw_model = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_unigram_model_allocate(
      vocab.get(), 0, -11.0, 0, iree_allocator_system(), &raw_model));
  ScopedModel model(raw_model);
  ExpectStream(model.get(), "é猫é猫é猫", {1, 1, 1}, {{0, 5}, {5, 10}, {10, 15}},
               /*input_width=*/1, /*credit=*/1, /*ambiguous=*/false);
}

TEST(UnigramStreamingTest, CompetingEndsNeedOnlySettledPathNodes) {
  ScopedVocabBuilder builder;
  int32_t id = 0;
  for (const char* spelling : {"a", "aa", "aaa", "aaaa"}) {
    builder.AddTokenWithScore(id++, spelling, -1.0);
  }
  ScopedVocab vocab(builder.Build());
  iree_tokenizer_model_t* raw_model = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_unigram_model_allocate(
      vocab.get(), IREE_TOKENIZER_TOKEN_ID_INVALID, -10.0, 0,
      iree_allocator_system(), &raw_model));
  ScopedModel model(raw_model);
  // Four two-piece paths tie. The earliest start reaching the last byte wins.
  // Holding a tree node for every future end would exhaust inline storage.
  ExpectStream(model.get(), "aaaaa", {0, 3}, {{0, 1}, {1, 5}}, 5, 1,
               /*ambiguous=*/false, iree_allocator_null());
}

TEST(UnigramStreamingTest, UnknownExpansionRetainsWholePieceSpans) {
  for (bool complete_bytes : {false, true}) {
    ScopedVocabBuilder builder;
    builder.AddTokenWithScore(0, "<unk>", 0.0);
    builder.AddTokenWithScore(1, "!", -1.0);
    builder.AddTokenWithScore(2, "<0xC3>", 0.0);
    builder.AddTokenWithScore(3, "<0xA9>", 0.0);
    if (complete_bytes) {
      builder.AddTokenWithScore(4, "<0xF0>", 0.0);
      builder.AddTokenWithScore(5, "<0x90>", 0.0);
      builder.AddTokenWithScore(6, "<0x80>", 0.0);
    }
    ScopedVocab vocab(builder.Build());
    for (bool fuse : {false, true}) {
      for (bool fallback : {false, true}) {
        iree_tokenizer_unigram_flags_t flags = 0;
        if (!fuse) {
          flags |= IREE_TOKENIZER_UNIGRAM_FLAG_NO_FUSE_UNK;
        }
        if (!fallback) {
          flags |= IREE_TOKENIZER_UNIGRAM_FLAG_NO_BYTE_FALLBACK;
        }
        iree_tokenizer_model_t* raw_model = nullptr;
        IREE_ASSERT_OK(iree_tokenizer_unigram_model_allocate(
            vocab.get(), 0, -11.0, flags, iree_allocator_system(), &raw_model));
        ScopedModel model(raw_model);
        std::vector<int32_t> ids;
        std::vector<iree_tokenizer_offset_t> offsets;
        auto append = [&](std::initializer_list<int32_t> values, size_t start,
                          size_t end) {
          ids.insert(ids.end(), values);
          offsets.insert(offsets.end(), values.size(), {start, end});
        };
        if (fuse) {
          if (fallback && complete_bytes) {
            append({2, 3, 4, 5, 5, 6}, 0, 6);
          } else {
            append({0}, 0, 6);
          }
        } else {
          append(fallback ? std::initializer_list<int32_t>{2, 3}
                          : std::initializer_list<int32_t>{0},
                 0, 2);
          append(fallback && complete_bytes
                     ? std::initializer_list<int32_t>{4, 5, 5, 6}
                     : std::initializer_list<int32_t>{0},
                 2, 6);
        }
        append({1}, 6, 7);
        for (size_t width : {1, 3, 7}) {
          ExpectStream(model.get(), "é𐐀!", ids, offsets, width, 1,
                       /*ambiguous=*/false);
        }
      }
    }
  }
}

TEST(UnigramStreamingTest, MissingFallbackNeedsOnlyTheRunSpan) {
  ScopedVocabBuilder builder;
  builder.AddToken(0, "<unk>");
  builder.AddToken(1, "<0x78>");
  // Two unknown transitions beat this edge. The fused spelling still wins
  // over byte fallback, even though there is no byte token for 'y'.
  builder.AddTokenWithScore(2, "xy", -100.0);
  builder.AddToken(3, "!");
  ScopedVocab vocab(builder.Build());
  for (auto flags : {IREE_TOKENIZER_UNIGRAM_FLAG_NONE,
                     IREE_TOKENIZER_UNIGRAM_FLAG_NO_BYTE_FALLBACK}) {
    iree_tokenizer_model_t* raw_model = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_unigram_model_allocate(
        vocab.get(), 0, -10.0, flags, iree_allocator_system(), &raw_model));
    ScopedModel model(raw_model);
    // In the second run, 'y' arrives when the inline spelling is full.
    ExpectStream(model.get(), "xy!xxxxxxyxxxx", {2, 3, 0},
                 {{0, 2}, {2, 3}, {3, 14}}, /*input_width=*/2, /*credit=*/1,
                 /*ambiguous=*/false, iree_allocator_null());
  }
}

TEST(UnigramStreamingTest, ByteOutputCanResumeWithWholeRunOffsets) {
  ScopedVocabBuilder builder;
  builder.AddToken(0, "<unk>");
  builder.AddToken(1, "!");
  for (unsigned byte = 0; byte < 256; ++byte) {
    char spelling[7];
    iree_snprintf(spelling, sizeof(spelling), "<0x%02X>", byte);
    builder.AddToken(2 + byte, spelling);
  }
  ScopedVocab vocab(builder.Build());
  iree_tokenizer_model_t* raw_model = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_unigram_model_allocate(
      vocab.get(), 0, -10.0, 0, iree_allocator_system(), &raw_model));
  ScopedModel model(raw_model);
  // The literal unknown ID at the tail belongs to the same fused run.
  const std::string text = "!0123456789ab<unk>";
  iree_tokenizer_segment_t segment = {0, text.size()};
  for (bool use_offsets : {false, true}) {
    ScopedModelState state(model.get(), use_offsets ? iree_allocator_system()
                                                    : iree_allocator_null());
    for (size_t i = 0; i < text.size(); ++i) {
      int32_t token = -1;
      iree_tokenizer_offset_t offset;
      // Switch to offsets midway through the second batch of byte IDs.
      bool record = use_offsets && i >= 8;
      size_t consumed = 0, count = 0;
      IREE_ASSERT_OK(iree_tokenizer_model_state_encode(
          state.get(), iree_make_const_byte_span(text.data(), text.size()),
          iree_tokenizer_make_segment_list(&segment, 1),
          iree_tokenizer_make_token_output(&token, record ? &offset : nullptr,
                                           nullptr, 1),
          &consumed, &count));
      ASSERT_EQ(count, 1u);
      EXPECT_EQ(token, i == 0 ? 1 : 2 + text[i]);
      if (record) {
        EXPECT_EQ(offset.start, 1u);
        EXPECT_EQ(offset.end, text.size());
      }
      EXPECT_EQ(consumed, i + 1 == text.size() ? 1u : 0u);
    }
  }
}

struct Workspace {
  // Allocation attempt to reject, or zero when growth is allowed.
  size_t fail_at = 0;
  // Allocation/reallocation attempts since construction.
  size_t attempts = 0;
  // Live workspace allocations; fixed state storage is separately owned.
  size_t live = 0;

  iree_allocator_t allocator() {
    return {this,
            [](void* self, iree_allocator_command_t command, const void* params,
               void** pointer) -> iree_status_t {
              auto& workspace = *static_cast<Workspace*>(self);
              bool freeing = command == IREE_ALLOCATOR_COMMAND_FREE;
              if (!freeing && ++workspace.attempts == workspace.fail_at) {
                return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED);
              }
              bool had_storage = *pointer != nullptr;
              auto system = iree_allocator_system();
              iree_status_t status =
                  system.ctl(system.self, command, params, pointer);
              if (iree_status_is_ok(status)) {
                if (freeing && had_storage) {
                  --workspace.live;
                }
                if (!freeing && !had_storage) {
                  ++workspace.live;
                }
              }
              return status;
            }};
  }
};

TEST(UnigramStreamingTest, GrowthFailureResetAndCancellationReleaseWorkspace) {
  ScopedVocabBuilder builder;
  builder.AddTokenWithScore(0, "<unk>", 0.0);
  builder.AddTokenWithScore(1, "a", -1.0);
  builder.AddTokenWithScore(2, "aa", -1.5);
  builder.AddTokenWithScore(3, "ab", -1.5);
  builder.AddTokenWithScore(4, "ba", -1.5);
  // A late missing byte could still replace every 'x' with one unknown ID.
  builder.AddToken(5, "<0x78>");
  ScopedVocab vocab(builder.Build());
  iree_tokenizer_model_t* raw_model = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_unigram_model_allocate(
      vocab.get(), 0, -11.5, 0, iree_allocator_system(), &raw_model));
  ScopedModel model(raw_model);
  // Both ways of pairing 'aab' repeats alternate IDs, so the competing
  // paths need more nodes. The 'x' case grows the unknown spelling buffer.
  std::string ambiguous;
  for (size_t i = 0; i < 16; ++i) {
    ambiguous += "aab";
  }
  for (const auto& text : {ambiguous, std::string(257, 'x')}) {
    for (size_t fail_at : {1, 2, 3}) {
      Workspace workspace;
      {
        ScopedModelState state(model.get(), workspace.allocator());
        iree_tokenizer_segment_t segment = {0, text.size()};
        auto segments = iree_tokenizer_make_segment_list(&segment, 1);
        std::array<int32_t, 258> tokens;
        auto encode = [&]() {
          size_t consumed = 0, count = 0;
          return iree_tokenizer_model_state_encode(
              state.get(), iree_make_const_byte_span(text.data(), text.size()),
              segments,
              iree_tokenizer_make_token_output(tokens.data(), nullptr, nullptr,
                                               tokens.size()),
              &consumed, &count);
        };
        workspace.fail_at = fail_at;
        IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, encode());
        workspace.fail_at = 0;
        state.Reset();
        IREE_ASSERT_OK(encode());
        size_t attempts = workspace.attempts;
        state.Reset();
        IREE_ASSERT_OK(encode());
        EXPECT_EQ(workspace.attempts, attempts);
        // Cancel with unresolved paths/output after reclaiming all input.
        state.Reset();
        segments.last_is_partial = true;
        IREE_ASSERT_OK(encode());
        EXPECT_EQ(state.get()->input_position, text.size());
      }
      EXPECT_EQ(workspace.live, 0u);
    }
  }
}

TEST(UnigramStreamingTest, MalformedUtf8IsAnExplicitInputError) {
  ScopedVocabBuilder builder;
  builder.AddTokenWithScore(0, "<unk>", 0.0);
  ScopedVocab vocab(builder.Build());
  iree_tokenizer_model_t* raw_model = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_unigram_model_allocate(
      vocab.get(), 0, -10.0, 0, iree_allocator_system(), &raw_model));
  ScopedModel model(raw_model);
  ScopedModelState state(model.get());
  for (const char* text :
       {"\x80", "\xc0\x80", "\xed\xa0\x80", "\xf4\x90\x80\x80", "\xc3"}) {
    state.Reset();
    auto input = iree_make_cstring_view(text);
    iree_tokenizer_segment_t segment = {0, input.size};
    int32_t token = -1;
    size_t consumed = 0, count = 0;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        iree_tokenizer_model_state_encode(
            state.get(), iree_make_const_byte_span(input.data, input.size),
            iree_tokenizer_make_segment_list(&segment, 1),
            iree_tokenizer_make_token_output(&token, nullptr, nullptr, 1),
            &consumed, &count));
    EXPECT_EQ(count, 0u);
  }
}

}  // namespace
}  // namespace iree::tokenizer::testing
