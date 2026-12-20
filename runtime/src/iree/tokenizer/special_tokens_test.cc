// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/special_tokens.h"

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree {
namespace tokenizer {
namespace {

//===----------------------------------------------------------------------===//
// Builder Tests
//===----------------------------------------------------------------------===//

TEST(SpecialTokensBuilder, InitializeDeinitialize) {
  iree_tokenizer_special_tokens_builder_t builder;
  iree_tokenizer_special_tokens_builder_initialize(iree_allocator_system(),
                                                   &builder);
  EXPECT_EQ(builder.entry_count, 0u);
  EXPECT_EQ(builder.string_size, 0u);

  iree_tokenizer_special_tokens_builder_deinitialize(&builder);
  EXPECT_EQ(builder.entry_count, 0u);
}

TEST(SpecialTokensBuilder, AddSingleToken) {
  iree_tokenizer_special_tokens_builder_t builder;
  iree_tokenizer_special_tokens_builder_initialize(iree_allocator_system(),
                                                   &builder);

  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
      &builder, IREE_SV("<|endoftext|>"), 50256,
      IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));
  EXPECT_EQ(builder.entry_count, 1u);
  EXPECT_EQ(builder.string_size, 13u);

  iree_tokenizer_special_tokens_builder_deinitialize(&builder);
}

TEST(SpecialTokensBuilder, AddMultipleTokens) {
  iree_tokenizer_special_tokens_builder_t builder;
  iree_tokenizer_special_tokens_builder_initialize(iree_allocator_system(),
                                                   &builder);

  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
      &builder, IREE_SV("[CLS]"), 101, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
      &builder, IREE_SV("[SEP]"), 102, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
      &builder, IREE_SV("[PAD]"), 0, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
      &builder, IREE_SV("[UNK]"), 100, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
      &builder, IREE_SV("[MASK]"), 103,
      IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));

  EXPECT_EQ(builder.entry_count, 5u);
  // 5 + 5 + 5 + 5 + 6 = 26
  EXPECT_EQ(builder.string_size, 26u);

  iree_tokenizer_special_tokens_builder_deinitialize(&builder);
}

TEST(SpecialTokensBuilder, RejectsEmptyContent) {
  iree_tokenizer_special_tokens_builder_t builder;
  iree_tokenizer_special_tokens_builder_initialize(iree_allocator_system(),
                                                   &builder);

  iree_status_t status = iree_tokenizer_special_tokens_builder_add(
      &builder, iree_string_view_empty(), 1,
      IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);

  iree_tokenizer_special_tokens_builder_deinitialize(&builder);
}

TEST(SpecialTokensBuilder, DeinitializeNull) {
  // Should not crash.
  iree_tokenizer_special_tokens_builder_deinitialize(NULL);
}

//===----------------------------------------------------------------------===//
// Build Tests
//===----------------------------------------------------------------------===//

TEST(SpecialTokensBuild, EmptyBuilder) {
  iree_tokenizer_special_tokens_builder_t builder;
  iree_tokenizer_special_tokens_builder_initialize(iree_allocator_system(),
                                                   &builder);

  iree_tokenizer_special_tokens_t special_tokens;
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_build(
      &builder, iree_allocator_system(), &special_tokens));

  EXPECT_TRUE(iree_tokenizer_special_tokens_is_empty(&special_tokens));
  EXPECT_EQ(special_tokens.count, 0u);
  EXPECT_EQ(special_tokens.bucket_count, 0u);
  EXPECT_EQ(special_tokens.slab, nullptr);

  iree_tokenizer_special_tokens_deinitialize(&special_tokens);
  iree_tokenizer_special_tokens_builder_deinitialize(&builder);
}

TEST(SpecialTokensBuild, SingleToken) {
  iree_tokenizer_special_tokens_builder_t builder;
  iree_tokenizer_special_tokens_builder_initialize(iree_allocator_system(),
                                                   &builder);
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
      &builder, IREE_SV("<|endoftext|>"), 50256,
      IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));

  iree_tokenizer_special_tokens_t special_tokens;
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_build(
      &builder, iree_allocator_system(), &special_tokens));

  EXPECT_FALSE(iree_tokenizer_special_tokens_is_empty(&special_tokens));
  EXPECT_EQ(special_tokens.count, 1u);
  EXPECT_EQ(special_tokens.bucket_count, 1u);
  EXPECT_EQ(special_tokens.min_length, 13u);
  EXPECT_EQ(special_tokens.max_length, 13u);
  EXPECT_NE(special_tokens.slab, nullptr);

  // Verify bucket setup.
  EXPECT_LT(special_tokens.first_byte_to_bucket['<'],
            special_tokens.bucket_count);
  EXPECT_GE(special_tokens.first_byte_to_bucket['a'],
            special_tokens.bucket_count);

  iree_tokenizer_special_tokens_deinitialize(&special_tokens);
  iree_tokenizer_special_tokens_builder_deinitialize(&builder);
}

TEST(SpecialTokensBuild, MultipleBuckets) {
  iree_tokenizer_special_tokens_builder_t builder;
  iree_tokenizer_special_tokens_builder_initialize(iree_allocator_system(),
                                                   &builder);

  // Tokens with different first bytes.
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
      &builder, IREE_SV("<|endoftext|>"), 50256,
      IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
      &builder, IREE_SV("[CLS]"), 101, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
      &builder, IREE_SV("[SEP]"), 102, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));

  iree_tokenizer_special_tokens_t special_tokens;
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_build(
      &builder, iree_allocator_system(), &special_tokens));

  EXPECT_EQ(special_tokens.count, 3u);
  EXPECT_EQ(special_tokens.bucket_count, 2u);  // '<' and '['

  // Verify both first bytes have buckets.
  EXPECT_LT(special_tokens.first_byte_to_bucket['<'],
            special_tokens.bucket_count);
  EXPECT_LT(special_tokens.first_byte_to_bucket['['],
            special_tokens.bucket_count);

  iree_tokenizer_special_tokens_deinitialize(&special_tokens);
  iree_tokenizer_special_tokens_builder_deinitialize(&builder);
}

TEST(SpecialTokensBuild, LongerSpellingsWinAnOpenPrefix) {
  iree_tokenizer_special_tokens_builder_t builder;
  iree_tokenizer_special_tokens_builder_initialize(iree_allocator_system(),
                                                   &builder);

  // Add tokens with same first byte but different lengths (in arbitrary order).
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
      &builder, IREE_SV("<s>"), 1, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
      &builder, IREE_SV("<|endoftext|>"), 50256,
      IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
      &builder, IREE_SV("</s>"), 2, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));

  iree_tokenizer_special_tokens_t special_tokens;
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_build(
      &builder, iree_allocator_system(), &special_tokens));

  EXPECT_EQ(special_tokens.count, 3u);
  EXPECT_EQ(special_tokens.bucket_count, 1u);  // All start with '<'.
  EXPECT_EQ(special_tokens.min_length, 3u);
  EXPECT_EQ(special_tokens.max_length, 13u);

  auto match =
      iree_tokenizer_special_tokens_find(&special_tokens, IREE_SV("<"), false);
  ASSERT_EQ(match.offset, 0u);
  EXPECT_FALSE(match.complete);
  EXPECT_EQ(special_tokens.ids[match.index], 50256);

  iree_tokenizer_special_tokens_deinitialize(&special_tokens);
  iree_tokenizer_special_tokens_builder_deinitialize(&builder);
}

//===----------------------------------------------------------------------===//
// Match Tests
//===----------------------------------------------------------------------===//

class SpecialTokensLayoutTest : public ::testing::TestWithParam<uint32_t> {
 protected:
  void SetUp() override {
    iree_tokenizer_special_tokens_builder_initialize(iree_allocator_system(),
                                                     &builder_);
    iree_tokenizer_special_tokens_initialize(&tokens_);
  }

  void TearDown() override {
    iree_tokenizer_special_tokens_deinitialize(&tokens_);
    iree_tokenizer_special_tokens_builder_deinitialize(&builder_);
  }

  // Owns copied source strings until final collection construction.
  iree_tokenizer_special_tokens_builder_t builder_;
  // Owns the packed metadata and strings exercised by matching.
  iree_tokenizer_special_tokens_t tokens_;
};

TEST_P(SpecialTokensLayoutTest, AlignedMetadataMatchesEveryToken) {
  for (uint32_t i = 0; i < GetParam(); ++i) {
    const char content[] = {'<', static_cast<char>('0' + i), '>'};
    IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
        &builder_, iree_make_string_view(content, sizeof(content)), i,
        IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));
  }
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_build(
      &builder_, iree_allocator_system(), &tokens_));
  EXPECT_EQ(reinterpret_cast<uintptr_t>(tokens_.ids) %
                alignof(iree_tokenizer_token_id_t),
            0u);
  EXPECT_EQ(
      reinterpret_cast<uintptr_t>(tokens_.bstring_offsets) % alignof(uint32_t),
      0u);
  for (uint32_t i = 0; i < GetParam(); ++i) {
    const char content[] = {'<', static_cast<char>('0' + i), '>'};
    auto match = iree_tokenizer_special_tokens_find(
        &tokens_, iree_make_string_view(content, sizeof(content)), true);
    ASSERT_TRUE(match.complete);
    EXPECT_EQ(match.offset, 0u);
    EXPECT_EQ(tokens_.ids[match.index], i);
    EXPECT_EQ(iree_tokenizer_special_tokens_content(&tokens_, match.index).size,
              sizeof(content));
  }
}

INSTANTIATE_TEST_SUITE_P(TokenCounts, SpecialTokensLayoutTest,
                         ::testing::Range(1u, 9u));

TEST(SpecialTokensBuild, FullByteAlphabetAtRootAndBranch) {
  // Every possible pair of bytes, including NUL and 0xff. The extra
  // spelling is both past a 16-bit index and an extension of the last pair.
  iree_tokenizer_special_tokens_builder_t builder;
  iree_tokenizer_special_tokens_builder_initialize(iree_allocator_system(),
                                                   &builder);
  const char last[] = {'\xff', '\xff', '!'};
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
      &builder, iree_make_string_view(last, sizeof(last)), 65536,
      IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));
  for (int32_t pair = 65535; pair >= 0; --pair) {
    const char bytes[] = {static_cast<char>(pair >> 8),
                          static_cast<char>(pair & 0xff)};
    IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
        &builder, iree_make_string_view(bytes, sizeof(bytes)), pair,
        IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));
  }
  iree_tokenizer_special_tokens_t tokens;
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_build(
      &builder, iree_allocator_system(), &tokens));
  iree_tokenizer_special_tokens_builder_deinitialize(&builder);
  EXPECT_EQ(tokens.bucket_count, 256u);
  // With a full alphabet even bucket 255 is a candidate.
  EXPECT_EQ(iree_tokenizer_special_tokens_safe_prefix_length(
                &tokens, IREE_SV("\xff\xff\xff\xff")),
            0u);
  for (int32_t pair = 0; pair < 65536; ++pair) {
    const char bytes[] = {static_cast<char>(pair >> 8),
                          static_cast<char>(pair & 0xff)};
    auto match = iree_tokenizer_special_tokens_find(
        &tokens, iree_make_string_view(bytes, sizeof(bytes)), true);
    ASSERT_TRUE(match.complete) << pair;
    EXPECT_EQ(match.offset, 0u);
    EXPECT_EQ(tokens.ids[match.index], pair);
  }
  for (size_t length = 1; length <= sizeof(last); ++length) {
    auto match = iree_tokenizer_special_tokens_find(
        &tokens, iree_make_string_view(last, length), false);
    ASSERT_EQ(match.offset, 0u);
    EXPECT_EQ(match.complete, length == sizeof(last));
    EXPECT_EQ(tokens.ids[match.index], 65536);
  }
  iree_tokenizer_special_tokens_deinitialize(&tokens);
}

TEST(SpecialTokensSearch, TerminalAtEveryDepth) {
  iree_tokenizer_special_tokens_builder_t builder;
  iree_tokenizer_special_tokens_builder_initialize(iree_allocator_system(),
                                                   &builder);
  char spelling[UINT8_MAX];
  memset(spelling, 'x', sizeof(spelling));
  for (int32_t i = 1; i <= UINT8_MAX; ++i) {
    IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
        &builder, iree_make_string_view(spelling, i), i,
        IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));
  }
  iree_tokenizer_special_tokens_t tokens;
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_build(
      &builder, iree_allocator_system(), &tokens));
  iree_tokenizer_special_tokens_builder_deinitialize(&builder);
  for (int32_t i = 1; i <= UINT8_MAX; ++i) {
    auto input = iree_make_string_view(spelling, i);
    auto closed = iree_tokenizer_special_tokens_find(&tokens, input, true);
    ASSERT_TRUE(closed.complete);
    EXPECT_EQ(tokens.ids[closed.index], i);
    auto open = iree_tokenizer_special_tokens_find(&tokens, input, false);
    ASSERT_EQ(open.offset, 0u);
    EXPECT_EQ(open.complete, i == UINT8_MAX);
    EXPECT_EQ(tokens.ids[open.index], UINT8_MAX);
  }
  iree_tokenizer_special_tokens_deinitialize(&tokens);
}

TEST(SpecialTokensSearch, CollisionAndPrefixPrecedence) {
  iree_tokenizer_special_tokens_builder_t builder;
  iree_tokenizer_special_tokens_builder_initialize(iree_allocator_system(),
                                                   &builder);
  auto add = [&](const char* content, int32_t id,
                 iree_tokenizer_special_token_flags_t flags) {
    IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
        &builder, iree_make_cstring_view(content), id, flags));
  };
  add("abc", 9, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_SINGLE_WORD);
  add("abc", 8, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_SINGLE_WORD);
  add("abc", 7, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_RSTRIP);
  add("abc", 6, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE);
  add("abcd", 5, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_SINGLE_WORD);
  add("abcxyz", 4, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE);
  add("abcuvw", 3, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_LSTRIP);
  add("abcxyz", 2, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_SINGLE_WORD);
  add("word", 1, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_SINGLE_WORD);
  add("word", 0, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE);
  iree_tokenizer_special_tokens_t tokens;
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_build(
      &builder, iree_allocator_system(), &tokens));
  iree_tokenizer_special_tokens_builder_deinitialize(&builder);
  auto check = [&](const char* input, bool final, bool complete, int32_t id,
                   bool repeatable = false) {
    SCOPED_TRACE(input);
    auto match = iree_tokenizer_special_tokens_find(
        &tokens, iree_make_cstring_view(input), final);
    ASSERT_EQ(match.offset, 0u);
    EXPECT_EQ(match.complete, complete);
    EXPECT_EQ(tokens.ids[match.index], id);
    EXPECT_EQ(match.repeatable, repeatable);
  };
  // Incomplete entries supply their flags too. Ties among the longest
  // extensions choose the lexical first. Identical spellings retain order.
  check("abc", false, false, 3);
  check("abcx", false, false, 4);
  check("abc", true, true, 9);
  check("abc?", true, true, 9);
  check("abcd?", true, true, 5);
  check("abcdz", true, true, 7);
  check("abcxy", true, true, 7);
  check("abcuvw", true, true, 3);
  check("abcxyz", false, true, 4, true);
  // Only the spelling is known until its right neighbor or EOF arrives.
  check("word", false, false, 1);
  check("word\xc3", false, false, 1);
  check("wordé", false, true, 0);
  check("word—", false, true, 1);
  check("words", true, true, 0);
  iree_tokenizer_special_tokens_deinitialize(&tokens);
}

TEST(SpecialTokensSearch, EarliestStartThenLongestSpelling) {
  iree_tokenizer_special_tokens_builder_t builder;
  iree_tokenizer_special_tokens_builder_initialize(iree_allocator_system(),
                                                   &builder);
  int32_t next_id = 0;
  for (const char* spelling : {"ab", "abc", "abcdef", "abcé", "zabq",
                               "<|endoftext|>", "<|startoftext|>", "[CLS]"}) {
    IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
        &builder, iree_make_cstring_view(spelling), next_id++,
        IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE));
  }
  iree_tokenizer_special_tokens_t tokens;
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_build(
      &builder, iree_allocator_system(), &tokens));
  iree_tokenizer_special_tokens_builder_deinitialize(&builder);

  // -1 means the view is exhausted. -2 means a spelling is still viable.
  struct Case {
    // Available bytes, possibly ending inside a character.
    const char* text;
    // First possible token start in an open span.
    size_t open_offset;
    // Match when more bytes may arrive.
    int32_t open_id;
    // First complete match when the producer has finished.
    size_t final_offset;
    // Match at end of input.
    int32_t final_id;
  };
  const Case cases[] = {
      {"", 0, -1, 0, -1},
      {"xyz", 2, -2, 3, -1},
      {"a", 0, -2, 1, -1},
      {"ab", 0, -2, 0, 0},
      {"abx", 0, 0, 0, 0},
      {"abcd", 0, -2, 0, 1},
      {"abcdefg", 0, 2, 0, 2},
      {"abc\xc3", 0, -2, 0, 1},
      {"abcé", 0, 3, 0, 3},
      {"zab", 0, -2, 1, 0},
      {"zabc", 1, -2, 1, 1},
      {"zabq", 0, 4, 0, 4},
      {"!zabcdef", 2, 2, 2, 2},
      {".......zabc", 8, -2, 8, 1},
      {".........<", 9, -2, 10, -1},
      {"!<html>", 7, -1, 7, -1},
      {"<|", 0, -2, 2, -1},
      {"<|endof", 0, -2, 7, -1},
      {"<|endoftext|>x", 0, 5, 0, 5},
      {"<|startoftext|>", 0, 6, 0, 6},
      {"<|start[CLS]", 7, 7, 7, 7},
  };
  for (const auto& item : cases) {
    SCOPED_TRACE(item.text);
    auto input = iree_make_cstring_view(item.text);
    for (bool final : {false, true}) {
      SCOPED_TRACE(final);
      auto match = iree_tokenizer_special_tokens_find(&tokens, input, final);
      int32_t expected = final ? item.final_id : item.open_id;
      EXPECT_EQ(match.offset, final ? item.final_offset : item.open_offset);
      ASSERT_EQ(match.complete, expected >= 0);
      if (expected == -1) {
        EXPECT_EQ(match.offset, input.size);
      } else {
        ASSERT_LT(match.offset, input.size);
        ASSERT_LT(match.index, tokens.count);
        auto suffix =
            iree_string_view_substr(input, match.offset, IREE_HOST_SIZE_MAX);
        auto spelling =
            iree_tokenizer_special_tokens_content(&tokens, match.index);
        if (match.complete) {
          EXPECT_EQ(tokens.ids[match.index], expected);
          EXPECT_TRUE(iree_string_view_starts_with(suffix, spelling));
        } else {
          EXPECT_GT(spelling.size, suffix.size);
          EXPECT_TRUE(iree_string_view_starts_with(spelling, suffix));
        }
      }
    }
  }
  iree_tokenizer_special_tokens_deinitialize(&tokens);
}

TEST(SpecialTokensSearch, MatchedEntryIdentifiesSurroundingPolicy) {
  iree_tokenizer_special_tokens_builder_t builder;
  iree_tokenizer_special_tokens_builder_initialize(iree_allocator_system(),
                                                   &builder);
  for (uint8_t flags = 0; flags < 8; ++flags) {
    const char spelling[] = {'t', static_cast<char>('0' + flags)};
    IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_add(
        &builder, iree_make_string_view(spelling, 2), flags, flags));
  }
  iree_tokenizer_special_tokens_t tokens;
  IREE_ASSERT_OK(iree_tokenizer_special_tokens_builder_build(
      &builder, iree_allocator_system(), &tokens));
  iree_tokenizer_special_tokens_builder_deinitialize(&builder);

  for (uint8_t flags = 0; flags < 8; ++flags) {
    for (char before : {' ', '\t', '!', 'x'}) {
      for (char after : {' ', '\n', '!', 'x'}) {
        const char text[] = {before, 't', static_cast<char>('0' + flags),
                             after};
        auto match = iree_tokenizer_special_tokens_find(
            &tokens, iree_make_string_view(text, sizeof(text)), true);
        if ((flags & IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_SINGLE_WORD) &&
            (before == 'x' || after == 'x')) {
          EXPECT_EQ(match.offset, sizeof(text));
          EXPECT_FALSE(match.complete);
        } else {
          ASSERT_TRUE(match.complete);
          EXPECT_EQ(match.offset, 1u);
          EXPECT_EQ(tokens.ids[match.index], flags);
          EXPECT_EQ(tokens.flags[match.index], flags);
        }
      }
    }
  }
  iree_tokenizer_special_tokens_deinitialize(&tokens);
}

TEST(SpecialTokensLifecycle, InitializeDeinitialize) {
  iree_tokenizer_special_tokens_t special_tokens;
  iree_tokenizer_special_tokens_initialize(&special_tokens);

  EXPECT_TRUE(iree_tokenizer_special_tokens_is_empty(&special_tokens));
  EXPECT_EQ(special_tokens.count, 0u);
  EXPECT_EQ(special_tokens.slab, nullptr);

  EXPECT_EQ(iree_tokenizer_special_tokens_safe_prefix_length(&special_tokens,
                                                             IREE_SV("x")),
            1u);

  iree_tokenizer_special_tokens_deinitialize(&special_tokens);

  // After deinitialize, struct should be zeroed.
  EXPECT_EQ(special_tokens.count, 0u);
}

}  // namespace
}  // namespace tokenizer
}  // namespace iree
