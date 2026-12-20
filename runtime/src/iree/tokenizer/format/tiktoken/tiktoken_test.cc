// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/format/tiktoken/tiktoken.h"

#include <cstring>
#include <string>
#include <vector>

#include "iree/base/internal/base64.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/testing/build_allocator.h"
#include "iree/tokenizer/tokenizer.h"
#include "iree/tokenizer/vocab/vocab.h"

namespace {

// Real rank files permute the first 256 single-byte entries. Generate the
// same short, unpadded base64 tokens in either identity or rotated order.
static std::string ByteRanks(int first_byte = 0) {
  std::string data;
  for (int rank = 0; rank < 256; ++rank) {
    const uint8_t byte = static_cast<uint8_t>(first_byte + rank);
    char encoded[4];
    iree_host_size_t length = 0;
    IREE_EXPECT_OK(iree_base64_encode(
        iree_make_const_byte_span(&byte, 1),
        iree_make_mutable_string_view(encoded, sizeof(encoded)), &length));
    data.append(encoded, 2);
    data += " " + std::to_string(rank) + "\n";
  }
  return data;
}

// The split of " th" is " t" + "h" because " t" precedes "th".
static std::string GenerateMinimalTiktokenData(int first_byte = 0) {
  return ByteRanks(first_byte) +
         "aW4= 256\n"   // "in"
         "IHQ= 257\n"   // " t"
         "dGg= 258\n"   // "th"
         "IHRo 259\n";  // " th"
}

// Reserve rank 258 for a special token, as p50k_base does at 50256.
static std::string GenerateGappedTiktokenData() {
  return ByteRanks() + "aW4= 256\nIHQ= 257\ndGg= 259\nIHRo 260\n";
}

// Simple regex that matches words and whitespace (GPT-2 style, simplified).
static const char kTestPattern[] =
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| "
    "?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";

static const iree_tokenizer_tiktoken_config_t kTestConfig = {
    .pattern = IREE_SVL(kTestPattern),
    .special_token_count = 0,
    .special_token_strings = nullptr,
    .special_token_ids = nullptr,
};

class TiktokenTest : public ::testing::Test {
 protected:
  void SetUp() override { allocator_ = iree_allocator_system(); }

  void ExpectEncoding(iree_tokenizer_t* tokenizer, const char* text,
                      const std::vector<int32_t>& expected) {
    std::vector<int32_t> ids(strlen(text));
    iree_host_size_t count = 0;
    IREE_ASSERT_OK(
        iree_tokenizer_encode(tokenizer, iree_make_cstring_view(text),
                              IREE_TOKENIZER_ENCODE_FLAG_NONE,
                              iree_tokenizer_make_token_output(
                                  ids.data(), nullptr, nullptr, ids.size()),
                              allocator_, &count));
    ids.resize(count);
    EXPECT_EQ(ids, expected);
  }

  iree_allocator_t allocator_;
};

//===----------------------------------------------------------------------===//
// Parsing Tests
//===----------------------------------------------------------------------===//

TEST_F(TiktokenTest, ParseEmptyInput) {
  iree_tokenizer_builder_t builder;
  iree_tokenizer_builder_initialize(allocator_, &builder);

  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_tokenizer_parse_tiktoken(iree_string_view_empty(),
                                                      &kTestConfig, &builder));

  iree_tokenizer_builder_deinitialize(&builder);
}

TEST_F(TiktokenTest, ParseInvalidBase64) {
  // Invalid base64 character in token.
  const char* data = "Z!== 0\n";

  iree_tokenizer_builder_t builder;
  iree_tokenizer_builder_initialize(allocator_, &builder);

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_tokenizer_parse_tiktoken(iree_make_cstring_view(data), &kTestConfig,
                                    &builder));

  iree_tokenizer_builder_deinitialize(&builder);
}

TEST_F(TiktokenTest, ParseBackwardRanks) {
  const char* data = "AA 0\nAQ 1\nAg 0\n";

  iree_tokenizer_builder_t builder;
  iree_tokenizer_builder_initialize(allocator_, &builder);

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_tokenizer_parse_tiktoken(iree_make_cstring_view(data), &kTestConfig,
                                    &builder));

  iree_tokenizer_builder_deinitialize(&builder);
}

TEST_F(TiktokenTest, RejectsUnreservedRankGapBeforeAllocation) {
  const char* data = "QQ== 2147483647\n";
  iree::tokenizer::testing::BuildAllocator allocator;
  allocator.fail_at = 0;
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_tokenizer_from_tiktoken(iree_make_cstring_view(data), &kTestConfig,
                                   allocator.allocator(), &tokenizer));
  EXPECT_EQ(tokenizer, nullptr);
  EXPECT_EQ(allocator.allocation_count, 0u);
}

TEST_F(TiktokenTest, RejectsUnconstructibleMergeRanks) {
  const auto alphabet = ByteRanks();
  for (const char* invalid : {
           "YQ== 256\n",            // 'a' already has a single-byte rank.
           "YWJj 256\nYWI= 257\n",  // "abc" cannot depend on a later "ab".
       }) {
    const std::string data = alphabet + invalid;
    iree_tokenizer_t* tokenizer = nullptr;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          iree_tokenizer_from_tiktoken(
                              iree_make_string_view(data.data(), data.size()),
                              &kTestConfig, allocator_, &tokenizer));
    EXPECT_EQ(tokenizer, nullptr);
  }
}

TEST_F(TiktokenTest, ReleasesPartialTokenizerOnAllocationFailure) {
  const std::string data = GenerateMinimalTiktokenData();
  const iree_string_view_t special = IREE_SV("<eos>");
  const int32_t special_id = 260;
  const iree_tokenizer_tiktoken_config_t config = {
      .pattern = IREE_SVL(kTestPattern),
      .special_token_count = 1,
      .special_token_strings = &special,
      .special_token_ids = &special_id,
  };
  iree::tokenizer::testing::TestAllocationFailures(
      [&](iree_allocator_t allocator, iree_tokenizer_t** out_tokenizer) {
        return iree_tokenizer_from_tiktoken(
            iree_make_string_view(data.data(), data.size()), &config, allocator,
            out_tokenizer);
      },
      iree_tokenizer_free);
}

TEST_F(TiktokenTest, OversizedPatternReleasesTheRankedVocabulary) {
  const std::string data = GenerateMinimalTiktokenData();
  const iree_tokenizer_tiktoken_config_t config = {
      .pattern = IREE_SV("(a{65534}b){65534}"),
      .special_token_count = 0,
      .special_token_strings = nullptr,
      .special_token_ids = nullptr,
  };
  iree::tokenizer::testing::BuildAllocator allocator;
  allocator.remaining_bytes = 128 * 1024;
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_tokenizer_from_tiktoken(
                            iree_make_string_view(data.data(), data.size()),
                            &config, allocator.allocator(), &tokenizer));
  EXPECT_EQ(tokenizer, nullptr);
  EXPECT_EQ(allocator.live_count, 0u);
}

TEST_F(TiktokenTest, ParseMissingRank) {
  const char* data = "AA\n";

  iree_tokenizer_builder_t builder;
  iree_tokenizer_builder_initialize(allocator_, &builder);

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_tokenizer_parse_tiktoken(iree_make_cstring_view(data), &kTestConfig,
                                    &builder));

  iree_tokenizer_builder_deinitialize(&builder);
}

TEST_F(TiktokenTest, ParseEmptyPattern) {
  const char* data = "AA 0\n";

  iree_tokenizer_tiktoken_config_t config = {
      .pattern = iree_string_view_empty(),
      .special_token_count = 0,
      .special_token_strings = nullptr,
      .special_token_ids = nullptr,
  };

  iree_tokenizer_builder_t builder;
  iree_tokenizer_builder_initialize(allocator_, &builder);

  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_tokenizer_parse_tiktoken(
                            iree_make_cstring_view(data), &config, &builder));

  iree_tokenizer_builder_deinitialize(&builder);
}

//===----------------------------------------------------------------------===//
// Full Tokenizer Construction
//===----------------------------------------------------------------------===//

TEST_F(TiktokenTest, ConstructFromMinimalData) {
  std::string data = GenerateMinimalTiktokenData();

  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_tiktoken(
      iree_make_string_view(data.data(), data.size()), &kTestConfig, allocator_,
      &tokenizer));

  ASSERT_NE(tokenizer, nullptr);
  iree_tokenizer_free(tokenizer);
}

TEST_F(TiktokenTest, OverlappingClassChangesBpeMergeBoundary) {
  const std::string data = GenerateMinimalTiktokenData();
  const iree_tokenizer_tiktoken_config_t config = {
      .pattern = IREE_SVL(R"([\u0080-\u00FF]x|\p{L}th|.)"),
      .special_token_count = 0,
      .special_token_strings = nullptr,
      .special_token_ids = nullptr,
  };
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_tiktoken(
      iree_make_string_view(data.data(), data.size()), &config, allocator_,
      &tokenizer));

  // Both non-ASCII scalars are in the range, but only the letter enables
  // the second branch. The two bytes of "th" merge only within one match.
  ExpectEncoding(tokenizer, "éth±th", {195, 169, 258, 194, 177, 116, 104});
  iree_tokenizer_free(tokenizer);
}

TEST_F(TiktokenTest, ConstructWithShuffledByteOrder) {
  // Joining "bc" changes both neighboring pairs. The new right pair "bcd"
  // precedes "abc", even though the original left pair "ab" precedes both.
  std::string data = GenerateMinimalTiktokenData(0x21) +
                     "YmM= 260\nYWI= 261\nYmNk 262\nYWJj 263\nYWJjZA== 264\n"
                     "YWE= 265\nYWFh 266\n";

  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_tiktoken(
      iree_make_string_view(data.data(), data.size()), &kTestConfig, allocator_,
      &tokenizer));

  // "!" is rank zero, and " th" keeps its rank in the rotated alphabet.
  EXPECT_TRUE(
      iree_tokenizer_vocab_has_byte_alphabet(iree_tokenizer_vocab(tokenizer)));
  ExpectEncoding(tokenizer, "! the", {0, 259, 'e' - 0x21});
  ExpectEncoding(tokenizer, "abcd", {264});
  ExpectEncoding(tokenizer, "aaa", {266});  // Equal ranks join leftmost.
  iree_tokenizer_free(tokenizer);
}

TEST_F(TiktokenTest, RejectsInvalidUtf8Special) {
  const std::string data = ByteRanks();
  const iree_string_view_t special = IREE_SVL("\xC4");
  const int32_t id = 256;
  const iree_tokenizer_tiktoken_config_t config = {
      .pattern = IREE_SVL(kTestPattern),
      .special_token_count = 1,
      .special_token_strings = &special,
      .special_token_ids = &id,
  };
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_tokenizer_from_tiktoken(
                            iree_make_string_view(data.data(), data.size()),
                            &config, allocator_, &tokenizer));
  EXPECT_EQ(tokenizer, nullptr);
}

TEST_F(TiktokenTest, ConstructWithRankGap) {
  std::string data = GenerateGappedTiktokenData();

  static const iree_string_view_t special_strings[] = {
      IREE_SVL("<|endoftext|>"),
  };
  static const int32_t special_ids[] = {258};

  iree_tokenizer_tiktoken_config_t config = {
      .pattern = IREE_SVL(kTestPattern),
      .special_token_count = 1,
      .special_token_strings = special_strings,
      .special_token_ids = special_ids,
  };

  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_tiktoken(
      iree_make_string_view(data.data(), data.size()), &config, allocator_,
      &tokenizer));

  ExpectEncoding(tokenizer, " the", {260, 'e'});
  iree_tokenizer_free(tokenizer);
}

TEST_F(TiktokenTest, CollidingReservedAndModelSpellingsRoundTrip) {
  auto check = [&](const char* merges, int32_t id,
                   const std::vector<int32_t>& expected) {
    SCOPED_TRACE(merges);
    const std::string data = ByteRanks() + merges;
    const iree_string_view_t special = IREE_SVL("Ġa");
    const iree_tokenizer_tiktoken_config_t config = {
        .pattern = IREE_SVL(kTestPattern),
        .special_token_count = 1,
        .special_token_strings = &special,
        .special_token_ids = &id,
    };
    iree_tokenizer_t* tokenizer = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_from_tiktoken(
        iree_make_string_view(data.data(), data.size()), &config, allocator_,
        &tokenizer));
    ExpectEncoding(tokenizer, " a abĠa", expected);
    char output[16];
    iree_host_size_t length = 0;
    IREE_EXPECT_OK(iree_tokenizer_decode(
        tokenizer, {expected.size(), expected.data()},
        IREE_TOKENIZER_DECODE_FLAG_NONE,
        iree_make_mutable_string_view(output, sizeof(output)), allocator_,
        &length));
    EXPECT_EQ(std::string(output, length), " a abĠa");
    iree_tokenizer_free(tokenizer);
  };
  // The literal special "Ġa" shares its spelling with the mapped " a".
  // First only "ab" is ranked. Then " a" has its own rank, on either
  // side of the reserved ID. " ab" must use the available model pair.
  check("YWI= 257\nIGFi 258\n", 256, {' ', 'a', 258, 256});
  check("IGE= 257\nIGFi 258\n", 256, {257, 258, 256});
  check("IGE= 256\nIGFi 257\n", 258, {256, 257, 258});
}

TEST_F(TiktokenTest, RejectsRankGapNotReservedByConfig) {
  std::string data = GenerateGappedTiktokenData();
  static const iree_string_view_t special_strings[] = {
      IREE_SVL("<|wrong_rank|>"),
  };
  static const int32_t special_ids[] = {257};
  iree_tokenizer_tiktoken_config_t config = {
      .pattern = IREE_SVL(kTestPattern),
      .special_token_count = 1,
      .special_token_strings = special_strings,
      .special_token_ids = special_ids,
  };

  iree_tokenizer_t* tokenizer = nullptr;
  iree_status_t status = iree_tokenizer_from_tiktoken(
      iree_make_string_view(data.data(), data.size()), &config, allocator_,
      &tokenizer);

  EXPECT_EQ(iree_status_code(status), IREE_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(tokenizer, nullptr);
  iree_status_free(status);
}

//===----------------------------------------------------------------------===//
// Predefined Configs
//===----------------------------------------------------------------------===//

TEST(TiktokenConfig, Cl100kBaseConfig) {
  const iree_tokenizer_tiktoken_config_t* config =
      iree_tokenizer_tiktoken_config_cl100k_base();
  EXPECT_GT(config->pattern.size, 0u);
  EXPECT_EQ(config->special_token_count, 5u);
  EXPECT_EQ(config->special_token_ids[0], 100257);
}

TEST(TiktokenConfig, O200kBaseConfig) {
  const iree_tokenizer_tiktoken_config_t* config =
      iree_tokenizer_tiktoken_config_o200k_base();
  EXPECT_GT(config->pattern.size, 0u);
  EXPECT_EQ(config->special_token_count, 2u);
  EXPECT_EQ(config->special_token_ids[0], 199999);
}

TEST(TiktokenConfig, R50kBaseConfig) {
  const iree_tokenizer_tiktoken_config_t* config =
      iree_tokenizer_tiktoken_config_r50k_base();
  EXPECT_GT(config->pattern.size, 0u);
  EXPECT_EQ(config->special_token_count, 1u);
  EXPECT_EQ(config->special_token_ids[0], 50256);
}

TEST(TiktokenConfig, P50kBaseConfig) {
  const iree_tokenizer_tiktoken_config_t* config =
      iree_tokenizer_tiktoken_config_p50k_base();
  EXPECT_GT(config->pattern.size, 0u);
  EXPECT_EQ(config->special_token_count, 1u);
  // <|endoftext|> lives at rank 50256 (the gap in p50k_base's BPE ranks).
  EXPECT_EQ(config->special_token_ids[0], 50256);
}

//===----------------------------------------------------------------------===//
// Graceful Input Handling
//===----------------------------------------------------------------------===//

TEST_F(TiktokenTest, TrailingNewlineHandled) {
  // Tiktoken files typically end with a trailing newline.
  std::string data = GenerateMinimalTiktokenData();
  // Data already ends with newline from the generator. Verify it works.
  ASSERT_EQ(data.back(), '\n');

  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_tiktoken(
      iree_make_string_view(data.data(), data.size()), &kTestConfig, allocator_,
      &tokenizer));
  iree_tokenizer_free(tokenizer);
}

TEST_F(TiktokenTest, EmptyLinesSkipped) {
  std::string data = GenerateMinimalTiktokenData();
  // Insert some empty lines.
  data = "\n\n" + data;

  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_tiktoken(
      iree_make_string_view(data.data(), data.size()), &kTestConfig, allocator_,
      &tokenizer));
  iree_tokenizer_free(tokenizer);
}

//===----------------------------------------------------------------------===//
// Config Lookup Tests
//===----------------------------------------------------------------------===//

TEST_F(TiktokenTest, ConfigByNameReturnsAllStandardEncodings) {
  // All 7 standard OpenAI encoding names must resolve.
  EXPECT_NE(nullptr,
            iree_tokenizer_tiktoken_config_by_name(IREE_SV("cl100k_base")));
  EXPECT_NE(nullptr,
            iree_tokenizer_tiktoken_config_by_name(IREE_SV("o200k_base")));
  EXPECT_NE(nullptr,
            iree_tokenizer_tiktoken_config_by_name(IREE_SV("o200k_harmony")));
  EXPECT_NE(nullptr,
            iree_tokenizer_tiktoken_config_by_name(IREE_SV("r50k_base")));
  EXPECT_NE(nullptr, iree_tokenizer_tiktoken_config_by_name(IREE_SV("gpt2")));
  EXPECT_NE(nullptr,
            iree_tokenizer_tiktoken_config_by_name(IREE_SV("p50k_base")));
  EXPECT_NE(nullptr,
            iree_tokenizer_tiktoken_config_by_name(IREE_SV("p50k_edit")));
}

TEST_F(TiktokenTest, ConfigByNameReturnsNullForUnknown) {
  EXPECT_EQ(nullptr,
            iree_tokenizer_tiktoken_config_by_name(IREE_SV("nonexistent")));
  EXPECT_EQ(nullptr, iree_tokenizer_tiktoken_config_by_name(IREE_SV("")));
}

TEST_F(TiktokenTest, Gpt2ConfigIsR50kBase) {
  // gpt2 is an exact alias for r50k_base.
  EXPECT_EQ(iree_tokenizer_tiktoken_config_by_name(IREE_SV("gpt2")),
            iree_tokenizer_tiktoken_config_by_name(IREE_SV("r50k_base")));
}

TEST_F(TiktokenTest, P50kEditHasFIMTokens) {
  const iree_tokenizer_tiktoken_config_t* config =
      iree_tokenizer_tiktoken_config_p50k_edit();
  ASSERT_NE(nullptr, config);
  // p50k_edit has 4 special tokens: endoftext + 3 FIM.
  EXPECT_EQ(4u, config->special_token_count);

  // Verify FIM tokens are present.
  bool has_fim_prefix = false;
  bool has_fim_middle = false;
  bool has_fim_suffix = false;
  for (iree_host_size_t i = 0; i < config->special_token_count; ++i) {
    if (iree_string_view_equal(config->special_token_strings[i],
                               IREE_SV("<|fim_prefix|>"))) {
      has_fim_prefix = true;
      EXPECT_EQ(50281, config->special_token_ids[i]);
    }
    if (iree_string_view_equal(config->special_token_strings[i],
                               IREE_SV("<|fim_middle|>"))) {
      has_fim_middle = true;
      EXPECT_EQ(50282, config->special_token_ids[i]);
    }
    if (iree_string_view_equal(config->special_token_strings[i],
                               IREE_SV("<|fim_suffix|>"))) {
      has_fim_suffix = true;
      EXPECT_EQ(50283, config->special_token_ids[i]);
    }
  }
  EXPECT_TRUE(has_fim_prefix);
  EXPECT_TRUE(has_fim_middle);
  EXPECT_TRUE(has_fim_suffix);
}

TEST_F(TiktokenTest, O200kHarmonyHasNamedSpecials) {
  const iree_tokenizer_tiktoken_config_t* config =
      iree_tokenizer_tiktoken_config_o200k_harmony();
  ASSERT_NE(nullptr, config);
  // 10 named special tokens.
  EXPECT_EQ(10u, config->special_token_count);

  // Verify a few key tokens.
  bool has_startoftext = false;
  bool has_endoftext = false;
  for (iree_host_size_t i = 0; i < config->special_token_count; ++i) {
    if (iree_string_view_equal(config->special_token_strings[i],
                               IREE_SV("<|startoftext|>"))) {
      has_startoftext = true;
      EXPECT_EQ(199998, config->special_token_ids[i]);
    }
    if (iree_string_view_equal(config->special_token_strings[i],
                               IREE_SV("<|endoftext|>"))) {
      has_endoftext = true;
      EXPECT_EQ(199999, config->special_token_ids[i]);
    }
  }
  EXPECT_TRUE(has_startoftext);
  EXPECT_TRUE(has_endoftext);

  // o200k_harmony uses the same pattern as o200k_base.
  const iree_tokenizer_tiktoken_config_t* base =
      iree_tokenizer_tiktoken_config_o200k_base();
  EXPECT_TRUE(iree_string_view_equal(config->pattern, base->pattern));
}

}  // namespace
