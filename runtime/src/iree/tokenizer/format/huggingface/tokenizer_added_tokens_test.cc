// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "iree/tokenizer/vocab/vocab.h"

namespace {

// Inputs to these helpers are JSON string contents, with escapes preserved.
std::string TokenizerJson(const std::string& normalizer,
                          const std::string& content,
                          const std::string& pre_tokenizer = "null") {
  return R"({"version":"1.0","pre_tokenizer":)" + pre_tokenizer +
         R"(,"normalizer":)" + normalizer +
         R"(,"added_tokens":[
           {"id":10,"content":"[RAW]","single_word":false,
            "lstrip":false,"rstrip":false,"normalized":false,"special":true},
           {"id":11,"content":")" +
         content +
         R"(","single_word":false,"lstrip":false,"rstrip":false,
            "normalized":true,"special":false}],
           "model":{"type":"BPE","vocab":{
             "[UNK]":0,"a":1,"b":2,"c":3,"_":4," ":5,"é":6
           },"merges":[],"unk_token":"[UNK]"}})";
}

void ExpectEncoding(iree_tokenizer_t* tokenizer, const std::string& input,
                    const std::vector<int32_t>& expected) {
  std::vector<int32_t> actual(512);
  iree_host_size_t count = 0;
  IREE_ASSERT_OK(iree_tokenizer_encode(
      tokenizer, iree_make_string_view(input.data(), input.size()),
      IREE_TOKENIZER_ENCODE_FLAG_NONE,
      iree_tokenizer_make_token_output(actual.data(), nullptr, nullptr,
                                       actual.size()),
      iree_allocator_system(), &count));
  actual.resize(count);
  EXPECT_EQ(actual, expected);
}

void ExpectStreamingEncoding(
    iree_tokenizer_t* tokenizer, const std::string& input,
    const std::vector<int32_t>& expected, size_t transform_size = 0,
    iree_allocator_t allocator = iree_allocator_system()) {
  iree_host_size_t state_size = 0;
  IREE_ASSERT_OK(
      iree_tokenizer_encode_state_calculate_size(tokenizer, &state_size));
  std::vector<uint8_t> state_storage(state_size);
  std::vector<uint8_t> transform_storage(
      transform_size
          ? transform_size
          : iree_tokenizer_transform_buffer_recommended_size(input.size()));
  for (size_t split = 0; split <= input.size(); ++split) {
    SCOPED_TRACE(split);
    iree_tokenizer_encode_state_t* state = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_encode_state_initialize(
        tokenizer,
        iree_make_byte_span(state_storage.data(), state_storage.size()),
        iree_make_byte_span(transform_storage.data(), transform_storage.size()),
        iree_tokenizer_offset_run_list_empty(), IREE_TOKENIZER_ENCODE_FLAG_NONE,
        allocator, &state));
    std::vector<int32_t> actual;
    size_t position = 0;
    size_t capacity = 0;
    for (size_t end : {split, input.size()}) {
      bool made_progress = true;
      while (made_progress) {
        int32_t token = 0;
        iree_host_size_t consumed = 0;
        iree_host_size_t count = 0;
        IREE_ASSERT_OK(iree_tokenizer_encode_state_feed(
            state,
            iree_make_string_view(input.data() + position, end - position),
            iree_tokenizer_make_token_output(&token, nullptr, nullptr,
                                             capacity),
            &consumed, &count));
        position += consumed;
        if (count > 0) {
          actual.push_back(token);
        }
        made_progress = consumed > 0 || count > 0 || capacity == 0;
        capacity = 1;
      }
    }
    EXPECT_EQ(position, input.size());
    do {
      int32_t token = -1;
      iree_host_size_t count = 0;
      IREE_ASSERT_OK(iree_tokenizer_encode_state_finalize(
          state, iree_tokenizer_make_token_output(&token, nullptr, nullptr, 1),
          &count));
      ASSERT_TRUE(count || !iree_tokenizer_encode_state_has_pending(state));
      if (count) {
        actual.push_back(token);
      }
    } while (iree_tokenizer_encode_state_has_pending(state));
    EXPECT_EQ(actual, expected);
    iree_tokenizer_encode_state_deinitialize(state);
  }
}

TEST(TokenizerAddedTokensTest, RolesAndControlAreIndependentOfModelFallback) {
  // Version can follow the sections it governs. Even escaped role spellings
  // must resolve before the file storage goes away.
  std::string json = R"({
    "model":{"type":"BPE","byte_level":true,"unk_token":"?",
             "vocab":{"?":0,"a":1,"Ġ":2,"Ġa":3},"merges":[["Ġ","a"]]},
    "piece_normalizer":{"type":"PrefixSpace"},
    "added_tokens":[{"id":4,"content":"<Ġ>","special":false,"control":true,
                     "single_word":false,"normalized":false,"lstrip":false,"rstrip":false}],
    "role_to_token":{"unk_token":"<Ġ>","eos_token":"\u003cĠ>","bos_token":"a"},
    "decoder":{"type":"ByteLevel"},"version":"2.0"
  })";
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(json.c_str()), iree_allocator_system(),
      &tokenizer));
  json.assign(json.size(), '#');
  const auto* vocab = iree_tokenizer_vocab(tokenizer);
  const auto roles = iree_tokenizer_vocab_special_ids(vocab);
  EXPECT_EQ(roles.unk, 4);
  EXPECT_EQ(roles.eos, 4);
  EXPECT_EQ(roles.bos, 1);
  EXPECT_TRUE(iree_any_bit_set(iree_tokenizer_vocab_token_attrs(vocab, 4),
                               IREE_TOKENIZER_TOKEN_ATTR_CONTROL));
  const std::vector<int32_t> expected{3, 4, 2, 0};
  ExpectStreamingEncoding(tokenizer, "a<Ġ>z", expected);
  char output[8];
  iree_host_size_t length = 0;
  IREE_EXPECT_OK(iree_tokenizer_decode(
      tokenizer, {expected.size(), expected.data()},
      IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS,
      iree_make_mutable_string_view(output, sizeof(output)),
      iree_allocator_system(), &length));
  // Hugging Face applies the decoder even to added spellings.
  EXPECT_EQ(std::string(output, length), " a< > ?");
  iree_tokenizer_free(tokenizer);
}

TEST(TokenizerAddedTokensTest, FirstPieceAndUnicodeWhitespaceInSchema2) {
  const iree_string_view_t json = IREE_SV(R"({
    "version":"2.0",
    "piece_normalizer":{"type":"Metaspace","replacement":"_",
                        "prepend":"first","whitespace_match":"any_unicode"},
    "pre_tokenizer":{"type":"Split","pattern":{"String":"_"},
                     "behavior":"MergedWithNext"},
    "model":{"type":"WordLevel","unk_token":"?",
             "vocab":{"?":0,"_parameter":1,"_b":2,"b":3}},
    "added_tokens":[{"id":4,"content":"#","special":true,"control":false,
                     "single_word":false,"normalized":false,"lstrip":false,"rstrip":false}]
  })");
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      json, iree_allocator_system(), &tokenizer));
  ExpectStreamingEncoding(tokenizer, "parameter\u3000b#b", {1, 2, 4, 3});
  ExpectStreamingEncoding(tokenizer, "parameter\t b#b", {1, 2, 4, 3}, 8);
  ExpectStreamingEncoding(tokenizer, "#b", {4, 3});
  iree_tokenizer_free(tokenizer);
}

TEST(TokenizerAddedTokensTest, PiecePrefixesFollowBothMatchingPasses) {
  // Lowercasing makes "B B" match. Replacing its space first would hide
  // the match. Both extracted IDs delimit pieces, even at position zero.
  for (const std::string scheme : {"always", "first", "never"}) {
    SCOPED_TRACE(scheme);
    std::string json = TokenizerJson(
        R"({"type":"Lowercase"})", "b b",
        R"({"type":"Metaspace","replacement":"é","prepend_scheme":")" + scheme +
            R"("})");
    iree_tokenizer_t* tokenizer = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
        iree_make_cstring_view(json.c_str()), iree_allocator_system(),
        &tokenizer));
    const std::vector<int32_t> expected =
        scheme == "always"  ? std::vector<int32_t>{6, 1, 10, 6, 2, 11, 6, 3}
        : scheme == "first" ? std::vector<int32_t>{6, 1, 10, 2, 11, 3}
                            : std::vector<int32_t>{1, 10, 2, 11, 3};
    ExpectStreamingEncoding(tokenizer, "a[RAW]bB Bc", expected, 8);
    ExpectStreamingEncoding(tokenizer, "B B[RAW]éa", {11, 10, 6, 1});
    ExpectStreamingEncoding(tokenizer, "[RAW]a",
                            scheme == "always" ? std::vector<int32_t>{10, 6, 1}
                                               : std::vector<int32_t>{10, 1});
    iree_tokenizer_free(tokenizer);
  }
}

TEST(TokenizerAddedTokensTest, SpaceEndsAnIncompleteUtf8Sequence) {
  std::string json =
      TokenizerJson("null", "b b", R"({"type":"Metaspace","replacement":"_"})");
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(json.c_str()), iree_allocator_system(),
      &tokenizer));
  // The space cannot continue the lead byte. Emit its unknown ID and the
  // next word without growing the caller's workspace.
  ExpectStreamingEncoding(tokenizer, "\xDF a", {4, 0, 4, 1}, 32,
                          iree_allocator_null());
  iree_tokenizer_free(tokenizer);
}

TEST(TokenizerAddedTokensTest, UnicodeWordMarkersAcrossLongWhitespace) {
  std::string json =
      TokenizerJson("null", "b b", R"({"type":"Sequence","pretokenizers":[
        {"type":"WhitespaceSplit"},{"type":"Metaspace","replacement":"_"}]})");
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(json.c_str()), iree_allocator_system(),
      &tokenizer));
  const std::string spaces(1024, ' ');
  ExpectEncoding(tokenizer, "[RAW]a" + spaces + "_cb b" + spaces,
                 {10, 4, 1, 4, 3, 11});
  ExpectEncoding(tokenizer, spaces.substr(1) + "b b", {11});
  ExpectStreamingEncoding(tokenizer, "\t a\u2003_b\t\nc  ", {4, 1, 4, 2, 4, 3});
  iree_tokenizer_free(tokenizer);
}

TEST(TokenizerAddedTokensTest, WhitespaceSplitRetainsUnmarkedWordBoundaries) {
  // An unmarked word still has its own segment. In particular, b and c
  // cannot merge across whitespace when only the first word gets a marker.
  constexpr char kJson[] = R"({
    "pre_tokenizer":{"type":"Sequence","pretokenizers":[
      {"type":"WhitespaceSplit"},
      {"type":"Metaspace","replacement":"_","prepend_scheme":"first"}]},
    "model":{"type":"BPE","vocab":{"_":0,"a":1,"b":2,"c":3,"bc":4},
             "merges":[["b","c"]]}})";
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(kJson), iree_allocator_system(), &tokenizer));
  ExpectStreamingEncoding(tokenizer, "a\tb c", {0, 1, 2, 3});
  ExpectStreamingEncoding(tokenizer, "\u2003abc", {1, 4});
  iree_tokenizer_free(tokenizer);
}

TEST(TokenizerAddedTokensTest, RingPressurePreservesMergesAndLeftStripping) {
  constexpr char kJson[] = R"({
    "normalizer":{"type":"Lowercase"},
    "added_tokens":[{"id":4,"content":"<m>","normalized":true,"lstrip":true,
                     "single_word":false,"rstrip":false,"special":true}],
    "model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2," ":3},
             "merges":[["a","b"]]}})";
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(kJson), iree_allocator_system(), &tokenizer));
  // An eight-byte ring must make room. Omitting '?' exposes another merge.
  ExpectStreamingEncoding(tokenizer, "bababa?babab", {1, 2, 2, 2, 2, 2}, 16,
                          iree_allocator_null());
  // Neither an open run of spaces nor a partial spelling commits the spaces.
  ExpectStreamingEncoding(tokenizer, "ab       <M>ab", {2, 4, 2}, 16);
  iree_tokenizer_free(tokenizer);
}

TEST(TokenizerAddedTokensTest, RankedBpeResolvesTiesInEachSegment) {
  // The literal delimits two opposite overlaps. Repeating both segments
  // exercises the word cache with sparse IDs and single-token output credit.
  const std::string prefix = R"({
    "pre_tokenizer":{"type":"WhitespaceSplit"},
    "added_tokens":[
      {"id":2,"content":"🙂","special":false,"normalized":false,
       "single_word":false,"lstrip":false,"rstrip":false}],
    "model":{"type":"BPE","vocab":{"a":0,"é":1,"aé":3,"éa":256},)";
  const std::string text = "🙂aéa🙂éaé aéa éaé";
  for (const char* rules : {
           R"("ranked_merges":[["a","\u00e9",7],["\u00e9","a",7]])",
           R"("ranked_merges":[["é","a",7],["a","é",7]])",
       }) {
    std::string json = prefix + rules + "}}";
    iree_tokenizer_t* tokenizer = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
        iree_make_cstring_view(json.c_str()), iree_allocator_system(),
        &tokenizer));
    const std::vector<int32_t> ids = {2, 3, 0, 2, 256, 1, 3, 0, 256, 1};
    ExpectEncoding(tokenizer, text, ids);
    ExpectStreamingEncoding(tokenizer, text, ids);
    iree_tokenizer_free(tokenizer);
  }
}

TEST(TokenizerAddedTokensTest, WordLevelLooksUpWholeBaseSpellings) {
  static constexpr char kModel[] = R"({
    "model":{"type":"WordLevel","vocab":{"?":0,"cat":1,"cats":2,"dog":3},
             "unk_token":"?"},
    "normalizer":{"type":"Lowercase"},
    "pre_tokenizer":{"type":"WhitespaceSplit"},
    "added_tokens":[
      {"id":4,"content":"owl","special":false,"normalized":false,
       "single_word":false,"lstrip":false,"rstrip":false},
      {"id":3,"content":"dog","special":true,"normalized":true,
       "single_word":false,"lstrip":false,"rstrip":false}]})";
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      IREE_SV(kModel), iree_allocator_system(), &tokenizer));
  // "OWL" missed the raw matcher. Normalizing it to "owl" cannot make a
  // supplemental entry a model token. A rejected word produces one unknown.
  const std::string text = "CATS catCAT OWL owl DOG";
  ExpectEncoding(tokenizer, text, {2, 0, 0, 4, 3});
  ExpectStreamingEncoding(tokenizer, text, {2, 0, 0, 4, 3});
  iree_tokenizer_free(tokenizer);
}

TEST(TokenizerAddedTokensTest, OnlyRawMatchesCanProduceRawOnlyIds) {
  const std::string prefix = R"({"normalizer":{"type":"Lowercase"},
    "pre_tokenizer":{"type":"WhitespaceSplit"},"added_tokens":[
      {"id":1,"content":"a","special":true,"normalized":false,
       "single_word":false,"lstrip":false,"rstrip":false},
      {"id":2,"content":"<0x62>","special":true,"normalized":false,
       "single_word":false,"lstrip":false,"rstrip":false}],"model":)";
  for (
      const char* model : {
          R"({"type":"BPE","unk_token":"?","vocab":{"?":0},"merges":[],"byte_fallback":true})",
          R"({"type":"Unigram","unk_id":0,"vocab":[["?",0]],"byte_fallback":true})",
          R"({"type":"WordPiece","unk_token":"?","vocab":{"?":0}})",
          R"({"type":"WordLevel","unk_token":"?","vocab":{"?":0}})",
      }) {
    SCOPED_TRACE(model);
    const std::string json = prefix + model + "}";
    iree_tokenizer_t* tokenizer = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
        iree_make_cstring_view(json.c_str()), iree_allocator_system(),
        &tokenizer));
    // A normalized "A" and a byte fallback for "b" both miss the raw
    // matcher. The two literal spellings still select their special IDs.
    ExpectEncoding(tokenizer, "A a b <0x62>", {0, 1, 0, 2});
    iree_tokenizer_free(tokenizer);
  }
}

TEST(TokenizerAddedTokensTest, WordLevelBetweenRawAndNormalizedLiterals) {
  static constexpr char kModel[] = R"({
    "model":{"type":"WordLevel","vocab":{"?":0,"水":1,"x":2,"xx":3," ":4},
             "unk_token":"?"},
    "pre_tokenizer":{"type":"Split","pattern":{"Regex":"[\\s\\S]"},
                     "behavior":"Isolated","invert":false},
    "decoder":{"type":"Fuse"},
    "added_tokens":[
      {"id":5,"content":"[label]","special":false,"normalized":false,
       "single_word":false,"lstrip":false,"rstrip":false},
      {"id":6,"content":" Layout","special":false,"normalized":true,
       "single_word":false,"lstrip":false,"rstrip":false}]})";
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      IREE_SV(kModel), iree_allocator_system(), &tokenizer));
  // Only the literals bypass the character split. The base entry "xx"
  // cannot combine separate segments, including across an input boundary.
  const std::string text = "水  [label]xx Layout🚀";
  const std::vector<int32_t> ids = {1, 4, 4, 5, 2, 2, 6, 0};
  ExpectEncoding(tokenizer, text, ids);
  ExpectStreamingEncoding(tokenizer, text, ids);
  char buffer[64];
  iree_host_size_t written = 0;
  IREE_ASSERT_OK(iree_tokenizer_decode(
      tokenizer, {ids.size(), ids.data()}, IREE_TOKENIZER_DECODE_FLAG_NONE,
      iree_make_mutable_string_view(buffer, sizeof(buffer)),
      iree_allocator_system(), &written));
  EXPECT_EQ(std::string(buffer, written), "水  [label]xx Layout?");
  iree_tokenizer_free(tokenizer);
}

TEST(TokenizerAddedTokensTest, WordLevelUsesByteLevelSpellingsForLookup) {
  static constexpr char kModel[] = R"({
    "model":{"type":"WordLevel","vocab":{"?":0,"cat":1,"Ġcat":2,"ĠÃ©":3},
             "unk_token":"?"},
    "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,
                     "trim_offsets":false,"use_regex":true}})";
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      IREE_SV(kModel), iree_allocator_system(), &tokenizer));
  const std::string text = "cat cat é éé cats";
  ExpectEncoding(tokenizer, text, {1, 2, 3, 0, 0});
  ExpectStreamingEncoding(tokenizer, text, {1, 2, 3, 0, 0});
  iree_tokenizer_free(tokenizer);
}

TEST(TokenizerAddedTokensTest, DeclaredNormalizerProducesMatchingSpelling) {
  // The declared normalizer applies to normalized added-token patterns and
  // unmatched input spans. Vocabulary spelling and raw matching are preserved.
  struct TestCase {
    // Declared normalizer JSON, excluding pre-tokenizer transformations.
    const char* normalizer;
    // Original added-token content as JSON string contents.
    const char* content;
    // Input whose normalized representation matches the normalized pattern.
    const char* input;
    // Original vocabulary spelling after JSON unescaping.
    const char* original;
  } cases[] = {
      {R"({"type":"Lowercase"})", "AB", "ab", "AB"},
      {R"({"type":"Prepend","prepend":"_"})", "ab", "ab", "ab"},
      {R"({"type":"Strip","strip_left":true,"strip_right":true})", " ab ", "ab",
       " ab "},
      {R"({"type":"NFC"})", "e\\u0301", "é", "e\u0301"},
      {R"({"type":"NFC"})", "Ḋ\\u0323", "Ḍ\u0307", "Ḋ\u0323"},
      {R"({"type":"NFKC"})", "Ａ\\u030a", "Å", "Ａ\u030A"},
      {R"({"type":"BertNormalizer","clean_text":true,"handle_chinese_chars":true,
           "strip_accents":null,"lowercase":true})",
       "a\\u1715\\u302Eb", "A\u302E\u200D\u1715B", "a\u1715\u302Eb"},
      {R"({"type":"Sequence","normalizers":[
             {"type":"NFD"},{"type":"StripAccents"},
             {"type":"Lowercase"}]})",
       "É", "é", "É"},
      {R"({"type":"Sequence","normalizers":[
             {"type":"NFC"},
             {"type":"Replace","pattern":{"String":"é"},"content":"ab"}]})",
       "e\\u0301", "ab", "e\u0301"},
  };
  for (const auto& item : cases) {
    SCOPED_TRACE(item.normalizer);
    std::string json = TokenizerJson(item.normalizer, item.content);
    iree_tokenizer_builder_t builder;
    iree_tokenizer_builder_initialize(iree_allocator_system(), &builder);
    IREE_ASSERT_OK(iree_tokenizer_parse_huggingface_json(
        iree_make_string_view(json.data(), json.size()), &builder));
    auto spelling = iree_tokenizer_vocab_token_text(builder.vocab, 11);
    EXPECT_EQ(std::string(spelling.data, spelling.size), item.original);
    iree_tokenizer_t* tokenizer = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_builder_build(&builder, &tokenizer));
    iree_tokenizer_builder_deinitialize(&builder);
    ExpectEncoding(tokenizer, item.input, {11});
    ExpectStreamingEncoding(tokenizer, item.input, {11});
    ExpectEncoding(tokenizer, "[RAW]", {10});
    ExpectStreamingEncoding(tokenizer, "[RAW]", {10});
    iree_tokenizer_free(tokenizer);
  }
}

TEST(TokenizerAddedTokensTest, EmptyNormalizedPatternDoesNotMatch) {
  std::string json = TokenizerJson(
      R"({"type":"Strip","strip_left":true,"strip_right":true})", "   ");
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      iree_make_string_view(json.data(), json.size()), iree_allocator_system(),
      &tokenizer));
  ExpectEncoding(tokenizer, "", {});
  ExpectEncoding(tokenizer, "   ", {});
  ExpectEncoding(tokenizer, "a", {1});
  ExpectEncoding(tokenizer, "[RAW]", {10});
  iree_tokenizer_free(tokenizer);
}

TEST(TokenizerAddedTokensTest, NormalizedPatternCapacity) {
  // The stored matching pattern has a one-byte length. Apply that bound to
  // the normalized spelling, including output retained until finalization.
  for (size_t count : {size_t{254}, size_t{255}}) {
    SCOPED_TRACE(count);
    std::string content(count, 'a');
    std::string json =
        TokenizerJson(R"({"type":"Prepend","prepend":"_"})", content);
    iree_tokenizer_t* tokenizer = nullptr;
    auto status = iree_tokenizer_from_huggingface_json(
        iree_make_string_view(json.data(), json.size()),
        iree_allocator_system(), &tokenizer);
    if (count == 254) {
      IREE_ASSERT_OK(status);
      ExpectEncoding(tokenizer, content, {11});
    } else {
      IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
      EXPECT_EQ(tokenizer, nullptr);
    }
    iree_tokenizer_free(tokenizer);
  }
}

TEST(TokenizerAddedTokensTest, ErasedSuffixAtPatternCapacity) {
  // The input can exceed the matching capacity when normalization erases its
  // suffix. Filling the result must not prevent consuming that final suffix.
  std::string input(255, 'a');
  std::string json =
      TokenizerJson(R"({"type":"Strip","strip_left":true,"strip_right":true})",
                    input + "   ");
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      iree_make_string_view(json.data(), json.size()), iree_allocator_system(),
      &tokenizer));
  ExpectEncoding(tokenizer, input, {11});
  iree_tokenizer_free(tokenizer);
}

TEST(TokenizerAddedTokensTest, ComposedExpansionExceedsMatchingCapacity) {
  std::string normalizer =
      R"({"type":"Sequence","normalizers":[
        {"type":"Replace","pattern":{"String":"a"},"content":")" +
      std::string(32, 'b') +
      R"("},{"type":"Replace","pattern":{"String":"b"},"content":")" +
      std::string(32, 'c') + R"("}]})";
  std::string json = TokenizerJson(normalizer, "a");
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_tokenizer_from_huggingface_json(
                            iree_make_string_view(json.data(), json.size()),
                            iree_allocator_system(), &tokenizer));
  EXPECT_EQ(tokenizer, nullptr);
}

TEST(TokenizerAddedTokensTest, ComposedExpansionThenContractionMatches) {
  std::string normalizer =
      R"({"type":"Sequence","normalizers":[
        {"type":"Replace","pattern":{"String":"a"},"content":")" +
      std::string(32, 'b') + R"("},{"type":"Replace","pattern":{"String":")" +
      std::string(32, 'b') + R"("},"content":"c"}]})";
  std::string input(20, 'a');
  std::string json = TokenizerJson(normalizer, input);
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      iree_make_string_view(json.data(), json.size()), iree_allocator_system(),
      &tokenizer));
  ExpectEncoding(tokenizer, input, {11});
  ExpectStreamingEncoding(tokenizer, input, {11});
  iree_tokenizer_free(tokenizer);
}

TEST(TokenizerAddedTokensTest, WideDictionariesOnBothSidesOfNormalization) {
  std::string json = R"({"normalizer":{"type":"Lowercase"},"added_tokens":[)";
  std::string text;
  std::vector<int32_t> ids;
  for (char letter = 'A'; letter <= 'Z'; ++letter) {
    for (bool normalized : {false, true}) {
      std::string spelling(1, letter);
      spelling += normalized ? "#" : "@";
      if (!ids.empty()) {
        json += ",";
      }
      ids.push_back(static_cast<int32_t>(ids.size()) + 1);
      json += R"({"id":)" + std::to_string(ids.back()) + R"(,"content":")" +
              spelling +
              R"(","single_word":false,"lstrip":false,"rstrip":false,
                   "special":false,"normalized":)" +
              (normalized ? "true" : "false") + "}";
      text += spelling;
    }
  }
  json += R"(],"model":{"type":"WordLevel","vocab":{"?":0},"unk_token":"?"}})";
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      iree_make_string_view(json.data(), json.size()), iree_allocator_system(),
      &tokenizer));
  ExpectEncoding(tokenizer, text, ids);
  ExpectStreamingEncoding(tokenizer, text, ids);
  iree_tokenizer_free(tokenizer);
}

TEST(TokenizerAddedTokensTest, AllocationFailureReleasesBothCollections) {
  // Exercise every allocation including failure of the normalized index after
  // the raw index is complete, without relying on either collection's layout.
  auto allocate = [](void* self, iree_allocator_command_t command,
                     const void* params,
                     void** inout_pointer) -> iree_status_t {
    auto& remaining = *static_cast<size_t*>(self);
    if (command != IREE_ALLOCATOR_COMMAND_FREE) {
      if (!remaining) {
        return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
      }
      --remaining;
    }
    auto allocator = iree_allocator_system();
    return allocator.ctl(allocator.self, command, params, inout_pointer);
  };
  const std::string json = TokenizerJson(R"({"type":"Lowercase"})", "ABC");
  const auto input = iree_make_string_view(json.data(), json.size());
  size_t remaining = SIZE_MAX;
  iree_allocator_t allocator = {&remaining, allocate};
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(
      iree_tokenizer_from_huggingface_json(input, allocator, &tokenizer));
  iree_tokenizer_free(tokenizer);
  const size_t allocations = SIZE_MAX - remaining;
  for (size_t i = 0; i < allocations; ++i) {
    SCOPED_TRACE(i);
    remaining = i;
    tokenizer = nullptr;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        iree_tokenizer_from_huggingface_json(input, allocator, &tokenizer));
    EXPECT_EQ(tokenizer, nullptr);
    iree_tokenizer_free(tokenizer);
  }
}

}  // namespace
