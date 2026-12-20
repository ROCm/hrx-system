// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// HuggingFace JSON format tests for tokenizer.
//
// These tests load tokenizers from embedded HuggingFace JSON configs and verify
// correct behavior. They complement the builder-API tests in
// tokenizer_encode_test.cc by testing the full JSON loading pipeline with
// realistic configurations.
//
// Buffer/chunk invariance tests verify that tokenizer produces identical
// output across different transform buffer sizes and chunk feeding patterns.

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "iree/tokenizer/testdata/streaming_testdata.h"
#include "iree/tokenizer/tokenizer.h"
#include "iree/tokenizer/tokenizer_test_util.h"

namespace iree::tokenizer {
namespace {

//===----------------------------------------------------------------------===//
// Test Utilities
//===----------------------------------------------------------------------===//

static iree_string_view_t GetEmbeddedFile(const char* name) {
  const struct iree_file_toc_t* toc =
      iree_tokenizer_streaming_testdata_create();
  for (size_t i = 0; i < iree_tokenizer_streaming_testdata_size(); ++i) {
    if (strcmp(toc[i].name, name) == 0) {
      return iree_make_string_view(toc[i].data, toc[i].size);
    }
  }
  return iree_string_view_empty();
}

using testing::EncodeStreaming;
using testing::TokenizerPtr;

static iree::StatusOr<TokenizerPtr> LoadTokenizer(const char* filename) {
  iree_string_view_t json = GetEmbeddedFile(filename);
  if (json.size == 0) {
    return iree_make_status(IREE_STATUS_NOT_FOUND, "file '%s' not in testdata",
                            filename);
  }
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_RETURN_IF_ERROR(iree_tokenizer_from_huggingface_json(
      json, iree_allocator_system(), &tokenizer));
  return TokenizerPtr(tokenizer);
}

// Encodes text using the one-shot API.
static StatusOr<std::vector<iree_tokenizer_token_id_t>> EncodeOneShot(
    iree_tokenizer_t* tokenizer, iree_string_view_t text) {
  std::vector<iree_tokenizer_token_id_t> ids(256);
  iree_host_size_t count = 0;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_encode(tokenizer, text, IREE_TOKENIZER_ENCODE_FLAG_NONE,
                            iree_tokenizer_make_token_output(
                                ids.data(), nullptr, nullptr, ids.size()),
                            iree_allocator_system(), &count));
  ids.resize(count);
  return ids;
}

//===----------------------------------------------------------------------===//
// UTF-8 Input Credit
//===----------------------------------------------------------------------===//

TEST(TokenizerBufferCreditTest, CompleteUnicodeDoesNotWaitForAnotherChunk) {
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      IREE_SV(R"({"normalizer":{"type":"Lowercase"},
        "model":{"type":"BPE","vocab":{"a":0,"β":1,"中":2,"🦊":3},
                 "merges":[]}})"),
      iree_allocator_system(), &tokenizer));
  TokenizerPtr owner(tokenizer);
  int32_t token_id = 0;
  for (const char* character : {"β", "中", "🦊"}) {
    ++token_id;
    std::string text = "a";
    std::vector<int32_t> expected = {0};
    for (size_t i = 0; i < 17; ++i) {
      text += character;
      expected.push_back(token_id);
    }
    text += "a";
    expected.push_back(0);
    for (size_t buffer_size : {8, 16, 32}) {
      for (size_t chunk_size : {1, 2, 3, 128}) {
        for (size_t output_capacity : {1, 32}) {
          SCOPED_TRACE(character);
          SCOPED_TRACE(buffer_size);
          SCOPED_TRACE(chunk_size);
          SCOPED_TRACE(output_capacity);
          IREE_ASSERT_OK_AND_ASSIGN(
              auto actual,
              EncodeStreaming(tokenizer,
                              iree_make_string_view(text.data(), text.size()),
                              buffer_size, chunk_size, output_capacity));
          EXPECT_EQ(actual, expected);
        }
      }
    }
  }
}

//===----------------------------------------------------------------------===//
// Regex Normalization and Pre-Tokenization
//===----------------------------------------------------------------------===//

TEST(TokenizerRegexTest, OverlappingClassesPreserveBpeInput) {
  struct Case {
    // Pattern encoded as JSON string contents.
    const char* pattern;
    // Unnormalized UTF-8 text.
    const char* input;
    // Tokens left after removing the matches.
    std::vector<int32_t> ids;
  };
  const Case cases[] = {
      {R"([\u00E9]x|[\u00E9]y)", "aéxéyb", {0, 1}},
      {R"([\u0080-\u00FF]x|\\p{L}y)", "aéxéy±x±yb", {0, 5, 4, 1}},
      {R"((?i:[^a\u00E9])+)", "xA±aéyb", {6, 0, 2}},
      {R"(\u00E9x$|\u00E9(?!q)|\\p{L}x)", "aéxbéx", {0, 3, 1}},
      {R"((é(?!q))b{0}|éx)", "aéxb", {0, 3, 1}},
      {R"(é(?!q)(?:()|b{0}c{0}){1,4}|éx)", "aéxb", {0, 3, 1}},
      {R"(\\p{Z}|\\p{C})", "a\u00A0é\u0085b", {0, 2, 1}},
  };
  // With no merges, removing delimiters before BPE and deleting their text
  // during normalization must agree, even with a single output slot.
  for (const auto& item : cases) {
    SCOPED_TRACE(item.pattern);
    for (bool replace : {false, true}) {
      SCOPED_TRACE(replace);
      std::string json = R"({
        "model":{"type":"BPE","vocab":{"a":0,"b":1,"é":2,"x":3,"y":4,
                                      "±":5,"A":6,"<unk>":7},
                 "merges":[],"unk_token":"<unk>"},)";
      json += replace ? R"("normalizer":{"type":"Replace","content":"",)"
                      : R"("pre_tokenizer":{"type":"Split","behavior":"Removed",
                                           "invert":false,)";
      json += R"("pattern":{"Regex":")";
      json += item.pattern;
      json += R"("}}})";
      iree_tokenizer_t* tokenizer = nullptr;
      IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
          iree_make_string_view(json.data(), json.size()),
          iree_allocator_system(), &tokenizer));
      TokenizerPtr owner(tokenizer);
      const auto input = iree_make_cstring_view(item.input);
      IREE_ASSERT_OK_AND_ASSIGN(auto ids, EncodeOneShot(tokenizer, input));
      EXPECT_EQ(ids, item.ids);
      for (size_t chunk = 1; chunk <= input.size; ++chunk) {
        SCOPED_TRACE(chunk);
        IREE_ASSERT_OK_AND_ASSIGN(
            auto streamed, EncodeStreaming(tokenizer, input, 64, chunk, 1));
        EXPECT_EQ(streamed, item.ids);
      }
    }
  }
}

// The transform buffer owns the unfinished prefix. A failed first path
// must expose the match starting inside it, even when the source arrived in
// chunks and the prefix is longer than the regex rewind buffer.
TEST(TokenizerRegexTest, SplitReplaysTheUncommittedTransformSpan) {
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(IREE_SVL(R"({
        "model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"!":3},
                 "merges":[]},
        "pre_tokenizer":{"type":"Split","behavior":"Removed","invert":false,
                         "pattern":{"Regex":"ab+c|b+"}}
      })"),
                                                      iree_allocator_system(),
                                                      &tokenizer));
  TokenizerPtr owner(tokenizer);
  struct Case {
    // Reject the first alternative, complete it, or end inside it.
    const char* suffix;
    // Token IDs from the remaining text.
    std::vector<int32_t> ids;
  };
  const Case cases[] = {{"!", {0, 3}}, {"c!", {3}}, {"", {0}}};
  for (const auto& [suffix, expected] : cases) {
    SCOPED_TRACE(suffix);
    const std::string text = "a" + std::string(512, 'b') + suffix;
    const auto input = iree_make_string_view(text.data(), text.size());
    IREE_ASSERT_OK_AND_ASSIGN(auto ids, EncodeOneShot(tokenizer, input));
    EXPECT_EQ(ids, expected);
    for (size_t chunk : {1u, 32u, 257u, 513u}) {
      SCOPED_TRACE(chunk);
      IREE_ASSERT_OK_AND_ASSIGN(
          auto streamed, EncodeStreaming(tokenizer, input, 2048, chunk, 1));
      EXPECT_EQ(streamed, expected);
    }
  }
}

//===----------------------------------------------------------------------===//
// BPE ByteLevel Tests
//===----------------------------------------------------------------------===//

// To inspect the reference IDs and spellings with Hugging Face tokenizers
// 0.23.3, load the same fixture from this directory.
//
//   from tokenizers import Tokenizer
//   tok = Tokenizer.from_file("testdata/bpe_bytelevel_minimal.json")
//   e = tok.encode("hello world", add_special_tokens=False)
//   print(e.ids, e.tokens)  # [98, 105, 110] ['he', 'llo', 'Ġworld']
TEST(BPEByteLevelTest, ExactIdsWithWholeAndIncrementalInput) {
  IREE_ASSERT_OK_AND_ASSIGN(auto tokenizer,
                            LoadTokenizer("bpe_bytelevel_minimal.json"));
  struct Case {
    // UTF-8 input to the ByteLevel pipeline.
    const char* text;
    // IDs in the reference vocabulary.
    std::vector<int32_t> expected;
  };
  const Case cases[] = {
      {"", {}},
      {"a", {64}},
      // "l l" at rank 1 wins before "he l" at rank 9. Although the vocab
      // contains "hello" (109), the merge order gives "he" and "llo".
      {"hello", {98, 105}},
      {"hello world", {98, 105, 110}},
      // Ġ represents a space (94). "h e" wins before "Ġt h", so " the"
      // gives "Ġt" and "he" even when the space arrives in its own feed.
      {"hello the world", {98, 105, 95, 98, 110}},
      {"  hello   world  ", {94, 94, 98, 105, 94, 94, 110, 94, 94}},
      {"The quick brown fox",
       {51, 98, 94, 80, 84, 72, 66, 74, 94, 65, 81, 78, 86, 77, 94, 69, 78,
        87}},
      {"12345", {16, 17, 18, 19, 20}},
      {"!@#$%^&*()", {0, 31, 2, 3, 4, 61, 5, 9, 7, 8}},
      // With single_word=false, the literal still matches between letters.
      // The unprefixed "world" after it gives "w" and "orld". An incomplete
      // spelling at EOF falls back to ordinary BPE.
      {"x<|endoftext|>y", {87, 111, 88}},
      {"hello<|endoftext|>world", {98, 105, 111, 86, 108}},
      {"<|end", {27, 91, 68, 77, 67}},
  };
  for (const auto& test : cases) {
    SCOPED_TRACE(test.text);
    auto text = iree_make_cstring_view(test.text);
    IREE_ASSERT_OK_AND_ASSIGN(auto direct,
                              EncodeOneShot(tokenizer.get(), text));
    EXPECT_EQ(direct, test.expected);
    IREE_ASSERT_OK_AND_ASSIGN(
        auto streamed,
        EncodeStreaming(tokenizer.get(), text, /*buffer_size=*/8,
                        /*chunk_size=*/1, /*output_capacity=*/1));
    EXPECT_EQ(streamed, test.expected);
  }
}

TEST(BPEByteLevelTest, SegmentCrossesTransformCapacity) {
  IREE_ASSERT_OK_AND_ASSIGN(auto tokenizer,
                            LoadTokenizer("bpe_bytelevel_minimal.json"));
  // The 128-byte allocation can hold 64 live bytes.
  for (size_t size : {63, 64, 65}) {
    SCOPED_TRACE(size);
    std::string text(size, 'a');
    IREE_ASSERT_OK_AND_ASSIGN(
        auto ids,
        EncodeStreaming(tokenizer.get(), iree_make_cstring_view(text.c_str()),
                        /*buffer_size=*/128));
    EXPECT_EQ(ids, std::vector<int32_t>(size, 64));
  }
}

TEST(BPEByteLevelTest, EmptyFeedPreservesPartialLiteral) {
  // The empty chunk arrives after a viable prefix. Only finalize ends the
  // stream, so the surrounding chunks still have to yield a single ID.
  IREE_ASSERT_OK_AND_ASSIGN(auto tokenizer,
                            LoadTokenizer("bpe_bytelevel_minimal.json"));
  IREE_ASSERT_OK_AND_ASSIGN(
      auto storage,
      testing::EncodeStateStorage::Allocate(
          tokenizer.get(), 8, 0, IREE_TOKENIZER_ENCODE_FLAG_AT_INPUT_START));
  int32_t id = -1;
  auto output = iree_tokenizer_make_token_output(&id, nullptr, nullptr, 1);
  iree_host_size_t count = 0;
  for (const char* chunk : {"<|end", "", "oftext|>"}) {
    auto input = iree_make_cstring_view(chunk);
    iree_host_size_t consumed = 0;
    iree_host_size_t produced = 0;
    IREE_ASSERT_OK(iree_tokenizer_encode_state_feed(
        storage.state(), input, output, &consumed, &produced));
    ASSERT_EQ(consumed, input.size);
    count += produced;
  }
  iree_host_size_t final_count = 0;
  IREE_ASSERT_OK(iree_tokenizer_encode_state_finalize(storage.state(), output,
                                                      &final_count));
  EXPECT_FALSE(iree_tokenizer_encode_state_has_pending(storage.state()));
  EXPECT_EQ(count + final_count, 1u);
  EXPECT_EQ(id, 111);
}

//===----------------------------------------------------------------------===//
// Added Token Matching
//===----------------------------------------------------------------------===//

TEST(AddedTokenSearchTest, ConstraintsUseLogicalSpanNeighbors) {
  for (bool v2 : {false, true}) {
    const std::string json =
        std::string(v2 ? R"({"version":"2.0","model":{"byte_level":false,)"
                       : R"({"model":{)") +
        R"("type":"BPE","vocab":{"#":0,"c":1,"a":2,"t":3},"merges":[]},
           "added_tokens":[
             {"id":4,"content":"##","normalized":false,"single_word":true,
              "lstrip":false,"rstrip":false,"special":false,"control":false},
             {"id":5,"content":"zz","normalized":false,"single_word":false,
              "lstrip":false,"rstrip":true,"special":false,"control":false},
             {"id":6,"content":"cat","normalized":true,"single_word":true,
              "lstrip":false,"rstrip":false,"special":false,"control":false},
             {"id":7,"content":"ca","normalized":true,"single_word":false,
              "lstrip":false,"rstrip":false,"special":false,"control":false},
             {"id":8,"content":"at","normalized":true,"single_word":false,
              "lstrip":false,"rstrip":false,"special":false,"control":false},
             {"id":9,"content":" a","normalized":false,"single_word":false,
              "lstrip":false,"rstrip":false,"special":false,"control":false},
             {"id":10,"content":"\t","normalized":false,"single_word":false,
              "lstrip":true,"rstrip":true,"special":false,"control":false}]})";
    iree_tokenizer_t* tokenizer = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
        iree_make_cstring_view(json.c_str()), iree_allocator_system(),
        &tokenizer));
    TokenizerPtr owner(tokenizer);
    auto check = [&](const char* text, std::vector<int32_t> expected) {
      SCOPED_TRACE(text);
      for (size_t chunk : {0, 1}) {
        IREE_ASSERT_OK_AND_ASSIGN(
            auto ids, EncodeStreaming(tokenizer, iree_make_cstring_view(text),
                                      8, chunk, 1));
        EXPECT_EQ(ids, expected);
      }
    };
    // A raw token is still a neighbor for raw matches, but starts a new
    // normalized span. Neither the input window nor output credit does.
    check("zz## zzcat", {5, 0, 0, 5, 6});
    check("é## ##_ ##\u200d ##🙂 —##", {0, 0, 0, 0, 0, 0, 4, 4});
    // Both schemas reject the longest spelling in "cats". Only 2.0 can
    // find "at" inside it. Neither can take the shorter "ca" at its start.
    const std::vector<int32_t> rejected =
        v2 ? std::vector<int32_t>{1, 8} : std::vector<int32_t>{1, 2, 3};
    check("cats", rejected);
    check("\u0301cat", rejected);
    check("cat", {6});
    // A right strip can overlap the next spelling only in schema 1.0.
    // The tab's own left strip leaves it empty in that overlap.
    check("zz\t a", {5, v2 ? 2 : 9});
    // A newer Alphabetic character and a post-Unicode-8 decimal digit
    // change membership in opposite directions.
    check("\U0001E6C0## ##\U0001E950",
          v2 ? std::vector<int32_t>{0, 0, 4} : std::vector<int32_t>{4, 0, 0});
  }
}

TEST(AddedTokenSearchTest, MetaspaceRetainsSpellingAndUndecidedSpaces) {
  std::string spelling(255, 'x');
  std::string json = R"({
    "model":{"type":"BPE","merges":[],"vocab":{"!":0,"🙂":1,"▁":2,"x":3}},
    "pre_tokenizer":{"type":"Metaspace","replacement":"▁","split":true,
                     "prepend_scheme":"always"},
    "added_tokens":[{"id":4,"content":")" +
                     spelling + R"(","single_word":true,
      "lstrip":true,"rstrip":false,"normalized":true,"special":false}]})";
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(json.c_str()), iree_allocator_system(),
      &tokenizer));
  TokenizerPtr owner(tokenizer);
  auto check = [&](const std::string& text,
                   const std::vector<int32_t>& expected) {
    IREE_ASSERT_OK_AND_ASSIGN(
        auto ids,
        EncodeStreaming(tokenizer, iree_make_cstring_view(text.c_str()), 16, 0,
                        1));
    EXPECT_EQ(ids, expected);
  };
  // The spelling fits the 512-byte window but its last neighbor byte does
  // not. The released prefix must make room for the entire neighbor.
  const std::string padding(254, '!');
  std::vector<int32_t> expected(1 + padding.size(), 0);
  expected.front() = 2;  // Prepended Metaspace marker.
  expected.insert(expected.end(), {4, 2, 1});
  check(padding + spelling + "🙂", expected);

  // A run longer than the window produces tentative markers. Only the
  // right neighbor decides whether any of them may reach the segmenter.
  std::string prefix = "!" + std::string(513, ' ') + spelling;
  check(prefix + "🙂", {2, 0, 4, 2, 1});
  expected = {2, 0};
  expected.insert(expected.end(), 513, 2);
  expected.insert(expected.end(), 256, 3);
  check(prefix + "x", expected);
}

// Post-normalization special tokens have normalized=true and are matched AFTER
// the normalizer runs. This test suite verifies correct behavior when these
// tokens appear in various positions and streaming scenarios.

static constexpr char kAddedTokenSearchTokenizerJson[] = R"({
    "model": {
      "type": "BPE",
      "vocab": {"<":0,"x":1,"k":2,"e":3,"y":4,"a":5,"b":6,
                "c":7,"d":8,"f":9,"z":10,"Ġ":11},
      "merges": []
    },
    "added_tokens": [
      {"id":12,"content":"<tag>","normalized":true,"special":false,
       "single_word":false,"lstrip":false,"rstrip":false},
      {"id":13,"content":"key","normalized":true,"special":false,
       "single_word":false,"lstrip":false,"rstrip":false},
      {"id":14,"content":"｜call｜","normalized":true,"special":false,
       "single_word":false,"lstrip":false,"rstrip":false},
      {"id":15,"content":"abcdef","normalized":true,"special":true,
       "single_word":false,"lstrip":false,"rstrip":false},
      {"id":16,"content":"bc","normalized":true,"special":false,
       "single_word":false,"lstrip":false,"rstrip":false},
      {"id":17,"content":"xyz","normalized":true,"special":true,
       "single_word":false,"lstrip":false,"rstrip":false}
    ],
    "pre_tokenizer": {"type":"Sequence","pretokenizers":[
      {"type":"Split","pattern":{"Regex":"[0-9]+"},
       "behavior":"Isolated","invert":false},
      {"type":"ByteLevel","add_prefix_space":false,
       "trim_offsets":false,"use_regex":true}
    ]}
  })";

TEST(AddedTokenSearchTest, RejectedPrefixesPreserveLaterMatches) {
  // Normalized token search must find the earliest viable start, including
  // starts inside a rejected or incomplete longer candidate. The sequence
  // pre-tokenizer also borrows an input view while expanding a large parent
  // span; output backpressure must preserve that view's added-token boundary.
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(kAddedTokenSearchTokenizerJson),
      iree_allocator_system(), &tokenizer));
  TokenizerPtr owner(tokenizer);
  struct Case {
    // Complete UTF-8 input, with no implicit chunk boundaries.
    std::string text;
    // Exact token IDs from the vocabulary and added-token precedence.
    std::vector<int32_t> expected;
  };
  std::vector<Case> cases = {{"key", {13}},
                             {"<key", {0, 13}},
                             {"x<key", {1, 0, 13}},
                             {"<｜call｜", {0, 14}},
                             {"x<｜call｜", {1, 0, 14}},
                             {"abcxyz", {5, 16, 17}},
                             {"abckey", {5, 16, 13}},
                             {"abc", {5, 16}},
                             {"abcde", {5, 16, 8, 3}},
                             {"abcdef", {15}},
                             {"<keykey", {0, 13, 13}},
                             {"x<", {1, 0}}};
  for (size_t prefix_count : {63, 64, 65, 97, 127, 128, 129, 257}) {
    std::string prefix;
    std::vector<int32_t> expected;
    for (size_t i = 0; i < prefix_count; ++i) {
      prefix += "x ";
      expected.insert(expected.end(), {1, 11});
    }
    expected.insert(expected.end(), {0, 14});
    cases.push_back({prefix + "<｜call｜", expected});
  }
  for (const auto& test : cases) {
    SCOPED_TRACE(test.text);
    iree_string_view_t text =
        iree_make_string_view(test.text.data(), test.text.size());
    std::vector<int32_t> direct(text.size + 1);
    iree_host_size_t count = 0;
    IREE_ASSERT_OK(iree_tokenizer_encode(
        tokenizer, text, IREE_TOKENIZER_ENCODE_FLAG_NONE,
        iree_tokenizer_make_token_output(direct.data(), nullptr, nullptr,
                                         direct.size()),
        iree_allocator_system(), &count));
    direct.resize(count);
    EXPECT_EQ(direct, test.expected);
    for (iree_host_size_t chunk_size : {1, 2, 7, 256, 257}) {
      SCOPED_TRACE(chunk_size);
      for (iree_host_size_t output_capacity : {1, 17, 256}) {
        SCOPED_TRACE(output_capacity);
        IREE_ASSERT_OK_AND_ASSIGN(
            auto streamed, EncodeStreaming(tokenizer, text, 4096, chunk_size,
                                           output_capacity));
        EXPECT_EQ(streamed, test.expected);
      }
    }
  }
}

TEST(AddedTokenSearchTest, SearchFrontierSurvivesRetainedSpans) {
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(kAddedTokenSearchTokenizerJson),
      iree_allocator_system(), &tokenizer));
  TokenizerPtr owner(tokenizer);

  // Each parent span expands into many more segments than the batch capacity.
  // Rejected '<' candidates and their searched suffix survive output pressure,
  // growth, and reclamation. A token between spans advances beyond the
  // frontier; a terminal incomplete candidate must still release its nested
  // 'bc' match.
  std::string text;
  std::vector<int32_t> expected;
  for (int span = 0; span < 2; ++span) {
    for (int i = 0; i < 2051; ++i) {
      text += "x< ";
      expected.insert(expected.end(), {1, 0, 11});
    }
    text += "<｜call｜";
    expected.insert(expected.end(), {0, 14});
  }
  text += "abc";
  expected.insert(expected.end(), {5, 16});
  iree_string_view_t input = iree_make_string_view(text.data(), text.size());
  for (iree_host_size_t buffer_size : {16, 4096}) {
    SCOPED_TRACE(buffer_size);
    for (iree_host_size_t chunk_size : {0, 7, 257}) {
      SCOPED_TRACE(chunk_size);
      for (iree_host_size_t output_capacity : {1, 17, 256}) {
        SCOPED_TRACE(output_capacity);
        IREE_ASSERT_OK_AND_ASSIGN(auto streamed,
                                  EncodeStreaming(tokenizer, input, buffer_size,
                                                  chunk_size, output_capacity));
        EXPECT_EQ(streamed, expected);
      }
    }
  }
}

TEST(AddedTokenSearchTest, SearchFrontierResetsBetweenSequences) {
  iree_tokenizer_t* tokenizer = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(kAddedTokenSearchTokenizerJson),
      iree_allocator_system(), &tokenizer));
  TokenizerPtr owner(tokenizer);

  std::string text;
  std::vector<int32_t> expected;
  for (int i = 0; i < 2051; ++i) {
    text += "x< ";
    expected.insert(expected.end(), {1, 0, 11});
  }
  expected.push_back(13);
  std::vector<int32_t> first(expected.size());
  std::vector<int32_t> second(2);
  iree_tokenizer_encode_batch_item_t items[2] = {};
  items[0].text = iree_make_string_view(text.data(), text.size());
  items[0].text_pair = IREE_SV("key");
  items[0].flags = IREE_TOKENIZER_ENCODE_BATCH_ITEM_FLAG_HAS_TEXT_PAIR;
  items[0].output = iree_tokenizer_make_token_output(first.data(), nullptr,
                                                     nullptr, first.size());
  items[1].text = IREE_SV("<｜call｜");
  items[1].output = iree_tokenizer_make_token_output(second.data(), nullptr,
                                                     nullptr, second.size());

  iree_host_size_t state_size = 0;
  IREE_ASSERT_OK(
      iree_tokenizer_encode_state_calculate_size(tokenizer, &state_size));
  std::vector<uint8_t> state_storage(state_size);
  std::vector<uint8_t> transform_buffer(64);
  IREE_ASSERT_OK(iree_tokenizer_encode_batch(
      tokenizer, items, IREE_ARRAYSIZE(items), IREE_TOKENIZER_ENCODE_FLAG_NONE,
      iree_make_byte_span(state_storage.data(), state_storage.size()),
      iree_make_byte_span(transform_buffer.data(), transform_buffer.size()),
      iree_tokenizer_offset_run_list_empty(), iree_allocator_system()));
  EXPECT_EQ(items[0].out_token_count, expected.size());
  EXPECT_EQ(first, expected);
  EXPECT_EQ(items[1].out_token_count, 2u);
  EXPECT_EQ(second, (std::vector<int32_t>{0, 14}));
}

class PostNormSpecialTokenTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Minimal BPE tokenizer with:
    // - Regular vocab tokens for basic text
    // - A post-normalization special token (normalized=true)
    const char* json = R"({
      "model": {
        "type": "BPE",
        "vocab": {
          "h": 0, "e": 1, "l": 2, "o": 3, " ": 4, "w": 5, "r": 6, "d": 7,
          "he": 8, "ll": 9, "lo": 10,
          "<|special|>": 100
        },
        "merges": ["h e", "l l", "l o"]
      },
      "added_tokens": [{
        "id": 100,
        "content": "<|special|>",
        "single_word": false,
        "lstrip": false,
        "rstrip": false,
        "normalized": true,
        "special": true
      }],
      "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true}
    })";
    iree_tokenizer_t* tokenizer = nullptr;
    iree_status_t status = iree_tokenizer_from_huggingface_json(
        iree_make_string_view(json, strlen(json)), iree_allocator_system(),
        &tokenizer);
    IREE_CHECK_OK(status);
    tokenizer_.reset(tokenizer);
  }

  iree_tokenizer_t* tokenizer() { return tokenizer_.get(); }

 private:
  TokenizerPtr tokenizer_;
};

// Verifies that post-norm special tokens appearing after regular text are
// correctly matched. When streaming, the special token may be encountered while
// segments from earlier text are still pending for the model. Those bytes
// must remain valid until the model consumes the last pending segment.
TEST_F(PostNormSpecialTokenTest, SpecialTokenAfterText) {
  iree_string_view_t text = IREE_SV("hello <|special|>");
  IREE_ASSERT_OK_AND_ASSIGN(auto reference, EncodeOneShot(tokenizer(), text));

  // The last token should be the special token (id=100).
  EXPECT_EQ(reference.back(), 100u);

  // Streaming with various chunk sizes must produce identical results.
  for (iree_host_size_t chunk_size : {1, 2, 3, 5, 7}) {
    IREE_ASSERT_OK_AND_ASSIGN(
        auto result, EncodeStreaming(tokenizer(), text, 4096, chunk_size));
    EXPECT_EQ(result, reference)
        << "Chunk size " << chunk_size
        << " produced different result for post-norm special token after text";
  }
}

// Verifies that post-norm special tokens at the start of input work correctly.
TEST_F(PostNormSpecialTokenTest, SpecialTokenAtStart) {
  iree_string_view_t text = IREE_SV("<|special|>hello");
  IREE_ASSERT_OK_AND_ASSIGN(auto reference, EncodeOneShot(tokenizer(), text));

  // The first token should be the special token (id=100).
  EXPECT_EQ(reference.front(), 100u);

  for (iree_host_size_t chunk_size : {1, 2, 3}) {
    IREE_ASSERT_OK_AND_ASSIGN(
        auto result, EncodeStreaming(tokenizer(), text, 4096, chunk_size));
    EXPECT_EQ(result, reference)
        << "Chunk size " << chunk_size
        << " produced different result for post-norm special token at start";
  }
}

// Verifies that multiple post-norm special tokens in sequence work correctly.
TEST_F(PostNormSpecialTokenTest, MultipleSpecialTokens) {
  iree_string_view_t text = IREE_SV("<|special|><|special|>");
  IREE_ASSERT_OK_AND_ASSIGN(auto reference, EncodeOneShot(tokenizer(), text));

  // Should be exactly two special tokens.
  EXPECT_EQ(reference.size(), 2u);
  EXPECT_EQ(reference[0], 100u);
  EXPECT_EQ(reference[1], 100u);

  for (iree_host_size_t chunk_size : {1, 2, 3}) {
    IREE_ASSERT_OK_AND_ASSIGN(
        auto result, EncodeStreaming(tokenizer(), text, 4096, chunk_size));
    EXPECT_EQ(result, reference)
        << "Chunk size " << chunk_size
        << " produced different result for multiple post-norm special tokens";
  }
}

TEST_F(PostNormSpecialTokenTest, SmallBufferWithInterleavedTokens) {
  // Each word and the normalized spelling exceed the four writable bytes.
  // Drain one ID at a time while the model still borrows the preceding word.
  IREE_ASSERT_OK_AND_ASSIGN(
      auto ids, EncodeStreaming(tokenizer(), IREE_SV("hello<|special|>world"),
                                /*buffer_size=*/8, /*chunk_size=*/1,
                                /*output_capacity=*/1));
  // he ll o <|special|> w o r l d
  EXPECT_EQ(ids, (std::vector<int32_t>{8, 9, 3, 100, 5, 3, 6, 2, 7}));
}

//===----------------------------------------------------------------------===//
// Whitespace Pre-Tokenizer Tests
//===----------------------------------------------------------------------===//

// Tests that the Whitespace pre_tokenizer works correctly with streaming
// encoding, including proper word boundary detection across chunk boundaries.

class WhitespacePreTokenizerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // BPE tokenizer with Whitespace pre_tokenizer.
    // Vocab and merges must be consistent: every merge operand must exist.
    // "hello" merges: h+e→he, l+l→ll, ll+o→llo, he+llo→hello
    // "world" merges: w+o→wo, r+l→rl, rl+d→rld, wo+rld→world
    const char* json = R"({
      "model": {
        "type": "BPE",
        "vocab": {
          "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
          "he": 10, "ll": 11, "wo": 12, "rl": 13,
          "llo": 20, "rld": 21,
          "hello": 30, "world": 31
        },
        "merges": [
          "h e", "l l", "w o", "r l",
          "ll o", "rl d",
          "he llo", "wo rld"
        ]
      },
      "pre_tokenizer": {"type": "Whitespace"}
    })";
    iree_tokenizer_t* tokenizer = nullptr;
    iree_status_t status = iree_tokenizer_from_huggingface_json(
        iree_make_string_view(json, strlen(json)), iree_allocator_system(),
        &tokenizer);
    IREE_CHECK_OK(status);
    tokenizer_.reset(tokenizer);
  }

  iree_tokenizer_t* tokenizer() { return tokenizer_.get(); }

 private:
  TokenizerPtr tokenizer_;
};

TEST_F(WhitespacePreTokenizerTest, LoadsSuccessfully) {
  EXPECT_NE(tokenizer(), nullptr);
}

TEST_F(WhitespacePreTokenizerTest, SingleWord) {
  iree_string_view_t text = IREE_SV("hello");
  IREE_ASSERT_OK_AND_ASSIGN(auto reference, EncodeOneShot(tokenizer(), text));
  // "hello" should merge to a single token (ID 30).
  EXPECT_EQ(reference.size(), 1u);
  EXPECT_EQ(reference[0], 30);
}

TEST_F(WhitespacePreTokenizerTest, TwoWords) {
  iree_string_view_t text = IREE_SV("hello world");
  IREE_ASSERT_OK_AND_ASSIGN(auto reference, EncodeOneShot(tokenizer(), text));
  // "hello world" -> ["hello", "world"] -> [30, 31].
  EXPECT_EQ(reference.size(), 2u);
  EXPECT_EQ(reference[0], 30);
  EXPECT_EQ(reference[1], 31);
}

TEST_F(WhitespacePreTokenizerTest, StreamingChunkInvariance) {
  iree_string_view_t text = IREE_SV("hello world");
  IREE_ASSERT_OK_AND_ASSIGN(auto reference, EncodeOneShot(tokenizer(), text));

  // Test various chunk sizes that split at different positions:
  // "h|ello world", "he|llo world", "hel|lo world", "hell|o world",
  // "hello| world", "hello |world", etc.
  for (iree_host_size_t chunk_size = 1; chunk_size <= 11; ++chunk_size) {
    IREE_ASSERT_OK_AND_ASSIGN(
        auto result, EncodeStreaming(tokenizer(), text, 4096, chunk_size));
    EXPECT_EQ(result, reference)
        << "Chunk size " << chunk_size << " produced different result";
  }
}

TEST_F(WhitespacePreTokenizerTest, StreamingBufferInvariance) {
  iree_string_view_t text = IREE_SV("hello world");
  IREE_ASSERT_OK_AND_ASSIGN(auto reference, EncodeOneShot(tokenizer(), text));

  // Fit less than a word, one word, or the whole input.
  for (iree_host_size_t buffer_size : {8, 16, 32}) {
    IREE_ASSERT_OK_AND_ASSIGN(auto result,
                              EncodeStreaming(tokenizer(), text, buffer_size));
    EXPECT_EQ(result, reference)
        << "Buffer size " << buffer_size << " produced different result";
  }
}

TEST_F(WhitespacePreTokenizerTest, MultipleSpaces) {
  iree_string_view_t text = IREE_SV("hello    world");
  IREE_ASSERT_OK_AND_ASSIGN(auto reference, EncodeOneShot(tokenizer(), text));
  // Multiple spaces between words should still produce two tokens.
  EXPECT_EQ(reference.size(), 2u);

  for (iree_host_size_t chunk_size : {1, 2, 3, 5}) {
    IREE_ASSERT_OK_AND_ASSIGN(
        auto result, EncodeStreaming(tokenizer(), text, 4096, chunk_size));
    EXPECT_EQ(result, reference)
        << "Chunk size " << chunk_size << " differs for multiple spaces";
  }
}

TEST_F(WhitespacePreTokenizerTest, LeadingAndTrailingWhitespace) {
  iree_string_view_t text = IREE_SV("  hello world  ");
  IREE_ASSERT_OK_AND_ASSIGN(auto reference, EncodeOneShot(tokenizer(), text));
  // Leading and trailing whitespace should be ignored.
  EXPECT_EQ(reference.size(), 2u);

  for (iree_host_size_t chunk_size : {1, 2, 3, 5}) {
    IREE_ASSERT_OK_AND_ASSIGN(
        auto result, EncodeStreaming(tokenizer(), text, 4096, chunk_size));
    EXPECT_EQ(result, reference) << "Chunk size " << chunk_size
                                 << " differs for leading/trailing whitespace";
  }
}

TEST_F(WhitespacePreTokenizerTest, WhitespaceSplitAlias) {
  // WhitespaceSplit is an alias for Whitespace - verify it loads successfully.
  const char* json = R"({
    "model": {
      "type": "BPE",
      "vocab": {"a": 0},
      "merges": []
    },
    "pre_tokenizer": {"type": "WhitespaceSplit"}
  })";
  iree_tokenizer_t* tokenizer = nullptr;
  iree_status_t status = iree_tokenizer_from_huggingface_json(
      iree_make_string_view(json, strlen(json)), iree_allocator_system(),
      &tokenizer);
  IREE_EXPECT_OK(status);
  if (tokenizer) {
    iree_tokenizer_free(tokenizer);
  }
}

//===----------------------------------------------------------------------===//
// Pair Encoding Tests (BERT TemplateProcessing)
//===----------------------------------------------------------------------===//

// Helper: batch-encode a single (text, text_pair) item with ADD_SPECIAL_TOKENS.
// Returns {token_ids, type_ids} vectors.
struct PairEncodeResult {
  std::vector<iree_tokenizer_token_id_t> token_ids;
  std::vector<uint8_t> type_ids;
};

struct PairEncodeDetailedResult {
  std::vector<iree_tokenizer_token_id_t> token_ids;
  std::vector<uint8_t> type_ids;
  std::vector<iree_tokenizer_offset_t> token_offsets;
};

static StatusOr<PairEncodeResult> EncodePair(iree_tokenizer_t* tokenizer,
                                             iree_string_view_t text,
                                             iree_string_view_t text_pair) {
  iree_host_size_t state_size = 0;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_encode_state_calculate_size(tokenizer, &state_size));
  std::vector<uint8_t> state_storage(state_size);
  std::vector<uint8_t> transform_buffer(4096);

  std::vector<iree_tokenizer_token_id_t> token_ids(256);
  std::vector<uint8_t> type_ids(256, 0xFF);

  iree_tokenizer_encode_batch_item_t item = {
      .text = text,
      .text_pair = text_pair,
      .flags = IREE_TOKENIZER_ENCODE_BATCH_ITEM_FLAG_HAS_TEXT_PAIR,
      .output = iree_tokenizer_make_token_output(token_ids.data(), nullptr,
                                                 type_ids.data(), 256),
      .out_token_count = 0,
  };

  IREE_RETURN_IF_ERROR(iree_tokenizer_encode_batch(
      tokenizer, &item, 1, IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS,
      iree_make_byte_span(state_storage.data(), state_storage.size()),
      iree_make_byte_span(transform_buffer.data(), transform_buffer.size()),
      iree_tokenizer_offset_run_list_empty(), iree_allocator_system()));

  token_ids.resize(item.out_token_count);
  type_ids.resize(item.out_token_count);
  return PairEncodeResult{std::move(token_ids), std::move(type_ids)};
}

static StatusOr<PairEncodeDetailedResult> EncodePairDetailed(
    iree_tokenizer_t* tokenizer, iree_string_view_t text,
    iree_string_view_t text_pair, iree_host_size_t output_capacity,
    bool track_offsets) {
  iree_host_size_t state_size = 0;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_encode_state_calculate_size(tokenizer, &state_size));
  std::vector<uint8_t> state_storage(state_size);
  std::vector<uint8_t> transform_buffer(4096);
  std::vector<iree_tokenizer_offset_run_t> offset_runs(256);

  iree_host_size_t storage_capacity = output_capacity > 0 ? output_capacity : 1;
  std::vector<iree_tokenizer_token_id_t> token_ids(storage_capacity);
  std::vector<uint8_t> type_ids(storage_capacity, 0xFF);
  std::vector<iree_tokenizer_offset_t> token_offsets(storage_capacity);

  iree_tokenizer_encode_batch_item_t item = {
      .text = text,
      .text_pair = text_pair,
      .flags = IREE_TOKENIZER_ENCODE_BATCH_ITEM_FLAG_HAS_TEXT_PAIR,
      .output = iree_tokenizer_make_token_output(
          token_ids.data(), track_offsets ? token_offsets.data() : nullptr,
          type_ids.data(), output_capacity),
  };

  iree_tokenizer_offset_run_list_t offset_run_list = {
      .capacity = offset_runs.size(),
      .values = offset_runs.data(),
  };
  IREE_RETURN_IF_ERROR(iree_tokenizer_encode_batch(
      tokenizer, &item, 1, IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS,
      iree_make_byte_span(state_storage.data(), state_storage.size()),
      iree_make_byte_span(transform_buffer.data(), transform_buffer.size()),
      track_offsets ? offset_run_list : iree_tokenizer_offset_run_list_empty(),
      iree_allocator_system()));

  token_ids.resize(item.out_token_count);
  type_ids.resize(item.out_token_count);
  token_offsets.resize(track_offsets ? item.out_token_count : 0);
  return PairEncodeDetailedResult{std::move(token_ids), std::move(type_ids),
                                  std::move(token_offsets)};
}

// Helper: batch-encode single-sequence with ADD_SPECIAL_TOKENS.
static StatusOr<std::vector<iree_tokenizer_token_id_t>> EncodeSingle(
    iree_tokenizer_t* tokenizer, iree_string_view_t text) {
  iree_host_size_t state_size = 0;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_encode_state_calculate_size(tokenizer, &state_size));
  std::vector<uint8_t> state_storage(state_size);
  std::vector<uint8_t> transform_buffer(4096);

  std::vector<iree_tokenizer_token_id_t> token_ids(256);

  iree_tokenizer_encode_batch_item_t item = {
      .text = text,
      .output = iree_tokenizer_make_token_output(token_ids.data(), nullptr,
                                                 nullptr, 256),
      .out_token_count = 0,
  };

  IREE_RETURN_IF_ERROR(iree_tokenizer_encode_batch(
      tokenizer, &item, 1, IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS,
      iree_make_byte_span(state_storage.data(), state_storage.size()),
      iree_make_byte_span(transform_buffer.data(), transform_buffer.size()),
      iree_tokenizer_offset_run_list_empty(), iree_allocator_system()));

  token_ids.resize(item.out_token_count);
  return token_ids;
}

TEST(PairEncode, BertSingleSequence) {
  // Verify single-sequence encoding still works with the BERT pair tokenizer.
  // Expected: [CLS]=101, "hello"=7592, [SEP]=102
  IREE_ASSERT_OK_AND_ASSIGN(auto tokenizer,
                            LoadTokenizer("wordpiece_bert_pair_minimal.json"));

  IREE_ASSERT_OK_AND_ASSIGN(auto ids,
                            EncodeSingle(tokenizer.get(), IREE_SV("hello")));

  ASSERT_EQ(ids.size(), 3u);
  EXPECT_EQ(ids[0], 101);   // [CLS]
  EXPECT_EQ(ids[1], 7592);  // hello
  EXPECT_EQ(ids[2], 102);   // [SEP]
}

TEST(PairEncode, BertPairSequence) {
  // BERT pair: [CLS] query [SEP] document [SEP]
  // Input: text="hello", text_pair="world"
  // Expected token_ids: [101, 7592, 102, 2088, 102]
  // Expected type_ids:  [  0,    0,   0,    1,   1]
  IREE_ASSERT_OK_AND_ASSIGN(auto tokenizer,
                            LoadTokenizer("wordpiece_bert_pair_minimal.json"));

  IREE_ASSERT_OK_AND_ASSIGN(
      auto result,
      EncodePair(tokenizer.get(), IREE_SV("hello"), IREE_SV("world")));

  ASSERT_EQ(result.token_ids.size(), 5u);
  EXPECT_EQ(result.token_ids[0], 101);   // [CLS]
  EXPECT_EQ(result.token_ids[1], 7592);  // hello
  EXPECT_EQ(result.token_ids[2], 102);   // [SEP] (infix)
  EXPECT_EQ(result.token_ids[3], 2088);  // world
  EXPECT_EQ(result.token_ids[4], 102);   // [SEP] (suffix)

  ASSERT_EQ(result.type_ids.size(), 5u);
  EXPECT_EQ(result.type_ids[0], 0);  // [CLS] prefix type_id
  EXPECT_EQ(result.type_ids[1], 0);  // sequence A type_id
  EXPECT_EQ(result.type_ids[2], 0);  // [SEP] infix type_id
  EXPECT_EQ(result.type_ids[3], 1);  // sequence B type_id
  EXPECT_EQ(result.type_ids[4], 1);  // [SEP] suffix type_id
}

TEST(PairEncode, BertPairAllowsEmptySecondSequence) {
  // Empty sequence B is still a pair: [CLS] hello [SEP] [SEP].
  IREE_ASSERT_OK_AND_ASSIGN(auto tokenizer,
                            LoadTokenizer("wordpiece_bert_pair_minimal.json"));

  IREE_ASSERT_OK_AND_ASSIGN(
      auto result,
      EncodePair(tokenizer.get(), IREE_SV("hello"), iree_string_view_empty()));

  ASSERT_EQ(result.token_ids.size(), 4u);
  EXPECT_EQ(result.token_ids[0], 101);   // [CLS]
  EXPECT_EQ(result.token_ids[1], 7592);  // hello
  EXPECT_EQ(result.token_ids[2], 102);   // [SEP] (infix)
  EXPECT_EQ(result.token_ids[3], 102);   // [SEP] (suffix)

  ASSERT_EQ(result.type_ids.size(), 4u);
  EXPECT_EQ(result.type_ids[0], 0);
  EXPECT_EQ(result.type_ids[1], 0);
  EXPECT_EQ(result.type_ids[2], 0);
  EXPECT_EQ(result.type_ids[3], 1);
}

TEST(PairEncode, BertPairMultiWord) {
  // Multi-word pair encoding: "deep learning" / "the weather today"
  // Expected token_ids: [101, 2784, 4083, 102, 1996, 4633, 2651, 102]
  // Expected type_ids:  [  0,    0,    0,   0,    1,    1,    1,   1]
  IREE_ASSERT_OK_AND_ASSIGN(auto tokenizer,
                            LoadTokenizer("wordpiece_bert_pair_minimal.json"));

  IREE_ASSERT_OK_AND_ASSIGN(
      auto result, EncodePair(tokenizer.get(), IREE_SV("deep learning"),
                              IREE_SV("the weather today")));

  ASSERT_EQ(result.token_ids.size(), 8u);
  EXPECT_EQ(result.token_ids[0], 101);   // [CLS]
  EXPECT_EQ(result.token_ids[1], 2784);  // deep
  EXPECT_EQ(result.token_ids[2], 4083);  // learning
  EXPECT_EQ(result.token_ids[3], 102);   // [SEP]
  EXPECT_EQ(result.token_ids[4], 1996);  // the
  EXPECT_EQ(result.token_ids[5], 4633);  // weather
  EXPECT_EQ(result.token_ids[6], 2651);  // today
  EXPECT_EQ(result.token_ids[7], 102);   // [SEP]

  // Type IDs: 0 for CLS+query+infix-SEP, 1 for document+suffix-SEP.
  for (size_t i = 0; i <= 3; ++i) {
    EXPECT_EQ(result.type_ids[i], 0) << "type_ids[" << i << "]";
  }
  for (size_t i = 4; i <= 7; ++i) {
    EXPECT_EQ(result.type_ids[i], 1) << "type_ids[" << i << "]";
  }
}

TEST(PairEncode, SequenceOnlyTemplateWritesZeroTypeIds) {
  iree_tokenizer_t* parsed = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(IREE_SV(R"({
        "model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},
        "post_processor":{
          "type":"TemplateProcessing",
          "single":[{"Sequence":{"id":"A","type_id":0}}],
          "pair":[{"Sequence":{"id":"A","type_id":0}},
                  {"Sequence":{"id":"B","type_id":0}}],
          "special_tokens":{}
        }
      })"),
                                                      iree_allocator_system(),
                                                      &parsed));
  TokenizerPtr tokenizer(parsed);
  iree_tokenizer_token_id_t ids[2];
  uint8_t types[2] = {23, 42};
  iree_host_size_t count = 0;
  IREE_ASSERT_OK(iree_tokenizer_encode(
      tokenizer.get(), IREE_SV("a"),
      IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS,
      iree_tokenizer_make_token_output(ids, nullptr, types, 2),
      iree_allocator_system(), &count));
  ASSERT_EQ(count, 1u);
  EXPECT_EQ(ids[0], 0);
  EXPECT_EQ(types[0], 0);
  EXPECT_EQ(types[1], 42);

  IREE_ASSERT_OK_AND_ASSIGN(
      auto pair, EncodePair(tokenizer.get(), IREE_SV("a"), IREE_SV("b")));
  EXPECT_EQ(pair.token_ids, (std::vector<iree_tokenizer_token_id_t>{0, 1}));
  EXPECT_EQ(pair.type_ids, (std::vector<uint8_t>{0, 0}));
}

TEST(PairEncode, BatchMixedSingleAndPair) {
  // Batch with one single-sequence item and one pair item.
  IREE_ASSERT_OK_AND_ASSIGN(auto tokenizer,
                            LoadTokenizer("wordpiece_bert_pair_minimal.json"));

  iree_host_size_t state_size = 0;
  IREE_ASSERT_OK(
      iree_tokenizer_encode_state_calculate_size(tokenizer.get(), &state_size));
  std::vector<uint8_t> state_storage(state_size);
  std::vector<uint8_t> transform_buffer(4096);

  // Item 0: single-sequence "hello"
  std::vector<iree_tokenizer_token_id_t> ids0(256);
  std::vector<uint8_t> type_ids0(256, 0xFF);
  iree_tokenizer_encode_batch_item_t items[2] = {};
  items[0].text = IREE_SV("hello");
  items[0].output = iree_tokenizer_make_token_output(ids0.data(), nullptr,
                                                     type_ids0.data(), 256);

  // Item 1: pair "hello" / "world"
  std::vector<iree_tokenizer_token_id_t> ids1(256);
  std::vector<uint8_t> type_ids1(256, 0xFF);
  items[1].text = IREE_SV("hello");
  items[1].text_pair = IREE_SV("world");
  items[1].flags = IREE_TOKENIZER_ENCODE_BATCH_ITEM_FLAG_HAS_TEXT_PAIR;
  items[1].output = iree_tokenizer_make_token_output(ids1.data(), nullptr,
                                                     type_ids1.data(), 256);

  IREE_ASSERT_OK(iree_tokenizer_encode_batch(
      tokenizer.get(), items, 2, IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS,
      iree_make_byte_span(state_storage.data(), state_storage.size()),
      iree_make_byte_span(transform_buffer.data(), transform_buffer.size()),
      iree_tokenizer_offset_run_list_empty(), iree_allocator_system()));

  // Item 0: [CLS] hello [SEP]
  ASSERT_EQ(items[0].out_token_count, 3u);
  EXPECT_EQ(ids0[0], 101);   // [CLS]
  EXPECT_EQ(ids0[1], 7592);  // hello
  EXPECT_EQ(ids0[2], 102);   // [SEP]
  EXPECT_EQ(type_ids0[0], 0);
  EXPECT_EQ(type_ids0[1], 0);
  EXPECT_EQ(type_ids0[2], 0);

  // Item 1: [CLS] hello [SEP] world [SEP]
  ASSERT_EQ(items[1].out_token_count, 5u);
  EXPECT_EQ(ids1[0], 101);   // [CLS]
  EXPECT_EQ(ids1[1], 7592);  // hello
  EXPECT_EQ(ids1[2], 102);   // [SEP]
  EXPECT_EQ(ids1[3], 2088);  // world
  EXPECT_EQ(ids1[4], 102);   // [SEP]
  EXPECT_EQ(type_ids1[0], 0);
  EXPECT_EQ(type_ids1[1], 0);
  EXPECT_EQ(type_ids1[2], 0);
  EXPECT_EQ(type_ids1[3], 1);
  EXPECT_EQ(type_ids1[4], 1);
}

TEST(PairEncode, BatchPairThenSingleResetsPostprocessor) {
  IREE_ASSERT_OK_AND_ASSIGN(auto tokenizer,
                            LoadTokenizer("wordpiece_bert_pair_minimal.json"));

  iree_host_size_t state_size = 0;
  IREE_ASSERT_OK(
      iree_tokenizer_encode_state_calculate_size(tokenizer.get(), &state_size));
  std::vector<uint8_t> state_storage(state_size);
  std::vector<uint8_t> transform_buffer(4096);

  std::vector<iree_tokenizer_token_id_t> ids0(256);
  std::vector<uint8_t> type_ids0(256, 0xFF);
  std::vector<iree_tokenizer_token_id_t> ids1(256);
  std::vector<uint8_t> type_ids1(256, 0xFF);

  iree_tokenizer_encode_batch_item_t items[2] = {};
  items[0].text = IREE_SV("hello");
  items[0].text_pair = IREE_SV("world");
  items[0].flags = IREE_TOKENIZER_ENCODE_BATCH_ITEM_FLAG_HAS_TEXT_PAIR;
  items[0].output = iree_tokenizer_make_token_output(ids0.data(), nullptr,
                                                     type_ids0.data(), 256);
  items[1].text = IREE_SV("world");
  items[1].output = iree_tokenizer_make_token_output(ids1.data(), nullptr,
                                                     type_ids1.data(), 256);

  IREE_ASSERT_OK(iree_tokenizer_encode_batch(
      tokenizer.get(), items, 2, IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS,
      iree_make_byte_span(state_storage.data(), state_storage.size()),
      iree_make_byte_span(transform_buffer.data(), transform_buffer.size()),
      iree_tokenizer_offset_run_list_empty(), iree_allocator_system()));

  ASSERT_EQ(items[0].out_token_count, 5u);
  EXPECT_EQ(ids0[0], 101);
  EXPECT_EQ(ids0[1], 7592);
  EXPECT_EQ(ids0[2], 102);
  EXPECT_EQ(ids0[3], 2088);
  EXPECT_EQ(ids0[4], 102);
  EXPECT_EQ(type_ids0[3], 1);
  EXPECT_EQ(type_ids0[4], 1);

  ASSERT_EQ(items[1].out_token_count, 3u);
  EXPECT_EQ(ids1[0], 101);
  EXPECT_EQ(ids1[1], 2088);
  EXPECT_EQ(ids1[2], 102);
  EXPECT_EQ(type_ids1[0], 0);
  EXPECT_EQ(type_ids1[1], 0);
  EXPECT_EQ(type_ids1[2], 0);
}

TEST(PairEncode, PairWithoutAddSpecialTokens) {
  // Without ADD_SPECIAL_TOKENS, pair encoding should produce just the
  // concatenated model tokens (no [CLS], [SEP], or type_ids assignment).
  IREE_ASSERT_OK_AND_ASSIGN(auto tokenizer,
                            LoadTokenizer("wordpiece_bert_pair_minimal.json"));

  iree_host_size_t state_size = 0;
  IREE_ASSERT_OK(
      iree_tokenizer_encode_state_calculate_size(tokenizer.get(), &state_size));
  std::vector<uint8_t> state_storage(state_size);
  std::vector<uint8_t> transform_buffer(4096);

  std::vector<iree_tokenizer_token_id_t> token_ids(256);
  std::vector<uint8_t> type_ids(256, 0xFF);

  iree_tokenizer_encode_batch_item_t item = {
      .text = IREE_SV("hello"),
      .text_pair = IREE_SV("world"),
      .flags = IREE_TOKENIZER_ENCODE_BATCH_ITEM_FLAG_HAS_TEXT_PAIR,
      .output = iree_tokenizer_make_token_output(token_ids.data(), nullptr,
                                                 type_ids.data(), 256),
  };

  IREE_ASSERT_OK(iree_tokenizer_encode_batch(
      tokenizer.get(), &item, 1, IREE_TOKENIZER_ENCODE_FLAG_NONE,
      iree_make_byte_span(state_storage.data(), state_storage.size()),
      iree_make_byte_span(transform_buffer.data(), transform_buffer.size()),
      iree_tokenizer_offset_run_list_empty(), iree_allocator_system()));

  // Without special tokens: just "hello" + "world" (no [CLS]/[SEP]).
  // Type IDs should all be 0xFF (untouched) since the postprocessor is IDLE.
  ASSERT_EQ(item.out_token_count, 2u);
  EXPECT_EQ(token_ids[0], 7592);  // hello
  EXPECT_EQ(token_ids[1], 2088);  // world
  EXPECT_EQ(type_ids[0], 0xFF);   // Untouched (IDLE postprocessor).
  EXPECT_EQ(type_ids[1], 0xFF);
}

TEST(PairEncode, TextPairRequiresFlag) {
  IREE_ASSERT_OK_AND_ASSIGN(auto tokenizer,
                            LoadTokenizer("wordpiece_bert_pair_minimal.json"));

  iree_host_size_t state_size = 0;
  IREE_ASSERT_OK(
      iree_tokenizer_encode_state_calculate_size(tokenizer.get(), &state_size));
  std::vector<uint8_t> state_storage(state_size);
  std::vector<uint8_t> transform_buffer(4096);
  std::vector<iree_tokenizer_token_id_t> token_ids(16);

  iree_tokenizer_encode_batch_item_t item = {
      .text = IREE_SV("hello"),
      .text_pair = IREE_SV("world"),
      .output = iree_tokenizer_make_token_output(token_ids.data(), nullptr,
                                                 nullptr, token_ids.size()),
  };

  iree_status_t status = iree_tokenizer_encode_batch(
      tokenizer.get(), &item, 1, IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS,
      iree_make_byte_span(state_storage.data(), state_storage.size()),
      iree_make_byte_span(transform_buffer.data(), transform_buffer.size()),
      iree_tokenizer_offset_run_list_empty(), iree_allocator_system());
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
}

TEST(PairEncode, UnknownItemFlagsRejected) {
  IREE_ASSERT_OK_AND_ASSIGN(auto tokenizer,
                            LoadTokenizer("wordpiece_bert_pair_minimal.json"));

  iree_host_size_t state_size = 0;
  IREE_ASSERT_OK(
      iree_tokenizer_encode_state_calculate_size(tokenizer.get(), &state_size));
  std::vector<uint8_t> state_storage(state_size);
  std::vector<uint8_t> transform_buffer(4096);
  std::vector<iree_tokenizer_token_id_t> token_ids(16);

  iree_tokenizer_encode_batch_item_t item = {
      .text = IREE_SV("hello"),
      .flags = 0x80000000u,
      .output = iree_tokenizer_make_token_output(token_ids.data(), nullptr,
                                                 nullptr, token_ids.size()),
  };

  iree_status_t status = iree_tokenizer_encode_batch(
      tokenizer.get(), &item, 1, IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS,
      iree_make_byte_span(state_storage.data(), state_storage.size()),
      iree_make_byte_span(transform_buffer.data(), transform_buffer.size()),
      iree_tokenizer_offset_run_list_empty(), iree_allocator_system());
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
}

TEST(PairEncode, InvalidStateStorageReturnsStatus) {
  IREE_ASSERT_OK_AND_ASSIGN(auto tokenizer,
                            LoadTokenizer("wordpiece_bert_pair_minimal.json"));

  uint8_t state_storage = 0;
  std::vector<uint8_t> transform_buffer(4096);
  std::vector<iree_tokenizer_token_id_t> token_ids(16);

  iree_tokenizer_encode_batch_item_t item = {
      .text = IREE_SV("hello"),
      .text_pair = IREE_SV("world"),
      .flags = IREE_TOKENIZER_ENCODE_BATCH_ITEM_FLAG_HAS_TEXT_PAIR,
      .output = iree_tokenizer_make_token_output(token_ids.data(), nullptr,
                                                 nullptr, token_ids.size()),
  };

  iree_status_t status = iree_tokenizer_encode_batch(
      tokenizer.get(), &item, 1, IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS,
      iree_make_byte_span(&state_storage, 1),
      iree_make_byte_span(transform_buffer.data(), transform_buffer.size()),
      iree_tokenizer_offset_run_list_empty(), iree_allocator_system());
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
}

TEST(PairEncode, OutputBufferTooSmallAtPairBoundaries) {
  IREE_ASSERT_OK_AND_ASSIGN(auto tokenizer,
                            LoadTokenizer("wordpiece_bert_pair_minimal.json"));

  for (iree_host_size_t capacity = 0; capacity < 5; ++capacity) {
    auto result = EncodePairDetailed(tokenizer.get(), IREE_SV("hello"),
                                     IREE_SV("world"), capacity,
                                     /*track_offsets=*/false);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, result.status())
        << "capacity=" << capacity;
  }

  IREE_ASSERT_OK_AND_ASSIGN(
      auto result, EncodePairDetailed(tokenizer.get(), IREE_SV("hello"),
                                      IREE_SV("world"), /*output_capacity=*/5,
                                      /*track_offsets=*/false));
  EXPECT_EQ(result.token_ids, (std::vector<iree_tokenizer_token_id_t>{
                                  101, 7592, 102, 2088, 102}));
}

TEST(PairEncode, OffsetsAreRelativeToEachSequence) {
  IREE_ASSERT_OK_AND_ASSIGN(auto tokenizer,
                            LoadTokenizer("wordpiece_bert_pair_minimal.json"));

  IREE_ASSERT_OK_AND_ASSIGN(
      auto result, EncodePairDetailed(tokenizer.get(), IREE_SV("hello"),
                                      IREE_SV("world"), /*output_capacity=*/8,
                                      /*track_offsets=*/true));

  ASSERT_EQ(result.token_offsets.size(), 5u);
  EXPECT_EQ(result.token_offsets[0].start, 0u);
  EXPECT_EQ(result.token_offsets[0].end, 0u);
  EXPECT_EQ(result.token_offsets[1].start, 0u);
  EXPECT_EQ(result.token_offsets[1].end, 5u);
  EXPECT_EQ(result.token_offsets[2].start, 0u);
  EXPECT_EQ(result.token_offsets[2].end, 0u);
  EXPECT_EQ(result.token_offsets[3].start, 0u);
  EXPECT_EQ(result.token_offsets[3].end, 5u);
  EXPECT_EQ(result.token_offsets[4].start, 0u);
  EXPECT_EQ(result.token_offsets[4].end, 0u);
}

}  // namespace
}  // namespace iree::tokenizer
