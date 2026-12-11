// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <regex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "iree/base/api.h"
#include "iree/base/internal/json.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/decoder/byte_level.h"
#include "iree/tokenizer/tokenizer.h"
#include "iree/tokenizer/tokenizer_test_util.h"
#include "iree/tokenizer/vocab/vocab.h"
#include "loom/runtime/program/vocab_mask_cache.h"
#include "loom/serve/service/text/grammar.h"

namespace loom::serve::text {
namespace {

using iree::tokenizer::testing::BuildTokenizer;
using iree::tokenizer::testing::CreateBPEModelIgnoreMerges;
using iree::tokenizer::testing::CreateWhitespaceSegmenter;
using iree::tokenizer::testing::Decode;
using iree::tokenizer::testing::ScopedBuilder;
using iree::tokenizer::testing::ScopedVocabBuilder;
using iree::tokenizer::testing::TokenizerPtr;

bool MaskBit(const uint32_t* mask, int32_t id) {
  return (mask[id >> 5] & (1u << (id & 31))) != 0;
}

class CacheOwner {
 public:
  explicit CacheOwner(TokenizerPtr tok) : tokenizer_(std::move(tok)) {
    IREE_CHECK_OK(loom_runtime_vocab_mask_cache_create(
        tokenizer_.get(), iree_allocator_system(), &cache_));
  }
  ~CacheOwner() { loom_runtime_vocab_mask_cache_free(cache_); }
  const loom_runtime_vocab_mask_cache_t* get() const { return cache_; }
  iree_tokenizer_t* tokenizer() const { return tokenizer_.get(); }

 private:
  TokenizerPtr tokenizer_;
  loom_runtime_vocab_mask_cache_t* cache_ = nullptr;
};

struct GrammarDeleter {
  void operator()(loom_serve_text_grammar_t* g) const {
    loom_serve_text_grammar_free(g);
  }
};
using GrammarPtr = std::unique_ptr<loom_serve_text_grammar_t, GrammarDeleter>;

GrammarPtr CompileSchema(const CacheOwner& cache, int32_t vocab_size,
                         int32_t eos_token, const std::string& schema_json,
                         bool strict = true) {
  loom_serve_text_grammar_t* raw = nullptr;
  bool cap_exceeded = false;
  iree_status_t st = loom_serve_text_grammar_create_json_schema(
      cache.get(), vocab_size, eos_token,
      iree_make_string_view(schema_json.data(), schema_json.size()), strict,
      iree_allocator_system(), &cap_exceeded, &raw);
  IREE_EXPECT_OK(st);
  EXPECT_FALSE(cap_exceeded);
  return GrammarPtr(raw);
}

bool AcceptsWholeStringBytewise(const CacheOwner& cache,
                                const std::string& schema_json,
                                const std::string& input, bool strict = true,
                                bool* out_compiled = nullptr) {
  loom_serve_text_grammar_t* raw = nullptr;
  bool cap_exceeded = false;
  iree_status_t st = loom_serve_text_grammar_create_json_schema(
      cache.get(), 4, 3,
      iree_make_string_view(schema_json.data(), schema_json.size()), strict,
      iree_allocator_system(), &cap_exceeded, &raw);
  if (!iree_status_is_ok(st)) {
    if (out_compiled) {
      *out_compiled = false;
    }
    iree_status_ignore(st);
    return false;
  }
  if (out_compiled) {
    *out_compiled = true;
  }
  GrammarPtr g(raw);
  if (!input.empty() &&
      !loom_serve_text_grammar_accepts_bytes(
          g.get(), iree_make_string_view(input.data(), input.size()), false)) {
    return false;
  }
  if (!input.empty()) {
    st = loom_serve_text_grammar_advance_bytes(
        g.get(), iree_make_string_view(input.data(), input.size()), false);
    if (!iree_status_is_ok(st)) {
      iree_status_ignore(st);
      return false;
    }
  }
  return loom_serve_text_grammar_allows_eos(g.get());
}

CacheOwner MakeMinimalCache() {
  ScopedVocabBuilder vb;
  vb.AddToken(0, "{");
  vb.AddToken(1, "}");
  vb.AddToken(2, "a");
  vb.AddToken(3, "#", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  auto vocab = vb.Build();
  ScopedBuilder tb;
  iree_tokenizer_builder_set_segmenter(tb.get(), CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(tb.get(),
                                   CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(tb.get(), vocab.release());
  iree_tokenizer_decoder_t* dec = nullptr;
  IREE_CHECK_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), &dec));
  iree_tokenizer_builder_set_decoder(tb.get(), dec);
  return CacheOwner(TokenizerPtr(BuildTokenizer(tb.get())));
}

// ByteLevel vocab rich enough for general JSON Schema stepping across all
// constructs (escaped strings, surrogate pairs, 4-byte UTF-8, numbers, dates,
// UUIDs, URLs, nested objects/arrays).
struct RichVocab {
  CacheOwner cache;
  int32_t vocab_size = 0;
  int32_t eos = -1;
};

RichVocab MakeRichJsonVocab() {
  ScopedVocabBuilder vb;
  std::vector<std::string> tokens;
  // Single printable ASCII characters (0x20..0x7E) stored verbatim by
  // ByteLevel (with space replaced by Ġ = U+0120 for ByteLevel decoding).
  for (int ch = 0x20; ch <= 0x7E; ++ch) {
    if (ch == ' ') {
      tokens.push_back("\xC4\xA0");  // 'Ġ' -> decodes to ' '
    } else {
      tokens.push_back(std::string(1, static_cast<char>(ch)));
    }
  }
  // Whitespace control escapes encoded in ByteLevel as Ċ (\n) and ĉ (\t).
  tokens.push_back("\xC4\x8A");  // '\n'
  tokens.push_back("\xC4\x89");  // '\t'
  // Useful multi-byte / structural / literal chunks:
  const char* kChunks[] = {
      "{\"",  "\":",  "\",\"", "\"}",  "true",  "false", "null",     "[]",
      "{}",   "\"",   "ab",    "cd",   "foo",   "bar",   "baz",      "12",
      "42",   "-5",   "3.14",  "2024", "2023",  "2000",  "1900",     "02-29",
      "-02-", "T12:", ":00Z",  "uuid", "127.0", ".0.1",  "https://",
  };
  for (const char* s : kChunks) {
    tokens.push_back(s);
  }
  // Raw multi-byte UTF-8 token "café" (C3 A9 in ByteLevel requires mapped
  // codepoints, so add clean 2/3/4-byte ByteFallback-compatible raw UTF-8 or
  // ByteLevel mapped byte tokens? Wait: ByteLevel remaps 0x80..0xFF bytes,
  // whereas multi-byte UTF-8 codepoints directly in ByteLevel > U+0100 pass
  // through or map byte-by-byte! Let's include individual ByteLevel mapped
  // tokens for every byte 0x80..0xFF too!)
  auto encode_byte_level = [](uint8_t b) -> std::string {
    // Standard GPT-2 ByteLevel bijection for byte b:
    int cp = b;
    if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
        (b >= 174 && b <= 255)) {
      cp = b;
    } else {
      // Compute offset table in exact order:
      int idx = 0;
      for (int x = 0; x < b; ++x) {
        if (!((x >= 33 && x <= 126) || (x >= 161 && x <= 172) ||
              (x >= 174 && x <= 255))) {
          ++idx;
        }
      }
      cp = 256 + idx;
    }
    std::string utf8;
    if (cp < 0x80) {
      utf8.push_back(static_cast<char>(cp));
    } else {
      utf8.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      utf8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return utf8;
  };
  // Add raw bytes 0x80..0xFF in ByteLevel form so multi-byte UTF-8 works!
  for (int b = 0x80; b <= 0xFF; ++b) {
    tokens.push_back(encode_byte_level(static_cast<uint8_t>(b)));
  }

  // Deduplicate keeping insertion order.
  std::set<std::string> seen;
  int32_t next_id = 0;
  for (const auto& t : tokens) {
    if (seen.insert(t).second) {
      vb.AddToken(next_id++, t.c_str());
    }
  }
  int32_t eos_id = next_id++;
  vb.AddToken(eos_id, "<|eos|>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);

  auto vocab = vb.Build();
  ScopedBuilder tb;
  iree_tokenizer_builder_set_segmenter(tb.get(), CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(tb.get(),
                                   CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(tb.get(), vocab.release());
  iree_tokenizer_decoder_t* dec = nullptr;
  IREE_CHECK_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), &dec));
  iree_tokenizer_builder_set_decoder(tb.get(), dec);
  return {CacheOwner(TokenizerPtr(BuildTokenizer(tb.get()))), next_id, eos_id};
}

TEST(GrammarJsonSchemaTest, ObjectsPropertiesAdditionalPropertiesAndAliasing) {
  CacheOwner min_cache = MakeMinimalCache();

  // Closed properties enforced in schema declaration order, required subsets,
  // and additionalProperties:false rejecting unknown keys (mutation target).
  const std::string closed =
      R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string"}},"required":["a"],"additionalProperties":false})";
  EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, closed, R"({"a":1})"));
  EXPECT_TRUE(
      AcceptsWholeStringBytewise(min_cache, closed, R"({"a":1,"b":"hi"})"));
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, closed, R"({})"));
  EXPECT_FALSE(
      AcceptsWholeStringBytewise(min_cache, closed, R"({"a":1,"c":2})"));
  EXPECT_FALSE(
      AcceptsWholeStringBytewise(min_cache, closed, R"({"b":"hi","a":1})"));
  EXPECT_FALSE(
      AcceptsWholeStringBytewise(min_cache, closed, R"({"a":1,"a":2})"));

  // Escaped characters in declared keys under closed-trie mode:
  // "a\"b" and "a\\b" and UTF-8 key "café".
  const std::string escaped_keys =
      "{\"type\":\"object\",\"properties\":{\"a\\\"b\":{\"type\":\"integer\"},"
      "\"a\\\\b\":{\"type\":\"boolean\"},\"caf\xC3\xA9\":{\"type\":\"null\"}}"
      ",\"required\":[\"a\\\"b\"],\"additionalProperties\":false}";
  EXPECT_TRUE(
      AcceptsWholeStringBytewise(min_cache, escaped_keys, R"({"a\"b":7})"));
  EXPECT_TRUE(AcceptsWholeStringBytewise(
      min_cache, escaped_keys,
      "{\"a\\\"b\":7,\"a\\\\b\":true,\"caf\xC3\xA9\":null}"));
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, escaped_keys,
                                          R"({"a\"b":7,"a\\b":"not_bool"})"));

  // additionalProperties schema + anti-aliasing check:
  // If key is "\u0061" (escaped "a"), it must resolve to property "a"
  // (integer), NOT fall through to additionalProperties (string), and if "a"
  // was already emitted, "\u0061" must be rejected!
  const std::string aliased =
      R"({"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":{"type":"string"}})";
  EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, aliased,
                                         R"({"a":5,"z":"ok"})",
                                         /*strict=*/false));
  EXPECT_TRUE(
      AcceptsWholeStringBytewise(min_cache, aliased, R"({"\u0061":5})", false));
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, aliased,
                                          R"({"\u0061":"bad"})", false));
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, aliased,
                                          R"({"a":5,"\u0061":6})", false));
  // Declared property "a" cannot be emitted after additional property "z".
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, aliased,
                                          R"({"z":"ok","a":5})", false));

  // Unordered object with additionalProperties: true (empty properties).
  const std::string open_obj =
      R"({"type":"object","additionalProperties":true})";
  EXPECT_TRUE(AcceptsWholeStringBytewise(
      min_cache, open_obj, R"({"k1":[1,true,null],"\uD83D\uDE00":"ok"})",
      false));
}

TEST(GrammarJsonSchemaTest, ArraysTuplesEnumsBoundsFormatsPatternsAndUtf8) {
  CacheOwner min_cache = MakeMinimalCache();

  // Arrays: minItems, maxItems, prefixItems, items: false.
  const std::string arr =
      R"({"type":"array","prefixItems":[{"type":"integer"},{"type":"boolean"}],"items":{"type":"string"},"minItems":2,"maxItems":3})";
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, arr, "[]"));
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, arr, "[1]"));
  EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, arr, "[1,true]"));
  EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, arr, R"([1,false,"x"])"));
  EXPECT_FALSE(
      AcceptsWholeStringBytewise(min_cache, arr, R"([1,false,"x","y"])"));

  const std::string closed_tuple =
      R"({"type":"array","prefixItems":[{"type":"integer"},{"type":"integer"}],"items":false,"minItems":2})";
  EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, closed_tuple, "[10,20]"));
  EXPECT_FALSE(
      AcceptsWholeStringBytewise(min_cache, closed_tuple, "[10,20,30]"));

  // Enums & const narrowed by sibling type, integer bounds, and string bounds.
  const std::string narrowed_int_enum =
      R"({"enum":[1,5,10,"hi"],"type":"integer","minimum":2,"maximum":8})";
  EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, narrowed_int_enum, "5"));
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, narrowed_int_enum, "1"));
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, narrowed_int_enum, "10"));
  EXPECT_FALSE(
      AcceptsWholeStringBytewise(min_cache, narrowed_int_enum, R"("hi")"));

  const std::string narrowed_str_enum =
      R"({"enum":["a","ab","abc","abcd"],"minLength":2,"maxLength":3,"pattern":"^ab.*$"})";
  EXPECT_FALSE(
      AcceptsWholeStringBytewise(min_cache, narrowed_str_enum, R"("a")"));
  EXPECT_TRUE(
      AcceptsWholeStringBytewise(min_cache, narrowed_str_enum, R"("ab")"));
  EXPECT_TRUE(
      AcceptsWholeStringBytewise(min_cache, narrowed_str_enum, R"("abc")"));
  EXPECT_FALSE(
      AcceptsWholeStringBytewise(min_cache, narrowed_str_enum, R"("abcd")"));

  // Int64 extreme bounds + exclusive bounds.
  const std::string extreme_int =
      R"({"type":"integer","minimum":-9223372036854775808,"maximum":9223372036854775807})";
  EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, extreme_int,
                                         "-9223372036854775808"));
  EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, extreme_int,
                                         "9223372036854775807"));
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, extreme_int,
                                          "-9223372036854775809"));
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, extreme_int,
                                          "9223372036854775808"));

  const std::string excl_int =
      R"({"type":"integer","exclusiveMinimum":-2,"exclusiveMaximum":2})";
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, excl_int, "-2"));
  EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, excl_int, "-1"));
  EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, excl_int, "0"));
  EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, excl_int, "1"));
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, excl_int, "2"));

  // Built-in formats (including Gregorian leap years).
  const std::string date_schema = R"({"type":"string","format":"date"})";
  EXPECT_TRUE(
      AcceptsWholeStringBytewise(min_cache, date_schema, R"("2000-02-29")"));
  EXPECT_TRUE(
      AcceptsWholeStringBytewise(min_cache, date_schema, R"("2024-02-29")"));
  EXPECT_FALSE(
      AcceptsWholeStringBytewise(min_cache, date_schema, R"("1900-02-29")"));
  EXPECT_FALSE(
      AcceptsWholeStringBytewise(min_cache, date_schema, R"("2023-02-29")"));
  EXPECT_FALSE(
      AcceptsWholeStringBytewise(min_cache, date_schema, R"("2024-04-31")"));

  EXPECT_TRUE(AcceptsWholeStringBytewise(
      min_cache, R"({"type":"string","format":"date-time"})",
      R"("2024-02-29T23:59:59+01:30")"));
  EXPECT_TRUE(AcceptsWholeStringBytewise(
      min_cache, R"({"type":"string","format":"time"})", R"("12:30:45.125Z")"));
  EXPECT_TRUE(AcceptsWholeStringBytewise(
      min_cache, R"({"type":"string","format":"uuid4"})",
      R"("550e8400-e29b-41d4-a716-446655440000")"));
  EXPECT_FALSE(AcceptsWholeStringBytewise(
      min_cache, R"({"type":"string","format":"uuid4"})",
      R"("550e8400-e29b-11d4-a716-446655440000")"));
  for (bool strict : {false, true}) {
    SCOPED_TRACE(strict ? "strict" : "non-strict");
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","format":"email"})",
        R"("user.name+tag@sub.example.com")", strict));
    EXPECT_FALSE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","format":"email"})", R"("not-an-email")",
        strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","format":"ipv4"})", R"("192.168.1.254")",
        strict));
    EXPECT_FALSE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","format":"ipv4"})", R"("999.1.1.1")",
        strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","format":"ipv6"})", R"("2001:db8::1")",
        strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","format":"uri"})",
        R"("https://example.org/a?b=1#c")", strict));
    bool compiled = true;
    AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","format":"nonexistent-format"})",
        R"("x")", strict, &compiled);
    EXPECT_FALSE(compiled);
  }

  // 4-byte UTF-8 and UTF-16 surrogates counted in codepoints (1 each).
  const std::string len1_str =
      R"({"type":"string","minLength":1,"maxLength":1})";
  EXPECT_TRUE(
      AcceptsWholeStringBytewise(min_cache, len1_str, "\"\xF0\x9F\x98\x80\""));
  EXPECT_TRUE(
      AcceptsWholeStringBytewise(min_cache, len1_str, R"("\uD83D\uDE00")"));
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, len1_str, "\"\""));
  EXPECT_FALSE(
      AcceptsWholeStringBytewise(min_cache, len1_str, "\"\xF0\x9F\x98\x80x\""));
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, len1_str, R"("\uD83D")"));
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, len1_str, R"("\uDE00")"));
  // Raw surrogate UTF-8 ED A0 80 rejected by RFC 3629 DFA.
  EXPECT_FALSE(
      AcceptsWholeStringBytewise(min_cache, len1_str, "\"\xED\xA0\x80\""));
}

TEST(GrammarJsonSchemaTest, RefsAllOfSimultaneousAnyOfOneOfAndStrictMatrix) {
  CacheOwner min_cache = MakeMinimalCache();

  // Recursive $defs/$ref linked list.
  const std::string linked_list = R"({
    "$defs": {
      "node": {
        "type": "object",
        "properties": {
          "val": {"type": "integer"},
          "next": {"anyOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]}
        },
        "required": ["val", "next"],
        "additionalProperties": false
      }
    },
    "$ref": "#/$defs/node"
  })";
  EXPECT_TRUE(AcceptsWholeStringBytewise(
      min_cache, linked_list, R"({"val":1,"next":{"val":2,"next":null}})"));
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, linked_list,
                                          R"({"val":1,"next":{}})"));

  // Simultaneous anyOf + provably disjoint oneOf + allOf merge.
  const std::string sim_branches = R"({
    "anyOf": [{"type": "integer"}, {"type": "string"}],
    "oneOf": [{"type": "integer", "minimum": 8}, {"type": "integer", "maximum": 7}],
    "allOf": [{"minimum": 6}]
  })";
  for (bool strict : {false, true}) {
    EXPECT_TRUE(
        AcceptsWholeStringBytewise(min_cache, sim_branches, "7", strict));
    EXPECT_TRUE(
        AcceptsWholeStringBytewise(min_cache, sim_branches, "8", strict));
    EXPECT_FALSE(
        AcceptsWholeStringBytewise(min_cache, sim_branches, "5", strict));
    EXPECT_FALSE(
        AcceptsWholeStringBytewise(min_cache, sim_branches, R"("hi")", strict));
    bool compiled = true;
    AcceptsWholeStringBytewise(
        min_cache,
        R"({"anyOf":[{"type":"integer"},{"type":"string"}],"oneOf":[{"type":"integer","minimum":5},{"type":"integer","maximum":10}],"allOf":[{"minimum":6}]})",
        "7", strict, &compiled);
    EXPECT_FALSE(compiled);
  }

  // Nested anyOf exceeding 64 branches is rejected statically at compile time.
  {
    std::string branches;
    for (int i = 0; i < 65; ++i) {
      if (i) {
        branches += ",";
      }
      branches += R"({"const":)" + std::to_string(i) + "}";
    }
    std::string nested_over64 =
        R"({"type":"object","properties":{"x":{"anyOf":[)" + branches +
        R"(]}},"required":["x"],"additionalProperties":false})";
    bool compiled = true;
    EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, nested_over64,
                                            R"({"x":0})", true, &compiled));
    EXPECT_FALSE(compiled);
  }

  // Uniform 4-Bucket policy: duration format and x-* metadata work in both
  // modes, while Bucket-4 keywords reject in both modes.
  for (bool strict : {false, true}) {
    SCOPED_TRACE(strict ? "strict" : "non-strict");
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","format":"duration"})", R"("P1D")",
        strict));
    EXPECT_FALSE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","format":"duration"})", R"("P")",
        strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache,
        R"({"type":"object","x-note":"ok","additionalProperties":false})", "{}",
        strict));
    bool compiled = true;
    AcceptsWholeStringBytewise(
        min_cache,
        R"({"type":"object","unknown_kw":1,"additionalProperties":false})",
        "{}", strict, &compiled);
    EXPECT_FALSE(compiled);
    compiled = true;
    AcceptsWholeStringBytewise(min_cache,
                               R"({"type":"integer","multipleOf":2})", "2",
                               strict, &compiled);
    EXPECT_FALSE(compiled);
  }
}

TEST(GrammarJsonSchemaTest, ExhaustiveToyVocabPrefixSoundnessAndCompleteness) {
  // Toy ByteLevel vocab covering all tokens needed for a compact schema:
  // 0:'{' 1:'}' 2:'"' 3:'a' 4:'b' 5:':' 6:',' 7:'1' 8:'-' 9:'#' (EOS)
  ScopedVocabBuilder vb;
  vb.AddToken(0, "{");
  vb.AddToken(1, "}");
  vb.AddToken(2, "\"");
  vb.AddToken(3, "a");
  vb.AddToken(4, "b");
  vb.AddToken(5, ":");
  vb.AddToken(6, ",");
  vb.AddToken(7, "1");
  vb.AddToken(8, "-");
  vb.AddToken(9, "<eos>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  auto vocab = vb.Build();
  ScopedBuilder tb;
  iree_tokenizer_builder_set_segmenter(tb.get(), CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(tb.get(),
                                   CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(tb.get(), vocab.release());
  iree_tokenizer_decoder_t* dec = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), &dec));
  iree_tokenizer_builder_set_decoder(tb.get(), dec);
  CacheOwner cache(TokenizerPtr(BuildTokenizer(tb.get())));

  const std::string schema =
      R"({"type":"object","properties":{"a":{"type":"integer","minimum":-1,"maximum":11},"b":{"type":"string","minLength":1,"maxLength":2,"pattern":"^[ab]+$"}},"required":["a"],"additionalProperties":false})";

  const char kChars[9] = {'{', '}', '"', 'a', 'b', ':', ',', '1', '-'};
  auto is_valid_instance = [](const std::string& s) -> bool {
    if (s == "{\"a\":-1}" || s == "{\"a\":1}" || s == "{\"a\":11}") {
      return true;
    }
    const std::string prefix_a_list[3] = {"{\"a\":-1,", "{\"a\":1,",
                                          "{\"a\":11,"};
    const std::string b_vals[6] = {"a", "b", "aa", "ab", "ba", "bb"};
    for (const auto& pa : prefix_a_list) {
      for (const auto& bv : b_vals) {
        if (s == pa + "\"b\":\"" + bv + "\"}") {
          return true;
        }
      }
    }
    return false;
  };

  // Exhaustively validate every reachable prefix of valid instances (soundness
  // & completeness of mask + allows_eos) AND verify adversarial near-miss
  // strings are rejected by compute_mask at their divergence point.
  std::set<std::string> valid_instances = {
      "{\"a\":-1}",
      "{\"a\":1}",
      "{\"a\":11}",
  };
  for (const char* pa : {"{\"a\":-1,", "{\"a\":1,", "{\"a\":11,"}) {
    for (const char* bv : {"a", "b", "aa", "ab", "ba", "bb"}) {
      valid_instances.insert(std::string(pa) + "\"b\":\"" + bv + "\"}");
    }
  }
  std::set<std::string> valid_prefixes;
  for (const auto& inst : valid_instances) {
    for (size_t k = 0; k <= inst.size(); ++k) {
      valid_prefixes.insert(inst.substr(0, k));
    }
  }

  for (const auto& pref : valid_prefixes) {
    GrammarPtr g = CompileSchema(cache, 10, 9, schema, true);
    if (!pref.empty()) {
      IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
          g.get(), iree_make_string_view(pref.data(), pref.size()), false));
    }
    const uint32_t* mask = loom_serve_text_grammar_compute_mask(g.get());
    bool expected_eos = is_valid_instance(pref);
    EXPECT_EQ(loom_serve_text_grammar_allows_eos(g.get()), expected_eos)
        << pref;
    EXPECT_EQ(MaskBit(mask, 9), expected_eos) << pref;
    for (int tid = 0; tid < 9; ++tid) {
      std::string next_pref = pref + kChars[tid];
      bool expected_allowed = valid_prefixes.count(next_pref) > 0;
      EXPECT_EQ(MaskBit(mask, tid), expected_allowed)
          << "prefix='" << pref << "' next='" << kChars[tid] << "'";
    }
  }
}

// Independent minimal C++ reference validator for our 200+ schema corpus.
struct SimpleSchemaValidator {
  std::string root_schema_json;

  static iree_string_view_t Trim(iree_string_view_t s) {
    iree_string_view_consume_prefix(&s, iree_string_view_empty());
    iree_status_ignore(iree_json_consume_insignificant(&s));
    while (s.size > 0 &&
           (s.data[s.size - 1] == ' ' || s.data[s.size - 1] == '\t' ||
            s.data[s.size - 1] == '\n' || s.data[s.size - 1] == '\r')) {
      --s.size;
    }
    return s;
  }

  static iree_json_value_type_t Classify(iree_string_view_t raw,
                                         iree_string_view_t* out_trimmed) {
    *out_trimmed = Trim(raw);
    if (out_trimmed->size == 0) {
      return IREE_JSON_VALUE_TYPE_NULL;
    }
    char ch = out_trimmed->data[0];
    if (ch == '{') {
      return IREE_JSON_VALUE_TYPE_OBJECT;
    }
    if (ch == '[') {
      return IREE_JSON_VALUE_TYPE_ARRAY;
    }
    if (ch == '"') {
      return IREE_JSON_VALUE_TYPE_STRING;
    }
    if (ch == 't') {
      return IREE_JSON_VALUE_TYPE_TRUE;
    }
    if (ch == 'f') {
      return IREE_JSON_VALUE_TYPE_FALSE;
    }
    if (ch == 'n') {
      return IREE_JSON_VALUE_TYPE_NULL;
    }
    return IREE_JSON_VALUE_TYPE_NUMBER;
  }

  bool Validate(iree_string_view_t schema_raw, iree_string_view_t val_raw,
                iree_json_value_type_t known_type = IREE_JSON_VALUE_TYPE_OBJECT,
                bool has_known_type = false) const {
    schema_raw = Trim(schema_raw);
    if (!has_known_type || known_type != IREE_JSON_VALUE_TYPE_STRING) {
      val_raw = Trim(val_raw);
    }
    if (iree_string_view_equal(schema_raw, IREE_SV("true"))) {
      return true;
    }
    if (iree_string_view_equal(schema_raw, IREE_SV("false"))) {
      return false;
    }

    std::map<std::string, std::pair<iree_json_value_type_t, std::string>> kw;
    struct CollectCtx {
      std::map<std::string, std::pair<iree_json_value_type_t, std::string>>* kw;
    } cctx{&kw};
    iree_status_t st = iree_json_enumerate_object_typed(
        schema_raw,
        +[](void* ud, iree_string_view_t k, iree_json_value_type_t t,
            iree_string_view_t v) -> iree_status_t {
          auto* ctx = static_cast<CollectCtx*>(ud);
          (*ctx->kw)[std::string(k.data, k.size)] =
              std::make_pair(t, std::string(v.data, v.size));
          return iree_ok_status();
        },
        &cctx);
    if (!iree_status_is_ok(st)) {
      iree_status_ignore(st);
      return false;
    }

    if (kw.count("$ref")) {
      std::string ref = kw["$ref"].second;
      if (ref == "#/$defs/node") {
        std::string node_schema;
        iree_status_t rst = iree_json_enumerate_object_typed(
            iree_make_string_view(root_schema_json.data(),
                                  root_schema_json.size()),
            +[](void* ud, iree_string_view_t k, iree_json_value_type_t,
                iree_string_view_t v) -> iree_status_t {
              if (!iree_string_view_equal(k, IREE_SV("$defs"))) {
                return iree_ok_status();
              }
              return iree_json_enumerate_object_typed(
                  v,
                  +[](void* ud2, iree_string_view_t k2, iree_json_value_type_t,
                      iree_string_view_t v2) -> iree_status_t {
                    if (iree_string_view_equal(k2, IREE_SV("node"))) {
                      *static_cast<std::string*>(ud2) =
                          std::string(v2.data, v2.size);
                    }
                    return iree_ok_status();
                  },
                  ud);
            },
            &node_schema);
        if (!iree_status_is_ok(rst) || node_schema.empty()) {
          iree_status_ignore(rst);
          return false;
        }
        return Validate(
            iree_make_string_view(node_schema.data(), node_schema.size()),
            val_raw, known_type, has_known_type);
      }
    }

    if (kw.count("anyOf")) {
      bool any_ok = false;
      struct AnyCtx {
        const SimpleSchemaValidator* self;
        iree_string_view_t val;
        iree_json_value_type_t kt;
        bool hkt;
        bool* any_ok;
      } actx{this, val_raw, known_type, has_known_type, &any_ok};
      iree_status_t ast = iree_json_enumerate_array_typed(
          iree_make_string_view(kw["anyOf"].second.data(),
                                kw["anyOf"].second.size()),
          +[](void* ud, iree_host_size_t, iree_json_value_type_t,
              iree_string_view_t elem) -> iree_status_t {
            auto* ctx = static_cast<AnyCtx*>(ud);
            if (!*ctx->any_ok &&
                ctx->self->Validate(elem, ctx->val, ctx->kt, ctx->hkt)) {
              *ctx->any_ok = true;
            }
            return iree_ok_status();
          },
          &actx);
      if (!iree_status_is_ok(ast) || !any_ok) {
        iree_status_ignore(ast);
        return false;
      }
    }

    if (kw.count("allOf")) {
      bool all_ok = true;
      struct AllCtx {
        const SimpleSchemaValidator* self;
        iree_string_view_t val;
        iree_json_value_type_t kt;
        bool hkt;
        bool* all_ok;
      } lctx{this, val_raw, known_type, has_known_type, &all_ok};
      iree_status_t ast = iree_json_enumerate_array_typed(
          iree_make_string_view(kw["allOf"].second.data(),
                                kw["allOf"].second.size()),
          +[](void* ud, iree_host_size_t, iree_json_value_type_t,
              iree_string_view_t elem) -> iree_status_t {
            auto* ctx = static_cast<AllCtx*>(ud);
            if (*ctx->all_ok &&
                !ctx->self->Validate(elem, ctx->val, ctx->kt, ctx->hkt)) {
              *ctx->all_ok = false;
            }
            return iree_ok_status();
          },
          &lctx);
      if (!iree_status_is_ok(ast) || !all_ok) {
        iree_status_ignore(ast);
        return false;
      }
    }

    iree_string_view_t tval = val_raw;
    iree_json_value_type_t vt =
        has_known_type ? known_type : Classify(val_raw, &tval);

    if (kw.count("const")) {
      if (kw["const"].first == IREE_JSON_VALUE_TYPE_STRING) {
        if (vt != IREE_JSON_VALUE_TYPE_STRING) {
          return false;
        }
        char cbuf[256], vbuf[256];
        iree_host_size_t clen = 0, vlen = 0;
        iree_status_t cst = iree_json_unescape_string(
            iree_make_string_view(kw["const"].second.data(),
                                  kw["const"].second.size()),
            sizeof(cbuf), cbuf, &clen);
        if (!iree_status_is_ok(cst)) {
          iree_status_ignore(cst);
          return false;
        }
        iree_string_view_t inner =
            has_known_type ? tval
                           : iree_string_view_substr(tval, 1, tval.size - 2);
        iree_status_t vst =
            iree_json_unescape_string(inner, sizeof(vbuf), vbuf, &vlen);
        if (!iree_status_is_ok(vst)) {
          iree_status_ignore(vst);
          return false;
        }
        if (clen != vlen || memcmp(cbuf, vbuf, clen) != 0) {
          return false;
        }
      } else {
        if (std::string(tval.data, tval.size) != kw["const"].second) {
          return false;
        }
      }
    }

    if (kw.count("enum")) {
      bool matched = false;
      struct EnumCtx {
        iree_json_value_type_t vt;
        iree_string_view_t tval;
        bool hkt;
        bool* matched;
      } ectx{vt, tval, has_known_type, &matched};
      iree_status_t est = iree_json_enumerate_array_typed(
          iree_make_string_view(kw["enum"].second.data(),
                                kw["enum"].second.size()),
          +[](void* ud, iree_host_size_t, iree_json_value_type_t et,
              iree_string_view_t ev) -> iree_status_t {
            auto* ctx = static_cast<EnumCtx*>(ud);
            if (*ctx->matched) {
              return iree_ok_status();
            }
            if (et == IREE_JSON_VALUE_TYPE_STRING &&
                ctx->vt == IREE_JSON_VALUE_TYPE_STRING) {
              char cbuf[256], vbuf[256];
              iree_host_size_t clen = 0, vlen = 0;
              iree_string_view_t inner =
                  ctx->hkt ? ctx->tval
                           : iree_string_view_substr(ctx->tval, 1,
                                                     ctx->tval.size - 2);
              iree_status_t st1 =
                  iree_json_unescape_string(ev, sizeof(cbuf), cbuf, &clen);
              iree_status_t st2 =
                  iree_json_unescape_string(inner, sizeof(vbuf), vbuf, &vlen);
              if (iree_status_is_ok(st1) && iree_status_is_ok(st2) &&
                  clen == vlen && memcmp(cbuf, vbuf, clen) == 0) {
                *ctx->matched = true;
              }
              iree_status_ignore(st1);
              iree_status_ignore(st2);
            } else if (std::string(ctx->tval.data, ctx->tval.size) ==
                       std::string(ev.data, ev.size)) {
              *ctx->matched = true;
            }
            return iree_ok_status();
          },
          &ectx);
      if (!iree_status_is_ok(est) || !matched) {
        iree_status_ignore(est);
        return false;
      }
    }

    if (kw.count("type")) {
      const std::string& ty = kw["type"].second;
      if (ty == "null" && vt != IREE_JSON_VALUE_TYPE_NULL) {
        return false;
      }
      if (ty == "boolean" && vt != IREE_JSON_VALUE_TYPE_TRUE &&
          vt != IREE_JSON_VALUE_TYPE_FALSE) {
        return false;
      }
      if (ty == "string" && vt != IREE_JSON_VALUE_TYPE_STRING) {
        return false;
      }
      if (ty == "array" && vt != IREE_JSON_VALUE_TYPE_ARRAY) {
        return false;
      }
      if (ty == "object" && vt != IREE_JSON_VALUE_TYPE_OBJECT) {
        return false;
      }
      if (ty == "number" && vt != IREE_JSON_VALUE_TYPE_NUMBER) {
        return false;
      }
      if (ty == "integer") {
        if (vt != IREE_JSON_VALUE_TYPE_NUMBER) {
          return false;
        }
        int64_t tmp = 0;
        iree_status_t ist = iree_json_parse_int64(tval, &tmp);
        if (!iree_status_is_ok(ist)) {
          iree_status_ignore(ist);
          return false;
        }
      }
    }

    if (vt == IREE_JSON_VALUE_TYPE_NUMBER) {
      int64_t iv = 0;
      iree_status_t pst = iree_json_parse_int64(tval, &iv);
      if (iree_status_is_ok(pst)) {
        if (kw.count("minimum")) {
          int64_t lo = std::stoll(kw["minimum"].second);
          if (iv < lo) {
            return false;
          }
        }
        if (kw.count("maximum")) {
          int64_t hi = std::stoll(kw["maximum"].second);
          if (iv > hi) {
            return false;
          }
        }
      } else {
        iree_status_ignore(pst);
      }
    }

    if (vt == IREE_JSON_VALUE_TYPE_STRING) {
      char buf[1024];
      iree_host_size_t blen = 0;
      iree_string_view_t inner =
          has_known_type ? tval
                         : iree_string_view_substr(tval, 1, tval.size - 2);
      iree_status_t ust =
          iree_json_unescape_string(inner, sizeof(buf), buf, &blen);
      if (!iree_status_is_ok(ust)) {
        iree_status_ignore(ust);
        return false;
      }
      size_t cp_cnt = 0;
      for (size_t i = 0; i < blen; ++i) {
        if ((static_cast<uint8_t>(buf[i]) & 0xC0u) != 0x80u) {
          ++cp_cnt;
        }
      }
      if (kw.count("minLength") &&
          cp_cnt < std::stoull(kw["minLength"].second)) {
        return false;
      }
      if (kw.count("maxLength") &&
          cp_cnt > std::stoull(kw["maxLength"].second)) {
        return false;
      }
      if (kw.count("pattern")) {
        char pbuf[256];
        iree_host_size_t plen = 0;
        iree_status_t pst = iree_json_unescape_string(
            iree_make_string_view(kw["pattern"].second.data(),
                                  kw["pattern"].second.size()),
            sizeof(pbuf), pbuf, &plen);
        if (!iree_status_is_ok(pst)) {
          iree_status_ignore(pst);
          return false;
        }
        std::regex re(std::string(pbuf, plen));
        if (!std::regex_search(std::string(buf, blen), re)) {
          return false;
        }
      }
    }

    if (vt == IREE_JSON_VALUE_TYPE_ARRAY) {
      std::vector<std::pair<iree_json_value_type_t, std::string>> elems;
      iree_status_t ast = iree_json_enumerate_array_typed(
          tval,
          +[](void* ud, iree_host_size_t, iree_json_value_type_t t,
              iree_string_view_t v) -> iree_status_t {
            static_cast<
                std::vector<std::pair<iree_json_value_type_t, std::string>>*>(
                ud)
                ->emplace_back(t, std::string(v.data, v.size));
            return iree_ok_status();
          },
          &elems);
      if (!iree_status_is_ok(ast)) {
        iree_status_ignore(ast);
        return false;
      }
      if (kw.count("minItems") &&
          elems.size() < std::stoull(kw["minItems"].second)) {
        return false;
      }
      if (kw.count("maxItems") &&
          elems.size() > std::stoull(kw["maxItems"].second)) {
        return false;
      }
      std::vector<std::string> prefix;
      if (kw.count("prefixItems")) {
        iree_status_ignore(iree_json_enumerate_array_typed(
            iree_make_string_view(kw["prefixItems"].second.data(),
                                  kw["prefixItems"].second.size()),
            +[](void* ud, iree_host_size_t, iree_json_value_type_t,
                iree_string_view_t v) -> iree_status_t {
              static_cast<std::vector<std::string>*>(ud)->emplace_back(v.data,
                                                                       v.size);
              return iree_ok_status();
            },
            &prefix));
      }
      for (size_t i = 0; i < elems.size(); ++i) {
        if (i < prefix.size()) {
          if (!Validate(
                  iree_make_string_view(prefix[i].data(), prefix[i].size()),
                  iree_make_string_view(elems[i].second.data(),
                                        elems[i].second.size()),
                  elems[i].first, true)) {
            return false;
          }
        } else if (kw.count("items")) {
          if (!Validate(iree_make_string_view(kw["items"].second.data(),
                                              kw["items"].second.size()),
                        iree_make_string_view(elems[i].second.data(),
                                              elems[i].second.size()),
                        elems[i].first, true)) {
            return false;
          }
        }
      }
    }

    if (vt == IREE_JSON_VALUE_TYPE_OBJECT) {
      std::map<std::string, std::string> props;
      if (kw.count("properties")) {
        iree_status_ignore(iree_json_enumerate_object_typed(
            iree_make_string_view(kw["properties"].second.data(),
                                  kw["properties"].second.size()),
            +[](void* ud, iree_string_view_t k, iree_json_value_type_t,
                iree_string_view_t v) -> iree_status_t {
              (*static_cast<std::map<std::string, std::string>*>(
                  ud))[std::string(k.data, k.size)] =
                  std::string(v.data, v.size);
              return iree_ok_status();
            },
            &props));
      }
      std::vector<std::string> req;
      if (kw.count("required")) {
        iree_status_ignore(iree_json_enumerate_array_typed(
            iree_make_string_view(kw["required"].second.data(),
                                  kw["required"].second.size()),
            +[](void* ud, iree_host_size_t, iree_json_value_type_t,
                iree_string_view_t v) -> iree_status_t {
              static_cast<std::vector<std::string>*>(ud)->emplace_back(v.data,
                                                                       v.size);
              return iree_ok_status();
            },
            &req));
      }
      std::map<std::string, std::string> got;
      bool obj_ok = true;
      struct ObjCtx {
        const SimpleSchemaValidator* self;
        const std::map<std::string, std::string>* props;
        bool add_false;
        std::string add_schema;
        std::map<std::string, std::string>* got;
        bool* obj_ok;
      } octx{this,
             &props,
             kw.count("additionalProperties") &&
                 kw["additionalProperties"].second == "false",
             (kw.count("additionalProperties") &&
              kw["additionalProperties"].first == IREE_JSON_VALUE_TYPE_OBJECT)
                 ? kw["additionalProperties"].second
                 : "",
             &got,
             &obj_ok};
      iree_status_t ost = iree_json_enumerate_object_typed(
          tval,
          +[](void* ud, iree_string_view_t k, iree_json_value_type_t vt2,
              iree_string_view_t v) -> iree_status_t {
            auto* ctx = static_cast<ObjCtx*>(ud);
            char ubuf[256];
            iree_host_size_t ulen = 0;
            iree_status_t ust =
                iree_json_unescape_string(k, sizeof(ubuf), ubuf, &ulen);
            if (!iree_status_is_ok(ust)) {
              iree_status_ignore(ust);
              *ctx->obj_ok = false;
              return iree_ok_status();
            }
            std::string sk(ubuf, ulen);
            if (!ctx->got->emplace(sk, std::string(v.data, v.size)).second) {
              *ctx->obj_ok = false;
              return iree_ok_status();
            }
            auto it = ctx->props->find(sk);
            if (it != ctx->props->end()) {
              if (!ctx->self->Validate(iree_make_string_view(it->second.data(),
                                                             it->second.size()),
                                       v, vt2, true)) {
                *ctx->obj_ok = false;
              }
            } else if (ctx->add_false) {
              *ctx->obj_ok = false;
            } else if (!ctx->add_schema.empty()) {
              if (!ctx->self->Validate(
                      iree_make_string_view(ctx->add_schema.data(),
                                            ctx->add_schema.size()),
                      v, vt2, true)) {
                *ctx->obj_ok = false;
              }
            }
            return iree_ok_status();
          },
          &octx);
      if (!iree_status_is_ok(ost) || !obj_ok) {
        iree_status_ignore(ost);
        return false;
      }
      for (const auto& rk : req) {
        if (!got.count(rk)) {
          return false;
        }
      }
    }
    return true;
  }
};

TEST(GrammarJsonSchemaTest, CorpusOf220PydanticZodTypeBoxSchemas) {
  RichVocab rv = MakeRichJsonVocab();
  std::vector<std::string> schemas;
  schemas.reserve(240);

  // Build 220 diverse schemas systematically combining real-world Pydantic /
  // Zod / TypeBox idioms.
  const std::vector<std::string> leaf_types = {
      R"({"type":"string","minLength":1,"maxLength":6})",
      R"({"type":"string","pattern":"^[a-z]{2,4}$"})",
      R"({"type":"string","format":"date"})",
      R"({"type":"string","format":"time"})",
      R"({"type":"string","format":"date-time"})",
      R"({"type":"string","format":"uuid"})",
      R"({"type":"string","format":"uuid1"})",
      R"({"type":"string","format":"uuid4"})",
      R"({"type":"integer","minimum":-5,"maximum":42})",
      R"({"type":"number"})",
      R"({"type":"boolean"})",
      R"({"type":"null"})",
      R"({"enum":["ab","cd","foo"]})",
      R"({"const":"baz"})",
      R"({"anyOf":[{"type":"integer","minimum":1,"maximum":12},{"type":"null"}]})",
      R"({"anyOf":[{"type":"string","minLength":2,"maxLength":3},{"type":"boolean"}]})",
  };

  // 1) Pairwise object models (16 * 10 = 160 schemas).
  for (size_t i = 0; i < 160; ++i) {
    const std::string& t1 = leaf_types[i % leaf_types.size()];
    const std::string& t2 = leaf_types[(i * 7 + 3) % leaf_types.size()];
    std::string s = R"({"type":"object","properties":{"a":)" + t1 + R"(,"b":)" +
                    t2 + R"(},"required":)" +
                    (i % 3 == 0 ? R"(["a","b"])" : R"(["a"])") +
                    R"(,"additionalProperties":false})";
    schemas.push_back(std::move(s));
  }
  // 2) Arrays & tuples (30 schemas).
  for (size_t i = 0; i < 30; ++i) {
    const std::string& elem = leaf_types[i % leaf_types.size()];
    if (i % 2 == 0) {
      schemas.push_back(R"({"type":"array","items":)" + elem +
                        R"(,"minItems":1,"maxItems":3})");
    } else {
      schemas.push_back(R"({"type":"array","prefixItems":[)" + elem + "," +
                        leaf_types[(i + 5) % leaf_types.size()] +
                        R"(],"items":false,"minItems":2})");
    }
  }
  // 3) Discriminated unions, nested models, allOf, and $defs/$ref (30 schemas).
  for (size_t i = 0; i < 30; ++i) {
    if (i < 10) {
      schemas.push_back(
          R"({"anyOf":[{"type":"object","properties":{"kind":{"const":"a"},"v":)" +
          leaf_types[i % leaf_types.size()] +
          R"(},"required":["kind","v"],"additionalProperties":false},{"type":"object","properties":{"kind":{"const":"b"},"ok":{"type":"boolean"}},"required":["kind","ok"],"additionalProperties":false}]})");
    } else if (i < 20) {
      schemas.push_back(
          R"({"$defs":{"node":{"type":"object","properties":{"id":{"type":"integer","minimum":1,"maximum":12},"child":{"anyOf":[{"$ref":"#/$defs/node"},{"type":"null"}]}},"required":["id","child"],"additionalProperties":false}},"$ref":"#/$defs/node"})");
    } else {
      schemas.push_back(
          R"({"allOf":[{"type":"object","properties":{"x":{"type":"integer","minimum":0},"y":{"type":"string","minLength":1,"maxLength":4}},"required":["x"]},{"properties":{"x":{"maximum":100},"y":{"maxLength":4}},"required":["y"],"additionalProperties":false}]})");
    }
  }
  ASSERT_GE(schemas.size(), 220u);

  std::mt19937 rng(0x5A11A5A5u);
  for (size_t idx = 0; idx < schemas.size(); ++idx) {
    SCOPED_TRACE(idx);
    SCOPED_TRACE(schemas[idx]);
    GrammarPtr g = CompileSchema(rv.cache, rv.vocab_size, rv.eos, schemas[idx],
                                 /*strict=*/true);
    ASSERT_NE(g, nullptr);
    std::vector<int32_t> generated;
    bool hit_eos = false;
    for (int step = 0; step < 96; ++step) {
      const uint32_t* mask = loom_serve_text_grammar_compute_mask(g.get());
      std::vector<int32_t> legal;
      for (int32_t tid = 0; tid < rv.eos; ++tid) {
        if (MaskBit(mask, tid)) {
          legal.push_back(tid);
        }
      }
      if (MaskBit(mask, rv.eos) &&
          (legal.empty() || step >= 12 || (step >= 4 && (rng() & 1)))) {
        hit_eos = true;
        break;
      }
      IREE_ASSERT_OK_AND_ASSIGN(std::string prefix_so_far,
                                Decode(rv.cache.tokenizer(), generated, true));
      ASSERT_FALSE(legal.empty())
          << "stuck at step " << step << " prefix: " << prefix_so_far;
      int32_t pick = legal[rng() % legal.size()];
      generated.push_back(pick);
      IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(g.get(), pick));
      if (loom_serve_text_grammar_allows_eos(g.get()) && step > 24) {
        const uint32_t* m2 = loom_serve_text_grammar_compute_mask(g.get());
        if (MaskBit(m2, rv.eos)) {
          hit_eos = true;
          break;
        }
      }
    }
    if (!hit_eos) {
      for (int step = 0; step < 512 && !hit_eos; ++step) {
        const uint32_t* mask = loom_serve_text_grammar_compute_mask(g.get());
        if (MaskBit(mask, rv.eos)) {
          hit_eos = true;
          break;
        }
        int32_t pick = -1;
        int best_rank = -1;
        for (int32_t tid = 0; tid < rv.eos; ++tid) {
          if (!MaskBit(mask, tid)) {
            continue;
          }
          IREE_ASSERT_OK_AND_ASSIGN(std::string piece,
                                    Decode(rv.cache.tokenizer(), {tid}, true));
          int rank = 0;
          if (piece == "}") {
            rank = 9;
          } else if (piece == "]") {
            rank = 8;
          } else if (piece == "null") {
            rank = 7;
          } else if (piece == "true") {
            rank = 6;
          } else if (piece == "1") {
            rank = 5;
          } else if (piece == ":") {
            rank = 4;
          } else if (piece == ",") {
            rank = 3;
          } else if (piece == "\"") {
            rank = 2;
          } else if (piece != " " && piece != "\n" && piece != "\t") {
            rank = 1;
          }
          if (rank > best_rank) {
            best_rank = rank;
            pick = tid;
          }
        }
        ASSERT_GE(pick, 0);
        generated.push_back(pick);
        IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(g.get(), pick));
      }
    }
    ASSERT_TRUE(hit_eos);
    EXPECT_TRUE(loom_serve_text_grammar_allows_eos(g.get()));
    IREE_ASSERT_OK_AND_ASSIGN(std::string text,
                              Decode(rv.cache.tokenizer(), generated, true));
    SimpleSchemaValidator validator{schemas[idx]};
    EXPECT_TRUE(validator.Validate(
        iree_make_string_view(schemas[idx].data(), schemas[idx].size()),
        iree_make_string_view(text.data(), text.size())))
        << "generated: " << text;
  }
}

TEST(GrammarJsonSchemaTest, DirectCApiCompileCapsReturnResourceExhausted) {
  CacheOwner min_cache = MakeMinimalCache();
  auto expect_cap = [&](const std::string& schema) {
    loom_serve_text_grammar_t* g = nullptr;
    bool cap_exceeded = false;
    iree_status_t st = loom_serve_text_grammar_create_json_schema(
        min_cache.get(), 4, 3,
        iree_make_string_view(schema.data(), schema.size()), false,
        iree_allocator_system(), &cap_exceeded, &g);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, st);
    EXPECT_TRUE(cap_exceeded);
    EXPECT_EQ(g, nullptr);
  };

  // 1. > 64 KiB schema JSON.
  expect_cap(R"({"type":"object",)" + std::string(65537, ' ') +
             R"("additionalProperties":false})");

  // 2. > 128 properties per object.
  {
    std::string props;
    for (int i = 0; i < 129; ++i) {
      if (i) {
        props += ",";
      }
      props += "\"k" + std::to_string(i) + "\":{\"type\":\"integer\"}";
    }
    expect_cap(R"({"type":"object","properties":{)" + props + "}}");
  }

  // 3. > 512 enum literals.
  {
    std::string vals;
    for (int i = 0; i < 513; ++i) {
      if (i) {
        vals += ",";
      }
      vals += std::to_string(i);
    }
    expect_cap("{\"enum\":[" + vals + "]}");
  }

  // 4. > 2,048 AST nodes (flat array of 2,050 prefixItems schemas, each parsed
  // eagerly by compile_ast, well under 64 KiB JSON bytes).
  {
    std::string items;
    for (int i = 0; i < 2050; ++i) {
      if (i) {
        items += ",";
      }
      items += R"({"type":"null"})";
    }
    expect_cap(R"({"type":"array","prefixItems":[)" + items + "]}");
  }

  // 5. > 8,192 compiled states (long literal enum with > 8,192 total chars).
  {
    std::string lits;
    for (int i = 0; i < 100; ++i) {
      if (i) {
        lits += ",";
      }
      lits += "\"p" + std::to_string(i) + std::string(90, 'x') + "\"";
    }
    expect_cap("{\"enum\":[" + lits + "]}");
  }
}

TEST(GrammarJsonSchemaTest, FuzzMalformedAndMutatedSchemasNoCrashOrLeak) {
  CacheOwner min_cache = MakeMinimalCache();
  const std::vector<std::string> seeds = {
      R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]})",
      R"({"$defs":{"n":{"type":"array","items":{"$ref":"#/$defs/n"}}},"$ref":"#/$defs/n"})",
      R"({"anyOf":[{"pattern":"^[a-z]{1,4}(?:foo|bar)?$"},{"format":"date-time"}]})",
      R"({"allOf":[{"enum":[1,2,3]},{"minimum":2}],"exclusiveMaximum":10})",
      R"({"type":"object","additionalProperties":{"type":"string","minLength":1}})",
  };
  std::mt19937 rng(0xBADC0FFE);
  for (int iter = 0; iter < 1000; ++iter) {
    std::string mut = seeds[iter % seeds.size()];
    const int ops = 1 + static_cast<int>(rng() % 6);
    for (int k = 0; k < ops && !mut.empty(); ++k) {
      size_t pos = rng() % mut.size();
      int mode = static_cast<int>(rng() % 4);
      if (mode == 0) {
        mut[pos] = static_cast<char>(rng() & 0xFF);
      } else if (mode == 1) {
        mut.erase(pos, std::min<size_t>(3, mut.size() - pos));
      } else if (mode == 2) {
        mut.insert(pos, "\\uD800{}[]\"$ref");
      } else {
        mut = mut.substr(0, pos);
      }
    }
    loom_serve_text_grammar_t* g = nullptr;
    bool cap = false;
    iree_status_t st = loom_serve_text_grammar_create_json_schema(
        min_cache.get(), 4, 3, iree_make_string_view(mut.data(), mut.size()),
        (iter & 1) != 0, iree_allocator_system(), &cap, &g);
    if (iree_status_is_ok(st)) {
      ASSERT_NE(g, nullptr);
      const uint32_t* mask = loom_serve_text_grammar_compute_mask(g);
      EXPECT_NE(mask, nullptr);
      loom_serve_text_grammar_free(g);
    } else {
      EXPECT_EQ(g, nullptr);
      iree_status_free(st);
    }
  }
}

TEST(GrammarJsonSchemaTest, RecursiveSatisfiabilityNestedAnyOfAndDraft4Bounds) {
  CacheOwner min_cache = MakeMinimalCache();
  auto expect_invalid = [&](const std::string& schema, bool strict = false) {
    loom_serve_text_grammar_t* g = nullptr;
    bool cap = false;
    iree_status_t st = loom_serve_text_grammar_create_json_schema(
        min_cache.get(), 4, 3,
        iree_make_string_view(schema.data(), schema.size()), strict,
        iree_allocator_system(), &cap, &g);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, st);
    EXPECT_FALSE(cap);
    EXPECT_EQ(g, nullptr);
  };

  // Mandatory recursion cycles with no finite base case must fail admission.
  expect_invalid(
      R"({"type":"object","properties":{"c":{"$ref":"#"}},"required":["c"],"additionalProperties":false})");
  expect_invalid(R"({"type":"array","minItems":1,"items":{"$ref":"#"}})");
  expect_invalid(
      R"({"$defs":{"Dead":{"type":"object","properties":{"c":{"$ref":"#/$defs/Dead"}},"required":["c"]}},"anyOf":[{"$ref":"#/$defs/Dead"},{"type":"string"}]})");

  // Non-discriminated nested anyOf (> 64 product) and ambiguous cyclic anyOf
  // must fail admission cleanly rather than dropping threads at runtime.
  {
    std::string inner;
    for (int i = 0; i < 9; ++i) {
      if (i) {
        inner += ",";
      }
      inner += R"({"const":)" + std::to_string(i) + "}";
    }
    std::string outer;
    for (int i = 0; i < 9; ++i) {
      if (i) {
        outer += ",";
      }
      outer += R"({"type":"object","properties":{"x":{"anyOf":[)" + inner +
               R"(]}},"required":["x"],"additionalProperties":false})";
    }
    expect_invalid(R"({"anyOf":[)" + outer + "]}");
  }
  expect_invalid(
      R"({"$defs":{"Bad":{"anyOf":[{"type":"object","properties":{"x":{"$ref":"#/$defs/Bad"}},"required":["x"],"additionalProperties":false},{"type":"object","properties":{"x":{"$ref":"#/$defs/Bad"},"y":{"type":"integer"}},"required":["x"],"additionalProperties":false}]}},"$ref":"#/$defs/Bad"})");

  // Discriminated recursive union AST (Add | Mul | int) compiles & accepts.
  const std::string disc_ast = R"({
    "$defs": {
      "Expr": {
        "anyOf": [
          {
            "type": "object",
            "properties": {
              "kind": {"const": "add"},
              "l": {"$ref": "#/$defs/Expr"},
              "r": {"$ref": "#/$defs/Expr"}
            },
            "required": ["kind", "l", "r"],
            "additionalProperties": false
          },
          {
            "type": "object",
            "properties": {
              "kind": {"const": "mul"},
              "l": {"$ref": "#/$defs/Expr"},
              "r": {"$ref": "#/$defs/Expr"}
            },
            "required": ["kind", "l", "r"],
            "additionalProperties": false
          },
          {"type": "integer"}
        ]
      }
    },
    "$ref": "#/$defs/Expr"
  })";
  EXPECT_TRUE(AcceptsWholeStringBytewise(
      min_cache, disc_ast,
      R"({"kind":"add","l":1,"r":{"kind":"mul","l":2,"r":3}})"));
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, disc_ast,
                                          R"({"kind":"sub","l":1,"r":2})"));

  // 10x10 discriminated union compiles & accepts cleanly (product > 64 but
  // discriminated at required props[0] "kind").
  {
    std::string inner;
    for (int i = 0; i < 10; ++i) {
      if (i) {
        inner += ",";
      }
      inner += R"({"const":)" + std::to_string(i) + "}";
    }
    std::string outer;
    for (int i = 0; i < 10; ++i) {
      if (i) {
        outer += ",";
      }
      outer +=
          R"({"type":"object","properties":{"kind":{"const":"k)" +
          std::to_string(i) + R"("},"payload":{"anyOf":[)" + inner +
          R"(]}},"required":["kind","payload"],"additionalProperties":false})";
    }
    const std::string disc_10x10 = R"({"anyOf":[)" + outer + "]}";
    EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, disc_10x10,
                                           R"({"kind":"k7","payload":9})"));
    EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, disc_10x10,
                                            R"({"kind":"k10","payload":0})"));
  }

  // minItems/maxItems > 65535 reject in both modes; Draft-4 boolean
  // exclusiveMinimum enforces strictly in both modes.
  for (bool strict : {false, true}) {
    expect_invalid(
        R"({"type":"array","minItems":70000,"items":{"type":"integer"}})",
        strict);
    expect_invalid(
        R"({"type":"array","maxItems":100000,"items":{"type":"integer"}})",
        strict);
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"number","minimum":0,"exclusiveMinimum":true})",
        "1.5", strict));
    EXPECT_FALSE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"number","minimum":0,"exclusiveMinimum":true})",
        "0", strict));
    EXPECT_FALSE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"number","minimum":0,"exclusiveMinimum":true})",
        "-0", strict));
  }
}

TEST(GrammarJsonSchemaTest, NestedLoweringResourceCapsAndExportedSchemas) {
  CacheOwner min_cache = MakeMinimalCache();

  // Object anyOf + sibling properties/enum across 1 and 16 groups without
  // shallow scratch pointer aliasing.
  {
    const std::string one_group = R"({
      "type": "object",
      "properties": {"tag": {"enum": ["a", "b", "c"]}, "n": {"type": "integer"}},
      "required": ["tag"],
      "anyOf": [
        {"properties": {"tag": {"enum": ["a", "b"]}}, "additionalProperties": false},
        {"properties": {"tag": {"enum": ["b", "c"]}}, "additionalProperties": false}
      ],
      "additionalProperties": false
    })";
    EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, one_group,
                                           R"({"tag":"a","n":1})"));
    EXPECT_TRUE(
        AcceptsWholeStringBytewise(min_cache, one_group, R"({"tag":"c"})"));

    // Nested allOf of 16 anyOf groups exercises clone_merged shifting within
    // the 256-branch cross-product cap (1^14 * 2^2 = 4).
    std::string groups;
    for (int i = 0; i < 16; ++i) {
      if (i) {
        groups += ",";
      }
      if (i < 2) {
        groups +=
            R"({"anyOf":[{"properties":{"p":{"type":"integer"}}},{"properties":{"p":{"enum":[1,2]}}}]})";
      } else {
        groups += R"({"anyOf":[{"properties":{"p":{"type":"integer"}}}]})";
      }
    }
    const std::string sixteen =
        R"({"type":"object","properties":{"p":{"enum":[1,2]}},"required":["p"],"additionalProperties":false,"allOf":[)" +
        groups + "]}";
    EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, sixteen, R"({"p":2})"));
    EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, sixteen, R"({"p":3})"));
  }

  // 60 KiB deeply nested regex rejected cleanly (no stack overflow).
  {
    std::string pat = "^";
    pat.append(30000, '(');
    pat += "a";
    pat.append(30000, ')');
    pat += "$";
    const std::string schema = R"({"type":"string","pattern":")" + pat + "\"}";
    loom_serve_text_grammar_t* g = nullptr;
    bool cap = false;
    iree_status_t st = loom_serve_text_grammar_create_json_schema(
        min_cache.get(), 4, 3,
        iree_make_string_view(schema.data(), schema.size()), true,
        iree_allocator_system(), &cap, &g);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, st);
    EXPECT_EQ(g, nullptr);
  }

  // 3x64 contradicting allOf/anyOf hits resource cap quickly.
  {
    std::string g1, g2, g3;
    for (int i = 0; i < 64; ++i) {
      if (i) {
        g1 += ",";
        g2 += ",";
        g3 += ",";
      }
      g1 += R"({"const":)" + std::to_string(i) + "}";
      g2 += R"({"const":)" + std::to_string(1000 + i) + "}";
      g3 += R"({"const":)" + std::to_string(2000 + i) + "}";
    }
    const std::string blowup = R"({"allOf":[{"anyOf":[)" + g1 +
                               R"(]},{"anyOf":[)" + g2 + R"(]},{"anyOf":[)" +
                               g3 + "]}]}";
    loom_serve_text_grammar_t* g = nullptr;
    bool cap = false;
    iree_status_t st = loom_serve_text_grammar_create_json_schema(
        min_cache.get(), 4, 3,
        iree_make_string_view(blowup.data(), blowup.size()), true,
        iree_allocator_system(), &cap, &g);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, st);
    EXPECT_TRUE(cap);
    EXPECT_EQ(g, nullptr);
  }

  // Exponential NFA regex fails determinization work cap cleanly;
  // disjoint pattern intersection returns INVALID_ARGUMENT (unsatisfiable).
  {
    const std::string exp_rx =
        R"({"type":"string","pattern":"^(a|b)*a(a|b){12}$"})";
    loom_serve_text_grammar_t* g = nullptr;
    bool cap = false;
    iree_status_t st = loom_serve_text_grammar_create_json_schema(
        min_cache.get(), 4, 3,
        iree_make_string_view(exp_rx.data(), exp_rx.size()), true,
        iree_allocator_system(), &cap, &g);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, st);
    EXPECT_TRUE(cap);
    EXPECT_EQ(g, nullptr);

    const std::string disj_pat =
        R"({"allOf":[{"type":"string","pattern":"^a"},{"type":"string","pattern":"^b"}]})";
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_grammar_create_json_schema(
            min_cache.get(), 4, 3,
            iree_make_string_view(disj_pat.data(), disj_pat.size()), true,
            iree_allocator_system(), &cap, &g));
  }

  // 150-deep optional $defs chain exceeds compile recursion cap cleanly.
  {
    std::string defs = "\"n0\":{\"type\":\"integer\"}";
    for (int i = 1; i <= 150; ++i) {
      defs += ",\"n" + std::to_string(i) +
              R"(":{"type":"object","properties":{"c":{"$ref":"#/$defs/n)" +
              std::to_string(i - 1) + R"("}},"additionalProperties":false})";
    }
    const std::string deep =
        R"({"$defs":{)" + defs + R"(},"$ref":"#/$defs/n150"})";
    loom_serve_text_grammar_t* g = nullptr;
    bool cap = false;
    iree_status_t st = loom_serve_text_grammar_create_json_schema(
        min_cache.get(), 4, 3, iree_make_string_view(deep.data(), deep.size()),
        true, iree_allocator_system(), &cap, &g);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, st);
    EXPECT_EQ(g, nullptr);
  }

  // Real exported Pydantic v2, Zod, and TypeBox schemas.
  {
    const std::string pydantic_v2 = R"({
      "$defs": {
        "Status": {"enum": ["open", "closed"], "title": "Status", "type": "string"}
      },
      "additionalProperties": false,
      "description": "Ticket payload",
      "properties": {
        "id": {"minimum": 1, "title": "Id", "type": "integer"},
        "status": {"$ref": "#/$defs/Status", "default": "open"},
        "assignee": {"anyOf": [{"type": "string", "minLength": 1}, {"type": "null"}], "default": null}
      },
      "required": ["id", "status"],
      "title": "Ticket",
      "type": "object"
    })";
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, pydantic_v2, R"({"id":7,"status":"open","assignee":null})",
        true));
    EXPECT_FALSE(AcceptsWholeStringBytewise(
        min_cache, pydantic_v2, R"({"id":0,"status":"open","assignee":null})",
        true));

    const std::string zod_union = R"({
      "$schema": "http://json-schema.org/draft-07/schema#",
      "oneOf": [
        {
          "type": "object",
          "properties": {"kind": {"const": "text"}, "body": {"type": "string", "minLength": 1}},
          "required": ["kind", "body"],
          "additionalProperties": false
        },
        {
          "type": "object",
          "properties": {"kind": {"const": "score"}, "value": {"type": "number", "minimum": 0, "maximum": 1}},
          "required": ["kind", "value"],
          "additionalProperties": false
        }
      ]
    })";
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, zod_union, R"({"kind":"score","value":0.75})", true));
    EXPECT_FALSE(AcceptsWholeStringBytewise(
        min_cache, zod_union, R"({"kind":"score","value":1.5})", true));

    const std::string typebox = R"({
      "type": "object",
      "title": "Event",
      "description": "Telemetry event",
      "properties": {
        "ts": {"type": "string", "format": "date-time"},
        "ip": {"type": "string", "format": "ipv4"}
      },
      "required": ["ts"],
      "additionalProperties": false
    })";
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, typebox, R"({"ts":"2026-12-07T00:00:00Z","ip":"10.0.0.1"})",
        true));
  }
}

TEST(GrammarJsonSchemaTest, FourBucketPolicyMatrixAndUnescapedDel) {
  CacheOwner min_cache = MakeMinimalCache();
  auto expect_invalid_naming = [&](const std::string& schema, bool strict,
                                   const char* name_substr) {
    loom_serve_text_grammar_t* g = nullptr;
    bool cap = false;
    iree_status_t st = loom_serve_text_grammar_create_json_schema(
        min_cache.get(), 4, 3,
        iree_make_string_view(schema.data(), schema.size()), strict,
        iree_allocator_system(), &cap, &g);
    EXPECT_TRUE(iree_status_is_invalid_argument(st))
        << "schema=" << schema
        << " status=" << iree_status_code_string(iree_status_code(st));
    EXPECT_EQ(g, nullptr);
    char buf[512];
    iree_host_size_t len = 0;
    if (iree_status_format(st, sizeof(buf), buf, &len) && name_substr) {
      EXPECT_NE(std::string(buf, len).find(name_substr), std::string::npos)
          << std::string(buf, len);
    }
    iree_status_ignore(st);
  };

  for (bool strict : {false, true}) {
    SCOPED_TRACE(strict ? "strict" : "non-strict");

    // Bucket 1: metadata & x-* vendor annotations accepted & ignored.
    const std::string b1 = R"({
      "$schema": "https://json-schema.org/draft/2020-12/schema",
      "$id": "https://example.org/s",
      "$anchor": "root",
      "$vocabulary": {"https://example.org/v": true},
      "$comment": "ignored",
      "title": "T",
      "description": "D",
      "default": "hi",
      "examples": ["hi"],
      "readOnly": true,
      "writeOnly": false,
      "deprecated": true,
      "contentMediaType": "text/plain",
      "contentEncoding": "utf-8",
      "x-custom": {"nested": [1, 2]},
      "type": "string",
      "minLength": 2
    })";
    EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, b1, R"("ok")", strict));
    EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, b1, R"("x")", strict));

    // Bucket 3: unanchored and half-anchored regexes.
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","pattern":"foo"})", R"("xxfooyy")",
        strict));
    EXPECT_FALSE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","pattern":"foo"})", R"("xxfoyy")",
        strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","pattern":"^abc"})", R"("abcdef")",
        strict));
    EXPECT_FALSE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","pattern":"^abc"})", R"("xabc")",
        strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","pattern":"xyz$"})", R"("abcxyz")",
        strict));
    EXPECT_FALSE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","pattern":"xyz$"})", R"("xyz1")",
        strict));

    // Inner anchors / lookarounds / backreferences rejected even inside anyOf.
    for (
        const char* bad_rx : {
            R"json({"type":"string","pattern":"(a|^b)"})json",
            R"json({"type":"string","pattern":"(?=a)b"})json",
            R"json({"type":"string","pattern":"(a)\\1"})json",
            R"json({"anyOf":[{"type":"integer"},{"type":"string","pattern":"(a|^b)"}]})json",
        }) {
      bool compiled = true;
      AcceptsWholeStringBytewise(min_cache, bad_rx, R"("a")", strict,
                                 &compiled);
      EXPECT_FALSE(compiled) << bad_rx;
    }

    // Finite decimal number bounds, -0, scientific-notation bounds, Draft-4
    // exclusiveMaximum, and 32-digit unbounded number cap.
    const std::string dec_rng =
        R"({"type":"number","minimum":-0.5,"maximum":12,"exclusiveMaximum":true})";
    EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, dec_rng, "-0.5", strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, dec_rng, "-0", strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, dec_rng, "10.5", strict));
    EXPECT_TRUE(
        AcceptsWholeStringBytewise(min_cache, dec_rng, "11.99", strict));
    EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, dec_rng, "12", strict));
    EXPECT_FALSE(
        AcceptsWholeStringBytewise(min_cache, dec_rng, "-0.6", strict));
    const std::string sci_rng =
        R"({"type":"number","minimum":1e-2,"maximum":1.5e1})";
    EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, sci_rng, "0.01", strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, sci_rng, "15.0", strict));
    EXPECT_FALSE(
        AcceptsWholeStringBytewise(min_cache, sci_rng, "0.009", strict));
    EXPECT_FALSE(
        AcceptsWholeStringBytewise(min_cache, sci_rng, "15.01", strict));
    const std::string pos_only =
        R"({"type":"number","exclusiveMinimum":0,"maximum":1})";
    EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, pos_only, "-0", strict));
    EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, pos_only, "0", strict));
    EXPECT_TRUE(
        AcceptsWholeStringBytewise(min_cache, pos_only, "0.001", strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, R"({"type":"number"})",
                                           std::string(32, '9'), strict));
    EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, R"({"type":"number"})",
                                            std::string(33, '9'), strict));

    // Extended format suite.
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","format":"duration"})",
        R"("P3Y6M4DT12H30M5S")", strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","format":"duration"})", R"("P2W")",
        strict));
    EXPECT_FALSE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","format":"duration"})", R"("PT")",
        strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","format":"hostname"})",
        R"("api-1.example.com")", strict));
    EXPECT_FALSE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","format":"hostname"})", R"("-bad.host")",
        strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","format":"uri-reference"})",
        R"("/v1/items?q=1#top")", strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","format":"byte"})",
        R"("U29tZUJhc2U2NA==")", strict));
    EXPECT_FALSE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","format":"byte"})", R"("not!b64")",
        strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"string","format":"password"})", R"("s3cr3t!")",
        strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"integer","format":"int32"})", "2147483647",
        strict));
    EXPECT_FALSE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"integer","format":"int32"})", "2147483648",
        strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"integer","format":"int64"})",
        "-9223372036854775808", strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"number","format":"float"})", "3.25", strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"type":"number","format":"double"})", "-1e-5", strict));

    // Provably disjoint oneOf accepted, overlapping oneOf rejected even
    // nested inside anyOf.
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache,
        R"({"oneOf":[{"type":"number","minimum":0,"exclusiveMaximum":1},{"type":"number","minimum":1,"maximum":2}]})",
        "0.5", strict));
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache,
        R"({"oneOf":[{"type":"string","pattern":"^a"},{"type":"string","pattern":"^b"}]})",
        R"("apple")", strict));
    expect_invalid_naming(
        R"({"oneOf":[{"type":"string","pattern":"foo"},{"type":"string","pattern":"bar"}]})",
        strict, "oneOf");
    expect_invalid_naming(
        R"({"anyOf":[{"type":"null"},{"oneOf":[{"type":"integer","minimum":1,"maximum":10},{"type":"integer","minimum":5,"maximum":15}]}]})",
        strict, "oneOf");

    // Unsatisfiable false pruned in anyOf, rejected at outer boundary.
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, R"({"anyOf":[false,{"type":"boolean"}]})", "true", strict));
    expect_invalid_naming(R"({"anyOf":[false,{"minimum":10,"maximum":5}]})",
                          strict, nullptr);

    // Unescaped DEL (0x7F) accepted in strings and keys per RFC 8259 Section 7.
    EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, R"({"type":"string"})",
                                           "\"a\x7F"
                                           "b\"",
                                           strict));

    // Bucket 4: unenforceable assertions & typos rejected naming the keyword.
    const std::pair<const char*, const char*> b4_cases[] = {
        {R"({"not":{"type":"null"}})", "not"},
        {R"({"if":{"type":"integer"},"then":{"minimum":0}})", "if"},
        {R"({"type":"object","dependentRequired":{"a":["b"]}})",
         "dependentRequired"},
        {R"({"type":"object","dependentSchemas":{"a":{"required":["b"]}}})",
         "dependentSchemas"},
        {R"({"type":"object","dependencies":{"a":["b"]}})", "dependencies"},
        {R"({"type":"array","uniqueItems":true})", "uniqueItems"},
        {R"({"type":"array","contains":{"type":"integer"}})", "contains"},
        {R"({"type":"array","minContains":1})", "minContains"},
        {R"({"type":"array","maxContains":2})", "maxContains"},
        {R"({"type":"object","patternProperties":{"^a":{"type":"integer"}}})",
         "patternProperties"},
        {R"({"type":"object","propertyNames":{"pattern":"^a"}})",
         "propertyNames"},
        {R"({"type":"object","unevaluatedProperties":false})",
         "unevaluatedProperties"},
        {R"({"type":"array","unevaluatedItems":false})", "unevaluatedItems"},
        {R"({"type":"object","minProperties":1})", "minProperties"},
        {R"({"type":"object","maxProperties":2})", "maxProperties"},
        {R"({"type":"integer","multipleOf":3})", "multipleOf"},
        {R"({"type":"object","propreties":{}})", "propreties"},
    };
    for (const auto& tc : b4_cases) {
      expect_invalid_naming(tc.first, strict, tc.second);
    }
  }

  // Bucket 2: required keys outside properties synthesized when open/omitted
  // in non-strict mode; rejected when closed or strict:true.
  const std::string req_outside_omitted =
      R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a","b"]})";
  EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, req_outside_omitted,
                                         R"({"a":1,"b":"ok"})", false));
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, req_outside_omitted,
                                          R"({"a":1})", false));
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, req_outside_omitted,
                                          R"({"a":1,"b":"ok","c":2})", false));
  expect_invalid_naming(req_outside_omitted, true, "required");

  const std::string req_outside_schema =
      R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a","b"],"additionalProperties":{"type":"boolean"}})";
  EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, req_outside_schema,
                                         R"({"a":1,"b":true})", false));
  EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, req_outside_schema,
                                          R"({"a":1,"b":123})", false));

  expect_invalid_naming(
      R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a","b"],"additionalProperties":false})",
      false, nullptr);
  EXPECT_TRUE(AcceptsWholeStringBytewise(
      min_cache,
      R"({"anyOf":[{"type":"object","properties":{"a":{"type":"integer"}},"required":["a","b"],"additionalProperties":false},{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false}]})",
      R"({"a":1})", false));
}

TEST(GrammarJsonSchemaTest, DifferentialFastPathEquivalence) {
  RichVocab rv = MakeRichJsonVocab();
  const iree_tokenizer_vocab_t* vocab =
      iree_tokenizer_vocab(rv.cache.tokenizer());

  auto assert_mask_exact = [&](const std::string& label,
                               loom_serve_text_grammar_t* g, bool expect_eos) {
    SCOPED_TRACE(label);
    EXPECT_EQ(loom_serve_text_grammar_allows_eos(g), expect_eos);
    // Test both cold/first compute and warm memo-hit compute.
    const size_t words = (rv.vocab_size + 31) / 32;
    std::vector<uint32_t> mask1(words, 0), mask2(words, 0);
    std::memcpy(mask1.data(), loom_serve_text_grammar_compute_mask(g),
                words * sizeof(uint32_t));
    std::memcpy(mask2.data(), loom_serve_text_grammar_compute_mask(g),
                words * sizeof(uint32_t));
    EXPECT_EQ(mask1, mask2);

    std::vector<uint8_t> scratch(1024);
    for (int32_t id = 0; id < rv.vocab_size; ++id) {
      if (id == rv.eos) {
        EXPECT_EQ(MaskBit(mask1.data(), id), expect_eos) << "eos id=" << id;
        continue;
      }
      const iree_tokenizer_token_attr_t attrs =
          iree_tokenizer_vocab_token_attrs(vocab, id);
      if (iree_any_bit_set(attrs, IREE_TOKENIZER_TOKEN_ATTR_SPECIAL |
                                      IREE_TOKENIZER_TOKEN_ATTR_UNUSED)) {
        EXPECT_FALSE(MaskBit(mask1.data(), id)) << "special id=" << id;
        continue;
      }
      const iree_string_view_t piece =
          iree_tokenizer_vocab_token_text(vocab, id);
      // Skip tokens that aren't exact pre-decoded view text only via direct
      // cache offsets + data, matching compute_mask's ground truth!
      (void)piece;
      const uint32_t start = rv.cache.get()->offsets[id];
      const uint32_t end = rv.cache.get()->offsets[id + 1];
      const bool is_byte =
          loom_runtime_vocab_mask_cache_is_byte_token(rv.cache.get(), id);
      const iree_string_view_t sv = iree_make_string_view(
          reinterpret_cast<const char*>(rv.cache.get()->data + start),
          end - start);
      const bool expected =
          sv.size > 0 && loom_serve_text_grammar_accepts_bytes(g, sv, is_byte);
      EXPECT_EQ(MaskBit(mask1.data(), id), expected)
          << "id=" << id << " bytes='" << std::string(sv.data, sv.size) << "'";
    }
  };

  // 1. Bounded string Fast Path 1 across every cp_count (0..6) and surrogates,
  //    plus multi-thread no-DFA union.
  {
    const std::string bounded =
        R"({"type":"string","minLength":2,"maxLength":6})";
    GrammarPtr g = CompileSchema(rv.cache, rv.vocab_size, rv.eos, bounded);
    IREE_ASSERT_OK(
        loom_serve_text_grammar_advance_bytes(g.get(), IREE_SV("\""), false));
    for (int cp = 0; cp <= 6; ++cp) {
      assert_mask_exact("bounded cp=" + std::to_string(cp), g.get(), false);
      if (cp < 6) {
        IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
            g.get(), IREE_SV("a"), false));
      }
    }
    GrammarPtr g_surr = CompileSchema(rv.cache, rv.vocab_size, rv.eos, bounded);
    IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
        g_surr.get(), IREE_SV(R"("\uD83D\uDE00)"), false));
    assert_mask_exact("bounded after surrogate", g_surr.get(), false);

    const std::string nodfa_union =
        R"({"anyOf":[{"type":"string","minLength":1,"maxLength":3},{"type":"string","minLength":4}]})";
    GrammarPtr gu = CompileSchema(rv.cache, rv.vocab_size, rv.eos, nodfa_union);
    IREE_ASSERT_OK(
        loom_serve_text_grammar_advance_bytes(gu.get(), IREE_SV("\""), false));
    assert_mask_exact("nodfa multi-thread union", gu.get(), false);
  }

  // 2. DFA string Fast Path 1b (single-thread and 3-way multi-thread union).
  {
    const std::string dt = R"({"type":"string","format":"date-time"})";
    GrammarPtr g = CompileSchema(rv.cache, rv.vocab_size, rv.eos, dt);
    IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
        g.get(), IREE_SV("\"2024-02-29"), false));
    assert_mask_exact("date-time DFA mid", g.get(), false);

    const std::string rx = R"({"type":"string","pattern":"[a-z]{2}[0-9]+"})";
    GrammarPtr grx = CompileSchema(rv.cache, rv.vocab_size, rv.eos, rx);
    IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
        grx.get(), IREE_SV("\"xxab"), false));
    assert_mask_exact("unanchored pattern DFA", grx.get(), false);

    const std::string union3 =
        R"({"anyOf":[{"type":"string","format":"date-time"},{"type":"string","pattern":"[a-z]{2}[0-9]+"},{"type":"string","minLength":2,"maxLength":5}]})";
    GrammarPtr gu3 = CompileSchema(rv.cache, rv.vocab_size, rv.eos, union3);
    IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
        gu3.get(), IREE_SV("\"20"), false));
    assert_mask_exact("3-way string union FastPath 1b", gu3.get(), false);

    // 12-way and 64-way string DFA unions (all 1..64 active threads in
    // FastPath 1b and 64-way memoization).
    auto make_suffix_union = [](int ways) {
      std::string s = R"({"anyOf":[)";
      for (int i = 0; i < ways; ++i) {
        if (i) {
          s += ",";
        }
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%02d", i);
        s +=
            R"({"type":"string","pattern":".*-s)" + std::string(buf) + R"($"})";
      }
      s += "]}";
      return s;
    };
    const std::string union12 = make_suffix_union(12);
    const std::string union64 = make_suffix_union(64);
    for (const auto& [name, schema_str] :
         {std::pair<std::string, std::string>{"12-way", union12},
          std::pair<std::string, std::string>{"64-way", union64}}) {
      for (const char* pfx : {R"("hello )", R"("hello world )", R"("hello\n)",
                              R"("\uD83D\uDE00)", R"("ok-s07)"}) {
        GrammarPtr gs =
            CompileSchema(rv.cache, rv.vocab_size, rv.eos, schema_str);
        IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
            gs.get(), iree_make_cstring_view(pfx), false));
        assert_mask_exact(name + " string union @ " + pfx, gs.get(), false);
      }
    }

    // 64-way mixed union combining patterns, date-time format, and
    // minLength/maxLength bounds (no-DFA + DFA mixed threads).
    std::string mixed64 =
        R"({"anyOf":[{"type":"string","format":"date-time"},{"type":"string","minLength":2,"maxLength":6})";
    for (int i = 0; i < 62; ++i) {
      char buf[16];
      std::snprintf(buf, sizeof(buf), "%02d", i);
      mixed64 += R"(,{"type":"string","pattern":"^[a-z])" + std::string(buf) +
                 R"(-[a-z0-9]{1,8}$"})";
    }
    mixed64 += "]}";
    for (const char* pfx : {R"("a03-)", R"("2024-)"}) {
      GrammarPtr gm = CompileSchema(rv.cache, rv.vocab_size, rv.eos, mixed64);
      IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
          gm.get(), iree_make_cstring_view(pfx), false));
      assert_mask_exact(std::string("64-way mixed string union @ ") + pfx,
                        gm.get(), false);
    }

    // 16-way non-discriminated object anyOf sharing property "v" with distinct
    // patterns.
    std::string obj_union16 = R"({"anyOf":[)";
    for (int i = 0; i < 16; ++i) {
      if (i) {
        obj_union16 += ",";
      }
      char buf[16];
      std::snprintf(buf, sizeof(buf), "%02d", i);
      obj_union16 +=
          R"({"type":"object","properties":{"v":{"type":"string","pattern":"^p)" +
          std::string(buf) +
          R"(-[a-z]+$"}},"required":["v"],"additionalProperties":false})";
    }
    obj_union16 += "]}";
    for (const char* pfx : {R"({"v":"p)", R"({"v":"p05-a)"}) {
      GrammarPtr go =
          CompileSchema(rv.cache, rv.vocab_size, rv.eos, obj_union16);
      IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
          go.get(), iree_make_cstring_view(pfx), false));
      assert_mask_exact(std::string("16-way object string union @ ") + pfx,
                        go.get(), false);
    }
  }

  // 3. Fast Path 2: open JS_LEX_OBJ_KEY.
  {
    const std::string open_obj =
        R"({"type":"object","properties":{"x":{"type":"integer"}},"additionalProperties":{"type":"string"}})";
    GrammarPtr g =
        CompileSchema(rv.cache, rv.vocab_size, rv.eos, open_obj, false);
    IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
        g.get(), IREE_SV("{\"x\":1,\"z"), false));
    assert_mask_exact("open obj key", g.get(), false);
  }

  // 4. Structural whitespace sub-buckets (WS_NONE, WS_NL1, WS_INDENT=0/1/19/20,
  //    post-number at depth 0 vs depth 1, and memo equivalence across
  //    ws_count).
  {
    const std::string arr = R"({"type":"array","items":{"type":"integer"}})";
    for (const char* pfx : {"[", "[\n", "[\n\n", "[\n "}) {
      GrammarPtr g = CompileSchema(rv.cache, rv.vocab_size, rv.eos, arr);
      IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
          g.get(), iree_make_cstring_view(pfx), false));
      assert_mask_exact(std::string("ws ") + pfx, g.get(), false);
    }
    const std::string sp19 = "[\n" + std::string(19, ' ');
    const std::string sp20 = "[\n" + std::string(20, ' ');
    GrammarPtr g19 = CompileSchema(rv.cache, rv.vocab_size, rv.eos, arr);
    GrammarPtr g20 = CompileSchema(rv.cache, rv.vocab_size, rv.eos, arr);
    IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
        g19.get(), iree_make_string_view(sp19.data(), sp19.size()), false));
    IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
        g20.get(), iree_make_string_view(sp20.data(), sp20.size()), false));
    assert_mask_exact("ws_indent=19", g19.get(), false);
    assert_mask_exact("ws_indent=20", g20.get(), false);

    // Post-number at depth > 0 vs depth == 0.
    GrammarPtr g_arr_num = CompileSchema(rv.cache, rv.vocab_size, rv.eos, arr);
    IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
        g_arr_num.get(), IREE_SV("[42"), false));
    assert_mask_exact("post-number depth>0", g_arr_num.get(), false);

    GrammarPtr g_root_num =
        CompileSchema(rv.cache, rv.vocab_size, rv.eos, R"({"type":"number"})");
    IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
        g_root_num.get(), IREE_SV("3.14"), false));
    assert_mask_exact("post-number depth==0", g_root_num.get(), true);
  }
}

TEST(GrammarJsonSchemaTest, DagFlatteningSurrogateMemoAndDfaDeduplication) {
  CacheOwner min_cache = MakeMinimalCache();

  // 6-layer $ref oneOf-of-anyOfs DAG (64^6 unmemoized paths, <20 KiB) must
  // terminate rapidly via disjoint pair memoization and work budget.
  {
    auto make_64_refs = [](const std::string& target) {
      std::string out;
      for (int i = 0; i < 64; ++i) {
        if (i) {
          out += ",";
        }
        out += R"({"$ref":"#/$defs/)" + target + R"("})";
      }
      return out;
    };
    std::string defs = R"("L0":{"type":"integer"})";
    for (int lvl = 1; lvl <= 6; ++lvl) {
      defs += R"(,"L)" + std::to_string(lvl) + R"(":{"anyOf":[)" +
              make_64_refs("L" + std::to_string(lvl - 1)) + "]}";
    }
    const std::string bad_dag =
        R"({"$defs":{)" + defs +
        R"(},"oneOf":[{"$ref":"#/$defs/L6"},{"type":"number"}]})";
    ASSERT_LT(bad_dag.size(), 20u * 1024u);
    loom_serve_text_grammar_t* g = nullptr;
    bool cap = false;
    iree_status_t st = loom_serve_text_grammar_create_json_schema(
        min_cache.get(), 4, 3,
        iree_make_string_view(bad_dag.data(), bad_dag.size()), true,
        iree_allocator_system(), &cap, &g);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, st);
    EXPECT_EQ(g, nullptr);

    // Valid disjoint $ref oneOf DAG completes rapidly via memo reuse.
    const std::string good_dag =
        R"({"$defs":{)" + defs +
        R"(},"oneOf":[{"$ref":"#/$defs/L6"},{"type":"string"}]})";
    EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, good_dag, "42", true));
    EXPECT_TRUE(
        AcceptsWholeStringBytewise(min_cache, good_dag, R"("ok")", true));
    EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, good_dag, "true", true));
  }

  // 7-layer $ref anyOf DAG (L7 = 64^7 paths) at root, inside object
  // properties, and inside array items; plus nested binary anyOf >128 inner
  // nodes collapsing to <=64 leaves inside an array item.
  {
    auto make_64_refs = [](const std::string& target) {
      std::string out;
      for (int i = 0; i < 64; ++i) {
        if (i) {
          out += ",";
        }
        out += R"({"$ref":"#/$defs/)" + target + R"("})";
      }
      return out;
    };
    std::string defs = R"("L0":{"type":"integer"})";
    for (int lvl = 1; lvl <= 7; ++lvl) {
      defs += R"(,"L)" + std::to_string(lvl) + R"(":{"anyOf":[)" +
              make_64_refs("L" + std::to_string(lvl - 1)) + "]}";
    }
    const std::string root_dag =
        R"({"$defs":{)" + defs + R"(},"$ref":"#/$defs/L7"})";
    EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, root_dag, "7", true));

    const std::string obj_dag =
        R"({"$defs":{)" + defs +
        R"(},"type":"object","properties":{"v":{"$ref":"#/$defs/L7"}},"required":["v"],"additionalProperties":false})";
    EXPECT_TRUE(
        AcceptsWholeStringBytewise(min_cache, obj_dag, R"({"v":7})", true));

    const std::string arr_dag =
        R"({"$defs":{)" + defs +
        R"(},"type":"array","items":{"$ref":"#/$defs/L7"}})";
    EXPECT_TRUE(
        AcceptsWholeStringBytewise(min_cache, arr_dag, "[1,2,3]", true));

    // Nested $ref/anyOf DAG inside array items collapsing to 20 deduplicated
    // leaves across >128 expanded paths.
    std::string leaves;
    for (int i = 0; i < 20; ++i) {
      if (i) {
        leaves += ",";
      }
      leaves +=
          R"({"type":"string","minLength":)" + std::to_string(i + 1) + "}";
    }
    std::string w_refs;
    for (int i = 0; i < 16; ++i) {
      if (i) {
        w_refs += ",";
      }
      w_refs += R"({"$ref":"#/$defs/Base"})";
    }
    const std::string deep_arr =
        R"({"$defs":{"Base":{"anyOf":[)" + leaves + R"(]},"Mid":{"anyOf":[)" +
        w_refs + R"(]}},"type":"array","items":{"anyOf":[)" +
        R"({"$ref":"#/$defs/Mid"},{"$ref":"#/$defs/Mid"})" + R"(]}})";
    EXPECT_TRUE(
        AcceptsWholeStringBytewise(min_cache, deep_arr, R"(["hi"])", true));
  }

  // High surrogate \uD83D in JS_LEX_STRING_BODY must not collide with
  // identical (lex_mode, cp_count) memo slot lacking expect_low_surr.
  {
    ScopedVocabBuilder vb;
    vb.AddToken(0, "\"");
    vb.AddToken(1, "\\");
    vb.AddToken(2, "a");
    vb.AddToken(3, "u");
    vb.AddToken(4, "D83D");
    vb.AddToken(5, "DC00");
    vb.AddToken(6, "<eos>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
    auto vocab = vb.Build();
    ScopedBuilder tb;
    iree_tokenizer_builder_set_segmenter(tb.get(), CreateWhitespaceSegmenter());
    iree_tokenizer_builder_set_model(tb.get(),
                                     CreateBPEModelIgnoreMerges(vocab.get()));
    iree_tokenizer_builder_set_vocab(tb.get(), vocab.release());
    iree_tokenizer_decoder_t* decoder = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(
        iree_allocator_system(), &decoder));
    iree_tokenizer_builder_set_decoder(tb.get(), decoder);
    CacheOwner surr_cache(TokenizerPtr(BuildTokenizer(tb.get())));

    GrammarPtr g =
        CompileSchema(surr_cache, 7, 6, R"({"type":"string","maxLength":4})");
    // Step 1: advance `"a` (STRING_BODY, cp_count=1, expect_low_surr=0) and
    // warm memo slot.
    IREE_ASSERT_OK(
        loom_serve_text_grammar_advance_bytes(g.get(), IREE_SV("\"a"), false));
    const uint32_t* pre_surr = loom_serve_text_grammar_compute_mask(g.get());
    EXPECT_TRUE(MaskBit(pre_surr, 0));  // '"' allowed
    EXPECT_TRUE(MaskBit(pre_surr, 2));  // 'a' allowed

    // Step 2: advance `\uD83D` (still STRING_BODY with cp_count=1, now
    // expect_low_surr=1). Must NOT hit `"a`'s memo slot.
    IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
        g.get(), IREE_SV("\\uD83D"), false));
    const uint32_t* after_hi = loom_serve_text_grammar_compute_mask(g.get());
    EXPECT_FALSE(MaskBit(after_hi, 0));  // '"' must be blocked
    EXPECT_FALSE(MaskBit(after_hi, 2));  // 'a' must be blocked
    EXPECT_TRUE(MaskBit(after_hi, 1));   // '\' for \uDC00.. must be allowed
    const uint32_t* after_hi_warm =
        loom_serve_text_grammar_compute_mask(g.get());
    EXPECT_EQ(after_hi_warm[0], after_hi[0]);
  }

  // OpenAPI/Pydantic discriminator annotation keyword accepted & ignored.
  {
    const std::string disc = R"({
      "$defs": {
        "Cat": {"type": "object", "properties": {"kind": {"const": "cat"}, "meows": {"type": "integer"}}, "required": ["kind", "meows"], "additionalProperties": false},
        "Dog": {"type": "object", "properties": {"kind": {"const": "dog"}, "barks": {"type": "integer"}}, "required": ["kind", "barks"], "additionalProperties": false}
      },
      "oneOf": [{"$ref": "#/$defs/Cat"}, {"$ref": "#/$defs/Dog"}],
      "discriminator": {"propertyName": "kind", "mapping": {"cat": "#/$defs/Cat", "dog": "#/$defs/Dog"}}
    })";
    for (bool strict : {false, true}) {
      EXPECT_TRUE(AcceptsWholeStringBytewise(
          min_cache, disc, R"({"kind":"cat","meows":3})", strict));
      EXPECT_FALSE(AcceptsWholeStringBytewise(
          min_cache, disc, R"({"kind":"bird","meows":3})", strict));
    }
  }

  // Identical format & pattern DFAs deduplicated per compilation.
  {
    std::string props;
    for (int i = 0; i < 20; ++i) {
      if (i) {
        props += ",";
      }
      props += "\"t" + std::to_string(i) +
               R"(":{"type":"string","format":"date-time"})";
    }
    for (int i = 0; i < 4; ++i) {
      props += ",\"ip" + std::to_string(i) +
               R"(":{"type":"string","format":"ipv6"})";
    }
    const std::string many_fmt = R"({"type":"object","properties":{)" + props +
                                 R"(},"additionalProperties":false})";
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, many_fmt, R"({"t0":"2026-12-07T00:00:00Z","ip0":"::1"})",
        true));
    EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, many_fmt,
                                            R"({"t0":"not-a-date"})", true));
  }

  // Nested anyOf-in-anyOf with outer sibling properties, at 1 group and
  // across 16 allOf groups.
  {
    const std::string nested =
        R"({"type":"object","properties":{"a":{"type":"integer"}},"anyOf":[{"anyOf":[{"required":["a"]}]},{},{}],"additionalProperties":false})";
    EXPECT_TRUE(
        AcceptsWholeStringBytewise(min_cache, nested, R"({"a":1})", true));
    EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, nested, R"({})", true));

    std::string groups;
    for (int g = 0; g < 16; ++g) {
      if (g) {
        groups += ",";
      }
      if (g < 10) {
        groups += R"({"anyOf":[{"anyOf":[{"required":["a"]}]}]})";
      } else {
        groups += R"({"anyOf":[{"anyOf":[{"required":["a"]}]},{}]})";
      }
    }
    const std::string deep_allof =
        R"({"type":"object","properties":{"a":{"type":"integer"}},"allOf":[)" +
        groups + R"(],"additionalProperties":false})";
    EXPECT_TRUE(
        AcceptsWholeStringBytewise(min_cache, deep_allof, R"({"a":5})", true));
  }

  // Overflowing/fractional enum literals inside oneOf and invalid
  // array $ref indices free internal status probes without leaking.
  for (
      const char* bad_schema : {
          R"({"oneOf":[{"enum":[1e999]},{"type":"integer"}]})",
          R"({"oneOf":[{"enum":[1.5]},{"type":"number","minimum":1,"maximum":2}]})",
          R"({"prefixItems":[{"type":"integer"}],"items":{"$ref":"#/prefixItems/notanint"}})",
      }) {
    loom_serve_text_grammar_t* g = nullptr;
    bool cap = false;
    iree_status_t st = loom_serve_text_grammar_create_json_schema(
        min_cache.get(), 4, 3, iree_make_cstring_view(bad_schema), true,
        iree_allocator_system(), &cap, &g);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, st);
    EXPECT_EQ(g, nullptr);
  }
}

TEST(GrammarJsonSchemaTest, CompileFuelScratchBoundsAndCyclicComponentMemo) {
  CacheOwner min_cache = MakeMinimalCache();

  // Disjointness memo must not retain free_slot across recursion. Node IDs 4
  // (P1) and 152 (P2) collide with child pair (32, 35) at slot 3773.
  {
    std::string p1_branches;
    for (int i = 0; i < 28; ++i) {
      p1_branches += R"({"type":"integer"},)";
    }
    p1_branches += R"({"type":"boolean"})";
    std::string pad_items;
    for (int i = 0; i < 112; ++i) {
      if (i) {
        pad_items += ",";
      }
      pad_items += R"({"type":"null"})";
    }
    const std::string bad_oneof =
        R"({"$defs":{"BB":{"type":"string"},"P1":{"anyOf":[)" + p1_branches +
        R"(]},"P2":{"anyOf":[{"$ref":"#/$defs/BB"},{"type":"boolean"}]}},)" +
        R"("type":"object","properties":{"warm":{"oneOf":[)" +
        R"({"type":"object","properties":{"x":{"$ref":"#/$defs/P1"},"prep":{"$ref":"#/$defs/BB"},"pad":{"type":"array","prefixItems":[)" +
        pad_items +
        R"(],"items":false},"tag":{"const":1}},"required":["x","tag"],"additionalProperties":false},)" +
        R"({"type":"object","properties":{"x":{"$ref":"#/$defs/P2"},"tag":{"const":2}},"required":["x","tag"],"additionalProperties":false}]},)" +
        R"("victim":{"oneOf":[{"$ref":"#/$defs/P1"},{"$ref":"#/$defs/P2"}]}},)" +
        R"("required":["warm","victim"],"additionalProperties":false})";
    ASSERT_LT(bad_oneof.size(), 65536u);
    loom_serve_text_grammar_t* g = nullptr;
    bool cap = false;
    iree_status_t st = loom_serve_text_grammar_create_json_schema(
        min_cache.get(), 4, 3,
        iree_make_string_view(bad_oneof.data(), bad_oneof.size()), true,
        iree_allocator_system(), &cap, &g);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, st);
    if (g) {
      loom_serve_text_grammar_free(g);
    }
  }

  // Character classes exceeding 65,533 raw ranges must fail cleanly rather
  // than wrapping uint16_t raw_count.
  {
    std::string cls;
    cls.reserve(16385 * 3 + 16);
    for (int i = 0; i < 16385; ++i) {
      cls += "\\\\w";
    }
    const std::string pat_schema =
        R"({"type":"string","pattern":"^[)" + cls + R"(]+$"})";
    ASSERT_LT(pat_schema.size(), 65536u);
    loom_serve_text_grammar_t* g = nullptr;
    bool cap = false;
    iree_status_t st = loom_serve_text_grammar_create_json_schema(
        min_cache.get(), 4, 3,
        iree_make_string_view(pat_schema.data(), pat_schema.size()), true,
        iree_allocator_system(), &cap, &g);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, st);
    EXPECT_TRUE(cap);
    EXPECT_EQ(g, nullptr);
    if (g) {
      loom_serve_text_grammar_free(g);
    }
  }

  // 20-level two-way diamond allOf/$ref DAG with a 55 KiB sibling $defs
  // key before the targets must compile within scratch and work limits.
  {
    std::string defs =
        R"("x_big":{"description":")" + std::string(55000, 'a') +
        R"("},"L0":{"type":"object","properties":{"v":{"type":"integer"}},"required":["v"],"additionalProperties":false})";
    for (int lvl = 1; lvl <= 20; ++lvl) {
      const std::string prev = "L" + std::to_string(lvl - 1);
      defs += R"(,"L)" + std::to_string(lvl) +
              R"(":{"allOf":[{"$ref":"#/$defs/)" + prev +
              R"("},{"$ref":"#/$defs/)" + prev + R"("}]})";
    }
    const std::string dag_schema =
        R"({"$defs":{)" + defs + R"(},"$ref":"#/$defs/L20"})";
    ASSERT_LT(dag_schema.size(), 65536u);
    EXPECT_TRUE(
        AcceptsWholeStringBytewise(min_cache, dag_schema, R"({"v":7})", true));
    EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, dag_schema,
                                            R"({"v":"x"})", true));
  }

  // 64-branch discriminated cyclic anyOf referenced from 32 sibling
  // properties compiles rapidly via fanout/discrimination SCC memoization.
  {
    std::string node_branches;
    for (int i = 0; i < 64; ++i) {
      if (i) {
        node_branches += ",";
      }
      char buf[16];
      std::snprintf(buf, sizeof(buf), "%02d", i);
      node_branches +=
          R"({"type":"object","properties":{"kind":{"const":"k)" +
          std::string(buf) +
          R"("},"next":{"$ref":"#/$defs/Node"}},"required":["kind"],"additionalProperties":false})";
    }
    std::string props;
    for (int i = 0; i < 32; ++i) {
      if (i) {
        props += ",";
      }
      props += "\"p" + std::to_string(i) + R"(":{"$ref":"#/$defs/Node"})";
    }
    const std::string cyclic64 =
        R"({"$defs":{"Node":{"anyOf":[)" + node_branches +
        R"(]}},"type":"object","properties":{)" + props +
        R"(},"required":["p0"],"additionalProperties":false})";
    ASSERT_LT(cyclic64.size(), 65536u);
    EXPECT_TRUE(AcceptsWholeStringBytewise(
        min_cache, cyclic64, R"({"p0":{"kind":"k00","next":{"kind":"k63"}}})",
        true));
    EXPECT_FALSE(AcceptsWholeStringBytewise(min_cache, cyclic64,
                                            R"({"p0":{"kind":"k99"}})", true));
  }

  // Reusing enum_dfs_buf/enum_dfs_frames scratch across >300 (320)
  // enum-vs-string oneOf checks must not exhaust the 8 MiB scratch budget.
  {
    std::string props;
    for (int i = 0; i < 80; ++i) {
      if (i) {
        props += ",";
      }
      props += "\"p" + std::to_string(i) +
               R"(":{"oneOf":[{"enum":["aa","bb","cc","dd","ee"]},)" +
               R"({"type":"string","pattern":"^[f-j]+$"},)" +
               R"({"type":"string","pattern":"^[k-o]+$"},)" +
               R"({"type":"string","pattern":"^[p-t]+$"},)" +
               R"({"type":"string","pattern":"^[u-z]+$"}]})";
    }
    const std::string many_oneofs = R"({"type":"object","properties":{)" +
                                    props +
                                    R"(},"additionalProperties":false})";
    ASSERT_LT(many_oneofs.size(), 65536u);
    EXPECT_TRUE(AcceptsWholeStringBytewise(min_cache, many_oneofs,
                                           R"({"p0":"aa"})", true));
  }

  // Cumulative per-schema oneOf disjointness work budget (65,536)
  // across multiple oneOf properties triggers RESOURCE_EXHAUSTED even when each
  // property individually uses < 8,000 steps.
  {
    std::string enum_lits;
    for (int i = 0; i < 350; ++i) {
      if (i) {
        enum_lits += ",";
      }
      enum_lits += std::to_string(i);
    }
    std::string str_branches;
    for (int k = 1; k <= 20; ++k) {
      str_branches += R"(,{"type":"string","minLength":)" + std::to_string(k) +
                      R"(,"maxLength":)" + std::to_string(k) + "}";
    }
    std::string props;
    for (int r = 0; r < 11; ++r) {
      if (r) {
        props += ",";
      }
      props += "\"p" + std::to_string(r) + R"(":{"oneOf":[{"enum":[)" +
               enum_lits + "]}" + str_branches + "]}";
    }
    const std::string cum_oneof = R"({"type":"object","properties":{)" + props +
                                  R"(},"additionalProperties":false})";
    ASSERT_LT(cum_oneof.size(), 65536u);
    loom_serve_text_grammar_t* g = nullptr;
    bool cap = false;
    iree_status_t st = loom_serve_text_grammar_create_json_schema(
        min_cache.get(), 4, 3,
        iree_make_string_view(cum_oneof.data(), cum_oneof.size()), true,
        iree_allocator_system(), &cap, &g);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, st);
    EXPECT_TRUE(cap);
    EXPECT_EQ(g, nullptr);
    if (g) {
      loom_serve_text_grammar_free(g);
    }
  }

  // Cumulative per-schema compile fuel limit
  // (LOOM_JS_CAP_COMPILE_FUEL) rejects pathological schemas < 64 KiB cleanly
  // with RESOURCE_EXHAUSTED.
  {
    std::string defs;
    for (int i = 0; i < 2500; ++i) {
      defs += "\"x" + std::to_string(i) + "\":0,";
    }
    defs += R"("Target":{"type":"integer"})";
    std::string outer_props;
    for (int o = 0; o < 12; ++o) {
      if (o) {
        outer_props += ",";
      }
      std::string inner_props;
      for (int j = 0; j < 12; ++j) {
        if (j) {
          inner_props += ",";
        }
        inner_props +=
            "\"q" + std::to_string(j) + R"(":{"$ref":"#/$defs/Target"})";
      }
      outer_props += "\"p" + std::to_string(o) +
                     R"(":{"type":"object","properties":{)" + inner_props +
                     R"(},"additionalProperties":false})";
    }
    const std::string fuel_schema =
        R"({"$defs":{)" + defs + R"(},"type":"object","properties":{)" +
        outer_props + R"(},"additionalProperties":false})";
    ASSERT_LT(fuel_schema.size(), 65536u);
    loom_serve_text_grammar_t* g = nullptr;
    bool cap = false;
    iree_status_t st = loom_serve_text_grammar_create_json_schema(
        min_cache.get(), 4, 3,
        iree_make_string_view(fuel_schema.data(), fuel_schema.size()), true,
        iree_allocator_system(), &cap, &g);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, st);
    EXPECT_TRUE(cap);
    EXPECT_EQ(g, nullptr);
    if (g) {
      loom_serve_text_grammar_free(g);
    }
  }
}

}  // namespace
}  // namespace loom::serve::text
