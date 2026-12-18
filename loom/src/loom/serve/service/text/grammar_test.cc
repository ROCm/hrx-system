// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/grammar.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/decoder/byte_fallback.h"
#include "iree/tokenizer/decoder/byte_level.h"
#include "iree/tokenizer/decoder/metaspace.h"
#include "iree/tokenizer/decoder/sequence.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "iree/tokenizer/normalizer/lowercase.h"
#include "iree/tokenizer/tokenizer.h"
#include "iree/tokenizer/tokenizer_test_util.h"
#include "iree/tokenizer/vocab/vocab.h"
#include "loom/runtime/program/vocab_mask_cache.h"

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

TEST(GrammarJsonObjectTest, UnsupportedTokenizerFailsClosed) {
  ScopedVocabBuilder vocab_builder;
  vocab_builder.AddToken(0, "{");
  vocab_builder.AddToken(1, "}");
  vocab_builder.AddToken(2, "<eos>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  auto vocab = vocab_builder.Build();

  ScopedBuilder builder;
  iree_tokenizer_builder_set_segmenter(builder.get(),
                                       CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(builder.get(),
                                   CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(builder.get(), vocab.release());
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), &decoder));
  iree_tokenizer_builder_set_decoder(builder.get(), decoder);
  iree_tokenizer_normalizer_t* transform = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_normalizer_lowercase_allocate(
      iree_allocator_system(), &transform));
  iree_tokenizer_builder_set_decode_transform(builder.get(), transform);

  CacheOwner cache(TokenizerPtr(BuildTokenizer(builder.get())));
  EXPECT_FALSE(loom_runtime_vocab_mask_cache_supports_constrained(cache.get()));

  loom_serve_text_grammar_t* grammar = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_grammar_create_json_object(
          cache.get(), 3, 2, iree_allocator_system(), &grammar));
  EXPECT_EQ(grammar, nullptr);
}

TEST(GrammarJsonObjectTest, ExhaustiveToyVocabPrefixSoundnessAndEos) {
  // Toy ByteLevel vocabulary mixing multi-byte tokens, boundary punctuation,
  // UTF-8 partial byte tokens, specials, controls, and an EOS token.
  ScopedVocabBuilder vocab_builder;
  vocab_builder.AddToken(0, "{");
  vocab_builder.AddToken(1, "}");
  vocab_builder.AddToken(2, "[");
  vocab_builder.AddToken(3, "]");
  vocab_builder.AddToken(4, "\"");
  vocab_builder.AddToken(5, ":");
  vocab_builder.AddToken(6, ",");
  vocab_builder.AddToken(7, "\xC4\xA0");  // " " (space via U+0120)
  vocab_builder.AddToken(8, "\xC4\x8A");  // "\n" (newline via U+010A)
  vocab_builder.AddToken(9, "key\":");    // mixed close + colon
  vocab_builder.AddToken(10, "val");      // safe ASCII
  vocab_builder.AddToken(11, "123");      // digits
  vocab_builder.AddToken(12, "-0");       // negative zero
  vocab_builder.AddToken(13, ".5e+1");    // fraction + exponent
  vocab_builder.AddToken(14, "true");     // literal
  vocab_builder.AddToken(15, "false");    // literal
  vocab_builder.AddToken(16, "null");     // literal
  vocab_builder.AddToken(17, "\\\"\\uD83D\\uDE00");  // escaped + surrogate pair
  vocab_builder.AddToken(18, "\\uD83D");   // unpaired high surrogate start
  vocab_builder.AddToken(19, "\xC3\x83");  // partial UTF-8 0xC3 (lead)
  vocab_builder.AddToken(20, "\xC2\xA9");  // partial UTF-8 0xA9 (U+00A9)
  vocab_builder.AddToken(21, "\xC3\x80");  // invalid overlong 0xC0
  vocab_builder.AddToken(22, "<eos>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  vocab_builder.AddToken(23, "<|pad|>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  // Tokens 19-21 exercise UTF-8 lead/continuation validation on ByteLevel
  // codepoints 0xA9 and 0xC0.
  const int32_t kEosToken = 22;
  const int32_t kModelVocabSize = 27;  // padded 24..26 beyond tokenizer 24!

  auto vocab = vocab_builder.Build();
  ScopedBuilder builder;
  iree_tokenizer_builder_set_segmenter(builder.get(),
                                       CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(builder.get(),
                                   CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(builder.get(), vocab.release());
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), &decoder));
  iree_tokenizer_builder_set_decoder(builder.get(), decoder);

  CacheOwner cache(TokenizerPtr(BuildTokenizer(builder.get())));
  ASSERT_TRUE(loom_runtime_vocab_mask_cache_supports_constrained(cache.get()));

  loom_serve_text_grammar_t* raw = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_create_json_object(
      cache.get(), kModelVocabSize, kEosToken, iree_allocator_system(), &raw));
  GrammarPtr grammar(raw);

  // Initial state: must open '{' (or leading space/'\n' per SPACE_RULE).
  const uint32_t* m0 = loom_serve_text_grammar_compute_mask(grammar.get());
  EXPECT_TRUE(MaskBit(m0, 0));   // '{'
  EXPECT_TRUE(MaskBit(m0, 7));   // ' '
  EXPECT_TRUE(MaskBit(m0, 8));   // '\n'
  EXPECT_FALSE(MaskBit(m0, 2));  // '[' forbidden at json_object root!
  EXPECT_FALSE(MaskBit(m0, 4));  // '"' forbidden at root
  EXPECT_FALSE(MaskBit(m0, kEosToken));
  EXPECT_FALSE(MaskBit(m0, 23));  // special
  EXPECT_FALSE(MaskBit(m0, 24));  // padded out-of-vocab
  EXPECT_FALSE(MaskBit(m0, 25));
  EXPECT_FALSE(MaskBit(m0, 26));

  // Walk '{' -> '"' -> 'key":' -> '"' -> '\xC3' (UTF-8 lead) -> '\xA9' (é) ->
  // '\"' -> '\\\"\\uD83D\\uDE00' -> '"' -> ',' -> '"' -> 'key":' -> '123' ->
  // '.5e+1' -> '}' -> expect EOS ONLY!
  IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(grammar.get(), 0));  // {
  const uint32_t* after_open =
      loom_serve_text_grammar_compute_mask(grammar.get());
  EXPECT_TRUE(MaskBit(after_open, 1));    // '}' empty object
  EXPECT_TRUE(MaskBit(after_open, 4));    // '"' key start
  EXPECT_FALSE(MaskBit(after_open, 11));  // '123' not valid key
  EXPECT_FALSE(MaskBit(after_open, kEosToken));

  IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(grammar.get(), 4));  // "
  const uint32_t* in_key = loom_serve_text_grammar_compute_mask(grammar.get());
  EXPECT_TRUE(MaskBit(in_key, 9));    // 'key":' closes key and ':'!
  EXPECT_TRUE(MaskBit(in_key, 10));   // 'val'
  EXPECT_FALSE(MaskBit(in_key, 21));  // overlong 0xC0 forbidden!
  EXPECT_FALSE(MaskBit(in_key, kEosToken));

  IREE_ASSERT_OK(
      loom_serve_text_grammar_advance_token(grammar.get(), 9));  // key":
  const uint32_t* val_start =
      loom_serve_text_grammar_compute_mask(grammar.get());
  EXPECT_TRUE(MaskBit(val_start, 2));    // '[' nested array
  EXPECT_TRUE(MaskBit(val_start, 4));    // '"' string value
  EXPECT_TRUE(MaskBit(val_start, 11));   // '123'
  EXPECT_TRUE(MaskBit(val_start, 12));   // '-0'
  EXPECT_TRUE(MaskBit(val_start, 14));   // 'true'
  EXPECT_FALSE(MaskBit(val_start, 1));   // '}' missing value!
  EXPECT_FALSE(MaskBit(val_start, 13));  // '.5e+1' leading dot forbidden!

  IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(grammar.get(), 4));  // "
  // Feed 0xC3 lead byte (token 19).
  IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(grammar.get(), 19));
  const uint32_t* expect_cont =
      loom_serve_text_grammar_compute_mask(grammar.get());
  EXPECT_FALSE(
      MaskBit(expect_cont, 4));  // '"' must NOT close incomplete UTF-8!
  EXPECT_FALSE(MaskBit(expect_cont, 10));  // 'val' non-byte token rejected!
  EXPECT_TRUE(MaskBit(expect_cont, 20));   // 0xA9 continuation permitted!
  EXPECT_FALSE(
      MaskBit(expect_cont, 19));  // 0xC3 lead rejected as continuation!
  EXPECT_FALSE(MaskBit(expect_cont, kEosToken));

  // Finish UTF-8 char 'é', append valid surrogate pair escape token 17, and
  // close string.
  IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(grammar.get(), 20));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(grammar.get(), 17));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(grammar.get(), 4));  // "

  // Add second member with number '-0.5e+1' -> ', ' '"' 'key":' '-0' '.5e+1'
  // '}'
  IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(grammar.get(), 6));  // ,
  const uint32_t* after_comma =
      loom_serve_text_grammar_compute_mask(grammar.get());
  EXPECT_FALSE(
      MaskBit(after_comma, 1));          // trailing comma '}' MUST be rejected!
  EXPECT_TRUE(MaskBit(after_comma, 4));  // '"' key

  IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(grammar.get(), 4));  // "
  IREE_ASSERT_OK(
      loom_serve_text_grammar_advance_token(grammar.get(), 9));  // key":
  IREE_ASSERT_OK(
      loom_serve_text_grammar_advance_token(grammar.get(), 12));  // -0
  const uint32_t* after_neg_zero =
      loom_serve_text_grammar_compute_mask(grammar.get());
  EXPECT_FALSE(MaskBit(after_neg_zero, 11));  // '-0123' leading zero rejected!
  EXPECT_TRUE(MaskBit(after_neg_zero, 13));   // '.5e+1' fraction+exp accepted!
  EXPECT_TRUE(MaskBit(after_neg_zero, 1));    // '}' closes object!

  IREE_ASSERT_OK(
      loom_serve_text_grammar_advance_token(grammar.get(), 13));  // .5e+1
  IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(grammar.get(), 1));  // }

  // Root done: ZERO trailing whitespace permitted, ONLY EOS!
  const uint32_t* root_done =
      loom_serve_text_grammar_compute_mask(grammar.get());
  EXPECT_TRUE(loom_serve_text_grammar_allows_eos(grammar.get()));
  for (int32_t id = 0; id < kModelVocabSize; ++id) {
    EXPECT_EQ(MaskBit(root_done, id), id == kEosToken) << "token id=" << id;
  }

  const std::vector<int32_t> generated = {0, 4, 9, 4, 19, 20, 17,
                                          4, 6, 4, 9, 12, 13, 1};
  IREE_ASSERT_OK_AND_ASSIGN(
      std::string decoded,
      Decode(cache.tokenizer(), generated,
             IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS));
  EXPECT_EQ(decoded, "{\"key\":\"é\\\"\\uD83D\\uDE00\",\"key\":-0.5e+1}");
}

TEST(GrammarJsonObjectTest,
     RejectsInvalidUtf8SurrogatesAndUnboundedConstructs) {
  ScopedVocabBuilder vocab_builder;
  vocab_builder.AddToken(0, "{");
  vocab_builder.AddToken(1, "}");
  vocab_builder.AddToken(2, "<eos>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  auto vocab = vocab_builder.Build();

  ScopedBuilder builder;
  iree_tokenizer_builder_set_segmenter(builder.get(),
                                       CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(builder.get(),
                                   CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(builder.get(), vocab.release());
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), &decoder));
  iree_tokenizer_builder_set_decoder(builder.get(), decoder);

  CacheOwner cache(TokenizerPtr(BuildTokenizer(builder.get())));
  loom_serve_text_grammar_t* raw = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_create_json_object(
      cache.get(), 3, 2, iree_allocator_system(), &raw));
  GrammarPtr g(raw);

  IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
      g.get(), IREE_SV("{\"k\":\""), false));
  // Raw UTF-8 rejections (RFC 3629): overlongs, surrogates, > U+10FFFF,
  // C0/C1/F5, unescaped controls.
  EXPECT_FALSE(loom_serve_text_grammar_accepts_bytes(
      g.get(), iree_make_string_view("\xE0\x9F\x80", 3), true));
  EXPECT_FALSE(loom_serve_text_grammar_accepts_bytes(
      g.get(), iree_make_string_view("\xED\xA0\x80", 3), true));
  EXPECT_FALSE(loom_serve_text_grammar_accepts_bytes(
      g.get(), iree_make_string_view("\xF0\x8F\x80\x80", 4), true));
  EXPECT_FALSE(loom_serve_text_grammar_accepts_bytes(
      g.get(), iree_make_string_view("\xF4\x90\x80\x80", 4), true));
  EXPECT_FALSE(loom_serve_text_grammar_accepts_bytes(
      g.get(), iree_make_string_view("\xC0\xAF", 2), true));
  EXPECT_FALSE(loom_serve_text_grammar_accepts_bytes(
      g.get(), iree_make_string_view("\x0A", 1), true));
  // RFC 8259 Section 7 allows unescaped DEL (0x7F) inside strings.
  EXPECT_TRUE(loom_serve_text_grammar_accepts_bytes(
      g.get(), iree_make_string_view("\x7F", 1), true));

  // Unpaired high or low \uXXXX surrogate escapes rejected.
  EXPECT_FALSE(loom_serve_text_grammar_accepts_bytes(
      g.get(), IREE_SV("\\uD800\""), false));
  EXPECT_FALSE(loom_serve_text_grammar_accepts_bytes(
      g.get(), IREE_SV("\\uD800\\u0041"), false));
  EXPECT_FALSE(loom_serve_text_grammar_accepts_bytes(
      g.get(), IREE_SV("\\uDC00"), false));
  // Valid non-BMP UTF-8 (😀 = F0 9F 98 80) and paired \uD83D\uDE00 accepted!
  EXPECT_TRUE(loom_serve_text_grammar_accepts_bytes(
      g.get(), iree_make_string_view("\xF0\x9F\x98\x80\"", 5), false));
  EXPECT_TRUE(loom_serve_text_grammar_accepts_bytes(
      g.get(), IREE_SV("\\uD83D\\uDE00\""), false));

  // SPACE_RULE stops double-space outside strings.
  IREE_ASSERT_OK(
      loom_serve_text_grammar_advance_bytes(g.get(), IREE_SV("\","), false));
  EXPECT_TRUE(
      loom_serve_text_grammar_accepts_bytes(g.get(), IREE_SV(" "), false));
  EXPECT_FALSE(
      loom_serve_text_grammar_accepts_bytes(g.get(), IREE_SV("  "), false));
  EXPECT_TRUE(loom_serve_text_grammar_accepts_bytes(
      g.get(), IREE_SV("\n\n  \t\"b\":"), false));
  EXPECT_FALSE(
      loom_serve_text_grammar_accepts_bytes(g.get(), IREE_SV("\n\n\n"), false));
}

TEST(GrammarJsonObjectTest, EnforcesMaxDepth64AndCleanClose) {
  ScopedVocabBuilder vocab_builder;
  vocab_builder.AddToken(0, "{");
  vocab_builder.AddToken(1, "}");
  vocab_builder.AddToken(2, "[");
  vocab_builder.AddToken(3, "]");
  vocab_builder.AddToken(4, "\"a\":");
  vocab_builder.AddToken(5, "1");
  vocab_builder.AddToken(6, "<eos>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  auto vocab = vocab_builder.Build();

  ScopedBuilder builder;
  iree_tokenizer_builder_set_segmenter(builder.get(),
                                       CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(builder.get(),
                                   CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(builder.get(), vocab.release());
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), &decoder));
  iree_tokenizer_builder_set_decoder(builder.get(), decoder);

  CacheOwner cache(TokenizerPtr(BuildTokenizer(builder.get())));
  loom_serve_text_grammar_t* raw = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_create_json_object(
      cache.get(), 7, 6, iree_allocator_system(), &raw));
  GrammarPtr g(raw);

  // Depth 1 ('{') + 63 nested ('"a":[') -> depth == 64!
  IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
      g.get(), IREE_SV("{\"a\":["), false));
  for (int d = 2; d < 64; ++d) {
    IREE_ASSERT_OK(
        loom_serve_text_grammar_advance_bytes(g.get(), IREE_SV("["), false));
  }
  const uint32_t* at_limit = loom_serve_text_grammar_compute_mask(g.get());
  EXPECT_FALSE(MaskBit(at_limit, 0));  // '{' blocked at depth 64
  EXPECT_FALSE(MaskBit(at_limit, 2));  // '[' blocked at depth 64
  EXPECT_TRUE(MaskBit(at_limit, 3));   // ']' allowed to close cleanly
  EXPECT_TRUE(MaskBit(at_limit, 5));   // '1' primitive allowed!

  for (int d = 2; d < 64; ++d) {
    IREE_ASSERT_OK(
        loom_serve_text_grammar_advance_bytes(g.get(), IREE_SV("]"), false));
  }
  IREE_ASSERT_OK(
      loom_serve_text_grammar_advance_bytes(g.get(), IREE_SV("]}"), false));
  EXPECT_TRUE(loom_serve_text_grammar_allows_eos(g.get()));
}

TEST(GrammarJsonObjectTest, MetaspacePositionZeroAndByteFallback) {
  ScopedVocabBuilder vocab_builder;
  vocab_builder.AddToken(0, "\xE2\x96\x81");   // "▁": "" at pos0, " " pos>0
  vocab_builder.AddToken(1, "\xE2\x96\x81{");  // "▁{": "{" at pos0, " {" pos>0
  vocab_builder.AddToken(2, "}");
  vocab_builder.AddToken(3, "\"a\":");
  vocab_builder.AddToken(4, "\"");
  vocab_builder.AddToken(5, "<0xE2>");
  vocab_builder.AddToken(6, "<0x82>");
  vocab_builder.AddToken(7, "<0xAC>");
  vocab_builder.AddToken(8, "<eos>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  auto vocab = vocab_builder.Build();

  ScopedBuilder builder;
  iree_tokenizer_builder_set_segmenter(builder.get(),
                                       CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(builder.get(),
                                   CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(builder.get(), vocab.release());

  iree_tokenizer_decoder_t* metaspace = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_metaspace_allocate(
      0x2581u, IREE_TOKENIZER_DECODER_METASPACE_PREPEND_ALWAYS,
      iree_allocator_system(), &metaspace));
  iree_tokenizer_decoder_t* bf = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_fallback_allocate(
      iree_allocator_system(), &bf));
  iree_tokenizer_decoder_t* children[] = {metaspace, bf};
  iree_tokenizer_decoder_t* seq = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_sequence_allocate(
      children, IREE_ARRAYSIZE(children), iree_allocator_system(), &seq));
  iree_tokenizer_builder_set_decoder(builder.get(), seq);

  CacheOwner cache(TokenizerPtr(BuildTokenizer(builder.get())));
  loom_serve_text_grammar_t* raw = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_create_json_object(
      cache.get(), 9, 8, iree_allocator_system(), &raw));
  GrammarPtr g(raw);

  // Pos 0: token 0 ("▁") has 0 decoded bytes and MUST be excluded!
  // Token 1 ("▁{") decodes to "{" at pos 0 and MUST be allowed!
  const uint32_t* pos0 = loom_serve_text_grammar_compute_mask(g.get());
  EXPECT_FALSE(MaskBit(pos0, 0));
  EXPECT_TRUE(MaskBit(pos0, 1));

  IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(g.get(), 1));  // "{"
  IREE_ASSERT_OK(
      loom_serve_text_grammar_advance_token(g.get(), 3));  // "\"a\":"
  IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(g.get(), 4));  // "\""
  // Cross-token 3-byte UTF-8 euro '€' via ByteFallback tokens 5, 6, 7.
  IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(g.get(), 5));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(g.get(), 6));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(g.get(), 7));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(g.get(), 4));  // "\""
  IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(g.get(), 2));  // "}"
  EXPECT_TRUE(loom_serve_text_grammar_allows_eos(g.get()));

  const std::vector<int32_t> tokens = {1, 3, 4, 5, 6, 7, 4, 2};
  IREE_ASSERT_OK_AND_ASSIGN(
      std::string decoded,
      Decode(cache.tokenizer(), tokens,
             IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS));
  EXPECT_EQ(decoded, "{\"a\":\"\xE2\x82\xAC\"}");
}

TEST(GrammarJsonObjectTest,
     StringCloseWithTrailingWhitespaceAllowedBeforeColon) {
  ScopedVocabBuilder vocab_builder;
  vocab_builder.AddToken(0, "{");
  vocab_builder.AddToken(1, "}");
  vocab_builder.AddToken(2, "\" ");
  vocab_builder.AddToken(3, ":\"");
  vocab_builder.AddToken(4, "key");
  vocab_builder.AddToken(5, "\"");
  vocab_builder.AddToken(6, ":\n  ");
  vocab_builder.AddToken(7, "1");
  vocab_builder.AddToken(8, "<eos>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  auto vocab = vocab_builder.Build();

  ScopedBuilder builder;
  iree_tokenizer_builder_set_segmenter(builder.get(),
                                       CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(builder.get(),
                                   CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(builder.get(), vocab.release());
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), &decoder));
  iree_tokenizer_builder_set_decoder(builder.get(), decoder);

  CacheOwner cache(TokenizerPtr(BuildTokenizer(builder.get())));
  loom_serve_text_grammar_t* raw = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_create_json_object(
      cache.get(), 9, 8, iree_allocator_system(), &raw));
  GrammarPtr g(raw);

  IREE_ASSERT_OK(
      loom_serve_text_grammar_advance_bytes(g.get(), IREE_SV("{\"key"), false));
  const uint32_t* key_mask = loom_serve_text_grammar_compute_mask(g.get());
  EXPECT_TRUE(MaskBit(key_mask, 2));  // "\" " must be permitted before ":"!
  IREE_ASSERT_OK(loom_serve_text_grammar_advance_token(g.get(), 2));
  IREE_ASSERT_OK(
      loom_serve_text_grammar_advance_bytes(g.get(), IREE_SV(":1}"), false));
  EXPECT_TRUE(loom_serve_text_grammar_allows_eos(g.get()));
}

TEST(GrammarJsonObjectTest, VocabMaskCache248kStaysUnderMemoryBudget) {
  constexpr int32_t kVocabSize = 248077;
  ScopedVocabBuilder vocab_builder;
  vocab_builder.AddToken(0, "<eos>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  const char* structural[] = {"{",  "}", "[", "]", ":", ",", "\"",
                              "\\", " ", "-", ".", "t", "f", "n"};
  for (int32_t i = 0; i < 14; ++i) {
    vocab_builder.AddToken(1 + i, structural[i]);
  }
  for (int32_t i = 15; i < kVocabSize; ++i) {
    char buf[16];
    snprintf(buf, sizeof(buf), "t%d", i);
    vocab_builder.AddToken(i, buf);
  }
  auto vocab = vocab_builder.Build();

  ScopedBuilder builder;
  iree_tokenizer_builder_set_segmenter(builder.get(),
                                       CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(builder.get(),
                                   CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(builder.get(), vocab.release());
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), &decoder));
  iree_tokenizer_builder_set_decoder(builder.get(), decoder);

  CacheOwner cache(TokenizerPtr(BuildTokenizer(builder.get())));
  ASSERT_TRUE(loom_runtime_vocab_mask_cache_supports_constrained(cache.get()));
  constexpr iree_host_size_t kMaxCacheBytes = (5u * 1024u * 1024u) / 2u;
  EXPECT_LT(loom_runtime_vocab_mask_cache_memory_bytes(cache.get()),
            kMaxCacheBytes);
}

TEST(GrammarJsonObjectTest, MemoEvictionOver16SlotsMatchesUncached) {
  ScopedVocabBuilder vocab_builder;
  vocab_builder.AddToken(0, "{");
  vocab_builder.AddToken(1, "}");
  vocab_builder.AddToken(2, "[");
  vocab_builder.AddToken(3, "]");
  vocab_builder.AddToken(4, ",");
  vocab_builder.AddToken(5, ":");
  vocab_builder.AddToken(6, "\"a\"");
  vocab_builder.AddToken(7, "1");
  vocab_builder.AddToken(8, "true");
  vocab_builder.AddToken(9, "null");
  vocab_builder.AddToken(10, " ");
  vocab_builder.AddToken(11, "<eos>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  auto vocab = vocab_builder.Build();

  ScopedBuilder builder;
  iree_tokenizer_builder_set_segmenter(builder.get(),
                                       CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(builder.get(),
                                   CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(builder.get(), vocab.release());
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), &decoder));
  iree_tokenizer_builder_set_decoder(builder.get(), decoder);

  CacheOwner cache(TokenizerPtr(BuildTokenizer(builder.get())));
  loom_serve_text_grammar_t* raw = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_create_json_object(
      cache.get(), 12, 11, iree_allocator_system(), &raw));
  GrammarPtr g(raw);

  // Visit > 24 distinct states across depth 1..40 so the 16-slot LRU ring
  // evicts older entries, then compare each mask against a fresh uncached
  // grammar stepped through the identical byte prefix.
  std::string prefix;
  for (int d = 0; d < 40; ++d) {
    const std::string chunk = (d % 2 == 0) ? "{\"a\":" : "[";
    prefix += chunk;
    IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
        g.get(), iree_make_string_view(chunk.data(), chunk.size()), false));
    const uint32_t* memo_mask = loom_serve_text_grammar_compute_mask(g.get());

    loom_serve_text_grammar_t* ref_raw = nullptr;
    IREE_ASSERT_OK(loom_serve_text_grammar_create_json_object(
        cache.get(), 12, 11, iree_allocator_system(), &ref_raw));
    GrammarPtr ref(ref_raw);
    IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
        ref.get(), iree_make_string_view(prefix.data(), prefix.size()), false));
    const uint32_t* ref_mask = loom_serve_text_grammar_compute_mask(ref.get());
    EXPECT_EQ(memo_mask[0], ref_mask[0]) << "mismatch opening depth " << d;
  }
  for (int d = 39; d >= 0; --d) {
    const std::string chunk = (d == 39) ? "1" : "";
    const std::string closer = (d % 2 == 0) ? "}" : "]";
    const std::string step = chunk + closer;
    prefix += step;
    IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
        g.get(), iree_make_string_view(step.data(), step.size()), false));
    const uint32_t* memo_mask = loom_serve_text_grammar_compute_mask(g.get());

    loom_serve_text_grammar_t* ref_raw = nullptr;
    IREE_ASSERT_OK(loom_serve_text_grammar_create_json_object(
        cache.get(), 12, 11, iree_allocator_system(), &ref_raw));
    GrammarPtr ref(ref_raw);
    IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
        ref.get(), iree_make_string_view(prefix.data(), prefix.size()), false));
    const uint32_t* ref_mask = loom_serve_text_grammar_compute_mask(ref.get());
    EXPECT_EQ(memo_mask[0], ref_mask[0]) << "mismatch closing depth " << d;
  }
  EXPECT_TRUE(loom_serve_text_grammar_allows_eos(g.get()));
}

TEST(GrammarJsonObjectTest, DigitsCap32AndNormalizedMemoExactness) {
  ScopedVocabBuilder vocab_builder;
  vocab_builder.AddToken(0, "{");
  vocab_builder.AddToken(1, "}");
  vocab_builder.AddToken(2, "\"id\":");
  vocab_builder.AddToken(3, "1");
  vocab_builder.AddToken(4, "0");
  vocab_builder.AddToken(5, "9");
  vocab_builder.AddToken(6, "123456");
  vocab_builder.AddToken(7, "\n");
  vocab_builder.AddToken(8, " ");
  vocab_builder.AddToken(9, "    ");
  vocab_builder.AddToken(10, "\t");
  vocab_builder.AddToken(11, "<eos>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  auto vocab = vocab_builder.Build();

  ScopedBuilder builder;
  iree_tokenizer_builder_set_segmenter(builder.get(),
                                       CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(builder.get(),
                                   CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(builder.get(), vocab.release());
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), &decoder));
  iree_tokenizer_builder_set_decoder(builder.get(), decoder);

  CacheOwner cache(TokenizerPtr(BuildTokenizer(builder.get())));
  loom_serve_text_grammar_t* raw = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_create_json_object(
      cache.get(), 12, 11, iree_allocator_system(), &raw));
  GrammarPtr g(raw);

  // 20-digit integer (like Snowflake IDs) must remain legal, and digits must
  // be bounded at 32.
  const std::string digits20 = "12345678901234567890";
  IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
      g.get(), IREE_SV("{\"id\":"), false));
  EXPECT_TRUE(loom_serve_text_grammar_accepts_bytes(
      g.get(), iree_make_string_view(digits20.data(), digits20.size()), false));
  IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
      g.get(), iree_make_string_view(digits20.data(), digits20.size()), false));
  // At 20 digits, single digit '1' and 6-digit '123456' are both valid
  // (26<=32).
  const uint32_t* m20 = loom_serve_text_grammar_compute_mask(g.get());
  EXPECT_TRUE(MaskBit(m20, 3));
  EXPECT_TRUE(MaskBit(m20, 6));

  // Advance to 30 digits: '1' is allowed, '123456' (30+6 > 32) is blocked!
  IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
      g.get(), IREE_SV("1234567890"), false));
  const uint32_t* m30 = loom_serve_text_grammar_compute_mask(g.get());
  EXPECT_TRUE(MaskBit(m30, 3));
  EXPECT_FALSE(MaskBit(m30, 6));
  EXPECT_TRUE(MaskBit(m30, 1));  // '}' still allowed!
  // Compare against a fresh uncached grammar after advancing through the memo.
  IREE_ASSERT_OK(
      loom_serve_text_grammar_advance_bytes(g.get(), IREE_SV("12"), false));
  const uint32_t* m32 = loom_serve_text_grammar_compute_mask(g.get());
  EXPECT_FALSE(MaskBit(m32, 3));
  EXPECT_TRUE(MaskBit(m32, 1));

  loom_serve_text_grammar_t* ref_raw = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_create_json_object(
      cache.get(), 12, 11, iree_allocator_system(), &ref_raw));
  GrammarPtr ref(ref_raw);
  const std::string full = "{\"id\":" + digits20 + "123456789012";
  IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
      ref.get(), iree_make_string_view(full.data(), full.size()), false));
  const uint32_t* ref_m32 = loom_serve_text_grammar_compute_mask(ref.get());
  EXPECT_EQ(m32[0], ref_m32[0]);
}

TEST(GrammarJsonObjectTest,
     DifferentialWhitespaceSubBucketsAndFastPathMatchBruteForce) {
  ScopedVocabBuilder vocab_builder;
  const std::vector<std::string> tokens = {
      "{",
      "}",
      "[",
      "]",
      ":",
      ",",
      "\"",
      "true",
      "false",
      "null",
      "0",
      "123",
      "-4",
      " ",
      "  ",
      "    ",
      "\t",
      "\n",
      "\n\n",
      "\n ",
      "\n\n  ",
      "\r",
      " {",
      " }",
      "  {",
      "\t\"",
      " \"k\"",
      " \"v\":",
      " true",
      " false",
      " null",
      " 123",
      "   \tfoo",
      "\n  true",
      " \"hi\"",
      " \r\n",
      "\":",
      "\":\"",
      "\" ,",
      "\"},",
      "\"abc",
      "\\",
      "\\n",
      "\\u0041",
      "\\uD83D",
      "\\uDE00",
      "\x7F",
      "\xC3\x83",
      "\xC3\xA2\xC4\xA2",
      std::string(25, ' '),
      "key\": 1",
      "foo\\\"",
  };
  for (int32_t i = 0; i < static_cast<int32_t>(tokens.size()); ++i) {
    vocab_builder.AddToken(i, tokens[i].c_str());
  }
  const int32_t eos_id = static_cast<int32_t>(tokens.size());
  vocab_builder.AddToken(eos_id, "<eos>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  const int32_t vocab_size = eos_id + 1;
  auto vocab = vocab_builder.Build();

  ScopedBuilder builder;
  iree_tokenizer_builder_set_segmenter(builder.get(),
                                       CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(builder.get(),
                                   CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(builder.get(), vocab.release());
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), &decoder));
  iree_tokenizer_builder_set_decoder(builder.get(), decoder);

  CacheOwner cache(TokenizerPtr(BuildTokenizer(builder.get())));
  ASSERT_TRUE(loom_runtime_vocab_mask_cache_supports_constrained(cache.get()));

  const std::vector<std::string> prefixes = {
      "{",
      "{\n",
      "{\n  ",
      "{\"a",
      "{\"a\\uD83D",
      "{\"k\"",
      "{\"k\":",
      "{\"k\": ",
      "{\"k\":\n",
      "{\"k\":1",
      "{\"k\":\"v",
      "{\"k\":\"",
      "{\"k\":\"\",",
      "{\"k\":[\n" + std::string(19, ' '),
      "{\"k\":[\n" + std::string(20, ' '),
      "{}",
  };

  for (const std::string& prefix : prefixes) {
    SCOPED_TRACE(prefix);
    loom_serve_text_grammar_t* raw = nullptr;
    IREE_ASSERT_OK(loom_serve_text_grammar_create_json_object(
        cache.get(), vocab_size, eos_id, iree_allocator_system(), &raw));
    GrammarPtr g(raw);
    IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
        g.get(), iree_make_string_view(prefix.data(), prefix.size()), false));
    const uint32_t* mask = loom_serve_text_grammar_compute_mask(g.get());
    const auto* c = cache.get();
    for (int32_t id = 0; id < eos_id; ++id) {
      const bool is_byte = loom_runtime_vocab_mask_cache_is_byte_token(c, id);
      const uint32_t begin = c->offsets[id];
      const uint32_t end = c->offsets[id + 1];
      const iree_string_view_t decoded = iree_make_string_view(
          reinterpret_cast<const char*>(c->data + begin), end - begin);
      const bool expected =
          decoded.size > 0 &&
          loom_serve_text_grammar_accepts_bytes(g.get(), decoded, is_byte);
      EXPECT_EQ(MaskBit(mask, id), expected)
          << "token=" << id << " (" << tokens[id] << ")";
    }
    EXPECT_EQ(MaskBit(mask, eos_id),
              loom_serve_text_grammar_allows_eos(g.get()));
  }
}

TEST(GrammarJsonObjectTest,
     StatefulMemoWithMultiByteIndentAndDigitTokensMatchesColdPrefix) {
  ScopedVocabBuilder vocab_builder;
  const std::vector<std::string> tokens = {
      "{",  "}",   "[",     "]",        ":",   ",",    "\"",       "\"k\"",
      " ",  "  ",  "    ",  "\t\t",     "\n",  "\n  ", "\n\n    ", "0",
      "12", "345", "67890", "12345678", ".25", "e+10",
  };
  for (int32_t i = 0; i < static_cast<int32_t>(tokens.size()); ++i) {
    vocab_builder.AddToken(i, tokens[i].c_str());
  }
  const int32_t eos_id = static_cast<int32_t>(tokens.size());
  vocab_builder.AddToken(eos_id, "<eos>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  const int32_t vocab_size = eos_id + 1;
  auto vocab = vocab_builder.Build();

  ScopedBuilder builder;
  iree_tokenizer_builder_set_segmenter(builder.get(),
                                       CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(builder.get(),
                                   CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(builder.get(), vocab.release());
  iree_tokenizer_decoder_t* decoder = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), &decoder));
  iree_tokenizer_builder_set_decoder(builder.get(), decoder);

  CacheOwner cache(TokenizerPtr(BuildTokenizer(builder.get())));
  ASSERT_TRUE(loom_runtime_vocab_mask_cache_supports_constrained(cache.get()));

  loom_serve_text_grammar_t* raw = nullptr;
  IREE_ASSERT_OK(loom_serve_text_grammar_create_json_object(
      cache.get(), vocab_size, eos_id, iree_allocator_system(), &raw));
  GrammarPtr g(raw);

  // Multi-byte indent counts 0..20 and multi-digit counts 1..32 on one
  // stateful grammar instance must match fresh cold grammars at every step.
  const std::vector<std::string> chunks = {
      "{",     "\n  ", "    ",     "    ",     "    ",  "\t\t",
      "    ",  // reaches indent 20 ("\n" + 2 + 4 + 4 + 4 + 2 + 4 = 20)
      "\"k\"", ":",    "\n\n    ", "    ",     "    ",  "    ",
      "  ",  // second WS_INDENT sequence at 18 spaces
      "12",    "345",  "67890",    "12345678", "67890", "67890", "345",
      "0",  // reaches 32 total digits across multi-digit tokens
      ".25",   "e+10", "}",
  };

  std::string prefix;
  for (size_t idx = 0; idx < chunks.size(); ++idx) {
    const std::string& step = chunks[idx];
    SCOPED_TRACE(prefix + " + " + step);
    prefix += step;
    IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
        g.get(), iree_make_string_view(step.data(), step.size()), false));
    const uint32_t* memo_mask = loom_serve_text_grammar_compute_mask(g.get());

    loom_serve_text_grammar_t* cold_raw = nullptr;
    IREE_ASSERT_OK(loom_serve_text_grammar_create_json_object(
        cache.get(), vocab_size, eos_id, iree_allocator_system(), &cold_raw));
    GrammarPtr cold(cold_raw);
    IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
        cold.get(), iree_make_string_view(prefix.data(), prefix.size()),
        false));
    const uint32_t* cold_mask =
        loom_serve_text_grammar_compute_mask(cold.get());
    EXPECT_EQ(memo_mask[0], cold_mask[0]) << "step " << idx;
  }
  EXPECT_TRUE(loom_serve_text_grammar_allows_eos(g.get()));
}

TEST(GrammarJsonObjectTest, RealTokenizerDifferentialFastPathWhenConfigured) {
  const char* tok_path = std::getenv("LOOM_TEST_TOKENIZER_JSON");
  if (!tok_path || !tok_path[0]) {
    GTEST_SKIP() << "LOOM_TEST_TOKENIZER_JSON not set";
  }
  std::ifstream ifs(tok_path, std::ios::binary);
  ASSERT_TRUE(ifs.good()) << tok_path;
  std::ostringstream oss;
  oss << ifs.rdbuf();
  const std::string json = oss.str();
  iree_tokenizer_t* tok_raw = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
      iree_make_string_view(json.data(), json.size()), iree_allocator_system(),
      &tok_raw));
  CacheOwner cache{TokenizerPtr(tok_raw)};
  ASSERT_TRUE(loom_runtime_vocab_mask_cache_supports_constrained(cache.get()));

  const iree_tokenizer_vocab_t* vocab = iree_tokenizer_vocab(tok_raw);
  const int32_t vocab_size =
      static_cast<int32_t>(iree_tokenizer_vocab_capacity(vocab));
  int32_t eos_id = vocab_size - 1;
  for (const char* name : {"<|im_end|>", "<|endoftext|>", "</s>", "<eos>"}) {
    const int32_t id =
        iree_tokenizer_vocab_lookup(vocab, iree_make_cstring_view(name));
    if (id >= 0 && id < vocab_size) {
      eos_id = id;
      break;
    }
  }

  const std::vector<std::string> prefixes = {"{",
                                             "{\"a",
                                             "{\"a\":",
                                             "{\"a\":\"hi",
                                             "{\"a\":\"\\uD83D",
                                             "{\"a\":[\n  ",
                                             "{\"a\":123",
                                             "{}"};
  const auto* c = cache.get();
  for (const std::string& prefix : prefixes) {
    SCOPED_TRACE(prefix);
    loom_serve_text_grammar_t* raw = nullptr;
    IREE_ASSERT_OK(loom_serve_text_grammar_create_json_object(
        c, vocab_size, eos_id, iree_allocator_system(), &raw));
    GrammarPtr g(raw);
    IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
        g.get(), iree_make_string_view(prefix.data(), prefix.size()), false));
    const uint32_t* mask = loom_serve_text_grammar_compute_mask(g.get());
    for (int32_t id = 0; id < vocab_size; ++id) {
      if (id == eos_id) {
        EXPECT_EQ(MaskBit(mask, id),
                  loom_serve_text_grammar_allows_eos(g.get()));
        continue;
      }
      if (c->excluded_bitmap[id >> 5] & (1u << (id & 31))) {
        EXPECT_FALSE(MaskBit(mask, id));
        continue;
      }
      const bool is_byte = loom_runtime_vocab_mask_cache_is_byte_token(c, id);
      const uint32_t begin = c->offsets[id];
      const uint32_t end = c->offsets[id + 1];
      const iree_string_view_t decoded = iree_make_string_view(
          reinterpret_cast<const char*>(c->data + begin), end - begin);
      const bool expected =
          decoded.size > 0 &&
          loom_serve_text_grammar_accepts_bytes(g.get(), decoded, is_byte);
      ASSERT_EQ(MaskBit(mask, id), expected)
          << "vocab id=" << id << " prefix=" << prefix;
    }
  }

  // Also verify 64-way json_schema DFA string unions (both pure-DFA suffix
  // union and mixed pattern + date-time + bounded-string union, cold and warm)
  // across the full 248k tokenizer against accepts_bytes.
  auto make_suffix_schema64 = []() {
    std::string branches;
    for (int i = 0; i < 64; ++i) {
      if (i) {
        branches += ",";
      }
      char buf[16];
      std::snprintf(buf, sizeof(buf), "%02d", i);
      branches +=
          R"({"type":"string","pattern":".*-s)" + std::string(buf) + R"($"})";
    }
    return R"({"type":"object","properties":{"v":{"anyOf":[)" + branches +
           R"(]}},"required":["v"],"additionalProperties":false})";
  };
  auto make_mixed_schema64 = []() {
    std::string branches =
        R"({"type":"string","format":"date-time"},{"type":"string","minLength":2,"maxLength":6})";
    for (int i = 0; i < 62; ++i) {
      char buf[16];
      std::snprintf(buf, sizeof(buf), "%02d", i);
      branches += R"(,{"type":"string","pattern":"^[a-z])" + std::string(buf) +
                  R"(-[a-z0-9]{1,8}$"})";
    }
    return R"({"type":"object","properties":{"v":{"anyOf":[)" + branches +
           R"(]}},"required":["v"],"additionalProperties":false})";
  };
  struct SchemaDiffCase {
    std::string name;
    std::string schema;
    std::vector<std::string> prefixes;
  };
  const std::vector<SchemaDiffCase> schema_cases = {
      {"suffix64",
       make_suffix_schema64(),
       {R"({"v":"hello )", R"({"v":"ok-s07)"}},
      {"mixed64", make_mixed_schema64(), {R"({"v":")", R"({"v":"a12-)"}},
  };
  const size_t mask_words = (static_cast<size_t>(vocab_size) + 31u) / 32u;
  for (const auto& sc : schema_cases) {
    for (const std::string& prefix : sc.prefixes) {
      SCOPED_TRACE(sc.name + " @ " + prefix);
      loom_serve_text_grammar_t* raw = nullptr;
      bool cap_exceeded = false;
      IREE_ASSERT_OK(loom_serve_text_grammar_create_json_schema(
          c, vocab_size, eos_id,
          iree_make_string_view(sc.schema.data(), sc.schema.size()), true,
          iree_allocator_system(), &cap_exceeded, &raw));
      ASSERT_FALSE(cap_exceeded);
      GrammarPtr g(raw);
      IREE_ASSERT_OK(loom_serve_text_grammar_advance_bytes(
          g.get(), iree_make_string_view(prefix.data(), prefix.size()), false));
      const uint32_t* cold_ptr = loom_serve_text_grammar_compute_mask(g.get());
      std::vector<uint32_t> cold_mask(cold_ptr, cold_ptr + mask_words);
      const uint32_t* warm_ptr = loom_serve_text_grammar_compute_mask(g.get());
      for (size_t w = 0; w < mask_words; ++w) {
        ASSERT_EQ(cold_mask[w], warm_ptr[w]) << "word=" << w;
      }
      for (int32_t id = 0; id < vocab_size; ++id) {
        if (id == eos_id) {
          EXPECT_EQ(MaskBit(cold_mask.data(), id),
                    loom_serve_text_grammar_allows_eos(g.get()));
          continue;
        }
        if (c->excluded_bitmap[id >> 5] & (1u << (id & 31))) {
          EXPECT_FALSE(MaskBit(cold_mask.data(), id));
          continue;
        }
        const bool is_byte = loom_runtime_vocab_mask_cache_is_byte_token(c, id);
        const uint32_t begin = c->offsets[id];
        const uint32_t end = c->offsets[id + 1];
        const iree_string_view_t decoded = iree_make_string_view(
            reinterpret_cast<const char*>(c->data + begin), end - begin);
        const bool expected =
            decoded.size > 0 &&
            loom_serve_text_grammar_accepts_bytes(g.get(), decoded, is_byte);
        ASSERT_EQ(MaskBit(cold_mask.data(), id), expected)
            << "vocab id=" << id << " case=" << sc.name << " prefix=" << prefix;
      }
    }
  }
}

}  // namespace
}  // namespace loom::serve::text
