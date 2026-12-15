// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/nonspecial_tokens.h"

#include <string>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"

namespace {

// Ids 0-2 are ordinary text, 3 and 4 are special markers, 5 is the terminal.
constexpr char kTokenizerJson[] =
    R"({"added_tokens":[
          {"id":3,"content":"<|marker|>","special":true,"single_word":false,
           "lstrip":false,"rstrip":false,"normalized":false},
          {"id":4,"content":"<|other|>","special":true,"single_word":false,
           "lstrip":false,"rstrip":false,"normalized":false},
          {"id":5,"content":"<|end|>","special":true,"single_word":false,
           "lstrip":false,"rstrip":false,"normalized":false}],
        "decoder":{"type":"ByteFallback"},
        "model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"<|marker|>":3,
                                       "<|other|>":4,"<|end|>":5},
                 "merges":[]}})";

class NonspecialTokensTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
        iree_make_cstring_view(kTokenizerJson), iree_allocator_system(),
        &tokenizer_));
  }

  void TearDown() override {
    loom_serve_text_nonspecial_tokens_deinitialize(&tokens_);
    iree_tokenizer_free(tokenizer_);
  }

  iree_status_t Resolve(const char* names) {
    loom_serve_text_nonspecial_tokens_deinitialize(&tokens_);
    return loom_serve_text_nonspecial_tokens_resolve(
        tokenizer_, iree_make_cstring_view(names), iree_allocator_system(),
        &tokens_);
  }

  // Decodes as the text session does: hidden tokens never reach the decoder.
  std::string Decode(const std::vector<int32_t>& ids) {
    std::vector<int32_t> visible;
    for (const int32_t id : ids) {
      if (!loom_serve_text_nonspecial_tokens_hides(&tokens_, id)) {
        visible.push_back(id);
      }
    }
    char text[64];
    iree_host_size_t length = 0;
    IREE_EXPECT_OK(iree_tokenizer_decode(
        tokenizer_,
        iree_tokenizer_make_token_id_list(visible.data(), visible.size()),
        IREE_TOKENIZER_DECODE_FLAG_NONE,
        iree_make_mutable_string_view(text, sizeof(text)),
        iree_allocator_system(), &length));
    return std::string(text, length);
  }

  iree_tokenizer_t* tokenizer_ = nullptr;
  loom_serve_text_nonspecial_tokens_t tokens_ = {};
};

TEST_F(NonspecialTokensTest, SpecialTokensAreHiddenByDefault) {
  for (const char* names : {"", "[]"}) {
    IREE_ASSERT_OK(Resolve(names));
    EXPECT_EQ(tokens_.count, 0u);
    EXPECT_FALSE(loom_serve_text_nonspecial_tokens_hides(&tokens_, 0));
    EXPECT_TRUE(loom_serve_text_nonspecial_tokens_hides(&tokens_, 3));
    EXPECT_TRUE(loom_serve_text_nonspecial_tokens_hides(&tokens_, 4));
    EXPECT_TRUE(loom_serve_text_nonspecial_tokens_hides(&tokens_, 5));
    EXPECT_EQ(Decode({0, 3, 1, 5}), "ab");
  }
}

TEST_F(NonspecialTokensTest, ListedSpecialTokenIsDecoded) {
  IREE_ASSERT_OK(Resolve(R"(["<|marker|>"])"));
  EXPECT_FALSE(loom_serve_text_nonspecial_tokens_hides(&tokens_, 3));
  EXPECT_EQ(Decode({0, 3, 1}), "a<|marker|>b");
}

TEST_F(NonspecialTokensTest, UnlistedSpecialTokensStayHidden) {
  IREE_ASSERT_OK(Resolve(R"(["<|marker|>"])"));
  EXPECT_TRUE(loom_serve_text_nonspecial_tokens_hides(&tokens_, 4));
  EXPECT_TRUE(loom_serve_text_nonspecial_tokens_hides(&tokens_, 5));
  EXPECT_EQ(Decode({3, 4, 2, 5}), "<|marker|>c");
}

TEST_F(NonspecialTokensTest, EscapedNameResolves) {
  IREE_ASSERT_OK(Resolve(R"(["\u003c|marker|\u003e"])"));
  EXPECT_FALSE(loom_serve_text_nonspecial_tokens_hides(&tokens_, 3));
}

TEST_F(NonspecialTokensTest, MultipleNamesResolve) {
  IREE_ASSERT_OK(Resolve(R"(["<|marker|>", "<|other|>"])"));
  EXPECT_EQ(tokens_.count, 2u);
  EXPECT_FALSE(loom_serve_text_nonspecial_tokens_hides(&tokens_, 3));
  EXPECT_FALSE(loom_serve_text_nonspecial_tokens_hides(&tokens_, 4));
}

TEST_F(NonspecialTokensTest, OutOfRangeTokensAreNotHidden) {
  IREE_ASSERT_OK(Resolve(""));
  EXPECT_FALSE(loom_serve_text_nonspecial_tokens_hides(&tokens_, -1));
  EXPECT_FALSE(loom_serve_text_nonspecial_tokens_hides(&tokens_, 1000));
}

TEST_F(NonspecialTokensTest, UnknownTokenIsRejectedByName) {
  const iree::Status status =
      iree::Status(Resolve(R"(["<|marker|>","<|missing|>"])"));
  EXPECT_EQ(status.code(), iree::StatusCode::kNotFound);
  EXPECT_NE(status.ToString().find("<|missing|>"), std::string::npos);
  EXPECT_EQ(tokens_.ids, nullptr);
}

TEST_F(NonspecialTokensTest, NonStringElementIsRejected) {
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Resolve("[3]"));
  EXPECT_EQ(tokens_.ids, nullptr);
}

}  // namespace
