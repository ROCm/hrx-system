// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/serve/service/endpoint.h"
#include "loom/serve/service/text/chat.h"

namespace {

class RawCompletionsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_TRUE(loom_serve_service_raw_completions());
    iree_string_builder_initialize(iree_allocator_system(), &output_);
  }
  void TearDown() override { iree_string_builder_deinitialize(&output_); }
  std::string Output() const {
    const auto view = iree_string_builder_view(&output_);
    return std::string(view.data, view.size);
  }
  loom_serve_text_chat_response_t response_ = {
      .model_name = IREE_SV("local-λ"),
      .request_id = 7,
      .created_unix_seconds = 12,
      .usage = {.input_tokens = 120,
                .cached_tokens = 100,
                .output_tokens = 4,
                .draft_proposed_tokens = UINT64_MAX,
                .draft_accepted_inputs = 2},
  };
  iree_string_builder_t output_;
};

TEST_F(RawCompletionsTest, RoutesTextAndCountingToMatchingProtocol) {
  EXPECT_STREQ(loom_serve_service_endpoint(LOOM_SERVICE_KIND_TEXT),
               "/v1/completions");
  EXPECT_STREQ(loom_serve_service_text_input_tokens_endpoint(),
               "/v1/completions/input_tokens");
  EXPECT_STREQ(loom_serve_service_endpoint(LOOM_SERVICE_KIND_IMAGE),
               "/v1/images/generations");
}

TEST_F(RawCompletionsTest, CompleteTextEscapesAndReportsActualUsage) {
  IREE_ASSERT_OK(loom_serve_text_chat_response(
      &response_, IREE_SV("a\n\"λ\""), iree_string_view_empty(), nullptr,
      IREE_SV("stop"), &output_));
  EXPECT_EQ(
      Output(),
      R"({"id":"loom-7","object":"text_completion","created":12,"model":"local-λ","choices":[{"index":0,"text":"a\n\"λ\"","finish_reason":"stop","logprobs":null}],"usage":{"prompt_tokens":120,"completion_tokens":4,"total_tokens":124,"prompt_tokens_details":{"cached_tokens":100},"completion_tokens_details":{"draft_proposed_tokens":null,"draft_accepted_inputs":2}}})");
}

TEST_F(RawCompletionsTest, StreamingUsesTextAndSeparateUsage) {
  response_.flags = LOOM_SERVE_TEXT_CHAT_FLAG_STREAM |
                    LOOM_SERVE_TEXT_CHAT_FLAG_INCLUDE_USAGE;
  response_.usage.draft_proposed_tokens = 6;
  IREE_ASSERT_OK(loom_serve_text_chat_event(
      &response_, IREE_SV("\"a\""), iree_string_view_empty(), &output_));
  IREE_ASSERT_OK(loom_serve_text_chat_event(&response_, IREE_SV("\"\""),
                                            IREE_SV("length"), &output_));
  IREE_ASSERT_OK(loom_serve_text_chat_usage(&response_, &output_));
  EXPECT_EQ(
      Output(),
      "data: "
      R"({"id":"loom-7","object":"text_completion","created":12,"model":"local-λ","choices":[{"index":0,"text":"a","finish_reason":null,"logprobs":null}],"usage":null})"
      "\n\ndata: "
      R"({"id":"loom-7","object":"text_completion","created":12,"model":"local-λ","choices":[{"index":0,"text":"","finish_reason":"length","logprobs":null}],"usage":null})"
      "\n\ndata: "
      R"({"id":"loom-7","object":"text_completion","created":12,"model":"local-λ","choices":[],"usage":{"prompt_tokens":120,"completion_tokens":4,"total_tokens":124,"prompt_tokens_details":{"cached_tokens":100},"completion_tokens_details":{"draft_proposed_tokens":6,"draft_accepted_inputs":2}}})"
      "\n\n");
}

TEST_F(RawCompletionsTest, EmptyTokenEventIsNotDropped) {
  response_.flags = LOOM_SERVE_TEXT_CHAT_FLAG_STREAM;
  IREE_ASSERT_OK(loom_serve_text_chat_event(
      &response_, IREE_SV("\"\""), iree_string_view_empty(), &output_));
  EXPECT_NE(Output().find(R"("text":"","finish_reason":null)"),
            std::string::npos);
  EXPECT_EQ(Output().find("\"usage\""), std::string::npos);
  EXPECT_EQ(Output().find("\"role\""), std::string::npos);
}

TEST_F(RawCompletionsTest, PreservesRawChannelMarkersAcrossOutputPhases) {
  for (uint32_t flags : {0u, uint32_t(LOOM_SERVE_TEXT_CHAT_FLAG_IGNORE_EOS)}) {
    SCOPED_TRACE(flags);
    loom_serve_text_chat_t chat = {};
    chat.flags = flags;
    iree_string_builder_initialize(iree_allocator_system(),
                                   &chat.output.content);
    loom_serve_text_chat_output_t output = {};
    IREE_ASSERT_OK(loom_serve_text_chat_output_next(
        &chat, IREE_SV("<think>a"), LOOM_SERVE_TEXT_CHAT_OUTPUT_STREAMING,
        iree_allocator_system(), &output));
    EXPECT_EQ(std::string(output.text.data, output.text.size), "<think>a");
    IREE_ASSERT_OK(
        loom_serve_text_chat_output_next(&chat, IREE_SV("<think>a</think>b"),
                                         LOOM_SERVE_TEXT_CHAT_OUTPUT_COMPLETE,
                                         iree_allocator_system(), &output));
    EXPECT_EQ(std::string(output.text.data, output.text.size), "</think>b");
    iree_string_builder_deinitialize(&chat.output.content);
  }
}

}  // namespace
