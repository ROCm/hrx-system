// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/chat.h"

#include <initializer_list>
#include <string>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

TEST(ChatCheckpointTest, ControlsMustMatchThroughTheLiteralTail) {
  auto table = [](std::initializer_list<uint32_t> fields) {
    iree_vm_buffer_t* buffer = nullptr;
    IREE_CHECK_OK(iree_vm_buffer_create(fields.size() * 4, 4,
                                        iree_allocator_system(), &buffer));
    auto* data = static_cast<uint8_t*>(iree_vm_buffer_data(buffer));
    for (uint32_t field : fields) {
      iree_unaligned_store_le_u32(data, field);
      data += 4;
    }
    return buffer;
  };
  loom_serve_text_chat_completion_t saved = {
      .transcript = IREE_SV("a#b"),
      .input_controls = table({0, 1, 1}),
  };
  loom_serve_text_chat_t next = {};
  loom_serve_text_chat_initialize_storage(nullptr, 1, iree_allocator_system(),
                                          &next);
  IREE_ASSERT_OK(iree_string_builder_append_cstring(&next.prompt, "a#b#"));
  auto matches = [&](std::initializer_list<uint32_t> fields) {
    iree_vm_buffer_release(next.input_controls);
    next.input_controls = table(fields);
    return loom_serve_text_chat_completion_is_prefix(&saved, &next);
  };
  EXPECT_TRUE(matches({0, 1, 1, 1, 3, 1}));   // New control in the suffix.
  EXPECT_FALSE(matches({0, 3, 1}));           // Only the second # is syntax.
  EXPECT_FALSE(matches({1, 1, 1}));           // Different source tag.
  EXPECT_FALSE(matches({0, 1, 1, 1, 2, 2}));  // New range straddles the cut.
  EXPECT_FALSE(matches({}));                  // Now entirely literal.
  loom_serve_text_chat_deinitialize(&next);
  loom_serve_text_chat_completion_deinitialize(&saved);
}

class ChatResponseTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_string_builder_initialize(iree_allocator_system(), &output_);
    loom_serve_text_tool_calls_initialize(iree_allocator_system(), &calls_);
  }
  void TearDown() override {
    loom_serve_text_tool_calls_deinitialize(&calls_);
    iree_string_builder_deinitialize(&output_);
  }
  std::string Output() const {
    const auto view = iree_string_builder_view(&output_);
    return std::string(view.data, view.size);
  }

  // Wire metadata is borrowed only while each encoder runs.
  loom_serve_text_response_t response_ = {
      .model_name = IREE_SV("local-λ"),
      .request_id = 7,
      .created_unix_seconds = 12,
      .usage = {.input_tokens = 120, .cached_tokens = 100, .output_tokens = 4},
      .timings =
          {
              .queue_duration = 2000000,
              .prompt_duration = 10000000,
              .decode_duration = 3000000,
              .processed_input_tokens = 20,
              .timed_output_tokens = 3,
              .proposed_draft_tokens = 5,
              .accepted_draft_tokens = 3,
              .draft_counts_known = true,
          },
  };
  // Owned output from the production JSON/SSE encoder.
  iree_string_builder_t output_;
  // Validated generated records consumed directly by the production encoder.
  loom_serve_text_tool_calls_t calls_;
};

TEST_F(ChatResponseTest, CompleteTextIncludesUsageAndEscapesContent) {
  IREE_ASSERT_OK(loom_serve_text_chat_response(
      &response_, IREE_SV("a\n\"λ\""), iree_string_view_empty(), nullptr,
      IREE_SV("stop"), &output_));
  EXPECT_EQ(
      Output(),
      R"({"id":"loom-7","object":"chat.completion","created":12,"model":"local-λ","choices":[{"index":0,"message":{"role":"assistant","content":"a\n\"λ\""},"finish_reason":"stop","logprobs":null}],"usage":{"prompt_tokens":120,"completion_tokens":4,"total_tokens":124,"prompt_tokens_details":{"cached_tokens":100}},"timings":{"cache_n":100,"prompt_n":20,"prompt_ms":10,"prompt_per_second":2000,"predicted_n":4,"predicted_ms":3,"predicted_per_second":1000,"queue_ms":2,"draft_n":5,"draft_n_accepted":3}})");
}

TEST_F(ChatResponseTest, ToolOnlyMessageHasNullContent) {
  IREE_ASSERT_OK(loom_serve_text_tool_calls_append(&calls_, 7, IREE_SV("read"),
                                                   IREE_SV(R"({"path":"a"})")));
  IREE_ASSERT_OK(loom_serve_text_chat_response(
      &response_, iree_string_view_empty(), iree_string_view_empty(), &calls_,
      IREE_SV("tool_calls"), &output_));
  EXPECT_EQ(
      Output(),
      R"({"id":"loom-7","object":"chat.completion","created":12,"model":"local-λ","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_7_0","type":"function","function":{"name":"read","arguments":"{\"path\":\"a\"}"}}]},"finish_reason":"tool_calls","logprobs":null}],"usage":{"prompt_tokens":120,"completion_tokens":4,"total_tokens":124,"prompt_tokens_details":{"cached_tokens":100}},"timings":{"cache_n":100,"prompt_n":20,"prompt_ms":10,"prompt_per_second":2000,"predicted_n":4,"predicted_ms":3,"predicted_per_second":1000,"queue_ms":2,"draft_n":5,"draft_n_accepted":3}})");
}

TEST_F(ChatResponseTest, ReasoningIsSeparateFromAnswerAndToolFields) {
  IREE_ASSERT_OK(loom_serve_text_chat_response(
      &response_, IREE_SV("4"), IREE_SV("check \"λ\"\n"), nullptr,
      IREE_SV("stop"), &output_));
  EXPECT_NE(
      Output().find(R"("content":"4","reasoning_content":"check \"λ\"\n")"),
      std::string::npos);
}

TEST_F(ChatResponseTest, StreamingUsageIsNullUntilTheUsageOnlyChunk) {
  response_.flags = LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM |
                    LOOM_SERVE_TEXT_REQUEST_FLAG_INCLUDE_USAGE;
  IREE_ASSERT_OK(
      loom_serve_text_chat_event(&response_, IREE_SV(R"({"content":"a"})"),
                                 iree_string_view_empty(), &output_));
  IREE_ASSERT_OK(loom_serve_text_chat_event(&response_, IREE_SV("{}"),
                                            IREE_SV("length"), &output_));
  IREE_ASSERT_OK(loom_serve_text_chat_usage(&response_, &output_));
  EXPECT_EQ(
      Output(),
      "data: "
      R"({"id":"loom-7","object":"chat.completion.chunk","created":12,"model":"local-λ","choices":[{"index":0,"delta":{"content":"a"},"finish_reason":null,"logprobs":null}],"usage":null})"
      "\n\ndata: "
      R"({"id":"loom-7","object":"chat.completion.chunk","created":12,"model":"local-λ","choices":[{"index":0,"delta":{},"finish_reason":"length","logprobs":null}],"usage":null})"
      "\n\ndata: "
      R"({"id":"loom-7","object":"chat.completion.chunk","created":12,"model":"local-λ","choices":[],"usage":{"prompt_tokens":120,"completion_tokens":4,"total_tokens":124,"prompt_tokens_details":{"cached_tokens":100}},"timings":{"cache_n":100,"prompt_n":20,"prompt_ms":10,"prompt_per_second":2000,"predicted_n":4,"predicted_ms":3,"predicted_per_second":1000,"queue_ms":2,"draft_n":5,"draft_n_accepted":3}})"
      "\n\n");
}

TEST_F(ChatResponseTest, ZeroDurationsAreFiniteAndUnknownDraftsAreOmitted) {
  response_.timings = {
      .processed_input_tokens = 20,
      .proposed_draft_tokens = 9,
      .accepted_draft_tokens = 7,
      .draft_counts_known = false,
  };
  IREE_ASSERT_OK(loom_serve_text_chat_response(
      &response_, IREE_SV("a"), iree_string_view_empty(), nullptr,
      IREE_SV("stop"), &output_));
  EXPECT_NE(Output().find(R"("prompt_ms":0,"prompt_per_second":0)"),
            std::string::npos);
  EXPECT_NE(Output().find(
                R"("predicted_ms":0,"predicted_per_second":0,"queue_ms":0)"),
            std::string::npos);
  EXPECT_EQ(Output().find("draft_n"), std::string::npos);
}

TEST_F(ChatResponseTest, ZeroDraftCandidatesOmitBothDraftFields) {
  response_.timings.proposed_draft_tokens = 0;
  response_.timings.accepted_draft_tokens = 0;
  IREE_ASSERT_OK(loom_serve_text_chat_response(
      &response_, IREE_SV("a"), iree_string_view_empty(), nullptr,
      IREE_SV("stop"), &output_));
  EXPECT_EQ(Output().find("draft_n"), std::string::npos);
}

TEST_F(ChatResponseTest, StreamingWithoutUsageOmitsTheField) {
  response_.flags = LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM;
  IREE_ASSERT_OK(
      loom_serve_text_chat_event(&response_, IREE_SV(R"({"role":"assistant"})"),
                                 iree_string_view_empty(), &output_));
  EXPECT_EQ(
      Output(),
      "data: "
      R"({"id":"loom-7","object":"chat.completion.chunk","created":12,"model":"local-λ","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null,"logprobs":null}]})"
      "\n\n");
}

TEST_F(ChatResponseTest, UnixSecondsAreNotScaledOrNarrowed) {
  for (int64_t timestamp :
       {INT64_C(0), INT64_C(2147483648), INT64_C(4294967297)}) {
    SCOPED_TRACE(timestamp);
    response_.created_unix_seconds = timestamp;
    iree_string_builder_reset(&output_);
    IREE_ASSERT_OK(loom_serve_text_chat_event(&response_, IREE_SV("{}"),
                                              IREE_SV("stop"), &output_));
    EXPECT_EQ(
        Output(),
        "data: "
        R"({"id":"loom-7","object":"chat.completion.chunk","created":)" +
            std::to_string(timestamp) +
            R"(,"model":"local-λ","choices":[{"index":0,"delta":{},"finish_reason":"stop","logprobs":null}]})"
            "\n\n");
  }
}

}  // namespace
