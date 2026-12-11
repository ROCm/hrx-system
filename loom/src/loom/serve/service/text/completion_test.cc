// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/completion.h"

#include <string>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

class CompletionResponseTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_string_builder_initialize(iree_allocator_system(), &output_);
  }

  void TearDown() override { iree_string_builder_deinitialize(&output_); }

  std::string Output() const {
    const iree_string_view_t value = iree_string_builder_view(&output_);
    return std::string(value.data, value.size);
  }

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
  iree_string_builder_t output_;
};

TEST_F(CompletionResponseTest, CompleteTextIncludesUsageAndTimings) {
  IREE_ASSERT_OK(loom_serve_text_completion_response(
      &response_, IREE_SV("a\n\"λ\""), IREE_SV("length"), &output_));
  EXPECT_EQ(
      Output(),
      R"({"id":"loom-7","object":"text_completion","created":12,"model":"local-λ","choices":[{"index":0,"text":"a\n\"λ\"","finish_reason":"length","logprobs":null}],"usage":{"prompt_tokens":120,"completion_tokens":4,"total_tokens":124,"prompt_tokens_details":{"cached_tokens":100}},"timings":{"cache_n":100,"prompt_n":20,"prompt_ms":10,"prompt_per_second":2000,"predicted_n":4,"predicted_ms":3,"predicted_per_second":1000,"queue_ms":2,"draft_n":5,"draft_n_accepted":3}})");
}

TEST_F(CompletionResponseTest, StreamingEncodesDecodedDeltasAndUsage) {
  response_.flags = LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM |
                    LOOM_SERVE_TEXT_REQUEST_FLAG_INCLUDE_USAGE;
  IREE_ASSERT_OK(loom_serve_text_completion_event(
      &response_, IREE_SV("ab"), iree_string_view_empty(), &output_));
  IREE_ASSERT_OK(loom_serve_text_completion_event(
      &response_, iree_string_view_empty(), IREE_SV("stop"), &output_));
  IREE_ASSERT_OK(loom_serve_text_completion_usage(&response_, &output_));
  EXPECT_EQ(
      Output(),
      "data: "
      R"({"id":"loom-7","object":"text_completion","created":12,"model":"local-λ","choices":[{"index":0,"text":"ab","finish_reason":null,"logprobs":null}],"usage":null})"
      "\n\ndata: "
      R"({"id":"loom-7","object":"text_completion","created":12,"model":"local-λ","choices":[{"index":0,"text":"","finish_reason":"stop","logprobs":null}],"usage":null})"
      "\n\ndata: "
      R"({"id":"loom-7","object":"text_completion","created":12,"model":"local-λ","choices":[],"usage":{"prompt_tokens":120,"completion_tokens":4,"total_tokens":124,"prompt_tokens_details":{"cached_tokens":100}},"timings":{"cache_n":100,"prompt_n":20,"prompt_ms":10,"prompt_per_second":2000,"predicted_n":4,"predicted_ms":3,"predicted_per_second":1000,"queue_ms":2,"draft_n":5,"draft_n_accepted":3}})"
      "\n\n");
}

TEST_F(CompletionResponseTest, StreamingWithoutUsageOmitsTheField) {
  response_.flags = LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM;
  IREE_ASSERT_OK(loom_serve_text_completion_event(
      &response_, IREE_SV("x"), iree_string_view_empty(), &output_));
  EXPECT_EQ(
      Output(),
      "data: "
      R"({"id":"loom-7","object":"text_completion","created":12,"model":"local-λ","choices":[{"index":0,"text":"x","finish_reason":null,"logprobs":null}]})"
      "\n\n");
}

}  // namespace
