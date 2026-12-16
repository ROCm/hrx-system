// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/stream.h"

#include <string>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/service/outcome.h"

namespace {

std::string String(iree_string_view_t value) {
  return std::string(value.data, value.size);
}

class TextStreamTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_string_builder_initialize(allocator_, &content_);
    iree_string_builder_initialize(allocator_, &reasoning_);
    iree_string_builder_initialize(allocator_, &scratch_);
    loom_serve_text_tool_calls_initialize(allocator_, &calls_);
    loom_serve_text_request_t request = {};
    iree_string_builder_initialize(allocator_, &request.body);
    IREE_ASSERT_OK(iree_string_builder_append_cstring(&request.body, "{}"));
    const char* body = iree_string_builder_buffer(&request.body);
    std::string name = "conversation";
    std::string model = "text";
    request.session = iree_make_cstring_view(name.c_str());
    loom_serve_text_submission_t submission;
    auto status = loom_serve_text_stream_allocate(
        iree_make_cstring_view(model.c_str()), &request, allocator_, &stream_,
        &submission);
    iree_string_builder_deinitialize(&request.body);
    IREE_ASSERT_OK(status);
    sink_ = submission.sink;
    iree_const_byte_span_t span;
    EXPECT_TRUE(
        iree_byte_sequence_try_get_contiguous_span(submission.body, &span));
    EXPECT_EQ(span.data, reinterpret_cast<const uint8_t*>(body));
    iree_byte_sequence_release(submission.body);
    EXPECT_EQ(request.session.data, nullptr);
    name.assign(name.size(), 'x');
    model.assign(model.size(), 'x');
    EXPECT_EQ(String(submission.name), "conversation");
    IREE_ASSERT_OK(loom_serve_text_sink_begin(sink_, &response_));
  }

  void TearDown() override {
    if (sink_) {
      End(false);
    }
    if (stream_) {
      loom_serve_text_stream_close(stream_);
    }
    loom_serve_text_tool_calls_deinitialize(&calls_);
    iree_string_builder_deinitialize(&scratch_);
    iree_string_builder_deinitialize(&reasoning_);
    iree_string_builder_deinitialize(&content_);
  }

  void Append(loom_serve_text_chat_output_kind_t kind,
              const std::string& text) {
    const loom_serve_text_chat_output_t output = {
        .advanced = true,
        .kind = kind,
        .text = iree_make_string_view(text.data(), text.size()),
    };
    IREE_ASSERT_OK(
        loom_serve_text_sink_append(sink_, &response_, &output, &scratch_));
  }

  void Publish(loom_service_publication_t expected) {
    loom_service_publication_t publication;
    IREE_ASSERT_OK(loom_serve_text_sink_publish(sink_, &publication));
    EXPECT_EQ(publication, expected);
  }

  void End(bool complete, iree_status_t status = iree_ok_status()) {
    loom_serve_text_sink_end(sink_, complete, status, iree_ok_status(),
                             iree_ok_status());
    sink_ = nullptr;
  }

  // Caller-owned allocator, independent of a service or source VM.
  const iree_allocator_t allocator_ = iree_allocator_system();
  // Caller receipt, retained through final output inspection.
  loom_serve_text_stream_t* stream_ = nullptr;
  // Execution receipt, consumed only after its simulated finite loan retires.
  loom_serve_text_sink_t* sink_ = nullptr;
  // Semantic metadata supplied by the source execution owner.
  loom_serve_text_response_t response_ = {
      .model_name = IREE_SV("text"),
      .request_id = 7,
      .created_unix_seconds = 12,
      .flags = LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM,
      .usage = {.input_tokens = 6, .cached_tokens = 4, .output_tokens = 2},
  };
  // Owned source answer moved by successful completion.
  iree_string_builder_t content_ = {};
  // Owned source reasoning moved by successful completion.
  iree_string_builder_t reasoning_ = {};
  // Shared finite-loan scratch; no borrow may escape encoding.
  iree_string_builder_t scratch_ = {};
  // Complete validated transaction moved into the native result.
  loom_serve_text_tool_calls_t calls_ = {};
};

TEST_F(TextStreamTest, OrderedCreditAndMovedFinalOutputOutliveExecution) {
  ASSERT_NO_FATAL_FAILURE(Publish(LOOM_SERVICE_PUBLICATION_EMPTY));
  for (size_t i = 0; i < 6; ++i) {
    std::string span(100 * (i + 1), 'a' + i);
    ASSERT_NO_FATAL_FAILURE(Append(i % 2
                                       ? LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT
                                       : LOOM_SERVE_TEXT_CHAT_OUTPUT_REASONING,
                                   span));
    span.assign(span.size(), 'x');
  }
  ASSERT_NO_FATAL_FAILURE(Publish(LOOM_SERVICE_PUBLICATION_MOVED));
  const auto* held = loom_serve_text_stream_peek(stream_);
  ASSERT_NE(held, nullptr);
  ASSERT_EQ(loom_serve_text_stream_block_count(held), 6u);
  ASSERT_NO_FATAL_FAILURE(Append(LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT, "last"));
  EXPECT_TRUE(loom_serve_text_sink_is_blocked(sink_));
  ASSERT_NO_FATAL_FAILURE(Publish(LOOM_SERVICE_PUBLICATION_BLOCKED));
  for (size_t i = 0; i < 6; ++i) {
    const auto span = loom_serve_text_stream_block_at(held, i);
    EXPECT_EQ(span.kind, i % 2 ? LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT
                               : LOOM_SERVE_TEXT_CHAT_OUTPUT_REASONING);
    EXPECT_EQ(String(span.text), std::string(100 * (i + 1), 'a' + i));
  }
  IREE_ASSERT_OK(iree_string_builder_append_cstring(&content_, "answer λ"));
  IREE_ASSERT_OK(iree_string_builder_append_cstring(&reasoning_, "checked"));
  IREE_ASSERT_OK(loom_serve_text_tool_calls_append(
      &calls_, 7, IREE_SV("lookup"), IREE_SV(R"({"term":"λ"})")));
  const char* answer = iree_string_builder_buffer(&content_);
  IREE_ASSERT_OK(
      loom_serve_text_sink_complete(sink_, &response_, &content_, &reasoning_,
                                    &calls_, IREE_SV("tool_calls"), &scratch_));
  EXPECT_EQ(iree_string_builder_size(&content_), 0u);
  EXPECT_EQ(iree_string_builder_size(&reasoning_), 0u);
  EXPECT_EQ(calls_.count, 0u);
  EXPECT_EQ(loom_serve_text_stream_result(stream_), nullptr);
  loom_serve_text_stream_consume(stream_);
  ASSERT_NO_FATAL_FAILURE(Publish(LOOM_SERVICE_PUBLICATION_MOVED));
  End(true);
  const auto* result = loom_serve_text_stream_result(stream_);
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->content.data, answer);
  EXPECT_EQ(String(result->content), "answer λ");
  EXPECT_EQ(String(result->reasoning), "checked");
  EXPECT_EQ(String(result->response.model_name), "text");
  EXPECT_EQ(result->response.request_id, 7u);
  EXPECT_EQ(result->response.usage.cached_tokens, 4u);
  EXPECT_EQ(String(result->finish_reason), "tool_calls");
  ASSERT_EQ(result->calls->count, 1u);
  const auto call = loom_serve_text_tool_calls_at(result->calls, 0);
  EXPECT_EQ(String(call.id), "call_7_0");
  EXPECT_EQ(String(call.name), "lookup");
  EXPECT_EQ(String(call.arguments), R"({"term":"λ"})");
  EXPECT_FALSE(loom_serve_text_stream_is_complete(stream_));
  ASSERT_NE(loom_serve_text_stream_peek(stream_), nullptr);
  EXPECT_EQ(String(loom_serve_text_stream_block_at(
                       loom_serve_text_stream_peek(stream_), 0)
                       .text),
            "last");
  loom_serve_text_stream_consume(stream_);
  EXPECT_TRUE(loom_serve_text_stream_is_complete(stream_));
  IREE_EXPECT_OK(loom_serve_text_stream_status(stream_));
}

TEST_F(TextStreamTest, FailureDiscardsStageAndPublishesOwnedDiagnostic) {
  ASSERT_NO_FATAL_FAILURE(Append(LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT, "held"));
  ASSERT_NO_FATAL_FAILURE(Publish(LOOM_SERVICE_PUBLICATION_MOVED));
  const auto* held = loom_serve_text_stream_peek(stream_);
  ASSERT_NE(held, nullptr);
  ASSERT_NO_FATAL_FAILURE(
      Append(LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT, "unpublished"));
  iree::Status failure =
      iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "invalid later call");
  IREE_ASSERT_OK(loom_serve_text_sink_stage_error(
      sink_, iree_status_code(failure.get()), IREE_SV("translation failed")));
  ASSERT_NO_FATAL_FAILURE(Publish(LOOM_SERVICE_PUBLICATION_BLOCKED));
  IREE_EXPECT_OK(loom_serve_text_stream_status(stream_));
  EXPECT_EQ(held, loom_serve_text_stream_peek(stream_));
  EXPECT_EQ(String(loom_serve_text_stream_block_at(held, 0).text), "held");
  loom_serve_text_stream_consume(stream_);
  ASSERT_NO_FATAL_FAILURE(Publish(LOOM_SERVICE_PUBLICATION_MOVED));
  End(true, failure.release());
  const auto* block = loom_serve_text_stream_peek(stream_);
  ASSERT_NE(block, nullptr);
  EXPECT_EQ(loom_serve_text_stream_block_count(block), 0u);
  loom_serve_text_stream_consume(stream_);
  EXPECT_TRUE(loom_serve_text_stream_is_complete(stream_));
  EXPECT_EQ(loom_serve_text_stream_result(stream_), nullptr);
  auto status = loom_serve_text_stream_status(stream_);
  EXPECT_EQ(String(iree_status_message(status)), "invalid later call");
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
}

TEST_F(TextStreamTest, ModelFailureOutlivesItsOwner) {
  auto failure = iree_make_status(IREE_STATUS_UNAVAILABLE, "checkpoint read");
  bool delivered = false;
  auto notice = loom_serve_text_sink_unavailable(
      sink_, iree_status_code(failure), &delivered);
  EXPECT_TRUE(delivered);
  loom_serve_text_sink_end(sink_, false, iree_ok_status(), iree_ok_status(),
                           failure);
  sink_ = nullptr;
  iree_status_free(failure);
  IREE_ASSERT_OK(notice);
  ASSERT_TRUE(loom_serve_text_stream_is_complete(stream_));
  auto status = loom_serve_text_stream_status(stream_);
#if IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS
  EXPECT_EQ(String(iree_status_message(status)), "checkpoint read");
#endif
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNAVAILABLE, status);
}

TEST_F(TextStreamTest, ModelLossPreservesAnEarlierRequestFailure) {
  auto failure = iree_status_join(
      iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "primary translation"),
      iree_make_status(IREE_STATUS_DATA_LOSS, "secondary cleanup"));
  auto model = iree_make_status(IREE_STATUS_UNAVAILABLE, "shared failure");
  bool delivered = false;
  auto notice = loom_serve_text_sink_unavailable(sink_, iree_status_code(model),
                                                 &delivered);
  EXPECT_TRUE(delivered);
  loom_serve_text_sink_end(sink_, false, failure, iree_ok_status(), model);
  sink_ = nullptr;
  iree_status_free(model);
  IREE_ASSERT_OK(notice);
  ASSERT_TRUE(loom_serve_text_stream_is_complete(stream_));
  for (int i = 0; i < 2; ++i) {
    auto status = loom_serve_text_stream_status(stream_);
    EXPECT_EQ(iree_status_code(status), IREE_STATUS_INVALID_ARGUMENT);
#if IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS
    char* text = nullptr;
    iree_host_size_t length = 0;
    EXPECT_TRUE(iree_status_to_string(status, &allocator_, &text, &length));
    if (text) {
      const std::string report(text, length);
      EXPECT_NE(report.find("primary translation"), std::string::npos);
      EXPECT_NE(report.find("secondary cleanup"), std::string::npos);
      EXPECT_EQ(report.find("shared failure"), std::string::npos);
      iree_allocator_free(allocator_, text);
    }
#endif
    iree_status_free(status);
  }
}

TEST_F(TextStreamTest, ModelLossRemainsPrimaryOverFailedDelivery) {
  // An unread block can hold a failed stage until another row loses the model.
  ASSERT_NO_FATAL_FAILURE(Append(LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT, "held"));
  ASSERT_NO_FATAL_FAILURE(Publish(LOOM_SERVICE_PUBLICATION_MOVED));
  iree::Status delivery =
      iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "span staging");
  IREE_ASSERT_OK(loom_serve_text_sink_stage_error(
      sink_, iree_status_code(delivery.get()), IREE_SV("encoding failed")));
  ASSERT_NO_FATAL_FAILURE(Publish(LOOM_SERVICE_PUBLICATION_BLOCKED));
  iree::Status model = iree_make_status(IREE_STATUS_DATA_LOSS, "device loss");
  bool delivered = false;
  IREE_ASSERT_OK(loom_serve_text_sink_unavailable(
      sink_, iree_status_code(model.get()), &delivered));
  EXPECT_TRUE(delivered);
  loom_serve_text_sink_end(sink_, false, iree_ok_status(), delivery.release(),
                           model.get());
  sink_ = nullptr;
  ASSERT_TRUE(loom_serve_text_stream_is_complete(stream_));
  iree::Status result = loom_serve_text_stream_status(stream_);
  EXPECT_EQ(iree_status_code(result.get()), IREE_STATUS_DATA_LOSS);
#if IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS
  EXPECT_NE(result.ToString().find("device loss"), std::string::npos);
  EXPECT_NE(result.ToString().find("span staging"), std::string::npos);
#endif
}

TEST_F(TextStreamTest, CancellationRetainsBorrowedBytesUntilCallerClose) {
  ASSERT_NO_FATAL_FAILURE(Append(LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT, "held"));
  ASSERT_NO_FATAL_FAILURE(Publish(LOOM_SERVICE_PUBLICATION_MOVED));
  const auto* block = loom_serve_text_stream_peek(stream_);
  ASSERT_NE(block, nullptr);
  const auto held = loom_serve_text_stream_block_at(block, 0);
  End(false);
  EXPECT_EQ(loom_serve_text_stream_peek(stream_), nullptr);
  EXPECT_TRUE(loom_serve_text_stream_is_complete(stream_));
  EXPECT_EQ(String(held.text), "held");
  IREE_EXPECT_STATUS_IS(IREE_STATUS_CANCELLED,
                        loom_serve_text_stream_status(stream_));
}

TEST_F(TextStreamTest, AcceptedCpuLoanOutlivesCallerClose) {
  loom_serve_text_stream_close(stream_);
  stream_ = nullptr;
  EXPECT_FALSE(loom_serve_text_sink_is_open(sink_));
  ASSERT_NO_FATAL_FAILURE(
      Append(LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT, "already accepted"));
  End(false);
}

TEST(TextStreamAdmissionTest, BorrowedInputStorageCannotTransferOwnership) {
  char storage[] = "{}";
  loom_serve_text_request_t request = {};
  iree_string_builder_initialize_with_storage(storage, sizeof(storage),
                                              &request.body);
  IREE_ASSERT_OK(iree_string_builder_append_cstring(&request.body, "{}"));
  loom_serve_text_stream_t* stream = nullptr;
  loom_serve_text_submission_t submission;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_text_stream_allocate(
                            IREE_SV("text"), &request, iree_allocator_system(),
                            &stream, &submission));
  EXPECT_EQ(stream, nullptr);
  EXPECT_EQ(submission.sink, nullptr);
  EXPECT_EQ(submission.body, nullptr);
  EXPECT_EQ(iree_string_builder_buffer(&request.body), storage);
  EXPECT_EQ(String(iree_string_builder_view(&request.body)), "{}");
  iree_string_builder_deinitialize(&request.body);
}

}  // namespace
