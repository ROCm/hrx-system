// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/vm/test_allocator.h"
#include "loom/serve/service/text/service_test_fixture.h"
#include "loom/serve/service/text/session.h"
#include "loom/serve/service/text/stream.h"
#include "loom/service/outcome.h"
#include "loom/service/telemetry/lifecycle.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::SourceTextServiceTest;
using loom_serve::testing::text::TextReplyServiceTest;

TEST_P(TextReplyServiceTest, FailedSendSettlesOnlyItsOwnRequest) {
  for (bool streaming : {false, true}) {
    SCOPED_TRACE(streaming);
    const int client = Send(
        streaming
            ? Request(Message("user", "ab"), 2)
            : R"({"model":"fixture-text","max_tokens":2,"messages":[{"role":"user","content":"ab"}]})");
    const uint64_t before = interface_.telemetry.counters->output_tokens;
    ASSERT_NO_FATAL_FAILURE(Dispatch(client, true));
    // The first streaming send publishes the role before decoding begins.
    // A single JSON reply is submitted after both tokens have been generated.
    EXPECT_EQ(interface_.telemetry.counters->output_tokens - before,
              streaming ? 0u : 2u);
    const int peer = Send(Request(Message("user", "bax"), 2));
    ASSERT_NO_FATAL_FAILURE(Dispatch(peer));
    EXPECT_EQ(Content(Read(peer)), Oracle::Complete("bax", 2));
  }
  EXPECT_EQ(interface_.telemetry.counters->completed, 2u);
  ASSERT_EQ(diagnostics_.size(), 2u);
  EXPECT_EQ(diagnostics_[0].work, LOOM_SERVICE_WORK_COMPLETED);
  EXPECT_EQ(diagnostics_[1].work, LOOM_SERVICE_WORK_CANCELLED);
  for (const auto& diagnostic : diagnostics_) {
    EXPECT_EQ(diagnostic.work_status, "OK");
    EXPECT_EQ(diagnostic.delivery, LOOM_SERVICE_DELIVERY_FAILED);
    EXPECT_TRUE(diagnostic.delivery_is_primary());
  }
}

TEST_P(TextReplyServiceTest, DeclineRequiresAnAcceptedReply) {
  for (const auto& path :
       {"/invalid", "/v1/chat/completions", "/v1/checkpoints/missing"}) {
    SCOPED_TRACE(path);
    auto send = [&] {
      return std::string(path) == "/v1/checkpoints/missing"
                 ? Send("", "", path, "DELETE")
                 : Send("{", "", path);
    };
    ASSERT_NO_FATAL_FAILURE(Dispatch(send(), true));
    const int client = send();
    ASSERT_NO_FATAL_FAILURE(Dispatch(client));
    EXPECT_EQ(Read(client).find("HTTP/1.1 4"), 0u);
  }
  EXPECT_EQ(interface_.telemetry.counters->rejected, 3u);
  EXPECT_EQ(interface_.telemetry.counters->failed, 3u);
  // The fixed route refusal has no work status. The malformed input and
  // missing checkpoint each have a cause even when their reply succeeds.
  ASSERT_EQ(diagnostics_.size(), 5u);
  EXPECT_EQ(diagnostics_[0].work_status, "OK");
  EXPECT_TRUE(diagnostics_[0].delivery_is_primary());
  EXPECT_TRUE(diagnostics_[3].delivery_is_primary());
  EXPECT_NE(diagnostics_[3].work_status.find("checkpoint is not pinned"),
            std::string::npos);
  EXPECT_NE(diagnostics_[3].delivery_status.find("response allocation witness"),
            std::string::npos);
}

TEST_P(TextReplyServiceTest, InputCountRemainsAvailableAfterSendFailure) {
  const auto body = Request(Message("user", "ab"), 2);
  const char* query = "/v1/chat/completions/input_tokens";
  ASSERT_NO_FATAL_FAILURE(Dispatch(Send(body, "", query), true));
  const int count = Send(body, "", query);
  ASSERT_NO_FATAL_FAILURE(Dispatch(count));
  ExpectInputTokens(Read(count), 2);
  EXPECT_EQ(interface_.telemetry.counters->completed, 1u);
  EXPECT_EQ(interface_.telemetry.counters->failed, 1u);
}

TEST_P(TextReplyServiceTest, SinkAllocationFailureDoesNotAdmitARequest) {
  const int client = Send(Request(Message("user", "ab"), 2));
  service_allocator_.FailNextOwnerAllocation();
  loom_serve_http_claim_t* claim = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client, interface_, &claim));
  EXPECT_FALSE(service_allocator_.armed());
  EXPECT_EQ(interface_.snapshot(interface_.runtime.self).queued_requests, 0u);
  EXPECT_EQ(Read(client).find("HTTP/1.1 503"), 0u);
  EXPECT_EQ(interface_.telemetry.counters->failed, 1u);
  EXPECT_EQ(interface_.telemetry.counters->rejected, 0u);
}

TEST_P(TextReplyServiceTest, DocumentDepthIsAnInputLimit) {
  const auto body = R"({"model":"fixture-text","extra":)" +
                    std::string(256, '[') + "0" + std::string(256, ']') + "}";
  for (const auto* path :
       {"/v1/chat/completions", "/v1/chat/completions/input_tokens",
        "/v1/completions"}) {
    SCOPED_TRACE(path);
    const int client = Send(body, "", path);
    ASSERT_NO_FATAL_FAILURE(Dispatch(client));
    const auto response = Read(client);
    EXPECT_EQ(response.find("HTTP/1.1 503"), 0u) << response;
    EXPECT_NE(response.find("JSON nesting depth"), std::string::npos);
  }
  EXPECT_EQ(interface_.telemetry.counters->rejected, 3u);
  EXPECT_EQ(interface_.telemetry.counters->failed, 0u);
}

TEST_P(TextReplyServiceTest, InputCountAllocationFailuresAreNotDeclines) {
  // Counting runs the same request renderer and input policy as generation
  // but has no subsequent device work or output loans. Sweep the complete
  // preparation without depending on an allocator order or VM buffer size.
  const auto body = Request(Message("user", "ab"), 2);
  const auto* path = "/v1/chat/completions/input_tokens";
  const size_t before = service_allocator_.worker_allocations();
  const int control = Send(body, "", path);
  ASSERT_NO_FATAL_FAILURE(Dispatch(control));
  ExpectInputTokens(Read(control), 2);
  const size_t count = service_allocator_.worker_allocations() - before;
  ASSERT_GT(count, 1u);
  for (size_t ordinal = 1; ordinal <= count; ++ordinal) {
    SCOPED_TRACE(ordinal);
    const int client = Send(body, "", path);
    service_allocator_.FailWorkerAllocation(ordinal);
    ASSERT_NO_FATAL_FAILURE(Dispatch(client));
    ASSERT_FALSE(service_allocator_.armed());
    const auto response = Read(client);
    EXPECT_EQ(response.find("HTTP/1.1 503"), 0u) << response;
    EXPECT_NE(response.find(R"("code":"RESOURCE_EXHAUSTED")"),
              std::string::npos);
    EXPECT_EQ(response.find("response allocation witness"), std::string::npos);
    EXPECT_EQ(interface_.telemetry.counters->failed, ordinal);
    EXPECT_EQ(interface_.telemetry.counters->rejected, 0u);
  }
  const int peer = Send(body);
  ASSERT_NO_FATAL_FAILURE(Dispatch(peer));
  EXPECT_EQ(Content(Read(peer)), Oracle::Complete("ab", 2));
}

TEST_P(TextReplyServiceTest, BodyAllocationFailureDoesNotDeclineValidInput) {
  const auto body = Request(Message("user", "ab"), 2);
  for (const auto* path :
       {"/v1/chat/completions", "/v1/chat/completions/input_tokens"}) {
    SCOPED_TRACE(path);
    const int client = Send(body, "", path);
    loom_serve_http_claim_t* claim = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(client, interface_, &claim));
    // The CPU loan starts by wrapping the contiguous body for the source VM.
    service_allocator_.FailWorkerAllocation(1);
    ASSERT_NO_FATAL_FAILURE(Drain());
    ASSERT_FALSE(service_allocator_.armed());
    const auto response = Read(client);
    EXPECT_EQ(response.find("HTTP/1.1 503"), 0u) << response;
    EXPECT_NE(response.find(R"("code":"RESOURCE_EXHAUSTED")"),
              std::string::npos);
    EXPECT_EQ(response.find("response allocation witness"), std::string::npos);
  }
  EXPECT_EQ(interface_.telemetry.counters->failed, 2u);
  EXPECT_EQ(interface_.telemetry.counters->rejected, 0u);
  const int peer = Send(body);
  ASSERT_NO_FATAL_FAILURE(Dispatch(peer));
  EXPECT_EQ(Content(Read(peer)), Oracle::Complete("ab", 2));
  EXPECT_EQ(interface_.telemetry.counters->completed, 1u);
}

TEST_P(TextReplyServiceTest, PredictionWithoutTextDoesNotCommitStreaming) {
  // The fixture predicts EOS after eleven inputs. Ignoring it advances the
  // model without emitting a choice. Only the second prediction adds text.
  const int client =
      Send(R"({"model":"fixture-text","prompt":"bbbbbbbbbbb","max_tokens":2,)"
           R"("ignore_eos":true,"stream":true})",
           "", "/v1/completions");
  loom_serve_http_claim_t* claim = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client, interface_, &claim));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
    return std::string(interface_.snapshot(interface_.runtime.self).phase) ==
           "execute";
  }));
  // Admission has retired. Fail the first growth of the decoded content on
  // the CPU output loan, before the owner has a packet to publish.
  service_allocator_.FailWorkerAllocation(1);
  ASSERT_NO_FATAL_FAILURE(Drain());
  ASSERT_FALSE(service_allocator_.armed());
  const auto response = Read(client);
  EXPECT_EQ(response.find("HTTP/1.1 500 Internal Server Error\r\n"
                          "Content-Type: application/json\r\n"),
            0u)
      << response;
  EXPECT_NE(response.find(
                R"("code":"RESOURCE_EXHAUSTED","type":"loom_output_error")"),
            std::string::npos);
  EXPECT_NE(response.find("response translation failed"), std::string::npos);
  EXPECT_EQ(response.find("response allocation witness"), std::string::npos);
  EXPECT_EQ(response.find("data: "), std::string::npos);
  EXPECT_EQ(interface_.telemetry.counters->output_tokens, 2u);
  EXPECT_EQ(interface_.telemetry.counters->failed, 1u);
  EXPECT_EQ(interface_.telemetry.counters->rejected, 0u);
}

TEST_P(TextReplyServiceTest,
       ResponseBeginFailureDoesNotStopPeerOrSubsequentRequests) {
  const std::string first_prompt = "abxa";
  const std::string peer_prompt = "bax";
  const int failed = Send(Request(Message("user", first_prompt), 2));
  loom_serve_http_claim_t* claim = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(failed, interface_, &claim));
  const int peer = Send(Request(Message("user", peer_prompt), 2));
  ASSERT_NO_FATAL_FAILURE(Accept(peer, interface_, &claim));
  service_allocator_.FailNextOwnerAllocation();
  ASSERT_NO_FATAL_FAILURE(Drain());

  EXPECT_FALSE(service_allocator_.armed());
  EXPECT_TRUE(Read(failed, /*allow_empty=*/true).empty());
  EXPECT_EQ(Content(Read(peer)), Oracle::Complete(peer_prompt, 2));
  EXPECT_EQ(interface_.telemetry.counters->failed, 1u);
  EXPECT_EQ(interface_.telemetry.counters->completed, 1u);

  const std::string subsequent_prompt = "xab";
  const int subsequent = Send(Request(Message("user", subsequent_prompt), 2));
  ASSERT_NO_FATAL_FAILURE(Accept(subsequent, interface_, &claim));
  ASSERT_NO_FATAL_FAILURE(Drain());
  EXPECT_EQ(Content(Read(subsequent)), Oracle::Complete(subsequent_prompt, 2));
  EXPECT_EQ(interface_.telemetry.counters->failed, 1u);
  EXPECT_EQ(interface_.telemetry.counters->completed, 2u);
}

TEST_P(TextReplyServiceTest,
       RejectionEncodingFailuresDoNotStopPeerOrSubsequentRequests) {
  const std::string peer_prompt = "bax";
  const int rejected = Send("{");
  loom_serve_http_claim_t* claim = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(rejected, interface_, &claim));
  const int peer = Send(Request(Message("user", peer_prompt), 2));
  ASSERT_NO_FATAL_FAILURE(Accept(peer, interface_, &claim));
  service_allocator_.FailNextOwnerAllocation();
  ASSERT_NO_FATAL_FAILURE(Drain());

  EXPECT_FALSE(service_allocator_.armed());
  EXPECT_TRUE(Read(rejected, /*allow_empty=*/true).empty());
  EXPECT_EQ(Content(Read(peer)), Oracle::Complete(peer_prompt, 2));
  EXPECT_EQ(interface_.telemetry.counters->failed, 1u);
  EXPECT_EQ(interface_.telemetry.counters->rejected, 0u);
  EXPECT_EQ(interface_.telemetry.counters->completed, 1u);

  const int invalid_route = Send("{}", "", "/invalid");
  service_allocator_.FailNextOwnerAllocation();
  ASSERT_NO_FATAL_FAILURE(Accept(invalid_route, interface_, &claim));
  EXPECT_FALSE(service_allocator_.armed());
  EXPECT_TRUE(Read(invalid_route, /*allow_empty=*/true).empty());
  EXPECT_EQ(interface_.telemetry.counters->failed, 2u);
  EXPECT_EQ(interface_.telemetry.counters->rejected, 0u);
  EXPECT_EQ(interface_.telemetry.counters->completed, 1u);

  const std::string subsequent_prompt = "xab";
  const int subsequent = Send(Request(Message("user", subsequent_prompt), 2));
  ASSERT_NO_FATAL_FAILURE(Accept(subsequent, interface_, &claim));
  ASSERT_NO_FATAL_FAILURE(Drain());
  EXPECT_EQ(Content(Read(subsequent)), Oracle::Complete(subsequent_prompt, 2));
  EXPECT_EQ(interface_.telemetry.counters->failed, 2u);
  EXPECT_EQ(interface_.telemetry.counters->rejected, 0u);
  EXPECT_EQ(interface_.telemetry.counters->completed, 2u);
}

INSTANTIATE_TEST_SUITE_P(Recording, TextReplyServiceTest,
                         ::testing::Values(LOOM_SERVICE_HISTORY_DEFAULT,
                                           LOOM_SERVICE_HISTORY_DISABLED));

class TextResponseServiceTest : public SourceTextServiceTest,
                                public ::testing::WithParamInterface<size_t> {
 protected:
  bool NeedsStandaloneModel() const override { return false; }

  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(SourceTextServiceTest::SetUp());
    // The numerical model and prompt IDs are unchanged. Only the spelling of
    // predicted ID zero grows, so a few native predictions exercise complete
    // large responses without a long-running generation workload.
    spelling_.assign(GetParam(), 'a');
    const size_t repetitions = GetParam() > 8193 ? 16 : 1;
    const auto path = iree::testing::MakeTempFilePath("text_response", ".json");
    const std::string decoder =
        repetitions == 1
            ? R"({"type":"ByteFallback"})"
            : R"({"type":"Sequence","decoders":[{"type":"ByteFallback"},
                  {"type":"Fuse"},{"type":"Replace",
                   "pattern":{"String":"a"},"content":")" +
                  std::string(repetitions, 'a') + R"("}]})";
    std::ofstream file(path);
    file << R"({"added_tokens":[{"id":3,"content":"#","special":true,
                "single_word":false,"lstrip":false,"rstrip":false,
                "normalized":false}],"decoder":)"
         << decoder << R"(,"model":{"type":"BPE","vocab":{")" << spelling_
         << R"(":0,"b":1,"x":2,"#":3},"merges":[]}})";
    file.close();
    ASSERT_TRUE(file.good());
    auto options = ModelOptions();
    options.tokenizer_path = iree_make_cstring_view(path.c_str());
    IREE_ASSERT_OK(loom_serve_text_model_allocate(
        device_, storage_owner_, &options, host_allocator_, &model_));
    for (const char token : Oracle::Complete("b", 3)) {
      expected_ += token == 'a'
                       ? std::string(spelling_.size() * repetitions, 'a')
                       : std::string(1, token);
    }
  }

  void TearDown() override {
    if (session_.request.sink) {
      loom_serve_text_session_release_request(&session_, false,
                                              iree_ok_status());
    }
    loom_serve_text_session_deinitialize(&session_);
    if (stream_) {
      loom_serve_text_stream_close(stream_);
    }
    loom_serve_text_chat_scratch_deinitialize(&completion_scratch_);
    loom_serve_text_tool_calls_deinitialize(&calls_);
    iree_string_builder_deinitialize(&scratch_);
    if (service_) {
      AdvanceUntil(
          interface_, [&] { return Idle(); },
          LOOM_RUNTIME_SERVICE_FLAG_STOPPING);
      interface_.runtime.vtable->set_observer(interface_.runtime.self, {});
      loom_serve_text_service_free(service_, IREE_STATUS_OK);
    }
    SourceTextServiceTest::TearDown();
  }

  bool Idle() const {
    return !interface_.runtime.vtable->is_pending(interface_.runtime.self) &&
           !interface_.runtime.vtable->is_active(interface_.runtime.self) &&
           !interface_.snapshot(interface_.runtime.self).queued_requests;
  }

  std::string Body(bool streaming) const {
    return std::string(R"({"model":"fixture-text","stream":)") +
           (streaming ? "true" : "false") +
           R"(,"max_tokens":3,"messages":[{"role":"user","content":"b"}]})";
  }

  void FailOutputGrowth(bool during_delivery);

  // Real model source and sampling use the fixture's independent ID oracle.
  std::string spelling_;
  // Expected bytes after decoding those IDs through the declared vocabulary.
  std::string expected_;
  // Native output tests serialize this service exactly like the HTTP router.
  loom_serve_text_service_t* service_ = nullptr;
  // Borrowed callbacks valid through service retirement.
  loom_serve_service_t interface_ = {};
  // Direct translation coverage keeps the real model row, policy, and receipt.
  loom_serve_text_session_t session_ = {};
  // Independent caller receipt, retained after failed output translation.
  loom_serve_text_stream_t* stream_ = nullptr;
  // Reusable finite-loan storage, as owned by the service output stage.
  iree_string_builder_t scratch_ = {};
  // Validated calls and final source scratch share that same loan.
  loom_serve_text_tool_calls_t calls_ = {};
  // Completion scratch outlives each source invocation but not the test.
  loom_serve_text_chat_scratch_t completion_scratch_ = {};
  // Attached to just the decoder's output builder or the native consumer.
  loom_serve::testing::FailingAllocator output_allocator_;
  // Tracks prepared input ownership through terminal output failure.
  iree::vm::testing::CountingAllocator input_allocator_;
};

TEST_P(TextResponseServiceTest, NativeOutputPreservesEveryDecodedByte) {
  const auto options = ServiceOptions();
  IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                  host_allocator_, &service_));
  interface_ = loom_serve_text_service_interface(service_);
  Observe(interface_);
  for (const bool streaming : {false, true}) {
    SCOPED_TRACE(streaming);
    loom_serve_text_request_t request = {};
    iree_string_builder_initialize(host_allocator_, &request.body);
    IREE_ASSERT_OK(iree_string_builder_append_cstring(&request.body,
                                                      Body(streaming).c_str()));
    loom_serve_text_stream_t* value = nullptr;
    auto status = loom_serve_text_service_try_open(service_, &request, &value);
    iree_string_builder_deinitialize(&request.body);
    IREE_ASSERT_OK(status);
    const std::unique_ptr<loom_serve_text_stream_t,
                          decltype(&loom_serve_text_stream_close)>
        stream(value, loom_serve_text_stream_close);
    ASSERT_NE(stream, nullptr);
    std::string spans;
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
      if (const auto* block = loom_serve_text_stream_peek(stream.get())) {
        for (iree_host_size_t i = 0;
             i < loom_serve_text_stream_block_count(block); ++i) {
          const auto span = loom_serve_text_stream_block_at(block, i);
          EXPECT_EQ(span.kind, LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT);
          spans.append(span.text.data, span.text.size);
        }
        loom_serve_text_stream_consume(stream.get());
      }
      return loom_serve_text_stream_is_complete(stream.get());
    }));
    IREE_ASSERT_OK(loom_serve_text_stream_status(stream.get()));
    const auto* result = loom_serve_text_stream_result(stream.get());
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(std::string(result->content.data, result->content.size),
              expected_);
    EXPECT_EQ(spans, streaming ? expected_ : "");
    EXPECT_EQ(result->response.usage.output_tokens, 3u);
    EXPECT_EQ(result->response.timings.processed_input_tokens +
                  result->response.usage.cached_tokens,
              result->response.usage.input_tokens);
    EXPECT_GT(result->response.timings.prompt_duration, 0);
    EXPECT_LE(result->response.timings.timed_output_tokens,
              result->response.usage.output_tokens);
    EXPECT_TRUE(result->response.timings.draft_counts_known);
    EXPECT_TRUE(
        iree_string_view_equal(result->finish_reason, IREE_SV("length")));
  }
}

TEST_P(TextResponseServiceTest, HttpOutputPreservesEveryDecodedByte) {
  ASSERT_NO_FATAL_FAILURE(Start());
  for (const bool streaming : {false, true}) {
    SCOPED_TRACE(streaming);
    const auto response = Read(Send(Body(streaming)));
    ASSERT_EQ(response.find("HTTP/1.1 200"), 0u) << response.substr(0, 1024);
    if (streaming) {
      EXPECT_EQ(Content(response), expected_);
    } else {
      EXPECT_NE(response.find("\"content\":\"" + expected_ + "\""),
                std::string::npos);
    }
    EXPECT_NE(response.find(R"("finish_reason":"length")"), std::string::npos);
  }
}

void TextResponseServiceTest::FailOutputGrowth(bool during_delivery) {
  const auto* tokenizer = loom_serve_text_model_tokenizer(model_);
  IREE_ASSERT_OK(loom_serve_text_session_initialize(
      LOOM_SERVE_TEXT_MODE_GENERATE, tokenizer, host_allocator_, &session_));
  session_.row = loom_serve_text_model_row(model_, 0);
  session_.lifetime.serial = 1;
  iree_string_builder_initialize(host_allocator_, &scratch_);
  loom_serve_text_tool_calls_initialize(host_allocator_, &calls_);
  loom_serve_text_chat_scratch_initialize(host_allocator_,
                                          &completion_scratch_);
  loom_serve_text_request_t request = {};
  iree_string_builder_initialize(host_allocator_, &request.body);
  IREE_ASSERT_OK(iree_string_builder_append_cstring(
      &request.body, Request(Message("user", "b"), 9).c_str()));
  loom_serve_text_submission_t submission;
  auto status = loom_serve_text_stream_allocate(
      IREE_SV("fixture-text"), &request,
      during_delivery ? output_allocator_.allocator() : host_allocator_,
      &stream_, &submission);
  iree_string_builder_deinitialize(&request.body);
  IREE_ASSERT_OK(status);
  session_.request.sink = submission.sink;
  loom_serve_text_request_document_t document = {};
  loom_serve_text_preparation_t preparation = {};
  loom_serve_text_request_take_body(LOOM_SERVE_TEXT_PROTOCOL_CHAT,
                                    &submission.body, host_allocator_,
                                    &document, &preparation);
  IREE_ASSERT_OK(preparation.result.status);
  loom_serve_text_request_failure_t feedback;
  status = loom_serve_text_chat_initialize(
      loom_serve_text_model_chat_policy(model_), IREE_SV("fixture-text"),
      document, 1, 0, 9, host_allocator_, &session_.request.chat, &feedback);
  iree_vm_buffer_release(document.body);
  IREE_ASSERT_OK(status);
  loom_serve_text_input_t input = {};
  IREE_ASSERT_OK(loom_serve_text_input_prepare(
      &session_.request.chat, nullptr,
      loom_serve_text_model_context_capacity(model_), &input,
      input_allocator_.allocator(), &feedback.has_explanation));
  session_.request.input.storage = input.token_storage;
  session_.request.input.count = input.count;
  input.token_storage = nullptr;
  loom_serve_text_input_deinitialize(&input, input_allocator_.allocator());
  EXPECT_EQ(input_allocator_.free_count() + 1,
            input_allocator_.allocation_count());
  IREE_ASSERT_OK(
      loom_serve_text_session_begin(&session_, IREE_SV("fixture-text")));
  if (!during_delivery) {
    session_.response.allocator = output_allocator_.allocator();
  }
  output_allocator_.FailNextOwnerAllocation();
  const int32_t tokens[9] = {};
  loom_serve_text_session_append_tokens(
      &session_, IREE_SV("fixture-text"), IREE_ARRAYSIZE(tokens), tokens,
      &scratch_, &calls_, &completion_scratch_, host_allocator_);
  EXPECT_FALSE(output_allocator_.armed());
  EXPECT_EQ(iree_status_is_ok(session_.request.failure), during_delivery);
  EXPECT_EQ(iree_status_is_ok(session_.request.publication.failure),
            !during_delivery);
  const auto cause = iree::Status::ToString(
      during_delivery ? session_.request.publication.failure
                      : session_.request.failure);
  EXPECT_GT(iree_string_builder_size(&session_.response), 0u);
  EXPECT_FALSE(session_.completion.reusable);
  EXPECT_EQ(session_.request.publication.stage, LOOM_SERVE_TEXT_OUTPUT_CONTROL);
  EXPECT_STREQ(session_.request.finish_reason, "error");
  loom_service_publication_t publication;
  auto* sink = session_.request.sink;
  IREE_ASSERT_OK(loom_serve_text_sink_publish(sink, &publication));
  EXPECT_EQ(publication, LOOM_SERVICE_PUBLICATION_MOVED);
  loom_serve_text_session_release_request(&session_, true, iree_ok_status());
  EXPECT_EQ(session_.request.input.storage, nullptr);
  EXPECT_EQ(input_allocator_.free_count(), input_allocator_.allocation_count());
  const auto* block = loom_serve_text_stream_peek(stream_);
  ASSERT_NE(block, nullptr);
  EXPECT_EQ(loom_serve_text_stream_block_count(block), 0u);
  loom_serve_text_stream_consume(stream_);
  EXPECT_TRUE(loom_serve_text_stream_is_complete(stream_));
  iree::Status failure = loom_serve_text_stream_status(stream_);
  EXPECT_EQ(failure.ToString(), cause);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, failure.release());
  EXPECT_EQ(loom_serve_text_stream_result(stream_), nullptr);
}

TEST_P(TextResponseServiceTest, GrowthFailureCannotPublishPartialSuccess) {
  FailOutputGrowth(/*during_delivery=*/false);
}

TEST_P(TextResponseServiceTest, ConsumerGrowthFailureIsADeliveryError) {
  FailOutputGrowth(/*during_delivery=*/true);
}

INSTANTIATE_TEST_SUITE_P(DecodedBytes, TextResponseServiceTest,
                         ::testing::Values(8193, 65535));

class TextConstrainedServiceTest : public SourceTextServiceTest {
 protected:
  bool NeedsStandaloneModel() const override { return false; }

  iree_status_t AllocateWithTokenizerJsonStatus(
      const std::string& json_contents,
      const std::string& control_override = "") {
    tokenizer_path_ =
        iree::testing::MakeTempFilePath("constrained_tok", ".json");
    std::ofstream out(tokenizer_path_);
    out << json_contents;
    out.close();
    EXPECT_TRUE(out.good());
    auto options = ModelOptions();
    options.tokenizer_path = iree_make_cstring_view(tokenizer_path_.c_str());
    if (!control_override.empty()) {
      options.sources.control =
          iree_make_cstring_view(control_override.c_str());
    }
    return loom_serve_text_model_allocate(device_, storage_owner_, &options,
                                          host_allocator_, &model_);
  }

  void AllocateWithTokenizerJson(const std::string& json_contents,
                                 const std::string& control_override = "") {
    IREE_ASSERT_OK(
        AllocateWithTokenizerJsonStatus(json_contents, control_override));
  }

  static std::string StreamContent(const std::string& response) {
    EXPECT_EQ(response.find("HTTP/1.1 200"), 0u) << response;
    EXPECT_NE(response.find("data: [DONE]"), std::string::npos) << response;
    std::string out;
    const std::string marker = "\"content\":\"";
    size_t pos = 0;
    while ((pos = response.find(marker, pos)) != std::string::npos) {
      pos += marker.size();
      while (pos < response.size() && response[pos] != '"') {
        if (response[pos] == '\\' && pos + 1 < response.size()) {
          out.push_back(response[pos + 1]);
          pos += 2;
        } else {
          out.push_back(response[pos++]);
        }
      }
      ++pos;
    }
    return out;
  }

  std::string tokenizer_path_;
};

TEST_F(TextConstrainedServiceTest,
       JsonObjectStreamingAndNonStreamingStopLengthAndHttpGates) {
  AllocateWithTokenizerJson(R"({
    "added_tokens":[{"id":3,"content":"#","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],
    "decoder":{"type":"ByteFallback"},
    "model":{"type":"BPE","vocab":{"a":0,"{":1,"}":2,"#":3},"merges":[]}
  })");
  ASSERT_NO_FATAL_FAILURE(Start(3));

  for (bool streaming : {false, true}) {
    SCOPED_TRACE(streaming);
    const std::string stop_body =
        std::string(R"({"model":"fixture-text","stream":)") +
        (streaming ? "true" : "false") +
        R"(,"max_tokens":16,"response_format":{"type":"json_object"},"messages":[{"role":"user","content":"a"}]})";
    const auto stop_resp = Read(Send(stop_body));
    ASSERT_EQ(stop_resp.find("HTTP/1.1 200"), 0u) << stop_resp;
    EXPECT_NE(stop_resp.find(R"("finish_reason":"stop")"), std::string::npos)
        << stop_resp;
    if (streaming) {
      EXPECT_EQ(StreamContent(stop_resp), "{}");
    } else {
      EXPECT_NE(stop_resp.find(R"("content":"{}")"), std::string::npos)
          << stop_resp;
    }

    const std::string len_body =
        std::string(R"({"model":"fixture-text","stream":)") +
        (streaming ? "true" : "false") +
        R"(,"max_tokens":1,"response_format":{"type":"json_object"},"messages":[{"role":"user","content":"a"}]})";
    const auto len_resp = Read(Send(len_body));
    ASSERT_EQ(len_resp.find("HTTP/1.1 200"), 0u) << len_resp;
    EXPECT_NE(len_resp.find(R"("finish_reason":"length")"), std::string::npos)
        << len_resp;
    if (streaming) {
      EXPECT_EQ(StreamContent(len_resp), "{");
    } else {
      EXPECT_NE(len_resp.find(R"("content":"{")"), std::string::npos)
          << len_resp;
    }
  }

  for (
      const char* bad_body : {
          R"({"model":"fixture-text","response_format":{"type":"json_schema","json_schema":{"name":"bad name","schema":{"type":"object"}}},"messages":[{"role":"user","content":"a"}]})",
          R"({"model":"fixture-text","response_format":{"type":"json_schema","json_schema":{"name":"s","schema":false}},"messages":[{"role":"user","content":"a"}]})",
          R"({"model":"fixture-text","stop":["}"],"response_format":{"type":"json_object"},"messages":[{"role":"user","content":"a"}]})",
          R"({"model":"fixture-text","tools":[{"type":"function","function":{"name":"f"}}],"response_format":{"type":"json_object"},"messages":[{"role":"user","content":"a"}]})",
      }) {
    const auto bad_resp = Read(Send(bad_body));
    EXPECT_EQ(bad_resp.find("HTTP/1.1 400"), 0u) << bad_resp;
  }
}

TEST_F(TextConstrainedServiceTest,
       JsonSchemaStreamingNonStreamingAndCompileCap400) {
  // Use 4 tokens (0..3) matching fixture/text logit columns: "b" for prompt,
  // "{\"a\":1" and "}" for non-trivial strict schema output, and "#" for EOS.
  AllocateWithTokenizerJson(R"({
    "added_tokens":[{"id":3,"content":"#","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],
    "decoder":{"type":"ByteFallback"},
    "model":{"type":"BPE","vocab":{"b":0,"{\"a\":1":1,"}":2,"#":3},"merges":[]}
  })");
  ASSERT_NO_FATAL_FAILURE(Start(3));

  for (bool streaming : {false, true}) {
    SCOPED_TRACE(streaming);
    const std::string body =
        std::string(R"({"model":"fixture-text","stream":)") +
        (streaming ? "true" : "false") +
        R"(,"max_tokens":16,"response_format":{"type":"json_schema","json_schema":{"name":"kv","strict":true,"schema":{"type":"object","properties":{"a":{"type":"integer","minimum":1,"maximum":1}},"required":["a"],"additionalProperties":false}}},"messages":[{"role":"user","content":"b"}]})";
    const auto resp = Read(Send(body));
    ASSERT_EQ(resp.find("HTTP/1.1 200"), 0u) << resp;
    EXPECT_NE(resp.find(R"("finish_reason":"stop")"), std::string::npos)
        << resp;
    if (streaming) {
      EXPECT_EQ(StreamContent(resp), "{\"a\":1}");
    } else {
      EXPECT_NE(resp.find(R"("content":"{\"a\":1}")"), std::string::npos)
          << resp;
    }
  }

  const std::string cap_pad(66000, ' ');
  const std::string cap_body =
      R"({"model":"fixture-text","messages":[{"role":"user","content":"b"}],"response_format":{"type":"json_schema","json_schema":{"name":"cap","schema":{"type":"object",)" +
      cap_pad + R"("additionalProperties":false}}}})";
  const auto cap_resp = Read(Send(cap_body));
  EXPECT_EQ(cap_resp.find("HTTP/1.1 400"), 0u) << cap_resp;
}

TEST_F(TextConstrainedServiceTest,
       JsonObjectMultiChunkPrefillAndMixedBatchPreservePeers) {
  AllocateWithTokenizerJson(R"({
    "added_tokens":[{"id":3,"content":"#","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],
    "decoder":{"type":"ByteFallback"},
    "model":{"type":"BPE","vocab":{"a":0,"{":1,"}":2,"#":3},"merges":[]}
  })");
  // chunk_size=3 with 9-token prompt forces 3 prefill chunks before SELECT=1.
  ASSERT_NO_FATAL_FAILURE(Start(3));

  const std::string constrained_body =
      R"({"model":"fixture-text","stream":false,"max_tokens":8,"response_format":{"type":"json_object"},"messages":[{"role":"user","content":"aaaaaaaaa"}]})";
  const std::string text_body =
      R"({"model":"fixture-text","stream":false,"max_tokens":4,"response_format":{"type":"text"},"messages":[{"role":"user","content":"a"}]})";
  const int c1 = Send(constrained_body, "X-Loom-Session: c1\r\n");
  const int c2 = Send(text_body, "X-Loom-Session: c2\r\n");
  const auto r1 = Read(c1);
  const auto r2 = Read(c2);
  ASSERT_EQ(r1.find("HTTP/1.1 200"), 0u) << r1;
  EXPECT_NE(r1.find(R"("content":"{}")"), std::string::npos) << r1;
  EXPECT_NE(r1.find(R"("finish_reason":"stop")"), std::string::npos) << r1;
  ASSERT_EQ(r2.find("HTTP/1.1 200"), 0u) << r2;
  // Unconstrained peer decodes using {0:"a", 1:"{", 2:"}"} via Oracle("a", 4).
  std::string expected_text;
  for (char ch : Oracle::Complete("a", 4)) {
    expected_text.push_back(ch == 'b' ? '{' : ch == 'x' ? '}' : ch);
  }
  EXPECT_NE(r2.find("\"content\":\"" + expected_text + "\""), std::string::npos)
      << r2;
}

TEST_F(TextConstrainedServiceTest,
       EmptyMaskSentinelFailsOffendingRowWhileBatchmateSurvives) {
  // Vocab lacks '{' or whitespace, so json_object mask has 0 permitted tokens
  // and the device publishes -1. Concurrent unconstrained peer must survive.
  AllocateWithTokenizerJson(R"({
    "added_tokens":[{"id":3,"content":"#","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],
    "decoder":{"type":"ByteFallback"},
    "model":{"type":"BPE","vocab":{"a":0,"b":1,"x":2,"#":3},"merges":[]}
  })");
  ASSERT_NO_FATAL_FAILURE(Start(3));

  const std::string empty_mask_req =
      R"({"model":"fixture-text","stream":false,"max_tokens":4,"response_format":{"type":"json_object"},"messages":[{"role":"user","content":"a"}]})";
  const std::string healthy_req =
      R"({"model":"fixture-text","stream":false,"max_tokens":4,"messages":[{"role":"user","content":"a"}]})";
  const int bad_client = Send(empty_mask_req, "X-Loom-Session: bad\r\n");
  const int good_client = Send(healthy_req, "X-Loom-Session: good\r\n");
  const auto bad_resp = Read(bad_client);
  const auto good_resp = Read(good_client);

  EXPECT_EQ(bad_resp.find("HTTP/1.1 500"), 0u) << bad_resp;
  ASSERT_EQ(good_resp.find("HTTP/1.1 200"), 0u) << good_resp;
  EXPECT_NE(good_resp.find("\"content\":\"" + Oracle::Complete("a", 4) + "\""),
            std::string::npos)
      << good_resp;

  // Service and freed row remain usable for subsequent requests.
  const auto follow = Read(Send(healthy_req));
  EXPECT_EQ(follow.find("HTTP/1.1 200"), 0u) << follow;
}

TEST_F(TextConstrainedServiceTest,
       Legacy14ArgPackageRejectsJsonObject400AndServesText200) {
  const auto legacy_control =
      iree::testing::MakeTempFilePath("legacy_http_control", ".loom");
  ASSERT_NO_FATAL_FAILURE(EditNativeProvider(
      directory_ + "/control.loom", legacy_control,
      "func.def public @model_vocab_size(", "func.def @model_vocab_size("));
  ASSERT_NO_FATAL_FAILURE(EditNativeProvider(
      legacy_control, legacy_control, "func.def public @encode_epoch_masked(",
      "func.def @encode_epoch_masked("));
  AllocateWithTokenizerJson(
      R"({"added_tokens":[{"id":3,"content":"#","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],"decoder":{"type":"ByteFallback"},"model":{"type":"BPE","vocab":{"a":0,"{":1,"}":2,"#":3},"merges":[]}})",
      legacy_control);
  ASSERT_NO_FATAL_FAILURE(Start(3));

  const auto bad_resp = Read(Send(
      R"({"model":"fixture-text","stream":false,"response_format":{"type":"json_object"},"messages":[{"role":"user","content":"a"}]})"));
  EXPECT_EQ(bad_resp.find("HTTP/1.1 400"), 0u) << bad_resp;

  const auto ok_resp = Read(Send(
      R"({"model":"fixture-text","stream":false,"max_tokens":4,"response_format":{"type":"text"},"messages":[{"role":"user","content":"a"}]})"));
  EXPECT_EQ(ok_resp.find("HTTP/1.1 200"), 0u) << ok_resp;
}

TEST_F(TextConstrainedServiceTest,
       NonSpecialMarkerHijackFailsInsteadOfReturningCorruptStop) {
  // Simulate a "special": false added token or marker that passes admission
  // probe on empty response, is sampled inside JSON, and then gets hidden/
  // stripped by output_next on completion. Must fail with 500 instead of
  // returning finish_reason:"stop" with altered content.
  const auto hijack_control =
      iree::testing::MakeTempFilePath("hijack_http_control", ".loom");
  ASSERT_NO_FATAL_FAILURE(EditNativeProvider(
      directory_ + "/control.loom", hijack_control,
      "func.def public @output_next(%response: buffer, %previous: i64, %state: "
      "i64, %phase: i32) -> (i64, i64, i64, i64) {\n"
      "  %length = buffer.length %response\n"
      "  %count = index.cast %length : offset to i64\n"
      "  %content = scalar.constant 1 : i64\n"
      "  func.return %content, %previous, %count, %state : i64, i64, i64, i64\n"
      "}",
      "func.def public @output_next(%response: buffer, %previous: i64, %state: "
      "i64, %phase: i32) -> (i64, i64, i64, i64) {\n"
      "  %c0 = index.constant 0 : offset\n"
      "  %length = buffer.length %response\n"
      "  %nonempty = index.cmp ne, %length, %c0 : offset\n"
      "  %kind = scf.if %nonempty -> (i64) {\n"
      "    %hidden = scalar.constant 0 : i64\n"
      "    scf.yield %hidden : i64\n"
      "  } else {\n"
      "    %content = scalar.constant 1 : i64\n"
      "    scf.yield %content : i64\n"
      "  }\n"
      "  %count = index.cast %length : offset to i64\n"
      "  func.return %kind, %previous, %count, %state : i64, i64, i64, i64\n"
      "}"));
  AllocateWithTokenizerJson(
      R"({"added_tokens":[{"id":1,"content":"{\"k\":\"<think>\"}","special":false,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false},{"id":3,"content":"#","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],"decoder":{"type":"ByteFallback"},"model":{"type":"BPE","vocab":{"a":0,"{\"k\":\"<think>\"}":1,"x":2,"#":3},"merges":[]}})",
      hijack_control);
  ASSERT_NO_FATAL_FAILURE(Start(3));

  const auto resp = Read(Send(
      R"({"model":"fixture-text","stream":false,"max_tokens":8,"response_format":{"type":"json_object"},"messages":[{"role":"user","content":"a"}]})"));
  EXPECT_EQ(resp.find("HTTP/1.1 500"), 0u) << resp;
  EXPECT_EQ(resp.find(R"("finish_reason":"stop")"), std::string::npos) << resp;
}

static std::string BuildConstrainedControlFile(
    const std::string& base_path, const std::string& tag, bool start_thinking,
    bool with_constrained_state = true, bool buggy_post_delim_mode = false,
    bool empty_parse_tools = false,
    bool transition_with_reasoning_span = false) {
  const auto out_path = iree::testing::MakeTempFilePath(tag.c_str(), ".loom");
  std::ifstream in(base_path);
  EXPECT_TRUE(in.good());
  std::string src((std::istreambuf_iterator<char>(in)),
                  std::istreambuf_iterator<char>());
  auto replace_once = [&](const std::string& from, const std::string& to) {
    const size_t pos = src.find(from);
    EXPECT_NE(pos, std::string::npos) << from;
    if (pos != std::string::npos) {
      src.replace(pos, from.size(), to);
    }
  };
  const std::string constrained_fn = !with_constrained_state ? ""
                                     : buggy_post_delim_mode ? R"(

func.def public @chat_constrained_state(%state: i64) -> (i32, buffer, buffer) {
  %c1_i64 = scalar.constant 1 : i64
  %c2_i64 = scalar.constant 2 : i64
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %delim = buffer.constant utf8("</think>") : buffer
  %tool = buffer.constant utf8("<tool_call>") : buffer
  %empty = buffer.constant utf8("") : buffer
  %is_think = scalar.cmpi eq, %state, %c1_i64 : i64
  %is_post = scalar.cmpi eq, %state, %c2_i64 : i64
  %reasoning = scalar.ori %is_think, %is_post : i1
  %mode = scf.select %reasoning, %c0_i32, %c1_i32 : i32
  %out_d = scf.select %reasoning, %delim, %empty : buffer
  %out_t = scf.select %reasoning, %empty, %tool : buffer
  func.return %mode, %out_d, %out_t : i32, buffer, buffer
})"
                                                             : R"(

func.def public @chat_constrained_state(%state: i64) -> (i32, buffer, buffer) {
  %c1_i64 = scalar.constant 1 : i64
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %delim = buffer.constant utf8("</think>") : buffer
  %tool = buffer.constant utf8("<tool_call>") : buffer
  %empty = buffer.constant utf8("") : buffer
  %is_think = scalar.cmpi eq, %state, %c1_i64 : i64
  %mode = scf.select %is_think, %c0_i32, %c1_i32 : i32
  %out_d = scf.select %is_think, %delim, %empty : buffer
  %out_t = scf.select %is_think, %empty, %tool : buffer
  func.return %mode, %out_d, %out_t : i32, buffer, buffer
})";
  replace_once(
      R"(func.def public @chat_reasoning() -> (i32, i32, i32) {
  %c0 = scalar.constant 0 : i32
  func.return %c0, %c0, %c0 : i32, i32, i32
})",
      R"(func.def public @chat_reasoning() -> (i32, i32, i32) {
  %c1 = scalar.constant 1 : i32
  %c0 = scalar.constant 0 : i32
  func.return %c1, %c0, %c0 : i32, i32, i32
})" + constrained_fn);
  if (start_thinking) {
    replace_once(
        R"(func.def public @chat_end(%state: i64) -> (buffer, i64) {
  %empty = buffer.constant utf8("") : buffer
  func.return %empty, %state : buffer, i64
})",
        R"(func.def public @chat_end(%state: i64) -> (buffer, i64) {
  %empty = buffer.constant utf8("") : buffer
  %c1 = scalar.constant 1 : i64
  func.return %empty, %c1 : buffer, i64
})");
  }
  replace_once(
      R"(func.def public @render_tool(%name: buffer, %arguments: buffer, %ordinal: i64) -> (buffer, i64) {
  %c0 = scalar.constant 0 : i32
  %c0_i64 = scalar.constant 0 : i64
  %error = buffer.constant utf8("text fixture accepts a/b/x messages without tools, reasoning or model options") : buffer
  func.call @require(%c0, %error) : (i32, buffer)
  %empty = buffer.constant utf8("") : buffer
  func.return %empty, %c0_i64 : buffer, i64
})",
      R"(func.def public @render_tool(%name: buffer, %arguments: buffer, %ordinal: i64) -> (buffer, i64) {
  %c0_i64 = scalar.constant 0 : i64
  %empty = buffer.constant utf8("") : buffer
  func.return %empty, %c0_i64 : buffer, i64
})");
  if (!empty_parse_tools) {
    replace_once(
        R"(func.def public @parse_tools(%schemas: buffer, %response: buffer, %truncated: i64) -> (buffer) {
  %empty = buffer.constant utf8("[]") : buffer
  func.return %empty : buffer
})",
        R"(func.def public @parse_tools(%schemas: buffer, %response: buffer, %truncated: i64) -> (buffer) {
  %c0 = index.constant 0 : offset
  %len = buffer.length %response
  %nonempty = index.cmp ne, %len, %c0 : offset
  %calls = buffer.constant utf8("[{\"type\":\"function\",\"function\":{\"name\":\"fn\",\"arguments\":\"{}\"}}]") : buffer
  %empty = buffer.constant utf8("[]") : buffer
  %is_tool = scf.if %nonempty -> (i1) {
    %b0 = buffer.load.i8.u %response[%c0]
    %lt = scalar.constant 60 : i32
    %eq = scalar.cmpi eq, %b0, %lt : i32
    scf.yield %eq : i1
  } else {
    %false = scalar.constant false : i1
    scf.yield %false : i1
  }
  %out = scf.select %is_tool, %calls, %empty : buffer
  func.return %out : buffer
})");
  }
  replace_once(
      R"(func.def public @output_next(%response: buffer, %previous: i64, %state: i64, %phase: i32) -> (i64, i64, i64, i64) {
  %length = buffer.length %response
  %count = index.cast %length : offset to i64
  %content = scalar.constant 1 : i64
  func.return %content, %previous, %count, %state : i64, i64, i64, i64
})",
      transition_with_reasoning_span
          ? R"(func.def public @output_next(%response: buffer, %previous: i64, %state: i64, %phase: i32) -> (i64, i64, i64, i64) {
  %c0 = scalar.constant 0 : i64
  %c1 = scalar.constant 1 : i64
  %c2 = scalar.constant 2 : i64
  %c8 = scalar.constant 8 : i64
  %c9 = scalar.constant 9 : i64
  %length_off = buffer.length %response
  %length = index.cast %length_off : offset to i64
  %avail = scalar.cmpi ult, %previous, %length : i64
  %is_think = scalar.cmpi eq, %state, %c1 : i64
  %is_delim_consume = scalar.cmpi eq, %state, %c2 : i64
  %kind, %begin, %end, %next = scf.if %avail -> (i64, i64, i64, i64) {
    %prev_s = scalar.assume %previous [range(%previous, 0, 9223372036854775807)] : i64
    %pos = index.cast %prev_s : i64 to offset
    %b0 = buffer.load.i8.u %response[%pos]
    %lt = scalar.constant 60 : i32
    %starts_lt = scalar.cmpi eq, %b0, %lt : i32
    %rem = scalar.subi %length, %previous : i64
    %rk, %rb, %re, %rn = scf.if %is_think -> (i64, i64, i64, i64) {
      %has9 = scalar.cmpi uge, %rem, %c9 : i64
      %emit_and_transition = scf.if %has9 -> (i64) {
        %e1 = scalar.addi %previous, %c1 : i64
        scf.yield %e1 : i64
      } else {
        scf.yield %previous : i64
      }
      %next_s = scf.select %has9, %c2, %c1 : i64
      scf.yield %c2, %previous, %emit_and_transition, %next_s : i64, i64, i64, i64
    } else {
      %ck, %cb, %ce, %cn = scf.if %is_delim_consume -> (i64, i64, i64, i64) {
        %d_end = scalar.addi %previous, %c8 : i64
        scf.yield %c0, %previous, %d_end, %c0 : i64, i64, i64, i64
      } else {
        %out_e = scf.select %starts_lt, %previous, %length : i64
        scf.yield %c1, %previous, %out_e, %c0 : i64, i64, i64, i64
      }
      scf.yield %ck, %cb, %ce, %cn : i64, i64, i64, i64
    }
    scf.yield %rk, %rb, %re, %rn : i64, i64, i64, i64
  } else {
    %k_idle = scf.select %is_think, %c2, %c1 : i64
    scf.yield %k_idle, %previous, %previous, %state : i64, i64, i64, i64
  }
  func.return %kind, %begin, %end, %next : i64, i64, i64, i64
})"
          : R"(func.def public @output_next(%response: buffer, %previous: i64, %state: i64, %phase: i32) -> (i64, i64, i64, i64) {
  %c0 = scalar.constant 0 : i64
  %c1 = scalar.constant 1 : i64
  %c2 = scalar.constant 2 : i64
  %c8 = scalar.constant 8 : i64
  %length_off = buffer.length %response
  %length = index.cast %length_off : offset to i64
  %avail = scalar.cmpi ult, %previous, %length : i64
  %is_think = scalar.cmpi eq, %state, %c1 : i64
  %kind, %begin, %end, %next = scf.if %avail -> (i64, i64, i64, i64) {
    %prev_s = scalar.assume %previous [range(%previous, 0, 9223372036854775807)] : i64
    %pos = index.cast %prev_s : i64 to offset
    %b0 = buffer.load.i8.u %response[%pos]
    %lt = scalar.constant 60 : i32
    %starts_lt = scalar.cmpi eq, %b0, %lt : i32
    %rem = scalar.subi %length, %previous : i64
    %rk, %rb, %re, %rn = scf.if %is_think -> (i64, i64, i64, i64) {
      %has8 = scalar.cmpi uge, %rem, %c8 : i64
      %close = scalar.andi %starts_lt, %has8 : i1
      %close_end = scalar.addi %previous, %c8 : i64
      %one_step = scalar.addi %previous, %c1 : i64
      %ok_k = scf.select %close, %c0, %c2 : i64
      %partial_e = scf.select %starts_lt, %previous, %one_step : i64
      %wait_e = scf.select %close, %close_end, %partial_e : i64
      %ok_n = scf.select %close, %c2, %c1 : i64
      scf.yield %ok_k, %previous, %wait_e, %ok_n : i64, i64, i64, i64
    } else {
      %out_e = scf.select %starts_lt, %previous, %length : i64
      scf.yield %c1, %previous, %out_e, %c0 : i64, i64, i64, i64
    }
    scf.yield %rk, %rb, %re, %rn : i64, i64, i64, i64
  } else {
    %k_idle = scf.select %is_think, %c2, %c1 : i64
    scf.yield %k_idle, %previous, %previous, %state : i64, i64, i64, i64
  }
  func.return %kind, %begin, %end, %next : i64, i64, i64, i64
})");
  std::ofstream out(out_path);
  out << src;
  out.close();
  EXPECT_TRUE(out.good());
  return out_path;
}

TEST_F(TextConstrainedServiceTest,
       ReasoningTransitionStreamingNonStreamingAndLengthInsideThink) {
  const std::string ctrl = BuildConstrainedControlFile(
      directory_ + "/control.loom", "think_ctrl", /*start_thinking=*/true);
  // Prompt "aaaaaa" -> Oracle predicts 0 ("a"), then 2 ("</think>"), then
  // grammar forces 1 ("{\"x\":1}") and 3 ("#").
  AllocateWithTokenizerJson(
      R"({"added_tokens":[{"id":3,"content":"#","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],"decoder":{"type":"ByteFallback"},"model":{"type":"BPE","vocab":{"a":0,"{\"x\":1}":1,"</think>":2,"#":3},"merges":[]}})",
      ctrl);
  ASSERT_NO_FATAL_FAILURE(Start(3));

  const std::string schema_rf =
      R"("response_format":{"type":"json_schema","json_schema":{"name":"kv","strict":true,"schema":{"type":"object","properties":{"x":{"type":"integer","minimum":1,"maximum":1}},"required":["x"],"additionalProperties":false}}})";
  for (bool streaming : {false, true}) {
    SCOPED_TRACE(streaming);
    const std::string body =
        std::string(R"({"model":"fixture-text","stream":)") +
        (streaming ? "true" : "false") + R"(,"max_tokens":8,)" + schema_rf +
        R"(,"messages":[{"role":"user","content":"aaaaaa"}]})";
    const auto resp = Read(Send(body));
    ASSERT_EQ(resp.find("HTTP/1.1 200"), 0u) << resp;
    EXPECT_NE(resp.find(R"("finish_reason":"stop")"), std::string::npos)
        << resp;
    if (streaming) {
      EXPECT_EQ(StreamContent(resp), "{\"x\":1}");
      EXPECT_NE(resp.find(R"("reasoning_content":"a")"), std::string::npos)
          << resp;
    } else {
      EXPECT_NE(resp.find(R"("content":"{\"x\":1}")"), std::string::npos)
          << resp;
      EXPECT_NE(resp.find(R"("reasoning_content":"a")"), std::string::npos)
          << resp;
    }

    // max_tokens=1 stops inside <think> -> finish_reason="length", empty
    // content.
    const std::string len_body =
        std::string(R"({"model":"fixture-text","stream":)") +
        (streaming ? "true" : "false") + R"(,"max_tokens":1,)" + schema_rf +
        R"(,"messages":[{"role":"user","content":"aaaaaa"}]})";
    const auto len_resp = Read(Send(len_body));
    ASSERT_EQ(len_resp.find("HTTP/1.1 200"), 0u) << len_resp;
    EXPECT_NE(len_resp.find(R"("finish_reason":"length")"), std::string::npos)
        << len_resp;
    if (streaming) {
      EXPECT_EQ(StreamContent(len_resp), "");
    } else {
      EXPECT_NE(len_resp.find(R"("content":"")"), std::string::npos)
          << len_resp;
    }
  }
}

TEST_F(TextConstrainedServiceTest, ReasoningDelimiterBlocksMergedTailToken) {
  const std::string ctrl = BuildConstrainedControlFile(
      directory_ + "/control.loom", "delim_ctrl", /*start_thinking=*/true);
  // Prompt "a" -> Oracle prefers token 1 ("</think>Here"), which must be
  // masked during mode == REASONING so "Here" is never emitted.
  AllocateWithTokenizerJson(
      R"({"added_tokens":[{"id":3,"content":"#","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],"decoder":{"type":"ByteFallback"},"model":{"type":"BPE","vocab":{"a":0,"</think>Here":1,"</think>":2,"#":3},"merges":[]}})",
      ctrl);
  ASSERT_NO_FATAL_FAILURE(Start(3));

  const auto resp = Read(Send(
      R"({"model":"fixture-text","stream":false,"max_tokens":1,"response_format":{"type":"json_object"},"messages":[{"role":"user","content":"a"}]})"));
  ASSERT_EQ(resp.find("HTTP/1.1 200"), 0u) << resp;
  EXPECT_EQ(resp.find("Here"), std::string::npos) << resp;
}

TEST_F(TextConstrainedServiceTest, ToolsAutoAndRequiredCoexistWithJsonSchema) {
  const std::string ctrl = BuildConstrainedControlFile(
      directory_ + "/control.loom", "tools_ctrl", /*start_thinking=*/false);
  // Prompt "xxxxxxxxx" (+1 tool '#' prefix) -> Oracle predicts 1
  // ("<tool_call>"), then 3 (EOS).
  AllocateWithTokenizerJson(
      R"({"added_tokens":[{"id":3,"content":"#","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],"decoder":{"type":"ByteFallback"},"model":{"type":"BPE","vocab":{"{\"x\":1}":0,"<tool_call>":1,"x":2,"#":3},"merges":[]}})",
      ctrl);
  ASSERT_NO_FATAL_FAILURE(Start(3));

  const std::string tools_json =
      R"("tools":[{"type":"function","function":{"name":"fn","parameters":{"type":"object"}}}])";
  const std::string rf_json =
      R"("response_format":{"type":"json_schema","json_schema":{"name":"kv","strict":true,"schema":{"type":"object","properties":{"x":{"type":"integer","minimum":1,"maximum":1}},"required":["x"],"additionalProperties":false}}})";

  // tool_choice:"auto" allows "<tool_call>" -> transitions to UNMASKED tool
  // parsing -> finish_reason:"tool_calls".
  const auto auto_tool_resp =
      Read(Send(R"({"model":"fixture-text","stream":false,"max_tokens":8,)" +
                tools_json + R"(,"tool_choice":"auto",)" + rf_json +
                R"(,"messages":[{"role":"user","content":"xxxxxxxxx"}]})"));
  ASSERT_EQ(auto_tool_resp.find("HTTP/1.1 200"), 0u) << auto_tool_resp;
  EXPECT_NE(auto_tool_resp.find(R"("finish_reason":"tool_calls")"),
            std::string::npos)
      << auto_tool_resp;
  EXPECT_NE(auto_tool_resp.find(R"("function":{"name":"fn")"),
            std::string::npos)
      << auto_tool_resp;

  // tool_choice:"none" blocks "<tool_call>" and forces token 0 ("{\"x\":1}")
  // + EOS -> finish_reason:"stop".
  const auto none_resp =
      Read(Send(R"({"model":"fixture-text","stream":false,"max_tokens":8,)" +
                tools_json + R"(,"tool_choice":"none",)" + rf_json +
                R"(,"messages":[{"role":"user","content":"xxxxxxxxx"}]})"));
  ASSERT_EQ(none_resp.find("HTTP/1.1 200"), 0u) << none_resp;
  EXPECT_NE(none_resp.find(R"("finish_reason":"stop")"), std::string::npos)
      << none_resp;
  EXPECT_NE(none_resp.find(R"("content":"{\"x\":1}")"), std::string::npos)
      << none_resp;

  // tool_choice:"required" compile-checks the schema and forces tool_prefix
  // (bad schema -> 400).
  const auto req_tool_resp =
      Read(Send(R"({"model":"fixture-text","stream":false,"max_tokens":8,)" +
                tools_json + R"(,"tool_choice":"required",)" + rf_json +
                R"(,"messages":[{"role":"user","content":"xxxxxxxxx"}]})"));
  ASSERT_EQ(req_tool_resp.find("HTTP/1.1 200"), 0u) << req_tool_resp;
  EXPECT_NE(req_tool_resp.find(R"("finish_reason":"tool_calls")"),
            std::string::npos)
      << req_tool_resp;
  const auto req_bad_resp = Read(Send(
      R"({"model":"fixture-text","stream":false,)" + tools_json +
      R"(,"tool_choice":"required","response_format":{"type":"json_schema","json_schema":{"name":"kv","schema":false}},"messages":[{"role":"user","content":"xxxxxxxxx"}]})"));
  EXPECT_EQ(req_bad_resp.find("HTTP/1.1 400"), 0u) << req_bad_resp;
}

TEST_F(TextConstrainedServiceTest,
       WithoutConstrainedStateThinkingRejectsJsonSchema400) {
  const std::string ctrl = BuildConstrainedControlFile(
      directory_ + "/control.loom", "no_cs_ctrl",
      /*start_thinking=*/true, /*with_constrained_state=*/false);
  AllocateWithTokenizerJson(
      R"({"added_tokens":[{"id":3,"content":"#","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],"decoder":{"type":"ByteFallback"},"model":{"type":"BPE","vocab":{"a":0,"{\"x\":1}":1,"</think>":2,"#":3},"merges":[]}})",
      ctrl);
  ASSERT_NO_FATAL_FAILURE(Start(3));

  const auto bad_resp = Read(Send(
      R"({"model":"fixture-text","stream":false,"max_tokens":4,"enable_thinking":true,"response_format":{"type":"json_schema","json_schema":{"name":"kv","schema":{"type":"object"}}},"messages":[{"role":"user","content":"a"}]})"));
  EXPECT_EQ(bad_resp.find("HTTP/1.1 400"), 0u) << bad_resp;
  EXPECT_NE(bad_resp.find("disable thinking"), std::string::npos) << bad_resp;
}

TEST_F(TextConstrainedServiceTest, ToolsAutoChoosingJsonEnforcesSchemaAndStop) {
  const std::string ctrl = BuildConstrainedControlFile(
      directory_ + "/control.loom", "tools_json_ctrl", false);
  // Prompt "xxxxxxxxx" (+1 tool '#' prefix) -> Oracle prefers 1 ("{\"x\":1}")
  // over 0 ("<tool_call>") at step 0, then 3 (EOS) at step 1.
  AllocateWithTokenizerJson(
      R"({"added_tokens":[{"id":3,"content":"#","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],"decoder":{"type":"ByteFallback"},"model":{"type":"BPE","vocab":{"<tool_call>":0,"{\"x\":1}":1,"x":2,"#":3},"merges":[]}})",
      ctrl);
  ASSERT_NO_FATAL_FAILURE(Start(3));

  const auto resp = Read(Send(
      R"({"model":"fixture-text","stream":false,"max_tokens":8,"tools":[{"type":"function","function":{"name":"fn","parameters":{"type":"object"}}}],"tool_choice":"auto","response_format":{"type":"json_schema","json_schema":{"name":"kv","strict":true,"schema":{"type":"object","properties":{"x":{"type":"integer","minimum":1,"maximum":1}},"required":["x"],"additionalProperties":false}}},"messages":[{"role":"user","content":"xxxxxxxxx"}]})"));
  ASSERT_EQ(resp.find("HTTP/1.1 200"), 0u) << resp;
  EXPECT_NE(resp.find(R"("finish_reason":"stop")"), std::string::npos) << resp;
  EXPECT_NE(resp.find(R"("content":"{\"x\":1}")"), std::string::npos) << resp;

  // Under tool_choice:"required" or named function selection, JSON token 1
  // must be masked out so Oracle is forced to pick token 0 ("<tool_call>").
  for (const char* tool_choice :
       {R"("required")", R"({"type":"function","function":{"name":"fn"}})"}) {
    SCOPED_TRACE(tool_choice);
    const std::string req =
        std::string(
            R"({"model":"fixture-text","stream":false,"max_tokens":8,)") +
        R"("tools":[{"type":"function","function":{"name":"fn","parameters":{"type":"object"}}}],"tool_choice":)" +
        tool_choice +
        R"(,"response_format":{"type":"json_schema","json_schema":{"name":"kv","strict":true,"schema":{"type":"object","properties":{"x":{"type":"integer","minimum":1,"maximum":1}},"required":["x"],"additionalProperties":false}}},"messages":[{"role":"user","content":"xxxxxxxxx"}]})";
    const auto req_resp = Read(Send(req));
    ASSERT_EQ(req_resp.find("HTTP/1.1 200"), 0u) << req_resp;
    EXPECT_NE(req_resp.find(R"("finish_reason":"tool_calls")"),
              std::string::npos)
        << req_resp;
    EXPECT_NE(req_resp.find(R"("function":{"name":"fn")"), std::string::npos)
        << req_resp;
  }
}

TEST_F(TextConstrainedServiceTest, SpecialClosingDelimiterFailsModelAllocate) {
  const std::string ctrl = BuildConstrainedControlFile(
      directory_ + "/control.loom", "special_delim_ctrl",
      /*start_thinking=*/true);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      AllocateWithTokenizerJsonStatus(
          R"({"added_tokens":[{"id":2,"content":"</think>","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false},{"id":3,"content":"#","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],"decoder":{"type":"ByteFallback"},"model":{"type":"BPE","vocab":{"a":0,"{\"x\":1}":1,"</think>":2,"#":3},"merges":[]}})",
          ctrl));
}

TEST_F(TextConstrainedServiceTest, PostDelimiterReasoningModeFailsClosed500) {
  const std::string ctrl = BuildConstrainedControlFile(
      directory_ + "/control.loom", "buggy_post_delim_ctrl",
      /*start_thinking=*/true, /*with_constrained_state=*/true,
      /*buggy_post_delim_mode=*/true);
  // Prompt "aaaaaa" -> Oracle emits 0 ("a") then 2 ("</think>"), transitioning
  // state to 2 where buggy control still reports mode == REASONING.
  AllocateWithTokenizerJson(
      R"({"added_tokens":[{"id":3,"content":"#","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],"decoder":{"type":"ByteFallback"},"model":{"type":"BPE","vocab":{"a":0,"{\"x\":1}":1,"</think>":2,"#":3},"merges":[]}})",
      ctrl);
  ASSERT_NO_FATAL_FAILURE(Start(3));

  const int bad_client = Send(
      R"({"model":"fixture-text","stream":false,"max_tokens":8,"response_format":{"type":"json_schema","json_schema":{"name":"kv","strict":true,"schema":{"type":"object","properties":{"x":{"type":"integer","minimum":1,"maximum":1}},"required":["x"],"additionalProperties":false}}},"messages":[{"role":"user","content":"aaaaaa"}]})");
  const int good_client = Send(
      R"({"model":"fixture-text","stream":false,"max_tokens":1,"messages":[{"role":"user","content":"a"}]})");
  const auto resp = Read(bad_client);
  const auto good_resp = Read(good_client);
  EXPECT_EQ(resp.find("HTTP/1.1 500"), 0u) << resp;
  EXPECT_EQ(resp.find(R"("finish_reason":"stop")"), std::string::npos) << resp;
  ASSERT_EQ(good_resp.find("HTTP/1.1 200"), 0u) << good_resp;
  EXPECT_NE(good_resp.find(R"("finish_reason":"length")"), std::string::npos)
      << good_resp;
}

TEST_F(TextConstrainedServiceTest,
       ToolPrefixWithEmptyParsedToolsFailsClosed500) {
  const std::string ctrl = BuildConstrainedControlFile(
      directory_ + "/control.loom", "empty_tools_ctrl",
      /*start_thinking=*/false, /*with_constrained_state=*/true,
      /*buggy_post_delim_mode=*/false, /*empty_parse_tools=*/true);
  // Prompt "xxxxxxxxx" -> Oracle predicts 1 ("<tool_call>") then 3 (EOS),
  // leaving UNMASKED tool parsing with 0 parsed tool calls.
  AllocateWithTokenizerJson(
      R"({"added_tokens":[{"id":3,"content":"#","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],"decoder":{"type":"ByteFallback"},"model":{"type":"BPE","vocab":{"{\"x\":1}":0,"<tool_call>":1,"x":2,"#":3},"merges":[]}})",
      ctrl);
  ASSERT_NO_FATAL_FAILURE(Start(3));

  const auto resp = Read(Send(
      R"({"model":"fixture-text","stream":false,"max_tokens":8,"tools":[{"type":"function","function":{"name":"fn","parameters":{"type":"object"}}}],"tool_choice":"auto","response_format":{"type":"json_object"},"messages":[{"role":"user","content":"xxxxxxxxx"}]})"));
  EXPECT_EQ(resp.find("HTTP/1.1 500"), 0u) << resp;
  EXPECT_EQ(resp.find(R"("finish_reason":"stop")"), std::string::npos) << resp;
}

TEST_F(TextConstrainedServiceTest,
       ReasoningFinalSpanAndTransitionInSameOutputNextCall) {
  const std::string ctrl = BuildConstrainedControlFile(
      directory_ + "/control.loom", "think_span_trans_ctrl",
      /*start_thinking=*/true, /*with_constrained_state=*/true,
      /*buggy_post_delim_mode=*/false, /*empty_parse_tools=*/false,
      /*transition_with_reasoning_span=*/true);
  AllocateWithTokenizerJson(
      R"({"added_tokens":[{"id":3,"content":"#","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],"decoder":{"type":"ByteFallback"},"model":{"type":"BPE","vocab":{"a":0,"{\"x\":1}":1,"</think>":2,"#":3},"merges":[]}})",
      ctrl);
  ASSERT_NO_FATAL_FAILURE(Start(3));

  for (bool streaming : {false, true}) {
    SCOPED_TRACE(streaming);
    const std::string body =
        std::string(R"({"model":"fixture-text","stream":)") +
        (streaming ? "true" : "false") +
        R"(,"max_tokens":8,"response_format":{"type":"json_schema","json_schema":{"name":"kv","strict":true,"schema":{"type":"object","properties":{"x":{"type":"integer","minimum":1,"maximum":1}},"required":["x"],"additionalProperties":false}}},"messages":[{"role":"user","content":"aaaaaa"}]})";
    const auto resp = Read(Send(body));
    ASSERT_EQ(resp.find("HTTP/1.1 200"), 0u) << resp;
    EXPECT_NE(resp.find(R"("finish_reason":"stop")"), std::string::npos)
        << resp;
    if (streaming) {
      EXPECT_EQ(StreamContent(resp), "{\"x\":1}");
      EXPECT_NE(resp.find(R"("reasoning_content":"a")"), std::string::npos)
          << resp;
    } else {
      EXPECT_NE(resp.find(R"("content":"{\"x\":1}")"), std::string::npos)
          << resp;
      EXPECT_NE(resp.find(R"("reasoning_content":"a")"), std::string::npos)
          << resp;
    }
  }
}

}  // namespace
