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

}  // namespace
