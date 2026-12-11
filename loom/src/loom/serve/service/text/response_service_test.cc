// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <atomic>
#include <thread>

#include "iree/vm/test_allocator.h"
#include "loom/serve/service/text/service_test_fixture.h"
#include "loom/serve/service/text/session.h"
#include "loom/serve/service/text/stream.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::SourceTextServiceTest;

class OwnerFailingAllocator {
 public:
  OwnerFailingAllocator() : owner_(std::this_thread::get_id()) {}

  iree_allocator_t allocator() { return {this, Control}; }

  void FailNextOwnerAllocation() { armed_.store(true); }

  bool armed() const { return armed_.load(); }

 private:
  static iree_status_t Control(void* self, iree_allocator_command_t command,
                               const void* parameters, void** inout_pointer) {
    auto* allocator = static_cast<OwnerFailingAllocator*>(self);
    const bool allocating = command == IREE_ALLOCATOR_COMMAND_MALLOC ||
                            command == IREE_ALLOCATOR_COMMAND_CALLOC ||
                            command == IREE_ALLOCATOR_COMMAND_REALLOC;
    if (allocating && std::this_thread::get_id() == allocator->owner_ &&
        allocator->armed_.exchange(false)) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "text response allocation witness");
    }
    return allocator->delegate_.ctl(allocator->delegate_.self, command,
                                    parameters, inout_pointer);
  }

  // Serialized service owner selected by the test fixture.
  std::thread::id owner_;
  // One owner-thread allocation is rejected after explicit arming.
  std::atomic<bool> armed_{false};
  // Real storage owner for every allocation not selected by the witness.
  iree_allocator_t delegate_ = iree_allocator_system();
};

class TextRequestFailureServiceTest : public SourceTextServiceTest {};

TEST_F(TextRequestFailureServiceTest,
       ResponseBeginFailureDoesNotStopPeerOrSubsequentRequests) {
  OwnerFailingAllocator allocator;
  auto options = ServiceOptions();
  loom_serve_text_service_t* value = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(
      model_, &options, nullptr, allocator.allocator(), &value));
  const auto destroy = [](loom_serve_text_service_t* service) {
    loom_serve_text_service_free(service, IREE_STATUS_OK);
  };
  std::unique_ptr<loom_serve_text_service_t, decltype(destroy)> service(
      value, destroy);
  const auto interface = loom_serve_text_service_interface(value);
  Observe(interface);
  auto idle = [&] {
    return !interface.runtime.vtable->is_pending(interface.runtime.self) &&
           !interface.runtime.vtable->is_active(interface.runtime.self) &&
           !interface.snapshot(interface.runtime.self).queued_requests;
  };

  const std::string first_prompt = "abxa";
  const std::string peer_prompt = "bax";
  const int failed = Send(Request(Message("user", first_prompt), 2));
  const int peer = Send(Request(Message("user", peer_prompt), 2));
  loom_serve_http_claim_t* claim = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(failed, interface, &claim));
  ASSERT_NO_FATAL_FAILURE(Accept(peer, interface, &claim));
  allocator.FailNextOwnerAllocation();
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, idle));

  EXPECT_FALSE(allocator.armed());
  EXPECT_TRUE(Read(failed, /*allow_empty=*/true).empty());
  EXPECT_EQ(Content(Read(peer)), Oracle::Complete(peer_prompt, 2));
  EXPECT_EQ(interface.telemetry.counters->failed, 1u);
  EXPECT_EQ(interface.telemetry.counters->completed, 1u);

  const std::string subsequent_prompt = "xab";
  const int subsequent = Send(Request(Message("user", subsequent_prompt), 2));
  ASSERT_NO_FATAL_FAILURE(Accept(subsequent, interface, &claim));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, idle));
  EXPECT_EQ(Content(Read(subsequent)), Oracle::Complete(subsequent_prompt, 2));
  EXPECT_EQ(interface.telemetry.counters->failed, 1u);
  EXPECT_EQ(interface.telemetry.counters->completed, 2u);
  interface.runtime.vtable->set_observer(interface.runtime.self, {});
}

TEST_F(TextRequestFailureServiceTest,
       RejectionEncodingFailuresDoNotStopPeerOrSubsequentRequests) {
  OwnerFailingAllocator allocator;
  auto options = ServiceOptions();
  loom_serve_text_service_t* value = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(
      model_, &options, nullptr, allocator.allocator(), &value));
  const auto destroy = [](loom_serve_text_service_t* service) {
    loom_serve_text_service_free(service, IREE_STATUS_OK);
  };
  std::unique_ptr<loom_serve_text_service_t, decltype(destroy)> service(
      value, destroy);
  const auto interface = loom_serve_text_service_interface(value);
  Observe(interface);
  auto idle = [&] {
    return !interface.runtime.vtable->is_pending(interface.runtime.self) &&
           !interface.runtime.vtable->is_active(interface.runtime.self) &&
           !interface.snapshot(interface.runtime.self).queued_requests;
  };

  const std::string peer_prompt = "bax";
  const int rejected = Send("{");
  const int peer = Send(Request(Message("user", peer_prompt), 2));
  loom_serve_http_claim_t* claim = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(rejected, interface, &claim));
  ASSERT_NO_FATAL_FAILURE(Accept(peer, interface, &claim));
  allocator.FailNextOwnerAllocation();
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, idle));

  EXPECT_FALSE(allocator.armed());
  EXPECT_TRUE(Read(rejected, /*allow_empty=*/true).empty());
  EXPECT_EQ(Content(Read(peer)), Oracle::Complete(peer_prompt, 2));
  EXPECT_EQ(interface.telemetry.counters->rejected, 1u);
  EXPECT_EQ(interface.telemetry.counters->completed, 1u);

  const int invalid_route = Send("{}", "", "/invalid");
  allocator.FailNextOwnerAllocation();
  ASSERT_NO_FATAL_FAILURE(Accept(invalid_route, interface, &claim));
  EXPECT_FALSE(allocator.armed());
  EXPECT_TRUE(Read(invalid_route, /*allow_empty=*/true).empty());
  EXPECT_EQ(interface.telemetry.counters->rejected, 2u);
  EXPECT_EQ(interface.telemetry.counters->completed, 1u);

  const std::string subsequent_prompt = "xab";
  const int subsequent = Send(Request(Message("user", subsequent_prompt), 2));
  ASSERT_NO_FATAL_FAILURE(Accept(subsequent, interface, &claim));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, idle));
  EXPECT_EQ(Content(Read(subsequent)), Oracle::Complete(subsequent_prompt, 2));
  EXPECT_EQ(interface.telemetry.counters->rejected, 2u);
  EXPECT_EQ(interface.telemetry.counters->completed, 2u);
  interface.runtime.vtable->set_observer(interface.runtime.self, {});
}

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
    const auto consumer = session_.request.consumer;
    loom_serve_text_session_deinitialize(&session_);
    if (consumer.self) {
      consumer.vtable->end(consumer.self, false, IREE_STATUS_CANCELLED);
    }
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
  // Fails only growth of the session's already-initialized response builder.
  iree::vm::testing::CountingAllocator response_allocator_{1};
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

TEST_P(TextResponseServiceTest, GrowthFailureCannotPublishPartialSuccess) {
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
  auto status = loom_serve_text_stream_allocate(
      IREE_SV("fixture-text"), &request, host_allocator_, &stream_,
      &session_.request.consumer);
  iree_string_builder_deinitialize(&request.body);
  IREE_ASSERT_OK(status);
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      loom_serve_text_model_chat_policy(model_), IREE_SV("fixture-text"),
      iree_string_builder_view(&loom_serve_text_stream_request(stream_)->body),
      1, 9, host_allocator_, &session_.request.chat));
  loom_serve_text_input_t input = {};
  IREE_ASSERT_OK(loom_serve_text_input_prepare(
      &session_.request.chat, {}, false,
      loom_serve_text_model_context_capacity(model_), &input,
      input_allocator_.allocator()));
  session_.request.input.storage = input.token_storage;
  session_.request.input.count = input.count;
  input.token_storage = nullptr;
  loom_serve_text_input_deinitialize(&input, input_allocator_.allocator());
  EXPECT_EQ(input_allocator_.free_count() + 1,
            input_allocator_.allocation_count());
  IREE_ASSERT_OK(loom_serve_text_session_begin(&session_, tokenizer,
                                               IREE_SV("fixture-text")));
  // Only the output storage allocator fails. The source policy and consumer
  // remain usable to translate and publish the actual terminal failure.
  session_.response.allocator = response_allocator_.allocator();
  const int32_t tokens[9] = {};
  loom_serve_text_session_append_tokens(
      &session_, IREE_SV("fixture-text"), IREE_ARRAYSIZE(tokens), tokens,
      &scratch_, &calls_, &completion_scratch_, host_allocator_);
  EXPECT_EQ(response_allocator_.allocation_count(), 1u);
  EXPECT_GT(iree_string_builder_size(&session_.response), 0u);
  EXPECT_FALSE(session_.completion.reusable);
  EXPECT_FALSE(session_.request.publication.pending);
  EXPECT_STREQ(session_.request.finish_reason, "error");
  bool ready = false, progress = false;
  const auto consumer = session_.request.consumer;
  IREE_ASSERT_OK(consumer.vtable->publish(consumer.self, &ready, &progress));
  loom_serve_text_session_release_request(&session_);
  EXPECT_EQ(session_.request.input.storage, nullptr);
  EXPECT_EQ(input_allocator_.free_count(), input_allocator_.allocation_count());
  consumer.vtable->end(consumer.self, true, IREE_STATUS_OK);
  const auto* block = loom_serve_text_stream_peek(stream_);
  ASSERT_NE(block, nullptr);
  EXPECT_EQ(loom_serve_text_stream_block_count(block), 0u);
  loom_serve_text_stream_consume(stream_);
  EXPECT_TRUE(loom_serve_text_stream_is_complete(stream_));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        loom_serve_text_stream_status(stream_));
  EXPECT_EQ(loom_serve_text_stream_result(stream_), nullptr);
}

INSTANTIATE_TEST_SUITE_P(DecodedBytes, TextResponseServiceTest,
                         ::testing::Values(8193, 65535));

class TextConstrainedServiceTest : public SourceTextServiceTest {
 protected:
  bool NeedsStandaloneModel() const override { return false; }

  void AllocateWithTokenizerJson(const std::string& json_contents,
                                 const std::string& control_override = "") {
    tokenizer_path_ =
        iree::testing::MakeTempFilePath("constrained_tok", ".json");
    std::ofstream out(tokenizer_path_);
    out << json_contents;
    out.close();
    ASSERT_TRUE(out.good());
    auto options = ModelOptions();
    options.tokenizer_path = iree_make_cstring_view(tokenizer_path_.c_str());
    if (!control_override.empty()) {
      options.sources.control =
          iree_make_cstring_view(control_override.c_str());
    }
    IREE_ASSERT_OK(loom_serve_text_model_allocate(
        device_, storage_owner_, &options, host_allocator_, &model_));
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

}  // namespace
