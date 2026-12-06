// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/decoder/byte_level.h"
#include "iree/tokenizer/tokenizer.h"
#include "iree/tokenizer/tokenizer_test_util.h"
#include "iree/vm/test_allocator.h"
#include "loom/runtime/program/package.h"
#include "loom/runtime/program/tokenizer_cache.h"
#include "loom/runtime/program/vocab_mask_cache.h"
#include "loom/serve/service/text/chat.h"
#include "loom/serve/service/text/chat_policy_data.h"
#include "loom/serve/service/text/completion.h"
#include "loom/serve/service/text/input.h"
#include "loom/serve/testing/text_policy.h"
#include "loom/service/media/image_codecs.h"
#include "loomc/iree.h"

namespace {

class SourceChatPolicyTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    const iree_file_toc_t* entries = loom_chat_policy_data_create();
    std::vector<loom_runtime_package_file_t> files;
    files.reserve(loom_chat_policy_data_size());
    for (size_t i = 0; i < loom_chat_policy_data_size(); ++i) {
      files.push_back({
          .path = iree_make_cstring_view(entries[i].name),
          .contents =
              iree_make_const_byte_span(entries[i].data, entries[i].size),
      });
    }
    IREE_ASSERT_OK(loom_runtime_package_create(
        IREE_SV("model.json"), files.size(), files.data(),
        iree_allocator_system(), &package_));
    IREE_ASSERT_OK(LoadPolicy(IREE_SV("control.loom"), &policy_owner_));
    IREE_ASSERT_OK(
        LoadPolicy(IREE_SV("portable_chat.loom"), &portable_policy_owner_));
  }

  static iree_status_t LoadPolicy(iree_string_view_t control,
                                  loom_serve_test_text_policy_t** out_policy) {
    const loom_runtime_sources_t sources = {
        .control = control,
        .package = package_,
    };
    loom_runtime_compilation_report_t report = {};
    auto status = loom_serve_test_text_policy_allocate(
        &sources, IREE_SV("tokenizer.json"), IREE_SV("{}"), &report,
        iree_allocator_system(), out_policy);
    loom_output_stream_t diagnostics;
    loom_output_stream_for_file(stderr, &diagnostics);
    IREE_EXPECT_OK(loom_runtime_compilation_write(&report, &diagnostics));
    return status;
  }

  static void TearDownTestSuite() {
    loom_serve_test_text_policy_free(portable_policy_owner_);
    portable_policy_owner_ = nullptr;
    loom_serve_test_text_policy_free(policy_owner_);
    policy_owner_ = nullptr;
    loom_runtime_package_release(package_);
    package_ = nullptr;
  }

  void SetUp() override {
    iree_arena_block_pool_initialize(64 * 1024, host_allocator_, &pool_);
  }

  void TearDown() override { iree_arena_block_pool_deinitialize(&pool_); }

  // The VM input's caller reference retires at the end of the initializer.
  class Body {
   public:
    explicit Body(std::string_view json) {
      iree_vm_buffer_t* buffer = nullptr;
      IREE_CHECK_OK(iree_vm_buffer_clone(
          IREE_VM_BUFFER_ACCESS_FLAG_READ,
          iree_make_const_byte_span(json.data(), json.size()), 1,
          iree_allocator_system(), &buffer));
      buffer_.reset(buffer);
    }

    loom_serve_text_request_document_t get(
        loom_serve_text_protocol_t protocol =
            LOOM_SERVE_TEXT_PROTOCOL_CHAT) const {
      loom_serve_text_request_document_t document;
      IREE_CHECK_OK(loom_serve_text_request_parse_document(
          protocol, buffer_.get(), &document));
      return document;
    }

   private:
    // Owns the document's bytes until the initializer returns.
    std::unique_ptr<iree_vm_buffer_t, decltype(&iree_vm_buffer_release)>
        buffer_{nullptr, iree_vm_buffer_release};
  };

  static std::string Message(const std::string& role,
                             const std::string& content) {
    return "{\"role\":\"" + role + "\",\"content\":\"" + content + "\"}";
  }

  static std::string Request(const std::string& messages, size_t limit) {
    return "{\"model\":\"fixture-text\",\"stream\":true,\"stream_options\":{"
           "\"include_usage\":true},\"max_tokens\":" +
           std::to_string(limit) + ",\"messages\":[" + messages + "]}";
  }

  static std::string ImageMessage(const std::string& before,
                                  const std::string& mime_type,
                                  const std::string& base64,
                                  const std::string& detail,
                                  const std::string& after) {
    return "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"" +
           before +
           "\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:" +
           mime_type + ";base64," + base64 + "\",\"detail\":\"" + detail +
           "\"}},{\"type\":\"text\",\"text\":\"" + after + "\"}]}";
  }

  static std::string VideoMessage(const std::string& frames) {
    return "{\"role\":\"user\",\"content\":[{\"type\":\"video_url\","
           "\"video_url\":{\"url\":\"data:video/jpeg;base64," +
           frames + "\"}}]}";
  }

  static std::string VideoRequest(const std::string& messages,
                                  const std::string& options) {
    return "{\"model\":\"fixture-text\",\"messages\":[" + messages +
           "],\"media_io_kwargs\":{\"video\":" + options + "}}";
  }

  // A real 2x2 RGB JPEG (solid red); video/jpeg frames use the JPEG decoder.
  static constexpr char kJpeg[] =
      "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYI"
      "DAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkF"
      "BQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU"
      "FBQUFBT/wAARCAACAAIDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAj/xAAU"
      "EAEAAAAAAAAAAAAAAAAAAAAA/8QAFQEBAQAAAAAAAAAAAAAAAAAABwn/xAAUEQEAAAAA"
      "AAAAAAAAAAAAAAAA/9oADAMBAAIRAxEAPwCdAAYqm//Z";

  // Real encoded image inputs observed by the source policy's media plan.
  static constexpr char kPam[] =
      "UDcKV0lEVEggMgpIRUlHSFQgMgpERVBUSCAzCk1BWFZBTCAyNTUKVFVQTFRZUEUg"
      "UkdCCkVOREhEUgr/AAAA/wAAAP////8=";
  // Same geometry with distinct pixels and alpha metadata.
  static constexpr char kAlphaPam[] =
      "UDcKV0lEVEggMgpIRUlHSFQgMgpERVBUSCA0Ck1BWFZBTCAyNTUKVFVQTFRZUEUg"
      "UkdCX0FMUEhBCkVOREhEUgoKFB4AKDI8gEZQWv9kbnjI";

  // Fixture source and tokenizer shared across serialized policy callers.
  inline static loom_serve_test_text_policy_t* policy_owner_ = nullptr;
  // Portable source that passes unframed tool arrays through unchanged.
  inline static loom_serve_test_text_policy_t* portable_policy_owner_ = nullptr;
  // Embedded source namespace retained through policy construction and use.
  inline static loom_runtime_package_t* package_ = nullptr;
  // Ordinary owner allocator; individual tests inject scratch allocation
  // errors.
  const iree_allocator_t host_allocator_ = iree_allocator_system();
  // Request batches borrow/reset arenas against this shared block owner.
  iree_arena_block_pool_t pool_;
  // Host coordinates returned on a failed chat initialization.
  loom_serve_text_request_failure_t failure_ = {};
};

TEST_F(SourceChatPolicyTest,
       ColdSourceDeclaresReasoningWithoutRetainedStorage) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  EXPECT_EQ(policy->reasoning.support, LOOM_SERVE_REASONING_UNSUPPORTED);
  EXPECT_EQ(policy->reasoning.efforts, 0);
  EXPECT_EQ(policy->reasoning.default_effort, 0);
}

TEST_F(SourceChatPolicyTest, RenderContextAndAliasedOptionsBelongToOneRequest) {
  const auto* policy = loom_serve_test_text_policy_chat(portable_policy_owner_);
  constexpr char messages[] =
      R"({"model":"portable-chat","messages":[{"role":"user","content":"a"},{"role":"assistant","content":"b"}])";
  const auto render = [&](const std::string& body, const char* expected) {
    iree::vm::testing::CountingAllocator storage;
    iree_string_builder_t json;
    iree_string_builder_initialize(storage.allocator(), &json);
    IREE_ASSERT_OK(iree_string_builder_append_cstring(&json, body.c_str()));
    auto span = iree_make_byte_span(iree_string_builder_take_storage(&json),
                                    body.size());
    const auto* original = span.data;
    iree_byte_sequence_t* sequence = nullptr;
    IREE_ASSERT_OK(iree_byte_sequence_create_from_span_move(
        &span, storage.allocator(), &sequence));
    loom_serve_text_request_document_t document = {};
    loom_serve_text_preparation_t preparation = {};
    loom_serve_text_request_take_body(LOOM_SERVE_TEXT_PROTOCOL_CHAT, &sequence,
                                      host_allocator_, &document, &preparation);
    IREE_ASSERT_OK(preparation.result.status);
    EXPECT_EQ(sequence, nullptr);
    loom_serve_text_chat_t chat = {};
    iree_status_t status = loom_serve_text_chat_initialize(
        policy, IREE_SV("portable-chat"), document, 1, 0, 32, host_allocator_,
        &chat, &failure_);
    iree_vm_buffer_release(document.body);
    if (expected) {
      IREE_ASSERT_OK(status);
      // This source returns the request itself as its opaque options.
      EXPECT_EQ(storage.free_count(), 0u);
      EXPECT_EQ(iree_vm_buffer_const_data(chat.options), original);
      EXPECT_EQ(iree_vm_buffer_access(chat.options),
                IREE_VM_BUFFER_ACCESS_FLAG_READ);
      EXPECT_EQ(std::string_view(static_cast<const char*>(
                                     iree_vm_buffer_const_data(chat.options)),
                                 iree_vm_buffer_length(chat.options)),
                body);
      auto text = iree_string_builder_view(&chat.prompt);
      EXPECT_EQ(std::string(text.size ? text.data : "", text.size), expected);
    } else {
      EXPECT_TRUE(iree_status_is_invalid_argument(status));
      iree_status_ignore(status);
    }
    loom_serve_text_chat_deinitialize(&chat);
    EXPECT_EQ(storage.free_count(), storage.allocation_count());
  };
  render(std::string(messages) + "}", "user> a\nassistant> b\nassistant> ");
  render(R"({"model":"portable-chat","messages":[{"content":"missing role"}]})",
         nullptr);
  render(
      std::string(messages) +
          R"(,"tools":[{"type":"function","function":{"name":"find","parameters":{"type":"object"}}}]})",
      "user: a\nassistant: b\nassistant: ");

  // The formatter sees the untouched object slice next to a decoded string.
  // The request alias above must retain both original wire representations.
  render(
      R"({"model":"portable-chat","messages":[{"role":"assistant","tool_calls":[)"
      R"({"id":"a","function":{"name":"r\u0065ad","arguments":{ "n":1e+03, "n":-0, "a":[9007199254740993,{"s":"\u0061\\b"}] }}},)"
      R"({"id":"b","type":null,"function":{"name":"next","arguments":"{\"p\":\"a\\nb\"}"}}]},)"
      R"({"role":"tool","tool_call_id":"a","content":"ok"}]})",
      R"(assistant> read: { "n":1e+03, "n":-0, "a":[9007199254740993,{"s":"\u0061\\b"}] })"
      "\n"
      R"(next: {"p":"a\nb"})"
      "\n\ntool> ok\nassistant> ");
}

TEST_F(SourceChatPolicyTest, RejectedHistoryLocatesOnlyTheFailingVisitor) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const struct {
    // Message following a successful user turn.
    const char* message;
    // Last host operation reached for the failing entry.
    loom_serve_text_request_stage_t stage;
    // Primary error returned to a consumer that reads only the status message.
    const char* diagnostic;
  } cases[] = {
      {"3", LOOM_SERVE_TEXT_REQUEST_STAGE_MESSAGE,
       "messages[1]: messages must contain objects"},
      {R"({"role":"user","role":"assistant"})",
       LOOM_SERVE_TEXT_REQUEST_STAGE_MESSAGE,
       "messages[1]: duplicate chat field 'role'"},
      {R"({"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":false}]})",
       LOOM_SERVE_TEXT_REQUEST_STAGE_CONTENT_PART,
       "messages[1].content[1]: chat field 'text' expects JSON type string"},
      {R"({"role":"user","content":[{"type":"image_url","image_url":[]}]})",
       LOOM_SERVE_TEXT_REQUEST_STAGE_CONTENT_PART,
       "messages[1].content[0]: chat field 'image_url' expects JSON type "
       "string|object"},
      {R"({"role":"user","content":[{"type":"video_url","video_url":{}}]})",
       LOOM_SERVE_TEXT_REQUEST_STAGE_CONTENT_PART,
       "messages[1].content[0]: missing chat field 'url'"},
      {R"({"role":"user","content":[{"type":"image_url","image_url":"a","video_url":"b"}]})",
       LOOM_SERVE_TEXT_REQUEST_STAGE_CONTENT_PART,
       "messages[1].content[0]: image content parts cannot contain text or "
       "video_url"},
      {R"({"role":"assistant","tool_calls":[3]})",
       LOOM_SERVE_TEXT_REQUEST_STAGE_TOOL_CALL,
       "messages[1].tool_calls[0]: expected a tool call object"},
      {R"({"role":"assistant","tool_calls":[{"type":"function","function":{"arguments":"{}"}}]})",
       LOOM_SERVE_TEXT_REQUEST_STAGE_TOOL_CALL,
       "messages[1].tool_calls[0]: missing chat field 'name'"},
      {R"({"role":"assistant","tool_calls":[{"type":null,"type":"function","function":{}}]})",
       LOOM_SERVE_TEXT_REQUEST_STAGE_TOOL_CALL,
       "messages[1].tool_calls[0]: duplicate chat field 'type'"},
      {R"({"role":"assistant","tool_calls":[{"t\u0079pe":"custom","function":{}}]})",
       LOOM_SERVE_TEXT_REQUEST_STAGE_TOOL_CALL,
       "messages[1].tool_calls[0]: escaped chat field 'type' must be spelled "
       "literally"},
      {R"({"role":"assistant","tool_calls":[{"c\u0075stom":{},"function":{}}]})",
       LOOM_SERVE_TEXT_REQUEST_STAGE_TOOL_CALL,
       "messages[1].tool_calls[0]: escaped chat field 'custom' must be spelled "
       "literally"},
      {R"({"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":{},"arguments":"{}"}}]})",
       LOOM_SERVE_TEXT_REQUEST_STAGE_TOOL_CALL,
       "messages[1].tool_calls[0]: duplicate chat field 'arguments'"},
      {R"({"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":{},"argum\u0065nts":"{}"}}]})",
       LOOM_SERVE_TEXT_REQUEST_STAGE_TOOL_CALL,
       "messages[1].tool_calls[0]: escaped chat field 'arguments' must be "
       "spelled literally"},
      {R"({"role":"assistant","tool_calls":[{"type":"","function":{"name":"f","arguments":{}}}]})",
       LOOM_SERVE_TEXT_REQUEST_STAGE_TOOL_CALL,
       "messages[1].tool_calls[0]: tool call type must be 'function'"},
      {R"({"role":"assistant","tool_calls":[{"custom":{},"function":{"name":"f","arguments":{}}}]})",
       LOOM_SERVE_TEXT_REQUEST_STAGE_TOOL_CALL,
       "messages[1].tool_calls[0]: tool call cannot contain both 'function' "
       "and 'custom'"},
      {R"({"role":"other","content":[{"type":"text","text":"a"}]})",
       LOOM_SERVE_TEXT_REQUEST_STAGE_CHAT_MESSAGE,
       "messages[1]: text fixture accepts a/b/x messages without tools, "
       "reasoning or model options"},
  };
  for (const auto& test : cases) {
    SCOPED_TRACE(test.message);
    auto request = Request(Message("user", "a") + "," + test.message, 4);
    loom_serve_text_chat_t chat = {};
    auto status = loom_serve_text_chat_initialize(
        policy, policy->name, Body(request).get(), 1, 0, 32, host_allocator_,
        &chat, &failure_);
    EXPECT_EQ(iree_status_code(status), IREE_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(failure_.location.stage, test.stage);
    EXPECT_EQ(failure_.location.message_ordinal, 1u);
    EXPECT_TRUE(failure_.has_explanation);
    const auto message = iree_status_message(status);
    EXPECT_EQ(std::string_view(message.data, message.size), test.diagnostic);
    iree_status_free(status);
    loom_serve_text_chat_deinitialize(&chat);
  }
}

TEST_F(SourceChatPolicyTest, OutputBudgetsUseSignedTokenCoordinates) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  for (const char* field : {"max_tokens", "max_completion_tokens"}) {
    SCOPED_TRACE(field);
    const std::string prefix =
        R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],")" +
        std::string(field) + "\":";
    for (uint32_t capacity : {16385u, 1048576u, uint32_t{INT32_MAX}}) {
      const std::string body = prefix + std::to_string(capacity) + "}";
      loom_serve_text_chat_t chat = {};
      IREE_ASSERT_OK(loom_serve_text_chat_initialize(
          policy, policy->name, Body(body).get(), 1, 0, 32, host_allocator_,
          &chat, &failure_));
      EXPECT_EQ(chat.max_tokens, capacity);
      loom_serve_text_chat_deinitialize(&chat);
    }
    for (const char* value : {"0", "-1", "2147483648", "4294967296", "1.5"}) {
      const std::string body = prefix + value + "}";
      loom_serve_text_chat_t chat = {};
      IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                            loom_serve_text_chat_initialize(
                                policy, policy->name, Body(body).get(), 1, 0,
                                32, host_allocator_, &chat, &failure_));
    }
  }
}

TEST_F(SourceChatPolicyTest, NullableLimitsUseDefaultsAndCompletionPrecedence) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const struct {
    // Optional output-limit members following the required request fields.
    const char* fields;
    // Limit selected from the request or the deployment default.
    size_t expected;
  } cases[] = {
      {R"("max_tokens":null)", 32},
      {R"("max_completion_tokens":null)", 32},
      {R"("max_tokens":null,"max_completion_tokens":null)", 32},
      {R"("max_tokens":7,"max_completion_tokens":null)", 7},
      {R"("max_tokens":null,"max_completion_tokens":5)", 5},
      {R"("max_tokens":7,"max_completion_tokens":5)", 5},
      {R"("max_completion_tokens":5,"max_tokens":7)", 5},
  };
  for (const auto& entry : cases) {
    SCOPED_TRACE(entry.fields);
    const std::string body =
        R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],)" +
        std::string(entry.fields) + "}";
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        policy, policy->name, Body(body).get(), 1, 0, 32, host_allocator_,
        &chat, &failure_));
    EXPECT_EQ(chat.max_tokens, entry.expected);
    loom_serve_text_chat_deinitialize(&chat);
  }
}

TEST_F(SourceChatPolicyTest, NullableRequestFieldsStillRejectDuplicates) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  for (
      const char* fields : {
          R"("max_tokens":null,"max_tokens":2)",
          R"("tools":null,"tools":[])",
          R"("stream":null,"stream":true)",
          R"("stream":true,"stream_options":{"include_usage":null,"include_usage":true})",
      }) {
    SCOPED_TRACE(fields);
    const std::string body =
        R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],)" +
        std::string(fields) + "}";
    loom_serve_text_chat_t chat = {};
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_serve_text_chat_initialize(
                              policy, policy->name, Body(body).get(), 1, 0, 32,
                              host_allocator_, &chat, &failure_));
  }
}

TEST_F(SourceChatPolicyTest, RawCompletionPreservesExactPromptAndOptions) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  constexpr char body[] =
      R"({"model":"fixture-text","prompt":"ab\nx","stream":true,"stream_options":{"include_usage":true},"max_tokens":7,"ignore_eos":true,"temperature":0,"seed":42})";
  loom_serve_text_chat_t request = {};
  IREE_ASSERT_OK(loom_serve_text_completion_initialize(
      policy, policy->name, Body(body).get(LOOM_SERVE_TEXT_PROTOCOL_COMPLETION),
      9, 32, host_allocator_, &request, &failure_.has_explanation));
  EXPECT_TRUE(iree_string_view_equal(iree_string_builder_view(&request.prompt),
                                     IREE_SV("ab\nx")));
  EXPECT_EQ(request.max_tokens, 7u);
  EXPECT_TRUE(iree_all_bits_set(
      request.flags, LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM |
                         LOOM_SERVE_TEXT_REQUEST_FLAG_INCLUDE_USAGE |
                         LOOM_SERVE_TEXT_REQUEST_FLAG_EXPLICIT_MAX_TOKENS |
                         LOOM_SERVE_TEXT_REQUEST_FLAG_IGNORE_EOS));
  EXPECT_NE(request.options, nullptr);
  EXPECT_EQ(request.images.count, 0u);
  EXPECT_EQ(request.projections.count, 0u);
  loom_serve_text_chat_deinitialize(&request);
}

TEST_F(SourceChatPolicyTest, RawCompletionRejectsAmbiguousInputContracts) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  for (const char* body : {
           R"({"model":"fixture-text","prompt":["a","b"]})",
           R"({"model":"fixture-text","prompt":"a","ignore_eos":true})",
           R"({"model":"other","prompt":"a","max_tokens":2})",
           R"({"model":"fixture-text","max_tokens":2})",
       }) {
    SCOPED_TRACE(body);
    loom_serve_text_chat_t request = {};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_completion_initialize(
            policy, policy->name,
            Body(body).get(LOOM_SERVE_TEXT_PROTOCOL_COMPLETION), 9, 32,
            host_allocator_, &request, &failure_.has_explanation));
  }
}

TEST_F(SourceChatPolicyTest, StreamingBatchesReuseScratchWithoutHeapChurn) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string body = Request(Message("user", "a"), 32);
  iree::vm::testing::CountingAllocator allocator;
  loom_serve_text_chat_t chats[8] = {};
  for (auto& chat : chats) {
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        policy, policy->name, Body(body).get(), 1, 0, 32, allocator.allocator(),
        &chat, &failure_));
    IREE_ASSERT_OK(iree_string_builder_reserve(&chat.output.content, 128));
  }
  const auto allocation_count = allocator.allocation_count();
  const auto free_count = allocator.free_count();
  const std::string response(32, 'b');
  for (size_t length = 1; length <= response.size(); ++length) {
    // Like the service, one batch owns an arena shared by all its rows. The
    // next batch may run on a different worker and borrow the returned blocks.
    iree_arena_allocator_t arena;
    iree_arena_initialize(&pool_, &arena);
    for (auto& chat : chats) {
      loom_serve_text_chat_output_t output;
      IREE_ASSERT_OK(loom_serve_text_chat_output_next(
          &chat, iree_make_string_view(response.data(), length),
          LOOM_SERVE_TEXT_CHAT_OUTPUT_STREAMING, iree_arena_allocator(&arena),
          &output));
      EXPECT_TRUE(output.advanced);
      EXPECT_EQ(output.kind, LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT);
      EXPECT_TRUE(iree_string_view_equal(output.text, IREE_SV("b")));
    }
    iree_arena_deinitialize(&arena);
  }
  EXPECT_EQ(allocator.allocation_count(), allocation_count);
  EXPECT_EQ(allocator.free_count(), free_count);
  for (auto& chat : chats) {
    EXPECT_TRUE(iree_string_view_equal(
        iree_string_builder_view(&chat.output.content),
        iree_make_string_view(response.data(), response.size())));
    loom_serve_text_chat_deinitialize(&chat);
  }
}

TEST_F(SourceChatPolicyTest, CompletionAliasSurvivesBatchAndRequestRetirement) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string body = Request(Message("user", "abx"), 4);
  loom_serve_text_chat_t chat = {};
  IREE_ASSERT_OK(
      loom_serve_text_chat_initialize(policy, policy->name, Body(body).get(), 1,
                                      0, 4, host_allocator_, &chat, &failure_));
  iree_arena_allocator_t arena;
  iree_arena_initialize(&pool_, &arena);
  loom_serve_text_tool_calls_t tools;
  loom_serve_text_tool_calls_initialize(host_allocator_, &tools);
  loom_serve_text_chat_scratch_t scratch;
  loom_serve_text_chat_scratch_initialize(host_allocator_, &scratch);
  loom_serve_text_chat_completion_failure_t failure;
  loom_serve_text_chat_completion_t completion = {};
  // The fixture returns the prompt itself for an empty response. That source
  // alias must keep owned storage, not retain a temporary argument wrapper.
  IREE_ASSERT_OK(loom_serve_text_chat_complete(
      &chat, iree_string_view_empty(), false, 1, &tools, &scratch,
      iree_arena_allocator(&arena), &completion, &failure));
  loom_serve_text_chat_deinitialize(&chat);
  iree_arena_reset(&arena);
  void* overwritten = nullptr;
  IREE_ASSERT_OK(iree_arena_allocate(&arena, 4096, &overwritten));
  std::memset(overwritten, 0x5a, 4096);
  EXPECT_TRUE(iree_string_view_equal(completion.transcript, IREE_SV("abx")));
  EXPECT_TRUE(completion.reusable);
  loom_serve_text_chat_completion_deinitialize(&completion);
  loom_serve_text_chat_scratch_deinitialize(&scratch);
  loom_serve_text_tool_calls_deinitialize(&tools);
  iree_arena_deinitialize(&arena);
}

TEST_F(SourceChatPolicyTest, OutputScratchFailureLeavesParserUnadvanced) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string body = Request(Message("user", "a"), 4);
  loom_serve_text_chat_t chat = {};
  IREE_ASSERT_OK(
      loom_serve_text_chat_initialize(policy, policy->name, Body(body).get(), 1,
                                      0, 4, host_allocator_, &chat, &failure_));
  iree::vm::testing::CountingAllocator allocator(1);
  iree_arena_block_pool_t pool;
  iree_arena_block_pool_initialize(64 * 1024, allocator.allocator(), &pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&pool, &arena);
  loom_serve_text_chat_output_t output;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_serve_text_chat_output_next(&chat, IREE_SV("b"),
                                       LOOM_SERVE_TEXT_CHAT_OUTPUT_STREAMING,
                                       iree_arena_allocator(&arena), &output));
  EXPECT_EQ(chat.output.cursor, 0u);
  EXPECT_EQ(iree_string_builder_size(&chat.output.content), 0u);
  EXPECT_FALSE(output.advanced);
  iree_arena_reset(&arena);
  IREE_ASSERT_OK(loom_serve_text_chat_output_next(
      &chat, IREE_SV("b"), LOOM_SERVE_TEXT_CHAT_OUTPUT_STREAMING,
      iree_arena_allocator(&arena), &output));
  EXPECT_TRUE(output.advanced);
  EXPECT_TRUE(iree_string_view_equal(output.text, IREE_SV("b")));
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&pool);
  loom_serve_text_chat_deinitialize(&chat);
}

TEST_F(SourceChatPolicyTest, ParseToolsStorageFailureKeepsItsCausePrivate) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  loom_serve_text_chat_t chat = {};
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, Body(Request(Message("user", "a"), 4)).get(), 1, 0,
      4, host_allocator_, &chat, &failure_));
  iree::vm::testing::CountingAllocator allocator(1);
  loom_serve_text_chat_scratch_t scratch;
  loom_serve_text_chat_scratch_initialize(allocator.allocator(), &scratch);
  loom_serve_text_tool_calls_t tools;
  loom_serve_text_tool_calls_initialize(host_allocator_, &tools);
  loom_serve_text_chat_completion_t completion = {};
  loom_serve_text_chat_completion_failure_t failure;
  iree_status_t status = loom_serve_text_chat_complete(
      &chat, IREE_SV("b"), false, 1, &tools, &scratch, host_allocator_,
      &completion, &failure);
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_RESOURCE_EXHAUSTED);
  EXPECT_EQ(failure.stage, LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_PARSE_TOOLS);
  EXPECT_FALSE(failure.has_explanation);
  const auto message = iree_status_message(status);
  EXPECT_NE(std::string_view(message.data, message.size)
                .find("injected allocation failure"),
            std::string_view::npos);
  iree_status_free(status);
  loom_serve_text_chat_completion_deinitialize(&completion);
  loom_serve_text_tool_calls_deinitialize(&tools);
  loom_serve_text_chat_scratch_deinitialize(&scratch);
  loom_serve_text_chat_deinitialize(&chat);
}

TEST_F(SourceChatPolicyTest, CompletionFormattingReusesCapacityAcrossRows) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string body = Request(Message("user", "a"), 4);
  iree::vm::testing::CountingAllocator allocator;
  loom_serve_text_chat_scratch_t scratch;
  loom_serve_text_chat_scratch_initialize(allocator.allocator(), &scratch);
  loom_serve_text_tool_calls_t tools;
  loom_serve_text_tool_calls_initialize(allocator.allocator(), &tools);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&pool_, &arena);
  iree_host_size_t warm_allocations = 0;
  for (size_t row = 0; row < 8; ++row) {
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        policy, policy->name, Body(body).get(), row + 1, 0, 4, host_allocator_,
        &chat, &failure_));
    // Prior-row formatting must not leak into the next row, even when its
    // source parser returns no calls and never touches these builders itself.
    IREE_ASSERT_OK(iree_string_builder_append_cstring(&scratch.arguments,
                                                      "prior arguments"));
    IREE_ASSERT_OK(iree_string_builder_append_cstring(&scratch.rendered,
                                                      "prior tool calls"));
    IREE_ASSERT_OK(loom_serve_text_tool_calls_append(
        &tools, row + 1, IREE_SV("prior"), IREE_SV("{}")));
    loom_serve_text_chat_completion_failure_t failure;
    loom_serve_text_chat_completion_t completion = {};
    IREE_ASSERT_OK(loom_serve_text_chat_complete(
        &chat, IREE_SV("b"), false, row + 1, &tools, &scratch,
        iree_arena_allocator(&arena), &completion, &failure));
    if (row == 0) {
      warm_allocations = allocator.allocation_count();
    }
    EXPECT_EQ(allocator.allocation_count(), warm_allocations);
    EXPECT_EQ(allocator.free_count(), 0u);
    EXPECT_EQ(tools.count, 0u);
    EXPECT_TRUE(iree_string_view_equal(
        iree_string_builder_view(&scratch.parsed), IREE_SV("[]")));
    EXPECT_EQ(iree_string_builder_size(&scratch.rendered), 0u);
    EXPECT_EQ(iree_string_builder_size(&scratch.arguments), 0u);
    loom_serve_text_chat_deinitialize(&chat);
    iree_arena_reset(&arena);
    EXPECT_TRUE(iree_string_view_equal(completion.transcript, IREE_SV("ab")));
    loom_serve_text_chat_completion_deinitialize(&completion);
  }
  loom_serve_text_chat_scratch_deinitialize(&scratch);
  loom_serve_text_tool_calls_deinitialize(&tools);
  iree_arena_deinitialize(&arena);
}

TEST_F(SourceChatPolicyTest, ValidatesWholeToolDocumentBeforeRendering) {
  const auto* policy = loom_serve_test_text_policy_chat(portable_policy_owner_);
  const Body body(
      R"({"model":"portable-chat","messages":[{"role":"user","content":"a"}]})");
  loom_serve_text_tool_calls_t tools;
  loom_serve_text_tool_calls_initialize(host_allocator_, &tools);
  loom_serve_text_chat_scratch_t scratch;
  loom_serve_text_chat_scratch_initialize(host_allocator_, &scratch);
  loom_serve_text_chat_completion_t completion = {};
  loom_serve_text_chat_completion_failure_t failure;
  const auto complete = [&](const std::string& document) -> iree_status_t {
    loom_serve_text_chat_t chat = {};
    IREE_RETURN_IF_ERROR(loom_serve_text_chat_initialize(
        policy, IREE_SV("portable-chat"), body.get(), 1, 0, 32, host_allocator_,
        &chat, &failure_));
    auto status = loom_serve_text_chat_complete(
        &chat, iree_make_string_view(document.data(), document.size()), false,
        1, &tools, &scratch, host_allocator_, &completion, &failure);
    loom_serve_text_chat_deinitialize(&chat);
    return status;
  };
  const auto call = [](const std::string& name, const std::string& arguments) {
    return R"({"type":"function","function":{"name":")" + name +
           R"(","arguments":")" + arguments + R"("}})";
  };
  const std::string first = call(R"(n\uD834\uDD1E)", "a\\u0000b\xEF\xBF\xBD");
  IREE_ASSERT_OK(complete("[" + first + "] /* end */"));
  ASSERT_EQ(tools.count, 1u);
  const auto decoded = loom_serve_text_tool_calls_at(&tools, 0);
  EXPECT_TRUE(
      iree_string_view_equal(decoded.name, IREE_SV("n\xF0\x9D\x84\x9E")));
  constexpr char arguments[] = "a\0b\xEF\xBF\xBD";
  EXPECT_TRUE(iree_string_view_equal(
      decoded.arguments,
      iree_make_string_view(arguments, sizeof(arguments) - 1)));
  const auto* previous = completion.storage;
  for (const auto& invalid : {
           "[" + call("n\xFF", "ok") + "]",
           "[" + first + "," + call("n", "\xC0") + "]",
           "[" + first + "," + call("n", "a\nb") + "]",
           "[" + first + "] false",
           "[" + first + "] /* \xFF */",
           "[" + first + "] /*",
       }) {
    SCOPED_TRACE(invalid);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, complete(invalid));
    EXPECT_EQ(failure.stage,
              LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_TOOL_RECORDS);
    EXPECT_EQ(iree_string_builder_size(&scratch.rendered), 0u);
    EXPECT_EQ(tools.count, 0u);
    EXPECT_EQ(completion.storage, previous);
  }
  // A well-formed escape that cannot be decoded belongs to its record.
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      complete("[" + first + "," + call("n", R"(\uD800)") + "]"));
  EXPECT_EQ(failure.stage, LOOM_SERVE_TEXT_CHAT_COMPLETION_FAILURE_TOOL_RECORD);
  EXPECT_EQ(failure.call_ordinal, 1u);
  EXPECT_EQ(tools.count, 0u);
  EXPECT_EQ(completion.storage, previous);
  loom_serve_text_chat_completion_deinitialize(&completion);
  loom_serve_text_chat_scratch_deinitialize(&scratch);
  loom_serve_text_tool_calls_deinitialize(&tools);
}

TEST_F(SourceChatPolicyTest,
       PreparedInputOwnsExactTokensAcrossHistoryEviction) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string first_body = Request(Message("user", "a"), 4);
  const std::string next_body =
      Request(Message("user", "a") + "," + Message("assistant", "b") + "," +
                  Message("user", "x"),
              4);
  loom_serve_text_chat_t first = {}, next = {};
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, Body(first_body).get(), 1, 0, 4, host_allocator_,
      &first, &failure_));
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, Body(next_body).get(), 2, 0, 4, host_allocator_,
      &next, &failure_));
  loom_serve_text_input_t first_input = {};
  IREE_ASSERT_OK(loom_serve_text_input_prepare(&first, nullptr, 96,
                                               &first_input, host_allocator_,
                                               &failure_.has_explanation));
  loom_serve_text_tool_calls_t tools;
  loom_serve_text_tool_calls_initialize(host_allocator_, &tools);
  loom_serve_text_chat_scratch_t completion_scratch;
  loom_serve_text_chat_scratch_initialize(host_allocator_, &completion_scratch);
  loom_serve_text_chat_completion_failure_t failure;
  loom_serve_text_chat_completion_t completion = {};
  IREE_ASSERT_OK(loom_serve_text_chat_complete(
      &first, IREE_SV("b"), false, 1, &tools, &completion_scratch,
      host_allocator_, &completion, &failure));
  // The only prediction is pending. The first prompt accounts for every
  // consumed ID in this completion.
  completion.consumed_tokens = first_input.token_storage;
  first_input.token_storage = nullptr;
  loom_serve_text_input_deinitialize(&first_input, host_allocator_);
  const loom_serve_text_input_prefix_t prefix = {
      .completion = &completion,
      .position = 1,
      .token = 1,
      .boundary = LOOM_SERVE_TEXT_CHAT_BOUNDARY_OPEN,
  };
  loom_serve_text_input_t input = {};
  constexpr iree_host_size_t kContextCapacity = 1024 * 1024;
  iree::vm::testing::CountingAllocator allocator;
  IREE_ASSERT_OK(loom_serve_text_input_prepare(&next, &prefix, kContextCapacity,
                                               &input, allocator.allocator(),
                                               &failure_.has_explanation));
  EXPECT_EQ(input.retained_count, 1u);
  EXPECT_EQ(std::vector<int32_t>(input.tokens, input.tokens + input.count),
            (std::vector<int32_t>{1, 3, 2}));
  EXPECT_EQ(iree_vm_buffer_length(input.token_storage), 3 * sizeof(int32_t));
  // The same full prompt exceeds this smaller context with or without reuse.
  // Diagnostics count retained input too, not merely the newly encoded suffix.
  for (bool pinned : {true, false}) {
    loom_serve_text_input_t limited = {};
    auto failure = loom_serve_text_input_prepare(
        &next, pinned ? &prefix : nullptr, 6, &limited, host_allocator_,
        &failure_.has_explanation);
    EXPECT_EQ(iree_status_code(failure), IREE_STATUS_OUT_OF_RANGE);
    EXPECT_TRUE(failure_.has_explanation);
    const auto message = iree_status_message(failure);
    EXPECT_EQ(std::string(message.data, message.size),
              "request exceeds the available context size of 6 tokens: "
              "4 input tokens and max_tokens=4 require 7 stored tokens; "
              "compact history or lower max_tokens");
    iree_status_free(failure);
    EXPECT_EQ(limited.tokens, nullptr);
    loom_serve_text_input_deinitialize(&limited, host_allocator_);
  }
  const int32_t* suffix = input.tokens;
  completion.reusable = false;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_text_input_prepare(
                            &next, &prefix, kContextCapacity, &input,
                            allocator.allocator(), &failure_.has_explanation));
  EXPECT_EQ(input.tokens, suffix);
  completion.reusable = true;

  // Optional lookup must leave the new input intact after eviction.
  IREE_ASSERT_OK(loom_serve_text_input_prepare(&next, nullptr, kContextCapacity,
                                               &input, allocator.allocator(),
                                               &failure_.has_explanation));
  const auto allocation_count = allocator.allocation_count();
  EXPECT_EQ(loom_serve_text_input_match(&input, &next, &completion), 1u);
  loom_serve_text_chat_completion_deinitialize(&completion);
  EXPECT_EQ(loom_serve_text_input_match(&input, &next, &completion), 0u);
  EXPECT_EQ(allocator.allocation_count(), allocation_count);
  EXPECT_EQ(input.retained_count, 0u);
  EXPECT_EQ(std::vector<int32_t>(input.tokens, input.tokens + input.count),
            (std::vector<int32_t>{0, 1, 3, 2}));
  EXPECT_EQ(iree_vm_buffer_length(input.token_storage), 4 * sizeof(int32_t));
  loom_serve_text_input_deinitialize(&input, allocator.allocator());
  loom_serve_text_chat_deinitialize(&next);
  loom_serve_text_chat_deinitialize(&first);
  loom_serve_text_tool_calls_deinitialize(&tools);
  loom_serve_text_chat_scratch_deinitialize(&completion_scratch);
}

TEST_F(SourceChatPolicyTest, OrderedImagesReachSourceDefinedInputSpans) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string body = Request(
      ImageMessage("a", "image/x-portable-arbitrarymap", kPam, "high", "b") +
          "," +
          ImageMessage("", "image/x-portable-arbitrarymap", kPam, "low", ""),
      4);
  loom_serve_text_chat_t chat = {};
  if (!loom_service_media_image_codec(IREE_CODEC_IMAGE_FORMAT_PAM)) {
    IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED,
                          loom_serve_text_chat_initialize(
                              policy, policy->name, Body(body).get(), 10, 0, 4,
                              host_allocator_, &chat, &failure_));
    EXPECT_EQ(chat.images.count, 0u);
    return;
  }
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, Body(body).get(), 10, 0, 4, host_allocator_, &chat,
      &failure_));
  EXPECT_TRUE(iree_string_view_equal(iree_string_builder_view(&chat.prompt),
                                     IREE_SV("axbx")));
  loom_serve_text_input_t input = {};
  iree::vm::testing::CountingAllocator allocator;
  IREE_ASSERT_OK(loom_serve_text_input_prepare(&chat, nullptr, 96, &input,
                                               allocator.allocator(),
                                               &failure_.has_explanation));
  EXPECT_EQ(std::vector<int32_t>(input.tokens, input.tokens + input.count),
            (std::vector<int32_t>{0, 2, 1, 2}));
  ASSERT_EQ(input.media_span_count, 2u);
  EXPECT_EQ(input.media_spans[0].projection_index, 0u);
  EXPECT_EQ(input.media_spans[0].input_offset, 1u);
  EXPECT_EQ(input.media_spans[0].input_count, 1u);
  EXPECT_EQ(input.media_spans[1].projection_index, 1u);
  EXPECT_EQ(input.media_spans[1].input_offset, 3u);
  EXPECT_EQ(input.media_spans[1].input_count, 1u);
  EXPECT_EQ(chat.projections.values[0].identity.position, 1u);
  EXPECT_EQ(chat.projections.values[1].identity.position, 3u);
  EXPECT_EQ(iree_vm_buffer_length(input.token_storage), 4 * sizeof(int32_t));
  const auto allocation_count = allocator.allocation_count();
  loom_serve_text_input_deinitialize(&input, allocator.allocator());
  // Exercise failures after source output and parsed media have been produced,
  // including failure to allocate the final independently owned token buffer.
  for (iree_host_size_t ordinal = 1; ordinal <= allocation_count; ++ordinal) {
    SCOPED_TRACE(ordinal);
    iree::vm::testing::CountingAllocator failing(ordinal);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                          loom_serve_text_input_prepare(
                              &chat, nullptr, 96, &input, failing.allocator(),
                              &failure_.has_explanation));
    EXPECT_EQ(input.token_storage, nullptr);
    EXPECT_EQ(input.tokens, nullptr);
    EXPECT_EQ(input.count, 0u);
    EXPECT_EQ(input.media_spans, nullptr);
    EXPECT_EQ(input.media_span_count, 0u);
    loom_serve_text_input_deinitialize(&input, failing.allocator());
  }
  loom_serve_text_chat_deinitialize(&chat);
}

TEST_F(SourceChatPolicyTest, MediaRequestExtensionsPreserveImageInput) {
  if (!loom_service_media_image_codec(IREE_CODEC_IMAGE_FORMAT_PAM)) {
    GTEST_SKIP() << "image input is disabled in this build";
  }
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  constexpr char tools[] =
      R"([{"type":"function","function":{"name":"find","parameters":{"type":"object"}}}])";
  const auto request = [&](const std::string& image_url) {
    return R"({"model":"fixture-text","tools":)" + std::string(tools) +
           R"(,"messages":[{"role":"user","content":[)"
           R"({"type":"image_url","cache_control":{"type":"ephemeral"},"image_url":)" +
           image_url +
           R"(}]}],"media_io_kwargs":{"image":{"extension":1},"video":{"fps":null,"frames_indices":null,"total_num_frames":null,"duration":null,"num_frames":null,"do_sample_frames":null,"extension":1}}})";
  };
  const std::string url =
      std::string(R"("data:image/x-portable-arbitrarymap;base64,)") + kPam +
      '"';
  const std::string body =
      request(R"({"detail":null,"extension":true,"url":)" + url + "}");
  loom_serve_text_chat_t chat = {};
  IREE_ASSERT_OK(
      loom_serve_text_chat_initialize(policy, policy->name, Body(body).get(), 1,
                                      0, 4, host_allocator_, &chat, &failure_));
  ASSERT_EQ(chat.images.count, 1u);
  EXPECT_EQ(chat.images.values[0].detail,
            LOOM_SERVE_TEXT_CHAT_IMAGE_DETAIL_AUTO);
  EXPECT_EQ(chat.images.values[0].input.info.image.width, 2u);
  EXPECT_EQ(chat.images.values[0].input.info.image.height, 2u);
  EXPECT_NE(chat.images.values[0].input.compressed_data, nullptr);
  EXPECT_TRUE(iree_string_view_equal(chat.tool_schemas, IREE_SV(tools)));
  ASSERT_EQ(chat.projections.count, 1u);
  const auto digest = chat.projections.values[0].identity.digest;
  loom_serve_text_chat_deinitialize(&chat);
  for (const auto& counted : {body, request(url)}) {
    SCOPED_TRACE(counted);
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        policy, policy->name, Body(counted).get(), 1,
        LOOM_SERVE_TEXT_REQUEST_FLAG_COUNT_INPUT, 4, host_allocator_, &chat,
        &failure_));
    ASSERT_EQ(chat.images.count, 1u);
    ASSERT_EQ(chat.projections.count, 1u);
    EXPECT_EQ(chat.images.values[0].detail,
              LOOM_SERVE_TEXT_CHAT_IMAGE_DETAIL_AUTO);
    EXPECT_EQ(chat.images.values[0].input.compressed_data, nullptr);
    EXPECT_EQ(chat.tool_schemas.data, nullptr);
    EXPECT_TRUE(loom_service_media_digest_equal(
        &digest, &chat.projections.values[0].identity.digest));
    loom_serve_text_chat_deinitialize(&chat);
  }
}

TEST_F(SourceChatPolicyTest, TimestampedFramesReachSourceAsOneOrderedPart) {
  if (!loom_service_media_image_codec(IREE_CODEC_IMAGE_FORMAT_JPEG)) {
    GTEST_SKIP() << "image input is disabled in this build";
  }
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string image =
      ImageMessage("", "image/x-portable-arbitrarymap", kPam, "high", "");
  const std::string video = VideoMessage(std::string(kJpeg) + "," + kJpeg);
  constexpr char options[] =
      R"({"fps":8,"frames_indices":[1,14],"total_num_frames":16,"duration":2,"num_frames":-1,"do_sample_frames":false})";
  const std::string body = VideoRequest(image + "," + video, options);
  loom_serve_text_chat_t chat = {};
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, Body(body).get(), 10, 0, 4, host_allocator_, &chat,
      &failure_));
  ASSERT_EQ(chat.images.count, 3u);
  ASSERT_EQ(chat.projections.count, 2u);
  EXPECT_EQ(chat.projections.values[1].image_begin, 1u);
  EXPECT_EQ(chat.projections.values[1].image_count, 2u);
  EXPECT_EQ(chat.images.values[1].kind, LOOM_SERVE_TEXT_CHAT_CONTENT_VIDEO);
  EXPECT_EQ(chat.images.values[2].timestamp, 1.75);
  const auto& projection = chat.projections.values[1];
  ASSERT_EQ(projection.metadata_length, 32u);
  const char* metadata =
      iree_string_builder_buffer(&chat.projections.metadata) +
      projection.metadata_offset;
  EXPECT_EQ(iree_unaligned_load_le_u32(metadata), 2u);
  EXPECT_EQ(iree_unaligned_load_le_u32(metadata + 4), 2u);
  EXPECT_DOUBLE_EQ(iree_unaligned_load_le_f64(metadata + 8), 0.125);
  EXPECT_DOUBLE_EQ(iree_unaligned_load_le_f64(metadata + 24), 1.75);
  const auto& decoded = chat.images.values[1].input;
  EXPECT_EQ(decoded.info.image.format, IREE_CODEC_IMAGE_FORMAT_JPEG);
  EXPECT_EQ(decoded.info.image.width, 2u);
  std::vector<uint8_t> pixels(decoded.info.pixel_length);
  const auto destination = iree_make_byte_span(pixels.data(), pixels.size());
  const loom_service_media_image_input_t* inputs[] = {&decoded};
  iree_status_t result = iree_ok_status();
  IREE_ASSERT_OK(loom_service_media_image_decode_batch(
      1, inputs, &destination, host_allocator_, &result));
  IREE_ASSERT_OK(result);
  EXPECT_GE(pixels[0], 250u);
  EXPECT_LE(pixels[1], 5u);
  EXPECT_LE(pixels[2], 5u);
  loom_serve_text_input_t input = {};
  IREE_ASSERT_OK(loom_serve_text_input_prepare(
      &chat, nullptr, 16, &input, host_allocator_, &failure_.has_explanation));
  ASSERT_EQ(input.media_span_count, 2u);
  EXPECT_EQ(input.media_spans[1].projection_index, 1u);
  EXPECT_EQ(input.media_spans[1].input_offset, 1u);
  EXPECT_EQ(input.media_spans[1].input_count, 2u);
  loom_serve_text_input_deinitialize(&input, host_allocator_);

  loom_serve_text_chat_media_identity_t identity = {};
  IREE_ASSERT_OK(loom_serve_text_chat_media_identity_initialize(
      &chat, host_allocator_, &identity));
  loom_serve_text_chat_deinitialize(&chat);
  // The same clip supplied as a string keeps both presentation times and the
  // identity of the projection. The URL can contain escaped frame delimiters.
  const std::string direct =
      std::string(
          R"({"role":"user","content":[{"type":"video_url","video_url":"data:video/jpeg;base64,)") +
      kJpeg + R"(\u002c)" + kJpeg + R"("}]})";
  const std::string replay = VideoRequest(image + "," + direct, options);
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, Body(replay).get(), 11, 0, 4, host_allocator_,
      &chat, &failure_));
  ASSERT_EQ(chat.images.count, 3u);
  EXPECT_DOUBLE_EQ(chat.images.values[1].timestamp, 0.125);
  EXPECT_DOUBLE_EQ(chat.images.values[2].timestamp, 1.75);
  IREE_ASSERT_OK(loom_serve_text_input_prepare(
      &chat, nullptr, 16, &input, host_allocator_, &failure_.has_explanation));
  loom_serve_text_input_deinitialize(&input, host_allocator_);
  EXPECT_TRUE(loom_serve_text_chat_media_identity_equal_chat(&identity, &chat));
  loom_serve_text_chat_deinitialize(&chat);
  // Timestamps can change while encoded pixels, text, and model rows stay
  // equal.
  const std::string changed =
      VideoRequest(image + "," + video, R"({"fps":8,"frames_indices":[1,1]})");
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, Body(changed).get(), 12, 0, 4, host_allocator_,
      &chat, &failure_));
  IREE_ASSERT_OK(loom_serve_text_input_prepare(
      &chat, nullptr, 16, &input, host_allocator_, &failure_.has_explanation));
  loom_serve_text_input_deinitialize(&input, host_allocator_);
  EXPECT_FALSE(
      loom_serve_text_chat_media_identity_equal_chat(&identity, &chat));
  loom_serve_text_chat_media_identity_deinitialize(&identity);
  loom_serve_text_chat_deinitialize(&chat);
}

TEST_F(SourceChatPolicyTest, JpegSequencesUseDefaultTimingAndJsonEscapes) {
  if (!loom_service_media_image_codec(IREE_CODEC_IMAGE_FORMAT_JPEG)) {
    GTEST_SKIP() << "JPEG input is disabled in this build";
  }
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  std::string video = VideoMessage(std::string(kJpeg) + "," + kJpeg);
  // Escaped commas delimit frames just like literal commas. Escaped slashes
  // remain inside each borrowed base64 slice until image transport decoding.
  for (size_t i = video.find("data:"); i < video.size(); ++i) {
    if (video[i] == ',') {
      video.replace(i, 1, "\\u002C");
      i += 5;
    } else if (video[i] == '/') {
      video.insert(i, 1, '\\');
      ++i;
    }
  }
  const std::string body = Request(video, 4);
  loom_serve_text_chat_t chat = {};
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, Body(body).get(), 10, 0, 4, host_allocator_, &chat,
      &failure_));
  ASSERT_EQ(chat.images.count, 2u);
  EXPECT_DOUBLE_EQ(chat.images.values[0].timestamp, 0.0);
  EXPECT_DOUBLE_EQ(chat.images.values[1].timestamp, 1.0);
  loom_serve_text_chat_deinitialize(&chat);
}

TEST_F(SourceChatPolicyTest, RejectsInvalidVideoTransportAndTiming) {
  if (!loom_service_media_image_codec(IREE_CODEC_IMAGE_FORMAT_JPEG)) {
    GTEST_SKIP() << "JPEG input is disabled in this build";
  }
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string video = VideoMessage(std::string(kJpeg) + "," + kJpeg);
  const std::vector<std::string> invalid_options = {
      R"({"fps":0})",
      R"({"fps":-1})",
      R"({"fps":1e400})",
      R"({"fps":1e-320})",
      R"({"frames_indices":[]})",
      R"({"frames_indices":[0]})",
      R"({"frames_indices":[0,1,2]})",
      R"({"frames_indices":[0,-1]})",
      R"({"frames_indices":[1,0]})",
      R"({"frames_indices":[0,1.5]})",
      R"({"frames_indices":[0,"1"]})",
      R"({"total_num_frames":0})",
      R"({"total_num_frames":1})",
      R"({"duration":-1})",
      R"({"duration":1e400})",
      R"({"num_frames":1})",
      R"({"do_sample_frames":true})"};
  std::vector<std::string> invalid;
  for (const auto& options : invalid_options) {
    invalid.push_back(VideoRequest(video, options));
  }
  for (const auto& frames : {std::string(), std::string(kPam),
                             std::string(kJpeg) + ",", "," + std::string(kJpeg),
                             std::string(kJpeg) + "," + kJpeg + "," + kJpeg +
                                 "," + kJpeg + "," + kJpeg}) {
    invalid.push_back(Request(VideoMessage(frames), 4));
  }
  invalid.push_back(Request(
      R"({"role":"user","content":[{"type":"video_url","video_url":{"url":"https://example.com/clip.mp4"}}]})",
      4));
  for (const auto& body : invalid) {
    SCOPED_TRACE(body);
    loom_serve_text_chat_t chat = {};
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_serve_text_chat_initialize(
                              policy, policy->name, Body(body).get(), 10, 0, 4,
                              host_allocator_, &chat, &failure_));
    EXPECT_EQ(chat.images.count, 0u);
    EXPECT_EQ(chat.projections.count, 0u);
    loom_serve_text_chat_deinitialize(&chat);
  }
}

TEST_F(SourceChatPolicyTest, ExplicitAllFramesDoesNotTruncateAtDefaultLimit) {
  if (!loom_service_media_image_codec(IREE_CODEC_IMAGE_FORMAT_JPEG)) {
    GTEST_SKIP() << "JPEG input is disabled in this build";
  }
  auto policy = *loom_serve_test_text_policy_chat(policy_owner_);
  policy.images.maximum_count = 64;
  std::string frames = kJpeg;
  for (size_t i = 1; i < 32; ++i) {
    frames += "," + std::string(kJpeg);
  }
  std::string body = Request(VideoMessage(frames), 4);
  loom_serve_text_chat_t chat = {};
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      &policy, policy.name, Body(body).get(), 10, 0, 4, host_allocator_, &chat,
      &failure_));
  EXPECT_EQ(chat.images.count, 32u);
  loom_serve_text_chat_deinitialize(&chat);

  frames += "," + std::string(kJpeg);
  body = Request(VideoMessage(frames), 4);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_text_chat_initialize(
                            &policy, policy.name, Body(body).get(), 10, 0, 4,
                            host_allocator_, &chat, &failure_));
  EXPECT_EQ(chat.images.count, 0u);
  body = VideoRequest(VideoMessage(frames), R"({"num_frames":-1})");
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      &policy, policy.name, Body(body).get(), 10, 0, 4, host_allocator_, &chat,
      &failure_));
  EXPECT_EQ(chat.images.count, 33u);
  EXPECT_DOUBLE_EQ(chat.images.values[32].timestamp, 32.0);
  loom_serve_text_chat_deinitialize(&chat);
}

TEST_F(SourceChatPolicyTest, RetainedHistoryRequiresExactOrderedMedia) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string first_body = Request(
      ImageMessage("x", "image/x-portable-arbitrarymap", kPam, "low", ""), 4);
  const auto continuation =
      [&](const std::string& before, const std::string& mime_type,
          const std::string& base64, const std::string& detail,
          const std::string& after) {
        return Request(ImageMessage(before, mime_type, base64, detail, after) +
                           "," + Message("assistant", "b") + "," +
                           Message("user", "x"),
                       4);
      };
  loom_serve_text_chat_t first = {};
  loom_serve_text_chat_t matching = {};
  loom_serve_text_chat_t different_image = {};
  loom_serve_text_chat_t different_detail = {};
  loom_serve_text_chat_t different_placement = {};
  if (!loom_service_media_image_codec(IREE_CODEC_IMAGE_FORMAT_PAM)) {
    IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED,
                          loom_serve_text_chat_initialize(
                              policy, policy->name, Body(first_body).get(), 10,
                              0, 4, host_allocator_, &first, &failure_));
    return;
  }
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, Body(first_body).get(), 10, 0, 4, host_allocator_,
      &first, &failure_));
  const std::string matching_body =
      continuation("x", "image/x-portable-arbitrarymap", kPam, "low", "");
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, Body(matching_body).get(), 11, 0, 4,
      host_allocator_, &matching, &failure_));
  const std::string different_image_body =
      continuation("x", "image/x-portable-arbitrarymap", kAlphaPam, "low", "");
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, Body(different_image_body).get(), 12, 0, 4,
      host_allocator_, &different_image, &failure_));
  const std::string different_detail_body =
      continuation("x", "image/x-portable-arbitrarymap", kPam, "high", "");
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, Body(different_detail_body).get(), 13, 0, 4,
      host_allocator_, &different_detail, &failure_));
  const std::string different_placement_body =
      continuation("", "image/x-portable-arbitrarymap", kPam, "low", "x");
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, Body(different_placement_body).get(), 14, 0, 4,
      host_allocator_, &different_placement, &failure_));

  loom_serve_text_input_t input = {};
  IREE_ASSERT_OK(loom_serve_text_input_prepare(
      &first, nullptr, 96, &input, host_allocator_, &failure_.has_explanation));
  loom_serve_text_chat_release_images(&first);
  EXPECT_EQ(first.images.values, nullptr);
  loom_serve_text_tool_calls_t tools;
  loom_serve_text_tool_calls_initialize(host_allocator_, &tools);
  loom_serve_text_chat_scratch_t completion_scratch;
  loom_serve_text_chat_scratch_initialize(host_allocator_, &completion_scratch);
  loom_serve_text_chat_completion_failure_t failure;
  loom_serve_text_chat_completion_t completion = {};
  IREE_ASSERT_OK(loom_serve_text_chat_complete(
      &first, IREE_SV("b"), false, 10, &tools, &completion_scratch,
      host_allocator_, &completion, &failure));
  loom_serve_text_chat_completion_t retained = {};
  loom_serve_text_chat_completion_retain(&completion, &retained);
  loom_serve_text_chat_completion_deinitialize(&completion);
  const loom_serve_text_input_prefix_t prefix = {
      .completion = &retained,
      .position = input.count,
      .token = 1,
      .boundary = LOOM_SERVE_TEXT_CHAT_BOUNDARY_OPEN,
  };
  IREE_ASSERT_OK(loom_serve_text_input_prepare(&matching, &prefix, 96, &input,
                                               host_allocator_,
                                               &failure_.has_explanation));
  EXPECT_EQ(input.retained_count, 2u);
  EXPECT_EQ(input.media_span_count, 0u);
  EXPECT_EQ(matching.projections.values[0].identity.position, 1u);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_text_input_prepare(
                            &different_image, &prefix, 96, &input,
                            host_allocator_, &failure_.has_explanation));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_text_input_prepare(
                            &different_detail, &prefix, 96, &input,
                            host_allocator_, &failure_.has_explanation));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_text_input_prepare(
                            &different_placement, &prefix, 96, &input,
                            host_allocator_, &failure_.has_explanation));

  loom_serve_text_input_deinitialize(&input, host_allocator_);
  loom_serve_text_chat_completion_deinitialize(&retained);
  loom_serve_text_tool_calls_deinitialize(&tools);
  loom_serve_text_chat_scratch_deinitialize(&completion_scratch);
  loom_serve_text_chat_deinitialize(&different_placement);
  loom_serve_text_chat_deinitialize(&different_detail);
  loom_serve_text_chat_deinitialize(&different_image);
  loom_serve_text_chat_deinitialize(&matching);
  loom_serve_text_chat_deinitialize(&first);
}

TEST_F(SourceChatPolicyTest, ResponseFormatJsonObjectGatesAndRejectionRules) {
  const auto* base_policy = loom_serve_test_text_policy_chat(policy_owner_);
  // Without deployment constrained support: "text"/null succeed, "json_object"
  // and "json_schema" fail closed with INVALID_ARGUMENT (HTTP 400).
  loom_serve_text_request_failure_t failure = {};
  for (
      const char* valid : {
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}]})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":null})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"text"}})",
      }) {
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        base_policy, base_policy->name, Body(valid).get(), 1, 0, 16,
        host_allocator_, &chat, &failure));
    EXPECT_EQ(chat.grammar, nullptr);
    loom_serve_text_chat_deinitialize(&chat);
  }
  {
    const std::string body =
        R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_object"}})";
    loom_serve_text_chat_t chat = {};
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_serve_text_chat_initialize(
                              base_policy, base_policy->name, Body(body).get(),
                              1, 0, 16, host_allocator_, &chat, &failure));
  }

  // Build an exact pre-decoded ByteLevel tokenizer cache for policy gating.
  iree::tokenizer::testing::ScopedVocabBuilder vb;
  vb.AddToken(0, "{");
  vb.AddToken(1, "}");
  vb.AddToken(2, "a");
  vb.AddToken(3, "#", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  auto vocab = vb.Build();
  iree::tokenizer::testing::ScopedBuilder tb;
  iree_tokenizer_builder_set_segmenter(
      tb.get(), iree::tokenizer::testing::CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(
      tb.get(),
      iree::tokenizer::testing::CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(tb.get(), vocab.release());
  iree_tokenizer_decoder_t* dec = nullptr;
  IREE_ASSERT_OK(
      iree_tokenizer_decoder_byte_level_allocate(host_allocator_, &dec));
  iree_tokenizer_builder_set_decoder(tb.get(), dec);
  iree::tokenizer::testing::TokenizerPtr tokenizer(
      iree::tokenizer::testing::BuildTokenizer(tb.get()));
  loom_runtime_vocab_mask_cache_t* mask_cache = nullptr;
  IREE_ASSERT_OK(loom_runtime_vocab_mask_cache_create(
      tokenizer.get(), host_allocator_, &mask_cache));

  loom_serve_text_chat_policy_t policy = *base_policy;
  policy.constrained.supported = true;
  policy.constrained.vocab_cache = mask_cache;
  policy.constrained.model_vocab_size = 4;
  policy.constrained.eos_token = 3;

  // Accepted constrained combinations: json_object, stop:null, stop:[], and
  // tools with tool_choice:"none".
  for (
      const char* valid : {
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_object"}})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_object"},"stop":null})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_object"},"stop":[]})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_object"},"stop":""})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_object"},"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"none"})",
      }) {
    SCOPED_TRACE(valid);
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        &policy, policy.name, Body(valid).get(), 2, 0, 16, host_allocator_,
        &chat, &failure));
    EXPECT_NE(chat.grammar, nullptr);
    loom_serve_text_chat_deinitialize(&chat);
  }

  // Rejected combinations: non-empty stop, active tools,
  // unknown response_format type, json_schema with json_object.
  for (
      const char* invalid : {
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"xml"}})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_object","json_schema":{"name":"x"}}})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_object"},"stop":"}"})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_object"},"stop":["}"]})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_object"},"tools":[{"type":"function","function":{"name":"f"}}]})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_object"},"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"auto"})",
      }) {
    SCOPED_TRACE(invalid);
    loom_serve_text_chat_t chat = {};
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_serve_text_chat_initialize(
                              &policy, policy.name, Body(invalid).get(), 3, 0,
                              16, host_allocator_, &chat, &failure));
  }

  // Thinking gate: model declaring chat_reasoning() == SUPPORTED without
  // chat_constrained_state rejects json_object when thinking is enabled, and
  // allows it when enable_thinking:false or reasoning_effort:"none".
  policy.reasoning.support = LOOM_SERVE_REASONING_SUPPORTED;
  policy.reasoning.efforts = (1u << LOOM_SERVE_REASONING_EFFORT_NONE) |
                             (1u << LOOM_SERVE_REASONING_EFFORT_HIGH);
  policy.reasoning.default_effort = LOOM_SERVE_REASONING_EFFORT_HIGH;
  {
    // Omitted thinking controls fall back to default_effort (HIGH -> rejected).
    const std::string omitted_thinking =
        R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_object"}})";
    loom_serve_text_chat_t chat = {};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_chat_initialize(&policy, policy.name,
                                        Body(omitted_thinking).get(), 4, 0, 16,
                                        host_allocator_, &chat, &failure));
  }
  {
    const std::string disabled_thinking =
        R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_object"},"enable_thinking":false})";
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        &policy, policy.name, Body(disabled_thinking).get(), 5, 0, 16,
        host_allocator_, &chat, &failure));
    EXPECT_NE(chat.grammar, nullptr);
    loom_serve_text_chat_deinitialize(&chat);
  }
  {
    const loom_runtime_sources_t portable_sources = {
        .control = IREE_SV("portable_chat.loom"),
        .package = package_,
    };
    loom_runtime_compilation_report_t report = {};
    loom_serve_test_text_policy_t* portable_owner = nullptr;
    IREE_ASSERT_OK(loom_serve_test_text_policy_allocate(
        &portable_sources, IREE_SV("tokenizer.json"), IREE_SV("{}"), &report,
        host_allocator_, &portable_owner));
    loom_serve_text_chat_policy_t portable_policy =
        *loom_serve_test_text_policy_chat(portable_owner);
    portable_policy.constrained = policy.constrained;
    portable_policy.reasoning = policy.reasoning;

    const std::string kwargs_disabled =
        R"({"model":"portable-chat","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_object"},"chat_template_kwargs":{"enable_thinking":false}})";
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        &portable_policy, portable_policy.name, Body(kwargs_disabled).get(), 6,
        0, 16, host_allocator_, &chat, &failure));
    EXPECT_NE(chat.grammar, nullptr);
    loom_serve_text_chat_deinitialize(&chat);

    const std::string kwargs_enabled =
        R"({"model":"portable-chat","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_object"},"chat_template_kwargs":{"enable_thinking":true}})";
    loom_serve_text_chat_t bad_chat = {};
    iree_status_t bad_status = loom_serve_text_chat_initialize(
        &portable_policy, portable_policy.name, Body(kwargs_enabled).get(), 7,
        0, 16, host_allocator_, &bad_chat, &failure);
    EXPECT_EQ(iree_status_code(bad_status), IREE_STATUS_INVALID_ARGUMENT);
    const iree_string_view_t bad_msg = iree_status_message(bad_status);
    EXPECT_NE(std::string(bad_msg.data, bad_msg.size).find("disable thinking"),
              std::string::npos);
    iree_status_ignore(bad_status);

    // Unconstrained requests ignore constrained-only fields like duplicate
    // stop or non-object chat_template_kwargs while constrained rejects them.
    const std::string unconstrained_weird =
        R"({"model":"portable-chat","messages":[{"role":"user","content":"a"}],"chat_template_kwargs":123,"stop":"a","stop":"b"})";
    loom_serve_text_chat_t unc_chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        &portable_policy, portable_policy.name, Body(unconstrained_weird).get(),
        8, 0, 16, host_allocator_, &unc_chat, &failure));
    EXPECT_EQ(unc_chat.grammar, nullptr);
    loom_serve_text_chat_deinitialize(&unc_chat);

    const std::string constrained_bad_kwargs =
        R"({"model":"portable-chat","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_object"},"chat_template_kwargs":123})";
    loom_serve_text_chat_t bad_kwargs_chat = {};
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_serve_text_chat_initialize(
                              &portable_policy, portable_policy.name,
                              Body(constrained_bad_kwargs).get(), 9, 0, 16,
                              host_allocator_, &bad_kwargs_chat, &failure));

    // Empty-response probe agrees on shipped text policies: CONTENT when
    // thinking is inactive, and REASONING probe rejects even without
    // chat_reasoning() metadata when output_next enters reasoning mode.
    const loom_serve_text_chat_policy_t* shipped_policies[] = {
        base_policy, &portable_policy};
    for (const loom_serve_text_chat_policy_t* shipped_policy :
         shipped_policies) {
      loom_serve_text_chat_t probe_chat = {};
      const std::string text_req =
          "{\"model\":\"" +
          std::string(shipped_policy->name.data, shipped_policy->name.size) +
          R"(","messages":[{"role":"user","content":"a"}]})";
      IREE_ASSERT_OK(loom_serve_text_chat_initialize(
          shipped_policy, shipped_policy->name, Body(text_req).get(), 10, 0, 16,
          host_allocator_, &probe_chat, &failure));
      loom_serve_text_chat_output_t probe_out = {};
      IREE_ASSERT_OK(loom_serve_text_chat_output_next(
          &probe_chat, iree_string_view_empty(),
          LOOM_SERVE_TEXT_CHAT_OUTPUT_STREAMING, host_allocator_, &probe_out));
      EXPECT_EQ(probe_out.kind, LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT);
      loom_serve_text_chat_deinitialize(&probe_chat);
    }

    loom_serve_test_text_policy_free(portable_owner);
  }

  loom_runtime_vocab_mask_cache_free(mask_cache);
}

TEST_F(SourceChatPolicyTest,
       ResponseFormatJsonSchemaAdmissionAndRejectionRules) {
  const auto* base_policy = loom_serve_test_text_policy_chat(policy_owner_);

  iree::tokenizer::testing::ScopedVocabBuilder vb;
  vb.AddToken(0, "{");
  vb.AddToken(1, "}");
  vb.AddToken(2, "a");
  vb.AddToken(3, "#", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  auto vocab = vb.Build();
  iree::tokenizer::testing::ScopedBuilder tb;
  iree_tokenizer_builder_set_segmenter(
      tb.get(), iree::tokenizer::testing::CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(
      tb.get(),
      iree::tokenizer::testing::CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(tb.get(), vocab.release());
  iree_tokenizer_decoder_t* dec = nullptr;
  IREE_ASSERT_OK(
      iree_tokenizer_decoder_byte_level_allocate(host_allocator_, &dec));
  iree_tokenizer_builder_set_decoder(tb.get(), dec);
  iree::tokenizer::testing::TokenizerPtr tokenizer(
      iree::tokenizer::testing::BuildTokenizer(tb.get()));
  loom_runtime_vocab_mask_cache_t* mask_cache = nullptr;
  IREE_ASSERT_OK(loom_runtime_vocab_mask_cache_create(
      tokenizer.get(), host_allocator_, &mask_cache));

  loom_serve_text_chat_policy_t policy = *base_policy;
  policy.constrained.supported = true;
  policy.constrained.vocab_cache = mask_cache;
  policy.constrained.model_vocab_size = 4;
  policy.constrained.eos_token = 3;

  loom_serve_text_request_failure_t failure = {};
  // Without deployment constrained support, json_schema fails closed.
  {
    const char* req =
        R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"s","schema":{"type":"object"}}}})";
    loom_serve_text_chat_t chat = {};
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_serve_text_chat_initialize(
                              base_policy, base_policy->name, Body(req).get(),
                              1, 0, 16, host_allocator_, &chat, &failure));
  }

  // Accepted json_schema requests under uniform 4-Bucket policy (strict
  // defaults false; metadata & x-* ignored in both modes; decimal number
  // bounds and required keys outside properties when open/omitted in
  // non-strict mode are accepted; strict:true accepts closed objects and true
  // boolean schema).
  for (
      const char* valid : {
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"User_1-v","description":"desc","schema":{"type":"object","x-ignored":1}}}})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"s_false","strict":false,"schema":{"type":"number","minimum":0.5}}}})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"req_open","strict":false,"schema":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a","extra"]}}}})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"s_true","strict":true,"schema":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"x-extra":1,"additionalProperties":false}}}})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"num_true","strict":true,"schema":{"type":"number","minimum":0.5}}}})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"bool_true","strict":true,"schema":true}}})",
      }) {
    SCOPED_TRACE(valid);
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        &policy, policy.name, Body(valid).get(), 2, 0, 16, host_allocator_,
        &chat, &failure));
    EXPECT_NE(chat.grammar, nullptr);
    loom_serve_text_chat_deinitialize(&chat);
  }

  // Invalid json_schema shapes, names, strict violations, Bucket-4 keywords,
  // overlapping oneOf, and cycles -> 400 in both strict and non-strict modes.
  const std::string long_name(65, 'a');
  const std::string bad_long_name_req =
      R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":")" +
      long_name + R"(","schema":{"type":"object"}}}})";
  for (
      const char* invalid : {
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema"}})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"","schema":{"type":"object"}}}})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"bad name!","schema":{"type":"object"}}}})",
          bad_long_name_req.c_str(),
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"ok"}}})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"ok","strict":"yes","schema":{"type":"object"}}}})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"ok","schema":false}}})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"unk_false","strict":false,"schema":{"type":"number","minimum":0.5,"unknown_kw":true}}}})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"mul_false","strict":false,"schema":{"type":"integer","multipleOf":2}}}})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"oneof_overlap","strict":false,"schema":{"oneOf":[{"type":"string"},{"type":"string","minLength":1}]}}}})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"ok","strict":true,"schema":{"type":"object"}}}})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"ok","schema":{"$ref":"#/$defs/a","$defs":{"a":{"$ref":"#/$defs/a"}}}}}})",
          R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"ok","schema":{"type":"object"}}},"tools":[{"type":"function","function":{"name":"f"}}]})",
      }) {
    SCOPED_TRACE(invalid);
    loom_serve_text_chat_t chat = {};
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_serve_text_chat_initialize(
                              &policy, policy.name, Body(invalid).get(), 3, 0,
                              16, host_allocator_, &chat, &failure));
  }

  // Compile caps map to OUT_OF_RANGE (HTTP 400 via http.c, not 503).
  {
    std::string pad(66000, ' ');
    std::string big_schema =
        R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"cap_bytes","schema":{"type":"object",)" +
        pad + R"("additionalProperties":false}}}})";
    loom_serve_text_chat_t chat = {};
    IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                          loom_serve_text_chat_initialize(
                              &policy, policy.name, Body(big_schema).get(), 4,
                              0, 16, host_allocator_, &chat, &failure));
  }
  {
    std::string props;
    for (int i = 0; i < 129; ++i) {
      if (i) {
        props += ",";
      }
      props += "\"p" + std::to_string(i) + "\":{\"type\":\"integer\"}";
    }
    std::string big_props =
        R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"cap_props","schema":{"type":"object","properties":{)" +
        props + R"(},"additionalProperties":false}}}})";
    loom_serve_text_chat_t chat = {};
    IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                          loom_serve_text_chat_initialize(
                              &policy, policy.name, Body(big_props).get(), 5, 0,
                              16, host_allocator_, &chat, &failure));
  }
  {
    std::string lits;
    for (int i = 0; i < 513; ++i) {
      if (i) {
        lits += ",";
      }
      lits += std::to_string(i);
    }
    std::string big_enum =
        R"({"model":"fixture-text","messages":[{"role":"user","content":"a"}],"response_format":{"type":"json_schema","json_schema":{"name":"cap_enum","schema":{"enum":[)" +
        lits + R"(]}}}})";
    loom_serve_text_chat_t chat = {};
    IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                          loom_serve_text_chat_initialize(
                              &policy, policy.name, Body(big_enum).get(), 6, 0,
                              16, host_allocator_, &chat, &failure));
  }

  loom_runtime_vocab_mask_cache_free(mask_cache);
}

TEST_F(SourceChatPolicyTest,
       ConstrainedStateThinkingAndToolPrefixAdmissionRules) {
  loom_serve_text_request_failure_t failure = {};
  iree::tokenizer::testing::ScopedVocabBuilder vb;
  vb.AddToken(0, "{");
  vb.AddToken(1, "}");
  vb.AddToken(2, "a");
  vb.AddToken(3, "#", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  auto vocab = vb.Build();
  iree::tokenizer::testing::ScopedBuilder tb;
  iree_tokenizer_builder_set_segmenter(
      tb.get(), iree::tokenizer::testing::CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(
      tb.get(),
      iree::tokenizer::testing::CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(tb.get(), vocab.release());
  iree_tokenizer_decoder_t* dec = nullptr;
  IREE_ASSERT_OK(
      iree_tokenizer_decoder_byte_level_allocate(host_allocator_, &dec));
  iree_tokenizer_builder_set_decoder(tb.get(), dec);
  iree::tokenizer::testing::TokenizerPtr tokenizer(
      iree::tokenizer::testing::BuildTokenizer(tb.get()));
  loom_runtime_vocab_mask_cache_t* mask_cache = nullptr;
  IREE_ASSERT_OK(loom_runtime_vocab_mask_cache_create(
      tokenizer.get(), host_allocator_, &mask_cache));

  // Build an uncarded test control source exporting @chat_constrained_state
  // with configurable reasoning state and non-empty tool_prefix.
  const std::string control_src = R"(
func.def public @model_name() -> (buffer) {
  %n = buffer.constant utf8("cs-model") : buffer
  func.return %n : buffer
}
func.def public @chat_reasoning() -> (i32, i32, i32) {
  %c1 = scalar.constant 1 : i32
  %c0 = scalar.constant 0 : i32
  func.return %c1, %c0, %c0 : i32, i32, i32
}
func.def public @chat_image_limits() -> (i64, i64, i64, i64, i64) {
  %c0 = scalar.constant 0 : i64
  func.return %c0, %c0, %c0, %c0, %c0 : i64, i64, i64, i64, i64
}
func.def public @request_defaults(%options: buffer) -> (buffer) {
  %e = buffer.constant utf8("") : buffer
  func.return %e : buffer
}
func.def public @request_options(%defaults: buffer, %request: buffer, %nonce: i64) -> (buffer) {
  func.return %request : buffer
}
func.def public @chat_begin(%request: buffer, %tools: buffer) -> (buffer, i64) {
  %e = buffer.constant utf8("") : buffer
  %c0 = scalar.constant 0 : i64
  func.return %e, %c0 : buffer, i64
}
func.def public @chat_message(%raw: buffer, %role: buffer, %content: buffer, %parts: buffer, %frames: buffer, %reasoning: buffer, %calls: buffer, %state: i64, %ordinal: i64, %fields: i64, %part_count: i64) -> (buffer, i64, buffer, i64) {
  %c0 = scalar.constant 0 : i64
  %e = buffer.constant utf8("") : buffer
  func.return %content, %state, %e, %c0 : buffer, i64, buffer, i64
}
func.def public @chat_end(%state: i64) -> (buffer, i64) {
  %e = buffer.constant utf8("") : buffer
  %c1 = scalar.constant 1 : i64
  func.return %e, %c1 : buffer, i64
}
func.def public @render_tool(%name: buffer, %arguments: buffer, %ordinal: i64) -> (buffer, i64) {
  %c0 = scalar.constant 0 : i64
  %e = buffer.constant utf8("") : buffer
  func.return %e, %c0 : buffer, i64
}
func.def public @parse_tools(%schemas: buffer, %response: buffer, %truncated: i64) -> (buffer) {
  %e = buffer.constant utf8("[]") : buffer
  func.return %e : buffer
}
func.def public @prepare_input(%text: buffer, %markers: buffer, %marker_count: i64, %format: i32, %boundary: i32, %capacity: i64) -> (buffer, i64, buffer) {
  %e = buffer.constant utf8("") : buffer
  %c0 = scalar.constant 0 : i64
  func.return %e, %c0, %e : buffer, i64, buffer
}
func.def public @output_next(%response: buffer, %previous: i64, %state: i64, %phase: i32) -> (i64, i64, i64, i64) {
  %len = buffer.length %response
  %end = index.cast %len : offset to i64
  %c2 = scalar.constant 2 : i64
  func.return %c2, %previous, %end, %state : i64, i64, i64, i64
}
func.def public @complete_text(%prompt: buffer, %response: buffer, %content: buffer, %reasoning: buffer, %tools: buffer, %initial_state: i64, %final_state: i64) -> (buffer, i32) {
  %c1 = scalar.constant 1 : i32
  func.return %prompt, %c1 : buffer, i32
}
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
}
)";
  const iree_file_toc_t* entries = loom_chat_policy_data_create();
  std::vector<loom_runtime_package_file_t> files;
  files.reserve(loom_chat_policy_data_size() + 1);
  for (size_t i = 0; i < loom_chat_policy_data_size(); ++i) {
    files.push_back({
        .path = iree_make_cstring_view(entries[i].name),
        .contents = iree_make_const_byte_span(entries[i].data, entries[i].size),
    });
  }
  files.push_back({
      .path = IREE_SVL("cs_control.loom"),
      .contents =
          iree_make_const_byte_span(control_src.data(), control_src.size()),
  });
  loom_runtime_package_t* cs_package = nullptr;
  IREE_ASSERT_OK(loom_runtime_package_create(
      IREE_SV("model.json"), files.size(), files.data(),
      iree_allocator_system(), &cs_package));
  const loom_runtime_sources_t cs_sources = {
      .control = IREE_SV("cs_control.loom"),
      .package = cs_package,
  };
  loom_runtime_compilation_report_t report = {};
  loom_serve_test_text_policy_t* cs_owner = nullptr;
  IREE_ASSERT_OK(loom_serve_test_text_policy_allocate(
      &cs_sources, IREE_SV("tokenizer.json"), IREE_SV("{}"), &report,
      host_allocator_, &cs_owner));
  loom_serve_text_chat_policy_t* cs_policy =
      loom_serve_test_text_policy_chat_mutable(cs_owner);
  EXPECT_TRUE(cs_policy->has_constrained_state);
  IREE_ASSERT_OK(loom_serve_text_chat_policy_bind_constrained(
      cs_policy, nullptr, mask_cache, 4, 3, host_allocator_));

  // Thinking enabled starts in mode REASONING with "</think>".
  // Subsequent requests reuse the policy-level delimiter_cache mask.
  {
    const char* req =
        R"({"model":"cs-model","messages":[{"role":"user","content":"a"}],"enable_thinking":true,"response_format":{"type":"json_object"}})";
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        cs_policy, cs_policy->name, Body(req).get(), 1, 0, 16, host_allocator_,
        &chat, &failure));
    EXPECT_NE(chat.grammar, nullptr);
    EXPECT_TRUE(loom_serve_text_chat_is_constrained(&chat));
    EXPECT_EQ(chat.constrained.mode, LOOM_SERVE_TEXT_CONSTRAINED_REASONING);
    EXPECT_EQ(std::string(chat.constrained.closing_delimiter,
                          chat.constrained.closing_delimiter_len),
              "</think>");
    const uint32_t* mask = nullptr;
    IREE_ASSERT_OK(loom_serve_text_chat_compute_token_mask(
        &chat, iree_string_view_empty(), &mask));
    EXPECT_NE(mask, nullptr);
    EXPECT_NE(cs_policy->constrained.delimiter_cache, nullptr);

    // Second request reuses policy cache without failure.
    loom_serve_text_chat_t chat2 = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        cs_policy, cs_policy->name, Body(req).get(), 7, 0, 16, host_allocator_,
        &chat2, &failure));
    const uint32_t* mask2 = nullptr;
    IREE_ASSERT_OK(loom_serve_text_chat_compute_token_mask(
        &chat2, iree_string_view_empty(), &mask2));
    EXPECT_NE(mask2, nullptr);
    // Remaining in REASONING after closing delimiter tail fails closed.
    const uint32_t* bad_tail_mask = nullptr;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INTERNAL,
                          loom_serve_text_chat_compute_token_mask(
                              &chat2, IREE_SV("a</think>\n"), &bad_tail_mask));
    loom_serve_text_chat_deinitialize(&chat2);
    loom_serve_text_chat_deinitialize(&chat);
  }

  // tools + tool_choice:"auto" and "required"/named keep the grammar armed:
  // "required" compiles and checks the schema and forces tool_prefix.
  {
    const char* auto_req =
        R"({"model":"cs-model","messages":[{"role":"user","content":"a"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"auto","response_format":{"type":"json_object"}})";
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        cs_policy, cs_policy->name, Body(auto_req).get(), 2, 0, 16,
        host_allocator_, &chat, &failure));
    EXPECT_NE(chat.grammar, nullptr);
    EXPECT_TRUE(chat.constrained.tools_enabled);
    EXPECT_FALSE(chat.constrained.tool_choice_required);
    loom_serve_text_chat_deinitialize(&chat);
  }
  for (
      const char* req : {
          R"({"model":"cs-model","messages":[{"role":"user","content":"a"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"required","response_format":{"type":"json_object"}})",
          R"({"model":"cs-model","messages":[{"role":"user","content":"a"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":{"type":"function","function":{"name":"f"}},"response_format":{"type":"json_object"}})",
      }) {
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        cs_policy, cs_policy->name, Body(req).get(), 3, 0, 16, host_allocator_,
        &chat, &failure));
    EXPECT_NE(chat.grammar, nullptr);
    EXPECT_TRUE(chat.constrained.tools_enabled);
    EXPECT_TRUE(chat.constrained.tool_choice_required);
    EXPECT_TRUE(loom_serve_text_chat_is_constrained(&chat));
    EXPECT_EQ(chat.constrained.mode, LOOM_SERVE_TEXT_CONSTRAINED_REASONING);
    loom_serve_text_chat_deinitialize(&chat);
  }
  {
    const char* req_bad_schema =
        R"({"model":"cs-model","messages":[{"role":"user","content":"a"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"required","response_format":{"type":"json_schema","json_schema":{"name":"bad","schema":false}}})";
    loom_serve_text_chat_t chat = {};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_chat_initialize(cs_policy, cs_policy->name,
                                        Body(req_bad_schema).get(), 4, 0, 16,
                                        host_allocator_, &chat, &failure));
  }
  {
    const char* req_bad_tc =
        R"({"model":"cs-model","messages":[{"role":"user","content":"a"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"bogus","response_format":{"type":"json_object"}})";
    loom_serve_text_chat_t chat = {};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_chat_initialize(cs_policy, cs_policy->name,
                                        Body(req_bad_tc).get(), 5, 0, 16,
                                        host_allocator_, &chat, &failure));
  }

  // "special":true delimiter or tool_prefix rejects bind_constrained cleanly.
  {
    iree::tokenizer::testing::ScopedVocabBuilder svb;
    svb.AddToken(0, "{");
    svb.AddToken(1, "}");
    svb.AddToken(2, "</think>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
    svb.AddToken(3, "#", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
    auto svoc = svb.Build();
    iree::tokenizer::testing::ScopedBuilder stb;
    iree_tokenizer_builder_set_segmenter(
        stb.get(), iree::tokenizer::testing::CreateWhitespaceSegmenter());
    iree_tokenizer_builder_set_model(
        stb.get(),
        iree::tokenizer::testing::CreateBPEModelIgnoreMerges(svoc.get()));
    iree_tokenizer_builder_set_vocab(stb.get(), svoc.release());
    iree_tokenizer_decoder_t* sdec = nullptr;
    IREE_ASSERT_OK(
        iree_tokenizer_decoder_byte_level_allocate(host_allocator_, &sdec));
    iree_tokenizer_builder_set_decoder(stb.get(), sdec);
    iree::tokenizer::testing::TokenizerPtr stok(
        iree::tokenizer::testing::BuildTokenizer(stb.get()));
    loom_runtime_vocab_mask_cache_t* smask = nullptr;
    IREE_ASSERT_OK(loom_runtime_vocab_mask_cache_create(
        stok.get(), host_allocator_, &smask));
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_chat_policy_bind_constrained(cs_policy, nullptr, smask,
                                                     4, 3, host_allocator_));
    loom_runtime_vocab_mask_cache_free(smask);
  }
  {
    iree::tokenizer::testing::ScopedVocabBuilder tvb;
    tvb.AddToken(0, "{");
    tvb.AddToken(1, "</think>");
    tvb.AddToken(2, "<tool_call>", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
    tvb.AddToken(3, "#", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
    auto tvoc = tvb.Build();
    iree::tokenizer::testing::ScopedBuilder ttb;
    iree_tokenizer_builder_set_segmenter(
        ttb.get(), iree::tokenizer::testing::CreateWhitespaceSegmenter());
    iree_tokenizer_builder_set_model(
        ttb.get(),
        iree::tokenizer::testing::CreateBPEModelIgnoreMerges(tvoc.get()));
    iree_tokenizer_builder_set_vocab(ttb.get(), tvoc.release());
    iree_tokenizer_decoder_t* tdec = nullptr;
    IREE_ASSERT_OK(
        iree_tokenizer_decoder_byte_level_allocate(host_allocator_, &tdec));
    iree_tokenizer_builder_set_decoder(ttb.get(), tdec);
    iree::tokenizer::testing::TokenizerPtr ttok(
        iree::tokenizer::testing::BuildTokenizer(ttb.get()));
    loom_runtime_vocab_mask_cache_t* tmask = nullptr;
    IREE_ASSERT_OK(loom_runtime_vocab_mask_cache_create(
        ttok.get(), host_allocator_, &tmask));
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_chat_policy_bind_constrained(cs_policy, nullptr, tmask,
                                                     4, 3, host_allocator_));
    loom_runtime_vocab_mask_cache_free(tmask);
  }

  // Empty tool_prefix in state 0 still rejects active tools.
  {
    std::string empty_tool_src = control_src;
    const size_t pos = empty_tool_src.find(R"(utf8("<tool_call>"))");
    ASSERT_NE(pos, std::string::npos);
    empty_tool_src.replace(pos, strlen(R"(utf8("<tool_call>"))"),
                           R"(utf8(""))");
    files.back().contents =
        iree_make_const_byte_span(empty_tool_src.data(), empty_tool_src.size());
    loom_runtime_package_t* no_tool_pkg = nullptr;
    IREE_ASSERT_OK(loom_runtime_package_create(
        IREE_SV("model.json"), files.size(), files.data(),
        iree_allocator_system(), &no_tool_pkg));
    const loom_runtime_sources_t nt_sources = {
        .control = IREE_SV("cs_control.loom"),
        .package = no_tool_pkg,
    };
    loom_runtime_compilation_report_t nt_report = {};
    loom_serve_test_text_policy_t* nt_owner = nullptr;
    IREE_ASSERT_OK(loom_serve_test_text_policy_allocate(
        &nt_sources, IREE_SV("tokenizer.json"), IREE_SV("{}"), &nt_report,
        host_allocator_, &nt_owner));
    loom_serve_text_chat_policy_t* nt_policy =
        loom_serve_test_text_policy_chat_mutable(nt_owner);
    IREE_ASSERT_OK(loom_serve_text_chat_policy_bind_constrained(
        nt_policy, nullptr, mask_cache, 4, 3, host_allocator_));
    const char* req_tools =
        R"({"model":"cs-model","messages":[{"role":"user","content":"a"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"auto","response_format":{"type":"json_object"}})";
    loom_serve_text_chat_t chat = {};
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_serve_text_chat_initialize(
                              nt_policy, nt_policy->name, Body(req_tools).get(),
                              6, 0, 16, host_allocator_, &chat, &failure));
    loom_serve_test_text_policy_free(nt_owner);
    loom_runtime_package_release(no_tool_pkg);
  }

  // Verify carded resolution of @text_chat_constrained_state_v2 using
  // fixture service.loom plus an explicit chat_constrained_state wrapper.
  {
    std::string service_src;
    for (size_t i = 0; i < loom_chat_policy_data_size(); ++i) {
      if (strcmp(entries[i].name, "service.loom") == 0) {
        service_src.assign(reinterpret_cast<const char*>(entries[i].data),
                           entries[i].size);
        break;
      }
    }
    ASSERT_FALSE(service_src.empty());
    service_src += R"(

func.decl @chat_constrained_state(%state: i64) -> (i32, buffer, buffer)

func.def public @text_chat_constrained_state_v2(%state: i64) -> (i32, buffer, buffer) {
  %mode, %delim, %tool = func.call @chat_constrained_state(%state) : (i64) -> (i32, buffer, buffer)
  func.return %mode, %delim, %tool : i32, buffer, buffer
}
)";
    static constexpr char kCardJson[] = R"({
      "schema_version": 1,
      "model": {"id": "cs/card", "name": "CS"},
      "programs": {"source": {"inputs": ["cs_control.loom", "cs_service.loom"], "libraries": []}},
      "services": {"chat": {"kind": "text", "version": 2}},
      "variants": {"fixture": {"services": {"chat": {"programs": ["source"]}}}}
    })";
    std::vector<loom_runtime_package_file_t> card_files = files;
    card_files.back().contents =
        iree_make_const_byte_span(control_src.data(), control_src.size());
    card_files.push_back({
        .path = IREE_SVL("cs_service.loom"),
        .contents =
            iree_make_const_byte_span(service_src.data(), service_src.size()),
    });
    card_files.push_back({
        .path = IREE_SVL("card.json"),
        .contents = iree_make_const_byte_span(kCardJson, strlen(kCardJson)),
    });
    loom_runtime_package_t* card_pkg = nullptr;
    IREE_ASSERT_OK(loom_runtime_package_create(
        IREE_SV("model.json"), card_files.size(), card_files.data(),
        iree_allocator_system(), &card_pkg));
    const loom_runtime_sources_t card_sources = {
        .package = card_pkg,
        .reference = {.path = IREE_SVL("card.json")},
    };
    loom_runtime_compilation_report_t card_report = {};
    loom_serve_test_text_policy_t* card_owner = nullptr;
    IREE_ASSERT_OK(loom_serve_test_text_policy_allocate(
        &card_sources, IREE_SV("tokenizer.json"), IREE_SV("{}"), &card_report,
        host_allocator_, &card_owner));
    loom_serve_text_chat_policy_t* card_policy =
        loom_serve_test_text_policy_chat_mutable(card_owner);
    EXPECT_TRUE(card_policy->has_constrained_state);
    IREE_ASSERT_OK(loom_serve_text_chat_policy_bind_constrained(
        card_policy, nullptr, mask_cache, 4, 3, host_allocator_));
    const char* req =
        R"({"model":"cs-model","messages":[{"role":"user","content":"a"}],"enable_thinking":true,"response_format":{"type":"json_object"}})";
    loom_serve_text_chat_t chat = {};
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        card_policy, card_policy->name, Body(req).get(), 8, 0, 16,
        host_allocator_, &chat, &failure));
    EXPECT_EQ(chat.constrained.mode, LOOM_SERVE_TEXT_CONSTRAINED_REASONING);
    EXPECT_EQ(std::string(chat.constrained.closing_delimiter,
                          chat.constrained.closing_delimiter_len),
              "</think>");
    loom_serve_text_chat_deinitialize(&chat);
    loom_serve_test_text_policy_free(card_owner);
    loom_runtime_package_release(card_pkg);
  }

  loom_serve_test_text_policy_free(cs_owner);
  loom_runtime_package_release(cs_package);
  loom_runtime_vocab_mask_cache_free(mask_cache);
}

TEST_F(SourceChatPolicyTest,
       LazyConstrainedToolPrefixCacheAndTransitionFaults) {
  loom_serve_text_request_failure_t failure = {};
  // Build a runtime tokenizer wrapped in loom_runtime_tokenizer_cache so
  // bind_constrained receives vocab_cache == NULL (matching production
  // control.c) and builds/populates tool_prefix masks lazily.
  const iree_string_view_t tok_id = IREE_SV("lazy-constrained-tok.json");
  const loomc_source_options_t src_opts = {
      .type = LOOMC_STRUCTURE_TYPE_SOURCE_OPTIONS,
      .structure_size = sizeof(src_opts),
      .identifier = loomc_make_string_view(tok_id.data, tok_id.size),
      .contents = loomc_make_byte_span(tok_id.data, tok_id.size),
      .storage = LOOMC_SOURCE_STORAGE_COPY,
  };
  loomc_source_t* tok_source = nullptr;
  IREE_ASSERT_OK(iree_status_from_loomc(
      loomc_source_create(&src_opts, loomc_allocator_system(), &tok_source)));

  loom_runtime_tokenizer_cache_t* tok_cache = nullptr;
  IREE_ASSERT_OK(
      loom_runtime_tokenizer_cache_allocate(host_allocator_, &tok_cache));
  struct Sub {
    loom_runtime_tokenizer_subscription_t sub = {};
    iree_status_t status = iree_ok_status();
    loom_runtime_tokenizer_t* tok = nullptr;
  } sub;
  sub.sub.completion = [](void*, iree_status_t s, loom_runtime_tokenizer_t* t) {
    (void)t;
    iree_status_ignore(s);
  };
  loom_runtime_tokenizer_acquisition_t acq =
      LOOM_RUNTIME_TOKENIZER_ACQUISITION_PRODUCER;
  loom_runtime_tokenizer_t* rt_tok = nullptr;
  IREE_ASSERT_OK(loom_runtime_tokenizer_cache_acquire(tok_cache, tok_source,
                                                      &sub.sub, &acq, &rt_tok));
  ASSERT_EQ(acq, LOOM_RUNTIME_TOKENIZER_ACQUISITION_PRODUCER);

  iree::tokenizer::testing::ScopedVocabBuilder vb;
  vb.AddToken(0, "{");
  vb.AddToken(1, "}");
  vb.AddToken(2, "<tool_call>");
  vb.AddToken(3, "#", IREE_TOKENIZER_TOKEN_ATTR_SPECIAL);
  auto vocab = vb.Build();
  iree::tokenizer::testing::ScopedBuilder tb;
  iree_tokenizer_builder_set_segmenter(
      tb.get(), iree::tokenizer::testing::CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(
      tb.get(),
      iree::tokenizer::testing::CreateBPEModelIgnoreMerges(vocab.get()));
  iree_tokenizer_builder_set_vocab(tb.get(), vocab.release());
  iree_tokenizer_decoder_t* dec = nullptr;
  IREE_ASSERT_OK(
      iree_tokenizer_decoder_byte_level_allocate(host_allocator_, &dec));
  iree_tokenizer_builder_set_decoder(tb.get(), dec);
  IREE_ASSERT_OK(loom_runtime_tokenizer_cache_complete(
      tok_cache, tok_source, iree_ok_status(),
      iree::tokenizer::testing::BuildTokenizer(tb.get()), &rt_tok));
  ASSERT_NE(rt_tok, nullptr);
  EXPECT_EQ(loom_runtime_tokenizer_vocab_mask_cache(rt_tok), nullptr);

  // Build control program where state 0 is CONTENT ("<tool_call>"), state 1 is
  // REASONING ("</think>"), and state 2 (transition fault) returns special
  // token "#" as tool_prefix while state 1 -> 2 is emitted by output_next.
  const std::string control_src = R"(
func.def public @model_name() -> (buffer) {
  %n = buffer.constant utf8("cs-model") : buffer
  func.return %n : buffer
}
func.def public @chat_reasoning() -> (i32, i32, i32) {
  %c1 = scalar.constant 1 : i32
  %c0 = scalar.constant 0 : i32
  func.return %c1, %c0, %c0 : i32, i32, i32
}
func.def public @chat_image_limits() -> (i64, i64, i64, i64, i64) {
  %c0 = scalar.constant 0 : i64
  func.return %c0, %c0, %c0, %c0, %c0 : i64, i64, i64, i64, i64
}
func.def public @request_defaults(%options: buffer) -> (buffer) {
  %e = buffer.constant utf8("") : buffer
  func.return %e : buffer
}
func.def public @request_options(%defaults: buffer, %request: buffer, %nonce: i64) -> (buffer) {
  func.return %request : buffer
}
func.def public @chat_begin(%request: buffer, %tools: buffer) -> (buffer, i64) {
  %e = buffer.constant utf8("") : buffer
  %c0 = scalar.constant 0 : i64
  func.return %e, %c0 : buffer, i64
}
func.def public @chat_message(%raw: buffer, %role: buffer, %content: buffer, %parts: buffer, %frames: buffer, %reasoning: buffer, %calls: buffer, %state: i64, %ordinal: i64, %fields: i64, %part_count: i64) -> (buffer, i64, buffer, i64) {
  %c0 = scalar.constant 0 : i64
  %e = buffer.constant utf8("") : buffer
  func.return %content, %state, %e, %c0 : buffer, i64, buffer, i64
}
func.def public @chat_end(%state: i64) -> (buffer, i64) {
  %e = buffer.constant utf8("") : buffer
  func.return %e, %state : buffer, i64
}
func.def public @render_tool(%name: buffer, %arguments: buffer, %ordinal: i64) -> (buffer, i64) {
  %c0 = scalar.constant 0 : i64
  %e = buffer.constant utf8("") : buffer
  func.return %e, %c0 : buffer, i64
}
func.def public @parse_tools(%schemas: buffer, %response: buffer, %truncated: i64) -> (buffer) {
  %e = buffer.constant utf8("[]") : buffer
  func.return %e : buffer
}
func.def public @prepare_input(%text: buffer, %markers: buffer, %marker_count: i64, %format: i32, %boundary: i32, %capacity: i64) -> (buffer, i64, buffer) {
  %e = buffer.constant utf8("") : buffer
  %c0 = scalar.constant 0 : i64
  func.return %e, %c0, %e : buffer, i64, buffer
}
func.def public @output_next(%response: buffer, %previous: i64, %state: i64, %phase: i32) -> (i64, i64, i64, i64) {
  %c0_idx = index.constant 0 : offset
  %len = buffer.length %response
  %has_data = index.cmp ne, %len, %c0_idx : offset
  %end = index.cast %len : offset to i64
  %c1 = scalar.constant 1 : i64
  %c2 = scalar.constant 2 : i64
  %next = scf.select %has_data, %c2, %state : i64
  %kind = scf.select %has_data, %c2, %c1 : i64
  func.return %kind, %previous, %end, %next : i64, i64, i64, i64
}
func.def public @complete_text(%prompt: buffer, %response: buffer, %content: buffer, %reasoning: buffer, %tools: buffer, %initial_state: i64, %final_state: i64) -> (buffer, i32) {
  %c1 = scalar.constant 1 : i32
  func.return %prompt, %c1 : buffer, i32
}
func.def public @chat_constrained_state(%state: i64) -> (i32, buffer, buffer) {
  %c1_i64 = scalar.constant 1 : i64
  %c2_i64 = scalar.constant 2 : i64
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %delim = buffer.constant utf8("</think>") : buffer
  %tool = buffer.constant utf8("<tool_call>") : buffer
  %bad_tool = buffer.constant utf8("#") : buffer
  %empty = buffer.constant utf8("") : buffer
  %is_think = scalar.cmpi eq, %state, %c1_i64 : i64
  %is_fault = scalar.cmpi eq, %state, %c2_i64 : i64
  %mode = scf.select %is_think, %c0_i32, %c1_i32 : i32
  %out_d = scf.select %is_think, %delim, %empty : buffer
  %good_t = scf.select %is_think, %empty, %tool : buffer
  %out_t = scf.select %is_fault, %bad_tool, %good_t : buffer
  func.return %mode, %out_d, %out_t : i32, buffer, buffer
}
)";
  const iree_file_toc_t* entries = loom_chat_policy_data_create();
  std::vector<loom_runtime_package_file_t> files;
  files.reserve(loom_chat_policy_data_size() + 1);
  for (size_t i = 0; i < loom_chat_policy_data_size(); ++i) {
    files.push_back({
        .path = iree_make_cstring_view(entries[i].name),
        .contents = iree_make_const_byte_span(entries[i].data, entries[i].size),
    });
  }
  files.push_back({
      .path = IREE_SVL("lazy_control.loom"),
      .contents =
          iree_make_const_byte_span(control_src.data(), control_src.size()),
  });
  loom_runtime_package_t* pkg = nullptr;
  IREE_ASSERT_OK(loom_runtime_package_create(IREE_SV("model.json"),
                                             files.size(), files.data(),
                                             iree_allocator_system(), &pkg));
  const loom_runtime_sources_t sources = {
      .control = IREE_SV("lazy_control.loom"),
      .package = pkg,
  };
  loom_runtime_compilation_report_t report = {};
  loom_serve_test_text_policy_t* owner = nullptr;
  IREE_ASSERT_OK(loom_serve_test_text_policy_allocate(
      &sources, IREE_SV("tokenizer.json"), IREE_SV("{}"), &report,
      host_allocator_, &owner));
  loom_serve_text_chat_policy_t* policy =
      loom_serve_test_text_policy_chat_mutable(owner);
  ASSERT_TRUE(policy->has_constrained_state);

  // Bind with vocab_cache == NULL matching control.c production behavior.
  IREE_ASSERT_OK(loom_serve_text_chat_policy_bind_constrained(
      policy, rt_tok, /*vocab_cache=*/nullptr, 4, 3, host_allocator_));
  EXPECT_EQ(policy->constrained.vocab_cache, nullptr);
  EXPECT_EQ(loom_runtime_tokenizer_vocab_mask_cache(rt_tok), nullptr);

  // First constrained tools request lazily builds vocab_mask_cache and
  // populates the policy's tool_prefix pos-0 cache; second request reuses it.
  const char* req =
      R"({"model":"cs-model","messages":[{"role":"user","content":"a"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"required","response_format":{"type":"json_object"}})";
  loom_serve_text_chat_t chat1 = {};
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, Body(req).get(), 1, 0, 16, host_allocator_, &chat1,
      &failure));
  EXPECT_NE(chat1.constrained.vocab_cache, nullptr);
  EXPECT_NE(loom_runtime_tokenizer_vocab_mask_cache(rt_tok), nullptr);
  const uint32_t* mask1 = nullptr;
  IREE_ASSERT_OK(loom_serve_text_chat_compute_token_mask(
      &chat1, iree_string_view_empty(), &mask1));
  ASSERT_NE(mask1, nullptr);
  EXPECT_FALSE(mask1[0] & (1u << 0));  // "{" blocked under required
  EXPECT_TRUE(mask1[0] & (1u << 2));   // "<tool_call>" allowed via cached pos0

  loom_serve_text_chat_t chat2 = {};
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, Body(req).get(), 2, 0, 16, host_allocator_, &chat2,
      &failure));
  const uint32_t* mask2 = nullptr;
  IREE_ASSERT_OK(loom_serve_text_chat_compute_token_mask(
      &chat2, iree_string_view_empty(), &mask2));
  ASSERT_NE(mask2, nullptr);
  EXPECT_EQ(mask2[0], mask1[0]);

  // Transition into state 2 where chat_constrained_state returns special token
  // "#" must remap INVALID_ARGUMENT to IREE_STATUS_INTERNAL mid-generation.
  iree_arena_allocator_t arena;
  iree_arena_initialize(&pool_, &arena);
  loom_serve_text_chat_output_t out = {};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INTERNAL,
      loom_serve_text_chat_output_next(&chat1, IREE_SV("a"),
                                       LOOM_SERVE_TEXT_CHAT_OUTPUT_STREAMING,
                                       iree_arena_allocator(&arena), &out));
  iree_arena_deinitialize(&arena);

  loom_serve_text_chat_deinitialize(&chat2);
  loom_serve_text_chat_deinitialize(&chat1);
  loom_serve_test_text_policy_free(owner);
  loom_runtime_package_release(pkg);
  loom_runtime_tokenizer_release(rt_tok);
  loom_runtime_tokenizer_cache_free(tok_cache);
  loomc_source_release(tok_source);
}

}  // namespace
