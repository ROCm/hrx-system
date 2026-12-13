// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/vm/test_allocator.h"
#include "loom/runtime/program/package.h"
#include "loom/serve/media/image_codec.h"
#include "loom/serve/service/text/chat.h"
#include "loom/serve/service/text/chat_policy_data.h"
#include "loom/serve/service/text/completion.h"
#include "loom/serve/service/text/input.h"
#include "loom/serve/testing/text_policy.h"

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
    const loom_runtime_sources_t sources = {
        .control = IREE_SV("control.loom"),
        .package = package_,
    };
    loom_runtime_compilation_report_t report = {};
    auto status = loom_serve_test_text_policy_allocate(
        &sources, IREE_SV("tokenizer.json"), IREE_SV("{}"), &report,
        iree_allocator_system(), &policy_owner_);
    loom_output_stream_t diagnostics;
    loom_output_stream_for_file(stderr, &diagnostics);
    IREE_EXPECT_OK(loom_runtime_compilation_write(&report, &diagnostics));
    IREE_ASSERT_OK(status);
  }

  static void TearDownTestSuite() {
    loom_serve_test_text_policy_free(policy_owner_);
    policy_owner_ = nullptr;
    loom_runtime_package_release(package_);
    package_ = nullptr;
  }

  void SetUp() override {
    iree_arena_block_pool_initialize(64 * 1024, host_allocator_, &pool_);
  }

  void TearDown() override { iree_arena_block_pool_deinitialize(&pool_); }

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

  // One source program/tokenizer, shared across serialized policy callers.
  inline static loom_serve_test_text_policy_t* policy_owner_ = nullptr;
  // Embedded source namespace retained through policy construction and use.
  inline static loom_runtime_package_t* package_ = nullptr;
  // Ordinary owner allocator; individual tests inject scratch allocation
  // errors.
  const iree_allocator_t host_allocator_ = iree_allocator_system();
  // Request batches borrow/reset arenas against this shared block owner.
  iree_arena_block_pool_t pool_;
};

TEST_F(SourceChatPolicyTest,
       ColdSourceDeclaresReasoningWithoutRetainedStorage) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  EXPECT_EQ(policy->reasoning.support, LOOM_SERVE_REASONING_UNSUPPORTED);
  EXPECT_EQ(policy->reasoning.efforts, 0);
  EXPECT_EQ(policy->reasoning.default_effort, 0);
}

TEST_F(SourceChatPolicyTest, RenderContextBelongsToOneRequest) {
  const loom_runtime_sources_t sources = {
      .control = IREE_SV("portable_chat.loom"),
      .package = package_,
  };
  loom_runtime_compilation_report_t report = {};
  loom_serve_test_text_policy_t* owner = nullptr;
  IREE_ASSERT_OK(loom_serve_test_text_policy_allocate(
      &sources, IREE_SV("tokenizer.json"), IREE_SV("{}"), &report,
      host_allocator_, &owner));
  const auto* policy = loom_serve_test_text_policy_chat(owner);
  constexpr char messages[] =
      R"({"model":"portable-chat","messages":[{"role":"user","content":"a"},{"role":"assistant","content":"b"}])";
  const auto render = [&](const std::string& body, const char* expected) {
    loom_serve_text_chat_t chat = {};
    iree_status_t status = loom_serve_text_chat_initialize(
        policy, IREE_SV("portable-chat"), iree_make_cstring_view(body.c_str()),
        1, 32, host_allocator_, &chat);
    if (expected) {
      IREE_EXPECT_OK(status);
      auto text = iree_string_builder_view(&chat.prompt);
      EXPECT_EQ(std::string(text.size ? text.data : "", text.size), expected);
    } else {
      EXPECT_TRUE(iree_status_is_invalid_argument(status));
      iree_status_ignore(status);
    }
    loom_serve_text_chat_deinitialize(&chat);
  };
  render(std::string(messages) + "}", "user> a\nassistant> b\nassistant> ");
  render(R"({"model":"portable-chat","messages":[{"content":"missing role"}]})",
         nullptr);
  render(
      std::string(messages) +
          R"(,"tools":[{"type":"function","function":{"name":"find","parameters":{"type":"object"}}}]})",
      "user: a\nassistant: b\nassistant: ");
  loom_serve_test_text_policy_free(owner);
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
          policy, policy->name, iree_make_cstring_view(body.c_str()), 1, 32,
          host_allocator_, &chat));
      EXPECT_EQ(chat.max_tokens, capacity);
      loom_serve_text_chat_deinitialize(&chat);
    }
    for (const char* value : {"0", "-1", "2147483648", "4294967296", "1.5"}) {
      const std::string body = prefix + value + "}";
      loom_serve_text_chat_t chat = {};
      IREE_EXPECT_STATUS_IS(
          IREE_STATUS_INVALID_ARGUMENT,
          loom_serve_text_chat_initialize(policy, policy->name,
                                          iree_make_cstring_view(body.c_str()),
                                          1, 32, host_allocator_, &chat));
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
        policy, policy->name, iree_make_cstring_view(body.c_str()), 1, 32,
        host_allocator_, &chat));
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
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_chat_initialize(policy, policy->name,
                                        iree_make_cstring_view(body.c_str()), 1,
                                        32, host_allocator_, &chat));
  }
}

TEST_F(SourceChatPolicyTest, RawCompletionPreservesExactPromptAndOptions) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  constexpr char body[] =
      R"({"model":"fixture-text","prompt":"ab\nx","stream":true,"stream_options":{"include_usage":true},"max_tokens":7,"ignore_eos":true,"temperature":0,"seed":42})";
  loom_serve_text_chat_t request = {};
  IREE_ASSERT_OK(loom_serve_text_completion_initialize(
      policy, policy->name, IREE_SV(body), 9, 32, host_allocator_, &request));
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
        loom_serve_text_completion_initialize(policy, policy->name,
                                              iree_make_cstring_view(body), 9,
                                              32, host_allocator_, &request));
  }
}

TEST_F(SourceChatPolicyTest, StreamingBatchesReuseScratchWithoutHeapChurn) {
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string body = Request(Message("user", "a"), 32);
  iree::vm::testing::CountingAllocator allocator;
  loom_serve_text_chat_t chats[8] = {};
  for (auto& chat : chats) {
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        policy, policy->name, iree_make_cstring_view(body.c_str()), 1, 32,
        allocator.allocator(), &chat));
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
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(body.c_str()), 1, 4,
      host_allocator_, &chat));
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
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(body.c_str()), 1, 4,
      host_allocator_, &chat));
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
        policy, policy->name, iree_make_cstring_view(body.c_str()), row + 1, 4,
        host_allocator_, &chat));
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
      policy, policy->name, iree_make_cstring_view(first_body.c_str()), 1, 4,
      host_allocator_, &first));
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(next_body.c_str()), 2, 4,
      host_allocator_, &next));
  loom_serve_text_tool_calls_t tools;
  loom_serve_text_tool_calls_initialize(host_allocator_, &tools);
  loom_serve_text_chat_scratch_t completion_scratch;
  loom_serve_text_chat_scratch_initialize(host_allocator_, &completion_scratch);
  loom_serve_text_chat_completion_failure_t failure;
  loom_serve_text_chat_completion_t completion = {};
  IREE_ASSERT_OK(loom_serve_text_chat_complete(
      &first, IREE_SV("b"), false, 1, &tools, &completion_scratch,
      host_allocator_, &completion, &failure));
  const loom_serve_text_input_prefix_t prefix = {
      .completion = &completion,
      .position = 1,
      .token = 1,
      .boundary = LOOM_SERVE_TEXT_CHAT_BOUNDARY_OPEN,
  };
  loom_serve_text_input_t input = {};
  constexpr iree_host_size_t kContextCapacity = 1024 * 1024;
  iree::vm::testing::CountingAllocator allocator;
  IREE_ASSERT_OK(loom_serve_text_input_prepare(
      &next, prefix, true, kContextCapacity, &input, allocator.allocator()));
  EXPECT_EQ(input.retained_count, 1u);
  EXPECT_EQ(std::vector<int32_t>(input.tokens, input.tokens + input.count),
            (std::vector<int32_t>{1, 3, 2}));
  EXPECT_EQ(iree_vm_buffer_length(input.token_storage), 3 * sizeof(int32_t));
  const int32_t* prepared = input.tokens;
  const auto allocation_count = allocator.allocation_count();
  IREE_ASSERT_OK(loom_serve_text_input_prepare(
      &next, prefix, true, kContextCapacity, &input, allocator.allocator()));
  EXPECT_EQ(input.tokens, prepared);
  EXPECT_EQ(allocator.allocation_count(), allocation_count);
  // The same full prompt exceeds this smaller context with or without reuse.
  // Diagnostics count retained input too, not merely the newly encoded suffix.
  for (const auto limited_prefix : {prefix, loom_serve_text_input_prefix_t{}}) {
    loom_serve_text_input_t limited = {};
    auto failure = loom_serve_text_input_prepare(&next, limited_prefix, false,
                                                 6, &limited, host_allocator_);
    EXPECT_EQ(iree_status_code(failure), IREE_STATUS_OUT_OF_RANGE);
    const auto message = iree_status_message(failure);
    EXPECT_EQ(std::string(message.data, message.size),
              "request exceeds the available context size of 6 tokens: "
              "4 input tokens and max_tokens=4 require 7 stored tokens; "
              "compact history or lower max_tokens");
    iree_status_free(failure);
    EXPECT_EQ(limited.tokens, nullptr);
    EXPECT_EQ(limited.history, nullptr);
    loom_serve_text_input_deinitialize(&limited, host_allocator_);
  }
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_input_prepare(&next, {}, true, kContextCapacity, &input,
                                    allocator.allocator()));
  EXPECT_EQ(input.tokens, prepared);
  completion.reusable = false;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_input_prepare(&next, prefix, true, kContextCapacity,
                                    &input, allocator.allocator()));
  EXPECT_FALSE(loom_serve_text_input_is_current(&input, &next, prefix));
  completion.reusable = true;
  loom_serve_text_chat_completion_deinitialize(&completion);
  // Eviction releases native history independently. The prepared input's host
  // identity remains valid, but its suffix cannot be replayed as a fresh row.
  EXPECT_NE(input.history, nullptr);
  IREE_ASSERT_OK(loom_serve_text_input_prepare(
      &next, {}, false, kContextCapacity, &input, allocator.allocator()));
  EXPECT_EQ(input.retained_count, 0u);
  EXPECT_EQ(input.history, nullptr);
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
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PAM)) {
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_UNIMPLEMENTED,
        loom_serve_text_chat_initialize(policy, policy->name,
                                        iree_make_cstring_view(body.c_str()),
                                        10, 4, host_allocator_, &chat));
    EXPECT_EQ(chat.images.count, 0u);
    return;
  }
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(body.c_str()), 10, 4,
      host_allocator_, &chat));
  EXPECT_TRUE(iree_string_view_equal(iree_string_builder_view(&chat.prompt),
                                     IREE_SV("axbx")));
  loom_serve_text_input_t input = {};
  iree::vm::testing::CountingAllocator allocator;
  IREE_ASSERT_OK(loom_serve_text_input_prepare(&chat, {}, false, 96, &input,
                                               allocator.allocator()));
  EXPECT_EQ(std::vector<int32_t>(input.tokens, input.tokens + input.count),
            (std::vector<int32_t>{0, 2, 1, 2}));
  ASSERT_EQ(input.media_span_count, 2u);
  EXPECT_EQ(input.media_spans[0].projection_index, 0u);
  EXPECT_EQ(input.media_spans[0].input_offset, 1u);
  EXPECT_EQ(input.media_spans[0].input_count, 1u);
  EXPECT_EQ(input.media_spans[1].projection_index, 1u);
  EXPECT_EQ(input.media_spans[1].input_offset, 3u);
  EXPECT_EQ(input.media_spans[1].input_count, 1u);
  EXPECT_EQ(iree_vm_buffer_length(input.token_storage), 4 * sizeof(int32_t));
  const auto allocation_count = allocator.allocation_count();
  loom_serve_text_input_deinitialize(&input, allocator.allocator());
  // Exercise failures after source output and parsed media have been produced,
  // including failure to allocate the final independently owned token buffer.
  for (iree_host_size_t ordinal = 1; ordinal <= allocation_count; ++ordinal) {
    SCOPED_TRACE(ordinal);
    iree::vm::testing::CountingAllocator failing(ordinal);
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        loom_serve_text_input_prepare(&chat, {}, false, 96, &input,
                                      failing.allocator()));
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
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PAM)) {
    GTEST_SKIP() << "image input is disabled in this build";
  }
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string body =
      R"({"model":"fixture-text","messages":[{"role":"user","content":[)"
      R"({"type":"image_url","cache_control":{"type":"ephemeral"},"image_url":{)"
      R"("detail":null,"extension":true,"url":"data:image/x-portable-arbitrarymap;base64,)" +
      std::string(kPam) +
      R"("}}]}],"media_io_kwargs":{"image":{"extension":1},"video":{"fps":null,"frames_indices":null,"total_num_frames":null,"duration":null,"num_frames":null,"do_sample_frames":null,"extension":1}}})";
  loom_serve_text_chat_t chat = {};
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(body.c_str()), 1, 4,
      host_allocator_, &chat));
  ASSERT_EQ(chat.images.count, 1u);
  EXPECT_EQ(chat.images.values[0].detail,
            LOOM_SERVE_TEXT_CHAT_IMAGE_DETAIL_AUTO);
  EXPECT_EQ(chat.images.values[0].info.width, 2u);
  EXPECT_EQ(chat.images.values[0].info.height, 2u);
  loom_serve_text_chat_deinitialize(&chat);
}

TEST_F(SourceChatPolicyTest, TimestampedFramesReachSourceAsOneOrderedPart) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_JPEG)) {
    GTEST_SKIP() << "image input is disabled in this build";
  }
  const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
  const std::string image =
      ImageMessage("", "image/x-portable-arbitrarymap", kPam, "high", "");
  const std::string video = VideoMessage(std::string(kJpeg) + "," + kJpeg);
  const std::string body = VideoRequest(
      image + "," + video,
      R"({"fps":8,"frames_indices":[1,14],"total_num_frames":16,"duration":2,"num_frames":-1,"do_sample_frames":false})");
  loom_serve_text_chat_t chat = {};
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(body.c_str()), 10, 4,
      host_allocator_, &chat));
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
  loom_serve_media_image_input_t decoded = {};
  IREE_ASSERT_OK(loom_serve_media_image_input_initialize(
      chat.images.values[1].source, &policy->images.limits, host_allocator_,
      &decoded));
  EXPECT_EQ(decoded.info.format, LOOM_SERVE_MEDIA_IMAGE_FORMAT_JPEG);
  EXPECT_EQ(decoded.info.width, 2u);
  std::vector<uint8_t> pixels(decoded.info.pixel_length);
  const auto destination = iree_make_byte_span(pixels.data(), pixels.size());
  const loom_serve_media_image_input_t* inputs[] = {&decoded};
  iree_status_t result = iree_ok_status();
  IREE_ASSERT_OK(loom_serve_media_image_decode_batch(1, inputs, &destination,
                                                     host_allocator_, &result));
  IREE_ASSERT_OK(result);
  EXPECT_GE(pixels[0], 250u);
  EXPECT_LE(pixels[1], 5u);
  EXPECT_LE(pixels[2], 5u);
  loom_serve_media_image_input_deinitialize(&decoded);
  loom_serve_text_input_t input = {};
  IREE_ASSERT_OK(loom_serve_text_input_prepare(&chat, {}, false, 16, &input,
                                               host_allocator_));
  ASSERT_EQ(input.media_span_count, 2u);
  EXPECT_EQ(input.media_spans[1].projection_index, 1u);
  EXPECT_EQ(input.media_spans[1].input_offset, 1u);
  EXPECT_EQ(input.media_spans[1].input_count, 2u);
  loom_serve_text_input_deinitialize(&input, host_allocator_);

  loom_serve_text_chat_media_identity_t identity = {};
  IREE_ASSERT_OK(loom_serve_text_chat_media_identity_initialize(
      &chat, host_allocator_, &identity));
  loom_serve_text_chat_deinitialize(&chat);
  // Timestamps can change while encoded pixels, text, and model rows stay
  // equal.
  const std::string changed =
      VideoRequest(image + "," + video, R"({"fps":8,"frames_indices":[1,1]})");
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(changed.c_str()), 11, 4,
      host_allocator_, &chat));
  EXPECT_FALSE(
      loom_serve_text_chat_media_identity_equal_chat(&identity, &chat));
  loom_serve_text_chat_media_identity_deinitialize(&identity);
  loom_serve_text_chat_deinitialize(&chat);
}

TEST_F(SourceChatPolicyTest, JpegSequencesUseDefaultTimingAndJsonEscapes) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_JPEG)) {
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
      policy, policy->name, iree_make_cstring_view(body.c_str()), 10, 4,
      host_allocator_, &chat));
  ASSERT_EQ(chat.images.count, 2u);
  EXPECT_DOUBLE_EQ(chat.images.values[0].timestamp, 0.0);
  EXPECT_DOUBLE_EQ(chat.images.values[1].timestamp, 1.0);
  loom_serve_text_chat_deinitialize(&chat);
}

TEST_F(SourceChatPolicyTest, RejectsInvalidVideoTransportAndTiming) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_JPEG)) {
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
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_chat_initialize(policy, policy->name,
                                        iree_make_cstring_view(body.c_str()),
                                        10, 4, host_allocator_, &chat));
    EXPECT_EQ(chat.images.count, 0u);
    EXPECT_EQ(chat.projections.count, 0u);
    loom_serve_text_chat_deinitialize(&chat);
  }
}

TEST_F(SourceChatPolicyTest, ExplicitAllFramesDoesNotTruncateAtDefaultLimit) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_JPEG)) {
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
      &policy, policy.name, iree_make_cstring_view(body.c_str()), 10, 4,
      host_allocator_, &chat));
  EXPECT_EQ(chat.images.count, 32u);
  loom_serve_text_chat_deinitialize(&chat);

  frames += "," + std::string(kJpeg);
  body = Request(VideoMessage(frames), 4);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_chat_initialize(&policy, policy.name,
                                      iree_make_cstring_view(body.c_str()), 10,
                                      4, host_allocator_, &chat));
  EXPECT_EQ(chat.images.count, 0u);
  body = VideoRequest(VideoMessage(frames), R"({"num_frames":-1})");
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      &policy, policy.name, iree_make_cstring_view(body.c_str()), 10, 4,
      host_allocator_, &chat));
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
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PAM)) {
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_UNIMPLEMENTED,
        loom_serve_text_chat_initialize(
            policy, policy->name, iree_make_cstring_view(first_body.c_str()),
            10, 4, host_allocator_, &first));
    return;
  }
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(first_body.c_str()), 10, 4,
      host_allocator_, &first));
  const std::string matching_body =
      continuation("x", "image/x-portable-arbitrarymap", kPam, "low", "");
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name, iree_make_cstring_view(matching_body.c_str()), 11,
      4, host_allocator_, &matching));
  const std::string different_image_body =
      continuation("x", "image/x-portable-arbitrarymap", kAlphaPam, "low", "");
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name,
      iree_make_cstring_view(different_image_body.c_str()), 12, 4,
      host_allocator_, &different_image));
  const std::string different_detail_body =
      continuation("x", "image/x-portable-arbitrarymap", kPam, "high", "");
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name,
      iree_make_cstring_view(different_detail_body.c_str()), 13, 4,
      host_allocator_, &different_detail));
  const std::string different_placement_body =
      continuation("", "image/x-portable-arbitrarymap", kPam, "low", "x");
  IREE_ASSERT_OK(loom_serve_text_chat_initialize(
      policy, policy->name,
      iree_make_cstring_view(different_placement_body.c_str()), 14, 4,
      host_allocator_, &different_placement));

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
      .position = 1,
      .token = 1,
      .boundary = LOOM_SERVE_TEXT_CHAT_BOUNDARY_OPEN,
  };
  loom_serve_text_input_t input = {};
  IREE_ASSERT_OK(loom_serve_text_input_prepare(&matching, prefix, true, 96,
                                               &input, host_allocator_));
  EXPECT_EQ(input.retained_count, 1u);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_input_prepare(&different_image, prefix, true, 96, &input,
                                    host_allocator_));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_input_prepare(&different_detail, prefix, true, 96, &input,
                                    host_allocator_));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_input_prepare(&different_placement, prefix, true, 96,
                                    &input, host_allocator_));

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

TEST_F(SourceChatPolicyTest, HistoryBoundaryTracksNonEmptyChatEnd) {
  // Default control.loom has an empty chat_end, so history_end and
  // history_count remain zero.
  {
    const auto* policy = loom_serve_test_text_policy_chat(policy_owner_);
    loom_serve_text_chat_t chat = {};
    const std::string body = Request(Message("user", "abxab"), 4);
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        policy, policy->name, iree_make_cstring_view(body.c_str()), 1, 16,
        host_allocator_, &chat));
    EXPECT_EQ(chat.history_end, 0u);
    loom_serve_text_input_t input = {};
    IREE_ASSERT_OK(loom_serve_text_input_prepare(&chat, {}, false, 96, &input,
                                                 host_allocator_));
    EXPECT_EQ(input.history_count, 0u);
    loom_serve_text_input_deinitialize(&input, host_allocator_);
    loom_serve_text_chat_deinitialize(&chat);

    // Raw completions never have a chat_end generation prefix.
    loom_serve_text_chat_t completion = {};
    constexpr char raw[] =
        R"({"model":"fixture-text","prompt":"abxab","max_tokens":4})";
    IREE_ASSERT_OK(loom_serve_text_completion_initialize(
        policy, policy->name, IREE_SV(raw), 2, 16, host_allocator_,
        &completion));
    EXPECT_EQ(completion.history_end, 0u);
    IREE_ASSERT_OK(loom_serve_text_input_prepare(&completion, {}, false, 96,
                                                 &input, host_allocator_));
    EXPECT_EQ(input.history_count, 0u);
    loom_serve_text_input_deinitialize(&input, host_allocator_);
    loom_serve_text_chat_deinitialize(&completion);
  }

  // Build an in-memory package whose control.loom emits a non-empty chat_end
  // ("#x") and a second one whose chat_end ("b") merges across the boundary
  // under a BPE merging tokenizer.
  const iree_file_toc_t* entries = loom_chat_policy_data_create();
  std::string control_source;
  for (size_t i = 0; i < loom_chat_policy_data_size(); ++i) {
    if (std::strcmp(entries[i].name, "control.loom") == 0) {
      control_source.assign(reinterpret_cast<const char*>(entries[i].data),
                            entries[i].size);
      break;
    }
  }
  ASSERT_FALSE(control_source.empty());
  const std::string target =
      "func.def public @chat_end(%state: i64) -> (buffer, i64) {\n"
      "  %empty = buffer.constant utf8(\"\") : buffer\n"
      "  func.return %empty, %state : buffer, i64\n"
      "}";
  const size_t pos = control_source.find(target);
  ASSERT_NE(pos, std::string::npos);

  auto make_policy = [&](const std::string& chat_end_literal,
                         const std::string& tokenizer_json,
                         loom_serve_test_text_policy_t** out_owner,
                         loom_runtime_package_t** out_package) {
    std::string modified = control_source;
    modified.replace(
        pos, target.size(),
        "func.def public @chat_end(%state: i64) -> (buffer, i64) {\n"
        "  %header = buffer.constant utf8(\"" +
            chat_end_literal +
            "\") : buffer\n"
            "  func.return %header, %state : buffer, i64\n"
            "}");
    std::vector<loom_runtime_package_file_t> files;
    files.reserve(loom_chat_policy_data_size());
    for (size_t i = 0; i < loom_chat_policy_data_size(); ++i) {
      if (std::strcmp(entries[i].name, "control.loom") == 0) {
        files.push_back({
            .path = IREE_SV("control.loom"),
            .contents =
                iree_make_const_byte_span(modified.data(), modified.size()),
        });
      } else if (!tokenizer_json.empty() &&
                 std::strcmp(entries[i].name, "tokenizer.json") == 0) {
        files.push_back({
            .path = IREE_SV("tokenizer.json"),
            .contents = iree_make_const_byte_span(tokenizer_json.data(),
                                                  tokenizer_json.size()),
        });
      } else {
        files.push_back({
            .path = iree_make_cstring_view(entries[i].name),
            .contents =
                iree_make_const_byte_span(entries[i].data, entries[i].size),
        });
      }
    }
    IREE_ASSERT_OK(loom_runtime_package_create(IREE_SV("model.json"),
                                               files.size(), files.data(),
                                               host_allocator_, out_package));
    const loom_runtime_sources_t sources = {
        .control = IREE_SV("control.loom"),
        .package = *out_package,
    };
    loom_runtime_compilation_report_t report = {};
    IREE_ASSERT_OK(loom_serve_test_text_policy_allocate(
        &sources, IREE_SV("tokenizer.json"), IREE_SV("{}"), &report,
        host_allocator_, out_owner));
  };

  // Exact suffix match sets history_count to the exact pre-chat_end frontier;
  // retained idle-row continuations leave history_count zero.
  {
    loom_serve_test_text_policy_t* owner = nullptr;
    loom_runtime_package_t* pkg = nullptr;
    ASSERT_NO_FATAL_FAILURE(make_policy("#x", "", &owner, &pkg));
    const auto* policy = loom_serve_test_text_policy_chat(owner);
    loom_serve_text_chat_t chat = {};
    const std::string body = Request(Message("user", "abxab"), 4);
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        policy, policy->name, iree_make_cstring_view(body.c_str()), 3, 16,
        host_allocator_, &chat));
    EXPECT_EQ(chat.history_end, 5u);
    EXPECT_EQ(iree_string_builder_size(&chat.prompt), 7u);
    loom_serve_text_input_t input = {};
    IREE_ASSERT_OK(loom_serve_text_input_prepare(&chat, {}, false, 96, &input,
                                                 host_allocator_));
    EXPECT_EQ(input.count, 7u);
    EXPECT_EQ(input.history_count, 5u);

    // A retained continuation sets history_count to zero.
    loom_serve_text_tool_calls_t tools;
    loom_serve_text_tool_calls_initialize(host_allocator_, &tools);
    loom_serve_text_chat_scratch_t completion_scratch;
    loom_serve_text_chat_scratch_initialize(host_allocator_,
                                            &completion_scratch);
    loom_serve_text_chat_completion_failure_t failure;
    loom_serve_text_chat_completion_t completed = {};
    IREE_ASSERT_OK(loom_serve_text_chat_complete(
        &chat, IREE_SV("a"), false, 3, &tools, &completion_scratch,
        host_allocator_, &completed, &failure));
    loom_serve_text_chat_t next_chat = {};
    const std::string next_body =
        Request(Message("user", "abxab#xa") + "," + Message("assistant", "") +
                    "," + Message("user", "b"),
                4);
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        policy, policy->name, iree_make_cstring_view(next_body.c_str()), 4, 16,
        host_allocator_, &next_chat));
    const loom_serve_text_input_prefix_t prefix = {
        .completion = &completed,
        .position = 7,
        .token = 0,
        .boundary = LOOM_SERVE_TEXT_CHAT_BOUNDARY_OPEN,
    };
    IREE_ASSERT_OK(loom_serve_text_input_prepare(&next_chat, prefix, true, 96,
                                                 &input, host_allocator_));
    EXPECT_EQ(input.retained_count, 7u);
    EXPECT_EQ(input.history_count, 0u);

    loom_serve_text_chat_deinitialize(&next_chat);
    loom_serve_text_chat_completion_deinitialize(&completed);
    loom_serve_text_chat_scratch_deinitialize(&completion_scratch);
    loom_serve_text_tool_calls_deinitialize(&tools);
    loom_serve_text_input_deinitialize(&input, host_allocator_);
    loom_serve_text_chat_deinitialize(&chat);
    loom_serve_test_text_policy_free(owner);
    loom_runtime_package_release(pkg);
  }

  // A BPE merge straddling history_end is detected via exact suffix comparison
  // and safely falls back to history_count == 0.
  {
    const std::string merging_tokenizer =
        R"({"added_tokens":[{"id":3,"content":"#","single_word":false,)"
        R"("lstrip":false,"rstrip":false,"normalized":false,"special":true}],)"
        R"("decoder":{"type":"ByteFallback"},"model":{"type":"BPE",)"
        R"("vocab":{"a":0,"b":1,"ab":2,"#":3},"merges":[["a","b"]]}})";
    loom_serve_test_text_policy_t* owner = nullptr;
    loom_runtime_package_t* pkg = nullptr;
    ASSERT_NO_FATAL_FAILURE(make_policy("b", merging_tokenizer, &owner, &pkg));
    const auto* policy = loom_serve_test_text_policy_chat(owner);
    loom_serve_text_chat_t chat = {};
    // "ba" + "b" -> "bab" tokenizes as [1, 2], whereas suffix "b" tokenizes as
    // [1], so the merge across history_end fails suffix verification.
    const std::string body = Request(Message("user", "ba"), 4);
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        policy, policy->name, iree_make_cstring_view(body.c_str()), 5, 16,
        host_allocator_, &chat));
    EXPECT_EQ(chat.history_end, 2u);
    loom_serve_text_input_t input = {};
    IREE_ASSERT_OK(loom_serve_text_input_prepare(&chat, {}, false, 96, &input,
                                                 host_allocator_));
    EXPECT_EQ(input.count, 2u);
    EXPECT_EQ(input.history_count, 0u);
    loom_serve_text_input_deinitialize(&input, host_allocator_);
    loom_serve_text_chat_deinitialize(&chat);
    loom_serve_test_text_policy_free(owner);
    loom_runtime_package_release(pkg);
  }
}

}  // namespace
