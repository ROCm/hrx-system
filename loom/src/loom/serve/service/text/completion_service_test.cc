// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string>
#include <utility>

#include "loom/serve/service/text/service_test_fixture.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::RegisteredSourceTextServiceTest;
using loom_serve::testing::text::SourceTextServiceTest;

std::string CompletionRequest(const std::string& prompt, size_t limit,
                              bool stream = true, bool ignore_eos = false,
                              const std::string& model = "fixture-text") {
  return "{\"model\":\"" + model + "\",\"prompt\":\"" + prompt +
         "\",\"stream\":" + (stream ? "true" : "false") +
         (stream ? ",\"stream_options\":{\"include_usage\":true}" : "") +
         ",\"max_tokens\":" + std::to_string(limit) +
         (ignore_eos ? ",\"ignore_eos\":true" : "") + "}";
}

std::string CompletionContent(const std::string& response, bool streaming) {
  EXPECT_EQ(response.find("HTTP/1.1 200"), 0u) << response;
  EXPECT_NE(response.find(R"("object":"text_completion")"), std::string::npos)
      << response;
  EXPECT_EQ(response.find("chat.completion"), std::string::npos) << response;
  if (streaming) {
    EXPECT_NE(response.find("data: [DONE]"), std::string::npos) << response;
  }
  std::string result;
  const std::string marker = R"("text":")";
  size_t cursor = 0;
  while ((cursor = response.find(marker, cursor)) != std::string::npos) {
    cursor += marker.size();
    const size_t end = response.find('"', cursor);
    EXPECT_NE(end, std::string::npos);
    if (end == std::string::npos) {
      break;
    }
    result.append(response, cursor, end - cursor);
    cursor = end + 1;
  }
  EXPECT_EQ(result.find_first_not_of("abx"), std::string::npos);
  return result;
}

std::string CompleteIgnoringEos(const std::string& prompt, size_t limit) {
  Oracle oracle;
  oracle.Consume(prompt);
  std::string response;
  for (size_t i = 0; i < limit; ++i) {
    const int32_t token = oracle.Predict();
    if (token != 3) {
      response.push_back("abx"[token]);
    }
    oracle.Consume(token);
  }
  return response;
}

TEST_F(SourceTextServiceTest, CompletionAndChatProtocolsCoexistPerRequest) {
  Start();
  const std::string chat_prompt = "baxb";
  const std::string completion_prompt = "abxa";
  const int chat = Send(Request(Message("user", chat_prompt), 4));
  const int completion =
      Send(CompletionRequest(completion_prompt, 4), "", "/v1/completions");

  const std::string completion_response = Read(completion);
  EXPECT_EQ(CompletionContent(completion_response, true),
            Oracle::Complete(completion_prompt, 4));
  EXPECT_NE(completion_response.find(R"("completion_tokens":4)"),
            std::string::npos)
      << completion_response;

  const std::string chat_response = Read(chat);
  EXPECT_EQ(Content(chat_response), Oracle::Complete(chat_prompt, 4));
  EXPECT_EQ(chat_response.find(R"("object":"text_completion")"),
            std::string::npos)
      << chat_response;

  const std::string nonstream_prompt = "xab";
  const std::string nonstream = Read(Send(
      CompletionRequest(nonstream_prompt, 3, false), "", "/v1/completions"));
  EXPECT_EQ(CompletionContent(nonstream, false),
            Oracle::Complete(nonstream_prompt, 3));
  EXPECT_NE(nonstream.find(R"("usage":{)"), std::string::npos) << nonstream;
  EXPECT_NE(nonstream.find(R"("timings":{)"), std::string::npos) << nonstream;

  EXPECT_EQ(Content(Read(Send(Request(Message("user", "xxab"), 3)))),
            Oracle::Complete("xxab", 3));
}

TEST_F(SourceTextServiceTest, GenerationRequiresAnInputAfterModelFraming) {
  Start();
  const auto chat = Read(Send(Request(Message("user", ""), 2)));
  const auto raw =
      Read(Send(CompletionRequest("", 2, false), "", "/v1/completions"));
  for (const auto& response : {chat, raw}) {
    EXPECT_EQ(response.find("HTTP/1.1 400"), 0u) << response;
    EXPECT_NE(response.find("generation requires at least one input token"),
              std::string::npos)
        << response;
  }

  // All content is empty, but the model supplies an assistant delimiter.
  const auto framed = Read(
      Send(Request(Message("assistant", "") + "," + Message("user", ""), 2)));
  EXPECT_NE(framed.find(R"("prompt_tokens":1,)"), std::string::npos);
  EXPECT_EQ(Content(framed), Oracle::Complete("#", 2));
}

class SingleRowCompletionTest
    : public SourceTextServiceTest,
      public ::testing::WithParamInterface<std::pair<size_t, size_t>> {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = SourceTextServiceTest::ModelOptions();
    options.row_count = options.span_capacity = 1;
    options.draft_depth = GetParam().first;
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = SourceTextServiceTest::ServiceOptions();
    options.row_count = options.max_sessions = 1;
    options.continuation_epochs = GetParam().second;
    return options;
  }
};

TEST_P(SingleRowCompletionTest, IgnoreEosIsBoundedAndRequestLocal) {
  Start();
  // Prefill selects EOS immediately. The next EOS is output 12, leaving
  // enough budget for another speculative step after either prediction.
  const std::string prompt(11, 'a');
  for (bool ignore_eos : {false, true, false}) {
    const auto response =
        Read(Send(CompletionRequest(prompt, 14, /*stream=*/true, ignore_eos),
                  "", "/v1/completions"));
    SCOPED_TRACE(response);
    const auto content = CompletionContent(response, true);
    if (ignore_eos) {
      ASSERT_EQ(content, CompleteIgnoringEos(prompt, 14));
      EXPECT_NE(response.find(R"("finish_reason":"length")"),
                std::string::npos);
      EXPECT_NE(response.find(R"("completion_tokens":14,)"), std::string::npos);
      // draft_n appears only when proposals ran. All must follow the first EOS.
      EXPECT_EQ(response.find(R"("draft_n":)") != std::string::npos,
                GetParam().first != 0);
    } else {
      EXPECT_TRUE(content.empty());
      EXPECT_EQ(response.find(R"("finish_reason":null)"), std::string::npos);
      EXPECT_NE(response.find(R"("finish_reason":"stop")"), std::string::npos);
      EXPECT_NE(response.find(R"("completion_tokens":1,)"), std::string::npos);
    }
  }
}

constexpr std::pair<size_t, size_t> kDraftDepthAndEpochs[] = {
    {0, 1}, {1, 1}, {1, 2}, {2, 1}, {2, 2}};
INSTANTIATE_TEST_SUITE_P(DraftDepthAndEpochs, SingleRowCompletionTest,
                         ::testing::ValuesIn(kDraftDepthAndEpochs));

TEST_F(SourceTextServiceTest, RawCompletionsRejectStatefulHeaders) {
  Start();
  const std::string body = CompletionRequest("abxa", 2);
  for (const char* headers :
       {"X-Loom-Session: stateful\r\n", "X-Loom-Checkpoint: pinned\r\n"}) {
    SCOPED_TRACE(headers);
    const auto response = Read(Send(body, headers, "/v1/completions"));
    EXPECT_EQ(response.find("HTTP/1.1 400"), 0u) << response;
    EXPECT_NE(response.find("raw completions are stateless"), std::string::npos)
        << response;
  }
}

class PrefixCompletionServiceTest : public SourceTextServiceTest {
 protected:
  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = SourceTextServiceTest::ServiceOptions();
    options.prefix_cache_capacity = 2;
    return options;
  }
};

TEST_F(PrefixCompletionServiceTest, RawPromptsUseExactPrefixCacheEntries) {
  Start(4);
  const std::string initial = "abxabbxaxabbax";
  const auto cold =
      Read(Send(CompletionRequest(initial, 2), "", "/v1/completions"));
  EXPECT_EQ(CompletionContent(cold, true), Oracle::Complete(initial, 2));
  EXPECT_NE(cold.find(R"("cached_tokens":0})"), std::string::npos) << cold;

  const std::string branch = "abxaxbb";
  const auto shared =
      Read(Send(CompletionRequest(branch, 2), "", "/v1/completions"));
  EXPECT_EQ(CompletionContent(shared, true), Oracle::Complete(branch, 2));
  EXPECT_NE(shared.find(R"("cached_tokens":4})"), std::string::npos) << shared;
}

TEST_F(RegisteredSourceTextServiceTest,
       SecondaryCompletionRouteActivatesTheSelectedModel) {
  StartManaged();
  ASSERT_EQ(Read(Send(Declaration("fixture-text", directory_, "drained"), "",
                      "/v1/models/register"))
                .find("HTTP/1.1 202"),
            0u);
  ASSERT_EQ(
      Read(Send(Declaration("peer", directory_), "", "/v1/models/register"))
          .find("HTTP/1.1 202"),
      0u);

  const std::string peer_prompt = "baxb";
  const int peer = Send(CompletionRequest(peer_prompt, 3, true, false, "peer"),
                        "", "/v1/completions");
  const std::string cold_prompt = "abxa";
  const int held =
      Send(CompletionRequest(cold_prompt, 3), "", "/v1/completions");
  EXPECT_NE(WaitModelState("fixture-text", R"("held_requests":1)")
                .find(R"("admission":"drained")"),
            std::string::npos);
  ASSERT_EQ(Read(Send(R"({"model":"fixture-text"})", "", "/v1/models/undrain"))
                .find("HTTP/1.1 200"),
            0u);

  const auto peer_response = Read(peer);
  EXPECT_EQ(CompletionContent(peer_response, true),
            Oracle::Complete(peer_prompt, 3));
  EXPECT_NE(peer_response.find(R"("model":"peer")"), std::string::npos)
      << peer_response;
  const auto cold_response = Read(held);
  EXPECT_EQ(CompletionContent(cold_response, true),
            Oracle::Complete(cold_prompt, 3));
  EXPECT_NE(cold_response.find(R"("model":"fixture-text")"), std::string::npos)
      << cold_response;
}

}  // namespace
