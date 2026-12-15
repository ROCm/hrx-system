// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string>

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

TEST_F(SourceTextServiceTest, IgnoreEosIsBoundedAndRequestLocal) {
  Start();
  const std::string prompt(11, 'a');
  const auto ordinary =
      Read(Send(CompletionRequest(prompt, 4), "", "/v1/completions"));
  EXPECT_TRUE(CompletionContent(ordinary, true).empty());
  EXPECT_EQ(ordinary.find(R"("finish_reason":null)"), std::string::npos)
      << ordinary;
  EXPECT_NE(ordinary.find(R"("finish_reason":"stop")"), std::string::npos)
      << ordinary;
  EXPECT_NE(ordinary.find(R"("completion_tokens":1)"), std::string::npos)
      << ordinary;

  const auto ignored = Read(
      Send(CompletionRequest(prompt, 4, true, true), "", "/v1/completions"));
  EXPECT_EQ(CompletionContent(ignored, true), CompleteIgnoringEos(prompt, 4));
  EXPECT_NE(ignored.find(R"("finish_reason":"length")"), std::string::npos)
      << ignored;
  EXPECT_NE(ignored.find(R"("completion_tokens":4)"), std::string::npos)
      << ignored;
  EXPECT_EQ(ignored.find('#'), std::string::npos) << ignored;

  const auto after =
      Read(Send(CompletionRequest(prompt, 4), "", "/v1/completions"));
  EXPECT_TRUE(CompletionContent(after, true).empty());
  EXPECT_NE(after.find(R"("finish_reason":"stop")"), std::string::npos)
      << after;
  EXPECT_NE(after.find(R"("completion_tokens":1)"), std::string::npos) << after;
}

TEST_F(SourceTextServiceTest, LogitBiasReachesSourcePolicyForBothProtocols) {
  Start();
  const std::string prompt = "abxa";
  const std::string expected = Oracle::Complete(prompt, 2);
  const auto with_bias = [](std::string body, const std::string& value) {
    body.insert(body.size() - 1, ",\"logit_bias\":" + value);
    return body;
  };
  const struct {
    // Request member value.
    const char* value;
    // Diagnostic fragment returned with HTTP 400.
    const char* message;
  } rejected[] = {
      {R"({"1":100})", "supports only an empty logit_bias"},
      {R"({"3":-100})", "supports only an empty logit_bias"},
      {R"({"4":1})", "outside the model vocabulary of 4 tokens"},
      {R"({"-1":1})", "canonical decimal token ID"},
      {R"({"1":-100.5})", "from -100 through 100"},
      {R"({"0":0,"1":0,"2":0,"3":0,"4":0})", "at most 4 entries"},
      {"[]", "logit_bias"},
  };
  for (const bool stream : {true, false}) {
    SCOPED_TRACE(stream);
    std::string chat = Request(Message("user", prompt), 2);
    if (!stream) {
      chat.replace(chat.find("\"stream\":true"), 13, "\"stream\":false");
    }
    const std::string completion = CompletionRequest(prompt, 2, stream);
    for (const char* value : {"null", "{}"}) {
      SCOPED_TRACE(value);
      const auto completed =
          Read(Send(with_bias(completion, value), "", "/v1/completions"));
      EXPECT_EQ(CompletionContent(completed, stream), expected);
      const auto chatted = Read(Send(with_bias(chat, value)));
      if (stream) {
        EXPECT_EQ(Content(chatted), expected);
      } else {
        EXPECT_EQ(chatted.find("HTTP/1.1 200"), 0u) << chatted;
        EXPECT_NE(chatted.find("\"content\":\"" + expected + "\""),
                  std::string::npos)
            << chatted;
      }
    }
    for (const auto& entry : rejected) {
      SCOPED_TRACE(entry.value);
      for (const auto& response : {Read(Send(with_bias(completion, entry.value),
                                             "", "/v1/completions")),
                                   Read(Send(with_bias(chat, entry.value)))}) {
        EXPECT_EQ(response.find("HTTP/1.1 400"), 0u) << response;
        EXPECT_NE(response.find(entry.message), std::string::npos) << response;
      }
    }
  }
  EXPECT_EQ(Content(Read(Send(Request(Message("user", prompt), 2)))), expected);
}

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
