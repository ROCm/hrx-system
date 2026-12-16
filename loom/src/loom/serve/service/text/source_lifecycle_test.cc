// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cerrno>
#include <cstring>
#include <set>

#include "loom/runtime/telemetry/field.h"
#include "loom/runtime/testing/worker_gate.h"
#include "loom/serve/server/http/logs.h"
#include "loom/serve/service/text/service_test_fixture.h"
#include "loom/serve/service/text/stream.h"
#include "loom/service/telemetry/latency.h"
#include "loom/service/telemetry/lifecycle.h"
#include "loom/service/telemetry/record.h"
#include "loom/service/telemetry/testing.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::RegisteredSourceTextServiceTest;
using loom_serve::testing::text::SourceTextServiceTest;
using loom_serve::testing::text::StalledClient;

using loom_service::testing::CheckHistory;
using loom_service::testing::ConfigureHistory;
using loom_service::testing::History;
using loom_service::testing::kHistories;
using loom_service::testing::SampleCount;

uint64_t FirstOutputCount(const loom_serve_service_t& interface) {
  return SampleCount(interface.telemetry.latency->first_output);
}

// Real source failures during request preparation, output translation and
// model-wide publication after accepted device work.
class FailedTextDiagnosticsTest
    : public loom_serve::testing::text::TextSendFailureServiceTest {
 protected:
  bool NeedsStandaloneModel() const override { return false; }

  void Prepare(bool publication, History history = History::kBorrowed) {
    const auto control =
        iree::testing::MakeTempFilePath("text_failure_control", ".loom");
    const std::string original =
        publication
            ? "buffer.fill %c0_i32, %progress[%origin], %progress_bytes : i32"
            : "%empty = buffer.constant utf8(\"[]\") : buffer";
    const std::string diagnostic =
        publication ? "source boundary failed" : "generated-private-canary";
    ASSERT_NO_FATAL_FAILURE(EditNativeProvider(
        directory_ + "/control.loom", control, original,
        "%failure = scalar.constant 0 : i32\n"
        "  %diagnostic = buffer.constant utf8(\"" +
            diagnostic +
            "\") : buffer\n"
            "  func.call @require(%failure, %diagnostic) : (i32, buffer)\n  " +
            original));
    ASSERT_NO_FATAL_FAILURE(Load(control, history));
  }

  // Only the second call fails. Its diagnostic aliases the caller's arguments
  // until input.require copies it into the request status.
  void PrepareHistory(History history) {
    const auto control =
        iree::testing::MakeTempFilePath("history_failure_control", ".loom");
    ASSERT_NO_FATAL_FAILURE(EditNativeProvider(
        directory_ + "/control.loom", control,
        "func.call @require(%c0, %error) : (i32, buffer)",
        "%first = scalar.cmpi eq, %ordinal, %c0_i64 : i64\n"
        "  %valid = scalar.extui %first : i1 to i32\n"
        "  func.call @require(%valid, %arguments) : (i32, buffer)"));
    ASSERT_NO_FATAL_FAILURE(Load(control, history));
  }

  static std::string HistoryRequest(bool stream) {
    return std::string(R"({"model":"fixture-text","stream":)") +
           (stream ? "true" : "false") + R"(,"messages":[
             {"role":"user","content":"ab"},
             {"role":"assistant","content":null,"tool_calls":[
               {"type":"function","function":{"name":"a","arguments":"{}"}},
               {"type":"function","function":{"name":"b","arguments":"request-private-canary"}}
             ]}]})";
  }

  void Load(const std::string& control, History history) {
    auto model_options = ModelOptions();
    model_options.row_count = 1;
    model_options.sources.control = iree_make_cstring_view(control.c_str());
    IREE_ASSERT_OK(loom_serve_text_model_allocate(
        device_, storage_owner_, &model_options, host_allocator_, &model_));
    auto options = ServiceOptions();
    options.diagnostic_sink =
        loom_service::testing::CollectDiagnostics(&diagnostics_);
    IREE_ASSERT_OK(ConfigureHistory(history, host_allocator_,
                                    &options.history_mode, &stream_));
    options.row_count = 1;
    options.max_sessions = 1;
    IREE_ASSERT_OK(loom_serve_text_service_allocate(
        model_, &options, stream_, host_allocator_, &service_));
    interface_ = loom_serve_text_service_interface(service_);
    Observe(interface_);
  }

  void TearDown() override {
    loom_serve_text_service_free(service_, IREE_STATUS_OK);
    loom_runtime_telemetry_stream_free(stream_);
    SourceTextServiceTest::TearDown();
  }

  bool Idle() {
    const auto snapshot = interface_.snapshot(interface_.runtime.self);
    return !interface_.runtime.vtable->is_pending(interface_.runtime.self) &&
           !snapshot.active_requests && !snapshot.queued_requests;
  }

  std::string DrainModelFailure() {
    auto* notification = loom_serve_http_server_notification(server_);
    size_t failures = 0;
    std::string original;
    while (!Idle()) {
      const auto ticket = iree_notification_prepare_wait(notification);
      bool progress = false;
      iree_status_t status = interface_.runtime.vtable->advance(
          interface_.runtime.self, 0, &progress);
      const bool failed = !iree_status_is_ok(status);
      if (failed) {
        ++failures;
        original = iree::Status::ToString(status);
        EXPECT_EQ(iree_status_code(status), IREE_STATUS_INVALID_ARGUMENT);
      }
      // The owner consumes the original before the remaining receipts retire.
      iree_status_free(status);
      if (Idle() || progress || failed) {
        iree_notification_cancel_wait(notification);
      } else {
        iree_notification_commit_wait(notification, ticket, IREE_DURATION_ZERO,
                                      IREE_TIME_INFINITE_FUTURE);
      }
    }
    EXPECT_EQ(failures, 1u);
    return original;
  }

  void ExpectFailedEnds(size_t expected_count,
                        const std::string& expected_message) {
    uint64_t cursor = 0;
    size_t count = 0;
    const auto head = loom_runtime_telemetry_stream_head(stream_);
    while (cursor < head) {
      loom_runtime_telemetry_record_t record;
      ASSERT_EQ(loom_runtime_telemetry_stream_read(stream_, &cursor, &record),
                LOOM_RUNTIME_TELEMETRY_READ_RECORD);
      if (record.event != &LOOM_SERVICE_TELEMETRY_REQUEST_END) {
        continue;
      }
      ++count;
      loom_service_telemetry_end_record_t end;
      std::memcpy(&end, record.data.words, sizeof(end));
      EXPECT_EQ(end.outcome, LOOM_SERVICE_TELEMETRY_FAILED);
      EXPECT_EQ(end.diagnostic.code, IREE_STATUS_INVALID_ARGUMENT);
      EXPECT_EQ(std::string(end.diagnostic.message, end.diagnostic.length),
                expected_message);
      EXPECT_FALSE(end.diagnostic.truncated);
      IREE_ASSERT_OK(record.event->read_fields(
          &record,
          {const_cast<std::string*>(&expected_message),
           [](void* self, iree_host_size_t field_count,
              const loom_runtime_telemetry_field_t* fields) {
             const auto& expected = *static_cast<std::string*>(self);
             EXPECT_EQ(field_count, 6u);
             if (field_count == 6) {
               EXPECT_EQ(fields[0].kind, LOOM_RUNTIME_TELEMETRY_FIELD_STRING);
               EXPECT_TRUE(iree_string_view_equal(fields[0].value.string_value,
                                                  IREE_SV("failed")));
               EXPECT_EQ(fields[3].value.uint64_value,
                         IREE_STATUS_INVALID_ARGUMENT);
               EXPECT_EQ(fields[4].kind, LOOM_RUNTIME_TELEMETRY_FIELD_BOOL);
               EXPECT_FALSE(fields[4].value.bool_value);
               EXPECT_EQ(std::string(fields[5].value.string_value.data,
                                     fields[5].value.string_value.size),
                         expected);
             }
             return iree_ok_status();
           }}));
    }
    EXPECT_EQ(count, expected_count);
  }

  std::string Logs() {
    iree_string_builder_t output;
    iree_string_builder_initialize(host_allocator_, &output);
    IREE_EXPECT_OK(loom_serve_http_logs(stream_, interface_.telemetry.counters,
                                        IREE_SV("fixture-text"), {}, &output));
    const iree_string_view_t value = iree_string_builder_view(&output);
    const std::string result(value.data, value.size);
    iree_string_builder_deinitialize(&output);
    return result;
  }

  // Model-borrowing service, retired before the fixture releases its model.
  loom_serve_text_service_t* service_ = nullptr;
  // Production owner callbacks, serialized by this test's driver.
  loom_serve_service_t interface_ = {};
  // Registration-style history, retained beyond service destruction.
  loom_runtime_telemetry_stream_t* stream_ = nullptr;
};

TEST_F(FailedTextDiagnosticsTest, OutputFailureRetainsRequestDiagnostic) {
  ASSERT_NO_FATAL_FAILURE(Prepare(false));
  const std::string response_offset =
      std::to_string(Oracle::Complete("ab", 16).size());
  const std::string client_diagnostic =
      "source parse_tools failed for response suffix beginning at byte " +
      response_offset;
  const std::string telemetry_diagnostic =
      "parse_tools failed; response suffix begins at byte " + response_offset;
  for (size_t i = 0; i < 2; ++i) {
    const int client = Send(Request(Message("user", "ab")));
    loom_serve_http_claim_t* connection = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(client, interface_, &connection));
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
    const std::string response = Read(client);
    EXPECT_NE(response.find(client_diagnostic + ": generated-private-canary"),
              std::string::npos);
    EXPECT_NE(response.find("loom_output_error"), std::string::npos);
    EXPECT_EQ(interface_.telemetry.counters->failed, i + 1);
    EXPECT_EQ(interface_.telemetry.counters->cancelled, 0u);
  }
  const std::string logs = Logs();
  EXPECT_NE(logs.find(telemetry_diagnostic), std::string::npos);
  EXPECT_EQ(logs.find(client_diagnostic), std::string::npos);
  EXPECT_EQ(logs.find("generated-private-canary"), std::string::npos);
  // The second request is accepted: translation failure belongs to its request,
  // not the model. Its captured diagnostic survives request storage reuse.
  loom_serve_text_service_free(service_, IREE_STATUS_OK);
  service_ = nullptr;
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  ExpectFailedEnds(2, telemetry_diagnostic);
}

TEST_F(FailedTextDiagnosticsTest, UnreadRoleCommitsTheStreamBeforeToolFailure) {
  ASSERT_NO_FATAL_FAILURE(Prepare(false));
  StalledClient stalled;
  ASSERT_NO_FATAL_FAILURE(
      stalled.Send(server_, Request(Message("user", "ab"), 1)));
  loom_serve_http_claim_t* claim = nullptr;
  ASSERT_NO_FATAL_FAILURE(AcceptLoopback(interface_, &claim));
  // The accepted role holds the only send slot. The worker has already
  // failed parse_tools when the client first starts reading.
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
    const auto state = interface_.snapshot(interface_.runtime.self);
    return !state.queued_requests &&
           !interface_.runtime.vtable->is_pending(interface_.runtime.self) &&
           std::string(state.phase) == "idle";
  }));
  ASSERT_EQ(interface_.snapshot(interface_.runtime.self).active_requests, 1u);
  EXPECT_EQ(interface_.telemetry.counters->output_tokens, 1u);
  EXPECT_EQ(Sample(interface_).at("text").at("backpressured_rows"), 1u);
  EXPECT_FALSE(stalled.HasSendCredit());
  EXPECT_TRUE(diagnostics_.empty());
  std::string response;
  std::thread reader([&] {
    response = stalled.Read();
    stalled.Close();
  });
  EXPECT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
  reader.join();
  EXPECT_EQ(
      response.find("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"),
      0u)
      << response;
  const auto error = response.find("data: {\"error\":");
  ASSERT_NE(error, std::string::npos);
  EXPECT_LT(response.find(R"("role":"assistant")"), error);
  EXPECT_NE(response.find("parse_tools failed", error), std::string::npos);
  const auto terminal = response.find("data: ", error + 1);
  ASSERT_NE(terminal, std::string::npos);
  EXPECT_EQ(response.substr(terminal), "data: [DONE]\n\n");
  EXPECT_EQ(interface_.telemetry.counters->failed, 1u);
  ASSERT_EQ(diagnostics_.size(), 1u);
  EXPECT_EQ(diagnostics_[0].work, LOOM_SERVICE_WORK_FAILED);
  EXPECT_EQ(diagnostics_[0].delivery, LOOM_SERVICE_DELIVERY_ACCEPTED);
  EXPECT_NE(diagnostics_[0].work_status.find("generated-private-canary"),
            std::string::npos);
}

class FailedTextHistoryTest : public FailedTextDiagnosticsTest,
                              public ::testing::WithParamInterface<History> {};

TEST_F(FailedTextDiagnosticsTest, HostInputFailureIsPrivateForBothQueries) {
  const auto control =
      iree::testing::MakeTempFilePath("host_input_failure_control", ".loom");
  ASSERT_NO_FATAL_FAILURE(EditNativeProvider(
      directory_ + "/control.loom", control,
      "func.call @require(%c0, %error) : (i32, buffer)",
      "%flags = scalar.constant 48879 : i32\n"
      "  %tokens, %count = func.call @encode(%arguments, %flags, %c0_i64) "
      ": (buffer, i32, i64) -> (buffer, i64)"));
  ASSERT_NO_FATAL_FAILURE(Load(control, History::kBorrowed));
  for (const char* path :
       {"/v1/chat/completions", "/v1/chat/completions/input_tokens"}) {
    const int client = Send(HistoryRequest(false), "", path);
    loom_serve_http_claim_t* claim = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(client, interface_, &claim));
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
    const auto response = Read(client);
    EXPECT_EQ(response.find("HTTP/1.1 400"), 0u) << response;
    EXPECT_NE(response.find(R"("code":"INVALID_ARGUMENT")"), std::string::npos);
    EXPECT_NE(response.find(R"("message":"model input preparation failed")"),
              std::string::npos)
        << response;
    EXPECT_EQ(response.find("0x0000beef"), std::string::npos) << response;
  }
  const auto logs = Logs();
  EXPECT_NE(logs.find("render_tool failed at messages[1].tool_calls[0]"),
            std::string::npos);
  EXPECT_EQ(logs.find("0x0000beef"), std::string::npos);
}

TEST_P(FailedTextHistoryTest,
       HistoryRejectionPrecedesStreamingAndStaysPrivate) {
  ASSERT_NO_FATAL_FAILURE(PrepareHistory(GetParam()));
  for (const char* path :
       {"/v1/chat/completions", "/v1/chat/completions/input_tokens"}) {
    for (bool stream : {false, true}) {
      const int client = Send(HistoryRequest(stream), "", path);
      loom_serve_http_claim_t* claim = nullptr;
      ASSERT_NO_FATAL_FAILURE(Accept(client, interface_, &claim));
      ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
      const auto response = Read(client);
      EXPECT_EQ(response.find("HTTP/1.1 400"), 0u) << response;
      EXPECT_EQ(response.find("text/event-stream"), std::string::npos);
      EXPECT_NE(response.find(R"("type":"loom_request_error")"),
                std::string::npos);
      EXPECT_NE(response.find(R"("code":"INVALID_ARGUMENT")"),
                std::string::npos);
      EXPECT_NE(
          response.find(
              R"("message":"messages[1].tool_calls[1]: request-private-canary")"),
          std::string::npos)
          << response;
    }
  }
  EXPECT_EQ(interface_.telemetry.counters->rejected, 4u);
  EXPECT_EQ(interface_.telemetry.counters->input_tokens, 0u);
  CheckHistory(GetParam(), stream_, interface_.telemetry.stream);
  if (GetParam() == History::kBorrowed) {
    const auto logs = Logs();
    EXPECT_NE(logs.find("render_tool failed at messages[1].tool_calls[1]"),
              std::string::npos);
    EXPECT_EQ(logs.find("request-private-canary"), std::string::npos);
  }
}

TEST_F(FailedTextDiagnosticsTest, OnlyHistoryFailuresHaveCoordinates) {
  ASSERT_NO_FATAL_FAILURE(PrepareHistory(History::kBorrowed));
  // The first call renders successfully. Native decoding rejects the second
  // before the renderer runs. Later requests fail outside the message loop.
  const struct {
    // Request fields following the model selection.
    const char* fields;
    // Start of the primary client reason.
    const char* reason;
    // Full bounded diagnostic published for this rejection.
    const char* diagnostic;
  } cases[] = {
      {R"("messages":[{"role":"assistant","tool_calls":[)"
       R"({"type":"function","function":{"name":"a","arguments":"{}"}},)"
       R"({"type":"function"}]}])",
       "messages[0].tool_calls[1]: missing chat field 'function'",
       "tool call decoding failed at messages[0].tool_calls[1]"},
      {R"("messages":[{"role":"user","content":"a"}],"enable_thinking":true)",
       "text fixture accepts", "chat_begin failed"},
      {R"("messages":[{"role":"user","content":"a"}],"temperature":1)",
       "text fixture supports", "request_options failed"},
  };
  for (const auto& test : cases) {
    SCOPED_TRACE(test.fields);
    const int client = Send(
        std::string(R"({"model":"fixture-text",)") + test.fields + "}", "");
    loom_serve_http_claim_t* claim = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(client, interface_, &claim));
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
    const auto response = Read(client);
    EXPECT_EQ(response.find("HTTP/1.1 400"), 0u) << response;
    EXPECT_NE(response.find(std::string(R"("message":")") + test.reason),
              std::string::npos)
        << response;
    const auto logs = Logs();
    EXPECT_NE(logs.find(std::string(R"("message":")") + test.diagnostic + "\""),
              std::string::npos)
        << logs;
    EXPECT_EQ(logs.find(test.reason), std::string::npos);
  }
}

TEST_P(FailedTextHistoryTest, HistoryRejectionSurvivesFailedDeliveryPrivately) {
  ASSERT_NO_FATAL_FAILURE(PrepareHistory(GetParam()));
  for (const char* path :
       {"/v1/chat/completions", "/v1/chat/completions/input_tokens"}) {
    const int client = Send(HistoryRequest(true), "", path);
    loom_serve_http_claim_t* claim = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(client, interface_, &claim));
    send_allocator_.FailNextOwnerAllocation();
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
    ASSERT_FALSE(send_allocator_.armed());
    EXPECT_TRUE(Read(client, /*allow_empty=*/true).empty());
  }
  EXPECT_EQ(interface_.telemetry.counters->failed, 2u);
  ASSERT_EQ(diagnostics_.size(), 2u);
  for (size_t i = 0; i < diagnostics_.size(); ++i) {
    const auto& diagnostic = diagnostics_[i];
    EXPECT_EQ(diagnostic.request, i + 1);
    EXPECT_EQ(diagnostic.work, LOOM_SERVICE_WORK_DECLINED);
    EXPECT_EQ(diagnostic.delivery, LOOM_SERVICE_DELIVERY_FAILED);
    EXPECT_TRUE(diagnostic.delivery_is_primary());
    EXPECT_EQ(diagnostic.summary,
              "render_tool failed at messages[1].tool_calls[1]");
    EXPECT_NE(diagnostic.work_status.find("request-private-canary"),
              std::string::npos);
    EXPECT_NE(diagnostic.delivery_status.find("response allocation witness"),
              std::string::npos);
  }
  CheckHistory(GetParam(), stream_, interface_.telemetry.stream);
  if (GetParam() == History::kBorrowed) {
    const auto logs = Logs();
    EXPECT_NE(logs.find("render_tool failed at messages[1].tool_calls[1]"),
              std::string::npos);
    EXPECT_NE(logs.find("response delivery failed"), std::string::npos);
    EXPECT_EQ(logs.find("response allocation witness"), std::string::npos);
    EXPECT_EQ(logs.find("request-private-canary"), std::string::npos);
  }
}

TEST_F(FailedTextDiagnosticsTest, WithdrawalKeepsHistoryRejectionPrivate) {
  ASSERT_NO_FATAL_FAILURE(PrepareHistory(History::kBorrowed));
  for (const char* path :
       {"/v1/chat/completions", "/v1/chat/completions/input_tokens"}) {
    const int client = Send(HistoryRequest(false), "", path);
    loom_serve_http_claim_t* claim = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(client, interface_, &claim));
    // Lend the head to the CPU, then disconnect before the owner consumes
    // the result. The claim stays borrowed until the next owner turn.
    bool progress = false;
    IREE_ASSERT_OK(interface_.runtime.vtable->advance(interface_.runtime.self,
                                                      0, &progress));
    ASSERT_TRUE(interface_.runtime.vtable->is_pending(interface_.runtime.self));
    const linger reset = {1, 0};
    ASSERT_EQ(setsockopt(client, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)),
              0);
    ASSERT_EQ(close(client), 0);
    ASSERT_TRUE(iree_notification_await(
        loom_serve_http_server_notification(server_),
        [](void* self) {
          return !loom_serve_http_claim_is_open(
              static_cast<loom_serve_http_claim_t*>(self));
        },
        claim, iree_infinite_timeout()));
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
  }
  EXPECT_EQ(interface_.telemetry.counters->cancelled, 2u);
  ASSERT_EQ(diagnostics_.size(), 2u);
  for (const auto& diagnostic : diagnostics_) {
    EXPECT_EQ(diagnostic.work, LOOM_SERVICE_WORK_DECLINED);
    EXPECT_EQ(diagnostic.delivery, LOOM_SERVICE_DELIVERY_WITHDRAWN);
    EXPECT_NE(diagnostic.work_status.find("request-private-canary"),
              std::string::npos);
    EXPECT_EQ(diagnostic.delivery_status, "OK");
  }
  const auto logs = Logs();
  EXPECT_NE(logs.find("render_tool failed at messages[1].tool_calls[1]"),
            std::string::npos);
  EXPECT_EQ(logs.find("request-private-canary"), std::string::npos);
}

TEST_P(FailedTextHistoryTest, FailedErrorSendRetainsTranslationCause) {
  ASSERT_NO_FATAL_FAILURE(Prepare(false, GetParam()));
  const int client = Send(
      R"({"model":"fixture-text","max_tokens":16,"messages":[{"role":"user","content":"ab"}]})");
  loom_serve_http_claim_t* claim = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client, interface_, &claim));
  send_allocator_.FailNextOwnerAllocation();
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
  ASSERT_FALSE(send_allocator_.armed());
  EXPECT_TRUE(Read(client, /*allow_empty=*/true).empty());
  EXPECT_EQ(interface_.telemetry.counters->failed, 1u);
  EXPECT_EQ(interface_.telemetry.counters->cancelled, 0u);
  CheckHistory(GetParam(), stream_, interface_.telemetry.stream);
  ASSERT_EQ(diagnostics_.size(), 1u);
  const auto& diagnostic = diagnostics_[0];
  EXPECT_EQ(diagnostic.model, "fixture-text");
  EXPECT_EQ(
      diagnostic.stream_ordinal,
      interface_.telemetry.stream
          ? loom_runtime_telemetry_stream_identity(interface_.telemetry.stream)
                .ordinal
          : 0u);
  EXPECT_EQ(diagnostic.request, 1u);
  EXPECT_EQ(diagnostic.work, LOOM_SERVICE_WORK_FAILED);
  EXPECT_EQ(diagnostic.delivery, LOOM_SERVICE_DELIVERY_FAILED);
  EXPECT_FALSE(diagnostic.delivery_is_primary());
  EXPECT_NE(diagnostic.work_status.find("generated-private-canary"),
            std::string::npos);
  EXPECT_NE(diagnostic.delivery_status.find("response allocation witness"),
            std::string::npos);
  EXPECT_EQ(diagnostic.summary,
            "parse_tools failed; response suffix begins at byte " +
                std::to_string(Oracle::Complete("ab", 16).size()));
  if (GetParam() == History::kBorrowed) {
    ExpectFailedEnds(1, diagnostic.summary);
    const auto logs = Logs();
    EXPECT_NE(logs.find("response delivery failed"), std::string::npos);
    EXPECT_EQ(logs.find("response allocation witness"), std::string::npos);
    EXPECT_EQ(logs.find("generated-private-canary"), std::string::npos);
  }
}

TEST_P(FailedTextHistoryTest, NativeCauseOutlivesModelAndHistory) {
  ASSERT_NO_FATAL_FAILURE(Prepare(false, GetParam()));
  loom_serve_text_request_t request = {};
  iree_string_builder_initialize(host_allocator_, &request.body);
  IREE_ASSERT_OK(iree_string_builder_append_cstring(
      &request.body, Request(Message("user", "ab")).c_str()));
  loom_serve_text_stream_t* value = nullptr;
  auto status = loom_serve_text_service_try_open(service_, &request, &value);
  iree_string_builder_deinitialize(&request.body);
  IREE_ASSERT_OK(status);
  std::unique_ptr<loom_serve_text_stream_t,
                  decltype(&loom_serve_text_stream_close)>
      stream(value, loom_serve_text_stream_close);
  ASSERT_NE(stream, nullptr);
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
    if (loom_serve_text_stream_peek(stream.get())) {
      loom_serve_text_stream_consume(stream.get());
    }
    return loom_serve_text_stream_is_complete(stream.get());
  }));
  EXPECT_EQ(interface_.telemetry.counters->failed, 1u);
  CheckHistory(GetParam(), stream_, interface_.telemetry.stream);
  if (stream_) {
    EXPECT_EQ(Logs().find("generated-private-canary"), std::string::npos);
  }
  loom_serve_text_service_free(service_, IREE_STATUS_OK);
  service_ = nullptr;
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  loom_runtime_telemetry_stream_free(stream_);
  stream_ = nullptr;
  ASSERT_EQ(diagnostics_.size(), 1u);
  for (int i = 0; i < 2; ++i) {
    auto failure = loom_serve_text_stream_status(stream.get());
    EXPECT_EQ(iree::Status::ToString(failure), diagnostics_[0].work_status);
    EXPECT_EQ(iree_status_code(failure), IREE_STATUS_INVALID_ARGUMENT);
#if IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS
    const auto message = iree_status_message(failure);
    EXPECT_NE(std::string(message.data, message.size)
                  .find("generated-private-canary"),
              std::string::npos);
#endif
    iree_status_free(failure);
  }
}

TEST_P(FailedTextHistoryTest, ModelFailureReachesActiveQueuedAndControl) {
  ASSERT_NO_FATAL_FAILURE(Prepare(true, GetParam()));
  loom_serve_http_claim_t* connection = nullptr;
  const int active =
      Send(Request(Message("user", "ab")), "X-Loom-Session: active\r\n");
  ASSERT_NO_FATAL_FAILURE(Accept(active, interface_, &connection));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
    return std::string(interface_.snapshot(interface_.runtime.self).phase) ==
           "execute";
  }));
  const int queued = Send(Request(Message("user", "ax")));
  ASSERT_NO_FATAL_FAILURE(Accept(queued, interface_, &connection));
  const loom_serve_text_checkpoint_request_t request = {
      .action = LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN,
      .name = IREE_SV("retained"),
      .session = IREE_SV("active"),
  };
  loom_serve_text_checkpoint_control_t* control = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_try_open_checkpoint(service_, &request,
                                                             &control));
  std::unique_ptr<loom_serve_text_checkpoint_control_t,
                  decltype(&loom_serve_text_checkpoint_control_close)>
      control_owner(control, loom_serve_text_checkpoint_control_close);
  ASSERT_NE(control, nullptr);
  EXPECT_EQ(interface_.snapshot(interface_.runtime.self).active_requests, 1u);
  EXPECT_EQ(interface_.snapshot(interface_.runtime.self).queued_requests, 2u);

  const auto pending = loom_serve_text_model_pool_usage(model_).pending;
  ASSERT_GT(pending, 0u);
  const std::string original = DrainModelFailure();
  ASSERT_EQ(diagnostics_.size(), 3u);
  std::set<uint64_t> receipts;
  for (const auto& diagnostic : diagnostics_) {
    receipts.insert(diagnostic.request);
    EXPECT_EQ(diagnostic.work, LOOM_SERVICE_WORK_FAILED);
    EXPECT_EQ(diagnostic.delivery, LOOM_SERVICE_DELIVERY_ACCEPTED);
    EXPECT_EQ(diagnostic.work_status, original);
    EXPECT_EQ(diagnostic.delivery_status, "OK");
  }
  EXPECT_EQ(receipts, (std::set<uint64_t>{1, 2, 3}));
  EXPECT_EQ(interface_.telemetry.counters->failed, 3u);
  EXPECT_EQ(interface_.telemetry.counters->cancelled, 0u);
  const auto stream = Read(active);
  EXPECT_EQ(stream.find("HTTP/1.1 200 "), 0u) << stream;
  EXPECT_NE(stream.find("data: {\"error\":"), std::string::npos) << stream;
  EXPECT_EQ(stream.find("data: [DONE]"), std::string::npos);
  const auto response = Read(queued);
  EXPECT_EQ(response.find("HTTP/1.1 503 "), 0u) << response;
  for (const auto* body : {&stream, &response}) {
    EXPECT_NE(body->find("loom_model_error"), std::string::npos);
    EXPECT_NE(body->find("INVALID_ARGUMENT"), std::string::npos);
    EXPECT_EQ(body->find("source boundary failed"), std::string::npos);
  }
  EXPECT_TRUE(loom_serve_text_checkpoint_control_is_complete(control));
  if (GetParam() == History::kBorrowed) {
    const auto logs = Logs();
    EXPECT_NE(logs.find("text model failed"), std::string::npos);
    EXPECT_EQ(logs.find("source boundary failed"), std::string::npos);
  }
  CheckHistory(GetParam(), stream_, interface_.telemetry.stream);
  EXPECT_EQ(SampleCount(interface_.telemetry.latency
                            ->outcomes[LOOM_SERVICE_TELEMETRY_FAILED]),
            3u);
  loom_serve_text_service_free(service_, IREE_STATUS_OK);
  service_ = nullptr;
  // Retiring every receipt does not prove that the failed epoch released
  // device storage. Only the model can retire this reservation.
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).pending, pending);
  if (GetParam() == History::kBorrowed) {
    ExpectFailedEnds(3, "INVALID_ARGUMENT");
  }
  iree_status_t status = loom_serve_text_checkpoint_control_status(control);
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_INVALID_ARGUMENT);
  EXPECT_TRUE(iree_string_view_equal(iree_status_message(status),
                                     IREE_SV("source boundary failed")));
  iree_status_free(status);
}

TEST_F(FailedTextDiagnosticsTest, FailedUnavailableNoticeKeepsModelCause) {
  ASSERT_NO_FATAL_FAILURE(Prepare(true, History::kDisabled));
  // No stream has started. The first submission is the unavailable notice.
  const int client = Send(
      R"({"model":"fixture-text","max_tokens":2,"messages":[{"role":"user","content":"ab"}]})");
  loom_serve_http_claim_t* claim = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client, interface_, &claim));
  send_allocator_.FailNextOwnerAllocation();
  const std::string original = DrainModelFailure();
  EXPECT_FALSE(send_allocator_.armed());
  EXPECT_TRUE(Read(client, /*allow_empty=*/true).empty());
  EXPECT_EQ(interface_.telemetry.counters->failed, 1u);
  ASSERT_EQ(diagnostics_.size(), 1u);
  EXPECT_EQ(diagnostics_[0].work_status, original);
  EXPECT_EQ(diagnostics_[0].delivery, LOOM_SERVICE_DELIVERY_FAILED);
  EXPECT_NE(diagnostics_[0].delivery_status.find("response allocation witness"),
            std::string::npos);
  EXPECT_FALSE(diagnostics_[0].delivery_is_primary());
}

INSTANTIATE_TEST_SUITE_P(Recording, FailedTextHistoryTest, kHistories);

TEST_F(SourceTextServiceTest, DisabledHistoryRejectsStreamOrHeartbeat) {
  auto options = ServiceOptions();
  options.history_mode = LOOM_SERVICE_HISTORY_DISABLED;
  loom_runtime_telemetry_stream_t* stream = nullptr;
  IREE_ASSERT_OK(
      loom_runtime_telemetry_stream_allocate(1, host_allocator_, &stream));
  loom_serve_text_service_t* service = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_service_allocate(model_, &options, stream,
                                       host_allocator_, &service));
  EXPECT_EQ(service, nullptr);
  loom_runtime_telemetry_stream_free(stream);
  options.heartbeat_interval = iree_make_duration_ms(1);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_service_allocate(model_, &options, nullptr,
                                       host_allocator_, &service));
  EXPECT_EQ(service, nullptr);
}

class TextHistoryTest : public SourceTextServiceTest,
                        public ::testing::WithParamInterface<History> {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = SourceTextServiceTest::ModelOptions();
    options.row_count = 1;
    return options;
  }
};

TEST_P(TextHistoryTest, FirstOutputExcludesFramingAndEmptyCompletions) {
  for (const bool streaming : {false, true}) {
    SCOPED_TRACE(streaming ? "streaming" : "nonstreaming");
    auto options = ServiceOptions();
    options.row_count = 1;
    options.max_sessions = 1;
    loom_runtime_telemetry_stream_t* stream = nullptr;
    IREE_ASSERT_OK(ConfigureHistory(GetParam(), host_allocator_,
                                    &options.history_mode, &stream));
    std::unique_ptr<loom_runtime_telemetry_stream_t,
                    decltype(&loom_runtime_telemetry_stream_free)>
        history(stream, loom_runtime_telemetry_stream_free);
    loom_serve_text_service_t* value = nullptr;
    IREE_ASSERT_OK(loom_serve_text_service_allocate(
        model_, &options, history.get(), host_allocator_, &value));
    auto destroy = [](loom_serve_text_service_t* service) {
      loom_serve_text_service_free(service, IREE_STATUS_OK);
    };
    std::unique_ptr<loom_serve_text_service_t, decltype(destroy)> service(
        value, destroy);
    const auto interface = loom_serve_text_service_interface(value);
    Observe(interface);
    const auto idle = [&] {
      return !interface.runtime.vtable->is_pending(interface.runtime.self) &&
             !interface.runtime.vtable->is_active(interface.runtime.self) &&
             !interface.snapshot(interface.runtime.self).queued_requests;
    };
    const auto request = [streaming](const char* prompt) {
      return std::string(R"({"model":"fixture-text","stream":)") +
             (streaming ? "true" : "false") +
             R"(,"max_tokens":4,"messages":[{"role":"user","content":")" +
             prompt + R"("}]})";
    };
    loom_serve_http_claim_t* connection = nullptr;
    const int first = Send(request("abxa"));
    ASSERT_NO_FATAL_FAILURE(Accept(first, interface, &connection));
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
      return std::string(interface.snapshot(interface.runtime.self).phase) ==
             "execute";
    }));
    // Streaming headers and the assistant-role event have carrier acceptance,
    // but the owner has not consumed any model result yet.
    EXPECT_EQ(FirstOutputCount(interface), 0u);
    EXPECT_EQ(interface.snapshot(interface.runtime.self).active_requests, 1u);
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
        interface, [&] { return FirstOutputCount(interface) == 1; }));
    if (streaming) {
      EXPECT_EQ(interface.telemetry.counters->completed, 0u);
    }
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, idle));
    const auto first_response = Read(first);
    EXPECT_NE(first_response.find(R"("id":"loom-1")"), std::string::npos);
    if (!streaming) {
      EXPECT_NE(first_response.find(R"("prompt_n":4,)"), std::string::npos)
          << first_response;
    }
    if (streaming) {
      EXPECT_EQ(Content(first_response), Oracle::Complete("abxa", 4));
    } else {
      EXPECT_NE(first_response.find("\"content\":\"" +
                                    Oracle::Complete("abxa", 4) + "\""),
                std::string::npos);
    }
    EXPECT_EQ(FirstOutputCount(interface), 1u);

    // Eleven consumed positions select EOS immediately, producing a successful
    // empty response. Neither its stop event nor usage is meaningful output.
    const int empty = Send(request("aaaaaaaaaaa"));
    ASSERT_NO_FATAL_FAILURE(Accept(empty, interface, &connection));
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
      return std::string(interface.snapshot(interface.runtime.self).phase) ==
             "execute";
    }));
    // This second anonymous request has reused the only row. Its lifetime
    // starts with its own receipt and no completed work from the first.
    loom_service_session_snapshot_t session = {};
    ASSERT_TRUE(
        interface.inspection.session_at(interface.runtime.self, 0, &session));
    EXPECT_EQ(session.id, 2u);
    EXPECT_EQ(session.request, 2u);
    EXPECT_EQ(session.counters.requests, 1u);
    EXPECT_EQ(session.counters.completed, 0u);
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, idle));
    const auto empty_response = Read(empty);
    EXPECT_NE(empty_response.find(R"("id":"loom-2")"), std::string::npos);
    if (streaming) {
      EXPECT_TRUE(Content(empty_response).empty());
    } else {
      EXPECT_NE(empty_response.find("\"content\":\"\""), std::string::npos);
    }
    EXPECT_EQ(FirstOutputCount(interface), 1u);
    EXPECT_EQ(interface.telemetry.counters->completed, 2u);
    if (streaming) {
      const int abandoned = Send(request("abxa"));
      ASSERT_NO_FATAL_FAILURE(Accept(abandoned, interface, &connection));
      ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
          interface, [&] { return FirstOutputCount(interface) == 2; }));
      const linger reset = {1, 0};
      ASSERT_EQ(
          setsockopt(abandoned, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)),
          0);
      ASSERT_EQ(close(abandoned), 0);
      ASSERT_TRUE(iree_notification_await(
          loom_serve_http_server_notification(server_),
          [](void* self) {
            return !loom_serve_http_claim_is_open(
                static_cast<loom_serve_http_claim_t*>(self));
          },
          connection, iree_infinite_timeout()));
      ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, idle));
      EXPECT_EQ(interface.telemetry.counters->cancelled, 1u);
      // Accepted output remains an observation even when its request later
      // cancels; it cannot become a completed-only latency sample.
      EXPECT_EQ(FirstOutputCount(interface), 2u);
    }
    CheckHistory(GetParam(), history.get(), interface.telemetry.stream);
    EXPECT_EQ(SampleCount(interface.telemetry.latency
                              ->outcomes[LOOM_SERVICE_TELEMETRY_COMPLETED]),
              2u);
    EXPECT_EQ(SampleCount(interface.telemetry.latency
                              ->outcomes[LOOM_SERVICE_TELEMETRY_CANCELLED]),
              streaming ? 1u : 0u);
    interface.runtime.vtable->set_observer(interface.runtime.self, {});
  }
}

INSTANTIATE_TEST_SUITE_P(Recording, TextHistoryTest, kHistories);

TEST_F(SourceTextServiceTest, DiscoveryReportsConfiguredSessionCapacity) {
  Start();
  const auto models = Read(Send("", "", "/v1/models", "GET"));
  EXPECT_NE(models.find(R"("input_tokens":true)"), std::string::npos) << models;
  for (const char* field :
       {R"("input_modalities":["text"])", R"("output_modalities":["text"])",
        R"("reasoning":false)", R"("context_length":96)",
        R"("limits":{"max_output_tokens":96,"default_output_tokens":16})"}) {
    EXPECT_NE(models.find(field), std::string::npos) << models;
  }
}

TEST_F(SourceTextServiceTest, NonstreamingDisconnectRetiresAnAcceptedEpoch) {
  const auto options = ServiceOptions();
  loom_serve_text_service_t* value = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                  host_allocator_, &value));
  auto destroy = [](loom_serve_text_service_t* service) {
    loom_serve_text_service_free(service, IREE_STATUS_OK);
  };
  std::unique_ptr<loom_serve_text_service_t, decltype(destroy)> service(
      value, destroy);
  const auto interface = loom_serve_text_service_interface(value);
  Observe(interface);
  const std::string request =
      R"({"model":"fixture-text","messages":[{"role":"user","content":"abxa"}],"max_tokens":2})";
  const int client = Send(request);
  loom_serve_http_claim_t* connection = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client, interface, &connection));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return std::string(interface.snapshot(interface.runtime.self).phase) ==
           "execute";
  }));
  // The owner has submitted a real epoch but cannot consume its completion
  // until it runs again. Nonstreaming output must not have published headers.
  char byte = 0;
  EXPECT_EQ(recv(client, &byte, 1, MSG_DONTWAIT), -1);
  EXPECT_TRUE(errno == EAGAIN || errno == EWOULDBLOCK);
  const linger reset = {1, 0};
  ASSERT_EQ(setsockopt(client, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)),
            0);
  ASSERT_EQ(close(client), 0);
  iree_notification_await(
      loom_serve_http_server_notification(server_),
      [](void* self) {
        return !loom_serve_http_claim_is_open(
            static_cast<loom_serve_http_claim_t*>(self));
      },
      connection, iree_infinite_timeout());
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return !interface.runtime.vtable->is_pending(interface.runtime.self) &&
           !interface.runtime.vtable->is_active(interface.runtime.self) &&
           !interface.snapshot(interface.runtime.self).queued_requests;
  }));
  EXPECT_EQ(interface.telemetry.counters->completed, 0u);
  EXPECT_EQ(interface.telemetry.counters->cancelled, 1u);
  EXPECT_EQ(FirstOutputCount(interface), 0u);
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).pending, 0u);

  const int next = Send(request);
  ASSERT_NO_FATAL_FAILURE(Accept(next, interface, &connection));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return !interface.runtime.vtable->is_pending(interface.runtime.self) &&
           !interface.runtime.vtable->is_active(interface.runtime.self) &&
           !interface.snapshot(interface.runtime.self).queued_requests;
  }));
  const std::string response = Read(next);
  EXPECT_EQ(response.find("HTTP/1.1 200"), 0u) << response;
  EXPECT_NE(response.find("Content-Type: application/json"), std::string::npos);
  EXPECT_NE(response.find(R"("message":{"role":"assistant","content":"bx"})"),
            std::string::npos);
  EXPECT_EQ(response.find("data:"), std::string::npos);
  EXPECT_EQ(interface.telemetry.counters->completed, 1u);
  EXPECT_EQ(interface.telemetry.counters->cancelled, 1u);
  EXPECT_EQ(interface.telemetry.counters->failed, 0u);
  EXPECT_EQ(FirstOutputCount(interface), 1u);
  interface.runtime.vtable->set_observer(interface.runtime.self, {});
}

TEST_F(SourceTextServiceTest, CheckpointClaimSurvivesDisconnectAndStopping) {
  for (const bool stopping : {false, true}) {
    SCOPED_TRACE(stopping ? "stopping" : "disconnected");
    const auto options = ServiceOptions();
    loom_serve_text_service_t* value = nullptr;
    IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                    host_allocator_, &value));
    auto destroy = [](loom_serve_text_service_t* service) {
      loom_serve_text_service_free(service, IREE_STATUS_OK);
    };
    std::unique_ptr<loom_serve_text_service_t, decltype(destroy)> service(
        value, destroy);
    const auto interface = loom_serve_text_service_interface(value);
    Observe(interface);
    const auto idle = [&] {
      return !interface.runtime.vtable->is_pending(interface.runtime.self) &&
             !interface.runtime.vtable->is_active(interface.runtime.self) &&
             !interface.snapshot(interface.runtime.self).queued_requests;
    };
    loom_serve_http_claim_t* connection = nullptr;
    const int generation =
        Send(Request(Message("user", "abxa"), 2), "X-Loom-Session: root\r\n");
    ASSERT_NO_FATAL_FAILURE(Accept(generation, interface, &connection));
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, idle));
    const auto first = Content(Read(generation));
    ASSERT_EQ(first, Oracle::Complete("abxa", 2));

    const int pin =
        Send("", "X-Loom-Session: root\r\n", "/v1/checkpoints/base");
    ASSERT_NO_FATAL_FAILURE(Accept(pin, interface, &connection));
    EXPECT_FALSE(interface.runtime.vtable->is_pending(interface.runtime.self));
    bool progress = false;
    IREE_ASSERT_OK(interface.runtime.vtable->advance(interface.runtime.self, 0,
                                                     &progress));
    EXPECT_TRUE(progress);
    // Pin ownership has been accepted. The owner has not consumed readiness,
    // even if the device/proactor has already completed its work.
    // Request-backed names must survive peer failure until the endpoint can be
    // published.
    ASSERT_TRUE(interface.runtime.vtable->is_pending(interface.runtime.self));
    EXPECT_EQ(interface.snapshot(interface.runtime.self).active_requests, 1u);
    char byte = 0;
    EXPECT_EQ(recv(pin, &byte, 1, MSG_DONTWAIT), -1);
    EXPECT_TRUE(errno == EAGAIN || errno == EWOULDBLOCK);
    if (!stopping) {
      const linger reset = {1, 0};
      ASSERT_EQ(setsockopt(pin, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)),
                0);
      ASSERT_EQ(close(pin), 0);
      ASSERT_TRUE(iree_notification_await(
          loom_serve_http_server_notification(server_),
          [](void* self) {
            return !loom_serve_http_claim_is_open(
                static_cast<loom_serve_http_claim_t*>(self));
          },
          connection, iree_infinite_timeout()));
    }
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
        interface, idle, stopping ? LOOM_RUNTIME_SERVICE_FLAG_STOPPING : 0));
    EXPECT_EQ(interface.telemetry.counters->completed, 1u);
    EXPECT_EQ(interface.telemetry.counters->cancelled, 1u);
    EXPECT_EQ(interface.telemetry.counters->failed, 0u);
    if (stopping) {
      EXPECT_TRUE(Read(pin, /*allow_empty=*/true).empty());
    } else {
      const int resumed = Send(
          Request(Message("user", "abxa") + "," + Message("assistant", first) +
                      "," + Message("user", "b"),
                  2),
          "X-Loom-Session: fork\r\nX-Loom-Checkpoint: base\r\n");
      ASSERT_NO_FATAL_FAILURE(Accept(resumed, interface, &connection));
      ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, idle));
      const auto response = Read(resumed);
      EXPECT_EQ(Content(response), Oracle::Complete("abxa" + first + "#b", 2));
      EXPECT_NE(response.find(R"("cached_tokens":5)"), std::string::npos);
      const int released = Send("", "", "/v1/checkpoints/base", "DELETE");
      ASSERT_NO_FATAL_FAILURE(Accept(released, interface, &connection));
      ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, idle));
      EXPECT_EQ(Read(released).find("HTTP/1.1 200"), 0u);
      EXPECT_EQ(interface.telemetry.counters->completed, 3u);
      EXPECT_EQ(interface.telemetry.counters->cancelled, 1u);
    }
    interface.runtime.vtable->set_observer(interface.runtime.self, {});
  }
}

TEST_F(RegisteredSourceTextServiceTest,
       FailedTextSourceLeavesPeerAndDiagnosticsUsable) {
  const auto package = iree::testing::MakeTempFilePath("failed_text_source");
  ASSERT_TRUE(std::filesystem::create_directory(package));
  for (const char* file : {"prepare.loom", "control.loom", "storage.loom",
                           "model.json", "weights.loom"}) {
    ASSERT_TRUE(std::filesystem::copy_file(directory_ + "/" + file,
                                           package + "/" + file));
  }
  {
    std::ofstream source(package + "/advance.loom");
    source << "this is not a source program\n";
    ASSERT_TRUE(source.good());
  }
  StartManaged();
  loom_runtime::testing::StalledStderr stalled;
  ASSERT_NO_FATAL_FAILURE(stalled.Begin());
  EXPECT_EQ(Read(Send(Declaration("fixture-text", directory_), "",
                      "/v1/models/register"))
                .find("HTTP/1.1 202"),
            0u);
  EXPECT_EQ(Read(Send(Declaration("broken", package, "drained"), "",
                      "/v1/models/register"))
                .find("HTTP/1.1 202"),
            0u);
  const int held =
      Send(R"({"model":"broken","content":"ab"})", "", "/tokenize");
  WaitModelState("broken", R"("held_requests":1)");
  EXPECT_EQ(Read(Send(R"({"model":"broken"})", "", "/v1/models/undrain"))
                .find("HTTP/1.1 200"),
            0u);
  EXPECT_EQ(Read(held).find("HTTP/1.1 503"), 0u);
  const auto failed = WaitModelState("broken", R"("registration":"failed")");
  EXPECT_NE(failed.find("advance.loom"), std::string::npos);
  EXPECT_NE(failed.find(R"("diagnostics":[{)"), std::string::npos);
  ::testing::TestPartResultArray wait_failures;
  {
    ::testing::ScopedFakeTestPartResultReporter reporter(
        ::testing::ScopedFakeTestPartResultReporter::
            INTERCEPT_ONLY_CURRENT_THREAD,
        &wait_failures);
    EXPECT_TRUE(WaitModelState("broken", R"("registration":"ready")").empty());
  }
  ASSERT_EQ(wait_failures.size(), 1);
  EXPECT_TRUE(wait_failures.GetTestPartResult(0).fatally_failed());
  EXPECT_EQ(Content(Read(Send(Request(Message("user", "ab"), 2)))),
            Oracle::Complete("ab", 2));
  StalledClient unregister;
  StalledClient status;
  {
    loom_runtime::testing::WorkerGate gate(loom_runtime_host_executor(host_));
    unregister.Send(server_, R"({"model":"broken"})", "/v1/models/unregister");
    unregister.WaitUntilRequestSent();
    status.Send(server_, "", "/v1/status", "GET");
    status.WaitUntilRequestSent();
  }
  EXPECT_EQ(unregister.Read().find("HTTP/1.1 202"), 0u);
  const std::string removing = status.Read();
  EXPECT_NE(removing.find(R"("id":"broken")"), std::string::npos) << removing;
  EXPECT_NE(removing.find(R"("registration":"failed")"), std::string::npos)
      << removing;
  EXPECT_NE(removing.find(R"("admission":"removing")"), std::string::npos)
      << removing;
  WaitModelAbsent("broken");
}

TEST_F(SourceTextServiceTest, PreparationOverlapsAcceptedEpoch) {
  CheckPreparationOverlap(OverlapAction::kComplete);
}

TEST_F(SourceTextServiceTest, DisconnectRetiresOverlappingPreparation) {
  CheckPreparationOverlap(OverlapAction::kDisconnect);
}

TEST_F(SourceTextServiceTest, StoppingRetiresOverlappingPreparation) {
  CheckPreparationOverlap(OverlapAction::kStop);
}

TEST_F(SourceTextServiceTest, DisconnectDuringRejectedPreparation) {
  CheckPreparationOverlap(OverlapAction::kDisconnect, "?",
                          IREE_STATUS_INVALID_ARGUMENT);
}

TEST_F(SourceTextServiceTest, StoppingDuringRejectedPreparation) {
  CheckPreparationOverlap(OverlapAction::kStop, "?",
                          IREE_STATUS_INVALID_ARGUMENT);
}

TEST_F(SourceTextServiceTest, StalledOutputPreservesPeerProgressAndResumes) {
  CheckOutputBackpressure(OverlapAction::kComplete);
}

TEST_F(SourceTextServiceTest, DisconnectReclaimsStalledOutput) {
  CheckOutputBackpressure(OverlapAction::kDisconnect);
}

TEST_F(SourceTextServiceTest, StoppingRetiresStalledOutput) {
  CheckOutputBackpressure(OverlapAction::kStop);
}

TEST_F(SourceTextServiceTest, RejectedInputBacklogYieldsToReadyDecode) {
  const auto options = ServiceOptions();
  loom_serve_text_service_t* value = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                  host_allocator_, &value));
  auto destroy = [](loom_serve_text_service_t* service) {
    loom_serve_text_service_free(service, IREE_STATUS_OK);
  };
  std::unique_ptr<loom_serve_text_service_t, decltype(destroy)> service(
      value, destroy);
  const auto interface = loom_serve_text_service_interface(value);
  Observe(interface);

  StalledClient stalled;
  ASSERT_NO_FATAL_FAILURE(
      stalled.Send(server_, Request(Message("user", "abxa"), 4)));
  loom_serve_http_claim_t* active = nullptr;
  ASSERT_NO_FATAL_FAILURE(AcceptLoopback(interface, &active));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    const auto state = interface.snapshot(interface.runtime.self);
    return state.active_requests == 1 &&
           !interface.runtime.vtable->is_pending(interface.runtime.self) &&
           std::string(state.phase) == "idle";
  }));
  ASSERT_EQ(interface.telemetry.counters->output_tokens, 1u);
  stalled.WaitUntilSendCreditExhausted();

  // Every malformed/oversized input is claimed before another owner turn. Its
  // CPU job can publish readiness, but cannot consume the rejection itself.
  std::vector<int> rejected;
  for (size_t i = 0; i < options.pending_capacity; ++i) {
    rejected.push_back(
        Send(i % 2 ? Request(Message("user", std::string(97, 'a'))) : "{"));
    loom_serve_http_claim_t* connection = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(rejected.back(), interface, &connection));
  }
  EXPECT_EQ(interface.telemetry.counters->rejected, 0u);
  EXPECT_EQ(interface.snapshot(interface.runtime.self).queued_requests,
            rejected.size());

  // Return actual network credit before allowing the owner to run. There is
  // now a ready decode alongside the pending CPU rejection, independent of
  // device speed or callback timing.
  std::string response;
  std::thread reader([&] {
    response = stalled.Read();
    stalled.Close();
  });
  stalled.WaitUntilSendCreditAvailable();
  EXPECT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return std::string(interface.snapshot(interface.runtime.self).phase) ==
           "execute";
  }));
  EXPECT_LT(interface.telemetry.counters->rejected, rejected.size());
  EXPECT_GT(interface.snapshot(interface.runtime.self).queued_requests, 0u);
  EXPECT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return !interface.runtime.vtable->is_pending(interface.runtime.self) &&
           !interface.runtime.vtable->is_active(interface.runtime.self) &&
           !interface.snapshot(interface.runtime.self).queued_requests;
  }));
  reader.join();
  EXPECT_EQ(Content(response), Oracle::Complete("abxa", 4));
  for (const int client : rejected) {
    EXPECT_EQ(Read(client).find("HTTP/1.1 400"), 0u);
  }
  EXPECT_EQ(interface.telemetry.counters->completed, 1u);
  EXPECT_EQ(interface.telemetry.counters->rejected, rejected.size());
  EXPECT_EQ(interface.telemetry.counters->cancelled, 0u);
  EXPECT_EQ(interface.telemetry.counters->failed, 0u);
  EXPECT_EQ(interface.telemetry.counters->output_tokens, 4u);

  // An idle model has no epoch to yield to. Another complete error backlog
  // must still drain without relying on a device or a new request to wake it.
  rejected.clear();
  for (size_t i = 0; i < options.pending_capacity; ++i) {
    rejected.push_back(Send("{"));
    loom_serve_http_claim_t* connection = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(rejected.back(), interface, &connection));
  }
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return !interface.runtime.vtable->is_pending(interface.runtime.self) &&
           !interface.snapshot(interface.runtime.self).queued_requests;
  }));
  for (const int client : rejected) {
    EXPECT_EQ(Read(client).find("HTTP/1.1 400"), 0u);
  }
  EXPECT_EQ(interface.telemetry.counters->completed, 1u);
  EXPECT_EQ(interface.telemetry.counters->rejected,
            2 * options.pending_capacity);
  interface.runtime.vtable->set_observer(interface.runtime.self, {});
}

TEST_F(SourceTextServiceTest, StoppingAccountsForQueuedControlAndCpuBorrowers) {
  auto options = ServiceOptions();
  loom_serve_text_service_t* service = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                  host_allocator_, &service));
  auto destroy = [](loom_serve_text_service_t* value) {
    loom_serve_text_service_free(value, IREE_STATUS_OK);
  };
  std::unique_ptr<loom_serve_text_service_t, decltype(destroy)> owner(service,
                                                                      destroy);
  const auto interface = loom_serve_text_service_interface(service);
  auto* notification = loom_serve_http_server_notification(server_);
  interface.runtime.vtable->set_observer(
      interface.runtime.self, {[](void* payload) {
                                 iree_notification_post(
                                     static_cast<iree_notification_t*>(payload),
                                     IREE_ALL_WAITERS);
                               },
                               notification});
  const auto accept = [&](int client) {
    loom_serve_http_claim_t* connection = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(client, interface, &connection));
  };
  const int generation =
      Send(Request(Message("user", "ab")), "X-Loom-Session: first\r\n");
  ASSERT_NO_FATAL_FAILURE(accept(generation));
  bool progress = false;
  IREE_ASSERT_OK(
      interface.runtime.vtable->advance(interface.runtime.self, 0, &progress));
  EXPECT_TRUE(progress);
  EXPECT_TRUE(interface.runtime.vtable->is_pending(interface.runtime.self));
  // CPU completion may already be posted, but only the owner can consume it.
  // Checkpoint and generation claims queue behind that real accepted borrower.
  const int control =
      Send("", "X-Loom-Session: first\r\n", "/v1/checkpoints/base");
  ASSERT_NO_FATAL_FAILURE(accept(control));
  const int queued =
      Send(Request(Message("user", "ab")), "X-Loom-Session: second\r\n");
  ASSERT_NO_FATAL_FAILURE(accept(queued));
  EXPECT_EQ(interface.snapshot(interface.runtime.self).queued_requests, 3u);
  bool complete = false;
  while (!complete) {
    const auto ticket = iree_notification_prepare_wait(notification);
    bool progress = false;
    IREE_ASSERT_OK(interface.runtime.vtable->advance(
        interface.runtime.self, LOOM_RUNTIME_SERVICE_FLAG_STOPPING, &progress));
    const auto state = interface.snapshot(interface.runtime.self);
    complete = !interface.runtime.vtable->is_pending(interface.runtime.self) &&
               !state.queued_requests && !state.active_requests;
    if (complete || progress) {
      iree_notification_cancel_wait(notification);
    } else {
      iree_notification_commit_wait(notification, ticket, IREE_DURATION_ZERO,
                                    IREE_TIME_INFINITE_FUTURE);
    }
  }
  EXPECT_EQ(interface.telemetry.counters->requests, 3u);
  EXPECT_EQ(interface.telemetry.counters->cancelled, 3u);
  EXPECT_EQ(interface.telemetry.counters->completed, 0u);
  EXPECT_TRUE(Read(generation, /*allow_empty=*/true).empty());
  EXPECT_TRUE(Read(control, /*allow_empty=*/true).empty());
  EXPECT_TRUE(Read(queued, /*allow_empty=*/true).empty());
  EXPECT_FALSE(interface.runtime.vtable->is_active(interface.runtime.self));
}

TEST_F(SourceTextServiceTest, TelemetryWrapDoesNotBlockTextOrChangeCounters) {
  Start();
  auto poll = [&](const std::string& cursor) {
    return Read(Send("",
                     "X-Loom-Model: fixture-text\r\n" +
                         (cursor.empty() ? std::string()
                                         : "X-Loom-Cursor: " + cursor + "\r\n"),
                     "/logz", "GET"));
  };
  auto cursor_of = [](const std::string& response) {
    const std::string marker = R"({"event":"cursor","value":")";
    const size_t start = response.find(marker);
    EXPECT_NE(start, std::string::npos) << response;
    if (start == std::string::npos) {
      return std::string();
    }
    const size_t first = start + marker.size();
    return response.substr(first, response.find('"', first) - first);
  };
  const std::string initial = poll("");
  ASSERT_EQ(initial.find("HTTP/1.1 200"), 0u);
  EXPECT_NE(initial.find(R"("event":"stream_begin","sequence":0)"),
            std::string::npos);
  const std::string slow = cursor_of(initial);
  std::string fast = slow;
  std::string events;
  auto drain = [&] {
    for (;;) {
      const std::string response = poll(fast);
      if (HasFatalFailure()) {
        return response;
      }
      EXPECT_EQ(response.find(R"("event":"gap")"), std::string::npos);
      events += response;
      const std::string next = cursor_of(response);
      if (next == fast) {
        return response;
      }
      fast = next;
    }
  };
  loom_runtime::testing::StalledStderr stalled;
  ASSERT_NO_FATAL_FAILURE(stalled.Begin());
  uint64_t input_tokens = 0;
  for (size_t wave = 0; wave < 10; ++wave) {
    std::vector<int> clients;
    std::vector<std::string> prompts;
    for (size_t row = 0; row < 4; ++row) {
      prompts.push_back("abxa" + std::string((wave * 4 + row) % 3, 'b'));
      clients.push_back(
          Send(Request(Message("user", prompts.back()), 2),
               "X-Loom-Session: row" + std::to_string(row) + "\r\n"));
      input_tokens += prompts.back().size() + 1;
    }
    for (size_t row = 0; row < clients.size(); ++row) {
      EXPECT_EQ(Content(Read(clients[row])), Oracle::Complete(prompts[row], 2));
    }
    drain();
  }
  // Retained continuation counts only appended work, not the shared prefix.
  const std::string first = Content(Read(
      Send(Request(Message("user", "abxa"), 2), "X-Loom-Session: root\r\n")));
  EXPECT_EQ(first, Oracle::Complete("abxa", 2));
  const std::string continued = Read(
      Send(Request(Message("user", "abxa") + "," + Message("assistant", first) +
                       "," + Message("user", "b"),
                   2),
           "X-Loom-Session: root\r\n"));
  EXPECT_EQ(Content(continued), Oracle::Complete("abxa" + first + "#b", 2));
  EXPECT_NE(continued.find(R"("cached_tokens":5)"), std::string::npos);
  input_tokens += 5 + 4;
  EXPECT_EQ(Read(Send("", "X-Loom-Session: root\r\n", "/v1/checkpoints/pin"))
                .find("HTTP/1.1 201"),
            0u);
  EXPECT_EQ(
      Read(Send("", "", "/v1/checkpoints/pin", "DELETE")).find("HTTP/1.1 200"),
      0u);
  EXPECT_EQ(
      Read(Send(Request(Message("user", "a")), "X-Loom-Session: bad space\r\n"))
          .find("HTTP/1.1 400"),
      0u);
  // Recycle every row. The retained root's final lifetime includes both turns,
  // while its old execution slot starts a distinct identity for the newcomer.
  for (size_t row = 0; row < 4; ++row) {
    EXPECT_EQ(Content(Read(Send(Request(Message("user", "abxa"), 2),
                                "X-Loom-Session: replacement" +
                                    std::to_string(row) + "\r\n"))),
              Oracle::Complete("abxa", 2));
    input_tokens += 5;
    drain();
  }
  // HTTP completion precedes asynchronous state trimming. Join maintenance
  // through the owner status before asserting that no further events arrive.
  const std::string idle =
      R"("status":{"phase":"idle","queued_requests":0,"active_requests":0,)";
  const std::string status = WaitModelState("fixture-text", idle);
  ASSERT_NE(status.find(idle), std::string::npos) << status;
  const std::string latest = drain();
  const std::string totals =
      R"("requests":49,"completed":48,"rejected":1,"cancelled":0,"failed":0,"input_tokens":)" +
      std::to_string(input_tokens) + R"(,"output_tokens":92,)";
  EXPECT_NE(latest.find(totals), std::string::npos) << latest;
  const size_t endpoint = events.find(R"("session":41,"position":9,)");
  ASSERT_NE(endpoint, std::string::npos) << events;
  const std::string lifetime =
      events.substr(endpoint, events.find('\n', endpoint) - endpoint);
  EXPECT_NE(
      lifetime.find(
          R"("counters":{"requests":2,"completed":2,"rejected":0,"cancelled":0,"failed":0,"input_tokens":9,"output_tokens":4,)"),
      std::string::npos)
      << lifetime;
  for (const char* event :
       {"prepared", "admit", "epoch", "span", "request_stats", "session_begin",
        "session_end", "checkpoint_pin", "checkpoint_release"}) {
    EXPECT_NE(events.find(std::string("\"event\":\"") + event + "\""),
              std::string::npos)
        << event;
  }
  // No prompt text enters observation records. Slow and new readers resume
  // independently after overwrite while current totals remain exact.
  EXPECT_EQ(events.find("abxa"), std::string::npos);
  const std::string resumed = poll(slow);
  EXPECT_NE(resumed.find(R"({"event":"gap","from":1,)"), std::string::npos);
  EXPECT_NE(resumed.find(totals), std::string::npos);
  EXPECT_NE(poll("").find(R"("partial":true)"), std::string::npos);
  const std::string final_poll = poll(fast);
  EXPECT_EQ(cursor_of(final_poll), fast) << final_poll;
  loom_serve_http_server_request_stop(server_);
  IREE_EXPECT_OK(http_.Join());
}

TEST_F(SourceTextServiceTest, IsolatedEpochsPreserveRetainedHttpHistory) {
  CheckScheduledResponses(LOOM_SERVICE_TEXT_SCHEDULE_ISOLATED);
}

TEST_F(SourceTextServiceTest, MatchedEpochsPreserveRetainedHttpHistory) {
  CheckScheduledResponses(LOOM_SERVICE_TEXT_SCHEDULE_MATCHED);
}

class PackedTextServiceTest
    : public SourceTextServiceTest,
      public ::testing::WithParamInterface<loom_service_text_packing_mode_t> {
 protected:
  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = SourceTextServiceTest::ServiceOptions();
    options.packing_mode = GetParam();
    return options;
  }
};

TEST_P(PackedTextServiceTest, RetainsHttpHistoryAcrossPackingPolicies) {
  CheckScheduledResponses(LOOM_SERVICE_TEXT_SCHEDULE_PACKED);
}

INSTANTIATE_TEST_SUITE_P(PackingPolicies, PackedTextServiceTest,
                         ::testing::Values(LOOM_SERVICE_TEXT_PACKING_MIXED,
                                           LOOM_SERVICE_TEXT_PACKING_SEPARATE));

TEST_F(SourceTextServiceTest, CancelledPreparationRetainsPartialOwnership) {
  const auto before = loom_runtime_pool_statistics(storage_owner_);
  auto options = ModelOptions();
  iree_notification_t notification;
  iree_notification_initialize(&notification);
  loom_serve_text_load_t* load = nullptr;
  IREE_ASSERT_OK(loom_serve_text_load_allocate(
      device_, storage_owner_, &options,
      [](void* payload) {
        iree_notification_post(static_cast<iree_notification_t*>(payload),
                               IREE_ALL_WAITERS);
      },
      &notification, host_allocator_, &load));
  bool complete = false;
  IREE_ASSERT_OK(loom_serve_text_load_advance(load, 0, &complete));
  ASSERT_FALSE(complete);
  iree_status_t status = iree_ok_status();
  while (!complete) {
    const auto ticket = iree_notification_prepare_wait(&notification);
    status = loom_serve_text_load_advance(
        load, LOOM_SERVE_TEXT_LOAD_FLAG_CANCEL, &complete);
    if (complete) {
      iree_notification_cancel_wait(&notification);
    } else {
      IREE_ASSERT_OK(status);
      iree_notification_commit_wait(&notification, ticket, IREE_DURATION_ZERO,
                                    IREE_TIME_INFINITE_FUTURE);
    }
  }
  IREE_EXPECT_STATUS_IS(IREE_STATUS_CANCELLED, status);
  auto* partial = loom_serve_text_load_take_model(load);
  ASSERT_NE(partial, nullptr);
  loom_serve_text_load_free(load);
  loom_serve_text_model_retire(partial, nullptr, nullptr);
  ASSERT_TRUE(loom_serve_text_model_is_retired(partial));
  IREE_ASSERT_OK(loom_serve_text_model_free_retired(partial));
  iree_notification_deinitialize(&notification);
  const auto after = loom_runtime_pool_statistics(storage_owner_);
  EXPECT_EQ(after.retained.reserved_bytes, before.retained.reserved_bytes);
  EXPECT_EQ(after.retained.committed_bytes, before.retained.committed_bytes);
}

TEST_F(SourceTextServiceTest, TokenizerFailureRetiresCompiledModel) {
  const auto before = loom_runtime_pool_statistics(storage_owner_);
  auto options = ModelOptions();
  options.tokenizer_path = IREE_SV("absent-tokenizer.json");
  loom_serve_text_model_t* model = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      loom_serve_text_model_allocate(device_, storage_owner_, &options,
                                     host_allocator_, &model));
  EXPECT_EQ(model, nullptr);
  const auto after = loom_runtime_pool_statistics(storage_owner_);
  EXPECT_EQ(after.retained.reserved_bytes, before.retained.reserved_bytes);
  EXPECT_EQ(after.retained.committed_bytes, before.retained.committed_bytes);

  // The failed tokenizer belongs to one load, not the application task pool or
  // another model's activation and execution timeline.
  auto* row = loom_serve_text_model_row(model_, 0);
  const int32_t token = Oracle::Id('a');
  IREE_ASSERT_OK(loom_serve_text_row_prefill(row, 1, &token));
  Oracle reference;
  reference.Consume("a");
  EXPECT_EQ(loom_serve_text_row_token(row), reference.Predict());
}

TEST_F(SourceTextServiceTest,
       HttpRetainsRewindsAndRejectsWithoutLosingHistory) {
  Start();
  const std::string base = "abxa";
  const std::string first_response =
      Read(Send(Request(Message("user", base), 2), "X-Loom-Session: root\r\n"));
  const std::string first = Content(first_response);
  ASSERT_EQ(first, Oracle::Complete(base, 2));
  EXPECT_NE(first_response.find("\"finish_reason\":\"length\""),
            std::string::npos);
  const std::string pinned =
      Read(Send("", "X-Loom-Session: root\r\n", "/v1/checkpoints/base"));
  ASSERT_EQ(pinned.find("HTTP/1.1 201"), 0u) << pinned;
  const std::string history =
      Message("user", base) + "," + Message("assistant", first);
  std::vector<int> clients;
  const std::vector<std::string> suffixes = {"a", "bx", "xaba"};
  for (size_t i = 0; i < suffixes.size(); ++i) {
    clients.push_back(
        Send(Request(history + "," + Message("user", suffixes[i])),
             "X-Loom-Session: fork" + std::to_string(i) +
                 "\r\nX-Loom-Checkpoint: base\r\n"));
  }
  for (size_t i = 0; i < clients.size(); ++i) {
    const std::string response = Read(clients[i]);
    EXPECT_EQ(Content(response),
              Oracle::Complete(base + first + "#" + suffixes[i], 16));
    EXPECT_NE(response.find("\"cached_tokens\":5"), std::string::npos)
        << response;
  }
  const std::string bad =
      Read(Send(Request(history + "," + Message("user", "?")),
                "X-Loom-Session: root\r\n"));
  EXPECT_EQ(bad.find("HTTP/1.1 400"), 0u) << bad;
  const std::string resumed_request =
      Request(history + "," + Message("user", "bax"));
  const std::string resumed =
      Read(Send(resumed_request, "X-Loom-Session: root\r\n"));
  EXPECT_EQ(Content(resumed), Oracle::Complete(base + first + "#bax", 16));
  EXPECT_NE(resumed.find("\"cached_tokens\":5"), std::string::npos) << resumed;
  const std::string replay = Read(Send(resumed_request));
  EXPECT_EQ(Content(replay), Content(resumed));
  const std::string rewind =
      Read(Send(Request(history + "," + Message("user", "xx")),
                "X-Loom-Session: root\r\nX-Loom-Checkpoint: base\r\n"));
  EXPECT_EQ(Content(rewind), Oracle::Complete(base + first + "#xx", 16));
  const std::string deleted =
      Read(Send("", "", "/v1/checkpoints/base", "DELETE"));
  EXPECT_EQ(deleted.find("HTTP/1.1 200"), 0u) << deleted;

  const std::string terminal_response = Read(
      Send(Request(Message("user", "abx")), "X-Loom-Session: terminal\r\n"));
  const std::string terminal = Content(terminal_response);
  EXPECT_EQ(terminal, Oracle::Complete("abx", 16));
  EXPECT_NE(terminal_response.find("\"finish_reason\":\"stop\""),
            std::string::npos);
  const std::string next =
      Request(Message("user", "abx") + "," + Message("assistant", terminal) +
              "," + Message("user", "ba"));
  const std::string continued =
      Read(Send(next, "X-Loom-Session: terminal\r\n"));
  EXPECT_EQ(Content(continued), Oracle::Complete("abx" + terminal + "#ba", 16));
  EXPECT_NE(continued.find("\"cached_tokens\":11"), std::string::npos)
      << continued;
  EXPECT_EQ(Content(Read(Send(next))), Content(continued));
}

TEST_F(SourceTextServiceTest,
       CancelledQueuedRequestReturnsClaimAndSessionName) {
  auto options = ServiceOptions();
  options.heartbeat_interval = iree_make_duration_ms(1);
  loom_serve_text_service_t* value = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                  host_allocator_, &value));
  auto destroy = [](loom_serve_text_service_t* service) {
    loom_serve_text_service_free(service, IREE_STATUS_OK);
  };
  std::unique_ptr<loom_serve_text_service_t, decltype(destroy)> service(
      value, destroy);
  auto interface = loom_serve_text_service_interface(value);
  Observe(interface);
  auto* notification = loom_serve_http_server_notification(server_);
  uint64_t cursor = 0;
  uint64_t reported_queued = UINT64_MAX;
  auto read_snapshots = [&] {
    const uint64_t head =
        loom_runtime_telemetry_stream_head(interface.telemetry.stream);
    while (cursor < head) {
      loom_runtime_telemetry_record_t record;
      ASSERT_EQ(loom_runtime_telemetry_stream_read(interface.telemetry.stream,
                                                   &cursor, &record),
                LOOM_RUNTIME_TELEMETRY_READ_RECORD);
      if (record.event == &LOOM_SERVICE_TELEMETRY_SNAPSHOT) {
        loom_service_telemetry_snapshot_record_t snapshot;
        std::memcpy(&snapshot, record.data.words, sizeof(snapshot));
        reported_queued = snapshot.queued;
      }
    }
  };
  struct loom_serve_test_text_lifecycle_claim_t {
    // Actual HTTP claim held through service admission or cancellation.
    loom_serve_http_claim_t* connection = nullptr;
    // Immutable request storage borrowed from that claim.
    const loom_serve_http_request_t* request = nullptr;
  } claims[3];
  for (size_t i = 0; i < IREE_ARRAYSIZE(claims); ++i) {
    const std::string name = i ? "tail" + std::to_string(i) : "reusable";
    const int client = Send(Request(Message("user", "abx")),
                            "X-Loom-Session: " + name + "\r\n");
    auto& claim = claims[i];
    IREE_ASSERT_OK(
        http_.TakeRequest(client, &claim.connection, &claim.request));
    const linger reset = {1, 0};
    ASSERT_EQ(setsockopt(client, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)),
              0);
    ASSERT_EQ(close(client), 0);
    iree_notification_await(
        notification,
        [](void* self) {
          return !loom_serve_http_claim_is_open(
              static_cast<loom_serve_http_claim_t*>(self));
        },
        claim.connection, iree_infinite_timeout());
  }
  // Failure can arrive after the router claims a request but before the model
  // accepts it. Admission queues all claims without starting preparation; the
  // owner returns every disconnected claim before borrowing any input.
  for (const auto& claim : claims) {
    interface.http.accept(interface.http.self, claim.connection, 0);
  }
  EXPECT_EQ(interface.snapshot(interface.runtime.self).queued_requests, 3u);
  EXPECT_FALSE(interface.runtime.vtable->is_pending(interface.runtime.self));
  bool progress = false;
  IREE_ASSERT_OK(
      interface.runtime.vtable->advance(interface.runtime.self, 0, &progress));
  // The first heartbeat precedes cancellation and includes every arrival.
  read_snapshots();
  EXPECT_EQ(reported_queued, 3u);
  EXPECT_TRUE(progress);
  EXPECT_EQ(interface.telemetry.counters->cancelled, 3u);
  EXPECT_EQ(interface.snapshot(interface.runtime.self).queued_requests, 0u);
  EXPECT_FALSE(interface.runtime.vtable->is_active(interface.runtime.self));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    read_snapshots();
    return reported_queued == 0 &&
           !interface.snapshot(interface.runtime.self).queued_requests;
  }));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      interface,
      [&] {
        return !interface.runtime.vtable->is_pending(interface.runtime.self);
      },
      LOOM_RUNTIME_SERVICE_FLAG_STOPPING));
  const auto cancelled = interface.snapshot(interface.runtime.self);
  EXPECT_EQ(cancelled.queued_requests, 0u);
  EXPECT_EQ(cancelled.oldest_queued_age, 0);
  EXPECT_EQ(cancelled.oldest_active_age, 0);
  EXPECT_FALSE(interface.runtime.vtable->is_pending(interface.runtime.self));
  EXPECT_FALSE(interface.runtime.vtable->is_active(interface.runtime.self));
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available, 256u);
  interface.runtime.vtable->set_observer(interface.runtime.self, {});
  const auto counters = *interface.telemetry.counters;
  EXPECT_EQ(counters.requests, 3u);
  EXPECT_EQ(counters.cancelled, 3u);
  EXPECT_EQ(counters.completed + counters.rejected + counters.failed, 0u);
  EXPECT_EQ(counters.input_tokens + counters.output_tokens + counters.batches,
            0u);
  service.reset();
  Start();
  EXPECT_EQ(Content(Read(Send(Request(Message("user", "abx")),
                              "X-Loom-Session: reusable\r\n"))),
            Oracle::Complete("abx", 16));
}

}  // namespace
