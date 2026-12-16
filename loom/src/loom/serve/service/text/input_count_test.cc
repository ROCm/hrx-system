// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/input_count.h"

#include <cstring>

#include "loom/serve/service/text/service_test_fixture.h"
#include "loom/service/telemetry/lifecycle.h"
#include "loom/service/telemetry/record.h"

namespace {

using loom_serve::testing::text::OwnerTurn;
using loom_serve::testing::text::SourceTextServiceTest;
using loom_serve::testing::text::StalledClient;

constexpr char kInputTokens[] = "/v1/chat/completions/input_tokens";

class InputCountTest : public SourceTextServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = SourceTextServiceTest::ModelOptions();
    options.row_count = 1;
    return options;
  }

  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(SourceTextServiceTest::SetUp());
    auto options = ServiceOptions();
    options.row_count = 1;
    options.pending_capacity = 2;
    options.diagnostic_sink =
        loom_service::testing::CollectDiagnostics(&diagnostics_);
    IREE_ASSERT_OK(loom_serve_text_service_allocate(
        model_, &options, nullptr, host_allocator_, &service_));
    interface_ = loom_serve_text_service_interface(service_);
    Observe(interface_);
  }

  void TearDown() override {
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

  std::string Count(const std::string& body, const std::string& headers = "") {
    const int client = Send(body, headers, kInputTokens);
    loom_serve_http_claim_t* connection = nullptr;
    Accept(client, interface_, &connection);
    AdvanceUntil(interface_, [&] { return Idle(); });
    return Read(client);
  }

  void ExpectCold() {
    const auto weights = loom_serve_text_model_parameter_activity(model_);
    EXPECT_EQ(weights.activations, 0u);
    EXPECT_EQ(weights.groups, 0u);
    EXPECT_EQ(weights.read_bytes, 0u);
    const auto pool = loom_serve_text_model_pool_usage(model_);
    EXPECT_EQ(pool.pending, 0u);
    EXPECT_EQ(pool.available, pool.capacity);
    EXPECT_EQ(interface_.telemetry.counters->input_tokens, 0u);
    EXPECT_EQ(interface_.telemetry.counters->output_tokens, 0u);
  }

  // Service owns claims until its CPU loans retire; model belongs to the
  // fixture.
  loom_serve_text_service_t* service_ = nullptr;
  // Borrowed production interface driven by serialized test-owner turns.
  loom_serve_service_t interface_ = {};
};

TEST_F(InputCountTest, FreshChatCountsWithoutActivatingOrReserving) {
  ExpectCold();
  ExpectInputTokens(Count(Request(Message("user", "abxa"))), 4);
  ExpectInputTokens(
      Count(Request(Message("system", "ab") + "," + Message("user", "xa") +
                    "," + Message("assistant", "bx") + "," +
                    Message("user", "ba"))),
      9);
  // Counting requires no output reservation: the whole context can be input.
  ExpectInputTokens(Count(Request(Message("user", std::string(96, 'a')), 16)),
                    96);
  ExpectCold();
  EXPECT_EQ(interface_.telemetry.counters->completed, 3u);
}

TEST_F(InputCountTest, SourceMediaRowsNeedNoProjectionOrComponent) {
  const auto request = Request(
      ImageMessage("a", "image/x-portable-arbitrarymap", kPam, "low", "b"));
  const auto response = Count(request);
  // The fixture's ordered_content emits one logical position per image.
  ExpectInputTokens(response, 3);
  ExpectCold();
  const auto multiple = Count(Request(
      ImageMessage("a", "image/x-portable-arbitrarymap", kPam, "low", "b") +
      "," +
      ImageMessage("x", "image/x-portable-arbitrarymap", kPam, "high", "")));
  ExpectInputTokens(multiple, 5);
  ExpectCold();
}

TEST_F(InputCountTest, CountsProjectedPositionsPastTheExecutionWindow) {
  const std::string text(768, 'a');
  const auto body = Request(
      ImageMessage(text, "image/x-portable-arbitrarymap", kPam, "low", "b"));
  ExpectInputTokens(Count(body), text.size() + 2);
  ExpectCold();
}

TEST_F(InputCountTest, ToolsAndOptionsUseTheSameSourcePolicy) {
  const auto tools = Count(
      R"({"model":"fixture-text","messages":[{"role":"user","content":"abxa"}],"tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{}}}}]})");
  // chat_begin emits one catalog marker per tool before the four input IDs.
  ExpectInputTokens(tools, 5);
  const auto options = Count(
      R"({"model":"fixture-text","messages":[{"role":"user","content":"abxa"}],"enable_thinking":false,"temperature":0,"top_p":1,"top_k":1,"seed":42})");
  ExpectInputTokens(options, 4);
  ExpectCold();
}

TEST_F(InputCountTest, CountingProgressesWithEveryExecutionRowOccupied) {
  StalledClient generation;
  ASSERT_NO_FATAL_FAILURE(
      generation.Send(server_, Request(Message("user", "abxa"), 4)));
  loom_serve_http_claim_t* connection = nullptr;
  ASSERT_NO_FATAL_FAILURE(AcceptLoopback(interface_, &connection));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
    const auto snapshot = interface_.snapshot(interface_.runtime.self);
    return snapshot.active_requests == 1 &&
           std::string(snapshot.phase) == "idle" &&
           !interface_.runtime.vtable->is_pending(interface_.runtime.self);
  }));
  const auto before = loom_serve_text_model_pool_usage(model_);
  const uint64_t outputs = interface_.telemetry.counters->output_tokens;
  const int client = Send(Request(Message("user", "bax")), "", kInputTokens);
  ASSERT_NO_FATAL_FAILURE(Accept(client, interface_, &connection));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
    return interface_.telemetry.counters->completed == 1;
  }));
  ExpectInputTokens(Read(client), 3);
  EXPECT_EQ(interface_.snapshot(interface_.runtime.self).active_requests, 1u);
  const auto after = loom_serve_text_model_pool_usage(model_);
  EXPECT_EQ(after.available, before.available);
  EXPECT_EQ(after.pending, before.pending);
  EXPECT_EQ(interface_.telemetry.counters->output_tokens, outputs);
  ASSERT_NO_FATAL_FAILURE(generation.Close());
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
}

TEST_F(InputCountTest, StopJoinsBorrowedHeadAndCancelsQueuedQueries) {
  const auto body = Request(Message("user", "abxa"));
  loom_serve_http_claim_t* connections[2] = {};
  const loom_serve_http_request_t* requests[2] = {};
  const int first = Send(body, "", kInputTokens);
  IREE_ASSERT_OK(http_.TakeRequest(first, &connections[0], &requests[0]));
  const int second = Send(body, "", kInputTokens);
  IREE_ASSERT_OK(http_.TakeRequest(second, &connections[1], &requests[1]));
  OwnerTurn::Run(loom_runtime_host_executor(host_), [&] {
    for (size_t i = 0; i < 2; ++i) {
      interface_.http.accept(interface_.http.self, connections[i], 0);
    }
    bool progress = false;
    EXPECT_FALSE(
        interface_.runtime.vtable->is_pending(interface_.runtime.self));
    IREE_ASSERT_OK(interface_.runtime.vtable->advance(interface_.runtime.self,
                                                      0, &progress));
    EXPECT_TRUE(progress);
    // The sole worker is still running this owner turn, so the first query
    // cannot have released its CPU loan. Stopping may cancel only the tail.
    const auto topics = Sample(interface_);
    EXPECT_FALSE(topics.count("text_work_wait"));
    EXPECT_EQ(topics.at("text_cpu_count_input").at("published"), 0u);
    IREE_ASSERT_OK(interface_.runtime.vtable->advance(
        interface_.runtime.self, LOOM_RUNTIME_SERVICE_FLAG_STOPPING,
        &progress));
    EXPECT_TRUE(progress);
    EXPECT_TRUE(interface_.runtime.vtable->is_pending(interface_.runtime.self));
    EXPECT_EQ(interface_.telemetry.counters->cancelled, 1u);
    EXPECT_EQ(interface_.snapshot(interface_.runtime.self).active_requests, 1u);
  });
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      interface_, [&] { return Idle(); }, LOOM_RUNTIME_SERVICE_FLAG_STOPPING));
  EXPECT_EQ(interface_.telemetry.counters->cancelled, 2u);
  EXPECT_EQ(interface_.telemetry.counters->completed, 0u);
  EXPECT_TRUE(Read(first, true).empty());
  EXPECT_TRUE(Read(second, true).empty());
  ExpectCold();
}

TEST_F(InputCountTest, FullQueueRejectsWithoutDisturbingAcceptedQueries) {
  const auto body = Request(Message("user", "abxa"));
  int clients[3];
  loom_serve_http_claim_t* connections[3] = {};
  const loom_serve_http_request_t* requests[3] = {};
  for (size_t i = 0; i < 3; ++i) {
    clients[i] = Send(body, "", kInputTokens);
    IREE_ASSERT_OK(
        http_.TakeRequest(clients[i], &connections[i], &requests[i]));
  }
  OwnerTurn::Run(loom_runtime_host_executor(host_), [&] {
    for (size_t i = 0; i < 3; ++i) {
      interface_.http.accept(interface_.http.self, connections[i], 0);
    }
    EXPECT_EQ(interface_.snapshot(interface_.runtime.self).queued_requests, 2u);
    EXPECT_EQ(interface_.snapshot(interface_.runtime.self).active_requests, 0u);
    EXPECT_FALSE(
        interface_.runtime.vtable->is_pending(interface_.runtime.self));
    bool progress = false;
    IREE_ASSERT_OK(interface_.runtime.vtable->advance(interface_.runtime.self,
                                                      0, &progress));
    EXPECT_TRUE(progress);
    EXPECT_EQ(interface_.snapshot(interface_.runtime.self).queued_requests, 1u);
    EXPECT_EQ(interface_.snapshot(interface_.runtime.self).active_requests, 1u);
    EXPECT_EQ(interface_.telemetry.counters->rejected, 1u);
  });
  EXPECT_EQ(Read(clients[2]).find("HTTP/1.1 503"), 0u);
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
  for (size_t i = 0; i < 2; ++i) {
    ExpectInputTokens(Read(clients[i]), 4);
  }
  ExpectInputTokens(Count(body), 4);
  ExpectCold();
  EXPECT_TRUE(diagnostics_.empty());
}

TEST_F(InputCountTest, DisconnectRetiresTheHeadBeforeReusingItsClaim) {
  const auto body = Request(Message("user", "abxa"));
  loom_serve_http_claim_t* connections[2] = {};
  const loom_serve_http_request_t* requests[2] = {};
  // Claims follow server readiness, not client send order. Claim each peer
  // before sending the next so closing first cancels the borrowed head.
  const int first = Send(body, "", kInputTokens);
  IREE_ASSERT_OK(http_.TakeRequest(first, &connections[0], &requests[0]));
  const int second = Send(Request(Message("user", "bax")), "", kInputTokens);
  IREE_ASSERT_OK(http_.TakeRequest(second, &connections[1], &requests[1]));
  OwnerTurn::Run(loom_runtime_host_executor(host_), [&] {
    for (size_t i = 0; i < 2; ++i) {
      interface_.http.accept(interface_.http.self, connections[i], 0);
    }
    bool progress = false;
    IREE_ASSERT_OK(interface_.runtime.vtable->advance(interface_.runtime.self,
                                                      0, &progress));
    EXPECT_TRUE(progress);
    EXPECT_TRUE(interface_.runtime.vtable->is_pending(interface_.runtime.self));
  });
  const linger reset = {1, 0};
  ASSERT_EQ(setsockopt(first, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)), 0);
  ASSERT_EQ(close(first), 0);
  ASSERT_TRUE(iree_notification_await(
      loom_serve_http_server_notification(server_),
      [](void* self) {
        return !loom_serve_http_claim_is_open(
            static_cast<loom_serve_http_claim_t*>(self));
      },
      connections[0], iree_infinite_timeout()));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
  ExpectInputTokens(Read(second), 3);
  EXPECT_EQ(interface_.telemetry.counters->cancelled, 1u);
  EXPECT_EQ(interface_.telemetry.counters->completed, 1u);
  ExpectInputTokens(Count(body), 4);
  ExpectCold();
}

TEST_F(InputCountTest, InvalidInputDoesNotPoisonTheModel) {
  for (
      const std::string& body :
      {Request(Message("user", "?")),
       Request(Message("user", std::string(192, 'a') + "?")),
       std::string(
           R"({"model":"fixture-text","enable_thinking":true,"messages":[{"role":"user","content":"a"}]})"),
       std::string(R"({"model":"fixture-text","messages":false})")}) {
    const auto response = Count(body);
    EXPECT_EQ(response.find("HTTP/1.1 400"), 0u) << response;
    EXPECT_EQ(response.find("\"input_tokens\""), std::string::npos);
  }
  for (const char* header :
       {"X-Loom-Session: private\r\n", "X-Loom-Checkpoint: pin\r\n"}) {
    EXPECT_EQ(Count(Request(Message("user", "a")), header).find("HTTP/1.1 400"),
              0u);
  }
  ExpectInputTokens(Count(Request(Message("user", "abxa"))), 4);
  ExpectCold();
}

// Completion consumes a task's returned status after release. Exercise that
// boundary with real transport claims and externally reported task failures.
class InputCountOutcomeTest : public SourceTextServiceTest {
 protected:
  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(SourceTextServiceTest::SetUp());
    IREE_ASSERT_OK(loom_service_telemetry_initialize(
        LOOM_SERVICE_HISTORY_DEFAULT, nullptr, 256, 0, host_allocator_,
        &lifecycle_.telemetry));
    IREE_ASSERT_OK(
        loom_serve_text_input_count_initialize(2, host_allocator_, &queries_));
    iree_string_builder_initialize(host_allocator_, &scratch_);
  }

  void TearDown() override {
    loom_serve_text_input_count_cancel(&queries_, false, true, &lifecycle_);
    loom_serve_text_input_count_deinitialize(&queries_);
    iree_string_builder_deinitialize(&scratch_);
    loom_serve_text_lifecycle_deinitialize(&lifecycle_);
    SourceTextServiceTest::TearDown();
  }

  void Enqueue(int* out_client) {
    *out_client = Send(Request(Message("user", "a")), "", kInputTokens);
    loom_serve_http_claim_t* claim = nullptr;
    const loom_serve_http_request_t* request = nullptr;
    IREE_ASSERT_OK(http_.TakeRequest(*out_client, &claim, &request));
    loom_serve_text_input_count_enqueue(
        &queries_, claim, loom_serve_text_lifecycle_begin(&lifecycle_),
        &lifecycle_);
  }

  // Real HTTP claims retained until their task outcomes are consumed.
  loom_serve_text_input_count_t queries_ = {};
  // Owner-only request accounting, independent of the unused model fixture.
  loom_serve_text_lifecycle_t lifecycle_ = {};
  // Response assembly backing retained through the test owner lifetime.
  iree_string_builder_t scratch_ = {};
};

TEST_F(InputCountOutcomeTest, DisconnectCannotHideFatalSourceFailure) {
  int client = -1;
  ASSERT_NO_FATAL_FAILURE(Enqueue(&client));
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
      queries_.requests[0].claim, iree_infinite_timeout()));
  iree_status_t status = loom_serve_text_input_count_complete(
      &queries_, false, iree_make_status(IREE_STATUS_INTERNAL, "source failed"),
      {}, &lifecycle_, &scratch_);
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_INTERNAL);
  iree_status_free(status);
  EXPECT_EQ(queries_.count, 0u);
  EXPECT_EQ(lifecycle_.telemetry.counters.failed, 1u);
  EXPECT_EQ(lifecycle_.telemetry.counters.cancelled, 0u);
}

TEST_F(InputCountOutcomeTest, StopCannotHideFatalSourceFailure) {
  int client = -1;
  ASSERT_NO_FATAL_FAILURE(Enqueue(&client));
  iree_status_t status = loom_serve_text_input_count_complete(
      &queries_, true, iree_make_status(IREE_STATUS_INTERNAL, "source failed"),
      {}, &lifecycle_, &scratch_);
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_INTERNAL);
  iree_status_free(status);
  const auto response = Read(client);
  EXPECT_EQ(response.find("HTTP/1.1 503 "), 0u);
  EXPECT_NE(response.find("INTERNAL"), std::string::npos);
  EXPECT_EQ(lifecycle_.telemetry.counters.failed, 1u);
  EXPECT_EQ(lifecycle_.telemetry.counters.cancelled, 0u);
}

TEST_F(InputCountOutcomeTest, ModelFailureAccountsBothBorrowedAndQueuedClaims) {
  lifecycle_.name = IREE_SV("fixture-text");
  lifecycle_.diagnostic_sink =
      loom_service::testing::CollectDiagnostics(&diagnostics_);
  int first = -1, second = -1;
  ASSERT_NO_FATAL_FAILURE(Enqueue(&first));
  ASSERT_NO_FATAL_FAILURE(Enqueue(&second));
  iree_status_t failure =
      iree_make_status(IREE_STATUS_UNAVAILABLE, "execution became unavailable");
  loom_serve_text_lifecycle_fail(&lifecycle_, failure);
  iree_status_free(failure);
  // Cleanup can report another error after the first failure has propagated
  // to its caller. Neither that status nor the caller owns the drain's cause.
  loom_serve_text_lifecycle_fail(&lifecycle_,
                                 iree_status_from_code(IREE_STATUS_CANCELLED));
  EXPECT_TRUE(
      loom_serve_text_input_count_cancel(&queries_, true, true, &lifecycle_));
  EXPECT_EQ(queries_.count, 1u);
  EXPECT_EQ(lifecycle_.telemetry.counters.failed, 1u);
  // The borrowed worker rejected this input before seeing the shared failure.
  // The rejection must survive without contaminating the model or its peers.
  loom_serve_text_preparation_t preparation = {
      .result =
          {
              .work = LOOM_SERVICE_WORK_DECLINED,
              .status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                         "private late rejection"),
          },
  };
  const auto rejection = iree::Status::ToString(preparation.result.status);
  IREE_ASSERT_OK(loom_serve_text_input_count_complete(
      &queries_, true, iree_ok_status(), preparation, &lifecycle_, &scratch_));
  ASSERT_EQ(diagnostics_.size(), 2u);
  EXPECT_EQ(diagnostics_[0].request, 2u);
  EXPECT_EQ(diagnostics_[0].work_status,
            iree::Status::ToString(lifecycle_.failure));
  EXPECT_EQ(diagnostics_[0].work_status.find(rejection), std::string::npos);
  EXPECT_EQ(diagnostics_[1].request, 1u);
  EXPECT_EQ(diagnostics_[1].work, LOOM_SERVICE_WORK_FAILED);
  EXPECT_NE(diagnostics_[1].work_status.find("execution became unavailable"),
            std::string::npos);
  EXPECT_NE(diagnostics_[1].work_status.find(rejection), std::string::npos);
  for (int client : {first, second}) {
    const auto response = Read(client);
    EXPECT_EQ(response.find("HTTP/1.1 503 "), 0u);
    EXPECT_NE(response.find("UNAVAILABLE"), std::string::npos);
    EXPECT_EQ(response.find("private late rejection"), std::string::npos);
  }
  EXPECT_EQ(lifecycle_.telemetry.counters.failed, 2u);
  EXPECT_EQ(lifecycle_.telemetry.counters.cancelled, 0u);
  EXPECT_EQ(lifecycle_.telemetry.counters.input_tokens, 0u);
  uint64_t cursor = 0;
  size_t outcomes = 0;
  const auto head =
      loom_runtime_telemetry_stream_head(lifecycle_.telemetry.stream);
  while (cursor < head) {
    loom_runtime_telemetry_record_t record;
    ASSERT_EQ(loom_runtime_telemetry_stream_read(lifecycle_.telemetry.stream,
                                                 &cursor, &record),
              LOOM_RUNTIME_TELEMETRY_READ_RECORD);
    if (record.event != &LOOM_SERVICE_TELEMETRY_REQUEST_END) {
      continue;
    }
    ++outcomes;
    loom_service_telemetry_end_record_t end;
    std::memcpy(&end, record.data.words, sizeof(end));
    EXPECT_EQ(end.outcome, LOOM_SERVICE_TELEMETRY_FAILED);
    EXPECT_EQ(end.diagnostic.code, IREE_STATUS_UNAVAILABLE);
    EXPECT_FALSE(end.diagnostic.truncated);
    EXPECT_EQ(std::string(end.diagnostic.message, end.diagnostic.length),
              "UNAVAILABLE");
  }
  EXPECT_EQ(outcomes, 2u);
}

TEST_F(InputCountOutcomeTest, ValidationFailuresRemainRequestLocal) {
  for (const auto code :
       {IREE_STATUS_INVALID_ARGUMENT, IREE_STATUS_OUT_OF_RANGE,
        IREE_STATUS_UNIMPLEMENTED, IREE_STATUS_RESOURCE_EXHAUSTED}) {
    int client = -1;
    ASSERT_NO_FATAL_FAILURE(Enqueue(&client));
    IREE_ASSERT_OK(loom_serve_text_input_count_complete(
        &queries_, false, iree_ok_status(),
        {.result = {LOOM_SERVICE_WORK_DECLINED, iree_make_status(code)}},
        &lifecycle_, &scratch_));
    const auto response = Read(client);
    EXPECT_EQ(response.find(code == IREE_STATUS_UNIMPLEMENTED ? "HTTP/1.1 501"
                            : code == IREE_STATUS_RESOURCE_EXHAUSTED
                                ? "HTTP/1.1 503"
                                : "HTTP/1.1 400"),
              0u)
        << response;
  }
  EXPECT_EQ(lifecycle_.telemetry.counters.rejected, 4u);
  EXPECT_EQ(lifecycle_.telemetry.counters.failed, 0u);
  EXPECT_EQ(lifecycle_.telemetry.counters.cancelled, 0u);
}

TEST_F(InputCountOutcomeTest, ResponseEncodingFailureRemainsRequestLocal) {
  int failed = -1;
  ASSERT_NO_FATAL_FAILURE(Enqueue(&failed));
  iree_string_builder_deinitialize(&scratch_);
  char constrained_response[1];
  iree_string_builder_initialize_with_storage(
      constrained_response, sizeof(constrained_response), &scratch_);
  IREE_ASSERT_OK(loom_serve_text_input_count_complete(
      &queries_, false, iree_ok_status(), {}, &lifecycle_, &scratch_));
  EXPECT_TRUE(Read(failed, /*allow_empty=*/true).empty());
  EXPECT_EQ(lifecycle_.telemetry.counters.failed, 1u);

  iree_string_builder_deinitialize(&scratch_);
  iree_string_builder_initialize(host_allocator_, &scratch_);
  int subsequent = -1;
  ASSERT_NO_FATAL_FAILURE(Enqueue(&subsequent));
  queries_.input_tokens = 3;
  IREE_ASSERT_OK(loom_serve_text_input_count_complete(
      &queries_, false, iree_ok_status(), {}, &lifecycle_, &scratch_));
  ExpectInputTokens(Read(subsequent), 3);
  EXPECT_EQ(lifecycle_.telemetry.counters.failed, 1u);
  EXPECT_EQ(lifecycle_.telemetry.counters.completed, 1u);
}

}  // namespace
