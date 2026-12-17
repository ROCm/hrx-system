// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <atomic>

#include "iree/async/util/proactor_pool.h"
#include "iree/base/internal/base64.h"
#include "iree/tokenizer/model.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/telemetry/stream.h"
#include "loom/serve/dashboard/files.h"
#include "loom/serve/server/http/response.h"
#include "loom/serve/server/router_test_fixture.h"
#include "loom/serve/service/reasoning.h"
#include "loom/serve/transport/http/multipart.h"
#include "loom/service/telemetry/record.h"
#include "loom/util/digest.h"

namespace {

std::string CopySequence(const iree_byte_sequence_t* sequence) {
  const iree_host_size_t length =
      (iree_host_size_t)iree_byte_sequence_length(sequence);
  std::string value(length, '\0');
  IREE_CHECK_OK(iree_byte_sequence_read(
      sequence, 0, iree_make_byte_span(value.data(), length)));
  return value;
}

using loom_serve::testing::HttpRouterTest;
using loom_serve::testing::loom_serve_test_model_service_t;
using loom_serve::testing::ObservationClient;

// Test tokenizer dependency that holds real tokenization CPU work at its model
// boundary. The router and HTTP ownership under test remain unmodified.
struct BlockingTokenizerGate {
  // Serializes entry publication and the explicit dependency release.
  std::mutex mutex;
  // Wakes the test owner and blocked tokenizer dependencies.
  std::condition_variable condition;
  // Number of independent tokenizer states inside their model call.
  size_t entered_count = 0;
  // True after every blocked model call may return.
  bool released = false;

  void EnterAndWait() {
    std::unique_lock<std::mutex> lock(mutex);
    ++entered_count;
    condition.notify_all();
    condition.wait(lock, [this] { return released; });
  }
  void AwaitEntered(size_t count) {
    std::unique_lock<std::mutex> lock(mutex);
    condition.wait(lock, [this, count] { return entered_count >= count; });
  }
  void Release() {
    std::lock_guard<std::mutex> lock(mutex);
    released = true;
    condition.notify_all();
  }
};

struct BlockingTokenizerModel {
  // Tokenizer model interface transferred into the production tokenizer.
  iree_tokenizer_model_t base;
  // Allocator owning this test dependency.
  iree_allocator_t host_allocator;
  // Borrowed synchronization owner outliving the tokenizer.
  BlockingTokenizerGate* gate;
};

struct BlockingTokenizerState {
  // Per-request tokenizer state initialized in caller-owned storage.
  iree_tokenizer_model_state_t base;
  // Borrowed synchronization owner outliving this state.
  BlockingTokenizerGate* gate;
  // Whether this state has published its one dependency wait.
  bool entered;
};

void BlockingTokenizerDestroy(iree_tokenizer_model_t* base_model) {
  auto* model = reinterpret_cast<BlockingTokenizerModel*>(base_model);
  iree_allocator_free(model->host_allocator, model);
}

void BlockingTokenizerInitialize(const iree_tokenizer_model_t* base_model,
                                 void* storage,
                                 iree_allocator_t workspace_allocator,
                                 iree_tokenizer_model_state_t** out_state) {
  const auto* model =
      reinterpret_cast<const BlockingTokenizerModel*>(base_model);
  auto* state = static_cast<BlockingTokenizerState*>(storage);
  *state = {};
  state->base.model = base_model;
  state->gate = model->gate;
  *out_state = &state->base;
}

void BlockingTokenizerReset(iree_tokenizer_model_state_t* base_state) {
  auto* state = reinterpret_cast<BlockingTokenizerState*>(base_state);
  state->entered = false;
}

void BlockingTokenizerDeinitialize(iree_tokenizer_model_state_t* base_state) {}

iree_status_t BlockingTokenizerEncode(iree_tokenizer_model_state_t* base_state,
                                      iree_const_byte_span_t transform_buffer,
                                      iree_tokenizer_segment_list_t segments,
                                      iree_tokenizer_token_output_t output,
                                      iree_host_size_t* out_segments_consumed,
                                      iree_host_size_t* out_token_count) {
  auto* state = reinterpret_cast<BlockingTokenizerState*>(base_state);
  *out_segments_consumed = 0;
  *out_token_count = 0;
  if (!segments.count || !output.capacity) {
    return iree_ok_status();
  }
  if (!state->entered) {
    state->entered = true;
    state->gate->EnterAndWait();
  }
  output.token_ids[0] = 0;
  if (output.token_offsets) {
    output.token_offsets[0] = {segments.values[0].start,
                               segments.values[0].end};
  }
  *out_segments_consumed = 1;
  *out_token_count = 1;
  return iree_ok_status();
}

iree_status_t BlockingTokenizerFinalize(
    iree_tokenizer_model_state_t* base_state,
    iree_tokenizer_token_output_t output, iree_host_size_t* out_token_count) {
  *out_token_count = 0;
  return iree_ok_status();
}

bool BlockingTokenizerHasPending(
    const iree_tokenizer_model_state_t* base_state) {
  return false;
}

iree_host_size_t BlockingTokenizerReclaim(
    iree_tokenizer_model_state_t* base_state) {
  return 0;
}

iree_status_t BlockingTokenizerGetTokenString(
    const iree_tokenizer_model_t* base_model,
    iree_tokenizer_token_id_t token_id, iree_string_view_t* out_string) {
  if (token_id != 0) {
    *out_string = iree_string_view_empty();
    return iree_status_from_code(IREE_STATUS_NOT_FOUND);
  }
  *out_string = IREE_SV("a");
  return iree_ok_status();
}

const iree_tokenizer_model_vtable_t kBlockingTokenizerVtable = {
    .destroy = BlockingTokenizerDestroy,
    .state_initialize = BlockingTokenizerInitialize,
    .state_reset = BlockingTokenizerReset,
    .state_deinitialize = BlockingTokenizerDeinitialize,
    .state_encode = BlockingTokenizerEncode,
    .state_finalize = BlockingTokenizerFinalize,
    .state_has_pending = BlockingTokenizerHasPending,
    .state_reclaim = BlockingTokenizerReclaim,
    .get_token_string = BlockingTokenizerGetTokenString,
};

iree_status_t CreateBlockingTokenizer(BlockingTokenizerGate* gate,
                                      iree_tokenizer_t** out_tokenizer) {
  const iree_allocator_t host_allocator = iree_allocator_system();
  BlockingTokenizerModel* model = nullptr;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, sizeof(*model),
                                             reinterpret_cast<void**>(&model)));
  model->host_allocator = host_allocator;
  model->gate = gate;
  iree_tokenizer_model_initialize(&model->base, &kBlockingTokenizerVtable,
                                  sizeof(BlockingTokenizerState),
                                  IREE_SV("blocking-test"));
  iree_tokenizer_builder_t builder;
  iree_tokenizer_builder_initialize(host_allocator, &builder);
  iree_tokenizer_builder_set_model(&builder, &model->base);
  iree_status_t status = iree_tokenizer_builder_build(&builder, out_tokenizer);
  iree_tokenizer_builder_deinitialize(&builder);
  return status;
}

TEST_P(HttpRouterTest, MultipartSelectorFollowsFileAndRetainsFieldsWhileHeld) {
  const std::string body =
      "--upload\r\nContent-Disposition: form-data; name=file; "
      "filename=recording.wav\r\nContent-Type: audio/wav\r\n\r\n" +
      std::string("a\0b", 3) +
      "\r\n--upload\r\nContent-Disposition: form-data; name=model\r\n\r\n"
      "held\r\n--upload--\r\n";
  const int client = Send("POST", "/v1/test", body, "",
                          "multipart/form-data; boundary=upload");
  held_.WaitSubmitted();
  EXPECT_EQ(Read(Send("GET", "/healthz")).find("HTTP/1.1 200"), 0u);
  {
    std::lock_guard<std::mutex> lock(held_.mutex);
    EXPECT_EQ(held_.pending.size(), 1u);
    if (!held_.pending.empty()) {
      const auto parts = loom_serve_http_multipart_parts(
          held_.pending.front().second->multipart);
      EXPECT_EQ(parts.count, 2u);
      if (parts.count == 2) {
        EXPECT_EQ(
            std::string(parts.values[0].name.data, parts.values[0].name.size),
            "file");
        EXPECT_EQ(std::string(parts.values[0].filename.data,
                              parts.values[0].filename.size),
                  "recording.wav");
        EXPECT_EQ(CopySequence(parts.values[0].contents),
                  std::string("a\0b", 3));
        EXPECT_EQ(CopySequence(parts.values[1].contents), "held");
      }
    }
  }
  held_.Release();
  const std::string response = Read(client);
  EXPECT_EQ(response.find("HTTP/1.1 200"), 0u);
  EXPECT_NE(response.find("held:/v1/test:" + body), std::string::npos);
}

TEST_P(HttpRouterTest, MultipartSelectorIsTextRatherThanJsonEscapedContent) {
  const std::string body =
      "--x\r\nContent-Disposition: form-data; name=\"mo\\del\"\r\n\r\n"
      "quoted\"\\name\r\n--x--";
  const auto response = Read(
      Send("POST", "/v1/test", body, "", "multipart/form-data; boundary=x"));
  EXPECT_EQ(response.find("HTTP/1.1 200"), 0u);
  EXPECT_NE(response.find("quoted\"\\name:/v1/test:" + body),
            std::string::npos);
}

TEST_P(HttpRouterTest, MultipartRejectsMissingDuplicateOrFileModelSelectors) {
  const std::vector<std::string> bodies = {
      "--x--",
      "--x\r\nContent-Disposition: form-data; name=other\r\n\r\na\r\n--x--",
      "--x\r\nContent-Disposition: form-data; name=model\r\n\r\n\r\n--x--",
      "--x\r\nContent-Disposition: form-data; name=model; filename=\"\""
      "\r\n\r\na\r\n--x--",
      "--x\r\nContent-Disposition: form-data; name=model\r\n\r\na"
      "\r\n--x\r\nContent-Disposition: form-data; name=model\r\n\r\na\r\n--x--",
  };
  for (const auto& body : bodies) {
    SCOPED_TRACE(body);
    EXPECT_EQ(Read(Send("POST", "/v1/test", body, "",
                        "multipart/form-data; boundary=x"))
                  .find("HTTP/1.1 400"),
              0u);
  }
}

TEST_P(HttpRouterTest,
       LiveReadersResumeAndYieldToPeersWhenTheirRingOverwrites) {
  ObservationClient slow;
  ASSERT_NO_FATAL_FAILURE(slow.Open(server_));
  const auto initial = slow.Frame();
  const auto cursor = ObservationClient::Cursor(initial);
  EXPECT_NE(initial.find("Content-Type: text/event-stream\r\n"),
            std::string::npos);
  slow.WaitCredit(true);
  // An independent diagnostic publisher, not an inference completion, must
  // wake an otherwise idle owner. This error has one explicit diagnostic sink.
  loom_serve_http_server_record_error(server_, IREE_SV("stream probe"),
                                      IREE_STATUS_UNAVAILABLE);
  slow.WaitCredit(false);
  const auto* stream = loom_serve_http_server_diagnostics(server_);
  for (size_t i = 0; i < loom_runtime_telemetry_stream_capacity(stream) + 8;
       ++i) {
    loom_serve_http_server_record_error(server_, IREE_SV("stream probe"),
                                        IREE_STATUS_UNAVAILABLE);
  }
  EXPECT_EQ(
      Read(Send("POST", "/v1/test", R"({"model":"a"})")).find("HTTP/1.1 200"),
      0u);
  ObservationClient resumed;
  ASSERT_NO_FATAL_FAILURE(
      resumed.Open(server_, "Last-Event-ID: " + cursor + "\r\n"));
  EXPECT_NE(resumed.Frame().find("\"event\":\"gap\""), std::string::npos);
  EXPECT_NE(slow.Frame().find("stream probe"), std::string::npos);
  EXPECT_NE(slow.Frame().find("\"event\":\"gap\""), std::string::npos);
  const auto malformed = RouteError(
      "400 Bad Request",
      StatusMessage("malformed telemetry cursor", "400 Bad Request"));
  EXPECT_EQ(Read(Send("GET", "/logz", "", "X-Loom-Cursor: bad\r\n")),
            malformed);
  EXPECT_EQ(Read(Send("GET", "/logz/stream", "", "Last-Event-ID: bad\r\n")),
            malformed);
  EXPECT_EQ(
      Read(Send(
          "GET", "/logz/stream", "",
          "Last-Event-ID: " + cursor + "\r\nX-Loom-Cursor: different\r\n")),
      RouteError("400 Bad Request", "conflicting telemetry resume cursors"));
  EXPECT_EQ(Read(Send("GET", "/logz/stream", "", "X-Loom-Model: a\r\n"))
                .find("HTTP/1.1 501"),
            0u);
  // Shutdown cancels both claimed streams without waiting for their credit.
  loom_serve_http_server_request_stop(server_);
  owner_.join();
  slow.Join();
  resumed.Join();
}

TEST_P(HttpRouterTest, IdleObserverDoesNotProduceCompletionDrivenEmptyFrames) {
  ObservationClient observer;
  ASSERT_NO_FATAL_FAILURE(observer.Open(server_));
  const auto first = observer.Frame();
  observer.WaitCredit(true);
  EXPECT_EQ(Read(Send("GET", "/healthz")).find("HTTP/1.1 200"), 0u);
  ObservationClient resumed;
  ASSERT_NO_FATAL_FAILURE(resumed.Open(
      server_, "X-Loom-Cursor: " + ObservationClient::Cursor(first) + "\r\n"));
  EXPECT_EQ(ObservationClient::Cursor(resumed.Frame()),
            ObservationClient::Cursor(first));
  resumed.WaitCredit(true);
  observer.WaitCredit(true);
  // No additional publication is needed to release either reader.
  loom_serve_http_server_request_stop(server_);
  owner_.join();
  observer.Join();
  resumed.Join();
}

TEST_P(HttpRouterTest, FinishedErrorResponseRetainsTransportUntilSent) {
  ObservationClient client;
  ASSERT_NO_FATAL_FAILURE(client.Open(server_, "Last-Event-ID: bad\r\n"));
  ASSERT_NO_FATAL_FAILURE(client.WaitCredit(false));
  // A subsequent owner turn has finished the rejected request. Its response
  // still belongs to the transport because the client has not consumed it.
  EXPECT_EQ(Read(Send("GET", "/healthz")).find("HTTP/1.1 200"), 0u);
  EXPECT_TRUE(loom_serve_http_server_has_pending_responses(server_));
  loom_serve_http_server_request_stop(server_);
  EXPECT_EQ(client.Response().find("HTTP/1.1 400"), 0u);
  owner_.join();
  EXPECT_FALSE(loom_serve_http_server_has_pending_responses(server_));
}

class HttpRouterRejectionTest : public HttpRouterTest {
 protected:
  void SetUp() override {
    connection_capacity_ = 1;
    holding_capacity_ = 0;
    a_.accept = [](void*, loom_serve_http_claim_t* claim,
                   loom_runtime_service_flags_t) {
      const iree_status_t status =
          iree_status_from_code(IREE_STATUS_FAILED_PRECONDITION);
      char storage[128];
      iree_string_builder_t scratch;
      iree_string_builder_initialize_with_storage(storage, sizeof(storage),
                                                  &scratch);
      IREE_EXPECT_OK(loom_serve_http_response_reject(
          claim, LOOM_SERVE_HTTP_STATUS_CONFLICT, iree_status_message(status),
          &scratch));
      iree_string_builder_deinitialize(&scratch);
      iree_status_free(status);
    };
    HttpRouterTest::SetUp();
  }
};

TEST_P(HttpRouterRejectionTest, CodeOnlyRejectionReleasesTheOnlySlot) {
  EXPECT_EQ(Read(Send("POST", "/v1/test", R"({"model":"a"})")),
            RouteError("409 Conflict", "409 Conflict"));
  EXPECT_EQ(Read(Send("GET", "/healthz")).find("HTTP/1.1 200"), 0u);
}

INSTANTIATE_TEST_SUITE_P(Workers, HttpRouterRejectionTest,
                         ::testing::Values(1));

TEST_P(HttpRouterTest, MetricsCopyHeldAndQueuedOwnershipWithEscapedLabels) {
  const int held = Send("POST", "/v1/test", R"({"model":"held"})");
  held_.WaitSubmitted();
  const int queued = Send("POST", "/v1/test", R"({"model":"held"})");
  held_.WaitAccepted(2);
  const auto metrics = Read(Send("GET", "/metrics"));
  EXPECT_EQ(
      metrics,
      "HTTP/1.1 200 OK\r\n"
      "Content-Type: text/plain; version=0.0.4; charset=utf-8\r\n"
      "Content-Length: 6590\r\n"
      "Connection: close\r\n\r\n"
      R"(# HELP loom_serve_model_queued_requests Requests outside the active invocation or cohort.
# TYPE loom_serve_model_queued_requests gauge
loom_serve_model_queued_requests{model="a",kind="embedding"} 0
loom_serve_model_queued_requests{model="b",kind="embedding"} 0
loom_serve_model_queued_requests{model="held",kind="embedding"} 1
loom_serve_model_queued_requests{model="other",kind="embedding"} 0
loom_serve_model_queued_requests{model="quoted\"\\name",kind="embedding"} 0
# HELP loom_serve_model_active_requests Requests owned by the active invocation or cohort, not hardware utilization.
# TYPE loom_serve_model_active_requests gauge
loom_serve_model_active_requests{model="a",kind="embedding"} 0
loom_serve_model_active_requests{model="b",kind="embedding"} 0
loom_serve_model_active_requests{model="held",kind="embedding"} 1
loom_serve_model_active_requests{model="other",kind="embedding"} 0
loom_serve_model_active_requests{model="quoted\"\\name",kind="embedding"} 0
# HELP loom_serve_model_phase Current scheduler ownership phase.
# TYPE loom_serve_model_phase gauge
loom_serve_model_phase{model="a",kind="embedding",phase="idle"} 1
loom_serve_model_phase{model="b",kind="embedding",phase="idle"} 1
loom_serve_model_phase{model="held",kind="embedding",phase="held"} 1
loom_serve_model_phase{model="other",kind="embedding",phase="idle"} 1
loom_serve_model_phase{model="quoted\"\\name",kind="embedding",phase="idle"} 1
# HELP loom_serve_model_oldest_queued_age_seconds Time since the oldest queued request was accepted, or zero if empty.
# TYPE loom_serve_model_oldest_queued_age_seconds gauge
loom_serve_model_oldest_queued_age_seconds{model="a",kind="embedding"} 0
loom_serve_model_oldest_queued_age_seconds{model="b",kind="embedding"} 0
loom_serve_model_oldest_queued_age_seconds{model="held",kind="embedding"} 12.5
loom_serve_model_oldest_queued_age_seconds{model="other",kind="embedding"} 0
loom_serve_model_oldest_queued_age_seconds{model="quoted\"\\name",kind="embedding"} 0
# HELP loom_serve_model_oldest_active_age_seconds Time since the oldest active request was accepted, including prior queue residence, or zero if empty.
# TYPE loom_serve_model_oldest_active_age_seconds gauge
loom_serve_model_oldest_active_age_seconds{model="a",kind="embedding"} 0
loom_serve_model_oldest_active_age_seconds{model="b",kind="embedding"} 0
loom_serve_model_oldest_active_age_seconds{model="held",kind="embedding"} 2.25
loom_serve_model_oldest_active_age_seconds{model="other",kind="embedding"} 0
loom_serve_model_oldest_active_age_seconds{model="quoted\"\\name",kind="embedding"} 0
# HELP loom_serve_model_held_requests Requests held outside model admission.
# TYPE loom_serve_model_held_requests gauge
# HELP loom_serve_model_admission_open Whether new requests may enter the model.
# TYPE loom_serve_model_admission_open gauge
loom_serve_model_held_requests{model="a",kind="embedding"} 0
loom_serve_model_admission_open{model="a",kind="embedding"} 1
loom_serve_model_held_requests{model="b",kind="embedding"} 0
loom_serve_model_admission_open{model="b",kind="embedding"} 1
loom_serve_model_held_requests{model="held",kind="embedding"} 0
loom_serve_model_admission_open{model="held",kind="embedding"} 1
loom_serve_model_held_requests{model="other",kind="embedding"} 0
loom_serve_model_admission_open{model="other",kind="embedding"} 1
loom_serve_model_held_requests{model="quoted\"\\name",kind="embedding"} 0
loom_serve_model_admission_open{model="quoted\"\\name",kind="embedding"} 1
# HELP loom_serve_model_parameter_pins Accepted-consumer and explicit-retention pins, excluding persistent policy.
# TYPE loom_serve_model_parameter_pins gauge
# HELP loom_serve_model_parameter_admission_waiting Whether new work is waiting for parameter admission.
# TYPE loom_serve_model_parameter_admission_waiting gauge
# HELP loom_serve_model_parameter_admission_waits_total Distinct parameter admission waits, not repeated polls or request count.
# TYPE loom_serve_model_parameter_admission_waits_total counter
# HELP loom_serve_model_parameter_admission_wait_seconds_total Time waiting for parameter admission, including cancelled and open waits.
# TYPE loom_serve_model_parameter_admission_wait_seconds_total counter
# HELP loom_serve_model_parameter_admission_wait_age_seconds Current parameter admission wait age, or zero when not waiting.
# TYPE loom_serve_model_parameter_admission_wait_age_seconds gauge
# HELP loom_serve_server_counters_available Every model publishes work counters.
# TYPE loom_serve_server_counters_available gauge
loom_serve_server_counters_available 0
# HELP loom_serve_model_requests_total Requests reaching a model protocol, including rejections.
# TYPE loom_serve_model_requests_total counter
# HELP loom_serve_model_completed_total Successful responses copied into the HTTP carrier.
# TYPE loom_serve_model_completed_total counter
# HELP loom_serve_model_rejected_total Protocol, source validation or capacity rejections.
# TYPE loom_serve_model_rejected_total counter
# HELP loom_serve_model_cancelled_total Requests abandoned by peers or orderly shutdown.
# TYPE loom_serve_model_cancelled_total counter
# HELP loom_serve_model_failed_total Requests terminated by transport or execution failures.
# TYPE loom_serve_model_failed_total counter
# HELP loom_serve_model_input_tokens_total Tokens in completed model work, including abandoned work.
# TYPE loom_serve_model_input_tokens_total counter
# HELP loom_serve_model_output_tokens_total Selected model output tokens, including EOS.
# TYPE loom_serve_model_output_tokens_total counter
# HELP loom_serve_model_batches_total Completed model invocations or cohorts, not HTTP requests.
# TYPE loom_serve_model_batches_total counter
# HELP loom_serve_server_latency_available Every model publishes request latency distributions.
# TYPE loom_serve_server_latency_available gauge
loom_serve_server_latency_available 0
# HELP loom_serve_model_request_duration_seconds Model protocol receipt through terminal owner retirement, not peer receipt.
# TYPE loom_serve_model_request_duration_seconds histogram
# HELP loom_serve_model_first_output_seconds Model protocol receipt through first meaningful output accepted by the carrier, not peer receipt.
# TYPE loom_serve_model_first_output_seconds histogram
# HELP loom_serve_model_observation Source-defined current ownership; unit identifies the value scale.
# TYPE loom_serve_model_observation gauge
# HELP loom_serve_model_observation_total Source-defined cumulative work within this incarnation; unit identifies the value scale.
# TYPE loom_serve_model_observation_total counter
)");
  const auto log = Read(Send("GET", "/logz"));
  EXPECT_NE(log.find("\"counters_available\":false"), std::string::npos);
  EXPECT_EQ(log.find("\"event\":\"counters\""), std::string::npos);
  // Scraping changes no model ownership and does not wait on the held work.
  EXPECT_NE(
      Read(Send("GET", "/v1/status"))
          .find(R"("phase":"held","queued_requests":1,"active_requests":1)"),
      std::string::npos);
  held_.Release();
  EXPECT_NE(Read(held).find("held:/v1/test:"), std::string::npos);
  held_.WaitSubmitted();
  held_.Release();
  EXPECT_NE(Read(queued).find("held:/v1/test:"), std::string::npos);
  const auto idle = Read(Send("GET", "/metrics"));
  EXPECT_NE(idle.find("loom_serve_model_active_requests{model=\"held\","
                      "kind=\"embedding\"} 0\n"),
            std::string::npos);
  EXPECT_NE(idle.find("loom_serve_model_queued_requests{model=\"held\","
                      "kind=\"embedding\"} 0\n"),
            std::string::npos);
  EXPECT_NE(idle.find("loom_serve_model_phase{model=\"held\","
                      "kind=\"embedding\",phase=\"idle\"} 1\n"),
            std::string::npos);
  EXPECT_EQ(idle.find("phase=\"held\""), std::string::npos);
  EXPECT_NE(
      idle.find("loom_serve_model_oldest_active_age_seconds{model=\"held\","
                "kind=\"embedding\"} 0\n"),
      std::string::npos);
  EXPECT_NE(idle.find("loom_serve_model_oldest_queued_age_seconds{model=\"b\","
                      "kind=\"embedding\"} 0\n"),
            std::string::npos);
}

TEST_P(HttpRouterTest, DashboardAssetsUseTheExistingCarrierAndRelativePaths) {
  for (const auto& [path, location] : {
           std::pair{"/", "dashboard/telemetry"},
           std::pair{"/dashboard?", "dashboard/telemetry?"},
           std::pair{"/dashboard/?window=30", "telemetry?window=30"},
           std::pair{"/dashboard/index.html", "telemetry"},
           std::pair{"/dashboard/chat.html?private&filter=a%2Fb&a=1&a=2",
                     "conversation?private&filter=a%2Fb&a=1&a=2"},
       }) {
    SCOPED_TRACE(path);
    const auto response = Read(Send("GET", path));
    EXPECT_EQ(response.find("HTTP/1.1 302"), 0u);
    EXPECT_NE(response.find(std::string("\r\nLocation: ") + location + "\r\n"),
              std::string::npos);
    EXPECT_NE(response.find("\r\nCache-Control: no-store\r\n"),
              std::string::npos);
    EXPECT_EQ(response.find("\r\n\r\n") + 4, response.size());
  }
  const auto* files = loom_serve_dashboard_files_create();
  for (size_t i = 0; i < loom_serve_dashboard_files_size(); ++i) {
    const auto& file = files[i];
    const auto name = iree_make_cstring_view(file.name);
    const bool shell = iree_string_view_equal(name, IREE_SV("index.html"));
    const std::string path =
        std::string("/dashboard/") + (shell ? "telemetry" : file.name);
    SCOPED_TRACE(path);
    const auto response = Read(Send("GET", path));
    EXPECT_EQ(response.find("HTTP/1.1 200"), 0u);
    const char* type = iree_string_view_ends_with(name, IREE_SV(".js"))
                           ? "text/javascript"
                           : "text/html";
    EXPECT_NE(response.find(std::string("Content-Type: ") + type),
              std::string::npos);
    EXPECT_NE(response.find("Content-Security-Policy: default-src 'none';"),
              std::string::npos);
    EXPECT_NE(response.find("Content-Encoding: gzip\r\n"), std::string::npos);
    EXPECT_NE(response.find("Vary: Accept-Encoding\r\n"), std::string::npos);
    const auto header = response.find("Content-Length: ");
    ASSERT_NE(header, std::string::npos);
    const auto separator = response.find("\r\n\r\n");
    ASSERT_NE(separator, std::string::npos);
    const auto body = separator + 4;
    EXPECT_EQ(std::stoul(response.substr(header + 16)), response.size() - body);
    EXPECT_EQ(response.substr(body), std::string(file.data, file.size));
    EXPECT_EQ(response.substr(body, 3), std::string("\x1f\x8b\x08", 3));

    // Encode the first 16 bytes of the wire hash as unpadded base64url.
    loom_sha256_t digest;
    loom_sha256_compute(iree_make_const_byte_span(file.data, file.size),
                        &digest);
    char encoded[24];
    iree_host_size_t length = 0;
    IREE_ASSERT_OK(iree_base64_encode(
        iree_make_const_byte_span(digest.bytes, 16),
        iree_make_mutable_string_view(encoded, sizeof(encoded)), &length));
    std::string tag(encoded, length);
    tag.erase(tag.find('='));
    std::replace(tag.begin(), tag.end(), '+', '-');
    std::replace(tag.begin(), tag.end(), '/', '_');
    EXPECT_LT(response.find("\r\nETag: \"" + tag + "\"\r\n"), body);

    if (shell) {
      const auto page = Read(Send("GET", "/dashboard/conversation?private"));
      EXPECT_EQ(page.find("HTTP/1.1 200"), 0u);
      const auto end = page.find("\r\n\r\n");
      ASSERT_NE(end, std::string::npos);
      EXPECT_EQ(page.substr(end + 4), response.substr(body));
    }
  }
  EXPECT_EQ(Read(Send("GET", "/dashboard/../app.js")).find("HTTP/1.1 404"), 0u);
  EXPECT_EQ(Read(Send("GET", "/healthz")).find("HTTP/1.1 200"), 0u);
}

TEST_P(HttpRouterTest, DashboardValidatesTheSelectedGzipRepresentation) {
  const auto first = Read(Send("GET", "/dashboard/telemetry"));
  const auto header = first.find("\r\nETag: ");
  ASSERT_NE(header, std::string::npos);
  const auto start = header + 8;
  const auto tag = first.substr(start, first.find("\r\n", start) - start);
  ASSERT_EQ(tag.size(), 24u);
  ASSERT_EQ(tag.front(), '"');
  ASSERT_EQ(tag.back(), '"');
  auto conditional = [&](const std::string& value, const char* path,
                         const char* encoding = "gzip") {
    return Read(Send("GET", path, "",
                     std::string("Accept-Encoding: ") + encoding +
                         "\r\nIf-None-Match: " + value + "\r\n"));
  };
  for (const auto& match :
       {tag, "W/" + tag, "\"old,tag\", W/" + tag, std::string("*")}) {
    const auto cached = conditional(match, "/dashboard/conversation");
    EXPECT_EQ(cached.find("HTTP/1.1 304"), 0u);
    EXPECT_NE(cached.find("\r\nETag: " + tag + "\r\n"), std::string::npos);
    EXPECT_NE(cached.find("\r\nVary: Accept-Encoding\r\n"), std::string::npos);
    EXPECT_NE(cached.find("\r\nCache-Control: no-cache\r\n"),
              std::string::npos);
    EXPECT_EQ(cached.find("\r\n\r\n") + 4, cached.size());
  }
  EXPECT_EQ(conditional(tag, "/dashboard/app.js").find("HTTP/1.1 200"), 0u);
  EXPECT_EQ(conditional(tag + " invalid", "/dashboard/telemetry")
                .find("HTTP/1.1 200"),
            0u);
  EXPECT_EQ(conditional(tag, "/dashboard/telemetry", "gzip;q=0, *;q=1")
                .find("HTTP/1.1 406"),
            0u);
}

TEST_P(HttpRouterTest, ConversationConfinesExecutableToolContent) {
  const auto policy = [&](const char* path) {
    const auto response = Read(Send("GET", path));
    EXPECT_EQ(response.find("HTTP/1.1 200"), 0u);
    const std::string field = "\r\nContent-Security-Policy: ";
    const auto index = response.find(field);
    if (index == std::string::npos) {
      return std::string();
    }
    const auto first = index + field.size();
    return response.substr(first, response.find("\r\n", first) - first);
  };
  const auto chat = policy("/dashboard/conversation");
  EXPECT_NE(chat.find("style-src 'sha256-"), std::string::npos);
  EXPECT_NE(chat.find("script-src 'self' 'sha256-"), std::string::npos);
  const auto telemetry = policy("/dashboard/telemetry");
  EXPECT_NE(telemetry.find("script-src 'self' 'sha256-"), std::string::npos);
  EXPECT_EQ(telemetry.find("'unsafe-"), std::string::npos);
  EXPECT_EQ(telemetry.find("frame-src"), std::string::npos);
  EXPECT_NE(chat.find("connect-src 'self';"), std::string::npos);
  EXPECT_NE(chat.find("frame-src 'self';"), std::string::npos);
  EXPECT_EQ(chat.find("'unsafe-"), std::string::npos);
  const auto mcp = policy("/dashboard/mcp-worker.js");
  EXPECT_NE(mcp.find("connect-src https: http:"), std::string::npos);
  EXPECT_NE(mcp.find("script-src 'self';"), std::string::npos);
  EXPECT_EQ(mcp.find("'unsafe-"), std::string::npos);
  const auto code = policy("/dashboard/code.html");
  EXPECT_EQ(code.find("sandbox"), std::string::npos);
  EXPECT_NE(code.find("worker-src data:;"), std::string::npos);
  EXPECT_NE(code.find("frame-ancestors 'self';"), std::string::npos);
  EXPECT_NE(code.find("default-src 'none';"), std::string::npos);
  EXPECT_EQ(code.find("connect-src"), std::string::npos);
  const auto preview = policy("/dashboard/preview.html");
  EXPECT_NE(preview.find("script-src 'unsafe-inline';"), std::string::npos);
  EXPECT_NE(preview.find("default-src 'none';"), std::string::npos);
  EXPECT_EQ(preview.find("connect-src"), std::string::npos);
}

TEST_P(HttpRouterTest, DashboardNegotiatesItsCompressedRepresentation) {
  for (const auto& [value, accepted] : {
           std::pair{"gzip", true},
           std::pair{"br, gzip, deflate", true},
           std::pair{"GZip ; Q=0.001", true},
           std::pair{"gzip;q=1.000", true},
           std::pair{"gzip;q=1.", true},
           std::pair{"x-gzip", true},
           std::pair{"*", true},
           std::pair{"*;q=0.5", true},
           std::pair{"gzip;q=0.1, *;q=0", true},
           std::pair{"*;q=0, gzip;q=0.1", true},
           std::pair{"identity;q=1, gzip;q=0.1", true},
           std::pair{", gzip, ,", true},
           std::pair{"", false},
           std::pair{"identity", false},
           std::pair{"br, deflate", false},
           std::pair{"not-gzip", false},
           std::pair{"gzip;q=0", false},
           std::pair{"gzip;q=0.", false},
           std::pair{"gzip;q=0.000", false},
           std::pair{"gzip;q=0, *;q=1", false},
           std::pair{"*;q=1, gzip;q=0", false},
           std::pair{"*;q=0", false},
           std::pair{"gzip, gzip;q=0", false},
           std::pair{"gzip;q=0, gzip", false},
           std::pair{"gzip;q=", false},
           std::pair{"gzip;q=1.001", false},
           std::pair{"gzip;q=0.0001", false},
           std::pair{"gzip;q=2", false},
           std::pair{"gzip;q=-1", false},
           std::pair{"gzip;q=nan", false},
           std::pair{"gzip;q=0x1", false},
           std::pair{"gzip;q=1;other=1", false},
           std::pair{"gzip;other=1", false},
       }) {
    SCOPED_TRACE(value);
    const auto response =
        Read(Send("GET", "/dashboard/telemetry", "",
                  std::string("aCcEpT-eNcOdInG: ") + value + "\r\n"));
    EXPECT_EQ(response.find(accepted ? "HTTP/1.1 200" : "HTTP/1.1 406"), 0u);
    EXPECT_NE(response.find("Vary: Accept-Encoding\r\n"), std::string::npos);
    EXPECT_EQ(response.find("Content-Encoding: gzip\r\n") != std::string::npos,
              accepted);
  }
}

TEST_P(HttpRouterTest, InvalidLiveAcknowledgementOnlyClosesItsPeer) {
  ObservationClient observer;
  ASSERT_NO_FATAL_FAILURE(observer.OpenLive(server_));
  ASSERT_NO_FATAL_FAILURE(observer.ReadUpgrade());
  EXPECT_NE(observer.WebSocketFrame().find("\"sequence\":\"1\""),
            std::string::npos);
  observer.WriteFrame(1, "2");
  observer.Join();
  EXPECT_EQ(Read(Send("GET", "/healthz")).find("HTTP/1.1 200"), 0u);
}

// The only deadline in this fixture is the live sampler. Interpose before
// the pool starts polling so all other I/O, including the arm handoff, uses
// the platform proactor throughout the test.
class HttpRouterLiveFailureTest : public HttpRouterTest {
 protected:
  struct Submissions : iree_async_proactor_vtable_t {
    // Native methods remain valid through pool teardown.
    const iree_async_proactor_vtable_t* native = nullptr;
    // The test owner arms a single refusal after both upgrades complete.
    mutable std::atomic<bool> refuse_deadline{false};

    static iree_status_t Submit(iree_async_proactor_t* proactor,
                                iree_async_operation_list_t operations,
                                iree_host_size_t* out_retry_batch_size) {
      const auto* self = static_cast<const Submissions*>(proactor->vtable);
      if (operations.count == 1 &&
          operations.values[0]->type == IREE_ASYNC_OPERATION_TYPE_TIMER &&
          self->refuse_deadline.exchange(false)) {
        return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
      }
      return self->native->submit(proactor, operations, out_retry_batch_size);
    }
  };

  void SetUp() override {
    pool_options_.runner.user_data = &submissions_;
    pool_options_.runner.create =
        [](void* user_data, iree_async_proactor_t* proactor, uint32_t node_id,
           const iree_thread_affinity_set_t* processor_set,
           iree_allocator_t allocator, void** out_runner) {
          auto* submissions = static_cast<Submissions*>(user_data);
          submissions->native = proactor->vtable;
          static_cast<iree_async_proactor_vtable_t&>(*submissions) =
              *proactor->vtable;
          submissions->submit = Submissions::Submit;
          proactor->vtable = submissions;
          const auto runner = iree_async_proactor_pool_options_default().runner;
          return runner.create(runner.user_data, proactor, node_id,
                               processor_set, allocator, out_runner);
        };
    HttpRouterTest::SetUp();
  }

  // The pool and its only proactor retire before this fixture is destroyed.
  Submissions submissions_;
};

TEST_P(HttpRouterLiveFailureTest, RefusedDeadlineOnlyStopsLiveObservation) {
  ObservationClient first, second;
  for (auto* reader : {&first, &second}) {
    ASSERT_NO_FATAL_FAILURE(reader->OpenLive(server_));
    ASSERT_NO_FATAL_FAILURE(reader->ReadUpgrade());
    EXPECT_NE(reader->WebSocketFrame().find("\"sequence\":\"1\""),
              std::string::npos);
  }
  // Leave both pages unacknowledged and an unrelated model loan in flight.
  const int held = Send("POST", "/v1/test", R"({"model":"held"})");
  held_.WaitSubmitted();
  submissions_.refuse_deadline.store(true);
  first.Join();
  second.Join();
  EXPECT_FALSE(submissions_.refuse_deadline.load());
  held_.Release();
  ASSERT_NE(Read(held).find("held:/v1/test:"), std::string::npos);
  EXPECT_NE(
      Read(Send("POST", "/v1/test", R"({"model":"a"})")).find("a:/v1/test:"),
      std::string::npos);

  ObservationClient later;
  ASSERT_NO_FATAL_FAILURE(later.OpenLive(server_));
  ASSERT_EQ(later.ReadBytes(12), "HTTP/1.1 503");
  later.Join();
  ObservationClient denied;
  ASSERT_NO_FATAL_FAILURE(
      denied.OpenLive(server_, "Origin: http://untrusted.example\r\n"));
  ASSERT_EQ(denied.ReadBytes(12), "HTTP/1.1 403");
  denied.Join();

  const auto log = Read(Send("GET", "/logz"));
  const auto failure = log.find("live observation timer stopped");
  ASSERT_NE(failure, std::string::npos);
  EXPECT_EQ(log.find("live observation timer stopped", failure + 1),
            std::string::npos);
}

INSTANTIATE_TEST_SUITE_P(Workers, HttpRouterLiveFailureTest,
                         ::testing::Values(1, 4));

class HttpRouterLiveChurnTest : public HttpRouterTest {
 protected:
  void SetUp() override {
    request_quota_ = 1;
    HttpRouterTest::SetUp();
  }

  void CheckRetirementPreservesPeerCreditAndReadmission(int round_count) {
    for (int round = 0; round < round_count; ++round) {
      SCOPED_TRACE(round);
      ObservationClient first, middle, last;
      for (auto* observer : {&first, &middle, &last}) {
        ASSERT_NO_FATAL_FAILURE(observer->OpenLive(server_));
        ASSERT_NO_FATAL_FAILURE(observer->ReadUpgrade());
        EXPECT_NE(observer->WebSocketFrame().find("\"sequence\":\"1\""),
                  std::string::npos);
      }
      // All readers hold application credit. Retiring a middle record must not
      // change the last reader's sequence, ACK, or independently owned socket.
      middle.WriteFrame(1, "2");
      middle.Join();
      first.WriteFrame(8, "");
      EXPECT_EQ(first.WebSocketFrame(8), "");
      first.Join();
      last.WriteFrame(9, "still here");
      EXPECT_EQ(last.WebSocketFrame(10), "still here");
      last.WriteFrame(1, "1");
      const auto second = last.WebSocketFrame();
      EXPECT_NE(second.find("\"sequence\":\"2\""), std::string::npos);

      ObservationClient replacement;
      ASSERT_NO_FATAL_FAILURE(replacement.OpenLive(server_));
      ASSERT_NO_FATAL_FAILURE(replacement.ReadUpgrade());
      const auto initial = replacement.WebSocketFrame();
      EXPECT_NE(initial.find("\"sequence\":\"1\""), std::string::npos);
      last.Ack(second);
      replacement.Ack(initial);
      EXPECT_NE(last.WebSocketFrame().find("\"sequence\":\"3\""),
                std::string::npos);
      EXPECT_NE(replacement.WebSocketFrame().find("\"sequence\":\"2\""),
                std::string::npos);
      for (auto* observer : {&last, &replacement}) {
        observer->WriteFrame(8, "");
        EXPECT_EQ(observer->WebSocketFrame(8), "");
        observer->Join();
      }
      EXPECT_NE(Read(Send("GET", "/v1/status")).find("\"observers\":0"),
                std::string::npos);
    }
  }
};

TEST_P(HttpRouterLiveChurnTest, RetirementPreservesPeerCreditAndReadmission) {
  ASSERT_NO_FATAL_FAILURE(CheckRetirementPreservesPeerCreditAndReadmission(1));
}

INSTANTIATE_TEST_SUITE_P(Workers, HttpRouterLiveChurnTest,
                         ::testing::Values(4));

class HttpRouterLiveChurnStressTest : public HttpRouterLiveChurnTest {
 protected:
  // Repeated reader retirement exercises intrusive-list reuse beyond the
  // bounded lifecycle established by the presubmit case.
  static constexpr int kRoundCount = 32;
};

TEST_P(HttpRouterLiveChurnStressTest,
       RepeatedRetirementPreservesPeerCreditAndReadmission) {
  ASSERT_NO_FATAL_FAILURE(
      CheckRetirementPreservesPeerCreditAndReadmission(kRoundCount));
}

INSTANTIATE_TEST_SUITE_P(Workers, HttpRouterLiveChurnStressTest,
                         ::testing::Values(1, 4));

TEST_P(HttpRouterTest, LiveActivitySamplesOwnersWithoutAMetricsScrape) {
  const int held = Send("POST", "/v1/test", R"({"model":"held"})");
  held_.WaitSubmitted();
  ObservationClient observer;
  ASSERT_NO_FATAL_FAILURE(observer.OpenLive(server_));
  ASSERT_NO_FATAL_FAILURE(observer.ReadUpgrade());
  observer.Ack(observer.WebSocketFrame());
  bool found_held = false;
  for (size_t i = 0; i < 5; ++i) {
    const auto page = observer.WebSocketFrame();
    if (page.find("\"name\":\"held\"") != std::string::npos) {
      EXPECT_NE(page.find("\"phase\":\"held\""), std::string::npos);
      EXPECT_NE(page.find("\"device\":null"), std::string::npos);
      EXPECT_NE(page.find("\"queued\":0,\"active\":1"), std::string::npos);
      EXPECT_NE(
          page.find("\"name\":\"oldest_active_age\",\"unit\":\"nanoseconds\","
                    "\"kind\":\"gauge\",\"value\":\"2250000000\""),
          std::string::npos);
      found_held = true;
    }
    observer.Ack(page);
  }
  EXPECT_TRUE(found_held);
  held_.Release();
  EXPECT_EQ(Read(held).find("HTTP/1.1 200"), 0u);
}

TEST_P(HttpRouterTest, SameOriginBrowserLiveNeedsNoConfiguration) {
  ObservationClient observer;
  ASSERT_NO_FATAL_FAILURE(observer.OpenLive(
      server_, "Origin: http://localhost\r\nSec-Fetch-Site: same-origin\r\n"));
  ASSERT_NO_FATAL_FAILURE(observer.ReadUpgrade());
  const auto first = observer.WebSocketFrame();
  EXPECT_NE(first.find("\"type\":\"server\""), std::string::npos);
  observer.Ack(first);
  EXPECT_NE(observer.WebSocketFrame().find("\"type\":\"models\""),
            std::string::npos);
  observer.WriteFrame(8, "");
  EXPECT_EQ(observer.WebSocketFrame(8), "");
  observer.Join();
}

TEST_P(HttpRouterTest, CrossOriginBrowserLiveRequiresExplicitAdmission) {
  EXPECT_EQ(
      Read(Send("GET", "/v1/observe", "",
                "Connection: Upgrade\r\nUpgrade: websocket\r\n"
                "Sec-WebSocket-Version: 13\r\n"
                "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                "Sec-WebSocket-Protocol: loom.observe.v1\r\n"
                "Origin: http://untrusted.example\r\n")),
      RouteError("403 Forbidden",
                 StatusMessage("browser Origin is not an allowed server origin",
                               "403 Forbidden")));
  EXPECT_EQ(Read(Send("GET", "/healthz")).find("HTTP/1.1 200"), 0u);
}

TEST_P(HttpRouterTest, IncompleteUpgradeReturnsAnOrdinaryHttpError) {
  EXPECT_EQ(Read(Send("GET", "/v1/observe")),
            RouteError("400 Bad Request",
                       StatusMessage(
                           "WebSocket requires Upgrade and Connection tokens",
                           "400 Bad Request")));
}

class HttpRouterLiveOriginTest : public HttpRouterTest {
 protected:
  void SetUp() override {
    allowed_origins_ = {1, &origin_};
    HttpRouterTest::SetUp();
  }
  // Deliberately authorized external UI, independent of the server's origin.
  const iree_string_view_t origin_ = IREE_SV("https://serve.example");
};

TEST_P(HttpRouterLiveOriginTest, AdditionalBrowserOriginUsesHttpConfiguration) {
  ObservationClient observer;
  ASSERT_NO_FATAL_FAILURE(
      observer.OpenLive(server_, "Origin: https://serve.example\r\n"));
  ASSERT_NO_FATAL_FAILURE(observer.ReadUpgrade());
  const auto first = observer.WebSocketFrame();
  EXPECT_NE(first.find("\"type\":\"server\""), std::string::npos);
  observer.Ack(first);
  EXPECT_NE(observer.WebSocketFrame().find("\"type\":\"models\""),
            std::string::npos);
  // Closing does not need to acknowledge an application page.
  observer.WriteFrame(8, "");
  EXPECT_EQ(observer.WebSocketFrame(8), "");
  observer.Join();
  EXPECT_EQ(Read(Send("GET", "/healthz")).find("HTTP/1.1 200"), 0u);
}

INSTANTIATE_TEST_SUITE_P(Workers, HttpRouterLiveOriginTest,
                         ::testing::Values(4));

TEST_P(HttpRouterTest, IndependentRequestsNeverWaitForHeldCompletion) {
  const int held = Send("POST", "/v1/test", R"({"model":"other"})");
  other_.WaitSubmitted();
  // One held completion does not serialize independently admitted services.
  EXPECT_NE(
      Read(Send("POST", "/v1/test", R"({"model":"b"})")).find("b:/v1/test:"),
      std::string::npos);
  EXPECT_NE(Read(Send("POST", "/v1/test", R"({"model":"quoted\"\\name"})"))
                .find(std::string(escaped_.name) + ":/v1/test:"),
            std::string::npos);
  const auto state = Read(Send("GET", "/v1/status"));
  char storage[IREE_ASYNC_ADDRESS_MAX_FORMAT_LENGTH];
  iree_string_view_t address;
  IREE_EXPECT_OK(
      iree_async_address_format(loom_serve_http_listener_address(listener_),
                                sizeof(storage), storage, &address));
  const std::string expected =
      "\"worker_count\":" + std::to_string(GetParam()) +
      R"(,"model_capacity":5,"connection_capacity":64,"request_limits":{"header_byte_capacity":16384,"body_byte_capacity":8388608,"header_capacity":64,"multipart_header_byte_capacity":65536,"multipart_part_capacity":1024},"held_request_capacity":2,"held_requests":0,"observer_capacity":63,"observers":0,"resources":{"listeners":[{"address":")" +
      std::string(address.data, address.size) +
      R"(","waiting_for_capacity":false}],"devices":[],"pools":[]}})";
  EXPECT_NE(state.find(expected), std::string::npos) << state;
  EXPECT_NE(
      state.find(R"("phase":"held","queued_requests":0,"active_requests":1)"),
      std::string::npos);
  other_.Release();
  EXPECT_NE(Read(held).find("other:/v1/test:"), std::string::npos);
}

TEST_P(HttpRouterTest, RawUtilitiesProgressWhileTheSelectedModelIsHeld) {
  const int held = Send("POST", "/v1/test", R"({"model":"held"})");
  held_.WaitSubmitted();
  std::vector<int> clients;
  for (int i = 0; i < 12; ++i) {
    const char* name = i % 2 ? "b" : "held";
    clients.push_back(
        Send("POST", "/tokenize",
             std::string("{\"model\":\"") + name + "\",\"content\":\"aab\"}"));
  }
  EXPECT_NE(Read(Send("GET", "/healthz")).find("\"status\":\"ready\""),
            std::string::npos);
  EXPECT_NE(Read(Send("GET", "/readyz")).find(R"({"status":"ready"})"),
            std::string::npos);
  const auto snapshot = Read(Send("GET", "/v1/status"));
  EXPECT_NE(
      snapshot.find(
          R"("loom":{"kind":"embedding","endpoint":"/v1/test","tokenize":true,"counters":null,"status":{"phase":"held","queued_requests":0,"active_requests":1,"oldest_queued_age_seconds":0.000000000,"oldest_active_age_seconds":2.250000000,"admission":"open","held_requests":0,"tokenizer_requests":)"),
      std::string::npos);
  for (int i = 0; i < 12; ++i) {
    const auto response = Read(clients[i]);
    EXPECT_EQ(response.find("HTTP/1.1 200"), 0u);
    EXPECT_NE(response.find(i % 2 ? R"({"tokens":[1,1,0]})"
                                  : R"({"tokens":[0,0,1]})"),
              std::string::npos);
  }
  const auto decoded =
      Read(Send("POST", "/detokenize", R"({"model":"held","tokens":[1,0,0]})"));
  // No utility reached the model dependency or required its device frontier.
  EXPECT_EQ(decoded.find("HTTP/1.1 200"), 0u);
  EXPECT_NE(decoded.find(R"({"content":"baa"})"), std::string::npos);
  held_.Release();
  EXPECT_NE(Read(held).find("held:/v1/test:"), std::string::npos);
}

TEST_P(HttpRouterTest, UtilityRejectionsAndResetPeersPreserveTheOwner) {
  EXPECT_EQ(
      Read(Send("POST", "/tokenize", R"({"model":"other","content":"a"})"))
          .find("HTTP/1.1 404"),
      0u);
  // This deployment has an encoder but no decoder. Its CPU failure belongs
  // to this request and must leave every model and later utility usable.
  const auto failed =
      Read(Send("POST", "/detokenize", R"({"model":"b","tokens":[0]})"));
  EXPECT_EQ(failed.find("HTTP/1.1 500"), 0u);
  EXPECT_NE(failed.find(R"("message":"tokenization failed")"),
            std::string::npos)
      << failed;
  const auto pieces =
      Read(Send("POST", "/tokenize",
                R"({"model":"a","content":"a","with_pieces":true})"));
  EXPECT_EQ(pieces,
            RouteError("400 Bad Request",
                       StatusMessage("raw token pieces are not supported",
                                     "tokenization failed")));
  const auto missing =
      Read(Send("POST", "/detokenize", R"({"model":"a","tokens":[2]})"));
  EXPECT_EQ(missing,
            RouteError("400 Bad Request",
                       StatusMessage("token ID 2 is not in the vocabulary",
                                     "tokenization failed")));
  for (int i = 0; i < 8; ++i) {
    const int client = Send("POST", "/tokenize",
                            "{\"model\":\"a\",\"content\":\"" +
                                std::string(64 * 1024, 'a') + "\"}");
    const linger reset = {1, 0};
    EXPECT_EQ(setsockopt(client, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)),
              0);
    EXPECT_EQ(close(client), 0);
  }
  EXPECT_NE(Read(Send("POST", "/tokenize", R"({"model":"a","content":"ab"})"))
                .find(R"({"tokens":[0,1]})"),
            std::string::npos);
  EXPECT_NE(
      Read(Send("POST", "/v1/test", R"({"model":"b"})")).find("b:/v1/test:"),
      std::string::npos);
}

class HttpRouterTokenizationOwnershipTest : public HttpRouterTest {
 protected:
  iree_status_t CreatePrimaryTokenizer(
      iree_tokenizer_t** out_tokenizer) override {
    return CreateBlockingTokenizer(&gate_, out_tokenizer);
  }
  void SetUp() override {
    connection_capacity_ = 2;
    holding_capacity_ = 0;
    HttpRouterTest::SetUp();
  }
  void TearDown() override {
    gate_.Release();
    HttpRouterTest::TearDown();
  }

  // Explicit model dependency retaining the real CPU task during peer loss.
  BlockingTokenizerGate gate_;
};

TEST_P(HttpRouterTokenizationOwnershipTest,
       DeadResponseRetiresWhileCpuInputRemainsLive) {
  const std::string body = R"({"model":"a","content":"ab"})";
  const int abandoned = Send("POST", "/tokenize", body);
  const int reader = Send("POST", "/tokenize", body);
  ASSERT_EQ(shutdown(reader, SHUT_WR), 0);
  gate_.AwaitEntered(2);

  const linger reset = {1, 0};
  ASSERT_EQ(setsockopt(abandoned, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)),
            0);
  ASSERT_EQ(close(abandoned), 0);

  // Both CPU jobs remain inside their real tokenizer dependency. With both
  // connection slots occupied, this response proves that the dead receipt and
  // its parser retired independently of the first job's retained input.
  EXPECT_NE(Read(Send("GET", "/healthz")).find(R"({"status":"ready"})"),
            std::string::npos);

  gate_.Release();
  EXPECT_EQ(Read(reader),
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            "Content-Length: 14\r\n"
            "Connection: close\r\n\r\n{\"tokens\":[0]}");

  for (;;) {
    const std::string status = Read(Send("GET", "/v1/status"));
    const size_t row = status.find(R"("id":"a")");
    const size_t next_row = status.find(R"("id":"b")", row);
    const size_t retired = status.find(R"("tokenizer_requests":0)", row);
    if (retired != std::string::npos &&
        (next_row == std::string::npos || retired < next_row)) {
      break;
    }
  }
}

TEST_P(HttpRouterTest, RawUtilitiesCarryLongContextRequests) {
  const size_t count = 1024 * 1024 + 1;
  const std::string text(count, 'a');
  std::string ids = "0";
  for (size_t i = 1; i < count; ++i) {
    ids += ",0";
  }
  const auto encoded = Read(Send(
      "POST", "/tokenize", "{\"model\":\"a\",\"content\":\"" + text + "\"}"));
  ASSERT_EQ(encoded.find("HTTP/1.1 200"), 0u);
  const size_t encoded_body = encoded.find("\r\n\r\n");
  ASSERT_NE(encoded_body, std::string::npos);
  EXPECT_EQ(encoded.substr(encoded_body + 4), "{\"tokens\":[" + ids + "]}");
  const auto decoded = Read(Send("POST", "/detokenize",
                                 "{\"model\":\"a\",\"tokens\":[" + ids + "]}"));
  ASSERT_EQ(decoded.find("HTTP/1.1 200"), 0u);
  const size_t decoded_body = decoded.find("\r\n\r\n");
  ASSERT_NE(decoded_body, std::string::npos);
  EXPECT_EQ(decoded.substr(decoded_body + 4), "{\"content\":\"" + text + "\"}");
}

TEST_P(HttpRouterTest, DiscoveryAndIndependentBorrowedRequests) {
  EXPECT_NE(Read(Send("GET", "/healthz")).find(R"({"status":"ready"})"),
            std::string::npos);
  const auto models = Read(Send("GET", "/v1/models"));
  EXPECT_NE(models.find(R"({"object":"model","id":"a","created":)"),
            std::string::npos);
  EXPECT_NE(models.find(R"({"object":"model","id":"other","created":)"),
            std::string::npos);
  EXPECT_NE(
      models.find(
          R"("owned_by":"local","loom":{"kind":"embedding","endpoint":"/v1/test","tokenize":true}})"),
      std::string::npos);
  EXPECT_NE(
      models.find(
          R"("owned_by":"local","loom":{"kind":"embedding","endpoint":"/v1/test","tokenize":false}})"),
      std::string::npos);
  EXPECT_EQ(models.find("\"status\":"), std::string::npos);
  EXPECT_EQ(models.find("\"reasoning\":"), std::string::npos);
  const std::string body_a = R"({"model":"\u0061","messages":["first"]})";
  const std::string body_b = R"({"model":"b","messages":["second"]})";
  const int a = Send("POST", "/v1/chat/completions", body_a);
  const int b = Send("POST", "/v1/chat/completions", body_b);
  EXPECT_NE(Read(b).find("b:/v1/chat/completions:" + body_b),
            std::string::npos);
  EXPECT_NE(Read(a).find("a:/v1/chat/completions:" + body_a),
            std::string::npos);
  EXPECT_NE(
      Read(Send("POST", "/v1/checkpoints/same", "", "X-Loom-Model: b\r\n"))
          .find("b:/v1/checkpoints/same:"),
      std::string::npos);
  EXPECT_NE(
      Read(Send("DELETE", "/v1/checkpoints/same", "", "X-Loom-Model: a\r\n"))
          .find("a:/v1/checkpoints/same:"),
      std::string::npos);
}

class HttpRouterReasoningTest : public HttpRouterTest {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(loom_serve_reasoning_initialize(1, 45, 0, &a_.reasoning));
    IREE_ASSERT_OK(loom_serve_reasoning_initialize(0, 0, 0, &b_.reasoning));
    IREE_ASSERT_OK(
        loom_serve_reasoning_initialize(1, 127, 6, &held_.reasoning));
    IREE_ASSERT_OK(loom_serve_reasoning_initialize(1, 0, 0, &other_.reasoning));
    HttpRouterTest::SetUp();
  }
};

TEST_P(HttpRouterReasoningTest, DiscoveryUsesEachModelsDeclaration) {
  for (const char* endpoint : {"/v1/models", "/v1/status"}) {
    const auto response = Read(Send("GET", endpoint));
    auto row = [&](const char* name) {
      const auto begin = response.find(std::string("\"id\":\"") + name + "\"");
      EXPECT_NE(begin, std::string::npos);
      return begin == std::string::npos
                 ? std::string()
                 : response.substr(begin,
                                   response.find(",\"loom\":", begin) - begin);
    };
    const auto selected = row("a");
    EXPECT_NE(selected.find(R"("reasoning":true)"), std::string::npos);
    EXPECT_NE(
        selected.find(
            R"("supported_reasoning_levels":["none","low","medium","xhigh"])"),
        std::string::npos);
    EXPECT_NE(selected.find(R"("default_reasoning_level":"none")"),
              std::string::npos);
    const auto disabled = row("b");
    EXPECT_NE(disabled.find(R"("reasoning":false)"), std::string::npos);
    EXPECT_EQ(disabled.find("supported_reasoning_levels"), std::string::npos);
    EXPECT_EQ(disabled.find("default_reasoning_level"), std::string::npos);
    const auto complete = row("held");
    EXPECT_NE(
        complete.find(
            R"("supported_reasoning_levels":["none","minimal","low","medium","high","xhigh","max"])"),
        std::string::npos);
    EXPECT_NE(complete.find(R"("default_reasoning_level":"max")"),
              std::string::npos);
    const auto fixed = row("other");
    EXPECT_NE(fixed.find(R"("reasoning":true)"), std::string::npos);
    EXPECT_EQ(fixed.find("supported_reasoning_levels"), std::string::npos);
    EXPECT_EQ(fixed.find("default_reasoning_level"), std::string::npos);
  }
}

TEST_P(HttpRouterTest, RejectsAmbiguousSelectorsWithoutInvokingModels) {
  const auto required =
      RouteError("400 Bad Request", "request requires a nonempty model string");
  EXPECT_EQ(Read(Send("POST", "/v1/chat/completions", "{}")), required);
  EXPECT_EQ(Read(Send("POST", "/tokenize", R"({"model":"","content":"a"})")),
            required);
  for (const auto* body : {R"({"model":null})", R"({"model":4})",
                           R"({"model":""})", R"({"model":"a","model":"b"})",
                           R"({"model":"a"} trailing)", R"({"model":"\q"})"}) {
    SCOPED_TRACE(body);
    EXPECT_EQ(
        Read(Send("POST", "/v1/chat/completions", body)).find("HTTP/1.1 400"),
        0u);
  }
  EXPECT_EQ(Read(Send("POST", "/v1/chat/completions", R"({"model":"missing"})"))
                .find("HTTP/1.1 404"),
            0u);
  EXPECT_EQ(Read(Send("POST", "/v1/checkpoints/same")).find("HTTP/1.1 400"),
            0u);
  EXPECT_EQ(Read(Send("DELETE", "/v1/checkpoints/same", "",
                      "X-Loom-Model: missing\r\n"))
                .find("HTTP/1.1 404"),
            0u);
  // Rejections leave the listener and both services available.
  EXPECT_NE(Read(Send("POST", "/v1/chat/completions", R"({"model":"b"})"))
                .find("b:/v1/chat/completions:"),
            std::string::npos);
}

TEST_P(HttpRouterTest, SelectorErrorsBelongToTheirCaller) {
  // The decoded selector borrows router scratch. Its prefix is a real model.
  const std::string selector =
      R"(a\u0000caller-selector\"\\)" + std::string(2048, 'x');
  const auto reply =
      Read(Send("POST", "/v1/test", R"({"model":")" + selector + R"("})"));
  ASSERT_EQ(reply.find("HTTP/1.1 404"), 0u) << reply;
  EXPECT_NE(
      reply.find(
          R"("message":"model ')" + selector +
          R"(' was not found. List available model IDs with GET /v1/models","code":"model_not_found")"),
      std::string::npos)
      << reply;

  EXPECT_EQ(Read(Send("GET", "/v1/models/a%00suffix")),
            RouteError("400 Bad Request", "model ID must not contain NUL"));
  EXPECT_EQ(Read(Send("POST", "/tokenize", R"({"content":"a"})")),
            RouteError("400 Bad Request",
                       "multiple models are registered. "
                       "Specify a model ID from GET /v1/models"));

  ObservationClient observer;
  ASSERT_NO_FATAL_FAILURE(observer.Open(server_));
  for (const auto& history : {Read(Send("GET", "/logz")), observer.Frame()}) {
    EXPECT_NE(history.find(R"("status":5)"), std::string::npos);
    EXPECT_NE(history.find("routing failed"), std::string::npos);
    EXPECT_EQ(history.find("caller-selector"), std::string::npos);
  }
}

TEST_P(HttpRouterTest, HeldModelLeavesIndependentRequestsRunnable) {
  const std::string body = R"({"model":"held","messages":["retained"]})";
  const int held = Send("POST", "/v1/chat/completions", body);
  held_.WaitSubmitted();
  EXPECT_NE(Read(Send("POST", "/v1/chat/completions", R"({"model":"a"})"))
                .find("a:/v1/chat/completions:"),
            std::string::npos);
  EXPECT_NE(Read(Send("GET", "/healthz")).find(R"({"status":"ready"})"),
            std::string::npos);
  held_.Release();
  EXPECT_NE(Read(held).find("held:/v1/chat/completions:" + body),
            std::string::npos);
}

TEST_P(HttpRouterTest, DrainFinishesAdmittedQueueAndHoldsLaterModelBorrowers) {
  const int held = Send("POST", "/v1/test", R"({"model":"held"})");
  held_.WaitSubmitted();
  const int first = Send("POST", "/v1/test", R"({"model":"held","turn":1})");
  // If turn 2 is admitted first, Read(first) blocks the release of turn 1.
  held_.WaitAccepted(2);
  const int second = Send("POST", "/v1/test", R"({"model":"held","turn":2})");
  held_.WaitAccepted(3);
  const auto draining = Control("drain", "held");
  EXPECT_NE(draining.find(R"("queued_requests":2,"active_requests":1)"),
            std::string::npos);
  EXPECT_NE(draining.find(R"("admission":"draining")"), std::string::npos);

  const int later = Send("POST", "/v1/test", R"({"model":"held","turn":3})");
  const int tokens =
      Send("POST", "/tokenize", R"({"model":"held","content":"aab"})");
  EXPECT_NE(WaitHeld("held", 2).find(R"("tokenizer_requests":0)"),
            std::string::npos);
  EXPECT_EQ(Read(Send("POST", "/v1/test", R"({"model":"held"})"))
                .find("HTTP/1.1 429"),
            0u);
  EXPECT_NE(
      Read(Send("POST", "/v1/test", R"({"model":"a"})")).find("a:/v1/test:"),
      std::string::npos);
  const auto metrics = Read(Send("GET", "/metrics"));
  EXPECT_NE(metrics.find("loom_serve_model_queued_requests{model=\"held\","
                         "kind=\"embedding\"} 2\n"),
            std::string::npos);
  EXPECT_NE(metrics.find("loom_serve_model_held_requests{model=\"held\","
                         "kind=\"embedding\"} 2\n"),
            std::string::npos);
  EXPECT_NE(metrics.find("loom_serve_model_admission_open{model=\"held\","
                         "kind=\"embedding\"} 0\n"),
            std::string::npos);

  held_.Release();
  EXPECT_NE(Read(held).find("held:/v1/test:"), std::string::npos);
  held_.WaitSubmitted();
  held_.Release();
  EXPECT_NE(Read(first).find(R"(held:/v1/test:{"model":"held","turn":1})"),
            std::string::npos);
  held_.WaitSubmitted();
  held_.Release();
  EXPECT_NE(Read(second).find(R"(held:/v1/test:{"model":"held","turn":2})"),
            std::string::npos);
  const auto drained = Control("drain", "held");
  EXPECT_NE(drained.find(R"("queued_requests":0,"active_requests":0)"),
            std::string::npos);
  EXPECT_NE(drained.find(R"("admission":"drained","held_requests":2)"),
            std::string::npos);
  {
    std::lock_guard<std::mutex> lock(held_.mutex);
    EXPECT_EQ(held_.accepted, 3u);
  }
  EXPECT_NE(Control("undrain", "held").find(R"("admission":"open")"),
            std::string::npos);
  held_.WaitSubmitted();
  held_.Release();
  EXPECT_NE(Read(later).find(R"(held:/v1/test:{"model":"held","turn":3})"),
            std::string::npos);
  EXPECT_NE(Read(tokens).find(R"({"tokens":[0,0,1]})"), std::string::npos);
}

TEST_P(HttpRouterTest, AdmissionControlRejectsInvalidSelectorsWithoutClosing) {
  for (const auto* operation : {"drain", "undrain"}) {
    const std::string target = std::string("/v1/models/") + operation;
    for (const auto* body :
         {"{}", R"({"model":null})", R"({"model":""})",
          R"({"model":"a","model":"b"})", R"({"model":"a","extra":true})",
          R"({"model":"a"} trailing)"}) {
      SCOPED_TRACE(body);
      EXPECT_EQ(Read(Send("POST", target, body)).find("HTTP/1.1 400"), 0u);
    }
    EXPECT_EQ(
        Read(Send("GET", target, R"({"model":"a"})")).find("HTTP/1.1 404"), 0u);
    EXPECT_EQ(Control(operation, "missing").find("HTTP/1.1 404"), 0u);
  }
  EXPECT_NE(
      Read(Send("POST", "/v1/test", R"({"model":"a"})")).find("a:/v1/test:"),
      std::string::npos);
}

TEST_P(HttpRouterTest, TrimCannotSelectAnExternallyOwnedPool) {
  for (const auto* body : {"{}", R"({"pool":0,"target_bytes":0})",
                           R"({"pool":"pool","target_bytes":-1})"}) {
    SCOPED_TRACE(body);
    EXPECT_EQ(Read(Send("POST", "/v1/pools/trim", body)).find("HTTP/1.1 400"),
              0u);
  }
  EXPECT_EQ(Read(Send("POST", "/v1/pools/trim",
                      R"({"pool":"pool","target_bytes":0})"))
                .find("HTTP/1.1 404"),
            0u);
  EXPECT_EQ(Read(Send("GET", "/v1/pools/trim", "")).find("HTTP/1.1 404"), 0u);
  EXPECT_NE(
      Read(Send("POST", "/v1/test", R"({"model":"a"})")).find("a:/v1/test:"),
      std::string::npos);
}

TEST_P(HttpRouterTest, ProgramTrimCannotSelectAnExternallyOwnedDevice) {
  for (const auto* body :
       {"{}", R"({"device":0})", R"({"device":"device","target_bytes":0})"}) {
    SCOPED_TRACE(body);
    EXPECT_EQ(Read(Send("POST", "/v1/devices/trim", body)).find("HTTP/1.1 400"),
              0u);
  }
  EXPECT_EQ(Read(Send("POST", "/v1/devices/trim", R"({"device":"device"})"))
                .find("HTTP/1.1 404"),
            0u);
  EXPECT_EQ(Read(Send("GET", "/v1/devices/trim", "")).find("HTTP/1.1 404"), 0u);
  EXPECT_NE(
      Read(Send("POST", "/v1/test", R"({"model":"a"})")).find("a:/v1/test:"),
      std::string::npos);
}

class HttpRouterAllocationFailureTest : public HttpRouterTest {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(loom_runtime_host_create(1, nullptr, nullptr,
                                            iree_allocator_system(), &host_));
    const loom_runtime_device_options_t device = {
        .driver = loom_runtime_host_task_driver(host_),
        .uri = IREE_SV("task"),
        .name = IREE_SV("cpu"),
    };
    IREE_ASSERT_OK(loom_runtime_device_group_allocate(
        host_, 1, &device, iree_allocator_system(), &device_group_));
    const loom_runtime_pool_options_t options = {};
    loom_runtime_pool_t* pool = nullptr;
    IREE_ASSERT_OK(loom_runtime_device_group_create_pool(
        device_group_, {IREE_SV("pool"), 1}, &options, &pool));
    router_allocator_ = {this, ControlAllocation};
    HttpRouterTest::SetUp();
  }
  void TearDown() override {
    HttpRouterTest::TearDown();
    IREE_EXPECT_OK(loom_runtime_device_group_free(device_group_));
    loom_runtime_host_release(host_);
  }
  static iree_status_t ControlAllocation(void* self,
                                         iree_allocator_command_t command,
                                         const void* parameters,
                                         void** inout_pointer) {
    auto* fixture = static_cast<HttpRouterAllocationFailureTest*>(self);
    if ((command == IREE_ALLOCATOR_COMMAND_REALLOC &&
         fixture->fail_growth_.exchange(false)) ||
        ((command == IREE_ALLOCATOR_COMMAND_CALLOC ||
          command == IREE_ALLOCATOR_COMMAND_MALLOC) &&
         fixture->fail_allocation_.exchange(false))) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "router allocator detail");
    }
    const auto allocator = iree_allocator_system();
    return allocator.ctl(allocator.self, command, parameters, inout_pointer);
  }
  void CheckAccountingFailure(const char* path, const char* body) {
    ASSERT_EQ(Read(Send("GET", "/healthz")).find("HTTP/1.1 200"), 0u);
    fail_growth_.store(true);
    const auto response = Read(Send("POST", path, body));
    ASSERT_EQ(response.find("HTTP/1.1 500"), 0u) << response;
    EXPECT_NE(response.find("trim accepted"), std::string::npos);
    EXPECT_EQ(Read(Send("POST", path, body)).find("HTTP/1.1 200"), 0u);
  }

  // CPU host backing the device and pool in the published inventory.
  loom_runtime_host_t* host_ = nullptr;
  // Reject one output growth, leaving error delivery and later requests live.
  std::atomic<bool> fail_growth_{false};
  // Refuse one router allocation after startup.
  std::atomic<bool> fail_allocation_{false};
};

TEST_P(HttpRouterAllocationFailureTest,
       MissingModelKeepsItsCodeIfTheExplanationCannotBeAllocated) {
  ASSERT_EQ(Read(Send("GET", "/healthz")).find("HTTP/1.1 200"), 0u);
  fail_allocation_.store(true);
  const auto reply = Read(Send("GET", "/v1/models/" + std::string(1024, 'x')));
  ASSERT_EQ(reply.find("HTTP/1.1 404"), 0u) << reply;
  EXPECT_NE(reply.find(R"("message":"NOT_FOUND","code":"model_not_found")"),
            std::string::npos);
  EXPECT_EQ(reply.find("router allocator detail"), std::string::npos);
  const auto history = Read(Send("GET", "/logz"));
  EXPECT_NE(history.find(R"("status":5)"), std::string::npos);
  EXPECT_NE(history.find(R"("status":8)"), std::string::npos);
  EXPECT_EQ(history.find("router allocator detail"), std::string::npos);
}

TEST_P(HttpRouterAllocationFailureTest,
       SelectorAndObservationFailuresKeepTheirCausesLocal) {
  ASSERT_EQ(Read(Send("GET", "/healthz")).find("HTTP/1.1 200"), 0u);
  const std::string name(1024, 'a');
  for (bool path : {true, false}) {
    fail_growth_.store(true);
    const auto response =
        Read(path ? Send("GET", "/v1/models/%61" + name)
                  : Send("POST", "/v1/test", "{\"model\":\"" + name + "\"}"));
    ASSERT_EQ(response.find("HTTP/1.1 429"), 0u) << response;
    EXPECT_NE(response.find("\r\nCache-Control: no-store\r\n"),
              std::string::npos);
    EXPECT_NE(response.find("model lookup failed"), std::string::npos);
    EXPECT_EQ(response.find("router allocator detail"), std::string::npos);
  }
  fail_allocation_.store(true);
  const auto response = Read(Send("GET", "/v1/observe"));
  ASSERT_EQ(response.find("HTTP/1.1 429"), 0u) << response;
  EXPECT_NE(response.find("live observation is unavailable"),
            std::string::npos);
  EXPECT_EQ(response.find("router allocator detail"), std::string::npos);
  EXPECT_NE(Read(Send("GET", "/v1/models/a%00"))
                .find("model ID must not contain NUL"),
            std::string::npos);
  EXPECT_NE(
      Read(Send("POST", "/v1/test", R"({"model":"a"})")).find("a:/v1/test:"),
      std::string::npos);
}

TEST_P(HttpRouterAllocationFailureTest,
       PoolAccountingFailurePreservesAdmission) {
  CheckAccountingFailure("/v1/pools/trim",
                         R"({"pool":"pool","target_bytes":0})");
}

TEST_P(HttpRouterAllocationFailureTest,
       DeviceAccountingFailurePreservesAdmission) {
  CheckAccountingFailure("/v1/devices/trim", R"({"device":"cpu"})");
}

TEST_P(HttpRouterAllocationFailureTest,
       FailedRejectionClosesOnlyTheOffendingClaim) {
  ASSERT_EQ(Read(Send("GET", "/healthz")).find("HTTP/1.1 200"), 0u);
  fail_growth_.store(true);
  EXPECT_TRUE(Read(Send("POST", "/v1/pools/trim", "--x--", "",
                        "multipart/form-data; boundary=x"))
                  .empty());
  EXPECT_EQ(Read(Send("POST", "/v1/pools/trim",
                      R"({"pool":"pool","target_bytes":0})"))
                .find("HTTP/1.1 200"),
            0u);
}

TEST_P(HttpRouterTest, DisconnectedHeldClaimReturnsItsAdmissionCredit) {
  EXPECT_NE(Control("drain", "a").find(R"("admission":"drained")"),
            std::string::npos);
  const int abandoned = Send("POST", "/v1/test", R"({"model":"a"})");
  WaitHeld("a", 1);
  const linger reset = {1, 0};
  EXPECT_EQ(setsockopt(abandoned, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)),
            0);
  EXPECT_EQ(close(abandoned), 0);
  WaitHeld("a", 0);
  const int first = Send("POST", "/v1/test", R"({"model":"a"})");
  const int second =
      Send("POST", "/tokenize", R"({"model":"a","content":"ab"})");
  WaitHeld("a", 2);
  EXPECT_EQ(Control("undrain", "a").find("HTTP/1.1 200"), 0u);
  EXPECT_NE(Read(first).find("a:/v1/test:"), std::string::npos);
  EXPECT_NE(Read(second).find(R"({"tokens":[0,1]})"), std::string::npos);
}

TEST_P(HttpRouterTest, ShutdownReleasesHeldClaimsWithoutAdmittingThem) {
  EXPECT_EQ(Control("drain", "a").find("HTTP/1.1 200"), 0u);
  const int client = Send("POST", "/v1/test", R"({"model":"a"})");
  WaitHeld("a", 1);
  loom_serve_http_server_request_stop(server_);
  owner_.join();
  EXPECT_EQ(close(client), 0);
  EXPECT_EQ(a_.accepted, 0u);
}

TEST_P(HttpRouterTest, RejectsAQuotaThatCouldExcludeEveryControlConnection) {
  for (const auto& options : {
           loom_serve_router_options_t{
               .request_quota = 0,
               .holding_capacity = 0,
           },
           loom_serve_router_options_t{
               .request_quota = 4,
               .holding_capacity = connection_capacity_,
           },
           loom_serve_router_options_t{
               .request_quota = 4,
               .holding_capacity = connection_capacity_ + 1,
           },
       }) {
    // Validation happens before the owner installs any transport observer.
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_router_run(executor_, server_, nullptr, options,
                              iree_allocator_system()));
  }
  EXPECT_EQ(Read(Send("GET", "/healthz")).find("HTTP/1.1 200"), 0u);
}

TEST_P(HttpRouterTest, ShutdownDrainsAcceptedReadinessBeforeDetaching) {
  const int held = Send("POST", "/v1/chat/completions", R"({"model":"held"})");
  held_.WaitSubmitted();
  loom_serve_http_server_request_stop(server_);
  held_.WaitStopping();
  EXPECT_FALSE(returned_.load());
  held_.Release();
  owner_.join();
  EXPECT_EQ(close(held), 0);
}

TEST_P(HttpRouterTest, FailedReadinessStillDrainsOtherAcceptedCallbacks) {
  const int held = Send("POST", "/v1/chat/completions", R"({"model":"held"})");
  const int other =
      Send("POST", "/v1/chat/completions", R"({"model":"other"})");
  held_.WaitSubmitted();
  other_.WaitSubmitted();
  expected_code_ = IREE_STATUS_UNAVAILABLE;
  held_.Release(iree_make_status(IREE_STATUS_UNAVAILABLE, "device failed"));
  other_.WaitStopping();
  EXPECT_FALSE(returned_.load());
  other_.Release();
  owner_.join();
  EXPECT_EQ(close(held), 0);
  EXPECT_EQ(close(other), 0);
}

// Real finite CPU task on the router's executor. Release, not completion,
// returns its stack storage to the test owner.
struct loom_serve_test_router_cpu_completion_t {
  // Borrowed dependency receiving this task's readiness publication.
  loom_serve_test_model_service_t* service;
  // Intrusive executor ownership, outliving its final release callback.
  iree_task_process_t process = {};
  // Protects final release and joins its last access.
  std::mutex mutex;
  // Wakes only the test thread, never a task worker.
  std::condition_variable condition;
  // Executor has returned all intrusive process storage.
  bool released = false;

  static iree_status_t Run(iree_task_process_t* process,
                           const iree_task_worker_context_t* context,
                           iree_task_process_drain_result_t* result) {
    auto* self = static_cast<loom_serve_test_router_cpu_completion_t*>(
        process->user_data);
    self->service->Release();
    result->completed = true;
    result->did_work = true;
    return iree_ok_status();
  }
  static void Released(iree_task_process_t* process) {
    auto* self = static_cast<loom_serve_test_router_cpu_completion_t*>(
        process->user_data);
    std::lock_guard<std::mutex> lock(self->mutex);
    self->released = true;
    self->condition.notify_all();
  }
  void Submit(iree_task_executor_t* executor) {
    iree_task_process_initialize(Run, 0, 1, &process);
    process.user_data = this;
    process.release_fn = Released;
    iree_task_executor_schedule_process(executor, &process);
  }
  void AwaitRelease() {
    std::unique_lock<std::mutex> lock(mutex);
    condition.wait(lock, [this] { return released; });
  }
};

class HttpRouterSingleWorkerSchedulingTest : public HttpRouterTest {};

TEST_P(HttpRouterSingleWorkerSchedulingTest,
       ContinuouslyReadyOwnerYieldsToSharedCpuWork) {
  {
    std::lock_guard<std::mutex> lock(held_.mutex);
    held_.advance_ready_work = true;
  }
  const std::string body = R"({"model":"held"})";
  const int held = Send("POST", "/v1/chat/completions", body);
  {
    // Admission is a separate owner turn from ready work. Establish the
    // continuously-ready premise before another worker can release the request.
    std::unique_lock<std::mutex> lock(held_.mutex);
    held_.condition.wait(lock, [this] { return held_.ready_units != 0; });
  }
  EXPECT_NE(Read(Send("GET", "/healthz")).find(R"({"status":"ready"})"),
            std::string::npos);
  loom_serve_test_router_cpu_completion_t cpu{&held_};
  cpu.Submit(executor_);
  EXPECT_NE(Read(held).find("held:/v1/chat/completions:" + body),
            std::string::npos);
  cpu.AwaitRelease();
  std::lock_guard<std::mutex> lock(held_.mutex);
  EXPECT_GT(held_.ready_units, 0u);
}

class HttpRouterCountersTest : public HttpRouterTest {
 protected:
  void SetUp() override {
    size_t index = 0;
    for (auto* service : {&a_, &b_, &held_, &other_, &escaped_}) {
      const uint64_t value = index + 1;
      counters_[index] = {
          .requests = value,
          .completed = value,
          .input_tokens = (uint64_t{1} << 53) + value,
          .output_tokens = 7 * value,
          .batches = value,
      };
      for (uint64_t i = 0; i < value; ++i) {
        loom_service_telemetry_latency_observe(
            &latency_[index].outcomes[LOOM_SERVICE_TELEMETRY_COMPLETED],
            value * 2500000);
      }
      service->latency = &latency_[index];
      service->counters = &counters_[index++];
    }
    HttpRouterTest::SetUp();
  }
  // Distinct service owners, unchanged by cold observation/utility requests.
  loom_service_telemetry_counters_t counters_[5] = {};
  // Fixed historical samples supplied by the same dependency owners.
  loom_service_telemetry_latency_t latency_[5] = {};
};

class HttpRouterTightCapacityTest : public HttpRouterTest {
 protected:
  void SetUp() override {
    connection_capacity_ = 3;
    HttpRouterTest::SetUp();
  }
};

TEST_P(HttpRouterTightCapacityTest,
       FullHoldingBudgetLeavesAnUndrainConnection) {
  EXPECT_EQ(Control("drain", "a").find("HTTP/1.1 200"), 0u);
  const int first = Send("POST", "/v1/test", R"({"model":"a"})");
  WaitHeld("a", 1);
  const int second =
      Send("POST", "/tokenize", R"({"model":"a","content":"ab"})");
  WaitHeld("a", 2);
  EXPECT_EQ(
      Read(Send("POST", "/v1/test", R"({"model":"a"})")).find("HTTP/1.1 429"),
      0u);
  EXPECT_EQ(Control("undrain", "a").find("HTTP/1.1 200"), 0u);
  EXPECT_NE(Read(first).find("a:/v1/test:"), std::string::npos);
  EXPECT_NE(Read(second).find(R"({"tokens":[0,1]})"), std::string::npos);
}

TEST_P(HttpRouterTightCapacityTest, ObservationAndHoldingShareControlCredit) {
  EXPECT_EQ(Control("drain", "a").find("HTTP/1.1 200"), 0u);
  const int held = Send("POST", "/v1/test", R"({"model":"a"})");
  WaitHeld("a", 1);
  {
    ObservationClient observer;
    ASSERT_NO_FATAL_FAILURE(observer.Open(server_));
    observer.WaitCredit(false);
    const auto status = Read(Send("GET", "/v1/status"));
    EXPECT_NE(
        status.find(R"("held_requests":1,"observer_capacity":2,"observers":1)"),
        std::string::npos)
        << status;
    EXPECT_EQ(Read(Send("GET", "/logz/stream")).find("HTTP/1.1 429"), 0u);
    EXPECT_EQ(
        Read(Send("POST", "/v1/test", R"({"model":"a"})")).find("HTTP/1.1 429"),
        0u);
    EXPECT_EQ(Control("undrain", "a").find("HTTP/1.1 200"), 0u);
    EXPECT_NE(Read(held).find("a:/v1/test:"), std::string::npos);
    // Client departure returns observation ownership independently of shutdown.
  }
  EXPECT_EQ(Read(Send("GET", "/healthz")).find("HTTP/1.1 200"), 0u);
}

TEST_P(HttpRouterTightCapacityTest, ObservationWaitsForTransportReclamation) {
  const std::string body = R"({"model":"held"})";
  const int first = Send("POST", "/v1/test", body);
  held_.WaitSubmitted();
  const int second = Send("POST", "/v1/test", body);
  // Independent sockets can become readable in either order. Establish the
  // service FIFO before releasing and reading one held completion at a time.
  held_.WaitAccepted(2);
  const int third = Send("POST", "/v1/test", body);
  held_.WaitAccepted(3);

  // All transport slots belong to accepted model work. Only admission pressure
  // releases the first completion, making the capacity edge deterministic.
  ObservationClient observer;
  size_t capacity_waits = 0;
  ASSERT_NO_FATAL_FAILURE(observer.Open(server_, "", [&] {
    if (++capacity_waits == 1) {
      held_.Release();
    }
  }));
  EXPECT_EQ(capacity_waits, 1u);
  EXPECT_NE(observer.Frame().find("Content-Type: text/event-stream\r\n"),
            std::string::npos);
  EXPECT_NE(Read(first).find("held:/v1/test:" + body), std::string::npos);

  for (int client : {second, third}) {
    held_.WaitSubmitted();
    held_.Release();
    EXPECT_NE(Read(client).find("held:/v1/test:" + body), std::string::npos);
  }
  EXPECT_EQ(Read(Send("GET", "/healthz")).find("HTTP/1.1 200"), 0u);
}

TEST_P(HttpRouterTightCapacityTest, LiveReadersShareTheControlReserve) {
  EXPECT_EQ(Control("drain", "a").find("HTTP/1.1 200"), 0u);
  const int held = Send("POST", "/v1/test", R"({"model":"a"})");
  WaitHeld("a", 1);
  ObservationClient observer;
  ASSERT_NO_FATAL_FAILURE(observer.OpenLive(server_));
  observer.WaitCredit(false);
  const auto status = Read(Send("GET", "/v1/status"));
  EXPECT_NE(
      status.find(R"("held_requests":1,"observer_capacity":2,"observers":1)"),
      std::string::npos);
  EXPECT_EQ(Read(Send("GET", "/v1/observe")).find("HTTP/1.1 429"), 0u);
  EXPECT_EQ(Read(Send("GET", "/logz/stream")).find("HTTP/1.1 429"), 0u);
  EXPECT_EQ(
      Read(Send("POST", "/v1/test", R"({"model":"a"})")).find("HTTP/1.1 429"),
      0u);
  EXPECT_EQ(Control("undrain", "a").find("HTTP/1.1 200"), 0u);
  EXPECT_NE(Read(held).find("a:/v1/test:"), std::string::npos);
}

class HttpRouterNoHoldingTest : public HttpRouterTest {
 protected:
  void SetUp() override {
    holding_capacity_ = 0;
    HttpRouterTest::SetUp();
  }
};

TEST_P(HttpRouterNoHoldingTest, JsonRoutesRejectFormsBeforeModelAdmission) {
  ASSERT_EQ(Control("drain", "a").find("HTTP/1.1 200"), 0u);
  const std::string selector =
      "--x\r\nContent-Disposition: form-data; name=model\r\n\r\na\r\n";
  const std::string file =
      "--x\r\nContent-Disposition: form-data; name=file; filename=a\r\n\r\n" +
      std::string(64 * 1024, '\0') + "\r\n";
  for (const auto& body : {selector + "--x--", file + selector + "--x--"}) {
    SCOPED_TRACE(body.size());
    for (const char* path :
         {"/tokenize", "/detokenize", "/v1/models/undrain", "/v1/pools/trim",
          "/v1/devices/trim", "/v1/models/variants/select",
          "/v1/models/variants/remove", "/v1/audio/voices/remove",
          "/v1/chat/completions", "/v1/completions",
          "/v1/chat/completions/input_tokens", "/v1/sequences",
          "/v1/images/generations", "/v1/embeddings", "/v1/systemone",
          "/v1/audio/speech"}) {
      SCOPED_TRACE(path);
      const auto response =
          Read(Send("POST", path, body, "", "multipart/form-data; boundary=x"));
      EXPECT_EQ(response.find("HTTP/1.1 415"), 0u) << response;
      EXPECT_NE(response.find("JSON body"), std::string::npos);
    }
  }
  const auto json = R"({"model":"a","content":"ab"})";
  EXPECT_EQ(Read(Send("POST", "/tokenize", json)).find("HTTP/1.1 429"), 0u);
  ASSERT_EQ(Control("undrain", "a").find("HTTP/1.1 200"), 0u);
  for (const char* type : {"", "application/json; charset=utf-8"}) {
    EXPECT_NE(Read(Send("POST", "/tokenize", json, "", type))
                  .find(R"({"tokens":[0,1]})"),
              std::string::npos);
  }
}

TEST_P(HttpRouterNoHoldingTest, ClosedAdmissionRejectsWithoutRetainingClaims) {
  EXPECT_EQ(Control("drain", "a").find("HTTP/1.1 200"), 0u);
  EXPECT_EQ(
      Read(Send("POST", "/v1/test", R"({"model":"a"})")).find("HTTP/1.1 429"),
      0u);
  EXPECT_EQ(Read(Send("POST", "/tokenize", R"({"model":"a","content":"a"})"))
                .find("HTTP/1.1 429"),
            0u);
  EXPECT_NE(Control("undrain", "a").find(R"("held_requests":0)"),
            std::string::npos);
  EXPECT_NE(
      Read(Send("POST", "/v1/test", R"({"model":"a"})")).find("a:/v1/test:"),
      std::string::npos);
}

TEST_P(HttpRouterCountersTest, ServerTotalsPreserveIntegerPrecisionAndScope) {
  for (int i = 0; i < 2; ++i) {
    const auto metrics = Read(Send("GET", "/metrics"));
    EXPECT_NE(metrics.find("loom_serve_model_input_tokens_total{model=\"a\","
                           "kind=\"embedding\"} 9007199254740993\n"),
              std::string::npos);
    EXPECT_NE(metrics.find("loom_serve_server_requests_total 15\n"),
              std::string::npos);
    EXPECT_NE(metrics.find("loom_serve_model_observation_total{model=\"a\","
                           "kind=\"embedding\",topic=\"work\",schema=\"1\","
                           "field=\"consumed\",unit=\"tokens\"} "
                           "9007199254740993\n"),
              std::string::npos);
    EXPECT_NE(metrics.find(
                  "loom_serve_server_input_tokens_total 45035996273704975\n"),
              std::string::npos);
    EXPECT_NE(metrics.find("loom_serve_server_latency_available 1\n"),
              std::string::npos);
    const std::string model = "loom_serve_model_request_duration_seconds_";
    const std::string labels =
        "{model=\"a\",kind=\"embedding\",outcome=\"completed\"";
    for (const auto& suffix : {"bucket", "count", "sum"}) {
      const std::string expected =
          model + suffix + labels +
          (std::string(suffix) == "bucket"  ? ",le=\"0.0025\"} 1\n"
           : std::string(suffix) == "count" ? "} 1\n"
                                            : "} 0.0025\n");
      EXPECT_NE(metrics.find(expected), std::string::npos) << metrics;
    }
    for (const std::string sample : {
             "bucket{outcome=\"completed\",le=\"0.001\"} 0\n",
             "bucket{outcome=\"completed\",le=\"0.0025\"} 1\n",
             "bucket{outcome=\"completed\",le=\"0.005\"} 3\n",
             "bucket{outcome=\"completed\",le=\"0.01\"} 10\n",
             "bucket{outcome=\"completed\",le=\"+Inf\"} 15\n",
             "count{outcome=\"completed\"} 15\n",
             "sum{outcome=\"completed\"} 0.1375\n",
             "count{outcome=\"cancelled\"} 0\n",
         }) {
      EXPECT_NE(
          metrics.find("loom_serve_server_request_duration_seconds_" + sample),
          std::string::npos)
          << sample;
    }
    const auto log = Read(Send("GET", "/logz"));
    EXPECT_NE(log.find("\"counters_available\":true"), std::string::npos);
    EXPECT_NE(
        log.find("\"values\":{\"requests\":15,\"completed\":15,\"rejected\":0,"
                 "\"cancelled\":0,\"failed\":0,\"input_tokens\":"
                 "45035996273704975,\"output_tokens\":105,\"batches\":15}"),
        std::string::npos);
    EXPECT_NE(Read(Send("POST", "/tokenize", R"({"model":"a","content":"ab"})"))
                  .find("\"tokens\":[0,1]"),
              std::string::npos);
    EXPECT_NE(Read(Send("POST", "/v1/test", R"({"model":"missing"})"))
                  .find("404 Not Found"),
              std::string::npos);
  }
}

TEST_P(HttpRouterCountersTest, LiveCountersPreservePrecisionOnTheWire) {
  ObservationClient observer;
  ASSERT_NO_FATAL_FAILURE(observer.OpenLive(server_));
  ASSERT_NO_FATAL_FAILURE(observer.ReadUpgrade());
  const auto server = observer.WebSocketFrame();
  EXPECT_NE(server.find("\"input_tokens\":\"45035996273704975\""),
            std::string::npos);
  observer.Ack(server);
  const auto model = observer.WebSocketFrame();
  EXPECT_NE(model.find("\"name\":\"a\""), std::string::npos);
  EXPECT_NE(model.find("\"input_tokens\":\"9007199254740993\""),
            std::string::npos);
  EXPECT_NE(model.find("\"topic\":\"work\",\"version\":1"), std::string::npos);
  EXPECT_NE(model.find("\"value\":\"9007199254740993\""), std::string::npos);
  const auto status = Read(Send("GET", "/v1/status"));
  EXPECT_NE(status.find("\"input_tokens\":\"9007199254740993\""),
            std::string::npos);
  EXPECT_NE(status.find("\"time_ns\":\""), std::string::npos);
  const auto source = loom_runtime_telemetry_stream_identity(
      loom_serve_http_server_diagnostics(server_));
  const auto identity =
      std::to_string(source.created_ns) + ":" + std::to_string(source.ordinal);
  EXPECT_NE(server.find("\"server\":\"" + identity + "\""), std::string::npos);
  EXPECT_NE(status.find("\"server\":{\"identity\":\"" + identity + "\""),
            std::string::npos);
  EXPECT_EQ(Read(Send("GET", "/v1/models")).find("\"counters\""),
            std::string::npos);
}

INSTANTIATE_TEST_SUITE_P(Workers, HttpRouterTest, ::testing::Values(4));
INSTANTIATE_TEST_SUITE_P(Workers, HttpRouterAllocationFailureTest,
                         ::testing::Values(4));
INSTANTIATE_TEST_SUITE_P(Workers, HttpRouterSingleWorkerSchedulingTest,
                         ::testing::Values(1));
INSTANTIATE_TEST_SUITE_P(Workers, HttpRouterTokenizationOwnershipTest,
                         ::testing::Values(4));
INSTANTIATE_TEST_SUITE_P(Workers, HttpRouterReasoningTest,
                         ::testing::Values(4));
INSTANTIATE_TEST_SUITE_P(Workers, HttpRouterCountersTest, ::testing::Values(4));
INSTANTIATE_TEST_SUITE_P(Workers, HttpRouterTightCapacityTest,
                         ::testing::Values(4));
INSTANTIATE_TEST_SUITE_P(Workers, HttpRouterNoHoldingTest,
                         ::testing::Values(4));

}  // namespace
