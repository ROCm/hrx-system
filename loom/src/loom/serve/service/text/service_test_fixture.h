// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_SERVICE_TEST_FIXTURE_H_
#define LOOM_SERVE_SERVICE_TEXT_SERVICE_TEST_FIXTURE_H_

#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "iree/async/proactor.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/testing/temp_file.h"
#include "loom/runtime/telemetry/stream.h"
#include "loom/runtime/testing/stalled_stderr.h"
#include "loom/serve/server/model_registration.h"
#include "loom/serve/server/router.h"
#include "loom/serve/service/text/input.h"
#include "loom/serve/service/text/lifecycle.h"
#include "loom/serve/service/text/owner_turn_test_util.h"
#include "loom/serve/service/text/service.h"
#include "loom/serve/service/text/source_test_oracle.h"
#include "loom/serve/testing/http_harness.h"
#include "loom/serve/testing/model.h"
#include "loom/serve/testing/model_wait.h"
#include "loom/serve/testing/stalled_http_client.h"
#include "loom/serve/transport/http/listener.h"

namespace loom_serve::testing::text {

// Credit-controlled client carrying the ordinary text routing headers.
class StalledClient : public loom_serve::testing::StalledHttpClient {
 public:
  void Send(loom_serve_http_server_t* server, const std::string& body,
            const char* target = "/v1/chat/completions",
            const char* method = "POST") {
    StalledHttpClient::Send(
        server, target, body, method,
        "X-Loom-Session: stalled\r\nX-Loom-Model: fixture-text\r\n");
  }
};

class SourceTextServiceTest : public ::testing::Test {
 protected:
  // Whether this fixture owns a standalone model before the test body runs.
  // Registry-owned tests override this because their production path creates
  // the model from the submitted declaration.
  virtual bool NeedsStandaloneModel() const { return true; }

  // One process uses one shared executor configuration; filtered qualification
  // runs can exercise the same owner contract with additional workers.
  virtual iree_host_size_t WorkerCount() const { return 1; }

  // Dedicated group suites select additional independent device owners.
  virtual iree_host_size_t DeviceCount() const { return 1; }

  virtual loom_serve_http_server_options_t ServerOptions() const {
    return loom_serve_http_server_options_default();
  }

  // Document ownership covers every asynchronous native load in this fixture.
  loom_serve::testing::ModelDocument document_;

  void SetUp() override;

  void SetUpWithListener(loom_serve_http_listener_options_t listener_options,
                         iree_allocator_t listener_allocator);

  void TearDown() override;

  // Mutates a copied provider while retaining the actual source-model ABI.
  static void EditNativeProvider(const std::string& source_path,
                                 const std::string& target_path,
                                 const std::string& original,
                                 const std::string& replacement);

  // Compiles the fixture's numerical program with a command-owned temporary
  // of the requested size in place of its retained residual root.
  void CompileWorkspaceVariant(uint64_t workspace_bytes,
                               loom_serve_text_variant_t** out_variant,
                               std::string* out_source_path = nullptr);

  // Returns idle elastic workspace backing so a test's physical-capacity
  // premise is independent of variants exercised by earlier tests.
  void ResetWorkspaceBacking();

  void WriteWeights(uint32_t bias) {
    std::string header =
        R"({"bias":{"dtype":"I32","shape":[1],"data_offsets":[0,4]}})";
    header.append((8 - header.size() % 8) % 8, ' ');
    std::ofstream file(weights_, std::ios::binary);
    uint8_t bytes[8];
    iree_unaligned_store_le_u64(bytes, header.size());
    file.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
    file.write(header.data(), header.size());
    iree_unaligned_store_le_u32(bytes, bias);
    file.write(reinterpret_cast<const char*>(bytes), 4);
    file.close();
    ASSERT_TRUE(file.good());
  }

  virtual loom_serve_text_options_t ModelOptions() const {
    return {
        .sources = document_.value().sources,
        .prefill_capacity = 32,
        .context_capacity = 96,
        .pool_capacity = 256,
        .span_capacity = 4,
        .kernel_sanitizer = {.type = LOOMC_STRUCTURE_TYPE_SANITIZER_OPTIONS,
                             .structure_size =
                                 sizeof(loomc_sanitizer_options_t)},
        .weights_path = iree_make_cstring_view(weights_.c_str()),
        .tokenizer_path = IREE_SV("tokenizer.json"),
        .row_count = 4,
        .checkpoint_capacity = 2,
    };
  }

  virtual loom_serve_text_service_options_t ServiceOptions() const {
    return {
        .name = IREE_SV("fixture-text"),
        .row_count = 4,
        .chunk_size = 3,
        .default_max_tokens = 16,
        .pending_capacity = 16,
        .continuation_epochs = 1,
    };
  }

  void Start(iree_host_size_t chunk_size = 3,
             loom_service_text_schedule_mode_t mode =
                 LOOM_SERVICE_TEXT_SCHEDULE_PACKED) {
    http_.Start([this, chunk_size, mode] {
      auto options = ServiceOptions();
      options.chunk_size = chunk_size;
      options.schedule_mode = mode;
      loom_serve_text_service_t* service = nullptr;
      iree_status_t status = loom_serve_text_service_allocate(
          model_, &options, nullptr, host_allocator_, &service);
      if (iree_status_is_ok(status)) {
        const auto interface = loom_serve_text_service_interface(service);
        loom_serve_registry_t* registry = nullptr;
        status = loom_serve_registry_allocate(1, &interface, 0, {},
                                              host_allocator_, &registry);
        if (iree_status_is_ok(status)) {
          status = loom_serve_router_run(
              loom_runtime_host_executor(host_), server_, registry,
              {
                  .request_quota = options.row_count,
                  .holding_capacity =
                      loom_serve_http_server_connection_capacity(server_) / 2,
                  .resources = {.device_group = group_},
              },
              host_allocator_);
        }
        status = iree_status_join(status, loom_serve_registry_free(registry));
      }
      loom_serve_text_service_free(service, iree_status_code(status));
      return status;
    });
  }

  void StartManaged(loom_runtime_pool_idle_policy_t idle = {}) {
    ASSERT_EQ(model_, nullptr);
    http_.Start([this, idle]() -> iree_status_t {
      std::vector<loom_runtime_pool_idle_policy_t> policies(
          loom_runtime_device_group_pool_count(group_));
      policies[0] = idle;
      const loom_serve_model_registration_options_t options = {
          .device_group = group_, .heartbeat_interval = 0};
      loom_serve_registry_t* registry = nullptr;
      IREE_RETURN_IF_ERROR(loom_serve_registry_allocate(
          0, nullptr, 3, loom_serve_model_registration_factory(&options),
          host_allocator_, &registry));
      iree_status_t status = loom_serve_router_run(
          loom_runtime_host_executor(host_), server_, registry,
          {
              .request_quota = 16,
              .holding_capacity = 8,
              .resources = {.device_group = group_,
                            .idle_policy_count = policies.size(),
                            .idle_policies = policies.data()},
          },
          host_allocator_);
      return iree_status_join(status, loom_serve_registry_free(registry));
    });
  }

  std::string Declaration(
      const std::string& name, const std::string& source,
      const char* admission = "open", const std::string& definition_fields = "",
      const std::vector<std::string>& additional_sources = {}) {
    std::string sources = "\"advance.loom\",\"storage.loom\"";
    for (const auto& path : additional_sources) {
      sources += ",\"" + path + "\"";
    }
    // Exercise automatic cache sizing with a fixture-sized budget. The tiny
    // recurrent state would fit millions of endpoints in the production
    // default.
    return "{\"name\":\"" + name +
           "\",\"pool\":\"pool0\",\"base_directory\":\"" +
           std::filesystem::absolute(source).string() + "\",\"admission\":\"" +
           admission +
           "\",\"definition\":{\"kind\":\"text\",\"prepare\":\"prepare.loom\","
           "\"control\":\"control.loom\",\"sources\":[" +
           sources +
           "],"
           "\"weights\":\"" +
           weights_ + "\",\"tokenizer\":\"" +
           std::filesystem::absolute(tokenizer_).string() +
           "\",\"rows\":4,\"context_capacity\":96,"
           "\"prefill_capacity\":32,"
           "\"checkpoint_capacity\":2,\"cache_target_bytes\":65536,"
           "\"draft_depth\":0" +
           definition_fields + "}}";
  }

  std::string ModelStatus(const std::string& name) {
    const auto listing = Read(Send("", "", "/v1/status", "GET"));
    const size_t begin = listing.find("\"id\":\"" + name + "\"");
    if (begin == std::string::npos) {
      return {};
    }
    const size_t end = listing.find("{\"object\":\"model\"", begin);
    return listing.substr(begin, end == std::string::npos ? end : end - begin);
  }

  std::string WaitModelState(const std::string& name,
                             const std::string& marker) {
    return loom_serve::testing::WaitModelState(
        http_, name, marker, [this, &name] { return ModelStatus(name); });
  }

  void WaitModelAbsent(const std::string& name) {
    loom_serve::testing::WaitModelAbsent(
        http_, [this, &name] { return ModelStatus(name); });
  }

  int Send(const std::string& body, const std::string& headers = "",
           const std::string& target = "/v1/chat/completions",
           const std::string& method = "POST") {
    if (http_.failed() || HasFatalFailure()) {
      return -1;
    }
    const std::string request =
        method + " " + target +
        " HTTP/1.1\r\nHost: local\r\nContent-Type: application/json\r\n" +
        headers + "Content-Length: " + std::to_string(body.size()) +
        "\r\n\r\n" + body;
    int client = -1;
    [&] { IREE_ASSERT_OK(http_.Send(request, &client)); }();
    return client;
  }

  std::string Read(int client, bool allow_empty = false) {
    std::string response;
    if (http_.failed() || HasFatalFailure()) {
      if (client >= 0) {
        EXPECT_EQ(close(client), 0);
      }
      return response;
    }
    [&] { IREE_ASSERT_OK(http_.Read(client, allow_empty, &response)); }();
    return response;
  }

  static void ExpectInputTokens(const std::string& response, uint64_t expected);

  static std::string Message(const std::string& role,
                             const std::string& content) {
    return "{\"role\":\"" + role + "\",\"content\":\"" + content + "\"}";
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

  static constexpr char kPam[] =
      "UDcKV0lEVEggMgpIRUlHSFQgMgpERVBUSCAzCk1BWFZBTCAyNTUKVFVQTFRZUEUg"
      "UkdCCkVOREhEUgr/AAAA/wAAAP////8=";
  static constexpr char kAlphaPam[] =
      "UDcKV0lEVEggMgpIRUlHSFQgMgpERVBUSCA0Ck1BWFZBTCAyNTUKVFVQTFRZUEUg"
      "UkdCX0FMUEhBCkVOREhEUgoKFB4AKDI8gEZQWv9kbnjI";

  static std::string Request(const std::string& messages, size_t limit = 16) {
    return "{\"model\":\"fixture-text\",\"stream\":true,\"stream_options\":{"
           "\"include_usage\":true},\"max_tokens\":" +
           std::to_string(limit) + ",\"messages\":[" + messages + "]}";
  }

  static std::string Content(const std::string& response) {
    EXPECT_EQ(response.find("HTTP/1.1 200"), 0u) << response;
    EXPECT_NE(response.find("data: [DONE]"), std::string::npos) << response;
    std::string result;
    const std::string marker = "\"content\":\"";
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

  void CheckScheduledResponses(loom_service_text_schedule_mode_t mode) {
    Start(3, mode);
    const std::vector<std::string> prompts = {"abxa", "abxabba", "xab"};
    std::vector<int> clients;
    for (size_t i = 0; i < prompts.size(); ++i) {
      clients.push_back(
          Send(Request(Message("user", prompts[i]), 4),
               "X-Loom-Session: row" + std::to_string(i) + "\r\n"));
    }
    for (size_t i = 0; i < clients.size(); ++i) {
      const std::string first = Content(Read(clients[i]));
      EXPECT_EQ(first, Oracle::Complete(prompts[i], 4));
      const std::string next = Request(Message("user", prompts[i]) + "," +
                                           Message("assistant", first) + "," +
                                           Message("user", "bax"),
                                       4);
      EXPECT_EQ(Content(Read(Send(
                    next, "X-Loom-Session: row" + std::to_string(i) + "\r\n"))),
                Oracle::Complete(prompts[i] + first + "#bax", 4));
    }
    const auto log =
        Read(Send("", "X-Loom-Model: fixture-text\r\n", "/logz", "GET"));
    EXPECT_NE(log.find(R"("scheduled_tokens":)"), std::string::npos) << log;
  }

  using Topics = std::map<std::string, std::map<std::string, uint64_t>>;
  static Topics Sample(const loom_serve_service_t& interface);

  void Observe(const loom_serve_service_t& interface) {
    const loom_runtime_wake_callback_t observer = {
        [](void* payload) {
          iree_notification_post(static_cast<iree_notification_t*>(payload),
                                 IREE_ALL_WAITERS);
        },
        loom_serve_http_server_notification(server_),
    };
    loom_runtime_device_group_set_observer(group_, observer);
    interface.runtime.vtable->set_observer(interface.runtime.self, observer);
  }

  void Accept(int client, const loom_serve_service_t& interface,
              loom_serve_http_claim_t** out_connection) {
    ASSERT_FALSE(HasFatalFailure());
    const loom_serve_http_request_t* request = nullptr;
    IREE_ASSERT_OK(http_.TakeRequest(client, out_connection, &request));
    interface.http.accept(interface.http.self, *out_connection, 0);
  }

  void AcceptLoopback(const loom_serve_service_t& interface,
                      loom_serve_http_claim_t** out_connection) {
    auto* notification = loom_serve_http_server_notification(server_);
    for (;;) {
      const auto ticket = iree_notification_prepare_wait(notification);
      auto* connection = loom_serve_http_server_take_request(server_);
      if (connection) {
        iree_notification_cancel_wait(notification);
        *out_connection = connection;
        interface.http.accept(interface.http.self, connection, 0);
        return;
      }
      iree_notification_commit_wait(notification, ticket, IREE_DURATION_ZERO,
                                    IREE_TIME_INFINITE_FUTURE);
    }
  }

  template <typename Predicate>
  void AdvanceUntil(const loom_serve_service_t& interface, Predicate ready,
                    loom_runtime_service_flags_t flags = 0) {
    auto* notification = loom_serve_http_server_notification(server_);
    while (!ready()) {
      const auto ticket = iree_notification_prepare_wait(notification);
      IREE_ASSERT_OK(loom_runtime_device_group_advance(group_));
      bool progress = false;
      IREE_ASSERT_OK(interface.runtime.vtable->advance(interface.runtime.self,
                                                       flags, &progress));
      if (ready() || progress) {
        iree_notification_cancel_wait(notification);
      } else {
        iree_notification_commit_wait(notification, ticket, IREE_DURATION_ZERO,
                                      IREE_TIME_INFINITE_FUTURE);
      }
    }
  }

  enum class OverlapAction { kComplete, kDisconnect, kStop };

  void CheckOutputBackpressure(OverlapAction action) {
    Start();
    StalledClient stalled;
    ASSERT_NO_FATAL_FAILURE(
        stalled.Send(server_, Request(Message("user", "abxa"), 4)));
    const std::string held_state =
        R"("phase":"idle","queued_requests":0,"active_requests":1)";
    WaitModelState("fixture-text", held_state);
    auto expect_counts = [&](uint64_t completed, uint64_t cancelled,
                             uint64_t outputs) {
      const std::string metrics = Read(Send("", "", "/metrics", "GET"));
      for (const auto& [name, value] :
           std::vector<std::pair<std::string, uint64_t>>{
               {"completed", completed},
               {"cancelled", cancelled},
               {"failed", 0},
               {"output_tokens", outputs}}) {
        EXPECT_NE(metrics.find("\nloom_serve_server_" + name + "_total " +
                               std::to_string(value) + "\n"),
                  std::string::npos)
            << metrics;
      }
      return metrics;
    };
    // The initial SSE header occupies the single carrier slot. The model can
    // still fill its one row packet, but cannot generate unbounded output.
    const auto held = expect_counts(0, 0, 1);
    EXPECT_NE(held.find("field=\"backpressured_rows\",unit=\"requests\"} 1\n"),
              std::string::npos);
    EXPECT_EQ(held.find("topic=\"text_cohort\""), std::string::npos);
    EXPECT_EQ(held.find("topic=\"text_work_wait\""), std::string::npos);
    const auto active =
        Read(Send("", "X-Loom-Model: fixture-text\r\n", "/v1/requests", "GET"));
    EXPECT_NE(active.find(R"("data":[{"id":1,"phase":"active","session":1,)"),
              std::string::npos)
        << active;
    EXPECT_NE(active.find(R"("output_tokens":1,)"), std::string::npos);
    EXPECT_NE(
        active.find(
            R"("prompt":{"total_tokens":4,"cached_tokens":0,"processed_tokens":4})"),
        std::string::npos)
        << active;
    const auto sessions =
        Read(Send("", "X-Loom-Model: fixture-text\r\n", "/v1/sessions", "GET"));
    EXPECT_NE(sessions.find(R"("name":"stalled","request":1,"storage":"row",)"),
              std::string::npos)
        << sessions;
    const std::string prompt = "baxab";
    const std::string first = Content(Read(
        Send(Request(Message("user", prompt), 2), "X-Loom-Session: peer\r\n")));
    EXPECT_EQ(first, Oracle::Complete(prompt, 2));
    const std::string followup = Read(Send(
        Request(Message("user", prompt) + "," + Message("assistant", first) +
                    "," + Message("user", "b"),
                2),
        "X-Loom-Session: peer\r\n"));
    EXPECT_EQ(Content(followup), Oracle::Complete(prompt + first + "#b", 2));
    EXPECT_NE(followup.find(R"("cached_tokens":6)"), std::string::npos);
    EXPECT_EQ(Content(Read(Send(Request(Message("user", "abxa"), 2),
                                "X-Loom-Session: third\r\n"))),
              Oracle::Complete("abxa", 2));
    WaitModelState("fixture-text", held_state);
    // All six new outputs belong to the independent TCP peers. The held row
    // has not advanced while they execute, retire and retain their histories.
    expect_counts(3, 0, 7);

    if (action == OverlapAction::kStop) {
      loom_serve_http_server_request_stop(server_);
      IREE_EXPECT_OK(http_.Join());
      ASSERT_NO_FATAL_FAILURE(stalled.Close());
      // The service releases unused reservations; the outer model owner still
      // owns consumed row storage until its own retirement.
      EXPECT_EQ(loom_serve_text_model_pool_usage(model_).pending, 0u);
      IREE_ASSERT_OK(loom_serve_text_model_free(model_));
      model_ = nullptr;
      return;
    }
    std::string continuation;
    if (action == OverlapAction::kComplete) {
      const std::string response = Content(stalled.Read());
      EXPECT_EQ(response, Oracle::Complete("abxa", 4));
      continuation = Message("user", "abxa") + "," +
                     Message("assistant", response) + "," +
                     Message("user", "b");
    }
    ASSERT_NO_FATAL_FAILURE(stalled.Close());
    WaitModelState("fixture-text",
                   R"("phase":"idle","queued_requests":0,"active_requests":0)");
    expect_counts(action == OverlapAction::kComplete ? 4 : 3,
                  action == OverlapAction::kDisconnect ? 1 : 0,
                  action == OverlapAction::kComplete ? 10 : 7);
    const bool retained = action == OverlapAction::kComplete;
    const std::string response =
        Read(Send(Request(retained ? continuation : Message("user", "abxa"), 2),
                  "X-Loom-Session: stalled\r\n"));
    EXPECT_EQ(
        Content(response),
        Oracle::Complete(
            retained ? "abxa" + Oracle::Complete("abxa", 4) + "#b" : "abxa",
            2));
    EXPECT_NE(response.find(retained ? R"("cached_tokens":7)"
                                     : R"("cached_tokens":0)"),
              std::string::npos);
  }

  void CheckPreparationOverlap(
      OverlapAction action, const std::string& second_prompt = "baxab",
      iree_status_code_t expected_diagnostic = IREE_STATUS_OK) {
    auto options = ServiceOptions();
    loom_serve_text_service_t* value = nullptr;
    IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                    host_allocator_, &value));
    auto destroy = [](loom_serve_text_service_t* service) {
      loom_serve_text_service_free(service, IREE_STATUS_OK);
    };
    std::unique_ptr<loom_serve_text_service_t, decltype(destroy)> service(
        value, destroy);
    const auto interface = loom_serve_text_service_interface(value);
    auto* notification = loom_serve_http_server_notification(server_);
    Observe(interface);
    const std::string first_prompt = "abxabbax";
    const int first = Send(Request(Message("user", first_prompt), 4),
                           "X-Loom-Session: first\r\n");
    loom_serve_http_claim_t* connection = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(first, interface, &connection));
    EXPECT_FALSE(interface.runtime.vtable->is_pending(interface.runtime.self));
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
        interface,
        [&] {
          return std::string(
                     interface.snapshot(interface.runtime.self).phase) ==
                 "execute";
        },
        0));
    // Keep the first accepted epoch owned even if the hardware has already
    // signaled readiness. The second prompt must acquire a separate CPU borrow
    // before the owner consumes that epoch; no timing or queue FIFO is assumed.
    const int second = Send(Request(Message("user", second_prompt), 4),
                            "X-Loom-Session: second\r\n");
    ASSERT_NO_FATAL_FAILURE(Accept(second, interface, &connection));
    EXPECT_EQ(interface.telemetry.counters->batches, 0u);
    EXPECT_EQ(interface.snapshot(interface.runtime.self).queued_requests, 1u);
    bool progress = false;
    IREE_ASSERT_OK(interface.runtime.vtable->advance(interface.runtime.self, 0,
                                                     &progress));
    EXPECT_TRUE(progress);
    EXPECT_EQ(interface.telemetry.counters->batches, 0u);
    // Metadata stays owner-readable while preparation borrows the second
    // prompt and the device still owns the first epoch's rows.
    const auto topics = Sample(interface);
    EXPECT_EQ(topics.at("text_cohort").at("epoch"), 1u);
    EXPECT_TRUE(topics.count("text_device_epoch"));
    EXPECT_TRUE(topics.count("text_cpu_prepare"));
    loom_service_request_snapshot_t queued_snapshot = {};
    ASSERT_TRUE(interface.inspection.request_at(interface.runtime.self, 0,
                                                &queued_snapshot));
    EXPECT_EQ(queued_snapshot.id, 2u);
    EXPECT_STREQ(queued_snapshot.phase, "queued");
    uint64_t active_requests = 0;
    for (iree_host_size_t i = 1;; ++i) {
      loom_service_request_snapshot_t snapshot = {};
      if (!interface.inspection.request_at(interface.runtime.self, i,
                                           &snapshot)) {
        break;
      }
      if (!snapshot.id) {
        continue;
      }
      ++active_requests;
      EXPECT_EQ(snapshot.id, 1u);
      EXPECT_EQ(snapshot.session, 1u);
      EXPECT_EQ(snapshot.counters.batches, 0u);
      EXPECT_EQ(snapshot.prompt.total_tokens, first_prompt.size());
      EXPECT_EQ(snapshot.prompt.cached_tokens, 0u);
      EXPECT_EQ(snapshot.prompt.processed_tokens, 0u);
    }
    EXPECT_EQ(active_requests, 1u);
    if (action == OverlapAction::kDisconnect) {
      const linger reset = {1, 0};
      ASSERT_EQ(
          setsockopt(second, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)), 0);
      ASSERT_EQ(close(second), 0);
      iree_notification_await(
          notification,
          [](void* self) {
            return !loom_serve_http_claim_is_open(
                static_cast<loom_serve_http_claim_t*>(self));
          },
          connection, iree_infinite_timeout());
    }
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
        interface,
        [&] {
          return !interface.runtime.vtable->is_pending(
                     interface.runtime.self) &&
                 !interface.runtime.vtable->is_active(interface.runtime.self) &&
                 !interface.snapshot(interface.runtime.self).queued_requests;
        },
        action == OverlapAction::kStop ? LOOM_RUNTIME_SERVICE_FLAG_STOPPING
                                       : 0));
    EXPECT_EQ(interface.telemetry.counters->requests, 2u);
    EXPECT_EQ(interface.telemetry.counters->failed, 0u);
    EXPECT_EQ(interface.telemetry.counters->rejected, 0u);
    if (action == OverlapAction::kStop) {
      EXPECT_EQ(interface.telemetry.counters->cancelled, 2u);
      EXPECT_EQ(Read(first, /*allow_empty=*/true).find("data: [DONE]"),
                std::string::npos);
      EXPECT_TRUE(Read(second, /*allow_empty=*/true).empty());
    } else {
      EXPECT_EQ(Content(Read(first)), Oracle::Complete(first_prompt, 4));
      EXPECT_EQ(interface.telemetry.counters->completed,
                action == OverlapAction::kComplete ? 2u : 1u);
      if (action == OverlapAction::kDisconnect) {
        EXPECT_EQ(interface.telemetry.counters->cancelled, 1u);
      } else {
        EXPECT_EQ(Content(Read(second)), Oracle::Complete(second_prompt, 4));
      }
    }
    uint64_t cursor = 0;
    uint64_t prepared = UINT64_MAX, first_epoch = UINT64_MAX;
    size_t diagnostics = 0;
    const auto head =
        loom_runtime_telemetry_stream_head(interface.telemetry.stream);
    while (cursor < head) {
      loom_runtime_telemetry_record_t record;
      ASSERT_EQ(loom_runtime_telemetry_stream_read(interface.telemetry.stream,
                                                   &cursor, &record),
                LOOM_RUNTIME_TELEMETRY_READ_RECORD);
      if (record.event == &LOOM_SERVICE_TELEMETRY_ERROR) {
        ++diagnostics;
        EXPECT_EQ(record.request, queued_snapshot.id);
        loom_service_telemetry_diagnostic_t diagnostic;
        std::memcpy(&diagnostic, record.data.words, sizeof(diagnostic));
        EXPECT_EQ(diagnostic.code, expected_diagnostic);
        EXPECT_GT(diagnostic.length, 0u);
      } else if (record.event == &LOOM_SERVICE_TEXT_PREPARED &&
                 record.request == queued_snapshot.id) {
        prepared = cursor;
      } else if (record.event == &LOOM_SERVICE_TEXT_EPOCH) {
        first_epoch = std::min(first_epoch, cursor);
      }
    }
    EXPECT_EQ(diagnostics, expected_diagnostic == IREE_STATUS_OK ? 0u : 1u);
    if (action == OverlapAction::kComplete) {
      ASSERT_NE(first_epoch, UINT64_MAX);
      EXPECT_LT(prepared, first_epoch);
    }
    interface.runtime.vtable->set_observer(interface.runtime.self, {});
  }

  void CheckRetentionCancellation(OverlapAction action) {
    auto options = ServiceOptions();
    options.session_cache_capacity = 1;
    loom_serve_text_service_t* value = nullptr;
    IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                    host_allocator_, &value));
    auto destroy = [](loom_serve_text_service_t* service) {
      loom_serve_text_service_free(service, IREE_STATUS_OK);
    };
    std::unique_ptr<loom_serve_text_service_t, decltype(destroy)> service(
        value, destroy);
    const auto interface = loom_serve_text_service_interface(value);
    auto* notification = loom_serve_http_server_notification(server_);
    Observe(interface);
    auto idle = [&] {
      return !interface.runtime.vtable->is_pending(interface.runtime.self) &&
             !interface.runtime.vtable->is_active(interface.runtime.self) &&
             !interface.snapshot(interface.runtime.self).queued_requests;
    };
    loom_serve_http_claim_t* connection = nullptr;
    const auto first = Oracle::Complete("abxa", 2);
    for (size_t i = 0; i < 4; ++i) {
      const int client =
          Send(Request(Message("user", "abxa"), 2),
               "X-Loom-Session: conversation" + std::to_string(i) + "\r\n");
      ASSERT_NO_FATAL_FAILURE(Accept(client, interface, &connection));
      ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, idle));
      EXPECT_EQ(Content(Read(client)), first);
    }
    const int replacement = Send(Request(Message("user", "bax"), 2),
                                 "X-Loom-Session: replacement\r\n");
    ASSERT_NO_FATAL_FAILURE(Accept(replacement, interface, &connection));
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
        interface,
        [&] {
          return std::string(
                     interface.snapshot(interface.runtime.self).phase) ==
                 "retain";
        },
        0));
    // Pin submission has accepted ownership, even if hardware has already
    // signaled it. Cancellation happens before the owner consumes readiness.
    if (action == OverlapAction::kDisconnect) {
      const linger reset = {1, 0};
      ASSERT_EQ(
          setsockopt(replacement, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)),
          0);
      ASSERT_EQ(close(replacement), 0);
      iree_notification_await(
          notification,
          [](void* self) {
            return !loom_serve_http_claim_is_open(
                static_cast<loom_serve_http_claim_t*>(self));
          },
          connection, iree_infinite_timeout());
    }
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
        interface, idle,
        action == OverlapAction::kStop ? LOOM_RUNTIME_SERVICE_FLAG_STOPPING
                                       : 0));
    EXPECT_EQ(interface.telemetry.counters->cancelled, 1u);
    if (action == OverlapAction::kStop) {
      EXPECT_TRUE(Read(replacement, /*allow_empty=*/true).empty());
    } else {
      const int resumed = Send(
          Request(Message("user", "abxa") + "," + Message("assistant", first) +
                      "," + Message("user", "b"),
                  2),
          "X-Loom-Session: conversation0\r\n");
      ASSERT_NO_FATAL_FAILURE(Accept(resumed, interface, &connection));
      ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, idle));
      const auto response = Read(resumed);
      EXPECT_EQ(Content(response), Oracle::Complete("abxa" + first + "#b", 2));
      EXPECT_NE(response.find("\"cached_tokens\":5}"), std::string::npos);
      EXPECT_EQ(interface.telemetry.counters->completed, 5u);
    }
    interface.runtime.vtable->set_observer(interface.runtime.self, {});
  }

  // Shared allocator for all production owners.
  const iree_allocator_t host_allocator_ = iree_allocator_system();
  // External source package path.
  std::string directory_;
  // Real BPE tokenizer asset.
  std::string tokenizer_;
  // Tiny generated checkpoint owned by the test runner's temp directory.
  std::string weights_;
  // Borrowed process-wide task/JIT owner outliving every test model.
  loom_runtime_host_t* host_ = nullptr;
  // Borrowed process-wide application group enclosing all test models.
  loom_runtime_device_group_t* group_ = nullptr;
  // Borrowed device record within the process-wide application group.
  loom_runtime_device_t* device_ = nullptr;
  // Explicit storage owner selected independently from execution placement.
  loom_runtime_pool_t* storage_owner_ = nullptr;
  // Actual source-defined text model, with no native mock implementation.
  loom_serve_text_model_t* model_ = nullptr;
  // Real loopback HTTP carrier.
  loom_serve_http_server_t* server_ = nullptr;
  // Independent binding borrowing the HTTP owner and shared host pool.
  loom_serve_http_listener_t* listener_ = nullptr;
  // HTTP readiness and optional outer owner, joined before model destruction.
  loom_serve::testing::HttpHarness http_;
};

class TextFailingAllocator {
 public:
  TextFailingAllocator() : owner_(std::this_thread::get_id()) {}

  iree_allocator_t allocator() { return {this, Control}; }

  void FailNextOwnerAllocation() { fail_owner_ = true; }
  size_t worker_allocations() const { return worker_allocations_.load(); }
  void FailWorkerAllocation(size_t ordinal) {
    fail_worker_at_ = worker_allocations() + ordinal;
  }
  bool armed() const {
    return fail_owner_ || fail_worker_at_.load() > worker_allocations();
  }

 private:
  bool ShouldFail() {
    if (std::this_thread::get_id() == owner_) {
      return std::exchange(fail_owner_, false);
    }
    return ++worker_allocations_ == fail_worker_at_.load();
  }

  static iree_status_t Control(void* self, iree_allocator_command_t command,
                               const void* parameters, void** inout_pointer) {
    auto* allocator = static_cast<TextFailingAllocator*>(self);
    const bool allocating = command == IREE_ALLOCATOR_COMMAND_MALLOC ||
                            command == IREE_ALLOCATOR_COMMAND_CALLOC ||
                            command == IREE_ALLOCATOR_COMMAND_REALLOC;
    if (allocating && allocator->ShouldFail()) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "text response allocation witness");
    }
    return allocator->delegate_.ctl(allocator->delegate_.self, command,
                                    parameters, inout_pointer);
  }

  // Serialized service owner selected by the test fixture.
  std::thread::id owner_;
  // Touched only on the serialized owner thread.
  bool fail_owner_ = false;
  // Cumulative allocation attempts outside that owner.
  std::atomic<size_t> worker_allocations_{0};
  // Absolute worker allocation to refuse once, or zero for none.
  std::atomic<size_t> fail_worker_at_{0};
  // Real storage owner for every allocation not selected by the witness.
  iree_allocator_t delegate_ = iree_allocator_system();
};

// With no preallocated prefix slab, the serialized reply submission makes
// exactly one carrier allocation. The listener and its accepted connections
// use a separate allocator from the model, encoder, and service.
class TextSendFailureServiceTest : public SourceTextServiceTest {
 protected:
  void SetUp() override {
    auto options = loom_serve_http_listener_options_default();
    options.send.generated_prefix_capacity = 0;
    SetUpWithListener(options, send_allocator_.allocator());
  }

  // Remains live until the base fixture joins all carrier callbacks.
  TextFailingAllocator send_allocator_;
};

class TextReplyServiceTest
    : public TextSendFailureServiceTest,
      public ::testing::WithParamInterface<loom_serve_text_history_mode_t> {
 protected:
  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(TextSendFailureServiceTest::SetUp());
    auto options = ServiceOptions();
    options.history_mode = GetParam();
    IREE_ASSERT_OK(loom_serve_text_service_allocate(
        model_, &options, nullptr, service_allocator_.allocator(), &service_));
    interface_ = loom_serve_text_service_interface(service_);
    Observe(interface_);
  }

  void TearDown() override {
    if (service_) {
      interface_.runtime.vtable->set_observer(interface_.runtime.self, {});
      loom_serve_text_service_free(service_, IREE_STATUS_OK);
    }
    TextSendFailureServiceTest::TearDown();
  }

  void Drain() {
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
      return !interface_.runtime.vtable->is_pending(interface_.runtime.self) &&
             !interface_.runtime.vtable->is_active(interface_.runtime.self) &&
             !interface_.snapshot(interface_.runtime.self).queued_requests;
    }));
  }

  void Dispatch(int client, bool refuse_send = false) {
    loom_serve_http_claim_t* claim = nullptr;
    const auto before = *interface_.telemetry.counters;
    if (refuse_send) {
      send_allocator_.FailNextOwnerAllocation();
    }
    ASSERT_NO_FATAL_FAILURE(Accept(client, interface_, &claim));
    ASSERT_NO_FATAL_FAILURE(Drain());
    EXPECT_EQ(interface_.telemetry.counters->requests, before.requests + 1);
    if (refuse_send) {
      ASSERT_FALSE(send_allocator_.armed());
      EXPECT_TRUE(Read(client, /*allow_empty=*/true).empty());
      EXPECT_EQ(interface_.telemetry.counters->failed, before.failed + 1);
      EXPECT_EQ(interface_.telemetry.counters->rejected, before.rejected);
      EXPECT_EQ(interface_.telemetry.counters->cancelled, before.cancelled);
      EXPECT_EQ(interface_.telemetry.counters->completed, before.completed);
    }
  }

  // Separate from both the model and the listener's send allocations.
  TextFailingAllocator service_allocator_;
  // The service owner serializes admission and the actual send.
  loom_serve_text_service_t* service_ = nullptr;
  // The observer and counters are borrowed through service retirement.
  loom_serve_service_t interface_ = {};
};

// Source-service fixture whose model is created by the registration owner.
class RegisteredSourceTextServiceTest : public SourceTextServiceTest {
 protected:
  bool NeedsStandaloneModel() const override { return false; }
};

}  // namespace loom_serve::testing::text

#endif  // LOOM_SERVE_SERVICE_TEXT_SERVICE_TEST_FIXTURE_H_
