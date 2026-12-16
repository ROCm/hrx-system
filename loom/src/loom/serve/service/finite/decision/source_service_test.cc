// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "iree/async/proactor.h"
#include "iree/base/internal/json.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/testing/application.h"
#include "loom/serve/server/resources.h"
#include "loom/serve/server/router.h"
#include "loom/serve/service/finite/http.h"
#include "loom/serve/testing/failing_allocator.h"
#include "loom/serve/testing/http_harness.h"
#include "loom/serve/testing/model.h"
#include "loom/serve/testing/package.h"
#include "loom/serve/transport/http/listener.h"
#include "loom/service/finite/call.h"
#include "loom/service/finite/decision/protocol.h"
#include "loom/service/finite/embedding/protocol.h"
#include "loom/service/finite/model.h"
#include "loom/service/finite/service.h"
#include "loom/service/outcome.h"
#include "loom/service/telemetry/testing.h"

namespace {

class SourceDecisionServiceTest : public ::testing::Test {
 protected:
  void CreateModel(const char* source, loom_service_finite_model_t** output) {
    const std::string file = source;
    const std::string directory = file.substr(0, file.find_last_of('/'));
    loom_serve::testing::ModelDocument document;
    IREE_ASSERT_OK(document.Load(directory + "/model.json"));
    const loom_service_finite_model_options_t options = {
        .sources = document.value().sources,
        .asset_directory = IREE_SV("."),
        .options = IREE_SV("{\"batch_units\":64}"),
    };
    IREE_ASSERT_OK(loom_service_finite_model_allocate(
        device_, storage_owner_, &options, host_allocator_, output));
  }
  void SetUp() override {
    const char* model_source = std::getenv("LOOM_SERVE_TEST_MODEL_SOURCE");
    const char* embedding_source =
        std::getenv("LOOM_SERVE_TEST_EMBEDDING_SOURCE");
    ASSERT_NE(model_source, nullptr);
    ASSERT_NE(embedding_source, nullptr);
    model_source_ = model_source;
    embedding_source_ = embedding_source;
    iree_notification_initialize(&notification_);
    const auto application_options =
        loom_runtime_test_application_options_default();
    loom_runtime_test_application_t* application = nullptr;
    IREE_ASSERT_OK(loom_runtime_test_application_acquire(
        &application_options, host_allocator_, &application));
    host_ = loom_runtime_test_application_host(application);
    resources_.device_group =
        loom_runtime_test_application_device_group(application);
    device_ = loom_runtime_test_application_device_at(application, 0);
    storage_owner_ = loom_runtime_device_group_pool_at(
        loom_runtime_test_application_device_group(application), 0);
    ASSERT_NO_FATAL_FAILURE(CreateModel(model_source_.c_str(), &models_[0]));
    const loom_service_finite_service_options_t service_options = {
        .protocol = loom_service_decision_protocol(),
        .name = IREE_SV("decisions"),
        .capacity = 16,
        .variant_capacity = 16,
        .diagnostic_sink = {Observe, this},
    };
    IREE_ASSERT_OK(loom_service_finite_service_allocate(
        host_, loom_service_finite_model_generator(models_[0]),
        &service_options, host_allocator_, &services_[0]));
    interfaces_[0] = loom_serve_finite_http_interface(services_[0]);
    const loom_runtime_wake_callback_t observer = {
        [](void* self) {
          auto* test = static_cast<SourceDecisionServiceTest*>(self);
          test->wakes_.fetch_add(1);
          iree_notification_post(&test->notification_, IREE_ALL_WAITERS);
        },
        this};
    interfaces_[0].runtime.vtable->set_observer(interfaces_[0].runtime.self,
                                                observer);
    loom_runtime_device_group_set_observer(resources_.device_group, observer);
    auto http_options = loom_serve_http_server_options_default();
    IREE_ASSERT_OK(loom_serve_http_server_allocate(
        loom_runtime_host_proactor_pool(host_), &http_options, host_allocator_,
        &server_));
    auto listener_options = loom_serve_http_listener_options_default();
    listener_options.address = IREE_SV("127.0.0.1:0");
    listener_options.send.generated_prefix_capacity = 0;
    IREE_ASSERT_OK(loom_serve_http_listener_allocate(
        server_, &listener_options, send_allocator_.allocator(), &listener_));
    IREE_ASSERT_OK(http_.Initialize(server_, listener_));
  }
  void TearDown() override {
    if (http_.joinable()) {
      loom_serve_http_server_request_stop(server_);
      IREE_EXPECT_OK(http_.Join());
    }
    for (size_t i = 0; i < 2; ++i) {
      if (services_[i]) {
        interfaces_[i].runtime.vtable->set_observer(interfaces_[i].runtime.self,
                                                    {});
        loom_service_finite_service_free(services_[i]);
      }
    }
    IREE_EXPECT_OK(loom_serve_http_listener_free(listener_));
    loom_serve_http_server_free(server_);
    for (auto* model : models_) {
      IREE_EXPECT_OK(loom_service_finite_model_free(model));
    }
    loom_runtime_device_group_set_observer(resources_.device_group, {});
    iree_notification_deinitialize(&notification_);
  }
  int Send(const std::string& body, const char* target = "/v1/systemone",
           const char* method = "POST",
           const char* content_type = "application/json") {
    if (http_.failed() || HasFatalFailure()) {
      return -1;
    }
    std::string request =
        std::string(method) + " " + target + " HTTP/1.1\r\nHost: local\r\n";
    if (content_type) {
      request += std::string("Content-Type: ") + content_type + "\r\n";
    }
    request +=
        "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    int client = -1;
    [&] { IREE_ASSERT_OK(http_.Send(request, &client)); }();
    return client;
  }
  std::string Read(int client) {
    std::string response;
    if (http_.failed() || HasFatalFailure()) {
      if (client >= 0) {
        EXPECT_EQ(close(client), 0);
      }
      return response;
    }
    [&] {
      IREE_ASSERT_OK(http_.Read(client, /*allow_empty=*/false, &response));
    }();
    return response;
  }
  void Accept(int client, loom_serve_http_claim_t** out_connection = nullptr) {
    ASSERT_FALSE(HasFatalFailure());
    const loom_serve_http_request_t* request = nullptr;
    loom_serve_http_claim_t* connection = nullptr;
    IREE_ASSERT_OK(http_.TakeRequest(client, &connection, &request));
    interfaces_[0].http.accept(interfaces_[0].http.self, connection, 0);
    if (out_connection) {
      *out_connection = connection;
    }
  }
  bool Step() {
    const uint64_t previous = wakes_.load();
    IREE_EXPECT_OK(loom_runtime_device_group_advance(resources_.device_group));
    bool progress = false;
    IREE_EXPECT_OK(interfaces_[0].runtime.vtable->advance(
        interfaces_[0].runtime.self, 0, &progress));
    if (interfaces_[0].runtime.vtable->is_active(interfaces_[0].runtime.self) ||
        loom_runtime_device_group_is_pending(resources_.device_group)) {
      struct loom_serve_test_decision_wait_t {
        // Shared release generation.
        std::atomic<uint64_t>* wakes;
        // Last observed generation before this owner turn.
        uint64_t previous;
      } wait{&wakes_, previous};
      iree_notification_await(
          &notification_,
          [](void* data) {
            const auto* wait =
                static_cast<loom_serve_test_decision_wait_t*>(data);
            return wait->wakes->load() > wait->previous;
          },
          &wait, iree_infinite_timeout());
      return true;
    }
    // A completion can publish a wake during advance after admission deferred.
    // Consume it with another owner turn before declaring the drain complete.
    return progress || wakes_.load() > previous;
  }
  void Drain() {
    while (Step()) {
    }
  }
  void StartRouter() {
    ASSERT_NO_FATAL_FAILURE(
        CreateModel(embedding_source_.c_str(), &models_[1]));
    const loom_service_finite_service_options_t service_options = {
        .protocol = loom_service_embedding_protocol(),
        .name = IREE_SV("vectors"),
        .capacity = 16,
        .variant_capacity = 16,
    };
    IREE_ASSERT_OK(loom_service_finite_service_allocate(
        host_, loom_service_finite_model_generator(models_[1]),
        &service_options, host_allocator_, &services_[1]));
    interfaces_[1] = loom_serve_finite_http_interface(services_[1]);
    interfaces_[0].runtime.vtable->set_observer(interfaces_[0].runtime.self,
                                                {});
    loom_runtime_device_group_set_observer(resources_.device_group, {});
    http_.Start([this]() -> iree_status_t {
      loom_serve_registry_t* registry = nullptr;
      IREE_RETURN_IF_ERROR(loom_serve_registry_allocate(
          2, interfaces_, 0, {}, host_allocator_, &registry));
      iree_status_t status = loom_serve_router_run(
          loom_runtime_host_executor(host_), server_, registry,
          {
              .request_quota = 16,
              .holding_capacity = 8,
              .resources = resources_,
          },
          host_allocator_);
      return iree_status_join(status, loom_serve_registry_free(registry));
    });
  }
  struct Diagnostic {
    // Correlation with the model's public history.
    uint64_t stream_ordinal;
    // Serial from the service owner.
    uint64_t request;
    // Whether the send failed after a deliberate or successful decision.
    bool delivery_is_primary;
    // Public reason independent of the private input.
    std::string summary;
    // Printable work cause retained by the host.
    std::string work;
    // Independent error constructing or submitting the response.
    std::string delivery;
  };

  static void Observe(void* self,
                      const loom_service_request_diagnostic_t* diagnostic) {
    auto& test = *static_cast<SourceDecisionServiceTest*>(self);
    EXPECT_TRUE(
        iree_string_view_equal(diagnostic->model, IREE_SV("decisions")));
    const auto summary = diagnostic->work_summary;
    test.diagnostics_.push_back(
        {diagnostic->stream_ordinal, diagnostic->request,
         loom_service_delivery_is_primary(diagnostic->work,
                                          diagnostic->delivery),
         summary.size ? std::string(summary.data, summary.size) : std::string(),
         iree::Status::ToString(diagnostic->work_status),
         iree::Status::ToString(diagnostic->delivery_status)});
  }

  // Private host observations of the decision service.
  std::vector<Diagnostic> diagnostics_;
  // Allocator shared by all test-owned production components.
  const iree_allocator_t host_allocator_ = iree_allocator_system();
  // Source package for the decision model under test.
  std::string model_source_;
  // Independent source package used for cross-modality routing.
  std::string embedding_source_;
  // Real shared CPU/JIT executor and asynchronous I/O owner.
  loom_runtime_host_t* host_ = nullptr;
  // Borrowed application resources progressed by the direct owner or router.
  loom_serve_resources_t resources_ = {};
  // Borrowed device record within the application group.
  loom_runtime_device_t* device_ = nullptr;
  // Explicit storage owner selected independently from execution placement.
  loom_runtime_pool_t* storage_owner_ = nullptr;
  // Independently compiled source models, not mock callbacks.
  loom_service_finite_model_t* models_[2] = {};
  // Bounded modality services borrowing the corresponding models.
  loom_service_finite_service_t* services_[2] = {};
  // Exact production scheduling and routing interfaces.
  loom_serve_service_t interfaces_[2] = {};
  // Faults only the carrier, independently of service and model storage.
  loom_serve::testing::FailingAllocator send_allocator_;
  // Shared HTTP connection and request owner.
  loom_serve_http_server_t* server_ = nullptr;
  // Independent binding borrowing the HTTP owner and shared host pool.
  loom_serve_http_listener_t* listener_ = nullptr;
  // Outer direct-driver readiness, never a worker dependency wait.
  iree_notification_t notification_;
  // Completion/release generation for direct scheduling turns.
  std::atomic<uint64_t> wakes_{0};
  // HTTP readiness and optional outer owner, joined before model destruction.
  loom_serve::testing::HttpHarness http_;
};

const char* const kNoul =
    R"({"model":"decisions","state":"a","questions":{"truth":{"type":"noul","instructions":"???","criteria":{"false":"","true":"x"}}}})";

std::string SemanticResponse(iree_string_view_t response) {
  const std::string text(response.data, response.size);
  const auto timings = text.rfind(R"(,"timings":)");
  EXPECT_NE(timings, std::string::npos) << text;
  return timings == std::string::npos ? text : text.substr(0, timings) + "}";
}

uint64_t TimingInteger(iree_string_view_t response, const char* field) {
  uint64_t result = 0;
  [&] {
    iree_string_view_t timings;
    IREE_ASSERT_OK(
        iree_json_lookup_object_value(response, IREE_SV("timings"), &timings));
    iree_string_view_t value;
    IREE_ASSERT_OK(iree_json_lookup_object_value(
        timings, iree_make_cstring_view(field), &value));
    IREE_ASSERT_OK(iree_json_parse_uint64(value, &result));
  }();
  return result;
}

double TimingDecimal(iree_string_view_t response, const char* field) {
  double result = 0;
  [&] {
    iree_string_view_t timings;
    IREE_ASSERT_OK(
        iree_json_lookup_object_value(response, IREE_SV("timings"), &timings));
    iree_string_view_t value;
    IREE_ASSERT_OK(iree_json_lookup_object_value(
        timings, iree_make_cstring_view(field), &value));
    IREE_ASSERT_OK(iree_json_parse_double(value, &result));
  }();
  return result;
}

void CheckSingleNoulResponse(const std::string& response) {
  SCOPED_TRACE(response);
  ASSERT_EQ(response.find("HTTP/1.1 200"), 0u);
  const size_t separator = response.find("\r\n\r\n");
  ASSERT_NE(separator, std::string::npos);
  iree_string_view_t value = iree_make_string_view(
      response.data() + separator + 4, response.size() - separator - 4);
  for (const char* key : {"answers", "truth", "noul"}) {
    IREE_ASSERT_OK(iree_json_lookup_object_value(
        value, iree_make_cstring_view(key), &value));
  }
  double probability = 0;
  IREE_ASSERT_OK(iree_json_parse_double(value, &probability));
  // Vulkan F32 division permits 2.5 ULP error for normal divisors. At 2/3,
  // one ULP is 2^-24. Exact dyadic cohort probabilities remain wire-checked.
  EXPECT_NEAR(probability, 2.0 / 3.0, 2.5 * 0x1p-24);
}

TEST_F(SourceDecisionServiceTest, PreflightRejectionsHaveOneRequestLifetime) {
  struct Case {
    // Target presented directly to the finite HTTP adapter.
    const char* target;
    // Wire request method.
    const char* method;
    // Header value, or null to omit the header.
    const char* content_type;
    // Exact HTTP status for this preflight rejection.
    const char* status;
    // Exact JSON error message, independent of request contents.
    const char* message;
  };
  const Case cases[] = {
      {"/v1/embeddings", "POST", "application/json", "404 Not Found",
       "unknown finite-result endpoint"},
      {"/v1/systemone", "GET", "application/json", "404 Not Found",
       "unknown finite-result endpoint"},
      {"/v1/systemone", "POST", "text/plain", "415 Unsupported Media Type",
       "Content-Type must be application/json"},
      {"/v1/systemone", "POST", nullptr, "415 Unsupported Media Type",
       "Content-Type must be application/json"},
  };
  for (const auto& test : cases) {
    const int client = Send(kNoul, test.target, test.method, test.content_type);
    ASSERT_NO_FATAL_FAILURE(Accept(client));
    const std::string body = std::string("{\"error\":{\"message\":\"") +
                             test.message +
                             "\",\"type\":\"finite_request_error\"}}";
    EXPECT_EQ(Read(client),
              std::string("HTTP/1.1 ") + test.status +
                  "\r\nContent-Type: application/json\r\nContent-Length: " +
                  std::to_string(body.size()) +
                  "\r\nConnection: close\r\n\r\n" + body);
  }
  const auto& counters = *interfaces_[0].telemetry.counters;
  EXPECT_EQ(counters.requests, IREE_ARRAYSIZE(cases));
  EXPECT_EQ(counters.rejected, IREE_ARRAYSIZE(cases));
  EXPECT_EQ(counters.cancelled, 0u);
  EXPECT_EQ(counters.failed, 0u);
  EXPECT_EQ(counters.batches, 0u);
  EXPECT_FALSE(
      interfaces_[0].runtime.vtable->is_pending(interfaces_[0].runtime.self));

  const int valid =
      Send(kNoul, "/v1/systemone", "POST", "Application/JSON; Charset=UTF-8");
  ASSERT_NO_FATAL_FAILURE(Accept(valid));
  Drain();
  CheckSingleNoulResponse(Read(valid));
  EXPECT_EQ(counters.requests, IREE_ARRAYSIZE(cases) + 1);
  EXPECT_EQ(counters.completed, 1u);
}

TEST_F(SourceDecisionServiceTest, DisconnectedPreflightRejectionRetiresClaim) {
  const int client = Send(kNoul, "/v1/systemone", "POST", "text/plain");
  const loom_serve_http_request_t* request = nullptr;
  loom_serve_http_claim_t* connection = nullptr;
  IREE_ASSERT_OK(http_.TakeRequest(client, &connection, &request));
  const linger reset = {1, 0};
  ASSERT_EQ(setsockopt(client, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)),
            0);
  ASSERT_EQ(close(client), 0);
  iree_notification_await(
      loom_serve_http_server_notification(server_),
      [](void* value) {
        return !loom_serve_http_claim_is_open(
            static_cast<loom_serve_http_claim_t*>(value));
      },
      connection, iree_infinite_timeout());
  interfaces_[0].http.accept(interfaces_[0].http.self, connection, 0);
  const auto& counters = *interfaces_[0].telemetry.counters;
  EXPECT_EQ(counters.requests, 1u);
  EXPECT_EQ(counters.cancelled, 1u);
  EXPECT_EQ(counters.rejected, 0u);
  EXPECT_EQ(counters.failed, 0u);
  EXPECT_FALSE(
      interfaces_[0].runtime.vtable->is_pending(interfaces_[0].runtime.self));
}

TEST_F(SourceDecisionServiceTest, StopDeclinesBeforeTheFirstAdvance) {
  const auto& service = interfaces_[0];
  const auto& counters = *service.telemetry.counters;
  for (bool fail_reply : {false, true}) {
    loom_serve::testing::HttpClient client(Send(kNoul));
    loom_serve_http_claim_t* claim = nullptr;
    const loom_serve_http_request_t* request = nullptr;
    IREE_ASSERT_OK(http_.TakeRequest(client.get(), &claim, &request));
    if (fail_reply) {
      send_allocator_.FailNextOwnerAllocation();
    }
    service.http.accept(service.http.self, claim,
                        LOOM_RUNTIME_SERVICE_FLAG_STOPPING);
    ASSERT_FALSE(service.runtime.vtable->has_requests(service.runtime.self));
    EXPECT_FALSE(send_allocator_.armed());
    std::string response;
    IREE_ASSERT_OK(http_.Read(client.release(), fail_reply, &response));
    if (fail_reply) {
      EXPECT_TRUE(response.empty());
    } else {
      EXPECT_EQ(response.find("HTTP/1.1 503 "), 0u) << response;
      EXPECT_NE(response.find("finite_request_error"), std::string::npos);
    }
  }
  EXPECT_EQ(counters.requests, 2u);
  EXPECT_EQ(counters.rejected, 1u);
  EXPECT_EQ(counters.failed, 1u);
  EXPECT_EQ(counters.batches, 0u);
  loom_service::testing::ExpectRequestHistory(
      service.telemetry.stream, 2, LOOM_SERVICE_TELEMETRY_FAILED,
      IREE_STATUS_RESOURCE_EXHAUSTED, {IREE_STATUS_RESOURCE_EXHAUSTED},
      "finite service is stopping");
  ASSERT_EQ(diagnostics_.size(), 1u);
  EXPECT_EQ(diagnostics_[0].request, 2u);
  EXPECT_TRUE(diagnostics_[0].delivery_is_primary);
  EXPECT_EQ(diagnostics_[0].summary, "finite service is stopping");
  EXPECT_EQ(diagnostics_[0].work, "OK");
  EXPECT_NE(diagnostics_[0].delivery.find("response allocation witness"),
            std::string::npos);
}

TEST_F(SourceDecisionServiceTest, NativePressureRejectsHttpWithoutTakingAJob) {
  using Call = std::unique_ptr<loom_service_finite_call_t,
                               decltype(&loom_service_finite_call_close)>;
  std::vector<Call> calls;
  for (size_t i = 0; i < 16; ++i) {
    iree_string_builder_t body;
    iree_string_builder_initialize(host_allocator_, &body);
    IREE_EXPECT_OK(iree_string_builder_append_cstring(&body, kNoul));
    loom_service_finite_call_t* call = nullptr;
    IREE_EXPECT_OK(loom_service_finite_service_try_open(
        services_[0], &body, LOOM_SERVICE_FINITE_OUTPUT_JSON, &call));
    iree_string_builder_deinitialize(&body);
    calls.emplace_back(call, loom_service_finite_call_close);
    EXPECT_NE(call, nullptr);
  }
  const int client = Send(kNoul);
  ASSERT_NO_FATAL_FAILURE(Accept(client));
  EXPECT_EQ(Read(client),
            "HTTP/1.1 503 Service Unavailable\r\n"
            "Content-Type: application/json\r\nContent-Length: 84\r\n"
            "Connection: close\r\n\r\n"
            "{\"error\":{\"message\":\"finite admission queue is full\","
            "\"type\":\"finite_request_error\"}}");
  EXPECT_EQ(
      interfaces_[0].snapshot(interfaces_[0].runtime.self).queued_requests,
      16u);
  calls.clear();
  Drain();
  const auto& counters = *interfaces_[0].telemetry.counters;
  EXPECT_EQ(counters.requests, 17u);
  EXPECT_EQ(counters.rejected, 1u);
  EXPECT_EQ(counters.cancelled, 16u);
  EXPECT_EQ(counters.batches, 0u);
  const int next = Send(kNoul);
  ASSERT_NO_FATAL_FAILURE(Accept(next));
  Drain();
  CheckSingleNoulResponse(Read(next));
  EXPECT_EQ(counters.completed, 1u);
}

TEST_F(SourceDecisionServiceTest, AdmissionAllocationFailureIsRequestLocal) {
  bool fail_allocation = false;
  const iree_allocator_t allocator = {
      &fail_allocation, [](void* self, iree_allocator_command_t command,
                           const void* parameters, void** pointer) {
        if (command != IREE_ALLOCATOR_COMMAND_FREE &&
            *static_cast<bool*>(self)) {
          return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
        }
        const auto system = iree_allocator_system();
        return system.ctl(system.self, command, parameters, pointer);
      }};
  loom_service_finite_service_t* service = nullptr;
  const loom_service_finite_service_options_t service_options = {
      .protocol = loom_service_decision_protocol(),
      .name = IREE_SV("decisions"),
      .capacity = 1,
      .diagnostic_sink = {Observe, this},
  };
  IREE_ASSERT_OK(loom_service_finite_service_allocate(
      host_, loom_service_finite_model_generator(models_[0]), &service_options,
      allocator, &service));
  std::unique_ptr<loom_service_finite_service_t,
                  decltype(&loom_service_finite_service_free)>
      owner(service, loom_service_finite_service_free);
  const auto http = loom_serve_finite_http_interface(service);
  fail_allocation = true;
  const int client = Send(kNoul);
  const loom_serve_http_request_t* request = nullptr;
  loom_serve_http_claim_t* connection = nullptr;
  IREE_ASSERT_OK(http_.TakeRequest(client, &connection, &request));
  http.http.accept(http.http.self, connection, 0);
  std::string response;
  IREE_ASSERT_OK(http_.Read(client, /*allow_empty=*/true, &response));
  EXPECT_TRUE(response.empty());
  const auto& counters = *http.telemetry.counters;
  EXPECT_EQ(counters.requests, 1u);
  EXPECT_EQ(counters.failed, 1u);
  EXPECT_EQ(counters.rejected, 0u);
  EXPECT_EQ(counters.cancelled, 0u);
  EXPECT_FALSE(http.runtime.vtable->is_pending(http.runtime.self));

  fail_allocation = false;
  const int next = Send(kNoul, "/v1/systemone", "POST", "text/plain");
  IREE_ASSERT_OK(http_.TakeRequest(next, &connection, &request));
  http.http.accept(http.http.self, connection, 0);
  const std::string body =
      "{\"error\":{\"message\":\"Content-Type must be application/json\","
      "\"type\":\"finite_request_error\"}}";
  EXPECT_EQ(Read(next),
            "HTTP/1.1 415 Unsupported Media Type\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" +
                body);
  EXPECT_EQ(counters.requests, 2u);
  EXPECT_EQ(counters.failed, 1u);
  EXPECT_EQ(counters.rejected, 1u);
  EXPECT_EQ(counters.cancelled, 0u);
  EXPECT_FALSE(http.runtime.vtable->is_pending(http.runtime.self));
  ASSERT_EQ(diagnostics_.size(), 1u);
  EXPECT_EQ(diagnostics_[0].request, 1u);
  EXPECT_FALSE(diagnostics_[0].delivery_is_primary);
  EXPECT_EQ(diagnostics_[0].summary, "request admission failed");
  EXPECT_EQ(diagnostics_[0].work, "RESOURCE_EXHAUSTED");
  EXPECT_EQ(diagnostics_[0].delivery, "OK");
}

TEST_F(SourceDecisionServiceTest, RejectedInputAndFailedReplyRemainDistinct) {
  const int client = Send(R"({"private-field":1})");
  ASSERT_NO_FATAL_FAILURE(Accept(client));
  send_allocator_.FailNextOwnerAllocation();
  ASSERT_NO_FATAL_FAILURE(Drain());
  ASSERT_FALSE(send_allocator_.armed());
  std::string response;
  IREE_ASSERT_OK(http_.Read(client, /*allow_empty=*/true, &response));
  EXPECT_TRUE(response.empty());

  loom_service::testing::ExpectRequestHistory(
      interfaces_[0].telemetry.stream, 1, LOOM_SERVICE_TELEMETRY_FAILED,
      IREE_STATUS_RESOURCE_EXHAUSTED,
      {IREE_STATUS_INVALID_ARGUMENT, IREE_STATUS_RESOURCE_EXHAUSTED});
  const int next = Send("{");
  ASSERT_NO_FATAL_FAILURE(Accept(next));
  ASSERT_NO_FATAL_FAILURE(Drain());
  EXPECT_EQ(Read(next).find("HTTP/1.1 422 "), 0u);
  const auto& counters = *interfaces_[0].telemetry.counters;
  EXPECT_EQ(counters.requests, 2u);
  EXPECT_EQ(counters.failed, 1u);
  EXPECT_EQ(counters.rejected, 1u);
  EXPECT_EQ(counters.cancelled, 0u);
  ASSERT_EQ(diagnostics_.size(), 2u);
  const auto identity =
      loom_runtime_telemetry_stream_identity(interfaces_[0].telemetry.stream);
  EXPECT_EQ(diagnostics_[0].stream_ordinal, identity.ordinal);
  EXPECT_EQ(diagnostics_[0].request, 1u);
  EXPECT_TRUE(diagnostics_[0].delivery_is_primary);
  EXPECT_EQ(diagnostics_[0].summary, "request declined");
  EXPECT_NE(diagnostics_[0].work.find("private-field"), std::string::npos);
  EXPECT_NE(diagnostics_[0].delivery.find("response allocation witness"),
            std::string::npos);
  EXPECT_EQ(diagnostics_[1].request, 2u);
  EXPECT_FALSE(diagnostics_[1].delivery_is_primary);
  EXPECT_EQ(diagnostics_[1].delivery, "OK");

  ASSERT_NO_FATAL_FAILURE(StartRouter());
  CheckSingleNoulResponse(Read(Send(kNoul)));
  int observer = -1;
  IREE_ASSERT_OK(
      http_.Send("GET /logz HTTP/1.1\r\nHost: local\r\n"
                 "X-Loom-Model: decisions\r\n\r\n",
                 &observer));
  const auto history = Read(observer);
  EXPECT_NE(history.find("request declined"), std::string::npos);
  EXPECT_NE(history.find("response delivery failed"), std::string::npos);
  EXPECT_EQ(history.find("private-field"), std::string::npos);
  EXPECT_EQ(history.find("response allocation witness"), std::string::npos);
}

TEST_F(SourceDecisionServiceTest,
       JsonDepthLimitDeclinesBeforeModelPreparation) {
  const int client = Send(R"({"questions":)" + std::string(130, '[') + "0" +
                          std::string(130, ']') + "}");
  ASSERT_NO_FATAL_FAILURE(Accept(client));
  ASSERT_NO_FATAL_FAILURE(Drain());
  const auto response = Read(client);
  EXPECT_EQ(response.find("HTTP/1.1 503 "), 0u) << response;
  EXPECT_NE(response.find("finite_request_error"), std::string::npos);
  const auto& counters = *interfaces_[0].telemetry.counters;
  EXPECT_EQ(counters.requests, 1u);
  EXPECT_EQ(counters.failed, 0u);
  EXPECT_EQ(counters.rejected, 1u);
  EXPECT_EQ(counters.batches, 0u);
}

TEST_F(SourceDecisionServiceTest, NativeAndHttpShareOneCohort) {
  iree_string_builder_t body;
  iree_string_builder_initialize(host_allocator_, &body);
  IREE_EXPECT_OK(iree_string_builder_append_cstring(&body, kNoul));
  loom_service_finite_call_t* call = nullptr;
  auto status = loom_service_finite_service_try_open(
      services_[0], &body, LOOM_SERVICE_FINITE_OUTPUT_DEVICE, &call);
  iree_string_builder_deinitialize(&body);
  std::unique_ptr<loom_service_finite_call_t,
                  decltype(&loom_service_finite_call_close)>
      native(call, loom_service_finite_call_close);
  IREE_ASSERT_OK(status);
  ASSERT_NE(native, nullptr);
  const int client = Send(kNoul);
  ASSERT_NO_FATAL_FAILURE(Accept(client));
  while (!loom_service_finite_call_output(native.get()) &&
         !loom_service_finite_call_is_complete(native.get())) {
    ASSERT_TRUE(Step());
  }
  const auto* output = loom_service_finite_call_output(native.get());
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->request_index, 0u);
  EXPECT_EQ(output->row_count, 1u);
  EXPECT_FALSE(loom_service_finite_call_is_complete(native.get()));
  native.reset();
  Drain();
  // Two questions in one source cohort produce .25; independent per-request
  // dispatches would produce 2/3. Removing the native peer must not renumber
  // the surviving HTTP request's reversed physical row.
  const auto response = Read(client);
  EXPECT_EQ(response.find("HTTP/1.1 200"), 0u);
  EXPECT_NE(response.find(R"("truth":{"type":"noul","noul":0.25})"),
            std::string::npos)
      << response;
}

TEST_F(SourceDecisionServiceTest, NativeAndHttpJsonShareResponseContract) {
  iree_string_builder_t body;
  iree_string_builder_initialize(host_allocator_, &body);
  IREE_EXPECT_OK(iree_string_builder_append_cstring(&body, kNoul));
  loom_service_finite_call_t* call = nullptr;
  auto status = loom_service_finite_service_try_open(
      services_[0], &body, LOOM_SERVICE_FINITE_OUTPUT_JSON, &call);
  iree_string_builder_deinitialize(&body);
  std::unique_ptr<loom_service_finite_call_t,
                  decltype(&loom_service_finite_call_close)>
      native(call, loom_service_finite_call_close);
  IREE_ASSERT_OK(status);
  ASSERT_NE(native, nullptr);
  const int client = Send(kNoul);
  ASSERT_NO_FATAL_FAILURE(Accept(client));
  Drain();
  ASSERT_TRUE(loom_service_finite_call_is_complete(native.get()));
  IREE_ASSERT_OK(loom_service_finite_call_status(native.get()));
  const auto http_response = Read(client);
  ASSERT_EQ(http_response.find("HTTP/1.1 200"), 0u);
  const auto separator = http_response.find("\r\n\r\n");
  ASSERT_NE(separator, std::string::npos);
  const auto native_response = loom_service_finite_call_response(native.get());
  const auto http_body =
      iree_make_string_view(http_response.data() + separator + 4,
                            http_response.size() - separator - 4);
  EXPECT_EQ(SemanticResponse(native_response), SemanticResponse(http_body));
  EXPECT_NE(http_response.find(R"("noul":0.25)"), std::string::npos);
  const auto* statistics = loom_service_finite_call_statistics(native.get());
  ASSERT_NE(statistics, nullptr);
  EXPECT_EQ(statistics->batch_count, 1u);
  EXPECT_EQ(statistics->batch_size_sum, 2u);
  EXPECT_EQ(statistics->batch_size_min, 2u);
  EXPECT_EQ(statistics->batch_size_max, 2u);
  EXPECT_EQ(statistics->input_tokens, 0u);
  EXPECT_EQ(statistics->output_rows, 1u);
  EXPECT_EQ(statistics->output_bytes, 8u);
  for (const auto body : {native_response, http_body}) {
    EXPECT_EQ(TimingInteger(body, "batch_n"), 1u);
    EXPECT_EQ(TimingInteger(body, "batch_size_sum"), 2u);
    EXPECT_EQ(TimingInteger(body, "batch_size_min"), 2u);
    EXPECT_EQ(TimingInteger(body, "batch_size_max"), 2u);
    EXPECT_EQ(TimingInteger(body, "input_tokens"), 0u);
    EXPECT_EQ(TimingInteger(body, "output_rows"), 1u);
    EXPECT_EQ(TimingInteger(body, "output_bytes"), 8u);
    for (const char* phase :
         {"queue_ms", "prepare_ms", "specialization_ms", "admission_ms",
          "submission_ms", "completion_wait_ms", "collection_ms",
          "response_encode_ms", "service_ms"}) {
      EXPECT_GE(TimingDecimal(body, phase), 0.0) << phase;
    }
  }
}

TEST_F(SourceDecisionServiceTest, PacksQuestionsAndRetainsResultsAcrossReset) {
  const int a = Send(R"({"model":"decisions","state":"a","questions":{
    "route":{"type":"choice","instructions":"???","criteria":{"z":null,"x":null}},
    "level":{"type":"score","instructions":"???","criteria":["","x"]}
  }})");
  ASSERT_NO_FATAL_FAILURE(Accept(a));
  const int b = Send(kNoul);
  ASSERT_NO_FATAL_FAILURE(Accept(b));
  const int c = Send(kNoul);
  loom_serve_http_claim_t* cancelled = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(c, &cancelled));
  const int bad = Send(
      R"({"model":"decisions","state":"a","questions":{"bad":{"type":"score","instructions":"?","criteria":["one"]}}})");
  ASSERT_NO_FATAL_FAILURE(Accept(bad));
  while (std::strcmp(interfaces_[0].snapshot(interfaces_[0].runtime.self).phase,
                     "running") != 0) {
    ASSERT_TRUE(Step());
  }
  const linger reset = {1, 0};
  ASSERT_EQ(setsockopt(c, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)), 0);
  ASSERT_EQ(close(c), 0);
  iree_notification_await(
      loom_serve_http_server_notification(server_),
      [](void* value) {
        return !loom_serve_http_claim_is_open(
            static_cast<loom_serve_http_claim_t*>(value));
      },
      cancelled, iree_infinite_timeout());
  Drain();
  const std::string first = Read(a);
  EXPECT_EQ(first.find("HTTP/1.1 200"), 0u);
  EXPECT_NE(
      first.find(
          R"("route":{"type":"choice","choice":"z","confidence":0.5,"probabilities":{"z":0.75,"x":0.25}})"),
      std::string::npos);
  EXPECT_NE(
      first.find(
          R"("level":{"type":"score","score":0.75,"legend":{"0":"","1":"x"},"confidence":0.5,"probabilities":{"0":0.25,"1":0.75}})"),
      std::string::npos);
  EXPECT_NE(Read(b).find(R"("truth":{"type":"noul","noul":0.75})"),
            std::string::npos);
  EXPECT_EQ(Read(bad).find("HTTP/1.1 422"), 0u);
  const int next = Send(kNoul);
  ASSERT_NO_FATAL_FAILURE(Accept(next));
  Drain();
  // A single-question cohort produces a different exact oracle distribution.
  // The earlier .75 requires all four questions in one device cohort.
  CheckSingleNoulResponse(Read(next));
}

TEST_F(SourceDecisionServiceTest,
       PreservesWireOrderAndRejectsOversizeSourceInput) {
  for (const char* options : {R"("z":null,"v":null)", R"("v":null,"z":null)"}) {
    const int client = Send(
        std::string(
            R"({"model":"decisions","state":"a","questions":{"tie":{"type":"choice","instructions":"?","criteria":{)") +
        options + "}}}}");
    ASSERT_NO_FATAL_FAILURE(Accept(client));
    Drain();
    const std::string response = Read(client);
    EXPECT_NE(response.find(std::string("\"choice\":\"") + options[1] +
                            "\",\"confidence\":0"),
              std::string::npos);
  }
  std::string options;
  for (size_t i = 0; i < 64; ++i) {
    if (i) {
      options += ",";
    }
    options += "\"o" + std::to_string(i) + "\":null";
  }
  const int huge = Send(
      std::string(
          R"({"model":"decisions","state":"a","questions":{"q":{"type":"choice","instructions":"?","criteria":{)") +
      options + "}}}}");
  ASSERT_NO_FATAL_FAILURE(Accept(huge));
  Drain();
  EXPECT_EQ(Read(huge).find("HTTP/1.1 422"), 0u);
  const int next = Send(kNoul);
  ASSERT_NO_FATAL_FAILURE(Accept(next));
  Drain();
  EXPECT_EQ(Read(next).find("HTTP/1.1 200"), 0u);
}

TEST_F(SourceDecisionServiceTest, SelectsUploadedDecisionExecution) {
  ASSERT_NO_FATAL_FAILURE(StartRouter());
  CheckSingleNoulResponse(Read(Send(kNoul)));
  // With two routes, inventory requires an explicit model selector.
  const std::string inventory_request =
      "GET /v1/models/variants HTTP/1.1\r\nHost: local\r\n"
      "X-Loom-Model: decisions\r\n\r\n";
  int client = -1;
  IREE_ASSERT_OK(http_.Send(inventory_request, &client));
  const auto inventory = Read(client);
  auto number = [](const std::string& response, const char* field,
                   const char* object = nullptr) {
    uint64_t result = 0;
    [&] {
      const auto start = response.find("\r\n\r\n");
      ASSERT_NE(start, std::string::npos) << response;
      auto value = iree_make_string_view(response.data() + start + 4,
                                         response.size() - start - 4);
      if (object) {
        IREE_ASSERT_OK(iree_json_lookup_object_value(
            value, iree_make_cstring_view(object), &value));
      }
      IREE_ASSERT_OK(iree_json_lookup_object_value(
          value, iree_make_cstring_view(field), &value));
      IREE_ASSERT_OK(iree_json_parse_uint64(value, &result));
    }();
    return result;
  };
  const uint64_t original = number(inventory, "selected");
  const auto directory = std::filesystem::path(model_source_).parent_path();
  std::ifstream input(directory / "decide.loom");
  ASSERT_TRUE(input.good());
  std::string source((std::istreambuf_iterator<char>(input)), {});
  const std::string constant = "scalar.constant 1 : i32";
  const auto position = source.find(constant);
  ASSERT_NE(position, std::string::npos);
  source.replace(position, constant.size(), "scalar.constant 2 : i32");
  loom_serve::testing::SourcePackage package;
  package.Add("model/decide.loom", source);
  IREE_ASSERT_OK(package.AddFile("model/config.loom",
                                 (directory / "config.loom").string()));
  IREE_ASSERT_OK(http_.Send(
      package.Request(
          "/v1/models/variants",
          "{\"model\":\"decisions\",\"base\":" + std::to_string(original) +
              ",\"sources\":[\"config.loom\",\"decide.loom\"],\"wait\":true}"),
      &client));
  const auto staged = Read(client);
  ASSERT_EQ(staged.find("HTTP/1.1 200"), 0u) << staged;
  const uint64_t candidate = number(staged, "id", "variant");
  const auto selected = Read(
      Send("{\"model\":\"decisions\",\"variant\":" + std::to_string(candidate) +
               ",\"expected\":" + std::to_string(original) + "}",
           "/v1/models/variants/select"));
  ASSERT_EQ(selected.find("HTTP/1.1 200"), 0u) << selected;
  const auto changed = Read(Send(kNoul));
  EXPECT_NE(changed.find(R"("noul":0.6)"), std::string::npos) << changed;
  const auto restored = Read(
      Send("{\"model\":\"decisions\",\"variant\":" + std::to_string(original) +
               ",\"expected\":" + std::to_string(candidate) + "}",
           "/v1/models/variants/select"));
  ASSERT_EQ(restored.find("HTTP/1.1 200"), 0u) << restored;
  CheckSingleNoulResponse(Read(Send(kNoul)));
  EXPECT_NE(Read(Send(R"({"model":"vectors","input":"a"})", "/v1/embeddings"))
                .find(R"("embedding":[1,1,1,1])"),
            std::string::npos);
}

TEST_F(SourceDecisionServiceTest, SharesRouterWithEmbeddingsAndRawUtilities) {
  ASSERT_NO_FATAL_FAILURE(StartRouter());
  const int decision = Send(kNoul);
  const int embedding =
      Send(R"({"model":"vectors","input":["a","bbb"],"dimensions":2})",
           "/v1/embeddings");
  const int tokenize =
      Send(R"({"model":"vectors","content":"aba"})", "/tokenize");
  EXPECT_NE(Read(Send("", "/healthz", "GET")).find("\"status\":\"ready\""),
            std::string::npos);
  const std::string catalog = Read(Send("", "/v1/models", "GET"));
  EXPECT_NE(
      catalog.find(
          R"("input_modalities":["text"],"output_modalities":["decision"],"loom":{"kind":"decision","endpoint":"/v1/systemone","tokenize":false,"variants":)"),
      std::string::npos)
      << catalog;
  EXPECT_NE(
      catalog.find(
          R"("input_modalities":["text"],"output_modalities":["embedding"],"loom":{"kind":"embedding","endpoint":"/v1/embeddings","tokenize":true,"variants":)"),
      std::string::npos)
      << catalog;
  EXPECT_NE(Read(tokenize).find(R"({"tokens":[0,1,0]})"), std::string::npos);
  CheckSingleNoulResponse(Read(decision));
  const std::string vectors = Read(embedding);
  EXPECT_NE(vectors.find(R"("embedding":[1,1])"), std::string::npos);
  EXPECT_NE(vectors.find(R"("embedding":[6,3])"), std::string::npos);
  const std::string snapshot = Read(Send("", "/v1/status", "GET"));
  // Variant identities are process-issued rather than baked model constants.
  // Check each complete idle status within its own model object.
  for (const char* name : {"decisions", "vectors"}) {
    const auto begin = snapshot.find(std::string("\"id\":\"") + name + "\"");
    ASSERT_NE(begin, std::string::npos) << snapshot;
    const auto end = snapshot.find("{\"object\":\"model\"", begin);
    const auto model =
        snapshot.substr(begin, end == std::string::npos ? end : end - begin);
    EXPECT_NE(model.find(R"("variants":{"selected":)"), std::string::npos)
        << model;
    EXPECT_NE(model.find(R"(,"count":1})"), std::string::npos) << model;
    EXPECT_NE(model.find(R"("counters":{"requests":"1","completed":"1",)"),
              std::string::npos)
        << model;
    EXPECT_NE(
        model.find(
            R"("status":{"phase":"idle","queued_requests":0,"active_requests":0,"oldest_queued_age_seconds":0.000000000,"oldest_active_age_seconds":0.000000000,"admission":"open","held_requests":0,"tokenizer_requests":0})"),
        std::string::npos)
        << model;
  }
  EXPECT_EQ(Read(Send(R"({"model":"decisions","content":"a"})", "/tokenize"))
                .find("HTTP/1.1 404"),
            0u);
  EXPECT_EQ(Read(Send(kNoul, "/v1/embeddings")).find("HTTP/1.1 404"), 0u);
  EXPECT_EQ(
      Read(
          Send(
              R"({"model":"decisions","state":"a","questions":{"q":{"type":"noul","instructions":"?"}},"images":[]})"))
          .find("HTTP/1.1 422"),
      0u);
  EXPECT_EQ(Read(Send(kNoul)).find("HTTP/1.1 200"), 0u);
}

}  // namespace
