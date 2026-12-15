// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <atomic>
#include <cstring>
#include <string>
#include <thread>

#include "iree/async/proactor.h"
#include "iree/async/proactor_platform.h"
#include "iree/async/semaphore.h"
#include "iree/net/carrier/loopback/carrier.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/serve/transport/http/server.h"

namespace {

// Models the observable interval after a carrier publishes its terminal status
// and before its error callback reaches HTTP. A concurrent budget query may
// legally observe this state even though report_terminal_error invokes the
// callback synchronously on its own thread.
struct DeferredTerminalCarrier {
  enum class Mode {
    kTerminalDuringBudget,
    kTerminalDuringSend,
    kSendDirectionClosing,
    kLocalResourceFailure,
  };

  // Carrier interface installed into the HTTP server.
  iree_net_carrier_t base;
  // HTTP handlers hidden behind the deliberately deferred error callback.
  iree_net_carrier_handlers_t http_handlers = {0};
  // Owned terminal callback status until DeliverTerminalCallback forwards it.
  iree_status_t pending_terminal_status = iree_ok_status();
  // Exact admission race or failure exposed to the HTTP transport.
  Mode mode = Mode::kTerminalDuringBudget;
  // True while pending_terminal_status is waiting to reach HTTP.
  bool terminal_callback_pending = false;
  // True after the HTTP server releases its final carrier reference.
  bool destroyed = false;
  // Number of advisory budget queries issued by HTTP.
  int query_count = 0;
  // Number of authoritative send admissions attempted by HTTP.
  int send_count = 0;

  static DeferredTerminalCarrier* Cast(iree_net_carrier_t* carrier) {
    return reinterpret_cast<DeferredTerminalCarrier*>(carrier);
  }

  static void Destroy(iree_net_carrier_t* carrier) {
    auto* self = Cast(carrier);
    self->pending_terminal_status =
        iree_status_ignore(self->pending_terminal_status);
    iree_net_carrier_deinitialize(carrier);
    self->destroyed = true;
  }

  static iree_status_t Activate(iree_net_carrier_t* carrier) {
    iree_net_carrier_set_state(carrier, IREE_NET_CARRIER_STATE_ACTIVE);
    return iree_ok_status();
  }

  static void Deactivate(iree_net_carrier_t* carrier,
                         iree_net_carrier_deactivate_callback_fn_t callback,
                         void* user_data) {
    iree_net_carrier_set_state(carrier, IREE_NET_CARRIER_STATE_DEACTIVATED);
    callback(user_data);
  }

  static iree_net_carrier_send_budget_t QuerySendBudget(
      iree_net_carrier_t* carrier) {
    auto* self = Cast(carrier);
    ++self->query_count;
    if (self->mode == Mode::kSendDirectionClosing) {
      return (iree_net_carrier_send_budget_t){0};
    }
    if (self->mode == Mode::kTerminalDuringSend ||
        self->mode == Mode::kLocalResourceFailure) {
      return (iree_net_carrier_send_budget_t){IREE_HOST_SIZE_MAX, 1};
    }
    iree_net_carrier_report_terminal_error(
        carrier, iree_make_status(IREE_STATUS_UNAVAILABLE,
                                  "peer failed before response admission"));
    return (iree_net_carrier_send_budget_t){0};
  }

  static iree_status_t Send(iree_net_carrier_t* carrier,
                            const iree_net_send_params_t*) {
    auto* self = Cast(carrier);
    ++self->send_count;
    if (self->mode == Mode::kSendDirectionClosing) {
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "send direction closed before terminal status publication");
    }
    if (self->mode == Mode::kTerminalDuringSend) {
      iree_net_carrier_report_terminal_error(
          carrier,
          iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                           "transport failed during response admission"));
      return iree_net_carrier_clone_terminal_error(carrier);
    }
    if (self->mode == Mode::kLocalResourceFailure) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "transport resource allocation failed");
    }
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "terminal carrier accepted a send");
  }

  static iree_status_t Shutdown(iree_net_carrier_t*) {
    return iree_ok_status();
  }

  void Initialize() {
    static const iree_net_carrier_vtable_t vtable = {
        .destroy = Destroy,
        .activate = Activate,
        .deactivate = Deactivate,
        .query_send_budget = QuerySendBudget,
        .send = Send,
        .shutdown = Shutdown,
    };
    iree_net_carrier_initialize(&vtable,
                                IREE_NET_CARRIER_CAPABILITY_RELIABLE |
                                    IREE_NET_CARRIER_CAPABILITY_ORDERED,
                                /*max_send_spans=*/8, iree_allocator_system(),
                                &base);
  }

  static iree_status_t ForwardReceive(void* self, iree_async_span_t data,
                                      iree_async_buffer_lease_t* lease) {
    auto* carrier = static_cast<DeferredTerminalCarrier*>(self);
    return carrier->http_handlers.on_receive(carrier->http_handlers.user_data,
                                             data, lease);
  }

  static void DeferTerminalCallback(void* self, iree_status_t status) {
    auto* carrier = static_cast<DeferredTerminalCarrier*>(self);
    carrier->pending_terminal_status = status;
    carrier->terminal_callback_pending = true;
  }

  void InstallDeferredHandlers() {
    http_handlers = base.handlers;
    base.handlers = {
        .on_receive = ForwardReceive,
        .on_error = DeferTerminalCallback,
        .user_data = this,
    };
  }

  void DeliverTerminalCallback() {
    IREE_ASSERT(terminal_callback_pending);
    terminal_callback_pending = false;
    iree_status_t status = pending_terminal_status;
    pending_terminal_status = iree_ok_status();
    http_handlers.on_error(http_handlers.user_data, status);
  }
};

class HttpResponseTest : public ::testing::Test {
 protected:
  void Initialize(uint32_t max_send_operations = 64) {
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        1, nullptr, iree_async_proactor_pool_options_default(),
        iree_allocator_system(), &server_pool_));
    auto proactor_options = iree_async_proactor_options_default();
    proactor_options.threading_mode =
        IREE_ASYNC_PROACTOR_THREADING_CROSS_THREAD;
    IREE_ASSERT_OK(iree_async_proactor_create_platform(
        proactor_options, iree_allocator_system(), &client_proactor_));
    auto server_options = loom_serve_http_server_options_default();
    server_options.connection_capacity = 1;
    IREE_ASSERT_OK(loom_serve_http_server_allocate(
        server_pool_, &server_options, iree_allocator_system(), &server_));
    iree_async_proactor_t* server_proactor = nullptr;
    IREE_ASSERT_OK(
        iree_async_proactor_pool_get(server_pool_, 0, &server_proactor));
    auto carrier_options = iree_net_loopback_carrier_options_default();
    carrier_options.max_send_operations = max_send_operations;
    iree_net_carrier_t* peer = nullptr;
    IREE_ASSERT_OK(iree_net_loopback_carrier_create_pair(
        client_proactor_, server_proactor, &carrier_options,
        iree_allocator_system(), &client_, &peer));
    IREE_ASSERT_OK(iree_net_carrier_set_handlers(
        client_,
        {
            .on_receive =
                [](void* self, iree_async_span_t bytes,
                   iree_async_buffer_lease_t*) {
                  auto* test = static_cast<HttpResponseTest*>(self);
                  test->response_.append(
                      reinterpret_cast<const char*>(iree_async_span_ptr(bytes)),
                      bytes.length);
                  return iree_ok_status();
                },
            .on_error =
                [](void* self, iree_status_t status) {
                  auto* test = static_cast<HttpResponseTest*>(self);
                  test->client_error_ = iree_status_code(status);
                  iree_status_free(status);
                  test->departed_ = true;
                },
            .user_data = this,
        }));
    IREE_ASSERT_OK(iree_net_carrier_activate(client_));
    uint64_t wait_value = 0;
    const bool accepted = loom_serve_http_server_try_accept(
        server_, peer,
        {LOOM_SERVE_HTTP_ORIGIN_DIRECT, LOOM_SERVE_HTTP_ACCESS_DEFAULT},
        &wait_value);
    if (!accepted) {
      iree_net_carrier_release(peer);
    }
    ASSERT_TRUE(accepted);
  }

  void TearDown() override {
    if (server_) {
      loom_serve_http_server_free(server_);
      server_ = nullptr;
    }
    if (client_) {
      DeactivateClient();
      iree_net_carrier_release(client_);
      client_ = nullptr;
    }
    iree_async_proactor_release(client_proactor_);
    client_proactor_ = nullptr;
    iree_async_proactor_pool_release(server_pool_);
    server_pool_ = nullptr;
  }

  iree_status_t SubmitRequest(iree_string_view_t prefix,
                              iree_async_span_list_t data) {
    const iree_net_send_params_t params = {
        .generated_prefix = iree_net_send_prefix_from_bytes(
            iree_make_const_byte_span(prefix.data, prefix.size)),
        .data = data,
        .completion_callback =
            {
                [](void* self, iree_status_t status, iree_host_size_t) {
                  auto* test = static_cast<HttpResponseTest*>(self);
                  test->send_status_ = iree_status_code(status);
                  iree_status_free(status);
                  test->send_complete_ = true;
                },
                this,
            },
    };
    return iree_net_carrier_send(client_, &params);
  }

  void SendRequest(const std::string& body = {}) {
    request_ = "POST /response HTTP/1.1\r\nHost: local\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\n\r\n" + body;
    IREE_ASSERT_OK(
        SubmitRequest(iree_make_string_view(request_.data(), request_.size()),
                      iree_async_span_list_empty()));
    IREE_ASSERT_OK(iree_net_carrier_shutdown(client_));
    while (!send_complete_) {
      PollClient();
    }
    ASSERT_EQ(send_status_, IREE_STATUS_OK);
  }

  // Separate receives let HTTP send 100 before parsing the chunk. Only the
  // completed request or parser rejection can wake the server while the
  // client holds the interim response unpolled.
  void SendWithContinue(const std::string& chunks) {
    request_ = chunks;
    auto span = iree_async_span_from_ptr(request_.data(), request_.size());
    auto* notification = loom_serve_http_server_notification(server_);
    const auto ticket = iree_notification_prepare_wait(notification);
    iree_status_t status = SubmitRequest(
        IREE_SV("POST /response HTTP/1.1\r\nHost: local\r\n"
                "Expect: 100-continue\r\nTransfer-Encoding: chunked\r\n\r\n"),
        iree_async_span_list_make(&span, 1));
    if (!iree_status_is_ok(status)) {
      iree_notification_cancel_wait(notification);
      IREE_ASSERT_OK(status);
    }
    iree_notification_commit_wait(notification, ticket, IREE_DURATION_ZERO,
                                  IREE_TIME_INFINITE_FUTURE);
  }

  loom_serve_http_claim_t* Take() {
    auto* notification = loom_serve_http_server_notification(server_);
    for (;;) {
      const auto ticket = iree_notification_prepare_wait(notification);
      auto* claim = loom_serve_http_server_take_request(server_);
      if (claim) {
        iree_notification_cancel_wait(notification);
        return claim;
      }
      iree_notification_commit_wait(notification, ticket, IREE_DURATION_ZERO,
                                    IREE_TIME_INFINITE_FUTURE);
    }
  }

  std::string FinishResponse() {
    while (!departed_) {
      PollClient();
    }
    EXPECT_EQ(client_error_, IREE_STATUS_UNAVAILABLE);
    return response_;
  }

  void PollClient() {
    IREE_ASSERT_OK(iree_async_proactor_poll(client_proactor_,
                                            iree_infinite_timeout(), nullptr));
  }

  void DeactivateClient() {
    if (!client_ || client_deactivated_) {
      return;
    }
    iree_net_carrier_deactivate(
        client_,
        [](void* self) {
          static_cast<HttpResponseTest*>(self)->client_deactivated_ = true;
        },
        this);
    while (!client_deactivated_) {
      PollClient();
    }
  }

  static void WriteGenerated(void* self, iree_byte_span_t target) {
    const auto* bytes = static_cast<const std::string*>(self);
    memcpy(target.data, bytes->data(), target.data_length);
  }

  static void CountRelease(void* self) {
    static_cast<std::atomic<int>*>(self)->fetch_add(1,
                                                    std::memory_order_release);
  }

  void AwaitRelease(std::atomic<int>& count) {
    iree_notification_await(
        loom_serve_http_server_notification(server_),
        [](void* self) {
          return static_cast<std::atomic<int>*>(self)->load(
                     std::memory_order_acquire) != 0;
        },
        &count, iree_infinite_timeout());
  }

  // Manually polled client progress makes response credit deterministic.
  iree_async_proactor_t* client_proactor_ = nullptr;
  // Shared threaded progress for the server half of the real carrier pair.
  iree_async_proactor_pool_t* server_pool_ = nullptr;
  // HTTP owner receiving the server half of the loopback carrier.
  loom_serve_http_server_t* server_ = nullptr;
  // Client half retained through response completion or explicit departure.
  iree_net_carrier_t* client_ = nullptr;
  // Request storage remains live until its send completion.
  std::string request_;
  // Exact bytes copied by the client receive callback.
  std::string response_;
  // Terminal client error published by its manually polled callback.
  iree_status_code_t client_error_ = IREE_STATUS_OK;
  // Terminal request-send status published before the request storage changes.
  iree_status_code_t send_status_ = IREE_STATUS_OK;
  // True after the request send completion callback.
  bool send_complete_ = false;
  // True after the server has retired the client receive side.
  bool departed_ = false;
  // True after the fixture has joined local client deactivation.
  bool client_deactivated_ = false;
};

class HttpResponseAdmissionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        1, nullptr, iree_async_proactor_pool_options_default(),
        iree_allocator_system(), &pool_));
    auto options = loom_serve_http_server_options_default();
    options.connection_capacity = 1;
    IREE_ASSERT_OK(loom_serve_http_server_allocate(
        pool_, &options, iree_allocator_system(), &server_));
    carrier_.Initialize();
    uint64_t wait_value = 0;
    ASSERT_TRUE(loom_serve_http_server_try_accept(
        server_, &carrier_.base,
        {LOOM_SERVE_HTTP_ORIGIN_DIRECT, LOOM_SERVE_HTTP_ACCESS_DEFAULT},
        &wait_value));
  }

  void TearDown() override {
    loom_serve_http_server_free(server_);
    iree_async_proactor_pool_release(pool_);
    EXPECT_TRUE(carrier_.destroyed);
  }

  loom_serve_http_claim_t* TakeClaim() {
    request_ =
        "GET /response HTTP/1.1\r\nHost: local\r\nContent-Length: 0\r\n\r\n";
    IREE_EXPECT_OK(carrier_.base.handlers.on_receive(
        carrier_.base.handlers.user_data,
        iree_async_span_from_ptr(request_.data(), request_.size()), nullptr));
    return loom_serve_http_server_take_request(server_);
  }

  // Shared progress owner required by the HTTP server.
  iree_async_proactor_pool_t* pool_ = nullptr;
  // Single-slot server under authoritative response-admission test.
  loom_serve_http_server_t* server_ = nullptr;
  // Deterministic carrier exposing one exact admission transition.
  DeferredTerminalCarrier carrier_;
  // Request bytes retained through claim consumption.
  std::string request_;
};

TEST_F(HttpResponseAdmissionTest, TerminalBudgetWindowIsPeerClosure) {
  carrier_.InstallDeferredHandlers();
  loom_serve_http_claim_t* claim = TakeClaim();
  ASSERT_NE(claim, nullptr);
  ASSERT_TRUE(loom_serve_http_claim_is_open(claim));

  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
  };
  const auto body = loom_serve_http_packet_from_bytes(IREE_SV("response"));
  bool delivered = true;
  IREE_ASSERT_OK(loom_serve_http_claim_reply(claim, &head, &body, &delivered));
  EXPECT_FALSE(delivered);
  EXPECT_EQ(carrier_.query_count, 1);
  EXPECT_EQ(carrier_.send_count, 0);
  ASSERT_TRUE(carrier_.terminal_callback_pending);
  carrier_.DeliverTerminalCallback();
}

TEST_F(HttpResponseAdmissionTest, TerminalSendWindowIsPeerClosure) {
  carrier_.mode = DeferredTerminalCarrier::Mode::kTerminalDuringSend;
  carrier_.InstallDeferredHandlers();
  loom_serve_http_claim_t* claim = TakeClaim();
  ASSERT_NE(claim, nullptr);
  ASSERT_TRUE(loom_serve_http_claim_is_open(claim));

  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
  };
  const auto body = loom_serve_http_packet_from_bytes(IREE_SV("response"));
  bool delivered = true;
  IREE_ASSERT_OK(loom_serve_http_claim_reply(claim, &head, &body, &delivered));
  EXPECT_FALSE(delivered);
  EXPECT_EQ(carrier_.query_count, 1);
  EXPECT_EQ(carrier_.send_count, 1);
  ASSERT_TRUE(carrier_.terminal_callback_pending);
  carrier_.DeliverTerminalCallback();
}

TEST_F(HttpResponseAdmissionTest, WithdrawingSendDirectionIsPeerClosure) {
  carrier_.mode = DeferredTerminalCarrier::Mode::kSendDirectionClosing;
  loom_serve_http_claim_t* claim = TakeClaim();
  ASSERT_NE(claim, nullptr);
  ASSERT_TRUE(loom_serve_http_claim_is_open(claim));

  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
  };
  const auto body = loom_serve_http_packet_from_bytes(IREE_SV("response"));
  bool delivered = true;
  IREE_ASSERT_OK(loom_serve_http_claim_reply(claim, &head, &body, &delivered));
  EXPECT_FALSE(delivered);
  EXPECT_EQ(carrier_.query_count, 1);
  EXPECT_EQ(carrier_.send_count, 1);
}

TEST_F(HttpResponseAdmissionTest, LocalResourceFailureIsNotBackpressure) {
  carrier_.mode = DeferredTerminalCarrier::Mode::kLocalResourceFailure;
  loom_serve_http_claim_t* claim = TakeClaim();
  ASSERT_NE(claim, nullptr);

  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
  };
  const auto body = loom_serve_http_packet_from_bytes(IREE_SV("response"));
  bool delivered = true;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_serve_http_claim_reply(claim, &head, &body, &delivered));
  EXPECT_FALSE(delivered);
  EXPECT_EQ(carrier_.query_count, 1);
  EXPECT_EQ(carrier_.send_count, 1);
}

TEST_F(HttpResponseTest, ContinueReturnsTheOnlySlotBeforeHandoff) {
  Initialize(/*max_send_operations=*/1);
  ASSERT_NO_FATAL_FAILURE(SendWithContinue("1\r\nx\r\n0\r\n\r\n"));
  ASSERT_EQ(loom_serve_http_server_take_request(server_), nullptr);
  while (response_.empty() && !departed_) {
    PollClient();
  }
  ASSERT_FALSE(departed_);
  auto* claim = Take();
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_INTERNAL_SERVER_ERROR,
  };
  const auto body = loom_serve_http_packet_from_bytes(IREE_SV("error"));
  bool delivered = false;
  IREE_ASSERT_OK(loom_serve_http_claim_reply(claim, &head, &body, &delivered));
  EXPECT_TRUE(delivered);
  EXPECT_EQ(FinishResponse(),
            "HTTP/1.1 100 Continue\r\n\r\n"
            "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 5\r\n"
            "Connection: close\r\n\r\nerror");
}

TEST_F(HttpResponseTest, ContinueLeavesSpareCreditUsableImmediately) {
  Initialize(/*max_send_operations=*/2);
  ASSERT_NO_FATAL_FAILURE(SendWithContinue("0\r\n\r\n"));
  auto* claim = loom_serve_http_server_take_request(server_);
  ASSERT_NE(claim, nullptr);
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
  };
  const auto body = loom_serve_http_packet_from_bytes(IREE_SV("ok"));
  bool delivered = false;
  IREE_ASSERT_OK(loom_serve_http_claim_reply(claim, &head, &body, &delivered));
  EXPECT_TRUE(delivered);
  EXPECT_EQ(
      FinishResponse(),
      "HTTP/1.1 100 Continue\r\n\r\n"
      "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok");
}

TEST_F(HttpResponseTest, ParserRejectionFollowsContinueWithoutAClaim) {
  Initialize(/*max_send_operations=*/1);
  ASSERT_NO_FATAL_FAILURE(SendWithContinue("invalid\r\n"));
  EXPECT_EQ(loom_serve_http_server_take_request(server_), nullptr);
  EXPECT_TRUE(loom_serve_http_server_has_pending_responses(server_));
  loom_serve_http_server_request_stop(server_);
  const auto response = FinishResponse();
  EXPECT_EQ(response.find("HTTP/1.1 100 Continue\r\n\r\n"
                          "HTTP/1.1 400 Bad Request\r\n"),
            0u)
      << response;
  EXPECT_NE(response.find(R"("type":"http_request_error")"), std::string::npos);
}

TEST_F(HttpResponseTest, FailedContinueRetiresWithoutHandingOffTheRequest) {
  Initialize(/*max_send_operations=*/1);
  ASSERT_NO_FATAL_FAILURE(SendWithContinue("0\r\n\r\n"));
  auto* capacity = loom_serve_http_server_capacity_semaphore(server_);
  const uint64_t initial = iree_async_semaphore_query(capacity);
  DeactivateClient();
  auto* notification = loom_serve_http_server_notification(server_);
  for (;;) {
    const auto ticket = iree_notification_prepare_wait(notification);
    auto* claim = loom_serve_http_server_take_request(server_);
    if (claim || iree_async_semaphore_query(capacity) != initial) {
      iree_notification_cancel_wait(notification);
      ASSERT_EQ(claim, nullptr);
      break;
    }
    iree_notification_commit_wait(notification, ticket, IREE_DURATION_ZERO,
                                  IREE_TIME_INFINITE_FUTURE);
  }
}

TEST_F(HttpResponseTest, StructuredFinalReplyOwnsExactFraming) {
  Initialize();
  SendRequest("input");
  auto* claim = Take();
  ASSERT_NE(claim, nullptr);
  EXPECT_TRUE(iree_string_view_equal(
      loom_serve_http_request_body_text(loom_serve_http_claim_request(claim)),
      IREE_SV("input")));
  const iree_string_pair_t fields[] = {
      {.key = IREE_SV("Cache-Control"), .value = IREE_SV("no-store")},
      {.key = IREE_SV("X-Response"), .value = IREE_SV("structured")},
  };
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_CREATED,
      .content_type = IREE_SV("application/json"),
      .fields = {IREE_ARRAYSIZE(fields), fields},
  };
  std::string generated = "{\"ok\":true}";
  const loom_serve_http_packet_t body = {
      .generated_length = generated.size(),
      .write = WriteGenerated,
      .write_self = &generated,
  };
  ASSERT_TRUE(loom_serve_http_claim_can_reply(claim, &head, generated.size()));
  bool delivered = false;
  IREE_ASSERT_OK(loom_serve_http_claim_reply(claim, &head, &body, &delivered));
  ASSERT_TRUE(delivered);
  generated.assign(generated.size(), 'x');
  EXPECT_EQ(FinishResponse(),
            "HTTP/1.1 201 Created\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 11\r\n"
            "Cache-Control: no-store\r\n"
            "X-Response: structured\r\n"
            "Connection: close\r\n\r\n{\"ok\":true}");
}

TEST_F(HttpResponseTest, NotModifiedOmitsLengthAndRejectsABody) {
  Initialize();
  SendRequest();
  auto* claim = Take();
  const iree_string_pair_t field = {
      .key = IREE_SV("ETag"),
      .value = IREE_SV("\"v1\""),
  };
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_NOT_MODIFIED,
      .fields = {1, &field},
  };
  EXPECT_TRUE(loom_serve_http_claim_can_reply(claim, &head, 0));
  EXPECT_FALSE(loom_serve_http_claim_can_reply(claim, &head, 1));
  bool delivered = false;
  IREE_ASSERT_OK(
      loom_serve_http_claim_reply(claim, &head, nullptr, &delivered));
  ASSERT_TRUE(delivered);
  EXPECT_EQ(FinishResponse(),
            "HTTP/1.1 304 Not Modified\r\nETag: \"v1\"\r\n"
            "Connection: close\r\n\r\n");
}

TEST_F(HttpResponseTest, InvalidFinalHeadConsumesTheClaimWithoutWriting) {
  Initialize();
  SendRequest();
  auto* claim = Take();
  const iree_string_pair_t reserved = {
      .key = IREE_SV("Content-Length"),
      .value = IREE_SV("7"),
  };
  const loom_serve_http_response_head_t reserved_head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
      .fields = {1, &reserved},
  };
  const iree_string_pair_t injected = {
      .key = IREE_SV("X-Test"),
      .value = IREE_SV("safe\r\ninjected: true"),
  };
  const loom_serve_http_response_head_t injected_head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
      .fields = {1, &injected},
  };
  const loom_serve_http_response_head_t unsupported_head = {
      .status = static_cast<loom_serve_http_status_t>(418),
  };
  EXPECT_FALSE(loom_serve_http_claim_can_reply(claim, &reserved_head, 0));
  EXPECT_FALSE(loom_serve_http_claim_can_reply(claim, &injected_head, 0));
  EXPECT_FALSE(loom_serve_http_claim_can_reply(claim, &unsupported_head, 0));
  bool delivered = true;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_http_claim_reply(claim, &reserved_head, nullptr, &delivered));
  EXPECT_FALSE(delivered);
  EXPECT_EQ(FinishResponse(), "");
}

TEST_F(HttpResponseTest, ChunkedStartValidatesFramingAndCanStartEmpty) {
  Initialize();
  SendRequest();
  auto* claim = Take();
  const iree_string_pair_t reserved = {
      .key = IREE_SV("Trailer"),
      .value = IREE_SV("X-Application-Trailer"),
  };
  const loom_serve_http_response_head_t reserved_head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
      .fields = {1, &reserved},
  };
  const iree_string_view_t reserved_trailer[] = {
      IREE_SV("Content-Length"),
  };
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
  };
  EXPECT_FALSE(loom_serve_http_claim_can_start_chunked_stream(
      claim, &reserved_head, iree_string_view_list_empty(), 0));
  EXPECT_FALSE(loom_serve_http_claim_can_start_chunked_stream(
      claim, &head, (iree_string_view_list_t){1, reserved_trailer}, 0));

  loom_serve_http_chunked_stream_t* stream = nullptr;
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  IREE_ASSERT_OK(loom_serve_http_claim_start_chunked_stream(
      claim, &head, iree_string_view_list_empty(), iree_string_view_empty(),
      &stream, &delivery));
  ASSERT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED);
  ASSERT_NE(stream, nullptr);
  EXPECT_TRUE(loom_serve_http_chunked_stream_can_finish(stream, 0));
  bool delivered = false;
  IREE_ASSERT_OK(loom_serve_http_chunked_stream_finish(
      stream, iree_string_pair_list_empty(), &delivered));
  EXPECT_TRUE(delivered);
  EXPECT_EQ(FinishResponse(),
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n"
            "Connection: close\r\n\r\n0\r\n\r\n");
}

TEST_F(HttpResponseTest, InvalidChunkedTerminalConsumesTheSession) {
  Initialize();
  SendRequest();
  auto* claim = Take();
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
  };
  const iree_string_view_t trailer_names[] = {
      IREE_SV("Loom-Request-Metrics"),
  };
  loom_serve_http_chunked_stream_t* stream = nullptr;
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  IREE_ASSERT_OK(loom_serve_http_claim_start_chunked_stream(
      claim, &head, (iree_string_view_list_t){1, trailer_names}, IREE_SV("x"),
      &stream, &delivery));
  ASSERT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED);
  while (response_.empty()) {
    PollClient();
  }
  const iree_string_pair_t wrong_trailer = {
      .key = IREE_SV("X-Other"),
      .value = IREE_SV("value"),
  };
  bool delivered = true;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_http_chunked_stream_finish(
          stream, (iree_string_pair_list_t){1, &wrong_trailer}, &delivered));
  EXPECT_FALSE(delivered);
  EXPECT_EQ(FinishResponse(),
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n"
            "Trailer: Loom-Request-Metrics\r\nConnection: close\r\n\r\n"
            "1\r\nx\r\n");
}

TEST_F(HttpResponseTest, StreamValidationLeavesClaimAndPacketWithCaller) {
  Initialize();
  SendRequest();
  auto* claim = Take();
  const loom_serve_http_response_head_t stream_head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
  };
  std::atomic<int> releases{0};
  const loom_serve_http_packet_t invalid_packet = {
      .release_self = &releases,
  };
  loom_serve_http_stream_t* stream = nullptr;
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_http_claim_start_body_stream(
          claim, &stream_head, &invalid_packet, &stream, &delivery));
  EXPECT_EQ(stream, nullptr);
  EXPECT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED);
  EXPECT_EQ(releases.load(), 0);
  const auto body = loom_serve_http_packet_from_bytes(IREE_SV("valid"));
  bool delivered = false;
  IREE_ASSERT_OK(
      loom_serve_http_claim_reply(claim, &stream_head, &body, &delivered));
  EXPECT_TRUE(delivered);
  EXPECT_EQ(FinishResponse(),
            "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n"
            "Connection: close\r\n\r\nvalid");
}

TEST_F(HttpResponseTest, BodyStreamUsesOneTypedSession) {
  Initialize();
  SendRequest();
  auto* claim = Take();
  const iree_string_pair_t field = {
      .key = IREE_SV("X-Stream"),
      .value = IREE_SV("body"),
  };
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_ACCEPTED,
      .content_type = IREE_SV("application/octet-stream"),
      .fields = {1, &field},
  };
  const auto first = loom_serve_http_packet_from_bytes(IREE_SV("first"));
  loom_serve_http_stream_t* stream = nullptr;
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  IREE_ASSERT_OK(loom_serve_http_claim_start_body_stream(claim, &head, &first,
                                                         &stream, &delivery));
  ASSERT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED);
  ASSERT_NE(stream, nullptr);
  const auto second = loom_serve_http_packet_from_bytes(IREE_SV("second"));
  IREE_ASSERT_OK(loom_serve_http_stream_send(stream, &second, &delivery));
  ASSERT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED);
  loom_serve_http_stream_finish(stream);
  EXPECT_EQ(FinishResponse(),
            "HTTP/1.1 202 Accepted\r\n"
            "Content-Type: application/octet-stream\r\n"
            "X-Stream: body\r\nConnection: close\r\n\r\nfirstsecond");
}

TEST_F(HttpResponseTest, ChunkedStreamOwnsPayloadAndTerminalFraming) {
  Initialize(/*max_send_operations=*/1);
  SendRequest();
  auto* claim = Take();
  const iree_string_pair_t field = {
      .key = IREE_SV("Cache-Control"),
      .value = IREE_SV("no-store"),
  };
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
      .content_type = IREE_SV("audio/pcm;rate=24000;channels=1"),
      .fields = {1, &field},
  };
  const iree_string_view_t trailer_names[] = {
      IREE_SV("Loom-Request-Metrics"),
  };
  const iree_string_view_list_t trailers = {IREE_ARRAYSIZE(trailer_names),
                                            trailer_names};
  EXPECT_TRUE(loom_serve_http_claim_can_start_chunked_stream(claim, &head,
                                                             trailers, 5));
  loom_serve_http_chunked_stream_t* stream = nullptr;
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  IREE_ASSERT_OK(loom_serve_http_claim_start_chunked_stream(
      claim, &head, trailers, IREE_SV("first"), &stream, &delivery));
  ASSERT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED);
  ASSERT_NE(stream, nullptr);
  EXPECT_FALSE(loom_serve_http_chunked_stream_can_send(stream, 6));
  PollClient();
  while (!loom_serve_http_chunked_stream_can_send(stream, 6)) {
    std::this_thread::yield();
  }
  IREE_ASSERT_OK(loom_serve_http_chunked_stream_send(stream, IREE_SV("second"),
                                                     &delivery));
  ASSERT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED);
  const iree_string_pair_t terminal = {
      .key = trailer_names[0],
      .value = IREE_SV("{\"complete\":true}"),
  };
  EXPECT_FALSE(
      loom_serve_http_chunked_stream_can_finish(stream, terminal.value.size));
  PollClient();
  while (
      !loom_serve_http_chunked_stream_can_finish(stream, terminal.value.size)) {
    std::this_thread::yield();
  }
  bool delivered = false;
  IREE_ASSERT_OK(loom_serve_http_chunked_stream_finish(
      stream, (iree_string_pair_list_t){1, &terminal}, &delivered));
  EXPECT_TRUE(delivered);
  EXPECT_EQ(FinishResponse(),
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: audio/pcm;rate=24000;channels=1\r\n"
            "Cache-Control: no-store\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Trailer: Loom-Request-Metrics\r\n"
            "Connection: close\r\n\r\n"
            "5\r\nfirst\r\n6\r\nsecond\r\n"
            "0\r\nLoom-Request-Metrics: {\"complete\":true}\r\n\r\n");
}

TEST_F(HttpResponseTest, EventStreamUsesOneTypedSession) {
  Initialize();
  SendRequest();
  auto* claim = Take();
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
      .content_type = IREE_SV("text/event-stream"),
  };
  const auto first =
      loom_serve_http_packet_from_bytes(IREE_SV("data: first\n\n"));
  loom_serve_http_stream_t* stream = nullptr;
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  IREE_ASSERT_OK(loom_serve_http_claim_start_event_stream(claim, &head, &first,
                                                          &stream, &delivery));
  ASSERT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED);
  const auto second =
      loom_serve_http_packet_from_bytes(IREE_SV("data: second\n\n"));
  IREE_ASSERT_OK(loom_serve_http_stream_send(stream, &second, &delivery));
  ASSERT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED);
  loom_serve_http_stream_finish(stream);
  EXPECT_EQ(FinishResponse(),
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            "Connection: close\r\n\r\ndata: first\n\ndata: second\n\n");
}

TEST_F(HttpResponseTest, BackpressureTransfersBorrowedPacketExactlyOnce) {
  Initialize(/*max_send_operations=*/1);
  SendRequest();
  auto* claim = Take();
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
  };
  const auto first = loom_serve_http_packet_from_bytes(IREE_SV("first"));
  loom_serve_http_stream_t* stream = nullptr;
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  IREE_ASSERT_OK(loom_serve_http_claim_start_body_stream(claim, &head, &first,
                                                         &stream, &delivery));
  ASSERT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED);
  EXPECT_FALSE(loom_serve_http_stream_can_send(stream, 6));

  std::string second = "second";
  iree_async_span_t span =
      iree_async_span_from_ptr(second.data(), second.size());
  std::atomic<int> releases{0};
  const loom_serve_http_packet_t packet = {
      .borrowed_data = {.values = &span, .count = 1},
      .release = CountRelease,
      .release_self = &releases,
  };
  IREE_ASSERT_OK(loom_serve_http_stream_send(stream, &packet, &delivery));
  EXPECT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_BACKPRESSURED);
  EXPECT_EQ(releases.load(), 0);

  PollClient();
  while (!loom_serve_http_stream_can_send(stream, second.size())) {
    std::this_thread::yield();
  }
  IREE_ASSERT_OK(loom_serve_http_stream_send(stream, &packet, &delivery));
  ASSERT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED);
  PollClient();
  AwaitRelease(releases);
  EXPECT_EQ(releases.load(), 1);
  loom_serve_http_stream_finish(stream);
  EXPECT_EQ(FinishResponse(),
            "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\nfirstsecond");
}

TEST_F(HttpResponseTest, AbortReleasesAcceptedBorrowedPacketExactlyOnce) {
  Initialize(/*max_send_operations=*/1);
  SendRequest();
  auto* claim = Take();
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
  };
  std::string bytes = "borrowed";
  iree_async_span_t span = iree_async_span_from_ptr(bytes.data(), bytes.size());
  std::atomic<int> releases{0};
  const loom_serve_http_packet_t packet = {
      .borrowed_data = {.values = &span, .count = 1},
      .release = CountRelease,
      .release_self = &releases,
  };
  loom_serve_http_stream_t* stream = nullptr;
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  IREE_ASSERT_OK(loom_serve_http_claim_start_body_stream(claim, &head, &packet,
                                                         &stream, &delivery));
  ASSERT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED);
  loom_serve_http_stream_abort(stream);
  PollClient();
  AwaitRelease(releases);
  EXPECT_EQ(releases.load(), 1);
}

TEST_F(HttpResponseTest, PeerFailureReleasesAcceptedBorrowedPacketExactlyOnce) {
  Initialize(/*max_send_operations=*/1);
  SendRequest();
  auto* claim = Take();
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
  };
  std::string bytes = "borrowed";
  iree_async_span_t span = iree_async_span_from_ptr(bytes.data(), bytes.size());
  std::atomic<int> releases{0};
  const loom_serve_http_packet_t packet = {
      .borrowed_data = {.values = &span, .count = 1},
      .release = CountRelease,
      .release_self = &releases,
  };
  loom_serve_http_stream_t* stream = nullptr;
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  IREE_ASSERT_OK(loom_serve_http_claim_start_body_stream(claim, &head, &packet,
                                                         &stream, &delivery));
  ASSERT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED);
  DeactivateClient();
  iree_notification_await(
      loom_serve_http_server_notification(server_),
      [](void* self) {
        return !loom_serve_http_stream_is_open(
            static_cast<loom_serve_http_stream_t*>(self));
      },
      stream, iree_infinite_timeout());
  AwaitRelease(releases);
  EXPECT_EQ(releases.load(), 1);
  loom_serve_http_stream_abort(stream);
}

TEST_F(HttpResponseTest, CancellationPreservesRequestUntilExplicitRelease) {
  Initialize();
  SendRequest("retained");
  auto* claim = Take();
  const loom_serve_http_request_t* request =
      loom_serve_http_claim_request(claim);
  iree_byte_sequence_t* retained = request->body;
  iree_byte_sequence_retain(retained);
  loom_serve_http_claim_cancel(claim);
  EXPECT_TRUE(iree_string_view_equal(loom_serve_http_request_body_text(request),
                                     IREE_SV("retained")));
  loom_serve_http_claim_abort(claim);
  loom_serve_http_server_free(server_);
  server_ = nullptr;
  char storage[8] = {};
  IREE_ASSERT_OK(iree_byte_sequence_read(
      retained, 0, iree_make_byte_span(storage, sizeof(storage))));
  EXPECT_EQ(std::string(storage, sizeof(storage)), "retained");
  iree_byte_sequence_release(retained);
}

TEST_F(HttpResponseTest, ServerStopDoesNotRevokeAnAcceptedClaim) {
  Initialize();
  SendRequest();
  auto* claim = Take();
  loom_serve_http_server_request_stop(server_);
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
  };
  const auto body = loom_serve_http_packet_from_bytes(IREE_SV("stopping"));
  bool delivered = false;
  IREE_ASSERT_OK(loom_serve_http_claim_reply(claim, &head, &body, &delivered));
  EXPECT_TRUE(delivered);
  EXPECT_EQ(FinishResponse(),
            "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 8\r\n"
            "Connection: close\r\n\r\nstopping");
}

}  // namespace
