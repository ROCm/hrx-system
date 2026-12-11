// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/transport/websocket/handshake.h"

#include <atomic>
#include <string>
#include <thread>

#include "iree/async/util/proactor_pool.h"
#include "iree/net/carrier/loopback/carrier.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

class WebSocketHandshakeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        2, nullptr, iree_async_proactor_pool_options_default(),
        iree_allocator_system(), &pool_));
  }

  void TearDown() override { iree_async_proactor_pool_release(pool_); }

  iree_status_t Handshake(
      const std::string& headers,
      iree_string_view_list_t origins = iree_string_view_list_empty(),
      iree_string_view_t subprotocol = iree_string_view_empty()) {
    auto options = loom_serve_http_server_options_default();
    options.allowed_origins = origins;
    loom_serve_http_server_t* server = nullptr;
    IREE_RETURN_IF_ERROR(loom_serve_http_server_allocate(
        pool_, &options, iree_allocator_system(), &server));
    iree_async_proactor_t* client_proactor = nullptr;
    iree_async_proactor_t* server_proactor = nullptr;
    iree_status_t status =
        iree_async_proactor_pool_get(pool_, 0, &client_proactor);
    if (iree_status_is_ok(status)) {
      status = iree_async_proactor_pool_get(pool_, 1, &server_proactor);
    }
    iree_net_carrier_t* client = nullptr;
    iree_net_carrier_t* peer = nullptr;
    if (iree_status_is_ok(status)) {
      status = iree_net_loopback_carrier_create_pair(
          client_proactor, server_proactor, nullptr, iree_allocator_system(),
          &client, &peer);
    }
    if (iree_status_is_ok(status)) {
      status = iree_net_carrier_set_handlers(
          client,
          {
              .on_receive =
                  [](void*, iree_async_span_t, iree_async_buffer_lease_t*) {
                    return iree_ok_status();
                  },
              .on_error =
                  [](void*, iree_status_t status) { iree_status_free(status); },
          });
    }
    if (iree_status_is_ok(status)) {
      status = iree_net_carrier_activate(client);
    }
    uint64_t wait_value = 0;
    bool peer_accepted = false;
    if (iree_status_is_ok(status)) {
      peer_accepted = loom_serve_http_server_try_accept(
          server, peer,
          {LOOM_SERVE_HTTP_ORIGIN_DIRECT, LOOM_SERVE_HTTP_ACCESS_DEFAULT},
          &wait_value);
      if (!peer_accepted) {
        status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                  "test HTTP server rejected an empty slot");
      }
    }
    std::atomic<bool> send_complete{false};
    bool send_submitted = false;
    if (iree_status_is_ok(status)) {
      const iree_net_send_params_t params = {
          .generated_prefix = iree_net_send_prefix_from_bytes(
              iree_make_const_byte_span(headers.data(), headers.size())),
          .completion_callback =
              {
                  [](void* self, iree_status_t status, iree_host_size_t) {
                    IREE_EXPECT_OK(status);
                    static_cast<std::atomic<bool>*>(self)->store(
                        true, std::memory_order_release);
                  },
                  &send_complete,
              },
      };
      status = iree_net_carrier_send(client, &params);
      send_submitted = iree_status_is_ok(status);
    }
    loom_serve_http_claim_t* claim = nullptr;
    auto* notification = loom_serve_http_server_notification(server);
    while (iree_status_is_ok(status) && !claim) {
      const auto token = iree_notification_prepare_wait(notification);
      claim = loom_serve_http_server_take_request(server);
      if (claim) {
        iree_notification_cancel_wait(notification);
      } else {
        iree_notification_commit_wait(notification, token, IREE_DURATION_ZERO,
                                      IREE_TIME_INFINITE_FUTURE);
      }
    }
    if (iree_status_is_ok(status)) {
      status = loom_serve_websocket_handshake_prepare(claim, subprotocol,
                                                      &handshake_);
    }
    if (claim) {
      loom_serve_http_claim_abort(claim);
    }
    while (send_submitted && !send_complete.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    loom_serve_http_server_free(server);
    if (peer && !peer_accepted) {
      iree_net_carrier_release(peer);
    }
    if (client) {
      std::atomic<bool> deactivated{false};
      iree_net_carrier_deactivate(
          client,
          [](void* self) {
            static_cast<std::atomic<bool>*>(self)->store(
                true, std::memory_order_release);
          },
          &deactivated);
      while (!deactivated.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      iree_net_carrier_release(client);
    }
    return status;
  }

  std::string Accept() const {
    return std::string(handshake_.accept, sizeof(handshake_.accept));
  }

  static std::string Request(const std::string& extra = "") {
    return "GET /v1/realtime?model=assistant HTTP/1.1\r\nHost: localhost\r\n"
           "Upgrade: WebSocket\r\nConnection: keep-alive, Upgrade\r\n"
           "Sec-WebSocket-Version: 13\r\n"
           "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n" +
           extra + "\r\n";
  }

  // Prepared fixed protocol data, overwritten atomically by each validation.
  loom_serve_websocket_handshake_t handshake_ = {};
  // Shared cross-platform loopback progress for real HTTP claim construction.
  iree_async_proactor_pool_t* pool_ = nullptr;
};

TEST_F(WebSocketHandshakeTest, RfcChallengeAndOfferedSubprotocol) {
  IREE_ASSERT_OK(
      Handshake(Request("Sec-WebSocket-Protocol: other, realtime\r\n"
                        "Sec-WebSocket-Extensions: permessage-deflate\r\n"),
                iree_string_view_list_empty(), IREE_SV("realtime")));
  EXPECT_EQ(Accept(), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
  EXPECT_TRUE(
      iree_string_view_equal(handshake_.subprotocol, IREE_SV("realtime")));
}

TEST_F(WebSocketHandshakeTest,
       AdditionalBrowserOriginsAreExplicitAndSubprotocolIsOptional) {
  IREE_EXPECT_STATUS_IS(IREE_STATUS_PERMISSION_DENIED,
                        Handshake(Request("Origin: https://chat.example\r\n")));
  EXPECT_EQ(handshake_.accept[0], '\0');
  const iree_string_view_t origins[] = {IREE_SV("https://chat.example")};
  IREE_ASSERT_OK(Handshake(Request("Origin: https://chat.example\r\n"),
                           {1, origins}, IREE_SV("realtime")));
  EXPECT_EQ(Accept(), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
  EXPECT_TRUE(iree_string_view_is_empty(handshake_.subprotocol));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_PERMISSION_DENIED,
      Handshake(Request("Origin: https://chat.example.attacker\r\n"),
                {1, origins}));
}

TEST_F(WebSocketHandshakeTest, SameOriginBrowserNeedsNoAllowlist) {
  IREE_ASSERT_OK(
      Handshake(Request("Origin: http://localhost\r\n"
                        "Sec-Fetch-Site: same-origin\r\n")));
  EXPECT_EQ(Accept(), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
  EXPECT_TRUE(iree_string_view_is_empty(handshake_.subprotocol));
}

TEST_F(WebSocketHandshakeTest, RejectsInvalidUpgradeBeforeWritingResponse) {
  const std::pair<std::string, std::string> changes[] = {
      {"GET /", "POST /"},
      {"Upgrade: WebSocket", "Upgrade: websocket-extra"},
      {"keep-alive, Upgrade", "keep-alive"},
      {"Version: 13", "Version: 8"},
      {"dGhlIHNhbXBsZSBub25jZQ==", "dGhlIHNhbXBsZSBub25jZQ"},
      {"dGhlIHNhbXBsZSBub25jZQ==", "dGhlIHNhbXBsZSBub25j!Q=="},
  };
  for (const auto& [from, to] : changes) {
    SCOPED_TRACE(from);
    std::string request = Request();
    request.replace(request.find(from), from.size(), to);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Handshake(request));
    EXPECT_EQ(handshake_.accept[0], '\0');
    EXPECT_TRUE(iree_string_view_is_empty(handshake_.subprotocol));
  }
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Handshake(Request("Content-Length: 1\r\n") + "x"));
}

}  // namespace
