// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string>

#include "iree/async/util/proactor_pool.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/serve/testing/tcp_client.h"
#include "loom/serve/transport/http/listener.h"
#include "loom/serve/transport/websocket/connection.h"

namespace {

class WebSocketTcpTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        1, nullptr, iree_async_proactor_pool_options_default(),
        iree_allocator_system(), &pool_));
    auto server_options = loom_serve_http_server_options_default();
    server_options.connection_capacity = 1;
    IREE_ASSERT_OK(loom_serve_http_server_allocate(
        pool_, &server_options, iree_allocator_system(), &server_));
    auto listener_options = loom_serve_http_listener_options_default();
    listener_options.address = IREE_SV("127.0.0.1:0");
    listener_options.send.max_send_operations = 64;
    IREE_ASSERT_OK(loom_serve_http_listener_allocate(
        server_, &listener_options, iree_allocator_system(), &listener_));
    IREE_ASSERT_OK(
        client_.Connect(loom_serve_http_listener_address(listener_)));
  }

  void TearDown() override {
    if (socket_) {
      loom_serve_websocket_abort(socket_);
      socket_ = nullptr;
    }
    IREE_EXPECT_OK(loom_serve_http_listener_free(listener_));
    loom_serve_http_server_free(server_);
    iree_async_proactor_pool_release(pool_);
  }

  loom_serve_http_claim_t* TakeClaim() {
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

  loom_serve_websocket_message_t* TakeMessage(
      loom_serve_websocket_message_type_t* out_type,
      iree_const_byte_span_t* out_payload) {
    auto* notification = loom_serve_http_server_notification(server_);
    for (;;) {
      const auto ticket = iree_notification_prepare_wait(notification);
      auto* message = loom_serve_websocket_take(socket_, out_type, out_payload);
      if (message || !loom_serve_websocket_is_open(socket_)) {
        iree_notification_cancel_wait(notification);
        return message;
      }
      iree_notification_commit_wait(notification, ticket, IREE_DURATION_ZERO,
                                    IREE_TIME_INFINITE_FUTURE);
    }
  }

  static std::string MaskedFrame(uint8_t opcode, const std::string& payload) {
    constexpr uint8_t mask[] = {1, 2, 3, 4};
    std::string frame;
    frame.push_back(static_cast<char>(0x80 | opcode));
    frame.push_back(static_cast<char>(0x80 | payload.size()));
    frame.append(reinterpret_cast<const char*>(mask), sizeof(mask));
    for (size_t i = 0; i < payload.size(); ++i) {
      frame.push_back(static_cast<char>(static_cast<uint8_t>(payload[i]) ^
                                        mask[i % sizeof(mask)]));
    }
    return frame;
  }

  // Shared threaded progress for the shipping listener and HTTP owner.
  iree_async_proactor_pool_t* pool_ = nullptr;
  // HTTP owner retaining parser receive storage underneath the upgrade.
  loom_serve_http_server_t* server_ = nullptr;
  // Real TCP listener constructing the production stream carrier.
  loom_serve_http_listener_t* listener_ = nullptr;
  // Native peer sending the handshake and masked protocol frames.
  loom_serve::testing::TcpClient client_;
  // Sole application session after the claim-consuming upgrade.
  loom_serve_websocket_t* socket_ = nullptr;
};

TEST_F(WebSocketTcpTest,
       UpgradeReplaysAdjacentFrameAndTransfersSoleSessionOwnership) {
  const std::string request =
      "GET /v1/realtime HTTP/1.1\r\nHost: local\r\n"
      "Upgrade: websocket\r\nConnection: Upgrade\r\n"
      "Sec-WebSocket-Version: 13\r\n"
      "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n";
  const std::string adjacent_ping = MaskedFrame(9, "hi");
  const std::string wire_request = request + adjacent_ping;
  IREE_ASSERT_OK(client_.Send(
      iree_make_string_view(wire_request.data(), wire_request.size())));
  loom_serve_http_claim_t* claim = TakeClaim();
  ASSERT_NE(claim, nullptr);
  loom_serve_websocket_handshake_t handshake = {};
  IREE_ASSERT_OK(loom_serve_websocket_handshake_prepare(
      claim, iree_string_view_empty(), &handshake));
  IREE_ASSERT_OK(loom_serve_websocket_accept(
      claim, &handshake, loom_serve_websocket_limits_default(),
      iree_allocator_system(), &socket_));
  ASSERT_NE(socket_, nullptr);

  loom_serve_websocket_message_type_t type;
  iree_const_byte_span_t payload;
  loom_serve_websocket_message_t* ping = TakeMessage(&type, &payload);
  ASSERT_NE(ping, nullptr);
  EXPECT_EQ(type, LOOM_SERVE_WEBSOCKET_PING);
  EXPECT_EQ(std::string(reinterpret_cast<const char*>(payload.data),
                        payload.data_length),
            "hi");
  loom_serve_websocket_message_release(ping);

  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  IREE_ASSERT_OK(loom_serve_websocket_send(socket_, LOOM_SERVE_WEBSOCKET_PONG,
                                           iree_make_const_byte_span("hi", 2),
                                           &delivery));
  ASSERT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED);

  const std::string close_payload("\x03\xE8", 2);
  const std::string close_frame = MaskedFrame(8, close_payload);
  IREE_ASSERT_OK(client_.Send(
      iree_make_string_view(close_frame.data(), close_frame.size())));
  loom_serve_websocket_message_t* close = TakeMessage(&type, &payload);
  ASSERT_NE(close, nullptr);
  EXPECT_EQ(type, LOOM_SERVE_WEBSOCKET_CLOSE);
  IREE_ASSERT_OK(loom_serve_websocket_reply_close(socket_, close, &delivery));
  ASSERT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED);
  loom_serve_websocket_finish(socket_);
  socket_ = nullptr;
  loom_serve_websocket_message_release(close);

  std::string response;
  IREE_ASSERT_OK(client_.ReadToEnd(&response));
  const std::string expected =
      "HTTP/1.1 101 Switching Protocols\r\n"
      "Upgrade: websocket\r\n"
      "Connection: Upgrade\r\n"
      "Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n" +
      std::string("\x8A\x02hi\x88\x02\x03\xE8", 8);
  EXPECT_EQ(response, expected);
}

}  // namespace
