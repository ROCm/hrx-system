// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/transport/websocket/connection.h"

#include <sys/socket.h>
#include <unistd.h>

#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "iree/base/threading/notification.h"
#include "iree/task/executor.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/testing/worker_gate.h"
#include "loom/serve/transport/http/listener.h"
#include "loom/serve/transport/websocket/handshake.h"

namespace {

struct loom_serve_websocket_message_deleter_t {
  void operator()(loom_serve_websocket_message_t* message) const {
    loom_serve_websocket_message_release(message);
  }
};
using Message = std::unique_ptr<loom_serve_websocket_message_t,
                                loom_serve_websocket_message_deleter_t>;

std::string ClientFrame(uint8_t type, const std::string& payload,
                        bool final = true) {
  std::string bytes(1, static_cast<char>((final ? 0x80 : 0) | type));
  if (payload.size() < 126) {
    bytes.push_back(static_cast<char>(0x80 | payload.size()));
  } else {
    const size_t width = payload.size() <= 65535 ? 2 : 8;
    bytes.push_back(static_cast<char>(0x80 | (width == 2 ? 126 : 127)));
    for (size_t i = 0; i < width; ++i) {
      bytes.push_back(static_cast<char>(static_cast<uint64_t>(payload.size()) >>
                                        (8 * (width - i - 1))));
    }
  }
  constexpr uint8_t mask[] = {0x37, 0xFA, 0x21, 0x3D};
  bytes.append(reinterpret_cast<const char*>(mask), sizeof(mask));
  for (size_t i = 0; i < payload.size(); ++i) {
    bytes.push_back(payload[i] ^ mask[i % 4]);
  }
  return bytes;
}

std::string Copy(iree_const_byte_span_t bytes) {
  return std::string(reinterpret_cast<const char*>(bytes.data),
                     bytes.data_length);
}

class WebSocketConnectionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        2, nullptr, iree_async_proactor_pool_options_default(),
        iree_allocator_system(), &pool_));
    auto options = loom_serve_http_server_options_default();
    options.connection_capacity = 2;
    IREE_ASSERT_OK(loom_serve_http_server_allocate(
        pool_, &options, iree_allocator_system(), &server_));
    auto listen = loom_serve_http_listener_options_default();
    listen.address = IREE_SV("127.0.0.1:0");
    IREE_ASSERT_OK(loom_serve_http_listener_allocate(
        server_, &listen, iree_allocator_system(), &listener_));
  }

  void TearDown() override {
    if (socket_) {
      loom_serve_websocket_abort(socket_);
    }
    if (client_ >= 0) {
      EXPECT_EQ(close(client_), 0);
    }
    IREE_EXPECT_OK(loom_serve_http_listener_free(listener_));
    loom_serve_http_server_free(server_);
    iree_async_proactor_pool_release(pool_);
  }

  void Open(loom_serve_websocket_limits_t limits =
                loom_serve_websocket_limits_default(),
            bool half_close = false,
            const std::string& adjacent_frame = std::string(),
            bool expect_accepted = true) {
    const auto* address = loom_serve_http_listener_address(listener_);
    const auto* native = reinterpret_cast<const sockaddr*>(address->storage);
    client_ = socket(native->sa_family, SOCK_STREAM | SOCK_CLOEXEC, 0);
    ASSERT_GE(client_, 0);
    ASSERT_EQ(connect(client_, native, address->length), 0);
    const std::string request_bytes =
        "GET /stream HTTP/1.1\r\nHost: local\r\n"
        "Connection: Upgrade\r\nUpgrade: websocket\r\n"
        "Sec-WebSocket-Version: 13\r\n"
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n";
    ASSERT_TRUE(Write(request_bytes + adjacent_frame));
    loom_serve_http_claim_t* connection = nullptr;
    auto* notification = loom_serve_http_server_notification(server_);
    while (!connection) {
      const auto token = iree_notification_prepare_wait(notification);
      connection = loom_serve_http_server_take_request(server_);
      if (connection) {
        iree_notification_cancel_wait(notification);
      } else {
        iree_notification_commit_wait(notification, token, IREE_DURATION_ZERO,
                                      IREE_TIME_INFINITE_FUTURE);
      }
    }
    loom_serve_websocket_handshake_t handshake;
    IREE_ASSERT_OK(loom_serve_websocket_handshake_prepare(
        connection, iree_string_view_empty(), &handshake));
    if (half_close) {
      const auto token = iree_notification_prepare_wait(notification);
      ASSERT_EQ(shutdown(client_, SHUT_WR), 0);
      iree_notification_commit_wait(notification, token, IREE_DURATION_ZERO,
                                    IREE_TIME_INFINITE_FUTURE);
    }
    IREE_ASSERT_OK(loom_serve_websocket_accept(
        connection, &handshake, limits, iree_allocator_system(), &socket_));
    if (half_close || !expect_accepted) {
      EXPECT_EQ(socket_, nullptr);
      return;
    }
    ASSERT_NE(socket_, nullptr);
    const std::string response =
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n";
    EXPECT_EQ(ReadBytes(response.size()), response);
  }

  ::testing::AssertionResult Write(const std::string& bytes) {
    size_t position = 0;
    while (position < bytes.size()) {
      const ssize_t count = send(client_, bytes.data() + position,
                                 bytes.size() - position, MSG_NOSIGNAL);
      if (count <= 0) {
        return ::testing::AssertionFailure()
               << "send failed: " << strerror(errno);
      }
      position += count;
    }
    return ::testing::AssertionSuccess();
  }

  std::string ReadBytes(size_t length) {
    std::string bytes(length, '\0');
    size_t position = 0;
    while (position < length) {
      const ssize_t count =
          recv(client_, bytes.data() + position, length - position, 0);
      EXPECT_GT(count, 0);
      if (count <= 0) {
        break;
      }
      position += count;
    }
    bytes.resize(position);
    return bytes;
  }

  iree_status_t SendMessage(loom_serve_websocket_message_type_t type,
                            iree_const_byte_span_t payload) {
    loom_serve_transport_delivery_t delivery =
        LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
    IREE_RETURN_IF_ERROR(
        loom_serve_websocket_send(socket_, type, payload, &delivery));
    return delivery == LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED
               ? iree_ok_status()
               : iree_make_status(IREE_STATUS_UNAVAILABLE,
                                  "WebSocket test frame was not accepted");
  }

  iree_status_t SendClose(uint16_t code, iree_string_view_t reason) {
    loom_serve_transport_delivery_t delivery =
        LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
    IREE_RETURN_IF_ERROR(
        loom_serve_websocket_close(socket_, code, reason, &delivery));
    return delivery == LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED
               ? iree_ok_status()
               : iree_make_status(IREE_STATUS_UNAVAILABLE,
                                  "WebSocket test close was not accepted");
  }

  iree_status_t ReplyClose(const loom_serve_websocket_message_t* message) {
    loom_serve_transport_delivery_t delivery =
        LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
    IREE_RETURN_IF_ERROR(
        loom_serve_websocket_reply_close(socket_, message, &delivery));
    return delivery == LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED
               ? iree_ok_status()
               : iree_make_status(
                     IREE_STATUS_UNAVAILABLE,
                     "WebSocket test close reply was not accepted");
  }

  Message AwaitMessage(loom_serve_websocket_message_type_t* type,
                       iree_const_byte_span_t* payload) {
    auto* notification = loom_serve_http_server_notification(server_);
    while (true) {
      const auto token = iree_notification_prepare_wait(notification);
      auto* message = loom_serve_websocket_take(socket_, type, payload);
      if (message || !loom_serve_websocket_is_open(socket_)) {
        iree_notification_cancel_wait(notification);
        return Message(message);
      }
      iree_notification_commit_wait(notification, token, IREE_DURATION_ZERO,
                                    IREE_TIME_INFINITE_FUTURE);
    }
  }

  void ExpectMessage(loom_serve_websocket_message_type_t expected_type,
                     const std::string& expected_payload) {
    loom_serve_websocket_message_type_t type;
    iree_const_byte_span_t payload;
    auto message = AwaitMessage(&type, &payload);
    ASSERT_NE(message, nullptr);
    EXPECT_EQ(type, expected_type);
    EXPECT_EQ(Copy(payload), expected_payload);
  }

  void AwaitFailure() {
    iree_notification_await(
        loom_serve_http_server_notification(server_),
        [](void* value) {
          return !loom_serve_websocket_is_open(
              static_cast<loom_serve_websocket_t*>(value));
        },
        socket_, iree_infinite_timeout());
  }

  void AwaitConnectionReclamation(uint64_t previous_capacity_value) {
    iree_async_semaphore_t* capacity =
        loom_serve_http_server_capacity_semaphore(server_);
    auto* notification = loom_serve_http_server_notification(server_);
    while (iree_async_semaphore_query(capacity) == previous_capacity_value) {
      const auto token = iree_notification_prepare_wait(notification);
      EXPECT_EQ(loom_serve_http_server_take_request(server_), nullptr);
      if (iree_async_semaphore_query(capacity) != previous_capacity_value) {
        iree_notification_cancel_wait(notification);
      } else {
        iree_notification_commit_wait(notification, token, IREE_DURATION_ZERO,
                                      IREE_TIME_INFINITE_FUTURE);
      }
    }
  }

  // Shared I/O workers retained until all connections and callbacks retire.
  iree_async_proactor_pool_t* pool_ = nullptr;
  // Owner of both HTTP requests and upgraded receivers.
  loom_serve_http_server_t* server_ = nullptr;
  // Independently retired real TCP listener.
  loom_serve_http_listener_t* listener_ = nullptr;
  // Sole application owner after upgrade acceptance.
  loom_serve_websocket_t* socket_ = nullptr;
  // Actual client peer, closed independently to exercise failure ownership.
  int client_ = -1;
};

TEST_F(WebSocketConnectionTest,
       FrameAdjacentToHandshakeIsReplayedBeforeAcceptance) {
  Open(loom_serve_websocket_limits_default(), false, ClientFrame(1, "first"));
  ExpectMessage(LOOM_SERVE_WEBSOCKET_TEXT, "first");
}

TEST_F(WebSocketConnectionTest,
       InvalidAdjacentFramePreventsUpgradeResponsePublication) {
  Open(loom_serve_websocket_limits_default(), false, std::string("\x81\x00", 2),
       false);
  char byte;
  EXPECT_LE(recv(client_, &byte, 1, 0), 0);
}

TEST_F(WebSocketConnectionTest, FragmentsPermitPingAndSplitUtf8Characters) {
  Open();
  ASSERT_TRUE(Write(ClientFrame(1, std::string("hello \xE2", 7), false) +
                    ClientFrame(9, "ping")));
  ExpectMessage(LOOM_SERVE_WEBSOCKET_PING, "ping");
  IREE_ASSERT_OK(SendMessage(LOOM_SERVE_WEBSOCKET_PONG,
                             iree_make_const_byte_span("ping", 4)));
  EXPECT_EQ(ReadBytes(6), std::string("\x8A\x04ping", 6));
  ASSERT_TRUE(Write(ClientFrame(0, std::string("\x82\xAC", 2))));
  ExpectMessage(LOOM_SERVE_WEBSOCKET_TEXT, "hello €");
  ASSERT_TRUE(Write(ClientFrame(1, "", false) + ClientFrame(0, "") +
                    ClientFrame(10, "")));
  ExpectMessage(LOOM_SERVE_WEBSOCKET_TEXT, "");
  ExpectMessage(LOOM_SERVE_WEBSOCKET_PONG, "");
}

TEST_F(WebSocketConnectionTest, AllPayloadLengthEncodingsAndMaskOffsets) {
  Open();
  for (size_t length :
       {size_t{0}, size_t{125}, size_t{126}, size_t{65535}, size_t{65536}}) {
    SCOPED_TRACE(length);
    std::string payload(length, '\0');
    for (size_t i = 0; i < length; ++i) {
      payload[i] = static_cast<char>(i);
    }
    const std::string frame = ClientFrame(2, payload);
    // Separate small header writes and a payload larger than the receive pool
    // exercise the real ordered carrier across arbitrary delivery boundaries.
    for (size_t i = 0; i < 6; ++i) {
      ASSERT_TRUE(Write(frame.substr(i, 1)));
    }
    ASSERT_TRUE(Write(frame.substr(6)));
    ExpectMessage(LOOM_SERVE_WEBSOCKET_BINARY, payload);
  }
}

TEST_F(WebSocketConnectionTest,
       TakenMessageSurvivesFinishAndHttpSlotReclamation) {
  Open();
  ASSERT_TRUE(Write(ClientFrame(1, "borrowed")));
  loom_serve_websocket_message_type_t type;
  iree_const_byte_span_t held;
  auto message = AwaitMessage(&type, &held);
  ASSERT_NE(message, nullptr);
  ASSERT_EQ(type, LOOM_SERVE_WEBSOCKET_TEXT);
  const uint64_t capacity_value = iree_async_semaphore_query(
      loom_serve_http_server_capacity_semaphore(server_));
  ASSERT_TRUE(Write(ClientFrame(8, std::string("\x03\xE8", 2))));
  iree_const_byte_span_t close_payload;
  auto close_message = AwaitMessage(&type, &close_payload);
  ASSERT_NE(close_message, nullptr);
  ASSERT_EQ(type, LOOM_SERVE_WEBSOCKET_CLOSE);
  IREE_ASSERT_OK(ReplyClose(close_message.get()));
  close_message.reset();
  loom_serve_websocket_finish(socket_);
  socket_ = nullptr;
  AwaitConnectionReclamation(capacity_value);
  EXPECT_EQ(Copy(held), "borrowed");
  EXPECT_EQ(ReadBytes(4), std::string("\x88\x02\x03\xE8", 4));
  message.reset();
}

TEST_F(WebSocketConnectionTest,
       FinishDrainsCopiedFramesAfterCallerPayloadChanges) {
  Open();
  std::string payload(65536, 'z');
  IREE_ASSERT_OK(
      SendMessage(LOOM_SERVE_WEBSOCKET_BINARY,
                  iree_make_const_byte_span(payload.data(), payload.size())));
  IREE_ASSERT_OK(SendClose(1000, iree_string_view_empty()));
  payload.assign(payload.size(), 'q');
  ASSERT_TRUE(Write(ClientFrame(8, std::string("\x03\xE8", 2))));
  loom_serve_websocket_message_type_t type;
  iree_const_byte_span_t close_payload;
  auto close_message = AwaitMessage(&type, &close_payload);
  ASSERT_NE(close_message, nullptr);
  ASSERT_EQ(type, LOOM_SERVE_WEBSOCKET_CLOSE);
  loom_serve_websocket_finish(socket_);
  socket_ = nullptr;
  EXPECT_EQ(ReadBytes(10), std::string("\x82\x7F\0\0\0\0\0\x01\0\0", 10));
  EXPECT_EQ(ReadBytes(65536), std::string(65536, 'z'));
  EXPECT_EQ(ReadBytes(4), std::string("\x88\x02\x03\xE8", 4));
  close_message.reset();
  char byte;
  EXPECT_EQ(recv(client_, &byte, 1, 0), 0);
}

TEST_F(WebSocketConnectionTest,
       OutboundLengthEncodingsAreUnmaskedAndCanonical) {
  Open();
  const std::pair<size_t, std::string> cases[] = {
      {0, std::string("\x82\x00", 2)},
      {125, std::string("\x82\x7D", 2)},
      {126, std::string("\x82\x7E\x00\x7E", 4)},
      {65535, std::string("\x82\x7E\xFF\xFF", 4)},
      {65536, std::string("\x82\x7F\0\0\0\0\0\x01\0\0", 10)},
  };
  for (const auto& [length, header] : cases) {
    SCOPED_TRACE(length);
    const std::string payload(length, 'a');
    IREE_ASSERT_OK(
        SendMessage(LOOM_SERVE_WEBSOCKET_BINARY,
                    iree_make_const_byte_span(payload.data(), payload.size())));
    EXPECT_EQ(ReadBytes(header.size() + length), header + payload);
  }
}

TEST_F(WebSocketConnectionTest,
       OutboundValidationAndCloseStateAreProtocolOwned) {
  Open();
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  EXPECT_TRUE(loom_serve_websocket_can_send(socket_, 125));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_websocket_send(socket_, LOOM_SERVE_WEBSOCKET_TEXT,
                                iree_make_const_byte_span("\xC0\x80", 2),
                                &delivery));
  const std::string oversized_control(126, 'x');
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_websocket_send(
                            socket_, LOOM_SERVE_WEBSOCKET_PING,
                            iree_make_const_byte_span(oversized_control.data(),
                                                      oversized_control.size()),
                            &delivery));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_websocket_send(socket_, LOOM_SERVE_WEBSOCKET_CLOSE,
                                iree_const_byte_span_empty(), &delivery));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_websocket_send(socket_, (loom_serve_websocket_message_type_t)7,
                                iree_const_byte_span_empty(), &delivery));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_websocket_close(socket_, 1005, iree_string_view_empty(),
                                 &delivery));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_websocket_close(socket_, 0, IREE_SV("reason"), &delivery));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_websocket_close(
          socket_, 1000, iree_make_string_view(oversized_control.data(), 124),
          &delivery));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_websocket_close(socket_, 1000,
                                 iree_make_string_view("\xFF", 1), &delivery));

  IREE_ASSERT_OK(SendClose(3000, IREE_SV("bye")));
  EXPECT_FALSE(loom_serve_websocket_can_send(socket_, 0));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_FAILED_PRECONDITION,
      loom_serve_websocket_close(socket_, 1000, iree_string_view_empty(),
                                 &delivery));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_FAILED_PRECONDITION,
      loom_serve_websocket_send(socket_, LOOM_SERVE_WEBSOCKET_BINARY,
                                iree_const_byte_span_empty(), &delivery));

  ASSERT_TRUE(Write(ClientFrame(8, std::string("\x03\xE8", 2))));
  loom_serve_websocket_message_type_t type;
  iree_const_byte_span_t close_payload;
  auto close_message = AwaitMessage(&type, &close_payload);
  ASSERT_NE(close_message, nullptr);
  ASSERT_EQ(type, LOOM_SERVE_WEBSOCKET_CLOSE);
  loom_serve_websocket_finish(socket_);
  socket_ = nullptr;
  EXPECT_EQ(ReadBytes(7), std::string("\x88\x05\x0B\xB8"
                                      "bye",
                                      7));
}

TEST_F(WebSocketConnectionTest, HalfCloseDuringUpgradeStillRetiresTheReceiver) {
  Open(loom_serve_websocket_limits_default(), true);
  EXPECT_EQ(socket_, nullptr);
}

TEST_F(WebSocketConnectionTest,
       CloseCanInterruptFragmentsAndFinishTheHandshake) {
  Open();
  const std::string close_payload("\x03\xE8", 2);
  ASSERT_TRUE(Write(ClientFrame(1, "unfinished", false) +
                    ClientFrame(8, close_payload)));
  loom_serve_websocket_message_type_t type;
  iree_const_byte_span_t payload;
  auto message = AwaitMessage(&type, &payload);
  ASSERT_NE(message, nullptr);
  ASSERT_EQ(type, LOOM_SERVE_WEBSOCKET_CLOSE);
  EXPECT_TRUE(loom_serve_websocket_peer_closed(socket_));
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_FAILED_PRECONDITION,
      loom_serve_websocket_send(socket_, LOOM_SERVE_WEBSOCKET_BINARY,
                                iree_const_byte_span_empty(), &delivery));
  IREE_ASSERT_OK(ReplyClose(message.get()));
  loom_serve_websocket_finish(socket_);
  socket_ = nullptr;
  EXPECT_EQ(ReadBytes(4), std::string("\x88\x02\x03\xE8", 4));
  message.reset();
  char byte;
  EXPECT_EQ(recv(client_, &byte, 1, 0), 0);
}

TEST_F(WebSocketConnectionTest, QueueBoundsCountEmptyMessages) {
  auto limits = loom_serve_websocket_limits_default();
  limits.message_capacity = 2;
  Open(limits);
  ASSERT_TRUE(
      Write(ClientFrame(9, "") + ClientFrame(9, "") + ClientFrame(9, "")));
  AwaitFailure();
  ExpectMessage(LOOM_SERVE_WEBSOCKET_PING, "");
  ExpectMessage(LOOM_SERVE_WEBSOCKET_PING, "");
}

TEST_F(WebSocketConnectionTest, QueueBoundsAllocatedBytesAcrossMessages) {
  auto limits = loom_serve_websocket_limits_default();
  limits.message_byte_capacity = limits.retained_byte_capacity = 256;
  Open(limits);
  ASSERT_TRUE(
      Write(ClientFrame(2, std::string(256, 'a')) + ClientFrame(2, "b")));
  AwaitFailure();
  ExpectMessage(LOOM_SERVE_WEBSOCKET_BINARY, std::string(256, 'a'));
}

TEST_F(WebSocketConnectionTest, FragmentedMessageCannotExceedItsOwnBudget) {
  auto limits = loom_serve_websocket_limits_default();
  limits.message_byte_capacity = 125;
  Open(limits);
  ASSERT_TRUE(Write(ClientFrame(1, std::string(80, 'a'), false) +
                    ClientFrame(0, std::string(46, 'b'))));
  AwaitFailure();
}

TEST_F(WebSocketConnectionTest, TakenMessagesKeepRecordCreditUntilRelease) {
  auto limits = loom_serve_websocket_limits_default();
  limits.message_capacity = 2;
  Open(limits);
  ASSERT_TRUE(Write(ClientFrame(1, "held")));
  loom_serve_websocket_message_type_t type;
  iree_const_byte_span_t payload;
  auto held = AwaitMessage(&type, &payload);
  ASSERT_NE(held, nullptr);
  ASSERT_TRUE(Write(ClientFrame(9, "control")));
  ExpectMessage(LOOM_SERVE_WEBSOCKET_PING, "control");
  EXPECT_EQ(Copy(payload), "held");
  ASSERT_TRUE(Write(ClientFrame(9, "one") + ClientFrame(9, "two")));
  AwaitFailure();
  ExpectMessage(LOOM_SERVE_WEBSOCKET_PING, "one");
  EXPECT_EQ(Copy(payload), "held");
}

TEST_F(WebSocketConnectionTest, TakenMessagesKeepPayloadCreditUntilRelease) {
  auto limits = loom_serve_websocket_limits_default();
  limits.message_byte_capacity = limits.retained_byte_capacity = 256;
  Open(limits);
  ASSERT_TRUE(Write(ClientFrame(2, std::string(256, 'a'))));
  loom_serve_websocket_message_type_t type;
  iree_const_byte_span_t payload;
  auto held = AwaitMessage(&type, &payload);
  ASSERT_NE(held, nullptr);
  ASSERT_TRUE(Write(ClientFrame(2, "b")));
  AwaitFailure();
  EXPECT_EQ(Copy(payload), std::string(256, 'a'));
}

// A real shared-worker borrower, joined after its release callback. The gate
// controlling worker admission is separate from the job and protocol owner.
class WebSocketReadJob {
 public:
  ~WebSocketReadJob() {
    if (scheduled_) {
      Wait();
    }
  }

  void Schedule(iree_task_executor_t* executor,
                iree_const_byte_span_t payload) {
    payload_ = payload;
    iree_task_process_initialize(
        [](iree_task_process_t* process, const iree_task_worker_context_t*,
           iree_task_process_drain_result_t* result) {
          auto* job = static_cast<WebSocketReadJob*>(process->user_data);
          job->copy_ = Copy(job->payload_);
          result->did_work = true;
          result->completed = true;
          return iree_ok_status();
        },
        0, 1, &process_);
    process_.user_data = this;
    process_.completion_fn = [](iree_task_process_t*, iree_status_t status) {
      IREE_EXPECT_OK(status);
    };
    process_.release_fn = [](iree_task_process_t* process) {
      auto* job = static_cast<WebSocketReadJob*>(process->user_data);
      std::lock_guard<std::mutex> lock(job->mutex_);
      job->released_ = true;
      job->condition_.notify_all();
    };
    scheduled_ = true;
    iree_task_executor_schedule_process(executor, &process_);
  }

  const std::string& Wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    condition_.wait(lock, [&] { return released_; });
    return copy_;
  }

 private:
  // Intrusive process storage retained until the final release callback.
  iree_task_process_t process_ = {};
  // Borrowed immutable network payload held by the application's receipt.
  iree_const_byte_span_t payload_ = iree_const_byte_span_empty();
  // Worker result visible to the caller only after release publication.
  std::string copy_;
  // Joins the release callback's last access with the outer test caller.
  std::mutex mutex_;
  // Explicit final release notification without wall-clock polling.
  std::condition_variable condition_;
  // Owner-only fact distinguishing an unused job from accepted work.
  bool scheduled_ = false;
  // Publication under mutex after the executor relinquishes job storage.
  bool released_ = false;
};

class WebSocketBorrowTest : public WebSocketConnectionTest,
                            public ::testing::WithParamInterface<size_t> {};

TEST_P(WebSocketBorrowTest, LaterControlsPassAnAcceptedCpuBorrower) {
  Open();
  const std::string audio(4096, 'a');
  ASSERT_TRUE(Write(ClientFrame(2, audio)));
  loom_serve_websocket_message_type_t type;
  iree_const_byte_span_t payload;
  auto held = AwaitMessage(&type, &payload);
  ASSERT_NE(held, nullptr);

  iree_task_topology_t topology;
  iree_task_topology_initialize_from_group_count(
      GetParam(), iree_allocator_system(), &topology);
  iree_task_executor_options_t options;
  iree_task_executor_options_initialize(&options);
  iree_task_executor_t* raw_executor = nullptr;
  auto status = iree_task_executor_create(
      options, &topology, iree_allocator_system(), &raw_executor);
  iree_task_topology_deinitialize(&topology);
  IREE_ASSERT_OK(status);
  std::unique_ptr<iree_task_executor_t, decltype(&iree_task_executor_release)>
      executor(raw_executor, iree_task_executor_release);
  WebSocketReadJob job;
  std::vector<std::unique_ptr<loom_runtime::testing::WorkerGate>> gates;
  for (size_t i = 0; i < GetParam(); ++i) {
    gates.emplace_back(
        std::make_unique<loom_runtime::testing::WorkerGate>(executor.get()));
  }
  job.Schedule(executor.get(), payload);

  const std::string cancel = R"({"type":"response.cancel"})";
  ASSERT_TRUE(Write(ClientFrame(1, cancel)));
  ExpectMessage(LOOM_SERVE_WEBSOCKET_TEXT, cancel);
  ASSERT_EQ(shutdown(client_, SHUT_WR), 0);
  AwaitFailure();
  const uint64_t capacity_value = iree_async_semaphore_query(
      loom_serve_http_server_capacity_semaphore(server_));
  loom_serve_websocket_abort(socket_);
  socket_ = nullptr;
  AwaitConnectionReclamation(capacity_value);

  for (const auto& gate : gates) {
    gate->Open();
  }
  EXPECT_EQ(job.Wait(), audio);
  held.reset();
}

INSTANTIATE_TEST_SUITE_P(SharedWorkers, WebSocketBorrowTest,
                         ::testing::Values(1u, 8u));

class WebSocketMalformedTest
    : public WebSocketConnectionTest,
      public ::testing::WithParamInterface<std::string> {};

TEST_P(WebSocketMalformedTest, FailsOnlyTheMalformedPeer) {
  Open();
  ASSERT_TRUE(Write(GetParam()));
  AwaitFailure();
  loom_serve_websocket_abort(socket_);
  socket_ = nullptr;
  ASSERT_EQ(close(client_), 0);
  client_ = -1;
  Open();
  ASSERT_TRUE(Write(ClientFrame(1, "healthy")));
  ExpectMessage(LOOM_SERVE_WEBSOCKET_TEXT, "healthy");
}

std::vector<std::string> MalformedFrames() {
  std::vector<std::string> frames = {
      std::string("\x81\x00", 2),             // Unmasked.
      std::string("\xC1\x80", 2),             // Unnegotiated RSV.
      std::string("\x09\x80", 2),             // Fragmented control.
      std::string("\x89\xFE", 2),             // Oversized control.
      std::string("\x82\xFE\0\x01maskx", 9),  // Noncanonical 16-bit length.
      std::string("\x82\xFF\0\0\0\0\0\0\0\x01maskx", 15),
      std::string("\x82\xFF\x80\0\0\0\0\0\0\0mask", 14),
      ClientFrame(0, "unexpected"),
      ClientFrame(1, "start", false) + ClientFrame(2, "new"),
      ClientFrame(1, std::string("\xC0\x80", 2)),  // Overlong UTF-8.
      ClientFrame(1, std::string("\xE2", 1)),      // Incomplete UTF-8.
      ClientFrame(8, "x"),
      ClientFrame(8, std::string("\x03\xED", 2)),  // Reserved 1005.
      ClientFrame(8, std::string("\x03\xE8\xFF", 3)),
      ClientFrame(8, "") + ClientFrame(1, "after close"),
  };
  for (uint8_t opcode : {3, 4, 5, 6, 7, 11, 12, 13, 14, 15}) {
    frames.push_back(ClientFrame(opcode, ""));
  }
  return frames;
}

INSTANTIATE_TEST_SUITE_P(Protocol, WebSocketMalformedTest,
                         ::testing::ValuesIn(MalformedFrames()));

}  // namespace
