// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <atomic>
#include <string>
#include <thread>

#include "iree/async/util/proactor_pool.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/serve/testing/tcp_client.h"
#include "loom/serve/transport/http/listener.h"
#include "loom/serve/transport/http/server.h"

namespace {

class HttpTcpResponseTest : public ::testing::Test {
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
  }

  void TearDown() override {
    IREE_EXPECT_OK(loom_serve_http_listener_free(listener_));
    loom_serve_http_server_free(server_);
    iree_async_proactor_pool_release(pool_);
  }

  iree_status_t BeginHalfClosedRequest(loom_serve::testing::TcpClient* client) {
    IREE_RETURN_IF_ERROR(
        client->Connect(loom_serve_http_listener_address(listener_)));
    IREE_RETURN_IF_ERROR(client->Send(IREE_SV(
        "POST /response HTTP/1.1\r\nHost: local\r\nContent-Length: 5\r\n")));
    IREE_RETURN_IF_ERROR(client->Send(IREE_SV("\r\nhe")));
    IREE_RETURN_IF_ERROR(client->Send(IREE_SV("llo")));
    return client->ShutdownWrite();
  }

  iree_status_t ReadVersionPrefix(loom_serve::testing::TcpClient* client,
                                  std::string* response) {
    std::atomic<bool> complete{false};
    std::thread owner([this, &complete] {
      while (!complete.load(std::memory_order_acquire)) {
        // The production owner revisits claimed connections on every wake.
        // One such turn consumes EOF_PENDING and admits the version prefix.
        loom_serve_http_server_take_request(server_);
        std::this_thread::yield();
      }
    });
    iree_status_t status =
        client->ReadAtLeast(IREE_SV("HTTP/1.1 ").size, response);
    complete.store(true, std::memory_order_release);
    owner.join();
    return status;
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

  // Shared threaded progress for the shipping listener and HTTP owner.
  iree_async_proactor_pool_t* pool_ = nullptr;
  // HTTP owner admitting one real stream carrier at a time.
  loom_serve_http_server_t* server_ = nullptr;
  // IPv4 loopback binding providing parser-owned receive storage.
  loom_serve_http_listener_t* listener_ = nullptr;
};

TEST_F(HttpTcpResponseTest, FinalReplyCompletesPrefixAfterWriteShutdown) {
  loom_serve::testing::TcpClient client;
  std::string response;
  IREE_ASSERT_OK(BeginHalfClosedRequest(&client));
  auto* claim = TakeClaim();
  ASSERT_NE(claim, nullptr);
  IREE_ASSERT_OK(ReadVersionPrefix(&client, &response));
  EXPECT_EQ(response, "HTTP/1.1 ");
  EXPECT_TRUE(iree_string_view_equal(
      loom_serve_http_request_body_text(loom_serve_http_claim_request(claim)),
      IREE_SV("hello")));
  const iree_string_pair_t field = {
      .key = IREE_SV("Cache-Control"),
      .value = IREE_SV("no-store"),
  };
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_CREATED,
      .content_type = IREE_SV("application/json"),
      .fields = {1, &field},
  };
  const auto body = loom_serve_http_packet_from_bytes(IREE_SV("{\"ok\":true}"));
  bool delivered = false;
  IREE_ASSERT_OK(loom_serve_http_claim_reply(claim, &head, &body, &delivered));
  ASSERT_TRUE(delivered);
  IREE_ASSERT_OK(client.ReadToEnd(&response));
  EXPECT_EQ(response,
            "HTTP/1.1 201 Created\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 11\r\n"
            "Cache-Control: no-store\r\n"
            "Connection: close\r\n\r\n{\"ok\":true}");
}

TEST_F(HttpTcpResponseTest, BodyStreamCompletesPrefixAfterWriteShutdown) {
  loom_serve::testing::TcpClient client;
  std::string response;
  IREE_ASSERT_OK(BeginHalfClosedRequest(&client));
  auto* claim = TakeClaim();
  IREE_ASSERT_OK(ReadVersionPrefix(&client, &response));
  EXPECT_EQ(response, "HTTP/1.1 ");
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_ACCEPTED,
      .content_type = IREE_SV("application/octet-stream"),
  };
  const auto first = loom_serve_http_packet_from_bytes(IREE_SV("first"));
  loom_serve_http_stream_t* stream = nullptr;
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  IREE_ASSERT_OK(loom_serve_http_claim_start_body_stream(claim, &head, &first,
                                                         &stream, &delivery));
  ASSERT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED);
  const auto second = loom_serve_http_packet_from_bytes(IREE_SV("second"));
  IREE_ASSERT_OK(loom_serve_http_stream_send(stream, &second, &delivery));
  ASSERT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED);
  loom_serve_http_stream_finish(stream);
  IREE_ASSERT_OK(client.ReadToEnd(&response));
  EXPECT_EQ(response,
            "HTTP/1.1 202 Accepted\r\n"
            "Content-Type: application/octet-stream\r\n"
            "Connection: close\r\n\r\nfirstsecond");
}

TEST_F(HttpTcpResponseTest, ChunkedStreamCompletesPrefixAfterWriteShutdown) {
  loom_serve::testing::TcpClient client;
  std::string response;
  IREE_ASSERT_OK(BeginHalfClosedRequest(&client));
  auto* claim = TakeClaim();
  IREE_ASSERT_OK(ReadVersionPrefix(&client, &response));
  EXPECT_EQ(response, "HTTP/1.1 ");
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
      .content_type = IREE_SV("audio/pcm;rate=24000;channels=1"),
  };
  const iree_string_view_t trailer_names[] = {
      IREE_SV("Loom-Request-Metrics"),
  };
  loom_serve_http_chunked_stream_t* stream = nullptr;
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  IREE_ASSERT_OK(loom_serve_http_claim_start_chunked_stream(
      claim, &head,
      (iree_string_view_list_t){IREE_ARRAYSIZE(trailer_names), trailer_names},
      IREE_SV("first"), &stream, &delivery));
  ASSERT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED);
  IREE_ASSERT_OK(loom_serve_http_chunked_stream_send(stream, IREE_SV("second"),
                                                     &delivery));
  ASSERT_EQ(delivery, LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED);
  const iree_string_pair_t trailer = {
      .key = trailer_names[0],
      .value = IREE_SV("{\"complete\":true}"),
  };
  bool delivered = false;
  IREE_ASSERT_OK(loom_serve_http_chunked_stream_finish(
      stream, (iree_string_pair_list_t){1, &trailer}, &delivered));
  ASSERT_TRUE(delivered);
  IREE_ASSERT_OK(client.ReadToEnd(&response));
  EXPECT_EQ(response,
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: audio/pcm;rate=24000;channels=1\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Trailer: Loom-Request-Metrics\r\n"
            "Connection: close\r\n\r\n"
            "5\r\nfirst\r\n6\r\nsecond\r\n"
            "0\r\nLoom-Request-Metrics: {\"complete\":true}\r\n\r\n");
}

TEST_F(HttpTcpResponseTest, EventStreamCompletesPrefixAfterWriteShutdown) {
  loom_serve::testing::TcpClient client;
  std::string response;
  IREE_ASSERT_OK(BeginHalfClosedRequest(&client));
  auto* claim = TakeClaim();
  IREE_ASSERT_OK(ReadVersionPrefix(&client, &response));
  EXPECT_EQ(response, "HTTP/1.1 ");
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
  IREE_ASSERT_OK(client.ReadToEnd(&response));
  EXPECT_EQ(response,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            "Connection: close\r\n\r\ndata: first\n\ndata: second\n\n");
}

}  // namespace
