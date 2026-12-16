// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 WITH LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/http.h"

#include <sys/socket.h>
#include <unistd.h>

#include <string>

#include "iree/async/util/proactor_pool.h"
#include "iree/base/threading/notification.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/serve/testing/http_harness.h"
#include "loom/serve/transport/http/listener.h"
#include "loom/serve/transport/http/server.h"
#include "loom/service/outcome.h"

namespace {

class SpeechHttpTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        1, nullptr, iree_async_proactor_pool_options_default(),
        iree_allocator_system(), &pool_));
    const auto options = loom_serve_http_server_options_default();
    IREE_ASSERT_OK(loom_serve_http_server_allocate(
        pool_, &options, iree_allocator_system(), &server_));
    auto listener_options = loom_serve_http_listener_options_default();
    listener_options.address = IREE_SV("127.0.0.1:0");
    IREE_ASSERT_OK(loom_serve_http_listener_allocate(
        server_, &listener_options, iree_allocator_system(), &listener_));
    IREE_ASSERT_OK(http_.Initialize(server_, listener_));
    IREE_ASSERT_OK(
        http_.Send("POST /v1/audio/speech HTTP/1.1\r\nHost: local\r\n"
                   "Content-Length: 2\r\n\r\n{}",
                   client_.put()));
    const loom_serve_http_request_t* request = nullptr;
    IREE_ASSERT_OK(http_.TakeRequest(client_.get(), &claim_, &request));
    ASSERT_NE(request, nullptr);
    IREE_ASSERT_OK(loom_serve_speech_http_consumer_allocate(
        claim_, {24000, 1}, 1, iree_allocator_system(), &consumer_));
    claim_ = nullptr;
  }

  void TearDown() override {
    if (client_.get() >= 0) {
      EXPECT_EQ(close(client_.release()), 0);
    }
    if (consumer_) {
      bool delivered = false;
      IREE_EXPECT_OK(
          consumer_->vtable->end(consumer_, LOOM_SERVICE_WORK_CANCELLED,
                                 nullptr, iree_ok_status(), {}, &delivered));
      EXPECT_FALSE(delivered);
      consumer_ = nullptr;
    }
    if (claim_) {
      loom_serve_http_claim_abort(claim_);
    }
    IREE_EXPECT_OK(loom_serve_http_listener_free(listener_));
    loom_serve_http_server_free(server_);
    iree_async_proactor_pool_release(pool_);
  }

  // Shared progress owner outliving the transport and its callbacks.
  iree_async_proactor_pool_t* pool_ = nullptr;
  // HTTP owner outliving the claimed request and speech consumer.
  loom_serve_http_server_t* server_ = nullptr;
  // Production TCP listener supplying the client transport.
  loom_serve_http_listener_t* listener_ = nullptr;
  // Explicit client and request readiness without timing deadlines.
  loom_serve::testing::HttpHarness http_;
  // Client socket owned until reset or fixture teardown.
  loom_serve::testing::HttpClient client_;
  // Claimed request owned here only until consumer allocation succeeds.
  loom_serve_http_claim_t* claim_ = nullptr;
  // HTTP-backed speech receipt consumed exactly once during teardown.
  loom_serve_speech_consumer_t* consumer_ = nullptr;
};

TEST_F(SpeechHttpTest, ClosedPublicationDoesNotConsumeTheEncodedBlock) {
  const float sample = 0.5f;
  const loom_serve_speech_block_t block = {
      .position = 0,
      .frame_count = 1,
      .samples = iree_make_const_byte_span(&sample, sizeof(sample)),
      .complete = false,
  };
  IREE_ASSERT_OK(consumer_->vtable->encode(consumer_, &block));
  loom_service_publication_t publication;
  IREE_ASSERT_OK(consumer_->vtable->publish(consumer_, &publication));
  ASSERT_EQ(publication, LOOM_SERVICE_PUBLICATION_MOVED);
  IREE_ASSERT_OK(consumer_->vtable->encode(consumer_, &block));

  const linger reset = {1, 0};
  ASSERT_EQ(
      setsockopt(client_.get(), SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)),
      0);
  ASSERT_EQ(close(client_.release()), 0);
  ASSERT_TRUE(iree_notification_await(
      loom_serve_http_server_notification(server_),
      [](void* self) {
        const auto* consumer =
            static_cast<const loom_serve_speech_consumer_t*>(self);
        return !consumer->vtable->is_open(consumer);
      },
      consumer_, iree_infinite_timeout()));

  IREE_ASSERT_OK(consumer_->vtable->publish(consumer_, &publication));
  EXPECT_EQ(publication, LOOM_SERVICE_PUBLICATION_CLOSED);
  EXPECT_FALSE(consumer_->vtable->is_open(consumer_));
}

}  // namespace
