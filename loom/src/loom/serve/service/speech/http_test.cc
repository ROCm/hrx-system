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
  }

  void Allocate(bool events, loom_serve_speech_format_t format = {24000, 1}) {
    const loom_serve_speech_http_profile_t profile = {
        .native_pcm = true,
        .event_stream = events,
    };
    IREE_ASSERT_OK(loom_serve_speech_http_consumer_allocate_profile(
        claim_, format, 1, profile, iree_allocator_system(), &consumer_));
    claim_ = nullptr;
  }

  void Publish(const loom_serve_speech_block_t& block,
               loom_service_publication_t expected) {
    IREE_ASSERT_OK(consumer_->vtable->encode(consumer_, &block));
    loom_service_publication_t publication;
    IREE_ASSERT_OK(consumer_->vtable->publish(consumer_, &publication));
    ASSERT_EQ(publication, expected);
  }

  void Finish(std::string* response,
              loom_service_work_result_t work = LOOM_SERVICE_WORK_COMPLETED) {
    const loom_serve_speech_request_statistics_t statistics = {};
    if (work == LOOM_SERVICE_WORK_COMPLETED) {
      ASSERT_TRUE(consumer_->vtable->can_end(consumer_));
    }
    bool delivered = false;
    iree_status_t status = consumer_->vtable->end(
        consumer_, work, &statistics,
        work == LOOM_SERVICE_WORK_COMPLETED
            ? iree_ok_status()
            : iree_status_from_code(IREE_STATUS_DATA_LOSS),
        {}, &delivered);
    consumer_ = nullptr;
    IREE_ASSERT_OK(status);
    ASSERT_TRUE(delivered);
    IREE_ASSERT_OK(http_.Read(client_.release(), false, response));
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
  IREE_ASSERT_OK(loom_serve_speech_http_consumer_allocate(
      claim_, {24000, 1}, 1, iree_allocator_system(), &consumer_));
  claim_ = nullptr;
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

TEST_F(SpeechHttpTest, StreamNativeGeometryAndCommitAfterRelease) {
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_speech_http_consumer_allocate(
          claim_, {44100, 2}, 1, iree_allocator_system(), &consumer_));
  ASSERT_EQ(consumer_, nullptr);
  ASSERT_NO_FATAL_FAILURE(Allocate(true, {44100, 2}));
  const float samples[] = {0.5f, -0.5f};
  loom_serve_speech_block_t block = {
      .frame_count = 1,
      .samples = iree_make_const_byte_span(samples, sizeof(samples)),
  };
  ASSERT_NO_FATAL_FAILURE(Publish(block, LOOM_SERVICE_PUBLICATION_MOVED));
  IREE_ASSERT_OK(http_.AwaitResponse(client_.get()));
  block.position = 1;
  block.complete = true;
  ASSERT_TRUE(consumer_->vtable->can_write(consumer_));
  ASSERT_NO_FATAL_FAILURE(Publish(block, LOOM_SERVICE_PUBLICATION_MOVED));
  std::string response;
  ASSERT_NO_FATAL_FAILURE(Finish(&response));
  EXPECT_NE(response.find("text/event-stream"), std::string::npos);
  const size_t first = response.find(
      "event: speech.audio.delta\ndata: {\"position\":0,\"frames\":1,"
      "\"sample_rate\":44100,\"channels\":2,\"audio\":\"AEAAwA==\"}\n\n");
  const size_t second = response.find(
      "event: speech.audio.delta\ndata: {\"position\":1,\"frames\":1,"
      "\"sample_rate\":44100,\"channels\":2,\"audio\":\"AEAAwA==\"}\n\n");
  const size_t done =
      response.find("event: speech.audio.done\ndata: {\"frames\":2}\n\n");
  EXPECT_LT(first, second);
  EXPECT_LT(second, done);
  EXPECT_NE(done, std::string::npos);
}

TEST_F(SpeechHttpTest, ReleaseFailureDoesNotPublishCompletion) {
  ASSERT_NO_FATAL_FAILURE(Allocate(true));
  ASSERT_NO_FATAL_FAILURE(
      Publish({.complete = true}, LOOM_SERVICE_PUBLICATION_EMPTY));
  IREE_ASSERT_OK(http_.CheckPending(client_.get()));
  std::string response;
  ASSERT_NO_FATAL_FAILURE(Finish(&response, LOOM_SERVICE_WORK_FAILED));
  EXPECT_NE(response.find("HTTP/1.1 500"), std::string::npos);
  EXPECT_EQ(response.find("speech.audio.done"), std::string::npos);
}

TEST_F(SpeechHttpTest, EmptyWaveformReportsContextExhaustionAfterRelease) {
  ASSERT_NO_FATAL_FAILURE(Allocate(true));
  const loom_serve_speech_block_t block = {
      .complete = true,
      .context_capacity = 32,
      .prompt_positions = 31,
      .generated_positions = 1,
      .context_exhausted = true,
  };
  ASSERT_NO_FATAL_FAILURE(Publish(block, LOOM_SERVICE_PUBLICATION_EMPTY));
  IREE_ASSERT_OK(http_.CheckPending(client_.get()));
  std::string response;
  ASSERT_NO_FATAL_FAILURE(Finish(&response));
  EXPECT_EQ(response.find("speech.audio.delta"), std::string::npos);
  EXPECT_NE(response.find("event: speech.audio.done\ndata: {\"frames\":0,"
                          "\"finish_reason\":\"length\",\"usage\":{"
                          "\"prompt_positions\":31,\"generated_positions\":1,"
                          "\"context_capacity\":32}}\n\n"),
            std::string::npos);
}

TEST_F(SpeechHttpTest, NativePcmPreservesInterleavedSamplesAndTrailer) {
  ASSERT_NO_FATAL_FAILURE(Allocate(false, {44100, 2}));
  const std::string pcm("\x00\x80\xff\x7f", 4);
  const loom_serve_speech_block_t block = {
      .frame_count = 1,
      .samples = iree_make_const_byte_span(pcm.data(), pcm.size()),
      .complete = true,
      .pcm16 = true,
  };
  ASSERT_NO_FATAL_FAILURE(Publish(block, LOOM_SERVICE_PUBLICATION_MOVED));
  std::string response;
  ASSERT_NO_FATAL_FAILURE(Finish(&response));
  EXPECT_NE(response.find("audio/pcm;rate=44100;channels=2"),
            std::string::npos);
  EXPECT_NE(response.find("4\r\n" + pcm + "\r\n0\r\nLoom-Request-Metrics: "),
            std::string::npos);
}

TEST_F(SpeechHttpTest, FinalWaveformStreamsBeforeItsTakeCommits) {
  ASSERT_NO_FATAL_FAILURE(Allocate(true));
  const float sample = 0.5f;
  uint8_t take[] = {1, 2, 3};
  const loom_serve_speech_block_t block = {
      .frame_count = 1,
      .samples = iree_make_const_byte_span(&sample, sizeof(sample)),
      .complete = true,
      .take = iree_make_const_byte_span(take, sizeof(take)),
      .context_capacity = 128,
      .prompt_positions = 32,
      .generated_positions = 2,
  };
  ASSERT_NO_FATAL_FAILURE(Publish(block, LOOM_SERVICE_PUBLICATION_MOVED));
  take[0] = 0;
  IREE_ASSERT_OK(http_.AwaitResponse(client_.get()));
  std::string response;
  ASSERT_NO_FATAL_FAILURE(Finish(&response));
  const size_t delta = response.find(
      "event: speech.audio.delta\ndata: {\"position\":0,\"frames\":1,"
      "\"sample_rate\":24000,\"channels\":1,\"audio\":\"AEA=\"}\n\n");
  const size_t done = response.find(
      "event: speech.audio.done\ndata: "
      "{\"frames\":1,\"finish_reason\":\"stop\","
      "\"usage\":{\"prompt_positions\":32,\"generated_positions\":2,"
      "\"context_capacity\":128},\"take\":\"AQID\"}\n\n");
  EXPECT_NE(delta, std::string::npos);
  EXPECT_NE(done, std::string::npos);
  EXPECT_LT(delta, done);
}

TEST_F(SpeechHttpTest, ReleaseFailureSuppressesEventAndTake) {
  ASSERT_NO_FATAL_FAILURE(Allocate(true));
  const uint8_t take[] = {1, 2, 3};
  const loom_serve_speech_block_t block = {
      .complete = true,
      .take = iree_make_const_byte_span(take, sizeof(take)),
  };
  ASSERT_NO_FATAL_FAILURE(Publish(block, LOOM_SERVICE_PUBLICATION_EMPTY));
  IREE_ASSERT_OK(http_.CheckPending(client_.get()));
  std::string response;
  ASSERT_NO_FATAL_FAILURE(Finish(&response, LOOM_SERVICE_WORK_FAILED));
  EXPECT_NE(response.find("HTTP/1.1 500"), std::string::npos);
  EXPECT_EQ(response.find("speech.audio.done"), std::string::npos);
  EXPECT_EQ(response.find("AQID"), std::string::npos);
}

TEST_F(SpeechHttpTest, VoiceReceiptIncludesTakeOnlyAfterRelease) {
  IREE_ASSERT_OK(loom_serve_speech_http_voice_consumer_allocate(
      claim_, IREE_SV("an \"id\""), iree_allocator_system(), &consumer_));
  claim_ = nullptr;
  const uint8_t take[] = {0, 255};
  const loom_serve_speech_block_t block = {
      .complete = true,
      .take = iree_make_const_byte_span(take, sizeof(take)),
  };
  ASSERT_NO_FATAL_FAILURE(Publish(block, LOOM_SERVICE_PUBLICATION_EMPTY));
  IREE_ASSERT_OK(http_.CheckPending(client_.get()));
  std::string response;
  ASSERT_NO_FATAL_FAILURE(Finish(&response));
  EXPECT_NE(response.find(R"({"id":"an \"id\"","take":"AP8="})"),
            std::string::npos);
}

}  // namespace
