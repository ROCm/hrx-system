// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/stream.h"

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/service/telemetry/record.h"

namespace {

TEST(SpeechStreamTest, InterleavedPcm16SurvivesProducerReuse) {
  loom_serve_speech_consumer_t sink;
  loom_serve_speech_stream_t* stream = nullptr;
  IREE_ASSERT_OK(loom_serve_speech_stream_allocate(
      {48000, 2, LOOM_SERVE_AUDIO_ENCODING_S16LE}, 1, iree_allocator_system(),
      &stream, &sink));
  // This stereo frame would be a NaN if interpreted as one F32 sample.
  uint8_t pcm[] = {0, 0x80, 0xff, 0x7f};
  const loom_serve_speech_block_t block = {
      .frame_count = 1,
      .samples = iree_make_const_byte_span(pcm, sizeof(pcm)),
  };
  IREE_ASSERT_OK(sink.encode(sink.self, &block));
  pcm[1] = 0;
  bool published = false;
  IREE_ASSERT_OK(sink.publish(sink.self, &published));
  ASSERT_TRUE(published);
  EXPECT_EQ(loom_serve_speech_stream_format(stream).encoding,
            LOOM_SERVE_AUDIO_ENCODING_S16LE);
  const auto* result = loom_serve_speech_stream_peek(stream);
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->frame_count, 1u);
  ASSERT_EQ(result->samples.data_length, 4u);
  EXPECT_EQ(result->samples.data[1], 0x80);
  loom_serve_speech_stream_consume(stream);
  IREE_ASSERT_OK(
      sink.end(sink.self, LOOM_SERVICE_TELEMETRY_COMPLETED, iree_ok_status()));
  loom_serve_speech_stream_close(stream);
}

TEST(SpeechStreamTest, TakeSurvivesOnlySuccessfulSourceRelease) {
  for (auto outcome :
       {LOOM_SERVICE_TELEMETRY_COMPLETED, LOOM_SERVICE_TELEMETRY_CANCELLED}) {
    loom_serve_speech_consumer_t sink;
    loom_serve_speech_stream_t* stream = nullptr;
    IREE_ASSERT_OK(loom_serve_speech_stream_allocate(
        {44100, 1, LOOM_SERVE_AUDIO_ENCODING_F32LE}, 1, iree_allocator_system(),
        &stream, &sink));
    uint8_t data[] = {0x02, 0xff};
    const loom_serve_speech_block_t block = {
        .take = iree_make_const_byte_span(data, sizeof(data)),
        .complete = true,
    };
    IREE_ASSERT_OK(sink.encode(sink.self, &block));
    data[0] = 0;
    bool published = false;
    IREE_ASSERT_OK(sink.publish(sink.self, &published));
    EXPECT_TRUE(published);
    EXPECT_EQ(loom_serve_speech_stream_peek(stream), nullptr);
    IREE_ASSERT_OK(sink.end(sink.self, outcome, iree_ok_status()));
    const auto* final = loom_serve_speech_stream_peek(stream);
    if (outcome == LOOM_SERVICE_TELEMETRY_COMPLETED) {
      ASSERT_NE(final, nullptr);
      EXPECT_EQ(final->take.data_length, 2u);
      EXPECT_EQ(final->take.data[0], 0x02);
      EXPECT_EQ(final->take.data[1], 0xff);
      loom_serve_speech_stream_consume(stream);
    } else {
      EXPECT_EQ(final, nullptr);
    }
    EXPECT_TRUE(loom_serve_speech_stream_is_complete(stream));
    loom_serve_speech_stream_close(stream);
  }
}

}  // namespace
