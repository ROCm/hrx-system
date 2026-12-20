// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/stream.h"

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/service/outcome.h"

namespace {

TEST(SpeechStreamTest, RawPcmIsOptInAndIndependentOfProducerStorage) {
  for (bool native_pcm : {false, true}) {
    loom_serve_speech_consumer_t* sink = nullptr;
    loom_serve_speech_stream_t* stream = nullptr;
    if (native_pcm) {
      IREE_ASSERT_OK(loom_serve_speech_stream_allocate_profile(
          {48000, 2}, 1, true, iree_allocator_system(), &stream, &sink));
    } else {
      IREE_ASSERT_OK(loom_serve_speech_stream_allocate(
          {48000, 2}, 1, iree_allocator_system(), &stream, &sink));
    }
    // This stereo frame would be a NaN if interpreted as one F32 sample.
    uint8_t pcm[] = {0, 0x80, 0xff, 0x7f};
    const loom_serve_speech_block_t block = {
        .frame_count = 1,
        .samples = iree_make_const_byte_span(pcm, sizeof(pcm)),
        .complete = true,
        .pcm16 = true,
    };
    IREE_ASSERT_OK(sink->vtable->encode(sink, &block));
    pcm[1] = 0;
    loom_service_publication_t publication;
    IREE_ASSERT_OK(sink->vtable->publish(sink, &publication));
    ASSERT_EQ(publication, LOOM_SERVICE_PUBLICATION_MOVED);
    const auto* result = loom_serve_speech_stream_peek(stream);
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(result->frame_count, 1u);
    EXPECT_EQ(result->pcm16, native_pcm);
    if (native_pcm) {
      ASSERT_EQ(result->samples.data_length, 4u);
      EXPECT_EQ(result->samples.data[1], 0x80);
    } else {
      ASSERT_EQ(result->samples.data_length, 8u);
      EXPECT_EQ(iree_unaligned_load_le_f32(result->samples.data), -1.0f);
      EXPECT_EQ(iree_unaligned_load_le_f32(result->samples.data + 4),
                32767.0f / 32768.0f);
    }
    loom_serve_speech_stream_consume(stream);
    const loom_serve_speech_request_statistics_t statistics = {};
    bool delivered = false;
    IREE_ASSERT_OK(sink->vtable->end(sink, LOOM_SERVICE_WORK_COMPLETED,
                                     &statistics, iree_ok_status(), {},
                                     &delivered));
    EXPECT_TRUE(delivered);
    loom_serve_speech_stream_close(stream);
  }
}

TEST(SpeechStreamTest, TakeSurvivesOnlySuccessfulSourceRelease) {
  for (auto outcome : {LOOM_SERVICE_WORK_COMPLETED, LOOM_SERVICE_WORK_CANCELLED,
                       LOOM_SERVICE_WORK_FAILED}) {
    loom_serve_speech_consumer_t* sink = nullptr;
    loom_serve_speech_stream_t* stream = nullptr;
    IREE_ASSERT_OK(loom_serve_speech_stream_allocate(
        {44100, 1}, 1, iree_allocator_system(), &stream, &sink));
    uint8_t data[] = {0x02, 0xff};
    const loom_serve_speech_block_t block = {
        .complete = true,
        .take = iree_make_const_byte_span(data, sizeof(data)),
    };
    IREE_ASSERT_OK(sink->vtable->encode(sink, &block));
    data[0] = 0;
    loom_service_publication_t publication;
    IREE_ASSERT_OK(sink->vtable->publish(sink, &publication));
    EXPECT_EQ(publication, LOOM_SERVICE_PUBLICATION_EMPTY);
    EXPECT_EQ(loom_serve_speech_stream_peek(stream), nullptr);
    const loom_serve_speech_request_statistics_t statistics = {};
    bool delivered = false;
    IREE_ASSERT_OK(sink->vtable->end(
        sink, outcome,
        outcome == LOOM_SERVICE_WORK_COMPLETED ? &statistics : nullptr,
        outcome == LOOM_SERVICE_WORK_FAILED
            ? iree_status_from_code(IREE_STATUS_DATA_LOSS)
            : iree_ok_status(),
        {}, &delivered));
    EXPECT_TRUE(delivered);
    const auto* final = loom_serve_speech_stream_peek(stream);
    if (outcome == LOOM_SERVICE_WORK_COMPLETED) {
      ASSERT_NE(final, nullptr);
      EXPECT_EQ(final->take.data_length, 2u);
      EXPECT_EQ(final->take.data[0], 0x02);
      EXPECT_EQ(final->take.data[1], 0xff);
      loom_serve_speech_stream_consume(stream);
    } else {
      EXPECT_EQ(final, nullptr);
      const auto expected = outcome == LOOM_SERVICE_WORK_FAILED
                                ? IREE_STATUS_DATA_LOSS
                                : IREE_STATUS_CANCELLED;
      IREE_EXPECT_STATUS_IS(expected, loom_serve_speech_stream_status(stream));
    }
    EXPECT_TRUE(loom_serve_speech_stream_is_complete(stream));
    loom_serve_speech_stream_close(stream);
  }
}

}  // namespace
