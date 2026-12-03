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

TEST(SpeechStreamTest, TakeSurvivesOnlySuccessfulSourceRelease) {
  for (auto outcome :
       {LOOM_SERVICE_TELEMETRY_COMPLETED, LOOM_SERVICE_TELEMETRY_CANCELLED}) {
    loom_serve_speech_consumer_t sink;
    loom_serve_speech_stream_t* stream = nullptr;
    IREE_ASSERT_OK(loom_serve_speech_stream_allocate(
        {44100, 1}, 1, iree_allocator_system(), &stream, &sink));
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
