// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/playback.h"

#include "iree/testing/gtest.h"

namespace {

TEST(SpeechPlaybackTest, PublishedSamplesCarryAcrossBlocksAndGaps) {
  const iree_time_t first = 1000000000;
  EXPECT_EQ(loom_serve_speech_playback_extend(0, first, 0, 44100), 0);
  auto until = loom_serve_speech_playback_extend(0, first, 2048, 44100);
  EXPECT_EQ(until, first + 46439909);
  EXPECT_EQ(loom_serve_speech_playback_extend(until, first, 4800, 48000),
            until + 100000000);
  EXPECT_EQ(loom_serve_speech_playback_extend(until, first * 2, 4800, 48000),
            first * 2 + 100000000);
  EXPECT_EQ(loom_serve_speech_playback_extend(IREE_TIME_INFINITE_FUTURE - 1,
                                              first, 1, 24000),
            IREE_TIME_INFINITE_FUTURE);
}

TEST(SpeechPlaybackTest, AFirstBlockCanUseAnAudiblePeersHeadStart) {
  auto order = loom_serve_speech_playback_order_empty();
  loom_serve_speech_playback_order_include(&order, 0, false, 900);
  loom_serve_speech_playback_order_include(&order, 1, false, 600);
  EXPECT_EQ(loom_serve_speech_playback_order_first(order, 500), 0u);
  loom_serve_speech_playback_order_include(&order, 2, false, 0);
  loom_serve_speech_playback_order_include(&order, 3, false, 0);
  EXPECT_EQ(loom_serve_speech_playback_order_first(order, 599), 2u);
  EXPECT_EQ(loom_serve_speech_playback_order_first(order, 600), 0u);
  loom_serve_speech_playback_order_include(&order, 4, true, 0);
  EXPECT_EQ(loom_serve_speech_playback_order_first(order, 599), 0u);
}

}  // namespace
