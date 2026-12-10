// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/statistics.h"

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

TEST(SpeechStatisticsTest, FormatsStableTerminalSchema) {
  const loom_serve_speech_request_statistics_t statistics = {
      .sample_rate = 24000,
      .channels = 1,
      .batch_count = 2,
      .batch_size_sum = 5,
      .batch_size_min = 2,
      .batch_size_max = 3,
      .output_block_count = 4,
      .output_frames = 48,
      .queue_ns = 1000000,
      .prepare_ns = 2000000,
      .admission_ns = 3000000,
      .batch_queue_ns = 4000000,
      .batch_prepare_ns = 5000000,
      .submit_ns = 6000000,
      .completion_wait_ns = 7000000,
      .collect_ns = 8000000,
      .output_prepare_ns = 9000000,
      .output_pressure_ns = 10000000,
      .release_ns = 11000000,
      .has_first_audio = true,
      .first_audio_ns = 12000000,
      .audio_complete_ns = 13000000,
      .service_ns = 14000000,
  };
  iree_string_builder_t output;
  iree_string_builder_initialize(iree_allocator_system(), &output);
  IREE_ASSERT_OK(
      loom_serve_speech_request_statistics_append_json(&statistics, &output));
  EXPECT_TRUE(iree_string_view_equal(
      iree_string_builder_view(&output),
      IREE_SV("{\"sample_rate\":24000,\"channels\":1,\"batch_n\":2,"
              "\"batch_size_sum\":5,\"batch_size_min\":2,"
              "\"batch_size_max\":3,\"output_block_n\":4,"
              "\"output_frames\":48,\"output_audio_ms\":2,"
              "\"queue_ms\":1,\"prepare_ms\":2,\"admission_ms\":3,"
              "\"batch_queue_ms\":4,\"batch_prepare_ms\":5,"
              "\"submission_ms\":6,\"completion_wait_ms\":7,"
              "\"collection_ms\":8,\"output_prepare_ms\":9,"
              "\"output_pressure_ms\":10,\"release_ms\":11,"
              "\"first_audio_ms\":12,\"audio_complete_ms\":13,"
              "\"service_ms\":14}")));
  iree_string_builder_deinitialize(&output);
}

TEST(SpeechStatisticsTest, OmitsUnknownFirstAudio) {
  const loom_serve_speech_request_statistics_t statistics = {
      .sample_rate = 24000,
      .channels = 1,
  };
  iree_string_builder_t output;
  iree_string_builder_initialize(iree_allocator_system(), &output);
  IREE_ASSERT_OK(
      loom_serve_speech_request_statistics_append_json(&statistics, &output));
  EXPECT_EQ(iree_string_view_find(iree_string_builder_view(&output),
                                  IREE_SV("first_audio"), 0),
            IREE_STRING_VIEW_NPOS);
  iree_string_builder_deinitialize(&output);
}

}  // namespace
