// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/statistics.h"

#include <inttypes.h>

static double loom_serve_speech_duration_ms(uint64_t duration_ns) {
  return (double)duration_ns / 1000000.0;
}

iree_status_t loom_serve_speech_request_statistics_append_json(
    const loom_serve_speech_request_statistics_t* statistics,
    iree_string_builder_t* output) {
  const double output_audio_ms =
      (double)statistics->output_frames * 1000.0 / statistics->sample_rate;
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      output,
      "{\"sample_rate\":%" PRIu32 ",\"channels\":%" PRIu32
      ",\"batch_n\":%" PRIu64 ",\"batch_size_sum\":%" PRIu64
      ",\"batch_size_min\":%" PRIu64 ",\"batch_size_max\":%" PRIu64
      ",\"output_block_n\":%" PRIu64 ",\"output_frames\":%" PRIu64
      ",\"output_audio_ms\":%.9g,\"queue_ms\":%.9g,"
      "\"prepare_ms\":%.9g,\"admission_ms\":%.9g,"
      "\"batch_queue_ms\":%.9g,\"batch_prepare_ms\":%.9g,"
      "\"submission_ms\":%.9g,\"completion_wait_ms\":%.9g,"
      "\"collection_ms\":%.9g,\"output_prepare_ms\":%.9g,"
      "\"output_pressure_ms\":%.9g,\"release_ms\":%.9g",
      statistics->sample_rate, statistics->channels, statistics->batch_count,
      statistics->batch_size_sum, statistics->batch_size_min,
      statistics->batch_size_max, statistics->output_block_count,
      statistics->output_frames, output_audio_ms,
      loom_serve_speech_duration_ms(statistics->queue_ns),
      loom_serve_speech_duration_ms(statistics->prepare_ns),
      loom_serve_speech_duration_ms(statistics->admission_ns),
      loom_serve_speech_duration_ms(statistics->batch_queue_ns),
      loom_serve_speech_duration_ms(statistics->batch_prepare_ns),
      loom_serve_speech_duration_ms(statistics->submit_ns),
      loom_serve_speech_duration_ms(statistics->completion_wait_ns),
      loom_serve_speech_duration_ms(statistics->collect_ns),
      loom_serve_speech_duration_ms(statistics->output_prepare_ns),
      loom_serve_speech_duration_ms(statistics->output_pressure_ns),
      loom_serve_speech_duration_ms(statistics->release_ns)));
  if (statistics->has_first_audio) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output, ",\"first_audio_ms\":%.9g",
        loom_serve_speech_duration_ms(statistics->first_audio_ns)));
  }
  return iree_string_builder_append_format(
      output, ",\"audio_complete_ms\":%.9g,\"service_ms\":%.9g}",
      loom_serve_speech_duration_ms(statistics->audio_complete_ns),
      loom_serve_speech_duration_ms(statistics->service_ns));
}
