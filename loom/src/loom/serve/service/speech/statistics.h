// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_SPEECH_STATISTICS_H_
#define LOOM_SERVE_SERVICE_SPEECH_STATISTICS_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Completed semantic work and host-observed phases for one synthesis request.
// Shared cohort phases are attributed in full to every participating request;
// service-wide work accounting must count those phases only once.
typedef struct loom_serve_speech_request_statistics_t {
  // Immutable output frames per second from the admitted generator.
  uint32_t sample_rate;
  // Immutable interleaved samples per output frame.
  uint32_t channels;
  // Completed numerical cohorts containing this request.
  uint64_t batch_count;
  // Sum of request-member counts across completed cohorts.
  uint64_t batch_size_sum;
  // Smallest completed cohort containing this request.
  uint64_t batch_size_min;
  // Largest completed cohort containing this request.
  uint64_t batch_size_max;
  // Nonempty waveform blocks accepted by the output consumer.
  uint64_t output_block_count;
  // Waveform frames accepted by the output consumer.
  uint64_t output_frames;
  // Receipt through scheduling of source preparation.
  uint64_t queue_ns;
  // CPU request and voice preparation before residency admission.
  uint64_t prepare_ns;
  // Preparation retirement through parameter and state admission.
  uint64_t admission_ns;
  // Eligible time awaiting selection into a numerical cohort.
  uint64_t batch_queue_ns;
  // Shared source-work and batch preparation attributed to this request.
  uint64_t batch_prepare_ns;
  // Host time spent submitting completed numerical cohorts.
  uint64_t submit_ns;
  // Submission return through host readiness notification.
  uint64_t completion_wait_ns;
  // Source collection CPU work attributed to this request.
  uint64_t collect_ns;
  // Bounded F32 validation or PCM16 conversion before publication.
  uint64_t output_prepare_ns;
  // Ready time excluded from cohorts by unavailable consumer credit.
  uint64_t output_pressure_ns;
  // Final source and model-state release, including readiness waits.
  uint64_t release_ns;
  // Whether a nonempty waveform block was accepted.
  bool has_first_audio;
  // Direct receipt through the first accepted nonempty waveform block.
  uint64_t first_audio_ns;
  // Direct receipt through acceptance of the source-complete block.
  uint64_t audio_complete_ns;
  // Direct receipt through completed source release before metadata delivery.
  uint64_t service_ns;
} loom_serve_speech_request_statistics_t;

// Appends one deterministic JSON object suitable for the
// Loom-Request-Metrics response trailer or an equivalent structured result.
iree_status_t loom_serve_speech_request_statistics_append_json(
    const loom_serve_speech_request_statistics_t* statistics,
    iree_string_builder_t* output);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_SPEECH_STATISTICS_H_
