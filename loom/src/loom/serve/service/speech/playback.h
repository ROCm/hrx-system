// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_SPEECH_PLAYBACK_H_
#define LOOM_SERVE_SERVICE_SPEECH_PLAYBACK_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Estimates when all PCM already published to a consumer could have played
// at its native rate. A gap restarts the estimate at the next publication.
iree_time_t loom_serve_speech_playback_extend(iree_time_t playable_until,
                                              iree_time_t published_at,
                                              iree_host_size_t frame_count,
                                              uint32_t sample_rate);

// Accumulated in the service's existing round-robin scan of writable rows.
// Only the leading row selects a stage. All compatible rows can still join.
typedef struct loom_serve_speech_playback_order_t {
  // Ordinal of the first synthesis waiting for audio, or SIZE_MAX.
  iree_host_size_t first_onset;
  // Earliest depletion among speaking peers. Enrollment keeps normal order.
  iree_time_t covered_until;
} loom_serve_speech_playback_order_t;

static inline loom_serve_speech_playback_order_t
loom_serve_speech_playback_order_empty(void) {
  loom_serve_speech_playback_order_t order = {SIZE_MAX,
                                              IREE_TIME_INFINITE_FUTURE};
  return order;
}

static inline void loom_serve_speech_playback_order_include(
    loom_serve_speech_playback_order_t* order, iree_host_size_t ordinal,
    bool enrolling, iree_time_t playable_until) {
  if (enrolling) {
    order->covered_until = IREE_TIME_INFINITE_PAST;
  } else if (playable_until) {
    order->covered_until = iree_min(order->covered_until, playable_until);
  } else if (order->first_onset == SIZE_MAX) {
    order->first_onset = ordinal;
  }
}

static inline iree_host_size_t loom_serve_speech_playback_order_first(
    loom_serve_speech_playback_order_t order, iree_time_t now) {
  return order.first_onset != SIZE_MAX && now < order.covered_until
             ? order.first_onset
             : 0;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_SPEECH_PLAYBACK_H_
