// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/playback.h"

#include "iree/base/internal/math.h"

iree_time_t loom_serve_speech_playback_extend(iree_time_t playable_until,
                                              iree_time_t published_at,
                                              iree_host_size_t frame_count,
                                              uint32_t sample_rate) {
  if (!frame_count) {
    return playable_until;
  }
  const iree_time_t start = iree_max(published_at, playable_until);
  uint64_t duration_ns = 0;
  if (!iree_math_round_mul_div_u64(frame_count, 1000000000u, sample_rate,
                                   &duration_ns) ||
      duration_ns > (uint64_t)(IREE_TIME_INFINITE_FUTURE - start)) {
    return IREE_TIME_INFINITE_FUTURE;
  }
  return start + (iree_duration_t)duration_ns;
}
