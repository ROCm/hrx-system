// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/service/telemetry/heartbeat.h"

#include <string.h>

#include "loom/service/telemetry/record.h"

bool loom_service_telemetry_heartbeat_advance(
    loom_runtime_timer_t* timer, loom_runtime_telemetry_stream_t* stream,
    bool stopping, bool* inout_progress) {
  // A history-free owner never arms this timer or lends it to the proactor.
  if (!stream) {
    return false;
  }
  bool progress = false;
  bool tick = false;
  iree_status_t status = loom_runtime_timer_advance(
      timer, stopping, /*enabled=*/true, &progress, &tick);
  *inout_progress |= progress;
  if (iree_status_is_ok(status)) {
    return tick;
  }

  // The timer has stopped rearming. A synchronous arm refusal can still
  // report a tick, but there is no periodic sampler to start in that case.
  loom_runtime_telemetry_record_t record = {
      .time_ns = iree_time_now(), .event = &LOOM_SERVICE_TELEMETRY_ERROR};
  loom_service_telemetry_diagnostic_t diagnostic;
  loom_service_telemetry_diagnostic_capture(
      IREE_SV("service heartbeat stopped"), iree_status_code(status),
      &diagnostic);
  memcpy(record.data.words, &diagnostic, sizeof(diagnostic));
  loom_runtime_telemetry_stream_append(stream, &record);
  iree_status_free(status);
  return false;
}
