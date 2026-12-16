// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/service/telemetry/lifecycle.h"

#include <string.h>

iree_status_t loom_service_telemetry_initialize(
    loom_service_history_mode_t mode, loom_runtime_telemetry_stream_t* stream,
    iree_host_size_t private_capacity, iree_duration_t heartbeat_interval,
    iree_allocator_t host_allocator, loom_service_telemetry_t* out_telemetry) {
  *out_telemetry = (loom_service_telemetry_t){0};
  if (mode == LOOM_SERVICE_HISTORY_DISABLED) {
    if (stream || heartbeat_interval) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "disabled service history requires a null stream and no heartbeat");
    }
    return iree_ok_status();
  }
  if (mode != LOOM_SERVICE_HISTORY_DEFAULT || heartbeat_interval < 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "invalid service history mode or heartbeat interval");
  }
  if (stream) {
    out_telemetry->stream = stream;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_runtime_telemetry_stream_allocate(
      private_capacity, host_allocator, &out_telemetry->stream));
  out_telemetry->owns_stream = true;
  const loom_runtime_telemetry_record_t begin = {
      .time_ns = iree_time_now(),
      .event = &LOOM_SERVICE_TELEMETRY_STREAM_BEGIN};
  loom_runtime_telemetry_stream_append(out_telemetry->stream, &begin);
  return iree_ok_status();
}

void loom_service_telemetry_deinitialize(loom_service_telemetry_t* telemetry) {
  if (telemetry->owns_stream) {
    loom_runtime_telemetry_stream_free(telemetry->stream);
  }
  *telemetry = (loom_service_telemetry_t){0};
}

uint64_t loom_service_telemetry_request_begin(
    loom_service_telemetry_t* telemetry, iree_time_t arrival_time) {
  const uint64_t request = ++telemetry->counters.requests;
  if (telemetry->stream) {
    const loom_runtime_telemetry_record_t record = {
        .time_ns = arrival_time,
        .request = request,
        .event = &LOOM_SERVICE_TELEMETRY_REQUEST_BEGIN};
    loom_runtime_telemetry_stream_append(telemetry->stream, &record);
  }
  return request;
}

iree_time_t loom_service_telemetry_request_end(
    loom_service_telemetry_t* telemetry,
    const loom_service_telemetry_completion_t* completion,
    const iree_status_t status) {
  loom_service_telemetry_diagnostic_t diagnostic;
  if (telemetry->stream) {
    loom_service_telemetry_diagnostic_capture(status, &diagnostic);
  }
  return loom_service_telemetry_request_end_diagnostic(
      telemetry, completion, telemetry->stream ? &diagnostic : NULL);
}

iree_time_t loom_service_telemetry_request_end_diagnostic(
    loom_service_telemetry_t* telemetry,
    const loom_service_telemetry_completion_t* completion,
    const loom_service_telemetry_diagnostic_t* diagnostic) {
  const iree_time_t now = iree_time_now();
  const iree_duration_t duration = now - completion->arrival_time;
  const loom_service_telemetry_outcome_t outcome = completion->outcome;
  loom_service_telemetry_count_outcome(&telemetry->counters, outcome);
  loom_service_telemetry_latency_observe(&telemetry->latency.outcomes[outcome],
                                         duration);
  if (telemetry->stream) {
    loom_runtime_telemetry_record_t record = {
        .time_ns = now,
        .request = completion->request,
        .event = &LOOM_SERVICE_TELEMETRY_REQUEST_END};
    loom_service_telemetry_end_record_t payload = {
        .outcome = outcome,
        .duration_ns = duration,
        .input_tokens = completion->input_tokens};
    if (diagnostic) {
      payload.diagnostic = *diagnostic;
    }
    memcpy(record.data.words, &payload, sizeof(payload));
    loom_runtime_telemetry_stream_append(telemetry->stream, &record);
  }
  return now;
}

void loom_service_telemetry_error(const loom_service_telemetry_t* telemetry,
                                  uint64_t request,
                                  const iree_status_t status) {
  loom_service_telemetry_error_scoped(telemetry, request,
                                      iree_string_view_empty(), status);
}

void loom_service_telemetry_error_scoped(
    const loom_service_telemetry_t* telemetry, uint64_t request,
    iree_string_view_t operation, const iree_status_t status) {
  if (!telemetry->stream) {
    return;
  }
  loom_service_telemetry_diagnostic_t diagnostic;
  loom_service_telemetry_diagnostic_capture_scoped(operation, status,
                                                   &diagnostic);
  loom_service_telemetry_error_diagnostic(telemetry, request, &diagnostic);
}

void loom_service_telemetry_error_diagnostic(
    const loom_service_telemetry_t* telemetry, uint64_t request,
    const loom_service_telemetry_diagnostic_t* diagnostic) {
  if (!telemetry->stream) {
    return;
  }
  loom_runtime_telemetry_record_t record = {
      .time_ns = iree_time_now(),
      .request = request,
      .event = &LOOM_SERVICE_TELEMETRY_ERROR};
  memcpy(record.data.words, diagnostic, sizeof(*diagnostic));
  loom_runtime_telemetry_stream_append(telemetry->stream, &record);
}
