// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/server/device_log.h"

#include <string.h>

#include "loom/runtime/telemetry/record.h"

// Public facts only. No driver string, executable identity, or payload view
// survives the callback. A device report alone cannot identify a request.
typedef struct loom_serve_device_failure_t {
  // Configured device, even if the HAL source has no device pointer yet.
  uint64_t device_index;
  // Native backend result, or zero if unavailable.
  uint64_t backend_result_code;
  // Physical selection, or UINT32_MAX when absent.
  uint32_t physical_device;
  // HAL queue ordinal, or UINT32_MAX when absent.
  uint32_t queue;
  // Severity assigned by the driver.
  iree_hal_device_event_severity_t severity;
  // Portable code, or UINT32_MAX for an unknown failure payload.
  uint32_t status;
} loom_serve_device_failure_t;

static loom_runtime_telemetry_field_t loom_serve_device_ordinal(
    const char* name, uint32_t ordinal) {
  return ordinal == UINT32_MAX
             ? loom_runtime_telemetry_field_null(name)
             : loom_runtime_telemetry_field_uint64(name, ordinal);
}

static iree_status_t loom_serve_device_failure_read_fields(
    const loom_runtime_telemetry_record_t* record,
    loom_runtime_telemetry_field_sink_t sink) {
  loom_serve_device_failure_t failure;
  static_assert(sizeof(failure) <= sizeof(record->data), "record capacity");
  memcpy(&failure, record->data.words, sizeof(failure));
  const loom_runtime_telemetry_field_t fields[] = {
      loom_runtime_telemetry_field_uint64("device_index", failure.device_index),
      loom_serve_device_ordinal("physical_device", failure.physical_device),
      loom_serve_device_ordinal("queue", failure.queue),
      loom_runtime_telemetry_field_uint64("severity", failure.severity),
      failure.status == UINT32_MAX
          ? loom_runtime_telemetry_field_null("status")
          : loom_runtime_telemetry_field_uint64("status", failure.status),
      failure.status == UINT32_MAX
          ? loom_runtime_telemetry_field_null("status_name")
          : loom_runtime_telemetry_field_string(
                "status_name", iree_make_cstring_view(iree_status_code_string(
                                   (iree_status_code_t)failure.status))),
      failure.backend_result_code
          ? loom_runtime_telemetry_field_uint64("backend_result_code",
                                                failure.backend_result_code)
          : loom_runtime_telemetry_field_null("backend_result_code"),
  };
  return sink.emit(sink.self, IREE_ARRAYSIZE(fields), fields);
}

static const loom_runtime_telemetry_event_t loom_serve_device_failure = {
    .name = "device_failure",
    .read_fields = loom_serve_device_failure_read_fields};

static void loom_serve_device_log_failure(
    const loom_serve_device_log_t* log, const iree_hal_device_event_t* event) {
  loom_serve_device_failure_t failure = {
      .device_index = log->device_index,
      .physical_device = event->source.physical_device_ordinal,
      .queue = event->source.queue_ordinal,
      .severity = event->severity,
      .status = UINT32_MAX};
  // The family payload is a versioned byte span with no alignment guarantee.
  // Keep the envelope even when this reader cannot interpret the cause.
  iree_hal_device_driver_failure_event_t payload;
  if (event->payload.data_length >= sizeof(payload)) {
    memcpy(&payload, event->payload.data,
           offsetof(iree_hal_device_driver_failure_event_t, message));
    if (payload.abi_version ==
            IREE_HAL_DEVICE_DRIVER_FAILURE_EVENT_ABI_VERSION_0 &&
        payload.record_length >= sizeof(payload)) {
      failure.status = payload.status_code;
      failure.backend_result_code = payload.backend_result_code;
    }
  }
  loom_runtime_telemetry_record_t record = {
      .time_ns = iree_time_now(), .event = &loom_serve_device_failure};
  memcpy(record.data.words, &failure, sizeof(failure));
  loom_serve_http_server_publish_diagnostic(log->server, &record);
}

static void IREE_API_PTR loom_serve_device_log_publish(
    void* user_data, const iree_hal_device_event_t* event) {
  const loom_serve_device_log_t* log = user_data;
  if (event->type == IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE) {
    loom_serve_device_log_failure(log, event);
  }
  if (iree_hal_device_event_sink_is_valid(log->details)) {
    iree_hal_device_event_sink_publish(log->details, event);
  }
}

iree_hal_device_event_sink_t loom_serve_device_log_sink(
    loom_serve_device_log_t* log) {
  return (iree_hal_device_event_sink_t){.fn = loom_serve_device_log_publish,
                                        .user_data = log};
}
