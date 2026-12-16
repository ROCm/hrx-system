// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVICE_TELEMETRY_LIFECYCLE_H_
#define LOOM_SERVICE_TELEMETRY_LIFECYCLE_H_

#include "iree/base/api.h"
#include "loom/runtime/telemetry/stream.h"
#include "loom/service/diagnostic.h"
#include "loom/service/outcome.h"
#include "loom/service/telemetry/latency.h"
#include "loom/service/telemetry/record.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum loom_service_history_mode_e {
  // Borrow registration history or create a private bounded stream.
  LOOM_SERVICE_HISTORY_DEFAULT = 0,
  // Retain no events. Requires a null stream and zero heartbeat interval.
  LOOM_SERVICE_HISTORY_DISABLED,
} loom_service_history_mode_t;

// One serialized service owner's observations. A zero-initialized owner
// maintains counters and latency without allocating or publishing events.
typedef struct loom_service_telemetry_t {
  // Optional bounded history. Readers cannot pin or backpressure records.
  loom_runtime_telemetry_stream_t* stream;
  // Only private history is released with the service.
  bool owns_stream;
  // Cumulative request outcomes and completed numerical work.
  loom_service_telemetry_counters_t counters;
  // Distributions over all requests, independent of record retention.
  loom_service_telemetry_latency_t latency;
} loom_service_telemetry_t;

// Validates the history configuration and attaches storage before the first
// receipt. The registration owns a supplied stream through service destruction.
iree_status_t loom_service_telemetry_initialize(
    loom_service_history_mode_t mode, loom_runtime_telemetry_stream_t* stream,
    iree_host_size_t private_capacity, iree_duration_t heartbeat_interval,
    iree_allocator_t host_allocator, loom_service_telemetry_t* out_telemetry);
void loom_service_telemetry_deinitialize(loom_service_telemetry_t* telemetry);

// A trace can correlate with registration history when one exists. Other zone
// fields are independent of recording.
IREE_TRACE(static inline void loom_service_telemetry_trace(
    const loom_service_telemetry_t* telemetry, iree_zone_id_t zone) {
  if (telemetry->stream) {
    IREE_TRACE_ZONE_APPEND_VALUE_I64(
        zone,
        loom_runtime_telemetry_stream_identity(telemetry->stream).ordinal);
  }
})

// Assigns one serial at receipt, including for immediate refusals.
uint64_t loom_service_telemetry_request_begin(
    loom_service_telemetry_t* telemetry, iree_time_t arrival_time);

// Immutable work and timing facts supplied at final retirement. The owner
// determines the outcome independently of any diagnostic it can still borrow.
typedef struct loom_service_telemetry_completion_t {
  // Serial assigned at receipt.
  uint64_t request;
  // Monotonic owner receipt time, including time spent in admission.
  iree_time_t arrival_time;
  // Completed input tokens for this request, zero for non-token services.
  uint64_t input_tokens;
  // Final decision after work and consumer retirement.
  loom_service_telemetry_outcome_t outcome;
} loom_service_telemetry_completion_t;

// Accounts one final decision with its primary code. Returns the retirement
// time for modality-specific observations taken at the same instant.
iree_time_t loom_service_telemetry_request_end(
    loom_service_telemetry_t* telemetry,
    const loom_service_telemetry_completion_t* completion,
    iree_status_code_t code);

// For a caller that already transferred its status or captured a safe reason.
// A null diagnostic omits the reason without changing the decision.
iree_time_t loom_service_telemetry_request_end_diagnostic(
    loom_service_telemetry_t* telemetry,
    const loom_service_telemetry_completion_t* completion,
    const loom_service_telemetry_diagnostic_t* diagnostic);

// Lends both causes to the host after terminal accounting when
// loom_service_request_has_diagnostic is true. The optional stream supplies
// only its identity. An empty summary selects the public work label. No
// part of this view is published to history.
void loom_service_request_report(
    loom_service_request_diagnostic_sink_t sink, iree_string_view_t model,
    const loom_runtime_telemetry_stream_t* stream, uint64_t request,
    loom_service_work_result_t work, iree_string_view_t work_summary,
    const iree_status_t work_status, loom_service_delivery_result_t delivery,
    const iree_status_t delivery_status);

// Records a failed operation and its code without changing terminal accounting.
// Request zero identifies a service-wide event. The operation is a public
// label, independent of the contents of the failing request and status.
void loom_service_telemetry_error(const loom_service_telemetry_t* telemetry,
                                  uint64_t request,
                                  iree_string_view_t operation,
                                  iree_status_code_t code);
void loom_service_telemetry_error_diagnostic(
    const loom_service_telemetry_t* telemetry, uint64_t request,
    const loom_service_telemetry_diagnostic_t* diagnostic);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVICE_TELEMETRY_LIFECYCLE_H_
