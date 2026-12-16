// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVICE_DIAGNOSTIC_H_
#define LOOM_SERVICE_DIAGNOSTIC_H_

#include "loom/service/outcome.h"

#ifdef __cplusplus
extern "C" {
#endif

// A settled request with a work or delivery error. Only the trusted host
// receives this view. Either status may contain input or model-private data.
// loom_service_delivery_is_primary(work, delivery) identifies the primary
// cause even when both statuses have the same code.
typedef struct loom_service_request_diagnostic_t {
  // Deployment name within the host.
  iree_string_view_t model;
  // Process-local history ordinal, or zero if history is disabled. A host
  // sharing a name across services without history can distinguish them by
  // binding different sink contexts.
  uint64_t stream_ordinal;
  // Serial assigned by this service, independent of history retention.
  uint64_t request;
  // Decision of the service that performed the work.
  loom_service_work_result_t work;
  // Consumer receipt, independent of later transport completion.
  loom_service_delivery_result_t delivery;
  // Public reason for a refusal or failure, empty for successful work.
  iree_string_view_t work_summary;
  // Original work cause, or OK if the decision has no status.
  iree_status_t work_status;
  // Original error constructing or submitting the reply, or OK.
  iree_status_t delivery_status;
} loom_service_request_diagnostic_t;

// Called once, synchronously, when the service owner settles a request with
// a diagnostic. Observation survives consumer withdrawal and is independent
// of event history.
// Synchronous native admission errors without a receipt go back to the caller.
//
// All fields, including both statuses, are borrowed and read-only until
// the callback returns. Use iree_status_format_to to write the available
// detail, or iree_status_clone to keep it. The callback must return promptly
// without reentering the owner.
// Independent services can invoke the same sink concurrently.
typedef struct loom_service_request_diagnostic_sink_t {
  // NULL omits observation without affecting execution or shared history.
  void (*fn)(void* user_data,
             const loom_service_request_diagnostic_t* diagnostic);
  // Host-owned context, valid until all bound services retire.
  void* user_data;
} loom_service_request_diagnostic_sink_t;

// A refusal with a cause remains observable after withdrawal. Capacity
// pressure, orderly cancellation, and success alone are silent.
static inline bool loom_service_request_has_diagnostic(
    loom_service_work_result_t work, const iree_status_t work_status,
    loom_service_delivery_result_t delivery) {
  return work == LOOM_SERVICE_WORK_FAILED ||
         delivery == LOOM_SERVICE_DELIVERY_FAILED ||
         (work == LOOM_SERVICE_WORK_DECLINED &&
          !iree_status_is_ok(work_status));
}

// Public label when the cause itself belongs only to the request or host.
static inline iree_string_view_t loom_service_request_work_summary(
    loom_service_work_result_t work) {
  if (work == LOOM_SERVICE_WORK_DECLINED) {
    return IREE_SV("request declined");
  } else if (work == LOOM_SERVICE_WORK_FAILED) {
    return IREE_SV("request failed");
  }
  return iree_string_view_empty();
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVICE_DIAGNOSTIC_H_
