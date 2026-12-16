// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_LIFECYCLE_H_
#define LOOM_SERVE_SERVICE_TEXT_LIFECYCLE_H_

#include "loom/serve/service/text/epoch.h"
#include "loom/serve/service/text/heartbeat.h"
#include "loom/serve/service/text/request.h"
#include "loom/serve/service/text/scheduling_quantum.h"
#include "loom/serve/service/text/session.h"
#include "loom/service/outcome.h"
#include "loom/service/telemetry/lifecycle.h"
#include "loom/service/telemetry/record.h"
#include "loom/service/text/schedule.h"
#include "loom/service/text/telemetry.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_serve_text_receipt_t {
  // Monotonic identity assigned exactly once at protocol receipt.
  uint64_t serial;
  // Host arrival time before validation, queuing or device admission.
  iree_time_t arrival_time;
} loom_serve_text_receipt_t;

// The serialized service owns request identity, totals, latency, and the
// first model failure through retirement. Zero initialization is sufficient
// for a service without event history. CPU borrowers never publish events.
typedef struct loom_serve_text_lifecycle_t {
  // Request serials, counters, latency and optional registration history.
  loom_service_telemetry_t telemetry;
  // Owned first model failure, retained through every request's retirement.
  iree_status_t failure;
} loom_serve_text_lifecycle_t;

// Releases the retained failure and any owned stream after retiring the
// heartbeat and all producer/consumer uses. A borrowed stream remains live.
void loom_serve_text_lifecycle_deinitialize(
    loom_serve_text_lifecycle_t* lifecycle);

// Counts a protocol receipt exactly once, before validation and admission.
loom_serve_text_receipt_t loom_serve_text_lifecycle_begin(
    loom_serve_text_lifecycle_t* lifecycle);

// Returns a reason in |storage|, or NULL on success or with history disabled.
// A source diagnostic can contain the entire prompt. Only the code, host
// operation and available coordinates cross into shared history.
const loom_service_telemetry_diagnostic_t*
loom_serve_text_lifecycle_preparation_reason(
    const loom_serve_text_lifecycle_t* lifecycle,
    loom_serve_text_request_location_t location, iree_status_code_t code,
    loom_service_telemetry_diagnostic_t* storage);

// Saves a host-authored admission or control reason before a consuming reply
// can transfer the original status to a caller or destroy the recipient.
void loom_serve_text_lifecycle_capture_reason(
    const loom_serve_text_lifecycle_t* lifecycle, const iree_status_t status,
    loom_service_telemetry_diagnostic_t* out_reason);

// Settles a one-shot reply after the consuming call. A successful operation
// has no reason. Takes the delivery status. Delivery cannot undo side effects.
void loom_serve_text_lifecycle_reply(
    loom_serve_text_lifecycle_t* lifecycle, loom_serve_text_receipt_t receipt,
    loom_service_work_result_t work,
    const loom_service_telemetry_diagnostic_t* reason, iree_status_t status,
    bool delivered);

// Settles a withdrawn receipt. A decline is recorded separately from the
// cancellation or model failure. Definite work failures remain primary.
// Both the projected request reason and the shared model failure are borrowed.
void loom_serve_text_lifecycle_withdraw(
    loom_serve_text_lifecycle_t* lifecycle, loom_serve_text_receipt_t receipt,
    loom_service_work_result_t work,
    const loom_service_telemetry_diagnostic_t* reason,
    const iree_status_t model_failure);

// Consumes status after recording a bounded reason when history is enabled.
void loom_serve_text_lifecycle_diagnose(loom_serve_text_lifecycle_t* lifecycle,
                                        uint64_t request, iree_status_t status);

// Retains the first model failure while its original status propagates
// normally. Later failures are recorded without replacing the drain's cause.
void loom_serve_text_lifecycle_fail(loom_serve_text_lifecycle_t* lifecycle,
                                    const iree_status_t borrowed_status);

// Updates session/request outcomes and publishes lifetime snapshots before
// their host state is retired. Does not alter row, request or HTTP ownership.
void loom_serve_text_lifecycle_request_end(
    loom_serve_text_lifecycle_t* lifecycle, loom_serve_text_session_t* session,
    loom_service_telemetry_outcome_t outcome);

// Publishes final session totals and clears its logical identity/accounting.
// No row or request storage is reached or changed.
void loom_serve_text_lifecycle_session_end(
    loom_serve_text_lifecycle_t* lifecycle,
    loom_serve_text_session_lifetime_t* lifetime);

// Accounts completed model progress at every lifetime and publishes span/epoch
// records plus the heartbeat's completed-work snapshot. Model results remain
// immutable; request phase, output translation and retirement belong to the
// service. The caller publishes each successfully completed cohort once with
// the one host timestamp shared by every result in that completion group.
void loom_serve_text_lifecycle_epoch(
    loom_serve_text_lifecycle_t* lifecycle,
    loom_serve_text_heartbeat_t* heartbeat,
    loom_service_text_schedule_mode_t schedule_mode,
    loom_service_text_packing_mode_t packing_mode,
    iree_duration_t scheduling_quantum_target,
    const loom_serve_text_scheduling_quantum_publication_t* publication,
    const loom_serve_text_epoch_t* cohort,
    loom_serve_text_session_t* const* sessions, iree_time_t completed);

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // LOOM_SERVE_SERVICE_TEXT_LIFECYCLE_H_
