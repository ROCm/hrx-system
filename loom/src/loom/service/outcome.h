// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVICE_OUTCOME_H_
#define LOOM_SERVICE_OUTCOME_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// A stage can be empty while a prior publication still occupies the caller's
// delivery slot. A blocked stage needs credit before execution can resume.
typedef enum loom_service_publication_e {
  // No output to transfer. Execution can continue.
  LOOM_SERVICE_PUBLICATION_EMPTY,
  // Transferred the stage, including an empty final native block.
  LOOM_SERVICE_PUBLICATION_MOVED,
  // No credit. Neither the stage nor the delivery slot changed.
  LOOM_SERVICE_PUBLICATION_BLOCKED,
  // The consumer permanently withdrew interest.
  LOOM_SERVICE_PUBLICATION_CLOSED,
} loom_service_publication_t;

// Stable trace label for a publication decision.
static inline const char* loom_service_publication_name(
    loom_service_publication_t result) {
  static const char* const names[] = {"empty", "moved", "blocked", "closed"};
  return names[result];
}

// Terminal work and delivery decisions belong to the service owner. Outstanding
// borrowers and backpressure defer the decision until there is a final result.
typedef enum loom_service_work_result_e {
  LOOM_SERVICE_WORK_COMPLETED,
  LOOM_SERVICE_WORK_DECLINED,
  LOOM_SERVICE_WORK_FAILED,
  // An orderly stop can deliver a cancellation to an interested caller.
  LOOM_SERVICE_WORK_CANCELLED,
} loom_service_work_result_t;

// Preparation produces either a ready request, a deliberate decline, or a
// request-local failure. The producer knows whether an error came from
// validating input or acquiring storage. The owner cannot infer that later
// from the diagnostic code. Zero initialization denotes success.
typedef struct loom_service_preparation_result_t {
  // Result of this preparation step, independent of subsequent delivery.
  loom_service_work_result_t work;
  // Owned reason for a decline or failure. Empty on success.
  iree_status_t status;
} loom_service_preparation_result_t;

// A generator may refuse an individual input without failing the service.
// The native caller owns the full cause. Only the producer can authorize
// exposing its primary message to the owner of this input.
typedef struct loom_service_input_rejection_t {
  // Owned original failure. OK when no input was refused.
  iree_status_t status;
  // Whether the primary message explains this caller's input.
  bool has_explanation;
} loom_service_input_rejection_t;

// Selects a single-input explanation before joining independent failures.
// A returned primary borrows |status| through delivery.
static inline iree_string_view_t loom_service_input_explanation(
    const iree_status_t status, bool has_explanation) {
  return has_explanation ? iree_status_message(status)
                         : IREE_SV("model input preparation failed");
}

// Acceptance transfers responsibility to the consumer. A transport can accept
// a response before the peer actually receives the bytes.
typedef enum loom_service_delivery_result_e {
  LOOM_SERVICE_DELIVERY_ACCEPTED,
  LOOM_SERVICE_DELIVERY_WITHDRAWN,
  LOOM_SERVICE_DELIVERY_FAILED,
} loom_service_delivery_result_t;

// Interpret the receipt only after the consumer has finished delivery.
// An error constructing or submitting the reply survives loss of interest.
static inline loom_service_delivery_result_t loom_service_delivery_result(
    bool accepted, const iree_status_t status) {
  return !iree_status_is_ok(status) ? LOOM_SERVICE_DELIVERY_FAILED
         : accepted                 ? LOOM_SERVICE_DELIVERY_ACCEPTED
                                    : LOOM_SERVICE_DELIVERY_WITHDRAWN;
}

typedef enum loom_service_telemetry_outcome_e {
  LOOM_SERVICE_TELEMETRY_COMPLETED = 0,
  LOOM_SERVICE_TELEMETRY_REJECTED,
  LOOM_SERVICE_TELEMETRY_CANCELLED,
  LOOM_SERVICE_TELEMETRY_FAILED,
} loom_service_telemetry_outcome_t;

// A definite failure survives withdrawal. A deliberate decline counts as a
// rejection only if the consumer accepted the reply. Delivery never rolls back
// committed work or proves that its resources can be reused.
static inline loom_service_telemetry_outcome_t loom_service_request_outcome(
    loom_service_work_result_t work, loom_service_delivery_result_t delivery) {
  if (work == LOOM_SERVICE_WORK_FAILED ||
      delivery == LOOM_SERVICE_DELIVERY_FAILED) {
    return LOOM_SERVICE_TELEMETRY_FAILED;
  }
  if (work == LOOM_SERVICE_WORK_CANCELLED ||
      delivery == LOOM_SERVICE_DELIVERY_WITHDRAWN) {
    return LOOM_SERVICE_TELEMETRY_CANCELLED;
  }
  return work == LOOM_SERVICE_WORK_DECLINED ? LOOM_SERVICE_TELEMETRY_REJECTED
                                            : LOOM_SERVICE_TELEMETRY_COMPLETED;
}

// Terminal decision while both causes are still available to the owner.
// Either cause can be retained or reported independently of this view.
typedef struct loom_service_request_result_t {
  // Final work and delivery decision.
  loom_service_telemetry_outcome_t outcome;
  // Receipt from the consumer, independent of the work outcome.
  loom_service_delivery_result_t delivery;
  // Borrowed until the owner releases the corresponding input status.
  iree_status_t primary_status;
} loom_service_request_result_t;

// Failed work keeps its cause. When delivering a successful result, a
// cancellation, or a deliberate refusal fails, the send is the primary error.
static inline bool loom_service_delivery_is_primary(
    loom_service_work_result_t work, loom_service_delivery_result_t delivery) {
  return work != LOOM_SERVICE_WORK_FAILED &&
         delivery == LOOM_SERVICE_DELIVERY_FAILED;
}

static inline loom_service_request_result_t loom_service_request_result(
    loom_service_work_result_t work, const iree_status_t work_status,
    bool delivered, const iree_status_t delivery_status) {
  const loom_service_delivery_result_t delivery =
      loom_service_delivery_result(delivered, delivery_status);
  const loom_service_request_result_t result = {
      .outcome = loom_service_request_outcome(work, delivery),
      .delivery = delivery,
      .primary_status = loom_service_delivery_is_primary(work, delivery)
                            ? delivery_status
                            : work_status};
  return result;
}

// Cumulative model work, maintained by the serialized owner independently of
// record retention. HTTP completion means carrier acceptance, not peer receipt.
typedef struct loom_service_telemetry_counters_t {
  // Requests reaching this model's protocol, including immediate rejections.
  uint64_t requests;
  // Successful responses published to their native or transport consumer.
  uint64_t completed;
  // Requests rejected by protocol, source validation or capacity admission.
  uint64_t rejected;
  // Requests abandoned by a peer or orderly server shutdown.
  uint64_t cancelled;
  // Requests terminated by an allocation, transport or execution failure.
  uint64_t failed;
  // Tokens in completed model work, including work for disconnected peers.
  uint64_t input_tokens;
  // Published model output tokens, independent of response encoding.
  uint64_t output_tokens;
  // Completed device invocations or cohorts, not HTTP requests.
  uint64_t batches;
} loom_service_telemetry_counters_t;

// Counts one owner's terminal request outcome independently of event retention.
static inline void loom_service_telemetry_count_outcome(
    loom_service_telemetry_counters_t* counters,
    loom_service_telemetry_outcome_t outcome) {
  switch (outcome) {
    case LOOM_SERVICE_TELEMETRY_COMPLETED:
      ++counters->completed;
      break;
    case LOOM_SERVICE_TELEMETRY_REJECTED:
      ++counters->rejected;
      break;
    case LOOM_SERVICE_TELEMETRY_CANCELLED:
      ++counters->cancelled;
      break;
    case LOOM_SERVICE_TELEMETRY_FAILED:
      ++counters->failed;
      break;
  }
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVICE_OUTCOME_H_
