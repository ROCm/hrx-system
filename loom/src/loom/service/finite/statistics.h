// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVICE_FINITE_STATISTICS_H_
#define LOOM_SERVICE_FINITE_STATISTICS_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Completed semantic work and host-observed phases for one finite request.
// Shared cohort phases are attributed in full to every participating request;
// service-wide work accounting must count those phases only once.
typedef struct loom_service_finite_request_statistics_t {
  // Source-reported input tokens summed across completed numerical cohorts.
  uint64_t input_tokens;
  // Logical F32 result rows published across completed numerical cohorts.
  uint64_t output_rows;
  // Live F32 row bytes, excluding result padding and response framing.
  uint64_t output_bytes;
  // Completed numerical cohorts containing this request.
  uint64_t batch_count;
  // Sum of request-member counts across completed cohorts.
  uint64_t batch_size_sum;
  // Smallest completed cohort containing this request.
  uint64_t batch_size_min;
  // Largest completed cohort containing this request.
  uint64_t batch_size_max;
  // Time physically pending before CPU preparation snapshots.
  uint64_t queue_ns;
  // Request preparation, capacity probes, and shared cohort capture.
  uint64_t prepare_ns;
  // Source specialization and executable resolution before admission.
  uint64_t specialization_ns;
  // Parameter-residency admission wait after specialization.
  uint64_t admission_ns;
  // Host result planning, submission, and readiness registration.
  uint64_t submit_ns;
  // Submission return through successful host readiness collection.
  uint64_t completion_wait_ns;
  // Shared source result collection attributed to this request.
  uint64_t collect_ns;
  // Modality semantic JSON encoding, excluding timing metadata.
  uint64_t response_encode_ns;
  // Direct receipt through completed source collection before metadata work.
  uint64_t service_ns;
} loom_service_finite_request_statistics_t;

// Replaces the terminal brace of a trusted protocol-produced top-level JSON
// object with a timings member. An append failure leaves a partial response for
// the normal request-failure path to discard.
iree_status_t loom_service_finite_response_append_statistics(
    const loom_service_finite_request_statistics_t* statistics,
    iree_string_builder_t* response);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVICE_FINITE_STATISTICS_H_
