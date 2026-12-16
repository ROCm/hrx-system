// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVICE_FINITE_CONSUMER_H_
#define LOOM_SERVICE_FINITE_CONSUMER_H_

#include "loom/service/finite/protocol.h"
#include "loom/service/finite/result.h"
#include "loom/service/finite/statistics.h"
#include "loom/service/outcome.h"

// One accepted request's interest, input ownership, and output destination.
// Owner operations never run concurrently. prepare_output alone runs on a CPU
// loan, disjoint from interest queries; end follows the final loan's release.
typedef struct loom_service_finite_consumer_vtable_t {
  // Owner-only interest query. Once false, it never becomes true again.
  bool (*is_open)(void* self);
  // Optional immediate peer cancellation, without consuming the receipt or
  // invalidating input borrowed by a CPU task. end still follows retirement.
  // Device-only consumers need no peer action and may leave this null.
  void (*cancel)(void* self);
  // Optional owner publication after the final output-producing submission.
  // Results spanning epochs preserve the original logical request row order.
  // The result is borrowed for this call; retaining it permits dependency-based
  // device composition without a host wait. Publication does not imply
  // retirement.
  void (*publish)(void* self, loom_service_finite_result_t* result,
                  iree_host_size_t request_index, iree_host_size_t row_count);
  // Optional host-output preparation on a finite CPU loan. Its presence
  // requests shared cohort downloads, retained until all logical rows are
  // available; device-only consumers leave it null. Implementations reset the
  // output and may add transport framing. The service then encodes the semantic
  // response once. Input and output storage stay live until end.
  iree_status_t (*prepare_output)(void* self, iree_string_builder_t* output);
  // Consumes the receipt after source/CPU borrowers retire. status is borrowed;
  // work distinguishes cancellation, a request refusal and a failure even
  // when those carry the same status code.
  // Only explanation and the code are suitable for returning to a remote
  // caller. The borrowed status can include shared execution diagnostics.
  // statistics is nonnull only for completed successful work. Output contains
  // successful encoding or is available for an error response. A consumer may
  // move its owning builder, leaving it initialized and empty; otherwise
  // storage remains borrowed through this call. out_delivered reports
  // acceptance by a still-interested consumer, not physical I/O completion.
  // Delivery failures are request-local and never fail the model's peers.
  iree_status_t (*end)(
      void* self, const loom_service_finite_protocol_t* protocol,
      const iree_status_t status, loom_service_work_result_t work,
      iree_string_view_t explanation,
      const loom_service_finite_request_statistics_t* statistics,
      iree_string_builder_t* output, bool* out_delivered);
} loom_service_finite_consumer_vtable_t;

typedef struct loom_service_finite_consumer_t {
  // Owned receipt preserving input bytes until end, even after lost interest.
  void* self;
  // Immutable process-lifetime operations; nonnull for an accepted receipt.
  const loom_service_finite_consumer_vtable_t* vtable;
} loom_service_finite_consumer_t;

#endif  // LOOM_SERVICE_FINITE_CONSUMER_H_
