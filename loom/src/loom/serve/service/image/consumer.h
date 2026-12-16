// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_IMAGE_CONSUMER_H_
#define LOOM_SERVE_SERVICE_IMAGE_CONSUMER_H_

#include "iree/base/api.h"
#include "iree/base/string_builder.h"
#include "loom/serve/service/image/request.h"
#include "loom/service/image/statistics.h"

#ifdef __cplusplus
extern "C" {
#endif

// Semantic terminal result supplied to an image-specific delivery adapter.
// The distinction preserves the producing stage and its original diagnostic;
// the consumer independently selects its wire representation.
typedef enum loom_serve_image_result_e {
  LOOM_SERVE_IMAGE_RESULT_COMPLETED = 0,
  LOOM_SERVE_IMAGE_RESULT_REQUEST_REJECTED,
  LOOM_SERVE_IMAGE_RESULT_REQUEST_FAILED,
  LOOM_SERVE_IMAGE_RESULT_GENERATION_REJECTED,
  LOOM_SERVE_IMAGE_RESULT_GENERATION_FAILED,
  LOOM_SERVE_IMAGE_RESULT_CANCELLED,
} loom_serve_image_result_t;

// One accepted image's output destination. Owner operations never run
// concurrently. encode is immutable projection policy and never borrows self;
// end and discard each consume the receipt exactly once.
typedef struct loom_serve_image_consumer_vtable_t {
  // Owner-only interest query. Once false, it never becomes true again.
  bool (*is_open)(void* self);
  // Encodes one PNG into the consumer-specific success body on the exclusive
  // CPU loan. The request and PNG are borrowed only for this call. The
  // consumer completes delivery-specific work observations in |work|.
  iree_status_t (*encode)(const loom_serve_image_request_t* request,
                          iree_const_byte_span_t png,
                          iree_host_size_t batch_size,
                          uint64_t submission_count, iree_time_t arrival_time,
                          loom_service_image_work_t* work,
                          iree_string_builder_t* output);
  // Consumes an interested destination. output contains the encoded success
  // body for COMPLETED and is owner-serialized scratch for other results.
  // Only explanation and the code are suitable for the remote caller. The
  // borrowed status can describe an entire batch or a model failure.
  // out_delivered reports destination acceptance, not physical I/O completion.
  iree_status_t (*end)(void* self, loom_serve_image_result_t result,
                       const iree_status_t status,
                       iree_string_view_t explanation,
                       iree_string_builder_t* output, bool* out_delivered);
  // Relinquishes a dead destination immediately, independently of semantic
  // input and CPU/device retirement.
  void (*discard)(void* self);
} loom_serve_image_consumer_vtable_t;

typedef struct loom_serve_image_consumer_t {
  // Owned destination receipt, consumed by end or discard.
  void* self;
  // Immutable process-lifetime operations; nonnull for an owned receipt.
  const loom_serve_image_consumer_vtable_t* vtable;
} loom_serve_image_consumer_t;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_IMAGE_CONSUMER_H_
