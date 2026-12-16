// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_IMAGE_SERVICE_H_
#define LOOM_SERVE_SERVICE_IMAGE_SERVICE_H_

#include "loom/runtime/host/host.h"
#include "loom/serve/service/image/consumer.h"
#include "loom/serve/service/image/generator.h"
#include "loom/serve/service/service.h"
#include "loom/service/diagnostic.h"
#include "loom/service/telemetry/lifecycle.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_serve_image_service_options_t {
  // Borrowed deployment name, outliving the service. Source identity remains
  // owned by the generator independently of semantic request selection.
  iree_string_view_t name;
  // Default output pixel width for requests omitting size.
  uint32_t width;
  // Default output pixel height for requests omitting size.
  uint32_t height;
  // Positive additional host request credit beyond the first admitted image.
  // Queued and active cohort items share the total pending_capacity + 1 bound.
  iree_host_size_t pending_capacity;
  // Retained execution choices including original/pending/failed candidates;
  // zero disables reconfiguration independently of request admission.
  iree_host_size_t variant_capacity;
  // Periodic telemetry snapshot interval; zero disables periodic records,
  // not counters or lifecycle records. Consumers pull JSONL through /logz.
  iree_duration_t heartbeat_interval;
  // History storage is optional and independent of execution and counters.
  loom_service_history_mode_t history_mode;
  // Optional trusted host observation of settled request failures.
  loom_service_request_diagnostic_sink_t diagnostic_sink;
} loom_serve_image_service_options_t;

typedef struct loom_serve_image_service_t loom_serve_image_service_t;

// Creates bounded image admission without accepting asynchronous work.
// Model calls are serialized by the router; request/cohort preparation and
// encoding share the host executor. The generator and deployment name outlive
// this object. A supplied telemetry stream is borrowed through destruction and
// preserves the registration's history. NULL creates private history by
// default.
iree_status_t loom_serve_image_service_allocate(
    loom_runtime_host_t* host, loom_serve_image_generator_t generator,
    const loom_serve_image_service_options_t* options,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_image_service_t** out_service);

// Borrows the transport-neutral runtime and native capabilities. Prepared
// requests wait for shared admission without retaining device pins; compatible
// requests share one command cohort. One PNG encoder borrows each surviving
// RGBA range in turn, and delivery never retains model output or workspace.
loom_serve_service_t loom_serve_image_service_interface(
    loom_serve_image_service_t* service);

// Copies stable model/default parameters needed to decode owned request input.
loom_serve_image_request_options_t loom_serve_image_service_request_options(
    const loom_serve_image_service_t* service);

// Bounded semantic admission on the serialized owner. Acceptance moves both
// initialized values and clears them. Pressure leaves both untouched and
// succeeds with out_accepted false. Failure also preserves caller ownership.
iree_status_t loom_serve_image_service_try_accept(
    loom_serve_image_service_t* service, loom_serve_image_request_t* request,
    iree_time_t arrival_time, loom_serve_image_consumer_t* consumer,
    bool* out_accepted);

// Settles a refusal or request failure before admission transfers ownership.
// Consumes and clears the delivery receipt. A fixed refusal supplies a reply
// code and public explanation with no work cause. A preparation error lends
// its original status and an explanation for this caller only.
void loom_serve_image_service_decline(loom_serve_image_service_t* service,
                                      iree_time_t arrival_time,
                                      loom_serve_image_consumer_t* consumer,
                                      loom_serve_image_result_t result,
                                      iree_status_code_t code,
                                      iree_string_view_t explanation,
                                      const iree_status_t work_status);

// Relinquishes host requests after CPU/device callbacks and timer receipts
// retire. Failed readiness leaves device ownership for outer model destruction;
// this function does not drain or destroy the model. NULL is accepted.
void loom_serve_image_service_free(loom_serve_image_service_t* service);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_IMAGE_SERVICE_H_
