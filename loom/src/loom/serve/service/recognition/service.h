// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_RECOGNITION_SERVICE_H_
#define LOOM_SERVE_SERVICE_RECOGNITION_SERVICE_H_

#include "loom/runtime/telemetry/stream.h"
#include "loom/serve/service/recognition/consumer.h"
#include "loom/serve/service/recognition/stream.h"
#include "loom/serve/service/recognition/transcription.h"
#include "loom/serve/service/service.h"
#include "loom/service/diagnostic.h"
#include "loom/service/outcome.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_serve_recognition_service_t
    loom_serve_recognition_service_t;

typedef struct loom_serve_recognition_service_options_t {
  // Deployment name borrowed through adapter retirement.
  iree_string_view_t name;
  // Recognition requires transcripts and exposes HTTP transcription; activity
  // requires activity observations and accepts native inference only.
  loom_service_kind_t kind;
  // Host-only queue capacity beyond the source's resident streams.
  iree_host_size_t pending_capacity;
  // Maximum copied source options for each stream.
  iree_host_size_t request_limit;
  // Maximum retained transcript document per stream.
  iree_host_size_t document_limit;
  // Input and output frames processed per CPU turn, independent of duration.
  iree_host_size_t decode_frames;
  // Per-upload bytes for rate-conversion coefficients, history, and scratch.
  iree_host_size_t conversion_limit;
  // Optional trusted host observation of settled request failures.
  loom_service_request_diagnostic_sink_t diagnostic_sink;
} loom_serve_recognition_service_options_t;

// Common semantic owner over continuing-input stream execution. Its bounded
// request ledger owns admission, drain accounting, terminal observations, and
// finite transcription inputs independently of frontend delivery. Model work
// and PCM conversion share the host executor. Native callers retain final
// documents independently of this owner. The generator/model outlives this
// owner.
iree_status_t loom_serve_recognition_service_allocate(
    loom_runtime_host_t* host, loom_serve_recognition_generator_t generator,
    const loom_serve_recognition_service_options_t* options,
    loom_runtime_telemetry_stream_t* telemetry, iree_allocator_t host_allocator,
    loom_serve_recognition_service_t** out_service);

// Borrows the transport-neutral runtime and native admission capabilities.
// Frontends compose their own routing and delivery projection over this view.
loom_serve_service_t loom_serve_recognition_service_interface(
    loom_serve_recognition_service_t* service);

// Copies stable parameters needed to construct an owned finite transcription.
loom_serve_transcription_options_t
loom_serve_recognition_service_transcription_options(
    const loom_serve_recognition_service_t* service);

// Bounded semantic admission on the serialized owner. Acceptance moves both
// initialized values and clears them. Pressure leaves both untouched and
// succeeds with |out_accepted| false. Failure also preserves caller ownership.
iree_status_t loom_serve_recognition_service_try_accept_transcription(
    loom_serve_recognition_service_t* service,
    loom_serve_transcription_t* transcription, iree_time_t arrival_time,
    loom_serve_transcription_consumer_t* consumer, bool* out_accepted);

// Settles a refusal or request failure before admission transfers ownership.
// Consumes and clears the delivery receipt. A fixed refusal supplies a reply
// code and public explanation with no work cause. A preparation error lends
// its original status and an explanation for this caller only.
void loom_serve_recognition_service_decline_transcription(
    loom_serve_recognition_service_t* service, iree_time_t arrival_time,
    loom_serve_transcription_consumer_t* consumer,
    loom_service_work_result_t work, iree_status_code_t code,
    iree_string_view_t explanation, const iree_status_t work_status);

// Releases after STOPPING has drained accepted CPU/device callbacks and every
// consumer receipt. Never waits for model execution. NULL is accepted.
void loom_serve_recognition_service_free(
    loom_serve_recognition_service_t* service);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_RECOGNITION_SERVICE_H_
