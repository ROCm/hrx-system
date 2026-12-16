// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_SPEECH_CONSUMER_H_
#define LOOM_SERVE_SERVICE_SPEECH_CONSUMER_H_

#include "loom/serve/service/speech/generator.h"
#include "loom/serve/service/speech/statistics.h"
#include "loom/service/outcome.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_serve_speech_consumer_t loom_serve_speech_consumer_t;

// One request's output owner. The service retains this receipt through every
// accepted CPU borrower and source release. Only encode runs on a worker; all
// other operations run on the serialized serving owner. encode may overlap
// interest/credit queries or cancel and therefore never accesses their fields.
typedef struct loom_serve_speech_consumer_vtable_t {
  // Whether the caller still wants output. False cannot become true again.
  bool (*is_open)(const loom_serve_speech_consumer_t* consumer);
  // Whether another bounded block can be accepted. Queries never wait.
  bool (*can_write)(const loom_serve_speech_consumer_t* consumer);
  // Whether successful terminal metadata or completion can be accepted after
  // source release. This is independent of waveform credit: native output may
  // retain its final block while the service ends, while HTTP may need one
  // final send slot. Failure and cancellation do not wait for this credit.
  bool (*can_end)(const loom_serve_speech_consumer_t* consumer);
  // Copies/converts one retired source block into bounded consumer storage.
  // Source views stay borrowed only through this finite CPU call. No owner
  // field is touched and no transport or device operation is submitted.
  // Failure terminates this request; the partially encoded block is never
  // published. end consumes the receipt after all accepted borrowers retire.
  iree_status_t (*encode)(loom_serve_speech_consumer_t* consumer,
                          const loom_serve_speech_block_t* block);
  // Publishes the encoded block after its CPU borrower retires. On OK the
  // result distinguishes accepted output, an empty step, backpressure and
  // permanent withdrawal without a second, racy interest query.
  iree_status_t (*publish)(loom_serve_speech_consumer_t* consumer,
                           loom_service_publication_t* out_result);
  // Stops interest and releases transport ownership without freeing storage
  // still borrowed by encode. Idempotent; end still consumes the receipt.
  void (*cancel)(loom_serve_speech_consumer_t* consumer);
  // Consumes the receipt after every CPU borrower joins. The source has either
  // released its request or retained it for terminal model teardown; neither
  // path can access this consumer again. Status is borrowed during the call.
  // Only explanation and the code are suitable for the remote caller.
  // Statistics is non-NULL only for completed synthesis, is borrowed during
  // the call, and excludes terminal metadata delivery. Independently owned
  // final output, statistics, or status may survive this operation.
  // out_delivered reports acceptance of the terminal result, independently
  // of the work result and any previously accepted blocks.
  iree_status_t (*end)(loom_serve_speech_consumer_t* consumer,
                       loom_service_work_result_t work,
                       const loom_serve_speech_request_statistics_t* statistics,
                       const iree_status_t status,
                       iree_string_view_t explanation, bool* out_delivered);
} loom_serve_speech_consumer_vtable_t;

// First member of each native or HTTP receipt. The queue transfers one owning
// pointer to the row. Only end consumes it, after the final CPU borrower.
struct loom_serve_speech_consumer_t {
  // Immutable operations shared by all receipts of this implementation.
  const loom_serve_speech_consumer_vtable_t* vtable;
};

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_SPEECH_CONSUMER_H_
