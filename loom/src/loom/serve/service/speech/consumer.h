// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_SPEECH_CONSUMER_H_
#define LOOM_SERVE_SERVICE_SPEECH_CONSUMER_H_

#include "loom/serve/service/speech/generator.h"
#include "loom/serve/service/speech/statistics.h"
#include "loom/service/telemetry/record.h"

#ifdef __cplusplus
extern "C" {
#endif

// One request's output owner. The service retains this receipt through every
// accepted CPU borrower and source release. Only encode runs on a worker; all
// other operations run on the serialized serving owner. encode may overlap
// interest/credit queries or cancel and therefore never accesses their fields.
typedef struct loom_serve_speech_consumer_t {
  // Owned consumer receipt, consumed exactly once by end.
  void* self;
  // Whether the caller still wants output. False cannot become true again.
  bool (*is_open)(void* self);
  // Whether another bounded block can be accepted. Queries never wait.
  bool (*can_write)(void* self);
  // Whether successful terminal metadata or completion can be accepted after
  // source release. This is independent of waveform credit: native output may
  // retain its final block while the service ends, while HTTP may need one
  // final send slot. Failure and cancellation do not wait for this credit.
  bool (*can_end)(void* self);
  // Copies/converts one retired source block into bounded consumer storage.
  // Source views stay borrowed only through this finite CPU call. No owner
  // field is touched and no transport or device operation is submitted.
  // Failure terminates this request; the partially encoded block is never
  // published. end consumes the receipt after all accepted borrowers retire.
  iree_status_t (*encode)(void* self, const loom_serve_speech_block_t* block);
  // Publishes the encoded block after its CPU borrower retires. False means no
  // bytes/state were accepted because of output pressure or closure; the
  // caller rechecks is_open to distinguish them. Success with true consumes
  // this publication even for a source step producing no waveform.
  iree_status_t (*publish)(void* self, bool* out_published);
  // Stops interest and releases transport ownership without freeing storage
  // still borrowed by encode. Idempotent; end still consumes the receipt.
  void (*cancel)(void* self);
  // Consumes the receipt after every CPU borrower joins. The source has either
  // released its request or retained it for terminal model teardown; neither
  // path can access this consumer again. Status is borrowed during the call.
  // Statistics is non-NULL only for completed synthesis, is borrowed during
  // the call, and excludes terminal metadata delivery. Independently owned
  // final output, statistics, or status may survive this operation.
  iree_status_t (*end)(void* self, loom_service_telemetry_outcome_t outcome,
                       const loom_serve_speech_request_statistics_t* statistics,
                       const iree_status_t status);
} loom_serve_speech_consumer_t;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_SPEECH_CONSUMER_H_
