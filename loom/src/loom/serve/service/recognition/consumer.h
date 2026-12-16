// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_RECOGNITION_CONSUMER_H_
#define LOOM_SERVE_SERVICE_RECOGNITION_CONSUMER_H_

#include "iree/base/api.h"
#include "loom/serve/service/recognition/document.h"
#include "loom/serve/service/recognition/stream.h"
#include "loom/service/outcome.h"

#ifdef __cplusplus
extern "C" {
#endif

// Finite-adapter work and direct request-wall observations. The semantic owner
// fills execution fields; the consumer completes response fields at delivery.
typedef struct loom_serve_transcription_statistics_t {
  // Multipart file payload bytes accepted at the public request boundary.
  uint64_t uploaded_bytes;
  // Frontend receipt through acceptance of the bounded recognition stream.
  uint64_t request_queue_ns;
  // Container decode, conversion, resampling, and F32LE normalization work.
  uint64_t decode_ns;
  // Time staged decoded frames remain blocked on stream input credit.
  uint64_t input_backpressure_ns;
  // Final semantic response encoding before timing metadata.
  uint64_t response_encode_ns;
  // Frontend receipt through the semantic response body becoming complete.
  uint64_t service_ns;
} loom_serve_transcription_statistics_t;

// Owner-serialized, allocation-reusing storage for one consumer call. A
// consumer may assign each builder any role and must reset before use.
typedef struct loom_serve_transcription_consumer_scratch_t {
  // Primary payload under construction.
  iree_string_builder_t body;
  // Side metadata derived from the completed payload.
  iree_string_builder_t metadata;
  // Final transport representation when framing and body must be contiguous.
  iree_string_builder_t response;
} loom_serve_transcription_consumer_scratch_t;

// One accepted finite transcription's output destination. Owner operations
// never run concurrently, and no worker borrows the receipt. discard and end
// each consume it exactly once.
typedef struct loom_serve_transcription_consumer_vtable_t {
  // Owner-only interest query. Once false, it never becomes true again.
  bool (*is_open)(void* self);
  // Relinquishes a dead destination immediately, independently of semantic
  // input and worker retirement.
  void (*discard)(void* self);
  // Consumes an interested destination. A completed document is borrowed only
  // for this call. Completed work carries immutable stream and enclosing
  // request statistics; rejected work supplies neither stream statistics nor
  // response timing. Failed and rejected outcomes carry their owning
  // diagnostic in |status|. Only the code and |explanation| are suitable for
  // a remote caller. |scratch| is owner-serialized temporary storage.
  // |out_delivered| reports acceptance by the destination, not physical I/O
  // completion. Delivery failure is request-local.
  iree_status_t (*end)(
      void* self, const loom_serve_recognition_document_t* document,
      loom_service_work_result_t work,
      const loom_serve_recognition_stream_statistics_t* stream_statistics,
      const loom_serve_transcription_statistics_t* statistics,
      iree_time_t arrival_time, const iree_status_t status,
      iree_string_view_t explanation,
      loom_serve_transcription_consumer_scratch_t* scratch,
      bool* out_delivered);
} loom_serve_transcription_consumer_vtable_t;

typedef struct loom_serve_transcription_consumer_t {
  // Owned destination receipt, consumed by discard or end.
  void* self;
  // Immutable process-lifetime operations; nonnull for an owned receipt.
  const loom_serve_transcription_consumer_vtable_t* vtable;
} loom_serve_transcription_consumer_t;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_RECOGNITION_CONSUMER_H_
