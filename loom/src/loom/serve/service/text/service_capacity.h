// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_SERVICE_CAPACITY_H_
#define LOOM_SERVE_SERVICE_TEXT_SERVICE_CAPACITY_H_

#include "iree/base/internal/arena.h"
#include "loom/serve/service/text/packing.h"
#include "loom/serve/service/text/service.h"
#include "loom/serve/service/text/session.h"

#ifdef __cplusplus
extern "C" {
#endif

// A CPU task prepares source/host storage without touching the shared pool.
// The serialized owner submits native growth, then joins its queue frontier.
// Public inspection sees the old directory until publication. Existing records
// remain stable throughout either loan.
typedef struct loom_serve_text_service_capacity_t {
  // Requested next capacity, independent of the submitted work and live KV
  // extent.
  iree_host_size_t requested;
  // Initialized prefix of sessions; the old prefix is borrowed, not owned.
  iree_host_size_t count;
  // Owned replacement directory; the service arena owns its stable records.
  loom_serve_text_session_t** sessions;
  // Owned zeroed readiness entries for the next directory.
  loom_serve_ready_span_t* ready;
  // Owned source preparation, null when a model borrower deferred growth.
  loom_serve_text_resize_t* resize;
  // Native backing already accepted for the eager replacements.
  loom_runtime_storage_acquisition_t* acquisition;
  // Returns unpublished session records to the arena on refusal.
  iree_arena_checkpoint_t checkpoint;
  // Queued receipts served at the current width after a capacity miss.
  uint64_t declined_through;
} loom_serve_text_service_capacity_t;

// Called after selection found no idle resident. A successful retired owner
// starts amortized growth up to max_sessions; a reached ceiling, accepted
// epochs, and prepared continuations leave demand pending without growth.
bool loom_serve_text_service_capacity_begin(loom_serve_text_service_t* service,
                                            uint64_t receipt);

// After CPU readiness, joins accepted backing before submitting migration
// or discarding on stop. A capacity miss preserves all existing sessions.
iree_status_t loom_serve_text_service_capacity_advance(
    loom_serve_text_service_t* service, bool stopping);

// After successful device readiness, atomically publishes the new directory
// on the owner. Normal request admission still reserves actual memory credit.
void loom_serve_text_service_capacity_publish(
    loom_serve_text_service_t* service);

// Releases unconsumed host preparation after all CPU/device borrowers retire.
void loom_serve_text_service_capacity_discard(
    loom_serve_text_service_t* service);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_SERVICE_CAPACITY_H_
