// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_CHECKPOINT_REGISTRY_H_
#define LOOM_SERVE_SERVICE_TEXT_CHECKPOINT_REGISTRY_H_

#include "loom/serve/service/text/chat.h"
#include "loom/serve/service/text/model.h"

#ifdef __cplusplus
extern "C" {
#endif

// One immutable endpoint shared by named checkpoints and detached sessions.
// The serialized model owner mutates the record; a preparation job may borrow
// its canonical history until CPU release. Native branches retain independent
// state references after their admission. Names belong to the retaining owner.
typedef struct loom_serve_text_checkpoint_entry_t {
  // Owned native endpoint, including accepted but unpublished pin work.
  loom_serve_text_checkpoint_t* state;
  // Owned canonical transcript, independent of the originating session.
  loom_serve_text_chat_completion_t completion;
  // Consumed frontier captured with the pin.
  iree_host_size_t position;
  // Selected token not yet consumed at that frontier.
  int32_t token;
  // Source framing classification of the pending token.
  loom_serve_text_chat_boundary_t boundary;
  // Queued admission borrowers; deletion requires this count to be zero.
  iree_host_size_t pending;
} loom_serve_text_checkpoint_entry_t;

// Fixed host records over the model's native pin capacity. This is not a second
// device block allocator. Record pointers remain stable until deinitialization.
typedef struct loom_serve_text_checkpoint_registry_t {
  // Allocator owning the combined record and name storage.
  iree_allocator_t host_allocator;
  // Owned records at the base of the service construction allocation.
  loom_serve_text_checkpoint_entry_t* entries;
  // Trailing identifiers in the entries allocation, empty until pin readiness.
  char (*names)[65];
  // Number of allocated records, independent of resident session rows.
  iree_host_size_t capacity;
} loom_serve_text_checkpoint_registry_t;

// Allocates host records only. A zero capacity disables named endpoints.
// The initialized result may be deinitialized after success or failure.
iree_status_t loom_serve_text_checkpoint_registry_initialize(
    iree_host_size_t capacity, iree_allocator_t host_allocator,
    loom_serve_text_checkpoint_registry_t* out_registry);

// Ends all named ownership after queued/CPU borrowers have retired. Successful
// readiness permits native release; failed readiness leaves native handles with
// the model for actual retirement. Host transcripts are released in both cases.
// Repeated calls on an already reset registry are harmless.
void loom_serve_text_checkpoint_registry_reset(
    loom_serve_text_checkpoint_registry_t* registry,
    iree_status_code_t terminal_code);

// Releases host record storage after reset. Accepts partial initialization.
void loom_serve_text_checkpoint_registry_deinitialize(
    loom_serve_text_checkpoint_registry_t* registry);

// Returns a published entry, or NULL. The caller validates external identifiers
// and retains pending admission borrowers before returning its owner turn.
loom_serve_text_checkpoint_entry_t* loom_serve_text_checkpoint_registry_find(
    loom_serve_text_checkpoint_registry_t* registry, iree_string_view_t name);

// Returns an unused record, or NULL for ordinary capacity pressure. An accepted
// native pin occupies its record even before its name can be published.
loom_serve_text_checkpoint_entry_t*
loom_serve_text_checkpoint_registry_available(
    loom_serve_text_checkpoint_registry_t* registry);

// Publishes a successfully ready registry entry under a validated, unique name.
void loom_serve_text_checkpoint_registry_publish(
    loom_serve_text_checkpoint_registry_t* registry,
    loom_serve_text_checkpoint_entry_t* entry, iree_string_view_t name);

// Removes an unborrowed registry entry and its name at a completed model
// boundary. Live branches keep their independent references.
void loom_serve_text_checkpoint_registry_release(
    loom_serve_text_checkpoint_registry_t* registry,
    loom_serve_text_checkpoint_entry_t* entry);

// Submits into an available record and retains the row's canonical transcript.
// Native capacity denial leaves state NULL without acquiring host ownership.
// The owner excludes model mutation until successful ALL readiness; failure
// retains accepted native ownership for model retirement.
iree_status_t loom_serve_text_checkpoint_entry_submit_pin(
    loom_serve_text_checkpoint_entry_t* entry, loom_serve_text_row_t* row,
    const loom_serve_text_chat_completion_t* completion,
    loom_runtime_execution_frontier_t* out_frontier);

// Makes the endpoint's host snapshot resident ahead of a wake without waiting
// on a disk; see loom_serve_text_checkpoint_prefetch. Returns DEFERRED while
// its spill file is still being read. A NULL entry is accepted and verifies
// nothing.
iree_status_t loom_serve_text_checkpoint_entry_verify(
    const loom_serve_text_checkpoint_entry_t* entry);

// Retains a ready endpoint and its canonical history in an available record.
// Names and queued borrowers are independent; no device work is submitted.
void loom_serve_text_checkpoint_entry_retain(
    const loom_serve_text_checkpoint_entry_t* source,
    loom_serve_text_checkpoint_entry_t* target);

// Drops an unborrowed entry at a completed model boundary. Live branches keep
// their independent references. The record becomes available immediately.
void loom_serve_text_checkpoint_entry_release(
    loom_serve_text_checkpoint_entry_t* entry);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_CHECKPOINT_REGISTRY_H_
