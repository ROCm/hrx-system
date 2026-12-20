// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_SPEECH_CHECKPOINT_H_
#define LOOM_SERVE_SERVICE_SPEECH_CHECKPOINT_H_

#include "loom/runtime/parameter/residency.h"
#include "loom/runtime/storage/memory.h"
#include "loom/runtime/wake.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_serve_speech_checkpoint_t loom_serve_speech_checkpoint_t;

// Access passed to the source once per admitted synthesis using a speaker.
typedef enum loom_serve_speech_checkpoint_access_e {
  // Build from the model's retained speaker representation in the request row.
  LOOM_SERVE_SPEECH_CHECKPOINT_UNCACHED = 0,
  // Build in the request row and publish the prefix into the supplied range.
  LOOM_SERVE_SPEECH_CHECKPOINT_SAVE = 1,
  // Seed the request row from a previously completed prefix.
  LOOM_SERVE_SPEECH_CHECKPOINT_RESTORE = 2,
} loom_serve_speech_checkpoint_access_t;

// The serialized service owner mutates the cache. Device and CPU workers can
// borrow a lease's immutable buffer and offset until their work retires.
typedef struct loom_serve_speech_checkpoint_cache_t {
  // Borrowed address arena shared with model conditioning, or NULL if fixed.
  loom_runtime_memory_arena_t* arena;
  // Shares idle checkpoint reclamation with the model parameter admission.
  loom_runtime_residency_t* residency;
  // Borrowed device-wide backing budget.
  loom_runtime_memory_pool_t* pool;
  // Owns metadata for device ranges created on demand.
  iree_allocator_t host_allocator;
  // Least recently used entry, including protected active entries.
  loom_serve_speech_checkpoint_t* oldest;
  // Most recently used entry.
  loom_serve_speech_checkpoint_t* newest;
  // Unregistered, unpinned entries waiting for trim, still in the LRU.
  loom_serve_speech_checkpoint_t* retired;
  // Entry whose trim the owner submitted.
  loom_serve_speech_checkpoint_t* trimming;
  // Owned native trim completion, independent of synthesis readiness.
  loom_runtime_memory_operation_t* operation;
  // Wakes the service owner for queued trim and physical completion.
  loom_runtime_wake_callback_t observer;
} loom_serve_speech_checkpoint_cache_t;

// The registration owns a fixed canonical speaker and its checkpoint size.
// It must forget its entry before destroying the pointer slot. A non-null
// lease excludes reclamation through admission retries and accepted work.
// UNCACHED authorizes reconstruction from the speaker in the request row.
iree_status_t loom_serve_speech_checkpoint_acquire(
    loom_serve_speech_checkpoint_cache_t* cache, iree_device_size_t bytes,
    loom_serve_speech_checkpoint_t** registration,
    loom_serve_speech_checkpoint_t** out_lease,
    loom_serve_speech_checkpoint_access_t* out_access);

loom_runtime_virtual_buffer_t* loom_serve_speech_checkpoint_buffer(
    loom_serve_speech_checkpoint_t* lease);
uint64_t loom_serve_speech_checkpoint_offset(
    loom_serve_speech_checkpoint_t* lease);

// A completed writer makes the contents available to subsequent readers.
// An incomplete writer leaves only the canonical speaker representation.
void loom_serve_speech_checkpoint_release(
    loom_serve_speech_checkpoint_cache_t* cache,
    loom_serve_speech_checkpoint_t* lease, bool published);

// Hides this incarnation immediately. Existing numerical consumers retain
// their leases until their submitted device work retires.
void loom_serve_speech_checkpoint_forget(
    loom_serve_speech_checkpoint_cache_t* cache,
    loom_serve_speech_checkpoint_t* checkpoint);

loom_runtime_residency_reclaimer_t loom_serve_speech_checkpoint_reclaimer(
    loom_serve_speech_checkpoint_cache_t* cache);
bool loom_serve_speech_checkpoint_is_pending(
    loom_serve_speech_checkpoint_cache_t* cache);
iree_status_t loom_serve_speech_checkpoint_advance(
    loom_serve_speech_checkpoint_cache_t* cache, bool* progress);
void loom_serve_speech_checkpoint_set_observer(
    loom_serve_speech_checkpoint_cache_t* cache,
    loom_runtime_wake_callback_t observer);

// The owner has retired all device consumers and detached the arena.
iree_status_t loom_serve_speech_checkpoint_clear(
    loom_serve_speech_checkpoint_cache_t* cache);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_SPEECH_CHECKPOINT_H_
