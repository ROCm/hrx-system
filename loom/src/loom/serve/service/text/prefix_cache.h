// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_PREFIX_CACHE_H_
#define LOOM_SERVE_SERVICE_TEXT_PREFIX_CACHE_H_

#include "loom/serve/service/text/chat.h"
#include "loom/serve/service/text/model.h"

#ifdef __cplusplus
extern "C" {
#endif

// An exact consumed-token and complete ordered-media frontier, independent of
// canonical chat histories. The service owner protects a selected record
// through reservation readiness.
typedef struct loom_serve_text_prefix_entry_t {
  // Owned immutable endpoint; NULL denotes an available record.
  loom_serve_text_checkpoint_t* state;
  // Owned token IDs that produced state, with no selected/unconsumed token.
  int32_t* tokens;
  // Consumed positions and number of IDs in tokens.
  iree_host_size_t count;
  // Exact ordered request media identity contributing to state.
  loom_serve_text_chat_media_identity_t media;
  // Monotonic last successful admission or capture, for cold LRU eviction.
  uint64_t serial;
  // Prepared requests borrowing this immutable record across media work.
  iree_host_size_t pending;
} loom_serve_text_prefix_entry_t;

// A prefill frontier moved out of device memory into the snapshot store,
// holding no endpoint record until a request that extends it wakes it.
typedef struct loom_serve_text_prefix_parked_t {
  struct loom_serve_text_prefix_parked_t* next;
  // Owned token IDs that produced the frontier.
  int32_t* tokens;
  iree_host_size_t count;
  loom_serve_text_parked_state_t state;
} loom_serve_text_prefix_parked_t;

typedef struct loom_serve_text_prefix_cache_t {
  // Allocator owning records and their compact token copies.
  iree_allocator_t host_allocator;
  // Model whose snapshot store parks evicted frontiers, or NULL to release
  // them.
  loom_serve_text_model_t* model;
  // Parked frontiers, newest first.
  loom_serve_text_prefix_parked_t* parked;
  // Record the last successful capture went into, until it is parked.
  loom_serve_text_prefix_entry_t* captured;
  // Fixed records mutated only by the serialized service owner.
  loom_serve_text_prefix_entry_t* entries;
  // Configured endpoint bound; zero disables lookup and capture.
  iree_host_size_t capacity;
  // Occupied records, including captures awaiting device readiness.
  iree_host_size_t count;
  // Monotonic recency identity, independent of session/request identity.
  uint64_t serial;
} loom_serve_text_prefix_cache_t;

// Allocates host records only. Native checkpoint capacity is reserved by the
// model configuration. Partial initialization supports reset/deinitialize.
iree_status_t loom_serve_text_prefix_cache_initialize(
    iree_host_size_t capacity, iree_allocator_t host_allocator,
    loom_serve_text_prefix_cache_t* out_cache);

// Releases normal completed owners. Failed readiness leaves native handles to
// model destruction; host copies can retire after CPU borrowers relinquish.
void loom_serve_text_prefix_cache_reset(loom_serve_text_prefix_cache_t* cache,
                                        iree_status_code_t terminal_code);
void loom_serve_text_prefix_cache_deinitialize(
    loom_serve_text_prefix_cache_t* cache);

// Parks frontiers through model's snapshot store from now on: each capture is
// suspended as soon as it is ready and moved out of its record, and a record
// whose frontier is already suspended is emptied the same way when it is
// needed. Other records are released as before.
void loom_serve_text_prefix_cache_enable_parking(
    loom_serve_text_prefix_cache_t* cache, loom_serve_text_model_t* model);

// Finds the parked frontier of the longest exact strict token prefix longer
// than minimum_count, or NULL. Parked frontiers carry no media.
loom_serve_text_prefix_parked_t* loom_serve_text_prefix_cache_find_parked(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    iree_host_size_t count, const int32_t* tokens,
    iree_host_size_t minimum_count);

// Moves a record whose frontier is suspended and owned by the cache alone into
// the parked frontiers, freeing the record and its endpoint. Returns false,
// changing nothing, otherwise.
bool loom_serve_text_prefix_cache_park(loom_serve_text_prefix_cache_t* cache,
                                       loom_serve_text_prefix_entry_t* entry);

// Wakes a parked frontier into a record once its snapshot is in RAM, parking
// the oldest unprotected record first when none is free. *out_entry is NULL
// while the snapshot is still being read from disk or no record can be had;
// the read is queued and the caller retries.
iree_status_t loom_serve_text_prefix_cache_wake(
    loom_serve_text_prefix_cache_t* cache,
    loom_serve_text_prefix_parked_t* parked,
    const loom_serve_text_prefix_entry_t* protected_entry,
    loom_serve_text_prefix_entry_t** out_entry);

// Finds the longest exact strict token prefix with the same complete ordered
// media identity. At least one known input remains so selection runs normally;
// this never synthesizes a selected pending token. Lookup is cold admission
// work and does not change recency on failed retries.
loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_find(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    iree_host_size_t count, const int32_t* tokens);

// Records one successful admission using an endpoint, not a lookup attempt.
void loom_serve_text_prefix_cache_touch(loom_serve_text_prefix_cache_t* cache,
                                        loom_serve_text_prefix_entry_t* entry);

// Captures a natural intermediate prefill frontier. A matching ancestor may
// extend into an empty record once count reaches extension_start, unless that
// ancestor already reaches it; with parking, a full table parks its oldest
// record for the extension instead of declining it. The caller derives extension_start from the
// prompt length and maximum scheduled prefill window. Descendants never evict
// an entry; new branches use ordinary LRU. The whole-request media key prevents
// a partial frontier from aliasing differently placed media. The row has
// completed accepted work; its active completion reservation survives capture.
// A new branch in a full table evicts its oldest unprotected entry. Capacity
// denial is ordinary: a zero frontier means no submitted pin. Any frontier must
// retire before lookup, eviction or further model mutation. Failure leaves
// accepted native ownership with the outer model.
iree_status_t loom_serve_text_prefix_cache_submit(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    loom_serve_text_row_t* row, iree_host_size_t count, const int32_t* tokens,
    iree_host_size_t extension_start,
    const loom_serve_text_prefix_entry_t* protected_entry, bool* out_evicted,
    loom_runtime_execution_frontier_t* out_frontier);

// Releases one unborrowed endpoint at a successfully retired model boundary.
// The caller schedules physical trim after logical release.
void loom_serve_text_prefix_cache_release(
    loom_serve_text_prefix_cache_t* cache,
    loom_serve_text_prefix_entry_t* entry);
bool loom_serve_text_prefix_cache_evict(
    loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry);

// Marks each reference eviction could release for one source retention query.
// The caller clears all model marks after that query, including on failure.
void loom_serve_text_prefix_cache_select_reclaimable(
    const loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_PREFIX_CACHE_H_
