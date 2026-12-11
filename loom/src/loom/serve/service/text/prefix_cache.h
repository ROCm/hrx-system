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
  // Time of that admission or capture, for oldest-idle-first parking.
  iree_time_t last_active_time;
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
  // Parked frontiers, newest first, at most capacity of them.
  loom_serve_text_prefix_parked_t* parked;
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

// Lets pressure park records through model's snapshot store from now on: a
// record evicted for room or displaced by a wake is parked when nothing else
// holds it. A record displaced by a new capture is released.
void loom_serve_text_prefix_cache_enable_parking(
    loom_serve_text_prefix_cache_t* cache, loom_serve_text_model_t* model);

// Whether pressure may suspend entry and park it: a resident frontier without
// media that nothing else references, borrows or protects.
bool loom_serve_text_prefix_cache_is_parkable(
    const loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* entry,
    const loom_serve_text_prefix_entry_t* protected_entry);

// Identity of a frontier's tokens. Every shard of a ring captures the same
// frontiers from the same tokens, so this names one on all of them, which a
// record's serial does not.
uint64_t loom_serve_text_prefix_cache_identity(const int32_t* tokens,
                                               iree_host_size_t count);

// Finds the resident record of count tokens with identity, or NULL.
loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_find_identity(
    loom_serve_text_prefix_cache_t* cache, iree_host_size_t count,
    uint64_t identity);

// Whether a parked frontier of count tokens has identity.
bool loom_serve_text_prefix_cache_holds_parked(
    const loom_serve_text_prefix_cache_t* cache, iree_host_size_t count,
    uint64_t identity);

// Releases the oldest parked frontiers past capacity: their snapshots, files
// and token copies.
void loom_serve_text_prefix_cache_trim_parked(
    loom_serve_text_prefix_cache_t* cache);

// Moves a record whose suspension completed into the parked frontiers, freeing
// the record, then trims the parked frontiers. A record that is not parkable is
// left unchanged and false is returned.
bool loom_serve_text_prefix_cache_park(loom_serve_text_prefix_cache_t* cache,
                                       loom_serve_text_prefix_entry_t* entry);

// Finds the parked frontier of the longest exact strict token prefix longer
// than minimum_count, or NULL. Parked frontiers carry no media.
loom_serve_text_prefix_parked_t* loom_serve_text_prefix_cache_find_parked(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    iree_host_size_t count, const int32_t* tokens,
    iree_host_size_t minimum_count);

// Wakes a parked frontier into a record once its snapshot is in RAM, retiring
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

// Captures a natural intermediate prefill frontier. A matching ancestor,
// resident or parked, may extend once count reaches extension_start, unless
// that ancestor already reaches it. A parked ancestor declines any capture in
// a full table. The caller derives extension_start from the prompt length and
// maximum scheduled prefill window. restored_prefix_count identifies the
// prefix-cache endpoint actually restored when this request was admitted. An
// extension uses an empty record or, in a full table, replaces its deepest
// unprotected ancestor when an earlier matching checkpoint remains. A request
// admitted from a sole shared ancestor instead preserves that root and replaces
// the oldest unrelated endpoint. A cold request uses ordinary LRU for its first
// frontier but cannot consume another full-table record during the same
// request. The whole-request media key prevents a partial frontier from
// aliasing differently placed media. The row has completed accepted work; its
// active completion reservation survives capture. Capacity denial is ordinary:
// a zero frontier means no submitted pin. Any frontier must retire before
// lookup, eviction or further model mutation. Failure leaves accepted native
// ownership with the outer model.
iree_status_t loom_serve_text_prefix_cache_submit(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    loom_serve_text_row_t* row, iree_host_size_t count, const int32_t* tokens,
    iree_host_size_t restored_prefix_count, iree_host_size_t extension_start,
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
