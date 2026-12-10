// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_PARKED_H_
#define LOOM_SERVE_SERVICE_TEXT_PARKED_H_

#include "loom/serve/service/text/session_cache.h"

#ifdef __cplusplus
extern "C" {
#endif

// A conversation whose K/V lives only in the snapshot store. It holds no
// session-cache record and no model endpoint record, so the number of parked
// conversations is bounded by the store alone; one takes both back when its
// conversation returns.
typedef struct loom_serve_text_parked_t {
  struct loom_serve_text_parked_t* next;
  struct loom_serve_text_parked_t* previous;
  loom_serve_text_session_lifetime_t lifetime;
  // Transcript and frontier of the endpoint; its state is always NULL here.
  loom_serve_text_checkpoint_entry_t endpoint;
  loom_serve_text_parked_state_t state;
} loom_serve_text_parked_t;

typedef struct loom_serve_text_parked_list_t {
  iree_allocator_t host_allocator;
  loom_serve_text_parked_t* first;
  loom_serve_text_parked_t* last;
  iree_host_size_t count;
} loom_serve_text_parked_list_t;

void loom_serve_text_parked_list_initialize(
    iree_allocator_t host_allocator, loom_serve_text_parked_list_t* out_list);

// Ends every parked lifetime and releases its snapshot. With |persist| its
// spill file is written and kept for a later process; without, any spill file
// is removed, as a ring shard's recovery would remove it.
void loom_serve_text_parked_list_deinitialize(
    loom_serve_text_parked_list_t* list, loom_serve_text_telemetry_t* telemetry,
    bool persist);

loom_serve_text_parked_t* loom_serve_text_parked_find(
    loom_serve_text_parked_list_t* list, iree_string_view_t name);

// Describes the conversation of a suspended endpoint in its snapshot's tag, so
// that a later process can recover it: its name, transcript and frontier. A
// conversation without a name or with media is not described and is not
// recovered. Requires a snapshot no store tracks yet.
iree_status_t loom_serve_text_parked_describe(
    const loom_serve_text_session_lifetime_t* lifetime,
    const loom_serve_text_checkpoint_entry_t* endpoint,
    iree_allocator_t host_allocator);

// Appends the conversations a previous process parked to disk under this
// model's spill prefix, oldest first, releasing snapshots whose tag describes
// none. The newest of two for one name wins. Without |adopt| every snapshot is
// released and its file removed: a ring shard recovers its own files alone,
// and its peers may have persisted a different set.
iree_status_t loom_serve_text_parked_recover(
    loom_serve_text_parked_list_t* list, loom_serve_text_model_t* model,
    bool adopt);

// Ends a parked conversation whose K/V is gone.
void loom_serve_text_parked_discard(loom_serve_text_parked_list_t* list,
                                    loom_serve_text_parked_t* parked,
                                    loom_serve_text_telemetry_t* telemetry);

// Moves a suspended cache entry that alone owns its endpoint into the list,
// releasing its cache and endpoint records. Returns false, changing nothing,
// for an entry another owner shares.
iree_status_t loom_serve_text_parked_take(
    loom_serve_text_parked_list_t* list, loom_serve_text_session_cache_t* cache,
    loom_serve_text_session_cache_entry_t* entry, bool* out_taken);

// Moves a parked conversation back into the session cache under a fresh
// endpoint record. *out_entry is NULL, and nothing changes, while the cache or
// the endpoint records are full.
iree_status_t loom_serve_text_parked_restore(
    loom_serve_text_parked_list_t* list, loom_serve_text_parked_t* parked,
    loom_serve_text_session_cache_t* cache, loom_serve_text_model_t* model,
    loom_serve_text_session_cache_entry_t** out_entry);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_PARKED_H_
