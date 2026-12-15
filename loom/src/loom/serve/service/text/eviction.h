// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_EVICTION_H_
#define LOOM_SERVE_SERVICE_TEXT_EVICTION_H_

#include "loom/runtime/storage/spill_policy.h"
#include "loom/serve/service/text/parked.h"
#include "loom/serve/service/text/prefix_cache.h"
#include "loom/serve/service/text/session_cache.h"
#include "loom/serve/service/text/shard.h"

#ifdef __cplusplus
extern "C" {
#endif

// Parking of detached idle histories and prefix frontiers under admission
// pressure, oldest idle first. The choice comes from the pure spill policy;
// this owner supplies its inputs from both caches and applies the answer
// through checkpoint suspension, so a parked history lands in the model's
// RAM-then-disk snapshot store. A parked history is always woken when its
// conversation returns. Only the serialized service owner calls in. On a
// tensor-parallel ring a proposal is only an offer: the ring keeps the first
// one made for a step and every shard parks what it names.
typedef struct loom_serve_text_eviction_t {
  // Allocator owning the scratch below.
  iree_allocator_t host_allocator;
  // Detached histories and prefix records the scratch can describe; zero
  // leaves eviction off.
  iree_host_size_t capacity;
  // Borrowed prefix records parked alongside detached histories, or NULL.
  loom_serve_text_prefix_cache_t* prefixes;
  // Borrowed slot holding the prefix record admission has selected, or NULL.
  loom_serve_text_prefix_entry_t* const* protected_prefix;
  // One entry per detached history a park could release, filled by collect.
  loom_runtime_spill_entry_t* entries;
  // Selection results indexing entries, in eviction order.
  size_t* victims;
  // Detached histories whose suspension is in flight, protected until it is
  // consumed.
  loom_serve_text_session_cache_entry_t** parking;
  iree_host_size_t parking_count;
  // Prefix records whose suspension is in flight, protected the same way.
  loom_serve_text_prefix_entry_t** parking_prefixes;
  iree_host_size_t parking_prefix_count;
  // Snapshot bytes of the wake being admitted, or zero.
  uint64_t waking_bytes;
} loom_serve_text_eviction_t;

// Room one admission needs in the logical pool, in device bytes.
typedef struct loom_serve_text_eviction_demand_t {
  uint64_t need_bytes;
  uint64_t free_bytes;
  uint64_t capacity_bytes;
} loom_serve_text_eviction_demand_t;

// Allocates scratch for up to capacity detached histories and prefix records.
// Zero capacity leaves eviction off and allocates nothing.
iree_status_t loom_serve_text_eviction_initialize(
    iree_host_size_t capacity, iree_allocator_t host_allocator,
    loom_serve_text_eviction_t* out_eviction);

// Makes the records of prefixes candidates from now on, except the one
// *protected_prefix names. Both are borrowed for the life of eviction.
void loom_serve_text_eviction_include_prefixes(
    loom_serve_text_eviction_t* eviction,
    loom_serve_text_prefix_cache_t* prefixes,
    loom_serve_text_prefix_entry_t* const* protected_prefix);
void loom_serve_text_eviction_deinitialize(
    loom_serve_text_eviction_t* eviction);

// Estimates the room a request needs and the room already free. A continuation
// reuses the pages its row holds; any other start replaces that row's history,
// returning its sole-owner pages to the pool. The estimate bounds parking only;
// the reservation itself stays the authority on whether the request fits.
// Dense storage has no pages and needs nothing.
loom_serve_text_eviction_demand_t loom_serve_text_eviction_demand(
    const loom_serve_text_pool_usage_t* pool,
    loom_serve_text_reserve_mode_t mode, iree_host_size_t extent,
    iree_host_size_t row_owned, iree_host_size_t row_reclaimable);

// Chooses entries[0, count) to park so the demand fits, oldest idle first. The
// returned room is AVAILABLE when nothing is needed, EXCEEDS_CAPACITY when
// parking cannot help, INSUFFICIENT when parking every unpinned entry still
// falls short, and EVICT otherwise. EVICT sets victim_count to the leading
// victims that cover the deficit and INSUFFICIENT to every unpinned entry,
// since room parked now combines with room retained or freed later. No input
// changes in any case.
loom_runtime_spill_room_t loom_serve_text_eviction_select(
    loom_serve_text_eviction_t* eviction, iree_host_size_t count,
    const loom_serve_text_eviction_demand_t* demand,
    iree_host_size_t* out_victim_count);

// Describes every device-resident detached history whose suspension would
// release pages; parked histories release none and are omitted. A history
// sharing native state with another owner, borrowed by a queued continuation or
// equal to protected_entry is described as pinned and never chosen. Parkable
// prefix records follow. Returns the number of entries written. Identity is the
// record's index in its cache, with LOOM_SERVE_TEXT_EVICTION_PREFIX set for a
// prefix record.
iree_host_size_t loom_serve_text_eviction_collect(
    loom_serve_text_eviction_t* eviction,
    const loom_serve_text_session_cache_t* cache,
    const loom_serve_text_pool_usage_t* pool,
    const loom_serve_text_session_cache_entry_t* protected_entry);

// Names the idle histories this shard would park for an admission that was
// just denied, at most LOOM_SERVE_TEXT_SHARD_DECISION_NAMES of them. A denial
// the estimate cannot explain still parks the oldest. A zero value parks
// nothing.
void loom_serve_text_eviction_propose(
    loom_serve_text_eviction_t* eviction, loom_serve_text_model_t* model,
    const loom_serve_text_session_cache_t* cache,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    const loom_serve_text_row_t* row, loom_serve_text_reserve_mode_t mode,
    iree_host_size_t extent, loom_serve_text_shard_decision_t* out_proposal);

// Names of prefix records start with this byte, which no session name holds.
#define LOOM_SERVE_TEXT_EVICTION_PREFIX_NAME '\x01'
// A ring decision whose only name starts with this byte moves the idle history
// it names from its execution row into the detached cache.
#define LOOM_SERVE_TEXT_EVICTION_RETAIN_NAME '\x02'
// A ring decision whose only name starts with this byte drops the detached
// history it names.
#define LOOM_SERVE_TEXT_EVICTION_RELEASE_NAME '\x03'
#define LOOM_SERVE_TEXT_EVICTION_PREFIX (UINT64_C(1) << 63)

// Names of running requests a ring suspends start with this byte, followed by
// the request's ring sequence in 16 hexadecimal digits. Parking ignores them.
#define LOOM_SERVE_TEXT_EVICTION_ROW_NAME '\x04'

// Appends the name of running request |sequence| to proposal, which has room
// for it.
void loom_serve_text_eviction_name_row(
    loom_serve_text_shard_sequence_t sequence,
    loom_serve_text_shard_decision_t* proposal);

// The running request |name| names, or zero when it names none.
loom_serve_text_shard_sequence_t loom_serve_text_eviction_named_row(
    const char* name);

// Appends entry's name to proposal, which has room for it.
void loom_serve_text_eviction_name(
    const loom_serve_text_session_cache_entry_t* entry,
    loom_serve_text_shard_decision_t* proposal);

// Names the oldest idle history still in device memory, other than
// protected_entry. A zero value names nothing.
void loom_serve_text_eviction_propose_oldest(
    const loom_serve_text_session_cache_t* cache,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    loom_serve_text_shard_decision_t* out_proposal);

// Submits the suspension of the named histories that are resident and idle
// here, except protected_entry; on a ring the names are the ring's decision,
// not this shard's proposal.
// out_parked is false when nothing was submitted, and then no state changed.
// Otherwise out_frontier covers the transfers; the caller awaits it and then
// calls complete_park. The owner excludes model mutation until then.
iree_status_t loom_serve_text_eviction_park(
    loom_serve_text_eviction_t* eviction,
    loom_serve_text_session_cache_t* cache,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    const loom_serve_text_shard_decision_t* decision,
    loom_runtime_execution_frontier_t* out_frontier, bool* out_parked);

// Where a named history stands on this shard against a ring's decision to
// park it.
typedef enum loom_serve_text_eviction_standing_e {
  // Missing, or held by something parking would take it from: the selected
  // request, a borrower, an in-flight transfer or a second owner of its state.
  LOOM_SERVE_TEXT_EVICTION_UNPARKABLE = 0,
  // Resident, idle and owned by its cache record alone, so parking it always
  // ends in parked.
  LOOM_SERVE_TEXT_EVICTION_PARKABLE,
  // Its K/V is already out of device memory here.
  LOOM_SERVE_TEXT_EVICTION_PARKED,
} loom_serve_text_eviction_standing_t;

loom_serve_text_eviction_standing_t loom_serve_text_eviction_classify(
    loom_serve_text_session_cache_t* cache,
    loom_serve_text_parked_list_t* parked,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    const char* name);

// The failure of a shard that can never follow its ring's decision on name.
iree_status_t loom_serve_text_eviction_unfollowable(const char* name);

// Whether this shard can park every name of decision now.
bool loom_serve_text_eviction_followable(
    loom_serve_text_eviction_t* eviction,
    loom_serve_text_session_cache_t* cache,
    loom_serve_text_parked_list_t* parked,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    const loom_serve_text_shard_decision_t* decision);

// Host bytes parking decision here would capture.
uint64_t loom_serve_text_eviction_decision_bytes(
    loom_serve_text_eviction_t* eviction,
    loom_serve_text_session_cache_t* cache,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    const loom_serve_text_shard_decision_t* decision);

// Applies a ring's decision: submits the suspension of every named history
// that is parkable here, as park does. A name that is unparkable here fails
// with INTERNAL and submits nothing, since its peers park it regardless.
iree_status_t loom_serve_text_eviction_apply(
    loom_serve_text_eviction_t* eviction,
    loom_serve_text_session_cache_t* cache,
    loom_serve_text_parked_list_t* parked,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    const loom_serve_text_shard_decision_t* decision,
    loom_runtime_execution_frontier_t* out_frontier, bool* out_parked);

// Consumes the readiness of submitted suspensions, releases their device pages
// and moves each history that alone owns its endpoint into parked, freeing its
// cache and endpoint records; each prefix record moves into its cache's parked
// frontiers. Reports the snapshot bytes parked and their count. The caller
// trims afterwards.
iree_status_t loom_serve_text_eviction_complete_park(
    loom_serve_text_eviction_t* eviction, loom_serve_text_parked_list_t* parked,
    loom_serve_text_session_cache_t* cache, uint64_t* out_bytes,
    iree_host_size_t* out_count);

// Notes the wake of source, if it is parked, immediately before its restore is
// submitted.
void loom_serve_text_eviction_wake_begin(
    loom_serve_text_eviction_t* eviction,
    const loom_serve_text_checkpoint_t* source);

// Returns the bytes of the noted wake once its request is admitted, zero when
// none was outstanding.
uint64_t loom_serve_text_eviction_wake_end(
    loom_serve_text_eviction_t* eviction);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_EVICTION_H_
