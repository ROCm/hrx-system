// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_EVICTION_H_
#define LOOM_SERVE_SERVICE_TEXT_EVICTION_H_

#include "loom/runtime/storage/spill_policy.h"
#include "loom/serve/service/text/session_cache.h"
#include "loom/serve/service/text/shard.h"

#ifdef __cplusplus
extern "C" {
#endif

// Size-aware parking of detached idle histories under admission pressure, and
// the choice between waking a parked history and recomputing it. The decisions
// come from the pure spill policy; this owner supplies its inputs from the
// detached cache and applies its answers through checkpoint suspension, so a
// parked history lands in the model's RAM-then-disk snapshot store. Only the
// serialized service owner calls in. On a tensor-parallel ring a proposal is
// only an offer: the ring keeps the first one made for a step and every shard
// parks what it names.
typedef struct loom_serve_text_eviction_t {
  // Allocator owning the scratch below.
  iree_allocator_t host_allocator;
  loom_runtime_spill_policy_options_t policy;
  // Throughput estimates, refined by every observation.
  loom_runtime_spill_estimates_t estimates;
  // Detached histories the scratch can describe; zero leaves eviction off.
  iree_host_size_t capacity;
  // One entry per detached history a park could release, filled by collect.
  loom_runtime_spill_entry_t* entries;
  // Selection results indexing entries, in eviction order.
  size_t* victims;
  size_t* order;
  // Detached histories whose suspension is in flight, protected until it is
  // consumed.
  loom_serve_text_session_cache_entry_t** parking;
  iree_host_size_t parking_count;
  // The wake being measured: bytes read back and the tier they came from. Zero
  // bytes means no wake is outstanding.
  struct {
    iree_time_t start_time;
    uint64_t bytes;
    loom_runtime_spill_tier_t tier;
  } wake;
} loom_serve_text_eviction_t;

// Room one admission needs in the logical pool, in device bytes.
typedef struct loom_serve_text_eviction_demand_t {
  uint64_t need_bytes;
  uint64_t free_bytes;
  uint64_t capacity_bytes;
} loom_serve_text_eviction_demand_t;

// Allocates scratch for up to capacity detached histories. Null options select
// the policy defaults. Zero capacity leaves eviction off and allocates nothing.
iree_status_t loom_serve_text_eviction_initialize(
    const loom_runtime_spill_policy_options_t* policy,
    const loom_runtime_spill_estimates_t* estimates, iree_host_size_t capacity,
    iree_allocator_t host_allocator, loom_serve_text_eviction_t* out_eviction);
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

// Chooses entries[0, count) to park so the demand fits. The returned room is
// AVAILABLE when nothing is needed, INSUFFICIENT or EXCEEDS_CAPACITY when
// parking cannot help, and EVICT otherwise; only EVICT sets victim_count, whose
// leading victims entries are to park, and no input changes in any case.
loom_runtime_spill_room_t loom_serve_text_eviction_select(
    loom_serve_text_eviction_t* eviction, iree_host_size_t count,
    const loom_serve_text_eviction_demand_t* demand, iree_time_t now,
    iree_host_size_t* out_victim_count);

// Describes every device-resident detached history whose suspension would
// release pages; parked histories release none and are omitted. A history
// sharing native state with another owner, borrowed by a queued continuation or
// equal to protected_entry is described as pinned and never chosen. Returns the
// number of entries written. Identity is the record's index in the cache.
iree_host_size_t loom_serve_text_eviction_collect(
    loom_serve_text_eviction_t* eviction,
    const loom_serve_text_session_cache_t* cache,
    const loom_serve_text_pool_usage_t* pool,
    const loom_serve_text_session_cache_entry_t* protected_entry);

// Names the idle histories this shard would park for one admission, at most
// LOOM_SERVE_TEXT_SHARD_DECISION_NAMES of them. A zero value parks nothing.
void loom_serve_text_eviction_propose(
    loom_serve_text_eviction_t* eviction, loom_serve_text_model_t* model,
    const loom_serve_text_session_cache_t* cache,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    const loom_serve_text_row_t* row, loom_serve_text_reserve_mode_t mode,
    iree_host_size_t extent, loom_serve_text_shard_decision_t* out_proposal);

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

// Consumes the readiness of submitted suspensions and releases their device
// pages. Returns the snapshot bytes parked and their count. The caller trims
// afterwards.
uint64_t loom_serve_text_eviction_complete_park(
    loom_serve_text_eviction_t* eviction, iree_host_size_t* out_count);

// Whether recomputing a returning request's history is strictly cheaper than
// waking its parked snapshot. A device-resident history always wakes.
bool loom_serve_text_eviction_recomputes(
    const loom_serve_text_eviction_t* eviction, uint64_t bytes, uint64_t tokens,
    loom_runtime_spill_tier_t tier);

// The same decision for a detached history, from its snapshot and frontier.
bool loom_serve_text_eviction_recomputes_entry(
    const loom_serve_text_eviction_t* eviction,
    const loom_serve_text_session_cache_entry_t* entry);

// Starts timing the wake of source, if it is parked, immediately before its
// restore is submitted. A resident or absent source leaves nothing to measure.
void loom_serve_text_eviction_wake_begin(
    loom_serve_text_eviction_t* eviction,
    const loom_serve_text_checkpoint_t* source, iree_time_t now);

// Folds the outstanding wake into the bandwidth estimate of its tier and
// returns its bytes, zero when none was outstanding.
uint64_t loom_serve_text_eviction_wake_end(loom_serve_text_eviction_t* eviction,
                                           iree_time_t now);

// Folds one completed request's appended tokens and the time from admission to
// its first output into the prefill estimate. That is the rate recomputation
// would see, queueing among other rows included.
void loom_serve_text_eviction_observe_prefill(
    loom_serve_text_eviction_t* eviction, uint64_t tokens,
    iree_duration_t duration);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_EVICTION_H_
