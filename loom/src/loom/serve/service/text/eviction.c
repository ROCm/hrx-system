// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/eviction.h"

#include <string.h>

iree_status_t loom_serve_text_eviction_initialize(
    const loom_runtime_spill_policy_options_t* policy,
    const loom_runtime_spill_estimates_t* estimates, iree_host_size_t capacity,
    iree_allocator_t host_allocator, loom_serve_text_eviction_t* out_eviction) {
  *out_eviction = (loom_serve_text_eviction_t){
      .host_allocator = host_allocator,
      .policy = policy ? *policy : loom_runtime_spill_policy_default_options(),
      .estimates =
          estimates ? *estimates : loom_runtime_spill_default_estimates(),
  };
  if (!capacity) {
    return iree_ok_status();
  }
  iree_status_t status = iree_allocator_malloc_array(
      host_allocator, capacity, sizeof(*out_eviction->entries),
      (void**)&out_eviction->entries);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, capacity,
                                         sizeof(*out_eviction->victims),
                                         (void**)&out_eviction->victims);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, capacity,
                                         sizeof(*out_eviction->order),
                                         (void**)&out_eviction->order);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, capacity,
                                         sizeof(*out_eviction->parking),
                                         (void**)&out_eviction->parking);
  }
  if (iree_status_is_ok(status)) {
    out_eviction->capacity = capacity;
  }
  return status;
}

void loom_serve_text_eviction_deinitialize(
    loom_serve_text_eviction_t* eviction) {
  iree_allocator_free(eviction->host_allocator, eviction->entries);
  iree_allocator_free(eviction->host_allocator, eviction->victims);
  iree_allocator_free(eviction->host_allocator, eviction->order);
  iree_allocator_free(eviction->host_allocator, eviction->parking);
  memset(eviction, 0, sizeof(*eviction));
}

static uint64_t loom_serve_text_eviction_bytes(
    const loom_serve_text_pool_usage_t* pool, iree_host_size_t positions) {
  return (uint64_t)iree_host_size_ceil_div(positions, pool->block_size) *
         pool->page_bytes;
}

loom_serve_text_eviction_demand_t loom_serve_text_eviction_demand(
    const loom_serve_text_pool_usage_t* pool,
    loom_serve_text_reserve_mode_t mode, iree_host_size_t extent,
    iree_host_size_t row_owned, iree_host_size_t row_reclaimable) {
  if (!pool->block_size) {
    return (loom_serve_text_eviction_demand_t){0};
  }
  const bool continues = mode == LOOM_SERVE_TEXT_RESERVE_CONTINUE;
  const iree_host_size_t need = !continues           ? extent
                                : extent > row_owned ? extent - row_owned
                                                     : 0;
  const iree_host_size_t available =
      continues ? pool->available : pool->available + row_reclaimable;
  return (loom_serve_text_eviction_demand_t){
      .need_bytes = loom_serve_text_eviction_bytes(pool, need),
      .free_bytes = loom_serve_text_eviction_bytes(pool, available),
      .capacity_bytes = loom_serve_text_eviction_bytes(pool, pool->capacity),
  };
}

loom_runtime_spill_room_t loom_serve_text_eviction_select(
    loom_serve_text_eviction_t* eviction, iree_host_size_t count,
    const loom_serve_text_eviction_demand_t* demand, iree_time_t now,
    iree_host_size_t* out_victim_count) {
  loom_runtime_spill_room_result_t result;
  loom_runtime_spill_select_device_victims(
      &eviction->policy, eviction->entries, count, demand->need_bytes,
      demand->free_bytes, demand->capacity_bytes, now, eviction->victims,
      eviction->order, &result);
  *out_victim_count =
      result.room == LOOM_RUNTIME_SPILL_ROOM_EVICT ? result.victim_count : 0;
  return result.room;
}

iree_host_size_t loom_serve_text_eviction_collect(
    loom_serve_text_eviction_t* eviction,
    const loom_serve_text_session_cache_t* cache,
    const loom_serve_text_pool_usage_t* pool,
    const loom_serve_text_session_cache_entry_t* protected_entry) {
  iree_host_size_t count = 0;
  for (iree_host_size_t i = 0; i < cache->entry_extent; ++i) {
    const loom_serve_text_session_cache_entry_t* entry = &cache->entries[i];
    const loom_serve_text_checkpoint_t* checkpoint = entry->endpoint.state;
    if (!checkpoint || !entry->lifetime.id ||
        loom_serve_text_checkpoint_suspended_bytes(checkpoint)) {
      continue;
    }
    const uint64_t bytes = loom_serve_text_eviction_bytes(
        pool, loom_serve_text_checkpoint_pool_reclaimable(checkpoint));
    if (!bytes) {
      continue;
    }
    eviction->entries[count++] = (loom_runtime_spill_entry_t){
        .id = i,
        .bytes = bytes,
        .tokens = entry->endpoint.position,
        .tier = LOOM_RUNTIME_SPILL_TIER_DEVICE_IDLE,
        .last_active_ns = entry->lifetime.last_active_time,
        .last_admitted_ns = entry->lifetime.admitted_time,
        .pinned = entry == protected_entry || entry->endpoint.pending ||
                  loom_serve_text_checkpoint_references(checkpoint) > 1,
    };
  }
  return count;
}

iree_status_t loom_serve_text_eviction_park(
    loom_serve_text_eviction_t* eviction, loom_serve_text_model_t* model,
    loom_serve_text_session_cache_t* cache,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    const loom_serve_text_row_t* row, loom_serve_text_reserve_mode_t mode,
    iree_host_size_t extent, loom_runtime_execution_frontier_t* out_frontier,
    bool* out_parked) {
  *out_parked = false;
  if (!eviction->capacity) {
    return iree_ok_status();
  }
  const loom_serve_text_pool_usage_t pool =
      loom_serve_text_model_pool_usage(model);
  const loom_serve_text_eviction_demand_t demand =
      loom_serve_text_eviction_demand(
          &pool, mode, extent, loom_serve_text_row_pool_usage(row),
          loom_serve_text_row_pool_reclaimable(row));
  const iree_host_size_t count =
      loom_serve_text_eviction_collect(eviction, cache, &pool, protected_entry);
  iree_host_size_t victim_count = 0;
  if (loom_serve_text_eviction_select(eviction, count, &demand, iree_time_now(),
                                      &victim_count) !=
      LOOM_RUNTIME_SPILL_ROOM_EVICT) {
    return iree_ok_status();
  }
  for (iree_host_size_t i = 0; i < victim_count; ++i) {
    loom_serve_text_session_cache_entry_t* entry =
        &cache->entries[eviction->entries[eviction->victims[i]].id];
    IREE_RETURN_IF_ERROR(loom_serve_text_checkpoint_submit_suspend(
        entry->endpoint.state, true, out_frontier));
    ++entry->endpoint.pending;
    eviction->parking[eviction->parking_count++] = entry;
  }
  *out_parked = true;
  return iree_ok_status();
}

void loom_serve_text_eviction_complete_park(
    loom_serve_text_eviction_t* eviction) {
  for (iree_host_size_t i = 0; i < eviction->parking_count; ++i) {
    loom_serve_text_session_cache_entry_t* entry = eviction->parking[i];
    --entry->endpoint.pending;
    loom_serve_text_checkpoint_complete_suspend(entry->endpoint.state);
  }
  eviction->parking_count = 0;
}

bool loom_serve_text_eviction_recomputes(
    const loom_serve_text_eviction_t* eviction, uint64_t bytes, uint64_t tokens,
    loom_runtime_spill_tier_t tier) {
  const loom_runtime_spill_entry_t entry = {
      .bytes = bytes, .tokens = tokens, .tier = tier};
  return loom_runtime_spill_decide_return(&eviction->estimates, &entry)
             .action == LOOM_RUNTIME_SPILL_RETURN_DROP_AND_RECOMPUTE;
}

static loom_runtime_spill_tier_t loom_serve_text_eviction_tier(
    const loom_serve_text_checkpoint_t* checkpoint) {
  return loom_serve_text_checkpoint_is_spilled(checkpoint)
             ? LOOM_RUNTIME_SPILL_TIER_DISK
             : LOOM_RUNTIME_SPILL_TIER_RAM;
}

bool loom_serve_text_eviction_recomputes_entry(
    const loom_serve_text_eviction_t* eviction,
    const loom_serve_text_session_cache_entry_t* entry) {
  const loom_serve_text_checkpoint_t* checkpoint = entry->endpoint.state;
  const uint64_t bytes = loom_serve_text_checkpoint_suspended_bytes(checkpoint);
  return eviction->capacity && bytes &&
         loom_serve_text_eviction_recomputes(
             eviction, bytes, entry->endpoint.position,
             loom_serve_text_eviction_tier(checkpoint));
}

void loom_serve_text_eviction_wake_begin(
    loom_serve_text_eviction_t* eviction,
    const loom_serve_text_checkpoint_t* source, iree_time_t now) {
  eviction->wake.bytes =
      source ? loom_serve_text_checkpoint_suspended_bytes(source) : 0;
  if (eviction->wake.bytes) {
    eviction->wake.start_time = now;
    eviction->wake.tier = loom_serve_text_eviction_tier(source);
  }
}

void loom_serve_text_eviction_wake_end(loom_serve_text_eviction_t* eviction,
                                       iree_time_t now) {
  if (!eviction->wake.bytes) {
    return;
  }
  loom_runtime_spill_estimates_observe_restore(
      &eviction->policy, &eviction->estimates, eviction->wake.tier,
      eviction->wake.bytes, (double)(now - eviction->wake.start_time) / 1e9);
  eviction->wake.bytes = 0;
}

void loom_serve_text_eviction_observe_prefill(
    loom_serve_text_eviction_t* eviction, uint64_t tokens,
    iree_duration_t duration) {
  loom_runtime_spill_estimates_observe_prefill(
      &eviction->policy, &eviction->estimates, tokens, (double)duration / 1e9);
}
