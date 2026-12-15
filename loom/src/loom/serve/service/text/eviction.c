// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/eviction.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

iree_status_t loom_serve_text_eviction_initialize(
    iree_host_size_t capacity, iree_allocator_t host_allocator,
    loom_serve_text_eviction_t* out_eviction) {
  *out_eviction = (loom_serve_text_eviction_t){
      .host_allocator = host_allocator,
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
                                         sizeof(*out_eviction->parking),
                                         (void**)&out_eviction->parking);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(
        host_allocator, capacity, sizeof(*out_eviction->parking_prefixes),
        (void**)&out_eviction->parking_prefixes);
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
  iree_allocator_free(eviction->host_allocator, eviction->parking);
  iree_allocator_free(eviction->host_allocator, eviction->parking_prefixes);
  memset(eviction, 0, sizeof(*eviction));
}

void loom_serve_text_eviction_include_prefixes(
    loom_serve_text_eviction_t* eviction,
    loom_serve_text_prefix_cache_t* prefixes,
    loom_serve_text_prefix_entry_t* const* protected_prefix) {
  eviction->prefixes = prefixes;
  eviction->protected_prefix = protected_prefix;
}

static const loom_serve_text_prefix_entry_t*
loom_serve_text_eviction_protected_prefix(
    const loom_serve_text_eviction_t* eviction) {
  return eviction->protected_prefix ? *eviction->protected_prefix : NULL;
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
    const loom_serve_text_eviction_demand_t* demand,
    iree_host_size_t* out_victim_count) {
  loom_runtime_spill_room_result_t result;
  loom_runtime_spill_select_device_victims(
      eviction->entries, count, demand->need_bytes, demand->free_bytes,
      demand->capacity_bytes, eviction->victims, &result);
  *out_victim_count =
      result.room == LOOM_RUNTIME_SPILL_ROOM_EVICT ? result.victim_count : 0;
  if (result.room == LOOM_RUNTIME_SPILL_ROOM_INSUFFICIENT) {
    uint64_t available = 0;
    for (iree_host_size_t i = 0; i < count; ++i) {
      available += eviction->entries[i].pinned ? 0 : eviction->entries[i].bytes;
    }
    loom_runtime_spill_room_result_t partial;
    loom_runtime_spill_select_device_victims(eviction->entries, count,
                                             available, 0, available,
                                             eviction->victims, &partial);
    *out_victim_count = partial.room == LOOM_RUNTIME_SPILL_ROOM_EVICT
                            ? partial.victim_count
                            : 0;
  }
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
        .tier = LOOM_RUNTIME_SPILL_TIER_DEVICE_IDLE,
        .last_active_ns = entry->lifetime.last_active_time,
        .pinned = entry == protected_entry || entry->endpoint.pending ||
                  loom_serve_text_checkpoint_references(checkpoint) > 1,
    };
  }
  const loom_serve_text_prefix_cache_t* prefixes = eviction->prefixes;
  for (iree_host_size_t i = 0;
       prefixes && i < prefixes->capacity && count < eviction->capacity; ++i) {
    const loom_serve_text_prefix_entry_t* entry = &prefixes->entries[i];
    if (!loom_serve_text_prefix_cache_is_parkable(
            prefixes, entry,
            loom_serve_text_eviction_protected_prefix(eviction))) {
      continue;
    }
    const uint64_t bytes = loom_serve_text_eviction_bytes(
        pool, loom_serve_text_checkpoint_pool_reclaimable(entry->state));
    if (!bytes) {
      continue;
    }
    eviction->entries[count++] = (loom_runtime_spill_entry_t){
        .id = LOOM_SERVE_TEXT_EVICTION_PREFIX | i,
        .bytes = bytes,
        .tier = LOOM_RUNTIME_SPILL_TIER_DEVICE_IDLE,
        .last_active_ns = entry->last_active_time,
    };
  }
  return count;
}

static void loom_serve_text_eviction_name_prefix(
    const loom_serve_text_prefix_entry_t* entry,
    loom_serve_text_shard_decision_t* proposal) {
  snprintf(proposal->names[proposal->value++], sizeof(proposal->names[0]),
           "%c%" PRIu64 ".%016" PRIx64, LOOM_SERVE_TEXT_EVICTION_PREFIX_NAME,
           (uint64_t)entry->count,
           loom_serve_text_prefix_cache_identity(entry->tokens, entry->count));
}

static bool loom_serve_text_eviction_parse_prefix(const char* name,
                                                  iree_host_size_t* out_count,
                                                  uint64_t* out_identity) {
  if (name[0] != LOOM_SERVE_TEXT_EVICTION_PREFIX_NAME) {
    return false;
  }
  char* end = NULL;
  *out_count = (iree_host_size_t)strtoull(name + 1, &end, 10);
  if (!end || *end != '.') {
    return false;
  }
  *out_identity = strtoull(end + 1, NULL, 16);
  return true;
}

static loom_serve_text_prefix_entry_t* loom_serve_text_eviction_named_prefix(
    loom_serve_text_eviction_t* eviction, const char* name) {
  iree_host_size_t count = 0;
  uint64_t identity = 0;
  if (!eviction->prefixes ||
      !loom_serve_text_eviction_parse_prefix(name, &count, &identity)) {
    return NULL;
  }
  return loom_serve_text_prefix_cache_find_identity(eviction->prefixes, count,
                                                    identity);
}

// Where a named prefix frontier stands on this shard, as classify reports for
// a history.
static loom_serve_text_eviction_standing_t
loom_serve_text_eviction_prefix_standing(loom_serve_text_eviction_t* eviction,
                                         const char* name) {
  iree_host_size_t count = 0;
  uint64_t identity = 0;
  if (!eviction->prefixes ||
      !loom_serve_text_eviction_parse_prefix(name, &count, &identity)) {
    return LOOM_SERVE_TEXT_EVICTION_UNPARKABLE;
  }
  const loom_serve_text_prefix_entry_t* entry =
      loom_serve_text_prefix_cache_find_identity(eviction->prefixes, count,
                                                 identity);
  if (!entry) {
    return loom_serve_text_prefix_cache_holds_parked(eviction->prefixes, count,
                                                     identity)
               ? LOOM_SERVE_TEXT_EVICTION_PARKED
               : LOOM_SERVE_TEXT_EVICTION_UNPARKABLE;
  }
  if (loom_serve_text_checkpoint_suspended_bytes(entry->state)) {
    return LOOM_SERVE_TEXT_EVICTION_PARKED;
  }
  return loom_serve_text_prefix_cache_is_parkable(
             eviction->prefixes, entry,
             loom_serve_text_eviction_protected_prefix(eviction))
             ? LOOM_SERVE_TEXT_EVICTION_PARKABLE
             : LOOM_SERVE_TEXT_EVICTION_UNPARKABLE;
}

void loom_serve_text_eviction_name_row(
    loom_serve_text_shard_sequence_t sequence,
    loom_serve_text_shard_decision_t* proposal) {
  snprintf(proposal->names[proposal->value++], sizeof(proposal->names[0]),
           "%c%016" PRIx64, LOOM_SERVE_TEXT_EVICTION_ROW_NAME, sequence);
}

loom_serve_text_shard_sequence_t loom_serve_text_eviction_named_row(
    const char* name) {
  if (name[0] != LOOM_SERVE_TEXT_EVICTION_ROW_NAME || strlen(name) != 17) {
    return 0;
  }
  return strtoull(name + 1, NULL, 16);
}

void loom_serve_text_eviction_name(
    const loom_serve_text_session_cache_entry_t* entry,
    loom_serve_text_shard_decision_t* proposal) {
  char* name = proposal->names[proposal->value++];
  iree_string_view_t view = iree_make_cstring_view(entry->lifetime.name);
  view.size = iree_min(view.size, sizeof(proposal->names[0]) - 1);
  memcpy(name, view.data, view.size);
  name[view.size] = 0;
}

void loom_serve_text_eviction_propose_oldest(
    const loom_serve_text_session_cache_t* cache,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    loom_serve_text_shard_decision_t* out_proposal) {
  out_proposal->value = 0;
  const loom_serve_text_session_cache_entry_t* oldest =
      loom_serve_text_session_cache_oldest_idle(
          (loom_serve_text_session_cache_t*)cache, protected_entry);
  if (oldest) {
    loom_serve_text_eviction_name(oldest, out_proposal);
  }
}

void loom_serve_text_eviction_propose(
    loom_serve_text_eviction_t* eviction, loom_serve_text_model_t* model,
    const loom_serve_text_session_cache_t* cache,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    const loom_serve_text_row_t* row, loom_serve_text_reserve_mode_t mode,
    iree_host_size_t extent, loom_serve_text_shard_decision_t* out_proposal) {
  out_proposal->value = 0;
  if (!eviction->capacity) {
    return;
  }
  const loom_serve_text_pool_usage_t pool =
      loom_serve_text_model_pool_usage(model);
  loom_serve_text_eviction_demand_t demand = loom_serve_text_eviction_demand(
      &pool, mode, extent, loom_serve_text_row_pool_usage(row),
      loom_serve_text_row_pool_reclaimable(row));
  if (demand.free_bytes >= demand.need_bytes && pool.page_bytes) {
    demand.need_bytes = iree_max(demand.need_bytes, pool.page_bytes);
    demand.free_bytes = demand.need_bytes - 1;
  }
  const iree_host_size_t count =
      loom_serve_text_eviction_collect(eviction, cache, &pool, protected_entry);
  iree_host_size_t victim_count = 0;
  loom_serve_text_eviction_select(eviction, count, &demand, &victim_count);
  victim_count = iree_min(
      victim_count, (iree_host_size_t)IREE_ARRAYSIZE(out_proposal->names));
  for (iree_host_size_t i = 0; i < victim_count; ++i) {
    const uint64_t id = eviction->entries[eviction->victims[i]].id;
    if (id & LOOM_SERVE_TEXT_EVICTION_PREFIX) {
      loom_serve_text_eviction_name_prefix(
          &eviction->prefixes->entries[id & ~LOOM_SERVE_TEXT_EVICTION_PREFIX],
          out_proposal);
    } else {
      loom_serve_text_eviction_name(&cache->entries[id], out_proposal);
    }
  }
}

static iree_status_t loom_serve_text_eviction_suspend(
    loom_serve_text_eviction_t* eviction,
    loom_serve_text_session_cache_entry_t* entry,
    loom_runtime_execution_frontier_t* out_frontier) {
  IREE_RETURN_IF_ERROR(loom_serve_text_checkpoint_submit_suspend(
      entry->endpoint.state, true, out_frontier));
  ++entry->endpoint.pending;
  eviction->parking[eviction->parking_count++] = entry;
  return iree_ok_status();
}

static iree_status_t loom_serve_text_eviction_suspend_prefix(
    loom_serve_text_eviction_t* eviction, loom_serve_text_prefix_entry_t* entry,
    loom_runtime_execution_frontier_t* out_frontier) {
  IREE_RETURN_IF_ERROR(loom_serve_text_checkpoint_submit_suspend(
      entry->state, true, out_frontier));
  ++entry->pending;
  eviction->parking_prefixes[eviction->parking_prefix_count++] = entry;
  return iree_ok_status();
}

uint64_t loom_serve_text_eviction_decision_bytes(
    loom_serve_text_eviction_t* eviction,
    loom_serve_text_session_cache_t* cache,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    const loom_serve_text_shard_decision_t* decision) {
  uint64_t bytes = 0;
  const uint32_t count =
      iree_min(decision->value, (uint32_t)IREE_ARRAYSIZE(decision->names));
  for (uint32_t i = 0; eviction->capacity && i < count; ++i) {
    const loom_serve_text_prefix_entry_t* prefix =
        loom_serve_text_eviction_named_prefix(eviction, decision->names[i]);
    if (prefix) {
      if (loom_serve_text_prefix_cache_is_parkable(
              eviction->prefixes, prefix,
              loom_serve_text_eviction_protected_prefix(eviction))) {
        bytes += loom_serve_text_checkpoint_snapshot_bytes(prefix->state);
      }
      continue;
    }
    const loom_serve_text_session_cache_entry_t* entry =
        loom_serve_text_session_cache_find(
            cache, iree_make_cstring_view(decision->names[i]));
    if (entry && entry != protected_entry && entry->endpoint.state &&
        !entry->endpoint.pending) {
      bytes += loom_serve_text_checkpoint_snapshot_bytes(entry->endpoint.state);
    }
  }
  return bytes;
}

iree_status_t loom_serve_text_eviction_park(
    loom_serve_text_eviction_t* eviction,
    loom_serve_text_session_cache_t* cache,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    const loom_serve_text_shard_decision_t* decision,
    loom_runtime_execution_frontier_t* out_frontier, bool* out_parked) {
  *out_parked = false;
  if (!eviction->capacity) {
    return iree_ok_status();
  }
  const uint32_t count =
      iree_min(decision->value, (uint32_t)IREE_ARRAYSIZE(decision->names));
  for (uint32_t i = 0; i < count; ++i) {
    loom_serve_text_prefix_entry_t* prefix =
        loom_serve_text_eviction_named_prefix(eviction, decision->names[i]);
    if (prefix) {
      if (!loom_serve_text_prefix_cache_is_parkable(
              eviction->prefixes, prefix,
              loom_serve_text_eviction_protected_prefix(eviction))) {
        continue;
      }
      IREE_RETURN_IF_ERROR(loom_serve_text_eviction_suspend_prefix(
          eviction, prefix, out_frontier));
      *out_parked = true;
      continue;
    }
    loom_serve_text_session_cache_entry_t* entry =
        loom_serve_text_session_cache_find(
            cache, iree_make_cstring_view(decision->names[i]));
    if (!entry || entry == protected_entry || !entry->endpoint.state ||
        entry->endpoint.pending ||
        loom_serve_text_checkpoint_suspended_bytes(entry->endpoint.state)) {
      continue;
    }
    IREE_RETURN_IF_ERROR(
        loom_serve_text_eviction_suspend(eviction, entry, out_frontier));
    *out_parked = true;
  }
  return iree_ok_status();
}

loom_serve_text_eviction_standing_t loom_serve_text_eviction_classify(
    loom_serve_text_session_cache_t* cache,
    loom_serve_text_parked_list_t* parked,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    const char* name) {
  // Running requests a decision names are suspended through the ring's table.
  if (loom_serve_text_eviction_named_row(name)) {
    return LOOM_SERVE_TEXT_EVICTION_PARKED;
  }
  const iree_string_view_t view = iree_make_cstring_view(name);
  const loom_serve_text_session_cache_entry_t* entry =
      loom_serve_text_session_cache_find(cache, view);
  if (!entry) {
    return loom_serve_text_parked_find(parked, view)
               ? LOOM_SERVE_TEXT_EVICTION_PARKED
               : LOOM_SERVE_TEXT_EVICTION_UNPARKABLE;
  }
  if (!entry->endpoint.state || !entry->lifetime.id) {
    return LOOM_SERVE_TEXT_EVICTION_UNPARKABLE;
  }
  if (loom_serve_text_checkpoint_suspended_bytes(entry->endpoint.state)) {
    return LOOM_SERVE_TEXT_EVICTION_PARKED;
  }
  return entry == protected_entry || entry->endpoint.pending ||
                 loom_serve_text_checkpoint_references(entry->endpoint.state) !=
                     1
             ? LOOM_SERVE_TEXT_EVICTION_UNPARKABLE
             : LOOM_SERVE_TEXT_EVICTION_PARKABLE;
}

iree_status_t loom_serve_text_eviction_unfollowable(const char* name) {
  return iree_make_status(
      IREE_STATUS_INTERNAL,
      "this shard cannot follow its ring's decision on '%s'; its cards no "
      "longer hold the same histories",
      name[0] > LOOM_SERVE_TEXT_EVICTION_RELEASE_NAME ? name : name + 1);
}

// A frontier is only a copy of state its prompt can rebuild, so a shard that
// is missing it or still borrowing it follows by keeping what it has.
static loom_serve_text_eviction_standing_t loom_serve_text_eviction_standing(
    loom_serve_text_eviction_t* eviction,
    loom_serve_text_session_cache_t* cache,
    loom_serve_text_parked_list_t* parked,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    const char* name) {
  if (name[0] != LOOM_SERVE_TEXT_EVICTION_PREFIX_NAME) {
    return loom_serve_text_eviction_classify(cache, parked, protected_entry,
                                             name);
  }
  const loom_serve_text_eviction_standing_t standing =
      loom_serve_text_eviction_prefix_standing(eviction, name);
  return standing == LOOM_SERVE_TEXT_EVICTION_UNPARKABLE
             ? LOOM_SERVE_TEXT_EVICTION_PARKED
             : standing;
}

bool loom_serve_text_eviction_followable(
    loom_serve_text_eviction_t* eviction,
    loom_serve_text_session_cache_t* cache,
    loom_serve_text_parked_list_t* parked,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    const loom_serve_text_shard_decision_t* decision) {
  const uint32_t count =
      iree_min(decision->value, (uint32_t)IREE_ARRAYSIZE(decision->names));
  for (uint32_t i = 0; i < count; ++i) {
    if (loom_serve_text_eviction_standing(
            eviction, cache, parked, protected_entry, decision->names[i]) ==
        LOOM_SERVE_TEXT_EVICTION_UNPARKABLE) {
      return false;
    }
  }
  return true;
}

iree_status_t loom_serve_text_eviction_apply(
    loom_serve_text_eviction_t* eviction,
    loom_serve_text_session_cache_t* cache,
    loom_serve_text_parked_list_t* parked,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    const loom_serve_text_shard_decision_t* decision,
    loom_runtime_execution_frontier_t* out_frontier, bool* out_parked) {
  *out_parked = false;
  if (!eviction->capacity) {
    return iree_ok_status();
  }
  const uint32_t count =
      iree_min(decision->value, (uint32_t)IREE_ARRAYSIZE(decision->names));
  for (uint32_t i = 0; i < count; ++i) {
    const char* name = decision->names[i];
    if (loom_serve_text_eviction_standing(eviction, cache, parked,
                                          protected_entry, name) ==
        LOOM_SERVE_TEXT_EVICTION_UNPARKABLE) {
      return loom_serve_text_eviction_unfollowable(name);
    }
  }
  for (uint32_t i = 0; i < count; ++i) {
    loom_serve_text_prefix_entry_t* prefix =
        loom_serve_text_eviction_named_prefix(eviction, decision->names[i]);
    if (prefix) {
      if (loom_serve_text_prefix_cache_is_parkable(
              eviction->prefixes, prefix,
              loom_serve_text_eviction_protected_prefix(eviction))) {
        IREE_RETURN_IF_ERROR(loom_serve_text_eviction_suspend_prefix(
            eviction, prefix, out_frontier));
        *out_parked = true;
      }
      continue;
    }
    if (decision->names[i][0] == LOOM_SERVE_TEXT_EVICTION_PREFIX_NAME) {
      continue;
    }
    loom_serve_text_session_cache_entry_t* entry =
        loom_serve_text_session_cache_find(
            cache, iree_make_cstring_view(decision->names[i]));
    if (!entry || entry->endpoint.pending ||
        loom_serve_text_checkpoint_suspended_bytes(entry->endpoint.state)) {
      continue;
    }
    IREE_RETURN_IF_ERROR(
        loom_serve_text_eviction_suspend(eviction, entry, out_frontier));
    *out_parked = true;
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_eviction_complete_park(
    loom_serve_text_eviction_t* eviction, loom_serve_text_parked_list_t* parked,
    loom_serve_text_session_cache_t* cache, uint64_t* out_bytes,
    iree_host_size_t* out_count) {
  *out_bytes = 0;
  *out_count = eviction->parking_count + eviction->parking_prefix_count;
  for (iree_host_size_t i = 0; i < eviction->parking_prefix_count; ++i) {
    loom_serve_text_prefix_entry_t* entry = eviction->parking_prefixes[i];
    --entry->pending;
    loom_serve_text_checkpoint_complete_suspend(entry->state);
    *out_bytes += loom_serve_text_checkpoint_suspended_bytes(entry->state);
    loom_serve_text_prefix_cache_park(eviction->prefixes, entry);
  }
  eviction->parking_prefix_count = 0;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < eviction->parking_count; ++i) {
    loom_serve_text_session_cache_entry_t* entry = eviction->parking[i];
    --entry->endpoint.pending;
    if (loom_serve_text_checkpoint_references(entry->endpoint.state) == 1) {
      iree_status_ignore(loom_serve_text_parked_describe(
          &entry->lifetime, &entry->endpoint, eviction->host_allocator));
    }
    loom_serve_text_checkpoint_complete_suspend(entry->endpoint.state);
    *out_bytes +=
        loom_serve_text_checkpoint_suspended_bytes(entry->endpoint.state);
    bool taken = false;
    if (iree_status_is_ok(status)) {
      status = loom_serve_text_parked_take(parked, cache, entry, &taken);
    }
  }
  eviction->parking_count = 0;
  return status;
}

void loom_serve_text_eviction_wake_begin(
    loom_serve_text_eviction_t* eviction,
    const loom_serve_text_checkpoint_t* source) {
  eviction->waking_bytes =
      source ? loom_serve_text_checkpoint_suspended_bytes(source) : 0;
}

uint64_t loom_serve_text_eviction_wake_end(
    loom_serve_text_eviction_t* eviction) {
  const uint64_t bytes = eviction->waking_bytes;
  eviction->waking_bytes = 0;
  return bytes;
}
