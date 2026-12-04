// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/storage/spill_policy.h"

static bool loom_runtime_spill_entry_precedes_by_park(
    const loom_runtime_spill_entry_t* a, const loom_runtime_spill_entry_t* b) {
  return a->park_seq < b->park_seq ||
         (a->park_seq == b->park_seq && a->id < b->id);
}

size_t loom_runtime_spill_select_ram_evictions(
    const loom_runtime_spill_entry_t* entries, size_t entry_count,
    uint64_t ram_budget_bytes, size_t incoming, size_t* out_victims) {
  uint64_t ram_bytes = 0;
  for (size_t i = 0; i < entry_count; ++i) {
    if (entries[i].tier == LOOM_RUNTIME_SPILL_TIER_RAM) {
      ram_bytes += entries[i].bytes;
    }
  }
  if (ram_bytes <= ram_budget_bytes) {
    return 0;
  }
  size_t victim_count = 0;
  if (incoming < entry_count &&
      entries[incoming].tier == LOOM_RUNTIME_SPILL_TIER_RAM &&
      !entries[incoming].pinned && entries[incoming].bytes > ram_budget_bytes) {
    out_victims[victim_count++] = incoming;
    ram_bytes -= entries[incoming].bytes;
  }
  while (ram_bytes > ram_budget_bytes) {
    size_t best = entry_count;
    for (size_t i = 0; i < entry_count; ++i) {
      if (entries[i].tier != LOOM_RUNTIME_SPILL_TIER_RAM || entries[i].pinned) {
        continue;
      }
      bool taken = false;
      for (size_t j = 0; j < victim_count; ++j) {
        taken |= out_victims[j] == i;
      }
      if (!taken &&
          (best == entry_count || loom_runtime_spill_entry_precedes_by_park(
                                      &entries[i], &entries[best]))) {
        best = i;
      }
    }
    if (best == entry_count) {
      break;
    }
    out_victims[victim_count++] = best;
    ram_bytes -= entries[best].bytes;
  }
  return victim_count;
}

static bool loom_runtime_spill_entry_precedes_by_use(
    const loom_runtime_spill_entry_t* a, const loom_runtime_spill_entry_t* b) {
  return a->last_active_ns < b->last_active_ns ||
         (a->last_active_ns == b->last_active_ns && a->id < b->id);
}

void loom_runtime_spill_select_device_victims(
    const loom_runtime_spill_entry_t* entries, size_t entry_count,
    uint64_t need_bytes, uint64_t free_bytes, uint64_t device_capacity_bytes,
    size_t* out_victims, loom_runtime_spill_room_result_t* out_result) {
  *out_result = (loom_runtime_spill_room_result_t){
      .room = LOOM_RUNTIME_SPILL_ROOM_AVAILABLE};
  if (free_bytes >= need_bytes) {
    return;
  }
  if (need_bytes > device_capacity_bytes) {
    out_result->room = LOOM_RUNTIME_SPILL_ROOM_EXCEEDS_CAPACITY;
    return;
  }
  const uint64_t deficit = need_bytes - free_bytes;
  out_result->deficit_bytes = deficit;
  uint64_t available = 0;
  for (size_t i = 0; i < entry_count; ++i) {
    if (entries[i].tier == LOOM_RUNTIME_SPILL_TIER_DEVICE_IDLE &&
        !entries[i].pinned) {
      available += entries[i].bytes;
    }
  }
  if (available < deficit) {
    out_result->room = LOOM_RUNTIME_SPILL_ROOM_INSUFFICIENT;
    return;
  }
  size_t count = 0;
  uint64_t covered = 0;
  while (covered < deficit) {
    size_t oldest = entry_count;
    for (size_t i = 0; i < entry_count; ++i) {
      const loom_runtime_spill_entry_t* entry = &entries[i];
      if (entry->tier != LOOM_RUNTIME_SPILL_TIER_DEVICE_IDLE ||
          entry->pinned) {
        continue;
      }
      bool taken = false;
      for (size_t j = 0; j < count && !taken; ++j) {
        taken = out_victims[j] == i;
      }
      if (!taken && (oldest == entry_count ||
                     loom_runtime_spill_entry_precedes_by_use(
                         entry, &entries[oldest]))) {
        oldest = i;
      }
    }
    out_victims[count++] = oldest;
    covered += entries[oldest].bytes;
  }
  out_result->room = LOOM_RUNTIME_SPILL_ROOM_EVICT;
  out_result->victim_count = count;
}
