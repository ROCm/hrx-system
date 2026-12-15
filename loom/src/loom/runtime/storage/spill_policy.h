// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_STORAGE_SPILL_POLICY_H_
#define LOOM_RUNTIME_STORAGE_SPILL_POLICY_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Pure decisions about where parked K/V lives. Nothing here performs I/O,
// reads a clock, or retains state: callers describe every entry and receive the
// entries to move. Equal orderings always resolve to the lowest entry id so
// results are reproducible.

// Where an entry's K/V currently lives.
typedef enum loom_runtime_spill_tier_e {
  // Resident in device memory with no request running on it.
  LOOM_RUNTIME_SPILL_TIER_DEVICE_IDLE = 0,
  // Parked as a host-memory snapshot.
  LOOM_RUNTIME_SPILL_TIER_RAM,
  // Parked as a file in the spill directory.
  LOOM_RUNTIME_SPILL_TIER_DISK,
} loom_runtime_spill_tier_t;

// One K/V holder as the policy sees it.
typedef struct loom_runtime_spill_entry_t {
  // Caller-defined identity, unique across the entries of one decision. Breaks
  // every tie by taking the lowest value.
  uint64_t id;
  // Bytes this entry occupies in its current tier.
  uint64_t bytes;
  loom_runtime_spill_tier_t tier;
  // Monotonic counter value assigned when the entry was parked or re-parked.
  uint64_t park_seq;
  // Monotonic nanoseconds of the last request activity on this entry.
  int64_t last_active_ns;
  // True while a request is active on the entry, borrows it, shares it or it
  // is being restored. A pinned entry is never a victim.
  bool pinned;
} loom_runtime_spill_entry_t;

// Selects entries to move from RAM to disk so RAM-resident bytes fit within
// ram_budget_bytes. Candidates are unpinned RAM entries taken in ascending
// park_seq. When incoming is below entry_count and that entry alone exceeds the
// budget, it is selected first and older entries are selected only if still
// needed. Selection stops early if no candidate remains, leaving the budget
// exceeded by pinned entries. Writes the entry indices to out_victims, which
// holds entry_count slots, in eviction order and returns how many were
// selected.
size_t loom_runtime_spill_select_ram_evictions(
    const loom_runtime_spill_entry_t* entries, size_t entry_count,
    uint64_t ram_budget_bytes, size_t incoming, size_t* out_victims);

typedef enum loom_runtime_spill_room_e {
  // free_bytes already covers the need; no victims.
  LOOM_RUNTIME_SPILL_ROOM_AVAILABLE = 0,
  // Victims were selected and cover the deficit.
  LOOM_RUNTIME_SPILL_ROOM_EVICT,
  // The eligible victims cannot cover the deficit; nothing is selected and the
  // request should stay queued.
  LOOM_RUNTIME_SPILL_ROOM_INSUFFICIENT,
  // The need exceeds the whole device capacity; waiting cannot help.
  LOOM_RUNTIME_SPILL_ROOM_EXCEEDS_CAPACITY,
} loom_runtime_spill_room_t;

// Outcome of a device room decision, retained for logging and tests.
typedef struct loom_runtime_spill_room_result_t {
  loom_runtime_spill_room_t room;
  // need - free_bytes when positive, otherwise zero.
  uint64_t deficit_bytes;
  // Number of leading out_victims entries to evict.
  size_t victim_count;
} loom_runtime_spill_room_result_t;

// Chooses which unpinned device-idle entries to evict so need_bytes fit given
// free_bytes available: the oldest idle first by last_active_ns, whatever its
// size, until the deficit is covered. A finished history is a candidate at
// once. Writes entry indices to out_victims, which holds entry_count slots.
// Nothing is selected unless the result is EVICT.
void loom_runtime_spill_select_device_victims(
    const loom_runtime_spill_entry_t* entries, size_t entry_count,
    uint64_t need_bytes, uint64_t free_bytes, uint64_t device_capacity_bytes,
    size_t* out_victims, loom_runtime_spill_room_result_t* out_result);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_STORAGE_SPILL_POLICY_H_
