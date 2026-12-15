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
// reads a clock, or retains state: callers describe every entry and the current
// time, and receive the entries to move or the action to take. Equal costs and
// orderings always resolve to the lowest entry id so results are reproducible.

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
  // Token positions the entry covers; the cost of recomputing it.
  uint64_t tokens;
  loom_runtime_spill_tier_t tier;
  // Monotonic counter value assigned when the entry was parked or re-parked.
  uint64_t park_seq;
  // Monotonic nanoseconds of the last request activity on this entry.
  int64_t last_active_ns;
  // Monotonic nanoseconds of the last admission or restore into the device.
  int64_t last_admitted_ns;
  // True while a request is active on the entry or it is being restored. A
  // pinned entry is never a victim.
  bool pinned;
} loom_runtime_spill_entry_t;

// Tunables shared by every decision.
typedef struct loom_runtime_spill_policy_options_t {
  // Added to 1 and scaled by 1 / (1 + idle seconds) in the eviction cost of a
  // device-resident victim, so a recently active victim costs more than a cold
  // one of the same size.
  double recency_weight;
  // An entry admitted or restored within this many nanoseconds is not a device
  // victim, so two large contexts cannot evict each other in a loop.
  int64_t min_residency_ns;
  // Weight of a new measurement in an estimate, in (0, 1].
  double estimate_alpha;
} loom_runtime_spill_policy_options_t;

// recency_weight 4, min_residency 2 seconds, estimate_alpha 0.2.
loom_runtime_spill_policy_options_t loom_runtime_spill_policy_default_options(
    void);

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
  // Cost of the selected victims.
  double cost;
  // Cost of the pruned least-recently-used cover, or zero when none exists.
  double multi_cost;
  // Cost of the best single-entry cover, or zero when none exists.
  double single_cost;
  // True when the single-entry cover was selected over the multi-entry one.
  bool single_cover;
} loom_runtime_spill_room_result_t;

// Chooses which unpinned device-idle entries to evict so need_bytes fit given
// free_bytes available. Candidates exclude pinned entries and entries admitted
// within options->min_residency_ns of now_ns. Two covers are compared and the
// cheaper one selected: the shortest least-recently-used prefix reaching the
// deficit with redundant members pruned, and the smallest single entry reaching
// it. Writes entry indices to out_victims and uses out_order, each holding
// entry_count slots. Nothing is selected unless the result is EVICT.
void loom_runtime_spill_select_device_victims(
    const loom_runtime_spill_policy_options_t* options,
    const loom_runtime_spill_entry_t* entries, size_t entry_count,
    uint64_t need_bytes, uint64_t free_bytes, uint64_t device_capacity_bytes,
    int64_t now_ns, size_t* out_victims, size_t* out_order,
    loom_runtime_spill_room_result_t* out_result);

// Measured or assumed throughput of each way back to device memory.
typedef struct loom_runtime_spill_estimates_t {
  double ram_bytes_per_second;
  double ram_latency_seconds;
  double disk_bytes_per_second;
  double disk_latency_seconds;
  // Prefill throughput that recomputing a dropped entry would run at.
  double prefill_tokens_per_second;
} loom_runtime_spill_estimates_t;

// Initial estimates used until measurements arrive: 10 GB/s from RAM with 50
// microseconds latency, 1 GB/s from disk with 1 millisecond latency, and 5000
// prefill tokens per second. These are assumptions, not measurements.
loom_runtime_spill_estimates_t loom_runtime_spill_default_estimates(void);

// Folds one measured restore into the bandwidth estimate of tier, which must
// be RAM or DISK. Non-positive bytes or seconds are ignored.
void loom_runtime_spill_estimates_observe_restore(
    const loom_runtime_spill_policy_options_t* options,
    loom_runtime_spill_estimates_t* estimates, loom_runtime_spill_tier_t tier,
    uint64_t bytes, double seconds);

// Folds one measured prefill into the prefill throughput estimate. Non-positive
// tokens or seconds are ignored.
void loom_runtime_spill_estimates_observe_prefill(
    const loom_runtime_spill_policy_options_t* options,
    loom_runtime_spill_estimates_t* estimates, uint64_t tokens, double seconds);

typedef enum loom_runtime_spill_return_action_e {
  // Bring the snapshot back.
  LOOM_RUNTIME_SPILL_RETURN_RESTORE = 0,
  // Discard the snapshot and let the request prefill normally.
  LOOM_RUNTIME_SPILL_RETURN_DROP_AND_RECOMPUTE,
} loom_runtime_spill_return_action_t;

// Outcome of a return decision, retained for logging and tests.
typedef struct loom_runtime_spill_return_result_t {
  loom_runtime_spill_return_action_t action;
  double restore_seconds;
  double recompute_seconds;
} loom_runtime_spill_return_result_t;

// Decides how a request returning to a parked entry proceeds. Drops only when
// recomputing is strictly cheaper than restoring; ties restore. A device-idle
// entry always restores at no cost.
loom_runtime_spill_return_result_t loom_runtime_spill_decide_return(
    const loom_runtime_spill_estimates_t* estimates,
    const loom_runtime_spill_entry_t* entry);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_STORAGE_SPILL_POLICY_H_
