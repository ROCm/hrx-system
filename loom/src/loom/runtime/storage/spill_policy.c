// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/storage/spill_policy.h"

loom_runtime_spill_policy_options_t loom_runtime_spill_policy_default_options(
    void) {
  return (loom_runtime_spill_policy_options_t){
      .recency_weight = 4.0,
      .min_residency_ns = 2000000000,
      .estimate_alpha = 0.2,
  };
}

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

static bool loom_runtime_spill_device_candidate(
    const loom_runtime_spill_policy_options_t* options,
    const loom_runtime_spill_entry_t* entry, int64_t now_ns) {
  return entry->tier == LOOM_RUNTIME_SPILL_TIER_DEVICE_IDLE && !entry->pinned &&
         now_ns - entry->last_admitted_ns >= options->min_residency_ns;
}

static double loom_runtime_spill_eviction_cost(
    const loom_runtime_spill_policy_options_t* options,
    const loom_runtime_spill_entry_t* entry, int64_t now_ns) {
  const int64_t idle_ns =
      now_ns > entry->last_active_ns ? now_ns - entry->last_active_ns : 0;
  return (double)entry->bytes *
         (1.0 + options->recency_weight / (1.0 + (double)idle_ns / 1e9));
}

static double loom_runtime_spill_set_cost(
    const loom_runtime_spill_policy_options_t* options,
    const loom_runtime_spill_entry_t* entries, const size_t* victims,
    size_t victim_count, int64_t now_ns) {
  double cost = 0.0;
  for (size_t i = 0; i < victim_count; ++i) {
    cost +=
        loom_runtime_spill_eviction_cost(options, &entries[victims[i]], now_ns);
  }
  return cost;
}

void loom_runtime_spill_select_device_victims(
    const loom_runtime_spill_policy_options_t* options,
    const loom_runtime_spill_entry_t* entries, size_t entry_count,
    uint64_t need_bytes, uint64_t free_bytes, uint64_t device_capacity_bytes,
    int64_t now_ns, size_t* out_victims, size_t* out_order,
    loom_runtime_spill_room_result_t* out_result) {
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

  size_t order_count = 0;
  for (size_t i = 0; i < entry_count; ++i) {
    const loom_runtime_spill_entry_t* entry = &entries[i];
    if (!loom_runtime_spill_device_candidate(options, entry, now_ns)) {
      continue;
    }
    size_t position = order_count++;
    while (position > 0 && loom_runtime_spill_entry_precedes_by_use(
                               entry, &entries[out_order[position - 1]])) {
      out_order[position] = out_order[position - 1];
      --position;
    }
    out_order[position] = i;
  }

  uint64_t covered = 0;
  size_t prefix_count = 0;
  while (prefix_count < order_count && covered < deficit) {
    covered += entries[out_order[prefix_count++]].bytes;
  }
  if (covered < deficit) {
    out_result->room = LOOM_RUNTIME_SPILL_ROOM_INSUFFICIENT;
    return;
  }
  for (size_t i = prefix_count; i-- > 0;) {
    const uint64_t bytes = entries[out_order[i]].bytes;
    if (covered - bytes >= deficit) {
      covered -= bytes;
      out_order[i] = SIZE_MAX;
    }
  }
  size_t multi_count = 0;
  for (size_t i = 0; i < prefix_count; ++i) {
    if (out_order[i] != SIZE_MAX) {
      out_order[multi_count++] = out_order[i];
    }
  }
  const double multi_cost = loom_runtime_spill_set_cost(
      options, entries, out_order, multi_count, now_ns);

  size_t single = entry_count;
  for (size_t i = 0; i < entry_count; ++i) {
    const loom_runtime_spill_entry_t* entry = &entries[i];
    if (!loom_runtime_spill_device_candidate(options, entry, now_ns) ||
        entry->bytes < deficit) {
      continue;
    }
    if (single == entry_count || entry->bytes < entries[single].bytes ||
        (entry->bytes == entries[single].bytes &&
         loom_runtime_spill_entry_precedes_by_use(entry, &entries[single]))) {
      single = i;
    }
  }
  double single_cost = 0.0;
  if (single != entry_count) {
    single_cost =
        loom_runtime_spill_eviction_cost(options, &entries[single], now_ns);
  }

  out_result->room = LOOM_RUNTIME_SPILL_ROOM_EVICT;
  out_result->multi_cost = multi_cost;
  out_result->single_cost = single_cost;
  if (single != entry_count && single_cost < multi_cost) {
    out_victims[0] = single;
    out_result->victim_count = 1;
    out_result->cost = single_cost;
    out_result->single_cover = true;
  } else {
    for (size_t i = 0; i < multi_count; ++i) {
      out_victims[i] = out_order[i];
    }
    out_result->victim_count = multi_count;
    out_result->cost = multi_cost;
  }
}

loom_runtime_spill_estimates_t loom_runtime_spill_default_estimates(void) {
  return (loom_runtime_spill_estimates_t){
      .ram_bytes_per_second = 10e9,
      .ram_latency_seconds = 50e-6,
      .disk_bytes_per_second = 1e9,
      .disk_latency_seconds = 1e-3,
      .prefill_tokens_per_second = 5000.0,
  };
}

static double loom_runtime_spill_blend(
    const loom_runtime_spill_policy_options_t* options, double estimate,
    double measurement) {
  return estimate + options->estimate_alpha * (measurement - estimate);
}

void loom_runtime_spill_estimates_observe_restore(
    const loom_runtime_spill_policy_options_t* options,
    loom_runtime_spill_estimates_t* estimates, loom_runtime_spill_tier_t tier,
    uint64_t bytes, double seconds) {
  if (!bytes || !(seconds > 0.0)) {
    return;
  }
  const double measured = (double)bytes / seconds;
  if (tier == LOOM_RUNTIME_SPILL_TIER_RAM) {
    estimates->ram_bytes_per_second = loom_runtime_spill_blend(
        options, estimates->ram_bytes_per_second, measured);
  } else if (tier == LOOM_RUNTIME_SPILL_TIER_DISK) {
    estimates->disk_bytes_per_second = loom_runtime_spill_blend(
        options, estimates->disk_bytes_per_second, measured);
  }
}

void loom_runtime_spill_estimates_observe_prefill(
    const loom_runtime_spill_policy_options_t* options,
    loom_runtime_spill_estimates_t* estimates, uint64_t tokens,
    double seconds) {
  if (!tokens || !(seconds > 0.0)) {
    return;
  }
  estimates->prefill_tokens_per_second = loom_runtime_spill_blend(
      options, estimates->prefill_tokens_per_second, (double)tokens / seconds);
}

loom_runtime_spill_return_result_t loom_runtime_spill_decide_return(
    const loom_runtime_spill_estimates_t* estimates,
    const loom_runtime_spill_entry_t* entry) {
  loom_runtime_spill_return_result_t result = {
      .action = LOOM_RUNTIME_SPILL_RETURN_RESTORE};
  if (entry->tier == LOOM_RUNTIME_SPILL_TIER_DEVICE_IDLE) {
    return result;
  }
  const bool disk = entry->tier == LOOM_RUNTIME_SPILL_TIER_DISK;
  const double bandwidth =
      disk ? estimates->disk_bytes_per_second : estimates->ram_bytes_per_second;
  const double latency =
      disk ? estimates->disk_latency_seconds : estimates->ram_latency_seconds;
  result.restore_seconds = (double)entry->bytes / bandwidth + latency;
  result.recompute_seconds =
      (double)entry->tokens / estimates->prefill_tokens_per_second;
  if (result.recompute_seconds < result.restore_seconds) {
    result.action = LOOM_RUNTIME_SPILL_RETURN_DROP_AND_RECOMPUTE;
  }
  return result;
}
