// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/ring_plan.h"

#include <string.h>

uint64_t loom_serve_text_ring_plans_placed(loom_serve_text_ring_plans_t* plans,
                                           iree_host_size_t shard_count,
                                           iree_host_size_t shard_index,
                                           uint64_t submission, uint64_t ready,
                                           const uint64_t* occupants) {
  if (!shard_count || shard_count > 64 || shard_index >= shard_count) {
    return UINT64_MAX;
  }
  const uint64_t all =
      shard_count == 64 ? UINT64_MAX : (UINT64_C(1) << shard_count) - 1;
  const uint64_t capacity = LOOM_SERVE_TEXT_RING_PASS_CAPACITY;
  plans->pending[shard_index].ready = ready;
  memcpy(plans->pending[shard_index].occupants, occupants,
         sizeof(plans->pending[shard_index].occupants));
  plans->pending_readers |= UINT64_C(1) << shard_index;
  if ((plans->pending_readers & all) == all) {
    const iree_host_size_t slot = plans->closed_count % capacity;
    uint64_t rows = UINT64_MAX;
    for (iree_host_size_t i = 0; i < shard_count; ++i) {
      rows &= plans->pending[i].ready;
    }
    for (iree_host_size_t row = 0; row < 64; ++row) {
      const uint64_t occupant = plans->pending[0].occupants[row];
      for (iree_host_size_t i = 1; i < shard_count; ++i) {
        if (plans->pending[i].occupants[row] != occupant) {
          rows &= ~(UINT64_C(1) << row);
        }
      }
      plans->closed[slot].occupants[row] = occupant;
    }
    // A shard asks and submits in one owner turn, so no shard has planned a
    // submission past the furthest made on an earlier answer.
    plans->closed[slot].from = plans->furthest + 1;
    plans->closed[slot].rows = rows;
    ++plans->closed_count;
    plans->pending_readers = 0;
  }
  const uint64_t kept = iree_min(plans->closed_count, capacity);
  for (uint64_t i = 1; i <= kept; ++i) {
    const iree_host_size_t slot = (plans->closed_count - i) % capacity;
    if (plans->closed[slot].from > submission) {
      continue;
    }
    uint64_t placed = plans->closed[slot].rows;
    for (iree_host_size_t row = 0; row < 64; ++row) {
      if (plans->closed[slot].occupants[row] != occupants[row]) {
        placed &= ~(UINT64_C(1) << row);
      }
    }
    return placed;
  }
  return 0;
}

bool loom_serve_text_ring_plans_submitted(loom_serve_text_ring_plans_t* plans,
                                          iree_host_size_t shard_index,
                                          uint64_t submission, uint64_t plan,
                                          iree_host_size_t* out_peer) {
  *out_peer = shard_index;
  if (!submission) {
    return true;
  }
  plans->furthest = iree_max(plans->furthest, submission);
  const iree_host_size_t slot = submission % LOOM_SERVE_TEXT_RING_PLAN_CAPACITY;
  if (plans->entries[slot].submission != submission) {
    plans->entries[slot].submission = submission;
    plans->entries[slot].plan = plan;
    plans->entries[slot].shard = shard_index;
    return true;
  }
  *out_peer = plans->entries[slot].shard;
  return plans->entries[slot].plan == plan;
}
