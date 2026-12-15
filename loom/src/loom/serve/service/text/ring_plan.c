// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/ring_plan.h"

uint64_t loom_serve_text_ring_plans_placed(loom_serve_text_ring_plans_t* plans,
                                           iree_host_size_t shard_count,
                                           iree_host_size_t shard_index,
                                           uint64_t ready) {
  if (!shard_count || shard_count > 64 || shard_index >= shard_count) {
    return UINT64_MAX;
  }
  const uint64_t all =
      shard_count == 64 ? UINT64_MAX : (UINT64_C(1) << shard_count) - 1;
  const uint64_t placed = plans->closed;
  plans->pending_ready[shard_index] = ready;
  plans->pending_readers |= UINT64_C(1) << shard_index;
  if ((plans->pending_readers & all) == all) {
    uint64_t intersection = UINT64_MAX;
    for (iree_host_size_t i = 0; i < shard_count; ++i) {
      intersection &= plans->pending_ready[i];
    }
    plans->closed = intersection;
    plans->pending_readers = 0;
  }
  return placed;
}

bool loom_serve_text_ring_plans_submitted(loom_serve_text_ring_plans_t* plans,
                                          iree_host_size_t shard_index,
                                          uint64_t submission, uint64_t plan,
                                          iree_host_size_t* out_peer) {
  *out_peer = shard_index;
  if (!submission) {
    return true;
  }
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
