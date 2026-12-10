// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/ring_plan.h"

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
