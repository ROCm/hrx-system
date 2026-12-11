// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/ring_suspension.h"

bool loom_serve_text_ring_suspensions_suspend(
    loom_serve_text_ring_suspensions_t* suspensions,
    loom_serve_text_shard_sequence_t sequence,
    loom_serve_text_shard_sequence_t beneficiary, uint64_t furthest,
    uint64_t held) {
  if (!sequence || !held) {
    return true;
  }
  iree_host_size_t free_slot = IREE_ARRAYSIZE(suspensions->entries);
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(suspensions->entries); ++i) {
    if (suspensions->entries[i].sequence == sequence) {
      return true;
    }
    if (!suspensions->entries[i].sequence &&
        free_slot == IREE_ARRAYSIZE(suspensions->entries)) {
      free_slot = i;
    }
  }
  if (free_slot == IREE_ARRAYSIZE(suspensions->entries)) {
    return false;
  }
  suspensions->entries[free_slot].sequence = sequence;
  suspensions->entries[free_slot].beneficiary = beneficiary;
  suspensions->entries[free_slot].submission = furthest + 2;
  suspensions->entries[free_slot].settled = ~held;
  return true;
}

bool loom_serve_text_ring_suspensions_lookup(
    const loom_serve_text_ring_suspensions_t* suspensions,
    loom_serve_text_shard_sequence_t sequence, iree_host_size_t shard_index,
    uint64_t* out_submission,
    loom_serve_text_shard_sequence_t* out_beneficiary) {
  *out_submission = 0;
  *out_beneficiary = 0;
  if (!sequence || shard_index >= 64) {
    return false;
  }
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(suspensions->entries); ++i) {
    if (suspensions->entries[i].sequence != sequence) {
      continue;
    }
    if (suspensions->entries[i].settled & (UINT64_C(1) << shard_index)) {
      return false;
    }
    *out_submission = suspensions->entries[i].submission;
    *out_beneficiary = suspensions->entries[i].beneficiary;
    return true;
  }
  return false;
}

void loom_serve_text_ring_suspensions_settle(
    loom_serve_text_ring_suspensions_t* suspensions,
    loom_serve_text_shard_sequence_t sequence, iree_host_size_t shard_index,
    uint64_t shards) {
  if (!sequence || shard_index >= 64) {
    return;
  }
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(suspensions->entries); ++i) {
    if (suspensions->entries[i].sequence != sequence) {
      continue;
    }
    suspensions->entries[i].settled |= UINT64_C(1) << shard_index;
    if ((suspensions->entries[i].settled & shards) == shards) {
      suspensions->entries[i].sequence = 0;
    }
    return;
  }
}
