// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/ring_decision.h"

#include <inttypes.h>
#include <string.h>

void loom_serve_text_ring_decisions_initialize(
    loom_serve_text_ring_decisions_t* out_decisions) {
  memset(out_decisions, 0, sizeof(*out_decisions));
  iree_slim_mutex_initialize(&out_decisions->mutex);
}

static void loom_serve_text_ring_decisions_read(
    loom_serve_text_ring_decisions_t* decisions, iree_host_size_t index,
    uint64_t bit) {
  decisions->records[index].readers |= bit;
  if (decisions->shards &&
      decisions->records[index].readers == decisions->shards) {
    decisions->records[index].sequence = 0;
  }
}

void loom_serve_text_ring_decisions_deinitialize(
    loom_serve_text_ring_decisions_t* decisions) {
  iree_slim_mutex_deinitialize(&decisions->mutex);
}

iree_status_t loom_serve_text_ring_decisions_decide(
    loom_serve_text_ring_decisions_t* decisions, iree_host_size_t shard_count,
    loom_serve_text_shard_sequence_t sequence, uint32_t step,
    iree_host_size_t shard_index,
    const loom_serve_text_shard_decision_t* proposal,
    loom_serve_text_shard_decision_t* out_decision) {
  if (!sequence || shard_index >= shard_count || shard_count > 64) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "shard %" PRIhsz
                            " cannot decide for request %" PRIu64,
                            shard_index, sequence);
  }
  const uint64_t bit = UINT64_C(1) << shard_index;
  iree_slim_mutex_lock(&decisions->mutex);
  decisions->shards =
      shard_count == 64 ? UINT64_MAX : (UINT64_C(1) << shard_count) - 1;
  iree_host_size_t free_slot = IREE_ARRAYSIZE(decisions->records);
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(decisions->records); ++i) {
    if (decisions->records[i].sequence == sequence &&
        decisions->records[i].step == step) {
      *out_decision = decisions->records[i].decision;
      loom_serve_text_ring_decisions_read(decisions, i, bit);
      iree_slim_mutex_unlock(&decisions->mutex);
      return iree_ok_status();
    }
    if (!decisions->records[i].sequence &&
        free_slot == IREE_ARRAYSIZE(decisions->records)) {
      free_slot = i;
    }
  }
  iree_status_t status = iree_ok_status();
  *out_decision = *proposal;
  if (proposal->value && free_slot == IREE_ARRAYSIZE(decisions->records)) {
    status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "this ring already holds %d live decisions",
                              LOOM_SERVE_TEXT_RING_DECISION_CAPACITY);
  } else if (proposal->value && shard_count > 1) {
    decisions->records[free_slot].sequence = sequence;
    decisions->records[free_slot].step = step;
    decisions->records[free_slot].readers = bit;
    decisions->records[free_slot].serial = ++decisions->next_serial;
    decisions->records[free_slot].decision = *proposal;
  }
  iree_slim_mutex_unlock(&decisions->mutex);
  return status;
}

static bool loom_serve_text_ring_decisions_held(
    loom_serve_text_shard_sequence_t sequence,
    const loom_serve_text_shard_sequence_t* held, iree_host_size_t held_count) {
  for (iree_host_size_t i = 0; i < held_count; ++i) {
    if (held[i] == sequence) {
      return true;
    }
  }
  return false;
}

bool loom_serve_text_ring_decisions_catch_up(
    loom_serve_text_ring_decisions_t* decisions, iree_host_size_t shard_index,
    const loom_serve_text_shard_sequence_t* held, iree_host_size_t held_count,
    loom_serve_text_shard_decision_t* out_decision) {
  if (shard_index >= 64) {
    return false;
  }
  const uint64_t bit = UINT64_C(1) << shard_index;
  iree_slim_mutex_lock(&decisions->mutex);
  iree_host_size_t oldest = IREE_ARRAYSIZE(decisions->records);
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(decisions->records); ++i) {
    if (!decisions->records[i].sequence ||
        (decisions->records[i].readers & bit) ||
        loom_serve_text_ring_decisions_held(decisions->records[i].sequence,
                                            held, held_count)) {
      continue;
    }
    if (decisions->records[i].step == LOOM_SERVE_TEXT_SHARD_NAME_STEP) {
      loom_serve_text_ring_decisions_read(decisions, i, bit);
      continue;
    }
    // A shard may not hold the request yet, and must read where its peers
    // start it once it does; it reads them when it starts or drops it.
    if (decisions->records[i].step >= LOOM_SERVE_TEXT_SHARD_START_STEP) {
      continue;
    }
    if (oldest == IREE_ARRAYSIZE(decisions->records) ||
        decisions->records[i].serial < decisions->records[oldest].serial) {
      oldest = i;
    }
  }
  const bool found = oldest != IREE_ARRAYSIZE(decisions->records);
  if (found && out_decision) {
    *out_decision = decisions->records[oldest].decision;
    loom_serve_text_ring_decisions_read(decisions, oldest, bit);
  }
  iree_slim_mutex_unlock(&decisions->mutex);
  return found;
}

iree_host_size_t loom_serve_text_ring_decisions_live(
    loom_serve_text_ring_decisions_t* decisions) {
  iree_slim_mutex_lock(&decisions->mutex);
  iree_host_size_t live = 0;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(decisions->records); ++i) {
    live += decisions->records[i].sequence != 0;
  }
  iree_slim_mutex_unlock(&decisions->mutex);
  return live;
}

void loom_serve_text_ring_decisions_clear(
    loom_serve_text_ring_decisions_t* decisions) {
  iree_slim_mutex_lock(&decisions->mutex);
  memset(decisions->records, 0, sizeof(decisions->records));
  iree_slim_mutex_unlock(&decisions->mutex);
}
