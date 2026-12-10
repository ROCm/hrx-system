// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_RING_DECISION_H_
#define LOOM_SERVE_SERVICE_TEXT_RING_DECISION_H_

#include "iree/base/api.h"
#include "iree/base/threading/mutex.h"
#include "loom/serve/service/text/shard.h"

#ifdef __cplusplus
extern "C" {
#endif

// Decisions a ring takes once per round of one logical request and every shard
// applies: which idle histories to park or retain, and which history the
// request takes. The first shard to reach a step establishes its own proposal;
// every later shard adopts it whatever it would have chosen. No shard ever
// waits for another. A record lives until every shard has read it, whether or
// not its request is still in the ring: a shard that never read a park would
// keep a history resident that its peers parked.
#define LOOM_SERVE_TEXT_RING_DECISION_CAPACITY 1024

typedef struct loom_serve_text_ring_decisions_t {
  // Guards the table; shards of a ring may ask from different threads.
  iree_slim_mutex_t mutex;
  struct {
    // Ring-wide logical request, or zero for a free record.
    loom_serve_text_shard_sequence_t sequence;
    uint32_t step;
    // Shards that have read the record, as a membership set.
    uint64_t readers;
    // Order of establishment, for catching up.
    uint64_t serial;
    loom_serve_text_shard_decision_t decision;
  } records[LOOM_SERVE_TEXT_RING_DECISION_CAPACITY];
  uint64_t next_serial;
  // Every shard of the ring, as a membership set.
  uint64_t shards;
} loom_serve_text_ring_decisions_t;

void loom_serve_text_ring_decisions_initialize(
    loom_serve_text_ring_decisions_t* out_decisions);
void loom_serve_text_ring_decisions_deinitialize(
    loom_serve_text_ring_decisions_t* decisions);

// See decide in shard.h. Exhaustion of the table is reported rather than
// resolved by forgetting a decision some shard has not read yet. An empty
// proposal records nothing.
iree_status_t loom_serve_text_ring_decisions_decide(
    loom_serve_text_ring_decisions_t* decisions, iree_host_size_t shard_count,
    loom_serve_text_shard_sequence_t sequence, uint32_t step,
    iree_host_size_t shard_index,
    const loom_serve_text_shard_decision_t* proposal,
    loom_serve_text_shard_decision_t* out_decision);

// See catch_up in shard.h. A NULL out_decision reports whether one is
// unread without reading it.
bool loom_serve_text_ring_decisions_catch_up(
    loom_serve_text_ring_decisions_t* decisions, iree_host_size_t shard_index,
    const loom_serve_text_shard_sequence_t* held, iree_host_size_t held_count,
    loom_serve_text_shard_decision_t* out_decision);

// Number of records some shard has not read yet.
iree_host_size_t loom_serve_text_ring_decisions_live(
    loom_serve_text_ring_decisions_t* decisions);

// Drops every record, once no shard of the ring is left to read one.
void loom_serve_text_ring_decisions_clear(
    loom_serve_text_ring_decisions_t* decisions);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_RING_DECISION_H_
