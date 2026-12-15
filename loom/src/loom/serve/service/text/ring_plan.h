// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_RING_PLAN_H_
#define LOOM_SERVE_SERVICE_TEXT_RING_PLAN_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// The packet each submission of a ring holds. The peer reduce pairs partials
// by packet position with no identity tag, so a ring's Nth submission has to
// hold the same rows, positions and inputs on every card. This table answers
// the rows a pass may admit and compares the plan every shard makes each
// submission with against the first shard's. See placed_rows and submitted in
// shard.h. The caller serializes access.
#define LOOM_SERVE_TEXT_RING_PLAN_CAPACITY 256

typedef struct loom_serve_text_ring_plans_t {
  // Rows every shard had ready as of the last closed pass, the masks each
  // shard has published into the pass now open, and which shards have.
  uint64_t closed;
  uint64_t pending_ready[64];
  uint64_t pending_readers;
  // Submissions made, at submission % capacity.
  struct {
    // Submission, or zero for a free entry.
    uint64_t submission;
    // Plan of the shard that made it first.
    uint64_t plan;
    iree_host_size_t shard;
  } entries[LOOM_SERVE_TEXT_RING_PLAN_CAPACITY];
} loom_serve_text_ring_plans_t;

// Publishes |ready|, shard |shard_index|'s ready rows below 64, into the open
// pass of a ring of |shard_count| and answers the rows every shard had ready as
// of the previous pass.
uint64_t loom_serve_text_ring_plans_placed(loom_serve_text_ring_plans_t* plans,
                                           iree_host_size_t shard_count,
                                           iree_host_size_t shard_index,
                                           uint64_t ready);

// Records that shard |shard_index| made |submission| with |plan|. Returns
// false, with the shard that made it first, when that shard made it with a
// different plan.
bool loom_serve_text_ring_plans_submitted(loom_serve_text_ring_plans_t* plans,
                                          iree_host_size_t shard_index,
                                          uint64_t submission, uint64_t plan,
                                          iree_host_size_t* out_peer);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_RING_PLAN_H_
