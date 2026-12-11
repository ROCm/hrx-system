// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_RING_SUSPENSION_H_
#define LOOM_SERVE_SERVICE_TEXT_RING_SUSPENSION_H_

#include "iree/base/api.h"
#include "loom/serve/service/text/shard.h"

#ifdef __cplusplus
extern "C" {
#endif

// Running requests a ring has suspended to make room for another, and the
// submission from which every shard leaves each out of its packets. Shards
// apply a suspension from this table, never from their own choice, so every
// card drops the row from the same packet and holds the same rows resident.
// An entry lives until every shard has resumed or released its copy. The
// caller serializes access.
#define LOOM_SERVE_TEXT_RING_SUSPENSION_CAPACITY 256

typedef struct loom_serve_text_ring_suspensions_t {
  struct {
    // Ring-wide logical request, or zero for a free entry.
    loom_serve_text_shard_sequence_t sequence;
    // Request the suspension makes room for.
    loom_serve_text_shard_sequence_t beneficiary;
    // First submission without the request.
    uint64_t submission;
    // Shards that resumed or released it, as a membership set.
    uint64_t settled;
  } entries[LOOM_SERVE_TEXT_RING_SUSPENSION_CAPACITY];
} loom_serve_text_ring_suspensions_t;

// Suspends |sequence| for |beneficiary| at |furthest| + 2, where |furthest| is
// the most submissions any shard has made: a shard may already hold the next
// packet planned with the request, and none can be further. Shards outside
// |held| no longer hold the request and count as settled; with none holding it
// nothing is recorded. Repeating a suspension changes nothing. Returns false,
// recording nothing, when the table is full.
bool loom_serve_text_ring_suspensions_suspend(
    loom_serve_text_ring_suspensions_t* suspensions,
    loom_serve_text_shard_sequence_t sequence,
    loom_serve_text_shard_sequence_t beneficiary, uint64_t furthest,
    uint64_t held);

// Whether |sequence| is suspended and shard |shard_index| has not settled it,
// with the first submission without it and the request it makes room for.
bool loom_serve_text_ring_suspensions_lookup(
    const loom_serve_text_ring_suspensions_t* suspensions,
    loom_serve_text_shard_sequence_t sequence, iree_host_size_t shard_index,
    uint64_t* out_submission,
    loom_serve_text_shard_sequence_t* out_beneficiary);

// Records that shard |shard_index| resumed or released |sequence|, and frees
// the entry once every shard in |shards| has.
void loom_serve_text_ring_suspensions_settle(
    loom_serve_text_ring_suspensions_t* suspensions,
    loom_serve_text_shard_sequence_t sequence, iree_host_size_t shard_index,
    uint64_t shards);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_RING_SUSPENSION_H_
