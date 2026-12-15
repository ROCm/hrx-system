// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_MIRROR_H_
#define LOOM_SERVE_SERVICE_TEXT_MIRROR_H_

#include "loom/serve/service/text/consumer.h"
#include "loom/serve/service/text/shard.h"

#ifdef __cplusplus
extern "C" {
#endif

// A peer shard's copy of a logical request, delivering nothing.
//
// A tensor-parallel ring computes one answer across N cards: the reduce makes
// every card's logits whole, so every card produces the same tokens and only
// the shard the client spoke to has anything to deliver. The peers still have
// to RUN the request - the reduce has no partial to pair with otherwise - and
// they have to run it at the same packet position. This is the receipt for
// that run: it owns the session name the peer's queue borrows and it discards
// every output.
//
// It reports is_open until the ring cancels the request. A mirror that closed
// on its own would let a peer cancel a request its ring is still computing, and
// a cancelled row on one card against a live row on another is exactly the
// positional mismatch the ring exists to prevent; see cancel in shard.h.
typedef struct loom_serve_text_mirror_t loom_serve_text_mirror_t;

// Copies body and name and returns the submission the peer's queue will hold:
// an owned body and a name borrowed from the receipt. The consumer is consumed
// exactly once, by reject or end, which frees the receipt.
iree_status_t loom_serve_text_mirror_allocate(
    const loom_serve_text_shard_t* shard,
    loom_serve_text_shard_sequence_t sequence, iree_string_view_t body,
    iree_string_view_t name, iree_allocator_t host_allocator,
    loom_serve_text_submission_t* out_submission);

// Whether |consumer| is a mirror, i.e. a peer shard's copy of a request some
// other shard of its ring accepted from a client.
bool loom_serve_text_mirror_owns(loom_serve_text_consumer_t consumer);

// The client-facing side of the same contract. A client whose connection died
// cancels the request through the ring rather than on this shard alone; until
// the ring drops the row everywhere this shard keeps computing it and discards
// its output. The record is allocated before the request is mirrored, where
// failing costs nothing, and attached once the client's consumer exists.
typedef struct loom_serve_text_ring_origin_t loom_serve_text_ring_origin_t;

iree_status_t loom_serve_text_ring_origin_allocate(
    iree_allocator_t host_allocator,
    loom_serve_text_ring_origin_t** out_origin);

// Frees an unattached record. NULL is accepted.
void loom_serve_text_ring_origin_free(loom_serve_text_ring_origin_t* origin);

// Consumes |origin| and returns a consumer that owns |client|. A NULL origin
// returns |client| unchanged.
loom_serve_text_consumer_t loom_serve_text_ring_origin_attach(
    loom_serve_text_ring_origin_t* origin, loom_serve_text_consumer_t client,
    const loom_serve_text_shard_t* shard,
    loom_serve_text_shard_sequence_t sequence);

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // LOOM_SERVE_SERVICE_TEXT_MIRROR_H_
