// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_RING_CONTROL_H_
#define LOOM_SERVE_SERVICE_TEXT_RING_CONTROL_H_

#include "loom/serve/service/text/checkpoint_control.h"
#include "loom/serve/service/text/shard.h"
#include "loom/serve/service/text/telemetry.h"

#ifdef __cplusplus
extern "C" {
#endif

// One checkpoint control applied to every shard of a ring on behalf of one
// client call. Each shard's K/V lives on its own card, so a checkpoint exists
// only if every shard holds its slice of it; a call that reached one shard
// would leave a name no resume can use.
//
// The call is answered once all shards have settled. A pin that any shard
// refuses, or whose shards disagree on its position, is withdrawn from the
// shards that took it before the failure is reported. A pin refused as not
// ready by some shards while others took it is withdrawn and tried again, since
// the refusing shard is only behind the others in retiring the request that
// made the session; that ends when every shard agrees or the caller leaves. A
// suspension needs no withdrawal because a suspended checkpoint wakes
// transparently, and a release cannot be undone, so a failure in either is
// reported as it is.
typedef struct loom_serve_text_ring_control_t loom_serve_text_ring_control_t;

// Opens |request| on every shard, all or nothing, and takes ownership of
// |consumer| on success. A control slot occupied on any shard returns OK with a
// NULL |out_control| and opens nothing, as
// loom_serve_text_service_try_open_checkpoint does. On failure the consumer
// stays with the caller. |request| views stay borrowed until the consumer ends.
iree_status_t loom_serve_text_ring_control_open(
    const loom_serve_text_shard_t* shard,
    const loom_serve_text_checkpoint_request_t* request,
    loom_serve_text_checkpoint_consumer_t consumer,
    loom_serve_text_receipt_t receipt, iree_allocator_t host_allocator,
    loom_serve_text_ring_control_t** out_control);

// Runs on the serialized owner and does nothing until every shard has
// completed. Then it withdraws a failed pin, ends the consumer, frees the
// control and clears |control|. Response allocation failure is consumed with
// the receipt.
void loom_serve_text_ring_control_advance(
    loom_serve_text_ring_control_t** control,
    loom_serve_text_telemetry_t* telemetry, iree_string_builder_t* scratch);

// Abandons an unanswered control with terminal accounting and clears
// |control|. Shards that already accepted work retire it on their own.
void loom_serve_text_ring_control_abort(
    loom_serve_text_ring_control_t** control,
    loom_serve_text_telemetry_t* telemetry);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_RING_CONTROL_H_
