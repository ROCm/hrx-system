// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_REQUEST_ADMISSION_H_
#define LOOM_SERVE_SERVICE_TEXT_REQUEST_ADMISSION_H_

#include "loom/serve/service/text/service_owner.h"

// Publishes queue-owned counters without reading CPU-borrowed row state.
void loom_serve_text_pending_observe(loom_serve_text_service_t* service);

// Cancels an unborrowed request and returns its queue slot and continuation.
void loom_serve_text_pending_cancel(loom_serve_text_service_t* service,
                                    iree_host_size_t index);

// Cancels disconnected peers while preserving the current CPU/device loan.
void loom_serve_text_pending_cancel_failed(loom_serve_text_service_t* service,
                                           bool* out_progress);

// Captures pending dead-page releases without waiting on model execution.
// Called after completed logical ownership is published, once the next epoch's
// accepted allocations are ready or no foreground work remains.
iree_status_t loom_serve_text_submit_reclaim(loom_serve_text_service_t* service,
                                             bool* out_progress);

// Publishes completed independent reclaim after CPU borrowers return. Disjoint
// GPU work need not complete before this collection.
iree_status_t loom_serve_text_collect_reclaim(
    loom_serve_text_service_t* service, bool* out_progress);

// Submits exclusive compaction under pressure at a completed model boundary.
iree_status_t loom_serve_text_submit_trim(loom_serve_text_service_t* service);

// Advances completed maintenance and publishes its final storage counters.
iree_status_t loom_serve_text_complete_trim(loom_serve_text_service_t* service);

// Whether idle-history release still requires native state maintenance.
bool loom_serve_text_cache_reclaim_pending(void* self);

// Reclaims one unborrowed idle history on shared residency pressure.
bool loom_serve_text_cache_reclaim_request(void* self);

// Projects retained native state using the same eligibility as reclamation.
// Explicit endpoints and currently borrowed state remain protected.
iree_status_t loom_serve_text_cache_forecast(
    void* self, const loom_runtime_residency_forecast_t* request,
    loom_runtime_residency_projection_t* out_projection);

// Lends an idle row to CPU preparation for the selected admission candidate.
bool loom_serve_text_begin_preparation(loom_serve_text_service_t* service);

// Publishes an outgoing row's cache endpoint after successful readiness.
void loom_serve_text_complete_retention(loom_serve_text_service_t* service);

// On a clean stop, parks the idle histories still in device memory, so that
// stopping writes them to disk with the rest: first those in the detached
// cache, then those left in their execution rows. Starts one batch and reports
// it in out_parking; false once nothing idle is left to park.
iree_status_t loom_serve_text_park_for_stop(loom_serve_text_service_t* service,
                                            bool* out_parking);

// Joins CPU input preparation; request errors remain local to its receipt.
iree_status_t loom_serve_text_complete_preparation(
    loom_serve_text_service_t* service, loom_runtime_service_flags_t flags,
    iree_status_t task_status, iree_status_t rejection);

// Completes native state admission and transfers the request into its row.
iree_status_t loom_serve_text_complete_reservation(
    loom_serve_text_service_t* service, loom_runtime_service_flags_t flags);

// Follows a decision of the ring, whichever shard took it. One this shard
// cannot follow yet is owed and followed before anything else; one a shard
// with nothing in flight still cannot follow fails the ring rather than leave
// its cards holding different histories. out_acted reports submitted work.
iree_status_t loom_serve_text_follow(
    loom_serve_text_service_t* service,
    const loom_serve_text_session_cache_entry_t* protected_entry,
    const loom_serve_text_shard_decision_t* decision, bool* out_acted);

// Proposes one ring decision of kind for the history name.
void loom_serve_text_propose_one(char kind, const char* name,
                                 loom_serve_text_shard_decision_t* out);

// Admits ready text work or protects media consumers without worker waits.
iree_status_t loom_serve_text_admit_pending(loom_serve_text_service_t* service,
                                            loom_runtime_service_flags_t flags,
                                            bool allow_preparation);

// Reports whether an admitted ring row may enter a packet: every shard has
// recorded where it starts the request and this shard starts where they all
// do, or at the first token. A shard that starts elsewhere queues the request
// again to start from the first token.
iree_status_t loom_serve_text_ring_settle_start(
    loom_serve_text_service_t* service, loom_serve_text_session_t* session,
    bool* out_settled);

// Reads every shard's start record of a ring request this shard drops before
// settling it, so the records are freed.
void loom_serve_text_ring_forget_start(
    loom_serve_text_service_t* service,
    loom_serve_text_shard_sequence_t sequence);

// Transfers a validated receipt into a stable queue slot. Preparation begins
// when the service owner advances, independently of request arrival.
// A nonzero ring_sequence is a request that already belongs to a ring, which is
// the mirrored copy a sibling shard placed here. Zero means this shard accepted
// it from a client, and for a sharded deployment this call then mints the ring
// identity and fans the request out itself (see patch 07).
void loom_serve_text_pending_push(
    loom_serve_text_service_t* service, loom_serve_text_consumer_t consumer,
    loom_serve_text_protocol_t protocol, iree_string_view_t body,
    iree_string_view_t name, loom_serve_text_checkpoint_entry_t* checkpoint,
    const loom_serve_text_sequence_t* sequence,
    loom_serve_text_shard_sequence_t ring_sequence,
    loom_serve_text_receipt_t receipt);

// Gathers a bounded observed queue window without changing text admission
// order.
iree_status_t loom_serve_text_media_lookahead(
    loom_serve_text_service_t* service, bool* out_progress);

// Places an equivalent request on every OTHER shard of this service's ring and
// returns the ring-wide sequence that identifies the logical request. Zero, and
// a no-op, outside a ring.
//
// All or nothing: a failure means no row was claimed anywhere and the caller
// must reject its own request. That includes a named checkpoint that any shard
// lacks or cannot read back. Admitting a request the ring only partly holds
// would put one card's packet out of step with its peers', which is the
// condition that makes the peer reduce sum two different requests.
//
// DEFERRED places nothing: some shard's snapshot of the checkpoint, or of the
// parked history the request continues, is still being read from its spill
// file. The caller holds its request and asks again
// after the spill store wakes the owner.
// Starts reading back the parked history |name| continues, without waiting.
// Returns DEFERRED until it is resident; a failed read is returned once.
iree_status_t loom_serve_text_session_verify(loom_serve_text_service_t* service,
                                             iree_string_view_t name);

iree_status_t loom_serve_text_shard_fan_out(
    loom_serve_text_service_t* service, iree_string_view_t body,
    iree_string_view_t name, iree_string_view_t checkpoint,
    loom_serve_text_shard_sequence_t* out_sequence);

#endif  // LOOM_SERVE_SERVICE_TEXT_REQUEST_ADMISSION_H_
