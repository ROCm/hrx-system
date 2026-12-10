// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_PREEMPTION_H_
#define LOOM_SERVE_SERVICE_TEXT_PREEMPTION_H_

#include "loom/serve/service/text/service_owner.h"

// Suspension of running requests: when a queued request needs K/V space that
// parking idle histories cannot free, the youngest running requests move their
// K/V out of device memory into the spill store and resume later, in request
// order. On a ring every shard drops a suspended row from the same packet and
// holds the same rows resident; see suspend in shard.h.

// Whether the request no longer runs in packets: draining, suspended or
// resuming.
bool loom_serve_text_preemption_is_parked(
    const loom_serve_text_session_t* session);

// Whether the request was resumed on a ring and is not yet placed again.
bool loom_serve_text_preemption_is_unplaced(
    const loom_serve_text_session_t* session);

// Whether the request holds K/V in device memory and will run again without a
// resume: anything but suspended.
bool loom_serve_text_preemption_is_active(
    const loom_serve_text_session_t* session);

// Advances the request's suspension as its next packet is planned, and reports
// whether it must stay out of that packet.
bool loom_serve_text_preemption_holds(loom_serve_text_service_t* service,
                                      loom_serve_text_session_t* session,
                                      bool* out_progress);

// Holds a resumed ring row out of packets until the ring has shown it
// unplaced and then placed again, given the rows placed as of the last pass.
void loom_serve_text_preemption_withhold(loom_serve_text_service_t* service,
                                         uint64_t placed,
                                         loom_serve_ready_span_t* ready);

// Starts suspending a draining request once no work of it is in flight.
iree_status_t loom_serve_text_preemption_apply(
    loom_serve_text_service_t* service, bool* out_progress);

// Completes the suspension or restore whose device work the owner awaited.
void loom_serve_text_preemption_complete_suspend(
    loom_serve_text_service_t* service);
void loom_serve_text_preemption_complete_restore(
    loom_serve_text_service_t* service);

// Resumes the oldest suspended request whose beneficiary is admitted or gone,
// unless an older request is queued. out_blocked reports that it goes before
// every queued request and has not resumed yet.
iree_status_t loom_serve_text_preemption_resume(
    loom_serve_text_service_t* service, bool* out_blocked);

// Completes the resume whose reservation the owner awaited.
void loom_serve_text_preemption_complete_resume(
    loom_serve_text_service_t* service);

// Fills service->preemption.held with what catch_up in shard.h must skip and
// returns the count: every queued request, and the resume rounds of every
// running request whose suspension this shard has not resumed from or may not
// have seen yet. A shard catches up a resume's rounds once past it.
iree_host_size_t loom_serve_text_preemption_held(
    loom_serve_text_service_t* service);

// Suspends the youngest running requests that make room for a queued request
// denied K/V capacity, given the room it needs. out_suspending reports a
// suspension the request should wait for.
iree_status_t loom_serve_text_preemption_make_room(
    loom_serve_text_service_t* service,
    loom_serve_text_pending_request_t* pending,
    const loom_serve_text_session_t* selected,
    loom_serve_text_reserve_mode_t mode, iree_host_size_t extent,
    bool* out_suspending);

// Suspends, through the ring's table, the running requests a ring decision for
// |beneficiary| names. Reports whether it named any.
bool loom_serve_text_preemption_apply_decision(
    loom_serve_text_service_t* service,
    loom_serve_text_shard_sequence_t beneficiary,
    const loom_serve_text_shard_decision_t* decision);

#endif  // LOOM_SERVE_SERVICE_TEXT_PREEMPTION_H_
