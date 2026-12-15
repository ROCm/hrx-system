// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_SERVICE_H_
#define LOOM_SERVE_SERVICE_TEXT_SERVICE_H_

#include "loom/runtime/storage/spill_policy.h"
#include "loom/serve/service/service.h"
#include "loom/serve/service/text/checkpoint_control.h"
#include "loom/serve/service/text/model.h"
#include "loom/serve/service/text/shard.h"
#include "loom/serve/service/text/stream.h"
#include "loom/service/finite/component.h"
#include "loom/service/text/schedule.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_serve_text_service_options_t {
  // Borrowed deployment route name, outliving the service. Source identity and
  // chat policy remain owned by the model, independently of this route name.
  iree_string_view_t name;
  // Optional borrowed image component, outliving this service. Text creation,
  // activation and ordinary requests do not start its preparation. Accepted
  // preparation is advanced/joined by the service's serialized owner.
  loom_service_finite_component_t* image;
  // Initial resident capacity, matching the model at service creation. The
  // directory grows as requests arrive; memory credit gates active requests.
  iree_host_size_t row_count;
  // Maximum resident owners, including preparation and output borrowers.
  // Zero imposes no count limit. A nonzero limit must cover initial row_count.
  iree_host_size_t max_sessions;
  // Maximum known input tokens admitted from one row in an epoch.
  iree_host_size_t chunk_size;
  // Output bound when a request omits max_tokens.
  iree_host_size_t default_max_tokens;
  // Positive bound on claimed requests waiting without a model row.
  iree_host_size_t pending_capacity;
  // Maximum cached executable choices, including the original and pending
  // compilation attempts. Zero disables native reconfiguration.
  iree_host_size_t variant_capacity;
  // Successful overtakes permitted per blocked oldest request. Zero is FIFO;
  // deployment configuration defaults to one execution-row cohort.
  iree_host_size_t admission_overtakes;
  // Detached idle endpoints retained beyond execution rows; zero disables.
  // The model reserves this many plus one exchange endpoint in addition to
  // explicit pin capacity. Automatic entries yield to admission pressure.
  iree_host_size_t session_cache_capacity;
  // Exact intermediate token prefixes shared across sessions; zero disables.
  // Native endpoints are reserved separately from idle histories/explicit pins.
  iree_host_size_t prefix_cache_capacity;
  // Soft target for one contended scheduling turn in nanoseconds. Zero keeps
  // exact wide scheduling. An indivisible turn may exceed this target.
  iree_duration_t scheduling_quantum;
  // Tunables of the size-aware choice of which idle detached histories to park
  // under pool pressure and whether to wake or recompute a parked one, or NULL
  // for the policy defaults. Borrowed only during creation. Inert unless the
  // model parks into a snapshot store on elastic backing, and always inert on a
  // shard of a ring, whose peers would park different histories.
  const loom_runtime_spill_policy_options_t* spill_policy;
  const loom_runtime_spill_estimates_t* spill_estimates;
  // Reporting interval in nanoseconds; zero disables periodic heartbeats.
  iree_duration_t heartbeat_interval;
  // Execution choice; the planner and HTTP lifecycle are shared by all modes.
  loom_service_text_schedule_mode_t schedule_mode;
  // Whether prompt and decode inputs may share an epoch, independent of math.
  loom_service_text_packing_mode_t packing_mode;
  // One or two device-fed epochs between transport/admission observations.
  // Two requires drafting; output credit and speculative residency cover both.
  iree_host_size_t continuation_epochs;
  // This deployment's membership in a tensor-parallel ring, or a zeroed value
  // for a whole-model deployment.
  //
  // A ring's shards reduce partials by packet position with no identity tag, so
  // one logical request has to occupy one row index on every card. Row
  // selection is otherwise per-deployment LRU over arrival order, and two
  // endpoints receiving the same four requests in different orders choose
  // different permutations. This is how a shard reaches the authority that
  // assigns the position instead of guessing it.
  loom_serve_text_shard_t shard;
} loom_serve_text_service_options_t;

typedef struct loom_serve_text_service_t loom_serve_text_service_t;

// Creates host session/admission state around a borrowed model. CPU work shares
// the host executor; reporting shares its proactor. No per-model thread is
// created. Initial capacity matches the model; subsequent growth retains the
// same programs and parameters. Calls use its one serialized host owner.
// A non-null stream lends registration history through destruction; NULL
// creates a service-owned history for a borrowed single-model deployment.
iree_status_t loom_serve_text_service_allocate(
    loom_serve_text_model_t* model,
    const loom_serve_text_service_options_t* options,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_text_service_t** out_service);

// Enqueues native chat on the same serialized owner and bounded arrival queue
// as HTTP. Success with a stream moves request and resolves its selectors.
// A full queue returns OK with no stream. Pressure and failure leave request
// untouched and do not count a receipt. The caller advances the service to
// start validation on a shared CPU task and subsequent model execution.
// The caller owns the handle until close.
iree_status_t loom_serve_text_service_try_open(
    loom_serve_text_service_t* service, loom_serve_text_request_t* request,
    loom_serve_text_stream_t** out_stream);

// Enqueues one native checkpoint control beside the generation queue. A full
// control slot returns OK/NULL without counting a receipt. Acceptance copies
// validated identifiers; source lookup and native state changes occur only at
// an unborrowed model boundary. The caller owns its detached result until
// close.
iree_status_t loom_serve_text_service_try_open_checkpoint(
    loom_serve_text_service_t* service,
    const loom_serve_text_checkpoint_request_t* request,
    loom_serve_text_checkpoint_control_t** out_control);

// Whether try_open_mirror would accept the same arguments, without queueing
// anything. A named checkpoint must be present and its host snapshot readable,
// so a ring can refuse a wake that any one shard could not complete before any
// shard holds the request.
iree_status_t loom_serve_text_service_check_mirror(
    loom_serve_text_service_t* service, iree_string_view_t name,
    iree_string_view_t checkpoint);

// Queues a peer shard's copy of a logical request this service did not accept.
//
// Called by the ring on behalf of the shard that did accept it, on the one
// serialized owner that advances both services, so this only pushes onto the
// arrival queue and never advances anything. Returning OK guarantees the
// request is queued. Unlike try_open it reports queue pressure as an error
// rather than as OK/NULL: a ring admits a request on every card or on none,
// and the accepting shard has to be able to reject rather than compute a
// partial ring.
iree_status_t loom_serve_text_service_try_open_mirror(
    loom_serve_text_service_t* service,
    loom_serve_text_shard_sequence_t sequence, iree_string_view_t body,
    iree_string_view_t name, iree_string_view_t checkpoint);

// Returns borrowed callbacks for the shared owner loop. HTTP and native
// admission preserve model-local sessions/checkpoints. Each epoch gathers
// credited ready rows, executes their known/verifier spans asynchronously and
// commits outputs after readiness
// before reusing feedback. Other services can advance while an epoch executes.
// Heartbeats observe a copied snapshot and continue during model waits.
// Admission owns and physically backs the exact completion high-water, private
// recurrent writer and partial-tail COW while pinning required parameters.
// Shared prefixes are counted once. Excess work waits in an arrival-ordered
// bounded queue. admission_overtakes permits fitting tails to pass a blocked
// oldest request; only successful admissions spend its budget. A new arrival
// or cancelled tail never resets it. The bound is on overtakes, not wait time:
// slow output consumers may retain active reservations indefinitely.
// Invalid requests reject before altering retained state and yield to ready
// epochs before preparing another input. Idle cache yields to admission
// pressure, including peer models sharing the physical pool, but explicit pins
// remain protected until deletion. Peer reclamation releases logical ownership
// only at an unborrowed boundary and schedules this model's asynchronous trim.
// Evicted/cancelled rows and unused completion credit trigger physical trim
// outside ordinary decoding. Compaction admits its temporary destination union
// before moving. state_trim events report copy, release
// and maintenance costs separately from model epochs.
// X-Loom-Session selects retained state, not a durable session. Active or
// queued named sessions reject overlapping requests. X-Loom-Checkpoint selects
// an explicit pinned endpoint only after full canonical-history validation.
// With session_cache_capacity, completed named histories detach only when their
// row must be recycled. They resume automatically without a checkpoint header,
// preserving session accounting. LRU eviction yields to the shared pool budget.
// Explicit pins and the current preparation/reservation borrower remain
// protected. With a spill store on elastic backing, pool pressure first parks
// the idle detached histories the size-aware spill policy picks, and a request
// returning to a parked history wakes it unless recomputing is strictly
// cheaper; rows and shards of a ring never park. Image requests retain their
// exact logical text continuation before projection, without activating
// language parameters. The destination row and source history remain protected
// through projection and admission; cancellation returns the prepared plan.
// Other parked inputs retain host tokens; idle history eviction invalidates
// their suffix and requires fresh preparation. Unchanged capacity retries never
// tokenize again. POST/DELETE /v1/checkpoints/NAME pin an idle completed
// X-Loom-Session or release that pin. Deletion refuses while queued requests
// borrow the endpoint. A detached session shares its immutable endpoint with a
// new explicit pin; deleting that pin does not discard automatic or other
// explicit ownership. POST /v1/checkpoints/NAME/suspend explicitly parks the
// pin in DRAM on elastic backing without changing live branches or queued
// identity. Wake admission includes missing prefix pages and preserves the
// selected row until its replacement fits. Host image bytes are reported
// separately from device pages. prefix_cache_capacity enables exact
// consumed-token reuse across fresh named and untagged requests. Natural
// intermediate prefill frontiers cover new branches. Spare records retain
// descendants near the prompt's end. When full, a descendant can replace its
// deepest ancestor only while an earlier matching checkpoint remains. New
// branches use ordinary LRU replacement. Lookup leaves at least one known input
// to establish selection normally. Automatic prefixes yield before idle
// histories under admission pressure, including replaying a selected prefix if
// keeping it prevents admission. On a cold miss, a queued request can follow an
// older runnable prefill to a matching natural frontier. Active rows continue
// under ordinary scheduling. Peer cancellation preserves independently pinned
// endpoints. Capacities match the created model.
//
// HTTP and native acceptance queue demand without starting source work. The
// owner advances the service to start preparation, counting, and checkpoint
// operations.
loom_serve_service_t loom_serve_text_service_interface(
    loom_serve_text_service_t* service);

// Relinquishes the idle projector's model borrow before independent image
// component release. Admission is closed and every request/CPU/device borrower
// has retired. Text model, retained histories, and checkpoints are unchanged;
// the next image demand creates a new projector around the prepared component.
void loom_serve_text_service_release_projector(
    loom_serve_text_service_t* service);

// Relinquishes every accepted consumer receipt after readiness retirement. On
// terminal failure, unresolved device reservations remain pinned for model
// destruction; on ordinary completed-boundary shutdown, unused reservations are
// released. terminal_code is the owner loop's result, including another model's
// failure. The owner has consumed all CPU, device, compiler and heartbeat
// callbacks, including queued selection and timer cancellation receipts, before
// this call. Null is accepted.
// The borrowed model and any HTTP transport both outlive this call. Native
// caller handles retain final results independently of this service.
void loom_serve_text_service_free(loom_serve_text_service_t* service,
                                  iree_status_code_t terminal_code);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_SERVICE_H_
