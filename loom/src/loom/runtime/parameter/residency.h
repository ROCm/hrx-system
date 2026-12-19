// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_PARAMETER_RESIDENCY_H_
#define LOOM_RUNTIME_PARAMETER_RESIDENCY_H_

#include "loom/runtime/execution/execution.h"
#include "loom/runtime/execution/workspace.h"
#include "loom/runtime/parameter/weights.h"

#ifdef __cplusplus
extern "C" {
#endif

// Single-host-owner admission of registered working sets and parameter LRU
// policy. Mutable state remains model-owned; optional idle-cache owners can
// schedule reclamation when idle parameters alone cannot meet pressure and
// pinned parameters do not already make the request impossible. The common
// physical pool invokes this policy during both parameter activation and
// mutable-state growth.
typedef struct loom_runtime_residency_cache_t loom_runtime_residency_cache_t;
typedef struct loom_runtime_residency_group_t loom_runtime_residency_group_t;
typedef struct loom_runtime_residency_t loom_runtime_residency_t;
typedef struct loom_runtime_residency_output_t loom_runtime_residency_output_t;

// Borrows pool, its optional shared workspace, and permanent virtual source.
// The permanent source's protected backing cannot be evicted as model history.
// NULL permanent_source means no such backing competes in this budget. NULL
// pool supports fixed-backed consumers but cannot reclaim their storage.
// Installs the pool's sole pressure policy; idle workspace backing is reclaimed
// before model data.
iree_status_t loom_runtime_residency_cache_allocate(
    loom_runtime_memory_pool_t* pool, loom_runtime_workspace_t* workspace,
    iree_hal_pool_t* permanent_source, iree_allocator_t host_allocator,
    loom_runtime_residency_cache_t** out_cache);

// All residencies, groups, and downstream output views must have retired.
// Removes pressure policy.
void loom_runtime_residency_cache_free(loom_runtime_residency_cache_t* cache);

// Acquires permanent roots on the cache's elastic source without activating
// parameters. Existing consumers retain their workspace peaks. The owner
// advances the returned acquisition and those consumers on capacity wakes.
iree_status_t loom_runtime_residency_acquire_storage(
    loom_runtime_residency_cache_t* cache,
    loom_runtime_retirement_t* retirement, loom_runtime_storage_batch_t batch,
    loom_runtime_storage_acquisition_t** out_acquisition);

// Attempts optional replacement while the old model remains runnable.
// Protects its parameters and workspace without activating them or evicting
// peers. A capacity miss leaves no acquisition and returns false. A native
// failure remains an error. An admitted edit joins through ordinary advance.
iree_status_t loom_runtime_residency_try_grow_storage(
    loom_runtime_residency_t* residency, loom_runtime_retirement_t* retirement,
    loom_runtime_storage_batch_t batch, bool* out_admitted,
    loom_runtime_storage_acquisition_t** out_acquisition);

// No registered models, parameter banks, or downstream outputs still borrow
// this owner. Called on the serialized owner; NULL is empty. This is a lifetime
// query, not an admission or native allocation-availability query.
bool loom_runtime_residency_cache_is_empty(
    loom_runtime_residency_cache_t* cache);

// Capacity release and admission priority changes wake the serialized owner.
// Detachment joins callback access; observers never wait or reenter the cache.
void loom_runtime_residency_cache_set_observer(
    loom_runtime_residency_cache_t* cache,
    loom_runtime_wake_callback_t observer);

// Accepted outputs still borrow this cache, independently of producer model
// removal or failed readiness. Final credit retirement wakes the owner.
bool loom_runtime_residency_cache_is_pending(
    loom_runtime_residency_cache_t* cache);

// Collects completed staging credit and parameter releases on the serialized
// owner without starting new work. Call on native-capacity wakes before
// advancing services. Native release failure propagates for ordinary draining;
// activation failure remains on its consuming execution and retains credit.
// With no pending activation or release this is constant-time.
iree_status_t loom_runtime_residency_cache_query_status(
    loom_runtime_residency_cache_t* cache);

// Best-effort trim toward target_bytes of committed plus pending pool backing.
// Pinned parameters and model-owned mutable state survive. Pool statistics
// report completed and releasing extents; only real platform failures return a
// failing status. Native release does not block the owner or grant capacity
// early.
iree_status_t loom_runtime_residency_cache_trim(
    loom_runtime_residency_cache_t* cache, uint64_t target_bytes);

// Schedules release of active, unpinned parameters idle for at least timeout
// nanoseconds. The caller supplies a positive timeout and its current time.
// Reports whether an eligible entry still awaits expiry. Active invocations,
// explicit pins, fixed backing, and model-owned history are untouched. Reads
// and repeated maintenance do not refresh age. Accepted releases finish through
// query_status and the shared capacity wake, without polling or blocking here.
iree_status_t loom_runtime_residency_cache_trim_idle(
    loom_runtime_residency_cache_t* cache, iree_time_t now,
    iree_duration_t timeout, bool* out_pending);

// Registers one independently evictable group of immutable weight plans.
// Copies the pointer array, not the plans. Plans belong to this cache's
// physical pool, are initially inactive, belong exclusively to this group, and
// outlive it. Multiple invocation residencies may borrow the same group. All
// cache, group, and residency operations share one serialized host owner.
iree_status_t loom_runtime_residency_group_allocate(
    loom_runtime_residency_cache_t* cache, iree_host_size_t weight_count,
    loom_runtime_weights_t* const* weights, iree_allocator_t host_allocator,
    loom_runtime_residency_group_t** out_group);

// Unregisters after every borrowing residency is destroyed and accepted weight
// operations have retired. Does not destroy borrowed plans. NULL is accepted.
void loom_runtime_residency_group_free(loom_runtime_residency_group_t* group);

// Storage and loading activity owned by the immutable parameter group,
// independent of invocation admission. Valid during source preparation and
// failed-load retirement. NULL reports zero before group registration.
loom_runtime_storage_usage_t loom_runtime_residency_group_statistics(
    const loom_runtime_residency_group_t* group);
loom_runtime_parameter_activity_t loom_runtime_residency_group_activity(
    const loom_runtime_residency_group_t* group);

// Bank-owner retention, independent of invocation residency lifetimes. Applies
// to current and future activations without loading; destruction drops policy.
void loom_runtime_residency_group_set_pinned(
    loom_runtime_residency_group_t* group, bool pinned);
bool loom_runtime_residency_group_is_pinned(
    const loom_runtime_residency_group_t* group);

// Owner-side release of an unpinned elastic group. The caller excludes new
// admission and has checked the complete set before releasing its first group.
// Repeated calls collect accepted release; native failures preserve ownership.
iree_status_t loom_runtime_residency_group_deactivate(
    loom_runtime_residency_group_t* group, bool* out_complete);

// Registers one invocation/cohort working set of distinct groups in this cache.
// Copies the pointer array; groups outlive the residency. Borrows execution for
// readiness import and synchronous outer-thread error retirement, never waiting
// on unrelated consumer timelines. Parameters and their concurrent activation
// staging must fit the pool budget independent of current usage; impossible
// sets fail before admission. Weight source preparation precedes registration.
// A shared group contributes physical storage once regardless of its borrowers.
iree_status_t loom_runtime_residency_allocate(
    loom_runtime_residency_cache_t* cache, loom_runtime_execution_t* execution,
    iree_host_size_t group_count, loom_runtime_residency_group_t* const* groups,
    iree_allocator_t host_allocator, loom_runtime_residency_t** out_residency);

// Unregisters after all consumers have retired, including failed operations.
// Terminal teardown may remove pins whose failed work has now actually retired.
// Does not destroy borrowed plans or their backing. NULL is accepted.
void loom_runtime_residency_free(loom_runtime_residency_t* residency);

// Registers the actual queue transaction and overlapping command scratch.
// The plan is borrowed only during the call. Escaping outputs are charged
// until the last consumer retires. Activation and execution share a peak.
// A live row may replace private command requirements between invocations.
// Any increase must fit beside accepted peers and state without eviction.
// Failure leaves the old bounds intact. A transaction with escaping outputs
// is replaced only between producers when the residency has no pins.
iree_status_t loom_runtime_residency_prepare_invocation(
    loom_runtime_residency_t* residency, loom_runtime_workspace_plan_t plan);

// Returns an owned output view and its borrowed credit. The producer's pin
// and the final view retirement must both complete before credit returns.
// The view retains neither the producer model nor its parameter groups.
// Without elastic admission the view retains the input and credit is NULL.
iree_status_t loom_runtime_residency_track_output(
    loom_runtime_residency_t* residency, iree_hal_buffer_t* buffer,
    iree_hal_buffer_t** out_view, loom_runtime_residency_output_t** out_credit);

// A pending admission requires the view to remain live. While any such
// borrower exists, even retiring every independent capture cannot free it.
// Pair on the serialized owner while retaining the view. NULL is inert.
void loom_runtime_residency_output_hold(
    loom_runtime_residency_output_t* output);
void loom_runtime_residency_output_unhold(
    loom_runtime_residency_output_t* output);

// Physical parameter footprint plus concurrent activation lanes. The source
// plans are already prepared; this neither activates nor pins them. Shared
// groups count once in this residency, not across independent callers.
uint64_t loom_runtime_residency_activation_footprint(
    const loom_runtime_residency_t* residency);

// Borrowed admission/LRU owner, outliving this registration. Equal cache
// identities share pressure; activity in another cache cannot release it.
loom_runtime_residency_cache_t* loom_runtime_residency_cache(
    const loom_runtime_residency_t* residency);

// Sets persistent parameter retention independently of operation-owned pins.
// Applies to current and subsequent activations without loading or unloading.
// Unpinning restores eviction eligibility only after all accepted consumers
// retire. Mutable state and its reclamation policy remain independent. Called
// on the serialized owner; destruction discards this policy with the residency.
void loom_runtime_residency_set_pinned(loom_runtime_residency_t* residency,
                                       bool pinned);

// Whether this working set owns a consumer or persistent retention pin.
// Read on the serialized owner; this does not acquire or release protection.
bool loom_runtime_residency_is_pinned(
    const loom_runtime_residency_t* residency);

// Whether any borrower protects weights that deactivation would release.
// A pin acquired after a group's release started cannot cancel that release.
bool loom_runtime_residency_release_blocked(
    const loom_runtime_residency_t* residency);

// Cold projection of one model's state after eligible histories retire.
typedef struct loom_runtime_residency_projection_t {
  // Actual committed plus pending state already included in the pool ledger.
  uint64_t resident_bytes;
  // Necessary remaining backing, including a supplied incoming request. This
  // is a lower bound permitting legal reuse/relocation, never an admission.
  uint64_t minimum_bytes;
} loom_runtime_residency_projection_t;

// Caller-owned request projection, borrowed for one serialized admission.
// The service temporarily identifies eligible history before invoking it.
typedef struct loom_runtime_residency_forecast_t {
  // Borrowed caller context owning the prepared request.
  void* self;
  // Complete shared input bound with this request and all admitted peers.
  // Zero preserves the installed bound. Admission charges the input before
  // the registered commands and installs it only on success.
  iree_hal_pool_reservation_request_t input;
  // Reads source-owned logical requirements without changing their plan.
  // May allocate temporary host scratch; failure preserves every history.
  iree_status_t (*query)(void* self,
                         loom_runtime_residency_projection_t* out_projection);
} loom_runtime_residency_forecast_t;

// Optional model-owned idle history, distinct from parameter pinning. Callbacks
// run on the shared host owner inside a physical-capacity request. They never
// submit device work, wait, or recurse into admission. Release/readiness do not
// allocate; a cold forecast may allocate temporary host scratch. The owner
// excludes live CPU/device borrowers and protects explicit retained endpoints.
typedef struct loom_runtime_residency_reclaimer_t {
  // Borrowed owner, alive until this registration removes the callbacks.
  void* self;
  // Releases one eligible logical owner and schedules its normal maintenance
  // turn. True promises eventual progress through that owner's wake/retirement
  // path; false means no eligible owner can currently be released.
  bool (*request)(void* self);
  // Whether requested or ordinary maintenance can still release backing.
  // Completion/cancellation clears this through the same serialized owner.
  bool (*is_pending)(void* self);
  // Projects this owner's state after all eligible histories retire. A supplied
  // request belongs to this registration and includes its new demand. Owners
  // in one cache report disjoint state. Unknown state remains protected.
  iree_status_t (*forecast)(
      void* self, const loom_runtime_residency_forecast_t* request,
      loom_runtime_residency_projection_t* out_projection);
} loom_runtime_residency_reclaimer_t;

// Installs/removes borrowed callbacks on the serialized owner. An empty value
// removes them before service destruction; it never cancels accepted work.
void loom_runtime_residency_set_reclaimer(
    loom_runtime_residency_t* residency,
    loom_runtime_residency_reclaimer_t reclaimer);

// Cold capacity-denial query. Pending cache retirement is actual scheduled
// work, so callers defer rather than reject while it can release backing.
// Queued inference alone is not pending reclamation.
bool loom_runtime_residency_cache_is_reclaiming(
    const loom_runtime_residency_cache_t* cache);

typedef enum loom_runtime_residency_admission_e {
  // The working set cannot currently fit and has no eligible independent
  // release to wait for. No pin or partial load is owned. Logical state and
  // nested consumers within this residency remain the caller's responsibility.
  LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY = 0,
  // An older waiter has priority, or accepted consumers/output/reclamation in
  // this cache can release capacity and wake the owner. An already-delivered
  // wake still requires another admission turn. Queued demand alone cannot
  // make progress; persistent parameter retention is not an accepted consumer.
  LOOM_RUNTIME_RESIDENCY_ADMISSION_DEFERRED,
  // One pin protects enqueued activation and subsequent consuming work.
  LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED,
} loom_runtime_residency_admission_t;

// Pins every group before admission/loading. Already active groups need no I/O;
// each execution imports their readiness once per activation. Enqueues loading
// before consumption without waiting on device or I/O completion. ACQUIRED
// owns one pin, released only after activation and consuming work retire (or
// after activation if the caller relinquishes explicit retention). CAPACITY or
// DEFERRED owns no pin and submits no partial parameter load. Real loading
// failures are terminal and preserve protection until residency destruction.
// Accepted-work schedulers consume the explicit result without joining the
// new-work admission FIFO.
iree_status_t loom_runtime_residency_try_acquire(
    loom_runtime_residency_t* residency,
    loom_runtime_residency_admission_t* out_admission);

// Acquires one epoch and returns the workspace its subsequent state growth
// must protect in the same owner turn. Optional input precedes and overlaps
// commands, preserving any larger bound for later publications. Optional
// capture follows scratch retirement and is the only escaping output. Pass
// the same requests to alloca and publish a capture with track_output.
// Refusal preserves all enclosing pins and bounds.
iree_status_t loom_runtime_residency_try_acquire_epoch(
    loom_runtime_residency_t* residency,
    const iree_hal_pool_reservation_request_t* input,
    const iree_hal_pool_reservation_request_t* capture,
    loom_runtime_residency_admission_t* out_admission,
    loom_runtime_memory_headroom_t* out_workspace);

// Ends an ordered capture before releasing the producer pin. Any enclosing
// state pins remain independent of the escaping view. Inert for host capture.
void loom_runtime_residency_release_capture(
    loom_runtime_residency_t* residency);

// New-work admission with one outstanding interest per residency. An actual
// capacity denial starts a FIFO; subsequent weighted admissions join it, even
// for an already-active model. Accepted work uses acquire/try_acquire directly
// so nested execution pins never wait behind the work they must unblock.
// Parameter-free working sets bypass weight pressure. Acquiring parameters
// preserves an existing interest: model-owned state may still need capacity.
// The caller withdraws it with cancel_admission only after the complete
// request/cohort is admitted or abandoned. All calls share the cache's
// serialized owner. No callback or task waits are installed.
iree_status_t loom_runtime_residency_try_admit(
    loom_runtime_residency_t* residency,
    loom_runtime_residency_admission_t* out_admission);

// Admits parameters and the caller's complete mutable-state range union before
// submitting either. Ranges belong to this residency's physical owner and
// their logical borrowers exclude policy reclamation for the call. Denial
// retains neither a parameter pin nor new backing; FIFO interest remains.
// Success owns a parameter pin and publishes state backing on readiness/value,
// independently of parameter loading on the execution timeline. The caller
// owns the returned operation through actual native retirement, including
// terminal activation failure. A fixed-backed caller supplies no ranges or
// readiness. An optional source forecast includes the complete incoming state
// and legal placement changes after denial; NULL retains exact-range demand.
// The logical projection callback runs only under pressure. On success a
// nonempty input replaces the protected bound for the shared packet.
iree_status_t loom_runtime_residency_try_admit_state(
    loom_runtime_residency_t* residency, iree_host_size_t range_count,
    const loom_runtime_memory_range_t* ranges,
    const loom_runtime_residency_forecast_t* forecast,
    iree_hal_semaphore_t* readiness, uint64_t value,
    loom_runtime_residency_admission_t* out_admission,
    loom_runtime_memory_operation_t** out_operation);

// Releases the shared input bound after its last consumer has retired.
void loom_runtime_residency_release_input(loom_runtime_residency_t* residency);

// Withdraws this model's pending admission, without changing any owned pin or
// queued device work. Idempotent; called on the owner when its prepared request
// is fully admitted, cancelled, or rejected. A later request joins behind
// surviving interests. Withdrawing the head wakes its successor. Parameter
// readiness alone does not end a turn still waiting for mutable-state
// capacity.
void loom_runtime_residency_cancel_admission(
    loom_runtime_residency_t* residency);

// Invocation admission: capacity denial is an execution error. Like
// try_acquire this only enqueues activation and does not wait for readiness.
// New-work schedulers use try_admit; accepted consumers use acquire directly.
iree_status_t loom_runtime_residency_acquire(
    loom_runtime_residency_t* residency);

// Synchronous outer-thread invocation admission and readiness join. Waits for
// already-accepted native capacity operations before retrying admission. Live
// pins and model-owned history needing scheduler progress still deny capacity.
// Success owns one pin; activation failure preserves it until teardown. Shared
// task schedulers use try_admit/acquire and never call this function.
iree_status_t loom_runtime_residency_acquire_wait(
    loom_runtime_residency_t* residency);

// Cold outer-thread activation join for a pinned working set. Task services
// consume the model timeline asynchronously. Failure preserves the pin until
// teardown.
iree_status_t loom_runtime_residency_await(loom_runtime_residency_t* residency);

// Captures the borrowed execution frontier after accepted activation. A caller
// owning a pin may join this through a proactor instead of blocking in await.
// The residency and its execution must outlive that asynchronous wait.
loom_runtime_execution_frontier_t loom_runtime_residency_frontier(
    const loom_runtime_residency_t* residency);

// Releases one owned pin after consumption has retired. Wakes queued admission
// through the cache observer. No allocation or wait.
void loom_runtime_residency_release(loom_runtime_residency_t* residency);

// Completes a synchronous model call holding one acquired pin. Success already
// includes retirement and only releases the pin. Error cleanup joins execution
// before releasing; failed readiness preserves the pin until terminal teardown.
// Takes ownership of status and returns it joined with cleanup failure.
iree_status_t loom_runtime_residency_finish(loom_runtime_residency_t* residency,
                                            iree_status_t status);

// Synchronous outer-thread warmup without retaining a pin across calls. The
// next pressure event may evict it.
iree_status_t loom_runtime_residency_activate(
    loom_runtime_residency_t* residency);

// Starts/advances asynchronous release after consumers retire. New requests
// cannot reactivate this residency until native release completes. Rejects
// pinned/fixed backing before submission; pinning cannot cancel accepted
// release. The pool owner receives completion wakes; true joins all native
// release work.
iree_status_t loom_runtime_residency_deactivate(
    loom_runtime_residency_t* residency, bool* out_complete);

// Combined accounting for this working set. Shared groups appear in each
// borrower's snapshot; summing borrower snapshots is not physical accounting.
// Independent group peaks cannot establish a simultaneous working-set peak.
loom_runtime_storage_usage_t loom_runtime_residency_statistics(
    const loom_runtime_residency_t* residency);

// Copies cumulative submission counters across every registered weight plan.
// Called on the shared activation owner; no plan is activated or retained.
loom_runtime_parameter_activity_t loom_runtime_residency_activity(
    const loom_runtime_residency_t* residency);

// Inspects immutable weight producers on the serialized owner after an
// execution failure. Returns an owned activation failure, or OK when none
// has been published. Neither starts nor waits for any operation.
iree_status_t loom_runtime_residency_query_activation_status(
    const loom_runtime_residency_t* residency);

// Copied on the serialized owner. Active means activation was enqueued, not
// that its device timeline has completed. Fixed backing has no virtual-pool
// accounting; its zero memory fields do not describe actual physical usage.
typedef struct loom_runtime_residency_snapshot_t {
  // This execution imported readiness for every group's current activation.
  bool active;
  // Physical parameter backing can be reclaimed without destroying the model.
  bool elastic;
  // A local or shared pin prevents starting a weight release on this set.
  bool release_blocked;
  // Accepted-consumer and explicit-retention pins, excluding persistent policy.
  iree_host_size_t pin_count;
  // New-work FIFO turns, including joint parameter/state admission retries;
  // not total request queue latency or execution duration.
  struct {
    // One new-work interest is waiting for parameter admission.
    bool waiting;
    // Distinct wait episodes; retries of the same interest do not count again.
    uint64_t count;
    // Total nanoseconds waiting, including cancelled and currently open waits.
    uint64_t duration_ns;
    // Nanoseconds in the current wait, or zero when not waiting.
    uint64_t age_ns;
  } admission;
  // Parameter-only virtual accounting, available only with elastic backing.
  loom_runtime_storage_usage_t memory;
  // Fixed device-visible host parameter bytes held until unregistration.
  uint64_t host_bytes;
  // Cumulative activation and preparation work, independent of current backing.
  loom_runtime_parameter_activity_t activity;
} loom_runtime_residency_snapshot_t;

// Copies current ownership and cumulative work without advancing admission or
// retaining parameters. Reads the clock only while an admission wait is open.
loom_runtime_residency_snapshot_t loom_runtime_residency_snapshot(
    const loom_runtime_residency_t* residency);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_PARAMETER_RESIDENCY_H_
