// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_COMPLETION_H_
#define IREE_HAL_DRIVER_AMD_GPU_COMPLETION_H_

#include "iree/async/frontier.h"
#include "iree/base/internal/atomics.h"
#include "iree/base/threading/notification.h"
#include "iree/base/threading/thread.h"
#include "iree/hal/driver/amd/gpu/context.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef struct iree_hal_amd_gpu_completion_scope_t
    iree_hal_amd_gpu_completion_scope_t;

// Reports the outcome and lifetime of one native queue operation. A failure
// may be reported before retirement: retired=false permits internal failure
// handling but leaves every borrowed resource live. Exactly one retired=true
// callback carries the first failure and ends those borrows after publication
// and all accepted native users have joined. Rejected work can retire
// immediately. A failed device may never prove retirement.
// Callbacks consume status and borrow the completed queue frontier for the
// call. The frontier may be NULL when no native work retired. Calls may run
// before submit returns; the submitter separately joins its borrowed arguments.
typedef struct iree_hal_amd_gpu_retirement_callback_t {
  // Failure notification or final ownership handoff, without an executor hop.
  void (*fn)(void* user_data, iree_status_t status,
             const iree_async_single_frontier_t* frontier, bool retired);
  // Borrowed owner, live until the final callback returns its ownership.
  void* user_data;
} iree_hal_amd_gpu_retirement_callback_t;

// Consumes a non-OK status, keeping the first failure in the zero-initialized
// capture. Each reporter holds a reference. Readers can borrow the immutable
// status until the final owner moves it to the completion signals or callback.
static inline bool iree_hal_amd_gpu_retirement_record_failure(
    iree_atomic_intptr_t* failure_status, iree_status_t status) {
  intptr_t expected = 0;
  if (iree_atomic_compare_exchange_strong(
          failure_status, &expected, (intptr_t)status,
          iree_memory_order_release, iree_memory_order_relaxed)) {
    return true;
  }
  iree_status_free(status);
  return false;
}

// Consumes both statuses when an operation can no longer proceed. A recorded
// dependency failure takes precedence. A terminal queue failure is already
// diagnosed and owns any waits it cancelled to release blocked captures.
// Only a new operation-local failure warrants another driver event.
static inline void iree_hal_amd_gpu_retirement_report_failure(
    iree_hal_amd_gpu_context_t* context, iree_hal_device_t* device,
    iree_atomic_intptr_t* failure_status, iree_status_t queue_status,
    iree_status_t status) {
  if (!iree_status_is_ok(queue_status)) {
    iree_status_free(status);
    iree_hal_amd_gpu_retirement_record_failure(failure_status, queue_status);
  } else if (iree_hal_amd_gpu_retirement_record_failure(failure_status,
                                                        status)) {
    iree_hal_amd_gpu_context_report_status(context, device, status);
  }
}

// Returns an independent result for an observer that can outlive the capture.
static inline iree_status_t iree_hal_amd_gpu_retirement_clone_failure(
    const iree_atomic_intptr_t* failure_status) {
  const iree_status_t failure = (iree_status_t)iree_atomic_load(
      failure_status, iree_memory_order_acquire);
  return iree_status_is_ok(failure) ? iree_ok_status()
                                    : iree_status_clone(failure);
}

// Maximum native-event wait between authoritative completion queries while
// accepted work remains pending. Expiry requests another source drain; it is
// not an execution deadline. An idle device continues to park indefinitely.
enum { IREE_HAL_AMD_GPU_COMPLETION_RECHECK_MILLISECONDS = 5 };

// A coherent host word whose change requests another source drain. The word
// is optional: event-only sources report pending work without an address so
// the worker periodically requeries their authoritative native status instead
// of actively observing memory. Passive publication and notification hints
// are observed only while all pending work is coherently observable. When all
// sources are idle, the worker parks on the native event. Native events and
// coherent words are only wake hints: the source still establishes retirement
// before releasing resources. No driver call or MMIO read is permitted to
// observe this word.
typedef struct iree_hal_amd_gpu_completion_wait_t {
  // Borrowed CPU-cacheable 32- or 64-bit atomic word, or NULL for event-only
  // observation. Width is selected by is_64_bit.
  // Storage belongs to signal when supplied; otherwise it remains live until
  // source replacement or worker join, including across helper callbacks.
  const void* address;
  // Last consumed value. A change requests another authoritative source drain.
  int64_t value;
  // Optional borrowed signal owning the word. The worker retains it under the
  // drain mutex before observing, preventing reuse or trim during those reads.
  struct iree_hal_amd_gpu_signal_t* signal;
  // Optional CPU-cacheable coherent 64-bit service notification. Nonzero
  // requests another source drain even when execution has not completed.
  // Borrowed queue storage, live through source replacement or worker join.
  // Sources omit it while an existing callout services the asserted request.
  const uint64_t* notification_address;
  // Word width; false selects a signed 32-bit load, true a signed 64-bit load.
  bool is_64_bit;
  // Outstanding accepted work. This selects bounded native-event rechecks;
  // address independently determines whether active observation is possible.
  // Passive hints do not keep an otherwise idle worker awake.
  bool pending;
} iree_hal_amd_gpu_completion_wait_t;

// Installs a passive publication hint for an idle source. If wake_required is
// supplied, enrolls the parked worker before rechecking the publication count.
// Returns true when a racing publication already requires another drain.
static inline bool iree_hal_amd_gpu_completion_prepare_publication_wait(
    const iree_atomic_int64_t* published, int64_t observed,
    iree_atomic_int32_t* wake_required,
    iree_hal_amd_gpu_completion_wait_t* out_wait) {
  *out_wait = (iree_hal_amd_gpu_completion_wait_t){
      .address = published, .value = observed, .is_64_bit = true};
  if (!wake_required) {
    return false;
  }
  iree_atomic_exchange(wake_required, 1, iree_memory_order_acq_rel);
  if (iree_atomic_load(published, iree_memory_order_acquire) == observed) {
    return false;
  }
  iree_atomic_exchange(wake_required, 0, iree_memory_order_acq_rel);
  return true;
}

// Called after publishing the new count. Only the first publication following
// enrollment signals the native event.
static inline void iree_hal_amd_gpu_completion_notify_publication(
    iree_atomic_int32_t* wake_required,
    const iree_async_event_native_t* event) {
  if (iree_atomic_exchange(wake_required, 0, iree_memory_order_acq_rel)) {
    iree_async_event_native_set(event);
  }
}

// One bounded CPU copy of already-retired staging bytes. Only the completion
// worker executes this outside the drain lock. Its source retains the staging
// and destination until return; helpers may retire other sources meanwhile.
// This callback cannot allocate, perform I/O, or invoke application code.
typedef struct iree_hal_amd_gpu_completion_copy_t {
  // Copies already-visible bytes and marks the source's copy consumed.
  void (*fn)(void* user_data);
  // Borrowed source-owned copy state, joined before replacement or teardown.
  void* user_data;
} iree_hal_amd_gpu_completion_copy_t;

// On success, consumes a bounded batch of authoritative completion records.
// Returns true when another batch is immediately ready or this batch retired
// resources that may unblock another source. Outstanding GPU work alone does
// not request another round. Native events are hints, never completion facts.
// The completion worker and active host waiters share short metadata exclusion.
// A source releases that exclusion with scope_unlock before native calls,
// resource destruction, or arbitrary callbacks. It remains exclusively owned
// until return; recursive helpers can retire other sources.
// out_wait starts empty; the source may provide its next coherent wake hint.
// A non-NULL out_copy admits one worker-owned staging copy. NULL leaves that
// copy pending: helpers never execute bulk copies, and each worker round admits
// at most one. The source is excluded until its copy returns; ordinary source
// retirement then releases the capture and publishes completion.
// An already-ready record blocked on another source's retirement supplies no
// hint until that dependency progresses. KERNEL status queries remain
// event-only.
//
// A native execution/observation failure is delivered once to every source
// before the worker joins the parent's terminal ownership and exits.
// Queue sources record terminal failure; the return value is then ignored.
// Failure does not establish native quiescence or permit releasing GPU storage.
typedef bool (*iree_hal_amd_gpu_completion_fn_t)(
    void* user_data, amdf_status_t wait_status,
    iree_hal_amd_gpu_completion_scope_t* scope,
    iree_hal_amd_gpu_completion_wait_t* out_wait,
    iree_hal_amd_gpu_completion_copy_t* out_copy);

// One completion source, such as queue retirement or shader reports. Only the
// worker stores hints here; helpers discard their hints. The drain mutex
// protects bindings, hints, and active invocation ownership. Replacement joins
// removed sources and coherent observation, and relocates retained invocations
// before returning the old table's ownership.
typedef struct iree_hal_amd_gpu_completion_source_t {
  // Bounded observation or terminal delivery; NULL while borrowed or disabled.
  iree_hal_amd_gpu_completion_fn_t fn;
  // Borrowed source state, live through the callback's final access.
  void* user_data;
  // Worker-owned next wake hint, unchanged throughout unlocked observation.
  iree_hal_amd_gpu_completion_wait_t wait;
} iree_hal_amd_gpu_completion_source_t;

// One high-priority completion worker per device. Its source array has
// no submission-time activation or registration traffic. The worker waits
// on coherent completion words for a bounded interval after actual progress
// only when every pending source supplies such a word. Event-only pending work
// uses bounded native-event waits followed by authoritative source requery;
// idle devices wait indefinitely. GPU producers and host stop signals share
// the native event. No timer, polling thread, or per-queue worker is created.
// The embedding owner joins accepted work before stopping this worker.
typedef struct iree_hal_amd_gpu_completion_t {
  // Borrowed context whose event and API table outlive the worker join.
  iree_hal_amd_gpu_context_t* context;
  // Number of sources, stable under drain_mutex and coherent observation.
  iree_host_size_t source_count;
  // Borrowed contiguous array; active callbacks can outlive a table
  // replacement.
  iree_hal_amd_gpu_completion_source_t* sources;
  // Maximum active observation after progress, in ns; zero parks immediately.
  iree_duration_t spin_ns;
  // Private join handle of the device owner. Observers use state for liveness.
  iree_thread_t* thread;
  // Stop/replacement requests and the worker's unlocked source borrow.
  iree_atomic_int32_t state;
  // Protects source metadata, table swaps, and shared shader report parsing.
  // Individual sources retain ownership across unlocked callouts.
  iree_slim_mutex_t drain_mutex;
  // Intrusive caller-stack ownership, linked and relocated under drain_mutex.
  iree_hal_amd_gpu_completion_scope_t* active_scopes;
  // First native execution/observation failure. Cold membership can observe it
  // before the terminal worker joins, without taking the drain mutex.
  iree_atomic_int64_t failure;
  // Callback join progress, posted only while a callback join is waiting.
  // Its epoch survives another joiner's enrollment after a callback returns.
  iree_notification_t callout_joined;
} iree_hal_amd_gpu_completion_t;

// One source invocation, initially under drain_mutex. A callout can release
// that mutex while retaining exclusive source ownership. The source binding is
// absent until finish restores it, so another drainer skips this source.
// This scope lives on the invoking thread's stack and owns no allocation.
struct iree_hal_amd_gpu_completion_scope_t {
  // Borrowed device completion owner.
  iree_hal_amd_gpu_completion_t* completion;
  // Borrowed table entry, retargeted under drain_mutex during replacement.
  iree_hal_amd_gpu_completion_source_t* source;
  // Binding restored after the final access; NULL when explicitly disabled.
  iree_hal_amd_gpu_completion_fn_t fn;
  // Next active invocation, or NULL at the end of the list.
  iree_hal_amd_gpu_completion_scope_t* next;
  // Link pointing at this invocation; NULL until its first unlocked callout.
  iree_hal_amd_gpu_completion_scope_t** previous;
  // Whether drain_mutex is currently released by this invocation.
  bool unlocked;
  // Whether replacement changed this round's table, including address reuse.
  bool relocated;
  // Whether this invocation belongs to the worker that consumes native wakes.
  bool is_worker;
};

// Leaves metadata exclusion before native work, releases, or callouts. Repeated
// calls while unlocked do nothing. Source ownership lasts through finish.
void iree_hal_amd_gpu_completion_scope_unlock(
    iree_hal_amd_gpu_completion_scope_t* scope);

// Temporarily rejoins metadata exclusion for shared report parsing. This does
// not release the source's exclusive ownership.
void iree_hal_amd_gpu_completion_scope_lock(
    iree_hal_amd_gpu_completion_scope_t* scope);

// Rejoins metadata exclusion and ends the source borrow. Returns whether a
// worker enrolled for this helper's return; the caller wakes it after releasing
// drain_mutex and finishing all table access. Worker-owned scopes never consume
// another helper's wake enrollment.
bool iree_hal_amd_gpu_completion_scope_finish(
    iree_hal_amd_gpu_completion_scope_t* scope);

// Attempts one bounded source round without waiting for another observer.
// Returns whether this round made progress; contention or a stopped observer
// returns false. An active caller uses this after observing native completion,
// then joins the public timeline. It does not repeatedly scan pending sources.
// The caller keeps the enclosing device alive through the final access; owner
// teardown joins all such callers before deinitializing the drain mutex.
bool iree_hal_amd_gpu_completion_try_drain(
    iree_hal_amd_gpu_completion_t* completion);

// Starts the sole native event waiter with an explicit affinity and high
// priority hint. Sources must be ready before entry; callbacks may run before
// this returns. Allocation and thread startup are cold, fallible operations.
// Failure runs no callback and leaves out_completion safe to deinitialize.
iree_status_t iree_hal_amd_gpu_completion_initialize(
    iree_hal_amd_gpu_context_t* context, iree_host_size_t source_count,
    iree_hal_amd_gpu_completion_source_t* sources, iree_duration_t spin_ns,
    iree_thread_affinity_t affinity, iree_allocator_t host_allocator,
    iree_hal_amd_gpu_completion_t* out_completion);

// Replaces the borrowed source table after joining removed callbacks, staging
// copies, and coherent observations using the old table. Retained callbacks
// continue with their ownership retargeted to the replacement. Interrupts
// observation, including an infinite observation policy, without stopping the
// worker or invoking a native API. After every replacement, including removal
// of idle sources, the owner signals the context's native event to revisit
// retained work and rebuild wake hints, and handles any native wake failure.
// The worker may consume an earlier event while replacement excludes its drain
// or a ready copy. The replacement remains live until the next replacement
// or deinitialization; it is a distinct array with initially empty wait hints.
// Callback/user-data pairs uniquely identify sources, and retained sources keep
// their relative order. The cold owner serializes
// replacements with deinitialization and separately joins removed sources'
// accepted work and external producers. A retained callback may replace the
// table after scope_unlock; removing its own active source would self-join.
// No allocation or native operation occurs inside the handoff.
void iree_hal_amd_gpu_completion_set_sources(
    iree_hal_amd_gpu_completion_t* completion, iree_host_size_t source_count,
    iree_hal_amd_gpu_completion_source_t* sources);

// Disables one source and returns whether its final invocation is still active.
// user_data must uniquely identify this source. Serialized with replacement;
// the owner joins accepted work and external producers before removal. An
// active callback retains a disabled entry (NULL fn, same user_data) in every
// replacement until join_source returns. Its relative order remains stable so
// terminal failure delivery can continue after it without repeating a source.
// Other sources can be replaced or removed while the exact join waits.
bool iree_hal_amd_gpu_completion_remove_source(
    iree_hal_amd_gpu_completion_t* completion,
    iree_hal_amd_gpu_completion_fn_t fn, void* user_data);

// Returns true once a disabled source's final callback/copy access has
// returned. Disabled sources cannot become active again. This takes only the
// source metadata lock; it does not join callback completion.
bool iree_hal_amd_gpu_completion_source_is_joined(
    iree_hal_amd_gpu_completion_t* completion, void* user_data);

// Joins this disabled source's final callback/copy access, outside the owner's
// table-replacement exclusion. The owner keeps source state and its disabled
// table entry live through return, then may omit the entry and reclaim state.
// Called outside this source's own invocation; there is no native operation.
void iree_hal_amd_gpu_completion_join_source(
    iree_hal_amd_gpu_completion_t* completion, void* user_data);

// Cold membership check after installing a source. Either the source receives
// a later native failure or this returns the failure already delivered before
// installation. Ordinary retirement and submission do not call this function.
amdf_status_t iree_hal_amd_gpu_completion_query_status(
    iree_hal_amd_gpu_completion_t* completion);

// Latches the first native error and excludes new healthy helper drains. Pure
// host publication: no drain lock, native call, or publisher wait. The parent
// arms its independent monitor first, then wakes cold membership waiters after
// this publication, and uses request_stop to interrupt a parked native worker.
void iree_hal_amd_gpu_completion_request_failure(
    iree_hal_amd_gpu_completion_t* completion, amdf_status_t status);

// Requests exit after the current source round and wakes a parked worker.
// Normal shutdown joins producers and accepted work first. A terminal failure
// observer can issue its wake concurrently with the device owner joining the
// worker. The initialized completion state and context must remain live until
// both return. A failed native wake preserves the request and permits retry.
amdf_status_t iree_hal_amd_gpu_completion_request_stop(
    iree_hal_amd_gpu_completion_t* completion);

// Stops and joins the final source access. Called by one external owner after
// accepted work and producers have joined, never from a source callback.
//
// This does not wait for GPU work or consume notification tails on the owner's
// behalf. A failed native stop wake returns an error and preserves the entire
// live owner for retry. A successful return permits releasing borrowed source
// state and the context, subject to their separate native producer lifetime
// joins.
iree_status_t iree_hal_amd_gpu_completion_deinitialize(
    iree_hal_amd_gpu_completion_t* completion);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_AMD_GPU_COMPLETION_H_
