// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef LIBHRX_SRC_LIBHRX_STREAM_H_
#define LIBHRX_SRC_LIBHRX_STREAM_H_

#include "hrx_runtime.h"
#include "iree/base/api.h"
#include "iree/hal/command_buffer.h"
#include "iree/hal/semaphore.h"
#include "queue.h"

struct hrx_stream_lane_s;

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hrx_stream_s {
  // Public references to this stream and its owned recording/timeline state.
  iree_atomic_ref_count_t ref_count;
  // Recording categories admitted by the immutable queue family.
  iree_hal_command_category_t command_categories;
  // Retained exact execution queue. The semaphore keeps its device alive.
  hrx_queue_t queue;
  // Cached native queue borrowed from |queue| for submission.
  iree_hal_queue_t* hal_queue;
  // Owned timeline, which also retains the queue's parent device.
  hrx_semaphore_t semaphore;
  // Last published point, including a terminal failed reservation.
  uint64_t timepoint;
  // Attached stable lane shell, or zero while using the immutable primary.
  iree_atomic_intptr_t lane;
  // Sticky accepted-prefix failure; OK while the stream accepts new work.
  iree_status_t terminal_status;
  // Owned one-shot recording with at least one accepted command.
  iree_hal_command_buffer_t* pending_cb;
  // A leading full barrier waiting for a command or a standalone flush.
  // Mutually exclusive with an accepted recording.
  bool pending_full_barrier;
  // Creation flags supplied by the caller.
  uint32_t flags;
} hrx_stream_s;

// One prepared stream timeline transition. Preparation snapshots the accepted
// predecessor and next signal value without publishing either. The operation
// performing the native queue call must end every successful preparation with
// exactly one publish or reject before returning.
typedef struct hrx_stream_submission_t {
  // Native exact queue selected for this canonical transition.
  iree_hal_queue_t* queue;
  // Borrowed native timeline owned by the stream.
  iree_hal_semaphore_t* timeline;
  // Last accepted point, waited on when nonzero.
  uint64_t predecessor_value;
  // Candidate next point, published only after queue acceptance.
  uint64_t signal_value;
  // Locked active or newly reserved lane whose reservation tail advances.
  struct hrx_stream_lane_s* lane;
  // True when publication must attach the detached reserved |lane|.
  bool attaches_lane;
} hrx_stream_submission_t;

// One host-owned canonical transition published before blocking on its
// predecessor. Later stream work may be accepted behind |signal_value| while
// the host operation executes.
typedef struct hrx_stream_host_operation_t {
  // Borrowed native timeline owned by the stream.
  iree_hal_semaphore_t* timeline;
  // Last accepted point, which must complete before host work begins.
  uint64_t predecessor_value;
  // Published point the host operation must signal or fail.
  uint64_t signal_value;
} hrx_stream_host_operation_t;

// Canonical cross-queue visibility boundaries surrounding one stream
// transition. Recorded and direct operations use the same pair.
extern const iree_hal_barrier_t hrx_stream_acquire_from_system;
extern const iree_hal_barrier_t hrx_stream_release_to_system;

// Prepares the next exact-queue transition without changing the stream tail.
// Returns the sticky terminal status or timeline exhaustion without allocating.
iree_status_t hrx_stream_submission_prepare(
    hrx_stream_t stream, hrx_stream_submission_t* out_submission);

// Prepares a transition on |queue| while retaining any active lane lock. On
// publication the transition advances the tail reserving that lane even though
// execution uses the compatible alternate queue. The alternate queue has
// already been validated against the immutable primary.
iree_status_t hrx_stream_submission_prepare_on_queue(
    hrx_stream_t stream, iree_hal_queue_t* queue,
    hrx_stream_submission_t* out_submission);

// Prepares a transition on an already locked active or reserved lane. The
// caller transfers that lock to the returned submission and must publish,
// reject, or fail it before returning.
iree_status_t hrx_stream_submission_prepare_with_locked_lane(
    hrx_stream_t stream, struct hrx_stream_lane_s* lane, bool attaches_lane,
    hrx_stream_submission_t* out_submission);

// Returns the canonical predecessor wait for a prepared transition.
static inline iree_hal_semaphore_list_t hrx_stream_submission_waits(
    hrx_stream_submission_t* submission) {
  return (iree_hal_semaphore_list_t){
      .count = submission->predecessor_value != 0,
      .semaphores = &submission->timeline,
      .payload_values = &submission->predecessor_value,
  };
}

// Returns the canonical stream signal for a prepared transition.
static inline iree_hal_semaphore_list_t hrx_stream_submission_signals(
    hrx_stream_submission_t* submission) {
  return (iree_hal_semaphore_list_t){
      .count = 1,
      .semaphores = &submission->timeline,
      .payload_values = &submission->signal_value,
  };
}

// Publishes a prepared transition after its final signal is accepted.
void hrx_stream_submission_publish(hrx_stream_t stream,
                                   const hrx_stream_submission_t* submission);

// Publishes while retaining the selected lane lock for a following operation.
// A reserved lane is attached but not unlocked.
void hrx_stream_submission_publish_keep_lane_locked(
    hrx_stream_t stream, const hrx_stream_submission_t* submission);

// Publishes an accepted transition, flushes its exact selected queue, and
// releases any selected lane lock. A post-accept flush failure makes the
// canonical point and stream terminal because accepted work cannot roll back.
iree_status_t hrx_stream_submission_publish_and_flush(
    hrx_stream_t stream, const hrx_stream_submission_t* submission);

// Publishes one compound transition spanning its selected queue and at most
// one distinct auxiliary queue. Both accepted queues are flushed before any
// lane lock is released; either flush failure makes the stream terminal.
iree_status_t hrx_stream_submission_publish_and_flush_queues(
    hrx_stream_t stream, const hrx_stream_submission_t* submission,
    iree_hal_queue_t* auxiliary_queue);

// Rejects a prepared transition after no queue operation was accepted.
void hrx_stream_submission_reject(hrx_stream_t stream,
                                  const hrx_stream_submission_t* submission);

// Publishes and fails a prepared transition after a compound operation
// accepted a prefix but rejected its final signal. |status| is borrowed.
void hrx_stream_submission_fail(hrx_stream_t stream,
                                const hrx_stream_submission_t* submission,
                                const iree_status_t status);

// Fails a transition that has already been published but whose exact queue
// could not be flushed. A selected lane remains locked on entry and is
// detached destroy-only.
void hrx_stream_submission_fail_after_publish(
    hrx_stream_t stream, const hrx_stream_submission_t* submission,
    const iree_status_t status);

// Flushes pending device work and publishes one host-owned transition. The
// caller externally serializes |stream| through this call, then may release
// that serialization while it waits for |out_operation->predecessor_value|.
iree_status_t hrx_stream_host_operation_prepare(
    hrx_stream_t stream, hrx_stream_host_operation_t* out_operation);

// Signals a successful host-owned transition or terminally fails it. Later
// points may already be accepted behind this operation. The caller externally
// serializes |stream| while finishing. Returns |status| on host failure or the
// native timeline signal status on success.
iree_status_t hrx_stream_host_operation_finish(
    hrx_stream_t stream, const hrx_stream_host_operation_t* operation,
    iree_status_t status);

// Reconciles one blocking observation while the caller externally serializes
// stream mutation. Successful observation retires an attached lane only when
// |observed_value| still covers the current accepted tail. A failed semaphore
// query makes the stream terminal and destroys the lane; transient wait
// failure leaves the accepted tail and lane unchanged.
void hrx_stream_observe_wait_result_at(hrx_stream_t stream,
                                       uint64_t observed_value,
                                       const iree_status_t status);

// Reconciles a wait that observed the current accepted tail while stream
// mutation remained externally serialized for the entire wait.
void hrx_stream_observe_wait_result(hrx_stream_t stream,
                                    const iree_status_t status);

// Flushes pending recorded work on an already locked active lane and retains
// the lane lock across success or failure for the caller's next transaction.
iree_status_t hrx_stream_flush_pending_with_locked_lane(
    hrx_stream_t stream, struct hrx_stream_lane_s* lane);

// Advances |stream| after one retained native point. When
// |requires_independent_lane| is true, the dependency is accepted on an exact
// matching lane and that lane remains reserved until its published tail
// completes. Ordinary operations execute on the lane; explicitly compatible
// alternate-queue operations remain ordered by the canonical timeline and
// extend the lane's reservation tail. The caller keeps |semaphore| live through
// return.
iree_status_t hrx_stream_wait_on_native(hrx_stream_t stream,
                                        iree_hal_semaphore_t* semaphore,
                                        uint64_t value,
                                        bool requires_independent_lane);

// Advances |stream| after a retained set of native points. Duplicate
// semaphores are reduced to their greatest value before one canonical queue
// transition is submitted. When |requires_independent_lane| is true, already
// completed points are discarded before reserving a correctness lane.
iree_status_t hrx_stream_wait_on_native_many(hrx_stream_t stream,
                                             iree_hal_semaphore_list_t points,
                                             bool requires_independent_lane);

// Variant for callers that own mutable |points| storage with room for at least
// |point_capacity| entries. The call canonicalizes waits in place and may use
// one extra entry for the stream predecessor; |point_capacity| must therefore
// be at least |points.count + 1| whenever a dependency remains to submit.
iree_status_t hrx_stream_wait_on_native_many_in_place(
    hrx_stream_t stream, iree_hal_semaphore_list_t points,
    iree_host_size_t point_capacity, bool requires_independent_lane);

// Makes |stream| terminal without inventing another accepted timeline point.
// Used only after a host operation ordered after the current point fails.
void hrx_stream_fail(hrx_stream_t stream, const iree_status_t status);

// Enqueues one already prepared native host call after pending stream work.
// The queue operation copies |args| before returning and retains |call| through
// its embedded resource contract. When non-NULL, |out_timepoint| receives the
// exact canonical point published by an accepted call and remains zero when
// the queue rejects it.
iree_status_t hrx_stream_queue_host_call(hrx_stream_t stream,
                                         iree_hal_host_call_t call,
                                         const uint64_t args[4],
                                         iree_hal_host_call_flags_t flags,
                                         uint64_t* out_timepoint);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LIBHRX_SRC_LIBHRX_STREAM_H_
