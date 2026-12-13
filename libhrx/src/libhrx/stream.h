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
  // Last published point with an accepted device or host producer.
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

// Conservative progress information for dependents. Concurrent lane pressure
// can detach the lane only after observing the accepted tail complete.
static inline bool hrx_stream_has_lane(hrx_stream_t stream) {
  return iree_atomic_load(&stream->lane, iree_memory_order_acquire) != 0;
}

// One prepared stream timeline transition. Preparation snapshots the accepted
// predecessor and next signal value without publishing either. The operation
// performing the native queue call must end every successful preparation with
// publication, rejection, or abort of a partially accepted transition.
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

// Reserves timeline capacity and any required progress lane before flushing
// pending work. The predecessor stays on its original queue. On success the
// caller must publish, reject, or abort the returned transition.
iree_status_t hrx_stream_submission_prepare_after_flush(
    hrx_stream_t stream, bool requires_independent_lane,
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

// Publishes an accepted transition, flushes its exact selected queue, and
// releases any selected lane lock. A flush failure makes the stream terminal.
// The backend still owns the signal and it must be observed for retirement.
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

// Flushes an accepted prefix whose final signal was rejected. The caller owns
// retirement of the prefix. The stream becomes terminal at its preceding
// point and discards any selected lane. Consumes and returns |status|.
iree_status_t hrx_stream_submission_abort(
    hrx_stream_t stream, const hrx_stream_submission_t* submission,
    iree_hal_queue_t* auxiliary_queue, iree_status_t status);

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

typedef enum hrx_stream_wait_placement_e {
  // An ordered dependency can use the current queue.
  HRX_STREAM_WAIT_ORDERED,
  // Unresolved dependencies require a matching independent lane.
  HRX_STREAM_WAIT_INDEPENDENT,
  // The caller has isolated the primary queue through the accepted wait.
  HRX_STREAM_WAIT_ISOLATED,
} hrx_stream_wait_placement_t;

// Advances |stream| after a retained set of points. Independent and isolated
// waits omit completed points. A non-NULL |out_timepoint| receives the value
// of the accepted barrier, even on flush failure, or zero if none was issued.
iree_status_t hrx_stream_wait_on_native_many(
    hrx_stream_t stream, iree_hal_semaphore_list_t points,
    hrx_stream_wait_placement_t placement, uint64_t* out_timepoint);

// Submits a join of distinct external timelines after resolving their progress
// requirements. Callers supply mutable storage with one spare entry for the
// destination tail. Context stream snapshots are already distinct by
// construction. |out_timepoint| has the same acceptance semantics as above.
iree_status_t hrx_stream_submit_join(hrx_stream_t stream,
                                     iree_hal_semaphore_list_t waits,
                                     bool requires_independent_lane,
                                     uint64_t* out_timepoint);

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
