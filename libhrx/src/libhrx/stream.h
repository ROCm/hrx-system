// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef LIBHRX_SRC_LIBHRX_STREAM_H_
#define LIBHRX_SRC_LIBHRX_STREAM_H_

#include "hrx_runtime.h"
#include "iree/base/api.h"
#include "iree/hal/command_buffer.h"
#include "iree/hal/semaphore.h"
#include "queue.h"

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
  // Borrowed native timeline owned by the stream.
  iree_hal_semaphore_t* timeline;
  // Last accepted point, waited on when nonzero.
  uint64_t predecessor_value;
  // Candidate next point, published only after queue acceptance.
  uint64_t signal_value;
} hrx_stream_submission_t;

// Prepares the next exact-queue transition without changing the stream tail.
// Timeline exhaustion is the only fallible operation.
iree_status_t hrx_stream_submission_prepare(
    hrx_stream_t stream, hrx_stream_submission_t* out_submission);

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

// Rejects a prepared transition after no queue operation was accepted.
void hrx_stream_submission_reject(hrx_stream_t stream,
                                  const hrx_stream_submission_t* submission);

// Publishes and fails a prepared transition after a compound operation
// accepted a prefix but rejected its final signal. |status| is borrowed.
void hrx_stream_submission_fail(hrx_stream_t stream,
                                const hrx_stream_submission_t* submission,
                                const iree_status_t status);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LIBHRX_SRC_LIBHRX_STREAM_H_
