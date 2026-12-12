// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0
//
// Each stream batches operations on one selected exact queue per active epoch
// and publishes a timeline point when that queue accepts the batch.

#include "stream.h"

#include <stdlib.h>

#include "barrier.h"
#include "dispatch.h"
#include "hrx_internal.h"
#include "stream_lane.h"
#include "timeline_semaphore.h"
#include "transfer.h"

// One allocation backs the stream and its timeline wrapper. The semaphore is
// the allocation base because final wrapper release owns free().
typedef struct hrx_stream_storage_t {
  // Allocation base and independently retained stream timeline.
  hrx_semaphore_s semaphore;
  // Stream state destroyed before its timeline reference is released.
  hrx_stream_s stream;
} hrx_stream_storage_t;

static_assert(offsetof(hrx_stream_storage_t, semaphore) == 0,
              "stream semaphore must be the allocation base");

// Acquire the preceding stream point before the device sequence and release
// its writes before signaling the next point. Both submission paths use the
// same descriptors.
const iree_hal_barrier_t hrx_stream_acquire_from_system = {
    .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
    .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
    .flags = IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE,
};
const iree_hal_barrier_t hrx_stream_release_to_system = {
    .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
    .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
};
static const iree_hal_memory_barrier_t hrx_stream_full_access = {
    .source_scope =
        IREE_HAL_ACCESS_SCOPE_MEMORY_READ | IREE_HAL_ACCESS_SCOPE_MEMORY_WRITE,
    .target_scope =
        IREE_HAL_ACCESS_SCOPE_MEMORY_READ | IREE_HAL_ACCESS_SCOPE_MEMORY_WRITE,
};
static const iree_hal_barrier_t hrx_stream_full_barrier = {
    .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
    .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
    .memory_barrier_count = 1,
    .memory_barriers = &hrx_stream_full_access,
};

// A local dependency precedes its consumer. Host and other-device consumers
// observe the recording's release at flush, not each intermediate operation.
static iree_status_t hrx_stream_record_ordering_barrier(
    iree_hal_command_buffer_t* command_buffer) {
  const iree_hal_access_scope_t access = IREE_HAL_ACCESS_SCOPE_CONSTANT_READ |
                                         IREE_HAL_ACCESS_SCOPE_DISPATCH_READ |
                                         IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE |
                                         IREE_HAL_ACCESS_SCOPE_TRANSFER_READ |
                                         IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE;
  const iree_hal_memory_barrier_t memory = {.source_scope = access,
                                            .target_scope = access};
  const iree_hal_barrier_t barrier = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
      .memory_barrier_count = 1,
      .memory_barriers = &memory,
  };
  return iree_hal_command_buffer_barrier(command_buffer, &barrier);
}

// A new recording belongs to the pending batch only once its first command
// succeeds. Until then the caller owns it and any leading barrier stays
// pending.
static iree_status_t hrx_stream_prepare_recording(
    hrx_stream_t stream, iree_hal_command_category_t categories,
    iree_hal_command_buffer_t** out_command_buffer) {
  *out_command_buffer = NULL;
  if (!iree_status_is_ok(stream->terminal_status)) {
    return iree_status_clone(stream->terminal_status);
  }
  if (!iree_all_bits_set(stream->command_categories, categories)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "stream queue does not support this operation");
  }
  if (stream->pending_cb) {
    *out_command_buffer = stream->pending_cb;
    // A payload needs an edge from the preceding command. An explicit barrier
    // supplies its own dependency.
    return categories ? hrx_stream_record_ordering_barrier(stream->pending_cb)
                      : iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_create(
      iree_hal_queue_family(stream->hal_queue),
      IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT |
          hrx_device_profile_command_buffer_mode(stream->queue->device),
      stream->command_categories, /*binding_capacity=*/0, out_command_buffer));
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_begin(*out_command_buffer));
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_barrier(
      *out_command_buffer, &hrx_stream_acquire_from_system));
  if (stream->pending_full_barrier) {
    return iree_hal_command_buffer_barrier(*out_command_buffer,
                                           &hrx_stream_full_barrier);
  }
  return iree_ok_status();
}

static void hrx_stream_finish_command(hrx_stream_t stream,
                                      iree_hal_command_buffer_t* command_buffer,
                                      bool accepted) {
  if (accepted) {
    stream->pending_cb = command_buffer;
    stream->pending_full_barrier = false;
  } else if (command_buffer != stream->pending_cb) {
    iree_hal_command_buffer_release(command_buffer);
  }
}

static iree_status_t hrx_stream_submission_prepare_locked(
    hrx_stream_t stream, hrx_stream_lane_t* lane, bool attaches_lane,
    hrx_stream_submission_t* out_submission) {
  if (!iree_status_is_ok(stream->terminal_status)) {
    return iree_status_clone(stream->terminal_status);
  }
  if (IREE_UNLIKELY(stream->timepoint >= IREE_HAL_SEMAPHORE_MAX_VALUE)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "stream timeline value exhausted");
  }
  out_submission->queue =
      lane ? hrx_stream_lane_queue_locked(lane) : stream->hal_queue;
  out_submission->timeline = stream->semaphore->hal_semaphore;
  out_submission->predecessor_value = stream->timepoint;
  out_submission->signal_value = stream->timepoint + 1;
  out_submission->lane = lane;
  out_submission->attaches_lane = attaches_lane;
  return iree_ok_status();
}

iree_status_t hrx_stream_submission_prepare(
    hrx_stream_t stream, hrx_stream_submission_t* out_submission) {
  hrx_stream_lane_t* lane = hrx_stream_lane_lock_active(stream);
  iree_status_t status = hrx_stream_submission_prepare_locked(
      stream, lane, /*attaches_lane=*/false, out_submission);
  if (!iree_status_is_ok(status) && lane) {
    hrx_stream_lane_unlock(lane);
  }
  return status;
}

iree_status_t hrx_stream_submission_prepare_on_queue(
    hrx_stream_t stream, iree_hal_queue_t* queue,
    hrx_stream_submission_t* out_submission) {
  hrx_stream_lane_t* lane = hrx_stream_lane_lock_active(stream);
  iree_status_t status = hrx_stream_submission_prepare_locked(
      stream, lane, /*attaches_lane=*/false, out_submission);
  if (iree_status_is_ok(status)) {
    out_submission->queue = queue;
  } else if (lane) {
    hrx_stream_lane_unlock(lane);
  }
  return status;
}

iree_status_t hrx_stream_submission_prepare_with_locked_lane(
    hrx_stream_t stream, hrx_stream_lane_t* lane, bool attaches_lane,
    hrx_stream_submission_t* out_submission) {
  return hrx_stream_submission_prepare_locked(stream, lane, attaches_lane,
                                              out_submission);
}

static void hrx_stream_submission_publish_locked(
    hrx_stream_t stream, const hrx_stream_submission_t* submission) {
  if (submission->attaches_lane) {
    hrx_stream_lane_attach_locked(stream, submission->lane);
  }
  stream->timepoint = submission->signal_value;
  if (submission->lane) {
    hrx_stream_lane_publish_locked(submission->lane, submission->signal_value);
  }
}

void hrx_stream_submission_publish_keep_lane_locked(
    hrx_stream_t stream, const hrx_stream_submission_t* submission) {
  hrx_stream_submission_publish_locked(stream, submission);
}

void hrx_stream_submission_publish(hrx_stream_t stream,
                                   const hrx_stream_submission_t* submission) {
  hrx_stream_submission_publish_locked(stream, submission);
  if (submission->lane) {
    hrx_stream_lane_unlock(submission->lane);
  }
}

iree_status_t hrx_stream_submission_publish_and_flush(
    hrx_stream_t stream, const hrx_stream_submission_t* submission) {
  return hrx_stream_submission_publish_and_flush_queues(
      stream, submission, /*auxiliary_queue=*/NULL);
}

iree_status_t hrx_stream_submission_publish_and_flush_queues(
    hrx_stream_t stream, const hrx_stream_submission_t* submission,
    iree_hal_queue_t* auxiliary_queue) {
  hrx_stream_submission_publish_locked(stream, submission);
  iree_status_t status = iree_ok_status();
  if (auxiliary_queue && auxiliary_queue != submission->queue) {
    status = iree_hal_queue_flush(auxiliary_queue);
  }
  status = iree_status_join(status, iree_hal_queue_flush(submission->queue));
  if (iree_status_is_ok(status)) {
    if (submission->lane) {
      hrx_stream_lane_unlock(submission->lane);
    }
  } else {
    hrx_stream_submission_fail_after_publish(stream, submission, status);
  }
  return status;
}

void hrx_stream_submission_reject(hrx_stream_t stream,
                                  const hrx_stream_submission_t* submission) {
  (void)stream;
  if (!submission->lane) {
    return;
  }
  if (submission->attaches_lane) {
    hrx_stream_lane_cancel_reservation_locked(submission->lane);
  } else {
    hrx_stream_lane_unlock(submission->lane);
  }
}

void hrx_stream_submission_fail_after_publish(
    hrx_stream_t stream, const hrx_stream_submission_t* submission,
    const iree_status_t status) {
  if (iree_status_is_ok(stream->terminal_status)) {
    stream->terminal_status = iree_status_clone(status);
  }
  iree_hal_semaphore_fail(submission->timeline, iree_status_clone(status));
  if (submission->lane) {
    hrx_stream_lane_fail_locked(stream, submission->lane);
  }
}

void hrx_stream_submission_fail(hrx_stream_t stream,
                                const hrx_stream_submission_t* submission,
                                const iree_status_t status) {
  hrx_stream_submission_publish_locked(stream, submission);
  hrx_stream_submission_fail_after_publish(stream, submission, status);
}

void hrx_stream_observe_wait_result_at(hrx_stream_t stream,
                                       uint64_t observed_value,
                                       const iree_status_t status) {
  if (iree_status_is_ok(status)) {
    // Another externally serialized producer may have appended work while the
    // host waited for an earlier snapshot. That later tail still owns the
    // selected lane even though |observed_value| completed successfully.
    if (observed_value >= stream->timepoint) {
      hrx_stream_lane_offer_completed(stream);
    }
    return;
  }

  // A host wait can fail for policy or backend reasons while the canonical
  // semaphore remains healthy. Query only on this cold path to distinguish a
  // terminal timeline from an incomplete observation.
  uint64_t current = 0;
  iree_status_t query_status =
      iree_hal_semaphore_query(stream->semaphore->hal_semaphore, &current);
  if (!iree_status_is_ok(query_status)) {
    hrx_stream_lane_destroy_on_failed_observation(stream, query_status);
    iree_status_free(query_status);
  } else if (current >= stream->timepoint) {
    hrx_stream_lane_offer_completed(stream);
  }
}

void hrx_stream_observe_wait_result(hrx_stream_t stream,
                                    const iree_status_t status) {
  hrx_stream_observe_wait_result_at(stream, stream->timepoint, status);
}

hrx_status_t hrx_stream_create(hrx_queue_t queue, uint32_t flags,
                               hrx_stream_t* out_stream) {
  if (!out_stream) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "stream output is NULL");
  }
  *out_stream = NULL;
  if (!queue) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT, "queue is NULL");
  }

  hrx_stream_storage_t* storage =
      (hrx_stream_storage_t*)calloc(1, sizeof(*storage));
  if (!storage) {
    return hrx_make_status(HRX_STATUS_OUT_OF_MEMORY,
                           "failed to allocate stream");
  }
  hrx_stream_s* s = &storage->stream;

  iree_atomic_ref_count_init(&s->ref_count);
  s->queue = queue;
  hrx_queue_retain(queue);
  s->hal_queue = queue->hal_queue;
  s->lane = IREE_ATOMIC_VAR_INIT(0);
  // Atomic calls use standalone direct operations or command buffers so their
  // complete batch can be prepared before mutating the pending recording.
  s->command_categories =
      hrx_queue_family_command_categories(iree_hal_queue_family(s->hal_queue)) &
      (IREE_HAL_COMMAND_CATEGORY_DISPATCH | IREE_HAL_COMMAND_CATEGORY_TRANSFER);
  s->flags = flags;

  // Create the stream's timeline semaphore.
  iree_status_t status = hrx_semaphore_initialize(
      queue->device, /*initial_value=*/0, &storage->semaphore);
  if (!iree_status_is_ok(status)) {
    hrx_queue_release(s->queue);
    free(storage);
    return hrx_status_from_iree(status);
  }
  s->semaphore = &storage->semaphore;

  *out_stream = s;
  return hrx_ok_status();
}

void hrx_stream_retain(hrx_stream_t stream) {
  if (!stream) {
    return;
  }
  iree_atomic_ref_count_inc(&stream->ref_count);
}

void hrx_stream_release(hrx_stream_t stream) {
  if (!stream) {
    return;
  }
  if (iree_atomic_ref_count_dec(&stream->ref_count) == 1) {
    iree_status_t status = iree_ok_status();
    if (stream->pending_cb || stream->pending_full_barrier) {
      status = hrx_status_to_iree(hrx_stream_flush(stream));
    }
    if (stream->timepoint > 0) {
      status =
          iree_status_join(status, hrx_status_to_iree(hrx_semaphore_wait(
                                       stream->semaphore, stream->timepoint,
                                       UINT64_MAX, HRX_WAIT_FLAG_NONE)));
    }
    if (iree_status_is_ok(status)) {
      hrx_stream_lane_offer_completed(stream);
    } else {
      hrx_stream_lane_destroy_on_failed_observation(stream, status);
    }
    hrx_device_report_failure(stream->queue->device, status);
    iree_status_free(stream->terminal_status);
    hrx_queue_release(stream->queue);
    // The semaphore wrapper is the allocation base; native event points retain
    // the underlying HAL timeline independently.
    hrx_semaphore_release(stream->semaphore);
  }
}

hrx_queue_t hrx_stream_get_queue(hrx_stream_t stream) {
  return stream ? stream->queue : NULL;
}

static iree_status_t hrx_stream_submit_recording(
    hrx_stream_t stream, iree_hal_queue_t* queue,
    iree_hal_semaphore_list_t waits, iree_hal_semaphore_list_t signals,
    const iree_hal_barrier_t* terminal) {
  iree_hal_command_buffer_t* command_buffer = stream->pending_cb;
  if (terminal) {
    // An invalid terminal descriptor leaves the earlier batch available.
    IREE_RETURN_IF_ERROR(
        iree_hal_command_buffer_barrier(command_buffer, terminal));
  }
  // Sealing consumes the one-shot recording even on failure.
  stream->pending_cb = NULL;
  iree_status_t status = iree_hal_command_buffer_barrier(
      command_buffer, &hrx_stream_release_to_system);
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_end(command_buffer);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_queue_execute(queue, waits, signals, command_buffer,
                                    iree_hal_buffer_binding_table_empty(),
                                    IREE_HAL_QUEUE_EXECUTE_FLAG_NONE);
  }
  iree_hal_command_buffer_release(command_buffer);
  return status;
}

static iree_status_t hrx_stream_submit_barrier(
    hrx_stream_t stream, iree_hal_queue_t* queue,
    iree_hal_semaphore_list_t waits, iree_hal_semaphore_list_t signals,
    const iree_hal_barrier_t* terminal) {
  iree_hal_barrier_t entry[3];
  entry[0] = hrx_stream_acquire_from_system;
  iree_host_size_t count = 1;
  if (stream->pending_full_barrier && terminal != &hrx_stream_full_barrier) {
    entry[count++] = hrx_stream_full_barrier;
  }
  if (terminal) {
    entry[count++] = *terminal;
  }
  const iree_hal_barrier_list_t before = {.count = count, .values = entry};
  const iree_hal_barrier_list_t after = {
      .count = 1, .values = &hrx_stream_release_to_system};
  const iree_hal_queue_barriers_t barriers = {.before = &before,
                                              .after = &after};
  iree_status_t status = iree_hal_queue_barrier(
      queue, waits, signals, &barriers, IREE_HAL_QUEUE_BARRIER_FLAG_NONE);
  // A rejected terminal descriptor has not consumed the preceding full barrier.
  if (iree_status_is_ok(status) || !terminal) {
    stream->pending_full_barrier = false;
  }
  return status;
}

static iree_status_t hrx_stream_flush_pending(
    hrx_stream_t stream, const iree_hal_barrier_t* terminal) {
  if (!iree_status_is_ok(stream->terminal_status)) {
    return iree_status_clone(stream->terminal_status);
  }
  if (!stream->pending_cb && !stream->pending_full_barrier && !terminal) {
    return iree_ok_status();
  }
  hrx_stream_submission_t submission;
  IREE_RETURN_IF_ERROR(hrx_stream_submission_prepare(stream, &submission));
  const iree_hal_semaphore_list_t waits =
      hrx_stream_submission_waits(&submission);
  const iree_hal_semaphore_list_t signals =
      hrx_stream_submission_signals(&submission);
  iree_status_t status =
      stream->pending_cb ? hrx_stream_submit_recording(stream, submission.queue,
                                                       waits, signals, terminal)
                         : hrx_stream_submit_barrier(stream, submission.queue,
                                                     waits, signals, terminal);
  if (!iree_status_is_ok(status)) {
    hrx_stream_submission_reject(stream, &submission);
    return status;
  }

  // Queue acceptance owns the signal and therefore publishes the canonical
  // point before the native flush. A later flush failure is ambiguous
  // execution: fail the accepted point instead of rolling it back or relying
  // on backend-local deferred publication.
  return hrx_stream_submission_publish_and_flush(stream, &submission);
}

iree_status_t hrx_stream_host_operation_prepare(
    hrx_stream_t stream, hrx_stream_host_operation_t* out_operation) {
  *out_operation = (hrx_stream_host_operation_t){0};
  IREE_RETURN_IF_ERROR(hrx_stream_flush_pending(stream, /*terminal=*/NULL));

  hrx_stream_submission_t submission;
  IREE_RETURN_IF_ERROR(hrx_stream_submission_prepare(stream, &submission));
  *out_operation = (hrx_stream_host_operation_t){
      .timeline = submission.timeline,
      .predecessor_value = submission.predecessor_value,
      .signal_value = submission.signal_value,
  };
  // The calling host has accepted responsibility for resolving this point.
  // Publish before it blocks so later stream operations can wait behind it.
  hrx_stream_submission_publish(stream, &submission);
  return iree_ok_status();
}

iree_status_t hrx_stream_host_operation_finish(
    hrx_stream_t stream, const hrx_stream_host_operation_t* operation,
    iree_status_t status) {
  if (iree_status_is_ok(status)) {
    status =
        iree_hal_semaphore_signal(operation->timeline, operation->signal_value,
                                  /*frontier=*/NULL);
  }
  if (!iree_status_is_ok(status)) {
    hrx_stream_fail(stream, status);
  }
  return status;
}

iree_status_t hrx_stream_flush_pending_with_locked_lane(
    hrx_stream_t stream, hrx_stream_lane_t* lane) {
  if (!iree_status_is_ok(stream->terminal_status)) {
    return iree_status_clone(stream->terminal_status);
  }
  if (!stream->pending_cb && !stream->pending_full_barrier) {
    return iree_ok_status();
  }
  hrx_stream_submission_t submission;
  IREE_RETURN_IF_ERROR(hrx_stream_submission_prepare_with_locked_lane(
      stream, lane, /*attaches_lane=*/false, &submission));
  const iree_hal_semaphore_list_t waits =
      hrx_stream_submission_waits(&submission);
  const iree_hal_semaphore_list_t signals =
      hrx_stream_submission_signals(&submission);
  iree_status_t status =
      stream->pending_cb
          ? hrx_stream_submit_recording(stream, submission.queue, waits,
                                        signals, /*terminal=*/NULL)
          : hrx_stream_submit_barrier(stream, submission.queue, waits, signals,
                                      /*terminal=*/NULL);
  if (iree_status_is_ok(status)) {
    hrx_stream_submission_publish_keep_lane_locked(stream, &submission);
  }
  return status;
}

hrx_status_t hrx_stream_flush(hrx_stream_t stream) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_stream_flush");
  if (!stream) {
    HRX_RETURN_AND_END_ZONE(
        z0, hrx_make_status(HRX_STATUS_INVALID_ARGUMENT, "stream is NULL"));
  }
  IREE_TRACE_ZONE_APPEND_VALUE_I64(
      z0, stream->pending_cb || stream->pending_full_barrier);
  HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(hrx_stream_flush_pending(
                                  stream, /*terminal=*/NULL)));
}

hrx_status_t hrx_stream_synchronize(hrx_stream_t stream,
                                    hrx_wait_flags_t flags) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_stream_synchronize");
  if (!stream) {
    HRX_RETURN_AND_END_ZONE(
        z0, hrx_make_status(HRX_STATUS_INVALID_ARGUMENT, "stream is NULL"));
  }
  if (flags & ~(HRX_WAIT_FLAG_YIELD | HRX_WAIT_FLAG_ACTIVE)) {
    HRX_RETURN_AND_END_ZONE(
        z0, hrx_make_status(HRX_STATUS_INVALID_ARGUMENT, "invalid wait flags"));
  }

  // Flush any pending work first.
  hrx_status_t status = hrx_stream_flush(stream);
  if (!hrx_status_is_ok(status)) {
    HRX_RETURN_AND_END_ZONE(z0, status);
  }

  HRX_RETURN_AND_END_ZONE(z0, hrx_stream_wait(stream, flags));
}

hrx_status_t hrx_stream_wait(hrx_stream_t stream, hrx_wait_flags_t flags) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_stream_wait");
  if (!stream) {
    HRX_RETURN_AND_END_ZONE(
        z0, hrx_make_status(HRX_STATUS_INVALID_ARGUMENT, "stream is NULL"));
  }
  if (flags & ~(HRX_WAIT_FLAG_YIELD | HRX_WAIT_FLAG_ACTIVE)) {
    HRX_RETURN_AND_END_ZONE(
        z0, hrx_make_status(HRX_STATUS_INVALID_ARGUMENT, "invalid wait flags"));
  }
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, stream->timepoint);
  iree_status_t status = iree_ok_status();
  if (stream->timepoint != 0) {
    status = hrx_status_to_iree(hrx_semaphore_wait(
        stream->semaphore, stream->timepoint, UINT64_MAX, flags));
  }
  hrx_stream_observe_wait_result(stream, status);
  status = iree_status_join(status,
                            hrx_runtime_profile_flush(stream->queue->device));
  HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(status));
}

hrx_status_t hrx_stream_query(hrx_stream_t stream, bool* complete) {
  if (!stream || !complete) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "stream or complete is NULL");
  }
  if (stream->timepoint == 0) {
    *complete = true;
    return hrx_ok_status();
  }
  uint64_t current = 0;
  iree_status_t status =
      iree_hal_semaphore_query(stream->semaphore->hal_semaphore, &current);
  if (!iree_status_is_ok(status)) {
    hrx_stream_lane_destroy_on_failed_observation(stream, status);
    return hrx_status_from_iree(status);
  }
  *complete = (current >= stream->timepoint);
  if (*complete) {
    hrx_stream_lane_offer_completed(stream);
  }
  return hrx_ok_status();
}

hrx_status_t hrx_stream_get_semaphore(hrx_stream_t stream,
                                      hrx_semaphore_t* semaphore) {
  if (!stream || !semaphore) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "stream or semaphore is NULL");
  }
  *semaphore = stream->semaphore;
  return hrx_ok_status();
}

hrx_status_t hrx_stream_get_device(hrx_stream_t stream, hrx_device_t* device) {
  if (!stream || !device) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "stream or device is NULL");
  }
  *device = stream->queue->device;
  return hrx_ok_status();
}

hrx_status_t hrx_stream_get_timeline_position(hrx_stream_t stream,
                                              hrx_timeline_point_t* position) {
  if (!stream || !position) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "stream or position is NULL");
  }
  position->semaphore = stream->semaphore;
  position->value = stream->timepoint;
  return hrx_ok_status();
}

enum { HRX_STREAM_INLINE_WAIT_COUNT = 8 };

typedef struct hrx_stream_wait_storage_t {
  // Mutable semaphore array used to canonicalize the wait set.
  iree_hal_semaphore_t** semaphores;
  // Mutable payload array parallel to |semaphores|.
  uint64_t* values;
  // Number of entries available in both arrays.
  iree_host_size_t capacity;
  // Owned coallocation, or NULL when the caller's inline arrays are used.
  void* allocation;
} hrx_stream_wait_storage_t;

static iree_status_t hrx_stream_wait_storage_initialize(
    iree_host_size_t point_count, iree_hal_semaphore_t** inline_semaphores,
    uint64_t* inline_values, hrx_stream_wait_storage_t* out_storage) {
  *out_storage = (hrx_stream_wait_storage_t){
      .semaphores = inline_semaphores,
      .values = inline_values,
  };
  if (!iree_host_size_checked_add(point_count, 1, &out_storage->capacity)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "stream wait point count overflow");
  }
  if (out_storage->capacity <= HRX_STREAM_INLINE_WAIT_COUNT + 1) {
    return iree_ok_status();
  }

  iree_host_size_t semaphore_bytes = 0;
  iree_host_size_t value_bytes = 0;
  iree_host_size_t value_offset = 0;
  iree_host_size_t total_bytes = 0;
  if (!iree_host_size_checked_mul(out_storage->capacity,
                                  sizeof(*out_storage->semaphores),
                                  &semaphore_bytes) ||
      !iree_host_size_checked_align(semaphore_bytes, iree_alignof(uint64_t),
                                    &value_offset) ||
      !iree_host_size_checked_mul(out_storage->capacity,
                                  sizeof(*out_storage->values), &value_bytes) ||
      !iree_host_size_checked_add(value_offset, value_bytes, &total_bytes)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "stream wait point storage overflow");
  }
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      iree_allocator_system(), total_bytes, &out_storage->allocation));
  out_storage->semaphores = (iree_hal_semaphore_t**)out_storage->allocation;
  out_storage->values =
      (uint64_t*)((uint8_t*)out_storage->allocation + value_offset);
  return iree_ok_status();
}

static void hrx_stream_wait_storage_deinitialize(
    hrx_stream_wait_storage_t* storage) {
  iree_allocator_free(iree_allocator_system(), storage->allocation);
  *storage = (hrx_stream_wait_storage_t){0};
}

static iree_status_t hrx_stream_validate_native_waits(
    hrx_stream_t stream, iree_hal_semaphore_list_t points,
    bool requires_independent_lane, iree_host_size_t* out_external_count) {
  *out_external_count = 0;
  if (!stream ||
      (points.count && (!points.semaphores || !points.payload_values))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "stream wait point list is invalid");
  }
  for (iree_host_size_t i = 0; i < points.count; ++i) {
    iree_hal_semaphore_t* semaphore = points.semaphores[i];
    const uint64_t value = points.payload_values[i];
    if (!semaphore) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "stream wait point semaphore is NULL");
    }
    if (!value) {
      continue;
    }
    if (semaphore == stream->semaphore->hal_semaphore) {
      if (value > stream->timepoint) {
        return iree_make_status(
            IREE_STATUS_FAILED_PRECONDITION,
            "stream cannot wait on a future point of its own timeline");
      }
      continue;
    }
    if (requires_independent_lane) {
      uint64_t current_value = 0;
      IREE_RETURN_IF_ERROR(iree_hal_semaphore_query(semaphore, &current_value));
      if (current_value >= value) {
        continue;
      }
    }
    ++*out_external_count;
  }
  return iree_ok_status();
}

static void hrx_stream_cancel_wait_lane(hrx_stream_lane_t* lane,
                                        bool attaches_lane) {
  if (!lane) {
    return;
  }
  if (attaches_lane) {
    hrx_stream_lane_cancel_reservation_locked(lane);
  } else {
    hrx_stream_lane_unlock(lane);
  }
}

static iree_status_t hrx_stream_submit_native_waits_in_place(
    hrx_stream_t stream, iree_hal_semaphore_list_t points,
    iree_host_size_t point_capacity, bool requires_independent_lane,
    iree_host_size_t external_count) {
  if (!external_count) {
    return iree_ok_status();
  }
  iree_host_size_t required_capacity = 0;
  if (!iree_host_size_checked_add(points.count, 1, &required_capacity) ||
      point_capacity < required_capacity) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "stream wait point storage is too small");
  }

  hrx_stream_lane_t* lane = NULL;
  bool attaches_lane = false;
  iree_status_t status = iree_ok_status();
  if (requires_independent_lane) {
    status = hrx_stream_lane_lock_for_wait(stream, &lane, &attaches_lane);
  }
  if (iree_status_is_ok(status) &&
      (stream->pending_cb || stream->pending_full_barrier)) {
    status = lane && !attaches_lane
                 ? hrx_stream_flush_pending_with_locked_lane(stream, lane)
                 : hrx_status_to_iree(hrx_stream_flush(stream));
  }
  if (!iree_status_is_ok(status)) {
    hrx_stream_cancel_wait_lane(lane, attaches_lane);
    return status;
  }

  hrx_stream_submission_t submission;
  status = lane ? hrx_stream_submission_prepare_with_locked_lane(
                      stream, lane, attaches_lane, &submission)
                : hrx_stream_submission_prepare(stream, &submission);
  if (!iree_status_is_ok(status)) {
    hrx_stream_cancel_wait_lane(lane, attaches_lane);
    return status;
  }

  iree_host_size_t wait_count = 0;
  for (iree_host_size_t i = 0; i < points.count; ++i) {
    iree_hal_semaphore_t* semaphore = points.semaphores[i];
    const uint64_t value = points.payload_values[i];
    if (!value || semaphore == submission.timeline) {
      continue;
    }
    if (requires_independent_lane) {
      uint64_t current_value = 0;
      status = iree_hal_semaphore_query(semaphore, &current_value);
      if (!iree_status_is_ok(status)) {
        break;
      }
      if (current_value >= value) {
        continue;
      }
    }
    // Compact only toward lower indices. This keeps unread input entries
    // intact when |points| is caller-owned storage used for both input and
    // canonical output.
    iree_host_size_t wait_index = 0;
    while (wait_index < wait_count &&
           points.semaphores[wait_index] != semaphore) {
      ++wait_index;
    }
    if (wait_index == wait_count) {
      points.semaphores[wait_count] = semaphore;
      points.payload_values[wait_count++] = value;
    } else {
      points.payload_values[wait_index] =
          iree_max(points.payload_values[wait_index], value);
    }
  }
  if (iree_status_is_ok(status) && submission.predecessor_value) {
    points.semaphores[wait_count] = submission.timeline;
    points.payload_values[wait_count++] = submission.predecessor_value;
  }
  const iree_hal_semaphore_list_t waits = {
      .count = wait_count,
      .semaphores = points.semaphores,
      .payload_values = points.payload_values,
  };
  const iree_hal_semaphore_list_t signals =
      hrx_stream_submission_signals(&submission);
  if (iree_status_is_ok(status)) {
    status = iree_hal_queue_barrier(submission.queue, waits, signals,
                                    /*barriers=*/NULL,
                                    IREE_HAL_QUEUE_BARRIER_FLAG_NONE);
  }
  if (!iree_status_is_ok(status)) {
    hrx_stream_submission_reject(stream, &submission);
    return status;
  }
  return hrx_stream_submission_publish_and_flush(stream, &submission);
}

hrx_status_t hrx_stream_wait_on_many(hrx_stream_t stream,
                                     const hrx_timeline_point_t* positions,
                                     size_t position_count) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_stream_wait_on_many");
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, position_count);
  if (!stream) {
    HRX_RETURN_AND_END_ZONE(
        z0, hrx_make_status(HRX_STATUS_INVALID_ARGUMENT, "stream is NULL"));
  }
  if (position_count && !positions) {
    HRX_RETURN_AND_END_ZONE(z0,
                            hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                                            "timeline point storage is NULL"));
  }
  iree_host_size_t external_count = 0;
  for (size_t i = 0; i < position_count; ++i) {
    if (!positions[i].semaphore) {
      HRX_RETURN_AND_END_ZONE(
          z0, hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                              "timeline point semaphore is NULL"));
    }
    if (positions[i].semaphore == stream->semaphore &&
        positions[i].value > stream->timepoint) {
      HRX_RETURN_AND_END_ZONE(
          z0, hrx_make_status(
                  HRX_STATUS_FAILED_PRECONDITION,
                  "stream cannot wait on a future point of its own timeline"));
    }
    if (positions[i].value && positions[i].semaphore != stream->semaphore) {
      ++external_count;
    }
  }
  if (!position_count) {
    HRX_RETURN_AND_END_ZONE(z0, hrx_ok_status());
  }
  if (!external_count) {
    HRX_RETURN_AND_END_ZONE(z0, hrx_stream_flush(stream));
  }

  iree_hal_semaphore_t* inline_semaphores[HRX_STREAM_INLINE_WAIT_COUNT + 1];
  uint64_t inline_values[HRX_STREAM_INLINE_WAIT_COUNT + 1];
  hrx_stream_wait_storage_t storage;
  iree_status_t status = hrx_stream_wait_storage_initialize(
      external_count, inline_semaphores, inline_values, &storage);
  if (iree_status_is_ok(status)) {
    iree_host_size_t point_index = 0;
    for (size_t i = 0; i < position_count; ++i) {
      if (!positions[i].value || positions[i].semaphore == stream->semaphore) {
        continue;
      }
      storage.semaphores[point_index] = positions[i].semaphore->hal_semaphore;
      storage.values[point_index++] = positions[i].value;
    }
    status = hrx_stream_submit_native_waits_in_place(
        stream,
        (iree_hal_semaphore_list_t){
            .count = external_count,
            .semaphores = storage.semaphores,
            .payload_values = storage.values,
        },
        storage.capacity, /*requires_independent_lane=*/false, external_count);
  }
  hrx_stream_wait_storage_deinitialize(&storage);
  HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(status));
}

hrx_status_t hrx_stream_wait_on(hrx_stream_t stream,
                                hrx_timeline_point_t position) {
  return hrx_stream_wait_on_many(stream, &position, 1);
}

iree_status_t hrx_stream_wait_on_native(hrx_stream_t stream,
                                        iree_hal_semaphore_t* semaphore,
                                        uint64_t value,
                                        bool requires_independent_lane) {
  const iree_hal_semaphore_list_t point = {
      .count = 1,
      .semaphores = &semaphore,
      .payload_values = &value,
  };
  return hrx_stream_wait_on_native_many(stream, point,
                                        requires_independent_lane);
}

iree_status_t hrx_stream_wait_on_native_many(hrx_stream_t stream,
                                             iree_hal_semaphore_list_t points,
                                             bool requires_independent_lane) {
  iree_host_size_t external_count = 0;
  IREE_RETURN_IF_ERROR(hrx_stream_validate_native_waits(
      stream, points, requires_independent_lane, &external_count));
  if (!external_count) {
    return iree_ok_status();
  }

  iree_hal_semaphore_t* inline_semaphores[HRX_STREAM_INLINE_WAIT_COUNT + 1];
  uint64_t inline_values[HRX_STREAM_INLINE_WAIT_COUNT + 1];
  hrx_stream_wait_storage_t storage;
  IREE_RETURN_IF_ERROR(hrx_stream_wait_storage_initialize(
      external_count, inline_semaphores, inline_values, &storage));

  iree_host_size_t copied_count = 0;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < points.count && iree_status_is_ok(status);
       ++i) {
    iree_hal_semaphore_t* semaphore = points.semaphores[i];
    const uint64_t value = points.payload_values[i];
    if (!value || semaphore == stream->semaphore->hal_semaphore) {
      continue;
    }
    if (requires_independent_lane) {
      uint64_t current_value = 0;
      status = iree_hal_semaphore_query(semaphore, &current_value);
      if (!iree_status_is_ok(status)) {
        break;
      }
      if (current_value >= value) {
        continue;
      }
    }
    storage.semaphores[copied_count] = semaphore;
    storage.values[copied_count++] = value;
  }
  if (iree_status_is_ok(status) && copied_count) {
    status = hrx_stream_submit_native_waits_in_place(
        stream,
        (iree_hal_semaphore_list_t){
            .count = copied_count,
            .semaphores = storage.semaphores,
            .payload_values = storage.values,
        },
        storage.capacity, requires_independent_lane, copied_count);
  }
  hrx_stream_wait_storage_deinitialize(&storage);
  return status;
}

iree_status_t hrx_stream_wait_on_native_many_in_place(
    hrx_stream_t stream, iree_hal_semaphore_list_t points,
    iree_host_size_t point_capacity, bool requires_independent_lane) {
  iree_host_size_t external_count = 0;
  IREE_RETURN_IF_ERROR(hrx_stream_validate_native_waits(
      stream, points, requires_independent_lane, &external_count));
  return hrx_stream_submit_native_waits_in_place(stream, points, point_capacity,
                                                 requires_independent_lane,
                                                 external_count);
}

void hrx_stream_fail(hrx_stream_t stream, const iree_status_t status) {
  if (iree_status_is_ok(stream->terminal_status)) {
    stream->terminal_status = iree_status_clone(status);
  }
  iree_hal_semaphore_fail(stream->semaphore->hal_semaphore,
                          iree_status_clone(status));
  hrx_stream_lane_destroy_on_failed_observation(stream, status);
}

iree_status_t hrx_stream_queue_host_call(hrx_stream_t stream,
                                         iree_hal_host_call_t call,
                                         const uint64_t args[4],
                                         iree_hal_host_call_flags_t flags,
                                         uint64_t* out_timepoint) {
  if (out_timepoint) {
    *out_timepoint = 0;
  }
  if (!stream || !call.fn || !args) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "stream host call is invalid");
  }
  IREE_RETURN_IF_ERROR(hrx_status_to_iree(hrx_stream_flush(stream)));
  hrx_stream_submission_t submission;
  IREE_RETURN_IF_ERROR(hrx_stream_submission_prepare(stream, &submission));
  const iree_hal_semaphore_list_t waits =
      hrx_stream_submission_waits(&submission);
  const iree_hal_semaphore_list_t signals =
      hrx_stream_submission_signals(&submission);
  iree_status_t status = iree_hal_queue_host_call(submission.queue, waits,
                                                  signals, call, args, flags);
  if (iree_status_is_ok(status)) {
    status = hrx_stream_submission_publish_and_flush(stream, &submission);
    if (out_timepoint) {
      *out_timepoint = submission.signal_value;
    }
  } else {
    hrx_stream_submission_reject(stream, &submission);
  }
  return status;
}

//===----------------------------------------------------------------------===//
// Stream operations (record into pending CB)
//===----------------------------------------------------------------------===//

hrx_status_t hrx_stream_fill_buffer(hrx_stream_t stream, hrx_buffer_t buffer,
                                    size_t offset, const void* pattern,
                                    size_t pattern_size,
                                    const hrx_fill_region_t* region) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_stream_fill_buffer");
  if (!stream || !buffer || !pattern || !region) {
    HRX_RETURN_AND_END_ZONE(
        z0, hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                            "stream, buffer, pattern, or region is NULL"));
  }
  const iree_hal_fill_region_t hal_region = hrx_fill_region_to_hal(region);
  if (!iree_hal_transfer_range_fits(offset, region->row_length,
                                    region->row_count, region->slice_count,
                                    &hal_region.target_strides, buffer->size)) {
    HRX_RETURN_AND_END_ZONE(z0, hrx_make_status(HRX_STATUS_OUT_OF_RANGE,
                                                "fill exceeds buffer size"));
  }
  HRX_TRACE_ZONE_APPEND_BYTES(
      z0, region->row_length * region->row_count * region->slice_count);
  iree_hal_buffer_ref_t target_ref = iree_hal_make_buffer_ref(
      buffer->hal_buffer, offset,
      iree_hal_transfer_range_length(region->row_length, region->row_count,
                                     region->slice_count,
                                     &hal_region.target_strides));
  iree_hal_command_buffer_t* command_buffer = NULL;
  iree_status_t iree_status = hrx_stream_prepare_recording(
      stream, IREE_HAL_COMMAND_CATEGORY_TRANSFER, &command_buffer);
  if (iree_status_is_ok(iree_status)) {
    iree_status = iree_hal_command_buffer_fill_buffer(
        command_buffer, target_ref, pattern, (iree_host_size_t)pattern_size,
        &hal_region, /*flags=*/0);
  }
  hrx_stream_finish_command(stream, command_buffer,
                            iree_status_is_ok(iree_status));
  HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(iree_status));
}

hrx_status_t hrx_stream_fill_buffer_linear(hrx_stream_t stream,
                                           hrx_buffer_t buffer, size_t offset,
                                           size_t size, const void* pattern,
                                           size_t pattern_size) {
  const hrx_fill_region_t region = {
      .row_length = size, .row_count = 1, .slice_count = 1};
  return hrx_stream_fill_buffer(stream, buffer, offset, pattern, pattern_size,
                                &region);
}

hrx_status_t hrx_stream_copy_buffer(hrx_stream_t stream, hrx_buffer_t src,
                                    size_t src_offset, hrx_buffer_t dst,
                                    size_t dst_offset,
                                    const hrx_transfer_region_t* region) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_stream_copy_buffer");
  if (!stream || !src || !dst || !region) {
    HRX_RETURN_AND_END_ZONE(
        z0, hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                            "stream, src, dst, or region is NULL"));
  }
  const iree_hal_transfer_region_t hal_region =
      hrx_transfer_region_to_hal(region);
  if (!iree_hal_transfer_range_fits(src_offset, region->row_length,
                                    region->row_count, region->slice_count,
                                    &hal_region.source_strides, src->size) ||
      !iree_hal_transfer_range_fits(dst_offset, region->row_length,
                                    region->row_count, region->slice_count,
                                    &hal_region.target_strides, dst->size)) {
    HRX_RETURN_AND_END_ZONE(z0, hrx_make_status(HRX_STATUS_OUT_OF_RANGE,
                                                "copy exceeds buffer size"));
  }
  HRX_TRACE_ZONE_APPEND_BYTES(z0, iree_hal_transfer_region_length(&hal_region));
  iree_hal_buffer_ref_t source_ref = iree_hal_make_buffer_ref(
      src->hal_buffer, src_offset,
      iree_hal_transfer_range_length(region->row_length, region->row_count,
                                     region->slice_count,
                                     &hal_region.source_strides));
  iree_hal_buffer_ref_t target_ref = iree_hal_make_buffer_ref(
      dst->hal_buffer, dst_offset,
      iree_hal_transfer_range_length(region->row_length, region->row_count,
                                     region->slice_count,
                                     &hal_region.target_strides));
  iree_hal_command_buffer_t* command_buffer = NULL;
  iree_status_t iree_status = hrx_stream_prepare_recording(
      stream, IREE_HAL_COMMAND_CATEGORY_TRANSFER, &command_buffer);
  if (iree_status_is_ok(iree_status)) {
    iree_status = iree_hal_command_buffer_copy_buffer(
        command_buffer, source_ref, target_ref, &hal_region, /*flags=*/0);
  }
  hrx_stream_finish_command(stream, command_buffer,
                            iree_status_is_ok(iree_status));
  HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(iree_status));
}

hrx_status_t hrx_stream_copy_buffer_linear(hrx_stream_t stream,
                                           hrx_buffer_t src, size_t src_offset,
                                           hrx_buffer_t dst, size_t dst_offset,
                                           size_t size) {
  const hrx_transfer_region_t region = {
      .row_length = size, .row_count = 1, .slice_count = 1};
  return hrx_stream_copy_buffer(stream, src, src_offset, dst, dst_offset,
                                &region);
}

hrx_status_t hrx_stream_update_buffer(hrx_stream_t stream,
                                      const void* host_data,
                                      size_t host_data_size, hrx_buffer_t dst,
                                      size_t dst_offset,
                                      const hrx_transfer_region_t* region) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_stream_update_buffer");
  if (!stream || !host_data || !dst || !region) {
    HRX_RETURN_AND_END_ZONE(
        z0, hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                            "stream, host_data, dst, or region is NULL"));
  }
  const iree_hal_transfer_region_t hal_region =
      hrx_transfer_region_to_hal(region);
  if (!iree_hal_transfer_range_fits(
          0, region->row_length, region->row_count, region->slice_count,
          &hal_region.source_strides, host_data_size) ||
      !iree_hal_transfer_range_fits(dst_offset, region->row_length,
                                    region->row_count, region->slice_count,
                                    &hal_region.target_strides, dst->size)) {
    HRX_RETURN_AND_END_ZONE(
        z0, hrx_make_status(HRX_STATUS_OUT_OF_RANGE,
                            "update exceeds source or destination size"));
  }
  HRX_TRACE_ZONE_APPEND_BYTES(z0, iree_hal_transfer_region_length(&hal_region));
  if (iree_hal_transfer_region_length(&hal_region) >
      IREE_HAL_COMMAND_BUFFER_MAX_UPDATE_SIZE) {
    const iree_hal_transfer_operation_t operation = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE,
        .update =
            {
                .source_buffer = host_data,
                .target_buffer = dst->hal_buffer,
                .target_offset = (iree_device_size_t)dst_offset,
                .region = &hal_region,
            },
    };
    HRX_RETURN_AND_END_ZONE(z0,
                            hrx_stream_transfer_operation(stream, &operation));
  }
  iree_hal_buffer_ref_t target_ref = iree_hal_make_buffer_ref(
      dst->hal_buffer, dst_offset,
      iree_hal_transfer_range_length(region->row_length, region->row_count,
                                     region->slice_count,
                                     &hal_region.target_strides));
  iree_hal_command_buffer_t* command_buffer = NULL;
  iree_status_t iree_status = hrx_stream_prepare_recording(
      stream, IREE_HAL_COMMAND_CATEGORY_TRANSFER, &command_buffer);
  if (iree_status_is_ok(iree_status)) {
    iree_status = iree_hal_command_buffer_update_buffer(
        command_buffer, host_data, (iree_host_size_t)0, target_ref, &hal_region,
        /*flags=*/0);
  }
  hrx_stream_finish_command(stream, command_buffer,
                            iree_status_is_ok(iree_status));
  HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(iree_status));
}

hrx_status_t hrx_stream_update_buffer_linear(hrx_stream_t stream,
                                             const void* host_data,
                                             size_t host_data_size,
                                             hrx_buffer_t dst,
                                             size_t dst_offset) {
  const hrx_transfer_region_t region = {
      .row_length = host_data_size, .row_count = 1, .slice_count = 1};
  return hrx_stream_update_buffer(stream, host_data, host_data_size, dst,
                                  dst_offset, &region);
}

hrx_status_t hrx_stream_dispatch(hrx_stream_t stream,
                                 hrx_executable_t executable,
                                 uint32_t export_ordinal,
                                 const hrx_dispatch_config_t* config,
                                 const void* constants, size_t constants_size,
                                 const hrx_buffer_ref_t* bindings,
                                 size_t binding_count, uint32_t flags) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_stream_dispatch");
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, export_ordinal);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, binding_count);
  if (!stream || !executable || !config || (binding_count > 0 && !bindings) ||
      (constants_size > 0 && !constants)) {
    HRX_RETURN_AND_END_ZONE(
        z0,
        hrx_make_status(
            HRX_STATUS_INVALID_ARGUMENT,
            "stream, executable, config, constants, or bindings are invalid"));
  }

  hrx_dispatch_storage_t dispatch_storage;
  iree_status_t iree_status = hrx_dispatch_storage_initialize(
      stream->queue, executable, export_ordinal, config, constants,
      constants_size, bindings, binding_count, flags, &dispatch_storage);
  iree_hal_command_buffer_t* command_buffer = NULL;
  bool recording_attempted = false;
  if (iree_status_is_ok(iree_status)) {
    recording_attempted = true;
    iree_status = hrx_stream_prepare_recording(
        stream, IREE_HAL_COMMAND_CATEGORY_DISPATCH, &command_buffer);
  }
  if (iree_status_is_ok(iree_status)) {
    iree_status =
        hrx_dispatch_storage_record(command_buffer, &dispatch_storage);
  }
  hrx_dispatch_storage_deinitialize(&dispatch_storage);
  if (recording_attempted) {
    hrx_stream_finish_command(stream, command_buffer,
                              iree_status_is_ok(iree_status));
  }
  HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(iree_status));
}

static hrx_status_t hrx_stream_apply_barrier(hrx_stream_t stream,
                                             const hrx_barrier_t* barrier,
                                             bool flush) {
  if (!stream) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT, "stream is NULL");
  }
  if (!iree_status_is_ok(stream->terminal_status)) {
    return hrx_status_from_iree(iree_status_clone(stream->terminal_status));
  }
  if (!flush && !barrier && !stream->pending_cb) {
    // Full barriers have no borrowed operands and are idempotent until the
    // next command. Defer the choice of submission path until then.
    stream->pending_full_barrier = true;
    return hrx_ok_status();
  }

  hrx_barrier_storage_t storage;
  const iree_hal_barrier_t* native = &hrx_stream_full_barrier;
  iree_status_t status = iree_ok_status();
  if (barrier) {
    const hrx_barrier_list_t list = {.count = 1, .values = barrier};
    const hrx_queue_barriers_t barriers = {.before = &list};
    status = hrx_barrier_storage_initialize(&barriers, &storage);
    if (!iree_status_is_ok(status)) {
      return hrx_status_from_iree(status);
    }
    native = storage.barriers.before->values;
  }
  if (flush) {
    status = hrx_stream_flush_pending(stream, native);
  } else {
    iree_hal_command_buffer_t* command_buffer = NULL;
    status =
        hrx_stream_prepare_recording(stream, /*categories=*/0, &command_buffer);
    if (iree_status_is_ok(status)) {
      status = iree_hal_command_buffer_barrier(command_buffer, native);
    }
    hrx_stream_finish_command(stream, command_buffer,
                              iree_status_is_ok(status));
  }
  if (barrier) {
    hrx_barrier_storage_deinitialize(&storage);
  }
  return hrx_status_from_iree(status);
}

hrx_status_t hrx_stream_barrier(hrx_stream_t stream,
                                const hrx_barrier_t* barrier) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_stream_barrier");
  HRX_RETURN_AND_END_ZONE(z0, hrx_stream_apply_barrier(stream, barrier, false));
}

hrx_status_t hrx_stream_flush_with_barrier(hrx_stream_t stream,
                                           const hrx_barrier_t* barrier) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_stream_flush_with_barrier");
  HRX_RETURN_AND_END_ZONE(z0, hrx_stream_apply_barrier(stream, barrier, true));
}
