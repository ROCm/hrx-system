// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0
//
// Event implementation. An event owns one immutable snapshot of an accepted
// stream point. Re-record atomically replaces that snapshot without changing
// waits and queries that already retained the preceding point.

#include <stdlib.h>
#include <string.h>

#include "hrx_internal.h"

//===----------------------------------------------------------------------===//
// Point ownership
//===----------------------------------------------------------------------===//

void hrx_event_point_release(hrx_event_point_t* point) {
  if (!point) {
    return;
  }
  if (point->timestamp_slot) {
    hrx_event_timestamp_slot_release(point->timestamp_slot, point->semaphore,
                                     point->value);
  }
  iree_hal_semaphore_release(point->semaphore);
  hrx_device_release(point->device);
  memset(point, 0, sizeof(*point));
}

void hrx_event_snapshot(hrx_event_t event, hrx_event_point_t* out_point,
                        uint64_t* out_generation) {
  memset(out_point, 0, sizeof(*out_point));
  iree_slim_mutex_lock(&event->mutex);
  *out_point = event->point;
  iree_hal_semaphore_retain(out_point->semaphore);
  hrx_device_retain(out_point->device);
  hrx_event_timestamp_slot_retain(out_point->timestamp_slot);
  if (out_generation) {
    *out_generation = event->generation;
  }
  iree_slim_mutex_unlock(&event->mutex);
}

uint64_t hrx_event_generation(hrx_event_t event) {
  if (!event) {
    return 0;
  }
  iree_slim_mutex_lock(&event->mutex);
  const uint64_t generation = event->generation;
  iree_slim_mutex_unlock(&event->mutex);
  return generation;
}

iree_status_t hrx_event_record_native(hrx_event_t event,
                                      iree_hal_queue_t* queue,
                                      iree_hal_semaphore_list_t waits,
                                      iree_hal_semaphore_list_t signals,
                                      bool requires_independent_lane,
                                      uint64_t* out_generation) {
  *out_generation = 0;
  hrx_device_t recording_device = event->device;
  const iree_hal_queue_family_t* recording_family =
      iree_hal_queue_family(queue);
  iree_slim_mutex_lock(&event->mutex);
  if (event->generation == UINT64_MAX) {
    iree_slim_mutex_unlock(&event->mutex);
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "event generation exhausted");
  }

  const bool timing_enabled = !(event->flags & HRX_EVENT_FLAG_DISABLE_TIMING);
  const bool has_timestamp_domain =
      hrx_event_timestamp_domain_query(
          iree_hal_queue_family_spec(recording_family))
          .frequency_hz != 0;
  iree_status_t status = iree_ok_status();
  hrx_event_timestamp_slot_t* slot = NULL;
  if (timing_enabled && has_timestamp_domain) {
    if (!event->point.timestamp_slot ||
        event->point.device != recording_device) {
      iree_hal_pool_t* source = NULL;
      status = hrx_mem_pool_backing_retain_allocation_source(
          recording_device, HRX_MEMORY_TYPE_HOST_LOCAL,
          HRX_BUFFER_USAGE_DEFAULT, &source);
      if (iree_status_is_ok(status)) {
        hrx_event_timestamp_pool_set_source(&recording_device->event_timestamps,
                                            source);
      }
      iree_hal_pool_release(source);
    }
    if (iree_status_is_ok(status)) {
      status = hrx_event_timestamp_pool_acquire(
          &recording_device->event_timestamps, &slot);
    }
  }

  if (iree_status_is_ok(status)) {
    if (slot) {
      status = iree_hal_queue_timestamp(
          queue, waits, signals, hrx_event_timestamp_slot_buffer(slot),
          hrx_event_timestamp_slot_offset(slot), /*barriers=*/NULL,
          IREE_HAL_TIMESTAMP_FLAG_NONE);
    } else {
      static const iree_hal_barrier_list_t empty_list = {0};
      static const iree_hal_queue_barriers_t empty_barriers = {
          &empty_list,
          &empty_list,
      };
      status = iree_hal_queue_barrier(queue, waits, signals, &empty_barriers,
                                      IREE_HAL_QUEUE_BARRIER_FLAG_NONE);
    }
  }

  hrx_event_point_t previous_point = {0};
  if (iree_status_is_ok(status)) {
    hrx_event_point_t point = {
        .semaphore = signals.semaphores[0],
        .value = signals.payload_values[0],
        .device = recording_device,
        .timestamp_slot = slot,
        .timestamp_family = slot ? recording_family : NULL,
        .requires_independent_lane = requires_independent_lane,
    };
    iree_hal_semaphore_retain(point.semaphore);
    hrx_device_retain(point.device);
    previous_point = event->point;
    event->point = point;
    *out_generation = ++event->generation;
    slot = NULL;
  }
  iree_slim_mutex_unlock(&event->mutex);

  hrx_event_point_release(&previous_point);
  hrx_event_timestamp_slot_release(slot, NULL, 0);
  return status;
}

//===----------------------------------------------------------------------===//
// Lifecycle
//===----------------------------------------------------------------------===//

hrx_status_t hrx_event_create(hrx_device_t device, hrx_event_flags_t flags,
                              hrx_event_t* out_event) {
  if (!device || !out_event) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "device or out_event is NULL");
  }

  hrx_event_s* event = (hrx_event_s*)calloc(1, sizeof(*event));
  if (!event) {
    return hrx_make_status(HRX_STATUS_OUT_OF_MEMORY,
                           "failed to allocate event");
  }

  iree_atomic_ref_count_init(&event->ref_count);
  iree_slim_mutex_initialize(&event->mutex);
  event->flags = flags;
  event->device = device;
  hrx_device_retain(device);

  *out_event = event;
  return hrx_ok_status();
}

void hrx_event_retain(hrx_event_t event) {
  if (event) {
    iree_atomic_ref_count_inc(&event->ref_count);
  }
}

void hrx_event_release(hrx_event_t event) {
  if (!event) {
    return;
  }
  if (iree_atomic_ref_count_dec(&event->ref_count) == 1) {
    hrx_event_point_release(&event->point);
    hrx_device_release(event->device);
    iree_slim_mutex_deinitialize(&event->mutex);
    free(event);
  }
}

//===----------------------------------------------------------------------===//
// Record
//===----------------------------------------------------------------------===//

// Retains the stream's current canonical point. The caller has already
// published pending recording, and every immediate stream operation flushes
// its exact accepted queue before returning success.
static void hrx_event_retain_stream_point(hrx_stream_t stream,
                                          hrx_event_point_t* out_point) {
  memset(out_point, 0, sizeof(*out_point));
  out_point->semaphore = stream->semaphore->hal_semaphore;
  iree_hal_semaphore_retain(out_point->semaphore);
  out_point->value = stream->timepoint;
  out_point->device = stream->queue->device;
  hrx_device_retain(out_point->device);

  out_point->requires_independent_lane = hrx_stream_has_lane(stream);
}

// Captures a tick after the stream's accepted prefix. A successful queue call
// owns |out_point| even if a later publication-side operation fails.
static iree_status_t hrx_event_enqueue_timestamp(hrx_event_t event,
                                                 hrx_stream_t stream,
                                                 hrx_event_point_t* out_point) {
  memset(out_point, 0, sizeof(*out_point));
  const iree_hal_queue_family_t* family =
      iree_hal_queue_family(stream->hal_queue);
  if (!hrx_event_timestamp_domain_query(iree_hal_queue_family_spec(family))
           .frequency_hz) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "recording queue family has no timestamp clock");
  }

  hrx_device_t device = stream->queue->device;
  if (!event->point.timestamp_slot || event->point.device != device) {
    // First timed use on a device supplies the timestamp pool's allocation
    // source lazily. The pool ignores later attempts once its source is set.
    iree_hal_pool_t* source = NULL;
    IREE_RETURN_IF_ERROR(hrx_mem_pool_backing_retain_allocation_source(
        device, HRX_MEMORY_TYPE_HOST_LOCAL, HRX_BUFFER_USAGE_DEFAULT, &source));
    hrx_event_timestamp_pool_set_source(&device->event_timestamps, source);
    iree_hal_pool_release(source);
  }

  hrx_event_timestamp_slot_t* slot = NULL;
  IREE_RETURN_IF_ERROR(
      hrx_event_timestamp_pool_acquire(&device->event_timestamps, &slot));

  hrx_stream_submission_t submission;
  iree_status_t status = hrx_stream_submission_prepare(stream, &submission);
  if (!iree_status_is_ok(status)) {
    hrx_event_timestamp_slot_release(slot, NULL, 0);
    return status;
  }

  const iree_hal_semaphore_list_t waits =
      hrx_stream_submission_waits(&submission);
  const iree_hal_semaphore_list_t signals =
      hrx_stream_submission_signals(&submission);
  status = iree_hal_queue_timestamp(
      submission.queue, waits, signals, hrx_event_timestamp_slot_buffer(slot),
      hrx_event_timestamp_slot_offset(slot), /*barriers=*/NULL,
      IREE_HAL_TIMESTAMP_FLAG_NONE);
  if (!iree_status_is_ok(status)) {
    hrx_stream_submission_reject(stream, &submission);
    hrx_event_timestamp_slot_release(slot, NULL, 0);
    return status;
  }

  out_point->semaphore = submission.timeline;
  iree_hal_semaphore_retain(out_point->semaphore);
  out_point->value = submission.signal_value;
  out_point->device = device;
  hrx_device_retain(out_point->device);
  out_point->timestamp_slot = slot;
  out_point->timestamp_family = family;
  out_point->requires_independent_lane = submission.lane != NULL;
  return hrx_stream_submission_publish_and_flush(stream, &submission);
}

iree_status_t hrx_event_record_stream(hrx_event_t event, hrx_stream_t stream,
                                      bool isolated, uint64_t* out_generation) {
  if (out_generation) {
    *out_generation = 0;
  }
  // Serialize the full record transaction. A rejected record preserves both
  // the preceding point and generation; an accepted one replaces them once.
  iree_slim_mutex_lock(&event->mutex);
  if (event->generation == UINT64_MAX) {
    iree_slim_mutex_unlock(&event->mutex);
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "event generation exhausted");
  }

  iree_status_t status = hrx_status_to_iree(hrx_stream_flush(stream));
  hrx_event_point_t next_point = {0};
  if (iree_status_is_ok(status)) {
    if (event->flags & HRX_EVENT_FLAG_DISABLE_TIMING) {
      hrx_event_retain_stream_point(stream, &next_point);
    } else {
      status = hrx_event_enqueue_timestamp(event, stream, &next_point);
    }
  }

  hrx_event_point_t previous_point = {0};
  if (next_point.semaphore) {
    next_point.requires_independent_lane |= isolated;
    previous_point = event->point;
    event->point = next_point;
    memset(&next_point, 0, sizeof(next_point));
    ++event->generation;
    if (out_generation) {
      *out_generation = event->generation;
    }
  }
  iree_slim_mutex_unlock(&event->mutex);

  hrx_event_point_release(&previous_point);
  hrx_event_point_release(&next_point);
  return status;
}

hrx_status_t hrx_event_record(hrx_event_t event, hrx_stream_t stream) {
  if (!event || !stream) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "event or stream is NULL");
  }
  return hrx_status_from_iree(hrx_event_record_stream(
      event, stream, /*isolated=*/false, /*out_generation=*/NULL));
}

//===----------------------------------------------------------------------===//
// Query and synchronization
//===----------------------------------------------------------------------===//

static iree_status_t hrx_event_point_query(const hrx_event_point_t* point,
                                           bool* out_complete) {
  if (!point->semaphore || point->value == 0) {
    *out_complete = true;
    return iree_ok_status();
  }
  uint64_t current = 0;
  IREE_RETURN_IF_ERROR(iree_hal_semaphore_query(point->semaphore, &current));
  *out_complete = current >= point->value;
  return iree_ok_status();
}

hrx_status_t hrx_event_query(hrx_event_t event, bool* complete) {
  if (!event || !complete) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "event or complete is NULL");
  }

  hrx_event_point_t point;
  hrx_event_snapshot(event, &point, /*out_generation=*/NULL);
  iree_status_t status = hrx_event_point_query(&point, complete);
  hrx_event_point_release(&point);
  return hrx_status_from_iree(status);
}

hrx_status_t hrx_event_synchronize(hrx_event_t event, hrx_wait_flags_t flags) {
  if (!event) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT, "event is NULL");
  }
  if (flags & ~(HRX_WAIT_FLAG_YIELD | HRX_WAIT_FLAG_ACTIVE)) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT, "invalid wait flags");
  }

  hrx_event_point_t point;
  hrx_event_snapshot(event, &point, /*out_generation=*/NULL);
  iree_status_t status = iree_ok_status();
  if (point.semaphore && point.value > 0) {
    status = iree_hal_semaphore_wait(point.semaphore, point.value,
                                     iree_infinite_timeout(), flags);
  }
  hrx_device_t device = point.device ? point.device : event->device;
  status = iree_status_join(status, hrx_runtime_profile_flush(device));
  hrx_event_point_release(&point);
  return hrx_status_from_iree(status);
}

//===----------------------------------------------------------------------===//
// Elapsed time
//===----------------------------------------------------------------------===//

hrx_status_t hrx_event_elapsed_time(hrx_event_t start, hrx_event_t stop,
                                    float* ms) {
  if (!start || !stop || !ms) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "start, stop, or ms is NULL");
  }
  if ((start->flags & HRX_EVENT_FLAG_DISABLE_TIMING) ||
      (stop->flags & HRX_EVENT_FLAG_DISABLE_TIMING)) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "cannot measure elapsed time with timing disabled");
  }

  hrx_event_point_t start_point;
  hrx_event_point_t stop_point;
  hrx_event_snapshot(start, &start_point, /*out_generation=*/NULL);
  hrx_event_snapshot(stop, &stop_point, /*out_generation=*/NULL);

  iree_status_t status = iree_ok_status();
  if (!start_point.timestamp_slot || !stop_point.timestamp_slot) {
    status = iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "events must be recorded before measuring elapsed time");
  } else if (start_point.timestamp_family != stop_point.timestamp_family) {
    status =
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "event timestamps belong to different queue families");
  }

  bool start_complete = false;
  bool stop_complete = false;
  if (iree_status_is_ok(status)) {
    status = hrx_event_point_query(&start_point, &start_complete);
  }
  if (iree_status_is_ok(status) && !start_complete) {
    status = iree_make_status(IREE_STATUS_UNAVAILABLE,
                              "start event has not completed");
  }
  if (iree_status_is_ok(status)) {
    status = hrx_event_point_query(&stop_point, &stop_complete);
  }
  if (iree_status_is_ok(status) && !stop_complete) {
    status = iree_make_status(IREE_STATUS_UNAVAILABLE,
                              "stop event has not completed");
  }
  if (iree_status_is_ok(status)) {
    status = hrx_event_timestamp_elapsed_ms(
        hrx_event_timestamp_domain_query(
            iree_hal_queue_family_spec(start_point.timestamp_family)),
        start_point.timestamp_slot, stop_point.timestamp_slot, ms);
  }

  hrx_event_point_release(&stop_point);
  hrx_event_point_release(&start_point);
  return hrx_status_from_iree(status);
}

//===----------------------------------------------------------------------===//
// Stream wait event
//===----------------------------------------------------------------------===//

hrx_status_t hrx_stream_wait_event(hrx_stream_t stream, hrx_event_t event) {
  if (!stream || !event) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "stream or event is NULL");
  }

  hrx_event_point_t point;
  hrx_event_snapshot(event, &point, /*out_generation=*/NULL);
  iree_status_t status = iree_ok_status();
  if (point.semaphore && point.value > 0) {
    status = hrx_stream_wait_on_native(stream, point.semaphore, point.value,
                                       point.requires_independent_lane);
  }
  hrx_event_point_release(&point);
  return hrx_status_from_iree(status);
}
