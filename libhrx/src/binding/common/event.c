// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/event.h"

#include "common/context.h"
#include "common/device.h"
#include "common/graph.h"
#include "common/hrx_bridge.h"
#include "common/stream.h"
#include "libhrx/src/libhrx/event.h"
#include "libhrx/src/libhrx/runtime.h"
#include "libhrx/src/libhrx/stream.h"
#include "libhrx/src/libhrx/timeline_semaphore.h"

//===----------------------------------------------------------------------===//
// Event management
//===----------------------------------------------------------------------===//

static void iree_hal_streaming_event_destroy(iree_hal_streaming_event_t* event);

iree_status_t iree_hal_streaming_event_create(
    iree_hal_streaming_context_t* context,
    iree_hal_streaming_event_flags_t flags, iree_allocator_t host_allocator,
    iree_hal_streaming_event_t** out_event) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT_ARGUMENT(out_event);
  *out_event = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_streaming_event_t* event = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_allocator_malloc(host_allocator, sizeof(*event), (void**)&event));

  // Initialize event.
  iree_atomic_ref_count_init(&event->ref_count);
  event->flags = flags;
  event->hrx_event = NULL;
  iree_slim_mutex_initialize(&event->mutex);
  event->context = context;
  iree_hal_streaming_context_retain(context);
  event->ipc_handle = NULL;
  event->capture_graph = NULL;
  event->capture_event_generation = 0;
  event->capture_id = 0;
  event->capture_dependencies = NULL;
  event->capture_dependency_count = 0;
  event->capture_dependency_capacity = 0;
  event->recorded_generation = 0;
  event->recorded_stream_id = 0;
  event->recorded_stream_value = 0;
  event->host_allocator = host_allocator;

  hrx_event_flags_t hrx_flags = HRX_EVENT_FLAG_NONE;
  if (iree_any_bit_set(flags, IREE_HAL_STREAMING_EVENT_FLAG_DISABLE_TIMING)) {
    hrx_flags |= HRX_EVENT_FLAG_DISABLE_TIMING;
  }
  if (iree_any_bit_set(flags, IREE_HAL_STREAMING_EVENT_FLAG_INTERPROCESS)) {
    hrx_flags |= HRX_EVENT_FLAG_INTERPROCESS;
  }
  iree_status_t status = HRX_CALL(hrx_event_create(
      context->device_entry->hrx_device, hrx_flags, &event->hrx_event));
  if (!iree_status_is_ok(status)) {
    iree_hal_streaming_event_destroy(event);
    IREE_TRACE_ZONE_END(z0);
    return status;
  }

  *out_event = event;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_hal_streaming_event_destroy(
    iree_hal_streaming_event_t* event) {
  IREE_TRACE_ZONE_BEGIN(z0);

  hrx_event_release(event->hrx_event);

  // Release context.
  iree_hal_streaming_context_release(event->context);

  iree_hal_streaming_graph_release(event->capture_graph);
  iree_allocator_free(event->host_allocator, event->capture_dependencies);

  // Free event memory.
  iree_slim_mutex_deinitialize(&event->mutex);
  iree_allocator_t host_allocator = event->host_allocator;
  iree_allocator_free(host_allocator, event);

  IREE_TRACE_ZONE_END(z0);
}

void iree_hal_streaming_event_retain(iree_hal_streaming_event_t* event) {
  if (event) {
    iree_atomic_ref_count_inc(&event->ref_count);
  }
}

void iree_hal_streaming_event_release(iree_hal_streaming_event_t* event) {
  if (event && iree_atomic_ref_count_dec(&event->ref_count) == 1) {
    iree_hal_streaming_event_destroy(event);
  }
}

void iree_hal_streaming_event_clear_capture(iree_hal_streaming_event_t* event) {
  iree_slim_mutex_lock(&event->mutex);
  iree_hal_streaming_graph_t* graph = event->capture_graph;
  event->capture_graph = NULL;
  event->capture_event_generation = 0;
  event->capture_id = 0;
  event->capture_dependency_count = 0;
  iree_slim_mutex_unlock(&event->mutex);
  iree_hal_streaming_graph_release(graph);
}

static void iree_hal_streaming_event_snapshot_recorded_point_locked(
    iree_hal_streaming_event_t* event,
    iree_hal_streaming_recorded_point_t* out_point) {
  hrx_event_point_t point;
  uint64_t generation = 0;
  hrx_event_snapshot(event->hrx_event, &point, &generation);
  *out_point = (iree_hal_streaming_recorded_point_t){
      .semaphore = point.semaphore,
      .value = point.value,
      .ordered_after_stream_id = generation == event->recorded_generation
                                     ? event->recorded_stream_id
                                     : 0,
      .ordered_after_stream_value = generation == event->recorded_generation
                                        ? event->recorded_stream_value
                                        : 0,
      .requires_independent_queue = point.requires_independent_lane,
      .timestamp_slot = point.timestamp_slot,
      .device = point.device,
      .timestamp_family = point.timestamp_family,
  };
}

void iree_hal_streaming_event_acquire_recorded_point(
    iree_hal_streaming_event_t* event,
    iree_hal_streaming_recorded_point_t* out_point) {
  iree_slim_mutex_lock(&event->mutex);
  iree_hal_streaming_event_snapshot_recorded_point_locked(event, out_point);
  iree_slim_mutex_unlock(&event->mutex);
}

void iree_hal_streaming_event_release_recorded_point(
    iree_hal_streaming_recorded_point_t* point) {
  // Released before the semaphore: the slot's retirement condition is the
  // point's own semaphore payload, so the pool reads it while this reference
  // still holds the semaphore up.
  hrx_event_timestamp_slot_release(point->timestamp_slot, point->semaphore,
                                   point->value);
  iree_hal_semaphore_release(point->semaphore);
  hrx_device_release(point->device);
  *point = (iree_hal_streaming_recorded_point_t){0};
}

void iree_hal_streaming_event_clone_recorded_point(
    const iree_hal_streaming_recorded_point_t* source,
    iree_hal_streaming_recorded_point_t* out_point) {
  *out_point = *source;
  iree_hal_semaphore_retain(out_point->semaphore);
  hrx_event_timestamp_slot_retain(out_point->timestamp_slot);
  hrx_device_retain(out_point->device);
}

bool iree_hal_streaming_event_has_capture_graph(
    iree_hal_streaming_event_t* event) {
  iree_slim_mutex_lock(&event->mutex);
  iree_hal_streaming_graph_t* dropped_graph = NULL;
  if (event->capture_graph && event->capture_event_generation !=
                                  hrx_event_generation(event->hrx_event)) {
    dropped_graph = event->capture_graph;
    event->capture_graph = NULL;
    event->capture_event_generation = 0;
    event->capture_id = 0;
    event->capture_dependency_count = 0;
  }
  const bool has_capture_graph = event->capture_graph != NULL;
  iree_slim_mutex_unlock(&event->mutex);
  iree_hal_streaming_graph_release(dropped_graph);
  return has_capture_graph;
}

iree_hal_streaming_graph_t* iree_hal_streaming_event_acquire_capture_graph(
    iree_hal_streaming_event_t* event, unsigned long long* out_capture_id) {
  IREE_ASSERT_ARGUMENT(out_capture_id);
  iree_slim_mutex_lock(&event->mutex);
  iree_hal_streaming_graph_t* dropped_graph = NULL;
  if (event->capture_graph && event->capture_event_generation !=
                                  hrx_event_generation(event->hrx_event)) {
    dropped_graph = event->capture_graph;
    event->capture_graph = NULL;
    event->capture_event_generation = 0;
    event->capture_id = 0;
    event->capture_dependency_count = 0;
  }
  iree_hal_streaming_graph_t* capture_graph = event->capture_graph;
  *out_capture_id = capture_graph ? event->capture_id : 0;
  iree_hal_streaming_graph_retain(capture_graph);
  iree_slim_mutex_unlock(&event->mutex);
  iree_hal_streaming_graph_release(dropped_graph);
  return capture_graph;
}

iree_status_t iree_hal_streaming_event_record_after_streams(
    iree_hal_streaming_event_t* event,
    iree_hal_streaming_stream_t* const* streams, iree_host_size_t stream_count,
    iree_hal_streaming_recorded_point_t* out_recorded_point) {
  IREE_ASSERT_ARGUMENT(event);
  if (IREE_UNLIKELY(stream_count > 0 && !streams)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "stream list storage is null");
  }
  if (out_recorded_point) {
    *out_recorded_point = (iree_hal_streaming_recorded_point_t){0};
  }

  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_streaming_context_t* context = event->context;
  iree_slim_mutex_lock(&context->event_record_mutex);

  enum { IREE_HAL_STREAMING_INLINE_CONTEXT_JOIN_COUNT = 8 };
  iree_hal_semaphore_t*
      inline_semaphores[IREE_HAL_STREAMING_INLINE_CONTEXT_JOIN_COUNT + 1];
  uint64_t inline_values[IREE_HAL_STREAMING_INLINE_CONTEXT_JOIN_COUNT + 1];
  iree_hal_semaphore_t** wait_semaphores = inline_semaphores;
  uint64_t* wait_values = inline_values;
  void* allocated_storage = NULL;
  iree_status_t status = iree_ok_status();
  iree_host_size_t wait_capacity = 0;
  if (IREE_UNLIKELY(!context->event_coordination_stream)) {
    status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "context event coordination is unavailable");
  }
  if (iree_status_is_ok(status) && IREE_UNLIKELY(!iree_host_size_checked_add(
                                       stream_count, 1, &wait_capacity))) {
    status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "event wait list size overflow");
  }

  if (iree_status_is_ok(status) &&
      stream_count > IREE_HAL_STREAMING_INLINE_CONTEXT_JOIN_COUNT) {
    iree_host_size_t semaphore_storage_size = 0;
    iree_host_size_t value_storage_size = 0;
    iree_host_size_t value_storage_offset = 0;
    iree_host_size_t total_storage_size = 0;
    if (IREE_UNLIKELY(
            !iree_host_size_checked_mul(wait_capacity, sizeof(*wait_semaphores),
                                        &semaphore_storage_size) ||
            !iree_host_size_checked_align(semaphore_storage_size,
                                          iree_alignof(uint64_t),
                                          &value_storage_offset) ||
            !iree_host_size_checked_mul(wait_capacity, sizeof(*wait_values),
                                        &value_storage_size) ||
            !iree_host_size_checked_add(value_storage_offset,
                                        value_storage_size,
                                        &total_storage_size))) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "event wait list size overflow");
    }
    if (iree_status_is_ok(status)) {
      status = iree_allocator_malloc(context->host_allocator,
                                     total_storage_size, &allocated_storage);
      wait_semaphores = (iree_hal_semaphore_t**)allocated_storage;
      wait_values =
          (uint64_t*)((uint8_t*)allocated_storage + value_storage_offset);
    }
  }

  // Reject invalid membership and capture state before flushing any source.
  for (iree_host_size_t i = 0; i < stream_count && iree_status_is_ok(status);
       ++i) {
    iree_hal_streaming_stream_t* stream = streams[i];
    if (IREE_UNLIKELY(!stream)) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "event record stream is null");
      break;
    }
    iree_slim_mutex_lock(&stream->mutex);
    const bool belongs_to_context = stream->context == context;
    const bool is_capturing =
        stream->capture_status != IREE_HAL_STREAMING_CAPTURE_STATUS_NONE;
    iree_slim_mutex_unlock(&stream->mutex);
    if (IREE_UNLIKELY(!belongs_to_context)) {
      status = iree_make_status(IREE_STATUS_INCOMPATIBLE,
                                "event record stream belongs to a different "
                                "context");
    } else if (IREE_UNLIKELY(is_capturing)) {
      status = iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "context event recording is unavailable during stream capture");
    }
  }

  iree_host_size_t wait_count = 0;
  for (iree_host_size_t i = 0; i < stream_count && iree_status_is_ok(status);
       ++i) {
    iree_hal_streaming_stream_t* stream = streams[i];
    iree_slim_mutex_lock(&stream->mutex);
    if (IREE_UNLIKELY(stream->context != context)) {
      status = iree_make_status(IREE_STATUS_INCOMPATIBLE,
                                "event record stream belongs to a different "
                                "context");
    } else if (IREE_UNLIKELY(stream->capture_status !=
                             IREE_HAL_STREAMING_CAPTURE_STATUS_NONE)) {
      status = iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "context event recording is unavailable during stream capture");
    } else {
      status = iree_hal_streaming_stream_flush_locked(stream);
      hrx_timeline_point_t position;
      if (iree_status_is_ok(status)) {
        status = HRX_CALL(
            hrx_stream_get_timeline_position(stream->hrx_stream, &position));
      }
      if (iree_status_is_ok(status) && position.value > 0) {
        wait_semaphores[wait_count] = position.semaphore->hal_semaphore;
        wait_values[wait_count] = position.value;
        ++wait_count;
      }
    }
    iree_slim_mutex_unlock(&stream->mutex);
  }

  if (iree_status_is_ok(status)) {
    status = hrx_stream_wait_on_native_many_in_place(
        context->event_coordination_stream,
        (iree_hal_semaphore_list_t){
            .count = wait_count,
            .semaphores = wait_semaphores,
            .payload_values = wait_values,
        },
        wait_capacity, /*requires_independent_lane=*/true);
  }

  iree_hal_streaming_graph_t* dropped_capture_graph = NULL;
  if (iree_status_is_ok(status)) {
    iree_slim_mutex_lock(&event->mutex);
    const uint64_t preceding_generation =
        hrx_event_generation(event->hrx_event);
    status = HRX_CALL(
        hrx_event_record(event->hrx_event, context->event_coordination_stream));
    const uint64_t accepted_generation = hrx_event_generation(event->hrx_event);
    if (accepted_generation != preceding_generation) {
      if (out_recorded_point) {
        iree_hal_streaming_event_snapshot_recorded_point_locked(
            event, out_recorded_point);
      }
      event->recorded_generation = accepted_generation;
      event->recorded_stream_id = 0;
      event->recorded_stream_value = 0;
      dropped_capture_graph = event->capture_graph;
      event->capture_graph = NULL;
      event->capture_event_generation = 0;
      event->capture_id = 0;
      event->capture_dependency_count = 0;
    }
    iree_slim_mutex_unlock(&event->mutex);
  }

  iree_slim_mutex_unlock(&context->event_record_mutex);
  iree_hal_streaming_graph_release(dropped_capture_graph);
  iree_allocator_free(context->host_allocator, allocated_storage);

  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t iree_hal_streaming_event_join_context(
    iree_hal_streaming_context_t* context, iree_hal_streaming_event_t* event,
    iree_hal_streaming_recorded_point_t* out_point) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT_ARGUMENT(event);
  IREE_ASSERT_ARGUMENT(out_point);
  *out_point = (iree_hal_streaming_recorded_point_t){0};

  iree_hal_streaming_recorded_point_t event_point;
  iree_hal_streaming_event_acquire_recorded_point(event, &event_point);
  if (!event_point.semaphore) {
    iree_hal_streaming_event_release_recorded_point(&event_point);
    return iree_ok_status();
  }

  uint64_t current_value = 0;
  iree_status_t status =
      iree_hal_semaphore_query(event_point.semaphore, &current_value);
  if (!iree_status_is_ok(status) || current_value >= event_point.value) {
    iree_hal_streaming_event_release_recorded_point(&event_point);
    return status;
  }

  iree_slim_mutex_lock(&context->event_record_mutex);
  hrx_timeline_point_t before = {0};
  status = HRX_CALL(hrx_stream_get_timeline_position(
      context->event_coordination_stream, &before));
  const bool already_on_coordination_stream =
      iree_status_is_ok(status) &&
      event_point.semaphore == before.semaphore->hal_semaphore &&
      event_point.value <= before.value;
  if (iree_status_is_ok(status) && !already_on_coordination_stream) {
    status = hrx_stream_wait_on_native(context->event_coordination_stream,
                                       event_point.semaphore, event_point.value,
                                       /*requires_independent_lane=*/true);
  }

  hrx_timeline_point_t after = {0};
  if (iree_status_is_ok(status)) {
    status = HRX_CALL(hrx_stream_get_timeline_position(
        context->event_coordination_stream, &after));
  }
  if (iree_status_is_ok(status) &&
      (already_on_coordination_stream || after.value != before.value)) {
    out_point->semaphore = after.semaphore->hal_semaphore;
    iree_hal_semaphore_retain(out_point->semaphore);
    // Preserve the coordinator's monotonic frontier when the event names an
    // older point on this same timeline. Future streams must inherit every
    // context wait already accepted, not merely the older event value.
    out_point->value = after.value;
    out_point->requires_independent_queue = true;
    out_point->device = context->device_entry->hrx_device;
    hrx_device_retain(out_point->device);
  }
  iree_slim_mutex_unlock(&context->event_record_mutex);

  iree_hal_streaming_event_release_recorded_point(&event_point);
  return status;
}

// Returns whether |point| has been reached. A point naming no timeline has no
// submitted record and reads as reached. Borrows |point|: the reference taken
// when the point was acquired stays with the acquirer, which releases it.
static iree_status_t iree_hal_streaming_recorded_point_query(
    const iree_hal_streaming_recorded_point_t* point, bool* out_reached) {
  *out_reached = true;
  if (!point->semaphore) {
    return iree_ok_status();
  }
  uint64_t current_value = 0;
  IREE_RETURN_IF_ERROR(
      iree_hal_semaphore_query(point->semaphore, &current_value));
  *out_reached = current_value >= point->value;
  return iree_ok_status();
}

iree_status_t iree_hal_streaming_event_query(
    iree_hal_streaming_event_t* event,
    iree_hal_streaming_completion_state_t* out_completion_state) {
  IREE_ASSERT_ARGUMENT(event);
  IREE_ASSERT_ARGUMENT(out_completion_state);
  IREE_TRACE_ZONE_BEGIN(z0);

  bool reached = false;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, HRX_CALL(hrx_event_query(event->hrx_event, &reached)));

  *out_completion_state = reached ? IREE_HAL_STREAMING_COMPLETION_STATE_COMPLETE
                                  : IREE_HAL_STREAMING_COMPLETION_STATE_PENDING;

  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

iree_status_t iree_hal_streaming_event_record(
    iree_hal_streaming_event_t* event, iree_hal_streaming_stream_t* stream,
    bool capture_external_record) {
  IREE_ASSERT_ARGUMENT(event);
  IREE_ASSERT_ARGUMENT(stream);
  IREE_TRACE_ZONE_BEGIN(z0);

  bool was_capturing = false;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_streaming_capture_try_record_event(
              stream, event, capture_external_record, &was_capturing));
  if (was_capturing) {
    // Neither captured form submits work here. Both atomically replace the
    // captured session frontier.
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }

  iree_slim_mutex_lock(&stream->mutex);
  if (event->context != stream->context) {
    iree_slim_mutex_unlock(&stream->mutex);
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(
        IREE_STATUS_INCOMPATIBLE,
        "an event can only be recorded with the context that created it");
  }

  // The sidecar lock makes submitted-point replacement and capture-association
  // invalidation one frontend transition. HRX owns the queue operation, exact
  // accepted point, timestamp storage, and independent-lane provenance.
  iree_slim_mutex_lock(&event->mutex);
  const uint64_t preceding_generation = hrx_event_generation(event->hrx_event);
  iree_status_t status =
      HRX_CALL(hrx_event_record(event->hrx_event, stream->hrx_stream));
  const uint64_t accepted_generation = hrx_event_generation(event->hrx_event);
  iree_hal_streaming_graph_t* dropped_capture_graph = NULL;
  if (accepted_generation != preceding_generation) {
    hrx_timeline_point_t position;
    iree_status_t position_status = HRX_CALL(
        hrx_stream_get_timeline_position(stream->hrx_stream, &position));
    if (iree_status_is_ok(position_status)) {
      event->recorded_generation = accepted_generation;
      event->recorded_stream_id = stream->stream_id;
      event->recorded_stream_value = position.value;
    } else {
      status = iree_status_join(status, position_status);
    }
    dropped_capture_graph = event->capture_graph;
    event->capture_graph = NULL;
    event->capture_event_generation = 0;
    event->capture_id = 0;
    event->capture_dependency_count = 0;
  }
  iree_slim_mutex_unlock(&event->mutex);
  iree_slim_mutex_unlock(&stream->mutex);
  iree_hal_streaming_graph_release(dropped_capture_graph);
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, status);

  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

iree_status_t iree_hal_streaming_event_synchronize(
    iree_hal_streaming_event_t* event) {
  IREE_ASSERT_ARGUMENT(event);
  IREE_TRACE_ZONE_BEGIN(z0);

  const hrx_wait_flags_t flags =
      iree_any_bit_set(event->flags,
                       IREE_HAL_STREAMING_EVENT_FLAG_BLOCKING_SYNC)
          ? HRX_WAIT_FLAG_NONE
          : HRX_WAIT_FLAG_ACTIVE;
  iree_status_t status =
      HRX_CALL(hrx_event_synchronize(event->hrx_event, flags));

  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t iree_hal_streaming_event_elapsed_time(
    float* ms, iree_hal_streaming_event_t* start,
    iree_hal_streaming_event_t* stop,
    iree_hal_streaming_event_timing_t* out_timing) {
  IREE_ASSERT_ARGUMENT(ms);
  IREE_ASSERT_ARGUMENT(start);
  IREE_ASSERT_ARGUMENT(stop);
  IREE_ASSERT_ARGUMENT(out_timing);
  *out_timing = IREE_HAL_STREAMING_EVENT_TIMING_UNTIMED;

  // An event with timing disabled captures no tick, so there is no interval
  // between two such records to measure.
  if ((start->flags & IREE_HAL_STREAMING_EVENT_FLAG_DISABLE_TIMING) ||
      (stop->flags & IREE_HAL_STREAMING_EVENT_FLAG_DISABLE_TIMING)) {
    return iree_ok_status();
  }

  // A record made into a capture names a dependency frontier and no queue
  // point, so an event whose last record went into one names no time. The
  // associations are read ahead of the points because a submitted record
  // installs its point and clears its association together: a reader taking
  // the association first never finds it clear while the point it goes on to
  // read is still the one that capture left behind. Only the presence of an
  // association decides the outcome, so it is read without naming either
  // graph: this path holds no reference whose release could free a graph's
  // allocations and synchronize every context.
  if (iree_hal_streaming_event_has_capture_graph(start) ||
      iree_hal_streaming_event_has_capture_graph(stop)) {
    *out_timing = IREE_HAL_STREAMING_EVENT_TIMING_CAPTURED;
    return iree_ok_status();
  }

  // Each record is taken once and the interval is measured between exactly the
  // two records queried below, so a record landing on either event concurrently
  // cannot pair one record's tick with another record's point.
  iree_hal_streaming_recorded_point_t start_point;
  iree_hal_streaming_recorded_point_t stop_point;
  iree_hal_streaming_event_acquire_recorded_point(start, &start_point);
  iree_hal_streaming_event_acquire_recorded_point(stop, &stop_point);

  iree_status_t status = iree_ok_status();
  if (!start_point.semaphore || !stop_point.semaphore) {
    // An event with no submitted record names no point to measure from, which
    // is what the outcome already reads as.
  } else if (!start_point.timestamp_slot || !stop_point.timestamp_slot) {
    // Both records were submitted with timing enabled, and a record is made
    // only on a stream of its own event's context, so the one thing that can
    // leave a record without a tick is that context advertising no domain to
    // capture in. Answered before the timelines are queried: reaching a record
    // that captured nothing produces no measurement either.
    *out_timing = IREE_HAL_STREAMING_EVENT_TIMING_UNSUPPORTED;
  } else {
    // Both ticks are defined once both records have been reached. The stop
    // record is only queried once the start record is known to have been
    // reached, so an outstanding start reports the interval as incomplete
    // without touching the stop timeline.
    bool reached = false;
    status = iree_hal_streaming_recorded_point_query(&start_point, &reached);
    if (iree_status_is_ok(status) && reached) {
      status = iree_hal_streaming_recorded_point_query(&stop_point, &reached);
    }
    if (iree_status_is_ok(status)) {
      if (reached) {
        // Ticks are comparable only inside one device's domain, and this
        // converts with the start event's context domain. A record is made
        // only on a stream of its own event's context, and both bindings
        // refuse a pair whose events come from different contexts before it
        // reaches here, so both ticks were captured in that domain.
        if (start_point.timestamp_family != stop_point.timestamp_family) {
          status = iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "event timestamps belong to different queue families");
        } else {
          status = hrx_event_timestamp_elapsed_ms(
              hrx_event_timestamp_domain_query(
                  iree_hal_queue_family_spec(start_point.timestamp_family)),
              start_point.timestamp_slot, stop_point.timestamp_slot, ms);
        }
        if (iree_status_is_ok(status)) {
          *out_timing = IREE_HAL_STREAMING_EVENT_TIMING_MEASURED;
        }
      } else {
        *out_timing = IREE_HAL_STREAMING_EVENT_TIMING_INCOMPLETE;
      }
    }
  }

  iree_hal_streaming_event_release_recorded_point(&start_point);
  iree_hal_streaming_event_release_recorded_point(&stop_point);
  return status;
}
