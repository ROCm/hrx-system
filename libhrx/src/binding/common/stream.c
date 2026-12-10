// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/stream.h"

#include <stdlib.h>
#include <string.h>

#include "common/context.h"
#include "common/device.h"
#include "common/event.h"
#include "common/graph.h"
#include "common/hrx_bridge.h"
#include "common/kernel_arguments.h"
#include "common/memory.h"
#include "libhrx/src/libhrx/device.h"
#include "libhrx/src/libhrx/event.h"
#include "libhrx/src/libhrx/queue.h"
#include "libhrx/src/libhrx/runtime.h"
#include "libhrx/src/libhrx/stream.h"
#include "libhrx/src/libhrx/timeline_semaphore.h"

//===----------------------------------------------------------------------===//
// Stream management
//===----------------------------------------------------------------------===//

static void iree_hal_streaming_stream_destroy(
    iree_hal_streaming_stream_t* stream);

static iree_status_t iree_hal_streaming_stream_reserve_memory_reuse_dependency(
    iree_hal_streaming_stream_t* stream, unsigned long long source_stream_id) {
  iree_slim_mutex_lock(&stream->mutex);
  for (iree_host_size_t i = 0; i < stream->memory_reuse_dependency_count; ++i) {
    iree_hal_streaming_memory_reuse_dependency_t* dependency =
        &stream->memory_reuse_dependencies[i];
    if (dependency->source_stream_id == source_stream_id) {
      if (IREE_UNLIKELY(dependency->pending_reservation_count ==
                        IREE_HOST_SIZE_MAX)) {
        iree_slim_mutex_unlock(&stream->mutex);
        return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "stream dependency reservation overflow");
      }
      ++dependency->pending_reservation_count;
      iree_slim_mutex_unlock(&stream->mutex);
      return iree_ok_status();
    }
  }

  iree_status_t status = iree_ok_status();
  if (stream->memory_reuse_dependency_count ==
      stream->memory_reuse_dependency_capacity) {
    // A stream may wait on many producer streams. Grow geometrically so
    // recording those dependencies remains amortized constant time.
    iree_host_size_t new_capacity =
        stream->memory_reuse_dependency_capacity
            ? stream->memory_reuse_dependency_capacity
            : 4;
    iree_host_size_t allocation_size = 0;
    if (IREE_UNLIKELY(
            !iree_host_size_checked_mul(new_capacity, 2, &new_capacity) ||
            !iree_host_size_checked_mul(
                new_capacity, sizeof(*stream->memory_reuse_dependencies),
                &allocation_size))) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "stream dependency count overflow");
    } else {
      status =
          iree_allocator_realloc(stream->host_allocator, allocation_size,
                                 (void**)&stream->memory_reuse_dependencies);
      if (iree_status_is_ok(status)) {
        stream->memory_reuse_dependency_capacity = new_capacity;
      }
    }
  }
  if (iree_status_is_ok(status)) {
    stream->memory_reuse_dependencies[stream->memory_reuse_dependency_count++] =
        (iree_hal_streaming_memory_reuse_dependency_t){
            .source_stream_id = source_stream_id,
            .source_timeline_value = 0,
            .pending_reservation_count = 1,
        };
  }
  iree_slim_mutex_unlock(&stream->mutex);
  return status;
}

static void iree_hal_streaming_stream_finalize_memory_reuse_dependency(
    iree_hal_streaming_stream_t* stream, unsigned long long source_stream_id,
    uint64_t source_timeline_value, bool ordered) {
  iree_slim_mutex_lock(&stream->mutex);
  bool finalized = false;
  iree_host_size_t dependency_index = 0;
  for (; dependency_index < stream->memory_reuse_dependency_count;
       ++dependency_index) {
    iree_hal_streaming_memory_reuse_dependency_t* dependency =
        &stream->memory_reuse_dependencies[dependency_index];
    if (dependency->source_stream_id == source_stream_id) {
      IREE_ASSERT_GT(dependency->pending_reservation_count, 0u);
      if (ordered) {
        dependency->source_timeline_value =
            iree_max(dependency->source_timeline_value, source_timeline_value);
      }
      --dependency->pending_reservation_count;
      if (dependency->pending_reservation_count == 0 &&
          dependency->source_timeline_value == 0) {
        --stream->memory_reuse_dependency_count;
        *dependency = stream->memory_reuse_dependencies
                          [stream->memory_reuse_dependency_count];
      }
      finalized = true;
      break;
    }
  }
  IREE_ASSERT(finalized);
  iree_slim_mutex_unlock(&stream->mutex);
}

bool iree_hal_streaming_stream_has_memory_reuse_dependency(
    iree_hal_streaming_stream_t* stream, unsigned long long source_stream_id,
    uint64_t source_timeline_value) {
  bool has_dependency = false;
  iree_slim_mutex_lock(&stream->mutex);
  for (iree_host_size_t i = 0; i < stream->memory_reuse_dependency_count; ++i) {
    const iree_hal_streaming_memory_reuse_dependency_t* dependency =
        &stream->memory_reuse_dependencies[i];
    if (dependency->source_stream_id == source_stream_id &&
        dependency->source_timeline_value >= source_timeline_value) {
      has_dependency = true;
      break;
    }
  }
  iree_slim_mutex_unlock(&stream->mutex);
  return has_dependency;
}

void iree_hal_streaming_stream_set_capture_status(
    iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_capture_status_t new_status) {
  const iree_hal_streaming_capture_status_t old_status = stream->capture_status;
  if (old_status == new_status) {
    return;
  }
  if (old_status == IREE_HAL_STREAMING_CAPTURE_STATUS_NONE &&
      new_status != IREE_HAL_STREAMING_CAPTURE_STATUS_NONE) {
    iree_hal_streaming_context_enter_capture(stream->context);
  }
  stream->capture_status = new_status;
  if (old_status != IREE_HAL_STREAMING_CAPTURE_STATUS_NONE &&
      new_status == IREE_HAL_STREAMING_CAPTURE_STATUS_NONE) {
    iree_hal_streaming_context_leave_capture(stream->context);
  }
}

static iree_status_t iree_hal_streaming_stream_create_in_pool(
    iree_hal_streaming_context_t* context,
    iree_hal_streaming_queue_pool_t* queue_pool, bool is_transfer_only,
    const hrx_queue_params_t* queue_params,
    iree_hal_streaming_stream_flags_t flags, int priority,
    iree_allocator_t host_allocator, iree_hal_streaming_stream_t** out_stream) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT_ARGUMENT(queue_pool);
  IREE_ASSERT_ARGUMENT(out_stream);
  *out_stream = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_streaming_stream_t* stream = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_allocator_malloc(host_allocator, sizeof(*stream), (void**)&stream));
  iree_atomic_ref_count_init(&stream->ref_count);
  stream->context = NULL;
  stream->registration_state =
      IREE_HAL_STREAMING_STREAM_REGISTRATION_STATE_UNREGISTERED;
  stream->flags = flags;
  stream->priority = priority;
  stream->is_transfer_only = is_transfer_only;
  stream->stream_id = 0;
  stream->is_public_handle_attached = false;
  stream->execution_context = NULL;
  stream->next_execution_context_stream = NULL;
  stream->hrx_stream = NULL;
  stream->queue_lease = IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;
  stream->cooperative_queue_lease = IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;
  stream->memory_reuse_dependencies = NULL;
  stream->memory_reuse_dependency_count = 0;
  stream->memory_reuse_dependency_capacity = 0;

  stream->capture_status = IREE_HAL_STREAMING_CAPTURE_STATUS_NONE;
  stream->capture_mode = IREE_HAL_STREAMING_CAPTURE_MODE_GLOBAL;
  stream->capture_graph = NULL;
  stream->capture_graph_owned = false;
  stream->capture_origin = false;
  stream->capture_id = 0;
  stream->capture_owner_thread_id = 0;
  stream->capture_dependencies = NULL;
  stream->capture_dependency_count = 0;
  stream->capture_dependency_capacity = 0;

  stream->host_allocator = host_allocator;
  iree_slim_mutex_initialize(&stream->mutex);

  hrx_queue_t default_queue =
      context->default_stream && !is_transfer_only
          ? hrx_stream_get_queue(context->default_stream->hrx_stream)
          : NULL;
  iree_status_t status = iree_hal_streaming_queue_pool_acquire(
      queue_pool, queue_params, default_queue, &stream->queue_lease);
  hrx_queue_t hrx_queue =
      iree_hal_streaming_queue_lease_queue(&stream->queue_lease);
  if (iree_status_is_ok(status)) {
    status = HRX_CALL(
        hrx_stream_create(hrx_queue, /*flags=*/0, &stream->hrx_stream));
  }

  // Register stream with context.
  if (iree_status_is_ok(status)) {
    stream->context = context;
    status = iree_hal_streaming_context_register_stream(context, stream);
  }

  if (iree_status_is_ok(status)) {
    *out_stream = stream;
  } else {
    iree_hal_streaming_stream_destroy(stream);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t iree_hal_streaming_stream_create(
    iree_hal_streaming_context_t* context,
    const hrx_queue_params_t* queue_params,
    iree_hal_streaming_stream_flags_t flags, int priority,
    iree_allocator_t host_allocator, iree_hal_streaming_stream_t** out_stream) {
  IREE_ASSERT_ARGUMENT(context);
  return iree_hal_streaming_stream_create_in_pool(
      context, context->device_entry->queue_pool, /*is_transfer_only=*/false,
      queue_params, flags, priority, host_allocator, out_stream);
}

iree_status_t iree_hal_streaming_stream_create_transfer(
    iree_hal_streaming_context_t* context,
    iree_hal_streaming_stream_flags_t flags, iree_allocator_t host_allocator,
    iree_hal_streaming_stream_t** out_stream) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT_ARGUMENT(out_stream);
  *out_stream = NULL;
  if (!context->device_entry->transfer_queue_pool) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "device has no transfer-only queue family");
  }
  return iree_hal_streaming_stream_create_in_pool(
      context, context->device_entry->transfer_queue_pool,
      /*is_transfer_only=*/true, /*queue_params=*/NULL, flags,
      /*priority=*/0, host_allocator, out_stream);
}

iree_status_t iree_hal_streaming_stream_select_cooperative_queue_locked(
    iree_hal_streaming_stream_t* stream, hrx_queue_t* out_queue) {
  IREE_ASSERT_ARGUMENT(stream);
  IREE_ASSERT_ARGUMENT(out_queue);

  if (IREE_UNLIKELY(!stream->context)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "stream execution context has been destroyed");
  }
  hrx_queue_t primary_queue =
      iree_hal_streaming_queue_lease_queue(&stream->queue_lease);
  hrx_queue_params_t params;
  IREE_RETURN_IF_ERROR(
      HRX_CALL(hrx_queue_query_params(primary_queue, &params)));
  if (iree_all_bits_set(params.features,
                        HRX_QUEUE_FEATURE_COOPERATIVE_DISPATCH)) {
    *out_queue = primary_queue;
    return iree_ok_status();
  }
  hrx_queue_t cooperative_queue =
      iree_hal_streaming_queue_lease_queue(&stream->cooperative_queue_lease);
  if (cooperative_queue) {
    *out_queue = cooperative_queue;
    return iree_ok_status();
  }

  params.features |= HRX_QUEUE_FEATURE_COOPERATIVE_DISPATCH;
  IREE_RETURN_IF_ERROR(iree_hal_streaming_queue_pool_acquire(
      stream->context->device_entry->queue_pool, &params,
      /*default_queue=*/NULL, &stream->cooperative_queue_lease));
  cooperative_queue =
      iree_hal_streaming_queue_lease_queue(&stream->cooperative_queue_lease);
  *out_queue = cooperative_queue;
  return iree_ok_status();
}

static void iree_hal_streaming_stream_destroy(
    iree_hal_streaming_stream_t* stream) {
  IREE_TRACE_ZONE_BEGIN(z0);

  IREE_ASSERT(!stream->is_public_handle_attached);
  IREE_ASSERT(stream->execution_context == NULL);
  IREE_ASSERT(stream->next_execution_context_stream == NULL);

  iree_slim_mutex_lock(&stream->mutex);
  iree_hal_streaming_context_t* context = stream->context;
  iree_slim_mutex_unlock(&stream->mutex);
  if (context) {
    iree_status_ignore(iree_hal_streaming_stream_synchronize(stream));
    iree_slim_mutex_lock(&stream->mutex);
    if (stream->context == context) {
      iree_hal_streaming_queue_lease_t cooperative_queue_lease =
          stream->cooperative_queue_lease;
      stream->cooperative_queue_lease = IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;
      stream->context = NULL;
      iree_slim_mutex_unlock(&stream->mutex);
      iree_hal_streaming_queue_lease_release(&cooperative_queue_lease);
    } else {
      iree_slim_mutex_unlock(&stream->mutex);
    }
    iree_hal_streaming_context_unregister_stream(context, stream);
  }
  iree_hal_streaming_queue_lease_release(&stream->cooperative_queue_lease);

  iree_allocator_free(stream->host_allocator,
                      stream->memory_reuse_dependencies);

  if (stream->capture_graph_owned) {
    iree_hal_streaming_graph_release(stream->capture_graph);
  }
  iree_allocator_free(stream->host_allocator, stream->capture_dependencies);

  hrx_stream_release(stream->hrx_stream);
  iree_hal_streaming_queue_lease_release(&stream->queue_lease);

  // Deinitialize synchronization.
  iree_slim_mutex_deinitialize(&stream->mutex);

  // Free stream memory.
  const iree_allocator_t host_allocator = stream->host_allocator;
  iree_allocator_free(host_allocator, stream);

  IREE_TRACE_ZONE_END(z0);
}

void iree_hal_streaming_stream_retain(iree_hal_streaming_stream_t* stream) {
  if (stream) {
    iree_atomic_ref_count_inc(&stream->ref_count);
  }
}

void iree_hal_streaming_stream_release(iree_hal_streaming_stream_t* stream) {
  if (stream && iree_atomic_ref_count_dec(&stream->ref_count) == 1) {
    iree_hal_streaming_stream_destroy(stream);
  }
}

bool iree_hal_streaming_stream_retain_context(
    iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_context_t** out_context) {
  IREE_ASSERT_ARGUMENT(stream);
  IREE_ASSERT_ARGUMENT(out_context);
  *out_context = NULL;
  iree_slim_mutex_lock(&stream->mutex);
  iree_hal_streaming_context_t* context = stream->context;
  if (iree_hal_streaming_context_try_retain(context)) {
    *out_context = context;
  }
  iree_slim_mutex_unlock(&stream->mutex);
  return *out_context != NULL;
}

iree_status_t iree_hal_streaming_stream_flush_locked(
    iree_hal_streaming_stream_t* stream) {
  IREE_ASSERT_ARGUMENT(stream);
  return HRX_CALL(hrx_stream_flush(stream->hrx_stream));
}

iree_status_t iree_hal_streaming_stream_flush(
    iree_hal_streaming_stream_t* stream) {
  IREE_ASSERT_ARGUMENT(stream);
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_slim_mutex_lock(&stream->mutex);
  iree_status_t status = iree_hal_streaming_stream_flush_locked(stream);
  iree_slim_mutex_unlock(&stream->mutex);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t iree_hal_streaming_stream_query(
    iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_completion_state_t* out_completion_state) {
  IREE_ASSERT_ARGUMENT(stream);
  IREE_ASSERT_ARGUMENT(out_completion_state);

  iree_slim_mutex_lock(&stream->mutex);
  iree_status_t status = iree_hal_streaming_stream_flush_locked(stream);
  bool complete = false;
  if (iree_status_is_ok(status)) {
    status = HRX_CALL(hrx_stream_query(stream->hrx_stream, &complete));
  }
  if (iree_status_is_ok(status)) {
    *out_completion_state = complete
                                ? IREE_HAL_STREAMING_COMPLETION_STATE_COMPLETE
                                : IREE_HAL_STREAMING_COMPLETION_STATE_PENDING;
  }
  iree_slim_mutex_unlock(&stream->mutex);
  return status;
}

typedef struct iree_hal_streaming_wait_dependency_t {
  // Stable identifier of the source stream whose point is being joined.
  unsigned long long source_stream_id;
  // Exact source point the join orders after.
  uint64_t source_timeline_value;
} iree_hal_streaming_wait_dependency_t;

enum { IREE_HAL_STREAMING_INLINE_WAIT_DEPENDENCY_COUNT = 8 };

iree_status_t iree_hal_streaming_stream_wait_streams(
    iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_stream_t* const* source_streams,
    iree_host_size_t source_stream_count) {
  IREE_ASSERT_ARGUMENT(stream);
  if (source_stream_count == 0) {
    return iree_ok_status();
  }
  IREE_ASSERT_ARGUMENT(source_streams);

  IREE_TRACE_ZONE_BEGIN(z0);

  iree_slim_mutex_lock(&stream->mutex);
  iree_hal_streaming_context_t* destination_context = stream->context;
  const bool destination_is_capturing =
      stream->capture_status != IREE_HAL_STREAMING_CAPTURE_STATUS_NONE;
  iree_slim_mutex_unlock(&stream->mutex);
  if (!destination_context) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "stream execution context has been destroyed");
  }
  if (destination_is_capturing) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "destination stream is capturing");
  }

  iree_hal_streaming_wait_dependency_t
      inline_dependencies[IREE_HAL_STREAMING_INLINE_WAIT_DEPENDENCY_COUNT];
  iree_hal_semaphore_t*
      inline_wait_semaphores[IREE_HAL_STREAMING_INLINE_WAIT_DEPENDENCY_COUNT +
                             1];
  uint64_t
      inline_wait_values[IREE_HAL_STREAMING_INLINE_WAIT_DEPENDENCY_COUNT + 1];
  iree_hal_streaming_wait_dependency_t* dependencies = inline_dependencies;
  iree_hal_semaphore_t** wait_semaphores = inline_wait_semaphores;
  uint64_t* wait_values = inline_wait_values;
  void* allocated_storage = NULL;
  iree_status_t status = iree_ok_status();
  if (source_stream_count > IREE_HAL_STREAMING_INLINE_WAIT_DEPENDENCY_COUNT) {
    iree_host_size_t wait_capacity = 0;
    iree_host_size_t dependencies_size = 0;
    iree_host_size_t semaphores_offset = 0;
    iree_host_size_t semaphores_size = 0;
    iree_host_size_t values_offset = 0;
    iree_host_size_t values_size = 0;
    iree_host_size_t allocation_size = 0;
    if (IREE_UNLIKELY(
            !iree_host_size_checked_add(source_stream_count, 1,
                                        &wait_capacity) ||
            !iree_host_size_checked_mul(
                source_stream_count,
                sizeof(iree_hal_streaming_wait_dependency_t),
                &dependencies_size) ||
            !iree_host_size_checked_align(dependencies_size,
                                          iree_alignof(iree_hal_semaphore_t*),
                                          &semaphores_offset) ||
            !iree_host_size_checked_mul(wait_capacity, sizeof(*wait_semaphores),
                                        &semaphores_size) ||
            !iree_host_size_checked_add(semaphores_offset, semaphores_size,
                                        &values_offset) ||
            !iree_host_size_checked_align(values_offset, iree_alignof(uint64_t),
                                          &values_offset) ||
            !iree_host_size_checked_mul(wait_capacity, sizeof(*wait_values),
                                        &values_size) ||
            !iree_host_size_checked_add(values_offset, values_size,
                                        &allocation_size))) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "stream dependency count overflow");
    }
    if (iree_status_is_ok(status)) {
      status = iree_allocator_malloc(stream->host_allocator, allocation_size,
                                     &allocated_storage);
    }
    if (iree_status_is_ok(status)) {
      dependencies = allocated_storage;
      wait_semaphores = (iree_hal_semaphore_t**)((uint8_t*)allocated_storage +
                                                 semaphores_offset);
      wait_values = (uint64_t*)((uint8_t*)allocated_storage + values_offset);
    }
  }

  iree_host_size_t dependency_count = 0;
  iree_host_size_t wait_count = 0;
  bool requires_independent_queue = false;
  for (iree_host_size_t i = 0;
       i < source_stream_count && iree_status_is_ok(status); ++i) {
    iree_hal_streaming_stream_t* source_stream = source_streams[i];
    if (!source_stream || source_stream == stream) {
      continue;
    }
    iree_slim_mutex_lock(&source_stream->mutex);
    hrx_timeline_point_t source_position = {0};
    bool source_requires_independent_queue = false;
    if (IREE_UNLIKELY(source_stream->context != destination_context)) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "stream dependency crosses contexts");
    } else if (IREE_UNLIKELY(source_stream->capture_status !=
                             IREE_HAL_STREAMING_CAPTURE_STATUS_NONE)) {
      status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                "source stream is capturing");
    } else {
      status = iree_hal_streaming_stream_flush_locked(source_stream);
      if (iree_status_is_ok(status)) {
        status = HRX_CALL(hrx_stream_get_timeline_position(
            source_stream->hrx_stream, &source_position));
        source_requires_independent_queue =
            hrx_stream_has_lane(source_stream->hrx_stream) ||
            iree_hal_streaming_queue_lease_is_isolated(
                &source_stream->queue_lease);
      }
    }
    iree_slim_mutex_unlock(&source_stream->mutex);
    if (!iree_status_is_ok(status)) {
      break;
    }

    status =
        iree_hal_streaming_memory_release_completed_async_frees(source_stream);
    if (!iree_status_is_ok(status) || source_position.value == 0) {
      continue;
    }

    // Every later destination operation already follows an accepted join of
    // this source point. Repeating it adds no ordering and can move a pending
    // external wait back onto a shared queue used by its producer.
    if (iree_hal_streaming_stream_has_memory_reuse_dependency(
            stream, source_stream->stream_id, source_position.value)) {
      continue;
    }

    iree_hal_streaming_wait_dependency_t* dependency =
        &dependencies[dependency_count];
    dependency->source_stream_id = source_stream->stream_id;
    dependency->source_timeline_value = source_position.value;
    status = iree_hal_streaming_stream_reserve_memory_reuse_dependency(
        stream, source_stream->stream_id);
    if (!iree_status_is_ok(status)) {
      break;
    }
    ++dependency_count;

    // A completed blocking point establishes reuse ordering without forcing
    // unrelated, still-pending ordinary sources onto an independent queue.
    if (source_requires_independent_queue) {
      uint64_t completed_value = 0;
      status = HRX_CALL(
          hrx_semaphore_query(source_position.semaphore, &completed_value));
      if (!iree_status_is_ok(status) ||
          completed_value >= source_position.value) {
        continue;
      }
      requires_independent_queue = true;
    }
    wait_semaphores[wait_count] = source_position.semaphore->hal_semaphore;
    wait_values[wait_count++] = source_position.value;
  }

  bool ordered = false;
  if (iree_status_is_ok(status) && dependency_count > 0) {
    iree_slim_mutex_lock(&stream->mutex);
    if (IREE_UNLIKELY(stream->context != destination_context)) {
      status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                "stream execution context has been destroyed");
    } else if (IREE_UNLIKELY(stream->capture_status !=
                             IREE_HAL_STREAMING_CAPTURE_STATUS_NONE)) {
      status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                "destination stream is capturing");
    } else {
      const bool isolated =
          requires_independent_queue &&
          iree_hal_streaming_stream_try_isolate_locked(stream);
      uint64_t accepted_value = 0;
      status = hrx_stream_submit_join(stream->hrx_stream,
                                      (iree_hal_semaphore_list_t){
                                          .count = wait_count,
                                          .semaphores = wait_semaphores,
                                          .payload_values = wait_values,
                                      },
                                      requires_independent_queue && !isolated,
                                      &accepted_value);
      if (isolated) {
        iree_hal_streaming_stream_finish_isolation_locked(
            stream, accepted_value, /*out_prefix_lease=*/NULL);
      }
      // A dependency is satisfied by observed completion or an accepted
      // join. Flushing a pending predecessor alone establishes neither.
      ordered = iree_status_is_ok(status) || accepted_value != 0;
    }
    iree_slim_mutex_unlock(&stream->mutex);
  }

  for (iree_host_size_t i = 0; i < dependency_count; ++i) {
    iree_hal_streaming_wait_dependency_t* dependency = &dependencies[i];
    iree_hal_streaming_stream_finalize_memory_reuse_dependency(
        stream, dependency->source_stream_id, dependency->source_timeline_value,
        ordered);
  }

  iree_allocator_free(stream->host_allocator, allocated_storage);

  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t iree_hal_streaming_stream_wait_stream(
    iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_stream_t* source_stream) {
  IREE_ASSERT_ARGUMENT(source_stream);
  return iree_hal_streaming_stream_wait_streams(stream, &source_stream, 1);
}

bool iree_hal_streaming_stream_try_isolate_locked(
    iree_hal_streaming_stream_t* stream) {
  return !hrx_stream_has_lane(stream->hrx_stream) &&
         iree_hal_streaming_queue_lease_try_isolate(&stream->queue_lease);
}

void iree_hal_streaming_stream_finish_isolation_locked(
    iree_hal_streaming_stream_t* stream, uint64_t accepted_value,
    iree_hal_streaming_queue_lease_t* out_prefix_lease) {
  iree_hal_streaming_queue_lease_finish_isolation(
      &stream->queue_lease,
      (hrx_timeline_point_t){stream->hrx_stream->semaphore, accepted_value},
      !iree_status_is_ok(stream->hrx_stream->terminal_status),
      out_prefix_lease);
}

static iree_status_t iree_hal_streaming_stream_wait_points_locked(
    iree_hal_streaming_stream_t* stream, iree_hal_semaphore_list_t points,
    bool requires_independent_queue, uint64_t* out_timepoint) {
  hrx_stream_wait_placement_t placement = HRX_STREAM_WAIT_ORDERED;
  if (requires_independent_queue) {
    placement = iree_hal_streaming_stream_try_isolate_locked(stream)
                    ? HRX_STREAM_WAIT_ISOLATED
                    : HRX_STREAM_WAIT_INDEPENDENT;
  }
  uint64_t accepted_value = 0;
  iree_status_t status = hrx_stream_wait_on_native_many(
      stream->hrx_stream, points, placement, &accepted_value);
  if (placement == HRX_STREAM_WAIT_ISOLATED) {
    iree_hal_streaming_stream_finish_isolation_locked(
        stream, accepted_value, /*out_prefix_lease=*/NULL);
  }
  if (out_timepoint) {
    *out_timepoint = accepted_value;
  }
  return status;
}

static iree_status_t iree_hal_streaming_stream_wait_semaphores_impl(
    iree_hal_streaming_stream_t* stream,
    iree_hal_semaphore_list_t wait_semaphores, bool requires_independent_lane) {
  IREE_ASSERT_ARGUMENT(stream);
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_slim_mutex_lock(&stream->mutex);
  iree_status_t status = iree_ok_status();
  if (IREE_UNLIKELY(!stream->context)) {
    status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "stream execution context has been destroyed");
  } else if (IREE_UNLIKELY(stream->capture_status !=
                           IREE_HAL_STREAMING_CAPTURE_STATUS_NONE)) {
    status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "stream is capturing");
  } else {
    status = iree_hal_streaming_stream_wait_points_locked(
        stream, wait_semaphores, requires_independent_lane,
        /*out_timepoint=*/NULL);
  }
  iree_slim_mutex_unlock(&stream->mutex);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t iree_hal_streaming_stream_wait_semaphores(
    iree_hal_streaming_stream_t* stream,
    iree_hal_semaphore_list_t wait_semaphores) {
  return iree_hal_streaming_stream_wait_semaphores_impl(
      stream, wait_semaphores, /*requires_independent_lane=*/true);
}

iree_status_t iree_hal_streaming_stream_wait_coordination_points(
    iree_hal_streaming_stream_t* stream,
    iree_hal_semaphore_list_t wait_semaphores) {
  return iree_hal_streaming_stream_wait_semaphores_impl(
      stream, wait_semaphores, /*requires_independent_lane=*/false);
}

static iree_status_t iree_hal_streaming_stream_synchronize_impl(
    iree_hal_streaming_stream_t* stream, bool flush_context) {
  IREE_ASSERT_ARGUMENT(stream);
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_streaming_context_t* context = NULL;
  const bool has_context =
      iree_hal_streaming_stream_retain_context(stream, &context);
  const hrx_wait_flags_t wait_flags =
      (hrx_wait_flags_t)(has_context
                             ? iree_hal_streaming_context_wait_flags(context)
                             : IREE_ASYNC_WAIT_FLAG_NONE);
  iree_status_t status = iree_ok_status();
  if (flush_context) {
    // HIP launches are logically submitted work even when HRX batches command
    // buffer recording. A flush error may be reported after queue submission
    // has already advanced this stream's accepted tail, so retain that error
    // while still draining the published point below.
    status = has_context ? iree_hal_streaming_context_flush(context)
                         : iree_make_status(
                               IREE_STATUS_FAILED_PRECONDITION,
                               "stream execution context has been destroyed");
  }

  // Publish and snapshot under one lock, including when the caller already
  // flushed: a concurrent producer may have accepted work since that flush.
  // The host wait itself cannot retain this frontend mutex: later producers
  // are allowed to append behind the exact point being observed.
  iree_slim_mutex_lock(&stream->mutex);
  status =
      iree_status_join(status, HRX_CALL(hrx_stream_flush(stream->hrx_stream)));
  const uint64_t target_value = stream->hrx_stream->timepoint;
  hrx_semaphore_t timeline = stream->hrx_stream->semaphore;
  iree_slim_mutex_unlock(&stream->mutex);

  iree_status_t wait_status = HRX_CALL(
      hrx_semaphore_wait(timeline, target_value, UINT64_MAX, wait_flags));
  iree_slim_mutex_lock(&stream->mutex);
  hrx_stream_observe_wait_result_at(stream->hrx_stream, target_value,
                                    wait_status);
  iree_slim_mutex_unlock(&stream->mutex);
  const bool target_completed = iree_status_is_ok(wait_status);
  status = iree_status_join(status, wait_status);

  if (target_completed) {
    status = iree_status_join(
        status,
        iree_hal_streaming_memory_release_completed_async_frees(stream));
  }
  iree_hal_streaming_context_release(context);

  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t iree_hal_streaming_stream_synchronize(
    iree_hal_streaming_stream_t* stream) {
  iree_status_t status = iree_hal_streaming_stream_synchronize_impl(
      stream, /*flush_context=*/true);
  return iree_status_join(
      status, hrx_runtime_profile_flush(stream->hrx_stream->queue->device));
}

iree_status_t iree_hal_streaming_stream_synchronize_flushed(
    iree_hal_streaming_stream_t* stream) {
  return iree_hal_streaming_stream_synchronize_impl(stream,
                                                    /*flush_context=*/false);
}

iree_status_t iree_hal_streaming_execute_host_operation(
    iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_host_operation_fn_t fn, void* user_data) {
  IREE_ASSERT_ARGUMENT(stream);
  IREE_ASSERT_ARGUMENT(fn);
  IREE_TRACE_ZONE_BEGIN(z0);

  hrx_stream_host_operation_t operation;
  iree_slim_mutex_lock(&stream->mutex);
  const hrx_wait_flags_t wait_flags =
      (hrx_wait_flags_t)(stream->context
                             ? iree_hal_streaming_context_wait_flags(
                                   stream->context)
                             : IREE_ASYNC_WAIT_FLAG_NONE);
  iree_status_t status =
      stream->context
          ? hrx_stream_host_operation_prepare(stream->hrx_stream, &operation)
          : iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                             "stream execution context has been destroyed");
  const bool operation_prepared = iree_status_is_ok(status);
  iree_slim_mutex_unlock(&stream->mutex);

  if (iree_status_is_ok(status)) {
    status = iree_hal_semaphore_wait(
        operation.timeline, operation.predecessor_value,
        iree_infinite_timeout(), (iree_async_wait_flags_t)wait_flags);
  }
  if (iree_status_is_ok(status)) {
    status = fn(user_data);
  }
  if (operation_prepared) {
    iree_slim_mutex_lock(&stream->mutex);
    status = hrx_stream_host_operation_finish(stream->hrx_stream, &operation,
                                              status);
    iree_slim_mutex_unlock(&stream->mutex);
  }

  IREE_TRACE_ZONE_END(z0);
  return status;
}

typedef struct iree_hal_streaming_capture_event_wait_t {
  // Borrowed event named by the captured wait node.
  iree_hal_streaming_event_t* event;
} iree_hal_streaming_capture_event_wait_t;

static iree_status_t iree_hal_streaming_capture_record_event_wait(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, void* user_data,
    iree_hal_streaming_graph_node_t** out_terminal_node) {
  iree_hal_streaming_capture_event_wait_t* capture =
      (iree_hal_streaming_capture_event_wait_t*)user_data;
  return iree_hal_streaming_graph_add_event_node(
      graph, dependencies, dependency_count,
      IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_WAIT, capture->event,
      out_terminal_node);
}

typedef struct iree_hal_streaming_capture_kernel_t {
  // Borrowed function symbol copied into the captured graph node.
  iree_hal_streaming_symbol_t* symbol;
  // Borrowed launch parameters copied into the captured graph node.
  const iree_hal_streaming_dispatch_params_t* params;
} iree_hal_streaming_capture_kernel_t;

static iree_status_t iree_hal_streaming_capture_record_kernel(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, void* user_data,
    iree_hal_streaming_graph_node_t** out_terminal_node) {
  iree_hal_streaming_capture_kernel_t* capture =
      (iree_hal_streaming_capture_kernel_t*)user_data;
  return iree_hal_streaming_graph_add_kernel_node(
      graph, dependencies, dependency_count, capture->symbol, capture->params,
      out_terminal_node);
}
typedef struct iree_hal_streaming_captured_event_snapshot_t {
  // Retained graph associated with the event's current capture generation.
  iree_hal_streaming_graph_t* graph;
  // Exact capture session in which the event was recorded.
  unsigned long long capture_id;
  // Owned copy of the event's captured dependency frontier.
  iree_hal_streaming_graph_node_t** dependencies;
  // Number of valid entries in |dependencies|.
  iree_host_size_t dependency_count;
} iree_hal_streaming_captured_event_snapshot_t;

static iree_status_t iree_hal_streaming_event_snapshot_capture(
    iree_hal_streaming_event_t* event,
    iree_hal_streaming_captured_event_snapshot_t* out_snapshot) {
  *out_snapshot = (iree_hal_streaming_captured_event_snapshot_t){0};

  iree_status_t status = iree_ok_status();
  iree_hal_streaming_graph_t* dropped_graph = NULL;
  iree_slim_mutex_lock(&event->mutex);
  if (event->capture_graph && event->capture_event_generation !=
                                  hrx_event_generation(event->hrx_event)) {
    dropped_graph = event->capture_graph;
    event->capture_graph = NULL;
    event->capture_event_generation = 0;
    event->capture_id = 0;
    event->capture_dependency_count = 0;
  }
  if (event->capture_graph) {
    iree_host_size_t allocation_size = 0;
    if (event->capture_id == 0) {
      status = iree_make_status(IREE_STATUS_DATA_LOSS,
                                "captured event has no session identifier");
    } else if (IREE_UNLIKELY(!iree_host_size_checked_mul(
                   event->capture_dependency_count,
                   sizeof(*out_snapshot->dependencies), &allocation_size))) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "captured event frontier size overflow");
    } else if (allocation_size > 0) {
      status = iree_allocator_malloc(event->host_allocator, allocation_size,
                                     (void**)&out_snapshot->dependencies);
    }
    if (iree_status_is_ok(status)) {
      if (allocation_size > 0) {
        memcpy(out_snapshot->dependencies, event->capture_dependencies,
               allocation_size);
      }
      out_snapshot->dependency_count = event->capture_dependency_count;
      out_snapshot->capture_id = event->capture_id;
      out_snapshot->graph = event->capture_graph;
      iree_hal_streaming_graph_retain(out_snapshot->graph);
    }
  }
  iree_slim_mutex_unlock(&event->mutex);
  iree_hal_streaming_graph_release(dropped_graph);

  if (!iree_status_is_ok(status)) {
    iree_allocator_free(event->host_allocator, out_snapshot->dependencies);
    *out_snapshot = (iree_hal_streaming_captured_event_snapshot_t){0};
  }
  return status;
}

static void iree_hal_streaming_captured_event_snapshot_deinitialize(
    iree_hal_streaming_event_t* event,
    iree_hal_streaming_captured_event_snapshot_t* snapshot) {
  iree_allocator_free(event->host_allocator, snapshot->dependencies);
  iree_hal_streaming_graph_release(snapshot->graph);
  *snapshot = (iree_hal_streaming_captured_event_snapshot_t){0};
}

iree_status_t iree_hal_streaming_stream_wait_event(
    iree_hal_streaming_stream_t* stream, iree_hal_streaming_event_t* event,
    bool capture_external_wait) {
  IREE_ASSERT_ARGUMENT(stream);
  IREE_ASSERT_ARGUMENT(event);
  IREE_TRACE_ZONE_BEGIN(z0);

  // An external wait remains an explicit node so each graph launch resolves
  // the event point supplied by the application at execution time.
  if (capture_external_wait) {
    iree_hal_streaming_capture_event_wait_t capture = {
        .event = event,
    };
    bool was_captured = false;
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_hal_streaming_capture_try_record_node(
                stream, iree_hal_streaming_capture_record_event_wait, &capture,
                &was_captured));
    if (was_captured) {
      IREE_TRACE_ZONE_END(z0);
      return iree_ok_status();
    }
  }

  // Capture graph, exact session, and frontier are copied as one event value.
  // The event lock is released before the graph transaction is acquired, which
  // preserves graph -> stream -> event lock ordering.
  iree_hal_streaming_captured_event_snapshot_t capture_snapshot;
  iree_status_t capture_status =
      iree_hal_streaming_event_snapshot_capture(event, &capture_snapshot);
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, capture_status);
  if (capture_snapshot.graph) {
    iree_hal_streaming_context_t* context = NULL;
    if (!iree_hal_streaming_stream_retain_context(stream, &context)) {
      capture_status =
          iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                           "stream execution context has been destroyed");
    } else {
      iree_hal_streaming_capture_admission_begin_transition(
          &context->capture_admission);
      capture_status = iree_hal_streaming_capture_join_graph(
          stream, capture_snapshot.graph, capture_snapshot.capture_id,
          capture_snapshot.dependencies, capture_snapshot.dependency_count);
      iree_hal_streaming_capture_admission_end_transition(
          &context->capture_admission);
      iree_hal_streaming_context_release(context);
    }
    iree_hal_streaming_captured_event_snapshot_deinitialize(event,
                                                            &capture_snapshot);
    IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, capture_status);
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }

  // Read the point once. The barrier below waits on exactly the point whose
  // stream ordering is filed as a reuse dependency, so a record landing on this
  // event concurrently cannot make the filed dependency describe a point other
  // than the one waited on.
  iree_hal_streaming_recorded_point_t recorded_point;
  iree_hal_streaming_event_acquire_recorded_point(event, &recorded_point);

  iree_hal_streaming_context_t* context = NULL;
  if (!iree_hal_streaming_stream_retain_context(stream, &context)) {
    iree_hal_streaming_event_release_recorded_point(&recorded_point);
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "stream execution context has been destroyed");
  }

  // Waiting on the point orders every later submission on this stream behind
  // it, and therefore behind the stream timeline point it follows. That is the
  // ordering a deferred free on that stream needs before its allocation may be
  // reused here. A point that follows no stream timeline point files nothing:
  // there is no ordering to claim. A point on this stream's own timeline files
  // nothing either, because same-stream ordering already covers it.
  const unsigned long long source_stream_id =
      recorded_point.ordered_after_stream_id;
  const uint64_t source_timeline_value =
      recorded_point.ordered_after_stream_value;
  const bool files_memory_reuse_dependency =
      event->context == context && source_stream_id != 0 &&
      source_stream_id != stream->stream_id && source_timeline_value != 0;
  // True once the canonical wait has established the ordering or observed the
  // producer point complete.
  bool ordered = false;
  iree_status_t status = iree_ok_status();
  if (files_memory_reuse_dependency) {
    status = iree_hal_streaming_stream_reserve_memory_reuse_dependency(
        stream, source_stream_id);
  }

  if (iree_status_is_ok(status)) {
    iree_slim_mutex_lock(&stream->mutex);
    if (IREE_UNLIKELY(stream->context != context)) {
      status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                "stream execution context has been destroyed");
    } else if (recorded_point.semaphore) {
      uint64_t accepted_value = 0;
      status = iree_hal_streaming_stream_wait_points_locked(
          stream,
          (iree_hal_semaphore_list_t){
              .count = 1,
              .semaphores = &recorded_point.semaphore,
              .payload_values = &recorded_point.value,
          },
          recorded_point.requires_independent_queue, &accepted_value);
      // Preserve a dependency accepted before a publication-side failure. Its
      // native work may still execute even though the canonical stream is
      // terminal and the caller observes the failure.
      ordered = iree_status_is_ok(status) || accepted_value != 0;
    } else {
      ordered = true;
    }

    iree_slim_mutex_unlock(&stream->mutex);
  }

  iree_hal_streaming_event_release_recorded_point(&recorded_point);

  // The reservation holds the dependency slot from before the submission so a
  // concurrent reservation for the same source stream cannot displace it. It
  // carries no value until the submission that establishes the ordering is
  // accepted, and is withdrawn when that submission is not.
  if (files_memory_reuse_dependency) {
    iree_hal_streaming_stream_finalize_memory_reuse_dependency(
        stream, source_stream_id, source_timeline_value, ordered);
  }
  iree_hal_streaming_context_release(context);
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, status);

  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Execution control
//===----------------------------------------------------------------------===//

typedef struct iree_hal_streaming_launch_arguments_t {
  // Native constants passed to HRX dispatch.
  void* constants;
  // Number of bytes in |constants|.
  iree_host_size_t constants_size;
  // HRX buffer bindings passed to dispatch.
  hrx_buffer_ref_t* bindings;
  // Number of entries in |bindings|.
  iree_host_size_t binding_count;
  // Whether |constants| already contains a target-native argument image.
  bool use_raw_arguments;
} iree_hal_streaming_launch_arguments_t;

static iree_status_t iree_hal_streaming_prepare_launch_arguments(
    const iree_hal_streaming_symbol_t* symbol,
    const iree_hal_streaming_dispatch_params_t* params,
    iree_hal_streaming_context_t* context, bool has_parameter_metadata,
    bool is_empty_native_kernel, bool is_pre_packed, bool is_args_array,
    uint8_t* argument_storage, iree_host_size_t constants_storage_size,
    iree_host_size_t constants_capacity, iree_host_size_t binding_capacity,
    iree_hal_streaming_launch_arguments_t* out_arguments) {
  *out_arguments = (iree_hal_streaming_launch_arguments_t){
      .constants = constants_capacity ? argument_storage : NULL,
      .constants_size = symbol->export_info->constant_byte_length,
      .bindings = binding_capacity ? (hrx_buffer_ref_t*)(argument_storage +
                                                         constants_storage_size)
                                   : NULL,
      .binding_count = binding_capacity,
      .use_raw_arguments = false,
  };

  if (is_pre_packed) {
    // Pre-packed buffers are already in native kernarg layout. They may
    // contain device pointers either as formal pointer arguments or inside
    // opaque data, so preserve the bytes exactly and rely on HIP lifetime
    // ordering instead of trying to translate visible pointer slots.
    IREE_RETURN_IF_ERROR(
        iree_hal_streaming_validate_prepacked_kernel_arguments(symbol, params));
    out_arguments->constants = params->buffer;
    out_arguments->constants_size = params->buffer_size;
    out_arguments->binding_count = 0;
    out_arguments->use_raw_arguments = true;
    return iree_ok_status();
  }

  if (is_args_array) {
    // Pointer-array launches are converted to native kernarg bytes. This keeps
    // formal pointer arguments and pointers nested inside copied structs on the
    // same device-pointer contract.
    IREE_RETURN_IF_ERROR(iree_hal_streaming_pack_raw_argument_list(
        symbol, (void**)params->buffer, out_arguments->constants,
        &out_arguments->constants_size));
    out_arguments->binding_count = 0;
    out_arguments->use_raw_arguments = true;
    return iree_ok_status();
  }

  if (!has_parameter_metadata && params->buffer) {
    // Native kernel with pre-packed buffer: pass raw arguments directly. This
    // path is only valid when the caller did not declare the buffer as a HIP
    // args array, because a void** parameter list is not a native kernarg pack.
    out_arguments->constants = params->buffer;
    out_arguments->constants_size = params->buffer_size;
    out_arguments->binding_count = 0;
    out_arguments->use_raw_arguments = true;
    return iree_ok_status();
  }

  if (params->buffer) {
    // Unflagged launches use the shared metadata path. HIP entry points mark
    // native kernarg bytes with PRE_PACKED or provide ARGS_ARRAY so device
    // pointer values are preserved without depending on reflected pointer
    // slots.
    iree_status_t status = iree_hal_streaming_unpack_parameters(
        context, symbol, params->buffer, out_arguments->binding_count,
        out_arguments->constants, out_arguments->bindings);
    if (iree_status_is_ok(status)) {
      return status;
    }
    if (iree_status_code(status) != IREE_STATUS_NOT_FOUND) {
      return status;
    }

    // External device pointers cannot be expressed as HAL bindings. Preserve
    // the caller's raw argument image instead of partially translating it.
    iree_status_ignore(status);
    out_arguments->constants = params->buffer;
    out_arguments->constants_size = params->buffer_size;
    out_arguments->binding_count = 0;
    out_arguments->use_raw_arguments = true;
    return iree_ok_status();
  }

  if (is_empty_native_kernel) {
    out_arguments->constants = NULL;
    out_arguments->constants_size = 0;
    out_arguments->binding_count = 0;
    out_arguments->use_raw_arguments = true;
    return iree_ok_status();
  }

  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "kernel launch missing parameter storage");
}

iree_status_t iree_hal_streaming_launch_kernel(
    iree_hal_streaming_symbol_t* symbol,
    const iree_hal_streaming_dispatch_params_t* params,
    iree_hal_streaming_stream_t* stream) {
  IREE_ASSERT_ARGUMENT(symbol);
  IREE_ASSERT_ARGUMENT(params);
  IREE_ASSERT_ARGUMENT(stream);
  IREE_TRACE_ZONE_BEGIN(z0);

  const bool cooperative_dispatch = iree_any_bit_set(
      params->flags, IREE_HAL_STREAMING_DISPATCH_FLAG_COOPERATIVE);

  if (IREE_UNLIKELY(stream->is_transfer_only)) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "kernel launch on a transfer-only stream");
  }

  // Verify the symbol is a function.
  if (symbol->type != IREE_HAL_STREAMING_SYMBOL_TYPE_FUNCTION) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "symbol is not a function (type=%d)", symbol->type);
  }

  // Verify parameter storage early for metadata-described launches. The
  // concrete branch below decides whether the storage is a native byte image,
  // a pointer array to pack, or a shared unflagged metadata buffer.
  const hrx_executable_export_info_t* export_info = symbol->export_info;
  if (!params->buffer && export_info->parameter_count > 0) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "direct kernel launch missing expected parameters");
  }

  iree_hal_streaming_context_t* context = NULL;
  if (!iree_hal_streaming_stream_retain_context(stream, &context)) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "stream execution context has been destroyed");
  }
  iree_status_t status = iree_ok_status();

  // Avoid entering the capture transaction on the ordinary launch path. The
  // submission lock below revalidates the stream in case capture begins after
  // this context-wide snapshot.
  iree_hal_streaming_capture_kernel_t capture = {
      .symbol = symbol,
      .params = params,
  };
  bool was_captured = false;
  if (IREE_UNLIKELY(iree_hal_streaming_context_has_capture_streams(context))) {
    status = iree_hal_streaming_capture_try_record_node(
        stream, iree_hal_streaming_capture_record_kernel, &capture,
        &was_captured);
    if (!iree_status_is_ok(status)) {
      iree_hal_streaming_context_release(context);
      IREE_TRACE_ZONE_END(z0);
      return status;
    }
  }
  if (was_captured) {
    iree_hal_streaming_context_release(context);
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }

  const bool has_parameter_metadata =
      export_info->parameters != NULL || export_info->parameter_count == 0;
  const bool is_empty_native_kernel = export_info->parameter_count == 0;

  // Check if this is a pre-packed buffer (HIP_LAUNCH_PARAM_BUFFER format).
  // Pre-packed buffers are already in the kernel's native ABI format and must
  // be passed directly without unpacking or pointer rewriting.
  const bool is_pre_packed =
      (params->flags & IREE_HAL_STREAMING_DISPATCH_FLAG_PRE_PACKED) != 0;
  const bool is_args_array =
      (params->flags & IREE_HAL_STREAMING_DISPATCH_FLAG_ARGS_ARRAY) != 0;
  if (is_args_array && !is_empty_native_kernel &&
      (!has_parameter_metadata ||
       !(export_info->parameter_layout_flags &
         HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE))) {
    iree_hal_streaming_context_release(context);
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "non-empty args-array kernel launch requires parameter metadata");
  }
  if (!is_pre_packed && !is_args_array && !params->buffer &&
      !is_empty_native_kernel) {
    iree_hal_streaming_context_release(context);
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "kernel launch missing parameter storage");
  }

  // Use one aligned temporary allocation for constants and binding refs. Most
  // kernels fit in a bounded inline buffer; larger reflected layouts fall back
  // to the stream host allocator and leave through one cleanup path.
  iree_host_size_t constants_capacity = 0;
  iree_host_size_t binding_capacity = 0;
  if (is_args_array && !is_empty_native_kernel) {
    constants_capacity = symbol->native_argument_byte_length;
  } else if (!is_pre_packed && has_parameter_metadata) {
    constants_capacity = export_info->constant_byte_length;
    binding_capacity = export_info->binding_count;
  }
  iree_host_size_t constants_storage_size = 0;
  iree_host_size_t bindings_storage_size = 0;
  iree_host_size_t temporary_storage_size = 0;
  if (IREE_UNLIKELY(!iree_host_size_checked_align(
                        constants_capacity, iree_alignof(hrx_buffer_ref_t),
                        &constants_storage_size) ||
                    !iree_host_size_checked_mul(binding_capacity,
                                                sizeof(hrx_buffer_ref_t),
                                                &bindings_storage_size) ||
                    !iree_host_size_checked_add(constants_storage_size,
                                                bindings_storage_size,
                                                &temporary_storage_size))) {
    status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "kernel argument storage size overflow");
  }

  enum { IREE_HAL_STREAMING_INLINE_ARGUMENT_STORAGE_SIZE = 256 };
  iree_alignas(iree_max_align_t) uint8_t
      inline_argument_storage[IREE_HAL_STREAMING_INLINE_ARGUMENT_STORAGE_SIZE];
  uint8_t* allocated_argument_storage = NULL;
  uint8_t* argument_storage = inline_argument_storage;
  if (iree_status_is_ok(status) &&
      temporary_storage_size > sizeof(inline_argument_storage)) {
    status = iree_allocator_malloc_uninitialized(
        stream->host_allocator, temporary_storage_size,
        (void**)&allocated_argument_storage);
    if (iree_status_is_ok(status)) {
      argument_storage = allocated_argument_storage;
    }
  }

  iree_hal_streaming_launch_arguments_t arguments = {0};
  if (iree_status_is_ok(status)) {
    if (temporary_storage_size > 0 && !is_args_array) {
      memset(argument_storage, 0, temporary_storage_size);
    }
    status = iree_hal_streaming_prepare_launch_arguments(
        symbol, params, context, has_parameter_metadata, is_empty_native_kernel,
        is_pre_packed, is_args_array, argument_storage, constants_storage_size,
        constants_capacity, binding_capacity, &arguments);
  }

  if (iree_status_is_ok(status)) {
    // Create IREE dispatch config.
    const hrx_dispatch_config_t config = {
        .workgroup_size =
            {
                params->block_dim[0],
                params->block_dim[1],
                params->block_dim[2],
            },
        .workgroup_count =
            {
                params->grid_dim[0],
                params->grid_dim[1],
                params->grid_dim[2],
            },
        .workitem_count =
            {
                params->workitem_count[0],
                params->workitem_count[1],
                params->workitem_count[2],
            },
        .dynamic_workgroup_local_memory_bytes = params->shared_memory_bytes,
    };

    // HIP launches use native kernarg bytes. The AMDGPU queue code still
    // populates the dispatch implicit arguments for CUSTOM_DIRECT_ARGUMENTS;
    // this flag only says that the explicit argument payload is already native.
    uint32_t flags = (arguments.use_raw_arguments || is_pre_packed)
                         ? HRX_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS
                         : HRX_DISPATCH_FLAG_NONE;
    if (cooperative_dispatch) {
      flags |= HRX_DISPATCH_FLAG_COOPERATIVE;
    }

    for (;;) {
      iree_slim_mutex_lock(&stream->mutex);
      if (IREE_UNLIKELY(stream->context != context)) {
        status =
            iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                             "stream execution context has been destroyed");
        iree_slim_mutex_unlock(&stream->mutex);
        break;
      }
      if (IREE_UNLIKELY(stream->capture_status !=
                        IREE_HAL_STREAMING_CAPTURE_STATUS_NONE)) {
        iree_slim_mutex_unlock(&stream->mutex);
        was_captured = false;
        status = iree_hal_streaming_capture_try_record_node(
            stream, iree_hal_streaming_capture_record_kernel, &capture,
            &was_captured);
        if (!iree_status_is_ok(status) || was_captured) {
          break;
        }
        continue;
      }

      if (iree_status_is_ok(status)) {
        hrx_queue_t dispatch_queue =
            iree_hal_streaming_queue_lease_queue(&stream->queue_lease);
        if (cooperative_dispatch) {
          status = iree_hal_streaming_stream_select_cooperative_queue_locked(
              stream, &dispatch_queue);
        }
        if (iree_status_is_ok(status)) {
          status = HRX_CALL(hrx_stream_dispatch_on_queue(
              stream->hrx_stream, dispatch_queue, symbol->executable,
              symbol->export_ordinal, &config, arguments.constants,
              arguments.constants_size, arguments.bindings,
              arguments.binding_count, flags));
        }
      }
      iree_slim_mutex_unlock(&stream->mutex);
      break;
    }
  }
  iree_allocator_free(stream->host_allocator, allocated_argument_storage);
  iree_hal_streaming_context_release(context);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

typedef struct iree_hal_streaming_prepared_launch_t {
  // Temporary native argument bytes consumed during command recording.
  uint8_t* constants;
  // Number of bytes in |constants|.
  iree_host_size_t constants_size;
} iree_hal_streaming_prepared_launch_t;

static int iree_hal_streaming_compare_stream_ids(const void* lhs,
                                                 const void* rhs) {
  const iree_hal_streaming_stream_t* lhs_stream =
      *(iree_hal_streaming_stream_t* const*)lhs;
  const iree_hal_streaming_stream_t* rhs_stream =
      *(iree_hal_streaming_stream_t* const*)rhs;
  if (lhs_stream->stream_id < rhs_stream->stream_id) {
    return -1;
  }
  if (lhs_stream->stream_id > rhs_stream->stream_id) {
    return 1;
  }
  const uintptr_t lhs_address = (uintptr_t)lhs_stream;
  const uintptr_t rhs_address = (uintptr_t)rhs_stream;
  return lhs_address < rhs_address ? -1 : lhs_address > rhs_address ? 1 : 0;
}

iree_status_t iree_hal_streaming_launch_kernel_batch(
    iree_host_size_t launch_count,
    const iree_hal_streaming_kernel_launch_t* launches) {
  if (launch_count == 0 || !launches) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "kernel launch batch must not be empty");
  }

  iree_host_size_t prepared_size = 0;
  iree_host_size_t lock_order_size = 0;
  if (!iree_host_size_checked_mul(launch_count,
                                  sizeof(iree_hal_streaming_prepared_launch_t),
                                  &prepared_size) ||
      !iree_host_size_checked_mul(launch_count, sizeof(launches[0].stream),
                                  &lock_order_size)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "kernel launch batch allocation size overflow");
  }

  iree_host_size_t constants_size = 0;
  for (iree_host_size_t i = 0; i < launch_count; ++i) {
    const iree_hal_streaming_kernel_launch_t* launch = &launches[i];
    if (!launch->symbol || !launch->stream) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "kernel launch batch contains a null handle");
    }
    if (launch->stream->is_transfer_only) {
      return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                              "kernel launch on a transfer-only stream");
    }
    if (launch->symbol->type != IREE_HAL_STREAMING_SYMBOL_TYPE_FUNCTION) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "kernel launch batch symbol is not a function");
    }
    if (launch->params.flags != IREE_HAL_STREAMING_DISPATCH_FLAG_ARGS_ARRAY) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "kernel launch batch requires pointer-array arguments");
    }

    const hrx_executable_export_info_t* export_info =
        launch->symbol->export_info;
    if (!launch->params.buffer && export_info->parameter_count > 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "kernel launch is missing parameter storage");
    }
    if (export_info->parameter_count > 0 &&
        (!export_info->parameters ||
         !(export_info->parameter_layout_flags &
           HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE))) {
      return iree_make_status(
          IREE_STATUS_UNIMPLEMENTED,
          "non-empty pointer-array launch requires parameter metadata");
    }

    const iree_host_size_t launch_constants_size =
        export_info->parameter_count > 0
            ? launch->symbol->native_argument_byte_length
            : 0;
    if (!iree_host_size_checked_add(constants_size, launch_constants_size,
                                    &constants_size)) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "kernel argument storage size overflow");
    }
  }

  iree_host_size_t allocation_size = 0;
  if (!iree_host_size_checked_add(prepared_size, lock_order_size,
                                  &allocation_size) ||
      !iree_host_size_checked_add(allocation_size, constants_size,
                                  &allocation_size)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "kernel launch batch allocation size overflow");
  }

  const iree_allocator_t host_allocator = launches[0].stream->host_allocator;
  uint8_t* allocation = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
      host_allocator, allocation_size, (void**)&allocation));
  iree_hal_streaming_prepared_launch_t* prepared =
      (iree_hal_streaming_prepared_launch_t*)allocation;
  iree_hal_streaming_stream_t** lock_order =
      (iree_hal_streaming_stream_t**)(allocation + prepared_size);
  uint8_t* constants = allocation + prepared_size + lock_order_size;
  memset(prepared, 0, prepared_size);

  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < launch_count && iree_status_is_ok(status);
       ++i) {
    const iree_hal_streaming_kernel_launch_t* launch = &launches[i];
    lock_order[i] = launch->stream;
    const iree_host_size_t constants_capacity =
        launch->symbol->export_info->parameter_count > 0
            ? launch->symbol->native_argument_byte_length
            : 0;
    prepared[i].constants = constants_capacity ? constants : NULL;
    prepared[i].constants_size = constants_capacity;
    status = iree_hal_streaming_pack_raw_argument_list(
        launch->symbol, (void**)launch->params.buffer, prepared[i].constants,
        &prepared[i].constants_size);
    constants += constants_capacity;
  }

  if (iree_status_is_ok(status)) {
    qsort(lock_order, launch_count, sizeof(lock_order[0]),
          iree_hal_streaming_compare_stream_ids);
    for (iree_host_size_t i = 1; i < launch_count; ++i) {
      if (lock_order[i - 1] == lock_order[i]) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "kernel launch batch repeats a stream");
        break;
      }
    }
  }

  iree_host_size_t locked_count = 0;
  if (iree_status_is_ok(status)) {
    for (; locked_count < launch_count; ++locked_count) {
      iree_slim_mutex_lock(&lock_order[locked_count]->mutex);
    }
    for (iree_host_size_t i = 0; i < launch_count; ++i) {
      if (!lock_order[i]->context) {
        status =
            iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                             "kernel launch batch contains a detached stream");
        break;
      }
      if (lock_order[i]->capture_status !=
          IREE_HAL_STREAMING_CAPTURE_STATUS_NONE) {
        status = iree_make_status(
            IREE_STATUS_FAILED_PRECONDITION,
            "kernel launch batch does not support stream capture");
        break;
      }
    }
  }

  iree_host_size_t recorded_count = 0;
  for (iree_host_size_t i = 0; i < launch_count && iree_status_is_ok(status);
       ++i) {
    const iree_hal_streaming_kernel_launch_t* launch = &launches[i];
    const hrx_dispatch_config_t config = {
        .workgroup_size =
            {
                launch->params.block_dim[0],
                launch->params.block_dim[1],
                launch->params.block_dim[2],
            },
        .workgroup_count =
            {
                launch->params.grid_dim[0],
                launch->params.grid_dim[1],
                launch->params.grid_dim[2],
            },
        .workitem_count =
            {
                launch->params.workitem_count[0],
                launch->params.workitem_count[1],
                launch->params.workitem_count[2],
            },
        .dynamic_workgroup_local_memory_bytes =
            launch->params.shared_memory_bytes,
    };
    const uint32_t flags = HRX_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS;
    status = HRX_CALL(hrx_stream_dispatch(
        launch->stream->hrx_stream, launch->symbol->executable,
        launch->symbol->export_ordinal, &config, prepared[i].constants,
        prepared[i].constants_size, /*bindings=*/NULL, /*binding_count=*/0,
        flags));
    if (iree_status_is_ok(status)) {
      ++recorded_count;
    }
  }

  while (locked_count > 0) {
    iree_slim_mutex_unlock(&lock_order[--locked_count]->mutex);
  }
  // Submit every recorded member before returning so independent device queues
  // can overlap. This remains asynchronous: flushing only transfers ownership
  // to the queues and does not wait for completion.
  for (iree_host_size_t i = 0; i < recorded_count; ++i) {
    status = iree_status_join(
        status, iree_hal_streaming_stream_flush(launches[i].stream));
  }

  iree_allocator_free(host_allocator, allocation);
  return status;
}
