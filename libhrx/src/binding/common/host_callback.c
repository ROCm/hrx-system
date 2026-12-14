// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/host_callback.h"

#include <string.h>

#include "iree/async/semaphore.h"
#include "iree/hal/semaphore.h"

struct iree_hal_streaming_host_callback_job_t {
  // Caller, HAL invocation, and ready worker references protect the capture.
  iree_hal_resource_t resource;
  // Allocator copied from the owning frontend for terminal cleanup.
  iree_allocator_t host_allocator;
  // Borrowed registry owner until the capture ends. Failed releases detach
  // from the queue's live captures while awaiting native teardown.
  iree_hal_streaming_host_callback_queue_t* queue;
  // Next ready callback, linked only while queued under the owner's mutex.
  iree_hal_streaming_host_callback_job_t* next;
  // Application function or compatibility CPU copy invoked by the worker.
  iree_hal_streaming_host_callback_t callback;
  // Borrowed argument or inline parameter copy, with referenced objects
  // optionally protected by captured_resource.
  void* user_data;
  // Retained callback payload released before publishing callback completion.
  iree_hal_resource_t* captured_resource;
  // Retained native callback completion list, populated only upon readiness.
  iree_hal_semaphore_list_t signals;
};

static void iree_hal_streaming_host_callback_destroy(
    iree_hal_resource_t* base_resource) {
  iree_hal_streaming_host_callback_job_t* callback = (void*)base_resource;
  iree_hal_resource_release(callback->captured_resource);
  iree_hal_semaphore_list_free(callback->signals, callback->host_allocator);
  // Native cancellation may release callback payloads after a failed stream's
  // semaphore becomes observable. Keep frontend device owners until every
  // native capture has actually released its payload and completion list.
  iree_hal_streaming_host_callback_queue_t* queue = callback->queue;
  if (queue) {
    iree_slim_mutex_lock(&queue->mutex);
    --queue->capture_count;
    iree_notification_post(&queue->notification, IREE_ALL_WAITERS);
    iree_slim_mutex_unlock(&queue->mutex);
  }
  iree_allocator_free(callback->host_allocator, callback);
}

static const iree_hal_resource_vtable_t
    iree_hal_streaming_host_callback_vtable = {
        .destroy = iree_hal_streaming_host_callback_destroy,
};

static void iree_hal_streaming_host_callback_run(
    iree_hal_streaming_host_callback_job_t* callback) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_status_t status = iree_ok_status();
  if (callback->callback.type ==
      IREE_HAL_STREAMING_HOST_CALLBACK_TYPE_OPERATION) {
    status = callback->callback.operation(callback->user_data);
  } else {
    callback->callback.function(callback->user_data);
  }
  // End captured CPU state before waking stream consumers. The worker still
  // owns the capture while signaling may synchronously dispatch continuations.
  iree_hal_resource_release(callback->captured_resource);
  callback->captured_resource = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_hal_semaphore_list_signal(callback->signals, NULL);
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_semaphore_list_fail(callback->signals, status);
  }
  iree_hal_resource_release(&callback->resource);
  IREE_TRACE_ZONE_END(z0);
}

static int iree_hal_streaming_host_callback_queue_main(void* user_data) {
  iree_hal_streaming_host_callback_queue_t* queue = user_data;
  while (true) {
    const iree_wait_token_t token =
        iree_notification_prepare_wait(&queue->notification);
    iree_slim_mutex_lock(&queue->mutex);
    iree_hal_streaming_host_callback_job_t* callback = queue->head;
    if (callback) {
      queue->head = callback->next;
      if (!queue->head) {
        queue->tail = NULL;
      }
    }
    const bool stopping = queue->stopping && queue->capture_count == 0;
    iree_slim_mutex_unlock(&queue->mutex);
    if (callback || stopping) {
      iree_notification_cancel_wait(&queue->notification);
      if (!callback) {
        break;
      }
      iree_hal_streaming_host_callback_run(callback);
    } else {
      iree_notification_commit_wait(&queue->notification, token,
                                    IREE_DURATION_ZERO,
                                    IREE_TIME_INFINITE_FUTURE);
    }
  }
  return 0;
}

void iree_hal_streaming_host_callback_queue_initialize(
    iree_allocator_t host_allocator,
    iree_hal_streaming_host_callback_queue_t* out_queue) {
  memset(out_queue, 0, sizeof(*out_queue));
  out_queue->host_allocator = host_allocator;
  iree_slim_mutex_initialize(&out_queue->mutex);
  iree_notification_initialize(&out_queue->notification);
}

static bool iree_hal_streaming_host_callback_queue_is_idle(void* user_data) {
  iree_hal_streaming_host_callback_queue_t* queue = user_data;
  iree_slim_mutex_lock(&queue->mutex);
  const bool idle = queue->capture_count == 0;
  iree_slim_mutex_unlock(&queue->mutex);
  return idle;
}

void iree_hal_streaming_host_callback_queue_stop(
    iree_hal_streaming_host_callback_queue_t* queue) {
  iree_slim_mutex_lock(&queue->mutex);
  queue->stopping = true;
  iree_thread_t* thread = queue->thread;
  queue->thread = NULL;
  iree_notification_post(&queue->notification, IREE_ALL_WAITERS);
  iree_slim_mutex_unlock(&queue->mutex);
  iree_notification_await(&queue->notification,
                          iree_hal_streaming_host_callback_queue_is_idle, queue,
                          iree_infinite_timeout());
  iree_thread_release(thread);
}

void iree_hal_streaming_host_callback_queue_deinitialize(
    iree_hal_streaming_host_callback_queue_t* queue) {
  iree_hal_streaming_host_callback_queue_stop(queue);
  while (queue->failed_releases) {
    iree_hal_streaming_host_callback_job_t* callback = queue->failed_releases;
    queue->failed_releases = callback->next;
    iree_hal_resource_release(&callback->resource);
  }
  iree_notification_deinitialize(&queue->notification);
  iree_slim_mutex_deinitialize(&queue->mutex);
}

// Transfers one job reference to the worker.
static void iree_hal_streaming_host_callback_enqueue_locked(
    iree_hal_streaming_host_callback_queue_t* queue,
    iree_hal_streaming_host_callback_job_t* callback) {
  if (queue->tail) {
    queue->tail->next = callback;
  } else {
    queue->head = callback;
  }
  queue->tail = callback;
  // Shutdown can be waiting for the same notification as the worker.
  iree_notification_post(&queue->notification,
                         queue->stopping ? IREE_ALL_WAITERS : 1);
}

static iree_status_t iree_hal_streaming_host_callback_ready(
    void* user_data, const uint64_t args[4],
    iree_hal_host_call_context_t* context) {
  iree_hal_streaming_host_callback_job_t* callback = user_data;
  IREE_RETURN_IF_ERROR(iree_hal_semaphore_list_clone(
      &context->signal_semaphore_list, callback->host_allocator,
      &callback->signals));
  iree_hal_streaming_host_callback_queue_t* queue = callback->queue;
  iree_slim_mutex_lock(&queue->mutex);
  const bool stopping = queue->stopping;
  if (!stopping) {
    iree_hal_resource_retain(&callback->resource);
    iree_hal_streaming_host_callback_enqueue_locked(queue, callback);
  }
  iree_slim_mutex_unlock(&queue->mutex);
  return iree_status_from_code(stopping ? IREE_STATUS_CANCELLED
                                        : IREE_STATUS_DEFERRED);
}

iree_status_t iree_hal_streaming_host_callback_prepare(
    iree_hal_streaming_host_callback_queue_t* queue,
    iree_hal_streaming_host_callback_t callback_code, void* user_data,
    iree_host_size_t user_data_size, iree_hal_resource_t* resource,
    iree_hal_host_call_t* out_call) {
  iree_hal_streaming_host_callback_job_t* callback = NULL;
  const iree_host_size_t payload_offset =
      iree_sizeof_struct(iree_hal_streaming_host_callback_job_t);
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(queue->host_allocator,
                                             payload_offset + user_data_size,
                                             (void**)&callback));
  iree_hal_resource_initialize(&iree_hal_streaming_host_callback_vtable,
                               &callback->resource);
  callback->host_allocator = queue->host_allocator;
  callback->queue = queue;
  callback->callback = callback_code;
  callback->user_data = user_data;
  if (user_data_size > 0) {
    callback->user_data = (uint8_t*)callback + payload_offset;
    memcpy(callback->user_data, user_data, user_data_size);
  }
  callback->captured_resource = resource;
  iree_hal_resource_retain(resource);
  iree_slim_mutex_lock(&queue->mutex);
  ++queue->capture_count;
  iree_status_t status = iree_ok_status();
  if (!queue->thread) {
    const iree_thread_create_params_t params = {
        .name = IREE_SV("hrx-host-call"),
    };
    status =
        iree_thread_create(iree_hal_streaming_host_callback_queue_main, queue,
                           params, queue->host_allocator, &queue->thread);
  }
  iree_slim_mutex_unlock(&queue->mutex);
  if (iree_status_is_ok(status)) {
    *out_call = iree_hal_make_host_call_with_resource(
        iree_hal_streaming_host_callback_ready, callback, &callback->resource);
  } else {
    iree_hal_resource_release(&callback->resource);
  }
  return status;
}

// The worker also drops the captured resource after this callout.
static void iree_hal_streaming_host_callback_release_point(void* user_data) {
  iree_async_semaphore_timepoint_t* point = user_data;
  iree_hal_semaphore_release(iree_hal_semaphore_cast(point->semaphore));
}

static void iree_hal_streaming_host_callback_retire(
    void* user_data, iree_async_semaphore_timepoint_t* point,
    iree_status_t status) {
  iree_hal_streaming_host_callback_job_t* job = user_data;
  iree_hal_streaming_host_callback_queue_t* queue = job->queue;
  if (iree_status_is_ok(status)) {
    // Timepoint notifications may run inside admission or native progress.
    // Never invoke application code on that stack.
    iree_slim_mutex_lock(&queue->mutex);
    iree_hal_streaming_host_callback_enqueue_locked(queue, job);
    iree_slim_mutex_unlock(&queue->mutex);
  } else {
    // The failure remains sticky on the stream. Keep only host ownership,
    // without holding a semaphore or blocking native teardown.
    iree_status_free(status);
    iree_hal_streaming_host_callback_release_point(point);
    iree_slim_mutex_lock(&queue->mutex);
    job->queue = NULL;
    job->next = queue->failed_releases;
    queue->failed_releases = job;
    --queue->capture_count;
    iree_notification_post(&queue->notification, IREE_ALL_WAITERS);
    iree_slim_mutex_unlock(&queue->mutex);
  }
}

iree_status_t iree_hal_streaming_host_callback_release_after(
    iree_hal_streaming_host_callback_queue_t* queue,
    iree_hal_semaphore_t* semaphore, uint64_t value,
    iree_hal_resource_t* resource) {
  iree_async_semaphore_timepoint_t point = {
      .callback = iree_hal_streaming_host_callback_retire};
  iree_hal_host_call_t call;
  IREE_RETURN_IF_ERROR(iree_hal_streaming_host_callback_prepare(
      queue,
      iree_hal_streaming_make_host_function(
          iree_hal_streaming_host_callback_release_point),
      &point, sizeof(point), resource, &call));
  iree_hal_streaming_host_callback_job_t* job = call.user_data;
  iree_async_semaphore_timepoint_t* owned_point = job->user_data;
  owned_point->user_data = job;
  iree_hal_semaphore_retain(semaphore);
  // Successful registration transfers the preparation reference even if the
  // notification fires inline. On rejection the original owner is unchanged.
  iree_status_t status = iree_async_semaphore_acquire_timepoint(
      (iree_async_semaphore_t*)semaphore, value, owned_point);
  if (!iree_status_is_ok(status)) {
    iree_hal_semaphore_release(semaphore);
    iree_hal_resource_release(call.resource);
  }
  return status;
}
