// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/storage/native_batch.h"

#include "iree/base/threading/mutex.h"

struct loom_runtime_native_batch_t {
  // Allocates the transaction and the published retirement views.
  iree_allocator_t host_allocator;
  // Joins every published root with its final consumer.
  loom_runtime_retirement_t* retirement;
  // Quote and private capacity held until native submission.
  loom_runtime_allocation_request_t allocation;
  // Number of fresh roots, shared by all trailing arrays.
  iree_host_size_t count;
  // Native geometry, immutable from quotation through completion.
  iree_hal_pool_reservation_request_t* requests;
  // Stable caller slots in the same order as the requests.
  iree_hal_buffer_t*** targets;
  // Accepted native reservations held until materialization or rollback.
  iree_hal_pool_reservation_t* reservations;
  // HAL result metadata borrowed by the provider through completion.
  iree_hal_pool_acquire_info_t* infos;
  // Privately materialized views through successful retirement tracking.
  iree_hal_buffer_t** buffers;
  // Nonblocking owner notification, joined before releasing this record.
  loom_runtime_wake_callback_t observer;
  // Protects status publication and the callback's last observer access.
  iree_slim_mutex_t mutex;
  // Original acquisition outcome moved into the terminal advance.
  iree_status_t status;
  // The provider accepted this transaction and owes a completion.
  bool submitted;
  // Cancellation stays effective through a pending callback.
  bool cancelled;
  // The callback has published status and returned the native arrays.
  bool complete;
};

iree_status_t loom_runtime_native_batch_allocate(
    const loom_runtime_allocation_source_t* source, iree_host_size_t count,
    loom_runtime_retirement_t* retirement,
    loom_runtime_wake_callback_t observer, iree_allocator_t host_allocator,
    loom_runtime_native_batch_t** out_batch) {
  *out_batch = NULL;
  iree_host_size_t length, requests, targets, reservations, infos, buffers;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(loom_runtime_native_batch_t), &length,
      IREE_STRUCT_FIELD(count, iree_hal_pool_reservation_request_t, &requests),
      IREE_STRUCT_FIELD(count, iree_hal_buffer_t**, &targets),
      IREE_STRUCT_FIELD(count, iree_hal_pool_reservation_t, &reservations),
      IREE_STRUCT_FIELD(count, iree_hal_pool_acquire_info_t, &infos),
      IREE_STRUCT_FIELD(count, iree_hal_buffer_t*, &buffers)));
  uint8_t* storage = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, length, (void**)&storage));
  loom_runtime_native_batch_t* batch = (loom_runtime_native_batch_t*)storage;
  batch->host_allocator = host_allocator;
  batch->retirement = retirement;
  batch->allocation.source = source;
  batch->count = count;
  batch->requests = (iree_hal_pool_reservation_request_t*)(storage + requests);
  batch->targets = (iree_hal_buffer_t***)(storage + targets);
  batch->reservations = (iree_hal_pool_reservation_t*)(storage + reservations);
  batch->infos = (iree_hal_pool_acquire_info_t*)(storage + infos);
  batch->buffers = (iree_hal_buffer_t**)(storage + buffers);
  batch->observer = observer;
  iree_slim_mutex_initialize(&batch->mutex);
  *out_batch = batch;
  return iree_ok_status();
}

void loom_runtime_native_batch_set(loom_runtime_native_batch_t* batch,
                                   iree_host_size_t i,
                                   iree_hal_pool_reservation_request_t request,
                                   iree_hal_buffer_t** target) {
  batch->requests[i] = request;
  batch->targets[i] = target;
}

iree_status_t loom_runtime_native_batch_quote(
    loom_runtime_native_batch_t* batch,
    loom_runtime_allocation_request_t** out_request) {
  IREE_RETURN_IF_ERROR(iree_hal_slab_pool_query_allocation_cost(
      batch->allocation.source->pool, batch->count, batch->requests,
      &batch->allocation.cost));
  *out_request = &batch->allocation;
  return iree_ok_status();
}

static void loom_runtime_native_batch_completed(
    void* user_data, iree_status_t status,
    iree_hal_pool_acquire_result_t result) {
  loom_runtime_native_batch_t* batch = user_data;
  // Credited acquisition is only available on fresh native sources.
  iree_slim_mutex_lock(&batch->mutex);
  batch->status = status;
  batch->complete = true;
  batch->observer.wake(batch->observer.user_data);
  iree_slim_mutex_unlock(&batch->mutex);
}

static iree_status_t loom_runtime_native_batch_publish(
    loom_runtime_native_batch_t* batch) {
  iree_hal_pool_t* pool = batch->allocation.source->pool;
  iree_status_t status = iree_ok_status();
  if (!batch->cancelled) {
    status = iree_hal_pool_materialize_reservations(
        pool, batch->count, batch->requests, batch->reservations,
        IREE_HAL_POOL_MATERIALIZE_FLAG_TRANSFER_RESERVATION_OWNERSHIP,
        batch->buffers);
  }
  if (batch->cancelled || !iree_status_is_ok(status)) {
    iree_hal_pool_release_reservations(pool, batch->count, batch->reservations,
                                       NULL);
    return status;
  }
  iree_hal_pool_advise_asan_reservations(
      pool, batch->count, batch->reservations,
      IREE_HAL_ASAN_RANGE_ADVICE_FLAG_ALLOCATED);
  for (iree_host_size_t i = 0; i < batch->count && iree_status_is_ok(status);
       ++i) {
    status = loom_runtime_retirement_track(
        batch->retirement, &batch->buffers[i], batch->host_allocator);
  }
  for (iree_host_size_t i = 0; i < batch->count; ++i) {
    if (iree_status_is_ok(status)) {
      *batch->targets[i] = batch->buffers[i];
    } else {
      iree_hal_buffer_release(batch->buffers[i]);
    }
  }
  return status;
}

iree_status_t loom_runtime_native_batch_advance(
    loom_runtime_native_batch_t** pending, bool cancel) {
  loom_runtime_native_batch_t* batch = *pending;
  batch->cancelled |= cancel;
  iree_status_t status = iree_ok_status();
  if (!batch->cancelled && !batch->submitted) {
    status = iree_hal_slab_pool_acquire_with_credit(
        batch->allocation.source->pool, batch->count, batch->requests,
        &batch->allocation.credit,
        (iree_hal_pool_acquire_callback_t){loom_runtime_native_batch_completed,
                                           batch},
        batch->reservations, batch->infos);
    batch->submitted = iree_status_is_ok(status);
  }
  if (batch->submitted) {
    iree_slim_mutex_lock(&batch->mutex);
    const bool complete = batch->complete;
    iree_slim_mutex_unlock(&batch->mutex);
    if (!complete) {
      return iree_ok_status();
    }
    status = batch->status;
    if (iree_status_is_ok(status)) {
      status = loom_runtime_native_batch_publish(batch);
    }
  } else {
    iree_hal_memory_credit_return(&batch->allocation.credit);
  }
  *pending = NULL;
  iree_slim_mutex_deinitialize(&batch->mutex);
  iree_allocator_free(batch->host_allocator, batch);
  return status;
}
