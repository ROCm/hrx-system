// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/storage/native_batch.h"

#include "iree/base/threading/mutex.h"

typedef struct loom_runtime_native_result_t {
  // Stable callback owner, shared by all batches through terminal advance.
  loom_runtime_native_acquisition_t* owner;
  // First root in the acquisition's arrays.
  iree_host_size_t first;
  // Number of roots in this provider call.
  iree_host_size_t count;
  // Borrowed immutable geometry or the corresponding slice populated by set.
  const iree_hal_pool_reservation_request_t* requests;
  // Optional owner of pre-resolved roots, live through publication.
  const loom_runtime_native_batch_t* binding;
  // The callback transferred live reservations requiring publication or return.
  bool acquired;
} loom_runtime_native_result_t;

struct loom_runtime_native_acquisition_t {
  // Allocates the transaction and the published retirement views.
  iree_allocator_t host_allocator;
  // Joins every published root with its final consumer.
  loom_runtime_retirement_t* retirement;
  // Quotes and private credits, in submission order.
  loom_runtime_allocation_requests_t allocations;
  // Independent provider outcomes, one per quote.
  loom_runtime_native_result_t* results;
  // Native geometry, immutable from quotation through completion.
  iree_hal_pool_reservation_request_t* requests;
  // Stable caller slots in the same order as the requests.
  iree_hal_buffer_t*** targets;
  // Accepted native reservations held until materialization or rollback.
  iree_hal_pool_reservation_t* reservations;
  // HAL result metadata borrowed by the providers through completion.
  iree_hal_pool_acquire_info_t* infos;
  // Reused across batches during serialized publication.
  iree_hal_buffer_t** buffers;
  // The last callback schedules the serialized owner.
  loom_runtime_wake_callback_t observer;
  // Joins callback publication and the last access to the observer.
  iree_slim_mutex_t mutex;
  // Original submission and completion errors transferred on terminal advance.
  iree_status_t status;
  // Preclaimed callbacks still owed, including during submission.
  iree_host_size_t pending;
  // Submission ran once, including any rejected tail.
  bool submitted;
  // Cancellation stays effective through all pending callbacks.
  bool cancelled;
};

iree_status_t loom_runtime_native_acquisition_allocate(
    const loom_runtime_native_batch_t* batches,
    loom_runtime_retirement_t* retirement,
    loom_runtime_wake_callback_t observer, iree_allocator_t host_allocator,
    loom_runtime_native_acquisition_t** out_acquisition) {
  *out_acquisition = NULL;
  iree_host_size_t batch_count = 0, count = 0, target_count = 0, largest = 0;
  for (const loom_runtime_native_batch_t* batch = batches; batch;
       batch = batch->next) {
    ++batch_count;
    if (!iree_host_size_checked_add(count, batch->count, &count)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "too many native storage roots");
    }
    largest = iree_max(largest, batch->count);
    if (!batch->requests) {
      target_count += batch->count;
    }
  }
  iree_host_size_t length, allocations, results, requests, targets;
  iree_host_size_t reservations, infos, buffers;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(loom_runtime_native_acquisition_t), &length,
      IREE_STRUCT_FIELD(batch_count, loom_runtime_allocation_request_t,
                        &allocations),
      IREE_STRUCT_FIELD(batch_count, loom_runtime_native_result_t, &results),
      IREE_STRUCT_FIELD(target_count, iree_hal_pool_reservation_request_t,
                        &requests),
      IREE_STRUCT_FIELD(target_count, iree_hal_buffer_t**, &targets),
      IREE_STRUCT_FIELD(count, iree_hal_pool_reservation_t, &reservations),
      IREE_STRUCT_FIELD(count, iree_hal_pool_acquire_info_t, &infos),
      IREE_STRUCT_FIELD(largest, iree_hal_buffer_t*, &buffers)));
  uint8_t* storage = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, length, (void**)&storage));
  loom_runtime_native_acquisition_t* acquisition =
      (loom_runtime_native_acquisition_t*)storage;
  acquisition->host_allocator = host_allocator;
  acquisition->retirement = retirement;
  acquisition->allocations = (loom_runtime_allocation_requests_t){
      batch_count, (loom_runtime_allocation_request_t*)(storage + allocations)};
  acquisition->results = (loom_runtime_native_result_t*)(storage + results);
  acquisition->requests =
      (iree_hal_pool_reservation_request_t*)(storage + requests);
  acquisition->targets = (iree_hal_buffer_t***)(storage + targets);
  acquisition->reservations =
      (iree_hal_pool_reservation_t*)(storage + reservations);
  acquisition->infos = (iree_hal_pool_acquire_info_t*)(storage + infos);
  acquisition->buffers = (iree_hal_buffer_t**)(storage + buffers);
  acquisition->observer = observer;
  iree_slim_mutex_initialize(&acquisition->mutex);
  iree_host_size_t first = 0;
  for (iree_host_size_t i = 0; i < batch_count; ++i, batches = batches->next) {
    acquisition->allocations.values[i].source = batches->source;
    acquisition->results[i] = (loom_runtime_native_result_t){
        .owner = acquisition,
        .first = first,
        .count = batches->count,
        .requests = batches->requests ? batches->requests
                                      : acquisition->requests + first,
        .binding = batches->requests ? batches : NULL,
    };
    first += batches->count;
  }
  *out_acquisition = acquisition;
  return iree_ok_status();
}

void loom_runtime_native_acquisition_set(
    loom_runtime_native_acquisition_t* acquisition, iree_host_size_t index,
    iree_hal_pool_reservation_request_t request, iree_hal_buffer_t** target) {
  acquisition->requests[index] = request;
  acquisition->targets[index] = target;
}

iree_status_t loom_runtime_native_acquisition_quote(
    loom_runtime_native_acquisition_t* acquisition,
    loom_runtime_allocation_requests_t* out_requests) {
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < acquisition->allocations.count && iree_status_is_ok(status); ++i) {
    loom_runtime_allocation_request_t* allocation =
        &acquisition->allocations.values[i];
    const loom_runtime_native_result_t* result = &acquisition->results[i];
    status = iree_hal_slab_pool_query_allocation_cost(
        allocation->source->pool, result->count, result->requests,
        &allocation->cost);
  }
  if (iree_status_is_ok(status)) {
    *out_requests = acquisition->allocations;
  }
  return status;
}

static void loom_runtime_native_acquisition_completed(
    void* user_data, iree_status_t status,
    iree_hal_pool_acquire_result_t result) {
  loom_runtime_native_result_t* batch = user_data;
  loom_runtime_native_acquisition_t* acquisition = batch->owner;
  iree_slim_mutex_lock(&acquisition->mutex);
  batch->acquired = iree_status_is_ok(status);
  acquisition->status = iree_status_join(acquisition->status, status);
  if (--acquisition->pending == 0) {
    acquisition->observer.wake(acquisition->observer.user_data);
  }
  iree_slim_mutex_unlock(&acquisition->mutex);
}

static void loom_runtime_native_acquisition_submit(
    loom_runtime_native_acquisition_t* acquisition) {
  acquisition->submitted = true;
  const iree_host_size_t count = acquisition->allocations.count;
  acquisition->pending = count;
  iree_host_size_t accepted = 0;
  while (accepted < count) {
    loom_runtime_allocation_request_t* allocation =
        &acquisition->allocations.values[accepted];
    loom_runtime_native_result_t* result = &acquisition->results[accepted];
    iree_status_t status = iree_hal_slab_pool_acquire_with_credit(
        allocation->source->pool, result->count, result->requests,
        &allocation->credit,
        (iree_hal_pool_acquire_callback_t){
            loom_runtime_native_acquisition_completed, result},
        acquisition->reservations + result->first,
        acquisition->infos + result->first);
    accepted += iree_status_is_ok(status);
    if (accepted == count) {
      break;
    }
    // A rejected submission owes no callback. An accepted submission may
    // also have completed with an error before we could offer the next one.
    iree_slim_mutex_lock(&acquisition->mutex);
    acquisition->status = iree_status_join(acquisition->status, status);
    const bool failed = !iree_status_is_ok(acquisition->status);
    if (failed) {
      acquisition->pending -= count - accepted;
    }
    iree_slim_mutex_unlock(&acquisition->mutex);
    if (failed) {
      break;
    }
  }
  for (iree_host_size_t i = accepted; i < count; ++i) {
    iree_hal_memory_credit_return(&acquisition->allocations.values[i].credit);
  }
}

static iree_status_t loom_runtime_native_acquisition_publish(
    loom_runtime_native_acquisition_t* acquisition, iree_host_size_t index) {
  iree_hal_pool_t* pool = acquisition->allocations.values[index].source->pool;
  const loom_runtime_native_result_t* result = &acquisition->results[index];
  iree_hal_pool_reservation_t* reservations =
      acquisition->reservations + result->first;
  iree_hal_buffer_t** buffers = acquisition->buffers;
  iree_status_t status = iree_hal_pool_materialize_reservations(
      pool, result->count, result->requests, reservations,
      IREE_HAL_POOL_MATERIALIZE_FLAG_TRANSFER_RESERVATION_OWNERSHIP, buffers);
  if (!iree_status_is_ok(status)) {
    iree_hal_pool_release_reservations(pool, result->count, reservations, NULL);
    return status;
  }
  iree_hal_pool_advise_asan_reservations(
      pool, result->count, reservations,
      IREE_HAL_ASAN_RANGE_ADVICE_FLAG_ALLOCATED);
  if (result->binding) {
    return result->binding->publish(result->binding, buffers);
  }
  for (iree_host_size_t i = 0; i < result->count && iree_status_is_ok(status);
       ++i) {
    status = loom_runtime_retirement_track(acquisition->retirement, &buffers[i],
                                           acquisition->host_allocator);
  }
  for (iree_host_size_t i = 0; i < result->count; ++i) {
    if (iree_status_is_ok(status)) {
      *acquisition->targets[result->first + i] = buffers[i];
    } else {
      iree_hal_buffer_release(buffers[i]);
    }
  }
  return status;
}

iree_status_t loom_runtime_native_acquisition_advance(
    loom_runtime_native_acquisition_t** pending, bool cancel) {
  loom_runtime_native_acquisition_t* acquisition = *pending;
  acquisition->cancelled |= cancel;
  if (!acquisition->cancelled && !acquisition->submitted) {
    loom_runtime_native_acquisition_submit(acquisition);
  }
  iree_slim_mutex_lock(&acquisition->mutex);
  const bool complete = acquisition->pending == 0;
  iree_slim_mutex_unlock(&acquisition->mutex);
  if (!complete) {
    return iree_ok_status();
  }
  iree_status_t status = acquisition->status;
  for (iree_host_size_t i = 0; i < acquisition->allocations.count; ++i) {
    loom_runtime_allocation_request_t* allocation =
        &acquisition->allocations.values[i];
    const loom_runtime_native_result_t* result = &acquisition->results[i];
    if (!acquisition->submitted) {
      iree_hal_memory_credit_return(&allocation->credit);
    } else if (result->acquired) {
      if (acquisition->cancelled || !iree_status_is_ok(status)) {
        iree_hal_pool_release_reservations(
            allocation->source->pool, result->count,
            acquisition->reservations + result->first, NULL);
      } else {
        status = loom_runtime_native_acquisition_publish(acquisition, i);
      }
    }
  }
  *pending = NULL;
  iree_slim_mutex_deinitialize(&acquisition->mutex);
  iree_allocator_free(acquisition->host_allocator, acquisition);
  return status;
}
