// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/direct_transfer.h"

#include "common/context.h"
#include "common/device.h"
#include "common/hrx_bridge.h"
#include "common/stream.h"
#include "libhrx/src/libhrx/stream.h"
#include "queue.h"
#include "transfer.h"

// Internal producers have already validated the operations and byte ranges.
// Accumulate only up to the policy boundary, without overflowing large batches.
static bool iree_hal_streaming_direct_transfer_is_bulk(
    iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations) {
  iree_device_size_t remaining = IREE_HAL_STREAMING_SMALL_TRANSFER_MAX_LENGTH;
  for (iree_host_size_t i = 0; i < operation_count; ++i) {
    const iree_device_size_t length =
        iree_hal_transfer_operation_length(&operations[i]);
    if (length > remaining) {
      return true;
    }
    remaining -= length;
  }
  return false;
}

static iree_status_t iree_hal_streaming_direct_transfer_queue(
    iree_hal_streaming_context_t* context, hrx_queue_t* out_queue) {
  iree_slim_mutex_lock(&context->transfer_queue_mutex);
  iree_status_t status = iree_ok_status();
  if (!context->transfer_queue_lease.pool) {
    status = iree_hal_streaming_queue_pool_acquire(
        context->device_entry->queue_pool, /*requested_params=*/NULL,
        /*default_queue=*/NULL, &context->transfer_queue_lease);
  }
  *out_queue =
      iree_hal_streaming_queue_lease_queue(&context->transfer_queue_lease);
  iree_slim_mutex_unlock(&context->transfer_queue_mutex);
  return status;
}

// Synchronous context copies share staging with ordinary stream copies. Their
// caller has already established any ordering required with preceding work.
iree_status_t iree_hal_streaming_direct_transfer_context_and_wait(
    iree_hal_streaming_context_t* context, iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations) {
  hrx_queue_t queue = context->hrx_queue;
  if (iree_hal_streaming_direct_transfer_is_bulk(operation_count, operations)) {
    IREE_RETURN_IF_ERROR(
        iree_hal_streaming_direct_transfer_queue(context, &queue));
  }
  return hrx_queue_transfer_native_and_wait(
      queue, operation_count, operations,
      iree_hal_streaming_context_wait_flags(context));
}

// Construct a bulk queue outside the stream lock: queue construction can join
// completion callbacks. A leased primary already has its own placement. On a
// shared primary, HRX resolves the preference under stream serialization so
// an outstanding independent wait never returns to a shared FIFO.
static iree_status_t iree_hal_streaming_direct_transfer_select(
    iree_hal_streaming_stream_t* stream, iree_hal_streaming_context_t* context,
    iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations,
    hrx_stream_queue_selection_t* out_selection) {
  *out_selection = hrx_stream_queue_follow();
  hrx_queue_t primary_queue =
      iree_hal_streaming_queue_lease_queue(&stream->queue_lease);
  if (primary_queue == context->hrx_queue &&
      iree_hal_streaming_direct_transfer_is_bulk(operation_count, operations) &&
      !hrx_stream_has_lane(stream->hrx_stream)) {
    hrx_queue_t alternate_queue = NULL;
    IREE_RETURN_IF_ERROR(
        iree_hal_streaming_direct_transfer_queue(context, &alternate_queue));
    *out_selection = hrx_stream_queue_prefer(alternate_queue);
  }
  return iree_ok_status();
}

// Accepts the native batch before exposing its stream dependency to another
// caller. HRX drains borrowed ranges on a post-accept publication failure.
static iree_status_t iree_hal_streaming_direct_transfer_submit(
    iree_hal_streaming_stream_t* stream, iree_hal_streaming_context_t* context,
    iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations) {
  hrx_stream_queue_selection_t selection;
  IREE_RETURN_IF_ERROR(iree_hal_streaming_direct_transfer_select(
      stream, context, operation_count, operations, &selection));
  iree_slim_mutex_lock(&stream->mutex);
  bool accepted = false;
  iree_status_t status =
      stream->context == context
          ? hrx_stream_transfer_native(
                stream->hrx_stream, selection, operation_count, operations,
                /*completion_semaphore=*/NULL,
                (hrx_wait_flags_t)iree_hal_streaming_context_wait_flags(
                    context),
                &accepted)
          : iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                             "stream execution context has been destroyed");
  iree_slim_mutex_unlock(&stream->mutex);
  return status;
}

iree_status_t iree_hal_streaming_direct_transfer_enqueue(
    iree_hal_streaming_stream_t* stream, iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations) {
  iree_hal_streaming_context_t* context = NULL;
  if (!iree_hal_streaming_stream_retain_context(stream, &context)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "stream execution context has been destroyed");
  }
  iree_status_t status = iree_hal_streaming_direct_transfer_submit(
      stream, context, operation_count, operations);
  iree_hal_streaming_context_release(context);
  return status;
}

iree_status_t iree_hal_streaming_direct_transfer_h2d(
    iree_hal_streaming_context_t* context, const void* source,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    iree_device_size_t length) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT_ARGUMENT(source || length == 0);
  IREE_ASSERT_ARGUMENT(target_buffer);
  if (IREE_UNLIKELY(length > IREE_HOST_SIZE_MAX)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "direct H2D transfer exceeds host address range");
  }
  IREE_RETURN_IF_ERROR(
      iree_hal_buffer_validate_range(target_buffer, target_offset, length));

  const iree_hal_transfer_region_t operation_region = {
      .row_length = length,
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_transfer_operation_t operation = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
      .upload =
          {
              .source = source,
              .target_buffer = target_buffer,
              .target_offset = target_offset,
              .region = &operation_region,
          },
  };
  return iree_hal_streaming_direct_transfer_context_and_wait(
      context, /*operation_count=*/1, &operation);
}

iree_status_t iree_hal_streaming_direct_transfer_d2h(
    iree_hal_streaming_context_t* context, iree_hal_buffer_t* source_buffer,
    iree_device_size_t source_offset, void* target, iree_device_size_t length) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT_ARGUMENT(source_buffer);
  IREE_ASSERT_ARGUMENT(target || length == 0);
  if (IREE_UNLIKELY(length > IREE_HOST_SIZE_MAX)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "direct D2H transfer exceeds host address range");
  }
  IREE_RETURN_IF_ERROR(
      iree_hal_buffer_validate_range(source_buffer, source_offset, length));

  const iree_hal_transfer_region_t operation_region = {
      .row_length = length,
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_transfer_operation_t operation = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
      .download =
          {
              .source_buffer = source_buffer,
              .source_offset = source_offset,
              .target = target,
              .region = &operation_region,
          },
  };
  return iree_hal_streaming_direct_transfer_context_and_wait(
      context, /*operation_count=*/1, &operation);
}

iree_status_t iree_hal_streaming_direct_transfer_and_wait(
    iree_hal_streaming_stream_t* stream, iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations) {
  iree_hal_streaming_context_t* context = NULL;
  if (!iree_hal_streaming_stream_retain_context(stream, &context)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "stream execution context has been destroyed");
  }
  hrx_stream_queue_selection_t selection;
  iree_status_t status = iree_hal_streaming_direct_transfer_select(
      stream, context, operation_count, operations, &selection);
  hrx_semaphore_t completion_semaphore = NULL;
  if (iree_status_is_ok(status)) {
    status = HRX_CALL(hrx_semaphore_create(context->device_entry->hrx_device,
                                           /*initial_value=*/0,
                                           &completion_semaphore));
  }
  bool accepted = false;
  if (iree_status_is_ok(status)) {
    iree_slim_mutex_lock(&stream->mutex);
    status =
        stream->context == context
            ? hrx_stream_transfer_native(
                  stream->hrx_stream, selection, operation_count, operations,
                  completion_semaphore,
                  (hrx_wait_flags_t)iree_hal_streaming_context_wait_flags(
                      context),
                  &accepted)
            : iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                               "stream execution context has been destroyed");
    iree_slim_mutex_unlock(&stream->mutex);
  }
  if (accepted) {
    status = iree_status_join(
        status,
        HRX_CALL(hrx_semaphore_wait(
            completion_semaphore, 1, UINT64_MAX,
            (hrx_wait_flags_t)iree_hal_streaming_context_wait_flags(context))));
  }
  hrx_semaphore_release(completion_semaphore);
  iree_hal_streaming_context_release(context);
  return status;
}

typedef struct iree_hal_streaming_host_copy_t {
  // Cached, coherent source borrowed through the calling thread's copy.
  const void* source;
  // Application destination borrowed through the calling thread's copy.
  void* target;
  // Validated geometry borrowed through the calling thread's copy.
  const iree_hal_transfer_region_t* region;
} iree_hal_streaming_host_copy_t;

static iree_status_t iree_hal_streaming_host_copy_execute(void* user_data) {
  const iree_hal_streaming_host_copy_t* copy = user_data;
  iree_hal_transfer_copy_host(copy->source, copy->target, copy->region);
  return iree_ok_status();
}

iree_status_t iree_hal_streaming_direct_transfer_host_and_wait(
    iree_hal_streaming_stream_t* stream, const void* source, void* target,
    const iree_hal_transfer_region_t* region) {
  iree_hal_streaming_host_copy_t copy = {
      .source = source,
      .target = target,
      .region = region,
  };
  return iree_hal_streaming_execute_host_operation(
      stream, iree_hal_streaming_host_copy_execute, &copy);
}

typedef struct iree_hal_streaming_context_transfer_t {
  // Context owning the transfer queue, borrowed through this blocking call.
  iree_hal_streaming_context_t* context;
  // Number of descriptors in |operations|.
  iree_host_size_t operation_count;
  // Transfer descriptors and payloads borrowed through this blocking call.
  const iree_hal_transfer_operation_t* operations;
} iree_hal_streaming_context_transfer_t;

static iree_status_t iree_hal_streaming_context_transfer_execute(
    void* user_data) {
  iree_hal_streaming_context_transfer_t* transfer =
      (iree_hal_streaming_context_transfer_t*)user_data;
  return iree_hal_streaming_direct_transfer_context_and_wait(
      transfer->context, transfer->operation_count, transfer->operations);
}

iree_status_t iree_hal_streaming_direct_transfer_on_context_and_wait(
    iree_hal_streaming_context_t* context, iree_hal_streaming_stream_t* stream,
    iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations) {
  iree_hal_streaming_context_t* stream_context = NULL;
  if (!iree_hal_streaming_stream_retain_context(stream, &stream_context)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "stream execution context has been destroyed");
  }
  const bool same_device = context->device == stream_context->device;
  iree_hal_streaming_context_release(stream_context);
  if (same_device) {
    return iree_hal_streaming_direct_transfer_and_wait(stream, operation_count,
                                                       operations);
  }
  iree_hal_streaming_context_transfer_t transfer = {
      .context = context,
      .operation_count = operation_count,
      .operations = operations,
  };
  return iree_hal_streaming_execute_host_operation(
      stream, iree_hal_streaming_context_transfer_execute, &transfer);
}
