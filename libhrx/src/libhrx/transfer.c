// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include "transfer.h"

#include "hrx_internal.h"
#include "queue.h"
#include "stream_lane.h"
#include "timeline_semaphore.h"

iree_status_t hrx_queue_transfer_native_and_wait(
    hrx_queue_t queue, iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations,
    iree_async_wait_flags_t wait_flags) {
  IREE_ASSERT_ARGUMENT(queue);
  IREE_ASSERT_ARGUMENT(operation_count == 0 || operations);

  iree_hal_queue_t* hal_queue = queue->hal_queue;
  const iree_hal_queue_family_t* family = iree_hal_queue_family(hal_queue);
  const iree_hal_queue_family_ordinal_t family_ordinal =
      iree_hal_queue_family_ordinal(family);
  iree_hal_semaphore_t* semaphore = NULL;
  iree_status_t status = iree_hal_semaphore_create(
      iree_hal_queue_family_device(family),
      iree_hal_make_queue_family_affinity(family_ordinal),
      /*initial_value=*/0, IREE_HAL_SEMAPHORE_FLAG_NONE, &semaphore);
  uint64_t signal_value = 1;
  const iree_hal_semaphore_list_t signal_semaphores = {
      .count = 1,
      .semaphores = &semaphore,
      .payload_values = &signal_value,
  };
  if (iree_status_is_ok(status)) {
    status = iree_hal_queue_transfer(hal_queue, iree_hal_semaphore_list_empty(),
                                     signal_semaphores, operation_count,
                                     operations, /*barriers=*/NULL);
  }
  if (iree_status_is_ok(status)) {
    // Accepted transfer descriptors may borrow host ranges. Publish the exact
    // queue, then retain those ranges through terminal completion even when
    // publication reports an error after acceptance.
    status = iree_hal_queue_flush(hal_queue);
    iree_status_t wait_status = iree_hal_semaphore_wait(
        semaphore, signal_value, iree_infinite_timeout(), wait_flags);
    status = iree_status_join(status, wait_status);
  }
  iree_hal_semaphore_release(semaphore);
  return status;
}

iree_status_t hrx_stream_transfer_native(
    hrx_stream_t stream, hrx_queue_t alternate_queue,
    iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations,
    hrx_semaphore_t completion_semaphore, hrx_wait_flags_t failure_wait_flags,
    bool* out_accepted) {
  IREE_ASSERT_ARGUMENT(stream);
  IREE_ASSERT_ARGUMENT(operation_count == 0 || operations);
  IREE_ASSERT_ARGUMENT(out_accepted);
  *out_accepted = false;

  if (!iree_any_bit_set(stream->command_categories,
                        IREE_HAL_COMMAND_CATEGORY_TRANSFER)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "stream queue does not support transfers");
  }
  if (alternate_queue) {
    IREE_RETURN_IF_ERROR(
        hrx_queue_validate_stream_compatible(stream, alternate_queue));
  }
  IREE_RETURN_IF_ERROR(hrx_status_to_iree(hrx_stream_flush(stream)));
  hrx_stream_submission_t submission;
  IREE_RETURN_IF_ERROR(
      alternate_queue ? hrx_stream_submission_prepare_on_queue(
                            stream, alternate_queue->hal_queue, &submission)
                      : hrx_stream_submission_prepare(stream, &submission));

  iree_hal_semaphore_t* signal_semaphores[2] = {
      submission.timeline,
      completion_semaphore ? completion_semaphore->hal_semaphore : NULL};
  uint64_t signal_values[2] = {submission.signal_value, 1};
  const iree_hal_semaphore_list_t signals = {
      .count = completion_semaphore ? 2 : 1,
      .semaphores = signal_semaphores,
      .payload_values = signal_values,
  };
  const iree_hal_barrier_list_t before = {
      .count = 1, .values = &hrx_stream_acquire_from_system};
  const iree_hal_barrier_list_t after = {
      .count = 1, .values = &hrx_stream_release_to_system};
  const iree_hal_queue_barriers_t barriers = {.before = &before,
                                              .after = &after};
  iree_status_t status = iree_hal_queue_transfer(
      submission.queue, hrx_stream_submission_waits(&submission), signals,
      operation_count, operations, &barriers);
  if (!iree_status_is_ok(status)) {
    hrx_stream_submission_reject(stream, &submission);
    return status;
  }

  if (submission.lane) {
    hrx_stream_submission_publish_keep_lane_locked(stream, &submission);
  } else {
    hrx_stream_submission_publish(stream, &submission);
  }
  *out_accepted = true;
  status = iree_hal_queue_flush(submission.queue);
  if (submission.lane) {
    hrx_stream_lane_unlock(submission.lane);
  }
  if (!iree_status_is_ok(status)) {
    // The queue owns the accepted descriptors, including borrowed host ranges,
    // even though publication failed. Keep those ranges live until the exact
    // canonical point retires, then make the ambiguous submission terminal so
    // no later operation can enter behind it.
    iree_status_t wait_status = iree_hal_semaphore_wait(
        submission.timeline, submission.signal_value, iree_infinite_timeout(),
        (iree_async_wait_flags_t)failure_wait_flags);
    hrx_stream_observe_wait_result(stream, wait_status);
    hrx_stream_fail(stream, status);
    status = iree_status_join(status, wait_status);
  }
  return status;
}

hrx_status_t hrx_stream_transfer_operation(
    hrx_stream_t stream, const iree_hal_transfer_operation_t* operation) {
  if (!iree_any_bit_set(stream->command_categories,
                        IREE_HAL_COMMAND_CATEGORY_TRANSFER)) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "stream queue does not support transfers");
  }
  bool accepted = false;
  return hrx_status_from_iree(hrx_stream_transfer_native(
      stream, /*alternate_queue=*/NULL, /*operation_count=*/1, operation,
      /*completion_semaphore=*/NULL, HRX_WAIT_FLAG_NONE, &accepted));
}

//===----------------------------------------------------------------------===//
// Synchronous data transfer
//===----------------------------------------------------------------------===//

hrx_status_t hrx_synchronous_h2d(hrx_queue_t queue, const void* host_src,
                                 hrx_buffer_t dst, size_t dst_offset,
                                 const hrx_transfer_region_t* region) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_synchronous_h2d");
  if (!queue || !host_src || !dst || !region) {
    HRX_RETURN_AND_END_ZONE(
        z0, hrx_make_status(HRX_STATUS_INVALID_ARGUMENT, "NULL argument"));
  }
  const iree_hal_transfer_region_t operation_region =
      hrx_transfer_region_to_hal(region);
  if (dst->group != queue->device->group) {
    HRX_RETURN_AND_END_ZONE(
        z0,
        hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                        "destination buffer belongs to another device group"));
  }
  if (!iree_hal_transfer_range_fits(
          dst_offset, region->row_length, region->row_count,
          region->slice_count, &operation_region.target_strides, dst->size)) {
    HRX_RETURN_AND_END_ZONE(z0,
                            hrx_make_status(HRX_STATUS_OUT_OF_RANGE,
                                            "transfer exceeds buffer size"));
  }

  iree_status_t status =
      hrx_queue_validate_roles(queue, IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER);
  if (!iree_status_is_ok(status)) {
    HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(status));
  }

  HRX_TRACE_ZONE_APPEND_BYTES(
      z0, iree_hal_transfer_region_length(&operation_region));
  const iree_hal_transfer_operation_t operation = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
      .upload =
          {
              .source = host_src,
              .target_buffer = dst->hal_buffer,
              .target_offset = (iree_device_size_t)dst_offset,
              .region = &operation_region,
          },
  };
  HRX_RETURN_AND_END_ZONE(
      z0, hrx_status_from_iree(hrx_queue_transfer_native_and_wait(
              queue, 1, &operation, IREE_ASYNC_WAIT_FLAG_NONE)));
}

hrx_status_t hrx_synchronous_h2d_linear(hrx_queue_t queue, const void* host_src,
                                        hrx_buffer_t dst, size_t dst_offset,
                                        size_t size) {
  const hrx_transfer_region_t region = {
      .row_length = size, .row_count = 1, .slice_count = 1};
  return hrx_synchronous_h2d(queue, host_src, dst, dst_offset, &region);
}

hrx_status_t hrx_synchronous_d2h(hrx_queue_t queue, hrx_buffer_t src,
                                 size_t src_offset, void* host_dst,
                                 const hrx_transfer_region_t* region) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_synchronous_d2h");
  if (!queue || !src || !host_dst || !region) {
    HRX_RETURN_AND_END_ZONE(
        z0, hrx_make_status(HRX_STATUS_INVALID_ARGUMENT, "NULL argument"));
  }
  const iree_hal_transfer_region_t operation_region =
      hrx_transfer_region_to_hal(region);
  if (src->group != queue->device->group) {
    HRX_RETURN_AND_END_ZONE(
        z0, hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                            "source buffer belongs to another device group"));
  }
  if (!iree_hal_transfer_range_fits(
          src_offset, region->row_length, region->row_count,
          region->slice_count, &operation_region.source_strides, src->size)) {
    HRX_RETURN_AND_END_ZONE(z0,
                            hrx_make_status(HRX_STATUS_OUT_OF_RANGE,
                                            "transfer exceeds buffer size"));
  }

  iree_status_t status =
      hrx_queue_validate_roles(queue, IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER);
  if (!iree_status_is_ok(status)) {
    HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(status));
  }

  HRX_TRACE_ZONE_APPEND_BYTES(
      z0, iree_hal_transfer_region_length(&operation_region));
  const iree_hal_transfer_operation_t operation = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
      .download =
          {
              .source_buffer = src->hal_buffer,
              .source_offset = (iree_device_size_t)src_offset,
              .target = host_dst,
              .region = &operation_region,
          },
  };
  HRX_RETURN_AND_END_ZONE(
      z0, hrx_status_from_iree(hrx_queue_transfer_native_and_wait(
              queue, 1, &operation, IREE_ASYNC_WAIT_FLAG_NONE)));
}

hrx_status_t hrx_synchronous_d2h_linear(hrx_queue_t queue, hrx_buffer_t src,
                                        size_t src_offset, void* host_dst,
                                        size_t size) {
  const hrx_transfer_region_t region = {
      .row_length = size, .row_count = 1, .slice_count = 1};
  return hrx_synchronous_d2h(queue, src, src_offset, host_dst, &region);
}

//===----------------------------------------------------------------------===//
// Async stream transfers
//===----------------------------------------------------------------------===//

hrx_status_t hrx_stream_copy_h2d(hrx_stream_t stream, const void* host_src,
                                 hrx_buffer_t dst, size_t dst_offset,
                                 const hrx_transfer_region_t* region) {
  if (!stream || !host_src || !dst || !region) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT, "NULL argument");
  }
  const iree_hal_transfer_region_t operation_region =
      hrx_transfer_region_to_hal(region);
  if (dst->group != stream->queue->device->group) {
    return hrx_make_status(
        HRX_STATUS_INVALID_ARGUMENT,
        "destination buffer belongs to another device group");
  }
  if (!iree_hal_transfer_range_fits(
          dst_offset, region->row_length, region->row_count,
          region->slice_count, &operation_region.target_strides, dst->size)) {
    return hrx_make_status(HRX_STATUS_OUT_OF_RANGE,
                           "transfer exceeds buffer size");
  }

  const iree_hal_transfer_operation_t operation = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
      .upload =
          {
              .source = host_src,
              .target_buffer = dst->hal_buffer,
              .target_offset = (iree_device_size_t)dst_offset,
              .region = &operation_region,
          },
  };
  return hrx_stream_transfer_operation(stream, &operation);
}

hrx_status_t hrx_stream_copy_h2d_linear(hrx_stream_t stream,
                                        const void* host_src, hrx_buffer_t dst,
                                        size_t dst_offset, size_t size) {
  const hrx_transfer_region_t region = {
      .row_length = size, .row_count = 1, .slice_count = 1};
  return hrx_stream_copy_h2d(stream, host_src, dst, dst_offset, &region);
}

hrx_status_t hrx_stream_copy_d2h(hrx_stream_t stream, hrx_buffer_t src,
                                 size_t src_offset, void* host_dst,
                                 const hrx_transfer_region_t* region) {
  if (!stream || !src || !host_dst || !region) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT, "NULL argument");
  }
  const iree_hal_transfer_region_t operation_region =
      hrx_transfer_region_to_hal(region);
  if (src->group != stream->queue->device->group) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "source buffer belongs to another device group");
  }
  if (!iree_hal_transfer_range_fits(
          src_offset, region->row_length, region->row_count,
          region->slice_count, &operation_region.source_strides, src->size)) {
    return hrx_make_status(HRX_STATUS_OUT_OF_RANGE,
                           "transfer exceeds buffer size");
  }

  const iree_hal_transfer_operation_t operation = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
      .download =
          {
              .source_buffer = src->hal_buffer,
              .source_offset = (iree_device_size_t)src_offset,
              .target = host_dst,
              .region = &operation_region,
          },
  };
  return hrx_stream_transfer_operation(stream, &operation);
}

hrx_status_t hrx_stream_copy_d2h_linear(hrx_stream_t stream, hrx_buffer_t src,
                                        size_t src_offset, void* host_dst,
                                        size_t size) {
  const hrx_transfer_region_t region = {
      .row_length = size, .row_count = 1, .slice_count = 1};
  return hrx_stream_copy_d2h(stream, src, src_offset, host_dst, &region);
}
