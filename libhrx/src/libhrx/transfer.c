// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include "transfer.h"

#include "barrier.h"
#include "hrx_internal.h"
#include "queue.h"
#include "timeline_semaphore.h"

// A HAL allocation may be larger than the logical HRX window. Check the
// latter before unwrapping the handle. Native validation normally runs at
// enqueue. Check family access early if rejection can preserve a recording.
static iree_status_t hrx_transfer_check_buffer(
    hrx_device_group_t group, const iree_hal_queue_family_t* pending_family,
    hrx_buffer_t buffer, size_t offset,
    const iree_hal_transfer_region_t* region, bool source) {
  if (!buffer || !buffer->hal_buffer || buffer->group != group) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "transfer requires a buffer from this device group");
  }
  if (!iree_hal_transfer_range_fits(
          offset, region->row_length, region->row_count, region->slice_count,
          source ? &region->source_strides : &region->target_strides,
          buffer->size)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "transfer exceeds the logical buffer range");
  }
  if (pending_family) {
    IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_family_usage(
        buffer->hal_buffer, pending_family,
        source ? IREE_HAL_BUFFER_USAGE_TRANSFER_SOURCE
               : IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET));
    IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_access(
        iree_hal_buffer_allowed_access(buffer->hal_buffer),
        source ? IREE_HAL_MEMORY_ACCESS_READ : IREE_HAL_MEMORY_ACCESS_WRITE));
    IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_memory_type(
        iree_hal_buffer_memory_type(buffer->hal_buffer),
        IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE));
  }
  return iree_ok_status();
}

static iree_status_t hrx_transfer_translate(
    hrx_device_group_t group, const iree_hal_queue_family_t* pending_family,
    const hrx_transfer_operation_t* operation,
    hrx_transfer_geometry_t* out_geometry,
    iree_hal_transfer_operation_t* out_operation) {
  const hrx_transfer_region_t* transfer = NULL;
  const hrx_fill_region_t* fill = NULL;
  switch (operation->type) {
    case HRX_TRANSFER_OPERATION_TYPE_FILL:
      fill = operation->fill.region;
      break;
    case HRX_TRANSFER_OPERATION_TYPE_UPDATE:
      transfer = operation->update.region;
      break;
    case HRX_TRANSFER_OPERATION_TYPE_COPY:
      transfer = operation->copy.region;
      break;
    case HRX_TRANSFER_OPERATION_TYPE_UPLOAD:
      transfer = operation->upload.region;
      break;
    case HRX_TRANSFER_OPERATION_TYPE_DOWNLOAD:
      transfer = operation->download.region;
      break;
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unknown transfer type %u",
                              (unsigned)operation->type);
  }
  if (!transfer && !fill) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "transfer region is NULL");
  }
  const uint64_t row_length = fill ? fill->row_length : transfer->row_length;
  const uint64_t row_count = fill ? fill->row_count : transfer->row_count;
  const uint64_t slice_count = fill ? fill->slice_count : transfer->slice_count;
  if (!row_length || !row_count || !slice_count) {
    // Preserve batch ordinals without inspecting any ignored payload fields.
    static const iree_hal_fill_region_t empty = {0};
    *out_operation = (iree_hal_transfer_operation_t){
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
        .fill = {.region = &empty},
    };
    return iree_ok_status();
  }
  uint64_t length = 0;
  if (pending_family &&
      (!iree_checked_mul_u64(row_length, row_count, &length) ||
       !iree_checked_mul_u64(length, slice_count, &length) ||
       (operation->type == HRX_TRANSFER_OPERATION_TYPE_UPDATE &&
        length > SIZE_MAX))) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "useful transfer length overflows");
  }

  if (fill) {
    out_geometry->fill = hrx_fill_region_to_hal(fill);
    *out_operation = (iree_hal_transfer_operation_t){
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
        .fill =
            {
                .target_offset = operation->fill.target_offset,
                .region = &out_geometry->fill,
                .pattern = operation->fill.pattern,
                .pattern_length = operation->fill.pattern_size,
            },
    };
    const iree_hal_transfer_region_t region =
        iree_hal_transfer_operation_region(out_operation);
    IREE_RETURN_IF_ERROR(hrx_transfer_check_buffer(
        group, pending_family, operation->fill.target_buffer,
        operation->fill.target_offset, &region, /*source=*/false));
    out_operation->fill.target_buffer =
        operation->fill.target_buffer->hal_buffer;
    if (pending_family) {
      const size_t size = operation->fill.pattern_size;
      if (!operation->fill.pattern || (size != 1 && size != 2 && size != 4) ||
          operation->fill.target_offset % size || fill->row_length % size ||
          (fill->row_count > 1 && fill->target_strides.row_stride % size) ||
          (fill->slice_count > 1 && fill->target_strides.slice_stride % size)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "fill requires an aligned 1/2/4-byte pattern");
      }
    }
    return iree_ok_status();
  }

  out_geometry->transfer = hrx_transfer_region_to_hal(transfer);
  const iree_hal_transfer_region_t* region = &out_geometry->transfer;
  if (operation->type == HRX_TRANSFER_OPERATION_TYPE_COPY) {
    IREE_RETURN_IF_ERROR(hrx_transfer_check_buffer(
        group, pending_family, operation->copy.source_buffer,
        operation->copy.source_offset, region, /*source=*/true));
    IREE_RETURN_IF_ERROR(hrx_transfer_check_buffer(
        group, pending_family, operation->copy.target_buffer,
        operation->copy.target_offset, region, /*source=*/false));
    *out_operation = (iree_hal_transfer_operation_t){
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_COPY,
        .copy =
            {
                .source_buffer = operation->copy.source_buffer->hal_buffer,
                .source_offset = operation->copy.source_offset,
                .target_buffer = operation->copy.target_buffer->hal_buffer,
                .target_offset = operation->copy.target_offset,
                .region = region,
            },
    };
    if (pending_family &&
        iree_hal_transfer_range_is_linear(region->row_length, region->row_count,
                                          region->slice_count,
                                          &region->source_strides) &&
        iree_hal_transfer_range_is_linear(region->row_length, region->row_count,
                                          region->slice_count,
                                          &region->target_strides)) {
      if (iree_hal_buffer_test_overlap(out_operation->copy.source_buffer,
                                       operation->copy.source_offset, length,
                                       out_operation->copy.target_buffer,
                                       operation->copy.target_offset, length) !=
          IREE_HAL_BUFFER_OVERLAP_DISJOINT) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "linear copy ranges overlap");
      }
    }
  } else if (operation->type == HRX_TRANSFER_OPERATION_TYPE_DOWNLOAD) {
    if (!operation->download.target) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "download target is NULL");
    }
    IREE_RETURN_IF_ERROR(hrx_transfer_check_buffer(
        group, pending_family, operation->download.source_buffer,
        operation->download.source_offset, region, /*source=*/true));
    if (!iree_hal_transfer_range_fits(0, region->row_length, region->row_count,
                                      region->slice_count,
                                      &region->target_strides, SIZE_MAX)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "download exceeds host addressable range");
    }
    *out_operation = (iree_hal_transfer_operation_t){
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download =
            {
                .source_buffer = operation->download.source_buffer->hal_buffer,
                .source_offset = operation->download.source_offset,
                .target = operation->download.target,
                .region = region,
            },
    };
  } else {
    const bool update = operation->type == HRX_TRANSFER_OPERATION_TYPE_UPDATE;
    const void* source =
        update ? operation->update.source : operation->upload.source;
    const size_t source_size =
        update ? operation->update.source_size : SIZE_MAX;
    const hrx_buffer_t target = update ? operation->update.target_buffer
                                       : operation->upload.target_buffer;
    const size_t target_offset = update ? operation->update.target_offset
                                        : operation->upload.target_offset;
    if (!source) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "host transfer source is NULL");
    }
    if (!iree_hal_transfer_range_fits(0, region->row_length, region->row_count,
                                      region->slice_count,
                                      &region->source_strides, source_size)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "transfer exceeds host source range");
    }
    IREE_RETURN_IF_ERROR(hrx_transfer_check_buffer(group, pending_family,
                                                   target, target_offset,
                                                   region, /*source=*/false));
    if (update) {
      *out_operation = (iree_hal_transfer_operation_t){
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE,
          .update =
              {
                  .source_buffer = source,
                  .target_buffer = target->hal_buffer,
                  .target_offset = target_offset,
                  .region = region,
              },
      };
    } else {
      *out_operation = (iree_hal_transfer_operation_t){
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
          .upload =
              {
                  .source = source,
                  .target_buffer = target->hal_buffer,
                  .target_offset = target_offset,
                  .region = region,
              },
      };
    }
  }
  return iree_ok_status();
}

iree_status_t hrx_transfer_storage_initialize(
    hrx_queue_t queue, bool has_pending_work, size_t operation_count,
    const hrx_transfer_operation_t* operations,
    hrx_transfer_storage_t* out_storage) {
  out_storage->operations = out_storage->inline_operations;
  hrx_transfer_geometry_t* regions = out_storage->inline_regions;
  if (operation_count && !operations) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "transfer operation storage is NULL");
  }
  if (operation_count > IREE_ARRAYSIZE(out_storage->inline_operations)) {
    iree_host_size_t size = 0, operations_offset = 0, regions_offset = 0;
    IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
        0, &size,
        IREE_STRUCT_FIELD(operation_count, iree_hal_transfer_operation_t,
                          &operations_offset),
        IREE_STRUCT_FIELD(operation_count, hrx_transfer_geometry_t,
                          &regions_offset)));
    void* allocation = NULL;
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
        iree_allocator_system(), size, &allocation));
    out_storage->operations = (iree_hal_transfer_operation_t*)allocation;
    regions = (hrx_transfer_geometry_t*)((uint8_t*)allocation + regions_offset);
  }
  const iree_hal_queue_family_t* pending_family =
      has_pending_work ? iree_hal_queue_family(queue->hal_queue) : NULL;
  iree_status_t status = iree_ok_status();
  for (size_t i = 0; i < operation_count && iree_status_is_ok(status); ++i) {
    status = hrx_transfer_translate(queue->device->group, pending_family,
                                    &operations[i], &regions[i],
                                    &out_storage->operations[i]);
    if (!iree_status_is_ok(status)) {
      status = iree_status_annotate_f(status, "transfer operation %zu", i);
    }
  }
  return status;
}

void hrx_transfer_storage_deinitialize(hrx_transfer_storage_t* storage) {
  if (storage->operations != storage->inline_operations) {
    iree_allocator_free(iree_allocator_system(), storage->operations);
  }
}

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

// Only a publication error needs to distinguish borrows. Buffer-only
// submissions leave retirement to the queue without blocking the caller.
bool hrx_transfer_borrows_host_memory(
    iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations) {
  for (iree_host_size_t i = 0; i < operation_count; ++i) {
    if ((operations[i].type == IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD ||
         operations[i].type == IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD) &&
        iree_hal_transfer_operation_length(&operations[i])) {
      return true;
    }
  }
  return false;
}

static iree_status_t hrx_stream_issue_transfer(
    hrx_stream_t stream, hrx_queue_t queue_override,
    iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations,
    const iree_hal_queue_barriers_t* barriers,
    hrx_semaphore_t completion_semaphore, bool* out_accepted) {
  // A different family can supply transfer capability independently of the
  // primary. Queue selection already checked that family's role.
  if (!iree_any_bit_set(stream->command_categories,
                        IREE_HAL_COMMAND_CATEGORY_TRANSFER) &&
      (!queue_override || iree_hal_queue_family(queue_override->hal_queue) ==
                              iree_hal_queue_family(stream->hal_queue))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "stream queue does not support transfers");
  }
  hrx_stream_submission_t submission;
  IREE_RETURN_IF_ERROR(hrx_stream_submission_prepare_immediate(
      stream, queue_override, &submission));

  iree_hal_semaphore_list_t signals =
      hrx_stream_submission_signals(&submission);
  iree_hal_semaphore_t* signal_semaphores[2];
  uint64_t signal_values[2];
  if (completion_semaphore) {
    signal_semaphores[0] = submission.timeline;
    signal_semaphores[1] = completion_semaphore->hal_semaphore;
    signal_values[0] = submission.signal_value;
    signal_values[1] = 1;
    signals = (iree_hal_semaphore_list_t){
        .count = 2,
        .semaphores = signal_semaphores,
        .payload_values = signal_values,
    };
  }
  iree_status_t status = iree_hal_queue_transfer(
      submission.queue, hrx_stream_submission_waits(&submission), signals,
      operation_count, operations, barriers);
  if (!iree_status_is_ok(status)) {
    hrx_stream_submission_reject(stream, &submission);
    return status;
  }

  *out_accepted = true;
  return hrx_stream_submission_publish_and_flush(stream, &submission);
}

iree_status_t hrx_stream_transfer_native(
    hrx_stream_t stream, hrx_stream_queue_selection_t selection,
    iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations,
    hrx_semaphore_t completion_semaphore, bool* out_accepted) {
  *out_accepted = false;
  hrx_queue_t queue_override = NULL;
  IREE_RETURN_IF_ERROR(hrx_stream_resolve_queue_selection(
      stream, selection, HRX_QUEUE_ROLE_TRANSFER, &queue_override));
  return hrx_stream_issue_transfer(stream, queue_override, operation_count,
                                   operations, &hrx_hal_system_acquire_release,
                                   completion_semaphore, out_accepted);
}

hrx_status_t hrx_stream_submit_transfer(
    hrx_stream_t stream, hrx_stream_queue_selection_t selection,
    size_t operation_count, const hrx_transfer_operation_t* operations,
    const hrx_queue_barriers_t* barriers) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_stream_submit_transfer");
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, operation_count);
  if (!stream) {
    HRX_RETURN_AND_END_ZONE(
        z0, hrx_make_status(HRX_STATUS_INVALID_ARGUMENT, "stream is NULL"));
  }
  hrx_queue_t queue_override = NULL;
  iree_status_t status = hrx_stream_resolve_queue_selection(
      stream, selection, HRX_QUEUE_ROLE_TRANSFER, &queue_override);
  if (!iree_status_is_ok(status)) {
    HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(status));
  }
  hrx_transfer_storage_t transfers;
  status = hrx_transfer_storage_initialize(
      queue_override ? queue_override : stream->queue,
      stream->pending_cb || stream->pending_full_barrier, operation_count,
      operations, &transfers);
  hrx_barrier_storage_t storage;
  storage.allocation = NULL;
  if (iree_status_is_ok(status) && barriers) {
    status = hrx_barrier_storage_initialize(barriers, &storage);
  }
  if (iree_status_is_ok(status)) {
    if (operation_count == 1) {
      HRX_TRACE_ZONE_APPEND_BYTES(
          z0, iree_hal_transfer_operation_length(transfers.operations));
    }
    bool accepted = false;
    status = hrx_stream_issue_transfer(
        stream, queue_override, operation_count, transfers.operations,
        barriers ? &storage.barriers : NULL, /*completion_semaphore=*/NULL,
        &accepted);
    if (!iree_status_is_ok(status) && accepted &&
        hrx_transfer_borrows_host_memory(operation_count,
                                         transfers.operations)) {
      // Publication made the stream terminal with this accepted point.
      iree_status_t wait_status = iree_hal_semaphore_wait(
          stream->semaphore->hal_semaphore, stream->timepoint,
          iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE);
      hrx_stream_observe_wait_result(stream, wait_status);
      status = iree_status_join(status, wait_status);
    }
  }
  hrx_barrier_storage_deinitialize(&storage);
  hrx_transfer_storage_deinitialize(&transfers);
  HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(status));
}

//===----------------------------------------------------------------------===//
// Synchronous data transfer
//===----------------------------------------------------------------------===//

static hrx_transfer_operation_t hrx_upload_operation(
    const void* source, hrx_buffer_t target, size_t target_offset,
    const hrx_transfer_region_t* region) {
  return (hrx_transfer_operation_t){
      .type = HRX_TRANSFER_OPERATION_TYPE_UPLOAD,
      .upload =
          {
              .source = source,
              .target_buffer = target,
              .target_offset = target_offset,
              .region = region,
          },
  };
}

static hrx_transfer_operation_t hrx_download_operation(
    hrx_buffer_t source, size_t source_offset, void* target,
    const hrx_transfer_region_t* region) {
  return (hrx_transfer_operation_t){
      .type = HRX_TRANSFER_OPERATION_TYPE_DOWNLOAD,
      .download =
          {
              .source_buffer = source,
              .source_offset = source_offset,
              .target = target,
              .region = region,
          },
  };
}

static iree_status_t hrx_transfer_and_wait(
    hrx_queue_t queue, const hrx_transfer_operation_t* operation) {
  if (!queue) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "queue is NULL");
  }
  IREE_RETURN_IF_ERROR(
      hrx_queue_validate_roles(queue, HRX_QUEUE_ROLE_TRANSFER));
  hrx_transfer_geometry_t geometry;
  iree_hal_transfer_operation_t native;
  IREE_RETURN_IF_ERROR(hrx_transfer_translate(queue->device->group,
                                              /*pending_family=*/NULL,
                                              operation, &geometry, &native));
  return hrx_queue_transfer_native_and_wait(queue, 1, &native,
                                            IREE_ASYNC_WAIT_FLAG_NONE);
}

hrx_status_t hrx_synchronous_h2d(hrx_queue_t queue, const void* host_src,
                                 hrx_buffer_t dst, size_t dst_offset,
                                 const hrx_transfer_region_t* region) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_synchronous_h2d");
  HRX_TRACE_ZONE_APPEND_BYTES(
      z0, region ? region->row_length * region->row_count * region->slice_count
                 : 0);
  const hrx_transfer_operation_t operation =
      hrx_upload_operation(host_src, dst, dst_offset, region);
  HRX_RETURN_AND_END_ZONE(
      z0, hrx_status_from_iree(hrx_transfer_and_wait(queue, &operation)));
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
  HRX_TRACE_ZONE_APPEND_BYTES(
      z0, region ? region->row_length * region->row_count * region->slice_count
                 : 0);
  const hrx_transfer_operation_t operation =
      hrx_download_operation(src, src_offset, host_dst, region);
  HRX_RETURN_AND_END_ZONE(
      z0, hrx_status_from_iree(hrx_transfer_and_wait(queue, &operation)));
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
  const hrx_transfer_operation_t operation =
      hrx_upload_operation(host_src, dst, dst_offset, region);
  return hrx_stream_submit_transfer(
      stream, hrx_stream_queue_follow(), 1, &operation,
      hrx_queue_barriers_system_acquire_release());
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
  const hrx_transfer_operation_t operation =
      hrx_download_operation(src, src_offset, host_dst, region);
  return hrx_stream_submit_transfer(
      stream, hrx_stream_queue_follow(), 1, &operation,
      hrx_queue_barriers_system_acquire_release());
}

hrx_status_t hrx_stream_copy_d2h_linear(hrx_stream_t stream, hrx_buffer_t src,
                                        size_t src_offset, void* host_dst,
                                        size_t size) {
  const hrx_transfer_region_t region = {
      .row_length = size, .row_count = 1, .slice_count = 1};
  return hrx_stream_copy_d2h(stream, src, src_offset, host_dst, &region);
}
