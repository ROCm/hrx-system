// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0
//
// Direct queue operations. Each call is a complete submission: wait for
// semaphores, execute one operation, signal semaphores. No command buffer.

#include <stdlib.h>
#include <string.h>

#include "barrier.h"
#include "command_recording.h"
#include "device_group.h"
#include "executable.h"
#include "hrx_internal.h"
#include "mem_pool.h"
#include "stream.h"
#include "transfer.h"

// Number of semaphore wrappers converted without a transient allocation.
#define HRX_INLINE_QUEUE_SEMAPHORES 16

// Number of dispatch bindings translated without a transient allocation.
#define HRX_INLINE_DISPATCH_BINDINGS 16

typedef struct hrx_queue_dispatch_storage_t {
  // Validated queue-independent command and translated argument views.
  hrx_command_dispatch_extended_t command;

  // Common-case native binding references.
  iree_hal_buffer_ref_t inline_bindings[HRX_INLINE_DISPATCH_BINDINGS];

  // Overflow native binding references, or NULL when using inline storage.
  iree_hal_buffer_ref_t* heap_bindings;
} hrx_queue_dispatch_storage_t;

typedef struct hrx_hal_semaphore_list_storage_t {
  // Common-case storage used for short semaphore lists.
  iree_hal_semaphore_t* inline_semaphores[HRX_INLINE_QUEUE_SEMAPHORES];

  // Overflow storage allocated when |inline_semaphores| is too small.
  iree_hal_semaphore_t** heap_semaphores;

  // HAL list borrowing the selected storage and the HRX payload values.
  iree_hal_semaphore_list_t list;
} hrx_hal_semaphore_list_storage_t;

typedef struct hrx_hal_semaphore_lists_t {
  // Converted wait semaphore list.
  hrx_hal_semaphore_list_storage_t wait;

  // Converted signal semaphore list.
  hrx_hal_semaphore_list_storage_t signal;
} hrx_hal_semaphore_lists_t;

static void hrx_hal_semaphore_list_storage_deinitialize(
    hrx_hal_semaphore_list_storage_t* storage) {
  iree_allocator_free(iree_allocator_system(), storage->heap_semaphores);
  memset(storage, 0, sizeof(*storage));
}

// Validates and wraps an HRX semaphore list using caller-provided stack
// storage with heap overflow. The HRX list and storage must remain live until
// the HAL queue operation returns.
static iree_status_t hrx_hal_semaphore_list_from_hrx(
    const char* list_name, const hrx_semaphore_list_t* list,
    hrx_hal_semaphore_list_storage_t* out_storage) {
  memset(out_storage, 0, sizeof(*out_storage));
  if (!list || list->count == 0) {
    return iree_ok_status();
  }
  if (!list->semaphores || !list->values) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "%s semaphore list storage is NULL for %zu entries",
                            list_name, list->count);
  }
  for (size_t i = 0; i < list->count; ++i) {
    if (!list->semaphores[i] || !list->semaphores[i]->hal_semaphore) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "%s semaphore %zu is NULL", list_name, i);
    }
  }

  iree_hal_semaphore_t** hal_semaphores = out_storage->inline_semaphores;
  if (list->count > IREE_ARRAYSIZE(out_storage->inline_semaphores)) {
    iree_host_size_t allocation_size = 0;
    if (!iree_host_size_checked_mul(list->count, sizeof(*hal_semaphores),
                                    &allocation_size)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "%s semaphore list allocation overflows",
                              list_name);
    }
    iree_hal_semaphore_t** heap_semaphores = NULL;
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(
        iree_allocator_system(), allocation_size, (void**)&heap_semaphores));
    out_storage->heap_semaphores = heap_semaphores;
    hal_semaphores = heap_semaphores;
  }

  for (size_t i = 0; i < list->count; ++i) {
    hal_semaphores[i] = list->semaphores[i]->hal_semaphore;
  }
  out_storage->list.count = (iree_host_size_t)list->count;
  out_storage->list.semaphores = hal_semaphores;
  out_storage->list.payload_values = list->values;
  return iree_ok_status();
}

static void hrx_hal_semaphore_lists_deinitialize(
    hrx_hal_semaphore_lists_t* lists) {
  hrx_hal_semaphore_list_storage_deinitialize(&lists->signal);
  hrx_hal_semaphore_list_storage_deinitialize(&lists->wait);
}

static iree_status_t hrx_hal_semaphore_lists_initialize(
    const hrx_semaphore_list_t* wait_semaphores,
    const hrx_semaphore_list_t* signal_semaphores,
    hrx_hal_semaphore_lists_t* out_lists) {
  memset(out_lists, 0, sizeof(*out_lists));
  iree_status_t status = hrx_hal_semaphore_list_from_hrx(
      "wait", wait_semaphores, &out_lists->wait);
  if (iree_status_is_ok(status)) {
    status = hrx_hal_semaphore_list_from_hrx("signal", signal_semaphores,
                                             &out_lists->signal);
  }
  if (!iree_status_is_ok(status)) {
    hrx_hal_semaphore_lists_deinitialize(out_lists);
  }
  return status;
}

hrx_status_t hrx_queue_alloca(hrx_queue_t queue,
                              const hrx_semaphore_list_t* waits,
                              const hrx_semaphore_list_t* signals,
                              hrx_mem_pool_t pool, size_t request_count,
                              const hrx_pool_reservation_request_t* requests,
                              hrx_buffer_t* out_buffers) {
  if (!request_count || !out_buffers) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "invalid allocation outputs");
  }
  size_t scratch_size = 0;
  if (!iree_host_size_checked_mul(request_count,
                                  sizeof(iree_hal_pool_reservation_request_t) +
                                      sizeof(iree_hal_buffer_t*),
                                  &scratch_size)) {
    return hrx_make_status(HRX_STATUS_OUT_OF_RANGE,
                           "allocation batch is too large");
  }
  memset(out_buffers, 0, request_count * sizeof(*out_buffers));
  if (!queue || !pool || !requests || queue->device->group != pool->group) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "invalid allocation group, pool, or batch");
  }
  hrx_hal_semaphore_lists_t lists;
  iree_status_t status =
      hrx_hal_semaphore_lists_initialize(waits, signals, &lists);
  if (!iree_status_is_ok(status)) {
    return hrx_status_from_iree(status);
  }
  iree_hal_pool_reservation_request_t inline_requests[8];
  iree_hal_buffer_t* inline_buffers[8];
  iree_hal_pool_reservation_request_t* hal_requests = inline_requests;
  iree_hal_buffer_t** hal_buffers = inline_buffers;
  void* scratch = NULL;
  if (request_count > IREE_ARRAYSIZE(inline_requests)) {
    status =
        iree_allocator_malloc(iree_allocator_system(), scratch_size, &scratch);
    if (iree_status_is_ok(status)) {
      hal_requests = scratch;
      hal_buffers = (iree_hal_buffer_t**)(hal_requests + request_count);
    }
  }
  size_t prepared_count = 0;
  for (size_t i = 0; i < request_count && iree_status_is_ok(status); ++i) {
    if (!requests[i].allocation_size ||
        requests[i].allocation_size > SIZE_MAX) {
      status =
          iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                           "allocation size must fit a nonempty HRX buffer");
    } else {
      hal_requests[i] = (iree_hal_pool_reservation_request_t){
          requests[i].allocation_size, requests[i].min_alignment};
      // All fallible HRX ownership preparation happens before native
      // acceptance.
      status = hrx_buffer_create_from_hal(NULL, pool->group, pool->memory_type,
                                          (size_t)requests[i].allocation_size,
                                          NULL, &out_buffers[i]);
      if (iree_status_is_ok(status)) {
        ++prepared_count;
      }
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_queue_alloca(queue->hal_queue, lists.wait.list,
                                   lists.signal.list, pool->hal_pool,
                                   request_count, hal_requests, hal_buffers);
  }
  for (size_t i = 0; i < prepared_count; ++i) {
    if (iree_status_is_ok(status)) {
      out_buffers[i]->hal_buffer = hal_buffers[i];
    } else {
      hrx_buffer_release(out_buffers[i]);
      out_buffers[i] = NULL;
    }
  }
  iree_allocator_free(iree_allocator_system(), scratch);
  hrx_hal_semaphore_lists_deinitialize(&lists);
  return hrx_status_from_iree(status);
}

hrx_status_t hrx_queue_dealloca(hrx_queue_t queue,
                                const hrx_semaphore_list_t* waits,
                                const hrx_semaphore_list_t* signals,
                                size_t buffer_count,
                                const hrx_buffer_t* buffers) {
  if (!queue || !buffer_count || !buffers) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "invalid deallocation batch");
  }
  hrx_hal_semaphore_lists_t lists;
  iree_status_t status =
      hrx_hal_semaphore_lists_initialize(waits, signals, &lists);
  if (!iree_status_is_ok(status)) {
    return hrx_status_from_iree(status);
  }
  iree_hal_buffer_t* inline_buffers[8];
  iree_hal_buffer_t** hal_buffers = inline_buffers;
  if (buffer_count > IREE_ARRAYSIZE(inline_buffers)) {
    status =
        iree_allocator_malloc_array(iree_allocator_system(), buffer_count,
                                    sizeof(*hal_buffers), (void**)&hal_buffers);
  }
  for (size_t i = 0; i < buffer_count && iree_status_is_ok(status); ++i) {
    if (!buffers[i] || buffers[i]->group != queue->device->group ||
        !buffers[i]->hal_buffer) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "buffer %zu has no native buffer in the queue's group", i);
    } else {
      hal_buffers[i] = buffers[i]->hal_buffer;
    }
  }
  if (iree_status_is_ok(status)) {
    status =
        iree_hal_queue_dealloca(queue->hal_queue, lists.wait.list,
                                lists.signal.list, buffer_count, hal_buffers);
  }
  if (hal_buffers != inline_buffers) {
    iree_allocator_free(iree_allocator_system(), hal_buffers);
  }
  hrx_hal_semaphore_lists_deinitialize(&lists);
  return hrx_status_from_iree(status);
}

hrx_status_t hrx_queue_map(hrx_queue_t queue,
                           const hrx_semaphore_list_t* wait_semaphores,
                           const hrx_semaphore_list_t* signal_semaphores,
                           size_t mapping_count,
                           const hrx_memory_mapping_t* mappings,
                           hrx_queue_map_flags_t flags) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_queue_map");
  if (!queue || (mapping_count && !mappings)) {
    HRX_RETURN_AND_END_ZONE(
        z0, hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                            "mapping queue or descriptor array is NULL"));
  }
  iree_status_t status =
      hrx_queue_validate_roles(queue, IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER);
  if (!iree_status_is_ok(status)) {
    HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(status));
  }
  hrx_hal_semaphore_lists_t semaphore_lists;
  status = hrx_hal_semaphore_lists_initialize(
      wait_semaphores, signal_semaphores, &semaphore_lists);
  if (!iree_status_is_ok(status)) {
    HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(status));
  }
  // Small transactions translate on the stack; the native queue captures the
  // whole vector before returning. There is no per-installed-mapping state.
  iree_hal_memory_mapping_t inline_mappings[8];
  iree_hal_memory_mapping_t* hal_mappings = inline_mappings;
  if (mapping_count > IREE_ARRAYSIZE(inline_mappings)) {
    status = iree_allocator_malloc_array(iree_allocator_system(), mapping_count,
                                         sizeof(*hal_mappings),
                                         (void**)&hal_mappings);
  }
  for (size_t i = 0; i < mapping_count && iree_status_is_ok(status); ++i) {
    const hrx_memory_mapping_t* mapping = &mappings[i];
    if (!mapping->target || !mapping->target->hal_buffer) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "mapping target is NULL or has no HAL storage");
    } else if ((mapping->source && !mapping->source->hal_buffer) ||
               (mapping->previous_source &&
                !mapping->previous_source->hal_buffer)) {
      status =
          iree_make_status(IREE_STATUS_UNAVAILABLE,
                           "mapping source has no prepared native storage");
    } else {
      const void* domain = mapping->scope.domain;
      if (!domain && mapping->scope.id == IREE_HAL_MEMORY_SCOPE_ANY) {
        const iree_hal_memory_contract_t* contract =
            mapping->target->hal_buffer->memory.contract;
        domain = contract ? contract->domain : NULL;
      }
      hal_mappings[i] = (iree_hal_memory_mapping_t){
          .target = mapping->target->hal_buffer,
          .scope = {domain, mapping->scope.id},
          .target_range = {mapping->target_offset, mapping->byte_length},
          .source = mapping->source ? mapping->source->hal_buffer : NULL,
          .source_offset = mapping->source_offset,
          .access = mapping->access,
          .operation = (iree_hal_memory_mapping_operation_t)mapping->operation,
          .previous_source = mapping->previous_source
                                 ? mapping->previous_source->hal_buffer
                                 : NULL,
          .previous_source_offset = mapping->previous_source_offset,
      };
    }
  }
  if (iree_status_is_ok(status)) {
    status =
        iree_hal_queue_map(queue->hal_queue, semaphore_lists.wait.list,
                           semaphore_lists.signal.list, mapping_count,
                           hal_mappings, (iree_hal_queue_map_flags_t)flags);
  }
  if (hal_mappings != inline_mappings) {
    iree_allocator_free(iree_allocator_system(), hal_mappings);
  }
  hrx_hal_semaphore_lists_deinitialize(&semaphore_lists);
  HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(status));
}

typedef struct hrx_host_call_thunk_t {
  hrx_host_call_fn_t callback;
  void* user_data;
} hrx_host_call_thunk_t;

static iree_status_t hrx_queue_host_call_thunk(
    void* user_data, const uint64_t args[4],
    iree_hal_host_call_context_t* context) {
  (void)args;
  (void)context;
  hrx_host_call_thunk_t* thunk = (hrx_host_call_thunk_t*)user_data;
  hrx_status_t status = thunk->callback(thunk->user_data);
  free(thunk);
  return hrx_status_to_iree(status);
}

hrx_status_t hrx_queue_fill(hrx_queue_t queue,
                            const hrx_semaphore_list_t* wait_semaphores,
                            const hrx_semaphore_list_t* signal_semaphores,
                            hrx_buffer_t buffer, size_t offset,
                            const void* pattern, size_t pattern_size,
                            const hrx_fill_region_t* region,
                            const hrx_queue_barriers_t* barriers) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_queue_fill");
  if (!queue || !buffer || !pattern || !region) {
    HRX_RETURN_AND_END_ZONE(
        z0, hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                            "queue, buffer, pattern, or region is NULL"));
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

  iree_status_t status =
      hrx_queue_validate_roles(queue, IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER);
  if (!iree_status_is_ok(status)) {
    HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(status));
  }

  hrx_hal_semaphore_lists_t semaphore_lists;
  status = hrx_hal_semaphore_lists_initialize(
      wait_semaphores, signal_semaphores, &semaphore_lists);
  if (!iree_status_is_ok(status)) {
    HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(status));
  }

  hrx_barrier_storage_t storage;
  if (barriers) {
    status = hrx_barrier_storage_initialize(barriers, &storage);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_queue_fill(
        queue->hal_queue, semaphore_lists.wait.list,
        semaphore_lists.signal.list, buffer->hal_buffer,
        (iree_device_size_t)offset, pattern, (iree_host_size_t)pattern_size,
        &hal_region, barriers ? &storage.barriers : NULL,
        IREE_HAL_FILL_FLAG_NONE);
  }
  if (barriers) {
    hrx_barrier_storage_deinitialize(&storage);
  }
  hrx_hal_semaphore_lists_deinitialize(&semaphore_lists);
  HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(status));
}

hrx_status_t hrx_queue_fill_linear(
    hrx_queue_t queue, const hrx_semaphore_list_t* wait_semaphores,
    const hrx_semaphore_list_t* signal_semaphores, hrx_buffer_t buffer,
    size_t offset, size_t size, const void* pattern, size_t pattern_size,
    const hrx_queue_barriers_t* barriers) {
  const hrx_fill_region_t region = {
      .row_length = size, .row_count = 1, .slice_count = 1};
  return hrx_queue_fill(queue, wait_semaphores, signal_semaphores, buffer,
                        offset, pattern, pattern_size, &region, barriers);
}

hrx_status_t hrx_queue_copy(hrx_queue_t queue,
                            const hrx_semaphore_list_t* wait_semaphores,
                            const hrx_semaphore_list_t* signal_semaphores,
                            hrx_buffer_t src, size_t src_offset,
                            hrx_buffer_t dst, size_t dst_offset,
                            const hrx_transfer_region_t* region,
                            const hrx_queue_barriers_t* barriers) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_queue_copy");
  if (!queue || !src || !dst || !region) {
    HRX_RETURN_AND_END_ZONE(
        z0, hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                            "queue, src, dst, or region is NULL"));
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

  iree_status_t status =
      hrx_queue_validate_roles(queue, IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER);
  if (!iree_status_is_ok(status)) {
    HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(status));
  }

  hrx_hal_semaphore_lists_t semaphore_lists;
  status = hrx_hal_semaphore_lists_initialize(
      wait_semaphores, signal_semaphores, &semaphore_lists);
  if (!iree_status_is_ok(status)) {
    HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(status));
  }

  hrx_barrier_storage_t storage;
  if (barriers) {
    status = hrx_barrier_storage_initialize(barriers, &storage);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_queue_copy(
        queue->hal_queue, semaphore_lists.wait.list,
        semaphore_lists.signal.list, src->hal_buffer,
        (iree_device_size_t)src_offset, dst->hal_buffer,
        (iree_device_size_t)dst_offset, &hal_region,
        barriers ? &storage.barriers : NULL, IREE_HAL_COPY_FLAG_NONE);
  }
  if (barriers) {
    hrx_barrier_storage_deinitialize(&storage);
  }
  hrx_hal_semaphore_lists_deinitialize(&semaphore_lists);
  HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(status));
}

hrx_status_t hrx_queue_copy_linear(
    hrx_queue_t queue, const hrx_semaphore_list_t* wait_semaphores,
    const hrx_semaphore_list_t* signal_semaphores, hrx_buffer_t src,
    size_t src_offset, hrx_buffer_t dst, size_t dst_offset, size_t size,
    const hrx_queue_barriers_t* barriers) {
  const hrx_transfer_region_t region = {
      .row_length = size, .row_count = 1, .slice_count = 1};
  return hrx_queue_copy(queue, wait_semaphores, signal_semaphores, src,
                        src_offset, dst, dst_offset, &region, barriers);
}

hrx_status_t hrx_queue_barrier(hrx_queue_t queue,
                               const hrx_semaphore_list_t* wait_semaphores,
                               const hrx_semaphore_list_t* signal_semaphores,
                               const hrx_queue_barriers_t* barriers) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_queue_barrier");
  if (!queue) {
    HRX_RETURN_AND_END_ZONE(
        z0, hrx_make_status(HRX_STATUS_INVALID_ARGUMENT, "queue is NULL"));
  }

  hrx_hal_semaphore_lists_t semaphore_lists;
  iree_status_t status = hrx_hal_semaphore_lists_initialize(
      wait_semaphores, signal_semaphores, &semaphore_lists);
  if (!iree_status_is_ok(status)) {
    HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(status));
  }

  hrx_barrier_storage_t storage;
  if (barriers) {
    status = hrx_barrier_storage_initialize(barriers, &storage);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_queue_barrier(queue->hal_queue, semaphore_lists.wait.list,
                                    semaphore_lists.signal.list,
                                    barriers ? &storage.barriers : NULL,
                                    IREE_HAL_QUEUE_BARRIER_FLAG_NONE);
  }
  if (barriers) {
    hrx_barrier_storage_deinitialize(&storage);
  }
  hrx_hal_semaphore_lists_deinitialize(&semaphore_lists);
  HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(status));
}

static void hrx_queue_dispatch_storage_deinitialize(
    hrx_queue_dispatch_storage_t* storage) {
  iree_allocator_free(iree_allocator_system(), storage->heap_bindings);
}

// Resolves HRX-owned dispatch validation, translation, and allocation before a
// stream is allowed to publish preceding work. Backend-specific admission can
// still reject when the exact queue accepts the prepared operation.
static iree_status_t hrx_queue_dispatch_storage_initialize(
    hrx_queue_t queue, hrx_executable_t executable, uint32_t export_ordinal,
    const hrx_dispatch_config_t* config, const void* constants,
    size_t constants_size, const hrx_buffer_ref_t* bindings,
    size_t binding_count, uint32_t flags,
    hrx_queue_dispatch_storage_t* out_storage) {
  out_storage->heap_bindings = NULL;
  if (executable->device != queue->device) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "executable was loaded by another device");
  }
  if (export_ordinal >= executable->export_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "executable export ordinal is out of range");
  }

  IREE_RETURN_IF_ERROR(hrx_command_dispatch_initialize(
      executable, export_ordinal, config, flags, &out_storage->command));
  if (iree_hal_queue_family(queue->hal_queue) !=
      iree_hal_executable_queue_family(executable->hal_executable)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "executable belongs to a different queue family");
  }
  IREE_RETURN_IF_ERROR(hrx_queue_validate_roles(
      queue, IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH));
  IREE_RETURN_IF_ERROR(hrx_queue_validate_features(
      queue, hrx_command_dispatch_required_queue_features(
                 out_storage->command.dispatch.flags)));

  const hrx_executable_export_info_t* export_info =
      &executable->exports[export_ordinal];
  if (iree_any_bit_set(flags, HRX_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS)) {
    if (binding_count != 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "custom direct arguments do not accept buffer bindings");
    }
    if (iree_all_bits_set(
            export_info->parameter_layout_flags,
            HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE)) {
      size_t minimum_constants_size = 0;
      for (uint32_t i = 0; i < export_info->parameter_count; ++i) {
        const hrx_executable_parameter_t* parameter =
            &export_info->parameters[i];
        minimum_constants_size =
            iree_max(minimum_constants_size,
                     (size_t)parameter->native_offset + parameter->size);
      }
      if (constants_size < minimum_constants_size) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "custom direct argument storage is smaller than the explicit "
            "native layout");
      }
    }
  } else if (constants_size != export_info->constant_byte_length ||
             binding_count != export_info->binding_count) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "dense dispatch arguments do not match executable reflection");
  }

  iree_hal_buffer_ref_t* hal_bindings = out_storage->inline_bindings;
  if (binding_count > IREE_ARRAYSIZE(out_storage->inline_bindings)) {
    iree_host_size_t storage_size = 0;
    if (!iree_host_size_checked_mul(binding_count, sizeof(*hal_bindings),
                                    &storage_size)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "dispatch binding storage overflows");
    }
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
        iree_allocator_system(), storage_size,
        (void**)&out_storage->heap_bindings));
    hal_bindings = out_storage->heap_bindings;
  }
  for (size_t i = 0; i < binding_count; ++i) {
    const hrx_buffer_t buffer = bindings[i].buffer;
    if (!buffer || !buffer->hal_buffer) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "binding requires a concrete native buffer");
    }
    if (buffer->group != queue->device->group) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "binding buffer belongs to another device group");
    }
    if (bindings[i].offset > buffer->size ||
        bindings[i].length > buffer->size - bindings[i].offset) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "dispatch binding is out of range");
    }
    hal_bindings[i] = iree_hal_make_buffer_ref(
        buffer->hal_buffer, (iree_device_size_t)bindings[i].offset,
        (iree_device_size_t)bindings[i].length);
  }

  out_storage->command.dispatch.constants =
      iree_make_const_byte_span((const uint8_t*)constants, constants_size);
  out_storage->command.dispatch.bindings = (iree_hal_buffer_ref_list_t){
      .count = (iree_host_size_t)binding_count,
      .values = hal_bindings,
  };
  return iree_ok_status();
}

static iree_status_t hrx_queue_dispatch_storage_submit(
    iree_hal_queue_t* queue, iree_hal_semaphore_list_t wait_semaphores,
    iree_hal_semaphore_list_t signal_semaphores,
    const hrx_queue_dispatch_storage_t* storage,
    const iree_hal_queue_barriers_t* barriers) {
  const hrx_command_dispatch_t* command = &storage->command.dispatch;
  return hrx_executable_queue_dispatch(
      queue, wait_semaphores, signal_semaphores, command->executable,
      command->export_ordinal, hrx_command_dispatch_config(command),
      command->constants, command->bindings, barriers, command->flags);
}

static bool hrx_queue_execution_resources_equal(
    iree_hal_queue_execution_resource_list_t lhs,
    iree_hal_queue_execution_resource_list_t rhs) {
  return lhs.count == rhs.count &&
         (lhs.count == 0 || memcmp(lhs.ordinals, rhs.ordinals,
                                   lhs.count * sizeof(lhs.ordinals[0])) == 0);
}

static iree_status_t hrx_queue_validate_stream_alternate(hrx_stream_t stream,
                                                         hrx_queue_t queue) {
  iree_hal_queue_t* primary = stream->queue->hal_queue;
  iree_hal_queue_t* alternate = queue->hal_queue;
  if (queue->device != stream->queue->device ||
      iree_hal_queue_family(alternate) != iree_hal_queue_family(primary)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "alternate stream queue belongs to another device or family");
  }
  if (iree_hal_queue_priority(alternate) != iree_hal_queue_priority(primary) ||
      iree_hal_queue_placement(alternate) !=
          iree_hal_queue_placement(primary) ||
      !iree_all_bits_set(iree_hal_queue_features(alternate),
                         iree_hal_queue_features(primary)) ||
      !hrx_queue_execution_resources_equal(
          iree_hal_queue_execution_resources(alternate),
          iree_hal_queue_execution_resources(primary))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "alternate stream queue changes immutable execution parameters");
  }
  return iree_ok_status();
}

hrx_status_t hrx_queue_dispatch(
    hrx_queue_t queue, const hrx_semaphore_list_t* wait_semaphores,
    const hrx_semaphore_list_t* signal_semaphores, hrx_executable_t executable,
    uint32_t export_ordinal, const hrx_dispatch_config_t* config,
    const void* constants, size_t constants_size,
    const hrx_buffer_ref_t* bindings, size_t binding_count,
    const hrx_queue_barriers_t* barriers, uint32_t flags) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_queue_dispatch");
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, export_ordinal);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, binding_count);
  if (!queue || !executable || !config || (binding_count > 0 && !bindings) ||
      (constants_size > 0 && !constants)) {
    HRX_RETURN_AND_END_ZONE(
        z0,
        hrx_make_status(
            HRX_STATUS_INVALID_ARGUMENT,
            "queue, executable, config, constants, or bindings are invalid"));
  }

  hrx_queue_dispatch_storage_t dispatch_storage;
  iree_status_t status = hrx_queue_dispatch_storage_initialize(
      queue, executable, export_ordinal, config, constants, constants_size,
      bindings, binding_count, flags, &dispatch_storage);
  hrx_hal_semaphore_lists_t semaphore_lists;
  bool semaphore_lists_initialized = false;
  if (iree_status_is_ok(status)) {
    status = hrx_hal_semaphore_lists_initialize(
        wait_semaphores, signal_semaphores, &semaphore_lists);
    semaphore_lists_initialized = iree_status_is_ok(status);
  }
  hrx_barrier_storage_t barrier_storage;
  bool barrier_storage_attempted = false;
  if (iree_status_is_ok(status) && barriers) {
    barrier_storage_attempted = true;
    status = hrx_barrier_storage_initialize(barriers, &barrier_storage);
  }
  if (iree_status_is_ok(status)) {
    status = hrx_queue_dispatch_storage_submit(
        queue->hal_queue, semaphore_lists.wait.list,
        semaphore_lists.signal.list, &dispatch_storage,
        barriers ? &barrier_storage.barriers : NULL);
  }
  if (barrier_storage_attempted) {
    hrx_barrier_storage_deinitialize(&barrier_storage);
  }
  if (semaphore_lists_initialized) {
    hrx_hal_semaphore_lists_deinitialize(&semaphore_lists);
  }
  hrx_queue_dispatch_storage_deinitialize(&dispatch_storage);
  HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(status));
}

hrx_status_t hrx_stream_dispatch_on_queue(
    hrx_stream_t stream, hrx_queue_t queue, hrx_executable_t executable,
    uint32_t export_ordinal, const hrx_dispatch_config_t* config,
    const void* constants, size_t constants_size,
    const hrx_buffer_ref_t* bindings, size_t binding_count, uint32_t flags) {
  HRX_TRACE_ZONE_BEGIN(z0, "hrx_stream_dispatch_on_queue");
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, export_ordinal);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, binding_count);
  if (!stream || !queue || !executable || !config ||
      (binding_count > 0 && !bindings) || (constants_size > 0 && !constants)) {
    HRX_RETURN_AND_END_ZONE(
        z0, hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                            "invalid alternate stream dispatch arguments"));
  }

  iree_status_t status = hrx_queue_validate_stream_alternate(stream, queue);
  hrx_queue_dispatch_storage_t dispatch_storage;
  dispatch_storage.heap_bindings = NULL;
  if (iree_status_is_ok(status)) {
    status = hrx_queue_dispatch_storage_initialize(
        queue, executable, export_ordinal, config, constants, constants_size,
        bindings, binding_count, flags, &dispatch_storage);
  }
  if (iree_status_is_ok(status)) {
    status = hrx_status_to_iree(hrx_stream_flush(stream));
  }

  hrx_stream_submission_t submission;
  if (iree_status_is_ok(status)) {
    status = hrx_stream_submission_prepare_on_queue(stream, queue->hal_queue,
                                                    &submission);
  }
  if (iree_status_is_ok(status)) {
    const iree_hal_barrier_list_t before = {
        .count = 1, .values = &hrx_stream_acquire_from_system};
    const iree_hal_barrier_list_t after = {
        .count = 1, .values = &hrx_stream_release_to_system};
    const iree_hal_queue_barriers_t barriers = {.before = &before,
                                                .after = &after};
    status = hrx_queue_dispatch_storage_submit(
        queue->hal_queue, hrx_stream_submission_waits(&submission),
        hrx_stream_submission_signals(&submission), &dispatch_storage,
        &barriers);
    if (iree_status_is_ok(status)) {
      hrx_stream_submission_publish(stream, &submission);
    } else {
      hrx_stream_submission_reject(stream, &submission);
    }
  }
  hrx_queue_dispatch_storage_deinitialize(&dispatch_storage);
  HRX_RETURN_AND_END_ZONE(z0, hrx_status_from_iree(status));
}

hrx_status_t hrx_queue_host_call(hrx_queue_t queue,
                                 const hrx_semaphore_list_t* wait_semaphores,
                                 const hrx_semaphore_list_t* signal_semaphores,
                                 hrx_host_call_fn_t callback, void* user_data) {
  if (!queue || !callback) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "queue or callback is NULL");
  }

  iree_status_t status = hrx_queue_validate_roles(
      queue, IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_HOST_CALL);
  if (!iree_status_is_ok(status)) {
    return hrx_status_from_iree(status);
  }

  hrx_host_call_thunk_t* thunk =
      (hrx_host_call_thunk_t*)malloc(sizeof(hrx_host_call_thunk_t));
  if (!thunk) {
    return hrx_make_status(HRX_STATUS_OUT_OF_MEMORY,
                           "failed to allocate host call thunk");
  }
  thunk->callback = callback;
  thunk->user_data = user_data;

  hrx_hal_semaphore_lists_t semaphore_lists;
  status = hrx_hal_semaphore_lists_initialize(
      wait_semaphores, signal_semaphores, &semaphore_lists);
  if (!iree_status_is_ok(status)) {
    free(thunk);
    return hrx_status_from_iree(status);
  }

  const uint64_t args[4] = {0, 0, 0, 0};
  iree_hal_host_call_t call = {
      .fn = hrx_queue_host_call_thunk,
      .user_data = thunk,
  };
  status = iree_hal_queue_host_call(queue->hal_queue, semaphore_lists.wait.list,
                                    semaphore_lists.signal.list, call, args,
                                    IREE_HAL_HOST_CALL_FLAG_NONE);
  hrx_hal_semaphore_lists_deinitialize(&semaphore_lists);
  if (!iree_status_is_ok(status)) {
    free(thunk);
  }
  return hrx_status_from_iree(status);
}
