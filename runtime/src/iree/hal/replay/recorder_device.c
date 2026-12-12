// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/replay/recorder_device.h"

#include <stddef.h>
#include <string.h>

#include "iree/hal/api.h"
#include "iree/hal/replay/recorder.h"
#include "iree/hal/replay/recorder_allocator.h"
#include "iree/hal/replay/recorder_buffer.h"
#include "iree/hal/replay/recorder_command_buffer.h"
#include "iree/hal/replay/recorder_executable.h"
#include "iree/hal/replay/recorder_file.h"
#include "iree/hal/replay/recorder_pool.h"
#include "iree/hal/replay/recorder_queue.h"
#include "iree/hal/replay/recorder_record.h"
#include "iree/hal/replay/recorder_virtual_buffer.h"

//===----------------------------------------------------------------------===//
// iree_hal_replay_device_t
//===----------------------------------------------------------------------===//

typedef struct iree_hal_replay_queue_family_t {
  // Canonical family identity owned by the recording wrapper device.
  iree_hal_queue_family_t base;

  // Start of this family's queues in the wrapper's flat queue table.
  iree_host_size_t queue_offset;

  // Number of provisioned queues in this family.
  uint32_t queue_count;
} iree_hal_replay_queue_family_t;

typedef struct iree_hal_replay_device_t {
  // HAL resource header for the recording wrapper device.
  iree_hal_resource_t resource;
  // Host allocator used for wrapper lifetime.
  iree_allocator_t host_allocator;
  // Shared recorder receiving all captured operations.
  iree_hal_replay_recorder_t* recorder;
  // Source group retaining the underlying device and original topology.
  iree_hal_device_group_t* base_group;
  // Underlying device receiving forwarded HAL calls.
  iree_hal_device_t* base_device;
  // Recording allocator returned from iree_hal_device_allocator.
  iree_hal_allocator_t* allocator;
  // Session-local object id assigned to this wrapper.
  iree_hal_replay_object_id_t device_id;
  // Topology information assigned to this wrapper during group creation.
  iree_hal_device_topology_info_t topology_info;

  // Number of canonical queue-family records.
  iree_host_size_t queue_family_count;

  // Wrapper-owned canonical queue-family records in ordinal order.
  iree_hal_replay_queue_family_t* queue_families;

  // Number of successfully initialized queue proxies.
  iree_host_size_t initialized_queue_count;

  // Wrapper-owned provisioned queue proxies grouped by canonical family.
  iree_hal_replay_recorder_queue_t* queues;
} iree_hal_replay_device_t;

static const iree_hal_device_vtable_t iree_hal_replay_device_vtable;

static bool iree_hal_replay_device_isa(iree_hal_device_t* base_device) {
  return iree_hal_resource_is(base_device, &iree_hal_replay_device_vtable);
}

static iree_hal_replay_device_t* iree_hal_replay_device_cast(
    iree_hal_device_t* base_device) {
  IREE_HAL_ASSERT_TYPE(base_device, &iree_hal_replay_device_vtable);
  return (iree_hal_replay_device_t*)base_device;
}

static iree_hal_device_t* iree_hal_replay_device_base_or_self(
    iree_hal_device_t* device) {
  return iree_hal_replay_device_isa(device)
             ? iree_hal_replay_device_cast(device)->base_device
             : device;
}

iree_hal_device_t* iree_hal_replay_device_group_find_replacement(
    iree_hal_device_group_t* group, iree_hal_device_t* base_device,
    iree_hal_replay_object_id_t* out_device_id) {
  IREE_ASSERT_ARGUMENT(group);
  IREE_ASSERT_ARGUMENT(out_device_id);
  *out_device_id = IREE_HAL_REPLAY_OBJECT_ID_NONE;
  for (iree_host_size_t i = 0; i < iree_hal_device_group_device_count(group);
       ++i) {
    iree_hal_device_t* replacement = iree_hal_device_group_device_at(group, i);
    if (iree_hal_replay_device_isa(replacement) &&
        (replacement == base_device ||
         iree_hal_replay_device_cast(replacement)->base_device ==
             base_device)) {
      *out_device_id = iree_hal_replay_device_cast(replacement)->device_id;
      return replacement;
    }
  }
  return NULL;
}

static iree_status_t iree_hal_replay_device_begin_operation(
    iree_hal_replay_device_t* device,
    iree_hal_replay_operation_code_t operation_code,
    iree_hal_replay_pending_record_t* out_pending_record) {
  return iree_hal_replay_recorder_begin_operation(
      device->recorder, device->device_id, device->device_id,
      IREE_HAL_REPLAY_OBJECT_ID_NONE, IREE_HAL_REPLAY_OBJECT_TYPE_DEVICE,
      operation_code, IREE_HAL_REPLAY_PAYLOAD_TYPE_NONE, out_pending_record);
}

static iree_status_t iree_hal_replay_device_complete_operation(
    iree_hal_replay_pending_record_t* pending_record,
    iree_status_t operation_status) {
  return iree_hal_replay_recorder_end_operation(pending_record,
                                                operation_status);
}

static void iree_hal_replay_device_destroy(iree_hal_device_t* base_device) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  iree_allocator_t host_allocator = device->host_allocator;
  IREE_TRACE_ZONE_BEGIN(z0);

  for (iree_host_size_t i = 0; i < device->initialized_queue_count; ++i) {
    iree_hal_queue_t* queue = &device->queues[i].base;
    iree_atomic_ref_count_abort_if_uses(&queue->resource.ref_count);
    iree_hal_queue_release(queue);
  }
  iree_hal_allocator_release(device->allocator);
  iree_hal_device_release(device->base_device);
  iree_hal_device_group_release(device->base_group);
  iree_hal_replay_recorder_release(device->recorder);
  iree_allocator_free(host_allocator, device);

  IREE_TRACE_ZONE_END(z0);
}

static iree_string_view_t iree_hal_replay_device_id(
    iree_hal_device_t* base_device) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  return iree_hal_device_id(device->base_device);
}

static iree_allocator_t iree_hal_replay_device_host_allocator(
    iree_hal_device_t* base_device) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  return iree_hal_device_host_allocator(device->base_device);
}

static iree_hal_allocator_t* iree_hal_replay_device_allocator(
    iree_hal_device_t* base_device) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  return device->allocator;
}

static void iree_hal_replay_replace_channel_provider(
    iree_hal_device_t* base_device, iree_hal_channel_provider_t* new_provider) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  iree_hal_device_replace_channel_provider(device->base_device, new_provider);
}

static iree_status_t iree_hal_replay_device_trim(
    iree_hal_device_t* base_device) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  iree_hal_replay_pending_record_t pending_record = {0};
  IREE_RETURN_IF_ERROR(iree_hal_replay_device_begin_operation(
      device, IREE_HAL_REPLAY_OPERATION_CODE_DEVICE_TRIM, &pending_record));
  return iree_hal_replay_device_complete_operation(
      &pending_record, iree_hal_device_trim(device->base_device));
}

static const iree_hal_device_spec_t* iree_hal_replay_device_spec(
    iree_hal_device_t* base_device) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  return iree_hal_device_spec(device->base_device);
}

static const iree_hal_queue_family_t* iree_hal_replay_device_queue_family(
    iree_hal_device_t* base_device,
    iree_hal_queue_family_ordinal_t family_ordinal) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  if (family_ordinal >= device->queue_family_count) {
    return NULL;
  }
  return &device->queue_families[family_ordinal].base;
}

static iree_hal_queue_t* iree_hal_replay_device_queue(
    iree_hal_device_t* base_device,
    iree_hal_queue_family_ordinal_t family_ordinal,
    iree_hal_queue_ordinal_t queue_ordinal) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  if (family_ordinal >= device->queue_family_count) {
    return NULL;
  }
  const iree_hal_replay_queue_family_t* family =
      &device->queue_families[family_ordinal];
  if (queue_ordinal >= family->queue_count) {
    return NULL;
  }
  return &device->queues[family->queue_offset + queue_ordinal].base;
}

static iree_status_t iree_hal_replay_device_acquire_queue(
    iree_hal_device_t* base_device, const iree_hal_queue_family_t* queue_family,
    const iree_hal_queue_params_t* params, iree_hal_queue_acquire_flags_t flags,
    iree_hal_queue_t** out_queue) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  const iree_hal_queue_family_ordinal_t family_ordinal =
      iree_hal_queue_family_ordinal(queue_family);
  const iree_hal_queue_family_t* base_queue_family =
      iree_hal_device_queue_family(device->base_device, family_ordinal);

  iree_host_size_t execution_resource_data_length = 0;
  if (IREE_UNLIKELY(!iree_host_size_checked_mul(
          params->execution_resources.count,
          sizeof(*params->execution_resources.ordinals),
          &execution_resource_data_length))) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "dynamic queue execution-resource payload size overflow");
  }

  iree_hal_replay_object_id_t queue_id = IREE_HAL_REPLAY_OBJECT_ID_NONE;
  IREE_RETURN_IF_ERROR(
      iree_hal_replay_recorder_reserve_object_id(device->recorder, &queue_id));

  const iree_hal_replay_dynamic_queue_object_payload_t payload = {
      .family_ordinal = family_ordinal,
      .priority = params->priority,
      .placement = params->placement,
      .features = params->features,
      .execution_resource_count = params->execution_resources.count,
  };
  const iree_const_byte_span_t payload_iovecs[] = {
      iree_make_const_byte_span(&payload, sizeof(payload)),
      iree_make_const_byte_span(params->execution_resources.ordinals,
                                execution_resource_data_length),
  };

  iree_hal_replay_pending_record_t pending_record;
  IREE_RETURN_IF_ERROR(iree_hal_replay_recorder_begin_operation(
      device->recorder, device->device_id, device->device_id, queue_id,
      IREE_HAL_REPLAY_OBJECT_TYPE_DEVICE,
      IREE_HAL_REPLAY_OPERATION_CODE_DEVICE_ACQUIRE_QUEUE,
      IREE_HAL_REPLAY_PAYLOAD_TYPE_DYNAMIC_QUEUE_OBJECT, &pending_record));

  iree_hal_queue_t* base_queue = NULL;
  iree_status_t status = iree_hal_queue_acquire_with_flags(
      base_queue_family, params, flags, &base_queue);
  iree_hal_replay_recorder_queue_t* queue = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_hal_replay_recorder_queue_create(
        queue_family, device->recorder, device->device_id, queue_id, base_queue,
        base_device, device->host_allocator, &queue);
  }
  iree_hal_queue_release(base_queue);

  status = iree_hal_replay_recorder_end_creation_operation(
      &pending_record, status, IREE_ARRAYSIZE(payload_iovecs), payload_iovecs,
      IREE_HAL_REPLAY_OBJECT_TYPE_QUEUE, queue_id,
      IREE_HAL_REPLAY_PAYLOAD_TYPE_DYNAMIC_QUEUE_OBJECT,
      IREE_ARRAYSIZE(payload_iovecs), payload_iovecs);
  if (iree_status_is_ok(status)) {
    *out_queue = &queue->base;
  } else {
    iree_hal_replay_recorder_queue_release(queue);
  }
  return status;
}

static iree_status_t iree_hal_replay_device_sample_observation(
    iree_hal_device_t* base_device,
    iree_hal_device_observation_flags_t requested_flags,
    iree_hal_device_observation_t* out_observation) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  return iree_hal_device_sample_observation(device->base_device,
                                            requested_flags, out_observation);
}

static const iree_hal_device_topology_info_t*
iree_hal_replay_device_topology_info(iree_hal_device_t* base_device) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  return &device->topology_info;
}

static const iree_hal_memory_backend_t* iree_hal_replay_device_memory_backend(
    iree_hal_device_t* base_device) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  return iree_hal_device_memory_backend(device->base_device);
}

static iree_status_t iree_hal_replay_device_refine_topology_edge(
    iree_hal_device_t* src_device, iree_hal_device_t* dst_device,
    iree_hal_topology_edge_t* edge) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(src_device);
  iree_hal_device_t* base_dst_device =
      iree_hal_replay_device_base_or_self(dst_device);
  iree_hal_replay_pending_record_t pending_record;
  IREE_RETURN_IF_ERROR(iree_hal_replay_device_begin_operation(
      device, IREE_HAL_REPLAY_OPERATION_CODE_DEVICE_REFINE_TOPOLOGY_EDGE,
      &pending_record));
  return iree_hal_replay_device_complete_operation(
      &pending_record, iree_hal_device_refine_topology_edge(
                           device->base_device, base_dst_device, edge));
}

static iree_status_t iree_hal_replay_device_assign_topology_info(
    iree_hal_device_t* base_device,
    const iree_hal_device_topology_info_t* topology_info) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  iree_hal_replay_pending_record_t pending_record;
  IREE_RETURN_IF_ERROR(iree_hal_replay_device_begin_operation(
      device, IREE_HAL_REPLAY_OPERATION_CODE_DEVICE_ASSIGN_TOPOLOGY_INFO,
      &pending_record));
  iree_status_t status = iree_ok_status();
  if (topology_info) {
    device->topology_info = *topology_info;
  } else {
    memset(&device->topology_info, 0, sizeof(device->topology_info));
  }
  return iree_hal_replay_device_complete_operation(&pending_record, status);
}

static iree_status_t iree_hal_replay_device_create_channel(
    iree_hal_device_t* base_device,
    iree_hal_queue_family_affinity_t queue_family_affinity,
    iree_hal_channel_params_t params, iree_hal_channel_t** out_channel) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  iree_hal_replay_pending_record_t pending_record;
  IREE_RETURN_IF_ERROR(iree_hal_replay_device_begin_operation(
      device, IREE_HAL_REPLAY_OPERATION_CODE_DEVICE_CREATE_CHANNEL,
      &pending_record));
  iree_hal_replay_recorder_mark_unsupported(&pending_record);
  iree_hal_channel_t* channel = NULL;
  iree_status_t status = iree_hal_channel_create(
      device->base_device, queue_family_affinity, params, &channel);
  status = iree_hal_replay_device_complete_operation(&pending_record, status);
  if (iree_status_is_ok(status)) {
    *out_channel = channel;
  } else {
    iree_hal_channel_release(channel);
  }
  return status;
}

static iree_status_t iree_hal_replay_device_create_command_buffer(
    iree_hal_device_t* base_device, const iree_hal_queue_family_t* queue_family,
    iree_hal_command_buffer_mode_t mode,
    iree_hal_command_category_t command_categories,
    iree_host_size_t binding_capacity,
    iree_hal_command_buffer_t** out_command_buffer) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  *out_command_buffer = NULL;

  iree_hal_replay_object_id_t command_buffer_id =
      IREE_HAL_REPLAY_OBJECT_ID_NONE;
  IREE_RETURN_IF_ERROR(iree_hal_replay_recorder_reserve_object_id(
      device->recorder, &command_buffer_id));

  iree_hal_replay_queue_family_command_buffer_object_payload_t payload;
  iree_hal_replay_recorder_command_buffer_make_object_payload(
      queue_family, mode, command_categories, binding_capacity, &payload);
  iree_const_byte_span_t payload_iovec =
      iree_make_const_byte_span(&payload, sizeof(payload));

  iree_hal_replay_pending_record_t pending_record;
  IREE_RETURN_IF_ERROR(iree_hal_replay_recorder_begin_operation(
      device->recorder, device->device_id, device->device_id, command_buffer_id,
      IREE_HAL_REPLAY_OBJECT_TYPE_DEVICE,
      IREE_HAL_REPLAY_OPERATION_CODE_DEVICE_CREATE_COMMAND_BUFFER,
      IREE_HAL_REPLAY_PAYLOAD_TYPE_QUEUE_FAMILY_COMMAND_BUFFER_OBJECT,
      &pending_record));

  iree_hal_command_buffer_t* base_command_buffer = NULL;
  iree_hal_command_buffer_t* replay_command_buffer = NULL;
  iree_status_t status = iree_hal_command_buffer_create(
      iree_hal_device_queue_family(device->base_device,
                                   iree_hal_queue_family_ordinal(queue_family)),
      mode, command_categories, binding_capacity, &base_command_buffer);
  if (iree_status_is_ok(status)) {
    status = iree_hal_replay_recorder_command_buffer_create_proxy(
        device->recorder, device->device_id, command_buffer_id, queue_family,
        base_command_buffer, device->host_allocator, &replay_command_buffer);
  }
  status = iree_hal_replay_recorder_end_creation_operation(
      &pending_record, status, 1, &payload_iovec,
      IREE_HAL_REPLAY_OBJECT_TYPE_COMMAND_BUFFER, command_buffer_id,
      IREE_HAL_REPLAY_PAYLOAD_TYPE_QUEUE_FAMILY_COMMAND_BUFFER_OBJECT, 1,
      &payload_iovec);

  if (iree_status_is_ok(status)) {
    *out_command_buffer = replay_command_buffer;
  } else {
    iree_hal_command_buffer_release(replay_command_buffer);
  }
  iree_hal_command_buffer_release(base_command_buffer);
  return status;
}

static iree_status_t iree_hal_replay_device_load_executable(
    iree_hal_device_t* base_device, const iree_hal_queue_family_t* queue_family,
    const iree_hal_executable_target_t* target,
    const iree_hal_executable_load_params_t* params,
    iree_hal_executable_t** out_executable) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  return iree_hal_replay_recorder_device_load_executable(
      device->recorder, device->device_id, device->base_device, queue_family,
      target, params, device->host_allocator, out_executable);
}

static iree_status_t iree_hal_replay_device_import_file(
    iree_hal_device_t* base_device, iree_hal_pool_t* storage_pool,
    iree_hal_queue_family_affinity_t queue_family_affinity,
    iree_hal_memory_access_t access, iree_io_file_handle_t* handle,
    iree_hal_external_file_flags_t flags, iree_hal_file_t** out_file) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  *out_file = NULL;

  iree_hal_replay_object_id_t file_id = IREE_HAL_REPLAY_OBJECT_ID_NONE;
  IREE_RETURN_IF_ERROR(
      iree_hal_replay_recorder_reserve_object_id(device->recorder, &file_id));

  const iree_hal_replay_object_id_t storage_pool_id =
      iree_hal_replay_recorder_find_pool_id(device->recorder, storage_pool);
  const bool can_record =
      !storage_pool || storage_pool_id != IREE_HAL_REPLAY_OBJECT_ID_NONE;

  iree_hal_replay_pending_record_t pending_record;
  IREE_RETURN_IF_ERROR(iree_hal_replay_recorder_begin_operation(
      device->recorder, device->device_id, device->device_id, file_id,
      IREE_HAL_REPLAY_OBJECT_TYPE_DEVICE,
      IREE_HAL_REPLAY_OPERATION_CODE_DEVICE_IMPORT_FILE,
      can_record ? IREE_HAL_REPLAY_PAYLOAD_TYPE_FILE_OBJECT
                 : IREE_HAL_REPLAY_PAYLOAD_TYPE_NONE,
      &pending_record));
  if (!can_record) {
    iree_hal_replay_recorder_mark_unsupported(&pending_record);
  }

  iree_hal_file_t* base_file = NULL;
  iree_hal_file_t* replay_file = NULL;
  iree_status_t status = iree_hal_file_import(
      device->base_device,
      iree_hal_replay_recorder_pool_base_or_self(storage_pool),
      queue_family_affinity, access, handle, flags, &base_file);

  if (!can_record) {
    status = iree_hal_replay_device_complete_operation(&pending_record, status);
    if (iree_status_is_ok(status)) {
      *out_file = base_file;
    } else {
      iree_hal_file_release(base_file);
    }
    return status;
  }

  char reference_storage[IREE_MAX_PATH];
  iree_byte_span_t allocated_reference_storage = iree_byte_span_empty();
  iree_hal_replay_file_object_payload_t payload;
  memset(&payload, 0, sizeof(payload));
  iree_string_view_t reference = iree_string_view_empty();
  const iree_hal_replay_recorder_options_t* recorder_options =
      iree_hal_replay_recorder_options(device->recorder);
  iree_status_t payload_status =
      iree_hal_replay_recorder_file_make_object_payload(
          handle, storage_pool_id, queue_family_affinity, access, flags,
          base_file, recorder_options->external_file_policy,
          recorder_options->external_file_validation, device->host_allocator,
          iree_make_byte_span((uint8_t*)reference_storage,
                              sizeof(reference_storage)),
          &allocated_reference_storage, &payload, &reference);
  status = iree_status_join(status, payload_status);
  iree_const_byte_span_t payload_iovecs[2] = {
      iree_make_const_byte_span(&payload, sizeof(payload)),
      iree_make_const_byte_span(reference.data, reference.size),
  };

  if (iree_status_is_ok(status)) {
    status = iree_hal_replay_recorder_file_create_proxy(
        device->recorder, device->device_id, file_id, handle, base_file,
        device->host_allocator, &replay_file);
  }
  status = iree_hal_replay_recorder_end_creation_operation(
      &pending_record, status, IREE_ARRAYSIZE(payload_iovecs), payload_iovecs,
      IREE_HAL_REPLAY_OBJECT_TYPE_FILE, file_id,
      IREE_HAL_REPLAY_PAYLOAD_TYPE_FILE_OBJECT, IREE_ARRAYSIZE(payload_iovecs),
      payload_iovecs);
  iree_allocator_free(device->host_allocator, allocated_reference_storage.data);

  if (iree_status_is_ok(status)) {
    *out_file = replay_file;
  } else {
    iree_hal_file_release(replay_file);
  }
  iree_hal_file_release(base_file);
  return status;
}

static iree_status_t iree_hal_replay_device_create_semaphore(
    iree_hal_device_t* base_device,
    iree_hal_queue_family_affinity_t queue_family_affinity,
    uint64_t initial_value, iree_hal_semaphore_flags_t flags,
    iree_hal_semaphore_t** out_semaphore) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  *out_semaphore = NULL;

  iree_hal_replay_object_id_t semaphore_id = IREE_HAL_REPLAY_OBJECT_ID_NONE;
  IREE_RETURN_IF_ERROR(iree_hal_replay_recorder_reserve_object_id(
      device->recorder, &semaphore_id));

  iree_hal_replay_semaphore_object_payload_t payload = {
      .queue_family_affinity = queue_family_affinity,
      .initial_value = initial_value,
      .flags = flags,
  };
  iree_const_byte_span_t payload_iovec =
      iree_make_const_byte_span(&payload, sizeof(payload));

  iree_hal_replay_pending_record_t pending_record;
  IREE_RETURN_IF_ERROR(iree_hal_replay_recorder_begin_operation(
      device->recorder, device->device_id, device->device_id, semaphore_id,
      IREE_HAL_REPLAY_OBJECT_TYPE_DEVICE,
      IREE_HAL_REPLAY_OPERATION_CODE_DEVICE_CREATE_SEMAPHORE,
      IREE_HAL_REPLAY_PAYLOAD_TYPE_SEMAPHORE_OBJECT, &pending_record));

  iree_hal_semaphore_t* semaphore = NULL;
  iree_status_t status =
      iree_hal_semaphore_create(device->base_device, queue_family_affinity,
                                initial_value, flags, &semaphore);
  if (iree_status_is_ok(status)) {
    status = iree_hal_replay_recorder_register_semaphore(
        &pending_record, semaphore, semaphore_id);
  }
  status = iree_hal_replay_recorder_end_creation_operation(
      &pending_record, status, 1, &payload_iovec,
      IREE_HAL_REPLAY_OBJECT_TYPE_SEMAPHORE, semaphore_id,
      IREE_HAL_REPLAY_PAYLOAD_TYPE_SEMAPHORE_OBJECT, 1, &payload_iovec);

  if (iree_status_is_ok(status)) {
    *out_semaphore = semaphore;
  } else {
    iree_hal_semaphore_release(semaphore);
  }
  return status;
}

static iree_hal_semaphore_compatibility_t
iree_hal_replay_device_query_semaphore_compatibility(
    iree_hal_device_t* base_device, iree_hal_semaphore_t* semaphore) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  return iree_hal_device_query_semaphore_compatibility(device->base_device,
                                                       semaphore);
}

static iree_status_t iree_hal_replay_device_profiling_begin(
    iree_hal_device_t* base_device,
    const iree_hal_device_profiling_options_t* options,
    iree_hal_profile_session_id_t session_id) {
  (void)session_id;
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  iree_hal_replay_pending_record_t pending_record;
  IREE_RETURN_IF_ERROR(iree_hal_replay_device_begin_operation(
      device, IREE_HAL_REPLAY_OPERATION_CODE_DEVICE_PROFILING_BEGIN,
      &pending_record));
  return iree_hal_replay_device_complete_operation(
      &pending_record,
      iree_hal_device_profiling_begin(device->base_device, options));
}

static iree_status_t iree_hal_replay_device_profiling_flush(
    iree_hal_device_t* base_device) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  iree_hal_replay_pending_record_t pending_record;
  IREE_RETURN_IF_ERROR(iree_hal_replay_device_begin_operation(
      device, IREE_HAL_REPLAY_OPERATION_CODE_DEVICE_PROFILING_FLUSH,
      &pending_record));
  return iree_hal_replay_device_complete_operation(
      &pending_record, iree_hal_device_profiling_flush(device->base_device));
}

static iree_status_t iree_hal_replay_device_profiling_end(
    iree_hal_device_t* base_device) {
  iree_hal_replay_device_t* device = iree_hal_replay_device_cast(base_device);
  iree_hal_replay_pending_record_t pending_record;
  IREE_RETURN_IF_ERROR(iree_hal_replay_device_begin_operation(
      device, IREE_HAL_REPLAY_OPERATION_CODE_DEVICE_PROFILING_END,
      &pending_record));
  return iree_hal_replay_device_complete_operation(
      &pending_record, iree_hal_device_profiling_end(device->base_device));
}

static iree_status_t iree_hal_replay_wrap_device(
    iree_hal_replay_recorder_t* recorder, iree_hal_device_group_t* base_group,
    iree_hal_device_t* base_device, iree_allocator_t host_allocator,
    iree_hal_device_t** out_device) {
  IREE_ASSERT_ARGUMENT(recorder);
  IREE_ASSERT_ARGUMENT(base_group);
  IREE_ASSERT_ARGUMENT(base_device);
  IREE_ASSERT_ARGUMENT(out_device);
  *out_device = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  const iree_hal_device_spec_t* base_device_spec =
      iree_hal_device_spec(base_device);
  const iree_hal_device_queue_spec_t* base_queue_spec =
      base_device_spec ? iree_hal_device_spec_queues(base_device_spec) : NULL;
  const iree_host_size_t queue_family_count =
      base_queue_spec ? base_queue_spec->family_count : 0;
  iree_host_size_t queue_count = 0;
  for (iree_host_size_t i = 0; i < queue_family_count; ++i) {
    if (IREE_UNLIKELY(!iree_host_size_checked_add(
            queue_count, base_queue_spec->families[i].provisioned_queue_count,
            &queue_count))) {
      IREE_TRACE_ZONE_END(z0);
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "recording queue table size overflow");
    }
  }

  iree_host_size_t queue_families_offset = 0;
  iree_host_size_t queues_offset = 0;
  iree_host_size_t total_size = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      IREE_STRUCT_LAYOUT(
          sizeof(iree_hal_replay_device_t), &total_size,
          IREE_STRUCT_FIELD_ALIGNED(
              queue_family_count, iree_hal_replay_queue_family_t,
              iree_alignof(iree_hal_replay_queue_family_t),
              &queue_families_offset),
          IREE_STRUCT_FIELD_ALIGNED(
              queue_count, iree_hal_replay_recorder_queue_t,
              iree_alignof(iree_hal_replay_recorder_queue_t), &queues_offset)));
  iree_hal_replay_device_t* device = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, total_size, (void**)&device));
  memset(device, 0, total_size);
  iree_hal_resource_initialize(&iree_hal_replay_device_vtable,
                               &device->resource);
  device->host_allocator = host_allocator;
  device->recorder = recorder;
  iree_hal_replay_recorder_retain(device->recorder);
  device->base_group = base_group;
  iree_hal_device_group_retain(device->base_group);
  device->base_device = base_device;
  iree_hal_device_retain(device->base_device);

  device->queue_family_count = queue_family_count;
  device->queue_families =
      queue_family_count
          ? (iree_hal_replay_queue_family_t*)((uint8_t*)device +
                                              queue_families_offset)
          : NULL;
  device->queues = queue_count
                       ? (iree_hal_replay_recorder_queue_t*)((uint8_t*)device +
                                                             queues_offset)
                       : NULL;

  iree_status_t status = iree_ok_status();
  iree_host_size_t flat_queue_ordinal = 0;
  for (iree_host_size_t i = 0;
       i < queue_family_count && iree_status_is_ok(status); ++i) {
    const iree_hal_queue_family_ordinal_t family_ordinal =
        (iree_hal_queue_family_ordinal_t)i;
    if (IREE_UNLIKELY(
            !iree_hal_device_queue_family(base_device, family_ordinal))) {
      status = iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "wrapped device queue spec advertises family %" PRIhsz
          " but the device did not expose it",
          i);
      break;
    }
    const uint32_t family_queue_count =
        base_queue_spec->families[i].provisioned_queue_count;
    iree_hal_replay_queue_family_t* queue_family = &device->queue_families[i];
    iree_hal_queue_family_initialize((iree_hal_device_t*)device, family_ordinal,
                                     &base_queue_spec->families[i],
                                     &queue_family->base);
    queue_family->queue_offset = flat_queue_ordinal;
    queue_family->queue_count = family_queue_count;
    for (uint32_t j = 0; j < family_queue_count && iree_status_is_ok(status);
         ++j) {
      iree_hal_queue_t* base_queue = iree_hal_device_queue(
          base_device, family_ordinal, (iree_hal_queue_ordinal_t)j);
      if (IREE_UNLIKELY(!base_queue)) {
        status = iree_make_status(
            IREE_STATUS_FAILED_PRECONDITION,
            "wrapped device queue spec advertises family %" PRIhsz
            " queue %u but the device did not expose it",
            i, j);
        break;
      }
      ++flat_queue_ordinal;
    }
  }

  if (iree_status_is_ok(status)) {
    status = iree_hal_replay_recorder_record_object(
        recorder, IREE_HAL_REPLAY_OBJECT_ID_NONE,
        IREE_HAL_REPLAY_OBJECT_TYPE_DEVICE, IREE_HAL_REPLAY_PAYLOAD_TYPE_NONE,
        0, NULL, &device->device_id);
  }
  flat_queue_ordinal = 0;
  for (iree_host_size_t i = 0;
       i < queue_family_count && iree_status_is_ok(status); ++i) {
    const iree_hal_queue_family_ordinal_t family_ordinal =
        (iree_hal_queue_family_ordinal_t)i;
    iree_hal_replay_queue_family_t* queue_family = &device->queue_families[i];
    for (uint32_t j = 0;
         j < queue_family->queue_count && iree_status_is_ok(status); ++j) {
      const iree_hal_queue_ordinal_t queue_ordinal =
          (iree_hal_queue_ordinal_t)j;
      const iree_hal_replay_provisioned_queue_object_payload_t payload = {
          .family_ordinal = family_ordinal,
          .queue_ordinal = queue_ordinal,
      };
      const iree_const_byte_span_t payload_iovec =
          iree_make_const_byte_span(&payload, sizeof(payload));
      iree_hal_replay_object_id_t queue_id = IREE_HAL_REPLAY_OBJECT_ID_NONE;
      status = iree_hal_replay_recorder_record_object(
          recorder, device->device_id, IREE_HAL_REPLAY_OBJECT_TYPE_QUEUE,
          IREE_HAL_REPLAY_PAYLOAD_TYPE_PROVISIONED_QUEUE_OBJECT, 1,
          &payload_iovec, &queue_id);
      if (iree_status_is_ok(status)) {
        iree_hal_queue_t* base_queue =
            iree_hal_device_queue(base_device, family_ordinal, queue_ordinal);
        iree_hal_replay_recorder_queue_initialize(
            &queue_family->base, recorder, device->device_id, queue_id,
            base_queue, (iree_hal_device_t*)device, host_allocator,
            &device->queues[flat_queue_ordinal++]);
        ++device->initialized_queue_count;
      }
    }
  }
  iree_hal_allocator_t* base_allocator =
      iree_status_is_ok(status) ? iree_hal_device_allocator(device->base_device)
                                : NULL;
  if (iree_status_is_ok(status) && base_allocator) {
    status = iree_hal_replay_recorder_wrap_allocator(
        recorder, device->device_id, base_allocator, host_allocator,
        &device->allocator);
  }
  if (iree_status_is_ok(status)) {
    *out_device = (iree_hal_device_t*)device;
  } else {
    iree_hal_device_release((iree_hal_device_t*)device);
  }

  IREE_TRACE_ZONE_END(z0);
  return status;
}

typedef struct iree_hal_replay_wrap_device_group_context_t {
  // Shared recorder receiving all wrapper records.
  iree_hal_replay_recorder_t* recorder;
  // Host allocator used for wrapper lifetime.
  iree_allocator_t host_allocator;
} iree_hal_replay_wrap_device_group_context_t;

static void iree_hal_replay_wrap_device_group_destroy(void* self) {
  iree_hal_replay_wrap_device_group_context_t* context = self;
  iree_hal_replay_recorder_release(context->recorder);
  iree_allocator_free(context->host_allocator, context);
}

static iree_status_t iree_hal_replay_wrap_device_group_device(
    void* self, iree_hal_device_group_t* source_group,
    iree_host_size_t device_index, iree_hal_device_t* source_device,
    iree_hal_device_t** out_replacement_device) {
  (void)device_index;
  iree_hal_replay_wrap_device_group_context_t* context =
      (iree_hal_replay_wrap_device_group_context_t*)self;
  return iree_hal_replay_wrap_device(context->recorder, source_group,
                                     source_device, context->host_allocator,
                                     out_replacement_device);
}

static iree_status_t iree_hal_replay_wrap_device_group_create_slab_pool(
    void* self, iree_hal_slab_pool_create_callback_t next,
    iree_hal_device_group_t* request_group, const iree_hal_pool_scope_t* scope,
    const iree_hal_slab_pool_options_t* options,
    iree_allocator_t host_allocator, iree_hal_pool_t** out_pool) {
  iree_hal_replay_wrap_device_group_context_t* context = self;
  return iree_hal_replay_recorder_create_slab_pool(
      context->recorder, next, request_group, scope, options, host_allocator,
      out_pool);
}

static iree_status_t iree_hal_replay_wrap_device_group_create_virtual_buffer(
    void* self, iree_hal_virtual_buffer_create_callback_t next,
    iree_hal_device_group_t* request_group, const iree_hal_pool_scope_t* scope,
    const iree_hal_virtual_buffer_sources_t* sources,
    const iree_hal_virtual_buffer_options_t* options,
    iree_allocator_t host_allocator, iree_hal_buffer_t** out_buffer) {
  iree_hal_replay_wrap_device_group_context_t* context = self;
  return iree_hal_replay_recorder_create_virtual_buffer(
      context->recorder, next, request_group, scope, sources, options,
      host_allocator, out_buffer);
}

static const iree_hal_device_group_wrapper_vtable_t
    iree_hal_replay_device_group_wrapper_vtable = {
        .destroy = iree_hal_replay_wrap_device_group_destroy,
        .replace_device = iree_hal_replay_wrap_device_group_device,
        .create_slab_pool = iree_hal_replay_wrap_device_group_create_slab_pool,
        .create_virtual_buffer =
            iree_hal_replay_wrap_device_group_create_virtual_buffer,
};

IREE_API_EXPORT iree_status_t iree_hal_replay_wrap_device_group(
    iree_hal_replay_recorder_t* recorder, iree_hal_device_group_t* base_group,
    iree_allocator_t host_allocator, iree_hal_device_group_t** out_group) {
  IREE_ASSERT_ARGUMENT(recorder);
  IREE_ASSERT_ARGUMENT(base_group);
  IREE_ASSERT_ARGUMENT(out_group);
  *out_group = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_replay_wrap_device_group_context_t* context = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, sizeof(*context),
                                (void**)&context));
  context->recorder = recorder;
  iree_hal_replay_recorder_retain(context->recorder);
  context->host_allocator = host_allocator;
  const iree_hal_device_group_wrapper_t wrapper = {
      .self = context,
      .vtable = &iree_hal_replay_device_group_wrapper_vtable,
  };
  iree_status_t status = iree_hal_device_group_create_wrapped(
      base_group, wrapper, host_allocator, out_group);

  IREE_TRACE_ZONE_END(z0);
  return status;
}

//===----------------------------------------------------------------------===//
// Vtable
//===----------------------------------------------------------------------===//

static const iree_hal_device_vtable_t iree_hal_replay_device_vtable = {
    .destroy = iree_hal_replay_device_destroy,
    .id = iree_hal_replay_device_id,
    .host_allocator = iree_hal_replay_device_host_allocator,
    .device_allocator = iree_hal_replay_device_allocator,
    .replace_channel_provider = iree_hal_replay_replace_channel_provider,
    .trim = iree_hal_replay_device_trim,
    .device_spec = iree_hal_replay_device_spec,
    .queue_family = iree_hal_replay_device_queue_family,
    .queue = iree_hal_replay_device_queue,
    .acquire_queue = iree_hal_replay_device_acquire_queue,
    .sample_observation = iree_hal_replay_device_sample_observation,
    .topology_info = iree_hal_replay_device_topology_info,
    .refine_topology_edge = iree_hal_replay_device_refine_topology_edge,
    .assign_topology_info = iree_hal_replay_device_assign_topology_info,
    .create_channel = iree_hal_replay_device_create_channel,
    .create_command_buffer = iree_hal_replay_device_create_command_buffer,
    .load_executable = iree_hal_replay_device_load_executable,
    .import_file = iree_hal_replay_device_import_file,
    .create_semaphore = iree_hal_replay_device_create_semaphore,
    .query_semaphore_compatibility =
        iree_hal_replay_device_query_semaphore_compatibility,
    .profiling_begin = iree_hal_replay_device_profiling_begin,
    .profiling_flush = iree_hal_replay_device_profiling_flush,
    .profiling_end = iree_hal_replay_device_profiling_end,
    .memory_backend = iree_hal_replay_device_memory_backend,
};
