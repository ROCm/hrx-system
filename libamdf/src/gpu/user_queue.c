// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/user_queue.h"

#include <stddef.h>
#include <string.h>

#include "libamdf/src/allocator.h"
#include "libamdf/src/device.h"
#include "libamdf/src/endpoint.h"
#include "libamdf/src/gpu/device.h"
#include "libamdf/src/gpu/endpoint_profile.h"
#include "libamdf/src/gpu/event.h"
#include "libamdf/src/gpu/umd/user_queue.h"
#include "libamdf/src/memory.h"
#include "libamdf/src/structure.h"
#include "libamdf/src/user_queue.h"
#include "libamdf/src/wait.h"

typedef struct amdf_gpu_user_queue_t {
  // Generic user-queue state shared by every engine implementation.
  amdf_user_queue_t base;
  // Exact native directly published GPU queue.
  amdf_gpu_umd_user_queue_t* umd;
  // Immutable operations copied from the creating GPU device.
  const amdf_gpu_umd_api_t* umd_api;
} amdf_gpu_user_queue_t;

_Static_assert(offsetof(amdf_gpu_user_queue_t, base) == 0,
               "GPU user queue base must be the first field");

typedef struct amdf_gpu_user_queue_mapping_t {
  // Generic mapping state and producer lifetime borrows.
  amdf_user_queue_mapping_t base;
  // Exact native producer-local queue mapping.
  amdf_gpu_umd_user_queue_mapping_t* umd;
  // Immutable operations copied from the mapped GPU queue.
  const amdf_gpu_umd_api_t* umd_api;
} amdf_gpu_user_queue_mapping_t;

_Static_assert(offsetof(amdf_gpu_user_queue_mapping_t, base) == 0,
               "GPU user queue mapping base must be the first field");

static amdf_status_t amdf_gpu_user_queue_mapping_destroy_native(
    amdf_user_queue_mapping_t* base_mapping) {
  amdf_gpu_user_queue_mapping_t* mapping =
      (amdf_gpu_user_queue_mapping_t*)base_mapping;
  const amdf_status_t status =
      mapping->umd_api->user_queue_mapping_destroy(mapping->umd);
  if (amdf_status_is_ok(status)) {
    mapping->umd = NULL;
  }
  return status;
}

static amdf_status_t amdf_gpu_user_queue_mapping_flush(
    amdf_user_queue_mapping_t* base_mapping) {
  amdf_gpu_user_queue_mapping_t* mapping =
      (amdf_gpu_user_queue_mapping_t*)base_mapping;
  return mapping->umd_api->user_queue_mapping_flush(mapping->umd);
}

static const amdf_user_queue_mapping_vtable_t
    amdf_gpu_user_queue_mapping_vtable = {
        .flush = amdf_gpu_user_queue_mapping_flush,
        .destroy_native = amdf_gpu_user_queue_mapping_destroy_native,
};

static amdf_status_t amdf_gpu_user_queue_map(
    amdf_user_queue_t* base_queue, amdf_device_t* producer_device,
    amdf_user_queue_mapping_t** out_mapping) {
  amdf_gpu_user_queue_t* queue = (amdf_gpu_user_queue_t*)base_queue;
  amdf_gpu_umd_device_t* producer_umd = NULL;
  amdf_device_id_t producer_device_id = {0};
  uint64_t producer_reset_epoch = 0;
  if (producer_device == NULL) {
    if ((base_queue->info.capabilities &
         AMDF_USER_QUEUE_CAPABILITY_HOST_PRODUCER) == 0) {
      return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
    }
  } else {
    if (!amdf_device_is_engine(producer_device, AMDF_ENGINE_KIND_GPU)) {
      return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
    }
    if ((base_queue->info.capabilities &
         AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER) == 0) {
      return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
    }
    const amdf_gpu_device_info_t* producer_info =
        amdf_gpu_device_get_info(producer_device);
    producer_device_id = producer_info->id;
    producer_reset_epoch = producer_info->reset_epoch;
    producer_umd = amdf_gpu_device_get_umd(producer_device);
  }

  const amdf_allocator_t host_allocator = base_queue->host_allocator;
  amdf_gpu_user_queue_mapping_t* mapping = NULL;
  amdf_status_t status = amdf_calloc(
      host_allocator, sizeof(*mapping),
      amdf_alignof(amdf_gpu_user_queue_mapping_t), (void**)&mapping);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  const amdf_user_queue_mapping_info_t info = {
      .type = AMDF_STRUCTURE_TYPE_USER_QUEUE_MAPPING_INFO,
      .structure_size = sizeof(info),
      .producer_device_id = producer_device_id,
      .queue_id = base_queue->info.queue_id,
      .queue_reset_epoch = base_queue->info.reset_epoch,
      .producer_reset_epoch = producer_reset_epoch,
      .command_type = base_queue->info.command_type,
      .format_version = base_queue->info.format_version,
      .format_features = base_queue->info.format_features,
      .ring_byte_length = base_queue->info.ring_byte_length,
      .metadata = base_queue->info.metadata,
      .metadata_ring_byte_length = base_queue->info.metadata_ring_byte_length,
  };
  status = amdf_user_queue_mapping_initialize(
      &mapping->base, &amdf_gpu_user_queue_mapping_vtable, base_queue,
      producer_device, &info);
  mapping->umd_api = queue->umd_api;
  amdf_gpu_umd_user_queue_mapping_result_t result = {0};
  if (amdf_status_is_ok(status)) {
    status = queue->umd_api->user_queue_map(queue->umd, producer_umd,
                                            &mapping->umd, &result);
  }
  if (amdf_status_is_ok(status)) {
    mapping->base.info.ring_address = result.ring_address;
    mapping->base.info.read_index_address = result.read_index_address;
    mapping->base.info.write_index_address = result.write_index_address;
    mapping->base.info.doorbell_address = result.doorbell_address;
    mapping->base.info.index_bits = result.index_bits;
    mapping->base.info.doorbell_bits = result.doorbell_bits;
    mapping->base.info.host_publish_executor = result.host_publish_executor;
    mapping->base.info.host_publish_fence = result.host_publish_fence;
    mapping->base.info.metadata_ring_address = result.metadata_ring_address;
    *out_mapping = &mapping->base;
  } else {
    if (mapping->base.queue != NULL) {
      amdf_user_queue_mapping_deinitialize(&mapping->base);
    }
    amdf_free(host_allocator, mapping);
  }
  return status;
}

static amdf_status_t amdf_gpu_user_queue_query_status(
    amdf_user_queue_t* base_queue, amdf_user_queue_status_t* out_status) {
  amdf_gpu_user_queue_t* queue = (amdf_gpu_user_queue_t*)base_queue;
  return queue->umd_api->user_queue_query_status(queue->umd, out_status);
}

static amdf_status_t amdf_gpu_user_queue_wait_consumed(
    amdf_user_queue_t* base_queue, uint64_t published_index,
    uint64_t timeout_nanoseconds, uint64_t poll_duration_nanoseconds) {
  amdf_wait_deadline_t deadline;
  const amdf_status_t status = amdf_wait_deadline_initialize(
      timeout_nanoseconds, poll_duration_nanoseconds, &deadline);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  amdf_gpu_user_queue_t* queue = (amdf_gpu_user_queue_t*)base_queue;
  return queue->umd_api->user_queue_wait_consumed(queue->umd, published_index,
                                                  &deadline);
}

static amdf_status_t amdf_gpu_user_queue_destroy_native(
    amdf_user_queue_t* base_queue) {
  amdf_gpu_user_queue_t* queue = (amdf_gpu_user_queue_t*)base_queue;
  const amdf_status_t status = queue->umd_api->user_queue_destroy(queue->umd);
  if (status != amdf_make_api_status(AMDF_STATUS_CODE_BUSY)) {
    queue->umd = NULL;
  }
  return status;
}

static const amdf_user_queue_vtable_t amdf_gpu_user_queue_vtable = {
    .map = amdf_gpu_user_queue_map,
    .query_status = amdf_gpu_user_queue_query_status,
    .wait_consumed = amdf_gpu_user_queue_wait_consumed,
    .destroy_native = amdf_gpu_user_queue_destroy_native,
};

amdf_status_t AMDF_CALL
amdf_gpu_user_queue_inactivate(amdf_user_queue_t* base_queue) {
  if (base_queue == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  if (base_queue->vtable != &amdf_gpu_user_queue_vtable) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  amdf_gpu_user_queue_t* queue = (amdf_gpu_user_queue_t*)base_queue;
  return queue->umd_api->user_queue_inactivate(queue->umd);
}

static amdf_status_t amdf_gpu_user_queue_validate_scratch(
    amdf_device_t* device, amdf_queue_roles_t roles,
    const amdf_gpu_queue_scratch_t* scratch,
    amdf_gpu_umd_queue_scratch_t* out_scratch) {
  const bool disabled = scratch->memory == NULL &&
                        scratch->access_ordinal == 0 &&
                        scratch->reserved == 0 && scratch->byte_offset == 0 &&
                        scratch->byte_length == 0 &&
                        scratch->maximum_private_segment_byte_length == 0 &&
                        scratch->maximum_wave_count == 0;
  if (disabled) {
    return AMDF_STATUS_OK;
  }
  if (scratch->memory == NULL || scratch->reserved != 0 ||
      scratch->byte_length == 0 ||
      scratch->maximum_private_segment_byte_length == 0 ||
      scratch->maximum_wave_count == 0) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  if ((roles & AMDF_QUEUE_ROLE_COMPUTE) == 0) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  const amdf_memory_t* memory = scratch->memory;
  if (scratch->access_ordinal >= memory->info.access_count) {
    return amdf_make_api_status(AMDF_STATUS_CODE_OUT_OF_RANGE);
  }
  const amdf_memory_access_state_t* access =
      &memory->accesses[scratch->access_ordinal];
  if (access->device != device) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  if ((access->info.address_kinds & (UINT64_C(1) << AMDF_MEMORY_ADDRESS_GPU)) ==
          0 ||
      (access->info.access &
       (AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE)) !=
          (AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE)) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  if (scratch->byte_offset > memory->info.byte_length ||
      scratch->byte_length > memory->info.byte_length - scratch->byte_offset ||
      access->addresses[AMDF_MEMORY_ADDRESS_GPU] >
          UINT64_MAX - scratch->byte_offset) {
    return amdf_make_api_status(AMDF_STATUS_CODE_OUT_OF_RANGE);
  }
  const amdf_gpu_device_info_t* device_info = amdf_gpu_device_get_info(device);
  if (access->info.reset_epoch != device_info->reset_epoch) {
    return amdf_make_api_status(AMDF_STATUS_CODE_FAILED_PRECONDITION);
  }
  *out_scratch = (amdf_gpu_umd_queue_scratch_t){
      .device_address =
          access->addresses[AMDF_MEMORY_ADDRESS_GPU] + scratch->byte_offset,
      .byte_length = scratch->byte_length,
      .maximum_private_segment_byte_length =
          scratch->maximum_private_segment_byte_length,
      .maximum_wave_count = scratch->maximum_wave_count,
  };
  return AMDF_STATUS_OK;
}

// Recognized constructor inputs, borrowed through native construction.
typedef struct amdf_gpu_user_queue_extensions_t {
  // Optional caller-serviced scratch and error notification.
  const amdf_gpu_aql_scratch_service_info_t* scratch_service;
  // Optional exact immutable compute restriction.
  const amdf_gpu_queue_execution_resource_selection_t* selection;
} amdf_gpu_user_queue_extensions_t;

static amdf_status_t amdf_gpu_user_queue_parse_extensions(
    const void* next, amdf_gpu_user_queue_extensions_t* extensions) {
  while (next != NULL) {
    amdf_structure_type_t type;
    memcpy(&type, next, sizeof(type));
    uint32_t minimum_size;
    if (type == AMDF_STRUCTURE_TYPE_GPU_AQL_SCRATCH_SERVICE_INFO) {
      if (extensions->scratch_service != NULL) {
        return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
      }
      minimum_size = sizeof(*extensions->scratch_service);
    } else if (type ==
               AMDF_STRUCTURE_TYPE_GPU_QUEUE_EXECUTION_RESOURCE_SELECTION) {
      if (extensions->selection != NULL) {
        return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
      }
      minimum_size = sizeof(*extensions->selection);
    } else {
      return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
    }
    const amdf_status_t status =
        amdf_structure_validate_header(next, type, minimum_size);
    if (!amdf_status_is_ok(status)) {
      return status;
    }
    if (type == AMDF_STRUCTURE_TYPE_GPU_AQL_SCRATCH_SERVICE_INFO) {
      extensions->scratch_service = next;
      next = extensions->scratch_service->next;
    } else {
      extensions->selection = next;
      next = extensions->selection->next;
    }
  }
  return AMDF_STATUS_OK;
}

static amdf_status_t amdf_gpu_user_queue_validate_selection(
    amdf_device_t* device, const amdf_queue_family_info_t* family,
    amdf_user_queue_capabilities_t required_capabilities,
    const amdf_gpu_queue_execution_resource_selection_t* selection,
    uint32_t* out_resource_count) {
  if (selection == NULL || selection->resource_count == 0) {
    *out_resource_count = 0;
    return AMDF_STATUS_OK;
  }
  if (selection->resource_ordinals == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  const void* untyped_profile = NULL;
  const amdf_status_t status = amdf_endpoint_query_engine_profile(
      device->endpoint, AMDF_ENGINE_KIND_GPU, &untyped_profile);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  const amdf_gpu_endpoint_info_t* info =
      &((const amdf_gpu_endpoint_profile_t*)untyped_profile)->info;
  const amdf_gpu_execution_resource_geometry_t* geometry =
      &info->execution_resources;
  if (geometry->compute_units_per_resource == 0) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  const uint32_t resource_count =
      info->compute.compute_unit_count / geometry->compute_units_per_resource;
  if (selection->resource_count > resource_count) {
    return amdf_make_api_status(AMDF_STATUS_CODE_OUT_OF_RANGE);
  }
  for (uint32_t i = 0; i < selection->resource_count; ++i) {
    const uint32_t ordinal = selection->resource_ordinals[i];
    if (ordinal >= resource_count) {
      return amdf_make_api_status(AMDF_STATUS_CODE_OUT_OF_RANGE);
    }
    if (i != 0 && ordinal <= selection->resource_ordinals[i - 1]) {
      return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
    }
  }
  if (selection->resource_count == resource_count) {
    *out_resource_count = 0;
    return AMDF_STATUS_OK;
  }
  if ((family->user_queue_capabilities &
       AMDF_USER_QUEUE_CAPABILITY_EXECUTION_RESOURCE_SELECTION) == 0 ||
      (required_capabilities &
       AMDF_USER_QUEUE_CAPABILITY_COOPERATIVE_DISPATCH) != 0) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  for (uint32_t group = 0; group < geometry->group_count; ++group) {
    uint32_t selected_count = 0;
    for (uint32_t i = 0; i < selection->resource_count; ++i) {
      selected_count +=
          selection->resource_ordinals[i] % geometry->group_count == group;
    }
    if (selected_count < geometry->minimum_selected_resources_per_group) {
      return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
    }
  }
  *out_resource_count = selection->resource_count;
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL amdf_gpu_user_queue_create(
    amdf_device_t* device, const amdf_gpu_user_queue_create_info_t* create_info,
    amdf_user_queue_t** out_queue,
    amdf_gpu_user_queue_create_result_t* out_result) {
  amdf_gpu_user_queue_create_result_t ignored;
  amdf_gpu_user_queue_create_result_t* result =
      out_result ? out_result : &ignored;
  *result = (amdf_gpu_user_queue_create_result_t){
      .failed_step = AMDF_GPU_USER_QUEUE_CREATE_STEP_VALIDATE,
  };
  if (out_queue == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  if (!amdf_device_is_engine(device, AMDF_ENGINE_KIND_GPU)) {
    return device == NULL
               ? amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT)
               : amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  amdf_status_t status = amdf_structure_validate_header(
      create_info, AMDF_STRUCTURE_TYPE_GPU_USER_QUEUE_CREATE_INFO,
      (uint32_t)sizeof(amdf_gpu_user_queue_create_info_t));
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  amdf_gpu_user_queue_extensions_t extensions = {0};
  status = amdf_gpu_user_queue_parse_extensions(create_info->next, &extensions);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  const amdf_gpu_aql_scratch_service_info_t* scratch_service =
      extensions.scratch_service;
  if ((create_info->flags & ~(amdf_gpu_user_queue_flags_t)
                                AMDF_GPU_USER_QUEUE_FLAG_DISPATCH_TIMESTAMPS) !=
          0 ||
      create_info->placement > AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL ||
      (create_info->priority != AMDF_QUEUE_PRIORITY_LOW &&
       create_info->priority != AMDF_QUEUE_PRIORITY_NORMAL &&
       create_info->priority != AMDF_QUEUE_PRIORITY_HIGH) ||
      (create_info->producer_mode != AMDF_QUEUE_PRODUCER_MODE_SINGLE &&
       create_info->producer_mode != AMDF_QUEUE_PRODUCER_MODE_MULTI)) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }

  amdf_queue_family_info_t family_info = {
      .type = AMDF_STRUCTURE_TYPE_QUEUE_FAMILY_INFO,
      .structure_size = sizeof(family_info),
  };
  status = amdf_endpoint_query_queue_family_info(
      device->endpoint, create_info->queue_family_ordinal, &family_info);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  if ((family_info.command_type != AMDF_QUEUE_COMMAND_TYPE_GPU_PM4 &&
       family_info.command_type != AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA &&
       family_info.command_type != AMDF_QUEUE_COMMAND_TYPE_GPU_AQL) ||
      (family_info.publication_modes & AMDF_QUEUE_PUBLICATION_MODE_USER) == 0) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  amdf_queue_family_placement_info_t placement_info = {
      .type = AMDF_STRUCTURE_TYPE_QUEUE_FAMILY_PLACEMENT_INFO,
      .structure_size = sizeof(placement_info),
  };
  status = amdf_device_query_queue_family_placement_info(
      device, create_info->queue_family_ordinal, &placement_info);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  if ((create_info->required_capabilities &
       ~family_info.user_queue_capabilities) != 0 ||
      (create_info->placement != AMDF_QUEUE_PLACEMENT_DEFAULT &&
       (placement_info.placement_capabilities &
        (1u << create_info->placement)) == 0) ||
      (family_info.producer_modes & (1u << create_info->producer_mode)) == 0 ||
      (family_info.priority_capabilities & (1u << create_info->priority)) ==
          0) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  const bool dispatch_timestamps =
      (create_info->flags & AMDF_GPU_USER_QUEUE_FLAG_DISPATCH_TIMESTAMPS) != 0;
  if (dispatch_timestamps &&
      (family_info.command_type != AMDF_QUEUE_COMMAND_TYPE_GPU_AQL ||
       (family_info.format_features &
        AMDF_GPU_AQL_FORMAT_FEATURE_DISPATCH_TIMESTAMPS) == 0)) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  if (scratch_service != NULL &&
      (family_info.command_type != AMDF_QUEUE_COMMAND_TYPE_GPU_AQL ||
       (family_info.format_features &
        AMDF_GPU_AQL_FORMAT_FEATURE_SCRATCH_SERVICE) == 0)) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  amdf_gpu_event_info_t inactive_event = {
      .type = AMDF_STRUCTURE_TYPE_GPU_EVENT_INFO,
      .structure_size = sizeof(inactive_event),
  };
  if (scratch_service != NULL && scratch_service->event != NULL) {
    if (amdf_gpu_event_get_device(scratch_service->event) != device) {
      return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
    }
    status = amdf_gpu_event_query_info(scratch_service->event, &inactive_event);
    if (!amdf_status_is_ok(status)) {
      return status;
    }
  }
  if (create_info->ring_byte_length != 0 &&
      ((create_info->ring_byte_length & (create_info->ring_byte_length - 1)) !=
           0 ||
       create_info->ring_byte_length < family_info.minimum_ring_byte_length ||
       create_info->ring_byte_length > family_info.maximum_ring_byte_length ||
       create_info->ring_byte_length % family_info.ring_byte_length_alignment !=
           0)) {
    return amdf_make_api_status(AMDF_STATUS_CODE_OUT_OF_RANGE);
  }

  uint32_t resource_count = 0;
  status = amdf_gpu_user_queue_validate_selection(
      device, &family_info, create_info->required_capabilities,
      extensions.selection, &resource_count);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  amdf_gpu_umd_queue_scratch_t scratch = {0};
  status = amdf_gpu_user_queue_validate_scratch(
      device, family_info.roles, &create_info->scratch, &scratch);
  if (!amdf_status_is_ok(status)) {
    return status;
  }

  const amdf_gpu_device_info_t* device_info = amdf_gpu_device_get_info(device);
  const amdf_user_queue_info_t info = {
      .type = AMDF_STRUCTURE_TYPE_USER_QUEUE_INFO,
      .structure_size = sizeof(info),
      .device_id = device_info->id,
      .reset_epoch = device_info->reset_epoch,
      .queue_family_ordinal = family_info.ordinal,
      .command_type = family_info.command_type,
      .format_version = family_info.format_version,
      .format_features = family_info.format_features,
      .producer_mode = create_info->producer_mode,
      .priority = create_info->priority,
      .roles = family_info.roles,
      .metadata = family_info.metadata,
  };
  const amdf_gpu_umd_user_queue_create_info_t umd_create_info = {
      .command_type = family_info.command_type,
      .format_version = family_info.format_version,
      .priority = create_info->priority,
      .placement = create_info->placement,
      .producer_mode = create_info->producer_mode,
      .dispatch_timestamps = dispatch_timestamps,
      .scratch_service = scratch_service != NULL,
      .inactive_event = inactive_event,
      .required_capabilities = create_info->required_capabilities,
      .roles = family_info.roles,
      .ring_byte_length = create_info->ring_byte_length,
      .scratch = scratch,
      .resource_count = resource_count,
      .resource_ordinals =
          resource_count != 0 ? extensions.selection->resource_ordinals : NULL,
  };
  const amdf_allocator_t host_allocator = amdf_device_host_allocator(device);
  amdf_gpu_user_queue_t* queue = NULL;
  result->failed_step = AMDF_GPU_USER_QUEUE_CREATE_STEP_ALLOCATE_METADATA;
  status = amdf_calloc(host_allocator, sizeof(*queue),
                       amdf_alignof(amdf_gpu_user_queue_t), (void**)&queue);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  result->failed_step = AMDF_GPU_USER_QUEUE_CREATE_STEP_REGISTER;
  status = amdf_user_queue_initialize(&queue->base, &amdf_gpu_user_queue_vtable,
                                      device, &info);
  queue->umd_api = amdf_gpu_device_get_umd_api(device);
  amdf_gpu_umd_user_queue_result_t native;
  if (amdf_status_is_ok(status)) {
    status = queue->umd_api->user_queue_create(amdf_gpu_device_get_umd(device),
                                               &umd_create_info, &queue->umd,
                                               &native, result);
  }
  if (amdf_status_is_ok(status)) {
    queue->base.info.queue_id = native.queue_id;
    queue->base.info.capabilities = native.capabilities;
    queue->base.info.placement = native.placement;
    queue->base.info.ring_byte_length = native.ring_byte_length;
    queue->base.info.metadata_ring_byte_length =
        native.metadata_ring_byte_length;
    *out_queue = &queue->base;
  } else {
    if (queue->base.device != NULL) {
      amdf_user_queue_deinitialize(&queue->base);
    }
    amdf_free(host_allocator, queue);
  }
  return status;
}

amdf_status_t AMDF_CALL
amdf_gpu_user_queue_query_scratch(amdf_user_queue_t* base_queue,
                                  amdf_gpu_aql_scratch_request_t* out_request) {
  if (base_queue == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  if (base_queue->vtable != &amdf_gpu_user_queue_vtable) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  amdf_status_t status = amdf_structure_validate_output(
      out_request, AMDF_STRUCTURE_TYPE_GPU_AQL_SCRATCH_REQUEST,
      offsetof(amdf_gpu_aql_scratch_request_t, host_notification_address));
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  amdf_gpu_aql_scratch_request_t request = {0};
  amdf_gpu_user_queue_t* queue = (amdf_gpu_user_queue_t*)base_queue;
  status = queue->umd_api->user_queue_query_scratch(queue->umd, &request);
  if (amdf_status_is_ok(status)) {
    request.type = out_request->type;
    request.structure_size = out_request->structure_size;
    request.next = out_request->next;
    const size_t copy_size = request.structure_size >= sizeof(request)
                                 ? sizeof(request)
                                 : offsetof(amdf_gpu_aql_scratch_request_t,
                                            host_notification_address);
    memcpy(out_request, &request, copy_size);
  }
  return status;
}

amdf_status_t AMDF_CALL amdf_gpu_user_queue_resume_scratch(
    amdf_user_queue_t* base_queue, const amdf_gpu_queue_scratch_t* scratch) {
  if (base_queue == NULL || scratch == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  if (base_queue->vtable != &amdf_gpu_user_queue_vtable) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  amdf_gpu_umd_queue_scratch_t umd_scratch = {0};
  const amdf_status_t status = amdf_gpu_user_queue_validate_scratch(
      base_queue->device, base_queue->info.roles, scratch, &umd_scratch);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  amdf_gpu_user_queue_t* queue = (amdf_gpu_user_queue_t*)base_queue;
  return queue->umd_api->user_queue_resume_scratch(queue->umd, &umd_scratch);
}

amdf_status_t AMDF_CALL
amdf_gpu_user_queue_trim_scratch(amdf_user_queue_t* base_queue) {
  if (base_queue == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  if (base_queue->vtable != &amdf_gpu_user_queue_vtable) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  amdf_gpu_user_queue_t* queue = (amdf_gpu_user_queue_t*)base_queue;
  return queue->umd_api->user_queue_trim_scratch(queue->umd);
}

amdf_status_t AMDF_CALL amdf_gpu_user_queue_set_dispatch_timestamps(
    amdf_user_queue_t* base_queue, uint32_t enabled) {
  if (base_queue == NULL || enabled > 1) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  if (base_queue->vtable != &amdf_gpu_user_queue_vtable ||
      base_queue->info.command_type != AMDF_QUEUE_COMMAND_TYPE_GPU_AQL ||
      (base_queue->info.format_features &
       AMDF_GPU_AQL_FORMAT_FEATURE_DISPATCH_TIMESTAMPS) == 0) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  amdf_gpu_user_queue_t* queue = (amdf_gpu_user_queue_t*)base_queue;
  return queue->umd_api->user_queue_set_dispatch_timestamps(queue->umd,
                                                            enabled != 0);
}
