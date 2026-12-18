// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/xdna/device.h"

#include "iree/async/notification.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/hal/driver/amd/fabric/fabric.h"
#include "iree/hal/driver/amd/fabric/memory_backend.h"
#include "iree/hal/driver/amd/xdna/command_arena.h"
#include "iree/hal/driver/amd/xdna/command_buffer.h"
#include "iree/hal/driver/amd/xdna/executable.h"
#include "iree/hal/driver/amd/xdna/queue.h"
#include "iree/hal/driver/amd/xdna/semaphore.h"
#include "iree/hal/utils/device_spec_builder.h"
#include "iree/hal/utils/file_registry.h"

typedef struct iree_hal_amd_xdna_device_t {
  // HAL resource header.
  iree_hal_resource_t resource;
  // Allocator owning this wrapper and its children.
  iree_allocator_t host_allocator;
  // Native owner, transferred only after complete construction.
  iree_hal_amd_xdna_context_t* context;
  // Context-private instruction storage shared by every executable.
  iree_hal_amd_xdna_command_arena_t* command_arena;
  // Retained shared proactor runner entry.
  iree_async_proactor_pool_entry_t* proactor_entry;
  // Cached immutable device facts.
  iree_hal_device_spec_t* spec;
  // Device-owned canonical family identity.
  iree_hal_queue_family_t family;
  // Owned provisioned execution queue.
  iree_hal_queue_t* queue;
  // Owned facade for prepared ordinary native allocations.
  iree_hal_allocator_t* allocator;
  // Device-owned resources shared by pools over the native memory domain.
  struct {
    // Capacity-change notification driven by the device proactor.
    iree_async_notification_t* notification;
    // Shared node-local native allocation owner, independent of queue lifetime.
    iree_hal_amd_fabric_allocation_queue_t* allocation_queue;
    // Native requirements for the single XDNA execution family.
    iree_hal_amd_fabric_memory_family_t family;
    // Borrowed system backing shared with other native fabric consumers.
    iree_hal_amd_fabric_memory_storage_t storage;
    // Borrowed factory view over the device's native and progress owners.
    iree_hal_amd_fabric_memory_backend_t backend;
  } memory;
  // Group-assigned topology; the queue retains its frontier tracker.
  iree_hal_device_topology_info_t topology;
} iree_hal_amd_xdna_device_t;

static const iree_hal_device_vtable_t iree_hal_amd_xdna_device_vtable;

static iree_status_t iree_hal_amd_xdna_device_build_spec(
    iree_hal_amd_xdna_context_t* context, iree_string_view_t display_name,
    iree_allocator_t host_allocator, iree_hal_device_spec_t** out_spec) {
  iree_hal_physical_device_spec_t physical = {
      .partition_count = 1,
      .physical_device_affinity = 1,
  };
  IREE_RETURN_IF_ERROR(iree_hal_amd_fabric_query_physical_device_identity(
      context->api, context->endpoint, display_name, &physical.identity));
  if (context->host_numa_node != UINT32_MAX) {
    physical.identity.numa.node_id = context->host_numa_node;
    physical.identity.flags |= IREE_HAL_PHYSICAL_DEVICE_IDENTITY_FLAG_NUMA_NODE;
  }
  const iree_hal_device_identity_spec_t identity = {
      .logical_device_id = IREE_SV("xdna"),
      .display_name = display_name,
      .driver_id = IREE_SV("xdna"),
      .backend_id = IREE_SV("libamdf"),
      .vendor_name = IREE_SV("AMD"),
      .vendor_id = physical.identity.vendor_id,
      .device_id = physical.identity.device_id,
      .revision_id = physical.identity.revision_id,
      .physical_device_count = 1,
      .physical_devices = &physical,
  };
  const iree_hal_queue_priority_t priority = IREE_HAL_QUEUE_PRIORITY_NORMAL;
  const iree_hal_queue_family_spec_t family = {
      .name = IREE_SV("xdna"),
      .provisioned_queue_count = 1,
      .maximum_queue_count = 1,
      .priority_count = 1,
      .priorities = &priority,
      .physical_device_affinity = 1,
      .role_flags = IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH |
                    IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER,
  };
  const iree_hal_device_queue_spec_t queues = {
      .family_count = 1,
      .families = &family,
  };
  const iree_hal_device_dispatch_spec_t dispatch = {
      .launch =
          {
              .maximum_workgroup_invocations = 1,
              .maximum_workgroup_size = {1, 1, 1},
              .maximum_workgroup_count = {1, 1, 1},
          },
  };
  // Both image formats name the logical columns and physical rows available
  // to this context. Transactions also identify the endpoint configuration ABI.
  const char* target_id = context->device_info.instruction.format.format ==
                                  AMDF_XDNA_BINARY_FORMAT_CONTROLLER
                              ? "amd.xdna.aie4"
                              : context->endpoint_info.target_id;
  static const char column_suffix[] = "+column-programs";
  char target_key[AMDF_XDNA_TARGET_ID_CAPACITY + sizeof(":65535x65535") +
                  sizeof(column_suffix) - 2];
  iree_snprintf(target_key, sizeof(target_key), "%s:%ux%u", target_id,
                (unsigned)context->target.context.column_count,
                (unsigned)context->target.context.row_count);
  const iree_hal_executable_target_t target = {
      .family = IREE_SV("xdna"),
      .target_key = iree_make_cstring_view(target_key),
      .kind = IREE_HAL_EXECUTABLE_TARGET_KIND_EXACT,
      .physical_device_affinity = 1,
  };
  iree_hal_device_spec_builder_t builder;
  iree_hal_device_spec_builder_initialize(host_allocator, &builder);
  iree_status_t status =
      iree_hal_device_spec_builder_set_identity(&builder, &identity);
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_spec_builder_set_queues(&builder, &queues);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_spec_builder_set_dispatch(&builder, &dispatch);
  }
  if (iree_status_is_ok(status)) {
    status =
        iree_hal_device_spec_builder_add_executable_target(&builder, &target);
  }
  if (iree_status_is_ok(status) && context->target.supports_controller_groups &&
      context->target.context.column_count > 1) {
    // The baseline key remains selectable by AOT programs and older JITs.
    // A compiler that understands both profiles prefers parallel setup.
    memcpy(target_key + target.target_key.size, column_suffix,
           sizeof(column_suffix));
    iree_hal_executable_target_t parallel = target;
    parallel.target_key.size += sizeof(column_suffix) - 1;
    parallel.priority = target.priority + 1;
    status =
        iree_hal_device_spec_builder_add_executable_target(&builder, &parallel);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_spec_builder_finalize(&builder, out_spec);
  }
  iree_hal_device_spec_builder_deinitialize(&builder);
  return status;
}

// Queries group progress without registering a waiter or touching the device.
static bool iree_hal_amd_xdna_device_query_pool_epoch(void* user_data,
                                                      iree_async_axis_t axis,
                                                      uint64_t epoch) {
  iree_hal_amd_xdna_device_t* device = user_data;
  return device->topology.frontier.tracker &&
         iree_async_frontier_tracker_query_epoch(
             device->topology.frontier.tracker, axis, epoch);
}

// Runs on the final releasing thread after queue callbacks and workers join.
static void iree_hal_amd_xdna_device_free(iree_hal_amd_xdna_device_t* device) {
  iree_hal_queue_t* queue = device->queue;
  device->queue = NULL;
  iree_hal_queue_release(queue);
  if (device->context->result_buffer_retained) {
    return;
  }
  iree_hal_allocator_release(device->allocator);
  iree_hal_amd_xdna_command_arena_free(device->command_arena);
  iree_hal_amd_fabric_allocation_queue_drain(device->memory.allocation_queue);
  iree_hal_amd_fabric_release_allocation_queue(device->context->fabric,
                                               device->memory.allocation_queue);
  iree_async_notification_release(device->memory.notification);
  iree_hal_device_spec_release(device->spec);
  iree_hal_amd_xdna_context_free(device->context);
  iree_async_proactor_pool_entry_release(device->proactor_entry);
  iree_allocator_free(device->host_allocator, device);
}

static void iree_hal_amd_xdna_device_destroy(iree_hal_device_t* base) {
  iree_hal_amd_xdna_device_t* device = (iree_hal_amd_xdna_device_t*)base;
  if (device->queue &&
      iree_atomic_ref_count_load(&device->queue->resource.ref_count) != 1) {
    iree_hal_amd_xdna_context_report(
        device->context, amdf_make_api_status(AMDF_STATUS_CODE_BUSY),
        "XDNA device released with live queue users; retaining native "
        "ownership");
    return;
  }
  iree_hal_amd_fabric_allocation_queue_drain(device->memory.allocation_queue);
  if (iree_hal_amd_xdna_queue_shutdown(device->queue)) {
    iree_hal_amd_xdna_device_free(device);
  }
}

iree_status_t iree_hal_amd_xdna_device_create(
    iree_hal_amd_xdna_context_t* context, iree_string_view_t display_name,
    const iree_hal_device_create_params_t* create_params,
    iree_allocator_t host_allocator, iree_hal_device_t** out_device) {
  *out_device = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_device_create_params_verify_runtime_features(
      create_params, IREE_HAL_DEVICE_RUNTIME_FEATURE_FLAG_NONE));
  iree_hal_amd_xdna_device_t* device = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*device), (void**)&device));
  iree_hal_resource_initialize(&iree_hal_amd_xdna_device_vtable,
                               &device->resource);
  device->host_allocator = host_allocator;
  iree_status_t status = iree_hal_amd_xdna_device_build_spec(
      context, display_name, host_allocator, &device->spec);
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_fabric_acquire_proactor(
        create_params->proactor_pool, &context->endpoint_id, display_name,
        IREE_HAL_AMD_FABRIC_PROACTOR_PLACEMENT_ENDPOINT_LOCALITY,
        context->host_numa_node, &device->proactor_entry);
  }
  if (iree_status_is_ok(status)) {
    status = iree_async_notification_create(
        iree_async_proactor_pool_entry_proactor(device->proactor_entry),
        IREE_ASYNC_NOTIFICATION_FLAG_NONE, &device->memory.notification);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_fabric_acquire_allocation_queue(
        context->fabric, &context->endpoint_id,
        iree_async_proactor_pool_entry_node_id(device->proactor_entry),
        &device->memory.allocation_queue);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_xdna_allocator_create(context, host_allocator,
                                                &device->allocator);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_xdna_command_arena_allocate(context, host_allocator,
                                                      &device->command_arena);
  }
  if (iree_status_is_ok(status)) {
    iree_hal_queue_family_initialize(
        (iree_hal_device_t*)device, 0,
        &iree_hal_device_spec_queues(device->spec)->families[0],
        &device->family);
    status = iree_hal_amd_xdna_queue_create(
        &device->family, context,
        iree_async_proactor_pool_entry_proactor(device->proactor_entry),
        host_allocator, &device->queue);
  }
  if (iree_status_is_ok(status)) {
    static const iree_hal_amd_fabric_memory_binding_t bindings[] = {
        {.type = IREE_HAL_BUFFER_INTERFACE_XDNA_SHIM_DMA,
         .address_kind = AMDF_MEMORY_ADDRESS_XDNA_DMA},
    };
    device->memory.family = (iree_hal_amd_fabric_memory_family_t){
        .queue_family_ordinal = context->queue_family_ordinal,
        .supported_usage =
            IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_DISPATCH,
        .minimum_access = context->data_source.capabilities.guaranteed_access,
        .host_usage = IREE_HAL_BUFFER_USAGE_TRANSFER,
        .program_site_kind = AMDF_MEMORY_SITE_KIND_DEVICE,
        .binding_count = IREE_ARRAYSIZE(bindings),
        .bindings = bindings,
    };
    device->memory.storage = (iree_hal_amd_fabric_memory_storage_t){
        .scope = context->data_source.scope,
        .memory_type =
            IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
        .minimum_access = context->data_source.capabilities.guaranteed_access,
    };
    const iree_hal_amd_fabric_memory_backend_options_t memory_options = {
        .trace_device_domain = "amd-xdna",
        .trace_device_ordinal = context->device_ordinal,
        .api = context->api,
        .instance = context->fabric->instance,
        .device = context->device,
        .io_proactor =
            iree_async_proactor_pool_entry_proactor(device->proactor_entry),
        .address_domain_ordinal = context->data_source.capabilities
                                      .device_address.address_domain_ordinal,
        .storage_count = 1,
        .storage = &device->memory.storage,
        .event_sink = context->event_sink,
        .families = &device->memory.family,
    };
    iree_hal_amd_fabric_memory_backend_initialize(
        (iree_hal_device_t*)device, &memory_options,
        device->memory.notification, device->memory.allocation_queue,
        (iree_hal_pool_epoch_query_t){
            .fn = iree_hal_amd_xdna_device_query_pool_epoch,
            .user_data = device,
        },
        &device->memory.backend);
    device->context = context;
    *out_device = (iree_hal_device_t*)device;
  } else {
    iree_hal_queue_release(device->queue);
    iree_hal_amd_xdna_command_arena_free(device->command_arena);
    iree_hal_allocator_release(device->allocator);
    iree_hal_amd_fabric_release_allocation_queue(
        context->fabric, device->memory.allocation_queue);
    iree_async_notification_release(device->memory.notification);
    iree_hal_device_spec_release(device->spec);
    iree_async_proactor_pool_entry_release(device->proactor_entry);
    iree_allocator_free(host_allocator, device);
  }
  return status;
}

static iree_string_view_t iree_hal_amd_xdna_device_id(
    iree_hal_device_t* device) {
  return IREE_SV("xdna");
}

static iree_allocator_t iree_hal_amd_xdna_device_host_allocator(
    iree_hal_device_t* device) {
  return ((iree_hal_amd_xdna_device_t*)device)->host_allocator;
}

static iree_hal_allocator_t* iree_hal_amd_xdna_device_device_allocator(
    iree_hal_device_t* device) {
  return ((iree_hal_amd_xdna_device_t*)device)->allocator;
}

static void iree_hal_amd_xdna_device_replace_channel_provider(
    iree_hal_device_t* device, iree_hal_channel_provider_t* provider) {}

static iree_status_t iree_hal_amd_xdna_device_trim(iree_hal_device_t* device) {
  iree_hal_amd_xdna_queue_trim(((iree_hal_amd_xdna_device_t*)device)->queue);
  return iree_ok_status();
}

static const iree_hal_device_spec_t* iree_hal_amd_xdna_device_device_spec(
    iree_hal_device_t* device) {
  return ((iree_hal_amd_xdna_device_t*)device)->spec;
}

static const iree_hal_queue_family_t* iree_hal_amd_xdna_device_queue_family(
    iree_hal_device_t* device, iree_hal_queue_family_ordinal_t ordinal) {
  return ordinal == 0 ? &((iree_hal_amd_xdna_device_t*)device)->family : NULL;
}

static iree_hal_queue_t* iree_hal_amd_xdna_device_queue(
    iree_hal_device_t* device, iree_hal_queue_family_ordinal_t family,
    iree_hal_queue_ordinal_t ordinal) {
  return family == 0 && ordinal == 0
             ? ((iree_hal_amd_xdna_device_t*)device)->queue
             : NULL;
}

static const iree_hal_device_topology_info_t*
iree_hal_amd_xdna_device_topology_info(iree_hal_device_t* device) {
  return &((iree_hal_amd_xdna_device_t*)device)->topology;
}

static const iree_hal_memory_backend_t* iree_hal_amd_xdna_device_memory_backend(
    iree_hal_device_t* base) {
  iree_hal_amd_xdna_device_t* device = (iree_hal_amd_xdna_device_t*)base;
  return &device->memory.backend.base;
}

static iree_status_t iree_hal_amd_xdna_device_refine_topology_edge(
    iree_hal_device_t* source, iree_hal_device_t* target,
    iree_hal_topology_edge_t* edge) {
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_xdna_device_assign_topology_info(
    iree_hal_device_t* base, const iree_hal_device_topology_info_t* topology) {
  iree_hal_amd_xdna_device_t* device = (iree_hal_amd_xdna_device_t*)base;
  IREE_RETURN_IF_ERROR(iree_hal_amd_xdna_queue_assign_frontier(
      device->queue, topology ? topology->frontier.tracker : NULL,
      topology ? topology->frontier.base_axis : 0));
  device->topology =
      topology ? *topology : (iree_hal_device_topology_info_t){0};
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_xdna_device_load_executable(
    iree_hal_device_t* base, const iree_hal_queue_family_t* family,
    const iree_hal_executable_target_t* target,
    const iree_hal_executable_load_params_t* params,
    iree_hal_executable_t** out_executable) {
  iree_hal_amd_xdna_device_t* device = (iree_hal_amd_xdna_device_t*)base;
  return iree_hal_amd_xdna_executable_create(
      family, device->context, device->command_arena, params,
      device->host_allocator, out_executable);
}

static iree_status_t iree_hal_amd_xdna_device_create_semaphore(
    iree_hal_device_t* base, iree_hal_queue_family_affinity_t affinity,
    uint64_t initial_value, iree_hal_semaphore_flags_t flags,
    iree_hal_semaphore_t** out_semaphore) {
  iree_hal_amd_xdna_device_t* device = (iree_hal_amd_xdna_device_t*)base;
  return iree_hal_amd_xdna_semaphore_create(
      base, iree_async_proactor_pool_entry_proactor(device->proactor_entry),
      (iree_hal_amd_xdna_semaphore_epoch_wait_t){
          .queue = device->queue,
          .fn = iree_hal_amd_xdna_queue_try_wait_epoch,
      },
      affinity, initial_value, flags, device->host_allocator, out_semaphore);
}

static iree_hal_semaphore_compatibility_t
iree_hal_amd_xdna_device_query_semaphore_compatibility(
    iree_hal_device_t* device, iree_hal_semaphore_t* semaphore) {
  return iree_hal_amd_xdna_semaphore_is_local(semaphore, device)
             ? IREE_HAL_SEMAPHORE_COMPATIBILITY_ALL
             : IREE_HAL_SEMAPHORE_COMPATIBILITY_HOST_ONLY;
}

static iree_status_t iree_hal_amd_xdna_device_acquire_queue(
    iree_hal_device_t* device, const iree_hal_queue_family_t* queue_family,
    const iree_hal_queue_params_t* params, iree_hal_queue_acquire_flags_t flags,
    iree_hal_queue_t** out_queue) {
  (void)flags;
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "XDNA device does not support acquire_queue");
}

static iree_status_t iree_hal_amd_xdna_device_sample_observation(
    iree_hal_device_t* device,
    iree_hal_device_observation_flags_t requested_flags,
    iree_hal_device_observation_t* out_observation) {
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "XDNA device does not support sample_observation");
}

static iree_status_t iree_hal_amd_xdna_device_create_channel(
    iree_hal_device_t* device,
    iree_hal_queue_family_affinity_t queue_family_affinity,
    iree_hal_channel_params_t params, iree_hal_channel_t** out_channel) {
  return iree_make_status(IREE_STATUS_UNAVAILABLE,
                          "XDNA device does not support create_channel");
}

static iree_status_t iree_hal_amd_xdna_device_create_command_buffer(
    iree_hal_device_t* device, const iree_hal_queue_family_t* queue_family,
    iree_hal_command_buffer_mode_t mode,
    iree_hal_command_category_t command_categories,
    iree_host_size_t binding_capacity,
    iree_hal_command_buffer_t** out_command_buffer) {
  return iree_hal_amd_xdna_command_buffer_create(
      queue_family, mode, command_categories, binding_capacity,
      iree_hal_amd_xdna_queue_maximum_command_count(
          ((iree_hal_amd_xdna_device_t*)device)->queue),
      ((iree_hal_amd_xdna_device_t*)device)->host_allocator,
      out_command_buffer);
}

static iree_status_t iree_hal_amd_xdna_device_import_file(
    iree_hal_device_t* base, iree_hal_pool_t* pool,
    iree_hal_queue_family_affinity_t queue_family_affinity,
    iree_hal_memory_access_t access, iree_io_file_handle_t* handle,
    iree_hal_external_file_flags_t flags, iree_hal_file_t** out_file) {
  iree_hal_amd_xdna_device_t* device = (iree_hal_amd_xdna_device_t*)base;
  return iree_hal_file_from_handle(
      pool, access, handle,
      iree_async_proactor_pool_entry_proactor(device->proactor_entry),
      device->host_allocator, out_file);
}

static iree_status_t iree_hal_amd_xdna_device_profiling_begin(
    iree_hal_device_t* device,
    const iree_hal_device_profiling_options_t* options,
    iree_hal_profile_session_id_t session_id) {
  iree_hal_amd_xdna_device_t* self = (void*)device;
  return iree_hal_amd_xdna_queue_profiling_begin(
      self->queue, self->topology.topology ? self->topology.topology_index : 0,
      self->command_arena, options, session_id);
}

static iree_status_t iree_hal_amd_xdna_device_profiling_flush(
    iree_hal_device_t* device) {
  return iree_hal_amd_xdna_queue_profiling_flush(
      ((iree_hal_amd_xdna_device_t*)device)->queue);
}

static iree_status_t iree_hal_amd_xdna_device_profiling_end(
    iree_hal_device_t* device) {
  return iree_hal_amd_xdna_queue_profiling_end(
      ((iree_hal_amd_xdna_device_t*)device)->queue);
}

static const iree_hal_device_vtable_t iree_hal_amd_xdna_device_vtable = {
    .destroy = iree_hal_amd_xdna_device_destroy,
    .id = iree_hal_amd_xdna_device_id,
    .host_allocator = iree_hal_amd_xdna_device_host_allocator,
    .device_allocator = iree_hal_amd_xdna_device_device_allocator,
    .replace_channel_provider =
        iree_hal_amd_xdna_device_replace_channel_provider,
    .trim = iree_hal_amd_xdna_device_trim,
    .device_spec = iree_hal_amd_xdna_device_device_spec,
    .queue_family = iree_hal_amd_xdna_device_queue_family,
    .queue = iree_hal_amd_xdna_device_queue,
    .acquire_queue = iree_hal_amd_xdna_device_acquire_queue,
    .sample_observation = iree_hal_amd_xdna_device_sample_observation,
    .topology_info = iree_hal_amd_xdna_device_topology_info,
    .memory_backend = iree_hal_amd_xdna_device_memory_backend,
    .refine_topology_edge = iree_hal_amd_xdna_device_refine_topology_edge,
    .assign_topology_info = iree_hal_amd_xdna_device_assign_topology_info,
    .create_channel = iree_hal_amd_xdna_device_create_channel,
    .create_command_buffer = iree_hal_amd_xdna_device_create_command_buffer,
    .load_executable = iree_hal_amd_xdna_device_load_executable,
    .import_file = iree_hal_amd_xdna_device_import_file,
    .create_semaphore = iree_hal_amd_xdna_device_create_semaphore,
    .query_semaphore_compatibility =
        iree_hal_amd_xdna_device_query_semaphore_compatibility,
    .profiling_begin = iree_hal_amd_xdna_device_profiling_begin,
    .profiling_flush = iree_hal_amd_xdna_device_profiling_flush,
    .profiling_end = iree_hal_amd_xdna_device_profiling_end,
};
