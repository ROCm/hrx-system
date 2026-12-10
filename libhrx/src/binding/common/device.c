// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/device.h"

#include <string.h>

#include "common/hrx_bridge.h"
#include "common/init.h"
#include "common/mem_pool.h"

//===----------------------------------------------------------------------===//
// Device management
//===----------------------------------------------------------------------===//

iree_status_t iree_hal_streaming_device_count(iree_host_size_t* out_count) {
  IREE_ASSERT_ARGUMENT(out_count);
  iree_hal_streaming_device_registry_t* device_registry =
      iree_hal_streaming_device_registry();
  if (!device_registry) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "HAL stream layer not initialized");
  }

  *out_count = device_registry->device_count;
  return iree_ok_status();
}

iree_status_t iree_hal_streaming_device_select_primary_queue(
    iree_hal_streaming_device_t* device, iree_hal_queue_t** out_queue) {
  IREE_ASSERT_ARGUMENT(device);
  IREE_ASSERT_ARGUMENT(out_queue);

  const iree_hal_queue_family_role_flags_t required_roles =
      IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER |
      IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH;
  const iree_hal_device_queue_spec_t* queue_spec =
      iree_hal_device_spec_queues(iree_hal_device_spec(device->hal_device));
  for (iree_host_size_t family_ordinal = 0;
       queue_spec && family_ordinal < queue_spec->family_count;
       ++family_ordinal) {
    const iree_hal_queue_family_spec_t* family_spec =
        &queue_spec->families[family_ordinal];
    if (family_spec->provisioned_queue_count == 0 ||
        !iree_all_bits_set(family_spec->role_flags, required_roles)) {
      continue;
    }
    iree_hal_queue_t* queue = iree_hal_device_queue(
        device->hal_device, (iree_hal_queue_family_ordinal_t)family_ordinal,
        /*queue_ordinal=*/0);
    if (IREE_UNLIKELY(!queue)) {
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "device advertises provisioned queue family %" PRIhsz
          " but the queue is unavailable",
          family_ordinal);
    }
    *out_queue = queue;
    return iree_ok_status();
  }
  return iree_make_status(
      IREE_STATUS_FAILED_PRECONDITION,
      "device has no provisioned transfer-and-dispatch queue");
}

iree_status_t iree_hal_streaming_device_acquire_primary_queue(
    iree_hal_streaming_device_t* device, iree_hal_queue_t** out_queue) {
  iree_hal_queue_t* provisioned_queue = device->primary_queue;
  if (!provisioned_queue) {
    IREE_RETURN_IF_ERROR(iree_hal_streaming_device_select_primary_queue(
        device, &provisioned_queue));
  }
  iree_hal_queue_retain(provisioned_queue);
  *out_queue = provisioned_queue;
  return iree_ok_status();
}

iree_status_t iree_hal_streaming_device_initialize_queue_pool(
    iree_hal_streaming_device_t* device, iree_allocator_t host_allocator) {
  IREE_ASSERT_ARGUMENT(device);
  IREE_ASSERT(!device->primary_queue);
  IREE_ASSERT(!device->primary_hrx_queue);
  IREE_ASSERT(!device->queue_pool);
  IREE_ASSERT(!device->transfer_queue_pool);

  iree_hal_queue_t* primary_queue = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_streaming_device_select_primary_queue(device, &primary_queue));
  const uint32_t family_ordinal =
      iree_hal_queue_family_ordinal(iree_hal_queue_family(primary_queue));
  hrx_queue_t primary_hrx_queue =
      hrx_device_get_queue(device->hrx_device, family_ordinal, 0);
  if (IREE_UNLIKELY(!primary_hrx_queue)) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "primary HAL queue has no matching provisioned HRX queue");
  }

  iree_hal_streaming_queue_pool_t* queue_pool = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_streaming_queue_pool_create(
      device->hrx_device, family_ordinal, host_allocator, &queue_pool));

  // Explicit transfer streams use the first family that transfers without
  // dispatching. Creating its pool acquires no native queue.
  iree_hal_streaming_queue_pool_t* transfer_queue_pool = NULL;
  iree_status_t status = iree_ok_status();
  const size_t family_count = hrx_device_queue_family_count(device->hrx_device);
  for (uint32_t i = 0;
       i < family_count && iree_status_is_ok(status) && !transfer_queue_pool;
       ++i) {
    hrx_queue_family_info_t info;
    status =
        HRX_CALL(hrx_device_query_queue_family(device->hrx_device, i, &info));
    if (iree_status_is_ok(status) && (info.roles & HRX_QUEUE_ROLE_TRANSFER) &&
        !(info.roles & HRX_QUEUE_ROLE_DISPATCH) &&
        info.maximum_queue_count > 0) {
      status = iree_hal_streaming_queue_pool_create(
          device->hrx_device, i, host_allocator, &transfer_queue_pool);
    }
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_streaming_queue_pool_release(queue_pool);
    return status;
  }
  device->primary_queue = primary_queue;
  device->primary_hrx_queue = primary_hrx_queue;
  device->queue_pool = queue_pool;
  device->transfer_queue_pool = transfer_queue_pool;
  return iree_ok_status();
}

static hrx_buffer_usage_t iree_hal_streaming_virtual_memory_source_family_usage(
    hrx_queue_role_flags_t roles) {
  hrx_buffer_usage_t usage = HRX_BUFFER_USAGE_NONE;
  if (roles & HRX_QUEUE_ROLE_TRANSFER) {
    usage |= HRX_BUFFER_USAGE_TRANSFER;
  }
  if (roles & HRX_QUEUE_ROLE_DISPATCH) {
    usage |= HRX_BUFFER_USAGE_DISPATCH;
  }
  return usage;
}

static iree_status_t iree_hal_streaming_device_create_virtual_memory_source(
    iree_hal_streaming_device_t* device,
    iree_hal_streaming_virtual_memory_source_kind_t kind,
    hrx_mem_pool_t* out_source) {
  *out_source = NULL;
  iree_hal_streaming_device_registry_t* registry =
      iree_hal_streaming_device_registry();
  if (!registry || !registry->group) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "device registry not initialized");
  }

  const size_t device_count = hrx_device_group_device_count(registry->group);
  size_t family_count = 0;
  for (size_t i = 0; i < device_count; ++i) {
    hrx_device_t participant = hrx_device_group_get_device(registry->group, i);
    if (!iree_host_size_checked_add(family_count,
                                    hrx_device_queue_family_count(participant),
                                    &family_count)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "virtual-memory family count overflows");
    }
  }

  hrx_pool_family_access_t* families = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc_array(registry->host_allocator, family_count,
                                  sizeof(*families), (void**)&families));

  const bool uncached =
      kind == IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_UNCACHED_DEVICE ||
      kind == IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_UNCACHED_HOST;
  const bool host_local =
      kind == IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_HOST ||
      kind == IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_UNCACHED_HOST;
  const hrx_pool_access_requirements_t requirements =
      (uncached ? HRX_POOL_ACCESS_REQUIRE_UNCACHED : 0) |
      (host_local ? HRX_POOL_ACCESS_REQUIRE_COHERENT_WITH_HOST : 0);

  iree_status_t status = iree_ok_status();
  size_t family_index = 0;
  for (size_t i = 0; i < device_count && iree_status_is_ok(status); ++i) {
    hrx_device_t participant = hrx_device_group_get_device(registry->group, i);
    const size_t participant_family_count =
        hrx_device_queue_family_count(participant);
    if (participant_family_count > UINT32_MAX) {
      status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "device queue-family count exceeds HRX ABI");
      break;
    }
    for (size_t j = 0;
         j < participant_family_count && iree_status_is_ok(status); ++j) {
      hrx_queue_family_info_t info;
      status = HRX_CALL(
          hrx_device_query_queue_family(participant, (uint32_t)j, &info));
      if (iree_status_is_ok(status)) {
        families[family_index++] = (hrx_pool_family_access_t){
            .device = participant,
            .family_ordinal = (uint32_t)j,
            .usage = iree_hal_streaming_virtual_memory_source_family_usage(
                info.roles),
            .interfaces =
                HRX_BUFFER_INTERFACE_BIT(HRX_BUFFER_INTERFACE_MAPPING_SOURCE),
            .requirements = requirements,
        };
      }
    }
  }

  hrx_accelerator_type_t device_type = HRX_ACCELERATOR_GPU;
  if (iree_status_is_ok(status)) {
    status = HRX_CALL(hrx_device_get_type(device->hrx_device, &device_type));
  }

  const hrx_pool_host_access_t host_access = {
      .access = HRX_MEMORY_ACCESS_ALL,
      .modes = HRX_MAPPING_MODE_SCOPED | HRX_MAPPING_MODE_PERSISTENT,
  };
  hrx_pool_scope_t scope = {
      .family_count = family_count,
      .families = families,
  };
  hrx_slab_pool_options_t options = {0};
  switch (kind) {
    case IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_DEVICE:
      options.trace_name = "hip-vmm-device-source";
      break;
    case IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_UNCACHED_DEVICE:
      options.trace_name = "hip-vmm-uncached-device-source";
      break;
    case IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_HOST:
      options.trace_name = "hip-vmm-host-source";
      break;
    case IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_UNCACHED_HOST:
      options.trace_name = "hip-vmm-uncached-host-source";
      break;
    case IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_COUNT:
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "invalid virtual-memory source kind");
      break;
  }
  if (host_local || (kind == IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_DEVICE &&
                     device_type == HRX_ACCELERATOR_CPU)) {
    scope.host = host_access;
  } else if (kind == IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_DEVICE) {
    options.preferences.host = host_access;
  }

  if (iree_status_is_ok(status) && !host_local &&
      device_type != HRX_ACCELERATOR_CPU) {
    iree_hal_queue_t* primary_queue = NULL;
    status =
        iree_hal_streaming_device_select_primary_queue(device, &primary_queue);
    if (iree_status_is_ok(status)) {
      const uint32_t family_ordinal =
          iree_hal_queue_family_ordinal(iree_hal_queue_family(primary_queue));
      const size_t topology_node_count =
          hrx_device_group_topology_node_count(registry->group);
      uint64_t physical_device_affinity = 0;
      for (size_t i = 0; i < topology_node_count && iree_status_is_ok(status);
           ++i) {
        hrx_topology_node_t node;
        status = HRX_CALL(
            hrx_device_group_query_topology_node(registry->group, i, &node));
        if (iree_status_is_ok(status) &&
            node.kind == HRX_TOPOLOGY_NODE_KIND_QUEUE_FAMILY &&
            node.device_ordinal == device->ordinal &&
            node.local_ordinal == family_ordinal) {
          physical_device_affinity = node.physical_device_affinity;
          break;
        }
      }
      for (size_t i = 0; i < topology_node_count && iree_status_is_ok(status);
           ++i) {
        hrx_topology_node_t node;
        status = HRX_CALL(
            hrx_device_group_query_topology_node(registry->group, i, &node));
        if (iree_status_is_ok(status) &&
            node.kind == HRX_TOPOLOGY_NODE_KIND_PHYSICAL_DEVICE &&
            node.device_ordinal == device->ordinal &&
            (node.physical_device_affinity & physical_device_affinity)) {
          options.placement.mode = HRX_POOL_PLACEMENT_PREFERRED;
          options.placement.node = node.ordinal;
          break;
        }
      }
    }
  }

  if (iree_status_is_ok(status)) {
    status = HRX_CALL(
        hrx_slab_pool_create(registry->group, scope, &options, out_source));
  }
  iree_allocator_free(registry->host_allocator, families);
  return status;
}

iree_status_t iree_hal_streaming_device_retain_virtual_memory_source(
    iree_hal_streaming_device_t* device,
    iree_hal_streaming_virtual_memory_source_kind_t kind,
    hrx_mem_pool_t* out_source) {
  IREE_ASSERT_ARGUMENT(device);
  IREE_ASSERT_ARGUMENT(out_source);
  if ((uint32_t)kind >= IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_COUNT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid virtual-memory source kind %u",
                            (uint32_t)kind);
  }

  iree_slim_mutex_lock(&device->virtual_memory_source_mutex);
  hrx_mem_pool_t source = device->virtual_memory_sources[kind];
  iree_status_t status = iree_ok_status();
  if (!source) {
    status = iree_hal_streaming_device_create_virtual_memory_source(
        device, kind, &source);
    if (iree_status_is_ok(status)) {
      device->virtual_memory_sources[kind] = source;
    }
  }
  if (iree_status_is_ok(status)) {
    hrx_mem_pool_retain(source);
  }
  iree_slim_mutex_unlock(&device->virtual_memory_source_mutex);
  if (iree_status_is_ok(status)) {
    *out_source = source;
  }
  return status;
}

// Reports a missing entry after iree_hal_streaming_device_entry returns NULL.
static iree_status_t iree_hal_streaming_device_ordinal_error(
    iree_hal_streaming_device_ordinal_t ordinal) {
  iree_hal_streaming_device_registry_t* device_registry =
      iree_hal_streaming_device_registry();
  if (!device_registry) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "HAL stream layer not initialized");
  }

  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "device ordinal %zu out of range [0, %zu)", ordinal,
                          device_registry->device_count);
}

iree_status_t iree_hal_streaming_device_name(
    iree_hal_streaming_device_ordinal_t ordinal, char* name,
    iree_host_size_t name_size) {
  IREE_ASSERT_ARGUMENT(name);
  if (name_size == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "name_size must be > 0");
  }

  iree_hal_streaming_device_t* device =
      iree_hal_streaming_device_entry(ordinal);
  if (!device) {
    return iree_hal_streaming_device_ordinal_error(ordinal);
  }

  // Calculate safe copy length: min(source_length, dest_size - 1)
  const iree_host_size_t source_len = device->info.name.size;
  const iree_host_size_t copy_len =
      source_len < (name_size - 1) ? source_len : (name_size - 1);

  // Copy the name data safely
  if (copy_len > 0) {
    memcpy(name, device->info.name.data, copy_len);
  }

  // Always null-terminate
  name[copy_len] = '\0';

  return iree_ok_status();
}

iree_status_t iree_hal_streaming_device_get_string_property(
    iree_hal_streaming_device_ordinal_t ordinal, const char* category,
    const char* key, char* value, iree_host_size_t value_size) {
  IREE_ASSERT_ARGUMENT(category);
  IREE_ASSERT_ARGUMENT(key);
  IREE_ASSERT_ARGUMENT(value);
  if (value_size == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "value_size must be > 0");
  }

  iree_hal_streaming_device_t* device =
      iree_hal_streaming_device_entry(ordinal);
  if (!device) {
    return iree_hal_streaming_device_ordinal_error(ordinal);
  }

  // The streaming layer owns the set of string-valued device properties and
  // resolves them from values cached on iree_hal_streaming_device_t during
  // device initialization. The underlying IREE HAL intentionally does not
  // expose a string-property query; callers must go through this API.
  iree_string_view_t source = iree_string_view_empty();
  if (iree_string_view_equal(iree_make_cstring_view(category),
                             IREE_SV("hal.device"))) {
    const iree_string_view_t key_sv = iree_make_cstring_view(key);
    if (iree_string_view_equal(key_sv, IREE_SV("name"))) {
      source = device->info.name;
    } else if (iree_string_view_equal(key_sv, IREE_SV("path"))) {
      source = device->info.path;
    } else if (iree_string_view_equal(key_sv, IREE_SV("architecture")) ||
               iree_string_view_equal(key_sv, IREE_SV("gcn_arch_name"))) {
      source = iree_make_cstring_view(device->gcn_arch_name);
    }
  }

  if (iree_string_view_is_empty(source)) {
    return iree_make_status(
        IREE_STATUS_NOT_FOUND,
        "unknown string device property '%s' in category '%s'", key, category);
  }

  if (source.size + 1 > value_size) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "buffer of %" PRIhsz
                            " bytes is too small for property '%s:%s' "
                            "(requires %" PRIhsz " bytes including NUL)",
                            value_size, category, key, source.size + 1);
  }
  memcpy(value, source.data, source.size);
  value[source.size] = '\0';
  return iree_ok_status();
}

iree_status_t iree_hal_streaming_device_memory_info(
    iree_hal_streaming_device_ordinal_t ordinal,
    iree_device_size_t* out_free_memory, iree_device_size_t* out_total_memory) {
  IREE_ASSERT_ARGUMENT(out_free_memory);
  IREE_ASSERT_ARGUMENT(out_total_memory);
  *out_free_memory = 0;
  *out_total_memory = 0;

  iree_hal_streaming_device_t* device =
      iree_hal_streaming_device_entry(ordinal);
  if (!device) {
    return iree_hal_streaming_device_ordinal_error(ordinal);
  }
  *out_free_memory = (iree_device_size_t)iree_atomic_load(
      &device->free_memory, iree_memory_order_relaxed);
  *out_total_memory = device->total_memory;
  return iree_ok_status();
}

iree_status_t iree_hal_streaming_device_set_primary_context_flags(
    iree_hal_streaming_device_ordinal_t device_ordinal,
    const iree_hal_streaming_context_flags_t* flags) {
  IREE_ASSERT_ARGUMENT(flags);
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_streaming_device_t* device =
      iree_hal_streaming_device_entry(device_ordinal);
  if (!device) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0,
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "invalid device ordinal %" PRIhsz, device_ordinal));
  }

  iree_slim_mutex_lock(&device->primary_context_mutex);
  device->primary_context_flags = *flags;
  if (device->primary_context) {
    iree_hal_streaming_context_set_flags(device->primary_context, *flags);
  }
  iree_slim_mutex_unlock(&device->primary_context_mutex);

  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

iree_status_t iree_hal_streaming_device_primary_context_state(
    iree_hal_streaming_device_ordinal_t device_ordinal,
    iree_hal_streaming_context_flags_t* out_flags, bool* out_active) {
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_streaming_device_t* device =
      iree_hal_streaming_device_entry(device_ordinal);
  if (!device) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0,
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "invalid device ordinal %" PRIhsz, device_ordinal));
  }

  iree_slim_mutex_lock(&device->primary_context_mutex);
  if (out_flags) {
    *out_flags = device->primary_context
                     ? iree_hal_streaming_context_flags(device->primary_context)
                     : device->primary_context_flags;
  }
  if (out_active) {
    *out_active = device->primary_context != NULL;
  }
  iree_slim_mutex_unlock(&device->primary_context_mutex);

  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static iree_status_t iree_hal_streaming_device_ensure_default_mem_pool_locked(
    iree_hal_streaming_device_t* device) {
  IREE_ASSERT_ARGUMENT(device);
  if (device->default_mem_pool && device->current_mem_pool) {
    return iree_ok_status();
  }

  if (!iree_hal_streaming_device_registry()) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "device registry not initialized");
  }

  iree_hal_streaming_mem_pool_t* default_mem_pool = NULL;
  if (!device->default_mem_pool) {
    iree_hal_streaming_mem_pool_props_t props = {
        .alloc_handle_type = 0,
        .location_type = 1,  // device
        .location_id = (int)device->ordinal,
    };
    IREE_RETURN_IF_ERROR(iree_hal_streaming_mem_pool_create(
        device->hrx_device, &props, &default_mem_pool));
    device->default_mem_pool = default_mem_pool;
  }

  if (!device->current_mem_pool) {
    device->current_mem_pool = device->default_mem_pool;
    iree_hal_streaming_mem_pool_retain(device->current_mem_pool);
  }
  return iree_ok_status();
}

iree_status_t iree_hal_streaming_device_ensure_default_mem_pool(
    iree_hal_streaming_device_t* device) {
  IREE_ASSERT_ARGUMENT(device);
  iree_slim_mutex_lock(&device->primary_context_mutex);
  iree_status_t status =
      iree_hal_streaming_device_ensure_default_mem_pool_locked(device);
  iree_slim_mutex_unlock(&device->primary_context_mutex);
  return status;
}

// Requires |device->primary_context_mutex| to be held. The context and its
// default allocation pool become visible together so callers never observe a
// context that cannot service runtime allocations.
static iree_status_t iree_hal_streaming_device_create_primary_context_locked(
    iree_hal_streaming_device_t* device) {
  IREE_ASSERT_ARGUMENT(device);
  if (device->primary_context) {
    return iree_hal_streaming_device_ensure_default_mem_pool_locked(device);
  }

  iree_hal_streaming_device_registry_t* device_registry =
      iree_hal_streaming_device_registry();
  if (!device_registry) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "device registry not initialized");
  }

  const bool had_default_mem_pool = device->default_mem_pool != NULL;
  const bool had_current_mem_pool = device->current_mem_pool != NULL;
  iree_hal_streaming_context_t* context = NULL;
  iree_status_t status = iree_hal_streaming_context_create(
      device, device->primary_context_flags, device_registry->host_allocator,
      &context);
  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_device_ensure_default_mem_pool_locked(device);
  }
  if (iree_status_is_ok(status)) {
    device->primary_context = context;
    return iree_ok_status();
  }

  iree_hal_streaming_context_release(context);
  if (!had_current_mem_pool) {
    iree_hal_streaming_mem_pool_release(device->current_mem_pool);
    device->current_mem_pool = NULL;
  }
  if (!had_default_mem_pool) {
    iree_hal_streaming_mem_pool_release(device->default_mem_pool);
    device->default_mem_pool = NULL;
  }
  return status;
}

iree_status_t iree_hal_streaming_device_get_or_create_primary_context(
    iree_hal_streaming_device_t* device,
    iree_hal_streaming_context_t** out_context) {
  IREE_ASSERT_ARGUMENT(device);
  IREE_ASSERT_ARGUMENT(out_context);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_context = NULL;

  iree_slim_mutex_lock(&device->primary_context_mutex);
  iree_status_t status =
      iree_hal_streaming_device_create_primary_context_locked(device);
  if (iree_status_is_ok(status)) {
    *out_context = device->primary_context;
  }
  iree_slim_mutex_unlock(&device->primary_context_mutex);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t iree_hal_streaming_device_retain_primary_context(
    iree_hal_streaming_device_t* device,
    iree_hal_streaming_context_t** out_context) {
  IREE_ASSERT_ARGUMENT(device);
  IREE_ASSERT_ARGUMENT(out_context);
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_slim_mutex_lock(&device->primary_context_mutex);

  iree_hal_streaming_context_t* retained_context = NULL;
  iree_status_t status = iree_ok_status();
  if (device->primary_context_ref_count == INT32_MAX) {
    status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "primary context reference count overflow");
  } else {
    ++device->primary_context_ref_count;
    status = iree_hal_streaming_device_create_primary_context_locked(device);
    if (iree_status_is_ok(status)) {
      retained_context = device->primary_context;
      iree_hal_streaming_context_retain(retained_context);
    } else {
      --device->primary_context_ref_count;
    }
  }

  iree_slim_mutex_unlock(&device->primary_context_mutex);
  if (iree_status_is_ok(status)) {
    *out_context = retained_context;
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t iree_hal_streaming_device_release_primary_context(
    iree_hal_streaming_device_t* device) {
  IREE_ASSERT_ARGUMENT(device);
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_slim_mutex_lock(&device->primary_context_mutex);

  iree_status_t status = iree_ok_status();
  if (device->primary_context_ref_count == 0) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "primary context not retained");
  } else {
    iree_hal_streaming_context_t* retained_context = device->primary_context;
    --device->primary_context_ref_count;

    if (device->primary_context_ref_count == 0) {
      status = iree_hal_streaming_context_wait_idle(retained_context,
                                                    iree_infinite_timeout());

      if (iree_hal_streaming_context_current() == retained_context) {
        iree_hal_streaming_context_clear_current();
      }

      // Retiring the device-owned primary context also retires its global-list
      // ownership. Otherwise the list keeps the context and its default stream
      // alive after the device pointer is cleared, and a later activation can
      // create a second primary context over the same queue pool.
      iree_hal_streaming_unregister_context(retained_context);

      // Release the device's primary-context ownership.
      iree_hal_streaming_context_release(retained_context);
      device->primary_context = NULL;

      iree_hal_streaming_mem_pool_release(device->current_mem_pool);
      device->current_mem_pool = NULL;
      iree_hal_streaming_mem_pool_release(device->default_mem_pool);
      device->default_mem_pool = NULL;
    }

    // Release the owning reference returned by the matching retain call.
    iree_hal_streaming_context_release(retained_context);
  }

  iree_slim_mutex_unlock(&device->primary_context_mutex);
  IREE_TRACE_ZONE_END(z0);
  return status;
}
