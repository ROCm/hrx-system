// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/device/device.h"

#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "loom/runtime/execution/queues.h"
#include "loom/runtime/program/jit_cache.h"
#include "loom/runtime/program/tokenizer_cache.h"
#include "loomc/iree.h"
#include "loomc/target/iree_hal.h"

struct loom_runtime_device_t {
  // Borrowed enclosing application group, owning this record's storage.
  loom_runtime_device_group_t* owner;
  // Borrowed key in the enclosing group's single allocation.
  iree_string_view_t name;
  // Owned device providing memory and queue resources.
  iree_hal_device_t* handle;
  // Exact dispatch queue borrowed from the retained execution queue owner.
  iree_hal_queue_t* dispatch;
  // Exact transfer queue borrowed from the retained execution queue owner.
  iree_hal_queue_t* transfer;
  // Queue owner shared by independently retained model executions.
  loom_runtime_execution_queues_t* execution_queues;
  // Cached host storage for these queue families, initialized on first use.
  loom_runtime_allocation_source_t host_storage;
  // Exact immutable source products shared by independent model instances.
  loom_runtime_jit_cache_t* jit_cache;
  // Application-selected recording policy, fixed before any model is prepared.
  iree_hal_command_buffer_mode_t command_mode;
  // Owned standalone policy used to provision HAL and compile every catalog.
  // LOOMC_STRUCTURE_TYPE_NONE means no compiler override.
  loomc_sanitizer_options_t kernel_sanitizer;
};

struct loom_runtime_device_group_t {
  // Allocation policy for the group and its per-device resources.
  iree_allocator_t host_allocator;
  // Retained workers and I/O services outliving every HAL device.
  loom_runtime_host_t* host;
  // Exact immutable tokenizers shared across model modalities and devices.
  loom_runtime_tokenizer_cache_t* tokenizer_cache;
  // Completion registry outliving the shared HAL group.
  iree_async_frontier_tracker_t* frontier_tracker;
  // Owned immutable topology and semaphore/memory namespace.
  iree_hal_device_group_t* handle;
  // Number of initialized records, including nullable partial resources.
  iree_host_size_t device_count;
  // Application key views into trailing string storage in this allocation.
  iree_string_view_t names[IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT];
  // Number of pool owners published during application construction.
  iree_host_size_t pool_count;
  // Owned pool inventory, independent of device membership and model bindings.
  loom_runtime_pool_t** pools;
  // Owned names and qualified consumer membership in pool inventory order.
  loom_runtime_pool_binding_t* pool_bindings;
  // Independent native sources charged against shared group resources.
  loom_runtime_allocation_group_t allocations;
  // Owned execution records, borrowed by model owners.
  loom_runtime_device_t devices[];
};

static const iree_hal_queue_family_t* loom_runtime_device_select_family(
    iree_hal_device_t* device, iree_hal_queue_family_role_flags_t role,
    iree_hal_queue_family_role_flags_t excluded_roles) {
  const iree_hal_device_queue_spec_t* queues =
      iree_hal_device_spec_queues(iree_hal_device_spec(device));
  for (iree_host_size_t i = 0; i < queues->family_count; ++i) {
    const iree_hal_queue_family_spec_t* family = &queues->families[i];
    if ((family->provisioned_queue_count ||
         iree_any_bit_set(
             family->flags,
             IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_DYNAMIC_ACQUISITION)) &&
        iree_all_bits_set(family->role_flags, role) &&
        !iree_any_bit_set(family->role_flags, excluded_roles)) {
      return iree_hal_device_queue_family(device, i);
    }
  }
  return NULL;
}

static iree_status_t loom_runtime_device_open(
    loom_runtime_device_t* device,
    const loom_runtime_device_options_t* options) {
  iree_hal_device_create_params_t params =
      iree_hal_device_create_params_default();
  params.proactor_pool = loom_runtime_host_proactor_pool(device->owner->host);
  params.completion_wait_flags = options->completion_wait_flags;
  if (options->event_sink.fn) {
    params.event_sink = options->event_sink;
  }
  if (options->kernel_sanitizer) {
    IREE_RETURN_IF_ERROR(
        iree_status_from_loomc(loomc_iree_hal_sanitizer_query_runtime_features(
            options->kernel_sanitizer, &params.runtime_features)));
    if (options->kernel_sanitizer->next) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "serving kernel sanitizer options must be a standalone descriptor");
    }
    device->kernel_sanitizer = *options->kernel_sanitizer;
  }
  return iree_hal_driver_create_device_by_uri(
      options->driver, options->uri, &params, device->owner->host_allocator,
      &device->handle);
}

static iree_status_t loom_runtime_device_group_initialize(
    loom_runtime_device_group_t* group,
    const loom_runtime_device_options_t* options) {
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < group->device_count && iree_status_is_ok(status); ++i) {
    loom_runtime_device_t* device = &group->devices[i];
    status = loom_runtime_device_open(device, &options[i]);
    if (!iree_status_is_ok(status)) {
      status = iree_status_annotate_f(
          status, "creating serving device %" PRIhsz " (%.*s) named '%.*s'%s",
          i, (int)options[i].uri.size, options[i].uri.data,
          (int)device->name.size, device->name.data,
          options[i].kernel_sanitizer ? " with kernel sanitizer policy" : "");
    }
  }
  IREE_RETURN_IF_ERROR(status);
  IREE_RETURN_IF_ERROR(iree_async_frontier_tracker_create(
      iree_async_frontier_tracker_options_default(), group->host_allocator,
      &group->frontier_tracker));
  iree_hal_device_group_builder_t builder;
  iree_hal_device_group_builder_initialize(&builder, group->frontier_tracker);
  for (iree_host_size_t i = 0;
       i < group->device_count && iree_status_is_ok(status); ++i) {
    status = iree_hal_device_group_builder_add_device(&builder,
                                                      group->devices[i].handle);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_group_builder_finalize(
        &builder, group->host_allocator, &group->handle);
  }
  iree_hal_device_group_builder_deinitialize(&builder);
  return status;
}

static iree_status_t loom_runtime_device_initialize(
    loom_runtime_device_t* device,
    const loom_runtime_device_options_t* options) {
  loom_runtime_device_group_t* group = device->owner;
  const iree_hal_queue_family_t* dispatch_family =
      loom_runtime_device_select_family(
          device->handle, IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH, 0);
  const iree_hal_queue_family_t* transfer_family =
      loom_runtime_device_select_family(
          device->handle, IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER,
          IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH);
  if (!transfer_family) {
    transfer_family = loom_runtime_device_select_family(
        device->handle, IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER, 0);
  }
  if (!dispatch_family || !transfer_family) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "device needs dispatch and transfer queues");
  }
  IREE_RETURN_IF_ERROR(loom_runtime_execution_queues_create(
      dispatch_family, transfer_family, group->host_allocator,
      &device->execution_queues));
  device->dispatch =
      loom_runtime_execution_queues_dispatch_queue(device->execution_queues);
  device->transfer =
      loom_runtime_execution_queues_transfer_queue(device->execution_queues);
  return loom_runtime_jit_cache_allocate(device->handle, device->dispatch,
                                         group->host_allocator,
                                         &device->jit_cache);
}

iree_status_t loom_runtime_device_group_allocate(
    loom_runtime_host_t* host, iree_host_size_t device_count,
    const loom_runtime_device_options_t* options,
    iree_allocator_t host_allocator, loom_runtime_device_group_t** out_group) {
  *out_group = NULL;
  if (!device_count || device_count > IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "serving group needs between 1 and %d devices",
                            IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT);
  }
  iree_string_view_t names[IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT];
  iree_host_size_t name_bytes = 0;
  for (iree_host_size_t i = 0; i < device_count; ++i) {
    names[i] = !options[i].name.size && device_count == 1 ? IREE_SV("device")
                                                          : options[i].name;
    if (!names[i].size) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "each device in a multi-device group needs a name");
    }
    for (iree_host_size_t c = 0; c < names[i].size; ++c) {
      if ((uint8_t)names[i].data[c] < 0x21 ||
          (uint8_t)names[i].data[c] > 0x7e) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "device names must be visible ASCII");
      }
    }
    for (iree_host_size_t j = 0; j < i; ++j) {
      if (iree_string_view_equal(names[j], names[i])) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "duplicate device name '%.*s'",
                                (int)names[i].size, names[i].data);
      }
    }
    if (!iree_host_size_checked_add(name_bytes, names[i].size, &name_bytes)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "device names exceed addressable storage");
    }
  }
  iree_host_size_t total_size = 0, names_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(loom_runtime_device_group_t) +
          device_count * sizeof(loom_runtime_device_t),
      &total_size, IREE_STRUCT_FIELD(name_bytes, char, &names_offset)));
  loom_runtime_device_group_t* group = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, total_size, (void**)&group));
  group->host_allocator = host_allocator;
  group->host = host;
  group->device_count = device_count;
  loom_runtime_host_retain(host);
  char* name_storage = (char*)group + names_offset;
  for (iree_host_size_t i = 0; i < device_count; ++i) {
    group->devices[i].owner = group;
    group->devices[i].command_mode =
        options[i].retain_profile_metadata
            ? IREE_HAL_COMMAND_BUFFER_MODE_RETAIN_PROFILE_METADATA
            : IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT;
    memcpy(name_storage, names[i].data, names[i].size);
    group->names[i] = iree_make_string_view(name_storage, names[i].size);
    group->devices[i].name = group->names[i];
    name_storage += names[i].size;
  }
  iree_status_t status = loom_runtime_tokenizer_cache_allocate(
      host_allocator, &group->tokenizer_cache);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_device_group_initialize(group, options);
  }
  for (iree_host_size_t i = 0; i < device_count && iree_status_is_ok(status);
       ++i) {
    status = loom_runtime_device_initialize(&group->devices[i], &options[i]);
    if (!iree_status_is_ok(status)) {
      status = iree_status_annotate_f(
          status, "initializing serving device %" PRIhsz " (%.*s)", i,
          (int)options[i].uri.size, options[i].uri.data);
    }
  }
  if (iree_status_is_ok(status)) {
    *out_group = group;
  } else {
    status = iree_status_join(status, loom_runtime_device_group_free(group));
  }
  return status;
}

iree_status_t loom_runtime_device_group_free(
    loom_runtime_device_group_t* group) {
  if (!group) {
    return iree_ok_status();
  }
  for (iree_host_size_t i = 0; i < group->pool_count; ++i) {
    if (!loom_runtime_pool_prepare_release(group->pools[i])) {
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "serving pool %" PRIhsz " still has live consumers", i);
    }
  }
  loom_runtime_tokenizer_cache_free(group->tokenizer_cache);
  group->tokenizer_cache = NULL;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < group->pool_count && iree_status_is_ok(status); ++i) {
    status = loom_runtime_pool_free(group->pools[i]);
    if (iree_status_is_ok(status)) {
      group->pools[i] = NULL;
    }
  }
  if (!iree_status_is_ok(status)) {
    return status;
  }
  for (iree_host_size_t i = 0; i < group->pool_count; ++i) {
    iree_allocator_free(group->host_allocator,
                        (void*)group->pool_bindings[i].name.data);
  }
  iree_allocator_free(group->host_allocator, group->pool_bindings);
  iree_allocator_free(group->host_allocator, group->pools);
  for (iree_host_size_t i = 0; i < group->device_count; ++i) {
    loom_runtime_device_t* device = &group->devices[i];
    loom_runtime_allocation_source_deinitialize(&device->host_storage);
    loom_runtime_jit_cache_free(device->jit_cache);
    loom_runtime_execution_queues_release(device->execution_queues);
  }
  for (iree_host_size_t i = 0; i < group->device_count; ++i) {
    iree_hal_device_release(group->devices[i].handle);
  }
  iree_hal_device_group_release(group->handle);
  iree_async_frontier_tracker_release(group->frontier_tracker);
  loom_runtime_host_release(group->host);
  iree_allocator_free(group->host_allocator, group);
  return status;
}

void loom_runtime_device_group_set_observer(
    loom_runtime_device_group_t* group, loom_runtime_wake_callback_t observer) {
  if (!group) {
    return;
  }
  for (iree_host_size_t i = 0; i < group->pool_count; ++i) {
    loom_runtime_pool_t* owner = group->pools[i];
    loom_runtime_residency_cache_set_observer(
        loom_runtime_pool_residency_cache(owner), observer);
    loom_runtime_workspace_set_observer(loom_runtime_pool_workspace(owner),
                                        observer);
    loom_runtime_memory_pool_t* pool = loom_runtime_pool_memory(owner);
    if (pool) {
      loom_runtime_memory_pool_set_observer(pool, observer.wake,
                                            observer.user_data);
    }
  }
}

iree_status_t loom_runtime_device_group_advance(
    loom_runtime_device_group_t* group) {
  if (!group) {
    return iree_ok_status();
  }
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < group->pool_count; ++i) {
    loom_runtime_pool_t* owner = group->pools[i];
    status = iree_status_join(status, loom_runtime_workspace_advance(
                                          loom_runtime_pool_workspace(owner)));
    loom_runtime_memory_pool_t* pool = loom_runtime_pool_memory(owner);
    if (pool) {
      status =
          iree_status_join(status, loom_runtime_memory_pool_query_status(pool));
      status = iree_status_join(status,
                                loom_runtime_residency_cache_query_status(
                                    loom_runtime_pool_residency_cache(owner)));
    }
    loom_runtime_pool_advance(owner);
  }
  return status;
}

bool loom_runtime_device_group_is_pending(loom_runtime_device_group_t* group) {
  if (!group) {
    return false;
  }
  bool pending = false;
  for (iree_host_size_t i = 0; i < group->pool_count; ++i) {
    loom_runtime_pool_t* owner = group->pools[i];
    pending |= loom_runtime_residency_cache_is_pending(
        loom_runtime_pool_residency_cache(owner));
    pending |=
        loom_runtime_workspace_is_pending(loom_runtime_pool_workspace(owner));
    pending |= loom_runtime_pool_is_pending(owner);
    loom_runtime_memory_pool_t* pool = loom_runtime_pool_memory(owner);
    if (pool) {
      pending |= loom_runtime_memory_pool_is_pending(pool);
    }
  }
  return pending;
}

iree_status_t loom_runtime_device_group_create_pool(
    loom_runtime_device_group_t* group, loom_runtime_pool_binding_t binding,
    const loom_runtime_pool_options_t* options,
    loom_runtime_pool_t** out_pool) {
  *out_pool = NULL;
  if (!binding.name.size || !binding.device_mask ||
      binding.device_mask >> group->device_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "pool needs a name and nonempty group membership");
  }
  for (iree_host_size_t i = 0; i < binding.name.size; ++i) {
    if ((uint8_t)binding.name.data[i] < 0x21 ||
        (uint8_t)binding.name.data[i] > 0x7e) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "pool names must be visible ASCII");
    }
  }
  for (iree_host_size_t i = 0; i < group->pool_count; ++i) {
    if (iree_string_view_equal(group->pool_bindings[i].name, binding.name)) {
      return iree_make_status(IREE_STATUS_ALREADY_EXISTS,
                              "duplicate pool name '%.*s'",
                              (int)binding.name.size, binding.name.data);
    }
  }
  iree_hal_pool_family_access_t
      families[2 * IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT];
  iree_hal_pool_scope_t scope = {.families = families};
  iree_hal_queue_t* allocation_queue = NULL;
  loom_runtime_pool_options_t pool_options = *options;
  for (iree_host_size_t i = 0; i < group->device_count; ++i) {
    if (!(binding.device_mask & (UINT64_C(1) << i))) {
      continue;
    }
    loom_runtime_device_t* device = &group->devices[i];
    if (!allocation_queue) {
      allocation_queue = device->transfer;
    }
    const iree_hal_queue_family_t* dispatch =
        iree_hal_queue_family(device->dispatch);
    const iree_hal_queue_family_t* transfer =
        iree_hal_queue_family(device->transfer);
    // Indirect launch counts can live in retained buffers or workspace.
    families[scope.family_count++] = (iree_hal_pool_family_access_t){
        .family = dispatch,
        .usage = IREE_HAL_BUFFER_USAGE_STORAGE |
                 IREE_HAL_BUFFER_USAGE_TRANSFER |
                 IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS,
    };
    if (dispatch != transfer) {
      families[scope.family_count++] = (iree_hal_pool_family_access_t){
          .family = transfer, .usage = IREE_HAL_BUFFER_USAGE_TRANSFER};
    }
    const iree_hal_device_sanitizer_spec_t* sanitizer =
        iree_hal_device_spec_sanitizer(iree_hal_device_spec(device->handle));
    if (!iree_any_bit_set(sanitizer->flags,
                          IREE_HAL_DEVICE_SANITIZER_FLAG_ASAN)) {
      continue;
    }
    const iree_hal_asan_pool_options_t asan = sanitizer->asan.pool_options;
    if (pool_options.asan.mode &&
        (pool_options.asan.mode != asan.mode ||
         pool_options.asan.shadow_granule_size != asan.shadow_granule_size ||
         pool_options.asan.redzone_size != asan.redzone_size ||
         pool_options.asan.backing_alignment != asan.backing_alignment ||
         pool_options.asan.quarantine_size != asan.quarantine_size)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "pool '%.*s' has incompatible sanitizer policies",
                              (int)binding.name.size, binding.name.data);
    }
    pool_options.asan = asan;
  }
  IREE_RETURN_IF_ERROR(iree_allocator_realloc_array(
      group->host_allocator, group->pool_count + 1, sizeof(*group->pools),
      (void**)&group->pools));
  IREE_RETURN_IF_ERROR(iree_allocator_realloc_array(
      group->host_allocator, group->pool_count + 1,
      sizeof(*group->pool_bindings), (void**)&group->pool_bindings));
  char* name = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
      group->host_allocator, binding.name.size, (void**)&name));
  memcpy(name, binding.name.data, binding.name.size);
  binding.name.data = name;
  loom_runtime_pool_t* pool = NULL;
  iree_status_t status =
      loom_runtime_pool_allocate(group->handle, scope, allocation_queue,
                                 &pool_options, group->host_allocator, &pool);
  if (!iree_status_is_ok(status)) {
    status = iree_status_annotate_f(status, "creating serving pool '%.*s'",
                                    (int)binding.name.size, binding.name.data);
    iree_allocator_free(group->host_allocator, name);
    return status;
  }
  group->pool_bindings[group->pool_count] = binding;
  group->pools[group->pool_count++] = pool;
  loom_runtime_pool_register_source(pool, &group->allocations);
  *out_pool = pool;
  return iree_ok_status();
}

iree_host_size_t loom_runtime_device_group_pool_count(
    const loom_runtime_device_group_t* group) {
  return group->pool_count;
}

loom_runtime_pool_t* loom_runtime_device_group_pool_at(
    const loom_runtime_device_group_t* group, iree_host_size_t pool_index) {
  return group->pools[pool_index];
}

const loom_runtime_pool_binding_t* loom_runtime_device_group_pool_bindings(
    const loom_runtime_device_group_t* group) {
  return group->pool_bindings;
}

iree_host_size_t loom_runtime_device_group_count(
    const loom_runtime_device_group_t* group) {
  return group->device_count;
}

iree_string_view_list_t loom_runtime_device_group_names(
    const loom_runtime_device_group_t* group) {
  return (iree_string_view_list_t){group->device_count, group->names};
}

iree_hal_device_group_t* loom_runtime_device_group_handle(
    const loom_runtime_device_group_t* group) {
  return group->handle;
}

iree_string_view_t loom_runtime_device_name(
    const loom_runtime_device_t* device) {
  return device->name;
}

loom_runtime_device_t* loom_runtime_device_group_at(
    loom_runtime_device_group_t* group, iree_host_size_t device_index) {
  return &group->devices[device_index];
}

void loom_runtime_device_trim_programs(loom_runtime_device_t* device) {
  loom_runtime_tokenizer_cache_trim(device->owner->tokenizer_cache);
  loom_runtime_jit_cache_trim(device->jit_cache);
}

iree_hal_device_t* loom_runtime_device_handle(
    const loom_runtime_device_t* device) {
  return device->handle;
}

iree_hal_command_buffer_mode_t loom_runtime_device_command_mode(
    const loom_runtime_device_t* device) {
  return device->command_mode;
}

loom_runtime_host_t* loom_runtime_device_host(
    const loom_runtime_device_t* device) {
  return device->owner->host;
}

loom_runtime_tokenizer_cache_t* loom_runtime_device_tokenizer_cache(
    const loom_runtime_device_t* device) {
  return device->owner->tokenizer_cache;
}

iree_hal_device_group_t* loom_runtime_device_group(
    const loom_runtime_device_t* device) {
  return device->owner->handle;
}

const loom_runtime_allocation_group_t* loom_runtime_device_allocation_group(
    const loom_runtime_device_t* device) {
  return &device->owner->allocations;
}

iree_status_t loom_runtime_device_host_storage(
    loom_runtime_device_t* device,
    const loom_runtime_allocation_source_t** out_source) {
  loom_runtime_allocation_source_t* source = &device->host_storage;
  if (source->pool) {
    *out_source = source;
    return iree_ok_status();
  }
  *out_source = NULL;
  const iree_hal_queue_family_t* dispatch =
      iree_hal_queue_family(device->dispatch);
  const iree_hal_queue_family_t* transfer =
      iree_hal_queue_family(device->transfer);
  const iree_hal_pool_family_access_t families[] = {
      {.family = dispatch,
       .usage = IREE_HAL_BUFFER_USAGE_STORAGE | IREE_HAL_BUFFER_USAGE_TRANSFER},
      {.family = transfer, .usage = IREE_HAL_BUFFER_USAGE_TRANSFER},
  };
  const iree_hal_pool_scope_t scope = {
      .family_count = dispatch == transfer ? 1 : 2,
      .families = families,
      .host = {.access =
                   IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
               .modes = IREE_HAL_MAPPING_MODE_SCOPED,
               .properties = IREE_HAL_HOST_MEMORY_PROPERTY_READ_CACHED},
  };
  loom_runtime_device_group_t* group = device->owner;
  iree_hal_slab_pool_options_t options;
  iree_hal_slab_pool_options_initialize(&options);
  options.trace_name = IREE_SV("source host storage");
  iree_hal_pool_t* pool = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_slab_pool_create(group->handle, scope, &options,
                                                 group->host_allocator, &pool));
  iree_hal_pool_capabilities_t capabilities;
  iree_hal_pool_query_capabilities(pool, &capabilities);
  iree_status_t status;
  if (iree_all_bits_set(capabilities.memory_type,
                        IREE_HAL_MEMORY_TYPE_HOST_LOCAL)) {
    status = loom_runtime_allocation_source_initialize(
        pool, &capabilities, loom_runtime_allocation_limit(&capabilities),
        group->host_allocator, source);
  } else {
    status = iree_make_status(
        IREE_STATUS_UNAVAILABLE,
        "model host storage requires cached host backing accessible by the "
        "execution device");
  }
  iree_hal_pool_release(pool);
  if (iree_status_is_ok(status)) {
    loom_runtime_allocation_group_add(&group->allocations, source);
    *out_source = source;
  }
  return status;
}

iree_hal_queue_t* loom_runtime_device_dispatch_queue(
    const loom_runtime_device_t* device) {
  return device->dispatch;
}

iree_hal_queue_t* loom_runtime_device_transfer_queue(
    const loom_runtime_device_t* device) {
  return device->transfer;
}

iree_status_t loom_runtime_device_create_execution(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    loom_runtime_execution_t** out_execution) {
  return loom_runtime_execution_create(
      device->execution_queues, loom_runtime_pool_workspace(pool),
      device->owner->host_allocator, out_execution);
}

iree_status_t loom_runtime_device_create_jit(
    loom_runtime_device_t* device, const loom_runtime_sources_t* sources,
    loom_runtime_compilation_report_t* report, loom_runtime_jit_t** out_jit) {
  const loomc_sanitizer_options_t* sanitizer =
      device->kernel_sanitizer.type == LOOMC_STRUCTURE_TYPE_NONE
          ? NULL
          : &device->kernel_sanitizer;
  return loom_runtime_jit_create_cached(device->jit_cache, device->owner->host,
                                        sources, sanitizer, report, out_jit);
}
