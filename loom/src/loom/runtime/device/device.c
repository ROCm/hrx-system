// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/device/device.h"

#include <stdio.h>

#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "loom/runtime/execution/queues.h"
#include "loom/runtime/program/jit_cache.h"
#include "loom/runtime/program/tokenizer_cache.h"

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
  // Exact family carrying cross-device exchange, or NULL when no family both
  // transfers and executes atomics with a spare queue for a waiter. Ordering
  // storage and exchange execution both read this one selection, so the scope
  // a flag pool qualifies is exactly the scope that later executes against it.
  const iree_hal_queue_family_t* exchange_family;
  // Queue owner shared by independently retained model executions.
  loom_runtime_execution_queues_t* execution_queues;
  // Exact immutable source products shared by independent model instances.
  loom_runtime_jit_cache_t* jit_cache;
  // Application-selected recording policy, fixed before any model is prepared.
  iree_hal_command_buffer_mode_t command_mode;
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

// Immutable specification row of |family| within its own device.
static const iree_hal_queue_family_spec_t* loom_runtime_device_family_spec(
    iree_hal_device_t* device, const iree_hal_queue_family_t* family) {
  return &iree_hal_device_spec_queues(iree_hal_device_spec(device))
              ->families[iree_hal_queue_family_ordinal(family)];
}

// Queue ordinal within the exchange family carrying every recorded exchange
// step. Models dispatch on ordinal 0 of their family, and a step's acquire wait
// is a shader spin that holds its queue until a peer publishes, so the exchange
// takes a lane of its own instead of stalling the model behind the handshake.
#define LOOM_RUNTIME_DEVICE_EXCHANGE_QUEUE_ORDINAL 1

// Selects the family carrying cross-device exchange: one that both moves bytes
// and executes atomic commands, so one recorded step can wait for a peer's
// flag, copy a payload, and publish its own flag, and that provisions a second
// queue so the exchange does not share the model's dispatch lane.
//
// Only a family already inside every pool's access scope can qualify, since an
// exchange executes against shard storage it did not allocate. The candidates
// are therefore this record's own published dispatch and transfer lanes rather
// than any family on the device. A pure-transfer family usually carries no
// ATOMIC role, which is why the dispatch lane is tried first.
static const iree_hal_queue_family_t* loom_runtime_device_select_exchange(
    loom_runtime_device_t* device) {
  const iree_hal_queue_family_t* candidates[2] = {
      iree_hal_queue_family(device->dispatch),
      iree_hal_queue_family(device->transfer)};
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(candidates); ++i) {
    const iree_hal_queue_family_spec_t* spec =
        loom_runtime_device_family_spec(device->handle, candidates[i]);
    if (iree_all_bits_set(spec->role_flags,
                          IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER |
                              IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_ATOMIC) &&
        spec->provisioned_queue_count >= 2) {
      return candidates[i];
    }
  }
  return NULL;
}

// Borrowed queue carrying this device's recorded exchange steps.
static iree_hal_queue_t* loom_runtime_device_exchange_lane(
    const loom_runtime_device_t* device) {
  return iree_hal_device_queue(
      device->handle, iree_hal_queue_family_ordinal(device->exchange_family),
      LOOM_RUNTIME_DEVICE_EXCHANGE_QUEUE_ORDINAL);
}

static iree_status_t loom_runtime_device_group_initialize(
    loom_runtime_device_group_t* group,
    const loom_runtime_device_options_t* options) {
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < group->device_count && iree_status_is_ok(status); ++i) {
    iree_hal_device_create_params_t params =
        iree_hal_device_create_params_default();
    params.proactor_pool = loom_runtime_host_proactor_pool(group->host);
    params.completion_wait_flags = options[i].completion_wait_flags;
    if (options[i].event_sink.fn) {
      params.event_sink = options[i].event_sink;
    }
    status = iree_hal_driver_create_device_by_uri(
        options[i].driver, options[i].uri, &params, group->host_allocator,
        &group->devices[i].handle);
    if (!iree_status_is_ok(status)) {
      status = iree_status_annotate_f(
          status, "creating serving device %" PRIhsz " (%.*s)", i,
          (int)options[i].uri.size, options[i].uri.data);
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
  // An absent exchange lane is not a device failure: a group that never
  // exchanges does not need one, and the flag pool and exchange entry points
  // report its absence where a caller can act on it.
  device->exchange_family = loom_runtime_device_select_exchange(device);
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
    if (loom_runtime_pool_is_in_use(group->pools[i])) {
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

// Complete simultaneous access scope and allocation routing for one pool's
// consumer set. The scope borrows this record's family storage, so a qualified
// record is used in place and never copied.
typedef struct loom_runtime_device_group_qualification_t {
  // Each member's dispatch access and, when distinct, its transfer access.
  iree_hal_pool_family_access_t
      families[2 * IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT];
  // Qualified scope over the families above.
  iree_hal_pool_scope_t scope;
  // Member supplying the pool's own queued allocation work: the required
  // placement owner when it is a member, otherwise the lowest member. Physical
  // placement and execution ordering are not inferred from this selection.
  iree_hal_queue_t* allocation_queue;
  // Number of members, which decides whether exchange needs qualifying.
  iree_host_size_t member_count;
  // Per-member access witness in ascending group order: the group device, the
  // exact family that must be able to move bytes against the created storage,
  // and the exact family that must be able to execute against it. Exchange
  // qualification reads these rather than re-deriving lanes the requested
  // scope may not contain.
  struct {
    uint32_t device_index;
    const iree_hal_queue_family_t* transfer;
    const iree_hal_queue_family_t* dispatch;
  } members[IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT];
  // Device sanitizer policy reconciled across every member.
  iree_hal_asan_pool_options_t asan;
} loom_runtime_device_group_qualification_t;

static iree_status_t loom_runtime_device_group_qualify(
    loom_runtime_device_group_t* group, loom_runtime_pool_binding_t binding,
    iree_hal_asan_pool_options_t requested_asan,
    loom_runtime_pool_placement_t placement, bool uncached,
    loom_runtime_device_group_qualification_t* out_qualification) {
  memset(out_qualification, 0, sizeof(*out_qualification));
  out_qualification->scope.families = out_qualification->families;
  out_qualification->asan = requested_asan;
  iree_hal_queue_t* placement_queue = NULL;
  for (iree_host_size_t i = 0; i < group->device_count; ++i) {
    if (!(binding.device_mask & (UINT64_C(1) << i))) {
      continue;
    }
    loom_runtime_device_t* device = &group->devices[i];
    out_qualification->members[out_qualification->member_count].device_index =
        (uint32_t)i;
    out_qualification->members[out_qualification->member_count].transfer =
        iree_hal_queue_family(device->transfer);
    out_qualification->members[out_qualification->member_count].dispatch =
        iree_hal_queue_family(device->dispatch);
    ++out_qualification->member_count;
    if (!out_qualification->allocation_queue) {
      out_qualification->allocation_queue = device->transfer;
    }
    if (placement.kind == LOOM_RUNTIME_POOL_PLACEMENT_DEVICE &&
        (iree_host_size_t)placement.ordinal == i) {
      placement_queue = device->transfer;
    }
    const iree_hal_queue_family_t* dispatch =
        iree_hal_queue_family(device->dispatch);
    const iree_hal_queue_family_t* transfer =
        iree_hal_queue_family(device->transfer);
    // Indirect launch counts can live in retained buffers or workspace.
    out_qualification->families[out_qualification->scope.family_count++] =
        (iree_hal_pool_family_access_t){
            .family = dispatch,
            .usage = IREE_HAL_BUFFER_USAGE_STORAGE |
                     IREE_HAL_BUFFER_USAGE_TRANSFER |
                     IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS,
            .requirements =
                uncached ? IREE_HAL_POOL_ACCESS_REQUIRE_UNCACHED : 0,
        };
    if (dispatch != transfer) {
      out_qualification->families[out_qualification->scope.family_count++] =
          (iree_hal_pool_family_access_t){
              .family = transfer, .usage = IREE_HAL_BUFFER_USAGE_TRANSFER};
    }
    const iree_hal_device_sanitizer_spec_t* sanitizer =
        iree_hal_device_spec_sanitizer(iree_hal_device_spec(device->handle));
    if (!iree_any_bit_set(sanitizer->flags,
                          IREE_HAL_DEVICE_SANITIZER_FLAG_ASAN)) {
      continue;
    }
    const iree_hal_asan_pool_options_t asan = sanitizer->asan.pool_options;
    if (out_qualification->asan.mode &&
        (out_qualification->asan.mode != asan.mode ||
         out_qualification->asan.shadow_granule_size !=
             asan.shadow_granule_size ||
         out_qualification->asan.redzone_size != asan.redzone_size ||
         out_qualification->asan.backing_alignment != asan.backing_alignment ||
         out_qualification->asan.quarantine_size != asan.quarantine_size)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "pool '%.*s' has incompatible sanitizer policies",
                              (int)binding.name.size, binding.name.data);
    }
    out_qualification->asan = asan;
  }
  // Queue the pool's own backing work where that backing physically lives.
  if (placement_queue) {
    out_qualification->allocation_queue = placement_queue;
  }
  return iree_ok_status();
}

// Confirms that every named device can actually reach the created storage on
// both routes a shared set is used through: moving its bytes, and executing a
// dispatch against them. A family outside the pool's memory scope is denied
// permanently by iree_hal_buffer_validate_family_usage, with no host-staging
// fallback, so a set that cannot be exchanged has to fail while its scope is
// still a decision.
//
// STORAGE is checked separately from TRANSFER because the two routes are
// separate capabilities of separate families and a model reaches a peer's
// shard through either one. A copy exchange needs only the transfer witness;
// a peer load needs the reading device's dispatch family to be admitted with
// STORAGE, since binding-table validation resolves a buffer's contract for the
// executing family and never asks which device allocated the buffer. Checking
// both here is what makes a shard set that cannot be read by a peer fail at
// model load instead of at the first dispatch that binds it.
static iree_status_t loom_runtime_device_group_qualify_exchange(
    loom_runtime_device_group_t* group, loom_runtime_pool_binding_t binding,
    const loom_runtime_device_group_qualification_t* qualification,
    loom_runtime_pool_t* pool) {
  const iree_hal_pool_t* storage = loom_runtime_pool_storage(pool);
  for (iree_host_size_t i = 0; i < qualification->member_count; ++i) {
    const uint32_t device_index = qualification->members[i].device_index;
    IREE_RETURN_IF_ERROR(
        iree_hal_pool_validate_family_usage(storage,
                                            qualification->members[i].transfer,
                                            IREE_HAL_BUFFER_USAGE_TRANSFER),
        "pool '%.*s' storage cannot be exchanged from member device %u (%.*s)",
        (int)binding.name.size, binding.name.data, device_index,
        (int)group->names[device_index].size, group->names[device_index].data);
    IREE_RETURN_IF_ERROR(
        iree_hal_pool_validate_family_usage(storage,
                                            qualification->members[i].dispatch,
                                            IREE_HAL_BUFFER_USAGE_STORAGE),
        "pool '%.*s' storage cannot be bound by a dispatch on member device "
        "%u (%.*s)",
        (int)binding.name.size, binding.name.data, device_index,
        (int)group->names[device_index].size, group->names[device_index].data);
  }
  return iree_ok_status();
}

static iree_status_t loom_runtime_device_group_publish_pool(
    loom_runtime_device_group_t* group, loom_runtime_pool_binding_t binding,
    const loom_runtime_pool_options_t* options,
    const loom_runtime_device_group_qualification_t* qualification,
    loom_runtime_pool_t** out_pool) {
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
  loom_runtime_pool_options_t pool_options = *options;
  pool_options.asan = qualification->asan;
  loom_runtime_pool_t* pool = NULL;
  iree_status_t status = loom_runtime_pool_allocate(
      group->handle, qualification->scope, qualification->allocation_queue,
      &pool_options, group->host_allocator, &pool);
  if (iree_status_is_ok(status) && qualification->member_count > 1) {
    status = loom_runtime_device_group_qualify_exchange(group, binding,
                                                        qualification, pool);
    if (!iree_status_is_ok(status)) {
      status = iree_status_join(status, loom_runtime_pool_free(pool));
    }
  }
  if (!iree_status_is_ok(status)) {
    status = iree_status_annotate_f(status, "creating serving pool '%.*s'",
                                    (int)binding.name.size, binding.name.data);
    iree_allocator_free(group->host_allocator, name);
    return status;
  }
  binding.region = loom_runtime_pool_region_bytes(pool) != 0;
  group->pool_bindings[group->pool_count] = binding;
  group->pools[group->pool_count++] = pool;
  *out_pool = pool;
  return iree_ok_status();
}

// Checks the parts of a binding that are independent of storage policy: a
// usable key that the inventory does not already hold, and membership within
// the sealed group. Every pool entry point shares this.
static iree_status_t loom_runtime_device_group_validate_binding(
    const loom_runtime_device_group_t* group,
    loom_runtime_pool_binding_t binding) {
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
  return iree_ok_status();
}

iree_status_t loom_runtime_device_group_create_pool(
    loom_runtime_device_group_t* group, loom_runtime_pool_binding_t binding,
    const loom_runtime_pool_options_t* options,
    loom_runtime_pool_t** out_pool) {
  *out_pool = NULL;
  IREE_RETURN_IF_ERROR(
      loom_runtime_device_group_validate_binding(group, binding));
  loom_runtime_device_group_qualification_t qualification;
  IREE_RETURN_IF_ERROR(loom_runtime_device_group_qualify(
      group, binding, options->asan, options->placement, options->uncached,
      &qualification));
  return loom_runtime_device_group_publish_pool(group, binding, options,
                                                &qualification, out_pool);
}

iree_status_t loom_runtime_device_group_create_pool_shards(
    loom_runtime_device_group_t* group,
    const loom_runtime_pool_shard_options_t* options,
    loom_runtime_pool_t** out_pools) {
  if (!options->shard_count ||
      options->shard_count > LOOM_RUNTIME_POOL_MAX_SHARD_COUNT) {
    // Nothing is returned, and the count itself is what was rejected, so there
    // is no number of entries this could zero.
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "shard set needs between 1 and %d shards, not %" PRIhsz,
        LOOM_RUNTIME_POOL_MAX_SHARD_COUNT, options->shard_count);
  }
  memset(out_pools, 0, options->shard_count * sizeof(*out_pools));
  if (!options->name_prefix.size ||
      options->name_prefix.size > LOOM_RUNTIME_POOL_MAX_SHARD_PREFIX) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "shard set needs a key prefix of 1 to %d bytes",
                            LOOM_RUNTIME_POOL_MAX_SHARD_PREFIX);
  }
  if (options->options.placement.kind !=
      LOOM_RUNTIME_POOL_PLACEMENT_AUTOMATIC) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "shard set '%.*s' places each shard on its own owner device",
        (int)options->name_prefix.size, options->name_prefix.data);
  }
  if (!options->device_mask || options->device_mask >> group->device_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "shard set '%.*s' needs nonempty group membership",
                            (int)options->name_prefix.size,
                            options->name_prefix.data);
  }
  // Owners in ascending group order. A shard count larger than this membership
  // packs several shards per device; the exchange scope is unchanged.
  uint32_t members[IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT];
  iree_host_size_t member_count = 0;
  for (iree_host_size_t i = 0; i < group->device_count; ++i) {
    if (options->device_mask & (UINT64_C(1) << i)) {
      members[member_count++] = (uint32_t)i;
    }
  }
  loom_runtime_pool_options_t shard_options = options->options;
  for (iree_host_size_t shard = 0; shard < options->shard_count; ++shard) {
    // The prefix and the shard count are both bounded above, so the key always
    // fits; the result is still checked rather than assumed, because a
    // truncating return would silently alias two shards onto one key.
    char key[LOOM_RUNTIME_POOL_MAX_SHARD_PREFIX + 24];
    const int length = snprintf(key, sizeof(key), "%.*s.%" PRIhsz,
                                (int)options->name_prefix.size,
                                options->name_prefix.data, shard);
    if (length < 0 || (size_t)length >= sizeof(key)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "shard set '%.*s' key for shard %" PRIhsz
                              " does not fit in %zu bytes",
                              (int)options->name_prefix.size,
                              options->name_prefix.data, shard, sizeof(key));
    }
    shard_options.placement = (loom_runtime_pool_placement_t){
        .kind = LOOM_RUNTIME_POOL_PLACEMENT_DEVICE,
        .ordinal = members[shard % member_count],
    };
    const loom_runtime_pool_binding_t binding = {
        .name = iree_make_string_view(key, (iree_host_size_t)length),
        .device_mask = options->device_mask,
    };
    loom_runtime_pool_t* pool = NULL;
    IREE_RETURN_IF_ERROR(
        loom_runtime_device_group_create_pool(group, binding, &shard_options,
                                              &pool),
        "creating shard %" PRIhsz " of %" PRIhsz " on group device %u", shard,
        options->shard_count, shard_options.placement.ordinal);
    out_pools[shard] = pool;
  }
  return iree_ok_status();
}

// Complete access scope of one flag pool. This deliberately does not reuse the
// shard/model qualification: flag storage is ordering state, not payload, and
// its scope differs in every field that matters. Each member contributes only
// its exchange family, usage is exactly the transfer and storage access a
// release store and an acquire wait need, and that family must support 32-bit
// WAIT and STORE atomics in both coherence domains at the queue site.
//
// Zero-compute atomics are not requested. The queue families here advertise
// them while this flag memory does not, and a scope that requires them has no
// native route at all, so the wait is a shader spin by construction.
static iree_status_t loom_runtime_device_group_qualify_flags(
    loom_runtime_device_group_t* group, loom_runtime_pool_binding_t binding,
    loom_runtime_device_group_qualification_t* out_qualification) {
  memset(out_qualification, 0, sizeof(*out_qualification));
  out_qualification->scope.families = out_qualification->families;
  const iree_hal_atomic_operation_flags_t wait_store =
      IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT |
      IREE_HAL_ATOMIC_OPERATION_FLAG_STORE;
  for (iree_host_size_t i = 0; i < group->device_count; ++i) {
    if (!(binding.device_mask & (UINT64_C(1) << i))) {
      continue;
    }
    loom_runtime_device_t* device = &group->devices[i];
    if (!device->exchange_family) {
      return iree_make_status(
          IREE_STATUS_UNAVAILABLE,
          "pool '%.*s' names group device %" PRIhsz
          " (%.*s), which provisions no family that both transfers and "
          "executes atomics with a spare queue for a waiter",
          (int)binding.name.size, binding.name.data, i,
          (int)group->names[i].size, group->names[i].data);
    }
    out_qualification->members[out_qualification->member_count].device_index =
        (uint32_t)i;
    out_qualification->members[out_qualification->member_count].transfer =
        device->exchange_family;
    // Ordering state is executed against by the same lane that moves it: the
    // exchange family both stores a flag and waits on one.
    out_qualification->members[out_qualification->member_count].dispatch =
        device->exchange_family;
    ++out_qualification->member_count;
    if (!out_qualification->allocation_queue) {
      out_qualification->allocation_queue =
          loom_runtime_device_exchange_lane(device);
    }
    out_qualification->families[out_qualification->scope.family_count++] =
        (iree_hal_pool_family_access_t){
            .family = device->exchange_family,
            .usage =
                IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE,
            .atomics = {.queue = {.device_scope_32 = wait_store,
                                  .system_scope_32 = wait_store}},
        };
  }
  return iree_ok_status();
}

iree_status_t loom_runtime_device_group_create_pool_flags(
    loom_runtime_device_group_t* group, loom_runtime_pool_binding_t binding,
    loom_runtime_pool_t** out_pool) {
  *out_pool = NULL;
  IREE_RETURN_IF_ERROR(
      loom_runtime_device_group_validate_binding(group, binding));
  loom_runtime_device_group_qualification_t qualification;
  IREE_RETURN_IF_ERROR(
      loom_runtime_device_group_qualify_flags(group, binding, &qualification));
  // Fixed, unbudgeted, unsanitized, and automatically placed: a peer cannot
  // atomically reach storage required onto one member's physical device.
  const loom_runtime_pool_options_t options = {0};
  return loom_runtime_device_group_publish_pool(group, binding, &options,
                                                &qualification, out_pool);
}

//===----------------------------------------------------------------------===//
// Cross-device shard exchange
//===----------------------------------------------------------------------===//

// Ordering state of one participating device. The chain is device-local;
// nothing in an exchange waits on a semaphore another device signalled.
typedef struct loom_runtime_exchange_device_t {
  // Borrowed lane executing this device's recorded steps, distinct from the
  // lane its models dispatch on so a spinning wait cannot stall them.
  iree_hal_queue_t* queue;
  // Owned chain serializing those executions. Submissions are not FIFO, so
  // this chain, not submission order, is what keeps exactly one step - and
  // therefore exactly one shader spin - resident on this physical device.
  iree_hal_semaphore_t* semaphore;
  // Last value published on that chain.
  uint64_t value;
} loom_runtime_exchange_device_t;

// One ring step: the caller's regions and the command buffers that execute
// them, indexed by the sense a step runs with. Each command buffer holds the
// whole step - acquire wait, payload copy, release barrier, flag store - so
// executing it costs one submission and its copy can never issue ahead of the
// wait that orders it.
typedef struct loom_runtime_exchange_step_t {
  // Published and received regions, copied from the caller's plan.
  loom_runtime_exchange_shard_t shard;
  // Owned recordings for sense 0 and sense 1, both made before any exchange
  // runs and reused for the exchange's whole lifetime.
  iree_hal_command_buffer_t* commands[2];
} loom_runtime_exchange_step_t;

struct loom_runtime_exchange_t {
  // Allocator owning this plan and its copied shard regions.
  iree_allocator_t host_allocator;
  // Owned flag set, one page-granular slot per shard.
  iree_hal_buffer_t* flags;
  // Byte length of every shard tensor moved by one exchange.
  iree_device_size_t length;
  // Number of shards in ring order.
  iree_host_size_t shard_count;
  // Sense the next exchange runs with, alternating 0 and 1 forever. A recorded
  // command buffer carries immediate values, so ordering reverses sense instead
  // of counting ticks: nothing is reset inside a serving loop and no counter
  // wraps back under a slot that still holds a much larger value.
  uint32_t sense;
  // Ordering state indexed by group device record.
  loom_runtime_exchange_device_t devices[IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT];
  // Recorded steps in ring order.
  loom_runtime_exchange_step_t steps[];
};

// Value shard |index| stores when its step runs with |sense|. The last shard
// reverses the sense, which is what closes the ring and restores the whole set
// every two exchanges; every earlier shard passes the sense along unchanged.
static uint32_t loom_runtime_exchange_store_value(iree_host_size_t shard_count,
                                                  iree_host_size_t index,
                                                  uint32_t sense) {
  return index + 1 == shard_count ? 1u - sense : sense;
}

// Records one shard's whole step for one sense. The barrier between the copy
// and the store is load bearing: a transfer engine and the storing agent are
// independent agents with no implied ordering, so without it the flag could
// become visible before the payload it advertises.
static iree_status_t loom_runtime_exchange_record_step(
    loom_runtime_exchange_t* exchange, const iree_hal_queue_family_t* family,
    iree_host_size_t index, uint32_t sense,
    iree_hal_command_buffer_t** out_commands) {
  const iree_host_size_t next = (index + 1) % exchange->shard_count;
  const iree_host_size_t previous =
      (index + exchange->shard_count - 1) % exchange->shard_count;
  const loom_runtime_exchange_shard_t* source = &exchange->steps[index].shard;
  const loom_runtime_exchange_shard_t* target = &exchange->steps[next].shard;
  const iree_hal_atomic_wait_params_t wait = {
      .value = sense,
      .mask = UINT64_C(0xFFFFFFFF),
      .flags = IREE_HAL_ATOMIC_FLAG_ACQUIRE | IREE_HAL_ATOMIC_FLAG_SYSTEM_SCOPE,
      .width = IREE_HAL_ATOMIC_WIDTH_32,
      // Exact match, not a threshold. Sense reversal leaves the slot holding
      // the opposite value until this step's predecessor publishes, so a step
      // that somehow ran ahead blocks instead of passing on what is already
      // there and copying a payload nobody has written yet.
      .condition = IREE_HAL_ATOMIC_WAIT_CONDITION_EQUAL,
  };
  const iree_hal_atomic_store_params_t store = {
      .value = loom_runtime_exchange_store_value(exchange->shard_count, index,
                                                 sense),
      .flags = IREE_HAL_ATOMIC_FLAG_RELEASE | IREE_HAL_ATOMIC_FLAG_SYSTEM_SCOPE,
      .width = IREE_HAL_ATOMIC_WIDTH_32,
  };
  const iree_hal_barrier_t release = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_ATOMIC,
      .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
  };
  iree_hal_command_buffer_t* commands = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_create(
      family, IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT,
      IREE_HAL_COMMAND_CATEGORY_TRANSFER | IREE_HAL_COMMAND_CATEGORY_ATOMIC,
      /*binding_capacity=*/0, &commands));
  iree_status_t status = iree_hal_command_buffer_begin(commands);
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_atomic_wait(
        commands, /*source_stage_mask=*/0, IREE_HAL_EXECUTION_STAGE_TRANSFER,
        iree_hal_make_buffer_ref(exchange->flags,
                                 loom_runtime_pool_flag_offset(previous),
                                 sizeof(uint32_t)),
        wait);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_copy_buffer_linear(
        commands,
        iree_hal_make_buffer_ref(source->source, source->source_offset,
                                 exchange->length),
        iree_hal_make_buffer_ref(target->target, target->target_offset,
                                 exchange->length),
        IREE_HAL_COPY_FLAG_NONE);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_barrier(commands, &release);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_atomic_store(
        commands, IREE_HAL_EXECUTION_STAGE_TRANSFER, /*target_stage_mask=*/0,
        iree_hal_make_buffer_ref(exchange->flags,
                                 loom_runtime_pool_flag_offset(index),
                                 sizeof(uint32_t)),
        store);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_end(commands);
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_command_buffer_release(commands);
    return status;
  }
  *out_commands = commands;
  return iree_ok_status();
}

// Primes every slot through one member's own exchange lane and joins it, so no
// slot can be satisfied by whatever its reservation happened to contain. Shard
// 0's step waits for the last slot to hold sense 0 and every other step waits
// for its predecessor to store it, so the last slot starts at zero and every
// earlier one at one.
static iree_status_t loom_runtime_exchange_prime_flags(
    loom_runtime_exchange_t* exchange, loom_runtime_exchange_device_t* device) {
  const uint32_t one = 1;
  const uint32_t zero = 0;
  uint64_t primed = ++device->value;
  uint64_t closed = ++device->value;
  iree_hal_semaphore_t* semaphore = device->semaphore;
  const iree_hal_semaphore_list_t none = {0, NULL, NULL};
  const iree_hal_semaphore_list_t after_primed = {1, &semaphore, &primed};
  const iree_hal_semaphore_list_t after_closed = {1, &semaphore, &closed};
  IREE_RETURN_IF_ERROR(iree_hal_queue_fill_linear(
      device->queue, none, after_primed, exchange->flags, 0,
      (iree_device_size_t)exchange->shard_count * LOOM_RUNTIME_POOL_FLAG_STRIDE,
      &one, sizeof(one), /*barriers=*/NULL, IREE_HAL_FILL_FLAG_NONE));
  IREE_RETURN_IF_ERROR(iree_hal_queue_fill_linear(
      device->queue, after_primed, after_closed, exchange->flags,
      loom_runtime_pool_flag_offset(exchange->shard_count - 1), sizeof(zero),
      &zero, sizeof(zero), /*barriers=*/NULL, IREE_HAL_FILL_FLAG_NONE));
  return iree_hal_semaphore_list_wait(after_closed, iree_infinite_timeout(),
                                      IREE_ASYNC_WAIT_FLAG_NONE);
}

iree_status_t loom_runtime_exchange_create(
    loom_runtime_device_group_t* group, loom_runtime_pool_t* flags,
    iree_host_size_t shard_count, const loom_runtime_exchange_shard_t* shards,
    iree_device_size_t length, loom_runtime_exchange_t** out_exchange) {
  *out_exchange = NULL;
  if (!shard_count || shard_count > LOOM_RUNTIME_POOL_MAX_FLAG_SLOT_COUNT) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "exchange needs between 1 and %d shards, not %" PRIhsz,
        LOOM_RUNTIME_POOL_MAX_FLAG_SLOT_COUNT, shard_count);
  }
  if (!length) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "exchange needs a nonzero shard tensor length");
  }
  // Reachability is a property the flag pool already recorded; an exchange
  // never infers it from the owners a caller happens to name.
  const uint64_t mask =
      loom_runtime_device_group_pool_exchange_mask(group, flags);
  if (!mask) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "exchange flags must be a pool of this group");
  }
  for (iree_host_size_t i = 0; i < shard_count; ++i) {
    if (shards[i].device_index >= group->device_count ||
        !(mask & (UINT64_C(1) << shards[i].device_index))) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "shard %" PRIhsz
                              " names group device %u, which is outside the "
                              "flag pool's exchange membership",
                              i, shards[i].device_index);
    }
    if (!shards[i].source || !shards[i].target) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "shard %" PRIhsz " needs both a published and a received region", i);
    }
  }
  loom_runtime_exchange_t* exchange = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      group->host_allocator,
      sizeof(*exchange) + shard_count * sizeof(*exchange->steps),
      (void**)&exchange));
  exchange->host_allocator = group->host_allocator;
  exchange->length = length;
  exchange->shard_count = shard_count;
  for (iree_host_size_t i = 0; i < shard_count; ++i) {
    exchange->steps[i].shard = shards[i];
  }
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < shard_count && iree_status_is_ok(status);
       ++i) {
    loom_runtime_exchange_device_t* state =
        &exchange->devices[shards[i].device_index];
    if (state->queue) {
      continue;  // Already provisioned for an earlier shard of this owner.
    }
    loom_runtime_device_t* device = &group->devices[shards[i].device_index];
    if (!device->exchange_family) {
      status = iree_make_status(
          IREE_STATUS_UNAVAILABLE,
          "group device %u provisions no family that both transfers and "
          "executes atomics with a spare queue for the exchange",
          shards[i].device_index);
      break;
    }
    // Every step this device owns executes on one lane, chained on one
    // semaphore, so however many shards it carries only one of its waits is
    // ever resident.
    state->queue = loom_runtime_device_exchange_lane(device);
    status = iree_hal_semaphore_create(
        device->handle, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
        IREE_HAL_SEMAPHORE_FLAG_NONE, &state->semaphore);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_pool_allocate_buffer(
        loom_runtime_pool_storage(flags),
        loom_runtime_pool_flag_reservation(shard_count),
        iree_infinite_timeout(), &exchange->flags);
  }
  // Both senses of every step are recorded once, before any exchange runs: a
  // recording is reusable and carries immediate values, so the only per-
  // exchange host work left is one submission per shard.
  for (iree_host_size_t i = 0; i < shard_count && iree_status_is_ok(status);
       ++i) {
    const loom_runtime_device_t* device =
        &group->devices[shards[i].device_index];
    for (uint32_t sense = 0; sense < 2 && iree_status_is_ok(status); ++sense) {
      status = loom_runtime_exchange_record_step(
          exchange, device->exchange_family, i, sense,
          &exchange->steps[i].commands[sense]);
      if (!iree_status_is_ok(status)) {
        status = iree_status_annotate_f(
            status, "recording shard %" PRIhsz " of %" PRIhsz " for sense %u",
            i, shard_count, sense);
      }
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_exchange_prime_flags(
        exchange, &exchange->devices[shards[0].device_index]);
  }
  if (iree_status_is_ok(status)) {
    *out_exchange = exchange;
  } else {
    loom_runtime_exchange_free(exchange);
  }
  return status;
}

void loom_runtime_exchange_free(loom_runtime_exchange_t* exchange) {
  if (!exchange) {
    return;
  }
  for (iree_host_size_t i = 0; i < exchange->shard_count; ++i) {
    iree_hal_command_buffer_release(exchange->steps[i].commands[0]);
    iree_hal_command_buffer_release(exchange->steps[i].commands[1]);
  }
  iree_hal_buffer_release(exchange->flags);
  for (iree_host_size_t i = 0; i < IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT; ++i) {
    iree_hal_semaphore_release(exchange->devices[i].semaphore);
  }
  iree_allocator_free(exchange->host_allocator, exchange);
}

iree_status_t loom_runtime_exchange_submit(loom_runtime_exchange_t* exchange,
                                           uint32_t* out_sense) {
  *out_sense = 0;
  const uint32_t sense = exchange->sense;
  const iree_hal_semaphore_list_t none = {0, NULL, NULL};
  // Ring order, so a device owning several shards executes its steps in the
  // order the ring visits them. Each device's own chain is what serializes
  // them, since submissions are not FIFO; and because each step's wait sits in
  // the same command buffer as the copy it guards, the next exchange's copy on
  // this device cannot issue before this exchange's step retired here.
  for (iree_host_size_t i = 0; i < exchange->shard_count; ++i) {
    loom_runtime_exchange_device_t* owner =
        &exchange->devices[exchange->steps[i].shard.device_index];
    uint64_t previous = owner->value;
    uint64_t published = ++owner->value;
    iree_hal_semaphore_t* semaphore = owner->semaphore;
    const iree_hal_semaphore_list_t chain = {1, &semaphore, &previous};
    const iree_hal_semaphore_list_t signal = {1, &semaphore, &published};
    IREE_RETURN_IF_ERROR(
        iree_hal_queue_execute(owner->queue, previous ? chain : none, signal,
                               exchange->steps[i].commands[sense],
                               iree_hal_buffer_binding_table_empty(),
                               IREE_HAL_QUEUE_EXECUTE_FLAG_NONE));
  }
  for (iree_host_size_t i = 0; i < IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT; ++i) {
    if (!exchange->devices[i].queue) {
      continue;
    }
    IREE_RETURN_IF_ERROR(iree_hal_queue_flush(exchange->devices[i].queue));
  }
  exchange->sense = 1u - sense;
  *out_sense = sense;
  return iree_ok_status();
}

iree_status_t loom_runtime_exchange_await(loom_runtime_exchange_t* exchange,
                                          iree_timeout_t timeout) {
  iree_hal_semaphore_t* semaphores[IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT];
  uint64_t values[IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT];
  iree_host_size_t count = 0;
  for (iree_host_size_t i = 0; i < IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT; ++i) {
    const loom_runtime_exchange_device_t* device = &exchange->devices[i];
    if (!device->value) {
      continue;
    }
    semaphores[count] = device->semaphore;
    values[count++] = device->value;
  }
  if (!count) {
    return iree_ok_status();
  }
  const iree_hal_semaphore_list_t list = {count, semaphores, values};
  return iree_hal_semaphore_list_wait(list, timeout, IREE_ASYNC_WAIT_FLAG_NONE);
}

iree_hal_buffer_t* loom_runtime_exchange_flags(
    const loom_runtime_exchange_t* exchange) {
  return exchange->flags;
}

uint32_t loom_runtime_exchange_flag_value(
    const loom_runtime_exchange_t* exchange, iree_host_size_t shard_index,
    uint32_t sense) {
  return loom_runtime_exchange_store_value(exchange->shard_count, shard_index,
                                           sense);
}

uint64_t loom_runtime_device_group_pool_exchange_mask(
    const loom_runtime_device_group_t* group, const loom_runtime_pool_t* pool) {
  for (iree_host_size_t i = 0; i < group->pool_count; ++i) {
    if (group->pools[i] == pool) {
      return group->pool_bindings[i].device_mask;
    }
  }
  return 0;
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

iree_hal_queue_t* loom_runtime_device_dispatch_queue(
    const loom_runtime_device_t* device) {
  return device->dispatch;
}

iree_hal_queue_t* loom_runtime_device_transfer_queue(
    const loom_runtime_device_t* device) {
  return device->transfer;
}

iree_hal_queue_t* loom_runtime_device_exchange_queue(
    const loom_runtime_device_t* device) {
  return device->exchange_family ? loom_runtime_device_exchange_lane(device)
                                 : NULL;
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
    const loomc_sanitizer_options_t* sanitizer,
    loom_runtime_compilation_report_t* report, loom_runtime_jit_t** out_jit) {
  return loom_runtime_jit_create_cached(device->jit_cache, device->owner->host,
                                        sources, sanitizer, report, out_jit);
}
