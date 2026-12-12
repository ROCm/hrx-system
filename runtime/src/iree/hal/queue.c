// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/queue.h"

#include <inttypes.h>
#include <string.h>

#include "iree/hal/buffer.h"
#include "iree/hal/buffer_allocation.h"
#include "iree/hal/command_buffer.h"
#include "iree/hal/detail.h"
#include "iree/hal/device.h"
#include "iree/hal/executable.h"
#include "iree/hal/file.h"
#include "iree/hal/pool.h"
#include "iree/hal/semaphore.h"
#include "iree/hal/virtual_buffer.h"

#define _VTABLE_DISPATCH(queue, method_name) \
  IREE_HAL_VTABLE_DISPATCH(queue, iree_hal_queue, method_name)

//===----------------------------------------------------------------------===//
// iree_hal_queue_family_t
//===----------------------------------------------------------------------===//

IREE_API_EXPORT void iree_hal_queue_params_initialize(
    iree_hal_queue_params_t* out_params) {
  IREE_ASSERT_ARGUMENT(out_params);
  memset(out_params, 0, sizeof(*out_params));
  out_params->priority = IREE_HAL_QUEUE_PRIORITY_NORMAL;
}

IREE_API_EXPORT iree_hal_device_t* iree_hal_queue_family_device(
    const iree_hal_queue_family_t* queue_family) {
  IREE_ASSERT_ARGUMENT(queue_family);
  return queue_family->device;
}

IREE_API_EXPORT iree_hal_queue_family_ordinal_t
iree_hal_queue_family_ordinal(const iree_hal_queue_family_t* queue_family) {
  IREE_ASSERT_ARGUMENT(queue_family);
  return queue_family->ordinal;
}

IREE_API_EXPORT const iree_hal_queue_family_spec_t* iree_hal_queue_family_spec(
    const iree_hal_queue_family_t* queue_family) {
  IREE_ASSERT_ARGUMENT(queue_family);
  return queue_family->spec;
}

IREE_API_EXPORT void iree_hal_queue_family_initialize(
    iree_hal_device_t* device, iree_hal_queue_family_ordinal_t ordinal,
    const iree_hal_queue_family_spec_t* spec,
    iree_hal_queue_family_t* out_queue_family) {
  IREE_ASSERT_ARGUMENT(spec);
  IREE_ASSERT_ARGUMENT(out_queue_family);
  out_queue_family->device = device;
  out_queue_family->ordinal = ordinal;
  out_queue_family->spec = spec;
  out_queue_family->memory.domain = NULL;
  out_queue_family->memory.queue_scope_id = UINT32_MAX;
}

//===----------------------------------------------------------------------===//
// iree_hal_queue_t
//===----------------------------------------------------------------------===//

IREE_HAL_API_RETAIN_RELEASE(queue);

static iree_status_t iree_hal_queue_validate_params(
    const iree_hal_queue_family_spec_t* family_spec,
    const iree_hal_queue_params_t* params) {
  bool priority_supported = false;
  for (iree_host_size_t i = 0; i < family_spec->priority_count; ++i) {
    priority_supported |= family_spec->priorities[i] == params->priority;
  }
  if (IREE_UNLIKELY(!priority_supported)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "queue priority %" PRId32
                            " is not supported by the queue family",
                            params->priority);
  }
  if (IREE_UNLIKELY(params->features &
                    ~family_spec->supported_queue_features)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "queue feature bits 0x%016" PRIx64
        " are not supported by the queue family",
        params->features & ~family_spec->supported_queue_features);
  }

  if (IREE_UNLIKELY((uint32_t)params->placement >
                        IREE_HAL_QUEUE_PLACEMENT_DEVICE_LOCAL ||
                    (params->placement != IREE_HAL_QUEUE_PLACEMENT_DEFAULT &&
                     !(family_spec->placement_capabilities &
                       (1u << params->placement))))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "queue placement %u is not supported by the family",
                            (uint32_t)params->placement);
  }

  const iree_hal_queue_execution_resource_list_t resources =
      params->execution_resources;
  if (IREE_UNLIKELY(resources.count && !resources.ordinals)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "queue execution-resource list has count %" PRIhsz
                            " but NULL storage",
                            resources.count);
  }
  for (iree_host_size_t i = 0; i < resources.count; ++i) {
    const iree_hal_queue_execution_resource_ordinal_t resource_ordinal =
        resources.ordinals[i];
    if (IREE_UNLIKELY(i > 0 && resource_ordinal <= resources.ordinals[i - 1])) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "queue execution-resource ordinals must be sorted and unique");
    }
    if (IREE_UNLIKELY(resource_ordinal >=
                      family_spec->execution_resource_count)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "queue execution-resource ordinal %u is outside family resource "
          "count %" PRIhsz,
          resource_ordinal, family_spec->execution_resource_count);
    }
  }
  if (resources.count) {
    for (iree_host_size_t group_ordinal = 0;
         group_ordinal < family_spec->execution_resource_group_count;
         ++group_ordinal) {
      iree_host_size_t selected_resource_count = 0;
      for (iree_host_size_t i = 0; i < resources.count; ++i) {
        selected_resource_count +=
            family_spec->execution_resources[resources.ordinals[i]]
                .group_ordinal == group_ordinal;
      }
      const uint32_t minimum_selected_resource_count =
          family_spec->execution_resource_groups[group_ordinal]
              .minimum_selected_resource_count;
      if (IREE_UNLIKELY(selected_resource_count <
                        minimum_selected_resource_count)) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "queue execution-resource group %" PRIhsz
            " requires at least %u selections but the request has %" PRIhsz,
            group_ordinal, minimum_selected_resource_count,
            selected_resource_count);
      }
    }
  }
  return iree_ok_status();
}

// Canonicalizes semantically equivalent queue parameter representations.
// |params| must have already been validated against |family_spec|.
static iree_hal_queue_params_t iree_hal_queue_canonicalize_params(
    const iree_hal_queue_family_spec_t* family_spec,
    const iree_hal_queue_params_t* params) {
  iree_hal_queue_params_t canonical_params = *params;
  if (params->execution_resources.count !=
      family_spec->execution_resource_count) {
    return canonical_params;
  }
  for (iree_host_size_t i = 0; i < params->execution_resources.count; ++i) {
    if (params->execution_resources.ordinals[i] !=
        (iree_hal_queue_execution_resource_ordinal_t)i) {
      return canonical_params;
    }
  }
  canonical_params.execution_resources =
      (iree_hal_queue_execution_resource_list_t){0};
  return canonical_params;
}

static bool iree_hal_queue_params_equal(const iree_hal_queue_params_t* expected,
                                        const iree_hal_queue_t* actual) {
  if (expected->priority != iree_hal_queue_priority(actual) ||
      expected->features != iree_hal_queue_features(actual) ||
      (expected->placement != IREE_HAL_QUEUE_PLACEMENT_DEFAULT &&
       expected->placement != iree_hal_queue_placement(actual))) {
    return false;
  }
  const iree_hal_queue_execution_resource_list_t actual_resources =
      iree_hal_queue_execution_resources(actual);
  if (IREE_UNLIKELY(actual_resources.count && !actual_resources.ordinals)) {
    return false;
  }
  return expected->execution_resources.count == actual_resources.count &&
         (actual_resources.count == 0 ||
          memcmp(expected->execution_resources.ordinals,
                 actual_resources.ordinals,
                 actual_resources.count * sizeof(*actual_resources.ordinals)) ==
              0);
}

IREE_API_EXPORT iree_status_t iree_hal_queue_acquire(
    const iree_hal_queue_family_t* queue_family,
    const iree_hal_queue_params_t* params, iree_hal_queue_t** out_queue) {
  return iree_hal_queue_acquire_with_flags(
      queue_family, params, IREE_HAL_QUEUE_ACQUIRE_FLAG_NONE, out_queue);
}

IREE_API_EXPORT iree_status_t iree_hal_queue_acquire_with_flags(
    const iree_hal_queue_family_t* queue_family,
    const iree_hal_queue_params_t* params, iree_hal_queue_acquire_flags_t flags,
    iree_hal_queue_t** out_queue) {
  IREE_ASSERT_ARGUMENT(queue_family);
  IREE_ASSERT_ARGUMENT(params);
  IREE_ASSERT_ARGUMENT(out_queue);
  if (IREE_UNLIKELY(flags &
                    ~IREE_HAL_QUEUE_ACQUIRE_FLAG_WAIT_FOR_RETIRING_CAPACITY)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported queue acquisition flags");
  }

  const iree_hal_queue_family_spec_t* family_spec =
      iree_hal_queue_family_spec(queue_family);
  IREE_RETURN_IF_ERROR(iree_hal_queue_validate_params(family_spec, params));
  const iree_hal_queue_params_t canonical_params =
      iree_hal_queue_canonicalize_params(family_spec, params);
  if (IREE_UNLIKELY(!iree_any_bit_set(
          family_spec->flags,
          IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_DYNAMIC_ACQUISITION))) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "queue family does not support dynamic acquisition");
  }

  iree_hal_device_t* device = iree_hal_queue_family_device(queue_family);
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_queue_t* queue = NULL;
  iree_status_t status =
      IREE_HAL_VTABLE_DISPATCH(device, iree_hal_device, acquire_queue)(
          device, queue_family, &canonical_params, flags, &queue);
  if (iree_status_is_ok(status) &&
      IREE_UNLIKELY(!queue || iree_hal_queue_family(queue) != queue_family ||
                    !iree_hal_queue_params_equal(&canonical_params, queue))) {
    status = iree_make_status(
        IREE_STATUS_INTERNAL,
        "device did not acquire a queue with the exact requested properties");
  }
  if (iree_status_is_ok(status)) {
    *out_queue = queue;
  } else {
    iree_hal_queue_release(queue);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT const iree_hal_queue_family_t* iree_hal_queue_family(
    const iree_hal_queue_t* queue) {
  IREE_ASSERT_ARGUMENT(queue);
  return queue->queue_family;
}

IREE_API_EXPORT iree_hal_queue_priority_t
iree_hal_queue_priority(const iree_hal_queue_t* queue) {
  IREE_ASSERT_ARGUMENT(queue);
  return queue->priority;
}

IREE_API_EXPORT iree_hal_queue_placement_t
iree_hal_queue_placement(const iree_hal_queue_t* queue) {
  IREE_ASSERT_ARGUMENT(queue);
  return queue->placement;
}

IREE_API_EXPORT iree_hal_queue_feature_flags_t
iree_hal_queue_features(const iree_hal_queue_t* queue) {
  IREE_ASSERT_ARGUMENT(queue);
  return queue->features;
}

IREE_API_EXPORT iree_hal_queue_execution_resource_list_t
iree_hal_queue_execution_resources(const iree_hal_queue_t* queue) {
  IREE_ASSERT_ARGUMENT(queue);
  return queue->execution_resources;
}

static iree_status_t iree_hal_queue_validate_semaphore_list(
    const char* usage, const iree_hal_semaphore_list_t semaphore_list) {
  if (IREE_UNLIKELY(semaphore_list.count && (!semaphore_list.semaphores ||
                                             !semaphore_list.payload_values))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "%s semaphore list storage is null", usage);
  }
  for (iree_host_size_t i = 0; i < semaphore_list.count; ++i) {
    if (IREE_UNLIKELY(!semaphore_list.semaphores[i])) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "%s semaphore %" PRIhsz " is null", usage, i);
    }
    if (IREE_UNLIKELY(semaphore_list.payload_values[i] >
                      IREE_HAL_SEMAPHORE_MAX_VALUE)) {
      return iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "%s semaphore %" PRIhsz " payload value %" PRIu64
          " exceeds the maximum HAL semaphore value %" PRIu64,
          usage, i, semaphore_list.payload_values[i],
          (uint64_t)IREE_HAL_SEMAPHORE_MAX_VALUE);
    }
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_queue_validate_family_access(
    const iree_hal_queue_t* queue,
    iree_hal_queue_family_affinity_t queue_family_affinity) {
  const iree_hal_queue_family_ordinal_t queue_family_ordinal =
      iree_hal_queue_family_ordinal(iree_hal_queue_family(queue));
  if (IREE_UNLIKELY(
          queue_family_ordinal >= IREE_HAL_MAX_QUEUE_FAMILIES ||
          (!iree_hal_queue_family_affinity_is_any(queue_family_affinity) &&
           !iree_any_bit_set(
               queue_family_affinity,
               iree_hal_make_queue_family_affinity(queue_family_ordinal))))) {
    return iree_make_status(
        IREE_STATUS_PERMISSION_DENIED,
        "queue family %u cannot access a resource with family affinity "
        "0x%016" PRIx64,
        queue_family_ordinal, queue_family_affinity);
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_queue_validate_barrier_list(
    const iree_hal_queue_t* queue, const iree_hal_barrier_list_t* barriers) {
  if (!barriers) {
    return iree_ok_status();
  }
  if (IREE_UNLIKELY(barriers->count && !barriers->values)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "queue barrier list storage is null");
  }
  for (iree_host_size_t i = 0; i < barriers->count; ++i) {
    const iree_hal_barrier_t* barrier = &barriers->values[i];
    IREE_RETURN_IF_ERROR(
        iree_hal_barrier_validate(barrier, iree_hal_queue_family(queue)));
    for (iree_host_size_t j = 0; j < barrier->buffer_barrier_count; ++j) {
      const iree_hal_buffer_ref_t ref = barrier->buffer_barriers[j].buffer_ref;
      if (IREE_UNLIKELY(!ref.buffer)) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "queue barriers require direct buffer references");
      }
      IREE_RETURN_IF_ERROR(
          iree_hal_buffer_validate_range(ref.buffer, ref.offset, ref.length));
      IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_family_usage(
          ref.buffer, iree_hal_queue_family(queue),
          IREE_HAL_BUFFER_USAGE_NONE));
      const iree_hal_memory_transition_recipe_t* recipe =
          barrier->buffer_barriers[j].recipe;
      const uint32_t effects = recipe ? recipe->effects.bits : 0;
      const iree_hal_memory_access_t access =
          ((effects & IREE_HAL_MEMORY_EFFECT_HOST_FLUSH)
               ? IREE_HAL_MEMORY_ACCESS_WRITE
               : 0) |
          ((effects & IREE_HAL_MEMORY_EFFECT_HOST_INVALIDATE)
               ? IREE_HAL_MEMORY_ACCESS_READ
               : 0);
      if (access) {
        IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_access(
            iree_hal_buffer_allowed_access(ref.buffer), access));
      }
    }
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_queue_validate_barriers(
    const iree_hal_queue_t* queue, const iree_hal_queue_barriers_t* barriers) {
  if (!barriers) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      iree_hal_queue_validate_barrier_list(queue, barriers->before));
  return iree_hal_queue_validate_barrier_list(queue, barriers->after);
}

IREE_API_EXPORT iree_status_t
iree_hal_queue_barrier(iree_hal_queue_t* queue,
                       const iree_hal_semaphore_list_t wait_semaphore_list,
                       const iree_hal_semaphore_list_t signal_semaphore_list,
                       const iree_hal_queue_barriers_t* barriers,
                       iree_hal_queue_barrier_flags_t flags) {
  IREE_TRACE_ZONE_BEGIN(z0);
  if (IREE_UNLIKELY(!queue)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "queue is null"));
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_barriers(queue, barriers));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_semaphore_list("wait", wait_semaphore_list));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, iree_hal_queue_validate_semaphore_list(
                                            "signal", signal_semaphore_list));
  if (IREE_UNLIKELY(flags != IREE_HAL_QUEUE_BARRIER_FLAG_NONE)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "unsupported queue barrier flags: 0x%016" PRIx64,
                             flags));
  }
  iree_status_t status = _VTABLE_DISPATCH(queue, barrier)(
      queue, wait_semaphore_list, signal_semaphore_list, barriers, flags);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t
iree_hal_queue_execute(iree_hal_queue_t* queue,
                       const iree_hal_semaphore_list_t wait_semaphore_list,
                       const iree_hal_semaphore_list_t signal_semaphore_list,
                       iree_hal_command_buffer_t* command_buffer,
                       iree_hal_buffer_binding_table_t binding_table,
                       iree_hal_queue_execute_flags_t flags) {
  IREE_TRACE_ZONE_BEGIN(z0);
  const iree_hal_queue_execute_flags_t known_flags =
      IREE_HAL_QUEUE_EXECUTE_FLAG_BORROW_BINDING_TABLE_LIFETIME;
  if (IREE_UNLIKELY(!queue)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "queue is null"));
  } else if (IREE_UNLIKELY(!command_buffer)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "command buffer is null"));
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_semaphore_list("wait", wait_semaphore_list));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, iree_hal_queue_validate_semaphore_list(
                                            "signal", signal_semaphore_list));
  if (IREE_UNLIKELY(iree_any_bit_set(flags, ~known_flags))) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "unsupported queue execute flags: 0x%016" PRIx64,
                             flags));
  }
  if (IREE_UNLIKELY(iree_hal_command_buffer_queue_family(command_buffer) !=
                    iree_hal_queue_family(queue))) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(
                IREE_STATUS_INVALID_ARGUMENT,
                "command buffer family %u does not match queue family %u",
                iree_hal_queue_family_ordinal(
                    iree_hal_command_buffer_queue_family(command_buffer)),
                iree_hal_queue_family_ordinal(iree_hal_queue_family(queue))));
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_command_buffer_validate_submission(command_buffer,
                                                      binding_table));
  iree_status_t status = _VTABLE_DISPATCH(queue, execute)(
      queue, wait_semaphore_list, signal_semaphore_list, command_buffer,
      binding_table, flags);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t
iree_hal_queue_host_call(iree_hal_queue_t* queue,
                         const iree_hal_semaphore_list_t wait_semaphore_list,
                         const iree_hal_semaphore_list_t signal_semaphore_list,
                         iree_hal_host_call_t call, const uint64_t args[4],
                         iree_hal_host_call_flags_t flags) {
  IREE_TRACE_ZONE_BEGIN(z0);
  const iree_hal_host_call_flags_t known_flags =
      IREE_HAL_HOST_CALL_FLAG_NON_BLOCKING |
      IREE_HAL_HOST_CALL_FLAG_WAIT_ACTIVE | IREE_HAL_HOST_CALL_FLAG_RELAXED;
  if (IREE_UNLIKELY(!queue)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "queue is null"));
  } else if (IREE_UNLIKELY(!call.fn)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "host call function is null"));
  } else if (IREE_UNLIKELY(!args)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "host call arguments are null"));
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_semaphore_list("wait", wait_semaphore_list));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, iree_hal_queue_validate_semaphore_list(
                                            "signal", signal_semaphore_list));
  if (IREE_UNLIKELY(iree_any_bit_set(flags, ~known_flags))) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0,
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "unsupported host call flags: 0x%016" PRIx64, flags));
  }
  iree_status_t status = _VTABLE_DISPATCH(queue, host_call)(
      queue, wait_semaphore_list, signal_semaphore_list, call, args, flags);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t iree_hal_queue_map(
    iree_hal_queue_t* queue, iree_hal_semaphore_list_t waits,
    iree_hal_semaphore_list_t signals, iree_host_size_t mapping_count,
    const iree_hal_memory_mapping_t* mappings,
    iree_hal_queue_map_flags_t flags) {
  if (!queue || (mapping_count && !mappings) ||
      iree_any_bit_set(flags, ~IREE_HAL_QUEUE_MAP_FLAG_BORROW_BUFFERS)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid mapping queue, array or flags");
  }
  IREE_RETURN_IF_ERROR(iree_hal_queue_validate_semaphore_list("wait", waits));
  IREE_RETURN_IF_ERROR(
      iree_hal_queue_validate_semaphore_list("signal", signals));
  IREE_TRACE_ZONE_BEGIN(z0);
  const iree_hal_queue_vtable_t* vtable =
      (const iree_hal_queue_vtable_t*)queue->resource.vtable;
  iree_status_t status =
      vtable->map
          ? vtable->map(queue, waits, signals, mapping_count, mappings, flags)
          : iree_hal_memory_mapping_queue_map(queue, waits, signals,
                                              mapping_count, mappings, flags);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t iree_hal_queue_query_dispatch_concurrency(
    iree_hal_queue_t* queue, iree_hal_executable_t* executable,
    iree_hal_executable_function_t function,
    iree_hal_queue_dispatch_concurrency_params_t params,
    iree_hal_queue_dispatch_concurrency_flags_t flags,
    iree_hal_queue_dispatch_concurrency_t* out_concurrency) {
  IREE_TRACE_ZONE_BEGIN(z0);
  if (IREE_UNLIKELY(!queue)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "queue is null"));
  } else if (IREE_UNLIKELY(!executable)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "dispatch executable is null"));
  } else if (IREE_UNLIKELY(!out_concurrency)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "dispatch concurrency output is null"));
  } else if (IREE_UNLIKELY(iree_hal_executable_queue_family(executable) !=
                           iree_hal_queue_family(queue))) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(
                IREE_STATUS_INVALID_ARGUMENT,
                "executable queue family %u does not match query queue "
                "family %u",
                iree_hal_queue_family_ordinal(
                    iree_hal_executable_queue_family(executable)),
                iree_hal_queue_family_ordinal(iree_hal_queue_family(queue))));
  } else if (IREE_UNLIKELY(params.workgroup_size[0] == 0 ||
                           params.workgroup_size[1] == 0 ||
                           params.workgroup_size[2] == 0)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "dispatch concurrency workgroup dimensions must "
                             "all be non-zero"));
  } else if (IREE_UNLIKELY(flags !=
                           IREE_HAL_QUEUE_DISPATCH_CONCURRENCY_FLAG_NONE)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(
                IREE_STATUS_INVALID_ARGUMENT,
                "unsupported queue dispatch concurrency flags: 0x%016" PRIx64,
                flags));
  }

  iree_hal_queue_dispatch_concurrency_t concurrency = {0};
  iree_status_t status = _VTABLE_DISPATCH(queue, query_dispatch_concurrency)(
      queue, executable, function, params, flags, &concurrency);
  if (iree_status_is_ok(status) &&
      IREE_UNLIKELY(concurrency.scheduling_domain_count == 0)) {
    status = iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "queue returned dispatch concurrency with no scheduling domains");
  }
  if (iree_status_is_ok(status)) {
    *out_concurrency = concurrency;
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static iree_status_t iree_hal_queue_validate_dispatch_indirect_parameters(
    iree_hal_queue_t* queue, iree_hal_buffer_ref_t parameters,
    iree_hal_dispatch_flags_t flags) {
  if (IREE_UNLIKELY(parameters.reserved != 0 || parameters.buffer_slot != 0 ||
                    !parameters.buffer)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "queue dispatch indirect parameters must use a direct non-null "
        "buffer reference");
  }
  const iree_device_size_t required_byte_length =
      iree_hal_dispatch_indirect_parameters_required_byte_length(flags);
  const iree_device_size_t required_alignment =
      iree_hal_dispatch_indirect_parameters_required_alignment(flags);
  iree_device_size_t absolute_offset = 0;
  if (IREE_UNLIKELY(!iree_device_size_checked_add(
          iree_hal_buffer_byte_offset(parameters.buffer), parameters.offset,
          &absolute_offset))) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "queue dispatch indirect parameter address overflows device size");
  }
  if (IREE_UNLIKELY((absolute_offset % required_alignment) != 0)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "queue dispatch indirect parameter address is not %" PRIdsz
        "-byte aligned",
        required_alignment);
  }
  if (IREE_UNLIKELY(parameters.length != IREE_HAL_WHOLE_BUFFER &&
                    parameters.length < required_byte_length)) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "queue dispatch indirect parameter buffer requires at least %" PRIdsz
        " bytes",
        required_byte_length);
  }
  IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_memory_type(
      iree_hal_buffer_memory_type(parameters.buffer),
      IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE));
  IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_family_usage(
      parameters.buffer, iree_hal_queue_family(queue),
      IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS));
  IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_access(
      iree_hal_buffer_allowed_access(parameters.buffer),
      IREE_HAL_MEMORY_ACCESS_READ));
  return iree_hal_buffer_validate_range(parameters.buffer, parameters.offset,
                                        required_byte_length);
}

IREE_API_EXPORT iree_status_t iree_hal_queue_dispatch(
    iree_hal_queue_t* queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_executable_t* executable, iree_hal_executable_function_t function,
    const iree_hal_dispatch_config_t config, iree_const_byte_span_t constants,
    const iree_hal_buffer_ref_list_t bindings,
    const iree_hal_queue_barriers_t* barriers,
    iree_hal_dispatch_flags_t flags) {
  IREE_TRACE_ZONE_BEGIN(z0);
  if (IREE_UNLIKELY(!queue)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "queue is null"));
  } else if (IREE_UNLIKELY(!executable)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "dispatch executable is null"));
  } else if (IREE_UNLIKELY(iree_hal_executable_queue_family(executable) !=
                           iree_hal_queue_family(queue))) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(
                IREE_STATUS_INVALID_ARGUMENT,
                "executable queue family %u does not match dispatch queue "
                "family %u",
                iree_hal_queue_family_ordinal(
                    iree_hal_executable_queue_family(executable)),
                iree_hal_queue_family_ordinal(iree_hal_queue_family(queue))));
  } else if (IREE_UNLIKELY(constants.data_length && !constants.data)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "dispatch constant storage is null"));
  } else if (IREE_UNLIKELY(bindings.count && !bindings.values)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "dispatch binding storage is null"));
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_barriers(queue, barriers));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_semaphore_list("wait", wait_semaphore_list));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, iree_hal_queue_validate_semaphore_list(
                                            "signal", signal_semaphore_list));
  if (IREE_UNLIKELY(iree_any_bit_set(flags, ~IREE_HAL_DISPATCH_FLAGS_KNOWN))) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0,
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "unsupported dispatch flags: 0x%016" PRIx64, flags));
  }
  const iree_hal_dispatch_flags_t indirect_parameter_flags =
      flags & (IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_PARAMETERS |
               IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_PARAMETERS);
  if (IREE_UNLIKELY(indirect_parameter_flags ==
                    (IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_PARAMETERS |
                     IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_PARAMETERS))) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0,
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "dispatch cannot use both static and dynamic indirect "
                         "parameters"));
  }
  if (IREE_UNLIKELY(indirect_parameter_flags &&
                    iree_any_bit_set(
                        flags, IREE_HAL_DISPATCH_FLAG_EXACT_WORKITEM_COUNT))) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(
                IREE_STATUS_INVALID_ARGUMENT,
                "exact work-item counts conflict with indirect parameters"));
  }
  if (IREE_UNLIKELY(
          iree_any_bit_set(flags, IREE_HAL_DISPATCH_FLAG_COOPERATIVE) &&
          !iree_any_bit_set(
              iree_hal_queue_features(queue),
              IREE_HAL_QUEUE_FEATURE_FLAG_COOPERATIVE_DISPATCH))) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(
                IREE_STATUS_FAILED_PRECONDITION,
                "cooperative dispatch requires a cooperative-capable queue"));
  }
  if (indirect_parameter_flags) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_hal_queue_validate_dispatch_indirect_parameters(
                queue, config.workgroup_count_ref, flags));
  }
  iree_status_t status = _VTABLE_DISPATCH(queue, dispatch)(
      queue, wait_semaphore_list, signal_semaphore_list, executable, function,
      config, constants, bindings, barriers, flags);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static iree_status_t iree_hal_queue_validate_atomic_target(
    const iree_hal_queue_t* queue, iree_hal_buffer_t* target_buffer,
    iree_device_size_t target_offset, iree_hal_atomic_width_t width,
    iree_hal_atomic_target_error_mode_t target_error_mode,
    iree_hal_buffer_usage_t usage, iree_hal_memory_access_t access) {
  const iree_device_size_t byte_count = iree_hal_atomic_width_byte_count(width);
  if (IREE_UNLIKELY(target_offset > IREE_DEVICE_SIZE_MAX - byte_count)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "atomic target range overflows device size");
  }
  IREE_RETURN_IF_ERROR(
      iree_hal_buffer_validate_range(target_buffer, target_offset, byte_count));
  IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_family_usage(
      target_buffer, iree_hal_queue_family(queue), usage));
  IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_access(
      iree_hal_buffer_allowed_access(target_buffer), access));
  IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_memory_type(
      iree_hal_buffer_memory_type(target_buffer),
      IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE));

  const iree_device_size_t absolute_offset =
      iree_hal_buffer_byte_offset(target_buffer) + target_offset;
  if (IREE_UNLIKELY((absolute_offset % byte_count) != 0)) {
    const iree_status_code_t status_code =
        target_error_mode == IREE_HAL_ATOMIC_TARGET_ERROR_MODE_INCOMPATIBLE
            ? IREE_STATUS_INCOMPATIBLE
            : IREE_STATUS_INVALID_ARGUMENT;
    return iree_make_status(status_code,
                            "atomic target address is not naturally aligned "
                            "(absolute_offset=%" PRIdsz ", alignment=%" PRIdsz
                            ")",
                            absolute_offset, byte_count);
  }
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t iree_hal_queue_atomic_wait(
    iree_hal_queue_t* queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    iree_hal_atomic_wait_params_t params,
    const iree_hal_queue_barriers_t* barriers) {
  IREE_TRACE_ZONE_BEGIN(z0);
  if (IREE_UNLIKELY(!queue)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "queue is null"));
  } else if (IREE_UNLIKELY(!target_buffer)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "atomic target buffer is null"));
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_barriers(queue, barriers));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_semaphore_list("wait", wait_semaphore_list));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, iree_hal_queue_validate_semaphore_list(
                                            "signal", signal_semaphore_list));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_atomic_wait_params_validate(params));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_atomic_target(
              queue, target_buffer, target_offset, params.width,
              params.target_error_mode, IREE_HAL_BUFFER_USAGE_STORAGE_READ,
              IREE_HAL_MEMORY_ACCESS_READ));
  iree_status_t status = _VTABLE_DISPATCH(queue, atomic_wait)(
      queue, wait_semaphore_list, signal_semaphore_list, target_buffer,
      target_offset, params, barriers);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t iree_hal_queue_atomic_store(
    iree_hal_queue_t* queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    iree_hal_atomic_store_params_t params,
    const iree_hal_queue_barriers_t* barriers) {
  IREE_TRACE_ZONE_BEGIN(z0);
  if (IREE_UNLIKELY(!queue)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "queue is null"));
  } else if (IREE_UNLIKELY(!target_buffer)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "atomic target buffer is null"));
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_barriers(queue, barriers));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_semaphore_list("wait", wait_semaphore_list));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, iree_hal_queue_validate_semaphore_list(
                                            "signal", signal_semaphore_list));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_atomic_store_params_validate(params));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_atomic_target(
              queue, target_buffer, target_offset, params.width,
              params.target_error_mode, IREE_HAL_BUFFER_USAGE_STORAGE_WRITE,
              IREE_HAL_MEMORY_ACCESS_WRITE));
  iree_status_t status = _VTABLE_DISPATCH(queue, atomic_store)(
      queue, wait_semaphore_list, signal_semaphore_list, target_buffer,
      target_offset, params, barriers);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t iree_hal_queue_atomic_rmw(
    iree_hal_queue_t* queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    iree_hal_atomic_rmw_params_t params,
    const iree_hal_queue_barriers_t* barriers) {
  IREE_TRACE_ZONE_BEGIN(z0);
  if (IREE_UNLIKELY(!queue)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "queue is null"));
  } else if (IREE_UNLIKELY(!target_buffer)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "atomic target buffer is null"));
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_barriers(queue, barriers));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_semaphore_list("wait", wait_semaphore_list));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, iree_hal_queue_validate_semaphore_list(
                                            "signal", signal_semaphore_list));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_atomic_rmw_params_validate(params));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_atomic_target(
              queue, target_buffer, target_offset, params.width,
              params.target_error_mode, IREE_HAL_BUFFER_USAGE_STORAGE,
              IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE));
  iree_status_t status = _VTABLE_DISPATCH(queue, atomic_rmw)(
      queue, wait_semaphore_list, signal_semaphore_list, target_buffer,
      target_offset, params, barriers);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t iree_hal_queue_timestamp(
    iree_hal_queue_t* queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    const iree_hal_queue_barriers_t* barriers,
    iree_hal_timestamp_flags_t flags) {
  IREE_TRACE_ZONE_BEGIN(z0);
  if (IREE_UNLIKELY(!queue)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "queue is null"));
  } else if (IREE_UNLIKELY(!target_buffer)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "timestamp target buffer is null"));
  } else if (IREE_UNLIKELY(flags != IREE_HAL_TIMESTAMP_FLAG_NONE)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0,
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "unsupported timestamp flags: 0x%016" PRIx64, flags));
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_buffer_validate_range(target_buffer, target_offset,
                                         sizeof(uint64_t)));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0,
                                    iree_hal_buffer_validate_family_usage(
                                        target_buffer, queue->queue_family,
                                        IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_buffer_validate_access(
              iree_hal_buffer_allowed_access(target_buffer),
              IREE_HAL_MEMORY_ACCESS_WRITE));
  if ((iree_hal_buffer_byte_offset(target_buffer) + target_offset) & 7u) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "timestamp target must be 8-byte aligned"));
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_barriers(queue, barriers));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_semaphore_list("wait", wait_semaphore_list));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, iree_hal_queue_validate_semaphore_list(
                                            "signal", signal_semaphore_list));
  iree_status_t status = _VTABLE_DISPATCH(queue, timestamp)(
      queue, wait_semaphore_list, signal_semaphore_list, target_buffer,
      target_offset, barriers, flags);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t iree_hal_queue_flush(iree_hal_queue_t* queue) {
  IREE_TRACE_ZONE_BEGIN(z0);
  if (IREE_UNLIKELY(!queue)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "queue is null"));
  }
  iree_status_t status = _VTABLE_DISPATCH(queue, flush)(queue);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t
iree_hal_queue_alloca(iree_hal_queue_t* queue,
                      const iree_hal_semaphore_list_t wait_semaphore_list,
                      const iree_hal_semaphore_list_t signal_semaphore_list,
                      iree_hal_pool_t* pool, iree_host_size_t request_count,
                      const iree_hal_pool_reservation_request_t* requests,
                      iree_hal_buffer_t** IREE_RESTRICT out_buffers) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, (int64_t)request_count);
  if (IREE_UNLIKELY(!queue)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "queue is null"));
  } else if (IREE_UNLIKELY(!pool)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "pool is null"));
  } else if (IREE_UNLIKELY(request_count == 0)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "allocation transaction is empty"));
  } else if (IREE_UNLIKELY(!requests)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "allocation request storage is null"));
  } else if (IREE_UNLIKELY(!out_buffers)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "allocation output storage is null"));
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_semaphore_list("wait", wait_semaphore_list));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, iree_hal_queue_validate_semaphore_list(
                                            "signal", signal_semaphore_list));
  if (signal_semaphore_list.count == 0) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(
                IREE_STATUS_INVALID_ARGUMENT,
                "queue allocations require a readiness signal semaphore"));
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_pool_validate_family_usage(
              pool, iree_hal_queue_family(queue), IREE_HAL_BUFFER_USAGE_NONE));
  for (iree_host_size_t i = 0; i < request_count; ++i) {
    if (IREE_UNLIKELY(requests[i].allocation_size == 0)) {
      IREE_RETURN_AND_END_ZONE_IF_ERROR(
          z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                               "allocation request %" PRIhsz
                               " has a zero allocation size",
                               i));
    }
    if (IREE_UNLIKELY(
            !iree_device_size_is_valid_alignment(requests[i].min_alignment))) {
      IREE_RETURN_AND_END_ZONE_IF_ERROR(
          z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                               "allocation request %" PRIhsz
                               " has an invalid alignment",
                               i));
    }
  }
  iree_status_t status = (_VTABLE_DISPATCH(queue, alloca))(
      queue, wait_semaphore_list, signal_semaphore_list, pool, request_count,
      requests, out_buffers);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t iree_hal_queue_dealloca(
    iree_hal_queue_t* queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_host_size_t buffer_count, iree_hal_buffer_t* const* buffers) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, (int64_t)buffer_count);
  if (IREE_UNLIKELY(!queue)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "queue is null"));
  } else if (IREE_UNLIKELY(buffer_count == 0)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "deallocation transaction is empty"));
  } else if (IREE_UNLIKELY(!buffers)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "deallocation buffer storage is null"));
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_semaphore_list("wait", wait_semaphore_list));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, iree_hal_queue_validate_semaphore_list(
                                            "signal", signal_semaphore_list));
  for (iree_host_size_t i = 0; i < buffer_count; ++i) {
    if (IREE_UNLIKELY(!buffers[i])) {
      IREE_RETURN_AND_END_ZONE_IF_ERROR(
          z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                               "deallocation buffer %" PRIhsz " is null", i));
    } else if (IREE_UNLIKELY(iree_hal_buffer_allocated_buffer(buffers[i]) !=
                             buffers[i])) {
      IREE_RETURN_AND_END_ZONE_IF_ERROR(
          z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                               "deallocation buffer %" PRIhsz
                               " is not an allocation root",
                               i));
    } else if (IREE_UNLIKELY(!iree_hal_buffer_allocation_vtable(buffers[i]))) {
      IREE_RETURN_AND_END_ZONE_IF_ERROR(
          z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                               "deallocation buffer %" PRIhsz
                               " is not a queue allocation root",
                               i));
    }
    const iree_hal_buffer_placement_t placement =
        iree_hal_buffer_allocation_placement(buffers[i]);
    iree_status_t status = iree_hal_buffer_validate_family_usage(
        buffers[i], iree_hal_queue_family(queue), IREE_HAL_BUFFER_USAGE_NONE);
    if (iree_status_is_ok(status) && !buffers[i]->memory.contract) {
      if (placement.device !=
          iree_hal_queue_family_device(queue->queue_family)) {
        status =
            iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "deallocation buffer belongs to another device");
      } else {
        status = iree_hal_queue_validate_family_access(
            queue, placement.queue_family_affinity);
      }
    }
    if (!iree_status_is_ok(status)) {
      IREE_RETURN_AND_END_ZONE_IF_ERROR(
          z0,
          iree_status_annotate_f(status, "deallocation buffer %" PRIhsz, i));
    }
  }
  iree_status_t status = _VTABLE_DISPATCH(queue, dealloca)(
      queue, wait_semaphore_list, signal_semaphore_list, buffer_count, buffers);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

void iree_hal_transfer_copy_host(const void* source, void* target,
                                 const iree_hal_transfer_region_t* region) {
  if (!region->row_length || !region->row_count || !region->slice_count) {
    return;
  }
  if (iree_hal_transfer_range_is_linear(region->row_length, region->row_count,
                                        region->slice_count,
                                        &region->source_strides) &&
      iree_hal_transfer_range_is_linear(region->row_length, region->row_count,
                                        region->slice_count,
                                        &region->target_strides)) {
    memcpy(target, source, iree_hal_transfer_region_length(region));
    return;
  }
  const uint64_t source_row =
      region->row_count > 1 ? region->source_strides.row_stride : 0;
  const uint64_t target_row =
      region->row_count > 1 ? region->target_strides.row_stride : 0;
  const uint64_t source_slice =
      region->slice_count > 1 ? region->source_strides.slice_stride : 0;
  const uint64_t target_slice =
      region->slice_count > 1 ? region->target_strides.slice_stride : 0;
  for (uint64_t z = 0; z < region->slice_count; ++z) {
    const uint8_t* source_bytes = (const uint8_t*)source + z * source_slice;
    uint8_t* target_bytes = (uint8_t*)target + z * target_slice;
    for (uint64_t y = 0; y < region->row_count; ++y) {
      memcpy(target_bytes + y * target_row, source_bytes + y * source_row,
             region->row_length);
    }
  }
}

static void iree_hal_transfer_copy_host_span(
    const void* source, void* target, const iree_hal_transfer_region_t* region,
    uint64_t offset, iree_host_size_t length, bool scatter) {
  if (!length) {
    return;
  }
  const iree_hal_transfer_strides_t* strides =
      scatter ? &region->target_strides : &region->source_strides;
  if (iree_hal_transfer_range_is_linear(region->row_length, region->row_count,
                                        region->slice_count, strides)) {
    memcpy((uint8_t*)target + (scatter ? offset : 0),
           (const uint8_t*)source + (scatter ? 0 : offset), length);
    return;
  }
  const uint64_t slice_length = region->row_length * region->row_count;
  uint64_t slice = offset / slice_length;
  uint64_t row = (offset % slice_length) / region->row_length;
  uint64_t column = offset % region->row_length;
  uint64_t position = 0;
  while (length) {
    const uint64_t displacement =
        column + (region->row_count > 1 ? row * strides->row_stride : 0) +
        (region->slice_count > 1 ? slice * strides->slice_stride : 0);
    const iree_host_size_t part = iree_min(length, region->row_length - column);
    memcpy((uint8_t*)target + (scatter ? displacement : position),
           (const uint8_t*)source + (scatter ? position : displacement), part);
    position += part;
    length -= part;
    column = 0;
    if (++row == region->row_count) {
      row = 0;
      ++slice;
    }
  }
}

void iree_hal_transfer_gather_host(const void* source,
                                   const iree_hal_transfer_region_t* region,
                                   uint64_t offset, iree_host_size_t length,
                                   void* target) {
  iree_hal_transfer_copy_host_span(source, target, region, offset, length,
                                   false);
}

void iree_hal_transfer_scatter_host(const void* source,
                                    const iree_hal_transfer_region_t* region,
                                    uint64_t offset, iree_host_size_t length,
                                    void* target) {
  iree_hal_transfer_copy_host_span(source, target, region, offset, length,
                                   true);
}

static iree_status_t iree_hal_queue_validate_transfer_buffer(
    const iree_hal_queue_t* queue, iree_hal_buffer_t* buffer,
    iree_device_size_t offset, iree_device_size_t length,
    iree_hal_buffer_usage_t required_usage,
    iree_hal_memory_access_t required_access) {
  if (IREE_UNLIKELY(!buffer)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "transfer buffer is null");
  }
  IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_range(buffer, offset, length));
  IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_family_usage(
      buffer, iree_hal_queue_family(queue), required_usage));
  IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_access(
      iree_hal_buffer_allowed_access(buffer), required_access));
  IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_memory_type(
      iree_hal_buffer_memory_type(buffer),
      IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE));

  return iree_ok_status();
}

static iree_status_t iree_hal_queue_validate_transfer_operation(
    const iree_hal_queue_t* queue, iree_host_size_t operation_index,
    const iree_hal_transfer_operation_t* operation,
    bool* out_has_borrowed_host_range) {
  *out_has_borrowed_host_range = false;
  const void* region_pointer = NULL;
  switch (operation->type) {
    case IREE_HAL_TRANSFER_OPERATION_TYPE_FILL:
      region_pointer = operation->fill.region;
      break;
    case IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE:
      region_pointer = operation->update.region;
      break;
    case IREE_HAL_TRANSFER_OPERATION_TYPE_COPY:
      region_pointer = operation->copy.region;
      break;
    case IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD:
      region_pointer = operation->upload.region;
      break;
    case IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD:
      region_pointer = operation->download.region;
      break;
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unknown transfer operation type %u",
                              (uint32_t)operation->type);
  }
  if (!region_pointer) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "transfer operation %" PRIhsz " has no geometry",
                            operation_index);
  }
  const iree_hal_transfer_region_t region =
      iree_hal_transfer_operation_region(operation);
  if (!region.row_length || !region.row_count || !region.slice_count) {
    return iree_ok_status();
  }
  uint64_t length = 0;
  if (!iree_checked_mul_u64(region.row_length, region.row_count, &length) ||
      !iree_checked_mul_u64(length, region.slice_count, &length) ||
      !iree_hal_transfer_range_fits(0, region.row_length, region.row_count,
                                    region.slice_count, &region.source_strides,
                                    UINT64_MAX) ||
      !iree_hal_transfer_range_fits(0, region.row_length, region.row_count,
                                    region.slice_count, &region.target_strides,
                                    UINT64_MAX)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "transfer operation %" PRIhsz " geometry overflows",
                            operation_index);
  }
  const uint64_t source_length = iree_hal_transfer_range_length(
      region.row_length, region.row_count, region.slice_count,
      &region.source_strides);
  const uint64_t target_length = iree_hal_transfer_range_length(
      region.row_length, region.row_count, region.slice_count,
      &region.target_strides);
  iree_status_t status = iree_ok_status();
  switch (operation->type) {
    case IREE_HAL_TRANSFER_OPERATION_TYPE_FILL:
      if (operation->fill.flags || !operation->fill.pattern ||
          (operation->fill.pattern_length != 1 &&
           operation->fill.pattern_length != 2 &&
           operation->fill.pattern_length != 4)) {
        status =
            iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "fill requires a 1/2/4-byte pattern and no flags");
      } else if (operation->fill.target_offset %
                     operation->fill.pattern_length ||
                 region.row_length % operation->fill.pattern_length ||
                 (region.row_count > 1 && region.target_strides.row_stride %
                                              operation->fill.pattern_length) ||
                 (region.slice_count > 1 &&
                  region.target_strides.slice_stride %
                      operation->fill.pattern_length)) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "fill origin, row length, and used strides "
                                  "must align to the pattern");
      } else {
        status = iree_hal_queue_validate_transfer_buffer(
            queue, operation->fill.target_buffer, operation->fill.target_offset,
            target_length, IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET,
            IREE_HAL_MEMORY_ACCESS_WRITE);
      }
      break;
    case IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE:
      if (operation->update.flags || !operation->update.source_buffer) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "update requires a source and no flags");
      } else if (source_length > IREE_HOST_SIZE_MAX ||
                 operation->update.source_offset >
                     IREE_HOST_SIZE_MAX - source_length ||
                 length > IREE_HOST_SIZE_MAX) {
        status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                  "update exceeds the host addressable range");
      } else {
        status = iree_hal_queue_validate_transfer_buffer(
            queue, operation->update.target_buffer,
            operation->update.target_offset, target_length,
            IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET,
            IREE_HAL_MEMORY_ACCESS_WRITE);
      }
      break;
    case IREE_HAL_TRANSFER_OPERATION_TYPE_COPY:
      if (operation->copy.flags) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "copy requires no flags");
      } else {
        status = iree_hal_queue_validate_transfer_buffer(
            queue, operation->copy.source_buffer, operation->copy.source_offset,
            source_length, IREE_HAL_BUFFER_USAGE_TRANSFER_SOURCE,
            IREE_HAL_MEMORY_ACCESS_READ);
      }
      if (iree_status_is_ok(status)) {
        status = iree_hal_queue_validate_transfer_buffer(
            queue, operation->copy.target_buffer, operation->copy.target_offset,
            target_length, IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET,
            IREE_HAL_MEMORY_ACCESS_WRITE);
      }
      if (iree_status_is_ok(status) &&
          iree_hal_transfer_range_is_linear(region.row_length, region.row_count,
                                            region.slice_count,
                                            &region.source_strides) &&
          iree_hal_transfer_range_is_linear(region.row_length, region.row_count,
                                            region.slice_count,
                                            &region.target_strides) &&
          iree_hal_buffer_test_overlap(operation->copy.source_buffer,
                                       operation->copy.source_offset, length,
                                       operation->copy.target_buffer,
                                       operation->copy.target_offset, length) !=
              IREE_HAL_BUFFER_OVERLAP_DISJOINT) {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "copy useful ranges overlap within one allocation");
      }
      break;
    case IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD:
      if (!operation->upload.source) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "upload source is null");
      } else if (source_length > IREE_HOST_SIZE_MAX) {
        status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                  "upload exceeds the host addressable range");
      } else {
        status = iree_hal_queue_validate_transfer_buffer(
            queue, operation->upload.target_buffer,
            operation->upload.target_offset, target_length,
            IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET,
            IREE_HAL_MEMORY_ACCESS_WRITE);
      }
      *out_has_borrowed_host_range = iree_status_is_ok(status);
      break;
    case IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD:
      if (!operation->download.target) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "download target is null");
      } else if (target_length > IREE_HOST_SIZE_MAX) {
        status =
            iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                             "download exceeds the host addressable range");
      } else {
        status = iree_hal_queue_validate_transfer_buffer(
            queue, operation->download.source_buffer,
            operation->download.source_offset, source_length,
            IREE_HAL_BUFFER_USAGE_TRANSFER_SOURCE, IREE_HAL_MEMORY_ACCESS_READ);
      }
      *out_has_borrowed_host_range = iree_status_is_ok(status);
      break;
  }
  if (!iree_status_is_ok(status)) {
    status = iree_status_annotate_f(status, "transfer operation %" PRIhsz,
                                    operation_index);
  }
  return status;
}

IREE_API_EXPORT iree_status_t
iree_hal_queue_transfer(iree_hal_queue_t* queue,
                        const iree_hal_semaphore_list_t wait_semaphore_list,
                        const iree_hal_semaphore_list_t signal_semaphore_list,
                        iree_host_size_t operation_count,
                        const iree_hal_transfer_operation_t* operations,
                        const iree_hal_queue_barriers_t* barriers) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, (int64_t)operation_count);
  if (IREE_UNLIKELY(!queue)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "queue is null"));
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_barriers(queue, barriers));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_semaphore_list("wait", wait_semaphore_list));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, iree_hal_queue_validate_semaphore_list(
                                            "signal", signal_semaphore_list));
  if (IREE_UNLIKELY(operation_count && !operations)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "transfer operation storage is null"));
  }

  bool has_borrowed_host_range = false;
  for (iree_host_size_t i = 0; i < operation_count; ++i) {
    bool operation_has_borrowed_host_range = false;
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_hal_queue_validate_transfer_operation(
                queue, i, &operations[i], &operation_has_borrowed_host_range));
    has_borrowed_host_range |= operation_has_borrowed_host_range;
  }
  if (has_borrowed_host_range && signal_semaphore_list.count == 0) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(
                IREE_STATUS_INVALID_ARGUMENT,
                "transfers borrowing host memory require a signal semaphore"));
  }
  iree_status_t status = _VTABLE_DISPATCH(queue, transfer)(
      queue, wait_semaphore_list, signal_semaphore_list, operation_count,
      operations, barriers);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t iree_hal_queue_fill(
    iree_hal_queue_t* queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    const void* pattern, iree_host_size_t pattern_length,
    const iree_hal_fill_region_t* region,
    const iree_hal_queue_barriers_t* barriers, iree_hal_fill_flags_t flags) {
  const iree_hal_transfer_operation_t operation = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
      .fill =
          {
              .target_buffer = target_buffer,
              .target_offset = target_offset,
              .region = region,
              .pattern = pattern,
              .pattern_length = pattern_length,
              .flags = flags,
          },
  };
  return iree_hal_queue_transfer(queue, wait_semaphore_list,
                                 signal_semaphore_list, 1, &operation,
                                 barriers);
}

IREE_API_EXPORT iree_status_t iree_hal_queue_fill_linear(
    iree_hal_queue_t* queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    iree_device_size_t length, const void* pattern,
    iree_host_size_t pattern_length, const iree_hal_queue_barriers_t* barriers,
    iree_hal_fill_flags_t flags) {
  const iree_hal_fill_region_t region = {
      .row_length = length,
      .row_count = 1,
      .slice_count = 1,
  };
  return iree_hal_queue_fill(queue, wait_semaphore_list, signal_semaphore_list,
                             target_buffer, target_offset, pattern,
                             pattern_length, &region, barriers, flags);
}

IREE_API_EXPORT iree_status_t iree_hal_queue_update(
    iree_hal_queue_t* queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    const void* source_buffer, iree_host_size_t source_offset,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    const iree_hal_transfer_region_t* region,
    const iree_hal_queue_barriers_t* barriers, iree_hal_update_flags_t flags) {
  const iree_hal_transfer_operation_t operation = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE,
      .update =
          {
              .source_buffer = source_buffer,
              .source_offset = source_offset,
              .target_buffer = target_buffer,
              .target_offset = target_offset,
              .region = region,
              .flags = flags,
          },
  };
  return iree_hal_queue_transfer(queue, wait_semaphore_list,
                                 signal_semaphore_list, 1, &operation,
                                 barriers);
}

IREE_API_EXPORT iree_status_t iree_hal_queue_update_linear(
    iree_hal_queue_t* queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    const void* source_buffer, iree_host_size_t source_offset,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    iree_device_size_t length, const iree_hal_queue_barriers_t* barriers,
    iree_hal_update_flags_t flags) {
  const iree_hal_transfer_region_t region = {
      .row_length = length,
      .row_count = 1,
      .slice_count = 1,
  };
  return iree_hal_queue_update(
      queue, wait_semaphore_list, signal_semaphore_list, source_buffer,
      source_offset, target_buffer, target_offset, &region, barriers, flags);
}

IREE_API_EXPORT iree_status_t iree_hal_queue_copy(
    iree_hal_queue_t* queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_t* source_buffer, iree_device_size_t source_offset,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    const iree_hal_transfer_region_t* region,
    const iree_hal_queue_barriers_t* barriers, iree_hal_copy_flags_t flags) {
  const iree_hal_transfer_operation_t operation = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_COPY,
      .copy =
          {
              .source_buffer = source_buffer,
              .source_offset = source_offset,
              .target_buffer = target_buffer,
              .target_offset = target_offset,
              .region = region,
              .flags = flags,
          },
  };
  return iree_hal_queue_transfer(queue, wait_semaphore_list,
                                 signal_semaphore_list, 1, &operation,
                                 barriers);
}

IREE_API_EXPORT iree_status_t iree_hal_queue_copy_linear(
    iree_hal_queue_t* queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_t* source_buffer, iree_device_size_t source_offset,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    iree_device_size_t length, const iree_hal_queue_barriers_t* barriers,
    iree_hal_copy_flags_t flags) {
  const iree_hal_transfer_region_t region = {
      .row_length = length,
      .row_count = 1,
      .slice_count = 1,
  };
  return iree_hal_queue_copy(queue, wait_semaphore_list, signal_semaphore_list,
                             source_buffer, source_offset, target_buffer,
                             target_offset, &region, barriers, flags);
}

IREE_API_EXPORT iree_status_t iree_hal_queue_upload(
    iree_hal_queue_t* queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list, const void* source,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    const iree_hal_transfer_region_t* region,
    const iree_hal_queue_barriers_t* barriers) {
  const iree_hal_transfer_operation_t operation = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
      .upload =
          {
              .source = source,
              .target_buffer = target_buffer,
              .target_offset = target_offset,
              .region = region,
          },
  };
  return iree_hal_queue_transfer(queue, wait_semaphore_list,
                                 signal_semaphore_list, 1, &operation,
                                 barriers);
}

IREE_API_EXPORT iree_status_t iree_hal_queue_upload_linear(
    iree_hal_queue_t* queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list, const void* source,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    iree_device_size_t length, const iree_hal_queue_barriers_t* barriers) {
  const iree_hal_transfer_region_t region = {
      .row_length = length,
      .row_count = 1,
      .slice_count = 1,
  };
  return iree_hal_queue_upload(queue, wait_semaphore_list,
                               signal_semaphore_list, source, target_buffer,
                               target_offset, &region, barriers);
}

IREE_API_EXPORT iree_status_t iree_hal_queue_download(
    iree_hal_queue_t* queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_t* source_buffer, iree_device_size_t source_offset,
    void* target, const iree_hal_transfer_region_t* region,
    const iree_hal_queue_barriers_t* barriers) {
  const iree_hal_transfer_operation_t operation = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
      .download =
          {
              .source_buffer = source_buffer,
              .source_offset = source_offset,
              .target = target,
              .region = region,
          },
  };
  return iree_hal_queue_transfer(queue, wait_semaphore_list,
                                 signal_semaphore_list, 1, &operation,
                                 barriers);
}

IREE_API_EXPORT iree_status_t iree_hal_queue_download_linear(
    iree_hal_queue_t* queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_t* source_buffer, iree_device_size_t source_offset,
    void* target, iree_device_size_t length,
    const iree_hal_queue_barriers_t* barriers) {
  const iree_hal_transfer_region_t region = {
      .row_length = length,
      .row_count = 1,
      .slice_count = 1,
  };
  return iree_hal_queue_download(queue, wait_semaphore_list,
                                 signal_semaphore_list, source_buffer,
                                 source_offset, target, &region, barriers);
}

IREE_API_EXPORT iree_status_t iree_hal_queue_read(
    iree_hal_queue_t* queue, iree_hal_semaphore_list_t wait_semaphore_list,
    iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_file_binding_table_t source_files,
    iree_hal_buffer_binding_table_t target_buffers,
    const iree_hal_file_transfer_list_t* transfers,
    const iree_hal_queue_barriers_t* barriers, iree_hal_read_flags_t flags) {
  IREE_TRACE_ZONE_BEGIN(z0);
  if (IREE_UNLIKELY(!queue)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "queue is null"));
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_barriers(queue, barriers));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_semaphore_list("wait", wait_semaphore_list));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, iree_hal_queue_validate_semaphore_list(
                                            "signal", signal_semaphore_list));
  if (IREE_UNLIKELY(flags != IREE_HAL_READ_FLAG_NONE)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0,
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "unsupported queue read flags: 0x%016" PRIx64, flags));
  }
  iree_status_t status = _VTABLE_DISPATCH(queue, read)(
      queue, wait_semaphore_list, signal_semaphore_list, source_files,
      target_buffers, transfers, barriers, flags);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t iree_hal_queue_write(
    iree_hal_queue_t* queue, iree_hal_semaphore_list_t wait_semaphore_list,
    iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_binding_table_t source_buffers,
    iree_hal_file_binding_table_t target_files,
    const iree_hal_file_transfer_list_t* transfers,
    const iree_hal_queue_barriers_t* barriers, iree_hal_write_flags_t flags) {
  IREE_TRACE_ZONE_BEGIN(z0);
  if (IREE_UNLIKELY(!queue)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "queue is null"));
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_barriers(queue, barriers));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_queue_validate_semaphore_list("wait", wait_semaphore_list));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, iree_hal_queue_validate_semaphore_list(
                                            "signal", signal_semaphore_list));
  if (IREE_UNLIKELY(flags != IREE_HAL_WRITE_FLAG_NONE)) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "unsupported queue write flags: 0x%016" PRIx64,
                             flags));
  }
  iree_status_t status = _VTABLE_DISPATCH(queue, write)(
      queue, wait_semaphore_list, signal_semaphore_list, source_buffers,
      target_files, transfers, barriers, flags);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t iree_hal_queue_read_linear(
    iree_hal_queue_t* queue, iree_hal_semaphore_list_t wait_semaphore_list,
    iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_file_t* source_file, uint64_t source_offset,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    iree_device_size_t length, const iree_hal_queue_barriers_t* barriers,
    iree_hal_read_flags_t flags) {
  if (!length) {
    return iree_hal_queue_barrier(queue, wait_semaphore_list,
                                  signal_semaphore_list, barriers,
                                  IREE_HAL_QUEUE_BARRIER_FLAG_NONE);
  }
  const iree_hal_file_binding_t file = {source_file, source_offset, length};
  const iree_hal_buffer_binding_t buffer = {target_buffer, target_offset,
                                            length};
  const iree_hal_file_transfer_t transfer = {
      .row_length = length, .row_count = 1, .slice_count = 1};
  const iree_hal_file_transfer_list_t transfers = {
      .type = IREE_HAL_FILE_TRANSFER_LIST_TYPE_HOST, .host = {1, &transfer}};
  return iree_hal_queue_read(queue, wait_semaphore_list, signal_semaphore_list,
                             (iree_hal_file_binding_table_t){1, &file},
                             (iree_hal_buffer_binding_table_t){1, &buffer},
                             &transfers, barriers, flags);
}

IREE_API_EXPORT iree_status_t iree_hal_queue_write_linear(
    iree_hal_queue_t* queue, iree_hal_semaphore_list_t wait_semaphore_list,
    iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_buffer_t* source_buffer, iree_device_size_t source_offset,
    iree_hal_file_t* target_file, uint64_t target_offset,
    iree_device_size_t length, const iree_hal_queue_barriers_t* barriers,
    iree_hal_write_flags_t flags) {
  if (!length) {
    return iree_hal_queue_barrier(queue, wait_semaphore_list,
                                  signal_semaphore_list, barriers,
                                  IREE_HAL_QUEUE_BARRIER_FLAG_NONE);
  }
  const iree_hal_file_binding_t file = {target_file, target_offset, length};
  const iree_hal_buffer_binding_t buffer = {source_buffer, source_offset,
                                            length};
  const iree_hal_file_transfer_t transfer = {
      .row_length = length, .row_count = 1, .slice_count = 1};
  const iree_hal_file_transfer_list_t transfers = {
      .type = IREE_HAL_FILE_TRANSFER_LIST_TYPE_HOST, .host = {1, &transfer}};
  return iree_hal_queue_write(queue, wait_semaphore_list, signal_semaphore_list,
                              (iree_hal_buffer_binding_table_t){1, &buffer},
                              (iree_hal_file_binding_table_t){1, &file},
                              &transfers, barriers, flags);
}

IREE_API_EXPORT void iree_hal_queue_initialize(
    const iree_hal_queue_family_t* queue_family,
    const iree_hal_queue_params_t* params,
    const iree_hal_queue_vtable_t* vtable, iree_hal_queue_t* out_queue) {
  IREE_ASSERT_ARGUMENT(queue_family);
  IREE_ASSERT_ARGUMENT(params);
  IREE_ASSERT_ARGUMENT(vtable);
  IREE_ASSERT_ARGUMENT(out_queue);
  iree_hal_resource_initialize(vtable, &out_queue->resource);
  out_queue->queue_family = queue_family;
  out_queue->priority = params->priority;
  out_queue->placement = params->placement;
  out_queue->features = params->features;
  out_queue->execution_resources = params->execution_resources;
}
