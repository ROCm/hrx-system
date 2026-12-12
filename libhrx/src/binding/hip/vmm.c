// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "binding/hip/vmm.h"

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "common/context.h"
#include "common/device.h"
#include "common/memory.h"
#include "common/virtual_buffer.h"
#include "hrx_runtime.h"
#include "iree/base/api.h"
#include "iree/base/threading/call_once.h"
#include "iree/base/threading/mutex.h"

// HIP owns the installed-alias ledger and the backing references it implies.
// Native devices use ordinary backing and virtual buffers.
typedef struct iree_hip_vmm_allocation_t iree_hip_vmm_allocation_t;

typedef struct iree_hip_vmm_mapping_t {
  // Offset within the virtual reservation in bytes.
  size_t virtual_offset;
  // Offset within the physical allocation in bytes.
  size_t physical_offset;
  // Length of this mapping in bytes.
  size_t size;
  // Physical allocation retained by the mapping registry.
  iree_hip_vmm_allocation_t* allocation;
} iree_hip_vmm_mapping_t;

typedef struct iree_hip_vmm_access_range_t {
  // HIP location class whose permissions this record describes.
  hipMemLocationType location_type;
  // HIP location ordinal within |location_type|.
  int location_id;
  // Offset within the virtual reservation in bytes.
  size_t offset;
  // Length of the permission range in bytes.
  size_t size;
  // Permissions last applied to this range.
  hipMemAccessFlags flags;
} iree_hip_vmm_access_range_t;

typedef struct iree_hip_vmm_reservation_t {
  // Registry and in-flight operation references.
  iree_atomic_ref_count_t ref_count;
  // Serializes mapping and access-state mutation for this reservation.
  iree_slim_mutex_t mutex;
  // Device retained while the reservation is live.
  hrx_device_t device;
  // Borrowed provisioned transfer queue, selected once for this reservation.
  hrx_queue_t mapping_queue;
  // HRX virtual address reservation.
  hrx_buffer_t virtual_buffer;
  // Retained exact backing sources admitted by the reservation.
  hrx_mem_pool_t* sources;
  // Number of retained entries in |sources|.
  size_t source_count;
  // Owned mapping timeline.
  hrx_semaphore_t mapping_completion;
  // Last accepted mapping completion point, serialized by |mutex|.
  uint64_t mapping_completion_value;
  // Terminal accepted mapping error; backing remains owned until full detach.
  hipError_t mapping_failure;
  // Streaming wrapper publishing the reservation to pointer lookup.
  iree_hal_streaming_buffer_t* streaming_buffer;
  // Base device address returned to HIP callers.
  uintptr_t base_address;
  // Total reservation length in bytes.
  size_t size;
  // Minimum page size for mapping and protection operations.
  size_t granularity;
  // Device ordinal owning the virtual address space.
  int device_ordinal;
  // True after removal from the process registry begins.
  bool retiring;
  // Sorted, non-overlapping physical mappings.
  iree_hip_vmm_mapping_t* mappings;
  // Number of live entries in |mappings|.
  size_t mapping_count;
  // Allocated entry capacity of |mappings|.
  size_t mapping_capacity;
  // Sorted, normalized access ranges.
  iree_hip_vmm_access_range_t* access_ranges;
  // Number of live entries in |access_ranges|.
  size_t access_range_count;
} iree_hip_vmm_reservation_t;

struct iree_hip_vmm_allocation_t {
  // Registry and in-flight operation references.
  iree_atomic_ref_count_t ref_count;
  // Serializes public and mapping reference transitions.
  iree_slim_mutex_t mutex;
  // Device retained while physical memory is live.
  hrx_device_t device;
  // Device ordinal owning the backing allocation.
  int device_ordinal;
  // Ordinary prepared backing retained until all HIP references are released.
  hrx_buffer_t backing;
  // Exact source retained through final backing retirement.
  hrx_mem_pool_t source;
  // Properties reported through the HIP handle query API.
  hipMemAllocationProp properties;
  // Physical allocation length in bytes.
  size_t size;
  // Monotonic opaque key exposed as the HIP handle value.
  uintptr_t handle_key;
  // Number of public HIP handle references.
  uint64_t public_reference_count;
  // Number of mapping records retaining this allocation.
  uint64_t mapping_reference_count;
  // True while the final native free is in progress.
  bool retiring;
};

typedef struct iree_hip_vmm_registry_t {
  // Guards registry vectors and handle generation only.
  iree_slim_mutex_t mutex;
  // Reservations sorted by base device address.
  iree_hip_vmm_reservation_t** reservations;
  // Number of entries in |reservations|.
  size_t reservation_count;
  // Allocated entry capacity of |reservations|.
  size_t reservation_capacity;
  // Allocations sorted by monotonic handle key.
  iree_hip_vmm_allocation_t** allocations;
  // Number of entries in |allocations|.
  size_t allocation_count;
  // Allocated entry capacity of |allocations|.
  size_t allocation_capacity;
  // Next never-reused opaque handle key.
  uintptr_t next_handle_key;
} iree_hip_vmm_registry_t;

static iree_once_flag iree_hip_vmm_registry_once = IREE_ONCE_FLAG_INIT;
static iree_hip_vmm_registry_t iree_hip_vmm_registry;

static void iree_hip_vmm_registry_initialize(void) {
  memset(&iree_hip_vmm_registry, 0, sizeof(iree_hip_vmm_registry));
  iree_slim_mutex_initialize(&iree_hip_vmm_registry.mutex);
  iree_hip_vmm_registry.next_handle_key = 1;
}

static iree_hip_vmm_registry_t* iree_hip_vmm_registry_lock(void) {
  iree_call_once(&iree_hip_vmm_registry_once, iree_hip_vmm_registry_initialize);
  iree_slim_mutex_lock(&iree_hip_vmm_registry.mutex);
  return &iree_hip_vmm_registry;
}

static void iree_hip_vmm_registry_unlock(void) {
  iree_slim_mutex_unlock(&iree_hip_vmm_registry.mutex);
}

static hipError_t iree_hip_vmm_from_hrx_status(hrx_status_t status) {
  if (hrx_status_is_ok(status)) {
    return hipSuccess;
  }
  const hrx_status_code_t code = hrx_status_code(status);
  hrx_status_ignore(status);
  switch (code) {
    case HRX_STATUS_INVALID_ARGUMENT:
    case HRX_STATUS_OUT_OF_RANGE:
      return hipErrorInvalidValue;
    case HRX_STATUS_OUT_OF_MEMORY:
      return hipErrorOutOfMemory;
    case HRX_STATUS_NOT_FOUND:
      return hipErrorNotFound;
    case HRX_STATUS_PERMISSION_DENIED:
      return hipErrorInvalidContext;
    case HRX_STATUS_UNIMPLEMENTED:
      return hipErrorNotSupported;
    case HRX_STATUS_UNAVAILABLE:
      return hipErrorNotReady;
    default:
      return hipErrorUnknown;
  }
}

static hipError_t iree_hip_vmm_from_iree_status(iree_status_t status) {
  if (iree_status_is_ok(status)) {
    return hipSuccess;
  }
  const iree_status_code_t code = iree_status_code(status);
  iree_status_ignore(status);
  switch (code) {
    case IREE_STATUS_INVALID_ARGUMENT:
    case IREE_STATUS_OUT_OF_RANGE:
      return hipErrorInvalidValue;
    case IREE_STATUS_RESOURCE_EXHAUSTED:
      return hipErrorOutOfMemory;
    case IREE_STATUS_NOT_FOUND:
      return hipErrorNotFound;
    case IREE_STATUS_PERMISSION_DENIED:
      return hipErrorInvalidContext;
    case IREE_STATUS_UNIMPLEMENTED:
      return hipErrorNotSupported;
    case IREE_STATUS_UNAVAILABLE:
      return hipErrorNotReady;
    case IREE_STATUS_FAILED_PRECONDITION:
      return hipErrorNotInitialized;
    default:
      return hipErrorUnknown;
  }
}

static hipError_t iree_hip_vmm_grow_pointer_array(void** values,
                                                  size_t* capacity,
                                                  size_t minimum_capacity) {
  if (*capacity >= minimum_capacity) {
    return hipSuccess;
  }
  size_t new_capacity = *capacity ? *capacity : 16;
  while (new_capacity < minimum_capacity) {
    if (new_capacity > SIZE_MAX / 2) {
      return hipErrorOutOfMemory;
    }
    new_capacity *= 2;
  }
  size_t allocation_size = 0;
  if (!iree_host_size_checked_mul(new_capacity, sizeof(void*),
                                  &allocation_size)) {
    return hipErrorOutOfMemory;
  }
  iree_status_t status =
      iree_allocator_realloc(iree_allocator_system(), allocation_size, values);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return hipErrorOutOfMemory;
  }
  *capacity = new_capacity;
  return hipSuccess;
}

static void iree_hip_vmm_reservation_retain(
    iree_hip_vmm_reservation_t* reservation) {
  if (!reservation) {
    return;
  }
  iree_atomic_ref_count_inc(&reservation->ref_count);
}

static void iree_hip_vmm_reservation_release(
    iree_hip_vmm_reservation_t* reservation) {
  if (!reservation) {
    return;
  }
  if (iree_atomic_ref_count_dec(&reservation->ref_count) != 1) {
    return;
  }
  iree_allocator_free(iree_allocator_system(), reservation->access_ranges);
  iree_allocator_free(iree_allocator_system(), reservation->mappings);
  hrx_semaphore_release(reservation->mapping_completion);
  for (size_t i = 0; i < reservation->source_count; ++i) {
    hrx_mem_pool_release(reservation->sources[i]);
  }
  iree_allocator_free(iree_allocator_system(), reservation->sources);
  iree_slim_mutex_deinitialize(&reservation->mutex);
  hrx_device_release(reservation->device);
  iree_allocator_free(iree_allocator_system(), reservation);
}

static void iree_hip_vmm_allocation_retain(
    iree_hip_vmm_allocation_t* allocation) {
  if (!allocation) {
    return;
  }
  iree_atomic_ref_count_inc(&allocation->ref_count);
}

static void iree_hip_vmm_allocation_release(
    iree_hip_vmm_allocation_t* allocation) {
  if (!allocation) {
    return;
  }
  if (iree_atomic_ref_count_dec(&allocation->ref_count) != 1) {
    return;
  }
  iree_slim_mutex_deinitialize(&allocation->mutex);
  hrx_device_release(allocation->device);
  iree_allocator_free(iree_allocator_system(), allocation);
}

static size_t iree_hip_vmm_reservation_lower_bound(
    const iree_hip_vmm_registry_t* registry, uintptr_t base_address) {
  size_t begin = 0;
  size_t end = registry->reservation_count;
  while (begin < end) {
    const size_t middle = begin + (end - begin) / 2;
    if (registry->reservations[middle]->base_address < base_address) {
      begin = middle + 1;
    } else {
      end = middle;
    }
  }
  return begin;
}

static hipError_t iree_hip_vmm_registry_insert_reservation_locked(
    iree_hip_vmm_registry_t* registry,
    iree_hip_vmm_reservation_t* reservation) {
  hipError_t result = iree_hip_vmm_grow_pointer_array(
      (void**)&registry->reservations, &registry->reservation_capacity,
      registry->reservation_count + 1);
  if (result != hipSuccess) {
    return result;
  }
  const size_t position =
      iree_hip_vmm_reservation_lower_bound(registry, reservation->base_address);
  if (position < registry->reservation_count &&
      registry->reservations[position]->base_address ==
          reservation->base_address) {
    return hipErrorInvalidValue;
  }
  memmove(&registry->reservations[position + 1],
          &registry->reservations[position],
          (registry->reservation_count - position) *
              sizeof(registry->reservations[0]));
  registry->reservations[position] = reservation;
  ++registry->reservation_count;
  return hipSuccess;
}

static bool iree_hip_vmm_registry_remove_reservation_locked(
    iree_hip_vmm_registry_t* registry,
    iree_hip_vmm_reservation_t* reservation) {
  const size_t position =
      iree_hip_vmm_reservation_lower_bound(registry, reservation->base_address);
  if (position >= registry->reservation_count ||
      registry->reservations[position] != reservation) {
    return false;
  }
  memmove(&registry->reservations[position],
          &registry->reservations[position + 1],
          (registry->reservation_count - position - 1) *
              sizeof(registry->reservations[0]));
  --registry->reservation_count;
  if (!registry->reservation_count) {
    iree_allocator_free(iree_allocator_system(), registry->reservations);
    registry->reservations = NULL;
    registry->reservation_capacity = 0;
  }
  return true;
}

static iree_hip_vmm_reservation_t* iree_hip_vmm_lookup_reservation(
    uintptr_t address, bool require_base) {
  iree_hip_vmm_registry_t* registry = iree_hip_vmm_registry_lock();
  const size_t position =
      iree_hip_vmm_reservation_lower_bound(registry, address);
  iree_hip_vmm_reservation_t* reservation = NULL;
  if (position < registry->reservation_count &&
      registry->reservations[position]->base_address == address) {
    reservation = registry->reservations[position];
  } else if (!require_base && position > 0) {
    iree_hip_vmm_reservation_t* candidate =
        registry->reservations[position - 1];
    if (address >= candidate->base_address &&
        address - candidate->base_address < candidate->size) {
      reservation = candidate;
    }
  }
  if (reservation) {
    iree_hip_vmm_reservation_retain(reservation);
  }
  iree_hip_vmm_registry_unlock();
  return reservation;
}

static size_t iree_hip_vmm_allocation_lower_bound(
    const iree_hip_vmm_registry_t* registry, uintptr_t handle_key) {
  size_t begin = 0;
  size_t end = registry->allocation_count;
  while (begin < end) {
    const size_t middle = begin + (end - begin) / 2;
    if (registry->allocations[middle]->handle_key < handle_key) {
      begin = middle + 1;
    } else {
      end = middle;
    }
  }
  return begin;
}

static hipError_t iree_hip_vmm_registry_insert_allocation_locked(
    iree_hip_vmm_registry_t* registry, iree_hip_vmm_allocation_t* allocation) {
  hipError_t result = iree_hip_vmm_grow_pointer_array(
      (void**)&registry->allocations, &registry->allocation_capacity,
      registry->allocation_count + 1);
  if (result != hipSuccess) {
    return result;
  }
  const size_t position =
      iree_hip_vmm_allocation_lower_bound(registry, allocation->handle_key);
  memmove(&registry->allocations[position + 1],
          &registry->allocations[position],
          (registry->allocation_count - position) *
              sizeof(registry->allocations[0]));
  registry->allocations[position] = allocation;
  ++registry->allocation_count;
  return hipSuccess;
}

static bool iree_hip_vmm_registry_remove_allocation_locked(
    iree_hip_vmm_registry_t* registry, iree_hip_vmm_allocation_t* allocation) {
  const size_t position =
      iree_hip_vmm_allocation_lower_bound(registry, allocation->handle_key);
  if (position >= registry->allocation_count ||
      registry->allocations[position] != allocation) {
    return false;
  }
  memmove(&registry->allocations[position],
          &registry->allocations[position + 1],
          (registry->allocation_count - position - 1) *
              sizeof(registry->allocations[0]));
  --registry->allocation_count;
  if (!registry->allocation_count) {
    iree_allocator_free(iree_allocator_system(), registry->allocations);
    registry->allocations = NULL;
    registry->allocation_capacity = 0;
  }
  return true;
}

static iree_hip_vmm_allocation_t* iree_hip_vmm_lookup_allocation(
    hipMemGenericAllocationHandle_t handle) {
  const uintptr_t handle_key = (uintptr_t)handle;
  iree_hip_vmm_registry_t* registry = iree_hip_vmm_registry_lock();
  const size_t position =
      iree_hip_vmm_allocation_lower_bound(registry, handle_key);
  iree_hip_vmm_allocation_t* allocation = NULL;
  if (position < registry->allocation_count &&
      registry->allocations[position]->handle_key == handle_key) {
    allocation = registry->allocations[position];
    iree_hip_vmm_allocation_retain(allocation);
  }
  iree_hip_vmm_registry_unlock();
  return allocation;
}

static bool iree_hip_vmm_is_power_of_two(size_t value) {
  return value != 0 && (value & (value - 1)) == 0;
}

static bool iree_hip_vmm_range_is_valid(size_t total_size, size_t offset,
                                        size_t size, size_t granularity) {
  return size != 0 && granularity != 0 && size % granularity == 0 &&
         offset % granularity == 0 && offset <= total_size &&
         size <= total_size - offset;
}

static hipError_t iree_hip_vmm_validate_properties(
    const hipMemAllocationProp* properties) {
  if (!properties || (properties->type != hipMemAllocationTypePinned &&
                      properties->type != hipMemAllocationTypeUncached)) {
    return hipErrorInvalidValue;
  }
  switch (properties->requestedHandleType) {
    case hipMemHandleTypeNone:
    case hipMemHandleTypePosixFileDescriptor:
    case hipMemHandleTypeWin32:
    case hipMemHandleTypeWin32Kmt:
      break;
    default:
      return hipErrorInvalidValue;
  }
  int device_count = 0;
  hipError_t result = hipGetDeviceCount(&device_count);
  if (result != hipSuccess) {
    return result;
  }
  if (properties->location.type == hipMemLocationTypeHost) {
    return hipSuccess;
  }
  if (properties->location.type != hipMemLocationTypeDevice) {
    return hipErrorInvalidValue;
  }
  return properties->location.id >= 0 && properties->location.id < device_count
             ? hipSuccess
             : hipErrorInvalidDevice;
}

static iree_hal_streaming_virtual_memory_source_kind_t iree_hip_vmm_source_kind(
    const hipMemAllocationProp* properties) {
  if (properties->location.type == hipMemLocationTypeHost) {
    return properties->type == hipMemAllocationTypeUncached
               ? IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_UNCACHED_HOST
               : IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_HOST;
  }
  return properties->type == hipMemAllocationTypeUncached
             ? IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_UNCACHED_DEVICE
             : IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_DEVICE;
}

static hipError_t iree_hip_vmm_get_device_for_properties(
    const hipMemAllocationProp* properties, int* out_device_ordinal,
    iree_hal_streaming_device_t** out_device) {
  int device_ordinal = properties->location.id;
  if (properties->location.type == hipMemLocationTypeHost) {
    hipError_t result = hipGetDevice(&device_ordinal);
    if (result != hipSuccess) {
      return result;
    }
  }
  *out_device_ordinal = device_ordinal;
  *out_device = iree_hal_streaming_device_entry(device_ordinal);
  return hipSuccess;
}

typedef struct iree_hip_vmm_source_set_t {
  // Target-first devices borrowed from the immutable frontend registry.
  hrx_device_t devices[IREE_HAL_STREAMING_MAX_DEVICES];
  // Number of entries in |devices|.
  size_t device_count;
  // Retained explicit sources, transferable to a reservation.
  hrx_mem_pool_t* sources;
  // Number of retained entries in |sources|.
  size_t source_count;
  // Required target source borrowed from |sources|.
  hrx_mem_pool_t required_source;
} iree_hip_vmm_source_set_t;

static void iree_hip_vmm_source_set_deinitialize(
    iree_hip_vmm_source_set_t* source_set) {
  for (size_t i = 0; i < source_set->source_count; ++i) {
    hrx_mem_pool_release(source_set->sources[i]);
  }
  iree_allocator_free(iree_allocator_system(), source_set->sources);
  memset(source_set, 0, sizeof(*source_set));
}

static iree_status_t iree_hip_vmm_source_set_initialize(
    iree_hal_streaming_device_t* target,
    iree_hal_streaming_virtual_memory_source_kind_t required_kind,
    iree_hip_vmm_source_set_t* out_source_set) {
  memset(out_source_set, 0, sizeof(*out_source_set));
  iree_hal_streaming_device_registry_t* registry =
      iree_hal_streaming_device_registry();
  if (!registry || !registry->device_count) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "device registry not initialized");
  }

  iree_hal_streaming_device_t* entries[IREE_HAL_STREAMING_MAX_DEVICES];
  size_t device_count = 1;
  entries[0] = target;
  out_source_set->devices[0] = target->hrx_device;
  for (size_t i = 0; i < registry->device_count; ++i) {
    iree_hal_streaming_device_t* participant = &registry->devices[i];
    if (participant != target) {
      entries[device_count] = participant;
      out_source_set->devices[device_count++] = participant->hrx_device;
    }
  }
  out_source_set->device_count = device_count;

  size_t source_capacity = 0;
  if (!iree_host_size_checked_mul(
          device_count, IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_COUNT,
          &source_capacity)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "virtual-memory source count overflows");
  }
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      iree_allocator_system(), source_capacity,
      sizeof(*out_source_set->sources), (void**)&out_source_set->sources));

  iree_status_t status = iree_ok_status();
  for (size_t i = 0; i < device_count && iree_status_is_ok(status); ++i) {
    for (iree_hal_streaming_virtual_memory_source_kind_t kind = 0;
         kind < IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_COUNT; ++kind) {
      hrx_mem_pool_t source = NULL;
      status = iree_hal_streaming_device_retain_virtual_memory_source(
          entries[i], kind, &source);
      const bool required = entries[i] == target && kind == required_kind;
      if (!iree_status_is_ok(status) && !required &&
          iree_status_is_unavailable(status)) {
        iree_status_ignore(status);
        status = iree_ok_status();
        continue;
      }
      if (!iree_status_is_ok(status)) {
        break;
      }
      out_source_set->sources[out_source_set->source_count++] = source;
      if (required) {
        out_source_set->required_source = source;
      }
    }
  }
  if (!iree_status_is_ok(status)) {
    iree_hip_vmm_source_set_deinitialize(out_source_set);
  }
  return status;
}

static hipError_t iree_hip_vmm_query_granularity(
    iree_hal_streaming_device_t* device,
    iree_hal_streaming_virtual_memory_source_kind_t source_kind,
    size_t* out_minimum, size_t* out_recommended) {
  iree_hip_vmm_source_set_t source_set;
  iree_status_t status =
      iree_hip_vmm_source_set_initialize(device, source_kind, &source_set);
  if (!iree_status_is_ok(status)) {
    if (iree_status_is_unavailable(status)) {
      iree_status_ignore(status);
      return hipErrorNotSupported;
    }
    return iree_hip_vmm_from_iree_status(status);
  }
  const iree_hal_streaming_virtual_buffer_scope_t scope = {
      .device_count = source_set.device_count,
      .devices = source_set.devices,
      .host_access = HRX_MEMORY_ACCESS_ALL,
  };
  const hrx_virtual_buffer_sources_t accepted_sources = {
      .source_count = source_set.source_count,
      .sources = source_set.sources,
  };
  hrx_virtual_buffer_capabilities_t capabilities = {0};
  hipError_t result = iree_hip_vmm_from_iree_status(
      iree_hal_streaming_virtual_buffer_query_capabilities(
          scope, accepted_sources, &capabilities));
  if (result == hipSuccess && capabilities.max_byte_length) {
    if (!iree_all_bits_set(capabilities.supported_flags,
                           HRX_VIRTUAL_BUFFER_FLAG_REQUIRE_COMMON_ADDRESS)) {
      result = hipErrorNotSupported;
    }
    const uint32_t required = (1u << HRX_MEMORY_MAPPING_OPERATION_BIND) |
                              (1u << HRX_MEMORY_MAPPING_OPERATION_UNBIND) |
                              (1u << HRX_MEMORY_MAPPING_OPERATION_PROTECT);
    if (result == hipSuccess &&
        !iree_all_bits_set(capabilities.operations, required)) {
      result = hipErrorNotSupported;
    }
    const hrx_memory_mapping_requirements_t requirements =
        hrx_mem_pool_query_mapping_requirements(source_set.required_source);
    if (result == hipSuccess && !requirements.minimum_granularity) {
      result = hipErrorNotSupported;
    }
    if (result == hipSuccess) {
      *out_minimum = iree_max(requirements.minimum_granularity,
                              iree_max(capabilities.mapping_granularity,
                                       capabilities.reservation_granularity));
      *out_recommended =
          iree_max(*out_minimum, requirements.recommended_granularity);
    }
  } else if (result == hipSuccess) {
    result = hipErrorNotSupported;
  }
  iree_hip_vmm_source_set_deinitialize(&source_set);
  return result;
}

// HIP chooses one provisioned family for each compatibility operation. HRX
// memory-scope queries consume that exact family instead of selecting one.
static hipError_t iree_hip_vmm_select_queue_family(
    hrx_device_t device, hrx_queue_role_flags_t roles,
    uint32_t* out_family_ordinal) {
  *out_family_ordinal = UINT32_MAX;
  hipError_t result = hipSuccess;
  for (uint32_t i = 0;
       i < hrx_device_queue_family_count(device) && result == hipSuccess &&
       *out_family_ordinal == UINT32_MAX;
       ++i) {
    hrx_queue_family_info_t info;
    result = iree_hip_vmm_from_hrx_status(
        hrx_device_query_queue_family(device, i, &info));
    if (result == hipSuccess && info.provisioned_queue_count &&
        (info.roles & roles) == roles) {
      *out_family_ordinal = i;
    }
  }
  return result == hipSuccess && *out_family_ordinal == UINT32_MAX
             ? hipErrorNotSupported
             : result;
}

static hipError_t iree_hip_vmm_query_memory_scope(
    hrx_device_t device, bool host, hrx_memory_scope_t* out_scope) {
  if (host) {
    return iree_hip_vmm_from_hrx_status(
        hrx_device_query_host_memory_scope(device, out_scope));
  }
  uint32_t family_ordinal = 0;
  hipError_t result = iree_hip_vmm_select_queue_family(
      device, HRX_QUEUE_ROLE_DISPATCH, &family_ordinal);
  if (result == hipSuccess) {
    result =
        iree_hip_vmm_from_hrx_status(hrx_device_query_queue_family_memory_scope(
            device, family_ordinal, HRX_MEMORY_SITE_PROGRAM, out_scope));
  }
  return result;
}

static hipError_t iree_hip_vmm_update_mappings(
    iree_hip_vmm_reservation_t* reservation, size_t count,
    const hrx_memory_mapping_t* mappings) {
  uint64_t value = ++reservation->mapping_completion_value;
  const hrx_semaphore_list_t signals = {
      .semaphores = &reservation->mapping_completion,
      .values = &value,
      .count = 1,
  };
  hipError_t result = iree_hip_vmm_from_hrx_status(
      hrx_queue_map(reservation->mapping_queue, NULL, &signals, count, mappings,
                    HRX_QUEUE_MAP_FLAG_NONE));
  if (result == hipSuccess) {
    result = iree_hip_vmm_from_hrx_status(
        hrx_semaphore_wait(reservation->mapping_completion, value, UINT64_MAX,
                           HRX_WAIT_FLAG_NONE));
    if (result != hipSuccess) {
      // Accepted native failure can leave a prefix installed. Existing ledger
      // references remain authoritative until checked full removal succeeds.
      reservation->mapping_failure = result;
    }
  }
  return result;
}

static size_t iree_hip_vmm_mapping_lower_bound(
    const iree_hip_vmm_reservation_t* reservation, size_t offset) {
  size_t begin = 0;
  size_t end = reservation->mapping_count;
  while (begin < end) {
    const size_t middle = begin + (end - begin) / 2;
    if (reservation->mappings[middle].virtual_offset < offset) {
      begin = middle + 1;
    } else {
      end = middle;
    }
  }
  return begin;
}

static size_t iree_hip_vmm_mapping_containing(
    const iree_hip_vmm_reservation_t* reservation, size_t offset) {
  const size_t position = iree_hip_vmm_mapping_lower_bound(reservation, offset);
  if (position < reservation->mapping_count &&
      reservation->mappings[position].virtual_offset == offset) {
    return position;
  }
  if (position == 0) {
    return SIZE_MAX;
  }
  const iree_hip_vmm_mapping_t* candidate =
      &reservation->mappings[position - 1];
  return offset - candidate->virtual_offset < candidate->size ? position - 1
                                                              : SIZE_MAX;
}

static bool iree_hip_vmm_mapped_range_is_complete(
    const iree_hip_vmm_reservation_t* reservation, size_t offset, size_t size) {
  size_t position = iree_hip_vmm_mapping_containing(reservation, offset);
  if (position == SIZE_MAX) {
    return false;
  }
  size_t cursor = offset;
  const size_t end = offset + size;
  while (position < reservation->mapping_count && cursor < end) {
    const iree_hip_vmm_mapping_t* mapping = &reservation->mappings[position];
    if (cursor < mapping->virtual_offset ||
        cursor - mapping->virtual_offset >= mapping->size) {
      return false;
    }
    const size_t mapping_end = mapping->virtual_offset + mapping->size;
    cursor = mapping_end < end ? mapping_end : end;
    ++position;
  }
  return cursor == end;
}

static bool iree_hip_vmm_mapping_range_overlaps(
    const iree_hip_vmm_reservation_t* reservation, size_t offset, size_t size) {
  const size_t position = iree_hip_vmm_mapping_lower_bound(reservation, offset);
  if (position < reservation->mapping_count &&
      reservation->mappings[position].virtual_offset < offset + size) {
    return true;
  }
  if (position == 0) {
    return false;
  }
  const iree_hip_vmm_mapping_t* previous = &reservation->mappings[position - 1];
  return offset < previous->virtual_offset + previous->size;
}

static hipError_t iree_hip_vmm_reserve_mapping_capacity(
    iree_hip_vmm_reservation_t* reservation, size_t minimum_capacity) {
  if (reservation->mapping_capacity >= minimum_capacity) {
    return hipSuccess;
  }
  size_t new_capacity =
      reservation->mapping_capacity ? reservation->mapping_capacity : 8;
  while (new_capacity < minimum_capacity) {
    if (new_capacity > SIZE_MAX / 2) {
      return hipErrorOutOfMemory;
    }
    new_capacity *= 2;
  }
  size_t allocation_size = 0;
  if (!iree_host_size_checked_mul(
          new_capacity, sizeof(reservation->mappings[0]), &allocation_size)) {
    return hipErrorOutOfMemory;
  }
  iree_status_t status = iree_allocator_realloc(
      iree_allocator_system(), allocation_size, (void**)&reservation->mappings);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return hipErrorOutOfMemory;
  }
  reservation->mapping_capacity = new_capacity;
  return hipSuccess;
}

static void iree_hip_vmm_retire_allocation(
    iree_hip_vmm_allocation_t* allocation) {
  hrx_buffer_release(allocation->backing);
  allocation->backing = NULL;
  hrx_mem_pool_release(allocation->source);
  allocation->source = NULL;
  iree_hip_vmm_registry_t* registry = iree_hip_vmm_registry_lock();
  const bool removed =
      iree_hip_vmm_registry_remove_allocation_locked(registry, allocation);
  iree_hip_vmm_registry_unlock();
  // The retiring entry remains registered until its unique native free
  // completes; no other operation can remove it during that call.
  IREE_ASSERT(removed);
  iree_hip_vmm_allocation_release(allocation);  // Registry reference.
}

static hipError_t iree_hip_vmm_mapping_reference_add(
    iree_hip_vmm_allocation_t* allocation, bool require_public_reference) {
  iree_slim_mutex_lock(&allocation->mutex);
  hipError_t result = hipSuccess;
  if (allocation->retiring ||
      (require_public_reference && allocation->public_reference_count == 0) ||
      allocation->mapping_reference_count == UINT64_MAX) {
    result = hipErrorInvalidValue;
  } else {
    ++allocation->mapping_reference_count;
  }
  iree_slim_mutex_unlock(&allocation->mutex);
  return result;
}

static void iree_hip_vmm_mapping_reference_remove(
    iree_hip_vmm_allocation_t* allocation) {
  bool retire = false;
  iree_slim_mutex_lock(&allocation->mutex);
  IREE_ASSERT(allocation->mapping_reference_count > 0);
  --allocation->mapping_reference_count;
  if (allocation->mapping_reference_count == 0 &&
      allocation->public_reference_count == 0 && !allocation->retiring) {
    allocation->retiring = true;
    retire = true;
  }
  iree_slim_mutex_unlock(&allocation->mutex);
  if (retire) {
    iree_hip_vmm_retire_allocation(allocation);
  }
}

static int iree_hip_vmm_compare_access_ranges(const void* lhs,
                                              const void* rhs) {
  const iree_hip_vmm_access_range_t* a =
      (const iree_hip_vmm_access_range_t*)lhs;
  const iree_hip_vmm_access_range_t* b =
      (const iree_hip_vmm_access_range_t*)rhs;
  if (a->location_type != b->location_type) {
    return a->location_type < b->location_type ? -1 : 1;
  }
  if (a->location_id != b->location_id) {
    return a->location_id < b->location_id ? -1 : 1;
  }
  if (a->offset == b->offset) {
    return 0;
  }
  return a->offset < b->offset ? -1 : 1;
}

static bool iree_hip_vmm_access_location_matches(
    const iree_hip_vmm_access_range_t* range, const hipMemLocation* location) {
  const int location_id =
      location->type == hipMemLocationTypeHost ? 0 : location->id;
  return range->location_type == location->type &&
         range->location_id == location_id;
}

static hipError_t iree_hip_vmm_build_access_update(
    const iree_hip_vmm_access_range_t* previous, size_t previous_count,
    const hipMemLocation* location, size_t offset, size_t size,
    hipMemAccessFlags flags, bool insert_update,
    iree_hip_vmm_access_range_t** out_ranges, size_t* out_count) {
  *out_ranges = NULL;
  *out_count = 0;
  size_t maximum_count = 0;
  if (!iree_host_size_checked_mul(previous_count, 2, &maximum_count) ||
      !iree_host_size_checked_add(maximum_count, insert_update ? 1 : 0,
                                  &maximum_count)) {
    return hipErrorOutOfMemory;
  }
  if (maximum_count == 0) {
    return hipSuccess;
  }

  size_t allocation_size = 0;
  if (!iree_host_size_checked_mul(maximum_count,
                                  sizeof(iree_hip_vmm_access_range_t),
                                  &allocation_size)) {
    return hipErrorOutOfMemory;
  }
  iree_hip_vmm_access_range_t* ranges = NULL;
  iree_status_t status = iree_allocator_malloc(
      iree_allocator_system(), allocation_size, (void**)&ranges);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return hipErrorOutOfMemory;
  }

  const size_t update_end = offset + size;
  size_t count = 0;
  for (size_t i = 0; i < previous_count; ++i) {
    const iree_hip_vmm_access_range_t* old = &previous[i];
    const size_t old_end = old->offset + old->size;
    if ((location && !iree_hip_vmm_access_location_matches(old, location)) ||
        old_end <= offset || old->offset >= update_end) {
      ranges[count++] = *old;
      continue;
    }
    if (old->offset < offset) {
      ranges[count++] = (iree_hip_vmm_access_range_t){
          .location_type = old->location_type,
          .location_id = old->location_id,
          .offset = old->offset,
          .size = offset - old->offset,
          .flags = old->flags,
      };
    }
    if (old_end > update_end) {
      ranges[count++] = (iree_hip_vmm_access_range_t){
          .location_type = old->location_type,
          .location_id = old->location_id,
          .offset = update_end,
          .size = old_end - update_end,
          .flags = old->flags,
      };
    }
  }
  if (insert_update && flags != hipMemAccessFlagsProtNone) {
    IREE_ASSERT_ARGUMENT(location);
    ranges[count++] = (iree_hip_vmm_access_range_t){
        .location_type = location->type,
        .location_id =
            location->type == hipMemLocationTypeHost ? 0 : location->id,
        .offset = offset,
        .size = size,
        .flags = flags,
    };
  }
  qsort(ranges, count, sizeof(ranges[0]), iree_hip_vmm_compare_access_ranges);

  size_t merged_count = 0;
  for (size_t i = 0; i < count; ++i) {
    if (merged_count > 0) {
      iree_hip_vmm_access_range_t* previous = &ranges[merged_count - 1];
      if (previous->location_type == ranges[i].location_type &&
          previous->location_id == ranges[i].location_id &&
          previous->flags == ranges[i].flags &&
          previous->offset + previous->size == ranges[i].offset) {
        previous->size += ranges[i].size;
        continue;
      }
    }
    ranges[merged_count++] = ranges[i];
  }
  *out_ranges = ranges;
  *out_count = merged_count;
  return hipSuccess;
}

static hipError_t iree_hip_vmm_validate_access_location(
    const hipMemLocation* location) {
  if (!location) {
    return hipErrorInvalidValue;
  }
  if (location->type == hipMemLocationTypeHost) {
    return hipSuccess;
  }
  if (location->type != hipMemLocationTypeDevice) {
    return hipErrorInvalidValue;
  }
  int device_count = 0;
  hipError_t result = hipGetDeviceCount(&device_count);
  if (result != hipSuccess) {
    return result;
  }
  return location->id >= 0 && location->id < device_count
             ? hipSuccess
             : hipErrorInvalidValue;
}

static hipError_t iree_hip_vmm_validate_access_descriptor(
    const hipMemAccessDesc* descriptor) {
  hipError_t result =
      iree_hip_vmm_validate_access_location(&descriptor->location);
  if (result != hipSuccess) {
    return result;
  }
  switch (descriptor->flags) {
    case hipMemAccessFlagsProtNone:
    case hipMemAccessFlagsProtRead:
    case hipMemAccessFlagsProtReadWrite:
      return hipSuccess;
    default:
      return hipErrorInvalidValue;
  }
}

hipError_t iree_hip_vmm_is_supported(int device_ordinal, bool* out_supported) {
  if (!out_supported) {
    return hipErrorInvalidValue;
  }
  *out_supported = false;
  iree_hal_streaming_device_t* entry =
      iree_hal_streaming_device_entry(device_ordinal);
  if (!entry) {
    return hipErrorInvalidDevice;
  }
  size_t minimum = 0;
  size_t recommended = 0;
  hipError_t result = iree_hip_vmm_query_granularity(
      entry, IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_DEVICE, &minimum,
      &recommended);
  if (result == hipErrorNotSupported) {
    return hipSuccess;
  }
  *out_supported = result == hipSuccess;
  return result;
}

hipError_t iree_hip_vmm_address_reserve(void** ptr, size_t size,
                                        size_t alignment, void* address,
                                        unsigned long long flags) {
  if (!ptr || flags != 0 || address) {
    return hipErrorInvalidValue;
  }
  *ptr = NULL;
  if (alignment != 0 && !iree_hip_vmm_is_power_of_two(alignment)) {
    return hipErrorInvalidValue;
  }

  int device_ordinal = 0;
  hipError_t result = hipGetDevice(&device_ordinal);
  if (result != hipSuccess) {
    return result;
  }
  iree_hal_streaming_device_t* device_entry =
      iree_hal_streaming_device_entry(device_ordinal);
  hrx_device_t device = device_entry->hrx_device;
  size_t granularity = 0;
  size_t recommended = 0;
  result = iree_hip_vmm_query_granularity(
      device_entry, IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_DEVICE,
      &granularity, &recommended);
  if (result != hipSuccess ||
      !iree_hip_vmm_range_is_valid(size, 0, size, granularity)) {
    return result == hipSuccess ? hipErrorInvalidValue : result;
  }

  hrx_buffer_t virtual_buffer = NULL;
  iree_hip_vmm_source_set_t source_set;
  iree_status_t status = iree_hip_vmm_source_set_initialize(
      device_entry, IREE_HAL_STREAMING_VIRTUAL_MEMORY_SOURCE_DEVICE,
      &source_set);
  if (!iree_status_is_ok(status)) {
    return iree_hip_vmm_from_iree_status(status);
  }
  const iree_hal_streaming_virtual_buffer_scope_t scope = {
      .device_count = source_set.device_count,
      .devices = source_set.devices,
      .host_access = HRX_MEMORY_ACCESS_ALL,
  };
  const hrx_virtual_buffer_sources_t accepted_sources = {
      .source_count = source_set.source_count,
      .sources = source_set.sources,
  };
  const hrx_virtual_buffer_options_t options = {
      .byte_length = size,
      .min_alignment = alignment,
      .mapping_granularity = granularity,
      .flags = HRX_VIRTUAL_BUFFER_FLAG_REQUIRE_COMMON_ADDRESS,
  };
  result =
      iree_hip_vmm_from_iree_status(iree_hal_streaming_virtual_buffer_create(
          scope, accepted_sources, &options, &virtual_buffer));
  if (result != hipSuccess) {
    iree_hip_vmm_source_set_deinitialize(&source_set);
    return result;
  }
  void* device_ptr = NULL;
  result = iree_hip_vmm_from_iree_status(
      iree_hal_streaming_buffer_query_device_pointer(virtual_buffer, device,
                                                     &device_ptr));
  if (result == hipSuccess && alignment != 0 &&
      (uintptr_t)device_ptr % alignment != 0) {
    result = hipErrorNotSupported;
  }

  iree_hal_streaming_buffer_t* streaming_buffer = NULL;
  iree_hal_streaming_context_t* context = iree_hal_streaming_context_current();
  if (result == hipSuccess && !context) {
    result = hipErrorInvalidContext;
  }
  if (result == hipSuccess) {
    iree_status_t status = iree_hal_streaming_memory_wrap_virtual_reservation(
        context, virtual_buffer, size, &streaming_buffer);
    if (!iree_status_is_ok(status)) {
      iree_status_ignore(status);
      result = hipErrorOutOfMemory;
    }
  }

  iree_hip_vmm_reservation_t* reservation = NULL;
  if (result == hipSuccess) {
    status = iree_allocator_malloc(iree_allocator_system(),
                                   sizeof(*reservation), (void**)&reservation);
    if (!iree_status_is_ok(status)) {
      iree_status_ignore(status);
      result = hipErrorOutOfMemory;
    }
  }
  if (result == hipSuccess) {
    memset(reservation, 0, sizeof(*reservation));
    iree_atomic_ref_count_init(&reservation->ref_count);
    iree_slim_mutex_initialize(&reservation->mutex);
    reservation->device = device;
    hrx_device_retain(device);
    reservation->virtual_buffer = virtual_buffer;
    reservation->sources = source_set.sources;
    reservation->source_count = source_set.source_count;
    source_set.sources = NULL;
    source_set.source_count = 0;
    reservation->streaming_buffer = streaming_buffer;
    reservation->base_address = (uintptr_t)device_ptr;
    reservation->size = size;
    reservation->granularity = granularity;
    reservation->device_ordinal = device_ordinal;
    uint32_t family_ordinal = 0;
    result = iree_hip_vmm_select_queue_family(device, HRX_QUEUE_ROLE_TRANSFER,
                                              &family_ordinal);
    if (result == hipSuccess) {
      reservation->mapping_queue =
          hrx_device_get_queue(device, family_ordinal, 0);
      result = iree_hip_vmm_from_hrx_status(
          hrx_semaphore_create(device, 0, &reservation->mapping_completion));
    }
  }
  if (result == hipSuccess) {
    iree_hip_vmm_registry_t* registry = iree_hip_vmm_registry_lock();
    result =
        iree_hip_vmm_registry_insert_reservation_locked(registry, reservation);
    iree_hip_vmm_registry_unlock();
  }
  if (result != hipSuccess) {
    iree_hal_streaming_memory_release_wrapped_buffer(streaming_buffer);
    hrx_buffer_release(virtual_buffer);
    if (reservation) {
      reservation->virtual_buffer = NULL;
      reservation->streaming_buffer = NULL;
      iree_hip_vmm_reservation_release(reservation);
    }
    iree_hip_vmm_source_set_deinitialize(&source_set);
    return result;
  }
  iree_hip_vmm_source_set_deinitialize(&source_set);
  *ptr = device_ptr;
  return hipSuccess;
}

hipError_t iree_hip_vmm_address_free(void* device_ptr, size_t size) {
  if (!device_ptr || size == 0) {
    return hipErrorInvalidValue;
  }
  iree_hip_vmm_reservation_t* reservation =
      iree_hip_vmm_lookup_reservation((uintptr_t)device_ptr,
                                      /*require_base=*/true);
  if (!reservation) {
    return hipErrorInvalidValue;
  }

  iree_slim_mutex_lock(&reservation->mutex);
  if (reservation->retiring || reservation->size != size ||
      reservation->mapping_count != 0) {
    iree_slim_mutex_unlock(&reservation->mutex);
    iree_hip_vmm_reservation_release(reservation);
    return hipErrorInvalidValue;
  }
  reservation->retiring = true;

  hipError_t result = iree_hip_vmm_from_hrx_status(hrx_virtual_buffer_detach(
      reservation->virtual_buffer, (hrx_memory_scope_t){0}));
  if (result == hipSuccess) {
    hrx_buffer_release(reservation->virtual_buffer);
    reservation->virtual_buffer = NULL;
    iree_hal_streaming_memory_release_wrapped_buffer(
        reservation->streaming_buffer);
    reservation->streaming_buffer = NULL;
    iree_hip_vmm_registry_t* registry = iree_hip_vmm_registry_lock();
    const bool removed =
        iree_hip_vmm_registry_remove_reservation_locked(registry, reservation);
    iree_hip_vmm_registry_unlock();
    // The reservation mutex excludes another terminal release, and retiring
    // entries remain registered until native release succeeds.
    IREE_ASSERT(removed);
  } else {
    reservation->retiring = false;
  }
  iree_slim_mutex_unlock(&reservation->mutex);
  if (result == hipSuccess) {
    iree_hip_vmm_reservation_release(reservation);  // Registry reference.
  }
  iree_hip_vmm_reservation_release(reservation);  // Operation reference.
  return result;
}

hipError_t iree_hip_vmm_create(hipMemGenericAllocationHandle_t* handle,
                               size_t size,
                               const hipMemAllocationProp* properties,
                               unsigned long long flags) {
  if (!handle || size == 0 || flags != 0) {
    return hipErrorInvalidValue;
  }
  *handle = NULL;
  hipError_t result = iree_hip_vmm_validate_properties(properties);
  if (result != hipSuccess) {
    return result;
  }
  if (properties->requestedHandleType != hipMemHandleTypeNone) {
    return hipErrorNotSupported;
  }

  int device_ordinal = 0;
  iree_hal_streaming_device_t* device_entry = NULL;
  result = iree_hip_vmm_get_device_for_properties(properties, &device_ordinal,
                                                  &device_entry);
  if (result != hipSuccess) {
    return result;
  }
  hrx_device_t device = device_entry->hrx_device;
  const iree_hal_streaming_virtual_memory_source_kind_t source_kind =
      iree_hip_vmm_source_kind(properties);
  size_t granularity = 0;
  size_t recommended = 0;
  result = iree_hip_vmm_query_granularity(device_entry, source_kind,
                                          &granularity, &recommended);
  if (result != hipSuccess ||
      !iree_hip_vmm_range_is_valid(size, 0, size, granularity)) {
    return result == hipSuccess ? hipErrorInvalidValue : result;
  }

  hrx_mem_pool_t source = NULL;
  result = iree_hip_vmm_from_iree_status(
      iree_hal_streaming_device_retain_virtual_memory_source(
          device_entry, source_kind, &source));
  if (result != hipSuccess) {
    return result;
  }
  hrx_buffer_t backing = NULL;
  const hrx_pool_reservation_request_t request = {
      .allocation_size = size,
      .min_alignment = granularity,
  };
  result = iree_hip_vmm_from_hrx_status(
      hrx_mem_pool_allocate_buffer(source, request, &backing));
  if (result != hipSuccess) {
    hrx_mem_pool_release(source);
    return result;
  }

  iree_hip_vmm_allocation_t* allocation = NULL;
  iree_status_t status = iree_allocator_malloc(
      iree_allocator_system(), sizeof(*allocation), (void**)&allocation);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    result = hipErrorOutOfMemory;
  }
  if (result == hipSuccess) {
    memset(allocation, 0, sizeof(*allocation));
    iree_atomic_ref_count_init(&allocation->ref_count);
    iree_slim_mutex_initialize(&allocation->mutex);
    allocation->device = device;
    hrx_device_retain(device);
    allocation->device_ordinal = device_ordinal;
    allocation->backing = backing;
    backing = NULL;
    allocation->source = source;
    source = NULL;
    allocation->properties = *properties;
    allocation->size = size;
    allocation->public_reference_count = 1;

    iree_hip_vmm_registry_t* registry = iree_hip_vmm_registry_lock();
    if (registry->next_handle_key == UINTPTR_MAX) {
      result = hipErrorOutOfMemory;
    } else {
      allocation->handle_key = registry->next_handle_key;
      ++registry->next_handle_key;
      result =
          iree_hip_vmm_registry_insert_allocation_locked(registry, allocation);
    }
    iree_hip_vmm_registry_unlock();
  }
  if (result != hipSuccess) {
    hrx_buffer_release(backing);
    hrx_mem_pool_release(source);
    if (allocation) {
      hrx_buffer_release(allocation->backing);
      allocation->backing = NULL;
      hrx_mem_pool_release(allocation->source);
      allocation->source = NULL;
      iree_hip_vmm_allocation_release(allocation);
    }
    return result;
  }
  *handle = (hipMemGenericAllocationHandle_t)allocation->handle_key;
  return hipSuccess;
}

hipError_t iree_hip_vmm_release(hipMemGenericAllocationHandle_t handle) {
  if (!handle) {
    return hipErrorInvalidValue;
  }
  iree_hip_vmm_allocation_t* allocation =
      iree_hip_vmm_lookup_allocation(handle);
  if (!allocation) {
    return hipErrorInvalidValue;
  }

  bool retire = false;
  iree_slim_mutex_lock(&allocation->mutex);
  if (allocation->retiring || allocation->public_reference_count == 0) {
    iree_slim_mutex_unlock(&allocation->mutex);
    iree_hip_vmm_allocation_release(allocation);
    return hipErrorInvalidValue;
  }
  --allocation->public_reference_count;
  if (allocation->public_reference_count == 0 &&
      allocation->mapping_reference_count == 0) {
    allocation->retiring = true;
    retire = true;
  }
  iree_slim_mutex_unlock(&allocation->mutex);
  if (retire) {
    iree_hip_vmm_retire_allocation(allocation);
  }
  iree_hip_vmm_allocation_release(allocation);
  return hipSuccess;
}

hipError_t iree_hip_vmm_map(void* ptr, size_t size, size_t offset,
                            hipMemGenericAllocationHandle_t handle,
                            unsigned long long flags) {
  if (!ptr || !handle || size == 0 || offset != 0 || flags != 0) {
    return hipErrorInvalidValue;
  }
  iree_hip_vmm_reservation_t* reservation =
      iree_hip_vmm_lookup_reservation((uintptr_t)ptr,
                                      /*require_base=*/false);
  iree_hip_vmm_allocation_t* allocation =
      iree_hip_vmm_lookup_allocation(handle);
  if (!reservation || !allocation) {
    iree_hip_vmm_reservation_release(reservation);
    iree_hip_vmm_allocation_release(allocation);
    return hipErrorInvalidValue;
  }
  const size_t virtual_offset = (uintptr_t)ptr - reservation->base_address;

  iree_slim_mutex_lock(&reservation->mutex);
  hipError_t result = hipSuccess;
  if (reservation->mapping_failure != hipSuccess) {
    result = reservation->mapping_failure;
  } else if (reservation->retiring ||
             !iree_hip_vmm_range_is_valid(reservation->size, virtual_offset,
                                          size, reservation->granularity) ||
             offset > allocation->size || size > allocation->size - offset ||
             iree_hip_vmm_mapping_range_overlaps(reservation, virtual_offset,
                                                 size)) {
    result = hipErrorInvalidValue;
  }
  if (result == hipSuccess) {
    result = iree_hip_vmm_reserve_mapping_capacity(
        reservation, reservation->mapping_count + 1);
  }
  if (result == hipSuccess) {
    result = iree_hip_vmm_mapping_reference_add(
        allocation, /*require_public_reference=*/true);
  }
  if (result == hipSuccess) {
    // NONE bindings remain detached until SetAccess supplies their ordinary
    // backing. The HIP ledger owns this inaccessible logical alias.
    const size_t position =
        iree_hip_vmm_mapping_lower_bound(reservation, virtual_offset);
    memmove(&reservation->mappings[position + 1],
            &reservation->mappings[position],
            (reservation->mapping_count - position) *
                sizeof(reservation->mappings[0]));
    reservation->mappings[position] = (iree_hip_vmm_mapping_t){
        .virtual_offset = virtual_offset,
        .physical_offset = offset,
        .size = size,
        .allocation = allocation,
    };
    ++reservation->mapping_count;
  }
  iree_slim_mutex_unlock(&reservation->mutex);
  iree_hip_vmm_allocation_release(allocation);
  iree_hip_vmm_reservation_release(reservation);
  return result;
}

static hipError_t iree_hip_vmm_build_mapping_unmap(
    const iree_hip_vmm_reservation_t* reservation, size_t offset, size_t size,
    iree_hip_vmm_mapping_t** out_mappings, size_t* out_count) {
  *out_mappings = NULL;
  *out_count = 0;
  size_t maximum_count = 0;
  if (!iree_host_size_checked_mul(reservation->mapping_count, 2,
                                  &maximum_count)) {
    return hipErrorOutOfMemory;
  }
  size_t allocation_size = 0;
  if (!iree_host_size_checked_mul(maximum_count, sizeof(iree_hip_vmm_mapping_t),
                                  &allocation_size)) {
    return hipErrorOutOfMemory;
  }
  iree_hip_vmm_mapping_t* mappings = NULL;
  iree_status_t status = iree_allocator_malloc(
      iree_allocator_system(), allocation_size, (void**)&mappings);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return hipErrorOutOfMemory;
  }

  const size_t unmap_end = offset + size;
  size_t count = 0;
  for (size_t i = 0; i < reservation->mapping_count; ++i) {
    const iree_hip_vmm_mapping_t* old = &reservation->mappings[i];
    const size_t old_end = old->virtual_offset + old->size;
    if (old_end <= offset || old->virtual_offset >= unmap_end) {
      mappings[count++] = *old;
      continue;
    }
    if (old->virtual_offset < offset) {
      mappings[count++] = (iree_hip_vmm_mapping_t){
          .virtual_offset = old->virtual_offset,
          .physical_offset = old->physical_offset,
          .size = offset - old->virtual_offset,
          .allocation = old->allocation,
      };
    }
    if (old_end > unmap_end) {
      mappings[count++] = (iree_hip_vmm_mapping_t){
          .virtual_offset = unmap_end,
          .physical_offset =
              old->physical_offset + unmap_end - old->virtual_offset,
          .size = old_end - unmap_end,
          .allocation = old->allocation,
      };
    }
  }
  *out_mappings = mappings;
  *out_count = count;
  return hipSuccess;
}

// Order temporary edits by canonical scope and address so locations sharing
// one native projection contribute only one removal for each backing range.
static int iree_hip_vmm_compare_mapping_edits(const void* lhs,
                                              const void* rhs) {
  const hrx_memory_mapping_t* a = lhs;
  const hrx_memory_mapping_t* b = rhs;
  if (a->scope.id != b->scope.id) {
    return a->scope.id < b->scope.id ? -1 : 1;
  }
  return (a->target_offset > b->target_offset) -
         (a->target_offset < b->target_offset);
}

// HIP owns both backing boundaries and per-location permissions. A pointer-only
// unmap intersects those existing records; untouched or inaccessible locations
// have no native binding to remove. Temporary descriptors die with this call.
static hipError_t iree_hip_vmm_remove_mappings(
    iree_hip_vmm_reservation_t* reservation, size_t offset, size_t size) {
  const size_t end = offset + size;
  size_t capacity = 0;
  for (size_t i = 0; i < reservation->access_range_count; ++i) {
    const iree_hip_vmm_access_range_t* access = &reservation->access_ranges[i];
    const size_t begin = iree_max(offset, access->offset);
    const size_t limit = iree_min(end, access->offset + access->size);
    if (begin >= limit) {
      continue;
    }
    const size_t count = iree_hip_vmm_mapping_lower_bound(reservation, limit) -
                         iree_hip_vmm_mapping_containing(reservation, begin);
    if (!iree_host_size_checked_add(capacity, count, &capacity)) {
      return hipErrorOutOfMemory;
    }
  }
  hrx_memory_mapping_t inline_mappings[8];
  hrx_memory_mapping_t* mappings = inline_mappings;
  hipError_t result = hipSuccess;
  if (capacity > IREE_ARRAYSIZE(inline_mappings)) {
    result = iree_hip_vmm_from_iree_status(
        iree_allocator_malloc_array(iree_allocator_system(), capacity,
                                    sizeof(*mappings), (void**)&mappings));
  }
  hrx_memory_scope_t scopes[IREE_HAL_STREAMING_MAX_DEVICES + 1];
  uint32_t projections[IREE_HAL_STREAMING_MAX_DEVICES + 1];
  size_t scope_count = 0;
  size_t count = 0;
  for (size_t i = 0;
       i < reservation->access_range_count && result == hipSuccess; ++i) {
    const iree_hip_vmm_access_range_t* access = &reservation->access_ranges[i];
    const size_t begin = iree_max(offset, access->offset);
    const size_t limit = iree_min(end, access->offset + access->size);
    if (begin >= limit) {
      continue;
    }
    hrx_device_t device = reservation->device;
    const bool host = access->location_type == hipMemLocationTypeHost;
    if (!host) {
      device = iree_hal_streaming_device_entry(access->location_id)->hrx_device;
    }
    hrx_memory_scope_t scope = {0};
    uint32_t projection = 0;
    if (result == hipSuccess) {
      result = iree_hip_vmm_query_memory_scope(device, host, &scope);
    }
    if (result == hipSuccess) {
      result =
          iree_hip_vmm_from_hrx_status(hrx_virtual_buffer_resolve_projection(
              reservation->virtual_buffer, scope, &projection));
    }
    if (result != hipSuccess) {
      continue;
    }
    size_t scope_index = 0;
    while (scope_index < scope_count &&
           projections[scope_index] != projection) {
      ++scope_index;
    }
    if (scope_index == scope_count) {
      scopes[scope_count] = scope;
      projections[scope_count++] = projection;
    }
    size_t position = iree_hip_vmm_mapping_containing(reservation, begin);
    while (position < reservation->mapping_count &&
           reservation->mappings[position].virtual_offset < limit) {
      const iree_hip_vmm_mapping_t* binding =
          &reservation->mappings[position++];
      const size_t start = iree_max(begin, binding->virtual_offset);
      mappings[count++] = (hrx_memory_mapping_t){
          .target = reservation->virtual_buffer,
          .scope = scopes[scope_index],
          .target_offset = start,
          .byte_length =
              iree_min(limit, binding->virtual_offset + binding->size) - start,
          .operation = HRX_MEMORY_MAPPING_OPERATION_UNBIND,
          .previous_source = binding->allocation->backing,
          .previous_source_offset =
              binding->physical_offset + start - binding->virtual_offset,
      };
    }
  }
  if (result == hipSuccess) {
    qsort(mappings, count, sizeof(*mappings),
          iree_hip_vmm_compare_mapping_edits);
    size_t normalized_count = 0;
    for (size_t i = 0; i < count; ++i) {
      const hrx_memory_mapping_t current = mappings[i];
      hrx_memory_mapping_t* previous =
          normalized_count ? &mappings[normalized_count - 1] : NULL;
      if (previous && previous->scope.id == current.scope.id &&
          previous->previous_source == current.previous_source &&
          current.target_offset <=
              previous->target_offset + previous->byte_length &&
          current.previous_source_offset - previous->previous_source_offset ==
              current.target_offset - previous->target_offset) {
        previous->byte_length =
            iree_max(previous->target_offset + previous->byte_length,
                     current.target_offset + current.byte_length) -
            previous->target_offset;
      } else {
        mappings[normalized_count++] = current;
      }
    }
    result =
        iree_hip_vmm_update_mappings(reservation, normalized_count, mappings);
  }
  if (mappings != inline_mappings) {
    iree_allocator_free(iree_allocator_system(), mappings);
  }
  return result;
}

static hipError_t iree_hip_vmm_detach_failed(
    iree_hip_vmm_reservation_t* reservation, size_t offset, size_t size) {
  if (offset != 0 || size != reservation->size) {
    return reservation->mapping_failure;
  }
  hipError_t result = iree_hip_vmm_from_hrx_status(hrx_virtual_buffer_detach(
      reservation->virtual_buffer, (hrx_memory_scope_t){0}));
  if (result == hipSuccess) {
    while (reservation->mapping_count) {
      iree_hip_vmm_mapping_reference_remove(
          reservation->mappings[--reservation->mapping_count].allocation);
    }
    iree_allocator_free(iree_allocator_system(), reservation->access_ranges);
    reservation->access_ranges = NULL;
    reservation->access_range_count = 0;
  }
  return result;
}

hipError_t iree_hip_vmm_unmap(void* ptr, size_t size) {
  if (!ptr || size == 0) {
    return hipErrorInvalidValue;
  }
  iree_hip_vmm_reservation_t* reservation =
      iree_hip_vmm_lookup_reservation((uintptr_t)ptr,
                                      /*require_base=*/false);
  if (!reservation) {
    return hipErrorInvalidValue;
  }
  const size_t offset = (uintptr_t)ptr - reservation->base_address;

  iree_slim_mutex_lock(&reservation->mutex);
  hipError_t result = hipSuccess;
  if (reservation->mapping_failure != hipSuccess && !reservation->retiring) {
    result = iree_hip_vmm_detach_failed(reservation, offset, size);
    iree_slim_mutex_unlock(&reservation->mutex);
    iree_hip_vmm_reservation_release(reservation);
    return result;
  }
  if (reservation->retiring ||
      !iree_hip_vmm_range_is_valid(reservation->size, offset, size,
                                   reservation->granularity) ||
      !iree_hip_vmm_mapped_range_is_complete(reservation, offset, size)) {
    result = hipErrorInvalidValue;
  }
  iree_hip_vmm_mapping_t* updated_mappings = NULL;
  size_t updated_mapping_count = 0;
  if (result == hipSuccess) {
    result = iree_hip_vmm_build_mapping_unmap(
        reservation, offset, size, &updated_mappings, &updated_mapping_count);
  }
  iree_hip_vmm_access_range_t* updated_access_ranges = NULL;
  size_t updated_access_range_count = 0;
  if (result == hipSuccess) {
    // A NULL location removes this interval from every location's access
    // ledger. Allocate the complete replacement before changing native state.
    result = iree_hip_vmm_build_access_update(
        reservation->access_ranges, reservation->access_range_count,
        /*location=*/NULL, offset, size, hipMemAccessFlagsProtNone,
        /*insert_update=*/false, &updated_access_ranges,
        &updated_access_range_count);
  }
  size_t retained_mapping_count = 0;
  for (size_t i = 0; i < updated_mapping_count && result == hipSuccess; ++i) {
    result =
        iree_hip_vmm_mapping_reference_add(updated_mappings[i].allocation,
                                           /*require_public_reference=*/false);
    if (result == hipSuccess) {
      ++retained_mapping_count;
    }
  }
  if (result == hipSuccess) {
    result = iree_hip_vmm_remove_mappings(reservation, offset, size);
  }
  if (result != hipSuccess) {
    for (size_t i = 0; i < retained_mapping_count; ++i) {
      iree_hip_vmm_mapping_reference_remove(updated_mappings[i].allocation);
    }
  } else {
    iree_hip_vmm_mapping_t* old_mappings = reservation->mappings;
    const size_t old_mapping_count = reservation->mapping_count;
    reservation->mappings = updated_mappings;
    reservation->mapping_count = updated_mapping_count;
    reservation->mapping_capacity = updated_mapping_count;
    updated_mappings = NULL;

    iree_allocator_free(iree_allocator_system(), reservation->access_ranges);
    reservation->access_ranges = updated_access_ranges;
    reservation->access_range_count = updated_access_range_count;
    updated_access_ranges = NULL;

    for (size_t i = 0; i < old_mapping_count; ++i) {
      iree_hip_vmm_mapping_reference_remove(old_mappings[i].allocation);
    }
    iree_allocator_free(iree_allocator_system(), old_mappings);
  }
  iree_allocator_free(iree_allocator_system(), updated_access_ranges);
  iree_allocator_free(iree_allocator_system(), updated_mappings);
  iree_slim_mutex_unlock(&reservation->mutex);
  iree_hip_vmm_reservation_release(reservation);
  return result;
}

typedef struct iree_hip_vmm_access_projection_t {
  // Concrete location in the sealed group's memory namespace.
  hrx_memory_scope_t scope;
  // Native page-table identity shared by logically distinct access locations.
  uint32_t projection;
  // Final requested permissions for this location.
  hrx_memory_access_t access;
} iree_hip_vmm_access_projection_t;

static hipError_t iree_hip_vmm_apply_access(
    iree_hip_vmm_reservation_t* reservation, size_t offset, size_t size,
    const hipMemAccessDesc* descriptors, size_t count) {
  iree_hip_vmm_access_projection_t plans[IREE_HAL_STREAMING_MAX_DEVICES + 1];
  size_t plan_count = 0;
  iree_hip_vmm_access_range_t* updated = NULL;
  size_t updated_count = 0;
  const iree_hip_vmm_access_range_t* previous = reservation->access_ranges;
  size_t previous_count = reservation->access_range_count;
  hipError_t result = hipSuccess;
  for (size_t i = 0; i < count && result == hipSuccess; ++i) {
    const hipMemAccessDesc* descriptor = &descriptors[i];
    iree_hip_vmm_access_range_t* next = NULL;
    size_t next_count = 0;
    result = iree_hip_vmm_build_access_update(
        previous, previous_count, &descriptor->location, offset, size,
        descriptor->flags, true, &next, &next_count);
    if (result == hipSuccess) {
      iree_allocator_free(iree_allocator_system(), updated);
      updated = next;
      updated_count = next_count;
      previous = updated;
      previous_count = updated_count;
    }
    hrx_device_t device = reservation->device;
    const bool host = descriptor->location.type == hipMemLocationTypeHost;
    if (result == hipSuccess && !host) {
      device =
          iree_hal_streaming_device_entry(descriptor->location.id)->hrx_device;
    }
    hrx_memory_scope_t scope = {0};
    if (result == hipSuccess) {
      result = iree_hip_vmm_query_memory_scope(device, host, &scope);
    }
    uint32_t projection = 0;
    if (result == hipSuccess) {
      result =
          iree_hip_vmm_from_hrx_status(hrx_virtual_buffer_resolve_projection(
              reservation->virtual_buffer, scope, &projection));
    }
    if (result == hipSuccess) {
      const iree_hal_buffer_memory_view_t memory =
          iree_hal_buffer_memory_view(reservation->streaming_buffer->buffer);
      const iree_hal_buffer_interface_t type =
          host ? IREE_HAL_BUFFER_INTERFACE_HOST
               : IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS;
      const iree_hal_buffer_native_binding_slot_t slot = {
          .index = memory.contract->scopes[scope.id].bindings[type],
          .type = type,
      };
      const iree_hal_buffer_native_binding_t binding =
          iree_hal_buffer_memory_native_binding(&memory, slot);
      const uintptr_t address = host ? (uintptr_t)binding.host_pointer
                                     : (uintptr_t)binding.device_address;
      // HIP exposes one pointer, including values embedded in user bytes.
      // A valid HAL projection at another address cannot satisfy that ABI.
      if (descriptor->flags != hipMemAccessFlagsProtNone &&
          address != reservation->base_address) {
        result = hipErrorNotSupported;
      }
    }
    if (result == hipSuccess) {
      size_t position = 0;
      while (position < plan_count && plans[position].scope.id != scope.id) {
        ++position;
      }
      if (position == plan_count) {
        ++plan_count;
      }
      plans[position] = (iree_hip_vmm_access_projection_t){
          .scope = scope,
          .projection = projection,
          .access = descriptor->flags == hipMemAccessFlagsProtReadWrite
                        ? HRX_MEMORY_ACCESS_ALL
                    : descriptor->flags == hipMemAccessFlagsProtRead
                        ? HRX_MEMORY_ACCESS_READ
                        : HRX_MEMORY_ACCESS_NONE,
      };
    }
  }
  size_t capacity = 0;
  if (result == hipSuccess &&
      !iree_host_size_checked_mul(plan_count, reservation->mapping_count,
                                  &capacity)) {
    result = hipErrorOutOfMemory;
  }
  hrx_memory_mapping_t inline_mappings[8];
  hrx_memory_mapping_t* mappings = inline_mappings;
  if (result == hipSuccess && capacity > IREE_ARRAYSIZE(inline_mappings)) {
    result = iree_hip_vmm_from_iree_status(
        iree_allocator_malloc_array(iree_allocator_system(), capacity,
                                    sizeof(*mappings), (void**)&mappings));
  }
  size_t mapping_count = 0;
  for (size_t i = 0; i < plan_count && result == hipSuccess; ++i) {
    bool shared = false;
    for (size_t j = 0; j < i; ++j) {
      if (plans[j].projection == plans[i].projection) {
        shared = true;
        if (plans[j].access != plans[i].access) {
          result = hipErrorNotSupported;
        }
      }
    }
    if (shared || result != hipSuccess) {
      continue;
    }
    const size_t end = offset + size;
    size_t position = iree_hip_vmm_mapping_containing(reservation, offset);
    while (position < reservation->mapping_count &&
           reservation->mappings[position].virtual_offset < end) {
      const iree_hip_vmm_mapping_t* binding =
          &reservation->mappings[position++];
      const size_t begin = iree_max(offset, binding->virtual_offset);
      const size_t length =
          iree_min(end, binding->virtual_offset + binding->size) - begin;
      mappings[mapping_count++] = (hrx_memory_mapping_t){
          .target = reservation->virtual_buffer,
          .scope = plans[i].scope,
          .target_offset = begin,
          .byte_length = length,
          .source = binding->allocation->backing,
          .source_offset =
              binding->physical_offset + begin - binding->virtual_offset,
          .access = plans[i].access,
          .operation = HRX_MEMORY_MAPPING_OPERATION_PROTECT,
      };
    }
  }
  if (result == hipSuccess) {
    result = iree_hip_vmm_update_mappings(reservation, mapping_count, mappings);
  }
  if (result == hipSuccess) {
    iree_allocator_free(iree_allocator_system(), reservation->access_ranges);
    reservation->access_ranges = updated;
    reservation->access_range_count = updated_count;
    updated = NULL;
  }
  if (mappings != inline_mappings) {
    iree_allocator_free(iree_allocator_system(), mappings);
  }
  iree_allocator_free(iree_allocator_system(), updated);
  return result;
}

hipError_t iree_hip_vmm_set_access(void* ptr, size_t size,
                                   const hipMemAccessDesc* descriptors,
                                   size_t count) {
  if (!ptr || size == 0 || !descriptors || count == 0) {
    return hipErrorInvalidValue;
  }
  for (size_t i = 0; i < count; ++i) {
    hipError_t result =
        iree_hip_vmm_validate_access_descriptor(&descriptors[i]);
    if (result != hipSuccess) {
      return result;
    }
  }

  iree_hip_vmm_reservation_t* reservation =
      iree_hip_vmm_lookup_reservation((uintptr_t)ptr,
                                      /*require_base=*/false);
  if (!reservation) {
    return hipErrorInvalidValue;
  }
  const size_t offset = (uintptr_t)ptr - reservation->base_address;
  iree_slim_mutex_lock(&reservation->mutex);
  hipError_t result = hipSuccess;
  if (reservation->mapping_failure != hipSuccess) {
    result = reservation->mapping_failure;
  } else if (reservation->retiring ||
             !iree_hip_vmm_range_is_valid(reservation->size, offset, size,
                                          reservation->granularity) ||
             !iree_hip_vmm_mapped_range_is_complete(reservation, offset,
                                                    size)) {
    result = hipErrorInvalidValue;
  }
  if (result == hipSuccess) {
    result = iree_hip_vmm_apply_access(reservation, offset, size, descriptors,
                                       count);
  }
  iree_slim_mutex_unlock(&reservation->mutex);
  iree_hip_vmm_reservation_release(reservation);
  return result;
}

hipError_t iree_hip_vmm_get_access(unsigned long long* flags,
                                   const hipMemLocation* location, void* ptr) {
  if (!flags || !ptr) {
    return hipErrorInvalidValue;
  }
  hipError_t result = iree_hip_vmm_validate_access_location(location);
  if (result != hipSuccess) {
    return result;
  }
  iree_hip_vmm_reservation_t* reservation =
      iree_hip_vmm_lookup_reservation((uintptr_t)ptr,
                                      /*require_base=*/false);
  if (!reservation) {
    return hipErrorInvalidValue;
  }
  const size_t offset = (uintptr_t)ptr - reservation->base_address;

  iree_slim_mutex_lock(&reservation->mutex);
  if (reservation->mapping_failure != hipSuccess) {
    result = reservation->mapping_failure;
  } else if (reservation->retiring ||
             iree_hip_vmm_mapping_containing(reservation, offset) == SIZE_MAX) {
    result = hipErrorInvalidValue;
  } else {
    *flags = hipMemAccessFlagsProtNone;
    for (size_t i = 0; i < reservation->access_range_count; ++i) {
      const iree_hip_vmm_access_range_t* range = &reservation->access_ranges[i];
      if (iree_hip_vmm_access_location_matches(range, location) &&
          offset >= range->offset && offset - range->offset < range->size) {
        *flags = range->flags;
        break;
      }
    }
  }
  iree_slim_mutex_unlock(&reservation->mutex);
  iree_hip_vmm_reservation_release(reservation);
  return result;
}

hipError_t iree_hip_vmm_get_allocation_granularity(
    size_t* granularity, const hipMemAllocationProp* properties,
    hipMemAllocationGranularity_flags option) {
  if (!granularity) {
    return hipErrorInvalidValue;
  }
  hipError_t result = iree_hip_vmm_validate_properties(properties);
  if (result == hipErrorInvalidDevice) {
    result = hipErrorInvalidValue;
  }
  if (result != hipSuccess) {
    return result;
  }
  if (option != hipMemAllocationGranularityMinimum &&
      option != hipMemAllocationGranularityRecommended) {
    return hipErrorInvalidValue;
  }
  int device_ordinal = 0;
  iree_hal_streaming_device_t* device = NULL;
  result = iree_hip_vmm_get_device_for_properties(properties, &device_ordinal,
                                                  &device);
  if (result != hipSuccess) {
    return result;
  }
  size_t minimum = 0;
  size_t recommended = 0;
  result = iree_hip_vmm_query_granularity(
      device, iree_hip_vmm_source_kind(properties), &minimum, &recommended);
  if (result == hipSuccess) {
    *granularity =
        option == hipMemAllocationGranularityMinimum ? minimum : recommended;
  }
  return result;
}

hipError_t iree_hip_vmm_get_allocation_properties(
    hipMemAllocationProp* properties, hipMemGenericAllocationHandle_t handle) {
  if (!properties || !handle) {
    return hipErrorInvalidValue;
  }
  iree_hip_vmm_allocation_t* allocation =
      iree_hip_vmm_lookup_allocation(handle);
  if (!allocation) {
    return hipErrorInvalidValue;
  }
  iree_slim_mutex_lock(&allocation->mutex);
  hipError_t result = hipSuccess;
  if (allocation->retiring || allocation->public_reference_count == 0) {
    result = hipErrorInvalidValue;
  } else {
    *properties = allocation->properties;
  }
  iree_slim_mutex_unlock(&allocation->mutex);
  iree_hip_vmm_allocation_release(allocation);
  return result;
}

hipError_t iree_hip_vmm_retain_allocation_handle(
    hipMemGenericAllocationHandle_t* handle, void* address) {
  if (!handle || !address) {
    return hipErrorInvalidValue;
  }
  *handle = NULL;
  iree_hip_vmm_reservation_t* reservation =
      iree_hip_vmm_lookup_reservation((uintptr_t)address,
                                      /*require_base=*/false);
  if (!reservation) {
    return hipErrorInvalidValue;
  }
  const size_t offset = (uintptr_t)address - reservation->base_address;
  iree_slim_mutex_lock(&reservation->mutex);
  const size_t mapping_position =
      iree_hip_vmm_mapping_containing(reservation, offset);
  hipError_t result = hipSuccess;
  if (reservation->retiring || mapping_position == SIZE_MAX) {
    result = hipErrorInvalidValue;
  } else {
    iree_hip_vmm_allocation_t* allocation =
        reservation->mappings[mapping_position].allocation;
    iree_slim_mutex_lock(&allocation->mutex);
    if (allocation->retiring ||
        allocation->public_reference_count == UINT64_MAX) {
      result = hipErrorInvalidValue;
    } else {
      ++allocation->public_reference_count;
      *handle = (hipMemGenericAllocationHandle_t)allocation->handle_key;
    }
    iree_slim_mutex_unlock(&allocation->mutex);
  }
  iree_slim_mutex_unlock(&reservation->mutex);
  iree_hip_vmm_reservation_release(reservation);
  return result;
}
