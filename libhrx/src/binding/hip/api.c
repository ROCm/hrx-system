// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// _GNU_SOURCE must be defined before any system header so that <dlfcn.h>
// exposes the GNU extensions dladdr()/Dl_info and the RTLD_NOLOAD flag, which
// hipGetProcAddress() uses to resolve symbols against this shared object
// itself rather than the process-global scope.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "binding/hip/api.h"

#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "binding/hip/array_lifetime.h"
#include "binding/hip/binding_internal.h"
#include "binding/hip/blocking_printf_provider.h"
#include "binding/hip/copy_endpoints.h"
#include "binding/hip/copy_geometry.h"
#include "binding/hip/device_properties.h"
#include "binding/hip/device_selection.h"
#include "binding/hip/error_state.h"
#include "binding/hip/execution_context.h"
#include "binding/hip/execution_resource.h"
#include "binding/hip/execution_resource_descriptor.h"
#include "binding/hip/function_attributes.h"
#include "binding/hip/function_handle.h"
#include "binding/hip/handle_registry.h"
#include "binding/hip/host_registration.h"
#include "binding/hip/launch_params.h"
#include "binding/hip/peer.h"
#include "binding/hip/staged_copy.h"
#include "binding/hip/status_conversion.h"
#include "binding/hip/stream.h"
#include "binding/hip/stream_value.h"
#include "binding/hip/vmm.h"
#include "common/context.h"
#include "common/device.h"
#include "common/direct_transfer.h"
#include "common/event.h"
#include "common/graph.h"
#include "common/graph_memory.h"
#include "common/hrx_bridge.h"
#include "common/init.h"
#include "common/kernel_arguments.h"
#include "common/mem_pool.h"
#include "common/memory.h"
#include "common/module.h"
#include "common/occupancy.h"
#include "common/peer.h"
#include "common/stream.h"
#include "common/stream_value.h"
#include "common/tls.h"
#include "hrx_runtime.h"
#include "iree/base/threading/call_once.h"
#include "libhrx/src/libhrx/device.h"
#include "libhrx/src/libhrx/runtime.h"

static_assert(hipStreamWaitValueGte == IREE_HIP_STREAM_WAIT_VALUE_GTE,
              "stream wait GTE flag mismatch");
static_assert(hipStreamWaitValueEq == IREE_HIP_STREAM_WAIT_VALUE_EQ,
              "stream wait EQ flag mismatch");
static_assert(hipStreamWaitValueAnd == IREE_HIP_STREAM_WAIT_VALUE_AND,
              "stream wait AND flag mismatch");
static_assert(hipStreamWaitValueNor == IREE_HIP_STREAM_WAIT_VALUE_NOR,
              "stream wait NOR flag mismatch");
static_assert(hipStreamWriteValueDefault == IREE_HIP_STREAM_WRITE_VALUE_DEFAULT,
              "stream write flag mismatch");
static_assert(hipExtStreamWriteValueIncrement ==
                  IREE_HIP_EXT_STREAM_WRITE_VALUE_INCREMENT,
              "stream write increment flag mismatch");
static_assert(hipExtStreamWriteValueDecrement ==
                  IREE_HIP_EXT_STREAM_WRITE_VALUE_DECREMENT,
              "stream write decrement flag mismatch");
static_assert(sizeof(hipStreamBatchMemOpParams) == 6 * sizeof(uint64_t),
              "stream batch operation ABI mismatch");

//===----------------------------------------------------------------------===//
// Debug logging
//===----------------------------------------------------------------------===//

#ifndef IREE_HIP_VERBOSE_DEBUG
#define IREE_HIP_VERBOSE_DEBUG 0
#endif

#if IREE_HIP_VERBOSE_DEBUG
#define HIP_DEBUG_LOG(fmt, ...)          \
  do {                                   \
    fprintf(stderr, fmt, ##__VA_ARGS__); \
    fflush(stderr);                      \
  } while (0)
#else
#define HIP_DEBUG_LOG(fmt, ...) ((void)0)
#endif

//===----------------------------------------------------------------------===//
// HRX binding identification
//===----------------------------------------------------------------------===//

typedef struct hrx_hip_info_t {
  int version_major;
  int version_minor;
  int version_patch;
  const char* build_type;
  const char* iree_hal_driver;
  const char* backend_lib;
} hrx_hip_info_t;

static void iree_hip_sanitize_device_name(char* name) {
  if (!name) {
    return;
  }
  char* node_suffix = strstr(name, " (Node ");
  if (node_suffix) {
    *node_suffix = '\0';
  }
}

static const iree_hal_physical_device_identity_t*
iree_hip_physical_device_identity(const iree_hal_streaming_device_t* device) {
  const iree_hal_device_identity_spec_t* logical_identity =
      iree_hal_device_spec_identity(iree_hal_device_spec(device->hal_device));
  if (!logical_identity || logical_identity->physical_device_count == 0) {
    return NULL;
  }
  for (iree_host_size_t i = 0; i < logical_identity->physical_device_count;
       ++i) {
    const iree_hal_physical_device_spec_t* physical_device =
        &logical_identity->physical_devices[i];
    if (physical_device->physical_ordinal == device->ordinal) {
      return &physical_device->identity;
    }
  }
  // A logical device containing one physical device has an unambiguous
  // identity even when its backend ordinal differs from the HIP ordinal.
  if (logical_identity->physical_device_count == 1) {
    return &logical_identity->physical_devices[0].identity;
  }
  return NULL;
}

static void iree_hip_copy_device_uuid(const iree_hal_streaming_device_t* device,
                                      const iree_hal_uuid_t* source,
                                      hipUUID* target) {
  const iree_hal_device_identity_spec_t* identity =
      iree_hal_device_spec_identity(iree_hal_device_spec(device->hal_device));
  iree_hip_format_device_uuid(identity->driver_id, source, target->bytes);
}

HIPAPI int hrx_hip_binding_active(void) { return 1; }

HIPAPI void hrx_hip_binding_info(hrx_hip_info_t* out_info) {
  if (!out_info) {
    return;
  }
  out_info->version_major = HRX_VERSION_MAJOR;
  out_info->version_minor = HRX_VERSION_MINOR;
  out_info->version_patch = HRX_VERSION_PATCH;
#ifdef NDEBUG
  out_info->build_type = "Release";
#else
  out_info->build_type = "Debug";
#endif
  const char* driver = getenv("IREE_HAL_DRIVER");
  out_info->iree_hal_driver = driver ? driver : "(default)";
  const char* backend = getenv("HIP_PASSTHROUGH_BACKEND_LIB");
  out_info->backend_lib = backend ? backend : "(none)";
}

static bool iree_hip_graph_handle_is_live(hipGraph_t graph);
static hipError_t iree_hip_resolve_function_symbol(
    iree_hal_streaming_context_t* context, const void* function_address,
    iree_hal_streaming_symbol_t** out_symbol,
    iree_hal_streaming_module_t** out_module);
static hipError_t iree_hip_graph_add_memcpy_node(
    iree_hal_streaming_graph_t* graph, const hipGraphNode_t* dependencies,
    size_t dependency_count, const void* copy_params, hipGraphNode_t* out_node);
static hipError_t iree_hip_graph_add_memcpy_node_1d(
    iree_hal_streaming_graph_t* graph, const hipGraphNode_t* dependencies,
    size_t dependency_count, void* dst, const void* src, size_t count,
    hipMemcpyKind kind, hipGraphNode_t* out_node);

#define IREE_HIP_ARRAY_MAGIC 0x6872786869706179ull
// HRX HIP arrays are backed by normal device allocations. The practical limit
// is checked allocation size and available device memory; HIP device attributes
// expose these dimensions as int-valued fields.
#define IREE_HIP_ARRAY_MAX_DIMENSION INT_MAX
#define IREE_HIP_ARRAY_MAX_1D IREE_HIP_ARRAY_MAX_DIMENSION
#define IREE_HIP_ARRAY_MAX_2D_WIDTH IREE_HIP_ARRAY_MAX_DIMENSION
#define IREE_HIP_ARRAY_MAX_2D_HEIGHT IREE_HIP_ARRAY_MAX_DIMENSION
#define IREE_HIP_ARRAY_MAX_3D_WIDTH IREE_HIP_ARRAY_MAX_DIMENSION
#define IREE_HIP_ARRAY_MAX_3D_HEIGHT IREE_HIP_ARRAY_MAX_DIMENSION
#define IREE_HIP_ARRAY_MAX_3D_DEPTH IREE_HIP_ARRAY_MAX_DIMENSION
struct hipArray_st {
  // Active-use leases drained by the thread closing the public handle.
  iree_hip_array_lifetime_t lifetime;
  // Next live array handle in the process registry.
  struct hipArray_st* next_live_array;
  // Magic value used to reject invalid or freed handles.
  uint64_t magic;
  // Channel descriptor supplied at allocation time.
  hipChannelFormatDesc desc;
  // Public logical extent reported by descriptor APIs.
  hipExtent public_extent;
  // Normalized backing extent used for storage and copies.
  hipExtent extent;
  // Driver API format equivalent for desc.
  hipArray_Format format;
  // Driver API channel count equivalent for desc.
  unsigned int num_channels;
  // Allocation flags supplied at allocation time.
  unsigned int flags;
  // Context that owns the backing device allocation.
  iree_hal_streaming_context_t* context;
  // Backing device buffer wrapper registered in the context table.
  iree_hal_streaming_buffer_t* buffer;
  // Backing device pointer exported from the buffer wrapper.
  iree_hal_streaming_deviceptr_t device_ptr;
  // Bytes per array element.
  size_t element_size;
  // Logical row width in bytes.
  size_t width_bytes;
  // Pitched row stride in bytes.
  size_t pitch;
  // Rows per depth slice.
  size_t rows_per_slice;
  // Bytes per depth slice.
  size_t slice_pitch;
  // Total allocation size in bytes.
  size_t allocation_size;
};

typedef struct iree_hip_memcpy3d_array_ownership_t {
  // Source array retained while translated pointers are in use.
  struct hipArray_st* src_array;
  // Destination array retained while translated pointers are in use.
  struct hipArray_st* dst_array;
} iree_hip_memcpy3d_array_ownership_t;

static iree_once_flag iree_hip_array_registry_mutex_once = IREE_ONCE_FLAG_INIT;
static iree_slim_mutex_t iree_hip_array_registry_mutex;
static struct hipArray_st* iree_hip_array_registry_head = NULL;

#if defined(HRX_ENABLE_ARRAY_LEASE_TEST_HOOK)
void iree_hip_notify_array_lease_observer(void);
#endif  // HRX_ENABLE_ARRAY_LEASE_TEST_HOOK

static void iree_hip_array_registry_mutex_initialize(void) {
  iree_slim_mutex_initialize(&iree_hip_array_registry_mutex);
}

static void iree_hip_array_registry_lock(void) {
  iree_call_once(&iree_hip_array_registry_mutex_once,
                 iree_hip_array_registry_mutex_initialize);
  iree_slim_mutex_lock(&iree_hip_array_registry_mutex);
}

static hipError_t iree_hip_array_retain(hipArray_const_t array,
                                        struct hipArray_st** out);

static hipError_t iree_hip_array_destroy(struct hipArray_st* array);

static void iree_hip_array_release(struct hipArray_st* array);

static hipError_t iree_hip_array_byte_range_to_elements(
    hipArray_const_t array, size_t byte_offset, size_t byte_width,
    size_t* out_element_offset, size_t* out_element_width);

static hipError_t iree_hip_array_byte_range_to_elements_for_array(
    const struct hipArray_st* array, size_t byte_offset, size_t byte_width,
    size_t* out_element_offset, size_t* out_element_width);

static hipError_t iree_hip_memcpy2d_array_to_3d_params(
    const hip_Memcpy2D* copy, hipMemcpy3DParms* out_params);

static hipError_t iree_hip_array_validate_extent_limits(hipExtent extent);

static void iree_hip_array_registry_insert(struct hipArray_st* array) {
  iree_hip_array_registry_lock();
  array->next_live_array = iree_hip_array_registry_head;
  iree_hip_array_registry_head = array;
  iree_slim_mutex_unlock(&iree_hip_array_registry_mutex);
}

static bool iree_hip_array_registry_remove(hipArray_t array,
                                           struct hipArray_st** out_array) {
  if (out_array) {
    *out_array = NULL;
  }
  if (!array) {
    return false;
  }
  bool removed = false;
  iree_hip_array_registry_lock();
  struct hipArray_st** current = &iree_hip_array_registry_head;
  while (*current) {
    if (*current == array) {
      if (out_array) {
        *out_array = *current;
      }
      iree_hip_array_lifetime_begin_close(&array->lifetime);
      *current = array->next_live_array;
      array->next_live_array = NULL;
      removed = true;
      break;
    }
    current = &(*current)->next_live_array;
  }
  iree_slim_mutex_unlock(&iree_hip_array_registry_mutex);
  return removed;
}

static bool iree_hip_array_registry_lookup(hipArray_const_t array,
                                           struct hipArray_st** out) {
  if (out) {
    *out = NULL;
  }
  if (!array) {
    return false;
  }
  bool found = false;
  iree_hip_array_registry_lock();
  for (struct hipArray_st* current = iree_hip_array_registry_head; current;
       current = current->next_live_array) {
    if (current == array && current->magic == IREE_HIP_ARRAY_MAGIC) {
      found = iree_hip_array_lifetime_try_acquire(&current->lifetime);
      if (found && out) {
        *out = current;
      }
      break;
    }
  }
  iree_slim_mutex_unlock(&iree_hip_array_registry_mutex);
  return found;
}

//===----------------------------------------------------------------------===//
// Memory pool handles
//===----------------------------------------------------------------------===//

struct hipMemPool_st {
  // References held by the live-handle registry and active API callers.
  iree_atomic_ref_count_t ref_count;
  // Next live pool handle in the process registry.
  struct hipMemPool_st* next_live_pool;
  // Compatibility pool owned by a user-created handle, or NULL for a default
  // handle that resolves the current default dynamically.
  iree_hal_streaming_mem_pool_t* memory_pool;
  // Device ordinal associated with the pool's allocation location.
  int device_ordinal;
  // Allocation type accepted by this pool handle.
  hipMemAllocationType allocation_type;
  // True when this handle resolves the device's default pool dynamically.
  bool is_default;
};

typedef struct iree_hip_managed_mem_pool_selection_t {
  // Next managed-pool selection in the process registry.
  struct iree_hip_managed_mem_pool_selection_t* next;
  // Device ordinal associated with the selected managed pool.
  int device_ordinal;
  // Retained pool handle selected for managed allocations on the device.
  struct hipMemPool_st* pool;
} iree_hip_managed_mem_pool_selection_t;

static iree_once_flag iree_hip_mem_pool_registry_mutex_once =
    IREE_ONCE_FLAG_INIT;
static iree_slim_mutex_t iree_hip_mem_pool_registry_mutex;
static struct hipMemPool_st* iree_hip_mem_pool_registry_head = NULL;
static iree_hip_managed_mem_pool_selection_t*
    iree_hip_managed_mem_pool_selection_head = NULL;

static void iree_hip_mem_pool_registry_mutex_initialize(void) {
  iree_slim_mutex_initialize(&iree_hip_mem_pool_registry_mutex);
}

static void iree_hip_mem_pool_registry_lock(void) {
  iree_call_once(&iree_hip_mem_pool_registry_mutex_once,
                 iree_hip_mem_pool_registry_mutex_initialize);
  iree_slim_mutex_lock(&iree_hip_mem_pool_registry_mutex);
}

static void iree_hip_mem_pool_release(struct hipMemPool_st* pool) {
  if (!pool) {
    return;
  }
  if (iree_atomic_ref_count_dec(&pool->ref_count) != 1) {
    return;
  }
  iree_hal_streaming_mem_pool_release(pool->memory_pool);
  iree_allocator_free(iree_allocator_system(), pool);
}

// Default handles and managed-pool selections belong to the runtime. Explicitly
// created handles remain application-owned and must be destroyed by the caller.
static void iree_hip_mem_pool_trim(void) {
  struct hipMemPool_st* default_pools = NULL;
  iree_hip_mem_pool_registry_lock();
  struct hipMemPool_st** current = &iree_hip_mem_pool_registry_head;
  while (*current) {
    struct hipMemPool_st* pool = *current;
    if (pool->is_default) {
      *current = pool->next_live_pool;
      pool->next_live_pool = default_pools;
      default_pools = pool;
    } else {
      current = &pool->next_live_pool;
    }
  }
  iree_hip_managed_mem_pool_selection_t* selections =
      iree_hip_managed_mem_pool_selection_head;
  iree_hip_managed_mem_pool_selection_head = NULL;
  iree_slim_mutex_unlock(&iree_hip_mem_pool_registry_mutex);

  while (selections) {
    iree_hip_managed_mem_pool_selection_t* next = selections->next;
    iree_hip_mem_pool_release(selections->pool);
    iree_allocator_free(iree_allocator_system(), selections);
    selections = next;
  }
  while (default_pools) {
    struct hipMemPool_st* next = default_pools->next_live_pool;
    iree_hip_mem_pool_release(default_pools);
    default_pools = next;
  }
}

static hipError_t iree_hip_mem_pool_registry_acquire(
    hipMemPool_t pool, struct hipMemPool_st** out_pool) {
  if (out_pool) {
    *out_pool = NULL;
  }
  if (!pool) {
    return hipErrorInvalidValue;
  }

  iree_hip_mem_pool_registry_lock();
  for (struct hipMemPool_st* current = iree_hip_mem_pool_registry_head; current;
       current = current->next_live_pool) {
    if (current == pool) {
      iree_atomic_ref_count_inc(&current->ref_count);
      if (out_pool) {
        *out_pool = current;
      }
      iree_slim_mutex_unlock(&iree_hip_mem_pool_registry_mutex);
      return hipSuccess;
    }
  }
  iree_slim_mutex_unlock(&iree_hip_mem_pool_registry_mutex);
  return hipErrorInvalidValue;
}

static hipError_t iree_hip_mem_pool_create_handle(
    iree_hal_streaming_mem_pool_t* memory_pool, int device_ordinal,
    hipMemAllocationType allocation_type, bool is_default,
    hipMemPool_t* out_pool) {
  *out_pool = NULL;
  struct hipMemPool_st* pool = NULL;
  iree_status_t status = iree_allocator_malloc(iree_allocator_system(),
                                               sizeof(*pool), (void**)&pool);
  if (!iree_status_is_ok(status)) {
    return iree_status_to_hip_result(status);
  }

  memset(pool, 0, sizeof(*pool));
  iree_atomic_ref_count_init(&pool->ref_count);
  pool->memory_pool = memory_pool;
  pool->device_ordinal = device_ordinal;
  pool->allocation_type = allocation_type;
  pool->is_default = is_default;

  iree_hip_mem_pool_registry_lock();
  pool->next_live_pool = iree_hip_mem_pool_registry_head;
  iree_hip_mem_pool_registry_head = pool;
  iree_slim_mutex_unlock(&iree_hip_mem_pool_registry_mutex);
  *out_pool = pool;
  return hipSuccess;
}

static hipError_t iree_hip_mem_pool_get_default(
    int device_ordinal, hipMemAllocationType allocation_type,
    hipMemPool_t* out_pool) {
  *out_pool = NULL;
  iree_hip_mem_pool_registry_lock();
  for (struct hipMemPool_st* current = iree_hip_mem_pool_registry_head; current;
       current = current->next_live_pool) {
    if (current->is_default && current->device_ordinal == device_ordinal &&
        current->allocation_type == allocation_type) {
      *out_pool = current;
      iree_slim_mutex_unlock(&iree_hip_mem_pool_registry_mutex);
      return hipSuccess;
    }
  }
  iree_slim_mutex_unlock(&iree_hip_mem_pool_registry_mutex);

  struct hipMemPool_st* pool = NULL;
  iree_status_t status = iree_allocator_malloc(iree_allocator_system(),
                                               sizeof(*pool), (void**)&pool);
  if (!iree_status_is_ok(status)) {
    return iree_status_to_hip_result(status);
  }
  memset(pool, 0, sizeof(*pool));
  iree_atomic_ref_count_init(&pool->ref_count);
  pool->device_ordinal = device_ordinal;
  pool->allocation_type = allocation_type;
  pool->is_default = true;

  iree_hip_mem_pool_registry_lock();
  for (struct hipMemPool_st* current = iree_hip_mem_pool_registry_head; current;
       current = current->next_live_pool) {
    if (current->is_default && current->device_ordinal == device_ordinal &&
        current->allocation_type == allocation_type) {
      *out_pool = current;
      iree_slim_mutex_unlock(&iree_hip_mem_pool_registry_mutex);
      iree_allocator_free(iree_allocator_system(), pool);
      return hipSuccess;
    }
  }
  pool->next_live_pool = iree_hip_mem_pool_registry_head;
  iree_hip_mem_pool_registry_head = pool;
  iree_slim_mutex_unlock(&iree_hip_mem_pool_registry_mutex);
  *out_pool = pool;
  return hipSuccess;
}

static hipError_t iree_hip_mem_pool_retain_backend(
    const struct hipMemPool_st* pool,
    iree_hal_streaming_mem_pool_t** out_memory_pool) {
  *out_memory_pool = NULL;
  if (!pool->is_default) {
    iree_hal_streaming_mem_pool_retain(pool->memory_pool);
    *out_memory_pool = pool->memory_pool;
    return hipSuccess;
  }

  iree_hal_streaming_device_t* device =
      iree_hal_streaming_device_entry(pool->device_ordinal);
  if (!device) {
    return hipErrorInvalidDevice;
  }
  iree_status_t status =
      iree_hal_streaming_device_ensure_default_mem_pool(device);
  if (!iree_status_is_ok(status)) {
    return iree_status_to_hip_result(status);
  }
  *out_memory_pool = iree_hal_streaming_device_retain_default_mem_pool(device);
  return *out_memory_pool ? hipSuccess : hipErrorInvalidValue;
}

static bool iree_hip_mem_pool_registry_remove(hipMemPool_t pool,
                                              struct hipMemPool_st** out_pool) {
  if (out_pool) {
    *out_pool = NULL;
  }
  if (!pool) {
    return false;
  }

  iree_hip_managed_mem_pool_selection_t* removed_selection = NULL;
  iree_hip_mem_pool_registry_lock();
  struct hipMemPool_st** current = &iree_hip_mem_pool_registry_head;
  while (*current) {
    if (*current == pool && !pool->is_default) {
      if (out_pool) {
        *out_pool = *current;
      }
      *current = pool->next_live_pool;
      pool->next_live_pool = NULL;

      iree_hip_managed_mem_pool_selection_t** selection =
          &iree_hip_managed_mem_pool_selection_head;
      while (*selection) {
        if ((*selection)->pool == pool) {
          removed_selection = *selection;
          *selection = removed_selection->next;
          break;
        }
        selection = &(*selection)->next;
      }
      iree_slim_mutex_unlock(&iree_hip_mem_pool_registry_mutex);
      if (removed_selection) {
        iree_hip_mem_pool_release(removed_selection->pool);
        iree_allocator_free(iree_allocator_system(), removed_selection);
      }
      return true;
    }
    current = &(*current)->next_live_pool;
  }
  iree_slim_mutex_unlock(&iree_hip_mem_pool_registry_mutex);
  return false;
}

static hipError_t iree_hip_mem_pool_get_current(
    iree_hal_streaming_device_t* device, int device_ordinal,
    hipMemPool_t* out_pool) {
  *out_pool = NULL;
  iree_hal_streaming_mem_pool_t* memory_pool =
      iree_hal_streaming_device_retain_mem_pool(device);
  if (!memory_pool) {
    return hipErrorInvalidValue;
  }

  iree_hip_mem_pool_registry_lock();
  for (struct hipMemPool_st* current = iree_hip_mem_pool_registry_head; current;
       current = current->next_live_pool) {
    if (!current->is_default &&
        current->allocation_type == hipMemAllocationTypePinned &&
        current->device_ordinal == device_ordinal &&
        current->memory_pool == memory_pool) {
      *out_pool = current;
      break;
    }
  }
  iree_slim_mutex_unlock(&iree_hip_mem_pool_registry_mutex);
  iree_hal_streaming_mem_pool_release(memory_pool);

  return *out_pool ? hipSuccess
                   : iree_hip_mem_pool_get_default(
                         device_ordinal, hipMemAllocationTypePinned, out_pool);
}

static hipError_t iree_hip_mem_pool_get_managed_selection(
    int device_ordinal, hipMemPool_t* out_pool) {
  *out_pool = NULL;
  iree_hip_mem_pool_registry_lock();
  for (iree_hip_managed_mem_pool_selection_t* selection =
           iree_hip_managed_mem_pool_selection_head;
       selection; selection = selection->next) {
    if (selection->device_ordinal == device_ordinal) {
      *out_pool = selection->pool;
      break;
    }
  }
  iree_slim_mutex_unlock(&iree_hip_mem_pool_registry_mutex);

  return *out_pool ? hipSuccess
                   : iree_hip_mem_pool_get_default(
                         device_ordinal, hipMemAllocationTypeManaged, out_pool);
}

static hipError_t iree_hip_mem_pool_set_managed_selection(
    int device_ordinal, struct hipMemPool_st* pool) {
  iree_hip_managed_mem_pool_selection_t* new_selection = NULL;
  iree_status_t status = iree_allocator_malloc(
      iree_allocator_system(), sizeof(*new_selection), (void**)&new_selection);
  if (!iree_status_is_ok(status)) {
    return iree_status_to_hip_result(status);
  }
  memset(new_selection, 0, sizeof(*new_selection));

  iree_hip_managed_mem_pool_selection_t* previous_selection = NULL;
  iree_hip_mem_pool_registry_lock();
  iree_hip_managed_mem_pool_selection_t** selection =
      &iree_hip_managed_mem_pool_selection_head;
  while (*selection && (*selection)->device_ordinal != device_ordinal) {
    selection = &(*selection)->next;
  }
  if (*selection) {
    previous_selection = *selection;
    *selection = previous_selection->next;
  }
  new_selection->device_ordinal = device_ordinal;
  new_selection->pool = pool;
  iree_atomic_ref_count_inc(&pool->ref_count);
  new_selection->next = iree_hip_managed_mem_pool_selection_head;
  iree_hip_managed_mem_pool_selection_head = new_selection;
  iree_slim_mutex_unlock(&iree_hip_mem_pool_registry_mutex);

  if (previous_selection) {
    iree_hip_mem_pool_release(previous_selection->pool);
    iree_allocator_free(iree_allocator_system(), previous_selection);
  }
  return hipSuccess;
}

static bool iree_hip_mem_pool_allocation_type_is_supported(
    hipMemAllocationType allocation_type) {
  return allocation_type == hipMemAllocationTypePinned ||
         allocation_type == hipMemAllocationTypeManaged;
}

// Pool allocation and stream-ordered release are implemented for every
// registered streaming device. This capability is independent of GPU
// architecture.
static bool iree_hip_memory_pools_supported(void) { return true; }

static bool iree_hip_device_supports_dma_buf(
    const iree_hal_streaming_device_t* device) {
  const iree_hal_external_buffer_handle_selection_t selection = {
      .handle_type_mask = IREE_HAL_TOPOLOGY_HANDLE_TYPE_DMA_BUF,
  };
  return iree_hal_device_spec_find_external_buffer_handle(
             iree_hal_device_spec(device->hal_device), &selection) != NULL;
}

//===----------------------------------------------------------------------===//
// Flag translation functions
//===----------------------------------------------------------------------===//

static bool iree_hip_stream_create_flags_are_valid(unsigned int flags) {
  return (flags & ~hipStreamNonBlocking) == 0;
}

static bool iree_hip_synchronization_policy_is_valid(
    hipSynchronizationPolicy policy) {
  switch (policy) {
    case hipSyncPolicyAuto:
    case hipSyncPolicySpin:
    case hipSyncPolicyYield:
    case hipSyncPolicyBlockingSync:
      return true;
  }
  return false;
}

static iree_hal_streaming_event_flags_t iree_hip_event_flags_to_internal(
    unsigned int hip_flags) {
  iree_hal_streaming_event_flags_t flags = IREE_HAL_STREAMING_EVENT_FLAG_NONE;
  if (hip_flags & hipEventBlockingSync) {
    flags |= IREE_HAL_STREAMING_EVENT_FLAG_BLOCKING_SYNC;
  }
  if (hip_flags & hipEventDisableTiming) {
    flags |= IREE_HAL_STREAMING_EVENT_FLAG_DISABLE_TIMING;
  }
  if (hip_flags & hipEventInterprocess) {
    flags |= IREE_HAL_STREAMING_EVENT_FLAG_INTERPROCESS;
  }
  return flags;
}

static bool iree_hip_event_create_flags_are_valid(unsigned int flags) {
  const unsigned int supported_flags =
      hipEventBlockingSync | hipEventDisableTiming | hipEventInterprocess |
      hipEventDisableSystemFence | hipEventReleaseToDevice |
      hipEventReleaseToSystem;
  if ((flags & ~supported_flags) != 0) {
    return false;
  }
  if ((flags & hipEventInterprocess) && !(flags & hipEventDisableTiming)) {
    return false;
  }
  const unsigned int release_flags =
      flags & (hipEventReleaseToDevice | hipEventReleaseToSystem |
               hipEventDisableSystemFence);
  if (release_flags && (release_flags & (release_flags - 1))) {
    return false;
  }
  return true;
}

static iree_hal_streaming_memory_flags_t iree_hip_memory_flags_to_internal(
    unsigned int hip_flags) {
  iree_hal_streaming_memory_flags_t flags = IREE_HAL_STREAMING_MEMORY_FLAG_NONE;
  if (hip_flags & hipHostRegisterPortable) {
    flags |= IREE_HAL_STREAMING_MEMORY_FLAG_PORTABLE;
  }
  if (hip_flags & hipHostRegisterMapped) {
    flags |= IREE_HAL_STREAMING_MEMORY_FLAG_PINNED;
  }
  // hipHostRegisterIoMemory could map to write-combined.
  if (hip_flags & hipHostRegisterIoMemory) {
    flags |= IREE_HAL_STREAMING_MEMORY_FLAG_WRITE_COMBINED;
  }
  return flags;
}

// Convert hipHostMalloc/hipHostRegister flags to host register flags.
// hipHostMallocPortable = 0x1, hipHostMallocMapped = 0x2 match hipHostRegister.
static iree_hal_streaming_host_register_flags_t iree_hip_host_flags_to_internal(
    unsigned int hip_flags) {
  iree_hal_streaming_host_register_flags_t flags =
      IREE_HAL_STREAMING_HOST_REGISTER_FLAG_DEFAULT;
  if (hip_flags & 0x1) {  // hipHostMallocPortable/hipHostRegisterPortable
    flags |= IREE_HAL_STREAMING_HOST_REGISTER_FLAG_PORTABLE;
  }
  if (hip_flags & 0x2) {  // hipHostMallocMapped/hipHostRegisterMapped
    flags |= IREE_HAL_STREAMING_HOST_REGISTER_FLAG_MAPPED;
  }
  if (hip_flags & 0x4) {  // hipHostMallocWriteCombined/hipHostRegisterIoMemory
    flags |= IREE_HAL_STREAMING_HOST_REGISTER_FLAG_WRITE_COMBINED;
  }
  if (hip_flags & hipExtHostRegisterCoarseGrained) {
    flags |= IREE_HAL_STREAMING_HOST_REGISTER_FLAG_HIP_COARSE_GRAINED;
  }
  if (hip_flags & hipHostMallocUncached) {
    flags |= IREE_HAL_STREAMING_HOST_REGISTER_FLAG_HIP_UNCACHED;
  }
  if (hip_flags & hipHostMallocNumaUser) {
    flags |= IREE_HAL_STREAMING_HOST_REGISTER_FLAG_HIP_NUMA_USER;
  }
  if (hip_flags & hipHostMallocCoherent) {
    flags |= IREE_HAL_STREAMING_HOST_REGISTER_FLAG_HIP_COHERENT;
  }
  if (hip_flags & hipHostMallocNonCoherent) {
    flags |= IREE_HAL_STREAMING_HOST_REGISTER_FLAG_HIP_NON_COHERENT;
  }
  return flags;
}

// Resolves the allocation's fine-grained visibility policy. HIP's default,
// mapped, uncached, coherent, and NUMA-user allocations permit host/device
// synchronization while a kernel is running; an explicit non-coherent
// allocation instead permits device caching.
static bool iree_hip_host_malloc_is_fine_grained(unsigned int hip_flags) {
  if (hip_flags == hipHostMallocDefault) {
    return true;
  }
  if (hip_flags & hipHostMallocNonCoherent) {
    return false;
  }
  return (hip_flags & (hipHostMallocMapped | hipHostMallocUncached |
                       hipHostMallocNumaUser | hipHostMallocCoherent)) != 0;
}

static hipError_t iree_hip_validate_host_malloc_flags(unsigned int flags) {
  const unsigned int allowed_flags =
      hipHostMallocPortable | hipHostMallocMapped | hipHostMallocWriteCombined |
      hipHostMallocUncached | hipHostMallocNumaUser | hipHostMallocCoherent |
      hipHostMallocNonCoherent;
  if ((flags & ~allowed_flags) != 0) {
    return hipErrorInvalidValue;
  }
  if ((flags & hipHostMallocCoherent) && (flags & hipHostMallocNonCoherent)) {
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

static hipError_t iree_hip_validate_host_alloc_flags(unsigned int flags) {
  const unsigned int allowed_flags = hipHostAllocPortable | hipHostAllocMapped |
                                     hipHostAllocWriteCombined |
                                     hipHostAllocUncached;
  if ((flags & ~allowed_flags) != 0) {
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

static hipError_t iree_hip_validate_host_allocation_size(size_t size) {
  if (size > (size_t)PTRDIFF_MAX) {
    return hipErrorOutOfMemory;
  }
  return hipSuccess;
}

static hipError_t iree_hip_validate_host_register_flags(unsigned int flags) {
  const unsigned int allowed_flags =
      hipHostRegisterPortable | hipHostRegisterMapped |
      hipHostRegisterIoMemory | hipExtHostRegisterCoarseGrained |
      hipHostMallocUncached | hipHostMallocNumaUser | hipHostMallocCoherent |
      hipHostMallocNonCoherent;
  if ((flags & ~allowed_flags) != 0) {
    return hipErrorInvalidValue;
  }
  if ((flags & hipHostMallocCoherent) && (flags & hipHostMallocNonCoherent)) {
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

static iree_hal_streaming_graph_flags_t iree_hip_graph_flags_to_internal(
    unsigned int hip_flags) {
  // HIP doesn't have specific graph creation flags, so we return none.
  return IREE_HAL_STREAMING_GRAPH_FLAG_NONE;
}

static iree_hal_streaming_graph_instantiate_flags_t
iree_hip_graph_instantiate_flags_to_internal(unsigned long long hip_flags) {
  iree_hal_streaming_graph_instantiate_flags_t flags =
      IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE;
  if (hip_flags & hipGraphInstantiateFlagAutoFreeOnLaunch) {
    flags |= IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH;
  }
  if (hip_flags & hipGraphInstantiateFlagUpload) {
    flags |= IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_UPLOAD;
  }
  if (hip_flags & hipGraphInstantiateFlagDeviceLaunch) {
    flags |= IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH;
  }
  if (hip_flags & hipGraphInstantiateFlagUseNodePriority) {
    flags |= IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY;
  }
  return flags;
}

static bool iree_hip_graph_instantiate_flags_are_supported(
    unsigned long long hip_flags) {
  const unsigned long long supported_flags =
      hipGraphInstantiateFlagAutoFreeOnLaunch;
  return (hip_flags & ~supported_flags) == 0;
}

static iree_hal_streaming_mem_pool_attr_t iree_hip_mempool_attr_to_streaming(
    hipMemPool_attribute attr) {
  switch (attr) {
    case hipMemPoolAttrReuseFollowEventDependencies:
      return IREE_HAL_STREAMING_MEM_POOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES;
    case hipMemPoolAttrReuseAllowOpportunistic:
      return IREE_HAL_STREAMING_MEM_POOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC;
    case hipMemPoolAttrReuseAllowInternalDependencies:
      return IREE_HAL_STREAMING_MEM_POOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES;
    case hipMemPoolAttrReleaseThreshold:
      return IREE_HAL_STREAMING_MEM_POOL_ATTR_RELEASE_THRESHOLD;
    case hipMemPoolAttrReservedMemCurrent:
      return IREE_HAL_STREAMING_MEM_POOL_ATTR_RESERVED_MEM_CURRENT;
    case hipMemPoolAttrReservedMemHigh:
      return IREE_HAL_STREAMING_MEM_POOL_ATTR_RESERVED_MEM_HIGH;
    case hipMemPoolAttrUsedMemCurrent:
      return IREE_HAL_STREAMING_MEM_POOL_ATTR_USED_MEM_CURRENT;
    case hipMemPoolAttrUsedMemHigh:
      return IREE_HAL_STREAMING_MEM_POOL_ATTR_USED_MEM_HIGH;
    default:
      return IREE_HAL_STREAMING_MEM_POOL_ATTR_RESERVED_MEM_CURRENT;
  }
}

static uint32_t iree_hip_mem_handle_type_to_uint(
    hipMemAllocationHandleType handle_type) {
  return (uint32_t)handle_type;
}

static uint32_t iree_hip_mem_location_type_to_uint(hipMemLocationType type) {
  switch (type) {
    case hipMemLocationTypeInvalid:
      return IREE_HAL_STREAMING_MEM_LOCATION_TYPE_INVALID;
    case hipMemLocationTypeDevice:
      return IREE_HAL_STREAMING_MEM_LOCATION_TYPE_DEVICE;
    case hipMemLocationTypeHost:
      return IREE_HAL_STREAMING_MEM_LOCATION_TYPE_HOST;
    case hipMemLocationTypeHostNuma:
      return IREE_HAL_STREAMING_MEM_LOCATION_TYPE_HOST_NUMA;
    case hipMemLocationTypeHostNumaCurrent:
      return IREE_HAL_STREAMING_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT;
    default:
      return IREE_HAL_STREAMING_MEM_LOCATION_TYPE_INVALID;
  }
}

static hipError_t iree_hip_validate_mem_pool_props(
    const hipMemPoolProps* props) {
  if (!props) {
    return hipErrorInvalidValue;
  }
  if (!iree_hip_mem_pool_allocation_type_is_supported(props->allocType)) {
    return hipErrorInvalidValue;
  }
  if (props->handleTypes != hipMemHandleTypeNone) {
    return hipErrorNotSupported;
  }
  if (props->win32SecurityAttributes) {
    return hipErrorInvalidValue;
  }
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(props->reserved); ++i) {
    if (props->reserved[i] != 0) {
      return hipErrorInvalidValue;
    }
  }
  if (props->location.type != hipMemLocationTypeDevice) {
    return hipErrorInvalidValue;
  }
  int device_count = 0;
  hipError_t count_result = hipGetDeviceCount(&device_count);
  if (count_result != hipSuccess) {
    return count_result;
  }
  if (props->location.id < 0 || props->location.id >= device_count) {
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

static iree_hal_streaming_mem_access_flags_t
iree_hip_mem_access_flags_to_internal(hipMemAccessFlags flags) {
  switch (flags) {
    case hipMemAccessFlagsProtNone:
      return IREE_HAL_STREAMING_MEM_ACCESS_FLAG_PROT_NONE;
    case hipMemAccessFlagsProtRead:
      return IREE_HAL_STREAMING_MEM_ACCESS_FLAG_PROT_READ;
    case hipMemAccessFlagsProtReadWrite:
      return IREE_HAL_STREAMING_MEM_ACCESS_FLAG_PROT_READWRITE;
    default:
      return IREE_HAL_STREAMING_MEM_ACCESS_FLAG_PROT_NONE;
  }
}

static iree_hal_streaming_context_limit_t iree_hip_limit_to_internal(
    hipLimit_t limit) {
  switch (limit) {
    case hipLimitStackSize:
      return IREE_HAL_STREAMING_CONTEXT_LIMIT_STACK_SIZE;
    case hipLimitPrintfFifoSize:
      return IREE_HAL_STREAMING_CONTEXT_LIMIT_PRINTF_FIFO_SIZE;
    case hipLimitMallocHeapSize:
      return IREE_HAL_STREAMING_CONTEXT_LIMIT_MALLOC_HEAP_SIZE;
    case hipLimitDevRuntimeSyncDepth:
      return IREE_HAL_STREAMING_CONTEXT_LIMIT_DEV_RUNTIME_SYNC_DEPTH;
    case hipLimitDevRuntimePendingLaunchCount:
      return IREE_HAL_STREAMING_CONTEXT_LIMIT_DEV_RUNTIME_PENDING_LAUNCH_COUNT;
    case hipLimitMaxL2FetchGranularity:
      return IREE_HAL_STREAMING_CONTEXT_LIMIT_MAX_L2_FETCH_GRANULARITY;
    case hipLimitPersistingL2CacheSize:
      return IREE_HAL_STREAMING_CONTEXT_LIMIT_PERSISTING_L2_CACHE_SIZE;
    default:
      // Return an invalid value that will trigger error in internal API.
      return (iree_hal_streaming_context_limit_t)-1;
  }
}

//===----------------------------------------------------------------------===//
// hrx_device_t helpers
//===----------------------------------------------------------------------===//

// Gets the hrx_device_t for a given device ordinal. The streaming device
// registry holds a hrx_device_t per device that we can use to call libhrx
// APIs directly, bypassing the streaming layer.
static inline hrx_device_t iree_hip_hrx_device(int device_ordinal) {
  iree_hal_streaming_device_t* entry = iree_hal_streaming_device_entry(
      (iree_hal_streaming_device_ordinal_t)device_ordinal);
  return entry ? entry->hrx_device : NULL;
}

// Gets the hrx_device_t from a streaming context.
static inline hrx_device_t iree_hip_hrx_device_from_context(
    iree_hal_streaming_context_t* context) {
  return context && context->device_entry ? context->device_entry->hrx_device
                                          : NULL;
}

static iree_slim_mutex_t iree_hip_global_init_mutex;
static iree_once_flag iree_hip_global_init_mutex_once = IREE_ONCE_FLAG_INIT;
// Both successful activation and an empty selected set are immutable until
// explicit teardown. Repeated no-device queries never recreate native drivers.
static iree_atomic_int32_t iree_hip_runtime_init_result =
    IREE_ATOMIC_VAR_INIT(hipErrorNotInitialized);
// Selected before initialization and retained across frontend generations.
static hrx_device_event_sink_t iree_hip_device_event_sink;
static iree_hip_blocking_printf_provider_t iree_hip_blocking_printf_provider;

typedef struct iree_hip_per_thread_stream_state_t {
  // Context associated with the cached per-thread stream.
  iree_hal_streaming_context_t* context;
  // Cached stream used for hipStreamPerThread on the current thread.
  iree_hal_streaming_stream_t* stream;
} iree_hip_per_thread_stream_state_t;

static iree_hal_streaming_tls_key_t iree_hip_per_thread_stream_key =
    IREE_HAL_STREAMING_TLS_KEY_INVALID;

static void iree_hip_initialize_global_init_mutex(void) {
  iree_slim_mutex_initialize(&iree_hip_global_init_mutex);
}

static void iree_hip_per_thread_stream_state_destroy(void* value) {
  iree_hip_per_thread_stream_state_t* state =
      (iree_hip_per_thread_stream_state_t*)value;
  iree_hal_streaming_stream_release(state->stream);
  iree_allocator_free(iree_allocator_system(), state);
}

static void iree_hip_deinitialize_per_thread_stream_key(void) {
  iree_hip_per_thread_stream_state_t* state =
      iree_hal_streaming_tls_get(iree_hip_per_thread_stream_key);
  iree_hal_streaming_tls_key_delete(iree_hip_per_thread_stream_key);
  iree_hip_per_thread_stream_key = IREE_HAL_STREAMING_TLS_KEY_INVALID;
  if (state) {
    iree_hip_per_thread_stream_state_destroy(state);
  }
}

static hipError_t iree_hip_get_per_thread_stream_state(
    bool create_state, iree_hip_per_thread_stream_state_t** out_state) {
  IREE_ASSERT_ARGUMENT(out_state);
  if (!create_state &&
      iree_hip_per_thread_stream_key == IREE_HAL_STREAMING_TLS_KEY_INVALID) {
    *out_state = NULL;
    return hipSuccess;
  }

  iree_hip_per_thread_stream_state_t* state =
      (iree_hip_per_thread_stream_state_t*)iree_hal_streaming_tls_get(
          iree_hip_per_thread_stream_key);
  if (!state && create_state) {
    iree_status_t status = iree_allocator_malloc(
        iree_allocator_system(), sizeof(*state), (void**)&state);
    if (!iree_status_is_ok(status)) {
      const iree_status_code_t status_code = iree_status_code(status);
      iree_status_free(status);
      *out_state = NULL;
      return status_code == IREE_STATUS_RESOURCE_EXHAUSTED ? hipErrorOutOfMemory
                                                           : hipErrorUnknown;
    }
    status = iree_hal_streaming_tls_set(iree_hip_per_thread_stream_key, state);
    if (!iree_status_is_ok(status)) {
      const iree_status_code_t status_code = iree_status_code(status);
      iree_status_free(status);
      iree_allocator_free(iree_allocator_system(), state);
      *out_state = NULL;
      return status_code == IREE_STATUS_INVALID_ARGUMENT ? hipErrorInvalidValue
                                                         : hipErrorUnknown;
    }
  }
  *out_state = state;
  return hipSuccess;
}

#define _GET_ARG_COUNT_2(_1, _2, COUNT, ...) COUNT
#define _GET_ARG_COUNT_3(_1, _2, _3, COUNT, ...) COUNT

#define HIP_RETURN_STATUS_1(status)                                      \
  do {                                                                   \
    iree_status_t _status = (status);                                    \
    if (!iree_status_is_ok(_status)) {                                   \
      hipError_t _err = iree_status_to_hip_result(_status);              \
      return iree_hip_error_state_publish(_hip_error_state_token, _err); \
    }                                                                    \
  } while (0)
#define HIP_RETURN_STATUS_2(status, error)                               \
  do {                                                                   \
    iree_status_t _status = (status);                                    \
    if (!iree_status_is_ok(_status)) {                                   \
      hipError_t _err = iree_status_to_fixed_hip_result(_status, error); \
      return iree_hip_error_state_publish(_hip_error_state_token, _err); \
    }                                                                    \
  } while (0)

// Helper macro to set thread-local error and return.
// Supports two forms:
// - HIP_RETURN_STATUS(status)
// - HIP_RETURN_STATUS(status, hipError_t) - fixed error
#define HIP_RETURN_STATUS(...)                                            \
  _GET_ARG_COUNT_2(__VA_ARGS__, HIP_RETURN_STATUS_2, HIP_RETURN_STATUS_1) \
  (__VA_ARGS__)

#define HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR_2(zone, status)          \
  do {                                                                   \
    iree_status_t _status = (status);                                    \
    if (!iree_status_is_ok(_status)) {                                   \
      hipError_t _err = iree_status_to_hip_result(_status);              \
      IREE_TRACE_ZONE_END(zone);                                         \
      return iree_hip_error_state_publish(_hip_error_state_token, _err); \
    }                                                                    \
  } while (0)
#define HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR_3(zone, status, error)   \
  do {                                                                   \
    iree_status_t _status = (status);                                    \
    if (!iree_status_is_ok(_status)) {                                   \
      hipError_t _err = iree_status_to_fixed_hip_result(_status, error); \
      IREE_TRACE_ZONE_END(zone);                                         \
      return iree_hip_error_state_publish(_hip_error_state_token, _err); \
    }                                                                    \
  } while (0)

// Helper macro to end trace zone and return if it's an error.
// Supports two forms:
// - HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(zone, status)
// - HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(zone, status, hipError_t)
#define HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(...)                       \
  _GET_ARG_COUNT_3(__VA_ARGS__, HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR_3, \
                   HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR_2)              \
  (__VA_ARGS__)

//===----------------------------------------------------------------------===//
// Status conversion
//===----------------------------------------------------------------------===//

hipError_t iree_hip_status_to_result(iree_status_t status) {
  return iree_status_to_hip_result(status);
}

static hipError_t iree_status_to_fixed_hip_result(iree_status_t status,
                                                  hipError_t error) {
  if (iree_status_is_ok(status)) {
    return hipSuccess;
  }

  // Preserve the underlying status text for fixed HIP error mappings.
  iree_status_fprint(stderr, status);

  iree_status_free(status);

  return error;
}

static hipError_t iree_memset_status_to_hip_result(iree_status_t status) {
  if (iree_status_is_ok(status)) {
    return hipSuccess;
  }
  iree_status_code_t code = iree_status_code(status);
  if (code == IREE_STATUS_NOT_FOUND) {
    iree_status_free(status);
    return hipErrorInvalidValue;
  }
  return iree_status_to_hip_result(status);
}

static hipError_t iree_module_status_to_hip_result(iree_status_t status) {
  if (iree_status_is_ok(status)) {
    return hipSuccess;
  }

  const iree_status_code_t code = iree_status_code(status);
  if (code == IREE_STATUS_INVALID_ARGUMENT || code == IREE_STATUS_DATA_LOSS) {
    iree_status_free(status);
    return hipErrorInvalidImage;
  }
  if (code == IREE_STATUS_INCOMPATIBLE) {
    iree_status_free(status);
    return hipErrorNoBinaryForGpu;
  }
  return iree_status_to_hip_result(status);
}

static hipError_t iree_module_file_status_to_hip_result(iree_status_t status) {
  if (iree_status_is_ok(status)) {
    return hipSuccess;
  }

  const iree_status_code_t code = iree_status_code(status);
  switch (code) {
    case IREE_STATUS_NOT_FOUND:
      iree_status_free(status);
      return hipErrorFileNotFound;
    case IREE_STATUS_INVALID_ARGUMENT:
      iree_status_free(status);
      return hipErrorInvalidImage;
    default:
      return iree_module_status_to_hip_result(status);
  }
}
static hipError_t hrx_status_to_hip_result(hrx_status_t status) {
  if (hrx_status_is_ok(status)) {
    return hipSuccess;
  }

  hrx_status_code_t code = hrx_status_code(status);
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
    case HRX_STATUS_FAILED_PRECONDITION:
      return hipErrorNotInitialized;
    default:
      return hipErrorUnknown;
  }
}

// Caller holds |stream->mutex| while inspecting this coherent field group.
static bool iree_hip_capture_is_visible_to_thread(
    const iree_hal_streaming_stream_t* stream, uintptr_t thread_id) {
  if (stream->capture_status != IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE) {
    return false;
  }
  return stream->capture_mode == IREE_HAL_STREAMING_CAPTURE_MODE_GLOBAL ||
         stream->capture_owner_thread_id == thread_id;
}

static iree_hal_streaming_capture_status_t iree_hip_stream_capture_status(
    iree_hal_streaming_stream_t* stream) {
  iree_hal_streaming_capture_status_t capture_status =
      IREE_HAL_STREAMING_CAPTURE_STATUS_NONE;
  iree_status_ignore(
      iree_hal_streaming_capture_status(stream, &capture_status, NULL));
  return capture_status;
}

static hipError_t iree_hip_ensure_context(
    iree_hal_streaming_context_t** out_context);

// Thread-local stream capture mode controlling unsafe API behavior while any
// stream capture is visible to this thread.
static __thread hipStreamCaptureMode tls_stream_capture_mode =
    hipStreamCaptureModeGlobal;

static iree_status_t iree_hip_context_snapshot_streams(
    iree_hal_streaming_context_t* context,
    iree_hal_streaming_stream_t*** out_streams,
    iree_host_size_t* out_stream_count) {
  *out_streams = NULL;
  *out_stream_count = 0;

  iree_slim_mutex_lock(&context->stream_list_mutex);
  const iree_host_size_t stream_count = context->stream_count;
  iree_hal_streaming_stream_t** streams = NULL;
  iree_status_t status = iree_ok_status();
  if (stream_count > 0) {
    iree_host_size_t streams_size = 0;
    if (IREE_UNLIKELY(!iree_host_size_checked_mul(
            stream_count, sizeof(*streams), &streams_size))) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "stream snapshot allocation size overflow");
    } else {
      status = iree_allocator_malloc(context->host_allocator, streams_size,
                                     (void**)&streams);
    }
    if (iree_status_is_ok(status)) {
      for (iree_host_size_t i = 0; i < stream_count; ++i) {
        streams[i] = context->streams[i];
        iree_hal_streaming_stream_retain(streams[i]);
      }
    }
  }
  iree_slim_mutex_unlock(&context->stream_list_mutex);

  if (!iree_status_is_ok(status)) {
    return status;
  }
  *out_streams = streams;
  *out_stream_count = stream_count;
  return iree_ok_status();
}

static void iree_hip_context_release_stream_snapshot(
    iree_hal_streaming_context_t* context,
    iree_hal_streaming_stream_t** streams, iree_host_size_t stream_count) {
  for (iree_host_size_t i = 0; i < stream_count; ++i) {
    iree_hal_streaming_stream_release(streams[i]);
  }
  iree_allocator_free(context->host_allocator, streams);
}

static hipError_t iree_hip_context_has_visible_capture(
    iree_hal_streaming_context_t* context, bool* out_has_visible_capture) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT_ARGUMENT(out_has_visible_capture);
  *out_has_visible_capture = false;

  const uintptr_t thread_id = iree_hal_streaming_current_thread_token();
  iree_hal_streaming_stream_t** streams = NULL;
  iree_host_size_t stream_count = 0;
  iree_status_t status =
      iree_hip_context_snapshot_streams(context, &streams, &stream_count);
  if (!iree_status_is_ok(status)) {
    return iree_status_to_hip_result(status);
  }

  for (iree_host_size_t i = 0; i < stream_count; ++i) {
    iree_hal_streaming_stream_t* stream = streams[i];
    iree_slim_mutex_lock(&stream->mutex);
    if (iree_hip_capture_is_visible_to_thread(stream, thread_id)) {
      *out_has_visible_capture = true;
      iree_slim_mutex_unlock(&stream->mutex);
      break;
    }
    iree_slim_mutex_unlock(&stream->mutex);
  }
  iree_hip_context_release_stream_snapshot(context, streams, stream_count);
  return hipSuccess;
}

static hipError_t iree_hip_capture_info_query_is_implicit(
    hipStream_t stream, bool* out_is_implicit) {
  IREE_ASSERT_ARGUMENT(out_is_implicit);
  *out_is_implicit = false;
  if (stream && stream != hipStreamLegacy) {
    return hipSuccess;
  }

  iree_hal_streaming_context_t* context = iree_hal_streaming_context_current();
  if (!context) {
    return hipSuccess;
  }
  return iree_hip_context_has_visible_capture(context, out_is_implicit);
}

static bool iree_hip_status_to_capture_invalidation_failure(
    iree_status_t status) {
  if (iree_status_is_ok(status)) {
    return false;
  }
  iree_status_fprint(stderr, status);
  iree_status_free(status);
  return true;
}

static bool iree_hip_context_invalidate_visible_captures(
    iree_hal_streaming_context_t* context) {
  if (!iree_hal_streaming_context_has_capture_streams(context)) {
    return false;
  }
  const uintptr_t thread_id = iree_hal_streaming_current_thread_token();
  iree_hal_streaming_stream_t** streams = NULL;
  iree_host_size_t stream_count = 0;
  iree_status_t status =
      iree_hip_context_snapshot_streams(context, &streams, &stream_count);
  if (!iree_status_is_ok(status)) {
    return iree_hip_status_to_capture_invalidation_failure(status);
  }

  bool invalidated = false;
  for (iree_host_size_t i = 0; i < stream_count; ++i) {
    iree_hal_streaming_stream_t* stream = streams[i];
    iree_hal_streaming_graph_t* graph = NULL;
    unsigned long long capture_id = 0;
    iree_slim_mutex_lock(&stream->mutex);
    if (iree_hip_capture_is_visible_to_thread(stream, thread_id)) {
      graph = stream->capture_graph;
      capture_id = stream->capture_id;
      iree_hal_streaming_graph_retain(graph);
    }
    iree_slim_mutex_unlock(&stream->mutex);
    if (graph) {
      invalidated |=
          iree_hal_streaming_capture_graph_invalidate(graph, capture_id);
      iree_hal_streaming_graph_release(graph);
    }
  }
  iree_hip_context_release_stream_snapshot(context, streams, stream_count);
  return invalidated;
}

static bool iree_hip_context_invalidate_non_relaxed_visible_captures(
    iree_hal_streaming_context_t* context) {
  const uintptr_t thread_id = iree_hal_streaming_current_thread_token();
  iree_hal_streaming_stream_t** streams = NULL;
  iree_host_size_t stream_count = 0;
  iree_status_t status =
      iree_hip_context_snapshot_streams(context, &streams, &stream_count);
  if (!iree_status_is_ok(status)) {
    return iree_hip_status_to_capture_invalidation_failure(status);
  }

  bool invalidated = false;
  for (iree_host_size_t i = 0; i < stream_count; ++i) {
    iree_hal_streaming_stream_t* stream = streams[i];
    iree_hal_streaming_graph_t* graph = NULL;
    unsigned long long capture_id = 0;
    iree_slim_mutex_lock(&stream->mutex);
    if (stream->capture_mode != IREE_HAL_STREAMING_CAPTURE_MODE_RELAXED &&
        iree_hip_capture_is_visible_to_thread(stream, thread_id)) {
      graph = stream->capture_graph;
      capture_id = stream->capture_id;
      iree_hal_streaming_graph_retain(graph);
    }
    iree_slim_mutex_unlock(&stream->mutex);
    if (graph) {
      invalidated |=
          iree_hal_streaming_capture_graph_invalidate(graph, capture_id);
      iree_hal_streaming_graph_release(graph);
    }
  }
  iree_hip_context_release_stream_snapshot(context, streams, stream_count);
  return invalidated;
}

static hipError_t iree_hip_context_invalidate_all_active_captures(
    iree_hal_streaming_context_t* context, bool* out_invalidated) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT_ARGUMENT(out_invalidated);
  *out_invalidated = false;
  if (!iree_hal_streaming_context_has_capture_streams(context)) {
    return hipSuccess;
  }
  iree_hal_streaming_stream_t** streams = NULL;
  iree_host_size_t stream_count = 0;
  iree_status_t status =
      iree_hip_context_snapshot_streams(context, &streams, &stream_count);
  if (!iree_status_is_ok(status)) {
    return iree_status_to_hip_result(status);
  }

  for (iree_host_size_t i = 0; i < stream_count; ++i) {
    *out_invalidated |= iree_hal_streaming_capture_invalidate(streams[i]) !=
                        IREE_HAL_STREAMING_CAPTURE_STATUS_NONE;
  }
  iree_hip_context_release_stream_snapshot(context, streams, stream_count);
  return hipSuccess;
}

// Invalidates every active stream capture in the process. Synchronous memory
// operations are forbidden while any capture is active, independent of the
// current thread, capture mode, or device context.
static hipError_t iree_hip_invalidate_all_active_captures(
    bool* out_invalidated) {
  IREE_ASSERT_ARGUMENT(out_invalidated);
  *out_invalidated = false;

  iree_hal_streaming_device_registry_t* device_registry =
      iree_hal_streaming_device_registry();
  if (!device_registry) {
    return hipSuccess;
  }

  iree_hal_streaming_context_t** contexts = NULL;
  iree_host_size_t context_count = 0;
  iree_status_t status = iree_ok_status();
  iree_slim_mutex_lock(&device_registry->context_list.mutex);
  for (iree_hal_streaming_context_t* context =
           device_registry->context_list.head;
       context; context = context->context_list_entry.next) {
    ++context_count;
  }
  if (context_count > 0) {
    iree_host_size_t contexts_size = 0;
    if (IREE_UNLIKELY(!iree_host_size_checked_mul(
            context_count, sizeof(*contexts), &contexts_size))) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "context snapshot size overflow");
    } else {
      status = iree_allocator_malloc(device_registry->host_allocator,
                                     contexts_size, (void**)&contexts);
    }
  }
  if (iree_status_is_ok(status)) {
    iree_host_size_t index = 0;
    for (iree_hal_streaming_context_t* context =
             device_registry->context_list.head;
         context; context = context->context_list_entry.next) {
      contexts[index++] = context;
      iree_hal_streaming_context_retain(context);
    }
  }
  iree_slim_mutex_unlock(&device_registry->context_list.mutex);
  if (!iree_status_is_ok(status)) {
    return iree_status_to_hip_result(status);
  }

  hipError_t result = hipSuccess;
  for (iree_host_size_t i = 0; i < context_count; ++i) {
    bool context_invalidated = false;
    hipError_t context_result = iree_hip_context_invalidate_all_active_captures(
        contexts[i], &context_invalidated);
    if (result == hipSuccess && context_result != hipSuccess) {
      result = context_result;
    }
    *out_invalidated |= context_invalidated;
  }
  for (iree_host_size_t i = 0; i < context_count; ++i) {
    iree_hal_streaming_context_release(contexts[i]);
  }
  iree_allocator_free(device_registry->host_allocator, contexts);
  return result;
}

static hipError_t iree_hip_synchronous_copy_capture_preflight(void) {
  bool invalidated = false;
  hipError_t result = iree_hip_invalidate_all_active_captures(&invalidated);
  if (result != hipSuccess) {
    return result;
  }
  return invalidated ? hipErrorStreamCaptureImplicit : hipSuccess;
}

static bool iree_hip_context_invalidate_stream_blocking_capture(
    iree_hal_streaming_context_t* context,
    iree_hal_streaming_stream_t* target_stream) {
  if (!iree_hal_streaming_context_has_capture_streams(context)) {
    return false;
  }
  const uintptr_t thread_id = iree_hal_streaming_current_thread_token();
  iree_hal_streaming_stream_t** streams = NULL;
  iree_host_size_t stream_count = 0;
  iree_status_t status =
      iree_hip_context_snapshot_streams(context, &streams, &stream_count);
  if (!iree_status_is_ok(status)) {
    return iree_hip_status_to_capture_invalidation_failure(status);
  }

  bool invalidated = false;
  for (iree_host_size_t i = 0; i < stream_count; ++i) {
    iree_hal_streaming_stream_t* stream = streams[i];
    iree_hal_streaming_graph_t* graph = NULL;
    unsigned long long capture_id = 0;
    iree_slim_mutex_lock(&stream->mutex);
    if (stream->capture_status == IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE &&
        (stream == target_stream ||
         (stream->capture_mode == IREE_HAL_STREAMING_CAPTURE_MODE_GLOBAL &&
          iree_hip_capture_is_visible_to_thread(stream, thread_id)) ||
         (stream->capture_mode ==
              IREE_HAL_STREAMING_CAPTURE_MODE_THREAD_LOCAL &&
          stream->capture_owner_thread_id == thread_id))) {
      graph = stream->capture_graph;
      capture_id = stream->capture_id;
      iree_hal_streaming_graph_retain(graph);
    }
    iree_slim_mutex_unlock(&stream->mutex);
    if (graph) {
      invalidated |=
          iree_hal_streaming_capture_graph_invalidate(graph, capture_id);
      iree_hal_streaming_graph_release(graph);
    }
  }
  iree_hip_context_release_stream_snapshot(context, streams, stream_count);
  return invalidated;
}

static bool iree_hip_context_invalidate_capture_graph(
    iree_hal_streaming_graph_t* graph, unsigned long long capture_id) {
  return graph && capture_id != 0 &&
         iree_hal_streaming_capture_graph_invalidate(graph, capture_id);
}

static bool iree_hip_graph_node_is_active(
    const iree_hal_streaming_graph_node_t* node);
static hipError_t iree_hip_graph_exec_rebuild(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_exec_edit_t* edit);

//===----------------------------------------------------------------------===//
// Implicit initialization helpers
//===----------------------------------------------------------------------===//

typedef struct iree_hip_thread_device_selection_t {
  // Runtime generation in which the remaining fields were selected.
  uint32_t generation;
  // Device to use when the thread next needs an implicit primary context.
  int preferred_device;
  // True after hipSetDevice has explicitly selected a device this generation.
  bool explicitly_selected;
} iree_hip_thread_device_selection_t;

static IREE_THREAD_LOCAL iree_hip_thread_device_selection_t
    iree_hip_thread_device_selection = {UINT32_MAX, 0, false};

static void iree_hip_clear_per_thread_stream(
    iree_hal_streaming_context_t* context);

// Synchronizes selection state before reading a TLS context. A context retained
// by a thread may survive teardown initiated by another thread, but it belongs
// to the old device registry and must not be reused by the next runtime.
static void iree_hip_sync_thread_device_selection(uint32_t generation) {
  if (iree_hip_thread_device_selection.generation == generation) {
    return;
  }
  iree_hip_clear_per_thread_stream(/*context=*/NULL);
  iree_hal_streaming_context_clear_current();
  iree_hip_thread_device_selection.generation = generation;
  iree_hip_thread_device_selection.preferred_device = 0;
  iree_hip_thread_device_selection.explicitly_selected = false;
}

// Ensures HIP runtime is initialized (calls hipInit if needed).
static hipError_t iree_hip_ensure_initialized(void) {
  uint32_t runtime_generation = 0;
  const hipError_t fatal_result =
      iree_hip_error_state_snapshot(&runtime_generation);
  iree_hip_sync_thread_device_selection(runtime_generation);
  if (IREE_UNLIKELY(fatal_result != hipSuccess)) {
    return fatal_result;
  }
  hipError_t initialized_result = (hipError_t)iree_atomic_load(
      &iree_hip_runtime_init_result, iree_memory_order_acquire);
  if (IREE_LIKELY(initialized_result != hipErrorNotInitialized)) {
    return initialized_result;
  }
  iree_call_once(&iree_hip_global_init_mutex_once,
                 iree_hip_initialize_global_init_mutex);
  iree_slim_mutex_lock(&iree_hip_global_init_mutex);
  initialized_result = (hipError_t)iree_atomic_load(
      &iree_hip_runtime_init_result, iree_memory_order_relaxed);
  if (initialized_result != hipErrorNotInitialized) {
    iree_slim_mutex_unlock(&iree_hip_global_init_mutex);
    return initialized_result;
  }
  iree_hip_device_selection_t selection =
      iree_hip_device_selection_from_environment();
  if (iree_hip_device_selection_selects_none(&selection)) {
    iree_atomic_store(&iree_hip_runtime_init_result, hipErrorNoDevice,
                      iree_memory_order_release);
    iree_slim_mutex_unlock(&iree_hip_global_init_mutex);
    return hipErrorNoDevice;
  }
  if (!iree_hal_streaming_device_registry()) {
    iree_hip_blocking_printf_provider_initialize(
        hrx_device_event_sink_to_hal(&iree_hip_device_event_sink),
        iree_allocator_system(), &iree_hip_blocking_printf_provider);
  }

  const iree_hal_streaming_init_options_t options = {
      .runtime =
          {
              .event_sink = iree_hip_device_event_sink,
          },
      .devices =
          {
              .device_extensions =
                  iree_hip_blocking_printf_provider_device_extension(
                      &iree_hip_blocking_printf_provider),
              .device_selector =
                  {
                      .self = &selection,
                      .select = iree_hip_device_selection_apply,
                  },
          },
  };
  // Native driver connections survive execution teardown. Keep the embedded
  // owner and its code available even when callers close their loader handles.
  iree_status_t status = iree_hip_self_dl_handle()
                             ? iree_ok_status()
                             : iree_make_status(IREE_STATUS_UNAVAILABLE,
                                                "retaining HIP runtime module");
  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_tls_key_create(
        iree_hip_per_thread_stream_state_destroy,
        &iree_hip_per_thread_stream_key);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_init_global(&options, iree_allocator_system());
  }
  if (!iree_status_is_ok(status)) {
    iree_hip_deinitialize_per_thread_stream_key();
    const iree_status_code_t status_code = iree_status_code(status);
    const hipError_t result = iree_status_to_fixed_hip_result(
        iree_status_annotate(status, IREE_SV("initializing HIP runtime")),
        status_code == IREE_STATUS_NOT_FOUND ? hipErrorNoDevice
                                             : hipErrorNotInitialized);
    if (status_code == IREE_STATUS_NOT_FOUND) {
      iree_atomic_store(&iree_hip_runtime_init_result, hipErrorNoDevice,
                        iree_memory_order_release);
    }
    iree_slim_mutex_unlock(&iree_hip_global_init_mutex);
    return result;
  }
  iree_atomic_store(&iree_hip_runtime_init_result, hipSuccess,
                    iree_memory_order_release);
  iree_slim_mutex_unlock(&iree_hip_global_init_mutex);
  return hipSuccess;
}

// Ensures context exists for current thread and returns it.
// This implements HIP's implicit initialization behavior:
// - Automatically calls hipInit() if needed
// - Creates primary context for device 0 if no context exists
// - Sets the context as current for the thread
static hipError_t iree_hip_ensure_context(
    iree_hal_streaming_context_t** out_context) {
  // First ensure initialized.
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    if (out_context) {
      *out_context = NULL;
    }
    return init_result;
  }

  // Check if current thread has context.
  iree_hal_streaming_context_t* context = iree_hal_streaming_context_current();
  if (!context) {
    // No context is installed. Lazily activate the preferred device, which is
    // device 0 until hipSetValidDevices selects another initial device.
    iree_hal_streaming_device_t* device = iree_hal_streaming_device_entry(
        iree_hip_thread_device_selection.preferred_device);
    if (!device) {
      if (out_context) {
        *out_context = NULL;
      }
      return hipErrorNoDevice;
    }

    // Get or create primary context.
    iree_status_t status =
        iree_hal_streaming_device_get_or_create_primary_context(device,
                                                                &context);
    if (!iree_status_is_ok(status)) {
      iree_status_ignore(status);
      if (out_context) {
        *out_context = NULL;
      }
      return hipErrorOutOfMemory;
    }

    // Set as current context for thread.
    status = iree_hal_streaming_context_set_current(context);
    if (!iree_status_is_ok(status)) {
      return iree_status_to_hip_result(status);
    }
  }

  if (out_context) {
    *out_context = context;
  }
  return hipSuccess;
}

static void iree_hip_clear_per_thread_stream(
    iree_hal_streaming_context_t* context) {
  iree_hip_per_thread_stream_state_t* state = NULL;
  if (iree_hip_get_per_thread_stream_state(/*create_state=*/false, &state) !=
          hipSuccess ||
      !state || !state->stream) {
    return;
  }
  if (!context || state->context == context) {
    iree_hal_streaming_stream_release(state->stream);
    state->stream = NULL;
    state->context = NULL;
  }
}

static hipError_t iree_hip_resolve_per_thread_stream(
    iree_hal_streaming_context_t* context,
    iree_hal_streaming_stream_t** out_stream) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT_ARGUMENT(out_stream);
  iree_hip_per_thread_stream_state_t* state = NULL;
  hipError_t result =
      iree_hip_get_per_thread_stream_state(/*create_state=*/true, &state);
  if (result != hipSuccess) {
    *out_stream = NULL;
    return result;
  }
  if (state->stream && state->context == context) {
    *out_stream = state->stream;
    return hipSuccess;
  }

  iree_hip_clear_per_thread_stream(NULL);

  iree_hal_streaming_stream_t* stream = NULL;
  iree_status_t status = iree_hal_streaming_stream_create(
      context, /*queue_params=*/NULL, IREE_HAL_STREAMING_STREAM_FLAG_NONE,
      context->default_stream->priority, context->host_allocator, &stream);
  if (!iree_status_is_ok(status)) {
    iree_status_free(status);
    *out_stream = NULL;
    return hipErrorOutOfMemory;
  }

  state->context = context;
  state->stream = stream;
  *out_stream = stream;
  return hipSuccess;
}

typedef struct iree_hip_resolved_stream_t {
  // Explicit HIP stream handle retained for the API operation, or NULL for an
  // implicit default or per-thread stream.
  hipStream_t handle;
  // Context retained for the duration of the API operation.
  iree_hal_streaming_context_t* context;
  // Stream retained for the duration of the API operation.
  iree_hal_streaming_stream_t* stream;
} iree_hip_resolved_stream_t;

static void iree_hip_resolved_stream_release(
    iree_hip_resolved_stream_t* resolved_stream) {
  if (!resolved_stream) {
    return;
  }
  // Release the wrapper's owning common-stream reference before the retained
  // operation references. If destruction concurrently removed the stream from
  // its context list, this lets the common stream clear its borrowed context
  // pointer while |context| is still guaranteed live.
  iree_hip_stream_release(resolved_stream->handle);
  iree_hal_streaming_stream_release(resolved_stream->stream);
  iree_hal_streaming_context_release(resolved_stream->context);
  memset(resolved_stream, 0, sizeof(*resolved_stream));
}

static hipError_t iree_hip_resolve_registered_stream(
    hipStream_t stream, iree_hip_resolved_stream_t* out_resolved_stream) {
  IREE_ASSERT_ARGUMENT(out_resolved_stream);
  memset(out_resolved_stream, 0, sizeof(*out_resolved_stream));

  if (stream && stream != hipStreamLegacy && stream != hipStreamPerThread) {
    if (!iree_hip_stream_lookup_retain(stream, &out_resolved_stream->handle)) {
      return hipErrorInvalidResourceHandle;
    }
    if (!iree_hip_stream_retain_attached(out_resolved_stream->handle,
                                         &out_resolved_stream->stream,
                                         &out_resolved_stream->context)) {
      iree_hip_resolved_stream_release(out_resolved_stream);
      return hipErrorContextIsDestroyed;
    }
    return hipSuccess;
  }

  iree_hal_streaming_context_t* context = NULL;
  hipError_t result = iree_hip_ensure_context(&context);
  if (result != hipSuccess) {
    return result;
  }

  if (stream == hipStreamPerThread) {
    result = iree_hip_resolve_per_thread_stream(context,
                                                &out_resolved_stream->stream);
  } else if (!stream || stream == hipStreamLegacy) {
    out_resolved_stream->stream = context->default_stream;
  } else {
    return hipErrorInvalidResourceHandle;
  }
  if (result != hipSuccess) {
    return result;
  }
  iree_hal_streaming_stream_retain(out_resolved_stream->stream);
  if (!iree_hal_streaming_stream_retain_context(
          out_resolved_stream->stream, &out_resolved_stream->context)) {
    iree_hip_resolved_stream_release(out_resolved_stream);
    return hipErrorContextIsDestroyed;
  }
  return hipSuccess;
}

static iree_once_flag iree_hip_event_registry_once = IREE_ONCE_FLAG_INIT;
static iree_hip_handle_registry_t iree_hip_event_registry;

static void iree_hip_event_registry_initialize(void) {
  iree_hip_handle_registry_initialize(&iree_hip_event_registry);
}

static void iree_hip_event_handle_retain(uintptr_t handle) {
  iree_hal_streaming_event_retain((iree_hal_streaming_event_t*)handle);
}

static iree_status_t iree_hip_event_register(
    iree_hal_streaming_event_t* event) {
  iree_call_once(&iree_hip_event_registry_once,
                 iree_hip_event_registry_initialize);
  return iree_hip_handle_registry_insert(&iree_hip_event_registry,
                                         (uintptr_t)event);
}

static hipError_t iree_hip_event_lookup_retain(
    hipEvent_t event, iree_hal_streaming_event_t** out_event) {
  IREE_ASSERT_ARGUMENT(out_event);
  *out_event = NULL;
  if (!event) {
    return hipErrorInvalidResourceHandle;
  }

  iree_call_once(&iree_hip_event_registry_once,
                 iree_hip_event_registry_initialize);
  if (!iree_hip_handle_registry_lookup_retain(&iree_hip_event_registry,
                                              (uintptr_t)event,
                                              iree_hip_event_handle_retain)) {
    return hipErrorInvalidResourceHandle;
  }
  *out_event = (iree_hal_streaming_event_t*)event;
  return hipSuccess;
}

static bool iree_hip_event_unregister(hipEvent_t event) {
  if (!event) {
    return false;
  }
  iree_call_once(&iree_hip_event_registry_once,
                 iree_hip_event_registry_initialize);
  return iree_hip_handle_registry_remove(&iree_hip_event_registry,
                                         (uintptr_t)event);
}

static hipError_t iree_hip_order_legacy_stream_dependencies(
    iree_hal_streaming_context_t* context,
    iree_hal_streaming_stream_t* stream) {
  if (!context || !stream || !context->default_stream ||
      iree_hip_stream_capture_status(stream) !=
          IREE_HAL_STREAMING_CAPTURE_STATUS_NONE) {
    return hipSuccess;
  }

  iree_status_t status = iree_ok_status();
  if (stream == context->default_stream) {
    status = iree_hal_streaming_context_wait_blocking_streams(context, stream);
  } else if (!iree_any_bit_set(stream->flags,
                               IREE_HAL_STREAMING_STREAM_FLAG_NON_BLOCKING) &&
             iree_hip_stream_capture_status(context->default_stream) ==
                 IREE_HAL_STREAMING_CAPTURE_STATUS_NONE) {
    status =
        iree_hal_streaming_stream_wait_stream(stream, context->default_stream);
  }
  return iree_status_to_hip_result(status);
}

//===----------------------------------------------------------------------===//
// Initialization
//===----------------------------------------------------------------------===//

// Initializes the HIP runtime system.
//
// Parameters:
//  - flags: [IN] Initialization flags (must be 0).
//
// Returns:
//  - hipSuccess: HIP initialized successfully or already initialized.
//  - hipErrorInvalidValue: flags is not 0.
//  - hipErrorNoDevice: No HIP-capable devices found.
//  - hipErrorInsufficientDriver: Incompatible driver version.
//  - hipErrorUnknown: Internal initialization error.
//
// Synchronization: This operation is synchronous.
//
// Initialization behavior:
// - Must be called before using any other HIP functions.
// - Can be called multiple times (subsequent calls are no-ops).
// - Automatically called by most HIP functions if not already initialized.
// - Enumerates and initializes all available HIP devices.
// - Sets up the primary context for each device.
//
// Multi-GPU: Initializes all available devices in the system.
//
// HIP requires flags to be zero.
//
// See also: hipGetDeviceCount, hipSetDevice, hipDeviceReset.
HIPAPI hipError_t hipInit(unsigned int flags) {
  HIP_API_BEGIN();
  HIP_DEBUG_LOG("[HIP_API] hipInit(%u)\n", flags);
  IREE_TRACE_ZONE_BEGIN(z0);
  // HIP doesn't define init flags, but check for non-zero value.
  if (flags != 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t result = iree_hip_ensure_initialized();
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipHRXSetDeviceEventSink(hrx_device_event_sink_t sink) {
  HIP_API_BEGIN();
  iree_call_once(&iree_hip_global_init_mutex_once,
                 iree_hip_initialize_global_init_mutex);
  iree_slim_mutex_lock(&iree_hip_global_init_mutex);
  hipError_t result = hipSuccess;
  if (iree_hal_streaming_device_registry()) {
    result = hipErrorSetOnActiveProcess;
  } else if (!sink.fn) {
    result = hipErrorInvalidValue;
  } else {
    iree_hip_device_event_sink = sink;
  }
  iree_slim_mutex_unlock(&iree_hip_global_init_mutex);
  HIP_RETURN_ERROR(result);
}

// Deinitializes the embedded HRX runtime.
// This is an HRX extension, not a standard HIP API function.
HIPAPI hipError_t hipHALDeinit(void) {
  HIP_API_CAPTURE_ERROR_STATE();
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_call_once(&iree_hip_global_init_mutex_once,
                 iree_hip_initialize_global_init_mutex);
  iree_slim_mutex_lock(&iree_hip_global_init_mutex);
  const hipError_t result = iree_hip_execution_context_reset_all();
  iree_hip_deinitialize_per_thread_stream_key();
  iree_hip_mem_pool_trim();
  iree_hal_streaming_cleanup_global();
  iree_hip_host_registration_trim();
  iree_hip_stream_trim();
  iree_hip_function_handle_trim();
  iree_hip_execution_resource_descriptor_trim();
  iree_call_once(&iree_hip_event_registry_once,
                 iree_hip_event_registry_initialize);
  iree_hip_handle_registry_trim(&iree_hip_event_registry);
  iree_atomic_store(&iree_hip_runtime_init_result, hipErrorNotInitialized,
                    iree_memory_order_release);
  iree_hip_error_state_reset();
  iree_slim_mutex_unlock(&iree_hip_global_init_mutex);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Gets the HIP driver version.
//
// Parameters:
//  - driverVersion: [OUT] Pointer to receive driver version number.
//
// Returns:
//  - hipSuccess: Version retrieved successfully.
//  - hipErrorInvalidValue: driverVersion is NULL.
//
// Version format: Major*1000000 + Minor*1000 + Patch.
//
// See also: hipRuntimeGetVersion.
HIPAPI hipError_t hipDriverGetVersion(int* driverVersion) {
  HIP_API_BEGIN();
  if (!driverVersion) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  // Report HIP 7.0 to match ROCm 7.x installations.
  // Format: Major*10000000 + Minor*100000 + Patch
  *driverVersion = 70051831;
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets the HIP runtime version.
//
// Parameters:
//  - runtimeVersion: [OUT] Pointer to receive runtime version number.
//
// Returns:
//  - hipSuccess: Version retrieved successfully.
//  - hipErrorInvalidValue: runtimeVersion is NULL.
//
// Version format: Major*10000000 + Minor*100000 + Patch.
//
// See also: hipDriverGetVersion.
HIPAPI hipError_t hipRuntimeGetVersion(int* runtimeVersion) {
  HIP_API_BEGIN();
  if (!runtimeVersion) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  // Report HIP 7.0 to match ROCm 7.x installations.
  *runtimeVersion = 70051831;
  HIP_RETURN_ERROR(hipSuccess);
}

//===----------------------------------------------------------------------===//
// Device management
//===----------------------------------------------------------------------===//

// Gets the current device ID.
//
// Parameters:
//  - device: [OUT] Pointer to receive the current device ID.
//
// Returns:
//  - hipSuccess: Device ID retrieved successfully.
//  - hipErrorInvalidValue: device pointer is NULL.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous.
//
// Device behavior:
// - Returns the device ID set by hipSetDevice().
// - Default device is 0 if hipSetDevice() has not been called.
// - Device ID is per-thread (each thread has its own current device).
//
// Multi-GPU: Returns the device associated with the current thread.
//
// See also: hipSetDevice, hipGetDeviceCount, hipDeviceGet.
HIPAPI hipError_t hipGetDevice(int* device) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!device) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure initialization and get context.
  // If no context exists, this will create one for device 0.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  *device = (int)context->device_ordinal;
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

static hipError_t iree_hip_set_current_device(int device,
                                              bool explicit_selection) {
  IREE_TRACE_ZONE_BEGIN(z0);

  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    return init_result;
  }
  iree_hal_streaming_device_t* device_obj =
      iree_hal_streaming_device_entry(device);
  if (!device_obj) {
    IREE_TRACE_ZONE_END(z0);
    return hipErrorInvalidDevice;
  }

  iree_hal_streaming_context_t* primary_context = NULL;
  iree_status_t status =
      iree_hal_streaming_device_get_or_create_primary_context(device_obj,
                                                              &primary_context);
  if (!iree_status_is_ok(status)) {
    hipError_t result =
        iree_status_to_fixed_hip_result(status, hipErrorOutOfMemory);
    IREE_TRACE_ZONE_END(z0);
    return result;
  }

  status = iree_hal_streaming_context_set_current(primary_context);
  if (!iree_status_is_ok(status)) {
    IREE_TRACE_ZONE_END(z0);
    return iree_status_to_hip_result(status);
  }
  iree_hip_thread_device_selection.preferred_device = device;
  if (explicit_selection) {
    iree_hip_thread_device_selection.explicitly_selected = true;
  }

  IREE_TRACE_ZONE_END(z0);
  return hipSuccess;
}

// Sets the current device for the calling thread.
//
// Parameters:
//  - device: [IN] Device ID to make current (0-based index).
//
// Returns:
//  - hipSuccess: Device set successfully.
//  - hipErrorInvalidDevice: device ID is invalid.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//  - hipErrorNoDevice: No HIP-capable devices available.
//
// Synchronization: This operation is synchronous.
//
// Device behavior:
// - Sets the current device for this thread.
// - Subsequent HIP calls will target this device.
// - Creates a primary context if not already created.
// - Does not affect other threads.
//
// Multi-GPU:
// - Each thread maintains its own current device.
// - Memory allocations and kernel launches target the current device.
// - Use before any device-specific operations.
//
// Warning: Changing devices does not migrate existing allocations.
//
// See also: hipGetDevice, hipGetDeviceCount, hipDeviceReset.
HIPAPI hipError_t hipSetDevice(int device) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(
      iree_hip_set_current_device(device, /*explicit_selection=*/true));
}

HIPAPI hipError_t hipSetValidDevices(int* device_arr, int len) {
  HIP_API_BEGIN();
  int device_count = 0;
  hipError_t result = hipGetDeviceCount(&device_count);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  if (len < 0 || len > device_count || (len > 0 && !device_arr)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (len == 0) {
    HIP_RETURN_ERROR(hipSuccess);
  }

  for (int i = 0; i < len; ++i) {
    if (device_arr[i] < 0 || device_arr[i] >= device_count) {
      HIP_RETURN_ERROR(hipErrorInvalidDevice);
    }
  }

  // The list chooses the device to activate on the next context-requiring call.
  // It must not create a primary context merely to record that preference. An
  // explicit hipSetDevice call takes precedence for the runtime generation.
  if (iree_hip_thread_device_selection.explicitly_selected) {
    HIP_RETURN_ERROR(hipSuccess);
  }
  iree_hal_streaming_context_t* current_context =
      iree_hal_streaming_context_current();
  if (current_context &&
      current_context->device_ordinal != (iree_host_size_t)device_arr[0]) {
    iree_hip_clear_per_thread_stream(current_context);
    iree_hal_streaming_context_clear_current();
  }
  iree_hip_thread_device_selection.preferred_device = device_arr[0];
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets the number of HIP-capable devices.
//
// Parameters:
//  - count: [OUT] Pointer to receive the device count.
//
// Returns:
//  - hipSuccess: Device count retrieved successfully.
//  - hipErrorInvalidValue: count pointer is NULL.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous.
//
// Device behavior:
// - Returns the total number of HIP-capable devices.
// - Returns 0 if no devices are available.
// - Count includes all devices regardless of compute capability.
// - Count remains constant for the lifetime of the process.
//
// Multi-GPU: Returns total count of all devices in the system.
//
// Usage pattern:
// ```c
// int deviceCount;
// hipGetDeviceCount(&deviceCount);
// for (int i = 0; i < deviceCount; i++) {
//   hipSetDevice(i);
//   // Work with device i
// }
// ```
//
// See also: hipSetDevice, hipGetDevice, hipGetDeviceProperties.
HIPAPI hipError_t hipGetDeviceCount(int* count) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!count) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure HIP is initialized.
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    *count = 0;
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_device_registry_t* device_registry =
      iree_hal_streaming_device_registry();
  if (!device_registry) {
    *count = 0;
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }
  *count = (int)device_registry->device_count;
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets a device handle by ordinal.
//
// Parameters:
//  - device: [OUT] Pointer to receive the device handle.
//  - ordinal: [IN] Device ordinal (0-based index).
//
// Returns:
//  - hipSuccess: Device handle retrieved successfully.
//  - hipErrorInvalidValue: device pointer is NULL.
//  - hipErrorInvalidDevice: ordinal is out of range.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous.
//
// Device behavior:
// - Returns a handle to the specified device.
// - Device handle can be used with driver API functions.
// - Handle remains valid for the lifetime of the process.
//
// Multi-GPU: Each device has a unique ordinal from 0 to count-1.
//
// Note: This is primarily for HIP driver API compatibility.
//
// See also: hipGetDeviceCount, hipDeviceGetName, hipCtxCreate.
HIPAPI hipError_t hipDeviceGet(hipDevice_t* device, int ordinal) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!device) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure HIP is initialized.
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  // Get the device count to validate ordinal.
  int device_count = 0;
  iree_hal_streaming_device_registry_t* device_registry =
      iree_hal_streaming_device_registry();
  if (device_registry) {
    device_count = (int)device_registry->device_count;
  }

  if (ordinal < 0 || ordinal >= device_count) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  // hipDevice_t is just an int, so return the ordinal.
  *device = ordinal;
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets properties of a compute device.
//
// Parameters:
//  - prop: [OUT] Pointer to receive device properties.
//  - device: [IN] Device ordinal to query.
//
// Returns:
//  - hipSuccess: Properties retrieved successfully.
//  - hipErrorInvalidValue: prop is NULL.
//  - hipErrorInvalidDevice: Invalid device ordinal.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous.
//
// Device properties include:
// - name: Device name string.
// - totalGlobalMem: Total global memory in bytes.
// - sharedMemPerBlock: Shared memory per block in bytes.
// - regsPerBlock: Registers per block.
// - warpSize: Warp size in threads.
// - maxThreadsPerBlock: Maximum threads per block.
// - maxThreadsDim: Maximum dimensions of a block.
// - maxGridSize: Maximum dimensions of a grid.
// - clockRate: Clock frequency in kHz.
// - memoryClockRate: Memory clock frequency in kHz.
// - memoryBusWidth: Memory bus width in bits.
// - multiProcessorCount: Number of multiprocessors.
// - computeMode: Compute mode settings.
// - And many more architecture-specific properties.
//
// Multi-GPU: Each device has unique properties.
//
// Usage pattern:
// ```c
// hipDeviceProp_t prop;
// hipGetDeviceProperties(&prop, 0);
// printf("Device: %s\n", prop.name);
// printf("Memory: %zu MB\n", prop.totalGlobalMem / (1024*1024));
// ```
//
// See also: hipGetDeviceCount, hipGetDevice, hipDeviceGetAttribute.
HIPAPI hipError_t hipGetDeviceProperties(hipDeviceProp_t* prop, int device) {
  HIP_API_BEGIN();
  HIP_DEBUG_LOG("[HIP_API] hipGetDeviceProperties(device=%d)\n", device);
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!prop) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure HIP is initialized.
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_device_t* device_obj =
      iree_hal_streaming_device_entry(device);
  if (!device_obj) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  iree_hal_queue_t* primary_queue = NULL;
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_device_select_primary_queue(device_obj,
                                                     &primary_queue),
      hipErrorNotSupported);
  int least_stream_priority = 0;
  int greatest_stream_priority = 0;
  iree_hip_queue_family_priority_range(iree_hal_queue_family(primary_queue),
                                       &least_stream_priority,
                                       &greatest_stream_priority);

  // Get total memory information using libhrx.
  uint64_t total_memory = 0;
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      HRX_CALL(hrx_device_get_property(device_obj->hrx_device,
                                       HRX_DEVICE_PROPERTY_TOTAL_MEMORY,
                                       &total_memory, sizeof(total_memory))),
      hipErrorInvalidDevice);

  // Fill device properties from device entry.
  memset(prop, 0, sizeof(hipDeviceProp_t));

  // Get device name using internal API for safe copying.
  iree_status_t name_status = iree_hal_streaming_device_name(
      (iree_hal_streaming_device_ordinal_t)device, prop->name,
      sizeof(prop->name));
  if (!iree_status_is_ok(name_status)) {
    iree_status_ignore(name_status);
    // Fall back to empty name if device name query fails.
    prop->name[0] = '\0';
  }
  iree_hip_sanitize_device_name(prop->name);

  memcpy(prop->gcnArchName, device_obj->gcn_arch_name,
         sizeof(device_obj->gcn_arch_name));

  const bool is_gfx1100 = strncmp(prop->gcnArchName, "gfx1100", 7) == 0;
  const bool is_gfx942 = strncmp(prop->gcnArchName, "gfx942", 6) == 0;
  const iree_hal_physical_device_identity_t* physical_identity =
      iree_hip_physical_device_identity(device_obj);
  prop->totalGlobalMem = (size_t)total_memory;
  prop->sharedMemPerBlock = device_obj->max_shared_memory_per_block;
  prop->regsPerBlock = device_obj->max_registers_per_block;
  prop->warpSize = device_obj->warp_size;
  prop->memPitch = INT_MAX;
  prop->maxThreadsPerBlock = device_obj->max_threads_per_block;
  prop->maxThreadsDim[0] = device_obj->max_block_dim[0];
  prop->maxThreadsDim[1] = device_obj->max_block_dim[1];
  prop->maxThreadsDim[2] = device_obj->max_block_dim[2];
  prop->maxGridSize[0] = device_obj->max_grid_dim[0];
  prop->maxGridSize[1] = device_obj->max_grid_dim[1];
  prop->maxGridSize[2] = device_obj->max_grid_dim[2];
  prop->clockRate =
      is_gfx942 ? 2100000 : (is_gfx1100 ? 1760000 : 1000000);  // kHz
  prop->totalConstMem = 65536;                                 // 64KB default
  prop->major = device_obj->compute_capability_major;
  prop->minor = device_obj->compute_capability_minor;
  prop->textureAlignment = 0;
  prop->texturePitchAlignment = 0;
  prop->deviceOverlap = 1;
  prop->multiProcessorCount = device_obj->multiprocessor_count;
  prop->kernelExecTimeoutEnabled = 0;
  prop->integrated = 0;
  prop->canMapHostMemory = 1;
  prop->computeMode = 0;  // Default compute mode
  prop->maxTexture1D = IREE_HIP_ARRAY_MAX_1D;
  prop->maxTexture1DMipmap = IREE_HIP_ARRAY_MAX_1D;
  prop->maxTexture1DLinear = IREE_HIP_ARRAY_MAX_1D;
  prop->maxTexture2D[0] = IREE_HIP_ARRAY_MAX_2D_WIDTH;
  prop->maxTexture2D[1] = IREE_HIP_ARRAY_MAX_2D_HEIGHT;
  prop->maxTexture2DMipmap[0] = IREE_HIP_ARRAY_MAX_2D_WIDTH;
  prop->maxTexture2DMipmap[1] = IREE_HIP_ARRAY_MAX_2D_HEIGHT;
  prop->maxTexture2DLinear[0] = IREE_HIP_ARRAY_MAX_2D_WIDTH;
  prop->maxTexture2DLinear[1] = IREE_HIP_ARRAY_MAX_2D_HEIGHT;
  prop->maxTexture2DLinear[2] = INT_MAX;
  prop->maxTexture2DGather[0] = IREE_HIP_ARRAY_MAX_2D_WIDTH;
  prop->maxTexture2DGather[1] = IREE_HIP_ARRAY_MAX_2D_HEIGHT;
  prop->maxTexture3D[0] = IREE_HIP_ARRAY_MAX_3D_WIDTH;
  prop->maxTexture3D[1] = IREE_HIP_ARRAY_MAX_3D_HEIGHT;
  prop->maxTexture3D[2] = IREE_HIP_ARRAY_MAX_3D_DEPTH;
  prop->maxTexture3DAlt[0] = IREE_HIP_ARRAY_MAX_3D_WIDTH;
  prop->maxTexture3DAlt[1] = IREE_HIP_ARRAY_MAX_3D_HEIGHT;
  prop->maxTexture3DAlt[2] = IREE_HIP_ARRAY_MAX_3D_DEPTH;
  prop->maxTextureCubemap = IREE_HIP_ARRAY_MAX_2D_WIDTH;
  prop->maxTexture1DLayered[0] = 0;
  prop->maxTexture1DLayered[1] = 0;
  prop->maxTexture2DLayered[0] = 0;
  prop->maxTexture2DLayered[1] = 0;
  prop->maxTexture2DLayered[2] = 0;
  prop->maxTextureCubemapLayered[0] = 0;
  prop->maxTextureCubemapLayered[1] = 0;
  prop->maxSurface1D = IREE_HIP_ARRAY_MAX_1D;
  prop->maxSurface2D[0] = IREE_HIP_ARRAY_MAX_2D_WIDTH;
  prop->maxSurface2D[1] = IREE_HIP_ARRAY_MAX_2D_HEIGHT;
  prop->maxSurface3D[0] = IREE_HIP_ARRAY_MAX_3D_WIDTH;
  prop->maxSurface3D[1] = IREE_HIP_ARRAY_MAX_3D_HEIGHT;
  prop->maxSurface3D[2] = IREE_HIP_ARRAY_MAX_3D_DEPTH;
  prop->maxSurface1DLayered[0] = 0;
  prop->maxSurface1DLayered[1] = 0;
  prop->maxSurface2DLayered[0] = 0;
  prop->maxSurface2DLayered[1] = 0;
  prop->maxSurface2DLayered[2] = 0;
  prop->maxSurfaceCubemap = 0;
  prop->maxSurfaceCubemapLayered[0] = 0;
  prop->maxSurfaceCubemapLayered[1] = 0;
  prop->surfaceAlignment = 0;
  prop->concurrentKernels = 1;
  prop->ECCEnabled = 0;
  if (physical_identity &&
      iree_all_bits_set(physical_identity->flags,
                        IREE_HAL_PHYSICAL_DEVICE_IDENTITY_FLAG_PCI_ADDRESS)) {
    prop->pciBusID = physical_identity->pci.bus;
    prop->pciDeviceID = physical_identity->pci.device;
    prop->pciDomainID = physical_identity->pci.domain;
  }
  if (physical_identity) {
    prop->asicRevision = (int)physical_identity->revision_id;
  }
  if (physical_identity &&
      iree_all_bits_set(physical_identity->flags,
                        IREE_HAL_PHYSICAL_DEVICE_IDENTITY_FLAG_UUID)) {
    iree_hip_copy_device_uuid(device_obj, &physical_identity->uuid,
                              &prop->uuid);
  }
  prop->tccDriver = 0;
  prop->asyncEngineCount = 2;
  prop->unifiedAddressing = 1;
  prop->memoryClockRate =
      is_gfx942 ? 1300000 : (is_gfx1100 ? 1124000 : 1000000);  // kHz
  prop->memoryBusWidth = is_gfx942 ? 8192 : (is_gfx1100 ? 384 : 256);
  prop->l2CacheSize = is_gfx942 ? 4194304 : (is_gfx1100 ? 6291456 : 0);
  prop->persistingL2CacheMaxSize =
      is_gfx942 ? 4194304 : (is_gfx1100 ? 6291456 : 0);
  prop->maxThreadsPerMultiProcessor =
      device_obj->max_threads_per_multiprocessor;
  prop->streamPrioritiesSupported =
      least_stream_priority != greatest_stream_priority;
  prop->globalL1CacheSupported = 1;
  prop->localL1CacheSupported = 1;
  prop->sharedMemPerMultiprocessor =
      device_obj->max_shared_memory_per_multiprocessor;
  prop->regsPerMultiprocessor = device_obj->max_registers_per_multiprocessor;
  prop->managedMemory = 1;
  prop->isMultiGpuBoard = 0;
  prop->multiGpuBoardGroupID = 0;
  prop->singleToDoublePrecisionPerfRatio = 32;
  prop->pageableMemoryAccess = 0;
  prop->concurrentManagedAccess = 1;
  prop->computePreemptionSupported = 0;
  prop->canUseHostPointerForRegisteredMem = 1;
  prop->cooperativeLaunch = device_obj->supports_cooperative_launch ? 1 : 0;
  prop->cooperativeMultiDeviceLaunch = 0;
  prop->sharedMemPerBlockOptin = device_obj->max_shared_memory_per_block_optin;
  prop->pageableMemoryAccessUsesHostPageTables = 0;
  prop->directManagedMemAccessFromHost = 1;
  prop->maxBlocksPerMultiProcessor = device_obj->max_blocks_per_multiprocessor;
  prop->accessPolicyMaxWindowSize = 0;
  prop->reservedSharedMemPerBlock = 0;
  // HIP-on-AMDGPU supports native host/device atomics on the fine-grained
  // shared memory required during device initialization.
  prop->hostNativeAtomicSupported = 1;
  prop->memoryPoolsSupported = iree_hip_memory_pools_supported() ? 1 : 0;
  prop->hostRegisterSupported = 1;
  prop->hostRegisterReadOnlySupported = 0;
  prop->maxSharedMemoryPerMultiProcessor =
      device_obj->max_shared_memory_per_multiprocessor;
  prop->clockInstructionRate = is_gfx1100 ? 1000000 : 0;
  prop->isLargeBar = is_gfx1100 ? 1 : 0;
  if (is_gfx1100) {
    prop->arch.hasGlobalInt32Atomics = 1;
    prop->arch.hasGlobalFloatAtomicExch = 1;
    prop->arch.hasSharedInt32Atomics = 1;
    prop->arch.hasSharedFloatAtomicExch = 1;
    prop->arch.hasFloatAtomicAdd = 1;
    prop->arch.hasGlobalInt64Atomics = 1;
    prop->arch.hasSharedInt64Atomics = 1;
    prop->arch.hasDoubles = 1;
    prop->arch.hasWarpVote = 1;
    prop->arch.hasWarpBallot = 1;
    prop->arch.hasWarpShuffle = 1;
    prop->arch.hasThreadFenceSystem = 1;
    prop->arch.has3dGrid = 1;
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets a specific attribute of a compute device.
//
// Parameters:
//  - value: [OUT] Pointer to receive the attribute value.
//  - attr: [IN] Attribute to query (hipDeviceAttributeMaxThreadsPerBlock,
//               hipDeviceAttributeMaxBlockDimX, hipDeviceAttributeMaxGridDimX,
//               hipDeviceAttributeComputeCapabilityMajor, etc.).
//  - device: [IN] Device ordinal to query.
//
// Returns:
//  - hipSuccess: Attribute retrieved successfully.
//  - hipErrorInvalidValue: value is NULL or attr is invalid.
//  - hipErrorInvalidDevice: Invalid device ordinal.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous.
//
// Common attributes:
// - hipDeviceAttributeMaxThreadsPerBlock: Max threads per block.
// - hipDeviceAttributeMaxBlockDimX/Y/Z: Max block dimensions.
// - hipDeviceAttributeMaxGridDimX/Y/Z: Max grid dimensions.
// - hipDeviceAttributeMaxSharedMemoryPerBlock: Shared memory per block.
// - hipDeviceAttributeWarpSize: Number of threads in a warp.
// - hipDeviceAttributeComputeCapabilityMajor/Minor: Compute capability.
// - hipDeviceAttributeMultiprocessorCount: Number of SMs/CUs.
// - hipDeviceAttributeClockRate: Core clock frequency.
// - hipDeviceAttributeMemoryClockRate: Memory clock frequency.
// - hipDeviceAttributeGlobalMemoryBusWidth: Memory bus width.
// - hipDeviceAttributeL2CacheSize: L2 cache size.
// - hipDeviceAttributeComputeMode: Current compute mode.
//
// Multi-GPU: Each device has unique attributes.
//
// Note: More efficient than hipGetDeviceProperties() when only specific
// attributes are needed.
//
// See also: hipGetDeviceProperties, hipDeviceGetName, hipGetDevice.
HIPAPI hipError_t hipDeviceGetAttribute(int* value, hipDeviceAttribute_t attr,
                                        int device) {
  HIP_API_BEGIN();
  HIP_DEBUG_LOG("[HIP_API] hipDeviceGetAttribute(attr=%d, device=%d)\n",
                (int)attr, device);
  // Ensure HIP is initialized.
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }

  if (!value) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_device_t* device_obj =
      iree_hal_streaming_device_entry(device);
  if (!device_obj) {
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  // Map attributes to device properties.
  const bool is_gfx1100 = strncmp(device_obj->gcn_arch_name, "gfx1100", 7) == 0;
  const bool is_gfx942 = strncmp(device_obj->gcn_arch_name, "gfx942", 6) == 0;
  switch (attr) {
    case hipDeviceAttributeEccEnabled:
      *value = 0;
      break;
    case hipDeviceAttributeAccessPolicyMaxWindowSize:
      // A zero maximum advertises that persisting access-policy windows are
      // disabled.
      *value = 0;
      break;
    case hipDeviceAttributeAsyncEngineCount:
      *value = 2;
      break;
    case hipDeviceAttributeMaxThreadsPerBlock:
      *value = device_obj->max_threads_per_block;
      break;
    case hipDeviceAttributeMaxBlockDimX:
      *value = device_obj->max_block_dim[0];
      break;
    case hipDeviceAttributeMaxBlockDimY:
      *value = device_obj->max_block_dim[1];
      break;
    case hipDeviceAttributeMaxBlockDimZ:
      *value = device_obj->max_block_dim[2];
      break;
    case hipDeviceAttributeMaxGridDimX:
      *value = device_obj->max_grid_dim[0];
      break;
    case hipDeviceAttributeMaxGridDimY:
      *value = device_obj->max_grid_dim[1];
      break;
    case hipDeviceAttributeMaxGridDimZ:
      *value = device_obj->max_grid_dim[2];
      break;
    case hipDeviceAttributeWarpSize:
      *value = device_obj->warp_size;
      break;
    case hipDeviceAttributeCanMapHostMemory:
      *value = 1;
      break;
    case hipDeviceAttributeCanUseHostPointerForRegisteredMem:
      *value = 1;
      break;
    case hipDeviceAttributeComputeMode:
    case hipDeviceAttributeComputePreemptionSupported:
      *value = 0;
      break;
    case hipDeviceAttributeConcurrentKernels:
      *value = 1;
      break;
    case hipDeviceAttributeDeviceOverlap:
      *value = 1;
      break;
    case hipDeviceAttributeGlobalL1CacheSupported:
      *value = 1;
      break;
    case hipDeviceAttributeHostNativeAtomicSupported:
      // HIP-on-AMDGPU requires fine-grained host/device atomic shared memory.
      *value = 1;
      break;
    case hipDeviceAttributeMultiprocessorCount:
      *value = device_obj->multiprocessor_count;
      break;
    case hipDeviceAttributeIntegrated:
    case hipDeviceAttributeIsMultiGpuBoard:
    case hipDeviceAttributeKernelExecTimeout:
    case hipDeviceAttributeLuidDeviceNodeMask:
    case hipDeviceAttributeMultiGpuBoardGroupID:
    case hipDeviceAttributePageableMemoryAccess:
    case hipDeviceAttributePageableMemoryAccessUsesHostPageTables:
      *value = 0;
      break;
    case hipDeviceAttributeComputeCapabilityMajor:
      *value = device_obj->compute_capability_major;
      break;
    case hipDeviceAttributeComputeCapabilityMinor:
      *value = device_obj->compute_capability_minor;
      break;
    case hipDeviceAttributeMaxSharedMemoryPerBlock:
      *value = device_obj->max_shared_memory_per_block;
      break;
    case hipDeviceAttributeMaxRegistersPerBlock:
      *value = device_obj->max_registers_per_block;
      break;
    case hipDeviceAttributeMaxRegistersPerMultiprocessor:
      *value = device_obj->max_registers_per_multiprocessor;
      break;
    case hipDeviceAttributeClockRate:
      *value = is_gfx942 ? 2100000 : (is_gfx1100 ? 1760000 : 1000000);  // kHz
      break;
    case hipDeviceAttributeMemoryClockRate:
      *value = is_gfx942 ? 1300000 : (is_gfx1100 ? 1124000 : 1000000);  // kHz
      break;
    case hipDeviceAttributeMemoryBusWidth:
      *value = is_gfx942 ? 8192 : (is_gfx1100 ? 384 : 256);
      break;
    case hipDeviceAttributeL2CacheSize:
      *value = is_gfx942 ? 4194304 : (is_gfx1100 ? 6291456 : 0);
      break;
    case hipDeviceAttributeMaxThreadsPerMultiProcessor:
      *value = device_obj->max_threads_per_multiprocessor;
      break;
    case hipDeviceAttributeSharedMemPerBlockOptin:
      *value = device_obj->max_shared_memory_per_block_optin;
      break;
    case hipDeviceAttributeMaxSharedMemoryPerMultiprocessor:
      *value = device_obj->max_shared_memory_per_multiprocessor;
      break;
    case hipDeviceAttributeLocalL1CacheSupported:
      *value = 1;
      break;
    case hipDeviceAttributeMaxPitch:
      *value = INT_MAX;
      break;
    case hipDeviceAttributeSharedMemPerMultiprocessor:
      *value = device_obj->max_shared_memory_per_multiprocessor;
      break;
    case hipDeviceAttributeTotalGlobalMem:
      *value = device_obj->total_memory > 2147483647ull
                   ? 2147483647
                   : (int)device_obj->total_memory;
      break;
    case hipDeviceAttributeTotalConstantMemory:
      *value = 64 * 1024;
      break;
    case hipDeviceAttributeReservedSharedMemPerBlock:
      *value = 0;
      break;
    case hipDeviceAttributeSingleToDoublePrecisionPerfRatio:
      *value = 32;
      break;
    case hipDeviceAttributeSurfaceAlignment:
    case hipDeviceAttributeTccDriver:
    case hipDeviceAttributeTextureAlignment:
    case hipDeviceAttributeTexturePitchAlignment:
      *value = 0;
      break;
    case hipDeviceAttributePciBusId:
    case hipDeviceAttributePciDeviceId:
    case hipDeviceAttributePciDomainID: {
      const iree_hal_physical_device_identity_t* physical_identity =
          iree_hip_physical_device_identity(device_obj);
      if (!physical_identity ||
          !iree_all_bits_set(
              physical_identity->flags,
              IREE_HAL_PHYSICAL_DEVICE_IDENTITY_FLAG_PCI_ADDRESS)) {
        HIP_RETURN_ERROR(hipErrorNotSupported);
      }
      if (attr == hipDeviceAttributePciBusId) {
        *value = physical_identity->pci.bus;
      } else if (attr == hipDeviceAttributePciDeviceId) {
        *value = physical_identity->pci.device;
      } else {
        *value = physical_identity->pci.domain;
      }
      break;
    }
    case hipDeviceAttributeUnifiedAddressing:
      *value = 1;
      break;
    case hipDeviceAttributeManagedMemory:
      *value = 1;
      break;
    case hipDeviceAttributeHostRegisterSupported:
      *value = 1;
      break;
    case hipDeviceAttributeMemoryPoolsSupported:
      *value = iree_hip_memory_pools_supported() ? 1 : 0;
      break;
    case hipDeviceAttributeMemoryPoolSupportedHandleTypes:
      // No cross-process memory-pool handle type is exposed by this binding.
      *value = 0;
      break;
    case hipDeviceAttributeVirtualMemoryManagementSupported: {
      bool supported = false;
      hipError_t result = iree_hip_vmm_is_supported(device, &supported);
      if (result != hipSuccess) {
        HIP_RETURN_ERROR(result);
      }
      *value = supported ? 1 : 0;
      break;
    }
    case hipDeviceAttributeConcurrentManagedAccess:
      *value = 1;
      break;
    case hipDeviceAttributeDirectManagedMemAccessFromHost:
      *value = 1;
      break;
    case hipDeviceAttributePhysicalMultiProcessorCount:
      // Physical multi-processor (compute unit) count.
      // Same as hipDeviceAttributeMultiprocessorCount for most devices.
      *value = device_obj->multiprocessor_count;
      break;
    case hipDeviceAttributeFineGrainSupport:
      *value = is_gfx1100 ? 0 : 1;
      break;
    case hipDeviceAttributeWallClockRate:
      *value = 100000;  // Wall clock rate in kHz
      break;
    case hipDeviceAttributeIsLargeBar:
      *value = 1;  // Assume large BAR support
      break;
    case hipDeviceAttributeCanUseStreamWaitValue: {
      iree_hal_queue_t* primary_queue = NULL;
      iree_status_t status = iree_hal_streaming_device_select_primary_queue(
          device_obj, &primary_queue);
      HIP_RETURN_STATUS(status);
      const uint32_t family_ordinal =
          iree_hal_queue_family_ordinal(iree_hal_queue_family(primary_queue));
      hrx_queue_t primary_hrx_queue =
          hrx_device_get_queue(device_obj->hrx_device, family_ordinal, 0);
      *value = iree_hal_streaming_queue_supports_value_waits(primary_hrx_queue)
                   ? 1
                   : 0;
    } break;
    case hipDeviceAttributeCooperativeLaunch:
      *value = device_obj->supports_cooperative_launch ? 1 : 0;
      break;
    case hipDeviceAttributeCooperativeMultiDeviceLaunch:
      *value = 0;
      break;
    case hipDeviceAttributeStreamPrioritiesSupported: {
      iree_hal_queue_t* primary_queue = NULL;
      iree_status_t status = iree_hal_streaming_device_select_primary_queue(
          device_obj, &primary_queue);
      HIP_RETURN_STATUS(status);
      int least_priority = 0;
      int greatest_priority = 0;
      iree_hip_queue_family_priority_range(iree_hal_queue_family(primary_queue),
                                           &least_priority, &greatest_priority);
      *value = least_priority != greatest_priority;
      break;
    }
    case hipDeviceAttributeImageSupport:
      *value = 1;
      break;
    case hipDeviceAttributeMaxBlocksPerMultiProcessor:
      *value = device_obj->max_blocks_per_multiprocessor;
      break;
    case hipDeviceAttributePersistingL2CacheMaxSize:
      *value = is_gfx942 ? 4194304 : (is_gfx1100 ? 6291456 : 0);
      break;
    case hipDeviceAttributeNumberOfXccs:
      *value = is_gfx942 ? 8 : (is_gfx1100 ? 1 : 0);
      break;
    case hipDeviceAttributeClockInstructionRate:
      *value = is_gfx1100 ? 1000000 : 0;
      break;
    case hipDeviceAttributeHdpMemFlushCntl:
    case hipDeviceAttributeHdpRegFlushCntl: {
      // These attributes use the historical pointer-valued output ABI.
      unsigned int* register_address = NULL;
      memcpy(value, &register_address, sizeof(register_address));
      break;
    }
    case hipDeviceAttributeCooperativeMultiDeviceUnmatchedFunc:
    case hipDeviceAttributeCooperativeMultiDeviceUnmatchedGridDim:
    case hipDeviceAttributeCooperativeMultiDeviceUnmatchedBlockDim:
    case hipDeviceAttributeCooperativeMultiDeviceUnmatchedSharedMem:
      *value = 0;
      break;
    case hipDeviceAttributeAsicRevision: {
      const iree_hal_physical_device_identity_t* physical_identity =
          iree_hip_physical_device_identity(device_obj);
      *value = physical_identity ? (int)physical_identity->revision_id : 0;
      break;
    }
    case hipDeviceAttributeMaxAvailableVgprsPerThread:
      // The generic device specification does not currently expose a
      // per-thread VGPR limit.
      *value = 0;
      break;
    case hipDeviceAttributePciChipId: {
      const iree_hal_physical_device_identity_t* physical_identity =
          iree_hip_physical_device_identity(device_obj);
      *value = physical_identity ? (int)physical_identity->device_id : 0;
      break;
    }
    case hipDeviceAttributeHostNumaId: {
      const iree_hal_physical_device_identity_t* physical_identity =
          iree_hip_physical_device_identity(device_obj);
      *value = physical_identity &&
                       iree_all_bits_set(
                           physical_identity->flags,
                           IREE_HAL_PHYSICAL_DEVICE_IDENTITY_FLAG_NUMA_NODE)
                   ? (int)physical_identity->numa.node_id
                   : -1;
      break;
    }
    case hipDeviceAttributeGPUDirectRDMAWithHipVMMSupported:
    case hipDeviceAttributeHandleTypeFabricSupported:
    case hipDeviceAttributeExpertSchedMode:
    case hipDeviceAttributeMaxDynDataPrefetchRegions:
      *value = 0;
      break;
    case hipDeviceAttributeDmaBufSupported:
      *value = iree_hip_device_supports_dma_buf(device_obj) ? 1 : 0;
      break;
    case hipDeviceAttributeMaxTexture1DWidth:
    case hipDeviceAttributeMaxTexture1DLinear:
    case hipDeviceAttributeMaxTexture1DMipmap:
    case hipDeviceAttributeMaxSurface1D:
      *value = IREE_HIP_ARRAY_MAX_1D;
      break;
    case hipDeviceAttributeMaxTexture2DWidth:
    case hipDeviceAttributeMaxTexture2DLinear:
    case hipDeviceAttributeMaxTexture2DMipmap:
    case hipDeviceAttributeMaxTexture2DGather:
    case hipDeviceAttributeMaxTextureCubemap:
    case hipDeviceAttributeMaxSurface2D:
    case hipDeviceAttributeMaxSurfaceCubemap:
      *value = IREE_HIP_ARRAY_MAX_2D_WIDTH;
      break;
    case hipDeviceAttributeMaxTexture2DHeight:
      *value = IREE_HIP_ARRAY_MAX_2D_HEIGHT;
      break;
    case hipDeviceAttributeMaxTexture3DWidth:
    case hipDeviceAttributeMaxTexture3DAlt:
    case hipDeviceAttributeMaxSurface3D:
      *value = IREE_HIP_ARRAY_MAX_3D_WIDTH;
      break;
    case hipDeviceAttributeMaxTexture3DHeight:
      *value = IREE_HIP_ARRAY_MAX_3D_HEIGHT;
      break;
    case hipDeviceAttributeMaxTexture3DDepth:
      *value = IREE_HIP_ARRAY_MAX_3D_DEPTH;
      break;
    default:
      HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  HIP_RETURN_ERROR(hipSuccess);
}

// Gets the name of a compute device.
//
// Parameters:
//  - name: [OUT] Buffer to receive the device name.
//  - len: [IN] Maximum length of name buffer including null terminator.
//  - device: [IN] Device ordinal to query.
//
// Returns:
//  - hipSuccess: Name retrieved successfully.
//  - hipErrorInvalidValue: name is NULL or len <= 0.
//  - hipErrorInvalidDevice: Invalid device ordinal.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous.
//
// Name behavior:
// - Returns human-readable device name.
// - String is null-terminated.
// - Truncated if longer than len-1 characters.
// - Typically includes manufacturer and model.
//
// Multi-GPU: Each device has a unique name.
//
// Usage pattern:
// ```c
// char deviceName[256];
// hipDeviceGetName(deviceName, sizeof(deviceName), 0);
// printf("Device 0: %s\n", deviceName);
// ```
//
// See also: hipGetDeviceProperties, hipDeviceGetAttribute, hipGetDevice.
HIPAPI hipError_t hipDeviceGetName(char* name, int len, int device) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!name || len <= 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure HIP is initialized.
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }
  if (!iree_hal_streaming_device_entry(device)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  iree_status_t status = iree_hal_streaming_device_name(
      (iree_hal_streaming_device_ordinal_t)device, name, (size_t)len);
  if (iree_status_is_ok(status)) {
    iree_hip_sanitize_device_name(name);
  }
  hipError_t result = iree_status_to_hip_result(status);

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Gets the UUID of a compute device.
//
// Parameters:
//  - uuid: [OUT] Pointer to receive the device UUID.
//  - dev: [IN] Device handle to query.
//
// Returns:
//  - hipSuccess: UUID retrieved successfully.
//  - hipErrorInvalidValue: uuid is NULL.
//  - hipErrorInvalidDevice: Invalid device handle.
//  - hipErrorNotSupported: The backend did not publish a stable UUID.
//
// Synchronization: This operation is synchronous.
//
// UUID behavior:
// - Returns a unique identifier for the physical device.
// - Native identifiers may change with device partitioning.
// - Can be used to identify specific GPUs in multi-GPU systems.
// - AMD native/HSA identifiers use 16 lowercase ASCII hex digits, matching HIP.
//   Other providers preserve their opaque 16-byte UUID.
//
// Multi-GPU: The provider's native identifier names the physical device.
//
// See also: hipDeviceGet, hipGetDeviceProperties.
HIPAPI hipError_t hipDeviceGetUuid(hipUUID* uuid, hipDevice_t dev) {
  HIP_API_BEGIN();
  if (!uuid) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }
  iree_hal_streaming_device_t* device = iree_hal_streaming_device_entry(dev);
  if (!device) {
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }
  const iree_hal_physical_device_identity_t* physical_identity =
      iree_hip_physical_device_identity(device);
  if (!physical_identity ||
      !iree_all_bits_set(physical_identity->flags,
                         IREE_HAL_PHYSICAL_DEVICE_IDENTITY_FLAG_UUID)) {
    HIP_RETURN_ERROR(hipErrorNotSupported);
  }
  iree_hip_copy_device_uuid(device, &physical_identity->uuid, uuid);
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets the total memory of a compute device.
//
// Parameters:
//  - bytes: [OUT] Pointer to receive total memory in bytes.
//  - device: [IN] Device ordinal to query.
//
// Returns:
//  - hipSuccess: Total memory retrieved successfully.
//  - hipErrorInvalidValue: bytes is NULL.
//  - hipErrorInvalidDevice: Invalid device ordinal.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous.
//
// Memory information:
// - Returns total global memory available on the device.
// - Does not include shared memory or constant memory.
// - Value is fixed for the device (doesn't change with allocations).
//
// Multi-GPU: Each device has its own memory capacity.
//
// Usage pattern:
// ```c
// size_t totalMem;
// hipDeviceTotalMem(&totalMem, 0);
// printf("Device 0 has %zu GB of memory\n", totalMem / (1024*1024*1024));
// ```
//
// See also: hipMemGetInfo, hipGetDeviceProperties.
HIPAPI hipError_t hipDeviceTotalMem(size_t* bytes, int device) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!bytes) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *bytes = 0;

  // Ensure HIP is initialized.
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  uint64_t total_memory = 0;
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      HRX_CALL(hrx_device_get_property(iree_hip_hrx_device(device),
                                       HRX_DEVICE_PROPERTY_TOTAL_MEMORY,
                                       &total_memory, sizeof(total_memory))),
      hipErrorInvalidDevice);

  *bytes = (size_t)total_memory;
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Queries if one device can directly access another device's memory.
//
// Parameters:
//  - canAccessPeer: [OUT] Set to 1 if access is possible, 0 otherwise.
//  - device: [IN] Device that would be accessing memory.
//  - peerDevice: [IN] Device whose memory would be accessed.
//
// Returns:
//  - hipSuccess: Query completed successfully.
//  - hipErrorInvalidValue: canAccessPeer is NULL.
//  - hipErrorInvalidDevice: Invalid device or peerDevice.
//
// Synchronization: This operation is synchronous.
//
// Peer access behavior:
// - Returns 1 if device can directly access peerDevice's memory.
// - Returns 0 if direct access is not possible.
// - Does not enable peer access, only queries capability.
// - Symmetric access is not guaranteed (A→B doesn't imply B→A).
//
// Multi-GPU:
// - Typically supported between GPUs on the same PCIe root complex.
// - May be supported across PCIe switches with P2P capability.
// - Not supported between discrete and integrated GPUs.
//
// See also: hipDeviceEnablePeerAccess, hipDeviceDisablePeerAccess,
//           hipMemcpyPeer.
HIPAPI hipError_t hipDeviceCanAccessPeer(int* canAccessPeer, int device,
                                         int peerDevice) {
  HIP_API_BEGIN();
  if (!canAccessPeer) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *canAccessPeer = 0;

  // Ensure HIP is initialized.
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_device_registry_t* device_registry =
      iree_hal_streaming_device_registry();
  if (!device_registry || device < 0 ||
      device >= (int)device_registry->device_count || peerDevice < 0 ||
      peerDevice >= (int)device_registry->device_count) {
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }
  if (device == peerDevice) {
    // A device can access its own allocations, but that is not peer access.
    HIP_RETURN_ERROR(hipSuccess);
  }

  bool can_access = false;
  iree_status_t status = iree_hal_streaming_device_can_access_peer(
      (iree_host_size_t)device, (iree_host_size_t)peerDevice, &can_access);
  if (!iree_status_is_ok(status)) {
    HIP_RETURN_ERROR(iree_status_to_hip_result(status));
  }
  *canAccessPeer = can_access ? 1 : 0;
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets peer-to-peer attributes between two devices.
//
// Parameters:
//  - value: [OUT] Pointer to receive the attribute value.
//  - attrib: [IN] P2P attribute to query (hipDevP2PAttrPerformanceRank,
//                 hipDevP2PAttrAccessSupported,
//                 hipDevP2PAttrNativeAtomicSupported,
//                 hipDevP2PAttrHipArrayAccessSupported).
//  - srcDevice: [IN] Source device in P2P pair.
//  - dstDevice: [IN] Destination device in P2P pair.
//
// Returns:
//  - hipSuccess: Attribute retrieved successfully.
//  - hipErrorInvalidValue: value is NULL or invalid attribute.
//  - hipErrorInvalidDevice: Invalid device ordinals.
//
// Synchronization: This operation is synchronous.
//
// P2P attributes:
// - hipDevP2PAttrPerformanceRank: Native physical link category.
// - hipDevP2PAttrAccessSupported: 1 if P2P access is supported.
// - hipDevP2PAttrNativeAtomicSupported: 1 if atomic operations supported.
// - hipDevP2PAttrHipArrayAccessSupported: 1 if array access supported.
//
// Multi-GPU:
// - Queries capabilities of direct GPU-to-GPU communication.
// - Asymmetric: srcDevice→dstDevice may differ from dstDevice→srcDevice.
// - Performance varies based on PCIe topology.
//
// See also: hipDeviceCanAccessPeer, hipDeviceEnablePeerAccess.
HIPAPI hipError_t hipDeviceGetP2PAttribute(int* value, hipDeviceP2PAttr attrib,
                                           int srcDevice, int dstDevice) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!value) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *value = 0;

  // Ensure HIP is initialized.
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_device_registry_t* device_registry =
      iree_hal_streaming_device_registry();
  if (!device_registry || srcDevice < 0 || dstDevice < 0 ||
      srcDevice >= (int)device_registry->device_count ||
      dstDevice >= (int)device_registry->device_count ||
      srcDevice == dstDevice) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  iree_hal_streaming_peer_properties_t properties;
  iree_status_t status = iree_hal_streaming_device_query_peer_properties(
      (iree_host_size_t)srcDevice, (iree_host_size_t)dstDevice, &properties);
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(z0, status);

  switch (attrib) {
    case hipDevP2PAttrAccessSupported:
      *value = properties.access_supported ? 1 : 0;
      break;
    case hipDevP2PAttrNativeAtomicSupported:
      *value = properties.native_atomic_supported ? 1 : 0;
      break;
    case hipDevP2PAttrHipArrayAccessSupported:
      *value = properties.array_access_supported ? 1 : 0;
      break;
    case hipDevP2PAttrPerformanceRank:
      if (!iree_hip_peer_performance_rank_from_topology(properties.link_type,
                                                        value)) {
        IREE_TRACE_ZONE_END(z0);
        HIP_RETURN_ERROR(hipErrorNotSupported);
      }
      break;
    default:
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipExtGetLinkTypeAndHopCount(int device1, int device2,
                                               uint32_t* linktype,
                                               uint32_t* hopcount) {
  HIP_API_BEGIN();
  if (!linktype || !hopcount || device1 < 0 || device2 < 0 ||
      device1 == device2) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }
  iree_hal_streaming_device_registry_t* device_registry =
      iree_hal_streaming_device_registry();
  if (!device_registry || device1 >= (int)device_registry->device_count ||
      device2 >= (int)device_registry->device_count) {
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  iree_hal_streaming_peer_properties_t properties;
  iree_status_t status = iree_hal_streaming_device_query_peer_properties(
      (iree_host_size_t)device1, (iree_host_size_t)device2, &properties);
  if (!iree_status_is_ok(status)) {
    HIP_RETURN_ERROR(iree_status_to_hip_result(status));
  }
  if (!iree_hip_peer_link_info_from_topology(
          properties.link_type, properties.hop_count, linktype, hopcount)) {
    HIP_RETURN_ERROR(hipErrorNotSupported);
  }
  HIP_RETURN_ERROR(hipSuccess);
}

// Enables direct memory access from current device to peer device.
//
// Parameters:
//  - peerDevice: [IN] Peer device to enable access to.
//  - flags: [IN] 0 or hipEventWaitExternal for an explicit graph wait node.
//
// Returns:
//  - hipSuccess: Peer access enabled successfully.
//  - hipErrorInvalidDevice: Invalid peer device.
//  - hipErrorInvalidValue: Invalid flags.
//  - hipErrorPeerAccessAlreadyEnabled: Access already enabled.
//  - hipErrorPeerAccessUnsupported: Devices cannot access each other.
//
// Synchronization: This operation is synchronous.
//
// Peer access behavior:
// - Enables current device to access peerDevice's memory.
// - Access is unidirectional (must enable separately for bidirectional).
// - Remains enabled until explicitly disabled or context destroyed.
// - Allows direct memory copies without staging through host.
//
// Multi-GPU:
// - Improves performance for device-to-device transfers.
// - Enables single-copy transfers instead of staged copies.
// - May increase memory bandwidth utilization.
//
// Warning: Check hipDeviceCanAccessPeer() before enabling.
//
// See also: hipDeviceDisablePeerAccess, hipDeviceCanAccessPeer,
//           hipMemcpyPeer.
HIPAPI hipError_t hipDeviceEnablePeerAccess(int peerDevice,
                                            unsigned int flags) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (flags != 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Get the current context.
  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  // Get the peer device's default context.
  iree_hal_streaming_device_t* peer_device =
      iree_hal_streaming_device_entry(peerDevice);
  if (!peer_device) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  // Get or create the peer device's primary context.
  iree_hal_streaming_context_t* peer_primary_context = NULL;
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_device_get_or_create_primary_context(
          peer_device, &peer_primary_context),
      hipErrorOutOfMemory);

  // Enable peer access between the current context and the peer device's
  // context.
  // TODO(benvanik): check for hipErrorPeerAccessAlreadyEnabled.
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_context_enable_peer_access(context,
                                                    peer_primary_context),
      hipErrorPeerAccessUnsupported);

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Disables direct memory access from current device to peer device.
//
// Parameters:
//  - peerDevice: [IN] Peer device to disable access to.
//
// Returns:
//  - hipSuccess: Peer access disabled successfully.
//  - hipErrorInvalidDevice: Invalid peer device.
//  - hipErrorPeerAccessNotEnabled: Peer access was not enabled.
//
// Synchronization: This operation is synchronous. Waits for all peer
// operations to complete.
//
// Peer access behavior:
// - Disables current device's access to peerDevice's memory.
// - Only affects current device's access (unidirectional).
// - Subsequent peer operations will fail or fall back to staged copies.
// - All ongoing peer operations complete before disabling.
//
// Multi-GPU:
// - Returns to staged copy behavior through host memory.
// - May reduce memory bandwidth utilization.
//
// Warning: Ensure no kernels are actively using peer memory.
//
// See also: hipDeviceEnablePeerAccess, hipDeviceCanAccessPeer.
HIPAPI hipError_t hipDeviceDisablePeerAccess(int peerDevice) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  // Get the current context.
  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  // Get the peer device's default context.
  iree_hal_streaming_device_t* peer_device =
      iree_hal_streaming_device_entry(peerDevice);
  if (!peer_device) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  // Get or create the peer device's primary context.
  iree_hal_streaming_context_t* peer_primary_context = NULL;
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_device_get_or_create_primary_context(
          peer_device, &peer_primary_context),
      hipErrorOutOfMemory);

  // Disable peer access between the current context and the peer device's
  // context.
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_context_disable_peer_access(context,
                                                     peer_primary_context),
      hipErrorPeerAccessNotEnabled);

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets the PCI bus ID string for a device.
HIPAPI hipError_t hipDeviceGetPCIBusId(char* pciBusId, int len, int device) {
  HIP_API_BEGIN();
  if (!pciBusId || len <= 0) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Validate device ordinal.
  int device_count = 0;
  hipError_t count_result = hipGetDeviceCount(&device_count);
  if (count_result != hipSuccess) {
    HIP_RETURN_ERROR(count_result);
  }
  if (device < 0 || device >= device_count) {
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  const iree_hal_physical_device_identity_t* physical_identity =
      iree_hip_physical_device_identity(
          iree_hal_streaming_device_entry(device));
  if (!physical_identity ||
      !iree_all_bits_set(physical_identity->flags,
                         IREE_HAL_PHYSICAL_DEVICE_IDENTITY_FLAG_PCI_ADDRESS)) {
    HIP_RETURN_ERROR(hipErrorNotSupported);
  }
  int written =
      snprintf(pciBusId, len, "%04x:%02x:%02x.%01x",
               physical_identity->pci.domain, physical_identity->pci.bus,
               physical_identity->pci.device, physical_identity->pci.function);
  if (written < 0 || written >= len) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets the device ordinal for a PCI bus ID string.
HIPAPI hipError_t hipDeviceGetByPCIBusId(int* device, const char* pciBusId) {
  HIP_API_BEGIN();
  if (!device || !pciBusId) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  int device_count = 0;
  hipError_t count_result = hipGetDeviceCount(&device_count);
  if (count_result != hipSuccess) {
    HIP_RETURN_ERROR(count_result);
  }

  unsigned int domain = 0;
  unsigned int bus = 0;
  unsigned int pci_device = 0;
  unsigned int function = 0;
  int consumed = 0;
  if (sscanf(pciBusId, "%4x:%2x:%2x.%1x%n", &domain, &bus, &pci_device,
             &function, &consumed) != 4 ||
      pciBusId[consumed] != '\0') {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  for (int i = 0; i < device_count; ++i) {
    const iree_hal_physical_device_identity_t* physical_identity =
        iree_hip_physical_device_identity(iree_hal_streaming_device_entry(i));
    if (physical_identity &&
        iree_all_bits_set(physical_identity->flags,
                          IREE_HAL_PHYSICAL_DEVICE_IDENTITY_FLAG_PCI_ADDRESS) &&
        physical_identity->pci.domain == domain &&
        physical_identity->pci.bus == bus &&
        physical_identity->pci.device == pci_device &&
        physical_identity->pci.function == function) {
      *device = i;
      HIP_RETURN_ERROR(hipSuccess);
    }
  }
  HIP_RETURN_ERROR(hipErrorInvalidValue);
}

// Gets the range of stream priorities supported by the device.
// Lower values have higher priority (with 0 being the default).
HIPAPI hipError_t hipDeviceGetStreamPriorityRange(int* leastPriority,
                                                  int* greatestPriority) {
  HIP_API_BEGIN();
  iree_hal_streaming_context_t* context = NULL;
  hipError_t result = iree_hip_ensure_context(&context);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }

  iree_hip_queue_family_priority_range(iree_hal_queue_family(context->queue),
                                       leastPriority, greatestPriority);
  HIP_RETURN_ERROR(hipSuccess);
}

// Returns the complete process-visible execution resource for a device.
// The resource is derived from the same provisioned queue family used by the
// primary compatibility execution domain.
HIPAPI hipError_t hipDeviceGetDevResource(hipDevice_t device,
                                          hipDevResource* resource,
                                          hipDevResourceType type) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!resource) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (type != hipDevResourceTypeSm) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidResourceType);
  }

  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }
  iree_hal_streaming_device_t* device_entry =
      iree_hal_streaming_device_entry(device);
  if (!device_entry) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  iree_hal_queue_t* primary_queue = NULL;
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_device_select_primary_queue(device_entry,
                                                     &primary_queue),
      hipErrorNotSupported);
  hipDevResource result;
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0, iree_hip_execution_resource_create_sm(
              device_entry, iree_hal_queue_family(primary_queue),
              (iree_hal_queue_execution_resource_list_t){0},
              hipDevSmResourceGroupDefault, &result));

  *resource = result;
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipDeviceGetExecutionCtx(hipExecutionCtx_t* context,
                                           int device) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!context) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_device_t* device_entry =
      iree_hal_streaming_device_entry(device);
  if (!device_entry) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  hipError_t result = iree_hip_execution_context_primary(device_entry, context);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipDevSmResourceSplitByCount(hipDevResource* result,
                                               unsigned int* group_count,
                                               const hipDevResource* input,
                                               hipDevResource* remainder,
                                               unsigned int flags,
                                               unsigned int minimum_count) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!group_count || !input) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_device_t* device = NULL;
  const iree_hal_streaming_execution_resource_set_t* input_set = NULL;
  hipError_t split_result =
      iree_hip_execution_resource_resolve_sm(input, &device, &input_set);
  if (split_result == hipSuccess) {
    split_result = iree_hip_execution_resource_split_sm_by_count(
        device, input_set, input, flags, minimum_count, group_count, result,
        remainder);
  }
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(split_result);
}

HIPAPI hipError_t hipDevSmResourceSplit(
    hipDevResource* result, unsigned int group_count,
    const hipDevResource* input, hipDevResource* remainder, unsigned int flags,
    hipDevSmResourceGroupParams* group_parameters) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!input || !group_parameters || group_count == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_device_t* device = NULL;
  const iree_hal_streaming_execution_resource_set_t* input_set = NULL;
  hipError_t split_result =
      iree_hip_execution_resource_resolve_sm(input, &device, &input_set);
  if (split_result == hipSuccess) {
    split_result = iree_hip_execution_resource_split_sm(
        device, input_set, input, group_count, flags, group_parameters, result,
        remainder);
  }
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(split_result);
}

HIPAPI hipError_t hipDevResourceGenerateDesc(hipDevResourceDesc_t* descriptor,
                                             hipDevResource* resources,
                                             unsigned int resource_count) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!descriptor || !resources || resource_count == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_device_t* device = NULL;
  const iree_hal_streaming_execution_resource_set_t* first_set = NULL;
  hipError_t result = iree_hip_execution_resource_resolve_sm(
      &resources[0], &device, &first_set);
  hipDevResourceDesc_t new_descriptor = NULL;
  if (result == hipSuccess) {
    result = iree_hip_execution_resource_descriptor_create(
        device, resources, resource_count, &new_descriptor);
  }
  if (result == hipSuccess) {
    *descriptor = new_descriptor;
  }
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipGreenCtxCreate(hipExecutionCtx_t* context,
                                    hipDevResourceDesc_t descriptor, int device,
                                    unsigned int flags) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!context || !descriptor || flags != 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_device_t* device_entry =
      iree_hal_streaming_device_entry(device);
  if (!device_entry) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  hipError_t result =
      iree_hip_execution_context_create(device_entry, descriptor, context);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipExecutionCtxDestroy(hipExecutionCtx_t context) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!context) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  hipError_t result = iree_hip_execution_context_destroy(context);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipExecutionCtxStreamCreate(hipStream_t* stream,
                                              hipExecutionCtx_t context,
                                              unsigned int flags,
                                              int priority) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!stream) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  hipError_t result = iree_hip_execution_context_stream_create(
      context, flags, priority, stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipExecutionCtxGetDevResource(hipExecutionCtx_t context,
                                                hipDevResource* resource,
                                                hipDevResourceType type) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!resource) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (type != hipDevResourceTypeSm) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidResourceType);
  }
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  hipError_t result =
      iree_hip_execution_context_get_resource(context, type, resource);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipExecutionCtxGetDevice(hipDevice_t* device,
                                           hipExecutionCtx_t context) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!device) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  hipError_t result = iree_hip_execution_context_get_device(context, device);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipExecutionCtxGetId(hipExecutionCtx_t context,
                                       unsigned long long* context_id) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!context_id) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  hipError_t result = iree_hip_execution_context_get_id(context, context_id);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Records an event after all work submitted through an execution context
// before this call. Device primary contexts include streams from every
// resource-partitioned context on the device; partitioned contexts include
// only their own streams. The event and execution context must belong to the
// same device incarnation.
//
// This operation is asynchronous. A stream capture in the target execution
// context is invalidated and reported as hipErrorStreamCaptureUnsupported.
HIPAPI hipError_t hipExecutionCtxRecordEvent(hipExecutionCtx_t context,
                                             hipEvent_t event) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!context) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_event_t* event_object = NULL;
  hipError_t result = iree_hip_event_lookup_retain(event, &event_object);
  if (result == hipSuccess) {
    result = iree_hip_execution_context_record_event(context, event_object);
  }
  iree_hal_streaming_event_release(event_object);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Orders all future work submitted through an execution context after an
// event without blocking the caller. The event may belong to another
// execution context or device. Device primary contexts apply the wait to every
// resource-partitioned context on the device as well.
//
// A capture containing the event or any target stream is invalidated and
// reported as hipErrorStreamCaptureUnsupported.
HIPAPI hipError_t hipExecutionCtxWaitEvent(hipExecutionCtx_t context,
                                           hipEvent_t event) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!context) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_event_t* event_object = NULL;
  hipError_t result = iree_hip_event_lookup_retain(event, &event_object);
  if (result == hipSuccess) {
    result = iree_hip_execution_context_wait_event(context, event_object);
  }
  iree_hal_streaming_event_release(event_object);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Blocks until all work submitted through an execution context before this
// call completes. Device primary contexts include streams from every
// resource-partitioned context on the device.
HIPAPI hipError_t hipExecutionCtxSynchronize(hipExecutionCtx_t context) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!context) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  hipError_t result = iree_hip_execution_context_synchronize(context);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

static hipError_t iree_hip_graph_memory_device(
    int device, iree_hal_streaming_device_t** out_device) {
  if (out_device) {
    *out_device = NULL;
  }
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    return init_result;
  }
  iree_hal_streaming_device_t* device_entry = iree_hal_streaming_device_entry(
      (iree_hal_streaming_device_ordinal_t)device);
  if (!device_entry) {
    return hipErrorInvalidDevice;
  }
  if (out_device) {
    *out_device = device_entry;
  }
  return hipSuccess;
}

HIPAPI hipError_t hipDeviceGetGraphMemAttribute(int device, int attr,
                                                void* value) {
  HIP_API_BEGIN();
  iree_hal_streaming_device_t* device_entry = NULL;
  hipError_t device_result =
      iree_hip_graph_memory_device(device, &device_entry);
  if (device_result != hipSuccess) {
    HIP_RETURN_ERROR(device_result);
  }
  if (!value) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  switch ((hipGraphMemAttributeType)attr) {
    case hipGraphMemAttrUsedMemCurrent:
      *(uint64_t*)value =
          iree_hal_streaming_graph_memory_used_current(device_entry);
      break;
    case hipGraphMemAttrUsedMemHigh:
      *(uint64_t*)value =
          iree_hal_streaming_graph_memory_used_high(device_entry);
      break;
    case hipGraphMemAttrReservedMemCurrent:
      *(uint64_t*)value =
          iree_hal_streaming_graph_memory_reserved_current(device_entry);
      break;
    case hipGraphMemAttrReservedMemHigh:
      *(uint64_t*)value =
          iree_hal_streaming_graph_memory_reserved_high(device_entry);
      break;
    default:
      HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipDeviceSetGraphMemAttribute(int device, int attr,
                                                void* value) {
  HIP_API_BEGIN();
  iree_hal_streaming_device_t* device_entry = NULL;
  hipError_t device_result =
      iree_hip_graph_memory_device(device, &device_entry);
  if (device_result != hipSuccess) {
    HIP_RETURN_ERROR(device_result);
  }
  if (!value) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  switch ((hipGraphMemAttributeType)attr) {
    case hipGraphMemAttrUsedMemHigh:
      if (*(const uint64_t*)value != 0) {
        HIP_RETURN_ERROR(hipErrorInvalidValue);
      }
      iree_hal_streaming_graph_memory_reset_used_high(device_entry);
      break;
    case hipGraphMemAttrReservedMemHigh:
      if (*(const uint64_t*)value != 0) {
        HIP_RETURN_ERROR(hipErrorInvalidValue);
      }
      iree_hal_streaming_graph_memory_reset_reserved_high(device_entry);
      break;
    default:
      HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipDeviceGraphMemTrim(int device) {
  HIP_API_BEGIN();
  iree_hal_streaming_device_t* device_entry = NULL;
  hipError_t device_result =
      iree_hip_graph_memory_device(device, &device_entry);
  if (device_result != hipSuccess) {
    HIP_RETURN_ERROR(device_result);
  }
  HIP_RETURN_STATUS(iree_hal_streaming_graph_memory_trim(device_entry),
                    hipErrorUnknown);
  HIP_RETURN_ERROR(hipSuccess);
}

// Waits for all operations on the current device to complete.
//
// Parameters: None.
//
// Returns:
//  - hipSuccess: All operations completed successfully.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorLaunchFailure: A kernel launch failed.
//  - hipErrorIllegalAddress: Invalid memory access occurred.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation blocks the host thread until all
// previously enqueued operations on the current device have completed.
//
// Device behavior:
// - Synchronizes all streams on the current device.
// - Waits for all kernels, memory copies, and events.
// - More heavyweight than hipStreamSynchronize().
// - Does not synchronize with other devices.
//
// Multi-GPU: Only synchronizes the current device set by hipSetDevice().
//
// Performance note: Use stream-specific synchronization when possible for
// better performance.
//
// Graph capture: Not supported. Returns hipErrorStreamCaptureUnsupported.
//
HIPAPI hipError_t hipDeviceSynchronize(void) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  HIP_DEBUG_LOG("[HIP_API] hipDeviceSynchronize() called\n");
  // Ensure initialization and get context.
  static int sync_count = 0;
  sync_count++;
  (void)sync_count;
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  bool invalidated_capture = false;
  hipError_t capture_result = iree_hip_context_invalidate_all_active_captures(
      context, &invalidated_capture);
  if (capture_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(capture_result);
  }
  if (invalidated_capture) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
  }

  iree_status_t status = iree_hal_streaming_context_synchronize(context);
  hipError_t result = iree_status_to_hip_result(status);
  HIP_DEBUG_LOG(
      "[HIP_API] hipDeviceSynchronize() returned %d (sync_count=%d)\n", result,
      sync_count);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Resets the current device and destroys all allocations.
//
// Parameters: None.
//
// Returns:
//  - hipSuccess: Device reset successfully.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous. Waits for all operations
// to complete before resetting.
//
// Reset behavior:
// - Destroys all allocations on the current device.
// - Destroys all streams, events, and modules.
// - Resets all device state to initial values.
// - Primary context is destroyed and recreated.
// - Subsequent API calls reinitialize the device.
//
// Multi-GPU: Only resets the current device set by hipSetDevice().
//
// Warning: This is a heavyweight operation that affects all contexts on the
// device. All pointers and handles become invalid. Use with caution in
// multi-threaded applications.
//
// Usage pattern:
// ```c
// hipSetDevice(0);
// // ... work with device ...
// hipDeviceReset();  // Clean slate for device 0
// ```
//
// See also: hipSetDevice, hipDeviceSynchronize, hipCtxDestroy.
HIPAPI hipError_t hipDeviceReset(void) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  // Get current context to determine which device to reset.
  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  // Reset the primary context for the current device.
  hipDevice_t current_device = context->device_ordinal;
  iree_hip_clear_per_thread_stream(context);
  hipError_t result = hipDevicePrimaryCtxReset(current_device);

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

//===----------------------------------------------------------------------===//
// Device flags
//===----------------------------------------------------------------------===//

static bool iree_hip_context_flags_are_valid(unsigned int flags);
static iree_hal_streaming_context_flags_t
iree_hal_streaming_hip_context_flags_to_internal(unsigned int hip_flags);
static unsigned int iree_hip_context_flags_from_internal(
    iree_hal_streaming_context_flags_t flags);

// Sets flags for the current device.
//
// Parameters:
//  - flags: [IN] Flags to set for the device. See hipDeviceSchedule* flags.
//
// Returns:
//  - hipSuccess: Flags set successfully.
//  - hipErrorSetOnActiveProcess: Device already has active contexts.
//
// Notes:
// - Must be called before any other HIP call that activates the device.
// - Common flags:
//   - hipDeviceScheduleAuto: Let driver choose scheduling.
//   - hipDeviceScheduleSpin: Busy-wait for synchronization.
//   - hipDeviceScheduleYield: Yield CPU during synchronization.
//   - hipDeviceScheduleBlockingSync: Block thread during synchronization.
//   - hipDeviceLmemResizeToMax: Allocate max local memory for all kernels.
//   - hipDeviceMapHost: Allow mapping of host memory.
//
// See also: hipGetDeviceFlags, hipSetDevice.
HIPAPI hipError_t hipSetDeviceFlags(unsigned int flags) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!iree_hip_context_flags_are_valid(flags)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  // These are caller-selected primary-context flags, not device capabilities.
  // Host-mapping support is reported independently through device properties.
  const iree_hal_streaming_context_flags_t internal_flags =
      iree_hal_streaming_hip_context_flags_to_internal(flags);
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_device_set_primary_context_flags(
          context->device_ordinal, &internal_flags),
      hipErrorInvalidValue);

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets the flags for the current device.
//
// Parameters:
//  - flags: [OUT] Pointer to receive the current device flags.
//
// Returns:
//  - hipSuccess: Flags retrieved successfully.
//  - hipErrorInvalidValue: flags is NULL.
//
// Notes:
// - Returns the flags set by hipSetDeviceFlags() or defaults.
//
// See also: hipSetDeviceFlags, hipGetDevice.
HIPAPI hipError_t hipGetDeviceFlags(unsigned int* flags) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!flags) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_context_flags_t internal_flags = {0};
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_device_primary_context_state(context->device_ordinal,
                                                      &internal_flags, NULL),
      hipErrorInvalidDevice);
  *flags = iree_hip_context_flags_from_internal(internal_flags);

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

//===----------------------------------------------------------------------===//
// Cache configuration (no-ops on AMD devices)
//===----------------------------------------------------------------------===//

// Sets the preferred cache configuration for the current device.
// Note: These hints are ignored on AMD devices per the HIP documentation.
HIPAPI hipError_t hipDeviceSetCacheConfig(hipFuncCache_t cacheConfig) {
  HIP_API_BEGIN();
  hipError_t init_result = iree_hip_ensure_context(NULL);
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }
  if (cacheConfig != hipFuncCachePreferNone &&
      cacheConfig != hipFuncCachePreferShared &&
      cacheConfig != hipFuncCachePreferL1 &&
      cacheConfig != hipFuncCachePreferEqual) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  HIP_RETURN_ERROR(hipSuccess);  // No-op on AMD
}

// Gets the current cache configuration for the current device.
HIPAPI hipError_t hipDeviceGetCacheConfig(hipFuncCache_t* cacheConfig) {
  HIP_API_BEGIN();
  hipError_t init_result = iree_hip_ensure_context(NULL);
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }
  if (!cacheConfig) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *cacheConfig = hipFuncCachePreferNone;
  HIP_RETURN_ERROR(hipSuccess);
}

// Sets the shared memory configuration for the current device.
HIPAPI hipError_t hipDeviceSetSharedMemConfig(hipSharedMemConfig config) {
  HIP_API_BEGIN();
  hipError_t init_result = iree_hip_ensure_context(NULL);
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }
  if (config != hipSharedMemBankSizeDefault &&
      config != hipSharedMemBankSizeFourByte &&
      config != hipSharedMemBankSizeEightByte) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  HIP_RETURN_ERROR(hipSuccess);  // No-op on AMD
}

// Gets the shared memory configuration for the current device.
HIPAPI hipError_t hipDeviceGetSharedMemConfig(hipSharedMemConfig* config) {
  HIP_API_BEGIN();
  hipError_t init_result = iree_hip_ensure_context(NULL);
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }
  if (!config) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *config = hipSharedMemBankSizeFourByte;
  HIP_RETURN_ERROR(hipSuccess);
}

//===----------------------------------------------------------------------===//
// Primary context
//===----------------------------------------------------------------------===//

// Retains the primary context for a device.
//
// Parameters:
//  - pctx: [OUT] Pointer to receive the primary context handle.
//  - dev: [IN] Device handle.
//
// Returns:
//  - hipSuccess: Primary context retained successfully.
//  - hipErrorInvalidValue: pctx is NULL.
//  - hipErrorInvalidDevice: Invalid device handle.
//  - hipErrorOutOfMemory: Insufficient memory to create context.
//
// Synchronization: This operation is synchronous.
//
// Primary context behavior:
// - Creates primary context if it doesn't exist.
// - Increments reference count if it already exists.
// - Primary context is shared by all threads.
// - More lightweight than hipCtxCreate contexts.
// - Automatically created when needed by runtime API.
//
// Multi-GPU: Each device has its own primary context.
//
// Warning: Must balance with hipDevicePrimaryCtxRelease().
//
// See also: hipDevicePrimaryCtxRelease, hipDevicePrimaryCtxSetFlags,
//           hipCtxCreate.
HIPAPI hipError_t hipDevicePrimaryCtxRetain(hipCtx_t* pctx, hipDevice_t dev) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!pctx) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure HIP runtime is initialized (but don't create context yet).
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_device_t* device = iree_hal_streaming_device_entry(dev);
  if (!device) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  // Retain the primary context, creating it if necessary.
  iree_hal_streaming_context_t* primary_context = NULL;
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_device_retain_primary_context(device,
                                                       &primary_context),
      hipErrorOutOfMemory);

  *pctx = (hipCtx_t)primary_context;
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Releases the primary context for a device.
//
// Parameters:
//  - dev: [IN] Device handle.
//
// Returns:
//  - hipSuccess: Primary context released successfully.
//  - hipErrorInvalidDevice: Invalid device handle.
//
// Synchronization: This operation is synchronous.
//
// Primary context behavior:
// - Decrements reference count.
// - Destroys context when reference count reaches zero.
// - All resources in the context are released.
// - Subsequent API calls may recreate the context.
//
// Multi-GPU: Only affects the specified device's primary context.
//
// Warning: Must balance with hipDevicePrimaryCtxRetain().
//
// See also: hipDevicePrimaryCtxRetain, hipDevicePrimaryCtxReset.
HIPAPI hipError_t hipDevicePrimaryCtxRelease(hipDevice_t dev) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  // Ensure HIP is initialized.
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_device_t* device = iree_hal_streaming_device_entry(dev);
  if (!device) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  // Release the primary context (destroys when ref count reaches 0).
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_streaming_device_release_primary_context(device),
      hipErrorInvalidContext);

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Sets flags for the primary context.
//
// Parameters:
//  - dev: [IN] Device handle.
//  - flags: [IN] Context flags (hipCtxSchedAuto, hipCtxSchedSpin,
//                hipCtxSchedYield, hipCtxSchedBlockingSync, etc.).
//
// Returns:
//  - hipSuccess: Flags set successfully.
//  - hipErrorInvalidDevice: Invalid device handle.
//  - hipErrorInvalidValue: Invalid flags.
//  - hipErrorContextAlreadyInUse: Primary context already active.
//
// Synchronization: This operation is synchronous.
//
// Flag behavior:
// - Must be called before primary context is created.
// - Cannot change flags after context is active.
// - Affects scheduling behavior and resource allocation.
//
// Scheduling flags:
// - hipCtxSchedAuto: Automatic scheduling.
// - hipCtxSchedSpin: Spin-wait (low latency, high CPU).
// - hipCtxSchedYield: Yield CPU (higher latency, low CPU).
// - hipCtxSchedBlockingSync: Block on synchronization.
//
// Multi-GPU: Each device's primary context has independent flags.
//
// See also: hipDevicePrimaryCtxGetState, hipDevicePrimaryCtxRetain.
HIPAPI hipError_t hipDevicePrimaryCtxSetFlags(hipDevice_t dev,
                                              unsigned int flags) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_streaming_device_t* device = iree_hal_streaming_device_entry(dev);
  if (!device) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  if (!iree_hip_context_flags_are_valid(flags)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  const iree_hal_streaming_context_flags_t internal_flags =
      iree_hal_streaming_hip_context_flags_to_internal(flags);

  // Set the primary context flags.
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_device_set_primary_context_flags(dev, &internal_flags),
      hipErrorInvalidValue);

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets the state of the primary context.
//
// Parameters:
//  - dev: [IN] Device handle.
//  - flags: [OUT] Pointer to receive context flags (can be NULL).
//  - active: [OUT] Pointer to receive active state (can be NULL).
//
// Returns:
//  - hipSuccess: State retrieved successfully.
//  - hipErrorInvalidDevice: Invalid device handle.
//
// Synchronization: This operation is synchronous.
//
// State information:
// - flags: Current context creation flags.
// - active: 1 if context is active, 0 if inactive.
// - Context is active while the device owns a live primary context.
//
// Multi-GPU: Queries state of specified device's primary context.
//
// Usage pattern:
// ```c
// unsigned int flags;
// int active;
// hipDevicePrimaryCtxGetState(device, &flags, &active);
// if (active) {
//   printf("Primary context is active\n");
// }
// ```
//
// See also: hipDevicePrimaryCtxSetFlags, hipDevicePrimaryCtxRetain.
HIPAPI hipError_t hipDevicePrimaryCtxGetState(hipDevice_t dev,
                                              unsigned int* flags,
                                              int* active) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_streaming_device_t* device = iree_hal_streaming_device_entry(dev);
  if (!device) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  // Get the primary context state.
  iree_hal_streaming_context_flags_t internal_flags = {0};
  bool is_active = false;
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_device_primary_context_state(dev, &internal_flags,
                                                      &is_active),
      hipErrorInvalidDevice);

  if (flags) {
    *flags = iree_hip_context_flags_from_internal(internal_flags);
  }

  if (active) {
    *active = is_active ? 1 : 0;
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Resets the primary context for a device.
//
// Parameters:
//  - dev: [IN] Device handle.
//
// Returns:
//  - hipSuccess: Primary context reset successfully.
//  - hipErrorInvalidDevice: Invalid device handle.
//
// Synchronization: This operation is synchronous. Waits for all operations
// to complete.
//
// Reset behavior:
// - Destroys the primary context regardless of reference count.
// - All resources in the context are released.
// - All allocations are freed.
// - All streams and events are destroyed.
// - Context will be recreated on next use.
//
// Multi-GPU: Only affects the specified device's primary context.
//
// Warning: This is a heavyweight operation that affects all users of the
// primary context. Use with caution in multi-threaded applications.
//
// See also: hipDeviceReset, hipDevicePrimaryCtxRelease, hipCtxDestroy.
HIPAPI hipError_t hipDevicePrimaryCtxReset(hipDevice_t dev) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  // Ensure HIP is initialized.
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  // Validate device.
  iree_hal_streaming_device_registry_t* device_registry =
      iree_hal_streaming_device_registry();
  if (dev < 0 || !device_registry ||
      dev >= (int)device_registry->device_count) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  iree_hal_streaming_device_t* device = iree_hal_streaming_device_entry(dev);
  if (!device) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  hipError_t execution_context_result =
      iree_hip_execution_context_reset_device(dev);
  if (execution_context_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(execution_context_result);
  }

  // Reset the primary context by:
  // 1. Waiting for all operations to complete (if it exists)
  // 2. Releasing the current context
  // 3. The context will be recreated lazily on next access

  if (device->primary_context) {
    // Wait for all operations on the context to complete.
    iree_status_t status = iree_hal_streaming_context_wait_idle(
        device->primary_context, iree_infinite_timeout());
    if (!iree_status_is_ok(status)) {
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(
          iree_status_to_fixed_hip_result(status, hipErrorUnknown));
    }

    // Clear current context if it was the primary context (before release).
    iree_hal_streaming_context_t* current_context =
        iree_hal_streaming_context_current();
    if (current_context == device->primary_context) {
      iree_hal_streaming_context_clear_current();
    }

    // All allocations are released with the context — reset free memory.
    iree_atomic_store(&device->free_memory, device->total_memory,
                      iree_memory_order_relaxed);

    // Lock to ensure thread safety during reset.
    iree_slim_mutex_lock(&device->primary_context_mutex);

    // Release the old context.
    iree_hal_streaming_context_release(device->primary_context);
    device->primary_context = NULL;

    // Reset reference count to 0.
    device->primary_context_ref_count = 0;

    // Also clear memory pools.
    iree_hal_streaming_mem_pool_release(device->current_mem_pool);
    device->current_mem_pool = NULL;
    iree_hal_streaming_mem_pool_release(device->default_mem_pool);
    device->default_mem_pool = NULL;

    iree_slim_mutex_unlock(&device->primary_context_mutex);
  }

  const iree_hal_streaming_context_flags_t default_flags = {
      .scheduling_mode = IREE_HAL_STREAMING_SCHEDULING_MODE_AUTO,
      .map_host_memory = false,
      .resize_local_mem_to_max = false,
  };
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_device_set_primary_context_flags(dev, &default_flags),
      hipErrorInvalidDevice);

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

//===----------------------------------------------------------------------===//
// Context management
//===----------------------------------------------------------------------===//

// Helper function to convert HIP context flags to internal flags.
static bool iree_hip_context_flags_are_valid(unsigned int flags) {
  const unsigned int known_flags =
      hipDeviceScheduleMask | hipDeviceMapHost | hipDeviceLmemResizeToMax;
  if ((flags & ~known_flags) != 0) {
    return false;
  }
  switch (flags & hipDeviceScheduleMask) {
    case hipDeviceScheduleAuto:
    case hipDeviceScheduleSpin:
    case hipDeviceScheduleYield:
    case hipDeviceScheduleBlockingSync:
      return true;
    default:
      return false;
  }
}

static iree_hal_streaming_context_flags_t
iree_hal_streaming_hip_context_flags_to_internal(unsigned int hip_flags) {
  iree_hal_streaming_context_flags_t flags = {0};

  // Convert scheduling flags.
  int sched_flags = hip_flags & hipDeviceScheduleMask;
  switch (sched_flags) {
    case hipDeviceScheduleSpin:
      flags.scheduling_mode = IREE_HAL_STREAMING_SCHEDULING_MODE_SPIN;
      break;
    case hipDeviceScheduleYield:
      flags.scheduling_mode = IREE_HAL_STREAMING_SCHEDULING_MODE_YIELD;
      break;
    case hipDeviceScheduleBlockingSync:
      flags.scheduling_mode = IREE_HAL_STREAMING_SCHEDULING_MODE_BLOCKING_SYNC;
      break;
    default:
      flags.scheduling_mode = IREE_HAL_STREAMING_SCHEDULING_MODE_AUTO;
      break;
  }

  // Convert other flags.
  if (hip_flags & hipDeviceMapHost) {
    flags.map_host_memory = true;
  }
  if (hip_flags & hipDeviceLmemResizeToMax) {
    flags.resize_local_mem_to_max = true;
  }

  return flags;
}

static unsigned int iree_hip_context_flags_from_internal(
    iree_hal_streaming_context_flags_t flags) {
  unsigned int hip_flags = 0;
  switch (flags.scheduling_mode) {
    case IREE_HAL_STREAMING_SCHEDULING_MODE_AUTO:
      hip_flags = hipDeviceScheduleAuto;
      break;
    case IREE_HAL_STREAMING_SCHEDULING_MODE_SPIN:
      hip_flags = hipDeviceScheduleSpin;
      break;
    case IREE_HAL_STREAMING_SCHEDULING_MODE_YIELD:
      hip_flags = hipDeviceScheduleYield;
      break;
    case IREE_HAL_STREAMING_SCHEDULING_MODE_BLOCKING_SYNC:
      hip_flags = hipDeviceScheduleBlockingSync;
      break;
  }
  return hip_flags;
}

// Creates a new HIP context for a device.
//
// Parameters:
//  - pctx: [OUT] Pointer to receive the created context handle.
//  - flags: [IN] Context creation flags (hipCtxSchedAuto, hipCtxSchedSpin,
//                hipCtxSchedYield, hipCtxSchedBlockingSync, hipCtxMapHost,
//                hipCtxLmemResizeToMax).
//  - dev: [IN] Device handle for which to create the context.
//
// Returns:
//  - hipSuccess: Context created successfully.
//  - hipErrorInvalidValue: pctx is NULL or invalid flags.
//  - hipErrorInvalidDevice: Invalid device handle.
//  - hipErrorOutOfMemory: Insufficient memory to create context.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//  - hipErrorUnknown: Internal error during context creation.
//
// Synchronization: This operation is synchronous.
//
// Context behavior:
// - Creates a new context and makes it current for this thread.
// - Each context maintains its own address space and resources.
// - Multiple contexts can exist per device.
// - Context must be destroyed with hipCtxDestroy().
//
// Scheduling flags:
// - hipCtxSchedAuto: Automatic scheduling (default).
// - hipCtxSchedSpin: Spin-wait for synchronization (low latency).
// - hipCtxSchedYield: Yield CPU for synchronization (low CPU usage).
// - hipCtxSchedBlockingSync: Block on synchronization.
//
// Multi-GPU: Each device can have multiple contexts.
//
// Warning: Creating multiple contexts per device may impact performance.
//
// See also: hipCtxDestroy, hipCtxPushCurrent, hipCtxPopCurrent,
//           hipCtxSetCurrent.
HIPAPI hipError_t hipCtxCreate(hipCtx_t* pctx, unsigned int flags,
                               hipDevice_t dev) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!pctx) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure HIP is initialized.
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_device_t* device = iree_hal_streaming_device_entry(dev);
  if (!device) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  // Create a new context for the device.
  iree_hal_streaming_context_t* context = NULL;
  // Get the host allocator from the device registry.
  iree_hal_streaming_device_registry_t* device_registry =
      iree_hal_streaming_device_registry();
  if (!device_registry) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorNotInitialized);
  }

  iree_status_t status = iree_hal_streaming_context_create(
      device, iree_hal_streaming_hip_context_flags_to_internal(flags),
      device_registry->host_allocator, &context);
  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_device_ensure_default_mem_pool(device);
  }

  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_context_set_current(context);
  }
  if (iree_status_is_ok(status)) {
    *pctx = (hipCtx_t)context;
  } else {
    iree_hal_streaming_unregister_context(context);
    iree_hal_streaming_context_release(context);
  }

  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Destroys a HIP context.
//
// Parameters:
//  - ctx: [IN] Context handle to destroy.
//
// Returns:
//  - hipSuccess: Context destroyed successfully.
//  - hipErrorInvalidValue: ctx is NULL.
//  - hipErrorInvalidContext: Invalid context handle.
//  - hipErrorContextIsDestroyed: Context already destroyed.
//
// Synchronization: This operation is synchronous. Waits for all operations
// in the context to complete before destroying.
//
// Context behavior:
// - All resources associated with the context are released.
// - If context is current, it is popped from the stack.
// - All memory allocations in the context are freed.
// - All streams and events in the context are destroyed.
// - Using a destroyed context results in undefined behavior.
//
// Multi-GPU: Only affects the specified context on its device.
//
// Warning: Ensure all operations using this context have completed.
// Destroying a context with active operations may cause errors.
//
// See also: hipCtxCreate, hipCtxPushCurrent, hipCtxPopCurrent.
HIPAPI hipError_t hipCtxDestroy(hipCtx_t ctx) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!ctx) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Check if this is the current context.
  // If so, clear it from TLS to avoid a dangling reference.
  if (ctx == (hipCtx_t)iree_hal_streaming_context_current()) {
    // This will release the TLS reference.
    iree_hal_streaming_context_clear_current();
  }

  // Remove global cleanup ownership before releasing the public handle. Any
  // in-flight operation or other thread retaining the context keeps it alive,
  // but a context with no such users is destroyed by this call rather than
  // lingering until process-wide deinitialization.
  iree_hal_streaming_unregister_context((iree_hal_streaming_context_t*)ctx);
  iree_hal_streaming_context_release((iree_hal_streaming_context_t*)ctx);

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Pushes a context onto the current thread's context stack.
//
// Parameters:
//  - ctx: [IN] Context to push (becomes current context).
//
// Returns:
//  - hipSuccess: Context pushed successfully.
//  - hipErrorInvalidValue: ctx is NULL.
//  - hipErrorInvalidContext: Invalid context handle.
//  - hipErrorContextIsDestroyed: Context has been destroyed.
//
// Synchronization: This operation is synchronous.
//
// Context stack behavior:
// - Pushes context onto the thread's context stack.
// - The pushed context becomes the current context.
// - Previous current context remains on the stack.
// - Must be balanced with hipCtxPopCurrent().
// - Stack depth is implementation-defined.
//
// Multi-GPU: Can push contexts from different devices onto the same stack.
//
// Usage pattern:
// ```c
// hipCtxPushCurrent(ctx1);  // ctx1 is now current
// // Operations use ctx1
// hipCtxPopCurrent(&old);    // Restore previous context
// ```
//
// Warning: Unbalanced push/pop operations can cause resource leaks.
//
// See also: hipCtxPopCurrent, hipCtxCreate, hipCtxSetCurrent,
//           hipCtxGetCurrent.
HIPAPI hipError_t hipCtxPushCurrent(hipCtx_t ctx) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!ctx) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_status_t status =
      iree_hal_streaming_context_push((iree_hal_streaming_context_t*)ctx);
  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Pops a context from the current thread's context stack.
//
// Parameters:
//  - pctx: [OUT] Pointer to receive the popped context (can be NULL).
//
// Returns:
//  - hipSuccess: Context popped successfully.
//  - hipErrorInvalidContext: Context stack is empty.
//  - hipErrorContextIsDestroyed: Current context has been destroyed.
//
// Synchronization: This operation is synchronous.
//
// Context stack behavior:
// - Removes the current context from the stack.
// - Previous context on the stack becomes current.
// - If pctx is not NULL, receives the popped context.
// - If stack becomes empty, no context is current.
// - Must balance with hipCtxPushCurrent() calls.
//
// Multi-GPU: Restores the previous context which may be on a different
// device.
//
// Usage pattern:
// ```c
// hipCtx_t old;
// hipCtxPushCurrent(newCtx);
// // Work with newCtx
// hipCtxPopCurrent(&old);  // old == newCtx
// ```
//
// Warning: Popping from an empty stack is an error.
//
// See also: hipCtxPushCurrent, hipCtxGetCurrent, hipCtxSetCurrent.
HIPAPI hipError_t hipCtxPopCurrent(hipCtx_t* pctx) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_streaming_context_t* context = NULL;
  iree_status_t status = iree_hal_streaming_context_pop(&context);
  if (iree_status_is_ok(status) && pctx) {
    *pctx = (hipCtx_t)context;
  }
  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Gets the current context for the calling thread.
//
// Parameters:
//  - pctx: [OUT] Pointer to receive the current context handle.
//
// Returns:
//  - hipSuccess: Current context retrieved successfully.
//  - hipErrorInvalidValue: pctx is NULL.
//
// Synchronization: This operation is synchronous.
//
// Context behavior:
// - Returns the context at the top of the thread's context stack.
// - Returns NULL if no context is current.
// - Does not modify the context stack.
// - Returned context remains current.
//
// Multi-GPU: Returns the current context regardless of which device it
// belongs to.
//
// Usage pattern:
// ```c
// hipCtx_t current;
// hipCtxGetCurrent(&current);
// if (current) {
//   // Context is active
// }
// ```
//
// See also: hipCtxSetCurrent, hipCtxPushCurrent, hipGetDevice.
HIPAPI hipError_t hipCtxGetCurrent(hipCtx_t* pctx) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!pctx) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  // Do NOT implicitly initialize here - just return what's current.
  // hipCtxGetCurrent should return NULL if no context is set.
  iree_hal_streaming_context_t* context = iree_hal_streaming_context_current();
  *pctx = (hipCtx_t)context;
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Sets the current context for the calling thread.
//
// Parameters:
//  - ctx: [IN] Context to make current (NULL to clear current context).
//
// Returns:
//  - hipSuccess: Context set successfully.
//  - hipErrorInvalidContext: Invalid context handle.
//  - hipErrorContextIsDestroyed: Context has been destroyed.
//
// Synchronization: This operation is synchronous.
//
// Context behavior:
// - Replaces the current context without modifying the stack.
// - If ctx is NULL, clears the current context.
// - Does not push or pop the context stack.
// - Previous current context is not retained.
//
// Multi-GPU: Can set a context from any device as current.
//
// Warning: This can leave the context stack in an inconsistent state if
// used with push/pop operations. Prefer push/pop for nested context
// management.
//
// See also: hipCtxGetCurrent, hipCtxPushCurrent, hipCtxPopCurrent.
HIPAPI hipError_t hipCtxSetCurrent(hipCtx_t ctx) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_status_t status = iree_hal_streaming_context_set_current(
      (iree_hal_streaming_context_t*)ctx);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(iree_status_to_hip_result(status));
}

// Gets the device associated with the current context.
//
// Parameters:
//  - device: [OUT] Pointer to receive the device handle.
//
// Returns:
//  - hipSuccess: Device retrieved successfully.
//  - hipErrorInvalidValue: device is NULL.
//  - hipErrorInvalidContext: No current context.
//  - hipErrorContextIsDestroyed: Current context has been destroyed.
//
// Synchronization: This operation is synchronous.
//
// Context behavior:
// - Returns the device that owns the current context.
// - Works with both primary and created contexts.
// - Each context is associated with exactly one device.
//
// Multi-GPU: Returns the device for the current context, which may be
// different from the current device set by hipSetDevice().
//
// See also: hipCtxGetCurrent, hipGetDevice, hipCtxCreate.
HIPAPI hipError_t hipCtxGetDevice(hipDevice_t* device) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!device) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  *device = (hipDevice_t)context->device_ordinal;
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Synchronizes all operations in the current context.
//
// Parameters: None.
//
// Returns:
//  - hipSuccess: All operations completed successfully.
//  - hipErrorInvalidContext: No current context.
//  - hipErrorLaunchFailure: A kernel launch failed.
//  - hipErrorIllegalAddress: Invalid memory access occurred.
//
// Synchronization: This operation blocks until all previously enqueued
// operations in the current context have completed.
//
// Context behavior:
// - Waits for all streams in the current context.
// - Waits for all kernels, copies, and events.
// - More comprehensive than hipStreamSynchronize().
// - Does not affect other contexts.
//
// Multi-GPU: Only synchronizes the current context, not other contexts
// on the same or different devices.
//
// Performance note: Use stream-specific synchronization when possible.
//
// See also: hipDeviceSynchronize, hipStreamSynchronize, hipEventSynchronize.
HIPAPI hipError_t hipCtxSynchronize(void) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_status_t status = iree_hal_streaming_context_synchronize(context);
  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Enables peer access from current context to peer context.
//
// Parameters:
//  - peerContext: [IN] Peer context to enable access to.
//  - flags: [IN] Reserved for future use (must be 0).
//
// Returns:
//  - hipSuccess: Peer access enabled successfully.
//  - hipErrorInvalidValue: peerContext is NULL or invalid flags.
//  - hipErrorInvalidContext: No current context.
//  - hipErrorPeerAccessAlreadyEnabled: Access already enabled.
//  - hipErrorPeerAccessUnsupported: Devices cannot access each other.
//  - hipErrorInvalidDevice: Contexts on same device.
//
// Synchronization: This operation is synchronous.
//
// Peer access behavior:
// - Enables current context to access memory in peer context.
// - Access is unidirectional (must enable separately for bidirectional).
// - Contexts must be on different devices.
// - Devices must support P2P access.
// - Remains enabled until explicitly disabled.
//
// Multi-GPU:
// - Enables direct GPU-to-GPU memory access.
// - Avoids staging through host memory.
// - Improves performance for multi-GPU applications.
//
// See also: hipCtxDisablePeerAccess, hipDeviceCanAccessPeer,
//           hipDeviceEnablePeerAccess.
HIPAPI hipError_t hipCtxEnablePeerAccess(hipCtx_t peerContext,
                                         unsigned int flags) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!peerContext) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_status_t status = iree_hal_streaming_context_enable_peer_access(
      context, (iree_hal_streaming_context_t*)peerContext);

  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Disables peer access from current context to peer context.
//
// Parameters:
//  - peerContext: [IN] Peer context to disable access to.
//
// Returns:
//  - hipSuccess: Peer access disabled successfully.
//  - hipErrorInvalidValue: peerContext is NULL.
//  - hipErrorInvalidContext: No current context.
//  - hipErrorPeerAccessNotEnabled: Peer access was not enabled.
//
// Synchronization: This operation is synchronous. Waits for all peer
// operations to complete.
//
// Peer access behavior:
// - Disables current context's access to peer context memory.
// - Only affects current context's access (unidirectional).
// - Subsequent peer operations will fail.
// - All ongoing peer operations complete before disabling.
//
// Multi-GPU:
// - Returns to staged copy behavior through host memory.
// - May reduce performance for multi-GPU operations.
//
// Warning: Ensure no kernels are actively using peer memory.
//
// See also: hipCtxEnablePeerAccess, hipDeviceDisablePeerAccess.
HIPAPI hipError_t hipCtxDisablePeerAccess(hipCtx_t peerContext) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!peerContext) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_status_t status = iree_hal_streaming_context_disable_peer_access(
      context, (iree_hal_streaming_context_t*)peerContext);

  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Gets resource limits for the current device.
//
// Parameters:
//  - pValue: [OUT] Pointer to receive the limit value.
//  - limit: [IN] Limit to query (hipLimitStackSize, hipLimitPrintfFifoSize,
//                hipLimitMallocHeapSize, hipLimitDevRuntimeSyncDepth,
//                hipLimitDevRuntimePendingLaunchCount,
//                hipLimitMaxL2FetchGranularity, hipLimitPersistingL2CacheSize).
//
// Returns:
//  - hipSuccess: Limit retrieved successfully.
//  - hipErrorInvalidValue: pValue is NULL or invalid limit.
//  - hipErrorInvalidContext: No current context.
//  - hipErrorUnsupportedLimit: Limit not supported on this device.
//
// Synchronization: This operation is synchronous.
//
// Common limits:
// - hipLimitStackSize: Stack size per thread in bytes.
// - hipLimitPrintfFifoSize: Size of printf FIFO in bytes.
// - hipLimitMallocHeapSize: Size of device malloc heap in bytes.
// - hipLimitDevRuntimeSyncDepth: Maximum nesting depth of sync operations.
// - hipLimitDevRuntimePendingLaunchCount: Maximum pending launches.
// - hipLimitMaxL2FetchGranularity: L2 cache fetch granularity.
// - hipLimitPersistingL2CacheSize: Persisting L2 cache size.
//
// Multi-GPU: Limits are per-device and context-specific.
//
// See also: hipDeviceSetLimit, hipDeviceGetAttribute.
HIPAPI hipError_t hipDeviceGetLimit(size_t* pValue, hipLimit_t limit) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  if (!pValue) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if ((int)limit < (int)hipLimitStackSize || limit >= hipLimitRange) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  const iree_hal_streaming_context_limit_t internal_limit =
      iree_hip_limit_to_internal(limit);
  if (internal_limit == (iree_hal_streaming_context_limit_t)-1) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorUnsupportedLimit);
  }

  // Get the limit value using internal API.
  iree_status_t status =
      iree_hal_streaming_context_limit(context, internal_limit, pValue);

  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Sets resource limits for the current device.
//
// Parameters:
//  - limit: [IN] Limit to set (hipLimitStackSize, hipLimitPrintfFifoSize,
//                hipLimitMallocHeapSize, etc.).
//  - value: [IN] New limit value in bytes.
//
// Returns:
//  - hipSuccess: Limit set successfully.
//  - hipErrorInvalidValue: Invalid limit or value.
//  - hipErrorInvalidContext: No current context.
//  - hipErrorUnsupportedLimit: Limit not supported or read-only.
//  - hipErrorMemoryAllocation: Insufficient memory for new limit.
//
// Synchronization: This operation is synchronous.
//
// Limit behavior:
// - Changes take effect for subsequent kernel launches.
// - Does not affect currently running kernels.
// - Some limits may require context reset to take effect.
// - Setting to 0 may restore default value.
//
// Multi-GPU: Limits are per-device and context-specific.
//
// Warning: Increasing limits may reduce available memory for allocations.
// Setting limits too low may cause kernel launch failures.
//
// See also: hipDeviceGetLimit, hipFuncSetAttribute.
HIPAPI hipError_t hipDeviceSetLimit(hipLimit_t limit, size_t value) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  if ((int)limit < (int)hipLimitStackSize || limit >= hipLimitRange) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  const iree_hal_streaming_context_limit_t internal_limit =
      iree_hip_limit_to_internal(limit);
  if (internal_limit == (iree_hal_streaming_context_limit_t)-1) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorUnsupportedLimit);
  }

  // Set the limit value using internal API.
  iree_status_t status =
      iree_hal_streaming_context_set_limit(context, internal_limit, value);

  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

//===----------------------------------------------------------------------===//
// Memory management
//===----------------------------------------------------------------------===//

// Gets the amount of free and total device memory.
//
// Parameters:
//  - free: [OUT] Pointer to receive free memory in bytes (can be NULL).
//  - total: [OUT] Pointer to receive total memory in bytes (can be NULL).
//
// Returns:
//  - hipSuccess: Memory info retrieved successfully.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorInvalidDevice: Current device is invalid.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous.
//
// Memory info behavior:
// - Free memory is currently available for allocation.
// - Total memory is the total device memory capacity.
// - Values may change between calls due to other allocations.
// - Does not include host memory.
//
// Multi-GPU: Returns memory info for the current device.
//
// Usage pattern:
// ```c
// size_t free_mem, total_mem;
// hipMemGetInfo(&free_mem, &total_mem);
// printf("GPU memory: %zu/%zu bytes free\n", free_mem, total_mem);
// ```
//
// Note: Free memory may be fragmented; large allocations may fail even if
// total free memory exceeds the requested size.
//
// See also: hipDeviceTotalMem, hipMalloc, hipSetDevice.
HIPAPI hipError_t hipMemGetInfo(size_t* free, size_t* total) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_device_size_t free_memory = 0;
  iree_device_size_t total_memory = 0;
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_device_memory_info(context->device_ordinal,
                                            &free_memory, &total_memory),
      hipErrorInvalidDevice);

  if (free) {
    *free = (size_t)free_memory;
  }
  if (total) {
    *total = (size_t)total_memory;
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

static hipError_t iree_hip_current_mem_pool(
    iree_hal_streaming_context_t* context,
    iree_hal_streaming_mem_pool_t** out_pool) {
  if (!context || !context->device_entry) {
    return hipErrorInvalidDevice;
  }
  iree_hal_streaming_mem_pool_t* pool =
      iree_hal_streaming_device_retain_mem_pool(context->device_entry);
  if (!pool) {
    return hipErrorInvalidDevice;
  }
  *out_pool = pool;
  return hipSuccess;
}

static hipError_t iree_hip_context_total_memory_from_spec(
    iree_hal_streaming_context_t* context, bool* out_known,
    iree_device_size_t* out_total) {
  if (!context || !out_known || !out_total) {
    return hipErrorInvalidDevice;
  }
  *out_known = false;
  *out_total = 0;

  iree_hal_device_t* hal_device =
      hrx_device_hal(iree_hip_hrx_device_from_context(context));
  if (!hal_device) {
    return hipErrorInvalidDevice;
  }

  iree_hal_device_observation_t observation;
  iree_hal_device_observation_initialize(
      IREE_HAL_DEVICE_OBSERVATION_FLAG_MEMORY, &observation);
  iree_status_t status =
      iree_hal_device_observation_populate_memory_total_from_spec(
          iree_hal_device_spec(hal_device), &observation);
  if (!iree_status_is_ok(status)) {
    return iree_status_to_hip_result(status);
  }
  if (iree_all_bits_set(observation.memory.flags,
                        IREE_HAL_DEVICE_MEMORY_OBSERVATION_FLAG_TOTAL_BYTES)) {
    *out_known = true;
    *out_total = observation.memory.total_bytes;
  }
  return hipSuccess;
}

static hipError_t iree_hip_malloc_from_pool(
    iree_hal_streaming_context_t* context, iree_hal_streaming_mem_pool_t* pool,
    size_t size, iree_hal_streaming_stream_t* stream, void** out_ptr) {
  if (!pool) {
    return hipErrorInvalidValue;
  }

  // Reject absurdly large sizes that can't possibly succeed.
  {
    bool total_memory_known = false;
    iree_device_size_t total_memory = 0;
    hipError_t query_result = iree_hip_context_total_memory_from_spec(
        context, &total_memory_known, &total_memory);
    if (query_result != hipSuccess) {
      return query_result;
    }
    if (size > (size_t)IREE_DEVICE_SIZE_MAX ||
        (total_memory_known && (iree_device_size_t)size > total_memory)) {
      return hipErrorOutOfMemory;
    }
  }

  iree_hal_streaming_buffer_t* buffer = NULL;
  const size_t allocation_size = iree_max(size, (size_t)8);
  iree_status_t status =
      stream ? iree_hal_streaming_memory_allocate_device_from_pool_async(
                   context, pool, allocation_size, /*flags=*/0, stream, &buffer)
             : iree_hal_streaming_memory_allocate_device_from_pool(
                   context, pool, allocation_size, /*flags=*/0, &buffer);
  if (!iree_status_is_ok(status)) {
    return iree_status_to_hip_result(status);
  }
  buffer->logical_size = (iree_device_size_t)size;
  *out_ptr = (void*)buffer->device_ptr;
  return hipSuccess;
}

enum {
  IREE_HIP_MANAGED_PAGE_SIZE = 4096,
  IREE_HIP_MANAGED_CPU_ACCESS_BIT = 63,
};

static hipError_t iree_hip_validate_managed_location(int device,
                                                     bool allow_cpu) {
  if (device == hipCpuDeviceId) {
    return allow_cpu ? hipSuccess : hipErrorInvalidDevice;
  }
  if (device < 0 || device >= IREE_HIP_MANAGED_CPU_ACCESS_BIT) {
    return hipErrorInvalidDevice;
  }
  return iree_hal_streaming_device_entry(device) ? hipSuccess
                                                 : hipErrorInvalidDevice;
}

static uint64_t iree_hip_managed_location_mask(int device) {
  return device == hipCpuDeviceId ? (1ull << IREE_HIP_MANAGED_CPU_ACCESS_BIT)
                                  : (1ull << (uint32_t)device);
}

static bool iree_hip_managed_memory_page_range(
    const iree_hal_streaming_buffer_ref_t* buffer_ref, iree_device_size_t count,
    iree_host_size_t* out_first_page, iree_host_size_t* out_page_count) {
  IREE_ASSERT_ARGUMENT(buffer_ref);
  IREE_ASSERT_ARGUMENT(out_first_page);
  IREE_ASSERT_ARGUMENT(out_page_count);
  *out_first_page = 0;
  *out_page_count = 0;
  if (!buffer_ref->buffer || count == 0 ||
      !buffer_ref->buffer->managed_page_count) {
    return false;
  }
  if (buffer_ref->offset > IREE_DEVICE_SIZE_MAX - count) {
    return false;
  }

  const iree_device_size_t first_offset = buffer_ref->offset;
  const iree_device_size_t end_offset = first_offset + count;
  iree_device_size_t rounded_end = 0;
  if (end_offset > IREE_DEVICE_SIZE_MAX - (IREE_HIP_MANAGED_PAGE_SIZE - 1)) {
    return false;
  }
  rounded_end = end_offset + (IREE_HIP_MANAGED_PAGE_SIZE - 1);

  const iree_host_size_t first_page =
      (iree_host_size_t)(first_offset / IREE_HIP_MANAGED_PAGE_SIZE);
  const iree_host_size_t end_page =
      (iree_host_size_t)(rounded_end / IREE_HIP_MANAGED_PAGE_SIZE);
  if (end_page < first_page ||
      end_page > buffer_ref->buffer->managed_page_count) {
    return false;
  }
  *out_first_page = first_page;
  *out_page_count = end_page - first_page;
  return *out_page_count != 0;
}

static hipError_t iree_hip_lookup_streaming_range_with_owner(
    iree_hal_streaming_context_t* context, const void* dev_ptr, size_t count,
    iree_hal_streaming_context_t** out_owner_context,
    iree_hal_streaming_buffer_ref_t* out_buffer_ref) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT_ARGUMENT(dev_ptr);
  IREE_ASSERT_ARGUMENT(out_owner_context);
  IREE_ASSERT_ARGUMENT(out_buffer_ref);
  *out_owner_context = NULL;
  memset(out_buffer_ref, 0, sizeof(*out_buffer_ref));

  iree_status_t status = iree_hal_streaming_memory_lookup_range(
      context, (iree_hal_streaming_deviceptr_t)(uintptr_t)dev_ptr, count,
      out_buffer_ref);
  if (iree_status_is_ok(status)) {
    iree_hal_streaming_context_retain(context);
    *out_owner_context = context;
    return hipSuccess;
  }
  if (!iree_status_is_ok(status) &&
      iree_status_code(status) == IREE_STATUS_NOT_FOUND) {
    iree_status_ignore(status);
    status = iree_hal_streaming_memory_lookup_range_across_contexts(
        (iree_hal_streaming_deviceptr_t)(uintptr_t)dev_ptr, count,
        out_owner_context, out_buffer_ref);
  }
  if (!iree_status_is_ok(status)) {
    return iree_status_to_fixed_hip_result(status, hipErrorInvalidValue);
  }
  return hipSuccess;
}

static hipError_t iree_hip_lookup_managed_range(
    iree_hal_streaming_context_t* context, const void* dev_ptr, size_t count,
    iree_hal_streaming_context_t** out_owner_context,
    iree_hal_streaming_buffer_ref_t* out_buffer_ref) {
  iree_hal_streaming_context_t* owner_context = NULL;
  iree_hal_streaming_buffer_ref_t buffer_ref = {0};
  hipError_t result = iree_hip_lookup_streaming_range_with_owner(
      context, dev_ptr, count, &owner_context, &buffer_ref);
  if (result != hipSuccess) {
    return result;
  }
  if (buffer_ref.buffer->memory_kind !=
      IREE_HAL_STREAMING_MEMORY_KIND_MANAGED) {
    iree_hal_streaming_context_release(owner_context);
    return hipErrorInvalidValue;
  }
  *out_owner_context = owner_context;
  *out_buffer_ref = buffer_ref;
  return hipSuccess;
}

static hipError_t iree_hip_lookup_advisable_range(
    iree_hal_streaming_context_t* context, const void* dev_ptr, size_t count,
    iree_hal_streaming_context_t** out_owner_context,
    iree_hal_streaming_buffer_ref_t* out_buffer_ref) {
  iree_hal_streaming_context_t* owner_context = NULL;
  iree_hal_streaming_buffer_ref_t buffer_ref = {0};
  hipError_t result = iree_hip_lookup_streaming_range_with_owner(
      context, dev_ptr, count, &owner_context, &buffer_ref);
  if (result != hipSuccess) {
    return result;
  }
  if ((buffer_ref.buffer->memory_kind !=
           IREE_HAL_STREAMING_MEMORY_KIND_MANAGED &&
       !buffer_ref.buffer->imported_host_allocation) ||
      !buffer_ref.buffer->managed_page_count) {
    iree_hal_streaming_context_release(owner_context);
    return hipErrorInvalidValue;
  }
  *out_owner_context = owner_context;
  *out_buffer_ref = buffer_ref;
  return hipSuccess;
}

static uint64_t iree_hip_managed_common_accessed_by_mask(
    const uint64_t* masks, iree_host_size_t first_page,
    iree_host_size_t page_count);

static hipError_t iree_hip_managed_location_to_device(hipMemLocation location,
                                                      int* out_device) {
  IREE_ASSERT_ARGUMENT(out_device);
  *out_device = hipInvalidDeviceId;
  switch (location.type) {
    case hipMemLocationTypeDevice: {
      if (location.id < 0) {
        return hipErrorInvalidValue;
      }
      hipError_t result =
          iree_hip_validate_managed_location(location.id, /*allow_cpu=*/false);
      if (result != hipSuccess) {
        return result;
      }
      *out_device = location.id;
      return hipSuccess;
    }
    case hipMemLocationTypeHost:
    case hipMemLocationTypeHostNumaCurrent:
      *out_device = hipCpuDeviceId;
      return hipSuccess;
    case hipMemLocationTypeHostNuma:
      if (location.id < 0) {
        return hipErrorInvalidValue;
      }
      *out_device = hipCpuDeviceId;
      return hipSuccess;
    case hipMemLocationTypeInvalid:
    default:
      return hipErrorInvalidValue;
  }
}

static hipError_t iree_hip_managed_apply_advice(
    iree_hal_streaming_context_t* context, const void* dev_ptr, size_t count,
    hipMemAdvise_t advice, int device) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT_ARGUMENT(dev_ptr);

  iree_hal_streaming_context_t* owner_context = NULL;
  iree_hal_streaming_buffer_ref_t buffer_ref;
  hipError_t result = iree_hip_lookup_advisable_range(
      context, dev_ptr, count, &owner_context, &buffer_ref);
  if (result != hipSuccess) {
    return result;
  }

  iree_host_size_t first_page = 0;
  iree_host_size_t page_count = 0;
  if (!iree_hip_managed_memory_page_range(
          &buffer_ref, (iree_device_size_t)count, &first_page, &page_count)) {
    iree_hal_streaming_context_release(owner_context);
    return hipErrorInvalidValue;
  }

  switch (advice) {
    case hipMemAdviseSetReadMostly:
    case hipMemAdviseUnsetReadMostly: {
      const bool read_mostly = advice == hipMemAdviseSetReadMostly;
      for (iree_host_size_t i = 0; i < page_count; ++i) {
        buffer_ref.buffer->managed_read_mostly_pages[first_page + i] =
            read_mostly;
      }
      buffer_ref.buffer->read_mostly_hint = read_mostly;
      iree_hal_streaming_context_release(owner_context);
      return hipSuccess;
    }
    case hipMemAdviseSetPreferredLocation:
    case hipMemAdviseUnsetPreferredLocation: {
      result = iree_hip_validate_managed_location(device, /*allow_cpu=*/true);
      if (result != hipSuccess) {
        iree_hal_streaming_context_release(owner_context);
        return result;
      }
      const int32_t location = advice == hipMemAdviseSetPreferredLocation
                                   ? device
                                   : hipInvalidDeviceId;
      for (iree_host_size_t i = 0; i < page_count; ++i) {
        buffer_ref.buffer->managed_preferred_locations[first_page + i] =
            location;
      }
      buffer_ref.buffer->preferred_location = location;
      iree_hal_streaming_context_release(owner_context);
      return hipSuccess;
    }
    case hipMemAdviseSetAccessedBy:
    case hipMemAdviseUnsetAccessedBy: {
      result = iree_hip_validate_managed_location(device, /*allow_cpu=*/true);
      if (result != hipSuccess) {
        iree_hal_streaming_context_release(owner_context);
        return result;
      }
      const uint64_t mask = iree_hip_managed_location_mask(device);
      for (iree_host_size_t i = 0; i < page_count; ++i) {
        uint64_t* page_mask =
            &buffer_ref.buffer
                 ->managed_accessed_by_device_masks[first_page + i];
        if (advice == hipMemAdviseSetAccessedBy) {
          *page_mask |= mask;
        } else {
          *page_mask &= ~mask;
        }
      }
      buffer_ref.buffer->accessed_by_device_mask =
          iree_hip_managed_common_accessed_by_mask(
              buffer_ref.buffer->managed_accessed_by_device_masks, 0,
              buffer_ref.buffer->managed_page_count);
      iree_hal_streaming_context_release(owner_context);
      return hipSuccess;
    }
    case hipMemAdviseSetCoarseGrain:
    case hipMemAdviseUnsetCoarseGrain: {
      const int32_t coherency_mode = advice == hipMemAdviseSetCoarseGrain
                                         ? hipMemRangeCoherencyModeCoarseGrain
                                         : hipMemRangeCoherencyModeFineGrain;
      for (iree_host_size_t i = 0; i < page_count; ++i) {
        buffer_ref.buffer->managed_coherency_modes[first_page + i] =
            coherency_mode;
      }
      buffer_ref.buffer->coherency_mode = coherency_mode;
      iree_hal_streaming_context_release(owner_context);
      return hipSuccess;
    }
    default:
      iree_hal_streaming_context_release(owner_context);
      return hipErrorInvalidValue;
  }
}

static hipError_t iree_hip_managed_record_prefetch(
    iree_hal_streaming_context_t* context, const void* dev_ptr, size_t count,
    int device) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT_ARGUMENT(dev_ptr);

  hipError_t result =
      iree_hip_validate_managed_location(device, /*allow_cpu=*/true);
  if (result != hipSuccess) {
    return result;
  }

  iree_hal_streaming_context_t* owner_context = NULL;
  iree_hal_streaming_buffer_ref_t buffer_ref;
  result = iree_hip_lookup_managed_range(context, dev_ptr, count,
                                         &owner_context, &buffer_ref);
  if (result != hipSuccess) {
    return result;
  }

  iree_host_size_t first_page = 0;
  iree_host_size_t page_count = 0;
  if (!iree_hip_managed_memory_page_range(
          &buffer_ref, (iree_device_size_t)count, &first_page, &page_count)) {
    iree_hal_streaming_context_release(owner_context);
    return hipErrorInvalidValue;
  }
  for (iree_host_size_t i = 0; i < page_count; ++i) {
    buffer_ref.buffer->managed_last_prefetch_locations[first_page + i] = device;
  }
  buffer_ref.buffer->last_prefetch_location = device;
  iree_hal_streaming_context_release(owner_context);
  return hipSuccess;
}

static int32_t iree_hip_managed_uniform_location(const int32_t* locations,
                                                 iree_host_size_t first_page,
                                                 iree_host_size_t page_count) {
  int32_t location = locations[first_page];
  for (iree_host_size_t i = 1; i < page_count; ++i) {
    if (locations[first_page + i] != location) {
      return hipInvalidDeviceId;
    }
  }
  return location;
}

static int32_t iree_hip_managed_uniform_coherency_mode(
    const int32_t* modes, iree_host_size_t first_page,
    iree_host_size_t page_count) {
  int32_t mode = modes[first_page];
  for (iree_host_size_t i = 1; i < page_count; ++i) {
    if (modes[first_page + i] != mode) {
      return hipMemRangeCoherencyModeIndeterminate;
    }
  }
  return mode;
}

static bool iree_hip_managed_all_pages_read_mostly(
    const bool* pages, iree_host_size_t first_page,
    iree_host_size_t page_count) {
  for (iree_host_size_t i = 0; i < page_count; ++i) {
    if (!pages[first_page + i]) {
      return false;
    }
  }
  return true;
}

static uint64_t iree_hip_managed_common_accessed_by_mask(
    const uint64_t* masks, iree_host_size_t first_page,
    iree_host_size_t page_count) {
  uint64_t mask = masks[first_page];
  for (iree_host_size_t i = 1; i < page_count; ++i) {
    mask &= masks[first_page + i];
  }
  return mask;
}

static void iree_hip_managed_fill_accessed_by(uint64_t mask, int* devices,
                                              iree_host_size_t device_count) {
  for (iree_host_size_t i = 0; i < device_count; ++i) {
    devices[i] = hipInvalidDeviceId;
  }
  iree_host_size_t position = 0;
  for (int device = 0;
       device < IREE_HIP_MANAGED_CPU_ACCESS_BIT && position < device_count;
       ++device) {
    if (mask & (1ull << (uint32_t)device)) {
      devices[position++] = device;
    }
  }
  if ((mask & (1ull << IREE_HIP_MANAGED_CPU_ACCESS_BIT)) &&
      position < device_count) {
    devices[position++] = hipCpuDeviceId;
  }
}

// Allocates memory on the device.
//
// Parameters:
//  - ptr: [OUT] Pointer to receive the allocated device memory pointer.
//  - size: [IN] Size in bytes to allocate.
//
// Returns:
//  - hipSuccess: Memory allocated successfully.
//  - hipErrorInvalidValue: ptr is NULL.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorMemoryAllocation: Insufficient device memory.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//  - hipErrorUnknown: Internal allocation error.
//
// Synchronization: This operation is synchronous.
//
// Memory behavior:
// - Allocated memory is uninitialized.
// - Memory persists until freed with hipFree().
// - Memory is accessible from all streams on the device.
// - Allocation is aligned to meet all alignment requirements.
// - Zero-size allocations are allowed and return NULL.
//
// Multi-GPU: Memory is allocated on the current device.
//
// Warning: Always check return value before using the allocated pointer.
// Dereferencing a failed allocation results in undefined behavior.
//
// Graph capture: Not supported. Returns hipErrorStreamCaptureUnsupported.
//
// See also: hipFree, hipMallocPitch, hipMallocHost, hipMallocManaged,
//           hipMallocAsync.
HIPAPI hipError_t hipMalloc(void** ptr, size_t size) {
  HIP_API_BEGIN();
  HIP_DEBUG_LOG("[HIP_API] hipMalloc(%zu)\n", size);
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!ptr) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *ptr = NULL;

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  if (tls_stream_capture_mode != hipStreamCaptureModeRelaxed &&
      iree_hip_context_invalidate_visible_captures(context)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
  }

  if (size == 0) {
    *ptr = NULL;
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }

  iree_hal_streaming_buffer_t* buffer = NULL;
  const size_t allocation_size = iree_max(size, (size_t)8);
  iree_status_t status = iree_hal_streaming_memory_allocate_device(
      context, allocation_size, /*flags=*/0, &buffer);
  hipError_t result = iree_status_to_hip_result(status);
  if (result == hipSuccess) {
    buffer->logical_size = (iree_device_size_t)size;
    *ptr = (void*)buffer->device_ptr;
  }
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Allocates device memory with specific memory type flags.
//
// Parameters:
//  - ptr: [OUT] Pointer to receive the allocated memory pointer.
//  - sizeBytes: [IN] Requested memory size in bytes.
//  - flags: [IN] Memory allocation flags (hipDeviceMallocDefault, etc.)
//
// Returns:
//  - hipSuccess: Memory allocated successfully.
//  - hipErrorInvalidValue: ptr is NULL or invalid flags.
//  - hipErrorOutOfMemory: Insufficient device memory.
//
// Note: Default, uncached, and fixed-size signal-memory allocation modes are
// implemented. Fine-grained allocations require a distinct HAL memory property
// and fail loudly instead of falling back to default memory.
//
// See also: hipMalloc, hipFree.
HIPAPI hipError_t hipExtMallocWithFlags(void** ptr, size_t sizeBytes,
                                        unsigned int flags) {
  HIP_API_BEGIN();
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }
  if (!ptr) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *ptr = NULL;
  switch (flags) {
    case hipDeviceMallocDefault:
      HIP_RETURN_ERROR(hipMalloc(ptr, sizeBytes));
    case hipMallocSignalMemory: {
      if (sizeBytes != sizeof(uint64_t)) {
        HIP_RETURN_ERROR(hipErrorInvalidValue);
      }

      iree_hal_streaming_context_t* context = NULL;
      hipError_t context_result = iree_hip_ensure_context(&context);
      if (context_result != hipSuccess) {
        HIP_RETURN_ERROR(context_result);
      }
      if (!iree_hal_streaming_queue_supports_value_waits(context->hrx_queue)) {
        HIP_RETURN_ERROR(hipErrorNotSupported);
      }
      if (iree_hip_context_invalidate_non_relaxed_visible_captures(context)) {
        HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
      }

      iree_hal_streaming_buffer_t* buffer = NULL;
      iree_status_t status = iree_hal_streaming_memory_allocate_host(
          context, sizeBytes,
          IREE_HAL_STREAMING_HOST_REGISTER_FLAG_HIP_SIGNAL_MEMORY,
          /*fine_grained=*/false, &buffer);
      if (iree_status_is_ok(status)) {
        *ptr = buffer->host_ptr;
      }
      HIP_RETURN_ERROR(iree_status_to_hip_result(status));
    }
    case hipDeviceMallocUncached: {
      if (sizeBytes == 0) {
        HIP_RETURN_ERROR(hipSuccess);
      }
      iree_hal_streaming_context_t* context = NULL;
      hipError_t context_result = iree_hip_ensure_context(&context);
      if (context_result != hipSuccess) {
        HIP_RETURN_ERROR(context_result);
      }
      if (iree_hip_context_invalidate_non_relaxed_visible_captures(context)) {
        HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
      }
      iree_hal_streaming_buffer_t* buffer = NULL;
      iree_status_t status = iree_hal_streaming_memory_allocate_device(
          context, sizeBytes, IREE_HAL_STREAMING_MEMORY_FLAG_UNCACHED, &buffer);
      if (iree_status_is_ok(status)) {
        *ptr = (void*)iree_hal_streaming_buffer_device_pointer(buffer);
      }
      HIP_RETURN_ERROR(iree_status_to_hip_result(status));
    }
    case hipDeviceMallocFinegrained: {
      // Zero-byte allocations never consume a mode-specific resource, while
      // unrepresentable requests must not be misreported as missing hardware
      // support.
      if (sizeBytes == 0) {
        HIP_RETURN_ERROR(hipSuccess);
      }
      hipError_t size_result =
          iree_hip_validate_host_allocation_size(sizeBytes);
      if (size_result != hipSuccess) {
        HIP_RETURN_ERROR(size_result);
      }
      HIP_RETURN_ERROR(hipErrorNotSupported);
    }
    default:
      HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
}

// Allocates pitched linear memory on the device.
//
// Parameters:
//  - devPtr: [OUT] Pointer to receive the allocated device memory pointer.
//  - pitch: [OUT] Pointer to receive the pitch in bytes.
//  - width: [IN] Requested width of allocation in bytes.
//  - height: [IN] Requested height of allocation in rows.
//
// Returns:
//  - hipSuccess: Memory allocated successfully.
//  - hipErrorInvalidValue: devPtr or pitch is NULL.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorOutOfMemory: Insufficient device memory.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous.
//
// Memory behavior:
// - Allocates at least width bytes per row.
// - Actual pitch may be larger than width for alignment.
// - Use returned pitch for row-to-row calculations.
// - Memory layout: row[i] starts at devPtr + i * pitch.
// - Allocated memory is uninitialized.
//
// Multi-GPU: Memory is allocated on the current device.
//
// Performance note: Pitched memory can improve coalescing for 2D data
// access patterns.
//
// Warning: Always use the returned pitch value, not width, when accessing
// rows.
//
// See also: hipMalloc, hipMemcpy2D, hipFree.
HIPAPI hipError_t hipMallocPitch(void** devPtr, size_t* pitch, size_t width,
                                 size_t height) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!devPtr || !pitch) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *devPtr = NULL;
  *pitch = 0;
  if (width == 0 || height == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }

  // Get current context.
  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  // Allocate pitched memory.
  // HIP doesn't have an ElementSizeBytes parameter like CUDA, so we pass 0.
  size_t calculated_pitch = 0;
  iree_hal_streaming_buffer_t* buffer = NULL;
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_memory_allocate_device_pitched(
          context, width, height, 0, &calculated_pitch, &buffer),
      hipErrorOutOfMemory);

  // Return device pointer and pitch.
  *devPtr = (void*)iree_hal_streaming_buffer_device_pointer(buffer);
  *pitch = calculated_pitch;

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Frees memory allocated with hipMalloc.
//
// Parameters:
//  - ptr: [IN] Device pointer to free (can be NULL).
//
// Returns:
//  - hipSuccess: Memory freed successfully or ptr was NULL.
//  - hipErrorInvalidDevicePointer: ptr is not a valid allocation.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//  - hipErrorDeinitialized: HIP runtime has been deinitialized.
//
// Synchronization: This operation is synchronous. Waits for all operations
// using the memory to complete before freeing.
//
// Memory behavior:
// - Freeing NULL is a no-op and returns hipSuccess.
// - After freeing, the pointer becomes invalid.
// - Using freed memory results in undefined behavior.
// - Double-free results in undefined behavior.
//
// Multi-GPU: Memory must be freed from the same context that allocated it.
//
// Warning: Ensure all kernels using this memory have completed before
// freeing. Use hipDeviceSynchronize() if unsure.
//
// Graph capture: Not supported. Returns hipErrorStreamCaptureUnsupported.
//
// See also: hipMalloc, hipFreeHost, hipFreeAsync.
HIPAPI hipError_t hipFree(void* ptr) {
  HIP_API_BEGIN();
  HIP_DEBUG_LOG("[HIP_API] hipFree(%p)\n", ptr);
  IREE_TRACE_ZONE_BEGIN(z0);

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  if (iree_hip_context_invalidate_visible_captures(context)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureImplicit);
  }

  // hipFree is synchronous - the internal function handles synchronization.
  iree_status_t status = iree_hal_streaming_memory_free_device(
      context, (iree_hal_streaming_deviceptr_t)ptr);

  // A signal allocation is host-visible storage but, unlike ordinary host
  // allocations, this API owns it. Keep that exception explicit so hipFree
  // does not accidentally accept arbitrary pinned host pointers.
  hipError_t result;
  if (iree_status_is_ok(status)) {
    result = hipSuccess;
  } else if (iree_status_code(status) == IREE_STATUS_NOT_FOUND ||
             iree_status_code(status) == IREE_STATUS_INVALID_ARGUMENT) {
    iree_status_free(status);
    iree_hal_streaming_host_register_flags_t host_flags =
        IREE_HAL_STREAMING_HOST_REGISTER_FLAG_DEFAULT;
    status = iree_hal_streaming_memory_host_flags(context, ptr, &host_flags);
    if (!iree_status_is_ok(status)) {
      if (iree_status_code(status) == IREE_STATUS_NOT_FOUND ||
          iree_status_code(status) == IREE_STATUS_INVALID_ARGUMENT) {
        iree_status_free(status);
        result = hipErrorInvalidValue;
      } else {
        result = iree_status_to_hip_result(status);
      }
    } else if (iree_any_bit_set(
                   host_flags,
                   IREE_HAL_STREAMING_HOST_REGISTER_FLAG_HIP_SIGNAL_MEMORY)) {
      status = iree_hal_streaming_memory_free_host(context, ptr);
      if (iree_status_is_ok(status)) {
        result = hipSuccess;
      } else if (iree_status_code(status) == IREE_STATUS_NOT_FOUND ||
                 iree_status_code(status) == IREE_STATUS_INVALID_ARGUMENT) {
        iree_status_free(status);
        result = hipErrorInvalidValue;
      } else {
        result = iree_status_to_hip_result(status);
      }
    } else {
      result = hipErrorInvalidValue;
    }
  } else {
    result = iree_status_to_hip_result(status);
  }
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipFreeArray(hipArray_t array) {
  HIP_API_BEGIN();
  if (!array) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  struct hipArray_st* removed_array = NULL;
  if (!iree_hip_array_registry_remove(array, &removed_array)) {
    HIP_RETURN_ERROR(hipErrorContextIsDestroyed);
  }
  iree_hip_array_lifetime_await_idle(&removed_array->lifetime);
  hipError_t result = iree_hip_array_destroy(removed_array);
  HIP_RETURN_ERROR(result);
}

// Allocates page-locked host memory accessible from device.
//
// Parameters:
//  - ptr: [OUT] Pointer to receive the allocated host memory pointer.
//  - size: [IN] Size in bytes to allocate.
//
// Returns:
//  - hipSuccess: Memory allocated successfully.
//  - hipErrorInvalidValue: ptr is NULL.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorMemoryAllocation: Insufficient host memory.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous.
//
// Memory behavior:
// - Allocates pinned (page-locked) host memory.
// - Memory is accessible from both host and device.
// - Enables higher bandwidth for host-device transfers.
// - Memory is uninitialized.
// - Must be freed with hipFreeHost().
//
// Multi-GPU: Memory is accessible from all devices in the system.
//
// Performance note: Pinned memory improves transfer performance but reduces
// available memory for other processes. Use judiciously.
//
// Warning: Excessive pinned memory allocation can degrade system
// performance.
//
// Graph capture: Not supported. Returns hipErrorStreamCaptureUnsupported.
//
// See also: hipMalloc, hipFreeHost, hipFreeAsync.
HIPAPI hipError_t hipMallocHost(void** ptr, size_t size) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!ptr) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *ptr = NULL;
  hipError_t size_result = iree_hip_validate_host_allocation_size(size);
  if (size_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(size_result);
  }

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  if (iree_hip_context_invalidate_non_relaxed_visible_captures(context)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
  }

  iree_hal_streaming_buffer_t* buffer = NULL;
  iree_status_t status = iree_hal_streaming_memory_allocate_host(
      context, size, IREE_HAL_STREAMING_HOST_REGISTER_FLAG_DEFAULT,
      /*fine_grained=*/true, &buffer);

  if (iree_status_is_ok(status)) {
    *ptr = buffer->host_ptr;
  }

  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Frees page-locked host memory allocated with hipMallocHost.
//
// Parameters:
//  - ptr: [IN] Host pointer to free (can be NULL).
//
// Returns:
//  - hipSuccess: Memory freed successfully or ptr was NULL.
//  - hipErrorInvalidValue: ptr is not a valid pinned allocation.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous.
//
// Memory behavior:
// - Freeing NULL is a no-op and returns hipSuccess.
// - After freeing, the pointer becomes invalid.
// - Using freed memory results in undefined behavior.
//
// Multi-GPU: Can be called from any device context.
//
// Warning: Only use for memory allocated with hipMallocHost or
// hipHostMalloc.
//
// Graph capture: Not supported. Returns hipErrorStreamCaptureUnsupported.
//
// See also: hipMalloc, hipFreeHost, hipFreeAsync.
HIPAPI hipError_t hipFreeHost(void* ptr) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  if (iree_hip_context_invalidate_non_relaxed_visible_captures(context)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
  }

  // hipFreeHost is synchronous - the internal function handles synchronization.
  iree_status_t status = iree_hal_streaming_memory_free_host(context, ptr);

  // Convert status to HIP error. Invalid pointers (including already-freed
  // pointers) should return hipErrorInvalidValue, not hipErrorNotFound.
  hipError_t result;
  if (iree_status_is_ok(status)) {
    result = hipSuccess;
  } else if (iree_status_code(status) == IREE_STATUS_NOT_FOUND) {
    // Pointer not found in allocation table - invalid or already freed.
    iree_status_free(status);
    result = hipErrorInvalidValue;
  } else {
    result = iree_status_to_hip_result(status);
  }
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Allocates host memory with specified properties.
//
// Parameters:
//  - ptr: [OUT] Pointer to receive the allocated host memory pointer.
//  - size: [IN] Size in bytes to allocate.
//  - flags: [IN] Allocation flags (hipHostMallocDefault, hipHostMallocPortable,
//                hipHostMallocMapped, hipHostMallocWriteCombined, etc).
//
// Returns:
//  - hipSuccess: Memory allocated successfully.
//  - hipErrorInvalidValue: ptr is NULL or invalid flags.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorMemoryAllocation: Insufficient host memory.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous.
//
// Memory behavior:
// - hipHostMallocDefault: Page-locked, accessible from all devices.
// - hipHostMallocPortable: Accessible from all devices in all contexts.
// - hipHostMallocMapped: Maps into device address space.
// - hipHostMallocWriteCombined: Optimized for device reads.
// - hipHostMallocCoherent: Coherent between host and device.
// - hipHostMallocNonCoherent: May require explicit synchronization.
// - Memory is uninitialized.
// - Must be freed with hipHostFree().
//
// Multi-GPU: Flags control multi-device accessibility.
//
// Performance note: Write-combined memory is fast for device reads but slow
// for host reads.
//
// See also: hipHostFree, hipMallocHost, hipHostGetDevicePointer.
HIPAPI hipError_t hipHostMalloc(void** ptr, size_t size, unsigned int flags) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!ptr) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *ptr = NULL;

  // Zero-size allocations return nullptr.
  if (size == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }
  hipError_t size_result = iree_hip_validate_host_allocation_size(size);
  if (size_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(size_result);
  }
  hipError_t flags_result = iree_hip_validate_host_malloc_flags(flags);
  if (flags_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(flags_result);
  }

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  if (iree_hip_context_invalidate_non_relaxed_visible_captures(context)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
  }

  const iree_hal_streaming_host_register_flags_t internal_flags =
      iree_hip_host_flags_to_internal(flags);
  iree_hal_streaming_buffer_t* buffer = NULL;
  iree_status_t status = iree_hal_streaming_memory_allocate_host(
      context, size, internal_flags,
      iree_hip_host_malloc_is_fine_grained(flags), &buffer);

  if (iree_status_is_ok(status)) {
    *ptr = buffer->host_ptr;
  }

  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Allocates page-locked host memory through the legacy hipHostAlloc API.
//
// Parameters:
//  - ptr: [OUT] Pointer to allocated host memory.
//  - size: [IN] Size of allocation in bytes.
//  - flags: [IN] Allocation flags (hipHostAllocDefault, hipHostAllocPortable,
//                hipHostAllocMapped, hipHostAllocWriteCombined, etc).
//
// Returns:
//  - hipSuccess: Memory allocated successfully.
//  - hipErrorInvalidValue: ptr is NULL.
//  - hipErrorOutOfMemory: Insufficient memory available.
//
// Note: hipHostAlloc uses the legacy hipHostAlloc flag surface. HIP-only
// hipHostMalloc flags such as coherent, non-coherent, and NUMA-user are
// rejected.
//
// See also: hipHostMalloc, hipHostFree.
HIPAPI hipError_t hipHostAlloc(void** ptr, size_t size, unsigned int flags) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!ptr) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *ptr = NULL;

  hipError_t flags_result = iree_hip_validate_host_alloc_flags(flags);
  if (flags_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(flags_result);
  }
  hipError_t size_result = iree_hip_validate_host_allocation_size(size);
  if (size_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(size_result);
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipHostMalloc(ptr, size, flags));
}

// Frees host memory allocated with hipHostMalloc.
//
// Parameters:
//  - ptr: [IN] Host pointer to free (can be NULL).
//
// Returns:
//  - hipSuccess: Memory freed successfully or ptr was NULL.
//  - hipErrorInvalidValue: ptr is not a valid allocation.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous.
//
// Memory behavior:
// - Freeing NULL is a no-op and returns hipSuccess.
// - Unmaps any device mappings if hipHostMallocMapped was used.
// - After freeing, both host and device pointers become invalid.
//
// Multi-GPU: Can be called from any device context.
//
// See also: hipHostMalloc, hipFreeHost, hipHostGetDevicePointer.
HIPAPI hipError_t hipHostFree(void* ptr) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  if (iree_hip_context_invalidate_non_relaxed_visible_captures(context)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
  }

  // hipHostFree is synchronous - the internal function handles synchronization.
  iree_status_t status = iree_hal_streaming_memory_free_host(context, ptr);

  // Convert status to HIP error. Invalid pointers (including already-freed
  // pointers) should return hipErrorInvalidValue, not hipErrorNotFound.
  hipError_t result;
  if (iree_status_is_ok(status)) {
    result = hipSuccess;
  } else if (iree_status_code(status) == IREE_STATUS_NOT_FOUND) {
    // Pointer not found in allocation table - invalid or already freed.
    iree_status_free(status);
    result = hipErrorInvalidValue;
  } else {
    result = iree_status_to_hip_result(status);
  }
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Allocates host-visible memory that is also addressable from device code.
HIPAPI hipError_t hipMallocManaged(void** dev_ptr, size_t size,
                                   unsigned int flags) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!dev_ptr) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *dev_ptr = NULL;

  if (size == 0 || (flags != hipMemAttachGlobal && flags != hipMemAttachHost &&
                    flags != hipMemAttachSingle)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (size > SIZE_MAX - (IREE_HIP_MANAGED_PAGE_SIZE - 1)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorOutOfMemory);
  }

  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  if (tls_stream_capture_mode != hipStreamCaptureModeRelaxed &&
      iree_hip_context_invalidate_visible_captures(context)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
  }

  iree_hal_streaming_buffer_t* buffer = NULL;
  iree_status_t status = iree_hal_streaming_memory_allocate_managed(
      context, (iree_host_size_t)size, flags, &buffer);
  if (!iree_status_is_ok(status)) {
    hipError_t result = iree_status_to_hip_result(status);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  *dev_ptr = buffer->host_ptr;
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Registers existing host memory for use by the device.
//
// Parameters:
//  - ptr: [IN] Host memory pointer to register.
//  - size: [IN] Size in bytes of memory to register.
//  - flags: [IN] Registration flags (hipHostRegisterDefault,
//                hipHostRegisterPortable, hipHostRegisterMapped,
//                hipHostRegisterIoMemory).
//
// Returns:
//  - hipSuccess: Memory registered successfully.
//  - hipErrorInvalidValue: ptr is NULL, size is 0, or invalid flags.
//  - hipErrorInvalidContext: No current context.
//  - hipErrorHostMemoryAlreadyRegistered: The range overlaps an existing
//    registration or allocation.
//  - hipErrorMemoryAllocation: Registration failed.
//  - hipErrorNotSupported: Flags not supported.
//
// Synchronization: This operation is synchronous.
//
// Registration behavior:
// - Pins the memory pages to prevent swapping.
// - Enables high-bandwidth transfers to/from device.
// - Memory must be page-aligned for best performance.
// - Must be unregistered with hipHostUnregister().
//
// Flags:
// - hipHostRegisterDefault: Basic pinning.
// - hipHostRegisterPortable: Accessible from all devices.
// - hipHostRegisterMapped: Maps into device address space.
// - hipHostRegisterIoMemory: Memory is IO memory.
// - hipExtHostRegisterCoarseGrained: Device caching requires explicit host and
//   device ownership transitions.
//
// Multi-GPU: Portable flag enables access from all devices.
//
// Warning: Registering too much memory can degrade system performance.
//
// See also: hipHostUnregister, hipHostMalloc, hipHostGetDevicePointer.
HIPAPI hipError_t hipHostRegister(void* ptr, size_t size, unsigned int flags) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!ptr || size == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t flags_result = iree_hip_validate_host_register_flags(flags);
  if (flags_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(flags_result);
  }

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  if (iree_hip_context_invalidate_non_relaxed_visible_captures(context)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
  }

  iree_hal_streaming_host_register_flags_t internal_flags =
      iree_hip_host_flags_to_internal(flags);
  iree_hal_memory_access_t access = IREE_HAL_MEMORY_ACCESS_NONE;
  iree_status_t status =
      iree_hip_host_registration_reserve(ptr, size, internal_flags, &access);

  // Register the host memory using the internal function.
  iree_hal_streaming_buffer_t* buffer = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_memory_register_host(
        context, ptr, size, internal_flags, access, &buffer);
    if (!iree_status_is_ok(status)) {
      iree_hip_host_registration_release(ptr);
    }
  }

  hipError_t result = hipSuccess;
  if (iree_status_is_ok(status)) {
    result = hipSuccess;
  } else if (iree_status_code(status) == IREE_STATUS_ALREADY_EXISTS) {
    iree_status_free(status);
    result = hipErrorHostMemoryAlreadyRegistered;
  } else if (iree_status_code(status) == IREE_STATUS_INVALID_ARGUMENT ||
             iree_status_code(status) == IREE_STATUS_OUT_OF_RANGE ||
             iree_status_code(status) == IREE_STATUS_PERMISSION_DENIED ||
             iree_status_code(status) == IREE_STATUS_RESOURCE_EXHAUSTED ||
             iree_status_code(status) == IREE_STATUS_UNKNOWN ||
             iree_status_code(status) == IREE_STATUS_INTERNAL) {
    iree_status_free(status);
    result = hipErrorInvalidValue;
  } else {
    result = iree_status_to_hip_result(status);
  }
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Unregisters host memory previously registered with hipHostRegister.
//
// Parameters:
//  - ptr: [IN] Host memory pointer to unregister.
//
// Returns:
//  - hipSuccess: Memory unregistered successfully.
//  - hipErrorInvalidValue: ptr is NULL or not registered.
//  - hipErrorInvalidContext: No current context.
//  - hipErrorHostMemoryNotRegistered: Memory was not registered.
//
// Synchronization: This operation is synchronous.
//
// Unregistration behavior:
// - Unpins the memory pages.
// - Memory can be swapped again.
// - Removes device mappings if hipHostRegisterMapped was used.
// - Must match the pointer from hipHostRegister().
//
// Multi-GPU: Unregisters from all devices if portable.
//
// Warning: Ensure no device operations are using this memory.
//
// See also: hipHostRegister, hipHostFree.
HIPAPI hipError_t hipHostUnregister(void* ptr) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!ptr) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  if (iree_hip_context_invalidate_non_relaxed_visible_captures(context)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
  }

  // Unregister the host memory using the internal function.
  iree_status_t status =
      iree_hal_streaming_memory_unregister_host(context, ptr);

  hipError_t result = hipSuccess;
  if (iree_status_is_ok(status)) {
    iree_hip_host_registration_release(ptr);
    result = hipSuccess;
  } else {
    iree_status_free(status);
    result = hipErrorHostMemoryNotRegistered;
  }
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Gets the address range of a device allocation.
//
// Parameters:
//  - pbase: [OUT] Pointer to receive the base address of allocation.
//  - psize: [OUT] Pointer to receive the size of allocation.
//  - dptr: [IN] Device pointer to query.
//
// Returns:
//  - hipSuccess: Address range retrieved successfully.
//  - hipErrorInvalidValue: pbase or psize is NULL.
//  - hipErrorInvalidDevicePointer: dptr is not a valid allocation.
//  - hipErrorInvalidContext: No current context.
//
// Synchronization: This operation is synchronous.
//
// Address range behavior:
// - Returns the original allocation containing dptr.
// - dptr can be anywhere within the allocation.
// - Useful for finding allocation boundaries.
//
// Multi-GPU: Queries allocation on current device.
//
// See also: hipMemPtrGetInfo, hipMalloc.
HIPAPI hipError_t hipMemGetAddressRange(hipDeviceptr_t* pbase, size_t* psize,
                                        hipDeviceptr_t dptr) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!pbase || !psize) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_deviceptr_t base = 0;
  size_t size = 0;
  iree_status_t status = iree_hal_streaming_memory_address_range(
      context, (iree_hal_streaming_deviceptr_t)dptr, &base, &size);

  if (iree_status_is_ok(status)) {
    *pbase = (hipDeviceptr_t)base;
    *psize = size;
  }

  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Gets device pointer for mapped host memory.
//
// Parameters:
//  - pdptr: [OUT] Pointer to receive the device pointer.
//  - p: [IN] Host pointer to query.
//  - flags: [IN] Reserved (must be 0).
//
// Returns:
//  - hipSuccess: Device pointer retrieved successfully.
//  - hipErrorInvalidValue: pdptr or p is NULL, or invalid flags.
//  - hipErrorMemoryAllocation: Host memory not mapped to device.
//  - hipErrorInvalidContext: No current context.
//
// Synchronization: This operation is synchronous.
//
// Mapping behavior:
// - Host memory must be allocated with hipHostMalloc(hipHostMallocMapped).
// - Or registered with hipHostRegister(hipHostRegisterMapped).
// - Returns device-accessible pointer to same memory.
// - Single memory location, two addresses.
//
// Multi-GPU: Device pointer valid on current device.
//
// Warning: Device pointer invalid if host memory unmapped.
//
// See also: hipHostMalloc, hipHostRegister, hipHostGetFlags.
HIPAPI hipError_t hipHostGetDevicePointer(hipDeviceptr_t* pdptr, void* p,
                                          unsigned int flags) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!pdptr || !p) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Flags must be 0.
  if (flags != 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_buffer_ref_t buffer_ref;
  iree_hal_streaming_context_t* owner_context = NULL;
  hipError_t lookup_result = iree_hip_lookup_streaming_range_with_owner(
      context, p, 1, &owner_context, &buffer_ref);
  if (lookup_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  *pdptr = (hipDeviceptr_t)(buffer_ref.buffer->device_ptr + buffer_ref.offset);
  iree_hal_streaming_context_release(owner_context);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets flags used to allocate pinned host memory.
//
// Parameters:
//  - flagsPtr: [OUT] Pointer to receive the allocation flags.
//  - hostPtr: [IN] Host pointer to query.
//
// Returns:
//  - hipSuccess: Flags retrieved successfully.
//  - hipErrorInvalidValue: flagsPtr or hostPtr is NULL.
//  - hipErrorInvalidHostPointer: hostPtr not allocated with HIP.
//  - hipErrorInvalidContext: No current context.
//
// Synchronization: This operation is synchronous.
//
// Flag information:
// - Returns flags from hipHostMalloc() or hipHostRegister().
// - hipHostMallocDefault, hipHostMallocPortable, hipHostMallocMapped,
//   hipHostMallocWriteCombined, hipHostMallocCoherent, etc.
// - Returns 0 for non-HIP allocations.
//
// Multi-GPU: Flags indicate portability across devices.
//
// See also: hipHostMalloc, hipHostRegister, hipHostGetDevicePointer.
HIPAPI hipError_t hipHostGetFlags(unsigned int* flagsPtr, void* hostPtr) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!flagsPtr || !hostPtr) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  // Get the internal flags.
  iree_hal_streaming_host_register_flags_t internal_flags = {0};
  iree_status_t status =
      iree_hal_streaming_memory_host_flags(context, hostPtr, &internal_flags);

  if (iree_status_is_ok(status)) {
    // Convert internal flags back to HIP flags.
    // hipHostMalloc and hipHostRegister use the same flag values:
    // hipHostMallocPortable/hipHostRegisterPortable = 0x1
    // hipHostMallocMapped/hipHostRegisterMapped = 0x2
    // hipHostMallocWriteCombined/hipHostRegisterIoMemory = 0x4
    unsigned int hip_flags = 0;
    if (internal_flags & IREE_HAL_STREAMING_HOST_REGISTER_FLAG_PORTABLE) {
      hip_flags |= 0x1;  // hipHostMallocPortable
    }
    if (internal_flags & IREE_HAL_STREAMING_HOST_REGISTER_FLAG_MAPPED) {
      hip_flags |= 0x2;  // hipHostMallocMapped
    }
    if (internal_flags & IREE_HAL_STREAMING_HOST_REGISTER_FLAG_WRITE_COMBINED) {
      hip_flags |= 0x4;  // hipHostMallocWriteCombined
    }
    if (internal_flags &
        IREE_HAL_STREAMING_HOST_REGISTER_FLAG_HIP_COARSE_GRAINED) {
      hip_flags |= hipExtHostRegisterCoarseGrained;
    }
    if (internal_flags & IREE_HAL_STREAMING_HOST_REGISTER_FLAG_HIP_UNCACHED) {
      hip_flags |= hipHostMallocUncached;
    }
    if (internal_flags & IREE_HAL_STREAMING_HOST_REGISTER_FLAG_HIP_NUMA_USER) {
      hip_flags |= hipHostMallocNumaUser;
    }
    if (internal_flags & IREE_HAL_STREAMING_HOST_REGISTER_FLAG_HIP_COHERENT) {
      hip_flags |= hipHostMallocCoherent;
    }
    if (internal_flags &
        IREE_HAL_STREAMING_HOST_REGISTER_FLAG_HIP_NON_COHERENT) {
      hip_flags |= hipHostMallocNonCoherent;
    }
    *flagsPtr = hip_flags;
  }

  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Gets information about a memory pointer.
//
// Parameters:
//  - ptr: [IN] Pointer to query (host or device).
//  - size: [OUT] Pointer to receive allocation size.
//
// Returns:
//  - hipSuccess: Information retrieved successfully.
//  - hipErrorInvalidValue: ptr or size is NULL.
//  - hipErrorInvalidDevicePointer: ptr is not a valid allocation.
//  - hipErrorInvalidContext: No current context.
//
// Synchronization: This operation is synchronous.
//
// Pointer information:
// - Works with device allocations from hipMalloc().
// - Works with host allocations from hipHostMalloc().
// - Returns size of original allocation.
// - ptr can be anywhere within allocation.
//
// Multi-GPU: Queries current device's allocations.
//
// Note: Extended version hipDrvMemGetInfo provides more details.
//
// See also: hipMemGetAddressRange, hipPointerGetAttributes.
HIPAPI hipError_t hipMemPtrGetInfo(void* ptr, size_t* size) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!ptr || !size) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  // Look up the buffer from the pointer.
  iree_hal_streaming_buffer_ref_t buffer_ref;
  iree_status_t status = iree_hal_streaming_memory_lookup(
      context, (iree_hal_streaming_deviceptr_t)ptr, &buffer_ref);

  if (iree_status_is_ok(status)) {
    *size = buffer_ref.buffer->logical_size;
  }

  hipError_t result = hipSuccess;
  if (iree_status_is_ok(status)) {
    result = hipSuccess;
  } else if (iree_status_code(status) == IREE_STATUS_NOT_FOUND) {
    iree_status_free(status);
    result = hipErrorInvalidValue;
  } else {
    result = iree_status_to_hip_result(status);
  }
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

static bool iree_hip_buffer_ref_is_device_memory(
    iree_hal_streaming_buffer_ref_t buffer_ref) {
  return buffer_ref.buffer->memory_kind != IREE_HAL_STREAMING_MEMORY_KIND_HOST;
}

static hipError_t iree_hip_resolve_memcpy_kind(
    iree_hal_streaming_context_t* context, const void* dst, const void* src,
    hipMemcpyKind kind, hipMemcpyKind* out_kind) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT_ARGUMENT(out_kind);

  if (kind == hipMemcpyDeviceToDeviceNoCU) {
    *out_kind = hipMemcpyDeviceToDevice;
    return hipSuccess;
  }
  if (kind != hipMemcpyDefault) {
    if (kind == hipMemcpyHostToHost || kind == hipMemcpyHostToDevice ||
        kind == hipMemcpyDeviceToHost || kind == hipMemcpyDeviceToDevice) {
      *out_kind = kind;
      return hipSuccess;
    }
    return hipErrorInvalidValue;
  }

  iree_hal_streaming_buffer_ref_t dst_ref;
  iree_status_t dst_status = iree_hal_streaming_memory_lookup(
      context, (iree_hal_streaming_deviceptr_t)dst, &dst_ref);
  bool dst_is_device = iree_status_is_ok(dst_status) &&
                       iree_hip_buffer_ref_is_device_memory(dst_ref);
  if (!dst_is_device && iree_status_code(dst_status) == IREE_STATUS_NOT_FOUND) {
    iree_status_ignore(dst_status);
    iree_hal_streaming_context_t* owner_context = NULL;
    dst_status = iree_hal_streaming_memory_lookup_range_across_contexts(
        (iree_hal_streaming_deviceptr_t)dst, 1, &owner_context, &dst_ref);
    if (iree_status_is_ok(dst_status)) {
      dst_is_device = iree_hip_buffer_ref_is_device_memory(dst_ref);
      iree_hal_streaming_context_release(owner_context);
    }
  }
  iree_status_ignore(dst_status);

  iree_hal_streaming_buffer_ref_t src_ref;
  iree_status_t src_status = iree_hal_streaming_memory_lookup(
      context, (iree_hal_streaming_deviceptr_t)src, &src_ref);
  bool src_is_device = iree_status_is_ok(src_status) &&
                       iree_hip_buffer_ref_is_device_memory(src_ref);
  if (!src_is_device && iree_status_code(src_status) == IREE_STATUS_NOT_FOUND) {
    iree_status_ignore(src_status);
    iree_hal_streaming_context_t* owner_context = NULL;
    src_status = iree_hal_streaming_memory_lookup_range_across_contexts(
        (iree_hal_streaming_deviceptr_t)src, 1, &owner_context, &src_ref);
    if (iree_status_is_ok(src_status)) {
      src_is_device = iree_hip_buffer_ref_is_device_memory(src_ref);
      iree_hal_streaming_context_release(owner_context);
    }
  }
  iree_status_ignore(src_status);

  if (dst_is_device && src_is_device) {
    *out_kind = hipMemcpyDeviceToDevice;
  } else if (dst_is_device && !src_is_device) {
    *out_kind = hipMemcpyHostToDevice;
  } else if (!dst_is_device && src_is_device) {
    *out_kind = hipMemcpyDeviceToHost;
  } else {
    *out_kind = hipMemcpyHostToHost;
  }
  return hipSuccess;
}

static hipError_t iree_hip_validate_memcpy_kind(hipMemcpyKind kind) {
  switch (kind) {
    case hipMemcpyHostToHost:
    case hipMemcpyHostToDevice:
    case hipMemcpyDeviceToHost:
    case hipMemcpyDeviceToDevice:
    case hipMemcpyDefault:
    case hipMemcpyDeviceToDeviceNoCU:
      return hipSuccess;
    default:
      return hipErrorInvalidMemcpyDirection;
  }
}

static hipError_t iree_hip_validate_hip_visible_memcpy_range(
    iree_hal_streaming_buffer_ref_t range_ref, size_t count) {
  if (!range_ref.buffer || count > (size_t)IREE_DEVICE_SIZE_MAX) {
    return hipErrorInvalidValue;
  }
  const iree_device_size_t device_count = (iree_device_size_t)count;
  const iree_device_size_t logical_size = range_ref.buffer->logical_size;
  if (range_ref.offset > logical_size ||
      device_count > logical_size - range_ref.offset) {
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

static hipError_t iree_hip_validate_known_memcpy_range(
    iree_hal_streaming_context_t* context, const void* ptr, size_t count,
    bool use_hip_visible_pool_size) {
  if (count == 0) {
    return hipSuccess;
  }

  iree_hal_streaming_buffer_ref_t range_ref;
  iree_status_t status = iree_hal_streaming_memory_lookup_range(
      context, (iree_hal_streaming_deviceptr_t)ptr, count, &range_ref);
  if (iree_status_is_ok(status)) {
    if (use_hip_visible_pool_size) {
      return iree_hip_validate_hip_visible_memcpy_range(range_ref, count);
    }
    return hipSuccess;
  }
  const iree_status_code_t code = iree_status_code(status);
  if (code != IREE_STATUS_NOT_FOUND) {
    return iree_status_to_hip_result(status);
  }
  iree_status_ignore(status);

  iree_hal_streaming_context_t* owner_context = NULL;
  status = iree_hal_streaming_memory_lookup_range_across_contexts(
      (iree_hal_streaming_deviceptr_t)ptr, count, &owner_context, &range_ref);
  if (iree_status_is_ok(status)) {
    hipError_t result = hipSuccess;
    if (use_hip_visible_pool_size) {
      result = iree_hip_validate_hip_visible_memcpy_range(range_ref, count);
    }
    iree_hal_streaming_context_release(owner_context);
    return result;
  }
  if (iree_status_code(status) != IREE_STATUS_NOT_FOUND) {
    return iree_status_to_hip_result(status);
  }
  iree_status_ignore(status);

  iree_hal_streaming_buffer_ref_t buffer_ref;
  status = iree_hal_streaming_memory_lookup(
      context, (iree_hal_streaming_deviceptr_t)ptr, &buffer_ref);
  if (iree_status_is_ok(status)) {
    return hipErrorInvalidValue;
  }
  if (iree_status_code(status) != IREE_STATUS_NOT_FOUND) {
    return iree_status_to_hip_result(status);
  }
  iree_status_ignore(status);

  status = iree_hal_streaming_memory_lookup_range_across_contexts(
      (iree_hal_streaming_deviceptr_t)ptr, 1, &owner_context, &buffer_ref);
  if (iree_status_is_ok(status)) {
    iree_hal_streaming_context_release(owner_context);
    return hipErrorInvalidValue;
  }
  if (iree_status_code(status) != IREE_STATUS_NOT_FOUND) {
    return iree_status_to_hip_result(status);
  }
  iree_status_ignore(status);
  return hipSuccess;
}

static hipError_t iree_hip_memcpy_peer_staged(
    iree_hal_streaming_context_t* dst_context, void* dst,
    iree_hal_streaming_context_t* src_context, const void* src,
    size_t size_bytes, iree_hal_streaming_stream_t* stream);

// Managed copies synchronize their owners before accessing CPU backing.
// Endpoint preparation already established those owners and the logical byte
// ranges.
static iree_status_t iree_hip_memcpy_managed(
    const iree_hip_copy_endpoints_t* endpoints,
    const iree_hal_transfer_region_t* region) {
  iree_hal_streaming_context_t* dst_context = endpoints->target.context;
  iree_hal_streaming_context_t* src_context = endpoints->source.context;
  const iree_hal_streaming_buffer_ref_t dst_ref = endpoints->target.reference;
  const iree_hal_streaming_buffer_ref_t src_ref = endpoints->source.reference;
  const bool dst_is_managed =
      (dst_ref.buffer->memory_kind == IREE_HAL_STREAMING_MEMORY_KIND_MANAGED);
  const bool src_is_managed =
      (src_ref.buffer->memory_kind == IREE_HAL_STREAMING_MEMORY_KIND_MANAGED);
  iree_status_t status = iree_hal_streaming_context_synchronize(dst_context);
  if (iree_status_is_ok(status) && src_context != dst_context) {
    status = iree_hal_streaming_context_synchronize(src_context);
  }

  if (iree_status_is_ok(status) && dst_is_managed && src_is_managed) {
    if (!dst_ref.buffer->host_ptr || !src_ref.buffer->host_ptr) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "managed D2D copy requires host backing");
    } else {
      iree_hal_transfer_copy_host(
          (const uint8_t*)src_ref.buffer->host_ptr + src_ref.offset,
          (uint8_t*)dst_ref.buffer->host_ptr + dst_ref.offset, region);
    }
  } else if (iree_status_is_ok(status) && dst_is_managed) {
    if (!dst_ref.buffer->host_ptr || !src_ref.buffer->buffer) {
      status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                           "managed D2D destination copy is not supported");
    } else {
      status = iree_hal_streaming_memcpy_device_to_host_resolved(
          src_context, src_context,
          (uint8_t*)dst_ref.buffer->host_ptr + dst_ref.offset,
          (iree_hal_streaming_buffer_ref_t){0}, src_ref, region, NULL);
    }
  } else if (iree_status_is_ok(status) && src_is_managed) {
    if (!src_ref.buffer->host_ptr || !dst_ref.buffer->buffer) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "managed D2D source copy is not supported");
    } else {
      status = iree_hal_streaming_memcpy_host_to_device_resolved(
          dst_context, dst_context, dst_ref,
          (const uint8_t*)src_ref.buffer->host_ptr + src_ref.offset,
          (iree_hal_streaming_buffer_ref_t){0}, region, NULL);
    }
  }

  return status;
}

// Consumes the frontend's checked endpoint facts. Pointer classification and
// foreign-context ownership stay at admission; transfer execution performs no
// pointer-table lookup and does not acquire allocation ownership.
static iree_status_t iree_hip_memcpy_execute(
    iree_hal_streaming_context_t* context,
    const iree_hip_copy_endpoints_t* endpoints, void* dst, const void* src,
    const iree_hal_transfer_region_t* region,
    iree_hal_streaming_stream_t* stream) {
  const iree_hal_streaming_buffer_ref_t dst_ref = endpoints->target.reference;
  const iree_hal_streaming_buffer_ref_t src_ref = endpoints->source.reference;
  if (endpoints->kind == hipMemcpyDeviceToDevice &&
      (dst_ref.buffer->memory_kind == IREE_HAL_STREAMING_MEMORY_KIND_MANAGED ||
       src_ref.buffer->memory_kind == IREE_HAL_STREAMING_MEMORY_KIND_MANAGED)) {
    return iree_hip_memcpy_managed(endpoints, region);
  }

  iree_hal_streaming_context_t* owner_context = context;
  if (endpoints->kind == hipMemcpyHostToDevice) {
    owner_context = endpoints->target.context;
  } else if (endpoints->kind == hipMemcpyDeviceToHost) {
    owner_context = endpoints->source.context;
  }
  if (!stream) {
    IREE_RETURN_IF_ERROR(iree_hal_streaming_context_synchronize(context));
    if (owner_context != context) {
      IREE_RETURN_IF_ERROR(
          iree_hal_streaming_context_synchronize(owner_context));
    }
  }
  switch (endpoints->kind) {
    case hipMemcpyHostToDevice:
      return iree_hal_streaming_memcpy_host_to_device_resolved(
          owner_context, context, dst_ref, src, src_ref, region, stream);
    case hipMemcpyDeviceToHost:
      return iree_hal_streaming_memcpy_device_to_host_resolved(
          owner_context, context, dst, dst_ref, src_ref, region, stream);
    case hipMemcpyDeviceToDevice:
      if (endpoints->source.context != context ||
          endpoints->target.context != context) {
        const iree_hip_staged_copy_endpoint_t source = {
            .context = endpoints->source.context,
            .buffer = src_ref.buffer->buffer,
            .offset = src_ref.offset,
            .row_pitch = region->source_strides.row_stride,
            .slice_pitch = region->source_strides.slice_stride,
        };
        const iree_hip_staged_copy_endpoint_t target = {
            .context = endpoints->target.context,
            .buffer = dst_ref.buffer->buffer,
            .offset = dst_ref.offset,
            .row_pitch = region->target_strides.row_stride,
            .slice_pitch = region->target_strides.slice_stride,
        };
        return iree_hip_staged_copy_3d(stream, &target, &source,
                                       region->row_length, region->row_count,
                                       region->slice_count);
      }
      return iree_hal_streaming_memcpy_device_to_device_resolved(
          context, dst_ref, src_ref, region, stream);
    case hipMemcpyHostToHost:
      if (stream) {
        IREE_RETURN_IF_ERROR(iree_hal_streaming_stream_synchronize(stream));
      }
      iree_hal_transfer_copy_host(src, dst, region);
      return iree_ok_status();
    default:
      IREE_CHECK_UNREACHABLE("copy direction is resolved at admission");
  }
}

// Copies data between host and device.
//
// Parameters:
//  - dst: [OUT] Destination pointer (host or device).
//  - src: [IN] Source pointer (host or device).
//  - sizeBytes: [IN] Number of bytes to copy.
//  - kind: [IN] Type of copy (hipMemcpyHostToHost, hipMemcpyHostToDevice,
//               hipMemcpyDeviceToHost, hipMemcpyDeviceToDevice).
//
// Returns:
//  - hipSuccess: Copy completed successfully.
//  - hipErrorInvalidValue: NULL pointers, invalid size, or invalid kind.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorInvalidDevicePointer: Device pointer not valid.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous. Blocks until copy
// completes.
//
// Graph capture: Not supported. Returns hipErrorStreamCaptureUnsupported.
//
// Copy behavior:
// - hipMemcpyHostToHost: CPU memcpy.
// - hipMemcpyHostToDevice: Transfer from host to device.
// - hipMemcpyDeviceToHost: Transfer from device to host.
// - hipMemcpyDeviceToDevice: Copy within or between devices.
// - hipMemcpyDefault: Runtime determines direction from pointer types.
//
// Multi-GPU:
// - Device-to-device copies within same GPU are supported.
// - Cross-device copies require peer access or staging through host.
//
// Performance note: For asynchronous transfers, use hipMemcpyAsync().
//
// See also: hipMemcpyAsync, hipMemcpy2D, hipMemcpyHtoD, hipMemcpyDtoH.
HIPAPI hipError_t hipMemcpy(void* dst, const void* src, size_t sizeBytes,
                            hipMemcpyKind kind) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (sizeBytes == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }

  // Validate pointers.
  if (!dst || !src) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  if (iree_hip_context_invalidate_visible_captures(context)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureImplicit);
  }

  iree_hip_copy_endpoints_t endpoints;
  hipError_t result = iree_hip_copy_endpoints_initialize(
      context, kind, dst, sizeBytes, src, sizeBytes, &endpoints);
  if (result == hipSuccess) {
    const iree_hal_transfer_region_t region = {
        .row_length = sizeBytes,
        .row_count = 1,
        .slice_count = 1,
        .source_strides = {sizeBytes, sizeBytes},
        .target_strides = {sizeBytes, sizeBytes},
    };
    result = iree_status_to_hip_result(
        iree_hip_memcpy_execute(context, &endpoints, dst, src, &region, NULL));
    iree_hip_copy_endpoints_deinitialize(context, &endpoints);
  }
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Checked copy facts with temporary foreign-context ownership.
typedef struct iree_hip_prepared_memcpy_t {
  // Resolved endpoints, including temporary foreign-context references.
  iree_hip_copy_endpoints_t endpoints;
  // First destination byte, including the descriptor origin.
  void* target;
  // First source byte, including the descriptor origin.
  const void* source;
  // Checked offsets, spans, and strides for execution and staging.
  iree_hip_copy_geometry_t geometry;
} iree_hip_prepared_memcpy_t;

// Constructs the geometry of a checked contiguous range without parsing a
// synthetic 3D descriptor or resolving either allocation again.
static iree_hip_prepared_memcpy_t iree_hip_memcpy_contiguous(
    void* target, const void* source, size_t length,
    iree_hip_copy_endpoints_t endpoints) {
  return (iree_hip_prepared_memcpy_t){
      .endpoints = endpoints,
      .target = target,
      .source = source,
      .geometry =
          {
              .extent = {length, 1, 1},
              .length = length,
              .source = {.span = length,
                         .row_pitch = length,
                         .slice_pitch = length},
              .target = {.span = length,
                         .row_pitch = length,
                         .slice_pitch = length},
          },
  };
}

static hipError_t iree_hip_graph_record_memcpy_node(
    iree_hal_streaming_graph_t* stream_graph,
    const hipGraphNode_t* pDependencies, size_t numDependencies,
    const hipMemcpy3DParms* params, const iree_hip_prepared_memcpy_t* copy,
    hipGraphNode_t* out_node);

typedef struct iree_hip_capture_memcpy3d_t {
  // Copy parameters retained by the caller for the recording callback.
  const hipMemcpy3DParms* params;
  // Optional checked contiguous copy, borrowed through this callback.
  const iree_hip_prepared_memcpy_t* copy;
  // Exact HIP result produced while constructing the graph operation.
  hipError_t result;
} iree_hip_capture_memcpy3d_t;

static iree_status_t iree_hip_capture_record_memcpy3d_node(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, void* user_data,
    iree_hal_streaming_graph_node_t** out_terminal_node) {
  iree_hip_capture_memcpy3d_t* capture =
      (iree_hip_capture_memcpy3d_t*)user_data;
  hipGraphNode_t node = NULL;
  // A graph created by stream capture is owned by the stream but is not a
  // public graph handle until capture ends. Record directly against that owned
  // graph instead of applying public-handle validation to an unpublished graph.
  if (capture->copy) {
    const iree_hal_streaming_graph_copy_checkpoint_t checkpoint =
        iree_hal_streaming_graph_copy_checkpoint(graph);
    capture->result = iree_hip_graph_record_memcpy_node(
        graph, (const hipGraphNode_t*)dependencies, dependency_count,
        capture->params, capture->copy, &node);
    if (capture->result != hipSuccess) {
      iree_hal_streaming_graph_rollback_copy(graph, checkpoint);
    }
  } else {
    capture->result = iree_hip_graph_add_memcpy_node(
        graph, (const hipGraphNode_t*)dependencies, dependency_count,
        capture->params, &node);
  }
  if (capture->result != hipSuccess) {
    return iree_make_status(IREE_STATUS_ABORTED,
                            "captured memory copy construction failed");
  }

  *out_terminal_node = (iree_hal_streaming_graph_node_t*)node;
  return iree_ok_status();
}

static hipError_t iree_hip_capture_memcpy3d_node(
    iree_hal_streaming_stream_t* stream, const hipMemcpy3DParms* params,
    const iree_hip_prepared_memcpy_t* copy, bool* out_was_capturing) {
  *out_was_capturing = false;
  if (!iree_hal_streaming_context_has_capture_streams(stream->context)) {
    return hipSuccess;
  }
  if (params && (params->extent.width == 0 || params->extent.height == 0 ||
                 params->extent.depth == 0)) {
    return iree_status_to_hip_result(
        iree_hal_streaming_capture_try_record_noop(stream, out_was_capturing));
  }
  iree_hip_capture_memcpy3d_t capture = {
      .params = params,
      .copy = copy,
      .result = hipSuccess,
  };
  iree_status_t status = iree_hal_streaming_capture_try_record_node(
      stream, iree_hip_capture_record_memcpy3d_node, &capture,
      out_was_capturing);
  if (capture.result != hipSuccess) {
    iree_status_ignore(status);
    return capture.result;
  }
  return iree_status_to_hip_result(status);
}

// Copies data between host and device asynchronously.
//
// Parameters:
//  - dst: [OUT] Destination pointer (host or device).
//  - src: [IN] Source pointer (host or device).
//  - sizeBytes: [IN] Number of bytes to copy.
//  - kind: [IN] Type of copy (hipMemcpyHostToDevice, hipMemcpyDeviceToHost,
//               hipMemcpyDeviceToDevice, hipMemcpyDefault).
//  - stream: [IN] Stream for asynchronous execution (NULL = default stream).
//
// Returns:
//  - hipSuccess: Copy enqueued successfully.
//  - hipErrorInvalidValue: NULL pointers, invalid size, or invalid kind.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorInvalidDevicePointer: Device pointer not valid.
//  - hipErrorInvalidResourceHandle: Invalid stream handle.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: registered transfers and small pageable uploads enqueue
// asynchronously. Pageable downloads, bulk pageable uploads, managed copies,
// and host-to-host copies complete on the calling thread.
//
// Stream behavior:
// - Copy is enqueued in the specified stream.
// - If stream is NULL, uses the default stream.
// - Copy executes after all previously enqueued operations in the stream.
// - Subsequent operations in the stream wait for copy to complete.
// - Graph capture: Supported. Creates memcpy node when capturing.
//
// Memory requirements:
// - Registered host storage remains borrowed until stream completion.
// - Small pageable uploads capture their source bytes before returning.
// - Other pageable transfers borrow storage through blocking completion.
//
// Multi-GPU:
// - Device-to-device copies within same GPU are supported.
// - Cross-device copies require peer access.
//
// Warning: Host memory must remain valid until copy completes.
//
// See also: hipMemcpy, hipStreamSynchronize, hipHostMalloc,
//           hipMemcpyHtoDAsync.
HIPAPI hipError_t hipMemcpyAsync(void* dst, const void* src, size_t sizeBytes,
                                 hipMemcpyKind kind, hipStream_t stream) {
  HIP_API_BEGIN();
  HIP_DEBUG_LOG(
      "[HIP_API] hipMemcpyAsync(dst=%p, src=%p, size=%zu, kind=%d, "
      "stream=%p)\n",
      dst, src, sizeBytes, (int)kind, (void*)stream);
  IREE_TRACE_ZONE_BEGIN(z0);
  if (sizeBytes == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }

  // Validate pointers.
  if (!dst || !src) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t init_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }
  iree_hal_streaming_context_t* context = resolved_stream.context;
  iree_hal_streaming_stream_t* stream_obj = resolved_stream.stream;

  iree_hip_copy_endpoints_t endpoints;
  hipError_t prepare_result = iree_hip_copy_endpoints_initialize(
      context, kind, dst, sizeBytes, src, sizeBytes, &endpoints);
  if (prepare_result != hipSuccess) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(prepare_result);
  }
  const iree_hal_streaming_capture_status_t stream_capture_status =
      iree_hip_stream_capture_status(stream_obj);
  const bool pageable_d2h =
      endpoints.kind == hipMemcpyDeviceToHost &&
      stream_capture_status == IREE_HAL_STREAMING_CAPTURE_STATUS_NONE &&
      !endpoints.target.reference.buffer;

  if (!stream || stream == hipStreamLegacy) {
    iree_status_t order_status =
        iree_hal_streaming_context_synchronize_legacy_default(context);
    if (!iree_status_is_ok(order_status)) {
      iree_hip_copy_endpoints_deinitialize(context, &endpoints);
      iree_hip_resolved_stream_release(&resolved_stream);
      hipError_t result = iree_status_to_hip_result(order_status);
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(result);
    }
  }

  hipError_t dependency_result =
      iree_hip_order_legacy_stream_dependencies(context, stream_obj);
  if (dependency_result != hipSuccess) {
    iree_hip_copy_endpoints_deinitialize(context, &endpoints);
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(dependency_result);
  }

  if (iree_hal_streaming_context_has_capture_streams(context)) {
    const hipMemcpy3DParms params = {
        .srcPtr = {.ptr = (void*)src,
                   .pitch = sizeBytes,
                   .xsize = sizeBytes,
                   .ysize = 1},
        .dstPtr = {.ptr = dst,
                   .pitch = sizeBytes,
                   .xsize = sizeBytes,
                   .ysize = 1},
        .extent = {.width = sizeBytes, .height = 1, .depth = 1},
        .kind = kind,
    };
    const iree_hip_prepared_memcpy_t copy =
        iree_hip_memcpy_contiguous(dst, src, sizeBytes, endpoints);
    bool was_capturing = false;
    const hipError_t result = iree_hip_capture_memcpy3d_node(
        stream_obj, &params, &copy, &was_capturing);
    if (result != hipSuccess || was_capturing) {
      iree_hip_copy_endpoints_deinitialize(context, &endpoints);
      iree_hip_resolved_stream_release(&resolved_stream);
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(result);
    }
  }

  const iree_hal_transfer_region_t region = {
      .row_length = sizeBytes,
      .row_count = 1,
      .slice_count = 1,
      .source_strides = {sizeBytes, sizeBytes},
      .target_strides = {sizeBytes, sizeBytes},
  };
  iree_status_t status = iree_hip_memcpy_execute(context, &endpoints, dst, src,
                                                 &region, stream_obj);
  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_stream_flush(stream_obj);
  }
  if (iree_status_is_ok(status) && pageable_d2h) {
    status = iree_hal_streaming_stream_synchronize(stream_obj);
  } else if (!iree_status_is_ok(status) &&
             stream_capture_status == IREE_HAL_STREAMING_CAPTURE_STATUS_NONE) {
    // Submission can fail after accepting work that borrows host storage.
    status = iree_status_join(
        status, iree_hal_streaming_stream_synchronize(stream_obj));
  }

  hipError_t result = iree_status_to_hip_result(status);
  iree_hip_copy_endpoints_deinitialize(context, &endpoints);
  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Copies data between host and device with stream (deprecated).
//
// Parameters:
//  - dst: [OUT] Destination pointer (host or device).
//  - src: [IN] Source pointer (host or device).
//  - sizeBytes: [IN] Number of bytes to copy.
//  - kind: [IN] Type of copy (hipMemcpyHostToDevice, etc.).
//  - stream: [IN] Stream for asynchronous execution.
//
// Returns: Same as hipMemcpyAsync.
//
// Synchronization: This operation is asynchronous.
//
// Note: This function is deprecated. Use hipMemcpyAsync instead.
//
// See also: hipMemcpyAsync, hipMemcpy.
HIPAPI hipError_t hipMemcpyWithStream(void* dst, const void* src,
                                      size_t sizeBytes, hipMemcpyKind kind,
                                      hipStream_t stream) {
  HIP_API_BEGIN();
  hipError_t result = hipMemcpyAsync(dst, src, sizeBytes, kind, stream);
  if (result == hipSuccess) {
    result = hipStreamSynchronize(stream);
  }
  HIP_RETURN_ERROR(result);
}

static bool iree_hip_calculate_2d_copy_span(size_t pitch, size_t width,
                                            size_t height, size_t* out_span) {
  *out_span = 0;
  if (width == 0 || height == 0) {
    return true;
  }
  return iree_host_size_checked_mul(height - 1, pitch, out_span) &&
         iree_host_size_checked_add(*out_span, width, out_span);
}

static hipError_t iree_hip_validate_2d_copy_shape(size_t dst_pitch,
                                                  size_t src_pitch,
                                                  size_t width, size_t height,
                                                  hipError_t pitch_error) {
  if (width == 0 || height == 0) {
    return hipSuccess;
  }
  if (width > dst_pitch || width > src_pitch) {
    return pitch_error;
  }
  size_t dst_span = 0;
  size_t src_span = 0;
  if (!iree_hip_calculate_2d_copy_span(dst_pitch, width, height, &dst_span) ||
      !iree_hip_calculate_2d_copy_span(src_pitch, width, height, &src_span)) {
    return hipErrorInvalidValue;
  }
  int max_pitch = 0;
  if (hipDeviceGetAttribute(&max_pitch, hipDeviceAttributeMaxPitch, 0) ==
          hipSuccess &&
      max_pitch > 0 &&
      (dst_pitch > (size_t)max_pitch || src_pitch > (size_t)max_pitch)) {
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

static hipError_t iree_hip_memcpy2d_to_3d_params(const hip_Memcpy2D* copy,
                                                 hipError_t pitch_error,
                                                 hipMemcpy3DParms* out_params) {
  if (!copy || !out_params) {
    return hipErrorInvalidValue;
  }
  memset(out_params, 0, sizeof(*out_params));

  if (copy->srcMemoryType == hipMemoryTypeArray ||
      copy->dstMemoryType == hipMemoryTypeArray) {
    return iree_hip_memcpy2d_array_to_3d_params(copy, out_params);
  }

  hipError_t shape_result = iree_hip_validate_2d_copy_shape(
      copy->dstPitch, copy->srcPitch, copy->WidthInBytes, copy->Height,
      pitch_error);
  if (shape_result != hipSuccess) {
    return shape_result;
  }

  iree_host_size_t src_width = 0;
  iree_host_size_t dst_width = 0;
  iree_host_size_t src_height = 0;
  iree_host_size_t dst_height = 0;
  if (IREE_UNLIKELY(
          !iree_host_size_checked_add(copy->srcXInBytes, copy->WidthInBytes,
                                      &src_width) ||
          !iree_host_size_checked_add(copy->dstXInBytes, copy->WidthInBytes,
                                      &dst_width) ||
          !iree_host_size_checked_add(copy->srcY, copy->Height, &src_height) ||
          !iree_host_size_checked_add(copy->dstY, copy->Height, &dst_height))) {
    return hipErrorInvalidValue;
  }
  if (copy->WidthInBytes != 0 &&
      (src_width > copy->srcPitch || dst_width > copy->dstPitch)) {
    return hipErrorInvalidValue;
  }

  const void* src = NULL;
  switch (copy->srcMemoryType) {
    case hipMemoryTypeHost:
      src = copy->srcHost;
      break;
    case hipMemoryTypeDevice:
    case hipMemoryTypeUnified:
      src = copy->srcDevice;
      break;
    default:
      return hipErrorInvalidValue;
  }

  void* dst = NULL;
  switch (copy->dstMemoryType) {
    case hipMemoryTypeHost:
      dst = copy->dstHost;
      break;
    case hipMemoryTypeDevice:
    case hipMemoryTypeUnified:
      dst = copy->dstDevice;
      break;
    default:
      return hipErrorInvalidValue;
  }
  if (!dst || !src) {
    return hipErrorInvalidValue;
  }

  if (copy->srcMemoryType == hipMemoryTypeUnified ||
      copy->dstMemoryType == hipMemoryTypeUnified) {
    out_params->kind = hipMemcpyDefault;
  } else if (copy->srcMemoryType == hipMemoryTypeHost &&
             copy->dstMemoryType == hipMemoryTypeHost) {
    out_params->kind = hipMemcpyHostToHost;
  } else if (copy->srcMemoryType == hipMemoryTypeHost &&
             copy->dstMemoryType == hipMemoryTypeDevice) {
    out_params->kind = hipMemcpyHostToDevice;
  } else if (copy->srcMemoryType == hipMemoryTypeDevice &&
             copy->dstMemoryType == hipMemoryTypeHost) {
    out_params->kind = hipMemcpyDeviceToHost;
  } else if (copy->srcMemoryType == hipMemoryTypeDevice &&
             copy->dstMemoryType == hipMemoryTypeDevice) {
    out_params->kind = hipMemcpyDeviceToDevice;
  } else {
    return hipErrorInvalidValue;
  }

  out_params->srcPtr.ptr = (void*)src;
  out_params->srcPtr.pitch = copy->srcPitch;
  out_params->srcPtr.xsize = src_width;
  out_params->srcPtr.ysize = src_height;
  out_params->srcPos.x = copy->srcXInBytes;
  out_params->srcPos.y = copy->srcY;
  out_params->dstPtr.ptr = dst;
  out_params->dstPtr.pitch = copy->dstPitch;
  out_params->dstPtr.xsize = dst_width;
  out_params->dstPtr.ysize = dst_height;
  out_params->dstPos.x = copy->dstXInBytes;
  out_params->dstPos.y = copy->dstY;
  out_params->extent.width = copy->WidthInBytes;
  out_params->extent.height = copy->Height;
  out_params->extent.depth = 1;
  return hipSuccess;
}

// Copies 2D pitched data between host and device asynchronously.
//
// Parameters:
//  - dst: [OUT] Destination pointer (host or device).
//  - dpitch: [IN] Pitch (stride in bytes) of destination memory.
//  - src: [IN] Source pointer (host or device).
//  - spitch: [IN] Pitch (stride in bytes) of source memory.
//  - width: [IN] Width of the 2D copy region in bytes.
//  - height: [IN] Height of the 2D copy region (number of rows).
//  - kind: [IN] Type of copy (hipMemcpyHostToDevice, etc.).
//  - stream: [IN] Stream for asynchronous execution (NULL = default stream).
//
// Returns:
//  - hipSuccess: Copy was successfully queued.
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorInvalidPitchValue: Invalid pitch values.
//  - hipErrorInvalidMemcpyDirection: Invalid copy direction.
//
// Synchronization: This operation is asynchronous on the specified stream.
//
// Threading: Thread-safe.
//
// Notes:
// - The copy region is defined as a rectangle of `height` rows, each `width`
//   bytes wide.
// - For each row, `width` bytes are copied; remaining bytes up to the pitch
//   are not accessed.
// - Host memory should be pinned for best async performance.
//
// See also: hipMemcpy2D, hipMemcpyAsync, hipMallocPitch.
HIPAPI hipError_t hipMemcpy2DAsync(void* dst, size_t dpitch, const void* src,
                                   size_t spitch, size_t width, size_t height,
                                   hipMemcpyKind kind, hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  // Validate pointers.
  if (!dst || !src) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Validate pitch values - width cannot exceed pitch.
  if (width > dpitch || width > spitch) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidPitchValue);
  }

  // Zero-size copy is a no-op.
  if (width == 0 || height == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t resolve_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (resolve_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(resolve_result);
  }
  iree_hal_streaming_context_t* context = resolved_stream.context;
  iree_hal_streaming_stream_t* stream_obj = resolved_stream.stream;

  hipError_t shape_result = iree_hip_validate_2d_copy_shape(
      dpitch, spitch, width, height, hipErrorInvalidPitchValue);
  if (shape_result != hipSuccess) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(shape_result);
  }

  hipMemcpy3DParms params;
  memset(&params, 0, sizeof(params));
  params.srcPtr.ptr = (void*)src;
  params.srcPtr.pitch = spitch;
  params.srcPtr.xsize = width;
  params.srcPtr.ysize = height;
  params.dstPtr.ptr = dst;
  params.dstPtr.pitch = dpitch;
  params.dstPtr.xsize = width;
  params.dstPtr.ysize = height;
  params.extent.width = width;
  params.extent.height = height;
  params.extent.depth = 1;
  params.kind = kind;
  bool was_capturing = false;
  hipError_t capture_result =
      iree_hip_capture_memcpy3d_node(stream_obj, &params, NULL, &was_capturing);
  if (capture_result != hipSuccess || was_capturing) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    if (capture_result != hipSuccess) {
      HIP_RETURN_ERROR(capture_result);
    }
    HIP_RETURN_ERROR(hipSuccess);
  }

  hipError_t dependency_result =
      iree_hip_order_legacy_stream_dependencies(context, stream_obj);
  if (dependency_result != hipSuccess) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(dependency_result);
  }

  const iree_hal_transfer_region_t region = {
      .row_length = width,
      .row_count = height,
      .slice_count = 1,
      .source_strides = {spitch, 0},
      .target_strides = {dpitch, 0},
  };
  iree_hip_copy_endpoints_t endpoints;
  hipError_t result = iree_hip_copy_endpoints_initialize(
      context, kind, dst, (height - 1) * dpitch + width, src,
      (height - 1) * spitch + width, &endpoints);
  if (result != hipSuccess) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  iree_status_t status = iree_hip_memcpy_execute(context, &endpoints, dst, src,
                                                 &region, stream_obj);
  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_stream_flush(stream_obj);
  }
  if (!iree_status_is_ok(status)) {
    // Snapshot uploads may already own a submitted prefix when flushing fails.
    status = iree_status_join(
        status, iree_hal_streaming_stream_synchronize(stream_obj));
  }

  result = iree_status_to_hip_result(status);
  iree_hip_copy_endpoints_deinitialize(context, &endpoints);
  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Copies 2D pitched data between host and device synchronously.
//
// Parameters:
//  - dst: [OUT] Destination pointer (host or device).
//  - dpitch: [IN] Pitch (stride in bytes) of destination memory.
//  - src: [IN] Source pointer (host or device).
//  - spitch: [IN] Pitch (stride in bytes) of source memory.
//  - width: [IN] Width of the 2D copy region in bytes.
//  - height: [IN] Height of the 2D copy region (number of rows).
//  - kind: [IN] Type of copy (hipMemcpyHostToDevice, etc.).
//
// Returns:
//  - hipSuccess: Copy completed successfully.
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorInvalidPitchValue: Invalid pitch values.
//  - hipErrorInvalidMemcpyDirection: Invalid copy direction.
//
// Synchronization: This operation is synchronous - it blocks until complete.
//
// Threading: Thread-safe.
//
// Notes:
// - The copy region is defined as a rectangle of `height` rows, each `width`
//   bytes wide.
// - For each row, `width` bytes are copied; remaining bytes up to the pitch
//   are not accessed.
//
// See also: hipMemcpy2DAsync, hipMemcpy, hipMallocPitch.
HIPAPI hipError_t hipMemcpy2D(void* dst, size_t dpitch, const void* src,
                              size_t spitch, size_t width, size_t height,
                              hipMemcpyKind kind) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!dst || !src) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t shape_result = iree_hip_validate_2d_copy_shape(
      dpitch, spitch, width, height, hipErrorInvalidPitchValue);
  if (shape_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(shape_result);
  }
  if (width == 0 || height == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }

  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }
  if (iree_hip_context_invalidate_visible_captures(context)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureImplicit);
  }

  // Call async version with NULL stream (default stream).
  hipError_t result =
      hipMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, NULL);

  if (result == hipSuccess) {
    // Synchronize to make it blocking.
    result = hipDeviceSynchronize();
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

static hipError_t iree_hip_resolve_memcpy3d_array_params(
    const hipMemcpy3DParms* params, hipMemcpy3DParms* out_params);

static hipError_t iree_hip_resolve_memcpy3d_array_params_retained(
    const hipMemcpy3DParms* params, hipMemcpy3DParms* out_params,
    iree_hip_memcpy3d_array_ownership_t* out_ownership);

static void iree_hip_memcpy3d_array_ownership_release(
    iree_hip_memcpy3d_array_ownership_t* ownership) {
  iree_hip_array_release(ownership->dst_array);
  iree_hip_array_release(ownership->src_array);
  memset(ownership, 0, sizeof(*ownership));
}

// Records an entire 3D copy against one stream timeline. Async entry points
// dispatch capture before validation and pass the retained stream here so the
// ordinary path does not resolve it again. Synchronous callers reject capture
// before recording. |transferred_ownership| is consumed so arrays remain live
// from parameter validation through the final command recording.
static hipError_t iree_hip_memcpy3d_internal(
    const hipMemcpy3DParms* p, hipStream_t stream, bool is_async,
    iree_hip_resolved_stream_t* pre_resolved_stream,
    iree_hip_memcpy3d_array_ownership_t* transferred_ownership) {
  iree_hip_memcpy3d_array_ownership_t array_ownership = {0};
  if (transferred_ownership) {
    array_ownership = *transferred_ownership;
    memset(transferred_ownership, 0, sizeof(*transferred_ownership));
  }
  if (!p) {
    iree_hip_memcpy3d_array_ownership_release(&array_ownership);
    return hipErrorInvalidValue;
  }
  const hipMemcpy3DParms* original_params = p;
  hipMemcpy3DParms resolved_params;
  hipError_t resolve_result = iree_hip_resolve_memcpy3d_array_params_retained(
      p, &resolved_params, &array_ownership);
  if (resolve_result != hipSuccess) {
    return resolve_result;
  }
  p = &resolved_params;
  hipError_t result = iree_hip_validate_memcpy_kind(p->kind);
  if (result != hipSuccess) {
    iree_hip_memcpy3d_array_ownership_release(&array_ownership);
    return result;
  }
  if (p->extent.width == 0 || p->extent.height == 0 || p->extent.depth == 0) {
    iree_hip_memcpy3d_array_ownership_release(&array_ownership);
    return hipSuccess;
  }
  if (!p->srcPtr.ptr || !p->dstPtr.ptr) {
    iree_hip_memcpy3d_array_ownership_release(&array_ownership);
    return hipErrorInvalidValue;
  }
  if (p->extent.width > p->srcPtr.pitch || p->extent.width > p->dstPtr.pitch ||
      p->srcPos.x > p->srcPtr.pitch || p->dstPos.x > p->dstPtr.pitch ||
      p->extent.width > p->srcPtr.pitch - p->srcPos.x ||
      p->extent.width > p->dstPtr.pitch - p->dstPos.x) {
    iree_hip_memcpy3d_array_ownership_release(&array_ownership);
    return hipErrorInvalidPitchValue;
  }
  int max_pitch = 0;
  if (hipDeviceGetAttribute(&max_pitch, hipDeviceAttributeMaxPitch, 0) ==
          hipSuccess &&
      max_pitch > 0 &&
      (p->srcPtr.pitch >= (size_t)max_pitch ||
       p->dstPtr.pitch >= (size_t)max_pitch)) {
    iree_hip_memcpy3d_array_ownership_release(&array_ownership);
    return hipErrorInvalidValue;
  }
  if ((p->srcPtr.ysize != 0 &&
       (p->srcPos.y >= p->srcPtr.ysize ||
        p->extent.height > p->srcPtr.ysize - p->srcPos.y)) ||
      (p->dstPtr.ysize != 0 &&
       (p->dstPos.y >= p->dstPtr.ysize ||
        p->extent.height > p->dstPtr.ysize - p->dstPos.y))) {
    iree_hip_memcpy3d_array_ownership_release(&array_ownership);
    return hipErrorInvalidValue;
  }

  iree_hip_copy_geometry_t geometry;
  if (!iree_hip_copy_geometry_calculate(p, &geometry)) {
    iree_hip_memcpy3d_array_ownership_release(&array_ownership);
    return hipErrorInvalidValue;
  }
  const uint8_t* src_base =
      (const uint8_t*)p->srcPtr.ptr + geometry.source.offset;
  uint8_t* dst_base = (uint8_t*)p->dstPtr.ptr + geometry.target.offset;

  iree_hip_resolved_stream_t local_resolved_stream = {0};
  iree_hip_resolved_stream_t* resolved_stream = pre_resolved_stream;
  if (!resolved_stream) {
    hipError_t stream_result =
        iree_hip_resolve_registered_stream(stream, &local_resolved_stream);
    if (stream_result != hipSuccess) {
      iree_hip_memcpy3d_array_ownership_release(&array_ownership);
      return stream_result;
    }
    resolved_stream = &local_resolved_stream;
  }
  iree_hal_streaming_stream_t* stream_obj = resolved_stream->stream;
  bool was_capturing = false;
  if (is_async) {
    result = iree_hip_capture_memcpy3d_node(stream_obj, original_params, NULL,
                                            &was_capturing);
    if (result != hipSuccess || was_capturing) {
      iree_hip_resolved_stream_release(&local_resolved_stream);
      iree_hip_memcpy3d_array_ownership_release(&array_ownership);
      return result;
    }
  }

  iree_hal_streaming_context_t* context = resolved_stream->context;
  iree_hip_copy_endpoints_t endpoints;
  result = iree_hip_copy_endpoints_initialize(context, p->kind, dst_base,
                                              geometry.target.span, src_base,
                                              geometry.source.span, &endpoints);
  if (result == hipSuccess) {
    result = iree_hip_order_legacy_stream_dependencies(context, stream_obj);
    if (result == hipSuccess) {
      const iree_hal_transfer_region_t region = {
          .row_length = p->extent.width,
          .row_count = p->extent.height,
          .slice_count = p->extent.depth,
          .source_strides = {geometry.source.row_pitch,
                             geometry.source.slice_pitch},
          .target_strides = {geometry.target.row_pitch,
                             geometry.target.slice_pitch},
      };
      iree_status_t status = iree_hip_memcpy_execute(
          context, &endpoints, dst_base, src_base, &region, stream_obj);
      if (iree_status_is_ok(status)) {
        status = iree_hal_streaming_stream_flush(stream_obj);
      }
      const bool pageable_download = endpoints.kind == hipMemcpyDeviceToHost &&
                                     !endpoints.target.reference.buffer;
      if (!iree_status_is_ok(status) || pageable_download ||
          (!is_async && endpoints.kind != hipMemcpyDeviceToDevice)) {
        status = iree_status_join(
            status, iree_hal_streaming_stream_synchronize(stream_obj));
      }
      result = iree_status_to_hip_result(status);
    }
    iree_hip_copy_endpoints_deinitialize(context, &endpoints);
  }
  iree_hip_resolved_stream_release(&local_resolved_stream);
  iree_hip_memcpy3d_array_ownership_release(&array_ownership);
  return result;
}

HIPAPI hipError_t hipMemcpy3D(const hipMemcpy3DParms* p) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  hipError_t preflight_result = iree_hip_synchronous_copy_capture_preflight();
  if (preflight_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(preflight_result);
  }
  hipError_t result =
      iree_hip_memcpy3d_internal(p, /*stream=*/NULL, /*is_async=*/false,
                                 /*pre_resolved_stream=*/NULL,
                                 /*transferred_ownership=*/NULL);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemcpy3DAsync(const hipMemcpy3DParms* p,
                                   hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (result == hipSuccess) {
    bool was_capturing = false;
    result = iree_hip_capture_memcpy3d_node(resolved_stream.stream, p, NULL,
                                            &was_capturing);
    if (result == hipSuccess && !was_capturing) {
      result = iree_hip_memcpy3d_internal(p, stream, /*is_async=*/true,
                                          &resolved_stream,
                                          /*transferred_ownership=*/NULL);
    }
  }
  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemcpyParam2D(const hip_Memcpy2D* pCopy) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  hipMemcpy3DParms params;
  hipError_t result =
      iree_hip_memcpy2d_to_3d_params(pCopy, hipErrorInvalidValue, &params);
  if (result == hipSuccess) {
    result = hipMemcpy3D(&params);
  }
  IREE_TRACE_ZONE_END(z0);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipMemcpyParam2DAsync(const hip_Memcpy2D* pCopy,
                                        hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  hipMemcpy3DParms params;
  hipError_t result =
      iree_hip_memcpy2d_to_3d_params(pCopy, hipErrorInvalidValue, &params);
  if (result == hipSuccess) {
    result = hipMemcpy3DAsync(&params, stream);
  }
  IREE_TRACE_ZONE_END(z0);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipChannelFormatDesc hipCreateChannelDesc(int x, int y, int z, int w,
                                                 hipChannelFormatKind f) {
  hipChannelFormatDesc desc = {
      .x = x,
      .y = y,
      .z = z,
      .w = w,
      .f = f,
  };
  return desc;
}

static bool iree_hip_array_channel_bits_supported(hipChannelFormatKind kind,
                                                  int bits) {
  switch (kind) {
    case hipChannelFormatKindSigned:
    case hipChannelFormatKindUnsigned:
      return bits == 8 || bits == 16 || bits == 32;
    case hipChannelFormatKindFloat:
      return bits == 16 || bits == 32;
    default:
      return false;
  }
}

static hipError_t iree_hip_array_desc_to_format(
    const hipChannelFormatDesc* desc, hipArray_Format* out_format,
    unsigned int* out_num_channels, size_t* out_element_size) {
  if (out_format) {
    *out_format = 0;
  }
  if (out_num_channels) {
    *out_num_channels = 0;
  }
  if (out_element_size) {
    *out_element_size = 0;
  }
  if (!desc || desc->x <= 0 || desc->y < 0 || desc->z < 0 || desc->w < 0) {
    return hipErrorInvalidValue;
  }
  if (!iree_hip_array_channel_bits_supported(desc->f, desc->x)) {
    return hipErrorInvalidValue;
  }

  const int bits[4] = {desc->x, desc->y, desc->z, desc->w};
  unsigned int channel_count = 0;
  bool saw_zero_channel = false;
  for (size_t i = 0; i < IREE_ARRAYSIZE(bits); ++i) {
    if (bits[i] == 0) {
      saw_zero_channel = true;
      continue;
    }
    if (saw_zero_channel || bits[i] != desc->x) {
      return hipErrorInvalidValue;
    }
    ++channel_count;
  }
  if (channel_count != 1 && channel_count != 2 && channel_count != 4) {
    return hipErrorInvalidValue;
  }

  hipArray_Format format = 0;
  switch (desc->f) {
    case hipChannelFormatKindUnsigned:
      format = desc->x == 8    ? HIP_AD_FORMAT_UNSIGNED_INT8
               : desc->x == 16 ? HIP_AD_FORMAT_UNSIGNED_INT16
                               : HIP_AD_FORMAT_UNSIGNED_INT32;
      break;
    case hipChannelFormatKindSigned:
      format = desc->x == 8    ? HIP_AD_FORMAT_SIGNED_INT8
               : desc->x == 16 ? HIP_AD_FORMAT_SIGNED_INT16
                               : HIP_AD_FORMAT_SIGNED_INT32;
      break;
    case hipChannelFormatKindFloat:
      format = desc->x == 16 ? HIP_AD_FORMAT_HALF : HIP_AD_FORMAT_FLOAT;
      break;
    default:
      return hipErrorInvalidValue;
  }

  if (out_format) {
    *out_format = format;
  }
  if (out_num_channels) {
    *out_num_channels = channel_count;
  }
  if (out_element_size) {
    *out_element_size = ((size_t)desc->x * channel_count) / 8;
  }
  return hipSuccess;
}

static hipError_t iree_hip_array_format_to_desc(hipArray_Format format,
                                                unsigned int num_channels,
                                                hipChannelFormatDesc* out_desc,
                                                size_t* out_element_size) {
  if (out_desc) {
    memset(out_desc, 0, sizeof(*out_desc));
  }
  if (out_element_size) {
    *out_element_size = 0;
  }
  if (num_channels != 1 && num_channels != 2 && num_channels != 4) {
    return hipErrorInvalidValue;
  }

  int bits = 0;
  hipChannelFormatKind kind = hipChannelFormatKindNone;
  switch (format) {
    case HIP_AD_FORMAT_UNSIGNED_INT8:
      bits = 8;
      kind = hipChannelFormatKindUnsigned;
      break;
    case HIP_AD_FORMAT_UNSIGNED_INT16:
      bits = 16;
      kind = hipChannelFormatKindUnsigned;
      break;
    case HIP_AD_FORMAT_UNSIGNED_INT32:
      bits = 32;
      kind = hipChannelFormatKindUnsigned;
      break;
    case HIP_AD_FORMAT_SIGNED_INT8:
      bits = 8;
      kind = hipChannelFormatKindSigned;
      break;
    case HIP_AD_FORMAT_SIGNED_INT16:
      bits = 16;
      kind = hipChannelFormatKindSigned;
      break;
    case HIP_AD_FORMAT_SIGNED_INT32:
      bits = 32;
      kind = hipChannelFormatKindSigned;
      break;
    case HIP_AD_FORMAT_HALF:
      bits = 16;
      kind = hipChannelFormatKindFloat;
      break;
    case HIP_AD_FORMAT_FLOAT:
      bits = 32;
      kind = hipChannelFormatKindFloat;
      break;
    default:
      return hipErrorInvalidValue;
  }

  hipChannelFormatDesc desc = {
      .x = num_channels >= 1 ? bits : 0,
      .y = num_channels >= 2 ? bits : 0,
      .z = num_channels >= 4 ? bits : 0,
      .w = num_channels >= 4 ? bits : 0,
      .f = kind,
  };
  if (out_desc) {
    *out_desc = desc;
  }
  if (out_element_size) {
    *out_element_size = ((size_t)bits * num_channels) / 8;
  }
  return hipSuccess;
}

static hipError_t iree_hip_array_destroy(struct hipArray_st* array) {
  iree_hal_streaming_context_t* context = array->context;
  const iree_hal_streaming_deviceptr_t device_ptr = array->device_ptr;
  array->magic = 0;
  array->context = NULL;
  array->buffer = NULL;
  array->device_ptr = 0;
  iree_status_t status =
      context && device_ptr
          ? iree_hal_streaming_memory_free_device(context, device_ptr)
          : iree_ok_status();
  iree_hal_streaming_context_release(context);
  iree_hip_array_lifetime_deinitialize(&array->lifetime);
  free(array);
  return iree_status_to_hip_result(status);
}

static void iree_hip_array_release(struct hipArray_st* array) {
  if (array) {
    iree_hip_array_lifetime_release(&array->lifetime);
  }
}

static hipError_t iree_hip_array_retain(hipArray_const_t array,
                                        struct hipArray_st** out) {
  if (out) {
    *out = NULL;
  }
  struct hipArray_st* array_info = NULL;
  if (!iree_hip_array_registry_lookup(array, &array_info) ||
      !array_info->context || !array_info->buffer || !array_info->device_ptr) {
    iree_hip_array_release(array_info);
    return hipErrorInvalidValue;
  }
#if defined(HRX_ENABLE_ARRAY_LEASE_TEST_HOOK)
  iree_hip_notify_array_lease_observer();
#endif  // HRX_ENABLE_ARRAY_LEASE_TEST_HOOK
  if (out) {
    *out = array_info;
  }
  return hipSuccess;
}

static hipError_t iree_hip_array_byte_range_to_elements_for_array(
    const struct hipArray_st* array_info, size_t byte_offset, size_t byte_width,
    size_t* out_element_offset, size_t* out_element_width) {
  if (out_element_offset) {
    *out_element_offset = 0;
  }
  if (out_element_width) {
    *out_element_width = 0;
  }
  if (!array_info) {
    return hipErrorInvalidValue;
  }
  if (array_info->element_size == 0 ||
      byte_offset % array_info->element_size != 0 ||
      byte_width % array_info->element_size != 0) {
    return hipErrorInvalidValue;
  }
  const size_t element_offset = byte_offset / array_info->element_size;
  const size_t element_width = byte_width / array_info->element_size;
  if (element_offset > array_info->extent.width ||
      element_width > array_info->extent.width - element_offset) {
    return hipErrorInvalidValue;
  }
  if (out_element_offset) {
    *out_element_offset = element_offset;
  }
  if (out_element_width) {
    *out_element_width = element_width;
  }
  return hipSuccess;
}

static hipError_t iree_hip_array_byte_range_to_elements(
    hipArray_const_t array, size_t byte_offset, size_t byte_width,
    size_t* out_element_offset, size_t* out_element_width) {
  struct hipArray_st* array_info = NULL;
  hipError_t result = iree_hip_array_retain(array, &array_info);
  if (result != hipSuccess) {
    return result;
  }
  result = iree_hip_array_byte_range_to_elements_for_array(
      array_info, byte_offset, byte_width, out_element_offset,
      out_element_width);
  iree_hip_array_release(array_info);
  return result;
}

static hipError_t iree_hip_array_row_device_pointer(
    const struct hipArray_st* array_info, size_t row_offset, size_t byte_offset,
    iree_hal_streaming_deviceptr_t* out_device_ptr) {
  *out_device_ptr = 0;
  if (!array_info || row_offset >= array_info->rows_per_slice ||
      byte_offset >= array_info->width_bytes) {
    return hipErrorInvalidValue;
  }
  iree_host_size_t row_start = 0;
  iree_host_size_t range_start = 0;
  if (IREE_UNLIKELY(
          !iree_host_size_checked_mul(row_offset, array_info->pitch,
                                      &row_start) ||
          !iree_host_size_checked_add(row_start, byte_offset, &range_start) ||
          range_start > array_info->allocation_size)) {
    return hipErrorInvalidValue;
  }
  if (IREE_UNLIKELY(!iree_device_size_checked_add(
          array_info->device_ptr, range_start, out_device_ptr))) {
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

static hipError_t iree_hip_array_enqueue_packed_row_copy(
    iree_hal_streaming_context_t* context, iree_hal_streaming_stream_t* stream,
    bool array_is_destination, iree_hal_streaming_deviceptr_t array_ptr,
    void* external_ptr, iree_hal_streaming_context_t* external_context,
    size_t byte_count, hipMemcpyKind kind) {
  if (array_is_destination && kind == hipMemcpyHostToDevice) {
    return iree_status_to_hip_result(iree_hal_streaming_memcpy_host_to_device(
        context, array_ptr, external_ptr, byte_count, stream));
  }
  if (!array_is_destination && kind == hipMemcpyDeviceToHost) {
    return iree_status_to_hip_result(iree_hal_streaming_memcpy_device_to_host(
        context, external_ptr, array_ptr, byte_count, stream));
  }
  if (kind == hipMemcpyDeviceToDevice || kind == hipMemcpyDeviceToDeviceNoCU) {
    const iree_hal_streaming_deviceptr_t dst =
        array_is_destination ? array_ptr
                             : (iree_hal_streaming_deviceptr_t)external_ptr;
    const iree_hal_streaming_deviceptr_t src =
        array_is_destination ? (iree_hal_streaming_deviceptr_t)external_ptr
                             : array_ptr;
    if (external_context != context) {
      return iree_hip_memcpy_peer_staged(
          array_is_destination ? context : external_context, (void*)dst,
          array_is_destination ? external_context : context, (const void*)src,
          byte_count, stream);
    }
    return iree_status_to_hip_result(iree_hal_streaming_memcpy_device_to_device(
        context, dst, src, byte_count, stream));
  }
  return hipErrorInvalidMemcpyDirection;
}

static hipError_t iree_hip_array_enqueue_packed_row_batch(
    struct hipArray_st* array_info, size_t row_offset, void* external_ptr,
    size_t external_offset, iree_hal_streaming_context_t* external_context,
    iree_hal_streaming_buffer_ref_t external_ref, size_t row_count,
    hipMemcpyKind kind, bool array_is_destination,
    iree_hal_streaming_stream_t* stream) {
  iree_hal_streaming_deviceptr_t array_ptr = 0;
  hipError_t result =
      iree_hip_array_row_device_pointer(array_info, row_offset, 0, &array_ptr);
  if (result != hipSuccess) {
    return result;
  }

  iree_hal_streaming_deviceptr_t batch_external_address = 0;
  if (IREE_UNLIKELY(!iree_device_size_checked_add(
          (iree_hal_streaming_deviceptr_t)external_ptr, external_offset,
          &batch_external_address))) {
    return hipErrorInvalidValue;
  }
  void* batch_external_ptr = (void*)batch_external_address;
  const iree_hal_streaming_buffer_ref_t array_ref = {
      .buffer = array_info->buffer,
      .offset = row_offset * array_info->pitch,
  };
  // Host registrations from another context are ordinary borrowed pointers
  // here; their HAL buffer need not be visible to the array's device.
  if (external_ref.buffer &&
      external_ref.buffer->memory_kind == IREE_HAL_STREAMING_MEMORY_KIND_HOST &&
      external_context != array_info->context) {
    external_ref = (iree_hal_streaming_buffer_ref_t){0};
    external_context = NULL;
  }
  if (external_ref.buffer) {
    external_ref.offset += external_offset;
  }
  const iree_hip_copy_endpoint_t array_endpoint = {
      .reference = array_ref,
      .context = array_info->context,
  };
  const iree_hip_copy_endpoint_t external_endpoint = {
      .reference = external_ref,
      .context = external_context,
  };
  const iree_hip_copy_endpoints_t endpoints = {
      .kind =
          kind == hipMemcpyDeviceToDeviceNoCU ? hipMemcpyDeviceToDevice : kind,
      .source = array_is_destination ? external_endpoint : array_endpoint,
      .target = array_is_destination ? array_endpoint : external_endpoint,
  };
  const iree_hal_transfer_region_t region = {
      .row_length = array_info->width_bytes,
      .row_count = row_count,
      .slice_count = 1,
      .source_strides = {array_is_destination ? array_info->width_bytes
                                              : array_info->pitch,
                         0},
      .target_strides = {array_is_destination ? array_info->pitch
                                              : array_info->width_bytes,
                         0},
  };
  return iree_status_to_hip_result(iree_hip_memcpy_execute(
      array_info->context, &endpoints,
      array_is_destination ? (void*)array_ptr : batch_external_ptr,
      array_is_destination ? batch_external_ptr : (const void*)array_ptr,
      &region, stream));
}

// Copies the selected 2D array slice as a packed byte stream. The allocation
// pitch is an implementation detail, so a range spanning rows must skip its
// padding rather than expose that padding to the caller. All fragments are
// recorded against one retained stream and complete at one terminal boundary.
// This keeps pageable destinations valid through failure cleanup without
// inserting a host wait between fragments.
static hipError_t iree_hip_array_copy_packed_rows(
    hipArray_const_t array, size_t byte_offset, size_t row_offset,
    void* external_ptr, size_t byte_count, hipMemcpyKind kind,
    bool array_is_destination, hipStream_t stream) {
  hipError_t preflight_result = iree_hip_synchronous_copy_capture_preflight();
  if (preflight_result != hipSuccess) {
    return preflight_result;
  }

  struct hipArray_st* array_info = NULL;
  hipError_t result = iree_hip_validate_memcpy_kind(kind);
  if (result != hipSuccess) {
    return result;
  }
  result = iree_hip_array_retain(array, &array_info);
  if (result != hipSuccess) {
    return result;
  }

  iree_host_size_t whole_row_byte_count = 0;
  iree_host_size_t remaining_byte_count = 0;
  if (!external_ptr || byte_offset > array_info->width_bytes ||
      (byte_count != 0 && byte_offset == array_info->width_bytes) ||
      row_offset >= array_info->rows_per_slice ||
      !iree_host_size_checked_mul(array_info->rows_per_slice - row_offset - 1,
                                  array_info->width_bytes,
                                  &whole_row_byte_count) ||
      !iree_host_size_checked_add(array_info->width_bytes - byte_offset,
                                  whole_row_byte_count,
                                  &remaining_byte_count) ||
      byte_count > remaining_byte_count) {
    iree_hip_array_release(array_info);
    return hipErrorInvalidValue;
  }
  if (byte_count == 0) {
    iree_hip_array_release(array_info);
    return hipSuccess;
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  result = iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (result != hipSuccess) {
    iree_hip_array_release(array_info);
    return result;
  }
  if (iree_hip_context_invalidate_visible_captures(resolved_stream.context)) {
    iree_hip_resolved_stream_release(&resolved_stream);
    iree_hip_array_release(array_info);
    return hipErrorStreamCaptureImplicit;
  }

  iree_hip_copy_endpoint_t external = iree_hip_copy_endpoint_resolve(
      array_info->context, external_ptr, /*search_foreign=*/true);
  iree_hal_streaming_context_t* external_context = external.context;
  const iree_hal_streaming_buffer_ref_t external_ref = external.reference;
  const bool external_is_device =
      external_ref.buffer && iree_hip_buffer_ref_is_device_memory(external_ref);
  if (!iree_hip_copy_endpoint_contains(&external, byte_count,
                                       external_is_device)) {
    iree_hip_copy_endpoint_deinitialize(array_info->context, &external);
    iree_hip_resolved_stream_release(&resolved_stream);
    iree_hip_array_release(array_info);
    return hipErrorInvalidValue;
  }
  if (kind == hipMemcpyDefault) {
    if (external_is_device) {
      kind = hipMemcpyDeviceToDevice;
    } else {
      kind =
          array_is_destination ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost;
    }
  }
  const bool direction_is_valid =
      (array_is_destination && kind == hipMemcpyHostToDevice &&
       !external_is_device) ||
      (!array_is_destination && kind == hipMemcpyDeviceToHost &&
       !external_is_device) ||
      ((kind == hipMemcpyDeviceToDevice ||
        kind == hipMemcpyDeviceToDeviceNoCU) &&
       external_is_device);
  if (!direction_is_valid) {
    result = hipErrorInvalidMemcpyDirection;
  }

  if (result == hipSuccess) {
    result = iree_hip_order_legacy_stream_dependencies(resolved_stream.context,
                                                       resolved_stream.stream);
  }

  iree_hal_streaming_stream_t* recording_stream = resolved_stream.stream;
  if (result == hipSuccess && array_info->context != resolved_stream.context) {
    result = iree_status_to_hip_result(
        iree_hal_streaming_stream_synchronize(resolved_stream.stream));
    recording_stream = NULL;
  }

  bool attempted_work = false;
  size_t external_offset = 0;
  size_t current_row = row_offset;
  size_t remaining = byte_count;
  const size_t first_row_byte_count =
      byte_offset == 0 ? 0
                       : (remaining < array_info->width_bytes - byte_offset
                              ? remaining
                              : array_info->width_bytes - byte_offset);
  if (result == hipSuccess && first_row_byte_count != 0) {
    iree_hal_streaming_deviceptr_t array_ptr = 0;
    result = iree_hip_array_row_device_pointer(array_info, current_row,
                                               byte_offset, &array_ptr);
    if (result == hipSuccess) {
      attempted_work = true;
      result = iree_hip_array_enqueue_packed_row_copy(
          array_info->context, recording_stream, array_is_destination,
          array_ptr, (uint8_t*)external_ptr, external_context,
          first_row_byte_count, kind);
    }
    external_offset = first_row_byte_count;
    remaining -= first_row_byte_count;
    ++current_row;
  }

  const size_t full_row_count = remaining / array_info->width_bytes;
  if (result == hipSuccess && full_row_count != 0) {
    iree_host_size_t full_row_byte_count = 0;
    if (IREE_UNLIKELY(!iree_host_size_checked_mul(
            full_row_count, array_info->width_bytes, &full_row_byte_count))) {
      result = hipErrorInvalidValue;
    } else {
      attempted_work = true;
      result = iree_hip_array_enqueue_packed_row_batch(
          array_info, current_row, external_ptr, external_offset,
          external_context, external_ref, full_row_count, kind,
          array_is_destination, recording_stream);
    }
    external_offset += full_row_byte_count;
    remaining -= full_row_byte_count;
    current_row += full_row_count;
  }

  if (result == hipSuccess && remaining != 0) {
    iree_hal_streaming_deviceptr_t array_ptr = 0;
    result = iree_hip_array_row_device_pointer(array_info, current_row, 0,
                                               &array_ptr);
    if (result == hipSuccess) {
      attempted_work = true;
      result = iree_hip_array_enqueue_packed_row_copy(
          array_info->context, recording_stream, array_is_destination,
          array_ptr, (uint8_t*)external_ptr + external_offset, external_context,
          remaining, kind);
    }
  }

  if (result == hipSuccess && attempted_work && recording_stream) {
    result = iree_status_to_hip_result(
        iree_hal_streaming_stream_flush(recording_stream));
  }

  const bool device_to_device =
      kind == hipMemcpyDeviceToDevice || kind == hipMemcpyDeviceToDeviceNoCU;
  if (attempted_work && (result != hipSuccess || !device_to_device)) {
    iree_status_t synchronize_status =
        !stream || stream == hipStreamLegacy || !recording_stream
            ? iree_hal_streaming_context_synchronize(array_info->context)
            : iree_hal_streaming_stream_synchronize(recording_stream);
    hipError_t synchronize_result =
        iree_status_to_hip_result(synchronize_status);
    if (result == hipSuccess) {
      result = synchronize_result;
    }
  }
  iree_hip_copy_endpoint_deinitialize(array_info->context, &external);
  iree_hip_resolved_stream_release(&resolved_stream);
  iree_hip_array_release(array_info);
  return result;
}

static hipError_t iree_hip_array_legacy_row_range(
    hipArray_const_t array, size_t byte_offset, size_t byte_count,
    struct hipArray_st** out_array,
    iree_hal_streaming_deviceptr_t* out_device_ptr) {
  if (!out_array) {
    return hipErrorInvalidValue;
  }
  *out_array = NULL;
  if (out_device_ptr) {
    *out_device_ptr = 0;
  }
  if (!array) {
    return hipErrorInvalidValue;
  }
  struct hipArray_st* array_info = NULL;
  hipError_t result = iree_hip_array_retain(array, &array_info);
  if (result != hipSuccess) {
    return result;
  }
  if (byte_offset > array_info->width_bytes ||
      byte_count > array_info->width_bytes - byte_offset) {
    iree_hip_array_release(array_info);
    return hipErrorInvalidValue;
  }
  *out_array = array_info;
  if (out_device_ptr) {
    *out_device_ptr = array_info->device_ptr + byte_offset;
  }
  return hipSuccess;
}

// Gives exact-DSO tests a deterministic point at which every legacy array
// lookup has completed and its lease must still cover generic copy dispatch.
static void iree_hip_array_legacy_copy_notify_lease_observer(void) {
#if defined(HRX_ENABLE_ARRAY_LEASE_TEST_HOOK)
  iree_hip_notify_array_lease_observer();
#endif  // HRX_ENABLE_ARRAY_LEASE_TEST_HOOK
}

static hipError_t iree_hip_memcpy2d_array_to_3d_params(
    const hip_Memcpy2D* copy, hipMemcpy3DParms* out_params) {
  if (!copy || !out_params) {
    return hipErrorInvalidValue;
  }
  memset(out_params, 0, sizeof(*out_params));

  const bool src_is_array = copy->srcMemoryType == hipMemoryTypeArray;
  const bool dst_is_array = copy->dstMemoryType == hipMemoryTypeArray;
  if (!src_is_array && !dst_is_array) {
    return hipErrorInvalidValue;
  }

  size_t array_width_elements = 0;
  bool array_width_set = false;
  if (src_is_array) {
    struct hipArray_st* src_array = NULL;
    hipError_t result =
        iree_hip_array_retain((hipArray_const_t)copy->srcArray, &src_array);
    if (result != hipSuccess) {
      return result;
    }
    size_t src_element_offset = 0;
    size_t src_element_width = 0;
    result = iree_hip_array_byte_range_to_elements_for_array(
        src_array, copy->srcXInBytes, copy->WidthInBytes, &src_element_offset,
        &src_element_width);
    if (result != hipSuccess) {
      iree_hip_array_release(src_array);
      return result;
    }
    if (copy->Height != 0 &&
        (copy->srcY >= src_array->extent.height ||
         copy->Height > src_array->extent.height - copy->srcY)) {
      iree_hip_array_release(src_array);
      return hipErrorInvalidValue;
    }
    out_params->srcArray = copy->srcArray;
    out_params->srcPos.x = src_element_offset;
    out_params->srcPos.y = copy->srcY;
    array_width_elements = src_element_width;
    array_width_set = true;
    iree_hip_array_release(src_array);
  } else {
    const void* src = NULL;
    switch (copy->srcMemoryType) {
      case hipMemoryTypeHost:
        src = copy->srcHost;
        break;
      case hipMemoryTypeDevice:
      case hipMemoryTypeUnified:
        src = copy->srcDevice;
        break;
      default:
        return hipErrorInvalidValue;
    }
    if ((copy->WidthInBytes != 0 || copy->Height != 0) && !src) {
      return hipErrorInvalidValue;
    }
    iree_host_size_t src_width = 0;
    iree_host_size_t src_height = 0;
    if (IREE_UNLIKELY(!iree_host_size_checked_add(
                          copy->srcXInBytes, copy->WidthInBytes, &src_width) ||
                      !iree_host_size_checked_add(copy->srcY, copy->Height,
                                                  &src_height))) {
      return hipErrorInvalidValue;
    }
    if (copy->WidthInBytes != 0 && src_width > copy->srcPitch) {
      return hipErrorInvalidValue;
    }
    out_params->srcPtr.ptr = (void*)src;
    out_params->srcPtr.pitch = copy->srcPitch;
    out_params->srcPtr.xsize = src_width;
    out_params->srcPtr.ysize = src_height;
    out_params->srcPos.x = copy->srcXInBytes;
    out_params->srcPos.y = copy->srcY;
  }

  if (dst_is_array) {
    struct hipArray_st* dst_array = NULL;
    hipError_t result =
        iree_hip_array_retain((hipArray_const_t)copy->dstArray, &dst_array);
    if (result != hipSuccess) {
      return result;
    }
    size_t dst_element_offset = 0;
    size_t dst_element_width = 0;
    result = iree_hip_array_byte_range_to_elements_for_array(
        dst_array, copy->dstXInBytes, copy->WidthInBytes, &dst_element_offset,
        &dst_element_width);
    if (result != hipSuccess) {
      iree_hip_array_release(dst_array);
      return result;
    }
    if (copy->Height != 0 &&
        (copy->dstY >= dst_array->extent.height ||
         copy->Height > dst_array->extent.height - copy->dstY)) {
      iree_hip_array_release(dst_array);
      return hipErrorInvalidValue;
    }
    if (array_width_set && array_width_elements != dst_element_width) {
      iree_hip_array_release(dst_array);
      return hipErrorInvalidValue;
    }
    out_params->dstArray = copy->dstArray;
    out_params->dstPos.x = dst_element_offset;
    out_params->dstPos.y = copy->dstY;
    array_width_elements = dst_element_width;
    array_width_set = true;
    iree_hip_array_release(dst_array);
  } else {
    void* dst = NULL;
    switch (copy->dstMemoryType) {
      case hipMemoryTypeHost:
        dst = copy->dstHost;
        break;
      case hipMemoryTypeDevice:
      case hipMemoryTypeUnified:
        dst = copy->dstDevice;
        break;
      default:
        return hipErrorInvalidValue;
    }
    if ((copy->WidthInBytes != 0 || copy->Height != 0) && !dst) {
      return hipErrorInvalidValue;
    }
    iree_host_size_t dst_width = 0;
    iree_host_size_t dst_height = 0;
    if (IREE_UNLIKELY(!iree_host_size_checked_add(
                          copy->dstXInBytes, copy->WidthInBytes, &dst_width) ||
                      !iree_host_size_checked_add(copy->dstY, copy->Height,
                                                  &dst_height))) {
      return hipErrorInvalidValue;
    }
    if (copy->WidthInBytes != 0 && dst_width > copy->dstPitch) {
      return hipErrorInvalidValue;
    }
    out_params->dstPtr.ptr = dst;
    out_params->dstPtr.pitch = copy->dstPitch;
    out_params->dstPtr.xsize = dst_width;
    out_params->dstPtr.ysize = dst_height;
    out_params->dstPos.x = copy->dstXInBytes;
    out_params->dstPos.y = copy->dstY;
  }

  out_params->extent.width =
      array_width_set ? array_width_elements : copy->WidthInBytes;
  out_params->extent.height = copy->Height;
  out_params->extent.depth = 1;

  if (copy->srcMemoryType == hipMemoryTypeUnified ||
      copy->dstMemoryType == hipMemoryTypeUnified) {
    out_params->kind = hipMemcpyDefault;
  } else if (copy->srcMemoryType == hipMemoryTypeHost &&
             copy->dstMemoryType == hipMemoryTypeHost) {
    out_params->kind = hipMemcpyHostToHost;
  } else if (copy->srcMemoryType == hipMemoryTypeHost) {
    out_params->kind = hipMemcpyHostToDevice;
  } else if (copy->dstMemoryType == hipMemoryTypeHost) {
    out_params->kind = hipMemcpyDeviceToHost;
  } else {
    out_params->kind = hipMemcpyDeviceToDevice;
  }
  return hipSuccess;
}

static hipError_t iree_hip_array_create(hipArray_t* array,
                                        const hipChannelFormatDesc* desc,
                                        hipExtent extent, unsigned int flags) {
  if (!array || !desc || extent.width == 0) {
    return hipErrorInvalidValue;
  }
  *array = NULL;

  size_t element_size = 0;
  hipArray_Format format = 0;
  unsigned int num_channels = 0;
  hipError_t element_result = iree_hip_array_desc_to_format(
      desc, &format, &num_channels, &element_size);
  if (element_result != hipSuccess) {
    return element_result;
  }
  if (flags != hipArrayDefault) {
    return hipErrorInvalidValue;
  }
  hipError_t extent_result = iree_hip_array_validate_extent_limits(extent);
  if (extent_result != hipSuccess) {
    return extent_result;
  }

  const hipExtent public_extent = extent;
  if (extent.height == 0) {
    extent.height = 1;
  }
  if (extent.depth == 0) {
    extent.depth = 1;
  }

  iree_host_size_t width_bytes = 0;
  iree_host_size_t slice_pitch = 0;
  iree_host_size_t allocation_size = 0;
  if (IREE_UNLIKELY(!iree_host_size_checked_mul(extent.width, element_size,
                                                &width_bytes) ||
                    !iree_host_size_checked_mul(width_bytes, extent.height,
                                                &slice_pitch) ||
                    !iree_host_size_checked_mul(slice_pitch, extent.depth,
                                                &allocation_size))) {
    return hipErrorOutOfMemory;
  }

  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    return init_result;
  }

  iree_hal_streaming_buffer_t* buffer = NULL;
  iree_status_t status = iree_hal_streaming_memory_allocate_device(
      context, allocation_size, 0, &buffer);
  if (!iree_status_is_ok(status)) {
    return iree_status_to_hip_result(status);
  }

  struct hipArray_st* new_array =
      (struct hipArray_st*)calloc(1, sizeof(*new_array));
  if (!new_array) {
    iree_status_ignore(
        iree_hal_streaming_memory_free_device(context, buffer->device_ptr));
    return hipErrorOutOfMemory;
  }

  new_array->magic = IREE_HIP_ARRAY_MAGIC;
  iree_hip_array_lifetime_initialize(&new_array->lifetime);
  new_array->desc = *desc;
  new_array->public_extent = public_extent;
  new_array->extent = extent;
  new_array->format = format;
  new_array->num_channels = num_channels;
  new_array->flags = flags;
  new_array->context = context;
  iree_hal_streaming_context_retain(context);
  new_array->buffer = buffer;
  new_array->device_ptr = buffer->device_ptr;
  new_array->element_size = element_size;
  new_array->width_bytes = width_bytes;
  new_array->pitch = width_bytes;
  new_array->rows_per_slice = extent.height;
  new_array->slice_pitch = slice_pitch;
  new_array->allocation_size = allocation_size;
  iree_hip_array_registry_insert(new_array);
  *array = new_array;
  return hipSuccess;
}

// Translates array coordinates into backing-allocation coordinates while
// preserving any array references transferred by a validating caller. Missing
// references are acquired here and all references are released on failure.
static hipError_t iree_hip_resolve_memcpy3d_array_params_retained(
    const hipMemcpy3DParms* params, hipMemcpy3DParms* out_params,
    iree_hip_memcpy3d_array_ownership_t* out_ownership) {
  if (!params || !out_params || !out_ownership) {
    return hipErrorInvalidValue;
  }
  *out_params = *params;
  struct hipArray_st* src_array = out_ownership->src_array;
  struct hipArray_st* dst_array = out_ownership->dst_array;
  hipError_t result = hipSuccess;
  if (params->srcArray) {
    if (params->srcPtr.ptr) {
      result = hipErrorInvalidValue;
    } else if (src_array && (hipArray_const_t)src_array !=
                                (hipArray_const_t)params->srcArray) {
      result = hipErrorInvalidValue;
    } else if (!src_array) {
      result =
          iree_hip_array_retain((hipArray_const_t)params->srcArray, &src_array);
    }
  } else if (src_array) {
    result = hipErrorInvalidValue;
  }
  if (result == hipSuccess && params->dstArray) {
    if (params->dstPtr.ptr) {
      result = hipErrorInvalidValue;
    } else if (dst_array && dst_array != params->dstArray) {
      result = hipErrorInvalidValue;
    } else if (!dst_array) {
      result =
          iree_hip_array_retain((hipArray_const_t)params->dstArray, &dst_array);
    }
  } else if (result == hipSuccess && dst_array) {
    result = hipErrorInvalidValue;
  }
  if (result == hipSuccess && src_array && dst_array) {
    if (src_array->element_size != dst_array->element_size) {
      result = hipErrorInvalidValue;
    }
  }
  if (result == hipSuccess && (src_array || dst_array)) {
    const size_t element_size =
        dst_array ? dst_array->element_size : src_array->element_size;
    iree_host_size_t width_bytes = 0;
    if (IREE_UNLIKELY(!iree_host_size_checked_mul(
            params->extent.width, element_size, &width_bytes))) {
      result = hipErrorInvalidValue;
    } else {
      out_params->extent.width = width_bytes;
    }
  }
  if (result == hipSuccess && src_array) {
    iree_host_size_t src_x_in_bytes = 0;
    if (IREE_UNLIKELY(!iree_host_size_checked_mul(
            params->srcPos.x, src_array->element_size, &src_x_in_bytes))) {
      result = hipErrorInvalidValue;
    } else {
      out_params->srcArray = NULL;
      out_params->srcPos.x = src_x_in_bytes;
      out_params->srcPtr.ptr = (void*)src_array->device_ptr;
      out_params->srcPtr.pitch = src_array->pitch;
      out_params->srcPtr.xsize = src_array->width_bytes;
      out_params->srcPtr.ysize = src_array->rows_per_slice;
    }
  }
  if (result == hipSuccess && dst_array) {
    iree_host_size_t dst_x_in_bytes = 0;
    if (IREE_UNLIKELY(!iree_host_size_checked_mul(
            params->dstPos.x, dst_array->element_size, &dst_x_in_bytes))) {
      result = hipErrorInvalidValue;
    } else {
      out_params->dstArray = NULL;
      out_params->dstPos.x = dst_x_in_bytes;
      out_params->dstPtr.ptr = (void*)dst_array->device_ptr;
      out_params->dstPtr.pitch = dst_array->pitch;
      out_params->dstPtr.xsize = dst_array->width_bytes;
      out_params->dstPtr.ysize = dst_array->rows_per_slice;
    }
  }
  if (result == hipSuccess) {
    out_ownership->src_array = src_array;
    out_ownership->dst_array = dst_array;
  } else {
    out_ownership->src_array = src_array;
    out_ownership->dst_array = dst_array;
    iree_hip_memcpy3d_array_ownership_release(out_ownership);
  }
  return result;
}

static hipError_t iree_hip_resolve_memcpy3d_array_params(
    const hipMemcpy3DParms* params, hipMemcpy3DParms* out_params) {
  iree_hip_memcpy3d_array_ownership_t ownership = {0};
  hipError_t result = iree_hip_resolve_memcpy3d_array_params_retained(
      params, out_params, &ownership);
  iree_hip_memcpy3d_array_ownership_release(&ownership);
  return result;
}

static hipError_t iree_hip_retain_2d_array_region(
    hipArray_const_t array, size_t byte_offset, size_t row_offset,
    size_t byte_width, size_t row_count, size_t* out_element_offset,
    size_t* out_element_width, struct hipArray_st** out_array) {
  *out_array = NULL;
  if (!array) {
    return hipErrorInvalidHandle;
  }
  struct hipArray_st* array_info = NULL;
  hipError_t result = iree_hip_array_retain(array, &array_info);
  if (result != hipSuccess) {
    return result;
  }
  result = iree_hip_array_byte_range_to_elements_for_array(
      array_info, byte_offset, byte_width, out_element_offset,
      out_element_width);
  if (result == hipSuccess &&
      (row_offset > array_info->extent.height ||
       row_count > array_info->extent.height - row_offset)) {
    result = hipErrorInvalidValue;
  }
  if (result == hipSuccess) {
    *out_array = array_info;
  } else {
    iree_hip_array_release(array_info);
  }
  return result;
}

// Validates direction, source buffer shape, and destination array in public API
// order and transfers the retained array into |out_ownership|.
static hipError_t iree_hip_prepare_memcpy2d_to_array(
    hipArray_t dst, size_t dst_byte_offset, size_t dst_row_offset,
    const void* src, size_t src_pitch, size_t width, size_t height,
    hipMemcpyKind kind, hipMemcpy3DParms* out_params,
    iree_hip_memcpy3d_array_ownership_t* out_ownership) {
  memset(out_ownership, 0, sizeof(*out_ownership));
  hipError_t result = iree_hip_validate_memcpy_kind(kind);
  if (result != hipSuccess) {
    return result;
  }
  if (!src) {
    return hipErrorInvalidValue;
  }
  if (src_pitch == 0 || src_pitch < width) {
    return hipErrorInvalidPitchValue;
  }
  size_t element_offset = 0;
  size_t element_width = 0;
  result = iree_hip_retain_2d_array_region(
      (hipArray_const_t)dst, dst_byte_offset, dst_row_offset, width, height,
      &element_offset, &element_width, &out_ownership->dst_array);
  if (result != hipSuccess) {
    return result;
  }

  memset(out_params, 0, sizeof(*out_params));
  out_params->srcPtr.ptr = (void*)src;
  out_params->srcPtr.pitch = src_pitch;
  out_params->srcPtr.xsize = width;
  out_params->srcPtr.ysize = height;
  out_params->dstArray = dst;
  out_params->dstPos.x = element_offset;
  out_params->dstPos.y = dst_row_offset;
  out_params->extent.width = element_width;
  out_params->extent.height = height;
  out_params->extent.depth = 1;
  out_params->kind = kind;
  return hipSuccess;
}

// Validates direction, source array, and destination buffer shape in public API
// order and transfers the retained array into |out_ownership|.
static hipError_t iree_hip_prepare_memcpy2d_from_array(
    void* dst, size_t dst_pitch, hipArray_const_t src, size_t src_byte_offset,
    size_t src_row_offset, size_t width, size_t height, hipMemcpyKind kind,
    hipMemcpy3DParms* out_params,
    iree_hip_memcpy3d_array_ownership_t* out_ownership) {
  memset(out_ownership, 0, sizeof(*out_ownership));
  hipError_t result = iree_hip_validate_memcpy_kind(kind);
  if (result != hipSuccess) {
    return result;
  }
  size_t element_offset = 0;
  size_t element_width = 0;
  result = iree_hip_retain_2d_array_region(
      src, src_byte_offset, src_row_offset, width, height, &element_offset,
      &element_width, &out_ownership->src_array);
  if (result != hipSuccess) {
    return result;
  }
  if (!dst) {
    iree_hip_memcpy3d_array_ownership_release(out_ownership);
    return hipErrorInvalidValue;
  }
  if (dst_pitch == 0 || dst_pitch < width) {
    iree_hip_memcpy3d_array_ownership_release(out_ownership);
    return hipErrorInvalidPitchValue;
  }

  memset(out_params, 0, sizeof(*out_params));
  out_params->srcArray = (hipArray_t)src;
  out_params->srcPos.x = element_offset;
  out_params->srcPos.y = src_row_offset;
  out_params->dstPtr.ptr = dst;
  out_params->dstPtr.pitch = dst_pitch;
  out_params->dstPtr.xsize = width;
  out_params->dstPtr.ysize = height;
  out_params->extent.width = element_width;
  out_params->extent.height = height;
  out_params->extent.depth = 1;
  out_params->kind = kind;
  return hipSuccess;
}

typedef struct iree_hip_capture_memcpy2d_array_t {
  // Array operand supplied by the public API.
  hipArray_const_t array;
  // External pointer operand supplied by the public API.
  void* external_pointer;
  // Byte offset within the first array row.
  size_t array_byte_offset;
  // First array row selected by the operation.
  size_t array_row_offset;
  // Row pitch of the external pointer in bytes.
  size_t external_pitch;
  // Number of bytes copied from each row.
  size_t width;
  // Number of rows copied.
  size_t height;
  // Requested memory-copy direction.
  hipMemcpyKind kind;
  // True when the array is the destination operand.
  bool array_is_destination;
  // Exact HIP result produced by capture-time preparation or recording.
  hipError_t result;
} iree_hip_capture_memcpy2d_array_t;

static iree_status_t iree_hip_capture_record_memcpy2d_array_node(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, void* user_data,
    iree_hal_streaming_graph_node_t** out_terminal_node) {
  iree_hip_capture_memcpy2d_array_t* capture =
      (iree_hip_capture_memcpy2d_array_t*)user_data;
  hipMemcpy3DParms params = {0};
  iree_hip_memcpy3d_array_ownership_t ownership = {0};
  if (capture->array_is_destination) {
    capture->result = iree_hip_prepare_memcpy2d_to_array(
        (hipArray_t)capture->array, capture->array_byte_offset,
        capture->array_row_offset, capture->external_pointer,
        capture->external_pitch, capture->width, capture->height, capture->kind,
        &params, &ownership);
  } else {
    capture->result = iree_hip_prepare_memcpy2d_from_array(
        capture->external_pointer, capture->external_pitch, capture->array,
        capture->array_byte_offset, capture->array_row_offset, capture->width,
        capture->height, capture->kind, &params, &ownership);
  }
  if (capture->result == hipSuccess) {
    hipGraphNode_t node = NULL;
    capture->result = iree_hip_graph_add_memcpy_node(
        graph, (const hipGraphNode_t*)dependencies, dependency_count, &params,
        &node);
    if (capture->result == hipSuccess) {
      *out_terminal_node = (iree_hal_streaming_graph_node_t*)node;
    }
  }
  iree_hip_memcpy3d_array_ownership_release(&ownership);
  return capture->result == hipSuccess
             ? iree_ok_status()
             : iree_make_status(IREE_STATUS_ABORTED,
                                "captured 2D array copy construction failed");
}

static hipError_t iree_hip_capture_memcpy2d_array_node(
    iree_hal_streaming_stream_t* stream, hipArray_const_t array,
    size_t array_byte_offset, size_t array_row_offset, void* external_pointer,
    size_t external_pitch, size_t width, size_t height, hipMemcpyKind kind,
    bool array_is_destination, bool* out_was_capturing) {
  *out_was_capturing = false;
  if (!iree_hal_streaming_context_has_capture_streams(stream->context)) {
    return hipSuccess;
  }
  if (width == 0 || height == 0) {
    return iree_status_to_hip_result(
        iree_hal_streaming_capture_try_record_noop(stream, out_was_capturing));
  }

  iree_hip_capture_memcpy2d_array_t capture = {
      .array = array,
      .external_pointer = external_pointer,
      .array_byte_offset = array_byte_offset,
      .array_row_offset = array_row_offset,
      .external_pitch = external_pitch,
      .width = width,
      .height = height,
      .kind = kind,
      .array_is_destination = array_is_destination,
      .result = hipSuccess,
  };
  iree_status_t status = iree_hal_streaming_capture_try_record_node(
      stream, iree_hip_capture_record_memcpy2d_array_node, &capture,
      out_was_capturing);
  if (capture.result != hipSuccess) {
    iree_status_ignore(status);
    return capture.result;
  }
  return iree_status_to_hip_result(status);
}

static hipError_t iree_hip_memcpy2d_to_array_internal(
    hipArray_t dst, size_t dst_byte_offset, size_t dst_row_offset,
    const void* src, size_t src_pitch, size_t width, size_t height,
    hipMemcpyKind kind, hipStream_t stream, bool is_async) {
  iree_hip_resolved_stream_t resolved_stream = {0};
  if (is_async) {
    hipError_t stream_result =
        iree_hip_resolve_registered_stream(stream, &resolved_stream);
    if (stream_result != hipSuccess) {
      return stream_result;
    }
    bool was_capturing = false;
    hipError_t capture_result = iree_hip_capture_memcpy2d_array_node(
        resolved_stream.stream, (hipArray_const_t)dst, dst_byte_offset,
        dst_row_offset, (void*)src, src_pitch, width, height, kind,
        /*array_is_destination=*/true, &was_capturing);
    if (capture_result != hipSuccess || was_capturing) {
      iree_hip_resolved_stream_release(&resolved_stream);
      return capture_result;
    }
  } else {
    hipError_t preflight_result = iree_hip_synchronous_copy_capture_preflight();
    if (preflight_result != hipSuccess) {
      return preflight_result;
    }
  }
  hipMemcpy3DParms params = {0};
  iree_hip_memcpy3d_array_ownership_t ownership = {0};
  hipError_t result = iree_hip_prepare_memcpy2d_to_array(
      dst, dst_byte_offset, dst_row_offset, src, src_pitch, width, height, kind,
      &params, &ownership);
  if (result == hipSuccess) {
    result = iree_hip_memcpy3d_internal(&params, stream, is_async,
                                        is_async ? &resolved_stream : NULL,
                                        &ownership);
  }
  iree_hip_resolved_stream_release(&resolved_stream);
  return result;
}

static hipError_t iree_hip_memcpy2d_from_array_internal(
    void* dst, size_t dst_pitch, hipArray_const_t src, size_t src_byte_offset,
    size_t src_row_offset, size_t width, size_t height, hipMemcpyKind kind,
    hipStream_t stream, bool is_async) {
  iree_hip_resolved_stream_t resolved_stream = {0};
  if (is_async) {
    hipError_t stream_result =
        iree_hip_resolve_registered_stream(stream, &resolved_stream);
    if (stream_result != hipSuccess) {
      return stream_result;
    }
    bool was_capturing = false;
    hipError_t capture_result = iree_hip_capture_memcpy2d_array_node(
        resolved_stream.stream, src, src_byte_offset, src_row_offset, dst,
        dst_pitch, width, height, kind, /*array_is_destination=*/false,
        &was_capturing);
    if (capture_result != hipSuccess || was_capturing) {
      iree_hip_resolved_stream_release(&resolved_stream);
      return capture_result;
    }
  } else {
    hipError_t preflight_result = iree_hip_synchronous_copy_capture_preflight();
    if (preflight_result != hipSuccess) {
      return preflight_result;
    }
  }
  hipMemcpy3DParms params = {0};
  iree_hip_memcpy3d_array_ownership_t ownership = {0};
  hipError_t result = iree_hip_prepare_memcpy2d_from_array(
      dst, dst_pitch, src, src_byte_offset, src_row_offset, width, height, kind,
      &params, &ownership);
  if (result == hipSuccess) {
    result = iree_hip_memcpy3d_internal(&params, stream, is_async,
                                        is_async ? &resolved_stream : NULL,
                                        &ownership);
  }
  iree_hip_resolved_stream_release(&resolved_stream);
  return result;
}

static hipStream_t iree_hip_spt_stream_or_explicit(hipStream_t stream) {
  return !stream || stream == hipStreamLegacy || stream == hipStreamPerThread
             ? hipStreamPerThread
             : stream;
}

HIPAPI hipError_t hipMemcpy2DToArrayAsync(hipArray_t dst, size_t wOffset,
                                          size_t hOffset, const void* src,
                                          size_t spitch, size_t width,
                                          size_t height, hipMemcpyKind kind,
                                          hipStream_t stream) {
  HIP_API_BEGIN();
  hipError_t result = iree_hip_memcpy2d_to_array_internal(
      dst, wOffset, hOffset, src, spitch, width, height, kind, stream,
      /*is_async=*/true);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemcpy2DToArrayAsync_spt(hipArray_t dst, size_t wOffset,
                                              size_t hOffset, const void* src,
                                              size_t spitch, size_t width,
                                              size_t height, hipMemcpyKind kind,
                                              hipStream_t stream) {
  HIP_API_BEGIN();
  hipError_t result = iree_hip_memcpy2d_to_array_internal(
      dst, wOffset, hOffset, src, spitch, width, height, kind,
      iree_hip_spt_stream_or_explicit(stream), /*is_async=*/true);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemcpy2DToArray(hipArray_t dst, size_t wOffset,
                                     size_t hOffset, const void* src,
                                     size_t spitch, size_t width, size_t height,
                                     hipMemcpyKind kind) {
  HIP_API_BEGIN();
  hipError_t result = iree_hip_memcpy2d_to_array_internal(
      dst, wOffset, hOffset, src, spitch, width, height, kind,
      /*stream=*/NULL, /*is_async=*/false);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemcpy2DToArray_spt(hipArray_t dst, size_t wOffset,
                                         size_t hOffset, const void* src,
                                         size_t spitch, size_t width,
                                         size_t height, hipMemcpyKind kind) {
  HIP_API_BEGIN();
  hipError_t result = iree_hip_memcpy2d_to_array_internal(
      dst, wOffset, hOffset, src, spitch, width, height, kind,
      hipStreamPerThread, /*is_async=*/false);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemcpy2DFromArrayAsync(void* dst, size_t dpitch,
                                            hipArray_const_t src,
                                            size_t wOffset, size_t hOffset,
                                            size_t width, size_t height,
                                            hipMemcpyKind kind,
                                            hipStream_t stream) {
  HIP_API_BEGIN();
  hipError_t result = iree_hip_memcpy2d_from_array_internal(
      dst, dpitch, src, wOffset, hOffset, width, height, kind, stream,
      /*is_async=*/true);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemcpy2DFromArrayAsync_spt(void* dst, size_t dpitch,
                                                hipArray_const_t src,
                                                size_t wOffset, size_t hOffset,
                                                size_t width, size_t height,
                                                hipMemcpyKind kind,
                                                hipStream_t stream) {
  HIP_API_BEGIN();
  hipError_t result = iree_hip_memcpy2d_from_array_internal(
      dst, dpitch, src, wOffset, hOffset, width, height, kind,
      iree_hip_spt_stream_or_explicit(stream), /*is_async=*/true);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemcpy2DFromArray(void* dst, size_t dpitch,
                                       hipArray_const_t src, size_t wOffset,
                                       size_t hOffset, size_t width,
                                       size_t height, hipMemcpyKind kind) {
  HIP_API_BEGIN();
  hipError_t result = iree_hip_memcpy2d_from_array_internal(
      dst, dpitch, src, wOffset, hOffset, width, height, kind,
      /*stream=*/NULL, /*is_async=*/false);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemcpy2DFromArray_spt(void* dst, size_t dpitch,
                                           hipArray_const_t src, size_t wOffset,
                                           size_t hOffset, size_t width,
                                           size_t height, hipMemcpyKind kind) {
  HIP_API_BEGIN();
  hipError_t result = iree_hip_memcpy2d_from_array_internal(
      dst, dpitch, src, wOffset, hOffset, width, height, kind,
      hipStreamPerThread, /*is_async=*/false);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemcpy2DArrayToArray(hipArray_t dst, size_t wOffsetDst,
                                          size_t hOffsetDst,
                                          hipArray_const_t src,
                                          size_t wOffsetSrc, size_t hOffsetSrc,
                                          size_t width, size_t height,
                                          hipMemcpyKind kind) {
  HIP_API_BEGIN();
  if (!dst || !src) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (width == 0 || height == 0) {
    HIP_RETURN_ERROR(hipSuccess);
  }
  size_t src_element_offset = 0;
  size_t src_element_width = 0;
  hipError_t range_result = iree_hip_array_byte_range_to_elements(
      src, wOffsetSrc, width, &src_element_offset, &src_element_width);
  if (range_result != hipSuccess) {
    HIP_RETURN_ERROR(range_result);
  }
  size_t dst_element_offset = 0;
  size_t dst_element_width = 0;
  range_result = iree_hip_array_byte_range_to_elements(
      (hipArray_const_t)dst, wOffsetDst, width, &dst_element_offset,
      &dst_element_width);
  if (range_result != hipSuccess || src_element_width != dst_element_width) {
    HIP_RETURN_ERROR(range_result == hipSuccess ? hipErrorInvalidValue
                                                : range_result);
  }
  hipMemcpy3DParms params = {0};
  params.srcArray = (hipArray_t)src;
  params.srcPos.x = src_element_offset;
  params.srcPos.y = hOffsetSrc;
  params.dstArray = dst;
  params.dstPos.x = dst_element_offset;
  params.dstPos.y = hOffsetDst;
  params.extent.width = src_element_width;
  params.extent.height = height;
  params.extent.depth = 1;
  params.kind = kind;
  HIP_RETURN_ERROR(hipMemcpy3D(&params));
}

HIPAPI hipError_t hipMemcpyToArray(hipArray_t dst, size_t wOffset,
                                   size_t hOffset, const void* src,
                                   size_t count, hipMemcpyKind kind) {
  HIP_API_BEGIN();
  hipError_t result = iree_hip_array_copy_packed_rows(
      (hipArray_const_t)dst, wOffset, hOffset, (void*)src, count, kind,
      /*array_is_destination=*/true, /*stream=*/NULL);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemcpyFromArray(void* dst, hipArray_const_t srcArray,
                                     size_t wOffset, size_t hOffset,
                                     size_t count, hipMemcpyKind kind) {
  HIP_API_BEGIN();
  hipError_t result = iree_hip_array_copy_packed_rows(
      srcArray, wOffset, hOffset, dst, count, kind,
      /*array_is_destination=*/false, /*stream=*/NULL);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemcpyFromArray_spt(void* dst, hipArray_const_t srcArray,
                                         size_t wOffset, size_t hOffset,
                                         size_t count, hipMemcpyKind kind) {
  HIP_API_BEGIN();
  hipError_t result = iree_hip_array_copy_packed_rows(
      srcArray, wOffset, hOffset, dst, count, kind,
      /*array_is_destination=*/false, hipStreamPerThread);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemcpyHtoAAsync(hipArray_t dstArray, size_t dstOffset,
                                     const void* srcHost, size_t ByteCount,
                                     hipStream_t stream) {
  HIP_API_BEGIN();
  if (!srcHost) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (ByteCount == 0) {
    HIP_RETURN_ERROR(hipSuccess);
  }
  struct hipArray_st* dst_array = NULL;
  iree_hal_streaming_deviceptr_t dst_ptr = 0;
  hipError_t result = iree_hip_array_legacy_row_range(
      (hipArray_const_t)dstArray, dstOffset, ByteCount, &dst_array, &dst_ptr);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_hip_array_legacy_copy_notify_lease_observer();
  result = hipMemcpyAsync((void*)dst_ptr, srcHost, ByteCount,
                          hipMemcpyHostToDevice, stream);
  iree_hip_array_release(dst_array);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemcpyHtoA(hipArray_t dstArray, size_t dstOffset,
                                const void* srcHost, size_t count) {
  HIP_API_BEGIN();
  if (!srcHost) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (count == 0) {
    HIP_RETURN_ERROR(hipSuccess);
  }
  struct hipArray_st* dst_array = NULL;
  iree_hal_streaming_deviceptr_t dst_ptr = 0;
  hipError_t result = iree_hip_array_legacy_row_range(
      (hipArray_const_t)dstArray, dstOffset, count, &dst_array, &dst_ptr);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_hip_array_legacy_copy_notify_lease_observer();
  result = hipMemcpy((void*)dst_ptr, srcHost, count, hipMemcpyHostToDevice);
  iree_hip_array_release(dst_array);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemcpyAtoHAsync(void* dstHost, hipArray_t srcArray,
                                     size_t srcOffset, size_t ByteCount,
                                     hipStream_t stream) {
  HIP_API_BEGIN();
  if (!dstHost) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (ByteCount == 0) {
    HIP_RETURN_ERROR(hipSuccess);
  }
  struct hipArray_st* src_array = NULL;
  iree_hal_streaming_deviceptr_t src_ptr = 0;
  hipError_t result = iree_hip_array_legacy_row_range(
      (hipArray_const_t)srcArray, srcOffset, ByteCount, &src_array, &src_ptr);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_hip_array_legacy_copy_notify_lease_observer();
  result = hipMemcpyAsync(dstHost, (const void*)src_ptr, ByteCount,
                          hipMemcpyDeviceToHost, stream);
  iree_hip_array_release(src_array);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemcpyAtoH(void* dst, hipArray_t srcArray,
                                size_t srcOffset, size_t count) {
  HIP_API_BEGIN();
  if (!dst) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (count == 0) {
    HIP_RETURN_ERROR(hipSuccess);
  }
  struct hipArray_st* src_array = NULL;
  iree_hal_streaming_deviceptr_t src_ptr = 0;
  hipError_t result = iree_hip_array_legacy_row_range(
      (hipArray_const_t)srcArray, srcOffset, count, &src_array, &src_ptr);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_hip_array_legacy_copy_notify_lease_observer();
  result = hipMemcpy(dst, (const void*)src_ptr, count, hipMemcpyDeviceToHost);
  iree_hip_array_release(src_array);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemcpyDtoA(hipArray_t dstArray, size_t dstOffset,
                                hipDeviceptr_t srcDevice, size_t ByteCount) {
  HIP_API_BEGIN();
  if (!srcDevice) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (ByteCount == 0) {
    HIP_RETURN_ERROR(hipSuccess);
  }
  struct hipArray_st* dst_array = NULL;
  iree_hal_streaming_deviceptr_t dst_ptr = 0;
  hipError_t result = iree_hip_array_legacy_row_range(
      (hipArray_const_t)dstArray, dstOffset, ByteCount, &dst_array, &dst_ptr);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_hip_array_legacy_copy_notify_lease_observer();
  result =
      hipMemcpy((void*)dst_ptr, srcDevice, ByteCount, hipMemcpyDeviceToDevice);
  iree_hip_array_release(dst_array);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemcpyAtoD(hipDeviceptr_t dstDevice, hipArray_t srcArray,
                                size_t srcOffset, size_t ByteCount) {
  HIP_API_BEGIN();
  if (!dstDevice) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (ByteCount == 0) {
    HIP_RETURN_ERROR(hipSuccess);
  }
  struct hipArray_st* src_array = NULL;
  iree_hal_streaming_deviceptr_t src_ptr = 0;
  hipError_t result = iree_hip_array_legacy_row_range(
      (hipArray_const_t)srcArray, srcOffset, ByteCount, &src_array, &src_ptr);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_hip_array_legacy_copy_notify_lease_observer();
  result = hipMemcpy(dstDevice, (const void*)src_ptr, ByteCount,
                     hipMemcpyDeviceToDevice);
  iree_hip_array_release(src_array);
  HIP_RETURN_ERROR(result);
}

static hipError_t iree_hip_array_validate_extent_limits(hipExtent extent) {
  if (extent.width == 0) {
    return hipErrorInvalidValue;
  }
  if (extent.height == 0 && extent.depth != 0) {
    return hipErrorInvalidValue;
  }
  if (extent.height == 0) {
    return extent.width <= IREE_HIP_ARRAY_MAX_1D ? hipSuccess
                                                 : hipErrorInvalidValue;
  }
  if (extent.depth == 0) {
    return extent.width <= IREE_HIP_ARRAY_MAX_2D_WIDTH &&
                   extent.height <= IREE_HIP_ARRAY_MAX_2D_HEIGHT
               ? hipSuccess
               : hipErrorInvalidValue;
  }
  return extent.width <= IREE_HIP_ARRAY_MAX_3D_WIDTH &&
                 extent.height <= IREE_HIP_ARRAY_MAX_3D_HEIGHT &&
                 extent.depth <= IREE_HIP_ARRAY_MAX_3D_DEPTH
             ? hipSuccess
             : hipErrorInvalidValue;
}

HIPAPI hipError_t hipMemcpyAtoA(hipArray_t dstArray, size_t dstOffset,
                                hipArray_t srcArray, size_t srcOffset,
                                size_t ByteCount) {
  HIP_API_BEGIN();
  if (ByteCount == 0) {
    HIP_RETURN_ERROR(hipSuccess);
  }
  struct hipArray_st* dst_array = NULL;
  iree_hal_streaming_deviceptr_t dst_ptr = 0;
  hipError_t result = iree_hip_array_legacy_row_range(
      (hipArray_const_t)dstArray, dstOffset, ByteCount, &dst_array, &dst_ptr);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  struct hipArray_st* src_array = NULL;
  iree_hal_streaming_deviceptr_t src_ptr = 0;
  result = iree_hip_array_legacy_row_range(
      (hipArray_const_t)srcArray, srcOffset, ByteCount, &src_array, &src_ptr);
  if (result != hipSuccess) {
    iree_hip_array_release(dst_array);
    HIP_RETURN_ERROR(result);
  }
  iree_hip_array_legacy_copy_notify_lease_observer();
  result = hipMemcpy((void*)dst_ptr, (const void*)src_ptr, ByteCount,
                     hipMemcpyDeviceToDevice);
  iree_hip_array_release(src_array);
  iree_hip_array_release(dst_array);
  HIP_RETURN_ERROR(result);
}

// Both explicit and captured HIP fills carry their useful rectangle to the
// shared recorder. Raw pitch is retained only for public parameter queries.
static void iree_hip_graph_set_memset_geometry(
    iree_hal_streaming_graph_node_t* node, iree_device_size_t width,
    iree_device_size_t height, iree_device_size_t pitch) {
  iree_hal_streaming_graph_memset_node_attrs_t* attrs =
      iree_hal_streaming_graph_node_memset(node);
  attrs->command.fill.target.length = width * attrs->command.fill.pattern_size;
  attrs->command.fill.stride_count = height > 1 ? 1 : 0;
  attrs->command.row_count = height;
  attrs->command.target_row_stride =
      pitch ? pitch : attrs->command.fill.target.length;
  attrs->hip_pitch = pitch;
}

typedef struct iree_hip_capture_memset_t {
  // Caller-owned destination at the first useful byte.
  void* dst;
  // Byte pattern captured by each public HIP fill node.
  uint32_t value;
  // Validated geometry borrowed for this capture transaction.
  const iree_hal_fill_region_t* region;
} iree_hip_capture_memset_t;

static iree_status_t iree_hip_capture_record_memset(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, void* user_data,
    iree_hal_streaming_graph_node_t** out_terminal_node) {
  const iree_hip_capture_memset_t* capture =
      (const iree_hip_capture_memset_t*)user_data;
  const iree_hal_fill_region_t* region = capture->region;
  const iree_device_size_t slice_span = iree_hal_transfer_range_length(
      region->row_length, region->row_count, 1, &region->target_strides);
  // HIP exposes only 2D memset-node parameters. Preserve one public node per
  // slice during capture, while immediate volumes use one HAL fill below.
  iree_hal_streaming_graph_node_t* previous_node = NULL;
  iree_status_t status = iree_ok_status();
  for (uint64_t slice = 0;
       slice < region->slice_count && iree_status_is_ok(status); ++slice) {
    void* dst =
        (uint8_t*)capture->dst + slice * region->target_strides.slice_stride;
    status = iree_hal_streaming_graph_add_fill_ptr_node(
        graph, dependencies, dependency_count,
        (iree_hal_streaming_deviceptr_t)dst, capture->value,
        /*pattern_size=*/1, slice_span, out_terminal_node);
    if (iree_status_is_ok(status)) {
      iree_hal_streaming_graph_node_memset(*out_terminal_node)->hip_dst = dst;
      iree_hip_graph_set_memset_geometry(*out_terminal_node, region->row_length,
                                         region->row_count,
                                         region->target_strides.row_stride);
      previous_node = *out_terminal_node;
      dependencies = &previous_node;
      dependency_count = 1;
    }
  }
  return status;
}

// Geometry has been validated at the public entry point; resolve its complete
// window once, then capture or submit it under the selected stream's ordering.
static hipError_t iree_hip_memset_region(void* dst, int value,
                                         const iree_hal_fill_region_t* region,
                                         iree_host_size_t byte_span,
                                         hipStream_t stream) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    return result;
  }
  iree_hal_streaming_context_t* context = resolved_stream.context;
  iree_hal_streaming_stream_t* stream_obj = resolved_stream.stream;
  iree_hal_streaming_buffer_ref_t dst_ref;
  iree_status_t status = iree_hal_streaming_memory_lookup_range(
      context, (iree_hal_streaming_deviceptr_t)dst, byte_span, &dst_ref);
  if (!iree_status_is_ok(status)) {
    result = iree_memset_status_to_hip_result(status);
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    return result;
  }
  result = iree_hip_order_legacy_stream_dependencies(context, stream_obj);
  if (result != hipSuccess) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    return result;
  }

  iree_hip_capture_memset_t capture = {
      .dst = dst,
      .value = (uint32_t)value,
      .region = region,
  };
  bool was_capturing = false;
  status = iree_hal_streaming_capture_try_record_node(
      stream_obj, iree_hip_capture_record_memset, &capture, &was_capturing);
  if (iree_status_is_ok(status) && !was_capturing) {
    const uint8_t pattern = (uint8_t)value;
    status = iree_hal_streaming_memory_memset_resolved(
        context, dst_ref, &pattern, sizeof(pattern), region, stream_obj);
    if (iree_status_is_ok(status)) {
      status = iree_hal_streaming_stream_flush(stream_obj);
    }
  }
  result = iree_memset_status_to_hip_result(status);
  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  return result;
}

// Sets 2D device memory to a value (asynchronous).
//
// Parameters:
//  - dst: [OUT] Device pointer to 2D memory to set.
//  - pitch: [IN] Pitch in bytes of the 2D memory.
//  - value: [IN] Value to set (interpreted as unsigned char).
//  - width: [IN] Width in bytes to set.
//  - height: [IN] Number of rows to set.
//  - stream: [IN] Stream for asynchronous execution.
//
// Returns:
//  - hipSuccess: Operation enqueued successfully.
//  - hipErrorInvalidValue: dst is NULL or dimensions invalid.
HIPAPI hipError_t hipMemset2DAsync(void* dst, size_t pitch, int value,
                                   size_t width, size_t height,
                                   hipStream_t stream) {
  HIP_API_BEGIN();
  if (!dst) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!width || !height) {
    HIP_RETURN_ERROR(hipSuccess);
  }
  if (width > pitch) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_host_size_t byte_span = 0;
  if (!iree_host_size_checked_mul(height - 1, pitch, &byte_span) ||
      !iree_host_size_checked_add(byte_span, width, &byte_span)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  const iree_hal_fill_region_t region = {
      .row_length = width,
      .row_count = height,
      .slice_count = 1,
      .target_strides = {.row_stride = pitch},
  };
  HIP_RETURN_ERROR(
      iree_hip_memset_region(dst, value, &region, byte_span, stream));
}

// Sets 2D device memory to a value (synchronous).
//
// Parameters:
//  - dst: [OUT] Device pointer to 2D memory to set.
//  - pitch: [IN] Pitch in bytes of the 2D memory.
//  - value: [IN] Value to set (interpreted as unsigned char).
//  - width: [IN] Width in bytes to set.
//  - height: [IN] Number of rows to set.
//
// Returns:
//  - hipSuccess: Operation completed successfully.
//  - hipErrorInvalidValue: dst is NULL or dimensions invalid.
HIPAPI hipError_t hipMemset2D(void* dst, size_t pitch, int value, size_t width,
                              size_t height) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!dst) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (width == 0 || height == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }
  if (width > pitch) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }
  if (iree_hip_context_invalidate_visible_captures(context)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureImplicit);
  }

  hipError_t result = hipMemset2DAsync(dst, pitch, value, width, height, NULL);

  if (result == hipSuccess) {
    result = hipDeviceSynchronize();
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

static hipError_t iree_hip_validate_memset3d_shape(
    hipPitchedPtr pitchedDevPtr, hipExtent extent,
    iree_host_size_t* out_slice_pitch) {
  *out_slice_pitch = 0;
  if (extent.width == 0 || extent.height == 0 || extent.depth == 0) {
    return hipSuccess;
  }
  if (!pitchedDevPtr.ptr || pitchedDevPtr.pitch == 0 ||
      extent.width > pitchedDevPtr.pitch) {
    return hipErrorInvalidValue;
  }
  const iree_host_size_t rows_per_slice =
      pitchedDevPtr.ysize ? pitchedDevPtr.ysize : extent.height;
  if (extent.height > rows_per_slice) {
    return hipErrorInvalidValue;
  }
  if (IREE_UNLIKELY(!iree_host_size_checked_mul(
          pitchedDevPtr.pitch, rows_per_slice, out_slice_pitch))) {
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

static hipError_t iree_hip_memset3d_byte_span(hipPitchedPtr pitchedDevPtr,
                                              hipExtent extent,
                                              iree_host_size_t slice_pitch,
                                              iree_host_size_t* out_byte_span) {
  *out_byte_span = 0;
  if (extent.width == 0 || extent.height == 0 || extent.depth == 0) {
    return hipSuccess;
  }
  iree_host_size_t last_slice_offset = 0;
  iree_host_size_t last_row_offset = 0;
  iree_host_size_t last_element_offset = 0;
  if (IREE_UNLIKELY(
          !iree_host_size_checked_mul(extent.depth - 1, slice_pitch,
                                      &last_slice_offset) ||
          !iree_host_size_checked_mul(extent.height - 1, pitchedDevPtr.pitch,
                                      &last_row_offset) ||
          !iree_host_size_checked_add(last_slice_offset, last_row_offset,
                                      &last_element_offset) ||
          !iree_host_size_checked_add(last_element_offset, extent.width,
                                      out_byte_span))) {
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

HIPAPI hipError_t hipMemset3DAsync(hipPitchedPtr pitchedDevPtr, int value,
                                   hipExtent extent, hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_host_size_t slice_pitch = 0;
  hipError_t result =
      iree_hip_validate_memset3d_shape(pitchedDevPtr, extent, &slice_pitch);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  if (extent.width == 0 || extent.height == 0 || extent.depth == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }

  iree_host_size_t byte_span = 0;
  result = iree_hip_memset3d_byte_span(pitchedDevPtr, extent, slice_pitch,
                                       &byte_span);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  iree_hal_fill_region_t region = {
      .row_length = extent.width,
      .row_count = extent.height,
      .slice_count = extent.depth,
      .target_strides =
          {
              .row_stride = pitchedDevPtr.pitch,
              .slice_stride = slice_pitch,
          },
  };
  if (iree_hal_transfer_range_is_linear(region.row_length, region.row_count,
                                        region.slice_count,
                                        &region.target_strides)) {
    region = (iree_hal_fill_region_t){
        .row_length = byte_span,
        .row_count = 1,
        .slice_count = 1,
    };
  }
  result = iree_hip_memset_region(pitchedDevPtr.ptr, value, &region, byte_span,
                                  stream);

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemset3D(hipPitchedPtr pitchedDevPtr, int value,
                              hipExtent extent) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_host_size_t slice_pitch = 0;
  hipError_t result =
      iree_hip_validate_memset3d_shape(pitchedDevPtr, extent, &slice_pitch);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  if (extent.width == 0 || extent.height == 0 || extent.depth == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }

  iree_hal_streaming_context_t* context = NULL;
  result = iree_hip_ensure_context(&context);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  if (iree_hip_context_invalidate_visible_captures(context)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureImplicit);
  }

  result = hipMemset3DAsync(pitchedDevPtr, value, extent, NULL);
  if (result == hipSuccess) {
    result = hipDeviceSynchronize();
  }
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Allocates 3D device memory.
//
// Parameters:
//  - pitchedDevPtr: [OUT] Pointer to receive the pitched pointer structure.
//  - extent: [IN] Extent of the 3D allocation (width, height, depth).
//
// Returns:
//  - hipSuccess: Allocation successful.
//  - hipErrorInvalidValue: pitchedDevPtr is NULL.
//  - hipErrorOutOfMemory: Allocation failed.
HIPAPI hipError_t hipMalloc3D(hipPitchedPtr* pitchedDevPtr, hipExtent extent) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!pitchedDevPtr) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Initialize output.
  pitchedDevPtr->ptr = NULL;
  pitchedDevPtr->pitch = 0;
  pitchedDevPtr->xsize = 0;
  pitchedDevPtr->ysize = 0;

  // Zero extent is technically valid but produces NULL allocation.
  if (extent.width == 0 || extent.height == 0 || extent.depth == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  const size_t alignment = IREE_HAL_STREAMING_PITCHED_ALLOCATION_ALIGNMENT;
  size_t pitch = 0;
  size_t slice_size = 0;
  size_t total_size = 0;
  if (IREE_UNLIKELY(
          !iree_host_size_checked_add(extent.width, alignment - 1, &pitch) ||
          !iree_host_size_checked_mul(pitch / alignment, alignment, &pitch) ||
          !iree_host_size_checked_mul(pitch, extent.height, &slice_size) ||
          !iree_host_size_checked_mul(slice_size, extent.depth, &total_size))) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorOutOfMemory);
  }

  // Allocate the memory.
  iree_hal_streaming_buffer_t* buffer = NULL;
  iree_status_t status = iree_hal_streaming_memory_allocate_device(
      context, total_size, 0, &buffer);

  if (!iree_status_is_ok(status)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(iree_status_to_hip_result(status));
  }

  // Fill in the pitched pointer structure.
  pitchedDevPtr->ptr = (void*)iree_hal_streaming_buffer_device_pointer(buffer);
  pitchedDevPtr->pitch = pitch;
  pitchedDevPtr->xsize = extent.width;
  pitchedDevPtr->ysize = extent.height;

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipMalloc3DArray(hipArray_t* array,
                                   const hipChannelFormatDesc* desc,
                                   hipExtent extent, unsigned int flags) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(iree_hip_array_create(array, desc, extent, flags));
}

HIPAPI hipError_t hipMallocArray(hipArray_t* array,
                                 const hipChannelFormatDesc* desc, size_t width,
                                 size_t height, unsigned int flags) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(
      iree_hip_array_create(array, desc, (hipExtent){width, height, 0}, flags));
}

// Copies data from host memory to device memory (synchronous).
//
// Parameters:
//  - dst: [OUT] Destination device pointer.
//  - src: [IN] Source host pointer.
//  - sizeBytes: [IN] Number of bytes to copy.
//
// Returns:
//  - hipSuccess: Copy completed successfully.
//  - hipErrorInvalidValue: NULL pointers or size is 0.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//  - hipErrorInvalidContext: No active context.
//  - hipErrorInvalidDevice: Device pointer not valid for current device.
//
// Synchronization: SYNCHRONOUS - blocks until copy completes.
// Stream behavior: Executes on default stream (stream 0).
// Multi-GPU: Current device context determines which device performs copy.
// Graph capture: Not supported. Returns hipErrorStreamCaptureUnsupported.
// Limitations: None in current implementation.
//
// Warning: Passing device pointer as src or host pointer as dst causes
//          undefined behavior.
//
// See also: hipMemcpy, hipMemcpyHtoDAsync, hipMemcpyDtoH.
HIPAPI hipError_t hipMemcpyHtoD(hipDeviceptr_t dst, void* src,
                                size_t sizeBytes) {
  HIP_API_BEGIN();
  // Synchronous host-to-device copy.
  HIP_RETURN_ERROR(hipMemcpy(dst, src, sizeBytes, hipMemcpyHostToDevice));
}

// Copies data from device memory to host memory (synchronous).
//
// Parameters:
//  - dst: [OUT] Destination host pointer.
//  - src: [IN] Source device pointer.
//  - sizeBytes: [IN] Number of bytes to copy.
//
// Returns:
//  - hipSuccess: Copy completed successfully.
//  - hipErrorInvalidValue: NULL pointers or size is 0.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//  - hipErrorInvalidContext: No active context.
//  - hipErrorInvalidDevice: Device pointer not valid for current device.
//
// Synchronization: SYNCHRONOUS - blocks until copy completes.
// Stream behavior: Executes on default stream (stream 0).
// Multi-GPU: Current device context determines which device performs copy.
// Graph capture: Not supported. Returns hipErrorStreamCaptureUnsupported.
// Limitations: None in current implementation.
//
// Warning: Passing host pointer as src or device pointer as dst causes
//          undefined behavior.
//
// See also: hipMemcpy, hipMemcpyDtoHAsync, hipMemcpyHtoD.
HIPAPI hipError_t hipMemcpyDtoH(void* dst, hipDeviceptr_t src,
                                size_t sizeBytes) {
  HIP_API_BEGIN();
  // Synchronous device-to-host copy.
  HIP_RETURN_ERROR(hipMemcpy(dst, src, sizeBytes, hipMemcpyDeviceToHost));
}

// Copies data from device memory to device memory (synchronous).
//
// Parameters:
//  - dst: [OUT] Destination device pointer.
//  - src: [IN] Source device pointer.
//  - sizeBytes: [IN] Number of bytes to copy.
//
// Returns:
//  - hipSuccess: Copy completed successfully.
//  - hipErrorInvalidValue: NULL pointers or size is 0.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//  - hipErrorInvalidContext: No active context.
//  - hipErrorInvalidDevice: Device pointers not valid for current device.
//
// Synchronization: SYNCHRONOUS - blocks until copy completes.
// Stream behavior: Executes on default stream (stream 0).
// Multi-GPU: Both pointers must be accessible from current device. For
//            cross-device copies, use hipMemcpyPeer.
// Graph capture: Not supported. Returns hipErrorStreamCaptureUnsupported.
// Limitations: Intra-device copy only; no automatic peer access.
//
// Note: Source and destination regions may overlap; behavior is equivalent
//       to memmove.
//
// See also: hipMemcpy, hipMemcpyDtoDAsync, hipMemcpyPeer.
HIPAPI hipError_t hipMemcpyDtoD(hipDeviceptr_t dst, hipDeviceptr_t src,
                                size_t sizeBytes) {
  HIP_API_BEGIN();
  // Synchronous device-to-device copy.
  HIP_RETURN_ERROR(hipMemcpy(dst, src, sizeBytes, hipMemcpyDeviceToDevice));
}

// Copies data from host to device memory asynchronously.
//
// Parameters:
//  - dst: [OUT] Destination device pointer.
//  - src: [IN] Source host pointer.
//  - sizeBytes: [IN] Number of bytes to copy.
//  - stream: [IN] Stream for asynchronous execution (NULL = default stream).
//
// Returns:
//  - hipSuccess: Copy enqueued successfully.
//  - hipErrorInvalidValue: NULL pointers or size is 0.
//  - hipErrorInvalidDevicePointer: Invalid device pointer.
//  - hipErrorInvalidResourceHandle: Invalid stream handle.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is asynchronous.
//
// Stream behavior:
// - Copy is enqueued in the specified stream.
// - If stream is NULL, uses the default stream.
// - Host memory should be pinned for true async behavior.
// - Graph capture: Supported. Creates memcpy node when capturing.
//
// Multi-GPU: Copies to current device.
//
// See also: hipMemcpyHtoD, hipMemcpyAsync, hipMemcpyDtoHAsync.
HIPAPI hipError_t hipMemcpyHtoDAsync(hipDeviceptr_t dst, void* src,
                                     size_t sizeBytes, hipStream_t stream) {
  HIP_API_BEGIN();
  // Asynchronous host-to-device copy.
  HIP_RETURN_ERROR(
      hipMemcpyAsync(dst, src, sizeBytes, hipMemcpyHostToDevice, stream));
}

// Copies data from device to host memory asynchronously.
//
// Parameters:
//  - dst: [OUT] Destination host pointer.
//  - src: [IN] Source device pointer.
//  - sizeBytes: [IN] Number of bytes to copy.
//  - stream: [IN] Stream for asynchronous execution (NULL = default stream).
//
// Returns:
//  - hipSuccess: Copy enqueued successfully.
//  - hipErrorInvalidValue: NULL pointers or size is 0.
//  - hipErrorInvalidDevicePointer: Invalid device pointer.
//  - hipErrorInvalidResourceHandle: Invalid stream handle.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is asynchronous.
//
// Stream behavior:
// - Copy is enqueued in the specified stream.
// - If stream is NULL, uses the default stream.
// - Host memory should be pinned for true async behavior.
// - Graph capture: Supported. Creates memcpy node when capturing.
//
// Multi-GPU: Copies from current device.
//
// Warning: Host memory must remain valid until copy completes.
//
// See also: hipMemcpyDtoH, hipMemcpyAsync, hipMemcpyHtoDAsync.
HIPAPI hipError_t hipMemcpyDtoHAsync(void* dst, hipDeviceptr_t src,
                                     size_t sizeBytes, hipStream_t stream) {
  HIP_API_BEGIN();
  // Asynchronous device-to-host copy.
  HIP_RETURN_ERROR(
      hipMemcpyAsync(dst, src, sizeBytes, hipMemcpyDeviceToHost, stream));
}

// Copies data from device to device memory asynchronously.
//
// Parameters:
//  - dst: [OUT] Destination device pointer.
//  - src: [IN] Source device pointer.
//  - sizeBytes: [IN] Number of bytes to copy.
//  - stream: [IN] Stream for asynchronous execution (NULL = default stream).
//
// Returns:
//  - hipSuccess: Copy enqueued successfully.
//  - hipErrorInvalidValue: NULL pointers or size is 0.
//  - hipErrorInvalidDevicePointer: Invalid device pointers.
//  - hipErrorInvalidResourceHandle: Invalid stream handle.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is asynchronous.
//
// Stream behavior:
// - Copy is enqueued in the specified stream.
// - If stream is NULL, uses the default stream.
// - Executes after all previously enqueued operations.
// - Graph capture: Supported. Creates memcpy node when capturing.
//
// Multi-GPU: Both pointers must be accessible from current device.
// For cross-device copies, use hipMemcpyPeerAsync.
//
// Note: Source and destination may overlap (behaves like memmove).
//
// See also: hipMemcpyDtoD, hipMemcpyAsync, hipMemcpyPeerAsync.
HIPAPI hipError_t hipMemcpyDtoDAsync(hipDeviceptr_t dst, hipDeviceptr_t src,
                                     size_t sizeBytes, hipStream_t stream) {
  HIP_API_BEGIN();
  // Asynchronous device-to-device copy.
  HIP_RETURN_ERROR(
      hipMemcpyAsync(dst, src, sizeBytes, hipMemcpyDeviceToDevice, stream));
}

//===----------------------------------------------------------------------===//
// Peer-to-Peer Memory Operations
//===----------------------------------------------------------------------===//

static hipError_t iree_hip_primary_context_for_device_id(
    int device_id, iree_hal_streaming_context_t** out_context) {
  if (out_context) {
    *out_context = NULL;
  }
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    return init_result;
  }

  iree_hal_streaming_device_registry_t* device_registry =
      iree_hal_streaming_device_registry();
  if (!device_registry || device_id < 0 ||
      device_id >= (int)device_registry->device_count) {
    return hipErrorInvalidDevice;
  }

  iree_hal_streaming_device_t* device =
      iree_hal_streaming_device_entry(device_id);
  if (!device) {
    return hipErrorInvalidDevice;
  }

  iree_hal_streaming_context_t* context = NULL;
  iree_status_t status =
      iree_hal_streaming_device_get_or_create_primary_context(device, &context);
  if (!iree_status_is_ok(status)) {
    return iree_status_to_hip_result(status);
  }

  if (out_context) {
    *out_context = context;
  }
  return hipSuccess;
}

static hipError_t iree_hip_validate_peer_copy_range(
    iree_hal_streaming_context_t* context, const void* ptr, size_t size,
    iree_hal_streaming_buffer_ref_t* out_ref) {
  if (out_ref) {
    memset(out_ref, 0, sizeof(*out_ref));
  }
  if (size == 0) {
    return hipSuccess;
  }
  iree_hal_streaming_buffer_ref_t ref;
  iree_status_t status = iree_hal_streaming_memory_lookup_range(
      context, (iree_hal_streaming_deviceptr_t)ptr, size, &ref);
  if (iree_status_is_ok(status)) {
    if (!iree_hip_buffer_ref_is_device_memory(ref)) {
      return hipErrorInvalidValue;
    }
    if (out_ref) {
      *out_ref = ref;
    }
    return hipSuccess;
  }
  iree_status_ignore(status);
  return hipErrorInvalidValue;
}

static hipError_t iree_hip_memcpy_peer_staged(
    iree_hal_streaming_context_t* dst_context, void* dst,
    iree_hal_streaming_context_t* src_context, const void* src,
    size_t size_bytes, iree_hal_streaming_stream_t* stream) {
  if (size_bytes == 0) {
    return hipSuccess;
  }
  if (!dst_context || !src_context || !dst || !src) {
    return hipErrorInvalidValue;
  }

  iree_hal_streaming_buffer_ref_t dst_ref = {0};
  hipError_t validate_result =
      iree_hip_validate_peer_copy_range(dst_context, dst, size_bytes, &dst_ref);
  if (validate_result != hipSuccess) {
    return validate_result;
  }
  iree_hal_streaming_buffer_ref_t src_ref = {0};
  validate_result =
      iree_hip_validate_peer_copy_range(src_context, src, size_bytes, &src_ref);
  if (validate_result != hipSuccess) {
    return validate_result;
  }

  const iree_hip_staged_copy_endpoint_t destination = {
      .context = dst_context,
      .buffer = dst_ref.buffer->buffer,
      .offset = dst_ref.offset,
      .host_pointer = NULL,
      .row_pitch = size_bytes,
      .slice_pitch = size_bytes,
  };
  const iree_hip_staged_copy_endpoint_t source = {
      .context = src_context,
      .buffer = src_ref.buffer->buffer,
      .offset = src_ref.offset,
      .host_pointer = NULL,
      .row_pitch = size_bytes,
      .slice_pitch = size_bytes,
  };
  return iree_status_to_hip_result(iree_hip_staged_copy_3d(
      stream, &destination, &source, size_bytes, /*height=*/1, /*depth=*/1));
}

// Copies memory between two peer accessible devices asynchronously.
//
// Returns:
//  - hipErrorNotSupported: Peer-to-peer memory operations are not supported.
//
HIPAPI hipError_t hipMemcpyPeerAsync(void* dst, int dstDeviceId,
                                     const void* src, int srcDeviceId,
                                     size_t sizeBytes, hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_streaming_context_t* dst_context = NULL;
  hipError_t result =
      iree_hip_primary_context_for_device_id(dstDeviceId, &dst_context);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  iree_hal_streaming_context_t* src_context = NULL;
  result = iree_hip_primary_context_for_device_id(srcDeviceId, &src_context);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  if (sizeBytes == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }
  if (!dst || !src) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  result = iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  iree_hal_streaming_stream_t* stream_obj = resolved_stream.stream;

  hipMemcpy3DParms params;
  memset(&params, 0, sizeof(params));
  params.dstPtr.ptr = dst;
  params.dstPtr.pitch = sizeBytes;
  params.dstPtr.xsize = sizeBytes;
  params.dstPtr.ysize = 1;
  params.srcPtr.ptr = (void*)src;
  params.srcPtr.pitch = sizeBytes;
  params.srcPtr.xsize = sizeBytes;
  params.srcPtr.ysize = 1;
  params.extent.width = sizeBytes;
  params.extent.height = 1;
  params.extent.depth = 1;
  params.kind = hipMemcpyDeviceToDevice;
  bool was_capturing = false;
  result =
      iree_hip_capture_memcpy3d_node(stream_obj, &params, NULL, &was_capturing);
  if (result != hipSuccess || was_capturing) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  result = iree_hip_memcpy_peer_staged(dst_context, dst, src_context, src,
                                       sizeBytes, stream_obj);
  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Copies memory between two peer accessible devices synchronously.
//
// Returns:
//  - hipErrorNotSupported: Peer-to-peer memory operations are not supported.
HIPAPI hipError_t hipMemcpyPeer(void* dst, int dstDeviceId, const void* src,
                                int srcDeviceId, size_t sizeBytes) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_streaming_context_t* dst_context = NULL;
  hipError_t result =
      iree_hip_primary_context_for_device_id(dstDeviceId, &dst_context);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  iree_hal_streaming_context_t* src_context = NULL;
  result = iree_hip_primary_context_for_device_id(srcDeviceId, &src_context);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  if (sizeBytes == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }
  if (!dst || !src) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  if (iree_hip_context_invalidate_visible_captures(src_context) ||
      (dst_context != src_context &&
       iree_hip_context_invalidate_visible_captures(dst_context))) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureImplicit);
  }

  result = iree_hip_memcpy_peer_staged(dst_context, dst, src_context, src,
                                       sizeBytes, NULL);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipArrayCreate(hipArray_t* pHandle,
                                 const HIP_ARRAY_DESCRIPTOR* pAllocateArray) {
  HIP_API_BEGIN();
  if (!pHandle || !pAllocateArray) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipChannelFormatDesc desc;
  hipError_t result = iree_hip_array_format_to_desc(
      pAllocateArray->Format, pAllocateArray->NumChannels, &desc, NULL);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  HIP_RETURN_ERROR(iree_hip_array_create(
      pHandle, &desc,
      (hipExtent){pAllocateArray->Width, pAllocateArray->Height, 0},
      hipArrayDefault));
}

HIPAPI hipError_t hipArray3DCreate(
    hipArray_t* array, const HIP_ARRAY3D_DESCRIPTOR* pAllocateArray) {
  HIP_API_BEGIN();
  if (!array || !pAllocateArray) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipChannelFormatDesc desc;
  hipError_t result = iree_hip_array_format_to_desc(
      pAllocateArray->Format, pAllocateArray->NumChannels, &desc, NULL);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  HIP_RETURN_ERROR(iree_hip_array_create(
      array, &desc,
      (hipExtent){pAllocateArray->Width, pAllocateArray->Height,
                  pAllocateArray->Depth},
      pAllocateArray->Flags));
}

HIPAPI hipError_t hipArrayDestroy(hipArray_t array) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(hipFreeArray(array));
}

HIPAPI hipError_t hipArrayGetDescriptor(HIP_ARRAY_DESCRIPTOR* pArrayDescriptor,
                                        hipArray_t array) {
  HIP_API_BEGIN();
  if (!array) {
    HIP_RETURN_ERROR(hipErrorInvalidHandle);
  }
  if (!pArrayDescriptor) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  struct hipArray_st* array_info = NULL;
  hipError_t result =
      iree_hip_array_retain((hipArray_const_t)array, &array_info);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  pArrayDescriptor->Width = array_info->public_extent.width;
  pArrayDescriptor->Height = array_info->public_extent.height;
  pArrayDescriptor->Format = array_info->format;
  pArrayDescriptor->NumChannels = array_info->num_channels;
  iree_hip_array_release(array_info);
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipArray3DGetDescriptor(
    HIP_ARRAY3D_DESCRIPTOR* pArrayDescriptor, hipArray_t array) {
  HIP_API_BEGIN();
  if (!array) {
    HIP_RETURN_ERROR(hipErrorInvalidHandle);
  }
  if (!pArrayDescriptor) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  struct hipArray_st* array_info = NULL;
  hipError_t result =
      iree_hip_array_retain((hipArray_const_t)array, &array_info);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  pArrayDescriptor->Width = array_info->public_extent.width;
  pArrayDescriptor->Height = array_info->public_extent.height;
  pArrayDescriptor->Depth = array_info->public_extent.depth;
  pArrayDescriptor->Format = array_info->format;
  pArrayDescriptor->NumChannels = array_info->num_channels;
  pArrayDescriptor->Flags = array_info->flags;
  iree_hip_array_release(array_info);
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipArrayGetInfo(hipChannelFormatDesc* desc, hipExtent* extent,
                                  unsigned int* flags, hipArray_t array) {
  HIP_API_BEGIN();
  if (!array) {
    HIP_RETURN_ERROR(hipErrorInvalidHandle);
  }
  if (!desc && !extent && !flags) {
    HIP_RETURN_ERROR(hipSuccess);
  }
  struct hipArray_st* array_info = NULL;
  hipError_t result =
      iree_hip_array_retain((hipArray_const_t)array, &array_info);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  if (desc) {
    *desc = array_info->desc;
  }
  if (extent) {
    *extent = array_info->public_extent;
  }
  if (flags) {
    *flags = array_info->flags;
  }
  iree_hip_array_release(array_info);
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGetChannelDesc(hipChannelFormatDesc* desc,
                                    hipArray_const_t array) {
  HIP_API_BEGIN();
  if (!desc) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  struct hipArray_st* array_info = NULL;
  hipError_t result = iree_hip_array_retain(array, &array_info);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  *desc = array_info->desc;
  iree_hip_array_release(array_info);
  HIP_RETURN_ERROR(hipSuccess);
}

//===----------------------------------------------------------------------===//
// IPC Memory Operations (not supported)
//===----------------------------------------------------------------------===//

// Gets an IPC memory handle for a device allocation.
// Not supported - returns hipErrorNotSupported.
HIPAPI hipError_t hipIpcGetMemHandle(hipIpcMemHandle_t* handle, void* devPtr) {
  HIP_API_BEGIN();
  (void)handle;
  (void)devPtr;
  HIP_RETURN_ERROR(hipErrorNotSupported);
}

// Opens an IPC memory handle exported from another process.
// Not supported - returns hipErrorNotSupported.
HIPAPI hipError_t hipIpcOpenMemHandle(void** devPtr, hipIpcMemHandle_t handle,
                                      unsigned int flags) {
  HIP_API_BEGIN();
  (void)devPtr;
  (void)handle;
  (void)flags;
  HIP_RETURN_ERROR(hipErrorNotSupported);
}

// Closes an IPC memory handle.
// Not supported - returns hipErrorNotSupported.
HIPAPI hipError_t hipIpcCloseMemHandle(void* devPtr) {
  HIP_API_BEGIN();
  (void)devPtr;
  HIP_RETURN_ERROR(hipErrorNotSupported);
}

// Gets an IPC event handle for an event.
// Not supported - returns hipErrorNotSupported.
HIPAPI hipError_t hipIpcGetEventHandle(hipIpcEventHandle_t* handle,
                                       hipEvent_t event) {
  HIP_API_BEGIN();
  (void)handle;
  (void)event;
  HIP_RETURN_ERROR(hipErrorNotSupported);
}

// Opens an IPC event handle.
// Not supported - returns hipErrorNotSupported.
HIPAPI hipError_t hipIpcOpenEventHandle(hipEvent_t* event,
                                        hipIpcEventHandle_t handle) {
  HIP_API_BEGIN();
  (void)event;
  (void)handle;
  HIP_RETURN_ERROR(hipErrorNotSupported);
}

//===----------------------------------------------------------------------===//
// Symbol Memory Operations
//===----------------------------------------------------------------------===//

// Resolves a registered variable to its device payload while retaining the
// module that owns the allocation. Callers must keep |out_module| retained
// until they have finished consuming the returned address.
static hipError_t iree_hip_variable_symbol_lookup(
    const void* symbol, iree_hal_streaming_deviceptr_t* out_device_address,
    iree_device_size_t* out_size_bytes,
    iree_hal_streaming_module_t** out_module) {
  if (out_device_address) {
    *out_device_address = 0;
  }
  if (out_size_bytes) {
    *out_size_bytes = 0;
  }
  *out_module = NULL;

  iree_hal_streaming_context_t* context = NULL;
  hipError_t result = iree_hip_ensure_context(&context);
  if (result != hipSuccess) {
    return result;
  }

  iree_hal_streaming_symbol_t* resolved_symbol = NULL;
  iree_hal_streaming_module_t* module = NULL;
  iree_status_t status = iree_hal_streaming_context_symbol_map_lookup(
      &context->symbol_map, (void*)symbol, &resolved_symbol, &module);
  if (!iree_status_is_ok(status) || !resolved_symbol) {
    iree_status_ignore(status);
    return hipErrorInvalidSymbol;
  }
  if (resolved_symbol->type != IREE_HAL_STREAMING_SYMBOL_TYPE_GLOBAL &&
      resolved_symbol->type != IREE_HAL_STREAMING_SYMBOL_TYPE_DATA) {
    iree_hal_streaming_module_release(module);
    return hipErrorInvalidSymbol;
  }

  if (out_device_address) {
    *out_device_address = resolved_symbol->managed_buffer
                              ? resolved_symbol->managed_buffer->device_ptr
                              : resolved_symbol->device_address;
  }
  if (out_size_bytes) {
    *out_size_bytes = resolved_symbol->managed_buffer
                          ? resolved_symbol->managed_buffer->logical_size
                          : resolved_symbol->size_bytes;
  }
  *out_module = module;
  return hipSuccess;
}

// Gets the device address of a symbol (device variable).
//
// Parameters:
//  - devPtr: [OUT] Pointer to receive the device address.
//  - symbol: [IN] Pointer to the host shadow variable.
//
// Returns:
//  - hipSuccess: Address retrieved successfully.
//  - hipErrorInvalidValue: devPtr or symbol is NULL.
//  - hipErrorInvalidSymbol: Symbol not found in registry.
//
// Notes:
// - The symbol must have been registered via __hipRegisterVar.
// - The returned address can be used with hipMemcpy functions.
//
// See also: hipGetSymbolSize, hipMemcpyToSymbol, hipMemcpyFromSymbol.
HIPAPI hipError_t hipGetSymbolAddress(void** devPtr, const void* symbol) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!devPtr || !symbol) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_deviceptr_t device_address = 0;
  iree_hal_streaming_module_t* module = NULL;
  hipError_t result = iree_hip_variable_symbol_lookup(
      symbol, &device_address, /*out_size_bytes=*/NULL, &module);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  if (IREE_UNLIKELY(device_address > UINTPTR_MAX)) {
    iree_hal_streaming_module_release(module);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *devPtr = (void*)(uintptr_t)device_address;
  iree_hal_streaming_module_release(module);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets the size of a symbol (device variable).
//
// Parameters:
//  - size: [OUT] Pointer to receive the size in bytes.
//  - symbol: [IN] Pointer to the host shadow variable.
//
// Returns:
//  - hipSuccess: Size retrieved successfully.
//  - hipErrorInvalidValue: size or symbol is NULL.
//  - hipErrorInvalidSymbol: Symbol not found in registry.
//
// See also: hipGetSymbolAddress, hipMemcpyToSymbol, hipMemcpyFromSymbol.
HIPAPI hipError_t hipGetSymbolSize(size_t* size, const void* symbol) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!size || !symbol) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_device_size_t size_bytes = 0;
  iree_hal_streaming_module_t* module = NULL;
  hipError_t result = iree_hip_variable_symbol_lookup(
      symbol, /*out_device_address=*/NULL, &size_bytes, &module);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  if (IREE_UNLIKELY(size_bytes > SIZE_MAX)) {
    iree_hal_streaming_module_release(module);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *size = (size_t)size_bytes;
  iree_hal_streaming_module_release(module);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Copies data to a symbol (device variable) asynchronously.
//
// Parameters:
//  - symbol: [IN] Pointer to the host shadow variable.
//  - src: [IN] Source host pointer.
//  - sizeBytes: [IN] Number of bytes to copy.
//  - offset: [IN] Offset in bytes from start of symbol.
//  - kind: [IN] Type of copy (must be hipMemcpyHostToDevice or default).
//  - stream: [IN] Stream for asynchronous execution.
//
// Returns:
//  - hipSuccess: Copy enqueued successfully.
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorInvalidSymbol: Symbol not found.
//  - hipErrorInvalidMemcpyDirection: Invalid copy direction.
//
// See also: hipMemcpyToSymbol, hipMemcpyFromSymbolAsync.
HIPAPI hipError_t hipMemcpyToSymbolAsync(const void* symbol, const void* src,
                                         size_t sizeBytes, size_t offset,
                                         hipMemcpyKind kind,
                                         hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!symbol || !src) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Validate the copy direction.
  if (kind != hipMemcpyHostToDevice && kind != hipMemcpyDefault) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidMemcpyDirection);
  }

  iree_hal_streaming_deviceptr_t device_address = 0;
  iree_device_size_t symbol_size = 0;
  iree_hal_streaming_module_t* module = NULL;
  hipError_t result = iree_hip_variable_symbol_lookup(symbol, &device_address,
                                                      &symbol_size, &module);
  if (result == hipSuccess &&
      (device_address > UINTPTR_MAX || symbol_size > SIZE_MAX ||
       offset > (size_t)symbol_size ||
       sizeBytes > (size_t)symbol_size - offset)) {
    result = hipErrorInvalidValue;
  }
  if (result == hipSuccess) {
    result = hipMemcpyAsync((uint8_t*)(uintptr_t)device_address + offset, src,
                            sizeBytes, hipMemcpyHostToDevice, stream);
  }
  iree_hal_streaming_module_release(module);

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Copies data to a symbol (device variable) synchronously.
//
// Parameters:
//  - symbol: [IN] Pointer to the host shadow variable.
//  - src: [IN] Source host pointer.
//  - sizeBytes: [IN] Number of bytes to copy.
//  - offset: [IN] Offset in bytes from start of symbol.
//  - kind: [IN] Type of copy (default: hipMemcpyHostToDevice).
//
// Returns:
//  - hipSuccess: Copy completed successfully.
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorInvalidSymbol: Symbol not found.
//  - hipErrorInvalidMemcpyDirection: Invalid copy direction.
//
// Synchronization: This operation is synchronous.
//
// See also: hipMemcpyToSymbolAsync, hipMemcpyFromSymbol.
HIPAPI hipError_t hipMemcpyToSymbol(const void* symbol, const void* src,
                                    size_t sizeBytes, size_t offset,
                                    hipMemcpyKind kind) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  hipError_t result =
      hipMemcpyToSymbolAsync(symbol, src, sizeBytes, offset, kind, NULL);

  if (result == hipSuccess) {
    result = hipDeviceSynchronize();
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Copies data from a symbol (device variable) asynchronously.
//
// Parameters:
//  - dst: [OUT] Destination host pointer.
//  - symbol: [IN] Pointer to the host shadow variable.
//  - sizeBytes: [IN] Number of bytes to copy.
//  - offset: [IN] Offset in bytes from start of symbol.
//  - kind: [IN] Type of copy (must be hipMemcpyDeviceToHost or default).
//  - stream: [IN] Stream for asynchronous execution.
//
// Returns:
//  - hipSuccess: Copy enqueued successfully.
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorInvalidSymbol: Symbol not found.
//  - hipErrorInvalidMemcpyDirection: Invalid copy direction.
//
// See also: hipMemcpyFromSymbol, hipMemcpyToSymbolAsync.
HIPAPI hipError_t hipMemcpyFromSymbolAsync(void* dst, const void* symbol,
                                           size_t sizeBytes, size_t offset,
                                           hipMemcpyKind kind,
                                           hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!dst || !symbol) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Validate the copy direction.
  if (kind != hipMemcpyDeviceToHost && kind != hipMemcpyDefault) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidMemcpyDirection);
  }

  iree_hal_streaming_deviceptr_t device_address = 0;
  iree_device_size_t symbol_size = 0;
  iree_hal_streaming_module_t* module = NULL;
  hipError_t result = iree_hip_variable_symbol_lookup(symbol, &device_address,
                                                      &symbol_size, &module);
  if (result == hipSuccess &&
      (device_address > UINTPTR_MAX || symbol_size > SIZE_MAX ||
       offset > (size_t)symbol_size ||
       sizeBytes > (size_t)symbol_size - offset)) {
    result = hipErrorInvalidValue;
  }
  if (result == hipSuccess) {
    result =
        hipMemcpyAsync(dst, (const uint8_t*)(uintptr_t)device_address + offset,
                       sizeBytes, hipMemcpyDeviceToHost, stream);
  }
  iree_hal_streaming_module_release(module);

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Copies data from a symbol (device variable) synchronously.
//
// Parameters:
//  - dst: [OUT] Destination host pointer.
//  - symbol: [IN] Pointer to the host shadow variable.
//  - sizeBytes: [IN] Number of bytes to copy.
//  - offset: [IN] Offset in bytes from start of symbol.
//  - kind: [IN] Type of copy (default: hipMemcpyDeviceToHost).
//
// Returns:
//  - hipSuccess: Copy completed successfully.
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorInvalidSymbol: Symbol not found.
//  - hipErrorInvalidMemcpyDirection: Invalid copy direction.
//
// Synchronization: This operation is synchronous.
//
// See also: hipMemcpyFromSymbolAsync, hipMemcpyToSymbol.
HIPAPI hipError_t hipMemcpyFromSymbol(void* dst, const void* symbol,
                                      size_t sizeBytes, size_t offset,
                                      hipMemcpyKind kind) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  hipError_t result =
      hipMemcpyFromSymbolAsync(dst, symbol, sizeBytes, offset, kind, NULL);

  if (result == hipSuccess) {
    result = hipDeviceSynchronize();
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Sets device memory to a value.
//
// Parameters:
//  - dst: [IN/OUT] Device pointer to memory to set.
//  - value: [IN] Value to set (interpreted as unsigned char).
//  - sizeBytes: [IN] Number of bytes to set.
//
// Returns:
//  - hipSuccess: Memory set successfully.
//  - hipErrorInvalidValue: dst is NULL or sizeBytes overflows.
//  - hipErrorInvalidDevicePointer: dst is not a valid device pointer.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous. Blocks until complete.
//
// Graph capture: Not supported. Returns hipErrorStreamCaptureUnsupported.
//
// Memory behavior:
// - Sets each byte to (unsigned char)(value & 0xFF).
// - Works with any device memory regardless of allocation type.
// - Can set partial allocations.
//
// Multi-GPU: Operates on memory accessible from current device.
//
// Performance note: For large memory regions, consider using hipMemsetAsync
// to overlap with other operations.
//
// See also: hipMemsetAsync, hipMemsetD8, hipMemsetD16, hipMemsetD32.
HIPAPI hipError_t hipMemset(void* dst, int value, size_t sizeBytes) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  HIP_DEBUG_LOG("[HIP_API] hipMemset(dst=%p, value=%d, size=%zu) ENTRY\n", dst,
                value, sizeBytes);
  if (sizeBytes == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }

  // Validate dst pointer.
  if (!dst) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  if (iree_hip_context_invalidate_visible_captures(context)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureImplicit);
  }

  iree_status_t status = iree_hal_streaming_memory_memset(
      context, (iree_hal_streaming_deviceptr_t)dst, sizeBytes, &value, 1,
      context->default_stream);

  if (iree_status_is_ok(status)) {
    // hipMemset is synchronous - wait for completion on the default stream.
    HIP_DEBUG_LOG("[HIP_API] hipMemset about to sync...\n");
    status = iree_hal_streaming_stream_synchronize(context->default_stream);
    HIP_DEBUG_LOG("[HIP_API] hipMemset sync done\n");
  }

  hipError_t result = iree_memset_status_to_hip_result(status);
  HIP_DEBUG_LOG("[HIP_API] hipMemset EXIT result=%d\n", result);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Sets device memory to a value asynchronously.
//
// Parameters:
//  - dst: [IN/OUT] Device pointer to memory to set.
//  - value: [IN] Value to set (interpreted as unsigned char).
//  - sizeBytes: [IN] Number of bytes to set.
//  - stream: [IN] Stream for asynchronous execution (NULL = default stream).
//
// Returns:
//  - hipSuccess: Operation enqueued successfully.
//  - hipErrorInvalidValue: dst is NULL or sizeBytes overflows.
//  - hipErrorInvalidDevicePointer: dst is not a valid device pointer.
//  - hipErrorInvalidResourceHandle: Invalid stream handle.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is asynchronous.
//
// Stream behavior:
// - Operation is enqueued in the specified stream.
// - If stream is NULL, uses the default stream.
// - Executes after all previously enqueued operations in the stream.
// - Subsequent operations in the stream wait for this to complete.
// - Graph capture: Supported. Creates memset node when capturing.
//
// Memory behavior:
// - Sets each byte to (unsigned char)(value & 0xFF).
// - Memory contents are undefined if read before operation completes.
//
// Multi-GPU: Operates on memory accessible from current device.
//
// See also: hipMemset, hipMemsetD8Async, hipStreamSynchronize.
HIPAPI hipError_t hipMemsetAsync(void* dst, int value, size_t sizeBytes,
                                 hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  HIP_DEBUG_LOG(
      "[HIP_API] hipMemsetAsync(dst=%p, value=%d, size=%zu, stream=%p) ENTRY\n",
      dst, value, sizeBytes, (void*)stream);
  if (sizeBytes == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }

  // Validate dst pointer.
  if (!dst) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t init_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  hipError_t dependency_result = iree_hip_order_legacy_stream_dependencies(
      resolved_stream.context, resolved_stream.stream);
  if (dependency_result != hipSuccess) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(dependency_result);
  }
  iree_status_t status = iree_hal_streaming_memory_memset(
      resolved_stream.context, (iree_hal_streaming_deviceptr_t)dst, sizeBytes,
      &value, 1, resolved_stream.stream);

  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_stream_flush(resolved_stream.stream);
  }

  hipError_t result = iree_memset_status_to_hip_result(status);
  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Sets device memory to an 8-bit value.
//
// Parameters:
//  - dstDevice: [IN/OUT] Device pointer to memory to set.
//  - uc: [IN] 8-bit value to set.
//  - N: [IN] Number of 8-bit values to set.
//
// Returns:
//  - hipSuccess: Memory set successfully.
//  - hipErrorInvalidValue: dstDevice is NULL or N overflows.
//  - hipErrorInvalidDevicePointer: dstDevice is not valid.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous. Blocks until complete.
//
// Graph capture: Not supported. Returns hipErrorStreamCaptureUnsupported.
//
// Memory behavior:
// - Sets N consecutive bytes to the value uc.
// - Total bytes modified: N.
//
// Multi-GPU: Operates on memory accessible from current device.
//
// See also: hipMemset, hipMemsetD8Async, hipMemsetD16, hipMemsetD32.
HIPAPI hipError_t hipMemsetD8(hipDeviceptr_t dstDevice, unsigned char uc,
                              size_t N) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (N == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }

  // Validate dstDevice pointer.
  if (!dstDevice) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  if (iree_hip_context_invalidate_visible_captures(context)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureImplicit);
  }

  iree_status_t status = iree_hal_streaming_memory_memset(
      context, (iree_hal_streaming_deviceptr_t)dstDevice, N, &uc, 1,
      context->default_stream);

  if (iree_status_is_ok(status)) {
    // hipMemsetD8 is synchronous - wait for completion on the default stream.
    status = iree_hal_streaming_stream_synchronize(context->default_stream);
  }

  hipError_t result = iree_memset_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Sets device memory to a 16-bit value.
//
// Parameters:
//  - dstDevice: [IN/OUT] Device pointer to memory to set.
//  - us: [IN] 16-bit value to set.
//  - N: [IN] Number of 16-bit values to set.
//
// Returns:
//  - hipSuccess: Memory set successfully.
//  - hipErrorInvalidValue: dstDevice is NULL or N overflows.
//  - hipErrorInvalidDevicePointer: dstDevice is not valid.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous. Blocks until complete.
//
// Graph capture: Not supported. Returns hipErrorStreamCaptureUnsupported.
//
// Memory behavior:
// - Sets N consecutive 16-bit values to us.
// - Total bytes modified: N * 2.
// - Memory must be 2-byte aligned.
//
// Multi-GPU: Operates on memory accessible from current device.
//
// Warning: dstDevice must be aligned to 2-byte boundary.
//
// See also: hipMemset, hipMemsetD16Async, hipMemsetD8, hipMemsetD32.
HIPAPI hipError_t hipMemsetD16(hipDeviceptr_t dstDevice, unsigned short us,
                               size_t N) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (N == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }

  // Validate dstDevice pointer.
  if (!dstDevice) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  if (iree_hip_context_invalidate_visible_captures(context)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureImplicit);
  }

  iree_host_size_t byte_count = 0;
  if (IREE_UNLIKELY(!iree_host_size_checked_mul(N, 2, &byte_count))) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_status_t status = iree_hal_streaming_memory_memset(
      context, (iree_hal_streaming_deviceptr_t)dstDevice, byte_count, &us, 2,
      context->default_stream);

  if (iree_status_is_ok(status)) {
    // hipMemsetD16 is synchronous - wait for completion on the default stream.
    status = iree_hal_streaming_stream_synchronize(context->default_stream);
  }

  hipError_t result = iree_memset_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Sets device memory to a 32-bit value.
//
// Parameters:
//  - dstDevice: [IN/OUT] Device pointer to memory to set.
//  - i: [IN] 32-bit value to set.
//  - N: [IN] Number of 32-bit values to set.
//
// Returns:
//  - hipSuccess: Memory set successfully.
//  - hipErrorInvalidValue: dstDevice is NULL or N overflows.
//  - hipErrorInvalidDevicePointer: dstDevice is not valid.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous. Blocks until complete.
//
// Graph capture: Not supported. Returns hipErrorStreamCaptureUnsupported.
//
// Memory behavior:
// - Sets N consecutive 32-bit values to i.
// - Total bytes modified: N * 4.
// - Memory must be 4-byte aligned.
//
// Multi-GPU: Operates on memory accessible from current device.
//
// Warning: dstDevice must be aligned to 4-byte boundary.
//
// See also: hipMemset, hipMemsetD32Async, hipMemsetD8, hipMemsetD16.
HIPAPI hipError_t hipMemsetD32(hipDeviceptr_t dstDevice, int i, size_t N) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (N == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }

  // Validate dstDevice pointer.
  if (!dstDevice) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  if (iree_hip_context_invalidate_visible_captures(context)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureImplicit);
  }

  iree_host_size_t byte_count = 0;
  if (IREE_UNLIKELY(!iree_host_size_checked_mul(N, 4, &byte_count))) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_status_t status = iree_hal_streaming_memory_memset(
      context, (iree_hal_streaming_deviceptr_t)dstDevice, byte_count, &i, 4,
      context->default_stream);

  if (iree_status_is_ok(status)) {
    // hipMemsetD32 is synchronous - wait for completion on the default stream.
    status = iree_hal_streaming_stream_synchronize(context->default_stream);
  }

  hipError_t result = iree_memset_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Sets device memory to an 8-bit value asynchronously.
//
// Parameters:
//  - dstDevice: [IN/OUT] Device pointer to memory to set.
//  - uc: [IN] 8-bit value to set.
//  - N: [IN] Number of 8-bit values to set.
//  - stream: [IN] Stream for asynchronous execution (NULL = default stream).
//
// Returns:
//  - hipSuccess: Operation enqueued successfully.
//  - hipErrorInvalidValue: dstDevice is NULL or N overflows.
//  - hipErrorInvalidDevicePointer: dstDevice is not valid.
//  - hipErrorInvalidResourceHandle: Invalid stream handle.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is asynchronous.
//
// Stream behavior:
// - Operation is enqueued in the specified stream.
// - If stream is NULL, uses the default stream.
// - Memory contents are undefined if read before operation completes.
// - Graph capture: Supported. Creates memset node when capturing.
//
// Memory behavior:
// - Sets N consecutive bytes to the value uc.
// - Total bytes modified: N.
//
// Multi-GPU: Operates on memory accessible from current device.
//
// See also: hipMemsetD8, hipMemsetAsync, hipStreamSynchronize.
HIPAPI hipError_t hipMemsetD8Async(hipDeviceptr_t dstDevice, unsigned char uc,
                                   size_t N, hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (N == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }

  // Validate dstDevice pointer.
  if (!dstDevice) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t resolve_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (resolve_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(resolve_result);
  }

  hipError_t dependency_result = iree_hip_order_legacy_stream_dependencies(
      resolved_stream.context, resolved_stream.stream);
  if (dependency_result != hipSuccess) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(dependency_result);
  }
  iree_status_t status = iree_hal_streaming_memory_memset(
      resolved_stream.context, (iree_hal_streaming_deviceptr_t)dstDevice, N,
      &uc, 1, resolved_stream.stream);

  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_stream_flush(resolved_stream.stream);
  }

  hipError_t result = iree_memset_status_to_hip_result(status);
  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Asynchronously sets memory to a 16-bit value.
//
// Parameters:
//  - dstDevice: [IN] Device memory pointer to set.
//  - us: [IN] 16-bit value to set in each element.
//  - N: [IN] Number of 16-bit elements to set.
//  - stream: [IN] Stream for asynchronous operation.
//
// Returns:
//  - hipSuccess: Memory set operation queued successfully.
//  - hipErrorInvalidValue: Invalid pointer or count.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorInvalidResourceHandle: Invalid stream handle.
//  - hipErrorUnknown: Internal error.
//
// Synchronization: This operation is asynchronous and completes
// when the stream reaches this operation.
//
// Memory behavior:
// - Sets N consecutive 16-bit values starting at dstDevice.
// - The destination address must be 2-byte aligned.
// - Total bytes written: N * sizeof(uint16_t).
// - Pattern is replicated as 16-bit values, not bytes.
//
// Multi-GPU: Memory must be accessible from the current device.
//
// Performance notes:
// - May be optimized for aligned addresses and specific patterns.
// - Large fills may be broken into multiple operations internally.
// - Consider coalescing multiple small fills for better performance.
// - Graph capture: Supported. Creates memset node when capturing.
//
// Warning: Ensure proper alignment for 16-bit access. Unaligned
// access may cause performance degradation or errors.
//
// See also: hipMemsetD16, hipMemsetD8Async, hipMemsetD32Async,
//           hipMemsetAsync, hipStreamSynchronize.
HIPAPI hipError_t hipMemsetD16Async(hipDeviceptr_t dstDevice, unsigned short us,
                                    size_t N, hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (N == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }

  // Validate dstDevice pointer.
  if (!dstDevice) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_host_size_t byte_count = 0;
  if (IREE_UNLIKELY(!iree_host_size_checked_mul(N, sizeof(us), &byte_count))) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t resolve_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (resolve_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(resolve_result);
  }

  hipError_t dependency_result = iree_hip_order_legacy_stream_dependencies(
      resolved_stream.context, resolved_stream.stream);
  if (dependency_result != hipSuccess) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(dependency_result);
  }
  iree_status_t status = iree_hal_streaming_memory_memset(
      resolved_stream.context, (iree_hal_streaming_deviceptr_t)dstDevice,
      byte_count, &us, sizeof(us), resolved_stream.stream);

  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_stream_flush(resolved_stream.stream);
  }

  hipError_t result = iree_memset_status_to_hip_result(status);
  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Asynchronously sets memory to a 32-bit value.
//
// Parameters:
//  - dstDevice: [IN] Device memory pointer to set.
//  - i: [IN] 32-bit value to set in each element.
//  - N: [IN] Number of 32-bit elements to set.
//  - stream: [IN] Stream for asynchronous operation.
//
// Returns:
//  - hipSuccess: Memory set operation queued successfully.
//  - hipErrorInvalidValue: Invalid pointer or count.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorInvalidResourceHandle: Invalid stream handle.
//  - hipErrorUnknown: Internal error.
//
// Synchronization: This operation is asynchronous and completes
// when the stream reaches this operation.
//
// Memory behavior:
// - Sets N consecutive 32-bit values starting at dstDevice.
// - The destination address must be 4-byte aligned.
// - Total bytes written: N * sizeof(int32_t).
// - Pattern is replicated as 32-bit values, not bytes.
//
// Multi-GPU: Memory must be accessible from the current device.
//
// Performance notes:
// - May be optimized for aligned addresses and specific patterns.
// - Large fills may be broken into multiple operations internally.
// - Consider coalescing multiple small fills for better performance.
// - Often most efficient for clearing large buffers.
// - Graph capture: Supported. Creates memset node when capturing.
//
// Warning: Ensure proper alignment for 32-bit access. Unaligned
// access may cause performance degradation or errors.
//
// See also: hipMemsetD32, hipMemsetD8Async, hipMemsetD16Async,
//           hipMemsetAsync, hipStreamSynchronize.
HIPAPI hipError_t hipMemsetD32Async(hipDeviceptr_t dstDevice, int i, size_t N,
                                    hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (N == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }

  // Validate dstDevice pointer.
  if (!dstDevice) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_host_size_t byte_count = 0;
  if (IREE_UNLIKELY(!iree_host_size_checked_mul(N, sizeof(i), &byte_count))) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t resolve_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (resolve_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(resolve_result);
  }

  hipError_t dependency_result = iree_hip_order_legacy_stream_dependencies(
      resolved_stream.context, resolved_stream.stream);
  if (dependency_result != hipSuccess) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(dependency_result);
  }
  iree_status_t status = iree_hal_streaming_memory_memset(
      resolved_stream.context, (iree_hal_streaming_deviceptr_t)dstDevice,
      byte_count, &i, sizeof(i), resolved_stream.stream);

  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_stream_flush(resolved_stream.stream);
  }

  hipError_t result = iree_memset_status_to_hip_result(status);
  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

//===----------------------------------------------------------------------===//
// Stream management
//===----------------------------------------------------------------------===//

// Creates a new asynchronous stream for independent command execution.
//
// Parameters:
//  - stream: [OUT] Pointer to receive the created stream handle.
//
// Returns:
//  - hipSuccess: Stream created successfully.
//  - hipErrorInvalidValue: stream pointer is NULL.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorMemoryAllocation: Insufficient memory to create stream.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//  - hipErrorUnknown: Internal error during stream creation.
//
// Synchronization: This operation is synchronous.
//
// Stream behavior:
// - The new stream is independent of the default stream.
// - Operations on different streams may execute concurrently.
// - Operations within a stream execute in order.
// - Use hipStreamSynchronize() to wait for all operations to complete.
// - Use hipStreamQuery() to check completion status without blocking.
// - Stream must be destroyed with hipStreamDestroy() when no longer needed.
//
// Multi-GPU: The stream is associated with the current device context.
//
// Note: NULL stream (0) represents the default stream which synchronizes
// with all other streams on the device.
//
// See also: hipStreamCreateWithFlags, hipStreamCreateWithPriority,
//           hipStreamDestroy, hipStreamSynchronize.
HIPAPI hipError_t hipStreamCreate(hipStream_t* stream) {
  HIP_API_BEGIN();
  HIP_DEBUG_LOG("[HIP_API] hipStreamCreate(stream=%p)\n", (void*)stream);
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!stream) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_status_t status = iree_hip_stream_create(
      context, /*queue_params=*/NULL, hipStreamDefault,
      /*priority=*/0, iree_hal_semaphore_list_empty(), stream);

  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Creates a new asynchronous stream with specified flags.
//
// Parameters:
//  - stream: [OUT] Pointer to receive the created stream handle.
//  - flags: [IN] Stream creation flags (hipStreamDefault or
//                hipStreamNonBlocking).
//
// Returns:
//  - hipSuccess: Stream created successfully.
//  - hipErrorInvalidValue: stream pointer is NULL or invalid flags.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorMemoryAllocation: Insufficient memory to create stream.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//  - hipErrorUnknown: Internal error during stream creation.
//
// Synchronization: This operation is synchronous.
//
// Stream flags:
// - hipStreamDefault (0): Default stream behavior.
// - hipStreamNonBlocking: Stream does not synchronize with NULL stream.
//
// Stream behavior:
// - The new stream is independent of other streams.
// - Operations on different streams may execute concurrently.
// - Operations within a stream execute in order.
// - Non-blocking streams do not implicitly synchronize with the NULL
//   stream, allowing better overlap of host and device execution.
// - Stream must be destroyed with hipStreamDestroy() when no longer needed.
//
// Multi-GPU: Stream is created on the current device and can only
// execute operations on that device.
//
// Warning: Using non-blocking streams requires careful synchronization
// to avoid race conditions with host code.
//
// See also: hipStreamCreate, hipStreamCreateWithPriority,
//           hipStreamDestroy, hipStreamSynchronize.
HIPAPI hipError_t hipStreamCreateWithFlags(hipStream_t* stream,
                                           unsigned int flags) {
  HIP_API_BEGIN();
  HIP_DEBUG_LOG("[HIP_API] hipStreamCreateWithFlags(stream=%p, flags=%u)\n",
                (void*)stream, flags);
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!stream) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!iree_hip_stream_create_flags_are_valid(flags)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_status_t status = iree_hip_stream_create(
      context, /*queue_params=*/NULL, flags,
      /*priority=*/0, iree_hal_semaphore_list_empty(), stream);

  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Creates a new asynchronous stream with specified flags and priority.
//
// Parameters:
//  - stream: [OUT] Pointer to receive the created stream handle.
//  - flags: [IN] Stream creation flags (hipStreamDefault or
//                hipStreamNonBlocking).
//  - priority: [IN] Stream priority (lower values = higher priority).
//
// Returns:
//  - hipSuccess: Stream created successfully.
//  - hipErrorInvalidValue: stream pointer is NULL, invalid flags, or
//                          priority outside valid range.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorMemoryAllocation: Insufficient memory to create stream.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//  - hipErrorUnknown: Internal error during stream creation.
//
// Synchronization: This operation is synchronous.
//
// Priority behavior:
// - Lower numerical values indicate higher priority.
// - Priority range can be queried with hipDeviceGetStreamPriorityRange().
// - Work in higher priority streams may preempt lower priority streams.
// - Priorities are hints; actual scheduling depends on hardware support.
// - If priorities are not supported, all streams execute with equal
//   priority.
//
// Stream behavior:
// - The new stream is independent of other streams.
// - Operations on different streams may execute concurrently.
// - Operations within a stream execute in order.
// - Non-blocking streams do not implicitly synchronize with NULL stream.
// - Stream must be destroyed with hipStreamDestroy() when no longer needed.
//
// Multi-GPU: Stream is created on the current device and can only
// execute operations on that device.
//
// Warning: Priority scheduling is a performance hint and may not be
// supported on all devices. Check device capabilities before relying
// on priority behavior.
//
// See also: hipStreamCreate, hipStreamCreateWithFlags,
//           hipDeviceGetStreamPriorityRange, hipStreamGetPriority.
HIPAPI hipError_t hipStreamCreateWithPriority(hipStream_t* stream,
                                              unsigned int flags,
                                              int priority) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!stream) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!iree_hip_stream_create_flags_are_valid(flags)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  int hip_priority = 0;
  const iree_hal_queue_priority_t queue_priority =
      iree_hip_queue_family_select_priority(
          iree_hal_queue_family(context->queue), priority, &hip_priority);
  const hrx_queue_params_t queue_params = {
      .priority = queue_priority,
  };
  iree_status_t status =
      iree_hip_stream_create(context, &queue_params, flags, hip_priority,
                             iree_hal_semaphore_list_empty(), stream);

  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Destroys a stream previously created with hipStreamCreate.
//
// Parameters:
//  - stream: [IN] Stream handle to destroy.
//
// Returns:
//  - hipSuccess: Stream destroyed successfully.
//  - hipErrorInvalidResourceHandle: Invalid stream handle.
//  - hipErrorContextIsDestroyed: Associated context already destroyed.
//
// Synchronization: This operation is synchronous. Waits for all pending
// operations in the stream to complete before destroying.
//
// Stream behavior:
// - All operations in the stream must complete before destruction.
// - After destruction, the stream handle becomes invalid.
// - Using a destroyed stream results in undefined behavior.
//
// Multi-GPU: Stream must be destroyed from the same context that created it.
//
// Warning: Ensure all operations using this stream have completed. The
// function implicitly synchronizes the stream before destruction.
//
// See also: hipStreamCreate, hipStreamCreateWithFlags,
//           hipStreamCreateWithPriority.
HIPAPI hipError_t hipStreamDestroy(hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!stream || stream == hipStreamLegacy || stream == hipStreamPerThread) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidResourceHandle);
  }

  hipStream_t owned_handle = NULL;
  if (!iree_hip_stream_take(stream, &owned_handle)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidResourceHandle);
  }

  // Remove handle visibility before synchronizing so no new API operation can
  // acquire the stream. Operations that resolved the handle concurrently hold
  // both the common stream and its context. Unlink execution-context membership
  // before detaching the common stream so context teardown cannot retain this
  // public wrapper or its exact hardware queue.
  iree_hip_execution_context_unregister_stream(owned_handle);
  iree_hal_streaming_stream_t* stream_obj = NULL;
  iree_hal_streaming_context_t* context = NULL;
  iree_status_t status = iree_ok_status();
  if (iree_hip_stream_detach(owned_handle, &stream_obj, &context)) {
    if (context) {
      status = iree_hal_streaming_stream_synchronize(stream_obj);
      iree_hal_streaming_context_unregister_stream(context, stream_obj);
    }
    iree_hal_streaming_stream_release(stream_obj);
    iree_hal_streaming_context_release(context);
  }
  iree_hip_stream_release(owned_handle);
  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Queries the priority of a stream.
//
// Parameters:
//  - stream: [IN] Stream to query (NULL = default stream).
//  - priority: [OUT] Pointer to receive the stream priority.
//
// Returns:
//  - hipSuccess: Priority queried successfully.
//  - hipErrorInvalidValue: priority pointer is NULL.
//  - hipErrorInvalidResourceHandle: Invalid stream handle.
//  - hipErrorInvalidContext: No active HIP context.
//
// Synchronization: This operation is synchronous and immediate.
//
// Priority behavior:
// - Returns the priority assigned when the stream was created.
//  - Default streams have priority 0.
// - Lower numerical values indicate higher priority.
// - If priorities are not supported, returns 0.
//
// Multi-GPU: Queries the stream associated with the current context.
//
// See also: hipStreamCreateWithPriority, hipStreamGetFlags,
//           hipDeviceGetStreamPriorityRange.
HIPAPI hipError_t hipStreamGetPriority(hipStream_t stream, int* priority) {
  HIP_API_BEGIN();
  if (!priority) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t init_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }

  *priority = resolved_stream.stream->priority;
  iree_hip_resolved_stream_release(&resolved_stream);
  HIP_RETURN_ERROR(hipSuccess);
}

// Queries the flags of a stream.
//
// Parameters:
//  - stream: [IN] Stream to query (NULL = default stream).
//  - flags: [OUT] Pointer to receive the stream flags.
//
// Returns:
//  - hipSuccess: Flags queried successfully.
//  - hipErrorInvalidValue: flags pointer is NULL.
//  - hipErrorInvalidResourceHandle: Invalid stream handle.
//  - hipErrorInvalidContext: No active HIP context.
//
// Synchronization: This operation is synchronous and immediate.
//
// Flag values:
// - hipStreamDefault (0): Default stream behavior.
// - hipStreamNonBlocking: Stream does not synchronize with NULL stream.
//
// Stream behavior:
// - Returns the flags specified when the stream was created.
// - Default streams return hipStreamDefault.
// - Flags determine synchronization behavior with NULL stream.
//
// Multi-GPU: Queries the stream associated with the current context.
//
// See also: hipStreamCreateWithFlags, hipStreamGetPriority,
//           hipStreamGetDevice.
HIPAPI hipError_t hipStreamGetFlags(hipStream_t stream, unsigned int* flags) {
  HIP_API_BEGIN();
  if (!flags) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!stream) {
    hipError_t init_result = iree_hip_ensure_initialized();
    if (init_result != hipSuccess) {
      HIP_RETURN_ERROR(init_result);
    }
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t init_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }

  *flags = resolved_stream.stream->flags;
  iree_hip_resolved_stream_release(&resolved_stream);
  HIP_RETURN_ERROR(hipSuccess);
}

// Queries the device associated with a stream.
//
// Parameters:
//  - stream: [IN] Stream to query (NULL = default stream).
//  - device: [OUT] Pointer to receive the device ordinal.
//
// Returns:
//  - hipSuccess: Device queried successfully.
//  - hipErrorInvalidValue: device pointer is NULL.
//  - hipErrorInvalidResourceHandle: Invalid stream handle.
//  - hipErrorInvalidContext: No active HIP context.
//
// Synchronization: This operation is synchronous and immediate.
//
// Device association:
// - Returns the device ordinal where the stream was created.
// - Streams can only execute operations on their associated device.
// - Device association is fixed for the lifetime of the stream.
//
// Multi-GPU:
// - Each stream is bound to a specific device.
// - Operations queued to a stream execute on its associated device.
// - Use hipSetDevice() before creating streams to control placement.
//
// See also: hipStreamCreate, hipGetDevice, hipSetDevice,
//           hipStreamGetFlags.
HIPAPI hipError_t hipStreamGetDevice(hipStream_t stream, hipDevice_t* device) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!device) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t init_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  *device = (hipDevice_t)resolved_stream.context->device_ordinal;
  iree_hip_resolved_stream_release(&resolved_stream);

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipStreamGetDevResource(hipStream_t stream,
                                          hipDevResource* resource,
                                          hipDevResourceType type) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!resource) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (type != hipDevResourceTypeSm) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidResourceType);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  hipDevResource stream_resource;
  hrx_queue_t queue = iree_hal_streaming_queue_lease_queue(
      &resolved_stream.stream->queue_lease);
  hrx_queue_params_t params;
  iree_status_t status = HRX_CALL(hrx_queue_query_params(queue, &params));
  if (iree_status_is_ok(status)) {
    const iree_hal_queue_family_t* family = iree_hal_device_queue_family(
        resolved_stream.context->device, hrx_queue_get_family_ordinal(queue));
    status = iree_hip_execution_resource_create_sm(
        resolved_stream.context->device_entry, family,
        (iree_hal_queue_execution_resource_list_t){
            .count = params.execution_resources.count,
            .ordinals = params.execution_resources.ordinals,
        },
        hipDevSmResourceGroupDefault, &stream_resource);
  }
  result = iree_status_to_hip_result(status);
  iree_hip_resolved_stream_release(&resolved_stream);
  if (result == hipSuccess) {
    *resource = stream_resource;
  }
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipStreamGetAttribute(hipStream_t stream,
                                        hipStreamAttrID attribute,
                                        hipStreamAttrValue* value_out) {
  HIP_API_BEGIN();
  if (!value_out) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }

  if (attribute == hipStreamAttributePriority) {
    value_out->priority = resolved_stream.stream->priority;
  } else if (attribute == hipStreamAttributeSynchronizationPolicy) {
    value_out->syncPolicy = hipSyncPolicyAuto;
  } else {
    iree_hip_resolved_stream_release(&resolved_stream);
    HIP_RETURN_ERROR(hipErrorNotSupported);
  }
  iree_hip_resolved_stream_release(&resolved_stream);
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipStreamSetAttribute(hipStream_t stream,
                                        hipStreamAttrID attribute,
                                        const hipStreamAttrValue* value) {
  HIP_API_BEGIN();
  if (!value) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (attribute == hipStreamAttributeSynchronizationPolicy &&
      !iree_hip_synchronization_policy_is_valid(value->syncPolicy)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_hip_resolved_stream_release(&resolved_stream);
  HIP_RETURN_ERROR(hipErrorNotSupported);
}

HIPAPI hipError_t hipStreamCopyAttributes(hipStream_t destination,
                                          hipStream_t source) {
  HIP_API_BEGIN();
  iree_hip_resolved_stream_t source_stream = {0};
  hipError_t result =
      iree_hip_resolve_registered_stream(source, &source_stream);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }

  iree_hip_resolved_stream_t destination_stream = {0};
  result = iree_hip_resolve_registered_stream(destination, &destination_stream);
  if (result != hipSuccess) {
    iree_hip_resolved_stream_release(&source_stream);
    HIP_RETURN_ERROR(result);
  }
  iree_hip_resolved_stream_release(&destination_stream);
  iree_hip_resolved_stream_release(&source_stream);
  HIP_RETURN_ERROR(hipErrorNotSupported);
}

HIPAPI hipError_t hipStreamGetId(hipStream_t stream,
                                 unsigned long long* stream_id) {
  HIP_API_BEGIN();
  if (!stream_id) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t init_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }

  *stream_id = resolved_stream.stream->stream_id;
  iree_hip_resolved_stream_release(&resolved_stream);
  HIP_RETURN_ERROR(hipSuccess);
}

// Returns the device ID associated with a stream.
//
// Parameters:
//  - stream: [IN] Stream to query (NULL = default stream).
//
// Returns:
//  - Device ordinal (>= 0) on success.
//  - -1 on error (sets last error).
//
// Synchronization: This operation is synchronous and immediate.
//
// Threading: Thread-safe.
//
// Multi-GPU Notes:
// - Each stream is bound to a specific device at creation time.
// - The NULL stream is bound to the current context's device.
//
// See also: hipStreamGetDevice, hipGetDevice, hipSetDevice.
HIPAPI int hipGetStreamDeviceId(hipStream_t stream) {
  HIP_API_BEGIN_OR_RETURN(-1);
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t init_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    iree_hip_error_state_publish(_hip_error_state_token, init_result);
    return -1;
  }

  int device_id = (int)resolved_stream.context->device_ordinal;
  iree_hip_resolved_stream_release(&resolved_stream);

  IREE_TRACE_ZONE_END(z0);
  return device_id;
}

// Waits for all operations in a stream to complete.
//
// Parameters:
//  - stream: [IN] Stream to synchronize (NULL = default stream).
//
// Returns:
//  - hipSuccess: All operations completed successfully.
//  - hipErrorInvalidResourceHandle: Invalid stream handle.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorLaunchFailure: A kernel launch in the stream failed.
//  - hipErrorIllegalAddress: Invalid memory access in stream operations.
//  - hipErrorUnknown: Internal error during synchronization.
//
// Synchronization: This operation blocks the host thread until all
// previously enqueued operations in the stream have completed.
//
// Stream behavior:
// - If stream is NULL, synchronizes the default stream.
// - Blocks until all operations enqueued before this call complete.
// - Operations enqueued after this call are not affected.
// - Does not synchronize with other streams.
//
// Multi-GPU: Synchronizes operations on the device associated with the
// stream.
//
// Performance note: Consider using hipStreamQuery for non-blocking status
// checks or hipEventSynchronize for finer-grained synchronization.
//
// Graph capture: Not supported. Returns hipErrorStreamCaptureUnsupported.
//
// See also: hipStreamQuery, hipDeviceSynchronize, hipEventSynchronize.
HIPAPI hipError_t hipStreamSynchronize(hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  HIP_DEBUG_LOG("[HIP_API] hipStreamSynchronize(stream=%p) called\n",
                (void*)stream);

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t init_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  if (!stream || stream == hipStreamLegacy) {
    if (iree_hip_context_invalidate_visible_captures(resolved_stream.context)) {
      iree_hip_resolved_stream_release(&resolved_stream);
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
    }

    iree_status_t status =
        iree_hal_streaming_context_synchronize_legacy_default(
            resolved_stream.context);
    iree_hip_resolved_stream_release(&resolved_stream);
    hipError_t result = iree_status_to_hip_result(status);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  if (iree_hip_context_invalidate_stream_blocking_capture(
          resolved_stream.context, resolved_stream.stream)) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
  }

  iree_status_t status =
      iree_hal_streaming_stream_synchronize(resolved_stream.stream);
  iree_hip_resolved_stream_release(&resolved_stream);
  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Queries the completion status of operations in a stream.
//
// Parameters:
//  - stream: [IN] Stream to query (NULL = default stream).
//
// Returns:
//  - hipSuccess: All operations in the stream have completed.
//  - hipErrorNotReady: Operations are still in progress.
//  - hipErrorInvalidResourceHandle: Invalid stream handle.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorLaunchFailure: A kernel launch in the stream failed.
//
// Synchronization: This operation is non-blocking. Returns immediately with
// the current status.
//
// Stream behavior:
// - If stream is NULL, queries the default stream.
// - Checks if all operations enqueued before this call have completed.
// - Does not wait for operations to complete.
// - Does not affect operations in other streams.
//
// Multi-GPU: Queries operations on the device associated with the stream.
//
// Usage pattern:
// ```c
// while (hipStreamQuery(stream) == hipErrorNotReady) {
//   // Do other work while waiting
// }
// ```
//
// Graph capture: Not supported. Returns hipErrorStreamCaptureUnsupported.
//
//
// See also: hipStreamSynchronize, hipEventQuery, hipDeviceSynchronize.
HIPAPI hipError_t hipStreamQuery(hipStream_t stream) {
  HIP_API_BEGIN();
  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t init_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }

  if (iree_hip_context_invalidate_stream_blocking_capture(
          resolved_stream.context, resolved_stream.stream)) {
    iree_hip_resolved_stream_release(&resolved_stream);
    HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
  }

  iree_hal_streaming_completion_state_t completion_state =
      IREE_HAL_STREAMING_COMPLETION_STATE_PENDING;
  iree_status_t status = iree_ok_status();
  if (!stream || stream == hipStreamLegacy) {
    status = iree_hal_streaming_context_query(resolved_stream.context,
                                              &completion_state);
  } else {
    status = iree_hal_streaming_stream_query(resolved_stream.stream,
                                             &completion_state);
  }
  iree_hip_resolved_stream_release(&resolved_stream);
  hipError_t result =
      iree_status_is_ok(status)
          ? (completion_state == IREE_HAL_STREAMING_COMPLETION_STATE_COMPLETE
                 ? hipSuccess
                 : hipErrorNotReady)
          : iree_status_to_hip_result(status);
  HIP_RETURN_ERROR(result);
}

// Makes a stream wait for an event to complete.
//
// Parameters:
//  - stream: [IN] Stream that will wait (NULL = default stream).
//  - event: [IN] Event to wait for.
//  - flags: [IN] Reserved for future use (must be 0).
//
// Returns:
//  - hipSuccess: Wait dependency added successfully.
//  - hipErrorInvalidResourceHandle: Invalid stream or event handle.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorInvalidValue: Invalid flags or NULL event.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is asynchronous. Adds a dependency to the
// stream but does not block the host.
//
// Stream behavior:
// - If stream is NULL, uses the default stream.
// - The event can be from the same or different device.
// - Graph capture: Supported. Creates wait node when capturing.
// - Stream will wait for the event before executing subsequent operations.
// - Does not affect operations already enqueued in the stream.
// - The event can be from the same or different stream.
// - The event can be from the same or different device.
//
// Multi-GPU: Enables cross-device synchronization when event is from a
// different device.
//
// Usage pattern:
// ```c
// hipEventRecord(event, stream1);
// hipStreamWaitEvent(stream2, event, 0);  // stream2 waits for stream1
// ```
//
// See also: hipEventRecord, hipEventSynchronize, hipStreamSynchronize.
HIPAPI hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event,
                                     unsigned int flags) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (flags != 0 && flags != hipEventWaitExternal) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_event_t* event_object = NULL;
  hipError_t event_result = iree_hip_event_lookup_retain(event, &event_object);
  if (event_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(event_result);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t init_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (init_result != hipSuccess) {
    iree_hal_streaming_event_release(event_object);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_status_t status = iree_hal_streaming_stream_wait_event(
      resolved_stream.stream, event_object, flags == hipEventWaitExternal);
  iree_hip_resolved_stream_release(&resolved_stream);
  iree_hal_streaming_event_release(event_object);
  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

//===----------------------------------------------------------------------===//
// Stream memory operations
//===----------------------------------------------------------------------===//

// Allocation metadata retained independently of its registry entry.
typedef iree_hal_streaming_retained_buffer_ref_t iree_hip_stream_value_target_t;

// Stream memory operations report a missing explicit stream as a destroyed
// context. Keep that API-specific result at this boundary without changing the
// invalid-handle contract shared by other stream APIs.
static hipError_t iree_hip_resolve_stream_value_stream(
    hipStream_t stream, iree_hip_resolved_stream_t* out_resolved_stream) {
  const hipError_t result =
      iree_hip_resolve_registered_stream(stream, out_resolved_stream);
  if (result == hipErrorContextIsDestroyed && stream &&
      stream != hipStreamLegacy && stream != hipStreamPerThread) {
    return hipErrorStreamDetached;
  }
  return result == hipErrorInvalidResourceHandle ? hipErrorContextIsDestroyed
                                                 : result;
}

static void iree_hip_stream_value_target_deinitialize(
    iree_hip_stream_value_target_t* target) {
  iree_hal_streaming_retained_buffer_ref_deinitialize(target);
  memset(target, 0, sizeof(*target));
}

static hipError_t iree_hip_stream_value_target_initialize(
    iree_hal_streaming_context_t* context, const void* pointer,
    iree_host_size_t byte_length, iree_hip_stream_value_target_t* out_target) {
  memset(out_target, 0, sizeof(*out_target));
  if (!pointer || (uintptr_t)pointer % byte_length != 0) {
    return hipErrorInvalidValue;
  }

  iree_status_t status = iree_hal_streaming_memory_lookup_range_retain(
      context, (iree_hal_streaming_deviceptr_t)(uintptr_t)pointer, byte_length,
      out_target);
  if (!iree_status_is_ok(status) &&
      iree_status_code(status) == IREE_STATUS_NOT_FOUND) {
    iree_status_ignore(status);
    status = iree_hal_streaming_memory_lookup_range_retain_for_context(
        context, (iree_hal_streaming_deviceptr_t)(uintptr_t)pointer,
        byte_length, out_target);
  }
  if (!iree_status_is_ok(status)) {
    iree_status_free(status);
    iree_hip_stream_value_target_deinitialize(out_target);
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

static void iree_hip_stream_value_operation_set_target(
    const iree_hip_stream_value_target_t* target,
    iree_device_size_t target_offset, hrx_atomic_operation_t* out_operation) {
  out_operation->target = target->execution_buffer;
  out_operation->target_offset = target_offset;
  out_operation->flags |= iree_hip_stream_value_target_scope(target);
}

static void iree_hip_stream_value_operation_set_default_target(
    const iree_hip_stream_value_target_t* target,
    hrx_atomic_operation_t* out_operation) {
  iree_hip_stream_value_operation_set_target(target, target->offset,
                                             out_operation);
}

static hipError_t iree_hip_stream_value_status_to_result(iree_status_t status) {
  if (!iree_status_is_ok(status)) {
    const iree_status_code_t status_code = iree_status_code(status);
    if (status_code == IREE_STATUS_ABORTED ||
        status_code == IREE_STATUS_DATA_LOSS) {
      iree_status_free(status);
      return status_code == IREE_STATUS_ABORTED
                 ? hipErrorStreamCaptureUnsupported
                 : hipErrorStreamCaptureInvalidated;
    }
  }
  return iree_status_to_hip_result(status);
}

// Invalidates the complete graph-wide capture transaction for value operations
// that have no graph representation. The caller holds capture admission, so a
// transition cannot begin between this decision and queue acceptance.
static hipError_t iree_hip_stream_value_reject_capture(
    iree_hal_streaming_stream_t* stream) {
  switch (iree_hal_streaming_capture_invalidate(stream)) {
    case IREE_HAL_STREAMING_CAPTURE_STATUS_NONE:
      return hipSuccess;
    case IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE:
      return hipErrorStreamCaptureUnsupported;
    case IREE_HAL_STREAMING_CAPTURE_STATUS_INVALIDATED:
      return hipErrorStreamCaptureInvalidated;
    default:
      IREE_ASSERT_UNREACHABLE("stream capture status must be valid");
      return hipErrorUnknown;
  }
}

typedef struct iree_hip_capture_stream_value_batch_t {
  const hipBatchMemOpNodeParams* params;
  const hrx_atomic_operation_t* operations;
} iree_hip_capture_stream_value_batch_t;

static iree_status_t iree_hip_capture_record_stream_value_batch(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, void* user_data,
    iree_hal_streaming_graph_node_t** out_terminal_node) {
  iree_hip_capture_stream_value_batch_t* capture =
      (iree_hip_capture_stream_value_batch_t*)user_data;
  return iree_hal_streaming_graph_add_batch_mem_op_node(
      graph, dependencies, dependency_count, capture->params,
      sizeof(*capture->params), capture->params->paramArray,
      capture->params->count * sizeof(*capture->params->paramArray),
      capture->operations, capture->params->count, out_terminal_node);
}

// Records write-only stream memory operations as one public batch node. The
// graph stores both the HIP query payload and semantic HRX operation targets so
// replay never depends on the continued presence of raw pointers in a registry.
static hipError_t iree_hip_stream_value_try_capture_batch(
    iree_hal_streaming_stream_t* stream, const hipBatchMemOpNodeParams* params,
    const hrx_atomic_operation_t* operations, bool* out_captured) {
  iree_hip_capture_stream_value_batch_t capture = {
      .params = params,
      .operations = operations,
  };
  iree_status_t status = iree_hal_streaming_capture_try_record_node(
      stream, iree_hip_capture_record_stream_value_batch, &capture,
      out_captured);
  return iree_hip_stream_value_status_to_result(status);
}

static hipError_t iree_hip_enqueue_stream_value_write(
    hipStream_t stream, void* pointer, uint64_t value, unsigned int flags,
    iree_host_size_t byte_length) {
  if (!pointer || (uintptr_t)pointer % byte_length != 0) {
    return hipErrorInvalidValue;
  }
  const hrx_atomic_width_t width = byte_length == sizeof(uint32_t)
                                       ? HRX_ATOMIC_WIDTH_32
                                       : HRX_ATOMIC_WIDTH_64;
  hrx_atomic_operation_t operation;
  iree_status_t status = iree_hip_stream_write_value_operation_initialize(
      value, flags, width, &operation);
  if (!iree_status_is_ok(status)) {
    return iree_status_to_hip_result(status);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t result =
      iree_hip_resolve_stream_value_stream(stream, &resolved_stream);
  if (result != hipSuccess) {
    return result;
  }

  iree_hip_stream_value_target_t target;
  result = iree_hip_stream_value_target_initialize(
      resolved_stream.context, pointer, byte_length, &target);
  if (result != hipSuccess) {
    iree_hip_resolved_stream_release(&resolved_stream);
    return result;
  }
  iree_hip_stream_value_operation_set_default_target(&target, &operation);
  hipStreamBatchMemOpParams hip_operation = {0};
  hip_operation.writeValue.operation = byte_length == sizeof(uint32_t)
                                           ? hipStreamMemOpWriteValue32
                                           : hipStreamMemOpWriteValue64;
  hip_operation.writeValue.address = (hipDeviceptr_t)(uintptr_t)pointer;
  hip_operation.writeValue.value64 = value;
  hip_operation.writeValue.flags = flags;
  const hipBatchMemOpNodeParams graph_params = {
      .ctx = (hipCtx_t)resolved_stream.context,
      .count = 1,
      .paramArray = &hip_operation,
      .flags = 0,
  };
  status = iree_hal_streaming_capture_admission_enter(
      &resolved_stream.context->capture_admission);
  const bool admitted = iree_status_is_ok(status);
  if (!admitted) {
    result = iree_status_to_hip_result(status);
  }
  if (result == hipSuccess) {
    result = iree_hip_order_legacy_stream_dependencies(resolved_stream.context,
                                                       resolved_stream.stream);
  }
  if (result == hipSuccess) {
    bool captured = false;
    result = iree_hip_stream_value_try_capture_batch(
        resolved_stream.stream, &graph_params, &operation, &captured);
    if (result == hipSuccess && !captured) {
      status = iree_hal_streaming_queue_value_operations(resolved_stream.stream,
                                                         1, &operation);
      result = iree_hip_stream_value_status_to_result(status);
    }
  }
  if (admitted) {
    iree_hal_streaming_capture_admission_leave(
        &resolved_stream.context->capture_admission);
  }

  iree_hip_stream_value_target_deinitialize(&target);
  iree_hip_resolved_stream_release(&resolved_stream);
  return result;
}

static hipError_t iree_hip_enqueue_stream_value_wait(
    hipStream_t stream, const void* pointer, uint64_t value, unsigned int flags,
    uint64_t mask, iree_host_size_t byte_length) {
  if (!pointer || (uintptr_t)pointer % byte_length != 0) {
    return hipErrorInvalidValue;
  }
  const hrx_atomic_width_t width = byte_length == sizeof(uint32_t)
                                       ? HRX_ATOMIC_WIDTH_32
                                       : HRX_ATOMIC_WIDTH_64;
  hrx_atomic_operation_t operation;
  iree_status_t status = iree_hip_stream_wait_value_operation_initialize(
      value, mask, flags, width, &operation);
  if (!iree_status_is_ok(status)) {
    return iree_status_to_hip_result(status);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t result =
      iree_hip_resolve_stream_value_stream(stream, &resolved_stream);
  if (result != hipSuccess) {
    return result;
  }

  iree_hip_stream_value_target_t target;
  result = iree_hip_stream_value_target_initialize(
      resolved_stream.context, pointer, byte_length, &target);
  if (result != hipSuccess) {
    iree_hip_resolved_stream_release(&resolved_stream);
    return result;
  }
  iree_hip_stream_value_operation_set_default_target(&target, &operation);

  status = iree_hal_streaming_capture_admission_enter(
      &resolved_stream.context->capture_admission);
  const bool admitted = iree_status_is_ok(status);
  if (!admitted) {
    result = iree_status_to_hip_result(status);
  }
  if (result == hipSuccess) {
    result = iree_hip_stream_value_reject_capture(resolved_stream.stream);
  }
  if (result == hipSuccess) {
    result = iree_hip_order_legacy_stream_dependencies(resolved_stream.context,
                                                       resolved_stream.stream);
  }
  if (result == hipSuccess) {
    status = iree_hal_streaming_queue_value_operations(resolved_stream.stream,
                                                       1, &operation);
    result = iree_hip_stream_value_status_to_result(status);
  }
  if (admitted) {
    iree_hal_streaming_capture_admission_leave(
        &resolved_stream.context->capture_admission);
  }

  iree_hip_stream_value_target_deinitialize(&target);
  iree_hip_resolved_stream_release(&resolved_stream);
  return result;
}

// Writes a 32-bit value to memory as part of stream execution.
HIPAPI hipError_t hipStreamWriteValue32(hipStream_t stream, void* ptr,
                                        uint32_t value, unsigned int flags) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(iree_hip_enqueue_stream_value_write(stream, ptr, value,
                                                       flags, sizeof(value)));
}

// Writes a 64-bit value to device memory as part of stream execution.
HIPAPI hipError_t hipStreamWriteValue64(hipStream_t stream, void* ptr,
                                        uint64_t value, unsigned int flags) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(iree_hip_enqueue_stream_value_write(stream, ptr, value,
                                                       flags, sizeof(value)));
}

// Waits until a 32-bit value meets a condition as part of stream execution.
HIPAPI hipError_t hipStreamWaitValue32(hipStream_t stream, void* ptr,
                                       uint32_t value, unsigned int flags,
                                       uint32_t mask) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(iree_hip_enqueue_stream_value_wait(stream, ptr, value, flags,
                                                      mask, sizeof(value)));
}

// Waits until a 64-bit value meets a condition as part of stream execution.
HIPAPI hipError_t hipStreamWaitValue64(hipStream_t stream, void* ptr,
                                       uint64_t value, unsigned int flags,
                                       uint64_t mask) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(iree_hip_enqueue_stream_value_wait(stream, ptr, value, flags,
                                                      mask, sizeof(value)));
}

typedef struct iree_hip_stream_value_decoded_operation_t {
  // Raw address named by the public operation.
  const void* address;
  // Width of the naturally aligned target cell.
  iree_host_size_t byte_length;
  // Queue-independent operation awaiting target resolution.
  hrx_atomic_operation_t operation;
} iree_hip_stream_value_decoded_operation_t;

enum { IREE_HIP_STREAM_VALUE_INLINE_BATCH_CAPACITY = 16 };

typedef struct iree_hip_stream_value_prepared_batch_t {
  // Semantic operations ready for submission or graph storage.
  hrx_atomic_operation_t* operations;
  // Unique retained targets used while resolving operation addresses.
  iree_hip_stream_value_target_t* targets;
  // Decoded operations retained until target ranges have been indexed.
  iree_hip_stream_value_decoded_operation_t* decoded_operations;
  // Allocation ranges requested by each decoded operation.
  iree_hal_streaming_memory_range_request_t* range_requests;
  // Retained target and byte offset matched to each requested range.
  iree_hal_streaming_memory_range_match_t* range_matches;
  // Number of operations represented by this batch.
  iree_host_size_t operation_count;
  // Number of initialized entries in |targets|.
  iree_host_size_t target_count;
  // True when at least one operation waits for a value.
  bool contains_wait;
  // Heap storage used when the inline capacity is exceeded.
  void* allocated_storage;
  // Inline semantic operation storage.
  hrx_atomic_operation_t
      inline_operations[IREE_HIP_STREAM_VALUE_INLINE_BATCH_CAPACITY];
  // Inline retained target storage.
  iree_hip_stream_value_target_t
      inline_targets[IREE_HIP_STREAM_VALUE_INLINE_BATCH_CAPACITY];
  // Inline decoded-operation storage.
  iree_hip_stream_value_decoded_operation_t
      inline_decoded_operations[IREE_HIP_STREAM_VALUE_INLINE_BATCH_CAPACITY];
  // Inline allocation-range request storage.
  iree_hal_streaming_memory_range_request_t
      inline_range_requests[IREE_HIP_STREAM_VALUE_INLINE_BATCH_CAPACITY];
  // Inline allocation-range match storage.
  iree_hal_streaming_memory_range_match_t
      inline_range_matches[IREE_HIP_STREAM_VALUE_INLINE_BATCH_CAPACITY];
} iree_hip_stream_value_prepared_batch_t;

static hipError_t iree_hip_stream_value_operation_decode(
    const hipStreamBatchMemOpParams* params,
    iree_hip_stream_value_decoded_operation_t* out_operation) {
  memset(out_operation, 0, sizeof(*out_operation));
  const void* address = NULL;
  iree_status_t status = iree_ok_status();
  iree_host_size_t byte_length = 0;
  switch (params->operation) {
    case hipStreamMemOpWaitValue32:
      byte_length = sizeof(uint32_t);
      address = params->waitValue.address;
      status = iree_hip_stream_wait_value_operation_initialize(
          params->waitValue.value, UINT32_MAX, params->waitValue.flags,
          HRX_ATOMIC_WIDTH_32, &out_operation->operation);
      break;
    case hipStreamMemOpWriteValue32:
      byte_length = sizeof(uint32_t);
      address = params->writeValue.address;
      status = iree_hip_stream_write_value_operation_initialize(
          params->writeValue.value, params->writeValue.flags,
          HRX_ATOMIC_WIDTH_32, &out_operation->operation);
      break;
    case hipStreamMemOpWaitValue64:
      byte_length = sizeof(uint64_t);
      address = params->waitValue.address;
      status = iree_hip_stream_wait_value_operation_initialize(
          params->waitValue.value64, UINT64_MAX, params->waitValue.flags,
          HRX_ATOMIC_WIDTH_64, &out_operation->operation);
      break;
    case hipStreamMemOpWriteValue64:
      byte_length = sizeof(uint64_t);
      address = params->writeValue.address;
      status = iree_hip_stream_write_value_operation_initialize(
          params->writeValue.value64, params->writeValue.flags,
          HRX_ATOMIC_WIDTH_64, &out_operation->operation);
      break;
    case hipStreamMemOpFlushRemoteWrites:
    case hipStreamMemOpBarrier:
    default:
      return hipErrorInvalidValue;
  }
  if (!iree_status_is_ok(status)) {
    return iree_status_to_hip_result(status);
  }
  if (!address || (uintptr_t)address % byte_length != 0) {
    return hipErrorInvalidValue;
  }

  out_operation->address = address;
  out_operation->byte_length = byte_length;
  return hipSuccess;
}

static void iree_hip_stream_value_operation_initialize_decoded(
    const iree_hip_stream_value_decoded_operation_t* decoded,
    const iree_hip_stream_value_target_t* allocation,
    iree_device_size_t target_offset, hrx_atomic_operation_t* out_operation) {
  *out_operation = decoded->operation;
  iree_hip_stream_value_operation_set_target(allocation, target_offset,
                                             out_operation);
}

static void iree_hip_stream_value_prepared_batch_deinitialize(
    iree_hip_stream_value_prepared_batch_t* batch) {
  for (iree_host_size_t i = 0; i < batch->target_count; ++i) {
    iree_hip_stream_value_target_deinitialize(&batch->targets[i]);
  }
  iree_allocator_free(iree_allocator_system(), batch->allocated_storage);
  memset(batch, 0, sizeof(*batch));
}

static hipError_t iree_hip_stream_value_prepared_batch_initialize(
    iree_hal_streaming_context_t* context, iree_host_size_t operation_count,
    const hipStreamBatchMemOpParams* param_array,
    iree_hip_stream_value_prepared_batch_t* out_batch) {
  memset(out_batch, 0, sizeof(*out_batch));
  out_batch->operations = out_batch->inline_operations;
  out_batch->targets = out_batch->inline_targets;
  out_batch->decoded_operations = out_batch->inline_decoded_operations;
  out_batch->range_requests = out_batch->inline_range_requests;
  out_batch->range_matches = out_batch->inline_range_matches;
  out_batch->operation_count = operation_count;

  if (operation_count > IREE_HIP_STREAM_VALUE_INLINE_BATCH_CAPACITY) {
    iree_host_size_t operations_size = 0;
    iree_host_size_t targets_size = 0;
    iree_host_size_t decoded_operations_size = 0;
    iree_host_size_t range_requests_size = 0;
    iree_host_size_t range_matches_size = 0;
    iree_host_size_t targets_offset = 0;
    iree_host_size_t decoded_operations_offset = 0;
    iree_host_size_t range_requests_offset = 0;
    iree_host_size_t range_matches_offset = 0;
    iree_host_size_t total_size = 0;
    if (IREE_UNLIKELY(
            !iree_host_size_checked_mul(operation_count,
                                        sizeof(hrx_atomic_operation_t),
                                        &operations_size) ||
            !iree_host_size_checked_align(operations_size, iree_max_align_t,
                                          &targets_offset) ||
            !iree_host_size_checked_mul(operation_count,
                                        sizeof(iree_hip_stream_value_target_t),
                                        &targets_size) ||
            !iree_host_size_checked_add(targets_offset, targets_size,
                                        &decoded_operations_offset) ||
            !iree_host_size_checked_align(decoded_operations_offset,
                                          iree_max_align_t,
                                          &decoded_operations_offset) ||
            !iree_host_size_checked_mul(
                operation_count,
                sizeof(iree_hip_stream_value_decoded_operation_t),
                &decoded_operations_size) ||
            !iree_host_size_checked_add(decoded_operations_offset,
                                        decoded_operations_size,
                                        &range_requests_offset) ||
            !iree_host_size_checked_align(range_requests_offset,
                                          iree_max_align_t,
                                          &range_requests_offset) ||
            !iree_host_size_checked_mul(
                operation_count,
                sizeof(iree_hal_streaming_memory_range_request_t),
                &range_requests_size) ||
            !iree_host_size_checked_add(range_requests_offset,
                                        range_requests_size,
                                        &range_matches_offset) ||
            !iree_host_size_checked_align(range_matches_offset,
                                          iree_max_align_t,
                                          &range_matches_offset) ||
            !iree_host_size_checked_mul(
                operation_count,
                sizeof(iree_hal_streaming_memory_range_match_t),
                &range_matches_size) ||
            !iree_host_size_checked_add(range_matches_offset,
                                        range_matches_size, &total_size))) {
      return hipErrorInvalidValue;
    }
    iree_status_t status = iree_allocator_malloc_uninitialized(
        iree_allocator_system(), total_size, &out_batch->allocated_storage);
    if (!iree_status_is_ok(status)) {
      return iree_status_to_hip_result(status);
    }
    out_batch->operations =
        (hrx_atomic_operation_t*)out_batch->allocated_storage;
    out_batch->targets =
        (iree_hip_stream_value_target_t*)((uint8_t*)
                                              out_batch->allocated_storage +
                                          targets_offset);
    out_batch->decoded_operations =
        (iree_hip_stream_value_decoded_operation_t*)((uint8_t*)out_batch
                                                         ->allocated_storage +
                                                     decoded_operations_offset);
    out_batch->range_requests =
        (iree_hal_streaming_memory_range_request_t*)((uint8_t*)out_batch
                                                         ->allocated_storage +
                                                     range_requests_offset);
    out_batch->range_matches =
        (iree_hal_streaming_memory_range_match_t*)((uint8_t*)out_batch
                                                       ->allocated_storage +
                                                   range_matches_offset);
  }

  hipError_t result = hipSuccess;
  for (iree_host_size_t i = 0; i < operation_count; ++i) {
    iree_hip_stream_value_decoded_operation_t* decoded =
        &out_batch->decoded_operations[i];
    result = iree_hip_stream_value_operation_decode(&param_array[i], decoded);
    if (result != hipSuccess) {
      break;
    }
    out_batch->range_requests[i] = (iree_hal_streaming_memory_range_request_t){
        .address = (uint64_t)(uintptr_t)decoded->address,
        .length = decoded->byte_length,
    };
    out_batch->contains_wait |=
        decoded->operation.kind == HRX_ATOMIC_OPERATION_WAIT;
  }

  if (result == hipSuccess) {
    iree_status_t status =
        iree_hal_streaming_memory_lookup_ranges_retain_for_context(
            context, operation_count, out_batch->range_requests,
            operation_count, out_batch->targets, &out_batch->target_count,
            out_batch->range_matches);
    if (!iree_status_is_ok(status)) {
      iree_status_free(status);
      result = hipErrorInvalidValue;
    }
  }

  for (iree_host_size_t i = 0; result == hipSuccess && i < operation_count;
       ++i) {
    const iree_hip_stream_value_decoded_operation_t* decoded =
        &out_batch->decoded_operations[i];
    const iree_hal_streaming_memory_range_match_t match =
        out_batch->range_matches[i];
    if (IREE_UNLIKELY(match.ref_index >= out_batch->target_count)) {
      result = hipErrorInvalidValue;
      break;
    }
    const iree_hip_stream_value_target_t* target =
        &out_batch->targets[match.ref_index];
    iree_hip_stream_value_operation_initialize_decoded(
        decoded, target, match.offset, &out_batch->operations[i]);
  }
  if (result != hipSuccess) {
    iree_hip_stream_value_prepared_batch_deinitialize(out_batch);
  }
  return result;
}

HIPAPI hipError_t hipStreamBatchMemOp(hipStream_t stream, unsigned int count,
                                      hipStreamBatchMemOpParams* param_array,
                                      unsigned int flags) {
  HIP_API_BEGIN();
  if (!param_array || count == 0 || count > 256 || flags != 0) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t result =
      iree_hip_resolve_stream_value_stream(stream, &resolved_stream);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }

  iree_hip_stream_value_prepared_batch_t batch;
  result = iree_hip_stream_value_prepared_batch_initialize(
      resolved_stream.context, count, param_array, &batch);

  iree_status_t status = iree_ok_status();
  bool admitted = false;
  if (result == hipSuccess) {
    status = iree_hal_streaming_capture_admission_enter(
        &resolved_stream.context->capture_admission);
    admitted = iree_status_is_ok(status);
  }
  if (result == hipSuccess && !admitted) {
    result = iree_status_to_hip_result(status);
  }
  if (result == hipSuccess) {
    result = iree_hip_order_legacy_stream_dependencies(resolved_stream.context,
                                                       resolved_stream.stream);
  }
  if (result == hipSuccess) {
    bool captured = false;
    if (batch.contains_wait) {
      result = iree_hip_stream_value_reject_capture(resolved_stream.stream);
    } else {
      const hipBatchMemOpNodeParams graph_params = {
          .ctx = (hipCtx_t)resolved_stream.context,
          .count = count,
          .paramArray = param_array,
          .flags = 0,
      };
      result = iree_hip_stream_value_try_capture_batch(
          resolved_stream.stream, &graph_params, batch.operations, &captured);
    }
    if (result == hipSuccess && !captured) {
      status = iree_hal_streaming_queue_value_operations(
          resolved_stream.stream, count, batch.operations);
      result = iree_hip_stream_value_status_to_result(status);
    }
  }
  if (admitted) {
    iree_hal_streaming_capture_admission_leave(
        &resolved_stream.context->capture_admission);
  }

  iree_hip_stream_value_prepared_batch_deinitialize(&batch);
  iree_hip_resolved_stream_release(&resolved_stream);
  HIP_RETURN_ERROR(result);
}

//===----------------------------------------------------------------------===//
// Extended stream creation (CU mask)
//===----------------------------------------------------------------------===//

HIPAPI hipError_t hipExtStreamCreateWithCUMask(hipStream_t* stream,
                                               uint32_t mask_count,
                                               const uint32_t* mask) {
  HIP_API_BEGIN();
  if (!stream || mask_count == 0 || !mask) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_context_t* context = NULL;
  hipError_t result = iree_hip_ensure_context(&context);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }

  const iree_hal_queue_family_t* queue_family =
      iree_hal_queue_family(context->queue);
  const iree_hal_streaming_execution_resource_set_t* resource_set = NULL;
  iree_status_t status = iree_hip_execution_resource_intern_sm_cu_mask(
      context->device_entry, queue_family, mask_count, mask, &resource_set);
  const iree_hal_queue_family_spec_t* family_spec =
      iree_hal_queue_family_spec(queue_family);
  // Interned full-family sets are explicit. Reuse the primary hardware queue
  // for them instead of paying to create an equivalent HSA queue.
  hrx_queue_params_t queue_params = {0};
  if (iree_status_is_ok(status) &&
      resource_set->resources.count != family_spec->execution_resource_count) {
    queue_params.execution_resources.count = resource_set->resources.count;
    queue_params.execution_resources.ordinals =
        resource_set->resources.ordinals;
  }
  if (iree_status_is_ok(status)) {
    status = iree_hip_stream_create(context, &queue_params, hipStreamDefault,
                                    /*priority=*/0,
                                    iree_hal_semaphore_list_empty(), stream);
  }
  HIP_RETURN_ERROR(iree_status_to_hip_result(status));
}

HIPAPI hipError_t hipExtStreamGetCUMask(hipStream_t stream, uint32_t mask_count,
                                        uint32_t* mask) {
  HIP_API_BEGIN();
  if (!mask || mask_count == 0) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }

  hrx_queue_t queue = iree_hal_streaming_queue_lease_queue(
      &resolved_stream.stream->queue_lease);
  hrx_queue_params_t params;
  iree_status_t status = HRX_CALL(hrx_queue_query_params(queue, &params));
  if (iree_status_is_ok(status)) {
    const iree_hal_queue_family_t* family = iree_hal_device_queue_family(
        resolved_stream.context->device, hrx_queue_get_family_ordinal(queue));
    status = iree_hip_execution_resource_write_sm_cu_mask(
        family,
        (iree_hal_queue_execution_resource_list_t){
            .count = params.execution_resources.count,
            .ordinals = params.execution_resources.ordinals,
        },
        mask_count, mask);
  }
  iree_hip_resolved_stream_release(&resolved_stream);
  HIP_RETURN_ERROR(iree_status_to_hip_result(status));
}

//===----------------------------------------------------------------------===//
// Stream capture mode management
//===----------------------------------------------------------------------===//

// Exchanges the thread's stream capture mode.
// Sets the new mode and returns the previous mode via the mode pointer.
HIPAPI hipError_t
hipThreadExchangeStreamCaptureMode(hipStreamCaptureMode* mode) {
  HIP_API_BEGIN();
  if (!mode) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  switch (*mode) {
    case hipStreamCaptureModeGlobal:
    case hipStreamCaptureModeThreadLocal:
    case hipStreamCaptureModeRelaxed:
      break;
    default:
      HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipStreamCaptureMode old_mode = tls_stream_capture_mode;
  tls_stream_capture_mode = *mode;
  *mode = old_mode;
  HIP_RETURN_ERROR(hipSuccess);
}

//===----------------------------------------------------------------------===//
// Event management
//===----------------------------------------------------------------------===//

// Creates an event object for timing and synchronization.
//
// Parameters:
//  - event: [OUT] Pointer to receive the created event handle.
//
// Returns:
//  - hipSuccess: Event created successfully.
//  - hipErrorInvalidValue: event pointer is NULL.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorMemoryAllocation: Insufficient memory to create event.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous.
//
// Event behavior:
// - Created with default flags (no special behavior).
// - Can be recorded in any stream.
// - Can be used for timing measurements.
// - Can be used for stream synchronization.
// - Must be destroyed with hipEventDestroy().
//
// Multi-GPU: Event can be used across devices for synchronization.
//
// Usage pattern:
// ```c
// hipEvent_t start, stop;
// hipEventCreate(&start);
// hipEventCreate(&stop);
// hipEventRecord(start, stream);
// // ... operations ...
// hipEventRecord(stop, stream);
// hipEventSynchronize(stop);
// float ms;
// hipEventElapsedTime(&ms, start, stop);
// ```
//
// See also: hipEventCreateWithFlags, hipEventDestroy, hipEventRecord,
//           hipEventSynchronize.
HIPAPI hipError_t hipEventCreate(hipEvent_t* event) {
  HIP_API_BEGIN();
  HIP_DEBUG_LOG("[HIP_API] hipEventCreate(event=%p)\n", (void*)event);
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!event) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *event = NULL;

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_event_t* event_obj = NULL;
  iree_status_t status = iree_hal_streaming_event_create(
      context, IREE_HAL_STREAMING_EVENT_FLAG_NONE, context->host_allocator,
      &event_obj);

  if (iree_status_is_ok(status)) {
    status = iree_hip_event_register(event_obj);
  }
  if (iree_status_is_ok(status)) {
    *event = (hipEvent_t)event_obj;
  } else {
    iree_hal_streaming_event_release(event_obj);
  }

  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Creates an event object with specified flags.
//
// Parameters:
//  - event: [OUT] Pointer to receive the created event handle.
//  - flags: [IN] Event creation flags (hipEventDefault, hipEventBlockingSync,
//                hipEventDisableTiming, hipEventInterprocess).
//
// Returns:
//  - hipSuccess: Event created successfully.
//  - hipErrorInvalidValue: event pointer is NULL or invalid flags.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorMemoryAllocation: Insufficient memory to create event.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//
// Synchronization: This operation is synchronous.
//
// Event flags:
// - hipEventDefault (0): Standard event with timing support.
// - hipEventBlockingSync: CPU thread blocks on hipEventSynchronize.
// - hipEventDisableTiming: Faster but cannot be used with
//   hipEventElapsedTime.
// - hipEventInterprocess: Event can be shared across processes.
//
// Multi-GPU: Event can be used across devices for synchronization.
//
// Performance note: hipEventDisableTiming creates lighter-weight events
// when timing is not needed.
//
// See also: hipEventCreate, hipEventDestroy, hipEventRecord.
HIPAPI hipError_t hipEventCreateWithFlags(hipEvent_t* event,
                                          unsigned int flags) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!event) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *event = NULL;
  if (!iree_hip_event_create_flags_are_valid(flags)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_event_t* event_obj = NULL;
  iree_status_t status = iree_hal_streaming_event_create(
      context, iree_hip_event_flags_to_internal(flags), context->host_allocator,
      &event_obj);

  if (iree_status_is_ok(status)) {
    status = iree_hip_event_register(event_obj);
  }
  if (iree_status_is_ok(status)) {
    *event = (hipEvent_t)event_obj;
  } else {
    iree_hal_streaming_event_release(event_obj);
  }

  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Destroys an event object.
//
// Parameters:
//  - event: [IN] Event handle to destroy.
//
// Returns:
//  - hipSuccess: Event destroyed successfully.
//  - hipErrorInvalidResourceHandle: Invalid event handle.
//  - hipErrorContextIsDestroyed: Associated context already destroyed.
//
// Synchronization: This operation is synchronous. Waits for the event to
// complete if it has been recorded but not yet reached.
//
// Event behavior:
// - All uses of the event must complete before destruction.
// - After destruction, the event handle becomes invalid.
// - A destroyed event is rejected as an invalid resource handle.
//
// Multi-GPU: Event must be destroyed from a context that can access it.
//
// Warning: Ensure the event has completed or been synchronized before
// destroying.
//
// See also: hipEventCreate, hipEventCreateWithFlags, hipEventSynchronize.
HIPAPI hipError_t hipEventDestroy(hipEvent_t event) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!iree_hip_event_unregister(event)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidResourceHandle);
  }
  iree_hal_streaming_event_clear_capture((iree_hal_streaming_event_t*)event);
  iree_hal_streaming_event_release((iree_hal_streaming_event_t*)event);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Records an event in a stream for timing and synchronization.
//
// Parameters:
//  - event: [IN] Event handle to record.
//  - stream: [IN] Stream to record the event in (NULL = default stream).
//
// Returns:
//  - hipSuccess: Event recorded successfully.
//  - hipErrorInvalidValue: A queue operation this record submits was rejected.
//  - hipErrorInvalidHandle: The event or the stream is not a live handle, or
//    the stream belongs to a context other than the one that created the
//    event.
//  - hipErrorContextIsDestroyed: The stream's context has been destroyed.
//  - hipErrorNoDevice: No device is visible to the runtime.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//  - hipErrorOutOfMemory: An allocation this record needs failed - a timed
//    record's tick slot, or the capture dependency list a captured record
//    grows - or the stream's timeline values ran out.
//  - hipErrorUnknown: Internal error during recording.
//
// Synchronization: This operation is asynchronous.
//
// Stream behavior:
// - The event captures the current position in the stream's command queue.
// - All previously enqueued operations in the stream must complete before
//   the event is signaled.
// - The record submits the work already recorded on the stream before
//   enqueueing itself, so a failure to submit that work is reported here.
//   Neither step happens while the stream is capturing.
// - If stream is NULL, uses the current context's default stream.
// - The stream must belong to the context that created the event, whether or
//   not it is capturing. This binding refuses the pair itself, ahead of the
//   record, so a capturing stream is held to the rule as well even though the
//   streaming layer's record accepts one from any context.
// - Graph capture: Supported. A record made on a capturing stream snapshots
//   the stream's dependency frontier onto the event and associates the event
//   with the graph being captured, so that a later wait on the event joins
//   that capture. No node is created, no queue point is named, and nothing is
//   submitted.
// - The event can be waited on by other streams using hipStreamWaitEvent().
// - The event can be queried with hipEventQuery() or synchronized with
//   hipEventSynchronize().
//
// Multi-GPU: Events can be used for synchronization across devices.
//
// Warning: Recording an event multiple times overwrites the previous
// recording. Wait for the event to complete before re-recording.
//
// Note: Use hipEventElapsedTime() to measure the interval between two records;
// records made on different streams of one device share a clock.
static hipError_t iree_hip_event_record(hipEvent_t event, hipStream_t stream,
                                        unsigned int flags) {
  if (flags != hipEventRecordDefault && flags != hipEventRecordExternal) {
    return hipErrorInvalidValue;
  }
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_streaming_event_t* event_object = NULL;
  hipError_t event_result = iree_hip_event_lookup_retain(event, &event_object);
  if (event_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    return event_result;
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t init_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (init_result != hipSuccess) {
    iree_hal_streaming_event_release(event_object);
    IREE_TRACE_ZONE_END(z0);
    return init_result;
  }

  if (event_object->context != resolved_stream.context) {
    iree_hip_resolved_stream_release(&resolved_stream);
    iree_hal_streaming_event_release(event_object);
    IREE_TRACE_ZONE_END(z0);
    return hipErrorInvalidHandle;
  }

  iree_status_t status = iree_hal_streaming_event_record(
      event_object, resolved_stream.stream, flags == hipEventRecordExternal);
  iree_hip_resolved_stream_release(&resolved_stream);
  iree_hal_streaming_event_release(event_object);
  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  return result;
}

HIPAPI hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(iree_hip_event_record(event, stream, hipEventRecordDefault));
}

// Records a stream point, or an explicit replayable node for external capture.
HIPAPI hipError_t hipEventRecordWithFlags(hipEvent_t event, hipStream_t stream,
                                          unsigned int flags) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(iree_hip_event_record(event, stream, flags));
}

// Waits for an event to complete.
//
// Parameters:
//  - event: [IN] Event to wait for.
//
// Returns:
//  - hipSuccess: Event has completed.
//  - hipErrorInvalidResourceHandle: Invalid event handle.
//  - hipErrorLaunchFailure: A kernel launch associated with event failed.
//  - hipErrorIllegalAddress: Invalid memory access in associated operations.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//  - hipErrorCapturedEvent: The event's last record went into a stream
//    capture, which names a dependency frontier and no queue point.
//
// Synchronization: This operation blocks the host thread until the event
// completes.
//
// Event behavior:
// - Blocks until all operations before the event recording have completed.
// - If event has not been recorded, returns immediately with hipSuccess.
// - If hipEventBlockingSync flag was used, may yield CPU to other threads.
//
// Multi-GPU: Can synchronize events from other devices.
//
// Performance note: For polling without blocking, use hipEventQuery.
//
// Graph capture: An event whose last record went into a stream capture is
// refused with hipErrorCapturedEvent, and a stream of the current context
// capturing into that graph is invalidated.
//
// See also: hipEventQuery, hipEventRecord, hipStreamSynchronize.
HIPAPI hipError_t hipEventSynchronize(hipEvent_t event) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  HIP_DEBUG_LOG("[HIP_API] hipEventSynchronize(event=%p) called\n",
                (void*)event);

  iree_hal_streaming_event_t* streaming_event = NULL;
  hipError_t event_result =
      iree_hip_event_lookup_retain(event, &streaming_event);
  if (event_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(event_result);
  }

  // Check if any stream is capturing - synchronous operations not allowed
  // during capture. Note: We need to check global capture status since events
  // can be shared across streams.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    iree_hal_streaming_event_release(streaming_event);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  unsigned long long capture_id = 0;
  iree_hal_streaming_graph_t* capture_graph =
      iree_hal_streaming_event_acquire_capture_graph(streaming_event,
                                                     &capture_id);
  if (capture_graph) {
    iree_hip_context_invalidate_capture_graph(capture_graph, capture_id);
    iree_hal_streaming_graph_release(capture_graph);
    iree_hal_streaming_event_release(streaming_event);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorCapturedEvent);
  }

  iree_status_t status = iree_hal_streaming_event_synchronize(streaming_event);
  iree_hal_streaming_event_release(streaming_event);
  hipError_t result = iree_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Queries the completion status of an event.
//
// Parameters:
//  - event: [IN] Event to query.
//
// Returns:
//  - hipSuccess: Event has completed.
//  - hipErrorNotReady: Event has not completed.
//  - hipErrorInvalidResourceHandle: Invalid event handle.
//  - hipErrorLaunchFailure: A kernel launch associated with event failed.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//  - hipErrorCapturedEvent: The event's last record went into a stream
//    capture, which names a dependency frontier and no queue point.
//
// Synchronization: Never waits for a record to complete; an event whose record
// is still outstanding is reported as hipErrorNotReady. Refusing a captured
// event takes a reference to the graph that capture is building and drops it
// again, and dropping the last reference frees the host allocations the graph
// owns, which synchronizes every context.
//
// Event behavior:
// - Checks if all operations before the event recording have completed.
// - If event has not been recorded, returns hipSuccess.
// - Does not wait for the event to complete.
//
// Multi-GPU: Can query events from other devices.
//
// Usage pattern:
// ```c
// while (hipEventQuery(event) == hipErrorNotReady) {
//   // Do other work while waiting
// }
// ```
//
// Graph capture: An event whose last record went into a stream capture is
// refused with hipErrorCapturedEvent, and a stream of the current context
// capturing into that graph is invalidated.
//
// See also: hipEventSynchronize, hipEventRecord, hipStreamQuery.
HIPAPI hipError_t hipEventQuery(hipEvent_t event) {
  HIP_API_BEGIN();
  iree_hal_streaming_event_t* streaming_event = NULL;
  hipError_t event_result =
      iree_hip_event_lookup_retain(event, &streaming_event);
  if (event_result != hipSuccess) {
    HIP_RETURN_ERROR(event_result);
  }

  // Check if any stream is capturing - synchronous operations not allowed
  // during capture. Note: We need to check global capture status since events
  // can be shared across streams.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    iree_hal_streaming_event_release(streaming_event);
    HIP_RETURN_ERROR(init_result);
  }

  unsigned long long capture_id = 0;
  iree_hal_streaming_graph_t* capture_graph =
      iree_hal_streaming_event_acquire_capture_graph(streaming_event,
                                                     &capture_id);
  if (capture_graph) {
    iree_hip_context_invalidate_capture_graph(capture_graph, capture_id);
    iree_hal_streaming_graph_release(capture_graph);
    iree_hal_streaming_event_release(streaming_event);
    HIP_RETURN_ERROR(hipErrorCapturedEvent);
  }

  iree_hal_streaming_completion_state_t completion_state =
      IREE_HAL_STREAMING_COMPLETION_STATE_PENDING;
  iree_status_t status =
      iree_hal_streaming_event_query(streaming_event, &completion_state);
  iree_hal_streaming_event_release(streaming_event);
  hipError_t result =
      iree_status_is_ok(status)
          ? (completion_state == IREE_HAL_STREAMING_COMPLETION_STATE_COMPLETE
                 ? hipSuccess
                 : hipErrorNotReady)
          : iree_status_to_hip_result(status);
  HIP_RETURN_ERROR(result);
}

// Invalidates the stream capture |event|'s last record went into. An event
// that names no capture invalidates nothing: one whose last record was
// submitted, and one that has never been recorded.
//
// The retained graph and exact session id identify the capture to invalidate;
// no current or event context search participates in session selection.
static void iree_hip_invalidate_event_capture(
    iree_hal_streaming_event_t* event) {
  unsigned long long capture_id = 0;
  iree_hal_streaming_graph_t* capture_graph =
      iree_hal_streaming_event_acquire_capture_graph(event, &capture_id);
  iree_hip_context_invalidate_capture_graph(capture_graph, capture_id);
  iree_hal_streaming_graph_release(capture_graph);
}

// Computes elapsed time between two events.
//
// Parameters:
//  - ms: [OUT] Pointer to receive elapsed time in milliseconds.
//  - start: [IN] Start event (must have been recorded earlier).
//  - stop: [IN] Stop event (must have been recorded later).
//
// Returns:
//  - hipSuccess: Time computed successfully.
//  - hipErrorInvalidValue: ms is NULL.
//  - hipErrorInvalidHandle: An event handle is not a live handle, the two
//    events belong to different contexts, an event was created with
//    hipEventDisableTiming, or an event carries no submitted record.
//  - hipErrorNotReady: One or both records have not been reached.
//  - hipErrorCapturedEvent: An event's last record went into a stream capture,
//    which names a dependency frontier and no queue point.
//  - hipErrorNotSupported: The device advertises no timestamp domain, so no
//    clock the two records share can measure the interval between them.
//
// Synchronization: Never waits for a record to complete; an event whose record
// is still outstanding is reported as hipErrorNotReady. Refusing a captured
// pair invalidates that capture. Releasing the captured graph drops its owned
// resources without synchronizing unrelated contexts.
//
// Timing behavior:
// - Stop event must be recorded after start event.
// - Events must not have hipEventDisableTiming flag.
// - The interval covers the device work between the two records, measured
//   from the device clock ticks they captured; it is not a measure of how
//   long the host took to issue them.
// - Records made on different streams of one device share a clock and can be
//   differenced.
// - Resolution is the device's timestamp period.
// - Time measurement includes all operations between events.
// - A failure of the timeline a record names, or of reading a tick back, is
//   reported with the code that failure maps to and not as a bad handle.
//
// Multi-GPU: Both events must be from the same device.
//
// Usage pattern:
// ```c
// hipEventRecord(start, stream);
// // ... operations to time ...
// hipEventRecord(stop, stream);
// hipEventSynchronize(stop);
// float milliseconds;
// hipEventElapsedTime(&milliseconds, start, stop);
// ```
//
// See also: hipEventCreate, hipEventRecord, hipEventSynchronize.
HIPAPI hipError_t hipEventElapsedTime(float* ms, hipEvent_t start,
                                      hipEvent_t stop) {
  HIP_API_BEGIN();
  if (!ms) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_event_t* start_event = NULL;
  hipError_t result = iree_hip_event_lookup_retain(start, &start_event);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(hipErrorInvalidHandle);
  }

  iree_hal_streaming_event_t* stop_event = NULL;
  result = iree_hip_event_lookup_retain(stop, &stop_event);
  if (result != hipSuccess) {
    iree_hal_streaming_event_release(start_event);
    HIP_RETURN_ERROR(hipErrorInvalidHandle);
  }

  if (start_event->context != stop_event->context) {
    iree_hal_streaming_event_release(stop_event);
    iree_hal_streaming_event_release(start_event);
    HIP_RETURN_ERROR(hipErrorInvalidHandle);
  }

  iree_hal_streaming_event_timing_t timing =
      IREE_HAL_STREAMING_EVENT_TIMING_UNTIMED;
  iree_status_t status = iree_hal_streaming_event_elapsed_time(
      ms, start_event, stop_event, &timing);
  if (!iree_status_is_ok(status)) {
    // The timeline a record names has failed; the event handles are fine.
    result = iree_status_to_hip_result(status);
    iree_hal_streaming_event_release(stop_event);
    iree_hal_streaming_event_release(start_event);
    HIP_RETURN_ERROR(result);
  }
  // Both events stay held across the outcomes below: refusing a captured pair
  // reaches back into each event for the capture it names.
  result = hipErrorInvalidHandle;
  switch (timing) {
    case IREE_HAL_STREAMING_EVENT_TIMING_MEASURED:
      result = hipSuccess;
      break;
    case IREE_HAL_STREAMING_EVENT_TIMING_INCOMPLETE:
      result = hipErrorNotReady;
      break;
    case IREE_HAL_STREAMING_EVENT_TIMING_UNTIMED:
      // An event with timing disabled or without a submitted record is a bad
      // handle here, not a bad value.
      result = hipErrorInvalidHandle;
      break;
    case IREE_HAL_STREAMING_EVENT_TIMING_CAPTURED:
      // Measuring a captured event is not something a capture can express, so
      // the capture it belongs to is invalidated and the pair refused, which
      // is how hipEventQuery and hipEventSynchronize answer a captured event
      // too. Either event may be the captured one and an event whose last
      // record was submitted names no capture, so both are offered and one
      // naming no capture invalidates nothing.
      iree_hip_invalidate_event_capture(start_event);
      iree_hip_invalidate_event_capture(stop_event);
      result = hipErrorCapturedEvent;
      break;
    case IREE_HAL_STREAMING_EVENT_TIMING_UNSUPPORTED:
      result = hipErrorNotSupported;
      break;
  }
  iree_hal_streaming_event_release(stop_event);
  iree_hal_streaming_event_release(start_event);
  HIP_RETURN_ERROR(result);
}

//===----------------------------------------------------------------------===//
// Module and kernel execution
//===----------------------------------------------------------------------===//

typedef struct iree_hip_live_module_entry_t {
  // Loaded module represented by the public handle.
  iree_hal_streaming_module_t* module;
  // Allocator used for this registry entry.
  iree_allocator_t host_allocator;
  // Next live public module handle.
  struct iree_hip_live_module_entry_t* next;
} iree_hip_live_module_entry_t;

// Module handles expose the streaming module address, so callers must validate
// the address against this registry before dereferencing it. Query operations
// retain the module while holding the registry lock. Unload removes the handle
// under the same lock before dropping the owning reference, ensuring that a
// concurrent query either acquires a live module or rejects the stale handle.
static iree_once_flag iree_hip_live_module_mutex_once = IREE_ONCE_FLAG_INIT;
static iree_slim_mutex_t iree_hip_live_module_mutex;
static iree_hip_live_module_entry_t* iree_hip_live_module_head;

static void iree_hip_live_module_mutex_initialize(void) {
  iree_slim_mutex_initialize(&iree_hip_live_module_mutex);
}

static void iree_hip_live_module_ensure_initialized(void) {
  iree_call_once(&iree_hip_live_module_mutex_once,
                 iree_hip_live_module_mutex_initialize);
}

static iree_status_t iree_hip_live_module_insert(
    iree_hal_streaming_module_t* module) {
  iree_hip_live_module_entry_t* entry = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(module->host_allocator,
                                             sizeof(*entry), (void**)&entry));
  entry->module = module;
  entry->host_allocator = module->host_allocator;

  iree_hip_live_module_ensure_initialized();
  iree_slim_mutex_lock(&iree_hip_live_module_mutex);
  entry->next = iree_hip_live_module_head;
  iree_hip_live_module_head = entry;
  iree_slim_mutex_unlock(&iree_hip_live_module_mutex);
  return iree_ok_status();
}

static hipError_t iree_hip_live_module_acquire(
    hipModule_t handle, iree_hal_streaming_module_t** out_module) {
  *out_module = NULL;
  if (!handle) {
    return hipErrorInvalidResourceHandle;
  }

  iree_hip_live_module_ensure_initialized();
  iree_slim_mutex_lock(&iree_hip_live_module_mutex);
  for (iree_hip_live_module_entry_t* entry = iree_hip_live_module_head; entry;
       entry = entry->next) {
    if ((hipModule_t)entry->module != handle) {
      continue;
    }
    iree_hal_streaming_module_retain(entry->module);
    *out_module = entry->module;
    break;
  }
  iree_slim_mutex_unlock(&iree_hip_live_module_mutex);
  return *out_module ? hipSuccess : hipErrorInvalidResourceHandle;
}

// Creates a function handle only while |module_handle| is still registered.
// This lock also orders handle creation before or after module retirement.
static hipError_t iree_hip_live_module_create_function_handle(
    hipModule_t module_handle, iree_hal_streaming_symbol_t* symbol,
    hipFunction_t* out_function) {
  *out_function = NULL;
  iree_hip_live_module_ensure_initialized();
  iree_slim_mutex_lock(&iree_hip_live_module_mutex);
  iree_hal_streaming_module_t* module = NULL;
  for (iree_hip_live_module_entry_t* entry = iree_hip_live_module_head; entry;
       entry = entry->next) {
    if ((hipModule_t)entry->module == module_handle) {
      module = entry->module;
      break;
    }
  }
  iree_status_t status = iree_ok_status();
  const bool owns_symbol = module && symbol->module == module;
  if (owns_symbol) {
    status = iree_hip_function_handle_get_or_create(module, symbol,
                                                    (void**)out_function);
  }
  iree_slim_mutex_unlock(&iree_hip_live_module_mutex);
  if (!owns_symbol) {
    return hipErrorInvalidResourceHandle;
  }
  return iree_status_to_hip_result(status);
}

hipError_t iree_hip_module_registry_take(
    hipModule_t handle, iree_hal_streaming_module_t** out_module) {
  *out_module = NULL;
  if (!handle) {
    return hipErrorInvalidResourceHandle;
  }

  iree_hip_live_module_ensure_initialized();
  iree_slim_mutex_lock(&iree_hip_live_module_mutex);
  iree_hip_live_module_entry_t** link = &iree_hip_live_module_head;
  while (*link && (hipModule_t)(*link)->module != handle) {
    link = &(*link)->next;
  }
  iree_hip_live_module_entry_t* entry = *link;
  if (entry) {
    *link = entry->next;
    *out_module = entry->module;
  }
  iree_slim_mutex_unlock(&iree_hip_live_module_mutex);

  if (!entry) {
    return hipErrorNotFound;
  }
  iree_allocator_free(entry->host_allocator, entry);
  return hipSuccess;
}

// Loads a compute module from a file.
//
// Parameters:
//  - module: [OUT] Pointer to receive the loaded module handle.
//  - fname: [IN] Path to the module file (.hsaco, .co, etc.).
//
// Returns:
//  - hipSuccess: Module loaded successfully.
//  - hipErrorInvalidValue: module or fname is NULL.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorFileNotFound: Module file does not exist.
//  - hipErrorInvalidImage: File is not a valid module format.
//  - hipErrorNoBinaryForGpu: Module has no binary for the current device.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//  - hipErrorOutOfMemory: Insufficient memory to load module.
//
// Synchronization: This operation is synchronous.
//
// Module behavior:
// - Loads compiled GPU code from file.
// - Module remains loaded until hipModuleUnload() is called.
// - Module can contain multiple kernels and global variables.
// - Module is associated with the current context.
//
// Supported formats:
// - AMDGPU ELF code objects.
// - Clang offload bundles, compressed code-object bundles, and HIP wrappers.
//
// Multi-GPU: Module is loaded for the current device's architecture.
//
// See also: hipModuleLoadData, hipModuleUnload, hipModuleGetFunction.
HIPAPI hipError_t hipModuleLoad(hipModule_t* module, const char* fname) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!module || !fname || !fname[0]) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *module = NULL;

  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  // Load module from file.
  iree_hal_streaming_module_t* stream_module = NULL;
  hrx_executable_load_flags_t load_flags =
      HRX_EXECUTABLE_LOAD_FLAG_ALLOW_OPTIMIZATION;
  iree_status_t status = iree_hal_streaming_module_create_from_file(
      context, load_flags, iree_make_cstring_view(fname),
      context->host_allocator, &stream_module);

  if (iree_status_is_ok(status)) {
    status = iree_hip_live_module_insert(stream_module);
  }
  if (iree_status_is_ok(status)) {
    *module = (hipModule_t)stream_module;
  } else {
    iree_hal_streaming_module_release(stream_module);
  }

  hipError_t result = iree_module_file_status_to_hip_result(status);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Loads a compute module from memory.
//
// Parameters:
//  - module: [OUT] Pointer to receive the loaded module handle.
//  - image: [IN] Pointer to module data in memory.
//
// Returns:
//  - hipSuccess: Module loaded successfully.
//  - hipErrorInvalidValue: module or image is NULL.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorInvalidImage: Data is not a valid module format.
//  - hipErrorNoBinaryForGpu: Module has no binary for the current device.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//  - hipErrorOutOfMemory: Insufficient memory to load module.
//
// Synchronization: This operation is synchronous.
//
// Module behavior:
// - Loads compiled GPU code from memory buffer.
// - Buffer must contain valid module data.
// - Module remains loaded until hipModuleUnload() is called.
// - Image data can be freed after loading.
//
// Multi-GPU: Module is loaded for the current device's architecture.
//
// See also: hipModuleLoad, hipModuleLoadDataEx, hipModuleUnload,
//           hipModuleGetFunction.
hipError_t iree_hip_module_load_data_span(iree_const_byte_span_t image,
                                          hipModule_t* out_module) {
  *out_module = NULL;

  iree_hal_streaming_context_t* context = NULL;
  hipError_t result = iree_hip_ensure_context(&context);
  if (result != hipSuccess) {
    return result;
  }

  iree_hal_streaming_module_t* stream_module = NULL;
  iree_status_t status = iree_hal_streaming_module_create_from_memory(
      context, HRX_EXECUTABLE_LOAD_FLAG_ALLOW_OPTIMIZATION, image,
      context->host_allocator, &stream_module);
  if (iree_status_is_ok(status)) {
    status = iree_hip_live_module_insert(stream_module);
  }
  if (iree_status_is_ok(status)) {
    *out_module = (hipModule_t)stream_module;
  } else {
    iree_hal_streaming_module_release(stream_module);
  }
  return iree_module_status_to_hip_result(status);
}

HIPAPI hipError_t hipModuleLoadData(hipModule_t* module, const void* image) {
  HIP_API_BEGIN();
  // Call the extended version with no options.
  HIP_RETURN_ERROR(hipModuleLoadDataEx(module, image, 0, NULL, NULL));
}

// Loads a HIP fat binary from memory. The common module loader identifies and
// unwraps HIP wrappers, compressed and uncompressed offload bundles, and raw
// AMDGPU ELF images, so this entry point shares the data-loading path.
HIPAPI hipError_t hipModuleLoadFatBinary(hipModule_t* module,
                                         const void* fatbin) {
  return hipModuleLoadData(module, fatbin);
}

// Loads a compute module from memory with extended options.
//
// Parameters:
//  - module: [OUT] Pointer to receive the loaded module handle.
//  - image: [IN] Pointer to module data in memory.
//  - numOptions: [IN] Number of JIT options provided.
//  - options: [IN] Array of option types (hipJitOption enum values).
//  - optionValues: [IN] Array of pointers to option values.
//
// Returns:
//  - hipSuccess: Module loaded successfully.
//  - hipErrorInvalidValue: module or image is NULL.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorInvalidImage: Data is not a valid module format.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//  - hipErrorOutOfMemory: Insufficient memory to load module.
//  - hipErrorInvalidValue: Unknown JIT option.
//
// Synchronization: This operation is synchronous.
//
// Module behavior:
// - Loads compiled GPU code from memory buffer.
// - Module remains loaded until hipModuleUnload() is called.
// - Module can contain multiple kernels and global variables.
// - Module is associated with the current context.
//
// JIT options:
// - hipJitOptionMaxRegisters: Max registers per thread.
// - hipJitOptionThreadsPerBlock: Min threads per block.
// - hipJitOptionWallTime: Compilation time limit (ms).
// - hipJitOptionInfoLogBuffer: Buffer for info messages.
// - hipJitOptionErrorLogBuffer: Buffer for error messages.
// - hipJitOptionOptimizationLevel: Optimization level (0-4).
// - hipJitOptionTargetFromContext: Use context's target.
// - hipJitOptionTarget: Specify compute capability.
// - hipJitOptionFallbackStrategy: Fallback behavior.
//
// Option behavior:
// - Recognized options are accepted as hints.
// - Log buffers are filled with null-terminated strings.
// - Option values are type-specific (int*, char**, etc.).
//
// Multi-GPU: Module is loaded for the current device's architecture.
//
// Image lifetime: The image buffer must remain valid until this call returns
// and may be released immediately afterward.
//
// See also: hipModuleLoad, hipModuleLoadData, hipModuleUnload,
//           hipModuleGetFunction.
HIPAPI hipError_t hipModuleLoadDataEx(hipModule_t* module, const void* image,
                                      unsigned int numOptions,
                                      hipJitOption* options,
                                      void** optionValues) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  HIP_DEBUG_LOG(
      "[HIP_API] hipModuleLoadDataEx(module=%p, image=%p, numOptions=%u) "
      "ENTRY\n",
      (void*)module, image, numOptions);
  if (!module || !image) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *module = NULL;

  // Process JIT options if provided.
  // Note: Most JIT options are informational or optimization hints that may
  // not apply to our HAL backend. We parse them for compatibility but may not
  // use all of them.
  if (numOptions > 0 && (!options || !optionValues)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  for (unsigned int i = 0; i < numOptions; ++i) {
    switch (options[i]) {
      case hipJitOptionMaxRegisters:
        // Maximum number of registers per thread.
        // This could influence kernel compilation but may be backend-specific.
        break;
      case hipJitOptionThreadsPerBlock:
        // Minimum number of threads per block.
        break;
      case hipJitOptionWallTime:
        // Wall time for compilation in milliseconds.
        break;
      case hipJitOptionInfoLogBuffer:
        // Buffer for informational log.
        break;
      case hipJitOptionInfoLogBufferSizeBytes:
        // Size of info log buffer.
        break;
      case hipJitOptionErrorLogBuffer:
        // Buffer for error log.
        break;
      case hipJitOptionErrorLogBufferSizeBytes:
        // Size of error log buffer.
        break;
      case hipJitOptionOptimizationLevel:
        // Optimization level (0-4).
        break;
      case hipJitOptionTargetFromContext:
        // Use target from current context.
        break;
      case hipJitOptionTarget:
        // Explicit compute capability target.
        break;
      case hipJitOptionFallbackStrategy:
        // Fallback strategy for compilation.
        break;
      case hipJitOptionGenerateDebugInfo:
        // Generate debug information.
        break;
      case hipJitOptionLogVerbose:
        // Enable verbose logging.
        break;
      case hipJitOptionGenerateLineInfo:
        // Generate line number information.
        break;
      case hipJitOptionCacheMode:
        // Cache mode for compiled kernels.
        break;
      case hipJitOptionSm3xOpt:
        // SM 3.x specific optimizations.
        break;
      case hipJitOptionFastCompile:
        // Fast compilation mode.
        break;
      default:
        IREE_TRACE_ZONE_END(z0);
        HIP_RETURN_ERROR(hipErrorInvalidValue);
    }
  }

  hipError_t result = iree_hip_module_load_data_span(
      iree_make_const_byte_span(image, 0), module);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Unloads a compute module.
//
// Parameters:
//  - module: [IN] Module handle to unload.
//
// Returns:
//  - hipSuccess: Module unloaded successfully.
//  - hipErrorInvalidResourceHandle: Invalid module handle.
//  - hipErrorContextIsDestroyed: Associated context already destroyed.
//
// Synchronization: This operation is synchronous. Waits for all operations
// using the module to complete.
//
// Module behavior:
// - Releases all resources associated with the module.
// - All kernel functions from the module become invalid.
// - All global variables from the module become inaccessible.
// - Module handle becomes invalid after unloading.
//
// Multi-GPU: Only affects the module in the current context.
//
// Warning: Ensure all kernels from this module have completed execution
// before unloading.
//
// See also: hipModuleLoad, hipModuleLoadData.
HIPAPI hipError_t hipModuleUnload(hipModule_t module) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_streaming_module_t* streaming_module = NULL;
  hipError_t remove_result =
      iree_hip_module_registry_take(module, &streaming_module);
  if (remove_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(remove_result);
  }

  iree_hip_function_handle_retire_module(streaming_module);
  iree_status_t status =
      iree_hal_streaming_context_synchronize(streaming_module->context);
  iree_hal_streaming_module_release(streaming_module);
  if (!iree_status_is_ok(status)) {
    hipError_t result = iree_status_to_hip_result(status);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets a kernel function handle from a module.
//
// Parameters:
//  - function: [OUT] Pointer to receive the function handle.
//  - module: [IN] Module containing the function.
//  - kname: [IN] Name of the kernel function to retrieve.
//
// Returns:
//  - hipSuccess: Function retrieved successfully.
//  - hipErrorInvalidValue: function or kname is NULL.
//  - hipErrorInvalidHandle: Invalid module handle.
//  - hipErrorNotFound: Function with given name not found in module.
//
// Synchronization: This operation is synchronous.
//
// Function behavior:
// - Retrieves a handle to a __global__ kernel function.
// - Function name must match exactly (including C++ mangling).
// - Function handle can be used with hipModuleLaunchKernel().
// - Function remains valid until module is unloaded.
//
// Name lookup:
// - For C kernels: Use the exact function name.
// - For C++ kernels: Use the mangled name.
// - For templated kernels: Use the instantiated mangled name.
//
// Multi-GPU: Function is specific to the module's device.
//
// Usage pattern:
// ```c
// hipFunction_t kernel;
// hipModuleGetFunction(&kernel, module, "vector_add");
// hipModuleLaunchKernel(kernel, ...);
// ```
//
// See also: hipModuleLoad, hipModuleLaunchKernel, hipModuleGetGlobal.
HIPAPI hipError_t hipModuleGetFunction(hipFunction_t* function,
                                       hipModule_t module, const char* kname) {
  HIP_API_BEGIN();
  HIP_DEBUG_LOG("[HIP_API] hipModuleGetFunction(module=%p, kname='%s')\n",
                (void*)module, kname ? kname : "(null)");
  if (!function || !kname) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *function = NULL;

  // Ensure HIP is initialized.
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_module_t* stream_module = NULL;
  hipError_t acquire_result =
      iree_hip_live_module_acquire(module, &stream_module);
  if (acquire_result != hipSuccess) {
    HIP_RETURN_ERROR(module ? hipErrorInvalidHandle : acquire_result);
  }

  iree_hal_streaming_symbol_t* stream_symbol = NULL;
  iree_status_t status =
      iree_hal_streaming_module_function(stream_module, kname, &stream_symbol);
  if (iree_status_is_ok(status)) {
    hipError_t handle_result = iree_hip_live_module_create_function_handle(
        module, stream_symbol, function);
    if (handle_result != hipSuccess) {
      iree_hal_streaming_module_release(stream_module);
      HIP_RETURN_ERROR(handle_result);
    }
    HIP_DEBUG_LOG(
        "[HIP_API] hipModuleGetFunction: found symbol %p -> handle %p\n",
        (void*)stream_symbol, (void*)*function);
  } else {
    if (getenv("HRX_DEBUG_MODULE_LOOKUP")) {
      fprintf(stderr,
              "[HRX] hipModuleGetFunction failed for '%s'; module has %" PRIhsz
              " symbols\n",
              kname, stream_module->symbol_count);
      for (iree_host_size_t i = 0; i < stream_module->symbol_count; ++i) {
        const iree_hal_streaming_symbol_t* symbol = &stream_module->symbols[i];
        fprintf(stderr, "[HRX]   symbol[%" PRIhsz "] type=%d name='%.*s'\n", i,
                (int)symbol->type, (int)symbol->name.size,
                symbol->name.data ? symbol->name.data : "");
      }
    }
    // NOT_FOUND is common and expected: rocBLAS scans multiple modules and
    // relies on this call to probe for kernels. Leave normal error signalling
    // via the return value and avoid spamming stderr.
    HIP_DEBUG_LOG("[HIP_API] hipModuleGetFunction: FAILED to find '%s'\n",
                  kname);
  }

  hipError_t result = iree_status_to_hip_result(status);
  iree_hal_streaming_module_release(stream_module);
  HIP_RETURN_ERROR(result);
}

// Gets a global variable pointer from a module.
//
// Parameters:
//  - dptr: [OUT] Pointer to receive the device pointer to the global.
//  - bytes: [OUT] Pointer to receive the size of the global (can be NULL).
//  - hmod: [IN] Module containing the global variable.
//  - name: [IN] Name of the global variable.
//
// Returns:
//  - hipSuccess: Global variable found and pointer retrieved.
//  - hipErrorInvalidValue: dptr and bytes are both NULL, or name is empty.
//  - hipErrorInvalidResourceHandle: hmod is NULL.
//  - hipErrorNotFound: Global variable with given name not found.
//
// Synchronization: This operation is synchronous.
//
// Global variable behavior:
// - Retrieves device pointer to a __device__ or __constant__ variable.
// - Variable name must match exactly (including C++ mangling).
// - Pointer remains valid until module is unloaded.
// - Can read/write the variable using hipMemcpy functions.
//
// Name lookup:
// - For C globals: Use the exact variable name.
// - For C++ globals: Use the mangled name.
// - Namespace and class scope affect mangling.
//
// Multi-GPU: Pointer is valid only on the module's device.
//
// Usage pattern:
// ```c
// hipDeviceptr_t d_global;
// size_t global_size;
// hipModuleGetGlobal(&d_global, &global_size, module, "globalVar");
// hipMemcpyHtoD(d_global, &host_value, sizeof(int));
// ```
//
// See also: hipModuleLoad, hipModuleGetFunction, hipGetSymbolAddress.
HIPAPI hipError_t hipModuleGetGlobal(hipDeviceptr_t* dptr, size_t* bytes,
                                     hipModule_t hmod, const char* name) {
  HIP_API_BEGIN();
  if (!hmod) {
    HIP_RETURN_ERROR(hipErrorInvalidResourceHandle);
  }
  if ((!dptr && !bytes) || !name || !name[0]) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure HIP is initialized.
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_module_t* module = NULL;
  hipError_t acquire_result = iree_hip_live_module_acquire(hmod, &module);
  if (acquire_result != hipSuccess) {
    HIP_RETURN_ERROR(acquire_result);
  }
  iree_hal_streaming_deviceptr_t device_ptr = 0;
  iree_device_size_t size = 0;
  iree_status_t status =
      iree_hal_streaming_module_global(module, name, &device_ptr, &size);
  if (iree_status_is_ok(status) &&
      (device_ptr > UINTPTR_MAX || size > SIZE_MAX)) {
    status = iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "module global address or size exceeds the host ABI width");
  }
  if (iree_status_is_ok(status)) {
    if (dptr) {
      *dptr = (hipDeviceptr_t)device_ptr;
    }
    if (bytes) {
      *bytes = (size_t)size;
    }
  }

  hipError_t result = iree_status_to_hip_result(status);
  iree_hal_streaming_module_release(module);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipModuleGetFunctionCount(unsigned int* count,
                                            hipModule_t module) {
  HIP_API_BEGIN();
  if (!count) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_module_t* stream_module = NULL;
  hipError_t acquire_result =
      iree_hip_live_module_acquire(module, &stream_module);
  if (acquire_result != hipSuccess) {
    HIP_RETURN_ERROR(acquire_result);
  }

  iree_host_size_t function_count = 0;
  for (iree_host_size_t i = 0; i < stream_module->symbol_count; ++i) {
    if (stream_module->symbols[i].type ==
        IREE_HAL_STREAMING_SYMBOL_TYPE_FUNCTION) {
      ++function_count;
    }
  }
  if (function_count > UINT_MAX) {
    iree_hal_streaming_module_release(stream_module);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *count = (unsigned int)function_count;
  iree_hal_streaming_module_release(stream_module);
  return hipSuccess;
}

HIPAPI hipError_t hipGetFuncBySymbol(hipFunction_t* functionPtr,
                                     const void* symbolPtr) {
  HIP_API_BEGIN();
  if (!functionPtr || !symbolPtr) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *functionPtr = NULL;

  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_symbol_t* symbol = NULL;
  iree_hal_streaming_module_t* module = NULL;
  iree_status_t status = iree_hal_streaming_context_symbol_map_lookup(
      &context->symbol_map, (void*)symbolPtr, &symbol, &module);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    HIP_RETURN_ERROR(hipErrorInvalidDeviceFunction);
  }
  if (symbol->type != IREE_HAL_STREAMING_SYMBOL_TYPE_FUNCTION) {
    iree_hal_streaming_module_release(module);
    HIP_RETURN_ERROR(hipErrorInvalidDeviceFunction);
  }

  // Compiler-registered host function addresses already resolve through the
  // context symbol map, which retains their registration-owned module under
  // the map lock. Returning that address avoids creating a second lifetime
  // domain for the same compiler registration.
  *functionPtr = (hipFunction_t)symbolPtr;
  iree_hal_streaming_module_release(module);
  return hipSuccess;
}

//===----------------------------------------------------------------------===//
// Function management
//===----------------------------------------------------------------------====//

static hipError_t iree_hip_resolve_function_for_metadata(
    const void* function_address, hipError_t null_result,
    hipError_t invalid_result, iree_hal_streaming_symbol_t** out_symbol,
    iree_hal_streaming_module_t** out_module) {
  *out_symbol = NULL;
  *out_module = NULL;
  if (!function_address) {
    return null_result;
  }

  iree_hal_streaming_context_t* context = NULL;
  hipError_t result = iree_hip_ensure_context(&context);
  if (result != hipSuccess) {
    return result;
  }
  result = iree_hip_resolve_function_symbol(context, function_address,
                                            out_symbol, out_module);
  return result == hipSuccess ? hipSuccess : invalid_result;
}

// Queries a single attribute of a kernel function.
//
// Parameters:
//  - pi: [OUT] Pointer to receive the attribute value.
//  - attrib: [IN] Attribute to query (hipFuncAttribute_t enum).
//  - function_address: [IN] Registered host function or tagged module handle.
//
// Returns:
//  - hipSuccess: Attribute queried successfully.
//  - hipErrorInvalidValue: pi is NULL or hfunc is NULL.
//  - hipErrorInvalidHandle: Invalid function handle.
//  - hipErrorInvalidDeviceFunction: Not a valid kernel function.
//  - hipErrorNotSupported: Required function resource facts are unavailable.
//
// Synchronization: This operation is synchronous and immediate.
//
// Available attributes:
// - hipFuncAttributeMaxThreadsPerBlock: Max threads per block.
// - hipFuncAttributeSharedSizeBytes: Static shared memory usage.
// - hipFuncAttributeConstSizeBytes: -1, matching AMD HIP's unavailable usage.
// - hipFuncAttributeLocalSizeBytes: Local memory per thread.
// - hipFuncAttributeNumRegs: Register usage per thread.
// - hipFuncAttributePtxVersion: PTX version (CUDA compatibility).
// - hipFuncAttributeBinaryVersion: Binary version.
// - hipFuncAttributeCacheModeCA: Cache configuration.
// - hipFuncAttributeMaxDynamicSharedSizeBytes: Max dynamic shared.
// - hipFuncAttributePreferredSharedMemoryCarveout: Shared mem percent.
//
// Attribute values:
// - Values are kernel-specific and architecture-dependent.
// - Can be used for occupancy calculations.
// - Some attributes may return 0 if not applicable.
//
// Multi-GPU: Attributes are specific to the device that compiled
// the kernel.
//
// See also: hipFuncGetAttributes, hipFuncSetAttribute,
//           hipFuncSetCacheConfig.
HIPAPI hipError_t hipFuncGetAttribute(int* pi, hipFuncAttribute_t attrib,
                                      hipFunction_t hfunc) {
  HIP_API_BEGIN();
  HIP_DEBUG_LOG("[HIP_API] hipFuncGetAttribute(attrib=%d, hfunc=%p)\n",
                (int)attrib, (void*)hfunc);
  if (!pi) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_symbol_t* symbol = NULL;
  iree_hal_streaming_module_t* module = NULL;
  hipError_t result = iree_hip_resolve_function_for_metadata(
      hfunc, hipErrorInvalidResourceHandle, hipErrorInvalidResourceHandle,
      &symbol, &module);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  result = iree_hip_function_get_attribute(symbol, attrib, pi);
  iree_hal_streaming_module_release(module);
  HIP_RETURN_ERROR(result);
}

// Queries all attributes of a kernel function.
//
// Parameters:
//  - attr: [OUT] Pointer to structure to receive all attributes.
//  - hfunc: [IN] Function handle to query.
//
// Returns:
//  - hipSuccess: Attributes queried successfully.
//  - hipErrorInvalidValue: attr is NULL.
//  - hipErrorInvalidDeviceFunction: Not a valid kernel function.
//  - hipErrorNotSupported: Required function resource facts are unavailable.
//
// Synchronization: This operation is synchronous and immediate.
//
// Attribute structure fields:
// - sharedSizeBytes: Static shared memory in bytes.
// - constSizeBytes: SIZE_MAX, matching AMD HIP's unavailable constant usage.
// - localSizeBytes: Local memory per thread in bytes.
// - maxThreadsPerBlock: Maximum threads per block.
// - numRegs: Registers per thread.
// - ptxVersion: PTX version (CUDA compatibility).
// - binaryVersion: Binary version.
// - cacheModeCA: Cache configuration.
// - maxDynamicSharedSizeBytes: Max dynamic shared memory.
// - preferredShmemCarveout: Preferred shared memory percentage.
//
// Usage:
// - More efficient than multiple hipFuncGetAttribute calls.
// - Use for occupancy calculations and launch configuration.
// - Values are kernel and architecture specific.
//
// Multi-GPU: Attributes are specific to the device that compiled
// the kernel.
//
// See also: hipFuncGetAttribute, hipFuncSetAttribute,
//           hipOccupancyMaxActiveBlocksPerMultiprocessor.
HIPAPI hipError_t hipFuncGetAttributes(hipFuncAttributes* attr,
                                       const void* function_address) {
  HIP_API_BEGIN();
  if (!attr) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!function_address) {
    HIP_RETURN_ERROR(hipErrorInvalidDeviceFunction);
  }
  iree_hal_streaming_symbol_t* symbol = NULL;
  iree_hal_streaming_module_t* module = NULL;
  hipError_t result = iree_hip_resolve_function_for_metadata(
      function_address, hipErrorInvalidDeviceFunction,
      hipErrorInvalidDeviceFunction, &symbol, &module);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  result = iree_hip_function_get_attributes(symbol, attr);
  iree_hal_streaming_module_release(module);
  HIP_RETURN_ERROR(result);
}

// Sets a specific attribute of a kernel function.
//
// Parameters:
//  - hfunc: [IN] Function handle to modify.
//  - attrib: [IN] Attribute to set (hipFuncAttribute_t enum).
//  - value: [IN] New value for the attribute.
//
// Returns:
//  - hipSuccess: Attribute set successfully.
//  - hipErrorInvalidValue: Invalid attribute or value.
//  - hipErrorInvalidHandle: Invalid function handle.
//  - hipErrorInvalidDeviceFunction: Not a valid kernel function.
//  - hipErrorNotSupported: Attribute cannot be modified.
//
// Synchronization: This operation is synchronous.
//
// Settable attributes:
// - hipFuncAttributeMaxDynamicSharedSizeBytes: Set max dynamic shared
//   memory for kernels that use more than 48KB.
// - hipFuncAttributePreferredSharedMemoryCarveout: Set L1/shared split
//   (percentage 0-100).
//
// Attribute effects:
// - Changes apply to all subsequent launches of this function.
// - Does not affect currently executing kernels.
// - Settings persist until module is unloaded.
// - May affect occupancy and performance.
//
// Restrictions:
// - Most attributes are read-only and cannot be set.
// - Value must be within hardware-supported range.
// - Some attributes require specific GPU architectures.
//
// Multi-GPU: Settings apply only to the function on the current device.
//
// Warning: Changing attributes may reduce occupancy or cause launch
// failures if values exceed hardware limits.
//
// See also: hipFuncGetAttribute, hipFuncSetCacheConfig,
//           hipFuncSetSharedMemConfig.
HIPAPI hipError_t hipFuncSetAttribute(hipFunction_t hfunc,
                                      hipFuncAttribute_t attrib, int value) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_streaming_symbol_t* symbol = NULL;
  iree_hal_streaming_module_t* module = NULL;
  hipError_t result = iree_hip_resolve_function_for_metadata(
      hfunc, hipErrorInvalidDeviceFunction, hipErrorInvalidDeviceFunction,
      &symbol, &module);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  if (attrib < 0 || attrib >= hipFuncAttributeMax) {
    iree_hal_streaming_module_release(module);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_function_attributes_t* attributes =
      &symbol->function_attributes;
  switch (attrib) {
    case hipFuncAttributeMaxDynamicSharedSizeBytes:
      if (value < 0 ||
          !iree_hal_streaming_function_attributes_try_set_dynamic_shared_memory_size(
              attributes, (uint32_t)value)) {
        result = hipErrorInvalidValue;
      }
      break;
    case hipFuncAttributePreferredSharedMemoryCarveout:
      if (value < -1 || value > 100) {
        result = hipErrorInvalidValue;
      } else {
        iree_atomic_store(&symbol->preferred_shared_memory_carveout, value,
                          iree_memory_order_relaxed);
      }
      break;
    default:
      result = hipErrorInvalidValue;
      break;
  }

  iree_hal_streaming_module_release(module);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Sets the preferred cache configuration for a kernel function.
//
// Parameters:
//  - hfunc: [IN] Function handle to configure.
//  - config: [IN] Cache configuration preference.
//
// Returns:
//  - hipSuccess: Cache configuration set successfully.
//  - hipErrorInvalidValue: Invalid function handle or config.
//  - hipErrorInvalidHandle: Not a valid kernel function.
//  - hipErrorNotSupported: Configuration not supported on device.
//
// Synchronization: This operation is synchronous.
//
// Cache configurations:
// - hipFuncCachePreferNone: No preference (default).
// - hipFuncCachePreferShared: Prefer larger shared memory.
// - hipFuncCachePreferL1: Prefer larger L1 cache.
// - hipFuncCachePreferEqual: Equal L1 and shared memory.
//
// Cache behavior:
// - Controls L1 cache vs shared memory allocation.
// - Total L1 + shared memory is fixed per SM.
// - Configuration is a hint; hardware may override.
// - Affects all subsequent launches of this function.
//
// Performance considerations:
// - PreferShared: Good for kernels with heavy shared memory use.
// - PreferL1: Good for kernels with scattered memory access.
// - PreferEqual: Balanced for mixed workloads.
//
// Multi-GPU: Configuration applies per device and context.
//
// Warning: Configuration may not be honored if it violates hardware
// constraints or kernel requirements.
//
// See also: hipFuncSetAttribute, hipFuncSetSharedMemConfig,
//           hipDeviceSetCacheConfig.
HIPAPI hipError_t hipFuncSetCacheConfig(hipFunction_t hfunc,
                                        hipFuncCache_t config) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_streaming_symbol_t* symbol = NULL;
  iree_hal_streaming_module_t* module = NULL;
  hipError_t result = iree_hip_resolve_function_for_metadata(
      hfunc, hipErrorInvalidDeviceFunction, hipErrorInvalidDeviceFunction,
      &symbol, &module);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  int preferred_shared_memory_carveout = -1;
  switch (config) {
    case hipFuncCachePreferNone:
      preferred_shared_memory_carveout = 0;
      break;
    case hipFuncCachePreferShared:
      preferred_shared_memory_carveout = 100;
      break;
    case hipFuncCachePreferL1:
      // The smallest nonzero carveout requests the largest available cache.
      preferred_shared_memory_carveout = 1;
      break;
    case hipFuncCachePreferEqual:
      preferred_shared_memory_carveout = 50;
      break;
    default:
      result = hipErrorInvalidValue;
      break;
  }
  if (result == hipSuccess) {
    iree_atomic_store(&symbol->preferred_shared_memory_carveout,
                      preferred_shared_memory_carveout,
                      iree_memory_order_relaxed);
  }

  iree_hal_streaming_module_release(module);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Sets the shared memory bank configuration for a kernel function.
//
// Parameters:
//  - hfunc: [IN] Function handle to configure.
//  - config: [IN] Shared memory bank size configuration.
//
// Returns:
//  - hipSuccess: Configuration set successfully.
//  - hipErrorInvalidValue: Invalid function handle or config.
//  - hipErrorInvalidHandle: Not a valid kernel function.
//  - hipErrorNotSupported: Configuration not supported on device.
//
// Synchronization: This operation is synchronous.
//
// Bank configurations:
// - hipSharedMemBankSizeDefault: Default bank size.
// - hipSharedMemBankSizeFourByte: 4-byte banks (32 banks).
// - hipSharedMemBankSizeEightByte: 8-byte banks (16 banks).
//
// Bank conflict behavior:
// - 4-byte banks: Better for 32-bit data access patterns.
// - 8-byte banks: Better for 64-bit data access patterns.
// - Bank conflicts occur when multiple threads access same bank.
// - Conflicts serialize memory access, reducing performance.
//
// Performance optimization:
// - Choose based on dominant data type in shared memory.
// - 4-byte for float/int, 8-byte for double/long.
// - Proper padding can avoid bank conflicts.
// - Use stride access patterns to minimize conflicts.
//
// Hardware notes:
// - Not all devices support all configurations.
// - Newer GPUs may have different bank architectures.
// - Configuration is a performance hint.
//
// Multi-GPU: Configuration applies per device and context.
//
// See also: hipFuncSetCacheConfig, hipFuncSetAttribute,
//           hipDeviceSetSharedMemConfig.
HIPAPI hipError_t hipFuncSetSharedMemConfig(hipFunction_t hfunc,
                                            hipSharedMemConfig config) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!hfunc) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Validate shared memory configuration.
  hipError_t result = hipSuccess;
  switch (config) {
    case hipSharedMemBankSizeDefault:
    case hipSharedMemBankSizeFourByte:
    case hipSharedMemBankSizeEightByte:
      // These are all valid configurations.
      // We don't actually configure shared memory banks in the stream HAL yet,
      // but we accept the values.
      break;
    default:
      result = hipErrorInvalidValue;
      break;
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

//===----------------------------------------------------------------------===//
// Kernel name functions
//===----------------------------------------------------------------------===//

// Returns the name of a kernel function.
// Returns a placeholder since we don't track kernel names.
HIPAPI const char* hipKernelNameRef(const hipFunction_t f) {
  if (!f) {
    return NULL;
  }
  return "<unknown kernel>";
}

// Returns the name of a kernel function by host pointer.
// Returns a placeholder since we don't track kernel names.
HIPAPI const char* hipKernelNameRefByPtr(const void* hostFunction,
                                         hipStream_t stream) {
  if (!hostFunction) {
    return NULL;
  }
  (void)stream;
  return "<unknown kernel>";
}

//===----------------------------------------------------------------------===//
// Execution control
//===----------------------------------------------------------------------===//

// Resolves either a compiler-registered host function address or a tagged
// module function handle to its binding-owned symbol. On success,
// |out_module| retains the symbol and must be released by the caller. Both
// outputs are set to NULL on failure.
static hipError_t iree_hip_resolve_function_symbol(
    iree_hal_streaming_context_t* context, const void* function_address,
    iree_hal_streaming_symbol_t** out_symbol,
    iree_hal_streaming_module_t** out_module) {
  *out_symbol = NULL;
  *out_module = NULL;
  if (!context || !function_address) {
    return hipErrorInvalidValue;
  }

  iree_hal_streaming_symbol_t* symbol = NULL;
  iree_hal_streaming_module_t* module = NULL;
  if (!iree_hip_function_handle_lookup(function_address, &symbol, &module)) {
    iree_status_t lookup_status = iree_hal_streaming_context_symbol_map_lookup(
        &context->symbol_map, (void*)function_address, &symbol, &module);
    if (!iree_status_is_ok(lookup_status)) {
      return iree_status_to_fixed_hip_result(lookup_status,
                                             hipErrorInvalidDeviceFunction);
    }
    if (symbol == (iree_hal_streaming_symbol_t*)function_address) {
      iree_hal_streaming_module_release(module);
      return hipErrorInvalidDeviceFunction;
    }
  }

  if (!symbol || symbol->type != IREE_HAL_STREAMING_SYMBOL_TYPE_FUNCTION) {
    iree_hal_streaming_module_release(module);
    return hipErrorInvalidDeviceFunction;
  }
  if (!module->context || module->context != context) {
    iree_hal_streaming_module_release(module);
    return hipErrorInvalidDevice;
  }
  *out_symbol = symbol;
  *out_module = module;
  return hipSuccess;
}

typedef struct iree_hip_launch_events_t {
  // Optional start event retained through launch recording.
  iree_hal_streaming_event_t* start;
  // Optional stop event retained through launch recording.
  iree_hal_streaming_event_t* stop;
} iree_hip_launch_events_t;

static void iree_hip_launch_events_release(iree_hip_launch_events_t* events) {
  iree_hal_streaming_event_release(events->stop);
  iree_hal_streaming_event_release(events->start);
  memset(events, 0, sizeof(*events));
}

static hipError_t iree_hip_launch_events_acquire(
    hipEvent_t start_event, hipEvent_t stop_event,
    iree_hal_streaming_context_t* context,
    iree_hip_launch_events_t* out_events) {
  memset(out_events, 0, sizeof(*out_events));
  hipError_t result = hipSuccess;
  if (start_event) {
    result = iree_hip_event_lookup_retain(start_event, &out_events->start);
  }
  if (result == hipSuccess && stop_event) {
    result = iree_hip_event_lookup_retain(stop_event, &out_events->stop);
  }
  if (result == hipSuccess &&
      ((out_events->start && out_events->start->context != context) ||
       (out_events->stop && out_events->stop->context != context))) {
    result = hipErrorInvalidHandle;
  }
  if (result != hipSuccess) {
    iree_hip_launch_events_release(out_events);
  }
  return result;
}

static hipError_t iree_hip_launch_event_record(
    iree_hal_streaming_event_t* event, iree_hal_streaming_stream_t* stream) {
  if (!event) {
    return hipSuccess;
  }
  return iree_status_to_hip_result(iree_hal_streaming_event_record(
      event, stream, /*capture_external_record=*/false));
}

static hipError_t iree_hip_validate_launch_arguments_before_events(
    const iree_hal_streaming_symbol_t* symbol,
    const iree_hal_streaming_dispatch_params_t* params,
    const iree_hip_launch_events_t* events) {
  if (!events->start && !events->stop) {
    return hipSuccess;
  }
  iree_status_t status = iree_ok_status();
  if (iree_any_bit_set(params->flags,
                       IREE_HAL_STREAMING_DISPATCH_FLAG_PRE_PACKED)) {
    status =
        iree_hal_streaming_validate_prepacked_kernel_arguments(symbol, params);
  } else if (iree_any_bit_set(params->flags,
                              IREE_HAL_STREAMING_DISPATCH_FLAG_ARGS_ARRAY)) {
    status = iree_hal_streaming_validate_raw_argument_list(
        symbol, (void**)params->buffer);
  }
  return iree_status_to_hip_result(status);
}

// Validate before publishing any launch event. Without events the stream
// checks the arguments as it packs or captures them.
static hipError_t iree_hip_launch_prepared_kernel(
    const iree_hip_resolved_stream_t* resolved_stream,
    iree_hal_streaming_symbol_t* symbol,
    const iree_hal_streaming_dispatch_params_t* params,
    const iree_hip_launch_events_t* events) {
  iree_hal_streaming_stream_t* stream = resolved_stream->stream;
  hipError_t result =
      iree_hip_validate_launch_arguments_before_events(symbol, params, events);
  if (result == hipSuccess) {
    result = iree_hip_order_legacy_stream_dependencies(resolved_stream->context,
                                                       stream);
  }
  if (result == hipSuccess) {
    result = iree_hip_launch_event_record(events->start, stream);
  }
  if (result == hipSuccess) {
    result = iree_status_to_hip_result(
        iree_hal_streaming_launch_kernel(symbol, params, stream));
  }
  if (result == hipSuccess) {
    result = iree_hip_launch_event_record(events->stop, stream);
  }
  return result;
}

// Launches a kernel with specified configuration.
//
// Parameters:
//  - function_address: [IN] Host function pointer (registered kernel stub).
//  - numBlocks: [IN] Grid dimensions in blocks.
//  - dimBlocks: [IN] Block dimensions in threads.
//  - args: [IN] Array of kernel arguments.
//  - sharedMemBytes: [IN] Dynamic shared memory size.
//  - stream: [IN] Stream for kernel execution.
//
// Returns:
//  - hipSuccess: Kernel launched successfully.
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorInvalidDeviceFunction: Unregistered kernel function.
//  - hipErrorLaunchFailure: Kernel launch failed.
//
// Behavior:
// - This function is typically called from compiler-generated kernel stubs
//   after they pop the configuration from __hipPopCallConfiguration.
// - It does NOT read the thread-local configuration directly.
// - The function_address should be registered via __hipRegisterFunction.
//
// Stream behavior:
// - Kernel execution is enqueued in the specified stream.
// - If stream is NULL, uses the default stream.
// - Kernel executes after all previously enqueued operations in the stream.
// - Graph capture: Supported. Creates kernel node when capturing.
//
// Thread safety: Thread-safe.
#ifndef IREE_HIP_SYNC_AFTER_EVERY_LAUNCH
#define IREE_HIP_SYNC_AFTER_EVERY_LAUNCH 0
#endif
static hipError_t iree_hip_launch_kernel_on_stream(
    const void* function_address, dim3 numBlocks, dim3 dimBlocks, void** args,
    size_t sharedMemBytes, const iree_hip_resolved_stream_t* resolved_stream,
    const iree_hip_launch_events_t* events) {
  iree_hal_streaming_context_t* context = resolved_stream->context;
  iree_hal_streaming_symbol_t* symbol = NULL;
  iree_hal_streaming_module_t* module = NULL;
  hipError_t result = iree_hip_resolve_function_symbol(
      context, function_address, &symbol, &module);
  if (result == hipSuccess) {
    result = iree_hip_validate_launch_configuration(
        context->device_entry, symbol, numBlocks.x, numBlocks.y, numBlocks.z,
        dimBlocks.x, dimBlocks.y, dimBlocks.z, sharedMemBytes);
  }
  if (result == hipSuccess && !args &&
      symbol->export_info->parameter_count != 0) {
    result = hipErrorInvalidValue;
  }

  if (result == hipSuccess) {
    const iree_hal_streaming_dispatch_params_t params = {
        .binding_function = (void*)function_address,
        .grid_dim = {numBlocks.x, numBlocks.y, numBlocks.z},
        .block_dim = {dimBlocks.x, dimBlocks.y, dimBlocks.z},
        .shared_memory_bytes = (uint32_t)sharedMemBytes,
        .buffer = args,  // args is already the kernelParams array
        .flags = IREE_HAL_STREAMING_DISPATCH_FLAG_ARGS_ARRAY,
    };
    result = iree_hip_launch_prepared_kernel(resolved_stream, symbol, &params,
                                             events);
  }

  iree_hal_streaming_module_release(module);
  return result;
}

// Resolves a launch stream while preserving each launch API's classification
// for a stale explicit handle. A live explicit stream whose execution context
// has been released is distinct: the kernel-launch boundaries below report it
// detached. Implicit, legacy, and per-thread stream resolution failures retain
// the resolver's original result.
static hipError_t iree_hip_resolve_launch_stream(
    hipStream_t stream, hipError_t stale_stream_error,
    iree_hip_resolved_stream_t* out_resolved_stream) {
  const hipError_t result =
      iree_hip_resolve_registered_stream(stream, out_resolved_stream);
  if (result == hipErrorContextIsDestroyed && stream &&
      stream != hipStreamLegacy && stream != hipStreamPerThread) {
    return hipErrorStreamDetached;
  }
  return result == hipErrorInvalidResourceHandle ? stale_stream_error : result;
}

static hipError_t iree_hip_launch_kernel_on_resolved_stream(
    const void* function_address, dim3 numBlocks, dim3 dimBlocks, void** args,
    size_t sharedMemBytes, const iree_hip_resolved_stream_t* resolved_stream,
    hipEvent_t start_event, hipEvent_t stop_event) {
  hipError_t result = hipSuccess;
  iree_hip_launch_events_t events = {0};
  result = iree_hip_launch_events_acquire(start_event, stop_event,
                                          resolved_stream->context, &events);
  if (result == hipSuccess) {
    result = iree_hip_launch_kernel_on_stream(function_address, numBlocks,
                                              dimBlocks, args, sharedMemBytes,
                                              resolved_stream, &events);
  }

#if IREE_HIP_SYNC_AFTER_EVERY_LAUNCH
  if (result == hipSuccess) {
    iree_status_t sync_status =
        iree_hal_streaming_context_synchronize(resolved_stream->context);
    if (!iree_status_is_ok(sync_status)) {
      HIP_DEBUG_LOG(
          "[HIP_API] Warning: device sync after hipLaunchKernel failed\n");
      iree_status_ignore(sync_status);
    }
  }
#endif

  iree_hip_launch_events_release(&events);
  return result;
}

static hipError_t iree_hip_launch_kernel(const void* function_address,
                                         dim3 numBlocks, dim3 dimBlocks,
                                         void** args, size_t sharedMemBytes,
                                         hipStream_t stream,
                                         hipEvent_t start_event,
                                         hipEvent_t stop_event) {
  IREE_TRACE_ZONE_BEGIN(z0);
  HIP_DEBUG_LOG(
      "[HIP_API] hipLaunchKernel(func=%p, grid=(%u,%u,%u), block=(%u,%u,%u), "
      "shared=%zu, stream=%p)\n",
      function_address, numBlocks.x, numBlocks.y, numBlocks.z, dimBlocks.x,
      dimBlocks.y, dimBlocks.z, sharedMemBytes, (void*)stream);

  if (!function_address) {
    IREE_TRACE_ZONE_END(z0);
    return hipErrorInvalidDeviceFunction;
  }

  hipError_t result = hipSuccess;
  iree_hip_resolved_stream_t resolved_stream = {0};
  result = iree_hip_resolve_launch_stream(stream, hipErrorInvalidValue,
                                          &resolved_stream);
  if (result == hipSuccess) {
    result = iree_hip_launch_kernel_on_resolved_stream(
        function_address, numBlocks, dimBlocks, args, sharedMemBytes,
        &resolved_stream, start_event, stop_event);
  }
  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  return result;
}

HIPAPI hipError_t hipLaunchKernel(const void* function_address, dim3 numBlocks,
                                  dim3 dimBlocks, void** args,
                                  size_t sharedMemBytes, hipStream_t stream) {
  HIP_API_BEGIN();
  return iree_hip_launch_kernel(function_address, numBlocks, dimBlocks, args,
                                sharedMemBytes, stream, NULL, NULL);
}

// Enqueues one matching registered kernel launch on each participating device.
// This AMD extension is not a cooperative multi-grid launch: the launches are
// independent device operations whose host enqueue is serialized as one
// transaction across the explicit streams.
HIPAPI hipError_t hipExtLaunchMultiKernelMultiDevice(
    hipLaunchParams* launchParamsList, int numDevices, unsigned int flags) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  const unsigned int valid_flags = hipCooperativeLaunchMultiDeviceNoPreSync |
                                   hipCooperativeLaunchMultiDeviceNoPostSync;
  if (!launchParamsList || numDevices <= 0 || (flags & ~valid_flags) != 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_context_t* current_context = NULL;
  hipError_t result = iree_hip_ensure_context(&current_context);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  iree_host_size_t available_device_count = 0;
  iree_status_t status =
      iree_hal_streaming_device_count(&available_device_count);
  if (!iree_status_is_ok(status)) {
    result = iree_status_to_hip_result(status);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  const iree_host_size_t launch_count = (iree_host_size_t)numDevices;
  if (launch_count > available_device_count) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_host_size_t resolved_streams_size = 0;
  iree_host_size_t launches_offset = 0;
  iree_host_size_t launches_size = 0;
  iree_host_size_t modules_offset = 0;
  iree_host_size_t modules_size = 0;
  iree_host_size_t allocation_size = 0;
  if (!iree_host_size_checked_mul(launch_count,
                                  sizeof(iree_hip_resolved_stream_t),
                                  &resolved_streams_size) ||
      !iree_host_size_checked_align(
          resolved_streams_size,
          iree_alignof(iree_hal_streaming_kernel_launch_t), &launches_offset) ||
      !iree_host_size_checked_mul(launch_count,
                                  sizeof(iree_hal_streaming_kernel_launch_t),
                                  &launches_size) ||
      !iree_host_size_checked_add(launches_offset, launches_size,
                                  &modules_offset) ||
      !iree_host_size_checked_align(modules_offset,
                                    iree_alignof(iree_hal_streaming_module_t*),
                                    &modules_offset) ||
      !iree_host_size_checked_mul(launch_count, sizeof(void*), &modules_size) ||
      !iree_host_size_checked_add(modules_offset, modules_size,
                                  &allocation_size)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorOutOfMemory);
  }

  const iree_allocator_t host_allocator = current_context->host_allocator;
  uint8_t* allocation = NULL;
  status = iree_allocator_malloc_uninitialized(host_allocator, allocation_size,
                                               (void**)&allocation);
  if (!iree_status_is_ok(status)) {
    result = iree_status_to_hip_result(status);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  memset(allocation, 0, allocation_size);
  iree_hip_resolved_stream_t* resolved_streams =
      (iree_hip_resolved_stream_t*)allocation;
  iree_hal_streaming_kernel_launch_t* launches =
      (iree_hal_streaming_kernel_launch_t*)(allocation + launches_offset);
  iree_hal_streaming_module_t** modules =
      (iree_hal_streaming_module_t**)(allocation + modules_offset);

  iree_host_size_t retained_stream_count = 0;
  const hipLaunchParams* reference_launch = &launchParamsList[0];
  for (iree_host_size_t i = 0; i < launch_count && result == hipSuccess; ++i) {
    const hipLaunchParams* launch = &launchParamsList[i];
    if (!launch->stream || launch->stream == hipStreamLegacy) {
      result = hipErrorInvalidResourceHandle;
      break;
    }
    if (launch->func != reference_launch->func ||
        launch->gridDim.x != reference_launch->gridDim.x ||
        launch->gridDim.y != reference_launch->gridDim.y ||
        launch->gridDim.z != reference_launch->gridDim.z ||
        launch->blockDim.x != reference_launch->blockDim.x ||
        launch->blockDim.y != reference_launch->blockDim.y ||
        launch->blockDim.z != reference_launch->blockDim.z ||
        launch->sharedMem != reference_launch->sharedMem) {
      result = hipErrorInvalidValue;
      break;
    }
    // This runtime API accepts compiler-registered host functions. Tagged
    // module function handles are bound to one context and cannot name the
    // corresponding function across multiple devices.
    if (iree_hip_function_handle_has_tag(launch->func)) {
      result = hipErrorInvalidDeviceFunction;
      break;
    }

    iree_hip_resolved_stream_t* resolved_stream = &resolved_streams[i];
    result = iree_hip_resolve_launch_stream(
        launch->stream, hipErrorInvalidValue, resolved_stream);
    if (result != hipSuccess) {
      break;
    }
    ++retained_stream_count;
    iree_hal_streaming_stream_t* stream = resolved_stream->stream;
    iree_hal_streaming_context_t* context = resolved_stream->context;

    iree_hal_streaming_capture_status_t capture_status;
    iree_hal_streaming_graph_t* capture_graph = NULL;
    unsigned long long capture_id = 0;
    iree_slim_mutex_lock(&stream->mutex);
    capture_status = stream->capture_status;
    if (capture_status != IREE_HAL_STREAMING_CAPTURE_STATUS_NONE &&
        stream->capture_graph &&
        iree_atomic_load(&stream->capture_graph->capture_state,
                         iree_memory_order_acquire) ==
            IREE_HAL_STREAMING_GRAPH_CAPTURE_STATE_INVALIDATED) {
      capture_status = IREE_HAL_STREAMING_CAPTURE_STATUS_INVALIDATED;
    }
    if (capture_status == IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE &&
        stream->capture_graph) {
      capture_graph = stream->capture_graph;
      capture_id = stream->capture_id;
      iree_hal_streaming_graph_retain(capture_graph);
    }
    iree_slim_mutex_unlock(&stream->mutex);
    if (capture_status == IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE) {
      if (capture_graph) {
        (void)iree_hal_streaming_capture_graph_invalidate(capture_graph,
                                                          capture_id);
        iree_hal_streaming_graph_release(capture_graph);
      }
      result = hipErrorStreamCaptureUnsupported;
      break;
    }
    if (capture_status == IREE_HAL_STREAMING_CAPTURE_STATUS_INVALIDATED) {
      result = hipErrorStreamCaptureInvalidated;
      break;
    }

    for (iree_host_size_t j = 0; j < i; ++j) {
      if (resolved_streams[j].context->device_ordinal ==
          context->device_ordinal) {
        result = hipErrorInvalidDevice;
        break;
      }
    }
    if (result != hipSuccess) {
      break;
    }

    iree_hal_streaming_symbol_t* symbol = NULL;
    result = iree_hip_resolve_function_symbol(context, launch->func, &symbol,
                                              &modules[i]);
    if (result != hipSuccess) {
      break;
    }
    result = iree_hip_validate_launch_configuration(
        context->device_entry, symbol, launch->gridDim.x, launch->gridDim.y,
        launch->gridDim.z, launch->blockDim.x, launch->blockDim.y,
        launch->blockDim.z, launch->sharedMem);
    if (result != hipSuccess) {
      break;
    }

    launches[i] = (iree_hal_streaming_kernel_launch_t){
        .symbol = symbol,
        .params =
            {
                .grid_dim =
                    {
                        launch->gridDim.x,
                        launch->gridDim.y,
                        launch->gridDim.z,
                    },
                .block_dim =
                    {
                        launch->blockDim.x,
                        launch->blockDim.y,
                        launch->blockDim.z,
                    },
                .shared_memory_bytes = (uint32_t)launch->sharedMem,
                .buffer = launch->args,
                .flags = IREE_HAL_STREAMING_DISPATCH_FLAG_ARGS_ARRAY,
            },
        .stream = stream,
    };
  }

  for (iree_host_size_t i = 0; i < launch_count && result == hipSuccess; ++i) {
    result = iree_hip_order_legacy_stream_dependencies(
        resolved_streams[i].context, resolved_streams[i].stream);
  }
  if (result == hipSuccess &&
      (flags & hipCooperativeLaunchMultiDeviceNoPreSync) == 0) {
    for (iree_host_size_t i = 0; i < launch_count && result == hipSuccess;
         ++i) {
      result = iree_status_to_hip_result(
          iree_hal_streaming_stream_synchronize(resolved_streams[i].stream));
    }
  }
  if (result == hipSuccess) {
    iree_status_t launch_status =
        iree_hal_streaming_launch_kernel_batch(launch_count, launches);
    if (!iree_status_is_ok(launch_status) &&
        iree_status_code(launch_status) == IREE_STATUS_FAILED_PRECONDITION) {
      result = iree_status_to_fixed_hip_result(
          launch_status, hipErrorStreamCaptureUnsupported);
    } else {
      result = iree_status_to_hip_result(launch_status);
    }
  }
  if ((flags & hipCooperativeLaunchMultiDeviceNoPostSync) == 0 &&
      retained_stream_count == launch_count) {
    for (iree_host_size_t i = 0; i < launch_count; ++i) {
      const hipError_t synchronize_result = iree_status_to_hip_result(
          iree_hal_streaming_stream_synchronize(resolved_streams[i].stream));
      if (result == hipSuccess) {
        result = synchronize_result;
      }
    }
  }

  for (iree_host_size_t i = 0; i < retained_stream_count; ++i) {
    iree_hip_resolved_stream_release(&resolved_streams[i]);
  }
  for (iree_host_size_t i = 0; i < launch_count; ++i) {
    iree_hal_streaming_module_release(modules[i]);
  }
  iree_allocator_free(host_allocator, allocation);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Launches a kernel with specified configuration.
//
// Parameters:
//  - function_address: [IN] Host function pointer (registered kernel stub).
//  - numBlocks: [IN] Grid dimensions in blocks.
//  - dimBlocks: [IN] Block dimensions in threads.
//  - args: [IN] Array of kernel arguments.
//  - sharedMemBytes: [IN] Dynamic shared memory size.
//  - stream: [IN] Stream for kernel execution.
//  - startEvent: [IN] Event to record start time.
//  - stopEvent: [IN] Event to record stop time.
//  - flags: AdditionalFlags
//       - hipExtAnyOrderLaunch: Allow kernels to launch in any order.
//                               currently does nothing.
// Returns:
//  - hipSuccess: Kernel launched successfully.
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorInvalidDeviceFunction: Unregistered kernel function.
//  - hipErrorLaunchFailure: Kernel launch failed.
//
// Behavior:
// - This function is typically called from compiler-generated kernel stubs
//   after they pop the configuration from __hipPopCallConfiguration.
// - It does NOT read the thread-local configuration directly.
// - The function_address should be registered via __hipRegisterFunction.
//
// Stream behavior:
// - Kernel execution is enqueued in the specified stream.
// - If stream is NULL, uses the default stream.
// - Kernel executes after all previously enqueued operations in the stream.
// - Graph capture: Supported. Creates kernel node when capturing.
//
// Thread safety: Thread-safe.
HIPAPI hipError_t hipExtLaunchKernel(const void* function_address,
                                     dim3 numBlocks, dim3 dimBlocks,
                                     void** args, size_t sharedMemBytes,
                                     hipStream_t stream, hipEvent_t startEvent,
                                     hipEvent_t stopEvent, int flags) {
  HIP_API_BEGIN();
  if (flags & ~hipExtAnyOrderLaunch) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  HIP_RETURN_ERROR(iree_hip_launch_kernel(function_address, numBlocks,
                                          dimBlocks, args, sharedMemBytes,
                                          stream, startEvent, stopEvent));
}

static hipError_t iree_hip_validate_cooperative_launch_residency(
    iree_hal_streaming_context_t* context, iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_symbol_t* symbol, unsigned int grid_dim_x,
    unsigned int grid_dim_y, unsigned int grid_dim_z, unsigned int block_dim_x,
    unsigned int block_dim_y, unsigned int block_dim_z,
    unsigned int shared_memory_bytes) {
  iree_hal_streaming_device_t* device = context->device_entry;
  if (!device->supports_cooperative_launch) {
    return hipErrorNotSupported;
  }

  // Cooperative dispatch requires every workgroup to be concurrently resident
  // on a queue selected for this stream's priority and scheduling constraints.
  hrx_queue_t cooperative_queue = NULL;
  iree_slim_mutex_lock(&stream->mutex);
  iree_status_t status =
      iree_hal_streaming_stream_select_cooperative_queue_locked(
          stream, &cooperative_queue);
  if (iree_status_is_ok(status)) {
    hrx_queue_retain(cooperative_queue);
  }
  iree_slim_mutex_unlock(&stream->mutex);

  bool grid_exceeds_residency = false;
  if (iree_status_is_ok(status)) {
    const iree_hal_dispatch_config_t config = {
        .workgroup_size = {block_dim_x, block_dim_y, block_dim_z},
        .workgroup_count = {grid_dim_x, grid_dim_y, grid_dim_z},
        .dynamic_workgroup_local_memory = shared_memory_bytes,
    };
    status = iree_hal_streaming_check_cooperative_dispatch_residency(
        cooperative_queue, symbol->executable, symbol->export_ordinal, config,
        &grid_exceeds_residency);
  }
  hrx_queue_release(cooperative_queue);

  hipError_t result = iree_status_to_hip_result(status);
  if (result != hipSuccess) {
    return result;
  }
  return grid_exceeds_residency ? hipErrorCooperativeLaunchTooLarge
                                : hipSuccess;
}

// Launches a kernel function with specified dimensions and parameters.
//
// Parameters:
//  - f: [IN] Kernel function handle obtained from hipModuleGetFunction().
//  - gridDimX: [IN] Grid X dimension in blocks.
//  - gridDimY: [IN] Grid Y dimension in blocks.
//  - gridDimZ: [IN] Grid Z dimension in blocks.
//  - blockDimX: [IN] Block X dimension in threads.
//  - blockDimY: [IN] Block Y dimension in threads.
//  - blockDimZ: [IN] Block Z dimension in threads.
//  - sharedMemBytes: [IN] Dynamic shared memory size per block in bytes.
//  - stream: [IN] Stream for kernel execution (NULL = default stream).
//  - kernelParams: [IN] One pointer to each kernel argument value.
//  - extra: [IN] Packed launch-buffer options, or NULL.
//
// Returns:
//  - hipSuccess: Kernel launched successfully.
//  - hipErrorInvalidValue: Invalid function handle or dimensions.
//  - hipErrorInvalidConfiguration: Invalid launch configuration.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorContextIsDestroyed: Invalid stream handle.
//  - hipErrorSharedObjectInitFailed: Shared memory allocation failed.
//  - hipErrorLaunchOutOfResources: Insufficient resources for launch.
//  - hipErrorLaunchTimeOut: Previous kernel execution timed out.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//  - hipErrorUnknown: Internal error during launch.
//
// Synchronization: This operation is asynchronous.
//
// Stream behavior:
// - Kernel execution is enqueued in the specified stream.
// - If stream is NULL, uses the default stream.
// - Kernel executes after all previously enqueued operations in the stream.
// - Use hipStreamSynchronize() to wait for kernel completion.
// - Use hipEventRecord() after launch to mark completion point.
// - Graph capture: Supported. Creates kernel node when capturing.
//
// Launch configuration:
// - Total threads = gridDim * blockDim.
// - Grid dimensions must be > 0 and within device limits.
// - Block dimensions must be > 0 and within device limits.
// - Total threads per block must not exceed device maximum.
// - Shared memory size must not exceed device maximum.
//
// Kernel parameters:
// - kernelParams is an array of void* pointers to actual arguments.
// - Each pointer points to the argument value (not a pointer to pointer).
// - Arguments are passed by value to the kernel.
//
// Multi-GPU: Kernel executes on the device associated with the current
// context.
//
// Note: Check device properties with hipDeviceGetAttribute() to determine
// maximum grid/block dimensions and shared memory limits.
static hipError_t iree_hip_module_launch_kernel_on_resolved_stream(
    hipFunction_t f, unsigned int gridDimX, unsigned int gridDimY,
    unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
    unsigned int blockDimZ, unsigned int sharedMemBytes,
    const iree_hip_resolved_stream_t* resolved_stream, void** kernelParams,
    void** extra, hipEvent_t start_event, hipEvent_t stop_event,
    const uint32_t exact_workitem_count[3],
    const uint32_t validation_block_dim[3],
    iree_hal_streaming_dispatch_flags_t launch_flags) {
  IREE_TRACE_ZONE_BEGIN(z0);
  HIP_DEBUG_LOG(
      "[HIP_API] hipModuleLaunchKernel: f=%p grid=(%u,%u,%u) "
      "block=(%u,%u,%u) shared=%u stream=%p extra=%p kernelParams=%p\n",
      (void*)f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
      sharedMemBytes, (void*)resolved_stream->stream, (void*)extra,
      (void*)kernelParams);

  hipError_t result = hipSuccess;
  iree_hip_launch_events_t events = {0};
  iree_hal_streaming_context_t* context = resolved_stream->context;
  iree_hal_streaming_module_t* module = NULL;
  iree_hal_streaming_context_t* current_context =
      iree_hal_streaming_context_current();
  if (!current_context ||
      current_context->device_ordinal != context->device_ordinal) {
    result = hipErrorInvalidDevice;
  }
  if (result == hipSuccess) {
    result = iree_hip_launch_events_acquire(start_event, stop_event, context,
                                            &events);
  }

  iree_hal_streaming_symbol_t* symbol = NULL;
  if (result == hipSuccess) {
    result = iree_hip_resolve_function_symbol(context, f, &symbol, &module);
    if (result != hipSuccess && result != hipErrorInvalidDevice) {
      result = hipErrorInvalidDeviceFunction;
    }
  }

  if (result == hipSuccess) {
    iree_hal_streaming_dispatch_params_t params = {
        .binding_function = (void*)f,
        .grid_dim = {gridDimX, gridDimY, gridDimZ},
        .block_dim = {blockDimX, blockDimY, blockDimZ},
        .shared_memory_bytes = sharedMemBytes,
        .flags = launch_flags,
    };
    if (exact_workitem_count) {
      memcpy(params.workitem_count, exact_workitem_count,
             sizeof(params.workitem_count));
    }
    result = iree_hip_prepare_kernel_launch(context->device_entry, symbol,
                                            validation_block_dim, kernelParams,
                                            extra, &params);
    if (result == hipSuccess &&
        iree_any_bit_set(launch_flags,
                         IREE_HAL_STREAMING_DISPATCH_FLAG_COOPERATIVE)) {
      result = iree_hip_validate_cooperative_launch_residency(
          context, resolved_stream->stream, symbol, gridDimX, gridDimY,
          gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes);
    }
    if (result == hipSuccess) {
      result = iree_hip_launch_prepared_kernel(resolved_stream, symbol, &params,
                                               &events);
    }
  }
  HIP_DEBUG_LOG("[HIP_API] hipModuleLaunchKernel: returned result=%d\n",
                result);

#if IREE_HIP_SYNC_AFTER_EVERY_LAUNCH
  if (result == hipSuccess) {
    iree_status_t sync_status = iree_hal_streaming_context_synchronize(context);
    if (!iree_status_is_ok(sync_status)) {
      HIP_DEBUG_LOG("[HIP_API] Warning: device sync after launch failed\n");
      iree_status_ignore(sync_status);
    }
  }
#endif

  iree_hal_streaming_module_release(module);
  iree_hip_launch_events_release(&events);
  IREE_TRACE_ZONE_END(z0);
  return result;
}

static hipError_t iree_hip_module_launch_kernel(
    hipFunction_t f, unsigned int gridDimX, unsigned int gridDimY,
    unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
    unsigned int blockDimZ, unsigned int sharedMemBytes, hipStream_t stream,
    void** kernelParams, void** extra, hipEvent_t start_event,
    hipEvent_t stop_event, const uint32_t exact_workitem_count[3],
    const uint32_t validation_block_dim[3],
    iree_hal_streaming_dispatch_flags_t launch_flags) {
  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t result = iree_hip_resolve_launch_stream(
      stream, hipErrorContextIsDestroyed, &resolved_stream);
  if (result == hipSuccess) {
    result = iree_hip_module_launch_kernel_on_resolved_stream(
        f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
        sharedMemBytes, &resolved_stream, kernelParams, extra, start_event,
        stop_event, exact_workitem_count, validation_block_dim, launch_flags);
  }
  iree_hip_resolved_stream_release(&resolved_stream);
  return result;
}

HIPAPI hipError_t hipModuleLaunchKernel(
    hipFunction_t f, unsigned int gridDimX, unsigned int gridDimY,
    unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
    unsigned int blockDimZ, unsigned int sharedMemBytes, hipStream_t stream,
    void** kernelParams, void** extra) {
  HIP_API_BEGIN();
  return iree_hip_module_launch_kernel(
      f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
      sharedMemBytes, stream, kernelParams, extra, NULL, NULL,
      /*exact_workitem_count=*/NULL, /*validation_block_dim=*/NULL,
      IREE_HAL_STREAMING_DISPATCH_FLAG_NONE);
}

// Launches a kernel function with specified dimensions and parameters.
//
// Parameters:
//  - f: [IN] Kernel function handle obtained from hipModuleGetFunction().
//  - gridDimX: [IN] Grid X dimension in blocks.
//  - gridDimY: [IN] Grid Y dimension in blocks.
//  - gridDimZ: [IN] Grid Z dimension in blocks.
//  - blockDimX: [IN] Block X dimension in threads.
//  - blockDimY: [IN] Block Y dimension in threads.
//  - blockDimZ: [IN] Block Z dimension in threads.
//  - sharedMemBytes: [IN] Dynamic shared memory size per block in bytes.
//  - stream: [IN] Stream for kernel execution (NULL = default stream).
//  - kernelParams: [IN] One pointer to each kernel argument value.
//  - extra: [IN] Packed launch-buffer options, or NULL.
//  - startEvent: [IN] Event to record start time.
//  - stopEvent: [IN] Event to record stop time.
//  - flags: AdditionalFlags
//       - hipExtAnyOrderLaunch: Allow kernels to launch in any order.
//                               currently does nothing.
//
// Returns:
//  - hipSuccess: Kernel launched successfully.
//  - hipErrorInvalidValue: Invalid function handle or dimensions.
//  - hipErrorInvalidConfiguration: Invalid launch configuration.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorContextIsDestroyed: Invalid stream handle.
//  - hipErrorSharedObjectInitFailed: Shared memory allocation failed.
//  - hipErrorLaunchOutOfResources: Insufficient resources for launch.
//  - hipErrorLaunchTimeOut: Previous kernel execution timed out.
//  - hipErrorNotInitialized: HIP runtime not initialized.
//  - hipErrorUnknown: Internal error during launch.
//
// Synchronization: This operation is asynchronous.
//
// Extended kernel launch with OpenCL-style global/local work sizes.
//
// IMPORTANT: Unlike hipModuleLaunchKernel which takes grid dimensions
// (number of workgroups), this function takes GLOBAL work sizes
// (total number of threads). The relationship is:
//   gridDim = ceil(globalWorkSize / localWorkSize)
//
// Parameters:
//  - f: [IN] Kernel function handle from hipModuleGetFunction().
//  - globalWorkSizeX: [IN] Total threads in X (NOT number of workgroups).
//  - globalWorkSizeY: [IN] Total threads in Y.
//  - globalWorkSizeZ: [IN] Total threads in Z.
//  - localWorkSizeX: [IN] Threads per workgroup in X (same as blockDimX).
//  - localWorkSizeY: [IN] Threads per workgroup in Y.
//  - localWorkSizeZ: [IN] Threads per workgroup in Z.
//  - sharedMemBytes: [IN] Dynamic shared memory size per block in bytes.
//  - stream: [IN] Stream for kernel execution (NULL = default stream).
//  - kernelParams: [IN] One pointer to each kernel argument value.
//  - extra: [IN] Extra launch parameters (HIP_LAUNCH_PARAM_BUFFER).
//  - startEvent: [IN] Event to record at kernel start (can be NULL).
//  - stopEvent: [IN] Event to record at kernel end (can be NULL).
//  - flags: [IN] Launch flags (e.g., hipExtAnyOrderLaunch).
//
// Non-uniform kernels preserve the exact global extent in the dispatch packet
// so the final workgroup may contain fewer active workitems.
HIPAPI hipError_t hipExtModuleLaunchKernel(
    hipFunction_t f, unsigned int globalWorkSizeX, unsigned int globalWorkSizeY,
    unsigned int globalWorkSizeZ, unsigned int localWorkSizeX,
    unsigned int localWorkSizeY, unsigned int localWorkSizeZ,
    size_t sharedMemBytes, hipStream_t stream, void** kernelParams,
    void** extra, hipEvent_t startEvent, hipEvent_t stopEvent, uint32_t flags) {
  HIP_API_BEGIN();
  if ((flags & ~hipExtAnyOrderLaunch) != 0) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!globalWorkSizeX || !globalWorkSizeY || !globalWorkSizeZ ||
      !localWorkSizeX || !localWorkSizeY || !localWorkSizeZ) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (sharedMemBytes > UINT32_MAX) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  const uint32_t validation_block_dim[3] = {
      localWorkSizeX,
      localWorkSizeY,
      localWorkSizeZ,
  };
  const uint32_t effective_block_dim[3] = {
      iree_min(globalWorkSizeX, localWorkSizeX),
      iree_min(globalWorkSizeY, localWorkSizeY),
      iree_min(globalWorkSizeZ, localWorkSizeZ),
  };
  const bool has_partial_workgroup =
      (globalWorkSizeX % effective_block_dim[0]) ||
      (globalWorkSizeY % effective_block_dim[1]) ||
      (globalWorkSizeZ % effective_block_dim[2]);

  const unsigned int gridDimX = globalWorkSizeX / effective_block_dim[0] +
                                (globalWorkSizeX % effective_block_dim[0] != 0);
  const unsigned int gridDimY = globalWorkSizeY / effective_block_dim[1] +
                                (globalWorkSizeY % effective_block_dim[1] != 0);
  const unsigned int gridDimZ = globalWorkSizeZ / effective_block_dim[2] +
                                (globalWorkSizeZ % effective_block_dim[2] != 0);
  const uint32_t exact_workitem_count[3] = {
      globalWorkSizeX,
      globalWorkSizeY,
      globalWorkSizeZ,
  };
  HIP_RETURN_ERROR(iree_hip_module_launch_kernel(
      f, gridDimX, gridDimY, gridDimZ, effective_block_dim[0],
      effective_block_dim[1], effective_block_dim[2],
      (unsigned int)sharedMemBytes, stream, kernelParams, extra, startEvent,
      stopEvent, has_partial_workgroup ? exact_workitem_count : NULL,
      validation_block_dim, IREE_HAL_STREAMING_DISPATCH_FLAG_NONE));
}

HIPAPI hipError_t hipHccModuleLaunchKernel(
    hipFunction_t f, uint32_t globalWorkSizeX, uint32_t globalWorkSizeY,
    uint32_t globalWorkSizeZ, uint32_t localWorkSizeX, uint32_t localWorkSizeY,
    uint32_t localWorkSizeZ, size_t sharedMemBytes, hipStream_t stream,
    void** kernelParams, void** extra, hipEvent_t startEvent,
    hipEvent_t stopEvent) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(hipExtModuleLaunchKernel(
      f, globalWorkSizeX, globalWorkSizeY, globalWorkSizeZ, localWorkSizeX,
      localWorkSizeY, localWorkSizeZ, sharedMemBytes, stream, kernelParams,
      extra, startEvent, stopEvent, 0));
}

static hipError_t iree_hip_launch_cooperative_symbol(
    iree_hal_streaming_context_t* context, iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_symbol_t* symbol, const void* binding_function,
    unsigned int grid_dim_x, unsigned int grid_dim_y, unsigned int grid_dim_z,
    unsigned int block_dim_x, unsigned int block_dim_y,
    unsigned int block_dim_z, unsigned int shared_memory_bytes,
    void** kernel_params) {
  iree_hal_streaming_device_t* device = context->device_entry;
  hipError_t result = iree_hip_validate_launch_configuration(
      device, symbol, grid_dim_x, grid_dim_y, grid_dim_z, block_dim_x,
      block_dim_y, block_dim_z, shared_memory_bytes);
  if (result != hipSuccess) {
    return result;
  }
  if (!kernel_params && symbol->export_info->parameter_count != 0) {
    return hipErrorInvalidValue;
  }
  result = iree_hip_validate_cooperative_launch_residency(
      context, stream, symbol, grid_dim_x, grid_dim_y, grid_dim_z, block_dim_x,
      block_dim_y, block_dim_z, shared_memory_bytes);
  if (result != hipSuccess) {
    return result;
  }

  const iree_hal_streaming_dispatch_params_t params = {
      .binding_function = (void*)binding_function,
      .grid_dim = {grid_dim_x, grid_dim_y, grid_dim_z},
      .block_dim = {block_dim_x, block_dim_y, block_dim_z},
      .shared_memory_bytes = shared_memory_bytes,
      .buffer = kernel_params,
      .flags = IREE_HAL_STREAMING_DISPATCH_FLAG_COOPERATIVE |
               IREE_HAL_STREAMING_DISPATCH_FLAG_ARGS_ARRAY,
  };
  result = iree_hip_order_legacy_stream_dependencies(context, stream);
  if (result != hipSuccess) {
    return result;
  }
  return iree_status_to_hip_result(
      iree_hal_streaming_launch_kernel(symbol, &params, stream));
}

static hipError_t iree_hip_launch_cooperative_kernel_on_resolved_stream(
    const void* function_address, dim3 grid_dim, dim3 block_dim,
    void** kernel_params, unsigned int shared_memory_bytes,
    const iree_hip_resolved_stream_t* resolved_stream) {
  iree_hal_streaming_module_t* module = NULL;
  iree_hal_streaming_symbol_t* symbol = NULL;
  hipError_t result = iree_hip_resolve_function_symbol(
      resolved_stream->context, function_address, &symbol, &module);
  if (result == hipSuccess) {
    result = iree_hip_launch_cooperative_symbol(
        resolved_stream->context, resolved_stream->stream, symbol,
        function_address, grid_dim.x, grid_dim.y, grid_dim.z, block_dim.x,
        block_dim.y, block_dim.z, shared_memory_bytes, kernel_params);
  }
  iree_hal_streaming_module_release(module);
  return result;
}

static hipError_t iree_hip_launch_cooperative_kernel(
    const void* function_address, dim3 grid_dim, dim3 block_dim,
    void** kernel_params, unsigned int shared_memory_bytes,
    hipStream_t stream) {
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!function_address) {
    IREE_TRACE_ZONE_END(z0);
    return hipErrorInvalidDeviceFunction;
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t result = iree_hip_resolve_launch_stream(
      stream, hipErrorInvalidValue, &resolved_stream);
  if (result == hipSuccess) {
    result = iree_hip_launch_cooperative_kernel_on_resolved_stream(
        function_address, grid_dim, block_dim, kernel_params,
        shared_memory_bytes, &resolved_stream);
  }
  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  return result;
}

// Launches a compiler-registered cooperative kernel with grid-wide
// synchronization support.
HIPAPI hipError_t hipLaunchCooperativeKernel(const void* function_address,
                                             dim3 grid_dim, dim3 block_dim,
                                             void** kernel_params,
                                             unsigned int shared_memory_bytes,
                                             hipStream_t stream) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(iree_hip_launch_cooperative_kernel(
      function_address, grid_dim, block_dim, kernel_params, shared_memory_bytes,
      stream));
}

HIPAPI hipError_t hipLaunchKernelExC(const hipLaunchConfig_t* config,
                                     const void* function_address,
                                     void** args) {
  HIP_API_BEGIN();
  if (!function_address) {
    HIP_RETURN_ERROR(hipErrorInvalidDeviceFunction);
  }
  if (!config) {
    HIP_RETURN_ERROR(hipErrorInvalidConfiguration);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t result = iree_hip_resolve_launch_stream(
      config->stream, hipErrorInvalidValue, &resolved_stream);
  bool cooperative = false;
  if (result == hipSuccess) {
    result = iree_hip_parse_launch_attributes(config->attrs, config->numAttrs,
                                              &cooperative);
  }

  if (result == hipSuccess && cooperative) {
    if (config->dynamicSmemBytes > UINT32_MAX) {
      result = hipErrorInvalidConfiguration;
    } else {
      result = iree_hip_launch_cooperative_kernel_on_resolved_stream(
          function_address, config->gridDim, config->blockDim, args,
          (unsigned int)config->dynamicSmemBytes, &resolved_stream);
    }
  } else if (result == hipSuccess) {
    result = iree_hip_launch_kernel_on_resolved_stream(
        function_address, config->gridDim, config->blockDim, args,
        config->dynamicSmemBytes, &resolved_stream, NULL, NULL);
  }
  iree_hip_resolved_stream_release(&resolved_stream);
  HIP_RETURN_ERROR(result);
}

// Launches a module cooperative kernel with grid-wide synchronization support.
//
// Parameters:
//  - f: [IN] Kernel function handle from hipModuleGetFunction().
//  - gridDimX: [IN] Grid X dimension in blocks.
//  - gridDimY: [IN] Grid Y dimension in blocks.
//  - gridDimZ: [IN] Grid Z dimension in blocks.
//  - blockDimX: [IN] Block X dimension in threads.
//  - blockDimY: [IN] Block Y dimension in threads.
//  - blockDimZ: [IN] Block Z dimension in threads.
//  - sharedMemBytes: [IN] Dynamic shared memory size per block in bytes.
//  - stream: [IN] Stream for kernel execution (NULL = default stream).
//  - kernelParams: [IN] One pointer to each kernel argument value.
//
// Returns:
//  - hipSuccess: Cooperative kernel launched successfully.
//  - hipErrorInvalidValue: Invalid function handle or dimensions.
//  - hipErrorInvalidConfiguration: Invalid launch configuration.
//  - hipErrorCooperativeLaunchTooLarge: Grid exceeds max cooperative size.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorInvalidResourceHandle: Invalid stream handle.
//  - hipErrorLaunchOutOfResources: Insufficient resources for launch.
//  - hipErrorNotSupported: Device doesn't support cooperative launch.
//
// Synchronization: This operation is asynchronous.
//
// Cooperative kernel requirements:
// - Kernel must use cooperative grid synchronization primitives.
// - All blocks in the grid must be resident simultaneously.
// - Grid size limited by device occupancy and resources.
// - Use hipOccupancyMaxActiveBlocksPerMultiprocessor() to determine
//   maximum grid size.
//
// Cooperative features:
// - Enables grid-wide synchronization via cooperative_groups::this_grid().
// - All blocks can synchronize at barriers.
// - Useful for iterative algorithms requiring global synchronization.
// - Higher launch overhead than regular kernels.
//
// Device requirements:
// - The stream queue family must support cooperative dispatch.
// - The requested stream priority and execution resources must have a
//   cooperative queue realization.
// - Grid size is limited by device occupancy and resources.
//
// Performance considerations:
// - May reduce occupancy to ensure all blocks are resident.
// - Launch overhead higher than regular kernels.
// - Use only when grid-wide sync is necessary.
//
// Warning: Grid size must not exceed the maximum determined by
// occupancy calculations, or launch will fail.
//
// See also: hipModuleLaunchKernel,
//           hipOccupancyMaxActiveBlocksPerMultiprocessor.
HIPAPI hipError_t hipModuleLaunchCooperativeKernel(
    hipFunction_t f, unsigned int gridDimX, unsigned int gridDimY,
    unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
    unsigned int blockDimZ, unsigned int sharedMemBytes, hipStream_t stream,
    void** kernelParams) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!f) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidResourceHandle);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t resolve_result = iree_hip_resolve_launch_stream(
      stream, hipErrorContextIsDestroyed, &resolved_stream);
  if (resolve_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(resolve_result);
  }
  iree_hal_streaming_context_t* context = resolved_stream.context;
  iree_hal_streaming_stream_t* stream_obj = resolved_stream.stream;

  iree_hal_streaming_context_t* current_context =
      iree_hal_streaming_context_current();
  if (!current_context ||
      current_context->device_ordinal != context->device_ordinal) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  iree_hal_streaming_symbol_t* symbol = NULL;
  iree_hal_streaming_module_t* module = NULL;
  hipError_t result =
      iree_hip_resolve_function_symbol(context, f, &symbol, &module);
  if (result != hipSuccess || symbol->module->context != context) {
    iree_hal_streaming_module_release(module);
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result == hipSuccess ? hipErrorInvalidDevice
                                          : hipErrorInvalidHandle);
  }

  result = iree_hip_launch_cooperative_symbol(
      context, stream_obj, symbol, f, gridDimX, gridDimY, gridDimZ, blockDimX,
      blockDimY, blockDimZ, sharedMemBytes, kernelParams);
  iree_hal_streaming_module_release(module);
  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipDrvLaunchKernelEx(const HIP_LAUNCH_CONFIG* config,
                                       hipFunction_t function,
                                       void** kernel_params, void** extra) {
  HIP_API_BEGIN();
  if (!function) {
    HIP_RETURN_ERROR(hipErrorInvalidResourceHandle);
  }
  if (!config) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t result = iree_hip_resolve_launch_stream(
      config->hStream, hipErrorContextIsDestroyed, &resolved_stream);
  bool cooperative = false;
  if (result == hipSuccess) {
    result = iree_hip_parse_launch_attributes(config->attrs, config->numAttrs,
                                              &cooperative);
  }

  const iree_hal_streaming_dispatch_flags_t launch_flags =
      cooperative ? IREE_HAL_STREAMING_DISPATCH_FLAG_COOPERATIVE
                  : IREE_HAL_STREAMING_DISPATCH_FLAG_NONE;
  if (result == hipSuccess) {
    result = iree_hip_module_launch_kernel_on_resolved_stream(
        function, config->gridDimX, config->gridDimY, config->gridDimZ,
        config->blockDimX, config->blockDimY, config->blockDimZ,
        config->sharedMemBytes, &resolved_stream, kernel_params, extra, NULL,
        NULL, /*exact_workitem_count=*/NULL,
        /*validation_block_dim=*/NULL, launch_flags);
  }
  iree_hip_resolved_stream_release(&resolved_stream);
  HIP_RETURN_ERROR(result);
}

// Enqueues a host function callback in a stream.
//
// Parameters:
//  - stream: [IN] Stream to enqueue the callback (NULL = default stream).
//  - fn: [IN] Host function to call when stream reaches this point.
//  - userData: [IN] User data pointer passed to the callback.
//
// Returns:
//  - hipSuccess: Host function enqueued successfully.
//  - hipErrorInvalidValue: fn is NULL.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorInvalidResourceHandle: Invalid stream handle.
//
// Synchronization: The host function is called asynchronously when
// the stream reaches this operation.
//
// Callback signature:
// ```c
// void hostFunction(void* userData);
// ```
//
// Callback behavior:
// - Called on a runtime thread when stream reaches this point.
// - Blocks stream execution until callback completes.
// - Must not invoke HIP APIs.
// - Should complete quickly to avoid blocking the stream.
// - Runs after all prior operations in stream complete.
// - Subsequent operations wait for callback to finish.
//
// Restrictions in callback:
// - Cannot call HIP APIs or wait on HIP operations.
//
// Use cases:
// - CPU-GPU task pipelining.
// - Signaling completion to host code.
// - Triggering dependent CPU work.
// - Resource management between kernels.
//
// Performance considerations:
// - Callback runs on runtime thread, not application thread.
// - Long-running callbacks block stream progress.
// - Consider using events for simple synchronization.
//
// Multi-GPU: Callback ordering belongs to its originating stream.
//
// Warning: Avoid heavy computation in callbacks. Use callbacks for
// quick signaling and dependent host work.
//
// Graph capture: Supported. Creates host function node when capturing.
//
// See also: hipStreamAddCallback, hipEventRecord,
//           hipStreamWaitEvent.
HIPAPI hipError_t hipLaunchHostFunc(hipStream_t stream, hipHostFn_t fn,
                                    void* userData) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  HIP_DEBUG_LOG("[HIP_API] hipLaunchHostFunc(stream=%p, fn=%p, userData=%p)\n",
                (void*)stream, (void*)fn, userData);
  if (!fn) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t resolve_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (resolve_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(resolve_result);
  }

  iree_status_t status = iree_hal_streaming_launch_host_function(
      resolved_stream.stream, fn, userData);

  hipError_t result = iree_status_to_hip_result(status);
  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

//===----------------------------------------------------------------------===//
// Occupancy functions
//===----------------------------------------------------------------------===//

static bool iree_hip_occupancy_flags_are_valid(unsigned int flags) {
  return (flags & ~(unsigned int)hipOccupancyDisableCachingOverride) == 0;
}

static uint32_t iree_hip_occupancy_maximum_block_size(
    iree_hal_streaming_context_t* context,
    iree_hal_streaming_symbol_t* symbol) {
  uint32_t maximum_block_size =
      symbol->function_attributes.maximum_threads_per_block;
  if (maximum_block_size == 0) {
    maximum_block_size = context->device_entry->max_threads_per_block;
  }
  return maximum_block_size;
}

static uint32_t iree_hip_occupancy_maximum_dynamic_memory(
    iree_hal_streaming_symbol_t* symbol) {
  if (!iree_all_bits_set(
          symbol->function_attributes.provided_flags,
          IREE_HAL_STREAMING_FUNCTION_ATTRIBUTE_FLAG_DYNAMIC_SHARED_MEMORY)) {
    return UINT32_MAX;
  }
  return iree_hal_streaming_function_attributes_dynamic_shared_memory_size(
      &symbol->function_attributes);
}

// Resolves either public function representation for occupancy queries. The
// context and symbol outputs are borrowed; |out_module| is retained on success
// and must be released by the caller. The two API families supply their own
// null and invalid-handle results while sharing the same ownership path.
static hipError_t iree_hip_resolve_occupancy_function(
    const void* function, hipError_t null_result, hipError_t invalid_result,
    iree_hal_streaming_context_t** out_context,
    iree_hal_streaming_symbol_t** out_symbol,
    iree_hal_streaming_module_t** out_module) {
  if (!function) {
    return null_result;
  }

  iree_hal_streaming_context_t* context = NULL;
  hipError_t result = iree_hip_ensure_context(&context);
  if (result != hipSuccess) {
    return result;
  }
  if (!context->device_entry) {
    return hipErrorInvalidDevice;
  }

  iree_hal_streaming_symbol_t* symbol = NULL;
  result =
      iree_hip_resolve_function_symbol(context, function, &symbol, out_module);
  if (result != hipSuccess) {
    return result == hipErrorInvalidDevice ? result : invalid_result;
  }

  *out_context = context;
  *out_symbol = symbol;
  return hipSuccess;
}

static hipError_t iree_hip_query_max_active_blocks(
    iree_hal_streaming_context_t* context, iree_hal_streaming_symbol_t* symbol,
    int block_size, size_t dynamic_shared_memory_size,
    int* out_maximum_block_count) {
  if (block_size <= 0) {
    return hipErrorInvalidValue;
  }

  const uint32_t maximum_block_size =
      iree_hip_occupancy_maximum_block_size(context, symbol);
  const uint32_t maximum_dynamic_memory =
      iree_hip_occupancy_maximum_dynamic_memory(symbol);
  if ((maximum_block_size != 0 && (uint32_t)block_size > maximum_block_size) ||
      dynamic_shared_memory_size > maximum_dynamic_memory ||
      dynamic_shared_memory_size > UINT32_MAX) {
    *out_maximum_block_count = 0;
    return hipSuccess;
  }

  hrx_dispatch_concurrency_t concurrency;
  iree_status_t status = iree_hal_streaming_query_dispatch_occupancy(
      context->hrx_queue, symbol->executable, symbol->export_ordinal,
      (uint32_t)block_size, (uint32_t)dynamic_shared_memory_size, &concurrency);
  hipError_t result = iree_status_to_hip_result(status);
  if (result != hipSuccess) {
    return result;
  }
  if (IREE_UNLIKELY(concurrency.maximum_concurrent_workgroup_count_per_domain >
                    INT_MAX)) {
    return hipErrorInvalidValue;
  }

  *out_maximum_block_count =
      (int)concurrency.maximum_concurrent_workgroup_count_per_domain;
  return hipSuccess;
}

static hipError_t iree_hip_select_optimal_occupancy(
    iree_hal_streaming_context_t* context, iree_hal_streaming_symbol_t* symbol,
    size_t dynamic_shared_memory_size, int block_size_limit, int* out_grid_size,
    int* out_block_size) {
  if (block_size_limit < 0) {
    return hipErrorInvalidValue;
  }

  uint32_t block_size = 0;
  uint64_t minimum_grid_size = 0;
  iree_status_t status = iree_hal_streaming_select_optimal_dispatch_occupancy(
      context->hrx_queue, symbol->executable, symbol->export_ordinal,
      iree_hip_occupancy_maximum_block_size(context, symbol),
      iree_hip_occupancy_maximum_dynamic_memory(symbol),
      dynamic_shared_memory_size, /*dynamic_memory_fn=*/NULL,
      (uint32_t)block_size_limit, &block_size, &minimum_grid_size);
  hipError_t result = iree_status_to_hip_result(status);
  if (result != hipSuccess) {
    return result;
  }
  if (IREE_UNLIKELY(block_size > INT_MAX || minimum_grid_size > INT_MAX)) {
    return hipErrorInvalidValue;
  }

  *out_grid_size = (int)minimum_grid_size;
  *out_block_size = (int)block_size;
  return hipSuccess;
}

HIPAPI hipError_t hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
    int* numBlocks, hipFunction_t f, int blockSize, size_t dynSharedMemPerBlk) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!numBlocks || !f || blockSize <= 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_context_t* context = NULL;
  iree_hal_streaming_symbol_t* symbol = NULL;
  iree_hal_streaming_module_t* module = NULL;
  hipError_t result = iree_hip_resolve_occupancy_function(
      f, hipErrorInvalidValue, hipErrorInvalidHandle, &context, &symbol,
      &module);
  if (result == hipSuccess) {
    result = iree_hip_query_max_active_blocks(context, symbol, blockSize,
                                              dynSharedMemPerBlk, numBlocks);
  }
  iree_hal_streaming_module_release(module);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int* numBlocks, hipFunction_t f, int blockSize, size_t dynSharedMemPerBlk,
    unsigned int flags) {
  HIP_API_BEGIN();
  if (!iree_hip_occupancy_flags_are_valid(flags)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  // HRX does not model cache-override effects in occupancy calculation.
  HIP_RETURN_ERROR(hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
      numBlocks, f, blockSize, dynSharedMemPerBlk));
}

HIPAPI hipError_t hipModuleOccupancyMaxPotentialBlockSize(
    int* gridSize, int* blockSize, hipFunction_t f, size_t dynSharedMemPerBlk,
    int blockSizeLimit) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!gridSize || !blockSize || !f || blockSizeLimit < 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_context_t* context = NULL;
  iree_hal_streaming_symbol_t* symbol = NULL;
  iree_hal_streaming_module_t* module = NULL;
  hipError_t result = iree_hip_resolve_occupancy_function(
      f, hipErrorInvalidValue, hipErrorInvalidHandle, &context, &symbol,
      &module);
  if (result == hipSuccess) {
    result =
        iree_hip_select_optimal_occupancy(context, symbol, dynSharedMemPerBlk,
                                          blockSizeLimit, gridSize, blockSize);
  }
  iree_hal_streaming_module_release(module);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipModuleOccupancyMaxPotentialBlockSizeWithFlags(
    int* gridSize, int* blockSize, hipFunction_t f, size_t dynSharedMemPerBlk,
    int blockSizeLimit, unsigned int flags) {
  HIP_API_BEGIN();
  if (!iree_hip_occupancy_flags_are_valid(flags)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  HIP_RETURN_ERROR(hipModuleOccupancyMaxPotentialBlockSize(
      gridSize, blockSize, f, dynSharedMemPerBlk, blockSizeLimit));
}

HIPAPI hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessor(
    int* numBlocks, const void* f, int blockSize, size_t dynSharedMemPerBlk) {
  HIP_API_BEGIN();
  if (!numBlocks) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!f) {
    HIP_RETURN_ERROR(hipErrorInvalidDeviceFunction);
  }
  if (blockSize <= 0) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_context_t* context = NULL;
  iree_hal_streaming_symbol_t* symbol = NULL;
  iree_hal_streaming_module_t* module = NULL;
  hipError_t result = iree_hip_resolve_occupancy_function(
      f, hipErrorInvalidDeviceFunction, hipErrorInvalidDeviceFunction, &context,
      &symbol, &module);
  if (result == hipSuccess) {
    result = iree_hip_query_max_active_blocks(context, symbol, blockSize,
                                              dynSharedMemPerBlk, numBlocks);
  }
  iree_hal_streaming_module_release(module);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int* numBlocks, const void* f, int blockSize, size_t dynSharedMemPerBlk,
    unsigned int flags) {
  HIP_API_BEGIN();
  if (!iree_hip_occupancy_flags_are_valid(flags)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  HIP_RETURN_ERROR(hipOccupancyMaxActiveBlocksPerMultiprocessor(
      numBlocks, f, blockSize, dynSharedMemPerBlk));
}

HIPAPI hipError_t hipOccupancyAvailableDynamicSMemPerBlock(
    size_t* dynamicSmemSize, const void* f, int numBlocks, int blockSize) {
  HIP_API_BEGIN();
  if (!dynamicSmemSize) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!f) {
    HIP_RETURN_ERROR(hipErrorInvalidDeviceFunction);
  }
  if (numBlocks <= 0 || blockSize <= 0) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_context_t* context = NULL;
  iree_hal_streaming_symbol_t* symbol = NULL;
  iree_hal_streaming_module_t* module = NULL;
  hipError_t result = iree_hip_resolve_occupancy_function(
      f, hipErrorInvalidDeviceFunction, hipErrorInvalidDeviceFunction, &context,
      &symbol, &module);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }

  const uint32_t maximum_block_size =
      iree_hip_occupancy_maximum_block_size(context, symbol);
  if (maximum_block_size != 0 && (uint32_t)blockSize > maximum_block_size) {
    *dynamicSmemSize = 0;
    iree_hal_streaming_module_release(module);
    HIP_RETURN_ERROR(hipSuccess);
  }

  uint32_t dynamic_workgroup_local_memory = 0;
  iree_status_t status =
      iree_hal_streaming_query_available_dynamic_workgroup_local_memory(
          context->hrx_queue, symbol->executable, symbol->export_ordinal,
          (uint32_t)blockSize, (uint32_t)numBlocks,
          iree_hip_occupancy_maximum_dynamic_memory(symbol),
          &dynamic_workgroup_local_memory);
  result = iree_status_to_hip_result(status);
  if (result == hipSuccess) {
    *dynamicSmemSize = dynamic_workgroup_local_memory;
  }
  iree_hal_streaming_module_release(module);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipOccupancyMaxPotentialBlockSize(int* gridSize,
                                                    int* blockSize,
                                                    const void* f,
                                                    size_t dynSharedMemPerBlk,
                                                    int blockSizeLimit) {
  HIP_API_BEGIN();
  if (!gridSize || !blockSize) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!f) {
    HIP_RETURN_ERROR(hipErrorInvalidDeviceFunction);
  }
  if (blockSizeLimit < 0) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_context_t* context = NULL;
  iree_hal_streaming_symbol_t* symbol = NULL;
  iree_hal_streaming_module_t* module = NULL;
  hipError_t result = iree_hip_resolve_occupancy_function(
      f, hipErrorInvalidDeviceFunction, hipErrorInvalidDeviceFunction, &context,
      &symbol, &module);
  if (result == hipSuccess) {
    result =
        iree_hip_select_optimal_occupancy(context, symbol, dynSharedMemPerBlk,
                                          blockSizeLimit, gridSize, blockSize);
  }
  iree_hal_streaming_module_release(module);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipOccupancyMaxPotentialBlockSizeWithFlags(
    int* gridSize, int* blockSize, const void* f, size_t dynSharedMemPerBlk,
    int blockSizeLimit, unsigned int flags) {
  HIP_API_BEGIN();
  if (!iree_hip_occupancy_flags_are_valid(flags)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  HIP_RETURN_ERROR(hipOccupancyMaxPotentialBlockSize(
      gridSize, blockSize, f, dynSharedMemPerBlk, blockSizeLimit));
}

//===----------------------------------------------------------------------===//
// Unified memory management
//===----------------------------------------------------------------------===//

// Advises about the usage pattern of managed memory.
//
// Parameters:
//  - dev_ptr: [IN] Pointer to managed memory to advise about.
//  - count: [IN] Size in bytes of the memory range.
//  - advice: [IN] Advice to apply to the memory range.
//  - device: [IN] Device ID for device-specific advice.
//
// Returns:
//  - hipSuccess: Advice applied successfully (or ignored).
//  - hipErrorInvalidValue: Invalid pointer, size, or advice.
//  - hipErrorInvalidDevice: Invalid device ID.
//  - hipErrorNotSupported: Advice not supported on this system.
//
// Synchronization: This operation is synchronous.
//
// Advice options:
// - hipMemAdviseSetReadMostly: Data mostly read, rarely written.
// - hipMemAdviseUnsetReadMostly: Clear read-mostly setting.
// - hipMemAdviseSetPreferredLocation: Set preferred device location.
// - hipMemAdviseUnsetPreferredLocation: Clear preferred location.
// - hipMemAdviseSetAccessedBy: Memory will be accessed by device.
// - hipMemAdviseUnsetAccessedBy: Clear accessed-by setting.
//
// Memory migration hints:
// - ReadMostly: Enables read duplication across devices.
// - PreferredLocation: Migrates pages to specified device.
// - AccessedBy: Establishes direct access mapping.
//
// Performance optimization:
// - Reduces page fault overhead for managed memory.
// - Improves memory access patterns across devices.
// - Hints are advisory; system may ignore them.
//
// Managed memory behavior:
// - Only applies to memory allocated with hipMallocManaged.
// - Advice persists until explicitly changed or memory freed.
// - Can significantly impact multi-GPU performance.
//
// Multi-GPU: Advice can specify different devices for different
// memory regions to optimize NUMA behavior.
//
// Warning: Incorrect advice may degrade performance. Profile to
// verify improvements.
//
// See also: hipMallocManaged, hipMemPrefetchAsync,
//           hipMemRangeGetAttribute.
HIPAPI hipError_t hipMemAdvise(const void* dev_ptr, size_t count,
                               hipMemAdvise_t advice, int device) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!dev_ptr || count == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  hipError_t result =
      iree_hip_managed_apply_advice(context, dev_ptr, count, advice, device);

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipMemAdvise_v2(const void* dev_ptr, size_t count,
                                  hipMemoryAdvise advice,
                                  hipMemLocation location) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!dev_ptr || count == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  int device = hipInvalidDeviceId;
  hipError_t result = iree_hip_managed_location_to_device(location, &device);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  iree_hal_streaming_context_t* context = NULL;
  result = iree_hip_ensure_context(&context);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  result = iree_hip_managed_apply_advice(context, dev_ptr, count,
                                         (hipMemAdvise_t)advice, device);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Asynchronously prefetches managed memory to a device.
//
// Parameters:
//  - dev_ptr: [IN] Pointer to managed memory to prefetch.
//  - count: [IN] Size in bytes to prefetch.
//  - device: [IN] Destination device ID (or hipCpuDeviceId for host).
//  - stream: [IN] Stream for asynchronous prefetch.
//
// Returns:
//  - hipSuccess: Prefetch initiated successfully (or ignored).
//  - hipErrorInvalidValue: Invalid pointer, size, or stream.
//  - hipErrorInvalidDevice: Invalid device ID.
//  - hipErrorNotSupported: Prefetch not supported on this system.
//
// Synchronization: This operation is asynchronous.
//
// Prefetch behavior:
// - Migrates pages to specified device before access.
// - Reduces page fault latency during kernel execution.
// - Operation is enqueued in the specified stream.
// - Overlaps with other stream operations.
//
// Performance benefits:
// - Eliminates page faults during kernel execution.
// - Enables overlap of data migration with computation.
// - Critical for managed memory performance.
//
// Memory requirements:
// - Only applies to hipMallocManaged allocations.
// - Pages must be resident in system memory.
// - Prefetch may be ignored if pages already on device.
//
// Stream ordering:
// - Prefetch completes before subsequent operations in stream.
// - Use events or stream synchronization to ensure completion.
// - Can prefetch to different devices in different streams.
//
// Multi-GPU patterns:
// - Prefetch to device before kernel launch.
// - Prefetch to hipCpuDeviceId for host access.
// - Pipeline prefetches across multiple devices.
//
// Warning: Prefetching large amounts may cause memory pressure.
// Monitor available device memory.
//
// See also: hipMallocManaged, hipMemAdvise, hipStreamSynchronize,
//           hipMemRangeGetAttribute.
HIPAPI hipError_t hipMemPrefetchAsync(const void* dev_ptr, size_t count,
                                      int device, hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!dev_ptr || count == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  hipError_t result =
      iree_hip_validate_managed_location(device, /*allow_cpu=*/true);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  result = iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  if (iree_hip_stream_capture_status(resolved_stream.stream) !=
      IREE_HAL_STREAMING_CAPTURE_STATUS_NONE) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
  }

  result = iree_hip_managed_record_prefetch(resolved_stream.context, dev_ptr,
                                            count, device);
  iree_hip_resolved_stream_release(&resolved_stream);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipMemPrefetchAsync_v2(const void* dev_ptr, size_t count,
                                         hipMemLocation location,
                                         unsigned int flags,
                                         hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!dev_ptr || count == 0 || flags != 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  int device = hipInvalidDeviceId;
  hipError_t result = iree_hip_managed_location_to_device(location, &device);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  result = iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  if (iree_hip_stream_capture_status(resolved_stream.stream) !=
      IREE_HAL_STREAMING_CAPTURE_STATUS_NONE) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
  }

  result = iree_hip_managed_record_prefetch(resolved_stream.context, dev_ptr,
                                            count, device);
  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

static hipError_t iree_hip_prefetch_batch_location_for_operation(
    size_t operation, const hipMemLocation* prefetch_locs,
    const size_t* prefetch_loc_idxs, size_t num_prefetch_locs,
    hipMemLocation* out_location) {
  IREE_ASSERT_ARGUMENT(prefetch_locs);
  IREE_ASSERT_ARGUMENT(prefetch_loc_idxs);
  IREE_ASSERT_ARGUMENT(out_location);

  size_t location_index = 0;
  for (size_t i = 1; i < num_prefetch_locs; ++i) {
    if (prefetch_loc_idxs[i] > operation) {
      break;
    }
    location_index = i;
  }
  *out_location = prefetch_locs[location_index];
  return hipSuccess;
}

HIPAPI hipError_t hipMemPrefetchBatchAsync(
    void** dev_ptrs, size_t* sizes, size_t count, hipMemLocation* prefetch_locs,
    size_t* prefetch_loc_idxs, size_t num_prefetch_locs,
    unsigned long long flags, hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!dev_ptrs || !sizes || !prefetch_locs || !prefetch_loc_idxs ||
      count == 0 || num_prefetch_locs == 0 || num_prefetch_locs > count ||
      flags != 0 || !stream) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  if (prefetch_loc_idxs[0] != 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  for (size_t i = 1; i < num_prefetch_locs; ++i) {
    if (prefetch_loc_idxs[i] <= prefetch_loc_idxs[i - 1] ||
        prefetch_loc_idxs[i] >= count) {
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(hipErrorInvalidValue);
    }
  }

  int ignored_device = hipInvalidDeviceId;
  for (size_t i = 0; i < num_prefetch_locs; ++i) {
    hipError_t result =
        iree_hip_managed_location_to_device(prefetch_locs[i], &ignored_device);
    if (result != hipSuccess) {
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(result);
    }
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  if (iree_hip_stream_capture_status(resolved_stream.stream) !=
      IREE_HAL_STREAMING_CAPTURE_STATUS_NONE) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
  }

  for (size_t i = 0; i < count; ++i) {
    if (!dev_ptrs[i] || sizes[i] == 0) {
      iree_hip_resolved_stream_release(&resolved_stream);
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(hipErrorInvalidValue);
    }

    hipMemLocation location;
    result = iree_hip_prefetch_batch_location_for_operation(
        i, prefetch_locs, prefetch_loc_idxs, num_prefetch_locs, &location);
    if (result != hipSuccess) {
      iree_hip_resolved_stream_release(&resolved_stream);
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(result);
    }
    int device = hipInvalidDeviceId;
    result = iree_hip_managed_location_to_device(location, &device);
    if (result != hipSuccess) {
      iree_hip_resolved_stream_release(&resolved_stream);
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(result);
    }
    result = iree_hip_managed_record_prefetch(resolved_stream.context,
                                              dev_ptrs[i], sizes[i], device);
    if (result != hipSuccess) {
      iree_hip_resolved_stream_release(&resolved_stream);
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(result);
    }
  }

  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

typedef enum iree_hip_pointer_metadata_kind_e {
  IREE_HIP_POINTER_METADATA_INVALID = 0,
  IREE_HIP_POINTER_METADATA_BUFFER,
  IREE_HIP_POINTER_METADATA_ARRAY,
  IREE_HIP_POINTER_METADATA_STATIC_MANAGED,
  IREE_HIP_POINTER_METADATA_UNREGISTERED_HOST,
} iree_hip_pointer_metadata_kind_t;

typedef struct iree_hip_pointer_metadata_t {
  // Kind of pointer metadata represented by this value.
  iree_hip_pointer_metadata_kind_t kind;
  // HIP memory type reported for the pointer.
  hipMemoryType memory_type;
  // Owner context retained while |buffer_ref| is used.
  iree_hal_streaming_context_t* owner_context;
  // Streaming buffer reference when |kind| is BUFFER.
  iree_hal_streaming_buffer_ref_t buffer_ref;
  // Array metadata when |kind| is ARRAY.
  struct hipArray_st* array;
  // Registered symbol size when |kind| is STATIC_MANAGED.
  size_t symbol_size;
} iree_hip_pointer_metadata_t;

static hipMemoryType iree_hip_memory_type_for_buffer(
    const iree_hal_streaming_buffer_t* buffer) {
  if (buffer->memory_kind == IREE_HAL_STREAMING_MEMORY_KIND_MANAGED) {
    return hipMemoryTypeManaged;
  }
  return buffer->memory_kind == IREE_HAL_STREAMING_MEMORY_KIND_HOST
             ? hipMemoryTypeHost
             : hipMemoryTypeDevice;
}

static bool iree_hip_pointer_is_cpu_mapped(const void* ptr) {
#ifdef __linux__
  if (!ptr) {
    return false;
  }
  const long page_size = sysconf(_SC_PAGESIZE);
  if (page_size <= 0) {
    return false;
  }
  const uintptr_t address = (uintptr_t)ptr;
  const uintptr_t page_address = address - (address % (uintptr_t)page_size);
  unsigned char residency = 0;
  errno = 0;
  return mincore((void*)page_address, 1, &residency) == 0;
#else
  (void)ptr;
  return false;
#endif
}

static bool iree_hip_pointer_is_registered_managed_variable(const void* ptr,
                                                            size_t* out_size) {
  if (out_size) {
    *out_size = 0;
  }
  iree_hal_streaming_global_symbol_registry_t* registry =
      iree_hal_streaming_global_symbol_registry();
  if (!registry) {
    return false;
  }
  iree_hal_streaming_symbol_type_t symbol_type =
      IREE_HAL_STREAMING_SYMBOL_TYPE_UNDEFINED;
  size_t symbol_size = 0;
  if (!iree_hal_streaming_global_symbol_registry_query_variable(
          registry, (void*)ptr, &symbol_type, &symbol_size)) {
    return false;
  }
  if (symbol_type != IREE_HAL_STREAMING_SYMBOL_TYPE_DATA) {
    return false;
  }
  if (out_size) {
    *out_size = symbol_size;
  }
  return true;
}

static hipError_t iree_hip_query_pointer_metadata(
    iree_hal_streaming_context_t* context, const void* ptr,
    iree_hip_pointer_metadata_t* out_metadata) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT_ARGUMENT(ptr);
  IREE_ASSERT_ARGUMENT(out_metadata);
  memset(out_metadata, 0, sizeof(*out_metadata));
  out_metadata->kind = IREE_HIP_POINTER_METADATA_INVALID;

  hipError_t lookup_result = iree_hip_lookup_streaming_range_with_owner(
      context, ptr, 1, &out_metadata->owner_context, &out_metadata->buffer_ref);
  if (lookup_result == hipSuccess) {
    out_metadata->kind = IREE_HIP_POINTER_METADATA_BUFFER;
    out_metadata->memory_type =
        iree_hip_memory_type_for_buffer(out_metadata->buffer_ref.buffer);
    return hipSuccess;
  }

  if (iree_hip_array_registry_lookup((hipArray_const_t)ptr,
                                     &out_metadata->array)) {
    out_metadata->kind = IREE_HIP_POINTER_METADATA_ARRAY;
    out_metadata->memory_type = hipMemoryTypeArray;
    return hipSuccess;
  }

  if (iree_hip_pointer_is_registered_managed_variable(
          ptr, &out_metadata->symbol_size)) {
    out_metadata->kind = IREE_HIP_POINTER_METADATA_STATIC_MANAGED;
    out_metadata->memory_type = hipMemoryTypeManaged;
    return hipSuccess;
  }

  if (iree_hip_pointer_is_cpu_mapped(ptr)) {
    out_metadata->kind = IREE_HIP_POINTER_METADATA_UNREGISTERED_HOST;
    out_metadata->memory_type = hipMemoryTypeUnregistered;
    return hipSuccess;
  }

  return hipErrorInvalidValue;
}

static void iree_hip_pointer_metadata_release(
    iree_hip_pointer_metadata_t* metadata) {
  if (!metadata) {
    return;
  }
  iree_hal_streaming_context_release(metadata->owner_context);
  iree_hip_array_release(metadata->array);
  memset(metadata, 0, sizeof(*metadata));
}

// Queries a single attribute of a pointer.
//
// Parameters:
//  - data: [OUT] Pointer to receive the attribute value.
//  - attribute: [IN] Attribute to query (hipPointer_attribute_t enum).
//  - ptr: [IN] Pointer to query.
//
// Returns:
//  - hipSuccess: Attribute queried successfully.
//  - hipErrorInvalidValue: data is NULL or invalid attribute.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorInvalidMemoryHandle: Pointer not recognized.
//
// Synchronization: This operation is synchronous and immediate.
//
// Available attributes:
// - HIP_POINTER_ATTRIBUTE_CONTEXT: Context that owns the memory.
// - HIP_POINTER_ATTRIBUTE_MEMORY_TYPE: Type of memory.
// - HIP_POINTER_ATTRIBUTE_DEVICE_POINTER: Device pointer value.
// - HIP_POINTER_ATTRIBUTE_HOST_POINTER: Host pointer value.
// - HIP_POINTER_ATTRIBUTE_P2P_TOKENS: P2P tokens for IPC.
// - HIP_POINTER_ATTRIBUTE_SYNC_MEMOPS: Synchronous mem ops flag.
// - HIP_POINTER_ATTRIBUTE_BUFFER_ID: Unique buffer identifier.
// - HIP_POINTER_ATTRIBUTE_IS_MANAGED: Is managed memory.
// - HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL: Device ordinal.
// - HIP_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES: Allowed export types.
// - HIP_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE: RDMA capable.
// - HIP_POINTER_ATTRIBUTE_ACCESS_FLAGS: Access permissions.
// - HIP_POINTER_ATTRIBUTE_MEMPOOL_HANDLE: Memory pool handle.
//
// Memory types:
// - Device memory: Allocated with hipMalloc.
// - Host memory: Allocated with hipHostMalloc or registered.
// - Managed memory: Allocated with hipMallocManaged.
// - Unregistered: Regular system memory.
//
// Usage patterns:
// - Determine memory type before operations.
// - Check if pointer is valid device memory.
// - Get device association for multi-GPU.
//
// Multi-GPU: Returns device-specific information for the pointer.
//
// See also: hipPointerGetAttributes, hipPointerSetAttribute,
//           hipMemGetInfo.
HIPAPI hipError_t hipPointerGetAttribute(void* data,
                                         hipPointer_attribute_t attribute,
                                         hipDeviceptr_t ptr) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!data) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!ptr) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Get the current context.
  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  if (attribute == HIP_POINTER_ATTRIBUTE_MEMORY_TYPE ||
      attribute == HIP_POINTER_ATTRIBUTE_RANGE_SIZE) {
    iree_hip_pointer_metadata_t metadata;
    hipError_t metadata_result =
        iree_hip_query_pointer_metadata(context, ptr, &metadata);
    if (metadata_result != hipSuccess) {
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(metadata_result);
    }
    if (attribute == HIP_POINTER_ATTRIBUTE_MEMORY_TYPE) {
      *(hipMemoryType*)data = metadata.memory_type;
    } else {
      switch (metadata.kind) {
        case IREE_HIP_POINTER_METADATA_BUFFER:
          *(size_t*)data = metadata.buffer_ref.buffer->logical_size;
          break;
        case IREE_HIP_POINTER_METADATA_ARRAY:
          *(size_t*)data = metadata.array ? metadata.array->allocation_size : 0;
          break;
        case IREE_HIP_POINTER_METADATA_STATIC_MANAGED:
          *(size_t*)data = metadata.symbol_size;
          break;
        case IREE_HIP_POINTER_METADATA_UNREGISTERED_HOST:
        case IREE_HIP_POINTER_METADATA_INVALID:
        default:
          iree_hip_pointer_metadata_release(&metadata);
          IREE_TRACE_ZONE_END(z0);
          HIP_RETURN_ERROR(hipErrorInvalidValue);
      }
    }
    iree_hip_pointer_metadata_release(&metadata);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }

  iree_hal_streaming_context_t* owner_context = NULL;
  iree_hal_streaming_buffer_ref_t buffer_ref;
  hipError_t lookup_result = iree_hip_lookup_streaming_range_with_owner(
      context, (const void*)ptr, 1, &owner_context, &buffer_ref);
  if (lookup_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(lookup_result);
  }

  hipError_t result = hipSuccess;

  switch (attribute) {
    case HIP_POINTER_ATTRIBUTE_CONTEXT: {
      // Return the context handle.
      *(hipCtx_t*)data = (hipCtx_t)buffer_ref.buffer->context;
      break;
    }
    case HIP_POINTER_ATTRIBUTE_DEVICE_POINTER: {
      // Return the device pointer.
      *(hipDeviceptr_t*)data =
          (hipDeviceptr_t)((iree_device_size_t)buffer_ref.buffer->device_ptr +
                           buffer_ref.offset);
      break;
    }
    case HIP_POINTER_ATTRIBUTE_HOST_POINTER: {
      if (!buffer_ref.buffer->host_ptr) {
        result = hipErrorInvalidValue;
        break;
      }
      *(void**)data = (void*)((iree_host_size_t)buffer_ref.buffer->host_ptr +
                              buffer_ref.offset);
      break;
    }
    case HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL: {
      // Return the device ordinal.
      *(int*)data = (int)buffer_ref.buffer->context->device_ordinal;
      break;
    }
    case HIP_POINTER_ATTRIBUTE_IS_MANAGED: {
      *(unsigned int*)data = buffer_ref.buffer->memory_kind ==
                             IREE_HAL_STREAMING_MEMORY_KIND_MANAGED;
      break;
    }
    case HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR: {
      // Return the base address of the allocation.
      if (buffer_ref.buffer->memory_kind !=
              IREE_HAL_STREAMING_MEMORY_KIND_DEVICE &&
          buffer_ref.buffer->host_ptr) {
        *(hipDeviceptr_t*)data = (hipDeviceptr_t)buffer_ref.buffer->host_ptr;
      } else {
        *(hipDeviceptr_t*)data = (hipDeviceptr_t)buffer_ref.buffer->device_ptr;
      }
      break;
    }
    case HIP_POINTER_ATTRIBUTE_RANGE_SIZE: {
      // Return the size of the allocation.
      *(size_t*)data = buffer_ref.buffer->logical_size;
      break;
    }
    case HIP_POINTER_ATTRIBUTE_MAPPED: {
      // This attribute describes whether the allocation has a runtime-visible
      // device mapping, not whether it also has a host alias.
      *(unsigned int*)data = 1;
      break;
    }
    case HIP_POINTER_ATTRIBUTE_SYNC_MEMOPS: {
      // Synchronous memory operations flag.
      *(unsigned int*)data = 1;  // Default to synchronous.
      break;
    }
    case HIP_POINTER_ATTRIBUTE_BUFFER_ID: {
      // Return a unique buffer ID (use pointer as ID).
      *(unsigned long long*)data = (unsigned long long)buffer_ref.buffer;
      break;
    }
    case HIP_POINTER_ATTRIBUTE_P2P_TOKENS:
    case HIP_POINTER_ATTRIBUTE_ACCESS_FLAGS:
    case HIP_POINTER_ATTRIBUTE_IS_LEGACY_HIP_IPC_CAPABLE:
    case HIP_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES:
    case HIP_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE:
    case HIP_POINTER_ATTRIBUTE_MEMPOOL_HANDLE:
      // These attributes are not supported yet.
      result = hipErrorNotSupported;
      break;
    default:
      result = hipErrorInvalidValue;
      break;
  }

  iree_hal_streaming_context_release(owner_context);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Sets an attribute of a pointer.
//
// Parameters:
//  - value: [IN] Pointer to the new attribute value.
//  - attribute: [IN] Attribute to set (hipPointer_attribute_t enum).
//  - ptr: [IN] Pointer to modify.
//
// Returns:
//  - hipSuccess: Attribute set successfully.
//  - hipErrorInvalidValue: value is NULL or invalid attribute.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorInvalidMemoryHandle: Pointer not recognized.
//  - hipErrorNotSupported: Attribute cannot be modified.
//
// Synchronization: This operation is synchronous.
//
// Settable attributes:
// - HIP_POINTER_ATTRIBUTE_SYNC_MEMOPS: Enable synchronous operations.
// - HIP_POINTER_ATTRIBUTE_ACCESS_FLAGS: Set access permissions.
// - Limited subset of attributes are modifiable.
//
// Sync memory operations:
// - When enabled, memory operations complete synchronously.
// - Affects hipMemcpy behavior with this pointer.
// - Default is typically asynchronous for device memory.
//
// Access flags:
// - Control read/write permissions.
// - May affect memory protection and caching.
// - Platform and device specific.
//
// Restrictions:
// - Most attributes are read-only.
// - Changes may not take effect immediately.
// - Some attributes require specific hardware support.
//
// Usage patterns:
// - Configure memory behavior for specific use cases.
// - Optimize memory access patterns.
// - Control synchronization behavior.
//
// Multi-GPU: Attributes are set per pointer, affecting all
// devices that access the memory.
//
// Warning: Changing attributes may affect performance or
// correctness of concurrent operations.
//
// See also: hipPointerGetAttribute, hipPointerGetAttributes,
//           hipMemcpyAsync.
HIPAPI hipError_t hipPointerSetAttribute(const void* value,
                                         hipPointer_attribute_t attribute,
                                         hipDeviceptr_t ptr) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!value) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Get the current context.
  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  // Look up buffer from pointer.
  iree_hal_streaming_buffer_ref_t buffer_ref;
  iree_status_t status = iree_hal_streaming_memory_lookup(
      context, (iree_hal_streaming_deviceptr_t)(uintptr_t)ptr, &buffer_ref);

  // If lookup fails, the pointer might not be a valid allocation.
  if (!iree_status_is_ok(status)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(
        iree_status_to_fixed_hip_result(status, hipErrorInvalidDevicePointer));
  }

  hipError_t result = hipSuccess;
  switch (attribute) {
    case HIP_POINTER_ATTRIBUTE_SYNC_MEMOPS: {
      // Set synchronous memory operations flag.
      // Note: We accept the value but don't store it since all our operations
      // are currently synchronous by default.
      unsigned int sync_value = *(const unsigned int*)value;
      (void)sync_value;  // Suppress unused variable warning.
      break;
    }
    case HIP_POINTER_ATTRIBUTE_CONTEXT:
    case HIP_POINTER_ATTRIBUTE_MEMORY_TYPE:
    case HIP_POINTER_ATTRIBUTE_DEVICE_POINTER:
    case HIP_POINTER_ATTRIBUTE_HOST_POINTER:
    case HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL:
    case HIP_POINTER_ATTRIBUTE_IS_MANAGED:
    case HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR:
    case HIP_POINTER_ATTRIBUTE_RANGE_SIZE:
    case HIP_POINTER_ATTRIBUTE_MAPPED:
    case HIP_POINTER_ATTRIBUTE_BUFFER_ID:
    case HIP_POINTER_ATTRIBUTE_P2P_TOKENS:
    case HIP_POINTER_ATTRIBUTE_ACCESS_FLAGS:
    case HIP_POINTER_ATTRIBUTE_IS_LEGACY_HIP_IPC_CAPABLE:
    case HIP_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES:
    case HIP_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE:
    case HIP_POINTER_ATTRIBUTE_MEMPOOL_HANDLE:
      // These attributes are read-only and cannot be set.
      result = hipErrorNotSupported;
      break;
    default:
      result = hipErrorInvalidValue;
      break;
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Queries multiple attributes of a pointer in one call.
//
// Parameters:
//  - numAttributes: [IN] Number of attributes to query.
//  - attributes: [IN] Array of attributes to query.
//  - data: [IN/OUT] Array of pointers to receive attribute values.
//  - ptr: [IN] Pointer to query.
//
// Returns:
//  - hipSuccess: All attributes queried successfully.
//  - hipErrorInvalidValue: Invalid parameters or numAttributes is 0.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorInvalidMemoryHandle: Pointer not recognized.
//
// Synchronization: This operation is synchronous and immediate.
//
// Batch query behavior:
// - More efficient than multiple hipPointerGetAttribute calls.
// - Each data[i] receives value for attributes[i].
// - All attributes queried even if some fail.
// - Returns first error encountered, but continues.
//
// Data array setup:
// - Each data[i] must point to appropriate type for attribute.
// - Size depends on attribute (int*, void**, size_t*, etc.).
// - Caller must allocate storage before call.
//
// Example usage:
// ```c
// hipPointer_attribute_t attrs[] = {
//     HIP_POINTER_ATTRIBUTE_MEMORY_TYPE,
//     HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL
// };
// hipMemoryType memType;
// int device;
// void* data[] = {&memType, &device};
// hipPointerGetAttributes(2, attrs, data, ptr);
// ```
//
// Error handling:
// - If any attribute fails, that data element is undefined.
// - Check return value before using results.
// - Some attributes may not be supported for all pointers.
//
// Multi-GPU: Returns device-specific information for each attribute.
//
// See also: hipPointerGetAttribute, hipPointerSetAttribute,
//           hipMemGetInfo.
HIPAPI hipError_t hipDrvPointerGetAttributes(unsigned int numAttributes,
                                             hipPointer_attribute_t* attributes,
                                             void** data, const void* ptr) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!attributes || !data || numAttributes == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  // Query each attribute individually using hipPointerGetAttribute.
  hipError_t result = hipSuccess;
  for (unsigned int i = 0; i < numAttributes; i++) {
    hipError_t attr_result =
        hipPointerGetAttribute(data[i], attributes[i], (hipDeviceptr_t)ptr);
    if (attr_result != hipSuccess) {
      // Return the first error encountered.
      if (result == hipSuccess) {
        result = attr_result;
      }
      // Continue to try other attributes even if one fails.
    }
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Queries pointer attributes (runtime API).
//
// Parameters:
//  - attributes: [OUT] Structure to receive pointer attributes.
//  - ptr: [IN] Pointer to query.
//
// Returns:
//  - hipSuccess: Attributes queried successfully.
//  - hipErrorInvalidValue: Null attributes pointer.
//  - hipErrorInvalidDevice: Pointer not found in any device context.
//
// The attributes structure includes:
//  - type: Memory type (host, device, managed, unified).
//  - device: Device ordinal where memory resides.
//  - devicePointer: Device pointer (same as ptr for device memory).
//  - hostPointer: Host pointer (if available).
//  - isManaged: Whether memory is managed (unified memory).
//  - allocationFlags: Flags used during allocation.
//
// See also: hipPointerGetAttribute, hipMalloc, hipHostMalloc.
HIPAPI hipError_t hipPointerGetAttributes(hipPointerAttribute_t* attributes,
                                          const void* ptr) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!attributes) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Get the context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }
  if (!ptr) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Initialize with defaults.
  memset(attributes, 0, sizeof(*attributes));

  iree_hip_pointer_metadata_t metadata;
  hipError_t metadata_result =
      iree_hip_query_pointer_metadata(context, ptr, &metadata);
  if (metadata_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(metadata_result);
  }

  attributes->type = metadata.memory_type;
  switch (metadata.kind) {
    case IREE_HIP_POINTER_METADATA_BUFFER: {
      iree_hal_streaming_buffer_ref_t buffer_ref = metadata.buffer_ref;
      if (buffer_ref.buffer->host_ptr) {
        attributes->hostPointer =
            (void*)((iree_host_size_t)buffer_ref.buffer->host_ptr +
                    buffer_ref.offset);
      }
      attributes->devicePointer =
          (void*)((iree_device_size_t)buffer_ref.buffer->device_ptr +
                  buffer_ref.offset);
      attributes->device = (int)buffer_ref.buffer->context->device_ordinal;
      attributes->isManaged = buffer_ref.buffer->memory_kind ==
                              IREE_HAL_STREAMING_MEMORY_KIND_MANAGED;
      attributes->allocationFlags =
          (unsigned int)buffer_ref.buffer->host_register_flags;
      break;
    }
    case IREE_HIP_POINTER_METADATA_ARRAY:
      attributes->device = metadata.array && metadata.array->context
                               ? (int)metadata.array->context->device_ordinal
                               : (int)context->device_ordinal;
      attributes->devicePointer =
          metadata.array ? (void*)metadata.array->device_ptr : NULL;
      attributes->allocationFlags = metadata.array ? metadata.array->flags : 0;
      break;
    case IREE_HIP_POINTER_METADATA_STATIC_MANAGED:
      attributes->device = (int)context->device_ordinal;
      attributes->devicePointer = (void*)ptr;
      attributes->hostPointer = (void*)ptr;
      attributes->isManaged = 1;
      break;
    case IREE_HIP_POINTER_METADATA_UNREGISTERED_HOST:
      attributes->device = (int)context->device_ordinal;
      break;
    case IREE_HIP_POINTER_METADATA_INVALID:
    default:
      iree_hip_pointer_metadata_release(&metadata);
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hip_pointer_metadata_release(&metadata);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Queries an attribute of a memory range.
//
// Parameters:
//  - data: [OUT] Buffer to receive attribute values.
//  - data_size: [IN] Size of the data buffer in bytes.
//  - attribute: [IN] Attribute to query (hipMemRangeAttribute enum).
//  - dev_ptr: [IN] Start of memory range to query.
//  - count: [IN] Size of memory range in bytes.
//
// Returns:
//  - hipSuccess: Attribute queried successfully.
//  - hipErrorInvalidValue: Invalid parameters or buffer too small.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorNotSupported: Attribute not supported.
//
// Synchronization: This operation is synchronous and immediate.
//
// Available attributes:
// - hipMemRangeAttributeReadMostly: Pages are read-mostly.
// - hipMemRangeAttributePreferredLocation: Preferred location.
// - hipMemRangeAttributeAccessedBy: Devices with access.
// - hipMemRangeAttributeLastPrefetchLocation: Last prefetch location.
//
// Attribute data formats:
// - ReadMostly: int (0 or 1).
// - PreferredLocation: int (device ID or hipCpuDeviceId).
// - AccessedBy: Array of int (device IDs).
// - LastPrefetchLocation: int (device ID).
//
// Memory range behavior:
// - Range can span multiple pages.
// - Attributes may vary across pages.
// - Returns aggregate or first value depending on attribute.
//
// Managed memory specific:
// - Most attributes only apply to hipMallocManaged memory.
// - Regular allocations return default values.
// - Use to verify memory migration and access patterns.
//
// Performance analysis:
// - Check where pages are currently resident.
// - Verify prefetch and migration effectiveness.
// - Understand access patterns across devices.
//
// Multi-GPU: Attributes reflect multi-device state and
// can show which devices have access.
//
// See also: hipMemRangeGetAttributes, hipMemAdvise,
//           hipMemPrefetchAsync.
HIPAPI hipError_t hipMemRangeGetAttribute(void* data, size_t data_size,
                                          hipMemRangeAttribute attribute,
                                          const void* dev_ptr, size_t count) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!data || data_size == 0 || !dev_ptr || count == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Get the current context.
  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_context_t* owner_context = NULL;
  iree_hal_streaming_buffer_ref_t buffer_ref;
  hipError_t lookup_result = iree_hip_lookup_advisable_range(
      context, dev_ptr, count, &owner_context, &buffer_ref);
  if (lookup_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(lookup_result);
  }

  iree_host_size_t first_page = 0;
  iree_host_size_t page_count = 0;
  if (!iree_hip_managed_memory_page_range(
          &buffer_ref, (iree_device_size_t)count, &first_page, &page_count)) {
    iree_hal_streaming_context_release(owner_context);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Map the attribute and return the appropriate value.
  hipError_t result = hipSuccess;
  switch (attribute) {
    case hipMemRangeAttributeReadMostly:
      // Return 1 if all pages have read-duplication enabled.
      if (data_size != sizeof(int)) {
        result = hipErrorInvalidValue;
      } else {
        *(int*)data = iree_hip_managed_all_pages_read_mostly(
                          buffer_ref.buffer->managed_read_mostly_pages,
                          first_page, page_count)
                          ? 1
                          : 0;
      }
      break;

    case hipMemRangeAttributePreferredLocation:
      // Return the preferred device ID or hipCpuDeviceId (-1).
      if (data_size != sizeof(int)) {
        result = hipErrorInvalidValue;
      } else {
        *(int*)data = iree_hip_managed_uniform_location(
            buffer_ref.buffer->managed_preferred_locations, first_page,
            page_count);
      }
      break;

    case hipMemRangeAttributeAccessedBy:
      if (data_size == 0 || data_size % sizeof(int) != 0) {
        result = hipErrorInvalidValue;
      } else {
        const iree_host_size_t device_count =
            (iree_host_size_t)(data_size / sizeof(int));
        uint64_t mask = iree_hip_managed_common_accessed_by_mask(
            buffer_ref.buffer->managed_accessed_by_device_masks, first_page,
            page_count);
        iree_hip_managed_fill_accessed_by(mask, (int*)data, device_count);
      }
      break;

    case hipMemRangeAttributeLastPrefetchLocation:
      // Return the last prefetch location.
      if (data_size != sizeof(int)) {
        result = hipErrorInvalidValue;
      } else {
        *(int*)data = iree_hip_managed_uniform_location(
            buffer_ref.buffer->managed_last_prefetch_locations, first_page,
            page_count);
      }
      break;

    case hipMemRangeAttributeCoherencyMode:
      if (data_size != sizeof(int)) {
        result = hipErrorInvalidValue;
      } else {
        *(int*)data = iree_hip_managed_uniform_coherency_mode(
            buffer_ref.buffer->managed_coherency_modes, first_page, page_count);
      }
      break;

    default:
      result = hipErrorInvalidValue;
      break;
  }

  iree_hal_streaming_context_release(owner_context);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Queries multiple attributes of a memory range in one call.
//
// Parameters:
//  - data: [OUT] Array of buffers to receive attribute values.
//  - data_sizes: [IN] Array of buffer sizes in bytes.
//  - attributes: [IN] Array of attributes to query.
//  - num_attributes: [IN] Number of attributes to query.
//  - dev_ptr: [IN] Start of memory range to query.
//  - count: [IN] Size of memory range in bytes.
//
// Returns:
//  - hipSuccess: All attributes queried successfully.
//  - hipErrorInvalidValue: Invalid parameters or num_attributes is 0.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorNotSupported: One or more attributes not supported.
//
// Synchronization: This operation is synchronous and immediate.
//
// Batch query behavior:
// - More efficient than multiple hipMemRangeGetAttribute calls.
// - Each data[i] receives value for attributes[i].
// - data_sizes[i] must be large enough for attribute data.
// - All attributes queried even if some fail.
//
// Example usage:
// ```c
// hipMemRangeAttribute attrs[] = {
//     hipMemRangeAttributeReadMostly,
//     hipMemRangeAttributePreferredLocation
// };
// int readMostly, preferredLoc;
// void* data[] = {&readMostly, &preferredLoc};
// size_t sizes[] = {sizeof(int), sizeof(int)};
// hipMemRangeGetAttributes(data, sizes, attrs, 2, ptr, size);
// ```
//
// Error handling:
// - If any attribute fails, that data element is undefined.
// - Returns first error encountered but continues.
// - Check return value before using results.
//
// Multi-GPU: Attributes reflect state across all devices
// that have access to the memory range.
//
// See also: hipMemRangeGetAttribute, hipMemAdvise,
//           hipPointerGetAttributes.
HIPAPI hipError_t hipMemRangeGetAttributes(void** data, size_t* data_sizes,
                                           hipMemRangeAttribute* attributes,
                                           size_t num_attributes,
                                           const void* dev_ptr, size_t count) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!data || !data_sizes || !attributes || num_attributes == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Query each attribute individually using hipMemRangeGetAttribute.
  hipError_t result = hipSuccess;
  for (size_t i = 0; i < num_attributes; i++) {
    hipError_t attr_result = hipMemRangeGetAttribute(
        data[i], data_sizes[i], attributes[i], dev_ptr, count);
    if (attr_result != hipSuccess) {
      // Return the first error encountered.
      if (result == hipSuccess) {
        result = attr_result;
      }
      // Continue to try other attributes even if one fails.
    }
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

//===----------------------------------------------------------------------===//
// HIP graphs
//===----------------------------------------------------------------------===//

// Creates an empty task graph.
//
// Parameters:
//  - pGraph: [OUT] Pointer to receive the created graph handle.
//  - flags: [IN] Graph creation flags (must be 0).
//
// Returns:
//  - hipSuccess: Graph created successfully.
//  - hipErrorInvalidValue: pGraph is NULL or flags is non-zero.
//  - hipErrorMemoryAllocation: Insufficient memory.
//  - hipErrorNotSupported: Graphs not supported on this device.
//
// Synchronization: This operation is synchronous.
//
// Graph concepts:
// - Directed acyclic graph (DAG) of GPU operations.
// - Nodes represent kernels, memcpy, memset, or host callbacks.
// - Edges represent dependencies between operations.
// - Captured once, launched multiple times.
//
// Graph benefits:
// - Reduced launch overhead for repeated workloads.
// - Optimized scheduling and resource allocation.
// - Better GPU utilization through known dependencies.
// - Enables whole-graph optimizations.
//
// Graph workflow:
// 1. Create empty graph with hipGraphCreate.
// 2. Add nodes with hipGraphAdd* functions.
// 3. Define dependencies between nodes.
// 4. Instantiate to create executable with hipGraphInstantiate.
// 5. Launch executable multiple times with hipGraphLaunch.
// 6. Destroy graph and executable when done.
//
//===----------------------------------------------------------------------===//
// User Objects
//===----------------------------------------------------------------------===//

struct hipUserObject {
  // References held by the live-handle registry, graphs, and active API calls.
  // This count protects the control block but is not its public reference
  // count.
  iree_atomic_int32_t handle_reference_count;
  // Next live user-object handle in the process registry.
  struct hipUserObject* next_live_object;
  // Protects reference count changes from user and graph-owner threads.
  iree_slim_mutex_t mutex;
  // Current retained reference count.
  uint64_t ref_count;
  // Number of graph records that still reference this control block.
  uint64_t graph_association_count;
  // Whether the user payload destructor has been invoked.
  bool destructor_called;
  // User pointer passed to the destructor callback.
  void* ptr;
  // Destructor callback invoked when the retained count reaches zero.
  hipHostFn_t destroy;
  // Allocator used for this handle.
  iree_allocator_t host_allocator;
};

static iree_once_flag iree_hip_user_object_registry_mutex_once =
    IREE_ONCE_FLAG_INIT;
static iree_slim_mutex_t iree_hip_user_object_registry_mutex;
static hipUserObject_t iree_hip_user_object_registry_head = NULL;

static void iree_hip_user_object_registry_mutex_initialize(void) {
  iree_slim_mutex_initialize(&iree_hip_user_object_registry_mutex);
}

static void iree_hip_user_object_registry_lock(void) {
  iree_call_once(&iree_hip_user_object_registry_mutex_once,
                 iree_hip_user_object_registry_mutex_initialize);
  iree_slim_mutex_lock(&iree_hip_user_object_registry_mutex);
}

static void iree_hip_user_object_handle_release(hipUserObject_t user_object) {
  if (user_object && iree_atomic_fetch_sub(&user_object->handle_reference_count,
                                           1, iree_memory_order_acq_rel) == 1) {
    iree_slim_mutex_deinitialize(&user_object->mutex);
    iree_allocator_free(user_object->host_allocator, user_object);
  }
}

static void iree_hip_user_object_registry_insert(hipUserObject_t user_object) {
  iree_hip_user_object_registry_lock();
  user_object->next_live_object = iree_hip_user_object_registry_head;
  iree_hip_user_object_registry_head = user_object;
  iree_slim_mutex_unlock(&iree_hip_user_object_registry_mutex);
}

static bool iree_hip_user_object_registry_lookup_retain(
    hipUserObject_t object, hipUserObject_t* out_object) {
  if (out_object) {
    *out_object = NULL;
  }
  if (!object) {
    return false;
  }

  bool found = false;
  iree_hip_user_object_registry_lock();
  for (hipUserObject_t current = iree_hip_user_object_registry_head; current;
       current = current->next_live_object) {
    if (current == object) {
      iree_atomic_fetch_add(&current->handle_reference_count, 1,
                            iree_memory_order_relaxed);
      if (out_object) {
        *out_object = current;
      }
      found = true;
      break;
    }
  }
  iree_slim_mutex_unlock(&iree_hip_user_object_registry_mutex);
  return found;
}

static bool iree_hip_user_object_registry_remove(hipUserObject_t user_object) {
  bool removed = false;
  iree_hip_user_object_registry_lock();
  hipUserObject_t* current = &iree_hip_user_object_registry_head;
  while (*current) {
    if (*current == user_object) {
      *current = user_object->next_live_object;
      user_object->next_live_object = NULL;
      removed = true;
      break;
    }
    current = &(*current)->next_live_object;
  }
  iree_slim_mutex_unlock(&iree_hip_user_object_registry_mutex);
  if (removed) {
    iree_hip_user_object_handle_release(user_object);
  }
  return removed;
}

static hipError_t iree_hip_user_object_retain_refs_checked(
    hipUserObject_t user_object, uint64_t count) {
  if (!user_object || count == 0) {
    return hipErrorInvalidValue;
  }
  hipError_t result = hipSuccess;
  iree_slim_mutex_lock(&user_object->mutex);
  if (user_object->destructor_called) {
    // A completed user object cannot be resurrected.
  } else if (UINT64_MAX - user_object->ref_count < count) {
    result = hipErrorInvalidValue;
  } else {
    user_object->ref_count += count;
  }
  iree_slim_mutex_unlock(&user_object->mutex);
  return result;
}

static hipError_t iree_hip_user_object_check_ref_count(
    hipUserObject_t user_object, uint64_t count) {
  if (!user_object || count == 0) {
    return hipErrorInvalidValue;
  }
  hipError_t result = hipSuccess;
  iree_slim_mutex_lock(&user_object->mutex);
  if (!user_object->destructor_called && count > user_object->ref_count) {
    result = hipErrorInvalidValue;
  }
  iree_slim_mutex_unlock(&user_object->mutex);
  return result;
}

static iree_status_t iree_hip_user_object_retain_graph_refs(void* object,
                                                            uint64_t count) {
  hipUserObject_t user_object = (hipUserObject_t)object;
  if (!user_object || count == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT);
  }

  iree_status_t status = iree_ok_status();
  iree_slim_mutex_lock(&user_object->mutex);
  if (user_object->graph_association_count == UINT64_MAX ||
      (!user_object->destructor_called &&
       UINT64_MAX - user_object->ref_count < count)) {
    status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED);
  } else {
    ++user_object->graph_association_count;
    iree_atomic_fetch_add(&user_object->handle_reference_count, 1,
                          iree_memory_order_relaxed);
    if (!user_object->destructor_called) {
      user_object->ref_count += count;
    }
  }
  iree_slim_mutex_unlock(&user_object->mutex);
  return status;
}

static hipError_t iree_hip_user_object_add_graph_association(
    hipUserObject_t user_object) {
  if (!user_object) {
    return hipErrorInvalidValue;
  }
  hipError_t result = hipSuccess;
  iree_slim_mutex_lock(&user_object->mutex);
  if (user_object->graph_association_count == UINT64_MAX) {
    result = hipErrorInvalidValue;
  } else {
    ++user_object->graph_association_count;
    iree_atomic_fetch_add(&user_object->handle_reference_count, 1,
                          iree_memory_order_relaxed);
  }
  iree_slim_mutex_unlock(&user_object->mutex);
  return result;
}

static hipError_t iree_hip_user_object_release_refs_internal(
    hipUserObject_t user_object, uint64_t count,
    bool release_graph_association) {
  if (!user_object || count == 0) {
    return hipErrorInvalidValue;
  }

  bool should_destroy = false;
  void* ptr = NULL;
  hipHostFn_t destroy = NULL;
  hipError_t result = hipSuccess;
  iree_slim_mutex_lock(&user_object->mutex);
  if (release_graph_association && user_object->graph_association_count == 0) {
    result = hipErrorInvalidValue;
  } else if (!user_object->destructor_called &&
             count > user_object->ref_count) {
    result = hipErrorInvalidValue;
  } else {
    if (!user_object->destructor_called) {
      user_object->ref_count -= count;
      if (user_object->ref_count == 0) {
        user_object->destructor_called = true;
        should_destroy = true;
        ptr = user_object->ptr;
        destroy = user_object->destroy;
      }
    }
    if (release_graph_association) {
      --user_object->graph_association_count;
    }
  }
  iree_slim_mutex_unlock(&user_object->mutex);

  if (should_destroy) {
    // Remove the public handle before invoking user code so reentrant API calls
    // observe a completed object without dereferencing its control block.
    (void)iree_hip_user_object_registry_remove(user_object);
    destroy(ptr);
  }
  return result;
}

static hipError_t iree_hip_user_object_release_refs_checked(
    hipUserObject_t user_object, uint64_t count) {
  return iree_hip_user_object_release_refs_internal(
      user_object, count, /*release_graph_association=*/false);
}

static void iree_hip_user_object_release_graph_refs(void* object,
                                                    uint64_t count) {
  hipUserObject_t user_object = (hipUserObject_t)object;
  hipError_t result = iree_hip_user_object_release_refs_internal(
      user_object, count, /*release_graph_association=*/true);
  if (result == hipSuccess) {
    iree_hip_user_object_handle_release(user_object);
  }
}

static void iree_hip_user_object_release_refs(void* object, uint64_t count) {
  (void)iree_hip_user_object_release_refs_checked((hipUserObject_t)object,
                                                  count);
}

static hipError_t iree_hip_user_object_remove_graph_association(
    hipUserObject_t user_object, uint64_t count) {
  hipError_t result = iree_hip_user_object_release_refs_internal(
      user_object, count, /*release_graph_association=*/true);
  if (result == hipSuccess) {
    iree_hip_user_object_handle_release(user_object);
  }
  return result;
}

HIPAPI hipError_t hipUserObjectCreate(hipUserObject_t* object_out, void* ptr,
                                      hipHostFn_t destroy,
                                      unsigned int initialRefcount,
                                      unsigned int flags) {
  HIP_API_BEGIN();
  if (!object_out || !destroy || initialRefcount == 0 ||
      flags != hipUserObjectNoDestructorSync) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipUserObject_t object = NULL;
  iree_allocator_t host_allocator = iree_allocator_system();
  iree_status_t status =
      iree_allocator_malloc(host_allocator, sizeof(*object), (void**)&object);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    HIP_RETURN_ERROR(hipErrorOutOfMemory);
  }
  iree_slim_mutex_initialize(&object->mutex);
  iree_atomic_store(&object->handle_reference_count, 1,
                    iree_memory_order_relaxed);
  object->next_live_object = NULL;
  object->ref_count = initialRefcount;
  object->graph_association_count = 0;
  object->destructor_called = false;
  object->ptr = ptr;
  object->destroy = destroy;
  object->host_allocator = host_allocator;
  iree_hip_user_object_registry_insert(object);
  *object_out = object;
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipUserObjectRelease(hipUserObject_t object,
                                       unsigned int count) {
  HIP_API_BEGIN();
  if (!object || count == 0) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipUserObject_t retained_object = NULL;
  if (!iree_hip_user_object_registry_lookup_retain(object, &retained_object)) {
    HIP_RETURN_ERROR(hipSuccess);
  }
  hipError_t result =
      iree_hip_user_object_release_refs_checked(retained_object, count);
  iree_hip_user_object_handle_release(retained_object);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipUserObjectRetain(hipUserObject_t object,
                                      unsigned int count) {
  HIP_API_BEGIN();
  if (!object || count == 0) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipUserObject_t retained_object = NULL;
  if (!iree_hip_user_object_registry_lookup_retain(object, &retained_object)) {
    HIP_RETURN_ERROR(hipSuccess);
  }
  hipError_t result =
      iree_hip_user_object_retain_refs_checked(retained_object, count);
  iree_hip_user_object_handle_release(retained_object);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphRetainUserObject(hipGraph_t graph,
                                           hipUserObject_t object,
                                           unsigned int count,
                                           unsigned int flags) {
  HIP_API_BEGIN();
  if (!graph || !object || count == 0 ||
      (flags != 0 && flags != hipGraphUserObjectMove)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!iree_hip_graph_handle_is_live(graph)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  const bool move_refs = flags == hipGraphUserObjectMove;
  iree_hal_streaming_graph_t* stream_graph = (iree_hal_streaming_graph_t*)graph;
  for (iree_hal_streaming_graph_user_object_ref_t* ref =
           stream_graph->user_object_refs;
       ref; ref = ref->next) {
    if (ref->object == object) {
      if (UINT64_MAX - ref->count < count) {
        HIP_RETURN_ERROR(hipErrorInvalidValue);
      }
      const uint64_t new_graph_ref_count = ref->count + count;
      hipError_t retain_result = hipSuccess;
      if (move_refs) {
        retain_result =
            iree_hip_user_object_check_ref_count(object, new_graph_ref_count);
      } else {
        retain_result = iree_hip_user_object_retain_refs_checked(object, count);
      }
      if (retain_result != hipSuccess) {
        HIP_RETURN_ERROR(retain_result);
      }
      ref->count += count;
      HIP_RETURN_ERROR(hipSuccess);
    }
  }

  hipUserObject_t retained_object = NULL;
  if (!iree_hip_user_object_registry_lookup_retain(object, &retained_object)) {
    HIP_RETURN_ERROR(hipSuccess);
  }
  object = retained_object;
  hipError_t retain_result =
      move_refs ? iree_hip_user_object_check_ref_count(object, count)
                : iree_hip_user_object_retain_refs_checked(object, count);
  if (retain_result != hipSuccess) {
    iree_hip_user_object_handle_release(retained_object);
    HIP_RETURN_ERROR(retain_result);
  }
  iree_hal_streaming_graph_user_object_ref_t* ref = NULL;
  iree_status_t status =
      iree_arena_allocate(&stream_graph->arena, sizeof(*ref), (void**)&ref);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    if (!move_refs) {
      iree_hip_user_object_release_refs(object, count);
    }
    iree_hip_user_object_handle_release(retained_object);
    HIP_RETURN_ERROR(hipErrorOutOfMemory);
  }
  hipError_t association_result =
      iree_hip_user_object_add_graph_association(object);
  if (association_result != hipSuccess) {
    if (!move_refs) {
      (void)iree_hip_user_object_release_refs_checked(object, count);
    }
    iree_hip_user_object_handle_release(retained_object);
    HIP_RETURN_ERROR(association_result);
  }
  ref->object = object;
  ref->count = count;
  ref->retain = iree_hip_user_object_retain_graph_refs;
  ref->release = iree_hip_user_object_release_graph_refs;
  ref->next = stream_graph->user_object_refs;
  stream_graph->user_object_refs = ref;
  iree_hip_user_object_handle_release(retained_object);
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphReleaseUserObject(hipGraph_t graph,
                                            hipUserObject_t object,
                                            unsigned int count) {
  HIP_API_BEGIN();
  if (!graph || !object || count == 0) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!iree_hip_graph_handle_is_live(graph)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_t* stream_graph = (iree_hal_streaming_graph_t*)graph;
  for (iree_hal_streaming_graph_user_object_ref_t** previous_next =
           &stream_graph->user_object_refs;
       *previous_next;) {
    iree_hal_streaming_graph_user_object_ref_t* ref = *previous_next;
    if (ref->object == object) {
      if (count > ref->count) {
        HIP_RETURN_ERROR(hipErrorInvalidValue);
      }
      const bool removes_association = count == ref->count;
      hipError_t release_result =
          removes_association
              ? iree_hip_user_object_remove_graph_association(object, count)
              : iree_hip_user_object_release_refs_checked(object, count);
      if (release_result != hipSuccess) {
        HIP_RETURN_ERROR(release_result);
      }
      ref->count -= count;
      if (ref->count == 0) {
        *previous_next = ref->next;
      }
      HIP_RETURN_ERROR(hipSuccess);
    }
    previous_next = &ref->next;
  }
  HIP_RETURN_ERROR(hipErrorInvalidValue);
}

//===----------------------------------------------------------------------===//
// Graphs
//===----------------------------------------------------------------------===//

typedef enum iree_hip_graph_handle_ownership_e {
  IREE_HIP_GRAPH_HANDLE_BORROWED = 0,
  IREE_HIP_GRAPH_HANDLE_OWNED = 1,
} iree_hip_graph_handle_ownership_t;

typedef struct iree_hip_live_graph_entry_t {
  // Public HIP graph handle, either caller-owned or borrowed from a live owner.
  hipGraph_t graph;
  // Whether GraphDestroy can consume a caller-owned reference.
  iree_hip_graph_handle_ownership_t ownership;
  // Next entry in the process-global live graph registry.
  struct iree_hip_live_graph_entry_t* next;
} iree_hip_live_graph_entry_t;

typedef struct iree_hip_live_graph_exec_entry_t {
  // Public HIP executable graph handle that is currently owned by the caller.
  hipGraphExec_t graph_exec;
  // Next entry in the process-global live executable graph registry.
  struct iree_hip_live_graph_exec_entry_t* next;
} iree_hip_live_graph_exec_entry_t;

static iree_once_flag iree_hip_live_graph_mutex_once = IREE_ONCE_FLAG_INIT;
static iree_slim_mutex_t iree_hip_live_graph_mutex;
static iree_hip_live_graph_entry_t* iree_hip_live_graph_head = NULL;

static iree_once_flag iree_hip_live_graph_exec_mutex_once = IREE_ONCE_FLAG_INIT;
static iree_slim_mutex_t iree_hip_live_graph_exec_mutex;
static iree_hip_live_graph_exec_entry_t* iree_hip_live_graph_exec_head = NULL;

static void iree_hip_live_graph_mutex_initialize(void) {
  iree_slim_mutex_initialize(&iree_hip_live_graph_mutex);
}

static void iree_hip_live_graph_lock(void) {
  iree_call_once(&iree_hip_live_graph_mutex_once,
                 iree_hip_live_graph_mutex_initialize);
  iree_slim_mutex_lock(&iree_hip_live_graph_mutex);
}

static void iree_hip_live_graph_exec_mutex_initialize(void) {
  iree_slim_mutex_initialize(&iree_hip_live_graph_exec_mutex);
}

static void iree_hip_live_graph_exec_lock(void) {
  iree_call_once(&iree_hip_live_graph_exec_mutex_once,
                 iree_hip_live_graph_exec_mutex_initialize);
  iree_slim_mutex_lock(&iree_hip_live_graph_exec_mutex);
}

static bool iree_hip_live_graph_unregister(
    hipGraph_t graph, iree_hip_graph_handle_ownership_t ownership) {
  iree_hip_live_graph_lock();
  iree_hip_live_graph_entry_t** current = &iree_hip_live_graph_head;
  while (*current) {
    if ((*current)->graph == graph && (*current)->ownership == ownership) {
      iree_hip_live_graph_entry_t* entry = *current;
      *current = entry->next;
      iree_slim_mutex_unlock(&iree_hip_live_graph_mutex);
      free(entry);
      return true;
    }
    current = &(*current)->next;
  }
  iree_slim_mutex_unlock(&iree_hip_live_graph_mutex);
  return false;
}

static void iree_hip_borrowed_graph_destroy(iree_hal_streaming_graph_t* graph) {
  iree_hip_live_graph_unregister((hipGraph_t)graph,
                                 IREE_HIP_GRAPH_HANDLE_BORROWED);
}

static bool iree_hip_live_graph_register(
    hipGraph_t graph, iree_hip_graph_handle_ownership_t ownership) {
  iree_hal_streaming_graph_t* stream_graph = (iree_hal_streaming_graph_t*)graph;
  iree_hip_live_graph_lock();
  for (iree_hip_live_graph_entry_t* current = iree_hip_live_graph_head; current;
       current = current->next) {
    if (current->graph == graph) {
      // Ending capture transfers its reference to the caller. A later query
      // of an owned graph never changes its ownership back to borrowed.
      if (ownership == IREE_HIP_GRAPH_HANDLE_OWNED) {
        current->ownership = ownership;
        stream_graph->destroy_callback = NULL;
      }
      iree_slim_mutex_unlock(&iree_hip_live_graph_mutex);
      return true;
    }
  }
  iree_hip_live_graph_entry_t* entry =
      (iree_hip_live_graph_entry_t*)malloc(sizeof(*entry));
  if (entry) {
    entry->graph = graph;
    entry->ownership = ownership;
    entry->next = iree_hip_live_graph_head;
    iree_hip_live_graph_head = entry;
    stream_graph->destroy_callback = ownership == IREE_HIP_GRAPH_HANDLE_BORROWED
                                         ? iree_hip_borrowed_graph_destroy
                                         : NULL;
  }
  iree_slim_mutex_unlock(&iree_hip_live_graph_mutex);
  return entry != NULL;
}

static bool iree_hip_graph_handle_is_live(hipGraph_t graph) {
  if (!graph) {
    return false;
  }
  iree_hip_live_graph_lock();
  for (iree_hip_live_graph_entry_t* current = iree_hip_live_graph_head; current;
       current = current->next) {
    if (current->graph == graph) {
      iree_slim_mutex_unlock(&iree_hip_live_graph_mutex);
      return true;
    }
  }
  iree_slim_mutex_unlock(&iree_hip_live_graph_mutex);
  return false;
}

static bool iree_hip_live_graph_exec_register(hipGraphExec_t graph_exec) {
  if (!graph_exec) {
    return false;
  }
  iree_hip_live_graph_exec_entry_t* entry =
      (iree_hip_live_graph_exec_entry_t*)malloc(sizeof(*entry));
  if (!entry) {
    return false;
  }
  entry->graph_exec = graph_exec;

  iree_hip_live_graph_exec_lock();
  for (iree_hip_live_graph_exec_entry_t* current =
           iree_hip_live_graph_exec_head;
       current; current = current->next) {
    if (current->graph_exec == graph_exec) {
      iree_slim_mutex_unlock(&iree_hip_live_graph_exec_mutex);
      free(entry);
      return true;
    }
  }
  iree_hal_streaming_graph_exec_retain(
      (iree_hal_streaming_graph_exec_t*)graph_exec);
  entry->next = iree_hip_live_graph_exec_head;
  iree_hip_live_graph_exec_head = entry;
  iree_slim_mutex_unlock(&iree_hip_live_graph_exec_mutex);
  return true;
}

static bool iree_hip_live_graph_exec_unregister(hipGraphExec_t graph_exec) {
  iree_hip_live_graph_exec_lock();
  iree_hip_live_graph_exec_entry_t** current = &iree_hip_live_graph_exec_head;
  while (*current) {
    if ((*current)->graph_exec == graph_exec) {
      iree_hip_live_graph_exec_entry_t* entry = *current;
      *current = entry->next;
      iree_slim_mutex_unlock(&iree_hip_live_graph_exec_mutex);
      iree_hal_streaming_graph_exec_release(
          (iree_hal_streaming_graph_exec_t*)entry->graph_exec);
      free(entry);
      return true;
    }
    current = &(*current)->next;
  }
  iree_slim_mutex_unlock(&iree_hip_live_graph_exec_mutex);
  return false;
}

// Alternative creation:
// - Stream capture: Record operations to build graph.
// - Graph cloning: Copy existing graph structure.
//
// Limitations:
// - No cycles allowed (must be DAG).
// - Some operations cannot be captured.
// - Device-specific node limits.
//
// Multi-GPU: Graphs can contain operations for multiple devices
// but require careful dependency management.
//
// See also: hipGraphDestroy, hipGraphAddKernelNode,
//           hipGraphInstantiate, hipStreamBeginCapture.
HIPAPI hipError_t hipGraphCreate(hipGraph_t* pGraph, unsigned int flags) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!pGraph || flags != 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *pGraph = NULL;

  // Get current context.
  // Ensure initialization and get context.
  iree_hal_streaming_context_t* context = NULL;
  hipError_t init_result = iree_hip_ensure_context(&context);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  // Create graph.
  iree_hal_streaming_graph_t* graph = NULL;
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_graph_create(context,
                                      iree_hip_graph_flags_to_internal(flags),
                                      context->host_allocator, &graph),
      hipErrorOutOfMemory);

  if (!iree_hip_live_graph_register((hipGraph_t)graph,
                                    IREE_HIP_GRAPH_HANDLE_OWNED)) {
    iree_hal_streaming_graph_release(graph);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorOutOfMemory);
  }
  *pGraph = (hipGraph_t)graph;
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Destroys a task graph.
//
// Parameters:
//  - graph: [IN] Graph handle to destroy.
//
// Returns:
//  - hipSuccess: Graph destroyed successfully.
//  - hipErrorInvalidValue: graph is NULL or invalid.
//
// Synchronization: This operation is synchronous.
//
// Destruction behavior:
// - Releases all resources associated with the graph.
// - All nodes in the graph are destroyed.
// - Graph handle becomes invalid after destruction.
// - Does not affect instantiated executables.
//
// Resource management:
// - Graph can be destroyed after instantiation.
// - Executable graphs remain valid after source destruction.
// - Must destroy both graph and executables to free all resources.
//
// Warning: Using a destroyed graph results in undefined behavior.
//
// See also: hipGraphCreate, hipGraphExecDestroy,
//           hipGraphInstantiate.
HIPAPI hipError_t hipGraphDestroy(hipGraph_t graph) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!graph) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!iree_hip_live_graph_unregister(graph, IREE_HIP_GRAPH_HANDLE_OWNED)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_graph_t* stream_graph = (iree_hal_streaming_graph_t*)graph;
  iree_hal_streaming_graph_release(stream_graph);

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Instantiates a graph to create an executable graph.
//
// Parameters:
//  - pGraphExec: [OUT] Pointer to receive executable graph handle.
//  - graph: [IN] Source graph to instantiate.
//  - pErrorNode: [OUT] Optional pointer to receive error node (can be NULL).
//  - pLogBuffer: [OUT] Optional buffer for error messages (can be NULL).
//  - bufferSize: [IN] Size of pLogBuffer in bytes.
//
// Returns:
//  - hipSuccess: Graph instantiated successfully.
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorMemoryAllocation: Insufficient memory.
//  - hipErrorGraphCyclesDetected: Graph contains cycles.
//  - hipErrorInvalidDeviceFunction: Invalid kernel in graph.
//
// Synchronization: This operation is synchronous.
//
// Instantiation process:
// - Validates graph structure (DAG, no cycles).
// - Allocates resources for execution.
// - Optimizes node scheduling.
// - Creates device-specific command buffers.
// - Returns executable that can be launched.
//
// Error reporting:
// - pErrorNode receives first problematic node if provided.
// - pLogBuffer receives detailed error message if provided.
// - Both can be NULL if error details not needed.
//
// Performance optimization:
// - Instantiation is expensive; do once, launch many times.
// - Enables whole-graph optimizations.
// - May merge adjacent compatible operations.
// - Optimizes memory allocation and reuse.
//
// Resource lifetime:
// - Executable is independent of source graph.
// - Source graph can be destroyed after instantiation.
// - Must destroy executable with hipGraphExecDestroy.
//
// Multi-GPU: Instantiation binds operations to specific devices
// based on current context and node specifications.
//
// See also: hipGraphInstantiateWithFlags, hipGraphLaunch,
//           hipGraphExecDestroy, hipGraphExecUpdate.
HIPAPI hipError_t hipGraphInstantiate(hipGraphExec_t* pGraphExec,
                                      hipGraph_t graph,
                                      hipGraphNode_t* pErrorNode,
                                      char* pLogBuffer, size_t bufferSize) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!pGraphExec || !graph) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!iree_hip_graph_handle_is_live(graph)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Always NUL terminate the log buffer and clear error node in case we fail
  // early.
  *pGraphExec = NULL;
  if (pErrorNode) {
    *pErrorNode = NULL;
  }
  if (pLogBuffer && bufferSize > 0) {
    pLogBuffer[0] = 0;
  }

  iree_hal_streaming_graph_t* stream_graph = (iree_hal_streaming_graph_t*)graph;
  iree_hal_streaming_graph_exec_t* exec = NULL;
  iree_status_t status = iree_hal_streaming_graph_instantiate(
      stream_graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &exec);
  if (!iree_status_is_ok(status)) {
    hipError_t result = iree_status_to_hip_result(status);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  if (!iree_hip_live_graph_exec_register((hipGraphExec_t)exec)) {
    iree_hal_streaming_graph_exec_release(exec);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorOutOfMemory);
  }
  *pGraphExec = (hipGraphExec_t)exec;
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Instantiates a graph with flags to create an executable graph.
//
// Parameters:
//  - pGraphExec: [OUT] Pointer to receive executable graph handle.
//  - graph: [IN] Source graph to instantiate.
//  - flags: [IN] Instantiation flags for optimization hints.
//
// Returns:
//  - hipSuccess: Graph instantiated successfully.
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorMemoryAllocation: Insufficient memory.
//  - hipErrorGraphCyclesDetected: Graph contains cycles.
//
// Synchronization: This operation is synchronous.
//
// Flag options:
// - hipGraphInstantiateFlagAutoFreeOnLaunch: Auto-free after launch.
// - hipGraphInstantiateFlagUpload: Upload to device immediately.
// - hipGraphInstantiateFlagDeviceLaunch: Enable device-side launch.
// - hipGraphInstantiateFlagUseNodePriority: Honor node priorities.
//
// Extended behavior:
// - Same as hipGraphInstantiate but with optimization hints.
// - Flags control resource management and scheduling.
// - May affect performance and memory usage.
//
// Performance flags:
// - AutoFree reduces memory pressure for one-shot graphs.
// - Upload flag can reduce first launch latency.
// - DeviceLaunch enables GPU-driven execution.
//
// Multi-GPU: Flags may affect multi-device scheduling
// and resource allocation strategies.
//
// See also: hipGraphInstantiate, hipGraphLaunch,
//           hipGraphExecDestroy.
HIPAPI hipError_t hipGraphInstantiateWithFlags(hipGraphExec_t* pGraphExec,
                                               hipGraph_t graph,
                                               unsigned long long flags) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!pGraphExec || !graph) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *pGraphExec = NULL;
  if (!iree_hip_graph_handle_is_live(graph)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!iree_hip_graph_instantiate_flags_are_supported(flags)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_graph_t* stream_graph = (iree_hal_streaming_graph_t*)graph;
  iree_hal_streaming_graph_exec_t* exec = NULL;
  iree_status_t status = iree_hal_streaming_graph_instantiate(
      stream_graph, iree_hip_graph_instantiate_flags_to_internal(flags), &exec);
  if (!iree_status_is_ok(status)) {
    hipError_t result = iree_status_to_hip_result(status);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  if (!iree_hip_live_graph_exec_register((hipGraphExec_t)exec)) {
    iree_hal_streaming_graph_exec_release(exec);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorOutOfMemory);
  }
  *pGraphExec = (hipGraphExec_t)exec;
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

static hipError_t iree_hip_resolve_graph_exec(
    hipGraphExec_t graphExec, iree_hal_streaming_graph_exec_t** out_exec) {
  if (out_exec) {
    *out_exec = NULL;
  }
  if (!graphExec) {
    return hipErrorInvalidValue;
  }

  iree_hip_live_graph_exec_lock();
  for (iree_hip_live_graph_exec_entry_t* current =
           iree_hip_live_graph_exec_head;
       current; current = current->next) {
    if (current->graph_exec != graphExec) {
      continue;
    }
    iree_hal_streaming_graph_exec_t* exec =
        (iree_hal_streaming_graph_exec_t*)graphExec;
    const bool is_live = iree_hal_streaming_graph_exec_try_retain_live(exec);
    iree_slim_mutex_unlock(&iree_hip_live_graph_exec_mutex);
    if (!is_live) {
      return hipErrorInvalidValue;
    }
    if (out_exec) {
      *out_exec = exec;
    }
    return hipSuccess;
  }
  iree_slim_mutex_unlock(&iree_hip_live_graph_exec_mutex);
  return hipErrorInvalidValue;
}

// Destroys an executable graph.
//
// Parameters:
//  - graphExec: [IN] Executable graph handle to destroy.
//
// Returns:
//  - hipSuccess: Executable destroyed successfully.
//  - hipErrorInvalidValue: graphExec is NULL or invalid.
//
// Synchronization: This operation is synchronous.
//
// Destruction behavior:
// - Waits for this executable's pending executions to complete.
// - Does not join independent work or later operations on its launch streams.
// - Releases all resources associated with executable.
// - Handle becomes invalid after destruction.
// - Does not affect source graph used for instantiation.
//
// Resource management:
// - Must destroy to free device resources.
// - Independent of source graph lifetime.
// - Multiple executables can exist from same graph.
//
// Warning: Using a destroyed executable results in undefined behavior.
//
// See also: hipGraphInstantiate, hipGraphDestroy, hipGraphLaunch.
HIPAPI hipError_t hipGraphExecDestroy(hipGraphExec_t graphExec) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_streaming_graph_exec_t* exec = NULL;
  hipError_t result = iree_hip_resolve_graph_exec(graphExec, &exec);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  iree_status_t status = iree_hal_streaming_graph_exec_destroy_handle(exec);
  if (iree_status_is_ok(status)) {
    (void)iree_hip_live_graph_exec_unregister(graphExec);
  }
  iree_hal_streaming_graph_exec_release(exec);
  if (!iree_status_is_ok(status)) {
    result = iree_status_to_fixed_hip_result(status, hipErrorInvalidValue);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Launches an executable graph in a stream.
//
// Parameters:
//  - graphExec: [IN] Executable graph to launch.
//  - stream: [IN] Stream for asynchronous execution.
//
// Returns:
//  - hipSuccess: Graph launched successfully.
//  - hipErrorInvalidValue: Invalid executable or stream.
//  - hipErrorInvalidContext: No active HIP context.
//  - hipErrorLaunchFailure: Launch failed on device.
//
// Synchronization: This operation is asynchronous.
//
// Launch behavior:
// - Enqueues entire graph as single operation.
// - Graph executes after prior stream operations.
// - Subsequent operations wait for graph completion.
// - Internal node dependencies are preserved.
//
// Performance benefits:
// - Single launch for complex workload.
// - Reduced CPU-GPU communication overhead.
// - Optimized scheduling and resource usage.
// - Better than individual kernel launches.
//
// Execution model:
// - Nodes execute based on dependencies.
// - Parallel nodes may run concurrently.
// - Graph completion when all nodes finish.
// - Use hipStreamSynchronize() to wait.
//
// Reusability:
// - Same executable can be launched multiple times.
// - Each launch is independent execution.
// - Resources are reused across launches.
// - Efficient for repeated workloads.
//
// Multi-GPU:
// - Graph may contain operations for multiple devices.
// - Cross-device dependencies handled automatically.
// - Stream determines primary execution context.
//
// Warning: Ensure input/output buffers are valid for each launch.
// Graph captures buffer addresses, not contents.
//
// See also: hipGraphInstantiate, hipGraphExecUpdate,
//           hipStreamSynchronize, hipGraphExecDestroy.
HIPAPI hipError_t hipGraphLaunch(hipGraphExec_t graphExec, hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_streaming_graph_exec_t* exec = NULL;
  hipError_t init_result = iree_hip_resolve_graph_exec(graphExec, &exec);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  init_result = iree_hip_resolve_launch_stream(
      stream, hipErrorContextIsDestroyed, &resolved_stream);
  if (init_result != hipSuccess) {
    iree_hal_streaming_graph_exec_release(exec);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_graph_exec_launch_result_t launch_result =
      IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_ERROR;
  iree_status_t launch_status = iree_hal_streaming_graph_exec_launch(
      exec, resolved_stream.stream, &launch_result);
  iree_hal_streaming_graph_exec_release(exec);
  iree_hip_resolved_stream_release(&resolved_stream);
  if (!iree_status_is_ok(launch_status)) {
    hipError_t result =
        launch_result ==
                IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_COOPERATIVE_TOO_LARGE
            ? iree_status_to_fixed_hip_result(launch_status,
                                              hipErrorCooperativeLaunchTooLarge)
            : iree_status_to_hip_result(launch_status);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

static hipGraphExecUpdateResult iree_hip_graph_exec_update_result(
    iree_hal_streaming_graph_exec_update_result_t result) {
  switch (result) {
    case IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_SUCCESS:
      return hipGraphExecUpdateSuccess;
    case IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_TOPOLOGY_CHANGED:
      return hipGraphExecUpdateErrorTopologyChanged;
    case IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_NODE_TYPE_CHANGED:
      return hipGraphExecUpdateErrorNodeTypeChanged;
    case IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_FUNCTION_CHANGED:
      return hipGraphExecUpdateErrorFunctionChanged;
    case IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_PARAMETERS_CHANGED:
      return hipGraphExecUpdateErrorParametersChanged;
    case IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_NOT_SUPPORTED:
      return hipGraphExecUpdateErrorNotSupported;
    case IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_UNSUPPORTED_FUNCTION_CHANGE:
      return hipGraphExecUpdateErrorUnsupportedFunctionChange;
    case IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_ERROR:
    default:
      return hipGraphExecUpdateError;
  }
}

// Updates an executable graph with a modified source graph.
//
// Parameters:
//  - hGraphExec: [IN/OUT] Executable graph to update.
//  - hGraph: [IN] Modified source graph with updates.
//  - hErrorNode_out: [OUT] Pointer for the first incompatible node.
//  - updateResult_out: [OUT] Detailed update compatibility result.
//
// Returns:
//  - hipSuccess: Update successful.
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorGraphExecUpdateFailure: Update not possible.
//
// Synchronization: This operation is synchronous.
//
// Updates preserve visible node creation order, dependency sets, node types,
// device assignments, and copy shapes. Dependency insertion order may differ.
// Accepted updates rebuild private executable state and preserve original node
// handles and enable states; rejection leaves the previous executable intact.
// Pending launches retain their captured parameters and resources, so updating
// does not require joining their streams. Caller-owned pointer lifetimes remain
// the application's responsibility.
//
HIPAPI hipError_t
hipGraphExecUpdate(hipGraphExec_t hGraphExec, hipGraph_t hGraph,
                   hipGraphNode_t* hErrorNode_out,
                   hipGraphExecUpdateResult* updateResult_out) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!hGraphExec || !hGraph || !hErrorNode_out || !updateResult_out) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_graph_exec_t* exec = NULL;
  hipError_t init_result = iree_hip_resolve_graph_exec(hGraphExec, &exec);
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }
  iree_hal_streaming_graph_t* graph = (iree_hal_streaming_graph_t*)hGraph;

  iree_hal_streaming_graph_node_t* error_node = NULL;
  iree_hal_streaming_graph_exec_update_result_t update_result =
      IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_ERROR;
  iree_status_t status = iree_hal_streaming_graph_exec_update(
      exec, graph, &error_node, &update_result);
  iree_hal_streaming_graph_exec_release(exec);
  *hErrorNode_out = (hipGraphNode_t)error_node;
  *updateResult_out = iree_hip_graph_exec_update_result(update_result);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorGraphExecUpdateFailure);
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// hipKernelNodeParams describes full workgroups. Editing a captured partial
// grid must preserve its original geometry and updating arguments must preserve
// the separately configured cooperative attribute. On success the caller
// releases |out_module| after the graph has copied the borrowed arguments.
static hipError_t iree_hip_prepare_graph_kernel(
    iree_hal_streaming_context_t* context, const hipKernelNodeParams* params,
    const iree_hal_streaming_graph_kernel_node_attrs_t* previous,
    iree_hal_streaming_symbol_t** out_symbol,
    iree_hal_streaming_module_t** out_module,
    iree_hal_streaming_dispatch_params_t* out_dispatch) {
  *out_dispatch = (iree_hal_streaming_dispatch_params_t){
      .binding_function = params->func,
      .grid_dim = {params->gridDim.x, params->gridDim.y, params->gridDim.z},
      .block_dim = {params->blockDim.x, params->blockDim.y, params->blockDim.z},
      .shared_memory_bytes = params->sharedMemBytes,
  };
  if (previous && previous->cooperative) {
    out_dispatch->flags = IREE_HAL_STREAMING_DISPATCH_FLAG_COOPERATIVE;
  }
  if (previous && previous->command.workitem_count[0]) {
    if (memcmp(out_dispatch->grid_dim,
               previous->command.dispatch.workgroup_count,
               sizeof(out_dispatch->grid_dim)) ||
        memcmp(out_dispatch->block_dim,
               previous->command.dispatch.workgroup_size,
               sizeof(out_dispatch->block_dim))) {
      return hipErrorInvalidValue;
    }
    memcpy(out_dispatch->workitem_count, previous->command.workitem_count,
           sizeof(out_dispatch->workitem_count));
  }

  iree_hal_streaming_symbol_t* symbol = NULL;
  iree_hal_streaming_module_t* module = NULL;
  hipError_t result =
      iree_hip_resolve_function_symbol(context, params->func, &symbol, &module);
  if (result != hipSuccess) {
    return result;
  }
  result = iree_hip_prepare_kernel_launch(
      context->device_entry, symbol, /*validation_block_dim=*/NULL,
      params->kernelParams, params->extra, out_dispatch);
  if (result != hipSuccess) {
    iree_hal_streaming_module_release(module);
    return result;
  }
  *out_symbol = symbol;
  *out_module = module;
  return hipSuccess;
}

// Adds a kernel from the graph's context with dependencies in the same
// template. The node retains the module and copies the argument values from
// kernelParams or extra. Callers keep memory addressed by those values alive
// through completion of all launches that use them.
HIPAPI hipError_t hipGraphAddKernelNode(hipGraphNode_t* pGraphNode,
                                        hipGraph_t graph,
                                        const hipGraphNode_t* pDependencies,
                                        size_t numDependencies,
                                        const void* pNodeParams) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!pGraphNode || !graph || !pNodeParams ||
      (numDependencies > 0 && !pDependencies)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!iree_hip_graph_handle_is_live(graph)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_graph_t* stream_graph = (iree_hal_streaming_graph_t*)graph;
  iree_hal_streaming_symbol_t* symbol = NULL;
  iree_hal_streaming_module_t* module = NULL;
  iree_hal_streaming_dispatch_params_t dispatch_params;
  hipError_t result = iree_hip_prepare_graph_kernel(
      stream_graph->context, (const hipKernelNodeParams*)pNodeParams,
      /*previous=*/NULL, &symbol, &module, &dispatch_params);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  iree_hal_streaming_graph_node_t* node = NULL;
  iree_status_t add_status = iree_hal_streaming_graph_add_kernel_node(
      stream_graph, (iree_hal_streaming_graph_node_t**)pDependencies,
      numDependencies, symbol, &dispatch_params, &node);
  iree_hal_streaming_module_release(module);
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(z0, add_status, hipErrorInvalidValue);

  *pGraphNode = (hipGraphNode_t)node;
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

static hipError_t iree_hip_graph_prepare_memcpy(
    iree_hal_streaming_context_t* context, const hipMemcpy3DParms* params,
    iree_hip_prepared_memcpy_t* out_copy) {
  hipMemcpy3DParms resolved_params;
  hipError_t array_result =
      iree_hip_resolve_memcpy3d_array_params(params, &resolved_params);
  if (array_result != hipSuccess) {
    return array_result;
  }
  params = &resolved_params;
  if (!params->srcPtr.ptr || !params->dstPtr.ptr || params->extent.width == 0 ||
      params->extent.height == 0 || params->extent.depth == 0) {
    return hipErrorInvalidValue;
  }
  if (iree_hip_validate_memcpy_kind(params->kind) != hipSuccess) {
    return hipErrorInvalidMemcpyDirection;
  }
  if (params->dstPtr.pitch < params->extent.width ||
      params->srcPtr.pitch < params->extent.width) {
    return hipErrorInvalidPitchValue;
  }
  int max_pitch = 0;
  if (hipDeviceGetAttribute(&max_pitch, hipDeviceAttributeMaxPitch, 0) ==
          hipSuccess &&
      max_pitch > 0 &&
      (params->dstPtr.pitch >= (size_t)max_pitch ||
       params->srcPtr.pitch >= (size_t)max_pitch)) {
    return hipErrorInvalidValue;
  }
  if (params->dstPos.x > params->dstPtr.pitch ||
      params->srcPos.x > params->srcPtr.pitch ||
      params->extent.width > params->dstPtr.pitch - params->dstPos.x ||
      params->extent.width > params->srcPtr.pitch - params->srcPos.x) {
    return hipErrorInvalidValue;
  }
  if ((params->dstPtr.ysize != 0 &&
       (params->dstPos.y >= params->dstPtr.ysize ||
        params->extent.height > params->dstPtr.ysize - params->dstPos.y)) ||
      (params->srcPtr.ysize != 0 &&
       (params->srcPos.y >= params->srcPtr.ysize ||
        params->extent.height > params->srcPtr.ysize - params->srcPos.y))) {
    return hipErrorInvalidValue;
  }
  if (params->dstPos.z != 0 || params->srcPos.z != 0) {
    return hipErrorInvalidValue;
  }
  iree_hip_copy_geometry_t geometry;
  if (!iree_hip_copy_geometry_calculate(params, &geometry)) {
    return hipErrorInvalidValue;
  }
  *out_copy = (iree_hip_prepared_memcpy_t){
      .target = (uint8_t*)params->dstPtr.ptr + geometry.target.offset,
      .source = (const uint8_t*)params->srcPtr.ptr + geometry.source.offset,
      .geometry = geometry,
  };
  return iree_hip_copy_endpoints_initialize(
      context, params->kind, out_copy->target, geometry.target.span,
      out_copy->source, geometry.source.span, &out_copy->endpoints);
}

static hipMemcpyKind iree_hip_graph_metadata_memcpy_kind(hipMemcpyKind kind) {
  return kind == hipMemcpyDeviceToDeviceNoCU ? hipMemcpyDeviceToDevice : kind;
}

static void iree_hip_graph_store_memcpy_query_metadata(
    iree_hal_streaming_graph_node_t* node, const hipMemcpy3DParms* params) {
  if (!node || node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEMCPY ||
      !params) {
    return;
  }
  iree_hal_streaming_graph_memcpy_node_attrs_t* memcpy_attrs =
      iree_hal_streaming_graph_node_memcpy(node);
  memcpy_attrs->hip_dst = params->dstPtr.ptr;
  memcpy_attrs->hip_src = params->srcPtr.ptr;
  memcpy_attrs->hip_dst_array = params->dstArray;
  memcpy_attrs->hip_src_array = params->srcArray;
  memcpy_attrs->hip_dst_position_x = params->dstPos.x;
  memcpy_attrs->hip_dst_position_y = params->dstPos.y;
  memcpy_attrs->hip_dst_position_z = params->dstPos.z;
  memcpy_attrs->hip_src_position_x = params->srcPos.x;
  memcpy_attrs->hip_src_position_y = params->srcPos.y;
  memcpy_attrs->hip_src_position_z = params->srcPos.z;
  memcpy_attrs->hip_dst_pitch = params->dstPtr.pitch;
  memcpy_attrs->hip_src_pitch = params->srcPtr.pitch;
  memcpy_attrs->hip_dst_xsize = params->dstPtr.xsize;
  memcpy_attrs->hip_src_xsize = params->srcPtr.xsize;
  memcpy_attrs->hip_dst_ysize = params->dstPtr.ysize;
  memcpy_attrs->hip_src_ysize = params->srcPtr.ysize;
  memcpy_attrs->hip_extent_width = params->extent.width;
  memcpy_attrs->hip_extent_height = params->extent.height;
  memcpy_attrs->hip_extent_depth = params->extent.depth;
  memcpy_attrs->hip_kind =
      (int)iree_hip_graph_metadata_memcpy_kind(params->kind);
}

// A device copy has at least one local endpoint. Only an endpoint outside
// the recording context (pageable host memory or a peer) needs staging.
static iree_hal_streaming_graph_staging_direction_t
iree_hip_graph_memcpy_staging_direction(
    const iree_hal_streaming_graph_t* graph,
    const iree_hip_copy_endpoints_t* endpoints) {
  if (endpoints->source.context != graph->context) {
    return IREE_HAL_STREAMING_GRAPH_STAGING_UPLOAD;
  }
  if (endpoints->target.context != graph->context) {
    return IREE_HAL_STREAMING_GRAPH_STAGING_DOWNLOAD;
  }
  return IREE_HAL_STREAMING_GRAPH_STAGING_NONE;
}

static void iree_hip_graph_set_memcpy_geometry(
    const iree_hip_copy_geometry_t* geometry,
    iree_hal_streaming_graph_staging_direction_t staging,
    hrx_command_copy_strided_t* out_command) {
  const iree_hip_copy_layout_t compact =
      iree_hip_copy_geometry_compact_layout(geometry);
  const iree_hip_copy_layout_t* target =
      staging == IREE_HAL_STREAMING_GRAPH_STAGING_DOWNLOAD ? &compact
                                                           : &geometry->target;
  const iree_hip_copy_layout_t* source =
      staging == IREE_HAL_STREAMING_GRAPH_STAGING_UPLOAD ? &compact
                                                         : &geometry->source;
  out_command->row_count = geometry->extent.height;
  out_command->slice_count = geometry->extent.depth;
  out_command->source_row_stride = source->row_pitch;
  out_command->target_row_stride = target->row_pitch;
  out_command->source_slice_stride = source->slice_pitch;
  out_command->target_slice_stride = target->slice_pitch;
  out_command->copy.strided = source->row_pitch != compact.row_pitch ||
                              target->row_pitch != compact.row_pitch ||
                              source->slice_pitch != compact.slice_pitch ||
                              target->slice_pitch != compact.slice_pitch;
  out_command->copy.length =
      out_command->copy.strided ? geometry->extent.width : geometry->length;
}

typedef struct iree_hip_graph_memcpy_callback_data_t {
  // Destination base pointer used by the host callback.
  void* dst;
  // Source base pointer used by the host callback.
  const void* src;
  // Checked dimensions with row width in bytes, including linear copies.
  hipExtent extent;
  // Destination row pitch in bytes.
  size_t dst_pitch;
  // Source row pitch in bytes.
  size_t src_pitch;
  // Destination slice pitch in bytes.
  size_t dst_slice_pitch;
  // Source slice pitch in bytes.
  size_t src_slice_pitch;
  // Destination context for staged peer copies, or NULL for host memory copies.
  iree_hal_streaming_context_t* dst_context;
  // Source context for staged peer copies, or NULL for host memory copies.
  iree_hal_streaming_context_t* src_context;
} iree_hip_graph_memcpy_callback_data_t;

// A hidden staging helper needs only the callback payload. Its visible device
// node already stores the HIP descriptor for parameter queries.
typedef struct iree_hip_graph_host_memcpy_t {
  // Prefix consumed by the same callback as hidden staging helpers.
  iree_hip_graph_memcpy_callback_data_t callback;
  // Original HIP descriptor for a visible host copy.
  hipMemcpy3DParms hip_params;
} iree_hip_graph_host_memcpy_t;

static iree_host_size_t iree_hip_graph_memcpy_staging_offset(
    iree_hal_streaming_graph_staging_direction_t staging) {
  return staging == IREE_HAL_STREAMING_GRAPH_STAGING_UPLOAD
             ? offsetof(iree_hip_graph_memcpy_callback_data_t, dst)
             : offsetof(iree_hip_graph_memcpy_callback_data_t, src);
}

static void iree_hip_streaming_context_retain_refs_unchecked(void* object,
                                                             uint64_t count) {
  iree_hal_streaming_context_t* context = (iree_hal_streaming_context_t*)object;
  for (uint64_t i = 0; i < count; ++i) {
    iree_hal_streaming_context_retain(context);
  }
}

static iree_status_t iree_hip_streaming_context_retain_refs(void* object,
                                                            uint64_t count) {
  iree_hip_streaming_context_retain_refs_unchecked(object, count);
  return iree_ok_status();
}

static void iree_hip_streaming_context_release_refs(void* object,
                                                    uint64_t count) {
  iree_hal_streaming_context_t* context = (iree_hal_streaming_context_t*)object;
  for (uint64_t i = 0; i < count; ++i) {
    iree_hal_streaming_context_release(context);
  }
}

static hipError_t iree_hip_graph_retain_remote_context(
    iree_hal_streaming_graph_t* stream_graph,
    iree_hal_streaming_context_t* context) {
  if (!stream_graph || !context || context == stream_graph->context) {
    return hipSuccess;
  }

  for (iree_hal_streaming_graph_user_object_ref_t* ref =
           stream_graph->user_object_refs;
       ref; ref = ref->next) {
    if (ref->object == context &&
        ref->retain == iree_hip_streaming_context_retain_refs &&
        ref->release == iree_hip_streaming_context_release_refs) {
      if (ref->count == UINT64_MAX) {
        return hipErrorInvalidValue;
      }
      iree_hal_streaming_context_retain(context);
      ++ref->count;
      return hipSuccess;
    }
  }

  iree_hal_streaming_graph_user_object_ref_t* ref = NULL;
  iree_status_t status =
      iree_arena_allocate(&stream_graph->arena, sizeof(*ref), (void**)&ref);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return hipErrorOutOfMemory;
  }
  ref->object = context;
  ref->count = 1;
  ref->retain = iree_hip_streaming_context_retain_refs;
  ref->release = iree_hip_streaming_context_release_refs;
  ref->next = stream_graph->user_object_refs;
  stream_graph->user_object_refs = ref;
  iree_hal_streaming_context_retain(context);
  return hipSuccess;
}

static void iree_hip_graph_release_remote_context(
    iree_hal_streaming_graph_t* stream_graph,
    iree_hal_streaming_context_t* context) {
  if (!stream_graph || !context || context == stream_graph->context) {
    return;
  }

  for (iree_hal_streaming_graph_user_object_ref_t** previous_next =
           &stream_graph->user_object_refs;
       *previous_next;) {
    iree_hal_streaming_graph_user_object_ref_t* ref = *previous_next;
    if (ref->object == context &&
        ref->retain == iree_hip_streaming_context_retain_refs &&
        ref->release == iree_hip_streaming_context_release_refs) {
      if (ref->count > 0) {
        --ref->count;
        iree_hal_streaming_context_release(context);
        if (ref->count == 0) {
          *previous_next = ref->next;
        }
      }
      return;
    }
    previous_next = &ref->next;
  }
}

static void iree_hip_graph_release_memcpy_callback_context_refs(
    iree_hal_streaming_graph_t* stream_graph,
    const iree_hip_graph_memcpy_callback_data_t* callback_data) {
  if (!callback_data) {
    return;
  }
  iree_hip_graph_release_remote_context(stream_graph,
                                        callback_data->dst_context);
  iree_hip_graph_release_remote_context(stream_graph,
                                        callback_data->src_context);
}

// The host and device halves meet at a compact staging range. The graph
// snapshot supplies its address. An unstaged callback copies between two
// host pointers or two devices outside the recording context.
static hipError_t iree_hip_graph_prepare_memcpy_callback(
    iree_hal_streaming_graph_t* graph, const iree_hip_prepared_memcpy_t* copy,
    iree_hal_streaming_graph_staging_direction_t staging,
    iree_hip_graph_memcpy_callback_data_t* out_data) {
  const bool upload = staging == IREE_HAL_STREAMING_GRAPH_STAGING_UPLOAD;
  const bool download = staging == IREE_HAL_STREAMING_GRAPH_STAGING_DOWNLOAD;
  const bool host_only = copy->endpoints.kind == hipMemcpyHostToHost;
  iree_hal_streaming_context_t* dst_context =
      host_only || upload ? NULL : copy->endpoints.target.context;
  iree_hal_streaming_context_t* src_context =
      host_only || download ? NULL : copy->endpoints.source.context;

  hipError_t result = iree_hip_graph_retain_remote_context(graph, dst_context);
  if (result != hipSuccess) {
    return result;
  }
  result = iree_hip_graph_retain_remote_context(graph, src_context);
  if (result != hipSuccess) {
    iree_hip_graph_release_remote_context(graph, dst_context);
    return result;
  }

  const iree_hip_copy_geometry_t* geometry = &copy->geometry;
  const iree_hip_copy_layout_t compact =
      iree_hip_copy_geometry_compact_layout(geometry);
  const iree_hip_copy_layout_t* dst = upload ? &compact : &geometry->target;
  const iree_hip_copy_layout_t* src = download ? &compact : &geometry->source;
  *out_data = (iree_hip_graph_memcpy_callback_data_t){
      .dst = upload ? NULL : copy->target,
      .src = download ? NULL : copy->source,
      .extent = geometry->extent,
      .dst_pitch = dst->row_pitch,
      .src_pitch = src->row_pitch,
      .dst_slice_pitch = dst->slice_pitch,
      .src_slice_pitch = src->slice_pitch,
      .dst_context = dst_context,
      .src_context = src_context,
  };
  return hipSuccess;
}

// Dependencies are already satisfied when the graph invokes this operation.
// Transfer only the requested region; a context-wide wait would include the
// graph that is waiting for this callback to finish.
static iree_status_t iree_hip_graph_memcpy_callback(void* user_data) {
  const iree_hip_graph_memcpy_callback_data_t* data = user_data;
  const size_t width = data->extent.width;
  if (width == 0) {
    return iree_ok_status();
  }
  const size_t height = data->extent.height;
  const size_t depth = data->extent.depth;
  const size_t dst_pitch = data->dst_pitch;
  const size_t src_pitch = data->src_pitch;
  const size_t dst_slice_pitch = data->dst_slice_pitch;
  const size_t src_slice_pitch = data->src_slice_pitch;
  if (data->src_context || data->dst_context) {
    iree_hip_staged_copy_endpoint_t destination = {
        .context = data->dst_context,
        .host_pointer = data->dst_context ? NULL : data->dst,
        .row_pitch = dst_pitch,
        .slice_pitch = dst_slice_pitch,
    };
    if (data->dst_context) {
      iree_hal_streaming_buffer_ref_t ref;
      IREE_RETURN_IF_ERROR(iree_hal_streaming_memory_lookup(
          data->dst_context, (iree_hal_streaming_deviceptr_t)data->dst, &ref));
      destination.buffer = ref.buffer->buffer;
      destination.offset = ref.offset;
    }
    iree_hip_staged_copy_endpoint_t source = {
        .context = data->src_context,
        .host_pointer = data->src_context ? NULL : (void*)data->src,
        .row_pitch = src_pitch,
        .slice_pitch = src_slice_pitch,
    };
    if (data->src_context) {
      iree_hal_streaming_buffer_ref_t ref;
      IREE_RETURN_IF_ERROR(iree_hal_streaming_memory_lookup(
          data->src_context, (iree_hal_streaming_deviceptr_t)data->src, &ref));
      source.buffer = ref.buffer->buffer;
      source.offset = ref.offset;
    }
    return iree_hip_staged_copy_3d(NULL, &destination, &source, width, height,
                                   depth);
  }
  for (size_t z = 0; z < depth; ++z) {
    uint8_t* dst_slice = (uint8_t*)data->dst + z * dst_slice_pitch;
    const uint8_t* src_slice = (const uint8_t*)data->src + z * src_slice_pitch;
    for (size_t y = 0; y < height; ++y) {
      memcpy(dst_slice + y * dst_pitch, src_slice + y * src_pitch, width);
    }
  }
  return iree_ok_status();
}

static bool iree_hip_graph_is_memcpy_callback(
    const iree_hal_streaming_graph_host_call_node_attrs_t* host) {
  return host->callback.type ==
             IREE_HAL_STREAMING_HOST_CALLBACK_TYPE_OPERATION &&
         host->callback.operation == iree_hip_graph_memcpy_callback;
}

static bool iree_hip_graph_node_is_visible_memcpy_host_call(
    const iree_hal_streaming_graph_node_t* node) {
  if (!node || node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_HOST_CALL ||
      (node->flags & IREE_HAL_STREAMING_GRAPH_NODE_FLAG_HIDDEN)) {
    return false;
  }
  const iree_hal_streaming_graph_host_call_node_attrs_t* host =
      iree_hal_streaming_graph_node_host(node);
  return iree_hip_graph_is_memcpy_callback(host) && host->user_data &&
         host->user_data_size >= sizeof(iree_hip_graph_host_memcpy_t);
}

static hipError_t iree_hip_graph_prepare_host_memcpy(
    iree_hal_streaming_graph_t* graph, const hipMemcpy3DParms* params,
    const iree_hip_prepared_memcpy_t* copy,
    iree_hip_graph_host_memcpy_t* out_data) {
  hipError_t result = iree_hip_graph_prepare_memcpy_callback(
      graph, copy, IREE_HAL_STREAMING_GRAPH_STAGING_NONE, &out_data->callback);
  if (result == hipSuccess) {
    out_data->hip_params = *params;
    out_data->hip_params.kind =
        iree_hip_graph_metadata_memcpy_kind(params->kind);
  }
  return result;
}

static hipError_t iree_hip_graph_add_host_memcpy_node(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies, size_t dependency_count,
    const hipMemcpy3DParms* params, const iree_hip_prepared_memcpy_t* copy,
    iree_hal_streaming_graph_node_t** out_node) {
  iree_hip_graph_host_memcpy_t* data = NULL;
  hipError_t result = iree_status_to_hip_result(
      iree_arena_allocate(&graph->arena, sizeof(*data), (void**)&data));
  if (result != hipSuccess) {
    return result;
  }
  result = iree_hip_graph_prepare_host_memcpy(graph, params, copy, data);
  if (result != hipSuccess) {
    return result;
  }
  result = iree_status_to_fixed_hip_result(
      iree_hal_streaming_graph_add_host_operation_node(
          graph, dependencies, dependency_count, iree_hip_graph_memcpy_callback,
          data, out_node),
      hipErrorInvalidValue);
  if (result == hipSuccess) {
    iree_hal_streaming_graph_node_host(*out_node)->user_data_size =
        sizeof(*data);
  } else {
    iree_hip_graph_release_memcpy_callback_context_refs(graph, &data->callback);
  }
  return result;
}

// Both pageable and peer copies pair one host operation with one local
// device copy. Publish nodes in execution order so ordinary capture remains
// topologically ordered. The caller rolls back incomplete node construction.
static hipError_t iree_hip_graph_add_staged_memcpy_node(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies, size_t dependency_count,
    const iree_hip_prepared_memcpy_t* copy,
    iree_hal_streaming_graph_staging_direction_t staging,
    iree_hal_streaming_graph_node_t** out_node) {
  iree_hip_graph_memcpy_callback_data_t* data = NULL;
  hipError_t result = iree_status_to_hip_result(
      iree_arena_allocate(&graph->arena, sizeof(*data), (void**)&data));
  if (result != hipSuccess) {
    return result;
  }
  result = iree_hip_graph_prepare_memcpy_callback(graph, copy, staging, data);
  if (result != hipSuccess) {
    return result;
  }

  const bool upload = staging == IREE_HAL_STREAMING_GRAPH_STAGING_UPLOAD;
  iree_hal_streaming_graph_node_t* helper = NULL;
  iree_hal_streaming_graph_node_t* node = NULL;
  iree_status_t status = iree_ok_status();
  if (upload) {
    status = iree_hal_streaming_graph_add_host_operation_node(
        graph, dependencies, dependency_count, iree_hip_graph_memcpy_callback,
        data, &helper);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_graph_add_staged_copy_node(
        graph, dependencies, dependency_count, helper, staging,
        upload ? copy->endpoints.target.reference
               : copy->endpoints.source.reference,
        copy->geometry.length, iree_hip_graph_memcpy_staging_offset(staging),
        &node);
  }
  if (iree_status_is_ok(status) && !upload) {
    status = iree_hal_streaming_graph_add_host_operation_node(
        graph, &node, 1, iree_hip_graph_memcpy_callback, data, &helper);
  }
  result = iree_status_to_fixed_hip_result(status, hipErrorInvalidValue);
  if (result == hipSuccess) {
    iree_hal_streaming_graph_node_host(helper)->user_data_size = sizeof(*data);
    iree_hal_streaming_graph_attach_copy_callback(node, helper, !upload);
    *out_node = node;
  } else {
    iree_hip_graph_release_memcpy_callback_context_refs(graph, data);
  }
  return result;
}

// Adds a memory copy node to a graph.
//
// Parameters:
//  - pGraphNode: [OUT] Pointer to receive the created node handle.
//  - graph: [IN] Graph to add the node to.
//  - pDependencies: [IN] Array of nodes this node depends on (can be NULL).
//  - numDependencies: [IN] Number of dependencies.
//  - pCopyParams: [IN] Copy parameters (hipMemcpy3DParms structure).
//
// Returns:
//  - hipSuccess: Node added successfully.
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorMemoryAllocation: Insufficient memory.
//
// Synchronization: This operation modifies the graph structure.
//
// Copy parameters (hipMemcpy3DParms):
// - srcArray/srcPtr: Source memory (array or pointer).
// - srcPos: Source position for 3D copies.
// - dstArray/dstPtr: Destination memory.
// - dstPos: Destination position for 3D copies.
// - extent: Size of copy region (width, height, depth).
// - kind: Memory copy kind (D2D, H2D, D2H, etc.).
//
// Copy behavior:
// - Captures copy parameters at node creation.
// - Executes copy when dependencies satisfied.
// - Supports 1D, 2D, and 3D memory copies.
// - Handles all memory types (host/device/managed).
//
// Dependency management:
// - Waits for all dependency nodes to complete.
// - Copy occurs after dependencies in graph execution.
// - Can be dependency for subsequent nodes.
//
// Performance optimization:
// - Enables copy-compute overlap in graph.
// - May merge adjacent copies when possible.
// - Optimizes for memory bandwidth utilization.
//
// Multi-GPU:
// - Supports peer-to-peer copies between devices.
// - Cross-device copies handled transparently.
// - Routing optimized based on topology.
//
// Warning: Source and destination addresses captured at creation.
// Ensure memory remains valid for all graph launches.
//
// See also: hipGraphAddKernelNode, hipGraphAddMemsetNode,
//           hipMemcpy3DAsync, hipGraphMemcpyNodeSetParams.
HIPAPI hipError_t hipGraphAddMemcpyNode(hipGraphNode_t* pGraphNode,
                                        hipGraph_t graph,
                                        const hipGraphNode_t* pDependencies,
                                        size_t numDependencies,
                                        const void* pCopyParams) {
  HIP_API_BEGIN();
  if (!iree_hip_graph_handle_is_live(graph)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t result = iree_hip_graph_add_memcpy_node(
      (iree_hal_streaming_graph_t*)graph, pDependencies, numDependencies,
      pCopyParams, pGraphNode);
  HIP_RETURN_ERROR(result);
}

static hipError_t iree_hip_graph_record_memcpy_node(
    iree_hal_streaming_graph_t* graph, const hipGraphNode_t* dependencies,
    size_t dependency_count, const hipMemcpy3DParms* params,
    const iree_hip_prepared_memcpy_t* copy, hipGraphNode_t* out_node) {
  IREE_TRACE_ZONE_BEGIN(z0);
  const hipMemcpyKind kind = copy->endpoints.kind;
  const bool local_target = copy->endpoints.target.context == graph->context;
  const bool local_source = copy->endpoints.source.context == graph->context;
  // Host uploads and downloads must use the recording device. Zero-length
  // device copies require two local mappings and cannot allocate staging.
  if ((kind == hipMemcpyHostToDevice && !local_target) ||
      (kind == hipMemcpyDeviceToHost && !local_source) ||
      (kind != hipMemcpyHostToHost && copy->geometry.length == 0 &&
       (!local_target || !local_source))) {
    IREE_TRACE_ZONE_END(z0);
    return hipErrorInvalidValue;
  }

  iree_hal_streaming_graph_node_t** deps =
      (iree_hal_streaming_graph_node_t**)dependencies;
  iree_hal_streaming_graph_node_t* node = NULL;
  hipError_t result;
  if (kind == hipMemcpyHostToHost || (!local_target && !local_source)) {
    result = iree_hip_graph_add_host_memcpy_node(graph, deps, dependency_count,
                                                 params, copy, &node);
  } else {
    const iree_hal_streaming_graph_staging_direction_t staging =
        iree_hip_graph_memcpy_staging_direction(graph, &copy->endpoints);
    if (staging == IREE_HAL_STREAMING_GRAPH_STAGING_NONE) {
      result = iree_status_to_fixed_hip_result(
          iree_hal_streaming_graph_add_copy_buffer_node(
              graph, deps, dependency_count, copy->endpoints.target.reference,
              copy->endpoints.source.reference, copy->geometry.length, &node),
          hipErrorInvalidValue);
    } else {
      result = iree_hip_graph_add_staged_memcpy_node(
          graph, deps, dependency_count, copy, staging, &node);
    }
    if (result == hipSuccess) {
      iree_hip_graph_store_memcpy_query_metadata(node, params);
      iree_hip_graph_set_memcpy_geometry(
          &copy->geometry, staging,
          &iree_hal_streaming_graph_node_memcpy(node)->command);
    }
  }
  if (result == hipSuccess) {
    *out_node = (hipGraphNode_t)node;
  }
  IREE_TRACE_ZONE_END(z0);
  return result;
}

static hipError_t iree_hip_graph_construct_memcpy_node(
    hipGraphNode_t* pGraphNode, iree_hal_streaming_graph_t* stream_graph,
    const hipGraphNode_t* pDependencies, size_t numDependencies,
    const void* pCopyParams) {
  if (!pGraphNode || !stream_graph || !pCopyParams ||
      (numDependencies > 0 && !pDependencies)) {
    return hipErrorInvalidValue;
  }
  const hipMemcpy3DParms* params = pCopyParams;
  iree_hip_prepared_memcpy_t copy;
  hipError_t result =
      iree_hip_graph_prepare_memcpy(stream_graph->context, params, &copy);
  if (result == hipSuccess) {
    result = iree_hip_graph_record_memcpy_node(stream_graph, pDependencies,
                                               numDependencies, params, &copy,
                                               pGraphNode);
    iree_hip_copy_endpoints_deinitialize(stream_graph->context,
                                         &copy.endpoints);
  }
  return result;
}

static hipError_t iree_hip_graph_add_memcpy_node(
    iree_hal_streaming_graph_t* stream_graph,
    const hipGraphNode_t* pDependencies, size_t numDependencies,
    const void* pCopyParams, hipGraphNode_t* pGraphNode) {
  if (!stream_graph) {
    return hipErrorInvalidValue;
  }
  const iree_hal_streaming_graph_copy_checkpoint_t checkpoint =
      iree_hal_streaming_graph_copy_checkpoint(stream_graph);
  hipError_t result = iree_hip_graph_construct_memcpy_node(
      pGraphNode, stream_graph, pDependencies, numDependencies, pCopyParams);
  if (result != hipSuccess) {
    iree_hal_streaming_graph_rollback_copy(stream_graph, checkpoint);
  }
  return result;
}

// Adds a 1D memory copy node to a graph.
//
// Parameters:
//  - pGraphNode: [OUT] Pointer to receive the created node handle.
//  - graph: [IN] Graph to add the node to.
//  - pDependencies: [IN] Array of nodes this node depends on (can be NULL).
//  - numDependencies: [IN] Number of dependencies.
//  - dst: [IN] Destination memory address.
//  - src: [IN] Source memory address.
//  - count: [IN] Number of bytes to copy.
//  - kind: [IN] Type of transfer (host/device).
//
// Returns:
//  - hipSuccess: Node added successfully.
//  - hipErrorInvalidValue: Invalid parameters.
//
// See also: hipGraphAddMemcpyNode.
HIPAPI hipError_t hipGraphAddMemcpyNode1D(hipGraphNode_t* pGraphNode,
                                          hipGraph_t graph,
                                          const hipGraphNode_t* pDependencies,
                                          size_t numDependencies, void* dst,
                                          const void* src, size_t count,
                                          hipMemcpyKind kind) {
  HIP_API_BEGIN();
  if (!iree_hip_graph_handle_is_live(graph)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t result = iree_hip_graph_add_memcpy_node_1d(
      (iree_hal_streaming_graph_t*)graph, pDependencies, numDependencies, dst,
      src, count, kind, pGraphNode);
  HIP_RETURN_ERROR(result);
}

static hipError_t iree_hip_graph_construct_memcpy_node_1d(
    hipGraphNode_t* pGraphNode, iree_hal_streaming_graph_t* stream_graph,
    const hipGraphNode_t* pDependencies, size_t numDependencies, void* dst,
    const void* src, size_t count, hipMemcpyKind kind) {
  if (!pGraphNode || !stream_graph || !dst || !src ||
      (numDependencies > 0 && !pDependencies)) {
    return hipErrorInvalidValue;
  }
  const hipMemcpy3DParms params = {
      .srcPtr = {(void*)src, count, count, 1},
      .dstPtr = {dst, count, count, 1},
      .extent = {count, 1, 1},
      .kind = kind,
  };
  iree_hip_prepared_memcpy_t copy = iree_hip_memcpy_contiguous(
      dst, src, count, (iree_hip_copy_endpoints_t){0});
  hipError_t result = iree_hip_copy_endpoints_initialize(
      stream_graph->context, kind, dst, count, src, count, &copy.endpoints);
  if (result == hipSuccess) {
    result = iree_hip_graph_record_memcpy_node(stream_graph, pDependencies,
                                               numDependencies, &params, &copy,
                                               pGraphNode);
    iree_hip_copy_endpoints_deinitialize(stream_graph->context,
                                         &copy.endpoints);
  }
  return result;
}

static hipError_t iree_hip_graph_add_memcpy_node_1d(
    iree_hal_streaming_graph_t* stream_graph,
    const hipGraphNode_t* pDependencies, size_t numDependencies, void* dst,
    const void* src, size_t count, hipMemcpyKind kind,
    hipGraphNode_t* pGraphNode) {
  if (!stream_graph) {
    return hipErrorInvalidValue;
  }
  const iree_hal_streaming_graph_copy_checkpoint_t checkpoint =
      iree_hal_streaming_graph_copy_checkpoint(stream_graph);
  hipError_t result = iree_hip_graph_construct_memcpy_node_1d(
      pGraphNode, stream_graph, pDependencies, numDependencies, dst, src, count,
      kind);
  if (result != hipSuccess) {
    iree_hal_streaming_graph_rollback_copy(stream_graph, checkpoint);
  }
  return result;
}

// Adds a memory set node to a graph.
//
// Parameters:
//  - pGraphNode: [OUT] Pointer to receive the created node handle.
//  - graph: [IN] Graph to add the node to.
//  - pDependencies: [IN] Array of nodes this node depends on (can be NULL).
//  - numDependencies: [IN] Number of dependencies.
//  - pMemsetParams: [IN] Memset parameters (hipMemsetParams structure).
//
// Returns:
//  - hipSuccess: Node added successfully.
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorMemoryAllocation: Insufficient memory.
//
// Synchronization: This operation modifies the graph structure.
//
// Memset parameters (hipMemsetParams):
// - dst: Destination device pointer.
// - value: Value to set (supports 1, 2, or 4 byte values).
// - elementSize: Size of each element (1, 2, or 4 bytes).
// - width: Width of 2D memset area in elements.
// - height: Height of 2D memset area.
// - pitch: Pitch of destination memory.
//
// Memset behavior:
// - Captures parameters at node creation.
// - Executes memset when dependencies satisfied.
// - Supports 1D and 2D memory regions.
// - Fills memory with specified pattern.
//
// Pattern replication:
// - 1-byte: Pattern replicated across region.
// - 2-byte: 16-bit pattern (requires alignment).
// - 4-byte: 32-bit pattern (requires alignment).
//
// Performance optimization:
// - Optimized for memory bandwidth.
// - May use specialized hardware for fills.
// - Coalesced memory access patterns.
//
// Multi-GPU:
// - Memset executes on device owning the memory.
// - Cross-device dependencies handled automatically.
//
// Warning: Destination address captured at creation.
// Ensure memory remains valid for all graph launches.
//
// See also: hipGraphAddMemcpyNode, hipGraphAddKernelNode,
//           hipMemsetAsync, hipGraphMemsetNodeSetParams.
HIPAPI hipError_t hipGraphAddMemsetNode(hipGraphNode_t* pGraphNode,
                                        hipGraph_t graph,
                                        const hipGraphNode_t* pDependencies,
                                        size_t numDependencies,
                                        const void* pMemsetParams) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!pGraphNode || !graph || !pMemsetParams ||
      (numDependencies > 0 && !pDependencies)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!iree_hip_graph_handle_is_live(graph)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_graph_t* stream_graph = (iree_hal_streaming_graph_t*)graph;
  const hipMemsetParams* params = (const hipMemsetParams*)pMemsetParams;

  // Convert dependencies.
  iree_hal_streaming_graph_node_t** deps =
      (numDependencies > 0 && pDependencies)
          ? (iree_hal_streaming_graph_node_t**)pDependencies
          : NULL;

  iree_hal_streaming_graph_node_t* node = NULL;
  if (!params->dst || params->width == 0 || params->height == 0 ||
      (params->elementSize != 1 && params->elementSize != 2 &&
       params->elementSize != 4)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_host_size_t row_bytes = 0;
  if (IREE_UNLIKELY(!iree_host_size_checked_mul(
          params->width, params->elementSize, &row_bytes))) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  const size_t pitch = params->pitch ? params->pitch : row_bytes;
  if ((uintptr_t)params->dst % params->elementSize != 0 ||
      (params->height > 1 &&
       (pitch < row_bytes || pitch % params->elementSize != 0))) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_host_size_t leading_rows = params->height - 1;
  iree_host_size_t leading_size = 0;
  iree_host_size_t total_size = 0;
  if (IREE_UNLIKELY(
          !iree_host_size_checked_mul(leading_rows, pitch, &leading_size) ||
          !iree_host_size_checked_add(leading_size, row_bytes, &total_size) ||
          total_size % params->elementSize != 0)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  const iree_host_size_t memset_count = total_size / params->elementSize;

  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_graph_add_fill_ptr_node(
          stream_graph, deps, numDependencies,
          (iree_hal_streaming_deviceptr_t)params->dst, params->value,
          params->elementSize, memset_count, &node),
      hipErrorInvalidValue);
  iree_hal_streaming_graph_node_memset(node)->hip_dst = params->dst;
  iree_hip_graph_set_memset_geometry(node, params->width, params->height,
                                     params->pitch);

  *pGraphNode = (hipGraphNode_t)node;
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Adds a host callback node to a graph.
//
// Parameters:
//  - pGraphNode: [OUT] Pointer to receive the created node handle.
//  - graph: [IN] Graph to add the node to.
//  - pDependencies: [IN] Array of nodes this node depends on (can be NULL).
//  - numDependencies: [IN] Number of dependencies.
//  - pNodeParams: [IN] Host node parameters (hipHostNodeParams structure).
//
// Returns:
//  - hipSuccess: Node added successfully.
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorMemoryAllocation: Insufficient memory.
//
// Synchronization: Host callback blocks graph execution.
//
// Host node parameters (hipHostNodeParams):
// - fn: Host function to call.
// - userData: User data passed to callback.
//
// Callback signature:
// ```c
// void hostFunction(void* userData);
// ```
//
// Callback behavior:
// - Executes on host when dependencies complete.
// - Blocks graph execution until callback returns.
// - Runs on runtime thread, not application thread.
// - Can make HIP API calls except synchronization.
//
// Restrictions in callback:
// - Cannot call hipStreamSynchronize().
// - Cannot call hipDeviceSynchronize().
// - Cannot wait on events from same graph.
// - Should complete quickly to avoid stalls.
//
// Use cases:
// - CPU computation between GPU operations.
// - Logging or debugging within graphs.
// - Dynamic parameter updates.
// - Resource management.
//
// Performance considerations:
// - Host nodes serialize graph execution.
// - Long callbacks hurt GPU utilization.
// - Consider async alternatives when possible.
//
// Multi-GPU:
// - Callback executes once regardless of devices.
// - Can access resources from multiple devices.
//
// Warning: Avoid heavy computation in callbacks.
// Graph execution stalls until callback completes.
//
// See also: hipGraphAddKernelNode, hipLaunchHostFunc,
//           hipGraphHostNodeSetParams.
HIPAPI hipError_t hipGraphAddHostNode(hipGraphNode_t* pGraphNode,
                                      hipGraph_t graph,
                                      const hipGraphNode_t* pDependencies,
                                      size_t numDependencies,
                                      const void* pNodeParams) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!pGraphNode || !graph || !pNodeParams ||
      (numDependencies > 0 && !pDependencies)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!iree_hip_graph_handle_is_live(graph)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_graph_t* stream_graph = (iree_hal_streaming_graph_t*)graph;
  const hipHostNodeParams* params = (const hipHostNodeParams*)pNodeParams;
  if (!params->fn) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Convert dependencies.
  iree_hal_streaming_graph_node_t** deps =
      (numDependencies > 0 && pDependencies)
          ? (iree_hal_streaming_graph_node_t**)pDependencies
          : NULL;

  // Add host node to graph.
  iree_hal_streaming_graph_node_t* node = NULL;
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_graph_add_host_call_node(
          stream_graph, deps, numDependencies, (void (*)(void*))params->fn,
          params->userData, &node),
      hipErrorInvalidValue);

  *pGraphNode = (hipGraphNode_t)node;
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Adds an empty node for synchronization to a graph.
//
// Parameters:
//  - pGraphNode: [OUT] Pointer to receive the created node handle.
//  - graph: [IN] Graph to add the node to.
//  - pDependencies: [IN] Array of nodes this node depends on (can be NULL).
//  - numDependencies: [IN] Number of dependencies.
//
// Returns:
//  - hipSuccess: Node added successfully.
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorMemoryAllocation: Insufficient memory.
//
// Synchronization: Empty nodes are pure synchronization points.
//
// Empty node behavior:
// - No operation performed.
// - Only waits for dependencies.
// - Acts as synchronization barrier.
// - Zero runtime overhead.
//
// Use cases:
// - Join multiple parallel paths.
// - Create synchronization points.
// - Simplify complex dependencies.
// - Graph structure organization.
//
// Dependency patterns:
// - Fan-in: Multiple nodes converge to empty node.
// - Fan-out: Empty node fans out to multiple nodes.
// - Barrier: Forces serialization point.
//
// Graph optimization:
// - May be optimized away if redundant.
// - Helps graph analysis and scheduling.
// - No device resources required.
//
// Multi-GPU:
// - Synchronizes across device boundaries.
// - Useful for cross-device coordination.
//
// Example:
// ```c
// // Create barrier after parallel operations
// hipGraphNode_t nodes[] = {kernel1, kernel2, kernel3};
// hipGraphNode_t barrier;
// hipGraphAddEmptyNode(&barrier, graph, nodes, 3);
// ```
//
// See also: hipGraphAddKernelNode, hipGraphNodeGetType,
//           hipGraphNodeGetDependencies.
HIPAPI hipError_t hipGraphAddEmptyNode(hipGraphNode_t* pGraphNode,
                                       hipGraph_t graph,
                                       const hipGraphNode_t* pDependencies,
                                       size_t numDependencies) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!pGraphNode || !graph) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (numDependencies > 0 && !pDependencies) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_graph_t* stream_graph = (iree_hal_streaming_graph_t*)graph;

  // Convert dependencies.
  iree_hal_streaming_graph_node_t** deps =
      (numDependencies > 0 && pDependencies)
          ? (iree_hal_streaming_graph_node_t**)pDependencies
          : NULL;

  // Empty nodes are just synchronization points.
  iree_hal_streaming_graph_node_t* node = NULL;
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_graph_add_empty_node(stream_graph, deps,
                                              numDependencies, &node),
      hipErrorInvalidValue);

  *pGraphNode = (hipGraphNode_t)node;
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets all nodes from a graph.
//
// Parameters:
//  - graph: [IN] Graph to query nodes from.
//  - pNodes: [OUT] Array to store node pointers (optional).
//  - numNodes: [IN/OUT] Size of pNodes array on input, actual count on output.
//
// Returns:
//  - hipSuccess: Nodes retrieved successfully.
//  - hipErrorInvalidValue: Invalid graph or numNodes is NULL.
//
// Query behavior:
// - If pNodes is NULL, returns only the count in *numNodes.
// - If pNodes is non-NULL, fills array up to *numNodes elements.
// - Always updates *numNodes with actual node count.
//
// Usage pattern:
// ```c
// // Query count first.
// size_t nodeCount = 0;
// hipGraphGetNodes(graph, NULL, &nodeCount);
//
// // Allocate and get nodes.
// hipGraphNode_t* nodes = malloc(nodeCount * sizeof(hipGraphNode_t));
// hipGraphGetNodes(graph, nodes, &nodeCount);
// ```
//
// Node ordering:
// - No guaranteed order (implementation defined).
// - May differ between calls.
// - Includes all node types.
//
// Memory management:
// - Caller allocates pNodes array.
// - Node pointers remain valid until graph destruction.
//
// Thread safety:
// - Safe to call concurrently for same graph.
// - Graph must not be modified during call.
//
// See also: hipGraphGetRootNodes, hipGraphNodeGetType,
//           hipGraphNodeGetDependencies.
static bool iree_hip_graph_node_is_hidden(
    const iree_hal_streaming_graph_node_t* node) {
  return node && (node->flags & IREE_HAL_STREAMING_GRAPH_NODE_FLAG_HIDDEN) != 0;
}

static bool iree_hip_graph_edge_is_hidden(
    const iree_hal_streaming_graph_node_t* from,
    const iree_hal_streaming_graph_node_t* to) {
  return iree_hip_graph_node_is_hidden(from) ||
         iree_hip_graph_node_is_hidden(to);
}

HIPAPI hipError_t hipGraphGetNodes(hipGraph_t graph, hipGraphNode_t* pNodes,
                                   size_t* numNodes) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!graph || !numNodes) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_graph_t* stream_graph = (iree_hal_streaming_graph_t*)graph;

  size_t total_count = 0;
  for (iree_hal_streaming_node_block_t* block = stream_graph->node_blocks;
       block; block = block->next) {
    for (size_t i = 0; i < block->count; ++i) {
      if (!iree_hip_graph_node_is_hidden(block->nodes[i])) {
        ++total_count;
      }
    }
  }

  // Get nodes from the graph (up to the requested count).
  if (pNodes != NULL) {
    const size_t requested_count = *numNodes;
    const size_t copied_count =
        total_count < requested_count ? total_count : requested_count;
    size_t copied_index = 0;
    for (iree_hal_streaming_node_block_t* block = stream_graph->node_blocks;
         block && copied_index < copied_count; block = block->next) {
      for (size_t i = 0; i < block->count && copied_index < copied_count; ++i) {
        if (iree_hip_graph_node_is_hidden(block->nodes[i])) {
          continue;
        }
        pNodes[copied_index++] = (hipGraphNode_t)block->nodes[i];
      }
    }
    for (size_t i = copied_count; i < requested_count; ++i) {
      pNodes[i] = NULL;
    }
    *numNodes = copied_count;
  } else {
    *numNodes = total_count;
  }
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Adds an event record node to a graph.
HIPAPI hipError_t
hipGraphAddEventRecordNode(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                           const hipGraphNode_t* pDependencies,
                           size_t numDependencies, hipEvent_t event) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!pGraphNode || !graph || !event) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (numDependencies > 0 && !pDependencies) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!iree_hip_graph_handle_is_live(graph)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_event_t* streaming_event = NULL;
  hipError_t event_result =
      iree_hip_event_lookup_retain(event, &streaming_event);
  if (event_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(event_result);
  }
  iree_hal_streaming_graph_node_t* node = NULL;
  iree_status_t status = iree_hal_streaming_graph_add_event_node(
      (iree_hal_streaming_graph_t*)graph,
      (iree_hal_streaming_graph_node_t**)pDependencies, numDependencies,
      IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_RECORD, streaming_event, &node);
  iree_hal_streaming_event_release(streaming_event);
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(z0, status, hipErrorInvalidValue);
  *pGraphNode = (hipGraphNode_t)node;
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Adds an event wait node to a graph.
HIPAPI hipError_t hipGraphAddEventWaitNode(hipGraphNode_t* pGraphNode,
                                           hipGraph_t graph,
                                           const hipGraphNode_t* pDependencies,
                                           size_t numDependencies,
                                           hipEvent_t event) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!pGraphNode || !graph || !event) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (numDependencies > 0 && !pDependencies) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!iree_hip_graph_handle_is_live(graph)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_event_t* streaming_event = NULL;
  hipError_t event_result =
      iree_hip_event_lookup_retain(event, &streaming_event);
  if (event_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(event_result);
  }
  iree_hal_streaming_graph_node_t* node = NULL;
  iree_status_t status = iree_hal_streaming_graph_add_event_node(
      (iree_hal_streaming_graph_t*)graph,
      (iree_hal_streaming_graph_node_t**)pDependencies, numDependencies,
      IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_WAIT, streaming_event, &node);
  iree_hal_streaming_event_release(streaming_event);
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(z0, status, hipErrorInvalidValue);
  *pGraphNode = (hipGraphNode_t)node;
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Adds dependencies between nodes in a graph.
HIPAPI hipError_t hipGraphAddDependencies(hipGraph_t graph,
                                          const hipGraphNode_t* from,
                                          const hipGraphNode_t* to,
                                          size_t numDependencies) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!graph) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (numDependencies == 0) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }
  if (!from || !to) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_graph_t* stream_graph = (iree_hal_streaming_graph_t*)graph;

  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_graph_add_dependencies(
          stream_graph, (iree_hal_streaming_graph_node_t**)from,
          (iree_hal_streaming_graph_node_t**)to, numDependencies),
      hipErrorInvalidValue);

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Removes dependencies between nodes in a graph.
HIPAPI hipError_t hipGraphRemoveDependencies(hipGraph_t graph,
                                             const hipGraphNode_t* from,
                                             const hipGraphNode_t* to,
                                             size_t numDependencies) {
  HIP_API_BEGIN();
  if (!graph) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  HIP_RETURN_STATUS(iree_hal_streaming_graph_remove_dependencies(
                        (iree_hal_streaming_graph_t*)graph,
                        (iree_hal_streaming_graph_node_t**)from,
                        (iree_hal_streaming_graph_node_t**)to, numDependencies),
                    hipErrorInvalidValue);
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets edges in a graph.
HIPAPI hipError_t hipGraphGetEdges(hipGraph_t graph, hipGraphNode_t* from,
                                   hipGraphNode_t* to, size_t* numEdges) {
  HIP_API_BEGIN();
  if (!graph || !numEdges || (!from && to) || (from && !to)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_graph_t* stream_graph = (iree_hal_streaming_graph_t*)graph;
  const size_t capacity = from && to ? *numEdges : 0;
  size_t edge_count = 0;
  size_t copied_count = 0;

  for (iree_hal_streaming_node_block_t* block = stream_graph->node_blocks;
       block; block = block->next) {
    for (size_t i = 0; i < block->count; ++i) {
      iree_hal_streaming_graph_node_t* node = block->nodes[i];
      if (iree_hip_graph_node_is_hidden(node)) {
        continue;
      }
      for (uint32_t j = 0; j < node->dependency_count; ++j) {
        if (iree_hip_graph_edge_is_hidden(
                iree_hal_streaming_graph_node_dependencies(node)[j], node)) {
          continue;
        }
        if (copied_count < capacity) {
          from[copied_count] =
              (hipGraphNode_t)iree_hal_streaming_graph_node_dependencies(
                  node)[j];
          to[copied_count] = (hipGraphNode_t)node;
          ++copied_count;
        }
        ++edge_count;
      }

      for (const iree_hal_streaming_graph_dependency_t* edge =
               iree_hal_streaming_graph_additional_dependencies(node);
           edge; edge = edge->next) {
        if (iree_hip_graph_edge_is_hidden(edge->from, node)) {
          continue;
        }
        if (copied_count < capacity) {
          from[copied_count] = (hipGraphNode_t)edge->from;
          to[copied_count] = (hipGraphNode_t)node;
          ++copied_count;
        }
        ++edge_count;
      }
    }
  }

  if (!from) {
    *numEdges = edge_count;
  } else if (capacity > edge_count) {
    for (size_t i = edge_count; i < capacity; ++i) {
      from[i] = NULL;
      to[i] = NULL;
    }
    *numEdges = edge_count;
  }
  HIP_RETURN_ERROR(hipSuccess);
}

// Copy helpers are the only hidden nodes. Without them, dependency presence
// alone determines roots; no predecessor handle or flag needs to be read.
static bool iree_hip_graph_node_is_root(
    const iree_hal_streaming_graph_node_t* node, bool has_copy_helpers) {
  if (!has_copy_helpers) {
    return node->dependency_count == 0 && !node->additional_dependencies;
  }
  if (iree_hip_graph_node_is_hidden(node)) {
    return false;
  }
  for (uint32_t i = 0; i < node->dependency_count; ++i) {
    if (!iree_hip_graph_node_is_hidden(
            iree_hal_streaming_graph_node_dependencies(node)[i])) {
      return false;
    }
  }
  for (const iree_hal_streaming_graph_dependency_t* dependency =
           iree_hal_streaming_graph_additional_dependencies(node);
       dependency; dependency = dependency->next) {
    if (!iree_hip_graph_node_is_hidden(dependency->from)) {
      return false;
    }
  }
  return true;
}

// Gets root nodes (nodes with no dependencies) in a graph.
HIPAPI hipError_t hipGraphGetRootNodes(hipGraph_t graph,
                                       hipGraphNode_t* pRootNodes,
                                       size_t* pNumRootNodes) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!graph || !pNumRootNodes) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_graph_t* stream_graph = (iree_hal_streaming_graph_t*)graph;

  const bool has_copy_helpers = stream_graph->copy_helper_count != 0;
  const size_t capacity = pRootNodes ? *pNumRootNodes : 0;
  size_t root_count = 0;
  size_t copied_count = 0;
  for (iree_hal_streaming_node_block_t* block = stream_graph->node_blocks;
       block; block = block->next) {
    for (size_t i = 0; i < block->count; ++i) {
      iree_hal_streaming_graph_node_t* node = block->nodes[i];
      if (!iree_hip_graph_node_is_root(node, has_copy_helpers)) {
        continue;
      }
      if (copied_count < capacity) {
        pRootNodes[copied_count++] = (hipGraphNode_t)node;
      }
      ++root_count;
    }
  }

  // If pRootNodes is NULL, just return the count.
  if (!pRootNodes) {
    *pNumRootNodes = root_count;
  } else if (capacity > root_count) {
    for (size_t i = root_count; i < capacity; ++i) {
      pRootNodes[i] = NULL;
    }
    *pNumRootNodes = root_count;
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets dependencies of a node.
HIPAPI hipError_t hipGraphNodeGetDependencies(hipGraphNode_t node,
                                              hipGraphNode_t* pDependencies,
                                              size_t* pNumDependencies) {
  HIP_API_BEGIN();
  if (!node || !pNumDependencies) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  iree_hal_streaming_graph_t* graph = stream_node->graph;
  if (!graph || iree_hip_graph_node_is_hidden(stream_node)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  const size_t capacity = pDependencies ? *pNumDependencies : 0;
  size_t dependency_count = 0;
  size_t copied_count = 0;
  for (uint32_t i = 0; i < stream_node->dependency_count; ++i) {
    if (iree_hip_graph_edge_is_hidden(
            iree_hal_streaming_graph_node_dependencies(stream_node)[i],
            stream_node)) {
      continue;
    }
    if (copied_count < capacity) {
      pDependencies[copied_count] =
          (hipGraphNode_t)iree_hal_streaming_graph_node_dependencies(
              stream_node)[i];
      ++copied_count;
    }
    ++dependency_count;
  }
  for (const iree_hal_streaming_graph_dependency_t* edge =
           iree_hal_streaming_graph_additional_dependencies(stream_node);
       edge; edge = edge->next) {
    if (iree_hip_graph_edge_is_hidden(edge->from, stream_node)) {
      continue;
    }
    if (copied_count < capacity) {
      pDependencies[copied_count] = (hipGraphNode_t)edge->from;
      ++copied_count;
    }
    ++dependency_count;
  }

  if (!pDependencies) {
    *pNumDependencies = dependency_count;
  } else if (capacity > dependency_count) {
    for (size_t i = dependency_count; i < capacity; ++i) {
      pDependencies[i] = NULL;
    }
    *pNumDependencies = dependency_count;
  }
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets dependent nodes of a node.
HIPAPI hipError_t hipGraphNodeGetDependentNodes(hipGraphNode_t node,
                                                hipGraphNode_t* pDependentNodes,
                                                size_t* pNumDependentNodes) {
  HIP_API_BEGIN();
  if (!node || !pNumDependentNodes) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  iree_hal_streaming_graph_t* graph = stream_node->graph;
  if (!graph || iree_hip_graph_node_is_hidden(stream_node)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  const size_t capacity = pDependentNodes ? *pNumDependentNodes : 0;
  size_t dependent_count = 0;
  size_t copied_count = 0;
  for (iree_hal_streaming_node_block_t* block = graph->node_blocks; block;
       block = block->next) {
    for (size_t i = 0; i < block->count; ++i) {
      iree_hal_streaming_graph_node_t* candidate = block->nodes[i];
      if (iree_hip_graph_node_is_hidden(candidate)) {
        continue;
      }
      for (uint32_t j = 0; j < candidate->dependency_count; ++j) {
        if (iree_hal_streaming_graph_node_dependencies(candidate)[j] !=
            stream_node) {
          continue;
        }
        if (iree_hip_graph_edge_is_hidden(stream_node, candidate)) {
          continue;
        }
        if (copied_count < capacity) {
          pDependentNodes[copied_count] = (hipGraphNode_t)candidate;
          ++copied_count;
        }
        ++dependent_count;
        break;
      }

      for (const iree_hal_streaming_graph_dependency_t* edge =
               iree_hal_streaming_graph_additional_dependencies(candidate);
           edge; edge = edge->next) {
        if (edge->from != stream_node) {
          continue;
        }
        if (iree_hip_graph_edge_is_hidden(edge->from, candidate)) {
          continue;
        }
        if (copied_count < capacity) {
          pDependentNodes[copied_count] = (hipGraphNode_t)candidate;
          ++copied_count;
        }
        ++dependent_count;
      }
    }
  }

  if (!pDependentNodes) {
    *pNumDependentNodes = dependent_count;
  } else if (capacity > dependent_count) {
    for (size_t i = dependent_count; i < capacity; ++i) {
      pDependentNodes[i] = NULL;
    }
    *pNumDependentNodes = dependent_count;
  }
  HIP_RETURN_ERROR(hipSuccess);
}

static hipGraphNodeType iree_hip_graph_node_type(
    const iree_hal_streaming_graph_node_t* node) {
  if (iree_hip_graph_node_is_visible_memcpy_host_call(node)) {
    return hipGraphNodeTypeMemcpy;
  }
  switch (node->type) {
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_KERNEL:
      return hipGraphNodeTypeKernel;
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEMCPY:
      return hipGraphNodeTypeMemcpy;
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEMSET:
      return hipGraphNodeTypeMemset;
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_HOST_CALL:
      return hipGraphNodeTypeHost;
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_GRAPH:
      return hipGraphNodeTypeGraph;
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_WAIT:
      return hipGraphNodeTypeWaitEvent;
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_RECORD:
      return hipGraphNodeTypeEventRecord;
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEM_ALLOC:
      return hipGraphNodeTypeMemAlloc;
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEM_FREE:
      return hipGraphNodeTypeMemFree;
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_BATCH_MEM_OP:
      return hipGraphNodeTypeBatchMemOp;
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EMPTY:
    default:
      return hipGraphNodeTypeEmpty;
  }
}

// Gets the type of a node.
HIPAPI hipError_t hipGraphNodeGetType(hipGraphNode_t node,
                                      hipGraphNodeType* pType) {
  HIP_API_BEGIN();
  if (!node || !pType) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  if (!stream_node->graph || iree_hip_graph_node_is_hidden(stream_node)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *pType = iree_hip_graph_node_type(stream_node);
  HIP_RETURN_ERROR(hipSuccess);
}

// Destroys a graph node.
HIPAPI hipError_t hipGraphDestroyNode(hipGraphNode_t node) {
  HIP_API_BEGIN();
  HIP_RETURN_STATUS(iree_hal_streaming_graph_destroy_node(
      (iree_hal_streaming_graph_node_t*)node));
  HIP_RETURN_ERROR(hipSuccess);
}

// Clones a graph.
HIPAPI hipError_t hipGraphClone(hipGraph_t* pGraphClone,
                                hipGraph_t originalGraph) {
  HIP_API_BEGIN();
  if (!pGraphClone || !originalGraph) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *pGraphClone = NULL;
  if (!iree_hip_graph_handle_is_live(originalGraph)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_t* clone_graph = NULL;
  HIP_RETURN_STATUS(
      iree_hal_streaming_graph_clone(
          (iree_hal_streaming_graph_t*)originalGraph,
          IREE_HAL_STREAMING_GRAPH_CLONE_MODE_TEMPLATE, &clone_graph),
      hipErrorInvalidValue);
  if (!iree_hip_live_graph_register((hipGraph_t)clone_graph,
                                    IREE_HIP_GRAPH_HANDLE_OWNED)) {
    iree_hal_streaming_graph_release(clone_graph);
    HIP_RETURN_ERROR(hipErrorOutOfMemory);
  }
  *pGraphClone = (hipGraph_t)clone_graph;
  HIP_RETURN_ERROR(hipSuccess);
}

// Finds a node in a cloned graph.
HIPAPI hipError_t hipGraphNodeFindInClone(hipGraphNode_t* pNode,
                                          hipGraphNode_t originalNode,
                                          hipGraph_t clonedGraph) {
  HIP_API_BEGIN();
  if (!pNode || !originalNode || !clonedGraph) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!iree_hip_graph_handle_is_live(clonedGraph)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* source_node =
      (iree_hal_streaming_graph_node_t*)originalNode;
  if (!source_node->graph) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_graph_t* clone_graph =
      (iree_hal_streaming_graph_t*)clonedGraph;
  if (clone_graph->clone_source_graph_debug_id !=
      source_node->graph->debug_id) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  for (iree_hal_streaming_node_block_t* block = clone_graph->node_blocks; block;
       block = block->next) {
    for (iree_host_size_t i = 0; i < block->count; ++i) {
      iree_hal_streaming_graph_node_t* clone_node = block->nodes[i];
      if (clone_node->clone_source_node_index ==
          source_node->clone_source_node_index) {
        *pNode = (hipGraphNode_t)clone_node;
        HIP_RETURN_ERROR(hipSuccess);
      }
    }
  }

  HIP_RETURN_ERROR(hipErrorInvalidValue);
}

static const char* iree_hip_graph_debug_node_label(
    iree_hal_streaming_graph_node_type_t type) {
  switch (type) {
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_KERNEL:
      return "KERNEL";
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEMCPY:
      return "MEMCPY";
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEMSET:
      return "MEMSET";
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_HOST_CALL:
      return "HOST";
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_GRAPH:
      return "GRAPH";
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_WAIT:
      return "EVENT_WAIT";
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_RECORD:
      return "EVENT_RECORD";
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEM_ALLOC:
      return "MEM_ALLOC";
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEM_FREE:
      return "MEM_FREE";
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_BATCH_MEM_OP:
      return "BATCH_MEM_OP";
    case IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EMPTY:
    default:
      return "EMPTY";
  }
}

static const char* iree_hip_graph_debug_memcpy_direction(
    const iree_hal_streaming_graph_node_t* node) {
  const bool src_array =
      iree_hal_streaming_graph_node_memcpy(node)->hip_driver.valid &&
      iree_hal_streaming_graph_node_memcpy(node)->hip_driver.src_array;
  const bool dst_array =
      iree_hal_streaming_graph_node_memcpy(node)->hip_driver.valid &&
      iree_hal_streaming_graph_node_memcpy(node)->hip_driver.dst_array;
  switch ((hipMemcpyKind)iree_hal_streaming_graph_node_memcpy(node)->hip_kind) {
    case hipMemcpyHostToHost:
      return "HtoH";
    case hipMemcpyHostToDevice:
      return dst_array ? "HtoA" : "HtoD";
    case hipMemcpyDeviceToHost:
      return src_array ? "AtoH" : "DtoH";
    case hipMemcpyDeviceToDevice:
      if (src_array && dst_array) {
        return "AtoA";
      }
      if (src_array) {
        return "AtoD";
      }
      if (dst_array) {
        return "DtoA";
      }
      return "DtoD";
    case hipMemcpyDefault:
    default:
      return "Default";
  }
}

static int iree_hip_graph_debug_write_dot_graph(
    FILE* file, const iree_hal_streaming_graph_t* graph) {
  if (fprintf(file, "  subgraph cluster_%llu {\n",
              (unsigned long long)graph->debug_id) < 0 ||
      fprintf(file, "    label=\"graph_%llu\";\n",
              (unsigned long long)graph->debug_id) < 0) {
    return -1;
  }

  for (iree_hal_streaming_node_block_t* block = graph->node_blocks; block;
       block = block->next) {
    for (iree_host_size_t i = 0; i < block->count; ++i) {
      const iree_hal_streaming_graph_node_t* node = block->nodes[i];
      if (iree_hip_graph_node_is_hidden(node)) {
        continue;
      }
      if (node->type == IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEMCPY) {
        if (fprintf(file,
                    "    \"graph_%llu_node_%llu\"[label=\"MEMCPY %s\"];\n",
                    (unsigned long long)node->graph->debug_id,
                    (unsigned long long)node->debug_id,
                    iree_hip_graph_debug_memcpy_direction(node)) < 0) {
          return -1;
        }
      } else {
        if (fprintf(file, "    \"graph_%llu_node_%llu\"[label=\"%s\"];\n",
                    (unsigned long long)node->graph->debug_id,
                    (unsigned long long)node->debug_id,
                    iree_hip_graph_debug_node_label(node->type)) < 0) {
          return -1;
        }
      }
    }
  }

  for (iree_hal_streaming_node_block_t* block = graph->node_blocks; block;
       block = block->next) {
    for (iree_host_size_t i = 0; i < block->count; ++i) {
      const iree_hal_streaming_graph_node_t* node = block->nodes[i];
      if (iree_hip_graph_node_is_hidden(node)) {
        continue;
      }
      for (uint32_t j = 0; j < node->dependency_count; ++j) {
        const iree_hal_streaming_graph_node_t* dependency =
            iree_hal_streaming_graph_node_dependencies(node)[j];
        if (iree_hip_graph_edge_is_hidden(dependency, node)) {
          continue;
        }
        if (fprintf(file,
                    "    \"graph_%llu_node_%llu\" -> "
                    "\"graph_%llu_node_%llu\";\n",
                    (unsigned long long)dependency->graph->debug_id,
                    (unsigned long long)dependency->debug_id,
                    (unsigned long long)node->graph->debug_id,
                    (unsigned long long)node->debug_id) < 0) {
          return -1;
        }
      }

      for (const iree_hal_streaming_graph_dependency_t* edge =
               iree_hal_streaming_graph_additional_dependencies(node);
           edge; edge = edge->next) {
        if (iree_hip_graph_edge_is_hidden(edge->from, node)) {
          continue;
        }
        if (fprintf(file,
                    "    \"graph_%llu_node_%llu\" -> "
                    "\"graph_%llu_node_%llu\";\n",
                    (unsigned long long)edge->from->graph->debug_id,
                    (unsigned long long)edge->from->debug_id,
                    (unsigned long long)node->graph->debug_id,
                    (unsigned long long)node->debug_id) < 0) {
          return -1;
        }
      }
    }
  }

  for (iree_hal_streaming_node_block_t* block = graph->node_blocks; block;
       block = block->next) {
    for (iree_host_size_t i = 0; i < block->count; ++i) {
      const iree_hal_streaming_graph_node_t* node = block->nodes[i];
      if (iree_hip_graph_node_is_hidden(node) ||
          node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_GRAPH) {
        continue;
      }
      if (iree_hip_graph_debug_write_dot_graph(
              file, iree_hal_streaming_graph_node_child_graph(node)->graph) !=
          0) {
        return -1;
      }
    }
  }

  return fprintf(file, "  }\n") < 0 ? -1 : 0;
}

// Prints a graph in DOT format for debugging.
HIPAPI hipError_t hipGraphDebugDotPrint(hipGraph_t graph, const char* path,
                                        unsigned int flags) {
  HIP_API_BEGIN();
  (void)flags;
  if (!graph || !path || !iree_hip_graph_handle_is_live(graph)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (path[0] == '\0') {
    HIP_RETURN_ERROR(hipErrorOperatingSystem);
  }

  FILE* file = fopen(path, "w");
  if (!file) {
    HIP_RETURN_ERROR(hipErrorOperatingSystem);
  }

  const iree_hal_streaming_graph_t* stream_graph =
      (const iree_hal_streaming_graph_t*)graph;
  int result = fprintf(file, "digraph hip_graph {\n");
  if (result >= 0) {
    result = iree_hip_graph_debug_write_dot_graph(file, stream_graph);
  }
  if (result >= 0 && fprintf(file, "}\n") < 0) {
    result = -1;
  }
  if (fclose(file) != 0) {
    result = -1;
  }
  if (result < 0) {
    HIP_RETURN_ERROR(hipErrorOperatingSystem);
  }
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphAddChildGraphNode(hipGraphNode_t* pGraphNode,
                                            hipGraph_t graph,
                                            const hipGraphNode_t* pDependencies,
                                            size_t numDependencies,
                                            hipGraph_t childGraph) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!pGraphNode || !graph || !childGraph) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *pGraphNode = NULL;
  if (numDependencies > 0 && !pDependencies) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!iree_hip_graph_handle_is_live(graph) ||
      !iree_hip_graph_handle_is_live(childGraph)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_graph_node_t* node = NULL;
  HIP_RETURN_STATUS_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_graph_add_child_graph_node(
          (iree_hal_streaming_graph_t*)graph,
          (iree_hal_streaming_graph_node_t**)pDependencies, numDependencies,
          (iree_hal_streaming_graph_t*)childGraph, &node),
      hipErrorInvalidValue);
  *pGraphNode = (hipGraphNode_t)node;
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

static hipError_t iree_hip_resolve_symbol_copy_range(const void* symbol,
                                                     size_t count,
                                                     size_t offset,
                                                     void** out_symbol_ptr) {
  *out_symbol_ptr = NULL;
  if (!symbol) {
    return hipErrorInvalidSymbol;
  }
  if (count == 0 || offset > SIZE_MAX - count) {
    return hipErrorInvalidValue;
  }

  size_t symbol_size = 0;
  hipError_t result = hipGetSymbolSize(&symbol_size, symbol);
  if (result != hipSuccess) {
    return result;
  }
  if (count > symbol_size || offset > symbol_size - count) {
    return hipErrorInvalidValue;
  }

  void* symbol_ptr = NULL;
  result = hipGetSymbolAddress(&symbol_ptr, symbol);
  if (result != hipSuccess) {
    return result;
  }
  *out_symbol_ptr = (uint8_t*)symbol_ptr + offset;
  return hipSuccess;
}

HIPAPI hipError_t hipGraphAddMemcpyNodeFromSymbol(
    hipGraphNode_t* pGraphNode, hipGraph_t graph,
    const hipGraphNode_t* pDependencies, size_t numDependencies, void* dst,
    const void* symbol, size_t count, size_t offset, hipMemcpyKind kind) {
  HIP_API_BEGIN();
  if (!pGraphNode || !graph || !dst || count == 0 ||
      (numDependencies > 0 && !pDependencies)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  void* symbol_ptr = NULL;
  hipError_t result =
      iree_hip_resolve_symbol_copy_range(symbol, count, offset, &symbol_ptr);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }

  hipMemcpyKind copy_kind =
      kind == hipMemcpyDefault ? hipMemcpyDeviceToHost : kind;
  HIP_RETURN_ERROR(hipGraphAddMemcpyNode1D(pGraphNode, graph, pDependencies,
                                           numDependencies, dst, symbol_ptr,
                                           count, copy_kind));
}

HIPAPI hipError_t hipGraphAddMemcpyNodeToSymbol(
    hipGraphNode_t* pGraphNode, hipGraph_t graph,
    const hipGraphNode_t* pDependencies, size_t numDependencies,
    const void* symbol, const void* src, size_t count, size_t offset,
    hipMemcpyKind kind) {
  HIP_API_BEGIN();
  if (!pGraphNode || !graph || !src || count == 0 ||
      (numDependencies > 0 && !pDependencies)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  void* symbol_ptr = NULL;
  hipError_t result =
      iree_hip_resolve_symbol_copy_range(symbol, count, offset, &symbol_ptr);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }

  hipMemcpyKind copy_kind =
      kind == hipMemcpyDefault ? hipMemcpyHostToDevice : kind;
  HIP_RETURN_ERROR(hipGraphAddMemcpyNode1D(pGraphNode, graph, pDependencies,
                                           numDependencies, symbol_ptr, src,
                                           count, copy_kind));
}

HIPAPI hipError_t hipGraphAddMemAllocNode(hipGraphNode_t* pGraphNode,
                                          hipGraph_t graph,
                                          const hipGraphNode_t* pDependencies,
                                          size_t numDependencies,
                                          void* allocParams) {
  HIP_API_BEGIN();
  if (!pGraphNode || !graph || !allocParams ||
      (numDependencies > 0 && !pDependencies)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!iree_hip_graph_handle_is_live(graph)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *pGraphNode = NULL;
  hipMemAllocNodeParams* params = (hipMemAllocNodeParams*)allocParams;
  params->dptr = NULL;

  int device_count = 0;
  hipError_t count_result = hipGetDeviceCount(&device_count);
  if (count_result != hipSuccess) {
    HIP_RETURN_ERROR(count_result);
  }
  if (params->bytesize == 0 ||
      params->poolProps.allocType != hipMemAllocationTypePinned ||
      params->poolProps.location.type != hipMemLocationTypeDevice ||
      params->poolProps.location.id < 0 ||
      params->poolProps.location.id >= device_count ||
      (params->accessDescCount > 0 && !params->accessDescs) ||
      params->accessDescCount > (size_t)device_count) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  for (size_t i = 0; i < params->accessDescCount; ++i) {
    const hipMemAccessDesc* desc = &params->accessDescs[i];
    if (desc->location.type != hipMemLocationTypeDevice ||
        desc->location.id < 0 || desc->location.id >= device_count ||
        (desc->flags != hipMemAccessFlagsProtNone &&
         desc->flags != hipMemAccessFlagsProtRead &&
         desc->flags != hipMemAccessFlagsProtReadWrite)) {
      HIP_RETURN_ERROR(hipErrorInvalidValue);
    }
  }

  iree_hal_streaming_graph_t* stream_graph = (iree_hal_streaming_graph_t*)graph;
  iree_host_size_t access_desc_size = 0;
  iree_host_size_t metadata_size = sizeof(*params);
  if (params->accessDescCount > 0) {
    if (IREE_UNLIKELY(!iree_host_size_checked_mul(params->accessDescCount,
                                                  sizeof(*params->accessDescs),
                                                  &access_desc_size) ||
                      !iree_host_size_checked_add(
                          metadata_size, access_desc_size, &metadata_size))) {
      HIP_RETURN_ERROR(hipErrorOutOfMemory);
    }
  }
  uint8_t* metadata_storage = NULL;
  iree_status_t metadata_status = iree_arena_allocate(
      &stream_graph->arena, metadata_size, (void**)&metadata_storage);
  if (!iree_status_is_ok(metadata_status)) {
    HIP_RETURN_STATUS(metadata_status, hipErrorOutOfMemory);
  }

  hrx_device_t devices[IREE_HAL_STREAMING_MAX_DEVICES];
  iree_hal_memory_access_t accesses[IREE_HAL_STREAMING_MAX_DEVICES];
  devices[0] = iree_hal_streaming_device_entry(params->poolProps.location.id)
                   ->hrx_device;
  accesses[0] = IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE;
  iree_host_size_t participant_count = 1;
  for (size_t i = 0; i < params->accessDescCount; ++i) {
    hrx_device_t device =
        iree_hal_streaming_device_entry(params->accessDescs[i].location.id)
            ->hrx_device;
    iree_host_size_t ordinal = 0;
    for (; ordinal < participant_count && devices[ordinal] != device;
         ++ordinal) {
    }
    if (ordinal == participant_count) {
      devices[participant_count++] = device;
    }
    accesses[ordinal] = (iree_hal_memory_access_t)params->accessDescs[i].flags;
  }
  iree_hal_streaming_graph_allocation_t* allocation = NULL;
  iree_status_t allocation_status = iree_hal_streaming_graph_allocation_create(
      stream_graph->context, params->bytesize, participant_count, devices,
      accesses, &allocation, &params->dptr);
  if (!iree_status_is_ok(allocation_status)) {
    HIP_RETURN_STATUS(allocation_status, hipErrorOutOfMemory);
  }

  hipMemAllocNodeParams* stored_params =
      (hipMemAllocNodeParams*)metadata_storage;
  *stored_params = *params;
  if (access_desc_size > 0) {
    hipMemAccessDesc* stored_descs =
        (hipMemAccessDesc*)(metadata_storage + sizeof(*params));
    memcpy(stored_descs, params->accessDescs, access_desc_size);
    stored_params->accessDescs = stored_descs;
  }

  const iree_hal_streaming_graph_mem_alloc_node_attrs_t attrs = {
      .params = stored_params,
      .params_size = metadata_size,
      .dptr = params->dptr,
      .bytesize = params->bytesize,
      .allocation = allocation,
  };
  iree_hal_streaming_graph_node_t* node = NULL;
  iree_status_t status = iree_hal_streaming_graph_add_mem_alloc_node(
      stream_graph, (iree_hal_streaming_graph_node_t**)pDependencies,
      numDependencies, &attrs, &node);
  if (!iree_status_is_ok(status)) {
    iree_hal_streaming_graph_allocation_release(allocation);
    params->dptr = NULL;
    HIP_RETURN_STATUS(status, hipErrorInvalidValue);
  }
  *pGraphNode = (hipGraphNode_t)node;
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphAddMemFreeNode(hipGraphNode_t* pGraphNode,
                                         hipGraph_t graph,
                                         const hipGraphNode_t* pDependencies,
                                         size_t numDependencies, void* dptr) {
  HIP_API_BEGIN();
  if (!pGraphNode || !graph || !dptr ||
      (numDependencies > 0 && !pDependencies)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!iree_hip_graph_handle_is_live(graph)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *pGraphNode = NULL;

  iree_hal_streaming_graph_t* stream_graph = (iree_hal_streaming_graph_t*)graph;
  iree_hal_streaming_graph_allocation_t* allocation = NULL;
  HIP_RETURN_STATUS(
      iree_hal_streaming_graph_allocation_lookup(
          stream_graph->context, (uint64_t)(uintptr_t)dptr, &allocation),
      hipErrorInvalidValue);
  if (!allocation) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  const iree_hal_streaming_graph_mem_free_node_attrs_t attrs = {
      .dptr = dptr,
      .allocation = allocation,
  };
  iree_hal_streaming_graph_node_t* node = NULL;
  iree_status_t status = iree_hal_streaming_graph_add_mem_free_node(
      stream_graph, (iree_hal_streaming_graph_node_t**)pDependencies,
      numDependencies, &attrs, &node);
  if (!iree_status_is_ok(status)) {
    iree_hal_streaming_graph_allocation_release(allocation);
    HIP_RETURN_STATUS(status, hipErrorInvalidValue);
  }
  *pGraphNode = (hipGraphNode_t)node;
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphAddNode(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                                  const hipGraphNode_t* pDependencies,
                                  size_t numDependencies,
                                  const void* nodeParams) {
  HIP_API_BEGIN();
  if (!pGraphNode || !graph || !nodeParams ||
      (numDependencies > 0 && !pDependencies)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!iree_hip_graph_handle_is_live(graph)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  const hipGraphNodeParams* params = (const hipGraphNodeParams*)nodeParams;
  switch (params->type) {
    case hipGraphNodeTypeKernel:
      HIP_RETURN_ERROR(hipGraphAddKernelNode(pGraphNode, graph, pDependencies,
                                             numDependencies, &params->kernel));
    case hipGraphNodeTypeMemcpy:
      HIP_RETURN_ERROR(hipGraphAddMemcpyNode(pGraphNode, graph, pDependencies,
                                             numDependencies,
                                             &params->memcpy.copyParams));
    case hipGraphNodeTypeMemset:
      HIP_RETURN_ERROR(hipGraphAddMemsetNode(pGraphNode, graph, pDependencies,
                                             numDependencies, &params->memset));
    case hipGraphNodeTypeHost:
      HIP_RETURN_ERROR(hipGraphAddHostNode(pGraphNode, graph, pDependencies,
                                           numDependencies, &params->host));
    case hipGraphNodeTypeGraph:
      HIP_RETURN_ERROR(hipGraphAddChildGraphNode(pGraphNode, graph,
                                                 pDependencies, numDependencies,
                                                 params->graph.graph));
    case hipGraphNodeTypeWaitEvent:
      HIP_RETURN_ERROR(hipGraphAddEventWaitNode(pGraphNode, graph,
                                                pDependencies, numDependencies,
                                                params->eventWait.event));
    case hipGraphNodeTypeEventRecord:
      HIP_RETURN_ERROR(hipGraphAddEventRecordNode(
          pGraphNode, graph, pDependencies, numDependencies,
          params->eventRecord.event));
    case hipGraphNodeTypeMemAlloc:
      HIP_RETURN_ERROR(hipGraphAddMemAllocNode(pGraphNode, graph, pDependencies,
                                               numDependencies,
                                               (void*)&params->alloc));
    case hipGraphNodeTypeMemFree:
      HIP_RETURN_ERROR(hipGraphAddMemFreeNode(pGraphNode, graph, pDependencies,
                                              numDependencies,
                                              params->free.dptr));
    default:
      *pGraphNode = NULL;
      HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
}

static hipError_t iree_hip_graph_validate_batch_mem_op_node_params(
    iree_hal_streaming_context_t* context,
    const hipBatchMemOpNodeParams* params,
    iree_host_size_t* out_param_array_size) {
  if (out_param_array_size) {
    *out_param_array_size = 0;
  }
  if (!params || !params->ctx || params->count == 0 || !params->paramArray ||
      params->count > 256 || params->flags != 0 ||
      params->ctx != (hipCtx_t)context) {
    return hipErrorInvalidValue;
  }
  iree_host_size_t param_array_size = 0;
  if (IREE_UNLIKELY(!iree_host_size_checked_mul(
          params->count, sizeof(*params->paramArray), &param_array_size))) {
    return hipErrorInvalidValue;
  }
  if (out_param_array_size) {
    *out_param_array_size = param_array_size;
  }
  return hipSuccess;
}

static hipError_t iree_hip_graph_copy_batch_mem_op_node_params(
    const iree_hal_streaming_graph_batch_mem_op_node_attrs_t* attrs,
    hipBatchMemOpNodeParams* out_params) {
  if (!attrs || !out_params || attrs->params_size != sizeof(*out_params) ||
      !attrs->params) {
    return hipErrorInvalidValue;
  }
  memcpy(out_params, attrs->params, sizeof(*out_params));
  out_params->paramArray = (hipStreamBatchMemOpParams*)attrs->param_array;
  return hipSuccess;
}

typedef struct iree_hip_graph_batch_mem_op_snapshot_t {
  // Opaque HIP node parameters with |paramArray| redirected into |storage|.
  hipBatchMemOpNodeParams params;
  // Copied opaque operation parameters.
  hipStreamBatchMemOpParams* param_array;
  // Copied semantic operations with retained targets.
  hrx_atomic_operation_t* operations;
  // Number of entries in |param_array| and |operations|.
  iree_host_size_t operation_count;
  // Number of bytes in |param_array|.
  iree_host_size_t param_array_size;
  // Single allocation backing the variable-length arrays above.
  void* storage;
} iree_hip_graph_batch_mem_op_snapshot_t;

static void iree_hip_graph_batch_mem_op_snapshot_deinitialize(
    iree_hip_graph_batch_mem_op_snapshot_t* snapshot) {
  for (iree_host_size_t i = 0; i < snapshot->operation_count; ++i) {
    hrx_buffer_release(snapshot->operations[i].target);
  }
  iree_allocator_free(iree_allocator_system(), snapshot->storage);
  memset(snapshot, 0, sizeof(*snapshot));
}

static iree_status_t iree_hip_graph_batch_mem_op_snapshot_initialize(
    const iree_hal_streaming_graph_batch_mem_op_node_attrs_t* attrs,
    iree_hip_graph_batch_mem_op_snapshot_t* out_snapshot) {
  memset(out_snapshot, 0, sizeof(*out_snapshot));
  if (IREE_UNLIKELY(!attrs ||
                    attrs->params_size != sizeof(out_snapshot->params) ||
                    !attrs->params || attrs->command.operation_count == 0 ||
                    !attrs->param_array || !attrs->command.operations)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "batch mem op node has invalid storage");
  }

  memcpy(&out_snapshot->params, attrs->params, sizeof(out_snapshot->params));
  iree_host_size_t param_array_size = 0;
  iree_host_size_t operations_size = 0;
  iree_host_size_t operations_offset = 0;
  iree_host_size_t total_size = 0;
  if (IREE_UNLIKELY(
          out_snapshot->params.count != attrs->command.operation_count ||
          !iree_host_size_checked_mul(attrs->command.operation_count,
                                      sizeof(*out_snapshot->param_array),
                                      &param_array_size) ||
          param_array_size != attrs->param_array_size ||
          !iree_host_size_checked_align(param_array_size, iree_max_align_t,
                                        &operations_offset) ||
          !iree_host_size_checked_mul(attrs->command.operation_count,
                                      sizeof(*out_snapshot->operations),
                                      &operations_size) ||
          !iree_host_size_checked_add(operations_offset, operations_size,
                                      &total_size))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "batch mem op node storage is inconsistent");
  }
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
      iree_allocator_system(), total_size, &out_snapshot->storage));
  out_snapshot->param_array = (hipStreamBatchMemOpParams*)out_snapshot->storage;
  out_snapshot->operations =
      (hrx_atomic_operation_t*)((uint8_t*)out_snapshot->storage +
                                operations_offset);
  out_snapshot->operation_count = attrs->command.operation_count;
  out_snapshot->param_array_size = param_array_size;
  memcpy(out_snapshot->param_array, attrs->param_array, param_array_size);
  memcpy(out_snapshot->operations, attrs->command.operations, operations_size);
  out_snapshot->params.paramArray = out_snapshot->param_array;
  for (iree_host_size_t i = 0; i < out_snapshot->operation_count; ++i) {
    hrx_buffer_retain(out_snapshot->operations[i].target);
  }
  return iree_ok_status();
}

HIPAPI hipError_t hipGraphAddBatchMemOpNode(hipGraphNode_t* pGraphNode,
                                            hipGraph_t graph,
                                            const hipGraphNode_t* pDependencies,
                                            size_t numDependencies,
                                            const void* nodeParams) {
  HIP_API_BEGIN();
  if (!pGraphNode || !graph || !nodeParams ||
      (numDependencies > 0 && !pDependencies)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *pGraphNode = NULL;
  if (!iree_hip_graph_handle_is_live(graph)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_t* stream_graph = (iree_hal_streaming_graph_t*)graph;
  const hipBatchMemOpNodeParams* params =
      (const hipBatchMemOpNodeParams*)nodeParams;
  iree_host_size_t param_array_size = 0;
  hipError_t result = iree_hip_graph_validate_batch_mem_op_node_params(
      stream_graph->context, params, &param_array_size);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }

  iree_hip_stream_value_prepared_batch_t batch;
  result = iree_hip_stream_value_prepared_batch_initialize(
      stream_graph->context, params->count, params->paramArray, &batch);
  if (result == hipSuccess && batch.contains_wait) {
    result = hipErrorNotSupported;
  }
  iree_status_t status = iree_ok_status();
  if (result == hipSuccess) {
    status = iree_hal_streaming_graph_add_batch_mem_op_node(
        stream_graph, (iree_hal_streaming_graph_node_t**)pDependencies,
        numDependencies, params, sizeof(*params), params->paramArray,
        param_array_size, batch.operations, batch.operation_count,
        (iree_hal_streaming_graph_node_t**)pGraphNode);
    result = iree_status_to_hip_result(status);
  }
  iree_hip_stream_value_prepared_batch_deinitialize(&batch);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipGraphBatchMemOpNodeGetParams(hipGraphNode_t node,
                                                  void* nodeParams) {
  HIP_API_BEGIN();
  if (!node || !nodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_BATCH_MEM_OP) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t result = iree_hip_graph_copy_batch_mem_op_node_params(
      iree_hal_streaming_graph_node_batch_mem_op(stream_node),
      (hipBatchMemOpNodeParams*)nodeParams);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipGraphBatchMemOpNodeSetParams(hipGraphNode_t node,
                                                  const void* nodeParams) {
  HIP_API_BEGIN();
  if (!node || !nodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_BATCH_MEM_OP) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  const hipBatchMemOpNodeParams* params =
      (const hipBatchMemOpNodeParams*)nodeParams;
  iree_host_size_t param_array_size = 0;
  hipError_t validate_result = iree_hip_graph_validate_batch_mem_op_node_params(
      stream_node->graph->context, params, &param_array_size);
  if (validate_result != hipSuccess) {
    HIP_RETURN_ERROR(validate_result);
  }
  iree_hip_stream_value_prepared_batch_t batch;
  hipError_t result = iree_hip_stream_value_prepared_batch_initialize(
      stream_node->graph->context, params->count, params->paramArray, &batch);
  if (result == hipSuccess && batch.contains_wait) {
    result = hipErrorNotSupported;
  }
  if (result == hipSuccess) {
    iree_status_t status =
        iree_hal_streaming_graph_set_batch_mem_op_node_params(
            stream_node, params, sizeof(*params), params->paramArray,
            param_array_size, batch.operations, batch.operation_count);
    result = iree_status_to_hip_result(status);
  }
  iree_hip_stream_value_prepared_batch_deinitialize(&batch);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipGraphChildGraphNodeGetGraph(hipGraphNode_t node,
                                                 hipGraph_t* pGraph) {
  HIP_API_BEGIN();
  if (!node || !pGraph) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *pGraph = NULL;
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  if (!stream_node->graph ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_GRAPH ||
      !iree_hal_streaming_graph_node_child_graph(stream_node)->graph) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!iree_hip_live_graph_register(
          (hipGraph_t)iree_hal_streaming_graph_node_child_graph(stream_node)
              ->graph,
          IREE_HIP_GRAPH_HANDLE_BORROWED)) {
    HIP_RETURN_ERROR(hipErrorOutOfMemory);
  }
  *pGraph =
      (hipGraph_t)iree_hal_streaming_graph_node_child_graph(stream_node)->graph;
  HIP_RETURN_ERROR(hipSuccess);
}

static bool iree_hip_graph_node_is_active(
    const iree_hal_streaming_graph_node_t* node) {
  return node && node->graph && !iree_hip_graph_node_is_hidden(node);
}

static hipError_t iree_hip_graph_validate_memset_params(
    iree_hal_streaming_context_t* context, const hipMemsetParams* params,
    iree_hal_streaming_buffer_ref_t* out_dst_ref) {
  *out_dst_ref = (iree_hal_streaming_buffer_ref_t){0};
  if (!context || !params || !params->dst || params->width == 0 ||
      params->height == 0 ||
      (params->elementSize != 1 && params->elementSize != 2 &&
       params->elementSize != 4)) {
    return hipErrorInvalidValue;
  }

  iree_host_size_t row_bytes = 0;
  if (IREE_UNLIKELY(!iree_host_size_checked_mul(
          params->width, params->elementSize, &row_bytes))) {
    return hipErrorInvalidValue;
  }
  const size_t pitch = params->pitch ? params->pitch : row_bytes;
  if ((uintptr_t)params->dst % params->elementSize != 0 ||
      (params->height > 1 &&
       (pitch < row_bytes || pitch % params->elementSize != 0))) {
    return hipErrorInvalidValue;
  }

  const iree_host_size_t leading_rows = params->height - 1;
  iree_host_size_t leading_size = 0;
  iree_host_size_t total_size = 0;
  if (IREE_UNLIKELY(
          !iree_host_size_checked_mul(leading_rows, pitch, &leading_size) ||
          !iree_host_size_checked_add(leading_size, row_bytes, &total_size))) {
    return hipErrorInvalidValue;
  }

  iree_hal_streaming_buffer_ref_t dst_ref;
  iree_status_t status = iree_hal_streaming_memory_lookup_range(
      context, (iree_hal_streaming_deviceptr_t)params->dst, total_size,
      &dst_ref);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return hipErrorInvalidValue;
  }
  *out_dst_ref = dst_ref;
  return hipSuccess;
}

// Applies the endpoint and geometry already established at public admission.
static void iree_hip_graph_apply_memset_node_params(
    iree_hal_streaming_graph_node_t* node, const hipMemsetParams* params,
    iree_hal_streaming_buffer_ref_t dst_ref) {
  iree_hal_streaming_graph_memset_node_attrs_t* attrs =
      iree_hal_streaming_graph_node_memset(node);
  attrs->command.fill.target =
      iree_hal_make_buffer_ref(dst_ref.buffer->buffer, dst_ref.offset,
                               params->width * params->elementSize);
  attrs->command.fill.pattern = params->value;
  attrs->command.fill.pattern_size = (uint8_t)params->elementSize;
  attrs->hip_dst = params->dst;
  iree_hip_graph_set_memset_geometry(node, params->width, params->height,
                                     params->pitch);
}

static hipError_t iree_hip_graph_set_memset_node_params(
    iree_hal_streaming_graph_node_t* node, const hipMemsetParams* params) {
  if (!iree_hip_graph_node_is_active(node) ||
      node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEMSET) {
    return hipErrorInvalidValue;
  }
  iree_hal_streaming_buffer_ref_t dst_ref;
  hipError_t result = iree_hip_graph_validate_memset_params(
      node->graph->context, params, &dst_ref);
  if (result == hipSuccess) {
    iree_hip_graph_apply_memset_node_params(node, params, dst_ref);
  }
  return result;
}

typedef struct iree_hip_graph_memcpy_node_update_t {
  // Previous public copy parameters and helper associations.
  iree_hal_streaming_graph_memcpy_node_attrs_t old_memcpy_attrs;
  // Preparation helper modified or added by this update, or NULL.
  iree_hal_streaming_graph_node_t* pre_callback_node;
  // Previous preparation payload and its retained context references.
  iree_hip_graph_memcpy_callback_data_t old_pre_callback_data;
  // Completion helper modified or added by this update, or NULL.
  iree_hal_streaming_graph_node_t* post_callback_node;
  // Previous completion payload and its retained context references.
  iree_hip_graph_memcpy_callback_data_t old_post_callback_data;
  // Previous preparation mapping retained until commit or rollback.
  iree_hal_resource_t* old_pre_resource;
  // Previous completion mapping retained until commit or rollback.
  iree_hal_resource_t* old_post_resource;
} iree_hip_graph_memcpy_node_update_t;

static bool iree_hip_ranges_overlap(uintptr_t lhs_start, uintptr_t rhs_start,
                                    size_t count) {
  if (count == 0) {
    return false;
  }
  if (lhs_start > UINTPTR_MAX - count || rhs_start > UINTPTR_MAX - count) {
    return true;
  }
  const uintptr_t lhs_end = lhs_start + count;
  const uintptr_t rhs_end = rhs_start + count;
  return lhs_start < rhs_end && rhs_start < lhs_end;
}

static hipError_t iree_hip_graph_validate_1d_memcpy_update(
    hipMemcpyKind kind, void* dst, const void* src, iree_host_size_t size) {
  if (kind == hipMemcpyDeviceToDevice &&
      iree_hip_ranges_overlap((uintptr_t)dst, (uintptr_t)src, size)) {
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

static hipError_t iree_hip_graph_add_hidden_memcpy_callback(
    iree_hal_streaming_graph_node_t* node, bool after_memcpy,
    iree_hal_streaming_graph_node_t** out_callback_node) {
  *out_callback_node = NULL;
  iree_hip_graph_memcpy_callback_data_t* callback_data = NULL;
  iree_status_t status = iree_arena_allocate(
      &node->graph->arena, sizeof(*callback_data), (void**)&callback_data);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return hipErrorOutOfMemory;
  }
  memset(callback_data, 0, sizeof(*callback_data));

  iree_hal_streaming_graph_node_t* callback_node = NULL;
  if (after_memcpy) {
    iree_hal_streaming_graph_node_t* dependencies[] = {node};
    status = iree_hal_streaming_graph_add_host_operation_node(
        node->graph, dependencies, IREE_ARRAYSIZE(dependencies),
        iree_hip_graph_memcpy_callback, callback_data, &callback_node);
  } else {
    status = iree_hal_streaming_graph_add_host_operation_node(
        node->graph, NULL, 0, iree_hip_graph_memcpy_callback, callback_data,
        &callback_node);
  }
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return hipErrorInvalidValue;
  }
  iree_hal_streaming_graph_node_host(callback_node)->user_data_size =
      sizeof(*callback_data);
  if (!after_memcpy) {
    status = iree_hal_streaming_graph_add_dependencies(
        node->graph, &callback_node, &node, 1);
    if (!iree_status_is_ok(status)) {
      iree_status_ignore(iree_hal_streaming_graph_destroy_node(callback_node));
      return iree_status_to_hip_result(status);
    }
  }
  iree_hal_streaming_graph_attach_copy_callback(node, callback_node,
                                                after_memcpy);
  *out_callback_node = callback_node;
  return hipSuccess;
}

// HIP can reuse its staging helpers across edits. A dormant helper stays in
// the dependency graph but is omitted from the compiled recording.
static void iree_hip_graph_enable_memcpy_helper(
    iree_hal_streaming_graph_node_t* helper, bool enabled) {
  if (!helper) {
    return;
  }
  if (enabled) {
    helper->flags &= ~IREE_HAL_STREAMING_GRAPH_NODE_FLAG_DISABLED;
  } else {
    helper->flags |= IREE_HAL_STREAMING_GRAPH_NODE_FLAG_DISABLED;
  }
}

static void iree_hip_graph_apply_memcpy_attrs(
    iree_hal_streaming_graph_node_t* node,
    const iree_hal_streaming_graph_memcpy_node_attrs_t* attrs) {
  *iree_hal_streaming_graph_node_memcpy(node) = *attrs;
  iree_hip_graph_enable_memcpy_helper(
      attrs->pre_callback,
      attrs->staging.direction == IREE_HAL_STREAMING_GRAPH_STAGING_UPLOAD);
  iree_hip_graph_enable_memcpy_helper(
      attrs->post_callback,
      attrs->staging.direction == IREE_HAL_STREAMING_GRAPH_STAGING_DOWNLOAD);
}

static void iree_hip_graph_rollback_memcpy_node_update(
    iree_hal_streaming_graph_node_t* node,
    const iree_hip_graph_memcpy_node_update_t* update) {
  if (update->pre_callback_node) {
    iree_hip_graph_memcpy_callback_data_t* callback_data =
        (iree_hip_graph_memcpy_callback_data_t*)
            iree_hal_streaming_graph_node_host(update->pre_callback_node)
                ->user_data;
    iree_hip_graph_release_memcpy_callback_context_refs(node->graph,
                                                        callback_data);
    iree_hal_resource_release(
        iree_hal_streaming_graph_node_host(update->pre_callback_node)
            ->resource);
    iree_hal_streaming_graph_node_host(update->pre_callback_node)->resource =
        update->old_pre_resource;
    if (update->old_memcpy_attrs.pre_callback) {
      *callback_data = update->old_pre_callback_data;
    } else {
      // Unlink the helper appended by this edit. All earlier node indices,
      // including the executable's public node mappings, remain unchanged.
      iree_status_ignore(
          iree_hal_streaming_graph_destroy_node(update->pre_callback_node));
    }
  }
  if (update->post_callback_node) {
    iree_hip_graph_memcpy_callback_data_t* callback_data =
        (iree_hip_graph_memcpy_callback_data_t*)
            iree_hal_streaming_graph_node_host(update->post_callback_node)
                ->user_data;
    iree_hip_graph_release_memcpy_callback_context_refs(node->graph,
                                                        callback_data);
    iree_hal_resource_release(
        iree_hal_streaming_graph_node_host(update->post_callback_node)
            ->resource);
    iree_hal_streaming_graph_node_host(update->post_callback_node)->resource =
        update->old_post_resource;
    if (update->old_memcpy_attrs.post_callback) {
      *callback_data = update->old_post_callback_data;
    } else {
      iree_status_ignore(
          iree_hal_streaming_graph_destroy_node(update->post_callback_node));
    }
  }
  iree_hip_graph_apply_memcpy_attrs(node, &update->old_memcpy_attrs);
}

static void iree_hip_graph_commit_memcpy_node_update(
    iree_hal_streaming_graph_node_t* node,
    const iree_hip_graph_memcpy_node_update_t* update) {
  iree_hal_resource_release(update->old_pre_resource);
  iree_hal_resource_release(update->old_post_resource);
  if (update->pre_callback_node) {
    iree_hip_graph_release_memcpy_callback_context_refs(
        node->graph, &update->old_pre_callback_data);
  }
  if (update->post_callback_node) {
    iree_hip_graph_release_memcpy_callback_context_refs(
        node->graph, &update->old_post_callback_data);
  }
}

static hipError_t iree_hip_graph_set_host_memcpy_callback_params(
    iree_hal_streaming_graph_node_t* node, const hipMemcpy3DParms* params,
    const iree_hip_prepared_memcpy_t* copy,
    iree_hip_graph_host_memcpy_t* out_old_callback_data);

// Prepared parameters own only their newly allocated staging and remote-context
// references. Existing graph payloads remain unchanged until preparation
// succeeds.
typedef struct iree_hip_graph_memcpy_node_plan_t {
  // Replacement device-copy geometry and resolved local buffer references.
  iree_hal_streaming_graph_memcpy_node_attrs_t attrs;
  // Replacement host preparation, empty for direct or device-to-host copies.
  iree_hip_graph_memcpy_callback_data_t pre_callback;
  // Replacement host completion, empty for direct or host-to-device copies.
  iree_hip_graph_memcpy_callback_data_t post_callback;
  // Prepared executable staging, or NULL for a template/direct copy.
  iree_hal_resource_t* resource;
} iree_hip_graph_memcpy_node_plan_t;

static hipError_t iree_hip_graph_prepare_memcpy_node_params(
    iree_hal_streaming_graph_node_t* node,
    const iree_hip_prepared_memcpy_t* copy,
    iree_hip_graph_memcpy_node_plan_t* plan) {
  iree_hal_streaming_graph_t* graph = node->graph;
  const iree_hip_copy_endpoint_t* source = &copy->endpoints.source;
  const iree_hip_copy_endpoint_t* target = &copy->endpoints.target;
  const bool local_source = source->context == graph->context;
  const bool local_target = target->context == graph->context;
  if (!local_target && !local_source) {
    // Two remote endpoints require a visible host operation.
    return hipErrorInvalidValue;
  }
  plan->attrs = *iree_hal_streaming_graph_node_memcpy(node);
  // A pageable host endpoint has no context. An executable edit can add
  // staging for it without changing devices or any public node index.
  if (graph->is_executable_snapshot &&
      ((!local_source && source->context && !plan->attrs.pre_callback) ||
       (!local_target && target->context && !plan->attrs.post_callback))) {
    return hipErrorInvalidValue;
  }

  const iree_hal_streaming_graph_staging_direction_t staging =
      iree_hip_graph_memcpy_staging_direction(graph, &copy->endpoints);
  plan->attrs.hip_driver.valid = false;
  plan->attrs.staging.direction = staging;
  plan->attrs.staging.parameter_offset = 0;
  hrx_command_copy_t* command = &plan->attrs.command.copy;
  command->source_buffer =
      local_source ? source->reference.buffer->buffer : NULL;
  command->source_offset = local_source ? source->reference.offset : 0;
  command->target_buffer =
      local_target ? target->reference.buffer->buffer : NULL;
  command->target_offset = local_target ? target->reference.offset : 0;
  iree_hip_graph_set_memcpy_geometry(&copy->geometry, staging,
                                     &plan->attrs.command);
  if (staging == IREE_HAL_STREAMING_GRAPH_STAGING_NONE) {
    return hipSuccess;
  }

  plan->attrs.staging.parameter_offset =
      iree_hip_graph_memcpy_staging_offset(staging);
  iree_hip_graph_memcpy_callback_data_t* callback =
      staging == IREE_HAL_STREAMING_GRAPH_STAGING_UPLOAD ? &plan->pre_callback
                                                         : &plan->post_callback;
  hipError_t result =
      iree_hip_graph_prepare_memcpy_callback(graph, copy, staging, callback);
  if (result == hipSuccess) {
    result =
        iree_status_to_hip_result(iree_hal_streaming_graph_prepare_copy_staging(
            graph, &plan->attrs, callback, &plan->resource));
  }
  return result;
}

static hipError_t iree_hip_graph_set_memcpy_node_params(
    iree_hal_streaming_graph_node_t* node, const hipMemcpy3DParms* params,
    const iree_hip_prepared_memcpy_t* copy,
    iree_hip_graph_memcpy_node_update_t* out_update) {
  if (out_update) {
    memset(out_update, 0, sizeof(*out_update));
  }
  if (copy->endpoints.kind != hipMemcpyDeviceToDevice &&
      copy->endpoints.kind != hipMemcpyHostToDevice &&
      copy->endpoints.kind != hipMemcpyDeviceToHost) {
    return hipErrorInvalidValue;
  }
  hipError_t result = iree_hip_graph_validate_1d_memcpy_update(
      copy->endpoints.kind, copy->target, copy->source, copy->geometry.length);
  if (result != hipSuccess) {
    return result;
  }

  iree_hip_graph_memcpy_node_update_t update = {
      .old_memcpy_attrs = (*iree_hal_streaming_graph_node_memcpy(node)),
  };
  iree_hal_streaming_graph_node_t* pre_callback =
      iree_hal_streaming_graph_node_memcpy(node)->pre_callback;
  iree_hal_streaming_graph_node_t* post_callback =
      iree_hal_streaming_graph_node_memcpy(node)->post_callback;
  // Only HIP's graph construction owns this payload format.
  if ((pre_callback && !iree_hip_graph_is_memcpy_callback(
                           iree_hal_streaming_graph_node_host(pre_callback))) ||
      (post_callback &&
       !iree_hip_graph_is_memcpy_callback(
           iree_hal_streaming_graph_node_host(post_callback)))) {
    return hipErrorInvalidValue;
  }

  iree_hip_graph_memcpy_node_plan_t plan = {0};
  result = iree_hip_graph_prepare_memcpy_node_params(node, copy, &plan);
  // Helper creation is the final fallible preparation step. Its constructor
  // either publishes a complete helper or leaves the original graph unchanged.
  if (result == hipSuccess &&
      plan.attrs.staging.direction == IREE_HAL_STREAMING_GRAPH_STAGING_UPLOAD &&
      !pre_callback) {
    result =
        iree_hip_graph_add_hidden_memcpy_callback(node, false, &pre_callback);
  }
  if (result == hipSuccess &&
      plan.attrs.staging.direction ==
          IREE_HAL_STREAMING_GRAPH_STAGING_DOWNLOAD &&
      !post_callback) {
    result =
        iree_hip_graph_add_hidden_memcpy_callback(node, true, &post_callback);
  }
  if (result != hipSuccess) {
    iree_hip_graph_release_memcpy_callback_context_refs(node->graph,
                                                        &plan.pre_callback);
    iree_hip_graph_release_memcpy_callback_context_refs(node->graph,
                                                        &plan.post_callback);
    iree_hal_resource_release(plan.resource);
    return result;
  }

  update.pre_callback_node = pre_callback;
  update.post_callback_node = post_callback;
  plan.attrs.pre_callback = pre_callback;
  plan.attrs.post_callback = post_callback;
  if (pre_callback) {
    iree_hip_graph_memcpy_callback_data_t* data =
        iree_hal_streaming_graph_node_host(pre_callback)->user_data;
    update.old_pre_callback_data = *data;
    update.old_pre_resource =
        iree_hal_streaming_graph_node_host(pre_callback)->resource;
    iree_hal_streaming_graph_node_host(pre_callback)->resource =
        plan.attrs.staging.direction == IREE_HAL_STREAMING_GRAPH_STAGING_UPLOAD
            ? plan.resource
            : NULL;
    *data = plan.pre_callback;
  }
  if (post_callback) {
    iree_hip_graph_memcpy_callback_data_t* data =
        iree_hal_streaming_graph_node_host(post_callback)->user_data;
    update.old_post_callback_data = *data;
    update.old_post_resource =
        iree_hal_streaming_graph_node_host(post_callback)->resource;
    iree_hal_streaming_graph_node_host(post_callback)->resource =
        plan.attrs.staging.direction ==
                IREE_HAL_STREAMING_GRAPH_STAGING_DOWNLOAD
            ? plan.resource
            : NULL;
    *data = plan.post_callback;
  }
  iree_hip_graph_apply_memcpy_attrs(node, &plan.attrs);
  iree_hip_graph_store_memcpy_query_metadata(node, params);
  if (out_update) {
    *out_update = update;
  } else {
    iree_hip_graph_commit_memcpy_node_update(node, &update);
  }
  return hipSuccess;
}

HIPAPI hipError_t hipGraphEventRecordNodeGetEvent(hipGraphNode_t node,
                                                  hipEvent_t* event_out) {
  HIP_API_BEGIN();
  if (!node || !event_out) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_RECORD ||
      !iree_hal_streaming_graph_node_event(stream_node)->event) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *event_out =
      (hipEvent_t)iree_hal_streaming_graph_node_event(stream_node)->event;
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphEventRecordNodeSetEvent(hipGraphNode_t node,
                                                  hipEvent_t event) {
  HIP_API_BEGIN();
  if (!node || !event) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_RECORD) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_event_t* streaming_event = NULL;
  hipError_t result = iree_hip_event_lookup_retain(event, &streaming_event);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  if (streaming_event->context != stream_node->graph->context) {
    iree_hal_streaming_event_release(streaming_event);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_event_retain(streaming_event);
  iree_hal_streaming_event_release(
      iree_hal_streaming_graph_node_event(stream_node)->event);
  iree_hal_streaming_graph_node_event(stream_node)->event = streaming_event;
  iree_hal_streaming_event_release(streaming_event);
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphEventWaitNodeGetEvent(hipGraphNode_t node,
                                                hipEvent_t* event_out) {
  HIP_API_BEGIN();
  if (!node || !event_out) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_WAIT ||
      !iree_hal_streaming_graph_node_event(stream_node)->event) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *event_out =
      (hipEvent_t)iree_hal_streaming_graph_node_event(stream_node)->event;
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphEventWaitNodeSetEvent(hipGraphNode_t node,
                                                hipEvent_t event) {
  HIP_API_BEGIN();
  if (!node || !event) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_WAIT) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_event_t* streaming_event = NULL;
  hipError_t result = iree_hip_event_lookup_retain(event, &streaming_event);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  if (streaming_event->context != stream_node->graph->context) {
    iree_hal_streaming_event_release(streaming_event);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_event_retain(streaming_event);
  iree_hal_streaming_event_release(
      iree_hal_streaming_graph_node_event(stream_node)->event);
  iree_hal_streaming_graph_node_event(stream_node)->event = streaming_event;
  iree_hal_streaming_event_release(streaming_event);
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphExecBatchMemOpNodeSetParams(hipGraphExec_t graphExec,
                                                      hipGraphNode_t node,
                                                      const void* nodeParams) {
  HIP_API_BEGIN();
  if (!graphExec || !node || !nodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_exec_t* exec = NULL;
  hipError_t resolve_result = iree_hip_resolve_graph_exec(graphExec, &exec);
  if (resolve_result != hipSuccess) {
    HIP_RETURN_ERROR(resolve_result);
  }
  iree_hal_streaming_graph_exec_edit_t edit;
  iree_hal_streaming_graph_node_t* stream_node =
      iree_hal_streaming_graph_exec_lock_node(
          exec, (iree_hal_streaming_graph_node_t*)node, &edit);
  if (!iree_hip_graph_node_is_active(stream_node) ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_BATCH_MEM_OP) {
    iree_hal_streaming_graph_exec_end_edit(exec, &edit);
    iree_hal_streaming_graph_exec_release(exec);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  const hipBatchMemOpNodeParams* params =
      (const hipBatchMemOpNodeParams*)nodeParams;
  iree_host_size_t param_array_size = 0;
  hipError_t validate_result = iree_hip_graph_validate_batch_mem_op_node_params(
      stream_node->graph->context, params, &param_array_size);
  if (validate_result != hipSuccess) {
    iree_hal_streaming_graph_exec_end_edit(exec, &edit);
    iree_hal_streaming_graph_exec_release(exec);
    HIP_RETURN_ERROR(validate_result);
  }

  iree_hip_stream_value_prepared_batch_t batch;
  hipError_t result = iree_hip_stream_value_prepared_batch_initialize(
      stream_node->graph->context, params->count, params->paramArray, &batch);
  if (result == hipSuccess && batch.contains_wait) {
    result = hipErrorNotSupported;
  }
  if (result != hipSuccess) {
    iree_hip_stream_value_prepared_batch_deinitialize(&batch);
    iree_hal_streaming_graph_exec_end_edit(exec, &edit);
    iree_hal_streaming_graph_exec_release(exec);
    HIP_RETURN_ERROR(result);
  }

  // Retain the previous private parameters until replacement compilation
  // succeeds, including the ownership of resolved atomic targets.
  iree_hip_graph_batch_mem_op_snapshot_t old_snapshot;
  iree_status_t status = iree_hip_graph_batch_mem_op_snapshot_initialize(
      iree_hal_streaming_graph_node_batch_mem_op(stream_node), &old_snapshot);
  if (!iree_status_is_ok(status)) {
    iree_hip_stream_value_prepared_batch_deinitialize(&batch);
    iree_hal_streaming_graph_exec_end_edit(exec, &edit);
    iree_hal_streaming_graph_exec_release(exec);
    HIP_RETURN_STATUS(status, hipErrorInvalidValue);
  }

  bool parameters_changed = false;
  status = iree_hal_streaming_graph_set_batch_mem_op_node_params(
      stream_node, params, sizeof(*params), params->paramArray,
      param_array_size, batch.operations, batch.operation_count);
  parameters_changed = iree_status_is_ok(status);
  result = iree_status_to_hip_result(status);
  iree_hip_stream_value_prepared_batch_deinitialize(&batch);
  if (result == hipSuccess) {
    result = iree_hip_graph_exec_rebuild(exec, &edit);
  }

  status =
      parameters_changed && result != hipSuccess
          ? iree_hal_streaming_graph_set_batch_mem_op_node_params(
                stream_node, &old_snapshot.params, sizeof(old_snapshot.params),
                old_snapshot.param_array, old_snapshot.param_array_size,
                old_snapshot.operations, old_snapshot.operation_count)
          : iree_ok_status();
  iree_hip_graph_batch_mem_op_snapshot_deinitialize(&old_snapshot);
  if (!iree_status_is_ok(status)) {
    result = iree_status_to_hip_result(status);
  }
  iree_hal_streaming_graph_exec_end_edit(exec, &edit);
  iree_hal_streaming_graph_exec_release(exec);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipGraphExecEventRecordNodeSetEvent(hipGraphExec_t graphExec,
                                                      hipGraphNode_t node,
                                                      hipEvent_t event) {
  HIP_API_BEGIN();
  if (!graphExec || !node || !event) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_exec_t* exec = NULL;
  hipError_t result = iree_hip_resolve_graph_exec(graphExec, &exec);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_RECORD) {
    iree_hal_streaming_graph_exec_release(exec);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_event_t* streaming_event = NULL;
  result = iree_hip_event_lookup_retain(event, &streaming_event);
  if (result != hipSuccess) {
    iree_hal_streaming_graph_exec_release(exec);
    HIP_RETURN_ERROR(result);
  }
  iree_status_t status = iree_hal_streaming_graph_exec_set_event_node_event(
      exec, stream_node, IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_RECORD,
      streaming_event);
  iree_hal_streaming_event_release(streaming_event);
  iree_hal_streaming_graph_exec_release(exec);
  HIP_RETURN_STATUS(status, hipErrorInvalidValue);
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphExecEventWaitNodeSetEvent(hipGraphExec_t graphExec,
                                                    hipGraphNode_t node,
                                                    hipEvent_t event) {
  HIP_API_BEGIN();
  if (!graphExec || !node || !event) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_exec_t* exec = NULL;
  hipError_t result = iree_hip_resolve_graph_exec(graphExec, &exec);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_WAIT) {
    iree_hal_streaming_graph_exec_release(exec);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_event_t* streaming_event = NULL;
  result = iree_hip_event_lookup_retain(event, &streaming_event);
  if (result != hipSuccess) {
    iree_hal_streaming_graph_exec_release(exec);
    HIP_RETURN_ERROR(result);
  }
  iree_status_t status = iree_hal_streaming_graph_exec_set_event_node_event(
      exec, stream_node, IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_WAIT,
      streaming_event);
  iree_hal_streaming_event_release(streaming_event);
  iree_hal_streaming_graph_exec_release(exec);
  HIP_RETURN_STATUS(status, hipErrorInvalidValue);
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphExecGetFlags(hipGraphExec_t graphExec,
                                       unsigned long long* flags) {
  HIP_API_BEGIN();
  if (!graphExec || !flags) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_exec_t* exec = NULL;
  hipError_t result = iree_hip_resolve_graph_exec(graphExec, &exec);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  *flags = (unsigned long long)iree_hal_streaming_graph_exec_flags(exec);
  iree_hal_streaming_graph_exec_release(exec);
  HIP_RETURN_ERROR(hipSuccess);
}

static hipError_t iree_hip_graph_exec_rebuild(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_exec_edit_t* edit) {
  iree_status_t status =
      iree_hal_streaming_graph_exec_rebuild_locked(exec, edit);
  if (!iree_status_is_ok(status)) {
    return iree_status_to_fixed_hip_result(status, hipErrorInvalidValue);
  }
  return hipSuccess;
}

static bool iree_hip_graph_node_supports_enable(
    const iree_hal_streaming_graph_node_t* node) {
  switch (iree_hip_graph_node_type(node)) {
    case hipGraphNodeTypeKernel:
    case hipGraphNodeTypeMemcpy:
    case hipGraphNodeTypeMemset:
      return true;
    default:
      return false;
  }
}

HIPAPI hipError_t hipGraphNodeGetEnabled(hipGraphExec_t hGraphExec,
                                         hipGraphNode_t hNode,
                                         unsigned int* isEnabled) {
  HIP_API_BEGIN();
  if (!hGraphExec || !hNode || !isEnabled) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_exec_t* exec = NULL;
  hipError_t result = iree_hip_resolve_graph_exec(hGraphExec, &exec);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)hNode;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      !iree_hip_graph_handle_is_live((hipGraph_t)stream_node->graph) ||
      !iree_hal_streaming_graph_exec_owns_node(exec, stream_node) ||
      !iree_hip_graph_node_supports_enable(stream_node)) {
    iree_hal_streaming_graph_exec_release(exec);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *isEnabled =
      iree_hal_streaming_graph_exec_node_is_enabled(exec, stream_node) ? 1 : 0;
  iree_hal_streaming_graph_exec_release(exec);
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphNodeSetEnabled(hipGraphExec_t hGraphExec,
                                         hipGraphNode_t hNode,
                                         unsigned int isEnabled) {
  HIP_API_BEGIN();
  if (!hGraphExec || !hNode) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_exec_t* exec = NULL;
  hipError_t result = iree_hip_resolve_graph_exec(hGraphExec, &exec);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)hNode;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      !iree_hip_graph_handle_is_live((hipGraph_t)stream_node->graph) ||
      !iree_hal_streaming_graph_exec_owns_node(exec, stream_node) ||
      !iree_hip_graph_node_supports_enable(stream_node)) {
    iree_hal_streaming_graph_exec_release(exec);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_status_t status = iree_hal_streaming_graph_exec_set_node_enabled(
      exec, stream_node, isEnabled != 0);
  iree_hal_streaming_graph_exec_release(exec);
  HIP_RETURN_STATUS(status, hipErrorInvalidValue);
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphUpload(hipGraphExec_t graphExec, hipStream_t stream) {
  HIP_API_BEGIN();
  iree_hal_streaming_graph_exec_t* exec = NULL;
  hipError_t result = iree_hip_resolve_graph_exec(graphExec, &exec);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_hip_resolved_stream_t resolved_stream = {0};
  result = iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (result != hipSuccess) {
    iree_hal_streaming_graph_exec_release(exec);
    HIP_RETURN_ERROR(result);
  }
  iree_hal_streaming_graph_exec_release(exec);
  iree_hip_resolved_stream_release(&resolved_stream);
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphExecHostNodeSetParams(hipGraphExec_t graphExec,
                                                hipGraphNode_t node,
                                                const void* pNodeParams) {
  HIP_API_BEGIN();
  if (!graphExec || !node || !pNodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_exec_t* exec = NULL;
  hipError_t result = iree_hip_resolve_graph_exec(graphExec, &exec);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  const hipHostNodeParams* params = (const hipHostNodeParams*)pNodeParams;
  if (!params->fn) {
    iree_hal_streaming_graph_exec_release(exec);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_exec_edit_t edit;
  iree_hal_streaming_graph_node_t* stream_node =
      iree_hal_streaming_graph_exec_lock_node(
          exec, (iree_hal_streaming_graph_node_t*)node, &edit);
  if (!iree_hip_graph_node_is_active(stream_node) ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_HOST_CALL ||
      iree_hal_streaming_graph_node_host(stream_node)->callback.type !=
          IREE_HAL_STREAMING_HOST_CALLBACK_TYPE_FUNCTION) {
    iree_hal_streaming_graph_exec_end_edit(exec, &edit);
    iree_hal_streaming_graph_exec_release(exec);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_host_call_node_attrs_t old_attrs =
      (*iree_hal_streaming_graph_node_host(stream_node));
  iree_hal_streaming_graph_node_host(stream_node)->callback =
      iree_hal_streaming_make_host_function((void (*)(void*))params->fn);
  iree_hal_streaming_graph_node_host(stream_node)->user_data = params->userData;
  result = iree_hip_graph_exec_rebuild(exec, &edit);
  if (result != hipSuccess) {
    (*iree_hal_streaming_graph_node_host(stream_node)) = old_attrs;
  }
  iree_hal_streaming_graph_exec_end_edit(exec, &edit);
  iree_hal_streaming_graph_exec_release(exec);
  HIP_RETURN_ERROR(result);
}

static hipError_t iree_hip_graph_exec_replace_memcpy(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_node_t* stream_node,
    const hipMemcpy3DParms* params, const iree_hip_prepared_memcpy_t* copy,
    iree_hal_streaming_graph_exec_edit_t* edit) {
  hipError_t result = hipSuccess;
  if (iree_hip_graph_node_is_visible_memcpy_host_call(stream_node)) {
    iree_hip_graph_host_memcpy_t* callback_data =
        (iree_hip_graph_host_memcpy_t*)iree_hal_streaming_graph_node_host(
            stream_node)
            ->user_data;
    const hipMemcpyKind requested_kind =
        iree_hip_graph_metadata_memcpy_kind(params->kind);
    if (requested_kind != callback_data->hip_params.kind) {
      return (hipErrorInvalidValue);
    }
    iree_hip_graph_host_memcpy_t old_callback_data;
    result = iree_hip_graph_set_host_memcpy_callback_params(
        stream_node, params, copy, &old_callback_data);
    if (result != hipSuccess) {
      return (result);
    }
    result = iree_hip_graph_exec_rebuild(exec, edit);
    if (result != hipSuccess) {
      iree_hip_graph_release_memcpy_callback_context_refs(
          stream_node->graph, &callback_data->callback);
      *callback_data = old_callback_data;
    } else {
      iree_hip_graph_release_memcpy_callback_context_refs(
          stream_node->graph, &old_callback_data.callback);
    }
    return (result);
  }
  if (stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEMCPY) {
    return (hipErrorInvalidValue);
  }
  const hipMemcpyKind requested_kind =
      iree_hip_graph_metadata_memcpy_kind(params->kind);
  if (requested_kind !=
      iree_hal_streaming_graph_node_memcpy(stream_node)->hip_kind) {
    return (hipErrorInvalidValue);
  }
  iree_hip_graph_memcpy_node_update_t update;
  result =
      iree_hip_graph_set_memcpy_node_params(stream_node, params, copy, &update);
  if (result != hipSuccess) {
    return (result);
  }
  result = iree_hip_graph_exec_rebuild(exec, edit);
  if (result != hipSuccess) {
    iree_hip_graph_rollback_memcpy_node_update(stream_node, &update);
  } else {
    iree_hip_graph_commit_memcpy_node_update(stream_node, &update);
  }
  return (result);
}

HIPAPI hipError_t hipGraphExecMemcpyNodeSetParams(hipGraphExec_t graphExec,
                                                  hipGraphNode_t node,
                                                  const void* pNodeParams) {
  HIP_API_BEGIN();
  if (!graphExec || !node || !pNodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_exec_t* exec = NULL;
  hipError_t result = iree_hip_resolve_graph_exec(graphExec, &exec);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_hal_streaming_graph_exec_edit_t edit;
  iree_hal_streaming_graph_node_t* stream_node =
      iree_hal_streaming_graph_exec_lock_node(
          exec, (iree_hal_streaming_graph_node_t*)node, &edit);
  if (!iree_hip_graph_node_is_active(stream_node)) {
    iree_hal_streaming_graph_exec_end_edit(exec, &edit);
    iree_hal_streaming_graph_exec_release(exec);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  const hipMemcpy3DParms* params = (const hipMemcpy3DParms*)pNodeParams;
  iree_hip_prepared_memcpy_t copy;
  result =
      iree_hip_graph_prepare_memcpy(stream_node->graph->context, params, &copy);
  if (result == hipSuccess) {
    result = iree_hip_graph_exec_replace_memcpy(exec, stream_node, params,
                                                &copy, &edit);
    iree_hip_copy_endpoints_deinitialize(stream_node->graph->context,
                                         &copy.endpoints);
  } else if (result == hipErrorInvalidPitchValue) {
    result = hipErrorInvalidValue;
  }
  iree_hal_streaming_graph_exec_end_edit(exec, &edit);
  iree_hal_streaming_graph_exec_release(exec);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipGraphExecMemcpyNodeSetParams1D(hipGraphExec_t graphExec,
                                                    hipGraphNode_t node,
                                                    void* dst, const void* src,
                                                    size_t count,
                                                    hipMemcpyKind kind) {
  HIP_API_BEGIN();
  if (!graphExec || !node || !dst || !src || count == 0) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipMemcpy3DParms params = {0};
  params.dstPtr.ptr = dst;
  params.dstPtr.pitch = count;
  params.dstPtr.xsize = count;
  params.dstPtr.ysize = 1;
  params.srcPtr.ptr = (void*)src;
  params.srcPtr.pitch = count;
  params.srcPtr.xsize = count;
  params.srcPtr.ysize = 1;
  params.extent.width = count;
  params.extent.height = 1;
  params.extent.depth = 1;
  params.kind = kind;
  HIP_RETURN_ERROR(hipGraphExecMemcpyNodeSetParams(graphExec, node, &params));
}

HIPAPI hipError_t hipGraphExecMemcpyNodeSetParamsFromSymbol(
    hipGraphExec_t graphExec, hipGraphNode_t node, void* dst,
    const void* symbol, size_t count, size_t offset, hipMemcpyKind kind) {
  HIP_API_BEGIN();
  if (!graphExec || !node || !dst || count == 0) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  void* symbol_ptr = NULL;
  hipError_t result =
      iree_hip_resolve_symbol_copy_range(symbol, count, offset, &symbol_ptr);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  HIP_RETURN_ERROR(hipGraphExecMemcpyNodeSetParams1D(graphExec, node, dst,
                                                     symbol_ptr, count, kind));
}

HIPAPI hipError_t hipGraphExecMemcpyNodeSetParamsToSymbol(
    hipGraphExec_t graphExec, hipGraphNode_t node, const void* symbol,
    const void* src, size_t count, size_t offset, hipMemcpyKind kind) {
  HIP_API_BEGIN();
  if (!graphExec || !node || !src || count == 0) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  void* symbol_ptr = NULL;
  hipError_t result =
      iree_hip_resolve_symbol_copy_range(symbol, count, offset, &symbol_ptr);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  HIP_RETURN_ERROR(hipGraphExecMemcpyNodeSetParams1D(
      graphExec, node, symbol_ptr, src, count, kind));
}

HIPAPI hipError_t hipGraphExecMemsetNodeSetParams(hipGraphExec_t graphExec,
                                                  hipGraphNode_t node,
                                                  const void* pNodeParams) {
  HIP_API_BEGIN();
  if (!graphExec || !node || !pNodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_exec_t* exec = NULL;
  hipError_t result = iree_hip_resolve_graph_exec(graphExec, &exec);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_hal_streaming_graph_exec_edit_t edit;
  iree_hal_streaming_graph_node_t* stream_node =
      iree_hal_streaming_graph_exec_lock_node(
          exec, (iree_hal_streaming_graph_node_t*)node, &edit);
  if (!iree_hip_graph_node_is_active(stream_node) ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEMSET) {
    iree_hal_streaming_graph_exec_end_edit(exec, &edit);
    iree_hal_streaming_graph_exec_release(exec);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_buffer_ref_t dst_ref;
  result = iree_hip_graph_validate_memset_params(
      stream_node->graph->context, (const hipMemsetParams*)pNodeParams,
      &dst_ref);
  if (result != hipSuccess) {
    iree_hal_streaming_graph_exec_end_edit(exec, &edit);
    iree_hal_streaming_graph_exec_release(exec);
    HIP_RETURN_ERROR(result);
  }
  const hipMemsetParams* params = (const hipMemsetParams*)pNodeParams;
  const bool old_is_2d =
      iree_hal_streaming_graph_node_memset(stream_node)->command.row_count != 1;
  const bool new_is_2d = params->height != 1;
  if (old_is_2d || new_is_2d) {
    if (iree_hal_streaming_graph_node_memset(stream_node)
                ->command.fill.pattern_size != params->elementSize ||
        iree_hal_streaming_graph_node_memset(stream_node)
                ->command.fill.target.length !=
            params->width * params->elementSize ||
        iree_hal_streaming_graph_node_memset(stream_node)->command.row_count !=
            params->height ||
        iree_hal_streaming_graph_node_memset(stream_node)->hip_pitch !=
            params->pitch) {
      iree_hal_streaming_graph_exec_end_edit(exec, &edit);
      iree_hal_streaming_graph_exec_release(exec);
      HIP_RETURN_ERROR(hipErrorInvalidValue);
    }
  }
  iree_hal_streaming_graph_memset_node_attrs_t old_attrs =
      (*iree_hal_streaming_graph_node_memset(stream_node));
  iree_hip_graph_apply_memset_node_params(stream_node, params, dst_ref);
  result = iree_hip_graph_exec_rebuild(exec, &edit);
  if (result != hipSuccess) {
    (*iree_hal_streaming_graph_node_memset(stream_node)) = old_attrs;
  }
  iree_hal_streaming_graph_exec_end_edit(exec, &edit);
  iree_hal_streaming_graph_exec_release(exec);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t
hipGraphExecKernelNodeSetParams(hipGraphExec_t graphExec, hipGraphNode_t node,
                                const hipKernelNodeParams* pNodeParams) {
  HIP_API_BEGIN();
  if (!graphExec || !node || !pNodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_exec_t* exec = NULL;
  hipError_t result = iree_hip_resolve_graph_exec(graphExec, &exec);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_hal_streaming_graph_exec_edit_t edit;
  iree_hal_streaming_graph_node_t* stream_node =
      iree_hal_streaming_graph_exec_lock_node(
          exec, (iree_hal_streaming_graph_node_t*)node, &edit);
  if (!iree_hip_graph_node_is_active(stream_node) ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_KERNEL) {
    iree_hal_streaming_graph_exec_end_edit(exec, &edit);
    iree_hal_streaming_graph_exec_release(exec);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_kernel_node_attrs_t old_attrs =
      (*iree_hal_streaming_graph_node_kernel(stream_node));
  // Hold the old module independently while the common setter transfers the
  // node's ownership to the candidate module. On restore this retained
  // reference becomes the node's ownership again.
  iree_hal_streaming_module_retain(old_attrs.module);
  iree_allocator_t host_allocator = stream_node->graph->host_allocator;
  void* old_constants = NULL;
  iree_hal_buffer_ref_t* old_bindings = NULL;
  iree_host_size_t old_bindings_size = 0;
  if (old_attrs.constants_capacity > 0 &&
      old_attrs.command.dispatch.constants.data) {
    iree_status_t status = iree_allocator_malloc(
        host_allocator, old_attrs.constants_capacity, &old_constants);
    if (!iree_status_is_ok(status)) {
      iree_status_ignore(status);
      iree_hal_streaming_module_release(old_attrs.module);
      iree_hal_streaming_graph_exec_end_edit(exec, &edit);
      iree_hal_streaming_graph_exec_release(exec);
      HIP_RETURN_ERROR(hipErrorOutOfMemory);
    }
    memcpy(old_constants, old_attrs.command.dispatch.constants.data,
           old_attrs.constants_capacity);
  }
  if (old_attrs.binding_capacity > 0 &&
      old_attrs.command.dispatch.bindings.values) {
    if (IREE_UNLIKELY(!iree_host_size_checked_mul(
            old_attrs.binding_capacity,
            sizeof(*old_attrs.command.dispatch.bindings.values),
            &old_bindings_size))) {
      iree_allocator_free(host_allocator, old_constants);
      iree_hal_streaming_module_release(old_attrs.module);
      iree_hal_streaming_graph_exec_end_edit(exec, &edit);
      iree_hal_streaming_graph_exec_release(exec);
      HIP_RETURN_ERROR(hipErrorOutOfMemory);
    }
    iree_status_t status = iree_allocator_malloc(
        host_allocator, old_bindings_size, (void**)&old_bindings);
    if (!iree_status_is_ok(status)) {
      iree_status_ignore(status);
      iree_allocator_free(host_allocator, old_constants);
      iree_hal_streaming_module_release(old_attrs.module);
      iree_hal_streaming_graph_exec_end_edit(exec, &edit);
      iree_hal_streaming_graph_exec_release(exec);
      HIP_RETURN_ERROR(hipErrorOutOfMemory);
    }
    memcpy(old_bindings, old_attrs.command.dispatch.bindings.values,
           old_bindings_size);
  }

  result =
      hipGraphKernelNodeSetParams((hipGraphNode_t)stream_node, pNodeParams);
  if (result != hipSuccess) {
    iree_allocator_free(host_allocator, old_bindings);
    iree_allocator_free(host_allocator, old_constants);
    iree_hal_streaming_module_release(old_attrs.module);
    iree_hal_streaming_graph_exec_end_edit(exec, &edit);
    iree_hal_streaming_graph_exec_release(exec);
    HIP_RETURN_ERROR(result);
  }
  result = iree_hip_graph_exec_rebuild(exec, &edit);
  if (result != hipSuccess) {
    iree_hal_streaming_module_t* replacement_module =
        iree_hal_streaming_graph_node_kernel(stream_node)->module;
    (*iree_hal_streaming_graph_node_kernel(stream_node)) = old_attrs;
    if (old_constants) {
      memcpy((void*)old_attrs.command.dispatch.constants.data, old_constants,
             old_attrs.constants_capacity);
    }
    if (old_bindings) {
      memcpy((void*)old_attrs.command.dispatch.bindings.values, old_bindings,
             old_bindings_size);
    }
    iree_hal_streaming_module_release(replacement_module);
  } else {
    iree_hal_streaming_module_release(old_attrs.module);
  }
  iree_allocator_free(host_allocator, old_bindings);
  iree_allocator_free(host_allocator, old_constants);
  iree_hal_streaming_graph_exec_end_edit(exec, &edit);
  iree_hal_streaming_graph_exec_release(exec);
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipGraphExecChildGraphNodeSetParams(hipGraphExec_t graphExec,
                                                      hipGraphNode_t node,
                                                      hipGraph_t childGraph) {
  HIP_API_BEGIN();
  if (!graphExec || !node || !childGraph ||
      !iree_hip_graph_handle_is_live(childGraph)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_exec_t* exec = NULL;
  hipError_t result = iree_hip_resolve_graph_exec(graphExec, &exec);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_status_t status = iree_hal_streaming_graph_exec_set_child_graph(
      exec, (iree_hal_streaming_graph_node_t*)node,
      (iree_hal_streaming_graph_t*)childGraph);
  iree_hal_streaming_graph_exec_release(exec);
  HIP_RETURN_STATUS(status, hipErrorInvalidValue);
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphExecNodeSetParams(hipGraphExec_t graphExec,
                                            hipGraphNode_t node,
                                            const void* nodeParams) {
  HIP_API_BEGIN();
  if (!graphExec || !node || !nodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  const hipGraphNodeParams* params = (const hipGraphNodeParams*)nodeParams;
  switch (params->type) {
    case hipGraphNodeTypeKernel:
      HIP_RETURN_ERROR(
          hipGraphExecKernelNodeSetParams(graphExec, node, &params->kernel));
    case hipGraphNodeTypeMemcpy:
      HIP_RETURN_ERROR(hipGraphExecMemcpyNodeSetParams(
          graphExec, node, &params->memcpy.copyParams));
    case hipGraphNodeTypeMemset:
      HIP_RETURN_ERROR(
          hipGraphExecMemsetNodeSetParams(graphExec, node, &params->memset));
    case hipGraphNodeTypeHost:
      HIP_RETURN_ERROR(
          hipGraphExecHostNodeSetParams(graphExec, node, &params->host));
    case hipGraphNodeTypeGraph:
      HIP_RETURN_ERROR(hipGraphExecChildGraphNodeSetParams(
          graphExec, node, params->graph.graph));
    case hipGraphNodeTypeWaitEvent:
      HIP_RETURN_ERROR(hipGraphExecEventWaitNodeSetEvent(
          graphExec, node, params->eventWait.event));
    case hipGraphNodeTypeEventRecord:
      HIP_RETURN_ERROR(hipGraphExecEventRecordNodeSetEvent(
          graphExec, node, params->eventRecord.event));
    default:
      HIP_RETURN_ERROR(hipErrorNotSupported);
  }
}

HIPAPI hipError_t hipGraphHostNodeSetParams(hipGraphNode_t node,
                                            const void* pNodeParams) {
  HIP_API_BEGIN();
  if (!node || !pNodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  const hipHostNodeParams* params = (const hipHostNodeParams*)pNodeParams;
  if (!params->fn) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_HOST_CALL ||
      iree_hal_streaming_graph_node_host(stream_node)->callback.type !=
          IREE_HAL_STREAMING_HOST_CALLBACK_TYPE_FUNCTION) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_host(stream_node)->callback =
      iree_hal_streaming_make_host_function((void (*)(void*))params->fn);
  iree_hal_streaming_graph_node_host(stream_node)->user_data = params->userData;
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphHostNodeGetParams(hipGraphNode_t node,
                                            hipHostNodeParams* pNodeParams) {
  HIP_API_BEGIN();
  if (!node || !pNodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_HOST_CALL ||
      iree_hal_streaming_graph_node_host(stream_node)->callback.type !=
          IREE_HAL_STREAMING_HOST_CALLBACK_TYPE_FUNCTION) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  pNodeParams->fn = (hipHostFn_t)iree_hal_streaming_graph_node_host(stream_node)
                        ->callback.function;
  pNodeParams->userData =
      iree_hal_streaming_graph_node_host(stream_node)->user_data;
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphInstantiateWithParams(hipGraphExec_t* pGraphExec,
                                                hipGraph_t graph,
                                                void* instantiateParams) {
  HIP_API_BEGIN();
  if (!pGraphExec || !graph || !instantiateParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (!iree_hip_graph_handle_is_live(graph)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *pGraphExec = NULL;
  hipGraphInstantiateParams* params =
      (hipGraphInstantiateParams*)instantiateParams;
  params->errNode_out = NULL;
  params->result_out = hipGraphInstantiateError;
  if (!iree_hip_graph_instantiate_flags_are_supported(params->flags)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  hipError_t result =
      hipGraphInstantiateWithFlags(pGraphExec, graph, params->flags);
  params->result_out = result == hipSuccess ? hipGraphInstantiateSuccess
                                            : hipGraphInstantiateError;
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipGraphKernelNodeGetParams(hipGraphNode_t node,
                                              void* pNodeParams) {
  HIP_API_BEGIN();
  if (!node || !pNodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_KERNEL) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipKernelNodeParams* params = (hipKernelNodeParams*)pNodeParams;
  iree_hal_streaming_graph_kernel_node_attrs_t* kernel_attrs =
      iree_hal_streaming_graph_node_kernel(stream_node);
  params->func = kernel_attrs->hip_function;
  params->gridDim = (dim3){kernel_attrs->command.dispatch.workgroup_count[0],
                           kernel_attrs->command.dispatch.workgroup_count[1],
                           kernel_attrs->command.dispatch.workgroup_count[2]};
  params->blockDim = (dim3){kernel_attrs->command.dispatch.workgroup_size[0],
                            kernel_attrs->command.dispatch.workgroup_size[1],
                            kernel_attrs->command.dispatch.workgroup_size[2]};
  params->sharedMemBytes = kernel_attrs->command.dynamic_workgroup_local_memory;
  params->kernelParams = NULL;
  iree_hal_streaming_graph_kernel_node_attrs_t* attrs = kernel_attrs;
  if (attrs->command.dispatch.constants.data_length > 0) {
    attrs->hip_argument_size = attrs->command.dispatch.constants.data_length;
    attrs->hip_extra_storage[0] = HIP_LAUNCH_PARAM_BUFFER_POINTER;
    attrs->hip_extra_storage[1] = (void*)attrs->command.dispatch.constants.data;
    attrs->hip_extra_storage[2] = HIP_LAUNCH_PARAM_BUFFER_SIZE;
    attrs->hip_extra_storage[3] = &attrs->hip_argument_size;
    attrs->hip_extra_storage[4] = HIP_LAUNCH_PARAM_END;
    params->extra = attrs->hip_extra_storage;
  } else {
    params->extra = NULL;
  }
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphKernelNodeSetParams(hipGraphNode_t node,
                                              const void* pNodeParams) {
  HIP_API_BEGIN();
  if (!node || !pNodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_KERNEL) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_symbol_t* symbol = NULL;
  iree_hal_streaming_module_t* module = NULL;
  iree_hal_streaming_dispatch_params_t dispatch_params;
  hipError_t result = iree_hip_prepare_graph_kernel(
      stream_node->graph->context, (const hipKernelNodeParams*)pNodeParams,
      iree_hal_streaming_graph_node_kernel(stream_node), &symbol, &module,
      &dispatch_params);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_status_t set_status = iree_hal_streaming_graph_set_kernel_node_params(
      stream_node, symbol, &dispatch_params);
  iree_hal_streaming_module_release(module);
  HIP_RETURN_STATUS(set_status, hipErrorInvalidValue);
  HIP_RETURN_ERROR(hipSuccess);
}

static bool iree_hip_access_property_is_valid(hipAccessProperty property) {
  return property == hipAccessPropertyNormal ||
         property == hipAccessPropertyStreaming ||
         property == hipAccessPropertyPersisting;
}

static hipError_t iree_hip_validate_kernel_node_attribute(
    iree_hal_streaming_graph_node_t* node) {
  if (!iree_hip_graph_node_is_active(node) ||
      node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_KERNEL) {
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

static hipError_t iree_hip_validate_access_policy_window(
    const hipAccessPolicyWindow* window) {
  int max_window_size = 0;
  hipError_t result = hipDeviceGetAttribute(
      &max_window_size, hipDeviceAttributeAccessPolicyMaxWindowSize, 0);
  if (result != hipSuccess) {
    return result;
  }
  if (max_window_size < 0 || window->num_bytes > (size_t)max_window_size ||
      !(window->hitRatio >= 0.0f && window->hitRatio <= 1.0f) ||
      !iree_hip_access_property_is_valid(window->hitProp) ||
      !iree_hip_access_property_is_valid(window->missProp) ||
      window->missProp == hipAccessPropertyPersisting) {
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

HIPAPI hipError_t hipGraphKernelNodeCopyAttributes(hipGraphNode_t hSrc,
                                                   hipGraphNode_t hDst) {
  HIP_API_BEGIN();
  if (!hSrc || !hDst) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* src_node =
      (iree_hal_streaming_graph_node_t*)hSrc;
  iree_hal_streaming_graph_node_t* dst_node =
      (iree_hal_streaming_graph_node_t*)hDst;
  hipError_t result = iree_hip_validate_kernel_node_attribute(src_node);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  result = iree_hip_validate_kernel_node_attribute(dst_node);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }

  iree_hal_streaming_graph_node_kernel(dst_node)
      ->access_policy_window_base_ptr =
      iree_hal_streaming_graph_node_kernel(src_node)
          ->access_policy_window_base_ptr;
  iree_hal_streaming_graph_node_kernel(dst_node)
      ->access_policy_window_num_bytes =
      iree_hal_streaming_graph_node_kernel(src_node)
          ->access_policy_window_num_bytes;
  iree_hal_streaming_graph_node_kernel(dst_node)
      ->access_policy_window_hit_ratio =
      iree_hal_streaming_graph_node_kernel(src_node)
          ->access_policy_window_hit_ratio;
  iree_hal_streaming_graph_node_kernel(dst_node)
      ->access_policy_window_hit_property =
      iree_hal_streaming_graph_node_kernel(src_node)
          ->access_policy_window_hit_property;
  iree_hal_streaming_graph_node_kernel(dst_node)
      ->access_policy_window_miss_property =
      iree_hal_streaming_graph_node_kernel(src_node)
          ->access_policy_window_miss_property;
  iree_hal_streaming_graph_node_kernel(dst_node)->cooperative =
      iree_hal_streaming_graph_node_kernel(src_node)->cooperative;
  iree_hal_streaming_graph_node_kernel(dst_node)->priority =
      iree_hal_streaming_graph_node_kernel(src_node)->priority;
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t
hipGraphKernelNodeGetAttribute(hipGraphNode_t hNode, hipKernelNodeAttrID attr,
                               hipKernelNodeAttrValue* value) {
  HIP_API_BEGIN();
  if (!hNode || !value) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* node =
      (iree_hal_streaming_graph_node_t*)hNode;
  hipError_t result = iree_hip_validate_kernel_node_attribute(node);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }

  memset(value, 0, sizeof(*value));
  switch (attr) {
    case hipKernelNodeAttributeAccessPolicyWindow:
      value->accessPolicyWindow.base_ptr =
          iree_hal_streaming_graph_node_kernel(node)
              ->access_policy_window_base_ptr;
      value->accessPolicyWindow.num_bytes =
          iree_hal_streaming_graph_node_kernel(node)
              ->access_policy_window_num_bytes;
      value->accessPolicyWindow.hitRatio =
          iree_hal_streaming_graph_node_kernel(node)
              ->access_policy_window_hit_ratio;
      value->accessPolicyWindow.hitProp =
          (hipAccessProperty)iree_hal_streaming_graph_node_kernel(node)
              ->access_policy_window_hit_property;
      value->accessPolicyWindow.missProp =
          (hipAccessProperty)iree_hal_streaming_graph_node_kernel(node)
              ->access_policy_window_miss_property;
      HIP_RETURN_ERROR(hipSuccess);
    case hipKernelNodeAttributeCooperative:
      value->cooperative =
          iree_hal_streaming_graph_node_kernel(node)->cooperative;
      HIP_RETURN_ERROR(hipSuccess);
    case hipKernelNodeAttributePriority:
      value->priority = iree_hal_streaming_graph_node_kernel(node)->priority;
      HIP_RETURN_ERROR(hipSuccess);
    default:
      HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
}

HIPAPI hipError_t
hipGraphKernelNodeSetAttribute(hipGraphNode_t hNode, hipKernelNodeAttrID attr,
                               const hipKernelNodeAttrValue* value) {
  HIP_API_BEGIN();
  if (!hNode || !value) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* node =
      (iree_hal_streaming_graph_node_t*)hNode;
  hipError_t result = iree_hip_validate_kernel_node_attribute(node);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }

  switch (attr) {
    case hipKernelNodeAttributeAccessPolicyWindow:
      result =
          iree_hip_validate_access_policy_window(&value->accessPolicyWindow);
      if (result != hipSuccess) {
        HIP_RETURN_ERROR(result);
      }
      iree_hal_streaming_graph_node_kernel(node)
          ->access_policy_window_base_ptr = value->accessPolicyWindow.base_ptr;
      iree_hal_streaming_graph_node_kernel(node)
          ->access_policy_window_num_bytes =
          value->accessPolicyWindow.num_bytes;
      iree_hal_streaming_graph_node_kernel(node)
          ->access_policy_window_hit_ratio = value->accessPolicyWindow.hitRatio;
      iree_hal_streaming_graph_node_kernel(node)
          ->access_policy_window_hit_property =
          (uint32_t)value->accessPolicyWindow.hitProp;
      iree_hal_streaming_graph_node_kernel(node)
          ->access_policy_window_miss_property =
          (uint32_t)value->accessPolicyWindow.missProp;
      HIP_RETURN_ERROR(hipSuccess);
    case hipKernelNodeAttributeCooperative:
      iree_hal_streaming_graph_node_kernel(node)->cooperative =
          value->cooperative;
      HIP_RETURN_ERROR(hipSuccess);
    case hipKernelNodeAttributePriority:
      iree_hal_streaming_graph_node_kernel(node)->priority = value->priority;
      HIP_RETURN_ERROR(hipSuccess);
    default:
      HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
}

HIPAPI hipError_t hipGraphMemAllocNodeGetParams(hipGraphNode_t node,
                                                hipMemAllocNodeParams* params) {
  HIP_API_BEGIN();
  if (!node || !params) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEM_ALLOC ||
      !iree_hal_streaming_graph_node_mem_alloc(stream_node)->params) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *params =
      *(const hipMemAllocNodeParams*)iree_hal_streaming_graph_node_mem_alloc(
           stream_node)
           ->params;
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphMemFreeNodeGetParams(hipGraphNode_t node,
                                               void* dptr_out) {
  HIP_API_BEGIN();
  if (!node || !dptr_out) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEM_FREE) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *(void**)dptr_out = iree_hal_streaming_graph_node_mem_free(stream_node)->dptr;
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphMemcpyNodeGetParams(hipGraphNode_t node,
                                              void* pNodeParams) {
  HIP_API_BEGIN();
  if (!node || !pNodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      !iree_hip_graph_handle_is_live((hipGraph_t)stream_node->graph)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipMemcpy3DParms* params = (hipMemcpy3DParms*)pNodeParams;
  memset(params, 0, sizeof(*params));
  if (iree_hip_graph_node_is_visible_memcpy_host_call(stream_node)) {
    const iree_hip_graph_host_memcpy_t* callback_data =
        (const iree_hip_graph_host_memcpy_t*)iree_hal_streaming_graph_node_host(
            stream_node)
            ->user_data;
    *params = callback_data->hip_params;
    HIP_RETURN_ERROR(hipSuccess);
  }
  if (stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEMCPY) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_memcpy_node_attrs_t* memcpy_attrs =
      iree_hal_streaming_graph_node_memcpy(stream_node);
  params->dstPtr.ptr = memcpy_attrs->hip_dst;
  params->dstArray = (hipArray_t)memcpy_attrs->hip_dst_array;
  params->dstPtr.pitch = memcpy_attrs->hip_dst_pitch;
  params->dstPtr.xsize = memcpy_attrs->hip_dst_xsize;
  params->dstPtr.ysize = memcpy_attrs->hip_dst_ysize;
  params->dstPos.x = memcpy_attrs->hip_dst_position_x;
  params->dstPos.y = memcpy_attrs->hip_dst_position_y;
  params->dstPos.z = memcpy_attrs->hip_dst_position_z;
  params->srcPtr.ptr = (void*)memcpy_attrs->hip_src;
  params->srcArray = (hipArray_t)memcpy_attrs->hip_src_array;
  params->srcPtr.pitch = memcpy_attrs->hip_src_pitch;
  params->srcPtr.xsize = memcpy_attrs->hip_src_xsize;
  params->srcPtr.ysize = memcpy_attrs->hip_src_ysize;
  params->srcPos.x = memcpy_attrs->hip_src_position_x;
  params->srcPos.y = memcpy_attrs->hip_src_position_y;
  params->srcPos.z = memcpy_attrs->hip_src_position_z;
  params->extent.width = memcpy_attrs->hip_extent_width;
  params->extent.height = memcpy_attrs->hip_extent_height;
  params->extent.depth = memcpy_attrs->hip_extent_depth;
  params->kind = (hipMemcpyKind)memcpy_attrs->hip_kind;
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphMemcpyNodeSetParams(hipGraphNode_t node,
                                              const void* pNodeParams) {
  HIP_API_BEGIN();
  if (!node || !pNodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      !iree_hip_graph_handle_is_live((hipGraph_t)stream_node->graph)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  const bool host_copy =
      iree_hip_graph_node_is_visible_memcpy_host_call(stream_node);
  if (!host_copy &&
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEMCPY) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  const hipMemcpy3DParms* params = (const hipMemcpy3DParms*)pNodeParams;
  iree_hip_prepared_memcpy_t copy;
  hipError_t result =
      iree_hip_graph_prepare_memcpy(stream_node->graph->context, params, &copy);
  if (result == hipSuccess) {
    if (host_copy) {
      result = iree_hip_graph_set_host_memcpy_callback_params(
          stream_node, params, &copy, NULL);
    } else {
      result = iree_hip_graph_set_memcpy_node_params(stream_node, params, &copy,
                                                     NULL);
    }
    iree_hip_copy_endpoints_deinitialize(stream_node->graph->context,
                                         &copy.endpoints);
  }
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphMemcpyNodeSetParams1D(hipGraphNode_t node, void* dst,
                                                const void* src, size_t count,
                                                hipMemcpyKind kind) {
  HIP_API_BEGIN();
  if (!node || !dst || !src || count == 0) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipMemcpy3DParms params = {0};
  params.dstPtr.ptr = dst;
  params.dstPtr.pitch = count;
  params.dstPtr.xsize = count;
  params.dstPtr.ysize = 1;
  params.srcPtr.ptr = (void*)src;
  params.srcPtr.pitch = count;
  params.srcPtr.xsize = count;
  params.srcPtr.ysize = 1;
  params.extent.width = count;
  params.extent.height = 1;
  params.extent.depth = 1;
  params.kind = kind;
  HIP_RETURN_ERROR(hipGraphMemcpyNodeSetParams(node, &params));
}

HIPAPI hipError_t hipGraphMemcpyNodeSetParamsFromSymbol(
    hipGraphNode_t node, void* dst, const void* symbol, size_t count,
    size_t offset, hipMemcpyKind kind) {
  HIP_API_BEGIN();
  if (!node || !dst || count == 0) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  void* symbol_ptr = NULL;
  hipError_t result =
      iree_hip_resolve_symbol_copy_range(symbol, count, offset, &symbol_ptr);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  HIP_RETURN_ERROR(
      hipGraphMemcpyNodeSetParams1D(node, dst, symbol_ptr, count, kind));
}

HIPAPI hipError_t hipGraphMemcpyNodeSetParamsToSymbol(
    hipGraphNode_t node, const void* symbol, const void* src, size_t count,
    size_t offset, hipMemcpyKind kind) {
  HIP_API_BEGIN();
  if (!node || !src || count == 0) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  void* symbol_ptr = NULL;
  hipError_t result =
      iree_hip_resolve_symbol_copy_range(symbol, count, offset, &symbol_ptr);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  HIP_RETURN_ERROR(
      hipGraphMemcpyNodeSetParams1D(node, symbol_ptr, src, count, kind));
}

HIPAPI hipError_t hipGraphMemsetNodeGetParams(hipGraphNode_t node,
                                              void* pNodeParams) {
  HIP_API_BEGIN();
  if (!node || !pNodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)node;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEMSET) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipMemsetParams* params = (hipMemsetParams*)pNodeParams;
  memset(params, 0, sizeof(*params));
  iree_hal_streaming_graph_memset_node_attrs_t* memset_attrs =
      iree_hal_streaming_graph_node_memset(stream_node);
  params->dst = memset_attrs->hip_dst;
  params->elementSize = memset_attrs->command.fill.pattern_size;
  params->height = memset_attrs->command.row_count;
  params->pitch = memset_attrs->hip_pitch;
  params->value = memset_attrs->command.fill.pattern;
  params->width =
      memset_attrs->command.fill.target.length / params->elementSize;
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphMemsetNodeSetParams(hipGraphNode_t node,
                                              const void* pNodeParams) {
  HIP_API_BEGIN();
  if (!node || !pNodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipError_t result = iree_hip_graph_set_memset_node_params(
      (iree_hal_streaming_graph_node_t*)node,
      (const hipMemsetParams*)pNodeParams);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipGraphNodeSetParams(hipGraphNode_t node,
                                        const void* nodeParams) {
  HIP_API_BEGIN();
  if (!node || !nodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  const hipGraphNodeParams* params = (const hipGraphNodeParams*)nodeParams;
  switch (params->type) {
    case hipGraphNodeTypeMemset:
      HIP_RETURN_ERROR(hipGraphMemsetNodeSetParams(node, &params->memset));
    case hipGraphNodeTypeMemcpy:
      HIP_RETURN_ERROR(
          hipGraphMemcpyNodeSetParams(node, &params->memcpy.copyParams));
    case hipGraphNodeTypeKernel:
      HIP_RETURN_ERROR(hipGraphKernelNodeSetParams(node, &params->kernel));
    case hipGraphNodeTypeHost:
      HIP_RETURN_ERROR(hipGraphHostNodeSetParams(node, &params->host));
    default:
      HIP_RETURN_ERROR(hipErrorNotSupported);
  }
}

typedef struct iree_hip_driver_memcpy3d_t {
  size_t srcXInBytes;
  size_t srcY;
  size_t srcZ;
  size_t srcLOD;
  hipMemoryType srcMemoryType;
  const void* srcHost;
  hipDeviceptr_t srcDevice;
  hipArray_t srcArray;
  size_t srcPitch;
  size_t srcHeight;
  size_t dstXInBytes;
  size_t dstY;
  size_t dstZ;
  size_t dstLOD;
  hipMemoryType dstMemoryType;
  void* dstHost;
  hipDeviceptr_t dstDevice;
  hipArray_t dstArray;
  size_t dstPitch;
  size_t dstHeight;
  size_t WidthInBytes;
  size_t Height;
  size_t Depth;
} iree_hip_driver_memcpy3d_t;

static hipError_t iree_hip_graph_convert_driver_memcpy3d_params(
    const iree_hip_driver_memcpy3d_t* src, hipMemcpy3DParms* dst) {
  if (!src || !dst || src->WidthInBytes == 0 || src->Height == 0 ||
      src->Depth == 0) {
    return hipErrorInvalidValue;
  }
  if (src->srcMemoryType == hipMemoryTypeArray ||
      src->dstMemoryType == hipMemoryTypeArray) {
    return hipErrorInvalidValue;
  }
  if (src->srcLOD != 0 || src->dstLOD != 0) {
    return hipErrorInvalidValue;
  }
  if ((src->srcMemoryType == hipMemoryTypeHost && src->srcZ != 0) ||
      (src->dstMemoryType == hipMemoryTypeHost && src->dstZ != 0)) {
    return hipErrorInvalidValue;
  }
  if (src->srcPitch == 0 || src->dstPitch == 0 ||
      src->srcPitch < src->WidthInBytes || src->dstPitch < src->WidthInBytes) {
    return hipErrorInvalidValue;
  }
  int max_pitch = 0;
  if (hipDeviceGetAttribute(&max_pitch, hipDeviceAttributeMaxPitch, 0) ==
          hipSuccess &&
      max_pitch > 0 &&
      (src->srcPitch >= (size_t)max_pitch ||
       src->dstPitch >= (size_t)max_pitch)) {
    return hipErrorInvalidValue;
  }

  memset(dst, 0, sizeof(*dst));
  dst->srcPos.x = src->srcXInBytes;
  dst->srcPos.y = src->srcY;
  dst->srcPos.z = src->srcZ;
  dst->dstPos.x = src->dstXInBytes;
  dst->dstPos.y = src->dstY;
  dst->dstPos.z = src->dstZ;
  dst->extent.width = src->WidthInBytes;
  dst->extent.height = src->Height;
  dst->extent.depth = src->Depth;

  bool use_default_kind = false;
  if (src->srcMemoryType == hipMemoryTypeHost) {
    dst->srcPtr.ptr = (void*)src->srcHost;
    dst->kind = hipMemcpyHostToHost;
  } else if (src->srcMemoryType == hipMemoryTypeDevice) {
    dst->srcPtr.ptr = (void*)src->srcDevice;
    dst->kind = hipMemcpyDeviceToDevice;
  } else if (src->srcMemoryType == hipMemoryTypeUnified) {
    dst->srcPtr.ptr = (void*)src->srcDevice;
    dst->kind = hipMemcpyDefault;
    use_default_kind = true;
  } else {
    return hipErrorInvalidValue;
  }
  dst->srcPtr.pitch = src->srcPitch;
  dst->srcPtr.xsize = src->WidthInBytes;
  dst->srcPtr.ysize = src->srcHeight ? src->srcHeight : src->Height;

  if (src->dstMemoryType == hipMemoryTypeHost) {
    dst->dstPtr.ptr = src->dstHost;
    dst->kind = dst->kind == hipMemcpyDeviceToDevice ? hipMemcpyDeviceToHost
                                                     : hipMemcpyHostToHost;
  } else if (src->dstMemoryType == hipMemoryTypeDevice) {
    dst->dstPtr.ptr = (void*)src->dstDevice;
    dst->kind = dst->kind == hipMemcpyHostToHost ? hipMemcpyHostToDevice
                                                 : hipMemcpyDeviceToDevice;
  } else if (src->dstMemoryType == hipMemoryTypeUnified) {
    dst->dstPtr.ptr = (void*)src->dstDevice;
    dst->kind = hipMemcpyDefault;
    use_default_kind = true;
  } else {
    return hipErrorInvalidValue;
  }
  dst->dstPtr.pitch = src->dstPitch;
  dst->dstPtr.xsize = src->WidthInBytes;
  dst->dstPtr.ysize = src->dstHeight ? src->dstHeight : src->Height;
  if (use_default_kind) {
    dst->kind = hipMemcpyDefault;
  }
  return hipSuccess;
}

HIPAPI hipError_t hipDrvMemcpy3D(const iree_hip_driver_memcpy3d_t* pCopy) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  hipMemcpy3DParms params;
  hipError_t result =
      iree_hip_graph_convert_driver_memcpy3d_params(pCopy, &params);
  if (result == hipSuccess) {
    result = hipMemcpy3D(&params);
  }
  IREE_TRACE_ZONE_END(z0);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipDrvMemcpy3DAsync(const iree_hip_driver_memcpy3d_t* pCopy,
                                      hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  hipMemcpy3DParms params;
  hipError_t result =
      iree_hip_graph_convert_driver_memcpy3d_params(pCopy, &params);
  if (result == hipSuccess) {
    result = hipMemcpy3DAsync(&params, stream);
  }
  IREE_TRACE_ZONE_END(z0);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  HIP_RETURN_ERROR(hipSuccess);
}

typedef struct iree_hip_graph_driver_memcpy_callback_data_t {
  // Runtime parameters and host operation shared with runtime API calls.
  iree_hip_graph_host_memcpy_t memcpy;
  // Original driver descriptor, including optional dimensions left at zero.
  iree_hip_driver_memcpy3d_t driver;
} iree_hip_graph_driver_memcpy_callback_data_t;

static void iree_hip_graph_store_driver_memcpy3d_metadata(
    iree_hal_streaming_graph_node_t* node,
    const iree_hip_driver_memcpy3d_t* params) {
  if (!node || node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEMCPY ||
      !params) {
    return;
  }
  iree_hal_streaming_graph_memcpy_driver_node_attrs_t* attrs =
      &iree_hal_streaming_graph_node_memcpy(node)->hip_driver;
  memset(attrs, 0, sizeof(*attrs));
  attrs->valid = true;
  attrs->src_x_in_bytes = params->srcXInBytes;
  attrs->src_y = params->srcY;
  attrs->src_z = params->srcZ;
  attrs->src_lod = params->srcLOD;
  attrs->src_memory_type = params->srcMemoryType;
  attrs->src_host = params->srcHost;
  attrs->src_device = (iree_hal_streaming_deviceptr_t)params->srcDevice;
  attrs->src_array = params->srcArray;
  attrs->src_pitch = params->srcPitch;
  attrs->src_height = params->srcHeight;
  attrs->dst_x_in_bytes = params->dstXInBytes;
  attrs->dst_y = params->dstY;
  attrs->dst_z = params->dstZ;
  attrs->dst_lod = params->dstLOD;
  attrs->dst_memory_type = params->dstMemoryType;
  attrs->dst_host = params->dstHost;
  attrs->dst_device = (iree_hal_streaming_deviceptr_t)params->dstDevice;
  attrs->dst_array = params->dstArray;
  attrs->dst_pitch = params->dstPitch;
  attrs->dst_height = params->dstHeight;
  attrs->width_in_bytes = params->WidthInBytes;
  attrs->height = params->Height;
  attrs->depth = params->Depth;
}

static void iree_hip_graph_copy_driver_memcpy3d_metadata(
    const iree_hal_streaming_graph_memcpy_driver_node_attrs_t* src,
    iree_hip_driver_memcpy3d_t* dst) {
  memset(dst, 0, sizeof(*dst));
  dst->srcXInBytes = src->src_x_in_bytes;
  dst->srcY = src->src_y;
  dst->srcZ = src->src_z;
  dst->srcLOD = src->src_lod;
  dst->srcMemoryType = (hipMemoryType)src->src_memory_type;
  dst->srcHost = src->src_host;
  dst->srcDevice = (hipDeviceptr_t)src->src_device;
  dst->srcArray = (hipArray_t)src->src_array;
  dst->srcPitch = src->src_pitch;
  dst->srcHeight = src->src_height;
  dst->dstXInBytes = src->dst_x_in_bytes;
  dst->dstY = src->dst_y;
  dst->dstZ = src->dst_z;
  dst->dstLOD = src->dst_lod;
  dst->dstMemoryType = (hipMemoryType)src->dst_memory_type;
  dst->dstHost = src->dst_host;
  dst->dstDevice = (hipDeviceptr_t)src->dst_device;
  dst->dstArray = (hipArray_t)src->dst_array;
  dst->dstPitch = src->dst_pitch;
  dst->dstHeight = src->dst_height;
  dst->WidthInBytes = src->width_in_bytes;
  dst->Height = src->height;
  dst->Depth = src->depth;
}

static hipError_t iree_hip_graph_store_driver_host_memcpy_metadata(
    iree_hal_streaming_graph_node_t* node,
    const iree_hip_driver_memcpy3d_t* params) {
  if (!iree_hip_graph_node_is_visible_memcpy_host_call(node) || !params) {
    return hipErrorInvalidValue;
  }
  iree_hip_graph_driver_memcpy_callback_data_t* callback_data =
      (iree_hip_graph_driver_memcpy_callback_data_t*)
          iree_hal_streaming_graph_node_host(node)
              ->user_data;
  if (iree_hal_streaming_graph_node_host(node)->user_data_size <
      sizeof(*callback_data)) {
    iree_hip_graph_host_memcpy_t old_memcpy =
        *(iree_hip_graph_host_memcpy_t*)iree_hal_streaming_graph_node_host(node)
             ->user_data;
    iree_status_t status = iree_arena_allocate(
        &node->graph->arena, sizeof(*callback_data), (void**)&callback_data);
    if (!iree_status_is_ok(status)) {
      iree_status_ignore(status);
      return hipErrorOutOfMemory;
    }
    memset(callback_data, 0, sizeof(*callback_data));
    callback_data->memcpy = old_memcpy;
    iree_hal_streaming_graph_node_host(node)->user_data = callback_data;
    iree_hal_streaming_graph_node_host(node)->user_data_size =
        sizeof(*callback_data);
  }
  callback_data->driver = *params;
  return hipSuccess;
}

static hipError_t iree_hip_graph_copy_driver_host_memcpy_metadata(
    const iree_hal_streaming_graph_node_t* node,
    iree_hip_driver_memcpy3d_t* params) {
  if (!iree_hip_graph_node_is_visible_memcpy_host_call(node) || !params ||
      iree_hal_streaming_graph_node_host(node)->user_data_size <
          sizeof(iree_hip_graph_driver_memcpy_callback_data_t)) {
    return hipErrorInvalidValue;
  }
  const iree_hip_graph_driver_memcpy_callback_data_t* callback_data =
      (const iree_hip_graph_driver_memcpy_callback_data_t*)
          iree_hal_streaming_graph_node_host(node)
              ->user_data;
  *params = callback_data->driver;
  return hipSuccess;
}

static hipError_t iree_hip_graph_set_host_memcpy_callback_params(
    iree_hal_streaming_graph_node_t* node, const hipMemcpy3DParms* params,
    const iree_hip_prepared_memcpy_t* copy,
    iree_hip_graph_host_memcpy_t* out_old_callback_data) {
  if (!iree_hip_graph_node_is_visible_memcpy_host_call(node) ||
      (copy->endpoints.kind != hipMemcpyHostToHost &&
       copy->endpoints.kind != hipMemcpyDeviceToDevice)) {
    return hipErrorInvalidValue;
  }
  if (copy->endpoints.kind == hipMemcpyDeviceToDevice &&
      (!iree_hip_buffer_ref_is_device_memory(
           copy->endpoints.target.reference) ||
       !iree_hip_buffer_ref_is_device_memory(
           copy->endpoints.source.reference))) {
    return hipErrorInvalidValue;
  }

  iree_hip_graph_host_memcpy_t* data =
      (iree_hip_graph_host_memcpy_t*)iree_hal_streaming_graph_node_host(node)
          ->user_data;
  const iree_hip_graph_host_memcpy_t previous = *data;
  hipError_t result =
      iree_hip_graph_prepare_host_memcpy(node->graph, params, copy, data);
  if (result == hipSuccess) {
    if (out_old_callback_data) {
      *out_old_callback_data = previous;
    } else {
      iree_hip_graph_release_memcpy_callback_context_refs(node->graph,
                                                          &previous.callback);
    }
  }
  return result;
}

static hipError_t iree_hip_graph_infer_driver_memcpy3d_params(
    const iree_hal_streaming_graph_memcpy_node_attrs_t* src,
    iree_hip_driver_memcpy3d_t* dst) {
  memset(dst, 0, sizeof(*dst));
  dst->srcXInBytes = src->hip_src_position_x;
  dst->srcY = src->hip_src_position_y;
  dst->srcZ = src->hip_src_position_z;
  dst->srcPitch = src->hip_src_pitch;
  dst->srcHeight = src->hip_src_ysize;
  dst->dstXInBytes = src->hip_dst_position_x;
  dst->dstY = src->hip_dst_position_y;
  dst->dstZ = src->hip_dst_position_z;
  dst->dstPitch = src->hip_dst_pitch;
  dst->dstHeight = src->hip_dst_ysize;
  dst->WidthInBytes = src->hip_extent_width;
  dst->Height = src->hip_extent_height;
  dst->Depth = src->hip_extent_depth;

  switch ((hipMemcpyKind)src->hip_kind) {
    case hipMemcpyHostToHost:
      dst->srcMemoryType = hipMemoryTypeHost;
      dst->srcHost = src->hip_src;
      dst->dstMemoryType = hipMemoryTypeHost;
      dst->dstHost = src->hip_dst;
      return hipSuccess;
    case hipMemcpyHostToDevice:
      dst->srcMemoryType = hipMemoryTypeHost;
      dst->srcHost = src->hip_src;
      dst->dstMemoryType = hipMemoryTypeDevice;
      dst->dstDevice = (hipDeviceptr_t)src->hip_dst;
      return hipSuccess;
    case hipMemcpyDeviceToHost:
      dst->srcMemoryType = hipMemoryTypeDevice;
      dst->srcDevice = (hipDeviceptr_t)src->hip_src;
      dst->dstMemoryType = hipMemoryTypeHost;
      dst->dstHost = src->hip_dst;
      return hipSuccess;
    case hipMemcpyDeviceToDevice:
    case hipMemcpyDeviceToDeviceNoCU:
      dst->srcMemoryType = hipMemoryTypeDevice;
      dst->srcDevice = (hipDeviceptr_t)src->hip_src;
      dst->dstMemoryType = hipMemoryTypeDevice;
      dst->dstDevice = (hipDeviceptr_t)src->hip_dst;
      return hipSuccess;
    case hipMemcpyDefault:
      dst->srcMemoryType = hipMemoryTypeUnified;
      dst->srcDevice = (hipDeviceptr_t)src->hip_src;
      dst->dstMemoryType = hipMemoryTypeUnified;
      dst->dstDevice = (hipDeviceptr_t)src->hip_dst;
      return hipSuccess;
    default:
      return hipErrorInvalidMemcpyDirection;
  }
}

HIPAPI hipError_t hipDrvGraphAddMemcpyNode(hipGraphNode_t* pGraphNode,
                                           hipGraph_t graph,
                                           const hipGraphNode_t* pDependencies,
                                           size_t numDependencies,
                                           const void* pCopyParams, void* ctx) {
  HIP_API_BEGIN();
  (void)ctx;
  if (!pCopyParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipMemcpy3DParms params = {0};
  hipError_t result = iree_hip_graph_convert_driver_memcpy3d_params(
      (const iree_hip_driver_memcpy3d_t*)pCopyParams, &params);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  result = hipGraphAddMemcpyNode(pGraphNode, graph, pDependencies,
                                 numDependencies, &params);
  if (result == hipSuccess) {
    iree_hal_streaming_graph_node_t* stream_node =
        (iree_hal_streaming_graph_node_t*)*pGraphNode;
    if (stream_node->type == IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEMCPY) {
      iree_hip_graph_store_driver_memcpy3d_metadata(
          stream_node, (const iree_hip_driver_memcpy3d_t*)pCopyParams);
    } else if (iree_hip_graph_node_is_visible_memcpy_host_call(stream_node)) {
      result = iree_hip_graph_store_driver_host_memcpy_metadata(
          stream_node, (const iree_hip_driver_memcpy3d_t*)pCopyParams);
    }
  }
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipDrvGraphMemcpyNodeGetParams(
    hipGraphNode_t hNode, iree_hip_driver_memcpy3d_t* nodeParams) {
  HIP_API_BEGIN();
  if (!hNode || !nodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)hNode;
  if (!iree_hip_graph_node_is_active(stream_node) ||
      !iree_hip_graph_handle_is_live((hipGraph_t)stream_node->graph)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (iree_hip_graph_node_is_visible_memcpy_host_call(stream_node)) {
    hipError_t result = iree_hip_graph_copy_driver_host_memcpy_metadata(
        stream_node, nodeParams);
    if (result != hipSuccess) {
      HIP_RETURN_ERROR(result);
    }
    HIP_RETURN_ERROR(hipSuccess);
  }
  if (stream_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEMCPY) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  const iree_hal_streaming_graph_memcpy_node_attrs_t* attrs =
      iree_hal_streaming_graph_node_memcpy(stream_node);
  if (attrs->hip_driver.valid) {
    iree_hip_graph_copy_driver_memcpy3d_metadata(&attrs->hip_driver,
                                                 nodeParams);
    HIP_RETURN_ERROR(hipSuccess);
  }
  hipError_t result =
      iree_hip_graph_infer_driver_memcpy3d_params(attrs, nodeParams);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipDrvGraphMemcpyNodeSetParams(
    hipGraphNode_t hNode, const iree_hip_driver_memcpy3d_t* nodeParams) {
  HIP_API_BEGIN();
  if (!hNode || !nodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipMemcpy3DParms params = {0};
  hipError_t result =
      iree_hip_graph_convert_driver_memcpy3d_params(nodeParams, &params);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_hal_streaming_graph_node_t* stream_node =
      (iree_hal_streaming_graph_node_t*)hNode;
  if (iree_hip_graph_node_is_active(stream_node) &&
      iree_hip_graph_handle_is_live((hipGraph_t)stream_node->graph) &&
      iree_hip_graph_node_is_visible_memcpy_host_call(stream_node)) {
    iree_hip_prepared_memcpy_t copy;
    result = iree_hip_graph_prepare_memcpy(stream_node->graph->context, &params,
                                           &copy);
    if (result != hipSuccess) {
      HIP_RETURN_ERROR(result);
    }
    iree_hip_graph_host_memcpy_t* callback_data =
        (iree_hip_graph_host_memcpy_t*)iree_hal_streaming_graph_node_host(
            stream_node)
            ->user_data;
    iree_hip_graph_host_memcpy_t old_callback_data;
    result = iree_hip_graph_set_host_memcpy_callback_params(
        stream_node, &params, &copy, &old_callback_data);
    iree_hip_copy_endpoints_deinitialize(stream_node->graph->context,
                                         &copy.endpoints);
    if (result != hipSuccess) {
      HIP_RETURN_ERROR(result);
    }
    result = iree_hip_graph_store_driver_host_memcpy_metadata(stream_node,
                                                              nodeParams);
    if (result != hipSuccess) {
      iree_hip_graph_release_memcpy_callback_context_refs(
          stream_node->graph, &callback_data->callback);
      *callback_data = old_callback_data;
      HIP_RETURN_ERROR(result);
    }
    iree_hip_graph_release_memcpy_callback_context_refs(
        stream_node->graph, &old_callback_data.callback);
    HIP_RETURN_ERROR(hipSuccess);
  }
  result = hipGraphMemcpyNodeSetParams(hNode, &params);
  if (result == hipSuccess) {
    if (stream_node->type == IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEMCPY) {
      iree_hip_graph_store_driver_memcpy3d_metadata(stream_node, nodeParams);
    } else {
      result = iree_hip_graph_store_driver_host_memcpy_metadata(stream_node,
                                                                nodeParams);
    }
  }
  HIP_RETURN_ERROR(result);
}

HIPAPI hipError_t hipDrvGraphAddMemFreeNode(hipGraphNode_t* pGraphNode,
                                            hipGraph_t graph,
                                            const hipGraphNode_t* pDependencies,
                                            size_t numDependencies, void* dptr,
                                            void* ctx) {
  HIP_API_BEGIN();
  (void)ctx;
  HIP_RETURN_ERROR(hipGraphAddMemFreeNode(pGraphNode, graph, pDependencies,
                                          numDependencies, dptr));
}

HIPAPI hipError_t hipDrvGraphExecMemcpyNodeSetParams(hipGraphExec_t graphExec,
                                                     hipGraphNode_t node,
                                                     const void* pNodeParams,
                                                     void* ctx) {
  HIP_API_BEGIN();
  (void)ctx;
  if (!pNodeParams) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  hipMemcpy3DParms params = {0};
  hipError_t result = iree_hip_graph_convert_driver_memcpy3d_params(
      (const iree_hip_driver_memcpy3d_t*)pNodeParams, &params);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  HIP_RETURN_ERROR(hipGraphExecMemcpyNodeSetParams(graphExec, node, &params));
}

HIPAPI hipError_t hipDrvGraphAddMemsetNode(hipGraphNode_t* phGraphNode,
                                           hipGraph_t hGraph,
                                           const hipGraphNode_t* dependencies,
                                           size_t numDependencies,
                                           const hipMemsetParams* memsetParams,
                                           hipCtx_t ctx) {
  HIP_API_BEGIN();
  (void)ctx;
  HIP_RETURN_ERROR(hipGraphAddMemsetNode(phGraphNode, hGraph, dependencies,
                                         numDependencies, memsetParams));
}

HIPAPI hipError_t hipDrvGraphExecMemsetNodeSetParams(
    hipGraphExec_t hGraphExec, hipGraphNode_t hNode,
    const hipMemsetParams* memsetParams, hipCtx_t ctx) {
  HIP_API_BEGIN();
  (void)ctx;
  HIP_RETURN_ERROR(
      hipGraphExecMemsetNodeSetParams(hGraphExec, hNode, memsetParams));
}

//===----------------------------------------------------------------------===//
// Stream capture
//===----------------------------------------------------------------------===//

// Begins capturing operations into a graph.
//
// Parameters:
//  - stream: [IN] Stream to capture operations from.
//  - mode: [IN] Capture mode (affects cross-stream dependencies).
//
// Returns:
//  - hipSuccess: Capture started successfully.
//  - hipErrorInvalidValue: Invalid stream or mode.
//  - hipErrorStreamCaptureInvalidated: Stream already capturing.
//  - hipErrorStreamCaptureImplicit: Implicit capture not supported.
//
// Synchronization: Subsequent stream operations are captured.
//
// Capture modes:
// - hipStreamCaptureModeGlobal: Capture all work.
// - hipStreamCaptureModeThreadLocal: Thread-local capture.
// - hipStreamCaptureModeRelaxed: Relaxed ordering.
//
// Capture behavior:
// - Operations recorded to graph instead of executing.
// - Continues until hipStreamEndCapture().
// - Creates graph from recorded operations.
// - Stream cannot be synchronized during capture.
//
// Captured operations:
// - Kernel launches.
// - Memory copies and sets.
// - Event records and waits.
// - Child stream operations (mode dependent).
//
// Restrictions during capture:
// - No hipStreamSynchronize() on capturing stream.
// - No hipDeviceSynchronize().
// - No blocking operations.
// - Limited cross-stream dependencies.
//
// Cross-stream capture:
// - Global mode: Captures work from other streams.
// - ThreadLocal mode: Only current thread's work.
// - Relaxed mode: Best-effort capture.
//
// Error handling:
// - Invalid operations invalidate capture.
// - Check hipStreamEndCapture() for errors.
// - Query status with hipStreamIsCapturing().
//
// Multi-GPU:
// - Can capture operations for multiple devices.
// - Device switches recorded in graph.
//
// Warning: Stream must be idle before starting capture.
// Pending operations may cause undefined behavior.
//
// See also: hipStreamEndCapture, hipStreamIsCapturing,
//           hipGraphCreate, hipGraphLaunch.
HIPAPI hipError_t hipStreamBeginCapture(hipStream_t stream,
                                        hipStreamCaptureMode mode) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!stream || stream == hipStreamLegacy) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
  }

  // Map HIP capture mode to internal mode.
  iree_hal_streaming_capture_mode_t capture_mode;
  switch (mode) {
    case hipStreamCaptureModeGlobal:
      capture_mode = IREE_HAL_STREAMING_CAPTURE_MODE_GLOBAL;
      break;
    case hipStreamCaptureModeThreadLocal:
      capture_mode = IREE_HAL_STREAMING_CAPTURE_MODE_THREAD_LOCAL;
      break;
    case hipStreamCaptureModeRelaxed:
      capture_mode = IREE_HAL_STREAMING_CAPTURE_MODE_RELAXED;
      break;
    default:
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t resolve_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (resolve_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(resolve_result);
  }
  iree_hal_streaming_stream_t* stream_obj = resolved_stream.stream;

  iree_hal_streaming_capture_status_t status_internal =
      IREE_HAL_STREAMING_CAPTURE_STATUS_NONE;
  iree_status_t status =
      iree_hal_streaming_capture_status(stream_obj, &status_internal, NULL);
  if (!iree_status_is_ok(status)) {
    hipError_t result =
        iree_status_to_fixed_hip_result(status, hipErrorUnknown);
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  if (status_internal != IREE_HAL_STREAMING_CAPTURE_STATUS_NONE) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorIllegalState);
  }

  status = iree_hal_streaming_begin_capture(stream_obj, capture_mode);
  hipError_t result = iree_status_to_fixed_hip_result(status, hipErrorUnknown);
  iree_hip_resolved_stream_release(&resolved_stream);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

HIPAPI hipError_t hipStreamBeginCaptureToGraph(
    hipStream_t stream, hipGraph_t graph, const hipGraphNode_t* dependencies,
    const void* dependencyData, size_t numDependencies,
    hipStreamCaptureMode mode) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!stream || !graph || (numDependencies > 0 && !dependencies)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (dependencyData) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorNotSupported);
  }
  if (stream == hipStreamLegacy) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
  }

  iree_hal_streaming_capture_mode_t capture_mode;
  switch (mode) {
    case hipStreamCaptureModeGlobal:
      capture_mode = IREE_HAL_STREAMING_CAPTURE_MODE_GLOBAL;
      break;
    case hipStreamCaptureModeThreadLocal:
      capture_mode = IREE_HAL_STREAMING_CAPTURE_MODE_THREAD_LOCAL;
      break;
    case hipStreamCaptureModeRelaxed:
      capture_mode = IREE_HAL_STREAMING_CAPTURE_MODE_RELAXED;
      break;
    default:
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t resolve_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (resolve_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(resolve_result);
  }
  iree_hal_streaming_stream_t* stream_obj = resolved_stream.stream;
  if (!iree_hip_graph_handle_is_live(graph)) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hal_streaming_graph_t* stream_graph = (iree_hal_streaming_graph_t*)graph;
  for (size_t i = 0; i < numDependencies; ++i) {
    iree_hal_streaming_graph_node_t* dependency =
        (iree_hal_streaming_graph_node_t*)dependencies[i];
    if (!dependency || dependency->graph != stream_graph) {
      iree_hip_resolved_stream_release(&resolved_stream);
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(hipErrorInvalidValue);
    }
  }

  iree_hal_streaming_capture_status_t status_internal =
      IREE_HAL_STREAMING_CAPTURE_STATUS_NONE;
  iree_status_t status =
      iree_hal_streaming_capture_status(stream_obj, &status_internal, NULL);
  if (!iree_status_is_ok(status)) {
    hipError_t result =
        iree_status_to_fixed_hip_result(status, hipErrorUnknown);
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  if (status_internal != IREE_HAL_STREAMING_CAPTURE_STATUS_NONE) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorIllegalState);
  }

  status = iree_hal_streaming_begin_capture_to_graph(
      stream_obj, stream_graph, (iree_hal_streaming_graph_node_t**)dependencies,
      numDependencies, capture_mode);
  hipError_t result = iree_status_to_fixed_hip_result(status, hipErrorUnknown);
  iree_hip_resolved_stream_release(&resolved_stream);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Ends stream capture and returns the captured graph.
//
// Parameters:
//  - stream: [IN] Stream to end capture on.
//  - pGraph: [OUT] Pointer to receive the captured graph.
//
// Returns:
//  - hipSuccess: Capture ended successfully.
//  - hipErrorInvalidValue: Invalid stream or pGraph is NULL.
//  - hipErrorStreamCaptureInvalidated: Capture was invalidated.
//  - hipErrorStreamCaptureUnmatched: Unmatched begin/end.
//  - hipErrorStreamCaptureWrongThread: Wrong thread for thread-local.
//
// Synchronization: Stream returns to normal execution mode.
//
// Capture completion:
// - Stops recording operations to graph.
// - Returns complete graph of captured work.
// - Stream resumes normal execution.
// - Graph ready for instantiation.
//
// Graph contents:
// - All operations between begin/end.
// - Preserved dependencies and ordering.
// - Cross-stream work if mode allows.
// - Event synchronization captured.
//
// Error conditions:
// - Invalid operations during capture.
// - Stream synchronization attempted.
// - Blocking operations encountered.
// - Resource allocation failures.
//
// Graph validation:
// - Check for cycles (must be DAG).
// - Verify all dependencies resolved.
// - Ensure device compatibility.
//
// Post-capture:
// - Graph can be instantiated immediately.
// - Stream can begin new capture.
// - Graph independent of stream lifetime.
//
// Multi-GPU:
// - Captured graph may span devices.
// - Device switches preserved in graph.
//
// Warning: Ensure capture was started with hipStreamBeginCapture.
// Mismatched begin/end causes undefined behavior.
//
// See also: hipStreamBeginCapture, hipGraphInstantiate,
//           hipStreamIsCapturing, hipGraphCreate.
HIPAPI hipError_t hipStreamEndCapture(hipStream_t stream, hipGraph_t* pGraph) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!stream) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorIllegalState);
  }

  if (stream == hipStreamLegacy) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t resolve_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (resolve_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(resolve_result);
  }
  iree_hal_streaming_stream_t* stream_obj = resolved_stream.stream;
  iree_hal_streaming_graph_t* graph = NULL;
  if (pGraph) {
    *pGraph = NULL;
  }
  if (!pGraph) {
    iree_hal_streaming_capture_status_t capture_status =
        IREE_HAL_STREAMING_CAPTURE_STATUS_NONE;
    iree_status_t capture_status_result =
        iree_hal_streaming_capture_status(stream_obj, &capture_status, NULL);
    if (!iree_status_is_ok(capture_status_result)) {
      hipError_t result = iree_status_to_fixed_hip_result(capture_status_result,
                                                          hipErrorUnknown);
      iree_hip_resolved_stream_release(&resolved_stream);
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(result);
    }
    if (capture_status != IREE_HAL_STREAMING_CAPTURE_STATUS_INVALIDATED) {
      iree_hip_resolved_stream_release(&resolved_stream);
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(hipErrorIllegalState);
    }
  }

  iree_status_t status =
      iree_hal_streaming_end_capture(stream_obj, pGraph ? &graph : NULL);

  if (iree_status_is_ok(status)) {
    if (pGraph) {
      if (!iree_hip_live_graph_register((hipGraph_t)graph,
                                        IREE_HIP_GRAPH_HANDLE_OWNED)) {
        iree_hal_streaming_graph_release(graph);
        iree_hip_resolved_stream_release(&resolved_stream);
        IREE_TRACE_ZONE_END(z0);
        HIP_RETURN_ERROR(hipErrorOutOfMemory);
      }
      *pGraph = (hipGraph_t)graph;
    }
  } else {
    const iree_status_code_t status_code = iree_status_code(status);
    iree_status_free(status);
    hipError_t result = hipErrorInvalidValue;
    switch (status_code) {
      case IREE_STATUS_ABORTED:
        result = hipErrorStreamCaptureUnjoined;
        break;
      case IREE_STATUS_DATA_LOSS:
        result = hipErrorStreamCaptureInvalidated;
        break;
      case IREE_STATUS_FAILED_PRECONDITION:
        result = hipErrorIllegalState;
        break;
      case IREE_STATUS_NOT_FOUND:
        result = hipErrorStreamCaptureUnmatched;
        break;
      case IREE_STATUS_PERMISSION_DENIED:
        result = hipErrorStreamCaptureWrongThread;
        break;
      default:
        result = hipErrorInvalidValue;
        break;
    }
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Queries if a stream is currently capturing.
//
// Parameters:
//  - stream: [IN] Stream to query.
//  - pCaptureStatus: [OUT] Pointer to receive capture status.
//
// Returns:
//  - hipSuccess: Status queried successfully.
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorStreamCaptureImplicit: Implicit capture query.
//
// Synchronization: This operation is immediate.
//
// Capture status values:
// - hipStreamCaptureStatusNone: Not capturing.
// - hipStreamCaptureStatusActive: Currently capturing.
// - hipStreamCaptureStatusInvalidated: Capture invalidated.
//
// Status meanings:
// - None: Stream in normal execution mode.
// - Active: Between begin and end capture.
// - Invalidated: Error occurred during capture.
//
// Query behavior:
// - Non-blocking status check.
// - Safe to call anytime.
// - Works with NULL stream.
//
// Use cases:
// - Check before synchronization.
// - Verify capture state.
// - Error detection during capture.
// - Conditional code paths.
//
// Invalidation causes:
// - Invalid API calls during capture.
// - Resource allocation failures.
// - Unsupported operations attempted.
//
// Multi-GPU:
// - Status is per-stream.
// - Cross-device captures tracked.
//
// See also: hipStreamBeginCapture, hipStreamEndCapture,
//           hipStreamGetCaptureInfo.
HIPAPI hipError_t hipStreamIsCapturing(hipStream_t stream,
                                       hipStreamCaptureStatus* pCaptureStatus) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!pCaptureStatus) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  if (!stream) {
    // Use default stream.
    iree_hal_streaming_context_t* context =
        iree_hal_streaming_context_current();
    if (!context) {
      *pCaptureStatus = hipStreamCaptureStatusNone;
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(hipSuccess);
    }
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t resolve_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (resolve_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(resolve_result);
  }
  iree_hal_streaming_capture_status_t status_internal =
      IREE_HAL_STREAMING_CAPTURE_STATUS_NONE;
  iree_status_t status = iree_hal_streaming_capture_status(
      resolved_stream.stream, &status_internal, NULL);
  if (!iree_status_is_ok(status)) {
    const hipError_t result =
        iree_status_to_fixed_hip_result(status, hipErrorUnknown);
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  switch (status_internal) {
    case IREE_HAL_STREAMING_CAPTURE_STATUS_NONE:
      *pCaptureStatus = hipStreamCaptureStatusNone;
      break;
    case IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE:
      *pCaptureStatus = hipStreamCaptureStatusActive;
      break;
    case IREE_HAL_STREAMING_CAPTURE_STATUS_INVALIDATED:
      *pCaptureStatus = hipStreamCaptureStatusInvalidated;
      break;
    default:
      iree_hip_resolved_stream_release(&resolved_stream);
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(hipErrorUnknown);
  }

  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets detailed information about stream capture.
//
// Parameters:
//  - stream: [IN] Stream to query.
//  - pCaptureStatus: [OUT] Pointer to receive capture status.
//  - pId: [OUT] Optional pointer to receive capture ID (can be NULL).
//
// Returns:
//  - hipSuccess: Information retrieved successfully.
//  - hipErrorInvalidValue: pCaptureStatus is NULL.
//
// Synchronization: This operation is immediate.
//
// Extended capture information:
// - Status: Current capture state.
// - ID: Unique capture session identifier.
// - ID remains constant during capture.
// - ID changes with each new capture.
//
// Capture ID usage:
// - Track capture sessions.
// - Match related captures.
// - Debug capture issues.
// - Correlate with events.
//
// Status values:
// - None: Not capturing.
// - Active: Currently capturing.
// - Invalidated: Capture failed.
//
// Multi-stream capture:
// - ID shared across captured streams.
// - Helps identify related captures.
// - Cross-stream dependencies tracked.
//
// Multi-GPU:
// - Each device maintains capture IDs.
// - Cross-device captures share ID.
//
// See also: hipStreamIsCapturing, hipStreamBeginCapture,
//           hipStreamEndCapture.
HIPAPI hipError_t hipStreamGetCaptureInfo(
    hipStream_t stream, hipStreamCaptureStatus* pCaptureStatus,
    unsigned long long* pId) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!pCaptureStatus) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  bool is_implicit = false;
  hipError_t implicit_result =
      iree_hip_capture_info_query_is_implicit(stream, &is_implicit);
  if (implicit_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(implicit_result);
  }
  if (is_implicit) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureImplicit);
  }

  if (!stream) {
    // Use default stream.
    iree_hal_streaming_context_t* context =
        iree_hal_streaming_context_current();
    if (!context) {
      *pCaptureStatus = hipStreamCaptureStatusNone;
      if (pId) {
        *pId = 0;
      }
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(hipSuccess);
    }
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t resolve_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (resolve_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(resolve_result);
  }
  iree_hal_streaming_capture_status_t status_internal;
  unsigned long long capture_id;
  iree_status_t status = iree_hal_streaming_capture_status(
      resolved_stream.stream, &status_internal, &capture_id);

  if (!iree_status_is_ok(status)) {
    const hipError_t result =
        iree_status_to_fixed_hip_result(status, hipErrorUnknown);
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  switch (status_internal) {
    case IREE_HAL_STREAMING_CAPTURE_STATUS_NONE:
      *pCaptureStatus = hipStreamCaptureStatusNone;
      break;
    case IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE:
      *pCaptureStatus = hipStreamCaptureStatusActive;
      break;
    case IREE_HAL_STREAMING_CAPTURE_STATUS_INVALIDATED:
      *pCaptureStatus = hipStreamCaptureStatusInvalidated;
      break;
    default:
      iree_hip_resolved_stream_release(&resolved_stream);
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(hipErrorUnknown);
  }
  if (pId) {
    *pId = capture_id;
  }

  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Gets extended stream capture information (v2).
//
// Parameters:
//  - stream: [IN] Stream to query.
//  - captureStatus_out: [OUT] Capture status.
//  - id_out: [OUT] Capture ID (optional, can be NULL).
//  - graph_out: [OUT] Graph being captured (optional, can be NULL).
//  - dependencies_out: [OUT] Dependencies array (optional, can be NULL).
//  - numDependencies_out: [OUT] Number of dependencies (optional, can be NULL).
//
// Returns:
//  - hipSuccess: Information retrieved successfully.
//  - hipErrorInvalidValue: captureStatus_out is NULL.
//  - hipErrorStreamCaptureImplicit: Stream has capture dependencies.
HIPAPI hipError_t hipStreamGetCaptureInfo_v2(
    hipStream_t stream, hipStreamCaptureStatus* captureStatus_out,
    unsigned long long* id_out, hipGraph_t* graph_out,
    const hipGraphNode_t** dependencies_out, size_t* numDependencies_out) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  if (!captureStatus_out) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  bool is_implicit = false;
  hipError_t implicit_result =
      iree_hip_capture_info_query_is_implicit(stream, &is_implicit);
  if (implicit_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(implicit_result);
  }
  if (is_implicit) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureImplicit);
  }

  if (!stream) {
    iree_hal_streaming_context_t* context =
        iree_hal_streaming_context_current();
    if (!context) {
      *captureStatus_out = hipStreamCaptureStatusNone;
      if (id_out) {
        *id_out = 0;
      }
      if (graph_out) {
        *graph_out = NULL;
      }
      if (dependencies_out) {
        *dependencies_out = NULL;
      }
      if (numDependencies_out) {
        *numDependencies_out = 0;
      }
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(hipSuccess);
    }
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t resolve_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (resolve_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(resolve_result);
  }
  iree_hal_streaming_stream_t* stream_obj = resolved_stream.stream;

  iree_slim_mutex_lock(&stream_obj->mutex);
  iree_hal_streaming_capture_status_t capture_status =
      stream_obj->capture_status;
  if (capture_status != IREE_HAL_STREAMING_CAPTURE_STATUS_NONE &&
      stream_obj->capture_graph &&
      iree_atomic_load(&stream_obj->capture_graph->capture_state,
                       iree_memory_order_acquire) ==
          IREE_HAL_STREAMING_GRAPH_CAPTURE_STATE_INVALIDATED) {
    capture_status = IREE_HAL_STREAMING_CAPTURE_STATUS_INVALIDATED;
  }
  switch (capture_status) {
    case IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE:
      *captureStatus_out = hipStreamCaptureStatusActive;
      break;
    case IREE_HAL_STREAMING_CAPTURE_STATUS_INVALIDATED:
      *captureStatus_out = hipStreamCaptureStatusInvalidated;
      break;
    case IREE_HAL_STREAMING_CAPTURE_STATUS_NONE:
    default:
      *captureStatus_out = hipStreamCaptureStatusNone;
      break;
  }
  if (id_out) {
    *id_out = stream_obj->capture_id;
  }
  if (graph_out) {
    *graph_out = capture_status == IREE_HAL_STREAMING_CAPTURE_STATUS_NONE
                     ? NULL
                     : (hipGraph_t)stream_obj->capture_graph;
    if (*graph_out && !iree_hip_live_graph_register(
                          *graph_out, IREE_HIP_GRAPH_HANDLE_BORROWED)) {
      *graph_out = NULL;
      iree_slim_mutex_unlock(&stream_obj->mutex);
      iree_hip_resolved_stream_release(&resolved_stream);
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(hipErrorOutOfMemory);
    }
  }
  if (dependencies_out) {
    *dependencies_out =
        capture_status == IREE_HAL_STREAMING_CAPTURE_STATUS_NONE
            ? NULL
            : (const hipGraphNode_t*)stream_obj->capture_dependencies;
  }
  if (numDependencies_out) {
    *numDependencies_out =
        capture_status == IREE_HAL_STREAMING_CAPTURE_STATUS_NONE
            ? 0
            : stream_obj->capture_dependency_count;
  }
  iree_slim_mutex_unlock(&stream_obj->mutex);

  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Updates dependencies for the next captured node.
//
// Parameters:
//  - stream: [IN] Stream currently capturing.
//  - dependencies: [IN] Array of nodes for next operation to depend on.
//  - numDependencies: [IN] Number of dependencies.
//  - flags: [IN] Update flags (must be 0).
//
// Returns:
//  - hipSuccess: Dependencies updated successfully.
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorStreamCaptureInvalidated: Stream not capturing.
//
// Synchronization: Affects next captured operation.
//
// Dependency injection:
// - Modifies dependencies for next node.
// - Does not affect already captured nodes.
// - Creates edges from specified nodes.
// - Enables complex graph patterns.
//
// Use cases:
// - Connect independent capture sequences.
// - Create custom synchronization points.
// - Merge parallel capture paths.
// - Fix missing dependencies.
//
// Capture flow:
// - Call during active capture.
// - Next operation depends on specified nodes.
// - Subsequent operations follow normal flow.
// - One-time effect per call.
//
// Dependency rules:
// - Nodes must be from same capture.
// - Cannot create cycles.
// - Dependencies validated at capture.
//
// Advanced patterns:
// - Fork-join parallelism.
// - Conditional dependencies.
// - Dynamic graph construction.
//
// Multi-GPU:
// - Dependencies can cross devices.
// - Ensures proper synchronization.
//
// Warning: Invalid dependencies may invalidate entire capture.
// Verify nodes are from current capture session.
//
// See also: hipStreamBeginCapture, hipGraphAddEmptyNode,
//           hipStreamEndCapture.
HIPAPI hipError_t hipStreamUpdateCaptureDependencies(
    hipStream_t stream, hipGraphNode_t* dependencies, size_t numDependencies,
    unsigned int flags) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!stream || (numDependencies > 0 && !dependencies)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  if (stream == hipStreamLegacy) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t resolve_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (resolve_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(resolve_result);
  }
  iree_hal_streaming_stream_t* stream_obj = resolved_stream.stream;

  iree_hal_streaming_capture_dependencies_mode_t mode;
  switch ((hipStreamUpdateCaptureDependenciesFlags)flags) {
    case hipStreamAddCaptureDependencies:
      mode = IREE_HAL_STREAMING_CAPTURE_DEPENDENCIES_ADD;
      break;
    case hipStreamSetCaptureDependencies:
      mode = IREE_HAL_STREAMING_CAPTURE_DEPENDENCIES_SET;
      break;
    default:
      iree_hip_resolved_stream_release(&resolved_stream);
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_status_t status = iree_hal_streaming_update_capture_dependencies(
      stream_obj, (iree_hal_streaming_graph_node_t**)dependencies,
      numDependencies, mode);
  if (!iree_status_is_ok(status)) {
    const iree_status_code_t status_code = iree_status_code(status);
    iree_status_free(status);
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(status_code == IREE_STATUS_FAILED_PRECONDITION
                         ? hipErrorIllegalState
                         : hipErrorInvalidValue);
  }

  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

//===----------------------------------------------------------------------===//
// Memory pool management
//===----------------------------------------------------------------------===//

// Creates a memory pool for stream-ordered allocations.
//
// Parameters:
//  - pool: [OUT] Pointer to receive the created pool handle.
//  - poolProps: [IN] Pool properties structure.
//
// Returns:
//  - hipSuccess: Pool created successfully.
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorNotSupported: Pool type not supported.
//  - hipErrorMemoryAllocation: Insufficient resources.
//
// Synchronization: This operation is synchronous.
//
// Pool properties (hipMemPoolProps):
// - allocType: Allocation type (hipMemAllocationTypePinned, etc.).
// - handleTypes: Export handle types supported.
// - location: Memory location hints.
// - reserved: Reserved for future use.
//
// Pool characteristics:
// - Stream-ordered allocation/deallocation.
// - Automatic memory reuse.
// - Reduced allocation overhead.
// - Better memory utilization.
//
// Allocation behavior:
// - Memory allocated on-demand.
// - Freed memory returned to pool.
// - Pool manages fragmentation.
// - Supports suballocation.
//
// Performance benefits:
// - Faster than hipMalloc/hipFree.
// - Reduced kernel launch overhead.
// - Better memory locality.
// - Efficient resource usage.
//
// Pool sharing:
// - Can be shared between streams.
// - Supports IPC export/import.
// - Multi-process capable.
//
// Multi-GPU:
// - Pool associated with specific device.
// - Cross-device access configurable.
// - Peer access rules apply.
//
// Warning: Pool must be destroyed when no longer needed.
// Active allocations prevent pool destruction.
//
// See also: hipMemPoolDestroy, hipMallocFromPoolAsync,
//           hipMemPoolSetAttribute, hipDeviceSetMemPool.
HIPAPI hipError_t hipMemPoolCreate(hipMemPool_t* pool,
                                   const hipMemPoolProps* poolProps) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!pool || !poolProps) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *pool = NULL;

  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(init_result);
  }

  hipError_t props_result = iree_hip_validate_mem_pool_props(poolProps);
  if (props_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(props_result);
  }
  iree_hal_streaming_device_t* device =
      iree_hal_streaming_device_entry(poolProps->location.id);
  if (!device) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  iree_hal_streaming_mem_pool_props_t props = {
      .alloc_handle_type =
          iree_hip_mem_handle_type_to_uint(poolProps->handleTypes),
      .location_type =
          iree_hip_mem_location_type_to_uint(poolProps->location.type),
      .location_id = poolProps->location.id,
      .max_size = poolProps->maxSize,
  };

  iree_hal_streaming_mem_pool_t* mem_pool = NULL;
  iree_status_t status =
      iree_hal_streaming_mem_pool_create(device->hrx_device, &props, &mem_pool);

  hipError_t result = iree_status_to_hip_result(status);
  if (result == hipSuccess) {
    result = iree_hip_mem_pool_create_handle(mem_pool, poolProps->location.id,
                                             poolProps->allocType,
                                             /*is_default=*/false, pool);
    if (result != hipSuccess) {
      iree_hal_streaming_mem_pool_release(mem_pool);
    }
  }

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Invalidates a user-created pool handle and restores the default if this pool
// was selected. Existing allocations and queued frees retain the compatibility
// pool until their buffer ownership ends. Runtime-owned default handles cannot
// be destroyed by the application.
HIPAPI hipError_t hipMemPoolDestroy(hipMemPool_t pool) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  struct hipMemPool_st* removed_pool = NULL;
  if (!iree_hip_mem_pool_registry_remove(pool, &removed_pool)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  if (removed_pool->allocation_type == hipMemAllocationTypePinned) {
    iree_hal_streaming_device_t* device =
        iree_hal_streaming_device_entry(removed_pool->device_ordinal);
    if (device) {
      iree_hal_streaming_device_reset_mem_pool_if_current(
          device, removed_pool->memory_pool);
    }
  }
  iree_hip_mem_pool_release(removed_pool);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipSuccess);
}

// Sets an attribute of a memory pool.
//
// Parameters:
//  - pool: [IN] Memory pool handle.
//  - attr: [IN] Attribute to set (hipMemPool_attribute enum).
//  - value: [IN] Pointer to new attribute value.
//
// Returns:
//  - hipSuccess: Attribute set successfully.
//  - hipErrorInvalidValue: Invalid pool, attribute, or value.
//  - hipErrorNotSupported: Attribute cannot be modified.
//
// Synchronization: This operation is synchronous.
//
// Settable attributes:
// - hipMemPoolAttrReleaseThreshold: Memory release threshold.
// - hipMemPoolAttrReuseFollowEventDependencies: Event-based reuse.
// - hipMemPoolAttrReuseAllowOpportunistic: Opportunistic reuse.
// - hipMemPoolAttrReuseAllowInternalDependencies: Internal reuse.
//
// Attribute effects:
// - ReleaseThreshold: Bytes to retain before OS release.
// - ReuseFollowEventDependencies: Honor event dependencies.
// - ReuseAllowOpportunistic: Aggressive memory reuse.
// - ReuseAllowInternalDependencies: Reuse within operations.
//
// Performance tuning:
// - Adjust threshold for memory vs performance.
// - Enable opportunistic reuse for throughput.
// - Disable dependencies for deterministic behavior.
//
// Multi-GPU:
// - Attributes apply to pool on all devices.
// - May affect cross-device synchronization.
//
// Warning: Changing attributes affects all future allocations.
// Existing allocations retain original behavior.
//
// See also: hipMemPoolGetAttribute, hipMemPoolCreate,
//           hipMallocFromPoolAsync.
HIPAPI hipError_t hipMemPoolSetAttribute(hipMemPool_t pool,
                                         hipMemPool_attribute attr,
                                         void* value) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!pool || !value) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  uint64_t attr_value = 0;
  switch (attr) {
    case hipMemPoolAttrReleaseThreshold:
    case hipMemPoolAttrReservedMemHigh:
    case hipMemPoolAttrUsedMemHigh:
      attr_value = *(uint64_t*)value;
      break;
    case hipMemPoolAttrReuseFollowEventDependencies:
    case hipMemPoolAttrReuseAllowOpportunistic:
    case hipMemPoolAttrReuseAllowInternalDependencies:
      attr_value = *(int*)value;
      break;
    default:
      IREE_TRACE_ZONE_END(z0);
      HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  struct hipMemPool_st* pool_handle = NULL;
  hipError_t result = iree_hip_mem_pool_registry_acquire(pool, &pool_handle);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  iree_hal_streaming_mem_pool_t* memory_pool = NULL;
  result = iree_hip_mem_pool_retain_backend(pool_handle, &memory_pool);
  iree_hal_streaming_mem_pool_attr_t pool_attr =
      iree_hip_mempool_attr_to_streaming(attr);
  if (result == hipSuccess) {
    iree_status_t status = iree_hal_streaming_mem_pool_set_attribute(
        memory_pool, pool_attr, attr_value);
    result = iree_status_to_hip_result(status);
  }
  iree_hal_streaming_mem_pool_release(memory_pool);
  iree_hip_mem_pool_release(pool_handle);

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Gets an attribute of a memory pool.
//
// Parameters:
//  - pool: [IN] Memory pool handle.
//  - attr: [IN] Attribute to query (hipMemPool_attribute enum).
//  - value: [OUT] Pointer to receive attribute value.
//
// Returns:
//  - hipSuccess: Attribute retrieved successfully.
//  - hipErrorInvalidValue: Invalid pool, attribute, or value.
//
// Synchronization: This operation is immediate.
//
// Queryable attributes:
// - hipMemPoolAttrReleaseThreshold: Current release threshold.
// - hipMemPoolAttrReservedMemCurrent: Currently reserved memory.
// - hipMemPoolAttrReservedMemHigh: Peak reserved memory.
// - hipMemPoolAttrUsedMemCurrent: Currently used memory.
// - hipMemPoolAttrUsedMemHigh: Peak used memory.
// - hipMemPoolAttrReuseFollowEventDependencies: Event reuse setting.
// - hipMemPoolAttrReuseAllowOpportunistic: Opportunistic reuse.
// - hipMemPoolAttrReuseAllowInternalDependencies: Internal reuse.
//
// Statistics:
// - Reserved: Memory held by pool from OS.
// - Used: Memory allocated to application.
// - High watermarks: Peak usage tracking.
//
// Performance monitoring:
// - Track memory efficiency.
// - Identify memory pressure.
// - Optimize pool configuration.
//
// See also: hipMemPoolSetAttribute, hipMemPoolCreate,
//           hipMemPoolTrimTo.
HIPAPI hipError_t hipMemPoolGetAttribute(hipMemPool_t pool,
                                         hipMemPool_attribute attr,
                                         void* value) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!pool || !value) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  struct hipMemPool_st* pool_handle = NULL;
  hipError_t result = iree_hip_mem_pool_registry_acquire(pool, &pool_handle);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  iree_hal_streaming_mem_pool_t* memory_pool = NULL;
  result = iree_hip_mem_pool_retain_backend(pool_handle, &memory_pool);

  uint64_t attr_value = 0;
  iree_hal_streaming_mem_pool_attr_t pool_attr =
      iree_hip_mempool_attr_to_streaming(attr);
  iree_status_t status = iree_ok_status();
  if (result == hipSuccess) {
    status = iree_hal_streaming_mem_pool_get_attribute(memory_pool, pool_attr,
                                                       &attr_value);
  }

  if (result == hipSuccess && iree_status_is_ok(status)) {
    switch (attr) {
      case hipMemPoolAttrReleaseThreshold:
      case hipMemPoolAttrReservedMemCurrent:
      case hipMemPoolAttrReservedMemHigh:
      case hipMemPoolAttrUsedMemCurrent:
      case hipMemPoolAttrUsedMemHigh:
        *(size_t*)value = (size_t)attr_value;
        break;
      case hipMemPoolAttrReuseFollowEventDependencies:
      case hipMemPoolAttrReuseAllowOpportunistic:
      case hipMemPoolAttrReuseAllowInternalDependencies:
        *(int*)value = (int)attr_value;
        break;
      default:
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT);
        break;
    }
  }

  if (result == hipSuccess) {
    result = iree_status_to_hip_result(status);
  }
  iree_hal_streaming_mem_pool_release(memory_pool);
  iree_hip_mem_pool_release(pool_handle);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Sets memory access permissions for a memory pool.
//
// Parameters:
//  - pool: [IN] Memory pool handle.
//  - map: [IN] Array of access descriptors.
//  - count: [IN] Number of access descriptors.
//
// Returns:
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorInvalidDevice: Invalid or unsupported device access.
//
// See also: hipMemPoolGetAccess.
HIPAPI hipError_t hipMemPoolSetAccess(hipMemPool_t pool,
                                      const hipMemAccessDesc* map,
                                      size_t count) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!pool || (count > 0 && !map)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  struct hipMemPool_st* pool_handle = NULL;
  hipError_t result = iree_hip_mem_pool_registry_acquire(pool, &pool_handle);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  int device_count = 0;
  result = hipGetDeviceCount(&device_count);
  if (result == hipSuccess && count > (size_t)device_count) {
    result = hipErrorInvalidDevice;
  }
  for (size_t i = 0; result == hipSuccess && i < count; ++i) {
    if (map[i].location.type != hipMemLocationTypeDevice ||
        (map[i].flags != hipMemAccessFlagsProtNone &&
         map[i].flags != hipMemAccessFlagsProtRead &&
         map[i].flags != hipMemAccessFlagsProtReadWrite)) {
      result = hipErrorInvalidValue;
    } else if (map[i].location.id < 0 || map[i].location.id >= device_count) {
      result = hipErrorInvalidDevice;
    } else if (map[i].location.id != pool_handle->device_ordinal) {
      // Cross-device pool mappings require direct peer access. The streaming
      // runtime does not advertise a peer path without a backend capability
      // source that can establish that mapping.
      result = hipErrorNotSupported;
    } else if (map[i].flags != hipMemAccessFlagsProtReadWrite) {
      result = hipErrorInvalidDevice;
    }
  }
  iree_hip_mem_pool_release(pool_handle);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Gets memory access permissions for a memory pool.
//
// Parameters:
//  - flags: [OUT] Pointer to receive access flags.
//  - pool: [IN] Memory pool handle.
//  - location: [IN] Memory location to query.
//
// Returns:
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorInvalidDevice: Invalid or unsupported device access.
//
// See also: hipMemPoolSetAccess.
HIPAPI hipError_t hipMemPoolGetAccess(hipMemAccessFlags* flags,
                                      hipMemPool_t pool,
                                      hipMemLocation* location) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!flags || !pool || !location) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  struct hipMemPool_st* pool_handle = NULL;
  hipError_t result = iree_hip_mem_pool_registry_acquire(pool, &pool_handle);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  if (location->type != hipMemLocationTypeDevice) {
    result = hipErrorInvalidValue;
  } else {
    int device_count = 0;
    result = hipGetDeviceCount(&device_count);
    if (result == hipSuccess &&
        (location->id < 0 || location->id >= device_count)) {
      result = hipErrorInvalidValue;
    }
    if (result == hipSuccess && location->id != pool_handle->device_ordinal) {
      result = hipErrorNotSupported;
    }
    if (result == hipSuccess) {
      *flags = hipMemAccessFlagsProtReadWrite;
    }
  }
  iree_hip_mem_pool_release(pool_handle);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Trims a memory pool to specified size.
//
// Parameters:
//  - pool: [IN] Memory pool handle.
//  - minBytesToKeep: [IN] Minimum bytes to retain.
//
// Returns:
//  - hipSuccess: Pool trimmed successfully.
//  - hipErrorInvalidValue: Invalid pool.
//
// Releases unused memory back to the system.
//
// See also: hipMemPoolGetAttribute.
HIPAPI hipError_t hipMemPoolTrimTo(hipMemPool_t pool, size_t minBytesToKeep) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!pool) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  struct hipMemPool_st* pool_handle = NULL;
  hipError_t result = iree_hip_mem_pool_registry_acquire(pool, &pool_handle);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  iree_hal_streaming_mem_pool_t* memory_pool = NULL;
  result = iree_hip_mem_pool_retain_backend(pool_handle, &memory_pool);
  if (result == hipSuccess) {
    iree_status_t status =
        iree_hal_streaming_memory_release_completed_async_frees_from_pool(
            memory_pool);
    status = iree_status_join(
        status, iree_hal_streaming_mem_pool_trim(memory_pool, minBytesToKeep));
    result = iree_status_to_hip_result(status);
  }
  iree_hal_streaming_mem_pool_release(memory_pool);
  iree_hip_mem_pool_release(pool_handle);

  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Exports a memory pool to a shareable handle.
//
// Parameters:
//  - handle_out: [OUT] Pointer to receive handle.
//  - pool: [IN] Memory pool to export.
//  - handleType: [IN] Type of handle to create.
//  - flags: [IN] Export flags.
//
// Returns:
//  - hipErrorNotSupported: IPC not implemented.
//
// See also: hipMemPoolImportFromShareableHandle.
HIPAPI hipError_t hipMemPoolExportToShareableHandle(
    void* handle_out, hipMemPool_t pool, hipMemAllocationHandleType handleType,
    unsigned int flags) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  // Not implemented yet - IPC support.
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipErrorNotSupported);
}

// Imports a memory pool from a shareable handle.
//
// Parameters:
//  - pool_out: [OUT] Pointer to receive pool.
//  - handle: [IN] Shareable handle.
//  - handleType: [IN] Type of handle.
//  - flags: [IN] Import flags.
//
// Returns:
//  - hipErrorNotSupported: IPC not implemented.
//
// See also: hipMemPoolExportToShareableHandle.
HIPAPI hipError_t hipMemPoolImportFromShareableHandle(
    hipMemPool_t* pool_out, void* handle, hipMemAllocationHandleType handleType,
    unsigned int flags) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  // Not implemented yet - IPC support.
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipErrorNotSupported);
}

// Exports a pointer from a memory pool for IPC.
//
// Parameters:
//  - shareData_out: [OUT] Export data structure.
//  - ptr: [IN] Pointer to export.
//
// Returns:
//  - hipErrorNotSupported: IPC not implemented.
//
// See also: hipMemPoolImportPointer.
HIPAPI hipError_t
hipMemPoolExportPointer(hipMemPoolPtrExportData* shareData_out, void* ptr) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  // Not implemented yet - IPC support.
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipErrorNotSupported);
}

// Imports a pointer into a memory pool from IPC.
//
// Parameters:
//  - ptr_out: [OUT] Pointer to receive imported pointer.
//  - pool: [IN] Target memory pool.
//  - shareData: [IN] Import data structure.
//
// Returns:
//  - hipErrorNotSupported: IPC not implemented.
//
// See also: hipMemPoolExportPointer.
HIPAPI hipError_t hipMemPoolImportPointer(void** ptr_out, hipMemPool_t pool,
                                          hipMemPoolPtrExportData* shareData) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  // Not implemented yet - IPC support.
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(hipErrorNotSupported);
}

// Sets the default memory pool for a device.
//
// Parameters:
//  - device: [IN] Device ID.
//  - pool: [IN] Memory pool to set as default.
//
// Returns:
//  - hipSuccess: Default pool set.
//  - hipErrorInvalidDevice: Invalid device.
//
// See also: hipDeviceGetMemPool, hipMallocAsync.
HIPAPI hipError_t hipDeviceSetMemPool(int device, hipMemPool_t pool) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_streaming_device_t* device_obj =
      iree_hal_streaming_device_entry(device);
  if (!device_obj) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_status_t status =
      iree_hal_streaming_device_ensure_default_mem_pool(device_obj);
  if (!iree_status_is_ok(status)) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(iree_status_to_hip_result(status));
  }

  struct hipMemPool_st* pool_handle = NULL;
  hipError_t result = iree_hip_mem_pool_registry_acquire(pool, &pool_handle);
  if (result == hipSuccess &&
      (pool_handle->device_ordinal != device ||
       pool_handle->allocation_type != hipMemAllocationTypePinned)) {
    result = hipErrorInvalidValue;
  }
  iree_hal_streaming_mem_pool_t* memory_pool = NULL;
  if (result == hipSuccess) {
    result = iree_hip_mem_pool_retain_backend(pool_handle, &memory_pool);
  }
  if (result == hipSuccess) {
    iree_hal_streaming_device_set_mem_pool(device_obj, memory_pool);
  }
  iree_hal_streaming_mem_pool_release(memory_pool);
  iree_hip_mem_pool_release(pool_handle);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Gets the current memory pool for a device.
//
// Parameters:
//  - pool: [OUT] Pointer to receive pool handle.
//  - device: [IN] Device ID.
//
// Returns:
//  - hipSuccess: Pool retrieved.
//  - hipErrorInvalidValue: pool is NULL.
//  - hipErrorInvalidDevice: Invalid device.
//
// See also: hipDeviceSetMemPool.
HIPAPI hipError_t hipDeviceGetMemPool(hipMemPool_t* pool, int device) {
  HIP_API_BEGIN();
  if (!pool) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure HIP is initialized.
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_device_t* device_obj =
      iree_hal_streaming_device_entry(device);
  if (!device_obj) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_status_t status =
      iree_hal_streaming_device_ensure_default_mem_pool(device_obj);
  if (!iree_status_is_ok(status)) {
    HIP_RETURN_ERROR(iree_status_to_hip_result(status));
  }
  HIP_RETURN_ERROR(iree_hip_mem_pool_get_current(device_obj, device, pool));
}

// Gets the default memory pool for a device.
//
// Parameters:
//  - pool_out: [OUT] Pointer to receive default pool.
//  - device: [IN] Device ID.
//
// Returns:
//  - hipSuccess: Default pool retrieved.
//  - hipErrorInvalidValue: pool_out is NULL.
//  - hipErrorInvalidDevice: Invalid device.
//
// Default pool is used by hipMallocAsync when no pool specified.
//
// See also: hipDeviceSetMemPool, hipMallocAsync.
HIPAPI hipError_t hipDeviceGetDefaultMemPool(hipMemPool_t* pool_out,
                                             int device) {
  HIP_API_BEGIN();
  if (!pool_out) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  // Ensure HIP is initialized.
  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }

  iree_hal_streaming_device_t* device_obj =
      iree_hal_streaming_device_entry(device);
  if (!device_obj) {
    HIP_RETURN_ERROR(hipErrorInvalidDevice);
  }

  iree_status_t status =
      iree_hal_streaming_device_ensure_default_mem_pool(device_obj);
  if (!iree_status_is_ok(status)) {
    HIP_RETURN_ERROR(iree_status_to_hip_result(status));
  }
  HIP_RETURN_ERROR(iree_hip_mem_pool_get_default(
      device, hipMemAllocationTypePinned, pool_out));
}

HIPAPI hipError_t hipMemGetMemPool(hipMemPool_t* pool, hipMemLocation* location,
                                   hipMemAllocationType type) {
  HIP_API_BEGIN();
  if (!pool || !location ||
      !iree_hip_mem_pool_allocation_type_is_supported(type)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *pool = NULL;

  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }
  if (location->type != hipMemLocationTypeDevice || location->id < 0) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_device_t* device =
      iree_hal_streaming_device_entry(location->id);
  if (!device) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_status_t status =
      iree_hal_streaming_device_ensure_default_mem_pool(device);
  if (!iree_status_is_ok(status)) {
    HIP_RETURN_ERROR(iree_status_to_hip_result(status));
  }

  if (type == hipMemAllocationTypePinned) {
    HIP_RETURN_ERROR(iree_hip_mem_pool_get_current(device, location->id, pool));
  }
  HIP_RETURN_ERROR(iree_hip_mem_pool_get_managed_selection(location->id, pool));
}

HIPAPI hipError_t hipMemSetMemPool(hipMemLocation* location,
                                   hipMemAllocationType type,
                                   hipMemPool_t pool) {
  HIP_API_BEGIN();
  if (!location || !pool ||
      !iree_hip_mem_pool_allocation_type_is_supported(type)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  hipError_t init_result = iree_hip_ensure_initialized();
  if (init_result != hipSuccess) {
    HIP_RETURN_ERROR(init_result);
  }
  if (location->type != hipMemLocationTypeDevice || location->id < 0) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hal_streaming_device_t* device =
      iree_hal_streaming_device_entry(location->id);
  if (!device) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_status_t status =
      iree_hal_streaming_device_ensure_default_mem_pool(device);
  if (!iree_status_is_ok(status)) {
    HIP_RETURN_ERROR(iree_status_to_hip_result(status));
  }

  struct hipMemPool_st* pool_handle = NULL;
  hipError_t result = iree_hip_mem_pool_registry_acquire(pool, &pool_handle);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  if (pool_handle->device_ordinal != location->id ||
      pool_handle->allocation_type != type) {
    iree_hip_mem_pool_release(pool_handle);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  if (type == hipMemAllocationTypePinned) {
    iree_hal_streaming_mem_pool_t* memory_pool = NULL;
    result = iree_hip_mem_pool_retain_backend(pool_handle, &memory_pool);
    if (result == hipSuccess) {
      iree_hal_streaming_device_set_mem_pool(device, memory_pool);
    }
    iree_hal_streaming_mem_pool_release(memory_pool);
  } else {
    result = iree_hip_mem_pool_set_managed_selection(location->id, pool_handle);
  }
  iree_hip_mem_pool_release(pool_handle);
  HIP_RETURN_ERROR(result);
}

static hipError_t iree_hip_consume_capture_record_status(iree_status_t status) {
  if (!iree_status_is_ok(status) &&
      iree_status_code(status) == IREE_STATUS_DATA_LOSS) {
    iree_status_free(status);
    return hipErrorStreamCaptureInvalidated;
  }
  return iree_status_to_hip_result(status);
}

typedef struct iree_hip_capture_mem_alloc_t {
  // Captured public allocation parameters.
  hipMemAllocNodeParams params;
  // Prepared address transferred to the capture's allocation node.
  void* dptr;
  // Retained until the recorder accepts or discards this preparation.
  iree_hal_streaming_graph_allocation_t* allocation;
} iree_hip_capture_mem_alloc_t;

static iree_status_t iree_hip_capture_record_mem_alloc(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, void* user_data,
    iree_hal_streaming_graph_node_t** out_terminal_node) {
  iree_hip_capture_mem_alloc_t* capture =
      (iree_hip_capture_mem_alloc_t*)user_data;

  hipMemAllocNodeParams* stored_params = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      &graph->arena, sizeof(*stored_params), (void**)&stored_params));
  *stored_params = capture->params;
  stored_params->dptr = capture->dptr;

  const iree_hal_streaming_graph_mem_alloc_node_attrs_t attrs = {
      .params = stored_params,
      .params_size = sizeof(*stored_params),
      .dptr = capture->dptr,
      .bytesize = capture->params.bytesize,
      .allocation = capture->allocation,
  };
  IREE_RETURN_IF_ERROR(iree_hal_streaming_graph_add_mem_alloc_node(
      graph, dependencies, dependency_count, &attrs, out_terminal_node));
  iree_hal_streaming_graph_allocation_retain(capture->allocation);
  return iree_ok_status();
}

typedef struct iree_hip_capture_mem_free_t {
  void* dptr;
  hipError_t result;
} iree_hip_capture_mem_free_t;

static iree_status_t iree_hip_capture_record_mem_free(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, void* user_data,
    iree_hal_streaming_graph_node_t** out_terminal_node) {
  iree_hip_capture_mem_free_t* capture =
      (iree_hip_capture_mem_free_t*)user_data;
  capture->result = hipSuccess;

  iree_hal_streaming_graph_allocation_t* allocation = NULL;
  iree_status_t status = iree_hal_streaming_graph_allocation_lookup(
      graph->context, (uint64_t)(uintptr_t)capture->dptr, &allocation);
  if (iree_status_is_ok(status) && !allocation) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "captured free requires a graph allocation");
  }
  const iree_hal_streaming_graph_mem_free_node_attrs_t attrs = {
      .dptr = capture->dptr,
      .allocation = allocation,
  };
  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_graph_add_mem_free_node(
        graph, dependencies, dependency_count, &attrs, out_terminal_node);
  }
  if (!iree_status_is_ok(status)) {
    capture->result = hipErrorInvalidValue;
    iree_hal_streaming_graph_allocation_release(allocation);
    return status;
  }
  return iree_ok_status();
}

// Allocates memory asynchronously from the default pool.
//
// Parameters:
//  - ptr: [OUT] Pointer to receive allocated memory.
//  - size: [IN] Size in bytes to allocate.
//  - stream: [IN] Stream for ordered allocation.
//
// Returns:
//  - hipSuccess: Memory allocated successfully.
//  - hipErrorInvalidValue: ptr is NULL.
//  - hipErrorMemoryAllocation: Insufficient memory.
//
// Stream-ordered allocation from device's default pool.
// Memory lifetime tied to stream operations.
//
// See also: hipFreeAsync, hipMallocFromPoolAsync.
HIPAPI hipError_t hipMallocAsync(void** ptr, size_t size, hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  HIP_DEBUG_LOG("[HIP_API] hipMallocAsync: size=%zu stream=%p\n", size,
                (void*)stream);

  if (!ptr) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *ptr = NULL;

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }
  iree_hal_streaming_stream_t* stream_obj = resolved_stream.stream;

  iree_hal_streaming_capture_status_t capture_status =
      IREE_HAL_STREAMING_CAPTURE_STATUS_NONE;
  iree_status_t status =
      iree_hal_streaming_capture_status(stream_obj, &capture_status, NULL);
  if (!iree_status_is_ok(status)) {
    result = iree_status_to_hip_result(status);
  } else if (capture_status == IREE_HAL_STREAMING_CAPTURE_STATUS_INVALIDATED) {
    result = hipErrorStreamCaptureInvalidated;
  } else if (capture_status == IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE) {
    if (size == 0) {
      bool was_capturing = false;
      status = iree_hal_streaming_capture_try_record_noop(stream_obj,
                                                          &was_capturing);
      result = iree_hip_consume_capture_record_status(status);
    } else {
      hrx_device_t device = resolved_stream.context->device_entry->hrx_device;
      const iree_hal_memory_access_t access =
          IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE;
      iree_hip_capture_mem_alloc_t capture = {0};
      capture.params.bytesize = size;
      capture.params.poolProps.allocType = hipMemAllocationTypePinned;
      capture.params.poolProps.location.type = hipMemLocationTypeDevice;
      capture.params.poolProps.location.id =
          (int)resolved_stream.context->device_ordinal;
      // Native address reservation occurs outside capture admission locks.
      status = iree_hal_streaming_graph_allocation_create(
          resolved_stream.context, size, 1, &device, &access,
          &capture.allocation, &capture.dptr);
      bool was_capturing = false;
      if (iree_status_is_ok(status)) {
        status = iree_hal_streaming_capture_try_record_node(
            stream_obj, iree_hip_capture_record_mem_alloc, &capture,
            &was_capturing);
      }
      if (iree_status_is_ok(status) && was_capturing) {
        *ptr = capture.dptr;
      }
      iree_hal_streaming_graph_allocation_release(capture.allocation);
      result = iree_hip_consume_capture_record_status(status);
      if (result == hipSuccess && !was_capturing) {
        // End-capture can win while the address is being prepared. The
        // operation then follows the ordinary stream allocation path.
        iree_hal_streaming_mem_pool_t* pool = NULL;
        result = iree_hip_current_mem_pool(resolved_stream.context, &pool);
        if (result == hipSuccess) {
          result = iree_hip_malloc_from_pool(resolved_stream.context, pool,
                                             size, stream_obj, ptr);
        }
        iree_hal_streaming_mem_pool_release(pool);
      }
    }
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  } else if (size == 0) {
    result = hipSuccess;
  } else {
    // Allocate eagerly from the selected pool. A pending same-stream free can
    // be reused only after its preceding stream operations.
    iree_hal_streaming_mem_pool_t* pool = NULL;
    result = iree_hip_current_mem_pool(resolved_stream.context, &pool);
    if (result == hipSuccess) {
      result = iree_hip_malloc_from_pool(resolved_stream.context, pool, size,
                                         stream_obj, ptr);
    }
    iree_hal_streaming_mem_pool_release(pool);
  }
  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

// Allocates memory asynchronously from a specific pool.
//
// Parameters:
//  - ptr: [OUT] Pointer to receive allocated memory.
//  - size: [IN] Size in bytes to allocate.
//  - pool: [IN] Memory pool to allocate from.
//  - stream: [IN] Stream for ordered allocation.
//
// Returns:
//  - hipSuccess: Memory allocated successfully.
//  - hipErrorInvalidValue: Invalid parameters.
//  - hipErrorMemoryAllocation: Insufficient memory.
//
// Stream-ordered allocation with explicit pool selection.
//
// See also: hipFreeAsync, hipMallocAsync, hipMemPoolCreate.
HIPAPI hipError_t hipMallocFromPoolAsync(void** ptr, size_t size,
                                         hipMemPool_t pool,
                                         hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);
  HIP_DEBUG_LOG(
      "[HIP_API] hipMallocFromPoolAsync: size=%zu pool=%p stream=%p\n", size,
      (void*)pool, (void*)stream);

  if (!ptr) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  *ptr = NULL;
  if (!pool) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t stream_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (stream_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(stream_result);
  }
  iree_hal_streaming_stream_t* stream_obj = resolved_stream.stream;
  if (size == 0) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipSuccess);
  }

  struct hipMemPool_st* pool_handle = NULL;
  hipError_t pool_result =
      iree_hip_mem_pool_registry_acquire(pool, &pool_handle);
  if (pool_result != hipSuccess) {
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(pool_result);
  }

  if (iree_hip_stream_capture_status(stream_obj) !=
      IREE_HAL_STREAMING_CAPTURE_STATUS_NONE) {
    iree_hip_mem_pool_release(pool_handle);
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(hipErrorStreamCaptureUnsupported);
  }

  // The allocation's backing is materialized before this call returns. A pool
  // owned by another device therefore does not require foreign-stream work to
  // make the returned address available, but it cannot reuse a free cached by
  // that stream's context.
  iree_hal_streaming_context_t* allocation_context = resolved_stream.context;
  iree_hal_streaming_stream_t* allocation_stream = stream_obj;
  if (pool_handle->device_ordinal !=
      (int)resolved_stream.context->device_ordinal) {
    iree_hal_streaming_device_t* pool_device =
        iree_hal_streaming_device_entry(pool_handle->device_ordinal);
    if (!pool_device) {
      pool_result = hipErrorInvalidDevice;
    } else {
      iree_status_t status =
          iree_hal_streaming_device_get_or_create_primary_context(
              pool_device, &allocation_context);
      if (!iree_status_is_ok(status)) {
        pool_result = iree_status_to_hip_result(status);
      } else {
        allocation_stream = NULL;
      }
    }
  }

  iree_hal_streaming_mem_pool_t* memory_pool = NULL;
  if (pool_result == hipSuccess) {
    pool_result = iree_hip_mem_pool_retain_backend(pool_handle, &memory_pool);
  }
  if (pool_result == hipSuccess) {
    pool_result = iree_hip_malloc_from_pool(allocation_context, memory_pool,
                                            size, allocation_stream, ptr);
  }
  iree_hal_streaming_mem_pool_release(memory_pool);
  iree_hip_mem_pool_release(pool_handle);
  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(pool_result);
}

// Frees memory asynchronously.
//
// Parameters:
//  - ptr: [IN] Pointer to free (can be NULL).
//  - stream: [IN] Stream for ordered deallocation.
//
// Returns:
//  - hipSuccess: Memory freed successfully.
//  - hipErrorInvalidValue: Invalid stream.
//
// Stream-ordered deallocation. Memory returned to pool
// when stream reaches this operation.
//
// See also: hipMallocAsync, hipMallocFromPoolAsync.
HIPAPI hipError_t hipFreeAsync(void* ptr, hipStream_t stream) {
  HIP_API_BEGIN();
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hip_resolved_stream_t resolved_stream = {0};
  hipError_t resolve_result =
      iree_hip_resolve_registered_stream(stream, &resolved_stream);
  if (resolve_result != hipSuccess) {
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(resolve_result);
  }
  iree_hal_streaming_stream_t* stream_obj = resolved_stream.stream;

  bool was_capturing = false;
  iree_hip_capture_mem_free_t capture = {
      .dptr = ptr,
      .result = hipSuccess,
  };
  iree_status_t status = ptr ? iree_hal_streaming_capture_try_record_node(
                                   stream_obj, iree_hip_capture_record_mem_free,
                                   &capture, &was_capturing)
                             : iree_hal_streaming_capture_try_record_noop(
                                   stream_obj, &was_capturing);
  if (capture.result != hipSuccess) {
    iree_status_free(status);
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(capture.result);
  } else if (!iree_status_is_ok(status) || was_capturing) {
    hipError_t result = iree_hip_consume_capture_record_status(status);
    iree_hip_resolved_stream_release(&resolved_stream);
    IREE_TRACE_ZONE_END(z0);
    HIP_RETURN_ERROR(result);
  }

  status = iree_hal_streaming_memory_free_device_async(
      resolved_stream.context, (iree_hal_streaming_deviceptr_t)ptr, stream_obj);
  hipError_t result;
  if (iree_status_is_ok(status)) {
    result = hipSuccess;
  } else if (iree_status_code(status) == IREE_STATUS_NOT_FOUND) {
    iree_status_free(status);
    result = hipErrorInvalidValue;
  } else {
    result = iree_status_to_hip_result(status);
  }
  iree_hip_resolved_stream_release(&resolved_stream);
  IREE_TRACE_ZONE_END(z0);
  HIP_RETURN_ERROR(result);
}

//===----------------------------------------------------------------------===//
// Virtual memory management
//===----------------------------------------------------------------------===//

// Reserves virtual address space.
HIPAPI hipError_t hipMemAddressReserve(void** ptr, size_t size,
                                       size_t alignment, void* addr,
                                       unsigned long long flags) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(
      iree_hip_vmm_address_reserve(ptr, size, alignment, addr, flags));
}

// Frees reserved virtual address space.
HIPAPI hipError_t hipMemAddressFree(void* devPtr, size_t size) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(iree_hip_vmm_address_free(devPtr, size));
}

// Creates a generic allocation handle.
HIPAPI hipError_t hipMemCreate(hipMemGenericAllocationHandle_t* handle,
                               size_t size, const hipMemAllocationProp* prop,
                               unsigned long long flags) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(iree_hip_vmm_create(handle, size, prop, flags));
}

// Releases a generic allocation handle.
HIPAPI hipError_t hipMemRelease(hipMemGenericAllocationHandle_t handle) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(iree_hip_vmm_release(handle));
}

// Maps virtual memory to a physical allocation.
HIPAPI hipError_t hipMemMap(void* ptr, size_t size, size_t offset,
                            hipMemGenericAllocationHandle_t handle,
                            unsigned long long flags) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(iree_hip_vmm_map(ptr, size, offset, handle, flags));
}

// Unmaps virtual memory.
HIPAPI hipError_t hipMemUnmap(void* ptr, size_t size) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(iree_hip_vmm_unmap(ptr, size));
}

// Sets memory access permissions.
HIPAPI hipError_t hipMemSetAccess(void* ptr, size_t size,
                                  const hipMemAccessDesc* desc, size_t count) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(iree_hip_vmm_set_access(ptr, size, desc, count));
}

// Gets memory access permissions.
HIPAPI hipError_t hipMemGetAccess(unsigned long long* flags,
                                  const hipMemLocation* location, void* ptr) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(iree_hip_vmm_get_access(flags, location, ptr));
}

// Gets allocation granularity.
HIPAPI hipError_t hipMemGetAllocationGranularity(
    size_t* granularity, const hipMemAllocationProp* prop,
    hipMemAllocationGranularity_flags option) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(
      iree_hip_vmm_get_allocation_granularity(granularity, prop, option));
}

// Gets properties from allocation handle.
HIPAPI hipError_t hipMemGetAllocationPropertiesFromHandle(
    hipMemAllocationProp* prop, hipMemGenericAllocationHandle_t handle) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(iree_hip_vmm_get_allocation_properties(prop, handle));
}

// Exports an allocation handle to a shareable handle.
HIPAPI hipError_t hipMemExportToShareableHandle(
    void* shareableHandle, hipMemGenericAllocationHandle_t handle,
    hipMemAllocationHandleType handleType, unsigned long long flags) {
  HIP_API_BEGIN();
  (void)shareableHandle;
  (void)handle;
  (void)handleType;
  (void)flags;
  HIP_RETURN_ERROR(hipErrorNotSupported);
}

// Imports an allocation handle from a shareable handle.
HIPAPI hipError_t hipMemImportFromShareableHandle(
    hipMemGenericAllocationHandle_t* handle, void* osHandle,
    hipMemAllocationHandleType shHandleType) {
  HIP_API_BEGIN();
  (void)handle;
  (void)osHandle;
  (void)shHandleType;
  HIP_RETURN_ERROR(hipErrorNotSupported);
}

// Retains an allocation handle from an address.
HIPAPI hipError_t hipMemRetainAllocationHandle(
    hipMemGenericAllocationHandle_t* handle, void* addr) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(iree_hip_vmm_retain_allocation_handle(handle, addr));
}

//===----------------------------------------------------------------------===//
// Error handling
//===----------------------------------------------------------------------===//

// Error names and descriptions are process-lifetime constants. Keeping the
// pairs in one list prevents the runtime and driver entry points from assigning
// different meanings to the same numeric code.
#define IREE_HIP_ERROR_LIST(X)                                                \
  X(hipSuccess, "no error")                                                   \
  X(hipErrorInvalidValue, "invalid argument")                                 \
  X(hipErrorOutOfMemory, "out of memory")                                     \
  X(hipErrorNotInitialized, "initialization error")                           \
  X(hipErrorDeinitialized, "driver shutting down")                            \
  X(hipErrorProfilerDisabled,                                                 \
    "profiler disabled while using external profiling tool")                  \
  X(hipErrorProfilerNotInitialized, "profiler is not initialized")            \
  X(hipErrorProfilerAlreadyStarted, "profiler already started")               \
  X(hipErrorProfilerAlreadyStopped, "profiler already stopped")               \
  X(hipErrorInvalidConfiguration, "invalid configuration argument")           \
  X(hipErrorInvalidPitchValue, "invalid pitch argument")                      \
  X(hipErrorInvalidSymbol, "invalid device symbol")                           \
  X(hipErrorInvalidDevicePointer, "invalid device pointer")                   \
  X(hipErrorInvalidMemcpyDirection, "invalid copy direction for memcpy")      \
  X(hipErrorInsufficientDriver,                                               \
    "driver version is insufficient for runtime version")                     \
  X(hipErrorMissingConfiguration,                                             \
    "__global__ function call is not configured")                             \
  X(hipErrorPriorLaunchFailure, "unspecified launch failure in prior launch") \
  X(hipErrorInvalidDeviceFunction, "invalid device function")                 \
  X(hipErrorNoDevice, "no ROCm-capable device is detected")                   \
  X(hipErrorInvalidDevice, "invalid device ordinal")                          \
  X(hipErrorInvalidImage, "device kernel image is invalid")                   \
  X(hipErrorInvalidContext, "invalid device context")                         \
  X(hipErrorContextAlreadyCurrent, "context is already current context")      \
  X(hipErrorMapFailed, "mapping of buffer object failed")                     \
  X(hipErrorUnmapFailed, "unmapping of buffer object failed")                 \
  X(hipErrorArrayIsMapped, "array is mapped")                                 \
  X(hipErrorAlreadyMapped, "resource already mapped")                         \
  X(hipErrorNoBinaryForGpu,                                                   \
    "no kernel image is available for execution on the device")               \
  X(hipErrorAlreadyAcquired, "resource already acquired")                     \
  X(hipErrorNotMapped, "resource not mapped")                                 \
  X(hipErrorNotMappedAsArray, "resource not mapped as array")                 \
  X(hipErrorNotMappedAsPointer, "resource not mapped as pointer")             \
  X(hipErrorECCNotCorrectable, "uncorrectable ECC error encountered")         \
  X(hipErrorUnsupportedLimit, "limit is not supported on this architecture")  \
  X(hipErrorContextAlreadyInUse,                                              \
    "exclusive-thread device already in use by a different thread")           \
  X(hipErrorPeerAccessUnsupported,                                            \
    "peer access is not supported between these two devices")                 \
  X(hipErrorInvalidKernelFile, "invalid kernel file")                         \
  X(hipErrorInvalidGraphicsContext, "invalid OpenGL or DirectX context")      \
  X(hipErrorInvalidSource, "device kernel image is invalid")                  \
  X(hipErrorFileNotFound, "file not found")                                   \
  X(hipErrorSharedObjectSymbolNotFound, "shared object symbol not found")     \
  X(hipErrorSharedObjectInitFailed, "shared object initialization failed")    \
  X(hipErrorOperatingSystem,                                                  \
    "OS call failed or operation not supported on this OS")                   \
  X(hipErrorInvalidHandle, "invalid resource handle")                         \
  X(hipErrorIllegalState,                                                     \
    "the operation cannot be performed in the present state")                 \
  X(hipErrorNotFound, "named symbol not found")                               \
  X(hipErrorNotReady, "device not ready")                                     \
  X(hipErrorIllegalAddress, "an illegal memory access was encountered")       \
  X(hipErrorLaunchOutOfResources, "too many resources requested for launch")  \
  X(hipErrorLaunchTimeOut, "the launch timed out and was terminated")         \
  X(hipErrorPeerAccessAlreadyEnabled, "peer access is already enabled")       \
  X(hipErrorPeerAccessNotEnabled, "peer access has not been enabled")         \
  X(hipErrorSetOnActiveProcess,                                               \
    "cannot set while device is active in this process")                      \
  X(hipErrorContextIsDestroyed, "context is destroyed")                       \
  X(hipErrorAssert, "device-side assert triggered")                           \
  X(hipErrorHostMemoryAlreadyRegistered,                                      \
    "part or all of the requested memory range is already mapped")            \
  X(hipErrorHostMemoryNotRegistered,                                          \
    "pointer does not correspond to a registered memory region")              \
  X(hipErrorLaunchFailure, "unspecified launch failure")                      \
  X(hipErrorCooperativeLaunchTooLarge,                                        \
    "too many blocks in cooperative launch")                                  \
  X(hipErrorNotSupported, "operation not supported")                          \
  X(hipErrorStreamCaptureUnsupported,                                         \
    "operation not permitted when stream is capturing")                       \
  X(hipErrorStreamCaptureInvalidated,                                         \
    "operation failed due to a previous error during capture")                \
  X(hipErrorStreamCaptureMerge,                                               \
    "operation would result in a merge of separate capture sequences")        \
  X(hipErrorStreamCaptureUnmatched,                                           \
    "capture was not ended in the same stream as it began")                   \
  X(hipErrorStreamCaptureUnjoined, "capturing stream has unjoined work")      \
  X(hipErrorStreamCaptureIsolation,                                           \
    "dependency created on uncaptured work in another stream")                \
  X(hipErrorStreamCaptureImplicit,                                            \
    "operation would make the legacy stream depend on a capturing blocking "  \
    "stream")                                                                 \
  X(hipErrorCapturedEvent,                                                    \
    "operation not permitted on an event last recorded in a capturing "       \
    "stream")                                                                 \
  X(hipErrorStreamCaptureWrongThread,                                         \
    "attempt to terminate a thread-local capture sequence from another "      \
    "thread")                                                                 \
  X(hipErrorGraphExecUpdateFailure,                                           \
    "the graph update was not performed because it included changes which "   \
    "violated constraints specific to instantiated graph update")             \
  X(hipErrorInvalidResourceType,                                              \
    "resource type is not valid for the operation")                           \
  X(hipErrorInvalidResourceConfiguration,                                     \
    "resource configuration is not valid for the operation")                  \
  X(hipErrorStreamDetached, "stream is detached")                             \
  X(hipErrorUnknown, "unknown error")                                         \
  X(hipErrorRuntimeMemory, "runtime memory call returned error")              \
  X(hipErrorRuntimeOther, "runtime call other than memory returned error")

static const char* iree_hip_lookup_error_name(hipError_t error,
                                              bool* out_is_known) {
  switch (error) {
#define IREE_HIP_ERROR_NAME_CASE(error_code, description) \
  case error_code:                                        \
    *out_is_known = true;                                 \
    return #error_code;
    IREE_HIP_ERROR_LIST(IREE_HIP_ERROR_NAME_CASE)
#undef IREE_HIP_ERROR_NAME_CASE
    case hipErrorTbd:
      *out_is_known = true;
      return "hipErrorTbd";
    default:
      *out_is_known = false;
      return "hipErrorUnknown";
  }
}

static const char* iree_hip_lookup_error_string(hipError_t error,
                                                bool* out_is_known) {
  switch (error) {
#define IREE_HIP_ERROR_STRING_CASE(error_code, description) \
  case error_code:                                          \
    *out_is_known = true;                                   \
    return description;
    IREE_HIP_ERROR_LIST(IREE_HIP_ERROR_STRING_CASE)
#undef IREE_HIP_ERROR_STRING_CASE
    default:
      *out_is_known = false;
      return "unknown error";
  }
}

#undef IREE_HIP_ERROR_LIST

HIPAPI const char* hipGetErrorString(hipError_t error) {
  bool is_known = false;
  return iree_hip_lookup_error_string(error, &is_known);
}

HIPAPI const char* hipGetErrorName(hipError_t error) {
  bool is_known = false;
  return iree_hip_lookup_error_name(error, &is_known);
}

// Handle scoped to THIS shared object (the HIP shim), retained once. See the
// declaration in binding_internal.h and the note on hipGetProcAddress() for why
// the process-global scope is insufficient. Initialization and symbol lookup
// are cold paths; a loader failure leaves the next attempt free to retry.
static void* iree_hip_self_dl_handle_cached = NULL;
static iree_slim_mutex_t iree_hip_self_dl_handle_mutex;
static iree_once_flag iree_hip_self_dl_handle_once = IREE_ONCE_FLAG_INIT;
static void iree_hip_init_self_dl_handle(void) {
  iree_slim_mutex_initialize(&iree_hip_self_dl_handle_mutex);
}

void* iree_hip_self_dl_handle(void) {
  iree_call_once(&iree_hip_self_dl_handle_once, iree_hip_init_self_dl_handle);
  iree_slim_mutex_lock(&iree_hip_self_dl_handle_mutex);
  if (!iree_hip_self_dl_handle_cached) {
    Dl_info info;
    // Public HIP symbols are preemptible. Anchor the module with a private
    // symbol and retain its existing loader identity without loading a copy.
    if (dladdr((void*)&iree_hip_init_self_dl_handle, &info) != 0 &&
        info.dli_fname) {
      iree_hip_self_dl_handle_cached =
          dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
    }
  }
  void* handle = iree_hip_self_dl_handle_cached;
  iree_slim_mutex_unlock(&iree_hip_self_dl_handle_mutex);
  return handle;
}

enum {
  IREE_HIP_API_LOOKUP_DEFAULT = 0,
  IREE_HIP_API_LOOKUP_LEGACY_STREAM = 1,
  IREE_HIP_API_LOOKUP_PER_THREAD_DEFAULT_STREAM = 2,
  IREE_HIP_API_LOOKUP_SUCCESS = 0,
  IREE_HIP_API_LOOKUP_SYMBOL_NOT_FOUND = 1,
  IREE_HIP_DEVICE_PROPERTIES_R0600_VERSION = 600,
};

static bool iree_hip_api_lookup_flags_valid(uint64_t flags) {
  return flags == IREE_HIP_API_LOOKUP_DEFAULT ||
         flags == IREE_HIP_API_LOOKUP_LEGACY_STREAM ||
         flags == IREE_HIP_API_LOOKUP_PER_THREAD_DEFAULT_STREAM;
}

static void iree_hip_api_lookup_outputs_reset(void** function,
                                              void* symbol_status) {
  if (function) {
    *function = NULL;
  }
  if (symbol_status) {
    *(int*)symbol_status = IREE_HIP_API_LOOKUP_SYMBOL_NOT_FOUND;
  }
}

static hipError_t iree_hip_lookup_runtime_symbol(const char* symbol,
                                                 bool prefer_spt,
                                                 void** function,
                                                 void* symbol_status) {
  iree_hip_api_lookup_outputs_reset(function, symbol_status);
  if (!symbol || !symbol[0] || !function) {
    return hipErrorInvalidValue;
  }

  // Resolve symbols against this library, not the process-global scope. A
  // runtime opened with RTLD_LOCAL is absent from the global namespace, so a
  // dlsym(dlopen(NULL), ...) lookup cannot resolve its symbols. Fall back to
  // the global scope only if the self-handle could not be established.
  void* handle = iree_hip_self_dl_handle();
  bool close_handle = false;
  if (!handle) {
    handle = dlopen(NULL, RTLD_LAZY);
    close_handle = handle != NULL;
  }
  if (!handle) {
    *function = NULL;
    if (symbol_status) {
      *(int*)symbol_status = IREE_HIP_API_LOOKUP_SYMBOL_NOT_FOUND;
    }
    return hipErrorSharedObjectInitFailed;
  }

  void* found = NULL;
  const size_t symbol_length = strlen(symbol);
  const size_t spt_suffix_length = sizeof("_spt") - 1;
  const size_t spt_symbol_extra_length = sizeof("_spt");
  const bool is_spt_symbol =
      symbol_length >= spt_suffix_length &&
      strcmp(symbol + symbol_length - spt_suffix_length, "_spt") == 0;
  if (prefer_spt && !is_spt_symbol) {
    if (symbol_length > SIZE_MAX - spt_symbol_extra_length) {
      if (close_handle) {
        dlclose(handle);
      }
      return hipErrorInvalidValue;
    }
    char* spt_symbol = (char*)malloc(symbol_length + spt_symbol_extra_length);
    if (!spt_symbol) {
      if (close_handle) {
        dlclose(handle);
      }
      return hipErrorOutOfMemory;
    }
    memcpy(spt_symbol, symbol, symbol_length);
    memcpy(spt_symbol + symbol_length, "_spt", spt_symbol_extra_length);
    found = dlsym(handle, spt_symbol);
    free(spt_symbol);
  }
  if (!found) {
    found = dlsym(handle, symbol);
  }
  if (close_handle) {
    dlclose(handle);
  }

  *function = found;
  if (symbol_status) {
    *(int*)symbol_status = found ? IREE_HIP_API_LOOKUP_SUCCESS
                                 : IREE_HIP_API_LOOKUP_SYMBOL_NOT_FOUND;
  }
  return found ? hipSuccess : hipErrorInvalidValue;
}

static hipError_t iree_hip_get_proc_address(const char* symbol, void** function,
                                            int hip_version, uint64_t flags,
                                            bool is_spt_api,
                                            void* symbol_status) {
  iree_hip_api_lookup_outputs_reset(function, symbol_status);
  if (!symbol || !symbol[0] || !function ||
      !iree_hip_api_lookup_flags_valid(flags)) {
    return hipErrorInvalidValue;
  }

  bool prefer_spt = flags == IREE_HIP_API_LOOKUP_PER_THREAD_DEFAULT_STREAM;
  if (is_spt_api && flags == IREE_HIP_API_LOOKUP_DEFAULT) {
    prefer_spt = true;
  }

  const char* lookup_symbol = symbol;
  if (strcmp(symbol, "hipGetDeviceProperties") == 0) {
    lookup_symbol = hip_version >= IREE_HIP_DEVICE_PROPERTIES_R0600_VERSION
                        ? "hipGetDevicePropertiesR0600"
                        : "hipGetDevicePropertiesR0000";
    prefer_spt = false;
  } else if (strcmp(symbol, "hipChooseDevice") == 0) {
    lookup_symbol = hip_version >= IREE_HIP_DEVICE_PROPERTIES_R0600_VERSION
                        ? "hipChooseDeviceR0600"
                        : "hipChooseDeviceR0000";
    prefer_spt = false;
  }
  return iree_hip_lookup_runtime_symbol(lookup_symbol, prefer_spt, function,
                                        symbol_status);
}

HIPAPI hipError_t hipGetProcAddress(const char* symbol, void** function,
                                    int hip_version, uint64_t flags,
                                    void* symbol_status) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(iree_hip_get_proc_address(symbol, function, hip_version,
                                             flags, /*is_spt_api=*/false,
                                             symbol_status));
}

HIPAPI hipError_t hipGetProcAddress_spt(const char* symbol, void** function,
                                        int hip_version, uint64_t flags,
                                        void* symbol_status) {
  HIP_API_BEGIN();
  HIP_RETURN_ERROR(iree_hip_get_proc_address(symbol, function, hip_version,
                                             flags, /*is_spt_api=*/true,
                                             symbol_status));
}

HIPAPI hipError_t hipGetDriverEntryPoint(const char* symbol, void** function,
                                         unsigned long long flags,
                                         void* status) {
  HIP_API_BEGIN();
  iree_hip_api_lookup_outputs_reset(function, status);
  if (!iree_hip_api_lookup_flags_valid(flags)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  HIP_RETURN_ERROR(iree_hip_lookup_runtime_symbol(
      symbol, flags == IREE_HIP_API_LOOKUP_PER_THREAD_DEFAULT_STREAM, function,
      status));
}

HIPAPI hipError_t hipGetDriverEntryPoint_spt(const char* symbol,
                                             void** function,
                                             unsigned long long flags,
                                             void* status) {
  HIP_API_BEGIN();
  iree_hip_api_lookup_outputs_reset(function, status);
  if (!iree_hip_api_lookup_flags_valid(flags)) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  const bool prefer_spt = flags != IREE_HIP_API_LOOKUP_LEGACY_STREAM;
  HIP_RETURN_ERROR(
      iree_hip_lookup_runtime_symbol(symbol, prefer_spt, function, status));
}

// Driver API version of hipGetErrorString.
//
// Parameters:
//  - hipError: [IN] HIP error code to get string for.
//  - errorString: [OUT] Pointer to receive the error string.
//
// Returns:
//  - hipSuccess: Error string retrieved successfully.
//  - hipErrorInvalidValue: errorString is NULL.
//
// Synchronization: This operation is synchronous.
//
HIPAPI hipError_t hipDrvGetErrorString(hipError_t hipError,
                                       const char** errorString) {
  HIP_API_BEGIN();
  if (!errorString) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  bool is_known = false;
  *errorString = iree_hip_lookup_error_string(hipError, &is_known);
  HIP_RETURN_ERROR(is_known ? hipSuccess : hipErrorInvalidValue);
}

// Driver API version of hipGetErrorName.
//
// Parameters:
//  - hipError: [IN] HIP error code to get name for.
//  - errorName: [OUT] Pointer to receive the error name.
//
// Returns:
//  - hipSuccess: Error name retrieved successfully.
//  - hipErrorInvalidValue: errorName is NULL.
//
// Synchronization: This operation is synchronous.
//
HIPAPI hipError_t hipDrvGetErrorName(hipError_t hipError,
                                     const char** errorName) {
  HIP_API_BEGIN();
  if (!errorName) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  bool is_known = false;
  *errorName = iree_hip_lookup_error_name(hipError, &is_known);
  HIP_RETURN_ERROR(is_known ? hipSuccess : hipErrorInvalidValue);
}

// Gets and clears the last error from HIP runtime calls.
//
// Parameters: None.
//
// Returns: The last error code set by any HIP runtime call in this thread.
//
// Synchronization: This operation is synchronous.
//
// Error behavior:
// - Returns the last error from this thread.
// - Clears the error after returning it.
// - Returns hipSuccess if no error has occurred.
// - Each thread has its own error state.
//
// Usage pattern:
// ```c
// hipMalloc(&ptr, size);
// hipError_t err = hipGetLastError();
// if (err != hipSuccess) {
//   printf("Error: %s\n", hipGetErrorString(err));
// }
// ```
//
// Warning: This function clears the error. Use hipPeekAtLastError() to
// check without clearing.
//
// See also: hipPeekAtLastError, hipGetErrorString, hipGetErrorName.
HIPAPI hipError_t hipGetLastError(void) {
  return iree_hip_error_state_get_and_clear_last_error();
}

// Gets the result of the most recent HIP API call and clears it.
//
// Parameters: None.
//
// Returns: The result returned by the most recent HIP API call in this thread,
//          then resets the stored command result to hipSuccess.
//
// Synchronization: This operation is synchronous.
//
// Unlike hipGetLastError, this reports successful calls and hipErrorNotReady.
// Querying this command-result slot does not clear the ordinary last error.
//
// See also: hipGetLastError, hipPeekAtLastError, hipGetErrorString.
HIPAPI hipError_t hipExtGetLastError(void) {
  return iree_hip_error_state_get_and_clear_command_error();
}

// Gets the last error without clearing it.
//
// Parameters: None.
//
// Returns: The last error code set by any HIP runtime call in this thread.
//
// Synchronization: This operation is synchronous.
//
// Error behavior:
// - Returns the last error from this thread.
// - Does NOT clear the error.
// - Returns hipSuccess if no error has occurred.
// - Error remains set for subsequent calls.
//
// See also: hipGetLastError, hipGetErrorString.
HIPAPI hipError_t hipPeekAtLastError(void) {
  HIP_API_CAPTURE_ERROR_STATE();
  HIP_RETURN_ERROR(iree_hip_error_state_peek_last_error());
}

//===----------------------------------------------------------------------===//
// Clang Support
//===----------------------------------------------------------------------===//
// clang++ emits code using these __ functions instead of just using the HIP
// APIs directly. It'd be cleaner if it didn't but it does allow us to hook
// things a bit more directly.

typedef struct uint3 {
  union {
    struct {
      uint32_t x;
      uint32_t y;
      uint32_t z;
    };
    uint32_t data[3];
  };
} uint3;

// Registers a fat binary containing device code with the HIP runtime.
//
// Parameters:
//  - data: [IN] Pointer to the fat binary data containing device code.
//              This data is compiler-generated and embedded in the executable.
//              Must remain valid for the lifetime of the registration.
//
// Returns:
//  - Opaque handle to the registered module (actually void** but treated as
//    opaque). This handle is passed to subsequent registration functions
//    (__hipRegisterFunction, __hipRegisterVar) to associate symbols with
//    this module. Returns NULL if registration fails.
//
// Calling context:
// - Called automatically during program startup (before main() or during
//   dlopen) by compiler-generated initialization code.
// - Called once per translation unit that contains __global__ functions or
//   __device__ variables.
// - Thread-safe: Can be called concurrently from multiple threads during
//   dynamic library loading.
//
// Lifetime:
// - The fat binary data must remain valid until __hipUnregisterFatBinary.
// - The returned handle is valid until __hipUnregisterFatBinary is called.
//
// Implementation notes:
// - The fat binary contains all kernels and device variables from a
//   compilation unit.
// - May contain code for multiple GPU architectures.
// - The runtime selects appropriate code for the current device.
// Fat binary wrapper structure passed by the HIP runtime.
// This matches the __CudaFatBinaryWrapper / __hipFatBinaryWrapper structure
// generated by clang for HIP programs.
typedef struct __hipFatBinaryWrapper_t {
  unsigned int magic;    // Magic number (0x48495046 = "HIPF" or 0xBA55FACE)
  unsigned int version;  // Version of the fat binary wrapper
  const void* binary;    // Pointer to the actual fat binary data (CCOB/bundle)
  const void* reserved;  // Reserved for future use
} __hipFatBinaryWrapper;

#define HIP_FAT_BINARY_MAGIC_OLD 0xBA55FACE
#define HIP_FAT_BINARY_MAGIC_NEW 0x48495046  // "HIPF"

HIPAPI void** __hipRegisterFatBinary(const void* data) {
  HIP_DEBUG_LOG("[HIP_API] __hipRegisterFatBinary(%p)\n", data);
  if (!data) {
    return NULL;
  }

  iree_hal_streaming_global_symbol_registry_t* registry =
      iree_hal_streaming_global_symbol_registry();
  if (!registry) {
    return NULL;
  }

  // The data passed is a fat binary wrapper structure, not the binary itself.
  // We need to extract the actual binary pointer from the wrapper.
  const __hipFatBinaryWrapper* wrapper = (const __hipFatBinaryWrapper*)data;

  // Check for the fat binary wrapper magic.
  const void* binary_data = data;
  if (wrapper->magic == HIP_FAT_BINARY_MAGIC_OLD ||
      wrapper->magic == HIP_FAT_BINARY_MAGIC_NEW) {
    // It's a fat binary wrapper - extract the binary pointer.
    binary_data = wrapper->binary;
  }
  // Otherwise, assume data points directly to the binary.

  if (!binary_data) {
    return NULL;
  }

  iree_hal_streaming_module_registration_t* module = NULL;
  iree_status_t status =
      iree_hal_streaming_global_symbol_registry_register_module(
          registry, binary_data, &module);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return NULL;
  }

  // Return the module handle cast to void**.
  // The HIP runtime expects a void** but we just return our opaque handle.
  return (void**)module;
}

// Unregisters a fat binary previously registered with __hipRegisterFatBinary.
//
// Parameters:
//  - modules: [IN] Handle returned from __hipRegisterFatBinary.
//
// Calling context:
// - Called automatically during program shutdown (after main() or during
//   dlclose) by compiler-generated finalization code.
// - Must be called after all kernels from this module have completed.
// - Thread-safe: Serialized with other registration/unregistration calls.
//
// Behavior:
// - Removes all functions and variables associated with this module.
// - Frees any device memory allocated for this module.
// - After this call, all device functions and variables from this module
//   become invalid.
//
// WARNING: Calling kernels from an unregistered module results in undefined
// behavior.
HIPAPI void __hipUnregisterFatBinary(void** modules) {
  if (!modules) {
    return;
  }

  iree_hal_streaming_global_symbol_registry_t* registry =
      iree_hal_streaming_global_symbol_registry();
  if (!registry) {
    return;
  }

  iree_status_t status =
      iree_hal_streaming_global_symbol_registry_unregister_module(
          registry, (iree_hal_streaming_module_registration_t*)modules);
  iree_status_ignore(status);
}

// Registers a __global__ function (kernel) with the HIP runtime.
//
// Parameters:
//  - modules: [IN] Handle from __hipRegisterFatBinary for the containing
//                  module.
//  - hostFunction: [IN] Host-side function pointer (the stub function).
//                       Used as the key for kernel launches.
//  - deviceFunction: [IN] Device function name in the fat binary (mangled).
//                         Must match the symbol name in the device code.
//  - deviceName: [IN] Human-readable kernel name (typically unmangled).
//                     Used for profiling and debugging.
//  - threadLimit: [IN] Maximum threads per block (0 = no limit).
//  - tid: [UNUSED] Thread index remapping (legacy, pass NULL).
//  - bid: [UNUSED] Block index remapping (legacy, pass NULL).
//  - blockDim: [UNUSED] Static block dimensions (legacy, pass NULL).
//  - gridDim: [UNUSED] Static grid dimensions (legacy, pass NULL).
//  - wSize: [UNUSED] Static shared memory size (legacy, pass NULL).
//
// Calling context:
// - Called automatically during program startup after __hipRegisterFatBinary.
// - Called once per __global__ function in the module.
// - Thread-safe: Protected by internal mutex.
//
// Lifetime:
// - The deviceFunction and deviceName strings are string literals in the
//   executable's .rodata section and remain valid for the program lifetime.
// - Registration remains valid until __hipUnregisterFatBinary.
//
// Usage:
// - After registration, kernels are launched using hipLaunchKernel with
//   the hostFunction pointer as the function argument.
HIPAPI void __hipRegisterFunction(void** modules, const void* hostFunction,
                                  char* deviceFunction, const char* deviceName,
                                  unsigned int threadLimit, uint3* tid,
                                  uint3* bid, dim3* blockDim, dim3* gridDim,
                                  int* wSize) {
  if (!modules || !hostFunction || !deviceName) {
    return;
  }

  iree_hal_streaming_global_symbol_registry_t* registry =
      iree_hal_streaming_global_symbol_registry();
  if (!registry) {
    return;
  }

  const uint32_t shared_size = wSize ? *wSize : 0;

  iree_status_t status =
      iree_hal_streaming_global_symbol_registry_insert_function(
          registry, (iree_hal_streaming_module_registration_t*)modules,
          (void*)hostFunction, deviceName, threadLimit, shared_size);
  iree_status_ignore(status);
}

// Registers a __managed__ variable with the HIP runtime.
//
// Parameters:
//  - hipModule: [IN] Handle from __hipRegisterFatBinary for the containing
//                    module.
//  - pointer: [IN/OUT] Pointer to the host-side variable pointer.
//                      Will be updated to point to managed memory.
//  - init_value: [IN] Initial value to copy (can be NULL).
//  - name: [IN] Variable name in device code.
//  - size: [IN] Size of the variable in bytes.
//  - align: [IN] Required alignment in bytes.
//
// Calling context:
// - Called during program startup after __hipRegisterFatBinary.
// - Managed memory allows automatic migration between host and device.
//
// Lifetime:
// - Managed memory persists until module unregistration.
// - The name string must remain valid (typically a string literal).
//
// NOTE: Managed variables are accessible from both host and device code
// without explicit memory transfers. They should not be used in modern code.
HIPAPI void __hipRegisterManagedVar(void* hipModule, void** pointer,
                                    void* init_value, const char* name,
                                    size_t size, unsigned align) {
  if (!hipModule || !pointer || !name) {
    return;
  }

  iree_hal_streaming_global_symbol_registry_t* registry =
      iree_hal_streaming_global_symbol_registry();
  if (!registry) {
    return;
  }

  void* initial_pointer = init_value ? init_value : *pointer;
  if (!initial_pointer) {
    return;
  }

  iree_status_t status =
      iree_hal_streaming_global_symbol_registry_insert_managed_variable(
          registry, (iree_hal_streaming_module_registration_t*)hipModule,
          initial_pointer, pointer, name, size, align);
  iree_status_ignore(status);
}

HIPAPI void __hipRegisterTexture(void** modules, void* var, char* hostVar,
                                 char* deviceVar, int type, int norm, int ext) {
  (void)modules;
  (void)var;
  (void)hostVar;
  (void)deviceVar;
  (void)type;
  (void)norm;
  (void)ext;
}

// Registers a __device__ or __constant__ variable with the HIP runtime.
//
// Parameters:
//  - modules: [IN] Handle from __hipRegisterFatBinary for the containing
//                  module.
//  - var: [IN] Host-side shadow variable address.
//  - hostVar: [IN] Host variable name (typically same as deviceVar).
//  - deviceVar: [IN] Device variable name (for symbol lookup).
//  - ext: [IN] 1 if externally visible, 0 otherwise.
//  - size: [IN] Size of the variable in bytes.
//  - constant: [IN] 1 if __constant__ memory, 0 if __device__ memory.
//  - global: [IN] 1 if globally visible, 0 otherwise.
//
// Calling context:
// - Called during program startup after __hipRegisterFatBinary.
// - Called once per __device__ or __constant__ variable in the module.
//
// Lifetime:
// - The variable remains valid until __hipUnregisterFatBinary.
HIPAPI void __hipRegisterVar(void** modules, void* var, char* hostVar,
                             char* deviceVar, int ext, size_t size,
                             int constant, int global) {
  if (!modules || !var || !deviceVar) {
    return;
  }

  iree_hal_streaming_global_symbol_registry_t* registry =
      iree_hal_streaming_global_symbol_registry();
  if (!registry) {
    return;
  }

  // Register the variable with a default alignment of 8 bytes.
  // The actual alignment is determined by the device variable type.
  iree_status_t status =
      iree_hal_streaming_global_symbol_registry_insert_variable(
          registry, (iree_hal_streaming_module_registration_t*)modules, var,
          deviceVar, size, 8);
  iree_status_ignore(status);
}

// We make the assumption here that the stack depth is always 0 or 1.
// Clang never emits more than one push per stub call and each stub call pops
// exactly once. The whole push/pop design is terrible, anyway, and unless we
// find something that actually uses the stack we keep things simple.
typedef struct iree_hip_call_configuration_t {
  dim3 grid_dim;
  dim3 block_dim;
  size_t shared_mem;
  hipStream_t stream;
  bool valid;  // true if configuration has been pushed
} iree_hip_call_configuration_t;
static IREE_THREAD_LOCAL iree_hip_call_configuration_t iree_hip_call_config = {
    0};

// Pushes kernel launch configuration onto the call stack.
//
// Parameters:
//  - gridDim: [IN] Grid dimensions (number of blocks).
//  - blockDim: [IN] Block dimensions (threads per block).
//  - sharedMem: [IN] Dynamic shared memory size in bytes.
//  - stream: [IN] Stream to launch on (NULL = default stream).
//
// Returns:
//  - hipSuccess: Configuration pushed successfully.
//  - hipErrorInvalidConfiguration: Invalid launch configuration.
//
// Calling context:
// - Used by <<<>>> kernel launch syntax in HIP/CUDA.
// - Must be immediately followed by the kernel call.
// - Thread-local: Each thread has its own configuration stack.
//
// Usage:
// - Compiler transforms kernel<<<grid,block,shared,stream>>>(...) into:
//   __hipPushCallConfiguration(grid, block, shared, stream);
//   kernel(...);
//
// NOTE: The pushed configuration is consumed by the next kernel launch
// on the current thread.
HIPAPI hipError_t __hipPushCallConfiguration(dim3 gridDim, dim3 blockDim,
                                             size_t sharedMem,
                                             hipStream_t stream) {
  HIP_API_BEGIN();
  // Store the configuration in thread-local storage.
  // This will be consumed by the next kernel launch on this thread.
  iree_hip_call_config.grid_dim = gridDim;
  iree_hip_call_config.block_dim = blockDim;
  iree_hip_call_config.shared_mem = sharedMem;
  iree_hip_call_config.stream = stream;
  iree_hip_call_config.valid = true;
  HIP_RETURN_ERROR(hipSuccess);
}

// Pops kernel launch configuration from the call stack.
//
// Parameters:
//  - gridDim: [OUT] Grid dimensions.
//  - blockDim: [OUT] Block dimensions.
//  - sharedMem: [OUT] Dynamic shared memory size.
//  - stream: [OUT] Stream for launch.
//
// Returns:
//  - hipSuccess: Configuration popped successfully.
//  - hipErrorInvalidValue: No configuration on stack.
//
// Calling context:
// - Used internally by kernel stub functions.
// - Retrieves configuration pushed by __hipPushCallConfiguration.
//
// NOTE: This is typically called from compiler-generated kernel stubs
// to retrieve launch parameters.
HIPAPI hipError_t __hipPopCallConfiguration(dim3* gridDim, dim3* blockDim,
                                            size_t* sharedMem,
                                            hipStream_t* stream) {
  HIP_API_BEGIN();
  // Check if configuration has been pushed.
  if (IREE_UNLIKELY(!iree_hip_call_config.valid)) {
    HIP_RETURN_ERROR(hipErrorInvalidConfiguration);
  }

  // Return the pushed configuration.
  if (gridDim) {
    *gridDim = iree_hip_call_config.grid_dim;
  }
  if (blockDim) {
    *blockDim = iree_hip_call_config.block_dim;
  }
  if (sharedMem) {
    *sharedMem = iree_hip_call_config.shared_mem;
  }
  if (stream) {
    *stream = iree_hip_call_config.stream;
  }

  // Mark configuration as consumed.
  iree_hip_call_config.valid = false;
  HIP_RETURN_ERROR(hipSuccess);
}
