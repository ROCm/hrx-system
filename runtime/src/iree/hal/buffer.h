// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_BUFFER_H_
#define IREE_HAL_BUFFER_H_

#include <stdbool.h>
#include <stdint.h>

#include "iree/async/frontier.h"
#include "iree/base/api.h"
#include "iree/hal/atomic.h"
#include "iree/hal/memory/asan_pool.h"
#include "iree/hal/queue.h"
#include "iree/hal/resource.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef struct iree_hal_buffer_allocation_vtable_t
    iree_hal_buffer_allocation_vtable_t;
typedef struct iree_hal_device_t iree_hal_device_t;
typedef struct iree_hal_memory_contract_t iree_hal_memory_contract_t;

//===----------------------------------------------------------------------===//
// Types and Enums
//===----------------------------------------------------------------------===//

// Whole length of the underlying buffer.
#define IREE_HAL_WHOLE_BUFFER ((iree_device_size_t)(-1))

// A bitfield specifying properties for a memory type.
enum iree_hal_memory_type_bits_t {
  IREE_HAL_MEMORY_TYPE_NONE = 0u,

  // The allocator will choose the optimal memory type based on buffer usage.
  // Allocation will succeed if there is a heap available for the allocator to
  // place the memory into.
  //
  // Additional bits restrict the eligible memory types. For example,
  // IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL requires device locality and allows
  // unified memory local to both the device and the host.
  //
  // This bit is only used during allocation.
  IREE_HAL_MEMORY_TYPE_OPTIMAL = 1u << 0,

  // Memory allocated with this type can be mapped for host access using
  // iree_hal_buffer_map_range.
  IREE_HAL_MEMORY_TYPE_HOST_VISIBLE = 1u << 1,

  // The host cache management commands iree_hal_buffer_mapping_flush_range and
  // iree_hal_buffer_mapping_invalidate_range are not needed to flush host
  // writes to the device or make device writes visible to the host,
  // respectively.
  //
  // Coherence is independent of placement: host-local and device-local memory
  // may either be coherent or require explicit host cache management.
  IREE_HAL_MEMORY_TYPE_HOST_COHERENT = 1u << 2,

  // Host accesses are cached. IREE_HAL_MEMORY_TYPE_HOST_COHERENT determines
  // whether explicit host cache management is needed.
  IREE_HAL_MEMORY_TYPE_HOST_CACHED = 1u << 3,

  // Memory allocated with this type is local to the host and accessible as
  // normal host memory. This includes IREE_HAL_MEMORY_TYPE_HOST_VISIBLE.
  //
  // This may be combined with IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL when one
  // unified memory type is local to both the host and device.
  //
  // Host-visible memory without HOST_LOCAL may be remotely accessible or
  // otherwise significantly slower for ordinary host access.
  IREE_HAL_MEMORY_TYPE_HOST_LOCAL =
      IREE_HAL_MEMORY_TYPE_HOST_VISIBLE | (1u << 6),

  // The allocator will choose the optimal memory type based on buffer usage,
  // preferring to place the allocation in host-local memory.
  //
  // Users should set this when it is known that a bulk of accesses to the
  // buffer will be done by the host, such as readback/download staging buffers.
  // Device access may be remote.
  //
  // This bit is only used during allocation.
  // Allocations will fail if there is no host-local memory type that can
  // satisfy all requested usage.
  IREE_HAL_MEMORY_TYPE_OPTIMAL_FOR_HOST =
      IREE_HAL_MEMORY_TYPE_OPTIMAL | IREE_HAL_MEMORY_TYPE_HOST_LOCAL,

  // The device can address this memory for execution, including memory
  // accessed over a remote link.
  IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE = 1u << 4,

  // The backing is local to the device. With physical device placement this
  // refers to the named owner. Peer accesses may still cross a remote link.
  // Unified memory can be local to the participating devices and the host.
  // Locality alone implies no cache policy, atomic support, or bandwidth.
  IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL =
      IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE | (1u << 5),

  // Memory accesses issued by the device bypass its normal cache hierarchy.
  // This is an allocation requirement: drivers must reject the request when
  // they cannot provide an uncached device-memory mapping.
  IREE_HAL_MEMORY_TYPE_DEVICE_UNCACHED = 1u << 7,

  // The allocator will choose the optimal memory type based on buffer usage,
  // preferring to place the allocation in device-local memory.
  //
  // Users should set this when it is known that a bulk of the accesses to the
  // buffer will be done by the device, such as device transfer and dispatch
  // operations or light usage of host -> device upload staging buffers.
  // Host access may be unavailable or remote.
  //
  // This bit is only used during allocation.
  // Allocations will fail if there is no device-local memory type that can
  // satisfy all requested usage.
  IREE_HAL_MEMORY_TYPE_OPTIMAL_FOR_DEVICE =
      IREE_HAL_MEMORY_TYPE_OPTIMAL | IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
};
typedef uint32_t iree_hal_memory_type_t;

// Parses a memory type bitfield from a string.
// See iree_bitfield_parse for usage.
IREE_API_EXPORT iree_status_t iree_hal_memory_type_parse(
    iree_string_view_t value, iree_hal_memory_type_t* out_value);

// Formats a memory type bitfield as a string.
// See iree_bitfield_format for usage.
IREE_API_EXPORT iree_string_view_t iree_hal_memory_type_format(
    iree_hal_memory_type_t value, iree_bitfield_string_temp_t* out_temp);

// Permissions for accessing buffer contents. Alignment is a property of the
// storage and operation-specific mapping promises use
// iree_hal_buffer_map_flags_t.
enum iree_hal_memory_access_bits_t {
  // No access is permitted or required.
  IREE_HAL_MEMORY_ACCESS_NONE = 0u,
  // Memory will be read.
  // If a buffer is only mapped for reading it may still be possible to write to
  // it but the results will be undefined (as it may present coherency issues).
  IREE_HAL_MEMORY_ACCESS_READ = 1u << 0,
  // Memory will be written.
  // If a buffer is only mapped for writing it may still be possible to read
  // from it but the results will be undefined or incredibly slow (as it may
  // be mapped by the driver as uncached).
  IREE_HAL_MEMORY_ACCESS_WRITE = 1u << 1,
  // Memory may be read and written. Mapping with these permissions preserves
  // existing contents unless DISCARD is explicitly requested as a map flag.
  IREE_HAL_MEMORY_ACCESS_ALL =
      IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
};
typedef uint16_t iree_hal_memory_access_t;

// Parses a memory access bitfield from a string.
// See iree_bitfield_parse for usage.
IREE_API_EXPORT iree_status_t iree_hal_memory_access_parse(
    iree_string_view_t value, iree_hal_memory_access_t* out_value);

// Formats a memory access bitfield as a string.
// See iree_bitfield_format for usage.
IREE_API_EXPORT iree_string_view_t iree_hal_memory_access_format(
    iree_hal_memory_access_t value, iree_bitfield_string_temp_t* out_temp);

// Bitfield that defines how a buffer is intended to be used.
// Usage allows the driver to appropriately place the buffer for more
// efficient operations of the specified types. Validation will fail if a buffer
// is used in ways other than it was declared it would be used in.
enum iree_hal_buffer_usage_bits_t {
  IREE_HAL_BUFFER_USAGE_NONE = 0u,

  // ==== IREE_HAL_BUFFER_USAGE_TRANSFER_* =====================================

  // Buffer is used as a source for transfer operations.
  // Buffer may be a source for:
  //   iree_hal_command_buffer_copy_buffer_linear
  //
  // Maps to:
  //  - D3D12_RESOURCE_STATE_COPY_SOURCE
  //  - GPUBufferUsage.COPY_SRC
  //  - VK_BUFFER_USAGE_TRANSFER_SRC_BIT
  IREE_HAL_BUFFER_USAGE_TRANSFER_SOURCE = 1u << 0,

  // Buffer is used as a target for transfer operations.
  // Buffer may be a target for:
  //   iree_hal_command_buffer_fill_buffer_linear
  //   iree_hal_command_buffer_update_buffer_linear
  //   iree_hal_command_buffer_copy_buffer_linear
  //
  // Maps to:
  //  - D3D12_RESOURCE_STATE_COPY_DEST
  //  - GPUBufferUsage.COPY_DST
  //  - VK_BUFFER_USAGE_TRANSFER_DST_BIT
  IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET = 1u << 1,

  // Buffer contents are transferred using DMA operations.
  // Buffer may be a source or target for:
  //   iree_hal_command_buffer_fill_buffer_linear
  //   iree_hal_command_buffer_update_buffer_linear
  //   iree_hal_command_buffer_copy_buffer_linear
  //
  // Maps to:
  //  - D3D12_RESOURCE_STATE_COPY_SOURCE | D3D12_RESOURCE_STATE_COPY_DEST
  //  - GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  //  - VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
  IREE_HAL_BUFFER_USAGE_TRANSFER = IREE_HAL_BUFFER_USAGE_TRANSFER_SOURCE |
                                   IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET,

  // ==== IREE_HAL_BUFFER_USAGE_STORAGE_* =====================================

  // Buffer contents may be read through random-access device storage
  // operations, including dispatch bindings and explicit queue operations.
  // Read-only buffers can enable non-local prefetching and replication.
  IREE_HAL_BUFFER_USAGE_STORAGE_READ = 1u << 10,

  // Buffer contents may be written through random-access device storage
  // operations, including dispatch bindings and explicit queue operations.
  // Write-only buffers can reduce cache pollution and writeback latency.
  IREE_HAL_BUFFER_USAGE_STORAGE_WRITE = 1u << 11,

  // Buffer contents may be read and written through random-access device
  // storage operations. Storage access supports flexible data formats and
  // alignment. Atomic operations may be allowed depending on implementation.
  //
  // Maps to:
  //  - D3D12_UNORDERED_ACCESS_VIEW_DESC::D3D12_BUFFER_UAV
  //    + D3D12_RESOURCE_STATE_UNORDERED_ACCESS
  //  - GPUBufferUsage.STORAGE
  //  - MTLResourceUsageRead | MTLResourceUsageWrite
  //  - VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
  IREE_HAL_BUFFER_USAGE_STORAGE =
      IREE_HAL_BUFFER_USAGE_STORAGE_READ | IREE_HAL_BUFFER_USAGE_STORAGE_WRITE,

  // ==== IREE_HAL_BUFFER_USAGE_DISPATCH_* =====================================

  // Buffer contents are used for indirect dispatch workgroup parameters.
  // Dispatch parameters must be aligned on 16-byte boundaries and be of the
  // form `struct { uint32_t workgroup_xyz[3]; }`.
  //
  // Maps to:
  //  - D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
  //  - GPUBufferUsage.INDIRECT
  //  - MTLResourceUsageRead
  //  - VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
  IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS = 1u << 8,

  // Buffer contents are uniformly read by dispatches.
  // These may occasionally be written as storage buffers in cases of
  // data-dependent sequences but are largely read-only and may have total size
  // limitations (~32-64KB visible per binding).
  //
  // Uniform buffers can be used in place of push constants or as additional
  // storage for when push constant resources are exhausted. As push constants
  // must be recorded into the command buffer any values that may change if the
  // command buffer were to be reused should be put in a mutable uniform
  // buffer instead. By using uniform buffers (vs storage buffers) the hardware
  // can perform better caching and coalescing as they are guaranteed to be
  // read-only across all workgroups in a dispatch.
  //
  // Maps to:
  //  - D3D12_CONSTANT_BUFFER_VIEW_DESC
  //  - GPUBufferUsage.UNIFORM
  //  - MTLResourceUsageRead
  //  - VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
  IREE_HAL_BUFFER_USAGE_DISPATCH_UNIFORM_READ = 1u << 9,

  // Buffer contents are read by dispatches as images.
  // Depending on the implementation this may be ignored or treated the same as
  // IREE_HAL_BUFFER_USAGE_STORAGE_READ.
  IREE_HAL_BUFFER_USAGE_DISPATCH_IMAGE_READ = 1u << 12,

  // Buffer contents are written by dispatches as images.
  // Depending on the implementation this may be ignored or treated the same as
  // IREE_HAL_BUFFER_USAGE_STORAGE_WRITE.
  IREE_HAL_BUFFER_USAGE_DISPATCH_IMAGE_WRITE = 1u << 13,

  // Buffer contents are read and written by dispatches as images.
  // Depending on the implementation this may be ignored or treated the same as
  // IREE_HAL_BUFFER_USAGE_STORAGE. If supported then additional
  // hardware resources may be required to perform the binding.
  //
  // Storage buffers are preferred in most cases due to the more flexible data
  // types and access allowance. On specific hardware images may allow use of
  // fixed-function sampling hardware and texture caches that are not available
  // on the storage buffer path. The largest benefit from using images is around
  // uniform loads (all invocations in a workgroup loading the same location) on
  // low-end hardware in order to tickle driver compiler optimizations. In
  // almost all other cases the image path can incur significant additional
  // latency or correctness hazards especially in data-dependent operations.
  //
  // Maps to:
  //  - D3D12_SHADER_RESOURCE_VIEW_DESC::D3D12_BUFFER_SRV
  //  - MTLResourceUsageRead | MTLResourceUsageWrite
  //  - VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT
  IREE_HAL_BUFFER_USAGE_DISPATCH_IMAGE =
      IREE_HAL_BUFFER_USAGE_DISPATCH_IMAGE_READ |
      IREE_HAL_BUFFER_USAGE_DISPATCH_IMAGE_WRITE,

  // Buffer contents are available for use by all dispatch-related operations.
  IREE_HAL_BUFFER_USAGE_DISPATCH =
      IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS |
      IREE_HAL_BUFFER_USAGE_DISPATCH_UNIFORM_READ |
      IREE_HAL_BUFFER_USAGE_STORAGE | IREE_HAL_BUFFER_USAGE_DISPATCH_IMAGE,

  // ==== IREE_HAL_BUFFER_USAGE_SHARING_* ======================================

  // Buffer can be exported via iree_hal_buffer_export.
  // Exported buffers may require special allocation behavior (dedicated
  // allocations, higher alignment, etc) and may impose lifetime restrictions.
  IREE_HAL_BUFFER_USAGE_SHARING_EXPORT = 1u << 16,

  // Buffer can be automatically replicated across peers.
  // When multiple devices use the same buffer an implementation is allowed to
  // clone the buffer per-device in order to keep accesses local.
  // Implementations are free to ignore this flag if doing so would require
  // additional overhead (managed memory/global locking/etc).
  IREE_HAL_BUFFER_USAGE_SHARING_REPLICATE = 1u << 17,

  // Buffer can be used concurrently by multiple queues.
  // This may incur additional implicit synchronization overhead.
  // When omitted the buffer is assumed to be exclusive to a queue and may not
  // be accessible from other queues without explicit transfer operations.
  IREE_HAL_BUFFER_USAGE_SHARING_CONCURRENT = 1u << 18,

  // Buffer is immutable once initialized and implementations are allowed to
  // avoid synchronization/transfers done in cases where the buffer may be
  // mutable. Implementations are allowed to protect the buffer contents for
  // read-only access if they support it.
  IREE_HAL_BUFFER_USAGE_SHARING_IMMUTABLE = 1u << 19,

  // ==== IREE_HAL_BUFFER_USAGE_MAPPING_* ======================================

  // Buffer may be mapped for scoped host access.
  // Each iree_hal_buffer_map_range must be paired with an
  // iree_hal_buffer_unmap_range.
  //
  // Concurrent access across host and device are not allowed during scoped
  // mappings and will lead to desynchronization. If concurrent access is
  // required then persistent mapping can be used (if supported) and otherwise
  // staging buffers with transfer operations can preserve proper pipelining.
  IREE_HAL_BUFFER_USAGE_MAPPING_SCOPED = 1u << 24,

  // Buffer may be mapped for persistent host access.
  // iree_hal_buffer_map_range _may_ be paired with a matching
  // iree_hal_buffer_unmap_range but it's not required.
  //
  // These mappings can persist for the lifetime of the buffer and allow for
  // concurrent usage from both host and device. Depending on the memory type
  // additional synchronization may be required via flushes and invalidation.
  // Not all implementations support this and of those that do many may place
  // such allocations in slower or more restrictive memory.
  IREE_HAL_BUFFER_USAGE_MAPPING_PERSISTENT = 1u << 25,

  // Buffer is allowed to be mapped only if doing so is cheap.
  // If omitted and one of the other mapping usage flags is set the allocation
  // will fail if the buffer cannot be allocated in mapped memory. This can be
  // used to optimistically request mapping for staging buffers that avoids
  // additional allocations and copies. Code setting this flag is expected to
  // handle the transfers when mapping is not used by checking the allocated
  // buffer usage bits.
  IREE_HAL_BUFFER_USAGE_MAPPING_OPTIONAL = 1u << 26,

  // Indicates that the mapped memory will be accessed by the host randomly.
  // Reads and writes will be non-contiguous or non-temporal and host-cached
  // memory is strongly preferred.
  IREE_HAL_BUFFER_USAGE_MAPPING_ACCESS_RANDOM = 1u << 27,

  // Indicates that the mapped memory will be written sequentially (memcpy/etc).
  // The host will only write to the mapped memory and do so using a sequential
  // operation (memcpy, memset, etc). Reads may fail or be *extremely* slow.
  IREE_HAL_BUFFER_USAGE_MAPPING_ACCESS_SEQUENTIAL_WRITE = 1u << 28,

  // Buffer may be mapped for scoped random-access host access.
  // Allocation will fail if mapping is not available; if attempting to
  // optimistically map in order to avoid staging transfers then add the
  // IREE_HAL_BUFFER_USAGE_MAPPING_OPTIONAL bit.
  //
  // WARNING: mapping can be extremely expensive, use limited hardware
  // resources, introduce data hazards, and synchronize host and device
  // execution. Unless an application knows that such issues will not arise
  // (as in tests where there's never concurrent usage) mapping should be used
  // judiciously: do not assume mapping is a high-performance technique!
  //
  // If an application knows its access characteristics (such as memcpy only)
  // then prefer specifying the bits directly and including
  // IREE_HAL_BUFFER_USAGE_MAPPING_ACCESS_SEQUENTIAL_WRITE. Random access (set
  // by default with this value) can severely harm device performance.
  IREE_HAL_BUFFER_USAGE_MAPPING = IREE_HAL_BUFFER_USAGE_MAPPING_SCOPED |
                                  IREE_HAL_BUFFER_USAGE_MAPPING_ACCESS_RANDOM,

  // ==== IREE_HAL_BUFFER_USAGE_* helpers ======================================

  // Default usage mode covering transfer and random-access storage.
  // Most internal buffers will be allocated for this usage and external buffers
  // should use this unless specific usage is required (such as mapping).
  IREE_HAL_BUFFER_USAGE_DEFAULT =
      IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE,
};
typedef uint32_t iree_hal_buffer_usage_t;

// Returns the aggregate read/write permission implied by |usage|. The result
// describes HAL execution operations only; public host mapping permissions are
// declared independently by iree_hal_pool_host_access_t.
static inline iree_hal_memory_access_t iree_hal_buffer_usage_access(
    iree_hal_buffer_usage_t usage) {
  iree_hal_memory_access_t access = IREE_HAL_MEMORY_ACCESS_NONE;
  if (iree_any_bit_set(usage,
                       IREE_HAL_BUFFER_USAGE_TRANSFER_SOURCE |
                           IREE_HAL_BUFFER_USAGE_STORAGE_READ |
                           IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS |
                           IREE_HAL_BUFFER_USAGE_DISPATCH_UNIFORM_READ |
                           IREE_HAL_BUFFER_USAGE_DISPATCH_IMAGE_READ)) {
    access |= IREE_HAL_MEMORY_ACCESS_READ;
  }
  if (iree_any_bit_set(usage, IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET |
                                  IREE_HAL_BUFFER_USAGE_STORAGE_WRITE |
                                  IREE_HAL_BUFFER_USAGE_DISPATCH_IMAGE_WRITE)) {
    access |= IREE_HAL_MEMORY_ACCESS_WRITE;
  }
  return access;
}

// Parses a buffer usage bitfield from a string.
// See iree_bitfield_parse for usage.
IREE_API_EXPORT iree_status_t iree_hal_buffer_usage_parse(
    iree_string_view_t value, iree_hal_buffer_usage_t* out_value);

// Formats a buffer usage bitfield as a string.
// See iree_bitfield_format for usage.
IREE_API_EXPORT iree_string_view_t iree_hal_buffer_usage_format(
    iree_hal_buffer_usage_t value, iree_bitfield_string_temp_t* out_temp);

// Buffer overlap testing results.
typedef enum iree_hal_buffer_overlap_e {
  // No overlap between the two buffers.
  IREE_HAL_BUFFER_OVERLAP_DISJOINT = 0,
  // Partial overlap between the two buffers.
  IREE_HAL_BUFFER_OVERLAP_PARTIAL,
  // Complete overlap between the two buffers (they are the same).
  IREE_HAL_BUFFER_OVERLAP_COMPLETE,
} iree_hal_buffer_overlap_t;

// Determines buffer mapping behavior.
enum iree_hal_mapping_mode_bits_t {
  // Buffers are mapped as part of a scoped map-access-unmap sequence.
  // If there are any in-flight operations using the buffer contents are
  // undefined though they may deceivingly still seem correct under certain
  // implementations.
  IREE_HAL_MAPPING_MODE_SCOPED = 1u << 0,

  // Buffers are mapped persistently and concurrently accessible by both the
  // host and device. Mapping happens once and so long as there are any live
  // mappings the buffer will remain accessible. Not all implementations or
  // buffer memory types support this, and even ones that do may not support
  // coherent cross-device sharing.
  IREE_HAL_MAPPING_MODE_PERSISTENT = 1u << 1,
};
typedef uint32_t iree_hal_mapping_mode_t;

// Operation-specific mapping promises, independent of buffer permissions.
enum iree_hal_buffer_map_flag_bits_e {
  IREE_HAL_BUFFER_MAP_FLAG_NONE = 0u,

  // Existing contents of the mapped range need not be preserved. Requires
  // WRITE access. Bytes must be initialized before they are read again. This
  // neither waits for prior accesses nor discards bytes outside the range.
  IREE_HAL_BUFFER_MAP_FLAG_DISCARD = 1u << 0,

  // Mapped accesses may alias other accesses occurring concurrently within or
  // across operations. Without this flag accesses carry a C restrict-like
  // non-aliasing promise. This supplies no synchronization, extends no memory
  // lifetime, and does not make overlapping copies valid.
  IREE_HAL_BUFFER_MAP_FLAG_MAY_ALIAS = 1u << 1,
};
typedef uint16_t iree_hal_buffer_map_flags_t;

//===----------------------------------------------------------------------===//
// External storage
//===----------------------------------------------------------------------===//

// A byte range in one storage coordinate system.
typedef struct iree_hal_buffer_range_t {
  // Offset of the first logical byte in the storage.
  iree_device_size_t byte_offset;
  // Number of logical bytes in the range.
  iree_device_size_t byte_length;
} iree_hal_buffer_range_t;

// Constructs a buffer range. IREE_HAL_WHOLE_BUFFER is accepted as |byte_length|
// by APIs that resolve ranges against a known containing extent.
static inline iree_hal_buffer_range_t iree_hal_make_buffer_range(
    iree_device_size_t byte_offset, iree_device_size_t byte_length) {
  return (iree_hal_buffer_range_t){
      /*.byte_offset=*/byte_offset,
      /*.byte_length=*/byte_length,
  };
}

// Independent guarantees about CPU access to a host mapping. Requests name
// required guarantees; query results name established guarantees. An absent
// bit makes no promise about that property, including its opposite. Device
// coherence and release/acquire operations are separate contracts.
typedef uint32_t iree_hal_host_memory_properties_t;
enum iree_hal_host_memory_properties_bits_t {
  IREE_HAL_HOST_MEMORY_PROPERTY_NONE = 0u,
  // CPU reads use caches.
  IREE_HAL_HOST_MEMORY_PROPERTY_READ_CACHED = 1u << 0,
  // CPU reads bypass caches.
  IREE_HAL_HOST_MEMORY_PROPERTY_READ_UNCACHED = 1u << 1,
  // CPU writes use write-back caching. Producers also report READ_CACHED.
  IREE_HAL_HOST_MEMORY_PROPERTY_WRITE_BACK = 1u << 2,
  // CPU writes may combine into bursts. Producers also report READ_UNCACHED.
  IREE_HAL_HOST_MEMORY_PROPERTY_WRITE_COMBINED = 1u << 3,
};

// Returns whether |properties| contains only compatible, defined guarantees.
// Requests may require a write property without separately requiring reads.
static inline bool iree_hal_host_memory_properties_is_valid(
    iree_hal_host_memory_properties_t properties) {
  const iree_hal_host_memory_properties_t cached =
      IREE_HAL_HOST_MEMORY_PROPERTY_READ_CACHED |
      IREE_HAL_HOST_MEMORY_PROPERTY_WRITE_BACK;
  const iree_hal_host_memory_properties_t uncached =
      IREE_HAL_HOST_MEMORY_PROPERTY_READ_UNCACHED |
      IREE_HAL_HOST_MEMORY_PROPERTY_WRITE_COMBINED;
  return !(properties & ~(cached | uncached)) &&
         (!(properties & cached) || !(properties & uncached));
}

// Native representation carried by an external storage value. Equal payload
// bits with different types are different transports and are never silently
// reinterpreted.
typedef enum iree_hal_external_storage_type_e {
  // No payload. The all-zero external storage value has this type.
  IREE_HAL_EXTERNAL_STORAGE_TYPE_NONE = 0,
  // Host virtual address with a caller-defined lifetime.
  IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER = 1,
  // Device virtual address in the exact domain named by provenance.
  IREE_HAL_EXTERNAL_STORAGE_TYPE_DEVICE_ADDRESS = 2,
  // Linux DMA-BUF file descriptor.
  IREE_HAL_EXTERNAL_STORAGE_TYPE_DMA_BUF_FD = 3,
  // File descriptor whose interpretation is identified by provenance.
  IREE_HAL_EXTERNAL_STORAGE_TYPE_OPAQUE_FD = 4,
  // Vulkan opaque Win32 memory handle identified by provenance.
  IREE_HAL_EXTERNAL_STORAGE_TYPE_VULKAN_OPAQUE_WIN32 = 5,
  // NT handle to a committed D3D12 buffer resource.
  IREE_HAL_EXTERNAL_STORAGE_TYPE_D3D12_RESOURCE = 6,
} iree_hal_external_storage_type_t;

// Exact native interpretation of an external storage payload. Portable,
// self-describing transports use an all-zero provenance identity. Opaque
// handles and raw device addresses require the importing pool to advertise the
// same nonzero identity.
typedef struct iree_hal_external_storage_class_t {
  // Native payload representation.
  iree_hal_external_storage_type_t type;
  // Provider-defined interpretation identity.
  uint64_t provenance[2];
} iree_hal_external_storage_class_t;

// Constructs a portable or process-local storage class without opaque
// provider provenance.
static inline iree_hal_external_storage_class_t
iree_hal_make_external_storage_class(iree_hal_external_storage_type_t type) {
  return (iree_hal_external_storage_class_t){
      /*.type=*/type,
      /*.provenance=*/{0, 0},
  };
}

// Returns whether two storage classes have the same exact native
// interpretation.
static inline bool iree_hal_external_storage_class_equal(
    iree_hal_external_storage_class_t lhs,
    iree_hal_external_storage_class_t rhs) {
  return lhs.type == rhs.type && lhs.provenance[0] == rhs.provenance[0] &&
         lhs.provenance[1] == rhs.provenance[1];
}

// Opaque identity of live physical backing within one provider instance.
// Equal nonzero identities prove that two attachments name the same physical
// bytes. An all-zero identity means that the exporter cannot establish
// identity. This is never a native handle and is meaningful only while the
// provider that produced it remains live.
typedef struct iree_hal_physical_memory_id_t {
  // Provider-defined identity words.
  uint64_t words[2];
} iree_hal_physical_memory_id_t;

// Payload selected by iree_hal_external_storage_class_t::type.
typedef union iree_hal_external_storage_payload_t {
  // First host byte of HOST_POINTER storage.
  void* host_pointer;
  // First device byte of DEVICE_ADDRESS storage.
  uint64_t device_address;
  // Nonnegative DMA_BUF_FD or OPAQUE_FD descriptor.
  int64_t file_descriptor;
  // VULKAN_OPAQUE_WIN32 or D3D12_RESOURCE handle.
  void* win32_handle;
} iree_hal_external_storage_payload_t;

// Infallibly releases one external storage payload. The callback is thread-safe
// and must not unwind across the C ABI.
typedef void(IREE_API_PTR* iree_hal_external_storage_release_fn_t)(
    void* user_data, iree_hal_external_storage_class_t storage_class,
    iree_hal_external_storage_payload_t payload);

// Move-owned transport for one physical storage extent. The all-zero value is
// empty. A nonempty value with a null release callback borrows its payload;
// the caller keeps the native owner alive through import or explicit release.
// Copying a nonempty value does not duplicate ownership.
//
// Transport ownership does not extend a queue allocation epoch. Exporters of
// asynchronously allocated memory order queue_dealloca after all foreign uses.
typedef struct iree_hal_external_storage_t {
  // Exact native interpretation of |payload|.
  iree_hal_external_storage_class_t storage_class;
  // Typed native payload.
  iree_hal_external_storage_payload_t payload;
  // Usable extent in this storage coordinate system.
  iree_device_size_t byte_length;
  // Source-established CPU mapping guarantees for HOST_POINTER.
  iree_hal_host_memory_properties_t host_properties;
  // Source-owned envelope available for cache maintenance and registration.
  iree_hal_buffer_range_t maintenance_range;
  // Physical identity established by the exporter, when available.
  iree_hal_physical_memory_id_t physical_backing_id;
  // Optional infallible payload release callback.
  iree_hal_external_storage_release_fn_t release;
  // Opaque value passed to |release|.
  void* release_user_data;
} iree_hal_external_storage_t;

// Releases and zeros a move-owned external storage value. This does not wait,
// flush, or extend the lifetime of a separately managed logical allocation.
IREE_API_EXPORT void iree_hal_external_storage_release(
    iree_hal_external_storage_t* storage);

//===----------------------------------------------------------------------===//
// iree_hal_buffer_placement_t
//===----------------------------------------------------------------------===//

// Flags describing the placement of a buffer on a device and its allocation
// semantics. This information is only valid on allocated buffers and not
// wrappers that may hold references to them.
typedef uint32_t iree_hal_buffer_placement_flags_t;
enum iree_hal_buffer_placement_flag_bits_t {
  IREE_HAL_BUFFER_PLACEMENT_FLAG_NONE = 0u,
  // Buffer was allocated with iree_hal_queue_alloca and can be deallocated with
  // iree_hal_queue_dealloca.
  IREE_HAL_BUFFER_PLACEMENT_FLAG_ASYNCHRONOUS = 1u << 0,
  // TODO(benvanik): flags for discrete/external to allow for quick export
  // checks.
};

// Describes the origin of an allocated buffer.
// This is used internally to route buffers back to pools and can be used by
// hosting layers to route deallocations to the originating device.
// This information is generally only valid for allocated buffers (the result of
// an iree_hal_buffer_allocated_buffer query).
typedef struct iree_hal_buffer_placement_t {
  // The device the buffer was allocated from. Unretained.
  // Only valid for allocated buffers and not any intermediates (subspans, etc).
  // May be NULL if the buffer is not associated with any particular device such
  // as a free-floating heap-allocated buffer on the host.
  iree_hal_device_t* device;
  // Queue families on the device that may access the buffer. This may be
  // broader than the original request when additional families can access the
  // buffer without penalty. Queue operations may only use the buffer when their
  // family is included in this set.
  iree_hal_queue_family_affinity_t queue_family_affinity;
  // Describes the placement behavior of a buffer on a device and its allocation
  // semantics.
  iree_hal_buffer_placement_flags_t flags;
  // Reserved for future placement metadata. Must be zero.
  uint32_t reserved;
} iree_hal_buffer_placement_t;

// Returns a placement indicating that the buffer has no direct device it is
// associated with. Commonly used for free-floating buffer handles such as heap
// wrapped or allocated buffers that come from outside of the HAL.
static inline iree_hal_buffer_placement_t iree_hal_buffer_placement_undefined(
    void) {
  iree_hal_buffer_placement_t placement = {0};
  return placement;
}

// Returns true if the |placement| is undefined and the buffer has no direct
// device it is associated with.
static inline bool iree_hal_buffer_placement_is_undefined(
    const iree_hal_buffer_placement_t placement) {
  return placement.device == NULL;
}

//===----------------------------------------------------------------------===//
// iree_hal_buffer_mapping_t
//===----------------------------------------------------------------------===//

// Implementation-specific private mapping data.
typedef struct iree_hal_buffer_mapping_impl_t {
  // Byte offset within the buffer where the mapped data begins.
  iree_device_size_t byte_offset;
  // Used for validation only.
  iree_hal_memory_access_t allowed_access;
  // Operation flags captured when the mapping is prepared.
  iree_hal_buffer_map_flags_t flags;
  // Tracking flags.
  uint32_t is_persistent : 1;
  uint32_t reserved_flags : 31;
  // Backing implementation data.
  // For backends that require additional tracking (shadow data structures/etc)
  // this can be used to store references to them for the duration of the
  // mapping.
  uint64_t reserved[1];
} iree_hal_buffer_mapping_impl_t;

// Reference to a buffer's mapped memory.
typedef struct iree_hal_buffer_mapping_t {
  // Contents of the buffer. Behavior is undefined if an access is performed
  // whose type was not specified during mapping.
  //
  // The bytes available may be greater than what was requested if platform
  // alignment rules require it. Only memory defined by the given span may be
  // accessed.
  iree_byte_span_t contents;

  // Buffer providing the backing storage for the mapping.
  // When mapped with IREE_HAL_MAPPING_MODE_SCOPED the buffer will be retained
  // until it is unmapped. When mapped with IREE_HAL_MAPPING_MODE_PERSISTENT the
  // caller is responsible for retaining the buffer.
  struct iree_hal_buffer_t* buffer;

  // Used internally - do not modify.
  // Implementations are allowed to use the reserved fields for their own
  // storage but should otherwise ignore the remaining parts.
  iree_hal_buffer_mapping_impl_t impl;
} iree_hal_buffer_mapping_t;

//===----------------------------------------------------------------------===//
// iree_hal_buffer_release_callback_t
//===----------------------------------------------------------------------===//

typedef void(IREE_API_PTR* iree_hal_buffer_release_fn_t)(
    void* user_data, struct iree_hal_buffer_t* buffer);

// A callback issued when a buffer is released.
typedef struct {
  // Callback function pointer.
  iree_hal_buffer_release_fn_t fn;
  // User data passed to the callback function. Unowned.
  void* user_data;
} iree_hal_buffer_release_callback_t;

// Returns a no-op buffer release callback that implies that no cleanup is
// required.
static inline iree_hal_buffer_release_callback_t
iree_hal_buffer_release_callback_null(void) {
  iree_hal_buffer_release_callback_t callback = {NULL, NULL};
  return callback;
}

//===----------------------------------------------------------------------===//
// iree_hal_buffer_t
//===----------------------------------------------------------------------===//

// Allocated memory buffer wrapper type and utilities.
//
// Buffers are the basic unit of memory used by the inference system. They may
// be allocated such that they are accessible from the host (normal C++ code
// running on the main CPU), a particular device (such as an accelerator) or
// family of devices, or from some mix of all of those.
//
// The type of memory a buffer is allocated within has implications on it's
// performance and lifetime. For example if an application attempts to use a
// host-allocated buffer (IREE_HAL_MEMORY_TYPE_HOST_LOCAL) on an accelerator
// with discrete memory the accelerator may either be unable to access the
// memory or take a non-trivial performance hit when attempting to do so
// (involving setting up kernel mappings, doing DMA transfers, etc). Likewise,
// trying to access a device-allocated buffer
// (IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL) may incur similar overhead or not be
// possible at all. This may be due to restrictions in the memory visibility,
// address spaces, mixed endianness or pointer widths, and other weirdness.
//
// The memory types (defined by a bitfield of iree_hal_memory_type_t values)
// that a particular context (host or device) may use vary from device to device
// and must be queried by the application when allocating buffers. It's strongly
// recommended that the most specific memory type be set as possible. For
// example allocating a buffer with IREE_HAL_MEMORY_TYPE_HOST_COHERENT even when
// it will never be used in a way that requires coherency may occupy address
// space reservations or memory mapping that would otherwise not be needed.
//
// As buffers may sometimes not be accessible from the host the base buffer type
// does not allow for direct void* access and instead buffers must be either
// manipulated using utility functions (such as ReadData or WriteData) or by
// mapping them into a host-accessible address space via MapMemory. Buffers must
// be unmapped before any command may use them.
//
// Buffers may equate (roughly) 1:1 with an allocation either from the host heap
// or a device. iree_hal_buffer_subspan can be used to reference subspans of
// buffers like std::span - though unlike std::span the returned buffer holds
// a reference to the parent buffer.
typedef struct iree_hal_buffer_t iree_hal_buffer_t;

typedef struct iree_async_notification_t iree_async_notification_t;
typedef struct iree_async_frontier_tracker_t iree_async_frontier_tracker_t;

// Native representation selected when an access contract is prepared. Ordinary
// execution uses its backend's representation; storage usage alone does not
// require a raw device address.
typedef enum iree_hal_buffer_interface_e {
  IREE_HAL_BUFFER_INTERFACE_HOST = 0,
  IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS = 1,
  IREE_HAL_BUFFER_INTERFACE_VULKAN_BUFFER = 2,
  IREE_HAL_BUFFER_INTERFACE_XDNA_SHIM_DMA = 3,
  IREE_HAL_BUFFER_INTERFACE_XDNA_FIRMWARE = 4,
  IREE_HAL_BUFFER_INTERFACE_RDMA = 5,
  // Retained native file-I/O registration for the requesting queue family.
  // Selects file-capable backing and prepares registration before the buffer
  // becomes usable. This does not grant public host-mapping access.
  IREE_HAL_BUFFER_INTERFACE_REGISTERED_IO = 6,
  IREE_HAL_BUFFER_INTERFACE_REMOTE = 7,
  IREE_HAL_BUFFER_INTERFACE_WEBGPU_BUFFER = 8,
  // Native storage that can supply pages to a virtual reservation. Request
  // this interface explicitly when constructing the source pool.
  IREE_HAL_BUFFER_INTERFACE_MAPPING_SOURCE = 9,
  IREE_HAL_BUFFER_INTERFACE_COUNT = 10,
} iree_hal_buffer_interface_t;

// Prepared native identity. The access contract fixes the payload for each
// slot. Storage and native registrations are borrowed for the allocation epoch;
// copying this value neither retains them nor grants public host mapping.
typedef union iree_hal_buffer_native_binding_t {
  // Host execution address, independent of application mapping permissions.
  uint8_t* host_pointer;
  // Address for DEVICE_ADDRESS or the selected XDNA address interface.
  uint64_t device_address;
  // Remappable storage prepared for one exact memory scope. The target
  // reservation backend interprets the descriptor; it is not a device address.
  struct {
    // Borrowed native descriptor owned by the source allocation.
    const void* descriptor;
    // Native source offset/length alignment, in bytes; a nonzero power of two.
    uint32_t granularity;
    // Byte offset within the descriptor's native storage.
    uint64_t offset;
  } mapping_source;
  // Vulkan resource identity and view position; buffer contains VkBuffer bits.
  struct {
    // Native VkBuffer handle.
    uint64_t buffer;
    // Byte offset within the native resource.
    uint64_t offset;
  } vulkan;
  // WebGPU resource identity and view position.
  struct {
    // Native GPUBuffer bridge handle.
    uint64_t buffer;
    // Byte offset within the native resource.
    uint64_t offset;
  } webgpu;
  // Registration prepared for one exact endpoint.
  struct {
    // IOVA of the view's first byte.
    uint64_t address;
    // Local registration key.
    uint32_t local_key;
    // Remote key when remote access was established.
    uint32_t remote_key;
  } rdma;
  // Registration owned by a native I/O adapter.
  struct {
    // Borrowed adapter registration table.
    const void* table;
    // Prepared registration index.
    uint32_t index;
    // Byte offset within the registered storage.
    uint64_t offset;
  } registered_io;
  // Identity in an external transport's object namespace.
  struct {
    // Object identifier scoped to its endpoint/session.
    uint64_t object_id;
    // Byte offset within the remote object.
    uint64_t offset;
  } remote;
} iree_hal_buffer_native_binding_t;

// A slot prepared for one memory contract and native interface. Slots from
// unrelated contracts are not interchangeable, even in the same device group.
typedef struct iree_hal_buffer_native_binding_slot_t {
  // Dense index in the contract's binding array.
  uint16_t index;
  // Payload representation and offset arithmetic for this slot.
  uint16_t type;
} iree_hal_buffer_native_binding_slot_t;

// Sentinel for an interface with no prepared native binding.
#define IREE_HAL_BUFFER_NATIVE_BINDING_INDEX_NONE UINT16_MAX

// Immutable native table format captured by the storage producer. Generic
// bindings occupy the prefix; trailing backend facts are value data, aligned
// no more strictly than a binding. Any referenced storage is borrowed from the
// materialized backing. Copying a table never acquires native ownership.
typedef struct iree_hal_buffer_binding_layout_t {
  // Complete table size in bytes, including trailing backend facts.
  uint32_t byte_length;
  // Number of generic native binding entries at the start of the table.
  uint16_t binding_count;
  // Private host execution slot, or NATIVE_BINDING_INDEX_NONE.
  uint16_t host_binding_index;
  // Borrowed interface type per entry; determines native offset arithmetic.
  const uint16_t* types;
} iree_hal_buffer_binding_layout_t;

// Native format used by coherent host buffers, independent of public maps.
IREE_API_EXPORT const iree_hal_buffer_binding_layout_t*
iree_hal_heap_buffer_binding_layout(void);

// Extent of the bounds updates the caller may issue through advise_asan.
typedef uint32_t iree_hal_asan_prepare_flags_t;
enum iree_hal_asan_prepare_flag_bits_e {
  // Each update covers the entire prepared backing range. The user bytes
  // within it may still occupy a shorter span, with padding on either side.
  IREE_HAL_ASAN_PREPARE_FLAG_NONE = 0u,
  // Reserve capacity for updates to any subrange aligned to shadow granules.
  // Each advise_asan replaces bounds in [offset, offset + backing_length)
  // from its layout and preserves all bounds outside that interval.
  IREE_HAL_ASAN_PREPARE_FLAG_ALLOW_SUBRANGE_UPDATES = 1u << 0,
};

// Capacity for future ordered ASAN bounds updates. Preparing or releasing
// capacity leaves current bounds and physical mappings unchanged.
typedef struct iree_hal_buffer_asan_preparation_t {
  // Backing coordinates, including all allocator padding.
  iree_hal_buffer_range_t range;
  // Scope of future updates, independent of how the caller acquired the range.
  iree_hal_asan_prepare_flags_t flags;
  // Optional owned output. Hold through the last update and release before
  // returning the backing range.
  iree_hal_resource_t* owner;
} iree_hal_buffer_asan_preparation_t;

// Native allocation lifecycle operations. Admission may fail when acquiring
// backing. Subsequent advice is infallible at caller-ordered allocation and
// release execution boundaries.
typedef struct iree_hal_buffer_range_advice_t {
  // Borrowed native allocation state, covered by the backing's lifetime.
  void* user_data;
  // A NULL preparation checks only the policy. Otherwise, success guarantees
  // capacity for the updates described by range and flags. Return one owned
  // reference, or NULL if the backing already supplies that capacity.
  // Failure transfers no ownership. |options| and |preparation| are borrowed
  // for the call.
  iree_status_t (*prepare_asan)(
      void* user_data, const iree_hal_asan_pool_options_t* options,
      iree_hal_buffer_asan_preparation_t* preparation);
  // Prepares an exclusively owned, retired range in native coordinates.
  // May touch its contents; bytes outside the range remain unchanged.
  void (*prefault)(void* user_data, iree_device_size_t offset,
                   iree_device_size_t length);
  // Applies advice in native backing coordinates. The layout is borrowed
  // for the call.
  void (*advise_asan)(void* user_data, iree_device_size_t offset,
                      iree_hal_asan_range_advice_flags_t flags,
                      const iree_hal_asan_allocation_layout_t* layout);
} iree_hal_buffer_range_advice_t;

// Native allocation or registered page-cover geometry established by the
// storage provider. A registration's cover may differ from the original source
// allocation. This is informational and grants neither access to padding nor
// an ownership claim.
// Unknown geometry is zero; a host pointer alone does not establish its source
// allocation extent. This excludes driver/allocator metadata, reserved virtual
// address slack and residency accounting.
typedef struct iree_hal_buffer_allocation_info_t {
  // Complete native allocation payload extent, including known padding.
  iree_device_size_t byte_length;
  // Backing coordinate zero within the native allocation payload.
  iree_device_size_t byte_offset;
  // Native allocation-size granularity, or zero when not established.
  iree_device_size_t granularity;
} iree_hal_buffer_allocation_info_t;

// Immutable cold facts embedded in the owner of prepared native storage.
// This is borrowed value data, not another resource or an origin-pool link.
// The sealed device group and the allocation epoch must outlive all consumers.
// Virtual reservations publish alignment and progress services only; physical
// facts remain unknown and range advice is unavailable until established by
// an actual storage source. Mapped sources are queried independently.
typedef struct iree_hal_buffer_backing_facts_t {
  // Shared capacity notification on the allocation's progress owner.
  iree_async_notification_t* notification;
  // Sealed-group completion tracker for exact inherited reuse prerequisites.
  iree_async_frontier_tracker_t* tracker;
  // Native range lifecycle operations; NULL when unavailable.
  const iree_hal_buffer_range_advice_t* advice;
  // Source-owned envelope available for cache maintenance and registration in
  // backing coordinates.
  iree_hal_buffer_range_t maintenance_range;
  // Source-established host properties of the backing storage.
  iree_hal_host_memory_properties_t host_properties;
  // Physical identity established by the storage source, when available.
  // Identity alone does not establish byte correspondence between attachments.
  iree_hal_physical_memory_id_t physical_backing_id;
  // Native payload geometry, independent of visible and maintenance ranges.
  iree_hal_buffer_allocation_info_t native_allocation;
  // Guaranteed power-of-two alignment of byte zero in native coordinates.
  iree_device_size_t allocation_alignment;
  // Minimum independently maintained byte granule; one for coherent storage.
  iree_device_size_t maintenance_alignment;
  // Atomic operations available on naturally aligned locations in this backing.
  iree_hal_atomic_operation_capabilities_t atomic_operations;
} iree_hal_buffer_backing_facts_t;

// Prepared storage facts carried by a buffer independently of its native handle
// representation. The visible length remains iree_hal_buffer_byte_length().
typedef struct iree_hal_buffer_memory_view_t {
  // Borrowed immutable access contract, flattened from the allocation owner.
  // NULL for storage described solely by allocation parameters.
  iree_hal_memory_contract_t* contract;
  // Borrowed native binding array, or NULL without prepared native access.
  // The array address is immutable; queue-ordered allocations publish its
  // entries at commitment, before any caller-ordered execution access.
  const iree_hal_buffer_native_binding_t* bindings;
  // Visible byte zero in the binding array's native coordinates. Independent
  // of the advice origin: a native resource may cover only part of a slab.
  iree_device_size_t binding_offset;
  // Borrowed immutable backing facts, or NULL before storage is prepared.
  const iree_hal_buffer_backing_facts_t* backing;
  // Visible byte zero in the backing's native advice/alignment coordinates.
  iree_device_size_t offset;
  // Exact prerequisite inherited by this allocation epoch, or NULL if empty.
  // This does not track later user accesses and does not extend the epoch.
  const iree_async_frontier_t* reuse_frontier;
} iree_hal_buffer_memory_view_t;

// Returns the prepared storage view. Plain subspans created before transient
// allocation commitment resolve their retained root on this cold query;
// prepared views carry their facts directly. Callers synchronize with
// commitment.
IREE_API_EXPORT iree_hal_buffer_memory_view_t
iree_hal_buffer_memory_view(const iree_hal_buffer_t* buffer);

// Loads a trusted contract-compatible slot and translates it to the prepared
// memory view's byte zero. Allocation commitment and retirement are
// caller-ordered. No mapping, registration, retain, parent traversal or
// topology query occurs.
IREE_API_EXPORT iree_hal_buffer_native_binding_t
iree_hal_buffer_memory_native_binding(
    const iree_hal_buffer_memory_view_t* memory,
    iree_hal_buffer_native_binding_slot_t slot);

// Loads a trusted contract-compatible slot and translates it to the buffer's
// byte zero. Prepared buffer views carry their native facts directly.
IREE_API_EXPORT iree_hal_buffer_native_binding_t
iree_hal_buffer_native_binding(const iree_hal_buffer_t* buffer,
                               iree_hal_buffer_native_binding_slot_t slot);

// Publishes a complete source-qualified native table into stable wrapper
// storage of at least layout->byte_length bytes. All entries are translated to
// source byte zero; absent optional addresses stay absent. The layout and
// source are trusted producer state. The caller orders publication before
// native reads and retains source backing throughout the copied table's use.
IREE_API_EXPORT void iree_hal_buffer_memory_copy_bindings(
    const iree_hal_buffer_memory_view_t* source,
    const iree_hal_buffer_binding_layout_t* layout,
    iree_hal_buffer_native_binding_t* target);

// Resolves a host execution span from an already-prepared native binding.
// Used by CPU execution backends at the buffer-reference boundary. Fails if
// the range is invalid or host execution access has not been prepared. This
// does not establish a public mapping or perform cache maintenance. The caller
// orders every access after allocation commitment and before retirement.
IREE_API_EXPORT iree_status_t iree_hal_buffer_native_host_span(
    const iree_hal_buffer_t* buffer, iree_device_size_t offset,
    iree_device_size_t length, iree_byte_span_t* out_span);

// Executes native maintenance through a prepared CPU execution binding.
// These operations require READ or WRITE access respectively, independently of
// public mapping permissions. The caller orders the operation after allocation
// commitment and producer completion, and before backing retirement. Native
// maintenance may block and must run on a host executor, not a proactor
// callback. An explicit operation always reaches the native implementation,
// including on CPU-coherent storage whose external protocol may still require
// maintenance.
IREE_API_EXPORT iree_status_t iree_hal_buffer_invalidate_host_range(
    iree_hal_buffer_t* buffer, iree_device_size_t offset,
    iree_device_size_t length);

// Publishes writes through the prepared CPU execution binding. Follows the
// execution and ownership contract of iree_hal_buffer_invalidate_host_range.
IREE_API_EXPORT iree_status_t iree_hal_buffer_flush_host_range(
    iree_hal_buffer_t* buffer, iree_device_size_t offset,
    iree_device_size_t length);

// Returns success iff the buffer was allocated with the given memory type.
IREE_API_EXPORT iree_status_t iree_hal_buffer_validate_memory_type(
    iree_hal_memory_type_t actual_memory_type,
    iree_hal_memory_type_t expected_memory_type);

// Returns success iff the buffer allows the requested nonempty READ/WRITE
// access. NONE and undefined permission bits are invalid requests.
IREE_API_EXPORT iree_status_t iree_hal_buffer_validate_access(
    iree_hal_memory_access_t allowed_memory_access,
    iree_hal_memory_access_t required_memory_access);

// Returns success iff the buffer usage allows the given usage type.
IREE_API_EXPORT iree_status_t
iree_hal_buffer_validate_usage(iree_hal_buffer_usage_t allowed_usage,
                               iree_hal_buffer_usage_t required_usage);

// Returns success iff at least one of the given usage types is allowed.
// Opaque storage bindings require storage capability without claiming both
// READ and WRITE. Commands with known accesses use validate_usage instead.
IREE_API_EXPORT iree_status_t
iree_hal_buffer_validate_usage_any(iree_hal_buffer_usage_t allowed_usage,
                                   iree_hal_buffer_usage_t required_usage);

// Returns success iff the given byte range falls within the valid buffer.
IREE_API_EXPORT iree_status_t iree_hal_buffer_validate_range(
    iree_hal_buffer_t* buffer, iree_device_size_t byte_offset,
    iree_device_size_t byte_length);

// Adjusts the offset and length of a buffer subrange and returns the new
// subrange. Fails if the range is invalid.
IREE_API_EXPORT iree_status_t iree_hal_buffer_calculate_range(
    iree_device_size_t base_offset, iree_device_size_t max_length,
    iree_device_size_t offset, iree_device_size_t length,
    iree_device_size_t* out_adjusted_offset,
    iree_device_size_t* out_adjusted_length);

// Tests whether the given buffers overlap, including support for subspans.
// IREE_HAL_WHOLE_BUFFER may be used for |lhs_length| and/or |rhs_length| to use
// the lengths of those buffers, respectively.
IREE_API_EXPORT iree_hal_buffer_overlap_t iree_hal_buffer_test_overlap(
    iree_hal_buffer_t* lhs_buffer, iree_device_size_t lhs_offset,
    iree_device_size_t lhs_length, iree_hal_buffer_t* rhs_buffer,
    iree_device_size_t rhs_offset, iree_device_size_t rhs_length);

// Returns a reference to a subspan of the |buffer|.
// If |byte_length| is IREE_HAL_WHOLE_BUFFER the remaining bytes in the buffer
// after |byte_offset| (possibly 0) will be selected.
//
// Retains the backing allocation and any owner responsible for releasing the
// parent view's range. Ordinary intermediate views need not remain alive. If
// the subspan is a small portion this may keep the entire parent range
// allocated longer than required. This does not extend an asynchronous
// allocation epoch: all uses of the subspan must still precede explicit queue
// deallocation.
//
// Returns the given |buffer| if the requested span covers the entire range.
// |out_buffer| must be released by the caller.
IREE_API_EXPORT iree_status_t iree_hal_buffer_subspan(
    iree_hal_buffer_t* buffer, iree_device_size_t byte_offset,
    iree_device_size_t byte_length, iree_allocator_t host_allocator,
    iree_hal_buffer_t** out_buffer);

// Retains the given |buffer| for the caller.
IREE_API_EXPORT void iree_hal_buffer_retain(iree_hal_buffer_t* buffer);

// Releases the given |buffer| from the caller.
IREE_API_EXPORT void iree_hal_buffer_release(iree_hal_buffer_t* buffer);

// Returns a pointer to the buffer containing the actual allocation.
// The buffer represents a span of the allocated bytes defined by byte_offset
// and byte_length. If the provided buffer *is* the allocated buffer then the
// returned value will be the provided buffer pointer.
IREE_API_EXPORT iree_hal_buffer_t* iree_hal_buffer_allocated_buffer(
    const iree_hal_buffer_t* buffer);

// Returns the size of the resource memory allocation in bytes.
// This may be rounded up from the originally requested size or the ideal
// size for the resource based on device restrictions.
IREE_API_EXPORT iree_device_size_t
iree_hal_buffer_allocation_size(const iree_hal_buffer_t* buffer);

// Returns the original placement of the allocated buffer.
// The placement applies to the entire underlying allocated buffer and not the
// potential subspan of the |buffer| handle. Many buffer handles may be backed
// by the same allocation. It's possible for placements to change over the
// lifetime of a buffer as it is moved across devices but the origin will always
// accept actions on the buffer such as deallocation.
//
// Note that not all buffers have a placement: e.g. host buffers allocated as
// free-floating objects will have no device assigned.
// iree_hal_buffer_placement_is_undefined can be used to check for this case
// explicitly.
IREE_API_EXPORT iree_hal_buffer_placement_t
iree_hal_buffer_allocation_placement(const iree_hal_buffer_t* buffer);

// Preserves the underlying buffer allocation for the caller.
// Preservation is a way to track lifetime of an asynchronously-allocated buffer
// on multiple device timelines. Incrementing the preserve count indicates that
// there is a new co-owner of the buffer lifetime and that owner must make a
// corresponding iree_hal_buffer_allocation_discard call to release their
// ownership and possibly deallocate the buffer.
//
// Though intended for asynchronously-allocated buffers it is fine to preserve
// synchronously-allocated ones. Any code that _may_ receive asynchronously
// allocated buffers must properly balance their preserves and discards. Code
// that will never receive asynchronously allocated buffers - such as those
// using the inline HAL - can ignore tracking.
//
// This preservation roughly translates to retaining logical ownership of the
// allocation and may differ from the buffer object reference count. As an
// example if the Python GC hasn't run there may still be several references to
// the buffer object even after the application has stopped using the buffer.
// Tracking the preserve count independently allows the application to eagerly
// deallocate the buffer without relying on the lifetime of the object to do so.
//
// A preserved buffer will still be deallocated if there are no longer any
// references to the buffer object. Preserving the buffer only prevents any
// other owner from deallocating it while there are references outstanding.
// See iree_hal_buffer_allocation_discard for more information about releasing
// ownership.
IREE_API_EXPORT void iree_hal_buffer_allocation_preserve(
    iree_hal_buffer_t* buffer);

// Discards a previously preserved buffer allocation for the caller.
// Decrementing the preserve count indicates that the owner is releasing its
// ownership. When the last owner discards their ownership it is safe to
// deallocate the buffer allocation even if there are still references remaining
// to the buffer object.
//
// Any code that _may_ receive asynchronously allocated buffers must properly
// balance their preserves and discards. Code that will never receive
// asynchronously allocated buffers - such as those using the inline HAL - can
// ignore tracking as there's no asynchronous deallocation and allocation
// lifetime is tied to buffer object lifetime. Note that unbalanced discards
// will result in either correctness issues (buffer is deallocated too early) or
// extended lifetime (buffer cannot be deallocated until all buffer object
// references have been released).
//
// Returns true if the caller was the last owner of the allocation and it can
// now be deallocated.
//
// Example (note that expensive queue operations are guarded):
//   if (iree_hal_buffer_allocation_discard(buffer)) {
//     placement = iree_hal_buffer_allocation_placement(buffer);
//     if (iree_all_bits_set(placement.flags,
//                           IREE_HAL_BUFFER_PLACEMENT_FLAG_ASYNCHRONOUS)) {
//       <timeline logic>
//       iree_hal_buffer_t* allocation =
//           iree_hal_buffer_allocated_buffer(buffer);
//       iree_hal_queue_dealloca(queue, wait_semaphore_list,
//                               signal_semaphore_list, 1, &allocation);
//     }
//   }
IREE_API_EXPORT IREE_MUST_USE_RESULT bool iree_hal_buffer_allocation_discard(
    iree_hal_buffer_t* buffer);

// Returns true if the caller is the last owner preserving an allocation.
// This can be used to reuse a buffer that has no other owners.
//
// Note that an allocated buffer may have multiple suballocations referencing it
// and this query is only for the entire allocation. When reusing a buffer one
// should ensure the allocation size matches (or is within threshold) so that a
// reuse of 16MB doesn't keep an underlying allocation of 16GB wired.
//
// Since device allocators are expected to reuse memory if in doubt prefer to
// dealloca and alloca. This method should only be used in situations where the
// buffer types are known to the application (such as fixed input and output
// buffers).
//
// Example:
//   if (iree_hal_buffer_allocation_is_terminal(buffer)) {
//     new_buffer = buffer;  // safe to reuse
//   } else {
//     iree_hal_queue_alloca(..., &new_buffer);  // need a new buffer
//   }
IREE_API_EXPORT bool iree_hal_buffer_allocation_is_terminal(
    const iree_hal_buffer_t* buffer);

// Returns the offset in bytes of the buffer within its allocated_buffer.
IREE_API_EXPORT iree_device_size_t
iree_hal_buffer_byte_offset(const iree_hal_buffer_t* buffer);

// Returns the size in bytes of the buffer.
IREE_API_EXPORT iree_device_size_t
iree_hal_buffer_byte_length(const iree_hal_buffer_t* buffer);

// Returns the properties of this buffer's backing. These may include
// properties the originating pool cannot guarantee across all its sources.
IREE_API_EXPORT
iree_hal_memory_type_t iree_hal_buffer_memory_type(
    const iree_hal_buffer_t* buffer);

// Returns the allowed memory access modes.
// These may be more strict than the underlying allocation, for example when the
// buffer is exposing read-only memory that may be in mutable pages.
IREE_API_EXPORT
iree_hal_memory_access_t iree_hal_buffer_allowed_access(
    const iree_hal_buffer_t* buffer);

// Returns the allowed buffer usage modes.
IREE_API_EXPORT
iree_hal_buffer_usage_t iree_hal_buffer_allowed_usage(
    const iree_hal_buffer_t* buffer);

// Exports a view-relative |range| of |buffer| as typed external storage. The
// returned |out_logical_range| locates the requested bytes in the exported
// storage's coordinate system. Exporting nested or imported views accumulates
// their offsets instead of discarding the source coordinates.
//
// See iree_hal_external_storage_type_t for ownership and driver/device
// compatibility requirements. The caller is responsible for both the returned
// transport and source allocation lifetimes. A borrowed pointer has no release
// callback and requires the source allocation to remain live.
//
// Export does not synchronize, retain |buffer|, or preserve its pool
// allocation. An asynchronously allocated buffer must be committed before
// export: the caller waits for its alloca signal semaphores and orders
// queue_dealloca after every external use. Retaining a buffer object alone does
// not prevent queue_dealloca from ending the allocation's lifetime.
//
// Fails with IREE_STATUS_UNAVAILABLE if the buffer cannot be represented by the
// requested type, or IREE_STATUS_FAILED_PRECONDITION if its backing has not
// been committed or has already been deallocated. On failure
// |out_storage| and |out_logical_range| are empty. No ownership transfers on
// failure.
IREE_API_EXPORT iree_status_t
iree_hal_buffer_export(iree_hal_buffer_t* buffer, iree_hal_buffer_range_t range,
                       iree_hal_external_storage_class_t requested_class,
                       iree_hal_external_storage_t* out_storage,
                       iree_hal_buffer_range_t* out_logical_range);

// Sets a range of the buffer to binary zero.
//
// Requires that the buffer has the IREE_HAL_BUFFER_USAGE_MAPPING bit set.
// The byte range in |buffer| will be flushed if needed.
//
// It is strongly recommended that buffer operations are performed on transfer
// queues; using this synchronous function may incur additional cache flushes
// and synchronous blocking behavior and is not supported on all buffer types.
// See iree_hal_command_buffer_fill_buffer_linear.
IREE_API_EXPORT iree_status_t iree_hal_buffer_map_zero(
    iree_hal_buffer_t* buffer, iree_device_size_t byte_offset,
    iree_device_size_t byte_length);

// Sets a range of the buffer to the given value.
// Only |pattern_length| values with 1, 2, or 4 bytes are supported.
//
// Requires that the buffer has the IREE_HAL_BUFFER_USAGE_MAPPING bit set.
// The byte range in |buffer| will be flushed if needed.
//
// It is strongly recommended that buffer operations are performed on transfer
// queues; using this synchronous function may incur additional cache flushes
// and synchronous blocking behavior and is not supported on all buffer types.
// See iree_hal_command_buffer_fill_buffer_linear.
IREE_API_EXPORT iree_status_t iree_hal_buffer_map_fill(
    iree_hal_buffer_t* buffer, iree_device_size_t byte_offset,
    iree_device_size_t byte_length, const void* pattern,
    iree_host_size_t pattern_length);

// Reads a block of data from the buffer at the given offset.
//
// Requires that the buffer has the IREE_HAL_BUFFER_USAGE_MAPPING bit set.
// The source byte range will be invalidated before reading if needed.
//
// It is strongly recommended that buffer operations are performed on transfer
// queues; using this synchronous function may incur additional cache flushes
// and synchronous blocking behavior and is not supported on all buffer types.
// See iree_hal_command_buffer_copy_buffer_linear.
IREE_API_EXPORT iree_status_t iree_hal_buffer_map_read(
    iree_hal_buffer_t* source_buffer, iree_device_size_t source_offset,
    void* target_buffer, iree_device_size_t data_length);

// Writes a block of byte data into the buffer at the given offset.
//
// Requires that the buffer has the IREE_HAL_BUFFER_USAGE_MAPPING bit set.
// The byte range in |target_buffer| will be flushed if needed.
//
// It is strongly recommended that buffer operations are performed on transfer
// queues; using this synchronous function may incur additional cache flushes
// and synchronous blocking behavior and is not supported on all buffer types.
// See iree_hal_command_buffer_update_buffer_linear and
// iree_hal_command_buffer_copy_buffer_linear.
IREE_API_EXPORT iree_status_t iree_hal_buffer_map_write(
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    const void* source_buffer, iree_device_size_t data_length);

// Copies data from the provided |source_buffer| into the |target_buffer|.
//
// Requires that both buffers have the IREE_HAL_BUFFER_USAGE_MAPPING bit set.
// The source byte range will be invalidated before copying and the target byte
// range flushed afterward if needed. The buffers need not come from the same
// device.
//
// It is strongly recommended that buffer operations are performed on transfer
// queues; using this synchronous function may incur additional cache flushes
// and synchronous blocking behavior and is not supported on all buffer types.
// See iree_hal_command_buffer_copy_buffer_linear.
IREE_API_EXPORT iree_status_t iree_hal_buffer_map_copy(
    iree_hal_buffer_t* source_buffer, iree_device_size_t source_offset,
    iree_hal_buffer_t* target_buffer, iree_device_size_t target_offset,
    iree_device_size_t data_length);

// Maps the buffer to be accessed as a host pointer into |out_buffer_mapping|.
// The byte offset and byte length may be adjusted for device alignment.
// The output data pointer will be properly aligned to the start of the data.
// Fails if the memory could not be mapped (invalid access type, invalid
// range, or unsupported memory type).
//
// |mapping_mode| must be SCOPED or PERSISTENT, with the corresponding
// IREE_HAL_BUFFER_USAGE_MAPPING_* capability enabled on the buffer. Access
// permissions and operation flags are independent: READ | WRITE preserves
// contents unless |flags| explicitly includes DISCARD.
// If the buffer is not IREE_HAL_MEMORY_TYPE_HOST_COHERENT then the caller must
// invalidate the byte range they want to access to update the visibility of the
// mapped memory.
IREE_API_EXPORT iree_status_t iree_hal_buffer_map_range(
    iree_hal_buffer_t* buffer, iree_hal_mapping_mode_t mapping_mode,
    iree_hal_memory_access_t memory_access, iree_hal_buffer_map_flags_t flags,
    iree_device_size_t byte_offset, iree_device_size_t byte_length,
    iree_hal_buffer_mapping_t* out_buffer_mapping);

// Prepares for mapping the buffer to be accessed as a host pointer into
// |out_buffer_mapping|. The byte offset and byte length may be adjusted for
// device alignment. The output data pointer will be properly aligned to the
// start of the data. Fails if the memory could not be mapped (invalid access
// type, invalid range, or unsupported memory type).
//
// |mapping_mode| must be SCOPED or PERSISTENT, with the corresponding
// IREE_HAL_BUFFER_USAGE_MAPPING_* capability enabled on the buffer.
// If the buffer is not IREE_HAL_MEMORY_TYPE_HOST_COHERENT then the caller must
// invalidate the byte range they want to access to update the visibility of the
// mapped memory.
//
// This is the first part of a paired operation with
// iree_hal_buffer_commit_map_range. This allows callers to prepare for mapping
// (performing all of the validation) without actually resolving the host
// pointer yet. Once prepared the mapping must be unmapped with
// iree_hal_buffer_unmap_range even if it is never committed.
//
// Callers are allowed to prepare mappings prior to the |buffer| having
// allocated storage. Committing the mapping requires that storage has been
// bound for the duration the mapping will be live.
//
// Example usage:
//  iree_hal_buffer_prepare_map_range(..., &mapping);
//  if (maybe) iree_hal_buffer_commit_map_range(&mapping);
//  iree_hal_buffer_unmap_range(&mapping);
IREE_API_EXPORT iree_status_t iree_hal_buffer_prepare_map_range(
    iree_hal_buffer_t* buffer, iree_hal_mapping_mode_t mapping_mode,
    iree_hal_memory_access_t memory_access, iree_hal_buffer_map_flags_t flags,
    iree_device_size_t byte_offset, iree_device_size_t byte_length,
    iree_hal_buffer_mapping_t* out_buffer_mapping);

// Commits a mapping operation from iree_hal_buffer_prepare_map_range.
// May fail for internal reasons but not any of those previously validated
// during preparation. Uses the access, mode, flags and range captured by
// prepare; the caller must not modify that prepared state before commit.
IREE_API_EXPORT iree_status_t
iree_hal_buffer_commit_map_range(iree_hal_buffer_mapping_t* buffer_mapping);

// Unmaps the buffer as was previously mapped to |buffer_mapping|.
//
// If the buffer is not IREE_HAL_MEMORY_TYPE_HOST_COHERENT then the caller must
// flush the byte range they want to make available to other threads/devices.
//
// May fail, though unlikely to do so for read-only mapping and the result can
// be safely ignored using iree_status_ignore. If writing then users must check
// the status to ensure their writes succeeded.
IREE_API_EXPORT iree_status_t
iree_hal_buffer_unmap_range(iree_hal_buffer_mapping_t* buffer_mapping);

// Invalidates ranges of non-coherent memory from the host caches.
// This guarantees that device writes to the memory ranges provided are
// visible on the host. Use before reading from non-coherent memory.
//
// Only required for memory types without IREE_HAL_MEMORY_TYPE_HOST_COHERENT.
IREE_API_EXPORT iree_status_t iree_hal_buffer_mapping_invalidate_range(
    iree_hal_buffer_mapping_t* buffer_mapping, iree_device_size_t byte_offset,
    iree_device_size_t byte_length);

// Flushes ranges of non-coherent memory from the host caches.
// This guarantees that host writes to the memory ranges provided are available
// for device access. Use after writing to non-coherent memory.
//
// Only required for memory types without IREE_HAL_MEMORY_TYPE_HOST_COHERENT.
IREE_API_EXPORT iree_status_t iree_hal_buffer_mapping_flush_range(
    iree_hal_buffer_mapping_t* buffer_mapping, iree_device_size_t byte_offset,
    iree_device_size_t byte_length);

// Calculates and returns a byte subspan range within a buffer mapping.
// The byte range provided is local to the mapping. May return a 0-length span.
// IREE_HAL_WHOLE_BUFFER can be used for |byte_length|.
//
// Note that the access requirements of the mapping still hold: if the memory is
// not host coherent and writeable then the caller must use the
// iree_hal_buffer_mapping_invalidate_range and
// iree_hal_buffer_mapping_flush_range methods to ensure memory is in the
// expected state.
IREE_API_EXPORT iree_status_t iree_hal_buffer_mapping_subspan(
    iree_hal_buffer_mapping_t* buffer_mapping,
    iree_hal_memory_access_t memory_access, iree_device_size_t byte_offset,
    iree_device_size_t byte_length, iree_byte_span_t* out_span);

//===----------------------------------------------------------------------===//
// iree_hal_subspan_buffer_t
//===----------------------------------------------------------------------===//

// Creates a buffer referencing a range of |source_buffer|. |byte_offset| is
// allocation-relative, not relative to the source view. The range must be
// contained within the source view. Retains its backing allocation and release
// owner independently so nested views preserve ownership without adding address
// indirection. Use iree_hal_buffer_subspan for checked, view-relative slicing.
IREE_API_EXPORT iree_status_t iree_hal_subspan_buffer_create(
    iree_hal_buffer_t* source_buffer, iree_device_size_t byte_offset,
    iree_device_size_t byte_length, iree_allocator_t host_allocator,
    iree_hal_buffer_t** out_buffer);

// Creates a subspan with the same range semantics as
// iree_hal_subspan_buffer_create and an additional release obligation.
// |release_callback| is invoked after releasing the retained backing allocation
// and before releasing any inherited lifetime owner. The callback transfers to
// the new view only on success and runs once after its final dependent view is
// released, with the original view and range (not one of its children).
//
// This is used by allocators that need pool bookkeeping to observe the final
// lifetime of a materialized view. The callback is intentionally sequenced
// after the base release so it may release a pool slab without invalidating the
// subspan while its final reference is being destroyed.
IREE_API_EXPORT iree_status_t iree_hal_subspan_buffer_create_with_callback(
    iree_hal_buffer_t* source_buffer, iree_device_size_t byte_offset,
    iree_device_size_t byte_length,
    iree_hal_buffer_release_callback_t release_callback,
    iree_allocator_t host_allocator, iree_hal_buffer_t** out_buffer);

//===----------------------------------------------------------------------===//
// iree_hal_heap_buffer_t
//===----------------------------------------------------------------------===//

// Wraps an existing host allocation in a buffer.
// When the buffer is destroyed the provided |release_callback| will be called.
//
// |data| may have byte alignment. Operations requiring stronger alignment must
// validate the actual address they access. This wrapper neither copies the
// contents nor changes the alignment of the supplied storage.
//
// |out_buffer| must be released by the caller. |data| must be kept live for the
// lifetime of the wrapping buffer.
iree_status_t iree_hal_heap_buffer_wrap(
    iree_hal_buffer_placement_t placement, iree_hal_memory_type_t memory_type,
    iree_hal_memory_access_t allowed_access,
    iree_hal_buffer_usage_t allowed_usage, iree_device_size_t allocation_size,
    iree_byte_span_t data, iree_hal_buffer_release_callback_t release_callback,
    iree_allocator_t host_allocator, iree_hal_buffer_t** out_buffer);

//===----------------------------------------------------------------------===//
// iree_hal_buffer_t implementation details
//===----------------------------------------------------------------------===//

typedef struct iree_hal_virtual_buffer_view_t iree_hal_virtual_buffer_view_t;
typedef struct iree_hal_memory_mapping_update_t
    iree_hal_memory_mapping_update_t;

typedef struct iree_hal_buffer_vtable_t {
  void(IREE_API_PTR* destroy)(iree_hal_buffer_t* buffer);

  // Exports an allocation-relative range already resolved from the caller's
  // logical view. Subspans forward it unchanged; wrappers around a different
  // backing view translate it into that backing's allocation coordinates.
  // On failure |out_external_buffer| must remain empty and unowned.
  iree_status_t(IREE_API_PTR* export_range)(
      iree_hal_buffer_t* buffer, iree_device_size_t local_byte_offset,
      iree_device_size_t local_byte_length,
      iree_hal_external_storage_class_t requested_class,
      iree_hal_external_storage_t* out_storage,
      iree_hal_buffer_range_t* out_logical_range);

  iree_status_t(IREE_API_PTR* map_range)(iree_hal_buffer_t* buffer,
                                         iree_hal_mapping_mode_t mapping_mode,
                                         iree_hal_memory_access_t memory_access,
                                         iree_hal_buffer_map_flags_t flags,
                                         iree_device_size_t local_byte_offset,
                                         iree_device_size_t local_byte_length,
                                         iree_hal_buffer_mapping_t* mapping);

  iree_status_t(IREE_API_PTR* unmap_range)(iree_hal_buffer_t* buffer,
                                           iree_device_size_t local_byte_offset,
                                           iree_device_size_t local_byte_length,
                                           iree_hal_buffer_mapping_t* mapping);

  iree_status_t(IREE_API_PTR* invalidate_range)(
      iree_hal_buffer_t* buffer, iree_device_size_t local_byte_offset,
      iree_device_size_t local_byte_length);

  iree_status_t(IREE_API_PTR* flush_range)(
      iree_hal_buffer_t* buffer, iree_device_size_t local_byte_offset,
      iree_device_size_t local_byte_length);
  // Resolves storage facts for a committed transient allocation. NULL for
  // buffers whose prepared memory view is immutable after publication. This
  // cold query is used when constructing a child allocator, never at
  // submission.
  iree_hal_buffer_memory_view_t(IREE_API_PTR* query_memory)(
      const iree_hal_buffer_t* buffer);
  // Borrowed committed mapping target and its view offset. NULL for dense
  // storage; transient and instrumentation buffers forward the current view.
  iree_hal_virtual_buffer_view_t(IREE_API_PTR* query_virtual)(
      const iree_hal_buffer_t* buffer);
  // Completes a trusted resolved native mapping vector on the cold execution
  // owner. NULL when publication requires a native queue implementation.
  iree_status_t(IREE_API_PTR* update_mappings)(
      iree_hal_buffer_t* buffer, uint32_t projection,
      iree_host_size_t update_count,
      const iree_hal_memory_mapping_update_t* updates);
  // Checked full native-group removal preserving the buffer's addresses and
  // prior failure. Called after all affected work retires, including on error.
  // Instrumentation observes the operation before forwarding to native storage.
  iree_status_t(IREE_API_PTR* detach_mappings)(iree_hal_buffer_t* buffer,
                                               uint32_t scope_id);
  // Static queue allocation lifecycle, or NULL for ordinary buffer storage.
  const iree_hal_buffer_allocation_vtable_t* allocation;
} iree_hal_buffer_vtable_t;
IREE_HAL_ASSERT_VTABLE_LAYOUT(iree_hal_buffer_vtable_t);

// NOTE: this shared data structure may be a mistake. If vtables were free we
// would not provide this and rely on each buffer implementation to implement
// all of the accessor methods. Indirection through vtables costs, though, so
// we hoist the common information that every buffer implementation needs here.
// Since this adds a fixed cost to every buffer on every implementation we
// should keep the structure as small as reasonable.
//
// NOTE: the internals of this structure are an implementation detail and may
// change at any time. If there's no API accessor for a field then assume it
// should not be used except by HAL buffer implementations.
struct iree_hal_buffer_t {
  iree_hal_resource_t resource;  // must be at 0
  // Underlying buffer allocation. If this points back at this buffer structure
  // then the buffer is an allocated buffer itself and otherwise the underlying
  // allocation is referenced and retained.
  iree_hal_buffer_t* allocated_buffer;
  // Total size of the buffer allocation in its underlying storage.
  // This is captured on each buffer including non-allocated buffers so that
  // internal pooling/suballocation costs can be represented.
  iree_device_size_t allocation_size;
  // Offset into the underlying allocated buffer this buffer range starts at.
  iree_device_size_t byte_offset;
  // Length of the buffer range in the underlying allocated buffer. This is the
  // logical length exposed to users.
  iree_device_size_t byte_length;

  // Prepared native storage facts, independent of the native handle offset.
  iree_hal_buffer_memory_view_t memory;

  // Placement of the buffer on a device/queue set. Captured only for allocated
  // buffers.
  iree_hal_buffer_placement_t placement;

  // A counter indicating the number of active preservation requests.
  // This roughly translates to the number of logical "owners" of the allocation
  // and may differ from the buffer object reference count. Note that this
  // should only be used to schedule deallocations: the buffer will remain live
  // and all fields valid until its reference count drops to 0 and its host-side
  // data structures are freed.
  // See iree_hal_buffer_allocation_preserve for more information.
  iree_atomic_uint32_t preserve_count;

  // TODO(benvanik): bit pack these; could be ~4 bytes vs 12.
  iree_hal_memory_type_t memory_type;
  iree_hal_buffer_usage_t allowed_usage;
  iree_hal_memory_access_t allowed_access;

  // Prepared host execution slot, or NATIVE_BINDING_INDEX_NONE. Public mapping
  // permission remains independent.
  uint16_t host_binding_index;

  // Implementation-defined flags used for additional bookkeeping or routing
  // by the buffer implementation.
  uint32_t flags;
};

IREE_API_EXPORT void iree_hal_buffer_initialize(
    iree_hal_buffer_placement_t placement, iree_hal_buffer_t* allocated_buffer,
    iree_device_size_t allocation_size, iree_device_size_t byte_offset,
    iree_device_size_t byte_length, iree_hal_memory_type_t memory_type,
    iree_hal_memory_access_t allowed_access,
    iree_hal_buffer_usage_t allowed_usage,
    const iree_hal_buffer_vtable_t* vtable, iree_hal_buffer_t* buffer);

// Destroys |buffer| and frees its memory.
IREE_API_EXPORT void iree_hal_buffer_destroy(iree_hal_buffer_t* buffer);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_BUFFER_H_
