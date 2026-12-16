// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_QUEUE_TRANSFER_H_
#define IREE_HAL_DRIVER_AMD_GPU_QUEUE_TRANSFER_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/driver/amd/gpu/queue/buffer.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// After capture, updates read packed bytes and fills have no source. All
// other operations must be dense at both endpoints to flatten the region.
static inline bool iree_hal_amd_gpu_transfer_is_rectangular(
    iree_hal_transfer_operation_type_t type,
    const iree_hal_transfer_region_t* region) {
  return !iree_hal_transfer_range_is_linear(
             region->row_length, region->row_count, region->slice_count,
             &region->target_strides) ||
         ((type != IREE_HAL_TRANSFER_OPERATION_TYPE_FILL &&
           type != IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE) &&
          !iree_hal_transfer_range_is_linear(
              region->row_length, region->row_count, region->slice_count,
              &region->source_strides));
}

enum {
  // A blit avoids the CP DMA drain for small transfers.
  IREE_HAL_AMD_GPU_TRANSFER_MAX_SMALL_LENGTH = 1024 * 1024,
};

// CP DMA can move a bulk linear copy across the host link while kernels
// occupy the compute units. Require distinct locality at both endpoints.
// Mappable VRAM is still device-local and unified memory is local to both.
// Neither site accessibility nor a committed address implies locality.
static inline bool iree_hal_amd_gpu_transfer_is_bulk_host_copy(
    const iree_hal_buffer_t* source, const iree_hal_buffer_t* target,
    uint64_t length) {
  if (length <= IREE_HAL_AMD_GPU_TRANSFER_MAX_SMALL_LENGTH || !source ||
      !target) {
    return false;
  }
  const iree_hal_memory_type_t source_type =
      iree_hal_buffer_memory_type(source);
  const iree_hal_memory_type_t target_type =
      iree_hal_buffer_memory_type(target);
  const bool source_host =
      iree_all_bits_set(source_type, IREE_HAL_MEMORY_TYPE_HOST_LOCAL);
  const bool source_device =
      iree_all_bits_set(source_type, IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL);
  const bool target_host =
      iree_all_bits_set(target_type, IREE_HAL_MEMORY_TYPE_HOST_LOCAL);
  const bool target_device =
      iree_all_bits_set(target_type, IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL);
  return (source_host && !source_device && target_device && !target_host) ||
         (target_host && !target_device && source_device && !source_host);
}

// Prepared shader address slot for a transfer on the admitted family.
// Native addresses may still be awaiting queue-ordered commitment.
static inline uint16_t iree_hal_amd_gpu_transfer_program_slot(
    const iree_hal_queue_family_t* family, const iree_hal_buffer_t* buffer,
    iree_hal_buffer_usage_t usage) {
  const iree_hal_memory_contract_t* contract = buffer->memory.contract;
  const uint32_t scope = family->memory.queue_scope_id + 1;
  if (!contract || scope >= contract->scope_count) {
    return IREE_HAL_BUFFER_NATIVE_BINDING_INDEX_NONE;
  }
  const iree_hal_memory_scope_access_t* access = &contract->scopes[scope];
  return iree_all_bits_set(access->usage, usage)
             ? access->bindings[IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS]
             : IREE_HAL_BUFFER_NATIVE_BINDING_INDEX_NONE;
}

// Capture exactly the admitted pattern bytes, even from unaligned storage.
// All packet and shader formats consume a repeating little-endian word.
static inline uint32_t iree_hal_amd_gpu_transfer_fill_pattern(
    const void* pattern, iree_host_size_t pattern_length) {
  if (pattern_length == 1) {
    return iree_unaligned_load_le_u8(pattern) * 0x01010101u;
  }
  if (pattern_length == 2) {
    return iree_unaligned_load_le_u16(pattern) * 0x00010001u;
  }
  return iree_unaligned_load_le_u32(pattern);
}

// Rewrite the repeating fill word to start at byte |column| of its row.
static inline uint32_t iree_hal_amd_gpu_transfer_pattern_at(uint32_t pattern,
                                                            uint64_t column) {
  const uint32_t shift = (uint32_t)(column & 3) * 8;
  return shift ? (pattern >> shift) | (pattern << (32 - shift)) : pattern;
}

// Captured address source. Native slots are qualified once at capture, while
// addresses are read only after dependencies permit queue-ordered commitment.
typedef union iree_hal_amd_gpu_transfer_address_t {
  // Retained buffer and its already-qualified queue access.
  iree_hal_amd_gpu_buffer_reference_t device;
  // Captured update bytes or borrowed upload/download storage.
  void* host;
} iree_hal_amd_gpu_transfer_address_t;

// One nonempty admitted transfer. A 64-bit host needs one cache line per entry.
typedef struct iree_hal_amd_gpu_transfer_operation_t {
  // Active public operation family; zero-length operations are omitted.
  uint32_t type : 8;
  // Geometry is stored in the same capture instead of a linear byte length.
  uint32_t rectangular : 1;
  // Prefer the resident blit with this operation's captured queue slots.
  uint32_t prefer_program : 1;
  // Fill pattern expanded to four repeating bytes, zero for other operations.
  uint32_t pattern;
  // Device source for copy/download, host source for update/upload.
  iree_hal_amd_gpu_transfer_address_t source;
  // Device target except for a borrowed host download target.
  iree_hal_amd_gpu_transfer_address_t target;
  union {
    // Complete useful extent for a linear operation.
    iree_device_size_t length;
    // Immutable geometry owned by the enclosing capture for a rectangle.
    const iree_hal_transfer_region_t* region;
  };
} iree_hal_amd_gpu_transfer_operation_t;

// True when the operation transports a host payload through staging.
static inline bool iree_hal_amd_gpu_transfer_operation_has_payload(
    const iree_hal_amd_gpu_transfer_operation_t* operation) {
  return operation->type != IREE_HAL_TRANSFER_OPERATION_TYPE_FILL &&
         operation->type != IREE_HAL_TRANSFER_OPERATION_TYPE_COPY;
}

// Useful byte count established by public admission and retained at capture.
static inline uint64_t iree_hal_amd_gpu_transfer_operation_length(
    const iree_hal_amd_gpu_transfer_operation_t* operation) {
  return operation->rectangular
             ? operation->region->row_length * operation->region->row_count *
                   operation->region->slice_count
             : operation->length;
}

// Copies useful bytes between an operation's host endpoint and packed staging.
// DOWNLOAD scatters into the host destination; UPDATE/UPLOAD gather from the
// host source. Offsets address useful bytes, and padding is never accessed.
// All ranges and lifetimes have already been admitted; this does not allocate.
void iree_hal_amd_gpu_transfer_copy_host(
    const iree_hal_amd_gpu_transfer_operation_t* operation, uint64_t offset,
    iree_host_size_t length, void* staging);

// Protocol-specific bounds for the reusable host transport storage.
typedef struct iree_hal_amd_gpu_transfer_staging_limits_t {
  // Maximum staged host-source bytes for an upload or captured update.
  uint32_t upload_capacity;
  // Maximum device-written bytes before a host download retirement copy.
  uint32_t download_capacity;
} iree_hal_amd_gpu_transfer_staging_limits_t;

// Checked inline storage requirements, established before capture allocation.
typedef struct iree_hal_amd_gpu_transfer_layout_t {
  // Number of nonempty operation descriptors.
  iree_host_size_t count;
  // Number of captured rectangular geometries; linear entries need none.
  iree_host_size_t region_count;
  // Descriptor, geometry, and captured update-byte extent, in bytes.
  iree_host_size_t byte_length;
} iree_hal_amd_gpu_transfer_layout_t;

// Exclusive publication cursor; retirement never reads or modifies it.
typedef struct iree_hal_amd_gpu_transfer_cursor_t {
  // Next operation, or the operation count when publication is complete.
  iree_host_size_t index;
  // Already published bytes of that operation.
  iree_device_size_t offset;
} iree_hal_amd_gpu_transfer_cursor_t;

// Captured transaction embedded in its submission owner.
typedef struct iree_hal_amd_gpu_transfer_t {
  // Initialized descriptors whose retained buffers belong to this capture.
  iree_host_size_t count;
  // Inline immutable descriptors followed by geometry and captured updates.
  iree_hal_amd_gpu_transfer_operation_t* operations;
  // Unpublished suffix, advanced only after a successful native publication.
  iree_hal_amd_gpu_transfer_cursor_t cursor;
  // Largest staged operation, capped at one bounded bulk window. Captured once
  // so publication can request service-owned growth without walking the batch.
  uint32_t staging_capacity;
  // Uploads read host bytes and therefore require completed host dependencies.
  bool host_wait_required;
  // Downloads finish on the host and cannot signal a native completion early.
  bool host_completion_required;
} iree_hal_amd_gpu_transfer_t;

// A consecutive download run owned by one native retirement record. The queue
// keeps staging and the immutable capture alive until every host copy finishes.
typedef struct iree_hal_amd_gpu_download_t {
  // Coherent, mapped staging bytes written by the native transfer.
  const void* source;
  // First captured DOWNLOAD; subsequent destinations follow in capture order.
  const iree_hal_amd_gpu_transfer_operation_t* operation;
  // First operation's already-consumed prefix, independent of staging capacity.
  iree_device_size_t offset;
  // Total staged bytes, or zero when this publication has no host copy.
  iree_host_size_t length;
} iree_hal_amd_gpu_download_t;

// Copies a completed staging run into its borrowed host destinations. All
// native writes and visibility operations have completed. The owning capture
// and staging prefix remain live until this returns, including a partial final
// operation. This trusted transform does not allocate or signal completion.
void iree_hal_amd_gpu_download_complete(
    const iree_hal_amd_gpu_download_t* download);

// Measures a transaction validated by the public queue API. Failure means its
// captured representation exceeds the host addressable extent.
iree_status_t iree_hal_amd_gpu_transfer_measure(
    iree_host_size_t count, const iree_hal_transfer_operation_t* operations,
    iree_hal_amd_gpu_transfer_layout_t* out_layout);

// Captures into caller-owned storage of the measured extent. Public validation
// already established ranges, usage, access, patterns, and borrowed lifetimes.
// The memory site selects the native access path; staging_limits
// bound the executor's reusable staging window. Native binding interfaces are
// qualified here without requiring committed addresses. Initializes
// out_transfer on every result; deinitialize releases its initialized prefix on
// failure as well as its complete capture on success.
iree_status_t iree_hal_amd_gpu_transfer_initialize(
    const iree_hal_queue_family_t* family, iree_hal_memory_site_kind_t site,
    iree_hal_amd_gpu_transfer_staging_limits_t staging_limits,
    iree_host_size_t count, const iree_hal_transfer_operation_t* operations,
    iree_hal_amd_gpu_transfer_layout_t layout, void* storage,
    iree_hal_amd_gpu_transfer_t* out_transfer);

// Captures already-qualified operations into caller-owned descriptor storage.
// Retains HAL buffers; borrowed native backing remains owned by the
// enclosing operation through its retirement callback. UPDATE bytes are already
// captured by the caller. No validation, payload copy, or allocation is needed.
void iree_hal_amd_gpu_transfer_initialize_operations(
    iree_hal_amd_gpu_transfer_staging_limits_t staging_limits,
    iree_host_size_t count,
    const iree_hal_amd_gpu_transfer_operation_t* operations,
    iree_hal_amd_gpu_transfer_operation_t* storage,
    iree_hal_amd_gpu_transfer_t* out_transfer);

// Releases retained buffers after the owning submission's last native use.
void iree_hal_amd_gpu_transfer_deinitialize(
    iree_hal_amd_gpu_transfer_t* transfer);

// Fills type, encoded operation count, and payload bytes from the immutable
// captured batch. Empty operations omitted during capture contribute nothing.
void iree_hal_amd_gpu_transfer_profile(
    const iree_hal_amd_gpu_transfer_t* transfer,
    iree_hal_profile_queue_event_t* event);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVER_AMD_GPU_QUEUE_TRANSFER_H_
