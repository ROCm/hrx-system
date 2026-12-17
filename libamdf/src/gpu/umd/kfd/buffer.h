// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_SRC_GPU_UMD_KFD_BUFFER_H_
#define AMDF_SRC_GPU_UMD_KFD_BUFFER_H_

#include <stddef.h>
#include <stdint.h>

#include "libamdf/src/gpu/umd/kfd/device.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef struct amdf_gpu_kfd_buffer_t amdf_gpu_kfd_buffer_t;
struct kfd_ioctl_alloc_memory_of_gpu_args;

// Performs native allocation under the connection's memory admission lock.
// KFD rolls back interrupted construction before publishing its handle, so
// EINTR resumes the same request. USERPTR invalidation (EAGAIN) also restarts
// registration. Each attempt releases native priority before retrying. The
// caller owns the returned allocation and its reserved VA; ordinary and special
// allocations keep their own release contracts. Other errors are terminal.
amdf_status_t amdf_gpu_kfd_buffer_allocate_native(
    amdf_gpu_umd_device_t* device,
    struct kfd_ioctl_alloc_memory_of_gpu_args* arguments);

// Host-view ownership selected for one native KFD allocation.
typedef uint32_t amdf_gpu_kfd_buffer_host_access_t;
enum amdf_gpu_kfd_buffer_host_access_e {
  // The native allocation has no host view.
  AMDF_GPU_KFD_BUFFER_HOST_ACCESS_NONE = 0,
  // Map the native allocation into its owned CPU/GPU VA reservation.
  AMDF_GPU_KFD_BUFFER_HOST_ACCESS_MAPPED = 1,
  // Register and borrow caller-owned host pages.
  AMDF_GPU_KFD_BUFFER_HOST_ACCESS_BORROWED = 2,
};

// Construction parameters for ordinary GTT, VRAM or registered host storage.
// Doorbell and MMIO allocations have separate native ownership contracts.
typedef struct amdf_gpu_kfd_buffer_create_info_t {
  // Number of additional live consumers in this instance's native context.
  uint32_t peer_count;
  // Borrowed devices with the same exact access permissions as the owner.
  // Duplicate native GPU IDs are mapped only once. NULL when peer_count is
  // zero.
  amdf_gpu_umd_device_t* const* peer_devices;
  // Native KFD allocation flags.
  uint32_t native_flags;
  // Page-covered native backing length in bytes.
  size_t byte_length;
  // Power-of-two GPU VA alignment in bytes.
  size_t alignment;
  // Host-view ownership established by construction.
  amdf_gpu_kfd_buffer_host_access_t host_access;
  // Borrowed first caller byte for BORROWED host access; otherwise NULL.
  void* host_pointer;
  // Offset of the first caller byte within its registered host page.
  size_t host_byte_offset;
} amdf_gpu_kfd_buffer_create_info_t;

// Immutable addresses published with one complete KFD buffer.
typedef struct amdf_gpu_kfd_buffer_result_t {
  // GPU virtual address of the first requested byte.
  uint64_t device_address;
  // Host address of the first requested byte, or NULL when unavailable.
  void* host_pointer;
} amdf_gpu_kfd_buffer_result_t;

// Prepares a KFD buffer in an already-live owner's initially NULL native slot.
// Partial allocation, mapping and reservation state remains in `buffer_state`
// on error for explicit destruction; preparation performs no rollback. The
// result is written only on success. Optional out_failed_step identifies the
// original failed operation or NONE on success. This transition is one-shot.
amdf_status_t amdf_gpu_kfd_buffer_prepare(
    amdf_gpu_umd_device_t* device,
    const amdf_gpu_kfd_buffer_create_info_t* create_info,
    amdf_gpu_kfd_buffer_t** buffer_state,
    amdf_gpu_kfd_buffer_result_t* out_result,
    amdf_memory_create_step_t* out_failed_step);

// Prepares addressless residency for a fresh, exclusively imported DMA-BUF.
// The descriptor is borrowed for this call; KFD retains its own reference.
// Each independent owner must receive a different export identity, even when
// the underlying pages are shared. No implicit RWX KFD mapping is installed.
// Partial progress remains in buffer_state for the ordinary destroy path.
amdf_status_t amdf_gpu_kfd_buffer_prepare_import(
    amdf_gpu_umd_device_t* device, int descriptor, size_t byte_length,
    amdf_gpu_kfd_buffer_t** buffer_state);

// Creates one KFD allocation with stable mappings in the complete GPU group.
// Failure rolls back locally and leaves the buffer and addresses unchanged.
// The required step and rollback status are written on every return. A
// terminal rollback failure leaks unreleased native resources and their VA
// reservation. No metadata or cleanup obligation transfers to the caller.
amdf_status_t amdf_gpu_kfd_buffer_create(
    amdf_gpu_umd_device_t* device,
    const amdf_gpu_kfd_buffer_create_info_t* create_info,
    amdf_gpu_kfd_buffer_t** out_buffer,
    amdf_gpu_kfd_buffer_result_t* out_result,
    amdf_memory_create_step_t* out_failed_step,
    amdf_status_t* out_rollback_status);

// Returns the native KFD allocation identity.
uint64_t amdf_gpu_kfd_buffer_handle(const amdf_gpu_kfd_buffer_t* buffer);

// Returns the page-covered native backing length in bytes.
size_t amdf_gpu_kfd_buffer_byte_length(const amdf_gpu_kfd_buffer_t* buffer);

// Remaining payload charge, excluding a reservation with no backing mapping.
// Valid for partial preparation/release; reads only retained ownership state.
size_t amdf_gpu_kfd_buffer_remaining_backing_byte_length(
    const amdf_gpu_kfd_buffer_t* buffer);

// Prepares an owned GEM handle for an existing KFD allocation in the exact
// acquired render VM. Closing the temporary DMA-BUF leaves the KFD residency
// owner intact. The caller supplies an empty live handle slot. Acquired GEM
// ownership remains in that slot even if closing the consumed DMA-BUF fails;
// the caller releases it during terminal memory cleanup.
amdf_status_t amdf_gpu_kfd_buffer_prepare_gem(amdf_gpu_kfd_buffer_t* buffer,
                                              int render_descriptor,
                                              uint32_t* handle);

// Releases the GPU mapping, allocation, CPU VA reservation, and object.
// Failure retains the object and unreleased resources with the caller.
amdf_status_t amdf_gpu_kfd_buffer_destroy(amdf_gpu_kfd_buffer_t* buffer);

// Rolls back an unpublished buffer and consumes its metadata on every result.
// Terminal native failure is reported and leaves unreleased backing and its VA
// reservation intact as a leak, not as a deferred cleanup object.
amdf_status_t amdf_gpu_kfd_buffer_discard(amdf_gpu_kfd_buffer_t* buffer);

// Consumes metadata only. Performs no native release or unmap;
// unreleased backing and its VA reservation remain intact after abandonment.
void amdf_gpu_kfd_buffer_abandon(amdf_gpu_kfd_buffer_t* buffer);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // AMDF_SRC_GPU_UMD_KFD_BUFFER_H_
