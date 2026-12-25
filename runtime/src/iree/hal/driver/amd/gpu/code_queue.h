// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_CODE_QUEUE_H_
#define IREE_HAL_DRIVER_AMD_GPU_CODE_QUEUE_H_

#include "iree/hal/driver/amd/gpu/context.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef struct iree_hal_amd_gpu_code_queue_t iree_hal_amd_gpu_code_queue_t;

// Owns a private queue in the selected compute family and bounded command
// storage. Confirmed native writes bootstrap code without a resident shader
// or a transfer-engine queue. Loading callers share the storage independently
// of application queues. No worker is created.
// Partial construction remains in out_queue so the parent can join native
// ownership with free even when preparation fails.
iree_status_t iree_hal_amd_gpu_code_queue_allocate(
    iree_hal_amd_gpu_context_t* context, uint32_t native_family_ordinal,
    amdf_queue_publication_modes_t publication_mode,
    const iree_hal_amd_fabric_memory_options_t* control,
    iree_allocator_t host_allocator, iree_hal_amd_gpu_code_queue_t** out_queue);

// Publishes initialized code and invalidates instruction caches. Nonempty
// contents are copied through bounded native WRITE_DATA commands; their length
// is a multiple of four and fits memory. Empty contents publish code already
// written through its host mapping. Waits on this loading caller for checked
// native completion, independently of all application queues.
//
// Host input bytes are borrowed only until return, including on failure. If a
// native command was accepted without proven retirement, this owner takes
// memory's existing handles before the failed executable can roll back. Those
// handles remain owned until native stop; subsequent publication is rejected.
// One deadline covers acquiring command storage and publishing all chunks.
// Expiry with no command outstanding leaves memory with the caller and the
// queue available for other loads. An immediate timeout permits submission
// only if storage is available, followed by an immediate retirement check.
iree_status_t iree_hal_amd_gpu_code_queue_publish(
    iree_hal_amd_gpu_code_queue_t* queue, iree_timeout_t timeout,
    iree_hal_amd_fabric_memory_t* memory, iree_const_byte_span_t contents);

// Publishes |byte_length| bytes at |byte_offset| of a backing that other images
// share. The contract is the one above, except for a native command without
// proven retirement: the backing keeps its owner, who must neither reuse the
// range nor release the backing before this queue is freed.
iree_status_t iree_hal_amd_gpu_code_queue_publish_shared(
    iree_hal_amd_gpu_code_queue_t* queue, iree_timeout_t timeout,
    const iree_hal_amd_fabric_memory_t* memory, uint64_t byte_offset,
    uint64_t byte_length, iree_const_byte_span_t contents);

// Closes admission with a non-OK |failure| and wakes all loading callers.
// The first terminal cause is sticky. NULL is safe during partial construction.
amdf_status_t iree_hal_amd_gpu_code_queue_close(
    iree_hal_amd_gpu_code_queue_t* queue, amdf_status_t failure);

// Proves the loading caller has relinquished its CPU publication borrow.
// Native access may remain unproven. NULL is idle.
bool iree_hal_amd_gpu_code_queue_is_host_idle(
    iree_hal_amd_gpu_code_queue_t* queue);

// The terminal owner stops native access after closing admission. Returns
// false while admission is open or a loader still borrows the command buffer.
// On true, |out_status| is the sticky native stop result. Backing remains
// owned until free.
bool iree_hal_amd_gpu_code_queue_try_inactivate(
    iree_hal_amd_gpu_code_queue_t* queue, amdf_status_t* out_status);

// Called after all loaders return. Success joins native notification tails
// and frees the owner; failure preserves it and its context. NULL is safe.
amdf_status_t iree_hal_amd_gpu_code_queue_free(
    iree_hal_amd_gpu_code_queue_t* queue);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_AMD_GPU_CODE_QUEUE_H_
