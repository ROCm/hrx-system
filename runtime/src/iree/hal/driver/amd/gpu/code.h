// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_CODE_H_
#define IREE_HAL_DRIVER_AMD_GPU_CODE_H_

#include "iree/base/threading/mutex.h"
#include "iree/hal/driver/amd/gpu/code_queue.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct iree_hal_amd_gpu_code_upload_t iree_hal_amd_gpu_code_upload_t;

// A JIT client loads thousands of images with a few KiB of code. Each native
// allocation costs a whole granule of the free memory that the driver reports
// (2 MiB of local memory in KFD's accounting), a VM mapping and a buffer object
// in each submission. Images share native blocks of that extent instead, in
// ranges of whole pages, which keep the alignment of their segments.
#define IREE_HAL_AMD_GPU_CODE_PAGE_LENGTH 4096
#define IREE_HAL_AMD_GPU_CODE_BLOCK_PAGE_COUNT 512
// Longest image that takes a range. A longer one has backing of its own.
#define IREE_HAL_AMD_GPU_CODE_RANGE_LENGTH_MAX (512 * 1024)

// One native backing shared by several images.
typedef struct iree_hal_amd_gpu_code_block_t {
  // Next block of the same owner.
  struct iree_hal_amd_gpu_code_block_t* next;
  // Owned native backing with its optional host view.
  iree_hal_amd_fabric_memory_t memory;
  // Pages held by images, one bit each.
  uint64_t used_pages[IREE_HAL_AMD_GPU_CODE_BLOCK_PAGE_COUNT / 64];
  // Number of bits set in |used_pages|.
  uint32_t used_page_count;
  // Allocator of this structure, used after the native release.
  iree_allocator_t host_allocator;
  // Presecured native release descriptor.
  iree_hal_amd_gpu_memory_release_t release;
} iree_hal_amd_gpu_code_block_t;

// Device-owned blocks. Loads and releases on any thread share them.
typedef struct iree_hal_amd_gpu_code_blocks_t {
  // Allocator of the block metadata.
  iree_allocator_t host_allocator;
  // Protects the list and the page maps.
  iree_slim_mutex_t mutex;
  // Owned blocks, each with the same placement policy.
  iree_hal_amd_gpu_code_block_t* head;
} iree_hal_amd_gpu_code_blocks_t;

// The pages of one image. |block| is NULL when the image has its own backing.
typedef struct iree_hal_amd_gpu_code_range_t {
  // Borrowed block, live while the range is held.
  iree_hal_amd_gpu_code_block_t* block;
  // First page and number of pages.
  uint32_t page_offset;
  uint32_t page_count;
} iree_hal_amd_gpu_code_range_t;

void iree_hal_amd_gpu_code_blocks_initialize(
    iree_allocator_t host_allocator,
    iree_hal_amd_gpu_code_blocks_t* out_blocks);

// Releases every block. All images are retired and the code queue is freed, so
// no native access remains.
void iree_hal_amd_gpu_code_blocks_deinitialize(
    iree_hal_amd_gpu_context_t* context,
    iree_hal_amd_gpu_code_blocks_t* blocks);

// Holds a range for an image of |byte_length| bytes, at most
// IREE_HAL_AMD_GPU_CODE_RANGE_LENGTH_MAX, and provides its writable
// initialization view as iree_hal_amd_gpu_code_allocate does. Adds a block when
// no range is free. Every call of one owner passes the same |resident| policy.
// Failure leaves all outputs empty.
iree_status_t iree_hal_amd_gpu_code_range_acquire(
    iree_hal_amd_gpu_context_t* context, iree_hal_amd_gpu_code_blocks_t* blocks,
    const iree_hal_amd_fabric_memory_options_t* resident, uint64_t byte_length,
    iree_allocator_t host_allocator, iree_hal_amd_gpu_code_range_t* out_range,
    iree_hal_amd_gpu_code_upload_t** out_upload,
    iree_byte_span_t* out_contents);

// Publishes the initialized range as iree_hal_amd_gpu_code_publish does.
// Consumes upload on every outcome. After a failure a native write may be on
// its way: |range| stays held until the blocks are deinitialized, and becomes
// empty for the caller.
iree_status_t iree_hal_amd_gpu_code_range_publish(
    iree_hal_amd_gpu_context_t* context, iree_hal_amd_gpu_code_queue_t* queue,
    iree_timeout_t timeout, iree_hal_amd_gpu_code_range_t* range,
    uint64_t byte_length, iree_hal_amd_gpu_code_upload_t** upload);

// Returns the pages of a retired image, without a native call on the caller.
// The last image of a block submits the block's release when another block has
// room for the next image. An empty range is ignored.
void iree_hal_amd_gpu_code_range_release(iree_hal_amd_gpu_context_t* context,
                                         iree_hal_amd_gpu_code_blocks_t* blocks,
                                         iree_hal_amd_gpu_code_range_t* range);

// Allocates final device-local code and a writable initialization view directly
// on the load caller, independently of queued slab allocation batches. The
// view aliases final backing when qualified; otherwise upload owns temporary
// ordinary host bytes. Relocations always use the final memory's device
// address. Native code extent is padded to a DWORD and upload padding is
// zeroed. Failure leaves all outputs empty. The caller owns memory
// independently of upload and cancels an unpublished upload before releasing
// that memory.
iree_status_t iree_hal_amd_gpu_code_allocate(
    iree_hal_amd_gpu_context_t* context,
    const iree_hal_amd_fabric_memory_options_t* resident, uint64_t byte_length,
    uint64_t alignment, iree_allocator_t host_allocator,
    iree_hal_amd_fabric_memory_t* out_memory,
    iree_hal_amd_gpu_code_upload_t** out_upload,
    iree_byte_span_t* out_contents);

// Publishes initialized code through the compute family's private queue.
// Flushes mapped host writes or uploads the initialization image, then
// completes instruction-cache invalidation before returning. All application
// queues can execute the image without repeating publication. No queue or
// worker is created here.
//
// Consumes upload on every outcome. Native commands capture input bytes, so no
// temporary native allocation remains borrowed after failure. An accepted but
// unretired failure transfers memory's existing handles into the code publisher
// until proven native stop. Executable rollback cannot free that native
// operand. Mapped code allocates no upload metadata. |timeout| is converted to
// an absolute deadline before any host flush or native publication begins.
iree_status_t iree_hal_amd_gpu_code_publish(
    iree_hal_amd_gpu_context_t* context, iree_hal_amd_gpu_code_queue_t* queue,
    iree_timeout_t timeout, iree_hal_amd_fabric_memory_t* memory,
    iree_hal_amd_gpu_code_upload_t** upload);

// Releases ordinary temporary host bytes, never borrowed by native execution.
// The final code allocation remains owned by its caller. NULL is ignored.
void iree_hal_amd_gpu_code_upload_free(iree_hal_amd_gpu_code_upload_t* upload);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVER_AMD_GPU_CODE_H_
