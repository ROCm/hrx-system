// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef HRX_TRANSFER_H_
#define HRX_TRANSFER_H_

#include "hrx_runtime.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Converts call-time HRX geometry without sharing C effective types across the
// public API boundary. The caller establishes that |region| is non-NULL.
static inline iree_hal_transfer_region_t hrx_transfer_region_to_hal(
    const hrx_transfer_region_t* region) {
  return (iree_hal_transfer_region_t){
      .row_length = region->row_length,
      .row_count = region->row_count,
      .slice_count = region->slice_count,
      .source_strides = {region->source_strides.row_stride,
                         region->source_strides.slice_stride},
      .target_strides = {region->target_strides.row_stride,
                         region->target_strides.slice_stride},
  };
}

// Converts call-time fill geometry; the caller supplies a non-NULL region.
static inline iree_hal_fill_region_t hrx_fill_region_to_hal(
    const hrx_fill_region_t* region) {
  return (iree_hal_fill_region_t){
      .row_length = region->row_length,
      .row_count = region->row_count,
      .slice_count = region->slice_count,
      .target_strides = {region->target_strides.row_stride,
                         region->target_strides.slice_stride},
  };
}

// Submits a native transfer transaction to the caller's selected |queue| and
// waits for terminal completion. The queue, its device, the operation array,
// and all borrowed host ranges remain live until the function returns. The
// caller supplies its host scheduling policy and owns queue placement.
iree_status_t hrx_queue_transfer_native_and_wait(
    hrx_queue_t queue, iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations,
    iree_async_wait_flags_t wait_flags);

// Submits one native transfer batch as a canonical stream transition. A NULL
// |alternate_queue| selects the stream's active lane or immutable primary;
// otherwise the caller supplies an already qualified compatible exact queue.
// |completion_semaphore|, when non-NULL, is signaled to 1 by the same accepted
// batch. The HAL captures accepted descriptors before returning. On return,
// |out_accepted| distinguishes rejection from a later queue-flush failure so
// borrowed host storage can remain live until independent completion. A
// post-accept flush failure makes the stream terminal and waits for the exact
// canonical point using |failure_wait_flags| before returning.
iree_status_t hrx_stream_transfer_native(
    hrx_stream_t stream, hrx_queue_t alternate_queue,
    iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations,
    hrx_semaphore_t completion_semaphore, hrx_wait_flags_t failure_wait_flags,
    bool* out_accepted);

// Submits one validated native transfer operation on the canonical stream
// queue. This is the common implementation of the public async host/device
// copies and captured updates too large for command-buffer storage.
hrx_status_t hrx_stream_transfer_operation(
    hrx_stream_t stream, const iree_hal_transfer_operation_t* operation);

#ifdef __cplusplus
}
#endif

#endif  // HRX_TRANSFER_H_
