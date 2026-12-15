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

typedef union hrx_transfer_geometry_t {
  // One-sided fill geometry.
  iree_hal_fill_region_t fill;
  // Two-sided transfer geometry.
  iree_hal_transfer_region_t transfer;
} hrx_transfer_geometry_t;

// Call-local native views. A single source operation produces one descriptor
// regardless of its row and slice counts.
typedef struct hrx_transfer_storage_t {
  // Native descriptors in inline storage or one owned overflow allocation.
  iree_hal_transfer_operation_t* operations;
  // Small batches need no descriptor allocation.
  iree_hal_transfer_operation_t inline_operations[4];
  // Regions borrowed by the inline descriptors through enqueue.
  hrx_transfer_geometry_t inline_regions[4];
} hrx_transfer_storage_t;

// Translates public operations and checks HRX group and window bounds.
// With pending work, also checks native family access and linear overlap
// before the stream publishes its predecessor. Always deinitialize storage.
iree_status_t hrx_transfer_storage_initialize(
    hrx_queue_t queue, bool has_pending_work, size_t operation_count,
    const hrx_transfer_operation_t* operations,
    hrx_transfer_storage_t* out_storage);
void hrx_transfer_storage_deinitialize(hrx_transfer_storage_t* storage);

// Submits a native transfer transaction to the caller's selected |queue| and
// waits for terminal completion. The queue, its device, the operation array,
// and all borrowed host ranges remain live until the function returns. The
// caller supplies its host scheduling policy and owns queue placement.
iree_status_t hrx_queue_transfer_native_and_wait(
    hrx_queue_t queue, iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations,
    iree_async_wait_flags_t wait_flags);

// Used after acceptance when publication failed. Only actual borrows need
// to retire before returning the error to an asynchronous caller.
bool hrx_transfer_borrows_host_memory(
    iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations);

// Submits without waiting. An optional independent completion is signaled
// to 1 by the same batch. If |out_accepted| is true, callers own completion
// even on a publication error. Join accepted host borrows outside any
// frontend lock before returning such an error to the application.
iree_status_t hrx_stream_transfer_native(
    hrx_stream_t stream, hrx_stream_queue_selection_t selection,
    iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations,
    hrx_semaphore_t completion_semaphore, bool* out_accepted);

#ifdef __cplusplus
}
#endif

#endif  // HRX_TRANSFER_H_
