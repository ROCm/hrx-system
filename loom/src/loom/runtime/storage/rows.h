// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_STORAGE_ROWS_H_
#define LOOM_RUNTIME_STORAGE_ROWS_H_

#include "iree/base/bitmap.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/execution/execution.h"
#include "loom/runtime/execution/retirement.h"
#include "loom/runtime/parameter/residency.h"
#include "loom/runtime/storage/load.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
  LOOM_RUNTIME_ROWS_INPUT = 0,
  LOOM_RUNTIME_ROWS_CONDITIONING = 1,
  LOOM_RUNTIME_ROWS_STREAM = 2,
  LOOM_RUNTIME_ROWS_BUFFER_COUNT = 3,
};

// Source-defined state shared by batches in one model.
typedef struct loom_runtime_rows_layout_t {
  // Number of concurrently addressable request rows.
  iree_host_size_t row_count;
  // Input bytes per row. Zero when all input is in the work packet.
  iree_device_size_t input_stride;
  // Fixed mutable bytes per row, preceding all variable spans.
  iree_device_size_t stream_stride;
  // Shared model bytes at the beginning of the conditioning binding.
  iree_device_size_t conditioning_length;
  // Alignment of bindings and fixed row strides in bytes.
  iree_device_size_t alignment;
  // Upper bound in bytes on the variable portion of one row.
  iree_device_size_t variable_capacity;
  // Number of equal-sized planes per variable row. Unused for fixed rows.
  iree_host_size_t plane_count;
} loom_runtime_rows_layout_t;

// Device-relative location of one live request's variable state.
typedef struct loom_runtime_row_span_t {
  // Byte offset from the beginning of the stream binding.
  iree_device_size_t offset;
  // Total live capacity across equal-size planes, excluding virtual padding.
  iree_device_size_t length;
} loom_runtime_row_span_t;

// Geometry and planned updates for models that grow per-request stream state.
// The row bitmap allocation owns this data and all three arrays.
typedef struct loom_runtime_row_growth_t {
  // Variable-size stream spans indexed by resident row; absent for fixed
  // layouts.
  loom_runtime_row_span_t* spans;
  // Proposed directory for one not-yet-submitted batch. Current spans stay
  // authoritative until its backing changes have been submitted successfully.
  loom_runtime_row_span_t* next_spans;
  // Sparse mapping ranges for a batch growing several rows together.
  loom_runtime_memory_range_t* ranges;
  // Largest variable byte count permitted in a row.
  iree_device_size_t variable_capacity;
  // The next directory holds at least one proposed change.
  bool pending;
  // Aligned end of all fixed rows and first possible variable byte.
  iree_device_size_t span_origin;
  // Distance between independent virtual row spans on sparse devices.
  iree_device_size_t span_stride;
  // Alignment of spans on fixed devices and of the stream allocation.
  iree_device_size_t alignment;
  // Equally sized, independently backed planes in a variable span.
  iree_host_size_t plane_count;
  // Byte distance between sparse plane bases, including mapping alignment.
  iree_device_size_t plane_stride;
  // Borrowed allocator for demand-sized roots on fixed devices.
  iree_hal_pool_t* fixed_pool;
} loom_runtime_row_growth_t;

// Stable source-addressed input/history rows and shared conditioning. A batch
// receives each variable span's current origin after admission.
typedef struct loom_runtime_rows_t {
  // Allocator for the row bitmap, span directories and mapping ranges.
  iree_allocator_t host_allocator;
  // Borrowed shared commitment owner; NULL selects fixed backing.
  loom_runtime_memory_pool_t* pool;
  // Borrowed model timeline, enclosing state mapping and release readiness.
  loom_runtime_execution_t* execution;
  // Accounting shared by all virtual reservations below.
  loom_runtime_storage_statistics_t statistics;
  // Final queue ownership, independent of success/failure readiness.
  loom_runtime_retirement_t retirement;
  // One native capacity transition, serialized with other model mutation.
  struct {
    // Owned immutable native borrower, joined independently of queue failure.
    loom_runtime_memory_operation_t* operation;
    // Owned readiness timeline imported into model execution.
    iree_hal_semaphore_t* semaphore;
    // Last admitted native readiness value.
    uint64_t value;
  } backing;
  // Whole-arena roots lent to numerical commands and transfers.
  iree_hal_buffer_t* buffers[LOOM_RUNTIME_ROWS_BUFFER_COUNT];
  // Optional stable address reservations, owned through actual retirement.
  loom_runtime_virtual_buffer_t* reservations[LOOM_RUNTIME_ROWS_BUFFER_COUNT];
  // Input/state row strides and the complete conditioning extent.
  iree_device_size_t strides[LOOM_RUNTIME_ROWS_BUFFER_COUNT];
  // Canonical row reservations, retained until release_row. The bit domain is
  // the source's addressable row capacity, independent of cohort membership.
  iree_bitmap_t rows;
  // Backing and layout of live stream planes. NULL for fixed strides.
  loom_runtime_row_growth_t* growth;
} loom_runtime_rows_t;

void loom_runtime_rows_initialize(iree_allocator_t host_allocator,
                                  loom_runtime_rows_t* out_state);

// Geometry is validated by the source-loading boundary. Input and stream
// strides are positive alignment multiples; row_count * stride fits the device
// address domain.
// Elastic rows reserve addresses only. Fixed rows and the load's checkpoint
// bindings acquire together. Join the load before borrowing or retiring these
// roots. The device and pool outlive state, including the normal retirement
// of partial construction on failure.
iree_status_t loom_runtime_rows_allocate(
    loom_runtime_rows_t* state, loom_runtime_device_t* device,
    loom_runtime_pool_t* pool, loom_runtime_execution_t* execution,
    iree_host_size_t row_count, iree_device_size_t input_stride,
    iree_device_size_t stream_stride, iree_device_size_t conditioning_length,
    iree_device_size_t alignment, loom_runtime_storage_load_t* load);

// The source-loading boundary validates positive row count and stream stride,
// stride alignment, fixed extents and divisibility by the plane count.
// Elastic rows reserve addresses and map only live prefixes. An optional fresh
// conditioning_arena supplies an indexed root for model bytes at offset zero
// and independently backed checkpoints. It outlives the rows and detaches
// after all device borrowers retire.
// Fixed row roots and the load's checkpoint weights acquire together. A
// growing fixed stream packs live planes after the fixed rows. Join the load
// before borrowing or retiring these roots. The device and pool outlive state,
// including the normal retirement of partial construction on failure.
iree_status_t loom_runtime_rows_allocate_layout(
    loom_runtime_rows_t* state, loom_runtime_device_t* device,
    loom_runtime_pool_t* pool, loom_runtime_execution_t* execution,
    loom_runtime_rows_layout_t layout,
    loom_runtime_memory_arena_t* conditioning_arena,
    loom_runtime_storage_load_t* load);

// Borrows the current root. Admission, growth, and final release may change
// the stream binding on fixed pools. A consumer must use the current binding
// with its planned spans.
iree_hal_buffer_t* loom_runtime_rows_buffer(const loom_runtime_rows_t* state,
                                            iree_host_size_t index);

// At a retired model cut, admits parameters, one unowned row, and conditioning
// in one commitment transaction. CAPACITY/DEFERRED own neither a row nor a
// parameter pin and submit no activation or destination backing. The residency
// and state belong to the same device and serialized model owner. Its prepared
// private high-water covers the shared cohort work, not each resident row.
// Mapping readiness precedes initialization on the model execution timeline.
// Actual platform failures retain any partial backing for terminal teardown.
iree_status_t loom_runtime_rows_try_reserve(
    loom_runtime_rows_t* state, iree_host_size_t row_index,
    loom_runtime_residency_t* residency,
    loom_runtime_residency_admission_t* out_admission);

// Apply the same admission to a row with a variable stream prefix or an
// independently backed conditioning checkpoint. variable_length is the
// total live prefix across equal planes, validated by the source owner.
// A checkpoint, when present, joins the transaction for its full extent.
iree_status_t loom_runtime_rows_try_reserve_state(
    loom_runtime_rows_t* state, iree_host_size_t row_index,
    iree_device_size_t variable_length, loom_runtime_residency_t* residency,
    loom_runtime_virtual_buffer_t* checkpoint,
    loom_runtime_residency_admission_t* out_admission);

// Plans a larger live prefix for an already admitted row at a retired model
// cut. The caller validates length against the model's variable capacity.
// Existing contents survive growth. A batch can plan several rows together.
void loom_runtime_rows_request_length(loom_runtime_rows_t* state,
                                      iree_host_size_t row,
                                      iree_device_size_t length);

// Finishes layout for the proposed batch and returns its borrowed directory,
// or NULL for fixed rows. Valid through submission or discard of this plan.
const loom_runtime_row_span_t* loom_runtime_rows_plan(
    loom_runtime_rows_t* state);

// Cancels the proposed directory before submission. Live mappings and data
// remain intact.
void loom_runtime_rows_discard_plan(loom_runtime_rows_t* state);

// Submits the planned growth on the model timeline before the numerical work.
// The admitting residency still holds one pin per live row. Growth protects
// its shared workspace and proceeds independently of the new-work FIFO.
// Join complete_backing on the owner after the batch's frontier is ready.
// DEFERRED preserves the plan until the pool publishes progress. CAPACITY
// leaves current contents intact so the caller can select a smaller batch.
iree_status_t loom_runtime_rows_try_grow(
    loom_runtime_rows_t* state, loom_runtime_residency_t* residency,
    loom_runtime_memory_admission_t* out_admission);

// Joins a native backing change after successful model readiness, or a no-op.
void loom_runtime_rows_complete_backing(loom_runtime_rows_t* state);

// Releases a reserved row only after its accepted work and host borrowers
// retire. Surviving rows retain their contents and addresses. Shared slabs stay
// backed while any row needs them; conditioning remains reusable model state.
// False requires successful model readiness before calling again for this row.
// No other state mutation occurs until completion; failure retains all owners.
iree_status_t loom_runtime_rows_release_row(loom_runtime_rows_t* state,
                                            iree_host_size_t row_index,
                                            bool* out_complete);

// Relinquishes caller roots after all CPU borrowers stop. Accepted queues can
// still retain tracked views. The observer only schedules the serialized owner.
void loom_runtime_rows_retire(loom_runtime_rows_t* state,
                              void (*wake)(void* user_data), void* user_data);
bool loom_runtime_rows_is_retired(loom_runtime_rows_t* state);

// Explicit outer-thread join; scheduler tasks observe is_retired instead.
void loom_runtime_rows_await_retirement(loom_runtime_rows_t* state);

// Requires actual retirement, independently of failed semaphore readiness.
// A platform release failure preserves remaining reservations for retry.
iree_status_t loom_runtime_rows_deinitialize(loom_runtime_rows_t* state);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_STORAGE_ROWS_H_
