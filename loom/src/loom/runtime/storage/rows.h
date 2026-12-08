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

#ifdef __cplusplus
extern "C" {
#endif

enum {
  LOOM_RUNTIME_ROWS_INPUT = 0,
  LOOM_RUNTIME_ROWS_CONDITIONING = 1,
  LOOM_RUNTIME_ROWS_STREAM = 2,
  LOOM_RUNTIME_ROWS_BUFFER_COUNT = 3,
};

// Device-relative location of one live request's variable state.
typedef struct loom_runtime_row_span_t {
  // Byte offset from the beginning of the stream binding.
  iree_device_size_t offset;
  // Total live capacity across equal-size planes, excluding virtual padding.
  iree_device_size_t length;
} loom_runtime_row_span_t;

// Stable source-addressed input/history rows and shared conditioning. A batch
// receives each variable span's current origin after admission.
typedef struct loom_runtime_rows_t {
  // Allocator owning the row ownership array.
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
  // Variable-size stream spans indexed by resident row; absent for fixed
  // layouts.
  loom_runtime_row_span_t* spans;
  // Proposed directory for one not-yet-submitted batch. Current spans stay
  // authoritative until its backing changes have been submitted successfully.
  loom_runtime_row_span_t* next_spans;
  // Sparse mapping ranges for a batch growing several rows together.
  loom_runtime_memory_range_t* growth_ranges;
  // Largest variable byte count permitted in a row.
  iree_device_size_t variable_capacity;
  // A selected batch has at least one span that needs to grow.
  bool has_growth;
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
  // Canonical row reservations, retained until release_row. The bit domain is
  // the source's addressable row capacity, independent of cohort membership.
  iree_bitmap_t rows;
} loom_runtime_rows_t;

void loom_runtime_rows_initialize(iree_allocator_t host_allocator,
                                  loom_runtime_rows_t* out_state);

// Geometry is validated by the source-loading boundary. Input and stream
// strides are alignment multiples; a zero input stride stages input in offers;
// row_count * stride fits the device address domain. variable_capacity bounds
// each row's additional stream bytes. Elastic pools reserve a stable address
// per plane and back only its live prefix. Fixed pools pack live spans after
// the fixed rows when the next admission requires more space. A conditioning
// arena supplies one indexed binding for immutable model bytes at offset zero
// and independently backed checkpoints. When supplied, it is newly created,
// outlives state, and is detached after device retirement. The execution device
// and explicitly selected pool outlive state. On failure, state owns partial
// construction and remains safe to retire and deinitialize.
iree_status_t loom_runtime_rows_allocate(
    loom_runtime_rows_t* state, loom_runtime_device_t* device,
    loom_runtime_pool_t* pool, loom_runtime_execution_t* execution,
    iree_host_size_t row_count, iree_device_size_t input_stride,
    iree_device_size_t stream_stride, iree_device_size_t conditioning_length,
    iree_device_size_t alignment, iree_device_size_t variable_capacity,
    iree_host_size_t plane_count,
    loom_runtime_memory_arena_t* conditioning_arena);

// Borrows the current whole-arena root. On fixed pools, admission can replace
// the stream binding when a model uses variable spans.
iree_hal_buffer_t* loom_runtime_rows_buffer(const loom_runtime_rows_t* state,
                                            iree_host_size_t index);

// At a retired model cut, admits parameters, one unowned row, and conditioning
// in one commitment transaction. CAPACITY/DEFERRED own neither a row nor a
// parameter pin and submit no activation or destination backing. The residency
// and state belong to the same device and serialized model owner. Its prepared
// private high-water covers the shared cohort work, not each resident row.
// An optional checkpoint joins the same atomic admission and borrows the
// caller's full range. Mapping readiness precedes initialization on the model
// execution timeline.
// Actual platform failures retain any partial backing for terminal teardown.
iree_status_t loom_runtime_rows_try_reserve(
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

// Finishes layout for the proposed batch and returns its borrowed directory.
// The caller can discard an unsubmitted plan without issuing any device work.
const loom_runtime_row_span_t* loom_runtime_rows_plan(
    loom_runtime_rows_t* state);

// Cancels the proposed directory before submission. Live mappings and data
// remain intact.
void loom_runtime_rows_discard_plan(loom_runtime_rows_t* state);

// Submits the planned growth on the model timeline before the numerical work.
// The caller joins complete_backing after that batch's frontier is ready.
// DEFERRED preserves the plan until the pool publishes progress. CAPACITY
// leaves current contents intact so the caller can select a smaller batch.
iree_status_t loom_runtime_rows_try_grow(
    loom_runtime_rows_t* state, loom_runtime_memory_admission_t* out_admission);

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
