// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_STORAGE_NATIVE_BATCH_H_
#define LOOM_RUNTIME_STORAGE_NATIVE_BATCH_H_

#include "loom/runtime/execution/retirement.h"
#include "loom/runtime/storage/allocation.h"
#include "loom/runtime/wake.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// One cold acquisition of fresh model roots with no queue predecessors.
typedef struct loom_runtime_native_batch_t loom_runtime_native_batch_t;

// Allocates the transaction and its request, result, and destination arrays.
// The source and retirement owner outlive the published buffers. The required
// observer only schedules the owner and remains live through terminal advance.
iree_status_t loom_runtime_native_batch_allocate(
    const loom_runtime_allocation_source_t* source, iree_host_size_t count,
    loom_runtime_retirement_t* retirement,
    loom_runtime_wake_callback_t observer, iree_allocator_t host_allocator,
    loom_runtime_native_batch_t** out_batch);

// Populates one request before quoting. The destination remains stable until
// completion and receives an owned, retirement-tracked view on success.
void loom_runtime_native_batch_set(loom_runtime_native_batch_t* batch,
                                   iree_host_size_t i,
                                   iree_hal_pool_reservation_request_t request,
                                   iree_hal_buffer_t** target);

// Prices the complete initialized batch. Admission funds the returned record
// in place. A batch may be cancelled at any point, even before admission.
iree_status_t loom_runtime_native_batch_quote(
    loom_runtime_native_batch_t* batch,
    loom_runtime_allocation_request_t** out_request);

// First advance submits an admitted batch. Further advances join completion
// without blocking. Cancellation returns unspent credit or releases accepted
// reservations without publishing them. Terminal advance clears the pointer.
iree_status_t loom_runtime_native_batch_advance(
    loom_runtime_native_batch_t** pending, bool cancel);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus
#endif  // LOOM_RUNTIME_STORAGE_NATIVE_BATCH_H_
