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

// A group of fresh model roots on one source with no queue predecessors.
typedef struct loom_runtime_native_batch_t {
  // Native provider and independent physical account.
  const loom_runtime_allocation_source_t* source;
  // Number of roots issued together under one private credit.
  iree_host_size_t count;
  // Next batch participating in the same admission.
  const struct loom_runtime_native_batch_t* next;
  // Borrowed geometry for pre-resolved roots, otherwise set in place.
  const iree_hal_pool_reservation_request_t* requests;
  // For pre-resolved roots, takes every buffer reference even on failure.
  // Called on the owner after successful acquisition and materialization.
  iree_status_t (*publish)(const struct loom_runtime_native_batch_t* batch,
                           iree_hal_buffer_t** buffers);
} loom_runtime_native_batch_t;

// One cold acquisition across independently settling native sources.
typedef struct loom_runtime_native_acquisition_t
    loom_runtime_native_acquisition_t;

// Captures |batches| and allocates the transaction and all its arrays once.
// Batches populated by set come first. Pre-resolved batches follow and are
// borrowed until publication or terminal advance, whichever comes first.
// The source and retirement owner outlive the published buffers. The required
// observer only schedules the owner and remains live through terminal advance.
iree_status_t loom_runtime_native_acquisition_allocate(
    const loom_runtime_native_batch_t* batches,
    loom_runtime_retirement_t* retirement,
    loom_runtime_wake_callback_t observer, iree_allocator_t host_allocator,
    loom_runtime_native_acquisition_t** out_acquisition);

// Populates a root in batch order before quoting. The destination remains
// stable until completion and receives an owned, retirement-tracked view.
void loom_runtime_native_acquisition_set(
    loom_runtime_native_acquisition_t* acquisition, iree_host_size_t index,
    iree_hal_pool_reservation_request_t request, iree_hal_buffer_t** target);

// Prices all initialized batches. Admission funds the returned slots in
// place. Cancellation is valid at any point, including before admission.
iree_status_t loom_runtime_native_acquisition_quote(
    loom_runtime_native_acquisition_t* acquisition,
    loom_runtime_allocation_requests_t* out_requests);

// Submits the admitted batches and joins every accepted completion without
// blocking. Cancellation or acquisition failure releases all reservations
// without publishing roots. Terminal advance clears |pending| and transfers
// the outcome. Publication itself may fail after some roots have transferred.
iree_status_t loom_runtime_native_acquisition_advance(
    loom_runtime_native_acquisition_t** pending, bool cancel);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus
#endif  // LOOM_RUNTIME_STORAGE_NATIVE_BATCH_H_
