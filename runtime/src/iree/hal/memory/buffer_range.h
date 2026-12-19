// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_MEMORY_BUFFER_RANGE_H_
#define IREE_HAL_MEMORY_BUFFER_RANGE_H_

#include "iree/hal/pool.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Retained prepared range for a pool or offset allocator. Ownership is one
// buffer reference and any advice capacity. Managed epochs remain the caller's
// obligation, including a child pool holding an ordinary backing reservation.
typedef struct iree_hal_pool_buffer_range_t {
  // Source view retained until this range is deinitialized.
  iree_hal_buffer_t* buffer;
  // First managed byte relative to the source view.
  iree_device_size_t offset;
  // Retained visible extent, optionally narrowed for allocator alignment.
  iree_device_size_t length;
  // Captured storage facts with offset at the first managed byte.
  iree_hal_buffer_memory_view_t memory;
  // Optional ownership of capacity for later, infallible bounds updates.
  iree_hal_resource_t* asan_owner;
} iree_hal_pool_buffer_range_t;

// Transfers the complete range and clears the original.
static inline iree_hal_pool_buffer_range_t iree_hal_pool_buffer_range_move(
    iree_hal_pool_buffer_range_t* range) {
  iree_hal_pool_buffer_range_t moved = *range;
  memset(range, 0, sizeof(*range));
  return moved;
}

// Qualifies and retains a prepared buffer range. Rounds its endpoints inward to
// alignment and to complete maintenance and ASAN shadow granules. No bytes
// outside the supplied range are used. The requested address alignment must
// be supported by the backing. Larger granules do not imply stronger address
// alignment. |asan_flags| describes future updates to the aligned range.
// Failure leaves an empty output.
iree_status_t iree_hal_pool_buffer_range_initialize(
    iree_hal_buffer_t* buffer, iree_device_size_t offset,
    iree_device_size_t length, iree_device_size_t alignment,
    const iree_hal_asan_pool_options_t* asan,
    iree_hal_asan_prepare_flags_t asan_flags,
    iree_hal_pool_buffer_range_t* out_range);

// Retains a live reservation's complete prepared range without changing its
// endpoints or memory contract. Uses the parent's existing view when available;
// otherwise materializes a non-owning buffer. Failure leaves an empty output.
// The caller keeps the parent token and deinitializes this range before
// returning it. Borrowed reuse history remains valid for the token lifetime.
iree_status_t iree_hal_pool_buffer_range_capture(
    iree_hal_pool_t* pool, const iree_hal_pool_reservation_request_t* request,
    const iree_hal_pool_reservation_t* reservation,
    iree_hal_pool_buffer_range_t* out_range);

// Qualifies and retains a live reservation's prepared view, materializing a
// native buffer only when the parent requires it. Preserves the reservation's
// memory contract and native coordinates without an intermediate subspan.
// |asan_flags| has the same meaning as in
// iree_hal_pool_buffer_range_initialize. The caller keeps the parent token and
// returns it after deinitializing the range. Failure leaves an empty output and
// does not consume the token.
iree_status_t iree_hal_pool_buffer_range_prepare(
    iree_hal_pool_t* pool, const iree_hal_pool_reservation_request_t* request,
    const iree_hal_pool_reservation_t* reservation,
    iree_device_size_t alignment, const iree_hal_asan_pool_options_t* asan,
    iree_hal_asan_prepare_flags_t asan_flags,
    iree_hal_pool_buffer_range_t* out_range);

// Releases advice capacity and then the source after child reservations retire.
void iree_hal_pool_buffer_range_deinitialize(
    iree_hal_pool_buffer_range_t* range);

// Resolves a trusted live subrange to its existing prepared storage. The
// returned view borrows |range| and |reuse_frontier| for the reservation
// lifetime and performs no allocation or retention.
void iree_hal_pool_buffer_range_query_reservation_view(
    const iree_hal_pool_buffer_range_t* range, iree_device_size_t offset,
    iree_device_size_t length, const iree_async_frontier_t* reuse_frontier,
    iree_hal_pool_reservation_view_t* out_view);

// Materializes a reservation with the range contract's permissions and exact
// reuse history.
// Offsets are relative to the managed range. Transfers the callback on success.
iree_status_t iree_hal_pool_buffer_range_materialize(
    const iree_hal_pool_buffer_range_t* range, iree_device_size_t offset,
    iree_device_size_t length, const iree_async_frontier_t* reuse_frontier,
    iree_hal_buffer_release_callback_t release_callback,
    iree_allocator_t host_allocator, iree_hal_buffer_t** out_buffer);

// Checks an enabled child policy without reserving capacity or changing bounds.
iree_status_t iree_hal_pool_buffer_range_validate_asan(
    const iree_hal_pool_buffer_range_t* range,
    const iree_hal_asan_pool_options_t* options);

// Applies qualified lifecycle advice in native backing coordinates.
void iree_hal_pool_buffer_range_advise_asan(
    const iree_hal_pool_buffer_range_t* range, iree_device_size_t offset,
    iree_hal_asan_range_advice_flags_t flags,
    const iree_hal_asan_allocation_layout_t* layout);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_MEMORY_BUFFER_RANGE_H_
