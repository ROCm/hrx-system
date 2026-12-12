// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LIBHRX_SRC_BINDING_COMMON_QUEUE_POOL_H_
#define LIBHRX_SRC_BINDING_COMMON_QUEUE_POOL_H_

#include "hrx_runtime.h"
#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct iree_hal_streaming_queue_pool_t iree_hal_streaming_queue_pool_t;

// One stable logical-stream assignment in a device-generation queue pool.
// Empty leases contain no pool reference and use UINT32_MAX as their ordinal.
// A nonempty lease is move-only: clear the source when transferring ownership.
typedef struct iree_hal_streaming_queue_lease_t {
  // Retained pool owning the selected slot.
  iree_hal_streaming_queue_pool_t* pool;
  // Stable slot ordinal in |pool|, or UINT32_MAX when empty.
  uint32_t slot_ordinal;
} iree_hal_streaming_queue_lease_t;

#define IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY \
  ((iree_hal_streaming_queue_lease_t){NULL, UINT32_MAX})

// Returns whether |queue| exposes the complete independent zero-compute wait
// contract required by compatibility stream-value operations. This immutable
// capability is also the policy boundary for reserving one correctness lane.
bool iree_hal_streaming_queue_supports_value_waits(hrx_queue_t queue);

// Creates one bounded placement pool for an exact device generation and queue
// family. Provisioned queues seed the pool without native acquisition. When
// the primary queue exposes the complete independent-wait contract, stable
// compatibility placement is limited to maximum_queue_count - 1 so HRX can
// lazily acquire one correctness lane within the same hard family maximum.
iree_status_t iree_hal_streaming_queue_pool_create(
    hrx_device_t device, uint32_t family_ordinal,
    iree_allocator_t host_allocator,
    iree_hal_streaming_queue_pool_t** out_pool);

// Reference counting. The parent context owns the initial reference, and every
// nonempty lease retains the pool independently until that lease is released.
void iree_hal_streaming_queue_pool_retain(
    iree_hal_streaming_queue_pool_t* pool);
void iree_hal_streaming_queue_pool_release(
    iree_hal_streaming_queue_pool_t* pool);

// Assigns one exact queue class for a logical stream. Compatible ordinary
// streams use unused slots before rotating among the least-live assignments,
// except that duplicate compatible growth preserves the last unrealized slot
// or idle cached queue for advertised cooperative dispatch. A requested
// distinct class can consume that capacity. A new exact queue is acquired only
// on this cold lifecycle path. |out_lease| must be empty and is unchanged on
// failure.
iree_status_t iree_hal_streaming_queue_pool_acquire(
    iree_hal_streaming_queue_pool_t* pool,
    const hrx_queue_params_t* requested_params,
    iree_hal_streaming_queue_lease_t* out_lease);

// Returns the borrowed exact queue selected for |lease|, or NULL when empty.
// The queue identity remains stable until the lease is released.
hrx_queue_t iree_hal_streaming_queue_lease_queue(
    const iree_hal_streaming_queue_lease_t* lease);

// Releases one stable assignment and clears |lease|. The queue may remain as
// one bounded cold-path cache entry until an incompatible class replaces it or
// the pool is destroyed.
void iree_hal_streaming_queue_lease_release(
    iree_hal_streaming_queue_lease_t* lease);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LIBHRX_SRC_BINDING_COMMON_QUEUE_POOL_H_
