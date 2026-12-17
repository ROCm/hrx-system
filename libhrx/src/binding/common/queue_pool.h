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
typedef struct iree_hal_buffer_t iree_hal_buffer_t;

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
// streams use unused slots before balancing the live assignments,
// except that duplicate compatible growth preserves the last unrealized slot
// or idle cached queue for advertised cooperative dispatch. A requested
// distinct class can consume that capacity. A new exact queue is acquired only
// on this cold lifecycle path. |default_queue| names the context's implicit
// stream for balancing explicit streams, or NULL for other owners.
// |out_lease| must be empty and is unchanged on failure.
iree_status_t iree_hal_streaming_queue_pool_acquire(
    iree_hal_streaming_queue_pool_t* pool,
    const hrx_queue_params_t* requested_params, hrx_queue_t default_queue,
    iree_hal_streaming_queue_lease_t* out_lease);

// Returns the borrowed exact queue selected for |lease|, or NULL when empty.
// The queue identity remains stable until the lease is released.
hrx_queue_t iree_hal_streaming_queue_lease_queue(
    const iree_hal_streaming_queue_lease_t* lease);

// Resolves a per-copy preference to a transfer-only queue paired with this
// primary. A NULL operand denotes a host pointer. The selection borrows the
// queue through the lease. Call outside the stream lock and honor any newer
// isolation reservation when accepting the copy.
iree_status_t iree_hal_streaming_queue_lease_prefer_transfer(
    const iree_hal_streaming_queue_lease_t* lease, iree_hal_buffer_t* source,
    iree_hal_buffer_t* target, hrx_stream_queue_selection_t* out_selection);

// Reserves the queue for a blocking submission if |lease| is its sole
// possible user. Provisioned and cooperative queues can have other owners.
// Every successful reservation must be finished before releasing |lease|.
bool iree_hal_streaming_queue_lease_try_isolate(
    const iree_hal_streaming_queue_lease_t* lease);

// Finishes a reservation. A nonzero |accepted_point| keeps the queue isolated
// until that exact point retires. Zero restores the preceding isolation.
// A terminal submission permanently excludes the queue from reassignment.
// A partially accepted graph has no canonical signal. It receives a second
// terminal lease in |out_prefix_lease| to hold until all its producers retire.
void iree_hal_streaming_queue_lease_finish_isolation(
    const iree_hal_streaming_queue_lease_t* lease,
    hrx_timeline_point_t accepted_point, bool terminal,
    iree_hal_streaming_queue_lease_t* out_prefix_lease);

// Whether dependent work may still need independent progress. Reading this
// conservative marker never queries the timeline or takes the pool lock.
bool iree_hal_streaming_queue_lease_is_isolated(
    const iree_hal_streaming_queue_lease_t* lease);

// Releases one stable assignment and clears |lease|. The queue may remain as
// one bounded cold-path cache entry until an incompatible class replaces it or
// the pool is destroyed. Its owner must first drain any isolated work.
void iree_hal_streaming_queue_lease_release(
    iree_hal_streaming_queue_lease_t* lease);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LIBHRX_SRC_BINDING_COMMON_QUEUE_POOL_H_
