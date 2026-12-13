// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_EXECUTION_QUEUES_H_
#define LOOM_RUNTIME_EXECUTION_QUEUES_H_

#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Device-owned queues shared by independently retained model executions.
// Provisioned queues remain retained for device lifetime. Additional dispatch
// queues are acquired for cold model bindings while family capacity is
// available and returned after the final binding borrower retires. Borrower
// counts describe live execution domains, not active requests, device
// occupancy, priority, or exclusive native capacity.
typedef struct loom_runtime_execution_queues_t loom_runtime_execution_queues_t;

// Retains every provisioned dispatch queue, or acquires one when none is
// provisioned. A distinct transfer family likewise retains its provisioned
// inventory, or acquires one queue when none is provisioned. Both families
// belong to the same retained device, whose live group must enclose every
// binding. A shared family uses each binding's dispatch queue for both roles.
iree_status_t loom_runtime_execution_queues_create(
    const iree_hal_queue_family_t* dispatch_family,
    const iree_hal_queue_family_t* transfer_family,
    iree_allocator_t host_allocator,
    loom_runtime_execution_queues_t** out_queues);

// Reference ownership; NULL is accepted. The device owner retains the startup
// queues through execution retirement. Dynamic dispatch queues return when
// their final binding does; final owner release releases the retained startup
// inventory before its parent device.
void loom_runtime_execution_queues_retain(
    loom_runtime_execution_queues_t* queues);
void loom_runtime_execution_queues_release(
    loom_runtime_execution_queues_t* queues);

// Primary dispatch queue borrowed for device-owned setup and executable work.
iree_hal_queue_t* loom_runtime_execution_queues_dispatch_queue(
    const loom_runtime_execution_queues_t* queues);
// Primary transfer queue borrowed for device-owned setup and file I/O.
iree_hal_queue_t* loom_runtime_execution_queues_transfer_queue(
    const loom_runtime_execution_queues_t* queues);

typedef struct loom_runtime_execution_binding_t {
  // Retained owner of both exact queues and their borrower counters.
  loom_runtime_execution_queues_t* owner;
  // Exact command queue, borrowed through binding release.
  iree_hal_queue_t* dispatch;
  // Exact transfer queue, borrowed through binding release.
  iree_hal_queue_t* transfer;
  // Borrowed queue's slot within the dispatch inventory.
  iree_hal_queue_ordinal_t dispatch_ordinal;
  // Borrowed queue's slot within the transfer inventory. Equals
  // |dispatch_ordinal| when one family supplies both roles.
  iree_hal_queue_ordinal_t transfer_ordinal;
} loom_runtime_execution_binding_t;

// Selects an idle retained dispatch queue, or acquires an additional exact
// queue while the family has capacity. Exhausted or temporarily unavailable
// optional capacity shares the least-borrowed retained queue instead. A
// distinct transfer family selects its least-borrowed retained queue; the same
// family supplies one exact queue for both roles. Ties choose the lowest slot.
// Cold model binding only: native acquisition may allocate or wait for a queue
// generation previously returned by this owner to finish retiring. The owner
// serializes binding and return; request submission never acquires a queue.
iree_status_t loom_runtime_execution_queues_acquire(
    loom_runtime_execution_queues_t* queues,
    loom_runtime_execution_binding_t* out_binding);

typedef struct loom_runtime_execution_transfer_plan_t {
  // Borrowed exact queue for the complete transfer transaction.
  iree_hal_queue_t* queue;
  // Small transaction with immediately readable host uploads to capture.
  bool capture_uploads;
} loom_runtime_execution_transfer_plan_t;

// Places small dependent batches beside dispatch and bulk batches on the
// transfer queue, subject to family access for every nonempty device range.
loom_runtime_execution_transfer_plan_t
loom_runtime_execution_binding_plan_transfer(
    const loom_runtime_execution_binding_t* binding,
    iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations);

// Consumes one acquired binding after its final execution reference retires.
// May run on a completion callback and never waits for device completion.
// Provisioned queues remain retained; an unborrowed dynamically acquired
// dispatch queue begins asynchronous HAL retirement. Counts are placement
// hints, not completion signals.
void loom_runtime_execution_binding_release(
    loom_runtime_execution_binding_t binding);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_EXECUTION_QUEUES_H_
