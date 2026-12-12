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
// Every binding uses one dispatch queue. A distinct transfer family may balance
// bindings across its provisioned queues; those borrower counts describe live
// execution domains, not active requests, device occupancy, or priority.
// Binding never creates or destroys a native queue.
typedef struct loom_runtime_execution_queues_t loom_runtime_execution_queues_t;

// Retains the first provisioned dispatch queue, or acquires one when none is
// provisioned. A distinct transfer family retains its provisioned inventory,
// or acquires one queue when none is provisioned. Acquisition failures
// propagate directly. Both families belong to the same retained device, whose
// live group must enclose every binding. A shared family uses the one dispatch
// queue for both roles.
iree_status_t loom_runtime_execution_queues_create(
    const iree_hal_queue_family_t* dispatch_family,
    const iree_hal_queue_family_t* transfer_family,
    iree_allocator_t host_allocator,
    loom_runtime_execution_queues_t** out_queues);

// Reference ownership; NULL is accepted. The device owner retains the queues
// through execution retirement. Final release destroys any acquired queues on
// that owner, after all submissions and their callbacks have been joined.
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
  // Retained owner of both exact queues and transfer borrower counters.
  loom_runtime_execution_queues_t* owner;
  // Exact command queue, borrowed through binding release.
  iree_hal_queue_t* dispatch;
  // Exact transfer queue, borrowed through binding release.
  iree_hal_queue_t* transfer;
  // Borrowed queue's index within a distinct transfer inventory; zero when the
  // dispatch queue supplies both roles.
  iree_hal_queue_ordinal_t transfer_ordinal;
} loom_runtime_execution_binding_t;

// Uses the retained dispatch queue and selects the least observed borrower
// count from a distinct transfer family, breaking ties by ordinal. The device
// owner serializes acquisitions; releases may occur on other threads. The same
// family supplies one exact queue for both roles. Cold model binding only: no
// allocation, native queue creation, or host wait.
loom_runtime_execution_binding_t loom_runtime_execution_queues_acquire(
    loom_runtime_execution_queues_t* queues);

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
// May run on a completion callback. Transfer counts are placement hints, not
// completion signals. While the device owner retains the queues, returning a
// binding neither waits nor destroys them.
void loom_runtime_execution_binding_release(
    loom_runtime_execution_binding_t binding);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_EXECUTION_QUEUES_H_
