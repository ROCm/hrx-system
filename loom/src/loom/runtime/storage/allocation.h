// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_STORAGE_ALLOCATION_H_
#define LOOM_RUNTIME_STORAGE_ALLOCATION_H_

#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// One native source, independent of its logical suballocators and views.
// Sources in a sealed device group share a registration owner. Each budget
// stays local so other sources' charges cannot look like pending returns.
typedef struct loom_runtime_allocation_source_t {
  // Retained native slab pool, also owning the immutable limits below.
  iree_hal_pool_t* pool;
  // Pending, live, retiring, and abandoned native payload from this source.
  iree_hal_memory_budget_t* budget;
  // Physical storage capacity in bytes, or zero if unknown.
  uint64_t capacity;
  // Borrowed storage identity and any additional aggregate allocation limits.
  const iree_hal_pool_allocation_limits_t* limits;
  // Next source in the device group's registration inventory.
  const struct loom_runtime_allocation_source_t* next;
} loom_runtime_allocation_source_t;

// Embedded in the device group. Sources are added on the serialized owner
// and outlive every registration, including deferred placements.
typedef struct loom_runtime_allocation_group_t {
  // Intrusive list of native sources, one entry per budget.
  const loom_runtime_allocation_source_t* sources;
} loom_runtime_allocation_group_t;

// Links a newly constructed source for the lifetime of the group.
static inline void loom_runtime_allocation_group_add(
    loom_runtime_allocation_group_t* group,
    loom_runtime_allocation_source_t* source) {
  source->next = group->sources;
  group->sources = source;
}

// Smallest reported physical capacity or additional allocation limit.
// UINT64_MAX means no finite bound. An additional limit may be zero.
uint64_t loom_runtime_allocation_limit(
    const iree_hal_pool_capabilities_t* capabilities);

// Retains |pool| and creates an independent budget under its native ceiling,
// optionally reduced by an elastic pool's configured limit.
iree_status_t loom_runtime_allocation_source_initialize(
    iree_hal_pool_t* pool, const iree_hal_pool_capabilities_t* capabilities,
    uint64_t limit_bytes, iree_allocator_t host_allocator,
    loom_runtime_allocation_source_t* out_source);

// The group keeps its sources until all registrations and models retire.
void loom_runtime_allocation_source_deinitialize(
    loom_runtime_allocation_source_t* source);

// Ownership of a private credit transfers to HAL on acceptance of this batch.
typedef struct loom_runtime_allocation_request_t {
  // Borrowed native source selected for the batch.
  const loom_runtime_allocation_source_t* source;
  // Exact HAL quote including native padding.
  uint64_t cost;
  // Exclusively owned, unsubmitted capacity after admission.
  iree_hal_memory_credit_t credit;
} loom_runtime_allocation_request_t;

// Batches that must fit alongside a permanent placement. Several independent
// batches can charge the same source.
typedef struct loom_runtime_allocation_requests_t {
  // Number of independently submitted native batches.
  iree_host_size_t count;
  // Borrowed quotes and initially empty credit slots.
  loom_runtime_allocation_request_t* values;
} loom_runtime_allocation_requests_t;

// Decides on the serialized owner after |placed_bytes| have been charged to
// |device| and before submitting any acquisition. Checks each affected native
// resource once and funds |fresh| only when the entire placement fits.
// |activation_bytes| is a lower bound on the additional device cost of
// activating cold weights. It consumes no credit. A fully fixed registration
// passes NULL for |device| and lists all of its purchases in |fresh|.
iree_status_t loom_runtime_allocation_admit(
    const loom_runtime_allocation_source_t* sources,
    const loom_runtime_allocation_source_t* device, uint64_t placed_bytes,
    uint64_t activation_bytes, loom_runtime_allocation_requests_t fresh);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // LOOM_RUNTIME_STORAGE_ALLOCATION_H_
