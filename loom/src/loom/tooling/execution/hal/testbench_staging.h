// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TOOLING_EXECUTION_HAL_TESTBENCH_STAGING_H_
#define LOOM_TOOLING_EXECUTION_HAL_TESTBENCH_STAGING_H_

#include "loom/tooling/execution/hal/runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

// Device-local backing for one synchronous testbench kernel-launch span.
// Host fixtures remain owned by the value table so CPU oracles and observations
// see the same allocations and aliases after readback.
typedef struct loom_run_hal_testbench_staging_t {
  // Borrowed runtime that outlives this staging lifecycle.
  const loom_run_hal_runtime_t* runtime;
  // Allocator owning the metadata storage.
  iree_allocator_t host_allocator;
  // Captured fixture-copy metadata.
  struct {
    // Base pointer for the single owned metadata allocation.
    void* storage;
    // Canonical copies from fixture allocation roots to device buffers.
    iree_hal_transfer_operation_t* transfers;
    // Dense geometry shared by each fixture copy and its queue descriptor.
    iree_hal_transfer_region_t* regions;
    // Reusable queue transfer descriptors.
    iree_hal_transfer_operation_t* operations;
    // Reusable scoped mappings of fixture allocations.
    iree_hal_buffer_mapping_t* mappings;
    // Queue-allocation requests corresponding to |transfers|.
    iree_hal_pool_reservation_request_t* requests;
    // Queue-allocated roots corresponding to |transfers|.
    iree_hal_buffer_t** buffers;
    // Number of initialized entries in every metadata array.
    iree_host_size_t count;
  } copies;
  // Queue-allocation lifecycle state.
  struct {
    // Timeline carrying allocation, upload, and download progress.
    iree_hal_semaphore_t* progress_semaphore;
    // Independent terminal signal for queue deallocation.
    iree_hal_semaphore_t* retirement_semaphore;
    // True while explicit queue deallocation remains outstanding.
    bool live;
  } allocation;
} loom_run_hal_testbench_staging_t;

// Uploads each distinct host fixture allocation once and redirects |bindings|
// to its device-local backing, preserving all allocation-relative offsets.
// Optional |minimum_alignments| supplies one allocation alignment per binding.
// Aliases share the strongest request for their common backing.
// Bindings local to |runtime->device| pass through without allocation or
// transfer. Other bindings must be host-mappable. Fixture
// allocations must remain live and exclusively owned by this execution through
// readback. The caller deinitializes |out_staging| even when staging fails.
iree_status_t loom_run_hal_testbench_staging_initialize(
    const loom_run_hal_runtime_t* runtime, iree_host_size_t binding_count,
    iree_hal_buffer_binding_t* bindings,
    const iree_device_size_t* minimum_alignments,
    iree_allocator_t host_allocator,
    loom_run_hal_testbench_staging_t* out_staging);

// Copies completed device results back to the original fixture allocations.
// The caller must wait for kernel completion before readback. Each initialized
// staging object supports one readback, followed by deinitialization.
iree_status_t loom_run_hal_testbench_staging_readback(
    const loom_run_hal_runtime_t* runtime,
    loom_run_hal_testbench_staging_t* staging);

// Retires any remaining queue allocation and releases staging storage. All
// previously submitted dispatches must be terminal. Cleanup failures are
// returned after releasing safe caller-owned references.
iree_status_t loom_run_hal_testbench_staging_deinitialize(
    loom_run_hal_testbench_staging_t* staging);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TOOLING_EXECUTION_HAL_TESTBENCH_STAGING_H_
