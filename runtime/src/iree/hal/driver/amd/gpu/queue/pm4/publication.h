// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_PUBLICATION_H_
#define IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_PUBLICATION_H_

#include "iree/hal/driver/amd/gpu/queue/pm4/submission.h"

#ifdef __cplusplus
extern "C" {
#endif

struct iree_hal_amd_gpu_pm4_queue_t;

// Minimum alignment of every independently published argument record. Shaders
// fetch arguments through GPU caches in whole 128-byte granules, and a piece
// without an execution join can still be fetching its granules while a later
// piece's ACQUIRE_MEM runs: the acquire performs cache work without waiting
// for running shaders. A later record sharing such a granule can then be read
// as the bytes it held before the host wrote that record. Records therefore
// own distinct granules, as AQL's IREE_HAL_AMD_GPU_AQL_ARGUMENT_ALIGNMENT and
// libamdf's FRESH_KERNARG_ACQUIRE contract require, and a granule is reused
// only after its previous reader retires. Larger ABI alignments remain
// authoritative. Padding separates reservations but is never written or
// included in the kernel ABI.
enum { IREE_HAL_AMD_GPU_PM4_ARGUMENT_ALIGNMENT = 128 };

// A publication either transfers its admitted ownership or retains a precise
// unmet resource demand. Accepted work transfers to the retirement owner.
typedef enum iree_hal_amd_gpu_pm4_publication_result_e {
  IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED,
  IREE_HAL_AMD_GPU_PM4_PUBLICATION_MORE,
  IREE_HAL_AMD_GPU_PM4_PUBLICATION_CAPACITY,
  IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_ARGUMENTS,
  IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_TRANSFERS,
  IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_SAMPLES,
  IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_VALUES,
  IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_PACKETS,
  IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_SIGNALS,
  IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_PROGRAM,
  IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_SCRATCH,
} iree_hal_amd_gpu_pm4_publication_result_t;

// Borrowed inputs to one dispatch/barrier publication attempt. Existing
// captures and inline API calls use the same packet writer. The writer creates
// retirement ownership only after dependencies, addresses, and capacity permit
// publishing a complete piece.
typedef struct iree_hal_amd_gpu_pm4_dispatch_publication_t {
  // Borrowed argument/launch inputs, valid until this attempt returns.
  const iree_hal_amd_gpu_pm4_dispatch_request_t* dispatch;
  // Admitted dependencies; native readers transfer only on successful capture.
  const iree_hal_amd_gpu_pm4_submission_wait_t* waits;
  // Number of entries in waits, including already-completed dependencies.
  iree_host_size_t wait_count;
  // Number of retained native producer points, including locally joined edges.
  uint32_t native_wait_count;
  // Borrowed output timelines and values, retained before native acceptance.
  iree_hal_semaphore_list_t signals;
  // Prepared payload acquisition boundary.
  iree_hal_amd_gpu_pm4_barrier_t before;
  // Prepared terminal payload release boundary.
  iree_hal_amd_gpu_pm4_barrier_t after;
  // Optional attribution, copied into retirement ownership before emission.
  iree_hal_amd_gpu_profile_operation_t* profile;
} iree_hal_amd_gpu_pm4_dispatch_publication_t;

// Publishes an admitted dispatch or barrier. Inputs remain borrowed until this
// call returns; successful capture transfers them to native retirement.
// Capacity and growth results publish nothing. A non-OK out_status leaves any
// captured submission with the caller for rejection.
iree_hal_amd_gpu_pm4_publication_result_t iree_hal_amd_gpu_pm4_publish_dispatch(
    struct iree_hal_amd_gpu_pm4_queue_t* queue, uint64_t position,
    uint32_t scratch_required,
    const iree_hal_amd_gpu_pm4_dispatch_publication_t* request,
    uint64_t* addresses, iree_hal_amd_gpu_pm4_submission_t** inout_submission,
    iree_status_t* out_status);

// Publish one admitted capture under exclusive publisher ownership. A terminal
// accepted piece transfers its final reference to retirement; MORE retains an
// unpublished suffix. Immediate retirement may free a terminal capture before
// these calls return. Capacity/growth retains it for the queue's next attempt.
iree_hal_amd_gpu_pm4_publication_result_t iree_hal_amd_gpu_pm4_publish_transfer(
    struct iree_hal_amd_gpu_pm4_queue_t* queue,
    iree_hal_amd_gpu_pm4_submission_t* submission, uint64_t position);
iree_hal_amd_gpu_pm4_publication_result_t iree_hal_amd_gpu_pm4_publish_execute(
    struct iree_hal_amd_gpu_pm4_queue_t* queue,
    iree_hal_amd_gpu_pm4_submission_t* submission, uint64_t position);
iree_hal_amd_gpu_pm4_publication_result_t iree_hal_amd_gpu_pm4_publish_control(
    struct iree_hal_amd_gpu_pm4_queue_t* queue,
    iree_hal_amd_gpu_pm4_submission_t* submission, uint64_t position);

// Publishes prepared pool ownership with its own frontier and host outcome.
// The retained local completion covers all native work, or is NULL when the
// queue and waits have already retired. Neither case needs a kernel command.
iree_hal_amd_gpu_pm4_publication_result_t
iree_hal_amd_gpu_pm4_publish_allocation(
    struct iree_hal_amd_gpu_pm4_queue_t* queue,
    iree_hal_amd_gpu_pm4_submission_t* submission, uint64_t position,
    iree_hal_amd_gpu_signal_t* completion);

// Retries exactly the prepared KERNEL piece. BUSY preserves its bytes and
// borrows; rejection rolls back unpublished storage and consumes the capture.
iree_hal_amd_gpu_pm4_publication_result_t iree_hal_amd_gpu_pm4_publish_kernel(
    struct iree_hal_amd_gpu_pm4_queue_t* queue, uint64_t position);

// Restores reservations owned by the one unaccepted KERNEL piece. The caller
// retains its submission and exclusively owns publication.
void iree_hal_amd_gpu_pm4_rollback_kernel(
    struct iree_hal_amd_gpu_pm4_queue_t* queue,
    const iree_hal_amd_gpu_pm4_submission_t* submission);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_PUBLICATION_H_
