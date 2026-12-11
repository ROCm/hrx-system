// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_KMQ_STORAGE_H_
#define IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_KMQ_STORAGE_H_

#include "iree/base/internal/atomics.h"
#include "iree/hal/driver/amd/fabric/memory.h"
#include "iree/hal/driver/amd/gpu/context.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/ring.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Finite executable command storage borrowed by native KERNEL submissions.
// The exclusive publisher owns preparation and acceptance. The completion
// worker observes accepted points only after the enclosing queue publishes its
// count, and returns credit only after checked native retirement. This owner
// is allocated only for KERNEL publication; USER queues pay no point-array
// cost.
typedef struct iree_hal_amd_gpu_pm4_kmq_storage_t {
  // Borrowed native device and API tables, live through native removal.
  iree_hal_amd_gpu_context_t* context;
  // Allocator owning this structure and its trailing native-point array.
  iree_allocator_t host_allocator;
  // Owned queue, consumed on native removal except an API BUSY rejection.
  amdf_kernel_queue_t* queue;
  // Owned executable bytes and coherent host producer mapping.
  iree_hal_amd_fabric_memory_t memory;
  // Native release descriptor retained with storage through final cleanup.
  iree_hal_amd_gpu_memory_release_t release;
  // Native command byte zero, used by resident-program continuations.
  uint64_t address;
  // Optional native progress word borrowed until the observer joins.
  const iree_atomic_int64_t* progress;
  // A one-shot native device-loss wake is armed against the progress word.
  bool device_loss_notification_armed;
  // Native points indexed by publication slot. Zero denotes a logical
  // operation with no command or device-written retirement record.
  uint64_t* points;
  // Power-of-two point-array capacity minus one.
  uint32_t capacity_mask;
  // Result of the cold optional WDDM queue-information query.
  amdf_status_t wddm_info_status;
  // Immutable WDDM queue facts when wddm_info_status is successful.
  amdf_gpu_wddm_kernel_queue_info_t wddm_info;
  // Sticky failed native inactivation or queue removal.
  amdf_status_t removal_status;
  // Native execution has stopped without consuming this library queue owner.
  bool inactivated;
  // Prepared immutable command that has not yet been accepted. A zero length
  // means no prepared publication. BUSY retains the complete byte range. The
  // publisher's mutable state stays separate from the completion observer.
  iree_alignas(iree_hardware_destructive_interference_size)
      amdf_gpu_kernel_command_t pending;
  // Reservation positions restored if native publication rejects this piece.
  struct {
    // Command cursor before preparing the pending piece, including wrap.
    uint64_t words;
    // Exact generation borrowed by the pending piece, or NULL without bytes.
    // Transfer pieces checkpoint their independent payload cursor in the
    // existing retirement slot, outside this command/argument cache line.
    struct iree_hal_amd_gpu_byte_storage_t* storage;
    // Borrowed generation's byte cursor before preparing the pending piece.
    uint64_t bytes;
  } rollback;
  // Last accepted native point. The publisher updates it after native
  // acceptance; terminal observation and joined cleanup may read it.
  iree_atomic_int64_t last_submission;
  // Point armed by the single completion observer, or zero before any arm.
  // Wake enrollment never invalidates the publisher's command/cursor state.
  iree_alignas(iree_hardware_destructive_interference_size) uint64_t
      armed_submission;
  // Idle observer requests one host wake from the next successful publisher.
  iree_atomic_int32_t wake_required;
} iree_hal_amd_gpu_pm4_kmq_storage_t;

static_assert(offsetof(iree_hal_amd_gpu_pm4_kmq_storage_t, armed_submission) -
                      offsetof(iree_hal_amd_gpu_pm4_kmq_storage_t, pending) ==
                  iree_hardware_destructive_interference_size,
              "native command cursors occupy one publisher cache line");

// Allocates a partial owner before acquiring native resources. The caller
// always frees a non-NULL output, including after failed preparation. Failure
// never publishes out_ring. All capacities and family facts are already
// admitted by the enclosing PM4 queue. Runs only on its cold constructor.
iree_status_t iree_hal_amd_gpu_pm4_kmq_storage_allocate(
    iree_hal_amd_gpu_context_t* context, uint32_t family_ordinal,
    uint64_t command_capacity, uint32_t submission_capacity,
    const iree_hal_amd_fabric_memory_options_t* memory_options,
    iree_allocator_t host_allocator,
    iree_hal_amd_gpu_pm4_kmq_storage_t** out_storage,
    iree_hal_amd_gpu_pm4_ring_t* out_ring);

// Attempts the already-prepared piece. Success records its opaque native point
// in position's slot and clears pending. Any failure leaves pending unchanged
// and grants no native borrow; the caller retains or rolls back its
// reservation.
amdf_status_t iree_hal_amd_gpu_pm4_kmq_storage_submit(
    iree_hal_amd_gpu_pm4_kmq_storage_t* storage, uint64_t position);

// Refreshes checked native retirement once, preserving terminal native errors.
// out_retired_available distinguishes a returned terminal snapshot from a
// failure of the query operation itself. Completion readiness in PM4 memory
// never substitutes for this native join.
amdf_status_t iree_hal_amd_gpu_pm4_kmq_storage_refresh(
    iree_hal_amd_gpu_pm4_kmq_storage_t* storage, uint64_t* out_retired,
    bool* out_retired_available);

// Arms the oldest unchecked native point on the device's shared wake. GPU
// KERNEL notifications are fence notifications, independent of PM4 markers.
// Repeated observations of the same pending point do not add native waiters.
amdf_status_t iree_hal_amd_gpu_pm4_kmq_storage_arm(
    iree_hal_amd_gpu_pm4_kmq_storage_t* storage, uint64_t submission);

// True only when the cold device-loss arm has observed its terminal native
// fence sentinel. This cacheable load neither refreshes status nor infers
// retirement.
bool iree_hal_amd_gpu_pm4_kmq_storage_device_loss_notified(
    const iree_hal_amd_gpu_pm4_kmq_storage_t* storage);

// Stops native execution while command backing and the library queue stay
// owned. The caller exclusively owns publication and has joined observers.
// Failure preserves backing and is sticky: removal is never blindly retried.
amdf_status_t iree_hal_amd_gpu_pm4_kmq_storage_inactivate(
    iree_hal_amd_gpu_pm4_kmq_storage_t* storage);

// Joins the last accepted point and removes the native queue before releasing
// its executable backing. All publishers and observers have already joined.
// Success transfers storage to asynchronous native release; failure preserves
// it and every unproven native use. NULL is an empty owner. Only cold teardown
// may call this after execution and all host queue accesses have joined.
// Successful inactivation replaces the accepted-point join on terminal failure.
amdf_status_t iree_hal_amd_gpu_pm4_kmq_storage_free(
    iree_hal_amd_gpu_pm4_kmq_storage_t* storage);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_KMQ_STORAGE_H_
