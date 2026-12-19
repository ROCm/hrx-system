// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_QUEUE_MEMBERSHIP_H_
#define IREE_HAL_DRIVER_AMD_GPU_QUEUE_MEMBERSHIP_H_

#include "iree/hal/driver/amd/gpu/completion.h"
#include "iree/hal/driver/amd/gpu/failure.h"
#include "iree/hal/driver/amd/gpu/profile.h"
#include "iree/hal/driver/amd/gpu/queue/backing.h"
#include "iree/hal/driver/amd/gpu/queue/program.h"
#include "iree/hal/driver/amd/gpu/tsan.h"

#ifdef __cplusplus
extern "C" {
#endif

// Protocol lifetime operations. Submission and retirement remain in the
// concrete queue; no operation passes through this table on the execution path.
typedef struct iree_hal_amd_gpu_queue_lifecycle_t {
  // Closes acceptance while preserving accepted dependencies and work.
  void (*close)(iree_hal_queue_t* queue);
  // Reads the concrete queue's admission bit even before release is handed off.
  bool (*is_closed)(iree_hal_queue_t* queue);
  // Proves every accepted native/host owner has retired.
  bool (*is_idle)(iree_hal_queue_t* queue);
  // Joins CPU borrowers without certifying native capture retirement.
  bool (*is_host_idle)(iree_hal_queue_t* queue);
  // Joins the publisher and stops native access without releasing captures.
  bool (*try_inactivate)(iree_hal_queue_t* queue, amdf_status_t* out_status);
  // Releases failed issued captures only after every native owner stopped.
  bool (*retire_failed)(iree_hal_queue_t* queue, iree_status_code_t code);
  // Joins native consumption and destroys queue-specific backing.
  amdf_status_t (*shutdown)(iree_hal_queue_t* queue);
  // Returns unused backing without blocking publication.
  void (*trim)(iree_hal_queue_t* queue);
  // Cold native scratch detachment, or NULL without firmware-managed scratch.
  amdf_status_t (*trim_scratch)(iree_hal_queue_t* queue);
  // Configures capture after retirement. False leaves it unchanged while
  // another publisher owns the queue. True supplies the configuration result.
  bool (*try_set_profile)(iree_hal_queue_t* queue,
                          iree_hal_amd_gpu_profile_t* profile,
                          iree_status_t* out_status);
  // Wakes admission after the device latches a shader failure.
  void (*notify_failure)(iree_hal_queue_t* queue);
  // Borrows a device-registered axis until queue destruction.
  void (*assign_frontier)(iree_hal_queue_t* queue,
                          iree_async_frontier_tracker_t* tracker,
                          iree_async_axis_t axis);
  // Widens host dependency metadata under the exact publisher.
  iree_status_t (*reserve_frontiers)(iree_hal_queue_t* queue, uint32_t count,
                                     iree_notification_t* notification);
  // Final release closes the queue before calling the installed owner.
  // Clearing the callback permits destruction after native teardown.
  void (*set_release)(iree_hal_queue_t* queue, void (*release)(void*),
                      void* user_data);
  // Completed coordinate after the accepted-work join.
  uint64_t (*completed_epoch)(iree_hal_queue_t* queue);
  // Borrows this queue's exact publication callback.
  iree_hal_amd_gpu_publication_source_t (*publication_source)(
      iree_hal_queue_t* queue);
  // Borrows this queue's exact retirement callback.
  iree_hal_amd_gpu_completion_source_t (*completion_source)(
      iree_hal_queue_t* queue);
} iree_hal_amd_gpu_queue_lifecycle_t;

typedef struct iree_hal_amd_gpu_queue_slot_t iree_hal_amd_gpu_queue_slot_t;
typedef struct iree_hal_amd_gpu_queue_sources_t
    iree_hal_amd_gpu_queue_sources_t;
typedef struct iree_hal_amd_gpu_queue_family_t iree_hal_amd_gpu_queue_family_t;

// One cold construction request. Coordinates and backing belong to the device
// and survive queue replacement; the returned queue borrows them without
// retaining the device. Native allocations execute on the acquiring caller.
typedef iree_status_t (*iree_hal_amd_gpu_queue_create_fn_t)(
    const iree_hal_amd_gpu_queue_family_t* family, uint32_t ordinal,
    uint32_t source_ordinal, uint32_t frontier_count, uint64_t initial_epoch,
    iree_hal_amd_gpu_signal_cache_t* signals,
    const iree_hal_queue_params_t* params, iree_hal_queue_t** out_queue);

// Device-owned family identity and native ownership contract. Every queue
// borrows this same identity through final native removal. Construction and
// cold membership operations use the family; execution stays protocol-local.
struct iree_hal_amd_gpu_queue_family_t {
  // Public identity, first so a queue's existing family pointer selects it.
  iree_hal_queue_family_t base;
  // Exact native protocol's lifetime operations.
  const iree_hal_amd_gpu_queue_lifecycle_t* lifecycle;
  // Native constructor consuming this family's placement policies.
  iree_hal_amd_gpu_queue_create_fn_t create;
  // Borrowed construction owner, live through device cleanup.
  void* user_data;
  // Every provisioned or non-vacant dynamic queue generation consuming this
  // family's simultaneous-live limit. Protected by the parent membership's
  // slots_mutex after the family is published.
  uint32_t live_queue_count;
};

// Device-owned cold queue membership. Native vector coordinates are reused only
// within their original family after completion-owned removal proves idleness.
// Their monotonically continuing epochs preserve old signal readers and
// resident-program reuse proofs. All arrays grow on acquisition; release uses
// already-secured source-table scratch. No steady-state submission or
// retirement traverses this registry or locks it.
typedef struct iree_hal_amd_gpu_queue_membership_t {
  // Borrowed native owner and diagnostic sink, live through final cleanup.
  iree_hal_amd_gpu_context_t* context;
  // Allocator for stable slots and cold source-table storage.
  iree_allocator_t host_allocator;
  // Borrowed existing workers; membership creates no threads.
  iree_hal_amd_gpu_publication_t* publication;
  // Borrowed sole retirement owner and source-lifetime handoff.
  iree_hal_amd_gpu_completion_t* completion;
  // Borrowed first-fault deadline and host ownership notification.
  iree_hal_amd_gpu_failure_t* failure;
  // Number of family-owned recording registries sharing publisher coordinates.
  uint32_t program_pool_count;
  // Borrowed immutable array of resident recording registries.
  iree_hal_amd_gpu_program_pool_t* const* program_pools;
  // Fixed device-owned provisioned queue count.
  uint32_t provisioned_count;
  // Number of allocated dynamic coordinates, including currently vacant slots.
  uint32_t slot_count;
  // Borrowed immutable provisioned queue array, populated during construction.
  iree_hal_queue_t** provisioned;
  // Serializes coordinate/source installation and frontier reservation.
  // Metadata preparation, frontier growth, and native lifetime run outside it.
  iree_slim_mutex_t mutex;
  // Protects stable slot ownership and lifecycle borrows. Never held across
  // native work, trim/terminal callouts, or borrower joins.
  iree_slim_mutex_t slots_mutex;
  // Stable slots retained until final device cleanup, newest first.
  iree_hal_amd_gpu_queue_slot_t* slots;
  // Sole native cooperative admission, protected by slots_mutex. Outlives
  // eviction from the device cache until native destruction succeeds.
  iree_hal_amd_gpu_queue_slot_t* cooperative_slot;
  // Geometric dependency-vector growth, protected by mutex. Only acquisitions
  // needing unfinished coordinates wait; existing coordinates remain usable.
  struct {
    // Extent installed in every live queue and resident recording.
    uint32_t count;
    // One serialized expansion target, or zero when no caller is growing it.
    uint32_t pending_count;
  } frontiers;
  // Caller-owned metadata preparation; only installation needs exclusion.
  struct {
    // Source-table capacity being prepared, or zero; protected by mutex.
    uint32_t source_capacity;
    // Admitted slot allocations not yet linked. Mutation holds both mutexes;
    // terminal traversal reads this under slots_mutex.
    uint32_t slot_count;
  } pending_allocations;
  // Predicate notification for metadata growth and retirement ownership
  // changes.
  iree_notification_t notification;
  // Released queues awaiting completion-owned retirement. Final release
  // publishes with release ordering; the permanent completion source acquires.
  iree_atomic_int32_t draining_count;
  // Prepared active/spare tables; spare storage makes release allocation-free.
  iree_hal_amd_gpu_queue_sources_t* sources;
  // Borrowed active capture, protected by mutex and installed before exposure.
  iree_hal_amd_gpu_profile_t* profile;
  // Optional queue-local shader state, borrowed from the parent device.
  iree_hal_amd_gpu_tsan_registry_t* tsan;
  // Allocation and mapping publishers following provisioned queue sources.
  iree_hal_amd_gpu_publication_source_t publication_tail[2];
  // Optional diagnostic consumer, first in the terminal notification round.
  iree_hal_amd_gpu_completion_source_t feedback_source;
  // Final producer-idle check after queue retirement.
  iree_hal_amd_gpu_completion_source_t shutdown_source;
  // Device-owned group namespace, retained once for all allocated coordinates.
  struct {
    // Retained tracker, or NULL outside a group.
    iree_async_frontier_tracker_t* tracker;
    // Group-assigned device axis with zero queue-index bits.
    iree_async_axis_t base_axis;
    // Successfully registered contiguous coordinate count.
    uint32_t count;
  } frontier;
  // Terminal ownership result, distinct from the failed execution result.
  struct {
    // Release-publishes the cleanup attempt's result, including failure.
    iree_atomic_int32_t completed;
    // Native cleanup outcome; failure preserves the entire remaining graph.
    amdf_status_t status;
  } terminal;
} iree_hal_amd_gpu_queue_membership_t;

void iree_hal_amd_gpu_queue_membership_initialize(
    iree_hal_amd_gpu_queue_membership_t* membership);

// Fills the initial or replacement worker tables in device-lifecycle order.
// Returns the populated completion count. The caller owns empty table storage
// for every installed queue and device callback and excludes membership edits.
uint32_t iree_hal_amd_gpu_queue_membership_write_sources(
    iree_hal_amd_gpu_queue_membership_t* membership,
    iree_hal_amd_gpu_publication_source_t* publication,
    iree_hal_amd_gpu_completion_source_t* completion);

// Releases vacant coordinate storage after both workers and every lifecycle
// borrower have joined. Returns false if any acquired queue generation or
// pending constructor still owns membership state.
bool iree_hal_amd_gpu_queue_membership_deinitialize(
    iree_hal_amd_gpu_queue_membership_t* membership);

// True when no acquired queue remains; provisioned queues are owned separately.
bool iree_hal_amd_gpu_queue_membership_is_empty(
    iree_hal_amd_gpu_queue_membership_t* membership);

// Rejects final device release when a constructor or application still owns an
// acquired queue. Otherwise joins healthy completion-owned queue retirement.
// A failed completion owner is joined by the device before terminal cleanup.
bool iree_hal_amd_gpu_queue_membership_prepare_device_release(
    iree_hal_amd_gpu_queue_membership_t* membership);

// Finishes released queues after the completion worker has joined. This is
// normally empty; it owns releases arriving after successful terminal failure
// cleanup. Returns false when native ownership remains deliberately preserved.
bool iree_hal_amd_gpu_queue_membership_finish_device_release(
    iree_hal_amd_gpu_queue_membership_t* membership);

// The device cache serializes cooperative construction. It only asks
// membership for a replacement after evicting its last idle reference.
iree_status_t iree_hal_amd_gpu_queue_membership_acquire(
    iree_hal_amd_gpu_queue_membership_t* membership,
    iree_hal_amd_gpu_queue_family_t* family,
    const iree_hal_queue_params_t* params, iree_hal_queue_t** out_queue);

// Acquires after any already-released queue generations that currently hold
// the family limit or cooperative admission retire. Live queues produce exact
// resource exhaustion instead of making this call wait for another owner.
iree_status_t iree_hal_amd_gpu_queue_membership_acquire_after_retiring_capacity(
    iree_hal_amd_gpu_queue_membership_t* membership,
    iree_hal_amd_gpu_queue_family_t* family,
    const iree_hal_queue_params_t* params, iree_hal_queue_t** out_queue);

// Assigns or clears the group namespace before public work. Registration is
// transactional; the device retires axes only at namespace teardown, so a
// released queue's completed epochs remain queryable after slot reuse.
iree_status_t iree_hal_amd_gpu_queue_membership_assign_frontier(
    iree_hal_amd_gpu_queue_membership_t* membership,
    iree_async_frontier_tracker_t* tracker, iree_async_axis_t base_axis);

// Wakes acquired queues that can still own accepted work, including after
// final public release. The device notifies provisioned queues separately.
void iree_hal_amd_gpu_queue_membership_notify_failure(
    iree_hal_amd_gpu_queue_membership_t* membership);

// Completion's terminal owner visits every provisioned/acquired queue after
// healthy observers are excluded. False means a CPU publisher, constructor, or
// callback tail still owns state. True supplies the phase's native result.
// CLOSING closes admission and cancels deferred waits; INACTIVATING stops
// native access; RETIRING releases failed captures; JOINING checks CPU callback
// tails. All native queues (including non-compute owners) must stop before
// RETIRING.
bool iree_hal_amd_gpu_queue_membership_try_failure(
    iree_hal_amd_gpu_queue_membership_t* membership,
    iree_hal_amd_gpu_failure_phase_t phase, iree_status_code_t code,
    amdf_status_t* out_status);

// Retires released queues covered by the terminal proof and publishes the
// terminal lifetime result to the final device owner.
void iree_hal_amd_gpu_queue_membership_finish_failure(
    iree_hal_amd_gpu_queue_membership_t* membership, amdf_status_t status);
// Trims provisioned and acquired queues, including idle native scratch. Native
// detachment runs on the calling thread; ready publication remains independent.
amdf_status_t iree_hal_amd_gpu_queue_membership_trim(
    iree_hal_amd_gpu_queue_membership_t* membership);

// Begins/ends capture across open queues. The public caller serializes
// acquisition, release, and submission with these transitions. Queues
// acquired during a session inherit it. End and failed begin also join the
// last producer on a released queue without reconfiguring it.
iree_status_t iree_hal_amd_gpu_queue_membership_set_profile(
    iree_hal_amd_gpu_queue_membership_t* membership,
    iree_hal_amd_gpu_profile_t* profile);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVER_AMD_GPU_QUEUE_MEMBERSHIP_H_
