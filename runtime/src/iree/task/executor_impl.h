// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TASK_EXECUTOR_IMPL_H_
#define IREE_TASK_EXECUTOR_IMPL_H_

#include <stdio.h>

#include "iree/base/internal/math.h"
#include "iree/base/threading/mutex.h"
#include "iree/task/affinity_set.h"
#include "iree/task/executor.h"
#include "iree/task/process.h"
#include "iree/task/tuning.h"
#include "iree/task/worker.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// A single compute slot in the executor's slot array. Holds a process
// pointer, a count of workers currently engaged with this slot, and a flag
// ensuring the completion callback fires exactly once.
//
// Cache-line aligned to prevent false sharing between slots. Multiple workers
// scan different slots concurrently, each updating active_drainers — without
// per-slot alignment, adjacent slots on the same cache line would thrash each
// other.
//
// Active-drainer claims and their handoff to warm-retainer or release-sentinel
// ownership prevent the release callback (which may free the process) from
// firing while another worker may access it. The completion_claimed flag
// ensures exactly one worker runs the eager completion callback (semaphore
// signaling, dependent activation).
typedef struct iree_alignas(iree_hardware_destructive_interference_size)
    iree_task_compute_slot_t {
  // Drainable process pointer, or 0 until placement is fully published.
  iree_atomic_intptr_t process;

  // Low 32 bits count registered drainers. A negative count denotes the
  // exclusive release sentinel. High 32 bits identify the slot generation.
  // After dropping its last warm reference a worker may access the process
  // again only by claiming that same generation with zero active drainers.
  iree_atomic_int64_t active_drainers;
  // Set to 1 by the first worker to claim completion (via CAS). Ensures
  // the eager completion callback (signaling, dependent activation) runs
  // exactly once. Reset to 0 when the slot is cleared on release.
  iree_atomic_int32_t completion_claimed;
} iree_task_compute_slot_t;

static_assert(sizeof(iree_task_compute_slot_t) <=
                  iree_hardware_destructive_interference_size,
              "compute slots must fit within one cache line");

// Generation increment for the active_drainers tagged counter.
// Adding this to the 64-bit value increments the generation by 1.
#define IREE_TASK_SLOT_GEN_INCREMENT ((int64_t)1 << 32)

// Sentinel value for the count portion of active_drainers, indicating
// that the slot is being released. Workers that see a negative count
// (bit 31 set) bail immediately.
#define IREE_TASK_SLOT_SENTINEL ((int64_t)(uint32_t)INT32_MIN)

struct iree_task_executor_t {
  // Public owners. Workers keep storage alive separately during shutdown.
  iree_atomic_ref_count_t ref_count;
  // Allocator used for the executor and its workers.
  iree_allocator_t allocator;

  // Cold lifetime state, touched only at worker startup and shutdown.
  struct {
    // Workers that have not yet performed their final executor access.
    iree_atomic_int32_t live_worker_count;
    // Set when the last public owner releases from one of this executor's
    // workers. The last exiting worker then reclaims the executor storage.
    iree_atomic_int32_t release_on_exit;
  } shutdown;

  // NUMA node this executor's workers are pinned to, or
  // IREE_NUMA_NODE_ANY if unknown or spanning memory nodes.
  iree_numa_node_id_t numa_node_id;

  // Leaked dynamically allocated name used for tracing calls.
  // This pointer - once allocated - will be valid for the lifetime of the
  // process and can be used for IREE_TRACE plotting/allocation calls.
  IREE_TRACE(const char* trace_name;)

  // Defines how work is selected across queues.
  iree_task_scheduling_mode_t scheduling_mode;

  // Time each worker should spin before parking itself to wait for more work.
  // IREE_DURATION_ZERO is used to disable spinning.
  iree_duration_t worker_spin_ns;

  // Base value added to each executor-local worker index.
  // This allows workers to uniquely identify themselves in multi-executor
  // configurations.
  iree_host_size_t worker_base_index;

  // Specifies how many workers threads there are.
  // For now this number is fixed per executor however if we wanted to enable
  // live join/leave behavior we could change this to a registration mechanism.
  iree_host_size_t worker_count;
  iree_task_worker_t* workers;  // [worker_count]

  //===--------------------------------------------------------------------===//
  // Hot shared state — each on its own cache line
  //===--------------------------------------------------------------------===//
  //
  // Producers and workers share wake demand and enrollment state. Separate
  // cache lines keep updates to one mask from invalidating another mask or
  // the ready-list head.

  // A bitset indicating which workers are likely to be live and usable; all
  // attempts to push work onto a particular worker should check first with this
  // mask. This may change over time either automatically or by user request
  // ("don't use these cores for awhile I'm going to be using them" etc).
  //
  // This mask is just a hint, accessed with memory_order_relaxed. Readers must
  // be OK with getting slightly out-of-date information. The only way to get
  // an authoritative answer to the question "is this worker live" is to
  // atomically query worker->state. This mask is for usage patterns where one
  // needs a cheap (single relaxed atomic op) approximation of all N workers'
  // live state without having to perform N expensive atomic ops.
  iree_alignas(iree_hardware_destructive_interference_size)
      iree_atomic_task_affinity_set_t worker_live_mask;

  // Workers enrolled for a wake. A worker sets its bit before joining the wake
  // epoch and committing sleep. Producers clear a bit atomically to claim that
  // worker, so concurrent submissions cannot assign their wakes to the same
  // idle enrollment. A worker also clears its bit when becoming active.
  //
  // Contention profile: every worker writes this via fetch_or (mark_idle) and
  // fetch_and (mark_active) at sleep transitions; producers claim bits from
  // their snapshots to select wake targets. On its own cache line to avoid
  // invalidating the live mask or immediate_list head pointer.
  iree_alignas(iree_hardware_destructive_interference_size)
      iree_atomic_task_affinity_set_t worker_idle_mask;

  // Desired wake count for the wake tree protocol. Set via fetch_add by
  // schedule_process callers (any thread), claimed via CAS by waking workers.
  //
  // The activating thread first claims available idle workers directly. Demand
  // not satisfied by that snapshot is added here. Active workers claim up to
  // IREE_TASK_WAKE_FANOUT and relay wakes before draining.
  //
  // Concurrent activations (multiple calls to schedule_process) merge
  // naturally: both add to the same counter, and workers claim from the
  // combined pool. The claiming CAS never removes more than is available.
  //
  // On its own cache line because every waking worker CAS-es it during the
  // wake burst, and we don't want that traffic to invalidate the idle mask
  // or immediate list.
  iree_alignas(iree_hardware_destructive_interference_size)
      iree_atomic_int32_t desired_wake;

  // Work-publication epoch shared by producers and workers entering sleep.
  // Producers advance it after publishing work and before claiming idle bits.
  // Workers snapshot it before scanning and join its RMW order after enrolling
  // as idle: they either observe a racing publication or publish their idle
  // enrollment to the next producer. This protects private notification waits
  // even when an earlier producer selected a different, blocked worker.
  iree_atomic_uint64_t wake_epoch;

  // Count of workers currently marked idle. Maintained by mark_active
  // (fetch_sub) and mark_idle (fetch_add). Used for tracing the idle
  // percentage without needing to popcount the multi-word idle mask.
  // Shares the wake publication cache line. An enrollment claimed by a
  // producer remains counted until the worker actually becomes active.
  iree_atomic_int32_t worker_idle_count;

  //===--------------------------------------------------------------------===//
  // Process scheduling
  //===--------------------------------------------------------------------===//

  // Shared ready list for serial processes (queue management, host
  // callbacks, retire/signal). Empty pops only read the atomic head; mutations
  // serialize through the list's mutex.
  //
  // Multiple producers (any thread that calls schedule_process) push
  // concurrently. Workers interleave ready-list draining with compute passes
  // and drain each popped process to completion or sleep.
  iree_alignas(iree_hardware_destructive_interference_size)
      iree_task_process_slist_t immediate_list;

  // Cooperative processes scanned round-robin between immediate jobs.
  iree_task_compute_slot_t compute_slots[IREE_TASK_EXECUTOR_MAX_COMPUTE_SLOTS];

  // Bit i is set when compute_slots[i] is reset and available for placement.
  // A nonzero mask guarantees there are no processes waiting for a slot.
  iree_atomic_uint32_t available_compute_slots;
  // Serializes adding a waiter with returning the first available slot.
  iree_slim_mutex_t compute_overflow_mutex;
  // Runnable processes awaiting placement, linked by slist_next under the
  // mutex.
  iree_task_process_t* compute_overflow_head;
};

// Drops a worker's storage lifetime claim after its final executor access.
// May destroy the executor. The caller must not access any worker or executor
// storage after this call.
void iree_task_executor_worker_exit(iree_task_executor_t* executor);

// Takes scheduling ownership of |process| and wakes workers upon placement.
void iree_task_executor_place_in_compute_slot(iree_task_executor_t* executor,
                                              iree_task_process_t* process);

// Returns a fully reset slot, handing it directly to a waiter if present.
void iree_task_executor_return_compute_slot(iree_task_executor_t* executor,
                                            iree_task_compute_slot_t* slot);

// Dumps the wake/sleep state of all workers and compute slots to |file|.
// Diagnostic function for debugging lost wake bugs. Reads all state with
// relaxed ordering (snapshot, not a consistent view).
void iree_task_executor_dump_wake_state(iree_task_executor_t* executor,
                                        FILE* file);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_TASK_EXECUTOR_IMPL_H_
