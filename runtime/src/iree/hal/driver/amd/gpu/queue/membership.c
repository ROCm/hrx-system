// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/membership.h"

#include "iree/async/frontier_tracker.h"
#include "iree/base/threading/thread.h"
#include "iree/hal/driver/amd/gpu/queue/family_spec.h"
#include "iree/hal/driver/amd/status.h"

static const iree_hal_amd_gpu_queue_lifecycle_t*
iree_hal_amd_gpu_queue_lifecycle(const iree_hal_queue_t* queue) {
  const iree_hal_amd_gpu_queue_family_t* family =
      (const void*)queue->queue_family;
  return family->lifecycle;
}

typedef enum iree_hal_amd_gpu_queue_slot_state_e {
  IREE_HAL_AMD_GPU_QUEUE_SLOT_VACANT = 0,
  IREE_HAL_AMD_GPU_QUEUE_SLOT_CONSTRUCTING,
  IREE_HAL_AMD_GPU_QUEUE_SLOT_LIVE,
  IREE_HAL_AMD_GPU_QUEUE_SLOT_DRAINING,
  IREE_HAL_AMD_GPU_QUEUE_SLOT_QUIESCING,
  IREE_HAL_AMD_GPU_QUEUE_SLOT_REMOVING,
  IREE_HAL_AMD_GPU_QUEUE_SLOT_PRESERVED,
} iree_hal_amd_gpu_queue_slot_state_t;

struct iree_hal_amd_gpu_queue_slot_t {
  // Device-owned membership outliving native signal readers.
  iree_hal_amd_gpu_queue_membership_t* membership;
  // Exact family whose native signal backing survives coordinate reuse.
  iree_hal_amd_gpu_queue_family_t* family;
  // Older stable coordinate; the link never changes after installation.
  iree_hal_amd_gpu_queue_slot_t* next;
  // Borrowed queue; construction publishes this before worker installation.
  // New operations borrow only open LIVE generations. Closing leaves the
  // accepted generation installed until its work and borrowers retire.
  iree_hal_queue_t* queue;
  // Native causal coordinate; source indices additionally skip device services.
  uint32_t ordinal;
  // Native ownership phase. Mutation requires both membership mutexes;
  // lifecycle traversal reads it under slots_mutex alone.
  iree_hal_amd_gpu_queue_slot_state_t state;
  // Completed epoch continued by the next queue using this coordinate.
  uint64_t epoch;
  // Lifecycle operations borrowing queue/cache state under slots_mutex.
  // Ordinary submission and retirement never touch this count.
  uint32_t borrowers;
  // Failure notifications that may invalidate an unlocked idle observation.
  uint32_t failure_notifications;
  // This generation may still write to the device profile. Protected by
  // slots_mutex and cleared at idle even if native removal takes longer.
  bool profiled;
  // Native cell ownership survives the producer and its callback records.
  iree_hal_amd_gpu_signal_cache_t signals;
};

// All families share coordinates, but only dispatch queues can use an
// instrumented image or its shadow.
static iree_hal_amd_gpu_tsan_registry_t* iree_hal_amd_gpu_queue_slot_tsan(
    const iree_hal_amd_gpu_queue_slot_t* slot) {
  if (slot->membership->tsan &&
      iree_any_bit_set(slot->family->base.spec->role_flags,
                       IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH)) {
    return slot->membership->tsan;
  }
  return NULL;
}

// Final release closes the protocol before transferring the slot to DRAINING.
// Checking its bit under slots_mutex orders a new borrow against both steps:
// a borrow admitted before close must return before removal can claim idle.
static iree_hal_queue_t* iree_hal_amd_gpu_queue_slot_borrow_locked(
    iree_hal_amd_gpu_queue_slot_t* slot) {
  if (slot->state != IREE_HAL_AMD_GPU_QUEUE_SLOT_LIVE ||
      !amdf_status_is_ok(iree_hal_amd_gpu_completion_query_status(
          slot->membership->completion)) ||
      slot->family->lifecycle->is_closed(slot->queue)) {
    return NULL;
  }
  ++slot->borrowers;
  return slot->queue;
}

static bool iree_hal_amd_gpu_queue_slot_is_unborrowed(void* user_data) {
  iree_hal_amd_gpu_queue_slot_t* slot = user_data;
  iree_slim_mutex_lock(&slot->membership->slots_mutex);
  const bool idle = slot->borrowers == 0;
  iree_slim_mutex_unlock(&slot->membership->slots_mutex);
  return idle;
}

static void iree_hal_amd_gpu_queue_slot_return(
    iree_hal_amd_gpu_queue_slot_t* slot) {
  iree_hal_amd_gpu_queue_membership_t* membership = slot->membership;
  iree_slim_mutex_lock(&membership->slots_mutex);
  const bool idle = --slot->borrowers == 0;
  const bool retiring =
      idle && (slot->state == IREE_HAL_AMD_GPU_QUEUE_SLOT_DRAINING ||
               slot->state == IREE_HAL_AMD_GPU_QUEUE_SLOT_QUIESCING);
  iree_slim_mutex_unlock(&membership->slots_mutex);
  if (!idle) {
    return;
  }
  iree_notification_post(&membership->notification, IREE_ALL_WAITERS);
  const bool healthy = amdf_status_is_ok(
      iree_hal_amd_gpu_completion_query_status(membership->completion));
  if (retiring && healthy) {
    const amdf_status_t status =
        iree_hal_amd_gpu_context_signal(membership->context);
    if (!amdf_status_is_ok(status)) {
      iree_hal_amd_gpu_context_fail_execution(
          membership->context, status,
          "GPU released queue borrower retirement wake");
    }
  } else if (!healthy) {
    iree_hal_amd_gpu_context_wake_failure(membership->context);
  }
}

struct iree_hal_amd_gpu_queue_sources_t {
  // Extent of each table, including the permanent release owner.
  uint32_t capacity;
  // Table currently borrowed by the workers; the other is cold scratch.
  uint32_t active;
  // Publication tables with stable source indices and vacant NULL callbacks.
  iree_hal_amd_gpu_publication_source_t* publication[2];
  // Dense retirement tables; callback order puts feedback after native work.
  iree_hal_amd_gpu_completion_source_t* completion[2];
};

void iree_hal_amd_gpu_queue_membership_initialize(
    iree_hal_amd_gpu_queue_membership_t* membership) {
  membership->frontiers.count = membership->provisioned_count;
  iree_atomic_store(&membership->draining_count, 0, iree_memory_order_relaxed);
  iree_slim_mutex_initialize(&membership->mutex);
  iree_slim_mutex_initialize(&membership->slots_mutex);
  iree_notification_initialize(&membership->notification);
}

static void iree_hal_amd_gpu_queue_membership_clear_frontier(
    iree_hal_amd_gpu_queue_membership_t* membership) {
  if (!membership->frontier.tracker) {
    return;
  }
  for (uint32_t i = 0; i < membership->frontier.count; ++i) {
    iree_async_frontier_tracker_retire_axis(
        membership->frontier.tracker,
        membership->frontier.base_axis | ((uint64_t)i << 24),
        iree_status_from_code(IREE_STATUS_CANCELLED));
  }
  iree_async_frontier_tracker_release(membership->frontier.tracker);
  memset(&membership->frontier, 0, sizeof(membership->frontier));
}

bool iree_hal_amd_gpu_queue_membership_is_empty(
    iree_hal_amd_gpu_queue_membership_t* membership) {
  iree_slim_mutex_lock(&membership->slots_mutex);
  bool empty = membership->pending_allocations.slot_count == 0;
  for (iree_hal_amd_gpu_queue_slot_t* slot = membership->slots; slot;
       slot = slot->next) {
    if (slot->state != IREE_HAL_AMD_GPU_QUEUE_SLOT_VACANT || slot->borrowers) {
      empty = false;
      break;
    }
  }
  iree_slim_mutex_unlock(&membership->slots_mutex);
  return empty;
}

typedef enum iree_hal_amd_gpu_queue_device_release_state_e {
  IREE_HAL_AMD_GPU_QUEUE_DEVICE_RELEASE_READY = 0,
  IREE_HAL_AMD_GPU_QUEUE_DEVICE_RELEASE_RETIRING,
  IREE_HAL_AMD_GPU_QUEUE_DEVICE_RELEASE_HANDOFF,
  IREE_HAL_AMD_GPU_QUEUE_DEVICE_RELEASE_EXTERNAL,
} iree_hal_amd_gpu_queue_device_release_state_t;

static iree_hal_amd_gpu_queue_device_release_state_t
iree_hal_amd_gpu_queue_membership_device_release_state(
    iree_hal_amd_gpu_queue_membership_t* membership) {
  iree_slim_mutex_lock(&membership->slots_mutex);
  iree_hal_amd_gpu_queue_device_release_state_t state =
      membership->pending_allocations.slot_count
          ? IREE_HAL_AMD_GPU_QUEUE_DEVICE_RELEASE_EXTERNAL
          : IREE_HAL_AMD_GPU_QUEUE_DEVICE_RELEASE_READY;
  for (iree_hal_amd_gpu_queue_slot_t* slot = membership->slots;
       slot && state != IREE_HAL_AMD_GPU_QUEUE_DEVICE_RELEASE_EXTERNAL;
       slot = slot->next) {
    switch (slot->state) {
      case IREE_HAL_AMD_GPU_QUEUE_SLOT_CONSTRUCTING:
        state = IREE_HAL_AMD_GPU_QUEUE_DEVICE_RELEASE_EXTERNAL;
        break;
      case IREE_HAL_AMD_GPU_QUEUE_SLOT_LIVE:
        state = iree_atomic_ref_count_load(&slot->queue->resource.ref_count)
                    ? IREE_HAL_AMD_GPU_QUEUE_DEVICE_RELEASE_EXTERNAL
                    : IREE_HAL_AMD_GPU_QUEUE_DEVICE_RELEASE_HANDOFF;
        break;
      case IREE_HAL_AMD_GPU_QUEUE_SLOT_DRAINING:
      case IREE_HAL_AMD_GPU_QUEUE_SLOT_QUIESCING:
      case IREE_HAL_AMD_GPU_QUEUE_SLOT_REMOVING:
        if (state < IREE_HAL_AMD_GPU_QUEUE_DEVICE_RELEASE_RETIRING) {
          state = IREE_HAL_AMD_GPU_QUEUE_DEVICE_RELEASE_RETIRING;
        }
        break;
      case IREE_HAL_AMD_GPU_QUEUE_SLOT_VACANT:
        if (slot->borrowers &&
            state < IREE_HAL_AMD_GPU_QUEUE_DEVICE_RELEASE_RETIRING) {
          state = IREE_HAL_AMD_GPU_QUEUE_DEVICE_RELEASE_RETIRING;
        }
        break;
      case IREE_HAL_AMD_GPU_QUEUE_SLOT_PRESERVED:
        break;
    }
  }
  iree_slim_mutex_unlock(&membership->slots_mutex);
  return state;
}

static bool iree_hal_amd_gpu_queue_membership_device_release_ready(
    void* user_data) {
  iree_hal_amd_gpu_queue_membership_t* membership = user_data;
  const iree_hal_amd_gpu_queue_device_release_state_t state =
      iree_hal_amd_gpu_queue_membership_device_release_state(membership);
  if (state == IREE_HAL_AMD_GPU_QUEUE_DEVICE_RELEASE_HANDOFF) {
    return false;
  }
  return state != IREE_HAL_AMD_GPU_QUEUE_DEVICE_RELEASE_RETIRING ||
         !amdf_status_is_ok(
             iree_hal_amd_gpu_completion_query_status(membership->completion));
}

bool iree_hal_amd_gpu_queue_membership_prepare_device_release(
    iree_hal_amd_gpu_queue_membership_t* membership) {
  iree_notification_await(
      &membership->notification,
      iree_hal_amd_gpu_queue_membership_device_release_ready, membership,
      iree_infinite_timeout());
  return iree_hal_amd_gpu_queue_membership_device_release_state(membership) !=
         IREE_HAL_AMD_GPU_QUEUE_DEVICE_RELEASE_EXTERNAL;
}

bool iree_hal_amd_gpu_queue_membership_deinitialize(
    iree_hal_amd_gpu_queue_membership_t* membership) {
  if (!iree_hal_amd_gpu_queue_membership_is_empty(membership)) {
    return false;
  }
  while (membership->slots) {
    iree_hal_amd_gpu_queue_slot_t* slot = membership->slots;
    membership->slots = slot->next;
    iree_hal_amd_gpu_signal_cache_deinitialize(membership->context,
                                               &slot->signals);
    iree_allocator_free_aligned(membership->host_allocator, slot);
  }
  iree_hal_amd_gpu_queue_membership_clear_frontier(membership);
  iree_allocator_free(membership->host_allocator, membership->sources);
  iree_notification_deinitialize(&membership->notification);
  iree_slim_mutex_deinitialize(&membership->slots_mutex);
  iree_slim_mutex_deinitialize(&membership->mutex);
  return true;
}

static bool iree_hal_amd_gpu_queue_membership_retire_released(
    void* user_data, amdf_status_t status,
    iree_hal_amd_gpu_completion_scope_t* scope,
    iree_hal_amd_gpu_completion_wait_t* out_wait,
    iree_hal_amd_gpu_completion_copy_t* out_copy);

static void iree_hal_amd_gpu_queue_membership_source_joined(void* user_data) {
  iree_hal_amd_gpu_queue_membership_t* membership = user_data;
  if (!iree_atomic_load(&membership->draining_count,
                        iree_memory_order_acquire) ||
      !amdf_status_is_ok(
          iree_hal_amd_gpu_completion_query_status(membership->completion))) {
    return;
  }
  const amdf_status_t status =
      iree_hal_amd_gpu_context_signal(membership->context);
  if (!amdf_status_is_ok(status)) {
    iree_hal_amd_gpu_context_fail_execution(membership->context, status,
                                            "GPU queue source join wake");
  }
}

uint32_t iree_hal_amd_gpu_queue_membership_write_sources(
    iree_hal_amd_gpu_queue_membership_t* membership,
    iree_hal_amd_gpu_publication_source_t* publication,
    iree_hal_amd_gpu_completion_source_t* completion) {
  // A terminal broadcast starts at source zero. Deliver ready diagnostics
  // before any queue can fail issued work and wake its application waiters.
  uint32_t completion_count = 0;
  if (membership->feedback_source.fn) {
    completion[completion_count++] = membership->feedback_source;
  }
  for (uint32_t i = 0; i < membership->provisioned_count; ++i) {
    publication[i] =
        iree_hal_amd_gpu_queue_lifecycle(membership->provisioned[i])
            ->publication_source(membership->provisioned[i]);
    completion[completion_count++] =
        iree_hal_amd_gpu_queue_lifecycle(membership->provisioned[i])
            ->completion_source(membership->provisioned[i]);
  }
  memcpy(publication + membership->provisioned_count,
         membership->publication_tail, sizeof(membership->publication_tail));
  for (iree_hal_amd_gpu_queue_slot_t* slot = membership->slots; slot;
       slot = slot->next) {
    if (!slot->queue || slot->state == IREE_HAL_AMD_GPU_QUEUE_SLOT_REMOVING ||
        slot->state == IREE_HAL_AMD_GPU_QUEUE_SLOT_PRESERVED) {
      continue;
    }
    iree_hal_amd_gpu_completion_source_t source =
        iree_hal_amd_gpu_queue_lifecycle(slot->queue)
            ->completion_source(slot->queue);
    if (slot->state == IREE_HAL_AMD_GPU_QUEUE_SLOT_QUIESCING) {
      source.fn = NULL;
    } else {
      publication[slot->ordinal +
                  IREE_ARRAYSIZE(membership->publication_tail)] =
          iree_hal_amd_gpu_queue_lifecycle(slot->queue)
              ->publication_source(slot->queue);
    }
    completion[completion_count++] = source;
  }
  if (membership->sources) {
    completion[completion_count++] = (iree_hal_amd_gpu_completion_source_t){
        .fn = iree_hal_amd_gpu_queue_membership_retire_released,
        .user_data = membership};
  }
  if (membership->shutdown_source.fn) {
    completion[completion_count++] = membership->shutdown_source;
  }
  return completion_count;
}

// Rebuild only the spare callback table, preserving retained sources' order.
// Quiescing queues retain a disabled completion position until their exact
// callback joins outside membership exclusion.
static amdf_status_t iree_hal_amd_gpu_queue_membership_rebind(
    iree_hal_amd_gpu_queue_membership_t* membership) {
  iree_hal_amd_gpu_queue_sources_t* sources = membership->sources;
  const uint32_t next = sources->active ^ 1;
  iree_hal_amd_gpu_publication_source_t* publication =
      sources->publication[next];
  iree_hal_amd_gpu_completion_source_t* completion = sources->completion[next];
  memset(publication, 0, sources->capacity * sizeof(*publication));
  memset(completion, 0, sources->capacity * sizeof(*completion));
  const uint32_t completion_count =
      iree_hal_amd_gpu_queue_membership_write_sources(membership, publication,
                                                      completion);
  iree_hal_amd_gpu_publication_set_sources(
      membership->publication,
      iree_min(membership->provisioned_count + membership->slot_count +
                   IREE_ARRAYSIZE(membership->publication_tail),
               sources->capacity),
      publication);
  iree_hal_amd_gpu_completion_set_sources(membership->completion,
                                          completion_count, completion);
  sources->active = next;
  // Every replacement interrupts observation, including removal of an idle
  // queue. The worker may have consumed the last native event while replacement
  // excluded a retained source's ready copy. Rearm that work after the swap.
  // A terminal observer has stopped using the native event. Table handoffs
  // still join their host readers, without reentering the failed device.
  return amdf_status_is_ok(
             iree_hal_amd_gpu_completion_query_status(membership->completion))
             ? iree_hal_amd_gpu_context_signal(membership->context)
             : AMDF_STATUS_OK;
}

// One entry per inclusive queue coordinate plus feedback, released queues,
// and shutdown. The publication table needs only two non-queue entries.
static uint32_t iree_hal_amd_gpu_queue_slot_source_capacity(
    const iree_hal_amd_gpu_queue_slot_t* slot) {
  return slot->ordinal + 1 + 3;
}

static bool iree_hal_amd_gpu_queue_membership_sources_ready(void* user_data) {
  iree_hal_amd_gpu_queue_slot_t* slot = user_data;
  iree_hal_amd_gpu_queue_membership_t* membership = slot->membership;
  const uint32_t required = iree_hal_amd_gpu_queue_slot_source_capacity(slot);
  iree_slim_mutex_lock(&membership->mutex);
  const bool ready =
      (membership->sources && membership->sources->capacity >= required) ||
      !membership->pending_allocations.source_capacity ||
      !amdf_status_is_ok(
          iree_hal_amd_gpu_completion_query_status(membership->completion));
  iree_slim_mutex_unlock(&membership->mutex);
  return ready;
}

// Called with membership exclusion, returning with it held. The reserved slot
// has no native queue until its source capacity is installed. Other
// constructors may reserve beyond the installed extent; rebind advertises only
// valid storage. Release always uses secured scratch and never waits for
// another allocation.
static iree_status_t iree_hal_amd_gpu_queue_membership_reserve_sources(
    iree_hal_amd_gpu_queue_slot_t* slot) {
  iree_hal_amd_gpu_queue_membership_t* membership = slot->membership;
  const uint32_t required = iree_hal_amd_gpu_queue_slot_source_capacity(slot);
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status) &&
         (!membership->sources || membership->sources->capacity < required)) {
    if (membership->pending_allocations.source_capacity) {
      iree_slim_mutex_unlock(&membership->mutex);
      iree_notification_await(&membership->notification,
                              iree_hal_amd_gpu_queue_membership_sources_ready,
                              slot, iree_infinite_timeout());
      iree_slim_mutex_lock(&membership->mutex);
      status = IREE_HAL_AMD_STATUS_FROM_AMDF(
          iree_hal_amd_gpu_completion_query_status(membership->completion),
          "GPU source preparation after observer failure");
      continue;
    }
    iree_hal_amd_gpu_queue_sources_t* previous = membership->sources;
    uint32_t capacity = previous ? previous->capacity * 2 : 8;
    while (capacity < required) {
      capacity *= 2;
    }
    membership->pending_allocations.source_capacity = capacity;
    iree_slim_mutex_unlock(&membership->mutex);

    const iree_host_size_t total_size =
        sizeof(iree_hal_amd_gpu_queue_sources_t) +
        2 * capacity *
            (sizeof(iree_hal_amd_gpu_publication_source_t) +
             sizeof(iree_hal_amd_gpu_completion_source_t));
    iree_hal_amd_gpu_queue_sources_t* sources = NULL;
    status = iree_allocator_malloc(membership->host_allocator, total_size,
                                   (void**)&sources);
    if (iree_status_is_ok(status)) {
      sources->capacity = capacity;
      sources->publication[0] = (void*)(sources + 1);
      sources->publication[1] = sources->publication[0] + capacity;
      sources->completion[0] = (void*)(sources->publication[1] + capacity);
      sources->completion[1] = sources->completion[0] + capacity;
    }

    iree_slim_mutex_lock(&membership->mutex);
    if (iree_status_is_ok(status)) {
      membership->sources = sources;
      if (!previous) {
        iree_hal_amd_gpu_publication_set_join_wake(
            membership->publication,
            iree_hal_amd_gpu_queue_membership_source_joined, membership);
      }
      status = IREE_HAL_AMD_STATUS_FROM_AMDF(
          iree_hal_amd_gpu_queue_membership_rebind(membership),
          "GPU source installation wake");
    }
    membership->pending_allocations.source_capacity = 0;
    iree_notification_post(&membership->notification, IREE_ALL_WAITERS);
    if (sources && previous) {
      // Both source handoffs relinquished the displaced storage. Its free
      // cannot delay another installation or a ready coordinate's reuse.
      iree_slim_mutex_unlock(&membership->mutex);
      iree_allocator_free(membership->host_allocator, previous);
      iree_slim_mutex_lock(&membership->mutex);
    }
  }
  return status;
}

// Enters and returns under membership exclusion. The first call disables both
// sources and reports a deferred join instead of blocking the completion owner.
// QUIESCING retains disabled positions through independent table changes. A
// later healthy turn removes them after both metadata queries succeed; terminal
// ownership may instead perform the exact joins after completion has stopped.
static amdf_status_t iree_hal_amd_gpu_queue_membership_remove_sources(
    iree_hal_amd_gpu_queue_slot_t* slot, bool* out_deferred) {
  iree_hal_amd_gpu_queue_membership_t* membership = slot->membership;
  const iree_hal_amd_gpu_completion_source_t source =
      iree_hal_amd_gpu_queue_lifecycle(slot->queue)
          ->completion_source(slot->queue);
  iree_slim_mutex_lock(&membership->slots_mutex);
  const bool quiescing = slot->state == IREE_HAL_AMD_GPU_QUEUE_SLOT_QUIESCING;
  iree_slim_mutex_unlock(&membership->slots_mutex);
  if (!quiescing) {
    const bool publication_active = iree_hal_amd_gpu_publication_remove_source(
        membership->publication,
        slot->ordinal + IREE_ARRAYSIZE(membership->publication_tail));
    const bool completion_active = iree_hal_amd_gpu_completion_remove_source(
        membership->completion, source.fn, source.user_data);
    const bool deferred = publication_active || completion_active;
    iree_slim_mutex_lock(&membership->slots_mutex);
    slot->state = deferred ? IREE_HAL_AMD_GPU_QUEUE_SLOT_QUIESCING
                           : IREE_HAL_AMD_GPU_QUEUE_SLOT_REMOVING;
    iree_slim_mutex_unlock(&membership->slots_mutex);
    const amdf_status_t status =
        iree_hal_amd_gpu_queue_membership_rebind(membership);
    *out_deferred = deferred && amdf_status_is_ok(status);
    return status;
  }

  // Healthy retirement reaches this path only after both nonblocking joined
  // queries succeed. Terminal retirement may wait here after completion has
  // stopped; either path preserves the source APIs' exact join contract.
  iree_slim_mutex_unlock(&membership->mutex);
  iree_hal_amd_gpu_publication_join_source(
      membership->publication,
      slot->ordinal + IREE_ARRAYSIZE(membership->publication_tail));
  iree_hal_amd_gpu_completion_join_source(membership->completion,
                                          source.user_data);
  iree_slim_mutex_lock(&membership->mutex);
  iree_slim_mutex_lock(&membership->slots_mutex);
  slot->state = IREE_HAL_AMD_GPU_QUEUE_SLOT_REMOVING;
  iree_slim_mutex_unlock(&membership->slots_mutex);
  *out_deferred = false;
  return iree_hal_amd_gpu_queue_membership_rebind(membership);
}

typedef enum iree_hal_amd_gpu_queue_retirement_result_e {
  IREE_HAL_AMD_GPU_QUEUE_RETIREMENT_NONE = 0,
  IREE_HAL_AMD_GPU_QUEUE_RETIREMENT_DEFERRED,
  IREE_HAL_AMD_GPU_QUEUE_RETIREMENT_COMPLETE,
} iree_hal_amd_gpu_queue_retirement_result_t;

// Advances one released queue. Healthy observation requires an exact idle
// proof. Source disable is one bounded healthy turn, and callback returns wake
// a later removal turn. Terminal ownership may join that exact tail directly
// after completion observation has stopped.
static iree_hal_amd_gpu_queue_retirement_result_t
iree_hal_amd_gpu_queue_membership_retire_one(
    iree_hal_amd_gpu_queue_membership_t* membership, bool terminal,
    amdf_status_t* out_status) {
  iree_slim_mutex_lock(&membership->mutex);
  iree_hal_amd_gpu_queue_slot_t* selected = NULL;
  iree_hal_queue_t* queue = NULL;
  for (iree_hal_amd_gpu_queue_slot_t* slot = membership->slots; slot;
       slot = slot->next) {
    iree_slim_mutex_lock(&membership->slots_mutex);
    const iree_hal_amd_gpu_queue_slot_state_t state = slot->state;
    const uint32_t failure_notifications = slot->failure_notifications;
    iree_hal_queue_t* candidate_queue =
        slot->borrowers == 0 &&
                (state == IREE_HAL_AMD_GPU_QUEUE_SLOT_DRAINING ||
                 state == IREE_HAL_AMD_GPU_QUEUE_SLOT_QUIESCING)
            ? slot->queue
            : NULL;
    iree_slim_mutex_unlock(&membership->slots_mutex);
    if (!candidate_queue) {
      continue;
    }
    bool ready = false;
    if (state == IREE_HAL_AMD_GPU_QUEUE_SLOT_DRAINING) {
      ready = terminal || iree_hal_amd_gpu_queue_lifecycle(candidate_queue)
                              ->is_idle(candidate_queue);
      if (ready) {
        // A failure callback can enqueue a publisher wake and return its
        // borrow entirely within is_idle. Claim removal only if the proof
        // still holds. A racing borrow's return wakes another retirement turn.
        iree_slim_mutex_lock(&membership->slots_mutex);
        ready = slot->borrowers == 0 &&
                slot->failure_notifications == failure_notifications;
        const bool ending_profile =
            ready && slot->profiled && !membership->profile;
        if (ready) {
          slot->state = IREE_HAL_AMD_GPU_QUEUE_SLOT_REMOVING;
          slot->profiled = false;
        }
        iree_slim_mutex_unlock(&membership->slots_mutex);
        if (ending_profile) {
          // The last accepted record is visible. Ending the session need
          // not wait for callback wrapper tails or native destruction.
          iree_notification_post(&membership->notification, IREE_ALL_WAITERS);
        }
      }
    } else {
      const iree_hal_amd_gpu_completion_source_t source =
          iree_hal_amd_gpu_queue_lifecycle(candidate_queue)
              ->completion_source(candidate_queue);
      ready =
          terminal ||
          (iree_hal_amd_gpu_publication_source_is_joined(
               membership->publication,
               slot->ordinal + IREE_ARRAYSIZE(membership->publication_tail)) &&
           iree_hal_amd_gpu_completion_source_is_joined(membership->completion,
                                                        source.user_data));
    }
    if (ready) {
      selected = slot;
      queue = candidate_queue;
      break;
    }
  }
  if (!selected) {
    iree_slim_mutex_unlock(&membership->mutex);
    return IREE_HAL_AMD_GPU_QUEUE_RETIREMENT_NONE;
  }

  bool deferred = false;
  amdf_status_t removal_status =
      iree_hal_amd_gpu_queue_membership_remove_sources(selected, &deferred);
  iree_slim_mutex_unlock(&membership->mutex);
  if (terminal && deferred && amdf_status_is_ok(removal_status)) {
    // Terminal ownership has already stopped healthy completion observation.
    // It must join an exact source tail instead of preserving an otherwise
    // reclaimable queue merely because that callback crossed source removal.
    iree_slim_mutex_lock(&membership->mutex);
    removal_status =
        iree_hal_amd_gpu_queue_membership_remove_sources(selected, &deferred);
    iree_slim_mutex_unlock(&membership->mutex);
  }
  amdf_status_t status = removal_status;
  if (deferred) {
    *out_status = status;
    return IREE_HAL_AMD_GPU_QUEUE_RETIREMENT_DEFERRED;
  }
  if (amdf_status_is_ok(status)) {
    status = iree_hal_amd_gpu_queue_lifecycle(queue)->shutdown(queue);
  }
  uint64_t completed_epoch = 0;
  if (amdf_status_is_ok(status)) {
    iree_hal_amd_gpu_tsan_registry_t* tsan =
        iree_hal_amd_gpu_queue_slot_tsan(selected);
    if (tsan) {
      iree_hal_amd_gpu_tsan_registry_remove_queue(tsan, selected->ordinal);
    }
    completed_epoch =
        iree_hal_amd_gpu_queue_lifecycle(queue)->completed_epoch(queue);
    iree_hal_amd_gpu_queue_lifecycle(queue)->set_release(queue, NULL, NULL);
    iree_hal_queue_destroy(queue);
  }

  iree_slim_mutex_lock(&membership->mutex);
  iree_slim_mutex_lock(&membership->slots_mutex);
  if (amdf_status_is_ok(status)) {
    if (selected == membership->cooperative_slot) {
      membership->cooperative_slot = NULL;
    }
    selected->epoch = completed_epoch;
    selected->queue = NULL;
    selected->state = IREE_HAL_AMD_GPU_QUEUE_SLOT_VACANT;
    --selected->family->live_queue_count;
  } else {
    selected->state = IREE_HAL_AMD_GPU_QUEUE_SLOT_PRESERVED;
  }
  iree_atomic_fetch_sub(&membership->draining_count, 1,
                        iree_memory_order_release);
  iree_slim_mutex_unlock(&membership->slots_mutex);
  iree_slim_mutex_unlock(&membership->mutex);
  iree_notification_post(&membership->notification, IREE_ALL_WAITERS);

  if (!amdf_status_is_ok(status)) {
    iree_atomic_store(&membership->context->cleanup_blocked, 1,
                      iree_memory_order_relaxed);
    if (!amdf_status_is_ok(removal_status)) {
      iree_hal_amd_gpu_context_fail_execution(
          membership->context, removal_status, "GPU source removal wake");
    } else {
      iree_hal_amd_gpu_context_report(
          membership->context, status,
          "GPU acquired queue could not release native ownership");
    }
  }
  iree_hal_amd_gpu_context_wake_failure(membership->context);
  *out_status = status;
  return IREE_HAL_AMD_GPU_QUEUE_RETIREMENT_COMPLETE;
}

static bool iree_hal_amd_gpu_queue_membership_retire_released(
    void* user_data, amdf_status_t status,
    iree_hal_amd_gpu_completion_scope_t* scope,
    iree_hal_amd_gpu_completion_wait_t* out_wait,
    iree_hal_amd_gpu_completion_copy_t* out_copy) {
  iree_hal_amd_gpu_queue_membership_t* membership = user_data;
  if (!amdf_status_is_ok(status) ||
      !iree_atomic_load(&membership->draining_count,
                        iree_memory_order_acquire)) {
    return false;
  }
  // Acquisition and source replacement hold membership exclusion before
  // taking the drain mutex. Release it before selecting or removing a slot.
  iree_hal_amd_gpu_completion_scope_unlock(scope);
  amdf_status_t retirement_status = AMDF_STATUS_OK;
  const iree_hal_amd_gpu_queue_retirement_result_t result =
      iree_hal_amd_gpu_queue_membership_retire_one(membership, false,
                                                   &retirement_status);
  return result == IREE_HAL_AMD_GPU_QUEUE_RETIREMENT_COMPLETE &&
         iree_atomic_load(&membership->draining_count,
                          iree_memory_order_acquire) != 0;
}

static void iree_hal_amd_gpu_queue_membership_release(void* user_data) {
  iree_hal_amd_gpu_queue_slot_t* slot = user_data;
  iree_hal_amd_gpu_queue_membership_t* membership = slot->membership;
  // The protocol has closed admission. Hand the zero-reference generation
  // to retirement without joining its accepted work or lifecycle borrowers.
  iree_slim_mutex_lock(&membership->mutex);
  iree_slim_mutex_lock(&membership->slots_mutex);
  slot->state = IREE_HAL_AMD_GPU_QUEUE_SLOT_DRAINING;
  const bool unborrowed = slot->borrowers == 0;
  iree_atomic_fetch_add(&membership->draining_count, 1,
                        iree_memory_order_release);
  iree_slim_mutex_unlock(&membership->slots_mutex);
  iree_slim_mutex_unlock(&membership->mutex);
  iree_notification_post(&membership->notification, IREE_ALL_WAITERS);
  if (unborrowed && amdf_status_is_ok(iree_hal_amd_gpu_completion_query_status(
                        membership->completion))) {
    const amdf_status_t status =
        iree_hal_amd_gpu_context_signal(membership->context);
    if (!amdf_status_is_ok(status)) {
      iree_hal_amd_gpu_context_fail_execution(
          membership->context, status, "GPU released queue retirement wake");
    }
  }
}

static bool iree_hal_amd_gpu_queue_slot_frontiers_available(void* user_data) {
  iree_hal_amd_gpu_queue_slot_t* slot = user_data;
  iree_hal_amd_gpu_queue_membership_t* membership = slot->membership;
  iree_slim_mutex_lock(&membership->mutex);
  const bool available =
      slot->ordinal < membership->frontiers.count ||
      !membership->frontiers.pending_count ||
      !amdf_status_is_ok(
          iree_hal_amd_gpu_completion_query_status(membership->completion));
  iree_slim_mutex_unlock(&membership->mutex);
  return available;
}

// Enters and returns with membership exclusion. The reserved coordinate stays
// CONSTRUCTING while its caller drops exclusion to widen the shared extent.
// Each queue has one native metadata cursor, so expansions remain ordered
// across families; queues using already-installed coordinates do not depend
// on that expansion.
static iree_status_t iree_hal_amd_gpu_queue_membership_reserve_frontiers(
    iree_hal_amd_gpu_queue_slot_t* reserved_slot) {
  iree_hal_amd_gpu_queue_membership_t* membership = reserved_slot->membership;
  const uint32_t required = reserved_slot->ordinal + 1;
  iree_status_t status = iree_ok_status();
  while (required > membership->frontiers.count && iree_status_is_ok(status)) {
    if (membership->frontiers.pending_count) {
      iree_slim_mutex_unlock(&membership->mutex);
      iree_notification_await(&membership->notification,
                              iree_hal_amd_gpu_queue_slot_frontiers_available,
                              reserved_slot, iree_infinite_timeout());
      iree_slim_mutex_lock(&membership->mutex);
      status = IREE_HAL_AMD_STATUS_FROM_AMDF(
          iree_hal_amd_gpu_completion_query_status(membership->completion),
          "GPU frontier growth after observer failure");
      continue;
    }
    uint32_t count = membership->frontiers.count;
    while (count < required) {
      count = iree_min(count * 2, IREE_HAL_AMD_GPU_QUEUE_COORDINATE_CAPACITY);
    }
    membership->frontiers.pending_count = count;
    iree_hal_amd_gpu_queue_slot_t* head = membership->slots;
    iree_slim_mutex_unlock(&membership->mutex);

    for (uint32_t i = 0;
         i < membership->program_pool_count && iree_status_is_ok(status); ++i) {
      status = iree_hal_amd_gpu_program_pool_reserve_queues(
          membership->program_pools[i], count);
    }
    for (uint32_t i = 0;
         i < membership->provisioned_count && iree_status_is_ok(status); ++i) {
      iree_hal_queue_t* queue = membership->provisioned[i];
      const iree_hal_amd_gpu_queue_lifecycle_t* lifecycle =
          iree_hal_amd_gpu_queue_lifecycle(queue);
      if (!lifecycle->is_closed(queue)) {
        status = lifecycle->reserve_frontiers(queue, count,
                                              &membership->notification);
      }
    }
    for (iree_hal_amd_gpu_queue_slot_t* slot = head;
         slot && iree_status_is_ok(status); slot = slot->next) {
      iree_slim_mutex_lock(&membership->slots_mutex);
      iree_hal_queue_t* queue = iree_hal_amd_gpu_queue_slot_borrow_locked(slot);
      iree_slim_mutex_unlock(&membership->slots_mutex);
      if (queue) {
        status = iree_hal_amd_gpu_queue_lifecycle(queue)->reserve_frontiers(
            queue, count, &membership->notification);
        iree_hal_amd_gpu_queue_slot_return(slot);
      }
    }

    iree_slim_mutex_lock(&membership->mutex);
    if (iree_status_is_ok(status)) {
      membership->frontiers.count = count;
      status = IREE_HAL_AMD_STATUS_FROM_AMDF(
          iree_hal_amd_gpu_completion_query_status(membership->completion),
          "GPU frontier growth after observer failure");
    }
    membership->frontiers.pending_count = 0;
    iree_notification_post(&membership->notification, IREE_ALL_WAITERS);
  }
  return status;
}

static bool iree_hal_amd_gpu_queue_family_has_retiring_capacity_locked(
    const iree_hal_amd_gpu_queue_membership_t* membership,
    const iree_hal_amd_gpu_queue_family_t* family) {
  for (const iree_hal_amd_gpu_queue_slot_t* slot = membership->slots; slot;
       slot = slot->next) {
    if (slot->family != family) {
      continue;
    }
    if (slot->state == IREE_HAL_AMD_GPU_QUEUE_SLOT_DRAINING ||
        slot->state == IREE_HAL_AMD_GPU_QUEUE_SLOT_QUIESCING ||
        slot->state == IREE_HAL_AMD_GPU_QUEUE_SLOT_REMOVING) {
      return true;
    }
  }
  return false;
}

typedef struct iree_hal_amd_gpu_queue_capacity_wait_t {
  // Borrowed membership whose stable notification drives the wait.
  iree_hal_amd_gpu_queue_membership_t* membership;
  // Borrowed exact family whose live admission is being observed.
  iree_hal_amd_gpu_queue_family_t* family;
  // Whether the request also needs the device's sole cooperative admission.
  bool cooperative;
} iree_hal_amd_gpu_queue_capacity_wait_t;

// The cache only asks to construct a new cooperative queue after dropping
// its last idle reference. Eviction can precede the handoff to DRAINING.
// Keep that admission occupied through shutdown, even with spare family slots.
static bool iree_hal_amd_gpu_queue_capacity_retiring_locked(
    const iree_hal_amd_gpu_queue_capacity_wait_t* wait) {
  const iree_hal_amd_gpu_queue_membership_t* membership = wait->membership;
  if (!amdf_status_is_ok(
          iree_hal_amd_gpu_completion_query_status(membership->completion))) {
    return false;
  }
  if (wait->cooperative && membership->cooperative_slot) {
    return membership->cooperative_slot->state !=
           IREE_HAL_AMD_GPU_QUEUE_SLOT_PRESERVED;
  }
  return wait->family->live_queue_count >=
             wait->family->base.spec->maximum_queue_count &&
         iree_hal_amd_gpu_queue_family_has_retiring_capacity_locked(
             membership, wait->family);
}

static bool iree_hal_amd_gpu_queue_retiring_capacity_available(
    void* user_data) {
  iree_hal_amd_gpu_queue_capacity_wait_t* wait = user_data;
  iree_slim_mutex_lock(&wait->membership->slots_mutex);
  const bool retiring = iree_hal_amd_gpu_queue_capacity_retiring_locked(wait);
  iree_slim_mutex_unlock(&wait->membership->slots_mutex);
  return !retiring;
}

// Reserves one stable coordinate, with membership exclusion held on entry and
// return. Pending host allocations reserve capacity without excluding existing
// coordinates or consuming an ordinal before the actual slot can be installed.
static iree_status_t iree_hal_amd_gpu_queue_membership_reserve_slot(
    iree_hal_amd_gpu_queue_membership_t* membership,
    iree_hal_amd_gpu_queue_family_t* family, bool cooperative,
    bool wait_for_retiring_capacity, iree_hal_amd_gpu_queue_slot_t** out_slot) {
  *out_slot = NULL;
  bool live_reserved = false;
  iree_slim_mutex_lock(&membership->slots_mutex);
  if (wait_for_retiring_capacity) {
    iree_hal_amd_gpu_queue_capacity_wait_t wait = {
        .membership = membership,
        .family = family,
        .cooperative = cooperative,
    };
    while (iree_hal_amd_gpu_queue_capacity_retiring_locked(&wait)) {
      iree_slim_mutex_unlock(&membership->slots_mutex);
      iree_slim_mutex_unlock(&membership->mutex);
      iree_notification_await(
          &membership->notification,
          iree_hal_amd_gpu_queue_retiring_capacity_available, &wait,
          iree_infinite_timeout());
      iree_slim_mutex_lock(&membership->mutex);
      iree_slim_mutex_lock(&membership->slots_mutex);
    }
  }
  iree_status_t status = IREE_HAL_AMD_STATUS_FROM_AMDF(
      iree_hal_amd_gpu_completion_query_status(membership->completion),
      "GPU queue acquisition after observer failure");
  if (iree_status_is_ok(status) && cooperative &&
      membership->cooperative_slot) {
    status =
        membership->cooperative_slot->state ==
                IREE_HAL_AMD_GPU_QUEUE_SLOT_PRESERVED
            ? iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                               "native cooperative queue retirement failed")
            : iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                               "native cooperative queue is still retiring");
  }
  if (iree_status_is_ok(status) &&
      family->live_queue_count >= family->base.spec->maximum_queue_count) {
    status =
        iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                         "GPU queue family has %u simultaneously live queues",
                         family->base.spec->maximum_queue_count);
  }
  iree_hal_amd_gpu_queue_slot_t* slot = NULL;
  if (iree_status_is_ok(status)) {
    slot = membership->slots;
    while (slot && (slot->state != IREE_HAL_AMD_GPU_QUEUE_SLOT_VACANT ||
                    slot->family != family)) {
      slot = slot->next;
    }
  }
  if (iree_status_is_ok(status) && !slot &&
      membership->provisioned_count + membership->slot_count +
              membership->pending_allocations.slot_count >=
          IREE_HAL_AMD_GPU_QUEUE_COORDINATE_CAPACITY) {
    status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "GPU device has %u persistent queue coordinates",
                              IREE_HAL_AMD_GPU_QUEUE_COORDINATE_CAPACITY);
  }
  if (iree_status_is_ok(status)) {
    ++family->live_queue_count;
    live_reserved = true;
  }
  if (iree_status_is_ok(status) && !slot) {
    ++membership->pending_allocations.slot_count;
    iree_slim_mutex_unlock(&membership->slots_mutex);
    iree_slim_mutex_unlock(&membership->mutex);
    status = iree_allocator_malloc_aligned(
        membership->host_allocator, sizeof(*slot),
        iree_alignof(iree_hal_amd_gpu_queue_slot_t), 0, (void**)&slot);
    iree_slim_mutex_lock(&membership->mutex);
    iree_slim_mutex_lock(&membership->slots_mutex);
    --membership->pending_allocations.slot_count;
    if (iree_status_is_ok(status)) {
      *slot = (iree_hal_amd_gpu_queue_slot_t){
          .membership = membership,
          .family = family,
          .ordinal = membership->provisioned_count + membership->slot_count,
      };
      iree_hal_amd_gpu_signal_cache_initialize(
          membership->publication,
          slot->ordinal + IREE_ARRAYSIZE(membership->publication_tail),
          &slot->signals);
      slot->next = membership->slots;
      membership->slots = slot;
      ++membership->slot_count;
      status = IREE_HAL_AMD_STATUS_FROM_AMDF(
          iree_hal_amd_gpu_completion_query_status(membership->completion),
          "GPU queue allocation after observer failure");
    }
  }
  if (iree_status_is_ok(status)) {
    slot->state = IREE_HAL_AMD_GPU_QUEUE_SLOT_CONSTRUCTING;
    *out_slot = slot;
  } else if (live_reserved) {
    --family->live_queue_count;
  }
  iree_slim_mutex_unlock(&membership->slots_mutex);
  return status;
}

// The caller joins public work. Its final signal can precede the last host
// access to the session. Join that tail and exclude any concurrent trim before
// changing the queue's capture state. Failure transfers the join to the
// terminal owner, which can only proceed once we return the lifecycle borrow.
static iree_status_t iree_hal_amd_gpu_queue_membership_profile_queue(
    iree_hal_amd_gpu_queue_membership_t* membership, iree_hal_queue_t* queue,
    iree_hal_amd_gpu_profile_t* profile) {
  const iree_hal_amd_gpu_queue_lifecycle_t* lifecycle =
      iree_hal_amd_gpu_queue_lifecycle(queue);
  iree_status_t status = iree_ok_status();
  amdf_status_t observation =
      iree_hal_amd_gpu_completion_query_status(membership->completion);
  while (amdf_status_is_ok(observation) &&
         (!lifecycle->is_idle(queue) ||
          !lifecycle->try_set_profile(queue, profile, &status))) {
    iree_thread_yield();
    observation =
        iree_hal_amd_gpu_completion_query_status(membership->completion);
  }
  return amdf_status_is_ok(observation)
             ? status
             : IREE_HAL_AMD_STATUS_FROM_AMDF(
                   observation, "GPU profiling after observer failure");
}

static iree_status_t iree_hal_amd_gpu_queue_membership_acquire_internal(
    iree_hal_amd_gpu_queue_membership_t* membership,
    iree_hal_amd_gpu_queue_family_t* family,
    const iree_hal_queue_params_t* params, bool wait_for_retiring_capacity,
    iree_hal_queue_t** out_queue) {
  *out_queue = NULL;
  iree_slim_mutex_lock(&membership->mutex);
  iree_hal_amd_gpu_queue_slot_t* slot = NULL;
  const bool cooperative = iree_any_bit_set(
      params->features, IREE_HAL_QUEUE_FEATURE_FLAG_COOPERATIVE_DISPATCH);
  iree_status_t status = iree_hal_amd_gpu_queue_membership_reserve_slot(
      membership, family, cooperative, wait_for_retiring_capacity, &slot);
  const uint32_t ordinal = slot ? slot->ordinal : 0;
  if (iree_status_is_ok(status) && membership->frontier.tracker &&
      ordinal >= membership->frontier.count) {
    status = iree_async_frontier_tracker_register_axis(
        membership->frontier.tracker,
        membership->frontier.base_axis | ((uint64_t)ordinal << 24), NULL);
    if (iree_status_is_ok(status)) {
      ++membership->frontier.count;
    }
  }
  iree_hal_queue_t* queue = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_gpu_queue_membership_reserve_sources(slot);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_gpu_queue_membership_reserve_frontiers(slot);
  }
  uint32_t frontier_count = iree_max(membership->frontiers.count,
                                     membership->frontiers.pending_count);
  iree_slim_mutex_unlock(&membership->mutex);
  if (iree_status_is_ok(status)) {
    iree_notification_await(&membership->notification,
                            iree_hal_amd_gpu_queue_slot_is_unborrowed, slot,
                            iree_infinite_timeout());
    status = iree_hal_amd_gpu_signal_cache_reserve_frontiers(
        &slot->signals, frontier_count, membership->host_allocator);
    if (iree_status_is_ok(status)) {
      status = family->create(
          family, ordinal,
          ordinal + IREE_ARRAYSIZE(membership->publication_tail),
          frontier_count, slot->epoch, &slot->signals, params, &queue);
    }
  }
  iree_slim_mutex_lock(&membership->mutex);
  if (iree_status_is_ok(status)) {
    iree_hal_amd_gpu_queue_lifecycle(queue)->assign_frontier(
        queue, membership->frontier.tracker,
        membership->frontier.base_axis | ((uint64_t)ordinal << 24));
    iree_slim_mutex_lock(&membership->slots_mutex);
    slot->queue = queue;
    if (cooperative) {
      membership->cooperative_slot = slot;
    }
    iree_slim_mutex_unlock(&membership->slots_mutex);
    iree_hal_amd_gpu_queue_lifecycle(queue)->set_release(
        queue, iree_hal_amd_gpu_queue_membership_release, slot);
    status = IREE_HAL_AMD_STATUS_FROM_AMDF(
        iree_hal_amd_gpu_queue_membership_rebind(membership),
        "GPU acquired queue source wake");
    if (iree_status_is_ok(status) && membership->profile) {
      // Public begin/end are serialized with acquisition. The session remains
      // valid while this private queue configures native timestamps and
      // storage.
      iree_hal_amd_gpu_profile_t* profile = membership->profile;
      iree_slim_mutex_unlock(&membership->mutex);
      status = iree_hal_amd_gpu_queue_membership_profile_queue(membership,
                                                               queue, profile);
      iree_slim_mutex_lock(&membership->mutex);
    }
    iree_hal_amd_gpu_tsan_registry_t* tsan =
        iree_hal_amd_gpu_queue_slot_tsan(slot);
    if (iree_status_is_ok(status) && tsan) {
      // CONSTRUCTING owns this coordinate throughout shadow allocation and
      // code publication, including rollback after a failed placement.
      iree_slim_mutex_unlock(&membership->mutex);
      status = iree_hal_amd_gpu_tsan_registry_add_queue(
          tsan, ordinal, queue, family->lifecycle->is_closed);
      iree_slim_mutex_lock(&membership->mutex);
    }
    // CONSTRUCTING excludes this private queue from global frontier visits.
    // Catch up outside membership exclusion before publishing LIVE; a growth
    // begun during native construction must not miss the new queue.
    while (iree_status_is_ok(status) &&
           frontier_count < iree_max(membership->frontiers.count,
                                     membership->frontiers.pending_count)) {
      frontier_count = iree_max(membership->frontiers.count,
                                membership->frontiers.pending_count);
      iree_slim_mutex_unlock(&membership->mutex);
      status = iree_hal_amd_gpu_queue_lifecycle(queue)->reserve_frontiers(
          queue, frontier_count, &membership->notification);
      iree_slim_mutex_lock(&membership->mutex);
    }
    if (iree_status_is_ok(status)) {
      status = IREE_HAL_AMD_STATUS_FROM_AMDF(
          iree_hal_amd_gpu_completion_query_status(membership->completion),
          "GPU acquired queue after native failure");
    }
  }
  if (slot) {
    iree_slim_mutex_lock(&membership->slots_mutex);
    if (queue) {
      slot->profiled = membership->profile && iree_status_is_ok(status);
      slot->state = IREE_HAL_AMD_GPU_QUEUE_SLOT_LIVE;
    } else {
      slot->state = IREE_HAL_AMD_GPU_QUEUE_SLOT_VACANT;
      --slot->family->live_queue_count;
    }
    iree_slim_mutex_unlock(&membership->slots_mutex);
  }
  iree_slim_mutex_unlock(&membership->mutex);
  iree_hal_amd_gpu_context_wake_failure(membership->context);
  if (iree_status_is_ok(status)) {
    *out_queue = queue;
  } else {
    iree_hal_queue_release(queue);
  }
  return status;
}

iree_status_t iree_hal_amd_gpu_queue_membership_acquire(
    iree_hal_amd_gpu_queue_membership_t* membership,
    iree_hal_amd_gpu_queue_family_t* family,
    const iree_hal_queue_params_t* params, iree_hal_queue_t** out_queue) {
  return iree_hal_amd_gpu_queue_membership_acquire_internal(
      membership, family, params, /*wait_for_retiring_capacity=*/false,
      out_queue);
}

iree_status_t iree_hal_amd_gpu_queue_membership_acquire_after_retiring_capacity(
    iree_hal_amd_gpu_queue_membership_t* membership,
    iree_hal_amd_gpu_queue_family_t* family,
    const iree_hal_queue_params_t* params, iree_hal_queue_t** out_queue) {
  return iree_hal_amd_gpu_queue_membership_acquire_internal(
      membership, family, params, /*wait_for_retiring_capacity=*/true,
      out_queue);
}

static bool iree_hal_amd_gpu_queue_slot_profile_joined(void* user_data) {
  iree_hal_amd_gpu_queue_slot_t* slot = user_data;
  iree_slim_mutex_lock(&slot->membership->slots_mutex);
  const bool joined = !slot->profiled;
  iree_slim_mutex_unlock(&slot->membership->slots_mutex);
  // A native failure transfers the last-writer proof to terminal host join.
  return joined || !amdf_status_is_ok(iree_hal_amd_gpu_completion_query_status(
                       slot->membership->completion));
}

// Publish the policy for new constructors and visit one open generation at
// a time. A closed producer keeps its session through accepted retirement;
// end waits on the stable slot without borrowing or reconfiguring its queue.
static iree_status_t iree_hal_amd_gpu_queue_membership_apply_profile(
    iree_hal_amd_gpu_queue_membership_t* membership,
    iree_hal_amd_gpu_profile_t* profile) {
  iree_slim_mutex_lock(&membership->mutex);
  const bool ending = !profile && membership->profile;
  membership->profile = profile;
  iree_hal_amd_gpu_queue_slot_t* head = membership->slots;
  iree_slim_mutex_unlock(&membership->mutex);
  if (!profile && !ending) {
    return iree_ok_status();
  }

  iree_status_t status = iree_ok_status();
  bool terminal = !amdf_status_is_ok(
      iree_hal_amd_gpu_completion_query_status(membership->completion));
  for (uint32_t i = 0; !terminal && i < membership->provisioned_count &&
                       (!profile || iree_status_is_ok(status));
       ++i) {
    iree_hal_queue_t* queue = membership->provisioned[i];
    // The device owns these queues. Only device failure can close one
    // while a caller still holds the device.
    if (iree_hal_amd_gpu_queue_lifecycle(queue)->is_closed(queue)) {
      terminal = true;
      break;
    }
    status = iree_status_join(status,
                              iree_hal_amd_gpu_queue_membership_profile_queue(
                                  membership, queue, profile));
  }
  for (iree_hal_amd_gpu_queue_slot_t* slot = head;
       slot && !terminal && (!profile || iree_status_is_ok(status));
       slot = slot->next) {
    iree_slim_mutex_lock(&membership->slots_mutex);
    // Only generations enrolled in this session participate in end/rollback.
    iree_hal_queue_t* queue =
        slot->profiled != (profile != NULL)
            ? iree_hal_amd_gpu_queue_slot_borrow_locked(slot)
            : NULL;
    const bool join = ending && slot->profiled && !queue;
    if (queue) {
      slot->profiled = profile != NULL;
    }
    iree_slim_mutex_unlock(&membership->slots_mutex);
    if (queue) {
      status = iree_status_join(status,
                                iree_hal_amd_gpu_queue_membership_profile_queue(
                                    membership, queue, profile));
      iree_hal_amd_gpu_queue_slot_return(slot);
    } else if (join) {
      iree_notification_await(&membership->notification,
                              iree_hal_amd_gpu_queue_slot_profile_joined, slot,
                              iree_infinite_timeout());
    }
  }
  if (terminal || !amdf_status_is_ok(iree_hal_amd_gpu_completion_query_status(
                      membership->completion))) {
    // On native stop failure, issued captures stay allocated. The terminal
    // owner joins every host writer even then. Drop all borrows before joining.
    if (ending) {
      iree_hal_amd_gpu_failure_await_host_join(membership->failure);
    }
    if (iree_status_is_ok(status)) {
      const amdf_status_t observation =
          iree_hal_amd_gpu_completion_query_status(membership->completion);
      status = amdf_status_is_ok(observation)
                   ? iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                      "GPU queue closed during profiling")
                   : IREE_HAL_AMD_STATUS_FROM_AMDF(
                         observation, "GPU device failed during profiling");
    }
  }
  return status;
}

iree_status_t iree_hal_amd_gpu_queue_membership_set_profile(
    iree_hal_amd_gpu_queue_membership_t* membership,
    iree_hal_amd_gpu_profile_t* profile) {
  if (profile) {
    // A session that has no producers owes no joins on a failed device.
    IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
        iree_hal_amd_gpu_completion_query_status(membership->completion),
        "GPU profiling after observer failure"));
  }
  iree_status_t status =
      iree_hal_amd_gpu_queue_membership_apply_profile(membership, profile);
  if (!iree_status_is_ok(status) && profile) {
    status = iree_status_join(
        status,
        iree_hal_amd_gpu_queue_membership_apply_profile(membership, NULL));
  }
  return status;
}

iree_status_t iree_hal_amd_gpu_queue_membership_assign_frontier(
    iree_hal_amd_gpu_queue_membership_t* membership,
    iree_async_frontier_tracker_t* tracker, iree_async_axis_t base_axis) {
  const uint32_t count = membership->provisioned_count + membership->slot_count;
  uint32_t registered_count = 0;
  iree_status_t status = iree_ok_status();
  while (tracker && registered_count < count && iree_status_is_ok(status)) {
    status = iree_async_frontier_tracker_register_axis(
        tracker, base_axis | ((uint64_t)registered_count << 24), NULL);
    if (iree_status_is_ok(status)) {
      ++registered_count;
    }
  }
  if (iree_status_is_ok(status)) {
    iree_async_frontier_tracker_retain(tracker);
    iree_hal_amd_gpu_queue_membership_clear_frontier(membership);
    membership->frontier.tracker = tracker;
    membership->frontier.base_axis = base_axis;
    membership->frontier.count = registered_count;
    for (uint32_t i = 0; i < membership->provisioned_count; ++i) {
      iree_hal_queue_t* queue = membership->provisioned[i];
      const iree_hal_amd_gpu_queue_lifecycle_t* lifecycle =
          iree_hal_amd_gpu_queue_lifecycle(queue);
      if (!lifecycle->is_closed(queue)) {
        lifecycle->assign_frontier(queue, tracker,
                                   base_axis | ((uint64_t)i << 24));
      }
    }
    for (iree_hal_amd_gpu_queue_slot_t* slot = membership->slots; slot;
         slot = slot->next) {
      iree_slim_mutex_lock(&membership->slots_mutex);
      iree_hal_queue_t* queue = iree_hal_amd_gpu_queue_slot_borrow_locked(slot);
      iree_slim_mutex_unlock(&membership->slots_mutex);
      if (queue) {
        slot->family->lifecycle->assign_frontier(
            queue, tracker, base_axis | ((uint64_t)slot->ordinal << 24));
        iree_hal_amd_gpu_queue_slot_return(slot);
      }
    }
  } else {
    for (uint32_t i = 0; i < registered_count; ++i) {
      iree_async_frontier_tracker_retire_axis(
          tracker, base_axis | ((uint64_t)i << 24),
          iree_status_from_code(IREE_STATUS_CANCELLED));
    }
  }
  return status;
}

// A released queue may still need to cancel waits and resume parked work.
// Once its sources are disabled, a wake can strand a publication entry with
// no callback left to consume it. Native stop and host joins are still owed.
static bool iree_hal_amd_gpu_queue_slot_can_notify(
    const iree_hal_amd_gpu_queue_slot_t* slot) {
  return slot->state == IREE_HAL_AMD_GPU_QUEUE_SLOT_LIVE ||
         slot->state == IREE_HAL_AMD_GPU_QUEUE_SLOT_DRAINING;
}

void iree_hal_amd_gpu_queue_membership_notify_failure(
    iree_hal_amd_gpu_queue_membership_t* membership) {
  iree_slim_mutex_lock(&membership->slots_mutex);
  iree_hal_amd_gpu_queue_slot_t* head = membership->slots;
  iree_slim_mutex_unlock(&membership->slots_mutex);
  for (iree_hal_amd_gpu_queue_slot_t* slot = head; slot; slot = slot->next) {
    iree_slim_mutex_lock(&membership->slots_mutex);
    // Once native failure is latched, terminal CLOSING owns all wakes.
    // A late shader failure must not reopen a joined publisher.
    if (!amdf_status_is_ok(
            iree_hal_amd_gpu_completion_query_status(membership->completion))) {
      iree_slim_mutex_unlock(&membership->slots_mutex);
      break;
    }
    iree_hal_queue_t* queue =
        iree_hal_amd_gpu_queue_slot_can_notify(slot) ? slot->queue : NULL;
    if (queue) {
      ++slot->failure_notifications;
      ++slot->borrowers;
    }
    iree_slim_mutex_unlock(&membership->slots_mutex);
    if (queue) {
      iree_hal_amd_gpu_queue_lifecycle(queue)->notify_failure(queue);
      iree_hal_amd_gpu_queue_slot_return(slot);
    }
  }
}

static bool iree_hal_amd_gpu_queue_membership_step_failure(
    iree_hal_amd_gpu_queue_membership_t* membership, iree_hal_queue_t* queue,
    iree_hal_amd_gpu_failure_phase_t phase, iree_status_code_t code,
    uint32_t ordinal, uint32_t completed, uint32_t total,
    amdf_status_t* out_status) {
  iree_hal_amd_gpu_failure_set_phase(membership->failure, phase, ordinal,
                                     completed, total);
  switch (phase) {
    case IREE_HAL_AMD_GPU_FAILURE_CLOSING:
      iree_hal_amd_gpu_queue_lifecycle(queue)->close(queue);
      iree_hal_amd_gpu_queue_lifecycle(queue)->notify_failure(queue);
      return true;
    case IREE_HAL_AMD_GPU_FAILURE_INACTIVATING:
      return iree_hal_amd_gpu_queue_lifecycle(queue)->try_inactivate(
          queue, out_status);
    case IREE_HAL_AMD_GPU_FAILURE_RETIRING:
      return iree_hal_amd_gpu_queue_lifecycle(queue)->retire_failed(queue,
                                                                    code);
    case IREE_HAL_AMD_GPU_FAILURE_JOINING:
      return iree_hal_amd_gpu_queue_lifecycle(queue)->is_host_idle(queue);
    default:
      IREE_BUILTIN_UNREACHABLE();
  }
}

bool iree_hal_amd_gpu_queue_membership_try_failure(
    iree_hal_amd_gpu_queue_membership_t* membership,
    iree_hal_amd_gpu_failure_phase_t phase, iree_status_code_t code,
    amdf_status_t* out_status) {
  if (!iree_slim_mutex_try_lock(&membership->slots_mutex)) {
    return false;
  }
  // Once failure is published, no new construction can reserve a coordinate.
  // Pending allocations and the stable list cover every admitted constructor;
  // each remains pending until host/native initialization or rollback returns.
  iree_hal_amd_gpu_queue_slot_t* head = membership->slots;
  const uint32_t pending_allocations =
      membership->pending_allocations.slot_count;
  const uint32_t total = membership->provisioned_count +
                         membership->slot_count + pending_allocations;
  iree_slim_mutex_unlock(&membership->slots_mutex);
  amdf_status_t status = AMDF_STATUS_OK;
  bool ready = pending_allocations == 0;
  uint32_t completed = 0;
  for (uint32_t i = 0;
       i < membership->provisioned_count && amdf_status_is_ok(status); ++i) {
    const bool queue_ready = iree_hal_amd_gpu_queue_membership_step_failure(
        membership, membership->provisioned[i], phase, code, i, completed,
        total, &status);
    completed += queue_ready;
    ready &= queue_ready;
  }
  for (iree_hal_amd_gpu_queue_slot_t* slot = head;
       slot && amdf_status_is_ok(status); slot = slot->next) {
    iree_slim_mutex_lock(&membership->slots_mutex);
    const bool pending =
        slot->state == IREE_HAL_AMD_GPU_QUEUE_SLOT_CONSTRUCTING ||
        slot->state == IREE_HAL_AMD_GPU_QUEUE_SLOT_REMOVING ||
        slot->borrowers != 0;
    const bool already_closed = phase == IREE_HAL_AMD_GPU_FAILURE_CLOSING &&
                                !iree_hal_amd_gpu_queue_slot_can_notify(slot);
    iree_hal_queue_t* queue = pending || already_closed ? NULL : slot->queue;
    if (queue) {
      ++slot->borrowers;
    }
    iree_slim_mutex_unlock(&membership->slots_mutex);
    // A slow native call on one coordinate cannot prevent closing or stopping
    // the others. It still prevents this phase's overall ownership proof.
    ready &= !pending;
    if (queue) {
      const bool queue_ready = iree_hal_amd_gpu_queue_membership_step_failure(
          membership, queue, phase, code, slot->ordinal, completed, total,
          &status);
      completed += queue_ready;
      ready &= queue_ready;
      iree_hal_amd_gpu_queue_slot_return(slot);
    } else if (!pending) {
      ++completed;
    }
  }
  if (ready || !amdf_status_is_ok(status)) {
    *out_status = status;
    return true;
  }
  return false;
}

static void iree_hal_amd_gpu_queue_membership_preserve_released(
    iree_hal_amd_gpu_queue_membership_t* membership) {
  iree_slim_mutex_lock(&membership->mutex);
  iree_slim_mutex_lock(&membership->slots_mutex);
  for (iree_hal_amd_gpu_queue_slot_t* slot = membership->slots; slot;
       slot = slot->next) {
    if (slot->state == IREE_HAL_AMD_GPU_QUEUE_SLOT_DRAINING ||
        slot->state == IREE_HAL_AMD_GPU_QUEUE_SLOT_QUIESCING ||
        slot->state == IREE_HAL_AMD_GPU_QUEUE_SLOT_REMOVING) {
      slot->state = IREE_HAL_AMD_GPU_QUEUE_SLOT_PRESERVED;
      iree_atomic_fetch_sub(&membership->draining_count, 1,
                            iree_memory_order_release);
    }
  }
  iree_slim_mutex_unlock(&membership->slots_mutex);
  iree_slim_mutex_unlock(&membership->mutex);
  iree_atomic_store(&membership->context->cleanup_blocked, 1,
                    iree_memory_order_relaxed);
  iree_notification_post(&membership->notification, IREE_ALL_WAITERS);
}

void iree_hal_amd_gpu_queue_membership_finish_failure(
    iree_hal_amd_gpu_queue_membership_t* membership, amdf_status_t status) {
  for (;;) {
    if (amdf_status_is_ok(status)) {
      while (iree_atomic_load(&membership->draining_count,
                              iree_memory_order_acquire)) {
        amdf_status_t retirement_status = AMDF_STATUS_OK;
        const iree_hal_amd_gpu_queue_retirement_result_t result =
            iree_hal_amd_gpu_queue_membership_retire_one(membership, true,
                                                         &retirement_status);
        IREE_ASSERT(result == IREE_HAL_AMD_GPU_QUEUE_RETIREMENT_COMPLETE,
                    "terminal queue proof must leave no lifecycle borrower");
        if (result != IREE_HAL_AMD_GPU_QUEUE_RETIREMENT_COMPLETE) {
          status = amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
          break;
        }
        if (!amdf_status_is_ok(retirement_status)) {
          status = retirement_status;
          break;
        }
      }
    }
    if (!amdf_status_is_ok(status)) {
      iree_hal_amd_gpu_queue_membership_preserve_released(membership);
    }

    // Serialize the zero-count observation with final release. A release
    // before this publication is retired above; one after it belongs to the
    // final device owner after the completion worker joins.
    iree_slim_mutex_lock(&membership->mutex);
    if (!iree_atomic_load(&membership->draining_count,
                          iree_memory_order_acquire)) {
      membership->terminal.status = status;
      iree_atomic_store(&membership->terminal.completed, 1,
                        iree_memory_order_release);
      iree_slim_mutex_unlock(&membership->mutex);
      break;
    }
    iree_slim_mutex_unlock(&membership->mutex);
  }
  iree_notification_post(&membership->notification, IREE_ALL_WAITERS);
}

bool iree_hal_amd_gpu_queue_membership_finish_device_release(
    iree_hal_amd_gpu_queue_membership_t* membership) {
  const bool terminal = iree_atomic_load(&membership->terminal.completed,
                                         iree_memory_order_acquire);
  if (iree_atomic_load(&membership->draining_count,
                       iree_memory_order_acquire)) {
    if (terminal && amdf_status_is_ok(membership->terminal.status)) {
      amdf_status_t status = AMDF_STATUS_OK;
      while (amdf_status_is_ok(status) &&
             iree_atomic_load(&membership->draining_count,
                              iree_memory_order_acquire)) {
        const iree_hal_amd_gpu_queue_retirement_result_t result =
            iree_hal_amd_gpu_queue_membership_retire_one(membership, true,
                                                         &status);
        IREE_ASSERT(result == IREE_HAL_AMD_GPU_QUEUE_RETIREMENT_COMPLETE,
                    "joined terminal queue must have no lifecycle borrower");
        if (result != IREE_HAL_AMD_GPU_QUEUE_RETIREMENT_COMPLETE) {
          status = amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
        }
      }
      if (!amdf_status_is_ok(status)) {
        iree_hal_amd_gpu_queue_membership_preserve_released(membership);
      }
    } else {
      IREE_ASSERT(terminal,
                  "healthy completion must retire every released queue");
      iree_hal_amd_gpu_queue_membership_preserve_released(membership);
    }
  }
  return iree_hal_amd_gpu_queue_membership_is_empty(membership);
}

amdf_status_t iree_hal_amd_gpu_queue_membership_trim(
    iree_hal_amd_gpu_queue_membership_t* membership) {
  amdf_status_t status = AMDF_STATUS_OK;
  for (uint32_t i = 0;
       i < membership->provisioned_count && amdf_status_is_ok(status); ++i) {
    iree_hal_queue_t* queue = membership->provisioned[i];
    const iree_hal_amd_gpu_queue_lifecycle_t* lifecycle =
        iree_hal_amd_gpu_queue_lifecycle(queue);
    if (lifecycle->is_closed(queue)) {
      continue;
    }
    if (lifecycle->trim_scratch) {
      status = lifecycle->trim_scratch(queue);
    }
    lifecycle->trim(queue);
  }
  iree_slim_mutex_lock(&membership->slots_mutex);
  iree_hal_amd_gpu_queue_slot_t* head = membership->slots;
  iree_slim_mutex_unlock(&membership->slots_mutex);
  for (iree_hal_amd_gpu_queue_slot_t* slot = head; slot; slot = slot->next) {
    iree_slim_mutex_lock(&membership->slots_mutex);
    iree_hal_queue_t* queue = iree_hal_amd_gpu_queue_slot_borrow_locked(slot);
    const bool vacant = slot->state == IREE_HAL_AMD_GPU_QUEUE_SLOT_VACANT &&
                        slot->borrowers == 0;
    if (vacant) {
      ++slot->borrowers;
    }
    iree_slim_mutex_unlock(&membership->slots_mutex);
    if (queue) {
      if (iree_hal_amd_gpu_queue_lifecycle(queue)->trim_scratch &&
          amdf_status_is_ok(status)) {
        status = iree_hal_amd_gpu_queue_lifecycle(queue)->trim_scratch(queue);
      }
      iree_hal_amd_gpu_queue_lifecycle(queue)->trim(queue);
    } else if (vacant) {
      iree_hal_amd_gpu_signal_cache_trim(membership->context, 0,
                                         &slot->signals);
    }
    if (queue || vacant) {
      iree_hal_amd_gpu_queue_slot_return(slot);
    }
  }
  return status;
}
