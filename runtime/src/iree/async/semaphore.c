// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/async/semaphore.h"

#include "iree/async/frontier.h"
#include "iree/base/api.h"
#include "iree/base/threading/mutex.h"
#include "iree/base/threading/notification.h"
#include "iree/base/threading/processor.h"

//===----------------------------------------------------------------------===//
// Semaphore implementation
//===----------------------------------------------------------------------===//

// Tentative definition; full definition at end of section.
static const iree_async_semaphore_vtable_t iree_async_semaphore_default_vtable;

// The checked allocation layout places the initial index immediately after the
// frontier. Keeping it out of the header preserves embedded native hot fields.
static iree_async_semaphore_timepoint_entry_t*
iree_async_semaphore_inline_timepoints(iree_async_semaphore_t* semaphore) {
  static_assert(iree_alignof(iree_async_frontier_entry_t) >=
                    iree_alignof(iree_async_semaphore_timepoint_entry_t),
                "frontier entries must align the trailing timepoint index");
  return (
      iree_async_semaphore_timepoint_entry_t*)(semaphore->frontier->entries +
                                               semaphore->frontier_capacity);
}

IREE_API_EXPORT void iree_async_semaphore_initialize(
    const iree_async_semaphore_vtable_t* vtable,
    iree_async_proactor_t* proactor, uint64_t initial_value,
    iree_host_size_t frontier_offset, uint8_t frontier_capacity,
    iree_allocator_t allocator, iree_async_semaphore_t* out_semaphore) {
  IREE_ASSERT_ARGUMENT(vtable);
  IREE_ASSERT_ARGUMENT(proactor);
  IREE_ASSERT_ARGUMENT(out_semaphore);
  iree_atomic_ref_count_init(&out_semaphore->ref_count);
  out_semaphore->vtable = vtable;
  out_semaphore->allocator = allocator;
  out_semaphore->proactor = proactor;
  iree_atomic_store(&out_semaphore->timeline_value, (int64_t)initial_value,
                    iree_memory_order_release);
  iree_atomic_store(&out_semaphore->last_untainted_value,
                    (int64_t)initial_value, iree_memory_order_release);
  iree_slim_mutex_initialize(&out_semaphore->mutex);
  iree_atomic_store(&out_semaphore->failure_status, 0,
                    iree_memory_order_release);
  out_semaphore->frontier_capacity = frontier_capacity;
  out_semaphore->frontier =
      (iree_async_frontier_t*)((uint8_t*)out_semaphore + frontier_offset);
  iree_async_frontier_initialize(out_semaphore->frontier, 0);
  out_semaphore->timepoints.entries =
      iree_async_semaphore_inline_timepoints(out_semaphore);
  out_semaphore->timepoints.count = 0;
  out_semaphore->timepoints.capacity =
      IREE_ASYNC_SEMAPHORE_INLINE_TIMEPOINT_CAPACITY;
}

IREE_API_EXPORT void iree_async_semaphore_retain(
    iree_async_semaphore_t* semaphore) {
  if (semaphore) {
    iree_atomic_ref_count_inc(&semaphore->ref_count);
  }
}

IREE_API_EXPORT void iree_async_semaphore_release(
    iree_async_semaphore_t* semaphore) {
  if (semaphore && iree_atomic_ref_count_dec(&semaphore->ref_count) == 1) {
    semaphore->vtable->destroy(semaphore);
  }
}

// Detaches all pending timepoints in one pass without heap repair. Every member
// is marked detached under the mutex before callbacks or cancellation can run.
static iree_async_semaphore_timepoint_t* iree_async_semaphore_detach_all_locked(
    iree_async_semaphore_t* semaphore) {
  iree_async_semaphore_timepoint_t* head = NULL;
  for (iree_host_size_t i = 0; i < semaphore->timepoints.count; ++i) {
    iree_async_semaphore_timepoint_t* timepoint =
        semaphore->timepoints.entries[i].timepoint;
    timepoint->heap_index = IREE_HOST_SIZE_MAX;
    timepoint->next = head;
    head = timepoint;
  }
  semaphore->timepoints.count = 0;
  return head;
}

// Dispatches a detached timepoint list, firing each callback with the given
// |status|. Each callback takes ownership of its clone; this function does not
// take ownership of |status|.
// Must be called WITHOUT the semaphore's lock held.
static void iree_async_semaphore_dispatch_detached(
    iree_async_semaphore_timepoint_t* head, const iree_status_t status) {
  while (head != NULL) {
    iree_async_semaphore_timepoint_t* next = head->next;
    head->next = NULL;
    head->callback(head->user_data, head, iree_status_clone(status));
    head = next;
  }
}

IREE_API_EXPORT void iree_async_semaphore_deinitialize(
    iree_async_semaphore_t* semaphore) {
  IREE_ASSERT_ARGUMENT(semaphore);

  // Detach all pending timepoints under lock.
  iree_slim_mutex_lock(&semaphore->mutex);
  iree_async_semaphore_timepoint_t* pending =
      iree_async_semaphore_detach_all_locked(semaphore);
  iree_slim_mutex_unlock(&semaphore->mutex);

  // Dispatch outside lock with CANCELLED status.
  iree_status_t cancelled =
      iree_make_status(IREE_STATUS_CANCELLED, "semaphore destroyed");
  iree_async_semaphore_dispatch_detached(pending, cancelled);
  iree_status_free(cancelled);

  // Free failure status if set. Deinitialize has exclusive access — no
  // concurrent operations — so relaxed ordering is sufficient.
  iree_status_t failure_status = (iree_status_t)iree_atomic_load(
      &semaphore->failure_status, iree_memory_order_relaxed);
  if (!iree_status_is_ok(failure_status)) {
    iree_status_free(failure_status);
  }

  if (semaphore->timepoints.entries !=
      iree_async_semaphore_inline_timepoints(semaphore)) {
    iree_allocator_free(semaphore->allocator, semaphore->timepoints.entries);
  }
  iree_slim_mutex_deinitialize(&semaphore->mutex);
}

IREE_API_EXPORT iree_status_t iree_async_semaphore_create(
    iree_async_proactor_t* proactor, uint64_t initial_value,
    uint8_t frontier_capacity, iree_allocator_t allocator,
    iree_async_semaphore_t** out_semaphore) {
  IREE_ASSERT_ARGUMENT(proactor);
  IREE_ASSERT_ARGUMENT(out_semaphore);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_semaphore = NULL;

  iree_host_size_t frontier_offset = 0, total_size = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_async_semaphore_layout(sizeof(iree_async_semaphore_t),
                                      frontier_capacity, &frontier_offset,
                                      &total_size));
  iree_async_semaphore_t* semaphore = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(allocator, total_size, (void**)&semaphore));
  iree_async_semaphore_initialize(&iree_async_semaphore_default_vtable,
                                  proactor, initial_value, frontier_offset,
                                  frontier_capacity, allocator, semaphore);

  *out_semaphore = semaphore;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_async_semaphore_default_destroy(
    iree_async_semaphore_t* semaphore) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_allocator_t allocator = semaphore->allocator;
  iree_async_semaphore_deinitialize(semaphore);
  iree_allocator_free(allocator, semaphore);
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_async_semaphore_default_signal(
    iree_async_semaphore_t* semaphore, uint64_t value,
    const iree_async_frontier_t* frontier) {
  // No native signaling for the default implementation — just advance the
  // timeline, merge the frontier, and dispatch timepoints.
  IREE_RETURN_IF_ERROR(
      iree_async_semaphore_advance_timeline(semaphore, value, frontier));
  iree_async_semaphore_dispatch_timepoints(semaphore, value);
  return iree_ok_status();
}

IREE_API_EXPORT uint8_t iree_async_semaphore_query_frontier(
    iree_async_semaphore_t* semaphore, uint8_t capacity,
    iree_async_frontier_t* out_frontier) {
  iree_slim_mutex_lock(&semaphore->mutex);
  uint8_t actual_count = semaphore->frontier->entry_count;
  if (out_frontier != NULL) {
    uint8_t copy_count = actual_count < capacity ? actual_count : capacity;
    iree_async_frontier_initialize(out_frontier, copy_count);
    memcpy(out_frontier->entries, semaphore->frontier->entries,
           copy_count * sizeof(iree_async_frontier_entry_t));
  }
  iree_slim_mutex_unlock(&semaphore->mutex);

  return actual_count;
}

IREE_API_EXPORT void iree_async_semaphore_fail(
    iree_async_semaphore_t* semaphore, iree_status_t status) {
  // First failure wins. Store the original directly — no clone needed.
  // Release semantics ensure the status payload is visible to any thread
  // that loads the pointer with acquire.
  intptr_t expected = 0;
  if (!iree_atomic_compare_exchange_strong(
          &semaphore->failure_status, &expected, (intptr_t)status,
          iree_memory_order_release, iree_memory_order_acquire)) {
    iree_status_free(status);
    return;
  }

  // |status| is now stored in failure_status (owned by the semaphore, freed
  // at deinitialize). dispatch_timepoints_failed borrows it as a template
  // for per-timepoint clones without taking ownership.
  iree_status_code_t status_code = iree_status_code(status);
  iree_async_semaphore_dispatch_timepoints_failed(semaphore, status);

  // Notify hardware backend for device-side failure signaling.
  if (semaphore->vtable->on_fail) {
    semaphore->vtable->on_fail(semaphore, status_code);
  }
}

// Grows only when all slots are occupied. The heap owns one contiguous index;
// caller-owned timepoints never move and no per-timepoint nodes are allocated.
static iree_status_t iree_async_semaphore_grow_timepoints_locked(
    iree_async_semaphore_t* semaphore) {
  const iree_host_size_t maximum_capacity =
      iree_min(UINT32_MAX, IREE_HOST_SIZE_MAX /
                               sizeof(iree_async_semaphore_timepoint_entry_t));
  if (semaphore->timepoints.capacity > maximum_capacity / 2) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "semaphore pending index capacity exhausted");
  }
  const uint32_t capacity = semaphore->timepoints.capacity * 2;
  const iree_host_size_t allocation_size =
      capacity * sizeof(iree_async_semaphore_timepoint_entry_t);
  iree_async_semaphore_timepoint_entry_t* entries = NULL;
  if (semaphore->timepoints.entries ==
      iree_async_semaphore_inline_timepoints(semaphore)) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
        semaphore->allocator, allocation_size, (void**)&entries));
    memcpy(entries, semaphore->timepoints.entries,
           IREE_ASYNC_SEMAPHORE_INLINE_TIMEPOINT_CAPACITY * sizeof(entries[0]));
  } else {
    entries = semaphore->timepoints.entries;
    IREE_RETURN_IF_ERROR(iree_allocator_realloc(
        semaphore->allocator, allocation_size, (void**)&entries));
  }
  semaphore->timepoints.entries = entries;
  semaphore->timepoints.capacity = capacity;
  return iree_ok_status();
}

// Fills a vacant slot by moving only indexed ancestors. Every moved callback's
// slot is updated here, so cancellation never has to rediscover membership.
static void iree_async_semaphore_timepoint_sift_up(
    iree_async_semaphore_timepoint_entry_t* entries, iree_host_size_t index,
    iree_async_semaphore_timepoint_entry_t entry) {
  while (index > 0) {
    const iree_host_size_t parent = (index - 1) / 4;
    if (entries[parent].minimum_value <= entry.minimum_value) {
      break;
    }
    entries[index] = entries[parent];
    entries[index].timepoint->heap_index = index;
    index = parent;
  }
  entries[index] = entry;
  entry.timepoint->heap_index = index;
}

// Compares adjacent keys instead of following pointers into callback storage.
// Capacity is bounded by sizeof(entry), so computing four child slots cannot
// overflow even for the largest representable allocation.
static void iree_async_semaphore_timepoint_sift_down(
    iree_async_semaphore_timepoint_entry_t* entries, iree_host_size_t count,
    iree_host_size_t index, iree_async_semaphore_timepoint_entry_t entry) {
  for (iree_host_size_t child = index * 4 + 1; child < count;
       child = index * 4 + 1) {
    const iree_host_size_t child_end = iree_min(child + 4, count);
    for (iree_host_size_t sibling = child + 1; sibling < child_end; ++sibling) {
      if (entries[sibling].minimum_value < entries[child].minimum_value) {
        child = sibling;
      }
    }
    if (entry.minimum_value <= entries[child].minimum_value) {
      break;
    }
    entries[index] = entries[child];
    entries[index].timepoint->heap_index = index;
    index = child;
  }
  entries[index] = entry;
  entry.timepoint->heap_index = index;
}

// Removes a known member and repairs one heap path. The detached marker is
// stable through callback dispatch and observed only under the owning mutex.
static void iree_async_semaphore_remove_timepoint_locked(
    iree_async_semaphore_t* semaphore,
    iree_async_semaphore_timepoint_t* timepoint) {
  const iree_host_size_t index = timepoint->heap_index;
  const iree_host_size_t count = --semaphore->timepoints.count;
  iree_async_semaphore_timepoint_entry_t* entries =
      semaphore->timepoints.entries;
  if (index != count) {
    const iree_async_semaphore_timepoint_entry_t entry = entries[count];
    if (index > 0 &&
        entry.minimum_value < entries[(index - 1) / 4].minimum_value) {
      iree_async_semaphore_timepoint_sift_up(entries, index, entry);
    } else {
      iree_async_semaphore_timepoint_sift_down(entries, count, index, entry);
    }
  }
  timepoint->heap_index = IREE_HOST_SIZE_MAX;
}

IREE_API_EXPORT iree_status_t iree_async_semaphore_acquire_timepoint(
    iree_async_semaphore_t* semaphore, uint64_t minimum_value,
    iree_async_semaphore_timepoint_t* timepoint) {
  timepoint->semaphore = semaphore;
  timepoint->minimum_value = minimum_value;
  timepoint->next = NULL;
  timepoint->heap_index = IREE_HOST_SIZE_MAX;

  // Immediate completion needs neither index storage nor the mutex.
  iree_status_t failure = (iree_status_t)iree_atomic_load(
      &semaphore->failure_status, iree_memory_order_acquire);
  if (!iree_status_is_ok(failure)) {
    timepoint->callback(timepoint->user_data, timepoint,
                        iree_status_clone(failure));
    return iree_ok_status();
  }
  uint64_t current_value =
      iree_async_semaphore_query_published_value(semaphore);
  if (current_value >= minimum_value) {
    timepoint->callback(timepoint->user_data, timepoint, iree_ok_status());
    return iree_ok_status();
  }

  iree_slim_mutex_lock(&semaphore->mutex);

  // Dispatch detaches satisfied timepoints under this mutex after publication.
  // Either this check sees the value or dispatch sees the new timepoint.
  current_value = iree_async_semaphore_query_published_value(semaphore);
  if (current_value >= minimum_value) {
    iree_slim_mutex_unlock(&semaphore->mutex);
    timepoint->callback(timepoint->user_data, timepoint, iree_ok_status());
    return iree_ok_status();
  }
  failure = (iree_status_t)iree_atomic_load(&semaphore->failure_status,
                                            iree_memory_order_acquire);
  if (!iree_status_is_ok(failure)) {
    iree_slim_mutex_unlock(&semaphore->mutex);
    timepoint->callback(timepoint->user_data, timepoint,
                        iree_status_clone(failure));
    return iree_ok_status();
  }

  iree_status_t status = iree_ok_status();
  if (semaphore->timepoints.count == semaphore->timepoints.capacity) {
    status = iree_async_semaphore_grow_timepoints_locked(semaphore);
  }
  if (iree_status_is_ok(status)) {
    const iree_async_semaphore_timepoint_entry_t entry = {
        .minimum_value = minimum_value,
        .timepoint = timepoint,
    };
    iree_async_semaphore_timepoint_sift_up(
        semaphore->timepoints.entries, semaphore->timepoints.count++, entry);
  }
  iree_slim_mutex_unlock(&semaphore->mutex);
  return status;
}

IREE_API_EXPORT bool iree_async_semaphore_cancel_timepoint(
    iree_async_semaphore_t* semaphore,
    iree_async_semaphore_timepoint_t* timepoint) {
  iree_slim_mutex_lock(&semaphore->mutex);
  const bool pending = timepoint->semaphore == semaphore &&
                       timepoint->heap_index != IREE_HOST_SIZE_MAX;
  if (pending) {
    iree_async_semaphore_remove_timepoint_locked(semaphore, timepoint);
  }
  iree_slim_mutex_unlock(&semaphore->mutex);
  return pending;
}

//===----------------------------------------------------------------------===//
// Resolve (wait_source callback bridge)
//===----------------------------------------------------------------------===//

// Heap-allocated wrapper bridging a timepoint callback to a wait_source
// resolve callback. Freed when the timepoint fires.
typedef struct iree_async_semaphore_resolve_state_t {
  iree_async_semaphore_timepoint_t timepoint;
  iree_wait_source_resolve_callback_t callback;
  void* user_data;
} iree_async_semaphore_resolve_state_t;

static void iree_async_semaphore_resolve_timepoint_callback(
    void* user_data, iree_async_semaphore_timepoint_t* timepoint,
    iree_status_t status) {
  iree_async_semaphore_resolve_state_t* state =
      (iree_async_semaphore_resolve_state_t*)user_data;
  iree_wait_source_resolve_callback_t callback = state->callback;
  void* callback_user_data = state->user_data;
  iree_allocator_free(iree_allocator_system(), state);
  callback(callback_user_data, status);
}

IREE_API_EXPORT iree_status_t iree_async_semaphore_resolve(
    iree_async_semaphore_t* semaphore, uint64_t minimum_value,
    iree_timeout_t timeout, iree_wait_source_resolve_callback_t callback,
    void* user_data) {
  IREE_ASSERT_ARGUMENT(callback);
  (void)timeout;  // Async — caller manages deadlines externally.

  // Fast path: check for immediate failure without allocation.
  iree_status_t failure = (iree_status_t)iree_atomic_load(
      &semaphore->failure_status, iree_memory_order_acquire);
  if (IREE_UNLIKELY(!iree_status_is_ok(failure))) {
    callback(user_data, iree_status_clone(failure));
    return iree_ok_status();
  }

  // Fast path: check for immediate satisfaction without allocation.
  uint64_t current_value = (uint64_t)iree_atomic_load(
      &semaphore->timeline_value, iree_memory_order_acquire);
  if (current_value >= minimum_value) {
    callback(user_data, iree_ok_status());
    return iree_ok_status();
  }

  // Slow path: allocate wrapper and register timepoint.
  iree_async_semaphore_resolve_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(iree_allocator_system(),
                                             sizeof(*state), (void**)&state));
  state->callback = callback;
  state->user_data = user_data;
  state->timepoint.callback = iree_async_semaphore_resolve_timepoint_callback;
  state->timepoint.user_data = state;
  iree_status_t status = iree_async_semaphore_acquire_timepoint(
      semaphore, minimum_value, &state->timepoint);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(iree_allocator_system(), state);
  }
  return status;
}

static const iree_async_semaphore_vtable_t iree_async_semaphore_default_vtable =
    {
        .destroy = iree_async_semaphore_default_destroy,
        .query = iree_async_semaphore_query_published_value,
        .signal = iree_async_semaphore_default_signal,
        // on_fail: NULL — no hardware cleanup needed for software semaphores.
};

//===----------------------------------------------------------------------===//
// Semaphore linking (caller-owned relay)
//===----------------------------------------------------------------------===//

// Built-in timepoint callback for semaphore links. Signals the target on
// success or propagates the failure status to the target.
static void iree_async_semaphore_link_callback(
    void* user_data, iree_async_semaphore_timepoint_t* base_timepoint,
    iree_status_t status) {
  (void)user_data;
  iree_async_semaphore_link_t* link =
      (iree_async_semaphore_link_t*)base_timepoint;
  if (iree_status_is_ok(status)) {
    // Relay signal to target. Each timeline value must be signaled exactly
    // once — if the target is already at or past signal_value, it indicates a
    // structural error (duplicate signal or misconfigured link). Propagate the
    // error by failing the target semaphore so waiters get a proper diagnostic.
    iree_status_t signal_status =
        iree_async_semaphore_signal(link->target, link->signal_value, NULL);
    if (IREE_UNLIKELY(!iree_status_is_ok(signal_status))) {
      iree_async_semaphore_fail(link->target, signal_status);
    }
  } else {
    // Source failed or was cancelled — propagate to target. Takes ownership of
    // status (stores via CAS or frees if target already failed).
    iree_async_semaphore_fail(link->target, status);
  }
}

IREE_API_EXPORT iree_status_t
iree_async_semaphore_link(iree_async_semaphore_t* source, uint64_t source_value,
                          iree_async_semaphore_t* target, uint64_t target_value,
                          iree_async_semaphore_link_t* out_link) {
  IREE_ASSERT_ARGUMENT(source);
  IREE_ASSERT_ARGUMENT(target);
  IREE_ASSERT_ARGUMENT(out_link);
  out_link->target = target;
  out_link->signal_value = target_value;
  out_link->timepoint.callback = iree_async_semaphore_link_callback;
  out_link->timepoint.user_data = NULL;
  return iree_async_semaphore_acquire_timepoint(source, source_value,
                                                &out_link->timepoint);
}

IREE_API_EXPORT bool iree_async_semaphore_unlink(
    iree_async_semaphore_link_t* link) {
  IREE_ASSERT_ARGUMENT(link);
  return iree_async_semaphore_cancel_timepoint(link->timepoint.semaphore,
                                               &link->timepoint);
}

//===----------------------------------------------------------------------===//
// Tainting API
//===----------------------------------------------------------------------===//

IREE_API_EXPORT bool iree_async_semaphore_is_value_tainted(
    iree_async_semaphore_t* semaphore, uint64_t value) {
  uint64_t untainted = (uint64_t)iree_atomic_load(
      &semaphore->last_untainted_value, iree_memory_order_acquire);
  return value > untainted;
}

IREE_API_EXPORT void iree_async_semaphore_mark_tainted_above(
    iree_async_semaphore_t* semaphore, uint64_t threshold) {
  // The watermark only decreases (marking more values as tainted).
  // Use CAS loop to ensure we never increase the watermark.
  // We store uint64 values as bit patterns in int64_t atomics.
  int64_t current_raw = 0;
  do {
    current_raw = iree_atomic_load(&semaphore->last_untainted_value,
                                   iree_memory_order_acquire);
    if (threshold >= (uint64_t)current_raw) {
      return;  // Already at or below threshold, nothing to do.
    }
  } while (!iree_atomic_compare_exchange_weak(
      &semaphore->last_untainted_value, &current_raw, (int64_t)threshold,
      iree_memory_order_release, iree_memory_order_relaxed));
}

typedef enum iree_async_semaphore_signal_mode_e {
  IREE_ASYNC_SEMAPHORE_ADVANCE_TIMELINE,
  IREE_ASYNC_SEMAPHORE_SIGNAL_UNTAINTED,
  IREE_ASYNC_SEMAPHORE_PUBLISH_UNTAINTED,
} iree_async_semaphore_signal_mode_t;

// Compare unsigned timeline values even though the atomic stores signed bits.
// A failed compare-exchange supplies the new current value for the next try.
static inline bool iree_async_semaphore_try_advance(
    iree_atomic_int64_t* counter, int64_t current, uint64_t value) {
  bool advanced = false;
  while (!advanced && (uint64_t)current < value) {
    advanced = iree_atomic_compare_exchange_weak(
        counter, &current, (int64_t)value, iree_memory_order_acq_rel,
        iree_memory_order_acquire);
  }
  return advanced;
}

static inline iree_status_t iree_async_semaphore_publish(
    iree_async_semaphore_t* semaphore, uint64_t value,
    const iree_async_frontier_t* frontier,
    iree_async_semaphore_signal_mode_t mode) {
  const int64_t current =
      iree_atomic_load(&semaphore->timeline_value, iree_memory_order_acquire);
  const bool needs_merge =
      (uint64_t)current < value && frontier && frontier->entry_count > 0;

  // A wait can observe the value as soon as the compare-exchange succeeds.
  // Holding the frontier mutex across publication orders a subsequent query
  // after the merge. Value-only advances and late observers need no lock.
  if (needs_merge) {
    iree_slim_mutex_lock(&semaphore->mutex);
  }
  iree_status_t failure = (iree_status_t)iree_atomic_load(
      &semaphore->failure_status, iree_memory_order_acquire);
  const bool advanced = iree_status_is_ok(failure) &&
                        iree_async_semaphore_try_advance(
                            &semaphore->timeline_value, current, value);
  bool merged = true;
  if (needs_merge) {
    if (advanced) {
      merged = iree_async_frontier_merge(
          semaphore->frontier, semaphore->frontier_capacity, frontier);
    }
    iree_slim_mutex_unlock(&semaphore->mutex);
  }

  if (advanced && mode == IREE_ASYNC_SEMAPHORE_PUBLISH_UNTAINTED) {
    // A terminal failure can race native completion independently of the lock.
    failure = (iree_status_t)iree_atomic_load(&semaphore->failure_status,
                                              iree_memory_order_acquire);
  }
  if (IREE_UNLIKELY(!iree_status_is_ok(failure))) {
    return iree_status_clone(failure);
  }
  if (!advanced) {
    if (mode == IREE_ASYNC_SEMAPHORE_PUBLISH_UNTAINTED) {
      return iree_ok_status();
    }
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "semaphore already signaled past %" PRIu64, value);
  }
  if (mode != IREE_ASYNC_SEMAPHORE_ADVANCE_TIMELINE) {
    // On overflow the old frontier remains a lower bound and the completion
    // stays tainted. Only a complete merge can advance the watermark.
    if (merged) {
      const int64_t watermark = iree_atomic_load(
          &semaphore->last_untainted_value, iree_memory_order_acquire);
      iree_async_semaphore_try_advance(&semaphore->last_untainted_value,
                                       watermark, value);
    }
    iree_async_semaphore_dispatch_timepoints(semaphore, value);
  }
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t iree_async_semaphore_signal_untainted(
    iree_async_semaphore_t* semaphore, uint64_t value,
    const iree_async_frontier_t* frontier) {
  return iree_async_semaphore_publish(semaphore, value, frontier,
                                      IREE_ASYNC_SEMAPHORE_SIGNAL_UNTAINTED);
}

IREE_API_EXPORT iree_status_t iree_async_semaphore_publish_untainted(
    iree_async_semaphore_t* semaphore, uint64_t value,
    const iree_async_frontier_t* frontier) {
  return iree_async_semaphore_publish(semaphore, value, frontier,
                                      IREE_ASYNC_SEMAPHORE_PUBLISH_UNTAINTED);
}

IREE_API_EXPORT bool iree_async_semaphore_merge_frontier(
    iree_async_semaphore_t* semaphore, const iree_async_frontier_t* frontier) {
  IREE_ASSERT_ARGUMENT(frontier);
  if (frontier->entry_count == 0) {
    return true;
  }
  iree_slim_mutex_lock(&semaphore->mutex);
  bool merged = iree_async_frontier_merge(
      semaphore->frontier, semaphore->frontier_capacity, frontier);
  iree_slim_mutex_unlock(&semaphore->mutex);
  return merged;
}

IREE_API_EXPORT uint64_t
iree_async_semaphore_query_untainted_value(iree_async_semaphore_t* semaphore) {
  return (uint64_t)iree_atomic_load(&semaphore->last_untainted_value,
                                    iree_memory_order_acquire);
}

//===----------------------------------------------------------------------===//
// HAL composition helpers
//===----------------------------------------------------------------------===//

IREE_API_EXPORT iree_status_t iree_async_semaphore_advance_timeline(
    iree_async_semaphore_t* semaphore, uint64_t value,
    const iree_async_frontier_t* frontier) {
  return iree_async_semaphore_publish(semaphore, value, frontier,
                                      IREE_ASYNC_SEMAPHORE_ADVANCE_TIMELINE);
}

IREE_API_EXPORT void iree_async_semaphore_dispatch_timepoints(
    iree_async_semaphore_t* semaphore, uint64_t value) {
  // Phase 1: collect satisfied timepoints under lock.
  iree_async_semaphore_timepoint_t* satisfied_head = NULL;
  iree_async_semaphore_timepoint_t** satisfied_tail = &satisfied_head;

  iree_slim_mutex_lock(&semaphore->mutex);

  while (semaphore->timepoints.count > 0 &&
         semaphore->timepoints.entries[0].minimum_value <= value) {
    iree_async_semaphore_timepoint_t* timepoint =
        semaphore->timepoints.entries[0].timepoint;
    iree_async_semaphore_remove_timepoint_locked(semaphore, timepoint);
    *satisfied_tail = timepoint;
    satisfied_tail = &timepoint->next;
  }

  iree_slim_mutex_unlock(&semaphore->mutex);

  // Phase 2: dispatch without any lock held. Callbacks may signal other
  // semaphores, perform work, or do anything that would deadlock under lock.
  iree_async_semaphore_dispatch_detached(satisfied_head, iree_ok_status());
}

IREE_API_EXPORT void iree_async_semaphore_dispatch_timepoints_failed(
    iree_async_semaphore_t* semaphore, const iree_status_t status) {
  iree_slim_mutex_lock(&semaphore->mutex);
  iree_async_semaphore_timepoint_t* pending =
      iree_async_semaphore_detach_all_locked(semaphore);
  iree_slim_mutex_unlock(&semaphore->mutex);

  // Dispatch outside lock with failure status (cloned for each callback).
  iree_async_semaphore_dispatch_detached(pending, status);
}

//===----------------------------------------------------------------------===//
// Multi-wait
//===----------------------------------------------------------------------===//

// A wait can resolve before all callbacks give back their storage. Only the
// transition to FINAL requires a handoff between the last callback and caller.
enum iree_async_multi_wait_phase_e {
  IREE_ASYNC_MULTI_WAIT_PENDING_ALL,
  IREE_ASYNC_MULTI_WAIT_PENDING_ANY,
  IREE_ASYNC_MULTI_WAIT_READY,
  IREE_ASYNC_MULTI_WAIT_FINAL,
};

typedef struct iree_async_multi_wait_state_t {
  // One delivery per input. Cancellation returns any undelivered inputs.
  iree_atomic_intptr_t pending_count;
  // First owned callback failure, transferred to the caller on resolution.
  iree_atomic_intptr_t failure_status;
  // Monotonic: pending -> (optional early result) -> final handoff.
  iree_atomic_int32_t phase;
  // Acquired first by the last callback, then by the caller observing FINAL.
  iree_slim_mutex_t handoff;
  // One caller may sleep for a result and again to join detached callbacks.
  iree_notification_t notification;
} iree_async_multi_wait_state_t;

static void iree_async_multi_wait_timepoint_callback(
    void* user_data, iree_async_semaphore_timepoint_t* timepoint,
    iree_status_t status) {
  iree_async_multi_wait_state_t* state =
      (iree_async_multi_wait_state_t*)user_data;
  const bool failed = !iree_status_is_ok(status);
  if (IREE_UNLIKELY(failed)) {
    intptr_t expected = 0;
    if (!iree_atomic_compare_exchange_strong(
            &state->failure_status, &expected, (intptr_t)status,
            iree_memory_order_release, iree_memory_order_relaxed)) {
      iree_status_free(status);
    }
  }

  // The first ANY result or failure can wake the caller to cancel pending
  // peers. Retain this delivery until after the early post so even a caller
  // that cancels every peer cannot release our storage.
  int32_t phase = iree_atomic_load(&state->phase, iree_memory_order_relaxed);
  if ((phase == IREE_ASYNC_MULTI_WAIT_PENDING_ANY ||
       (phase == IREE_ASYNC_MULTI_WAIT_PENDING_ALL && failed)) &&
      iree_atomic_compare_exchange_strong(
          &state->phase, &phase, IREE_ASYNC_MULTI_WAIT_READY,
          iree_memory_order_release, iree_memory_order_relaxed)) {
    iree_notification_post(&state->notification, 1);
  }

  // This is every non-final callback's last access, even if an early post
  // is still in flight. Only the last callback takes the handoff, and it
  // always acquires it before the caller can.
  if (iree_atomic_fetch_sub(&state->pending_count, 1,
                            iree_memory_order_acq_rel) == 1) {
    iree_slim_mutex_lock(&state->handoff);
    iree_atomic_store(&state->phase, IREE_ASYNC_MULTI_WAIT_FINAL,
                      iree_memory_order_release);
    iree_notification_post(&state->notification, 1);
    iree_slim_mutex_unlock(&state->handoff);
  }
}

static bool iree_async_multi_wait_for_phase(
    iree_async_multi_wait_state_t* state, int32_t minimum_phase,
    iree_duration_t spin_ns, iree_time_t deadline_ns) {
  while (iree_atomic_load(&state->phase, iree_memory_order_acquire) <
         minimum_phase) {
    const iree_wait_token_t token =
        iree_notification_prepare_wait(&state->notification);
    if (iree_atomic_load(&state->phase, iree_memory_order_acquire) >=
        minimum_phase) {
      iree_notification_cancel_wait(&state->notification);
      break;
    }
    if (!iree_notification_commit_wait(&state->notification, token, spin_ns,
                                       deadline_ns) &&
        deadline_ns != IREE_TIME_INFINITE_FUTURE) {
      return false;
    }
  }
  return true;
}

static void iree_async_multi_wait_join(
    iree_async_multi_wait_state_t* state,
    iree_async_semaphore_timepoint_t* timepoints, iree_host_size_t count,
    iree_host_size_t registered_count) {
  // A fulfilled ALL owns no index entries. An early result, timeout or
  // registration failure must cancel remaining entries before waiting on
  // callbacks that dispatch may have detached but not yet invoked.
  if (iree_atomic_load(&state->phase, iree_memory_order_acquire) !=
      IREE_ASYNC_MULTI_WAIT_FINAL) {
    intptr_t canceled = (intptr_t)(count - registered_count);
    for (iree_host_size_t i = 0; i < registered_count; ++i) {
      if (iree_async_semaphore_cancel_timepoint(timepoints[i].semaphore,
                                                &timepoints[i])) {
        ++canceled;
      }
    }
    if (canceled &&
        iree_atomic_fetch_sub(&state->pending_count, canceled,
                              iree_memory_order_acq_rel) == canceled) {
      return;  // The caller itself returned the last delivery.
    }
    iree_async_multi_wait_for_phase(state, IREE_ASYNC_MULTI_WAIT_FINAL,
                                    IREE_DURATION_ZERO,
                                    IREE_TIME_INFINITE_FUTURE);
  }

  // FINAL means the last callback has acquired the handoff, but its native
  // wake may still be using the notification. Join that access before the
  // caller's stack can disappear. This is the caller's first acquisition.
  iree_slim_mutex_lock(&state->handoff);
  iree_slim_mutex_unlock(&state->handoff);
}

// Maximum number of semaphores for stack-allocated timepoint storage.
// Covers typical multi-GPU workloads (2-8 devices) without heap allocation.
#define IREE_ASYNC_MULTI_WAIT_INLINE_CAPACITY 8

// Keep timepoint storage off the ready and single-timeline active paths.
static IREE_ATTRIBUTE_NOINLINE iree_status_t iree_async_multi_wait_pending(
    bool wait_all, iree_async_semaphore_t** semaphores,
    const uint64_t* minimum_values, iree_host_size_t count,
    iree_time_t deadline_ns, iree_async_wait_flags_t flags,
    iree_allocator_t allocator) {
  // Each acquired timepoint owns one delivery to the shared stack state.
  iree_async_semaphore_timepoint_t
      inline_timepoints[IREE_ASYNC_MULTI_WAIT_INLINE_CAPACITY];
  iree_async_semaphore_timepoint_t* timepoints = inline_timepoints;
  if (count > IREE_ARRAYSIZE(inline_timepoints)) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array_uninitialized(
        allocator, count, sizeof(timepoints[0]), (void**)&timepoints));
  }

  iree_async_multi_wait_state_t state;
  // A successful storage size check above bounds count to INTPTR_MAX.
  iree_atomic_store(&state.pending_count, (intptr_t)count,
                    iree_memory_order_relaxed);
  iree_atomic_store(&state.failure_status, 0, iree_memory_order_relaxed);
  iree_atomic_store(&state.phase,
                    wait_all || count == 1 ? IREE_ASYNC_MULTI_WAIT_PENDING_ALL
                                           : IREE_ASYNC_MULTI_WAIT_PENDING_ANY,
                    iree_memory_order_relaxed);
  iree_slim_mutex_initialize(&state.handoff);
  iree_notification_initialize(&state.notification);

  // Acquisition may deliver inline. A failed acquisition owns no callback.
  iree_host_size_t registered_count = 0;
  iree_status_t status = iree_ok_status();
  while (registered_count < count && iree_status_is_ok(status)) {
    iree_async_semaphore_timepoint_t* point = &timepoints[registered_count];
    point->callback = iree_async_multi_wait_timepoint_callback;
    point->user_data = &state;
    status = iree_async_semaphore_acquire_timepoint(
        semaphores[registered_count], minimum_values[registered_count], point);
    if (iree_status_is_ok(status)) {
      ++registered_count;
    }
  }

  if (iree_status_is_ok(status)) {
    iree_duration_t spin_ns = IREE_DURATION_ZERO;
    if (iree_any_bit_set(flags, IREE_ASYNC_WAIT_FLAG_ACTIVE)) {
      spin_ns = IREE_DURATION_INFINITE;
    } else if (iree_any_bit_set(flags, IREE_ASYNC_WAIT_FLAG_YIELD)) {
      spin_ns = 500;  // Briefly observe fast signals before blocking.
    }
    if (!iree_async_multi_wait_for_phase(&state, IREE_ASYNC_MULTI_WAIT_READY,
                                         spin_ns, deadline_ns)) {
      status = iree_status_from_code(IREE_STATUS_DEADLINE_EXCEEDED);
    }
  }

  // Select the result before cancellation, including a failure already seen
  // alongside a satisfied ANY. The failure is an owned clone. Later arrivals
  // cannot change the selected result or override a registration error or
  // deadline.
  const bool observed_failure =
      iree_status_is_ok(status) &&
      iree_atomic_load(&state.failure_status, iree_memory_order_acquire) != 0;
  iree_async_multi_wait_join(&state, timepoints, count, registered_count);
  iree_status_t failure_status = (iree_status_t)iree_atomic_load(
      &state.failure_status, iree_memory_order_relaxed);
  if (observed_failure) {
    status = failure_status;
  } else if (!iree_status_is_ok(failure_status)) {
    iree_status_free(failure_status);
  }
  iree_notification_deinitialize(&state.notification);
  iree_slim_mutex_deinitialize(&state.handoff);

  if (timepoints != inline_timepoints) {
    iree_allocator_free(allocator, timepoints);
  }

  return status;
}

// One actively observed timeline is its own completion word. Observe the
// same host publication as an immediate poll. No native query, timepoint,
// or kernel wake is needed on either thread.
static iree_status_t iree_async_semaphore_wait_active(
    iree_async_semaphore_t* semaphore, uint64_t minimum_value,
    iree_time_t deadline_ns) {
  while (iree_async_semaphore_query_published_value(semaphore) <
             minimum_value &&
         iree_async_semaphore_query_status(semaphore) == IREE_STATUS_OK) {
    if (deadline_ns != IREE_TIME_INFINITE_FUTURE &&
        iree_time_now() >= deadline_ns) {
      return iree_status_from_code(IREE_STATUS_DEADLINE_EXCEEDED);
    }
    iree_processor_yield();
  }
  iree_status_t failure = (iree_status_t)iree_atomic_load(
      &semaphore->failure_status, iree_memory_order_acquire);
  return IREE_LIKELY(iree_status_is_ok(failure)) ? iree_ok_status()
                                                 : iree_status_clone(failure);
}

IREE_API_EXPORT iree_status_t iree_async_semaphore_multi_wait(
    iree_async_wait_mode_t wait_mode, iree_async_semaphore_t** semaphores,
    const uint64_t* minimum_values, iree_host_size_t count,
    iree_timeout_t timeout, iree_async_wait_flags_t flags,
    iree_allocator_t allocator) {
  if (count == 0) {
    return iree_ok_status();
  }

  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, (int64_t)count);

  // Resolve ready waits without registering timepoints. Observe failure
  // after the value so a failure sentinel cannot satisfy the wait without
  // its associated status. Even a ready ANY must check every peer for errors.
  const bool poll_only = iree_timeout_is_immediate(timeout);
  const bool wait_all = wait_mode == IREE_ASYNC_WAIT_MODE_ALL;
  iree_host_size_t satisfied_count = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    uint64_t current_value =
        iree_async_semaphore_query_published_value(semaphores[i]);
    iree_status_t failure = (iree_status_t)iree_atomic_load(
        &semaphores[i]->failure_status, iree_memory_order_acquire);
    if (IREE_UNLIKELY(!iree_status_is_ok(failure))) {
      IREE_TRACE_ZONE_END(z0);
      return iree_status_clone(failure);
    }
    if (current_value >= minimum_values[i]) {
      ++satisfied_count;
    } else if (wait_all && !poll_only) {
      break;  // Registration will check the rest.
    }
  }
  if (satisfied_count == count || (!wait_all && satisfied_count != 0)) {
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }
  if (poll_only) {
    IREE_TRACE_ZONE_END(z0);
    return iree_status_from_code(IREE_STATUS_DEADLINE_EXCEEDED);
  }

  // ALL has a satisfied prefix. An unresolved ANY has no satisfied inputs.
  semaphores += satisfied_count;
  minimum_values += satisfied_count;
  count -= satisfied_count;

  const iree_time_t deadline_ns = iree_timeout_as_deadline_ns(timeout);
  iree_status_t status;
  if (count == 1 && iree_any_bit_set(flags, IREE_ASYNC_WAIT_FLAG_ACTIVE)) {
    status = iree_async_semaphore_wait_active(semaphores[0], minimum_values[0],
                                              deadline_ns);
  } else {
    status =
        iree_async_multi_wait_pending(wait_all, semaphores, minimum_values,
                                      count, deadline_ns, flags, allocator);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

//===----------------------------------------------------------------------===//
// Device fence bridging (via proactor)
//===----------------------------------------------------------------------===//

// NOTE: These functions require a proactor but are declared in semaphore.h to
// keep all semaphore-related APIs together. The proactor.h vtable provides the
// implementations, so we include proactor.h here for the vtable access.
#include "iree/async/proactor.h"

IREE_API_EXPORT iree_status_t iree_async_semaphore_import_fence(
    iree_async_proactor_t* proactor, iree_async_primitive_t fence,
    iree_async_semaphore_t* semaphore, uint64_t signal_value) {
  IREE_ASSERT_ARGUMENT(proactor);
  IREE_ASSERT_ARGUMENT(semaphore);
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_status_t status =
      proactor->vtable->import_fence(proactor, fence, semaphore, signal_value);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t iree_async_semaphore_export_fence(
    iree_async_proactor_t* proactor, iree_async_semaphore_t* semaphore,
    uint64_t wait_value, iree_async_primitive_t* out_fence) {
  IREE_ASSERT_ARGUMENT(proactor);
  IREE_ASSERT_ARGUMENT(semaphore);
  IREE_ASSERT_ARGUMENT(out_fence);
  memset(out_fence, 0, sizeof(*out_fence));
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_status_t status = proactor->vtable->export_fence(proactor, semaphore,
                                                        wait_value, out_fence);
  IREE_TRACE_ZONE_END(z0);
  return status;
}
