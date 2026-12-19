// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/storage/virtual_pool.h"

#include "iree/async/frontier_tracker.h"
#include "iree/async/notification.h"
#include "iree/async/semaphore.h"
#include "iree/base/threading/mutex.h"
#include "iree/base/threading/notification.h"
#include "iree/hal/memory/buffer_range.h"
#include "iree/hal/memory/tlsf_pool.h"

IREE_ASYNC_FIXED_FRONTIER_TYPE(loom_runtime_virtual_pool_frontier_t, UINT8_MAX);

typedef struct loom_runtime_virtual_pool_source_t
    loom_runtime_virtual_pool_source_t;

typedef enum loom_runtime_virtual_pool_entry_state_e {
  // Idle addresses with no physical backing.
  VIRTUAL_POOL_ENTRY_EMPTY,
  // Idle mapped range, eligible for ordered logical reuse.
  VIRTUAL_POOL_ENTRY_READY,
  // Exclusively owned by an acquisition or its published reservation.
  VIRTUAL_POOL_ENTRY_ACQUIRED,
  // Reserved by the address allocator but not backed or exposed for use.
  VIRTUAL_POOL_ENTRY_RESERVED,
  // Excluded from reuse while joining history or detaching physical storage.
  VIRTUAL_POOL_ENTRY_TRIMMING,
  // Failed native edit; only checked outer teardown can return its backing.
  VIRTUAL_POOL_ENTRY_FAILED,
} loom_runtime_virtual_pool_entry_state_t;

typedef struct loom_runtime_virtual_pool_entry_t {
  // Borrowed source, outliving reservations and materialized views.
  loom_runtime_virtual_pool_source_t* source;
  // Stable virtual storage owned independently of physical commitment.
  loom_runtime_virtual_buffer_t* storage;
  // Retained prepared range supplying all child views.
  iree_hal_pool_buffer_range_t range;
  // Exact last-use prerequisite, immutable while acquired or trimming.
  loom_runtime_virtual_pool_frontier_t frontier;
  // Protected by pool mutex; the owner alone changes physical backing.
  loom_runtime_virtual_pool_entry_state_t state;
  // Materialization transferred the explicit reservation into an owning view.
  bool ownership_transferred;
  // Owner-only accepted physical return, or NULL before/after detachment.
  loom_runtime_memory_operation_t* operation;
  // Registered observation of actual completion, not requester dominance.
  iree_async_frontier_waiter_t waiter;
  // Submission and callback join before trim may consume history_status.
  iree_atomic_int32_t history_pending;
  // Owned completion result published before the last history claim.
  iree_status_t history_status;
  // All retained addresses, including empty and failed ranges.
  struct loom_runtime_virtual_pool_entry_t* next;
} loom_runtime_virtual_pool_entry_t;

typedef struct loom_runtime_virtual_pool_element_t {
  // Privately acquired range, published only when the entire batch succeeds.
  loom_runtime_virtual_pool_entry_t* entry;
  // This range was mapped before the transaction; rollback preserves it.
  bool ready;
} loom_runtime_virtual_pool_element_t;

typedef struct loom_runtime_virtual_pool_acquire_t {
  // Borrowed logical source whose ranges and accounting receive this request.
  loom_runtime_virtual_pool_source_t* source;
  // Accepted request arrays borrowed through callback completion.
  const iree_hal_pool_reservation_request_t* requests;
  // Borrowed requester history, used only for logical reuse classification.
  const iree_async_frontier_t* requester;
  // Caller result slots, untouched on failed acquisition.
  iree_hal_pool_reservation_t* reservations;
  // Caller reuse-result slots, published with reservations.
  iree_hal_pool_acquire_info_t* infos;
  // Exactly one completion for this accepted acquisition.
  iree_hal_pool_acquire_callback_t completion;
  // Request flags captured at submission.
  iree_hal_pool_reserve_flags_t flags;
  // Total request/element count.
  iree_host_size_t count;
  // Prefix privately acquired before owner publication.
  iree_host_size_t acquired_count;
  // Accepted union commitment, owned until result publication.
  loom_runtime_memory_operation_t* operation;
  // Whether owner-side commitment has been accepted.
  bool started;
  // Owner queue link, protected by pool mutex.
  struct loom_runtime_virtual_pool_acquire_t* next;
  // Stable range selections trailing this transaction.
  loom_runtime_virtual_pool_element_t elements[];
} loom_runtime_virtual_pool_acquire_t;

// Only the serialized owner can acquire from this TLSF allocator. Its
// private parent grants addresses so growth can be backed in one batch.
typedef struct loom_runtime_virtual_storage_t {
  // Address-only parent borrowed exclusively by allocator.
  iree_hal_pool_t base;
  // Logical suballocator retained by the owning source.
  iree_hal_pool_t* allocator;
  // Backing inventory and statistics shared with the ordinary HAL source.
  loom_runtime_virtual_pool_source_t* source;
  // Placement with unpublished pages. A sibling cannot borrow their holes.
  loom_runtime_storage_acquisition_t* active;
} loom_runtime_virtual_storage_t;

typedef struct loom_runtime_storage_slot_t {
  // Destination in the consumer, untouched until publication.
  iree_hal_buffer_t** target;
  // Owned single view until publication or rollback.
  iree_hal_buffer_t* buffer;
  // Parent indexed by acquisition order, independent of target order.
  loom_runtime_virtual_pool_entry_t* entry;
} loom_runtime_storage_slot_t;

typedef struct loom_runtime_storage_views_t loom_runtime_storage_views_t;

struct loom_runtime_storage_acquisition_t {
  // Borrowed until publication or rollback.
  loom_runtime_virtual_storage_t* storage;
  // Joins all returned views with their reservation returns.
  loom_runtime_retirement_t* retirement;
  // Admits this placement against all outstanding execution promises.
  loom_runtime_storage_commit_fn_t commit;
  // Capacity owner borrowed through admission.
  void* user_data;
  // Additional purchases and shared resource limits of this registration.
  const loom_runtime_memory_registration_t* registration;
  // Number of logical roots to acquire together.
  iree_host_size_t count;
  // Source geometry in caller order.
  iree_hal_pool_reservation_request_t* requests;
  // TLSF tokens copied into retiring views and advised before publication.
  iree_hal_pool_reservation_t* reservations;
  // Reuse history for every unpublished token, including canceled placements.
  iree_hal_pool_acquire_info_t* infos;
  // Private mappings followed by newly acquired TLSF parent ranges.
  loom_runtime_memory_range_t* ranges;
  // Number of populated physical range descriptors.
  iree_host_size_t range_count;
  // Number of unbacked parents selected during placement.
  iree_host_size_t entry_count;
  // Private new addresses. Denial must not grow the shared inventory.
  loom_runtime_virtual_pool_entry_t* created;
  // Accepted native edit, held through publication even after cancellation.
  loom_runtime_memory_operation_t* operation;
  // Cancellation remains effective while an accepted operation retires.
  bool cancelled;
  // Placement and publication records in the same allocation.
  loom_runtime_storage_slot_t* slots;
  // Borrowed from the staged views until publication or rollback.
  loom_runtime_storage_views_t* views;
};

struct loom_runtime_virtual_pool_source_t {
  // Refcounted HAL interface borrowed by logical allocators and queue work.
  iree_hal_pool_t base;
  // Unique physical owner; outer teardown joins every interface borrower.
  loom_runtime_virtual_pool_t* owner;
  // Owner-only physical usage, a disjoint subset of memory_pool's totals.
  loom_runtime_storage_statistics_t memory;
  // Stable range metadata; only owner progress adds/removes entries.
  loom_runtime_virtual_pool_entry_t* entries;
  // Optional private suballocator for permanent storage.
  loom_runtime_virtual_storage_t* storage;
  // Idle physical bytes to retain after the current trim request.
  iree_device_size_t trim_floor;
  // Requested trim remains active until eligible returns have completed.
  bool trim_requested;
  // A newer off-owner trim cannot be cleared by an older owner pass.
  uint64_t trim_generation;
  // Logical statistics under the owner mutex.
  iree_hal_pool_stats_t statistics;
  // Fully backed READY ranges, updated under the owner mutex and sampled by
  // admission without taking that mutex. Pending trims are tracked by memory.
  iree_atomic_int64_t idle_bytes;
  // Next independently accounted source sharing the same physical owner.
  loom_runtime_virtual_pool_source_t* next;
};

struct loom_runtime_virtual_pool_t {
  // Owned HAL sources; the first is the default source returned by handle.
  loom_runtime_virtual_pool_source_t* source;
  // Allocator for cold metadata; warm reuse uses caller/stack storage.
  iree_allocator_t host_allocator;
  // Borrowed exclusive physical-accounting owner.
  loom_runtime_memory_pool_t* memory_pool;
  // Qualified immutable native slab geometry.
  loom_runtime_memory_geometry_t geometry;
  // Common regular slab capacity and policy for storage and workspace.
  iree_hal_tlsf_pool_options_t allocator_options;
  // Prepared virtual-target capabilities, independent of physical availability.
  iree_hal_pool_capabilities_t capabilities;
  // Protects logical ownership and callback access, never native operations.
  iree_slim_mutex_t mutex;
  // Notification for blocking outer callers driving the same owner.
  iree_notification_t notification;
  // Borrowed asynchronous scheduler wake, protected by mutex.
  loom_runtime_wake_callback_t observer;
  // FIFO of cold acquisitions captured by queue callbacks.
  loom_runtime_virtual_pool_acquire_t* first;
  // Tail insertion link, avoiding a scan on off-owner cold submission.
  loom_runtime_virtual_pool_acquire_t** tail;
  // Owner-side trim failure, retained through outer cleanup.
  iree_status_t failure;
};

// State transitions own the reusable-byte fact; admission never rediscovers it
// by walking ranges. Writers already hold the pool mutex, so publication needs
// only a relaxed atomic store, not another read-modify-write synchronization.
static void loom_runtime_virtual_pool_entry_set_state(
    loom_runtime_virtual_pool_entry_t* entry,
    loom_runtime_virtual_pool_entry_state_t state) {
  const bool was_idle = entry->state == VIRTUAL_POOL_ENTRY_READY;
  const bool is_idle = state == VIRTUAL_POOL_ENTRY_READY;
  if (was_idle != is_idle) {
    const uint64_t idle_bytes = (uint64_t)iree_atomic_load(
        &entry->source->idle_bytes, iree_memory_order_relaxed);
    iree_atomic_store(&entry->source->idle_bytes,
                      (int64_t)(is_idle ? idle_bytes + entry->range.length
                                        : idle_bytes - entry->range.length),
                      iree_memory_order_relaxed);
  }
  entry->state = state;
}

static const iree_async_frontier_t* loom_runtime_virtual_pool_frontier(
    const loom_runtime_virtual_pool_entry_t* entry) {
  return entry->frontier.entry_count
             ? iree_async_fixed_frontier_as_const_frontier(&entry->frontier)
             : NULL;
}

// Called with the metadata mutex held. The callback only schedules its owner.
static void loom_runtime_virtual_pool_wake_locked(
    loom_runtime_virtual_pool_t* pool) {
  iree_notification_post(&pool->notification, IREE_ALL_WAITERS);
  if (pool->observer.wake) {
    pool->observer.wake(pool->observer.user_data);
  }
}

static void loom_runtime_virtual_pool_wake(void* user_data) {
  loom_runtime_virtual_pool_t* pool = user_data;
  iree_slim_mutex_lock(&pool->mutex);
  loom_runtime_virtual_pool_wake_locked(pool);
  iree_slim_mutex_unlock(&pool->mutex);
}

void loom_runtime_virtual_pool_set_observer(
    loom_runtime_virtual_pool_t* pool, loom_runtime_wake_callback_t observer) {
  iree_slim_mutex_lock(&pool->mutex);
  pool->observer = observer;
  iree_slim_mutex_unlock(&pool->mutex);
}

static bool loom_runtime_virtual_pool_frontier_is_satisfied(
    const loom_runtime_virtual_pool_t* pool,
    const iree_async_frontier_t* requester,
    const iree_async_frontier_t* frontier) {
  if (!frontier) {
    return true;
  }
  iree_host_size_t requester_index = 0;
  for (uint8_t i = 0; i < frontier->entry_count; ++i) {
    const iree_async_frontier_entry_t entry = frontier->entries[i];
    while (requester && requester_index < requester->entry_count &&
           requester->entries[requester_index].axis < entry.axis) {
      ++requester_index;
    }
    if (requester && requester_index < requester->entry_count &&
        requester->entries[requester_index].axis == entry.axis &&
        requester->entries[requester_index].epoch >= entry.epoch) {
      continue;
    }
    if (!iree_async_frontier_tracker_query_epoch(
            pool->source->base.frontier_tracker, entry.axis, entry.epoch)) {
      return false;
    }
  }
  return true;
}

// Selection only observes local completion facts. It never calls a native
// allocator, changes physical accounting, or invokes reclamation.
static loom_runtime_virtual_pool_entry_t* loom_runtime_virtual_pool_take(
    loom_runtime_virtual_pool_source_t* source,
    const iree_hal_pool_reservation_request_t* request,
    const iree_async_frontier_t* requester, iree_hal_pool_reserve_flags_t flags,
    loom_runtime_virtual_pool_entry_state_t state) {
  loom_runtime_virtual_pool_entry_t* selected = NULL;
  const iree_device_size_t length = loom_runtime_virtual_pool_round_size(
      source->owner, request->allocation_size);
  for (loom_runtime_virtual_pool_entry_t* entry = source->entries; entry;
       entry = entry->next) {
    if (entry->state != state || entry->range.length != length) {
      continue;
    }
    const bool ready = loom_runtime_virtual_pool_frontier_is_satisfied(
        source->owner, requester, loom_runtime_virtual_pool_frontier(entry));
    if (!ready && !iree_any_bit_set(
                      flags, IREE_HAL_POOL_RESERVE_FLAG_ALLOW_WAIT_FRONTIER)) {
      continue;
    }
    if (!selected || ready) {
      selected = entry;
    }
    if (ready) {
      break;
    }
  }
  if (selected) {
    loom_runtime_virtual_pool_entry_set_state(selected,
                                              VIRTUAL_POOL_ENTRY_ACQUIRED);
  }
  return selected;
}

static iree_hal_pool_acquire_result_t loom_runtime_virtual_pool_publish(
    loom_runtime_virtual_pool_source_t* source, iree_host_size_t count,
    const iree_hal_pool_reservation_request_t* requests,
    const loom_runtime_virtual_pool_element_t* elements,
    const iree_async_frontier_t* requester,
    iree_hal_pool_reservation_t* reservations,
    iree_hal_pool_acquire_info_t* infos) {
  iree_hal_pool_acquire_result_t result = IREE_HAL_POOL_ACQUIRE_OK_FRESH;
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_runtime_virtual_pool_entry_t* entry = elements[i].entry;
    const iree_async_frontier_t* frontier =
        loom_runtime_virtual_pool_frontier(entry);
    const iree_hal_pool_acquire_result_t entry_result =
        !frontier ? IREE_HAL_POOL_ACQUIRE_OK_FRESH
        : loom_runtime_virtual_pool_frontier_is_satisfied(source->owner,
                                                          requester, frontier)
            ? IREE_HAL_POOL_ACQUIRE_OK
            : IREE_HAL_POOL_ACQUIRE_OK_NEEDS_WAIT;
    reservations[i] = (iree_hal_pool_reservation_t){
        .byte_length = source->base.asan_enabled ? requests[i].allocation_size
                                                 : entry->range.length,
        .block_handle = (uint64_t)(uintptr_t)entry,
    };
    infos[i] = (iree_hal_pool_acquire_info_t){.reuse_frontier = frontier,
                                              .result = entry_result};
    if (entry_result == IREE_HAL_POOL_ACQUIRE_OK_NEEDS_WAIT) {
      result = entry_result;
      ++source->statistics.wait_count;
    } else if (entry_result == IREE_HAL_POOL_ACQUIRE_OK) {
      if (result == IREE_HAL_POOL_ACQUIRE_OK_FRESH) {
        result = entry_result;
      }
      ++source->statistics.reuse_count;
    } else {
      ++source->statistics.fresh_count;
    }
    source->statistics.bytes_reserved += entry->range.length;
    ++source->statistics.reservation_count;
    ++source->statistics.reserve_count;
  }
  return result;
}

static void loom_runtime_virtual_pool_restore(
    iree_host_size_t count, const loom_runtime_virtual_pool_element_t* elements,
    bool failed_commit) {
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_runtime_virtual_pool_entry_set_state(
        elements[i].entry, elements[i].ready ? VIRTUAL_POOL_ENTRY_READY
                           : failed_commit   ? VIRTUAL_POOL_ENTRY_FAILED
                                             : VIRTUAL_POOL_ENTRY_EMPTY);
  }
}

static iree_status_t loom_runtime_virtual_pool_acquire_reservations(
    iree_hal_pool_t* base_pool, iree_host_size_t count,
    const iree_hal_pool_reservation_request_t* requests,
    const iree_async_frontier_t* requester,
    iree_hal_pool_acquire_callback_t completion,
    iree_hal_pool_reserve_flags_t flags,
    iree_hal_pool_reservation_t* reservations,
    iree_hal_pool_acquire_info_t* infos) {
  loom_runtime_virtual_pool_source_t* source =
      (loom_runtime_virtual_pool_source_t*)base_pool;
  loom_runtime_virtual_pool_t* pool = source->owner;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    const iree_device_size_t alignment = iree_max(requests[i].min_alignment, 1);
    if (!requests[i].allocation_size ||
        requests[i].allocation_size > INT64_MAX - pool->geometry.mapping_size ||
        !iree_device_size_is_valid_alignment(alignment) ||
        alignment > pool->capabilities.max_allocation_alignment) {
      status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "virtual backing request exceeds its geometry");
    }
  }
  IREE_RETURN_IF_ERROR(status);
  loom_runtime_virtual_pool_element_t inline_elements[8] = {0};
  loom_runtime_virtual_pool_acquire_t* acquire = NULL;
  loom_runtime_virtual_pool_element_t* elements = inline_elements;
  if (count > IREE_ARRAYSIZE(inline_elements)) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_struct_array(
        pool->host_allocator, sizeof(*acquire), count, sizeof(*elements),
        (void**)&acquire));
    elements = acquire->elements;
  }
  iree_host_size_t acquired_count = 0;
  iree_slim_mutex_lock(&pool->mutex);
  while (acquired_count < count) {
    loom_runtime_virtual_pool_entry_t* entry = loom_runtime_virtual_pool_take(
        source, &requests[acquired_count], requester, flags,
        VIRTUAL_POOL_ENTRY_READY);
    if (!entry) {
      break;
    }
    elements[acquired_count++] =
        (loom_runtime_virtual_pool_element_t){entry, true};
  }
  if (acquired_count == count) {
    const iree_hal_pool_acquire_result_t result =
        loom_runtime_virtual_pool_publish(source, count, requests, elements,
                                          requester, reservations, infos);
    iree_slim_mutex_unlock(&pool->mutex);
    iree_allocator_free(pool->host_allocator, acquire);
    completion.fn(completion.user_data, iree_ok_status(), result);
    return iree_ok_status();
  }
  iree_slim_mutex_unlock(&pool->mutex);
  if (!acquire) {
    status = iree_allocator_malloc_struct_array(
        pool->host_allocator, sizeof(*acquire), count, sizeof(*elements),
        (void**)&acquire);
    if (iree_status_is_ok(status)) {
      memcpy(acquire->elements, elements, acquired_count * sizeof(*elements));
    }
  }
  iree_slim_mutex_lock(&pool->mutex);
  if (iree_status_is_ok(status)) {
    acquire->source = source;
    acquire->requests = requests;
    acquire->requester = requester;
    acquire->reservations = reservations;
    acquire->infos = infos;
    acquire->completion = completion;
    acquire->flags = flags;
    acquire->count = count;
    acquire->acquired_count = acquired_count;
    *pool->tail = acquire;
    pool->tail = &acquire->next;
    ++source->statistics.reuse_miss_count;
    loom_runtime_virtual_pool_wake_locked(pool);
  } else {
    loom_runtime_virtual_pool_restore(acquired_count, elements, false);
  }
  iree_slim_mutex_unlock(&pool->mutex);
  return status;
}

static void loom_runtime_virtual_pool_release_reservations(
    iree_hal_pool_t* base_pool, iree_host_size_t count,
    const iree_hal_pool_reservation_t* reservations,
    const iree_async_frontier_t* frontier) {
  loom_runtime_virtual_pool_source_t* source =
      (loom_runtime_virtual_pool_source_t*)base_pool;
  loom_runtime_virtual_pool_t* pool = source->owner;
  iree_slim_mutex_lock(&pool->mutex);
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_runtime_virtual_pool_entry_t* entry =
        (loom_runtime_virtual_pool_entry_t*)(uintptr_t)reservations[i]
            .block_handle;
    if (frontier) {
      // Returning an unused token may alias this very storage.
      memmove(&entry->frontier, frontier,
              sizeof(*frontier) +
                  frontier->entry_count * sizeof(iree_async_frontier_entry_t));
    } else {
      entry->frontier.entry_count = 0;
    }
    entry->ownership_transferred = false;
    if (entry->state == VIRTUAL_POOL_ENTRY_RESERVED) {
      loom_runtime_virtual_pool_entry_set_state(entry,
                                                VIRTUAL_POOL_ENTRY_EMPTY);
    } else if (entry->state != VIRTUAL_POOL_ENTRY_FAILED) {
      loom_runtime_virtual_pool_entry_set_state(entry,
                                                VIRTUAL_POOL_ENTRY_READY);
    }
    source->statistics.bytes_reserved -= entry->range.length;
    --source->statistics.reservation_count;
    ++source->statistics.release_count;
  }
  loom_runtime_virtual_pool_wake_locked(pool);
  iree_slim_mutex_unlock(&pool->mutex);
  iree_async_notification_signal(source->base.notification, 1);
}

static void loom_runtime_virtual_pool_query_reservation_views(
    iree_hal_pool_t* base_pool, iree_host_size_t count,
    const iree_hal_pool_reservation_t* reservations,
    iree_hal_pool_reservation_view_t* views) {
  for (iree_host_size_t i = 0; i < count; ++i) {
    const loom_runtime_virtual_pool_entry_t* entry =
        (const loom_runtime_virtual_pool_entry_t*)(uintptr_t)reservations[i]
            .block_handle;
    iree_hal_pool_buffer_range_query_reservation_view(
        &entry->range, 0, reservations[i].byte_length,
        loom_runtime_virtual_pool_frontier(entry), &views[i]);
  }
}

// Direct queue or owning-buffer clients acquire a prefix of the entry.
// A suballocator advises its own prepared ranges instead. Both paths use
// the same backing coordinates and leave unissued native padding poisoned.
static void loom_runtime_virtual_pool_advise_asan_reservations(
    iree_hal_pool_t* base_pool, iree_host_size_t count,
    const iree_hal_pool_reservation_t* reservations,
    iree_hal_asan_range_advice_flags_t flags) {
  for (iree_host_size_t i = 0; i < count; ++i) {
    const loom_runtime_virtual_pool_entry_t* entry =
        (const loom_runtime_virtual_pool_entry_t*)(uintptr_t)reservations[i]
            .block_handle;
    const iree_hal_asan_allocation_layout_t layout = {
        .backing_length = entry->range.length,
        .user_length = reservations[i].byte_length,
    };
    iree_hal_pool_buffer_range_advise_asan(&entry->range, 0, flags, &layout);
  }
}

static void loom_runtime_virtual_pool_buffer_release(
    void* user_data, iree_hal_buffer_t* buffer) {
  loom_runtime_virtual_pool_entry_t* entry = user_data;
  if (!entry->ownership_transferred) {
    return;
  }
  const iree_hal_pool_reservation_t reservation = {
      .byte_length = iree_hal_buffer_byte_length(buffer),
      .block_handle = (uint64_t)(uintptr_t)entry,
  };
  iree_hal_pool_advise_asan_reservations(
      &entry->source->base, 1, &reservation,
      IREE_HAL_ASAN_RANGE_ADVICE_FLAG_RELEASED);
  loom_runtime_virtual_pool_release_reservations(&entry->source->base, 1,
                                                 &reservation, NULL);
}

static iree_status_t loom_runtime_virtual_pool_materialize_reservations(
    iree_hal_pool_t* base_pool, iree_host_size_t count,
    const iree_hal_pool_reservation_request_t* requests,
    const iree_hal_pool_reservation_t* reservations,
    iree_hal_pool_materialize_flags_t flags, iree_hal_buffer_t** out_buffers) {
  loom_runtime_virtual_pool_t* pool =
      ((loom_runtime_virtual_pool_source_t*)base_pool)->owner;
  iree_hal_buffer_t* inline_buffers[8];
  iree_hal_buffer_t** buffers = inline_buffers;
  if (count > IREE_ARRAYSIZE(inline_buffers)) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        pool->host_allocator, count, sizeof(*buffers), (void**)&buffers));
  }
  const bool transfer = iree_any_bit_set(
      flags, IREE_HAL_POOL_MATERIALIZE_FLAG_TRANSFER_RESERVATION_OWNERSHIP);
  iree_status_t status = iree_ok_status();
  iree_host_size_t materialized = 0;
  while (materialized < count && iree_status_is_ok(status)) {
    loom_runtime_virtual_pool_entry_t* entry =
        (loom_runtime_virtual_pool_entry_t*)(uintptr_t)
            reservations[materialized]
                .block_handle;
    const iree_hal_buffer_release_callback_t callback = {
        .fn = transfer ? loom_runtime_virtual_pool_buffer_release : NULL,
        .user_data = entry,
    };
    status = iree_hal_pool_buffer_range_materialize(
        &entry->range, 0, reservations[materialized].byte_length,
        loom_runtime_virtual_pool_frontier(entry), callback,
        pool->host_allocator, &buffers[materialized]);
    if (iree_status_is_ok(status)) {
      ++materialized;
    }
  }
  if (iree_status_is_ok(status)) {
    for (iree_host_size_t i = 0; i < count; ++i) {
      loom_runtime_virtual_pool_entry_t* entry =
          (loom_runtime_virtual_pool_entry_t*)(uintptr_t)reservations[i]
              .block_handle;
      entry->ownership_transferred = transfer;
      out_buffers[i] = buffers[i];
    }
  } else {
    for (iree_host_size_t i = 0; i < materialized; ++i) {
      iree_hal_buffer_release(buffers[i]);
    }
  }
  if (buffers != inline_buffers) {
    iree_allocator_free(pool->host_allocator, buffers);
  }
  return status;
}

static void loom_runtime_virtual_pool_query_capabilities(
    const iree_hal_pool_t* base_pool,
    iree_hal_pool_capabilities_t* out_capabilities) {
  *out_capabilities = ((const loom_runtime_virtual_pool_source_t*)base_pool)
                          ->owner->capabilities;
}

static void loom_runtime_virtual_pool_query_stats(
    const iree_hal_pool_t* base_pool, iree_hal_pool_stats_t* out_statistics) {
  const loom_runtime_virtual_pool_source_t* source =
      (const loom_runtime_virtual_pool_source_t*)base_pool;
  loom_runtime_virtual_pool_t* pool = source->owner;
  iree_slim_mutex_lock(&pool->mutex);
  *out_statistics = source->statistics;
  out_statistics->bytes_free =
      out_statistics->bytes_committed > out_statistics->bytes_reserved
          ? out_statistics->bytes_committed - out_statistics->bytes_reserved
          : 0;
  iree_slim_mutex_unlock(&pool->mutex);
}

static void loom_runtime_virtual_pool_request_trim_locked(
    loom_runtime_virtual_pool_source_t* source,
    iree_device_size_t min_bytes_to_keep) {
  source->trim_floor = min_bytes_to_keep;
  source->trim_requested = true;
  ++source->trim_generation;
}

static void loom_runtime_virtual_storage_trim(
    loom_runtime_virtual_pool_source_t* source) {
  if (source->storage && source->base.asan_enabled) {
    iree_hal_pool_trim(source->storage->allocator, IREE_HAL_POOL_TRIM_FLAG_ALL,
                       0);
  }
}

void loom_runtime_virtual_pool_return_idle_storage(
    loom_runtime_virtual_pool_t* pool) {
  for (loom_runtime_virtual_pool_source_t* source = pool->source; source;
       source = source->next) {
    loom_runtime_virtual_storage_trim(source);
  }
}

static void loom_runtime_virtual_pool_trim(
    iree_hal_pool_t* base_pool, iree_hal_pool_trim_flags_t flags,
    iree_device_size_t min_bytes_to_keep) {
  loom_runtime_virtual_pool_source_t* source =
      (loom_runtime_virtual_pool_source_t*)base_pool;
  loom_runtime_virtual_pool_t* pool = source->owner;
  iree_slim_mutex_lock(&pool->mutex);
  loom_runtime_virtual_pool_request_trim_locked(source, min_bytes_to_keep);
  loom_runtime_virtual_pool_wake_locked(pool);
  iree_slim_mutex_unlock(&pool->mutex);
}

static void loom_runtime_virtual_pool_destroy(iree_hal_pool_t* base_pool) {
  iree_hal_pool_deinitialize(base_pool);
}

const iree_hal_tlsf_pool_options_t* loom_runtime_virtual_pool_allocator_options(
    const loom_runtime_virtual_pool_t* pool) {
  return &pool->allocator_options;
}

static iree_status_t loom_runtime_virtual_pool_validate_asan(
    const iree_hal_pool_t* base_pool,
    const iree_hal_asan_pool_options_t* options) {
  const loom_runtime_virtual_pool_source_t* source =
      (const loom_runtime_virtual_pool_source_t*)base_pool;
  if (!source->base.asan_enabled) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "virtual storage has no ASAN bounds policy");
  }
  if (options->shadow_granule_size !=
      source->owner->allocator_options.asan.shadow_granule_size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "virtual allocator ASAN granule mismatch");
  }
  return iree_ok_status();
}

static const iree_hal_pool_vtable_t loom_runtime_virtual_pool_vtable = {
    .destroy = loom_runtime_virtual_pool_destroy,
    .validate_asan = loom_runtime_virtual_pool_validate_asan,
    .advise_asan_reservations =
        loom_runtime_virtual_pool_advise_asan_reservations,
    .acquire_reservations = loom_runtime_virtual_pool_acquire_reservations,
    .release_reservations = loom_runtime_virtual_pool_release_reservations,
    .query_reservation_views =
        loom_runtime_virtual_pool_query_reservation_views,
    .materialize_reservations =
        loom_runtime_virtual_pool_materialize_reservations,
    .query_capabilities = loom_runtime_virtual_pool_query_capabilities,
    .query_stats = loom_runtime_virtual_pool_query_stats,
    .trim = loom_runtime_virtual_pool_trim,
};

// Create on the serialized owner. The destination list belongs either to
// the source or to a placement that has yet to admit these addresses.
static iree_status_t loom_runtime_virtual_pool_create_entry(
    loom_runtime_virtual_pool_source_t* source, iree_device_size_t length,
    loom_runtime_virtual_pool_entry_t** entries,
    loom_runtime_virtual_pool_entry_t** out_entry) {
  loom_runtime_virtual_pool_t* pool = source->owner;
  *out_entry = NULL;
  loom_runtime_virtual_pool_entry_t* entry = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(pool->host_allocator,
                                             sizeof(*entry), (void**)&entry));
  entry->source = source;
  const iree_device_size_t aligned_length =
      loom_runtime_virtual_pool_round_size(pool, length);
  iree_status_t status = loom_runtime_virtual_buffer_allocate(
      pool->memory_pool, pool->geometry, aligned_length,
      pool->geometry.granularity, &source->memory, &entry->storage);
  if (iree_status_is_ok(status)) {
    // The storage already owns capacity for whole-range advice. Capture its
    // native facts and start empty until a client publishes its own bounds.
    const iree_hal_asan_pool_options_t asan = {0};
    status = iree_hal_pool_buffer_range_initialize(
        loom_runtime_virtual_buffer_handle(entry->storage), 0,
        IREE_HAL_WHOLE_BUFFER, pool->geometry.granularity, &asan,
        IREE_HAL_ASAN_PREPARE_FLAG_NONE, &entry->range);
    if (iree_status_is_ok(status) &&
        iree_hal_asan_pool_options_is_enabled(&pool->allocator_options.asan)) {
      const iree_hal_asan_allocation_layout_t layout = {
          .backing_length = entry->range.length,
      };
      iree_hal_pool_buffer_range_advise_asan(
          &entry->range, 0, IREE_HAL_ASAN_RANGE_ADVICE_FLAG_RELEASED, &layout);
    }
  }
  if (iree_status_is_ok(status)) {
    iree_slim_mutex_lock(&pool->mutex);
    entry->state = VIRTUAL_POOL_ENTRY_ACQUIRED;
    entry->next = *entries;
    *entries = entry;
    ++source->statistics.slab_count;
    iree_slim_mutex_unlock(&pool->mutex);
    *out_entry = entry;
  } else {
    status = iree_status_join(status,
                              loom_runtime_virtual_buffer_free(entry->storage));
    iree_allocator_free(pool->host_allocator, entry);
  }
  return status;
}

// Claim an existing range or create one on the physical owner. Selection
// protects a ready range against pressure until its reservation is returned.
static iree_status_t loom_runtime_virtual_pool_select(
    loom_runtime_virtual_pool_source_t* source,
    const iree_hal_pool_reservation_request_t* request,
    const iree_async_frontier_t* requester, iree_hal_pool_reserve_flags_t flags,
    loom_runtime_virtual_pool_entry_t** entries,
    loom_runtime_virtual_pool_element_t* out_element) {
  loom_runtime_virtual_pool_t* pool = source->owner;
  iree_slim_mutex_lock(&pool->mutex);
  loom_runtime_virtual_pool_entry_t* entry = loom_runtime_virtual_pool_take(
      source, request, requester, flags, VIRTUAL_POOL_ENTRY_READY);
  const bool ready = entry != NULL;
  if (!entry) {
    entry = loom_runtime_virtual_pool_take(source, request, NULL,
                                           IREE_HAL_POOL_RESERVE_FLAG_NONE,
                                           VIRTUAL_POOL_ENTRY_EMPTY);
  }
  iree_slim_mutex_unlock(&pool->mutex);
  if (!entry) {
    IREE_RETURN_IF_ERROR(loom_runtime_virtual_pool_create_entry(
        source, request->allocation_size, entries, &entry));
  }
  *out_element = (loom_runtime_virtual_pool_element_t){entry, ready};
  return iree_ok_status();
}

iree_status_t loom_runtime_virtual_pool_allocate(
    loom_runtime_memory_pool_t* memory_pool,
    loom_runtime_memory_geometry_t geometry, iree_allocator_t host_allocator,
    loom_runtime_virtual_pool_t** out_pool) {
  *out_pool = NULL;
  iree_hal_tlsf_pool_options_t allocator_options = {
      .tlsf_options = {.range_length = geometry.minimum_size, .alignment = 256},
      .asan = *loom_runtime_memory_pool_asan(memory_pool),
  };
  if (iree_hal_asan_pool_options_is_enabled(&allocator_options.asan)) {
    // TLSF adds redzones to its preferred user capacity. Fit them inside the
    // page used to price shared allocations. If even one byte needs multiple
    // pages, every request pays for an indivisible page-rounded extent.
    iree_hal_asan_allocation_layout_t layout;
    IREE_RETURN_IF_ERROR(iree_hal_asan_calculate_allocation_layout(
        &allocator_options.asan, 1, allocator_options.tlsf_options.alignment,
        &layout));
    const uint64_t padding =
        layout.user_offset + allocator_options.asan.redzone_size;
    allocator_options.tlsf_options.range_length =
        padding < geometry.minimum_size ? geometry.minimum_size - padding : 1;
  }
  loom_runtime_virtual_pool_t* pool = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*pool) + sizeof(*pool->source), (void**)&pool));
  pool->source = (loom_runtime_virtual_pool_source_t*)(pool + 1);
  pool->source->owner = pool;
  pool->host_allocator = host_allocator;
  pool->memory_pool = memory_pool;
  pool->geometry = geometry;
  pool->allocator_options = allocator_options;
  // Commit exact native pages and let the physical owner pack them into
  // parents. Adjacent pages coalesce into native mapping runs during capture.
  pool->geometry.mapping_size = geometry.minimum_size;
  pool->tail = &pool->first;
  iree_slim_mutex_initialize(&pool->mutex);
  iree_notification_initialize(&pool->notification);
  loom_runtime_virtual_pool_entry_t* entry = NULL;
  iree_status_t status = loom_runtime_virtual_pool_create_entry(
      pool->source, geometry.minimum_size, &pool->source->entries, &entry);
  if (iree_status_is_ok(status)) {
    const iree_hal_pool_buffer_range_t* range = &entry->range;
    pool->capabilities = (iree_hal_pool_capabilities_t){
        .memory_type = iree_hal_buffer_memory_type(range->buffer),
        .allowed_access = iree_hal_buffer_allowed_access(range->buffer),
        .supported_usage = iree_hal_buffer_allowed_usage(range->buffer),
        .queue_family_affinity =
            iree_hal_buffer_allocation_placement(range->buffer)
                .queue_family_affinity,
        .atomic_operations = range->memory.backing->atomic_operations,
        .max_allocation_alignment = geometry.granularity,
        .maintenance_alignment = range->memory.backing->maintenance_alignment,
    };
    entry->state = VIRTUAL_POOL_ENTRY_EMPTY;
    status = iree_hal_pool_initialize(
        &loom_runtime_virtual_pool_vtable, range->memory.contract,
        range->memory.backing->notification,
        (iree_hal_pool_wait_source_list_t){0}, range->memory.backing->tracker,
        host_allocator, &pool->source->base);
  }
  if (iree_status_is_ok(status)) {
    pool->source->base.asan_enabled =
        iree_hal_asan_pool_options_is_enabled(&pool->allocator_options.asan);
    *out_pool = pool;
  } else {
    if (entry) {
      iree_hal_pool_buffer_range_deinitialize(&entry->range);
      status = iree_status_join(
          status, loom_runtime_virtual_buffer_free(entry->storage));
      iree_allocator_free(host_allocator, entry);
    }
    iree_notification_deinitialize(&pool->notification);
    iree_slim_mutex_deinitialize(&pool->mutex);
    iree_allocator_free(host_allocator, pool);
  }
  return status;
}

iree_hal_pool_t* loom_runtime_virtual_pool_handle(
    loom_runtime_virtual_pool_t* pool) {
  return &pool->source->base;
}

iree_status_t loom_runtime_virtual_pool_create_source(
    loom_runtime_virtual_pool_t* pool, iree_hal_pool_t** out_source) {
  *out_source = NULL;
  loom_runtime_virtual_pool_source_t* source = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(pool->host_allocator,
                                             sizeof(*source), (void**)&source));
  source->owner = pool;
  const iree_hal_pool_t* prepared = &pool->source->base;
  iree_status_t status = iree_hal_pool_initialize(
      &loom_runtime_virtual_pool_vtable, prepared->memory_contract,
      prepared->notification, (iree_hal_pool_wait_source_list_t){0},
      prepared->frontier_tracker, pool->host_allocator, &source->base);
  if (iree_status_is_ok(status)) {
    source->base.asan_enabled = prepared->asan_enabled;
    source->next = pool->source->next;
    pool->source->next = source;
    *out_source = &source->base;
  } else {
    iree_allocator_free(pool->host_allocator, source);
  }
  return status;
}

uint64_t loom_runtime_virtual_pool_round_size(
    const loom_runtime_virtual_pool_t* pool, uint64_t byte_length) {
  if (!byte_length) {
    return 0;
  }
  const uint64_t extent = pool->geometry.mapping_size;
  const uint64_t padding = extent - 1;
  return byte_length > UINT64_MAX - padding
             ? UINT64_MAX
             : (byte_length + padding) / extent * extent;
}

loom_runtime_storage_usage_t loom_runtime_virtual_pool_memory_usage(
    const loom_runtime_virtual_pool_t* pool) {
  loom_runtime_storage_usage_t usage = {0};
  for (const loom_runtime_virtual_pool_source_t* source = pool->source; source;
       source = source->next) {
    usage.reserved_bytes += source->memory.reserved_bytes;
    usage.committed_bytes += source->memory.committed_bytes;
    usage.pending_bytes += source->memory.pending_bytes;
    usage.releasing_bytes += source->memory.releasing_bytes;
    usage.released_bytes += source->memory.released_bytes;
  }
  return usage;
}

loom_runtime_storage_usage_t loom_runtime_virtual_pool_source_memory_usage(
    const iree_hal_pool_t* base_pool) {
  const loom_runtime_virtual_pool_source_t* source =
      (const loom_runtime_virtual_pool_source_t*)base_pool;
  return (loom_runtime_storage_usage_t){
      .reserved_bytes = source->memory.reserved_bytes,
      .committed_bytes = source->memory.committed_bytes,
      .pending_bytes = source->memory.pending_bytes,
      .releasing_bytes = source->memory.releasing_bytes,
      .released_bytes = source->memory.released_bytes,
  };
}

loom_runtime_memory_headroom_t loom_runtime_virtual_pool_source_headroom(
    const iree_hal_pool_t* base_pool, uint64_t byte_length) {
  const loom_runtime_virtual_pool_source_t* source =
      (const loom_runtime_virtual_pool_source_t*)base_pool;
  return (loom_runtime_memory_headroom_t){
      .source = &source->memory,
      .minimum_bytes =
          loom_runtime_virtual_pool_round_size(source->owner, byte_length),
  };
}

uint64_t loom_runtime_virtual_pool_source_protected_bytes(
    const iree_hal_pool_t* base_pool) {
  const loom_runtime_virtual_pool_source_t* source =
      (const loom_runtime_virtual_pool_source_t*)base_pool;
  const uint64_t idle_bytes = (uint64_t)iree_atomic_load(
      &source->idle_bytes, iree_memory_order_relaxed);
  return source->memory.committed_bytes + source->memory.pending_bytes -
         source->memory.releasing_bytes - idle_bytes;
}

//===----------------------------------------------------------------------===//
// Permanent storage
//===----------------------------------------------------------------------===//

// TLSF requests one parent at a time. Give it stable addresses synchronously
// so it can place the complete batch without waiting for physical backing.
static iree_status_t loom_runtime_virtual_storage_acquire_addresses(
    iree_hal_pool_t* base_pool, iree_host_size_t count,
    const iree_hal_pool_reservation_request_t* requests,
    const iree_async_frontier_t* requester,
    iree_hal_pool_acquire_callback_t completion,
    iree_hal_pool_reserve_flags_t flags,
    iree_hal_pool_reservation_t* reservations,
    iree_hal_pool_acquire_info_t* infos) {
  loom_runtime_virtual_storage_t* storage =
      (loom_runtime_virtual_storage_t*)base_pool;
  loom_runtime_virtual_pool_source_t* source = storage->source;
  loom_runtime_storage_acquisition_t* active = storage->active;
  IREE_ASSERT(count == 1 && active->entry_count < active->count);
  loom_runtime_virtual_pool_element_t element;
  IREE_RETURN_IF_ERROR(loom_runtime_virtual_pool_select(
      source, requests, requester, flags, &active->created, &element));
  iree_slim_mutex_lock(&source->owner->mutex);
  if (!element.ready) {
    loom_runtime_virtual_pool_entry_set_state(element.entry,
                                              VIRTUAL_POOL_ENTRY_RESERVED);
    active->slots[active->entry_count++].entry = element.entry;
  }
  const iree_hal_pool_acquire_result_t result =
      loom_runtime_virtual_pool_publish(source, count, requests, &element,
                                        requester, reservations, infos);
  iree_slim_mutex_unlock(&source->owner->mutex);
  completion.fn(completion.user_data, iree_ok_status(), result);
  return iree_ok_status();
}

static void loom_runtime_virtual_storage_release_addresses(
    iree_hal_pool_t* base_pool, iree_host_size_t count,
    const iree_hal_pool_reservation_t* reservations,
    const iree_async_frontier_t* frontier) {
  loom_runtime_virtual_storage_t* storage =
      (loom_runtime_virtual_storage_t*)base_pool;
  loom_runtime_virtual_pool_release_reservations(&storage->source->base, count,
                                                 reservations, frontier);
}

static void loom_runtime_virtual_storage_query_capabilities(
    const iree_hal_pool_t* base_pool,
    iree_hal_pool_capabilities_t* out_capabilities) {
  const loom_runtime_virtual_storage_t* storage =
      (const loom_runtime_virtual_storage_t*)base_pool;
  *out_capabilities = storage->source->owner->capabilities;
}

static iree_status_t loom_runtime_virtual_storage_validate_asan(
    const iree_hal_pool_t* base_pool,
    const iree_hal_asan_pool_options_t* options) {
  const loom_runtime_virtual_storage_t* storage =
      (const loom_runtime_virtual_storage_t*)base_pool;
  return loom_runtime_virtual_pool_validate_asan(&storage->source->base,
                                                 options);
}

static const iree_hal_pool_vtable_t loom_runtime_virtual_storage_vtable = {
    .destroy = loom_runtime_virtual_pool_destroy,
    .validate_asan = loom_runtime_virtual_storage_validate_asan,
    .acquire_reservations = loom_runtime_virtual_storage_acquire_addresses,
    .release_reservations = loom_runtime_virtual_storage_release_addresses,
    .query_reservation_views =
        loom_runtime_virtual_pool_query_reservation_views,
    .query_capabilities = loom_runtime_virtual_storage_query_capabilities,
};

static iree_status_t loom_runtime_virtual_storage_create(
    loom_runtime_virtual_pool_source_t* source) {
  loom_runtime_virtual_pool_t* pool = source->owner;
  loom_runtime_virtual_storage_t* storage = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      pool->host_allocator, sizeof(*storage), (void**)&storage));
  storage->source = source;
  iree_status_t status = iree_hal_pool_initialize(
      &loom_runtime_virtual_storage_vtable, source->base.memory_contract,
      source->base.notification, (iree_hal_pool_wait_source_list_t){0},
      source->base.frontier_tracker, pool->host_allocator, &storage->base);
  if (iree_status_is_ok(status)) {
    iree_hal_tlsf_pool_options_t options = pool->allocator_options;
    options.trace_name = IREE_SV("loom-serve-storage");
    status = iree_hal_tlsf_pool_create(
        &storage->base, &options, pool->host_allocator, &storage->allocator);
    iree_hal_pool_release(&storage->base);
  }
  if (iree_status_is_ok(status)) {
    source->storage = storage;
  } else {
    iree_allocator_free(pool->host_allocator, storage);
  }
  return status;
}

typedef struct loom_runtime_storage_view_t {
  // Shared retirement claim outliving this return.
  loom_runtime_storage_views_t* views;
  // Independently returned when the view's last consumer retires.
  iree_hal_pool_reservation_t reservation;
} loom_runtime_storage_view_t;

struct loom_runtime_storage_views_t {
  // One reference per view and one during construction.
  iree_atomic_ref_count_t ref_count;
  // Borrowed TLSF allocator, protected by the retirement claim.
  loom_runtime_virtual_storage_t* storage;
  // One claim for the batch, released after its last reservation return.
  loom_runtime_retirement_t* retirement;
  // Original token history until publication. NULL for live consumer views.
  const iree_hal_pool_acquire_info_t* pending;
  // Callback payloads with stable addresses.
  loom_runtime_storage_view_t values[];
};

static void loom_runtime_storage_views_release(
    loom_runtime_storage_views_t* views) {
  if (!views) {
    return;
  }
  if (iree_atomic_ref_count_dec(&views->ref_count) == 1) {
    loom_runtime_retirement_t* retirement = views->retirement;
    iree_allocator_free(views->storage->source->owner->host_allocator, views);
    loom_runtime_retirement_release(retirement);
  }
}

static void loom_runtime_storage_view_release(void* user_data,
                                              iree_hal_buffer_t* buffer) {
  loom_runtime_storage_view_t* view = user_data;
  loom_runtime_storage_views_t* views = view->views;
  const iree_async_frontier_t* frontier = NULL;
  if (views->pending) {
    frontier = views->pending[view - views->values].reuse_frontier;
  } else {
    iree_hal_pool_advise_asan_reservations(
        views->storage->allocator, 1, &view->reservation,
        IREE_HAL_ASAN_RANGE_ADVICE_FLAG_RELEASED);
  }
  iree_hal_pool_release_reservations(views->storage->allocator, 1,
                                     &view->reservation, frontier);
  loom_runtime_storage_views_release(view->views);
}

// A nested subspan calls its release callback before dropping its source
// view. Give one view both obligations so model retirement joins the entire
// TLSF return, including a last return from a queue worker.
static iree_status_t loom_runtime_storage_materialize(
    loom_runtime_storage_acquisition_t* acquisition) {
  loom_runtime_virtual_storage_t* storage = acquisition->storage;
  iree_allocator_t host_allocator = storage->source->owner->host_allocator;
  loom_runtime_storage_views_t* views = NULL;
  iree_status_t status = iree_allocator_malloc_struct_array(
      host_allocator, sizeof(*views), acquisition->count,
      sizeof(*views->values), (void**)&views);
  if (iree_status_is_ok(status)) {
    iree_atomic_ref_count_init(&views->ref_count);
    views->storage = storage;
    views->retirement = acquisition->retirement;
    views->pending = acquisition->infos;
    loom_runtime_retirement_acquire(views->retirement);
  }
  iree_host_size_t i = 0;
  while (i < acquisition->count && iree_status_is_ok(status)) {
    loom_runtime_storage_view_t* view = &views->values[i];
    view->views = views;
    view->reservation = acquisition->reservations[i];
    iree_hal_pool_buffer_range_t range;
    status = iree_hal_pool_buffer_range_capture(storage->allocator,
                                                &acquisition->requests[i],
                                                &view->reservation, &range);
    if (iree_status_is_ok(status)) {
      status = iree_hal_pool_buffer_range_materialize(
          &range, 0, acquisition->requests[i].allocation_size, NULL,
          (iree_hal_buffer_release_callback_t){
              loom_runtime_storage_view_release, view},
          host_allocator, &acquisition->slots[i].buffer);
      iree_hal_pool_buffer_range_deinitialize(&range);
    }
    if (iree_status_is_ok(status)) {
      iree_atomic_ref_count_inc(&views->ref_count);
      ++i;
    }
  }
  // Materialized views return their own tokens, even on rollback.
  if (iree_status_is_ok(status)) {
    acquisition->views = views;
  }
  for (; i < acquisition->count; ++i) {
    iree_hal_pool_release_reservations(storage->allocator, 1,
                                       &acquisition->reservations[i],
                                       acquisition->infos[i].reuse_frontier);
  }
  loom_runtime_storage_views_release(views);
  return status;
}

static iree_status_t loom_runtime_storage_place(
    loom_runtime_storage_acquisition_t* acquisition) {
  if (!acquisition->count) {
    return iree_ok_status();
  }
  loom_runtime_virtual_storage_t* storage = acquisition->storage;
  iree_hal_pool_acquire_result_t result;
  IREE_RETURN_IF_ERROR(iree_hal_pool_acquire_reservations_sync(
      storage->allocator, acquisition->count, acquisition->requests, NULL,
      IREE_HAL_POOL_RESERVE_FLAG_NONE, acquisition->reservations,
      acquisition->infos, &result));
  if (result == IREE_HAL_POOL_ACQUIRE_EXHAUSTED ||
      result == IREE_HAL_POOL_ACQUIRE_OVER_BUDGET) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "cannot reserve addresses for permanent storage");
  }
  IREE_RETURN_IF_ERROR(loom_runtime_storage_materialize(acquisition));
  // A concurrent release can let TLSF return a prepared parent unused.
  // Commit only the ranges still held by this placement.
  iree_host_size_t retained = 0;
  iree_slim_mutex_lock(&storage->source->owner->mutex);
  for (iree_host_size_t i = 0; i < acquisition->entry_count; ++i) {
    loom_runtime_virtual_pool_entry_t* entry = acquisition->slots[i].entry;
    if (entry->state == VIRTUAL_POOL_ENTRY_RESERVED) {
      acquisition->slots[retained++].entry = entry;
      acquisition->ranges[acquisition->range_count++] =
          (loom_runtime_memory_range_t){entry->storage, 0, entry->range.length};
    }
  }
  iree_slim_mutex_unlock(&storage->source->owner->mutex);
  acquisition->entry_count = retained;
  return iree_ok_status();
}

// Keep mapped and failed ranges for reuse or checked teardown. Newly created
// addresses returned unbacked have never been published and need no detach.
static iree_status_t loom_runtime_storage_publish_entries(
    loom_runtime_storage_acquisition_t* acquisition) {
  loom_runtime_virtual_pool_source_t* source = acquisition->storage->source;
  loom_runtime_virtual_pool_t* pool = source->owner;
  iree_status_t status = iree_ok_status();
  while (acquisition->created) {
    loom_runtime_virtual_pool_entry_t* entry = acquisition->created;
    acquisition->created = entry->next;
    iree_slim_mutex_lock(&pool->mutex);
    if (entry->state == VIRTUAL_POOL_ENTRY_EMPTY) {
      iree_slim_mutex_unlock(&pool->mutex);
      iree_status_t cleanup = loom_runtime_virtual_buffer_free(entry->storage);
      if (iree_status_is_ok(cleanup)) {
        iree_hal_pool_buffer_range_deinitialize(&entry->range);
        iree_allocator_free(pool->host_allocator, entry);
        iree_slim_mutex_lock(&pool->mutex);
        --source->statistics.slab_count;
        iree_slim_mutex_unlock(&pool->mutex);
        continue;
      }
      status = iree_status_join(status, cleanup);
      iree_slim_mutex_lock(&pool->mutex);
      entry->state = VIRTUAL_POOL_ENTRY_FAILED;
    }
    entry->next = source->entries;
    source->entries = entry;
    iree_slim_mutex_unlock(&pool->mutex);
  }
  return status;
}

iree_status_t loom_runtime_storage_acquisition_advance(
    loom_runtime_storage_acquisition_t** pending, bool cancel) {
  loom_runtime_storage_acquisition_t* acquisition = *pending;
  if (!acquisition) {
    return iree_ok_status();
  }
  loom_runtime_virtual_storage_t* storage = acquisition->storage;
  loom_runtime_virtual_pool_source_t* source = storage->source;
  loom_runtime_virtual_pool_t* pool = source->owner;
  iree_status_t status = iree_ok_status();
  acquisition->cancelled |= cancel;
  cancel = acquisition->cancelled;
  if (!cancel && storage->active != acquisition) {
    if (storage->active) {
      return iree_ok_status();
    }
    storage->active = acquisition;
    status = loom_runtime_storage_place(acquisition);
  }
  if (iree_status_is_ok(status) && !cancel && !acquisition->operation &&
      acquisition->range_count) {
    loom_runtime_memory_commit_t prepared;
    loom_runtime_memory_admission_t admission;
    status = loom_runtime_memory_pool_prepare_commit(
        pool->memory_pool, acquisition->range_count, acquisition->ranges,
        &admission, &prepared);
    bool deferred = admission == LOOM_RUNTIME_MEMORY_ADMISSION_DEFERRED;
    if (iree_status_is_ok(status) && !deferred) {
      prepared.registration = acquisition->registration;
      status = acquisition->commit(acquisition->user_data, &prepared, &deferred,
                                   &acquisition->operation);
    }
    if (iree_status_is_ok(status) && deferred) {
      return iree_ok_status();
    }
    loom_runtime_memory_operation_set_observer(
        acquisition->operation, loom_runtime_virtual_pool_wake, pool);
  } else if (iree_status_is_ok(status) && !cancel &&
             !acquisition->range_count && acquisition->registration) {
    // TLSF reused live parents. Host storage and cold weights may still grow.
    status = loom_runtime_memory_admit_registration(pool->memory_pool, 0,
                                                    acquisition->registration);
  }
  if (acquisition->operation) {
    if (!loom_runtime_memory_operation_is_complete(acquisition->operation)) {
      return iree_ok_status();
    }
    status = iree_status_join(
        status,
        loom_runtime_memory_operation_query_status(acquisition->operation));
    // Returning a reservation without a bind restores the empty address.
    // Only a failed native edit requires preserving it for checked teardown.
    const loom_runtime_virtual_pool_entry_state_t state =
        iree_status_is_ok(status) ? VIRTUAL_POOL_ENTRY_ACQUIRED
        : loom_runtime_memory_operation_mapping_count(acquisition->operation)
            ? VIRTUAL_POOL_ENTRY_FAILED
            : VIRTUAL_POOL_ENTRY_RESERVED;
    loom_runtime_memory_operation_free(acquisition->operation);
    iree_slim_mutex_lock(&pool->mutex);
    source->statistics.bytes_committed = source->memory.committed_bytes;
    for (iree_host_size_t i = 0; i < acquisition->entry_count; ++i) {
      loom_runtime_virtual_pool_entry_set_state(acquisition->slots[i].entry,
                                                state);
    }
    iree_slim_mutex_unlock(&pool->mutex);
  }
  if (storage->active == acquisition) {
    if (iree_status_is_ok(status) && !cancel) {
      status = loom_runtime_storage_publish_entries(acquisition);
    }
    if (iree_status_is_ok(status) && !cancel) {
      if (acquisition->views) {
        iree_hal_pool_advise_asan_reservations(
            storage->allocator, acquisition->count, acquisition->reservations,
            IREE_HAL_ASAN_RANGE_ADVICE_FLAG_ALLOCATED);
        acquisition->views->pending = NULL;
      }
      for (iree_host_size_t i = 0; i < acquisition->count; ++i) {
        *acquisition->slots[i].target = acquisition->slots[i].buffer;
      }
    } else {
      // Return every private reservation before discarding new addresses.
      for (iree_host_size_t i = 0; i < acquisition->count; ++i) {
        iree_hal_buffer_release(acquisition->slots[i].buffer);
      }
      // An unpublished parent must not reenter TLSF's address-only inventory
      // through quarantine. All live views remain held.
      if (acquisition->entry_count) {
        loom_runtime_virtual_storage_trim(source);
      }
      status = iree_status_join(
          status, loom_runtime_storage_publish_entries(acquisition));
    }
    storage->active = NULL;
    loom_runtime_virtual_pool_wake(pool);
  }
  *pending = NULL;
  iree_allocator_free(pool->host_allocator, acquisition);
  iree_hal_pool_release(&source->base);
  return status;
}

iree_status_t loom_runtime_virtual_pool_acquire_storage(
    iree_hal_pool_t* base_source, loom_runtime_retirement_t* retirement,
    loom_runtime_storage_batch_t batch, loom_runtime_storage_commit_fn_t commit,
    void* user_data, bool* out_admitted,
    loom_runtime_storage_acquisition_t** out_acquisition) {
  *out_acquisition = NULL;
  if (out_admitted) {
    *out_admitted = false;
  }
  const iree_host_size_t count = batch.count;
  const iree_host_size_t range_count = batch.range_count;
  loom_runtime_virtual_pool_source_t* source =
      (loom_runtime_virtual_pool_source_t*)base_source;
  if (!count && !range_count) {
    if (batch.registration) {
      IREE_RETURN_IF_ERROR(loom_runtime_memory_admit_registration(
          source->owner->memory_pool, 0, batch.registration));
    }
    if (out_admitted) {
      *out_admitted = true;
    }
    return iree_ok_status();
  }
  if (!source->storage) {
    IREE_RETURN_IF_ERROR(loom_runtime_virtual_storage_create(source));
  }
  if (out_admitted && source->storage->active) {
    return iree_ok_status();
  }
  iree_host_size_t capacity = 0;
  if (!iree_host_size_checked_add(count, range_count, &capacity)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "too many permanent storage ranges");
  }
  iree_host_size_t total, requests_offset, reservations_offset, infos_offset;
  iree_host_size_t slots_offset, ranges_offset;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(loom_runtime_storage_acquisition_t), &total,
      IREE_STRUCT_FIELD(count, iree_hal_pool_reservation_request_t,
                        &requests_offset),
      IREE_STRUCT_FIELD(count, iree_hal_pool_reservation_t,
                        &reservations_offset),
      IREE_STRUCT_FIELD(count, iree_hal_pool_acquire_info_t, &infos_offset),
      IREE_STRUCT_FIELD(count, loom_runtime_storage_slot_t, &slots_offset),
      IREE_STRUCT_FIELD(capacity, loom_runtime_memory_range_t,
                        &ranges_offset)));
  uint8_t* data = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(source->owner->host_allocator,
                                             total, (void**)&data));
  loom_runtime_storage_acquisition_t* acquisition =
      (loom_runtime_storage_acquisition_t*)data;
  iree_hal_pool_retain(base_source);
  acquisition->storage = source->storage;
  acquisition->retirement = retirement;
  acquisition->commit = commit;
  acquisition->user_data = user_data;
  acquisition->registration = batch.registration;
  acquisition->count = count;
  acquisition->requests =
      (iree_hal_pool_reservation_request_t*)(data + requests_offset);
  acquisition->reservations =
      (iree_hal_pool_reservation_t*)(data + reservations_offset);
  acquisition->infos = (iree_hal_pool_acquire_info_t*)(data + infos_offset);
  acquisition->slots = (loom_runtime_storage_slot_t*)(data + slots_offset);
  acquisition->ranges = (loom_runtime_memory_range_t*)(data + ranges_offset);
  acquisition->range_count = range_count;
  if (count) {
    memcpy(acquisition->requests, batch.requests,
           count * sizeof(*batch.requests));
    for (iree_host_size_t i = 0; i < count; ++i) {
      acquisition->slots[i].target = batch.targets[i];
    }
  }
  if (range_count) {
    memcpy(acquisition->ranges, batch.ranges,
           range_count * sizeof(*batch.ranges));
  }
  *out_acquisition = acquisition;
  IREE_RETURN_IF_ERROR(
      loom_runtime_storage_acquisition_advance(out_acquisition, false));
  if (out_admitted) {
    if (*out_acquisition && !(*out_acquisition)->operation) {
      return loom_runtime_storage_acquisition_advance(out_acquisition, true);
    }
    *out_admitted = true;
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Queue acquisitions and idle backing
//===----------------------------------------------------------------------===//

static void loom_runtime_virtual_pool_finish_acquire(
    loom_runtime_virtual_pool_t* pool,
    loom_runtime_virtual_pool_acquire_t* acquire, iree_status_t status,
    bool admitted) {
  iree_hal_pool_acquire_result_t result = IREE_HAL_POOL_ACQUIRE_OVER_BUDGET;
  iree_slim_mutex_lock(&pool->mutex);
  pool->first = acquire->next;
  if (!pool->first) {
    pool->tail = &pool->first;
  }
  if (iree_status_is_ok(status) && admitted) {
    result = loom_runtime_virtual_pool_publish(
        acquire->source, acquire->count, acquire->requests, acquire->elements,
        acquire->requester, acquire->reservations, acquire->infos);
  } else {
    loom_runtime_virtual_pool_restore(
        acquire->acquired_count, acquire->elements,
        loom_runtime_memory_operation_mapping_count(acquire->operation) != 0);
    if (iree_status_is_ok(status)) {
      ++acquire->source->statistics.over_budget_count;
      memset(acquire->infos, 0, acquire->count * sizeof(*acquire->infos));
      if (acquire->count) {
        acquire->infos[0].result = result;
      }
    }
  }
  iree_slim_mutex_unlock(&pool->mutex);
  const iree_hal_pool_acquire_callback_t completion = acquire->completion;
  loom_runtime_memory_operation_free(acquire->operation);
  iree_allocator_free(pool->host_allocator, acquire);
  completion.fn(completion.user_data, status, result);
}

// Cold transactions publish as a whole. A returned capacity outcome rolls
// back the selected prefix; no caller receives partially reserved storage.
static void loom_runtime_virtual_pool_advance_acquisitions(
    loom_runtime_virtual_pool_t* pool) {
  iree_slim_mutex_lock(&pool->mutex);
  loom_runtime_virtual_pool_acquire_t* acquire = pool->first;
  iree_slim_mutex_unlock(&pool->mutex);
  while (acquire) {
    iree_status_t status = iree_ok_status();
    bool admitted = acquire->started;
    loom_runtime_memory_admission_t admission =
        LOOM_RUNTIME_MEMORY_ADMISSION_CAPACITY;
    while (!acquire->started && acquire->acquired_count < acquire->count &&
           iree_status_is_ok(status)) {
      const iree_host_size_t index = acquire->acquired_count;
      status = loom_runtime_virtual_pool_select(
          acquire->source, &acquire->requests[index], acquire->requester,
          acquire->flags, &acquire->source->entries, &acquire->elements[index]);
      if (iree_status_is_ok(status)) {
        ++acquire->acquired_count;
      }
    }
    if (!acquire->started && iree_status_is_ok(status)) {
      loom_runtime_memory_range_t inline_ranges[8];
      loom_runtime_memory_range_t* ranges = inline_ranges;
      if (acquire->count > IREE_ARRAYSIZE(inline_ranges)) {
        status =
            iree_allocator_malloc_array(pool->host_allocator, acquire->count,
                                        sizeof(*ranges), (void**)&ranges);
      }
      if (iree_status_is_ok(status)) {
        for (iree_host_size_t i = 0; i < acquire->count; ++i) {
          const loom_runtime_virtual_pool_entry_t* entry =
              acquire->elements[i].entry;
          ranges[i] = (loom_runtime_memory_range_t){entry->storage, 0,
                                                    entry->range.length};
        }
        status = loom_runtime_memory_pool_commit_async(
            pool->memory_pool, acquire->count, ranges, NULL, 0, &admission,
            &acquire->operation);
        admitted = admission == LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE;
        acquire->started = acquire->operation != NULL || admitted;
        loom_runtime_memory_operation_set_observer(
            acquire->operation, loom_runtime_virtual_pool_wake, pool);
      }
      if (ranges != inline_ranges) {
        iree_allocator_free(pool->host_allocator, ranges);
      }
    }
    if (iree_status_is_ok(status) &&
        admission == LOOM_RUNTIME_MEMORY_ADMISSION_DEFERRED) {
      // Preserve this accepted queue acquisition while native capacity returns.
      // A later owner turn retries the same selected ranges; completion may
      // already have published its wake, so do not re-query pending state here.
      break;
    }
    if (acquire->operation &&
        !loom_runtime_memory_operation_is_complete(acquire->operation)) {
      break;
    }
    status = iree_status_join(
        status, loom_runtime_memory_operation_query_status(acquire->operation));
    loom_runtime_virtual_pool_finish_acquire(pool, acquire, status, admitted);
    iree_slim_mutex_lock(&pool->mutex);
    acquire = pool->first;
    iree_slim_mutex_unlock(&pool->mutex);
  }
}

static void loom_runtime_virtual_pool_history_complete(void* user_data,
                                                       iree_status_t status) {
  loom_runtime_virtual_pool_entry_t* entry = user_data;
  loom_runtime_virtual_pool_t* pool = entry->source->owner;
  iree_slim_mutex_lock(&pool->mutex);
  entry->history_status = status;
  iree_atomic_fetch_sub(&entry->history_pending, 1, iree_memory_order_release);
  loom_runtime_virtual_pool_wake_locked(pool);
  iree_slim_mutex_unlock(&pool->mutex);
}

static void loom_runtime_virtual_pool_advance_trim(
    loom_runtime_virtual_pool_source_t* source) {
  loom_runtime_virtual_pool_t* pool = source->owner;
  iree_slim_mutex_lock(&pool->mutex);
  const bool requested = source->trim_requested;
  const uint64_t generation = source->trim_generation;
  iree_slim_mutex_unlock(&pool->mutex);
  if (!requested) {
    return;
  }
  loom_runtime_virtual_storage_trim(source);
  // Snapshot the immutable chain head; only this serialized owner adds nodes.
  // Logical callbacks only change states under the mutex.
  iree_device_size_t retained =
      source->memory.committed_bytes - source->memory.releasing_bytes;
  bool pending = false;
  for (loom_runtime_virtual_pool_entry_t* entry = source->entries; entry;
       entry = entry->next) {
    bool start = false;
    iree_slim_mutex_lock(&pool->mutex);
    if (source->trim_requested && entry->state == VIRTUAL_POOL_ENTRY_READY &&
        retained > source->trim_floor) {
      loom_runtime_virtual_pool_entry_set_state(entry,
                                                VIRTUAL_POOL_ENTRY_TRIMMING);
      retained -= entry->range.length;
      iree_atomic_store(&entry->history_pending, 2, iree_memory_order_relaxed);
      start = true;
    }
    const bool trimming = entry->state == VIRTUAL_POOL_ENTRY_TRIMMING;
    iree_slim_mutex_unlock(&pool->mutex);
    if (!trimming) {
      continue;
    }
    if (start) {
      const iree_async_frontier_t* frontier =
          loom_runtime_virtual_pool_frontier(entry);
      iree_status_t status = iree_ok_status();
      if (frontier) {
        status = iree_async_frontier_tracker_wait(
            pool->source->base.frontier_tracker, frontier,
            loom_runtime_virtual_pool_history_complete, entry, &entry->waiter);
      } else {
        loom_runtime_virtual_pool_history_complete(entry, iree_ok_status());
      }
      if (!iree_status_is_ok(status)) {
        loom_runtime_virtual_pool_history_complete(entry, status);
      }
      iree_atomic_fetch_sub(&entry->history_pending, 1,
                            iree_memory_order_acq_rel);
    }
    if (iree_atomic_load(&entry->history_pending, iree_memory_order_acquire)) {
      pending = true;
      continue;
    }
    // Acquire the mutex once after the final history claim to join the
    // callback's final wake/access, not merely its result publication.
    iree_slim_mutex_lock(&pool->mutex);
    iree_status_t status = entry->history_status;
    entry->history_status = iree_ok_status();
    iree_slim_mutex_unlock(&pool->mutex);
    if (!entry->operation && iree_status_is_ok(status)) {
      const loom_runtime_memory_range_t release = {
          entry->storage, 0,
          iree_hal_buffer_byte_length(
              loom_runtime_virtual_buffer_handle(entry->storage))};
      status = loom_runtime_memory_pool_trim_async(
          pool->memory_pool, 1, &release, NULL, 0, &entry->operation);
      loom_runtime_memory_operation_set_observer(
          entry->operation, loom_runtime_virtual_pool_wake, pool);
    }
    if (entry->operation &&
        !loom_runtime_memory_operation_is_complete(entry->operation)) {
      pending = true;
      continue;
    }
    status = iree_status_join(
        status, loom_runtime_memory_operation_query_status(entry->operation));
    loom_runtime_memory_operation_free(entry->operation);
    entry->operation = NULL;
    iree_slim_mutex_lock(&pool->mutex);
    if (iree_status_is_ok(status)) {
      // Successful actual completion and detach make old history irrelevant.
      entry->frontier.entry_count = 0;
      loom_runtime_virtual_pool_entry_set_state(entry,
                                                VIRTUAL_POOL_ENTRY_EMPTY);
    } else {
      loom_runtime_virtual_pool_entry_set_state(entry,
                                                VIRTUAL_POOL_ENTRY_FAILED);
      pool->failure = iree_status_join(pool->failure, status);
    }
    iree_slim_mutex_unlock(&pool->mutex);
  }
  iree_slim_mutex_lock(&pool->mutex);
  source->trim_requested = pending || source->trim_generation != generation;
  iree_slim_mutex_unlock(&pool->mutex);
}

iree_status_t loom_runtime_virtual_pool_advance(
    loom_runtime_virtual_pool_t* pool) {
  IREE_TRACE_ZONE_BEGIN(z0);
  for (loom_runtime_virtual_pool_source_t* source = pool->source; source;
       source = source->next) {
    loom_runtime_virtual_pool_advance_trim(source);
  }
  loom_runtime_virtual_pool_advance_acquisitions(pool);
  iree_slim_mutex_lock(&pool->mutex);
  for (loom_runtime_virtual_pool_source_t* source = pool->source; source;
       source = source->next) {
    source->statistics.bytes_committed = source->memory.committed_bytes;
  }
  iree_status_t status = iree_status_clone(pool->failure);
  iree_slim_mutex_unlock(&pool->mutex);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

bool loom_runtime_virtual_pool_is_pending(loom_runtime_virtual_pool_t* pool) {
  iree_slim_mutex_lock(&pool->mutex);
  bool pending = pool->first != NULL;
  for (loom_runtime_virtual_pool_source_t* source = pool->source; source;
       source = source->next) {
    pending |= source->trim_requested;
  }
  iree_slim_mutex_unlock(&pool->mutex);
  return pending;
}

iree_status_t loom_runtime_virtual_pool_reclaim(
    loom_runtime_virtual_pool_t* pool) {
  // The serialized owner is already running. Only actual history/native
  // completion should schedule it again if this return cannot finish now.
  iree_slim_mutex_lock(&pool->mutex);
  for (loom_runtime_virtual_pool_source_t* source = pool->source; source;
       source = source->next) {
    loom_runtime_virtual_pool_request_trim_locked(source, 0);
  }
  iree_slim_mutex_unlock(&pool->mutex);
  for (loom_runtime_virtual_pool_source_t* source = pool->source; source;
       source = source->next) {
    loom_runtime_virtual_pool_advance_trim(source);
  }
  return iree_status_clone(pool->failure);
}

bool loom_runtime_virtual_pool_is_reclaiming(
    loom_runtime_virtual_pool_t* pool) {
  iree_slim_mutex_lock(&pool->mutex);
  bool pending = false;
  for (loom_runtime_virtual_pool_source_t* source = pool->source; source;
       source = source->next) {
    pending |= source->trim_requested;
  }
  iree_slim_mutex_unlock(&pool->mutex);
  return pending;
}

typedef struct loom_runtime_virtual_pool_wait_t {
  // Borrowed physical owner, also providing this wait's notification.
  loom_runtime_virtual_pool_t* pool;
  // Owned terminal semaphore result, protected by the pool mutex.
  iree_status_t status;
  // Callback completion and its final access join under the pool mutex.
  bool complete;
} loom_runtime_virtual_pool_wait_t;

static void loom_runtime_virtual_pool_wait_complete(
    void* user_data, iree_async_semaphore_timepoint_t* timepoint,
    iree_status_t status) {
  loom_runtime_virtual_pool_wait_t* wait = user_data;
  loom_runtime_virtual_pool_t* pool = wait->pool;
  iree_slim_mutex_lock(&pool->mutex);
  wait->status = status;
  wait->complete = true;
  loom_runtime_virtual_pool_wake_locked(pool);
  iree_slim_mutex_unlock(&pool->mutex);
}

iree_status_t loom_runtime_virtual_pool_wait(loom_runtime_virtual_pool_t* pool,
                                             iree_hal_semaphore_t* semaphore,
                                             uint64_t value) {
  loom_runtime_virtual_pool_wait_t wait = {.pool = pool};
  iree_async_semaphore_timepoint_t timepoint = {
      .callback = loom_runtime_virtual_pool_wait_complete, .user_data = &wait};
  IREE_RETURN_IF_ERROR(iree_async_semaphore_acquire_timepoint(
      (iree_async_semaphore_t*)semaphore, value, &timepoint));
  // The exclusive outer owner waits on both execution and shared capacity
  // notifications. Joining all memory work would stall an independent warm
  // execution behind a cold acquisition whose native return is still pending.
  const loom_runtime_wake_callback_t previous =
      loom_runtime_memory_pool_set_observer(
          pool->memory_pool, loom_runtime_virtual_pool_wake, pool);
  iree_status_t status = iree_ok_status();
  bool complete = false;
  bool cancelled = false;
  while (!complete) {
    const iree_wait_token_t token =
        iree_notification_prepare_wait(&pool->notification);
    if (iree_status_is_ok(status)) {
      status = loom_runtime_virtual_pool_advance(pool);
    }
    if (!iree_status_is_ok(status) && !cancelled) {
      cancelled = true;
      complete = iree_async_semaphore_cancel_timepoint(
          (iree_async_semaphore_t*)semaphore, &timepoint);
    }
    iree_slim_mutex_lock(&pool->mutex);
    complete |= wait.complete;
    iree_slim_mutex_unlock(&pool->mutex);
    if (complete) {
      iree_notification_cancel_wait(&pool->notification);
    } else {
      iree_notification_commit_wait(&pool->notification, token,
                                    IREE_DURATION_ZERO,
                                    IREE_TIME_INFINITE_FUTURE);
    }
  }
  loom_runtime_memory_pool_set_observer(pool->memory_pool, previous.wake,
                                        previous.user_data);
  return iree_status_join(status, wait.status);
}

static void loom_runtime_virtual_pool_notify_waiter(void* user_data) {
  iree_notification_post(user_data, IREE_ALL_WAITERS);
}

iree_status_t loom_runtime_virtual_pool_await(loom_runtime_virtual_pool_t* pool,
                                              iree_notification_t* notification,
                                              iree_condition_fn_t condition,
                                              void* user_data) {
  iree_slim_mutex_lock(&pool->mutex);
  const loom_runtime_wake_callback_t previous = pool->observer;
  pool->observer = (loom_runtime_wake_callback_t){
      loom_runtime_virtual_pool_notify_waiter, notification};
  iree_slim_mutex_unlock(&pool->mutex);
  const loom_runtime_wake_callback_t previous_capacity =
      loom_runtime_memory_pool_set_observer(
          pool->memory_pool, loom_runtime_virtual_pool_notify_waiter,
          notification);
  iree_status_t status = iree_ok_status();
  bool complete = false;
  while (!complete) {
    const iree_wait_token_t token =
        iree_notification_prepare_wait(notification);
    status = iree_status_join(status, loom_runtime_virtual_pool_advance(pool));
    complete = condition(user_data);
    if (complete) {
      iree_notification_cancel_wait(notification);
    } else {
      iree_notification_commit_wait(notification, token, IREE_DURATION_ZERO,
                                    IREE_TIME_INFINITE_FUTURE);
    }
  }
  loom_runtime_virtual_pool_set_observer(pool, previous);
  loom_runtime_memory_pool_set_observer(
      pool->memory_pool, previous_capacity.wake, previous_capacity.user_data);
  return status;
}

static iree_status_t loom_runtime_virtual_pool_free_entries(
    loom_runtime_virtual_pool_source_t* source) {
  loom_runtime_virtual_pool_t* pool = source->owner;
  if (source->storage) {
    iree_hal_pool_release(source->storage->allocator);
    iree_allocator_free(pool->host_allocator, source->storage);
    source->storage = NULL;
  }
  iree_status_t status = iree_ok_status();
  while (source->entries && iree_status_is_ok(status)) {
    loom_runtime_virtual_pool_entry_t* entry = source->entries;
    iree_slim_mutex_lock(&pool->mutex);
    const bool pending = iree_atomic_load(&entry->history_pending,
                                          iree_memory_order_acquire) != 0;
    iree_slim_mutex_unlock(&pool->mutex);
    if (pending) {
      status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                "virtual backing still has live consumers");
    } else {
      // Joining accepted native operations here is final outer teardown only.
      loom_runtime_memory_operation_await(entry->operation);
      loom_runtime_memory_operation_free(entry->operation);
      entry->operation = NULL;
      status = loom_runtime_virtual_buffer_free(entry->storage);
    }
    if (iree_status_is_ok(status)) {
      iree_hal_pool_buffer_range_deinitialize(&entry->range);
      source->entries = entry->next;
      iree_status_free(entry->history_status);
      iree_allocator_free(pool->host_allocator, entry);
    }
  }
  return status;
}

iree_status_t loom_runtime_virtual_pool_free(
    loom_runtime_virtual_pool_t* pool) {
  if (!pool) {
    return iree_ok_status();
  }
  loom_runtime_virtual_pool_return_idle_storage(pool);
  iree_slim_mutex_lock(&pool->mutex);
  bool acquired = pool->first != NULL;
  bool borrowed = false;
  for (const loom_runtime_virtual_pool_source_t* source = pool->source; source;
       source = source->next) {
    acquired |= source->statistics.reservation_count != 0;
    borrowed |=
        iree_atomic_ref_count_load(&source->base.resource.ref_count) != 1;
  }
  iree_slim_mutex_unlock(&pool->mutex);
  if (borrowed || acquired) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "virtual backing still has live sources or reservations");
  }
  iree_status_t status = iree_ok_status();
  for (loom_runtime_virtual_pool_source_t* source = pool->source;
       source && iree_status_is_ok(status); source = source->next) {
    status = loom_runtime_virtual_pool_free_entries(source);
  }
  if (iree_status_is_ok(status)) {
    loom_runtime_virtual_pool_source_t* source = pool->source;
    while (source) {
      loom_runtime_virtual_pool_source_t* next = source->next;
      iree_hal_pool_release(&source->base);
      if (source != pool->source) {
        iree_allocator_free(pool->host_allocator, source);
      }
      source = next;
    }
    iree_status_free(pool->failure);
    iree_notification_deinitialize(&pool->notification);
    iree_slim_mutex_deinitialize(&pool->mutex);
    iree_allocator_free(pool->host_allocator, pool);
  }
  return status;
}
