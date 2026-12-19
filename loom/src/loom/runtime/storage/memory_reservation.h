// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_STORAGE_MEMORY_RESERVATION_H_
#define LOOM_RUNTIME_STORAGE_MEMORY_RESERVATION_H_

#include "iree/async/util/semaphore_wait.h"
#include "iree/base/internal/atomic_slist.h"
#include "iree/base/threading/mutex.h"
#include "iree/base/threading/notification.h"
#include "iree/hal/memory/tlsf.h"
#include "iree/hal/pool_wait.h"
#include "loom/runtime/storage/backing_directory.h"
#include "loom/runtime/storage/memory.h"

#ifdef __cplusplus
extern "C" {
#endif

struct loom_runtime_memory_pool_t {
  // Allocator owning pool, buffer, and slab metadata.
  iree_allocator_t host_allocator;
  // Associates pending physical acquisitions with their host continuations.
  iree_async_semaphore_wait_context_t source_waits;
  // Borrowed sealed group outliving all source pools and virtual buffers.
  iree_hal_device_group_t* group;
  // Immutable bounds policy shared by roots and logical allocators.
  iree_hal_asan_pool_options_t asan;
  // Native mapping source and independent physical commitment account.
  loom_runtime_allocation_source_t source;
  // Serialized parent/slot inventory; one HAL owner per native allocation.
  loom_runtime_backing_pages_t* pages;
  // Exact reusable whole-weight geometry.
  iree_hal_pool_reservation_request_t weight_request;
  // Fixed physical mapping slot geometry, independent of logical tensor blocks.
  iree_hal_pool_reservation_request_t packed_request;
  // Borrowed queue accepting batched allocation and mapping operations.
  iree_hal_queue_t* queue;
  // Exact virtual-target scope; family storage trails this object.
  iree_hal_pool_scope_t scope;
  // All sites admitted by the virtual-target scope in this sealed group.
  iree_hal_memory_scope_t mapping_scope;
  // Capacity observation independent of any model's completion semaphore.
  iree_hal_pool_wait_t* capacity_wait;
  // Protects capacity completion and pool observer lifetime only.
  iree_slim_mutex_t capacity_mutex;
  // Outer teardown waits for a committed capacity observation to retire.
  iree_notification_t capacity_notification;
  // A committed capacity observation owns its callback storage.
  bool capacity_pending;
  // The owner withdrew an observation after its returned backing retired.
  bool capacity_withdrawn;
  // Callback-owned failure transferred to the serialized owner on collection.
  iree_status_t capacity_status;
  // The capacity source failed and cannot admit another observation.
  bool capacity_failed;
  // Finite physical admission ceiling selected when the pool is created.
  uint64_t limit_bytes;
  // Accounting across all buffers, with physical allocations counted once.
  loom_runtime_storage_statistics_t statistics;
  // Logical live and accepted backing, independent of physical retention.
  loom_runtime_memory_demand_t demand;
  // Accepted physical cost no longer retained by inventory or permanent loss.
  uint64_t retiring_bytes;
  // Explicit physical trim, reapplied until accepted detachments return.
  struct {
    // Total native bytes the caller wishes to retain, including live storage.
    uint64_t target_bytes;
    // Reapply while accepted private unmaps may return more idle parents.
    bool pending;
  } trim;
  // Owner-only list of accepted operations awaiting result publication.
  loom_runtime_memory_operation_t* pending_operations;
  // Callback-to-owner handoff of operations ready for publication.
  iree_atomic_slist_t completed_operations;
  // Owner wake copied into operations and capacity observations.
  struct {
    // Nonblocking callback; detachment joins every accepted copy.
    void (*wake)(void* user_data);
    // Borrowed scheduling owner, never accessed after detachment.
    void* user_data;
  } observer;
  // Borrowed owner of cold capacity reclamation, separate from slab mechanics.
  loom_runtime_memory_reclaimer_t reclaimer;
  // Owned shared capacity-observation or reclamation failure.
  iree_status_t failure;
};

// Mapping serialization and failure are properties of the native reservation,
// including when several independently resident buffers occupy its ranges.
typedef struct loom_runtime_memory_target_t {
  // Retained last mapping completion; source allocation remains independent.
  iree_hal_semaphore_t* mapping_completion;
  // Owned incomplete-edit failure requiring checked whole-target detach.
  iree_status_t failure;
  // Terminal checked removal permits physical cleanup, never further execution.
  bool detached;
} loom_runtime_memory_target_t;

// Owned HAL view and capacity for whole-view bounds updates. Relocation
// transfers both together until the previous translation retires.
typedef struct loom_runtime_memory_address_t {
  // Standalone reservation or view into a shared arena.
  iree_hal_buffer_t* handle;
  // Optional capacity for ordered advice, released before the view.
  iree_hal_resource_t* asan_owner;
} loom_runtime_memory_address_t;

// Creates an initially unbacked address with an exact logical prefix.
iree_status_t loom_runtime_memory_address_reserve(
    loom_runtime_memory_pool_t* pool,
    const iree_hal_virtual_buffer_options_t* options,
    iree_device_size_t user_length, loom_runtime_memory_address_t* out_address);

// Replaces the logical prefix. Zero returns the full range to poison.
void loom_runtime_memory_address_advise(
    const loom_runtime_memory_address_t* address,
    iree_device_size_t user_length);

// Releases ownership after checked removal of any native mappings.
void loom_runtime_memory_address_deinitialize(
    loom_runtime_memory_address_t* address);

struct loom_runtime_memory_arena_t {
  // Borrowed physical owner outliving the arena and every allocated range.
  loom_runtime_memory_pool_t* pool;
  // Owned address interval, independent of physical payload and range views.
  loom_runtime_memory_address_t address;
  // Shared native mapping order and failure domain for every allocated range.
  loom_runtime_memory_target_t target;
  // Native geometry governing independent ranges and their physical slabs.
  loom_runtime_memory_geometry_t geometry;
  // Address-only allocation metadata; leases return after actual retirement.
  iree_hal_memory_tlsf_t ranges;
};

struct loom_runtime_virtual_buffer_t {
  // Borrowed physical owner outliving this reservation.
  loom_runtime_memory_pool_t* pool;
  // Borrowed caller accounting group, independent of the shared pool budget.
  loom_runtime_storage_statistics_t* statistics;
  // Owned stable virtual reservation or range view, independent of backing.
  loom_runtime_memory_address_t address;
  // Previous standalone reservation retained through cold growth mapping.
  // Failed growth keeps both targets until checked teardown.
  loom_runtime_memory_address_t previous;
  // Shared native-target state, or owned trailing state for a standalone root.
  loom_runtime_memory_target_t* target;
  // Borrowed address allocator, NULL when this buffer owns its reservation.
  loom_runtime_memory_arena_t* arena;
  // Address lease returned only after consumers and backing edits retire.
  iree_hal_memory_tlsf_block_index_t block_index;
  // Validated physical geometry, independent of other reservations.
  loom_runtime_memory_geometry_t geometry;
  // Required virtual base alignment, preserved across reservation growth.
  iree_device_size_t alignment;
  // Native-aligned reservation extent, including its exact short tail.
  iree_device_size_t byte_length;
  // Largest logical extent requested within the native reservation.
  iree_device_size_t user_length;
  // Number of slots spanning the reservation, including an optional short tail.
  iree_host_size_t slab_count;
  // Regular slots with physical or accepted backing; excludes a short tail.
  iree_host_size_t backed_regular_count;
  // Physical ownership kind of regular mapping slots.
  loom_runtime_backing_kind_t regular_kind;
  // Physical ownership kind of the final possibly shorter mapping slot.
  loom_runtime_backing_kind_t tail_kind;
  // Native cost of one dedicated regular extent; zero for reusable classes.
  uint64_t regular_cost;
  // Native cost of the final dedicated extent, including alignment padding.
  uint64_t tail_cost;
  // Independent page ownership in sparse groups of adjacent mappings.
  loom_runtime_backing_directory_t backing;
};

static inline iree_device_size_t loom_runtime_memory_slab_length(
    const loom_runtime_virtual_buffer_t* buffer, iree_host_size_t index) {
  return iree_min(buffer->geometry.mapping_size,
                  buffer->byte_length - index * buffer->geometry.mapping_size);
}

static inline uint64_t loom_runtime_memory_range_length(
    const loom_runtime_virtual_buffer_t* buffer, iree_host_size_t index,
    iree_host_size_t count) {
  return (count - 1) * buffer->geometry.mapping_size +
         loom_runtime_memory_slab_length(buffer, index + count - 1);
}

static inline iree_host_size_t loom_runtime_memory_range_end(
    const loom_runtime_memory_range_t* range) {
  const uint64_t stride = range->buffer->geometry.mapping_size;
  return range->length ? (range->offset + range->length - 1) / stride + 1
                       : range->offset / stride;
}

static inline loom_runtime_backing_cursor_t loom_runtime_memory_range_iterate(
    const loom_runtime_memory_range_t* range) {
  return loom_runtime_backing_directory_iterate(
      &range->buffer->backing,
      range->offset / range->buffer->geometry.mapping_size,
      loom_runtime_memory_range_end(range));
}

static inline uint64_t loom_runtime_memory_slab_cost(
    const loom_runtime_virtual_buffer_t* buffer, iree_host_size_t index) {
  return index + 1 == buffer->slab_count ? buffer->tail_cost
                                         : buffer->regular_cost;
}

// Accumulates the backing classes and native costs of a contiguous interval.
void loom_runtime_memory_range_add_demand(
    loom_runtime_memory_demand_t* demand,
    const loom_runtime_virtual_buffer_t* buffer, iree_host_size_t index,
    iree_host_size_t count);

// Records the physical assignment before native submission. An allocation
// failure can leave an assigned prefix; clearing the interval cancels it.
iree_status_t loom_runtime_memory_assign_backing(
    loom_runtime_virtual_buffer_t* buffer, iree_host_size_t index,
    iree_host_size_t count, loom_runtime_backing_slot_t slot);
void loom_runtime_memory_clear_backing(loom_runtime_virtual_buffer_t* buffer,
                                       iree_host_size_t index,
                                       iree_host_size_t count);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_STORAGE_MEMORY_RESERVATION_H_
