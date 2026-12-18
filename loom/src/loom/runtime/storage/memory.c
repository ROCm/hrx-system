// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/storage/memory.h"

#include "iree/async/semaphore.h"
#include "iree/async/util/semaphore_wait.h"
#include "iree/base/internal/atomic_slist.h"
#include "iree/base/threading/mutex.h"
#include "iree/base/threading/notification.h"
#include "iree/hal/memory/tlsf.h"
#include "iree/hal/pool_wait.h"
#include "iree/hal/utils/host_wait.h"
#include "loom/runtime/storage/backing_directory.h"
#include "loom/runtime/storage/backing_pages.h"
#include "loom/runtime/storage/backing_plan.h"
#include "loom/runtime/storage/memory_reservation.h"

struct loom_runtime_memory_pool_t {
  // Allocator owning pool, buffer, and slab metadata.
  iree_allocator_t host_allocator;
  // Associates pending physical acquisitions with their host continuations.
  iree_async_semaphore_wait_context_t source_waits;
  // Borrowed sealed group outliving all source pools and virtual buffers.
  iree_hal_device_group_t* group;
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

struct loom_runtime_memory_arena_t {
  // Borrowed physical owner outliving the arena and every allocated range.
  loom_runtime_memory_pool_t* pool;
  // Owned address interval, independent of physical payload and range views.
  iree_hal_buffer_t* handle;
  // Shared native mapping order and failure domain for every allocated range.
  loom_runtime_memory_target_t target;
  // Native geometry governing independent ranges and their physical slabs.
  loom_runtime_memory_geometry_t geometry;
  // Address-only allocation metadata; leases return after actual retirement.
  iree_hal_memory_tlsf_t ranges;
};

// Accepted logical ownership survives a failed physical acquisition.
typedef struct loom_runtime_memory_selection_t {
  // Reservation whose logical ownership changes.
  loom_runtime_virtual_buffer_t* buffer;
  // First selected logical page.
  iree_host_size_t begin;
  // Exclusive end of consecutive selected pages.
  iree_host_size_t end;
} loom_runtime_memory_selection_t;

// One native map submission and its terminal observation.
typedef struct loom_runtime_memory_stage_t {
  // Owned native timeline, distinct from caller readiness.
  iree_hal_semaphore_t* semaphore;
  // Embedded observation retained until native retirement.
  iree_async_semaphore_timepoint_t timepoint;
} loom_runtime_memory_stage_t;

typedef struct loom_runtime_memory_relocation_t {
  // Buffer moving its existing physical ownership to a larger reservation.
  loom_runtime_virtual_buffer_t* buffer;
  // Publication of the new address precedes unbinding the old address.
  loom_runtime_memory_stage_t bind;
} loom_runtime_memory_relocation_t;

// Present in the mapping allocation only when physical parents are pending.
typedef struct loom_runtime_memory_sources_t {
  // Unique parent readiness points, borrowed through the reservation.
  iree_hal_semaphore_list_t dependencies;
  // Completes when every native acquisition has retired, including on failure.
  iree_hal_host_wait_t wait;
  // Tracker and timepoints share the mapping allocation.
  iree_allocator_inline_storage_t tracker;
} loom_runtime_memory_sources_t;

struct loom_runtime_memory_operation_t {
  // Submission, native mappings, and any source join each own one claim.
  iree_atomic_int32_t pending;
  // Final native mapping used by subsequent edits of the same reservation.
  loom_runtime_memory_stage_t mapping;
  // Source acquisition result, or the first bind result during relocation.
  iree_status_t source_status;
  // Result of the final native bind or unbind.
  iree_status_t mapping_status;
  // Complete native growth captured before source IO.
  loom_runtime_backing_growth_t growth;
  // Physical sources captured before native submission.
  loom_runtime_backing_plan_t plan;
  // The first private stage established or retained physical ownership.
  bool keep_backing;
  // Unique pending-parent readiness, captured alongside native mappings.
  loom_runtime_memory_sources_t* sources;
  // Owned native mapping batch followed by the semaphore wait storage.
  iree_hal_memory_mapping_t* mappings;
  // Number of native mapping runs produced by the latest mapping stage.
  iree_host_size_t mapping_count;
  // Owned predecessor mapping references, at most one per edited reservation.
  iree_hal_semaphore_list_t mapping_waits;
  // Borrowed pool outliving the operation and every reservation.
  loom_runtime_memory_pool_t* pool;
  // Next operation in the owner-only pending publication list.
  loom_runtime_memory_operation_t* pending_next;
  // Previous link naming this operation in the owner-only pending list.
  loom_runtime_memory_operation_t** pending_previous_link;
  // Callback-to-owner handoff after the final native completion claim.
  iree_atomic_slist_entry_t completed_entry;
  // Readiness signaled after native mapping publication, retained by this job.
  iree_hal_semaphore_t* readiness;
  // Caller-selected readiness payload.
  uint64_t value;
  // Release existing physical ownership instead of constructing new backing.
  bool releasing;
  // Extra bind stage in this operation's trailing storage only for relocation.
  loom_runtime_memory_relocation_t* relocation;
  // Joins completion and observer access before the caller releases the job.
  iree_slim_mutex_t mutex;
  // Outer-thread wait only; shared task workers never wait here.
  iree_notification_t notification;
  // Submission and all required stages have released captured ownership;
  // protected by mutex.
  bool complete;
  // Serialized owner has installed native results and returned unmapped slots;
  // protected by mutex.
  bool published;
  // Owned terminal result, independent of other operations on the same pool.
  iree_status_t status;
  // Native edits failed after backing could change; affected targets require
  // checked detach before their physical sources can be released.
  bool invalidates_backing;
  // Optional owner scheduling callback, protected by mutex.
  void (*wake)(void* user_data);
  // Borrowed callback payload, joined by detachment or final observation.
  void* user_data;
  // Pool-owner scheduling copy, independent of the caller's retirement wake.
  struct {
    // Protected by the operation mutex; never reenters the pool.
    void (*wake)(void* user_data);
    // Borrowed owner, joined by pool observer detachment.
    void* user_data;
  } observer;
  // Number of contiguous selections in caller order for a new commitment.
  iree_host_size_t selection_count;
  // Logical selections for acquisition failure, including unclaimed pages.
  loom_runtime_memory_selection_t* selections;
  // Each logical selection needs at least one physical run. Fragmentation
  // beyond that bound spills into the operation's private plan storage.
  loom_runtime_backing_run_t initial_runs[];
};

static void loom_runtime_memory_pool_collect(loom_runtime_memory_pool_t* pool);

static void loom_runtime_memory_capacity_completed(void* user_data,
                                                   iree_status_t status) {
  loom_runtime_memory_pool_t* pool = user_data;
  iree_slim_mutex_lock(&pool->capacity_mutex);
  if (pool->capacity_withdrawn && iree_status_is_cancelled(status)) {
    iree_status_ignore(status);
    status = iree_ok_status();
  }
  pool->capacity_status = iree_status_join(pool->capacity_status, status);
  pool->capacity_pending = false;
  pool->capacity_withdrawn = false;
  iree_notification_post(&pool->capacity_notification, IREE_ALL_WAITERS);
  if (pool->observer.wake) {
    pool->observer.wake(pool->observer.user_data);
  }
  iree_slim_mutex_unlock(&pool->capacity_mutex);
}

static bool loom_runtime_memory_capacity_is_idle(void* user_data) {
  loom_runtime_memory_pool_t* pool = user_data;
  iree_slim_mutex_lock(&pool->capacity_mutex);
  const bool idle = !pool->capacity_pending;
  iree_slim_mutex_unlock(&pool->capacity_mutex);
  return idle;
}

void loom_runtime_memory_demand_add(loom_runtime_memory_demand_t* demand,
                                    loom_runtime_memory_demand_t additional) {
  demand->packed_bytes += additional.packed_bytes;
  demand->weight_bytes += additional.weight_bytes;
  demand->dedicated_bytes += additional.dedicated_bytes;
  demand->packed_count += additional.packed_count;
  demand->dedicated_cost += additional.dedicated_cost;
}

uint64_t loom_runtime_memory_demand_total(loom_runtime_memory_demand_t demand) {
  return demand.packed_bytes + demand.weight_bytes + demand.dedicated_bytes;
}

// Native credits are authoritative even while unrelated constructors are
// pending. Inventory owns retained parents; all remaining live charges are
// actual native retirement. Logical counters never authorize physical reuse.
static void loom_runtime_memory_pool_observe_retirement(
    loom_runtime_memory_pool_t* pool) {
  const uint64_t charged = iree_hal_memory_budget_charged(pool->source.budget);
  const uint64_t abandoned =
      iree_hal_memory_budget_abandoned(pool->source.budget);
  const uint64_t retained = loom_runtime_backing_pages_retained(pool->pages);
  // Observation only: source statistics never authorize admission or reuse.
  iree_hal_pool_stats_t native;
  iree_hal_pool_query_stats(pool->source.pool, &native);
  pool->statistics.peak_bytes =
      iree_max(pool->statistics.peak_bytes, native.bytes_committed);
  pool->statistics.abandoned_bytes = abandoned;
  pool->retiring_bytes =
      charged > retained + abandoned ? charged - retained - abandoned : 0;
}

static uint64_t loom_runtime_memory_growth_cost(
    const loom_runtime_memory_pool_t* pool,
    loom_runtime_memory_demand_t demand) {
  return loom_runtime_backing_pages_growth_cost(
      pool->pages, demand.packed_count,
      demand.weight_bytes / pool->weight_request.allocation_size,
      demand.dedicated_cost);
}

static uint64_t loom_runtime_memory_pool_projected_bytes(
    const loom_runtime_memory_pool_t* pool,
    loom_runtime_memory_demand_t additional) {
  const uint64_t charged = iree_hal_memory_budget_charged(pool->source.budget);
  const uint64_t growth = loom_runtime_memory_growth_cost(pool, additional);
  return growth > UINT64_MAX - charged ? UINT64_MAX : charged + growth;
}

static void loom_runtime_memory_native_wake(void* user_data) {
  loom_runtime_memory_pool_t* pool = user_data;
  iree_slim_mutex_lock(&pool->capacity_mutex);
  if (pool->observer.wake) {
    pool->observer.wake(pool->observer.user_data);
  }
  iree_slim_mutex_unlock(&pool->capacity_mutex);
}

// Arms a one-shot capacity wake only while native retirement can make progress.
// Prepare precedes the final query so a concurrent free cannot lose its wake.
// True preserves an observed wait even if its callback races this return: one
// capacity change does not establish that every native release has retired.
static bool loom_runtime_memory_pool_observe_capacity(
    loom_runtime_memory_pool_t* pool) {
  if (pool->capacity_failed) {
    return false;
  }
  if (!loom_runtime_memory_capacity_is_idle(pool)) {
    loom_runtime_memory_pool_observe_retirement(pool);
    if (!pool->retiring_bytes) {
      // A native return can finish before this observation is armed. Withdraw
      // the obsolete wait when no further native free remains to signal it.
      iree_slim_mutex_lock(&pool->capacity_mutex);
      pool->capacity_withdrawn = pool->capacity_pending;
      iree_slim_mutex_unlock(&pool->capacity_mutex);
      iree_hal_pool_wait_cancel(pool->capacity_wait);
    }
    return true;
  }
  iree_hal_pool_wait_prepare(pool->capacity_wait);
  loom_runtime_memory_pool_observe_retirement(pool);
  if (!pool->retiring_bytes) {
    iree_hal_pool_wait_abort(pool->capacity_wait);
    return false;
  }
  iree_slim_mutex_lock(&pool->capacity_mutex);
  pool->capacity_pending = true;
  iree_slim_mutex_unlock(&pool->capacity_mutex);
  iree_hal_pool_wait_commit(pool->capacity_wait, iree_infinite_timeout(),
                            (iree_hal_pool_wait_callback_t){
                                loom_runtime_memory_capacity_completed, pool});
  return true;
}

iree_status_t loom_runtime_memory_pool_allocate(
    iree_hal_device_group_t* group, iree_hal_pool_scope_t scope,
    iree_hal_pool_t* storage_pool, iree_hal_queue_t* queue,
    loom_runtime_memory_geometry_t weight_geometry,
    loom_runtime_memory_geometry_t state_geometry,
    loom_runtime_memory_pool_options_t options, iree_allocator_t host_allocator,
    loom_runtime_memory_pool_t** out_pool) {
  *out_pool = NULL;
  iree_hal_pool_capabilities_t capabilities;
  iree_hal_pool_query_capabilities(storage_pool, &capabilities);
  uint64_t limit_bytes = loom_runtime_allocation_limit(&capabilities);
  if (options.limit_bytes) {
    limit_bytes = iree_min(limit_bytes, options.limit_bytes);
  }
  if (limit_bytes == UINT64_MAX) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "elastic storage requires a finite limit. Specify memory_bytes when "
        "the backing source has no known capacity or allocation limit");
  }
  loom_runtime_memory_pool_t* pool = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_struct_array(
      host_allocator, sizeof(*pool), scope.family_count,
      sizeof(iree_hal_pool_family_access_t), (void**)&pool));
  memset(pool, 0, sizeof(*pool));
  pool->host_allocator = host_allocator;
  pool->group = group;
  pool->queue = queue;
  pool->scope = scope;
  pool->scope.families = (iree_hal_pool_family_access_t*)(pool + 1);
  memcpy((void*)pool->scope.families, scope.families,
         scope.family_count * sizeof(*scope.families));
  pool->mapping_scope = (iree_hal_memory_scope_t){
      iree_hal_device_group_memory_domain(group), IREE_HAL_MEMORY_SCOPE_ANY};
  pool->limit_bytes = limit_bytes;
  iree_async_semaphore_wait_context_initialize(&pool->source_waits);
  iree_slim_mutex_initialize(&pool->capacity_mutex);
  iree_atomic_slist_initialize(&pool->completed_operations);
  iree_notification_initialize(&pool->capacity_notification);
  pool->weight_request = iree_hal_make_pool_reservation_request(
      weight_geometry.mapping_size, weight_geometry.granularity);
  // Small storage and workspace mappings retain native-sized physical slots
  // even when mutable state uses larger independently replaced extents.
  pool->packed_request = iree_hal_make_pool_reservation_request(
      state_geometry.minimum_size, state_geometry.granularity);
  const uint64_t parent_granularity =
      iree_max(state_geometry.granularity, capabilities.maintenance_alignment);
  const iree_hal_pool_reservation_request_t parent_request =
      iree_hal_make_pool_reservation_request(
          iree_device_align(state_geometry.backing_size, parent_granularity),
          iree_min(parent_granularity, capabilities.max_allocation_alignment));
  iree_status_t status = loom_runtime_allocation_source_initialize(
      storage_pool, &capabilities, limit_bytes, host_allocator, &pool->source);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_backing_pages_allocate(
        storage_pool,
        iree_hal_queue_family_device(iree_hal_queue_family(queue)),
        pool->packed_request, parent_request, pool->weight_request,
        loom_runtime_memory_native_wake, pool, host_allocator, &pool->pages);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_pool_wait_allocate(storage_pool, host_allocator,
                                         &pool->capacity_wait);
  }
  if (iree_status_is_ok(status) && options.prewarm_bytes) {
    status = loom_runtime_backing_pages_prewarm(
        pool->pages, pool->source.budget, options.prewarm_bytes);
  }
  if (iree_status_is_ok(status)) {
    *out_pool = pool;
  } else {
    loom_runtime_memory_pool_free(pool);
  }
  return status;
}

void loom_runtime_memory_pool_free(loom_runtime_memory_pool_t* pool) {
  if (!pool) {
    return;
  }
  IREE_ASSERT(!pool->statistics.reserved_bytes &&
              !pool->statistics.committed_bytes && !pool->pending_operations);
  if (!loom_runtime_memory_capacity_is_idle(pool)) {
    iree_hal_pool_wait_cancel(pool->capacity_wait);
    iree_notification_await(&pool->capacity_notification,
                            loom_runtime_memory_capacity_is_idle, pool,
                            iree_infinite_timeout());
  }
  iree_hal_pool_wait_free(pool->capacity_wait);
  iree_status_free(pool->capacity_status);
  iree_status_free(pool->failure);
  iree_notification_deinitialize(&pool->capacity_notification);
  iree_atomic_slist_deinitialize(&pool->completed_operations);
  iree_slim_mutex_deinitialize(&pool->capacity_mutex);
  iree_async_semaphore_wait_context_deinitialize(&pool->source_waits);
  loom_runtime_backing_pages_free(pool->pages);
  loom_runtime_allocation_source_deinitialize(&pool->source);
  iree_allocator_free(pool->host_allocator, pool);
}

void loom_runtime_memory_pool_register_source(
    loom_runtime_memory_pool_t* pool, loom_runtime_allocation_group_t* group) {
  loom_runtime_allocation_group_add(group, &pool->source);
}

iree_status_t loom_runtime_memory_admit_registration(
    const loom_runtime_memory_pool_t* pool, uint64_t placed_bytes,
    const loom_runtime_memory_registration_t* registration) {
  // Placement may have split an idle weight parent or provided reusable
  // slots. Price the next purchase against that inventory.
  const loom_runtime_memory_demand_t weights = registration->weights;
  uint64_t activation_bytes = 0;
  if (loom_runtime_memory_demand_total(weights)) {
    activation_bytes = loom_runtime_backing_pages_minimum_growth(
        pool->pages, weights.packed_count,
        weights.weight_bytes / pool->weight_request.allocation_size,
        weights.dedicated_cost);
  }
  return loom_runtime_allocation_admit(registration->group->sources,
                                       &pool->source, placed_bytes,
                                       activation_bytes, registration->fresh);
}

loom_runtime_storage_statistics_t loom_runtime_memory_pool_statistics(
    loom_runtime_memory_pool_t* pool) {
  loom_runtime_memory_pool_collect(pool);
  loom_runtime_memory_pool_observe_retirement(pool);
  loom_runtime_storage_statistics_t statistics = pool->statistics;
  iree_hal_pool_stats_t native;
  iree_hal_pool_query_stats(pool->source.pool, &native);
  statistics.committed_bytes = native.bytes_committed;
  statistics.cached_bytes = loom_runtime_backing_pages_cached(pool->pages);
  statistics.releasing_bytes += pool->retiring_bytes;
  return statistics;
}

uint64_t loom_runtime_memory_pool_query_slabs(
    const loom_runtime_memory_pool_t* pool, iree_host_size_t capacity,
    loom_runtime_slab_layout_t* out_slabs) {
  return loom_runtime_backing_pages_query_slabs(pool->pages, capacity,
                                                out_slabs);
}

loom_runtime_storage_statistics_t loom_runtime_memory_pool_snapshot(
    const loom_runtime_memory_pool_t* pool) {
  return pool->statistics;
}

uint64_t loom_runtime_memory_pool_retained_bytes(
    const loom_runtime_memory_pool_t* pool) {
  return iree_hal_memory_budget_charged(pool->source.budget);
}

static void loom_runtime_memory_pool_trim_cache(
    loom_runtime_memory_pool_t* pool, uint64_t target_bytes,
    loom_runtime_memory_demand_t additional) {
  const uint64_t projected =
      loom_runtime_memory_pool_projected_bytes(pool, additional);
  const uint64_t excess =
      projected > target_bytes ? projected - target_bytes : 0;
  const uint64_t to_return =
      excess > pool->retiring_bytes ? excess - pool->retiring_bytes : 0;
  loom_runtime_backing_pages_trim(
      pool->pages, to_return, additional.packed_count,
      additional.weight_bytes / pool->weight_request.allocation_size);
  loom_runtime_memory_pool_observe_retirement(pool);
}

void loom_runtime_memory_pool_trim(loom_runtime_memory_pool_t* pool,
                                   uint64_t target_bytes) {
  pool->trim.target_bytes = target_bytes;
  pool->trim.pending = true;
  loom_runtime_memory_pool_collect(pool);
}

uint64_t loom_runtime_memory_pool_limit(
    const loom_runtime_memory_pool_t* pool) {
  return pool->limit_bytes;
}

uint64_t loom_runtime_memory_pool_live_bytes(
    const loom_runtime_memory_pool_t* pool) {
  return loom_runtime_memory_demand_total(pool->demand);
}

iree_status_t loom_runtime_memory_pool_query_status(
    loom_runtime_memory_pool_t* pool) {
  loom_runtime_memory_pool_collect(pool);
  return iree_status_clone(pool->failure);
}

loom_runtime_wake_callback_t loom_runtime_memory_pool_set_observer(
    loom_runtime_memory_pool_t* pool, void (*wake)(void* user_data),
    void* user_data) {
  iree_slim_mutex_lock(&pool->capacity_mutex);
  const loom_runtime_wake_callback_t previous = {pool->observer.wake,
                                                 pool->observer.user_data};
  pool->observer.wake = wake;
  pool->observer.user_data = user_data;
  iree_slim_mutex_unlock(&pool->capacity_mutex);
  for (loom_runtime_memory_operation_t* operation = pool->pending_operations;
       operation; operation = operation->pending_next) {
    iree_slim_mutex_lock(&operation->mutex);
    operation->observer.wake = wake;
    operation->observer.user_data = user_data;
    iree_slim_mutex_unlock(&operation->mutex);
  }
  return previous;
}

bool loom_runtime_memory_pool_is_pending(loom_runtime_memory_pool_t* pool) {
  loom_runtime_memory_pool_collect(pool);
  if (pool->pending_operations ||
      loom_runtime_backing_pages_is_pending(pool->pages)) {
    return true;
  }
  return loom_runtime_memory_pool_observe_capacity(pool);
}

iree_status_t loom_runtime_memory_pool_await(loom_runtime_memory_pool_t* pool) {
  while (loom_runtime_memory_pool_is_pending(pool)) {
    if (pool->pending_operations) {
      loom_runtime_memory_operation_await(pool->pending_operations);
    } else if (loom_runtime_backing_pages_is_pending(pool->pages)) {
      // An accepted mapping owns its acquisition failure. This outer join
      // only retires remaining parent callbacks after the mapping publishes.
      iree_status_ignore(loom_runtime_backing_pages_await(pool->pages));
    } else {
      iree_notification_await(&pool->capacity_notification,
                              loom_runtime_memory_capacity_is_idle, pool,
                              iree_infinite_timeout());
    }
  }
  // A callback can finish after the last collection but before observation
  // finds no remaining retirement. Join its published status as well.
  loom_runtime_memory_pool_collect(pool);
  return iree_status_clone(pool->failure);
}

void loom_runtime_memory_pool_set_reclaimer(
    loom_runtime_memory_pool_t* pool,
    loom_runtime_memory_reclaimer_t reclaimer) {
  pool->reclaimer = reclaimer;
}

iree_status_t loom_runtime_memory_pool_prepare(
    loom_runtime_memory_pool_t* pool, loom_runtime_memory_demand_t additional,
    loom_runtime_memory_admission_t* out_admission) {
  return loom_runtime_memory_pool_prepare_working_set(
      pool, additional, (loom_runtime_memory_headroom_t){0}, out_admission);
}

static loom_runtime_memory_demand_t loom_runtime_memory_working_demand(
    const loom_runtime_memory_pool_t* pool, loom_runtime_memory_demand_t demand,
    loom_runtime_memory_headroom_t headroom) {
  if (headroom.source) {
    const uint64_t backed = headroom.source->committed_bytes +
                            headroom.source->pending_bytes -
                            headroom.source->releasing_bytes;
    if (backed < headroom.minimum_bytes) {
      const uint64_t missing = headroom.minimum_bytes - backed;
      demand.packed_bytes += missing;
      demand.packed_count +=
          1 + (missing - 1) / pool->packed_request.allocation_size;
    }
  }
  return demand;
}

bool loom_runtime_memory_pool_has_headroom(
    const loom_runtime_memory_pool_t* pool,
    loom_runtime_memory_headroom_t headroom) {
  const loom_runtime_memory_demand_t demand =
      loom_runtime_memory_working_demand(
          pool, (loom_runtime_memory_demand_t){0}, headroom);
  return !demand.packed_count || loom_runtime_memory_pool_projected_bytes(
                                     pool, demand) <= pool->limit_bytes;
}

bool loom_runtime_memory_pool_can_grow(
    const loom_runtime_memory_pool_t* pool,
    loom_runtime_memory_demand_t additional,
    loom_runtime_memory_headroom_t headroom) {
  const loom_runtime_memory_demand_t demand =
      loom_runtime_memory_working_demand(pool, additional, headroom);
  return loom_runtime_memory_pool_projected_bytes(pool, demand) <=
         pool->limit_bytes;
}

iree_status_t loom_runtime_memory_pool_prepare_working_set(
    loom_runtime_memory_pool_t* pool, loom_runtime_memory_demand_t immediate,
    loom_runtime_memory_headroom_t headroom,
    loom_runtime_memory_admission_t* out_admission) {
  *out_admission = LOOM_RUNTIME_MEMORY_ADMISSION_CAPACITY;
  loom_runtime_memory_pool_collect(pool);
  IREE_RETURN_IF_ERROR(iree_status_clone(pool->failure));
  loom_runtime_memory_demand_t additional =
      loom_runtime_memory_working_demand(pool, immediate, headroom);
  const uint64_t additional_bytes =
      loom_runtime_memory_demand_total(additional);
  if (!additional_bytes) {
    *out_admission = LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE;
    return iree_ok_status();
  }
  if (additional_bytes > pool->limit_bytes) {
    return iree_ok_status();
  }
  // Explicit trim can change class ceilings. Resolve it before promising
  // a complete no-yield cohort; collection midway through its streamed commits
  // must not destroy the capacity on which that promise depends.
  if (pool->trim.pending) {
    *out_admission = LOOM_RUNTIME_MEMORY_ADMISSION_DEFERRED;
    return iree_ok_status();
  }
  if (loom_runtime_memory_pool_projected_bytes(pool, additional) >
          pool->limit_bytes &&
      pool->reclaimer.fn) {
    const uint64_t target = pool->limit_bytes - additional_bytes;
    IREE_TRACE_ZONE_BEGIN_NAMED(z_reclaim, "loom_serve_memory_reclaim");
    IREE_TRACE_ZONE_APPEND_VALUE_I64(z_reclaim, additional_bytes);
    iree_status_t status =
        pool->reclaimer.fn(pool->reclaimer.user_data, target);
    IREE_TRACE_ZONE_END(z_reclaim);
    if (!iree_status_is_ok(status)) {
      if (iree_status_is_ok(pool->failure)) {
        pool->failure = iree_status_clone(status);
      }
      return status;
    }
    loom_runtime_memory_pool_collect(pool);
    IREE_RETURN_IF_ERROR(iree_status_clone(pool->failure));
    // Returned workspace pages can serve the immediate cohort or its later
    // workspace, once. Reprice both against the same post-reclaim inventory.
    additional = loom_runtime_memory_working_demand(pool, immediate, headroom);
  }
  // Another class's idle bytes cannot satisfy this demand. Return them without
  // joining unrelated acquisitions; their native disposal must finish before
  // those bytes become available for a different physical extent.
  if (loom_runtime_memory_pool_projected_bytes(pool, additional) >
      pool->limit_bytes) {
    loom_runtime_memory_pool_trim_cache(pool, pool->limit_bytes, additional);
  }
  // Reclamation can schedule a physical trim. Resolve that boundary before
  // returning the same no-yield promise as an immediately available cohort.
  bool deferred = pool->trim.pending;
  if (loom_runtime_memory_pool_projected_bytes(pool, additional) >
      pool->limit_bytes) {
    deferred |= loom_runtime_memory_pool_observe_capacity(pool) ||
                pool->pending_operations != NULL;
  }
  if (!pool->trim.pending && loom_runtime_memory_pool_projected_bytes(
                                 pool, additional) <= pool->limit_bytes) {
    *out_admission = LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE;
  } else if (deferred) {
    *out_admission = LOOM_RUNTIME_MEMORY_ADMISSION_DEFERRED;
  } else if (pool->statistics.abandoned_bytes &&
             loom_runtime_memory_pool_projected_bytes(pool, additional) -
                     pool->statistics.abandoned_bytes <=
                 pool->limit_bytes) {
    // No native return can satisfy this attempt. Report loss only when this
    // demand would otherwise fit; surviving capacity remains usable.
    return iree_status_annotate_f(
        iree_hal_memory_budget_query_loss(pool->source.budget),
        "physical admission is blocked by %" PRIu64
        " bytes of abandoned backing within a %" PRIu64 " byte limit",
        pool->statistics.abandoned_bytes, pool->limit_bytes);
  }
  return iree_ok_status();
}

// Physical matching is independent of the reservation's role. In particular,
// a bulk root's short tail can share sparse state backing.
static loom_runtime_backing_kind_t loom_runtime_memory_pool_kind(
    const loom_runtime_memory_pool_t* pool, iree_device_size_t size,
    iree_device_size_t alignment) {
  if (size <= pool->packed_request.allocation_size &&
      alignment <= pool->packed_request.min_alignment) {
    return LOOM_RUNTIME_BACKING_PACKED;
  }
  if (size == pool->weight_request.allocation_size &&
      alignment <= pool->weight_request.min_alignment) {
    return LOOM_RUNTIME_BACKING_WEIGHT;
  }
  return LOOM_RUNTIME_BACKING_DEDICATED;
}

static iree_status_t loom_runtime_virtual_buffer_allocate_metadata(
    loom_runtime_memory_pool_t* pool, loom_runtime_memory_geometry_t geometry,
    iree_device_size_t length, iree_device_size_t alignment,
    loom_runtime_storage_statistics_t* statistics,
    loom_runtime_memory_arena_t* arena,
    loom_runtime_virtual_buffer_t** out_buffer) {
  *out_buffer = NULL;
  if (!length || length > INT64_MAX - geometry.mapping_size) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "invalid virtual buffer extent");
  }
  if (!alignment || geometry.granularity % alignment) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "virtual reservation cannot guarantee alignment %" PRIdsz, alignment);
  }
  const uint64_t count =
      (length + geometry.mapping_size - 1) / geometry.mapping_size;
  const iree_device_size_t tail = length % geometry.mapping_size;
  const iree_device_size_t byte_length =
      length - tail +
      (tail ? iree_device_align(iree_max(tail, geometry.minimum_size),
                                geometry.granularity)
            : 0);
  if (byte_length > geometry.maximum_reservation_size) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "virtual reservation %" PRIdsz
                            " exceeds geometry maximum %" PRIdsz,
                            byte_length, geometry.maximum_reservation_size);
  }
  const iree_host_size_t base_size =
      sizeof(loom_runtime_virtual_buffer_t) +
      (arena ? 0 : sizeof(loom_runtime_memory_target_t));
  if (count > IREE_HOST_SIZE_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "virtual buffer has too many physical slots");
  }
  loom_runtime_virtual_buffer_t* buffer = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(pool->host_allocator, base_size, (void**)&buffer));
  buffer->pool = pool;
  loom_runtime_backing_directory_initialize(pool->host_allocator,
                                            &buffer->backing);
  buffer->statistics = statistics;
  buffer->arena = arena;
  buffer->target =
      arena ? &arena->target : (loom_runtime_memory_target_t*)(buffer + 1);
  buffer->geometry = geometry;
  buffer->alignment = alignment;
  buffer->byte_length = byte_length;
  buffer->slab_count = (iree_host_size_t)count;
  buffer->regular_kind = loom_runtime_memory_pool_kind(
      pool, geometry.mapping_size, geometry.granularity);
  buffer->tail_kind = loom_runtime_memory_pool_kind(
      pool, loom_runtime_memory_slab_length(buffer, count - 1),
      geometry.granularity);
  iree_status_t status = iree_ok_status();
  if (buffer->regular_kind == LOOM_RUNTIME_BACKING_DEDICATED) {
    const iree_hal_pool_reservation_request_t request =
        iree_hal_make_pool_reservation_request(geometry.mapping_size,
                                               geometry.granularity);
    status = iree_hal_slab_pool_query_allocation_cost(
        pool->source.pool, 1, &request, &buffer->regular_cost);
  }
  if (iree_status_is_ok(status) &&
      buffer->tail_kind == LOOM_RUNTIME_BACKING_DEDICATED) {
    const iree_hal_pool_reservation_request_t request =
        iree_hal_make_pool_reservation_request(
            loom_runtime_memory_slab_length(buffer, count - 1),
            geometry.granularity);
    status = iree_hal_slab_pool_query_allocation_cost(
        pool->source.pool, 1, &request, &buffer->tail_cost);
  }
  if (iree_status_is_ok(status)) {
    *out_buffer = buffer;
  } else {
    iree_allocator_free(pool->host_allocator, buffer);
  }
  return status;
}

iree_status_t loom_runtime_virtual_buffer_allocate(
    loom_runtime_memory_pool_t* pool, loom_runtime_memory_geometry_t geometry,
    iree_device_size_t length, iree_device_size_t alignment,
    loom_runtime_storage_statistics_t* statistics,
    loom_runtime_virtual_buffer_t** out_buffer) {
  *out_buffer = NULL;
  loom_runtime_virtual_buffer_t* buffer = NULL;
  IREE_RETURN_IF_ERROR(loom_runtime_virtual_buffer_allocate_metadata(
      pool, geometry, length, alignment, statistics, NULL, &buffer));
  // Loom replaces regular slots in mapping_size units, but packed tails may
  // source any native-granularity slice from a shared physical parent.
  const iree_hal_virtual_buffer_options_t options = {
      .byte_length = buffer->byte_length,
      .min_alignment = alignment,
      .mapping_granularity = geometry.granularity,
  };
  iree_status_t status = iree_hal_virtual_buffer_create(
      pool->group, pool->scope,
      (iree_hal_virtual_buffer_sources_t){1, &pool->source.pool}, &options,
      pool->host_allocator, &buffer->handle);
  if (iree_status_is_ok(status)) {
    pool->statistics.reserved_bytes += buffer->byte_length;
    statistics->reserved_bytes += buffer->byte_length;
    *out_buffer = buffer;
  } else {
    loom_runtime_backing_directory_deinitialize(&buffer->backing);
    iree_allocator_free(pool->host_allocator, buffer);
  }
  return status;
}

iree_status_t loom_runtime_memory_arena_allocate(
    loom_runtime_memory_pool_t* pool, loom_runtime_memory_geometry_t geometry,
    iree_device_size_t length, loom_runtime_memory_arena_t** out_arena) {
  *out_arena = NULL;
  if (!length || length > INT64_MAX - geometry.granularity) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "invalid virtual arena extent");
  }
  length = iree_device_align(length, geometry.granularity);
  if (length > geometry.maximum_reservation_size) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "virtual arena %" PRIdsz
                            " exceeds geometry maximum %" PRIdsz,
                            length, geometry.maximum_reservation_size);
  }
  loom_runtime_memory_arena_t* arena = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(pool->host_allocator,
                                             sizeof(*arena), (void**)&arena));
  arena->pool = pool;
  arena->geometry = geometry;
  const iree_hal_memory_tlsf_options_t range_options = {
      .range_length = length,
      .alignment = geometry.granularity,
      // Range allocation is registration work; metadata grows with live banks.
      .initial_block_capacity = 8,
      // Ranges are returned only after their complete consumer lease retires.
      .frontier_capacity = 1,
  };
  iree_status_t status = iree_hal_memory_tlsf_initialize(
      range_options, pool->host_allocator, &arena->ranges);
  if (iree_status_is_ok(status)) {
    const iree_hal_virtual_buffer_options_t options = {
        .byte_length = length,
        .min_alignment = geometry.granularity,
        .mapping_granularity = geometry.granularity,
    };
    status = iree_hal_virtual_buffer_create(
        pool->group, pool->scope,
        (iree_hal_virtual_buffer_sources_t){1, &pool->source.pool}, &options,
        pool->host_allocator, &arena->handle);
    if (!iree_status_is_ok(status)) {
      iree_hal_memory_tlsf_deinitialize(&arena->ranges);
    }
  }
  if (iree_status_is_ok(status)) {
    pool->statistics.reserved_bytes += length;
    *out_arena = arena;
  } else {
    iree_allocator_free(pool->host_allocator, arena);
  }
  return status;
}

iree_hal_buffer_t* loom_runtime_memory_arena_handle(
    const loom_runtime_memory_arena_t* arena) {
  return arena->handle;
}

iree_status_t loom_runtime_virtual_buffer_allocate_in_arena(
    loom_runtime_memory_arena_t* arena, iree_device_size_t length,
    iree_device_size_t alignment, loom_runtime_storage_statistics_t* statistics,
    loom_runtime_virtual_buffer_t** out_buffer) {
  *out_buffer = NULL;
  IREE_RETURN_IF_ERROR(iree_status_clone(arena->target.failure));
  IREE_ASSERT(!arena->target.detached);
  loom_runtime_virtual_buffer_t* buffer = NULL;
  IREE_RETURN_IF_ERROR(loom_runtime_virtual_buffer_allocate_metadata(
      arena->pool, arena->geometry, length, alignment, statistics, arena,
      &buffer));
  iree_hal_memory_tlsf_allocation_t allocation;
  iree_status_t status = iree_hal_memory_tlsf_allocate(
      &arena->ranges, buffer->byte_length, &allocation);
  if (iree_status_is_ok(status)) {
    buffer->block_index = allocation.block_index;
    status = iree_hal_buffer_subspan(
        arena->handle, allocation.offset, buffer->byte_length,
        arena->pool->host_allocator, &buffer->handle);
    if (!iree_status_is_ok(status)) {
      iree_hal_memory_tlsf_free(&arena->ranges, allocation.block_index, NULL);
    }
  }
  if (iree_status_is_ok(status)) {
    statistics->reserved_bytes += buffer->byte_length;
    *out_buffer = buffer;
  } else {
    loom_runtime_backing_directory_deinitialize(&buffer->backing);
    iree_allocator_free(arena->pool->host_allocator, buffer);
  }
  return status;
}

iree_status_t loom_runtime_memory_arena_detach(
    loom_runtime_memory_arena_t* arena) {
  loom_runtime_memory_pool_collect(arena->pool);
  // Whole-target removal requires retirement of every accepted range edit and
  // every consumer, not just the bank whose edit reported the failure.
  IREE_ASSERT(!arena->target.mapping_completion);
  iree_status_t status =
      iree_hal_virtual_buffer_detach(arena->handle, arena->pool->mapping_scope);
  if (iree_status_is_ok(status)) {
    arena->target.detached = true;
  } else if (iree_status_is_ok(arena->target.failure)) {
    arena->target.failure = iree_status_clone(status);
  }
  return status;
}

void loom_runtime_memory_arena_free(loom_runtime_memory_arena_t* arena) {
  if (!arena) {
    return;
  }
  IREE_ASSERT(!arena->ranges.allocation_count);
  IREE_ASSERT(!arena->target.mapping_completion);
  arena->pool->statistics.reserved_bytes -=
      iree_hal_buffer_byte_length(arena->handle);
  iree_hal_buffer_release(arena->handle);
  iree_status_free(arena->target.failure);
  iree_hal_memory_tlsf_deinitialize(&arena->ranges);
  iree_allocator_free(arena->pool->host_allocator, arena);
}

// The owner charges or retires logical demand once per physical interval.
static void loom_runtime_memory_account_range(
    loom_runtime_virtual_buffer_t* buffer, iree_host_size_t index,
    iree_host_size_t count, bool previously_published, bool retained) {
  loom_runtime_memory_pool_t* pool = buffer->pool;
  const uint64_t length =
      loom_runtime_memory_range_length(buffer, index, count);
  if (!retained) {
    loom_runtime_memory_demand_t retired = {0};
    loom_runtime_memory_range_add_demand(&retired, buffer, index, count);
    pool->demand.packed_count -= retired.packed_count;
    pool->demand.packed_bytes -= retired.packed_bytes;
    pool->demand.weight_bytes -= retired.weight_bytes;
    pool->demand.dedicated_bytes -= retired.dedicated_bytes;
    pool->demand.dedicated_cost -= retired.dedicated_cost;
    buffer->backed_regular_count -= length / buffer->geometry.mapping_size;
  }
  if (previously_published && !retained) {
    pool->statistics.committed_bytes -= length;
    pool->statistics.released_bytes += length;
    buffer->statistics->committed_bytes -= length;
    buffer->statistics->released_bytes += length;
  } else if (!previously_published && retained) {
    pool->statistics.committed_bytes += length;
    pool->statistics.peak_bytes =
        iree_max(pool->statistics.peak_bytes, pool->statistics.committed_bytes);
    buffer->statistics->committed_bytes += length;
    buffer->statistics->peak_bytes = iree_max(
        buffer->statistics->peak_bytes, buffer->statistics->committed_bytes);
  }
}

// The whole run shares one native result. Pages remain independently usable
// and releasable after the serialized owner publishes it.
static void loom_runtime_memory_operation_publish_range(
    loom_runtime_memory_operation_t* operation,
    loom_runtime_virtual_buffer_t* buffer, iree_host_size_t index,
    iree_host_size_t count, loom_runtime_backing_slot_t slot) {
  const iree_host_size_t end = index + count;
  for (iree_host_size_t i = index; i < end;) {
    loom_runtime_backing_group_t* group = loom_runtime_backing_directory_find(
        &buffer->backing, i / LOOM_RUNTIME_BACKING_GROUP_SIZE);
    const uint64_t mask = loom_runtime_backing_group_mask(i, end);
    group->in_flight &= ~mask;
    if (!operation->relocation) {
      if (operation->keep_backing) {
        group->published |= mask;
      } else {
        group->published &= ~mask;
        loom_runtime_backing_group_clear(group, buffer->pool->host_allocator,
                                         mask, buffer->geometry.mapping_size);
        loom_runtime_backing_directory_prune(&buffer->backing, group);
      }
    }
    i += iree_math_count_ones_u64(mask);
  }
  if (operation->relocation) {
    return;
  }
  iree_hal_semaphore_t* completion = operation->mapping.semaphore;
  if (buffer->target->mapping_completion == completion) {
    iree_hal_semaphore_release(completion);
    buffer->target->mapping_completion = NULL;
  }
  if (operation->invalidates_backing &&
      iree_status_is_ok(buffer->target->failure)) {
    buffer->target->failure = iree_status_clone(operation->status);
  }
  if (!operation->keep_backing && slot.parent) {
    loom_runtime_backing_pages_return(slot, count);
  }
  loom_runtime_memory_account_range(buffer, index, count, operation->releasing,
                                    operation->keep_backing);
  const uint64_t length =
      loom_runtime_memory_range_length(buffer, index, count);
  if (operation->releasing) {
    buffer->statistics->releasing_bytes -= length;
    buffer->pool->statistics.releasing_bytes -= length;
  } else {
    buffer->statistics->pending_bytes -= length;
    buffer->pool->statistics.pending_bytes -= length;
  }
}

static void loom_runtime_memory_pool_collect(loom_runtime_memory_pool_t* pool) {
  loom_runtime_backing_pages_collect(pool->pages);
  iree_slim_mutex_lock(&pool->capacity_mutex);
  iree_status_t capacity_status = pool->capacity_status;
  pool->capacity_status = iree_ok_status();
  iree_slim_mutex_unlock(&pool->capacity_mutex);
  pool->capacity_failed |= !iree_status_is_ok(capacity_status);
  pool->failure = iree_status_join(pool->failure, capacity_status);
  iree_atomic_slist_entry_t* completed = NULL;
  iree_atomic_slist_flush(&pool->completed_operations,
                          IREE_ATOMIC_SLIST_FLUSH_ORDER_APPROXIMATE_LIFO,
                          &completed, NULL);
  while (completed) {
    iree_atomic_slist_entry_t* next = completed->next;
    loom_runtime_memory_operation_t* operation = iree_containerof(
        completed, loom_runtime_memory_operation_t, completed_entry);
    // The completion link is visible before readiness and wake callbacks run.
    // Join the operation mutex once so publication owns the completed result
    // and no callback retains access after the caller observes |published|.
    iree_slim_mutex_lock(&operation->mutex);
    iree_slim_mutex_unlock(&operation->mutex);
    if (operation->relocation) {
      loom_runtime_virtual_buffer_t* buffer = operation->relocation->buffer;
      iree_hal_semaphore_release(buffer->target->mapping_completion);
      buffer->target->mapping_completion = NULL;
      if (iree_status_is_ok(operation->status)) {
        const uint64_t previous_length =
            iree_hal_buffer_byte_length(buffer->previous_handle);
        pool->statistics.reserved_bytes -= previous_length;
        buffer->statistics->reserved_bytes -= previous_length;
        iree_hal_buffer_release(buffer->previous_handle);
        buffer->previous_handle = NULL;
      } else {
        buffer->target->failure = iree_status_clone(operation->status);
      }
    }
    for (iree_host_size_t i = 0; i < operation->plan.count; ++i) {
      const loom_runtime_backing_run_t* run = &operation->plan.runs[i];
      loom_runtime_memory_operation_publish_range(
          operation, run->buffer, run->index, run->count, run->slot);
    }
    if (!operation->plan.count) {
      // Host preparation failed before any physical lease could be submitted.
      for (iree_host_size_t i = 0; i < operation->selection_count; ++i) {
        const loom_runtime_memory_selection_t* selection =
            &operation->selections[i];
        loom_runtime_memory_operation_publish_range(
            operation, selection->buffer, selection->begin,
            selection->end - selection->begin,
            (loom_runtime_backing_slot_t){0});
      }
    }
    *operation->pending_previous_link = operation->pending_next;
    if (operation->pending_next) {
      operation->pending_next->pending_previous_link =
          operation->pending_previous_link;
    }
    operation->pending_next = NULL;
    operation->pending_previous_link = NULL;
    // Another thread may have flushed this operation and still be publishing
    // while its caller waits. Publish the terminal state under the operation
    // join and wake that caller only after the collector's final access.
    iree_slim_mutex_lock(&operation->mutex);
    operation->published = true;
    iree_notification_post(&operation->notification, IREE_ALL_WAITERS);
    iree_slim_mutex_unlock(&operation->mutex);
    completed = next;
  }
  loom_runtime_memory_pool_observe_retirement(pool);
  if (pool->trim.pending) {
    loom_runtime_memory_pool_trim_cache(pool, pool->trim.target_bytes,
                                        (loom_runtime_memory_demand_t){0});
    pool->trim.pending = pool->statistics.releasing_bytes != 0;
  }
}

static void loom_runtime_memory_operation_complete(
    loom_runtime_memory_operation_t* operation) {
  if (iree_atomic_fetch_sub(&operation->pending, 1,
                            iree_memory_order_acq_rel) != 1) {
    return;
  }
  const bool first_ok = iree_status_is_ok(operation->source_status);
  // A failed unbind keeps its sources for checked detach. A failed source
  // acquisition never reaches the native bind.
  operation->keep_backing = operation->releasing
                                ? !iree_status_is_ok(operation->mapping_status)
                                : first_ok;
  iree_status_t status = operation->source_status;
  if (!first_ok && !operation->relocation) {
    // No bind was submitted. Its semaphore forwarded the acquisition failure
    // to dependent mappings, so its result only repeats the source status.
    iree_status_free(operation->mapping_status);
  } else {
    status = iree_status_join(status, operation->mapping_status);
  }
  operation->source_status = operation->mapping_status = iree_ok_status();
  operation->invalidates_backing =
      !iree_status_is_ok(status) && (operation->releasing || first_ok);
  // Readiness can wake the owner on another thread. Its completion query must
  // join publication and our last callback access before it can free us.
  iree_slim_mutex_lock(&operation->mutex);
  iree_atomic_slist_push(&operation->pool->completed_operations,
                         &operation->completed_entry);
  if (operation->readiness && iree_status_is_ok(status)) {
    status =
        iree_hal_semaphore_signal(operation->readiness, operation->value, NULL);
  }
  if (operation->readiness && !iree_status_is_ok(status)) {
    iree_hal_semaphore_fail(operation->readiness, iree_status_clone(status));
  }
  operation->status = status;
  operation->complete = true;
  iree_notification_post(&operation->notification, IREE_ALL_WAITERS);
  if (operation->wake) {
    operation->wake(operation->user_data);
  }
  if (operation->observer.wake) {
    operation->observer.wake(operation->observer.user_data);
  }
  iree_slim_mutex_unlock(&operation->mutex);
}

// Native sources become usable at readiness. The owner has already determined
// the logical and physical boundaries for each mapping.
static iree_host_size_t loom_runtime_memory_operation_build_mappings(
    loom_runtime_memory_operation_t* operation) {
  for (iree_host_size_t i = 0; i < operation->plan.count; ++i) {
    const loom_runtime_backing_run_t* run = &operation->plan.runs[i];
    iree_hal_buffer_t* source = loom_runtime_backing_pages_buffer(run->slot);
    operation->mappings[i] = (iree_hal_memory_mapping_t){
        .target = run->buffer->handle,
        .scope = operation->pool->mapping_scope,
        .target_range = {run->index * run->buffer->geometry.mapping_size,
                         loom_runtime_memory_range_length(
                             run->buffer, run->index, run->count)},
        .source = operation->releasing ? NULL : source,
        .source_offset = operation->releasing ? 0 : run->slot.offset,
        .access = operation->releasing ? IREE_HAL_MEMORY_ACCESS_NONE
                                       : IREE_HAL_MEMORY_ACCESS_ALL,
        .operation = operation->releasing
                         ? IREE_HAL_MEMORY_MAPPING_OPERATION_UNBIND
                         : IREE_HAL_MEMORY_MAPPING_OPERATION_BIND,
        .previous_source = operation->releasing ? source : NULL,
        .previous_source_offset = operation->releasing ? run->slot.offset : 0,
    };
  }
  operation->mapping_count = operation->plan.count;
  return operation->mapping_count;
}

static void loom_runtime_memory_stage_completed(
    void* user_data, iree_async_semaphore_timepoint_t* timepoint,
    iree_status_t status) {
  loom_runtime_memory_operation_t* operation = user_data;
  if (timepoint == &operation->mapping.timepoint) {
    operation->mapping_status = status;
  } else {
    operation->source_status = status;
  }
  loom_runtime_memory_operation_complete(operation);
}

static iree_status_t loom_runtime_memory_observe_mapping(
    loom_runtime_memory_operation_t* operation,
    loom_runtime_memory_stage_t* stage) {
  stage->timepoint.callback = loom_runtime_memory_stage_completed;
  stage->timepoint.user_data = operation;
  iree_status_t status = iree_async_semaphore_acquire_timepoint(
      (iree_async_semaphore_t*)stage->semaphore, 1, &stage->timepoint);
  if (!iree_status_is_ok(status)) {
    loom_runtime_memory_stage_completed(operation, &stage->timepoint,
                                        iree_status_clone(status));
  }
  return status;
}

// Native submission captures the predecessors. Preparation failure retires the
// same references without exposing a partially prepared batch to the queue.
static iree_status_t loom_runtime_memory_submit_mapping(
    loom_runtime_memory_operation_t* operation,
    loom_runtime_memory_stage_t* stage, iree_status_t status) {
  if (iree_status_is_ok(status)) {
    uint64_t value = 1;
    const iree_hal_semaphore_list_t signal = {1, &stage->semaphore, &value};
    const iree_host_size_t count =
        loom_runtime_memory_operation_build_mappings(operation);
    status =
        iree_hal_queue_map(operation->pool->queue, operation->mapping_waits,
                           signal, count, operation->mappings, 0);
  }
  for (iree_host_size_t i = 0; i < operation->mapping_waits.count; ++i) {
    iree_hal_semaphore_release(operation->mapping_waits.semaphores[i]);
  }
  operation->mapping_waits.count = 0;
  return status;
}

// The source join owns the operation until the native bind has captured its
// predecessors. A warm claim enters here immediately with the same ownership.
static void loom_runtime_memory_sources_ready(void* user_data,
                                              iree_status_t status) {
  loom_runtime_memory_operation_t* operation = user_data;
  operation->source_status = status;
  iree_status_t map_status = loom_runtime_memory_submit_mapping(
      operation, &operation->mapping, iree_status_clone(status));
  if (!iree_status_is_ok(map_status)) {
    iree_hal_semaphore_fail(operation->mapping.semaphore, map_status);
  }
  loom_runtime_memory_operation_complete(operation);
}

static iree_status_t loom_runtime_memory_operation_allocate(
    loom_runtime_memory_pool_t* pool, loom_runtime_virtual_buffer_t* growing,
    iree_host_size_t count, loom_runtime_memory_operation_t** out_operation) {
  *out_operation = NULL;
  loom_runtime_memory_operation_t* operation = NULL;
  const iree_host_size_t run_capacity = iree_max(count, (iree_host_size_t)1);
  const iree_host_size_t base =
      sizeof(*operation) + (count ? 0 : sizeof(operation->initial_runs[0])) +
      (growing ? sizeof(*operation->relocation) : 0);
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_struct_array(
      pool->host_allocator, base, count,
      sizeof(operation->selections[0]) + sizeof(operation->initial_runs[0]),
      (void**)&operation));
  operation->pool = pool;
  operation->selections =
      (loom_runtime_memory_selection_t*)(operation->initial_runs +
                                         run_capacity);
  if (growing) {
    operation->relocation =
        (loom_runtime_memory_relocation_t*)(operation->selections + count);
    operation->relocation->buffer = growing;
  }
  loom_runtime_backing_plan_initialize(&operation->plan, run_capacity,
                                       operation->initial_runs);
  iree_slim_mutex_initialize(&operation->mutex);
  iree_notification_initialize(&operation->notification);
  iree_hal_device_t* device =
      iree_hal_queue_family_device(iree_hal_queue_family(pool->queue));
  iree_status_t status = iree_hal_semaphore_create(
      device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &operation->mapping.semaphore);
  if (iree_status_is_ok(status) && operation->relocation) {
    status =
        iree_hal_semaphore_create(device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
                                  IREE_HAL_SEMAPHORE_FLAG_DEFAULT,
                                  &operation->relocation->bind.semaphore);
  }
  if (iree_status_is_ok(status)) {
    *out_operation = operation;
  } else {
    operation->published = true;
    loom_runtime_memory_operation_free(operation);
  }
  return status;
}

// Runs sharing a pending physical parent need one timepoint. Its storage is
// part of the mapping batch and ready inventory needs none. Payload 1 denotes
// native retirement on every private timeline.
static iree_status_t loom_runtime_memory_operation_allocate_mappings(
    loom_runtime_memory_operation_t* operation) {
  const iree_host_size_t count = operation->plan.count;
  if (!count) {
    return iree_ok_status();
  }
  iree_host_size_t sources = 0, targets = 0;
  const uint64_t observation =
      loom_runtime_backing_pages_begin_observation(operation->pool->pages);
  loom_runtime_memory_target_t* previous_target = NULL;
  for (iree_host_size_t i = 0; i < count; ++i) {
    const loom_runtime_backing_run_t* run = &operation->plan.runs[i];
    loom_runtime_memory_target_t* target = run->buffer->target;
    sources += !operation->relocation && !operation->releasing &&
               loom_runtime_backing_pages_observe(run->slot, observation);
    targets += !operation->relocation && target->mapping_completion &&
               target != previous_target;
    previous_target = target;
  }
  iree_host_size_t tracker_size = 0;
  if (sources) {
    IREE_RETURN_IF_ERROR(
        iree_async_semaphore_wait_tracker_storage_size(sources, &tracker_size));
  }
  iree_host_size_t size = 0, mappings_offset = 0, values_offset = 0,
                   sources_offset = 0, targets_offset = 0, wait_offset = 0,
                   tracker_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      0, &size,
      IREE_STRUCT_FIELD(count, iree_hal_memory_mapping_t, &mappings_offset),
      IREE_STRUCT_FIELD(iree_max(sources, targets), uint64_t, &values_offset),
      IREE_STRUCT_FIELD(sources, iree_hal_semaphore_t*, &sources_offset),
      IREE_STRUCT_FIELD(targets, iree_hal_semaphore_t*, &targets_offset),
      IREE_STRUCT_FIELD(sources != 0, loom_runtime_memory_sources_t,
                        &wait_offset),
      IREE_STRUCT_FIELD_ALIGNED(tracker_size, uint8_t, iree_max_align_t,
                                &tracker_offset)));
  uint8_t* storage = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
      operation->pool->host_allocator, size, (void**)&storage));
  operation->mappings = (iree_hal_memory_mapping_t*)(storage + mappings_offset);
  operation->mapping_waits.payload_values =
      (uint64_t*)(storage + values_offset);
  if (sources) {
    operation->sources =
        (loom_runtime_memory_sources_t*)(storage + wait_offset);
    operation->sources->dependencies = (iree_hal_semaphore_list_t){
        0, (iree_hal_semaphore_t**)(storage + sources_offset),
        operation->mapping_waits.payload_values};
    operation->sources->tracker = (iree_allocator_inline_storage_t){
        .capacity = tracker_size, .buffer = storage + tracker_offset};
  }
  operation->mapping_waits.semaphores =
      (iree_hal_semaphore_t**)(storage + targets_offset);
  return iree_ok_status();
}

static iree_status_t loom_runtime_memory_operation_prepare_backing(
    loom_runtime_memory_operation_t* operation,
    loom_runtime_memory_demand_t additional,
    const loom_runtime_memory_registration_t* registration) {
  loom_runtime_memory_pool_t* pool = operation->pool;
  const uint64_t cost = loom_runtime_memory_growth_cost(pool, additional);
  // The serialized owner admitted this complete cohort before capture. Native
  // callbacks can only return capacity while it prepares the accepted work.
  const bool admitted = iree_hal_memory_budget_try_reserve(
      pool->source.budget, cost, &operation->growth.credit);
  IREE_ASSERT(admitted);
  iree_status_t status = iree_ok_status();
  // Whole-parent reuse is assigned first, matching complete-cohort admission.
  // Packed mappings then use the remaining slots; dedicated extents cannot
  // consume reusable capacity from either class.
  for (int pass = 0; pass < 2 && iree_status_is_ok(status); ++pass) {
    if (pass == 1) {
      status = loom_runtime_backing_pages_prepare_packed(
          pool->pages, additional.packed_count, &operation->growth);
    }
    if (!(pass == 0 ? additional.weight_bytes
                    : additional.packed_count || additional.dedicated_bytes)) {
      continue;
    }
    iree_host_size_t ordinal = 0;
    for (iree_host_size_t i = 0;
         i < operation->selection_count && iree_status_is_ok(status); ++i) {
      const loom_runtime_memory_selection_t* selection =
          &operation->selections[i];
      loom_runtime_virtual_buffer_t* buffer = selection->buffer;
      for (iree_host_size_t index = selection->begin;
           index < selection->end && iree_status_is_ok(status);) {
        const bool tail = index + 1 == buffer->slab_count;
        const loom_runtime_backing_kind_t kind =
            tail ? buffer->tail_kind : buffer->regular_kind;
        const iree_host_size_t end =
            !tail && buffer->regular_kind != buffer->tail_kind
                ? iree_min(selection->end, buffer->slab_count - 1)
                : selection->end;
        if ((kind == LOOM_RUNTIME_BACKING_WEIGHT) != (pass == 0)) {
          index = end;
          continue;
        }
        const iree_hal_pool_reservation_request_t request =
            iree_hal_make_pool_reservation_request(
                loom_runtime_memory_slab_length(buffer, index),
                buffer->geometry.granularity);
        loom_runtime_backing_slot_t slot;
        iree_host_size_t claimed = 0;
        const iree_host_size_t limit =
            buffer->geometry.mapping_size ==
                    pool->packed_request.allocation_size
                ? end - index
                : 1;
        status = loom_runtime_backing_pages_claim(
            pool->pages, kind, request,
            loom_runtime_memory_slab_cost(buffer, index), limit,
            &operation->growth, &slot, &claimed);
        if (iree_status_is_ok(status)) {
          const loom_runtime_backing_run_t run = {
              buffer, index, claimed, ordinal + (index - selection->begin),
              slot};
          status = loom_runtime_backing_plan_append(&operation->plan,
                                                    pool->host_allocator, run);
          if (iree_status_is_ok(status)) {
            status = loom_runtime_memory_assign_backing(buffer, index, claimed,
                                                        slot);
          } else {
            loom_runtime_backing_pages_return(slot, claimed);
          }
        }
        index += claimed;
      }
      ordinal += selection->end - selection->begin;
    }
  }
  if (iree_status_is_ok(status)) {
    if (additional.weight_bytes &&
        (additional.packed_count || additional.dedicated_bytes)) {
      loom_runtime_backing_plan_order_by_ordinal(&operation->plan);
    }
    status = loom_runtime_memory_operation_allocate_mappings(operation);
  }
  if (registration && iree_status_is_ok(status)) {
    status = loom_runtime_memory_admit_registration(pool, cost, registration);
  }
  if (!iree_status_is_ok(status)) {
    for (iree_host_size_t i = 0; i < operation->plan.count; ++i) {
      loom_runtime_backing_run_t* run = &operation->plan.runs[i];
      loom_runtime_memory_clear_backing(run->buffer, run->index, run->count);
      loom_runtime_backing_pages_return(run->slot, run->count);
    }
    operation->plan.count = 0;
    loom_runtime_backing_pages_abort(&operation->growth);
  }
  return status;
}

static void loom_runtime_memory_operation_enqueue(
    loom_runtime_memory_pool_t* pool,
    loom_runtime_memory_operation_t* operation,
    iree_status_t preparation_status) {
  operation->observer.wake = pool->observer.wake;
  operation->observer.user_data = pool->observer.user_data;
  operation->pending_next = pool->pending_operations;
  operation->pending_previous_link = &pool->pending_operations;
  if (operation->pending_next) {
    operation->pending_next->pending_previous_link = &operation->pending_next;
  }
  pool->pending_operations = operation;
  iree_atomic_store(&operation->pending, operation->releasing ? 2 : 3,
                    iree_memory_order_relaxed);
  iree_hal_semaphore_t* mapping_completion = operation->mapping.semaphore;
  const uint64_t observation =
      loom_runtime_backing_pages_begin_observation(pool->pages);
  if (operation->relocation) {
    operation->relocation->buffer->target->mapping_completion =
        mapping_completion;
    iree_hal_semaphore_retain(mapping_completion);
  }
  for (iree_host_size_t i = 0; i < operation->plan.count; ++i) {
    const loom_runtime_backing_run_t* run = &operation->plan.runs[i];
    if (!operation->relocation &&
        run->buffer->target->mapping_completion != mapping_completion) {
      if (run->buffer->target->mapping_completion) {
        const iree_host_size_t index = operation->mapping_waits.count++;
        operation->mapping_waits.semaphores[index] =
            run->buffer->target->mapping_completion;
        operation->mapping_waits.payload_values[index] = 1;
      }
      run->buffer->target->mapping_completion = mapping_completion;
      iree_hal_semaphore_retain(mapping_completion);
    }
    if (operation->sources) {
      iree_hal_semaphore_t* ready =
          loom_runtime_backing_pages_observe(run->slot, observation);
      if (ready) {
        iree_hal_semaphore_list_t* waits = &operation->sources->dependencies;
        const iree_host_size_t index = waits->count++;
        waits->semaphores[index] = ready;
        waits->payload_values[index] = 1;
      }
    }
  }
  iree_status_t status = iree_status_join(
      preparation_status,
      loom_runtime_memory_observe_mapping(operation, &operation->mapping));
  if (operation->relocation) {
    status =
        iree_status_join(status, loom_runtime_memory_observe_mapping(
                                     operation, &operation->relocation->bind));
  }
  if (!operation->releasing && !operation->relocation) {
    if (iree_status_is_ok(status) && operation->sources) {
      loom_runtime_memory_sources_t* sources = operation->sources;
      status = iree_hal_host_wait_begin(
          &pool->source_waits, sources->dependencies,
          loom_runtime_memory_sources_ready, operation,
          iree_allocator_inline_arena(&sources->tracker), &sources->wait);
      if (!iree_status_is_ok(status)) {
        loom_runtime_memory_sources_ready(operation, status);
      }
    } else {
      loom_runtime_memory_sources_ready(operation, status);
    }
    loom_runtime_backing_pages_submit(&operation->growth);
  } else {
    loom_runtime_memory_relocation_t* relocation = operation->relocation;
    status = loom_runtime_memory_submit_mapping(
        operation, relocation ? &relocation->bind : &operation->mapping,
        status);
    if (relocation && !iree_status_is_ok(status)) {
      iree_hal_semaphore_fail(relocation->bind.semaphore,
                              iree_status_clone(status));
    } else if (relocation) {
      uint64_t value = 1;
      const iree_hal_semaphore_list_t bound = {1, &relocation->bind.semaphore,
                                               &value};
      const iree_hal_semaphore_list_t unbound = {
          1, &operation->mapping.semaphore, &value};
      const iree_host_size_t mapping_count = operation->mapping_count;
      for (iree_host_size_t i = 0; i < mapping_count; ++i) {
        operation->mappings[i].target = relocation->buffer->previous_handle;
        operation->mappings[i].previous_source = operation->mappings[i].source;
        operation->mappings[i].previous_source_offset =
            operation->mappings[i].source_offset;
        operation->mappings[i].source = NULL;
        operation->mappings[i].source_offset = 0;
        operation->mappings[i].access = IREE_HAL_MEMORY_ACCESS_NONE;
        operation->mappings[i].operation =
            IREE_HAL_MEMORY_MAPPING_OPERATION_UNBIND;
      }
      status = iree_hal_queue_map(pool->queue, bound, unbound, mapping_count,
                                  operation->mappings, 0);
    }
    if (!iree_status_is_ok(status)) {
      iree_hal_semaphore_fail(operation->mapping.semaphore, status);
    }
  }
  loom_runtime_memory_operation_complete(operation);
}

// Capture selected published leases in group-sized pieces. Adjacent pieces
// share one native mapping even across a logical directory-word boundary.
static iree_status_t loom_runtime_memory_capture_selected(
    loom_runtime_memory_operation_t* operation,
    loom_runtime_virtual_buffer_t* buffer, loom_runtime_backing_group_t* group,
    uint64_t mask) {
  uint64_t selected = group->selected & mask;
  group->selected &= ~mask;
  iree_status_t status = iree_ok_status();
  while (selected && iree_status_is_ok(status)) {
    int position;
    loom_runtime_backing_slot_t slot;
    const iree_host_size_t count = loom_runtime_backing_group_take_lease(
        group, &selected, buffer->geometry.mapping_size, &position, &slot);
    const iree_host_size_t index =
        group->index * LOOM_RUNTIME_BACKING_GROUP_SIZE + position;
    status = loom_runtime_backing_plan_capture(
        &operation->plan, operation->pool->host_allocator,
        (loom_runtime_backing_run_t){buffer, index, count, 0, slot},
        buffer->geometry.mapping_size);
  }
  return status;
}

// Existing leases remain untouched until all fallible capture has succeeded.
static iree_status_t loom_runtime_memory_accept_existing(
    loom_runtime_memory_operation_t* operation) {
  loom_runtime_backing_plan_order_by_target(&operation->plan);
  // Independent input ranges can split adjacent intervals or visit sparse
  // groups in bucket order. Normalize only the captured physical pieces.
  iree_host_size_t count = 0;
  for (iree_host_size_t i = 0; i < operation->plan.count; ++i) {
    const loom_runtime_backing_run_t run = operation->plan.runs[i];
    if (count &&
        loom_runtime_backing_run_extend(&operation->plan.runs[count - 1], &run,
                                        run.buffer->geometry.mapping_size)) {
      continue;
    }
    operation->plan.runs[count++] = run;
  }
  operation->plan.count = count;
  IREE_RETURN_IF_ERROR(
      loom_runtime_memory_operation_allocate_mappings(operation));
  for (iree_host_size_t i = 0; i < count; ++i) {
    const loom_runtime_backing_run_t* run = &operation->plan.runs[i];
    const iree_host_size_t end = run->index + run->count;
    for (iree_host_size_t index = run->index; index < end;) {
      loom_runtime_backing_group_t* group = loom_runtime_backing_directory_find(
          &run->buffer->backing, index / LOOM_RUNTIME_BACKING_GROUP_SIZE);
      const uint64_t mask = loom_runtime_backing_group_mask(index, end);
      group->in_flight |= mask;
      index += iree_math_count_ones_u64(mask);
    }
    if (operation->releasing) {
      const uint64_t length =
          loom_runtime_memory_range_length(run->buffer, run->index, run->count);
      run->buffer->statistics->releasing_bytes += length;
      operation->pool->statistics.releasing_bytes += length;
    }
  }
  return iree_ok_status();
}

iree_status_t loom_runtime_virtual_buffer_grow_async(
    loom_runtime_virtual_buffer_t* buffer, iree_device_size_t length,
    iree_hal_semaphore_t* readiness, uint64_t value,
    loom_runtime_memory_operation_t** out_operation) {
  *out_operation = NULL;
  // Shared-arena ranges have independent consumers; replacing their parent's
  // address interval is not a single-buffer growth operation.
  IREE_ASSERT(!buffer->arena);
  loom_runtime_memory_pool_t* pool = buffer->pool;
  loom_runtime_memory_pool_collect(pool);
  IREE_RETURN_IF_ERROR(iree_status_clone(buffer->target->failure));
  if (length <= buffer->byte_length) {
    return iree_ok_status();
  }
  const iree_device_size_t slab_size = buffer->geometry.mapping_size;
  if (buffer->byte_length % slab_size || length > INT64_MAX - slab_size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "growth requires a whole-slab reservation extent");
  }
  IREE_ASSERT(!buffer->target->mapping_completion && !buffer->previous_handle);
  const iree_device_size_t byte_length = iree_device_align(length, slab_size);
  const uint64_t count = byte_length / slab_size;
  if (count > IREE_HOST_SIZE_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "virtual buffer has too many physical slots");
  }
  // Preserve the native source-slice contract used by the original
  // reservation; mapping_size remains Loom's logical replacement unit.
  const iree_hal_virtual_buffer_options_t options = {
      .byte_length = byte_length,
      .min_alignment = buffer->alignment,
      .mapping_granularity = buffer->geometry.granularity,
  };
  iree_hal_buffer_t* handle = NULL;
  iree_status_t status = iree_hal_virtual_buffer_create(
      pool->group, pool->scope,
      (iree_hal_virtual_buffer_sources_t){1, &pool->source.pool}, &options,
      pool->host_allocator, &handle);
  loom_runtime_memory_operation_t* operation = NULL;
  if (iree_status_is_ok(status)) {
    status =
        loom_runtime_memory_operation_allocate(pool, buffer, 0, &operation);
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_buffer_release(handle);
    return status;
  }
  loom_runtime_backing_cursor_t cursor = loom_runtime_backing_directory_iterate(
      &buffer->backing, 0, buffer->slab_count);
  loom_runtime_backing_group_t* group;
  uint64_t mask;
  while (iree_status_is_ok(status) &&
         (group = loom_runtime_backing_directory_next(&cursor, &mask))) {
    IREE_ASSERT(!group->in_flight);
    group->selected = group->published;
    status =
        loom_runtime_memory_capture_selected(operation, buffer, group, mask);
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_memory_accept_existing(operation);
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_buffer_release(handle);
    operation->published = true;
    loom_runtime_memory_operation_free(operation);
    return status;
  }
  operation->readiness = readiness;
  operation->value = value;
  iree_hal_semaphore_retain(readiness);
  buffer->previous_handle = buffer->handle;
  buffer->handle = handle;
  buffer->slab_count = (iree_host_size_t)count;
  buffer->byte_length = byte_length;
  buffer->tail_kind = buffer->regular_kind;
  buffer->tail_cost = buffer->regular_cost;
  pool->statistics.reserved_bytes += byte_length;
  buffer->statistics->reserved_bytes += byte_length;
  *out_operation = operation;
  loom_runtime_memory_operation_enqueue(pool, operation, iree_ok_status());
  return iree_ok_status();
}

// Consumes selection marks established by preparation. The exact demand and
// missing/ready classification are never re-evaluated during submission.
static iree_status_t loom_runtime_memory_commit_finish(
    loom_runtime_memory_commit_t* commit,
    loom_runtime_memory_operation_t* operation) {
  if (!commit->mapping_count) {
    *commit = (loom_runtime_memory_commit_t){0};
    return iree_ok_status();
  }
  iree_host_size_t edit_index = 0;
  for (iree_host_size_t r = 0; r < commit->range_count; ++r) {
    const loom_runtime_memory_range_t* range = &commit->ranges[r];
    if (!range->length) {
      continue;
    }
    loom_runtime_virtual_buffer_t* buffer = range->buffer;
    const iree_host_size_t end = r + 1 == commit->range_count
                                     ? commit->last_mapping
                                     : loom_runtime_memory_range_end(range);
    loom_runtime_backing_cursor_t cursor =
        loom_runtime_backing_directory_iterate(
            &buffer->backing, range->offset / buffer->geometry.mapping_size,
            end);
    // A successful preparation populated every group in this range, so the
    // cursor walks logical keys in caller order. Cancellation accepts sparse
    // traversal as well.
    loom_runtime_backing_group_t* group;
    uint64_t mask;
    while ((group = loom_runtime_backing_directory_next(&cursor, &mask))) {
      uint64_t selected = group->pending_commit & mask;
      group->pending_commit &= ~selected;
      edit_index += iree_math_count_ones_u64(selected);
      if (!operation) {
        loom_runtime_backing_directory_prune(&buffer->backing, group);
        continue;
      }
      group->in_flight |= selected;
      while (selected) {
        int position;
        const iree_host_size_t count =
            loom_runtime_backing_take_run(&selected, &position);
        const iree_host_size_t i =
            group->index * LOOM_RUNTIME_BACKING_GROUP_SIZE + position;
        loom_runtime_memory_selection_t* previous =
            operation->selection_count
                ? &operation->selections[operation->selection_count - 1]
                : NULL;
        if (previous && previous->buffer == buffer && previous->end == i) {
          previous->end += count;
        } else {
          operation->selections[operation->selection_count++] =
              (loom_runtime_memory_selection_t){buffer, i, i + count};
        }
        const uint64_t length =
            loom_runtime_memory_range_length(buffer, i, count);
        buffer->statistics->pending_bytes += length;
        buffer->backed_regular_count += length / buffer->geometry.mapping_size;
      }
    }
  }
  IREE_ASSERT(edit_index == commit->mapping_count);
  iree_status_t status = iree_ok_status();
  if (!operation) {
    for (iree_host_size_t r = 0;
         r < commit->range_count && iree_status_is_ok(status); ++r) {
      status = loom_runtime_backing_directory_shrink(
          &commit->ranges[r].buffer->backing);
    }
  }
  *commit = (loom_runtime_memory_commit_t){0};
  return status;
}

iree_status_t loom_runtime_memory_pool_prepare_commit(
    loom_runtime_memory_pool_t* pool, iree_host_size_t range_count,
    const loom_runtime_memory_range_t* ranges,
    loom_runtime_memory_admission_t* out_admission,
    loom_runtime_memory_commit_t* out_commit) {
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_admission = LOOM_RUNTIME_MEMORY_ADMISSION_CAPACITY;
  *out_commit = (loom_runtime_memory_commit_t){
      .ranges = ranges,
  };
  loom_runtime_memory_pool_collect(pool);
  loom_runtime_memory_admission_t admission =
      LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t r = 0; r < range_count && iree_status_is_ok(status);
       ++r) {
    IREE_ASSERT(!ranges[r].buffer->target->detached);
    status = iree_status_clone(ranges[r].buffer->target->failure);
  }
  loom_runtime_virtual_buffer_t* previous_buffer = NULL;
  iree_host_size_t previous_end = 0;
  for (iree_host_size_t r = 0;
       r < range_count && iree_status_is_ok(status) &&
       admission == LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE;
       ++r) {
    loom_runtime_virtual_buffer_t* buffer = ranges[r].buffer;
    const iree_host_size_t end = loom_runtime_memory_range_end(&ranges[r]);
    iree_host_size_t last_mapping = 0;
    for (iree_host_size_t i = ranges[r].offset / buffer->geometry.mapping_size;
         i < end && iree_status_is_ok(status);) {
      loom_runtime_backing_group_t* group = NULL;
      const uint64_t mask = loom_runtime_backing_group_mask(i, end);
      status = loom_runtime_backing_directory_insert(
          &buffer->backing, i / LOOM_RUNTIME_BACKING_GROUP_SIZE, &group);
      if (iree_status_is_ok(status)) {
        if (group->in_flight & mask) {
          admission = LOOM_RUNTIME_MEMORY_ADMISSION_DEFERRED;
          break;
        }
        uint64_t selected = mask & ~(group->published | group->pending_commit);
        group->pending_commit |= selected;
        out_commit->mapping_count += iree_math_count_ones_u64(selected);
        while (selected) {
          int position;
          const iree_host_size_t count =
              loom_runtime_backing_take_run(&selected, &position);
          const iree_host_size_t index =
              group->index * LOOM_RUNTIME_BACKING_GROUP_SIZE + position;
          out_commit->selection_count +=
              buffer != previous_buffer || index != previous_end;
          previous_buffer = buffer;
          previous_end = last_mapping = index + count;
          loom_runtime_memory_range_add_demand(&out_commit->demand, buffer,
                                               index, count);
        }
      }
      i += iree_math_count_ones_u64(mask);
    }
    if (last_mapping) {
      out_commit->range_count = r + 1;
      out_commit->last_mapping = last_mapping;
    }
  }
  if (!iree_status_is_ok(status) ||
      admission != LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE) {
    status = iree_status_join(
        status, loom_runtime_memory_commit_finish(out_commit, NULL));
  }
  if (iree_status_is_ok(status)) {
    *out_admission = admission;
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t loom_runtime_memory_pool_cancel_commit(
    loom_runtime_memory_commit_t* commit) {
  return loom_runtime_memory_commit_finish(commit, NULL);
}

iree_status_t loom_runtime_memory_pool_commit_prepared_async(
    loom_runtime_memory_pool_t* pool, loom_runtime_memory_commit_t* commit,
    loom_runtime_memory_demand_t immediate,
    loom_runtime_memory_headroom_t headroom, iree_hal_semaphore_t* readiness,
    uint64_t value, loom_runtime_memory_admission_t* out_admission,
    loom_runtime_memory_operation_t** out_operation) {
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_admission = LOOM_RUNTIME_MEMORY_ADMISSION_CAPACITY;
  *out_operation = NULL;
  const loom_runtime_memory_demand_t additional = commit->demand;
  const loom_runtime_memory_registration_t* registration = commit->registration;
  loom_runtime_memory_demand_t demand = additional;
  loom_runtime_memory_demand_add(&demand, immediate);
  loom_runtime_memory_admission_t admission =
      LOOM_RUNTIME_MEMORY_ADMISSION_CAPACITY;
  iree_status_t status = loom_runtime_memory_pool_prepare_working_set(
      pool, demand, headroom, &admission);
  const bool admitted = admission == LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE;
  loom_runtime_memory_operation_t* operation = NULL;
  if (iree_status_is_ok(status) && admitted && commit->mapping_count) {
    status = loom_runtime_memory_operation_allocate(
        pool, NULL, commit->selection_count, &operation);
  }
  status = iree_status_join(
      status, loom_runtime_memory_commit_finish(commit, operation));
  if (operation) {
    operation->readiness = readiness;
    operation->value = value;
    iree_hal_semaphore_retain(readiness);
    loom_runtime_memory_demand_add(&pool->demand, additional);
    pool->statistics.pending_bytes +=
        loom_runtime_memory_demand_total(additional);
    *out_operation = operation;
    loom_runtime_memory_operation_enqueue(
        pool, operation,
        loom_runtime_memory_operation_prepare_backing(operation, additional,
                                                      registration));
  } else if (iree_status_is_ok(status) && admitted) {
    if (registration) {
      status = loom_runtime_memory_admit_registration(pool, 0, registration);
    }
    if (iree_status_is_ok(status) && readiness) {
      status = iree_hal_semaphore_signal(readiness, value, NULL);
    }
  }
  if (iree_status_is_ok(status)) {
    *out_admission = admission;
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t loom_runtime_memory_pool_commit_async(
    loom_runtime_memory_pool_t* pool, iree_host_size_t range_count,
    const loom_runtime_memory_range_t* ranges, iree_hal_semaphore_t* readiness,
    uint64_t value, loom_runtime_memory_admission_t* out_admission,
    loom_runtime_memory_operation_t** out_operation) {
  *out_admission = LOOM_RUNTIME_MEMORY_ADMISSION_CAPACITY;
  *out_operation = NULL;
  loom_runtime_memory_commit_t commit;
  IREE_RETURN_IF_ERROR(loom_runtime_memory_pool_prepare_commit(
      pool, range_count, ranges, out_admission, &commit));
  if (*out_admission != LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE) {
    return iree_ok_status();
  }
  return loom_runtime_memory_pool_commit_prepared_async(
      pool, &commit, (loom_runtime_memory_demand_t){0},
      (loom_runtime_memory_headroom_t){0}, readiness, value, out_admission,
      out_operation);
}

iree_status_t loom_runtime_memory_pool_trim_async(
    loom_runtime_memory_pool_t* pool, iree_host_size_t range_count,
    const loom_runtime_memory_range_t* ranges, iree_hal_semaphore_t* readiness,
    uint64_t value, loom_runtime_memory_operation_t** out_operation) {
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_operation = NULL;
  loom_runtime_memory_pool_collect(pool);
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t r = 0; r < range_count && iree_status_is_ok(status);
       ++r) {
    IREE_ASSERT(!ranges[r].buffer->target->detached);
    // Owners release whole mappings: rounding an interior byte boundary would
    // silently unmap a neighboring live contribution.
    IREE_ASSERT(
        !ranges[r].length ||
        (ranges[r].offset % ranges[r].buffer->geometry.mapping_size == 0 &&
         ((ranges[r].offset + ranges[r].length) %
                  ranges[r].buffer->geometry.mapping_size ==
              0 ||
          ranges[r].offset + ranges[r].length ==
              ranges[r].buffer->byte_length)));
    status = iree_status_clone(ranges[r].buffer->target->failure);
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, status);
  bool has_selection = false;
  for (iree_host_size_t r = 0; r < range_count; ++r) {
    loom_runtime_backing_cursor_t cursor =
        loom_runtime_memory_range_iterate(&ranges[r]);
    loom_runtime_backing_group_t* group;
    uint64_t mask;
    while ((group = loom_runtime_backing_directory_next(&cursor, &mask))) {
      IREE_ASSERT(!(group->in_flight & mask));
      const uint64_t selected = group->published & mask;
      group->selected |= selected;
      has_selection |= selected != 0;
    }
  }
  if (!has_selection) {
    status = readiness ? iree_hal_semaphore_signal(readiness, value, NULL)
                       : iree_ok_status();
    IREE_RETURN_AND_END_ZONE(z0, status);
  }
  loom_runtime_memory_operation_t* operation = NULL;
  status = loom_runtime_memory_operation_allocate(pool, NULL, 0, &operation);
  // Consume all marks on capture failure too. Existing leases change only
  // after every run and native descriptor is available.
  for (iree_host_size_t r = 0; r < range_count; ++r) {
    loom_runtime_virtual_buffer_t* buffer = ranges[r].buffer;
    loom_runtime_backing_cursor_t cursor =
        loom_runtime_memory_range_iterate(&ranges[r]);
    loom_runtime_backing_group_t* group;
    uint64_t mask;
    while ((group = loom_runtime_backing_directory_next(&cursor, &mask))) {
      if (iree_status_is_ok(status)) {
        status = loom_runtime_memory_capture_selected(operation, buffer, group,
                                                      mask);
      } else {
        group->selected &= ~mask;
      }
    }
  }
  if (iree_status_is_ok(status)) {
    operation->releasing = true;
    status = loom_runtime_memory_accept_existing(operation);
  }
  if (!iree_status_is_ok(status) && operation) {
    operation->published = true;
    loom_runtime_memory_operation_free(operation);
  } else if (operation) {
    operation->readiness = readiness;
    operation->value = value;
    iree_hal_semaphore_retain(readiness);
    *out_operation = operation;
    loom_runtime_memory_operation_enqueue(pool, operation, iree_ok_status());
  }
  IREE_RETURN_AND_END_ZONE(z0, status);
}

void loom_runtime_memory_operation_set_observer(
    loom_runtime_memory_operation_t* operation, void (*wake)(void* user_data),
    void* user_data) {
  if (operation) {
    iree_slim_mutex_lock(&operation->mutex);
    operation->wake = wake;
    operation->user_data = user_data;
    iree_slim_mutex_unlock(&operation->mutex);
  }
}

static bool loom_runtime_memory_operation_is_published(void* user_data) {
  loom_runtime_memory_operation_t* operation = user_data;
  iree_slim_mutex_lock(&operation->mutex);
  const bool published = operation->published;
  iree_slim_mutex_unlock(&operation->mutex);
  return published;
}

bool loom_runtime_memory_operation_is_complete(
    loom_runtime_memory_operation_t* operation) {
  if (!operation || loom_runtime_memory_operation_is_published(operation)) {
    return true;
  }
  loom_runtime_memory_pool_collect(operation->pool);
  return loom_runtime_memory_operation_is_published(operation);
}

static bool loom_runtime_memory_operation_is_retired(void* user_data) {
  loom_runtime_memory_operation_t* operation = user_data;
  iree_slim_mutex_lock(&operation->mutex);
  const bool complete = operation->complete;
  iree_slim_mutex_unlock(&operation->mutex);
  return complete;
}

void loom_runtime_memory_operation_await(
    loom_runtime_memory_operation_t* operation) {
  if (operation) {
    iree_notification_await(&operation->notification,
                            loom_runtime_memory_operation_is_retired, operation,
                            iree_infinite_timeout());
    loom_runtime_memory_pool_collect(operation->pool);
    iree_notification_await(&operation->notification,
                            loom_runtime_memory_operation_is_published,
                            operation, iree_infinite_timeout());
  }
}

iree_status_t loom_runtime_memory_operation_query_status(
    const loom_runtime_memory_operation_t* operation) {
  return operation ? iree_status_clone(operation->status) : iree_ok_status();
}

iree_host_size_t loom_runtime_memory_operation_mapping_count(
    const loom_runtime_memory_operation_t* operation) {
  return operation && !operation->relocation ? operation->mapping_count : 0;
}

iree_hal_memory_mapping_operation_t loom_runtime_memory_operation_mapping(
    const loom_runtime_memory_operation_t* operation, iree_host_size_t index,
    iree_hal_buffer_binding_t* out_range) {
  const iree_hal_memory_mapping_t* mapping = &operation->mappings[index];
  *out_range = (iree_hal_buffer_binding_t){mapping->target,
                                           mapping->target_range.byte_offset,
                                           mapping->target_range.byte_length};
  return mapping->operation;
}

iree_hal_buffer_binding_t loom_runtime_memory_operation_backing(
    const loom_runtime_memory_operation_t* operation,
    iree_host_size_t edit_index) {
  const loom_runtime_backing_run_t* run =
      loom_runtime_backing_plan_find(&operation->plan, edit_index);
  const iree_host_size_t delta = edit_index - run->ordinal;
  return (iree_hal_buffer_binding_t){
      loom_runtime_backing_pages_buffer(run->slot),
      run->slot.offset + delta * run->buffer->geometry.mapping_size,
      loom_runtime_memory_slab_length(run->buffer, run->index + delta)};
}

void loom_runtime_memory_operation_free(
    loom_runtime_memory_operation_t* operation) {
  if (operation) {
    IREE_ASSERT(loom_runtime_memory_operation_is_published(operation));
    iree_notification_deinitialize(&operation->notification);
    iree_slim_mutex_deinitialize(&operation->mutex);
    if (operation->relocation) {
      iree_hal_semaphore_release(operation->relocation->bind.semaphore);
    }
    iree_hal_semaphore_release(operation->mapping.semaphore);
    iree_hal_semaphore_release(operation->readiness);
    iree_status_free(operation->status);
    iree_allocator_free(operation->pool->host_allocator, operation->mappings);
    loom_runtime_backing_plan_deinitialize(&operation->plan,
                                           operation->pool->host_allocator);
    iree_allocator_free(operation->pool->host_allocator, operation);
  }
}

iree_status_t loom_runtime_memory_pool_try_commit(
    loom_runtime_memory_pool_t* pool, iree_host_size_t range_count,
    const loom_runtime_memory_range_t* ranges, bool* out_admitted) {
  *out_admitted = false;
  loom_runtime_memory_admission_t admission;
  loom_runtime_memory_operation_t* operation = NULL;
  IREE_RETURN_IF_ERROR(loom_runtime_memory_pool_commit_async(
      pool, range_count, ranges, NULL, 0, &admission, &operation));
  *out_admitted = admission == LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE;
  loom_runtime_memory_operation_await(operation);
  iree_status_t status = loom_runtime_memory_operation_query_status(operation);
  loom_runtime_memory_operation_free(operation);
  return status;
}

iree_status_t loom_runtime_virtual_buffer_commit(
    loom_runtime_virtual_buffer_t* buffer, iree_device_size_t offset,
    iree_device_size_t length) {
  const loom_runtime_memory_range_t range = {buffer, offset, length};
  bool admitted = false;
  IREE_RETURN_IF_ERROR(
      loom_runtime_memory_pool_try_commit(buffer->pool, 1, &range, &admitted));
  if (!admitted) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "physical pool cannot back the requested range");
  }
  return iree_ok_status();
}

iree_status_t loom_runtime_virtual_buffer_free(
    loom_runtime_virtual_buffer_t* buffer) {
  if (!buffer) {
    return iree_ok_status();
  }
  loom_runtime_memory_pool_t* pool = buffer->pool;
  loom_runtime_memory_pool_collect(pool);
  loom_runtime_backing_directory_discard_empty(&buffer->backing);
  if (buffer->arena && !buffer->target->detached) {
    // A range cannot clear the native target's failure by detaching siblings.
    // Its owner completes ordinary asynchronous trim before returning the
    // lease; freeing metadata must never wait on another bank's mapping
    // frontier.
    IREE_RETURN_IF_ERROR(iree_status_clone(buffer->target->failure));
    IREE_ASSERT(!buffer->backing.count);
  }
  if (buffer->previous_handle) {
    IREE_RETURN_IF_ERROR(iree_hal_virtual_buffer_detach(buffer->previous_handle,
                                                        pool->mapping_scope));
    const uint64_t previous_length =
        iree_hal_buffer_byte_length(buffer->previous_handle);
    pool->statistics.reserved_bytes -= previous_length;
    buffer->statistics->reserved_bytes -= previous_length;
    iree_hal_buffer_release(buffer->previous_handle);
    buffer->previous_handle = NULL;
  }
  // Checked removal remains available after a partial failed mapping batch.
  // Sources stay owned if detach fails, so the caller can retry cleanup. A
  // clean, empty reservation has no mapping to remove; in particular its
  // construction failure cleanup needs no native edit.
  if (!buffer->arena &&
      (buffer->backing.count || !iree_status_is_ok(buffer->target->failure))) {
    IREE_RETURN_IF_ERROR(
        iree_hal_virtual_buffer_detach(buffer->handle, pool->mapping_scope));
  }
  loom_runtime_backing_cursor_t cursor = loom_runtime_backing_directory_iterate(
      &buffer->backing, 0, buffer->slab_count);
  loom_runtime_backing_group_t* group;
  uint64_t mask;
  while ((group = loom_runtime_backing_directory_next(&cursor, &mask))) {
    IREE_ASSERT(!group->in_flight);
    uint64_t remaining = group->published;
    while (remaining) {
      int position;
      loom_runtime_backing_slot_t slot;
      const iree_host_size_t count = loom_runtime_backing_group_take_lease(
          group, &remaining, buffer->geometry.mapping_size, &position, &slot);
      loom_runtime_backing_pages_return(slot, count);
      loom_runtime_memory_account_range(
          buffer, group->index * LOOM_RUNTIME_BACKING_GROUP_SIZE + position,
          count, true, false);
    }
    loom_runtime_backing_group_clear(group, pool->host_allocator,
                                     group->assigned,
                                     buffer->geometry.mapping_size);
    loom_runtime_backing_directory_remove(&buffer->backing, group);
  }
  IREE_ASSERT(!buffer->backing.count);
  iree_hal_buffer_release(buffer->handle);
  if (buffer->arena) {
    iree_hal_memory_tlsf_free(&buffer->arena->ranges, buffer->block_index,
                              NULL);
  } else {
    IREE_ASSERT(!buffer->target->mapping_completion);
    iree_status_free(buffer->target->failure);
    pool->statistics.reserved_bytes -= buffer->byte_length;
  }
  buffer->statistics->reserved_bytes -= buffer->byte_length;
  loom_runtime_backing_directory_deinitialize(&buffer->backing);
  iree_allocator_free(pool->host_allocator, buffer);
  return iree_ok_status();
}
