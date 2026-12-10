// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/queue_pool.h"

#include <string.h>

#include "common/hrx_bridge.h"
#include "hrx_atomic.h"
#include "iree/base/threading/mutex.h"

typedef enum iree_hal_streaming_queue_isolation_e {
  // Provisioned inventory and the cooperative singleton can have other users.
  IREE_HAL_STREAMING_QUEUE_SHARED = 0,
  // An ordinary dynamic queue can be isolated when it has just one lease.
  IREE_HAL_STREAMING_QUEUE_ELIGIBLE,
  // Submission in progress. The previous retirement point, if any, is intact.
  IREE_HAL_STREAMING_QUEUE_RESERVED,
  // An accepted blocking operation owns the queue through its exact point.
  IREE_HAL_STREAMING_QUEUE_ISOLATED,
  // A failed queue must be discarded once its owners finish draining it.
  IREE_HAL_STREAMING_QUEUE_TERMINAL,
} iree_hal_streaming_queue_isolation_t;

typedef struct iree_hal_streaming_queue_pool_slot_t {
  // Retained exact queue represented by this slot, or NULL while unused.
  hrx_queue_t queue;
  // Live assignments, including any terminal graph retirement hold.
  uint32_t live_lease_count;
  // Pool-locked state, also read by event recording for dependency provenance.
  iree_atomic_int32_t isolation;
  // Retained canonical point of the last accepted isolated wait, if any.
  hrx_timeline_point_t retirement;
} iree_hal_streaming_queue_pool_slot_t;

struct iree_hal_streaming_queue_pool_t {
  // References held by the parent context and every nonempty lease.
  iree_atomic_ref_count_t ref_count;
  // Serializes queue selection, blocking reservations, and release.
  iree_slim_mutex_t mutex;
  // Host allocator owning this coallocated pool and slot table.
  iree_allocator_t host_allocator;
  // Borrowed exact device generation owned by the parent context's group.
  hrx_device_t device;
  // Immutable family ordinal used for every dynamic acquisition.
  uint32_t family_ordinal;
  // Number of stable compatibility-placement slots in |slots|.
  uint32_t slot_count;
  // Number of leading slots owned by the device's provisioned inventory.
  uint32_t provisioned_count;
  // Rotating origin for unused and least-live selection.
  uint32_t next_slot_ordinal;
  // Achieved placement of the primary queue used to canonicalize DEFAULT.
  hrx_queue_placement_t default_placement;
  // Immutable number of family execution resources; a complete explicit list
  // canonicalizes to the zero-count all-resource class.
  size_t execution_resource_count;
  // Whether one specialized cooperative-dispatch class may be acquired.
  bool supports_cooperative_dispatch;
  // Coallocated stable slot table.
  iree_hal_streaming_queue_pool_slot_t slots[];
};

bool iree_hal_streaming_queue_supports_value_waits(hrx_queue_t queue) {
  const hrx_atomic_capabilities_t capabilities =
      hrx_queue_query_zero_compute_atomic_capabilities(queue);
  const hrx_atomic_operation_flags_t required_operation =
      HRX_ATOMIC_OPERATION_FLAG_WAIT;
  const hrx_atomic_wait_condition_flags_t required_conditions =
      HRX_ATOMIC_WAIT_CONDITION_FLAG_EQUAL |
      HRX_ATOMIC_WAIT_CONDITION_FLAG_NOT_EQUAL |
      HRX_ATOMIC_WAIT_CONDITION_FLAG_UNSIGNED_GREATER_EQUAL;
  const hrx_atomic_operation_capabilities_t* operations =
      &capabilities.operations;
  const hrx_atomic_wait_condition_capabilities_t* conditions =
      &capabilities.wait_conditions;
  return (operations->device_scope_32 & required_operation) ==
             required_operation &&
         (operations->device_scope_64 & required_operation) ==
             required_operation &&
         (operations->system_scope_32 & required_operation) ==
             required_operation &&
         (operations->system_scope_64 & required_operation) ==
             required_operation &&
         (conditions->device_scope_32 & required_conditions) ==
             required_conditions &&
         (conditions->device_scope_64 & required_conditions) ==
             required_conditions &&
         (conditions->system_scope_32 & required_conditions) ==
             required_conditions &&
         (conditions->system_scope_64 & required_conditions) ==
             required_conditions;
}

static bool iree_hal_streaming_queue_resource_list_is_all(
    size_t family_resource_count,
    hrx_queue_execution_resource_list_t resources) {
  if (resources.count != family_resource_count) {
    return false;
  }
  for (size_t i = 0; i < resources.count; ++i) {
    if (resources.ordinals[i] != i) {
      return false;
    }
  }
  return true;
}

static hrx_queue_params_t iree_hal_streaming_queue_pool_canonicalize_params(
    const iree_hal_streaming_queue_pool_t* pool,
    const hrx_queue_params_t* requested_params) {
  hrx_queue_params_t params = {0};
  if (requested_params) {
    params = *requested_params;
  }
  if (params.placement == HRX_QUEUE_PLACEMENT_DEFAULT) {
    params.placement = pool->default_placement;
  }
  if (params.execution_resources.count > 0 &&
      iree_hal_streaming_queue_resource_list_is_all(
          pool->execution_resource_count, params.execution_resources)) {
    params.execution_resources = (hrx_queue_execution_resource_list_t){0};
  }
  return params;
}

static bool iree_hal_streaming_queue_resource_lists_equal(
    hrx_queue_execution_resource_list_t lhs,
    hrx_queue_execution_resource_list_t rhs) {
  return lhs.count == rhs.count &&
         (lhs.count == 0 || memcmp(lhs.ordinals, rhs.ordinals,
                                   lhs.count * sizeof(lhs.ordinals[0])) == 0);
}

static bool iree_hal_streaming_queue_params_equal(
    const hrx_queue_params_t* lhs, const hrx_queue_params_t* rhs) {
  return lhs->priority == rhs->priority && lhs->placement == rhs->placement &&
         lhs->features == rhs->features &&
         iree_hal_streaming_queue_resource_lists_equal(
             lhs->execution_resources, rhs->execution_resources);
}

iree_status_t iree_hal_streaming_queue_pool_create(
    hrx_device_t device, uint32_t family_ordinal,
    iree_allocator_t host_allocator,
    iree_hal_streaming_queue_pool_t** out_pool) {
  IREE_ASSERT_ARGUMENT(device);
  IREE_ASSERT_ARGUMENT(out_pool);

  hrx_queue_family_info_t family_info;
  IREE_RETURN_IF_ERROR(HRX_CALL(
      hrx_device_query_queue_family(device, family_ordinal, &family_info)));
  if (IREE_UNLIKELY(family_info.maximum_queue_count == 0)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "queue family admits no queues");
  }

  // A family without provisioned queues (the AMD GPU driver's transfer-only
  // families) has no primary queue: every slot is acquired on demand, the
  // first acquisition fixes the placement DEFAULT canonicalizes to, and no
  // correctness lane is reserved for its stream-value operations.
  hrx_queue_placement_t default_placement = HRX_QUEUE_PLACEMENT_DEFAULT;
  uint32_t slot_count = family_info.maximum_queue_count;
  if (family_info.provisioned_queue_count > 0) {
    hrx_queue_t primary_queue =
        hrx_device_get_queue(device, family_ordinal, /*queue_ordinal=*/0);
    if (IREE_UNLIKELY(!primary_queue)) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "queue family has no primary queue");
    }
    hrx_queue_params_t primary_params;
    IREE_RETURN_IF_ERROR(
        HRX_CALL(hrx_queue_query_params(primary_queue, &primary_params)));
    default_placement = primary_params.placement;
    if (iree_hal_streaming_queue_supports_value_waits(primary_queue)) {
      --slot_count;
    }
    if (IREE_UNLIKELY(slot_count < family_info.provisioned_queue_count)) {
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "provisioned queues leave no independent-wait headroom");
    }
  }

  iree_host_size_t allocation_size = 0;
  if (IREE_UNLIKELY(!iree_host_size_checked_mul_add(
          sizeof(iree_hal_streaming_queue_pool_t), slot_count,
          sizeof(iree_hal_streaming_queue_pool_slot_t), &allocation_size))) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "queue pool storage size overflow");
  }
  iree_hal_streaming_queue_pool_t* pool = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, allocation_size, (void**)&pool));
  memset(pool, 0, allocation_size);
  iree_atomic_ref_count_init(&pool->ref_count);
  iree_slim_mutex_initialize(&pool->mutex);
  pool->host_allocator = host_allocator;
  pool->device = device;
  pool->family_ordinal = family_ordinal;
  pool->slot_count = slot_count;
  pool->provisioned_count = family_info.provisioned_queue_count;
  pool->next_slot_ordinal = 0;
  pool->default_placement = default_placement;
  pool->execution_resource_count = family_info.execution_resource_count;
  pool->supports_cooperative_dispatch =
      (family_info.features & HRX_QUEUE_FEATURE_COOPERATIVE_DISPATCH) != 0;

  for (uint32_t i = 0; i < family_info.provisioned_queue_count; ++i) {
    hrx_queue_t queue = hrx_device_get_queue(device, family_ordinal, i);
    IREE_ASSERT(queue);
    hrx_queue_retain(queue);
    pool->slots[i].queue = queue;
  }

  *out_pool = pool;
  return iree_ok_status();
}

void iree_hal_streaming_queue_pool_retain(
    iree_hal_streaming_queue_pool_t* pool) {
  if (pool) {
    iree_atomic_ref_count_inc(&pool->ref_count);
  }
}

void iree_hal_streaming_queue_pool_release(
    iree_hal_streaming_queue_pool_t* pool) {
  if (pool && iree_atomic_ref_count_dec(&pool->ref_count) == 1) {
    for (uint32_t i = 0; i < pool->slot_count; ++i) {
      IREE_ASSERT(pool->slots[i].live_lease_count == 0);
      hrx_queue_release(pool->slots[i].queue);
    }
    iree_slim_mutex_deinitialize(&pool->mutex);
    iree_allocator_free(pool->host_allocator, pool);
  }
}

static uint32_t iree_hal_streaming_queue_pool_rotated_distance(
    const iree_hal_streaming_queue_pool_t* pool, uint32_t slot_ordinal) {
  return slot_ordinal >= pool->next_slot_ordinal
             ? slot_ordinal - pool->next_slot_ordinal
             : pool->slot_count - pool->next_slot_ordinal + slot_ordinal;
}

// Only placement and final lease release need to observe native completion.
// A failed point remains visible to its stream and excludes this queue from
// reuse without failing acquisitions for other slots.
static iree_hal_streaming_queue_isolation_t
iree_hal_streaming_queue_slot_reconcile_locked(
    iree_hal_streaming_queue_pool_slot_t* slot) {
  iree_hal_streaming_queue_isolation_t state =
      iree_atomic_load(&slot->isolation, iree_memory_order_relaxed);
  if (state != IREE_HAL_STREAMING_QUEUE_ISOLATED) {
    return state;
  }
  uint64_t completed_value = 0;
  iree_status_t status = HRX_CALL(
      hrx_semaphore_query(slot->retirement.semaphore, &completed_value));
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    state = IREE_HAL_STREAMING_QUEUE_TERMINAL;
  } else if (completed_value >= slot->retirement.value) {
    hrx_semaphore_release(slot->retirement.semaphore);
    slot->retirement = (hrx_timeline_point_t){0};
    state = IREE_HAL_STREAMING_QUEUE_ELIGIBLE;
  } else {
    return state;
  }
  iree_atomic_store(&slot->isolation, state, iree_memory_order_relaxed);
  return state;
}

iree_status_t iree_hal_streaming_queue_pool_acquire(
    iree_hal_streaming_queue_pool_t* pool,
    const hrx_queue_params_t* requested_params, hrx_queue_t default_queue,
    iree_hal_streaming_queue_lease_t* out_lease) {
  IREE_ASSERT_ARGUMENT(pool);
  IREE_ASSERT_ARGUMENT(out_lease);
  IREE_ASSERT(!out_lease->pool && out_lease->slot_ordinal == UINT32_MAX);

  // Canonicalized under the lock: a pool without provisioned queues learns its
  // default placement from its first acquisition.
  iree_slim_mutex_lock(&pool->mutex);
  const hrx_queue_params_t params =
      iree_hal_streaming_queue_pool_canonicalize_params(pool, requested_params);
  const bool requests_cooperative =
      (params.features & HRX_QUEUE_FEATURE_COOPERATIVE_DISPATCH) != 0;
  uint32_t selected_ordinal = UINT32_MAX;
  uint32_t selected_load = UINT32_MAX;
  uint32_t selected_distance = UINT32_MAX;
  bool selected_is_provisioned = false;
  uint32_t empty_distance = UINT32_MAX;
  uint32_t evictable_distance = UINT32_MAX;
  uint32_t cooperative_evictable_distance = UINT32_MAX;
  uint32_t empty_ordinal = UINT32_MAX;
  uint32_t evictable_ordinal = UINT32_MAX;
  uint32_t cooperative_evictable_ordinal = UINT32_MAX;
  uint32_t growth_candidate_count = 0;
  bool has_cooperative_slot = false;
  for (uint32_t i = 0; i < pool->slot_count; ++i) {
    iree_hal_streaming_queue_pool_slot_t* slot = &pool->slots[i];
    const uint32_t distance =
        iree_hal_streaming_queue_pool_rotated_distance(pool, i);
    if (!slot->queue) {
      ++growth_candidate_count;
      if (distance < empty_distance) {
        empty_ordinal = i;
        empty_distance = distance;
      }
      continue;
    }
    if (iree_hal_streaming_queue_slot_reconcile_locked(slot) >=
        IREE_HAL_STREAMING_QUEUE_RESERVED) {
      continue;
    }
    const bool is_provisioned = i < pool->provisioned_count;
    hrx_queue_params_t achieved_params;
    iree_status_t query_status =
        HRX_CALL(hrx_queue_query_params(slot->queue, &achieved_params));
    if (!iree_status_is_ok(query_status)) {
      iree_slim_mutex_unlock(&pool->mutex);
      return query_status;
    }
    achieved_params = iree_hal_streaming_queue_pool_canonicalize_params(
        pool, &achieved_params);
    const bool slot_is_cooperative =
        (achieved_params.features & HRX_QUEUE_FEATURE_COOPERATIVE_DISPATCH) !=
        0;
    if (slot_is_cooperative) {
      has_cooperative_slot = true;
    }
    if (iree_hal_streaming_queue_params_equal(&achieved_params, &params)) {
      // The implicit default stream keeps its queue occupied for growth.
      // Once it shares, other leases determine its load. Exclusivity and
      // eviction always use the full count.
      uint32_t load = slot->live_lease_count;
      if (slot->queue == default_queue && load > 1) {
        --load;
      }
      if (load < selected_load ||
          (load == selected_load && is_provisioned &&
           !selected_is_provisioned) ||
          (load == selected_load && is_provisioned == selected_is_provisioned &&
           distance < selected_distance)) {
        selected_ordinal = i;
        selected_load = load;
        selected_distance = distance;
        selected_is_provisioned = is_provisioned;
      }
    } else if (!is_provisioned && slot->live_lease_count == 0) {
      ++growth_candidate_count;
      if (slot_is_cooperative && distance < cooperative_evictable_distance) {
        cooperative_evictable_ordinal = i;
        cooperative_evictable_distance = distance;
      } else if (!slot_is_cooperative && distance < evictable_distance) {
        evictable_ordinal = i;
        evictable_distance = distance;
      }
    }
  }

  iree_status_t status = iree_ok_status();
  // Preserve cached native queues while unused slots remain. Rotation selects
  // between candidates of the same kind; it must not turn cache locality into
  // needless queue teardown and reconstruction.
  const uint32_t growth_ordinal =
      empty_ordinal != UINT32_MAX
          ? empty_ordinal
          : (evictable_ordinal != UINT32_MAX ? evictable_ordinal
                                             : cooperative_evictable_ordinal);
  const bool growth_replaces_cooperative =
      cooperative_evictable_ordinal != UINT32_MAX &&
      growth_ordinal == cooperative_evictable_ordinal;
  // Do not spend the final candidate duplicating a compatible ordinary class
  // when those streams can share and the family advertises an unrealized
  // cooperative singleton. A requested distinct priority/resource class still
  // consumes available capacity; the family maximum is not a per-feature
  // reservation guarantee. Prefer empty and ordinary idle candidates before a
  // cached cooperative class, and preserve that class from duplicate growth;
  // a distinct requested class may replace it.
  const bool preserve_cooperative_from_duplicate =
      pool->supports_cooperative_dispatch && !requests_cooperative &&
      ((!has_cooperative_slot && growth_candidate_count <= 1) ||
       growth_replaces_cooperative);
  bool selected_needs_acquisition = false;
  if (selected_ordinal != UINT32_MAX && selected_load > 0 &&
      !requests_cooperative && !preserve_cooperative_from_duplicate &&
      growth_ordinal != UINT32_MAX) {
    selected_ordinal = growth_ordinal;
    selected_needs_acquisition = true;
  } else if (selected_ordinal == UINT32_MAX) {
    if (requests_cooperative && has_cooperative_slot) {
      status = iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "cooperative queue is already realized with another exact class");
    } else {
      selected_ordinal = growth_ordinal;
      if (selected_ordinal == UINT32_MAX) {
        status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                  "stable queue placement limit exhausted");
      } else {
        selected_needs_acquisition = true;
      }
    }
  }

  if (iree_status_is_ok(status) && selected_needs_acquisition) {
    iree_hal_streaming_queue_pool_slot_t* slot = &pool->slots[selected_ordinal];
    if (slot->queue) {
      IREE_ASSERT(selected_ordinal >= pool->provisioned_count);
      IREE_ASSERT(slot->live_lease_count == 0);
      hrx_queue_release(slot->queue);
      slot->queue = NULL;
    }
    hrx_queue_t queue = NULL;
    status = HRX_CALL(hrx_queue_acquire_with_flags(
        pool->device, pool->family_ordinal, &params,
        HRX_QUEUE_ACQUIRE_FLAG_WAIT_FOR_RETIRING_CAPACITY, &queue));
    if (iree_status_is_ok(status) &&
        params.placement == HRX_QUEUE_PLACEMENT_DEFAULT) {
      hrx_queue_params_t achieved_params;
      status = HRX_CALL(hrx_queue_query_params(queue, &achieved_params));
      if (iree_status_is_ok(status)) {
        pool->default_placement = achieved_params.placement;
      } else {
        hrx_queue_release(queue);
      }
    }
    if (iree_status_is_ok(status)) {
      slot->queue = queue;
      iree_atomic_store(&slot->isolation,
                        requests_cooperative
                            ? IREE_HAL_STREAMING_QUEUE_SHARED
                            : IREE_HAL_STREAMING_QUEUE_ELIGIBLE,
                        iree_memory_order_relaxed);
    }
  }

  if (iree_status_is_ok(status)) {
    iree_hal_streaming_queue_pool_slot_t* slot = &pool->slots[selected_ordinal];
    if (IREE_UNLIKELY(slot->live_lease_count == UINT32_MAX)) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "queue lease count exhausted");
    } else {
      ++slot->live_lease_count;
      pool->next_slot_ordinal = (selected_ordinal + 1) % pool->slot_count;
      iree_hal_streaming_queue_pool_retain(pool);
      *out_lease = (iree_hal_streaming_queue_lease_t){
          .pool = pool,
          .slot_ordinal = selected_ordinal,
      };
    }
  }
  iree_slim_mutex_unlock(&pool->mutex);
  return status;
}

hrx_queue_t iree_hal_streaming_queue_lease_queue(
    const iree_hal_streaming_queue_lease_t* lease) {
  if (!lease || !lease->pool || lease->slot_ordinal == UINT32_MAX) {
    return NULL;
  }
  IREE_ASSERT(lease->slot_ordinal < lease->pool->slot_count);
  return lease->pool->slots[lease->slot_ordinal].queue;
}

bool iree_hal_streaming_queue_lease_try_isolate(
    const iree_hal_streaming_queue_lease_t* lease) {
  iree_hal_streaming_queue_pool_t* pool = lease->pool;
  iree_hal_streaming_queue_pool_slot_t* slot =
      &pool->slots[lease->slot_ordinal];
  if (iree_atomic_load(&slot->isolation, iree_memory_order_relaxed) ==
      IREE_HAL_STREAMING_QUEUE_SHARED) {
    return false;
  }
  iree_slim_mutex_lock(&pool->mutex);
  const iree_hal_streaming_queue_isolation_t state =
      iree_atomic_load(&slot->isolation, iree_memory_order_relaxed);
  const bool reserved = slot->live_lease_count == 1 &&
                        (state == IREE_HAL_STREAMING_QUEUE_ELIGIBLE ||
                         state == IREE_HAL_STREAMING_QUEUE_ISOLATED);
  if (reserved) {
    iree_atomic_store(&slot->isolation, IREE_HAL_STREAMING_QUEUE_RESERVED,
                      iree_memory_order_relaxed);
  }
  iree_slim_mutex_unlock(&pool->mutex);
  return reserved;
}

void iree_hal_streaming_queue_lease_finish_isolation(
    const iree_hal_streaming_queue_lease_t* lease,
    hrx_timeline_point_t accepted_point, bool terminal,
    iree_hal_streaming_queue_lease_t* out_prefix_lease) {
  iree_hal_streaming_queue_pool_t* pool = lease->pool;
  iree_hal_streaming_queue_pool_slot_t* slot =
      &pool->slots[lease->slot_ordinal];
  iree_slim_mutex_lock(&pool->mutex);
  IREE_ASSERT(iree_atomic_load(&slot->isolation, iree_memory_order_relaxed) ==
              IREE_HAL_STREAMING_QUEUE_RESERVED);
  if (accepted_point.value) {
    if (!slot->retirement.semaphore) {
      hrx_semaphore_retain(accepted_point.semaphore);
    } else {
      IREE_ASSERT(slot->retirement.semaphore == accepted_point.semaphore);
    }
    slot->retirement = accepted_point;
  }
  if (out_prefix_lease) {
    IREE_ASSERT(terminal && !accepted_point.value);
    ++slot->live_lease_count;
    iree_hal_streaming_queue_pool_retain(pool);
    *out_prefix_lease = *lease;
  }
  const iree_hal_streaming_queue_isolation_t state =
      terminal                 ? IREE_HAL_STREAMING_QUEUE_TERMINAL
      : slot->retirement.value ? IREE_HAL_STREAMING_QUEUE_ISOLATED
                               : IREE_HAL_STREAMING_QUEUE_ELIGIBLE;
  iree_atomic_store(&slot->isolation, state, iree_memory_order_relaxed);
  iree_slim_mutex_unlock(&pool->mutex);
}

bool iree_hal_streaming_queue_lease_is_isolated(
    const iree_hal_streaming_queue_lease_t* lease) {
  return iree_atomic_load(&lease->pool->slots[lease->slot_ordinal].isolation,
                          iree_memory_order_relaxed) >=
         IREE_HAL_STREAMING_QUEUE_RESERVED;
}

void iree_hal_streaming_queue_lease_release(
    iree_hal_streaming_queue_lease_t* lease) {
  if (!lease || !lease->pool) {
    return;
  }
  iree_hal_streaming_queue_pool_t* pool = lease->pool;
  const uint32_t slot_ordinal = lease->slot_ordinal;
  *lease = IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;

  IREE_ASSERT(slot_ordinal < pool->slot_count);
  iree_slim_mutex_lock(&pool->mutex);
  iree_hal_streaming_queue_pool_slot_t* slot = &pool->slots[slot_ordinal];
  IREE_ASSERT(slot->live_lease_count > 0);
  if (!--slot->live_lease_count) {
    const iree_hal_streaming_queue_isolation_t state =
        iree_hal_streaming_queue_slot_reconcile_locked(slot);
    IREE_ASSERT(state != IREE_HAL_STREAMING_QUEUE_RESERVED &&
                state != IREE_HAL_STREAMING_QUEUE_ISOLATED);
    if (state == IREE_HAL_STREAMING_QUEUE_TERMINAL) {
      hrx_semaphore_release(slot->retirement.semaphore);
      slot->retirement = (hrx_timeline_point_t){0};
      hrx_queue_release(slot->queue);
      slot->queue = NULL;
    }
  }
  iree_slim_mutex_unlock(&pool->mutex);
  iree_hal_streaming_queue_pool_release(pool);
}
