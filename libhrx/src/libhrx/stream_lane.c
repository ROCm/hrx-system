// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include "stream_lane.h"

#include <string.h>

#include "device.h"
#include "iree/base/internal/math.h"
#include "queue.h"
#include "stream.h"
#include "timeline_semaphore.h"

static bool hrx_stream_lane_capabilities_contain_wait(
    const iree_hal_atomic_operation_capabilities_t* operations) {
  return iree_any_bit_set(operations->device_scope_32,
                          IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT) ||
         iree_any_bit_set(operations->device_scope_64,
                          IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT) ||
         iree_any_bit_set(operations->system_scope_32,
                          IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT) ||
         iree_any_bit_set(operations->system_scope_64,
                          IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT);
}

bool hrx_stream_lane_family_supports_independent_wait(
    const iree_hal_queue_family_spec_t* spec) {
  return spec &&
         iree_math_count_ones_u64(spec->physical_device_affinity) == 1 &&
         iree_all_bits_set(spec->role_flags,
                           IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_ATOMIC) &&
         iree_any_bit_set(
             spec->flags,
             IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_DYNAMIC_ACQUISITION) &&
         spec->maximum_queue_count >= 2 &&
         spec->maximum_queue_count > spec->provisioned_queue_count &&
         hrx_stream_lane_capabilities_contain_wait(
             &spec->atomic_capabilities.operations);
}

static void hrx_stream_lane_initialize(hrx_stream_lane_family_t* family,
                                       bool embedded,
                                       hrx_stream_lane_t* out_lane) {
  memset(out_lane, 0, sizeof(*out_lane));
  iree_slim_mutex_initialize(&out_lane->mutex);
  out_lane->family = family;
  out_lane->embedded = embedded;
}

iree_status_t hrx_stream_lane_family_initialize(
    hrx_device_t device, const iree_hal_queue_family_t* queue_family,
    hrx_stream_lane_t* embedded_shell, hrx_stream_lane_family_t* out_family) {
  memset(out_family, 0, sizeof(*out_family));
  iree_slim_mutex_initialize(&out_family->mutex);
  out_family->queue_family = queue_family;

  const iree_hal_queue_family_spec_t* spec =
      iree_hal_queue_family_spec(queue_family);
  out_family->supports_independent_wait =
      hrx_stream_lane_family_supports_independent_wait(spec);
  if (out_family->supports_independent_wait) {
    out_family->shell_limit =
        spec->maximum_queue_count - spec->provisioned_queue_count;
  }

  if (iree_any_bit_set(spec->role_flags,
                       IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_ATOMIC)) {
    const iree_hal_memory_site_t site = {
        .kind = IREE_HAL_MEMORY_SITE_QUEUE,
        .family = queue_family,
    };
    iree_status_t status = iree_hal_device_group_resolve_memory_scope(
        device->hal_device_group, site, &out_family->queue_memory_scope);
    if (!iree_status_is_ok(status)) {
      iree_slim_mutex_deinitialize(&out_family->mutex);
      return status;
    }
  }

  if (embedded_shell) {
    hrx_stream_lane_initialize(out_family, /*embedded=*/true, embedded_shell);
    out_family->shells = embedded_shell;
    out_family->shell_count = 1;
  }
  return iree_ok_status();
}

void hrx_stream_lane_family_deinitialize(hrx_stream_lane_family_t* family) {
  hrx_stream_lane_t* lane = family->shells;
  while (lane) {
    hrx_stream_lane_t* next = lane->next;
    iree_hal_queue_release(lane->queue);
    iree_slim_mutex_deinitialize(&lane->mutex);
    if (!lane->embedded) {
      iree_allocator_free(iree_allocator_system(), lane);
    }
    lane = next;
  }
  iree_slim_mutex_deinitialize(&family->mutex);
}

hrx_stream_lane_family_t* hrx_stream_lane_family_lookup(
    hrx_device_t device, const iree_hal_queue_family_t* queue_family) {
  if (!device || !queue_family || !device->stream_lane_families) {
    return NULL;
  }
  const uint32_t family_ordinal = iree_hal_queue_family_ordinal(queue_family);
  const iree_hal_device_queue_spec_t* spec =
      iree_hal_device_spec_queues(iree_hal_device_spec(device->hal_device));
  return family_ordinal < spec->family_count
             ? &device->stream_lane_families[family_ordinal]
             : NULL;
}

static bool hrx_stream_lane_resources_equal(
    iree_hal_queue_execution_resource_list_t lhs,
    iree_hal_queue_execution_resource_list_t rhs) {
  return lhs.count == rhs.count &&
         (!lhs.count || memcmp(lhs.ordinals, rhs.ordinals,
                               lhs.count * sizeof(*lhs.ordinals)) == 0);
}

static bool hrx_stream_lane_queue_matches(iree_hal_queue_t* lhs,
                                          iree_hal_queue_t* rhs) {
  return iree_hal_queue_family(lhs) == iree_hal_queue_family(rhs) &&
         iree_hal_queue_priority(lhs) == iree_hal_queue_priority(rhs) &&
         iree_hal_queue_placement(lhs) == iree_hal_queue_placement(rhs) &&
         iree_hal_queue_features(lhs) == iree_hal_queue_features(rhs) &&
         hrx_stream_lane_resources_equal(
             iree_hal_queue_execution_resources(lhs),
             iree_hal_queue_execution_resources(rhs));
}

bool hrx_stream_lane_queue_supports_independent_wait(hrx_queue_t queue) {
  if (!queue) {
    return false;
  }
  const iree_hal_queue_t* hal_queue = queue->hal_queue;
  const iree_hal_queue_family_spec_t* spec =
      iree_hal_queue_family_spec(iree_hal_queue_family(hal_queue));
  return hrx_stream_lane_family_supports_independent_wait(spec) &&
         !iree_any_bit_set(iree_hal_queue_features(hal_queue),
                           IREE_HAL_QUEUE_FEATURE_FLAG_COOPERATIVE_DISPATCH);
}

hrx_stream_lane_t* hrx_stream_lane_lock_active(hrx_stream_t stream) {
  hrx_stream_lane_t* lane = (hrx_stream_lane_t*)(uintptr_t)iree_atomic_load(
      &stream->lane, iree_memory_order_acquire);
  if (!lane) {
    return NULL;
  }
  iree_slim_mutex_lock(&lane->mutex);
  if (lane->state == HRX_STREAM_LANE_STATE_ATTACHED && lane->owner == stream &&
      (hrx_stream_lane_t*)(uintptr_t)iree_atomic_load(
          &stream->lane, iree_memory_order_relaxed) == lane) {
    return lane;
  }
  iree_slim_mutex_unlock(&lane->mutex);
  return NULL;
}

static void hrx_stream_lane_make_params(iree_hal_queue_t* primary,
                                        iree_hal_queue_params_t* out_params) {
  out_params->priority = iree_hal_queue_priority(primary);
  out_params->placement = iree_hal_queue_placement(primary);
  out_params->features = iree_hal_queue_features(primary);
  out_params->execution_resources = iree_hal_queue_execution_resources(primary);
}

// Takes and locks the one standby shell. A mismatching queue is detached and
// released before returning NULL so it cannot occupy correctness headroom.
static hrx_stream_lane_t* hrx_stream_lane_take_standby(
    hrx_stream_lane_family_t* family, iree_hal_queue_t* primary) {
  iree_slim_mutex_lock(&family->mutex);
  hrx_stream_lane_t* lane = family->standby;
  family->standby = NULL;
  iree_slim_mutex_unlock(&family->mutex);
  if (!lane) {
    return NULL;
  }

  iree_slim_mutex_lock(&lane->mutex);
  if (lane->state == HRX_STREAM_LANE_STATE_STANDBY && lane->queue &&
      hrx_stream_lane_queue_matches(lane->queue, primary)) {
    lane->state = HRX_STREAM_LANE_STATE_RESERVED;
    return lane;
  }

  iree_hal_queue_t* queue = lane->queue;
  lane->queue = NULL;
  lane->state = HRX_STREAM_LANE_STATE_EMPTY;
  iree_slim_mutex_unlock(&lane->mutex);
  iree_hal_queue_release(queue);
  return NULL;
}

// Returns one locked empty or newly published shell in RESERVED state.
static iree_status_t hrx_stream_lane_reserve_shell(
    hrx_stream_lane_family_t* family, hrx_stream_lane_t** out_lane) {
  *out_lane = NULL;
  iree_slim_mutex_lock(&family->mutex);
  hrx_stream_lane_t* head = family->shells;
  iree_slim_mutex_unlock(&family->mutex);
  for (hrx_stream_lane_t* lane = head; lane; lane = lane->next) {
    iree_slim_mutex_lock(&lane->mutex);
    if (lane->state == HRX_STREAM_LANE_STATE_EMPTY) {
      lane->state = HRX_STREAM_LANE_STATE_RESERVED;
      *out_lane = lane;
      return iree_ok_status();
    }
    iree_slim_mutex_unlock(&lane->mutex);
  }

  // Lazy shells are cold and bounded. Construct and reserve the shell before
  // publishing it so another waiter cannot claim it first.
  iree_slim_mutex_lock(&family->mutex);
  if (family->shell_count >= family->shell_limit) {
    iree_slim_mutex_unlock(&family->mutex);
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "independent wait lane shell limit reached");
  }
  hrx_stream_lane_t* lane = NULL;
  iree_status_t status = iree_allocator_malloc(iree_allocator_system(),
                                               sizeof(*lane), (void**)&lane);
  if (!iree_status_is_ok(status)) {
    iree_slim_mutex_unlock(&family->mutex);
    return status;
  }
  hrx_stream_lane_initialize(family, /*embedded=*/false, lane);
  // The shell is still private, so establish its reservation without taking
  // the shell lock while holding the family lock. Publishing RESERVED before
  // dropping the family lock prevents scanners from claiming it during the
  // brief interval before this transaction locks it below.
  lane->state = HRX_STREAM_LANE_STATE_RESERVED;
  lane->next = family->shells;
  family->shells = lane;
  ++family->shell_count;
  iree_slim_mutex_unlock(&family->mutex);
  iree_slim_mutex_lock(&lane->mutex);
  *out_lane = lane;
  return iree_ok_status();
}

static iree_status_t hrx_stream_lane_acquire_queue_locked(
    iree_hal_queue_t* primary, hrx_stream_lane_t* lane) {
  iree_hal_queue_params_t params;
  hrx_stream_lane_make_params(primary, &params);
  return iree_hal_queue_acquire_with_flags(
      lane->family->queue_family, &params,
      IREE_HAL_QUEUE_ACQUIRE_FLAG_WAIT_FOR_RETIRING_CAPACITY, &lane->queue);
}

// Scans only after exact native capacity rejects acquisition. A transferred
// shell remains locked in RESERVED state. Completed incompatible lanes are
// detached and released so they cannot permanently consume the family budget.
static hrx_stream_lane_t* hrx_stream_lane_transfer_completed(
    hrx_stream_lane_family_t* family, iree_hal_queue_t* primary) {
  iree_slim_mutex_lock(&family->mutex);
  hrx_stream_lane_t* head = family->shells;
  iree_slim_mutex_unlock(&family->mutex);

  for (hrx_stream_lane_t* lane = head; lane; lane = lane->next) {
    iree_slim_mutex_lock(&lane->mutex);
    hrx_stream_t owner = lane->owner;
    if (lane->state != HRX_STREAM_LANE_STATE_ATTACHED ||
        !iree_status_is_ok(owner->terminal_status)) {
      // A terminal owner will dispose of its lane after exact retirement.
      iree_slim_mutex_unlock(&lane->mutex);
      continue;
    }

    uint64_t current = 0;
    iree_status_t query_status =
        iree_hal_semaphore_query(owner->semaphore->hal_semaphore, &current);
    if (!iree_status_is_ok(query_status)) {
      // A failed canonical timeline cannot prove completion or safe reuse. Its
      // stream remains the owner and will destroy the lane during observation
      // or teardown.
      iree_status_ignore(query_status);
      iree_slim_mutex_unlock(&lane->mutex);
      continue;
    }
    if (current < lane->tail) {
      iree_slim_mutex_unlock(&lane->mutex);
      continue;
    }

    iree_atomic_store(&owner->lane, (intptr_t)NULL, iree_memory_order_release);
    lane->owner = NULL;
    lane->tail = 0;
    if (hrx_stream_lane_queue_matches(lane->queue, primary)) {
      lane->state = HRX_STREAM_LANE_STATE_RESERVED;
      return lane;
    }

    iree_hal_queue_t* queue = lane->queue;
    lane->queue = NULL;
    lane->state = HRX_STREAM_LANE_STATE_EMPTY;
    iree_slim_mutex_unlock(&lane->mutex);
    iree_hal_queue_release(queue);
  }
  return NULL;
}

iree_status_t hrx_stream_lane_lock_for_wait(hrx_stream_t stream,
                                            hrx_stream_lane_t** out_lane,
                                            bool* out_attaches_lane) {
  *out_lane = hrx_stream_lane_lock_active(stream);
  *out_attaches_lane = false;
  if (*out_lane) {
    return iree_ok_status();
  }
  if (!hrx_stream_lane_queue_supports_independent_wait(stream->queue)) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "stream queue cannot acquire an independent atomic-wait lane");
  }

  iree_hal_queue_t* primary = stream->hal_queue;
  hrx_stream_lane_family_t* family = hrx_stream_lane_family_lookup(
      stream->queue->device, iree_hal_queue_family(primary));
  if (!family || !family->supports_independent_wait) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "queue family has no independent wait lanes");
  }

  hrx_stream_lane_t* lane = hrx_stream_lane_take_standby(family, primary);
  iree_status_t reservation_status = iree_ok_status();
  if (!lane) {
    reservation_status = hrx_stream_lane_reserve_shell(family, &lane);
  }
  if (!lane) {
    lane = hrx_stream_lane_transfer_completed(family, primary);
    if (!lane) {
      return reservation_status;
    }
    iree_status_ignore(reservation_status);
  }

  iree_status_t status = iree_ok_status();
  if (!lane->queue) {
    status = hrx_stream_lane_acquire_queue_locked(primary, lane);
  }
  if (iree_status_is_ok(status)) {
    *out_lane = lane;
    *out_attaches_lane = true;
    return status;
  }

  const iree_status_code_t code = iree_status_code(status);
  lane->state = HRX_STREAM_LANE_STATE_EMPTY;
  iree_slim_mutex_unlock(&lane->mutex);
  if (code != IREE_STATUS_RESOURCE_EXHAUSTED) {
    return status;
  }

  hrx_stream_lane_t* completed =
      hrx_stream_lane_transfer_completed(family, primary);
  if (!completed) {
    return status;
  }
  iree_status_ignore(status);
  *out_lane = completed;
  *out_attaches_lane = true;
  return iree_ok_status();
}

void hrx_stream_lane_attach_locked(hrx_stream_t stream,
                                   hrx_stream_lane_t* lane) {
  lane->owner = stream;
  lane->state = HRX_STREAM_LANE_STATE_ATTACHED;
  iree_atomic_store(&stream->lane, (intptr_t)lane, iree_memory_order_release);
}

void hrx_stream_lane_publish_locked(hrx_stream_lane_t* lane, uint64_t tail) {
  lane->tail = tail;
}

iree_hal_queue_t* hrx_stream_lane_queue_locked(hrx_stream_lane_t* lane) {
  return lane->queue;
}

void hrx_stream_lane_unlock(hrx_stream_lane_t* lane) {
  iree_slim_mutex_unlock(&lane->mutex);
}

static void hrx_stream_lane_offer_locked(hrx_stream_lane_t* lane) {
  hrx_stream_lane_family_t* family = lane->family;
  iree_hal_queue_t* release_queue = NULL;
  lane->owner = NULL;
  lane->tail = 0;
  iree_slim_mutex_lock(&family->mutex);
  if (!family->standby) {
    lane->state = HRX_STREAM_LANE_STATE_STANDBY;
    family->standby = lane;
  } else {
    release_queue = lane->queue;
    lane->queue = NULL;
    lane->state = HRX_STREAM_LANE_STATE_EMPTY;
  }
  iree_slim_mutex_unlock(&family->mutex);
  iree_slim_mutex_unlock(&lane->mutex);
  iree_hal_queue_release(release_queue);
}

void hrx_stream_lane_cancel_reservation_locked(hrx_stream_lane_t* lane) {
  hrx_stream_lane_offer_locked(lane);
}

void hrx_stream_lane_fail_locked(hrx_stream_t stream, hrx_stream_lane_t* lane) {
  iree_atomic_store(&stream->lane, (intptr_t)NULL, iree_memory_order_release);
  iree_hal_queue_t* queue = lane->queue;
  lane->queue = NULL;
  lane->owner = NULL;
  lane->tail = 0;
  lane->state = HRX_STREAM_LANE_STATE_EMPTY;
  iree_slim_mutex_unlock(&lane->mutex);
  iree_hal_queue_release(queue);
}

void hrx_stream_lane_offer_completed(hrx_stream_t stream) {
  hrx_stream_lane_t* lane = hrx_stream_lane_lock_active(stream);
  if (!lane) {
    return;
  }
  if (!iree_status_is_ok(stream->terminal_status)) {
    hrx_stream_lane_fail_locked(stream, lane);
    return;
  }
  iree_atomic_store(&stream->lane, (intptr_t)NULL, iree_memory_order_release);
  hrx_stream_lane_offer_locked(lane);
}

void hrx_stream_lane_destroy_on_failed_observation(hrx_stream_t stream,
                                                   const iree_status_t status) {
  // Pressure scans read the owner's disposition under the lane lock.
  hrx_stream_lane_t* lane = hrx_stream_lane_lock_active(stream);
  if (iree_status_is_ok(stream->terminal_status)) {
    stream->terminal_status = iree_status_clone(status);
  }
  if (lane) {
    hrx_stream_lane_fail_locked(stream, lane);
  }
}
