// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef LIBHRX_SRC_LIBHRX_STREAM_LANE_H_
#define LIBHRX_SRC_LIBHRX_STREAM_LANE_H_

#include "hrx_device.h"
#include "iree/base/api.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

struct hrx_stream_s;
struct hrx_queue_s;

typedef enum hrx_stream_lane_state_e {
  // Shell has no native queue or owner.
  HRX_STREAM_LANE_STATE_EMPTY = 0,
  // Shell owns the family's one completed reusable queue.
  HRX_STREAM_LANE_STATE_STANDBY,
  // Shell and queue are reserved by one admission transaction.
  HRX_STREAM_LANE_STATE_RESERVED,
  // Shell and queue are reserved by the canonical tail of |owner|.
  HRX_STREAM_LANE_STATE_ATTACHED,
} hrx_stream_lane_state_t;

typedef struct hrx_stream_lane_family_s hrx_stream_lane_family_t;
typedef struct hrx_stream_lane_s hrx_stream_lane_t;

// Stable device-owned shell for one lazily acquired exact queue. Shells remain
// addressable until device teardown so an atomic stream pointer can be checked
// safely after another thread has detached or transferred the queue.
struct hrx_stream_lane_s {
  // Serializes the queue, owner, tail, and state below.
  iree_slim_mutex_t mutex;
  // Immutable next shell in this family's published list.
  hrx_stream_lane_t* next;
  // Immutable family policy owning this shell.
  hrx_stream_lane_family_t* family;
  // Exact native queue owned while non-NULL.
  iree_hal_queue_t* queue;
  // Borrowed stream whose canonical tail reserves |queue|.
  struct hrx_stream_s* owner;
  // Last canonical stream point retaining this lane reservation.
  uint64_t tail;
  // Current ownership state, protected by |mutex|.
  hrx_stream_lane_state_t state;
  // True when storage is part of the device queue allocation.
  bool embedded;
};

// Per-family policy and bounded stable-shell inventory.
struct hrx_stream_lane_family_s {
  // Protects shell-list publication, shell accounting, and |standby|.
  iree_slim_mutex_t mutex;
  // Immutable native queue family borrowed from the device.
  const iree_hal_queue_family_t* queue_family;
  // Queue-family memory scope used for atomic target qualification.
  iree_hal_memory_scope_t queue_memory_scope;
  // Published stable shells, with immutable links after publication.
  hrx_stream_lane_t* shells;
  // The family's only queue-bearing completed shell, or NULL.
  hrx_stream_lane_t* standby;
  // Number of published shells in |shells|.
  uint32_t shell_count;
  // Maximum simultaneous dynamically acquired lanes for this family.
  uint32_t shell_limit;
  // True when this family can structurally acquire an independent wait lane.
  bool supports_independent_wait;
};

// Returns whether |spec| can structurally supply an independent wait lane.
bool hrx_stream_lane_family_supports_independent_wait(
    const iree_hal_queue_family_spec_t* spec);

// Initializes one family policy and its optional coallocated first shell.
iree_status_t hrx_stream_lane_family_initialize(
    hrx_device_t device, const iree_hal_queue_family_t* queue_family,
    hrx_stream_lane_t* embedded_shell, hrx_stream_lane_family_t* out_family);

// Releases standby queues, lazy shells, and synchronization state.
void hrx_stream_lane_family_deinitialize(hrx_stream_lane_family_t* family);

// Returns the policy corresponding to |queue_family|.
hrx_stream_lane_family_t* hrx_stream_lane_family_lookup(
    hrx_device_t device, const iree_hal_queue_family_t* queue_family);

// Returns whether an exact primary queue can use a distinct matching lane.
bool hrx_stream_lane_queue_supports_independent_wait(struct hrx_queue_s* queue);

// Loads and locks the stream's attached lane. Returns NULL when there is no
// current reciprocal owner association; stale loads are consumed internally.
hrx_stream_lane_t* hrx_stream_lane_lock_active(struct hrx_stream_s* stream);

// Locks the active lane or reserves a detached exact-compatible lane for one
// wait transaction. |out_attaches_lane| is true only for a new reservation.
iree_status_t hrx_stream_lane_lock_for_wait(struct hrx_stream_s* stream,
                                            hrx_stream_lane_t** out_lane,
                                            bool* out_attaches_lane);

// Attaches a reserved locked lane to |stream| after queue acceptance.
void hrx_stream_lane_attach_locked(struct hrx_stream_s* stream,
                                   hrx_stream_lane_t* lane);

// Records one accepted canonical tail retaining a locked attached lane.
void hrx_stream_lane_publish_locked(hrx_stream_lane_t* lane, uint64_t tail);

// Returns the native exact queue from a locked lane.
iree_hal_queue_t* hrx_stream_lane_queue_locked(hrx_stream_lane_t* lane);

// Unlocks an active or reserved lane after its transaction is complete.
void hrx_stream_lane_unlock(hrx_stream_lane_t* lane);

// Cancels and unlocks a new reservation after no queue operation was accepted.
void hrx_stream_lane_cancel_reservation_locked(hrx_stream_lane_t* lane);

// Detaches a locked lane after ambiguous or terminal execution failure and
// releases its exact queue outside the shell lock.
void hrx_stream_lane_fail_locked(struct hrx_stream_s* stream,
                                 hrx_stream_lane_t* lane);

// Detaches a lane whose canonical tail was observed complete. A terminal
// stream discards the queue. A healthy one offers it to the standby slot.
void hrx_stream_lane_offer_completed(struct hrx_stream_s* stream);

// Records a canonical observation failure, then detaches and destroys the
// selected lane. The failed canonical timeline makes the stream terminal even
// when no lane is attached.
void hrx_stream_lane_destroy_on_failed_observation(struct hrx_stream_s* stream,
                                                   const iree_status_t status);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LIBHRX_SRC_LIBHRX_STREAM_LANE_H_
