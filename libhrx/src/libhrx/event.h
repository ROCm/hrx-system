// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef LIBHRX_SRC_LIBHRX_EVENT_H_
#define LIBHRX_SRC_LIBHRX_EVENT_H_

#include "event_timestamp.h"
#include "hrx_runtime.h"
#include "iree/base/threading/mutex.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// One immutable snapshot of an accepted event record. A nonempty snapshot owns
// its semaphore, recording device, and optional timestamp slot. The timestamp
// slot is retired against this same semaphore/value pair when the snapshot is
// released.
typedef struct hrx_event_point_t {
  // Retained native timeline, or NULL before the first submitted record.
  iree_hal_semaphore_t* semaphore;
  // Accepted value on |semaphore|; zero denotes an already-complete point.
  uint64_t value;
  // Retained device that owns the timeline and timestamp storage.
  hrx_device_t device;
  // Retained tick storage for a timed record, or NULL for an untimed record.
  hrx_event_timestamp_slot_t* timestamp_slot;
  // Clock identity borrowed from |device| while |timestamp_slot| is retained.
  const iree_hal_queue_family_t* timestamp_family;
  // True when waiting for this point requires independent queue progress.
  bool requires_independent_lane;
} hrx_event_point_t;

typedef struct hrx_event_s {
  // Public references to this event and its retained completion point.
  iree_atomic_ref_count_t ref_count;
  // Serializes replacement and snapshots of |point| and |generation|.
  iree_slim_mutex_t mutex;
  // Creation options, including whether queue timing is enabled.
  hrx_event_flags_t flags;
  // Last accepted record, retained independently of its recording stream.
  hrx_event_point_t point;
  // Monotonic accepted-record generation used by frontend capture sidecars.
  uint64_t generation;
  // Retained creation device used while no submitted point names another.
  hrx_device_t device;
} hrx_event_s;

// Copies and retains the currently accepted point and generation atomically.
void hrx_event_snapshot(hrx_event_t event, hrx_event_point_t* out_point,
                        uint64_t* out_generation);

// Releases every reference in |point| and clears it.
void hrx_event_point_release(hrx_event_point_t* point);

// Returns the current accepted-record generation.
uint64_t hrx_event_generation(hrx_event_t event);

// Records the stream point, including any caller-owned queue isolation.
// |out_generation| receives the accepted generation even on flush failure,
// or zero when the preceding record is unchanged.
iree_status_t hrx_event_record_stream(hrx_event_t event, hrx_stream_t stream,
                                      bool isolated, uint64_t* out_generation);

// Records a graph block's first signal as the event point, with timing when
// supported. The caller has checked that the recording and event share a
// device. Rejection preserves the preceding point and returns generation 0.
iree_status_t hrx_event_record_native(hrx_event_t event,
                                      iree_hal_queue_t* queue,
                                      iree_hal_semaphore_list_t waits,
                                      iree_hal_semaphore_list_t signals,
                                      bool requires_independent_lane,
                                      uint64_t* out_generation);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LIBHRX_SRC_LIBHRX_EVENT_H_
