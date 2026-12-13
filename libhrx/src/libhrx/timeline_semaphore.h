// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef LIBHRX_SRC_LIBHRX_TIMELINE_SEMAPHORE_H_
#define LIBHRX_SRC_LIBHRX_TIMELINE_SEMAPHORE_H_

#include "hrx_runtime.h"
#include "iree/base/api.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Timeline semaphore wrapper. The wrapper must begin at its allocation base:
// final release frees this address after releasing the retained dependencies.
typedef struct hrx_semaphore_s {
  // References to the wrapper, which owns its dependencies once.
  iree_atomic_ref_count_t ref_count;
  // Retained native timeline.
  iree_hal_semaphore_t* hal_semaphore;
  // Retained device keeping the timeline's group and services alive.
  hrx_device_t device;
} hrx_semaphore_s;

// Initializes caller-allocated semaphore storage at its allocation base.
// Final public release consumes the storage with free(). On failure the
// storage remains caller-owned and contains no retained dependencies.
iree_status_t hrx_semaphore_initialize(hrx_device_t device,
                                       uint64_t initial_value,
                                       hrx_semaphore_s* out_semaphore);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LIBHRX_SRC_LIBHRX_TIMELINE_SEMAPHORE_H_
