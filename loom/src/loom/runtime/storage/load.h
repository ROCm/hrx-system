// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_STORAGE_LOAD_H_
#define LOOM_RUNTIME_STORAGE_LOAD_H_

#include "loom/runtime/storage/virtual_pool.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_runtime_native_batch_t loom_runtime_native_batch_t;
typedef struct loom_runtime_native_acquisition_t
    loom_runtime_native_acquisition_t;

// State of one cold storage acquisition. Set the nonblocking wake callback
// before submission. The load, its owners and the output slots remain at
// stable addresses until all accepted work retires.
typedef struct loom_runtime_storage_load_t {
  // Consumer of asynchronous native completion.
  loom_runtime_wake_callback_t observer;
  // Pre-resolved fixed roots borrowed from their plans until capture.
  const loom_runtime_native_batch_t* bindings;
  // Shared resource check borrowed by the pending device placement.
  loom_runtime_memory_registration_t registration;
  // Assigned device ranges, held through admission and mapping.
  loom_runtime_storage_acquisition_t* placement;
  // Independently funded fixed roots, held through native publication.
  loom_runtime_native_acquisition_t* native;
} loom_runtime_storage_load_t;

static inline bool loom_runtime_storage_load_is_pending(
    const loom_runtime_storage_load_t* load) {
  return load->placement || load->native;
}

// Admits the fixed bindings and any ordinary roots captured with them.
// Elastic reservations retain their existing activation policy.
iree_status_t loom_runtime_storage_load_acquire_fixed(
    loom_runtime_storage_load_t* load,
    const loom_runtime_allocation_group_t* group,
    iree_allocator_t host_allocator);

// Advances accepted work on the owner and returns true when idle. An error
// in |status| stops further submission. Storage failure takes precedence
// over CANCELLED. The owner retains the joined status across wakes and
// checks it before recording or retiring the roots.
bool loom_runtime_storage_load_advance(loom_runtime_storage_load_t* load,
                                       iree_status_t* status);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_STORAGE_LOAD_H_
