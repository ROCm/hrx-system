// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_PROGRAM_STORAGE_H_
#define LOOM_RUNTIME_PROGRAM_STORAGE_H_

#include "iree/hal/vm/types.h"
#include "iree/vm/buffer.h"
#include "iree/vm/module.h"
#include "loom/runtime/execution/execution.h"
#include "loom/runtime/execution/retirement.h"
#include "loom/runtime/storage/virtual_pool.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_runtime_preparation_t loom_runtime_preparation_t;
typedef struct loom_runtime_pool_t loom_runtime_pool_t;
typedef struct loom_runtime_device_t loom_runtime_device_t;
typedef struct loom_runtime_native_batch_t loom_runtime_native_batch_t;
typedef struct loom_runtime_native_acquisition_t
    loom_runtime_native_acquisition_t;

// Stable source-owned roots, independent of the service's protocol buffers.
// The service retires source consumers and these references before joining the
// retirement scope passed to initialize. The table survives that join.
typedef struct loom_runtime_storage_t {
  // Number of initialized table entries in cold declaration order.
  iree_host_size_t count;
  // Owned tracked roots; release clears entries without freeing the table.
  iree_hal_buffer_t** buffers;
} loom_runtime_storage_t;

// Cold owner state. Initialize with the load's nonblocking notification
// before calling storage_initialize and keep at a stable address until idle.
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

// Acquires the protocol and declared roots. NULL preparation supplies no
// declarations. A pending load borrows the device, pool, retirement, and
// output slots. Advance through completion before using or retiring roots.
// Partial ownership follows the normal release, join, deinitialize order.
iree_status_t loom_runtime_storage_initialize(
    const loom_runtime_preparation_t* preparation,
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    loom_runtime_retirement_t* retirement, loom_runtime_storage_batch_t batch,
    loom_runtime_storage_load_t* load, iree_allocator_t host_allocator,
    loom_runtime_storage_t* out_storage);

// Progresses on owner wakes. Cancellation relinquishes unspent credit and
// joins accepted work without waiting on another model's execution.
iree_status_t loom_runtime_storage_load_advance(
    loom_runtime_storage_load_t* load, bool cancel);

// Allocates replacements ordered on a running execution timeline. The batch
// contains no private mappings. Accepted views are owned by their targets.
iree_status_t loom_runtime_storage_allocate_fixed(
    loom_runtime_execution_t* execution, iree_hal_pool_t* pool,
    loom_runtime_retirement_t* retirement, loom_runtime_storage_batch_t batch,
    iree_allocator_t host_allocator);

// Drops owned roots before the caller joins final native retirement. Accepts
// partial initialization and repeated release.
void loom_runtime_storage_release(loom_runtime_storage_t* storage);

// Frees the stable table after source consumers and tracked roots retire.
void loom_runtime_storage_deinitialize(loom_runtime_storage_t* storage,
                                       iree_allocator_t host_allocator);

typedef struct loom_runtime_storage_module_options_t {
  // Released service modules declare owning HAL arguments. Both conventions
  // use the same synchronous operations and preserve queue ownership.
  bool owned_hal_arguments;
  // Execution owner for ordered device copies and fills.
  loom_runtime_execution_t* execution;
  // Stable model-owned roots; the table and its references outlive the module.
  struct {
    // Number of declared roots.
    iree_host_size_t count;
    // Borrowed roots in cold declaration order.
    iree_hal_buffer_t* const* values;
  } buffers;
  // Host feedback is readable only during successful source collection.
  struct {
    // Number of declared destinations.
    iree_host_size_t count;
    // Borrowed read-only views, outliving the module and all accepted writes.
    iree_vm_buffer_t* const* values;
  } feedback;
} loom_runtime_storage_module_options_t;

// Creates the source "storage" capability:
//   buffer(i32 ordinal) -> ref<hal.buffer>
//   copy(ptr<hal.buffer> source, i64 source_offset, ptr<hal.buffer> target,
//        i64 target_offset, i64 length) -> i64 work
//   fill(ptr<hal.buffer> target, i64 offset, i64 length, i32 pattern)
//       -> i64 work
//   completed(i32 slot) -> buffer
// Buffer results transfer an owner; transfer arguments borrow handles while
// accepted queue work retains the buffers independently through completion.
// Device operations are available only inside the owner's submission scope;
// completed is available only after successful feedback readiness. Roots remain
// stable between bounded executions. Resource allocation and range ownership
// belong to the hosting service, not to this submission capability.
iree_status_t loom_runtime_storage_module_create(
    const iree_hal_vm_types_t* hal_types, const iree_vm_ref_types_t* vm_types,
    loom_runtime_storage_module_options_t options,
    iree_allocator_t host_allocator, iree_vm_module_t** out_module);

typedef enum loom_runtime_storage_access_e {
  LOOM_RUNTIME_STORAGE_ACCESS_NONE = 0,
  LOOM_RUNTIME_STORAGE_ACCESS_SUBMIT,
  LOOM_RUNTIME_STORAGE_ACCESS_COLLECT,
} loom_runtime_storage_access_t;

// The serialized owner brackets one synchronous source invocation. Collection
// follows successful device and feedback readiness; NONE revokes the scope.
void loom_runtime_storage_module_set_access(
    iree_vm_module_t* module, loom_runtime_storage_access_t access);

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // LOOM_RUNTIME_PROGRAM_STORAGE_H_
