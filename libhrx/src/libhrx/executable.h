// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef LIBHRX_SRC_LIBHRX_EXECUTABLE_H_
#define LIBHRX_SRC_LIBHRX_EXECUTABLE_H_

#include "hrx_runtime.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// HRX owner for one loaded executable and its immutable metadata snapshot.
typedef struct hrx_executable_s {
  // Retainable resource prefix used by graph ownership sets.
  iree_hal_resource_t resource;
  // Retained HAL executable containing the native functions.
  iree_hal_executable_t* hal_executable;
  // Retained device that owns the HAL executable.
  hrx_device_t device;
  // Number of snapshotted exports.
  iree_host_size_t export_count;
  // Export metadata stored in the same allocation as this owner.
  hrx_executable_export_info_t* exports;
} hrx_executable_s;

// Consumes |hal_executable| on both success and failure and returns one HRX
// owner containing the immutable executable metadata snapshot.
iree_status_t hrx_executable_create_from_hal(
    hrx_device_t device, iree_hal_executable_t* hal_executable,
    hrx_executable_t* out_executable);

// Dispatches one HRX-owned export through an exact native queue. Executable
// identity remains private to libhrx while the caller owns queue, semaphore,
// argument, and buffer adaptation.
iree_status_t hrx_executable_queue_dispatch(
    iree_hal_queue_t* queue, iree_hal_semaphore_list_t wait_semaphores,
    iree_hal_semaphore_list_t signal_semaphores, hrx_executable_t executable,
    uint32_t export_ordinal, iree_hal_dispatch_config_t config,
    iree_const_byte_span_t constants, iree_hal_buffer_ref_list_t bindings,
    const iree_hal_queue_barriers_t* barriers, iree_hal_dispatch_flags_t flags);

// Records one HRX-owned export into an already-begun native command buffer.
iree_status_t hrx_executable_command_buffer_dispatch(
    iree_hal_command_buffer_t* command_buffer, hrx_executable_t executable,
    uint32_t export_ordinal, iree_hal_dispatch_config_t config,
    iree_const_byte_span_t constants, iree_hal_buffer_ref_list_t bindings,
    iree_hal_dispatch_flags_t flags);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LIBHRX_SRC_LIBHRX_EXECUTABLE_H_
