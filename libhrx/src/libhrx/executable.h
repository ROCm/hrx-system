// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef LIBHRX_SRC_LIBHRX_EXECUTABLE_H_
#define LIBHRX_SRC_LIBHRX_EXECUTABLE_H_

#include "hrx_runtime.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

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

// Queries exact native residency without exposing HAL executable identity.
iree_status_t hrx_executable_query_dispatch_concurrency(
    iree_hal_queue_t* queue, hrx_executable_t executable,
    uint32_t export_ordinal,
    iree_hal_queue_dispatch_concurrency_params_t params,
    iree_hal_queue_dispatch_concurrency_flags_t flags,
    iree_hal_queue_dispatch_concurrency_t* out_concurrency);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LIBHRX_SRC_LIBHRX_EXECUTABLE_H_
