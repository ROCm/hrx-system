// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef LIBHRX_SRC_LIBHRX_DISPATCH_H_
#define LIBHRX_SRC_LIBHRX_DISPATCH_H_

#include "command_recording.h"
#include "hrx_runtime.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { HRX_DISPATCH_INLINE_BINDING_COUNT = 16 };

// Call-scoped validated dispatch and translated native binding storage.
typedef struct hrx_dispatch_storage_t {
  // Queue-qualified command and immutable argument views.
  hrx_command_dispatch_extended_t command;
  // Common-case native binding references.
  iree_hal_buffer_ref_t inline_bindings[HRX_DISPATCH_INLINE_BINDING_COUNT];
  // Overflow native binding references, or NULL when using inline storage.
  iree_hal_buffer_ref_t* heap_bindings;
} hrx_dispatch_storage_t;

// Validates one dispatch completely against |queue| and translates its binding
// views before any stream or queue work can be accepted. Argument bytes and HRX
// handles remain borrowed through deinitialization.
iree_status_t hrx_dispatch_storage_initialize(
    hrx_queue_t queue, hrx_executable_t executable, uint32_t export_ordinal,
    const hrx_dispatch_config_t* config, const void* constants,
    size_t constants_size, const hrx_buffer_ref_t* bindings,
    size_t binding_count, uint32_t flags, hrx_dispatch_storage_t* out_storage);

// Releases call-scoped overflow storage.
void hrx_dispatch_storage_deinitialize(hrx_dispatch_storage_t* storage);

// Records one prepared dispatch into |command_buffer|.
iree_status_t hrx_dispatch_storage_record(
    iree_hal_command_buffer_t* command_buffer,
    const hrx_dispatch_storage_t* storage);

// Submits one prepared dispatch directly to |queue|.
iree_status_t hrx_dispatch_storage_submit(
    iree_hal_queue_t* queue, iree_hal_semaphore_list_t wait_semaphores,
    iree_hal_semaphore_list_t signal_semaphores,
    const hrx_dispatch_storage_t* storage,
    const iree_hal_queue_barriers_t* barriers);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LIBHRX_SRC_LIBHRX_DISPATCH_H_
