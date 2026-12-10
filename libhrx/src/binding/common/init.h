// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LIBHRX_SRC_BINDING_COMMON_INIT_H_
#define LIBHRX_SRC_BINDING_COMMON_INIT_H_

#include "libhrx/src/libhrx/runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct iree_hal_streaming_context_t iree_hal_streaming_context_t;

// Selects and orders physical devices before any device is activated. Entries
// may be reordered or removed in place; their opaque IDs and borrowed strings
// remain unchanged. An empty result is a valid selection. The callback and its
// context are borrowed only for initialization and are never retained.
typedef struct iree_hal_streaming_device_selector_t {
  // Caller-owned selection policy, or NULL when no context is required.
  void* self;
  // Optional cold-path selector. The input excludes aggregate pseudo-devices.
  iree_status_t (*select)(void* self, iree_string_view_t driver_name,
                          iree_allocator_t host_allocator,
                          iree_host_size_t* device_count,
                          iree_hal_device_info_t* device_infos);
} iree_hal_streaming_device_selector_t;

// GPU selection inputs consumed before publishing a sealed device group.
typedef struct iree_hal_streaming_device_group_options_t {
  // Immutable creation extension chain and provider data borrowed until the
  // group and its dependent resources have been released.
  const iree_hal_device_create_params_extension_t* device_extensions;
  // Frontend-owned device selection; zero preserves the driver's order.
  iree_hal_streaming_device_selector_t device_selector;
} iree_hal_streaming_device_group_options_t;

// Construction policy supplied by the compatibility frontend.
typedef struct iree_hal_streaming_init_options_t {
  // Runtime service configuration, including this frontend's event sink.
  hrx_runtime_options_t runtime;
  // Selected GPU devices and borrowed creation extensions.
  iree_hal_streaming_device_group_options_t devices;
} iree_hal_streaming_init_options_t;

// Initializes global state.
// Synchronization: none (one-time initialization).
iree_status_t iree_hal_streaming_init_global(
    const iree_hal_streaming_init_options_t* options,
    iree_allocator_t host_allocator);

// Cleans up global state and releases all resources. The owning frontend must
// first invalidate caller-visible handles and release every non-registry
// context reference. Cleanup then synchronizes and releases the registry's
// context references before releasing their device entries and HRX group.
// Synchronization: all contexts (synchronizes all active contexts).
void iree_hal_streaming_cleanup_global(void);

// Global context list management.
// Synchronization: none (thread-safe internal locking).
void iree_hal_streaming_register_context(iree_hal_streaming_context_t* context);
void iree_hal_streaming_unregister_context(
    iree_hal_streaming_context_t* context);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LIBHRX_SRC_BINDING_COMMON_INIT_H_
