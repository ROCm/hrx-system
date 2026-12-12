// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_STREAMING_VIRTUAL_BUFFER_H_
#define IREE_HAL_STREAMING_VIRTUAL_BUFFER_H_

#include "hrx_runtime.h"
#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// HIP/graph compatibility policy: all families of selected devices participate.
// Devices share one sealed group; arrays are borrowed only for construction.
// Host access describes virtual views, independently of backing placement.
typedef struct iree_hal_streaming_virtual_buffer_scope_t {
  // Nonzero number of distinct participating devices.
  size_t device_count;
  // Participating devices; the buffer retains their complete sealed group.
  const hrx_device_t* devices;
  // Required public host mapping access, or NONE for execution-only addresses.
  hrx_memory_access_t host_access;
} iree_hal_streaming_virtual_buffer_scope_t;

// These construction calls select metadata only; no physical payload is
// acquired. The caller owns the exact source pools and keeps them live through
// every buffer and mapping that borrows them.
iree_status_t iree_hal_streaming_virtual_buffer_query_capabilities(
    iree_hal_streaming_virtual_buffer_scope_t scope,
    hrx_virtual_buffer_sources_t sources,
    hrx_virtual_buffer_capabilities_t* out_capabilities);
iree_status_t iree_hal_streaming_virtual_buffer_create(
    iree_hal_streaming_virtual_buffer_scope_t scope,
    hrx_virtual_buffer_sources_t sources,
    const hrx_virtual_buffer_options_t* options, hrx_buffer_t* out_buffer);

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // IREE_HAL_STREAMING_VIRTUAL_BUFFER_H_
