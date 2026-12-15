// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_QUEUE_BARRIER_H_
#define IREE_HAL_DRIVER_AMD_GPU_QUEUE_BARRIER_H_

#include "iree/hal/command_buffer.h"

#ifdef __cplusplus
extern "C" {
#endif

// AMD queues promote buffer-scoped cache maintenance to whole-cache actions.
// Keep the authored access domains for execution and grid-fetch ordering.
typedef struct iree_hal_amd_gpu_barrier_scopes_t {
  // Accesses covered on the producing side of the dependency.
  iree_hal_access_scope_t source;
  // Accesses covered on the consuming side of the dependency.
  iree_hal_access_scope_t target;
  // Cache scope after promoting host, generic, and ranged system effects.
  iree_hal_barrier_flags_t flags;
} iree_hal_amd_gpu_barrier_scopes_t;

static inline iree_hal_amd_gpu_barrier_scopes_t iree_hal_amd_gpu_barrier_scopes(
    const iree_hal_barrier_t* barrier) {
  iree_hal_amd_gpu_barrier_scopes_t scopes = {
      0, 0, iree_hal_barrier_resolve_cache_flags(barrier)};
  for (iree_host_size_t i = 0; i < barrier->memory_barrier_count; ++i) {
    scopes.source |= barrier->memory_barriers[i].source_scope;
    scopes.target |= barrier->memory_barriers[i].target_scope;
  }
  for (iree_host_size_t i = 0; i < barrier->buffer_barrier_count; ++i) {
    scopes.source |= barrier->buffer_barriers[i].source_scope;
    scopes.target |= barrier->buffer_barriers[i].target_scope;
  }
  const iree_hal_access_scope_t external =
      IREE_HAL_ACCESS_SCOPE_HOST_READ | IREE_HAL_ACCESS_SCOPE_HOST_WRITE |
      IREE_HAL_ACCESS_SCOPE_MEMORY_READ | IREE_HAL_ACCESS_SCOPE_MEMORY_WRITE;
  if ((scopes.source & external) ||
      (barrier->effects.bits &
       IREE_HAL_MEMORY_EFFECT_RANGE_ACQUIRE_FROM_SYSTEM)) {
    scopes.flags |= IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE;
  }
  if ((scopes.target & external) ||
      (barrier->effects.bits &
       IREE_HAL_MEMORY_EFFECT_RANGE_RELEASE_TO_SYSTEM)) {
    scopes.flags |= IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE;
  }
  return scopes;
}

// A newly visible grid must be fetched after this dependency. Shader-only
// dependencies between launches leave already published grids available.
static inline bool iree_hal_amd_gpu_barrier_orders_grids(
    iree_hal_execution_stage_t target_stage,
    iree_hal_amd_gpu_barrier_scopes_t scopes) {
  return (target_stage & IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS) ||
         (scopes.target & (IREE_HAL_ACCESS_SCOPE_INDIRECT_COMMAND_READ |
                           IREE_HAL_ACCESS_SCOPE_MEMORY_READ)) ||
         (scopes.flags & IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE);
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVER_AMD_GPU_QUEUE_BARRIER_H_
