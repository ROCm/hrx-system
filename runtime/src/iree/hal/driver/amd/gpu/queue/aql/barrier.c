// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/aql/barrier.h"

uint32_t iree_hal_amd_gpu_aql_barrier_encode(
    iree_hal_execution_stage_t source_stage,
    iree_hal_amd_gpu_barrier_scopes_t scopes) {
  const uint32_t acquire =
      (scopes.flags & IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE)
          ? IREE_HAL_AMD_GPU_AQL_HEADER_ACQUIRE_SYSTEM
      : scopes.target ? IREE_HAL_AMD_GPU_AQL_HEADER_ACQUIRE_AGENT
                      : 0;
  const uint32_t release =
      (scopes.flags & IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE)
          ? IREE_HAL_AMD_GPU_AQL_HEADER_RELEASE_SYSTEM
      : scopes.source ? IREE_HAL_AMD_GPU_AQL_HEADER_RELEASE_AGENT
                      : 0;
  const uint32_t ordered =
      ((source_stage & ~IREE_HAL_EXECUTION_STAGE_HOST) || acquire || release)
          ? IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED
          : 0;
  return ordered | acquire | release;
}

uint32_t iree_hal_amd_gpu_aql_barrier_prepare(
    const iree_hal_barrier_list_t* barriers) {
  if (!barriers) {
    return IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED |
           IREE_HAL_AMD_GPU_AQL_HEADER_ACQUIRE_SYSTEM |
           IREE_HAL_AMD_GPU_AQL_HEADER_RELEASE_SYSTEM;
  }
  uint32_t header = 0;
  for (iree_host_size_t i = 0; i < barriers->count; ++i) {
    const iree_hal_barrier_t* barrier = &barriers->values[i];
    header = iree_hal_amd_gpu_aql_barrier_join(
        header, iree_hal_amd_gpu_aql_barrier_encode(
                    barrier->source_stage_mask,
                    iree_hal_amd_gpu_barrier_scopes(barrier)));
  }
  return header;
}

uint32_t iree_hal_amd_gpu_aql_barrier_join(uint32_t a, uint32_t b) {
  return ((a | b) & IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED) |
         iree_max(a & (3u << 9), b & (3u << 9)) |
         iree_max(a & (3u << 11), b & (3u << 11));
}

void iree_hal_amd_gpu_aql_barrier_control(
    iree_hal_atomic_flags_t flags, iree_hal_execution_stage_t source_stage,
    iree_hal_execution_stage_t target_stage, uint32_t* before,
    uint32_t* after) {
  const uint32_t scope = flags & IREE_HAL_ATOMIC_FLAG_SYSTEM_SCOPE ? 2 : 1;
  const uint32_t source =
      ((source_stage & ~IREE_HAL_EXECUTION_STAGE_HOST)
           ? IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED
           : 0) |
      ((flags & IREE_HAL_ATOMIC_FLAG_RELEASE) ? scope << 11 : 0);
  const uint32_t target =
      ((target_stage & ~IREE_HAL_EXECUTION_STAGE_HOST)
           ? IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED
           : 0) |
      ((flags & IREE_HAL_ATOMIC_FLAG_ACQUIRE) ? scope << 9 : 0);
  *before = iree_hal_amd_gpu_aql_barrier_join(*before, source);
  *after = iree_hal_amd_gpu_aql_barrier_join(*after, target);
}
