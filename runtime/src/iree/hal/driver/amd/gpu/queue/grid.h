// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_QUEUE_GRID_H_
#define IREE_HAL_DRIVER_AMD_GPU_QUEUE_GRID_H_

#include "iree/hal/driver/amd/gpu/kernarg.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Device-time geometry publication. The target body is complete but its header
// remains INVALID until this invocation writes the grids and hidden counts.
// Every target access is a store. Fixed launch facts come from the arguments.
typedef struct iree_hal_amd_gpu_aql_indirect_arguments_t {
  // GPU address of the exclusively reserved target packet.
  uint64_t packet;
  // GPU address of three execution-time uint32_t workgroup counts.
  uint64_t counts;
  // GPU address of the target's runtime-owned native arguments, or zero when
  // every count offset is absent.
  uint64_t arguments;
  // GPU address of the queue-owned cooperative grid state, or zero for an
  // ordinary indirect dispatch.
  uint64_t grid_sync;
  // Complete admitted dispatch header/setup DWORD, published last.
  uint32_t header;
  // Full workgroup size in X/Y/Z, copied from the admitted launch.
  uint32_t workgroup_size[3];
  // Hidden count byte offsets. UINT32_MAX means absent. A nonzero high
  // halfword otherwise gives the exclusive end of a halfword table whose
  // start is in the low halfword, relative to the private argument base.
  uint32_t count_destinations[3];
  // Initialized ABI padding, ignored by the shader.
  uint32_t reserved;
} iree_hal_amd_gpu_aql_indirect_arguments_t;
static_assert(sizeof(iree_hal_amd_gpu_aql_indirect_arguments_t) == 64,
              "indirect kernargs match the compiled ABI");

// One target in an ordered batch. The only user address is a read-only
// 12-byte row. Both destinations are relative to invocation-private roots.
typedef struct iree_hal_amd_gpu_pm4_grid_row_t {
  // Native address of the public XYZ workgroup counts.
  uint64_t counts;
  // Byte offset of private native kernargs, ignored when grid is empty.
  uint32_t argument_offset;
  // Byte offset of a shader-readable packet, or UINT32_MAX when absent.
  uint32_t packet_offset;
  // Hidden XYZ field locations, empty for caller-owned arguments.
  iree_hal_amd_gpu_kernarg_grid_t grid;
} iree_hal_amd_gpu_pm4_grid_row_t;
static_assert(sizeof(iree_hal_amd_gpu_pm4_grid_row_t) == 24,
              "grid rows must match the resident kernel");

// A dispatch on the resident writer prepares one row per workgroup.
typedef struct iree_hal_amd_gpu_pm4_grid_arguments_t {
  // First contiguous target row in this batch.
  uint64_t rows;
  // Base of private native kernargs for all targets.
  uint64_t arguments;
  // Base of private packet storage, possibly a separate retirement pool.
  uint64_t packets;
} iree_hal_amd_gpu_pm4_grid_arguments_t;
static_assert(sizeof(iree_hal_amd_gpu_pm4_grid_arguments_t) == 24,
              "grid kernargs must match the resident kernel");

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_AMD_GPU_QUEUE_GRID_H_
