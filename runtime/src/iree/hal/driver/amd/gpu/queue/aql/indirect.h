// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_QUEUE_AQL_INDIRECT_H_
#define IREE_HAL_DRIVER_AMD_GPU_QUEUE_AQL_INDIRECT_H_

#include "iree/hal/driver/amd/gpu/queue/aql/dispatch.h"
#include "iree/hal/driver/amd/gpu/queue/grid.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Encodes the runtime-owned XYZ destinations, or UINT32_MAX for each
// absent or caller-owned field.
void iree_hal_amd_gpu_aql_indirect_count_destinations(
    const iree_hal_amd_gpu_kernarg_layout_t* layout,
    iree_hal_dispatch_flags_t flags, uint32_t out_destinations[3]);

// Captures fixed launch facts without inspecting any packet or user bytes.
// Caller-owned indirect arguments are never modified.
void iree_hal_amd_gpu_aql_indirect_prepare(
    const iree_hal_amd_gpu_kernarg_layout_t* layout,
    const iree_hal_amd_gpu_dispatch_geometry_t* geometry,
    iree_hal_dispatch_flags_t flags, uint64_t packet, uint64_t counts,
    uint64_t arguments, uint64_t grid_sync, uint32_t header,
    iree_hal_amd_gpu_aql_indirect_arguments_t* out_arguments);

// Ordered one-workitem producer. Both its argument bytes and the INVALID
// target's body must be complete before this packet's header is published.
iree_hal_amd_gpu_aql_packet_t iree_hal_amd_gpu_aql_indirect_packet(
    uint64_t kernel_object, uint64_t arguments);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_AMD_GPU_QUEUE_AQL_INDIRECT_H_
