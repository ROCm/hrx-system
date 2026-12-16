// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/aql/indirect.h"

void iree_hal_amd_gpu_aql_indirect_count_destinations(
    const iree_hal_amd_gpu_kernarg_layout_t* layout,
    iree_hal_dispatch_flags_t flags, uint32_t out_destinations[3]) {
  const iree_hal_amd_gpu_kernarg_grid_t grid =
      iree_hal_dispatch_uses_indirect_arguments(flags)
          ? (iree_hal_amd_gpu_kernarg_grid_t){0}
          : layout->grid;
  if (!grid.end) {
    for (uint32_t axis = 0; axis < 3; ++axis) {
      out_destinations[axis] = (uint32_t)grid.axes[axis] - 1;
    }
    return;
  }
  for (uint32_t axis = 0; axis < 3; ++axis) {
    const uint32_t end = axis == 2 ? grid.end : grid.axes[axis + 1];
    out_destinations[axis] =
        grid.axes[axis] == end ? UINT32_MAX : (end << 16) | grid.axes[axis];
  }
}

void iree_hal_amd_gpu_aql_indirect_prepare(
    const iree_hal_amd_gpu_kernarg_layout_t* layout,
    const iree_hal_amd_gpu_dispatch_geometry_t* geometry,
    iree_hal_dispatch_flags_t flags, uint64_t packet, uint64_t counts,
    uint64_t arguments, uint64_t grid_sync, uint32_t header,
    iree_hal_amd_gpu_aql_indirect_arguments_t* out_arguments) {
  *out_arguments = (iree_hal_amd_gpu_aql_indirect_arguments_t){
      .packet = packet,
      .counts = counts,
      .arguments = arguments,
      .grid_sync = grid_sync,
      .header = header,
      .workgroup_size = {geometry->workgroup_size[0],
                         geometry->workgroup_size[1],
                         geometry->workgroup_size[2]},
  };
  iree_hal_amd_gpu_aql_indirect_count_destinations(
      layout, flags, out_arguments->count_destinations);
}

iree_hal_amd_gpu_aql_packet_t iree_hal_amd_gpu_aql_indirect_packet(
    uint64_t kernel_object, uint64_t arguments) {
  const iree_hal_amd_gpu_aql_dispatch_t dispatch = {
      .header = IREE_HAL_AMD_GPU_AQL_HEADER_DISPATCH |
                IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED |
                IREE_HAL_AMD_GPU_AQL_HEADER_ACQUIRE_SYSTEM | (1u << 16),
      .workgroup_size = {1, 1, 1},
      .grid_size = {1, 1, 1},
      .kernel_object = kernel_object,
      .kernarg_address = arguments,
  };
  return iree_hal_amd_gpu_aql_packet_dispatch(&dispatch);
}
