// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/aql/materialize.h"

iree_hal_amd_gpu_aql_packet_t iree_hal_amd_gpu_aql_materialize_packet(
    uint64_t kernel_object, uint64_t arguments, uint32_t header) {
  const iree_hal_amd_gpu_aql_dispatch_t dispatch = {
      .header = header | IREE_HAL_AMD_GPU_AQL_HEADER_DISPATCH | (1u << 16),
      .workgroup_size = {1024, 1, 1},
      .grid_size = {1024, 1, 1},
      .kernel_object = kernel_object,
      .kernarg_address = arguments,
  };
  return iree_hal_amd_gpu_aql_packet_dispatch(&dispatch);
}
