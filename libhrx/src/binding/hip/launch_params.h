// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef HRX_BINDING_HIP_LAUNCH_PARAMS_H_
#define HRX_BINDING_HIP_LAUNCH_PARAMS_H_

#include "api.h"
#include "common/device.h"
#include "common/module.h"
#include "common/stream.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

hipError_t iree_hip_parse_launch_extra(void** extra, void** out_buffer,
                                       size_t* out_buffer_size);

hipError_t iree_hip_parse_launch_attributes(
    const hipLaunchAttribute* attributes, unsigned int attribute_count,
    bool* out_cooperative);

hipError_t iree_hip_validate_launch_configuration(
    iree_hal_streaming_device_t* device, iree_hal_streaming_symbol_t* symbol,
    unsigned int grid_dim_x, unsigned int grid_dim_y, unsigned int grid_dim_z,
    unsigned int block_dim_x, unsigned int block_dim_y,
    unsigned int block_dim_z, size_t shared_memory_bytes);

// Validates the launch geometry and describes borrowed HIP arguments in
// |params|. The caller initializes the geometry and launch flags and leaves
// the argument fields zeroed. Extended launches pass the requested block
// dimensions when they may exceed the effective block in |params|.
hipError_t iree_hip_prepare_kernel_launch(
    iree_hal_streaming_device_t* device, iree_hal_streaming_symbol_t* symbol,
    const uint32_t validation_block_dim[3], void** kernel_params, void** extra,
    iree_hal_streaming_dispatch_params_t* params);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // HRX_BINDING_HIP_LAUNCH_PARAMS_H_
