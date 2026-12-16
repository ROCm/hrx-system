// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_SRC_GPU_UMD_WDDM_MEMORY_PROFILE_H_
#define AMDF_SRC_GPU_UMD_WDDM_MEMORY_PROFILE_H_

#include "libamdf/src/gpu/umd/dxg/memory_profile.h"
#include "libamdf/src/platform/endpoint.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Queries GPU MMU and CPU-visible update widths through the Windows endpoint
// adapter. No logical device, paging queue, or allocation is created.
amdf_status_t amdf_gpu_wddm_query_memory_capabilities(
    const amdf_platform_endpoint_t* endpoint,
    amdf_gpu_dxg_memory_capabilities_t* out_capabilities);

// Reads the selected physical adapter's local storage capacity in bytes.
amdf_status_t amdf_gpu_wddm_query_local_capacity(
    const amdf_platform_endpoint_t* endpoint, uint64_t* out_capacity);

// Samples the current process on the borrowed endpoint and segment group.
amdf_status_t amdf_gpu_wddm_sample_memory_source(
    const void* data, amdf_memory_class_t domain,
    amdf_memory_source_observation_t* out_observation);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // AMDF_SRC_GPU_UMD_WDDM_MEMORY_PROFILE_H_
