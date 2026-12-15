// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_SRC_GPU_UMD_DXG_DEVICE_FAULT_H_
#define AMDF_SRC_GPU_UMD_DXG_DEVICE_FAULT_H_

#include "amdf/gpu.h"
#include "libamdf/src/platform/dxg/kmt.h"

#ifdef __cplusplus
extern "C" {
#endif

// Samples the native logical device independently of its latched failure.
// The caller keeps the handle alive for the synchronous KMT call.
amdf_status_t amdf_gpu_dxg_query_device_fault_info(
    const amdf_dxg_kmt_t* kmt, D3DKMT_HANDLE device,
    amdf_gpu_device_fault_info_t* out_info);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AMDF_SRC_GPU_UMD_DXG_DEVICE_FAULT_H_
