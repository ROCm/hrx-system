// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_SRC_GPU_UMD_KFD_MEMORY_SOURCE_H_
#define AMDF_SRC_GPU_UMD_KFD_MEMORY_SOURCE_H_

#include "libamdf/src/gpu/umd/device.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Binds cold observation sources to the device and its retained heap facts.
// The device owns both sources. Initialization performs no native operation.
void amdf_gpu_kfd_memory_sources_initialize(amdf_gpu_umd_device_t* device);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // AMDF_SRC_GPU_UMD_KFD_MEMORY_SOURCE_H_
