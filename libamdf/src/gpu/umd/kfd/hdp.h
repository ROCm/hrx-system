// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_SRC_GPU_UMD_KFD_HDP_H_
#define AMDF_SRC_GPU_UMD_KFD_HDP_H_

#include "libamdf/src/gpu/umd/kfd/device.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Acquires the optional HDP mapping and qualifies its posting read. Success
// publishes NULL without a host-visible local heap, native remap, or GPU
// clock. Native errors leave the output unchanged. The mapping borrows the
// device through destruction.
amdf_status_t amdf_gpu_kfd_hdp_create(amdf_gpu_umd_device_t* device,
                                      amdf_gpu_kfd_hdp_t** out_hdp);

// Publishes host writes which have already been ordered into the device's HDP
// aperture. Each caller completes its own flush write with a driver-mediated
// posting read. Failure leaves visibility unestablished.
amdf_status_t amdf_gpu_kfd_hdp_publish_host_writes(amdf_gpu_kfd_hdp_t* hdp);

// Releases the GPU mapping, CPU mapping, and special KFD allocation. The owner
// is consumed on every result. A failed native release leaves the remaining
// resource leaked rather than risking an ambiguous retry.
amdf_status_t amdf_gpu_kfd_hdp_destroy(amdf_gpu_kfd_hdp_t* hdp);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // AMDF_SRC_GPU_UMD_KFD_HDP_H_
