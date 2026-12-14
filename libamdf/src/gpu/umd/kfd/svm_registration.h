// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_SRC_GPU_UMD_KFD_SVM_REGISTRATION_H_
#define AMDF_SRC_GPU_UMD_KFD_SVM_REGISTRATION_H_

#include "libamdf/src/gpu/umd/kfd/device.h"

#ifdef __cplusplus
extern "C" {
#endif

// Exact process-wide SVM policy applied to caller-owned host pages.
typedef struct amdf_gpu_kfd_svm_registration_info_t {
  // Number of additional devices sharing this registration.
  uint32_t peer_count;
  // Borrowed devices in the same primary KFD process context.
  amdf_gpu_umd_device_t* const* peer_devices;
  // First page of the caller-owned host range.
  void* page_pointer;
  // Page-covered host range length in bytes.
  size_t page_byte_length;
  // Exact device permissions established for every participant.
  amdf_memory_access_t device_access;
  // Exact per-device memory properties selected by the native profile.
  amdf_memory_flags_t flags;
} amdf_gpu_kfd_svm_registration_info_t;

// Grants every unique device ACCESS_IN_PLACE to the page-covered host range
// and applies its access and coherence policy in one SVM request. Interrupted
// mappings resume with the same attributes. Persistent invalidation returns
// EAGAIN. KFD owns the process-wide range state. The caller keeps the source
// VMA and every participating device live.
amdf_status_t amdf_gpu_kfd_svm_register_host_memory(
    amdf_gpu_umd_device_t* device,
    const amdf_gpu_kfd_svm_registration_info_t* info);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AMDF_SRC_GPU_UMD_KFD_SVM_REGISTRATION_H_
