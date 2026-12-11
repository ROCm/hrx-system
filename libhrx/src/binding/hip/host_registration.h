// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LIBHRX_SRC_BINDING_HIP_HOST_REGISTRATION_H_
#define LIBHRX_SRC_BINDING_HIP_HOST_REGISTRATION_H_

#include "common/memory.h"

#ifdef __cplusplus
extern "C" {
#endif

// Reserves the process-wide HIP registration of |pointer, length| before the
// native import begins. The range must be continuously readable; WRITE is
// granted only when every covering Linux VMA is writable. Logical overlap is
// rejected. Byte-disjoint ranges sharing native pages must have identical
// access and coherence policy because KFD applies both at page granularity.
//
// On success the caller must release |pointer| if the native import fails or
// after the matching public unregister succeeds. The caller keeps the mappings
// and their protection stable throughout that interval.
iree_status_t iree_hip_host_registration_reserve(
    const void* pointer, iree_host_size_t length,
    iree_hal_streaming_host_register_flags_t flags,
    iree_hal_memory_access_t* out_access);

// Releases the registration beginning at |pointer| after native unregistration
// succeeds or after native import fails. The exact registration is guaranteed
// to exist by the caller.
void iree_hip_host_registration_release(const void* pointer);

// Releases all logical registrations during explicit HIP runtime teardown.
void iree_hip_host_registration_trim(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LIBHRX_SRC_BINDING_HIP_HOST_REGISTRATION_H_
