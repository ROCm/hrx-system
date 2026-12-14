// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_STORAGE_HOST_POOL_H_
#define LOOM_RUNTIME_STORAGE_HOST_POOL_H_

#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Qualifies cached host-local backing for storage accessed by both queues.
// On success the caller owns the pool and keeps it through final retirement.
iree_status_t loom_runtime_storage_create_host_pool(
    iree_hal_device_group_t* group, const iree_hal_queue_family_t* dispatch,
    const iree_hal_queue_family_t* transfer, iree_allocator_t host_allocator,
    iree_hal_pool_t** out_pool);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_STORAGE_HOST_POOL_H_
