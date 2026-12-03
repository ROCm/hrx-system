// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Optional code-object load/unload notifications for an in-process
// rocprofiler-sdk instance (resolved dynamically at runtime; zero ROCm
// build-time dependency and a single NULL check when no profiler is loaded).

#ifndef IREE_HAL_DRIVER_AMD_GPU_PROFILER_CODE_OBJECT_H_
#define IREE_HAL_DRIVER_AMD_GPU_PROFILER_CODE_OBJECT_H_

#include <stdint.h>

#include "iree/base/api.h"
#include "iree/hal/driver/amd/gpu/context.h"
#include "iree/hal/driver/amd/gpu/image/image.h"

#ifdef __cplusplus
extern "C" {
#endif

// Notifies rocprofiler-sdk (if loaded in the current process) that |image| was
// loaded on |context| at |load_base|. Returns the assigned profiler
// code_object_id, or 0 when no profiler is active or notification is skipped.
uint64_t iree_hal_amd_gpu_profiler_notify_code_object_load(
    const iree_hal_amd_gpu_context_t* context,
    const iree_hal_amd_gpu_image_t* image, uint64_t load_base,
    iree_allocator_t host_allocator);

// Notifies rocprofiler-sdk that a previously registered code object is being
// unloaded. No-op when |code_object_id| is 0 or no profiler is active.
void iree_hal_amd_gpu_profiler_notify_code_object_unload(
    uint64_t code_object_id);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVER_AMD_GPU_PROFILER_CODE_OBJECT_H_
