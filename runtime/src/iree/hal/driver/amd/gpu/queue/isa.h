// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_QUEUE_ISA_H_
#define IREE_HAL_DRIVER_AMD_GPU_QUEUE_ISA_H_

#include "iree/hal/driver/amd/gpu/target/identity.h"

#ifdef __cplusplus
extern "C" {
#endif

// Native encodings used by queue programs and PM4 packet preparation.
// Membership says nothing about accepting an application code object.
#define IREE_HAL_AMD_GPU_QUEUE_ISAS(ISA) \
  ISA(GFX90A), ISA(GFX94), ISA(GFX11), ISA(GFX12), ISA(GFX125)

typedef enum iree_hal_amd_gpu_queue_isa_e {
  IREE_HAL_AMD_GPU_QUEUE_ISA_UNKNOWN = -1,
#define IREE_HAL_AMD_GPU_QUEUE_ISA(name) IREE_HAL_AMD_GPU_QUEUE_ISA_##name
  IREE_HAL_AMD_GPU_QUEUE_ISAS(IREE_HAL_AMD_GPU_QUEUE_ISA),
#undef IREE_HAL_AMD_GPU_QUEUE_ISA
  IREE_HAL_AMD_GPU_QUEUE_ISA_COUNT,
} iree_hal_amd_gpu_queue_isa_t;

// Match compiler IP even when Loom has no profile for a particular stepping.
static inline iree_hal_amd_gpu_queue_isa_t iree_hal_amd_gpu_queue_isa(
    iree_hal_amd_gpu_gfxip_version_t gfxip) {
  if (gfxip.major == 9 && gfxip.minor == 0 && gfxip.stepping == 0xa) {
    return IREE_HAL_AMD_GPU_QUEUE_ISA_GFX90A;
  } else if (gfxip.major == 9 && (gfxip.minor == 4 || gfxip.minor == 5)) {
    return IREE_HAL_AMD_GPU_QUEUE_ISA_GFX94;
  } else if (gfxip.major == 11 &&
             (gfxip.minor == 0 || gfxip.minor == 5 || gfxip.minor == 7)) {
    return IREE_HAL_AMD_GPU_QUEUE_ISA_GFX11;
  } else if (gfxip.major == 12 && gfxip.minor == 0) {
    return IREE_HAL_AMD_GPU_QUEUE_ISA_GFX12;
  } else if (gfxip.major == 12 && gfxip.minor == 5) {
    return IREE_HAL_AMD_GPU_QUEUE_ISA_GFX125;
  }
  return IREE_HAL_AMD_GPU_QUEUE_ISA_UNKNOWN;
}

// Queue availability and optional packet features come from the provider.
static inline bool iree_hal_amd_gpu_queue_isa_has_pm4(
    iree_hal_amd_gpu_queue_isa_t isa) {
  return isa == IREE_HAL_AMD_GPU_QUEUE_ISA_GFX11 ||
         isa == IREE_HAL_AMD_GPU_QUEUE_ISA_GFX12 ||
         isa == IREE_HAL_AMD_GPU_QUEUE_ISA_GFX125;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVER_AMD_GPU_QUEUE_ISA_H_
