// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/builtin.h"

#include "iree/hal/driver/amd/gpu/queue/isa.h"

// Instruction words and per-ISA placement inputs.
#include "iree/hal/driver/amd/gpu/queue/builtin/builtin_table.inl"

const iree_hal_amd_gpu_builtin_set_t* iree_hal_amd_gpu_builtin_set(
    iree_hal_amd_gpu_gfxip_version_t gfxip) {
  const iree_hal_amd_gpu_queue_isa_t isa = iree_hal_amd_gpu_queue_isa(gfxip);
  return isa == IREE_HAL_AMD_GPU_QUEUE_ISA_UNKNOWN
             ? NULL
             : &iree_hal_amd_gpu_builtin_sets[isa];
}

const uint8_t* iree_hal_amd_gpu_builtin_code(
    const iree_hal_amd_gpu_builtin_t* builtin) {
  return (const uint8_t*)iree_hal_amd_gpu_builtin_words + builtin->code_offset;
}
