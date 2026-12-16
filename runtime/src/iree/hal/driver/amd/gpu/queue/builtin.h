// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_QUEUE_BUILTIN_H_
#define IREE_HAL_DRIVER_AMD_GPU_QUEUE_BUILTIN_H_

#include "iree/hal/driver/amd/gpu/image/image.h"
#include "iree/hal/driver/amd/gpu/target/identity.h"

#ifdef __cplusplus
extern "C" {
#endif

// Relocation-free instructions and the AMDHSA facts required to place them.
// All queue kernels have zero fixed group and private segment sizes.
typedef struct iree_hal_amd_gpu_builtin_t {
  // Byte offset in the shared instruction array.
  uint32_t code_offset;
  // Instruction extent in bytes, excluding fetch padding.
  uint32_t code_length;
  // Complete kernarg segment size in bytes.
  uint32_t argument_length;
  // COMPUTE_PGM_RSRC1 register payload.
  uint32_t compute_pgm_rsrc1;
  // COMPUTE_PGM_RSRC2 register payload.
  uint32_t compute_pgm_rsrc2;
  // COMPUTE_PGM_RSRC3 register payload.
  uint32_t compute_pgm_rsrc3;
  // AMDHSA kernel code properties.
  uint16_t code_properties;
  // AMDHSA kernarg preload descriptor.
  uint16_t kernarg_preload;
} iree_hal_amd_gpu_builtin_t;

// Members name the exports in the linked queue programs.
typedef struct iree_hal_amd_gpu_builtin_set_t {
  // Buffer copy and fill.
  iree_hal_amd_gpu_builtin_t blit;
  // Patch a resident command stream for this invocation.
  iree_hal_amd_gpu_builtin_t apply_fixups;
  // Publish an AQL packet span from resident templates.
  iree_hal_amd_gpu_builtin_t materialize;
  // Patch the counts of an indirect AQL dispatch.
  iree_hal_amd_gpu_builtin_t patch_indirect;
  // Publish an AQL packet span with completion signals.
  iree_hal_amd_gpu_builtin_t materialize_profile;
  // Device-scope 32-bit memory control.
  iree_hal_amd_gpu_builtin_t control_device_32;
  // Device-scope 64-bit memory control.
  iree_hal_amd_gpu_builtin_t control_device_64;
  // System-scope 32-bit memory control.
  iree_hal_amd_gpu_builtin_t control_system_32;
  // System-scope 64-bit memory control.
  iree_hal_amd_gpu_builtin_t control_system_64;
  // Write PM4 indirect dispatch grids. Empty on AQL-only targets.
  iree_hal_amd_gpu_builtin_t prepare_grids;
} iree_hal_amd_gpu_builtin_set_t;

// Borrows immutable placement inputs for |gfxip|, or NULL if unsupported.
const iree_hal_amd_gpu_builtin_set_t* iree_hal_amd_gpu_builtin_set(
    iree_hal_amd_gpu_gfxip_version_t gfxip);

// Returns the first of |builtin->code_length| immutable instruction bytes.
const uint8_t* iree_hal_amd_gpu_builtin_code(
    const iree_hal_amd_gpu_builtin_t* builtin);

// Describes a PM4 kernel placed at |entry_offset| in the code allocation.
static inline iree_hal_amd_gpu_image_kernel_t iree_hal_amd_gpu_builtin_kernel(
    const iree_hal_amd_gpu_builtin_t* builtin, uint64_t entry_offset) {
  return (iree_hal_amd_gpu_image_kernel_t){
      .entry_offset = entry_offset,
      .compute_pgm_rsrc1 = builtin->compute_pgm_rsrc1,
      .compute_pgm_rsrc2 = builtin->compute_pgm_rsrc2,
      .compute_pgm_rsrc3 = builtin->compute_pgm_rsrc3,
      .code_properties = builtin->code_properties,
      .kernarg_preload = builtin->kernarg_preload,
  };
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVER_AMD_GPU_QUEUE_BUILTIN_H_
