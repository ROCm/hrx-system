// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_SPIRV_RECORDS_TARGET_RECORDS_H_
#define LOOM_TARGET_ARCH_SPIRV_RECORDS_TARGET_RECORDS_H_

#include "loom/target/arch/spirv/features.h"
#include "loom/target/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// SPIR-V target row selected by spirv.target and structured profiles.
typedef uint8_t loom_spirv_target_kind_t;
enum loom_spirv_target_kind_e {
  // Unknown or absent SPIR-V target row.
  LOOM_SPIRV_TARGET_KIND_UNKNOWN = 0,
  // Vulkan 1.3 logical SPIR-V module row.
  LOOM_SPIRV_TARGET_KIND_VULKAN1_3 = 1,
  // Vulkan 1.3 with the GLSL450 memory model.
  LOOM_SPIRV_TARGET_KIND_VULKAN1_3_GLSL450 = 2,
};

// Target bundle table consumed by the generated spirv.target op.
extern const loom_target_bundle_table_t loom_spirv_target_bundles;

// Vulkan 1.3 SPIR-V target bundle.
extern const loom_target_bundle_t loom_spirv_low_target_bundle_vulkan1_3;

// Device-scope integer atomics, including 64-bit storage-buffer operations.
extern const loom_target_bundle_t loom_spirv_low_target_bundle_device_atomics;

// Vulkan 1.3 BDA environment with f16/f64/i8/i16/bf16 arithmetic, F32 denorm
// preservation for exact BF16 widening, and narrow storage-buffer access.
// Callers require these optional device capabilities.
extern const loom_target_bundle_t loom_spirv_low_target_bundle_extended_types;

// Vulkan 1.3 BDA environment using the HAL kernel entry ABI.
extern const loom_target_bundle_t loom_spirv_low_target_bundle_hal_kernel;

// Vulkan 1.3 BDA HAL environment requiring subgroup size 32 and ballot
// operations.
extern const loom_target_bundle_t
    loom_spirv_low_target_bundle_subgroup32_ballot_hal;

// Vulkan 1.3 BDA HAL environment requiring subgroup size 32, ballot and vote
// operations. Supports the complete subgroup predicate family.
extern const loom_target_bundle_t
    loom_spirv_low_target_bundle_subgroup32_predicate_hal;

// Vulkan 1.3 BDA HAL environment requiring subgroup size 32, arithmetic and
// clustered subgroup operations, extended subgroup types, F16/F64/I8/I16
// arithmetic, and narrow storage-buffer access.
extern const loom_target_bundle_t
    loom_spirv_low_target_bundle_subgroup32_reduction_hal;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_SPIRV_RECORDS_TARGET_RECORDS_H_
