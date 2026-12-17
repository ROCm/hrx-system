// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Structured SPIR-V target profile.

#ifndef LOOM_TARGET_ARCH_SPIRV_PROFILE_H_
#define LOOM_TARGET_ARCH_SPIRV_PROFILE_H_

#include "iree/base/api.h"
#include "loom/target/arch/spirv/facts.h"
#include "loom/target/profile.h"

#ifdef __cplusplus
extern "C" {
#endif

// SPIR-V family profile identity.
extern const loom_target_profile_type_t loom_spirv_target_profile_type;

typedef struct loom_spirv_target_profile_t {
  // Target-neutral family identity and bundle projection.
  loom_target_profile_t base;

  // Compute subgroup capabilities before root execution selection.
  loom_spirv_subgroup_properties_t subgroup;

  // Restrict modules to the memory model available without vulkanMemoryModel.
  bool requires_glsl450;

  // Cooperative operation rows selected for the active target, or NULL to use
  // the static modeled rows implied by the target feature set.
  const loom_spirv_cooperative_property_set_t* cooperative_properties;
} loom_spirv_target_profile_t;

// Initializes an immutable SPIR-V target profile. |explicit_fields| identifies
// supplied common inputs in |target_bundle|, even when equal to preset values.
void loom_spirv_target_profile_initialize(
    const loom_target_bundle_t* target_bundle,
    loom_target_fact_field_set_t explicit_fields,
    loom_spirv_subgroup_properties_t subgroup,
    const loom_spirv_cooperative_property_set_t* cooperative_properties,
    loom_spirv_target_profile_t* out_profile);

// Selects the immutable profile matching one SPIR-V target selector.
//
// "vulkan1.3+bda" offers physical buffer addresses, byte storage, basic
// subgroup operations, and 64-bit integer arithmetic.
// "vulkan1.3+bda+glsl450" uses the GLSL450 memory model and excludes
// instructions requiring vulkanMemoryModel.
// "vulkan1.3+bda+device-atomics" admits device scope and 64-bit buffer atomics.
// An image declares the optional capabilities it uses.
// "vulkan1.3+bda+extended-types" adds f16/f64/i8/i16/bf16 arithmetic,
// F32 denorm preservation for exact BF16 widening, and 16-bit buffer access.
// "vulkan1.3+bda+hal" selects the baseline with the HAL kernel entry ABI.
// "vulkan1.3+bda+subgroup32+ballot+hal" additionally requires a fixed
// subgroup size of 32 and subgroup ballot operations.
// "vulkan1.3+bda+subgroup32+ballot+vote+hal" also admits native boolean votes.
//
// The returned profile has process lifetime. Named profiles model static API
// environments; device-discovered profiles may additionally carry dynamic
// cooperative operation rows through |loom_spirv_target_profile_initialize|.
iree_status_t loom_spirv_target_profile_select(
    iree_string_view_t selector,
    const loom_spirv_target_profile_t** out_profile);

// Returns |profile| as a SPIR-V profile, or NULL for another family.
static inline const loom_spirv_target_profile_t* loom_spirv_target_profile_cast(
    const loom_target_profile_t* profile) {
  return loom_target_profile_has_type(profile, &loom_spirv_target_profile_type)
             ? (const loom_spirv_target_profile_t*)profile
             : NULL;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_SPIRV_PROFILE_H_
