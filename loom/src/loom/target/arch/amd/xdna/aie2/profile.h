// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AMD XDNA AIE2 (Phoenix/NPU1) target profiles.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2_PROFILE_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2_PROFILE_H_

#include "loom/target/arch/amd/xdna/aie2/facts.h"
#include "loom/target/arch/amd/xdna/device/deployment.h"

#ifdef __cplusplus
extern "C" {
#endif

// AIE2 target profile identity.
extern const loom_target_profile_type_t loom_aie2_target_profile_type;

// AIE2 target bundles.
extern const loom_target_bundle_t loom_aie2_core_target_bundle;
extern const loom_target_bundle_t loom_aie2_array_target_bundle;
extern const loom_target_bundle_table_t loom_aie2_target_bundles;

// Non-allocating selector lookup. Unknown selectors return NULL.
const loom_xdna_target_profile_t* loom_aie2_lookup_profile(
    iree_string_view_t selector);

// Selects "core", a Phoenix endpoint key, or an exact endpoint partition such
// as "amd.xdna.phoenix.1502_00:4x6".
iree_status_t loom_aie2_select_profile(
    iree_string_view_t selector, const loom_target_profile_t** out_profile);

// Looks up an authored deployment key, returning NULL if unknown or core.
const loom_xdna_deployment_t* loom_aie2_deployment(iree_string_view_t key);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2_PROFILE_H_
