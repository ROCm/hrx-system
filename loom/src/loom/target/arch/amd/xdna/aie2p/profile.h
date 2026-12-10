// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Structured AMD XDNA AIE2P target profile.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_PROFILE_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_PROFILE_H_

#include "loom/target/arch/amd/xdna/aie2p/facts.h"
#include "loom/target/arch/amd/xdna/aie2p/ops/ops.h"
#include "loom/target/profile.h"

#ifdef __cplusplus
extern "C" {
#endif

// AIE2P target profile identity.
extern const loom_target_profile_type_t loom_aie2p_target_profile_type;

// Non-allocating selector lookup. Unknown selectors return NULL.
const loom_xdna_target_profile_t* loom_aie2p_lookup_profile(
    iree_string_view_t selector);

// Selects "core" or a deployment key. A bare endpoint admits inferred
// placement. A :<columns>x<rows> suffix selects an exact partition.
iree_status_t loom_aie2p_select_profile(
    iree_string_view_t selector, const loom_target_profile_t** out_profile);

// Looks up an authored deployment key, returning NULL if unknown.
const loom_xdna_deployment_t* loom_aie2p_deployment(iree_string_view_t key);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_PROFILE_H_
