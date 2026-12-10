// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Common core ISA and controller-v1 deployment profiles.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_PROFILE_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_PROFILE_H_

#include "loom/target/arch/amd/xdna/device/deployment.h"

#ifdef __cplusplus
extern "C" {
#endif

extern const loom_target_bundle_t loom_aie4_core_target_bundle;
extern const loom_target_bundle_t loom_aie4_array_target_bundle;
extern const loom_target_fact_type_t loom_aie4_target_fact_type;
extern const loom_target_profile_type_t loom_aie4_target_profile_type;

typedef struct loom_aie4_target_facts_t {
  // Target-neutral facts for the selected instruction contract.
  loom_target_facts_t base;
  // Exact deployment shared with projected workers, or NULL if unspecified.
  const loom_xdna_deployment_t* deployment;
} loom_aie4_target_facts_t;

// Non-allocating selector lookup. Unknown selectors return NULL.
const loom_xdna_target_profile_t* loom_aie4_lookup_profile(
    iree_string_view_t selector);

// Selects "core" or an admitted partition such as "1x6".
iree_status_t loom_aie4_select_profile(
    iree_string_view_t selector, const loom_target_profile_t** out_profile);

// Resolves a full exact controller target key, returning NULL if unknown.
const loom_xdna_deployment_t* loom_aie4_deployment(iree_string_view_t key);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_PROFILE_H_
