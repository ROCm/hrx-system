// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Common core ISA and controller-v1 deployment profiles.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_PROFILE_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_PROFILE_H_

#include "loom/target/profile.h"

#ifdef __cplusplus
extern "C" {
#endif

extern const loom_target_bundle_t loom_aie4_core_target_bundle;
extern const loom_target_bundle_t loom_aie4_array_target_bundle;
extern const loom_target_fact_type_t loom_aie4_target_fact_type;
extern const loom_target_profile_type_t loom_aie4_target_profile_type;

// A static profile describes an image ABI and the placement on which it runs.
// No optional instruction group is implied by a partition or PCI identity.
typedef struct loom_aie4_target_profile_t {
  // Core or whole-array compiler environment.
  loom_target_profile_t base;
  // Full HAL target key, empty for a standalone compute core.
  iree_string_view_t key;
  // Physical columns admitted by the controller, zero for a standalone core.
  uint16_t column_count;
} loom_aie4_target_profile_t;

typedef struct loom_aie4_target_facts_t {
  // Target-neutral facts for the selected instruction contract.
  loom_target_facts_t base;
  // Exact deployment shared with projected workers, or NULL if unspecified.
  const loom_aie4_target_profile_t* partition;
} loom_aie4_target_facts_t;

// Selects "core" or an admitted partition such as "1x6".
iree_status_t loom_aie4_select_profile(
    iree_string_view_t selector, const loom_target_profile_t** out_profile);

// Resolves a full exact controller target key, returning NULL if unknown.
const loom_aie4_target_profile_t* loom_aie4_partition(iree_string_view_t key);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_PROFILE_H_
