// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AMD XDNA AIE2 source-to-target-Low lowering policy.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2_LOWER_LOWER_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2_LOWER_LOWER_H_

#include "loom/codegen/low/lower/lower.h"

#ifdef __cplusplus
extern "C" {
#endif

// Returns the AIE2 compute-tile core lowering policy.
//
// Logical scalar values of up to 32 bits occupy one eR register; 64-bit values
// occupy two. Static vectors map to the smallest native Q/W/X/Y register bucket
// that contains their payload, while 64-lane predicate payloads use one eL
// mask register. Floating-point sixteen-lane packets may select either one
// VEC512 register or one ACC512 accumulator register.
const loom_low_lower_policy_t* loom_aie2_core_low_lower_policy(void);

// Initializes the AIE2 target-contract to lowering-policy registry.
void loom_aie2_low_lower_policy_registry_initialize(
    loom_low_lower_policy_registry_t* out_registry);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2_LOWER_LOWER_H_
