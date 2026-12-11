// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_LOWER_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_LOWER_H_

#include "loom/codegen/low/lower/lower.h"
#include "loom/target/legalization.h"

#ifdef __cplusplus
extern "C" {
#endif

// Selects structural rewrites for ordinary vector memory on AIE4 cores.
extern const loom_target_legalizer_provider_t loom_aie4_core_legalizer;

// Registers the core contract used by outlined AIE4 workers.
void loom_aie4_low_lower_policy_registry_initialize(
    loom_low_lower_policy_registry_t* out_registry);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_LOWER_H_
