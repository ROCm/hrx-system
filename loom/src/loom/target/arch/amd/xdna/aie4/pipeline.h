// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_PIPELINE_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_PIPELINE_H_

#include "loom/pass/registry.h"
#include "loom/target/provider.h"

#ifdef __cplusplus
extern "C" {
#endif

// Source kernel staging and finite native execution of placed workers.
extern const loom_pass_registry_t loom_aie4_pipeline_pass_registry;

// Installs only passes belonging to the active array contract.
iree_status_t loom_aie4_contribute_pipeline(
    const loom_target_pipeline_contribution_t* contribution);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_PIPELINE_H_
