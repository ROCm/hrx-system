// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AIE2/Phoenix pipeline realization from shared pipeline construction plans.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2_PIPELINE_PIPELINE_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2_PIPELINE_PIPELINE_H_

#include "loom/ir/ir.h"
#include "loom/pass/types.h"
#include "loom/target/provider.h"

#ifdef __cplusplus
extern "C" {
#endif

// Realizes one specialized kernel pipeline into AIE2 core worker programs and
// one AIE2 array-program entry using NPU1 physical facts.
iree_status_t loom_aie2_pipeline_realize(loom_pass_t* pass,
                                         loom_module_t* module,
                                         loom_func_like_t function);

// Installs only passes belonging to the active AIE2 array contract.
iree_status_t loom_aie2_contribute_pipeline(
    const loom_target_pipeline_contribution_t* contribution);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2_PIPELINE_PIPELINE_H_
