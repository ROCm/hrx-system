// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AIE2 kernel realization and resident-pipeline lowering passes.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2_PIPELINE_PASS_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2_PIPELINE_PASS_H_

#include "iree/base/api.h"
#include "loom/ir/ir.h"
#include "loom/pass/registry.h"
#include "loom/pass/types.h"

#ifdef __cplusplus
extern "C" {
#endif

const loom_pass_info_t* loom_aie2_kernel_realization_pass_info(void);

iree_status_t loom_aie2_kernel_realization_run(loom_pass_t* pass,
                                               loom_module_t* module,
                                               loom_func_like_t function);

const loom_pass_info_t* loom_aie2_pipeline_lower_pass_info(void);

iree_status_t loom_aie2_pipeline_lower_run(loom_pass_t* pass,
                                           loom_module_t* module,
                                           loom_func_like_t function);

// Target pass registry containing AIE2 execution-realization passes.
extern const loom_pass_registry_t loom_aie2_pipeline_pass_registry;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2_PIPELINE_PASS_H_
