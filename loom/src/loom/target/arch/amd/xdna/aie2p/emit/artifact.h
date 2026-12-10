// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Complete AIE2P XDNA artifact compilation.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_EMIT_ARTIFACT_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_EMIT_ARTIFACT_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/codegen/low/descriptors.h"
#include "loom/target/arch/amd/xdna/array/artifact.h"
#include "loom/target/provider.h"
#include "loom/target/reporting/report.h"

#ifdef __cplusplus
extern "C" {
#endif

// Allocates private native IR in the artifact's compilation owner. Reports
// retain every workspace until their schedule/allocation evidence is released;
// without a report, the caller frees the module after consuming native results.
// Repeated allocation shares the report's block pool and ownership record.
iree_status_t loom_aie2p_xdna_allocate_private_module(
    const loom_target_emit_request_t* request, loom_module_t** out_module);

// Array programs and native configuration entries share a device image.
extern const loom_xdna_artifact_backend_t loom_aie2p_artifact_backend;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_EMIT_ARTIFACT_H_
