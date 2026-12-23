// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2_EMIT_ARTIFACT_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2_EMIT_ARTIFACT_H_

#include "loom/target/arch/amd/xdna/array/artifact.h"

#ifdef __cplusplus
extern "C" {
#endif

// Canonical AIE2 transaction-product emission backend for Loom artifacts.
extern const loom_xdna_artifact_backend_t loom_aie2_artifact_backend;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2_EMIT_ARTIFACT_H_
