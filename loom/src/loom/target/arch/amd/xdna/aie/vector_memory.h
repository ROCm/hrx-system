// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE_VECTOR_MEMORY_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE_VECTOR_MEMORY_H_

#include "loom/target/legalization.h"

#ifdef __cplusplus
extern "C" {
#endif

// Smallest naturally aligned vector access to tile memory on AIE2P and AIE4.
enum { LOOM_AIE_MIN_VECTOR_TRANSFER_BYTES = 16 };

// Selects tile-memory packets using the core's transfer and compute contracts.
// Register for unsupported vector loads and all vector stores. A legal store
// can still carry the result of a computation that needs multiple packets.
iree_status_t loom_aie_legalize_vector_memory(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE_VECTOR_MEMORY_H_
