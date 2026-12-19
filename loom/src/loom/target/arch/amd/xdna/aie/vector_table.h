// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE_VECTOR_TABLE_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE_VECTOR_TABLE_H_

#include "loom/target/legalization.h"

#ifdef __cplusplus
extern "C" {
#endif

// Recover a packed matrix transpose from a rank-one fixed shuffle.
iree_status_t loom_aie_legalize_transpose_shuffle(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

// Keep register lookups lane-parallel with indexed broadcasts, packed bit
// tests and vector selections. Wider indices and results share the same
// table across X-sized packets.
iree_status_t loom_aie_legalize_vector_table_lookup(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE_VECTOR_TABLE_H_
