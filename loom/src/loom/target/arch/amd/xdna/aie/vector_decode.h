// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE_VECTOR_DECODE_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE_VECTOR_DECODE_H_

#include "loom/target/legalization.h"

#ifdef __cplusplus
extern "C" {
#endif

// Expands linearly grouped E8M0 scales and FP4/FP8 payloads in the vector
// registers of an AIE core. Register only for decodes without a direct rule.
iree_status_t loom_aie_legalize_vector_decode(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE_VECTOR_DECODE_H_
