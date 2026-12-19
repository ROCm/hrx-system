// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_VECTOR_BLOCK_SCALED_LEGALIZATION_H_
#define LOOM_TRANSFORMS_VECTOR_BLOCK_SCALED_LEGALIZATION_H_

#include "loom/target/legalization.h"

#ifdef __cplusplus
extern "C" {
#endif

// Decodes blocks of floating-point payloads and shared scales in registers.
// Register after native conversions and before scalar reference expansion.
iree_status_t loom_vector_legalize_block_scaled_decode(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_VECTOR_BLOCK_SCALED_LEGALIZATION_H_
