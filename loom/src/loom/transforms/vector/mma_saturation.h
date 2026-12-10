// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_VECTOR_MMA_SATURATION_H_
#define LOOM_TRANSFORMS_VECTOR_MMA_SATURATION_H_

#include "loom/analysis/contract.h"
#include "loom/rewrite/rewriter.h"

#ifdef __cplusplus
extern "C" {
#endif

// Reports why an integer clamp cannot be expressed using wrapping arithmetic.
loom_contract_rejection_bits_t loom_vector_mma_saturation_rejection_bits(
    loom_rewriter_t* rewriter, const loom_op_t* op);

// Expands a saturating integer vector.mma into one wrapping MMA and a final
// clamp. Leaves |out_result| invalid without emitting IR when the fragment
// facts cannot establish an exact computation at an available integer width.
iree_status_t loom_vector_mma_expand_saturation(loom_rewriter_t* rewriter,
                                                loom_op_t* op,
                                                loom_value_id_t* out_result);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_VECTOR_MMA_SATURATION_H_
