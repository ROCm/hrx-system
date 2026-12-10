// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_VECTOR_SYMMETRIC_QUANTIZATION_H_
#define LOOM_TRANSFORMS_VECTOR_SYMMETRIC_QUANTIZATION_H_

#include "loom/ir/ir.h"
#include "loom/target/legalization.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Rewrites vector.symmetric.quantize using strict floating-point division and
// bounded exact nearest-away arithmetic. The caller must establish that the
// selected target realizes strict binary32 division with the operation's
// correctly rounded semantics.
iree_status_t loom_vector_symmetric_quantize_direct_rewrite(
    loom_target_legalization_context_t* context, loom_op_t* op);

// Rewrites vector.symmetric.quantize using an integer-corrected reference
// realization. Floating-point division is used only to choose a neighboring
// integer candidate; integer comparison establishes the exact result.
iree_status_t loom_vector_symmetric_quantize_reference_rewrite(
    loom_target_legalization_context_t* context, loom_op_t* op);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // LOOM_TRANSFORMS_VECTOR_SYMMETRIC_QUANTIZATION_H_
