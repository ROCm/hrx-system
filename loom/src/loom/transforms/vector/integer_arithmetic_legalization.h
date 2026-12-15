// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_VECTOR_INTEGER_ARITHMETIC_LEGALIZATION_H_
#define LOOM_TRANSFORMS_VECTOR_INTEGER_ARITHMETIC_LEGALIZATION_H_

#include "loom/target/legalization.h"

#ifdef __cplusplus
extern "C" {
#endif

// Keeps an unsupported integer extremum in vector form when the target
// uses native packets. Scalar targets still receive the direct lane program.
iree_status_t loom_vector_legalize_integer_extrema(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

// Composes wrapping negation, absolute value, and sign from lane-wise vector
// arithmetic. Predicate elements are identities; larger shapes retain their
// vector domain for the shared shape and packet legalizers.
iree_status_t loom_vector_legalize_signed_unary(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

// Retains vector arithmetic and an unsigned comparison for the result flag.
iree_status_t loom_vector_legalize_unsigned_carry_borrow(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

// Composes modular vector multiply-add when a fused operation is unavailable.
iree_status_t loom_vector_legalize_integer_multiply_add(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_VECTOR_INTEGER_ARITHMETIC_LEGALIZATION_H_
