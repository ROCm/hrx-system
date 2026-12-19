// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_VECTOR_FLOAT8_LEGALIZATION_H_
#define LOOM_TRANSFORMS_VECTOR_FLOAT8_LEGALIZATION_H_

#include "loom/target/legalization.h"

#ifdef __cplusplus
extern "C" {
#endif

// Converts dense FP8 lanes using one numeric cast. Integer operations adjust
// the exponent and special codes when the schema differs from its carrier.
iree_status_t loom_vector_legalize_float8(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_VECTOR_FLOAT8_LEGALIZATION_H_
