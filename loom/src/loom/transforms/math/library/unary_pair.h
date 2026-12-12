// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_MATH_LIBRARY_UNARY_PAIR_H_
#define LOOM_TRANSFORMS_MATH_LIBRARY_UNARY_PAIR_H_

#include "loom/target/math_source.h"

#ifdef __cplusplus
extern "C" {
#endif

// Materializes a unary scalar function returning two results of its input
// type. Equal argument vectors share both the scalar work and the projections.
iree_status_t loom_math_materialize_unary_pair(
    loom_pass_t* pass, loom_rewriter_t* rewriter,
    loom_target_math_source_cache_t* functions, loom_op_t* op,
    loom_target_math_source_id_t definition, iree_const_byte_span_t bytecode,
    uint16_t projection);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_MATH_LIBRARY_UNARY_PAIR_H_
