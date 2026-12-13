// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/library/sincos.h"

#include "loom/transforms/math/library/elementwise.h"

static const uint8_t kSincosF32[] = {
#include "loom/transforms/math/library/sincos_f32.inl"
};

static const uint8_t kSincosF64[] = {
#include "loom/transforms/math/library/sincos_f64.inl"
};

static iree_status_t loom_math_materialize_sincos(
    loom_pass_t* pass, loom_rewriter_t* rewriter,
    loom_target_math_source_cache_t* functions, loom_op_t* op,
    loom_target_math_source_id_t definition, iree_const_byte_span_t bytecode,
    uint16_t projection) {
  return loom_math_materialize_elementwise(pass, rewriter, functions, op,
                                           definition, bytecode, projection,
                                           loom_math_source_clone_scalar);
}

const loom_target_math_source_function_t
    loom_math_sincos_library[LOOM_TARGET_MATH_SOURCE_COUNT] = {
        [LOOM_TARGET_MATH_SOURCE_SINCOS_F32] =
            {
                .bytecode = {kSincosF32, sizeof(kSincosF32)},
                .materialize = loom_math_materialize_sincos,
            },
        [LOOM_TARGET_MATH_SOURCE_SINCOS_F64] =
            {
                .bytecode = {kSincosF64, sizeof(kSincosF64)},
                .materialize = loom_math_materialize_sincos,
            },
};
