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

const loom_target_math_source_function_t
    loom_math_sincos_library[LOOM_TARGET_MATH_SOURCE_POLICY_COUNT] = {
        [LOOM_TARGET_MATH_SOURCE_SINCOS_F32] =
            {
                .bytecode = {kSincosF32, sizeof(kSincosF32)},
                .materialize = loom_math_materialize_embedded,
            },
        [LOOM_TARGET_MATH_SOURCE_SINCOS_F64] =
            {
                .bytecode = {kSincosF64, sizeof(kSincosF64)},
                .materialize = loom_math_materialize_embedded,
            },
};
