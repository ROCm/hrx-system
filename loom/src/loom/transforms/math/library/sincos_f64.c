// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/library/sincos_f64.h"

#include "loom/transforms/math/library/unary_pair.h"

static const uint8_t kSincosF64[] = {
#include "loom/transforms/math/library/sincos_f64.inl"
};

const loom_target_math_source_function_t loom_math_sincos_f64_library = {
    .bytecode = {kSincosF64, sizeof(kSincosF64)},
    .materialize = loom_math_materialize_unary_pair,
};
