// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_MATH_LIBRARY_SINCOS_F64_H_
#define LOOM_TRANSFORMS_MATH_LIBRARY_SINCOS_F64_H_

#include "loom/target/math_source.h"

#ifdef __cplusplus
extern "C" {
#endif

// Private source definition (f64) -> (f64, f64), with sine first. Only
// targets that select the reduced-radians recipe link its bytecode.
extern const loom_target_math_source_function_t loom_math_sincos_f64_library;

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_MATH_LIBRARY_SINCOS_F64_H_
