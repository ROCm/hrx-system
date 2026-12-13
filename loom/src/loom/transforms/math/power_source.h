// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_MATH_POWER_SOURCE_H_
#define LOOM_TRANSFORMS_MATH_POWER_SOURCE_H_

#include "loom/target/math_source.h"

#ifdef __cplusplus
extern "C" {
#endif

// Binary32 power for targets that share software arithmetic in tile memory.
extern const loom_target_math_source_function_t
    loom_math_callable_power_library[LOOM_TARGET_MATH_SOURCE_POLICY_COUNT];

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_MATH_POWER_SOURCE_H_
