// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_MATH_CALLABLE_H_
#define LOOM_TRANSFORMS_MATH_CALLABLE_H_

#include "loom/target/math_source.h"

#ifdef __cplusplus
extern "C" {
#endif

// Materializes a private function in the selected arithmetic representation
// and calls it for each consecutive packet of the source operands.
iree_status_t loom_math_materialize_packet(
    loom_pass_t* pass, loom_rewriter_t* rewriter,
    loom_target_math_source_cache_t* functions, loom_op_t* op,
    const loom_target_math_source_binding_t* binding,
    iree_const_byte_span_t bytecode);

// Private packet and scalar definitions for instruction-store-limited targets.
extern const loom_target_math_source_function_t
    loom_math_callable_f32_library[LOOM_TARGET_MATH_SOURCE_POLICY_COUNT];

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_MATH_CALLABLE_H_
