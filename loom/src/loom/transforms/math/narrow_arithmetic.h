// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_MATH_NARROW_ARITHMETIC_H_
#define LOOM_TRANSFORMS_MATH_NARROW_ARITHMETIC_H_

#include "loom/ops/builder.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/math_policy.h"

#ifdef __cplusplus
extern "C" {
#endif

// Rounds floating lanes to integral values without converting to integers.
// The recipe selects how to form the spacing between consecutive integers.
iree_status_t loom_math_build_integral_rounding(
    loom_builder_t* builder, const loom_op_t* op,
    const loom_target_math_query_t* query, loom_target_math_recipe_t recipe,
    loom_value_id_t* out_result);

// Computes exact floating remainder on the source format's integer grid.
iree_status_t loom_math_build_remainder(loom_builder_t* builder,
                                        const loom_op_t* op,
                                        const loom_target_math_query_t* query,
                                        loom_target_math_recipe_t recipe,
                                        loom_value_id_t* out_result);

// Selects or reduces exact floating extrema in same-width integer lanes.
// A zero reduction_packet_width delegates the shape of native lanes to
// the packet planner. Doubleword comparisons remain grouped separately.
iree_status_t loom_math_build_encoded_extremum(loom_rewriter_t* rewriter,
                                               const loom_op_t* op,
                                               loom_type_t type,
                                               uint32_t reduction_packet_width,
                                               loom_value_id_t* out_result);

// Evaluates one binary operation on widened FP8 operands and rounds to the
// source format. The finite recipe handles exceptional classes in integer
// lanes.
iree_status_t loom_math_build_fp8_arithmetic(
    loom_builder_t* builder, const loom_op_t* op,
    const loom_target_math_query_t* query, loom_target_math_recipe_t recipe,
    const loom_value_id_t wide_operands[2], loom_value_id_t* out_result);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_MATH_NARROW_ARITHMETIC_H_
