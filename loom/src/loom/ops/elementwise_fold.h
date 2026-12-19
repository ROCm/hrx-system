// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_OPS_ELEMENTWISE_FOLD_H_
#define LOOM_OPS_ELEMENTWISE_FOLD_H_

#include "loom/ops/combining_kind.h"
#include "loom/ops/op_defs.h"

#ifdef __cplusplus
extern "C" {
#endif

// Builds a fused multiply-add when a single-use product and the target both
// permit contraction. Applies to scalar and vector arithmetic.
iree_status_t loom_addf_build_contraction(loom_op_t* op,
                                          loom_rewriter_t* rewriter,
                                          loom_value_id_t* out_value);

// Combines ordered integer comparisons selecting their own operands into
// scalar, index, or vector extrema. Runs only in source combine, before
// legalization can decompose extrema back into comparisons and selections.
iree_status_t loom_select_combine_integer_extremum(loom_op_t* op,
                                                   loom_rewriter_t* rewriter,
                                                   bool* out_changed);

// Maps scalar and vector integer extrema to their shared combining kind.
// Other operations return LOOM_COMBINING_KIND_COUNT_.
loom_combining_kind_t loom_integer_extremum_kind(loom_op_kind_t op_kind);

// Returns the operand chosen in every lane by an integer minimum or maximum,
// or LOOM_VALUE_ID_INVALID if the operands' ranges allow either ordering.
loom_value_id_t loom_integer_extremum_forwarded_value(
    const loom_op_t* op, const loom_rewriter_t* rewriter, loom_type_t type,
    loom_combining_kind_t kind);

// Forwards a selected input when the arms coincide or the scalar predicate or
// complete lane mask proves one arm.
loom_value_id_t loom_select_forwarded_value(const loom_op_t* op,
                                            const loom_rewriter_t* rewriter);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_OPS_ELEMENTWISE_FOLD_H_
