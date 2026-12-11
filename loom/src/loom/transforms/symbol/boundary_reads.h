// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_SYMBOL_BOUNDARY_READS_H_
#define LOOM_TRANSFORMS_SYMBOL_BOUNDARY_READS_H_

#include "loom/transforms/symbol/boundary_graph.h"
#include "loom/util/fact_table.h"

#ifdef __cplusplus
extern "C" {
#endif

// Whether a non-call operation depends only on SSA inputs and immutable
// artifact storage. Child operations are checked by the enclosing body walk.
bool loom_boundary_reads_are_invariant(const loom_module_t* module,
                                       const loom_value_fact_table_t* facts,
                                       const loom_op_t* op);

// Reuses dominating read-only calls whose complete local callee summaries
// are invariant. Runs after boundary facts and call signatures have settled.
iree_status_t loom_boundary_reads_reuse_calls(
    const loom_refine_boundaries_graph_t* graph, int64_t* out_eliminated);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_SYMBOL_BOUNDARY_READS_H_
