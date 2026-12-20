// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Removal of unobserved CFG state, including closed recurrence cycles.

#ifndef LOOM_TRANSFORMS_CFG_DEAD_STATE_H_
#define LOOM_TRANSFORMS_CFG_DEAD_STATE_H_

#include "loom/ir/local_value_domain.h"
#include "loom/rewrite/rewriter.h"
#include "loom/util/cfg_graph.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum loom_dead_state_op_kind_e {
  // Execution must remain independently of result demand.
  LOOM_DEAD_STATE_OP_ROOT = 0,
  // Execution may disappear when all its result dependencies disappear.
  LOOM_DEAD_STATE_OP_VALUE,
  // Execution only constructs, copies, borrows, or retires handles.
  LOOM_DEAD_STATE_OP_LIFETIME,
  // Otherwise removable execution consumes a managed input obligation.
  LOOM_DEAD_STATE_OP_CONSUMING,
} loom_dead_state_op_kind_t;

// Classifies verified operation semantics, independently of current use counts.
typedef loom_dead_state_op_kind_t (*loom_dead_state_classify_fn_t)(
    void* user_data, const loom_module_t* module, const loom_op_t* op);

// Source-op classification from declared effects and ownership metadata.
loom_dead_state_op_kind_t loom_dead_state_classify_op(
    void* user_data, const loom_module_t* module, const loom_op_t* op);

// Eliminates dead state when the caller has no retained graph for the region.
iree_status_t loom_cfg_eliminate_dead_region_state(
    loom_module_t* module, loom_region_t* region, iree_arena_allocator_t* arena,
    loom_dead_state_classify_fn_t classify, void* user_data,
    iree_host_size_t* out_removed_arguments,
    iree_host_size_t* out_removed_operations);

// Connects lifetime obligations through bookkeeping, consuming applications,
// and managed branch arguments. Traces observable demand backward through
// producers and incoming arguments, preserving every connected obligation of
// a live value. Removes the closed unused state without changing control flow.
// Borrows the current CFG and acquired function-local value domain;
// the caller refreshes CFG facts after a changed result. Entry arguments,
// effects, branch decisions, and nested region captures retain their meaning.
iree_status_t loom_cfg_eliminate_dead_state(
    loom_rewriter_t* rewriter, const loom_cfg_graph_t* graph,
    const loom_local_value_domain_t* domain,
    loom_dead_state_classify_fn_t classify, void* user_data,
    iree_host_size_t* out_removed_arguments,
    iree_host_size_t* out_removed_operations);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_CFG_DEAD_STATE_H_
