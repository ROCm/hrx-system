// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Handoff of native result registers to groups of loop-carried scalar lanes.

#ifndef LOOM_CODEGEN_LOW_ALLOCATION_LOOP_EDGE_PROJECTION_H_
#define LOOM_CODEGEN_LOW_ALLOCATION_LOOP_EDGE_PROJECTION_H_

#include "loom/codegen/low/allocation/loop_edge_assignment.h"

#ifdef __cplusplus
extern "C" {
#endif

// Translates fully supplied header components together, leaving native
// producers at their selected register locations. Returns the number of newly
// satisfied backedge scalar handoffs. An infeasible transaction changes no
// assignments.
iree_status_t loom_low_allocation_loop_edge_project_native_results(
    loom_low_allocation_loop_edge_relocation_state_t* state,
    const loom_block_t* header, const loom_op_t* backedge,
    const loom_low_placement_relation_t* const* edges,
    iree_host_size_t* out_count);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_ALLOCATION_LOOP_EDGE_PROJECTION_H_
