// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Placement of direct branch inputs with shared required storage.

#ifndef LOOM_CODEGEN_LOW_ALLOCATION_BRANCH_INPUTS_H_
#define LOOM_CODEGEN_LOW_ALLOCATION_BRANCH_INPUTS_H_

#include "loom/codegen/low/allocation/target_constraints.h"
#include "loom/codegen/low/placement.h"
#include "loom/util/cfg_graph.h"

#ifdef __cplusplus
extern "C" {
#endif

// Borrowed facts for choosing branch inputs before indexing placement.
typedef struct loom_low_branch_inputs_t {
  // Direct branch relations in operation and operand order.
  loom_low_placement_relation_t* const* rows;
  // Number of entries in rows.
  uint32_t count;
  // Required physical storage owner of each value.
  const loom_value_ordinal_t* owners;
  // Unprefixed result ranges. Start is one plus a live-through ordinal or zero.
  const loom_low_placement_relation_range_t* arguments;
  // Content version of each required alias or INVALID if independent.
  const loom_value_ordinal_t* versions;
  // Prefix offsets of values in the unit identity forest.
  const uint32_t* unit_starts;
  // Transparent per-unit identities, compressed and extended during selection.
  uint32_t* unit_origins;
} loom_low_branch_inputs_t;

// Records the first change of participating lanes in each block during
// scheduled packet collection. A narrowing write cannot activate other lanes.
// The first replacement allocates the function's scratch table.
typedef struct loom_low_branch_mask_t loom_low_branch_mask_t;
iree_status_t loom_low_branch_mask_record_replacement(
    const loom_cfg_graph_t* graph, const loom_op_t* op,
    iree_arena_allocator_t* scratch_arena, loom_low_branch_mask_t** masks);

// Records an implicit input for block arguments sharing required storage
// with a value read by incoming lanes. Borrows the source starts as scratch.
// Returns whether the zeroed result ranges now contain any inputs.
bool loom_low_branch_inputs_index_live_through(
    const loom_liveness_analysis_t* liveness, const loom_cfg_graph_t* graph,
    const loom_low_descriptor_set_t* descriptors, loom_low_branch_mask_t* masks,
    const loom_value_ordinal_t* owners,
    loom_low_placement_relation_range_t* sources,
    loom_low_placement_relation_range_t* arguments);

// Selects one provider per destination on each edge and checks that distinct
// required inputs can coexist. The unprefixed source ranges are scratch.
// Each count initially names the last required source ordinal plus one, or
// zero for a destination that has no required inputs.
iree_status_t loom_low_branch_inputs_select(
    const loom_low_branch_inputs_t* inputs,
    const loom_liveness_analysis_t* liveness,
    loom_low_allocation_target_constraints_t* constraints,
    loom_low_placement_relation_range_t* ranges,
    iree_arena_allocator_t* scratch_arena, uint32_t* out_shared_input_count);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_ALLOCATION_BRANCH_INPUTS_H_
