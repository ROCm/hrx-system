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
  // Content version of each required alias or INVALID if independent.
  const loom_value_ordinal_t* versions;
  // Prefix offsets of values in the unit identity forest.
  const uint32_t* unit_starts;
  // Transparent per-unit identities, compressed and extended during selection.
  uint32_t* unit_origins;
} loom_low_branch_inputs_t;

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
