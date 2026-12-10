// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Function-local state and storage checks shared by loop-edge relocations.

#ifndef LOOM_CODEGEN_LOW_ALLOCATION_LOOP_EDGE_ASSIGNMENT_H_
#define LOOM_CODEGEN_LOW_ALLOCATION_LOOP_EDGE_ASSIGNMENT_H_

#include "loom/codegen/low/allocation/edge_alias.h"
#include "loom/codegen/low/allocation/loop_edge_relocation.h"
#include "loom/codegen/low/allocation/relocation_group.h"
#include "loom/codegen/low/allocation/write_interference.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_low_allocation_loop_edge_candidate_t {
  // Assignment table index of the loop-header destination.
  uint32_t destination_assignment_index;
  // Assignment table index of the selected backedge source.
  uint32_t source_assignment_index;
  // Destination assignment with the proposed source location.
  loom_low_allocation_assignment_t assignment;
} loom_low_allocation_loop_edge_candidate_t;

typedef struct loom_low_allocation_loop_edge_relocation_state_t {
  // Caller-provided immutable and mutable allocation state.
  const loom_low_allocation_loop_edge_relocation_context_t* context;
  // Header-local scratch reset after each relocation attempt.
  iree_arena_allocator_t* scratch_arena;
  // Assignment lookup over context assignments.
  loom_low_allocation_assignment_map_t assignment_map;
  // Reusable path-sensitive consumption query for the function body.
  loom_consumption_region_query_t consumption_query;
  // Coalesced non-edge components retained before any header relocation.
  loom_low_allocation_relocation_groups_t groups;
  // Complete simultaneous location proposal checked before committing writes.
  loom_low_allocation_write_proposal_t write_proposal;
} loom_low_allocation_loop_edge_relocation_state_t;

// Returns the path-sensitive handoff proof context for this function body.
loom_low_allocation_edge_alias_context_t
loom_low_allocation_loop_edge_alias_context(
    loom_low_allocation_loop_edge_relocation_state_t* state);

// Checks the register-class capacity and alignment of a proposed member.
iree_status_t loom_low_allocation_loop_edge_member_fits(
    const loom_low_allocation_loop_edge_relocation_context_t* context,
    const loom_liveness_interval_t* interval,
    const loom_low_allocation_assignment_t* proposed, bool* out_fits);

// Checks fixed, reserved and asynchronously owned storage at the new location.
// Ignored values apply only to fixed register ownership. A semantic handoff
// cannot shorten an asynchronous lease.
bool loom_low_allocation_loop_edge_storage_conflicts(
    const loom_low_allocation_loop_edge_relocation_context_t* context,
    const loom_low_allocation_assignment_t* proposed,
    const loom_value_id_t* ignored_fixed_values,
    iree_host_size_t ignored_fixed_value_count);

// Checks all enabled translations and evictions in one destructive-write
// proposal.
bool loom_low_allocation_loop_edge_write_conflicts(
    loom_low_allocation_loop_edge_relocation_state_t* state,
    const loom_low_allocation_loop_edge_candidate_t* candidates,
    iree_host_size_t candidate_count, const uint8_t* enabled,
    const loom_low_allocation_assignment_t* evictions,
    iree_host_size_t eviction_count);

// Translates each member of the destination component by the same displacement.
void loom_low_allocation_loop_edge_relocation_apply_candidate(
    const loom_low_allocation_loop_edge_relocation_state_t* state,
    const loom_low_allocation_loop_edge_candidate_t* candidate);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_ALLOCATION_LOOP_EDGE_ASSIGNMENT_H_
