// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Placement-driven interval coalescing during low allocation.

#ifndef LOOM_CODEGEN_LOW_ALLOCATION_COALESCING_H_
#define LOOM_CODEGEN_LOW_ALLOCATION_COALESCING_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/analysis/consumption.h"
#include "loom/analysis/liveness.h"
#include "loom/codegen/low/allocation/assignment.h"
#include "loom/codegen/low/allocation/assignment_map.h"
#include "loom/codegen/low/allocation/search.h"
#include "loom/codegen/low/allocation/target_constraints.h"
#include "loom/codegen/low/placement.h"
#include "loom/ir/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

struct loom_low_schedule_table_t;
struct loom_low_allocation_concat_affinity_t;

// Commits an optional coalesced assignment whose location already fits its
// register class capacity and lifetime. The callback acquires that storage,
// records required lease releases, and publishes attached leases and active-set
// state using the retained storage lifetime.
typedef iree_status_t (*loom_low_allocation_coalescing_append_assignment_fn_t)(
    void* user_data, const loom_low_allocation_assignment_t* assignment,
    const loom_value_id_t* ignored_storage_lease_value_ids,
    uint16_t ignored_storage_lease_value_count);

// Attempts to relocate the sole active assignment blocking |assignment|
// without extending the ordinary fallback's register footprint. A true result
// guarantees that |assignment| is legal; false leaves all assignments
// unchanged.
typedef iree_status_t (
    *loom_low_allocation_coalescing_try_relocate_blocker_fn_t)(
    void* user_data, const loom_liveness_interval_t* interval,
    const loom_low_allocation_assignment_t* assignment,
    const loom_value_id_t* ignored_value_ids, uint16_t ignored_value_count,
    const loom_value_id_t* ignored_storage_lease_value_ids,
    uint16_t ignored_storage_lease_value_count, bool* out_relocated);

typedef iree_status_t (*loom_low_allocation_coalescing_consumption_query_fn_t)(
    void* user_data, const loom_region_t* region,
    loom_consumption_region_query_t** out_query);

// Published branch inputs of multiway joins during one allocation attempt.
typedef struct loom_low_allocation_branch_sources_t {
  // Assigned prefix length in each result ordinal's placement range.
  uint32_t* counts_by_result;
  // Incoming branch relation indices in assignment order within each range.
  uint32_t* relation_indices;
} loom_low_allocation_branch_sources_t;

typedef struct loom_low_allocation_coalescing_context_t {
  // Arena used for temporary coalescing scratch.
  iree_arena_allocator_t* arena;
  // Liveness facts for the allocated low function body.
  const loom_liveness_analysis_t* liveness;
  // Optional final schedule defining |liveness|'s top-level operation order.
  const struct loom_low_schedule_table_t* schedule;
  // Function-local placement relations.
  const loom_low_placement_table_t* placement;
  // Unique concat-chain spans retained after optional alias refinement.
  const struct loom_low_allocation_concat_affinity_t* concat_affinity;
  // Target storage budgets, fixed values, and reserved ranges.
  loom_low_allocation_target_constraints_t* target_constraints;
  // Current assignment lookup table.
  const loom_low_allocation_assignment_map_t* assignment_map;
  // Branch inputs in assignment order, or NULL for binary joins only.
  const loom_low_allocation_branch_sources_t* branch_sources;
  // Concrete location search context at the current interval.
  loom_low_allocation_search_context_t* search_context;
  // Callback that commits one coalesced assignment.
  loom_low_allocation_coalescing_append_assignment_fn_t append_assignment;
  // Callback that may relocate one independent blocker for a concat source.
  loom_low_allocation_coalescing_try_relocate_blocker_fn_t try_relocate_blocker;
  // Callback that lazily returns the function consumption query.
  loom_low_allocation_coalescing_consumption_query_fn_t consumption_query;
  // Opaque caller state passed to callbacks.
  void* user_data;
} loom_low_allocation_coalescing_context_t;

// Attempts to assign a low.concat source interval using already-known concat,
// sibling-source, or branch-destination storage.
iree_status_t loom_low_allocation_coalescing_assign_concat_source_interval(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval, bool* out_assigned);

// Attempts to assign an interval using structural placement relations. Direct
// transfers prefer their source storage; composite and control-flow results
// prefer an already assigned edge destination before their incoming storage.
iree_status_t loom_low_allocation_coalescing_assign_structural_interval(
    loom_low_allocation_coalescing_context_t* context,
    const loom_liveness_interval_t* interval, bool* out_assigned);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_ALLOCATION_COALESCING_H_
