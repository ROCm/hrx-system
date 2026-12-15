// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Placement of AMDGPU waits on loop entry and for loop-carried loads.

#ifndef LOOM_TARGET_ARCH_AMDGPU_PLANNING_WAIT_LOOP_H_
#define LOOM_TARGET_ARCH_AMDGPU_PLANNING_WAIT_LOOP_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/codegen/low/schedule/types.h"
#include "loom/target/arch/amdgpu/planning/wait_completion.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_amdgpu_wait_loop_t loom_amdgpu_wait_loop_t;

// Reader sites of ordered inputs reloaded on one arm of a loop. No reload
// or control-flow merge can intervene within the proven reader path.
typedef struct loom_amdgpu_wait_loop_reload_t {
  // First block on the guaranteed path.
  uint16_t first_block;
  // Exclusive block limit, or zero when this block issues no such reload.
  uint16_t block_limit;
  // First actual reader, or LOOM_LOW_SCHEDULE_NODE_NONE.
  uint32_t first_reader;
  // Last producer in issue order needed by the first reader.
  uint32_t first_wait_ordinal;
  // First reader needing a later issue, or LOOM_LOW_SCHEDULE_NODE_NONE.
  uint32_t later_reader;
} loom_amdgpu_wait_loop_reload_t;

// Visits real result dependencies in consumer schedule order. Keeps the
// first reader's partial wait and collects the remaining reload demands at
// the next reader requiring progress. All sites retain the true producers.
uint32_t loom_amdgpu_wait_loop_reload_consumer(
    loom_amdgpu_wait_loop_reload_t* reload, uint32_t producer_ordinal,
    uint32_t consumer_block, uint32_t consumer_node);

typedef enum loom_amdgpu_wait_loop_cyclic_frontier_flag_bits_e {
  // The block has a proven upper bound on its incoming pending suffix.
  LOOM_AMDGPU_WAIT_LOOP_CYCLIC_FRONTIER_FLAG_VALID = 1u << 0,
} loom_amdgpu_wait_loop_cyclic_frontier_flag_bits_t;
typedef uint8_t loom_amdgpu_wait_loop_cyclic_frontier_flags_t;

// One stable incoming counter epoch derived for a canonical loop block.
// The trailing producer list bounds the pending suffix on each backedge.
// Partial waits may retire a prefix without invalidating the bound or order.
typedef struct loom_amdgpu_wait_loop_cyclic_frontier_t {
  // Bound validity flags. A valid frontier may have no outstanding work.
  loom_amdgpu_wait_loop_cyclic_frontier_flags_t flags;
  // First scheduled ordinal in the trailing producer epoch.
  uint32_t producer_start_ordinal;
  // Upper bound on outstanding packets entering the next block execution.
  uint32_t outstanding_count;
  // Upper bound on outstanding writes entering the next block execution.
  uint32_t outstanding_write_count;
  // Upper bound on outstanding workgroup accesses entering the next execution.
  uint32_t outstanding_workgroup_access_count;
} loom_amdgpu_wait_loop_cyclic_frontier_t;

// Transient AMDGPU eligibility and ancestor index over the schedule's preserved
// canonical loop forest. Unsupported target-low edge shapes remain valid but
// produce no relocation target.
typedef struct loom_amdgpu_wait_loop_analysis_t {
  // Schedule whose CFG and node table are analyzed.
  const loom_low_schedule_table_t* schedule;
  // Canonical loop records in header order.
  const loom_amdgpu_wait_loop_t* loops;
  // Binary-lifted valid ancestor loop indices.
  const uint32_t* valid_ancestor_loops;
  // Number of canonical loop records.
  iree_host_size_t loop_count;
} loom_amdgpu_wait_loop_analysis_t;

// Builds target eligibility and a bounded ancestor index in |arena| from the
// function model's preserved loop forest. Construction takes O(16L) time and
// storage for L candidate loops. Acyclic schedules perform no allocations and
// return an empty analysis.
iree_status_t loom_amdgpu_wait_loop_analysis_initialize(
    const loom_low_schedule_table_t* schedule, iree_arena_allocator_t* arena,
    loom_amdgpu_wait_loop_analysis_t* out_analysis);

// Returns the dedicated preheader that safely dominates |consumer_node| and
// follows |producer_node|, choosing the outermost eligible loop. Returns
// UINT16_MAX when the dependency must remain at its exact consumer. Queries
// perform at most 16 ancestor probes independent of loop nesting depth.
uint16_t loom_amdgpu_wait_loop_analysis_preheader(
    const loom_amdgpu_wait_loop_analysis_t* analysis, uint32_t producer_node,
    uint32_t consumer_node);

// Returns the innermost supported canonical loop whose cyclic execution places
// |producer_node| after |consumer_node| in schedule order. The returned
// interval remains owned by the schedule. Returns NULL when the dependency is
// forward within one iteration or the enclosing loop shape is not eligible for
// target wait relocation.
const loom_cfg_loop_interval_t* loom_amdgpu_wait_loop_analysis_cyclic_interval(
    const loom_amdgpu_wait_loop_analysis_t* analysis, uint32_t producer_node,
    uint32_t consumer_node);

// Derives stable incoming counter epochs for supported canonical loop blocks.
// The returned dense table is indexed by block then AMDGPU counter slot and is
// owned by |arena|. Unsupported counters and loop shapes have zero records and
// retain conservative full-drain behavior in the caller.
iree_status_t loom_amdgpu_wait_loop_analysis_build_cyclic_frontiers(
    const loom_amdgpu_wait_loop_analysis_t* analysis,
    const loom_amdgpu_wait_completion_node_t* nodes,
    const uint32_t* first_dependency_by_consumer,
    const loom_amdgpu_wait_dependency_t* dependencies,
    iree_host_size_t dependency_count, iree_arena_allocator_t* arena,
    const loom_amdgpu_wait_loop_cyclic_frontier_t** out_frontiers);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMDGPU_PLANNING_WAIT_LOOP_H_
