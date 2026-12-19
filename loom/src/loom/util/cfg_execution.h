// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Execution-frequency uncertainty over retained CFG control dependence.

#ifndef LOOM_UTIL_CFG_EXECUTION_H_
#define LOOM_UTIL_CFG_EXECUTION_H_

#include "iree/base/bitmap.h"
#include "loom/util/cfg_control.h"
#include "loom/util/cfg_loop_nest.h"

#ifdef __cplusplus
extern "C" {
#endif

// Returns true when |block_index| selects a control alternative whose
// execution frequency is modeled independently by the caller.
typedef bool (*loom_cfg_execution_selector_is_modeled_fn_t)(
    const void* user_data, uint16_t block_index);

typedef struct loom_cfg_execution_selector_model_t {
  // Selector classification callback, or NULL when no selector is modeled.
  loom_cfg_execution_selector_is_modeled_fn_t is_modeled;
  // Caller-owned payload passed to |is_modeled|.
  const void* user_data;
} loom_cfg_execution_selector_model_t;

// Classifies blocks whose execution count depends on an unmodeled selector.
// A control alternative that cannot reach a real exit remains unmodeled.
//
// Control alternatives affect the path from their target up to, but excluding,
// the selector's immediate postdominator. Consequently a reconverged block is
// exact again when its enclosing execution count is exact. Modeled selectors,
// such as a fixed-trip loop header, do not introduce uncertainty; their caller
// accounts for the corresponding multiplicity separately.
//
// The returned bitmap has one bit per CFG block and is owned by |arena|.
// Unreachable blocks are unmarked. Classification consumes the retained
// compressed control graph in O(B+C+I) time for B blocks, C control components,
// and I component inputs. O(C) temporary storage is released before return.
iree_status_t loom_cfg_execution_classify_unmodeled_blocks(
    const loom_cfg_control_t* control,
    loom_cfg_execution_selector_model_t selector_model,
    iree_arena_allocator_t* arena, iree_bitmap_t* out_unmodeled_blocks);

// Whole-CFG execution order. Per-block exactness is independent of this proof.
enum loom_cfg_execution_path_e {
  // Some reachable control or loop bound has no complete execution model.
  LOOM_CFG_EXECUTION_PATH_UNPROVEN = 0,
  // A cycle has no representable finite bound. Individual block counts
  // describe completed invocations only.
  LOOM_CFG_EXECUTION_PATH_UNBOUNDED,
  // Only counted loop headers select successors. At least one trip count
  // varies at runtime, but execution order is exact given the trip counts.
  LOOM_CFG_EXECUTION_PATH_VARIABLE_TRIPS,
  // All reachable branches and trip counts are fixed.
  LOOM_CFG_EXECUTION_PATH_FIXED,
};
typedef uint8_t loom_cfg_execution_path_t;

// Execution multiplicity retained for one immutable CFG. Unknown alternatives
// do not discard counts at blocks before their split or after reconvergence.
typedef struct loom_cfg_execution_counts_t {
  // Loop-derived bounds indexed by block, or NULL without a usable model.
  // UINT64_MAX denotes an unknown or overflowing bound.
  const uint64_t* values;
  // Blocks on unmodeled alternatives, including finite variable loop trips.
  // Their values are upper bounds. Unreachable blocks have count zero.
  iree_bitmap_t unmodeled_blocks;
  // Control order of the complete region, including runtime-counted loops.
  loom_cfg_execution_path_t path;
} loom_cfg_execution_counts_t;

// Combines loop bounds with retained control dependence. A true variable_trips
// entry marks a finite upper bound, and NULL means every finite bound is
// exact. An unknown or overflowing bound precludes a whole-path proof.
// storage has graph->block_count entries and outlives the result. NULL control
// requests only the single-path proof. Otherwise the exact enclosing count is
// recovered on return after variable loops and conditional paths reconverge.
// Status carries allocation failure for the uncertainty bitmap.
iree_status_t loom_cfg_execution_counts_calculate(
    const loom_cfg_loop_nest_t* loops, const uint64_t* trip_bounds,
    const bool* variable_trips, const loom_cfg_control_t* control,
    iree_arena_allocator_t* arena, uint64_t* storage,
    loom_cfg_execution_counts_t* out_counts);

// Returns the number of visits on every completed invocation, or UINT64_MAX
// if it varies or is unknown. This does not prove the invocation returns.
static inline uint64_t loom_cfg_execution_count_on_return(
    const loom_cfg_execution_counts_t* counts, uint16_t block_index) {
  if (!counts->values ||
      (counts->unmodeled_blocks.bit_count &&
       iree_bitmap_test(counts->unmodeled_blocks, block_index))) {
    return UINT64_MAX;
  }
  return counts->values[block_index];
}

// Progress proofs also require every reachable loop to have a finite bound.
static inline bool loom_cfg_execution_count_is_exact(
    const loom_cfg_execution_counts_t* counts, uint16_t block_index) {
  return counts->path != LOOM_CFG_EXECUTION_PATH_UNBOUNDED &&
         loom_cfg_execution_count_on_return(counts, block_index) != UINT64_MAX;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_UTIL_CFG_EXECUTION_H_
