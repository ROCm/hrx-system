// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_SCHEDULE_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_SCHEDULE_H_

#include "loom/target/arch/amd/xdna/aie4/layout.h"
#include "loom/target/arch/amd/xdna/array/invocation.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_aie4_scope_t {
  // Unfinished strands of an owner or unfinished children of a group.
  iree_host_size_t pending;
  // Participating columns of this owner or its descendants.
  uint32_t columns;
  union {
    // First child still eligible to run in a serial group.
    iree_host_size_t child;
    // Innermost ordered child containing this owner, or root zero.
    iree_host_size_t activation;
  };
} loom_aie4_scope_t;

// Compile-time admission to a finite array program. FIFO credits within
// the admitted set continue to order individual transfers and core runs.
typedef struct loom_aie4_schedule_t {
  // Bound source occurrence and lifetime identities.
  const loom_pipeline_invocations_t* invocations;
  // Progress indexed by lifetime node. NULL for a concurrent graph.
  loom_aie4_scope_t* scopes;
  // Eligible worker ordinals, or NULL for the complete worker inventory.
  iree_host_size_t* workers;
  // Number of eligible workers.
  iree_host_size_t count;
  // Whether a join changed the eligible set or its SRAM reservations.
  bool changed;
  // All strand actions and their FIFO credits are local to one controller.
  bool independent_columns;
  // A remote ordered successor becomes eligible in the next sweep.
  bool join_columns;
  // End of live construction storage below each core's private stack.
  uint32_t resident_bytes[LOOM_AIE4_TILE_LIMIT];
  // End of live construction storage below automatic column DMA buffers.
  uint32_t column_bytes[LOOM_AIE4_COLUMN_LIMIT];
} loom_aie4_schedule_t;

// Allocates progress only for invocations with ordered child lifetimes.
iree_status_t loom_aie4_schedule_initialize(
    const loom_pipeline_invocations_t* invocations,
    const loom_pipeline_realization_inventory_t* inventory,
    const loom_xdna_array_family_t* family, bool column_programs,
    iree_arena_allocator_t* arena, loom_aie4_schedule_t* out_schedule);

static inline iree_host_size_t loom_aie4_scope_owner(
    const loom_aie4_schedule_t* schedule, iree_host_size_t worker) {
  const loom_pipeline_invocations_t* invocations = schedule->invocations;
  const iree_host_size_t owner =
      invocations->workers[worker].invocation->ordinal;
  return invocations->lifetimes.owners[owner];
}

// A native stream starts and retires with the core. A serial join must
// never separate the issuing strands from that core.
static inline iree_host_size_t loom_aie4_schedule_activation(
    const loom_aie4_schedule_t* schedule, iree_host_size_t worker) {
  if (!schedule->scopes) {
    return 0;
  }
  return schedule->scopes[loom_aie4_scope_owner(schedule, worker)].activation;
}

// Includes one strand that advances independently of other workers.
void loom_aie4_schedule_include(loom_aie4_schedule_t* schedule,
                                iree_host_size_t worker, uint32_t column);

// Moves past completed children and admits concurrent siblings, preserving
// the SRAM of a parent until all of its children have completed.
void loom_aie4_schedule_advance(
    loom_aie4_schedule_t* schedule,
    const loom_pipeline_realization_inventory_t* inventory,
    const loom_xdna_array_family_t* family);

// Closes a strand at the end of its last controller or core action.
void loom_aie4_schedule_finish(loom_aie4_schedule_t* schedule,
                               iree_host_size_t worker);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_SCHEDULE_H_
