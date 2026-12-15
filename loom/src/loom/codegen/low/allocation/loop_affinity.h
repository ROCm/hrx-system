// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_CODEGEN_LOW_ALLOCATION_LOOP_AFFINITY_H_
#define LOOM_CODEGEN_LOW_ALLOCATION_LOOP_AFFINITY_H_

#include "iree/base/internal/arena.h"
#include "loom/analysis/liveness.h"
#include "loom/codegen/low/allocation/storage_lease.h"
#include "loom/codegen/low/allocation/table.h"
#include "loom/codegen/low/placement.h"
#include "loom/util/cfg_loop_nest.h"

#ifdef __cplusplus
extern "C" {
#endif

// Marks conditional replacements that can prefer the same locations as the
// unchanged arm of a loop. Run once with final storage lifetimes and leases,
// before assigning registers. The preference grants no permission to overlap.
// For pending ordered reloads, retain the proven reader paths in |arena|
// until the final edge-copy groups are built. Other functions need no index.
iree_status_t loom_low_allocation_mark_loop_updates(
    const loom_cfg_loop_nest_t* loops, const loom_liveness_analysis_t* liveness,
    const loom_low_allocation_storage_lease_state_t* leases,
    loom_low_placement_table_t* placement, iree_arena_allocator_t* arena,
    const loom_low_loop_reload_readers_t** out_reload_readers_by_block);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_ALLOCATION_LOOP_AFFINITY_H_
