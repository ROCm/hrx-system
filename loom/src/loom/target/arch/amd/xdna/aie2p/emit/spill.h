// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Native stack traffic for the shared allocator's retained spill decisions.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_EMIT_SPILL_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_EMIT_SPILL_H_

#include "loom/codegen/low/allocation_materialization.h"

#ifdef __cplusplus
extern "C" {
#endif

// Plans native transfers and extends the append-only stack projection supplied
// in user_data as loom_aie2p_stack_layout_t. Recipe storage belongs to arena;
// the stack projection outlives all allocation repair batches.
iree_status_t loom_aie2p_spill_plan(
    void* user_data, const loom_low_allocation_table_t* table,
    const loom_low_allocation_spill_plan_t* spill_plans,
    iree_host_size_t spill_plan_count,
    const loom_low_spill_materialization_plan_t* materialization_plan,
    iree_arena_allocator_t* arena, iree_diagnostic_emitter_t emitter,
    bool* out_accepted,
    loom_low_spill_materialization_traffic_plan_t* out_plan);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_EMIT_SPILL_H_
