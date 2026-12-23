// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Native AIE2 stack traffic for the shared allocator's retained spill plans.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2_EMIT_SPILL_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2_EMIT_SPILL_H_

#include "loom/codegen/low/allocation_materialization.h"
#include "loom/target/arch/amd/xdna/aie2/emit/stack_frame.h"

#ifdef __cplusplus
extern "C" {
#endif

// Plans native SP-relative transfers and extends the append-only stack
// projection supplied in user_data as loom_aie2_stack_layout_t. Unsupported
// carriers or offsets emit a structured diagnostic and set |out_accepted|
// false without mutating the IR.
iree_status_t loom_aie2_spill_plan(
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

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2_EMIT_SPILL_H_
