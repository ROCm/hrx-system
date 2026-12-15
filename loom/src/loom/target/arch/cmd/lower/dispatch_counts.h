// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Physical workgroup-count placement for portable command dispatches.

#ifndef LOOM_TARGET_ARCH_CMD_LOWER_DISPATCH_COUNTS_H_
#define LOOM_TARGET_ARCH_CMD_LOWER_DISPATCH_COUNTS_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/error/emitter.h"
#include "loom/ir/ir.h"
#include "loom/runtime/command/program.h"
#include "loom/target/arch/cmd/lower/launch_count_realization.h"
#include "loom/target/arch/cmd/lower/schedule.h"
#include "loom/target/types.h"
#include "loom/util/fact_table.h"

#ifdef __cplusplus
extern "C" {
#endif

// One row per schedule command. Indirect counts remain in the schedule's
// source view. Only direct counts need a separately materialized payload.
typedef struct loom_cmd_dispatch_count_t {
  // XYZ counts for direct dispatches and pipeline launches.
  loom_target_dispatch_workgroup_count_t direct;
  // Domains joined before this command, or zero inside a wave.
  loom_cmd_program_dependency_t dependency;
} loom_cmd_dispatch_count_t;

// Places count sources and computes wave dependencies in schedule order.
// Generated storage is published after its producer and ordered for reuse
// after its final reader. Authored writable views may change between waves.
//
// Rows are allocated from |arena| in schedule command order. User-authored
// contract failures emit diagnostics, set |out_valid| to false, and return OK.
// Infrastructure failures return non-OK.
iree_status_t loom_cmd_dispatch_count_table_build(
    loom_module_t* module, const loom_cmd_schedule_plan_t* schedule,
    const loom_cmd_launch_count_realization_t* realization,
    const loom_value_fact_table_t* facts,
    iree_diagnostic_emitter_t diagnostic_emitter, iree_arena_allocator_t* arena,
    bool* out_valid, const loom_cmd_dispatch_count_t** out_counts);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_CMD_LOWER_DISPATCH_COUNTS_H_
