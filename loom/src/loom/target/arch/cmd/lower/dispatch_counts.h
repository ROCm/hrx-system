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
#include "loom/target/arch/cmd/lower/issue_program.h"
#include "loom/target/arch/cmd/lower/schedule.h"
#include "loom/target/types.h"
#include "loom/util/fact_table.h"

#ifdef __cplusplus
extern "C" {
#endif

// Placement of one dispatch's physical workgroup-count payload.
typedef enum loom_cmd_dispatch_count_kind_e {
  // All dimensions are exact unsigned 32-bit artifact values.
  LOOM_CMD_DISPATCH_COUNT_KIND_DIRECT = 0,
  // An immutable parameter view supplies a tuple stable throughout execution.
  LOOM_CMD_DISPATCH_COUNT_KIND_INDIRECT_STATIC = 1,
  // An invocation or transient view supplies the tuple at dispatch issue.
  LOOM_CMD_DISPATCH_COUNT_KIND_INDIRECT_DYNAMIC = 2,
  // The issuer's host launch-count table supplies the tuple. Its values are
  // computed before issue from the root's issue scalars.
  LOOM_CMD_DISPATCH_COUNT_KIND_HOST = 3,
} loom_cmd_dispatch_count_kind_t;

// One resolved workgroup-count placement in schedule command order.
typedef struct loom_cmd_dispatch_count_t {
  // Placement selecting the populated payload member.
  loom_cmd_dispatch_count_kind_t kind;
  union {
    // Exact workgroup count when |kind| is DIRECT.
    loom_target_dispatch_workgroup_count_t direct;
    // Source view when |kind| is either INDIRECT kind.
    loom_value_id_t indirect_source_value;
    // Dense tuple slot in the host launch-count table when |kind| is HOST.
    uint32_t host_slot;
  } payload;
} loom_cmd_dispatch_count_t;

// Count values assigned to host launch-count slots, in slot order.
typedef struct loom_cmd_dispatch_count_host_slots_t {
  // Three source values per slot (X, Y, Z). LOOM_VALUE_ID_INVALID denotes an
  // omitted dimension of one.
  loom_value_id_t* values;
  // Number of slots; |values| holds three entries per slot.
  uint32_t slot_count;
} loom_cmd_dispatch_count_host_slots_t;

// Classifies physical workgroup-count placement for every scheduled dispatch.
//
// Configured dispatches and pipeline launches receive count rows; timestamp
// commands do not dispatch work and leave their rows unpopulated. Exact
// scalar tuples become direct artifact metadata. Exactly placed views rooted in
// immutable parameters remain static indirect. Views rooted in caller-supplied
// buffers or command buffer.alloca storage use dynamic indirect fetches because
// commands may write them during execution. Only command buffer.alloca storage
// requires an earlier execution wave: caller-supplied counts may already be
// initialized before the program begins. No kernel implementation or
// launch-configuration body is inspected or cloned.
//
// With a non-NULL |issue_analysis|, a direct dispatch whose non-exact counts
// are all issue values becomes HOST and receives the next slot in
// |out_host_slots|. Without one, non-exact direct counts remain an authored
// error.
//
// Rows are allocated from |arena| in schedule command order. User-authored
// contract failures emit diagnostics, set |out_valid| to false, and return OK.
// Infrastructure failures return non-OK.
iree_status_t loom_cmd_dispatch_count_table_build(
    const loom_module_t* module, const loom_cmd_schedule_plan_t* schedule,
    const loom_value_fact_table_t* facts,
    loom_cmd_issue_analysis_t* issue_analysis,
    iree_diagnostic_emitter_t diagnostic_emitter, iree_arena_allocator_t* arena,
    bool* out_valid, const loom_cmd_dispatch_count_t** out_counts,
    loom_cmd_dispatch_count_host_slots_t* out_host_slots);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_CMD_LOWER_DISPATCH_COUNTS_H_
