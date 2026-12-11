// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE_BRANCH_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE_BRANCH_H_

#include "loom/codegen/low/packet.h"
#include "loom/ops/low/ops.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_aie_branch_forms_t {
  // Unconditional jump.
  uint32_t direct;
  // Jump when the tested word is zero.
  uint32_t zero;
  // Jump when the tested word is nonzero.
  uint32_t nonzero;
} loom_aie_branch_forms_t;

typedef struct loom_aie_branch_t {
  // Native descriptor selected for this transfer.
  uint32_t descriptor_ordinal;
  // Destination in scheduled block order.
  uint32_t target_block_index;
} loom_aie_branch_t;

typedef struct loom_aie_branches_t {
  // Zero, one or two jumps in issue order.
  loom_aie_branch_t values[2];
  // Number of transfers remaining after fallthrough selection.
  uint8_t count;
} loom_aie_branches_t;

// Low places parallel argument moves on direct edges. Either arm of a
// conditional transfer can fall through to the next scheduled block.
static inline loom_aie_branches_t loom_aie_select_branches(
    loom_aie_branch_forms_t forms, const loom_low_schedule_table_t* schedule,
    const loom_low_packet_view_t* terminator) {
  const loom_op_t* op = terminator->node->op;
  const uint32_t next = terminator->node->block_index + 1;
  loom_aie_branches_t branches = {0};
  uint32_t target;
  if (loom_low_cond_br_isa(op)) {
    const uint32_t taken =
        loom_low_packet_block_index(schedule, loom_low_cond_br_true_dest(op));
    target =
        loom_low_packet_block_index(schedule, loom_low_cond_br_false_dest(op));
    if (taken != target) {
      if (taken == next) {
        branches.values[branches.count++] =
            (loom_aie_branch_t){forms.zero, target};
        return branches;
      }
      branches.values[branches.count++] =
          (loom_aie_branch_t){forms.nonzero, taken};
    }
  } else {
    target = loom_low_packet_block_index(schedule, loom_direct_branch_dest(op));
  }
  if (target != next) {
    branches.values[branches.count++] =
        (loom_aie_branch_t){forms.direct, target};
  }
  return branches;
}

typedef struct loom_aie_counted_loop_t {
  // Exact positive body executions. Zero keeps the software branches.
  uint32_t trip_count;
  // Elidable comparison immediately following the dedicated preheader.
  uint16_t header_block_index;
  // Straight-line latch immediately preceding the continuation.
  uint16_t body_block_index;
} loom_aie_counted_loop_t;

// Selects a loop whose header can be replaced by an immediate counter and
// whose latch falls through on the final iteration. The core must also admit
// the count encoding, body instructions, issue timing and address layout.
loom_aie_counted_loop_t loom_aie_select_counted_loop(
    const loom_low_schedule_table_t* schedule,
    const loom_cfg_natural_loop_t* loop);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE_BRANCH_H_
