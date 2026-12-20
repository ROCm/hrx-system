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
  uint16_t direct;
  // Jump when the tested word is zero.
  uint16_t zero;
  // Jump when the tested word is nonzero.
  uint16_t nonzero;
  // Word comparison producing the predicate for equality to zero.
  uint16_t eqz;
  // Word comparison producing the predicate for inequality to zero.
  uint16_t nez;
} loom_aie_branch_forms_t;

typedef struct loom_aie_branch_t {
  // Native descriptor selected for this transfer.
  uint16_t descriptor_ordinal;
  // Destination in scheduled block order.
  uint16_t target_block_index;
} loom_aie_branch_t;

typedef struct loom_aie_branches_t {
  // Zero, one or two jumps in issue order.
  loom_aie_branch_t values[2];
  // Allocated value tested by the first jump when it is conditional.
  uint32_t condition_value_ordinal;
  // Number of transfers remaining after fallthrough selection.
  uint8_t count;
  // The first packet is a word comparison absorbed by the transfer.
  bool folded_compare;
} loom_aie_branches_t;

// Selects transfers in block order. The preceding block's selection allows
// a direct backedge to use the same word test after its parallel moves.
loom_aie_branches_t loom_aie_select_branches(
    loom_aie_branch_forms_t forms, const loom_low_schedule_table_t* schedule,
    const loom_low_packet_view_t* terminator,
    const loom_aie_branches_t* previous);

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
