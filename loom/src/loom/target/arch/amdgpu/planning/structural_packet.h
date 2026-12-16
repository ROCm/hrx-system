// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMDGPU_PLANNING_STRUCTURAL_PACKET_H_
#define LOOM_TARGET_ARCH_AMDGPU_PLANNING_STRUCTURAL_PACKET_H_

#include "iree/base/api.h"
#include "loom/codegen/low/allocation.h"
#include "loom/codegen/low/packet.h"
#include "loom/codegen/low/schedule/types.h"
#include "loom/ops/low/ops.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef enum loom_amdgpu_structural_packet_analysis_flag_bits_e {
  // Treat structural movement as opaque materialization when no allocation
  // table is available.
  LOOM_AMDGPU_STRUCTURAL_PACKET_ANALYSIS_FLAG_REQUIRE_ALLOCATION = 1u << 0,
} loom_amdgpu_structural_packet_analysis_flag_bits_t;
typedef uint32_t loom_amdgpu_structural_packet_analysis_flags_t;

typedef enum loom_amdgpu_structural_packet_flag_bits_e {
  // The op is a structural movement packet such as low.copy/move/slice/concat.
  LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_MOVEMENT = 1u << 0,
  // The packet emits concrete target instructions.
  LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_MATERIALIZES = 1u << 1,
  // The packet forwards dependency-producing values without target work.
  LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_FORWARDS_DEPENDENCIES = 1u << 2,
  // The materialized packet issues at least one vector-ALU instruction.
  LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_USES_VECTOR_ALU = 1u << 3,
  // The materialized packet reads the target-visible SCC state.
  LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_READS_SCC = 1u << 4,
  // The packet transfers control to a retained direct helper and resumes.
  LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_CALL = 1u << 5,
  // Taking the conditional branch skips the packet's final native branch.
  LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_CONDITIONAL_TAIL = 1u << 6,
} loom_amdgpu_structural_packet_flag_bits_t;
typedef uint32_t loom_amdgpu_structural_packet_flags_t;

// Each ordinary row issues once. A saturated scalar cycle issues three SALU
// operations per exchange. The two arms of an SCC guard have identical
// accesses and guaranteed progress, so planning visits just one arm.
typedef enum loom_amdgpu_move_opcode_e {
  LOOM_AMDGPU_MOVE_NATIVE,
  LOOM_AMDGPU_MOVE_REVERSE_PAIR,
  LOOM_AMDGPU_MOVE_REVERSE_WORD,
  LOOM_AMDGPU_MOVE_XOR,
  LOOM_AMDGPU_MOVE_BRANCH_SCC,
  LOOM_AMDGPU_MOVE_RESTORE_SCC,
} loom_amdgpu_move_opcode_t;

typedef struct loom_amdgpu_move_issue_t {
  // Native move or one step of a composed exchange.
  loom_amdgpu_move_opcode_t opcode;
  // Number of ordinary register reads, source first.
  uint8_t read_count;
  // Number of ordinary register writes, destination first.
  uint8_t write_count;
  // First destination and optional second input.
  const loom_low_move_location_t* destination;
  // First input and optional second destination.
  const loom_low_move_location_t* source;
} loom_amdgpu_move_issue_t;

static inline const loom_low_move_location_t* loom_amdgpu_move_issue_read(
    const loom_amdgpu_move_issue_t* issue, uint32_t index) {
  return index == 0 ? issue->source : issue->destination;
}

static inline const loom_low_move_location_t* loom_amdgpu_move_issue_write(
    const loom_amdgpu_move_issue_t* issue, uint32_t index) {
  return index == 0 ? issue->destination : issue->source;
}

// Reversing one aligned pair, then each half, exchanges its words without
// touching SCC. Longer cycles necessarily cross a pair boundary.
static inline bool loom_amdgpu_move_reverses_pair(const loom_low_move_t* move) {
  return move->composed_exchange_count == 1 &&
         (move->destination.location ^ move->source.location) == 1;
}

static inline bool loom_amdgpu_move_guards_scc(const loom_low_move_t* move) {
  return move->preserve_condition && !loom_amdgpu_move_reverses_pair(move);
}

static inline uint32_t loom_amdgpu_move_instruction_count(
    const loom_low_move_t* move) {
  if (!move->composed_exchange_count) {
    return 1;
  }
  // The guard and restore execute on both paths. Only one path executes the
  // extra branch to the join, so it cannot satisfy an issue-distance hazard.
  return 3u * move->composed_exchange_count +
         (loom_amdgpu_move_guards_scc(move) ? 2u : 0u);
}

// Cursors borrow the ordered allocation rows. No expanded move table is
// needed for either hazard planning or native emission.
typedef struct loom_amdgpu_move_cursor_t {
  // First row of the current native move or composed cycle.
  const loom_low_move_t* move;
  // Number of unconsumed allocation rows.
  iree_host_size_t remaining;
  // Guaranteed issue offset within the packet.
  uint64_t instruction_offset;
  // Guaranteed issue index within this move or cycle.
  uint32_t step;
} loom_amdgpu_move_cursor_t;

static inline loom_amdgpu_move_cursor_t loom_amdgpu_move_cursor_begin(
    const loom_low_allocation_table_t* allocation, loom_low_move_range_t range,
    uint64_t instruction_offset) {
  return (loom_amdgpu_move_cursor_t){
      .move = range.count ? &allocation->moves[range.start] : NULL,
      .remaining = range.count,
      .instruction_offset = instruction_offset,
  };
}

// Advances past a whole transfer for consumers of only vector effects.
static inline void loom_amdgpu_move_cursor_next_transfer(
    loom_amdgpu_move_cursor_t* cursor) {
  const uint32_t count = cursor->move->composed_exchange_count;
  cursor->instruction_offset +=
      loom_amdgpu_move_instruction_count(cursor->move);
  cursor->move += count ? count : 1;
  cursor->remaining -= count ? count : 1;
}

static inline void loom_amdgpu_move_cursor_next(
    loom_amdgpu_move_cursor_t* cursor) {
  ++cursor->instruction_offset;
  const uint32_t count = cursor->move->composed_exchange_count;
  if (count &&
      ++cursor->step < loom_amdgpu_move_instruction_count(cursor->move)) {
    return;
  }
  cursor->step = 0;
  cursor->move += count ? count : 1;
  cursor->remaining -= count ? count : 1;
}

// Returns the exact scalar instruction effects at a composed issue position.
loom_amdgpu_move_issue_t loom_amdgpu_composed_move_issue(
    const loom_low_move_t* first, uint32_t step);

static inline loom_amdgpu_move_issue_t loom_amdgpu_move_cursor_issue(
    const loom_amdgpu_move_cursor_t* cursor) {
  const loom_low_move_t* move = cursor->move;
  if (move->composed_exchange_count) {
    return loom_amdgpu_composed_move_issue(move, cursor->step);
  }
  const uint8_t count = (uint8_t)loom_low_move_access_count(move);
  return (loom_amdgpu_move_issue_t){
      .opcode = LOOM_AMDGPU_MOVE_NATIVE,
      .read_count = count,
      .write_count = count,
      .destination = &move->destination,
      .source = &move->source,
  };
}

typedef struct loom_amdgpu_move_guard_t {
  // First insertion after the conditional branch.
  iree_host_size_t wait_index;
  // Incoming SCC value for the arm currently being emitted.
  bool scc;
} loom_amdgpu_move_guard_t;

// Emit both arms from the same issue and wait positions. The false arm
// branches to the join after its restore. The true arm falls through to the
// join. Any wait at the join belongs after both arms.
static inline void loom_amdgpu_move_cursor_next_emitted(
    loom_amdgpu_move_cursor_t* cursor, loom_amdgpu_move_opcode_t opcode,
    loom_amdgpu_move_guard_t* guard, iree_host_size_t* wait_index) {
  if (opcode == LOOM_AMDGPU_MOVE_BRANCH_SCC) {
    guard->scc = false;
    guard->wait_index = *wait_index;
  } else if (opcode == LOOM_AMDGPU_MOVE_RESTORE_SCC && !guard->scc) {
    guard->scc = true;
    *wait_index = guard->wait_index;
    cursor->instruction_offset -= cursor->step;
    cursor->step = 0;
  }
  loom_amdgpu_move_cursor_next(cursor);
}

// A final parallel-move group at its native instruction offset inside one
// structural packet. The group remains owned by the allocation table.
typedef struct loom_amdgpu_structural_move_segment_t {
  // Allocation-owned final move rows and cycle-scratch metadata.
  const loom_low_move_group_t* group;
  // Native instruction offset of the first sequential move.
  uint64_t instruction_offset;
} loom_amdgpu_structural_move_segment_t;

#define LOOM_AMDGPU_STRUCTURAL_PACKET_MOVE_SEGMENT_CAPACITY 2

typedef struct loom_amdgpu_structural_packet_info_t {
  // Classification flags for the structural packet.
  loom_amdgpu_structural_packet_flags_t flags;
  // Scheduled native instructions represented by the structural packet,
  // excluding target insertion overlays.
  uint64_t instruction_count;
  // Optional physical moves at native instruction offset zero. Existing
  // structural transfers, call arguments, and return results use this group.
  const loom_low_move_group_t* leading_moves;
  // Optional physical moves after the packet's native control instructions.
  // Retained call results are the only trailing moves.
  const loom_low_move_group_t* trailing_moves;
  // Guaranteed issue slots occupied by the trailing move group.
  uint64_t trailing_instruction_count;
  // Native vector-ALU instructions outside of the move groups.
  uint32_t vector_alu_instruction_count;
  // Native scalar-ALU instructions outside of the move groups.
  uint32_t scalar_alu_instruction_count;
} loom_amdgpu_structural_packet_info_t;

#if UINTPTR_MAX == UINT64_MAX
static_assert(sizeof(loom_amdgpu_structural_packet_info_t) == 48,
              "structural packet analysis must remain a compact stack value");
#endif  // UINTPTR_MAX == UINT64_MAX

// Returns the number of ordered physical-move segments.
static inline uint32_t loom_amdgpu_structural_packet_move_segment_count(
    const loom_amdgpu_structural_packet_info_t* info) {
  return (info->leading_moves != NULL ? 1u : 0u) +
         (info->trailing_moves != NULL ? 1u : 0u);
}

// Returns an ordered physical-move segment by index.
static inline loom_amdgpu_structural_move_segment_t
loom_amdgpu_structural_packet_move_segment_at(
    const loom_amdgpu_structural_packet_info_t* info, uint32_t segment_index) {
  IREE_ASSERT_LT(segment_index,
                 loom_amdgpu_structural_packet_move_segment_count(info));
  if (info->leading_moves != NULL && segment_index == 0) {
    return (loom_amdgpu_structural_move_segment_t){
        .group = info->leading_moves,
        .instruction_offset = 0,
    };
  }
  const loom_low_move_group_t* group = info->trailing_moves;
  IREE_ASSERT(group != NULL);
  IREE_ASSERT_GE(info->instruction_count, info->trailing_instruction_count);
  return (loom_amdgpu_structural_move_segment_t){
      .group = group,
      .instruction_offset =
          info->instruction_count - info->trailing_instruction_count,
  };
}

// Returns the total number of final sequential move instructions.
static inline uint64_t loom_amdgpu_structural_packet_move_count(
    const loom_amdgpu_structural_packet_info_t* info) {
  if (!info->leading_moves && !info->trailing_moves) {
    return 0;
  }
  return info->instruction_count - info->vector_alu_instruction_count -
         info->scalar_alu_instruction_count;
}

// Returns native issue progress guaranteed along every outgoing path.
static inline uint64_t loom_amdgpu_structural_packet_minimum_instruction_count(
    const loom_amdgpu_structural_packet_info_t* info) {
  return info->instruction_count -
         (iree_any_bit_set(info->flags,
                           LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_CONDITIONAL_TAIL)
              ? 1u
              : 0u);
}

// Returns the number of native control-transfer instructions represented by
// |node|. This is independent of allocation and may be queried before physical
// locations have been assigned.
static inline uint32_t loom_amdgpu_structural_packet_control_transfer_count(
    const loom_low_schedule_table_t* schedule,
    const loom_low_schedule_node_t* node) {
  const loom_op_t* op = node->op;
  if (op == NULL) {
    return 0;
  }
  if (loom_low_func_call_isa(op) || loom_low_return_isa(op) ||
      loom_low_unreachable_isa(op)) {
    return 1;
  }
  if (loom_direct_branch_isa(op)) {
    const uint32_t destination_block_index =
        loom_low_packet_block_index(schedule, loom_direct_branch_dest(op));
    return destination_block_index == node->block_index + 1 ? 0 : 1;
  }
  if (!loom_low_cond_br_isa(op)) {
    return 0;
  }

  const loom_block_t* true_destination = loom_low_cond_br_true_dest(op);
  const loom_block_t* false_destination = loom_low_cond_br_false_dest(op);
  const uint32_t true_block_index =
      loom_low_packet_block_index(schedule, true_destination);
  const bool true_fallthrough = true_block_index == node->block_index + 1;
  if (true_destination == false_destination) {
    return true_fallthrough ? 0 : 1;
  }
  const uint32_t false_block_index =
      loom_low_packet_block_index(schedule, false_destination);
  const bool false_fallthrough = false_block_index == node->block_index + 1;
  return true_fallthrough || false_fallthrough ? 1 : 2;
}

// Returns the native instruction boundary after argument moves and before the
// fixed direct-call control sequence. |info| must describe a call packet.
uint64_t loom_amdgpu_structural_packet_call_boundary_offset(
    const loom_amdgpu_structural_packet_info_t* info);

// Returns the allocation-owned argument or result move group when nonempty.
// Empty call transports return NULL without losing the call boundary.
const loom_low_move_group_t* loom_amdgpu_structural_packet_call_arguments(
    const loom_amdgpu_structural_packet_info_t* info);
const loom_low_move_group_t* loom_amdgpu_structural_packet_call_results(
    const loom_amdgpu_structural_packet_info_t* info);

// Returns AMDGPU native scheduling facts for one structural low packet.
loom_amdgpu_structural_packet_info_t loom_amdgpu_structural_packet_analyze(
    const loom_low_schedule_table_t* schedule,
    const loom_low_allocation_table_t* allocation, uint32_t node_index,
    loom_amdgpu_structural_packet_analysis_flags_t analysis_flags);

// Returns the same facts for a single movement phase of a structural packet.
loom_amdgpu_structural_packet_info_t loom_amdgpu_structural_move_phase(
    const loom_low_allocation_table_t* allocation,
    const loom_low_move_group_t* group);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // LOOM_TARGET_ARCH_AMDGPU_PLANNING_STRUCTURAL_PACKET_H_
