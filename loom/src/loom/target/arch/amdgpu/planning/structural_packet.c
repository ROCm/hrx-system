// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amdgpu/planning/structural_packet.h"

#include "iree/base/bitfield.h"
#include "loom/ops/low/storage.h"
#include "loom/target/arch/amdgpu/abi/call_abi.h"
#include "loom/target/arch/amdgpu/refs/target_refs.h"

loom_amdgpu_move_issue_t loom_amdgpu_composed_move_issue(
    const loom_low_move_t* first, uint32_t step) {
  if (loom_amdgpu_move_reverses_pair(first)) {
    const bool ordered = first->destination.location < first->source.location;
    const loom_low_move_location_t* low =
        ordered ? &first->destination : &first->source;
    const loom_low_move_location_t* high =
        ordered ? &first->source : &first->destination;
    if (step == 0) {
      return (loom_amdgpu_move_issue_t){
          .opcode = LOOM_AMDGPU_MOVE_REVERSE_PAIR,
          .read_count = 2,
          .write_count = 2,
          .destination = low,
          .source = high,
      };
    }
    const loom_low_move_location_t* word = step == 1 ? low : high;
    return (loom_amdgpu_move_issue_t){
        .opcode = LOOM_AMDGPU_MOVE_REVERSE_WORD,
        .read_count = 1,
        .write_count = 1,
        .destination = word,
        .source = word,
    };
  }
  if (first->preserve_condition) {
    if (step == 0) {
      return (loom_amdgpu_move_issue_t){.opcode = LOOM_AMDGPU_MOVE_BRANCH_SCC};
    }
    if (--step == 3u * first->composed_exchange_count) {
      return (loom_amdgpu_move_issue_t){.opcode = LOOM_AMDGPU_MOVE_RESTORE_SCC};
    }
  }
  // A ^= B, B ^= A, A ^= B. Each transposition finalizes one
  // destination and carries its displaced word to the next.
  const loom_low_move_t* exchange = &first[step / 3];
  const bool reversed = step % 3 == 1;
  return (loom_amdgpu_move_issue_t){
      .opcode = LOOM_AMDGPU_MOVE_XOR,
      .read_count = 2,
      .write_count = 1,
      .destination = reversed ? &exchange->source : &exchange->destination,
      .source = reversed ? &exchange->destination : &exchange->source,
  };
}

static void loom_amdgpu_structural_packet_append_move_group(
    const loom_low_allocation_table_t* allocation,
    const loom_low_move_group_t* move_group,
    const loom_low_move_group_t** out_move_group,
    loom_amdgpu_structural_packet_info_t* out_info) {
  IREE_ASSERT(*out_move_group == NULL);
  const loom_low_move_range_t move_range = move_group->moves;
  out_info->flags |= LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_MOVEMENT;
  if (move_range.count == 0) {
    return;
  }
  *out_move_group = move_group;
  out_info->flags |= LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_MATERIALIZES;
  loom_amdgpu_move_cursor_t cursor =
      loom_amdgpu_move_cursor_begin(allocation, move_range, 0);
  for (; cursor.remaining; loom_amdgpu_move_cursor_next_transfer(&cursor)) {
    const loom_low_move_t* move = cursor.move;
    if (move->destination.descriptor_reg_class_id ==
        LOOM_AMDGPU_REG_CLASS_ID_VGPR) {
      out_info->flags |= LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_USES_VECTOR_ALU;
    }
    if (loom_amdgpu_move_guards_scc(move)) {
      out_info->flags |= LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_READS_SCC;
    }
  }
  out_info->instruction_count += cursor.instruction_offset;
  if (out_move_group == &out_info->trailing_moves) {
    out_info->trailing_instruction_count = cursor.instruction_offset;
  }
}

loom_amdgpu_structural_packet_info_t loom_amdgpu_structural_move_phase(
    const loom_low_allocation_table_t* allocation,
    const loom_low_move_group_t* group) {
  loom_amdgpu_structural_packet_info_t info = {0};
  loom_amdgpu_structural_packet_append_move_group(allocation, group,
                                                  &info.leading_moves, &info);
  return info;
}

static void loom_amdgpu_structural_packet_analyze_packet_moves(
    const loom_low_allocation_table_t* allocation, uint32_t source_ordinal,
    loom_amdgpu_structural_packet_analysis_flags_t analysis_flags,
    loom_amdgpu_structural_packet_info_t* out_info) {
  out_info->flags = LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_MOVEMENT;
  if (allocation == NULL) {
    if (iree_all_bits_set(
            analysis_flags,
            LOOM_AMDGPU_STRUCTURAL_PACKET_ANALYSIS_FLAG_REQUIRE_ALLOCATION)) {
      out_info->flags |= LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_MATERIALIZES;
      out_info->instruction_count = 1;
    } else {
      out_info->flags |=
          LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_FORWARDS_DEPENDENCIES;
    }
    return;
  }
  const loom_low_allocation_packet_move_group_t* group =
      loom_low_allocation_find_packet_move_group_by_source_ordinal(
          allocation, source_ordinal);
  if (group == NULL) {
    out_info->flags |= LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_FORWARDS_DEPENDENCIES;
    return;
  }
  if (iree_any_bit_set(
          group->transfer_flags,
          LOOM_LOW_ALLOCATION_PACKET_TRANSFER_GROUP_FLAG_FORWARDED)) {
    out_info->flags |= LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_FORWARDS_DEPENDENCIES;
  }
  if (group->move_group.moves.count != 0) {
    loom_amdgpu_structural_packet_append_move_group(
        allocation, &group->move_group, &out_info->leading_moves, out_info);
  }
}

const loom_low_move_group_t* loom_amdgpu_structural_packet_call_results(
    const loom_amdgpu_structural_packet_info_t* info) {
  IREE_ASSERT(
      iree_any_bit_set(info->flags, LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_CALL));
  return info->trailing_moves;
}

uint64_t loom_amdgpu_structural_packet_call_boundary_offset(
    const loom_amdgpu_structural_packet_info_t* info) {
  const uint64_t result_count = info->trailing_instruction_count;
  IREE_ASSERT_GE(
      info->instruction_count,
      LOOM_AMDGPU_CALL_ABI_CALL_CONTROL_INSTRUCTION_COUNT + result_count);
  return info->instruction_count -
         LOOM_AMDGPU_CALL_ABI_CALL_CONTROL_INSTRUCTION_COUNT - result_count;
}

const loom_low_move_group_t* loom_amdgpu_structural_packet_call_arguments(
    const loom_amdgpu_structural_packet_info_t* info) {
  IREE_ASSERT(
      iree_any_bit_set(info->flags, LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_CALL));
  return info->leading_moves;
}

loom_amdgpu_structural_packet_info_t loom_amdgpu_structural_packet_analyze(
    const loom_low_schedule_table_t* schedule,
    const loom_low_allocation_table_t* allocation, uint32_t node_index,
    loom_amdgpu_structural_packet_analysis_flags_t analysis_flags) {
  loom_amdgpu_structural_packet_info_t info = {0};
  const loom_low_schedule_node_t* node = &schedule->nodes[node_index];
  const loom_op_t* op = node->op;
  if (op == NULL) {
    info.flags = LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_MATERIALIZES;
    info.instruction_count = 1;
    return info;
  }
  if (loom_traits_are_compile_time_only(node->traits)) {
    return info;
  }
  const loom_low_register_transfer_kind_t packet_move_kind =
      loom_low_register_transfer_kind(op);
  if (packet_move_kind != LOOM_LOW_REGISTER_TRANSFER_NONE) {
    loom_amdgpu_structural_packet_analyze_packet_moves(allocation, node_index,
                                                       analysis_flags, &info);
    return info;
  }
  if (loom_low_live_in_isa(op) || loom_low_storage_reserve_isa(op)) {
    return info;
  }
  if (loom_low_storage_view_isa(op)) {
    info.flags = LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_FORWARDS_DEPENDENCIES;
    return info;
  }
  if (loom_low_storage_address_isa(op)) {
    info.flags = LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_MATERIALIZES;
    info.instruction_count = 1;
    info.vector_alu_instruction_count = 1;
    return info;
  }
  if (loom_low_func_call_isa(op)) {
    info.flags = LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_MATERIALIZES |
                 LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_CALL;
    const loom_low_allocation_call_moves_t* moves = NULL;
    if (allocation != NULL) {
      moves = loom_low_allocation_find_call_moves_by_source_ordinal(allocation,
                                                                    node_index);
      IREE_ASSERT(moves != NULL);
      loom_amdgpu_structural_packet_append_move_group(
          allocation, &moves->arguments, &info.leading_moves, &info);
    }
    info.instruction_count +=
        LOOM_AMDGPU_CALL_ABI_CALL_CONTROL_INSTRUCTION_COUNT;
    info.scalar_alu_instruction_count +=
        LOOM_AMDGPU_CALL_ABI_CALL_CONTROL_INSTRUCTION_COUNT;
    if (moves != NULL) {
      loom_amdgpu_structural_packet_append_move_group(
          allocation, &moves->results, &info.trailing_moves, &info);
    }
    return info;
  }
  if (loom_direct_branch_isa(op)) {
    if (allocation != NULL && loom_direct_branch_args(op).count != 0) {
      const loom_low_allocation_edge_copy_group_t* group =
          loom_low_allocation_find_edge_copy_group_by_source_ordinal(
              allocation, node_index);
      IREE_ASSERT(group != NULL);
      loom_amdgpu_structural_packet_append_move_group(
          allocation, &group->move_group, &info.leading_moves, &info);
    }
    const uint32_t control_transfer_count =
        loom_amdgpu_structural_packet_control_transfer_count(schedule, node);
    info.instruction_count += control_transfer_count;
    info.scalar_alu_instruction_count += control_transfer_count;
    if (control_transfer_count != 0) {
      info.flags |= LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_MATERIALIZES;
    }
    if (info.instruction_count == 0) {
      info.flags |= LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_FORWARDS_DEPENDENCIES;
    }
    return info;
  }
  if (loom_low_cond_br_isa(op)) {
    const uint32_t control_transfer_count =
        loom_amdgpu_structural_packet_control_transfer_count(schedule, node);
    if (control_transfer_count != 0) {
      info.flags = LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_MATERIALIZES |
                   LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_READS_SCC;
      info.instruction_count = control_transfer_count;
      info.scalar_alu_instruction_count = control_transfer_count;
      if (control_transfer_count == 2) {
        info.flags |= LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_CONDITIONAL_TAIL;
      }
    }
    return info;
  }
  if (loom_low_return_isa(op)) {
    info.flags = LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_MATERIALIZES;
    if (allocation != NULL) {
      const loom_low_allocation_exit_moves_t* moves =
          loom_low_allocation_find_exit_moves_by_source_ordinal(allocation,
                                                                node_index);
      if (moves != NULL) {
        loom_amdgpu_structural_packet_append_move_group(
            allocation, &moves->results, &info.leading_moves, &info);
      }
    }
    ++info.instruction_count;
    info.scalar_alu_instruction_count = 1;
    return info;
  }
  if (loom_low_unreachable_isa(op)) {
    info.flags = LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_MATERIALIZES;
    info.instruction_count = 1;
    info.scalar_alu_instruction_count = 1;
    return info;
  }
  info.flags = LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_MATERIALIZES;
  info.instruction_count = 1;
  return info;
}
