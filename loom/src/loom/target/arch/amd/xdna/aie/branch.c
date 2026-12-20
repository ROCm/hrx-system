// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie/branch.h"

#include "loom/codegen/low/loop_execution.h"
#include "loom/ir/module.h"

// Selects the allocated word and returns true when zero means true.
// Restrict comparison folding to a single-use result and an otherwise
// empty block so no intervening instruction can overwrite the input.
static bool loom_aie_select_word_test(loom_aie_branch_forms_t forms,
                                      const loom_low_schedule_table_t* schedule,
                                      const loom_low_packet_view_t* terminator,
                                      loom_aie_branches_t* branches) {
  branches->condition_value_ordinal =
      loom_low_schedule_node_const_operand_ordinals(terminator->node)[0];
  const uint32_t block = terminator->node->block_index;
  if (schedule->blocks[block].scheduled_node_count != 2) {
    return false;
  }
  const loom_low_packet_view_t test =
      loom_low_packet_at_block_ordinal(schedule, block, 0);
  if (test.descriptor_ordinal != forms.eqz &&
      test.descriptor_ordinal != forms.nez) {
    return false;
  }
  const loom_value_id_t result = loom_op_results(test.node->op)[0];
  const loom_value_t* value = loom_module_value(schedule->module, result);
  if (result != loom_low_cond_br_condition(terminator->node->op) ||
      !loom_value_has_single_use(value) ||
      loom_value_has_attribute_uses(value) ||
      loom_module_value_has_type_uses(schedule->module, result)) {
    return false;
  }
  branches->condition_value_ordinal =
      loom_low_schedule_node_const_operand_ordinals(test.node)[0];
  branches->folded_compare = true;
  return test.descriptor_ordinal == forms.eqz;
}

loom_aie_branches_t loom_aie_select_branches(
    loom_aie_branch_forms_t forms, const loom_low_schedule_table_t* schedule,
    const loom_low_packet_view_t* terminator,
    const loom_aie_branches_t* previous) {
  const loom_op_t* op = terminator->node->op;
  const uint16_t block = (uint16_t)terminator->node->block_index;
  const uint16_t next = block + 1;
  loom_aie_branches_t branches = {0};
  uint16_t target;
  if (loom_low_cond_br_isa(op)) {
    const uint16_t taken = (uint16_t)loom_low_packet_block_index(
        schedule, loom_low_cond_br_true_dest(op));
    target = (uint16_t)loom_low_packet_block_index(
        schedule, loom_low_cond_br_false_dest(op));
    if (taken != target) {
      const bool inverted =
          loom_aie_select_word_test(forms, schedule, terminator, &branches);
      if (taken == next) {
        branches.values[branches.count++] =
            (loom_aie_branch_t){inverted ? forms.nonzero : forms.zero, target};
        return branches;
      }
      branches.values[branches.count++] =
          (loom_aie_branch_t){inverted ? forms.zero : forms.nonzero, taken};
    }
  } else {
    target = (uint16_t)loom_low_packet_block_index(schedule,
                                                   loom_direct_branch_dest(op));
    // In [test, body, exit] order the test jumps over the body on entry.
    // After the body's edge copies, its complement jumps straight back
    // to the body. All other header work must run on every visit.
    if (target + 1 == block && previous->count == 1 &&
        previous->values[0].target_block_index == next &&
        previous->values[0].descriptor_ordinal != forms.direct &&
        (previous->folded_compare ||
         schedule->blocks[target].scheduled_node_count == 1)) {
      branches.condition_value_ordinal = previous->condition_value_ordinal;
      branches.values[branches.count++] = (loom_aie_branch_t){
          previous->values[0].descriptor_ordinal == forms.zero ? forms.nonzero
                                                               : forms.zero,
          block};
      return branches;
    }
  }
  if (target != next) {
    branches.values[branches.count++] =
        (loom_aie_branch_t){forms.direct, target};
  }
  return branches;
}

// A hardware loop skips every evaluation of the header, including the last.
// Block arguments survive through the preheader and latch edge copies. Only
// the header's own instructions and the values they define disappear.
static bool loom_aie_can_elide_loop_header(
    const loom_low_schedule_table_t* schedule, uint16_t index) {
  const loom_low_schedule_block_t* block = &schedule->blocks[index];
  for (uint32_t i = 0; i + 1 < block->scheduled_node_count; ++i) {
    const loom_low_packet_view_t packet =
        loom_low_packet_at_block_ordinal(schedule, index, i);
    if (loom_low_packet_is_compile_time_only(&packet)) {
      continue;
    }
    if (!packet.descriptor ||
        loom_traits_has_side_effects(packet.node->traits)) {
      return false;
    }
    const loom_op_t* op = packet.node->op;
    for (uint16_t j = 0; j < op->result_count; ++j) {
      const loom_value_id_t id = loom_op_results(op)[j];
      const loom_value_t* value = loom_module_value(schedule->module, id);
      if (loom_value_has_attribute_uses(value) ||
          loom_module_value_has_type_uses(schedule->module, id)) {
        return false;
      }
      const loom_use_t* use = NULL;
      loom_value_for_each_use(value, use) {
        if (loom_use_user_op(*use)->parent_block != block->block) {
          return false;
        }
      }
    }
  }
  return true;
}

loom_aie_counted_loop_t loom_aie_select_counted_loop(
    const loom_low_schedule_table_t* schedule,
    const loom_cfg_natural_loop_t* loop) {
  const loom_aie_counted_loop_t software = {0};
  const uint16_t header = loop->header_index;
  const loom_low_loop_execution_facts_t* facts =
      loom_low_loop_execution_index_lookup(&schedule->loop_execution,
                                           schedule->blocks[header].block);
  if (!facts || facts->count_kind != LOOM_LOW_LOOP_EXECUTION_COUNT_EXACT ||
      !facts->trip_count || facts->trip_count > INT32_MAX ||
      !schedule->loop_nest.reducible || loop->entries.count != 1 ||
      loop->backedges.count != 1 || loop->exits.count != 1 ||
      loop->continuation_index != header + 2u) {
    return software;
  }
  const loom_cfg_graph_t* graph = &schedule->cfg_graph;
  const uint16_t preheader =
      loom_cfg_graph_edge(graph, loop->entries.unique_index)
          ->source_block_index;
  const uint16_t body = loom_cfg_graph_edge(graph, loop->backedges.unique_index)
                            ->source_block_index;
  if (preheader + 1u != header || body != header + 1u ||
      !loom_direct_branch_isa(schedule->blocks[preheader].block->last_op) ||
      !loom_low_cond_br_isa(schedule->blocks[header].block->last_op) ||
      !loom_direct_branch_isa(schedule->blocks[body].block->last_op)) {
    return software;
  }

  // The body has only its backedge. If the header chooses between that
  // body and the exit, no other loop member can be reached.
  const loom_cfg_block_index_span_t successors =
      loom_cfg_graph_successors(graph, header);
  const uint16_t exit = loop->continuation_index;
  if (successors.count != 2 ||
      !((successors.values[0] == body && successors.values[1] == exit) ||
        (successors.values[1] == body && successors.values[0] == exit)) ||
      !loom_aie_can_elide_loop_header(schedule, header)) {
    return software;
  }
  return (loom_aie_counted_loop_t){
      .trip_count = (uint32_t)facts->trip_count,
      .header_block_index = header,
      .body_block_index = body,
  };
}
