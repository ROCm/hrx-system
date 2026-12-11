// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie/branch.h"

#include "loom/codegen/low/loop_execution.h"
#include "loom/ir/module.h"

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
