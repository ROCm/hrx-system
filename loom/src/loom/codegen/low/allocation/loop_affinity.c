// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/allocation/loop_affinity.h"

#include <string.h>

#include "loom/codegen/low/allocation/content_identity.h"
#include "loom/codegen/low/allocation/unit_liveness.h"
#include "loom/codegen/low/function.h"
#include "loom/codegen/low/loop_execution.h"
#include "loom/codegen/low/schedule/types.h"
#include "loom/ir/module.h"
#include "loom/ops/low/ops.h"
#include "loom/util/cfg_graph.h"

// A payload can be ready, pending in one ordered progress group, or
// insufficiently constrained for a partial wait. Both sentinels have the
// reserved RELEASE_CLASS_NONE in the class half of the progress key.
#define LOOM_LOW_LOOP_RESULT_READY UINT32_MAX
#define LOOM_LOW_LOOP_RESULT_UNKNOWN (UINT32_MAX - 1u)

// Result writes relevant to one placement decision.
typedef struct loom_low_loop_issue_scope_t {
  // Block establishing issue order, or UINT16_MAX for incoming invariants.
  uint16_t issue_block;
  // Additional block proven to precede a reload, or UINT16_MAX.
  uint16_t earlier_issue_block;
  // Restrict competing events to one counter, or NONE to include all.
  uint16_t release_class_id;
} loom_low_loop_issue_scope_t;

static uint32_t loom_low_loop_merge_result_orders(uint32_t lhs, uint32_t rhs) {
  if (lhs == LOOM_LOW_LOOP_RESULT_READY) {
    return rhs;
  }
  if (rhs == LOOM_LOW_LOOP_RESULT_READY || lhs == rhs) {
    return lhs;
  }
  return LOOM_LOW_LOOP_RESULT_UNKNOWN;
}

// Count only issuers whose block establishes their order relative to the
// reload. A matching progress key then establishes completion order.
static uint32_t loom_low_loop_packet_result_order(
    const loom_low_allocation_storage_lease_state_t* leases,
    const loom_low_placement_table_t* placement, loom_value_ordinal_t source,
    loom_low_loop_issue_scope_t scope) {
  const loom_value_t* value =
      loom_module_value(placement->module, placement->value_ids[source]);
  if (loom_value_is_block_arg(value)) {
    return loom_value_def_block(value)->region_index == 0
               ? LOOM_LOW_LOOP_RESULT_READY
               : LOOM_LOW_LOOP_RESULT_UNKNOWN;
  }
  const loom_op_t* definition = loom_value_def_op(value);
  if (!loom_low_op_isa(definition)) {
    return loom_low_const_isa(definition) ||
                   loom_low_function_entry_preamble_op(definition)
               ? LOOM_LOW_LOOP_RESULT_READY
               : LOOM_LOW_LOOP_RESULT_UNKNOWN;
  }
  uint32_t order = LOOM_LOW_LOOP_RESULT_READY;
  for (uint32_t i = leases->record_heads_by_value_ordinal[source];
       i != UINT32_MAX; i = leases->next_record_indices[i]) {
    const loom_low_storage_lease_record_t* record =
        &leases->lease_table->records[i];
    if (record->kind != LOOM_LOW_STORAGE_LEASE_RESULT_WRITE ||
        iree_any_bit_set(record->flags,
                         LOOM_LOW_STORAGE_LEASE_FLAG_RELEASE_BEFORE_BOUNDARY) ||
        record->release_before_scheduled_ordinal_plus_one ||
        (scope.release_class_id != LOOM_LOW_STORAGE_LEASE_RELEASE_CLASS_NONE &&
         record->release_class_id != scope.release_class_id)) {
      continue;
    }
    if ((record->block_index != scope.issue_block &&
         record->block_index != scope.earlier_issue_block) ||
        !iree_any_bit_set(record->flags, LOOM_LOW_STORAGE_LEASE_FLAG_ORDERED)) {
      return LOOM_LOW_LOOP_RESULT_UNKNOWN;
    }
    order = loom_low_loop_merge_result_orders(
        order, loom_low_storage_progress_key(record->release_class_id,
                                             record->release_group_id));
  }
  return order;
}

// A structural operation can forward pending components without reading
// them. Use the indexed source relations for packet-defined components.
// Indirect contents without a known issuer need an actual reader.
static uint32_t loom_low_loop_payload_order(
    const loom_low_allocation_storage_lease_state_t* leases,
    const loom_low_placement_table_t* placement, loom_value_ordinal_t source,
    loom_low_loop_issue_scope_t scope) {
  const loom_low_placement_relation_range_t parts =
      placement->ranges_by_result_ordinal[source];
  uint32_t order = LOOM_LOW_LOOP_RESULT_READY;
  bool has_parts = false;
  for (uint32_t i = 0; i < parts.count; ++i) {
    const loom_low_placement_relation_t* part =
        &placement->relations[parts.start + i];
    if (part->cause < LOOM_LOW_PLACEMENT_CAUSE_LOW_COPY ||
        part->cause > LOOM_LOW_PLACEMENT_CAUSE_LOW_CONCAT) {
      continue;
    }
    has_parts = true;
    order = loom_low_loop_merge_result_orders(
        order, loom_low_loop_packet_result_order(leases, placement,
                                                 part->source_ordinal, scope));
  }
  return has_parts ? order
                   : loom_low_loop_packet_result_order(leases, placement,
                                                       source, scope);
}

// A shared wait is useful only if later readers must pass through it. Require
// all in-loop observations, including projections, to reach the keep decision
// along one straight-line path. A return observes the group only once. It still
// counts when checking whether the final keep edge can reach another reader.
static bool loom_low_loop_find_reload_readers(
    const loom_low_schedule_table_t* schedule, const loom_module_t* module,
    const loom_cfg_graph_t* graph, const loom_op_t* keep, uint16_t test_block,
    loom_low_loop_reload_readers_t* out_readers,
    const loom_low_schedule_node_t** out_first) {
  uint16_t first_block = test_block;
  const loom_value_slice_t args = loom_direct_branch_args(keep);
  const loom_low_schedule_node_t* first = NULL;
  bool single_block = true;
  for (uint16_t i = 0; i < args.count; ++i) {
    const loom_value_t* value = loom_module_value(module, args.values[i]);
    const loom_use_t* use = NULL;
    loom_value_for_each_use(value, use) {
      const loom_op_t* op = loom_use_user_op(*use);
      if (op == keep) {
        continue;
      }
      const loom_low_schedule_node_t* node =
          loom_low_schedule_node_for_op(schedule, op);
      if (!node) {
        return false;
      }
      if (!loom_low_return_isa(op)) {
        if (node->block_index > test_block) {
          return false;
        }
        first_block = iree_min(first_block, (uint16_t)node->block_index);
      }
      if (first && first->block_index != node->block_index) {
        single_block = false;
      }
      if (!first || node->scheduled_ordinal < first->scheduled_ordinal) {
        first = node;
      }
    }
  }
  // Block arguments introduce new content origins. Allow fall-through
  // boundaries, but require the same SSA contents to reach the decision.
  for (uint16_t block = first_block; block < test_block; ++block) {
    if (graph->blocks[block].successor_count != 1 ||
        graph->blocks[block + 1].predecessor_count != 1 ||
        graph->blocks[block + 1].block->arg_count != 0 ||
        loom_cfg_graph_successors(graph, block).values[0] != block + 1u) {
      return false;
    }
  }
  *out_readers = (loom_low_loop_reload_readers_t){
      .first_block = first_block, .block_limit = test_block + 1u};
  *out_first = single_block ? first : NULL;
  return true;
}

// Structural forwarding cannot prove that a competing input is ready.
// Credit a packet read before entering the loop or by the first panel use.
static bool loom_low_loop_input_read_by(
    const loom_low_schedule_table_t* schedule, const loom_value_t* value,
    const loom_block_t* before_entry, const loom_low_schedule_node_t* first) {
  const loom_use_t* use = NULL;
  loom_value_for_each_use(value, use) {
    const loom_op_t* op = loom_use_user_op(*use);
    if (!loom_low_op_isa(op)) {
      continue;
    }
    if (op->parent_block == before_entry ||
        (first && op->parent_block == first->op->parent_block &&
         loom_low_schedule_node_for_op(schedule, op)->scheduled_ordinal <=
             first->scheduled_ordinal)) {
      return true;
    }
  }
  return false;
}

// A final-trip test must be the only entrance to the arm keeping the panels.
// All observations must occur in the test block, before this edge. A reader
// in the header or after loop exit can still execute after a final skip.
static bool loom_low_loop_keep_precludes_reader(
    const loom_cfg_loop_nest_t* loops,
    const loom_low_loop_execution_index_t* execution, uint16_t header_index,
    uint32_t reader_block, const loom_cfg_edge_info_t* edge) {
  return edge->source_block_index == reader_block &&
         loom_cfg_loop_nest_innermost(loops, edge->source_block_index) ==
             loom_cfg_loop_nest_innermost(loops, header_index) &&
         loom_low_loop_execution_is_final_edge(execution, header_index,
                                               edge->source_block_index,
                                               edge->successor_index);
}

// An input retained from outside the loop can still be pending on the first
// trip. Its defining block has executed before entry. Any packet that reads
// it there also establishes completion, even if it is used again after exit.
static bool loom_low_loop_entry_input_ready(
    const loom_low_allocation_storage_lease_state_t* leases,
    const loom_low_placement_table_t* placement, loom_value_id_t id,
    uint32_t update_order, const loom_low_schedule_node_t* first) {
  const loom_value_ordinal_t source =
      loom_module_value_ordinal_scratch_lookup(placement->module, id);
  const loom_low_loop_issue_scope_t scope = {
      .issue_block = UINT16_MAX,
      .earlier_issue_block = UINT16_MAX,
      .release_class_id = loom_low_storage_progress_key_class(update_order),
  };
  if (loom_low_loop_payload_order(leases, placement, source, scope) ==
      LOOM_LOW_LOOP_RESULT_READY) {
    return true;
  }
  const loom_value_t* value = loom_module_value(placement->module, id);
  const loom_block_t* definition = loom_value_is_block_arg(value)
                                       ? loom_value_def_block(value)
                                       : loom_value_def_op(value)->parent_block;
  return loom_low_loop_input_read_by(leases->lease_table->schedule, value,
                                     definition, first);
}

// Removing a transfer can move its wait to a common reader, even on trips
// that skip the reload. A younger issue in the same ordered group can stay
// pending. An older issue in that group already had to complete on a reload,
// so it also qualifies if the skip cannot reach the reader. Other pending
// inputs need an actual packet reader by that point.
static bool loom_low_loop_update_preserves_overlap(
    const loom_cfg_loop_nest_t* loops, const loom_liveness_analysis_t* liveness,
    const loom_low_allocation_storage_lease_state_t* leases,
    const loom_low_placement_table_t* placement, const loom_op_t* backedge,
    const loom_op_t* keep, uint32_t update_order,
    loom_low_loop_reload_readers_t* out_readers) {
  const loom_low_schedule_table_t* schedule = leases->lease_table->schedule;
  const loom_module_t* module = placement->module;
  const loom_block_t* latch = backedge->parent_block;
  const loom_block_t* header = loom_direct_branch_dest(backedge);
  const loom_value_slice_t args = loom_direct_branch_args(backedge);
  const loom_cfg_edge_index_span_t incoming = loom_cfg_graph_predecessor_edges(
      loops->graph, keep->parent_block->region_index);
  if (incoming.count != 1 || keep->parent_block->arg_count != 0) {
    return false;
  }
  const loom_cfg_edge_info_t* edge = &loops->graph->edges[incoming.values[0]];
  const loom_low_schedule_node_t* first = NULL;
  if (!loom_low_loop_find_reload_readers(schedule, module, loops->graph, keep,
                                         edge->source_block_index, out_readers,
                                         &first)) {
    return false;
  }
  // Even a wait on an empty counter costs an instruction. Require
  // asynchronous work in the latch or the block reading the panels.
  if (!schedule->blocks[latch->region_index].has_storage_leases &&
      !(first && schedule->blocks[first->block_index].has_storage_leases)) {
    return false;
  }
  const bool final_skip = first && schedule->loop_execution.facts_by_block &&
                          loom_low_loop_keep_precludes_reader(
                              loops, &schedule->loop_execution,
                              header->region_index, first->block_index, edge);
  const loom_low_loop_issue_scope_t scope = {
      .issue_block = latch->region_index,
      .earlier_issue_block =
          final_skip ? (uint16_t)first->block_index : UINT16_MAX,
      .release_class_id = LOOM_LOW_STORAGE_LEASE_RELEASE_CLASS_NONE,
  };
  const loom_cfg_natural_loop_t* loop =
      &loops->loops[loom_cfg_loop_nest_innermost(loops, header->region_index)];
  for (uint16_t i = 0; i < args.count; ++i) {
    const loom_value_t* value = loom_module_value(module, args.values[i]);
    if (loom_value_is_block_arg(value)) {
      if (loom_value_def_block(value) == latch) {
        continue;
      }
      if (args.values[i] == loom_block_arg_id(header, i) &&
          loop->entries.count == 1) {
        // Returning an argument unchanged preserves any pending entry write.
        const loom_op_t* entry =
            loops->graph->edges[loop->entries.unique_index].terminator;
        if (loom_direct_branch_isa(entry) &&
            loom_low_loop_entry_input_ready(
                leases, placement, loom_direct_branch_args(entry).values[i],
                update_order, first)) {
          continue;
        }
      }
    } else {
      const uint32_t order = loom_low_loop_payload_order(
          leases, placement,
          loom_module_value_ordinal_scratch_lookup(module, args.values[i]),
          scope);
      if (order == LOOM_LOW_LOOP_RESULT_READY || order == update_order) {
        continue;
      }
    }
    if (!first ||
        !loom_low_loop_input_read_by(
            schedule, loom_module_value(module, loom_block_arg_id(header, i)),
            /*before_entry=*/NULL, first)) {
      return false;
    }
  }
  // Captured invariants do not appear among the carried inputs.
  const loom_liveness_block_info_t* live =
      &liveness->blocks[header->region_index];
  for (iree_host_size_t i = 0; i < live->live_in_count; ++i) {
    if (!loom_low_loop_entry_input_ready(
            leases, placement, live->live_in_values[i], update_order, first)) {
      return false;
    }
  }
  return true;
}

// Every argument of the join must go back to the value kept on the same
// incoming edge. Mixing updates on opposite edges can merely exchange which
// path pays for the transfers. Validate the entire group before marking it.
static const loom_op_t* loom_low_loop_agreeing_keep(
    const loom_cfg_loop_nest_t* loops, const loom_liveness_analysis_t* liveness,
    const loom_low_allocation_storage_lease_state_t* leases,
    const loom_op_t* backedge, const loom_low_placement_table_t* placement,
    loom_low_loop_reload_readers_t* out_readers) {
  const loom_block_t* latch = backedge->parent_block;
  const loom_op_t* keep = NULL;
  uint32_t update_order = LOOM_LOW_LOOP_RESULT_READY;
  for (uint16_t i = 0; i < latch->arg_count; ++i) {
    const loom_value_id_t id = loom_block_arg_id(latch, i);
    const loom_value_ordinal_t join =
        loom_module_value_ordinal_scratch_lookup(placement->module, id);
    const loom_low_placement_relation_range_t incoming =
        placement->ranges_by_result_ordinal[join];
    const loom_low_placement_relation_range_t outgoing =
        placement->ranges_by_source_ordinal[join];
    if (incoming.count != 2 || outgoing.count != 1 ||
        !loom_value_has_single_use(loom_module_value(placement->module, id))) {
      return NULL;
    }
    const loom_low_placement_relation_t* carry =
        &placement->relations
             [placement->relation_indices_by_source_ordinal[outgoing.start]];
    if (carry->op != backedge ||
        carry->cause != LOOM_LOW_PLACEMENT_CAUSE_LOW_BRANCH ||
        !loom_low_placement_relation_can_alias(carry)) {
      return NULL;
    }
    const loom_low_placement_relation_t* edges =
        &placement->relations[incoming.start];
    const uint32_t keep_index =
        edges[0].source_ordinal == carry->result_ordinal ? 0 : 1;
    const loom_low_placement_relation_t* same = &edges[keep_index];
    const loom_low_placement_relation_t* update = &edges[1 - keep_index];
    if (!loom_direct_branch_isa(same->op) ||
        !loom_direct_branch_isa(update->op) ||
        !loom_low_placement_relation_can_alias(same) ||
        !loom_low_placement_relation_can_alias(update) ||
        same->source_ordinal != carry->result_ordinal ||
        update->source_ordinal == carry->result_ordinal ||
        (keep && keep != same->op)) {
      return NULL;
    }
    keep = same->op;
    // A shared replacement can have competing destinations on this edge
    // or another. Only a dedicated replacement identifies one location.
    const loom_value_id_t replacement =
        placement->value_ids[update->source_ordinal];
    if (!loom_value_has_single_use(
            loom_module_value(placement->module, replacement))) {
      return NULL;
    }
    const uint32_t update_start =
        liveness->blocks[update->op->parent_block->region_index].start_point;
    if (loom_low_allocation_unit_liveness_storage_component_live_at_point(
            leases->unit_liveness, liveness, placement, carry->result_ordinal,
            /*unit_offset=*/0, carry->unit_count, update_start)) {
      return NULL;
    }
    if (leases->record_heads_by_value_ordinal) {
      update_order = loom_low_loop_merge_result_orders(
          update_order,
          loom_low_loop_payload_order(
              leases, placement, update->source_ordinal,
              (loom_low_loop_issue_scope_t){
                  .issue_block = update->op->parent_block->region_index,
                  .earlier_issue_block = UINT16_MAX,
                  .release_class_id = LOOM_LOW_STORAGE_LEASE_RELEASE_CLASS_NONE,
              }));
      // A shared partial wait requires one ordered group of pending results
      // issued in the updating block. Ready components add no demand.
      if (update_order == LOOM_LOW_LOOP_RESULT_UNKNOWN) {
        return NULL;
      }
    }
  }
  if (update_order != LOOM_LOW_LOOP_RESULT_READY &&
      !loom_low_loop_update_preserves_overlap(loops, liveness, leases,
                                              placement, backedge, keep,
                                              update_order, out_readers)) {
    return NULL;
  }
  return keep;
}

// Structural transfers can forward pending units into a skippable arm. Index
// only projected contents live across the decision. Canonical origins already
// follow arbitrary chains of slices and concats. Use the one-based test block
// to share scratch across loops without clearing it for every decision.
static iree_status_t loom_low_loop_index_escaping_contents(
    const loom_liveness_analysis_t* liveness,
    const loom_low_allocation_unit_liveness_t* units,
    const loom_module_t* module, loom_low_loop_reload_readers_t readers,
    iree_arena_allocator_t* arena, uint16_t** escape_blocks) {
  const uint32_t* origins = units->content_identity->origins;
  if (!origins) {
    return iree_ok_status();
  }
  const uint32_t start_point =
      liveness->blocks[readers.first_block].start_point;
  const loom_liveness_block_info_t* test =
      &liveness->blocks[readers.block_limit - 1];
  for (iree_host_size_t i = 0; i < test->live_out_count; ++i) {
    const loom_value_ordinal_t ordinal =
        loom_module_value_ordinal_scratch_lookup(module,
                                                 test->live_out_values[i]);
    const uint32_t start = units->values[ordinal].unit_point_start;
    if (start == UINT32_MAX) {
      continue;
    }
    const loom_liveness_interval_t* interval =
        loom_liveness_interval_for_value_ordinal(liveness, ordinal);
    if (interval->definition_point <= start_point ||
        interval->definition_point >= test->end_point) {
      continue;
    }
    for (uint32_t j = 0; j < interval->unit_count; ++j) {
      const uint32_t origin = origins[start + j];
      if (origin == start + j) {
        continue;
      }
      if (!*escape_blocks) {
        IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
            arena, units->point_count, sizeof(**escape_blocks),
            (void**)escape_blocks));
        memset(*escape_blocks, 0, units->point_count * sizeof(**escape_blocks));
      }
      (*escape_blocks)[origin] = readers.block_limit;
    }
  }
  return iree_ok_status();
}

static bool loom_low_loop_keeps_escaping_contents(
    const loom_liveness_analysis_t* liveness,
    const loom_low_allocation_unit_liveness_t* units,
    const loom_module_t* module, const loom_op_t* keep, uint16_t block_limit,
    const uint16_t* escape_blocks) {
  const loom_value_slice_t args = loom_direct_branch_args(keep);
  for (uint16_t i = 0; i < args.count; ++i) {
    const loom_value_ordinal_t ordinal =
        loom_module_value_ordinal_scratch_lookup(module, args.values[i]);
    const uint32_t start = units->values[ordinal].unit_point_start;
    if (start == UINT32_MAX) {
      continue;
    }
    const uint32_t count =
        loom_liveness_interval_for_value_ordinal(liveness, ordinal)->unit_count;
    for (uint32_t j = 0; j < count; ++j) {
      if (escape_blocks[start + j] == block_limit) {
        return true;
      }
    }
  }
  return false;
}

iree_status_t loom_low_allocation_mark_loop_updates(
    const loom_cfg_loop_nest_t* loops, const loom_liveness_analysis_t* liveness,
    const loom_low_allocation_storage_lease_state_t* leases,
    loom_low_placement_table_t* placement, iree_arena_allocator_t* arena,
    const loom_low_loop_reload_readers_t** out_reload_readers_by_block) {
  loom_low_loop_reload_readers_t* readers_by_block = NULL;
  uint16_t* escape_blocks = NULL;
  for (iree_host_size_t i = 0; i < loops->loop_count; ++i) {
    const loom_cfg_edge_info_t* edge =
        loom_cfg_loop_nest_unique_backedge(loops, loops->loops[i].header_index);
    if (!edge || !loom_direct_branch_isa(edge->terminator) ||
        edge->source_block_index == edge->target_block_index) {
      continue;
    }
    const loom_cfg_block_info_t* latch =
        &loops->graph->blocks[edge->source_block_index];
    if (!latch->block->arg_count || latch->predecessor_count != 2) {
      continue;
    }
    loom_low_loop_reload_readers_t readers = {0};
    const loom_op_t* keep = loom_low_loop_agreeing_keep(
        loops, liveness, leases, edge->terminator, placement, &readers);
    if (!keep) {
      continue;
    }
    if (readers.block_limit) {
      IREE_RETURN_IF_ERROR(loom_low_loop_index_escaping_contents(
          liveness, leases->unit_liveness, placement->module, readers, arena,
          &escape_blocks));
      if (escape_blocks &&
          loom_low_loop_keeps_escaping_contents(
              liveness, leases->unit_liveness, placement->module, keep,
              readers.block_limit, escape_blocks)) {
        continue;
      }
    }
    uint16_t reload_block = 0;
    for (uint16_t j = 0; j < latch->block->arg_count; ++j) {
      const loom_value_ordinal_t join =
          loom_module_value_ordinal_scratch_lookup(placement->module,
                                                   latch->block->arg_ids[j]);
      loom_low_placement_relation_t* edges =
          &placement
               ->relations[placement->ranges_by_result_ordinal[join].start];
      loom_low_placement_relation_t* update =
          &edges[edges[0].op == keep ? 1 : 0];
      update->flags |= LOOM_LOW_PLACEMENT_RELATION_FLAG_LOOP_UPDATE;
      reload_block = update->op->parent_block->region_index;
    }
    if (!readers.block_limit) {
      continue;
    }
    if (!readers_by_block) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          arena, loops->graph->block_count, sizeof(*readers_by_block),
          (void**)&readers_by_block));
      memset(readers_by_block, 0,
             loops->graph->block_count * sizeof(*readers_by_block));
    }
    readers_by_block[reload_block] = readers;
  }
  *out_reload_readers_by_block = readers_by_block;
  return iree_ok_status();
}
