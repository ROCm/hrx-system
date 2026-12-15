// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/allocation/branch_inputs.h"

#include <string.h>

#include "loom/codegen/low/storage_identity.h"
#include "loom/ir/module.h"
#include "loom/ops/op_defs.h"
#include "loom/util/adaptive_sort.h"

struct loom_low_branch_mask_t {
  // First packet able to activate lanes absent on entry, or NULL.
  const loom_op_t* replacement;
  // Block index at this position in the backward worklist.
  uint16_t pending;
  // Whether the current value is read under this block's entry mask.
  bool observed;
};

// The retained graph indexes only the immediate function region.
static const loom_op_t* loom_low_branch_outer_op(const loom_cfg_graph_t* graph,
                                                 const loom_op_t* op) {
  while (op->parent_block->parent_region != graph->region) {
    op = op->parent_block->parent_region->parent_op;
  }
  return op;
}

iree_status_t loom_low_branch_mask_record_replacement(
    const loom_cfg_graph_t* graph, const loom_op_t* op,
    iree_arena_allocator_t* scratch_arena, loom_low_branch_mask_t** masks) {
  if (!*masks) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        scratch_arena, graph->block_count, sizeof(**masks), (void**)masks));
    memset(*masks, 0, graph->block_count * sizeof(**masks));
  }
  op = loom_low_branch_outer_op(graph, op);
  loom_low_branch_mask_t* mask = &(*masks)[op->parent_block->region_index];
  if (!mask->replacement) {
    mask->replacement = op;
  }
  return iree_ok_status();
}

// Only a read reachable under the incoming mask demands the previous
// contents of its active lanes. After a replacement the register can carry
// values left by a different set of lanes. Project reads backward through
// the retained CFG, stopping at replacements and fresh definitions.
static bool loom_low_branch_reads_incoming_lanes(const loom_cfg_graph_t* graph,
                                                 loom_low_branch_mask_t* masks,
                                                 const loom_block_t* block,
                                                 loom_value_id_t value_id) {
  const loom_value_t* value = loom_module_value(graph->module, value_id);
  const bool argument = loom_value_is_block_arg(value);
  const loom_block_t* definition = argument
                                       ? loom_value_def_block(value)
                                       : loom_value_def_op(value)->parent_block;
  const loom_use_t* uses = loom_value_uses(value);
  uint32_t count = 0;
  for (uint32_t i = 0; i < value->use_count; ++i) {
    const loom_op_t* op = loom_use_user_op(uses[i]);
    // A backedge carrying the argument into itself preserves the register.
    // Propagate actual observations across it below.
    if (loom_direct_branch_isa(op) &&
        loom_direct_branch_dest(op)->arg_ids[loom_use_operand_index(uses[i])] ==
            value_id) {
      continue;
    }
    op = loom_low_branch_outer_op(graph, op);
    const uint16_t index = op->parent_block->region_index;
    loom_low_branch_mask_t* mask = &masks[index];
    // Scheduling preserves the order of a lane read and a mask replacement.
    if (!mask->observed &&
        (!mask->replacement ||
         op->block_ordinal <= mask->replacement->block_ordinal)) {
      mask->observed = true;
      masks[count++].pending = index;
    }
  }
  const loom_low_branch_mask_t* entry = &masks[block->region_index];
  // If this block replaces the mask, only its own prefix can read it.
  for (uint32_t i = 0; i < count && !entry->observed && !entry->replacement;
       ++i) {
    const uint16_t index = masks[i].pending;
    const bool defines = graph->blocks[index].block == definition;
    if (defines && !argument) {
      continue;
    }
    const loom_cfg_edge_index_span_t incoming =
        loom_cfg_graph_predecessor_edges(graph, index);
    for (iree_host_size_t j = 0; j < incoming.count; ++j) {
      const loom_cfg_edge_info_t* edge =
          loom_cfg_graph_edge(graph, incoming.values[j]);
      loom_low_branch_mask_t* mask = &masks[edge->source_block_index];
      if (mask->observed || mask->replacement ||
          (defines &&
           loom_direct_branch_args(edge->terminator)
                   .values[loom_value_def_index(value)] != value_id)) {
        continue;
      }
      mask->observed = true;
      masks[count++].pending = edge->source_block_index;
    }
  }
  const bool observed = entry->observed;
  for (uint32_t i = 0; i < count; ++i) {
    masks[masks[i].pending].observed = false;
  }
  return observed;
}

bool loom_low_branch_inputs_index_live_through(
    const loom_liveness_analysis_t* liveness, const loom_cfg_graph_t* graph,
    const loom_low_descriptor_set_t* descriptors, loom_low_branch_mask_t* masks,
    const loom_value_ordinal_t* owners,
    loom_low_placement_relation_range_t* sources,
    loom_low_placement_relation_range_t* arguments) {
  bool found = false;
  for (iree_host_size_t b = 0; b < liveness->block_count; ++b) {
    const loom_liveness_block_info_t* info = &liveness->blocks[b];
    const loom_block_t* block = info->block;
    if (!info->live_in_count || !block->arg_count) {
      continue;
    }
    // An outgoing edge can require an argument's register even if every
    // incoming edge is ordinary. Reset only the owners queried by this block.
    bool required = false;
    for (uint16_t i = 0; i < block->arg_count; ++i) {
      const loom_value_ordinal_t argument =
          loom_module_value_ordinal_scratch_lookup(liveness->module,
                                                   block->arg_ids[i]);
      loom_low_placement_relation_range_t* source = &sources[owners[argument]];
      source->start = 0;
      if (source->count &&
          liveness->value_interval_indices[argument] != UINT32_MAX) {
        arguments[owners[argument]].count = 1;
        required = true;
      }
    }
    if (!required) {
      continue;
    }
    for (iree_host_size_t i = 0; i < info->live_in_count; ++i) {
      const loom_value_ordinal_t value =
          loom_module_value_ordinal_scratch_lookup(liveness->module,
                                                   info->live_in_values[i]);
      const loom_value_ordinal_t owner = owners[value];
      if (!arguments[owner].count) {
        continue;
      }
      const loom_liveness_interval_t* interval =
          loom_liveness_interval_for_value_ordinal(liveness, value);
      if (masks &&
          iree_any_bit_set(
              descriptors->reg_classes[interval->value_class.register_class_id]
                  .flags,
              LOOM_LOW_REG_CLASS_FLAG_LANE_MASKED) &&
          !loom_low_branch_reads_incoming_lanes(graph, masks, block,
                                                info->live_in_values[i])) {
        continue;
      }
      sources[owner].start = value + 1;
    }
    for (uint16_t i = 0; i < block->arg_count; ++i) {
      const loom_value_ordinal_t argument =
          loom_module_value_ordinal_scratch_lookup(liveness->module,
                                                   block->arg_ids[i]);
      const uint32_t live_through = sources[owners[argument]].start;
      arguments[owners[argument]].count = 0;
      if (live_through &&
          liveness->value_interval_indices[argument] != UINT32_MAX) {
        arguments[argument].start = live_through;
        found = true;
      }
    }
  }
  return found;
}

// Only transparent SSA bit identities can prove equality across inputs.
static bool loom_low_branch_inputs_agree(const loom_low_branch_inputs_t* inputs,
                                         loom_value_ordinal_t a,
                                         loom_value_ordinal_t b) {
  if (a == b) {
    return true;
  }
  const uint32_t first = inputs->unit_starts[a];
  const uint32_t second = inputs->unit_starts[b];
  const uint32_t count = inputs->unit_starts[a + 1] - first;
  bool equal = true;
  for (uint32_t u = 0; u < count && equal; ++u) {
    equal = loom_low_storage_identity_origin(inputs->unit_origins, first + u) ==
            loom_low_storage_identity_origin(inputs->unit_origins, second + u);
  }
  return equal;
}

// Sibling arguments observe one value if every predecessor passes the
// equality check. This lets a backedge forward them by separate names.
// Only the first name links to a live-through value or an unchanged incoming
// version. The input check below must prove that link on every predecessor.
static void loom_low_branch_inputs_link_arguments(
    const loom_low_branch_inputs_t* inputs,
    loom_low_placement_relation_range_t* ranges) {
  for (uint32_t i = 0; i < inputs->count; ++i) {
    ranges[inputs->owners[inputs->rows[i]->result_ordinal]].start = 0;
  }
  for (uint32_t i = 0; i < inputs->count; ++i) {
    const loom_low_placement_relation_t* input = inputs->rows[i];
    const loom_value_ordinal_t argument = input->result_ordinal;
    uint32_t* first = &ranges[inputs->owners[argument]].start;
    loom_value_ordinal_t version = inputs->versions[argument];
    if (*first && inputs->rows[*first - 1]->op == input->op) {
      version = inputs->rows[*first - 1]->result_ordinal;
    } else {
      *first = i + 1;
      const uint32_t live_through = inputs->arguments[argument].start;
      if (live_through) {
        version = live_through - 1;
      }
    }
    if (version == LOOM_VALUE_ORDINAL_INVALID || version == argument) {
      continue;
    }
    for (uint32_t u = 0; u < input->unit_count; ++u) {
      inputs->unit_origins[inputs->unit_starts[argument] + u] =
          loom_low_storage_identity_origin(inputs->unit_origins,
                                           inputs->unit_starts[version] + u);
    }
  }
}

typedef struct loom_low_branch_live_input_t {
  // Original SSA value needing its required register.
  loom_value_ordinal_t value;
  // Half-open semantic lifetime before physical reservations are merged.
  loom_liveness_segment_t segment;
} loom_low_branch_live_input_t;

static bool loom_low_branch_live_input_less(
    const loom_low_branch_live_input_t* a,
    const loom_low_branch_live_input_t* b) {
  if (a->segment.start_point != b->segment.start_point) {
    return a->segment.start_point < b->segment.start_point;
  }
  return a->value < b->value;
}

LOOM_DEFINE_ADAPTIVE_SORT(loom_low_branch_sort_live_inputs,
                          loom_low_branch_live_input_t,
                          loom_low_branch_live_input_less)

// Different predecessors may bind independent producers to one register.
// Keep the longest live segment per owner. Every shorter overlapping segment
// must agree with it, and holes between segments remain available for reuse.
static iree_status_t loom_low_branch_inputs_check_lifetimes(
    const loom_low_branch_inputs_t* inputs,
    const loom_liveness_analysis_t* liveness,
    loom_low_allocation_target_constraints_t* constraints,
    loom_low_placement_relation_range_t* ranges,
    iree_arena_allocator_t* arena) {
  uint32_t count = 0;
  for (loom_value_ordinal_t v = 0; v < liveness->value_count; ++v) {
    if (ranges[inputs->owners[v]].count == UINT32_MAX) {
      count += loom_liveness_segment_range_for_value_ordinal(liveness, v).count;
    }
  }
  loom_low_branch_live_input_t* live = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(arena, count, sizeof(*live), (void**)&live));
  uint32_t cursor = 0;
  for (loom_value_ordinal_t v = 0; v < liveness->value_count; ++v) {
    loom_low_placement_relation_range_t* range = &ranges[inputs->owners[v]];
    if (range->count != UINT32_MAX) {
      continue;
    }
    range->start = 0;
    const loom_liveness_segment_range_t segments =
        loom_liveness_segment_range_for_value_ordinal(liveness, v);
    for (uint32_t i = 0; i < segments.count; ++i) {
      live[cursor++] = (loom_low_branch_live_input_t){
          .value = v,
          .segment = liveness->segments[segments.start + i],
      };
    }
  }
  loom_low_branch_sort_live_inputs(live, count);
  for (uint32_t i = 0; i < count; ++i) {
    const loom_low_branch_live_input_t* current = &live[i];
    uint32_t* last = &ranges[inputs->owners[current->value]].start;
    if (*last) {
      const loom_low_branch_live_input_t* previous = &live[*last - 1];
      if (current->segment.start_point < previous->segment.end_point &&
          !loom_low_branch_inputs_agree(inputs, previous->value,
                                        current->value)) {
        IREE_RETURN_IF_ERROR(
            loom_low_allocation_target_constraints_emit_input_conflict(
                constraints, NULL, liveness->value_ids[previous->value],
                liveness->value_ids[current->value]));
        break;
      }
      if (current->segment.end_point <= previous->segment.end_point) {
        continue;
      }
    }
    *last = i + 1;
  }
  return iree_ok_status();
}

iree_status_t loom_low_branch_inputs_select(
    const loom_low_branch_inputs_t* inputs,
    const loom_liveness_analysis_t* liveness,
    loom_low_allocation_target_constraints_t* constraints,
    loom_low_placement_relation_range_t* ranges,
    iree_arena_allocator_t* scratch_arena, uint32_t* out_shared_input_count) {
  *out_shared_input_count = 0;
  loom_low_branch_inputs_link_arguments(inputs, ranges);
  bool competing = false;
  for (uint32_t i = 0; i < inputs->count; ++i) {
    const loom_low_placement_relation_t* input = inputs->rows[i];
    loom_low_placement_relation_range_t* range =
        &ranges[inputs->owners[input->result_ordinal]];
    range->start = 0;
    // Equal producers can overlap freely. Only components with genuinely
    // different required contents need the sparse lifetime sweep.
    if (iree_any_bit_set(input->flags, LOOM_LOW_PLACEMENT_RELATION_FLAG_HARD) &&
        range->count != UINT32_MAX &&
        !loom_low_branch_inputs_agree(inputs, range->count - 1,
                                      input->source_ordinal)) {
      range->count = UINT32_MAX;
      competing = true;
    }
  }

  // Each predecessor supplies one input per storage owner. Prefer a required
  // identity, then an input that already occupies the destination.
  for (uint32_t begin = 0; begin < inputs->count;) {
    uint32_t end = begin;
    while (end < inputs->count &&
           inputs->rows[end]->op == inputs->rows[begin]->op) {
      const loom_low_placement_relation_t* input = inputs->rows[end];
      const loom_value_ordinal_t owner = inputs->owners[input->result_ordinal];
      uint32_t* selected = &ranges[owner].start;
      if (*selected <= begin ||
          (inputs->owners[input->source_ordinal] == owner &&
           !iree_any_bit_set(inputs->rows[*selected - 1]->flags,
                             LOOM_LOW_PLACEMENT_RELATION_FLAG_HARD))) {
        *selected = end + 1;
      }
      ++end;
    }
    for (uint32_t i = begin; i < end; ++i) {
      loom_low_placement_relation_t* input = inputs->rows[i];
      const loom_value_ordinal_t owner = inputs->owners[input->result_ordinal];
      const uint32_t selected_index = ranges[owner].start - 1;
      const loom_low_placement_relation_t* selected =
          inputs->rows[selected_index];
      // Compare the provider with each explicit sibling and once with
      // the implicit observation of an older, still-live register value.
      const bool provider = i == selected_index;
      loom_value_ordinal_t observed = input->source_ordinal;
      if (provider) {
        const uint32_t live_through =
            inputs->arguments[input->result_ordinal].start;
        if (!live_through) {
          continue;
        }
        observed = live_through - 1;
      }
      if (!loom_low_branch_inputs_agree(inputs, observed,
                                        selected->source_ordinal)) {
        const loom_value_id_t a = liveness->value_ids[observed];
        const loom_value_id_t b = liveness->value_ids[selected->source_ordinal];
        IREE_RETURN_IF_ERROR(
            loom_low_allocation_target_constraints_emit_input_conflict(
                constraints, input->op, i <= selected_index ? a : b,
                i <= selected_index ? b : a));
        continue;
      }
      if (!provider &&
          !iree_any_bit_set(input->flags,
                            LOOM_LOW_PLACEMENT_RELATION_FLAG_HARD)) {
        input->flags |= LOOM_LOW_PLACEMENT_RELATION_FLAG_SHARED_INPUT;
        input->source_operand_index = selected->source_operand_index;
        input->source_ordinal = selected->source_ordinal;
        ++*out_shared_input_count;
      }
    }
    begin = end;
  }
  if (competing && constraints->error_count == 0) {
    return loom_low_branch_inputs_check_lifetimes(inputs, liveness, constraints,
                                                  ranges, scratch_arena);
  }
  return iree_ok_status();
}
