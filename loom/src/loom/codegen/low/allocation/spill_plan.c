// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/allocation/spill_plan.h"

#include <string.h>

#include "iree/base/internal/math.h"
#include "loom/codegen/low/allocation/live_range.h"
#include "loom/codegen/low/allocation/spill_storage.h"
#include "loom/codegen/low/function.h"
#include "loom/codegen/low/register_parts.h"
#include "loom/codegen/low/rematerialization_facts.h"
#include "loom/ir/module.h"
#include "loom/ops/low/capture.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/low/storage.h"
#include "loom/target/registers.h"
#include "loom/util/adaptive_sort.h"
#include "loom/util/cfg_graph.h"

iree_status_t loom_low_allocation_spill_plan_define_parts(
    const loom_local_value_domain_t* value_domain,
    const loom_low_descriptor_set_t* descriptors,
    const loom_low_allocation_assignment_t* assignments,
    loom_low_allocation_spill_plan_t* spill_plans,
    iree_host_size_t spill_plan_count, iree_arena_allocator_t* scratch_arena) {
  bool analyzed = false;
  uint32_t* masks = NULL;
  for (iree_host_size_t i = 0; i < spill_plan_count; ++i) {
    loom_low_allocation_spill_plan_t* plan = &spill_plans[i];
    const uint16_t class_id =
        assignments[plan->assignment_index].descriptor_reg_class_id;
    const uint32_t full_mask =
        descriptors->reg_classes[class_id].full_register_part_mask;
    if (full_mask == 0) {
      continue;
    }
    if (!analyzed) {
      IREE_RETURN_IF_ERROR(loom_low_register_parts_analyze(
          value_domain, descriptors, scratch_arena, &masks));
      analyzed = true;
    }
    if (masks != NULL) {
      const uint32_t mask =
          masks[loom_local_value_domain_ordinal(value_domain, plan->value_id)] &
          full_mask;
      plan->defined_parts = mask == full_mask ? 0 : mask;
    }
  }
  return iree_ok_status();
}

// Operand spilling does not rewrite attributes or dependent types. Their
// referenced argument retains its definition and incoming payloads, with a
// store at block entry instead of predecessor stores and argument removal.
static bool loom_low_allocation_spill_plan_removes_argument(
    const loom_module_t* module, const loom_region_t* body,
    loom_value_id_t value_id) {
  const loom_value_t* value = loom_module_value(module, value_id);
  return loom_value_is_block_arg(value) &&
         loom_value_def_block(value) != loom_region_const_entry_block(body) &&
         !loom_value_has_attribute_uses(value) &&
         !loom_module_value_has_type_uses(module, value_id);
}

static uint32_t loom_low_allocation_spill_plan_natural_chunk_units(
    uint32_t unit_count) {
  if (unit_count >= 4) {
    return 4;
  }
  if (unit_count >= 2) {
    return 2;
  }
  return 1;
}

static iree_status_t loom_low_allocation_spill_plan_byte_size(
    uint32_t unit_count, uint16_t spill_unit_bits, uint32_t* out_byte_size) {
  const uint64_t byte_size = ((uint64_t)unit_count * spill_unit_bits + 7u) / 8u;
  if (byte_size > UINT32_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "spill slot byte size exceeds uint32_t");
  }
  *out_byte_size = (uint32_t)byte_size;
  return iree_ok_status();
}

iree_status_t loom_low_allocation_spill_plan_layout(
    const loom_low_allocation_assignment_t* assignment,
    const loom_low_reg_class_t* reg_class, uint32_t* out_byte_size,
    uint32_t* out_byte_alignment) {
  IREE_RETURN_IF_ERROR(loom_low_allocation_spill_plan_byte_size(
      assignment->unit_count, reg_class->spill_unit_bits, out_byte_size));
  const uint32_t unit_byte_size =
      ((uint32_t)reg_class->spill_unit_bits + 7u) / 8u;
  const uint32_t chunk_units =
      loom_low_allocation_spill_plan_natural_chunk_units(
          assignment->unit_count);
  const uint32_t minimum_alignment = 1u
                                     << (reg_class->spill_alignment_log2 & 15u);
  const uint32_t maximum_alignment = 1u
                                     << (reg_class->spill_alignment_log2 >> 4);
  *out_byte_alignment = iree_math_round_up_to_pow2_u32(
      iree_max(minimum_alignment,
               iree_min(unit_byte_size * chunk_units, maximum_alignment)));
  return iree_ok_status();
}

// A spilled register range admits a narrow slice reload when its units can
// be addressed individually in bytes.
static bool loom_low_allocation_spill_plan_slice_reload_byte_size(
    const loom_module_t* module, uint32_t unit_count, uint32_t spill_byte_size,
    const loom_op_t* use_op, uint32_t* out_reload_byte_size) {
  *out_reload_byte_size = 0;
  if (!loom_low_slice_isa(use_op) || spill_byte_size % unit_count != 0) {
    return false;
  }
  const uint32_t unit_byte_size = spill_byte_size / unit_count;
  const loom_type_t result_type =
      loom_module_value_type(module, loom_low_slice_result(use_op));
  *out_reload_byte_size =
      unit_byte_size * loom_low_register_type_unit_count(result_type);
  return true;
}

bool loom_low_allocation_spill_plan_use_full_slice_reload(
    uint32_t slice_count, uint64_t narrow_reload_bytes,
    uint32_t spill_byte_size) {
  return slice_count > 1 &&
         (narrow_reload_bytes > spill_byte_size ||
          slice_count >=
              LOOM_LOW_ALLOCATION_DENSE_SLICE_RELOAD_MIN_SLICE_COUNT);
}

typedef struct loom_low_spill_materialization_slice_group_t {
  // Earliest slice operation in source program order.
  loom_op_t* first_slice_op;
  // Total bytes required by independent narrow reloads.
  uint64_t narrow_reload_bytes;
  // First target slot reserved for this group.
  uint32_t target_start;
  // Next target slot to initialize while populating this group.
  uint32_t target_cursor;
  // Number of slice uses in this group.
  uint32_t slice_count;
  // Dense block/call scope shared by the slice uses.
  iree_host_size_t scope_index;
  // True when one full reload replaces the independent narrow reloads.
  bool use_full_reload;
} loom_low_spill_materialization_slice_group_t;

// Slot sharing is decided before reloads or edge stores are planned. Only
// independent arguments can add writers.
enum loom_low_spill_sharing_e {
  LOOM_LOW_SPILL_SHARING_NONE = 0,
  LOOM_LOW_SPILL_SHARING_REQUIRED,
  LOOM_LOW_SPILL_SHARING_FORWARDED,
  LOOM_LOW_SPILL_SHARING_WRITERS,
  // At least one writer packs the complete update before the branch.
  LOOM_LOW_SPILL_SHARING_PACKED_WRITERS,
};
typedef uint8_t loom_low_spill_sharing_t;

typedef struct loom_low_spill_extent_t {
  // First block whose execution may read or write the slot.
  uint16_t first_block;
  // Last block whose execution may read or write the slot, inclusive.
  uint16_t last_block;
  // How the slot acquired additional names.
  loom_low_spill_sharing_t sharing;
} loom_low_spill_extent_t;

typedef struct loom_low_spill_materialization_plan_builder_t {
  // Immutable allocation snapshot supplying assignments and CFG adjacency.
  const loom_low_allocation_table_t* table;
  // Selected spill plans in materialization order.
  const loom_low_allocation_spill_plan_t* spill_plans;
  // Number of records in |spill_plans| and |records|.
  uint32_t spill_plan_count;
  // Function body represented by the allocation snapshot.
  const loom_region_t* body;
  // Temporary arena released after the retained plan is copied.
  iree_arena_allocator_t scratch_arena;
  // Action vector under construction.
  loom_low_spill_materialization_action_t* actions;
  // Number of initialized records in |actions|.
  uint32_t action_count;
  // Allocated record capacity in |actions|.
  iree_host_size_t action_capacity;
  // Shared-slice operand target vector under construction.
  loom_use_t* targets;
  // Number of initialized records in |targets|.
  uint32_t target_count;
  // Allocated record capacity in |targets|.
  iree_host_size_t target_capacity;
  // Exact per-spill records under construction.
  loom_low_spill_materialization_record_t* records;
  // Branch uses which receive the representative's reload instead of their own.
  loom_low_spill_shared_input_t* shared_inputs;
  // Earliest traffic-producing plan sharing each reservation, or NULL when
  // active plans have independent slots.
  uint32_t* slot_representatives;
  // Selected spill plan for each value, including names sharing one slot.
  loom_value_u32_scratch_t* value_index;
  // Union of occupied blocks for each plan carrying multiple names.
  // Absent on the independent-value path. An empty entry has no sharing.
  loom_low_spill_extent_t* shared_extents;
  // Reused group index plus one indexed by block/call scope.
  uint32_t* slice_group_indices_plus_one_by_scope;
  // Reused slice groups bounded by selected-value uses and reload scopes.
  loom_low_spill_materialization_slice_group_t* slice_groups;
} loom_low_spill_materialization_plan_builder_t;

bool loom_low_spill_materialization_plan_query_traffic(
    const loom_module_t* module,
    const loom_low_allocation_spill_plan_t* spill_plans,
    const loom_low_spill_materialization_plan_t* plan,
    iree_host_size_t action_index,
    loom_low_spill_materialization_traffic_t* out_traffic) {
  IREE_ASSERT_LT(action_index, plan->action_count);
  const loom_low_spill_materialization_action_t* action =
      &plan->actions[action_index];
  const loom_low_allocation_spill_plan_t* spill_plan =
      &spill_plans[action->spill_plan_index];
  const loom_type_t slot_type =
      loom_module_value_type(module, spill_plan->value_id);
  *out_traffic = (loom_low_spill_materialization_traffic_t){
      .moves_source = action->moves_source,
      .defined_parts = spill_plan->defined_parts,
      .value_type = slot_type,
      .slot_unit_count = loom_low_register_type_unit_count(slot_type),
  };
  switch (action->kind) {
    case LOOM_LOW_SPILL_MATERIALIZATION_ACTION_DEFINITION_STORE:
      out_traffic->kind = LOOM_LOW_SPILL_MATERIALIZATION_TRAFFIC_STORE;
      return true;
    case LOOM_LOW_SPILL_MATERIALIZATION_ACTION_EDGE_STORE:
      out_traffic->kind = LOOM_LOW_SPILL_MATERIALIZATION_TRAFFIC_STORE;
      out_traffic->value_type = loom_module_value_type(
          module, loom_low_spill_materialization_edge_source(action));
      return true;
    case LOOM_LOW_SPILL_MATERIALIZATION_ACTION_OPERAND_RELOAD:
    case LOOM_LOW_SPILL_MATERIALIZATION_ACTION_SHARED_SLICE_RELOAD:
      out_traffic->kind = LOOM_LOW_SPILL_MATERIALIZATION_TRAFFIC_RELOAD;
      return true;
    case LOOM_LOW_SPILL_MATERIALIZATION_ACTION_NARROW_SLICE_RELOAD:
      out_traffic->kind = LOOM_LOW_SPILL_MATERIALIZATION_TRAFFIC_RELOAD;
      out_traffic->value_type = loom_module_value_type(
          module,
          loom_low_slice_result(action->value.narrow_slice_reload.slice_op));
      out_traffic->unit_offset = (uint32_t)loom_low_slice_offset(
          action->value.narrow_slice_reload.slice_op);
      return true;
    case LOOM_LOW_SPILL_MATERIALIZATION_ACTION_REMOVE_ARGUMENTS:
      return false;
  }
  IREE_ASSERT_UNREACHABLE("unknown spill materialization action kind");
  IREE_BUILTIN_UNREACHABLE();
}

typedef struct loom_low_spill_materialization_instruction_sort_t {
  // Retained instruction projection copied after sorting.
  loom_low_spill_materialization_instruction_t instruction;
  // Insertion class and order for instructions sharing one anchor.
  uint32_t insertion_order;
} loom_low_spill_materialization_instruction_sort_t;

#define LOOM_LOW_SPILL_MATERIALIZATION_ORDINARY_ORDER_BIT (UINT32_C(1) << 31)

static uint32_t loom_low_spill_materialization_instruction_point(
    const loom_liveness_analysis_t* liveness,
    const loom_low_spill_materialization_instruction_t* instruction) {
  const loom_liveness_operation_point_t* operation =
      loom_liveness_operation_at(liveness, instruction->operation_index);
  if (loom_low_spill_materialization_instruction_is_after(instruction)) {
    return operation->end_point;
  }
  IREE_ASSERT_LT(operation->start_point, UINT32_MAX);
  return operation->start_point + 1u;
}

static bool loom_low_spill_materialization_instruction_less(
    const loom_liveness_analysis_t* liveness,
    const loom_low_spill_materialization_instruction_sort_t* lhs,
    const loom_low_spill_materialization_instruction_sort_t* rhs) {
  const uint32_t lhs_point = loom_low_spill_materialization_instruction_point(
      liveness, &lhs->instruction);
  const uint32_t rhs_point = loom_low_spill_materialization_instruction_point(
      liveness, &rhs->instruction);
  if (lhs_point != rhs_point) {
    return lhs_point < rhs_point;
  }
  const bool lhs_after =
      loom_low_spill_materialization_instruction_is_after(&lhs->instruction);
  const bool rhs_after =
      loom_low_spill_materialization_instruction_is_after(&rhs->instruction);
  if (lhs_after != rhs_after) {
    return !lhs_after;
  }
  return lhs->insertion_order < rhs->insertion_order;
}

LOOM_DEFINE_ADAPTIVE_SORT_WITH_CONTEXT_OUTLINED_HEAP(
    loom_low_spill_materialization_sort_instructions,
    loom_low_spill_materialization_instruction_sort_t,
    const loom_liveness_analysis_t*,
    loom_low_spill_materialization_instruction_less)

static void loom_low_spill_materialization_append_action(
    loom_low_spill_materialization_plan_builder_t* builder,
    loom_low_spill_materialization_action_t action) {
  IREE_ASSERT_LT(builder->action_count, builder->action_capacity);
  builder->actions[builder->action_count++] = action;
}

static loom_low_spill_sharing_t loom_low_spill_sharing(
    const loom_low_spill_materialization_plan_builder_t* builder,
    uint32_t index) {
  return builder->shared_extents && index != LOOM_VALUE_ORDINAL_INVALID
             ? builder->shared_extents[index].sharing
             : LOOM_LOW_SPILL_SHARING_NONE;
}

static iree_status_t loom_low_spill_materialization_initialize_values(
    loom_low_spill_materialization_plan_builder_t* builder) {
  uint64_t initial_use_count = 0;
  uint64_t predecessor_count = 0;
  uint32_t maximum_initial_use_count = 0;
  const loom_liveness_analysis_t* liveness = &builder->table->liveness;
  const uint32_t candidate_count = builder->shared_extents
                                       ? liveness->value_count
                                       : builder->spill_plan_count;
  uint32_t value_count = 0;
  for (uint32_t i = 0; i < candidate_count; ++i) {
    const loom_value_id_t value_id = builder->shared_extents
                                         ? liveness->value_ids[i]
                                         : builder->spill_plans[i].value_id;
    if (loom_value_u32_scratch_load(builder->value_index, value_id) ==
        LOOM_VALUE_ORDINAL_INVALID) {
      continue;
    }
    ++value_count;
    const loom_value_t* value =
        loom_module_value(builder->table->module, value_id);
    initial_use_count += value->use_count;
    maximum_initial_use_count =
        iree_max(maximum_initial_use_count, value->use_count);
    if (loom_value_is_block_arg(value)) {
      const loom_block_t* block = loom_value_def_block(value);
      if (block != loom_region_const_entry_block(builder->body)) {
        predecessor_count +=
            loom_cfg_graph_predecessors(&builder->table->cfg_graph,
                                        loom_block_region_index(block))
                .count;
      }
    }
  }

  // At most one reload per original use, one store or signature edit per
  // value, and one incoming store per predecessor of each removed argument.
  const uint64_t action_capacity =
      initial_use_count + value_count + predecessor_count;
  if (action_capacity > LOOM_LOW_SPILL_MATERIALIZATION_INSTRUCTION_AFTER_BIT) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "spill materialization action count overflow");
  }
  builder->action_capacity = (iree_host_size_t)action_capacity;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      &builder->scratch_arena, builder->action_capacity,
      sizeof(*builder->actions), (void**)&builder->actions));
  builder->target_capacity = (iree_host_size_t)initial_use_count;
  if (builder->target_capacity != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        &builder->scratch_arena, builder->target_capacity,
        sizeof(*builder->targets), (void**)&builder->targets));
  }
  const iree_host_size_t slice_group_capacity = iree_min(
      (iree_host_size_t)maximum_initial_use_count,
      builder->body->block_count + builder->table->call_boundaries.count);
  if (slice_group_capacity != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        &builder->scratch_arena, slice_group_capacity,
        sizeof(*builder->slice_groups), (void**)&builder->slice_groups));
  }
  return iree_ok_status();
}

// Direct branch relations are collected in operand order within liveness
// operation order. Retain only the occurrences that share a selected input.
static iree_status_t loom_low_spill_materialization_index_shared_inputs(
    loom_low_spill_materialization_plan_builder_t* builder,
    iree_arena_allocator_t* arena) {
  const loom_low_placement_table_t* placement = &builder->table->placement;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, placement->shared_input_count, sizeof(*builder->shared_inputs),
      (void**)&builder->shared_inputs));
  uint32_t count = 0;
  for (uint32_t i = 0; i < placement->edge_relation_count; ++i) {
    const loom_low_placement_relation_t* input =
        &placement->relations[placement->edge_relation_indices[i]];
    if (iree_any_bit_set(input->flags,
                         LOOM_LOW_PLACEMENT_RELATION_FLAG_SHARED_INPUT)) {
      builder->shared_inputs[count++] = (loom_low_spill_shared_input_t){
          .operation_index = loom_liveness_operation_index_for_op(
              &builder->table->liveness, input->op),
          .operand_index = loom_value_def_index(loom_module_value(
              placement->module, placement->value_ids[input->result_ordinal])),
          .source_operand_index = input->source_operand_index,
      };
    }
  }
  IREE_ASSERT_EQ(count, placement->shared_input_count);
  return iree_ok_status();
}

// An alias or a payload already in the successor slot needs no reload.
static bool loom_low_spill_materialization_skips_reload(
    const loom_low_spill_materialization_plan_builder_t* builder,
    uint32_t plan_index, loom_use_t use) {
  const loom_op_t* user = loom_use_user_op(use);
  if (!loom_direct_branch_isa(user)) {
    // A nonwriting alias can keep its operand as long as the definition
    // survives. The alias needs no store of its own.
    return iree_any_bit_set(loom_use_flags(use), LOOM_USE_FLAG_IDENTITY) &&
           loom_low_spill_sharing(builder, plan_index) ==
               LOOM_LOW_SPILL_SHARING_REQUIRED &&
           !loom_low_allocation_spill_plan_removes_argument(
               builder->table->module, builder->body,
               loom_op_const_operands(user)[loom_use_operand_index(use)]);
  }
  const uint16_t operand_index = loom_use_operand_index(use);
  if (builder->shared_inputs) {
    const uint32_t operation_index =
        loom_liveness_operation_index_for_op(&builder->table->liveness, user);
    uint32_t first = 0;
    uint32_t end = builder->table->placement.shared_input_count;
    while (first < end) {
      const uint32_t middle = first + (end - first) / 2;
      const loom_low_spill_shared_input_t* input =
          &builder->shared_inputs[middle];
      if (input->operation_index == operation_index &&
          input->operand_index == operand_index) {
        return true;
      }
      if (input->operation_index < operation_index ||
          (input->operation_index == operation_index &&
           input->operand_index < operand_index)) {
        first = middle + 1;
      } else {
        end = middle;
      }
    }
  }
  const loom_value_id_t argument =
      loom_direct_branch_dest(user)->arg_ids[operand_index];
  return loom_value_u32_scratch_load(builder->value_index, argument) ==
             plan_index &&
         loom_low_allocation_spill_plan_removes_argument(
             builder->table->module, builder->body, argument);
}

// Entry arguments and call results keep exclusive cells so their definition
// stores can join the ABI transport. Other slots may be reused by block.
static bool loom_low_spill_has_abi_slot(const loom_value_t* value) {
  return loom_value_is_block_arg(value)
             ? loom_block_region_index(loom_value_def_block(value)) == 0
             : loom_low_func_call_isa(loom_value_def_op(value));
}

static bool loom_low_spill_materialization_try_slice_use(
    const loom_low_spill_materialization_plan_builder_t* builder,
    const loom_low_allocation_assignment_t* assignment,
    const loom_low_allocation_spill_plan_t* spill_plan, loom_use_t source_use,
    loom_op_t** out_slice_op, iree_host_size_t* out_scope_index,
    uint32_t* out_reload_byte_size) {
  loom_op_t* slice_op = loom_use_user_op(source_use);
  if (!loom_low_allocation_spill_plan_slice_reload_byte_size(
          builder->table->module, assignment->unit_count, spill_plan->byte_size,
          slice_op, out_reload_byte_size) ||
      !loom_region_try_block_index(builder->body, slice_op->parent_block,
                                   NULL)) {
    return false;
  }
  // A shared slot needs its own definition. A slice live outside this
  // block can outlast the source reservation, which is reused by block.
  const uint32_t index = loom_value_u32_scratch_load(
      builder->value_index, loom_low_slice_result(slice_op));
  if (index != LOOM_VALUE_ORDINAL_INVALID) {
    const loom_low_allocation_assignment_t* slice_assignment =
        &builder->table
             ->assignments[builder->spill_plans[index].assignment_index];
    const loom_liveness_block_info_t* block =
        &builder->table->liveness
             .blocks[loom_block_region_index(slice_op->parent_block)];
    const bool escapes_block =
        slice_assignment->start_point < block->start_point ||
        slice_assignment->end_point > block->end_point;
    if (loom_low_spill_sharing(builder, index) ||
        (escapes_block && !loom_low_spill_has_abi_slot(loom_module_value(
                              builder->table->module, assignment->value_id)))) {
      return false;
    }
  }
  *out_slice_op = slice_op;
  *out_scope_index =
      loom_low_call_boundary_scope(&builder->table->call_boundaries, slice_op);
  return true;
}

static void loom_low_spill_materialization_prepare_slice_groups(
    loom_low_spill_materialization_plan_builder_t* builder,
    uint32_t spill_plan_index, loom_value_id_t value_id,
    uint32_t* out_group_count) {
  *out_group_count = 0;
  const loom_low_allocation_spill_plan_t* spill_plan =
      &builder->spill_plans[spill_plan_index];
  const loom_low_allocation_assignment_t* assignment =
      &builder->table->assignments[spill_plan->assignment_index];
  if (assignment->unit_count <= 1 ||
      spill_plan->byte_size % assignment->unit_count != 0) {
    return;
  }

  const loom_value_t* value =
      loom_module_value(builder->table->module, value_id);
  const loom_use_t* source_uses = loom_value_uses(value);
  for (uint32_t i = 0; i < value->use_count; ++i) {
    loom_op_t* slice_op = NULL;
    uint32_t reload_byte_size = 0;
    iree_host_size_t scope_index = 0;
    if (!loom_low_spill_materialization_try_slice_use(
            builder, assignment, spill_plan, source_uses[i], &slice_op,
            &scope_index, &reload_byte_size)) {
      continue;
    }
    uint32_t group_index =
        builder->slice_group_indices_plus_one_by_scope[scope_index];
    if (group_index == 0) {
      group_index = (*out_group_count)++;
      builder->slice_group_indices_plus_one_by_scope[scope_index] =
          group_index + 1;
      builder->slice_groups[group_index] =
          (loom_low_spill_materialization_slice_group_t){
              .scope_index = scope_index,
              .first_slice_op = slice_op,
          };
    } else {
      --group_index;
      if (slice_op->block_ordinal <
          builder->slice_groups[group_index].first_slice_op->block_ordinal) {
        builder->slice_groups[group_index].first_slice_op = slice_op;
      }
    }
    ++builder->slice_groups[group_index].slice_count;
    builder->slice_groups[group_index].narrow_reload_bytes += reload_byte_size;
  }

  // Once a loop carry stays in scratch, readers on the update path can
  // replace equal-byte component loads and their waits with one transfer.
  // Independent spill decisions retain the narrow live ranges used to cost
  // them. Larger tuples would take more than one natural transfer.
  const loom_low_spill_sharing_t sharing =
      loom_low_spill_sharing(builder, spill_plan_index);
  const bool shared_scratch_tuple =
      (sharing == LOOM_LOW_SPILL_SHARING_FORWARDED ||
       sharing == LOOM_LOW_SPILL_SHARING_PACKED_WRITERS) &&
      spill_plan->slot_space == LOOM_LOW_SPILL_SLOT_SPACE_SCRATCH &&
      assignment->unit_count ==
          loom_low_allocation_spill_plan_natural_chunk_units(
              assignment->unit_count);
  for (uint32_t i = 0; i < *out_group_count; ++i) {
    loom_low_spill_materialization_slice_group_t* group =
        &builder->slice_groups[i];
    group->use_full_reload =
        (shared_scratch_tuple && group->slice_count > 1 &&
         group->narrow_reload_bytes == spill_plan->byte_size) ||
        loom_low_allocation_spill_plan_use_full_slice_reload(
            group->slice_count, group->narrow_reload_bytes,
            spill_plan->byte_size);
  }
}

#if IREE_HAVE_ATTRIBUTE(minsize)
__attribute__((minsize))
#endif
static void loom_low_spill_materialization_append_reloads(
    loom_low_spill_materialization_plan_builder_t* builder,
    uint32_t spill_plan_index, loom_value_id_t value_id, uint32_t group_count,
    loom_low_spill_materialization_record_t* record) {
  const loom_low_allocation_spill_plan_t* spill_plan =
      &builder->spill_plans[spill_plan_index];
  const loom_low_allocation_assignment_t* assignment =
      &builder->table->assignments[spill_plan->assignment_index];
  const bool can_slice = assignment->unit_count > 1 &&
                         spill_plan->byte_size % assignment->unit_count == 0;
  loom_low_spill_materialization_slice_group_t* groups = builder->slice_groups;

  for (uint32_t i = 0; i < group_count; ++i) {
    loom_low_spill_materialization_slice_group_t* group = &groups[i];
    if (group->use_full_reload) {
      IREE_ASSERT_LE(builder->target_count, builder->target_capacity);
      IREE_ASSERT_LE((iree_host_size_t)group->slice_count,
                     builder->target_capacity - builder->target_count);
      group->target_start = builder->target_count;
      group->target_cursor = group->target_start;
      builder->target_count += group->slice_count;
      loom_low_spill_materialization_append_action(
          builder,
          (loom_low_spill_materialization_action_t){
              .kind = LOOM_LOW_SPILL_MATERIALIZATION_ACTION_SHARED_SLICE_RELOAD,
              .spill_plan_index = spill_plan_index,
              .value.shared_slice_reload =
                  {
                      .first_slice_op = group->first_slice_op,
                      .target_start = group->target_start,
                      .target_count = group->slice_count,
                  },
          });
      ++record->reload_count;
      record->reload_bytes += spill_plan->byte_size;
    }
  }

  const loom_value_t* value =
      loom_module_value(builder->table->module, value_id);
  const loom_use_t* source_uses = loom_value_uses(value);
  for (uint32_t i = 0; i < value->use_count; ++i) {
    const loom_use_t use = source_uses[i];
    if (loom_low_spill_materialization_skips_reload(builder, spill_plan_index,
                                                    use)) {
      continue;
    }
    loom_op_t* slice_op = NULL;
    iree_host_size_t scope_index = 0;
    uint32_t reload_byte_size = 0;
    uint32_t group_index = UINT32_MAX;
    if (can_slice && loom_low_spill_materialization_try_slice_use(
                         builder, assignment, spill_plan, source_uses[i],
                         &slice_op, &scope_index, &reload_byte_size)) {
      const uint32_t group_index_plus_one =
          builder->slice_group_indices_plus_one_by_scope[scope_index];
      IREE_ASSERT_NE(group_index_plus_one, 0u);
      group_index = group_index_plus_one - 1;
    }
    if (group_index != UINT32_MAX && groups[group_index].use_full_reload) {
      loom_low_spill_materialization_slice_group_t* group =
          &groups[group_index];
      IREE_ASSERT_LT(group->target_cursor,
                     group->target_start + group->slice_count);
      builder->targets[group->target_cursor++] = use;
      continue;
    }

    if (group_index != UINT32_MAX) {
      // If the slice also spilled, one shared reload would recreate the
      // rejected register lifetime (for example across a clobbering call).
      // Serve its users directly from the original slot.
      const loom_value_id_t slice = loom_low_slice_result(slice_op);
      const loom_use_t* targets = &use;
      uint32_t count = 1;
      if (loom_value_u32_scratch_load(builder->value_index, slice) !=
          LOOM_VALUE_ORDINAL_INVALID) {
        const loom_value_t* result =
            loom_module_value(builder->table->module, slice);
        targets = loom_value_uses(result);
        count = result->use_count;
        loom_module_value_ordinal_scratch_clear(builder->table->module, slice);
      }
      for (uint32_t j = 0; j < count; ++j) {
        loom_low_spill_materialization_append_action(
            builder,
            (loom_low_spill_materialization_action_t){
                .kind =
                    LOOM_LOW_SPILL_MATERIALIZATION_ACTION_NARROW_SLICE_RELOAD,
                .spill_plan_index = spill_plan_index,
                .value.narrow_slice_reload = {.slice_op = slice_op,
                                              .target = targets[j]},
            });
      }
      record->reload_count += count;
      record->reload_bytes += (uint64_t)count * reload_byte_size;
      continue;
    }

    loom_low_spill_materialization_append_action(
        builder,
        (loom_low_spill_materialization_action_t){
            .kind = LOOM_LOW_SPILL_MATERIALIZATION_ACTION_OPERAND_RELOAD,
            .spill_plan_index = spill_plan_index,
            .value.operand_reload = use,
        });
    ++record->reload_count;
    record->reload_bytes += spill_plan->byte_size;
  }

  for (uint32_t i = 0; i < group_count; ++i) {
    const loom_low_spill_materialization_slice_group_t* group = &groups[i];
    if (group->use_full_reload) {
      IREE_ASSERT_EQ(group->target_cursor,
                     group->target_start + group->slice_count);
    }
    builder->slice_group_indices_plus_one_by_scope[group->scope_index] = 0;
  }
}

static void loom_low_spill_materialization_plan_one(
    loom_low_spill_materialization_plan_builder_t* builder,
    loom_value_id_t value_id) {
  const uint32_t index =
      loom_value_u32_scratch_load(builder->value_index, value_id);
  if (index == LOOM_VALUE_ORDINAL_INVALID) {
    return;
  }
  loom_low_spill_materialization_record_t* record = &builder->records[index];
  const loom_low_spill_sharing_t sharing =
      loom_low_spill_sharing(builder, index);
  const loom_value_t* value =
      loom_module_value(builder->table->module, value_id);
  const bool store_definition =
      !(sharing == LOOM_LOW_SPILL_SHARING_REQUIRED &&
        loom_low_capture_identity_source(value) != LOOM_VALUE_ID_INVALID) &&
      !loom_low_allocation_spill_plan_removes_argument(builder->table->module,
                                                       builder->body, value_id);
  uint32_t slice_group_count = 0;
  loom_low_spill_materialization_prepare_slice_groups(builder, index, value_id,
                                                      &slice_group_count);

  // A shared slot may be read exclusively through other names.
  if (store_definition) {
    loom_low_spill_materialization_append_action(
        builder,
        (loom_low_spill_materialization_action_t){
            .kind = LOOM_LOW_SPILL_MATERIALIZATION_ACTION_DEFINITION_STORE,
            .spill_plan_index = index,
            .value.definition_store = value_id,
        });
  }
  loom_low_spill_materialization_append_reloads(builder, index, value_id,
                                                slice_group_count, record);
  if (store_definition) {
    if (record->reload_count == 0 && !sharing) {
      --builder->action_count;
    } else {
      ++record->store_count;
      record->store_bytes += builder->spill_plans[index].byte_size;
    }
  }
}

// Schedule inter-slot edge writes only after every original operand reload.
// A loop can permute slots, so none of its writes may clobber an unread
// source. All branch operands remain addressable until traffic is applied.
static iree_status_t loom_low_spill_materialization_plan_arguments(
    loom_low_spill_materialization_plan_builder_t* builder,
    iree_arena_allocator_t* arena) {
  const loom_low_allocation_table_t* table = builder->table;
  for (iree_host_size_t b = 1; b < builder->body->block_count; ++b) {
    loom_block_t* block = builder->body->blocks[b];
    bool* removed = NULL;
    for (uint16_t a = 0; a < block->arg_count; ++a) {
      const loom_value_id_t argument = block->arg_ids[a];
      const uint32_t index =
          loom_value_u32_scratch_load(builder->value_index, argument);
      if (index == LOOM_VALUE_ORDINAL_INVALID ||
          !loom_low_allocation_spill_plan_removes_argument(
              table->module, builder->body, argument)) {
        continue;
      }
      if (!removed) {
        IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
            arena, block->arg_count, sizeof(*removed), (void**)&removed));
        memset(removed, 0, block->arg_count * sizeof(*removed));
        loom_low_spill_materialization_append_action(
            builder,
            (loom_low_spill_materialization_action_t){
                .kind = LOOM_LOW_SPILL_MATERIALIZATION_ACTION_REMOVE_ARGUMENTS,
                .spill_plan_index = index,
                .value.remove_arguments = {.block = block, .slots = removed},
            });
      }
      removed[a] = true;
    }
  }
  // Placement already selected the incoming value for every live register.
  // Several argument names can share one slot and therefore one edge store.
  const loom_low_placement_table_t* placement = &table->placement;
  for (uint32_t i = 0; i < placement->edge_relation_count; ++i) {
    const loom_low_placement_relation_t* input =
        &placement->relations[placement->edge_relation_indices[i]];
    if (input->cause != LOOM_LOW_PLACEMENT_CAUSE_LOW_BRANCH) {
      continue;
    }
    const loom_value_id_t argument =
        placement->value_ids[input->result_ordinal];
    const uint32_t index =
        loom_value_u32_scratch_load(builder->value_index, argument);
    if (index == LOOM_VALUE_ORDINAL_INVALID ||
        !builder->records[index].reload_count ||
        (iree_any_bit_set(input->flags,
                          LOOM_LOW_PLACEMENT_RELATION_FLAG_SHARED_INPUT) &&
         loom_low_spill_sharing(builder, index)) ||
        !loom_low_allocation_spill_plan_removes_argument(
            table->module, builder->body, argument) ||
        loom_value_u32_scratch_load(
            builder->value_index,
            placement->value_ids[input->source_ordinal]) == index) {
      continue;
    }
    loom_low_spill_materialization_append_action(
        builder, (loom_low_spill_materialization_action_t){
                     .kind = LOOM_LOW_SPILL_MATERIALIZATION_ACTION_EDGE_STORE,
                     .spill_plan_index = index,
                     .value.edge_store = loom_use_make(
                         (loom_op_t*)input->op, input->source_operand_index, 0),
                 });
    ++builder->records[index].store_count;
    builder->records[index].store_bytes +=
        builder->spill_plans[index].byte_size;
  }
  return iree_ok_status();
}

static void loom_low_spill_materialization_plan_all(
    loom_low_spill_materialization_plan_builder_t* builder) {
  const loom_low_placement_table_t* placement = &builder->table->placement;
  const loom_liveness_analysis_t* liveness = &builder->table->liveness;
  if (placement->storage_value_order_count != 0) {
    // Structural users follow their sources so a narrow reload can retire
    // a stale slice plan before the latter materializes any traffic.
    for (loom_value_ordinal_t cursor = placement->storage_value_order_count;
         cursor > 0; --cursor) {
      loom_low_spill_materialization_plan_one(
          builder,
          liveness->value_ids[placement->storage_value_order[cursor - 1]]);
    }
  } else if (builder->shared_extents) {
    for (loom_value_ordinal_t i = 0; i < liveness->value_count; ++i) {
      loom_low_spill_materialization_plan_one(builder, liveness->value_ids[i]);
    }
  } else {
    for (uint32_t i = 0; i < builder->spill_plan_count; ++i) {
      loom_low_spill_materialization_plan_one(builder,
                                              builder->spill_plans[i].value_id);
    }
  }
}

static uint32_t loom_low_spill_materialization_operation_index(
    const loom_low_spill_materialization_plan_builder_t* builder,
    const loom_op_t* op) {
  const uint32_t operation_index =
      loom_liveness_operation_index_for_op(&builder->table->liveness, op);
  IREE_ASSERT_NE(operation_index, UINT32_MAX);
  return operation_index;
}

static bool loom_low_spill_materialization_definition_is_entry_traffic(
    const loom_low_spill_materialization_plan_builder_t* builder,
    const loom_value_t* value) {
  const loom_block_t* entry_block =
      loom_region_const_entry_block(builder->body);
  if (loom_value_is_block_arg(value)) {
    return loom_value_def_block(value) == entry_block;
  }
  const loom_op_t* defining_op = loom_value_def_op(value);
  return defining_op->parent_block == entry_block &&
         loom_low_function_entry_preamble_op(defining_op);
}

static iree_status_t loom_low_spill_materialization_project_instructions(
    loom_low_spill_materialization_plan_builder_t* builder,
    iree_arena_allocator_t* arena,
    loom_low_spill_materialization_instruction_t** out_instructions,
    uint32_t* out_instruction_count) {
  *out_instructions = NULL;
  *out_instruction_count = 0;
  if (builder->action_count == 0) {
    return iree_ok_status();
  }

  loom_low_spill_materialization_instruction_sort_t* action_anchors = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      &builder->scratch_arena, builder->action_count, sizeof(*action_anchors),
      (void**)&action_anchors));
  uint32_t instruction_count = 0;
  for (uint32_t i = 0; i < builder->action_count; ++i) {
    const loom_low_spill_materialization_action_t* action =
        &builder->actions[i];
    uint32_t operation_index = UINT32_MAX;
    uint32_t insertion_order =
        LOOM_LOW_SPILL_MATERIALIZATION_ORDINARY_ORDER_BIT | i;
    bool executes_after = false;
    switch (action->kind) {
      case LOOM_LOW_SPILL_MATERIALIZATION_ACTION_DEFINITION_STORE: {
        const loom_value_t* value = loom_module_value(
            builder->table->module, action->value.definition_store);
        if (loom_low_spill_materialization_definition_is_entry_traffic(builder,
                                                                       value)) {
          insertion_order = i;
          if (builder->table->entry_traffic_end != NULL) {
            operation_index = loom_low_spill_materialization_operation_index(
                builder, builder->table->entry_traffic_end);
            executes_after = true;
          } else {
            const loom_liveness_analysis_t* liveness =
                &builder->table->liveness;
            IREE_ASSERT_NE(liveness->block_count, 0u);
            IREE_ASSERT_NE(liveness->blocks[0].operation_count, 0u);
            operation_index = liveness->blocks[0].operation_start;
          }
        } else if (loom_value_is_block_arg(value)) {
          operation_index = loom_low_spill_materialization_operation_index(
              builder, loom_value_def_block(value)->first_op);
        } else {
          operation_index = loom_low_spill_materialization_operation_index(
              builder, loom_value_def_op(value));
          executes_after = true;
          // Repeated fixed-anchor insertions execute in reverse
          // transformation order.
          insertion_order = LOOM_LOW_SPILL_MATERIALIZATION_ORDINARY_ORDER_BIT |
                            (INT32_MAX - i);
        }
        break;
      }
      case LOOM_LOW_SPILL_MATERIALIZATION_ACTION_EDGE_STORE:
        operation_index = loom_low_spill_materialization_operation_index(
            builder, loom_use_user_op(action->value.edge_store));
        break;
      case LOOM_LOW_SPILL_MATERIALIZATION_ACTION_OPERAND_RELOAD:
        operation_index = loom_low_spill_materialization_operation_index(
            builder, loom_use_user_op(action->value.operand_reload));
        break;
      case LOOM_LOW_SPILL_MATERIALIZATION_ACTION_NARROW_SLICE_RELOAD:
        operation_index = loom_low_spill_materialization_operation_index(
            builder,
            loom_use_user_op(action->value.narrow_slice_reload.target));
        break;
      case LOOM_LOW_SPILL_MATERIALIZATION_ACTION_SHARED_SLICE_RELOAD: {
        const uint32_t target_start =
            action->value.shared_slice_reload.target_start;
        const uint32_t target_count =
            action->value.shared_slice_reload.target_count;
        IREE_ASSERT_NE(target_count, 0u);
        IREE_ASSERT_LE((iree_host_size_t)target_start + target_count,
                       builder->target_count);
        uint32_t earliest_point = UINT32_MAX;
        for (uint32_t j = 0; j < target_count; ++j) {
          const loom_op_t* target_op =
              loom_use_user_op(builder->targets[target_start + j]);
          IREE_ASSERT_ARGUMENT(target_op);
          const uint32_t target_operation_index =
              loom_low_spill_materialization_operation_index(builder,
                                                             target_op);
          const loom_liveness_operation_point_t* target_operation =
              loom_liveness_operation_at(&builder->table->liveness,
                                         target_operation_index);
          if (target_operation->start_point < earliest_point) {
            earliest_point = target_operation->start_point;
            operation_index = target_operation_index;
          }
        }
        break;
      }
      case LOOM_LOW_SPILL_MATERIALIZATION_ACTION_REMOVE_ARGUMENTS:
        continue;
    }
    IREE_ASSERT_NE(operation_index, UINT32_MAX);
    action_anchors[instruction_count++] =
        (loom_low_spill_materialization_instruction_sort_t){
            .instruction =
                {
                    .operation_index = operation_index,
                    .action_index_and_after =
                        i |
                        (executes_after
                             ? LOOM_LOW_SPILL_MATERIALIZATION_INSTRUCTION_AFTER_BIT
                             : 0),
                },
            .insertion_order = insertion_order,
        };
  }

  uint64_t expected_instruction_count = 0;
  for (uint32_t i = 0; i < builder->spill_plan_count; ++i) {
    expected_instruction_count += builder->records[i].store_count;
    expected_instruction_count += builder->records[i].reload_count;
  }
  IREE_ASSERT_EQ(instruction_count, expected_instruction_count);
  loom_low_spill_materialization_sort_instructions(
      &builder->table->liveness, action_anchors, instruction_count);

  loom_low_spill_materialization_instruction_t* instructions = NULL;
  if (instruction_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, instruction_count,
                                                   sizeof(*instructions),
                                                   (void**)&instructions));
  }
  for (uint32_t i = 0; i < instruction_count; ++i) {
    instructions[i] = action_anchors[i].instruction;
  }
  *out_instructions = instructions;
  *out_instruction_count = instruction_count;
  return iree_ok_status();
}

// Preserve managed carrier retirement before spill rewriting replaces the
// original SSA uses. Block gaps in sparse liveness distinguish final uses on
// mutually exclusive paths; live-out values extend across the gap. Repeated
// operands reload before the same consumer, so only the final scheduled reload
// can take the cell. Scalar carriers need no ownership traffic.
static iree_status_t loom_low_spill_materialization_plan_transfers(
    loom_low_spill_materialization_plan_builder_t* builder,
    const loom_low_spill_materialization_instruction_t* instructions,
    uint32_t instruction_count) {
  const loom_low_allocation_table_t* table = builder->table;
  uint32_t* last_operation = NULL;
  for (uint32_t i = instruction_count; i > 0; --i) {
    const loom_low_spill_materialization_instruction_t* instruction =
        &instructions[i - 1];
    loom_low_spill_materialization_action_t* action =
        &builder
             ->actions[loom_low_spill_materialization_instruction_action_index(
                 instruction)];
    const loom_low_allocation_spill_plan_t* spill_plan =
        &builder->spill_plans[action->spill_plan_index];
    const loom_low_allocation_assignment_t* assignment =
        &table->assignments[spill_plan->assignment_index];
    if (!iree_any_bit_set(table->target.descriptor_set
                              ->reg_classes[assignment->descriptor_reg_class_id]
                              .flags,
                          LOOM_LOW_REG_CLASS_FLAG_REFERENCE)) {
      continue;
    }
    if (action->kind ==
        LOOM_LOW_SPILL_MATERIALIZATION_ACTION_DEFINITION_STORE) {
      action->moves_source = true;
    } else if (action->kind ==
               LOOM_LOW_SPILL_MATERIALIZATION_ACTION_OPERAND_RELOAD) {
      if (!last_operation) {
        IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
            &builder->scratch_arena, builder->spill_plan_count,
            sizeof(*last_operation), (void**)&last_operation));
        memset(last_operation, 0xFF,
               builder->spill_plan_count * sizeof(*last_operation));
      }
      const loom_liveness_operation_point_t* operation =
          loom_liveness_operation_at(&table->liveness,
                                     instruction->operation_index);
      action->moves_source =
          last_operation[action->spill_plan_index] !=
              instruction->operation_index &&
          !loom_low_allocation_live_range_assignment_live_at_point(
              table->storage_segments, table->unit_end_points,
              table->unit_point_count, assignment, operation->end_point);
      last_operation[action->spill_plan_index] = instruction->operation_index;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_low_spill_materialization_plan_copy(
    loom_low_spill_materialization_plan_builder_t* builder,
    iree_arena_allocator_t* arena,
    loom_low_spill_materialization_plan_t* out_plan) {
  loom_low_spill_materialization_instruction_t* instructions = NULL;
  uint32_t instruction_count = 0;
  IREE_RETURN_IF_ERROR(loom_low_spill_materialization_project_instructions(
      builder, arena, &instructions, &instruction_count));
  IREE_RETURN_IF_ERROR(loom_low_spill_materialization_plan_transfers(
      builder, instructions, instruction_count));
  loom_low_spill_materialization_action_t* actions = NULL;
  if (builder->action_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, builder->action_count, sizeof(*actions), (void**)&actions));
    memcpy(actions, builder->actions,
           (iree_host_size_t)builder->action_count * sizeof(*actions));
  }
  loom_use_t* targets = NULL;
  if (builder->target_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, builder->target_count, sizeof(*targets), (void**)&targets));
    memcpy(targets, builder->targets,
           (iree_host_size_t)builder->target_count * sizeof(*targets));
  }
  *out_plan = (loom_low_spill_materialization_plan_t){
      .actions = actions,
      .action_count = builder->action_count,
      .instructions = instructions,
      .instruction_count = instruction_count,
      .targets = targets,
      .target_count = builder->target_count,
      .shared_inputs = builder->shared_inputs,
      .shared_input_count = builder->table->placement.shared_input_count,
      .records = builder->records,
      .record_count = builder->spill_plan_count,
  };
  return iree_ok_status();
}

static loom_low_spill_extent_t loom_low_spill_value_extent(
    const loom_low_allocation_table_t* table,
    const loom_low_allocation_assignment_t* assignment) {
  loom_low_spill_extent_t interval = {
      .first_block = loom_liveness_block_index_at_point(
          &table->liveness, assignment->start_point),
      .last_block = loom_liveness_block_index_at_point(
          &table->liveness, assignment->end_point - 1u),
  };
  const loom_value_t* value =
      loom_module_value(table->module, assignment->value_id);
  if (loom_low_spill_has_abi_slot(value)) {
    interval.first_block = 0;
    interval.last_block = UINT16_MAX;
  } else if (loom_value_is_block_arg(value)) {
    const uint16_t block_index =
        loom_block_region_index(loom_value_def_block(value));
    const loom_cfg_block_index_span_t predecessors =
        loom_cfg_graph_predecessors(&table->cfg_graph, block_index);
    for (iree_host_size_t i = 0; i < predecessors.count; ++i) {
      interval.first_block =
          iree_min(interval.first_block, predecessors.values[i]);
      interval.last_block =
          iree_max(interval.last_block, predecessors.values[i]);
    }
  }
  return interval;
}

typedef struct loom_low_spill_storage_member_t {
  // Earliest selected spill plan for this storage origin, or UINT32_MAX.
  uint32_t plan_index;
  // Whether the origin carries a required branch value.
  bool required;
  // Whether this name is an endpoint or nonwriting alias of whole registers.
  bool transports_storage;
} loom_low_spill_storage_member_t;

// One plan owns traffic through every name. Reserve its full extent, including
// stores in predecessor blocks, before coloring any independent slots.
static iree_status_t loom_low_spill_materialization_share_storage(
    loom_low_spill_materialization_plan_builder_t* builder, uint32_t index,
    const loom_low_allocation_assignment_t* assignment,
    loom_low_spill_sharing_t sharing) {
  if (!builder->shared_extents) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        &builder->scratch_arena, builder->spill_plan_count,
        sizeof(*builder->shared_extents), (void**)&builder->shared_extents));
    memset(builder->shared_extents, 0,
           builder->spill_plan_count * sizeof(*builder->shared_extents));
  }
  loom_value_u32_scratch_store(builder->value_index, assignment->value_id,
                               index);
  const loom_low_spill_extent_t member =
      loom_low_spill_value_extent(builder->table, assignment);
  loom_low_spill_extent_t* interval = &builder->shared_extents[index];
  if (!interval->sharing) {
    *interval = member;
    interval->sharing = sharing;
  } else {
    interval->first_block = iree_min(interval->first_block, member.first_block);
    interval->last_block = iree_max(interval->last_block, member.last_block);
  }
  return iree_ok_status();
}

// Only independent, whole branch payloads can opt in to a common slot.
// Required lane identities and reference ownership have their own transport.
static bool loom_low_spill_edge_can_share(
    const loom_low_spill_materialization_plan_builder_t* builder,
    const loom_low_spill_storage_member_t* members,
    const loom_low_placement_relation_t* edge) {
  const loom_low_allocation_table_t* table = builder->table;
  const loom_value_ordinal_t source = edge->source_ordinal;
  const loom_value_ordinal_t result = edge->result_ordinal;
  if (!loom_low_placement_relation_can_alias(edge) ||
      iree_any_bit_set(edge->flags, LOOM_LOW_PLACEMENT_RELATION_FLAG_HARD)) {
    return false;
  }
  const loom_value_ordinal_t* origins =
      table->placement.tied_storage_origins_by_value_ordinal;
  if (members && (members[origins[source]].required ||
                  members[origins[result]].required)) {
    return false;
  }
  const uint32_t* fixed = table->fixed_value_indices_by_ordinal;
  if (fixed && (fixed[source] || fixed[result])) {
    return false;
  }
  const loom_low_allocation_assignment_t* sender =
      &table->assignments[table->assignment_indices_by_value_ordinal[source]];
  const loom_low_allocation_assignment_t* receiver =
      &table->assignments[table->assignment_indices_by_value_ordinal[result]];
  if (iree_any_bit_set(sender->flags | receiver->flags,
                       LOOM_LOW_ALLOCATION_ASSIGNMENT_FLAG_REQUIRES_REGISTER)) {
    return false;
  }
  // Sparse scalar liveness cannot prove which inactive lanes survive a
  // change of mask between a writer and a reader.
  const loom_low_reg_class_t* reg_class =
      &table->target.descriptor_set
           ->reg_classes[receiver->descriptor_reg_class_id];
  if (iree_any_bit_set(reg_class->flags, LOOM_LOW_REG_CLASS_FLAG_LANE_MASKED) &&
      (table->call_boundaries.count ||
       iree_any_bit_set(
           table->placement.storage.flags,
           LOOM_LOW_PLACEMENT_STORAGE_FLAG_WRITES_EXECUTION_MASK))) {
    return false;
  }
  const loom_liveness_analysis_t* liveness = &table->liveness;
  return !loom_liveness_segment_ranges_overlap(
      liveness->segments, liveness->value_segment_ranges[source],
      liveness->value_segment_ranges[result]);
}

// Look for the reverse transfer among this argument's indexed inputs.
// Unlike a register affinity for the entire latch, a spill slot can stay
// unchanged independently on any edge that keeps this particular value.
static bool loom_low_spill_join_has_keep(
    const loom_low_placement_table_t* placement,
    const loom_low_placement_relation_t* edge) {
  const loom_low_placement_relation_range_t inputs =
      placement->ranges_by_result_ordinal[edge->source_ordinal];
  for (uint32_t i = 0; i < inputs.count; ++i) {
    const loom_low_placement_relation_t* input =
        &placement->relations[inputs.start + i];
    if (input->cause == LOOM_LOW_PLACEMENT_CAUSE_LOW_BRANCH &&
        input->source_ordinal == edge->result_ordinal) {
      return true;
    }
  }
  return false;
}

// Liveness proves disjointness in the accepted schedule. Mutation inserts
// the new store after the definition in source order. No reload of the old
// argument may follow it there, including a narrow reload sunk to a spilled
// slice's users. A read by the defining operation itself is safe.
static bool loom_low_spill_can_store_at_definition(
    const loom_low_spill_materialization_plan_builder_t* builder,
    const loom_value_t* argument, const loom_op_t* definition) {
  const loom_use_t* uses = loom_value_uses(argument);
  for (uint32_t i = 0; i < argument->use_count; ++i) {
    const loom_op_t* read = loom_use_user_op(uses[i]);
    if (read->parent_block->parent_region != builder->body) {
      return false;
    }
    if (read->parent_block != definition->parent_block) {
      continue;
    }
    if (read->block_ordinal > definition->block_ordinal ||
        (loom_low_slice_isa(read) &&
         loom_value_u32_scratch_load(builder->value_index,
                                     loom_low_slice_result(read)) !=
             LOOM_VALUE_ORDINAL_INVALID)) {
      return false;
    }
  }
  return true;
}

// Placement retains only live payloads in operand order. Count units once
// per branch when the payload might exceed a spilled argument's bank budget.
static void loom_low_spill_count_payload(
    const loom_low_allocation_table_t* table, uint32_t first, uint32_t end,
    iree_host_size_t* units) {
  const loom_low_placement_table_t* placement = &table->placement;
  memset(units, 0,
         table->target.descriptor_set->reg_class_count * sizeof(*units));
  for (uint32_t i = first; i < end; ++i) {
    const loom_low_placement_relation_t* edge =
        &placement->relations[placement->edge_relation_indices[i]];
    const loom_type_t type = loom_module_value_type(
        table->module, placement->value_ids[edge->result_ordinal]);
    units[loom_low_register_type_class_id(type)] += edge->unit_count;
  }
}

// A loop argument and its single-use forwarding join can stay in one slot.
// A single-use result defined in the branching block can instead write into
// its successor's slot. Disjointness of a pair cannot justify a transitive
// merge. Multiple writers in distinct predecessors are mutually exclusive.
static iree_status_t loom_low_spill_materialization_share_branches(
    loom_low_spill_materialization_plan_builder_t* builder,
    const loom_low_spill_storage_member_t* members) {
  const loom_low_allocation_table_t* table = builder->table;
  const loom_low_placement_table_t* placement = &table->placement;
  const uint32_t* indices = placement->edge_relation_indices;
  const loom_low_placement_relation_t* edges = placement->relations;
  iree_host_size_t* units = NULL;
  for (uint32_t first = 0, end = 0; first < placement->edge_relation_count;
       first = end) {
    const loom_low_placement_relation_t* head = &edges[indices[first]];
    do {
      ++end;
    } while (end < placement->edge_relation_count &&
             edges[indices[end]].op == head->op);
    if (head->cause != LOOM_LOW_PLACEMENT_CAUSE_LOW_BRANCH ||
        head->op->parent_block->parent_region != builder->body) {
      continue;
    }
    bool counted = false;
    for (uint32_t i = first; i < end; ++i) {
      const loom_low_placement_relation_t* edge = &edges[indices[i]];
      const loom_value_id_t source = placement->value_ids[edge->source_ordinal];
      const loom_value_id_t argument =
          placement->value_ids[edge->result_ordinal];
      const uint32_t from =
          loom_value_u32_scratch_load(builder->value_index, source);
      const uint32_t to =
          loom_value_u32_scratch_load(builder->value_index, argument);
      const loom_low_spill_sharing_t sharing =
          loom_low_spill_sharing(builder, to);
      if (from == to || loom_low_spill_sharing(builder, from) ||
          sharing == LOOM_LOW_SPILL_SHARING_REQUIRED ||
          sharing == LOOM_LOW_SPILL_SHARING_FORWARDED ||
          !loom_low_allocation_spill_plan_removes_argument(
              table->module, builder->body, argument)) {
        continue;
      }
      const loom_value_t* value = loom_module_value(table->module, source);
      if (!loom_value_has_single_use(value) ||
          loom_value_has_attribute_uses(value) ||
          loom_module_value_has_type_uses(table->module, source) ||
          !loom_low_spill_edge_can_share(builder, members, edge)) {
        continue;
      }
      const bool forwards = loom_value_is_block_arg(value);
      const bool both_spilled = from != LOOM_VALUE_ORDINAL_INVALID &&
                                to != LOOM_VALUE_ORDINAL_INVALID;
      const loom_op_t* definition = forwards ? NULL : loom_value_def_op(value);
      const loom_low_register_transfer_kind_t transfer =
          definition ? loom_low_register_transfer_kind(definition)
                     : LOOM_LOW_REGISTER_TRANSFER_NONE;
      if (forwards) {
        if (sharing ||
            loom_value_def_block(value) ==
                loom_region_const_entry_block(builder->body) ||
            (!both_spilled && !loom_low_spill_join_has_keep(placement, edge))) {
          continue;
        }
      } else if (to == LOOM_VALUE_ORDINAL_INVALID ||
                 definition->parent_block != edge->op->parent_block ||
                 (!loom_low_op_isa(definition) && !transfer)) {
        continue;
      }
      const uint32_t* assignments = table->assignment_indices_by_value_ordinal;
      const loom_low_allocation_assignment_t* receiver =
          &table->assignments[assignments[edge->result_ordinal]];
      const uint32_t index = forwards ? iree_min(from, to) : to;

      // Spilling another name can move pressure onto the update path.
      // Keep its register if the bank fits the payload plus one whole
      // reload at the join. Direct writers need only fit the payload,
      // even for a spilled structural result carried in separate pieces.
      if (!both_spilled || transfer) {
        const uint32_t budget = builder->spill_plans[index].budget_units;
        const uint32_t capacity =
            forwards ? budget - iree_min(budget, edge->unit_count) : budget;
        if (placement->max_move_group_unit_count <= capacity) {
          continue;
        }
        if (!units) {
          IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
              &builder->scratch_arena,
              table->target.descriptor_set->reg_class_count, sizeof(*units),
              (void**)&units));
        }
        if (!counted) {
          loom_low_spill_count_payload(table, first, end, units);
          counted = true;
        }
        if (units[receiver->descriptor_reg_class_id] <= capacity) {
          continue;
        }
      }

      if (forwards) {
        IREE_RETURN_IF_ERROR(loom_low_spill_materialization_share_storage(
            builder, index,
            &table->assignments[assignments[edge->source_ordinal]],
            LOOM_LOW_SPILL_SHARING_FORWARDED));
        IREE_RETURN_IF_ERROR(loom_low_spill_materialization_share_storage(
            builder, index, receiver, LOOM_LOW_SPILL_SHARING_FORWARDED));
      } else if (loom_low_spill_can_store_at_definition(
                     builder, loom_module_value(table->module, argument),
                     definition)) {
        // The receiver's reservation already covers every predecessor block.
        if (!sharing) {
          IREE_RETURN_IF_ERROR(loom_low_spill_materialization_share_storage(
              builder, to, receiver, LOOM_LOW_SPILL_SHARING_WRITERS));
        }
        if (transfer == LOOM_LOW_REGISTER_TRANSFER_CONCAT &&
            !iree_any_bit_set(
                edge->flags,
                LOOM_LOW_PLACEMENT_RELATION_FLAG_DECOMPOSE_SOURCE)) {
          builder->shared_extents[to].sharing =
              LOOM_LOW_SPILL_SHARING_PACKED_WRITERS;
        }
        loom_value_u32_scratch_store(builder->value_index, source, to);
      }
    }
  }
  return iree_ok_status();
}

// A required edge can execute with fewer active lanes than its source or
// successor. Save the component at its actual writers. Reloading or copying
// on the edge would lose the lanes that resume in the successor.
static iree_status_t loom_low_spill_materialization_index_storage(
    loom_low_spill_materialization_plan_builder_t* builder) {
  const loom_low_allocation_table_t* table = builder->table;
  for (uint32_t i = 0; i < builder->spill_plan_count; ++i) {
    const loom_value_id_t value_id = builder->spill_plans[i].value_id;
    loom_module_value_ordinal_scratch_set(table->module, value_id, i);
    builder->records[i].value_is_block_argument =
        loom_value_is_block_arg(loom_module_value(table->module, value_id));
  }
  const loom_low_placement_table_t* placement = &table->placement;
  if (!iree_any_bit_set(placement->storage.flags,
                        LOOM_LOW_PLACEMENT_STORAGE_FLAG_REQUIRED_EDGES)) {
    return loom_low_spill_materialization_share_branches(builder, NULL);
  }

  const loom_liveness_analysis_t* liveness = &table->liveness;
  const loom_value_ordinal_t* origins =
      placement->tied_storage_origins_by_value_ordinal;
  loom_low_spill_storage_member_t* members = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(&builder->scratch_arena, liveness->value_count,
                                sizeof(*members), (void**)&members));
  for (loom_value_ordinal_t i = 0; i < liveness->value_count; ++i) {
    members[i] = (loom_low_spill_storage_member_t){.plan_index = UINT32_MAX};
  }
  // Structural edges and nonwriting aliases observe a complete register.
  // Destructive ties may instead start with only some defined parts. Their
  // instruction-local operands keep their own spill plans.
  for (uint32_t i = 0; i < placement->relation_count; ++i) {
    const loom_low_placement_relation_t* relation = &placement->relations[i];
    if (relation->kind != LOOM_LOW_PLACEMENT_RELATION_SAME_STORAGE ||
        !iree_any_bit_set(relation->flags,
                          LOOM_LOW_PLACEMENT_RELATION_FLAG_HARD) ||
        iree_any_bit_set(relation->flags,
                         LOOM_LOW_PLACEMENT_RELATION_FLAG_WRITES_STORAGE)) {
      continue;
    }
    const loom_value_ordinal_t source = relation->source_ordinal;
    const loom_value_ordinal_t result = relation->result_ordinal;
    members[source].transports_storage = true;
    members[result].transports_storage = true;
    loom_low_spill_storage_member_t* origin = &members[origins[result]];
    origin->required |= relation->cause == LOOM_LOW_PLACEMENT_CAUSE_LOW_BRANCH;
    const uint32_t source_index = loom_value_u32_scratch_load(
        builder->value_index, liveness->value_ids[source]);
    const uint32_t result_index = loom_value_u32_scratch_load(
        builder->value_index, liveness->value_ids[result]);
    origin->plan_index =
        iree_min(origin->plan_index, iree_min(source_index, result_index));
  }

  for (loom_value_ordinal_t i = 0; i < liveness->value_count; ++i) {
    const loom_low_spill_storage_member_t* origin = &members[origins[i]];
    const uint32_t index = origin->plan_index;
    if (!origin->required || index == UINT32_MAX ||
        !members[i].transports_storage) {
      continue;
    }
    const loom_low_allocation_assignment_t* assignment =
        loom_low_allocation_assignment_for_value_ordinal(table, i, NULL);
    if (!assignment ||
        iree_any_bit_set(table->target.descriptor_set
                             ->reg_classes[assignment->descriptor_reg_class_id]
                             .flags,
                         LOOM_LOW_REG_CLASS_FLAG_REFERENCE)) {
      // Managed registers need independent ownership transfer at each use.
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_low_spill_materialization_share_storage(
        builder, index, assignment, LOOM_LOW_SPILL_SHARING_REQUIRED));
  }
  return loom_low_spill_materialization_share_branches(builder, members);
}

static iree_status_t loom_low_spill_materialization_plan_storage(
    loom_low_spill_materialization_plan_builder_t* builder,
    iree_arena_allocator_t* arena) {
  iree_host_size_t included_plan_count = 0;
  for (uint32_t i = 0; i < builder->spill_plan_count; ++i) {
    included_plan_count +=
        loom_low_spill_materialization_record_has_traffic(&builder->records[i]);
  }
  if (included_plan_count < 2 || builder->table->liveness.block_count == 1) {
    return iree_ok_status();
  }

  loom_low_spill_storage_interval_t* intervals = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(&builder->scratch_arena, included_plan_count,
                                sizeof(*intervals), (void**)&intervals));
  iree_host_size_t interval_count = 0;
  for (uint32_t i = 0; i < builder->spill_plan_count; ++i) {
    if (loom_low_spill_materialization_record_has_traffic(
            &builder->records[i])) {
      const loom_low_allocation_spill_plan_t* plan = &builder->spill_plans[i];
      const loom_low_spill_extent_t extent =
          loom_low_spill_sharing(builder, i)
              ? builder->shared_extents[i]
              : loom_low_spill_value_extent(
                    builder->table,
                    &builder->table->assignments[plan->assignment_index]);
      intervals[interval_count++] = (loom_low_spill_storage_interval_t){
          .plan = plan,
          .plan_index = i,
          .first_block = extent.first_block,
          .last_block = extent.last_block,
      };
    }
  }

  const uint32_t* scratch_representatives = NULL;
  IREE_RETURN_IF_ERROR(loom_low_allocation_spill_storage_plan(
      intervals, interval_count, builder->spill_plan_count,
      &builder->scratch_arena, &scratch_representatives));
  if (scratch_representatives != NULL) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, builder->spill_plan_count,
                                  sizeof(*builder->slot_representatives),
                                  (void**)&builder->slot_representatives));
    memcpy(builder->slot_representatives, scratch_representatives,
           (iree_host_size_t)builder->spill_plan_count *
               sizeof(*builder->slot_representatives));
  }
  return iree_ok_status();
}

#if IREE_HAVE_ATTRIBUTE(minsize)
__attribute__((minsize))
#endif
IREE_ATTRIBUTE_NOINLINE iree_status_t loom_low_spill_materialization_plan_build(
    const loom_low_allocation_table_t* table,
    const loom_low_allocation_spill_plan_t* spill_plans,
    iree_host_size_t spill_plan_count, iree_arena_allocator_t* arena,
    loom_low_spill_materialization_plan_t* out_plan) {
  *out_plan = (loom_low_spill_materialization_plan_t){0};
  if (spill_plan_count == 0) {
    return iree_ok_status();
  }
  loom_low_spill_materialization_plan_builder_t builder = {
      .table = table,
      .spill_plans = spill_plans,
      .spill_plan_count = (uint32_t)spill_plan_count,
      .body = loom_low_function_const_body(table->function_op),
  };
  loom_low_spill_materialization_plan_t plan = {0};
  loom_module_value_ordinal_scratch_acquire(table->module);
  builder.value_index = &table->module->scratch.values;
  iree_arena_initialize(arena->block_pool, &builder.scratch_arena);
  iree_status_t status = iree_arena_allocate_array(arena, spill_plan_count,
                                                   sizeof(*builder.records),
                                                   (void**)&builder.records);
  if (iree_status_is_ok(status)) {
    memset(builder.records, 0, spill_plan_count * sizeof(*builder.records));
    status = loom_low_spill_materialization_index_storage(&builder);
  }
  const iree_arena_checkpoint_t checkpoint =
      iree_arena_checkpoint_save(&builder.scratch_arena);
  if (iree_status_is_ok(status)) {
    status = loom_low_spill_materialization_initialize_values(&builder);
  }
  if (iree_status_is_ok(status) && table->placement.shared_input_count) {
    status =
        loom_low_spill_materialization_index_shared_inputs(&builder, arena);
  }
  if (iree_status_is_ok(status) && builder.body->block_count != 0) {
    const iree_host_size_t scope_count =
        builder.body->block_count + table->call_boundaries.count;
    status = iree_arena_allocate_array(
        &builder.scratch_arena, scope_count,
        sizeof(*builder.slice_group_indices_plus_one_by_scope),
        (void**)&builder.slice_group_indices_plus_one_by_scope);
    if (iree_status_is_ok(status)) {
      memset(
          builder.slice_group_indices_plus_one_by_scope, 0,
          scope_count * sizeof(*builder.slice_group_indices_plus_one_by_scope));
    }
  }
  if (iree_status_is_ok(status)) {
    loom_low_spill_materialization_plan_all(&builder);
    status = loom_low_spill_materialization_plan_arguments(&builder, arena);
  }
  if (iree_status_is_ok(status)) {
    status = loom_low_spill_materialization_plan_copy(&builder, arena, &plan);
  }
  if (builder.shared_extents) {
    for (loom_value_ordinal_t i = 0; i < table->liveness.value_count; ++i) {
      loom_module_value_ordinal_scratch_clear(table->module,
                                              table->liveness.value_ids[i]);
    }
  } else {
    for (uint32_t i = 0; i < builder.spill_plan_count; ++i) {
      loom_module_value_ordinal_scratch_clear(table->module,
                                              spill_plans[i].value_id);
    }
  }
  loom_module_value_ordinal_scratch_release(table->module);
  if (iree_status_is_ok(status)) {
    iree_arena_checkpoint_restore(&checkpoint);
    status = loom_low_spill_materialization_plan_storage(&builder, arena);
  }
  if (iree_status_is_ok(status)) {
    plan.slot_representatives = builder.slot_representatives;
    *out_plan = plan;
  }
  iree_arena_deinitialize(&builder.scratch_arena);
  return status;
}

static bool loom_low_allocation_spill_plan_use_is_removed_block_arg_edge(
    loom_use_t use, const loom_block_t* block, uint16_t arg_index) {
  const loom_op_t* user_op = loom_use_user_op(use);
  return block && loom_direct_branch_isa(user_op) &&
         loom_direct_branch_dest(user_op) == block &&
         loom_use_operand_index(use) == arg_index;
}

typedef struct loom_low_allocation_spill_plan_slice_group_t {
  // Sum of narrow reload bytes for this value's slice uses in the scope.
  uint64_t narrow_reload_bytes;
  // Number of slice uses; zero marks an untouched row.
  uint32_t slice_count;
  // Next touched scope, or IREE_HOST_SIZE_MAX at the end of the query.
  iree_host_size_t next_scope_index;
} loom_low_allocation_spill_plan_slice_group_t;

// A full page holds 512 bytes of predictions. Dense tables cost one directory
// pointer per sixteen values and a small spill set touches only its own pages.
#define LOOM_LOW_ALLOCATION_SPILL_TRAFFIC_PAGE_CAPACITY 16u

iree_status_t loom_low_allocation_spill_traffic_table_initialize(
    const loom_local_value_domain_t* value_domain,
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_cfg_graph_t* cfg_graph,
    const loom_low_call_boundary_index_t* call_boundaries,
    iree_arena_allocator_t* arena,
    loom_low_allocation_spill_traffic_table_t* out_table) {
  *out_table = (loom_low_allocation_spill_traffic_table_t){
      .value_domain = value_domain,
      .descriptor_set = descriptor_set,
      .cfg_graph = cfg_graph,
      .arena = arena,
      .call_boundaries = *call_boundaries,
  };
  const iree_host_size_t page_count =
      iree_host_size_ceil_div(value_domain->value_count,
                              LOOM_LOW_ALLOCATION_SPILL_TRAFFIC_PAGE_CAPACITY);
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, page_count, sizeof(*out_table->pages), (void**)&out_table->pages));
  memset(out_table->pages, 0, page_count * sizeof(*out_table->pages));
  const iree_host_size_t scope_count =
      cfg_graph->region->block_count + call_boundaries->count;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, scope_count, sizeof(*out_table->slice_groups_by_scope),
      (void**)&out_table->slice_groups_by_scope));
  memset(out_table->slice_groups_by_scope, 0,
         scope_count * sizeof(*out_table->slice_groups_by_scope));
  return iree_ok_status();
}

static void loom_low_allocation_spill_plan_value_reload_traffic(
    loom_low_allocation_spill_traffic_table_t* table, loom_value_id_t value_id,
    const loom_value_t* value, uint32_t unit_count, uint32_t spill_byte_size,
    loom_low_allocation_spill_plan_traffic_t* out_traffic) {
  const loom_module_t* module = table->value_domain->module;
  const loom_region_t* body = table->cfg_graph->region;
  iree_host_size_t first_touched_scope_index = IREE_HOST_SIZE_MAX;

  const loom_block_t* block = NULL;
  uint16_t arg_index = 0;
  if (loom_low_allocation_spill_plan_removes_argument(module, body, value_id)) {
    block = loom_value_def_block(value);
    arg_index = loom_value_def_index(value);
  }

  uint32_t reload_count = 0;
  uint64_t reload_bytes = 0;
  const loom_op_t* definition =
      loom_value_is_block_arg(value) ? NULL : loom_value_def_op(value);
  const loom_block_t* leaf_block = definition && definition->operand_count == 0
                                       ? definition->parent_block
                                       : NULL;
  bool has_narrow_uses = false;
  const bool can_group_slices = value->use_count > 1;
  const loom_use_t* uses = loom_value_uses(value);
  for (uint32_t i = 0; i < value->use_count; ++i) {
    if (loom_low_allocation_spill_plan_use_is_removed_block_arg_edge(
            uses[i], block, arg_index)) {
      continue;
    }

    const loom_op_t* user_op = loom_use_user_op(uses[i]);
    if (leaf_block != user_op->parent_block) {
      leaf_block = NULL;
    }
    uint32_t reload_byte_size = 0;
    const bool is_slice_reload =
        loom_low_allocation_spill_plan_slice_reload_byte_size(
            module, unit_count, spill_byte_size, user_op, &reload_byte_size);
    if (loom_low_slice_isa(user_op)) {
      const loom_type_t result_type =
          loom_module_value_type(module, loom_low_slice_result(user_op));
      has_narrow_uses |=
          loom_low_register_type_unit_count(result_type) < unit_count;
    }

    if (!is_slice_reload || !can_group_slices ||
        !loom_region_try_block_index(body, user_op->parent_block, NULL)) {
      ++reload_count;
      reload_bytes += is_slice_reload ? reload_byte_size : spill_byte_size;
      continue;
    }

    const iree_host_size_t scope_index =
        loom_low_call_boundary_scope(&table->call_boundaries, user_op);
    loom_low_allocation_spill_plan_slice_group_t* group =
        &table->slice_groups_by_scope[scope_index];
    if (group->slice_count == 0) {
      group->next_scope_index = first_touched_scope_index;
      first_touched_scope_index = scope_index;
    }
    ++group->slice_count;
    group->narrow_reload_bytes += reload_byte_size;
  }

  while (first_touched_scope_index != IREE_HOST_SIZE_MAX) {
    loom_low_allocation_spill_plan_slice_group_t* group =
        &table->slice_groups_by_scope[first_touched_scope_index];
    if (loom_low_allocation_spill_plan_use_full_slice_reload(
            group->slice_count, group->narrow_reload_bytes, spill_byte_size)) {
      ++reload_count;
      reload_bytes += spill_byte_size;
    } else {
      reload_count += group->slice_count;
      reload_bytes += group->narrow_reload_bytes;
    }
    first_touched_scope_index = group->next_scope_index;
    *group = (loom_low_allocation_spill_plan_slice_group_t){0};
  }
  *out_traffic = (loom_low_allocation_spill_plan_traffic_t){
      .has_narrow_uses = has_narrow_uses,
      .is_local_leaf = leaf_block != NULL,
      .reload_count = reload_count,
      .reload_bytes = reload_bytes,
  };
}

static uint32_t loom_low_allocation_spill_plan_value_store_count(
    const loom_module_t* module, const loom_cfg_graph_t* cfg_graph,
    loom_value_id_t value_id, const loom_value_t* value,
    uint32_t reload_count) {
  if (reload_count == 0) {
    return 0;
  }
  if (!loom_low_allocation_spill_plan_removes_argument(
          module, cfg_graph->region, value_id)) {
    return 1;
  }

  const loom_block_t* block = loom_value_def_block(value);
  const uint16_t arg_index = loom_value_def_index(value);
  uint32_t store_count = 0;
  const loom_cfg_edge_index_span_t predecessor_edges =
      loom_cfg_graph_predecessor_edges(cfg_graph,
                                       loom_block_region_index(block));
  for (iree_host_size_t i = 0; i < predecessor_edges.count; ++i) {
    const loom_cfg_edge_info_t* edge =
        loom_cfg_graph_edge(cfg_graph, predecessor_edges.values[i]);
    const loom_op_t* terminator = edge->terminator;
    const loom_value_id_t payload =
        loom_op_const_operands(terminator)[arg_index];
    if (payload == value_id) {
      continue;
    }
    ++store_count;
  }
  // A disconnected block or dead cycle can have uses without an incoming
  // value. Its spill storage is never read by an executable path.
  return store_count;
}

static iree_status_t loom_low_allocation_spill_plan_compute_traffic(
    loom_low_allocation_spill_traffic_table_t* table,
    loom_value_ordinal_t value_ordinal,
    loom_low_allocation_spill_plan_traffic_t* out_traffic) {
  const loom_module_t* module = table->value_domain->module;
  const loom_value_id_t value_id =
      table->value_domain->value_ids[value_ordinal];
  const loom_value_t* value = loom_module_value(module, value_id);
  const uint32_t unit_count = loom_low_register_type_unit_count(value->type);
  const uint16_t class_id = loom_low_register_type_class_id(value->type);
  uint32_t byte_size = 0;
  IREE_RETURN_IF_ERROR(loom_low_allocation_spill_plan_byte_size(
      unit_count, table->descriptor_set->reg_classes[class_id].spill_unit_bits,
      &byte_size));
  loom_low_allocation_spill_plan_value_reload_traffic(
      table, value_id, value, unit_count, byte_size, out_traffic);
  const uint32_t store_count = loom_low_allocation_spill_plan_value_store_count(
      module, table->cfg_graph, value_id, value, out_traffic->reload_count);
  out_traffic->store_count = store_count;
  out_traffic->store_bytes = (uint64_t)store_count * byte_size;
  return iree_ok_status();
}

loom_low_allocation_spill_cost_t loom_low_allocation_spill_plan_cost(
    const loom_low_allocation_spill_plan_traffic_t* traffic,
    uint8_t rematerialization_flags) {
  if (!traffic->has_narrow_uses &&
      iree_all_bits_set(rematerialization_flags,
                        LOOM_LOW_REMATERIALIZATION_VALUE_CLOSED |
                            LOOM_LOW_REMATERIALIZATION_VALUE_STABLE_CAPTURE)) {
    // Each whole-value reload can recreate the result in a register. One
    // replaces the original definition, so only the remaining writes add work.
    return (loom_low_allocation_spill_cost_t){
        .reconstruction_bytes =
            traffic->reload_count > 1
                ? traffic->reload_bytes - traffic->store_bytes
                : 0,
    };
  }
  return (loom_low_allocation_spill_cost_t){
      .memory_bytes = iree_math_saturating_add_u64(traffic->store_bytes,
                                                   traffic->reload_bytes),
  };
}

iree_status_t loom_low_allocation_spill_traffic_table_lookup(
    loom_low_allocation_spill_traffic_table_t* table,
    loom_value_ordinal_t value_ordinal,
    const loom_low_allocation_spill_plan_traffic_t** out_traffic) {
  const uint32_t page_capacity =
      LOOM_LOW_ALLOCATION_SPILL_TRAFFIC_PAGE_CAPACITY;
  const uint32_t page_index = value_ordinal / page_capacity;
  loom_low_allocation_spill_plan_traffic_t* page = table->pages[page_index];
  if (!page) {
    const iree_host_size_t count = iree_min(
        page_capacity, table->value_domain->value_count -
                           (iree_host_size_t)page_index * page_capacity);
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        table->arena, count, sizeof(*page), (void**)&page));
    for (iree_host_size_t i = 0; i < count; ++i) {
      page[i].store_count = UINT32_MAX;
    }
    table->pages[page_index] = page;
  }
  loom_low_allocation_spill_plan_traffic_t* row =
      &page[value_ordinal % page_capacity];
  if (row->store_count == UINT32_MAX) {
    IREE_RETURN_IF_ERROR(loom_low_allocation_spill_plan_compute_traffic(
        table, value_ordinal, row));
  }
  *out_traffic = row;
  return iree_ok_status();
}
