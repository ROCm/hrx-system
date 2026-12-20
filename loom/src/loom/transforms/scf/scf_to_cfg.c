// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/scf/scf_to_cfg.h"

#include <stdint.h>
#include <string.h>

#include "loom/error/error_catalog.h"
#include "loom/error/parameter.h"
#include "loom/ir/attribute.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ir/type_refs.h"
#include "loom/ir/types.h"
#include "loom/ops/cfg/ops.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/index/carrier.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/value_refinement.h"
#include "loom/pass/value_facts.h"
#include "loom/rewrite/materialize.h"
#include "loom/rewrite/remap.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/function_version.h"
#include "loom/transforms/func/errors.h"
#include "loom/util/fact_loop.h"
#include "loom/util/predicate_facts.h"

//===----------------------------------------------------------------------===//
// Statistics
//===----------------------------------------------------------------------===//

#define LOOM_SCF_TO_CFG_STATISTICS(V, statistics_type)     \
  V(statistics_type, exits_lowered, "exits-lowered",       \
    "Number of callable exits lowered.")                   \
  V(statistics_type, ifs_lowered, "ifs-lowered",           \
    "Number of scf.if ops lowered.")                       \
  V(statistics_type, fors_lowered, "fors-lowered",         \
    "Number of scf.for ops lowered.")                      \
  V(statistics_type, whiles_lowered, "whiles-lowered",     \
    "Number of scf.while ops lowered.")                    \
  V(statistics_type, switches_lowered, "switches-lowered", \
    "Number of scf.switch ops lowered.")

LOOM_PASS_STATISTICS_DEFINE(loom_scf_to_cfg_statistics,
                            loom_scf_to_cfg_statistics_t,
                            LOOM_SCF_TO_CFG_STATISTICS)

static const loom_pass_info_t loom_scf_to_cfg_pass_info_storage = {
    .name = IREE_SVL("scf-to-cfg"),
    .description =
        IREE_SVL("Lower structured control flow and callable exits to CFG "
                 "blocks."),
    .kind = LOOM_PASS_FUNCTION,
    .statistic_layout = &loom_scf_to_cfg_statistics_layout,
};

static const loom_pass_info_t loom_expand_raises_info = {
    .name = IREE_SVL("expand-raises"),
    .description = IREE_SVL("Expand deliberate raises and protected scopes "
                            "into explicit results and CFG branches."),
    .kind = LOOM_PASS_MODULE,
    .statistic_layout = &loom_scf_to_cfg_statistics_layout,
};

const loom_pass_info_t* loom_expand_raises_pass_info(void) {
  return &loom_expand_raises_info;
}

const loom_pass_info_t* loom_scf_to_cfg_pass_info(void) {
  return &loom_scf_to_cfg_pass_info_storage;
}

//===----------------------------------------------------------------------===//
// State
//===----------------------------------------------------------------------===//

#define LOOM_SCF_TO_CFG_INITIAL_REGION_STACK_CAPACITY 16
#define LOOM_SCF_TO_CFG_INLINE_FRONTIER_CAPACITY 16

typedef struct loom_scf_to_cfg_region_entry_t {
  // Region waiting to be processed.
  loom_region_t* region;
  // Static structure required by the region's owning operation.
  const loom_region_descriptor_t* descriptor;
} loom_scf_to_cfg_region_entry_t;

typedef struct loom_scf_to_cfg_region_stack_t {
  // Region entries waiting to be processed.
  loom_scf_to_cfg_region_entry_t* entries;
  // Number of queued region entries.
  iree_host_size_t count;
  // Allocated region entry capacity.
  iree_host_size_t capacity;
} loom_scf_to_cfg_region_stack_t;

typedef enum loom_scf_to_cfg_lowering_kind_e {
  LOOM_SCF_TO_CFG_LOWERING_EXIT = 0,
  LOOM_SCF_TO_CFG_LOWERING_IF = 1,
  LOOM_SCF_TO_CFG_LOWERING_FOR = 2,
  LOOM_SCF_TO_CFG_LOWERING_WHILE = 3,
  LOOM_SCF_TO_CFG_LOWERING_SWITCH = 4,
  LOOM_SCF_TO_CFG_LOWERING_TRY = 5,
} loom_scf_to_cfg_lowering_kind_t;

typedef struct loom_scf_to_cfg_block_insertion_t {
  // Original CFG block containing the structured operation.
  loom_block_t* source_block;
  // First block-table index physically appended for this lowering.
  uint16_t first_appended_index;
  // Number of contiguous blocks appended for this lowering.
  uint16_t block_count;
} loom_scf_to_cfg_block_insertion_t;

typedef struct loom_scf_to_cfg_frontier_entry_t {
  // Structured operation waiting to be lowered.
  loom_op_t* op;
  // Lowering selected when the operation entered the frontier.
  loom_scf_to_cfg_lowering_kind_t lowering_kind;
  // Counted-loop stride and termination proof before this frontier moves.
  uint8_t for_control;
  // Physically appended blocks awaiting semantic ordering.
  loom_scf_to_cfg_block_insertion_t block_insertion;
} loom_scf_to_cfg_frontier_entry_t;

typedef struct loom_scf_to_cfg_frontier_t {
  // Inline entry storage covering ordinary structured functions.
  loom_scf_to_cfg_frontier_entry_t
      inline_entries[LOOM_SCF_TO_CFG_INLINE_FRONTIER_CAPACITY];
  // Outermost structured operations waiting to be lowered.
  loom_scf_to_cfg_frontier_entry_t* entries;
  // Number of operations in the frontier.
  iree_host_size_t count;
  // Allocated entry capacity.
  iree_host_size_t capacity;
} loom_scf_to_cfg_frontier_t;

// Control decisions read the counted loop's source operands. Enclosing
// projections can replace those operands before this loop reaches the frontier.
enum loom_scf_to_cfg_for_control_bits_e {
  LOOM_SCF_TO_CFG_FOR_POSITIVE_STEP = 1u << 0,
  LOOM_SCF_TO_CFG_FOR_NONWRAPPING_INCREMENT = 1u << 1,
  LOOM_SCF_TO_CFG_FOR_DYNAMIC_LOWER_BOUND = 1u << 2,
  LOOM_SCF_TO_CFG_FOR_DYNAMIC_UPPER_BOUND = 1u << 3,
};
typedef uint8_t loom_scf_to_cfg_for_control_t;

typedef struct loom_scf_to_cfg_state_t {
  // Current pass instance used for diagnostics and statistics.
  loom_pass_t* pass;
  // Function-like body receiving the projected CFG blocks.
  loom_func_like_t function;
  // Typed statistics storage for the current pass invocation.
  loom_scf_to_cfg_statistics_t* statistics;
  // Protected exits, present only for whole-module raise expansion.
  loom_raise_plan_t* raises;
  // Module being transformed.
  loom_module_t* module;
  // Rewriter used for use-list and type-use-aware mutations.
  loom_rewriter_t* rewriter;
  // Transient arena reset around each structured-op lowering.
  iree_arena_allocator_t* lowering_arena;
  // Original structured result and region argument identities survive
  // parent moves. Their bounds may no longer be evident in the final CFG.
  const loom_value_fact_table_t* source_facts;
  // Region DFS stack for finding structured control flow.
  loom_scf_to_cfg_region_stack_t region_stack;
  // Outermost structured operations sharing one value-fact snapshot.
  loom_scf_to_cfg_frontier_t frontier;
} loom_scf_to_cfg_state_t;

static iree_status_t loom_scf_to_cfg_region_stack_initialize(
    iree_arena_allocator_t* arena, loom_scf_to_cfg_region_stack_t* stack) {
  stack->count = 0;
  stack->capacity = LOOM_SCF_TO_CFG_INITIAL_REGION_STACK_CAPACITY;
  return iree_arena_allocate_array(
      arena, stack->capacity, sizeof(*stack->entries), (void**)&stack->entries);
}

static iree_status_t loom_scf_to_cfg_region_stack_push(
    iree_arena_allocator_t* arena, loom_scf_to_cfg_region_stack_t* stack,
    loom_region_t* region, const loom_region_descriptor_t* descriptor) {
  if (!region || region->block_count == 0) {
    return iree_ok_status();
  }
  if (stack->count >= stack->capacity) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        arena, stack->count, stack->count + 1, sizeof(*stack->entries),
        &stack->capacity, (void**)&stack->entries));
  }
  stack->entries[stack->count++] = (loom_scf_to_cfg_region_entry_t){
      .region = region,
      .descriptor = descriptor,
  };
  return iree_ok_status();
}

static loom_scf_to_cfg_region_entry_t loom_scf_to_cfg_region_stack_pop(
    loom_scf_to_cfg_region_stack_t* stack) {
  return stack->count > 0 ? stack->entries[--stack->count]
                          : (loom_scf_to_cfg_region_entry_t){.region = NULL};
}

static void loom_scf_to_cfg_frontier_initialize(
    loom_scf_to_cfg_frontier_t* frontier) {
  frontier->count = 0;
  frontier->capacity = IREE_ARRAYSIZE(frontier->inline_entries);
  frontier->entries = frontier->inline_entries;
}

static iree_status_t loom_scf_to_cfg_frontier_push(
    iree_arena_allocator_t* arena, loom_scf_to_cfg_frontier_t* frontier,
    loom_op_t* op, loom_scf_to_cfg_lowering_kind_t lowering_kind) {
  if (frontier->count >= frontier->capacity) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        arena, frontier->count, frontier->count + 1, sizeof(*frontier->entries),
        &frontier->capacity, (void**)&frontier->entries));
  }
  frontier->entries[frontier->count++] = (loom_scf_to_cfg_frontier_entry_t){
      .op = op,
      .lowering_kind = lowering_kind,
  };
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Diagnostics
//===----------------------------------------------------------------------===//

static iree_status_t loom_scf_to_cfg_emit(loom_scf_to_cfg_state_t* state,
                                          const loom_op_t* op,
                                          const loom_error_def_t* error) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_op_name(state->module, op)),
      loom_param_string(state->pass->info->name),
  };
  loom_diagnostic_emission_t emission = {
      .op = op,
      .error = error,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params),
  };
  return iree_diagnostic_emit(state->pass->diagnostic_emitter, &emission);
}

//===----------------------------------------------------------------------===//
// IR mutation helpers
//===----------------------------------------------------------------------===//

static iree_status_t loom_scf_to_cfg_initialize_remap(
    loom_scf_to_cfg_state_t* state, loom_ir_remap_t* remap) {
  return loom_ir_remap_initialize(state->module, state->module,
                                  state->lowering_arena,
                                  &(loom_ir_remap_options_t){
                                      .allow_unmapped_values = true,
                                  },
                                  remap);
}

static void loom_scf_to_cfg_record_subtree_summaries(loom_module_t* module,
                                                     loom_op_t* op) {
  loom_module_record_op_summaries(module, op);
  loom_region_t** regions = loom_op_regions(op);
  for (uint8_t region_index = 0; region_index < op->region_count;
       ++region_index) {
    loom_region_t* region = regions[region_index];
    if (!region) {
      continue;
    }
    loom_block_t* block = NULL;
    loom_region_for_each_block(region, block) {
      loom_op_t* child_op = NULL;
      loom_block_for_each_op(block, child_op) {
        loom_scf_to_cfg_record_subtree_summaries(module, child_op);
      }
    }
  }
}

static iree_status_t loom_scf_to_cfg_move_op_to_block_end(
    loom_scf_to_cfg_state_t* state, loom_op_t* op, loom_block_t* target_block,
    loom_op_t* parent_op) {
  loom_module_t* module = state->module;
  loom_block_unlink_op(module, op);
  op->parent_block = NULL;
  op->parent_op = parent_op;
  IREE_RETURN_IF_ERROR(loom_block_append_op(module, target_block, op));
  loom_scf_to_cfg_record_subtree_summaries(module, op);
  state->rewriter->flags |= LOOM_REWRITER_FLAG_CHANGED;
  return iree_ok_status();
}

static iree_status_t loom_scf_to_cfg_move_tail_after_op(
    loom_scf_to_cfg_state_t* state, loom_op_t* op, loom_block_t* target_block) {
  loom_op_t* parent_op = op->parent_op;
  while (op->next_op) {
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_move_op_to_block_end(
        state, op->next_op, target_block, parent_op));
  }
  return iree_ok_status();
}

static iree_status_t loom_scf_to_cfg_move_block_body_to_end(
    loom_scf_to_cfg_state_t* state, loom_block_t* source_block,
    loom_op_t* terminator, loom_block_t* target_block, loom_op_t* parent_op,
    loom_ir_remap_t* remap) {
  while (source_block->first_op && source_block->first_op != terminator) {
    loom_op_t* child_op = source_block->first_op;
    IREE_RETURN_IF_ERROR(
        loom_ir_remap_op_references(state->rewriter, child_op, remap));
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_move_op_to_block_end(
        state, child_op, target_block, parent_op));
  }
  return iree_ok_status();
}

static loom_builder_ip_t loom_scf_to_cfg_set_block_end(
    loom_scf_to_cfg_state_t* state, loom_block_t* block, loom_op_t* parent_op) {
  loom_builder_t* builder = &state->rewriter->builder;
  loom_builder_ip_t saved_ip = loom_builder_save(builder);
  builder->ip.block = block;
  builder->ip.parent_op = parent_op;
  builder->ip.before_op = NULL;
  return saved_ip;
}

static loom_scf_to_cfg_block_insertion_t loom_scf_to_cfg_begin_block_insertion(
    loom_block_t* source_block) {
  loom_region_t* region = source_block->parent_region;
  return (loom_scf_to_cfg_block_insertion_t){
      .source_block = source_block,
      .first_appended_index = region->block_count,
  };
}

static iree_status_t loom_scf_to_cfg_insert_block(
    loom_scf_to_cfg_state_t* state,
    loom_scf_to_cfg_block_insertion_t* insertion, loom_block_t** out_block) {
  loom_region_t* region = insertion->source_block->parent_region;
  IREE_RETURN_IF_ERROR(
      loom_region_append_block(state->module, region, out_block));
  ++insertion->block_count;
  region->flags |= LOOM_REGION_INSTANCE_FLAG_CFG;
  return iree_ok_status();
}

static iree_status_t loom_scf_to_cfg_define_block_arg(
    loom_scf_to_cfg_state_t* state, loom_block_t* block, loom_type_t type,
    loom_string_id_t name_id, loom_value_id_t* out_arg) {
  IREE_RETURN_IF_ERROR(loom_module_define_value(state->module, type, out_arg));
  IREE_RETURN_IF_ERROR(loom_block_add_arg(state->module, block, *out_arg));
  if (name_id != LOOM_STRING_ID_INVALID) {
    IREE_RETURN_IF_ERROR(
        loom_module_set_value_name(state->module, *out_arg, name_id));
  }
  return iree_ok_status();
}

static iree_status_t loom_scf_to_cfg_define_remapped_block_args(
    loom_scf_to_cfg_state_t* state, loom_block_t* block,
    const loom_value_id_t* source_values, uint16_t source_value_count,
    loom_value_id_t** out_args) {
  *out_args = NULL;
  if (source_value_count == 0) {
    return iree_ok_status();
  }

  loom_value_id_t* args = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      state->lowering_arena, source_value_count, sizeof(*args), (void**)&args));
  for (uint16_t i = 0; i < source_value_count; ++i) {
    loom_string_id_t name_id =
        loom_module_value(state->module, source_values[i])->name_id;
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_define_block_arg(
        state, block, loom_type_none(), name_id, &args[i]));
  }

  loom_ir_remap_t type_remap = {0};
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_initialize_remap(state, &type_remap));
  IREE_RETURN_IF_ERROR(loom_ir_remap_map_values(&type_remap, source_values,
                                                args, source_value_count));
  loom_type_t* arg_types = NULL;
  IREE_RETURN_IF_ERROR(loom_ir_remap_value_types(
      &type_remap, source_values, source_value_count, &arg_types));
  for (uint16_t i = 0; i < source_value_count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_module_set_value_type(state->module, args[i], arg_types[i]));
  }

  *out_args = args;
  return iree_ok_status();
}

static iree_status_t loom_scf_to_cfg_resolve_values(
    const loom_ir_remap_t* remap, const loom_value_id_t* source_values,
    uint16_t source_value_count, loom_value_id_t* target_values) {
  for (uint16_t i = 0; i < source_value_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_ir_remap_resolve_value(remap, source_values[i],
                                                     &target_values[i]));
  }
  return iree_ok_status();
}

static iree_status_t loom_scf_to_cfg_replace_results(
    loom_scf_to_cfg_state_t* state, loom_op_t* op,
    const loom_value_id_t* replacements) {
  const loom_value_id_t* results = loom_op_const_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_with(
        state->rewriter, results[i], replacements[i]));
  }
  return iree_ok_status();
}

static iree_status_t loom_scf_to_cfg_build_br(
    loom_scf_to_cfg_state_t* state, loom_block_t* block, loom_op_t* parent_op,
    loom_block_t* dest, const loom_value_id_t* args, uint16_t arg_count,
    loom_location_id_t location) {
  loom_builder_ip_t saved_ip =
      loom_scf_to_cfg_set_block_end(state, block, parent_op);
  loom_op_t* branch_op = NULL;
  iree_status_t status = loom_cfg_br_build(
      &state->rewriter->builder, dest, args, arg_count, location, &branch_op);
  loom_builder_restore(&state->rewriter->builder, saved_ip);
  return status;
}

static iree_status_t loom_scf_to_cfg_build_cond_br(
    loom_scf_to_cfg_state_t* state, loom_block_t* block, loom_op_t* parent_op,
    loom_value_id_t condition, loom_block_t* true_dest,
    loom_block_t* false_dest, loom_location_id_t location) {
  loom_builder_ip_t saved_ip =
      loom_scf_to_cfg_set_block_end(state, block, parent_op);
  loom_op_t* branch_op = NULL;
  iree_status_t status =
      loom_cfg_cond_br_build(&state->rewriter->builder, condition, true_dest,
                             false_dest, location, &branch_op);
  loom_builder_restore(&state->rewriter->builder, saved_ip);
  return status;
}

static void loom_scf_to_cfg_read_single_block_region(
    loom_region_t* region, loom_block_t** out_block,
    loom_op_t** out_terminator) {
  loom_block_t* block = loom_region_entry_block(region);
  *out_block = block;
  *out_terminator = block->last_op;
}

static iree_status_t loom_scf_to_cfg_verify_op_preconditions(
    loom_scf_to_cfg_state_t* state, loom_op_t* op) {
  if (op->tied_result_count == 0) {
    return iree_ok_status();
  }
  return loom_scf_to_cfg_emit(state, op, LOOM_ERR_STRUCTURE_036);
}

//===----------------------------------------------------------------------===//
// func.exit
//===----------------------------------------------------------------------===//

static iree_status_t loom_scf_to_cfg_lower_exit(
    loom_scf_to_cfg_state_t* state, loom_op_t* op,
    loom_scf_to_cfg_block_insertion_t* out_block_insertion) {
  iree_arena_reset(state->lowering_arena);

  loom_block_t* exit_source_block =
      loom_region_entry_block(loom_func_exit_body(op));
  loom_block_t* source_block = op->parent_block;
  loom_op_t* parent_op = op->parent_op;
  loom_scf_to_cfg_block_insertion_t insertion =
      loom_scf_to_cfg_begin_block_insertion(source_block);

  loom_block_t* exit_block = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scf_to_cfg_insert_block(state, &insertion, &exit_block));
  loom_block_t* continuation_block = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scf_to_cfg_insert_block(state, &insertion, &continuation_block));
  IREE_RETURN_IF_ERROR(
      loom_scf_to_cfg_move_tail_after_op(state, op, continuation_block));

  while (exit_source_block->first_op) {
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_move_op_to_block_end(
        state, exit_source_block->first_op, exit_block, parent_op));
  }
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_build_cond_br(
      state, source_block, parent_op, loom_func_exit_condition(op), exit_block,
      continuation_block, op->location));

  IREE_RETURN_IF_ERROR(loom_rewriter_erase(state->rewriter, op));
  ++state->statistics->exits_lowered;
  *out_block_insertion = insertion;
  iree_arena_reset(state->lowering_arena);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Structured arms and protected scopes
//===----------------------------------------------------------------------===//

// Parameterless arms have no SSA bindings to remap. Preserve nonlocal
// exits for the module-wide lowering. Only a yield reaches the join.
static iree_status_t loom_scf_to_cfg_move_arm(loom_scf_to_cfg_state_t* state,
                                              loom_op_t* op,
                                              loom_region_t* source,
                                              loom_block_t* target,
                                              loom_block_t* join) {
  loom_block_t* body = loom_region_entry_block(source);
  loom_op_t* exit = body->last_op;
  while (body->first_op != exit) {
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_move_op_to_block_end(
        state, body->first_op, target, op->parent_op));
  }
  if (!loom_scf_yield_isa(exit)) {
    return loom_scf_to_cfg_move_op_to_block_end(state, exit, target,
                                                op->parent_op);
  }
  return loom_scf_to_cfg_build_br(state, target, op->parent_op, join,
                                  loom_op_const_operands(exit),
                                  exit->operand_count, exit->location);
}

static iree_status_t loom_scf_to_cfg_materialize_integer_facts(
    loom_scf_to_cfg_state_t* state, loom_block_t* block, loom_op_t* parent_op,
    const loom_value_id_t* structured_values,
    const loom_value_id_t* lowered_values, uint16_t value_count,
    uint16_t extra_position, const loom_predicate_t* extra_predicates,
    uint16_t extra_predicate_count, loom_location_id_t location,
    const loom_value_id_t** out_values);

// Compare full signatures before pruning. An otherwise unused view can
// still be the valid counterpart of a path-local view on an early return.
static bool loom_scf_cfg_matching_results(const loom_module_t* module,
                                          const loom_op_t* function,
                                          const loom_op_t* op) {
  if (function->result_count != op->result_count) {
    return false;
  }
  const loom_type_value_remap_t remap = {
      .source_values = loom_op_const_results(function),
      .target_values = loom_op_const_results(op),
      .count = op->result_count,
      .flags = LOOM_TYPE_VALUE_REMAP_FLAG_SOURCE_DEFINITION_SLICE};
  for (uint16_t i = 0; i < op->result_count; ++i) {
    if (!loom_type_equal_after_value_remap(
            module, loom_module_value_type(module, remap.source_values[i]),
            loom_module_value_type(module, remap.target_values[i]), &remap)) {
      return false;
    }
  }
  return true;
}

static iree_status_t loom_scf_to_cfg_lower_try(
    loom_scf_to_cfg_state_t* state, loom_op_t* op,
    loom_scf_to_cfg_block_insertion_t* out_insertion) {
  iree_arena_reset(state->lowering_arena);
  loom_scf_cfg_scope_t* scope = loom_expand_raises_scope(state->raises, op);
  if (scope->returns && loom_scf_try_cleanup(op)) {
    scope->matching =
        loom_scf_cfg_matching_results(state->module, state->function.op, op);
    if (!scope->matching && op->result_count) {
      const uint16_t count = op->result_count;
      IREE_RETURN_IF_ERROR(loom_scf_try_canonicalize(op, state->rewriter));
      if (count != op->result_count) {
        scope->matching = loom_scf_cfg_matching_results(state->module,
                                                        state->function.op, op);
      }
    }
  }
  loom_block_t* source = op->parent_block;
  scope->before = source;
  loom_region_t* region = source->parent_region;
  loom_scf_to_cfg_block_insertion_t insertion =
      loom_scf_to_cfg_begin_block_insertion(source);
  // Moving each arm preserves its transfer sites and the catch argument.
  // Lexical destinations are already recorded for the whole module.
  loom_block_t* body = NULL;
  loom_block_t** targets[] = {&body, &scope->handler, &scope->cleanup};
  loom_op_t** yields[] = {&scope->yields[0], &scope->yields[1], &scope->resume};
  loom_region_t* arms[] = {loom_scf_try_body(op),
                           scope->catches ? loom_scf_try_handler(op) : NULL,
                           loom_scf_try_cleanup(op)};
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(arms); ++i) {
    if (!arms[i]) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_rewriter_move_region_blocks(
        state->rewriter, arms[i], op, region, region->block_count,
        op->parent_op, targets[i]));
    loom_op_t* exit = (*targets[i])->last_op;
    if (loom_scf_yield_isa(exit)) {
      *yields[i] = exit;
    }
    ++insertion.block_count;
  }
  IREE_RETURN_IF_ERROR(
      loom_scf_to_cfg_insert_block(state, &insertion, &scope->join));
  loom_value_id_t* arguments = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_define_remapped_block_args(
      state, scope->join, loom_op_const_results(op), op->result_count,
      &arguments));
  const loom_value_id_t* yielded = arguments;
  if (scope->returns && scope->resume && op->result_count &&
      (scope->yields[0] || scope->yields[1])) {
    // Only yields reach the continuation. The earlier shared cleanup can
    // carry an unrelated early return in the very same block argument.
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_materialize_integer_facts(
        state, scope->join, op->parent_op, loom_op_const_results(op), arguments,
        op->result_count, UINT16_MAX, NULL, 0, op->location, &yielded));
  }
  IREE_RETURN_IF_ERROR(
      loom_scf_to_cfg_move_tail_after_op(state, op, scope->join));
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_build_br(state, source, op->parent_op,
                                                body, NULL, 0, op->location));
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_replace_results(state, op, yielded));
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(state->rewriter, op));
  *out_insertion = insertion;
  return iree_ok_status();
}

static iree_status_t loom_scf_to_cfg_lower_if(
    loom_scf_to_cfg_state_t* state, loom_op_t* op,
    loom_scf_to_cfg_block_insertion_t* out_block_insertion) {
  iree_arena_reset(state->lowering_arena);

  loom_region_t* else_region = loom_scf_if_else_region(op);
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_verify_op_preconditions(state, op));

  loom_block_t* source_block = op->parent_block;
  loom_scf_to_cfg_block_insertion_t insertion =
      loom_scf_to_cfg_begin_block_insertion(source_block);

  loom_block_t* then_block = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scf_to_cfg_insert_block(state, &insertion, &then_block));
  loom_block_t* else_block = NULL;
  if (else_region) {
    IREE_RETURN_IF_ERROR(
        loom_scf_to_cfg_insert_block(state, &insertion, &else_block));
  }
  loom_block_t* join_block = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scf_to_cfg_insert_block(state, &insertion, &join_block));
  IREE_RETURN_IF_ERROR(
      loom_scf_to_cfg_move_tail_after_op(state, op, join_block));

  loom_value_id_t* join_args = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_define_remapped_block_args(
      state, join_block, loom_op_const_results(op), op->result_count,
      &join_args));

  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_move_arm(
      state, op, loom_scf_if_then_region(op), then_block, join_block));
  if (else_region) {
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_move_arm(state, op, else_region,
                                                  else_block, join_block));
  }

  loom_builder_t* builder = &state->rewriter->builder;
  loom_builder_ip_t saved_ip = loom_builder_save(builder);
  loom_builder_set_before(builder, op);
  loom_op_t* cond_br_op = NULL;
  iree_status_t status = loom_cfg_cond_br_build(
      builder, loom_scf_if_condition(op), then_block,
      else_block ? else_block : join_block, op->location, &cond_br_op);
  loom_builder_restore(builder, saved_ip);
  IREE_RETURN_IF_ERROR(status);

  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_replace_results(state, op, join_args));
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(state->rewriter, op));
  ++state->statistics->ifs_lowered;
  *out_block_insertion = insertion;
  iree_arena_reset(state->lowering_arena);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Integer facts on projected CFG values
//===----------------------------------------------------------------------===//

typedef struct loom_scf_to_cfg_integer_fact_scratch_t {
  // Lowered values collected for the next variadic assumption.
  loom_value_id_t* values;
  // Result types corresponding to values.
  loom_type_t* types;
  // Original positions corresponding to values.
  uint16_t* positions;
  // Flat predicates constraining the collected values.
  loom_predicate_t* predicates;
  // Number of collected values.
  uint16_t value_count;
  // Number of collected predicates.
  uint16_t predicate_count;
} loom_scf_to_cfg_integer_fact_scratch_t;

static bool loom_scf_to_cfg_integer_assume_kind(loom_type_t type,
                                                bool* out_uses_index) {
  if (!loom_type_is_scalar(type)) {
    return false;
  }
  const loom_scalar_type_t scalar_type = loom_type_element_type(type);
  if (scalar_type == LOOM_SCALAR_TYPE_INDEX ||
      scalar_type == LOOM_SCALAR_TYPE_OFFSET) {
    *out_uses_index = true;
    return true;
  }
  if (loom_scalar_type_is_integer(scalar_type)) {
    *out_uses_index = false;
    return true;
  }
  return false;
}

// A structured result has an SSA identity in the source table. An early
// return has one operand tuple per site, summarized by signature ordinal.
typedef struct loom_scf_integer_proof_t {
  // Source facts for structured results and region arguments.
  const loom_value_fact_table_t* table;
  // Alternatively, joined facts for protected returns.
  const loom_value_facts_t* returned;
} loom_scf_integer_proof_t;

static uint16_t loom_scf_integer_refinements(loom_scf_integer_proof_t proof,
                                             loom_value_id_t source,
                                             loom_value_id_t lowered,
                                             loom_type_t type,
                                             uint16_t position,
                                             loom_predicate_t* out_predicates) {
  const loom_value_facts_t facts =
      proof.returned ? proof.returned[position]
                     : loom_value_fact_table_lookup(proof.table, source);
  const loom_fact_context_t* context =
      proof.table ? &proof.table->context : NULL;
  return loom_value_facts_export_integer_refinements(
      lowered,
      loom_index_integer_carrier_domain_facts(context,
                                              loom_type_element_type(type)),
      facts, out_predicates, LOOM_VALUE_FACT_INTEGER_REFINEMENT_CAPACITY);
}

static iree_status_t loom_scf_to_cfg_build_integer_fact_group(
    loom_builder_t* builder, const loom_value_id_t* structured_values,
    bool uses_index_assume, loom_location_id_t location,
    loom_scf_to_cfg_integer_fact_scratch_t* scratch,
    loom_value_id_t* out_values) {
  if (scratch->value_count == 0) {
    return iree_ok_status();
  }

  loom_predicate_t* predicates = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      &builder->module->arena, scratch->predicate_count, sizeof(*predicates),
      (void**)&predicates));
  memcpy(predicates, scratch->predicates,
         scratch->predicate_count * sizeof(*predicates));

  loom_op_t* assume_op = NULL;
  iree_status_t status =
      uses_index_assume
          ? loom_index_assume_build(builder, scratch->values,
                                    scratch->value_count, predicates,
                                    scratch->predicate_count, scratch->types,
                                    scratch->value_count, location, &assume_op)
          : loom_scalar_assume_build(
                builder, scratch->values, scratch->value_count, predicates,
                scratch->predicate_count, scratch->types, scratch->value_count,
                location, &assume_op);
  IREE_RETURN_IF_ERROR(status);

  const loom_value_slice_t results =
      uses_index_assume ? loom_index_assume_results(assume_op)
                        : loom_scalar_assume_results(assume_op);
  for (uint16_t i = 0; i < scratch->value_count; ++i) {
    const uint16_t position = scratch->positions[i];
    const loom_string_id_t name_id =
        structured_values
            ? loom_module_value(builder->module, structured_values[position])
                  ->name_id
            : LOOM_STRING_ID_INVALID;
    loom_value_t* input_value =
        loom_module_value(builder->module, scratch->values[i]);
    if (name_id != LOOM_STRING_ID_INVALID && input_value->name_id == name_id &&
        loom_value_is_block_arg(input_value)) {
      IREE_RETURN_IF_ERROR(
          loom_module_clear_value_name(builder->module, scratch->values[i]));
    }
    out_values[position] = results.values[i];
    if (name_id != LOOM_STRING_ID_INVALID) {
      IREE_RETURN_IF_ERROR(loom_module_set_value_name(
          builder->module, out_values[position], name_id));
    }
  }
  scratch->value_count = 0;
  scratch->predicate_count = 0;
  return iree_ok_status();
}

// Materializes integer facts proven on structured values as semantic identity
// operations on their lowered CFG counterparts. Facts are grouped by dialect;
// extremely large groups split only at the IR's 16-bit segment limit.
static iree_status_t loom_scf_cfg_project_integers(
    loom_builder_t* builder, iree_arena_allocator_t* arena,
    loom_scf_integer_proof_t proof, const loom_value_id_t* structured_values,
    const loom_value_id_t* lowered_values, uint16_t value_count,
    uint16_t extra_position, const loom_predicate_t* extra_predicates,
    uint16_t extra_predicate_count, loom_location_id_t location,
    const loom_value_id_t** out_values) {
  *out_values = lowered_values;
  if (value_count == 0) {
    return iree_ok_status();
  }

  uint16_t refined_value_count = 0;
  iree_host_size_t refined_predicate_count = 0;
  bool has_dependent_shapes = false;
  for (uint16_t i = 0; i < value_count; ++i) {
    bool uses_index_assume = false;
    const loom_type_t type =
        loom_module_value_type(builder->module, lowered_values[i]);
    if (!loom_scf_to_cfg_integer_assume_kind(type, &uses_index_assume)) {
      has_dependent_shapes |= loom_type_has_dimensions(type) &&
                              loom_type_may_reference_values(type);
      continue;
    }
    loom_predicate_t refinements[LOOM_VALUE_FACT_INTEGER_REFINEMENT_CAPACITY];
    uint16_t refinement_count = loom_scf_integer_refinements(
        proof, structured_values[i], lowered_values[i], type, i, refinements);
    if (uses_index_assume && i == extra_position) {
      refinement_count += extra_predicate_count;
    }
    if (refinement_count != 0) {
      ++refined_value_count;
      refined_predicate_count += refinement_count;
    }
  }
  if (refined_value_count == 0) {
    return iree_ok_status();
  }

  loom_value_id_t* materialized_values = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, value_count,
                                                 sizeof(*materialized_values),
                                                 (void**)&materialized_values));
  memcpy(materialized_values, lowered_values,
         value_count * sizeof(*materialized_values));
  *out_values = materialized_values;

  const iree_host_size_t predicate_capacity =
      iree_min((iree_host_size_t)UINT16_MAX, refined_predicate_count);
  loom_scf_to_cfg_integer_fact_scratch_t scratch = {0};
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, refined_value_count,
                                                 sizeof(*scratch.values),
                                                 (void**)&scratch.values));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, refined_value_count,
                                                 sizeof(*scratch.types),
                                                 (void**)&scratch.types));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, refined_value_count,
                                                 sizeof(*scratch.positions),
                                                 (void**)&scratch.positions));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, predicate_capacity,
                                                 sizeof(*scratch.predicates),
                                                 (void**)&scratch.predicates));

  for (uint8_t group = 0; group < 2; ++group) {
    const bool uses_index_assume = group == 0;
    for (uint16_t i = 0; i < value_count; ++i) {
      const loom_type_t type =
          loom_module_value_type(builder->module, lowered_values[i]);
      bool candidate_uses_index = false;
      if (!loom_scf_to_cfg_integer_assume_kind(type, &candidate_uses_index) ||
          candidate_uses_index != uses_index_assume) {
        continue;
      }

      loom_predicate_t refinements[LOOM_VALUE_FACT_INTEGER_REFINEMENT_CAPACITY];
      const uint16_t refinement_count = loom_scf_integer_refinements(
          proof, structured_values[i], lowered_values[i], type, i, refinements);
      const uint16_t value_extra_predicate_count =
          i == extra_position && uses_index_assume ? extra_predicate_count : 0;
      const uint16_t total_refinement_count =
          refinement_count + value_extra_predicate_count;
      if (total_refinement_count == 0) {
        continue;
      }

      if (scratch.value_count == UINT16_MAX ||
          total_refinement_count > UINT16_MAX - scratch.predicate_count) {
        IREE_RETURN_IF_ERROR(loom_scf_to_cfg_build_integer_fact_group(
            builder, proof.returned ? NULL : structured_values,
            uses_index_assume, location, &scratch, materialized_values));
      }
      scratch.values[scratch.value_count] = lowered_values[i];
      scratch.types[scratch.value_count] = type;
      scratch.positions[scratch.value_count] = i;
      ++scratch.value_count;
      memcpy(scratch.predicates + scratch.predicate_count, refinements,
             refinement_count * sizeof(*refinements));
      scratch.predicate_count += refinement_count;
      if (value_extra_predicate_count != 0) {
        memcpy(scratch.predicates + scratch.predicate_count, extra_predicates,
               value_extra_predicate_count * sizeof(*extra_predicates));
        scratch.predicate_count += value_extra_predicate_count;
      }
    }
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_build_integer_fact_group(
        builder, proof.returned ? NULL : structured_values, uses_index_assume,
        location, &scratch, materialized_values));
  }
  if (has_dependent_shapes) {
    // The signature distinguishes siblings even if two incoming operands
    // share one SSA value. Rebind dimensions to the refined sibling IDs.
    return loom_value_refinement_bind(builder, structured_values, value_count,
                                      location, arena, out_values);
  }
  return iree_ok_status();
}

static iree_status_t loom_scf_to_cfg_materialize_integer_facts(
    loom_scf_to_cfg_state_t* state, loom_block_t* block, loom_op_t* parent_op,
    const loom_value_id_t* structured_values,
    const loom_value_id_t* lowered_values, uint16_t value_count,
    uint16_t extra_position, const loom_predicate_t* extra_predicates,
    uint16_t extra_predicate_count, loom_location_id_t location,
    const loom_value_id_t** out_values) {
  loom_builder_t* builder = &state->rewriter->builder;
  loom_builder_ip_t saved =
      loom_scf_to_cfg_set_block_end(state, block, parent_op);
  iree_status_t status = loom_scf_cfg_project_integers(
      builder, state->lowering_arena,
      (loom_scf_integer_proof_t){.table = state->source_facts},
      structured_values, lowered_values, value_count, extra_position,
      extra_predicates, extra_predicate_count, location, out_values);
  loom_builder_restore(builder, saved);
  return status;
}

iree_status_t loom_scf_cfg_refine_return(loom_builder_t* builder,
                                         iree_arena_allocator_t* scratch,
                                         const loom_value_id_t* signature,
                                         uint16_t count,
                                         const loom_value_facts_t* facts,
                                         loom_location_id_t location,
                                         const loom_value_id_t** inout_fields) {
  return loom_scf_cfg_project_integers(
      builder, scratch, (loom_scf_integer_proof_t){.returned = facts},
      signature, *inout_fields, count, UINT16_MAX, NULL, 0, location,
      inout_fields);
}

//===----------------------------------------------------------------------===//
// scf.for
//===----------------------------------------------------------------------===//

static uint16_t loom_scf_to_cfg_for_iv_bound_predicates(
    loom_scf_to_cfg_for_control_t control, loom_value_id_t value,
    loom_value_id_t lower_bound, loom_value_id_t upper_bound,
    loom_predicate_t* predicates) {
  uint16_t count = 0;
  if (control & LOOM_SCF_TO_CFG_FOR_DYNAMIC_LOWER_BOUND) {
    predicates[count++] = (loom_predicate_t){
        .kind = LOOM_PREDICATE_GE,
        .arg_count = 2,
        .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_VALUE,
                     LOOM_PRED_ARG_NONE},
        .args = {value, lower_bound, 0},
    };
  }
  if (control & LOOM_SCF_TO_CFG_FOR_DYNAMIC_UPPER_BOUND) {
    predicates[count++] = (loom_predicate_t){
        .kind = LOOM_PREDICATE_LT,
        .arg_count = 2,
        .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_VALUE,
                     LOOM_PRED_ARG_NONE},
        .args = {value, upper_bound, 0},
    };
  }
  return count;
}

static iree_status_t loom_scf_to_cfg_define_for_header_args(
    loom_scf_to_cfg_state_t* state, loom_op_t* op, loom_block_t* header_block,
    loom_block_t* body_source_block, loom_value_id_t* out_iv_arg,
    loom_value_id_t** out_iter_args) {
  *out_iv_arg = LOOM_VALUE_ID_INVALID;
  *out_iter_args = NULL;

  loom_string_id_t iv_name_id =
      body_source_block->arg_count > 0
          ? loom_module_value(state->module, body_source_block->arg_ids[0])
                ->name_id
          : LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_define_block_arg(
      state, header_block,
      loom_module_value_type(state->module, loom_scf_for_lower_bound(op)),
      iv_name_id, out_iv_arg));

  loom_value_slice_t results = loom_scf_for_results(op);
  const loom_value_id_t* iter_arg_names = results.values;
  if (body_source_block->arg_count > 1) {
    iter_arg_names = body_source_block->arg_ids + 1;
  }
  return loom_scf_to_cfg_define_remapped_block_args(
      state, header_block, iter_arg_names, results.count, out_iter_args);
}

// Consumes the structured IV range before moving the body. A unit stride or
// aligned upper bound reaches the exclusive bound exactly; other loops need a
// representable upper bound for the unused terminal increment.
static bool loom_scf_to_cfg_for_increment_is_nonwrapping(
    const loom_fact_context_t* context, loom_scalar_type_t scalar_type,
    loom_value_facts_t iv_facts, loom_value_facts_t upper_facts,
    loom_value_facts_t step_facts) {
  int64_t exact_step = 0;
  const bool step_is_exact =
      loom_value_facts_as_exact_i64(step_facts, &exact_step);
  if (step_is_exact && exact_step == 1) {
    return true;
  }
  // Signed intervals crossing zero do not prove a bound in an unsigned
  // carrier.
  if (scalar_type == LOOM_SCALAR_TYPE_OFFSET &&
      (iv_facts.range_lo < 0 || upper_facts.range_lo < 0)) {
    return false;
  }
  if (step_is_exact &&
      (loom_value_facts_is_zero(iv_facts) ||
       loom_value_facts_divisible_by(iv_facts, exact_step)) &&
      (loom_value_facts_is_zero(upper_facts) ||
       loom_value_facts_divisible_by(upper_facts, exact_step))) {
    return true;
  }
  // Unsigned differences avoid host overflow when signed bounds cross zero.
  const uint64_t maximum_step = (uint64_t)step_facts.range_hi;
  if (iv_facts.range_hi <= upper_facts.range_lo &&
      maximum_step <=
          (uint64_t)upper_facts.range_lo - (uint64_t)iv_facts.range_hi) {
    return true;
  }
  const int32_t bitwidth =
      loom_index_target_carrier_bitwidth(context, scalar_type);
  if (bitwidth <= 0) {
    return false;
  }
  const uint64_t carrier_mask = UINT64_MAX >> (64 - bitwidth);
  if (scalar_type == LOOM_SCALAR_TYPE_OFFSET) {
    return (uint64_t)iv_facts.range_hi + maximum_step <= carrier_mask;
  }
  const int64_t maximum_iv = (int64_t)(carrier_mask >> 1);
  return iv_facts.range_hi <= maximum_iv &&
         maximum_step <= (uint64_t)maximum_iv - (uint64_t)iv_facts.range_hi;
}

static loom_scf_to_cfg_for_control_t loom_scf_to_cfg_for_control(
    const loom_scf_to_cfg_state_t* state, const loom_op_t* op) {
  const loom_value_fact_table_t* facts = state->source_facts;
  // An enclosing projection may have replaced all three operands. The
  // induction identity still indexes the domain recorded by the fact solver.
  const loom_value_id_t iv =
      loom_region_entry_block(loom_scf_for_body(op))->arg_ids[0];
  const loom_loop_domain_t* recorded =
      loom_value_fact_table_lookup_counted_loop_domain(facts, state->module,
                                                       iv);
  // A CFG block unreachable from entry has no solved induction. Its
  // operands may still have independent proofs from a reachable block.
  const loom_loop_domain_t domain =
      recorded
          ? *recorded
          : (loom_loop_domain_t){.lower_bound = loom_scf_for_lower_bound(op),
                                 .upper_bound = loom_scf_for_upper_bound(op),
                                 .step = loom_scf_for_step(op)};
  const loom_value_facts_t step =
      loom_value_fact_table_lookup(facts, domain.step);
  if (loom_value_facts_is_float(step) || !loom_value_facts_is_positive(step)) {
    return 0;
  }
  const loom_value_id_t lower = domain.lower_bound;
  const loom_value_facts_t upper_facts =
      loom_value_fact_table_lookup(facts, domain.upper_bound);
  loom_scf_to_cfg_for_control_t control = LOOM_SCF_TO_CFG_FOR_POSITIVE_STEP;
  if (loom_scf_to_cfg_for_increment_is_nonwrapping(
          &facts->context,
          loom_type_element_type(loom_module_value_type(state->module, iv)),
          loom_value_fact_table_lookup(facts, iv), upper_facts, step)) {
    control |= LOOM_SCF_TO_CFG_FOR_NONWRAPPING_INCREMENT;
  }
  int64_t exact_bound = 0;
  if (!loom_value_facts_as_exact_i64(loom_value_fact_table_lookup(facts, lower),
                                     &exact_bound)) {
    control |= LOOM_SCF_TO_CFG_FOR_DYNAMIC_LOWER_BOUND;
  }
  if (!loom_value_facts_as_exact_i64(upper_facts, &exact_bound)) {
    control |= LOOM_SCF_TO_CFG_FOR_DYNAMIC_UPPER_BOUND;
  }
  return control;
}

// A nonlocal exit has no backedge, even when its operands happen to have
// the same arity and type as a normal loop yield.
static iree_status_t loom_scf_to_cfg_move_exit(loom_scf_to_cfg_state_t* state,
                                               loom_op_t* exit,
                                               loom_ir_remap_t* remap,
                                               loom_block_t* target,
                                               loom_op_t* parent) {
  IREE_RETURN_IF_ERROR(
      loom_ir_remap_op_references(state->rewriter, exit, remap));
  return loom_scf_to_cfg_move_op_to_block_end(state, exit, target, parent);
}

static iree_status_t loom_scf_to_cfg_finish_loop(
    loom_scf_to_cfg_state_t* state, loom_op_t* op,
    const loom_value_id_t* exit_values,
    loom_scf_to_cfg_block_insertion_t insertion,
    loom_scf_to_cfg_block_insertion_t* out_insertion) {
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_replace_results(state, op, exit_values));
  if (loom_scf_for_isa(op)) {
    ++state->statistics->fors_lowered;
  } else {
    ++state->statistics->whiles_lowered;
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(state->rewriter, op));
  *out_insertion = insertion;
  iree_arena_reset(state->lowering_arena);
  return iree_ok_status();
}

static iree_status_t loom_scf_to_cfg_lower_for(
    loom_scf_to_cfg_state_t* state, loom_op_t* op,
    loom_scf_to_cfg_for_control_t control,
    loom_scf_to_cfg_block_insertion_t* out_block_insertion) {
  iree_arena_reset(state->lowering_arena);

  if (loom_scf_for_pipeline_depth_is_present(op)) {
    const loom_diagnostic_param_t params[] = {
        loom_param_string(IREE_SV("pipeline")),
        loom_param_i64(0),
        loom_param_string(
            IREE_SV("consumed by pipeline-scf-for before scf-to-cfg")),
    };
    const loom_diagnostic_emission_t emission = {
        .op = op,
        .error = LOOM_ERR_STRUCTURE_014,
        .params = params,
        .param_count = IREE_ARRAYSIZE(params),
    };
    return iree_diagnostic_emit(state->pass->diagnostic_emitter, &emission);
  }

  loom_block_t* body_source_block = NULL;
  loom_op_t* yield_op = NULL;
  loom_scf_to_cfg_read_single_block_region(loom_scf_for_body(op),
                                           &body_source_block, &yield_op);
  if (!(control & LOOM_SCF_TO_CFG_FOR_POSITIVE_STEP)) {
    return loom_scf_to_cfg_emit(state, op, LOOM_ERR_STRUCTURE_035);
  }
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_verify_op_preconditions(state, op));
  loom_value_slice_t iter_args = loom_scf_for_iter_args(op);
  const bool backedge = loom_scf_yield_isa(yield_op);
  const bool guard_increment =
      backedge && !(control & LOOM_SCF_TO_CFG_FOR_NONWRAPPING_INCREMENT);

  loom_block_t* source_block = op->parent_block;
  loom_scf_to_cfg_block_insertion_t insertion =
      loom_scf_to_cfg_begin_block_insertion(source_block);

  loom_block_t* header_block = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scf_to_cfg_insert_block(state, &insertion, &header_block));
  loom_block_t* body_block = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scf_to_cfg_insert_block(state, &insertion, &body_block));
  loom_block_t* advance_block = body_block;
  loom_block_t* final_yield_block = NULL;
  if (guard_increment) {
    IREE_RETURN_IF_ERROR(
        loom_scf_to_cfg_insert_block(state, &insertion, &advance_block));
    if (op->result_count > 0) {
      IREE_RETURN_IF_ERROR(
          loom_scf_to_cfg_insert_block(state, &insertion, &final_yield_block));
    }
  }
  loom_block_t* exit_block = NULL;
  if (op->result_count > 0) {
    IREE_RETURN_IF_ERROR(
        loom_scf_to_cfg_insert_block(state, &insertion, &exit_block));
  }
  loom_block_t* join_block = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scf_to_cfg_insert_block(state, &insertion, &join_block));

  loom_value_id_t* join_args = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_define_remapped_block_args(
      state, join_block, loom_op_const_results(op), op->result_count,
      &join_args));
  const loom_value_id_t* exit_values = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_materialize_integer_facts(
      state, join_block, op->parent_op, loom_op_const_results(op), join_args,
      op->result_count, UINT16_MAX, NULL, 0, op->location, &exit_values));
  IREE_RETURN_IF_ERROR(
      loom_scf_to_cfg_move_tail_after_op(state, op, join_block));

  loom_value_id_t header_iv = LOOM_VALUE_ID_INVALID;
  loom_value_id_t* header_iter_args = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_define_for_header_args(
      state, op, header_block, body_source_block, &header_iv,
      &header_iter_args));

  const uint16_t body_value_count = body_source_block->arg_count;
  loom_value_id_t* body_inputs = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(state->lowering_arena, body_value_count,
                                sizeof(*body_inputs), (void**)&body_inputs));
  body_inputs[0] = header_iv;
  for (uint16_t i = 0; i < iter_args.count; ++i) {
    body_inputs[i + 1] = header_iter_args[i];
  }
  loom_predicate_t iv_bound_predicates[2];
  const uint16_t iv_bound_predicate_count =
      loom_scf_to_cfg_for_iv_bound_predicates(
          control, header_iv, loom_scf_for_lower_bound(op),
          loom_scf_for_upper_bound(op), iv_bound_predicates);
  const loom_value_id_t* body_values = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_materialize_integer_facts(
      state, body_block, op->parent_op, body_source_block->arg_ids, body_inputs,
      body_value_count, 0, iv_bound_predicates, iv_bound_predicate_count,
      op->location, &body_values));
  const loom_value_id_t body_iv = body_values[0];

  loom_ir_remap_t body_remap = {0};
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_initialize_remap(state, &body_remap));
  for (uint16_t i = 0; i < body_value_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
        &body_remap, body_source_block->arg_ids[i], body_values[i]));
  }

  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_move_block_body_to_end(
      state, body_source_block, yield_op, body_block, op->parent_op,
      &body_remap));

  loom_value_id_t* yielded_values = NULL;
  if (backedge && iter_args.count > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->lowering_arena, iter_args.count, sizeof(*yielded_values),
        (void**)&yielded_values));
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_resolve_values(
        &body_remap, loom_op_const_operands(yield_op), iter_args.count,
        yielded_values));
  }

  loom_value_id_t* initial_values = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      state->lowering_arena, (iree_host_size_t)1 + iter_args.count,
      sizeof(*initial_values), (void**)&initial_values));
  initial_values[0] = loom_scf_for_lower_bound(op);
  for (uint16_t i = 0; i < iter_args.count; ++i) {
    initial_values[i + 1] = iter_args.values[i];
  }
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_build_br(
      state, source_block, op->parent_op, header_block, initial_values,
      (uint16_t)(1 + iter_args.count), op->location));

  loom_builder_ip_t header_ip =
      loom_scf_to_cfg_set_block_end(state, header_block, op->parent_op);
  loom_op_t* compare_op = NULL;
  const loom_index_cmp_predicate_t predicate =
      loom_type_element_type(loom_module_value_type(
          state->module, loom_scf_for_lower_bound(op))) ==
              LOOM_SCALAR_TYPE_OFFSET
          ? LOOM_INDEX_CMP_PREDICATE_ULT
          : LOOM_INDEX_CMP_PREDICATE_SLT;
  iree_status_t status = loom_index_cmp_build(
      &state->rewriter->builder, predicate, header_iv,
      loom_scf_for_upper_bound(op), op->location, &compare_op);
  if (iree_status_is_ok(status)) {
    status = loom_cfg_cond_br_build(
        &state->rewriter->builder, loom_index_cmp_result(compare_op),
        body_block, exit_block ? exit_block : join_block, op->location,
        &compare_op);
  }
  loom_builder_restore(&state->rewriter->builder, header_ip);
  IREE_RETURN_IF_ERROR(status);

  if (exit_block) {
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_build_br(
        state, exit_block, op->parent_op, join_block, header_iter_args,
        op->result_count, op->location));
  }

  if (!backedge) {
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_move_exit(state, yield_op, &body_remap,
                                                   body_block, op->parent_op));
    return loom_scf_to_cfg_finish_loop(state, op, exit_values, insertion,
                                       out_block_insertion);
  }
  if (guard_increment) {
    // The body guard proves a strictly positive mathematical distance to the
    // upper bound. Its raw unsigned representation fits the carrier even when
    // a signed domain crosses zero. Only a step strictly smaller than that
    // distance reaches another body iteration without overflowing.
    loom_builder_ip_t guard_ip =
        loom_scf_to_cfg_set_block_end(state, body_block, op->parent_op);
    loom_op_t* distance_op = NULL;
    status = loom_index_sub_build(
        &state->rewriter->builder, loom_scf_for_upper_bound(op), body_iv,
        loom_module_value_type(state->module, body_iv), op->location,
        &distance_op);
    loom_op_t* continue_op = NULL;
    if (iree_status_is_ok(status)) {
      status = loom_index_cmp_build(
          &state->rewriter->builder, LOOM_INDEX_CMP_PREDICATE_ULT,
          loom_scf_for_step(op), loom_index_sub_result(distance_op),
          op->location, &continue_op);
    }
    if (iree_status_is_ok(status)) {
      status = loom_cfg_cond_br_build(
          &state->rewriter->builder, loom_index_cmp_result(continue_op),
          advance_block, final_yield_block ? final_yield_block : join_block,
          yield_op->location, &continue_op);
    }
    loom_builder_restore(&state->rewriter->builder, guard_ip);
    IREE_RETURN_IF_ERROR(status);
    if (final_yield_block) {
      IREE_RETURN_IF_ERROR(loom_scf_to_cfg_build_br(
          state, final_yield_block, op->parent_op, join_block, yielded_values,
          op->result_count, yield_op->location));
    }
  }

  loom_builder_ip_t body_ip =
      loom_scf_to_cfg_set_block_end(state, advance_block, op->parent_op);
  loom_op_t* next_iv_op = NULL;
  status = loom_index_add_build(
      &state->rewriter->builder, body_iv, loom_scf_for_step(op),
      loom_module_value_type(state->module, loom_scf_for_lower_bound(op)),
      op->location, &next_iv_op);
  loom_builder_restore(&state->rewriter->builder, body_ip);
  IREE_RETURN_IF_ERROR(status);

  loom_value_id_t* backedge_values = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      state->lowering_arena, (iree_host_size_t)1 + iter_args.count,
      sizeof(*backedge_values), (void**)&backedge_values));
  backedge_values[0] = loom_index_add_result(next_iv_op);
  for (uint16_t i = 0; i < iter_args.count; ++i) {
    backedge_values[i + 1] = yielded_values[i];
  }
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_build_br(
      state, advance_block, op->parent_op, header_block, backedge_values,
      (uint16_t)(1 + iter_args.count), yield_op->location));

  return loom_scf_to_cfg_finish_loop(state, op, exit_values, insertion,
                                     out_block_insertion);
}

//===----------------------------------------------------------------------===//
// scf.while
//===----------------------------------------------------------------------===//

static iree_status_t loom_scf_to_cfg_lower_while(
    loom_scf_to_cfg_state_t* state, loom_op_t* op,
    loom_scf_to_cfg_block_insertion_t* out_block_insertion) {
  iree_arena_reset(state->lowering_arena);

  loom_block_t* before_source_block = NULL;
  loom_op_t* condition_op = NULL;
  loom_scf_to_cfg_read_single_block_region(loom_scf_while_before(op),
                                           &before_source_block, &condition_op);
  loom_block_t* after_source_block = NULL;
  loom_op_t* yield_op = NULL;
  loom_scf_to_cfg_read_single_block_region(loom_scf_while_after(op),
                                           &after_source_block, &yield_op);
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_verify_op_preconditions(state, op));

  loom_value_slice_t iter_args = loom_scf_while_iter_args(op);
  const bool has_condition = loom_scf_condition_isa(condition_op);

  loom_block_t* source_block = op->parent_block;
  loom_scf_to_cfg_block_insertion_t insertion =
      loom_scf_to_cfg_begin_block_insertion(source_block);

  loom_block_t* before_block = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scf_to_cfg_insert_block(state, &insertion, &before_block));
  loom_block_t* after_block = NULL;
  if (has_condition) {
    IREE_RETURN_IF_ERROR(
        loom_scf_to_cfg_insert_block(state, &insertion, &after_block));
  }
  loom_block_t* exit_block = NULL;
  if (has_condition && op->result_count > 0) {
    IREE_RETURN_IF_ERROR(
        loom_scf_to_cfg_insert_block(state, &insertion, &exit_block));
  }
  loom_block_t* join_block = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scf_to_cfg_insert_block(state, &insertion, &join_block));

  loom_value_id_t* join_args = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_define_remapped_block_args(
      state, join_block, loom_op_const_results(op), op->result_count,
      &join_args));
  const loom_value_id_t* exit_values = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_materialize_integer_facts(
      state, join_block, op->parent_op, loom_op_const_results(op), join_args,
      op->result_count, UINT16_MAX, NULL, 0, op->location, &exit_values));
  IREE_RETURN_IF_ERROR(
      loom_scf_to_cfg_move_tail_after_op(state, op, join_block));

  loom_value_id_t* before_args = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_define_remapped_block_args(
      state, before_block, before_source_block->arg_ids, iter_args.count,
      &before_args));
  const loom_value_id_t* before_values = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_materialize_integer_facts(
      state, before_block, op->parent_op, before_source_block->arg_ids,
      before_args, iter_args.count, UINT16_MAX, NULL, 0, op->location,
      &before_values));

  loom_ir_remap_t before_remap = {0};
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_initialize_remap(state, &before_remap));
  for (uint16_t i = 0; i < iter_args.count; ++i) {
    IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
        &before_remap, before_source_block->arg_ids[i], before_values[i]));
  }
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_move_block_body_to_end(
      state, before_source_block, condition_op, before_block, op->parent_op,
      &before_remap));

  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_build_br(
      state, source_block, op->parent_op, before_block, iter_args.values,
      iter_args.count, op->location));
  if (!has_condition) {
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_move_exit(
        state, condition_op, &before_remap, before_block, op->parent_op));
    return loom_scf_to_cfg_finish_loop(state, op, exit_values, insertion,
                                       out_block_insertion);
  }
  loom_value_slice_t forwarded = loom_scf_condition_forwarded(condition_op);
  loom_value_id_t condition_value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_ir_remap_resolve_value(
      &before_remap, loom_scf_condition_condition(condition_op),
      &condition_value));
  loom_value_id_t* forwarded_values = NULL;
  if (forwarded.count > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->lowering_arena, forwarded.count, sizeof(*forwarded_values),
        (void**)&forwarded_values));
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_resolve_values(
        &before_remap, forwarded.values, forwarded.count, forwarded_values));
  }

  loom_ir_remap_t after_remap = {0};
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_initialize_remap(state, &after_remap));
  const loom_value_id_t* after_values = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_materialize_integer_facts(
      state, after_block, op->parent_op, after_source_block->arg_ids,
      forwarded_values, forwarded.count, UINT16_MAX, NULL, 0, op->location,
      &after_values));
  for (uint16_t i = 0; i < forwarded.count; ++i) {
    IREE_RETURN_IF_ERROR(loom_ir_remap_map_value(
        &after_remap, after_source_block->arg_ids[i], after_values[i]));
  }
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_move_block_body_to_end(
      state, after_source_block, yield_op, after_block, op->parent_op,
      &after_remap));

  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_build_cond_br(
      state, before_block, op->parent_op, condition_value, after_block,
      exit_block ? exit_block : join_block, condition_op->location));
  if (exit_block) {
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_build_br(
        state, exit_block, op->parent_op, join_block, forwarded_values,
        op->result_count, condition_op->location));
  }
  if (!loom_scf_yield_isa(yield_op)) {
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_move_exit(
        state, yield_op, &after_remap, after_block, op->parent_op));
    return loom_scf_to_cfg_finish_loop(state, op, exit_values, insertion,
                                       out_block_insertion);
  }
  loom_value_id_t* yielded_values = NULL;
  if (yield_op->operand_count > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->lowering_arena, yield_op->operand_count, sizeof(*yielded_values),
        (void**)&yielded_values));
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_resolve_values(
        &after_remap, loom_op_const_operands(yield_op), yield_op->operand_count,
        yielded_values));
  }

  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_build_br(
      state, after_block, op->parent_op, before_block, yielded_values,
      yield_op->operand_count, yield_op->location));

  return loom_scf_to_cfg_finish_loop(state, op, exit_values, insertion,
                                     out_block_insertion);
}

//===----------------------------------------------------------------------===//
// scf.switch
//===----------------------------------------------------------------------===//

static iree_status_t loom_scf_to_cfg_build_switch_dispatch(
    loom_scf_to_cfg_state_t* state, loom_op_t* op, loom_block_t* block,
    int64_t case_key, loom_block_t* true_dest, loom_block_t* false_dest) {
  loom_builder_ip_t saved_ip =
      loom_scf_to_cfg_set_block_end(state, block, op->parent_op);
  if (block == op->parent_block) {
    loom_builder_set_before(&state->rewriter->builder, op);
  }

  loom_op_t* key_op = NULL;
  iree_status_t status = loom_index_constant_build(
      &state->rewriter->builder, loom_attr_i64(case_key),
      loom_module_value_type(state->module, loom_scf_switch_selector(op)),
      op->location, &key_op);
  loom_op_t* cmp_op = NULL;
  if (iree_status_is_ok(status)) {
    status = loom_index_cmp_build(
        &state->rewriter->builder, LOOM_INDEX_CMP_PREDICATE_EQ,
        loom_scf_switch_selector(op), loom_index_constant_result(key_op),
        op->location, &cmp_op);
  }
  loom_op_t* cond_br_op = NULL;
  if (iree_status_is_ok(status)) {
    status = loom_cfg_cond_br_build(&state->rewriter->builder,
                                    loom_index_cmp_result(cmp_op), true_dest,
                                    false_dest, op->location, &cond_br_op);
  }

  loom_builder_restore(&state->rewriter->builder, saved_ip);
  return status;
}

static iree_status_t loom_scf_to_cfg_lower_switch(
    loom_scf_to_cfg_state_t* state, loom_op_t* op,
    loom_scf_to_cfg_block_insertion_t* out_block_insertion) {
  iree_arena_reset(state->lowering_arena);

  loom_attribute_t case_keys_attr = loom_scf_switch_case_keys(op);
  loom_region_slice_t case_regions = loom_scf_switch_case_regions(op);
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_verify_op_preconditions(state, op));

  loom_block_t* source_block = op->parent_block;
  loom_scf_to_cfg_block_insertion_t insertion =
      loom_scf_to_cfg_begin_block_insertion(source_block);

  loom_block_t** dispatch_blocks = NULL;
  iree_host_size_t dispatch_block_count =
      case_regions.count > 1 ? (iree_host_size_t)(case_regions.count - 1) : 0;
  if (dispatch_block_count > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->lowering_arena, dispatch_block_count, sizeof(*dispatch_blocks),
        (void**)&dispatch_blocks));
    for (iree_host_size_t i = 0; i < dispatch_block_count; ++i) {
      IREE_RETURN_IF_ERROR(
          loom_scf_to_cfg_insert_block(state, &insertion, &dispatch_blocks[i]));
    }
  }

  loom_block_t** case_blocks = NULL;
  if (case_regions.count > 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(state->lowering_arena, case_regions.count,
                                  sizeof(*case_blocks), (void**)&case_blocks));
    for (uint8_t i = 0; i < case_regions.count; ++i) {
      IREE_RETURN_IF_ERROR(
          loom_scf_to_cfg_insert_block(state, &insertion, &case_blocks[i]));
    }
  }
  loom_block_t* default_block = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scf_to_cfg_insert_block(state, &insertion, &default_block));
  loom_block_t* join_block = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scf_to_cfg_insert_block(state, &insertion, &join_block));
  IREE_RETURN_IF_ERROR(
      loom_scf_to_cfg_move_tail_after_op(state, op, join_block));

  loom_value_id_t* join_args = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_define_remapped_block_args(
      state, join_block, loom_op_const_results(op), op->result_count,
      &join_args));

  for (uint8_t i = 0; i < case_regions.count; ++i) {
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_move_arm(
        state, op, case_regions.regions[i], case_blocks[i], join_block));
  }
  IREE_RETURN_IF_ERROR(
      loom_scf_to_cfg_move_arm(state, op, loom_scf_switch_default_region(op),
                               default_block, join_block));

  if (case_regions.count == 0) {
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_build_br(state, source_block,
                                                  op->parent_op, default_block,
                                                  NULL, 0, op->location));
  } else {
    for (uint8_t i = 0; i < case_regions.count; ++i) {
      loom_block_t* dispatch_block =
          i == 0 ? source_block : dispatch_blocks[i - 1];
      loom_block_t* false_dest = (uint8_t)(i + 1) < case_regions.count
                                     ? dispatch_blocks[i]
                                     : default_block;
      IREE_RETURN_IF_ERROR(loom_scf_to_cfg_build_switch_dispatch(
          state, op, dispatch_block, case_keys_attr.i64_array[i],
          case_blocks[i], false_dest));
    }
  }

  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_replace_results(state, op, join_args));
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(state->rewriter, op));
  ++state->statistics->switches_lowered;
  *out_block_insertion = insertion;
  iree_arena_reset(state->lowering_arena);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Frontier traversal
//===----------------------------------------------------------------------===//

static bool loom_scf_to_cfg_classify_op(
    const loom_scf_to_cfg_state_t* state, loom_op_t* op,
    loom_scf_to_cfg_lowering_kind_t* out_lowering_kind) {
  switch (op->kind) {
    case LOOM_OP_FUNC_EXIT:
      if (op->parent_block->parent_region !=
          loom_func_like_body(state->function)) {
        return false;
      }
      *out_lowering_kind = LOOM_SCF_TO_CFG_LOWERING_EXIT;
      return true;
    case LOOM_OP_SCF_TRY:
      *out_lowering_kind = LOOM_SCF_TO_CFG_LOWERING_TRY;
      return true;
    case LOOM_OP_SCF_IF:
      *out_lowering_kind = LOOM_SCF_TO_CFG_LOWERING_IF;
      return true;
    case LOOM_OP_SCF_FOR:
      *out_lowering_kind = LOOM_SCF_TO_CFG_LOWERING_FOR;
      return true;
    case LOOM_OP_SCF_WHILE:
      *out_lowering_kind = LOOM_SCF_TO_CFG_LOWERING_WHILE;
      return true;
    case LOOM_OP_SCF_SWITCH:
      *out_lowering_kind = LOOM_SCF_TO_CFG_LOWERING_SWITCH;
      return true;
    default:
      return false;
  }
}

static iree_status_t loom_scf_to_cfg_collect_child_regions(
    loom_scf_to_cfg_state_t* state, loom_op_t* op) {
  const loom_op_vtable_t* vtable = loom_op_vtable(state->module, op);
  loom_region_t** regions = loom_op_regions(op);
  for (uint8_t i = 0; i < op->region_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_region_stack_push(
        state->pass->arena, &state->region_stack, regions[i],
        loom_op_vtable_region_descriptor(vtable, i)));
  }
  return iree_ok_status();
}

static iree_status_t loom_scf_to_cfg_collect_block_frontier(
    loom_scf_to_cfg_state_t* state, loom_block_t* block,
    const loom_region_descriptor_t* region_descriptor) {
  loom_op_t* op = NULL;
  loom_block_for_each_op(block, op) {
    if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
      continue;
    }
    loom_scf_to_cfg_lowering_kind_t lowering_kind;
    if (loom_scf_to_cfg_classify_op(state, op, &lowering_kind)) {
      if (lowering_kind != LOOM_SCF_TO_CFG_LOWERING_EXIT && region_descriptor &&
          iree_any_bit_set(region_descriptor->flags,
                           LOOM_REGION_SINGLE_BLOCK)) {
        IREE_RETURN_IF_ERROR(
            loom_scf_to_cfg_emit(state, op, LOOM_ERR_STRUCTURE_066));
        continue;
      }
      IREE_RETURN_IF_ERROR(loom_scf_to_cfg_frontier_push(
          state->pass->arena, &state->frontier, op, lowering_kind));
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_collect_child_regions(state, op));
  }
  return iree_ok_status();
}

static iree_status_t loom_scf_to_cfg_collect_frontier(
    loom_scf_to_cfg_state_t* state, loom_func_like_t function) {
  loom_region_t* body = loom_func_like_body(function);
  if (!body) {
    return iree_ok_status();
  }

  state->region_stack.count = 0;
  state->frontier.count = 0;
  IREE_RETURN_IF_ERROR(loom_scf_to_cfg_region_stack_push(
      state->pass->arena, &state->region_stack, body,
      loom_func_like_body_region_descriptor(state->module, function)));

  while (true) {
    const loom_scf_to_cfg_region_entry_t region_entry =
        loom_scf_to_cfg_region_stack_pop(&state->region_stack);
    if (!region_entry.region || loom_pass_has_error_diagnostics(state->pass)) {
      break;
    }
    loom_block_t* block = NULL;
    loom_region_for_each_block(region_entry.region, block) {
      IREE_RETURN_IF_ERROR(loom_scf_to_cfg_collect_block_frontier(
          state, block, region_entry.descriptor));
    }
  }

  return iree_ok_status();
}

static iree_status_t loom_scf_to_cfg_order_region_blocks(
    loom_scf_to_cfg_state_t* state,
    const loom_scf_to_cfg_frontier_entry_t* entries,
    iree_host_size_t entry_count) {
  loom_region_t* region =
      entries[0].block_insertion.source_block->parent_region;
  iree_host_size_t appended_block_count = 0;
  for (iree_host_size_t i = 0; i < entry_count; ++i) {
    appended_block_count += entries[i].block_insertion.block_count;
  }
  uint16_t original_block_count =
      (uint16_t)(region->block_count - appended_block_count);

  iree_arena_reset(state->lowering_arena);
  loom_block_t** ordered_blocks = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      state->lowering_arena, region->block_count, sizeof(*ordered_blocks),
      (void**)&ordered_blocks));

  iree_host_size_t entry_index = 0;
  uint16_t ordered_block_count = 0;
  for (uint16_t i = 0; i < original_block_count; ++i) {
    loom_block_t* original_block = region->blocks[i];
    ordered_blocks[ordered_block_count++] = original_block;
    while (entry_index < entry_count &&
           entries[entry_index].block_insertion.source_block ==
               original_block) {
      const loom_scf_to_cfg_block_insertion_t* insertion =
          &entries[entry_index++].block_insertion;
      memcpy(&ordered_blocks[ordered_block_count],
             &region->blocks[insertion->first_appended_index],
             insertion->block_count * sizeof(*ordered_blocks));
      ordered_block_count += insertion->block_count;
    }
  }

  // Frontier collection and generated block ranges establish this packed
  // permutation. Guard the memory join where violating either producer
  // contract would otherwise leave an uninitialized block-table entry.
  IREE_ASSERT(entry_index == entry_count);
  IREE_ASSERT(ordered_block_count == region->block_count);
  memcpy(region->blocks, ordered_blocks,
         region->block_count * sizeof(*region->blocks));
  for (uint16_t i = 0; i < region->block_count; ++i) {
    region->blocks[i]->region_index = i;
  }
  iree_arena_reset(state->lowering_arena);
  return iree_ok_status();
}

static iree_status_t loom_scf_to_cfg_order_frontier_blocks(
    loom_scf_to_cfg_state_t* state) {
  iree_host_size_t range_start = 0;
  while (range_start < state->frontier.count) {
    loom_region_t* region = state->frontier.entries[range_start]
                                .block_insertion.source_block->parent_region;
    iree_host_size_t range_end = range_start + 1;
    while (range_end < state->frontier.count &&
           state->frontier.entries[range_end]
                   .block_insertion.source_block->parent_region == region) {
      ++range_end;
    }
    IREE_RETURN_IF_ERROR(loom_scf_to_cfg_order_region_blocks(
        state, &state->frontier.entries[range_start], range_end - range_start));
    range_start = range_end;
  }
  return iree_ok_status();
}

static iree_status_t loom_scf_to_cfg_prepare_frontier(
    loom_scf_to_cfg_state_t* state) {
  bool refreshed = false;
  for (iree_host_size_t i = 0; i < state->frontier.count; ++i) {
    loom_scf_to_cfg_frontier_entry_t* entry = &state->frontier.entries[i];
    const bool counted = entry->lowering_kind == LOOM_SCF_TO_CFG_LOWERING_FOR;
    if (!counted && entry->lowering_kind != LOOM_SCF_TO_CFG_LOWERING_WHILE) {
      continue;
    }
    if (state->source_facts) {
      if (!counted) {
        continue;
      }
      entry->for_control = loom_scf_to_cfg_for_control(state, entry->op);
      // Protected exits are connected after the frontier finishes. Solving
      // a partially connected CFG would discard live arms and loop domains.
      if (state->raises || refreshed ||
          (entry->for_control & LOOM_SCF_TO_CFG_FOR_POSITIVE_STEP)) {
        continue;
      }
    }
    // If the structured snapshot could not prove a positive stride, give
    // the projected CFG one opportunity to establish it for this frontier.
    if (state->rewriter->flags & LOOM_REWRITER_FLAG_CHANGED) {
      loom_pass_value_fact_owner_invalidate(state->pass->value_facts);
    }
    loom_value_fact_table_t* facts = NULL;
    IREE_RETURN_IF_ERROR(loom_pass_value_facts_acquire(
        state->pass, state->module,
        loom_pass_value_fact_scope_function_for_target(
            state->function, loom_target_function_version_target_facts(
                                 state->pass->function_version)),
        &facts));
    state->source_facts = facts;
    refreshed = true;
    if (counted) {
      entry->for_control = loom_scf_to_cfg_for_control(state, entry->op);
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_scf_to_cfg_lower_frontier(
    loom_scf_to_cfg_state_t* state) {
  // Lower from the lexical tail so each block split moves only the already
  // lowered continuation instead of repeatedly moving every later operation.
  for (iree_host_size_t i = state->frontier.count; i > 0; --i) {
    loom_scf_to_cfg_frontier_entry_t* entry = &state->frontier.entries[i - 1];
    switch (entry->lowering_kind) {
      case LOOM_SCF_TO_CFG_LOWERING_EXIT: {
        IREE_RETURN_IF_ERROR(loom_scf_to_cfg_lower_exit(
            state, entry->op, &entry->block_insertion));
        break;
      }
      case LOOM_SCF_TO_CFG_LOWERING_TRY: {
        IREE_RETURN_IF_ERROR(loom_scf_to_cfg_lower_try(
            state, entry->op, &entry->block_insertion));
        break;
      }
      case LOOM_SCF_TO_CFG_LOWERING_IF: {
        IREE_RETURN_IF_ERROR(loom_scf_to_cfg_lower_if(state, entry->op,
                                                      &entry->block_insertion));
        break;
      }
      case LOOM_SCF_TO_CFG_LOWERING_FOR: {
        IREE_RETURN_IF_ERROR(loom_scf_to_cfg_lower_for(
            state, entry->op, entry->for_control, &entry->block_insertion));
        break;
      }
      case LOOM_SCF_TO_CFG_LOWERING_WHILE: {
        IREE_RETURN_IF_ERROR(loom_scf_to_cfg_lower_while(
            state, entry->op, &entry->block_insertion));
        break;
      }
      case LOOM_SCF_TO_CFG_LOWERING_SWITCH: {
        IREE_RETURN_IF_ERROR(loom_scf_to_cfg_lower_switch(
            state, entry->op, &entry->block_insertion));
        break;
      }
    }
    if (loom_pass_has_error_diagnostics(state->pass)) {
      break;
    }
  }
  return loom_pass_has_error_diagnostics(state->pass)
             ? iree_ok_status()
             : loom_scf_to_cfg_order_frontier_blocks(state);
}

iree_status_t loom_scf_to_cfg_run(loom_pass_t* pass, loom_module_t* module,
                                  loom_func_like_t function) {
  if (!loom_func_like_body(function)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_require_normal_exits(pass, module, loom_func_like_body(function)));
  if (loom_pass_has_error_diagnostics(pass)) {
    return iree_ok_status();
  }

  return loom_scf_to_cfg_expand(pass, module, function, NULL, NULL);
}

iree_status_t loom_scf_to_cfg_expand(
    loom_pass_t* pass, loom_module_t* module, loom_func_like_t function,
    loom_raise_plan_t* plan, const loom_value_fact_table_t* source_facts) {
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, pass->arena);

  iree_arena_allocator_t lowering_arena = {0};
  iree_arena_initialize(pass->arena->block_pool, &lowering_arena);

  loom_scf_to_cfg_state_t state = {
      .pass = pass,
      .function = function,
      .statistics = loom_scf_to_cfg_statistics(pass),
      .raises = plan,
      .module = module,
      .rewriter = &rewriter,
      .lowering_arena = &lowering_arena,
      .source_facts = source_facts,
  };
  iree_status_t status =
      loom_scf_to_cfg_region_stack_initialize(pass->arena, &state.region_stack);
  loom_scf_to_cfg_frontier_initialize(&state.frontier);

  while (iree_status_is_ok(status) && !loom_pass_has_error_diagnostics(pass)) {
    status = loom_scf_to_cfg_collect_frontier(&state, function);
    if (!iree_status_is_ok(status) || state.frontier.count == 0) {
      break;
    }
    status = loom_scf_to_cfg_prepare_frontier(&state);
    if (!iree_status_is_ok(status)) {
      break;
    }
    status = loom_scf_to_cfg_lower_frontier(&state);
    if (!iree_status_is_ok(status)) {
      break;
    }
  }
  if (rewriter.flags & LOOM_REWRITER_FLAG_CHANGED) {
    loom_pass_value_fact_owner_invalidate(pass->value_facts);
    if (iree_status_is_ok(status)) {
      loom_pass_mark_changed(pass);
    }
  }
  loom_rewriter_deinitialize(&rewriter);
  iree_arena_deinitialize(&lowering_arena);
  return status;
}
