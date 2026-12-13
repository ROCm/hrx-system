// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/rematerialization.h"

#include <string.h>

#include "loom/codegen/low/allocation/live_range.h"
#include "loom/codegen/low/allocation/storage.h"
#include "loom/codegen/low/descriptor_traits.h"
#include "loom/codegen/low/diagnostics.h"
#include "loom/codegen/low/register_requirements.h"
#include "loom/codegen/low/rematerialization_facts.h"
#include "loom/codegen/low/representation_binding.h"
#include "loom/codegen/low/schedule/types.h"
#include "loom/codegen/low/storage_identity.h"
#include "loom/codegen/low/storage_relation.h"
#include "loom/codegen/low/target_binding.h"
#include "loom/error/error_catalog.h"
#include "loom/error/parameter.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ir/structural_hash.h"
#include "loom/ops/low/capture.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/rewrite/materialize.h"
#include "loom/rewrite/remap.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/registers.h"
#include "loom/util/adaptive_sort.h"

static iree_status_t loom_low_rematerialization_reserve_values(
    iree_host_size_t required_bit_count, iree_arena_allocator_t* arena,
    iree_bitmap_t* values) {
  const iree_host_size_t required_word_count =
      iree_bitmap_calculate_words(required_bit_count);
  iree_host_size_t word_capacity =
      iree_bitmap_calculate_words(values->bit_count);
  if (required_word_count > word_capacity) {
    const iree_host_size_t old_word_count = word_capacity;
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        arena, old_word_count, required_word_count, sizeof(*values->words),
        &word_capacity, (void**)&values->words));
    memset(values->words + old_word_count, 0,
           (word_capacity - old_word_count) * sizeof(*values->words));
    values->bit_count = word_capacity * IREE_BITMAP_BITS_PER_WORD;
  }
  return iree_ok_status();
}

static loom_low_value_rematerialization_result_t
loom_low_value_rematerialization_result_empty(void) {
  return (loom_low_value_rematerialization_result_t){
      .value_id = LOOM_VALUE_ID_INVALID,
  };
}

static void loom_low_rematerialization_accumulate_result(
    const loom_low_value_rematerialization_result_t* result,
    loom_low_rematerialization_batch_result_t* batch) {
  if (result->rewritten_operand_count != 0 ||
      result->retained_placement_count != 0) {
    ++batch->repaired_value_count;
  }
  batch->cloned_packet_count += result->cloned_packet_count;
  batch->rewritten_operand_count += result->rewritten_operand_count;
  batch->retained_placement_count += result->retained_placement_count;
}

static bool loom_low_allocation_failure_is_rematerializable_pressure(
    const loom_low_allocation_failure_t* failure) {
  return loom_low_allocation_failure_is_present(failure) &&
         (iree_string_view_equal(failure->failure_code,
                                 IREE_SV("unspillable-register-exhausted")) ||
          iree_string_view_equal(failure->failure_code,
                                 IREE_SV("spill-traffic-register-exhausted")));
}

typedef struct loom_low_rematerialization_recipe_t {
  // Selected producer results in reverse dependency and consumption order.
  // Each operation appears once, even when several of its results are used.
  loom_value_id_t* values;
  // Number of distinct producers in the recipe.
  iree_host_size_t packet_count;
  // Number of results defined by all recipe operations, including siblings.
  iree_host_size_t result_count;
  // Whether cloning the recipe would add a use of a register-required value.
  bool has_required_external_input;
  // Whether the recipe followed an optional descriptor source edge.
  bool followed_explicit_source;
} loom_low_rematerialization_recipe_t;

typedef enum loom_low_rematerialization_action_e {
  LOOM_LOW_REMATERIALIZATION_ACTION_NONE = 0,
  LOOM_LOW_REMATERIALIZATION_ACTION_RETAIN_PLACEMENT,
  LOOM_LOW_REMATERIALIZATION_ACTION_CLONE,
} loom_low_rematerialization_action_t;

// One prepared value repair. Its recipe and captured uses remain valid until
// application rewrites IR; placement retention leaves the snapshot unchanged.
typedef struct loom_low_rematerialization_plan_t {
  // Complete producer recipe to recreate for each user.
  loom_low_rematerialization_recipe_t recipe;
  // Existing uses captured once before deciding whether mutation is required.
  const loom_use_t* uses;
  // Number of captured operand uses.
  uint32_t use_count;
  // Repair selected by recipe eligibility and source/scheduled placement.
  loom_low_rematerialization_action_t action;
} loom_low_rematerialization_plan_t;

static bool loom_low_rematerialization_is_tied_source(const loom_op_t* op,
                                                      uint16_t operand_index) {
  const loom_tied_result_t* ties = loom_op_tied_results(op);
  for (uint16_t i = 0; i < op->tied_result_count; ++i) {
    if (ties[i].operand_index == operand_index) {
      return true;
    }
  }
  return false;
}

static loom_op_t* loom_low_rematerialization_recipe_op(
    const loom_module_t* module,
    const loom_low_rematerialization_recipe_t* recipe, iree_host_size_t index) {
  return loom_value_def_op(loom_module_value(module, recipe->values[index]));
}

enum { LOOM_LOW_REMATERIALIZATION_VALUE_COLLECTED = 1u << 6 };

enum loom_low_rematerialization_storage_flag_bits_e {
  // This physical owner has a required alias or destructive result.
  LOOM_LOW_REMATERIALIZATION_STORAGE_SHARED = 1u << 0,
  // A join may rebind this physical register through another incoming edge.
  LOOM_LOW_REMATERIALIZATION_STORAGE_REBOUND = 1u << 1,
  // Multiple SSA names observe one version of the register contents.
  LOOM_LOW_REMATERIALIZATION_CONTENT_SHARED = 1u << 2,
  // A consuming use of any name ends ownership of this version.
  LOOM_LOW_REMATERIALIZATION_CONTENT_CONSUMED = 1u << 3,
};

// Immutable producer facts for one consumer-first repair batch. Rewrites may
// change uses, but cannot change an unprocessed producer's original inputs.
// New clones never join this domain; they already have private placement.
typedef struct loom_low_rematerialization_facts_t {
  // Module whose ordinal scratch is leased until the batch finishes.
  loom_module_t* module;
  // Target descriptor contract for explicit producer recipe edges.
  const loom_low_resolved_target_t* target;
  // Borrowed original function-local value IDs, also used to release the lease.
  const loom_value_id_t* value_ids;
  // Number of entries in the borrowed local value domain.
  iree_host_size_t value_count;
  // Borrowed canonical required storage owners, or NULL for independent values.
  const loom_value_ordinal_t* storage_origins;
  // Canonical content owners in the original domain, if storage is shared.
  const loom_value_ordinal_t* content_origins;
  // Rebinding by physical owner and consuming uses by content owner.
  uint8_t* storage_flags;
  // Borrowed structural register requirements in the original value domain.
  const loom_low_register_requirement_t* register_requirements;
  // Allocation's retained definition order, or NULL when repairing a schedule
  // that has not reached allocation.
  const loom_liveness_analysis_t* liveness;
  // Retained CFG preorder for ordering producers across blocks.
  const loom_cfg_graph_t* cfg_graph;
  // Function body owning the original value definitions.
  const loom_region_t* region;
  // Eligibility, closed-materialization, and recipe-membership bits per
  // ordinal.
  uint8_t* value_flags;
  // Whether this batch replaces spill reloads with constant initialization.
  bool reconstruct_constants;
} loom_low_rematerialization_facts_t;

static void loom_low_rematerialization_facts_release(
    loom_low_rematerialization_facts_t* facts) {
  for (iree_host_size_t i = 0; i < facts->value_count; ++i) {
    loom_module_value_ordinal_scratch_clear(facts->module, facts->value_ids[i]);
  }
  loom_module_value_ordinal_scratch_release(facts->module);
}

static loom_value_ordinal_t loom_low_rematerialization_ordinal(
    const loom_low_rematerialization_facts_t* facts, loom_value_id_t value_id) {
  return loom_module_value_ordinal_scratch_lookup(facts->module, value_id);
}

// A required block argument with one incoming value preserves its contents.
// Distinct incoming values can rebind its register without consuming an SSA
// value. Self edges carry the current contents through unchanged.
static loom_value_ordinal_t loom_low_rematerialization_forwarded_input(
    const loom_low_rematerialization_facts_t* facts, const loom_value_t* value,
    loom_value_ordinal_t ordinal) {
  const loom_block_t* block = loom_value_def_block(value);
  if (block->region_index == 0) {
    return ordinal;
  }
  if (block->parent_region != facts->region) {
    // The retained predecessor index only covers the immediate function CFG.
    return LOOM_VALUE_ORDINAL_INVALID;
  }
  const loom_cfg_graph_t* graph = facts->cfg_graph;
  const loom_cfg_edge_index_span_t predecessors =
      loom_cfg_graph_predecessor_edges(graph, block->region_index);
  loom_value_ordinal_t source = ordinal;
  bool required = false;
  bool distinct = false;
  for (iree_host_size_t i = 0; i < predecessors.count; ++i) {
    const loom_cfg_edge_info_t* edge =
        loom_cfg_graph_edge(graph, predecessors.values[i]);
    const loom_value_ordinal_t input = loom_low_rematerialization_ordinal(
        facts, loom_direct_branch_args(edge->terminator)
                   .values[loom_value_def_index(value)]);
    if (input == ordinal) {
      continue;
    }
    required |=
        facts->storage_origins[input] == facts->storage_origins[ordinal];
    distinct |= source != ordinal && source != input;
    source = input;
  }
  // An ordinary block argument starts independent ownership even when its
  // uses introduce a downstream storage alias.
  if (!required) {
    return ordinal;
  }
  return distinct ? LOOM_VALUE_ORDINAL_INVALID : source;
}

// A physical register may hold several versions of its contents. Each
// destructive result starts a fresh version. Nonwriting aliases observe the
// same version, including any consuming uses through a sibling. Refine the
// function model's required storage components once, before cloning any use.
static iree_status_t loom_low_rematerialization_classify_inputs(
    loom_low_rematerialization_facts_t* facts, iree_arena_allocator_t* arena) {
  if (facts->storage_origins == NULL) {
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, facts->value_count, sizeof(*facts->storage_flags),
      (void**)&facts->storage_flags));
  memset(facts->storage_flags, 0, facts->value_count);
  loom_value_ordinal_t* contents = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, facts->value_count, sizeof(*contents), (void**)&contents));
  for (loom_value_ordinal_t i = 0; i < facts->value_count; ++i) {
    contents[i] = i;
    if (facts->storage_origins[i] != i) {
      facts->storage_flags[facts->storage_origins[i]] |=
          LOOM_LOW_REMATERIALIZATION_STORAGE_SHARED;
    }
  }
  for (loom_value_ordinal_t i = 0; i < facts->value_count; ++i) {
    const loom_value_ordinal_t storage = facts->storage_origins[i];
    if (!iree_any_bit_set(facts->storage_flags[storage],
                          LOOM_LOW_REMATERIALIZATION_STORAGE_SHARED)) {
      continue;
    }
    const loom_value_t* value =
        loom_module_value(facts->module, facts->value_ids[i]);
    loom_value_ordinal_t source;
    if (loom_value_is_block_arg(value)) {
      source = loom_low_rematerialization_forwarded_input(facts, value, i);
      if (source == LOOM_VALUE_ORDINAL_INVALID) {
        facts->storage_flags[storage] |=
            LOOM_LOW_REMATERIALIZATION_STORAGE_REBOUND;
        continue;
      }
    } else {
      const loom_value_id_t input = loom_low_capture_identity_source(value);
      if (input == LOOM_VALUE_ID_INVALID) {
        continue;
      }
      source = loom_low_rematerialization_ordinal(facts, input);
    }
    contents[i] = loom_low_storage_identity_origin(contents, source);
  }

  for (loom_value_ordinal_t i = 0; i < facts->value_count; ++i) {
    const loom_value_ordinal_t content =
        loom_low_storage_identity_origin(contents, i);
    if (content != i) {
      facts->storage_flags[content] |=
          LOOM_LOW_REMATERIALIZATION_CONTENT_SHARED;
    }
    if (iree_any_bit_set(facts->value_flags[i],
                         LOOM_LOW_REMATERIALIZATION_VALUE_CONSUMED)) {
      facts->storage_flags[content] |=
          LOOM_LOW_REMATERIALIZATION_CONTENT_CONSUMED;
    }
  }
  facts->content_origins = contents;
  return iree_ok_status();
}

// Clones only add reads of external inputs. The original proof for shared
// contents survives those reads. Owner replacement still checks live uses.
static bool loom_low_rematerialization_capture_is_stable(
    const loom_low_rematerialization_facts_t* facts,
    loom_value_ordinal_t ordinal, bool replacing_owner) {
  const loom_value_id_t value_id = facts->value_ids[ordinal];
  if (facts->storage_flags != NULL) {
    if (iree_any_bit_set(facts->storage_flags[facts->storage_origins[ordinal]],
                         LOOM_LOW_REMATERIALIZATION_STORAGE_REBOUND)) {
      return false;
    }
    const uint8_t flags = facts->storage_flags[facts->content_origins[ordinal]];
    if (iree_any_bit_set(flags, LOOM_LOW_REMATERIALIZATION_CONTENT_SHARED)) {
      if (replacing_owner ||
          iree_any_bit_set(flags,
                           LOOM_LOW_REMATERIALIZATION_CONTENT_CONSUMED)) {
        return false;
      }
      // A proof about register bits cannot extend a managed lifetime.
      const loom_type_t type = loom_module_value_type(facts->module, value_id);
      const loom_low_reg_class_t* register_class =
          &facts->target->descriptor_set
               ->reg_classes[loom_low_register_type_class_id(type)];
      return !iree_any_bit_set(register_class->flags,
                               LOOM_LOW_REG_CLASS_FLAG_REFERENCE);
    }
  }
  return loom_low_capture_source_is_stable(facts->module, value_id);
}

static iree_status_t loom_low_rematerialization_facts_initialize(
    loom_low_rematerialization_facts_t* facts,
    const loom_low_resolved_target_t* target, const uint8_t* retained_flags,
    iree_arena_allocator_t* arena) {
  facts->target = target;
  loom_module_value_ordinal_scratch_acquire(facts->module);
  for (loom_value_ordinal_t i = 0; i < facts->value_count; ++i) {
    loom_module_value_ordinal_scratch_set(facts->module, facts->value_ids[i],
                                          i);
  }
  iree_status_t status = iree_ok_status();
  if (retained_flags != NULL) {
    status = iree_arena_allocate_array(arena, facts->value_count,
                                       sizeof(*facts->value_flags),
                                       (void**)&facts->value_flags);
    if (iree_status_is_ok(status)) {
      memcpy(facts->value_flags, retained_flags, facts->value_count);
    }
  } else {
    const loom_low_rematerialization_scope_t scope = {
        .module = facts->module,
        .target = target,
        .value_ids = facts->value_ids,
        .value_count = facts->value_count,
        .liveness = facts->liveness,
        .region = facts->region,
    };
    status = loom_low_rematerialization_facts_build(
        &scope, facts->reconstruct_constants, arena, &facts->value_flags);
  }
  if (iree_status_is_ok(status)) {
    status = loom_low_rematerialization_classify_inputs(facts, arena);
  }
  if (!iree_status_is_ok(status)) {
    loom_low_rematerialization_facts_release(facts);
  }
  return status;
}

typedef struct loom_low_rematerialization_packet_order_t {
  // Selected result of the original producer retained by the recipe.
  loom_value_id_t value_id;
  // Original scheduled definition point, or source ordinal for schedule repair.
  uint64_t definition_point;
  // Retained CFG preorder; strict dominators have smaller preorders.
  uint16_t block_preorder;
} loom_low_rematerialization_packet_order_t;

static bool loom_low_rematerialization_packet_less(
    const loom_low_rematerialization_packet_order_t* lhs,
    const loom_low_rematerialization_packet_order_t* rhs) {
  return lhs->block_preorder != rhs->block_preorder
             ? lhs->block_preorder > rhs->block_preorder
             : lhs->definition_point > rhs->definition_point;
}

LOOM_DEFINE_ADAPTIVE_SORT(loom_low_rematerialization_packet_sort,
                          loom_low_rematerialization_packet_order_t,
                          loom_low_rematerialization_packet_less)

static iree_status_t loom_low_rematerialization_order_consumption(
    const loom_low_rematerialization_facts_t* facts, loom_value_id_t* values,
    iree_host_size_t packet_count, iree_arena_allocator_t* arena) {
  loom_low_rematerialization_packet_order_t* order = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, packet_count, sizeof(*order), (void**)&order));
  for (iree_host_size_t i = 0; i < packet_count; ++i) {
    const loom_op_t* op =
        loom_value_def_op(loom_module_value(facts->module, values[i]));
    uint64_t point = op->block_ordinal;
    uint16_t block_index = op->parent_block->region_index;
    if (facts->liveness != NULL) {
      const loom_value_ordinal_t ordinal =
          loom_low_rematerialization_ordinal(facts, values[i]);
      point = facts->liveness
                  ->intervals[facts->liveness->value_interval_indices[ordinal]]
                  .definition_point;
      block_index =
          loom_liveness_block_index_at_point(facts->liveness, (uint32_t)point);
    }
    order[i] = (loom_low_rematerialization_packet_order_t){
        .value_id = values[i],
        .definition_point = point,
        .block_preorder = facts->cfg_graph->blocks != NULL
                              ? facts->cfg_graph->blocks[block_index].preorder
                              : 0,
    };
  }
  // Dataflow alone can put a copy after a move that consumes their shared
  // source. Retained program order preserves those read-before-consume edges.
  loom_low_rematerialization_packet_sort(order, packet_count);
  for (iree_host_size_t i = 0; i < packet_count; ++i) {
    values[i] = order[i].value_id;
  }
  return iree_ok_status();
}

typedef struct loom_low_rematerialization_recipe_cursor_t {
  // Original local value being included in the producer recipe.
  loom_value_ordinal_t ordinal;
  // Next packet operand to classify as a producer or external capture.
  uint16_t next_operand;
  // Descriptor defining explicit architectural-state inputs, or NULL.
  const loom_low_descriptor_t* descriptor;
  // Next descriptor row to inspect alongside the packet's operand stream.
  uint16_t next_descriptor_operand;
  // Optional descriptor-declared producer operand, or LOOM_LOW_ID_NONE.
  uint16_t source_operand_index;
} loom_low_rematerialization_recipe_cursor_t;

static loom_low_rematerialization_recipe_cursor_t
loom_low_rematerialization_recipe_cursor_initialize(
    const loom_low_rematerialization_facts_t* facts,
    loom_value_ordinal_t ordinal, bool follow_explicit_sources) {
  const loom_value_t* value =
      loom_module_value(facts->module, facts->value_ids[ordinal]);
  const loom_op_t* op = loom_value_def_op(value);
  loom_low_descriptor_packet_t packet = {0};
  loom_low_descriptor_packet_initialize(facts->target->descriptor_set, op,
                                        &packet);
  const uint16_t source_operand_index =
      follow_explicit_sources && packet.descriptor != NULL
          ? loom_low_descriptor_result_rematerialization_source_operand(
                facts->target->descriptor_set, packet.descriptor,
                loom_value_def_index(value))
          : LOOM_LOW_ID_NONE;
  return (loom_low_rematerialization_recipe_cursor_t){
      .ordinal = ordinal,
      .descriptor = packet.descriptor,
      .next_descriptor_operand =
          packet.descriptor != NULL ? packet.descriptor->result_count : 0,
      .source_operand_index = source_operand_index,
  };
}

// Explicit state is an SSA dependency with ephemeral storage. Its producer
// joins the recipe; keeping only the original state value would leave the same
// clobbering lifetime that triggered repair. Hidden state remains governed by
// the generator's immutable-state and scheduling-only guarantees.
static bool loom_low_rematerialization_recipe_operand_is_state(
    const loom_low_rematerialization_facts_t* facts,
    loom_low_rematerialization_recipe_cursor_t* cursor,
    uint16_t operand_index) {
  if (cursor->descriptor == NULL) {
    return false;
  }
  while (cursor->next_descriptor_operand < cursor->descriptor->operand_count) {
    const loom_low_operand_t* operand = loom_low_descriptor_operand(
        facts->target->descriptor_set, cursor->descriptor,
        cursor->next_descriptor_operand++);
    if (loom_low_operand_role_is_packet_operand(operand->role) &&
        operand->source_value_index == operand_index) {
      return iree_any_bit_set(operand->flags,
                              LOOM_LOW_OPERAND_FLAG_STATE_READ) &&
             !iree_any_bit_set(operand->flags,
                               LOOM_LOW_OPERAND_FLAG_SCHEDULE_ONLY_STATE);
    }
  }
  return false;
}

static void loom_low_rematerialization_mark_collected(
    loom_low_rematerialization_facts_t* facts, loom_value_ordinal_t ordinal,
    bool collected) {
  const loom_op_t* op = loom_value_def_op(
      loom_module_value(facts->module, facts->value_ids[ordinal]));
  const loom_value_id_t* results = loom_op_const_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    uint8_t* flags = &facts->value_flags[loom_low_rematerialization_ordinal(
        facts, results[i])];
    if (collected) {
      *flags |= LOOM_LOW_REMATERIALIZATION_VALUE_COLLECTED;
    } else {
      *flags &= (uint8_t)~LOOM_LOW_REMATERIALIZATION_VALUE_COLLECTED;
    }
  }
}

static iree_status_t loom_low_rematerialization_plan_recipe(
    loom_low_rematerialization_facts_t* facts, loom_value_id_t value_id,
    bool rebuild_composition, bool follow_explicit_sources,
    const iree_bitmap_t* required_register_values,
    iree_arena_allocator_t* arena,
    loom_low_rematerialization_recipe_t* out_recipe) {
  *out_recipe = (loom_low_rematerialization_recipe_t){0};
  loom_module_t* module = facts->module;
  loom_value_id_t* values = NULL;
  iree_host_size_t packet_count = 0;
  iree_host_size_t packet_capacity = 0;
  iree_host_size_t result_count = 0;
  bool has_required_external_input = false;
  bool has_consumption = false;
  bool followed_explicit_source = false;
  bool eligible = true;
  const loom_value_ordinal_t root =
      loom_low_rematerialization_ordinal(facts, value_id);
  loom_low_rematerialization_recipe_cursor_t* stack = NULL;
  iree_host_size_t stack_capacity = 0;
  IREE_RETURN_IF_ERROR(iree_arena_grow_array(arena, 0, 1, sizeof(*stack),
                                             &stack_capacity, (void**)&stack));
  iree_host_size_t depth = 1;
  stack[0] = loom_low_rematerialization_recipe_cursor_initialize(
      facts, root, follow_explicit_sources);
  loom_low_rematerialization_mark_collected(facts, root, true);
  iree_status_t status = iree_ok_status();
  while (depth != 0 && eligible && iree_status_is_ok(status)) {
    loom_low_rematerialization_recipe_cursor_t* cursor = &stack[depth - 1];
    const uint8_t flags = facts->value_flags[cursor->ordinal];
    eligible =
        iree_any_bit_set(flags, LOOM_LOW_REMATERIALIZATION_VALUE_ELIGIBLE);
    if (!eligible) {
      break;
    }
    loom_op_t* op = loom_value_def_op(
        loom_module_value(module, facts->value_ids[cursor->ordinal]));
    // Replaying a detached transfer from its original input restores the
    // physical lifetime that allocation split, making the two repairs undo
    // each other. Only closed reconstruction recreates the input too and
    // therefore preserves the detached storage boundary.
    if (!(rebuild_composition &&
          iree_any_bit_set(flags, LOOM_LOW_REMATERIALIZATION_VALUE_CLOSED)) &&
        ((loom_low_copy_isa(op) && loom_low_copy_detached(op)) ||
         (loom_low_move_isa(op) && loom_low_move_detached(op)))) {
      eligible = false;
      break;
    }
    // Copies preserve the complete input width and can replay a stable capture.
    // Aggregate identities need the closed recipe: replaying only their final
    // composition retains every input and can multiply wide setup for slices.
    if (!(rebuild_composition &&
          iree_any_bit_set(flags, LOOM_LOW_REMATERIALIZATION_VALUE_CLOSED)) &&
        iree_any_bit_set(loom_op_vtable(module, op)->vtable_flags,
                         LOOM_OP_VTABLE_STRUCTURAL_MATERIALIZATION) &&
        !iree_any_bit_set(loom_op_effective_traits(module, op),
                          LOOM_TRAIT_PURE) &&
        !loom_low_copy_isa(op)) {
      eligible = false;
      break;
    }
    if (cursor->next_operand < op->operand_count) {
      const uint16_t operand_index = cursor->next_operand++;
      const loom_value_id_t input = loom_op_const_operands(op)[operand_index];
      const loom_value_ordinal_t ordinal =
          loom_low_rematerialization_ordinal(facts, input);
      const uint8_t input_flags = facts->value_flags[ordinal];
      const bool state_source =
          loom_low_rematerialization_recipe_operand_is_state(facts, cursor,
                                                             operand_index);
      const bool explicit_source =
          operand_index == cursor->source_operand_index &&
          iree_any_bit_set(input_flags,
                           LOOM_LOW_REMATERIALIZATION_VALUE_ELIGIBLE);
      followed_explicit_source |= explicit_source;
      const bool owned =
          state_source || explicit_source ||
          loom_low_rematerialization_is_tied_source(op, operand_index) ||
          (rebuild_composition &&
           iree_any_bit_set(flags, LOOM_LOW_REMATERIALIZATION_VALUE_CLOSED) &&
           loom_type_kind(loom_module_value_type(module, input)) ==
               LOOM_TYPE_REGISTER &&
           iree_any_bit_set(input_flags,
                            LOOM_LOW_REMATERIALIZATION_VALUE_CLOSED));
      if (owned) {
        if (!iree_any_bit_set(input_flags,
                              LOOM_LOW_REMATERIALIZATION_VALUE_COLLECTED)) {
          if (!iree_any_bit_set(input_flags,
                                LOOM_LOW_REMATERIALIZATION_VALUE_ELIGIBLE)) {
            eligible = false;
            continue;
          }
          status =
              iree_arena_grow_array(arena, depth, depth + 1, sizeof(*stack),
                                    &stack_capacity, (void**)&stack);
          if (iree_status_is_ok(status)) {
            loom_low_rematerialization_mark_collected(facts, ordinal, true);
            stack[depth++] =
                loom_low_rematerialization_recipe_cursor_initialize(
                    facts, ordinal, follow_explicit_sources);
          }
        }
      }
      continue;
    }
    for (uint16_t i = 0; i < op->result_count; ++i) {
      const loom_value_ordinal_t result_ordinal =
          loom_low_rematerialization_ordinal(facts,
                                             loom_op_const_results(op)[i]);
      has_consumption |=
          iree_any_bit_set(facts->value_flags[result_ordinal],
                           LOOM_LOW_REMATERIALIZATION_VALUE_CONSUMED);
    }
    status = iree_arena_grow_array(arena, packet_count, packet_count + 1,
                                   sizeof(*values), &packet_capacity,
                                   (void**)&values);
    if (iree_status_is_ok(status)) {
      values[packet_count++] = facts->value_ids[cursor->ordinal];
      result_count += op->result_count;
    }
    --depth;
  }
  for (iree_host_size_t i = 0, j = packet_count; i < j / 2; ++i) {
    const loom_value_id_t value = values[i];
    values[i] = values[j - i - 1];
    values[j - i - 1] = value;
  }
  // Classify captures after collecting the complete graph. An operand may
  // name a non-immediate ancestor discovered through another producer edge.
  for (iree_host_size_t i = 0;
       i < packet_count && eligible && iree_status_is_ok(status); ++i) {
    const loom_op_t* op =
        loom_value_def_op(loom_module_value(facts->module, values[i]));
    for (uint16_t j = 0; j < op->operand_count && eligible; ++j) {
      const loom_value_id_t input = loom_op_const_operands(op)[j];
      const loom_value_ordinal_t ordinal =
          loom_low_rematerialization_ordinal(facts, input);
      if (iree_any_bit_set(facts->value_flags[ordinal],
                           LOOM_LOW_REMATERIALIZATION_VALUE_COLLECTED)) {
        continue;
      }
      eligible = loom_low_rematerialization_capture_is_stable(
          facts, ordinal, /*replacing_owner=*/false);
      has_required_external_input |=
          iree_any_bit_set(facts->value_flags[ordinal],
                           LOOM_LOW_REMATERIALIZATION_VALUE_UNSPILLABLE) ||
          loom_low_register_requirements_get(facts->register_requirements,
                                             ordinal) !=
              LOOM_LOW_REGISTER_REQUIREMENT_NONE ||
          (required_register_values != NULL &&
           input < required_register_values->bit_count &&
           iree_bitmap_test(*required_register_values, input));
    }
  }
  if (iree_status_is_ok(status) && eligible && has_consumption) {
    status = loom_low_rematerialization_order_consumption(facts, values,
                                                          packet_count, arena);
  }
  for (iree_host_size_t i = 0; i < depth; ++i) {
    loom_low_rematerialization_mark_collected(facts, stack[i].ordinal, false);
  }
  for (iree_host_size_t i = 0; i < packet_count; ++i) {
    const loom_value_ordinal_t ordinal =
        loom_low_rematerialization_ordinal(facts, values[i]);
    loom_low_rematerialization_mark_collected(facts, ordinal, false);
  }
  if (iree_status_is_ok(status) && eligible) {
    *out_recipe = (loom_low_rematerialization_recipe_t){
        .values = values,
        .result_count = result_count,
        .packet_count = packet_count,
        .has_required_external_input = has_required_external_input,
    };
  }
  out_recipe->followed_explicit_source = followed_explicit_source;
  return status;
}

static bool loom_low_rematerialization_use_is_eligible(
    loom_value_id_t value_id, const loom_op_t* defining_op, loom_use_t use) {
  loom_op_t* user_op = loom_use_user_op(use);
  const uint16_t operand_index = loom_use_operand_index(use);
  if (user_op == NULL || user_op == defining_op ||
      iree_any_bit_set(user_op->flags, LOOM_OP_FLAG_DEAD) ||
      user_op->parent_block == NULL ||
      operand_index >= user_op->operand_count) {
    return false;
  }
  if (loom_op_operands(user_op)[operand_index] != value_id) {
    return false;
  }
  if (user_op->parent_block == defining_op->parent_block &&
      user_op->block_ordinal <= defining_op->block_ordinal) {
    return false;
  }
  return true;
}

static bool loom_low_rematerialization_use_shortens_live_range(
    const loom_op_t* defining_op, loom_use_t use) {
  const loom_op_t* user_op = loom_use_user_op(use);
  // An already-adjacent producer needs placement retention, not another clone.
  return user_op != NULL &&
         (user_op->parent_block != defining_op->parent_block ||
          user_op->prev_op != defining_op);
}

static uint32_t loom_low_rematerialization_use_unit_count(
    const loom_module_t* module, loom_use_t use, uint32_t full_unit_count) {
  const loom_op_t* user = loom_use_user_op(use);
  if (user->result_count == 1 &&
      iree_any_bit_set(loom_op_vtable(module, user)->vtable_flags,
                       LOOM_OP_VTABLE_STRUCTURAL_MATERIALIZATION)) {
    loom_low_storage_relation_iterator_t iterator;
    loom_low_storage_relation_iterator_initialize(module, user, &iterator);
    loom_low_storage_relation_t relation;
    while (loom_low_storage_relation_iterator_next(&iterator, &relation)) {
      if (relation.source_operand_index == loom_use_operand_index(use)) {
        return relation.unit_count;
      }
    }
  }
  return full_unit_count;
}

// Returns true when two blocks have the same repeated execution domain.
// Same-block placement is exact without loop facts. Distinct blocks require
// the same innermost canonical loop, or both must be outside every loop.
static bool loom_low_rematerialization_blocks_share_execution_domain(
    const loom_low_allocation_table_t* allocation,
    const loom_block_t* reference_block, const loom_block_t* candidate_block) {
  if (reference_block == candidate_block) {
    return true;
  }
  const loom_cfg_graph_t* graph = &allocation->cfg_graph;
  const loom_cfg_loop_forest_t* forest = &allocation->loop_forest;
  if (forest->innermost_loop_indices == NULL) {
    return false;
  }
  const iree_host_size_t reference_block_index =
      loom_cfg_graph_block_index(graph, reference_block);
  const iree_host_size_t candidate_block_index =
      loom_cfg_graph_block_index(graph, candidate_block);
  if (reference_block_index >= graph->block_count ||
      candidate_block_index >= graph->block_count) {
    return false;
  }
  const uint32_t reference_loop_index =
      forest->innermost_loop_indices[reference_block_index];
  if (reference_loop_index !=
      forest->innermost_loop_indices[candidate_block_index]) {
    return false;
  }
  return reference_loop_index == LOOM_CFG_LOOP_NONE ||
         forest->intervals[reference_loop_index].is_canonical;
}

static bool loom_low_rematerialization_uses_share_execution_domain(
    const loom_low_allocation_table_t* allocation, const loom_op_t* defining_op,
    const loom_use_t* uses, uint32_t use_count) {
  if (allocation == NULL || !allocation->cfg_graph.has_cycles) {
    return true;
  }
  for (uint32_t i = 0; i < use_count; ++i) {
    if (!loom_low_rematerialization_blocks_share_execution_domain(
            allocation, defining_op->parent_block,
            loom_use_user_op(uses[i])->parent_block)) {
      return false;
    }
  }
  return true;
}

// Returns true when cloning |recipe| would keep every producer and user in the
// selected packet's repeated execution domain. Acyclic control flow executes
// each block at most once. Missing or noncanonical loop facts cannot justify
// multiplying even one packet across loop iterations; allocation can retain
// the original value and use ordinary spill traffic instead.
static bool loom_low_rematerialization_preserves_execution_domain(
    const loom_module_t* module, const loom_low_allocation_table_t* allocation,
    const loom_low_rematerialization_recipe_t* recipe, const loom_use_t* uses,
    uint32_t use_count) {
  if (recipe->packet_count == 0) {
    return false;
  }
  if (!loom_low_rematerialization_uses_share_execution_domain(
          allocation, loom_low_rematerialization_recipe_op(module, recipe, 0),
          uses, use_count)) {
    return false;
  }
  if (allocation == NULL || !allocation->cfg_graph.has_cycles) {
    return true;
  }
  const loom_block_t* selected_block =
      loom_low_rematerialization_recipe_op(module, recipe, 0)->parent_block;
  for (iree_host_size_t i = 1; i < recipe->packet_count; ++i) {
    if (!loom_low_rematerialization_blocks_share_execution_domain(
            allocation, selected_block,
            loom_low_rematerialization_recipe_op(module, recipe, i)
                ->parent_block)) {
      return false;
    }
  }
  return true;
}

static iree_status_t loom_low_rematerialization_clone_for_use(
    loom_rewriter_t* rewriter,
    const loom_low_rematerialization_recipe_t* recipe, loom_value_id_t value_id,
    loom_use_t use, loom_low_rematerialization_state_t* state,
    loom_ir_remap_t* remap, loom_value_id_t* out_cloned_value_id) {
  *out_cloned_value_id = LOOM_VALUE_ID_INVALID;

  loom_op_t* user_op = loom_use_user_op(use);
  loom_builder_ip_t saved_ip = loom_builder_save(&rewriter->builder);
  loom_builder_set_before(&rewriter->builder, user_op);
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = recipe->packet_count;
       i > 0 && iree_status_is_ok(status); --i) {
    loom_op_t* source_op = loom_low_rematerialization_recipe_op(
        rewriter->builder.module, recipe, i - 1);
    loom_op_t* cloned_op = NULL;
    status = loom_ir_clone_op(&rewriter->builder, source_op, remap, &cloned_op);
    if (!iree_status_is_ok(status)) {
      break;
    }

    for (uint16_t result_index = 0;
         result_index < source_op->result_count && iree_status_is_ok(status);
         ++result_index) {
      const loom_value_id_t source_value_id =
          loom_op_const_results(source_op)[result_index];
      const loom_value_id_t cloned_value_id =
          loom_op_results(cloned_op)[result_index];
      status = loom_rewriter_clear_value_name(rewriter, cloned_value_id);
      if (iree_status_is_ok(status)) {
        status = loom_rewriter_try_set_derived_value_name(
            rewriter, source_value_id, cloned_value_id, IREE_SV("remat"));
      }
      if (iree_status_is_ok(status)) {
        iree_bitmap_set(state->per_user_values, cloned_value_id);
        if (source_value_id == value_id) {
          *out_cloned_value_id = cloned_value_id;
        }
        if (state->required_register_values != NULL &&
            source_value_id < state->required_register_values->bit_count &&
            iree_bitmap_test(*state->required_register_values,
                             source_value_id)) {
          iree_bitmap_set(*state->required_register_values, cloned_value_id);
        }
      }
    }
  }
  loom_builder_restore(&rewriter->builder, saved_ip);
  IREE_RETURN_IF_ERROR(status);
  return iree_ok_status();
}

static iree_status_t loom_low_rematerialization_prepare_value(
    loom_module_t* module, loom_value_id_t value_id,
    const loom_low_schedule_table_t* schedule,
    const loom_low_allocation_table_t* spill_allocation,
    loom_low_rematerialization_state_t* state, iree_arena_allocator_t* arena,
    loom_low_rematerialization_facts_t* facts,
    loom_low_rematerialization_plan_t* out_plan) {
  *out_plan = (loom_low_rematerialization_plan_t){0};
  if (value_id == LOOM_VALUE_ID_INVALID) {
    return iree_ok_status();
  }
  if (!facts->reconstruct_constants &&
      value_id < state->per_user_values.bit_count &&
      iree_bitmap_test(state->per_user_values, value_id)) {
    return iree_ok_status();
  }

  const loom_value_t* value = loom_module_value(module, value_id);
  if (loom_value_is_block_arg(value) || loom_value_has_attribute_uses(value) ||
      value->use_count == 0 ||
      loom_module_value_has_type_uses(module, value_id)) {
    return iree_ok_status();
  }

  const loom_value_ordinal_t ordinal =
      loom_low_rematerialization_ordinal(facts, value_id);
  if (!iree_any_bit_set(facts->value_flags[ordinal],
                        LOOM_LOW_REMATERIALIZATION_VALUE_ELIGIBLE)) {
    return iree_ok_status();
  }

  if (facts->reconstruct_constants &&
      !iree_any_bit_set(facts->value_flags[ordinal],
                        LOOM_LOW_REMATERIALIZATION_VALUE_CLOSED)) {
    return iree_ok_status();
  }
  loom_op_t* defining_op = loom_value_def_op(value);
  const uint32_t use_count = value->use_count;
  const loom_use_t* observed_uses = loom_value_uses(value);
  const uint32_t unit_count = loom_low_register_type_unit_count(
      loom_module_value_type(module, value_id));
  bool rebuild_composition = facts->reconstruct_constants;
  bool shortens_live_range = false;
  for (uint32_t i = 0; i < use_count; ++i) {
    if (!loom_low_rematerialization_use_is_eligible(value_id, defining_op,
                                                    observed_uses[i])) {
      return iree_ok_status();
    }
    // A branch forwards storage into a successor argument; it is not a
    // register consumer replacing a reload. Reconstructing all edge values
    // here would require them to coexist in registers even when their block
    // arguments need spill storage.
    if (facts->reconstruct_constants &&
        iree_any_bit_set(
            loom_op_vtable(module, loom_use_user_op(observed_uses[i]))
                ->vtable_flags,
            LOOM_OP_VTABLE_DIRECT_BRANCH)) {
      return iree_ok_status();
    }
    // A proper subrange keeps the wider producer as an external capture.
    // Rebuilding the aggregate would multiply work the consumer never reads.
    if (rebuild_composition &&
        loom_low_rematerialization_use_unit_count(module, observed_uses[i],
                                                  unit_count) < unit_count) {
      rebuild_composition = false;
    }
    shortens_live_range = shortens_live_range ||
                          loom_low_rematerialization_use_shortens_live_range(
                              defining_op, observed_uses[i]);
  }
  loom_low_rematerialization_recipe_t recipe = {0};
  IREE_RETURN_IF_ERROR(loom_low_rematerialization_plan_recipe(
      facts, value_id, rebuild_composition, /*follow_explicit_sources=*/true,
      state->required_register_values, arena, &recipe));
  if (recipe.packet_count == 0 && recipe.followed_explicit_source) {
    // An authored source edge enriches the packet's replay recipe; it cannot
    // revoke the packet-only rematerialization guarantee. Retry without
    // optional edges when the enriched producer chain is unavailable.
    IREE_RETURN_IF_ERROR(loom_low_rematerialization_plan_recipe(
        facts, value_id, rebuild_composition, /*follow_explicit_sources=*/false,
        state->required_register_values, arena, &recipe));
  }
  if (recipe.packet_count == 0) {
    return iree_ok_status();
  }
  if (facts->reconstruct_constants) {
    shortens_live_range = true;
    spill_allocation = NULL;
  }
  for (uint32_t i = 0; i < use_count && !shortens_live_range; ++i) {
    const loom_op_t* previous = loom_use_user_op(observed_uses[i]);
    for (iree_host_size_t j = 0;
         j < recipe.packet_count && !shortens_live_range; ++j) {
      const loom_op_t* op =
          loom_low_rematerialization_recipe_op(module, &recipe, j);
      shortens_live_range |= previous->prev_op != op;
      previous = op;
    }
  }
  loom_low_rematerialization_action_t action =
      LOOM_LOW_REMATERIALIZATION_ACTION_CLONE;
  if (!shortens_live_range) {
    // All eligible uses name the immediately following operation. Source
    // adjacency does not bound the lifetime in a reordered allocation: retain
    // this private producer exactly as a per-user clone when it was separated
    // from its consumer. Operand-free packets remain available for ordinary
    // pressure scheduling, as they carry no input register lifetimes.
    if (schedule == NULL || defining_op->operand_count == 0) {
      return iree_ok_status();
    }
    const loom_low_schedule_node_t* producer =
        loom_low_schedule_node_for_op(schedule, defining_op);
    // Allocation includes nested regions; scheduling covers direct body ops.
    if (producer == NULL) {
      return iree_ok_status();
    }
    const loom_low_schedule_node_t* consumer = loom_low_schedule_node_for_op(
        schedule, loom_use_user_op(observed_uses[0]));
    // Eligibility established that every use is the immediately following op
    // in the producer's block, so a scheduled producer has a scheduled user.
    IREE_ASSERT(consumer != NULL);
    if (consumer->scheduled_ordinal <= producer->scheduled_ordinal + 1u) {
      return iree_ok_status();
    }
    action = LOOM_LOW_REMATERIALIZATION_ACTION_RETAIN_PLACEMENT;
  }
  if (action == LOOM_LOW_REMATERIALIZATION_ACTION_CLONE) {
    // Cloning an observed owner requires stable contents. Placement retention
    // keeps the original producer and consuming use intact, including a
    // partial value whose following write completes its register.
    if (!loom_low_rematerialization_capture_is_stable(
            facts, ordinal, /*replacing_owner=*/true)) {
      return iree_ok_status();
    }
    // A reload executes at its user, so one recreatable packet can replace it
    // across a repeated execution boundary. Larger recipes retain their
    // original execution domain instead of multiplying work inside a loop.
    // Cloning also multiplies external input uses; register-required values
    // cannot spill to repair that pressure. An optional authored source may
    // enrich the recipe only when it preserves both properties, otherwise the
    // packet's original replay guarantee remains authoritative.
    bool preserves_execution_domain =
        loom_low_rematerialization_preserves_execution_domain(
            module, spill_allocation, &recipe, observed_uses, use_count);
    if (recipe.followed_explicit_source &&
        ((!preserves_execution_domain && recipe.packet_count != 1) ||
         recipe.has_required_external_input)) {
      IREE_RETURN_IF_ERROR(loom_low_rematerialization_plan_recipe(
          facts, value_id, rebuild_composition,
          /*follow_explicit_sources=*/false, state->required_register_values,
          arena, &recipe));
      preserves_execution_domain =
          loom_low_rematerialization_preserves_execution_domain(
              module, spill_allocation, &recipe, observed_uses, use_count);
    }
    if (recipe.packet_count == 0 ||
        (!preserves_execution_domain && recipe.packet_count != 1) ||
        recipe.has_required_external_input) {
      return iree_ok_status();
    }
  }
  loom_use_t* captured_uses = NULL;
  if (action == LOOM_LOW_REMATERIALIZATION_ACTION_CLONE) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, use_count, sizeof(*captured_uses), (void**)&captured_uses));
    memcpy(captured_uses, observed_uses, use_count * sizeof(*captured_uses));
  }
  *out_plan = (loom_low_rematerialization_plan_t){
      .recipe = recipe,
      .uses = captured_uses,
      .use_count = use_count,
      .action = action,
  };
  return iree_ok_status();
}

static iree_status_t loom_low_rematerialization_apply_value(
    loom_module_t* module, loom_value_id_t value_id,
    const loom_low_rematerialization_plan_t* plan,
    loom_low_rematerialization_state_t* state, iree_arena_allocator_t* arena,
    loom_low_value_rematerialization_result_t* out_result) {
  if (plan->action == LOOM_LOW_REMATERIALIZATION_ACTION_NONE) {
    return iree_ok_status();
  }
  if (plan->action == LOOM_LOW_REMATERIALIZATION_ACTION_RETAIN_PLACEMENT) {
    IREE_RETURN_IF_ERROR(loom_low_rematerialization_reserve_values(
        module->values.count, state->arena, &state->per_user_values));
    iree_bitmap_set(state->per_user_values, value_id);
    *out_result = (loom_low_value_rematerialization_result_t){
        .value_id = value_id,
        .retained_placement_count = 1,
    };
    return iree_ok_status();
  }

  const loom_low_rematerialization_recipe_t* recipe = &plan->recipe;
  const loom_use_t* uses = plan->uses;
  const uint32_t use_count = plan->use_count;

  // Verified SSA makes every packet input and external type/attribute capture
  // available at its definition, which dominates each existing operand use.
  // Recipe planning rejects consumed external inputs, so cloning cannot cross
  // an ownership transfer.
  // Clone the complete recipe in dependency and consumption order, so each
  // tied or moved packet consumes its private predecessor. Reserve membership
  // for every result, including unused siblings, before cloning changes the
  // module value count.
  if (recipe->result_count > UINT32_MAX / use_count) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "rematerialization value count exceeds uint32 capacity");
  }
  const uint32_t maximum_value_count =
      (uint32_t)(recipe->result_count * use_count);
  if (maximum_value_count > LOOM_VALUE_ID_INVALID - module->values.count) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "rematerialization value count exceeds value ID capacity");
  }
  const iree_host_size_t required_value_count =
      module->values.count + maximum_value_count;
  IREE_RETURN_IF_ERROR(loom_low_rematerialization_reserve_values(
      required_value_count, state->arena, &state->per_user_values));
  if (state->required_register_values != NULL) {
    IREE_RETURN_IF_ERROR(loom_low_rematerialization_reserve_values(
        required_value_count, state->arena, state->required_register_values));
  }
  // Index users by their first rewritten captured use. That exact operand
  // retains the clone ID for other occurrences in the same instruction.
  const iree_host_size_t user_capacity =
      iree_host_size_next_power_of_two((iree_host_size_t)use_count * 2);
  const iree_host_size_t user_mask = user_capacity - 1;
  uint32_t inline_user_uses[16];
  uint32_t* user_uses = inline_user_uses;
  if (user_capacity > IREE_ARRAYSIZE(inline_user_uses)) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, user_capacity, sizeof(*user_uses), (void**)&user_uses));
  }
  memset(user_uses, 0, user_capacity * sizeof(*user_uses));
  loom_rewriter_t rewriter = {0};
  loom_low_value_rematerialization_result_t result = {
      .value_id = value_id,
  };
  loom_rewriter_initialize(&rewriter, module, arena);
  // All recipe producers are cloned in dependency order for every user. Each
  // mapping is overwritten before its next consumer; external captures remain
  // identities. One map therefore serves every private copy of this recipe.
  loom_ir_remap_t remap;
  iree_status_t status = loom_ir_remap_initialize(
      module, module, arena,
      &(loom_ir_remap_options_t){.allow_unmapped_values = true}, &remap);
  for (uint32_t i = 0; i < use_count && iree_status_is_ok(status); ++i) {
    loom_op_t* user_op = loom_use_user_op(uses[i]);
    const uint32_t user_hash =
        loom_structural_hash_finalize(loom_structural_hash_mix_u64(
            loom_structural_hash_initialize(), (uint64_t)(uintptr_t)user_op));
    iree_host_size_t user_slot = user_hash & user_mask;
    while (user_uses[user_slot] != 0 &&
           loom_use_user_op(uses[user_uses[user_slot] - 1]) != user_op) {
      user_slot = (user_slot + 1) & user_mask;
    }
    const bool first_user_use = user_uses[user_slot] == 0;
    loom_value_id_t cloned_value_id = LOOM_VALUE_ID_INVALID;
    if (first_user_use) {
      status = loom_low_rematerialization_clone_for_use(
          &rewriter, recipe, value_id, uses[i], state, &remap,
          &cloned_value_id);
    } else {
      const loom_use_t first_use = uses[user_uses[user_slot] - 1];
      cloned_value_id =
          loom_op_operands(user_op)[loom_use_operand_index(first_use)];
    }
    if (iree_status_is_ok(status)) {
      status = loom_rewriter_set_operand(
          &rewriter, user_op, loom_use_operand_index(uses[i]), cloned_value_id);
    }
    if (iree_status_is_ok(status)) {
      if (first_user_use) {
        user_uses[user_slot] = i + 1;
        result.cloned_packet_count += (uint32_t)recipe->packet_count;
      }
      ++result.rewritten_operand_count;
    }
  }
  if (iree_status_is_ok(status)) {
    // Cloning the recipe may give external inputs additional users in other
    // blocks. Those inputs no longer retain a per-user placement guarantee.
    for (iree_host_size_t packet_index = 0; packet_index < recipe->packet_count;
         ++packet_index) {
      const loom_op_t* packet =
          loom_low_rematerialization_recipe_op(module, recipe, packet_index);
      const loom_value_id_t* operands = loom_op_const_operands(packet);
      for (uint16_t operand_index = 0; operand_index < packet->operand_count;
           ++operand_index) {
        const loom_value_id_t operand = operands[operand_index];
        loom_value_id_t mapped_value;
        const bool is_recipe_result =
            loom_ir_remap_try_lookup_value(&remap, operand, &mapped_value);
        if (!is_recipe_result) {
          if (operand < state->per_user_values.bit_count) {
            iree_bitmap_reset(state->per_user_values, operand);
          }
        }
      }
    }
    // Erase producers made unused by this repair. A shared predecessor may
    // survive while another independent branch of the recipe becomes dead.
    for (iree_host_size_t i = 0;
         i < recipe->packet_count && iree_status_is_ok(status); ++i) {
      loom_op_t* packet =
          loom_low_rematerialization_recipe_op(module, recipe, i);
      if (!loom_op_results_unused(module, packet)) {
        continue;
      }
      status = loom_rewriter_erase(&rewriter, packet);
    }
  }
  if (iree_status_is_ok(status)) {
    *out_result = result;
  }
  loom_rewriter_deinitialize(&rewriter);
  return status;
}

iree_status_t loom_low_schedule_rematerialize_failure(
    loom_module_t* module, const loom_low_schedule_table_t* schedule,
    loom_low_rematerialization_state_t* state, iree_arena_allocator_t* arena,
    loom_low_value_rematerialization_result_t* out_result) {
  *out_result = loom_low_value_rematerialization_result_empty();
  loom_low_rematerialization_facts_t facts = {
      .module = module,
      .value_ids = schedule->value_ids,
      .value_count = schedule->value_count,
      .storage_origins = schedule->storage_origins,
      .register_requirements = schedule->register_requirements,
      .cfg_graph = &schedule->cfg_graph,
      .region = schedule->blocks[0].block->parent_region,
  };
  IREE_RETURN_IF_ERROR(loom_low_rematerialization_facts_initialize(
      &facts, &schedule->target, /*retained_flags=*/NULL, arena));
  const loom_value_id_t value_id = schedule->failure.state_value_id;
  loom_low_rematerialization_plan_t plan = {0};
  iree_status_t status = loom_low_rematerialization_prepare_value(
      module, value_id, /*schedule=*/NULL, /*spill_allocation=*/NULL, state,
      arena, &facts, &plan);
  if (iree_status_is_ok(status)) {
    status = loom_low_rematerialization_apply_value(module, value_id, &plan,
                                                    state, arena, out_result);
  }
  loom_low_rematerialization_facts_release(&facts);
  return status;
}

// Returns true when any storage unit in |assignment| is live at |point|.
//
// Whole-assignment bounds reject most candidates cheaply. Sparse storage
// segments exclude values that only appear live because mutually exclusive CFG
// paths share the linear program-point space, and refined per-unit bounds
// retain the allocation model's subrange precision.
static bool loom_low_allocation_assignment_is_live_at_point(
    const loom_low_allocation_table_t* table,
    const loom_low_allocation_assignment_t* assignment, uint32_t point) {
  if (point < assignment->start_point || point >= assignment->end_point) {
    return false;
  }
  if (assignment->liveness_segments.count != 0 &&
      !loom_liveness_segment_range_contains(
          table->storage_segments, assignment->liveness_segments, point)) {
    return false;
  }
  for (uint32_t i = 0; i < assignment->unit_count; ++i) {
    const uint32_t start_point =
        loom_low_allocation_live_range_assignment_unit_start_point(
            table->unit_start_points, table->unit_point_count, assignment, i);
    const uint32_t end_point =
        loom_low_allocation_live_range_assignment_unit_end_point(
            table->unit_end_points, table->unit_point_count, assignment, i);
    if (point >= start_point && point < end_point) {
      return true;
    }
  }
  return false;
}

static bool loom_low_allocation_assignment_overlaps_failure_storage(
    const loom_low_allocation_table_t* table,
    const loom_low_allocation_assignment_t* assignment) {
  const loom_low_allocation_failure_t* failure = &table->failure;
  const loom_low_descriptor_set_t* descriptor_set =
      table->target.descriptor_set;
  if (failure->location_kind !=
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER ||
      assignment->location_kind !=
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER ||
      failure->descriptor_reg_class_id >= descriptor_set->reg_class_count) {
    return false;
  }

  const loom_low_reg_class_t* failed_reg_class =
      &descriptor_set->reg_classes[failure->descriptor_reg_class_id];
  loom_low_allocation_assignment_t candidate = {
      .value_id = failure->value_id,
      .descriptor_reg_class_id = failure->descriptor_reg_class_id,
      .unit_count = failure->required_unit_count,
      .location_kind = failure->location_kind,
      .location_count = failure->required_unit_count,
  };
  if (!loom_low_reg_class_uses_explicit_physical_registers(failed_reg_class)) {
    if (failure->location_base == UINT32_MAX || failure->location_count == 0) {
      return false;
    }
    candidate.location_base = failure->location_base;
    candidate.location_count = failure->location_count;
    return loom_low_allocation_storage_assignment_ranges_overlap(
        descriptor_set, &candidate, assignment);
  }

  const uint32_t candidate_count =
      loom_low_allocation_storage_explicit_location_candidate_count(
          descriptor_set, failure->descriptor_reg_class_id,
          failure->required_unit_count);
  for (uint32_t candidate_index = 0; candidate_index < candidate_count;
       ++candidate_index) {
    if (!loom_low_allocation_storage_explicit_location_candidate(
            descriptor_set, failure->descriptor_reg_class_id,
            failure->required_unit_count, candidate_index,
            &candidate.location_base,
            /*out_first_candidate_ordinal=*/NULL,
            /*out_pressure_extent=*/NULL,
            /*out_packing_rank=*/NULL)) {
      continue;
    }
    if (loom_low_allocation_storage_assignment_ranges_overlap(
            descriptor_set, &candidate, assignment)) {
      return true;
    }
  }
  return false;
}

static bool loom_low_allocation_assignment_blocks_failure_component(
    const loom_low_allocation_table_t* table,
    const loom_low_allocation_assignment_t* assignment) {
  if (assignment->location_kind !=
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER) {
    return false;
  }
  const loom_low_descriptor_set_t* descriptors = table->target.descriptor_set;
  const loom_low_allocation_failure_t* failure = &table->failure;
  for (uint32_t i = 0; i < failure->component_requirement_count; ++i) {
    loom_low_allocation_assignment_t candidate =
        failure->component_requirements[i];
    if (assignment->end_point <= candidate.start_point ||
        candidate.end_point <= assignment->start_point) {
      continue;
    }
    const uint32_t candidate_count =
        loom_low_allocation_storage_explicit_location_candidate_count(
            descriptors, candidate.descriptor_reg_class_id,
            candidate.unit_count);
    for (uint32_t j = 0; j < candidate_count; ++j) {
      if (!loom_low_allocation_storage_explicit_location_candidate(
              descriptors, candidate.descriptor_reg_class_id,
              candidate.unit_count, j, &candidate.location_base,
              /*out_first_candidate_ordinal=*/NULL,
              /*out_pressure_extent=*/NULL, /*out_packing_rank=*/NULL)) {
        continue;
      }
      if (loom_low_allocation_live_range_assignments_conflict(
              descriptors, table->storage_segments, table->unit_start_points,
              table->unit_end_points, table->unit_point_count, assignment,
              &candidate, /*shared_content=*/NULL)) {
        return true;
      }
    }
  }
  return false;
}

typedef enum loom_low_rematerialization_tier_e {
  LOOM_LOW_REMATERIALIZATION_TIER_CROSS_BLOCK_PRESSURE = 0,
  LOOM_LOW_REMATERIALIZATION_TIER_DIRECT_BLOCKER,
  LOOM_LOW_REMATERIALIZATION_TIER_BLOCKER_CLASS,
  LOOM_LOW_REMATERIALIZATION_TIER_COUNT,
} loom_low_rematerialization_tier_t;

typedef struct loom_low_rematerialization_candidate_t {
  // Original value ID, stable across rewrites of other candidates.
  loom_value_id_t value_id;
  // Exact producer point retained before the first rewrite, including nested
  // structured regions and scheduled operation order.
  uint32_t definition_point;
  // Retained CFG DFS preorder; strict dominators have smaller preorders.
  uint16_t block_preorder;
  // Overflow and direct blockers precede values that only free room to move
  // a non-replayable blocker. Allocation is retried after each successful tier.
  uint8_t tier;
  // Failure-frontier recipes with inputs follow input-free repairs and a new
  // allocation attempt. Predicted spill repairs keep one consumer-first batch.
  bool defers_for_input_free_repair;
} loom_low_rematerialization_candidate_t;

static bool loom_low_rematerialization_candidate_less(
    const loom_low_rematerialization_candidate_t* lhs,
    const loom_low_rematerialization_candidate_t* rhs) {
  if (lhs->tier != rhs->tier) {
    return lhs->tier < rhs->tier;
  }
  if (lhs->defers_for_input_free_repair != rhs->defers_for_input_free_repair) {
    return !lhs->defers_for_input_free_repair;
  }
  if (lhs->block_preorder != rhs->block_preorder) {
    return lhs->block_preorder > rhs->block_preorder;
  }
  return lhs->definition_point > rhs->definition_point;
}

LOOM_DEFINE_ADAPTIVE_SORT(loom_low_rematerialization_candidate_sort,
                          loom_low_rematerialization_candidate_t,
                          loom_low_rematerialization_candidate_less)

static iree_status_t loom_low_rematerialization_plan_failure_batch(
    loom_module_t* module, const loom_low_allocation_table_t* table,
    const loom_low_rematerialization_facts_t* facts,
    iree_arena_allocator_t* arena,
    loom_low_rematerialization_candidate_t** out_candidates,
    iree_host_size_t* out_tier_counts) {
  *out_candidates = NULL;
  memset(out_tier_counts, 0,
         LOOM_LOW_REMATERIALIZATION_TIER_COUNT * sizeof(*out_tier_counts));
  const loom_liveness_analysis_t* liveness = &table->liveness;
  const loom_low_descriptor_set_t* descriptors = table->target.descriptor_set;
  const loom_value_ordinal_t* storage_origins =
      table->placement.tied_storage_origins_by_value_ordinal;
  const loom_value_ordinal_t failure_ordinal =
      loom_low_rematerialization_ordinal(facts, table->failure.value_id);
  const loom_value_ordinal_t failure_origin =
      storage_origins != NULL && failure_ordinal != LOOM_VALUE_ORDINAL_INVALID
          ? storage_origins[failure_ordinal]
          : failure_ordinal;
  const loom_low_placement_value_component_t failure_component =
      loom_low_placement_hard_register_ordinal_component(&table->placement,
                                                         failure_ordinal);
  enum {
    PRESSURE_CLASS_OVERFLOW = 1u << 0,
    PRESSURE_CLASS_BLOCKER = 1u << 1,
  };
  uint8_t* pressure_classes = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, descriptors->reg_class_count, sizeof(*pressure_classes),
      (void**)&pressure_classes));
  memset(pressure_classes, 0, descriptors->reg_class_count);
  for (iree_host_size_t i = 0; i < liveness->pressure_summary_count; ++i) {
    const loom_liveness_pressure_summary_t* summary =
        &liveness->pressure_summaries[i];
    if (summary->value_class.type_kind != LOOM_TYPE_REGISTER) {
      continue;
    }
    const uint16_t class_id = summary->value_class.register_class_id;
    const loom_low_reg_class_t* reg_class = &descriptors->reg_classes[class_id];
    const uint32_t capacity =
        loom_liveness_value_class_equal(summary->value_class,
                                        table->failure.value_class)
            ? table->failure.budget_units
            : reg_class->allocatable_count;
    if (iree_any_bit_set(reg_class->flags,
                         LOOM_LOW_REG_CLASS_FLAG_UNSPILLABLE) &&
        capacity != 0 && summary->peak_live_units > capacity) {
      pressure_classes[class_id] |= PRESSURE_CLASS_OVERFLOW;
    }
  }
  // Retain the physical frontier once. A non-replayable blocker can move only
  // if another value releases space in its class; those indirect candidates
  // remain a separate tier after direct repairs have been exhausted.
  bool* frontier_assignments = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, table->assignment_count, sizeof(*frontier_assignments),
      (void**)&frontier_assignments));
  for (iree_host_size_t i = 0; i < table->assignment_count; ++i) {
    const loom_low_allocation_assignment_t* assignment = &table->assignments[i];
    frontier_assignments[i] =
        loom_low_allocation_assignment_blocks_failure_component(table,
                                                                assignment) ||
        (loom_low_allocation_assignment_is_live_at_point(
             table, assignment, table->failure.start_point) &&
         (assignment->descriptor_reg_class_id ==
              table->failure.descriptor_reg_class_id ||
          loom_low_allocation_assignment_overlaps_failure_storage(table,
                                                                  assignment)));
    if (frontier_assignments[i]) {
      pressure_classes[assignment->descriptor_reg_class_id] |=
          PRESSURE_CLASS_BLOCKER;
    }
  }
  loom_low_rematerialization_candidate_t* candidates = NULL;
  iree_host_size_t count = 0;
  iree_host_size_t capacity = 0;
  for (loom_value_ordinal_t ordinal = 0; ordinal < liveness->value_count;
       ++ordinal) {
    // Storage handles and unused block arguments retain their ordinals without
    // contributing a register interval to the failure frontier.
    const uint32_t interval_index = liveness->value_interval_indices[ordinal];
    if (interval_index == UINT32_MAX) {
      continue;
    }
    const loom_liveness_interval_t* interval =
        &liveness->intervals[interval_index];
    const uint32_t assignment_index =
        table->assignment_indices_by_value_ordinal[ordinal];
    // A later tied result extends the failed owner's physical lifetime even
    // before that result's own SSA interval begins. Repair the complete
    // ownership chain, not only values already live at its first definition.
    const bool in_failure_frontier =
        (storage_origins != NULL ? storage_origins[ordinal] : ordinal) ==
            failure_origin ||
        (failure_component.count != 0 &&
         table->placement
                 .hard_register_ordinal_components_by_value_ordinal[ordinal] ==
             failure_component.index) ||
        (assignment_index != UINT32_MAX &&
         frontier_assignments[assignment_index]);
    // Intervals retain cross-block demand. The failed allocation independently
    // identifies live pressure that can be repaired in the same stable batch.
    const bool is_cross_block_pressure =
        interval->block_count >= 2 &&
        (pressure_classes[interval->value_class.register_class_id] &
         PRESSURE_CLASS_OVERFLOW);
    const bool frees_blocker_class =
        assignment_index != UINT32_MAX &&
        (pressure_classes[interval->value_class.register_class_id] &
         PRESSURE_CLASS_BLOCKER) &&
        loom_low_allocation_assignment_is_live_at_point(
            table, &table->assignments[assignment_index],
            table->failure.start_point);
    if (!in_failure_frontier && !is_cross_block_pressure &&
        !frees_blocker_class) {
      continue;
    }
    if (!iree_any_bit_set(facts->value_flags[ordinal],
                          LOOM_LOW_REMATERIALIZATION_VALUE_ELIGIBLE)) {
      continue;
    }
    const loom_op_t* defining_op =
        loom_value_def_op(loom_module_value(module, interval->value_id));
    const uint16_t block_index = loom_liveness_block_index_at_point(
        liveness, interval->definition_point);
    const loom_cfg_block_info_t* block =
        table->cfg_graph.blocks != NULL ? &table->cfg_graph.blocks[block_index]
                                        : NULL;
    if (block != NULL && !block->reachable) {
      continue;
    }
    if (count == capacity) {
      IREE_RETURN_IF_ERROR(iree_arena_grow_array(arena, count, count + 1,
                                                 sizeof(*candidates), &capacity,
                                                 (void**)&candidates));
    }
    const loom_low_rematerialization_tier_t tier =
        is_cross_block_pressure
            ? LOOM_LOW_REMATERIALIZATION_TIER_CROSS_BLOCK_PRESSURE
        : in_failure_frontier ? LOOM_LOW_REMATERIALIZATION_TIER_DIRECT_BLOCKER
                              : LOOM_LOW_REMATERIALIZATION_TIER_BLOCKER_CLASS;
    candidates[count++] = (loom_low_rematerialization_candidate_t){
        .value_id = interval->value_id,
        .definition_point = interval->definition_point,
        .block_preorder = block != NULL ? block->preorder : 0,
        .tier = tier,
        .defers_for_input_free_repair = defining_op->operand_count != 0,
    };
    ++out_tier_counts[tier];
  }
  loom_low_rematerialization_candidate_sort(candidates, count);
  *out_candidates = candidates;
  return iree_ok_status();
}

static iree_status_t loom_low_rematerialization_apply_batch(
    loom_module_t* module,
    const loom_low_rematerialization_candidate_t* candidates,
    iree_host_size_t candidate_count, const loom_low_schedule_table_t* schedule,
    const loom_low_allocation_table_t* spill_allocation,
    loom_low_rematerialization_state_t* state, iree_arena_allocator_t* arena,
    loom_low_rematerialization_facts_t* facts,
    loom_low_rematerialization_batch_result_t* out_result) {
  // Consumer-first application within a repair tier lets producers see uses
  // created by earlier clones. Only immutable ordering/value facts survive
  // between candidates; each rewrite captures its current uses before apply.
  // Placement-only repairs can consult the completed schedule until the first
  // rewrite invalidates it. Later candidates still use fresh IR for cloning.
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < candidate_count && iree_status_is_ok(status);
       ++i) {
    const loom_low_rematerialization_candidate_t* candidate = &candidates[i];
    if (i != 0 && candidate->defers_for_input_free_repair &&
        !candidates[i - 1].defers_for_input_free_repair &&
        out_result->repaired_value_count != 0) {
      break;
    }
    const iree_arena_checkpoint_t checkpoint =
        iree_arena_checkpoint_save(arena);
    loom_low_value_rematerialization_result_t result = {0};
    loom_low_rematerialization_plan_t plan = {0};
    status = loom_low_rematerialization_prepare_value(
        module, candidate->value_id, schedule, spill_allocation, state, arena,
        facts, &plan);
    if (iree_status_is_ok(status)) {
      const loom_value_id_t first_clone = module->values.count;
      status = loom_low_rematerialization_apply_value(
          module, candidate->value_id, &plan, state, arena, &result);
      if (iree_status_is_ok(status) && facts->reconstruct_constants &&
          result.rewritten_operand_count != 0) {
        for (loom_value_id_t value_id = first_clone;
             value_id < module->values.count; ++value_id) {
          if (loom_low_type_is_register(
                  loom_module_value_type(module, value_id))) {
            iree_bitmap_set(*state->required_register_values, value_id);
          }
        }
      }
    }
    if (iree_status_is_ok(status)) {
      loom_low_rematerialization_accumulate_result(&result, out_result);
      if (result.rewritten_operand_count != 0) {
        schedule = NULL;
      }
    }
    // IR and retained placement use their own arenas. Recipes, captured uses,
    // and clone maps live only for this root, even in a large repair batch.
    iree_arena_checkpoint_restore(&checkpoint);
  }
  return status;
}

static iree_status_t loom_low_allocation_rematerialization_emit_summary(
    const loom_low_allocation_table_t* table, iree_string_view_t trigger,
    uint16_t trigger_reg_class_id,
    const loom_low_rematerialization_batch_result_t* result,
    iree_diagnostic_emitter_t emitter) {
  if (emitter.fn == NULL || result->repaired_value_count == 0) {
    return iree_ok_status();
  }
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_target_key(&table->target)),
      loom_param_string(loom_low_diagnostic_export_name(&table->target)),
      loom_param_string(loom_low_diagnostic_config_key(&table->target)),
      loom_param_string(
          loom_low_diagnostic_function_name(table->module, table->function_op)),
      loom_param_string(loom_low_diagnostic_reg_class_name(
          table->target.descriptor_set, trigger_reg_class_id)),
      loom_param_string(trigger),
      loom_param_u32(result->repaired_value_count),
      loom_param_u32(result->cloned_packet_count),
      loom_param_u32(result->rewritten_operand_count),
      loom_param_u32(result->retained_placement_count),
      loom_param_string(IREE_SV("producer-rematerializable")),
  };
  const loom_diagnostic_emission_t emission = {
      .op = table->function_op,
      .error = LOOM_ERR_BACKEND_045,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params),
  };
  return iree_diagnostic_emit(emitter, &emission);
}

iree_status_t loom_low_allocation_rematerialize_failure(
    loom_module_t* module, const loom_low_allocation_table_t* table,
    const loom_low_schedule_table_t* schedule,
    loom_low_rematerialization_state_t* state,
    iree_diagnostic_emitter_t emitter, iree_arena_allocator_t* arena,
    loom_low_rematerialization_batch_result_t* out_result) {
  *out_result = (loom_low_rematerialization_batch_result_t){0};
  if (!loom_low_allocation_failure_is_rematerializable_pressure(
          &table->failure)) {
    return iree_ok_status();
  }
  loom_low_rematerialization_facts_t facts = {
      .module = module,
      .value_ids = table->liveness.value_ids,
      .value_count = table->liveness.value_count,
      .storage_origins = table->placement.tied_storage_origins_by_value_ordinal,
      .register_requirements = table->register_requirements,
      .liveness = &table->liveness,
      .cfg_graph = &table->cfg_graph,
      .region = table->liveness.region,
  };
  IREE_RETURN_IF_ERROR(loom_low_rematerialization_facts_initialize(
      &facts, &table->target, table->rematerialization_flags, arena));
  loom_low_rematerialization_candidate_t* candidates = NULL;
  iree_host_size_t tier_counts[LOOM_LOW_REMATERIALIZATION_TIER_COUNT] = {0};
  iree_status_t status = loom_low_rematerialization_plan_failure_batch(
      module, table, &facts, arena, &candidates, tier_counts);
  iree_host_size_t start = 0;
  for (uint32_t tier = 0;
       tier < LOOM_LOW_REMATERIALIZATION_TIER_COUNT &&
       iree_status_is_ok(status) && out_result->repaired_value_count == 0;
       ++tier) {
    if (tier_counts[tier] == 0) {
      continue;
    }
    status = loom_low_rematerialization_apply_batch(
        module, candidates + start, tier_counts[tier], schedule,
        /*spill_allocation=*/NULL, state, arena, &facts, out_result);
    start += tier_counts[tier];
  }
  loom_low_rematerialization_facts_release(&facts);
  if (iree_status_is_ok(status)) {
    status = loom_low_allocation_rematerialization_emit_summary(
        table, IREE_SV("allocation-failure"),
        table->failure.descriptor_reg_class_id, out_result, emitter);
  }
  return status;
}

// A completed allocation can keep inexpensive cross-block producers in
// registers while selecting other values for storage. Release that retained
// pressure in the same repair batch instead of discovering another spill set
// after each allocation. The allocator's remarks retain the effective budgets,
// including caller overrides; descriptor capacities alone are insufficient.
static iree_status_t loom_low_rematerialization_build_spill_pressure(
    const loom_low_allocation_table_t* table, iree_arena_allocator_t* arena,
    bool** out_pressure_classes) {
  const uint32_t class_count = table->target.descriptor_set->reg_class_count;
  uint32_t* budgets = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, class_count, sizeof(*budgets), (void**)&budgets));
  memset(budgets, 0xFF, class_count * sizeof(*budgets));
  for (iree_host_size_t i = 0; i < table->remark_count; ++i) {
    const loom_low_allocation_remark_t* remark = &table->remarks[i];
    const uint16_t class_id =
        table->assignments[remark->assignment_index].descriptor_reg_class_id;
    budgets[class_id] = iree_min(budgets[class_id], remark->budget_units);
  }
  bool* pressure_classes = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, class_count,
                                                 sizeof(*pressure_classes),
                                                 (void**)&pressure_classes));
  memset(pressure_classes, 0, class_count * sizeof(*pressure_classes));
  for (iree_host_size_t i = 0; i < table->liveness.pressure_summary_count;
       ++i) {
    const loom_liveness_pressure_summary_t* summary =
        &table->liveness.pressure_summaries[i];
    if (summary->value_class.type_kind == LOOM_TYPE_REGISTER) {
      const uint16_t class_id = summary->value_class.register_class_id;
      pressure_classes[class_id] = summary->peak_live_units > budgets[class_id];
    }
  }
  *out_pressure_classes = pressure_classes;
  return iree_ok_status();
}

static iree_status_t loom_low_allocation_rematerialize_spill_plans_impl(
    loom_module_t* module, const loom_low_allocation_table_t* table,
    bool reconstruct_constants, loom_low_rematerialization_state_t* state,
    iree_diagnostic_emitter_t emitter, iree_arena_allocator_t* arena,
    loom_low_rematerialization_batch_result_t* out_result) {
  *out_result = (loom_low_rematerialization_batch_result_t){0};
  if (table->spill_plan_count == 0) {
    return iree_ok_status();
  }
  const loom_liveness_analysis_t* liveness = &table->liveness;
  bool* pressure_classes = NULL;
  if (!reconstruct_constants) {
    IREE_RETURN_IF_ERROR(loom_low_rematerialization_build_spill_pressure(
        table, arena, &pressure_classes));
  }
  loom_low_rematerialization_candidate_t* candidates = NULL;
  iree_host_size_t count = 0;
  iree_host_size_t capacity = 0;
  for (loom_value_ordinal_t ordinal = 0; ordinal < liveness->value_count;
       ++ordinal) {
    const uint32_t assignment_index =
        table->assignment_indices_by_value_ordinal[ordinal];
    if (assignment_index == UINT32_MAX ||
        !iree_any_bit_set(table->rematerialization_flags[ordinal],
                          LOOM_LOW_REMATERIALIZATION_VALUE_ELIGIBLE)) {
      continue;
    }
    const loom_liveness_interval_t* interval =
        &liveness->intervals[liveness->value_interval_indices[ordinal]];
    // Additional roots have no input lifetimes to extend. Selected spill
    // roots retain their complete replay recipes and consumer-first order;
    // splitting them into a later tier can amplify pressure in the interim.
    const bool releases_cross_block_pressure =
        pressure_classes != NULL &&
        pressure_classes[interval->value_class.register_class_id] &&
        interval->block_count >= 2 &&
        loom_value_def_op(loom_module_value(module, interval->value_id))
                ->operand_count == 0;
    if (table->assignments[assignment_index].location_kind !=
            LOOM_LOW_ALLOCATION_LOCATION_SPILL_SLOT &&
        !releases_cross_block_pressure) {
      continue;
    }
    const uint16_t block_index = loom_liveness_block_index_at_point(
        liveness, interval->definition_point);
    const loom_cfg_block_info_t* block =
        table->cfg_graph.blocks != NULL ? &table->cfg_graph.blocks[block_index]
                                        : NULL;
    if (block != NULL && !block->reachable) {
      continue;
    }
    if (count == capacity) {
      IREE_RETURN_IF_ERROR(iree_arena_grow_array(arena, count, count + 1,
                                                 sizeof(*candidates), &capacity,
                                                 (void**)&candidates));
    }
    candidates[count++] = (loom_low_rematerialization_candidate_t){
        .value_id = interval->value_id,
        .definition_point = interval->definition_point,
        .block_preorder = block != NULL ? block->preorder : 0,
    };
  }
  if (count == 0) {
    return iree_ok_status();
  }
  loom_low_rematerialization_facts_t facts = {
      .module = module,
      .value_ids = liveness->value_ids,
      .value_count = liveness->value_count,
      .storage_origins = table->placement.tied_storage_origins_by_value_ordinal,
      .register_requirements = table->register_requirements,
      .liveness = liveness,
      .cfg_graph = &table->cfg_graph,
      .region = liveness->region,
      .reconstruct_constants = reconstruct_constants,
  };
  IREE_RETURN_IF_ERROR(loom_low_rematerialization_facts_initialize(
      &facts, &table->target, table->rematerialization_flags, arena));
  loom_low_rematerialization_candidate_sort(candidates, count);
  iree_status_t status = loom_low_rematerialization_apply_batch(
      module, candidates, count, /*schedule=*/NULL, table, state, arena, &facts,
      out_result);
  loom_low_rematerialization_facts_release(&facts);
  IREE_RETURN_IF_ERROR(status);
  // The first predicted spill triggers this repair; the batch can cover
  // additional classes from the same allocation snapshot.
  return loom_low_allocation_rematerialization_emit_summary(
      table, IREE_SV("spill-plan"),
      table->assignments[table->spill_plans[0].assignment_index]
          .descriptor_reg_class_id,
      out_result, emitter);
}

iree_status_t loom_low_allocation_rematerialize_spill_plans(
    loom_module_t* module, const loom_low_allocation_table_t* table,
    loom_low_rematerialization_state_t* state,
    iree_diagnostic_emitter_t emitter, iree_arena_allocator_t* arena,
    loom_low_rematerialization_batch_result_t* out_result) {
  return loom_low_allocation_rematerialize_spill_plans_impl(
      module, table, false, state, emitter, arena, out_result);
}

iree_status_t loom_low_allocation_reconstruct_spills(
    loom_module_t* module, const loom_low_allocation_table_t* table,
    loom_low_rematerialization_state_t* state,
    iree_diagnostic_emitter_t emitter, iree_arena_allocator_t* arena,
    loom_low_rematerialization_batch_result_t* out_result) {
  return loom_low_allocation_rematerialize_spill_plans_impl(
      module, table, true, state, emitter, arena, out_result);
}
