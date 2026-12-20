// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/frame.h"

#include <string.h>

#include "loom/codegen/low/allocation_live_range_splitting.h"
#include "loom/codegen/low/diagnostics.h"
#include "loom/codegen/low/function.h"
#include "loom/codegen/low/function_model.h"
#include "loom/codegen/low/guarded_motion.h"
#include "loom/codegen/low/loop_placement.h"
#include "loom/codegen/low/packet.h"
#include "loom/codegen/low/read_retention.h"
#include "loom/codegen/low/rematerialization.h"
#include "loom/codegen/low/representation_binding.h"
#include "loom/codegen/low/schedule/diagnostics.h"
#include "loom/codegen/low/schedule/run.h"
#include "loom/codegen/low/storage_layout.h"
#include "loom/error/error_catalog.h"
#include "loom/ops/low/ops.h"
#include "loom/rewrite/rewriter.h"

typedef struct loom_low_emission_frame_materialization_summary_t {
  // Cumulative spill storage materialized while building the final frame.
  uint64_t spill_storage_count;
  // Cumulative materialized spill storage byte size.
  uint64_t spill_storage_bytes;
  // Strongest byte alignment required by materialized spill storage.
  uint64_t spill_storage_minimum_alignment;
  // Cumulative spill stores materialized while building the final frame.
  uint64_t spill_store_count;
  // Cumulative materialized spill-store byte traffic.
  uint64_t spill_store_bytes;
  // Cumulative spill reloads materialized while building the final frame.
  uint64_t reload_count;
  // Cumulative materialized spill-reload byte traffic.
  uint64_t reload_bytes;
  // Cumulative materialized spill records retained for report detail rows.
  loom_low_allocation_materialized_spill_list_t spill_records;
} loom_low_emission_frame_materialization_summary_t;

static iree_status_t loom_low_emission_frame_reserve_bitmap(
    iree_host_size_t required_bit_count, iree_arena_allocator_t* arena,
    iree_bitmap_t* inout_values) {
  const iree_host_size_t required_word_count =
      iree_bitmap_calculate_words(required_bit_count);
  iree_host_size_t word_capacity =
      iree_bitmap_calculate_words(inout_values->bit_count);
  if (required_word_count > word_capacity) {
    const iree_host_size_t old_word_count = word_capacity;
    IREE_RETURN_IF_ERROR(
        iree_arena_grow_array(arena, old_word_count, required_word_count,
                              sizeof(*inout_values->words), &word_capacity,
                              (void**)&inout_values->words));
    memset(inout_values->words + old_word_count, 0,
           (word_capacity - old_word_count) * sizeof(*inout_values->words));
    inout_values->bit_count = word_capacity * IREE_BITMAP_BITS_PER_WORD;
  }
  return iree_ok_status();
}

static iree_status_t loom_low_emission_frame_record_value_list(
    const loom_value_id_t* value_ids, iree_host_size_t value_count,
    iree_arena_allocator_t* arena, iree_bitmap_t* inout_values) {
  iree_host_size_t required_bit_count = 0;
  for (iree_host_size_t i = 0; i < value_count; ++i) {
    required_bit_count =
        iree_max(required_bit_count, (iree_host_size_t)value_ids[i] + 1);
  }
  IREE_RETURN_IF_ERROR(loom_low_emission_frame_reserve_bitmap(
      required_bit_count, arena, inout_values));
  for (iree_host_size_t i = 0; i < value_count; ++i) {
    iree_bitmap_set(*inout_values, value_ids[i]);
  }
  return iree_ok_status();
}

// Retains each materialized value in a register for all later frame builds.
// Allocation cannot select an already retained value for another spill plan,
// so every non-empty materialization batch strictly reduces the remaining
// population of spillable program values. Target lowering extends this set
// with register helpers it creates while rewriting the traffic. Existing
// CFG-edge payloads remain spillable independently of their block arguments.
static iree_status_t loom_low_emission_frame_record_spill_plan_values(
    const loom_low_allocation_spill_plan_t* spill_plans,
    iree_host_size_t spill_plan_count, iree_arena_allocator_t* arena,
    iree_bitmap_t* inout_values) {
  iree_host_size_t required_bit_count = 0;
  for (iree_host_size_t i = 0; i < spill_plan_count; ++i) {
    required_bit_count = iree_max(
        required_bit_count, (iree_host_size_t)spill_plans[i].value_id + 1);
  }
  IREE_RETURN_IF_ERROR(loom_low_emission_frame_reserve_bitmap(
      required_bit_count, arena, inout_values));
  for (iree_host_size_t i = 0; i < spill_plan_count; ++i) {
    const loom_value_id_t value_id = spill_plans[i].value_id;
    IREE_ASSERT(!iree_bitmap_test(*inout_values, value_id));
    iree_bitmap_set(*inout_values, value_id);
  }
  return iree_ok_status();
}

static void loom_low_emission_frame_record_arena_high_water(
    const iree_arena_allocator_t* arena, iree_host_size_t baseline_used_bytes,
    iree_host_size_t baseline_owned_bytes,
    loom_low_planning_arena_statistics_t* statistics) {
  IREE_ASSERT_GE(arena->used_allocation_size, baseline_used_bytes);
  IREE_ASSERT_GE(arena->total_allocation_size, baseline_owned_bytes);
  if (arena->used_allocation_size < baseline_used_bytes ||
      arena->total_allocation_size < baseline_owned_bytes) {
    return;
  }
  statistics->used_bytes_high_water =
      iree_max(statistics->used_bytes_high_water,
               (uint64_t)(arena->used_allocation_size - baseline_used_bytes));
  statistics->owned_bytes_high_water =
      iree_max(statistics->owned_bytes_high_water,
               (uint64_t)(arena->total_allocation_size - baseline_owned_bytes));
}

static void loom_low_emission_frame_record_memory_high_water(
    const iree_arena_checkpoint_t* frame_checkpoint,
    const iree_arena_allocator_t* repair_arena,
    const iree_arena_allocator_t* scratch_arena,
    loom_low_planning_statistics_t* statistics) {
  if (statistics == NULL) {
    return;
  }
  loom_low_emission_frame_record_arena_high_water(
      frame_checkpoint->arena, frame_checkpoint->used_allocation_size,
      frame_checkpoint->total_allocation_size, &statistics->memory.frame_arena);
  loom_low_emission_frame_record_arena_high_water(
      repair_arena, /*baseline_used_bytes=*/0, /*baseline_owned_bytes=*/0,
      &statistics->memory.repair_arena);
  loom_low_emission_frame_record_arena_high_water(
      scratch_arena, /*baseline_used_bytes=*/0, /*baseline_owned_bytes=*/0,
      &statistics->memory.scratch_arena);
}

#if IREE_STATISTICS_ENABLE
static void loom_low_emission_frame_record_system_allocation_delta(
    const iree_arena_block_pool_t* block_pool,
    const iree_arena_block_pool_statistics_t* before,
    loom_low_planning_statistics_t* statistics) {
  iree_arena_block_pool_statistics_t after = {0};
  iree_arena_block_pool_query_statistics(block_pool, &after);
  IREE_ASSERT_GE(after.block_system_allocation_count,
                 before->block_system_allocation_count);
  IREE_ASSERT_GE(after.block_system_allocation_bytes,
                 before->block_system_allocation_bytes);
  IREE_ASSERT_GE(after.oversized_allocation_count,
                 before->oversized_allocation_count);
  IREE_ASSERT_GE(after.oversized_allocation_bytes,
                 before->oversized_allocation_bytes);
  if (after.block_system_allocation_count <
          before->block_system_allocation_count ||
      after.block_system_allocation_bytes <
          before->block_system_allocation_bytes ||
      after.oversized_allocation_count < before->oversized_allocation_count ||
      after.oversized_allocation_bytes < before->oversized_allocation_bytes) {
    return;
  }
  statistics->flags |= LOOM_LOW_PLANNING_STATISTICS_FLAG_SYSTEM_ALLOCATIONS;
  statistics->memory.block_system_allocation_count =
      after.block_system_allocation_count -
      before->block_system_allocation_count;
  statistics->memory.block_system_allocation_bytes =
      after.block_system_allocation_bytes -
      before->block_system_allocation_bytes;
  statistics->memory.oversized_allocation_count =
      after.oversized_allocation_count - before->oversized_allocation_count;
  statistics->memory.oversized_allocation_bytes =
      after.oversized_allocation_bytes - before->oversized_allocation_bytes;
}
#endif  // IREE_STATISTICS_ENABLE

static void loom_low_emission_frame_advance_repair_iteration(
    loom_low_planning_statistics_t* statistics) {
  if (statistics != NULL) {
    ++statistics->repair.iteration_count;
  }
}

static bool loom_low_emission_frame_input_has_retained_read(
    const loom_value_t* value, const loom_low_resolved_target_t* target) {
  const loom_low_read_retention_t* rule = target->target_facts->read_retention;
  const loom_low_descriptor_set_t* descriptors = target->descriptor_set;
  const loom_use_t* use = NULL;
  loom_value_for_each_use(value, use) {
    const loom_op_t* user = loom_use_user_op(*use);
    loom_low_descriptor_packet_t packet = {0};
    loom_low_descriptor_packet_initialize(descriptors, user, &packet);
    if (packet.kind == LOOM_LOW_DESCRIPTOR_PACKET_NONE) {
      continue;
    }
    const loom_low_descriptor_t* descriptor = packet.descriptor;
    if (!iree_any_bit_set(
            loom_low_descriptor_set_descriptor_view(descriptors, descriptor)
                ->instruction_class_flags,
            rule->reader_classes)) {
      continue;
    }
    for (uint16_t i = descriptor->result_count; i < descriptor->operand_count;
         ++i) {
      const loom_low_operand_t* operand =
          loom_low_descriptor_operand(descriptors, descriptor, i);
      if ((operand->source_value_index == loom_use_operand_index(*use) ||
           (iree_any_bit_set(operand->flags, LOOM_LOW_OPERAND_FLAG_VARIADIC) &&
            loom_use_operand_index(*use) >= operand->source_value_index)) &&
          operand->role == rule->retained_operand_role &&
          loom_low_descriptor_operand_maps_to_packet_operand(descriptors,
                                                             descriptor, i)) {
        return true;
      }
    }
  }
  return false;
}

static iree_status_t loom_low_emission_frame_rename_fixed_inputs(
    loom_low_function_context_t* context,
    const loom_low_emission_frame_options_t* options,
    iree_arena_allocator_t* scratch_arena) {
  const loom_low_resolved_target_t* target = &context->target;
  if (options->allocation_fixed_value_count == 0 || context->error_count != 0 ||
      target->target_facts == NULL ||
      target->target_facts->read_retention == NULL ||
      target->target_facts->storage.snapshot.subgroup_size !=
          target->target_facts->read_retention->subgroup_size) {
    return iree_ok_status();
  }
  loom_module_t* module = context->module;
  loom_local_value_domain_t* domain = &context->value_domain;
  const loom_value_ordinal_t original_value_count = domain->value_count;
  loom_block_t* entry = loom_region_entry_block(context->body);
  loom_op_t* body_first_op =
      context->requirements.entry_preamble_end != NULL
          ? context->requirements.entry_preamble_end->next_op
          : entry->first_op;
  iree_bitmap_t eligible = {0};
  iree_bitmap_t selected = {0};
  IREE_RETURN_IF_ERROR(loom_low_emission_frame_reserve_bitmap(
      original_value_count, scratch_arena, &eligible));
  IREE_RETURN_IF_ERROR(loom_low_emission_frame_reserve_bitmap(
      original_value_count, scratch_arena, &selected));
  for (iree_host_size_t i = 0; i < options->allocation_fixed_value_count; ++i) {
    const loom_value_id_t value_id =
        options->allocation_fixed_values[i].value_id;
    if (value_id >= module->values.count) {
      continue;
    }
    const loom_value_t* value = loom_module_value(module, value_id);
    const loom_op_t* definition =
        loom_value_is_block_arg(value) ? NULL : loom_value_def_op(value);
    if (loom_value_is_block_arg(value)
            ? loom_value_def_block(value) != entry
            : definition == NULL || definition->parent_block != entry ||
                  !loom_low_live_in_isa(definition)) {
      continue;
    }
    const loom_type_t type = loom_module_value_type(module, value_id);
    if (!loom_low_type_is_register(type) ||
        !iree_string_view_equal(
            loom_low_descriptor_set_string(
                target->descriptor_set,
                target->descriptor_set
                    ->reg_classes[loom_low_register_type_class_id(type)]
                    .name_string_ref),
            target->target_facts->read_retention->register_class)) {
      continue;
    }
    iree_bitmap_set(eligible,
                    loom_local_value_domain_ordinal(domain, value_id));
  }
  // The canonical owner makes alias-only readers visible without following
  // def/use chains. Each eligible component is selected at most once.
  for (loom_value_ordinal_t i = 0; i < original_value_count; ++i) {
    const loom_value_ordinal_t origin =
        context->storage_origins != NULL ? context->storage_origins[i] : i;
    if (iree_bitmap_test(eligible, origin) &&
        loom_low_emission_frame_input_has_retained_read(
            loom_module_value(module, domain->value_ids[i]), target)) {
      iree_bitmap_set(selected, origin);
      iree_bitmap_reset(eligible, origin);
    }
  }

  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, scratch_arena);
  iree_status_t status = iree_ok_status();
  for (loom_value_ordinal_t i = 0;
       i < original_value_count && iree_status_is_ok(status); ++i) {
    if (!iree_bitmap_test(selected, i)) {
      continue;
    }
    const loom_value_id_t value_id = domain->value_ids[i];
    loom_builder_set_before(&rewriter.builder, body_first_op);
    loom_op_t* transfer = NULL;
    status = loom_low_copy_build(&rewriter.builder, value_id, false,
                                 loom_module_value_type(module, value_id),
                                 LOOM_LOCATION_NONE, &transfer);
    loom_value_ordinal_t copy_ordinal = LOOM_VALUE_ORDINAL_INVALID;
    if (iree_status_is_ok(status)) {
      status = loom_local_value_domain_register_value(
          domain, loom_low_copy_result(transfer), &copy_ordinal);
    }
    if (iree_status_is_ok(status)) {
      ++context->requirements.node_count;
      status = loom_rewriter_try_set_derived_value_name(
          &rewriter, value_id, loom_low_copy_result(transfer),
          IREE_SV("input"));
    }
    if (iree_status_is_ok(status)) {
      // The input identity still supplies its entry preamble and metadata.
      // Body operand uses are dominated by the new non-consuming copy.
      const loom_value_t* value = loom_module_value(module, value_id);
      for (uint32_t use_index = value->use_count;
           use_index != 0 && iree_status_is_ok(status);) {
        const loom_use_t use = loom_value_uses(value)[--use_index];
        loom_op_t* user = loom_use_user_op(use);
        if (user == transfer || loom_low_live_in_isa(user) ||
            loom_low_resource_isa(user)) {
          continue;
        }
        status = loom_rewriter_set_operand(&rewriter, user,
                                           loom_use_operand_index(use),
                                           loom_low_copy_result(transfer));
      }
    }
    if (iree_status_is_ok(status) && context->storage_origins != NULL) {
      // Temporarily publish the replacement at its old root. All original
      // aliases still name that root and are translated together below.
      context->storage_origins[i] = copy_ordinal;
    }
    if (iree_status_is_ok(status)) {
      // Keep transfers at the entry boundary. Vacating later inputs first lets
      // earlier preserved values reuse their fixed slots instead of extending
      // every input's reservation across the whole transfer sequence.
      body_first_op = transfer;
    }
  }
  if (iree_status_is_ok(status) && context->storage_origins != NULL) {
    for (loom_value_ordinal_t i = 0; i < original_value_count; ++i) {
      if (!iree_bitmap_test(selected, i)) {
        context->storage_origins[i] =
            context->storage_origins[context->storage_origins[i]];
      }
    }
    for (loom_value_ordinal_t i = 0; i < original_value_count; ++i) {
      if (iree_bitmap_test(selected, i)) {
        context->storage_origins[i] = i;
      }
    }
  }
  loom_rewriter_deinitialize(&rewriter);
  return status;
}

typedef struct loom_low_source_order_trial_t {
  // Block indices are stable across spill insertion. The latches must outlive
  // the trial frame so later repair can schedule the lowered stores in place.
  iree_arena_allocator_t* arena;
  // Blocks eligible to change order in the trial.
  iree_bitmap_t blocks;
  // Unique latches eligible to carry whole updates through spill repair.
  iree_bitmap_t latches;
} loom_low_source_order_trial_t;

// A part already saved at the concat does not live through the backedge.
static bool loom_low_emission_frame_spills_backedge_part(
    const loom_low_placement_table_t* placement, loom_value_ordinal_t ordinal) {
  const loom_low_placement_relation_range_t uses =
      loom_low_placement_relation_range_for_source_value_ordinal(placement,
                                                                 ordinal);
  if (uses.count != 1) {
    return false;
  }
  const uint32_t index =
      placement->relation_indices_by_source_ordinal[uses.start];
  const loom_low_placement_relation_flags_t flags =
      placement->relations[index].flags;
  return iree_any_bit_set(flags,
                          LOOM_LOW_PLACEMENT_RELATION_FLAG_BACKEDGE_PART) &&
         !iree_any_bit_set(flags,
                           LOOM_LOW_PLACEMENT_RELATION_FLAG_CAPTURED_PART);
}

// A moved definition can nominate a fitting block. A spilled part of a
// decomposed loop update can also nominate its latch for whole transport.
static iree_status_t loom_low_emission_frame_find_source_order_blocks(
    const loom_local_value_domain_t* value_domain,
    const loom_low_emission_frame_t* frame,
    loom_low_source_order_trial_t* trial) {
  if (frame->schedule.scopes.scope_count != 0) {
    return iree_ok_status();
  }
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       iree_status_is_ok(status) && i < frame->allocation.spill_plan_count;
       ++i) {
    const loom_value_ordinal_t ordinal = loom_local_value_domain_ordinal(
        value_domain, frame->allocation.spill_plans[i].value_id);
    const loom_liveness_interval_t* interval =
        loom_liveness_interval_for_value_ordinal(&frame->allocation.liveness,
                                                 ordinal);
    if (interval->block_count != 1) {
      continue;
    }
    const uint32_t index =
        loom_low_schedule_value_producer_node(&frame->schedule, ordinal);
    if (index == LOOM_LOW_SCHEDULE_NODE_NONE) {
      continue;
    }
    const loom_low_schedule_node_t* producer = &frame->schedule.nodes[index];
    const loom_low_schedule_block_t* block =
        &frame->schedule.blocks[producer->block_index];
    if (trial->latches.words &&
        iree_bitmap_test(trial->latches, producer->block_index)) {
      continue;
    }
    // A loop payload may exceed the bank in every order. Packing each
    // update near its producers lets it spill as a unit, retiring temporary
    // registers before the next update even when the payload cannot fit.
    if (loom_low_emission_frame_spills_backedge_part(
            &frame->allocation.placement, ordinal)) {
      if (!trial->latches.words) {
        status = loom_low_emission_frame_reserve_bitmap(
            frame->schedule.block_count, trial->arena, &trial->latches);
      }
      if (iree_status_is_ok(status)) {
        iree_bitmap_set(trial->latches, producer->block_index);
      }
    } else if (!block->source_registers_fit ||
               index - block->node_start == producer->scheduled_ordinal) {
      continue;
    }
    if (iree_status_is_ok(status) && !trial->blocks.words) {
      status = loom_low_emission_frame_reserve_bitmap(
          frame->schedule.block_count, trial->arena, &trial->blocks);
    }
    if (iree_status_is_ok(status)) {
      iree_bitmap_set(trial->blocks, producer->block_index);
    }
  }
  return status;
}

static iree_status_t loom_low_emission_frame_build_impl(
    loom_module_t* module, loom_op_t* low_func_op,
    const loom_low_emission_frame_options_t* options,
    const loom_low_schedule_retained_blocks_t* retained_blocks,
    const loom_low_allocation_table_t* retained_location_table,
    loom_low_placement_pair_use_list_t preferred_pair_uses,
    iree_bitmap_t required_register_values,
    iree_bitmap_t expanded_execution_values,
    iree_bitmap_t per_user_placement_values, iree_arena_allocator_t* arena,
    loom_low_planning_statistics_t* statistics,
    loom_low_source_order_trial_t* source_order_trial,
    bool* out_locations_replayed, loom_low_emission_frame_t* out_frame) {
  *out_frame = (loom_low_emission_frame_t){
      .module = module,
      .function_op = low_func_op,
  };
  if (out_locations_replayed != NULL) {
    *out_locations_replayed = false;
  }
  if (statistics != NULL) {
    ++statistics->frame_build_count;
  }

  loom_low_function_model_t model = {0};
  loom_low_function_context_t context = {0};
  iree_status_t status = loom_low_function_context_initialize(
      module, low_func_op, options->resolved_target,
      options->function_target_facts, options->descriptor_registry,
      options->emitter,
      LOOM_LOW_FUNCTION_MODEL_FLAG_REGION_TREE |
          LOOM_LOW_FUNCTION_MODEL_FLAG_REQUIRE_SCHEDULE_MODEL,
      options->allocation_fixed_value_count, arena, &context);
  if (iree_status_is_ok(status) && context.target.schedule_model == NULL) {
    out_frame->target = context.target;
    loom_low_function_context_deinitialize(&context);
    return status;
  }
  iree_arena_allocator_t preparation_arena;
  iree_arena_initialize(arena->block_pool, &preparation_arena);
  if (iree_status_is_ok(status)) {
    status = loom_low_emission_frame_rename_fixed_inputs(&context, options,
                                                         &preparation_arena);
  }
  iree_arena_deinitialize(&preparation_arena);
  if (iree_status_is_ok(status)) {
    status = loom_low_function_model_build(&context, arena, &model);
  }
  loom_low_function_context_deinitialize(&context);
  const loom_low_storage_transport_t* storage_transport = NULL;
  if (iree_status_is_ok(status) && model.context.error_count == 0) {
    status = loom_low_storage_transport_build(
        &model, options->synchronous_storage_spaces, arena, &storage_transport);
  }
  if (iree_status_is_ok(status) && model.context.error_count == 0 &&
      options->residency_query != NULL) {
    if (model.context.target.target_facts == NULL) {
      status = loom_low_diagnostic_emit_missing_target(module, low_func_op,
                                                       options->emitter);
      ++model.context.error_count;
    } else {
      out_frame->residency = options->residency_query(
          &model.context.target,
          &model.context.requirements.storage_layout.space_sizes);
    }
  }
  loom_low_schedule_options_t schedule_options = {
      .storage_transport = storage_transport,
      .retained_blocks = retained_blocks,
      .ordered_latches = options->ordered_latches,
      .memory_accesses = options->memory_accesses,
      .loop_execution = options->loop_execution,
      .residency = out_frame->residency,
      .allocation_budgets = options->allocation_budgets,
      .allocation_budget_count = options->allocation_budget_count,
      .allocation_reserved_ranges = options->allocation_reserved_ranges,
      .allocation_reserved_range_count =
          options->allocation_reserved_range_count,
      .call_contracts = &options->call_contracts,
      .pair_affinities = options->schedule_pair_affinities,
      .preferred_pair_uses = preferred_pair_uses,
      .required_register_values = required_register_values,
      .per_user_placement_values = per_user_placement_values,
      .structural_state_reads = options->schedule_structural_state_reads,
      .structural_models = options->schedule_structural_models,
      .diagnostic_flags = options->schedule_diagnostic_flags,
      .flags = options->schedule_flags,
      .strategy = options->schedule_strategy,
      .emitter = options->emitter,
  };
  if (options->storage_lease_provider != NULL || source_order_trial != NULL) {
    schedule_options.flags |=
        LOOM_LOW_SCHEDULE_FLAG_RETAIN_VALUE_PRODUCER_NODES;
  }
  if (source_order_trial != NULL) {
    schedule_options.flags |= LOOM_LOW_SCHEDULE_FLAG_RETAIN_SOURCE_REGISTER_FIT;
  }
  if (iree_status_is_ok(status) && model.context.body->block_count > 1 &&
      options->schedule_strategy == LOOM_LOW_SCHEDULE_STRATEGY_RESOURCE_STALL) {
    schedule_options.flags |= LOOM_LOW_SCHEDULE_FLAG_RETAIN_BLOCK_PRESSURE;
    if (retained_blocks == NULL &&
        loom_low_function_schedule(low_func_op) != LOOM_LOW_SCHEDULE_LOCKED &&
        loom_low_function_allocation(low_func_op) !=
            LOOM_LOW_ALLOCATION_FIXED) {
      schedule_options.flags |=
          LOOM_LOW_SCHEDULE_FLAG_RETAIN_SOURCE_SUFFIX_BOUNDS;
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_low_schedule_function(&model, &schedule_options, arena,
                                        &out_frame->schedule);
  }
  loom_low_storage_lease_table_t storage_leases = {0};
  if (iree_status_is_ok(status) && out_frame->schedule.error_count == 0 &&
      options->storage_lease_provider != NULL) {
    status = loom_low_storage_lease_build(&out_frame->schedule,
                                          options->storage_lease_provider,
                                          arena, &storage_leases);
  }

  loom_low_allocation_options_t allocation_options = {
      .flags = options->allocation_flags,
      .schedule = &out_frame->schedule,
      .budgets = options->allocation_budgets,
      .budget_count = options->allocation_budget_count,
      .fixed_values = options->allocation_fixed_values,
      .fixed_value_count = options->allocation_fixed_value_count,
      .entry_locations = options->allocation_entry_locations,
      .entry_location_count = options->allocation_entry_location_count,
      .entry_values = options->allocation_entry_values,
      .entry_value_count = options->allocation_entry_value_count,
      .exit_locations = options->allocation_exit_locations,
      .exit_location_count = options->allocation_exit_location_count,
      .call_contracts = options->call_contracts,
      .storage_transport = storage_transport,
      .move_storage_spaces = options->synchronous_storage_spaces,
      .reserved_ranges = options->allocation_reserved_ranges,
      .reserved_range_count = options->allocation_reserved_range_count,
      .required_register_values = required_register_values,
      .expanded_execution_values = expanded_execution_values,
      .residency = out_frame->residency,
      .storage_leases = storage_leases,
      .instruction_preferences = options->instruction_preferences,
      .has_allocation_repair = options->has_allocation_repair,
      .emitter = options->emitter,
  };
  if (iree_status_is_ok(status) && out_frame->schedule.error_count == 0) {
    if (statistics != NULL) {
      ++statistics->allocation_run_count;
    }
    if (retained_location_table != NULL) {
      if (statistics != NULL) {
        ++statistics->retained_location_replay_count;
      }
      status = loom_low_allocation_try_replay_locations(
          &model, &allocation_options, retained_location_table, arena,
          &out_frame->allocation, out_locations_replayed);
    } else {
      status = loom_low_allocate_function(&model, &allocation_options, arena,
                                          &out_frame->allocation);
    }
  }
  if (iree_status_is_ok(status)) {
    out_frame->target = out_frame->schedule.target;
    if (source_order_trial != NULL &&
        out_frame->allocation.spill_plan_count != 0 &&
        out_frame->allocation.error_count == 0) {
      status = loom_low_emission_frame_find_source_order_blocks(
          &model.context.value_domain, out_frame, source_order_trial);
    }
  }
  loom_low_function_model_deinitialize(&model);
  return status;
}

static iree_status_t loom_low_emission_frame_emit_diagnostics(
    const loom_low_emission_frame_options_t* options,
    const loom_low_emission_frame_t* frame) {
  IREE_RETURN_IF_ERROR(loom_low_schedule_diagnostics_emit(
      &frame->schedule, options->schedule_diagnostic_flags, options->emitter));
  if (frame->schedule.error_count != 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_low_schedule_borrow_diagnostics_emit(
      &frame->schedule, options->emitter));
  return loom_low_allocation_diagnostics_emit(
      &frame->allocation, options->allocation_diagnostic_flags,
      options->emitter);
}

static iree_status_t loom_low_emission_frame_lower_spill_traffic(
    const loom_low_emission_frame_options_t* frame_options,
    const loom_low_emission_frame_spill_free_options_t* options,
    loom_module_t* module, loom_op_t* low_func_op,
    iree_arena_allocator_t* arena, loom_low_planning_statistics_t* statistics,
    loom_low_emission_frame_lower_spill_traffic_result_t* out_result) {
  *out_result = (loom_low_emission_frame_lower_spill_traffic_result_t){0};
  if (options->lower_spill_traffic == NULL) {
    return iree_ok_status();
  }
  if (statistics != NULL) {
    ++statistics->repair.spill_traffic_lowering_count;
  }
  return options->lower_spill_traffic(
      options->lower_spill_traffic_user_data, module, low_func_op,
      frame_options->emitter, arena, out_result);
}

static iree_status_t loom_low_emission_frame_append_materialized_spill_records(
    const loom_low_allocation_materialized_spill_t* records,
    iree_host_size_t record_count,
    loom_low_allocation_materialized_spill_list_t* list,
    iree_arena_allocator_t* arena) {
  if (record_count == 0) {
    return iree_ok_status();
  }
  loom_low_allocation_materialized_spill_vec_t* vec = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(arena, sizeof(*vec), (void**)&vec));
  loom_low_allocation_materialized_spill_t* record_copy = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, record_count, sizeof(*record_copy), (void**)&record_copy));
  memcpy(record_copy, records, record_count * sizeof(*record_copy));
  *vec = (loom_low_allocation_materialized_spill_vec_t){
      .records = record_copy,
      .record_count = record_count,
  };
  if (list->tail) {
    list->tail->next = vec;
  } else {
    list->head = vec;
  }
  list->tail = vec;
  // Every record describes a distinct valid uint32 value ID. Frame construction
  // retains each value after its first materialization, so the accumulated
  // count is representable even when iree_host_size_t is 32 bits.
  list->record_count += record_count;
  return iree_ok_status();
}

static void loom_low_emission_frame_accumulate_materialization(
    const loom_low_allocation_materialization_result_t* result,
    loom_low_emission_frame_materialization_summary_t* summary) {
  summary->spill_storage_count += result->storage_count;
  summary->spill_storage_bytes += result->storage_bytes;
  summary->spill_storage_minimum_alignment =
      iree_max(summary->spill_storage_minimum_alignment,
               result->storage_minimum_alignment);
  summary->spill_store_count += result->spill_count;
  summary->spill_store_bytes += result->spill_bytes;
  summary->reload_count += result->reload_count;
  summary->reload_bytes += result->reload_bytes;
}

static bool loom_low_emission_frame_crosses_new_pressure_cliff(
    loom_target_residency_view_t residency,
    const uint32_t* baseline_units_by_reg_class,
    const loom_low_allocation_table_t* allocation) {
  if (loom_target_residency_model_is_empty(residency.model)) {
    return false;
  }
  return loom_target_residency_any_resource_tier_decreases(
      residency, baseline_units_by_reg_class,
      allocation->physical_extents.ends_by_reg_class,
      allocation->physical_extents.count);
}

// Publishes a completed local frame and repairs retained pointers to fields
// within the frame itself. The schedule builder binds the loop nest to its CFG;
// a by-value frame copy must rebind that relationship to the destination.
static void loom_low_emission_frame_publish(
    const loom_low_emission_frame_t* source,
    loom_low_emission_frame_t* destination) {
  *destination = *source;
  destination->schedule.loop_nest.graph = &destination->schedule.cfg_graph;
}

// The original order requires memory spills. Prefer eliminating them.
// Otherwise start with the order that needs less traffic and check what
// it costs to recreate the definitions displaced by that choice.
static bool loom_low_emission_frame_reduces_spill_cost(
    const loom_low_allocation_table_t* baseline,
    const loom_low_allocation_table_t* candidate) {
  if (candidate->spill_traffic_bytes == 0) {
    return true;
  }
  const bool prefer_candidate =
      candidate->spill_traffic_bytes != baseline->spill_traffic_bytes
          ? candidate->spill_traffic_bytes < baseline->spill_traffic_bytes
          : candidate->spill_plan_count < baseline->spill_plan_count;
  const loom_low_allocation_table_t* preferred =
      prefer_candidate ? candidate : baseline;
  const loom_low_allocation_table_t* other =
      prefer_candidate ? baseline : candidate;
  if (preferred->spill_reconstruction_bytes <=
      other->spill_reconstruction_bytes) {
    return prefer_candidate;
  }
  // Excess writes alone can outweigh all transfers in the other order.
  const uint64_t excess =
      preferred->spill_reconstruction_bytes - other->spill_reconstruction_bytes;
  if (excess > other->spill_traffic_bytes) {
    return !prefer_candidate;
  }
  // Repair recreates definitions before it places stack transfers. If even
  // the smaller volume of repeated writes exceeds both transfer estimates,
  // prefer displacing fewer values since repair changes their live ranges.
  if (other->spill_reconstruction_bytes > other->spill_traffic_bytes &&
      preferred->spill_plan_count > other->spill_plan_count) {
    return !prefer_candidate;
  }
  return prefer_candidate;
}

// Replaces the accepted frame and its arena storage with the winning trial.
static void loom_low_emission_frame_accept_trial(
    const loom_low_emission_frame_t* trial, iree_arena_allocator_t* trial_arena,
    const iree_arena_checkpoint_t* frame_checkpoint,
    loom_low_emission_frame_t* frame) {
  iree_arena_checkpoint_restore(frame_checkpoint);
  iree_arena_transfer(trial_arena, frame_checkpoint->arena);
  loom_low_emission_frame_publish(trial, frame);
}

// Retains the accepted frame while measuring a pair-replication trial. Rollback
// restores its original operations and operands, so rejection needs no rebuild.
static iree_status_t loom_low_emission_frame_try_pair_replication(
    loom_module_t* module, loom_op_t* low_func_op,
    const loom_low_emission_frame_options_t* frame_options,
    iree_bitmap_t required_register_values,
    iree_bitmap_t expanded_execution_values,
    iree_bitmap_t per_user_placement_values,
    const iree_arena_checkpoint_t* frame_checkpoint,
    iree_arena_allocator_t* repair_arena, iree_arena_allocator_t* scratch_arena,
    loom_low_planning_statistics_t* statistics,
    loom_low_emission_frame_t* frame) {
  if (statistics != NULL) {
    ++statistics->repair.pair_replication_attempt_count;
  }
  loom_low_allocation_pair_replication_result_t replication = {0};
  IREE_RETURN_IF_ERROR(loom_low_allocation_replicate_pair_sources(
      module, &frame->allocation, frame->schedule.placement_pair_uses,
      repair_arena, &replication));
  if (replication.edit_count == 0) {
    return iree_ok_status();
  }
  if (statistics != NULL) {
    statistics->repair.pair_replication_edit_count += replication.edit_count;
  }
  loom_low_emission_frame_advance_repair_iteration(statistics);
  loom_low_emission_frame_t trial = {0};
  IREE_RETURN_IF_ERROR(loom_low_emission_frame_build_impl(
      module, low_func_op, frame_options, NULL, NULL,
      frame->schedule.placement_pair_uses, required_register_values,
      expanded_execution_values, per_user_placement_values, scratch_arena,
      statistics, NULL, NULL, &trial));
  bool rejected =
      trial.schedule.error_count != 0 || trial.allocation.error_count != 0 ||
      trial.allocation.spill_plan_count != 0 ||
      trial.allocation.spill_count != 0 ||
      loom_low_emission_frame_crosses_new_pressure_cliff(
          trial.residency, frame->allocation.physical_extents.ends_by_reg_class,
          &trial.allocation);
  if (!rejected) {
    uint64_t satisfied_packet_savings = 0;
    IREE_RETURN_IF_ERROR(loom_low_allocation_satisfied_pair_packet_savings(
        &trial.allocation, trial.schedule.placement_pair_uses,
        &satisfied_packet_savings));
    // Cross-add to compare net savings without signed arithmetic:
    // new_savings - new_moves > baseline_savings - baseline_moves.
    const uint64_t baseline_net_side =
        replication.baseline_satisfied_packet_savings +
        trial.allocation.packet_move_count;
    const uint64_t replicated_net_side =
        satisfied_packet_savings + frame->allocation.packet_move_count;
    rejected = replicated_net_side <= baseline_net_side;
  }
  loom_low_emission_frame_record_memory_high_water(
      frame_checkpoint, repair_arena, scratch_arena, statistics);
  if (rejected) {
    if (statistics != NULL) {
      ++statistics->repair.pair_replication_rejection_count;
    }
    IREE_RETURN_IF_ERROR(loom_low_allocation_rollback_pair_replication(
        module, &replication, scratch_arena));
    loom_low_emission_frame_record_memory_high_water(
        frame_checkpoint, repair_arena, scratch_arena, statistics);
    iree_arena_reset(scratch_arena);
  } else {
    loom_low_emission_frame_accept_trial(&trial, scratch_arena,
                                         frame_checkpoint, frame);
  }
  return iree_ok_status();
}

// Evaluates one batch of guarded placements against the accepted native frame.
// No producer model is live during mutation, and rejection restores the exact
// source order before reusing the retained baseline tables.
static iree_status_t loom_low_emission_frame_try_guarded_motion(
    loom_module_t* module, loom_op_t* low_func_op,
    const loom_low_emission_frame_options_t* options,
    iree_bitmap_t required_register_values,
    iree_bitmap_t expanded_execution_values,
    iree_bitmap_t per_user_placement_values,
    const iree_arena_checkpoint_t* frame_checkpoint,
    iree_arena_allocator_t* repair_arena, iree_arena_allocator_t* scratch_arena,
    loom_low_planning_statistics_t* statistics,
    loom_low_emission_frame_t* frame) {
  if (options->schedule_strategy != LOOM_LOW_SCHEDULE_STRATEGY_RESOURCE_STALL) {
    return iree_ok_status();
  }
  loom_low_guarded_motion_plan_t plan = {0};
  IREE_RETURN_IF_ERROR(
      loom_low_guarded_motion_plan(&frame->schedule, repair_arena, &plan));
  if (plan.region_count == 0) {
    return iree_ok_status();
  }
  loom_rewriter_t rewriter = {0};
  loom_rewriter_initialize(&rewriter, module, repair_arena);
  iree_status_t status = loom_low_guarded_motion_apply(&rewriter, &plan);
  loom_low_emission_frame_t trial = {0};
  bool locations_replayed = false;
  if (iree_status_is_ok(status)) {
    loom_low_emission_frame_advance_repair_iteration(statistics);
    const loom_low_schedule_retained_blocks_t retained_blocks = {
        .schedule = &frame->schedule,
        .changed_blocks = plan.changed_blocks,
    };
    status = loom_low_emission_frame_build_impl(
        module, low_func_op, options, &retained_blocks, &frame->allocation,
        loom_low_placement_pair_use_list_empty(), required_register_values,
        expanded_execution_values, per_user_placement_values, scratch_arena,
        statistics, NULL, &locations_replayed, &trial);
  }
  bool rejected = !iree_status_is_ok(status);
  if (!rejected) {
    rejected = !locations_replayed || trial.schedule.error_count != 0 ||
               trial.allocation.error_count != 0 ||
               trial.allocation.spill_plan_count != 0 ||
               trial.allocation.spill_count != 0 ||
               trial.allocation.packet_move_count >
                   frame->allocation.packet_move_count ||
               loom_low_emission_frame_crosses_new_pressure_cliff(
                   trial.residency,
                   frame->allocation.physical_extents.ends_by_reg_class,
                   &trial.allocation) ||
               !loom_low_guarded_motion_improves_schedule(
                   &plan, &frame->schedule, &trial.schedule);
  }
  if (!rejected &&
      loom_target_residency_model_is_empty(trial.residency.model)) {
    for (uint16_t i = 0; i < trial.allocation.physical_extents.count; ++i) {
      rejected |= trial.allocation.physical_extents.ends_by_reg_class[i] >
                  frame->allocation.physical_extents.ends_by_reg_class[i];
    }
  }
  loom_low_emission_frame_record_memory_high_water(
      frame_checkpoint, repair_arena, scratch_arena, statistics);
  if (rejected) {
    status = iree_status_join(
        status, loom_low_guarded_motion_rollback(&rewriter, &plan));
    iree_arena_reset(scratch_arena);
  } else {
    loom_low_emission_frame_accept_trial(&trial, scratch_arena,
                                         frame_checkpoint, frame);
  }
  loom_rewriter_deinitialize(&rewriter);
  return status;
}

// Evaluates one batch of private loop-local definitions against the complete
// retained schedule and allocation. Rejection restores exact source order.
static iree_status_t loom_low_emission_frame_try_loop_placement(
    loom_module_t* module, loom_op_t* low_func_op,
    const loom_low_emission_frame_options_t* frame_options,
    const loom_low_emission_frame_spill_free_options_t* spill_free_options,
    iree_bitmap_t required_register_values,
    iree_bitmap_t expanded_execution_values,
    iree_bitmap_t per_user_placement_values,
    const iree_arena_checkpoint_t* frame_checkpoint,
    iree_arena_allocator_t* repair_arena, iree_arena_allocator_t* scratch_arena,
    loom_low_planning_statistics_t* statistics,
    loom_low_emission_frame_t* frame) {
  loom_low_loop_placement_plan_t plan = {0};
  IREE_RETURN_IF_ERROR(loom_low_loop_placement_plan(
      &frame->schedule, &frame->allocation,
      spill_free_options->loop_placement_cost_query,
      spill_free_options->loop_placement_cost_query_user_data, repair_arena,
      &plan));
  if (plan.candidate_count == 0) {
    return iree_ok_status();
  }

  loom_rewriter_t rewriter = {0};
  loom_rewriter_initialize(&rewriter, module, repair_arena);
  iree_status_t status = loom_low_loop_placement_apply(&rewriter, &plan);
  loom_low_emission_frame_t trial = {0};
  if (iree_status_is_ok(status)) {
    loom_low_emission_frame_advance_repair_iteration(statistics);
    const loom_low_schedule_retained_blocks_t retained_blocks = {
        .schedule = &frame->schedule,
        .changed_blocks = plan.changed_blocks,
    };
    status = loom_low_emission_frame_build_impl(
        module, low_func_op, frame_options, &retained_blocks, NULL,
        loom_low_placement_pair_use_list_empty(), required_register_values,
        expanded_execution_values, per_user_placement_values, scratch_arena,
        statistics, NULL, NULL, &trial);
  }
  bool rejected = !iree_status_is_ok(status);
  if (!rejected) {
    const bool improves_allocation =
        loom_low_loop_placement_improves_allocation(
            &plan, &frame->allocation, &trial.schedule, &trial.allocation);
    const bool bounds_schedule = loom_low_loop_placement_bounds_schedule(
        &plan, &frame->schedule, &trial.schedule);
    const bool crosses_pressure_cliff =
        loom_low_emission_frame_crosses_new_pressure_cliff(
            trial.residency,
            frame->allocation.physical_extents.ends_by_reg_class,
            &trial.allocation);
    rejected = trial.schedule.error_count != 0 ||
               trial.allocation.error_count != 0 || !improves_allocation ||
               !bounds_schedule || crosses_pressure_cliff;
    if (!rejected &&
        loom_target_residency_model_is_empty(trial.residency.model)) {
      for (uint16_t i = 0; i < trial.allocation.physical_extents.count; ++i) {
        rejected |= trial.allocation.physical_extents.ends_by_reg_class[i] >
                    frame->allocation.physical_extents.ends_by_reg_class[i];
      }
    }
  }
  loom_low_emission_frame_record_memory_high_water(
      frame_checkpoint, repair_arena, scratch_arena, statistics);
  if (rejected) {
    status = iree_status_join(
        status, loom_low_loop_placement_rollback(&rewriter, &plan));
    iree_arena_reset(scratch_arena);
  } else {
    loom_low_emission_frame_accept_trial(&trial, scratch_arena,
                                         frame_checkpoint, frame);
  }
  loom_rewriter_deinitialize(&rewriter);
  return status;
}

iree_status_t loom_low_emission_frame_build(
    loom_module_t* module, loom_op_t* low_func_op,
    const loom_low_emission_frame_options_t* options,
    iree_arena_allocator_t* arena, loom_low_emission_frame_t* out_frame,
    bool* out_accepted) {
  *out_frame = (loom_low_emission_frame_t){0};
  *out_accepted = false;
  loom_low_planning_statistics_t* statistics = options->statistics;
  if (statistics != NULL) {
    *statistics = (loom_low_planning_statistics_t){0};
  }
  bool synthesis_admitted = false;
  IREE_RETURN_IF_ERROR(loom_low_diagnostic_admit_allocation_synthesis(
      module, low_func_op, options->emitter, &synthesis_admitted));
  if (!synthesis_admitted) {
    return iree_ok_status();
  }
  const iree_arena_checkpoint_t frame_checkpoint =
      iree_arena_checkpoint_save(arena);
#if IREE_STATISTICS_ENABLE
  iree_arena_block_pool_statistics_t pool_statistics_before = {0};
  if (statistics != NULL) {
    iree_arena_block_pool_query_statistics(arena->block_pool,
                                           &pool_statistics_before);
  }
#endif  // IREE_STATISTICS_ENABLE
  iree_status_t status = loom_low_emission_frame_build_impl(
      module, low_func_op, options, NULL, NULL,
      loom_low_placement_pair_use_list_empty(), (iree_bitmap_t){0},
      (iree_bitmap_t){0}, (iree_bitmap_t){0}, arena, statistics, NULL, NULL,
      out_frame);
  iree_arena_allocator_t repair_arena;
  iree_arena_initialize(arena->block_pool, &repair_arena);
  iree_arena_allocator_t scratch_arena;
  iree_arena_initialize(arena->block_pool, &scratch_arena);
  if (iree_status_is_ok(status) && out_frame->target.schedule_model != NULL &&
      out_frame->schedule.error_count == 0 &&
      out_frame->allocation.error_count == 0 &&
      out_frame->allocation.spill_plan_count == 0 &&
      out_frame->allocation.spill_count == 0) {
    status = loom_low_emission_frame_try_guarded_motion(
        module, low_func_op, options, (iree_bitmap_t){0}, (iree_bitmap_t){0},
        (iree_bitmap_t){0}, &frame_checkpoint, &repair_arena, &scratch_arena,
        statistics, out_frame);
  }
  loom_low_emission_frame_record_memory_high_water(
      &frame_checkpoint, &repair_arena, &scratch_arena, statistics);
  iree_arena_deinitialize(&scratch_arena);
  iree_arena_deinitialize(&repair_arena);
  if (iree_status_is_ok(status)) {
    status = loom_low_emission_frame_emit_diagnostics(options, out_frame);
  }
  if (iree_status_is_ok(status) && out_frame->target.schedule_model != NULL &&
      out_frame->schedule.error_count == 0 &&
      out_frame->allocation.error_count == 0) {
    *out_accepted = true;
  }
  if (statistics != NULL) {
    loom_low_emission_frame_record_arena_high_water(
        arena, frame_checkpoint.used_allocation_size,
        frame_checkpoint.total_allocation_size,
        &statistics->memory.frame_arena);
#if IREE_STATISTICS_ENABLE
    loom_low_emission_frame_record_system_allocation_delta(
        arena->block_pool, &pool_statistics_before, statistics);
#endif  // IREE_STATISTICS_ENABLE
  }
  return status;
}

static iree_status_t loom_low_emission_frame_apply_materialization_summary(
    const loom_low_emission_frame_materialization_summary_t* summary,
    iree_arena_allocator_t* arena, loom_low_emission_frame_t* frame) {
  frame->materialized_spill_storage_count = summary->spill_storage_count;
  frame->materialized_spill_storage_bytes = summary->spill_storage_bytes;
  frame->materialized_spill_storage_minimum_alignment =
      summary->spill_storage_minimum_alignment;
  frame->materialized_spill_store_count = summary->spill_store_count;
  frame->materialized_spill_store_bytes = summary->spill_store_bytes;
  frame->materialized_reload_count = summary->reload_count;
  frame->materialized_reload_bytes = summary->reload_bytes;
  for (const loom_low_allocation_materialized_spill_vec_t* vec =
           summary->spill_records.head;
       vec != NULL; vec = vec->next) {
    IREE_RETURN_IF_ERROR(
        loom_low_emission_frame_append_materialized_spill_records(
            vec->records, vec->record_count, &frame->materialized_spills,
            arena));
  }
  return iree_ok_status();
}

// Keep spill traffic near its users before trying to minimize peak pressure.
// Spills can interfere with either end of a failed assignment. Within the
// budget, ordering can also resolve fragmented aliases.
static bool loom_low_emission_frame_prefers_source_order(
    const loom_low_allocation_failure_t* failure) {
  return failure->is_spill_traffic || failure->blocked_by_spill_traffic ||
         failure->peak_live_units <= failure->budget_units;
}

// Changing the ready order can retire an interfering assignment sooner.
// Spill helpers and source-ordered repairs have their own placement policy.
static bool loom_low_emission_frame_can_reorder_blockers(
    const loom_low_emission_frame_options_t* options,
    const loom_low_allocation_failure_t* failure) {
  return failure->blocking_kind ==
             LOOM_LOW_ALLOCATION_FAILURE_BLOCKING_ACTIVE_ASSIGNMENT &&
         !failure->is_spill_traffic &&
         !iree_any_bit_set(options->schedule_flags,
                           LOOM_LOW_SCHEDULE_FLAG_PREFER_SOURCE_ORDER);
}

// Recreates values named by this allocation's own failure. Other schedules
// of the same graph need not expose the same repairable blockers.
static iree_status_t loom_low_emission_frame_repair_blockers(
    loom_module_t* module, const loom_low_emission_frame_t* frame,
    loom_low_rematerialization_state_t* rematerialization,
    iree_diagnostic_emitter_t emitter, iree_arena_allocator_t* scratch_arena,
    loom_low_planning_statistics_t* statistics, bool* out_changed) {
  loom_low_rematerialization_batch_result_t result = {0};
  IREE_RETURN_IF_ERROR(loom_low_allocation_rematerialize_failure(
      module, &frame->allocation, &frame->schedule, rematerialization, emitter,
      scratch_arena, &result));
  *out_changed = result.rewritten_operand_count != 0 ||
                 result.retained_placement_count != 0;
  if (statistics != NULL) {
    statistics->repair.rematerialized_operand_count +=
        result.rewritten_operand_count;
    statistics->repair.retained_placement_count +=
        result.retained_placement_count;
  }
  return iree_ok_status();
}

static iree_status_t loom_low_emission_frame_build_spill_free_impl(
    loom_module_t* module, loom_op_t* low_func_op,
    const loom_low_emission_frame_options_t* frame_options,
    const loom_low_emission_frame_spill_free_options_t* spill_free_options,
    const iree_arena_checkpoint_t* frame_checkpoint,
    iree_arena_allocator_t* repair_arena, iree_arena_allocator_t* scratch_arena,
    iree_arena_allocator_t* arena, loom_low_planning_statistics_t* statistics,
    loom_low_emission_frame_t* out_frame, bool* out_accepted) {
  *out_frame = (loom_low_emission_frame_t){0};
  const bool resource_stall_requested =
      frame_options->schedule_strategy ==
      LOOM_LOW_SCHEDULE_STRATEGY_RESOURCE_STALL;
  loom_low_emission_frame_options_t repair_options = *frame_options;
  frame_options = &repair_options;
  IREE_RETURN_IF_ERROR(loom_low_storage_layout_hoist_reservations(
      module, loom_low_function_body(low_func_op), scratch_arena));

  // Target-lowered spill helpers require registers. Rematerialized clones
  // inherit that requirement so rematerialization cannot erase the fact.
  iree_bitmap_t required_register_values = {0};
  iree_bitmap_t expanded_execution_values = {0};
  loom_low_rematerialization_state_t rematerialization = {
      .arena = repair_arena,
      .required_register_values = &required_register_values,
  };
  const iree_diagnostic_emitter_t repair_emitter =
      iree_any_bit_set(frame_options->allocation_diagnostic_flags,
                       LOOM_LOW_ALLOCATION_DIAGNOSTIC_PREDICTED_SPILLS)
          ? frame_options->emitter
          : (iree_diagnostic_emitter_t){0};
  loom_low_emission_frame_lower_spill_traffic_result_t spill_lowering_result = {
      0};
  IREE_RETURN_IF_ERROR(loom_low_emission_frame_lower_spill_traffic(
      frame_options, spill_free_options, module, low_func_op, scratch_arena,
      statistics, &spill_lowering_result));
  if (spill_lowering_result.error_count != 0) {
    return iree_ok_status();
  }
  if (spill_lowering_result.lowered_traffic) {
    repair_options.schedule_flags |=
        LOOM_LOW_SCHEDULE_FLAG_HAS_LOWERED_SPILL_TRAFFIC;
  }
  IREE_RETURN_IF_ERROR(loom_low_emission_frame_record_value_list(
      spill_lowering_result.required_register_value_ids,
      spill_lowering_result.required_register_value_count, repair_arena,
      &required_register_values));
  IREE_RETURN_IF_ERROR(loom_low_emission_frame_record_value_list(
      spill_lowering_result.expanded_execution_value_ids,
      spill_lowering_result.expanded_execution_value_count, repair_arena,
      &expanded_execution_values));
  IREE_RETURN_IF_ERROR(loom_low_emission_frame_record_value_list(
      spill_lowering_result.per_user_placement_value_ids,
      spill_lowering_result.per_user_placement_value_count, repair_arena,
      &rematerialization.per_user_values));
  iree_host_size_t value_repair_iteration_count = 0;
  iree_host_size_t value_repair_iteration_limit = 0;
  iree_host_size_t last_rematerialized_spill_plan_count = IREE_HOST_SIZE_MAX;
  bool loop_placement_attempted = false;
  loom_low_emission_frame_materialization_summary_t materialization_summary = {
      0};
  const bool schedule_unlocked =
      loom_low_function_schedule(low_func_op) != LOOM_LOW_SCHEDULE_LOCKED;
  loom_low_spill_schedule_policy_t schedule_policy =
      resource_stall_requested && schedule_unlocked
          ? spill_free_options->schedule_policy
          : LOOM_LOW_SPILL_SCHEDULE_NONE;
  for (bool initial_frame = true;; initial_frame = false) {
    loom_low_emission_frame_record_memory_high_water(
        frame_checkpoint, repair_arena, scratch_arena, statistics);
    if (!initial_frame) {
      iree_arena_checkpoint_restore(frame_checkpoint);
    }
    iree_arena_reset(scratch_arena);
    loom_low_emission_frame_t frame = {0};
    loom_low_source_order_trial_t source_order = {.arena = repair_arena};
    IREE_RETURN_IF_ERROR(loom_low_emission_frame_build_impl(
        module, low_func_op, frame_options, NULL, NULL,
        loom_low_placement_pair_use_list_empty(), required_register_values,
        expanded_execution_values, rematerialization.per_user_values, arena,
        statistics,
        schedule_policy == LOOM_LOW_SPILL_SCHEDULE_LOCAL_SPILLS ? &source_order
                                                                : NULL,
        NULL, &frame));
    if (value_repair_iteration_limit == 0) {
      // All orders share one repair budget until a spill batch introduces
      // new storage and state. Bound rewrites by the value population at
      // the start of each such generation.
      value_repair_iteration_limit = frame.schedule.value_count;
    }
    const bool compare_traffic =
        schedule_policy == LOOM_LOW_SPILL_SCHEDULE_COMPARE_TRAFFIC &&
        frame.allocation.error_count == 0 &&
        frame.allocation.spill_traffic_bytes != 0 &&
        frame_options->schedule_strategy !=
            LOOM_LOW_SCHEDULE_STRATEGY_SOURCE_PRIORITY &&
        !iree_any_bit_set(frame_options->schedule_flags,
                          LOOM_LOW_SCHEDULE_FLAG_PREFER_SOURCE_ORDER);
    // Above budget, pressure is the next order after rematerialization.
    // Try it while producers are still shared unless source order comes first.
    const bool compare_pressure =
        schedule_policy == LOOM_LOW_SPILL_SCHEDULE_COMPARE_TRAFFIC &&
        initial_frame && frame.allocation.error_count != 0 &&
        loom_low_emission_frame_can_reorder_blockers(
            frame_options, &frame.allocation.failure) &&
        !loom_low_emission_frame_prefers_source_order(
            &frame.allocation.failure) &&
        rematerialization.per_user_values.bit_count == 0;
    // Register-first banks can fail several allocations before spilling is
    // enabled. Neither those failures nor a replay-only plan price memory
    // traffic. Keep the single comparison available across both repairs.
    if (schedule_policy != LOOM_LOW_SPILL_SCHEDULE_COMPARE_TRAFFIC ||
        compare_traffic) {
      schedule_policy = LOOM_LOW_SPILL_SCHEDULE_NONE;
    }
    if (source_order.blocks.words != NULL || compare_traffic ||
        compare_pressure) {
      const loom_low_schedule_retained_blocks_t retained = {
          .schedule = &frame.schedule,
          .changed_blocks = source_order.blocks,
      };
      loom_low_emission_frame_options_t trial_options = *frame_options;
      trial_options.ordered_latches = source_order.latches;
      if (compare_pressure) {
        trial_options.schedule_strategy = LOOM_LOW_SCHEDULE_STRATEGY_PRESSURE;
      } else {
        // Rewritten producers already sit next to their users in source
        // order. Extra prerequisites here would prevent latency hiding.
        trial_options.schedule_flags &=
            ~LOOM_LOW_SCHEDULE_FLAG_REPAIR_PRIVATE_TRANSFERS;
        trial_options.schedule_flags |=
            LOOM_LOW_SCHEDULE_FLAG_PREFER_SOURCE_ORDER;
      }
      trial_options.emitter = (iree_diagnostic_emitter_t){0};
      loom_low_emission_frame_t trial = {0};
      IREE_RETURN_IF_ERROR(loom_low_emission_frame_build_impl(
          module, low_func_op, &trial_options,
          source_order.blocks.words ? &retained : NULL, NULL,
          loom_low_placement_pair_use_list_empty(), required_register_values,
          expanded_execution_values, rematerialization.per_user_values,
          scratch_arena, statistics, NULL, NULL, &trial));
      loom_low_emission_frame_record_memory_high_water(
          frame_checkpoint, repair_arena, scratch_arena, statistics);
      // Carrying more loop state than the bank can hold requires some spills
      // in either order. Compare their cost even if neither frame fits.
      const bool price_spills =
          compare_traffic || (source_order.latches.words &&
                              frame.allocation.spill_traffic_bytes != 0);
      const bool improved =
          trial.schedule.error_count == 0 &&
          trial.allocation.error_count == 0 &&
          (trial.allocation.spill_plan_count == 0 ||
           (price_spills && loom_low_emission_frame_reduces_spill_cost(
                                &frame.allocation, &trial.allocation)));
      if (compare_pressure && !improved) {
        // Repair the original failure first. If nothing changes, the trial
        // is exactly the frame we'd build next, including its own blockers.
        const iree_arena_checkpoint_t checkpoint =
            iree_arena_checkpoint_save(scratch_arena);
        bool changed = false;
        IREE_RETURN_IF_ERROR(loom_low_emission_frame_repair_blockers(
            module, &frame, &rematerialization, repair_emitter, scratch_arena,
            statistics, &changed));
        if (changed) {
          ++value_repair_iteration_count;
          loom_low_emission_frame_advance_repair_iteration(statistics);
          continue;
        }
        iree_arena_checkpoint_restore(&checkpoint);
      }
      if (improved || compare_pressure) {
        repair_options.schedule_strategy = trial_options.schedule_strategy;
        repair_options.ordered_latches = trial_options.ordered_latches;
        if (compare_traffic && trial.allocation.spill_plan_count != 0) {
          // Repair the selected order after rematerialization changes the IR.
          repair_options.schedule_flags = trial_options.schedule_flags;
        }
        loom_low_emission_frame_accept_trial(&trial, scratch_arena,
                                             frame_checkpoint, &frame);
      } else {
        iree_arena_reset(scratch_arena);
      }
    }
    if (frame.target.schedule_model == NULL) {
      *out_frame = frame;
      return iree_ok_status();
    }
    if (frame.schedule.error_count != 0) {
      if (value_repair_iteration_count < value_repair_iteration_limit &&
          frame.schedule.failure.state_value_id != LOOM_VALUE_ID_INVALID) {
        loom_low_value_rematerialization_result_t result = {0};
        IREE_RETURN_IF_ERROR(loom_low_schedule_rematerialize_failure(
            module, &frame.schedule, &rematerialization, scratch_arena,
            &result));
        if (result.rewritten_operand_count != 0) {
          if (statistics != NULL) {
            statistics->repair.rematerialized_operand_count +=
                result.rewritten_operand_count;
          }
          ++value_repair_iteration_count;
          loom_low_emission_frame_advance_repair_iteration(statistics);
          continue;
        }
      }
      IREE_RETURN_IF_ERROR(
          loom_low_emission_frame_emit_diagnostics(frame_options, &frame));
      loom_low_emission_frame_publish(&frame, out_frame);
      return iree_ok_status();
    }
    if (frame.allocation.error_count != 0) {
      const loom_low_allocation_failure_t* failure = &frame.allocation.failure;
      // A private producer can remain live across unrelated work when its
      // value consumer shares a later state or scope successor. Reconcile
      // those setup dependencies before cloning the failure frontier. This
      // transition is attempted once per materialized storage generation.
      if (!iree_any_bit_set(repair_options.schedule_flags,
                            LOOM_LOW_SCHEDULE_FLAG_REPAIR_PRIVATE_SETUP) &&
          loom_low_rematerialization_is_private(&rematerialization,
                                                failure->value_id)) {
        repair_options.schedule_flags |=
            LOOM_LOW_SCHEDULE_FLAG_REPAIR_PRIVATE_SETUP;
        // Keep reconciliation enabled across subsequent rewrites. Only
        // ambiguous setups or call intervals can change the current graph.
        if (iree_any_bit_set(frame.schedule.available_repairs,
                             LOOM_LOW_SCHEDULE_FLAG_REPAIR_PRIVATE_SETUP) ||
            frame.schedule.call_node_count != 0) {
          loom_low_emission_frame_advance_repair_iteration(statistics);
          continue;
        }
      }
      // Pressure priority is the last order tried for a resource-stall
      // request. Never cycle back to source priority from that repair.
      const bool can_reorder =
          schedule_unlocked && !(resource_stall_requested &&
                                 repair_options.schedule_strategy ==
                                     LOOM_LOW_SCHEDULE_STRATEGY_PRESSURE);
      const bool can_try_source_order =
          can_reorder &&
          repair_options.schedule_strategy !=
              LOOM_LOW_SCHEDULE_STRATEGY_SOURCE_PRIORITY &&
          failure->blocking_kind !=
              LOOM_LOW_ALLOCATION_FAILURE_BLOCKING_INTERVAL_EXCEEDS_BUDGET;
      // Spill helpers already sit at their uses. When one needs the entire
      // class, moving it away from its use can overlap another fixed owner.
      // Recover that placement before cloning producers of the blocked value.
      const bool reschedule_fixed_spill =
          can_try_source_order && failure->is_spill_traffic &&
          failure->required_unit_count == failure->budget_units;
      if (!reschedule_fixed_spill &&
          value_repair_iteration_count < value_repair_iteration_limit) {
        bool changed = false;
        IREE_RETURN_IF_ERROR(loom_low_emission_frame_repair_blockers(
            module, &frame, &rematerialization, repair_emitter, scratch_arena,
            statistics, &changed));
        if (changed) {
          ++value_repair_iteration_count;
          loom_low_emission_frame_advance_repair_iteration(statistics);
          continue;
        }
      }
      if (can_try_source_order &&
          loom_low_emission_frame_prefers_source_order(failure)) {
        repair_options.schedule_strategy =
            LOOM_LOW_SCHEDULE_STRATEGY_SOURCE_PRIORITY;
        loom_low_emission_frame_advance_repair_iteration(statistics);
        continue;
      }
      // Recover remaining interference, including overlapping classes.
      if (can_reorder && resource_stall_requested &&
          loom_low_emission_frame_can_reorder_blockers(frame_options,
                                                       failure)) {
        repair_options.schedule_strategy = LOOM_LOW_SCHEDULE_STRATEGY_PRESSURE;
        loom_low_emission_frame_advance_repair_iteration(statistics);
        continue;
      }
      // A call can split a register-required producer from its spill store.
      // Preserve the freedom to reorder until ordinary allocation repairs fail.
      if (failure->is_spill_traffic && frame.allocation.call_boundaries.count &&
          !iree_any_bit_set(repair_options.schedule_flags,
                            LOOM_LOW_SCHEDULE_FLAG_REPAIR_PRIVATE_SETUP)) {
        repair_options.schedule_flags |=
            LOOM_LOW_SCHEDULE_FLAG_REPAIR_PRIVATE_SETUP;
        loom_low_emission_frame_advance_repair_iteration(statistics);
        continue;
      }
      // Private transfers can float apart from their consumers even after
      // replay splits their live ranges. Exhaust ordinary orders before
      // imposing the lifetime constraints found by this schedule.
      if (!iree_any_bit_set(repair_options.allocation_flags,
                            LOOM_LOW_ALLOCATION_FLAG_ALLOW_DEFERRED_SPILLS) &&
          loom_low_allocation_failure_is_present(failure) &&
          failure->descriptor_reg_class_id != LOOM_LOW_REG_CLASS_NONE &&
          iree_any_bit_set(frame.target.descriptor_set
                               ->reg_classes[failure->descriptor_reg_class_id]
                               .flags,
                           LOOM_LOW_REG_CLASS_FLAG_DEFERRED_SPILL)) {
        if (schedule_policy == LOOM_LOW_SPILL_SCHEDULE_COMPARE_TRAFFIC &&
            rematerialization.per_user_values.bit_count != 0) {
          // Restart issue scheduling on the repaired graph. Keep register
          // relocation and blocker replay available for the new constraints.
          // If that fails, price this issue order against source order.
          repair_options.schedule_strategy =
              LOOM_LOW_SCHEDULE_STRATEGY_RESOURCE_STALL;
          if (iree_any_bit_set(
                  frame.schedule.available_repairs,
                  LOOM_LOW_SCHEDULE_FLAG_REPAIR_PRIVATE_TRANSFERS)) {
            repair_options.schedule_flags |=
                LOOM_LOW_SCHEDULE_FLAG_REPAIR_PRIVATE_TRANSFERS;
            loom_low_emission_frame_advance_repair_iteration(statistics);
            continue;
          }
        }
        repair_options.allocation_flags |=
            LOOM_LOW_ALLOCATION_FLAG_ALLOW_DEFERRED_SPILLS;
        loom_low_emission_frame_advance_repair_iteration(statistics);
        continue;
      }
      IREE_RETURN_IF_ERROR(
          loom_low_emission_frame_emit_diagnostics(frame_options, &frame));
      loom_low_emission_frame_publish(&frame, out_frame);
      return iree_ok_status();
    }

    if (frame.allocation.spill_plan_count != 0 &&
        value_repair_iteration_count < value_repair_iteration_limit) {
      // Recreating a value can extend an input's lifetime and exchange one
      // planned spill for another. Let repair advance through that plateau;
      // growing spill demand still stops replay, and the value budget bounds
      // chains whose later captures invalidate earlier private placements.
      if (frame.allocation.spill_plan_count <=
          last_rematerialized_spill_plan_count) {
        loom_low_rematerialization_batch_result_t rematerialization_result = {
            0};
        IREE_RETURN_IF_ERROR(loom_low_allocation_rematerialize_spill_plans(
            module, &frame.allocation, &rematerialization, repair_emitter,
            scratch_arena, &rematerialization_result));
        if (rematerialization_result.rewritten_operand_count != 0) {
          if (statistics != NULL) {
            statistics->repair.rematerialized_operand_count +=
                rematerialization_result.rewritten_operand_count;
          }
          last_rematerialized_spill_plan_count =
              frame.allocation.spill_plan_count;
          ++value_repair_iteration_count;
          loom_low_emission_frame_advance_repair_iteration(statistics);
          continue;
        }
      }
      loom_low_allocation_live_range_split_result_t split_result = {0};
      IREE_RETURN_IF_ERROR(loom_low_allocation_split_fixed_value_spill_plans(
          module, &frame.allocation, repair_emitter, scratch_arena,
          &split_result));
      if (statistics != NULL) {
        statistics->repair.live_range_split_operand_count +=
            split_result.rewritten_operand_count;
      }
      if (split_result.rewritten_operand_count != 0) {
        ++value_repair_iteration_count;
        loom_low_emission_frame_advance_repair_iteration(statistics);
        continue;
      }
    }
    if (!loop_placement_attempted && frame.allocation.spill_plan_count != 0) {
      loop_placement_attempted = true;
      IREE_RETURN_IF_ERROR(loom_low_emission_frame_try_loop_placement(
          module, low_func_op, frame_options, spill_free_options,
          required_register_values, expanded_execution_values,
          rematerialization.per_user_values, frame_checkpoint, repair_arena,
          scratch_arena, statistics, &frame));
    }
    if (frame.allocation.spill_plan_count == 0) {
      IREE_ASSERT_EQ(frame.allocation.spill_count, 0u);
      IREE_RETURN_IF_ERROR(loom_low_emission_frame_try_guarded_motion(
          module, low_func_op, frame_options, required_register_values,
          expanded_execution_values, rematerialization.per_user_values,
          frame_checkpoint, repair_arena, scratch_arena, statistics, &frame));
      IREE_RETURN_IF_ERROR(loom_low_emission_frame_try_pair_replication(
          module, low_func_op, frame_options, required_register_values,
          expanded_execution_values, rematerialization.per_user_values,
          frame_checkpoint, repair_arena, scratch_arena, statistics, &frame));
      if (spill_free_options->validate_frame) {
        bool accepted = false;
        IREE_RETURN_IF_ERROR(spill_free_options->validate_frame(
            spill_free_options->validate_frame_user_data, &frame, scratch_arena,
            &accepted));
        if (!accepted) {
          return iree_ok_status();
        }
      }
      IREE_RETURN_IF_ERROR(
          loom_low_emission_frame_emit_diagnostics(frame_options, &frame));
      IREE_RETURN_IF_ERROR(
          loom_low_emission_frame_apply_materialization_summary(
              &materialization_summary, arena, &frame));
      loom_low_emission_frame_publish(&frame, out_frame);
      *out_accepted = true;
      return iree_ok_status();
    }
    loom_low_rematerialization_batch_result_t reconstruction = {0};
    IREE_RETURN_IF_ERROR(loom_low_allocation_reconstruct_spills(
        module, &frame.allocation, &rematerialization, repair_emitter,
        scratch_arena, &reconstruction));
    if (statistics != NULL) {
      statistics->repair.rematerialized_operand_count +=
          reconstruction.rewritten_operand_count;
    }
    if (reconstruction.rewritten_operand_count != 0) {
      ++value_repair_iteration_count;
      loom_low_emission_frame_advance_repair_iteration(statistics);
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_low_emission_frame_record_spill_plan_values(
        frame.allocation.spill_plans, frame.allocation.spill_plan_count,
        repair_arena, &required_register_values));
    loom_low_allocation_materialization_result_t result = {0};
    loom_low_allocation_materialization_options_t materialization_options =
        spill_free_options->materialization_options;
    materialization_options.per_user_placement_values =
        rematerialization.per_user_values;
    if (materialization_options.emitter.fn == NULL) {
      materialization_options.emitter = frame_options->emitter;
    }
    IREE_RETURN_IF_ERROR(loom_low_allocation_materialize_spills(
        &frame.allocation, frame.allocation.spill_plans,
        frame.allocation.spill_plan_count, &materialization_options,
        scratch_arena, &result));
    if (result.error_count != 0) {
      return iree_ok_status();
    }
    // Every subsequent frame contains traffic inserted by allocation repair,
    // including target packets that replace the structural spill operations.
    repair_options.has_allocation_repair = true;
    repair_options.schedule_flags |=
        LOOM_LOW_SCHEDULE_FLAG_HAS_LOWERED_SPILL_TRAFFIC;
    const bool materialized_target_traffic =
        materialization_options.plan_traffic != NULL;
    // Retain facts from the representation used by the next frame. A target
    // traffic plan emits its final representation during materialization;
    // otherwise a lowering callback below replaces the generic traffic and
    // publishes the replacement facts.
    if (spill_free_options->lower_spill_traffic == NULL ||
        materialized_target_traffic) {
      IREE_RETURN_IF_ERROR(loom_low_emission_frame_record_value_list(
          result.required_register_values.values,
          result.required_register_values.count, repair_arena,
          &required_register_values));
      IREE_RETURN_IF_ERROR(loom_low_emission_frame_record_value_list(
          result.per_user_placement_values.values,
          result.per_user_placement_values.count, repair_arena,
          &rematerialization.per_user_values));
      IREE_RETURN_IF_ERROR(loom_low_emission_frame_record_value_list(
          result.expanded_execution_values.values,
          result.expanded_execution_values.count, repair_arena,
          &expanded_execution_values));
    }
    if (statistics != NULL) {
      ++statistics->repair.spill_materialization_batch_count;
    }
    loom_low_emission_frame_accumulate_materialization(
        &result, &materialization_summary);
    IREE_RETURN_IF_ERROR(
        loom_low_emission_frame_append_materialized_spill_records(
            result.materialized_spills, result.materialized_spill_count,
            &materialization_summary.spill_records, repair_arena));
    last_rematerialized_spill_plan_count = IREE_HOST_SIZE_MAX;
    repair_options.schedule_flags &=
        ~LOOM_LOW_SCHEDULE_FLAG_REPAIR_PRIVATE_SETUP;
    value_repair_iteration_count = 0;
    value_repair_iteration_limit = 0;

    loom_low_emission_frame_record_memory_high_water(
        frame_checkpoint, repair_arena, scratch_arena, statistics);
    iree_arena_reset(scratch_arena);
    if (materialized_target_traffic) {
      if (statistics != NULL) {
        ++statistics->repair.spill_traffic_lowering_count;
      }
    } else {
      IREE_RETURN_IF_ERROR(loom_low_emission_frame_lower_spill_traffic(
          frame_options, spill_free_options, module, low_func_op, scratch_arena,
          statistics, &spill_lowering_result));
      if (spill_lowering_result.error_count != 0) {
        return iree_ok_status();
      }
      IREE_RETURN_IF_ERROR(loom_low_emission_frame_record_value_list(
          spill_lowering_result.required_register_value_ids,
          spill_lowering_result.required_register_value_count, repair_arena,
          &required_register_values));
      IREE_RETURN_IF_ERROR(loom_low_emission_frame_record_value_list(
          spill_lowering_result.expanded_execution_value_ids,
          spill_lowering_result.expanded_execution_value_count, repair_arena,
          &expanded_execution_values));
      IREE_RETURN_IF_ERROR(loom_low_emission_frame_record_value_list(
          spill_lowering_result.per_user_placement_value_ids,
          spill_lowering_result.per_user_placement_value_count, repair_arena,
          &rematerialization.per_user_values));
    }
    loom_low_emission_frame_advance_repair_iteration(statistics);
  }
}

iree_status_t loom_low_emission_frame_build_spill_free(
    loom_module_t* module, loom_op_t* low_func_op,
    const loom_low_emission_frame_options_t* frame_options,
    const loom_low_emission_frame_spill_free_options_t* spill_free_options,
    iree_arena_allocator_t* arena, loom_low_emission_frame_t* out_frame,
    bool* out_accepted) {
  *out_frame = (loom_low_emission_frame_t){0};
  *out_accepted = false;
  loom_low_planning_statistics_t* statistics = frame_options->statistics;
  if (statistics != NULL) {
    *statistics = (loom_low_planning_statistics_t){0};
  }
  bool synthesis_admitted = false;
  IREE_RETURN_IF_ERROR(loom_low_diagnostic_admit_allocation_synthesis(
      module, low_func_op, frame_options->emitter, &synthesis_admitted));
  if (!synthesis_admitted) {
    return iree_ok_status();
  }
#if IREE_STATISTICS_ENABLE
  iree_arena_block_pool_statistics_t pool_statistics_before = {0};
  if (statistics != NULL) {
    iree_arena_block_pool_query_statistics(arena->block_pool,
                                           &pool_statistics_before);
  }
#endif  // IREE_STATISTICS_ENABLE
  const iree_arena_checkpoint_t frame_checkpoint =
      iree_arena_checkpoint_save(arena);
  iree_arena_allocator_t repair_arena;
  iree_arena_initialize(arena->block_pool, &repair_arena);
  iree_arena_allocator_t scratch_arena;
  iree_arena_initialize(arena->block_pool, &scratch_arena);
  iree_status_t status = loom_low_emission_frame_build_spill_free_impl(
      module, low_func_op, frame_options, spill_free_options, &frame_checkpoint,
      &repair_arena, &scratch_arena, arena, statistics, out_frame,
      out_accepted);
  loom_low_emission_frame_record_memory_high_water(
      &frame_checkpoint, &repair_arena, &scratch_arena, statistics);
  iree_arena_deinitialize(&scratch_arena);
  iree_arena_deinitialize(&repair_arena);
  if (statistics != NULL) {
#if IREE_STATISTICS_ENABLE
    loom_low_emission_frame_record_system_allocation_delta(
        arena->block_pool, &pool_statistics_before, statistics);
#endif  // IREE_STATISTICS_ENABLE
  }
  return status;
}
