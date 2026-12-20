// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string.h>

#include "loom/analysis/scc.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/error/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/target/facts.h"
#include "loom/util/fact_cfg.h"
#include "loom/util/fact_loop.h"
#include "loom/util/fact_loop_replay.h"
#include "loom/util/fact_snapshot.h"
#include "loom/util/fact_table.h"

//===----------------------------------------------------------------------===//
// Argument and type facts
//===----------------------------------------------------------------------===//

static int64_t loom_value_fact_static_element_byte_count(loom_type_t type) {
  int32_t bit_count = loom_scalar_type_bitwidth(loom_type_element_type(type));
  if (bit_count <= 0 || (bit_count % 8) != 0) {
    return -1;
  }
  return bit_count / 8;
}

static iree_status_t loom_value_fact_table_seed_buffer_arg(
    loom_fact_context_t* context, loom_value_id_t value_id,
    loom_value_fact_memory_space_t memory_space,
    loom_value_fact_reference_origin_t origin, loom_value_facts_t* facts) {
  loom_value_fact_buffer_reference_t reference = {
      .maximum_byte_extent = loom_value_facts_make(0, INT64_MAX, 1),
      .minimum_alignment = 1,
      .memory_space = memory_space,
      .root_value_id = value_id,
      .byte_origin_value_id = value_id,
      .alias_scope_id = LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE,
      .nullability = LOOM_VALUE_FACT_REFERENCE_NULLABILITY_UNKNOWN,
      .origin = origin,
  };
  if (loom_value_facts_query_buffer_reference(context, *facts, &reference) &&
      loom_value_fact_reference_origin_equal(reference.origin, origin)) {
    return iree_ok_status();
  }
  if (origin.kind != LOOM_VALUE_FACT_REFERENCE_ORIGIN_UNKNOWN) {
    reference.origin = origin;
  }
  loom_value_facts_t reference_facts = loom_value_facts_unknown();
  IREE_RETURN_IF_ERROR(loom_value_facts_make_buffer_reference(
      context, reference, &reference_facts));
  facts->extension_id = reference_facts.extension_id;
  return iree_ok_status();
}

static iree_status_t loom_value_fact_table_seed_view_arg(
    loom_fact_context_t* context, loom_value_id_t value_id, loom_type_t type,
    loom_value_fact_reference_origin_t origin, loom_value_facts_t* facts) {
  loom_value_fact_view_reference_t reference = {
      .base_byte_offset = loom_value_facts_exact_i64(0),
      .footprint_byte_length = loom_value_facts_make(0, INT64_MAX, 1),
      .static_element_byte_count =
          loom_value_fact_static_element_byte_count(type),
      .memory_space = LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN,
      .root_value_id = value_id,
      .byte_origin_value_id = value_id,
      .buffer_value_id = LOOM_VALUE_ID_INVALID,
      .alias_scope_id = LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE,
      .nullability = LOOM_VALUE_FACT_REFERENCE_NULLABILITY_UNKNOWN,
      .origin = origin,
  };
  if (loom_value_facts_query_view_reference(context, *facts, &reference) &&
      loom_value_fact_reference_origin_equal(reference.origin, origin)) {
    return iree_ok_status();
  }
  if (origin.kind != LOOM_VALUE_FACT_REFERENCE_ORIGIN_UNKNOWN) {
    reference.origin = origin;
  }
  loom_value_facts_t reference_facts = loom_value_facts_unknown();
  IREE_RETURN_IF_ERROR(loom_value_facts_make_view_reference(context, reference,
                                                            &reference_facts));
  facts->extension_id = reference_facts.extension_id;
  return iree_ok_status();
}

static bool loom_value_fact_table_dynamic_extent_type_supported(
    loom_type_t type) {
  if (!loom_type_is_scalar(type)) {
    return false;
  }
  loom_scalar_type_t scalar_type = loom_type_element_type(type);
  return scalar_type == LOOM_SCALAR_TYPE_INDEX ||
         scalar_type == LOOM_SCALAR_TYPE_OFFSET ||
         loom_scalar_type_is_integer(scalar_type);
}

static loom_value_facts_t loom_value_fact_table_clamp_scalar_type_domain(
    loom_type_t type, loom_value_facts_t facts) {
  if (!loom_type_is_scalar(type)) {
    return facts;
  }
  const loom_scalar_type_t scalar_type = loom_type_element_type(type);
  if (loom_scalar_type_is_float(scalar_type)) {
    // Predicate transfer must distinguish integer intervals from the compact
    // floating-point payload carried in the same fields.
    facts.flags |= LOOM_VALUE_FACT_FLOAT;
    return facts;
  }
  int64_t lo = 0;
  int64_t hi = 0;
  if (!loom_value_facts_scalar_type_domain(scalar_type, &lo, &hi)) {
    return facts;
  }
  return loom_value_facts_clamp_domain(facts, lo, hi);
}

// Declaration arguments have no executing definition.
static const loom_block_t* loom_value_fact_table_definition_block(
    const loom_value_t* value) {
  if (loom_value_is_block_arg(value)) {
    return loom_value_def_block(value);
  }
  const loom_op_t* op = loom_value_def_op(value);
  return op ? op->parent_block : NULL;
}

// A shaped type references scalar values only through its dimensions; its
// optional layout reference has encoding type. Consume the maintained reverse
// type-use index instead of finding extents by walking other definitions.
static bool loom_value_fact_table_has_extent_domain(const loom_module_t* module,
                                                    loom_value_id_t value_id,
                                                    loom_type_t type) {
  if (!loom_value_fact_table_dynamic_extent_type_supported(type) ||
      !loom_module_value_has_type_uses(module, value_id)) {
    return false;
  }
  const loom_block_t* block = loom_value_fact_table_definition_block(
      loom_module_value(module, value_id));
  if (!block) {
    return false;
  }
  loom_type_use_iterator_t users;
  loom_module_value_type_users(module, value_id, &users);
  for (loom_value_id_t user_id = loom_type_users_next(&users);
       user_id != LOOM_VALUE_ID_INVALID;
       user_id = loom_type_users_next(&users)) {
    if (!loom_type_is_shaped(loom_module_value_type(module, user_id))) {
      continue;
    }
    // A conditional view cannot constrain captures on paths that skip it.
    if (loom_value_fact_table_definition_block(
            loom_module_value(module, user_id)) == block) {
      return true;
    }
  }
  return false;
}

static loom_value_facts_t loom_value_fact_table_clamp_extent_domain(
    loom_type_t type, loom_value_facts_t facts) {
  return loom_value_fact_table_clamp_scalar_type_domain(
      type, loom_value_facts_non_negative_extent(facts));
}

loom_value_facts_t loom_value_fact_table_refine_definition_domain(
    const loom_module_t* module, loom_value_id_t value_id,
    loom_value_facts_t facts) {
  const loom_type_t type = loom_module_value_type(module, value_id);
  return loom_value_fact_table_has_extent_domain(module, value_id, type)
             ? loom_value_fact_table_clamp_extent_domain(type, facts)
             : loom_value_fact_table_clamp_scalar_type_domain(type, facts);
}

static loom_value_facts_t loom_value_fact_table_seed_value_arg(
    const loom_value_fact_table_t* table, loom_value_id_t value_id,
    loom_type_t type, const loom_target_facts_t* parameter_target,
    loom_value_facts_t facts) {
  if (!loom_type_is_scalar(type)) {
    return facts;
  }
  if (parameter_target &&
      loom_type_element_type(type) == LOOM_SCALAR_TYPE_INDEX &&
      facts.range_lo == INT64_MIN && facts.range_hi == INT64_MAX &&
      !loom_value_fact_table_has_seed(table, value_id)) {
    const loom_value_facts_t native =
        loom_value_facts_make_signed_bit_count_range(
            parameter_target->storage.snapshot.index_bitwidth);
    facts =
        loom_value_facts_clamp_domain(facts, native.range_lo, native.range_hi);
  }
  return loom_value_fact_table_clamp_scalar_type_domain(type, facts);
}

static loom_value_facts_t loom_value_fact_table_unknown_for_value(
    const loom_module_t* module, loom_value_id_t value_id) {
  loom_value_facts_t facts = loom_value_facts_unknown();
  if (value_id >= module->values.count) {
    return facts;
  }
  loom_type_t type = loom_module_value_type(module, value_id);
  if (loom_type_is_scalar(type)) {
    facts = loom_value_fact_table_clamp_scalar_type_domain(type, facts);
  }
  return facts;
}

static void loom_value_fact_table_apply_operand_distribution(
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts, loom_value_id_t result_id,
    loom_value_facts_t* result_facts) {
  if (result_id == LOOM_VALUE_ID_INVALID || result_id >= module->values.count) {
    return;
  }
  if (loom_value_facts_is_exact(*result_facts)) {
    loom_value_facts_mark_cluster_uniform(result_facts);
    return;
  }
  if (iree_any_bit_set(
          result_facts->flags,
          LOOM_VALUE_FACT_DISTRIBUTION_MASK | LOOM_VALUE_FACT_LANE_PREDICATE)) {
    return;
  }
  if (op->operand_count == 0) {
    return;
  }

  bool any_operand_lane_varying = false;
  loom_value_fact_uniform_scope_t uniform_scope =
      LOOM_VALUE_FACT_UNIFORM_SCOPE_CLUSTER;
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    const loom_value_facts_t facts = operand_facts[i];
    if (loom_value_facts_is_lane_varying(facts) ||
        loom_value_facts_is_lane_predicate(facts)) {
      any_operand_lane_varying = true;
    }
    uniform_scope =
        iree_min(uniform_scope, loom_value_facts_uniform_scope(facts));
  }

  if (any_operand_lane_varying) {
    loom_value_facts_mark_lane_distribution_for_type(
        loom_module_value_type(module, result_id), result_facts);
  } else {
    loom_value_facts_mark_uniform_at_scope(result_facts, uniform_scope);
  }
}

static iree_status_t loom_value_fact_table_apply_func_predicates(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_block_t* block, loom_op_t* parent_op) {
  loom_func_like_t function = loom_func_like_cast(module, parent_op);
  if (!loom_func_like_isa(function)) {
    return iree_ok_status();
  }
  loom_region_t* body = loom_func_like_body(function);
  if (!body || block != loom_region_const_entry_block(body)) {
    return iree_ok_status();
  }

  uint16_t predicate_count = 0;
  const loom_predicate_t* predicates =
      loom_func_like_predicates(function, &predicate_count);
  for (uint16_t i = 0; i < predicate_count; ++i) {
    const loom_predicate_t* predicate = &predicates[i];
    if (predicate->arg_tags[0] != LOOM_PRED_ARG_VALUE) {
      continue;
    }
    const loom_value_id_t value_id = (loom_value_id_t)predicate->args[0];
    const loom_value_t* value = loom_module_value(module, value_id);
    if (!loom_value_is_block_arg(value) ||
        loom_value_def_block(value) != block) {
      continue;
    }
    const loom_type_t* semantic_type =
        loom_type_semantic_value_type(&value->type);
    const loom_type_t type = semantic_type ? *semantic_type : loom_type_none();
    loom_value_facts_t facts = loom_value_fact_table_clamp_scalar_type_domain(
        type, loom_value_fact_table_lookup(table, value_id));
    loom_value_facts_apply_predicate(loom_type_element_type(type), &facts,
                                     predicate);
    IREE_RETURN_IF_ERROR(loom_value_fact_table_define(table, value_id, facts));
  }
  return iree_ok_status();
}

// Independent entry inputs consume immutable seeds and declaration projections.
// Reusing derived rows would retain withdrawn predicates and shape constraints.
// CFG payloads and loop-carried arguments come from their equation owners.
static iree_status_t loom_value_fact_table_seed_entry_inputs(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_block_t* block, loom_op_t* parent_op,
    const loom_region_descriptor_t* region_descriptor) {
  if (block != loom_region_const_entry_block(block->parent_region) ||
      loom_loop_like_isa(loom_loop_like_cast(module, parent_op))) {
    return iree_ok_status();
  }
  const loom_value_id_t* projected_arguments = NULL;
  uint16_t projected_count = 0;
  if (region_descriptor && iree_any_bit_set(region_descriptor->flags,
                                            LOOM_REGION_PROJECT_FUNC_ARGS)) {
    projected_arguments = loom_func_like_arg_ids(
        loom_func_like_cast(module, parent_op), &projected_count);
  }
  iree_status_t status = iree_ok_status();
  for (uint16_t i = 0; i < block->arg_count && iree_status_is_ok(status); ++i) {
    const loom_value_id_t argument = loom_block_arg_id(block, i);
    loom_value_fact_table_undefine(table, argument);
    if (loom_value_fact_table_has_seed(table, argument)) {
      if (table->seeds.arguments) {
        status = loom_value_fact_table_define(table, argument,
                                              table->seeds.arguments[i]);
      } else {
        status = loom_value_fact_table_clone_values(
            table,
            (loom_value_fact_table_view_t){table->seeds.table, &argument, 1},
            module);
      }
    }
    if (iree_status_is_ok(status) && i < projected_count) {
      const loom_value_facts_t facts =
          loom_value_fact_table_lookup(table, projected_arguments[i]);
      if (!loom_value_facts_is_unknown(facts)) {
        status = loom_value_fact_table_define(table, argument, facts);
      }
    }
  }
  return status;
}

static iree_status_t loom_value_fact_table_seed_block_args(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_block_t* block, loom_op_t* parent_op) {
  if (!block->arg_count) {
    return iree_ok_status();
  }
  const loom_region_descriptor_t* region_descriptor =
      parent_op == loom_region_parent_op(block->parent_region)
          ? loom_region_descriptor(module, block->parent_region)
          : NULL;
  IREE_RETURN_IF_ERROR(loom_value_fact_table_seed_entry_inputs(
      table, module, block, parent_op, region_descriptor));
  // Declared preconditions establish parameter facts before native defaults.
  // In particular, an explicit wide range remains a wide carrier contract.
  IREE_RETURN_IF_ERROR(loom_value_fact_table_apply_func_predicates(
      table, module, block, parent_op));
  loom_value_fact_reference_origin_t origin = {0};
  if (parent_op == table->context.function.op &&
      block == loom_region_const_entry_block(block->parent_region)) {
    origin = table->context.reference_origin;
  }
  // Native domains constrain unseeded parameters, not internal block arguments
  // whose incoming values can have wider, producer-established ranges.
  const loom_target_facts_t* parameter_target =
      origin.kind == LOOM_VALUE_FACT_REFERENCE_ORIGIN_ENTRY
          ? loom_value_fact_table_block_target_facts(table, block)
          : NULL;
  const loom_value_fact_memory_space_t buffer_memory_space =
      region_descriptor && iree_any_bit_set(region_descriptor->flags,
                                            LOOM_REGION_GLOBAL_BUFFER_ARGS)
          ? LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL
          : LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN;
  loom_value_fact_uniform_scope_t parameter_scope =
      LOOM_VALUE_FACT_UNIFORM_SCOPE_NONE;
  if (region_descriptor && iree_any_bit_set(region_descriptor->flags,
                                            LOOM_REGION_CLUSTER_UNIFORM_ARGS)) {
    parameter_scope = LOOM_VALUE_FACT_UNIFORM_SCOPE_CLUSTER;
  } else if (region_descriptor &&
             iree_any_bit_set(region_descriptor->flags,
                              LOOM_REGION_WORKGROUP_UNIFORM_ARGS)) {
    parameter_scope = LOOM_VALUE_FACT_UNIFORM_SCOPE_WORKGROUP;
  } else if (parameter_target &&
             parameter_target->storage.snapshot.subgroup_size == 1) {
    parameter_scope = LOOM_VALUE_FACT_UNIFORM_SCOPE_SUBGROUP;
  }
  for (uint16_t i = 0; i < block->arg_count; ++i) {
    loom_value_id_t value_id = loom_block_arg_id(block, i);
    if (value_id >= module->values.count) {
      continue;
    }
    loom_type_t type = loom_module_value_type(module, value_id);
    loom_value_facts_t facts = loom_value_facts_unknown();
    const bool has_entry =
        loom_value_fact_table_try_lookup(table, value_id, &facts);
    if (origin.kind == LOOM_VALUE_FACT_REFERENCE_ORIGIN_ENTRY) {
      origin.entry_value_id = value_id;
    }
    if (!has_entry || origin.kind == LOOM_VALUE_FACT_REFERENCE_ORIGIN_ENTRY) {
      if (loom_type_is_buffer(type)) {
        IREE_RETURN_IF_ERROR(loom_value_fact_table_seed_buffer_arg(
            &table->context, value_id, buffer_memory_space, origin, &facts));
      } else if (loom_type_is_view(type)) {
        IREE_RETURN_IF_ERROR(loom_value_fact_table_seed_view_arg(
            &table->context, value_id, type, origin, &facts));
      } else if (!has_entry || parameter_target) {
        facts = loom_value_fact_table_seed_value_arg(table, value_id, type,
                                                     parameter_target, facts);
      }
    }
    // Declaration and caller facts may already establish a wider scope.
    if (parameter_scope != LOOM_VALUE_FACT_UNIFORM_SCOPE_NONE &&
        !loom_value_facts_is_uniform_at_scope(facts, parameter_scope)) {
      loom_value_facts_mark_uniform_at_scope(&facts, parameter_scope);
    }
    // Even an unknown independent input must participate in incoming CFG joins.
    IREE_RETURN_IF_ERROR(loom_value_fact_table_define(
        table, value_id,
        loom_value_fact_table_refine_definition_domain(module, value_id,
                                                       facts)));
  }
  return loom_value_fact_table_seed_loop_iv_arg(table, module, block,
                                                parent_op);
}

iree_status_t loom_value_fact_table_refresh_entry_args(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_block_t* block, loom_op_t* parent_op) {
  const loom_value_fact_reference_origin_t saved_origin =
      table->context.reference_origin;
  if (parent_op && parent_op == table->context.function.op &&
      parent_op == loom_region_parent_op(block->parent_region)) {
    table->context.reference_origin.region_index =
        block->parent_region->parent_index;
  }
  iree_status_t status =
      loom_value_fact_table_seed_block_args(table, module, block, parent_op);
  table->context.reference_origin = saved_origin;
  return status;
}

//===----------------------------------------------------------------------===//
// CFG block argument summaries
//===----------------------------------------------------------------------===//

static iree_status_t loom_value_fact_table_define_block_arg_facts(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_value_id_t arg_id, loom_value_facts_t facts, bool* out_changed) {
  if (arg_id >= module->values.count) {
    return iree_ok_status();
  }
  loom_type_t type = loom_module_value_type(module, arg_id);
  loom_value_facts_t previous;
  if (out_changed &&
      (!loom_value_fact_table_try_lookup(table, arg_id, &previous) ||
       !loom_value_fact_table_facts_equal_for_type(module, type, table,
                                                   previous, table, facts))) {
    *out_changed = true;
  }
  return loom_value_fact_table_define(table, arg_id, facts);
}

static iree_status_t loom_value_fact_table_join_cfg_block_arg_incoming(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_type_t type, loom_value_id_t source_value, bool* inout_has_facts,
    loom_value_facts_t* inout_facts) {
  // A forward CFG solve can see backedge operands before the producing block
  // has run in the current iteration. Undefined entries are skipped until the
  // producer contributes facts; values that are defined-but-unknown still have
  // entries and participate in the meet below.
  loom_value_facts_t source_facts;
  if (!loom_value_fact_table_try_lookup(table, source_value, &source_facts)) {
    return iree_ok_status();
  }
  if (!*inout_has_facts) {
    *inout_facts = source_facts;
    *inout_has_facts = true;
    return iree_ok_status();
  }
  loom_value_facts_t joined = loom_value_facts_unknown();
  IREE_RETURN_IF_ERROR(loom_value_fact_table_meet_for_type(
      table, module, type, table, *inout_facts, table, source_facts, &joined));
  *inout_facts = joined;
  return iree_ok_status();
}

// Numeric loop constraints are independent of widening and lane distribution.
// Every member of a forwarding component uses its own header observation.
static loom_value_facts_t loom_value_fact_table_refine_cfg_recurrence(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_cfg_region_t* region, loom_value_id_t argument,
    loom_value_facts_t facts) {
  const loom_value_t* value = loom_module_value(module, argument);
  const uint16_t block_index = loom_value_def_block(value)->region_index;
  const uint16_t loop_index =
      loom_cfg_loop_nest_innermost(&region->loops, block_index);
  if (loop_index == LOOM_CFG_LOOP_NEST_NONE ||
      region->loops.loops[loop_index].header_index != block_index) {
    return facts;
  }
  const loom_value_fact_induction_t* induction =
      &region->inductions[loop_index];
  const loom_loop_recurrence_facts_t counter =
      loom_value_fact_induction_facts(table, module, induction);
  if (induction->value == argument) {
    facts = loom_value_fact_recurrence_refine(facts, counter.values);
  }
  const loom_value_fact_recurrence_t* equation =
      loom_value_fact_recurrence_set_lookup(&region->recurrences[loop_index],
                                            loom_value_def_index(value));
  loom_loop_recurrence_facts_t recurrence;
  if (counter.trip_count_kind != LOOM_LOOP_TRIP_COUNT_UNKNOWN && equation &&
      loom_value_fact_recurrence_evaluate(
          table, module, equation, counter.trip_count, counter.trip_count_kind,
          &recurrence)) {
    facts = loom_value_fact_recurrence_refine(facts, recurrence.values);
  }
  return facts;
}

static iree_status_t loom_value_fact_table_compute_cfg_block_arg(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_cfg_region_t* region, const loom_scc_t* component,
    uint16_t block_index, uint16_t arg_index, bool widen,
    uint32_t feedback_round, loom_value_fact_cfg_changed_fn_t on_changed,
    void* user_data, bool* out_changed) {
  const loom_cfg_graph_t* graph = &region->graph;
  const loom_block_t* block = graph->blocks[block_index].block;
  if (!block || arg_index >= block->arg_count) {
    return iree_ok_status();
  }
  loom_value_id_t arg_id = loom_block_arg_id(block, arg_index);
  if (arg_id >= module->values.count) {
    return iree_ok_status();
  }
  loom_type_t type = loom_module_value_type(module, arg_id);

  const uint16_t header_loop =
      loom_cfg_loop_nest_innermost(&region->loops, block_index);
  const bool exits_at_header =
      header_loop != LOOM_CFG_LOOP_NEST_NONE &&
      region->loops.loops[header_loop].header_index == block_index &&
      iree_any_bit_set(region->inductions[header_loop].flags,
                       LOOM_VALUE_FACT_INDUCTION_EXITS_AT_HEADER);

  bool has_facts = false;
  loom_value_facts_t control_facts = loom_value_facts_unknown();
  loom_value_facts_mark_cluster_uniform(&control_facts);
  bool all_source_values_match = true;
  loom_value_id_t first_source_value = LOOM_VALUE_ID_INVALID;
  loom_value_facts_t incoming_facts = loom_value_facts_unknown();
  // A forwarding component has one least fixed-point join over its external
  // inputs. Internal edges only circulate that same set and add no facts.
  iree_host_size_t member_count = component ? component->node_count : 1;
  iree_host_size_t component_index =
      component ? region->argument_components[component->nodes[0]]
                : IREE_HOST_SIZE_MAX;
  for (iree_host_size_t member = 0; member < member_count; ++member) {
    if (component) {
      const loom_value_fact_cfg_argument_t* argument =
          &region->arguments[component->nodes[member]];
      block_index = argument->block_index;
      arg_index = argument->argument_index;
      block = graph->blocks[block_index].block;
    }
    loom_cfg_edge_index_span_t predecessor_edges =
        loom_cfg_graph_predecessor_edges(graph, block_index);
    for (iree_host_size_t i = 0; i < predecessor_edges.count; ++i) {
      const loom_cfg_edge_info_t* predecessor_edge =
          loom_cfg_graph_edge(graph, predecessor_edges.values[i]);
      if (predecessor_edge == NULL) {
        continue;
      }
      uint16_t predecessor_index = predecessor_edge->source_block_index;
      if (!loom_cfg_graph_block_is_reachable(graph, predecessor_index)) {
        continue;
      }
      if (exits_at_header &&
          predecessor_edges.values[i] ==
              region->loops.loops[header_loop].backedges.unique_index) {
        continue;
      }
      const loom_block_t* predecessor_block =
          graph->blocks[predecessor_index].block;
      const loom_value_id_t* edge_args = NULL;
      uint16_t edge_arg_count = 0;
      if (!predecessor_block ||
          !loom_cfg_terminator_payload_for_successor(
              predecessor_block->last_op, block, &edge_args, &edge_arg_count) ||
          arg_index >= edge_arg_count) {
        continue;
      }
      // Internal forwarding edges still select dynamic observations, even
      // when their numeric inputs add nothing to the component's value join.
      loom_value_facts_propagate_binary_distribution(
          control_facts,
          loom_value_fact_control_execution(region->control, predecessor_index),
          &control_facts);
      const loom_value_id_t source_value = edge_args[arg_index];
      if (component) {
        iree_host_size_t source =
            loom_value_fact_cfg_region_argument_index(region, source_value);
        if (source != IREE_HOST_SIZE_MAX &&
            region->argument_components[source] == component_index) {
          continue;
        }
      }
      if (first_source_value == LOOM_VALUE_ID_INVALID) {
        first_source_value = source_value;
      } else if (source_value != first_source_value) {
        all_source_values_match = false;
      }
      IREE_RETURN_IF_ERROR(loom_value_fact_table_join_cfg_block_arg_incoming(
          table, module, type, source_value, &has_facts, &incoming_facts));
    }
  }
  if (!has_facts) {
    return iree_ok_status();
  }

  // Control participates in the incoming equation before widening. Comparing
  // an already constrained value against unconstrained inputs would otherwise
  // make an unchanged numeric range appear unstable on every iteration.
  if (!all_source_values_match) {
    loom_value_facts_propagate_binary_distribution(
        incoming_facts, control_facts, &incoming_facts);
    if (loom_value_facts_is_lane_varying(incoming_facts)) {
      loom_value_facts_mark_lane_distribution_for_type(type, &incoming_facts);
    }
  }
  // Forwarding members share numeric inputs, but their type constraints are
  // local to each definition's execution block. Settle each complete equation
  // before widening or comparing it with the previous iteration.
  for (iree_host_size_t member = 0; member < member_count; ++member) {
    loom_value_id_t value_id =
        component ? region->arguments[component->nodes[member]].value_id
                  : arg_id;
    loom_type_t member_type = loom_module_value_type(module, value_id);
    loom_value_facts_t facts = loom_value_fact_table_refine_definition_domain(
        module, value_id, incoming_facts);
    loom_value_facts_t current_facts;
    if (widen && !exits_at_header &&
        loom_value_fact_table_try_lookup(table, value_id, &current_facts)) {
      IREE_RETURN_IF_ERROR(loom_value_fact_table_widen_for_type(
          table, module, member_type, table, current_facts, table, facts,
          feedback_round, &facts));
      facts = loom_value_fact_table_refine_definition_domain(module, value_id,
                                                             facts);
    }
    facts = loom_value_fact_table_refine_cfg_recurrence(table, module, region,
                                                        value_id, facts);
    bool changed = false;
    IREE_RETURN_IF_ERROR(loom_value_fact_table_define_block_arg_facts(
        table, module, value_id, facts, &changed));
    if (changed) {
      *out_changed = true;
      if (on_changed) {
        IREE_RETURN_IF_ERROR(on_changed(user_data, value_id));
      }
    }
  }
  return iree_ok_status();
}

// Every direct-forwarding component consumes already joined source components.
// Arithmetic producers remain external inputs and advance in the outer solve.
static iree_status_t loom_value_fact_table_compute_cfg_forwarding(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_cfg_region_t* region,
    iree_host_size_t control_flow_component, uint32_t feedback_round,
    bool widen, iree_arena_allocator_t* recurrence_arena, bool* out_changed) {
  IREE_RETURN_IF_ERROR(loom_value_fact_cfg_update_forwarding(
      region, control_flow_component, table->transient_arena));
  const loom_scc_t* blocks =
      &region->control_flow.components.values[control_flow_component];
  if (widen && feedback_round == 0) {
    for (iree_host_size_t i = 0; i < blocks->node_count; ++i) {
      IREE_RETURN_IF_ERROR(loom_value_fact_cfg_build_recurrences(
          table, module, region, (uint16_t)blocks->nodes[i], recurrence_arena));
    }
  }
  const loom_value_fact_cfg_forwarding_t* partition =
      &region->control_flow.forwarding[control_flow_component];
  for (iree_host_size_t i = 0; i < partition->component_count; ++i) {
    const loom_scc_t* component =
        &region->components[partition->argument_offset + i];
    const loom_value_fact_cfg_argument_t* argument =
        &region->arguments[component->nodes[0]];
    IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_cfg_block_arg(
        table, module, region, component->is_cycle ? component : NULL,
        argument->block_index, argument->argument_index, widen, feedback_round,
        NULL, NULL, out_changed));
  }
  return iree_ok_status();
}

static iree_status_t loom_value_fact_table_compute_cfg_block_args(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_cfg_region_t* region, uint16_t block_index,
    bool* out_changed) {
  loom_value_fact_cfg_update_induction(table, module, region, block_index);
  if (block_index == 0) {
    return iree_ok_status();
  }
  const loom_block_t* block = region->graph.blocks[block_index].block;
  for (uint16_t i = 0; i < block->arg_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_cfg_block_arg(
        table, module, region, NULL, block_index, i, false, 0, NULL, NULL,
        out_changed));
  }
  return iree_ok_status();
}

iree_status_t loom_value_fact_table_update_cfg_block_args(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_cfg_region_t* region, uint16_t block_index,
    loom_value_fact_cfg_changed_fn_t on_changed, void* user_data) {
  if (block_index == 0 ||
      !loom_cfg_graph_block_is_reachable(&region->graph, block_index)) {
    return iree_ok_status();
  }
  const loom_block_t* block = region->graph.blocks[block_index].block;
  bool changed = false;
  for (uint16_t i = 0; i < block->arg_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_cfg_block_arg(
        table, module, region, NULL, block_index, i, false, 0, on_changed,
        user_data, &changed));
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Structured region summaries
//===----------------------------------------------------------------------===//

#define LOOM_VALUE_FACT_CFG_MAX_ITERATIONS 16

static iree_status_t loom_value_fact_table_compute_cfg_block_tree(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_cfg_region_t* structure, uint16_t block_index,
    bool* out_changed) {
  const loom_block_t* block = structure->graph.blocks[block_index].block;
  loom_op_t* op = NULL;
  loom_block_for_each_op(block, op) {
    bool op_changed = false;
    IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_op_and_report(
        table, module, op, &op_changed));
    *out_changed = *out_changed || op_changed;
    if (!op->region_count) {
      continue;
    }
    const loom_op_vtable_t* vtable = loom_op_vtable(module, op);
    if (loom_op_vtable_has_nested_results(vtable)) {
      // Structured fact summaries visit their own nested regions.
      continue;
    }
    loom_region_t** regions = loom_op_regions(op);
    for (uint8_t i = 0; i < op->region_count; ++i) {
      IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_region_tree(
          table, module, regions[i], op));
    }
  }
  const bool control_changed =
      loom_value_fact_cfg_update_control(table, structure, block_index);
  *out_changed = *out_changed || control_changed;
  return iree_ok_status();
}

#define LOOM_VALUE_FACT_CFG_SAVED_CHUNK_CAPACITY 128u

static_assert(LOOM_VALUE_FACT_CFG_SAVED_CHUNK_CAPACITY <= UINT8_MAX,
              "saved fact chunk count must fit in one byte");

// Saved facts distinguish changed results from values merely revisited while
// solving a cycle. Extension IDs continue to name payloads in the same table.
// Incremental solves retain auxiliary publications in the trailing column;
// initial bounded-solve restarts need only the numeric column and value IDs.
typedef struct loom_value_fact_cfg_saved_chunk_t {
  // Next chunk in definition order, or NULL at the end of the stream.
  struct loom_value_fact_cfg_saved_chunk_t* next;
  // Values whose equations are being restarted.
  loom_value_id_t value_ids[LOOM_VALUE_FACT_CFG_SAVED_CHUNK_CAPACITY];
  // Facts before this update, indexed by the same row as value_ids.
  loom_value_facts_t facts[LOOM_VALUE_FACT_CFG_SAVED_CHUNK_CAPACITY];
  // Complete auxiliary facts, present only when capture_auxiliary is set.
  loom_value_fact_auxiliary_snapshot_t auxiliary[];
} loom_value_fact_cfg_saved_chunk_t;

typedef struct loom_value_fact_cfg_saved_values_t {
  // Whether completion must compare auxiliary publications as well as numbers.
  bool capture_auxiliary;
  // First saved chunk for the component and its nested definitions.
  loom_value_fact_cfg_saved_chunk_t* first;
  // Append cursor. Every preceding chunk has all rows initialized.
  struct {
    // Final chunk, or NULL when no definitions have been saved.
    loom_value_fact_cfg_saved_chunk_t* chunk;
    // Initialized rows in the final chunk's value-ID and fact columns.
    uint8_t count;
  } tail;
} loom_value_fact_cfg_saved_values_t;

static iree_status_t loom_value_fact_table_save_cfg_value(
    loom_value_fact_table_t* table, loom_value_id_t value_id,
    iree_arena_allocator_t* arena, loom_value_fact_cfg_saved_values_t* saved) {
  if (value_id == LOOM_VALUE_ID_INVALID) {
    return iree_ok_status();
  }
  loom_value_fact_cfg_saved_chunk_t* chunk = saved->tail.chunk;
  if (!chunk || saved->tail.count == LOOM_VALUE_FACT_CFG_SAVED_CHUNK_CAPACITY) {
    const iree_host_size_t auxiliary_size =
        saved->capture_auxiliary ? LOOM_VALUE_FACT_CFG_SAVED_CHUNK_CAPACITY *
                                       sizeof(chunk->auxiliary[0])
                                 : 0;
    IREE_RETURN_IF_ERROR(iree_arena_allocate(
        arena, sizeof(*chunk) + auxiliary_size, (void**)&chunk));
    chunk->next = NULL;
    if (saved->tail.chunk) {
      saved->tail.chunk->next = chunk;
    } else {
      saved->first = chunk;
    }
    saved->tail.chunk = chunk;
    saved->tail.count = 0;
  }
  chunk->value_ids[saved->tail.count] = value_id;
  chunk->facts[saved->tail.count] =
      loom_value_fact_table_lookup(table, value_id);
  if (saved->capture_auxiliary) {
    loom_value_fact_table_snapshot_auxiliary(
        table, value_id, &chunk->auxiliary[saved->tail.count]);
  }
  ++saved->tail.count;
  loom_value_fact_table_undefine(table, value_id);
  return iree_ok_status();
}

static iree_status_t loom_value_fact_table_save_cfg_block(
    loom_value_fact_table_t* table, const loom_block_t* block,
    bool include_args, iree_arena_allocator_t* arena,
    loom_value_fact_cfg_saved_values_t* saved) {
  if (include_args) {
    for (uint16_t i = 0; i < block->arg_count; ++i) {
      IREE_RETURN_IF_ERROR(loom_value_fact_table_save_cfg_value(
          table, loom_block_arg_id(block, i), arena, saved));
    }
  }
  loom_op_t* op = NULL;
  loom_block_for_each_op((loom_block_t*)block, op) {
    for (uint16_t i = 0; i < op->result_count; ++i) {
      IREE_RETURN_IF_ERROR(loom_value_fact_table_save_cfg_value(
          table, loom_op_const_results(op)[i], arena, saved));
    }
    loom_region_t** regions = loom_op_regions(op);
    for (uint8_t i = 0; i < op->region_count; ++i) {
      if (!regions[i]) {
        continue;
      }
      loom_block_t* child_block = NULL;
      loom_region_for_each_block(regions[i], child_block) {
        IREE_RETURN_IF_ERROR(loom_value_fact_table_save_cfg_block(
            table, child_block, true, arena, saved));
      }
    }
  }
  return iree_ok_status();
}

// A bounded solve may stop before a changed input reaches every dependent
// value. Reset the complete solve scope, including provisional op results,
// before evaluating it once with unconstrained block arguments. Captures and
// function entry arguments retain the facts established outside this scope.
static iree_status_t loom_value_fact_table_reset_cfg_values(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_cfg_saved_values_t* saved) {
  loom_value_fact_loop_replay_invalidate(table);
  for (const loom_value_fact_cfg_saved_chunk_t* chunk = saved->first; chunk;
       chunk = chunk->next) {
    const uint32_t value_count = chunk->next
                                     ? LOOM_VALUE_FACT_CFG_SAVED_CHUNK_CAPACITY
                                     : saved->tail.count;
    for (uint32_t i = 0; i < value_count; ++i) {
      loom_value_id_t value_id = chunk->value_ids[i];
      IREE_RETURN_IF_ERROR(loom_value_fact_table_define(
          table, value_id,
          loom_value_fact_table_unknown_for_value(module, value_id)));
    }
  }
  return iree_ok_status();
}

// A reset discards provisional feedback, not the loop's declared equations.
// Evaluate those equations against the reset table: an inner loop whose count
// depends on forgotten outer state cannot reuse its earlier numeric proof.
static iree_status_t loom_value_fact_table_seed_cfg_recurrences(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_cfg_region_t* region, uint16_t block_index) {
  const uint16_t loop_index =
      loom_cfg_loop_nest_innermost(&region->loops, block_index);
  if (loop_index == LOOM_CFG_LOOP_NEST_NONE ||
      region->loops.loops[loop_index].header_index != block_index) {
    return iree_ok_status();
  }
  const loom_block_t* block = region->graph.blocks[block_index].block;
  for (uint16_t i = 0; i < block->arg_count; ++i) {
    const loom_value_id_t value_id = loom_block_arg_id(block, i);
    const loom_value_facts_t facts =
        loom_value_fact_table_refine_cfg_recurrence(
            table, module, region, value_id,
            loom_value_fact_table_lookup(table, value_id));
    IREE_RETURN_IF_ERROR(loom_value_fact_table_define(table, value_id, facts));
  }
  return iree_ok_status();
}

// A component's inputs are stable before its solve. Only its feedback needs
// iteration; definitions in predecessor and successor components do not.
static iree_status_t loom_value_fact_table_iterate_cfg_component(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_cfg_region_t* region, const loom_scc_t* component,
    iree_arena_allocator_t* scratch_arena,
    const loom_value_fact_cfg_saved_values_t* restart_values) {
  iree_host_size_t component_index =
      component - region->control_flow.components.values;
  const iree_host_size_t* blocks = component->nodes;
  loom_value_fact_cfg_seed_control(table, region, component);
  bool converged = false;
  for (uint32_t sweep = 0; sweep < LOOM_VALUE_FACT_CFG_MAX_ITERATIONS;
       ++sweep) {
    bool changed = false;
    // Seed producers in execution order before joining the whole forwarding
    // partition. An inner loop's initializer can live inside this component.
    // The seed sweep has no backedge join and consumes no widening round.
    if (sweep != 0) {
      const uint32_t feedback_round = sweep - 1;
      IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_cfg_forwarding(
          table, module, region, component_index, feedback_round,
          /*widen=*/true, scratch_arena, &changed));
    }
    for (iree_host_size_t i = 0; i < component->node_count; ++i) {
      uint16_t block_index = blocks[i];
      if (sweep == 0) {
        IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_cfg_block_args(
            table, module, region, block_index, &changed));
      }
      IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_cfg_block_tree(
          table, module, region, block_index, &changed));
    }
    // A complete traversal establishes constant results and selector roots.
    // Reverse postorder publishes dominating SSA dependencies before use;
    // backedge equations change only operand-dependent numeric facts.
    table->replaying = true;
    if (!changed) {
      converged = true;
      break;
    }
  }
  if (converged) {
    // The widening solve has established a post-fixed point. A descending
    // transfer sweep can recover bounded inputs that reached a carried value
    // after widening, without another convergence solve or new analysis.
    bool changed = false;
    IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_cfg_forwarding(
        table, module, region, component_index, /*feedback_round=*/0,
        /*widen=*/false, scratch_arena, &changed));
    if (changed) {
      for (iree_host_size_t i = 0; i < component->node_count; ++i) {
        IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_cfg_block_tree(
            table, module, region, blocks[i], &changed));
      }
    }
  } else {
    loom_value_fact_cfg_saved_values_t initial_values = {0};
    if (!restart_values) {
      for (iree_host_size_t i = 0; i < component->node_count; ++i) {
        IREE_RETURN_IF_ERROR(loom_value_fact_table_save_cfg_block(
            table, region->graph.blocks[blocks[i]].block, blocks[i] != 0,
            scratch_arena, &initial_values));
      }
      restart_values = &initial_values;
    }
    IREE_RETURN_IF_ERROR(
        loom_value_fact_table_reset_cfg_values(table, module, restart_values));
    // Typed unknown rows are defined but no longer contain computed constant
    // facts. Reestablish the complete traversal before reusing those rows.
    table->replaying = false;
    loom_value_fact_cfg_seed_control(table, region, component);
    for (iree_host_size_t i = 0; i < component->node_count; ++i) {
      bool changed = false;
      IREE_RETURN_IF_ERROR(loom_value_fact_table_seed_cfg_recurrences(
          table, module, region, blocks[i]));
      IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_cfg_block_tree(
          table, module, region, blocks[i], &changed));
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_value_fact_table_solve_cfg_component(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_cfg_region_t* region, const loom_scc_t* component,
    iree_arena_allocator_t* scratch_arena,
    const loom_value_fact_cfg_saved_values_t* restart_values) {
  IREE_RETURN_IF_ERROR(loom_value_fact_table_enable_replay_generations(table));
  const bool was_replaying = table->replaying;
  iree_status_t status = loom_value_fact_table_iterate_cfg_component(
      table, module, region, component, scratch_arena, restart_values);
  table->replaying = was_replaying;
  return status;
}

iree_status_t loom_value_fact_table_recompute_cfg_component(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_cfg_region_t* region, const loom_scc_t* component,
    iree_arena_allocator_t* scratch_arena,
    loom_value_fact_cfg_changed_fn_t on_changed, void* user_data) {
  loom_value_fact_cfg_saved_values_t saved = {.capture_auxiliary = true};
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < component->node_count && iree_status_is_ok(status); ++i) {
    const iree_host_size_t block_index = component->nodes[i];
    status = loom_value_fact_table_save_cfg_block(
        table, region->graph.blocks[block_index].block, block_index != 0,
        scratch_arena, &saved);
  }
  if (iree_status_is_ok(status)) {
    status = loom_value_fact_table_solve_cfg_component(
        table, module, region, component, scratch_arena, &saved);
  }
  for (const loom_value_fact_cfg_saved_chunk_t* chunk = saved.first;
       chunk && iree_status_is_ok(status); chunk = chunk->next) {
    const uint32_t value_count = chunk->next
                                     ? LOOM_VALUE_FACT_CFG_SAVED_CHUNK_CAPACITY
                                     : saved.tail.count;
    for (uint32_t i = 0; i < value_count && iree_status_is_ok(status); ++i) {
      loom_value_id_t value_id = chunk->value_ids[i];
      bool changed = !loom_value_fact_table_facts_equal_for_type(
          module, loom_module_value_type(module, value_id), table,
          chunk->facts[i], table,
          loom_value_fact_table_lookup(table, value_id));
      if (!changed) {
        loom_value_fact_auxiliary_snapshot_t current;
        loom_value_fact_table_snapshot_auxiliary(table, value_id, &current);
        changed = !loom_value_fact_auxiliary_snapshot_equal(
            &chunk->auxiliary[i], &current);
      }
      if (changed) {
        status = on_changed(user_data, value_id);
      }
    }
  }
  for (iree_host_size_t i = 0; i < component->node_count; ++i) {
    const uint16_t block_index = component->nodes[i];
    const uint16_t loop_index =
        loom_cfg_loop_nest_innermost(&region->loops, block_index);
    if (loop_index != LOOM_CFG_LOOP_NEST_NONE &&
        region->loops.loops[loop_index].header_index == block_index) {
      region->recurrences[loop_index] = (loom_value_fact_recurrence_set_t){0};
    }
  }
  return status;
}

static iree_status_t loom_value_fact_table_solve_cfg_region_tree(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_region_t* region, loom_op_t* parent_op,
    const loom_value_fact_cfg_region_t* structure,
    iree_arena_allocator_t* scratch_arena) {
  if (region->block_count == 0) {
    return iree_ok_status();
  }
  loom_block_t* entry_block = loom_region_entry_block(region);
  IREE_RETURN_IF_ERROR(loom_value_fact_table_seed_block_args(
      table, module, entry_block, parent_op));

  const loom_cfg_graph_t* graph = &structure->graph;
  const loom_scc_list_t* components = &structure->control_flow.components;
  const iree_host_size_t count =
      graph->has_cycles ? components->count : graph->reverse_postorder.count;
  for (iree_host_size_t i = 0; i < count; ++i) {
    // Retained components have successor-before-predecessor ordinals. Solve
    // predecessors first so a cycle publishes its fixed point before any
    // downstream block consumes it. A DAG already has topological RPO.
    const loom_scc_t* component =
        graph->has_cycles ? &components->values[count - 1 - i] : NULL;
    if (component && component->is_cycle) {
      IREE_RETURN_IF_ERROR(loom_value_fact_table_solve_cfg_component(
          table, module, structure, component, scratch_arena, NULL));
    } else {
      const uint16_t block_index =
          component ? component->nodes[0] : graph->reverse_postorder.values[i];
      bool changed = false;
      IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_cfg_block_args(
          table, module, structure, block_index, &changed));
      IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_cfg_block_tree(
          table, module, structure, block_index, &changed));
    }
  }
  uint16_t changed_block = 0;
  while (loom_value_fact_control_take_changed_block(structure->control,
                                                    &changed_block)) {
  }
  iree_bitmap_reset_all(structure->control_flow.dirty);
  return iree_ok_status();
}

static iree_status_t loom_value_fact_table_compute_cfg_region_tree(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_region_t* region, loom_op_t* parent_op) {
  const loom_value_fact_cfg_region_t* structure = NULL;
  IREE_RETURN_IF_ERROR(loom_value_fact_table_get_or_build_cfg_region(
      table, module, region, &structure));
  iree_arena_allocator_t recurrence_arena;
  iree_arena_initialize(table->transient_arena->block_pool, &recurrence_arena);
  iree_status_t status = loom_value_fact_table_solve_cfg_region_tree(
      table, module, region, parent_op, structure, &recurrence_arena);
  if (structure->loops.loop_count != 0) {
    memset(structure->recurrences, 0,
           structure->loops.loop_count * sizeof(*structure->recurrences));
  }
  iree_arena_deinitialize(&recurrence_arena);
  return status;
}

static IREE_ATTRIBUTE_ALWAYS_INLINE iree_status_t
loom_value_fact_table_publish_result(loom_value_fact_table_t* table,
                                     const loom_module_t* module,
                                     loom_value_id_t result,
                                     loom_value_facts_t facts,
                                     bool* out_changed) {
  const loom_type_t type = loom_module_value_type(module, result);
  // Inference may be less precise than the verified definition domain.
  facts = loom_value_fact_table_refine_definition_domain(module, result, facts);
  table->result_type_kind_bits |= UINT32_C(1) << loom_type_kind(type);
  loom_value_facts_t previous;
  const bool defined =
      loom_value_fact_table_try_lookup(table, result, &previous);
  // Equal tuples in one table name the same immutable extension payload.
  // Their row already owns scope membership, so publication is complete.
  if (defined && loom_value_facts_equal(previous, facts)) {
    return iree_ok_status();
  }
  if (out_changed &&
      (!defined || !loom_value_fact_table_facts_equal_for_type(
                       module, type, table, previous, table, facts))) {
    *out_changed = true;
  }
  return loom_value_fact_table_define(table, result, facts);
}

static iree_status_t loom_value_fact_table_define_results_in_scope(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_op_t* op, const loom_value_facts_t* result_facts,
    uint16_t result_count, loom_value_fact_uniform_scope_t operand_scope,
    const loom_value_facts_t* temporal_scope, bool* out_changed) {
  const loom_value_id_t* results = loom_op_const_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    const loom_value_id_t result = results[i];
    if (result == LOOM_VALUE_ID_INVALID || result >= module->values.count) {
      continue;
    }
    loom_value_facts_t facts =
        i < result_count ? result_facts[i] : loom_value_facts_unknown();
    const loom_value_fact_uniform_scope_t definition_scope =
        iree_max(loom_value_facts_uniform_scope(facts), operand_scope);
    if (temporal_scope) {
      loom_value_facts_propagate_binary_distribution(facts, *temporal_scope,
                                                     &facts);
      if (loom_value_facts_is_lane_varying(facts)) {
        loom_value_facts_mark_lane_distribution_for_type(
            loom_module_value_type(module, result), &facts);
      }
    }
    const loom_value_fact_uniform_scope_t previous_scope =
        loom_value_fact_table_definition_uniform_scope(table, result);
    IREE_RETURN_IF_ERROR(loom_value_fact_table_publish_result(
        table, module, result, facts, out_changed));
    const loom_value_fact_uniform_scope_t retained_scope =
        definition_scope > loom_value_facts_uniform_scope(
                               loom_value_fact_table_lookup(table, result))
            ? definition_scope
            : LOOM_VALUE_FACT_UNIFORM_SCOPE_NONE;
    IREE_RETURN_IF_ERROR(loom_value_fact_table_define_uniform_scope(
        table, result, retained_scope));
    if (out_changed && previous_scope != retained_scope) {
      *out_changed = true;
    }
  }
  return iree_ok_status();
}

iree_status_t loom_value_fact_table_define_results(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_op_t* op, const loom_value_facts_t* result_facts,
    uint16_t result_count, bool* out_changed) {
  if (table->definition_distributions) {
    return loom_value_fact_table_define_results_in_scope(
        table, module, op, result_facts, result_count,
        LOOM_VALUE_FACT_UNIFORM_SCOPE_NONE, NULL, out_changed);
  }
  const loom_value_id_t* results = loom_op_const_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    const loom_value_id_t result = results[i];
    if (result == LOOM_VALUE_ID_INVALID || result >= module->values.count) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_value_fact_table_publish_result(
        table, module, result,
        i < result_count ? result_facts[i] : loom_value_facts_unknown(),
        out_changed));
  }
  return iree_ok_status();
}

// Selection and value forwarding are independent. A selected branch publishes
// its choice even with no results. An ordered scope can reach its continuation
// from more than one clause, without any selector or proof of uniform choice.
static IREE_ATTRIBUTE_NOINLINE iree_status_t
loom_value_fact_table_compute_region_results(loom_value_fact_table_t* table,
                                             const loom_module_t* module,
                                             loom_op_t* op,
                                             const loom_op_vtable_t* vtable,
                                             bool* out_changed) {
  loom_value_facts_t selector_facts = loom_value_facts_unknown();
  uint8_t selected = LOOM_REGION_INDEX_NONE;
  if (vtable->region_branch) {
    const loom_region_branch_t branch = {.op = op,
                                         .vtable = vtable->region_branch};
    selector_facts = loom_value_fact_table_lookup(
        table, loom_region_branch_selector(branch));
    selected = loom_value_fact_table_publish_branch_selection(table, branch,
                                                              selector_facts);
  }
  if (!op->result_count) {
    return iree_ok_status();
  }

  // Classify each exit once for the whole tuple. This list is bounded by the
  // region count and lives only during publication, after lexical descent.
  const loom_value_id_t* sources[UINT8_MAX];
  uint8_t source_count = 0;
  const uint8_t first = selected == LOOM_REGION_INDEX_NONE ? 0 : selected;
  const uint8_t end =
      selected == LOOM_REGION_INDEX_NONE ? op->region_count : selected + 1;
  for (uint8_t i = first; i < end; ++i) {
    const loom_op_t* yield = loom_op_region_result_yield(vtable, op, i);
    if (yield) {
      sources[source_count++] = loom_op_const_operands(yield);
    } else if (loom_op_regions(op)[i] &&
               !loom_single_block_region_is_terminated(
                   loom_op_regions(op)[i])) {
      // An unfinished arm could still supply any value. Its siblings alone
      // cannot establish a result proof until the edit completes.
      source_count = 0;
      break;
    }
  }
  if (!source_count) {
    // An edit can withdraw the last incoming tuple. Publish the type domain
    // so neither the owner nor its users retain the old proof.
    return loom_value_fact_table_define_results(table, module, op, NULL, 0,
                                                out_changed);
  }

  loom_value_facts_t* results = NULL;
  IREE_RETURN_IF_ERROR(
      loom_value_fact_table_facts_scratch(table, op->result_count, &results));
  for (uint16_t i = 0; i < op->result_count; ++i) {
    const loom_value_id_t source = sources[0][i];
    loom_value_facts_t facts = loom_value_fact_table_lookup(table, source);
    const loom_type_t type =
        loom_module_value_type(module, loom_op_const_results(op)[i]);
    bool distinct = false;
    for (uint8_t j = 1; j < source_count; ++j) {
      const loom_value_id_t incoming = sources[j][i];
      if (incoming == source) {
        continue;
      }
      distinct = true;
      IREE_RETURN_IF_ERROR(loom_value_fact_table_meet_for_type(
          table, module, type, table, facts, table,
          loom_value_fact_table_lookup(table, incoming), &facts));
    }
    if (distinct) {
      loom_value_facts_propagate_binary_distribution(facts, selector_facts,
                                                     &facts);
      if (loom_value_facts_is_lane_varying(facts)) {
        loom_value_facts_mark_lane_distribution_for_type(type, &facts);
      }
    }
    results[i] = facts;
  }
  return loom_value_fact_table_define_results(table, module, op, results,
                                              op->result_count, out_changed);
}

//===----------------------------------------------------------------------===//
// Forward pass: compute facts for ops
//===----------------------------------------------------------------------===//

iree_status_t loom_value_fact_table_compute_op(loom_value_fact_table_t* table,
                                               const loom_module_t* module,
                                               const loom_op_t* op) {
  return loom_value_fact_table_compute_op_and_report(table, module, op, NULL);
}

static IREE_ATTRIBUTE_NOINLINE iree_status_t
loom_value_fact_table_define_observation_results(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_op_t* op, loom_value_facts_t* result_facts, bool* out_changed) {
  const bool observes_execution =
      loom_traits_may_read(op->traits) ||
      loom_traits_are_convergent(op->traits) ||
      loom_traits_has_unique_identity(op->traits) ||
      iree_any_bit_set(op->traits, LOOM_TRAIT_CALLABLE_BOUNDARY);
  loom_value_facts_t temporal_scope = loom_value_facts_unknown();
  if (observes_execution && op->result_count) {
    temporal_scope =
        loom_value_fact_table_block_temporal_scope(table, op->parent_block);
    if (iree_all_bits_set(op->traits,
                          LOOM_TRAIT_CALLABLE_BOUNDARY | LOOM_TRAIT_PURE)) {
      // Pure call summaries describe one invocation. Inputs already uniform
      // at every observation also prove that changing invocation time cannot
      // introduce lane differences; memory and convergent calls lack that
      // independent proof.
      loom_value_fact_uniform_scope_t invariant_scope =
          LOOM_VALUE_FACT_UNIFORM_SCOPE_CLUSTER;
      const loom_value_id_t* operands = loom_op_const_operands(op);
      for (uint16_t i = 0; i < op->operand_count; ++i) {
        const loom_value_fact_uniform_scope_t input_scope =
            loom_value_facts_uniform_scope(
                loom_value_fact_table_lookup(table, operands[i]));
        invariant_scope = iree_min(invariant_scope, input_scope);
      }
      if (invariant_scope > loom_value_facts_uniform_scope(temporal_scope)) {
        loom_value_facts_mark_uniform_at_scope(&temporal_scope,
                                               invariant_scope);
      }
    }
  }
  // Ordinary definitions need no observation bookkeeping. Keep their dense
  // publication independent of the optional proof domain.
  if (!table->definition_distributions &&
      (!observes_execution || loom_value_facts_uniform_scope(temporal_scope) ==
                                  LOOM_VALUE_FACT_UNIFORM_SCOPE_CLUSTER)) {
    if (observes_execution) {
      const loom_value_id_t* results = loom_op_const_results(op);
      for (uint16_t i = 0; i < op->result_count; ++i) {
        loom_value_facts_propagate_binary_distribution(
            result_facts[i], temporal_scope, &result_facts[i]);
        if (loom_value_facts_is_lane_varying(result_facts[i])) {
          loom_value_facts_mark_lane_distribution_for_type(
              loom_module_value_type(module, results[i]), &result_facts[i]);
        }
      }
    }
    return loom_value_fact_table_define_results(table, module, op, result_facts,
                                                op->result_count, out_changed);
  }
  loom_value_fact_uniform_scope_t operand_scope =
      LOOM_VALUE_FACT_UNIFORM_SCOPE_NONE;
  // Pure elementwise operations preserve agreement on the whole vector even
  // when their inference also tracks differences between its element lanes.
  const bool transfers_agreement =
      loom_traits_have_distribution_transfer(op->traits) ||
      (!observes_execution &&
       iree_all_bits_set(op->traits, LOOM_TRAIT_PURE | LOOM_TRAIT_ELEMENTWISE));
  if (table->definition_distributions && op->operand_count != 0 &&
      transfers_agreement) {
    operand_scope = LOOM_VALUE_FACT_UNIFORM_SCOPE_CLUSTER;
    const loom_value_id_t* operands = loom_op_const_operands(op);
    for (uint16_t i = 0; i < op->operand_count; ++i) {
      const loom_value_facts_t local =
          loom_value_fact_table_lookup_at(table, module, operands[i], op);
      operand_scope =
          iree_min(operand_scope, loom_value_facts_uniform_scope(local));
    }
  }
  return loom_value_fact_table_define_results_in_scope(
      table, module, op, result_facts, op->result_count, operand_scope,
      observes_execution ? &temporal_scope : NULL, out_changed);
}

static IREE_ATTRIBUTE_ALWAYS_INLINE iree_status_t
loom_value_fact_table_define_ordinary_results(loom_value_fact_table_t* table,
                                              const loom_module_t* module,
                                              const loom_op_t* op,
                                              loom_value_facts_t* result_facts,
                                              bool* out_changed) {
  if (!table->definition_distributions && !loom_traits_may_read(op->traits) &&
      !loom_traits_are_convergent(op->traits) &&
      !loom_traits_has_unique_identity(op->traits) &&
      !iree_any_bit_set(op->traits, LOOM_TRAIT_CALLABLE_BOUNDARY)) {
    return loom_value_fact_table_define_results(table, module, op, result_facts,
                                                op->result_count, out_changed);
  }
  return loom_value_fact_table_define_observation_results(
      table, module, op, result_facts, out_changed);
}

static iree_status_t loom_value_fact_table_compute_ordinary_op(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_op_t* op, const loom_op_vtable_t* vtable, bool* out_changed) {
  if (!vtable || !vtable->infer_facts) {
    // An inactive field supplies no value to its successor's meet. Leaving
    // its entry unpublished also handles loops before any success is seen.
    if (loom_error_poison_isa(op)) {
      return iree_ok_status();
    }
    // Opaque operations still define complete results. Apply sibling type
    // constraints before publishing, so a later result cannot overwrite a
    // range established by an earlier shaped result.
    loom_value_facts_t* result_facts = NULL;
    IREE_RETURN_IF_ERROR(loom_value_fact_table_facts_scratch(
        table, op->result_count, &result_facts));
    const loom_value_id_t* results = loom_op_const_results(op);
    iree_status_t status = iree_ok_status();
    for (uint16_t i = 0; i < op->result_count && iree_status_is_ok(status);
         ++i) {
      const loom_value_id_t result = results[i];
      if (loom_value_fact_table_has_seed(table, result)) {
        status = loom_value_fact_table_clone_origins(table, table->seeds.table,
                                                     result);
        if (iree_status_is_ok(status)) {
          status = loom_value_fact_table_clone_fact_for_type(
              table, table->seeds.table, module,
              loom_module_value_type(module, result),
              loom_value_fact_table_lookup(table->seeds.table, result),
              &result_facts[i]);
        }
      } else {
        result_facts[i] =
            loom_value_fact_table_unknown_for_value(module, result);
      }
    }
    IREE_RETURN_IF_ERROR(status);
    IREE_RETURN_IF_ERROR(loom_value_fact_table_define_ordinary_results(
        table, module, op, result_facts, out_changed));
    return loom_value_fact_table_propagate_origins(table, module, op,
                                                   out_changed);
  }

  // Get scratch for operand + result facts.
  iree_host_size_t total =
      (iree_host_size_t)op->operand_count + op->result_count;
  loom_value_facts_t* scratch = NULL;
  IREE_RETURN_IF_ERROR(
      loom_value_fact_table_facts_scratch(table, total, &scratch));
  loom_value_facts_t* operand_facts = scratch;
  loom_value_facts_t* result_facts =
      op->result_count ? scratch + op->operand_count : NULL;

  // Gather operand facts from the table.
  const loom_value_id_t* operands = loom_op_const_operands(op);
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    operand_facts[i] = loom_value_fact_table_lookup(table, operands[i]);
  }
  if (table->context.refine_operands.fn) {
    table->context.publication->numeric_operands =
        table->context.refine_operands.fn(
            table->context.refine_operands.user_data, table, op, operand_facts);
  }

  // The active publication owns auxiliary result changes alongside the dense
  // numeric facts below.
  IREE_RETURN_IF_ERROR(vtable->infer_facts(&table->context, module, op,
                                           operand_facts, result_facts));

  const loom_value_id_t* results = loom_op_const_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    loom_value_fact_table_apply_operand_distribution(
        module, op, operand_facts, results[i], &result_facts[i]);
  }
  IREE_RETURN_IF_ERROR(loom_value_fact_table_define_ordinary_results(
      table, module, op, result_facts, out_changed));

  return loom_value_fact_table_propagate_origins(table, module, op,
                                                 out_changed);
}

// Publication generations survive nested convergence and changes that later
// revert. Result watermarks belong to completed equations, not individual
// solver iterations; a changed input remains visible until its consumer runs.
static bool loom_value_fact_table_operands_unchanged(
    const loom_value_fact_table_t* table, const loom_op_t* op) {
  uint32_t evaluated = UINT32_MAX;
  const loom_value_id_t* results = loom_op_const_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    const uint32_t generation =
        loom_value_fact_table_replay_generation(table, results[i]);
    if (!generation || (generation & UINT32_C(1))) {
      return false;
    }
    evaluated = iree_min(evaluated, generation);
  }
  const loom_value_id_t* operands = loom_op_const_operands(op);
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    // A reused equation still depends on every operand. The enclosing loop
    // must retain those reads even when inference itself is skipped.
    loom_value_fact_table_record_read(table, operands[i]);
    if ((loom_value_fact_table_replay_generation(table, operands[i]) &
         ~UINT32_C(1)) > evaluated) {
      return false;
    }
  }
  return true;
}

static iree_status_t loom_value_fact_table_infer_scoped_op(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_op_t* op, const loom_op_vtable_t* vtable, bool* out_changed) {
  if (op->region_count && loom_op_vtable_has_nested_results(vtable)) {
    table->regions.has_structured_summaries = true;
    iree_status_t status =
        vtable->loop_like
            ? loom_value_fact_table_compute_loop_like_summary(
                  table, module, (loom_op_t*)op, vtable, out_changed)
            : loom_value_fact_table_compute_region_results(
                  table, module, (loom_op_t*)op, vtable, out_changed);
    if (iree_status_is_ok(status) && table->summary_computed.fn) {
      table->summary_computed.fn(table->summary_computed.user_data, op);
    }
    return status;
  }
  // A void call can still publish argument facts to its callee. Without
  // results or an inference callback, the publication is empty.
  if (!op->result_count && !(vtable && vtable->infer_facts)) {
    return iree_ok_status();
  }
  loom_value_fact_origin_publication_t publication;
  IREE_RETURN_IF_ERROR(loom_value_fact_table_begin_origins(
      table, module, op, out_changed, &publication));
  iree_status_t status = loom_value_fact_table_compute_ordinary_op(
      table, module, op, vtable, out_changed);
  loom_value_fact_table_end_origins(table, iree_status_is_ok(status));
  if (iree_status_is_ok(status) && table->replay.generation) {
    // Inference and typed publication are complete. Every result participates,
    // including unchanged siblings of a multi-result equation and aliases
    // whose consumers can reuse facts even though the alias cannot.
    const loom_value_id_t* results = loom_op_const_results(op);
    for (uint16_t i = 0; i < op->result_count; ++i) {
      loom_value_fact_table_set_replay_generation(table, results[i],
                                                  table->replay.generation);
    }
  }
  return status;
}

// A full traversal can accumulate both changes in the same flag or omit
// reporting entirely. Incremental propagation collects them separately.
static iree_status_t loom_value_fact_table_refresh_op(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_op_t* op, loom_value_fact_components_t components,
    bool* inferred_changed, bool* selectors_changed) {
  // Constant-like facts depend on immutable literal/type state. Reuse them
  // only after a completed traversal; nested restarts still seed missing rows.
  if (table->replaying &&
      iree_any_bit_set(op->traits, LOOM_TRAIT_CONSTANT_LIKE) &&
      loom_value_fact_table_has_entry(table, loom_op_const_results(op)[0])) {
    return iree_ok_status();
  }
  const loom_op_vtable_t* vtable = loom_op_vtable(module, op);
  if (table->replaying && table->replay.generation && op->result_count &&
      loom_value_fact_table_infers_from_operands(table, vtable) &&
      loom_value_fact_table_operands_unchanged(table, op)) {
    return iree_ok_status();
  }

  // Identities publish exact relations on any change. Track both components
  // even without a change report so a stable refresh never republishes a
  // relation already consumed by a materializer.
  const bool identity = loom_traits_are_fact_identity(op->traits);
  bool identity_changed = false;
  if (identity && !inferred_changed) {
    inferred_changed = &identity_changed;
    selectors_changed = &identity_changed;
  }

  // Selector sets depend on IR and operand selector sets, independently of
  // the scoped target and numerical feedback.
  if ((components & LOOM_VALUE_FACT_COMPONENT_SELECTORS) && !table->replaying &&
      op->result_count) {
    const bool has_condition_role =
        vtable && iree_any_bit_set(vtable->operand_role_mask,
                                   LOOM_OPERAND_ROLE_MASK_SELECT_CONDITION);
    if (table->select_dependencies.index || has_condition_role) {
      IREE_RETURN_IF_ERROR(loom_value_fact_table_propagate_select_dependencies(
          table, module, op, has_condition_role ? vtable : NULL,
          selectors_changed));
      if (identity && *selectors_changed) {
        *inferred_changed = true;
      }
    }
  }
  if (!(components & LOOM_VALUE_FACT_COMPONENT_INFERRED)) {
    return iree_ok_status();
  }

  if (!table->regions.has_independent_targets) {
    return loom_value_fact_table_infer_scoped_op(table, module, op, vtable,
                                                 inferred_changed);
  }
  const loom_target_facts_t* parent_target = table->context.target_facts;
  table->context.target_facts =
      loom_value_fact_table_block_target_facts(table, op->parent_block);
  iree_status_t status = loom_value_fact_table_infer_scoped_op(
      table, module, op, vtable, inferred_changed);
  table->context.target_facts = parent_target;
  return status;
}

iree_status_t loom_value_fact_table_update_op_summary(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_op_t* op, loom_value_fact_components_t components,
    loom_value_fact_components_t* out_changed) {
  bool inferred_changed = false;
  bool selectors_changed = false;
  IREE_RETURN_IF_ERROR(loom_value_fact_table_refresh_op(
      table, module, op, components, &inferred_changed, &selectors_changed));
  *out_changed = (inferred_changed ? LOOM_VALUE_FACT_COMPONENT_INFERRED : 0) |
                 (selectors_changed ? LOOM_VALUE_FACT_COMPONENT_SELECTORS : 0);
  return iree_ok_status();
}

iree_status_t loom_value_fact_table_compute_op_summary(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_op_t* op, bool* out_changed) {
  if (out_changed) {
    *out_changed = false;
  }
  return loom_value_fact_table_refresh_op(table, module, op,
                                          LOOM_VALUE_FACT_COMPONENT_ALL,
                                          out_changed, out_changed);
}

static iree_status_t loom_value_fact_table_seed_branch_region(
    loom_value_fact_table_t* table, loom_region_branch_t branch,
    loom_region_t* region, uint8_t region_index) {
  const loom_region_branch_truth_t truth =
      loom_region_branch_region_truth(branch, region_index);
  if (truth == LOOM_REGION_BRANCH_TRUTH_UNKNOWN) {
    return iree_ok_status();
  }
  return loom_value_fact_table_set_region_branch_truth(table, region, truth);
}

iree_status_t loom_value_fact_table_compute_op_and_report(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_op_t* op, bool* out_changed) {
  if (!op->region_count) {
    return loom_value_fact_table_compute_op_summary(table, module, op,
                                                    out_changed);
  }
  IREE_RETURN_IF_ERROR(
      loom_value_fact_table_seed_nested_target_scopes(table, module, op));
  const loom_op_vtable_t* vtable = loom_op_vtable(module, op);
  if (loom_op_vtable_has_result_yields(vtable)) {
    for (uint8_t i = 0; i < op->region_count; ++i) {
      loom_region_t* region = loom_op_regions(op)[i];
      if (!region) {
        continue;
      }
      if (vtable->region_branch) {
        const loom_region_branch_t branch = {.op = (loom_op_t*)op,
                                             .vtable = vtable->region_branch};
        IREE_RETURN_IF_ERROR(
            loom_value_fact_table_seed_branch_region(table, branch, region, i));
      }
      IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_region_tree(
          table, module, region, (loom_op_t*)op));
    }
  }
  return loom_value_fact_table_compute_op_summary(table, module, op,
                                                  out_changed);
}

// Continuations for acyclic lexical descent. Loop and CFG solvers retain their
// own fixed-point iteration; each body evaluation uses this same traversal.
struct loom_value_fact_region_frame_t {
  // Region whose blocks are being evaluated.
  loom_region_t* region;
  // Owner supplying block-argument and execution-scope facts.
  loom_op_t* parent_op;
  // Next block to seed after the current block's operations finish.
  uint16_t next_block_index;
  // Next operation in the current block, or NULL at the block's end.
  loom_op_t* next_op;
  // Suspended operation while its nested regions are evaluated.
  struct {
    // Owner of the regions, or NULL when no descent is pending.
    loom_op_t* op;
    // Contract for a local result join, or NULL for independent regions.
    const loom_op_vtable_t* result_owner;
    // Next region of op to evaluate.
    uint8_t next_region_index;
  } children;
};

static iree_status_t loom_value_fact_table_begin_region(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_region_t* region, loom_op_t* parent_op,
    loom_value_fact_region_frame_t* out_frame) {
  *out_frame = (loom_value_fact_region_frame_t){
      .region = region,
      .parent_op = parent_op,
  };
  loom_value_facts_t temporal_scope = loom_value_facts_unknown();
  bool may_repeat = false;
  if (!parent_op || parent_op == table->context.function.op) {
    loom_value_facts_mark_cluster_uniform(&temporal_scope);
  } else {
    temporal_scope = loom_value_fact_table_block_temporal_scope(
        table, parent_op->parent_block);
    may_repeat =
        loom_loop_like_isa(loom_loop_like_cast(module, parent_op)) ||
        loom_value_fact_table_block_may_repeat(table, parent_op->parent_block);
  }
  IREE_RETURN_IF_ERROR(loom_value_fact_table_set_region_temporal_scope(
      table, region, parent_op, temporal_scope, may_repeat));
  if (iree_any_bit_set(region->flags, LOOM_REGION_INSTANCE_FLAG_CFG)) {
    out_frame->next_block_index = region->block_count;
    return loom_value_fact_table_compute_cfg_region_tree(table, module, region,
                                                         parent_op);
  }
  return iree_ok_status();
}

iree_status_t loom_value_fact_table_compute_region_tree(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_region_t* region, loom_op_t* parent_op) {
  if (!region) {
    return iree_ok_status();
  }
  // Flat regions need no traversal allocation. Reentrant loop/CFG evaluation
  // reserves a suffix after any suspended traversal's live frames. Keep only
  // indices across those calls: nested evaluation can relocate the buffer.
  const iree_host_size_t base_count = table->scratch.regions.count;
  loom_value_fact_region_frame_t root_frame;
  iree_status_t status = loom_value_fact_table_begin_region(
      table, module, region, parent_op, &root_frame);
  iree_host_size_t stack_count = 1;
  while (iree_status_is_ok(status) && stack_count > 0) {
    loom_value_fact_region_frame_t* frame =
        stack_count == 1
            ? &root_frame
            : &table->scratch.regions.values[table->scratch.regions.count - 1];
    if (frame->children.op) {
      loom_op_t* op = frame->children.op;
      if (frame->children.next_region_index < op->region_count) {
        const uint8_t region_index = frame->children.next_region_index++;
        loom_region_t* child = loom_op_regions(op)[region_index];
        if (!child) {
          continue;
        }
        const loom_op_vtable_t* owner = frame->children.result_owner;
        if (owner && owner->region_branch) {
          const loom_region_branch_t branch = {.op = op,
                                               .vtable = owner->region_branch};
          status = loom_value_fact_table_seed_branch_region(
              table, branch, child, region_index);
        }
        if (iree_status_is_ok(status) &&
            table->scratch.regions.count == table->scratch.regions.capacity) {
          status = iree_arena_grow_array(
              table->transient_arena, table->scratch.regions.count,
              table->scratch.regions.count + 1,
              sizeof(*table->scratch.regions.values),
              &table->scratch.regions.capacity,
              (void**)&table->scratch.regions.values);
        }
        if (iree_status_is_ok(status)) {
          // Reserve before entering: a CFG solver can reenter immediately.
          const iree_host_size_t index = table->scratch.regions.count++;
          ++stack_count;
          status = loom_value_fact_table_begin_region(
              table, module, child, op, &table->scratch.regions.values[index]);
        }
        continue;
      }
      frame->children.op = NULL;
      if (frame->children.result_owner) {
        status =
            loom_value_fact_table_compute_op_summary(table, module, op, NULL);
      }
      continue;
    }
    if (!frame->next_op) {
      if (frame->next_block_index == frame->region->block_count) {
        if (stack_count > 1) {
          --table->scratch.regions.count;
        }
        --stack_count;
        continue;
      }
      loom_block_t* block = frame->region->blocks[frame->next_block_index++];
      if (!block) {
        continue;
      }
      frame->next_op = block->first_op;
      status = loom_value_fact_table_seed_block_args(table, module, block,
                                                     frame->parent_op);
      continue;
    }
    loom_op_t* op = frame->next_op;
    frame->next_op = op->next_op;
    if (!op->region_count) {
      status =
          loom_value_fact_table_compute_op_summary(table, module, op, NULL);
      continue;
    }
    status = loom_value_fact_table_seed_nested_target_scopes(table, module, op);
    if (!iree_status_is_ok(status)) {
      continue;
    }
    const loom_op_vtable_t* vtable = loom_op_vtable(module, op);
    const bool postorder = loom_op_vtable_has_result_yields(vtable);
    if (!(vtable && vtable->loop_like)) {
      frame->children.op = op;
      frame->children.result_owner = postorder ? vtable : NULL;
      frame->children.next_region_index = 0;
    }
    if (!postorder) {
      status =
          loom_value_fact_table_compute_op_summary(table, module, op, NULL);
    }
  }
  table->scratch.regions.count = base_count;
  return status;
}

iree_status_t loom_value_fact_table_compute_region(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_func_like_t function, loom_region_t* region, loom_op_t* parent_op) {
  if (region) {
    IREE_RETURN_IF_ERROR(loom_value_fact_table_seed_root_target_scope(
        table, module, region, parent_op));
  }
  table->context.function = function;
  table->context.reference_origin = (loom_value_fact_reference_origin_t){0};
  if (loom_func_like_isa(function) && parent_op == function.op &&
      parent_op == loom_region_parent_op(region)) {
    table->context.reference_origin = (loom_value_fact_reference_origin_t){
        .function_symbol_id = loom_func_like_callee(function).symbol_id,
        .entry_value_id = LOOM_VALUE_ID_INVALID,
        .region_index = region->parent_index,
        .kind = LOOM_VALUE_FACT_REFERENCE_ORIGIN_ENTRY,
    };
  }
  return loom_value_fact_table_compute_region_tree(table, module, region,
                                                   parent_op);
}

iree_status_t loom_value_fact_table_compute(loom_value_fact_table_t* table,
                                            const loom_module_t* module,
                                            loom_func_like_t function) {
  loom_region_t* body = loom_func_like_body(function);
  if (!body) {
    return iree_ok_status();
  }
  const uint8_t body_region_index = loom_func_like_body_region_index(function);
  for (uint8_t i = 0; i < loom_func_like_region_count(function); ++i) {
    if (i == body_region_index) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_region(
        table, module, function, loom_func_like_region(function, i),
        function.op));
  }
  return loom_value_fact_table_compute_region(table, module, function, body,
                                              function.op);
}
