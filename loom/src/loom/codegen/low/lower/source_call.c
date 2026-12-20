// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/lower/source_call.h"

#include <string.h>

#include "loom/analysis/symbol_facts.h"
#include "loom/codegen/low/lower/call_predicates.h"
#include "loom/codegen/low/lower/context.h"
#include "loom/codegen/low/lower/representation_projection.h"
#include "loom/codegen/low/lower/source_signature_projection.h"
#include "loom/error/error_catalog.h"
#include "loom/ir/module.h"
#include "loom/ops/func_symbol_facts.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/signature_flags.h"
#include "loom/target/facts.h"
#include "loom/target/function_contract.h"

struct loom_low_lower_source_call_plan_t {
  // Canonical receiving signature retained by module call-interface selection.
  const loom_low_lower_call_interface_t* interface;
  // Function-owned conversion recipes, indexed by operand; NULL when empty.
  const void** operands;
};

// Native argument and result type IDs immediately follow this header, in that
// order. Source result bindings may require a different durable carrier.
struct loom_low_lower_source_invoke_plan_t {
  // Proved preconditions and their parameter correspondence, if present.
  const loom_low_call_argument_contract_t* argument_contract;
  // Function-owned receiving conversions, indexed by operand; NULL when empty.
  const void** operands;
  // Function-owned return-to-source conversions, indexed by result.
  const void** results;
};

struct loom_low_lower_projected_call_plan_t {
  // Whole-callable physical projection shared with the callee boundary.
  const loom_low_source_signature_projection_plan_t* projection;
  // Proved logical preconditions and their formal correspondence.
  const loom_low_call_argument_contract_t* argument_contract;
  // Logical postconditions and their complete formal correspondence.
  const loom_low_call_result_contract_t* result_contract;
};

bool loom_low_lower_source_call_is_direct(const loom_module_t* module,
                                          const loom_op_t* source_op) {
  if (source_op == NULL ||
      !iree_any_bit_set(source_op->traits, LOOM_TRAIT_CALLABLE_BOUNDARY)) {
    return false;
  }
  const loom_call_like_t call = loom_call_like_const_cast(module, source_op);
  return loom_call_like_is_direct_semantic(call);
}

bool loom_low_lower_source_call_requires_projection(
    const loom_low_lower_context_t* context, const loom_op_t* source_op) {
  if (!loom_low_lower_source_call_is_direct(context->module, source_op)) {
    return false;
  }
  const loom_symbol_ref_t callee = loom_call_like_callee(
      loom_call_like_const_cast(context->module, source_op));
  return loom_symbol_ref_is_valid(callee) && callee.module_id == 0 &&
         loom_low_source_signature_projection_index_find(
             context->options->source_signature_projections,
             callee.symbol_id) != NULL;
}

const loom_low_lower_call_interface_t* loom_low_lower_source_call_interface(
    const loom_low_lower_context_t* context, loom_call_like_t call) {
  const loom_symbol_ref_t callee = loom_call_like_callee(call);
  return loom_symbol_ref_is_valid(callee) && callee.module_id == 0
             ? loom_low_lower_call_interface_index_find(
                   context->options->call_interfaces, callee.symbol_id)
             : NULL;
}

iree_status_t loom_low_lower_source_call(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_low_lower_source_call_plan_t* plan) {
  loom_module_t* module = loom_low_lower_context_module(context);
  const loom_call_like_t call = loom_call_like_const_cast(module, source_op);
  IREE_ASSERT(loom_low_lower_source_call_is_direct(module, source_op));

  const loom_value_slice_t source_operands = loom_call_like_operands(call);
  const loom_low_lower_call_interface_t* interface = plan->interface;
  IREE_ASSERT(interface == NULL ||
              interface->argument_count == source_operands.count);
  loom_value_id_t* low_operands = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_allocate_emission_array(
      context, source_operands.count, sizeof(*low_operands),
      (void**)&low_operands));
  for (uint16_t i = 0; i < source_operands.count; ++i) {
    low_operands[i] =
        loom_low_lower_lookup_value(context, source_operands.values[i]);
    const loom_type_t actual_type =
        loom_module_value_type(module, low_operands[i]);
    const loom_type_t required_type =
        interface ? interface->argument_types[i] : actual_type;
    if (!loom_type_equal(actual_type, required_type) &&
        context->policy->control_operand.emit != NULL) {
      IREE_RETURN_IF_ERROR(context->policy->control_operand.emit(
          context->policy->control_operand.user_data, context, source_op,
          source_operands.values[i], low_operands[i], required_type,
          plan->operands ? plan->operands[i] : NULL, &low_operands[i]));
    }
    IREE_RETURN_IF_ERROR(loom_low_lower_materialize_structural_operand(
        context, source_op, i, source_operands.values[i], required_type,
        &low_operands[i]));
  }

  const loom_value_slice_t source_results = loom_call_like_results(call);
  const loom_type_t* result_types = NULL;
  if (interface != NULL) {
    IREE_ASSERT_EQ(interface->result_count, source_results.count);
    result_types = interface->result_types;
  } else {
    loom_type_t* planned_result_types = NULL;
    IREE_RETURN_IF_ERROR(loom_low_lower_structural_take_types(
        context, source_op, &planned_result_types,
        /*out_header_types=*/NULL));
    result_types = planned_result_types;
  }

  loom_low_func_call_build_flags_t build_flags = 0;
  const loom_callable_effect_contract_t effect_contract =
      loom_call_like_effect_contract(call);
  const uint8_t temperature = loom_call_like_temperature(call);
  const uint8_t inline_policy = loom_call_like_inline_policy(call);
  if (effect_contract != 0) {
    build_flags |= LOOM_LOW_FUNC_CALL_BUILD_FLAG_HAS_EFFECT_CONTRACT;
  }
  if (temperature != 0) {
    build_flags |= LOOM_LOW_FUNC_CALL_BUILD_FLAG_HAS_TEMPERATURE;
  }
  if (inline_policy != 0) {
    build_flags |= LOOM_LOW_FUNC_CALL_BUILD_FLAG_HAS_INLINE_POLICY;
  }
  loom_op_t* low_call_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_func_call_build(
      loom_low_lower_context_builder(context), build_flags, effect_contract,
      temperature, inline_policy, loom_call_like_callee(call), low_operands,
      source_operands.count, result_types, source_results.count,
      interface ? interface->tied_results : loom_op_tied_results(source_op),
      interface ? interface->tied_result_count : source_op->tied_result_count,
      source_op->location, &low_call_op));
  const iree_const_byte_span_t flags = loom_call_like_result_flags(call);
  if (flags.data_length) {
    IREE_RETURN_IF_ERROR(loom_low_func_call_set_result_flags(
        module, low_call_op,
        loom_attr_signature_flags(flags.data, (uint32_t)flags.data_length)));
  }

  const loom_value_id_t* low_results = loom_op_const_results(low_call_op);
  for (uint16_t i = 0; i < source_results.count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_lower_bind_value(
        context, source_results.values[i], low_results[i]));
  }
  return iree_ok_status();
}

static iree_string_view_t loom_low_source_call_symbol_name(
    const loom_module_t* module, loom_symbol_ref_t symbol_ref) {
  if (!loom_symbol_ref_is_valid(symbol_ref) || symbol_ref.module_id != 0 ||
      symbol_ref.symbol_id >= module->symbols.count) {
    return IREE_SV("<invalid>");
  }
  const loom_symbol_t* symbol = &module->symbols.entries[symbol_ref.symbol_id];
  if (symbol->name_id >= module->strings.count) {
    return IREE_SV("<unnamed>");
  }
  return loom_string_table_get(&module->strings, symbol->name_id);
}

static iree_status_t loom_low_source_call_emit_contract_error(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    iree_string_view_t callee_name, iree_string_view_t reason) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(callee_name),
      loom_param_string(reason),
  };
  return loom_low_lower_emit_target_context_error(
      context, source_op, LOOM_ERR_TARGET_072, params, IREE_ARRAYSIZE(params));
}

static iree_status_t loom_low_source_call_emit_count_error(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    iree_string_view_t callee_name, iree_string_view_t value_kind,
    uint32_t actual_count, uint32_t expected_count) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(callee_name),
      loom_param_string(value_kind),
      loom_param_u32(actual_count),
      loom_param_u32(expected_count),
  };
  return loom_low_lower_emit_target_context_error(
      context, source_op, LOOM_ERR_TARGET_073, params, IREE_ARRAYSIZE(params));
}

static iree_status_t loom_low_source_call_emit_type_error(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    iree_string_view_t callee_name, iree_string_view_t value_kind,
    loom_type_t actual_type, loom_type_t expected_type) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(callee_name),
      loom_param_string(value_kind),
      loom_param_type(actual_type),
      loom_param_type(expected_type),
  };
  return loom_low_lower_emit_target_context_error(
      context, source_op, LOOM_ERR_TARGET_074, params, IREE_ARRAYSIZE(params));
}

static iree_status_t loom_low_source_call_emit_representation_error(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    iree_string_view_t callee_name, iree_string_view_t callee_contract,
    iree_string_view_t caller_target_contract) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(callee_name),
      loom_param_string(callee_contract),
      loom_param_string(caller_target_contract),
  };
  return loom_low_lower_emit_target_context_error(
      context, source_op, LOOM_ERR_TARGET_075, params, IREE_ARRAYSIZE(params));
}

static iree_status_t loom_low_source_call_emit_target_error(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    iree_string_view_t callee_name, iree_string_view_t callee_target,
    iree_string_view_t caller_target) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(callee_name),
      loom_param_string(callee_target),
      loom_param_string(caller_target),
  };
  return loom_low_lower_emit_target_context_error(
      context, source_op, LOOM_ERR_TARGET_076, params, IREE_ARRAYSIZE(params));
}

static iree_string_view_t loom_low_source_call_function_descriptor_set(
    const loom_module_t* module, const loom_op_t* function_op) {
  const loom_string_id_t descriptor_set =
      loom_low_func_def_descriptor_set(function_op);
  if (descriptor_set >= module->strings.count) {
    return iree_string_view_empty();
  }
  return loom_string_table_get(&module->strings, descriptor_set);
}

static iree_status_t loom_low_source_call_resolve_callee_target(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_symbol_ref_t callee_ref, const loom_op_t* callee_op,
    iree_string_view_t callee_name,
    const loom_low_representation_projection_plan_t* projection,
    const loom_target_facts_t** out_callee_target_facts,
    const loom_low_descriptor_set_t** out_callee_descriptor_set) {
  *out_callee_target_facts = NULL;
  *out_callee_descriptor_set = NULL;

  if (projection != NULL) {
    *out_callee_descriptor_set =
        loom_low_representation_projection_descriptors(projection);
    *out_callee_target_facts =
        loom_low_representation_projection_target_facts(projection);
    return iree_ok_status();
  }

  const iree_string_view_t callee_contract =
      loom_low_source_call_function_descriptor_set(context->module, callee_op);
  *out_callee_descriptor_set = loom_low_descriptor_registry_lookup(
      context->options->descriptor_registry, callee_contract);
  if (*out_callee_descriptor_set == NULL) {
    return loom_low_source_call_emit_contract_error(
        context, source_op, callee_name,
        IREE_SV("the helper representation contract is not linked"));
  }

  if (!loom_symbol_ref_is_valid(loom_low_func_def_target(callee_op))) {
    return iree_ok_status();
  }

  loom_symbol_fact_table_t symbol_facts = {0};
  loom_symbol_fact_table_initialize(&symbol_facts, &context->planning_arena);
  const loom_symbol_facts_base_t* base_facts = NULL;
  IREE_RETURN_IF_ERROR(loom_symbol_fact_table_lookup_ref(
      &symbol_facts, context->module, callee_ref, &base_facts));
  const loom_func_symbol_facts_t* function_facts =
      loom_func_symbol_facts_cast(base_facts);
  if (function_facts == NULL) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "verified low helper '@%.*s' has no function symbol facts",
        (int)callee_name.size, callee_name.data);
  }

  bool target_valid = true;
  IREE_RETURN_IF_ERROR(loom_target_function_contract_resolve_facts(
      context->module, &symbol_facts, function_facts,
      context->diagnostic_emitter, &context->planning_arena, &target_valid,
      out_callee_target_facts));
  if (!target_valid) {
    *out_callee_descriptor_set = NULL;
    if (!loom_low_lower_context_diagnostic_limit_reached(context)) {
      ++context->result->error_count;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_low_source_call_map_result_type(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t source_result, loom_type_t* out_low_type) {
  if (loom_low_lower_value_binding_type_is_planned(context, source_result)) {
    *out_low_type = loom_low_lower_value_binding_type(context, source_result);
    return iree_ok_status();
  }
  const uint32_t previous_error_count = context->result->error_count;
  IREE_RETURN_IF_ERROR(loom_low_lower_map_value(context, source_op,
                                                source_result, out_low_type));
  if (loom_type_kind(*out_low_type) != LOOM_TYPE_NONE) {
    return iree_ok_status();
  }
  if (context->result->error_count != previous_error_count) {
    return iree_ok_status();
  }
  const loom_diagnostic_param_t params[] = {
      loom_param_string(IREE_SV("result")),
      loom_param_u64(source_result),
  };
  return loom_low_lower_emit_target_context_error(
      context, source_op, LOOM_ERR_TARGET_027, params, IREE_ARRAYSIZE(params));
}

iree_status_t loom_low_lower_source_call_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_source_call_plan_t** out_plan) {
  const loom_call_like_t call =
      loom_call_like_const_cast(context->module, source_op);
  loom_low_lower_source_call_plan_t* plan = NULL;
  IREE_RETURN_IF_ERROR(
      loom_low_lower_allocate_plan_data(context, sizeof(*plan), (void**)&plan));
  *plan = (loom_low_lower_source_call_plan_t){
      .interface = loom_low_lower_source_call_interface(context, call),
  };
  const loom_value_slice_t operands = loom_call_like_operands(call);
  if (plan->interface != NULL &&
      plan->interface->argument_count != operands.count) {
    // An authored entry ABI may import resources instead of receiving them
    // as arguments. Such an entry cannot be called through a direct edge.
    return loom_low_source_call_emit_count_error(
        context, source_op,
        loom_low_source_call_symbol_name(context->module,
                                         loom_call_like_callee(call)),
        IREE_SV("operand"), operands.count, plan->interface->argument_count);
  }
  const loom_value_slice_t results = loom_call_like_results(call);
  iree_status_t status = iree_ok_status();
  for (uint16_t i = 0; i < results.count && iree_status_is_ok(status) &&
                       context->result->error_count == 0;
       ++i) {
    loom_type_t type = loom_type_none();
    if (plan->interface != NULL) {
      type = plan->interface->result_types[i];
    } else {
      status = loom_low_source_call_map_result_type(context, source_op,
                                                    results.values[i], &type);
    }
    if (iree_status_is_ok(status) && context->result->error_count == 0) {
      status = loom_low_lower_plan_value_type(context, results.values[i], type);
    }
  }
  *out_plan = plan;
  return status;
}

static iree_status_t loom_low_source_call_prepare_operand(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_slice_t operands, uint16_t operand_index,
    loom_type_t actual_type, loom_type_t required_type,
    const void*** inout_recipes) {
  const void* recipe = NULL;
  IREE_RETURN_IF_ERROR(context->policy->control_operand.prepare(
      context->policy->control_operand.user_data, context, source_op,
      operands.values[operand_index], actual_type, required_type, &recipe));
  if (context->result->error_count != 0 || recipe == NULL) {
    return iree_ok_status();
  }
  if (*inout_recipes == NULL) {
    IREE_RETURN_IF_ERROR(loom_low_lower_allocate_function_array(
        context, operands.count, sizeof(**inout_recipes),
        (void**)inout_recipes));
    memset(*inout_recipes, 0, operands.count * sizeof(**inout_recipes));
  }
  (*inout_recipes)[operand_index] = recipe;
  return iree_ok_status();
}

// Callee selection fixes the receiver independently of the caller's selected
// producer. Admission is the one boundary where both carriers are available.
static iree_status_t loom_low_source_call_finalize_operand(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_symbol_ref_t callee, loom_value_slice_t operands,
    uint16_t operand_index, loom_type_t required_type,
    const void*** inout_recipes) {
  const loom_value_id_t operand = operands.values[operand_index];
  const loom_type_t actual_type =
      loom_low_lower_value_binding_type(context, operand);
  if (loom_type_equal(actual_type, required_type)) {
    return iree_ok_status();
  }
  if (!context->policy->control_operand.accepts ||
      !context->policy->control_operand.accepts(
          &context->fact_table->context,
          loom_module_value_type(context->module, operand),
          loom_value_fact_table_lookup_at(context->fact_table, context->module,
                                          operand, source_op),
          actual_type, required_type)) {
    return loom_low_source_call_emit_type_error(
        context, source_op,
        loom_low_source_call_symbol_name(context->module, callee),
        IREE_SV("operand"), actual_type, required_type);
  }
  return loom_low_source_call_prepare_operand(context, source_op, operands,
                                              operand_index, actual_type,
                                              required_type, inout_recipes);
}

iree_status_t loom_low_lower_source_call_finalize(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_source_call_plan_t* plan) {
  if (plan->interface == NULL) {
    return iree_ok_status();
  }
  const loom_call_like_t call =
      loom_call_like_const_cast(context->module, source_op);
  const loom_value_slice_t operands = loom_call_like_operands(call);
  iree_status_t status = iree_ok_status();
  for (uint16_t i = 0; i < operands.count && iree_status_is_ok(status) &&
                       context->result->error_count == 0;
       ++i) {
    status = loom_low_source_call_finalize_operand(
        context, source_op, loom_call_like_callee(call), operands, i,
        plan->interface->argument_types[i], &plan->operands);
  }
  return status;
}

iree_status_t loom_low_lower_projected_call_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_low_lower_projected_call_plan_t** out_plan) {
  *out_plan = NULL;
  IREE_ASSERT(
      loom_low_lower_source_call_requires_projection(context, source_op));
  const loom_call_like_t call =
      loom_call_like_const_cast(context->module, source_op);
  const loom_symbol_ref_t callee_ref = loom_call_like_callee(call);
  const loom_low_source_signature_projection_plan_t* projection =
      loom_low_source_signature_projection_index_find(
          context->options->source_signature_projections, callee_ref.symbol_id);
  IREE_ASSERT(projection != NULL);
  const iree_string_view_t callee_name =
      loom_low_source_call_symbol_name(context->module, callee_ref);

  const loom_op_t* callee_op =
      context->module->symbols.entries[callee_ref.symbol_id].defining_op;
  if (callee_op == NULL || !loom_func_like_isa(loom_func_like_const_cast(
                               context->module, callee_op))) {
    return loom_low_source_call_emit_contract_error(
        context, source_op, callee_name,
        IREE_SV("the projected callee is not a source callable"));
  }
  const loom_func_like_t callee =
      loom_func_like_const_cast(context->module, callee_op);

  uint16_t logical_argument_count = 0;
  const loom_type_t* logical_argument_types =
      loom_low_source_signature_projection_logical_argument_types(
          projection, &logical_argument_count);
  const loom_value_slice_t source_operands = loom_call_like_operands(call);
  if (source_operands.count != logical_argument_count) {
    return loom_low_source_call_emit_count_error(
        context, source_op, callee_name, IREE_SV("operand"),
        source_operands.count, logical_argument_count);
  }

  uint16_t logical_result_count = 0;
  const loom_type_t* logical_result_types =
      loom_low_source_signature_projection_logical_result_types(
          projection, &logical_result_count);
  const loom_value_slice_t source_results = loom_call_like_results(call);
  if (source_results.count != logical_result_count) {
    return loom_low_source_call_emit_count_error(
        context, source_op, callee_name, IREE_SV("result"),
        source_results.count, logical_result_count);
  }
  for (uint16_t i = 0; i < source_results.count; ++i) {
    loom_type_t result_type = loom_type_none();
    IREE_RETURN_IF_ERROR(loom_low_source_call_map_result_type(
        context, source_op, source_results.values[i], &result_type));
    if (loom_type_kind(result_type) == LOOM_TYPE_NONE) {
      return iree_ok_status();
    }
    if (!loom_type_equal(result_type, logical_result_types[i])) {
      return loom_low_source_call_emit_type_error(
          context, source_op, callee_name, IREE_SV("result"), result_type,
          logical_result_types[i]);
    }
    IREE_RETURN_IF_ERROR(loom_low_lower_plan_value_type(
        context, source_results.values[i], result_type));
  }

  loom_low_lower_projected_call_plan_t* plan = NULL;
  IREE_RETURN_IF_ERROR(
      loom_low_lower_allocate_plan_data(context, sizeof(*plan), (void**)&plan));
  *plan = (loom_low_lower_projected_call_plan_t){
      .projection = projection,
  };
  uint16_t callee_argument_count = 0;
  const loom_value_id_t* callee_arguments =
      loom_func_like_arg_ids(callee, &callee_argument_count);
  IREE_ASSERT_EQ(callee_argument_count, logical_argument_count);
  IREE_RETURN_IF_ERROR(loom_low_plan_call_argument_contract(
      context, source_op, callee_name, callee, callee_arguments,
      callee_argument_count, source_operands, &plan->argument_contract));
  IREE_RETURN_IF_ERROR(loom_low_plan_call_result_contract(
      context, callee, &plan->result_contract));
  if (context->result->error_count == 0) {
    *out_plan = plan;
  }
  (void)logical_argument_types;
  return iree_ok_status();
}

iree_status_t loom_low_lower_projected_call_finalize(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_low_lower_projected_call_plan_t* plan) {
  const loom_call_like_t call =
      loom_call_like_const_cast(context->module, source_op);
  const loom_value_slice_t operands = loom_call_like_operands(call);
  uint16_t expected_count = 0;
  const loom_type_t* expected_types =
      loom_low_source_signature_projection_logical_argument_types(
          plan->projection, &expected_count);
  IREE_ASSERT_EQ(operands.count, expected_count);
  for (uint16_t i = 0; i < operands.count; ++i) {
    const loom_type_t actual_type =
        loom_low_lower_value_binding_type(context, operands.values[i]);
    if (!loom_type_equal(actual_type, expected_types[i])) {
      return loom_low_source_call_emit_type_error(
          context, source_op,
          loom_low_source_call_symbol_name(context->module,
                                           loom_call_like_callee(call)),
          IREE_SV("operand"), actual_type, expected_types[i]);
    }
  }
  return iree_ok_status();
}

iree_status_t loom_low_lower_projected_call(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_low_lower_projected_call_plan_t* plan) {
  const loom_call_like_t call =
      loom_call_like_const_cast(context->module, source_op);
  const loom_value_slice_t source_operands = loom_call_like_operands(call);
  uint16_t logical_argument_count = 0;
  const loom_type_t* logical_argument_types =
      loom_low_source_signature_projection_logical_argument_types(
          plan->projection, &logical_argument_count);
  loom_value_id_t* logical_arguments = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_remap_values(
      context, source_op, source_operands.values, source_operands.count,
      logical_argument_types, &logical_arguments));
  IREE_RETURN_IF_ERROR(loom_low_materialize_call_argument_contract(
      context, source_op, plan->argument_contract, logical_arguments));

  uint16_t physical_argument_count = 0;
  (void)loom_low_source_signature_projection_physical_argument_types(
      plan->projection, &physical_argument_count);
  loom_value_id_t* physical_arguments = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_allocate_emission_array(
      context, physical_argument_count, sizeof(*physical_arguments),
      (void**)&physical_arguments));
  void* call_state = NULL;
  IREE_RETURN_IF_ERROR(loom_low_source_signature_projection_emit(
      plan->projection, context,
      LOOM_LOW_LOWER_SOURCE_SIGNATURE_EMISSION_CALL_ARGUMENTS, source_op,
      logical_arguments, logical_argument_count, physical_arguments,
      physical_argument_count, loom_low_lower_context_emission_arena(context),
      &call_state));

  uint16_t physical_result_count = 0;
  const loom_type_t* physical_result_types =
      loom_low_source_signature_projection_physical_result_types(
          plan->projection, &physical_result_count);
  uint16_t tied_result_count = 0;
  const loom_tied_result_t* tied_results =
      loom_low_source_signature_projection_tied_results(plan->projection,
                                                        &tied_result_count);
  loom_low_func_call_build_flags_t build_flags = 0;
  const loom_callable_effect_contract_t effect_contract =
      loom_call_like_effect_contract(call);
  const uint8_t temperature = loom_call_like_temperature(call);
  const uint8_t inline_policy = loom_call_like_inline_policy(call);
  if (effect_contract != 0) {
    build_flags |= LOOM_LOW_FUNC_CALL_BUILD_FLAG_HAS_EFFECT_CONTRACT;
  }
  if (temperature != 0) {
    build_flags |= LOOM_LOW_FUNC_CALL_BUILD_FLAG_HAS_TEMPERATURE;
  }
  if (inline_policy != 0) {
    build_flags |= LOOM_LOW_FUNC_CALL_BUILD_FLAG_HAS_INLINE_POLICY;
  }
  loom_op_t* low_call_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_func_call_build(
      loom_low_lower_context_builder(context), build_flags, effect_contract,
      temperature, inline_policy, loom_call_like_callee(call),
      physical_arguments, physical_argument_count, physical_result_types,
      physical_result_count, tied_results, tied_result_count,
      source_op->location, &low_call_op));

  const loom_value_slice_t source_results = loom_call_like_results(call);
  loom_value_id_t* logical_results = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_allocate_emission_array(
      context, source_results.count, sizeof(*logical_results),
      (void**)&logical_results));
  IREE_RETURN_IF_ERROR(loom_low_source_signature_projection_emit(
      plan->projection, context,
      LOOM_LOW_LOWER_SOURCE_SIGNATURE_EMISSION_CALL_RESULTS, source_op,
      loom_op_const_results(low_call_op), physical_result_count,
      logical_results, source_results.count,
      loom_low_lower_context_emission_arena(context), &call_state));
  IREE_RETURN_IF_ERROR(loom_low_materialize_call_result_contract(
      context, source_op, plan->result_contract, logical_arguments,
      logical_results));
  for (uint16_t i = 0; i < source_results.count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_lower_copy_value_name(
        context, source_results.values[i], logical_results[i]));
    IREE_RETURN_IF_ERROR(loom_low_lower_bind_value(
        context, source_results.values[i], logical_results[i]));
  }
  return iree_ok_status();
}

iree_status_t loom_low_lower_source_invoke_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_source_invoke_plan_t** out_plan) {
  *out_plan = NULL;
  loom_module_t* module = loom_low_lower_context_module(context);
  const loom_symbol_ref_t callee_ref = loom_low_invoke_callee(source_op);
  const iree_string_view_t callee_name =
      loom_low_source_call_symbol_name(module, callee_ref);
  if (!loom_symbol_ref_is_valid(callee_ref) || callee_ref.module_id != 0 ||
      callee_ref.symbol_id >= module->symbols.count) {
    return loom_low_source_call_emit_contract_error(
        context, source_op, callee_name,
        IREE_SV("the callee is not a module-local symbol"));
  }

  const loom_symbol_t* callee_symbol =
      &module->symbols.entries[callee_ref.symbol_id];
  const loom_op_t* callee_op = callee_symbol->defining_op;
  if (callee_op == NULL || !loom_low_func_def_isa(callee_op)) {
    return loom_low_source_call_emit_contract_error(
        context, source_op, callee_name,
        IREE_SV("the callee is not a low.func.def with a body"));
  }

  const loom_target_facts_t* callee_target_facts = NULL;
  const loom_low_descriptor_set_t* callee_descriptor_set = NULL;
  const loom_low_representation_projection_plan_t* callee_projection =
      loom_low_representation_projection_index_find(
          context->options->representation_projections, callee_ref.symbol_id);
  IREE_RETURN_IF_ERROR(loom_low_source_call_resolve_callee_target(
      context, source_op, callee_ref, callee_op, callee_name, callee_projection,
      &callee_target_facts, &callee_descriptor_set));
  if (callee_descriptor_set == NULL) {
    return iree_ok_status();
  }

  const loom_target_facts_t* caller_target_facts =
      loom_low_lower_context_target_facts(context);
  if (callee_target_facts != NULL &&
      !loom_target_facts_satisfy_specialization_requirement(
          caller_target_facts, callee_target_facts)) {
    return loom_low_source_call_emit_target_error(
        context, source_op, callee_name,
        loom_target_facts_identity_name(callee_target_facts),
        loom_target_facts_identity_name(caller_target_facts));
  }

  const loom_low_descriptor_set_t* caller_descriptor_set =
      loom_low_lower_context_descriptor_set(context);
  if (callee_descriptor_set != caller_descriptor_set) {
    const iree_string_view_t callee_contract = loom_low_descriptor_set_string(
        callee_descriptor_set, callee_descriptor_set->key_string_ref);
    const iree_string_view_t caller_target_contract =
        loom_low_lower_context_bundle(context)->config->contract_set.spelling;
    return loom_low_source_call_emit_representation_error(
        context, source_op, callee_name, callee_contract,
        caller_target_contract);
  }

  const loom_func_like_t callee = loom_func_like_const_cast(module, callee_op);
  uint16_t callee_argument_count = 0;
  const loom_value_id_t* callee_arguments =
      loom_func_like_arg_ids(callee, &callee_argument_count);
  const loom_value_slice_t source_operands =
      loom_low_invoke_operands(source_op);
  if (source_operands.count != callee_argument_count) {
    return loom_low_source_call_emit_count_error(
        context, source_op, callee_name, IREE_SV("operand"),
        source_operands.count, callee_argument_count);
  }

  const loom_value_slice_t callee_results =
      loom_low_func_def_results(callee_op);
  const loom_value_slice_t source_results = loom_low_invoke_results(source_op);
  if (source_results.count != callee_results.count) {
    return loom_low_source_call_emit_count_error(
        context, source_op, callee_name, IREE_SV("result"),
        source_results.count, callee_results.count);
  }

  loom_low_lower_source_invoke_plan_t* plan = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_allocate_plan_data(
      context,
      sizeof(*plan) + (callee_argument_count + source_results.count) *
                          sizeof(loom_type_id_t),
      (void**)&plan));
  *plan = (loom_low_lower_source_invoke_plan_t){0};
  loom_type_id_t* type_ids = (loom_type_id_t*)(plan + 1);
  for (uint16_t i = 0; i < callee_argument_count; ++i) {
    const loom_type_t type =
        callee_projection != NULL
            ? loom_low_representation_projection_argument_type(
                  callee_projection, i)
            : loom_module_value_type(module, callee_arguments[i]);
    IREE_RETURN_IF_ERROR(
        loom_module_intern_type_id(module, type, &type_ids[i]));
  }

  for (uint16_t i = 0; i < source_results.count; ++i) {
    loom_type_t result_type = loom_type_none();
    IREE_RETURN_IF_ERROR(loom_low_source_call_map_result_type(
        context, source_op, source_results.values[i], &result_type));
    if (loom_type_kind(result_type) == LOOM_TYPE_NONE) {
      return iree_ok_status();
    }
    const loom_type_t expected_type =
        callee_projection != NULL
            ? loom_low_representation_projection_result_type(callee_projection,
                                                             i)
            : loom_module_value_type(module, callee_results.values[i]);
    if (!loom_type_equal(result_type, expected_type) &&
        (!context->policy->control_operand.accepts ||
         !context->policy->control_operand.accepts(
             &context->fact_table->context,
             loom_module_value_type(module, source_results.values[i]),
             loom_value_fact_table_lookup(context->fact_table,
                                          source_results.values[i]),
             expected_type, result_type))) {
      return loom_low_source_call_emit_type_error(
          context, source_op, callee_name, IREE_SV("result"), result_type,
          expected_type);
    }
    IREE_RETURN_IF_ERROR(loom_low_lower_plan_value_type(
        context, source_results.values[i], result_type));
    IREE_RETURN_IF_ERROR(loom_module_intern_type_id(
        module, expected_type, &type_ids[callee_argument_count + i]));
    if (!loom_type_equal(result_type, expected_type)) {
      IREE_RETURN_IF_ERROR(loom_low_source_call_prepare_operand(
          context, source_op, source_results, i, expected_type, result_type,
          &plan->results));
    }
  }

  IREE_RETURN_IF_ERROR(loom_low_plan_call_argument_contract(
      context, source_op, callee_name, callee, callee_arguments,
      callee_argument_count, source_operands, &plan->argument_contract));
  if (context->result->error_count == 0) {
    *out_plan = plan;
  }
  return iree_ok_status();
}

iree_status_t loom_low_lower_source_invoke_finalize(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_source_invoke_plan_t* plan) {
  const loom_value_slice_t operands = loom_low_invoke_operands(source_op);
  const loom_type_id_t* type_ids = (const loom_type_id_t*)(plan + 1);
  iree_status_t status = iree_ok_status();
  for (uint16_t i = 0; i < operands.count && iree_status_is_ok(status) &&
                       context->result->error_count == 0;
       ++i) {
    status = loom_low_source_call_finalize_operand(
        context, source_op, loom_low_invoke_callee(source_op), operands, i,
        loom_type_table_get(&context->module->types, type_ids[i]),
        &plan->operands);
  }
  return status;
}

iree_status_t loom_low_lower_source_invoke(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_low_lower_source_invoke_plan_t* plan) {
  loom_module_t* module = context->module;
  const loom_symbol_ref_t callee_ref = loom_low_invoke_callee(source_op);
  const loom_value_slice_t source_operands =
      loom_low_invoke_operands(source_op);
  const loom_value_slice_t source_results = loom_low_invoke_results(source_op);
  const loom_type_id_t* type_ids = (const loom_type_id_t*)(plan + 1);
  loom_value_id_t* low_operands = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_allocate_emission_array(
      context, source_operands.count, sizeof(*low_operands),
      (void**)&low_operands));
  for (uint16_t i = 0; i < source_operands.count; ++i) {
    low_operands[i] =
        loom_low_lower_lookup_value(context, source_operands.values[i]);
    const loom_type_t expected_type =
        loom_type_table_get(&module->types, type_ids[i]);
    if (!loom_type_equal(loom_module_value_type(module, low_operands[i]),
                         expected_type)) {
      IREE_RETURN_IF_ERROR(context->policy->control_operand.emit(
          context->policy->control_operand.user_data, context, source_op,
          source_operands.values[i], low_operands[i], expected_type,
          plan->operands ? plan->operands[i] : NULL, &low_operands[i]));
    }
    IREE_RETURN_IF_ERROR(loom_low_lower_materialize_structural_operand(
        context, source_op, i, source_operands.values[i], expected_type,
        &low_operands[i]));
  }

  IREE_RETURN_IF_ERROR(loom_low_materialize_call_argument_contract(
      context, source_op, plan->argument_contract, low_operands));
  loom_type_t* result_types = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_allocate_emission_array(
      context, source_results.count, sizeof(*result_types),
      (void**)&result_types));
  for (uint16_t i = 0; i < source_results.count; ++i) {
    result_types[i] = loom_type_table_get(&module->types,
                                          type_ids[source_operands.count + i]);
  }

  loom_low_func_call_build_flags_t build_flags = 0;
  const loom_callable_effect_contract_t effect_contract =
      loom_low_invoke_effect_contract(source_op);
  const uint8_t temperature = loom_low_invoke_temperature(source_op);
  const uint8_t inline_policy = loom_low_invoke_inline_policy(source_op);
  if (effect_contract != 0) {
    build_flags |= LOOM_LOW_FUNC_CALL_BUILD_FLAG_HAS_EFFECT_CONTRACT;
  }
  if (temperature != 0) {
    build_flags |= LOOM_LOW_FUNC_CALL_BUILD_FLAG_HAS_TEMPERATURE;
  }
  if (inline_policy != 0) {
    build_flags |= LOOM_LOW_FUNC_CALL_BUILD_FLAG_HAS_INLINE_POLICY;
  }
  loom_op_t* call_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_func_call_build(
      loom_low_lower_context_builder(context), build_flags, effect_contract,
      temperature, inline_policy, callee_ref, low_operands,
      source_operands.count, result_types, source_results.count,
      loom_op_tied_results(source_op), source_op->tied_result_count,
      source_op->location, &call_op));

  const loom_value_id_t* low_results = loom_op_const_results(call_op);
  for (uint16_t i = 0; i < source_results.count; ++i) {
    loom_value_id_t result = low_results[i];
    const loom_type_t source_carrier =
        loom_low_lower_value_binding_type(context, source_results.values[i]);
    if (!loom_type_equal(result_types[i], source_carrier)) {
      IREE_RETURN_IF_ERROR(context->policy->control_operand.emit(
          context->policy->control_operand.user_data, context, source_op,
          source_results.values[i], result, source_carrier,
          plan->results ? plan->results[i] : NULL, &result));
    }
    IREE_RETURN_IF_ERROR(
        loom_low_lower_bind_value(context, source_results.values[i], result));
  }
  return iree_ok_status();
}
