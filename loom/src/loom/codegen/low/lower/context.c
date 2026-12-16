// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/lower/context.h"

#include <string.h>

#include "loom/codegen/low/diagnostics.h"
#include "loom/codegen/low/lower/control_carriers.h"
#include "loom/codegen/low/lower/realization.h"
#include "loom/codegen/low/source_memory_plan.h"
#include "loom/error/error_catalog.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/cfg/ops.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/type_registry.h"
#include "loom/target/registers.h"
#include "loom/util/fact_cfg.h"

static iree_string_view_t loom_low_lower_nonempty(
    iree_string_view_t value, iree_string_view_t placeholder) {
  return iree_string_view_is_empty(value) ? placeholder : value;
}

static iree_string_view_t loom_low_lower_symbol_name(
    const loom_module_t* module, loom_symbol_ref_t symbol_ref) {
  if (!loom_symbol_ref_is_valid(symbol_ref) || symbol_ref.module_id != 0 ||
      symbol_ref.symbol_id >= module->symbols.count) {
    return IREE_SV("<unnamed>");
  }
  const loom_symbol_t* symbol = &module->symbols.entries[symbol_ref.symbol_id];
  if (symbol->name_id < module->strings.count) {
    return loom_string_table_get(&module->strings, symbol->name_id);
  }
  return IREE_SV("<unnamed>");
}

iree_string_view_t loom_low_lower_context_function_name(
    const loom_low_lower_context_t* context) {
  if (!loom_func_like_isa(context->source_function)) {
    return IREE_SV("<module>");
  }
  return loom_low_lower_symbol_name(
      context->module, loom_func_like_callee(context->source_function));
}

static iree_string_view_t loom_low_lower_target_key(
    const loom_target_bundle_t* bundle) {
  return loom_low_lower_nonempty(bundle->name, IREE_SV("<empty>"));
}

iree_string_view_t loom_low_lower_context_target_key(
    const loom_low_lower_context_t* context) {
  return loom_low_lower_target_key(loom_low_lower_context_bundle(context));
}

static iree_string_view_t loom_low_lower_export_name(
    const loom_target_bundle_t* bundle) {
  return loom_low_lower_nonempty(bundle->export_plan->name, IREE_SV("<empty>"));
}

void loom_low_lower_context_scope_diagnostics(
    loom_low_lower_context_t* context) {
  const loom_low_lower_options_t* options = context->options;
  const loom_target_bundle_t* bundle =
      loom_target_facts_bundle(options->target_facts);
  const iree_string_view_t export_name =
      bundle != NULL && bundle->export_plan != NULL ? bundle->export_plan->name
                                                    : iree_string_view_empty();
  loom_diagnostic_export_scope_initialize(export_name, options->emitter,
                                          &context->diagnostic_scope);
  context->diagnostic_emitter =
      loom_diagnostic_export_scope_emitter(&context->diagnostic_scope);
}

iree_string_view_t loom_low_lower_context_export_name(
    const loom_low_lower_context_t* context) {
  return loom_low_lower_export_name(loom_low_lower_context_bundle(context));
}

static iree_string_view_t loom_low_lower_config_key(
    const loom_target_bundle_t* bundle) {
  return loom_low_lower_nonempty(bundle->config->name, IREE_SV("<empty>"));
}

iree_string_view_t loom_low_lower_context_config_key(
    const loom_low_lower_context_t* context) {
  return loom_low_lower_config_key(loom_low_lower_context_bundle(context));
}

bool loom_low_lower_context_diagnostic_limit_reached(
    const loom_low_lower_context_t* context) {
  return context->options->max_errors != 0 &&
         context->result->error_count >= context->options->max_errors;
}

iree_status_t loom_low_lower_emit_diagnostic(
    loom_low_lower_context_t* context,
    const loom_diagnostic_emission_t* emission) {
  if (loom_error_def_severity(emission->error) == LOOM_DIAGNOSTIC_ERROR) {
    // Successful planning closes authored-input rejection before publication.
    IREE_ASSERT(context->low_func_op == NULL);
    if (loom_low_lower_context_diagnostic_limit_reached(context)) {
      return iree_ok_status();
    }
    ++context->result->error_count;
  } else if (loom_error_def_severity(emission->error) ==
             LOOM_DIAGNOSTIC_REMARK) {
    ++context->result->remark_count;
  }
  return iree_diagnostic_emit(context->diagnostic_emitter, emission);
}

static iree_status_t loom_low_lower_emit(loom_low_lower_context_t* context,
                                         const loom_op_t* source_op,
                                         const loom_error_def_t* error,
                                         const loom_diagnostic_param_t* params,
                                         iree_host_size_t param_count) {
  loom_diagnostic_emission_t emission = {
      .op = source_op,
      .error = error,
      .params = params,
      .param_count = param_count,
  };
  return loom_low_lower_emit_diagnostic(context, &emission);
}

IREE_ATTRIBUTE_COLD IREE_ATTRIBUTE_NOINLINE iree_status_t
loom_low_lower_emit_source_type_unsupported(loom_low_lower_context_t* context,
                                            const loom_op_t* source_op,
                                            iree_string_view_t field_name,
                                            loom_type_t actual_type) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(field_name),
      loom_param_type(actual_type),
  };
  return loom_low_lower_emit_target_context_error(
      context, source_op, LOOM_ERR_TARGET_033, params, IREE_ARRAYSIZE(params));
}

iree_status_t loom_low_lower_emit_function_storage_extent_unsupported(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_storage_space_t storage_space, loom_value_id_t byte_length_value) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_storage_type_space_name(storage_space)),
      loom_param_string(
          loom_low_diagnostic_value_name(module, byte_length_value)),
  };
  return loom_low_lower_emit_target_context_error(
      context, source_op, LOOM_ERR_TARGET_080, params, IREE_ARRAYSIZE(params));
}

iree_status_t loom_low_lower_emit_function_storage_lifetime_unsupported(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t allocation_value) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_value_name(
          loom_low_lower_context_module(context), allocation_value)),
  };
  return loom_low_lower_emit_target_context_error(
      context, source_op, LOOM_ERR_TARGET_092, params, IREE_ARRAYSIZE(params));
}

iree_status_t loom_low_lower_emit_register_width_relation_unsupported(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_type_t actual_type, uint32_t result_unit_count) {
  const loom_diagnostic_param_t params[] = {
      loom_param_type(actual_type),
      loom_param_u32(loom_low_register_type_unit_count(actual_type)),
      loom_param_u32(result_unit_count),
  };
  return loom_low_lower_emit_target_context_error(
      context, source_op, LOOM_ERR_TARGET_066, params, IREE_ARRAYSIZE(params));
}

iree_status_t loom_low_lower_emit_branch_constraint(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    iree_string_view_t branch_constraint) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(branch_constraint),
  };
  return loom_low_lower_emit_target_context_error(
      context, source_op, LOOM_ERR_TARGET_034, params, IREE_ARRAYSIZE(params));
}

iree_status_t loom_low_lower_emit_branch_condition_type_unsupported(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_type_t actual_type, iree_string_view_t type_constraint) {
  const loom_diagnostic_param_t params[] = {
      loom_param_type(actual_type),
      loom_param_string(type_constraint),
  };
  return loom_low_lower_emit_target_context_error(
      context, source_op, LOOM_ERR_TARGET_035, params, IREE_ARRAYSIZE(params));
}

iree_status_t loom_low_lower_emit_source_signature_unsupported(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    iree_string_view_t reason) {
  const loom_diagnostic_param_t params[] = {loom_param_string(reason)};
  return loom_low_lower_emit_target_context_error(
      context, source_op, LOOM_ERR_TARGET_032, params, IREE_ARRAYSIZE(params));
}

iree_status_t loom_low_lower_emit_error_ref(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_error_ref_t error_ref, const loom_diagnostic_param_t* params,
    iree_host_size_t param_count) {
  const loom_error_def_t* error = loom_error_catalog_lookup_ref(
      context->options->policy->error_catalog, error_ref);
  IREE_ASSERT(error != NULL);
  return loom_low_lower_emit(context, source_op, error, params, param_count);
}

static void loom_low_lower_make_target_context_params(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_diagnostic_param_t* params) {
  const loom_target_bundle_t* bundle = loom_low_lower_context_bundle(context);
  params[0] = loom_param_string(loom_low_lower_target_key(bundle));
  params[1] = loom_param_string(loom_low_lower_export_name(bundle));
  params[2] = loom_param_string(loom_low_lower_config_key(bundle));
  params[3] = loom_param_string(loom_low_lower_context_function_name(context));
  params[4] = loom_param_string(loom_op_name(context->module, source_op));
}

iree_status_t loom_low_lower_emit_target_context_error(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_error_def_t* error, const loom_diagnostic_param_t* extra_params,
    iree_host_size_t extra_param_count) {
  IREE_ASSERT_LE(extra_param_count, 4);
  loom_diagnostic_param_t params[LOOM_LOW_LOWER_TARGET_CONTEXT_PARAM_COUNT + 4];
  loom_low_lower_make_target_context_params(context, source_op, params);
  for (iree_host_size_t i = 0; i < extra_param_count; ++i) {
    params[LOOM_LOW_LOWER_TARGET_CONTEXT_PARAM_COUNT + i] = extra_params[i];
  }
  return loom_low_lower_emit(
      context, source_op, error, params,
      LOOM_LOW_LOWER_TARGET_CONTEXT_PARAM_COUNT + extra_param_count);
}

iree_status_t loom_low_lower_emit_no_target_contract(
    loom_low_lower_context_t* context, const loom_op_t* source_op) {
  return loom_low_lower_emit_target_context_error(
      context, source_op, LOOM_ERR_TARGET_001, /*extra_params=*/NULL,
      /*extra_param_count=*/0);
}

loom_module_t* loom_low_lower_context_module(
    loom_low_lower_context_t* context) {
  return context->module;
}

loom_builder_t* loom_low_lower_context_builder(
    loom_low_lower_context_t* context) {
  return &context->builder;
}

loom_func_like_t loom_low_lower_context_source_function(
    const loom_low_lower_context_t* context) {
  return context->source_function;
}

iree_status_t loom_low_lower_context_argument_access(
    loom_low_lower_context_t* context, uint16_t argument_index,
    loom_argument_access_t* out_access) {
  const iree_const_byte_span_t flags =
      loom_func_like_signature_flags(context->source_function);
  *out_access = flags.data_length
                    ? loom_signature_flags_access(flags.data[argument_index])
                    : LOOM_ARGUMENT_ACCESS_UNSPECIFIED;
  if (*out_access != LOOM_ARGUMENT_ACCESS_UNSPECIFIED ||
      !loom_func_like_body(context->source_function)) {
    return iree_ok_status();
  }
  if (context->function_analysis.storage_access_function == NULL) {
    IREE_RETURN_IF_ERROR(loom_storage_access_require_function(
        context->storage_access, context->source_function,
        loom_local_value_domain_is_acquired(&context->lowering->value_domain)
            ? &context->lowering->value_domain
            : NULL,
        &context->function_analysis.storage_access_function));
  }
  const loom_storage_reference_t* reference =
      context->function_analysis.storage_access_function
          ->arguments[argument_index];
  if (reference != NULL &&
      !iree_any_bit_set(reference->effects, LOOM_STORAGE_ACCESS_ESCAPE |
                                                LOOM_STORAGE_ACCESS_ASYNC)) {
    const uint8_t access = reference->effects & (LOOM_STORAGE_ACCESS_READ |
                                                 LOOM_STORAGE_ACCESS_WRITE);
    *out_access =
        access == LOOM_STORAGE_ACCESS_READ    ? LOOM_ARGUMENT_ACCESS_READ
        : access == LOOM_STORAGE_ACCESS_WRITE ? LOOM_ARGUMENT_ACCESS_WRITE
        : access == (LOOM_STORAGE_ACCESS_READ | LOOM_STORAGE_ACCESS_WRITE)
            ? LOOM_ARGUMENT_ACCESS_READ_WRITE
            : LOOM_ARGUMENT_ACCESS_NONE;
  }
  return iree_ok_status();
}

bool loom_low_lower_context_source_has_direct_callers(
    const loom_low_lower_context_t* context) {
  return context->options != NULL &&
         context->options->source_has_direct_callers;
}

bool loom_low_lower_context_source_is_retained(
    const loom_low_lower_context_t* context) {
  const loom_symbol_ref_t source_ref =
      loom_func_like_callee(context->source_function);
  return loom_symbol_ref_is_valid(source_ref) && source_ref.module_id == 0 &&
         source_ref.symbol_id < context->module->symbols.count &&
         iree_any_bit_set(
             context->module->symbols.entries[source_ref.symbol_id].flags,
             LOOM_SYMBOL_FLAG_RETAIN);
}

uint8_t loom_low_lower_context_read_visibility_scope(
    const loom_low_lower_context_t* context) {
  return context->lowering->source_plan.read_visibility_scope;
}

uint16_t loom_low_lower_source_memory_root_argument_index(
    const loom_low_lower_context_t* context,
    const loom_low_source_memory_access_plan_t* source_plan) {
  if (context == NULL || source_plan == NULL ||
      source_plan->byte_origin_value_id == LOOM_VALUE_ID_INVALID ||
      source_plan->byte_origin_value_id >= context->module->values.count ||
      !loom_func_like_isa(context->source_function)) {
    return UINT16_MAX;
  }
  loom_region_t* body = loom_func_like_body(context->source_function);
  if (body == NULL || body->block_count == 0) {
    return UINT16_MAX;
  }
  const loom_value_t* root_value =
      loom_module_value(context->module, source_plan->byte_origin_value_id);
  if (!loom_value_is_block_arg(root_value) ||
      loom_value_def_block(root_value) != loom_region_const_entry_block(body)) {
    return UINT16_MAX;
  }
  return loom_value_def_index(root_value);
}

const loom_low_lower_abi_argument_t* loom_low_lower_context_argument_map(
    const loom_low_lower_context_t* context, uint16_t* out_argument_count) {
  IREE_ASSERT_ARGUMENT(out_argument_count);
  *out_argument_count = context->lowering->boundary.argument_map_count;
  return context->lowering->boundary.argument_map;
}

loom_local_value_domain_t* loom_low_lower_context_value_domain(
    loom_low_lower_context_t* context) {
  return &context->lowering->value_domain;
}

loom_op_t* loom_low_lower_context_low_function(
    const loom_low_lower_context_t* context) {
  return context->low_func_op;
}

uint32_t loom_low_lower_context_error_count(
    const loom_low_lower_context_t* context) {
  return context->result->error_count;
}

loom_target_low_legality_diagnostic_flags_t
loom_low_lower_context_diagnostic_flags(
    const loom_low_lower_context_t* context) {
  return context->options->legality_diagnostic_flags;
}

bool loom_low_lower_context_wants_report_rows(
    const loom_low_lower_context_t* context) {
  return !iree_allocator_is_null(context->options->report_allocator);
}

const loom_target_bundle_t* loom_low_lower_context_bundle(
    const loom_low_lower_context_t* context) {
  return loom_target_facts_bundle(context->options->target_facts);
}

const loom_target_facts_t* loom_low_lower_context_target_facts(
    const loom_low_lower_context_t* context) {
  return context->options->target_facts;
}

const loom_target_workgroup_size_t* loom_low_lower_context_workgroup_size(
    const loom_low_lower_context_t* context) {
  if (iree_any_bit_set(context->result->static_launch_config_flags,
                       LOOM_LOW_LOWER_STATIC_LAUNCH_CONFIG_WORKGROUP_SIZE)) {
    return &context->result->static_workgroup_size;
  }
  const loom_target_bundle_t* bundle = loom_low_lower_context_bundle(context);
  if (bundle->export_plan->abi_kind != LOOM_TARGET_ABI_HAL_KERNEL) {
    return NULL;
  }
  const loom_target_workgroup_size_t* size =
      &bundle->export_plan->hal_kernel.required_workgroup_size;
  return size->x || size->y || size->z ? size : NULL;
}

const loom_target_workgroup_cluster_size_t*
loom_low_lower_context_workgroup_cluster_size(
    const loom_low_lower_context_t* context) {
  return iree_any_bit_set(
             context->result->static_launch_config_flags,
             LOOM_LOW_LOWER_STATIC_LAUNCH_CONFIG_WORKGROUP_CLUSTER_SIZE)
             ? &context->result->static_workgroup_cluster_size
             : NULL;
}

const loom_low_descriptor_set_t* loom_low_lower_context_descriptor_set(
    const loom_low_lower_context_t* context) {
  return context->descriptor_set;
}

const loom_low_schedule_model_t* loom_low_lower_context_schedule_model(
    const loom_low_lower_context_t* context) {
  return context->schedule_model;
}

const loom_value_fact_table_t* loom_low_lower_context_fact_table(
    const loom_low_lower_context_t* context) {
  IREE_ASSERT(context->low_func_op == NULL);
  return context->fact_table;
}

const loom_value_fact_cfg_region_t* loom_low_lower_context_cfg(
    const loom_low_lower_context_t* context) {
  IREE_ASSERT(context->low_func_op == NULL);
  return loom_value_fact_table_lookup_cfg_region(
      context->fact_table, loom_func_like_body(context->source_function));
}

static iree_status_t loom_low_lower_context_acquire_value_domain(
    loom_low_lower_context_t* context) {
  if (loom_local_value_domain_is_acquired(&context->lowering->value_domain)) {
    return iree_ok_status();
  }
  return loom_local_value_domain_acquire_for_region_tree(
      context->module, loom_func_like_body(context->source_function),
      &context->analysis_arena, &context->lowering->value_domain);
}

iree_status_t loom_low_lower_context_condition_query(
    loom_low_lower_context_t* context, loom_condition_query_t** out_query) {
  IREE_ASSERT(context->low_func_op == NULL);
  if (context->condition_query.module == NULL) {
    IREE_RETURN_IF_ERROR(loom_low_lower_context_acquire_value_domain(context));
    loom_condition_query_initialize(
        context->module, &context->lowering->value_domain,
        &context->analysis_arena, &context->condition_query);
  }
  *out_query = &context->condition_query;
  return iree_ok_status();
}

loom_symbolic_expr_context_t* loom_low_lower_context_symbolic_expr_context(
    loom_low_lower_context_t* context) {
  IREE_ASSERT(context->low_func_op == NULL);
  loom_low_lower_function_analysis_t* analysis = &context->function_analysis;
  if (analysis->phase < LOOM_LOW_LOWER_FUNCTION_ANALYSIS_EXPRESSIONS) {
    loom_symbolic_expr_context_initialize(
        loom_low_lower_context_module(context),
        loom_local_value_domain_is_acquired(&context->lowering->value_domain)
            ? &context->lowering->value_domain
            : NULL,
        loom_low_lower_context_fact_table(context), &context->analysis_arena,
        &analysis->expression_context);
    analysis->expression_context.value_identities = &analysis->value_identities;
    analysis->phase = LOOM_LOW_LOWER_FUNCTION_ANALYSIS_EXPRESSIONS;
  }
  return &analysis->expression_context;
}

loom_sanitizer_reporting_mode_t loom_low_lower_context_sanitizer_reporting_mode(
    const loom_low_lower_context_t* context) {
  return context->options->sanitizer_reporting_mode;
}

iree_status_t loom_low_lower_context_view_regions(
    loom_low_lower_context_t* context,
    const loom_view_region_table_t** out_view_regions) {
  IREE_ASSERT(context->low_func_op == NULL);
  *out_view_regions = NULL;
  loom_low_lower_function_analysis_t* analysis = &context->function_analysis;
  if (analysis->phase < LOOM_LOW_LOWER_FUNCTION_ANALYSIS_VIEW_REGIONS) {
    IREE_RETURN_IF_ERROR(loom_low_lower_context_acquire_value_domain(context));
    loom_symbolic_expr_context_t* expression_context =
        loom_low_lower_context_symbolic_expr_context(context);
    IREE_RETURN_IF_ERROR(loom_view_region_table_initialize(
        &context->lowering->value_domain, expression_context,
        &analysis->view_regions));
    IREE_RETURN_IF_ERROR(
        loom_view_region_table_analyze(&analysis->view_regions));
    analysis->phase = LOOM_LOW_LOWER_FUNCTION_ANALYSIS_VIEW_REGIONS;
  }
  *out_view_regions = &analysis->view_regions;
  return iree_ok_status();
}

iree_status_t loom_low_lower_context_storage_interference(
    loom_low_lower_context_t* context,
    loom_storage_interference_t** out_interference) {
  IREE_ASSERT(context->low_func_op == NULL);
  loom_low_lower_function_analysis_t* analysis = &context->function_analysis;
  if (!analysis->storage_interference) {
    IREE_RETURN_IF_ERROR(loom_storage_interference_analyze_function(
        context->module, context->fact_table, &context->lowering->value_domain,
        context->source_function, context->storage_access,
        &context->analysis_arena, &analysis->storage_interference));
  }
  *out_interference = analysis->storage_interference;
  return iree_ok_status();
}

iree_host_size_t loom_low_lower_context_selected_plan_count(
    const loom_low_lower_context_t* context) {
  return context->lowering->source_plan.selected_plan_count;
}

loom_low_lower_selected_plan_view_t loom_low_lower_context_selected_plan_view(
    const loom_low_lower_context_t* context, iree_host_size_t index) {
  IREE_ASSERT_LT(index, context->lowering->source_plan.selected_plan_count);
  const loom_low_lower_selected_plan_t* selected_plan =
      &context->lowering->source_plan.selected_plans[index];
  return (loom_low_lower_selected_plan_view_t){
      .source_op = selected_plan->source_op,
      .plan = selected_plan->kind == LOOM_LOW_LOWER_SELECTED_PLAN_CALLBACK ||
                      selected_plan->kind ==
                          LOOM_LOW_LOWER_SELECTED_PLAN_DESCRIPTOR_MATRIX
                  ? loom_low_lower_selected_plan_target(selected_plan)
                  : loom_low_lower_plan_empty(),
      .elided = iree_any_bit_set(selected_plan->flags,
                                 LOOM_LOW_LOWER_SELECTED_PLAN_ELIDED |
                                     LOOM_LOW_LOWER_SELECTED_PLAN_CLAIMED),
  };
}

iree_arena_allocator_t* loom_low_lower_context_function_arena(
    loom_low_lower_context_t* context) {
  return context->function_arena;
}

iree_arena_allocator_t* loom_low_lower_context_emission_arena(
    loom_low_lower_context_t* context) {
  IREE_ASSERT(context->emission_arena_active,
              "emission storage requested outside low-IR construction");
  return &context->emission_arena;
}

void loom_low_lower_emission_scope_begin(loom_low_lower_context_t* context) {
  context->emission_checkpoint =
      iree_arena_checkpoint_save(&context->emission_arena);
  context->emission_arena_active = true;
}

void loom_low_lower_emission_scope_end(loom_low_lower_context_t* context) {
  context->emission_arena_active = false;
  iree_arena_checkpoint_restore(&context->emission_checkpoint);
}

loom_low_lower_module_state_t* loom_low_lower_context_module_state(
    loom_low_lower_context_t* context) {
  return context->module_state;
}

const loom_low_lower_component_functions_t*
loom_low_lower_context_component_functions(loom_low_lower_context_t* context) {
  return context->options->component_functions;
}

iree_status_t loom_low_lower_allocate_function_array(
    loom_low_lower_context_t* context, iree_host_size_t count,
    iree_host_size_t element_size, void** out_ptr) {
  *out_ptr = NULL;
  if (count == 0) {
    return iree_ok_status();
  }
  return iree_arena_allocate_array(context->function_arena, count, element_size,
                                   out_ptr);
}

iree_status_t loom_low_lower_allocate_planning_array(
    loom_low_lower_context_t* context, iree_host_size_t count,
    iree_host_size_t element_size, void** out_ptr) {
  *out_ptr = NULL;
  if (count == 0) {
    return iree_ok_status();
  }
  IREE_ASSERT(context->planning_arena_active,
              "planning storage requested outside source-op selection");
  return iree_arena_allocate_array(&context->planning_arena, count,
                                   element_size, out_ptr);
}

iree_status_t loom_low_lower_allocate_emission_array(
    loom_low_lower_context_t* context, iree_host_size_t count,
    iree_host_size_t element_size, void** out_ptr) {
  *out_ptr = NULL;
  if (count == 0) {
    return iree_ok_status();
  }
  IREE_ASSERT(context->emission_arena_active,
              "emission storage requested outside low-IR construction");
  return iree_arena_allocate_array(&context->emission_arena, count,
                                   element_size, out_ptr);
}

iree_status_t loom_low_lower_allocate_plan_data(
    loom_low_lower_context_t* context, iree_host_size_t data_length,
    void** out_data) {
  IREE_ASSERT_GT(data_length, 0);
  *out_data = NULL;
  return loom_low_lower_allocate_function_array(context, 1, data_length,
                                                out_data);
}

iree_status_t loom_low_lower_get_or_allocate_target_state(
    loom_low_lower_context_t* context, const void* key,
    iree_host_size_t data_length, void** out_data) {
  IREE_ASSERT(key != NULL);
  IREE_ASSERT_GT(data_length, 0);
  *out_data = NULL;
  for (iree_host_size_t i = 0; i < context->lowering->target_state_record_count;
       ++i) {
    loom_low_lower_target_state_record_t* record =
        &context->lowering->target_state_records[i];
    if (record->key != key) {
      continue;
    }
    IREE_ASSERT_EQ(record->data_length, data_length);
    *out_data = record->data;
    return iree_ok_status();
  }

  if (context->lowering->target_state_record_count ==
      context->lowering->target_state_record_capacity) {
    iree_host_size_t minimum_capacity = 0;
    if (!iree_host_size_checked_add(
            context->lowering->target_state_record_count, 1,
            &minimum_capacity)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE, "capacity overflow");
    }
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        context->function_arena, context->lowering->target_state_record_count,
        minimum_capacity, sizeof(*context->lowering->target_state_records),
        &context->lowering->target_state_record_capacity,
        (void**)&context->lowering->target_state_records));
  }

  void* data = NULL;
  IREE_RETURN_IF_ERROR(
      loom_low_lower_allocate_function_array(context, 1, data_length, &data));
  memset(data, 0, data_length);
  const iree_host_size_t record_index =
      context->lowering->target_state_record_count++;
  loom_low_lower_target_state_record_t* record =
      &context->lowering->target_state_records[record_index];
  *record = (loom_low_lower_target_state_record_t){
      .key = key,
      .data_length = data_length,
      .data = data,
  };
  *out_data = data;
  return iree_ok_status();
}

const void* loom_low_lower_lookup_target_state(
    const loom_low_lower_context_t* context, const void* key,
    iree_host_size_t data_length) {
  IREE_ASSERT(key != NULL);
  IREE_ASSERT_GT(data_length, 0);
  for (iree_host_size_t i = 0; i < context->lowering->target_state_record_count;
       ++i) {
    const loom_low_lower_target_state_record_t* record =
        &context->lowering->target_state_records[i];
    if (record->key != key) {
      continue;
    }
    IREE_ASSERT_EQ(record->data_length, data_length);
    return record->data;
  }
  return NULL;
}

iree_status_t loom_low_lower_get_or_allocate_module_target_state(
    loom_low_lower_context_t* context, const void* key,
    iree_host_size_t data_length, void** out_data) {
  return loom_low_lower_module_state_get_or_allocate(context->module_state, key,
                                                     data_length, out_data);
}

static loom_region_t* loom_low_lower_context_low_body(
    const loom_low_lower_context_t* context) {
  if (loom_low_func_def_isa(context->low_func_op)) {
    return loom_low_func_def_body(context->low_func_op);
  }
  if (loom_low_kernel_def_isa(context->low_func_op)) {
    return loom_low_kernel_def_body(context->low_func_op);
  }
  return NULL;
}

iree_status_t loom_low_lower_interpose_entry_block(
    loom_low_lower_context_t* context, const loom_type_t* target_arg_types,
    uint16_t target_arg_count,
    loom_low_lower_entry_interposition_t* out_interposition) {
  IREE_ASSERT(target_arg_count == 0 || target_arg_types != NULL);
  IREE_ASSERT(out_interposition != NULL);
  *out_interposition = (loom_low_lower_entry_interposition_t){0};

  loom_region_t* low_body = loom_low_lower_context_low_body(context);
  IREE_ASSERT(low_body != NULL);
  loom_block_t* setup_block = loom_region_entry_block(low_body);
  if (context->builder.ip.block != setup_block ||
      context->builder.ip.before_op != NULL) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "source-to-low entry interposition requires the end of the physical "
        "entry block");
  }
  if (context->block_map == NULL || context->block_map[0] != setup_block) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "source-to-low entry block has already been interposed");
  }

  loom_block_t* body_block = NULL;
  IREE_RETURN_IF_ERROR(loom_region_insert_block(
      context->module, low_body, (uint16_t)(setup_block->region_index + 1),
      &body_block));
  body_block->label_id = setup_block->label_id;
  setup_block->label_id = LOOM_STRING_ID_INVALID;

  const uint16_t forwarded_arg_count = setup_block->arg_count;
  loom_value_id_t* forwarded_args = NULL;
  if (forwarded_arg_count != 0) {
    IREE_RETURN_IF_ERROR(loom_low_lower_allocate_emission_array(
        context, forwarded_arg_count, sizeof(*forwarded_args),
        (void**)&forwarded_args));
  }
  for (uint16_t i = 0; i < forwarded_arg_count; ++i) {
    const loom_value_id_t setup_arg = loom_block_arg_id(setup_block, i);
    forwarded_args[i] = setup_arg;
    loom_value_id_t body_arg = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_builder_define_block_arg(
        &context->builder, body_block,
        loom_module_value_type(context->module, setup_arg), &body_arg));
    IREE_RETURN_IF_ERROR(
        loom_module_copy_value_name(context->module, setup_arg, body_arg));
  }

  loom_value_id_t* target_args = NULL;
  if (target_arg_count != 0) {
    IREE_RETURN_IF_ERROR(loom_low_lower_allocate_emission_array(
        context, target_arg_count, sizeof(*target_args), (void**)&target_args));
  }
  for (uint16_t i = 0; i < target_arg_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_builder_define_block_arg(
        &context->builder, body_block, target_arg_types[i], &target_args[i]));
  }

  loom_region_t* source_body = loom_func_like_body(context->source_function);
  IREE_ASSERT(source_body != NULL);
  loom_block_t* source_entry_block = loom_region_entry_block(source_body);
  uint16_t source_argument_count = 0;
  const loom_value_id_t* source_arguments =
      loom_func_like_arg_ids(context->source_function, &source_argument_count);
  IREE_ASSERT_EQ(source_entry_block->arg_count, source_argument_count);
  uint16_t direct_argument_index = 0;
  for (uint16_t i = 0; i < source_argument_count; ++i) {
    if (context->lowering->boundary.argument_map[i].kind !=
        LOOM_LOW_LOWER_ABI_ARGUMENT_DIRECT) {
      continue;
    }
    IREE_ASSERT_LT(direct_argument_index, forwarded_arg_count);
    if (loom_type_kind(context->lowering->boundary.argument_map[i].body_type) ==
        LOOM_TYPE_NONE) {
      IREE_RETURN_IF_ERROR(loom_low_lower_replace_value_binding(
          context, source_arguments[i],
          loom_block_arg_id(body_block, direct_argument_index)));
    }
    ++direct_argument_index;
  }
  IREE_ASSERT_EQ(direct_argument_index, forwarded_arg_count);

  context->block_map[0] = body_block;
  *out_interposition = (loom_low_lower_entry_interposition_t){
      .setup_block = setup_block,
      .body_block = body_block,
      .forwarded_args = forwarded_args,
      .forwarded_arg_count = forwarded_arg_count,
      .target_args = target_args,
      .target_arg_count = target_arg_count,
  };
  return iree_ok_status();
}

static uint16_t loom_low_lower_source_block_index(
    loom_low_lower_context_t* context, const loom_block_t* source_block) {
  loom_region_t* source_body = loom_func_like_body(context->source_function);
  uint16_t source_index = 0;
  IREE_ASSERT(source_body != NULL);
  const bool found_source_index =
      loom_region_try_block_index(source_body, source_block, &source_index);
  IREE_ASSERT(found_source_index);
  (void)found_source_index;
  return source_index;
}

loom_block_t* loom_low_lower_lookup_successor_dest(
    const loom_low_lower_context_t* context, const loom_op_t* source_terminator,
    uint8_t successor_index) {
  return loom_low_lower_control_block(
      context, loom_low_lower_control_successor(context, source_terminator,
                                                successor_index));
}

bool loom_low_lower_source_op_is_callable_exit(
    const loom_low_lower_context_t* context, const loom_op_t* source_op) {
  if (source_op == NULL ||
      source_op->kind != context->lowering->source_callable_exit_kind ||
      source_op->parent_block == NULL) {
    return false;
  }
  if (source_op->parent_block->parent_region ==
      loom_func_like_body(context->source_function)) {
    return true;
  }
  return source_op->parent_op != NULL &&
         source_op->parent_op->kind == LOOM_OP_FUNC_EXIT;
}

iree_status_t loom_low_lower_materialize_structural_operand(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    iree_host_size_t operand_index, loom_value_id_t source_value_id,
    loom_type_t required_low_type, loom_value_id_t* inout_low_value_id) {
  if (context->policy->materialize_structural_operand.fn == NULL) {
    return iree_ok_status();
  }

  loom_value_id_t materialized_low_value_id = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(context->policy->materialize_structural_operand.fn(
      context->policy->materialize_structural_operand.user_data, context,
      source_op, operand_index, source_value_id, *inout_low_value_id,
      required_low_type, &materialized_low_value_id));
  if (materialized_low_value_id == *inout_low_value_id) {
    return iree_ok_status();
  }

  const loom_type_t materialized_type =
      loom_module_value_type(context->module, materialized_low_value_id);
  IREE_ASSERT(loom_type_equal(materialized_type, required_low_type),
              "lowering policy materialized a structural operand with the "
              "wrong type");
  *inout_low_value_id = materialized_low_value_id;
  return iree_ok_status();
}

iree_status_t loom_low_lower_remap_successor_args(
    loom_low_lower_context_t* context, const loom_op_t* source_terminator,
    loom_block_t* low_dest, const loom_value_id_t* source_args,
    uint16_t source_arg_count, loom_value_slice_t* out_low_args) {
  *out_low_args = (loom_value_slice_t){0};
  const uint16_t supplemental_count =
      loom_low_lower_realization_edge_count(context, source_terminator);
  const loom_low_lower_block_ref_t destination =
      loom_low_lower_control_successor(context, source_terminator, 0);
  const loom_low_lower_control_carrier_slice_t carriers =
      loom_low_lower_control_block_carriers(context, destination);
  const uint32_t low_arg_count_wide =
      (uint32_t)source_arg_count + supplemental_count + carriers.count;
  IREE_ASSERT_LE(low_arg_count_wide, UINT16_MAX);
  const uint16_t low_arg_count = (uint16_t)low_arg_count_wide;
  IREE_ASSERT_EQ(low_arg_count, low_dest->arg_count);
  if (low_arg_count == 0) {
    return iree_ok_status();
  }

  loom_value_id_t* low_args = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_allocate_emission_array(
      context, low_arg_count, sizeof(*low_args), (void**)&low_args));
  for (uint16_t i = 0; i < source_arg_count; ++i) {
    low_args[i] = loom_low_lower_lookup_value(context, source_args[i]);

    const loom_type_t required_type =
        loom_block_arg_type(context->module, low_dest, i);
    IREE_RETURN_IF_ERROR(loom_low_lower_control_materialize_operand(
        context, source_terminator, i, required_type, &low_args[i]));
    IREE_RETURN_IF_ERROR(loom_low_lower_materialize_structural_operand(
        context, source_terminator, i, source_args[i], required_type,
        &low_args[i]));
  }
  if (supplemental_count != 0) {
    loom_low_lower_realization_edge_values(context, source_terminator,
                                           low_args + source_arg_count);
  }
  for (uint16_t i = 0; i < carriers.count; ++i) {
    low_args[source_arg_count + supplemental_count + i] =
        loom_low_lower_lookup_value(context, carriers.values[i]);
  }
  *out_low_args =
      (loom_value_slice_t){.values = low_args, .count = low_arg_count};
  return iree_ok_status();
}

iree_status_t loom_low_lower_lookup_block(loom_low_lower_context_t* context,
                                          const loom_block_t* source_block,
                                          loom_block_t** out_low_block) {
  *out_low_block = NULL;
  const uint16_t source_index =
      loom_low_lower_source_block_index(context, source_block);
  IREE_ASSERT(context->block_map[source_index] != NULL);
  *out_low_block = context->block_map[source_index];
  return iree_ok_status();
}

iree_status_t loom_low_lower_make_register_type(
    loom_low_lower_context_t* context, uint16_t reg_class_id,
    uint32_t unit_count, loom_type_t* out_type) {
  return loom_low_build_register_type(context->descriptor_set, reg_class_id,
                                      unit_count, out_type);
}

iree_status_t loom_low_lower_make_typed_register_type(
    loom_low_lower_context_t* context, uint16_t reg_class_id,
    uint32_t unit_count, loom_type_t value_type, loom_type_t* out_type) {
  return loom_low_build_typed_register_type(
      loom_low_lower_context_module(context), context->descriptor_set,
      reg_class_id, unit_count, value_type, out_type);
}

iree_status_t loom_low_lower_emit_resolved_descriptor_op(
    loom_low_lower_context_t* context,
    const loom_low_lower_resolved_descriptor_t* descriptor,
    const loom_value_id_t* operands, iree_host_size_t operand_count,
    loom_named_attr_slice_t attrs, const loom_type_t* result_types,
    iree_host_size_t result_count, const loom_tied_result_t* tied_results,
    iree_host_size_t tied_result_count, loom_location_id_t location,
    loom_op_t** out_op) {
  return loom_low_build_resolved_descriptor_op(
      &context->builder, context->descriptor_set, descriptor->descriptor,
      /*access_flags=*/0, operands, operand_count, attrs, result_types,
      result_count, tied_results, tied_result_count, location, out_op);
}

iree_status_t loom_low_lower_emit_resolved_descriptor_const(
    loom_low_lower_context_t* context,
    const loom_low_lower_resolved_descriptor_t* descriptor,
    loom_named_attr_slice_t attrs, loom_type_t result_type,
    loom_location_id_t location, loom_op_t** out_op) {
  return loom_low_build_resolved_descriptor_const(
      &context->builder, context->descriptor_set, descriptor->descriptor, attrs,
      result_type, location, out_op);
}

iree_status_t loom_low_lower_map_type(loom_low_lower_context_t* context,
                                      const loom_op_t* source_op,
                                      loom_type_t source_type,
                                      loom_type_t* out_low_type) {
  *out_low_type = loom_type_none();
  IREE_RETURN_IF_ERROR(
      context->policy->map_type.fn(context->policy->map_type.user_data, context,
                                   source_op, source_type, out_low_type));
  if (loom_type_kind(*out_low_type) == LOOM_TYPE_NONE) {
    return loom_low_lower_emit_source_type_unsupported(
        context, source_op, IREE_SV("source"), source_type);
  }
  return iree_ok_status();
}

iree_status_t loom_low_lower_query_value(loom_low_lower_context_t* context,
                                         const loom_op_t* source_op,
                                         loom_value_id_t source_value_id,
                                         loom_type_t* out_low_type) {
  *out_low_type = loom_type_none();
  IREE_ASSERT_LT(source_value_id, context->module->values.count);
  const loom_type_t source_type =
      loom_module_value_type(context->module, source_value_id);
  if (context->policy->map_value.fn == NULL) {
    return context->policy->map_type.fn(context->policy->map_type.user_data,
                                        context, source_op, source_type,
                                        out_low_type);
  }
  return context->policy->map_value.fn(context->policy->map_value.user_data,
                                       context, source_op, source_value_id,
                                       source_type, out_low_type);
}

iree_status_t loom_low_lower_map_value(loom_low_lower_context_t* context,
                                       const loom_op_t* source_op,
                                       loom_value_id_t source_value_id,
                                       loom_type_t* out_low_type) {
  IREE_RETURN_IF_ERROR(loom_low_lower_query_value(
      context, source_op, source_value_id, out_low_type));
  if (loom_type_kind(*out_low_type) == LOOM_TYPE_NONE) {
    return loom_low_lower_emit_source_type_unsupported(
        context, source_op, IREE_SV("source"),
        loom_module_value_type(context->module, source_value_id));
  }
  return iree_ok_status();
}

iree_status_t loom_low_lower_copy_value_name(loom_low_lower_context_t* context,
                                             loom_value_id_t source_value_id,
                                             loom_value_id_t low_value_id) {
  return loom_module_overwrite_value_name(context->module, source_value_id,
                                          low_value_id);
}
