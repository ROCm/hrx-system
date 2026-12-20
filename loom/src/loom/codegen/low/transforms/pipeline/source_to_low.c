// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/transforms/pipeline/source_to_low.h"

#include <string.h>

#include "loom/analysis/storage_access.h"
#include "loom/codegen/low/launch_config_program.h"
#include "loom/codegen/low/lower/function_boundary.h"
#include "loom/codegen/low/lower/representation_projection.h"
#include "loom/codegen/low/lower/source_selection.h"
#include "loom/codegen/low/lower/source_signature_projection.h"
#include "loom/codegen/low/pipeline/pass_environment.h"
#include "loom/codegen/low/transforms/pipeline/component_functions.h"
#include "loom/codegen/low/transforms/pipeline/source_invocation_facts.h"
#include "loom/codegen/low/transforms/pipeline/source_scf_projection.h"
#include "loom/ops/low/ops.h"
#include "loom/pass/options.h"
#include "loom/pass/pipeline.h"
#include "loom/pass/registry.h"
#include "loom/pass/value_facts.h"
#include "loom/sanitizer/options.h"
#include "loom/target/low_legality.h"
#include "loom/target/pass_environment.h"
#include "loom/target/reporting/low.h"
#include "loom/transforms/func/errors.h"

static const loom_pass_info_t loom_project_errors_info = {
    .name = IREE_SVL("project-errors"),
    .description = IREE_SVL("Keep direct error carriers or project codes."),
    .kind = LOOM_PASS_MODULE,
};

const loom_pass_info_t* loom_project_errors_pass_info(void) {
  return &loom_project_errors_info;
}

iree_status_t loom_project_errors_run(loom_pass_t* pass,
                                      loom_module_t* module) {
  if (!module->may_have_ordered_regions && !module->may_have_throws &&
      !loom_module_contains_error_type(module)) {
    return iree_ok_status();
  }
  // A declaration with no concrete version has no target ABI to project.
  // Select only code-based versions so direct targets need no rewrite or
  // symbol table allocation.
  const loom_function_version_list_t* versions =
      loom_target_pass_capability_function_versions(
          loom_target_pass_capability_from_pass(pass));
  const loom_low_pass_capability_t* low =
      loom_low_pass_capability_from_pass(pass);
  bool* selected = NULL;
  for (iree_host_size_t i = 0; i < versions->count; ++i) {
    const loom_function_version_t* version = versions->values[i];
    if (loom_low_pass_capability_source_type_supported(
            low, loom_target_function_version_target_facts(version), module,
            loom_type_error())) {
      continue;
    }
    if (!selected) {
      const iree_host_size_t size = module->symbols.count * sizeof(*selected);
      IREE_RETURN_IF_ERROR(
          iree_arena_allocate(pass->arena, size, (void**)&selected));
      memset(selected, 0, size);
    }
    selected[loom_func_like_callee(version->function).symbol_id] = true;
  }
  return selected ? loom_project_error_values(pass, module, selected)
                  : iree_ok_status();
}

typedef struct loom_low_source_to_low_pass_state_t {
  // Control-flow shape expected by source-to-low.
  loom_low_control_flow_lowering_t control_flow_lowering;
  // True when control-flow was explicitly provided.
  bool has_control_flow_option;
  // Maximum number of lowering diagnostics emitted before stopping.
  uint32_t max_errors;
  // True when max_errors was explicitly provided.
  bool has_max_errors_option;
  // Target-low legality diagnostics to emit while matching lowering rules.
  loom_target_low_legality_diagnostic_flags_t legality_diagnostic_flags;
  // True when diagnostics was explicitly provided.
  bool has_diagnostics_option;
  // Sanitizer assertion failure reporting behavior.
  loom_sanitizer_reporting_mode_t sanitizer_reporting_mode;
  // True when sanitizer-reporting was explicitly provided.
  bool has_sanitizer_reporting_option;
} loom_low_source_to_low_pass_state_t;

typedef struct loom_low_source_to_low_parse_context_t {
  // Mutable pass state being populated.
  loom_low_source_to_low_pass_state_t* state;
} loom_low_source_to_low_parse_context_t;

typedef struct loom_low_source_declaration_plan_t {
  // Source selection whose concrete version is updated after publication.
  const loom_low_source_selection_t* selection;
  // Validated declaration boundary, owned by the module planning arena.
  const loom_low_lower_declaration_plan_t* declaration;
} loom_low_source_declaration_plan_t;

typedef struct loom_low_source_function_plan_t {
  // Selection whose version handle is updated only after emission succeeds.
  const loom_low_source_selection_t* selection;
  // Retained function decisions independent of construction analysis.
  loom_low_lower_function_plan_t* function;
  // Planning diagnostics/report rows, followed by actual execution output.
  loom_low_lower_result_t result;
} loom_low_source_function_plan_t;

typedef struct loom_low_source_function_plan_order_t {
  // Function plans retained in source selection order for emission.
  loom_low_source_function_plan_t* plans;
  // Pointers into plans ordered with callees before callers for planning, or
  // NULL when calls have no dependencies on source function plans.
  loom_low_source_function_plan_t** planning_order;
  // Number of entries in plans and planning_order.
  iree_host_size_t count;
} loom_low_source_function_plan_order_t;

// Builds source-order and stable callee-first views over selected functions.
// The retained graph already owns dependency order. Project its components
// onto selected source plans without traversing edges again; native and
// unselected definitions need no source plan. Emission retains source order.
static iree_status_t loom_low_source_function_plan_order_build(
    const loom_low_source_selection_list_t* selections,
    iree_host_size_t function_count, const loom_call_graph_t* call_graph,
    iree_arena_allocator_t* arena,
    loom_low_source_function_plan_order_t* out_order) {
  *out_order = (loom_low_source_function_plan_order_t){0};
  if (function_count == 0) {
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, function_count,
                                                 sizeof(*out_order->plans),
                                                 (void**)&out_order->plans));
  for (iree_host_size_t i = 0; i < selections->count; ++i) {
    const loom_low_source_selection_t* selection = &selections->values[i];
    if (selection->kind != LOOM_LOW_SOURCE_SELECTION_FUNCTION) {
      continue;
    }
    out_order->plans[out_order->count++] =
        (loom_low_source_function_plan_t){.selection = selection};
  }
  IREE_ASSERT_EQ(out_order->count, function_count);

  // Native callees already have physical signatures; they need no source
  // planning order. Semantic and command-program dependencies retain their
  // callee-first order, including mixed modules with native invocations.
  if (!loom_call_graph_has_call_kind(call_graph,
                                     LOOM_CALL_LIKE_KIND_SEMANTIC) &&
      !loom_call_graph_has_call_kind(call_graph,
                                     LOOM_CALL_LIKE_KIND_COMMAND_PROGRAM)) {
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, function_count, sizeof(*out_order->planning_order),
      (void**)&out_order->planning_order));

  uint16_t* node_to_plan = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, call_graph->node_count,
                                                 sizeof(*node_to_plan),
                                                 (void**)&node_to_plan));
  memset(node_to_plan, 0xFF, call_graph->node_count * sizeof(*node_to_plan));
  for (iree_host_size_t i = 0; i < function_count; ++i) {
    const loom_symbol_id_t symbol_id =
        loom_func_like_callee(out_order->plans[i].selection->func).symbol_id;
    const loom_call_graph_node_t* node =
        loom_call_graph_node(call_graph, symbol_id);
    node_to_plan[node - call_graph->nodes] = (uint16_t)i;
  }

  iree_host_size_t planning_count = 0;
  for (iree_host_size_t i = 0; i < call_graph->components.count; ++i) {
    const loom_scc_t* component = &call_graph->components.values[i];
    for (iree_host_size_t j = 0; j < component->node_count; ++j) {
      const uint16_t plan_index = node_to_plan[component->nodes[j]];
      if (plan_index != UINT16_MAX) {
        out_order->planning_order[planning_count++] =
            &out_order->plans[plan_index];
      }
    }
  }
  IREE_ASSERT_EQ(planning_count, function_count);
  return iree_ok_status();
}

static iree_status_t loom_low_source_to_low_record_target_specialization(
    loom_target_compile_report_t* compile_report,
    const loom_low_source_selection_t* selection) {
  const loom_low_source_selection_report_t* report = selection->report;
  if (report == NULL) {
    return iree_ok_status();
  }
  const loom_target_bundle_t* bundle =
      loom_low_source_selection_target_bundle(selection);
  const loom_target_snapshot_t* snapshot = bundle ? bundle->snapshot : NULL;
  const loom_target_config_t* config = bundle ? bundle->config : NULL;
  const loom_target_bundle_t* candidate_bundle = report->candidates.bundle;
  const loom_target_compile_report_source_low_target_row_t row = {
      .function_name = selection->function_name,
      .target_source = selection->target_source,
      .target_symbol_name = report->target_symbol_name,
      .target_bundle_name = bundle ? bundle->name : iree_string_view_empty(),
      .target_snapshot_name =
          snapshot ? snapshot->name : iree_string_view_empty(),
      .target_config_name = config ? config->name : iree_string_view_empty(),
      .target_subgroup_size = snapshot ? snapshot->subgroup_size : 0,
      .candidate_target_count = report->candidates.count,
      .candidate_target_symbol_name = report->candidates.symbol_name,
      .candidate_target_bundle_name =
          candidate_bundle ? candidate_bundle->name : iree_string_view_empty(),
      .candidate_target_snapshot_name = candidate_bundle
                                            ? candidate_bundle->snapshot->name
                                            : iree_string_view_empty(),
      .candidate_target_config_name = candidate_bundle
                                          ? candidate_bundle->config->name
                                          : iree_string_view_empty(),
      .candidate_target_subgroup_size =
          candidate_bundle ? candidate_bundle->snapshot->subgroup_size : 0,
  };
  return loom_target_compile_report_record_source_low_target_row(compile_report,
                                                                 &row);
}

static const loom_pass_option_def_t kLowSourceToLowOptions[] = {
    {IREE_SVL("control-flow"),
     IREE_SVL("Control-flow shape expected at the source-to-low boundary: cfg "
              "or structured-low.")},
    {IREE_SVL("diagnostics"),
     IREE_SVL("Target-low legality diagnostics to emit: none, memory, "
              "operand-forms, or all.")},
    {IREE_SVL("max-errors"),
     IREE_SVL("Maximum number of source-to-low diagnostics to emit; zero "
              "means no limit.")},
    {IREE_SVL("sanitizer-reporting"),
     IREE_SVL("Sanitizer assertion failure reporting mode: default, trap, or "
              "report-only.")},
};

#define LOOM_LOW_SOURCE_TO_LOW_STATISTICS(V, statistics_type)                \
  V(statistics_type, errors, "errors", "Number of lowering errors emitted.") \
  V(statistics_type, functions, "functions",                                 \
    "Number of source funcs lowered.")                                       \
  V(statistics_type, remarks, "remarks",                                     \
    "Number of lowering remarks emitted.")                                   \
  V(statistics_type, declarations, "declarations",                           \
    "Number of source function declarations lowered.")                       \
  V(statistics_type, lookups_projected, "lookups-projected",                 \
    "Number of scf.lookup ops projected to conditional selections.")         \
  V(statistics_type, switches_projected, "switches-projected",               \
    "Number of scf.switch ops projected to structured conditions.")

LOOM_PASS_STATISTICS_DEFINE(loom_low_source_to_low_statistics,
                            loom_low_source_to_low_statistics_t,
                            LOOM_LOW_SOURCE_TO_LOW_STATISTICS)

static const loom_pass_info_t loom_low_source_to_low_pass_info_storage = {
    .name = IREE_SVL("source-to-low"),
    .description = IREE_SVL("Lower targeted source funcs to target-low IR."),
    .kind = LOOM_PASS_MODULE,
    .option_defs = kLowSourceToLowOptions,
    .option_count = IREE_ARRAYSIZE(kLowSourceToLowOptions),
    .statistic_layout = &loom_low_source_to_low_statistics_layout,
};

const loom_pass_info_t* loom_low_source_to_low_pass_info(void) {
  return &loom_low_source_to_low_pass_info_storage;
}

static iree_status_t loom_low_source_to_low_parse_control_flow(
    iree_string_view_t value, loom_low_source_to_low_parse_context_t* context) {
  if (context->state->has_control_flow_option) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "duplicate option 'control-flow' for pass 'source-to-low'");
  }
  if (iree_string_view_equal(value, IREE_SV("cfg"))) {
    context->state->control_flow_lowering = LOOM_LOW_CONTROL_FLOW_LOWERING_CFG;
  } else if (iree_string_view_equal(value, IREE_SV("structured-low"))) {
    context->state->control_flow_lowering =
        LOOM_LOW_CONTROL_FLOW_LOWERING_STRUCTURED_LOW;
  } else {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "source-to-low option 'control-flow' expected 'cfg' or "
        "'structured-low', got '%.*s'",
        (int)value.size, value.data);
  }
  context->state->has_control_flow_option = true;
  return iree_ok_status();
}

static iree_status_t loom_low_source_to_low_parse_max_errors(
    uint32_t max_errors, loom_low_source_to_low_parse_context_t* context) {
  if (context->state->has_max_errors_option) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "duplicate option 'max-errors' for pass 'source-to-low'");
  }
  context->state->max_errors = max_errors;
  context->state->has_max_errors_option = true;
  return iree_ok_status();
}

static iree_status_t loom_low_source_to_low_parse_diagnostics(
    iree_string_view_t value, loom_low_source_to_low_parse_context_t* context) {
  if (context->state->has_diagnostics_option) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "duplicate option 'diagnostics' for pass 'source-to-low'");
  }
  if (iree_string_view_equal(value, IREE_SV("none"))) {
    context->state->legality_diagnostic_flags = 0;
  } else if (iree_string_view_equal(value, IREE_SV("memory"))) {
    context->state->legality_diagnostic_flags =
        LOOM_TARGET_LOW_LEGALITY_DIAGNOSTIC_MEMORY_ACCESS;
  } else if (iree_string_view_equal(value, IREE_SV("operand-forms"))) {
    context->state->legality_diagnostic_flags =
        LOOM_TARGET_LOW_LEGALITY_DIAGNOSTIC_OPERAND_FORM;
  } else if (iree_string_view_equal(value, IREE_SV("all"))) {
    context->state->legality_diagnostic_flags =
        LOOM_TARGET_LOW_LEGALITY_DIAGNOSTIC_ALL;
  } else {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "source-to-low option 'diagnostics' expected 'none', 'memory', "
        "'operand-forms', or 'all', got '%.*s'",
        (int)value.size, value.data);
  }
  context->state->has_diagnostics_option = true;
  return iree_ok_status();
}

static iree_status_t loom_low_source_to_low_parse_sanitizer_reporting(
    iree_string_view_t value, loom_low_source_to_low_parse_context_t* context) {
  if (context->state->has_sanitizer_reporting_option) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "duplicate option 'sanitizer-reporting' for pass 'source-to-low'");
  }
  IREE_RETURN_IF_ERROR(loom_sanitizer_reporting_mode_parse(
      value, IREE_SV("source-to-low option 'sanitizer-reporting'"),
      &context->state->sanitizer_reporting_mode));
  context->state->has_sanitizer_reporting_option = true;
  return iree_ok_status();
}

static iree_status_t loom_low_source_to_low_parse_option(
    void* user_data, iree_string_view_t name, iree_string_view_t value) {
  loom_low_source_to_low_parse_context_t* context =
      (loom_low_source_to_low_parse_context_t*)user_data;
  if (iree_string_view_equal(name, IREE_SV("control-flow"))) {
    return loom_low_source_to_low_parse_control_flow(value, context);
  }
  if (iree_string_view_equal(name, IREE_SV("diagnostics"))) {
    return loom_low_source_to_low_parse_diagnostics(value, context);
  }
  if (iree_string_view_equal(name, IREE_SV("max-errors"))) {
    uint32_t max_errors = 0;
    IREE_RETURN_IF_ERROR(loom_pass_option_parse_uint32(
        IREE_SV("source-to-low"), name, value, &max_errors));
    return loom_low_source_to_low_parse_max_errors(max_errors, context);
  }
  if (iree_string_view_equal(name, IREE_SV("sanitizer-reporting"))) {
    return loom_low_source_to_low_parse_sanitizer_reporting(value, context);
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "unknown option '%.*s' for pass 'source-to-low'",
                          (int)name.size, name.data);
}

iree_status_t loom_low_source_to_low_create(loom_pass_t* pass,
                                            iree_string_view_t options) {
  loom_low_source_to_low_pass_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(pass->instance_arena, sizeof(*state),
                                           (void**)&state));
  memset(state, 0, sizeof(*state));
  state->control_flow_lowering = LOOM_LOW_CONTROL_FLOW_LOWERING_CFG;
  state->max_errors = 20;
  state->sanitizer_reporting_mode = LOOM_SANITIZER_REPORTING_MODE_DEFAULT;

  loom_low_source_to_low_parse_context_t context = {
      .state = state,
  };
  if (pass->decoded_options) {
    for (uint16_t i = 0; i < pass->decoded_options->option_count; ++i) {
      const loom_pass_decoded_option_t* option =
          &pass->decoded_options->options[i];
      if (!option->present) {
        continue;
      }
      if (iree_string_view_equal(option->schema->name,
                                 IREE_SV("control-flow"))) {
        IREE_RETURN_IF_ERROR(loom_low_source_to_low_parse_control_flow(
            option->schema->enum_values[option->enum_value_index].value,
            &context));
        continue;
      }
      if (iree_string_view_equal(option->schema->name,
                                 IREE_SV("diagnostics"))) {
        IREE_RETURN_IF_ERROR(loom_low_source_to_low_parse_diagnostics(
            option->schema->enum_values[option->enum_value_index].value,
            &context));
        continue;
      }
      if (iree_string_view_equal(option->schema->name, IREE_SV("max-errors"))) {
        IREE_RETURN_IF_ERROR(loom_low_source_to_low_parse_max_errors(
            option->uint32_value, &context));
        continue;
      }
      if (iree_string_view_equal(option->schema->name,
                                 IREE_SV("sanitizer-reporting"))) {
        IREE_RETURN_IF_ERROR(loom_low_source_to_low_parse_sanitizer_reporting(
            option->schema->enum_values[option->enum_value_index].value,
            &context));
        continue;
      }
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unknown decoded option '%.*s' for pass "
                              "'source-to-low'",
                              (int)option->schema->name.size,
                              option->schema->name.data);
    }
  } else {
    IREE_RETURN_IF_ERROR(
        loom_pass_options_parse(pass->info->name, options,
                                (loom_pass_option_parse_callback_t){
                                    .fn = loom_low_source_to_low_parse_option,
                                    .user_data = &context,
                                }));
  }

  pass->state = state;
  return iree_ok_status();
}

static iree_status_t loom_low_source_to_low_project_scf(
    loom_pass_t* pass, loom_module_t* module,
    const loom_low_source_to_low_pass_state_t* state,
    const loom_low_source_selection_list_t* selections,
    loom_low_source_to_low_statistics_t* statistics) {
  const loom_low_control_flow_lowering_t control_flow_lowering =
      state ? state->control_flow_lowering : LOOM_LOW_CONTROL_FLOW_LOWERING_CFG;
  bool changed = false;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < selections->count && iree_status_is_ok(status); ++i) {
    const loom_low_source_selection_t* selection = &selections->values[i];
    if (selection->kind != LOOM_LOW_SOURCE_SELECTION_FUNCTION) {
      continue;
    }
    loom_low_source_scf_projection_result_t result;
    status = loom_low_source_scf_projection_run(
        module, selection->func, control_flow_lowering, pass->arena, &result);
    statistics->lookups_projected += result.lookups_projected;
    statistics->switches_projected += result.switches_projected;
    changed |= result.lookups_projected != 0 || result.switches_projected != 0;
  }
  if (changed) {
    loom_pass_value_fact_owner_invalidate(pass->value_facts);
    loom_pass_mark_changed(pass);
  }
  return status;
}

iree_status_t loom_low_source_to_low_run(loom_pass_t* pass,
                                         loom_module_t* module) {
  const loom_low_source_to_low_pass_state_t* state =
      (const loom_low_source_to_low_pass_state_t*)pass->state;
  loom_low_source_to_low_statistics_t* statistics =
      loom_low_source_to_low_statistics(pass);
  const loom_low_pass_capability_t* low_capability =
      loom_low_pass_capability_from_pass(pass);
  const loom_low_descriptor_registry_t* descriptor_registry =
      loom_low_pass_capability_descriptor_registry(low_capability);
  const loom_low_lower_policy_registry_t* policy_registry =
      loom_low_pass_capability_lower_policy_registry(low_capability);
  const loom_target_pass_capability_t* target_capability =
      loom_target_pass_capability_from_pass(pass);
  loom_target_compile_report_t* compile_report =
      loom_low_pass_capability_compile_report(low_capability);
  loom_kernel_launch_config_program_t* launch_config_program =
      loom_kernel_launch_config_program_from_pass(pass);
  const iree_allocator_t source_low_report_allocator =
      compile_report ? compile_report->allocator : iree_allocator_null();

  iree_arena_allocator_t selection_arena;
  iree_arena_initialize(module->arena.block_pool, &selection_arena);
  iree_arena_allocator_t access_arena;
  iree_arena_initialize(module->arena.block_pool, &access_arena);
  loom_storage_access_scope_t storage_access;
  loom_low_lower_module_state_t* module_state = NULL;
  loom_low_source_selection_list_t selection_list = {0};
  const loom_low_source_selection_options_t selection_options = {
      .policy_registry = policy_registry,
      .diagnostic_emitter = pass->diagnostic_emitter,
      .function_versions =
          loom_target_pass_capability_function_versions(target_capability),
      .collect_target_candidates = compile_report != NULL,
  };
  iree_status_t status = loom_low_select_lowering_symbols(
      module, &selection_options, &selection_arena, &selection_list);
  if (iree_status_is_ok(status)) {
    status = loom_low_source_to_low_project_scf(pass, module, state,
                                                &selection_list, statistics);
  }
  loom_storage_access_scope_initialize(module, &access_arena, &storage_access);
  bool emitted_error_diagnostics = false;
  const loom_low_representation_projection_plan_t** projection_plans = NULL;
  iree_host_size_t projection_count = 0;
  loom_low_representation_projection_index_t projection_index = {0};
  const loom_low_source_signature_projection_plan_t** source_signature_plans =
      NULL;
  iree_host_size_t source_signature_count = 0;
  loom_low_source_signature_projection_index_t source_signature_index = {0};
  loom_low_source_declaration_plan_t* declaration_plans = NULL;
  iree_host_size_t planned_declaration_count = 0;
  iree_host_size_t selected_declaration_count = 0;
  iree_host_size_t selected_function_count = 0;
  iree_host_size_t selected_projection_count = 0;
  iree_host_size_t selected_source_signature_count = 0;
  for (iree_host_size_t i = 0;
       i < selection_list.count && iree_status_is_ok(status) &&
       !emitted_error_diagnostics;
       ++i) {
    const loom_low_source_selection_t* selection = &selection_list.values[i];
    if (selection->kind == LOOM_LOW_SOURCE_SELECTION_REPRESENTATION) {
      ++selected_projection_count;
      continue;
    }
    // A custom pipeline can omit expansion. Even an always-successful body
    // must preserve its declared outcome at the callable boundary.
    if (module->may_have_throws &&
        loom_func_like_declares_throws(selection->func)) {
      status = loom_diagnose_exceptional_exit(pass, module, selection->func.op);
      ++statistics->errors;
      emitted_error_diagnostics = true;
      break;
    }
    if (selection->kind == LOOM_LOW_SOURCE_SELECTION_DECLARATION) {
      ++selected_declaration_count;
    } else {
      ++selected_function_count;
    }
    if (loom_low_source_signature_projection_required(selection->func)) {
      ++selected_source_signature_count;
    }
    status = loom_low_source_to_low_record_target_specialization(compile_report,
                                                                 selection);
  }
  if (iree_status_is_ok(status) && selected_projection_count != 0) {
    status = iree_arena_allocate_array(
        &selection_arena, selected_projection_count, sizeof(*projection_plans),
        (void**)&projection_plans);
  }
  if (iree_status_is_ok(status) && selected_source_signature_count != 0) {
    status = iree_arena_allocate_array(
        &selection_arena, selected_source_signature_count,
        sizeof(*source_signature_plans), (void**)&source_signature_plans);
  }
  for (iree_host_size_t i = 0;
       i < selection_list.count && iree_status_is_ok(status) &&
       !emitted_error_diagnostics;
       ++i) {
    const loom_low_source_selection_t* selection = &selection_list.values[i];
    if (selection->kind != LOOM_LOW_SOURCE_SELECTION_REPRESENTATION) {
      continue;
    }
    loom_diagnostic_export_scope_t diagnostic_scope;
    const iree_diagnostic_emitter_t diagnostic_emitter =
        loom_low_source_selection_scope_diagnostics(
            selection, pass->diagnostic_emitter, &diagnostic_scope);
    const loom_low_representation_projection_plan_t* projection_plan = NULL;
    status = loom_low_plan_function_representation(
        module, selection->func, selection->target_facts, descriptor_registry,
        diagnostic_emitter, &selection_arena, &projection_plan);
    if (iree_status_is_ok(status) && projection_plan == NULL) {
      ++statistics->errors;
      emitted_error_diagnostics = true;
    }
    if (iree_status_is_ok(status) && !emitted_error_diagnostics) {
      projection_plans[projection_count++] = projection_plan;
    }
  }
  if (iree_status_is_ok(status) && !emitted_error_diagnostics) {
    status = loom_low_representation_projection_index_build(
        module, projection_plans, projection_count, &selection_arena,
        &projection_index);
  }
  if (iree_status_is_ok(status) && !emitted_error_diagnostics) {
    status =
        loom_low_lower_module_state_allocate(&selection_arena, &module_state);
  }
  for (iree_host_size_t i = 0;
       i < selection_list.count && iree_status_is_ok(status) &&
       !emitted_error_diagnostics;
       ++i) {
    const loom_low_source_selection_t* selection = &selection_list.values[i];
    if (selection->kind == LOOM_LOW_SOURCE_SELECTION_REPRESENTATION ||
        !loom_low_source_signature_projection_required(selection->func)) {
      continue;
    }
    const loom_low_lower_options_t lower_options = {
        .target_ref = selection->target_ref,
        .target_facts = selection->target_facts,
        .descriptor_registry = descriptor_registry,
        .policy = selection->policy,
        .emitter = pass->diagnostic_emitter,
        .max_errors = state ? state->max_errors : 20,
        .control_flow_lowering = state ? state->control_flow_lowering
                                       : LOOM_LOW_CONTROL_FLOW_LOWERING_CFG,
        .sanitizer_reporting_mode = state
                                        ? state->sanitizer_reporting_mode
                                        : LOOM_SANITIZER_REPORTING_MODE_DEFAULT,
        .module_state = module_state,
    };
    loom_low_lower_result_t lower_result = {0};
    const loom_low_source_signature_projection_plan_t* source_signature_plan =
        NULL;
    status = loom_low_plan_source_signature_projection(
        module, selection->func, &lower_options, &selection_arena,
        &lower_result, &source_signature_plan);
    statistics->errors += (int64_t)lower_result.error_count;
    statistics->remarks += (int64_t)lower_result.remark_count;
    emitted_error_diagnostics |= lower_result.error_count != 0;
    if (iree_status_is_ok(status) && !emitted_error_diagnostics &&
        source_signature_plan != NULL) {
      source_signature_plans[source_signature_count++] = source_signature_plan;
    }
    loom_low_lower_result_deinitialize(&lower_result);
  }
  if (iree_status_is_ok(status) && !emitted_error_diagnostics) {
    status = loom_low_source_signature_projection_index_build(
        module, source_signature_plans, source_signature_count,
        &selection_arena, &source_signature_index);
  }
  loom_low_source_invocation_facts_t invocation_facts = {0};
  if (iree_status_is_ok(status) && !emitted_error_diagnostics) {
    status = loom_low_source_invocation_facts_compute(
        pass, module, &selection_list, &selection_arena, &invocation_facts);
  }
  loom_low_lower_call_interface_index_t call_interfaces = {0};
  const loom_low_lower_call_interface_index_t* call_interface_index = NULL;
  if (iree_status_is_ok(status) && !emitted_error_diagnostics &&
      loom_call_graph_has_call_kind(&invocation_facts.call_graph,
                                    LOOM_CALL_LIKE_KIND_SEMANTIC)) {
    status = loom_low_lower_call_interface_index_initialize(
        &selection_arena, module->symbols.count, &call_interfaces);
    call_interface_index = &call_interfaces;
  }
  if (iree_status_is_ok(status) && !emitted_error_diagnostics &&
      selected_declaration_count != 0) {
    status = iree_arena_allocate_array(
        &selection_arena, selected_declaration_count,
        sizeof(*declaration_plans), (void**)&declaration_plans);
  }
  uint32_t declaration_count = 0;
  for (iree_host_size_t i = 0;
       i < selection_list.count && iree_status_is_ok(status) &&
       !emitted_error_diagnostics;
       ++i) {
    const loom_low_source_selection_t* selection = &selection_list.values[i];
    if (selection->kind != LOOM_LOW_SOURCE_SELECTION_DECLARATION) {
      continue;
    }
    const loom_low_lower_options_t lower_options = {
        .target_ref = selection->target_ref,
        .target_facts = selection->target_facts,
        .descriptor_registry = descriptor_registry,
        .policy = selection->policy,
        .source_signature_projections = &source_signature_index,
        .call_interfaces = call_interface_index,
        .emitter = pass->diagnostic_emitter,
        .max_errors = state ? state->max_errors : 20,
        .control_flow_lowering = state ? state->control_flow_lowering
                                       : LOOM_LOW_CONTROL_FLOW_LOWERING_CFG,
        .sanitizer_reporting_mode = state
                                        ? state->sanitizer_reporting_mode
                                        : LOOM_SANITIZER_REPORTING_MODE_DEFAULT,
        .module_state = module_state,
    };
    loom_low_lower_result_t lower_result = {0};
    const loom_low_lower_declaration_plan_t* declaration_plan = NULL;
    status = loom_low_lower_plan_declaration(module, selection->func,
                                             &lower_options, &selection_arena,
                                             &lower_result, &declaration_plan);
    statistics->errors += (int64_t)lower_result.error_count;
    statistics->remarks += (int64_t)lower_result.remark_count;
    if (iree_status_is_ok(status) && lower_result.error_count > 0) {
      emitted_error_diagnostics = true;
      loom_low_lower_result_deinitialize(&lower_result);
      break;
    }
    if (iree_status_is_ok(status)) {
      declaration_plans[planned_declaration_count++] =
          (loom_low_source_declaration_plan_t){
              .selection = selection,
              .declaration = declaration_plan,
          };
      if (call_interface_index != NULL) {
        status = loom_low_lower_declaration_plan_publish_call_interface(
            declaration_plan, &call_interfaces);
      }
    }
    loom_low_lower_result_deinitialize(&lower_result);
  }
  loom_low_source_function_plan_order_t function_plan_order = {0};
  if (iree_status_is_ok(status) && !emitted_error_diagnostics) {
    status = loom_low_source_function_plan_order_build(
        &selection_list, selected_function_count, &invocation_facts.call_graph,
        &selection_arena, &function_plan_order);
  }
  loom_low_component_functions_t components = {.arena = &selection_arena};
  const loom_low_lower_component_functions_t component_functions = {
      .request = loom_low_component_functions_request,
      .user_data = &components,
  };
  const loom_target_low_legality_provider_list_t* legality_provider_list =
      loom_low_pass_capability_legality_provider_list(low_capability);
  const loom_low_lower_options_t function_options = {
      .descriptor_registry = descriptor_registry,
      .legality_provider_list =
          legality_provider_list
              ? *legality_provider_list
              : loom_target_low_legality_provider_list_empty(),
      .legality_diagnostic_flags = state ? state->legality_diagnostic_flags : 0,
      .emitter = pass->diagnostic_emitter,
      .max_errors = state ? state->max_errors : 20,
      .control_flow_lowering = state ? state->control_flow_lowering
                                     : LOOM_LOW_CONTROL_FLOW_LOWERING_CFG,
      .sanitizer_reporting_mode = state ? state->sanitizer_reporting_mode
                                        : LOOM_SANITIZER_REPORTING_MODE_DEFAULT,
      .module_state = module_state,
      .report_allocator = source_low_report_allocator,
  };
  for (iree_host_size_t i = 0;
       i < function_plan_order.count && iree_status_is_ok(status) &&
       !emitted_error_diagnostics;
       ++i) {
    loom_low_source_function_plan_t* plan =
        function_plan_order.planning_order != NULL
            ? function_plan_order.planning_order[i]
            : &function_plan_order.plans[i];
    const loom_low_source_selection_t* selection = plan->selection;
    loom_value_fact_table_t* fact_table = NULL;
    loom_pass_value_fact_scope_t fact_scope =
        loom_pass_value_fact_scope_conditioned_function_for_target(
            selection->func, selection->target_facts);
    fact_scope.seed_facts = loom_low_source_invocation_facts_for_function(
        &invocation_facts, selection->func);
    status =
        loom_pass_value_facts_acquire(pass, module, fact_scope, &fact_table);
    if (!iree_status_is_ok(status)) {
      break;
    }
    components.caller = selection;
    loom_low_lower_options_t lower_options = function_options;
    lower_options.target_ref = selection->target_ref;
    lower_options.target_facts = selection->target_facts;
    lower_options.policy = selection->policy;
    lower_options.fact_table = fact_table;
    lower_options.storage_access = &storage_access;
    lower_options.representation_projections = &projection_index;
    lower_options.source_signature_projections = &source_signature_index;
    lower_options.call_interfaces = call_interface_index;
    lower_options.source_has_direct_callers =
        loom_low_source_invocation_facts_has_direct_callers(&invocation_facts,
                                                            selection->func);
    lower_options.component_functions = &component_functions;
    if (launch_config_program != NULL) {
      status = loom_kernel_launch_config_program_capture(
          launch_config_program, module, selection->func,
          selection->function_name, selection->version_handle,
          selection->target_facts, fact_table);
    }
    if (iree_status_is_ok(status)) {
      status = loom_low_lower_plan_function(module, selection->func,
                                            &lower_options, &selection_arena,
                                            &plan->result, &plan->function);
    }
    if (iree_status_is_ok(status) && plan->result.error_count == 0 &&
        call_interface_index != NULL) {
      status = loom_low_lower_function_plan_publish_call_interface(
          plan->function, &call_interfaces);
    }
    loom_pass_value_fact_owner_invalidate(pass->value_facts);
    statistics->errors += (int64_t)plan->result.error_count;
    statistics->remarks += (int64_t)plan->result.remark_count;
    emitted_error_diagnostics |= plan->result.error_count != 0;
  }
  iree_arena_deinitialize(&access_arena);
  if (components.index.count && iree_status_is_ok(status) &&
      !emitted_error_diagnostics) {
    status = loom_low_component_functions_materialize(
        &components, pass, module, &function_options,
        &emitted_error_diagnostics);
  }
  for (iree_host_size_t i = 0;
       i < projection_count && iree_status_is_ok(status) &&
       !emitted_error_diagnostics;
       ++i) {
    bool changed = false;
    status = loom_low_apply_function_representation(module, projection_plans[i],
                                                    &changed);
    if (changed) {
      loom_pass_mark_changed(pass);
    }
  }
  for (iree_host_size_t i = 0;
       i < planned_declaration_count && iree_status_is_ok(status) &&
       !emitted_error_diagnostics;
       ++i) {
    const loom_low_source_declaration_plan_t* plan = &declaration_plans[i];
    loom_low_lower_result_t lower_result = {0};
    status = loom_low_lower_emit_declaration(module, plan->declaration,
                                             &lower_result);
    if (iree_status_is_ok(status)) {
      if (plan->selection->version_handle != NULL) {
        loom_function_version_update(
            plan->selection->version_handle,
            loom_func_like_cast(module, lower_result.low_func_op));
      }
      ++declaration_count;
    }
    loom_low_lower_result_deinitialize(&lower_result);
  }
  uint32_t function_count = 0;
  for (iree_host_size_t i = 0;
       i < function_plan_order.count && iree_status_is_ok(status) &&
       !emitted_error_diagnostics;
       ++i) {
    loom_low_source_function_plan_t* plan = &function_plan_order.plans[i];
    const loom_low_source_selection_t* selection = plan->selection;
    status = loom_low_lower_emit_function(plan->function, &plan->result);
    if (iree_status_is_ok(status) && compile_report != NULL) {
      status = loom_target_compile_report_record_low_lowering(
          compile_report, &plan->result, module->arena.block_pool);
    }
    if (iree_status_is_ok(status)) {
      if (selection->version_handle != NULL) {
        loom_function_version_update(
            selection->version_handle,
            loom_func_like_cast(module, plan->result.low_func_op));
      }
      loom_target_function_version_t* target_version =
          loom_target_function_version_cast(selection->version_handle);
      if (target_version != NULL) {
        target_version->memory_accesses = plan->result.memory_accesses;
        target_version->loop_execution = plan->result.loop_execution;
      }
      ++function_count;
    }
  }
  for (iree_host_size_t i = 0; i < function_plan_order.count; ++i) {
    loom_low_lower_result_deinitialize(&function_plan_order.plans[i].result);
  }
  if (iree_status_is_ok(status) && !emitted_error_diagnostics) {
    status = loom_low_source_selection_finalize_policies(
        module, &selection_list, module_state, &selection_arena);
  }
  iree_arena_deinitialize(&selection_arena);
  IREE_RETURN_IF_ERROR(status);

  statistics->declarations += (int64_t)declaration_count;
  statistics->functions += (int64_t)function_count;
  if (declaration_count + function_count > 0) {
    loom_pass_mark_changed(pass);
  }
  return iree_ok_status();
}
