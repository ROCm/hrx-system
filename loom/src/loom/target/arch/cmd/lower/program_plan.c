// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/cmd/lower/program_plan.h"

#include <string.h>

#include "loom/analysis/symbol_references.h"
#include "loom/codegen/pass_environment.h"
#include "loom/error/error_catalog.h"
#include "loom/ir/float_facts.h"
#include "loom/ir/module.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/type_registry.h"
#include "loom/pass/builder.h"
#include "loom/pass/interpreter.h"
#include "loom/pass/program.h"
#include "loom/target/arch/cmd/lower/dispatch_counts.h"
#include "loom/target/arch/cmd/lower/launch_count_realization.h"
#include "loom/target/arch/cmd/lower/lower.h"
#include "loom/target/arch/cmd/lower/parameters.h"
#include "loom/target/arch/cmd/lower/program_plan_requests.h"
#include "loom/target/arch/cmd/lower/schedule.h"
#include "loom/target/arch/cmd/lower/transients.h"
#include "loom/transforms/cleanup/pass_environment.h"
#include "loom/transforms/kernel/resolve_launches.h"
#include "loom/transforms/symbol/template_expansion_pipeline.h"
#include "loom/util/fact_table.h"

static iree_string_view_t loom_cmd_program_plan_symbol_name(
    const loom_module_t* module, loom_symbol_ref_t symbol_ref) {
  IREE_ASSERT(loom_symbol_ref_is_valid(symbol_ref));
  IREE_ASSERT_EQ(symbol_ref.module_id, 0u);
  IREE_ASSERT_LT(symbol_ref.symbol_id, module->symbols.count);
  const loom_symbol_t* symbol = &module->symbols.entries[symbol_ref.symbol_id];
  IREE_ASSERT_LT(symbol->name_id, module->strings.count);
  return loom_string_table_get(&module->strings, symbol->name_id);
}

typedef struct loom_cmd_program_root_build_t {
  // Mutable root operation in the plan module.
  loom_op_t* program_op;
  // First caller-order root using |program_op|.
  uint32_t canonical_root_ordinal;
  // Function-like view of |program_op|.
  loom_func_like_t program;
  // Planned issue schedule borrowing the plan module.
  loom_cmd_schedule_plan_t schedule;
  // Scratch-backed physical count placement in schedule command order.
  const loom_cmd_dispatch_count_t* dispatch_counts;
  // Scratch-backed values of host launch-count slots in slot order.
  loom_cmd_dispatch_count_host_slots_t host_slots;
  // Owned host issue function transferred to the final root.
  loom_cmd_issue_program_t issue;
  // Scratch class-specific requirement by schedule command, or NULL.
  const uint32_t* command_requirement_indices;
  // Scratch-backed facts consumed by closed command lowering.
  loom_cmd_lower_plan_t lower_plan;
  // Owned immutable parameter requirements transferred to the final root.
  loom_cmd_parameter_requirement_table_t parameters;
  // Aggregate transient storage requirement transferred to the final root.
  loom_cmd_program_transient_requirement_t transient;
  // Owned atomic entry requirements transferred to the final root.
  uint32_t* entry_requirement_indices;
  // Number of entries in |entry_requirement_indices|.
  uint32_t entry_requirement_count;
} loom_cmd_program_root_build_t;

// Scratch indexes used to assign plan-wide and root-local entry requirements.
typedef struct loom_cmd_program_symbol_index_t {
  // Root or entry ordinal indexed by plan-module symbol ID. Command
  // definitions name their first caller-order root while kernel entry
  // declarations name their plan-wide requirement; the symbol kinds are
  // disjoint.
  uint32_t* ordinal_by_symbol;
  // Root-local executable/entry slot by plan requirement index.
  uint32_t* root_slot_by_requirement;
  // Root generation in which each slot mapping is valid.
  iree_host_size_t* root_slot_generations;
  // Active nonzero root generation.
  iree_host_size_t root_generation;
} loom_cmd_program_symbol_index_t;

static iree_status_t loom_cmd_program_plan_build_cleanup_body(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  loom_op_t* run_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_pass_ir_build_run(builder, 0, IREE_SV("canonicalize"),
                             loom_named_attr_slice_empty(), &run_op));
  return loom_pass_ir_build_run(builder, 0, IREE_SV("cse"),
                                loom_named_attr_slice_empty(), &run_op);
}

static iree_status_t loom_cmd_program_plan_build_unroll_body(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  loom_op_t* run_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_pass_ir_build_run(builder, 0, IREE_SV("unroll-scf-for"),
                             loom_named_attr_slice_empty(), &run_op));
  loom_op_t* if_changed_op = NULL;
  return loom_pass_ir_build_if_changed(
      builder, loom_cmd_program_plan_build_cleanup_body, NULL, &if_changed_op);
}

static iree_status_t loom_cmd_program_plan_build_post_inline_cleanup_body(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  loom_op_t* run_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_pass_ir_build_run(builder, 0, IREE_SV("canonicalize"),
                             loom_named_attr_slice_empty(), &run_op));
  IREE_RETURN_IF_ERROR(loom_pass_ir_build_run(
      builder, 0, IREE_SV("licm"), loom_named_attr_slice_empty(), &run_op));
  return loom_pass_ir_build_run(builder, 0, IREE_SV("cse"),
                                loom_named_attr_slice_empty(), &run_op);
}

static iree_status_t loom_cmd_program_plan_build_post_inline_body(
    loom_builder_t* builder, void* user_data) {
  (void)user_data;
  loom_op_t* for_op = NULL;
  return loom_pass_ir_build_for(
      builder, LOOM_PASS_ANCHOR_FUNC,
      loom_cmd_program_plan_build_post_inline_cleanup_body, NULL, &for_op);
}

static iree_status_t loom_cmd_program_plan_build_normalization_body(
    loom_builder_t* builder, void* user_data) {
  const bool has_templates = *(const bool*)user_data;
  // Minimize pure calls while loops and control flow are still compact. This
  // lets CSE reuse equal configuration calls before inlining expands them.
  loom_op_t* for_op = NULL;
  IREE_RETURN_IF_ERROR(loom_pass_ir_build_for(
      builder, LOOM_PASS_ANCHOR_FUNC, loom_cmd_program_plan_build_cleanup_body,
      NULL, &for_op));
  // Ordinary sizing helpers can feed both launch counts and template
  // predicates. Expose their results before a template chooses its provider.
  loom_op_t* run_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_pass_ir_build_run(builder, 0, IREE_SV("inline-callables"),
                             loom_named_attr_slice_empty(), &run_op));
  loom_op_t* if_changed_op = NULL;
  IREE_RETURN_IF_ERROR(loom_pass_ir_build_if_changed(
      builder, loom_cmd_program_plan_build_post_inline_body, NULL,
      &if_changed_op));
  if (has_templates) {
    IREE_RETURN_IF_ERROR(loom_template_expansion_pipeline_build(
        builder, loom_cmd_program_plan_build_post_inline_body, NULL));
  }
  // Inlining leaves private helper definitions behind when all remaining
  // calls fold away. Retire them before unrolling expands their unused bodies.
  IREE_RETURN_IF_ERROR(loom_pass_ir_build_run(builder, 0, IREE_SV("symbol-dce"),
                                              loom_named_attr_slice_empty(),
                                              &run_op));
  // Expand loops only after each remaining syntactic call has been inlined.
  // Per-function cleanup runs only when unrolling changed that function.
  IREE_RETURN_IF_ERROR(loom_pass_ir_build_for(
      builder, LOOM_PASS_ANCHOR_FUNC, loom_cmd_program_plan_build_unroll_body,
      NULL, &for_op));
  return loom_pass_ir_build_run(builder, 0, IREE_SV("symbol-dce"),
                                loom_named_attr_slice_empty(), &run_op);
}

// Resolves caller-owned configuration dataflow before schedule construction.
// A single module run normalizes all selected callables, inlines the projected
// configuration functions at their command CFG sites, and cleans only
// functions changed by inlining. The body-blind selective product contains no
// device implementation IR.
static iree_status_t loom_cmd_program_plan_normalize_roots(
    loom_module_t* module, const loom_pass_registry_t* pass_registry,
    const loom_cleanup_pattern_provider_set_t* cleanup_pattern_provider_set,
    iree_diagnostic_emitter_t diagnostic_emitter,
    iree_arena_block_pool_t* block_pool, bool has_templates, bool* out_valid) {
  *out_valid = false;

  loom_module_t* pipeline_module = NULL;
  IREE_RETURN_IF_ERROR(loom_module_allocate(
      module->context, IREE_SV("__command_program_normalization"), block_pool,
      NULL, module->host_allocator, &pipeline_module));

  loom_op_t* pipeline_op = NULL;
  iree_status_t status = loom_pass_ir_build_pipeline(
      pipeline_module, IREE_SV("__command_program_normalization"),
      LOOM_PASS_ANCHOR_MODULE, loom_cmd_program_plan_build_normalization_body,
      &has_templates, &pipeline_op);

  iree_arena_allocator_t registry_arena;
  iree_arena_initialize(block_pool, &registry_arena);
  loom_cleanup_pattern_registry_storage_t cleanup_pattern_registry_storage = {
      0};
  if (iree_status_is_ok(status)) {
    status = loom_cleanup_pattern_registry_storage_initialize(
        cleanup_pattern_provider_set, iree_arena_allocator(&registry_arena),
        &cleanup_pattern_registry_storage);
  }
  // Configuration helpers retain their kernel's target contract. Resolve its
  // facts before inlining into target-neutral command roots so launch counts
  // use the same subgroup and resource facts as native kernel compilation.
  loom_codegen_pass_environment_storage_t pass_environment_storage;
  const loom_pass_environment_t pass_environment =
      loom_codegen_pass_environment_storage_initialize(
          &(loom_codegen_pass_environment_options_t){
              .cleanup_pattern_registry =
                  loom_cleanup_pattern_registry_storage_registry(
                      &cleanup_pattern_registry_storage),
          },
          NULL, &pass_environment_storage);

  const loom_pass_program_compile_options_t compile_options = {
      .registry = pass_registry,
      .environment = pass_environment,
  };
  loom_pass_program_t program = {0};
  if (iree_status_is_ok(status)) {
    status = loom_pass_program_compile_pipeline(
        pipeline_module, pipeline_op, &compile_options, block_pool, &program);
  }

  const loom_pass_interpreter_options_t interpreter_options = {
      .block_pool = block_pool,
      .diagnostic_emitter = diagnostic_emitter,
      .environment = pass_environment,
  };
  bool valid = false;
  if (iree_status_is_ok(status)) {
    loom_pass_run_result_t result = {0};
    status = loom_pass_interpreter_run_module(&program, module,
                                              &interpreter_options, &result);
    valid = result.error_count == 0;
  }

  loom_pass_program_deinitialize(&program);
  loom_cleanup_pattern_registry_storage_deinitialize(
      &cleanup_pattern_registry_storage);
  iree_arena_deinitialize(&registry_arena);
  loom_module_free(pipeline_module);
  if (iree_status_is_ok(status)) {
    *out_valid = valid;
  }
  return status;
}

static iree_status_t loom_cmd_program_plan_validate_live_kernel_entries(
    loom_module_t* module, const loom_cmd_program_root_build_t* root_builds,
    iree_host_size_t root_count, iree_host_size_t command_count,
    const loom_cmd_program_live_kernel_entry_validator_t* validator,
    iree_arena_allocator_t* scratch_arena, bool* out_valid) {
  *out_valid = false;
  if (validator == NULL || validator->fn == NULL) {
    *out_valid = true;
    return iree_ok_status();
  }

  loom_symbol_ref_t* live_kernel_refs = NULL;
  if (command_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(scratch_arena, command_count,
                                                   sizeof(*live_kernel_refs),
                                                   (void**)&live_kernel_refs));
  }
  uint8_t* seen_symbols = NULL;
  if (module->symbols.count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        scratch_arena, module->symbols.count, sizeof(*seen_symbols),
        (void**)&seen_symbols));
    memset(seen_symbols, 0, module->symbols.count * sizeof(*seen_symbols));
  }

  iree_host_size_t live_kernel_count = 0;
  for (iree_host_size_t root_ordinal = 0; root_ordinal < root_count;
       ++root_ordinal) {
    const loom_cmd_schedule_plan_t* schedule =
        &root_builds[root_ordinal].schedule;
    for (iree_host_size_t command_ordinal = 0;
         command_ordinal < schedule->command_count; ++command_ordinal) {
      const loom_cmd_schedule_command_t* command =
          &schedule->commands[command_ordinal];
      if (command->kind == LOOM_CMD_SCHEDULE_COMMAND_KIND_PIPELINE_LAUNCH ||
          command->kind == LOOM_CMD_SCHEDULE_COMMAND_KIND_TIMESTAMP) {
        continue;
      }
      const loom_symbol_ref_t entry_ref = command->callee;
      IREE_ASSERT(loom_symbol_ref_is_valid(entry_ref));
      IREE_ASSERT_EQ(entry_ref.module_id, 0u);
      IREE_ASSERT_LT(entry_ref.symbol_id, module->symbols.count);
      if (seen_symbols[entry_ref.symbol_id]) {
        continue;
      }
      seen_symbols[entry_ref.symbol_id] = 1;
      live_kernel_refs[live_kernel_count++] = entry_ref;
    }
  }
  IREE_ASSERT_LE(live_kernel_count, command_count);
  return validator->fn(validator->user_data, module, live_kernel_refs,
                       live_kernel_count, out_valid);
}

static iree_status_t loom_cmd_program_plan_allocate_tables(
    iree_host_size_t root_count, iree_host_size_t entry_requirement_capacity,
    loom_cmd_program_plan_t* plan) {
  if (root_count > IREE_HOST_SIZE_MAX / sizeof(*plan->roots) ||
      entry_requirement_capacity >
          IREE_HOST_SIZE_MAX / sizeof(*plan->entry_requirements)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "command program plan tables are too large");
  }
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(plan->host_allocator,
                                             root_count * sizeof(*plan->roots),
                                             (void**)&plan->roots));
  memset(plan->roots, 0, root_count * sizeof(*plan->roots));
  plan->root_count = root_count;
  if (entry_requirement_capacity != 0) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(
        plan->host_allocator,
        entry_requirement_capacity * sizeof(*plan->entry_requirements),
        (void**)&plan->entry_requirements));
  }
  return iree_ok_status();
}

static uint32_t loom_cmd_program_plan_declaration_requirement(
    loom_cmd_program_plan_t* plan,
    loom_cmd_program_symbol_index_t* symbol_index, loom_symbol_ref_t callee,
    const loom_op_t* declaration_op) {
  IREE_ASSERT(loom_symbol_ref_is_valid(callee));
  IREE_ASSERT_EQ(callee.module_id, 0u);
  uint32_t requirement_index =
      symbol_index->ordinal_by_symbol[callee.symbol_id];
  if (requirement_index != UINT32_MAX) {
    return requirement_index;
  }

  IREE_ASSERT_LT(plan->entry_requirement_count, UINT32_MAX);
  requirement_index = (uint32_t)plan->entry_requirement_count++;
  plan->entry_requirements[requirement_index] = (loom_cmd_entry_requirement_t){
      .declaration_op = declaration_op,
  };
  symbol_index->ordinal_by_symbol[callee.symbol_id] = requirement_index;
  return requirement_index;
}

static uint32_t loom_cmd_program_plan_root_entry_slot(
    loom_cmd_program_symbol_index_t* symbol_index, uint32_t requirement_index,
    uint32_t* requirement_indices, uint32_t* requirement_count) {
  if (symbol_index->root_slot_generations[requirement_index] !=
      symbol_index->root_generation) {
    IREE_ASSERT_LT(*requirement_count, UINT32_MAX);
    const uint32_t root_slot = (*requirement_count)++;
    symbol_index->root_slot_generations[requirement_index] =
        symbol_index->root_generation;
    symbol_index->root_slot_by_requirement[requirement_index] = root_slot;
    requirement_indices[root_slot] = requirement_index;
    return root_slot;
  }
  return symbol_index->root_slot_by_requirement[requirement_index];
}

static bool loom_cmd_program_plan_exact_scalar_bits(
    loom_type_t type, loom_value_facts_t facts,
    loom_cmd_lower_dispatch_argument_kind_t* out_kind, uint64_t* out_bits) {
  IREE_ASSERT(loom_type_is_scalar(type));
  const loom_scalar_type_t scalar_type = loom_type_element_type(type);
  const int32_t bit_count = loom_scalar_type_bitwidth(scalar_type);
  if (bit_count <= 0 || bit_count > 64) {
    return false;
  }
  if (loom_scalar_type_is_float(scalar_type)) {
    if (!loom_value_facts_as_exact_float_bits(scalar_type, facts, out_bits)) {
      return false;
    }
  } else if (!loom_value_facts_as_exact_raw_bits(facts, bit_count, out_bits)) {
    return false;
  }

  if (scalar_type == LOOM_SCALAR_TYPE_INDEX) {
    *out_kind = LOOM_CMD_LOWER_DISPATCH_ARGUMENT_KIND_INDEX;
  } else if (scalar_type == LOOM_SCALAR_TYPE_OFFSET) {
    *out_kind = LOOM_CMD_LOWER_DISPATCH_ARGUMENT_KIND_OFFSET;
  } else if (bit_count <= 8) {
    *out_kind = LOOM_CMD_LOWER_DISPATCH_ARGUMENT_KIND_B8;
  } else if (bit_count <= 16) {
    *out_kind = LOOM_CMD_LOWER_DISPATCH_ARGUMENT_KIND_B16;
  } else if (bit_count <= 32) {
    *out_kind = LOOM_CMD_LOWER_DISPATCH_ARGUMENT_KIND_B32;
  } else {
    *out_kind = LOOM_CMD_LOWER_DISPATCH_ARGUMENT_KIND_B64;
  }
  return true;
}

// Source values of a root's issue-time scalar kernel arguments, indexed by
// dense issue value ordinal.
typedef struct loom_cmd_program_issue_values_t {
  // Root-local issue analysis, or NULL when issue scalars are disabled.
  loom_cmd_issue_analysis_t* analysis;
  // Scratch-backed source values in first-use order.
  loom_value_id_t* values;
  // Number of populated entries in |values|.
  iree_host_size_t count;
  // Number of allocated entries in |values|.
  iree_host_size_t capacity;
  // Scratch-backed map from module value to its ordinal plus one; zero marks
  // a value without an ordinal. Allocated on first use.
  uint32_t* ordinal_by_value;
} loom_cmd_program_issue_values_t;

// Returns the dense ordinal of |value|, appending it on first use.
static iree_status_t loom_cmd_program_issue_values_ordinal(
    loom_cmd_program_issue_values_t* issue_values, loom_value_id_t value,
    iree_arena_allocator_t* scratch_arena, uint32_t* out_ordinal) {
  const iree_host_size_t value_count = issue_values->analysis->state_count;
  IREE_ASSERT_LT(value, value_count);
  if (issue_values->ordinal_by_value == NULL) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        scratch_arena, value_count, sizeof(*issue_values->ordinal_by_value),
        (void**)&issue_values->ordinal_by_value));
    memset(issue_values->ordinal_by_value, 0,
           value_count * sizeof(*issue_values->ordinal_by_value));
  }
  if (issue_values->ordinal_by_value[value] != 0) {
    *out_ordinal = issue_values->ordinal_by_value[value] - 1;
    return iree_ok_status();
  }
  if (issue_values->count >= UINT16_MAX) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "command root has too many issue-time arguments");
  }
  if (issue_values->count == issue_values->capacity) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        scratch_arena, issue_values->count,
        iree_max(issue_values->count + 1, 8u), sizeof(*issue_values->values),
        &issue_values->capacity, (void**)&issue_values->values));
  }
  *out_ordinal = (uint32_t)issue_values->count;
  issue_values->values[issue_values->count++] = value;
  issue_values->ordinal_by_value[value] = *out_ordinal + 1;
  return iree_ok_status();
}

typedef enum loom_cmd_program_argument_classification_e {
  LOOM_CMD_PROGRAM_ARGUMENT_CLASSIFICATION_OK = 0,
  LOOM_CMD_PROGRAM_ARGUMENT_CLASSIFICATION_NON_EXACT_SCALAR = 1,
  LOOM_CMD_PROGRAM_ARGUMENT_CLASSIFICATION_UNSUPPORTED_TYPE = 2,
} loom_cmd_program_argument_classification_t;

// Returns the portable kind of an integer scalar argument evaluated at issue.
static bool loom_cmd_program_plan_issue_argument_kind(
    loom_type_t type, loom_cmd_lower_dispatch_argument_kind_t* out_kind) {
  const loom_scalar_type_t scalar_type = loom_type_element_type(type);
  switch (scalar_type) {
    case LOOM_SCALAR_TYPE_INDEX:
      *out_kind = LOOM_CMD_LOWER_DISPATCH_ARGUMENT_KIND_INDEX;
      return true;
    case LOOM_SCALAR_TYPE_OFFSET:
      *out_kind = LOOM_CMD_LOWER_DISPATCH_ARGUMENT_KIND_OFFSET;
      return true;
    case LOOM_SCALAR_TYPE_I1:
    case LOOM_SCALAR_TYPE_I8:
      *out_kind = LOOM_CMD_LOWER_DISPATCH_ARGUMENT_KIND_B8;
      return true;
    case LOOM_SCALAR_TYPE_I16:
      *out_kind = LOOM_CMD_LOWER_DISPATCH_ARGUMENT_KIND_B16;
      return true;
    case LOOM_SCALAR_TYPE_I32:
      *out_kind = LOOM_CMD_LOWER_DISPATCH_ARGUMENT_KIND_B32;
      return true;
    case LOOM_SCALAR_TYPE_I64:
      *out_kind = LOOM_CMD_LOWER_DISPATCH_ARGUMENT_KIND_B64;
      return true;
    default:
      return false;
  }
}

static iree_status_t loom_cmd_program_plan_classify_argument(
    const loom_module_t* module, const loom_value_fact_table_t* facts,
    loom_value_id_t source_value, loom_cmd_program_issue_values_t* issue_values,
    iree_arena_allocator_t* scratch_arena,
    loom_cmd_lower_dispatch_argument_t* out_argument,
    loom_cmd_program_argument_classification_t* out_classification) {
  *out_classification = LOOM_CMD_PROGRAM_ARGUMENT_CLASSIFICATION_OK;
  const loom_type_t type = loom_module_value_type(module, source_value);
  if (loom_type_is_buffer(type) || loom_type_is_view(type)) {
    *out_argument = (loom_cmd_lower_dispatch_argument_t){
        .kind = LOOM_CMD_LOWER_DISPATCH_ARGUMENT_KIND_BUFFER,
        .source_value = source_value,
        .issue_value_ordinal = UINT32_MAX,
    };
    return iree_ok_status();
  }
  if (!loom_type_is_scalar(type)) {
    *out_classification =
        LOOM_CMD_PROGRAM_ARGUMENT_CLASSIFICATION_UNSUPPORTED_TYPE;
    return iree_ok_status();
  }
  loom_cmd_lower_dispatch_argument_kind_t kind = 0;
  uint64_t scalar_bits = 0;
  if (loom_cmd_program_plan_exact_scalar_bits(
          type, loom_value_fact_table_lookup(facts, source_value), &kind,
          &scalar_bits)) {
    *out_argument = (loom_cmd_lower_dispatch_argument_t){
        .kind = kind,
        .source_value = source_value,
        .scalar_bits = scalar_bits,
        .issue_value_ordinal = UINT32_MAX,
    };
    return iree_ok_status();
  }

  // A non-exact integer computed only from issue scalars is evaluated by the
  // root's host issue function and patched into the payload at issue.
  bool is_issue_value = false;
  if (issue_values->analysis != NULL &&
      loom_cmd_program_plan_issue_argument_kind(type, &kind)) {
    IREE_RETURN_IF_ERROR(loom_cmd_issue_analysis_is_issue_value(
        issue_values->analysis, source_value, &is_issue_value));
  }
  if (!is_issue_value) {
    *out_classification =
        LOOM_CMD_PROGRAM_ARGUMENT_CLASSIFICATION_NON_EXACT_SCALAR;
    return iree_ok_status();
  }
  uint32_t ordinal = 0;
  IREE_RETURN_IF_ERROR(loom_cmd_program_issue_values_ordinal(
      issue_values, source_value, scratch_arena, &ordinal));
  *out_argument = (loom_cmd_lower_dispatch_argument_t){
      .kind = kind,
      .source_value = source_value,
      .issue_value_ordinal = ordinal,
  };
  return iree_ok_status();
}

static iree_status_t loom_cmd_program_plan_emit_argument_error(
    const loom_module_t* module, const loom_cmd_schedule_command_t* command,
    uint32_t argument_index, loom_type_t type,
    loom_cmd_program_argument_classification_t classification,
    iree_diagnostic_emitter_t emitter) {
  IREE_ASSERT_NE(classification, LOOM_CMD_PROGRAM_ARGUMENT_CLASSIFICATION_OK);
  iree_string_view_t requirement = IREE_SV("a scalar, buffer, or view value");
  if (classification ==
      LOOM_CMD_PROGRAM_ARGUMENT_CLASSIFICATION_NON_EXACT_SCALAR) {
    requirement = IREE_SV("an exact scalar bit pattern");
  }
  const uint32_t flat_argument_offset =
      command->source_op->operand_count - command->arguments.count;
  const loom_diagnostic_param_t params[] = {
      loom_param_string(
          loom_cmd_program_plan_symbol_name(module, command->callee)),
      loom_param_with_field_ref(
          loom_param_u32(argument_index),
          loom_diagnostic_field_ref(LOOM_DIAGNOSTIC_FIELD_OPERAND,
                                    flat_argument_offset + argument_index)),
      loom_param_type(type),
      loom_param_string(requirement),
  };
  const loom_diagnostic_emission_t emission = {
      .module = module,
      .op = command->source_op,
      .error = LOOM_ERR_LOWERING_052,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params),
  };
  return iree_diagnostic_emit(emitter, &emission);
}

static iree_status_t loom_cmd_program_plan_copy_u32_table(
    const uint32_t* source, uint32_t count, iree_allocator_t allocator,
    uint32_t** out_table) {
  *out_table = NULL;
  if (count == 0) {
    return iree_ok_status();
  }
  iree_host_size_t byte_length = 0;
  if (!iree_host_size_checked_mul(count, sizeof(**out_table), &byte_length)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "command root index table is too large");
  }
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(allocator, byte_length, (void**)out_table));
  memcpy(*out_table, source, byte_length);
  return iree_ok_status();
}

// Validate command-specific storage constraints against the placement owners'
// completed rows. The scratch index borrows existing module storage and holds
// no facts or IR-derived analysis of its own.
static iree_status_t loom_cmd_program_plan_validate_timestamps(
    loom_module_t* module, const loom_cmd_schedule_plan_t* schedule,
    const loom_value_id_t* binding_values,
    const loom_cmd_buffer_binding_t* bindings, iree_host_size_t binding_count,
    const loom_cmd_buffer_range_t* ranges, iree_host_size_t range_count,
    loom_cmd_program_transient_requirement_t* transient,
    iree_diagnostic_emitter_t emitter, bool* out_valid) {
  *out_valid = true;
  loom_module_value_ordinal_scratch_acquire(module);
  for (iree_host_size_t i = 0; i < binding_count; ++i) {
    loom_module_value_ordinal_scratch_set(module, binding_values[i],
                                          (loom_value_ordinal_t)i);
  }
  for (iree_host_size_t i = 0; i < range_count; ++i) {
    loom_module_value_ordinal_scratch_set(
        module, ranges[i].source_value,
        (loom_value_ordinal_t)(binding_count + i));
  }

  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < schedule->command_count && *out_valid && iree_status_is_ok(status);
       ++i) {
    const loom_cmd_schedule_command_t* command = &schedule->commands[i];
    if (command->kind != LOOM_CMD_SCHEDULE_COMMAND_KIND_TIMESTAMP) {
      continue;
    }
    const loom_value_ordinal_t ordinal =
        loom_module_value_ordinal_scratch_lookup(module,
                                                 command->arguments.values[0]);
    iree_string_view_t requirement = iree_string_view_empty();
    if (ordinal == LOOM_VALUE_ORDINAL_INVALID) {
      requirement = IREE_SV("an exactly placed buffer range");
    } else {
      loom_cmd_buffer_binding_t target;
      if (ordinal < binding_count) {
        target = bindings[ordinal];
      } else {
        const loom_cmd_buffer_range_t range = ranges[ordinal - binding_count];
        target = (loom_cmd_buffer_binding_t){
            .role = range.role,
            .resource_index = range.resource_index,
            .byte_offset = range.byte_offset,
            .byte_length = range.byte_length,
        };
      }
      if (target.role == LOOM_CMD_BUFFER_ROLE_FIXED) {
        requirement = IREE_SV("writable invocation or transient storage");
      } else if (target.byte_offset % LOOM_CMD_PROGRAM_TIMESTAMP_ALIGNMENT !=
                     0 ||
                 target.byte_length < LOOM_CMD_PROGRAM_TIMESTAMP_BYTE_LENGTH) {
        requirement = IREE_SV("an aligned eight-byte destination");
      } else if (target.resource_index == transient->binding_index) {
        transient->minimum_alignment = iree_max(
            transient->minimum_alignment, LOOM_CMD_PROGRAM_TIMESTAMP_ALIGNMENT);
      }
    }
    if (!iree_string_view_is_empty(requirement)) {
      const loom_diagnostic_param_t params[] = {loom_param_string(requirement)};
      const loom_diagnostic_emission_t emission = {
          .module = module,
          .op = command->source_op,
          .error = LOOM_ERR_LOWERING_071,
          .params = params,
          .param_count = IREE_ARRAYSIZE(params),
      };
      *out_valid = false;
      status = iree_diagnostic_emit(emitter, &emission);
    }
  }
  for (iree_host_size_t i = 0; i < range_count; ++i) {
    loom_module_value_ordinal_scratch_clear(module, ranges[i].source_value);
  }
  for (iree_host_size_t i = 0; i < binding_count; ++i) {
    loom_module_value_ordinal_scratch_clear(module, binding_values[i]);
  }
  loom_module_value_ordinal_scratch_release(module);
  return status;
}

static iree_status_t loom_cmd_program_plan_build_lower_plan(
    loom_cmd_program_plan_t* plan, loom_module_t* plan_module,
    loom_op_t* root_program_op, const loom_cmd_schedule_plan_t* schedule,
    const loom_value_fact_table_t* source_facts,
    const loom_cmd_dispatch_count_t* dispatch_counts, uint32_t host_slot_count,
    const uint32_t* command_requirement_indices,
    loom_cmd_program_symbol_index_t* symbol_index,
    loom_cmd_program_issue_values_t* issue_values,
    iree_arena_allocator_t* scratch_arena,
    iree_diagnostic_emitter_t diagnostic_emitter, bool* out_valid,
    loom_cmd_parameter_requirement_table_t* out_parameters,
    loom_cmd_program_transient_requirement_t* out_transient,
    loom_cmd_lower_plan_t* out_lower_plan,
    uint32_t** out_entry_requirement_indices,
    uint32_t* out_entry_requirement_count) {
  *out_valid = false;
  *out_entry_requirement_indices = NULL;
  *out_entry_requirement_count = 0;
  if (schedule->command_count > UINT32_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "command root has too many issue commands");
  }

  loom_cmd_lower_dispatch_t* dispatches = NULL;
  loom_cmd_lower_dispatch_argument_t* arguments = NULL;
  uint32_t* entry_requirement_indices = NULL;
  if (schedule->command_count > 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(scratch_arena, schedule->command_count,
                                  sizeof(*dispatches), (void**)&dispatches));
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(scratch_arena, schedule->command_count,
                                  sizeof(*entry_requirement_indices),
                                  (void**)&entry_requirement_indices));
  }
  if (schedule->argument_value_count > 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(scratch_arena, schedule->argument_value_count,
                                  sizeof(*arguments), (void**)&arguments));
  }

  uint32_t entry_requirement_count = 0;
  bool has_timestamps = false;
  iree_host_size_t argument_offset = 0;
  for (iree_host_size_t i = 0; i < schedule->command_count; ++i) {
    const loom_cmd_schedule_command_t* command = &schedule->commands[i];
    if (command->kind == LOOM_CMD_SCHEDULE_COMMAND_KIND_TIMESTAMP) {
      has_timestamps = true;
      continue;
    }
    const loom_value_id_t* source_arguments = command->arguments.values;
    const uint16_t source_argument_count = command->arguments.count;
    IREE_ASSERT(loom_symbol_ref_is_valid(command->callee));
    IREE_ASSERT_EQ(command->callee.module_id, 0u);
    IREE_ASSERT_LT(command->callee.symbol_id, plan_module->symbols.count);
    const loom_op_t* declaration_op =
        plan_module->symbols.entries[command->callee.symbol_id].defining_op;
    uint32_t requirement_index = UINT32_MAX;
    if (command_requirement_indices != NULL) {
      requirement_index = command_requirement_indices[i];
    }
    if (requirement_index == UINT32_MAX) {
      if (command->source_arguments.count != command->arguments.count) {
        return iree_make_status(
            IREE_STATUS_FAILED_PRECONDITION,
            "staged pipeline launches require a source definition and a "
            "specialization request sink");
      }
      requirement_index = loom_cmd_program_plan_declaration_requirement(
          plan, symbol_index, command->callee, declaration_op);
    }

    const uint32_t root_entry_slot = loom_cmd_program_plan_root_entry_slot(
        symbol_index, requirement_index, entry_requirement_indices,
        &entry_requirement_count);

    loom_cmd_lower_dispatch_argument_t* dispatch_arguments =
        source_argument_count == 0 ? NULL : &arguments[argument_offset];
    uint32_t operand_value_count = 0;
    for (uint16_t argument_index = 0; argument_index < source_argument_count;
         ++argument_index) {
      const loom_value_id_t source_argument = source_arguments[argument_index];
      const loom_type_t source_type =
          loom_module_value_type(plan_module, source_argument);
      loom_cmd_program_argument_classification_t classification =
          LOOM_CMD_PROGRAM_ARGUMENT_CLASSIFICATION_OK;
      IREE_RETURN_IF_ERROR(loom_cmd_program_plan_classify_argument(
          plan_module, source_facts, source_argument, issue_values,
          scratch_arena, &dispatch_arguments[argument_index], &classification));
      if (classification != LOOM_CMD_PROGRAM_ARGUMENT_CLASSIFICATION_OK) {
        return loom_cmd_program_plan_emit_argument_error(
            plan_module, command, argument_index, source_type, classification,
            diagnostic_emitter);
      }
      operand_value_count +=
          dispatch_arguments[argument_index].kind ==
                  LOOM_CMD_LOWER_DISPATCH_ARGUMENT_KIND_BUFFER
              ? 3
              : 1;
    }
    argument_offset += source_argument_count;
    dispatches[i] = (loom_cmd_lower_dispatch_t){
        .executable_index = root_entry_slot,
        .entry_index = root_entry_slot,
        .arguments = dispatch_arguments,
        .argument_count = source_argument_count,
        .operand_value_count = operand_value_count,
    };
  }
  IREE_ASSERT_EQ(argument_offset, schedule->argument_value_count);

  const loom_func_like_t root_program =
      loom_func_like_cast(plan_module, root_program_op);
  uint16_t argument_count = 0;
  const loom_value_id_t* argument_values =
      loom_func_like_arg_ids(root_program, &argument_count);
  const int64_t specialization_count_i64 =
      loom_func_like_specialization_count(root_program);
  IREE_ASSERT_GE(specialization_count_i64, 0);
  IREE_ASSERT_LE(specialization_count_i64, argument_count);
  const uint16_t binding_count =
      argument_count - (uint16_t)specialization_count_i64;

  loom_cmd_buffer_binding_t* bindings = NULL;
  if (binding_count > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        scratch_arena, binding_count, sizeof(*bindings), (void**)&bindings));
  }
  loom_cmd_parameter_layout_t parameter_layout = {0};
  bool parameters_valid = false;
  IREE_RETURN_IF_ERROR(loom_cmd_parameter_layout_build(
      plan_module, root_program, source_facts, diagnostic_emitter,
      scratch_arena, plan->host_allocator, bindings, binding_count,
      out_parameters, &parameter_layout, &parameters_valid));
  if (!parameters_valid) {
    return iree_ok_status();
  }
  loom_cmd_transient_layout_t transient_layout = {0};
  bool transient_valid = false;
  IREE_RETURN_IF_ERROR(loom_cmd_transient_layout_build(
      plan_module, root_program, source_facts, schedule,
      parameter_layout.rebindable_binding_count, diagnostic_emitter,
      scratch_arena, &transient_layout, &transient_valid));
  if (!transient_valid) {
    return iree_ok_status();
  }

  iree_host_size_t buffer_range_count = 0;
  if (!iree_host_size_checked_add(parameter_layout.buffer_range_count,
                                  transient_layout.buffer_range_count,
                                  &buffer_range_count)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "command buffer range table is too large");
  }
  loom_cmd_buffer_range_t* buffer_ranges = NULL;
  if (buffer_range_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        scratch_arena, buffer_range_count, sizeof(*buffer_ranges),
        (void**)&buffer_ranges));
    if (parameter_layout.buffer_range_count != 0) {
      memcpy(buffer_ranges, parameter_layout.buffer_ranges,
             parameter_layout.buffer_range_count * sizeof(*buffer_ranges));
    }
    if (transient_layout.buffer_range_count != 0) {
      memcpy(buffer_ranges + parameter_layout.buffer_range_count,
             transient_layout.buffer_ranges,
             transient_layout.buffer_range_count * sizeof(*buffer_ranges));
    }
  }

  uint32_t* owned_entry_requirement_indices = NULL;
  if (has_timestamps) {
    bool timestamps_valid = false;
    IREE_RETURN_IF_ERROR(loom_cmd_program_plan_validate_timestamps(
        plan_module, schedule,
        binding_count ? argument_values + specialization_count_i64 : NULL,
        bindings, binding_count, buffer_ranges, buffer_range_count,
        &transient_layout.requirement, diagnostic_emitter, &timestamps_valid));
    if (!timestamps_valid) {
      return iree_ok_status();
    }
  }
  *out_transient = transient_layout.requirement;
  iree_status_t index_status = loom_cmd_program_plan_copy_u32_table(
      entry_requirement_indices, entry_requirement_count, plan->host_allocator,
      &owned_entry_requirement_indices);
  if (!iree_status_is_ok(index_status)) {
    return index_status;
  }

  const bool has_transient =
      transient_layout.requirement.binding_index != UINT32_MAX;
  // The host launch-count table follows every authored and transient root.
  const uint32_t launch_count_binding_index =
      host_slot_count == 0 ? UINT32_MAX
                           : parameter_layout.rebindable_binding_count +
                                 (has_transient ? 1u : 0u);
  *out_lower_plan = (loom_cmd_lower_plan_t){
      .bindings = bindings,
      .binding_count = binding_count,
      .buffer_ranges = buffer_ranges,
      .buffer_range_count = buffer_range_count,
      .abi_layout =
          {
              .fixed_buffer_count = parameter_layout.fixed_buffer_count,
              .rebindable_binding_count =
                  parameter_layout.rebindable_binding_count +
                  (has_transient ? 1u : 0u) + (host_slot_count != 0 ? 1u : 0u),
              .executable_count = entry_requirement_count,
              .entry_count = entry_requirement_count,
              .issue_value_count = (uint32_t)issue_values->count,
          },
      .schedule = schedule,
      .dispatch_counts = dispatch_counts,
      .launch_count_binding_index = launch_count_binding_index,
      .dispatches = dispatches,
  };
  *out_entry_requirement_indices = owned_entry_requirement_indices;
  *out_entry_requirement_count = entry_requirement_count;
  *out_valid = true;
  return iree_ok_status();
}

iree_status_t loom_cmd_program_plan_build_from_materialization(
    loom_link_plan_materialization_t* materialization,
    const loom_symbol_ref_t* program_refs, iree_host_size_t program_count,
    const loom_cmd_program_kernel_source_t* kernel_source,
    const loom_cmd_program_live_kernel_entry_validator_t*
        live_kernel_entry_validator,
    bool issue_scalars, const loom_pass_registry_t* pass_registry,
    const loom_cleanup_pattern_provider_set_t* cleanup_pattern_provider_set,
    iree_diagnostic_emitter_t diagnostic_emitter,
    iree_arena_block_pool_t* block_pool, iree_allocator_t host_allocator,
    bool* out_valid, loom_cmd_program_plan_t* out_plan) {
  IREE_ASSERT_ARGUMENT(materialization);
  IREE_ASSERT_ARGUMENT(materialization->module);
  IREE_ASSERT_ARGUMENT(program_refs);
  IREE_ASSERT_GT(program_count, 0u);
  IREE_ASSERT_ARGUMENT(pass_registry);
  IREE_ASSERT_ARGUMENT(cleanup_pattern_provider_set);
  IREE_ASSERT_ARGUMENT(block_pool);
  IREE_ASSERT_ARGUMENT(out_valid);
  IREE_ASSERT_ARGUMENT(out_plan);
  *out_valid = false;
  memset(out_plan, 0, sizeof(*out_plan));

  loom_module_t* plan_module = materialization->module;
  const loom_symbol_ref_t* configuration_functions =
      materialization->target_kernel_configurations.values;
  const iree_host_size_t configuration_function_count =
      materialization->target_kernel_configurations.count;
  *materialization = (loom_link_plan_materialization_t){0};

  loom_cmd_program_plan_t plan = {
      .host_allocator = host_allocator,
  };
  iree_arena_allocator_t scratch_arena;
  iree_arena_initialize(block_pool, &scratch_arena);

  loom_cmd_program_root_build_t* root_builds = NULL;
  iree_status_t status =
      iree_arena_allocate_array(&scratch_arena, program_count,
                                sizeof(*root_builds), (void**)&root_builds);
  if (iree_status_is_ok(status)) {
    memset(root_builds, 0, program_count * sizeof(*root_builds));
  }
  if (iree_status_is_ok(status)) {
    for (iree_host_size_t i = 0; i < program_count; ++i) {
      IREE_ASSERT(loom_symbol_ref_is_valid(program_refs[i]));
      IREE_ASSERT_EQ(program_refs[i].module_id, 0u);
      IREE_ASSERT_LT(program_refs[i].symbol_id, plan_module->symbols.count);
      loom_cmd_program_root_build_t* root = &root_builds[i];
      root->program_op =
          plan_module->symbols.entries[program_refs[i].symbol_id].defining_op;
      IREE_ASSERT(root->program_op != NULL);
      root->program = loom_func_like_cast(plan_module, root->program_op);
      IREE_ASSERT(loom_func_like_isa(root->program));
    }
  }

  loom_symbol_reference_table_t references = {0};
  loom_kernel_launch_resolution_t launch_resolution = {0};
  bool has_templates = false;
  bool valid = false;
  if (iree_status_is_ok(status)) {
    status = loom_symbol_reference_table_build(plan_module, &scratch_arena,
                                               &references);
  }
  if (iree_status_is_ok(status)) {
    has_templates = references.template_demands.count != 0 ||
                    references.template_provider_count != 0;
  }
  if (iree_status_is_ok(status)) {
    status = loom_kernel_resolve_launches(
        plan_module, &references, configuration_functions,
        configuration_function_count, diagnostic_emitter, &scratch_arena,
        &launch_resolution, &valid);
  }
  if (valid && iree_status_is_ok(status)) {
    status = loom_cmd_program_plan_normalize_roots(
        plan_module, pass_registry, cleanup_pattern_provider_set,
        diagnostic_emitter, block_pool, has_templates, &valid);
  }
  loom_value_fact_table_t source_facts = {0};
  if (valid && iree_status_is_ok(status)) {
    status = loom_value_fact_table_initialize(&source_facts, &scratch_arena,
                                              plan_module->values.count);
  }
  if (valid && iree_status_is_ok(status)) {
    loom_type_registry_configure_fact_context(&source_facts.context);
  }
  for (iree_host_size_t i = 0;
       valid && i < program_count && iree_status_is_ok(status); ++i) {
    status = loom_value_fact_table_compute(&source_facts, plan_module,
                                           root_builds[i].program);
  }

  loom_cmd_launch_count_realization_t launch_count_realization = {0};
  if (valid && iree_status_is_ok(status)) {
    loom_op_t** root_ops = NULL;
    status = iree_arena_allocate_array(&scratch_arena, program_count,
                                       sizeof(*root_ops), (void**)&root_ops);
    for (iree_host_size_t i = 0; i < program_count && iree_status_is_ok(status);
         ++i) {
      root_ops[i] = root_builds[i].program_op;
    }
    if (iree_status_is_ok(status)) {
      status = loom_cmd_launch_count_realize(
          plan_module, root_ops, program_count, &source_facts, issue_scalars,
          diagnostic_emitter, block_pool, &scratch_arena, &valid,
          &launch_count_realization);
    }
  }

  iree_host_size_t entry_requirement_capacity = 0;
  for (iree_host_size_t i = 0;
       valid && i < program_count && iree_status_is_ok(status); ++i) {
    loom_cmd_program_root_build_t* root = &root_builds[i];
    status = loom_cmd_schedule_plan_build(plan_module,
                                          loom_func_like_body(root->program),
                                          &scratch_arena, &root->schedule);
    if (iree_status_is_ok(status)) {
      if (root->schedule.command_count >
          (iree_host_size_t)UINT32_MAX - entry_requirement_capacity) {
        status =
            iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                             "command program roots have too many issue sites");
      } else {
        entry_requirement_capacity += root->schedule.command_count;
      }
    }
  }
  if (valid && iree_status_is_ok(status)) {
    status = loom_cmd_program_plan_validate_live_kernel_entries(
        plan_module, root_builds, program_count, entry_requirement_capacity,
        live_kernel_entry_validator, &scratch_arena, &valid);
  }

  if (valid && iree_status_is_ok(status) &&
      launch_count_realization.kernel_count != 0) {
    loom_value_fact_table_clear_scope(&source_facts);
    status =
        loom_value_fact_table_reserve(&source_facts, plan_module->values.count);
    for (iree_host_size_t i = 0; i < program_count && iree_status_is_ok(status);
         ++i) {
      status = loom_value_fact_table_compute(&source_facts, plan_module,
                                             root_builds[i].program);
    }
  }
  for (iree_host_size_t i = 0;
       valid && i < program_count && iree_status_is_ok(status); ++i) {
    loom_cmd_program_root_build_t* root = &root_builds[i];
    loom_cmd_issue_analysis_t issue_analysis;
    loom_cmd_issue_analysis_initialize(plan_module, root->program,
                                       &source_facts, &scratch_arena,
                                       &issue_analysis);
    status = loom_cmd_dispatch_count_table_build(
        plan_module, &root->schedule, &source_facts,
        issue_scalars ? &issue_analysis : NULL, diagnostic_emitter,
        &scratch_arena, &valid, &root->dispatch_counts, &root->host_slots);
    // Build the host function while the root facts still describe the
    // unlowered source; lowering replaces the counted SSA values.
    if (valid && iree_status_is_ok(status) &&
        root->host_slots.slot_count != 0) {
      status = loom_cmd_issue_program_initialize(&issue_analysis, block_pool,
                                                 host_allocator, &root->issue);
      if (iree_status_is_ok(status)) {
        status = loom_cmd_issue_program_add_function(
            &root->issue, &issue_analysis,
            IREE_SV(LOOM_CMD_ISSUE_PROGRAM_LAUNCH_COUNTS_FUNCTION),
            root->host_slots.values,
            (iree_host_size_t)root->host_slots.slot_count * 3);
      }
    }
  }

  loom_cmd_program_kernel_source_t projected_kernel_source = {0};
  const loom_cmd_program_kernel_source_t* effective_kernel_source = NULL;
  if (valid && iree_status_is_ok(status) && kernel_source != NULL) {
    projected_kernel_source = *kernel_source;
    if (kernel_source->provider.publish != NULL) {
      iree_host_size_t* projected_source_definitions = NULL;
      status =
          iree_arena_allocate_array(&scratch_arena, plan_module->symbols.count,
                                    sizeof(*projected_source_definitions),
                                    (void**)&projected_source_definitions);
      if (iree_status_is_ok(status)) {
        for (iree_host_size_t i = 0; i < plan_module->symbols.count; ++i) {
          projected_source_definitions[i] =
              LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL;
        }
        IREE_ASSERT_LE(kernel_source->source_definitions.count,
                       launch_resolution.entry_count);
        const iree_host_size_t source_symbol_count =
            kernel_source->source_definitions.count;
        for (iree_host_size_t source_symbol_id = 0;
             source_symbol_id < source_symbol_count; ++source_symbol_id) {
          loom_op_t* entry_op = launch_resolution.entry_ops[source_symbol_id];
          const iree_host_size_t source_definition =
              kernel_source->source_definitions.values[source_symbol_id];
          if (entry_op == NULL ||
              iree_any_bit_set(entry_op->flags, LOOM_OP_FLAG_DEAD) ||
              source_definition == LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL) {
            continue;
          }
          const loom_symbol_ref_t entry_ref =
              loom_func_like_callee(loom_func_like_cast(plan_module, entry_op));
          IREE_ASSERT(loom_symbol_ref_is_valid(entry_ref));
          IREE_ASSERT_EQ(entry_ref.module_id, 0u);
          IREE_ASSERT_LT(entry_ref.symbol_id, plan_module->symbols.count);
          projected_source_definitions[entry_ref.symbol_id] = source_definition;
        }
      }
      projected_kernel_source.source_definitions.values =
          projected_source_definitions;
      projected_kernel_source.source_definitions.count =
          plan_module->symbols.count;
    }
    effective_kernel_source = &projected_kernel_source;
  }
  if (valid && iree_status_is_ok(status) &&
      launch_count_realization.kernel_count != 0 &&
      (effective_kernel_source == NULL ||
       effective_kernel_source->sink.publish == NULL)) {
    status = iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "storage-backed launch counts require a kernel request sink");
  }

  if (valid && iree_status_is_ok(status)) {
    status = loom_cmd_program_plan_allocate_tables(
        program_count, entry_requirement_capacity, &plan);
  }
  if (valid && iree_status_is_ok(status) &&
      ((effective_kernel_source != NULL &&
        effective_kernel_source->provider.publish != NULL) ||
       launch_count_realization.kernel_count != 0)) {
    loom_cmd_program_kernel_site_root_t* kernel_site_roots = NULL;
    status = iree_arena_allocate_array(&scratch_arena, program_count,
                                       sizeof(*kernel_site_roots),
                                       (void**)&kernel_site_roots);
    for (iree_host_size_t i = 0; i < program_count && iree_status_is_ok(status);
         ++i) {
      kernel_site_roots[i].schedule = &root_builds[i].schedule;
      kernel_site_roots[i].requirement_indices = NULL;
      if (root_builds[i].schedule.command_count != 0) {
        status = iree_arena_allocate_array(
            &scratch_arena, root_builds[i].schedule.command_count,
            sizeof(*kernel_site_roots[i].requirement_indices),
            (void**)&kernel_site_roots[i].requirement_indices);
        if (iree_status_is_ok(status)) {
          memset(kernel_site_roots[i].requirement_indices, 0xFF,
                 root_builds[i].schedule.command_count *
                     sizeof(*kernel_site_roots[i].requirement_indices));
        }
      }
    }
    if (iree_status_is_ok(status) && effective_kernel_source != NULL &&
        effective_kernel_source->provider.publish != NULL) {
      status = loom_cmd_program_plan_publish_kernel_requests(
          &plan, plan_module, &source_facts, effective_kernel_source,
          kernel_site_roots, program_count, &scratch_arena, &valid);
    }
    if (valid && iree_status_is_ok(status) &&
        launch_count_realization.kernel_count != 0) {
      status = loom_cmd_program_plan_publish_generated_kernel_requests(
          &plan, plan_module, &launch_count_realization,
          effective_kernel_source->sink, kernel_site_roots, program_count,
          &scratch_arena);
    }
    for (iree_host_size_t i = 0; i < program_count && iree_status_is_ok(status);
         ++i) {
      root_builds[i].command_requirement_indices =
          kernel_site_roots[i].requirement_indices;
    }
  }
  loom_cmd_program_symbol_index_t symbol_index = {0};
  if (valid && iree_status_is_ok(status) && plan_module->symbols.count > 0) {
    status =
        iree_arena_allocate_array(&scratch_arena, plan_module->symbols.count,
                                  sizeof(*symbol_index.ordinal_by_symbol),
                                  (void**)&symbol_index.ordinal_by_symbol);
    if (iree_status_is_ok(status)) {
      memset(
          symbol_index.ordinal_by_symbol, 0xFF,
          plan_module->symbols.count * sizeof(*symbol_index.ordinal_by_symbol));
    }
  }
  for (iree_host_size_t i = 0;
       valid && i < program_count && iree_status_is_ok(status); ++i) {
    const loom_symbol_id_t symbol_id =
        loom_func_like_callee(root_builds[i].program).symbol_id;
    uint32_t canonical_root_ordinal = symbol_index.ordinal_by_symbol[symbol_id];
    if (canonical_root_ordinal == UINT32_MAX) {
      IREE_ASSERT_LT(i, UINT32_MAX);
      canonical_root_ordinal = (uint32_t)i;
      symbol_index.ordinal_by_symbol[symbol_id] = canonical_root_ordinal;
    }
    root_builds[i].canonical_root_ordinal = canonical_root_ordinal;
  }
  if (valid && iree_status_is_ok(status) && entry_requirement_capacity > 0) {
    status = iree_arena_allocate_array(
        &scratch_arena, entry_requirement_capacity,
        sizeof(*symbol_index.root_slot_by_requirement),
        (void**)&symbol_index.root_slot_by_requirement);
    if (iree_status_is_ok(status)) {
      status = iree_arena_allocate_array(
          &scratch_arena, entry_requirement_capacity,
          sizeof(*symbol_index.root_slot_generations),
          (void**)&symbol_index.root_slot_generations);
    }
    if (iree_status_is_ok(status)) {
      memset(symbol_index.root_slot_generations, 0,
             entry_requirement_capacity *
                 sizeof(*symbol_index.root_slot_generations));
    }
  }
  for (iree_host_size_t i = 0;
       valid && i < program_count && iree_status_is_ok(status); ++i) {
    loom_cmd_program_root_build_t* root = &root_builds[i];
    symbol_index.root_generation = i + 1;
    loom_cmd_issue_analysis_t issue_analysis;
    loom_cmd_issue_analysis_initialize(plan_module, root->program,
                                       &source_facts, &scratch_arena,
                                       &issue_analysis);
    loom_cmd_program_issue_values_t issue_values = {
        .analysis = issue_scalars ? &issue_analysis : NULL,
    };
    status = loom_cmd_program_plan_build_lower_plan(
        &plan, plan_module, root->program_op, &root->schedule, &source_facts,
        root->dispatch_counts, root->host_slots.slot_count,
        root->command_requirement_indices, &symbol_index, &issue_values,
        &scratch_arena, diagnostic_emitter, &valid, &root->parameters,
        &root->transient, &root->lower_plan, &root->entry_requirement_indices,
        &root->entry_requirement_count);
    // Scalar kernel arguments derived from issue scalars join the root's host
    // issue program while the source facts still describe them.
    if (valid && iree_status_is_ok(status) && issue_values.count != 0) {
      if (root->issue.module == NULL) {
        status = loom_cmd_issue_program_initialize(
            &issue_analysis, block_pool, host_allocator, &root->issue);
      }
      if (iree_status_is_ok(status)) {
        status = loom_cmd_issue_program_add_function(
            &root->issue, &issue_analysis,
            IREE_SV(LOOM_CMD_ISSUE_PROGRAM_ARGUMENTS_FUNCTION),
            issue_values.values, issue_values.count);
      }
    }
  }
  for (iree_host_size_t i = 0;
       valid && i < program_count && iree_status_is_ok(status); ++i) {
    loom_cmd_program_root_build_t* root = &root_builds[i];
    if (root->canonical_root_ordinal != i) {
      IREE_ASSERT_LT(root->canonical_root_ordinal, i);
      root->program_op = root_builds[root->canonical_root_ordinal].program_op;
      continue;
    }
    loom_op_t* lowered_root_function = NULL;
    status = loom_cmd_lower_program_to_low(plan_module, root->program_op,
                                           &root->lower_plan,
                                           &lowered_root_function);
    if (iree_status_is_ok(status)) {
      root->program_op = lowered_root_function;
    }
  }
  for (iree_host_size_t i = 0;
       valid && i < program_count && iree_status_is_ok(status); ++i) {
    const loom_cmd_lower_plan_t* lower_plan = &root_builds[i].lower_plan;
    loom_cmd_program_root_t* root = &plan.roots[i];
    if (lower_plan->binding_count > UINT32_MAX) {
      status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "command root has too many launch bindings");
      break;
    }
    root->launch_binding_count = (uint32_t)lower_plan->binding_count;
    if (lower_plan->binding_count != 0) {
      status = iree_allocator_malloc_array(
          host_allocator, lower_plan->binding_count,
          sizeof(*root->launch_bindings), (void**)&root->launch_bindings);
      if (iree_status_is_ok(status)) {
        for (iree_host_size_t j = 0; j < lower_plan->binding_count; ++j) {
          const loom_cmd_buffer_binding_t source = lower_plan->bindings[j];
          IREE_ASSERT_EQ(source.byte_offset, 0u);
          IREE_ASSERT_EQ(source.byte_length, UINT64_MAX);
          root->launch_bindings[j] = (loom_cmd_program_launch_binding_t){
              .role = (loom_cmd_program_buffer_role_t)source.role,
              .root_index = source.resource_index,
          };
        }
      }
    }
  }
  if (valid && iree_status_is_ok(status)) {
    plan.root_module = plan_module;
    plan_module = NULL;
    for (iree_host_size_t i = 0; i < program_count; ++i) {
      loom_cmd_program_root_t* root = &plan.roots[i];
      loom_cmd_program_root_build_t* build = &root_builds[i];
      root->function_op = build->program_op;
      root->abi_layout = build->lower_plan.abi_layout;
      root->entry_requirement_indices = build->entry_requirement_indices;
      root->entry_requirement_count = build->entry_requirement_count;
      root->parameters = build->parameters;
      root->transient = build->transient;
      root->launch_counts = (loom_cmd_program_launch_count_requirement_t){
          .binding_index = UINT32_MAX,
      };
      if (build->host_slots.slot_count != 0) {
        root->launch_counts = (loom_cmd_program_launch_count_requirement_t){
            .binding_index = build->lower_plan.launch_count_binding_index,
            .required_byte_length =
                (uint64_t)build->host_slots.slot_count *
                LOOM_CMD_PROGRAM_LAUNCH_COUNT_TUPLE_BYTE_LENGTH,
            .minimum_alignment = LOOM_CMD_PROGRAM_LAUNCH_COUNT_TUPLE_ALIGNMENT,
        };
      }
      root->issue = build->issue;
      build->issue = (loom_cmd_issue_program_t){0};
      build->entry_requirement_indices = NULL;
      build->entry_requirement_count = 0;
      memset(&build->parameters, 0, sizeof(build->parameters));
    }
  }

  if (root_builds) {
    for (iree_host_size_t i = 0; i < program_count; ++i) {
      loom_cmd_issue_program_deinitialize(&root_builds[i].issue);
      loom_cmd_parameter_requirement_table_deinitialize(
          &root_builds[i].parameters, host_allocator);
      iree_allocator_free(host_allocator,
                          root_builds[i].entry_requirement_indices);
    }
  }
  if (plan_module) {
    loom_module_free(plan_module);
  }
  loom_cmd_launch_count_realization_deinitialize(&launch_count_realization);
  iree_arena_deinitialize(&scratch_arena);
  if (iree_status_is_ok(status) && valid) {
    *out_valid = true;
    *out_plan = plan;
  } else {
    loom_cmd_program_plan_deinitialize(&plan);
  }
  return status;
}

void loom_cmd_program_plan_deinitialize(loom_cmd_program_plan_t* plan) {
  if (!plan) {
    return;
  }
  for (iree_host_size_t i = 0; i < plan->root_count; ++i) {
    loom_cmd_issue_program_deinitialize(&plan->roots[i].issue);
    loom_cmd_parameter_requirement_table_deinitialize(
        &plan->roots[i].parameters, plan->host_allocator);
    iree_allocator_free(plan->host_allocator, plan->roots[i].launch_bindings);
    iree_allocator_free(plan->host_allocator,
                        plan->roots[i].entry_requirement_indices);
  }
  iree_allocator_free(plan->host_allocator, plan->entry_requirements);
  iree_allocator_free(plan->host_allocator, plan->roots);
  if (plan->root_module) {
    loom_module_free(plan->root_module);
  }
  memset(plan, 0, sizeof(*plan));
}
