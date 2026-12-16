// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/transforms/pipeline/component_functions.h"

#include "iree/math/float_bits.h"
#include "loom/analysis/symbol_facts.h"
#include "loom/codegen/low/transforms/pipeline/target_legalize.h"
#include "loom/ir/module.h"
#include "loom/ir/structural_hash.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/func_symbol_facts.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/vector/scalarization.h"
#include "loom/pass/value_facts.h"
#include "loom/target/function_contract.h"
#include "loom/target/pass_environment.h"
#include "loom/transforms/math/legalize.h"
#include "loom/util/fact_table.h"

struct loom_low_component_function_t {
  // Original operation supplies immutable attributes, flags, and location.
  const loom_op_t* op;
  // Execution context whose internal ABI applies to the scalar definition.
  const loom_low_source_selection_t* caller;
  // Element shared by every operand and the single result.
  loom_scalar_type_t element;
  // Bit i denotes a finite floating input known to be identical at every
  // coordinate. All other inputs use the corresponding scalar argument.
  uint8_t constant_mask;
  // Binary64 endpoint bits of known inputs, including their zero signs.
  uint64_t constant_bits[3];
  // Symbol resolved after source planning and borrowed by instruction plans.
  loom_symbol_ref_t symbol;
};

typedef struct loom_low_component_probe_t {
  // Stable rows indexed by the interning table.
  loom_low_component_function_t* const* rows;
  // Requested specialization.
  loom_low_component_function_t key;
} loom_low_component_probe_t;

// Each refined target context has a compilation-local ordinal. Standalone
// target-bound IR instead names its context by the authored target symbol.
static uint32_t loom_low_component_scope(
    const loom_low_source_selection_t* selection) {
  const loom_target_function_version_t* version =
      loom_target_function_version_const_cast(selection->version_handle);
  return version ? version->target_context_ordinal
                 : UINT32_C(0x10000) + selection->target_ref.symbol_id;
}

static bool loom_low_component_equal(const void* user_data, uint32_t index) {
  const loom_low_component_probe_t* probe = user_data;
  const loom_low_component_function_t* row = probe->rows[index];
  const loom_op_t* op = probe->key.op;
  if (row->op->kind != op->kind ||
      row->op->instance_flags != op->instance_flags ||
      row->constant_mask != probe->key.constant_mask ||
      (row->constant_mask &&
       memcmp(row->constant_bits, probe->key.constant_bits,
              sizeof(row->constant_bits)) != 0) ||
      row->element != probe->key.element ||
      loom_low_component_scope(row->caller) !=
          loom_low_component_scope(probe->key.caller)) {
    return false;
  }
  for (uint8_t i = 0; i < op->attribute_count; ++i) {
    if (!loom_attribute_equal(&loom_op_const_attrs(op)[i],
                              &loom_op_const_attrs(row->op)[i])) {
      return false;
    }
  }
  return true;
}

iree_status_t loom_low_component_functions_request(
    void* user_data, loom_low_lower_context_t* context, const loom_op_t* op,
    const loom_symbol_ref_t** out_symbol) {
  loom_low_component_functions_t* functions = user_data;
  if (!functions->index.count) {
    IREE_RETURN_IF_ERROR(
        loom_intern_table_initialize(functions->arena, 0, &functions->index));
  }
  const loom_scalar_type_t element = loom_type_element_type(
      loom_module_value_type(loom_low_lower_context_module(context),
                             loom_op_const_results(op)[0]));
  loom_low_component_probe_t key = {
      .rows = functions->functions,
      .key = {.op = op, .caller = functions->caller, .element = element},
  };
  uint32_t hash = loom_structural_hash_mix_u32(
      loom_low_component_scope(functions->caller),
      (uint32_t)op->kind << 16 | (uint32_t)op->instance_flags << 8 | element);
  // A fragment retains the numeric envelope of its elements alongside the
  // layout. Keep point intervals visible to ordinary scalar specialization
  // (for example fixed powers) without visiting the source definitions.
  const loom_value_fact_table_t* facts =
      loom_low_lower_context_fact_table(context);
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    const loom_value_facts_t input =
        loom_value_fact_table_lookup(facts, loom_op_const_operands(op)[i]);
    if (loom_value_facts_is_float(input) && loom_value_facts_is_finite(input) &&
        input.range_lo == input.range_hi) {
      key.key.constant_mask |= 1u << i;
      key.key.constant_bits[i] = (uint64_t)input.range_lo;
      hash = loom_structural_hash_mix_u64(hash, key.key.constant_bits[i]);
    }
  }
  hash = loom_structural_hash_mix_u32(hash, key.key.constant_mask);
  for (uint8_t i = 0; i < op->attribute_count; ++i) {
    hash = loom_structural_hash_mix_u32(
        hash, loom_attribute_hash(&loom_op_const_attrs(op)[i]));
  }
  loom_intern_probe_t probe = loom_intern_table_probe(
      &functions->index, hash, loom_low_component_equal, &key);
  if (probe.index == UINT32_MAX) {
    IREE_RETURN_IF_ERROR(loom_intern_table_reserve_insert(
        functions->arena, &functions->index, hash, 1, &probe.slot));
    const iree_host_size_t count = functions->index.count;
    if (count == functions->capacity) {
      IREE_RETURN_IF_ERROR(iree_arena_grow_array(
          functions->arena, count, count + 1, sizeof(*functions->functions),
          &functions->capacity, (void**)&functions->functions));
    }
    loom_low_component_function_t* function = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate(
        functions->arena, sizeof(*function), (void**)&function));
    *function = key.key;
    functions->functions[count] = function;
    probe.index = (uint32_t)count;
    loom_intern_table_insert(&functions->index, probe.slot, hash, probe.index);
  }
  *out_symbol = &functions->functions[probe.index]->symbol;
  return iree_ok_status();
}

static iree_status_t loom_low_component_build(
    loom_module_t* module, loom_low_component_function_t* function,
    uint32_t* next_name, loom_op_t** out_definition) {
  // A freshly interned spelling cannot name an existing symbol.
  const iree_host_size_t first_unused_name = module->strings.count;
  loom_string_id_t name;
  do {
    char buffer[48];
    int length = iree_snprintf(buffer, sizeof(buffer),
                               "__loom_component_%" PRIu32, (*next_name)++);
    IREE_RETURN_IF_ERROR(loom_module_intern_string(
        module, iree_make_string_view(buffer, length), &name));
  } while (name < first_unused_name);
  IREE_RETURN_IF_ERROR(
      loom_module_add_symbol(module, name, &function->symbol.symbol_id));

  const loom_op_t* op = function->op;
  const loom_type_t scalar = loom_type_scalar(function->element);
  const loom_type_t types[] = {scalar, scalar, scalar};
  loom_builder_t builder;
  loom_builder_initialize(module, &module->arena, loom_module_block(module),
                          &builder);
  const loom_symbol_ref_t target = function->caller->target_ref;
  loom_func_def_build_flags_t flags =
      LOOM_FUNC_DEF_BUILD_FLAG_HAS_EFFECT_CONTRACT |
      LOOM_FUNC_DEF_BUILD_FLAG_HAS_INLINE_POLICY;
  if (loom_symbol_ref_is_valid(target)) {
    flags |= LOOM_FUNC_DEF_BUILD_FLAG_HAS_TARGET;
  }
  IREE_RETURN_IF_ERROR(loom_func_def_build(
      &builder, flags, 0, 0, 0, 0, LOOM_CALLABLE_EFFECT_CONTRACT_PURE, 0,
      LOOM_INLINE_POLICY_INLINE, target, loom_attr_absent(), 0,
      loom_named_attr_slice_empty(), LOOM_STRING_ID_INVALID,
      loom_named_attr_slice_empty(), function->symbol, types, op->operand_count,
      iree_const_byte_span_empty(), &scalar, 1, NULL, 0,
      (loom_parameterized_attr_array_t){0}, NULL, 0, op->location,
      out_definition));
  loom_region_t* body = loom_func_def_body(*out_definition);
  loom_builder_enter_region(&builder, *out_definition, body);
  loom_value_id_t arguments[IREE_ARRAYSIZE(types)];
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    arguments[i] = loom_region_entry_arg_id(body, i);
    if (function->constant_mask & (1u << i)) {
      loom_op_t* constant = NULL;
      IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
          &builder,
          loom_attr_f64(iree_math_f64_from_bits(function->constant_bits[i])),
          scalar, op->location, &constant));
      arguments[i] = loom_op_results(constant)[0];
    }
  }
  loom_value_id_t result;
  IREE_RETURN_IF_ERROR(loom_vector_build_scalar_lane(
      &builder, loom_vector_scalarization_lookup(op->kind)->lane_op_kind,
      op->instance_flags, arguments, op->operand_count, loom_op_const_attrs(op),
      op->attribute_count, &scalar, 1, op->location, &result));
  loom_op_t* return_op = NULL;
  return loom_func_return_build(&builder, &result, 1, op->location, &return_op);
}

// The implementation inherits the caller's device and configuration. It
// has a scalar return even when the caller uses the HAL kernel entry ABI.
static iree_status_t loom_low_component_materialize(
    loom_pass_t* pass, loom_module_t* module,
    const loom_low_lower_options_t* options,
    loom_low_component_function_t* function, uint32_t* next_name,
    loom_symbol_fact_table_t* symbols, iree_arena_allocator_t* arena,
    bool* out_rejected) {
  loom_op_t* definition = NULL;
  IREE_RETURN_IF_ERROR(
      loom_low_component_build(module, function, next_name, &definition));
  const loom_symbol_facts_base_t* symbol_facts = NULL;
  IREE_RETURN_IF_ERROR(loom_symbol_fact_table_lookup(
      symbols, module, function->symbol.symbol_id, &symbol_facts));
  const loom_func_symbol_facts_t* facts =
      loom_func_symbol_facts_cast(symbol_facts);

  const loom_low_source_selection_t* caller = function->caller;
  const loom_target_function_version_t* parent =
      loom_target_function_version_const_cast(caller->version_handle);
  const loom_target_facts_t* target =
      parent ? parent->resolved_target.facts : caller->target_facts;
  loom_function_version_owner_t* owner =
      loom_target_pass_capability_function_version_owner(
          loom_target_pass_capability_from_pass(pass));
  loom_low_source_selection_t selection = {
      .kind = LOOM_LOW_SOURCE_SELECTION_FUNCTION,
      .func = loom_func_like_cast(module, definition),
      .function_name = facts->name,
      .target_source = caller->target_source,
      .target_ref = caller->target_ref,
      .policy = caller->policy,
  };
  bool valid = false;
  IREE_RETURN_IF_ERROR(loom_target_function_contract_refine_internal_facts(
      module, facts, loom_target_facts_identity_name(target), target,
      pass->diagnostic_emitter, owner ? owner->arena : arena, &valid,
      &selection.target_facts));
  IREE_ASSERT(valid, "private scalar function has no ABI overrides");

  int64_t rewritten;
  IREE_RETURN_IF_ERROR(loom_math_legalize_function(
      pass, module, selection.func, selection.target_facts, 0, &rewritten));
  if (loom_pass_has_error_diagnostics(pass)) {
    *out_rejected = true;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_low_target_legalize_private_function(
      pass, module, &selection, options, arena, out_rejected));
  if (*out_rejected || loom_pass_has_error_diagnostics(pass)) {
    *out_rejected = true;
    return iree_ok_status();
  }

  loom_low_lower_options_t lower_options = *options;
  lower_options.target_ref = selection.target_ref;
  lower_options.target_facts = selection.target_facts;
  lower_options.policy = selection.policy;
  lower_options.source_has_direct_callers = true;
  IREE_RETURN_IF_ERROR(loom_pass_value_facts_acquire(
      pass, module,
      loom_pass_value_fact_scope_conditioned_function_for_target(
          selection.func, selection.target_facts),
      &lower_options.fact_table));
  loom_low_lower_result_t result = {0};
  iree_status_t status =
      loom_low_lower_function(module, selection.func, &lower_options, &result);
  loom_pass_value_fact_owner_invalidate(pass->value_facts);
  *out_rejected = result.error_count != 0;
  if (iree_status_is_ok(status) && !*out_rejected && parent) {
    loom_target_function_version_t* version = NULL;
    status =
        iree_arena_allocate(owner->arena, sizeof(*version), (void**)&version);
    if (iree_status_is_ok(status)) {
      *version = (loom_target_function_version_t){
          .base = {.type = &loom_target_function_version_type,
                   .function = loom_func_like_cast(module, result.low_func_op)},
          .resolved_target = parent->resolved_target,
          .target_context_ordinal = parent->target_context_ordinal,
          .function_target_facts = selection.target_facts,
      };
      status = loom_function_version_owner_append(owner, &version->base);
    }
  }
  loom_low_lower_result_deinitialize(&result);
  return status;
}

iree_status_t loom_low_component_functions_materialize(
    loom_low_component_functions_t* functions, loom_pass_t* pass,
    loom_module_t* module, const loom_low_lower_options_t* options,
    bool* out_rejected) {
  loom_symbol_fact_table_t symbols;
  loom_symbol_fact_table_initialize(&symbols, functions->arena);
  uint32_t next_name = 0;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < functions->index.count &&
                               iree_status_is_ok(status) && !*out_rejected;
       ++i) {
    status = loom_low_component_materialize(
        pass, module, options, functions->functions[i], &next_name, &symbols,
        functions->arena, out_rejected);
  }
  return status;
}
