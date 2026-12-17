// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/library/elementwise.h"

#include <inttypes.h>

#include "loom/format/bytecode/reader.h"
#include "loom/ir/module.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/rewrite/materialize.h"
#include "loom/rewrite/rewriter.h"

iree_status_t loom_math_source_new_symbol(
    loom_module_t* module, loom_target_math_source_cache_t* functions,
    loom_symbol_ref_t* out_symbol) {
  loom_string_id_t name_id = LOOM_STRING_ID_INVALID;
  do {
    char buffer[48];
    const int length =
        iree_snprintf(buffer, sizeof(buffer), "__loom_math_%" PRIu32,
                      functions->next_suffix++);
    IREE_RETURN_IF_ERROR(loom_module_intern_string(
        module, iree_make_string_view(buffer, length), &name_id));
  } while (loom_module_find_symbol(module, name_id) != LOOM_SYMBOL_ID_INVALID);
  *out_symbol = (loom_symbol_ref_t){.module_id = 0};
  return loom_module_add_symbol(module, name_id, &out_symbol->symbol_id);
}

// The tile's native call boundary owns exactly one copy of each software
// operation. Preserve it through inlining, even for a one-operation source
// body: a correctly rounded product expands during target lowering.
iree_status_t loom_math_begin_private_function(
    loom_module_t* module, loom_target_math_source_cache_t* functions,
    loom_type_t type, loom_callable_effect_contract_t effects,
    uint16_t argument_count, loom_location_id_t location,
    loom_builder_t* builder, loom_symbol_ref_t* out_symbol,
    loom_region_t** out_body) {
  IREE_RETURN_IF_ERROR(
      loom_math_source_new_symbol(module, functions, out_symbol));
  loom_builder_restore(builder,
                       (loom_builder_ip_t){.block = loom_module_block(module)});
  const loom_type_t types[] = {type, type, type};
  loom_op_t* function = NULL;
  IREE_RETURN_IF_ERROR(loom_func_def_build(
      builder,
      LOOM_FUNC_DEF_BUILD_FLAG_HAS_EFFECT_CONTRACT |
          LOOM_FUNC_DEF_BUILD_FLAG_HAS_INLINE_POLICY,
      0, 0, 0, 0, effects, 0, LOOM_INLINE_POLICY_NOINLINE,
      loom_symbol_ref_null(), loom_attr_absent(), 0,
      loom_named_attr_slice_empty(), LOOM_STRING_ID_INVALID,
      loom_named_attr_slice_empty(), *out_symbol, types, argument_count,
      iree_const_byte_span_empty(), &type, 1, NULL, 0,
      (loom_parameterized_attr_array_t){0}, NULL, 0, location, &function));
  *out_body = loom_func_def_body(function);
  loom_builder_enter_region(builder, function, *out_body);
  return iree_ok_status();
}

// The private module owns exactly one definition. Cloning its declaration and
// body together keeps its visibility, signature, and effects source-authored.
static iree_status_t loom_math_remap_library_symbol(
    void* user_data, const loom_module_t* source_module,
    loom_module_t* target_module, loom_symbol_ref_t source_ref,
    loom_symbol_ref_t* out_target_ref) {
  *out_target_ref = *(const loom_symbol_ref_t*)user_data;
  return iree_ok_status();
}

static iree_status_t loom_math_library_location(void* user_data,
                                                const loom_op_t* source_op,
                                                loom_op_t* target_op) {
  target_op->location = *(const loom_location_id_t*)user_data;
  return iree_ok_status();
}

iree_status_t loom_math_source_clone_scalar(
    loom_module_t* module, loom_target_math_source_cache_t* functions,
    iree_const_byte_span_t bytecode, loom_location_id_t location,
    iree_arena_allocator_t* arena, loom_symbol_ref_t* out_scalar) {
  loom_module_t* source = NULL;
  loom_bytecode_read_result_t result;
  const loom_bytecode_read_options_t options = {0};
  IREE_RETURN_IF_ERROR(loom_bytecode_read_module(
      bytecode, IREE_SV("math library"), module->context,
      module->arena.block_pool, &options, module->host_allocator, &result,
      &source));
  IREE_ASSERT(source && !result.error_count && source->symbols.count == 1);
  const loom_ir_remap_options_t clone_options = {
      .remap_symbol = {.fn = loom_math_remap_library_symbol,
                       .user_data = out_scalar},
      .value_map_kind = LOOM_IR_REMAP_VALUE_MAP_SOURCE_INDEXED,
      .clone_observer = {.fn = loom_math_library_location,
                         .user_data = &location},
  };
  loom_ir_remap_t remap;
  iree_status_t status =
      loom_math_source_new_symbol(module, functions, out_scalar);
  if (iree_status_is_ok(status)) {
    status =
        loom_ir_remap_initialize(source, module, arena, &clone_options, &remap);
  }
  if (iree_status_is_ok(status)) {
    loom_builder_t builder;
    loom_builder_initialize(module, &module->arena, loom_module_block(module),
                            &builder);
    loom_op_t* function = NULL;
    status = loom_ir_clone_op(&builder, source->symbols.entries[0].defining_op,
                              &remap, &function);
  }
  loom_module_free(source);
  return status;
}

// The scalar declaration owns the complete list of homogeneous results.
static iree_status_t loom_math_elementwise_call(
    loom_builder_t* builder, loom_symbol_ref_t callee,
    const loom_value_id_t* operands, uint16_t operand_count, loom_type_t type,
    uint16_t result_count, loom_location_id_t location, loom_op_t** out_call) {
  const loom_type_t types[] = {type, type};
  IREE_RETURN_IF_ERROR(loom_func_call_build(
      builder, LOOM_FUNC_CALL_BUILD_FLAG_HAS_EFFECT_CONTRACT,
      LOOM_CALLABLE_EFFECT_CONTRACT_READONLY, 0, 0, callee, operands,
      operand_count, types, result_count, NULL, 0, location, out_call));
  // These closed numerical functions and their vector adapters read at most
  // immutable tables. They are published after boundary refinement.
  loom_module_refine_op_read_spaces(
      *out_call, 1u << LOOM_VALUE_FACT_MEMORY_SPACE_CONSTANT);
  return iree_ok_status();
}

static iree_status_t loom_math_elementwise_vector_function(
    loom_module_t* module, loom_target_math_source_cache_t* functions,
    loom_target_math_source_id_t definition, loom_type_t flat_type,
    uint16_t lane_count, uint16_t operand_count, uint16_t result_count,
    loom_location_id_t location, iree_arena_allocator_t* arena,
    loom_symbol_ref_t* out_symbol) {
  // The ordinal map accepts 24-bit keys. The shape occupies the low 16.
  static_assert(LOOM_TARGET_MATH_SOURCE_COUNT <= 256,
                "math source key exceeds 24 bits");
  const uint32_t key = ((uint32_t)definition << 16) | lane_count;
  const loom_symbol_ref_t scalar_symbol = functions->scalars[definition];
  uint32_t symbol_id = 0;
  if (loom_ordinal_map_lookup(&functions->vectors, 0, key, &symbol_id)) {
    *out_symbol = (loom_symbol_ref_t){.module_id = 0, .symbol_id = symbol_id};
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_math_source_new_symbol(module, functions, out_symbol));
  loom_builder_t builder;
  loom_builder_initialize(module, &module->arena, loom_module_block(module),
                          &builder);
  const loom_type_t types[] = {flat_type, flat_type, flat_type};
  loom_op_t* function = NULL;
  IREE_RETURN_IF_ERROR(loom_func_def_build(
      &builder, LOOM_FUNC_DEF_BUILD_FLAG_HAS_EFFECT_CONTRACT, 0, 0, 0, 0,
      LOOM_CALLABLE_EFFECT_CONTRACT_READONLY, 0, 0, loom_symbol_ref_null(),
      loom_attr_absent(), 0, loom_named_attr_slice_empty(),
      LOOM_STRING_ID_INVALID, loom_named_attr_slice_empty(), *out_symbol, types,
      operand_count, iree_const_byte_span_empty(), types, result_count, NULL, 0,
      (loom_parameterized_attr_array_t){0}, NULL, 0, location, &function));
  loom_region_t* body = loom_func_def_body(function);
  loom_builder_enter_region(&builder, function, body);
  const loom_type_t scalar =
      loom_type_scalar(loom_type_element_type(flat_type));
  loom_value_id_t* elements = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(arena, (size_t)result_count * lane_count,
                                sizeof(*elements), (void**)&elements));
  for (uint32_t lane = 0; lane < lane_count; ++lane) {
    const int64_t index = lane;
    loom_value_id_t operands[3];
    for (uint16_t arg = 0; arg < operand_count; ++arg) {
      loom_op_t* extract = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_extract_build(
          &builder, loom_region_entry_arg_id(body, arg), NULL, 0, &index, 1,
          scalar, location, &extract));
      operands[arg] = loom_vector_extract_result(extract);
    }
    loom_op_t* call = NULL;
    IREE_RETURN_IF_ERROR(loom_math_elementwise_call(
        &builder, scalar_symbol, operands, operand_count, scalar, result_count,
        location, &call));
    for (uint16_t result = 0; result < result_count; ++result) {
      elements[(size_t)result * lane_count + lane] =
          loom_op_results(call)[result];
    }
  }
  loom_value_id_t results[2];
  for (uint16_t projection = 0; projection < result_count; ++projection) {
    loom_op_t* vector = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_from_elements_build(
        &builder, elements + projection * lane_count, lane_count, flat_type,
        location, &vector));
    results[projection] = loom_vector_from_elements_result(vector);
  }
  loom_op_t* return_op = NULL;
  IREE_RETURN_IF_ERROR(loom_func_return_build(&builder, results, result_count,
                                              location, &return_op));
  return loom_ordinal_map_insert(&functions->vectors, 0, key,
                                 out_symbol->symbol_id);
}

iree_status_t loom_math_apply_elementwise(
    loom_module_t* module, loom_target_math_source_cache_t* functions,
    loom_builder_t* builder, loom_target_math_source_id_t definition,
    const loom_value_id_t* source_operands, uint16_t operand_count,
    loom_type_t type, uint16_t lane_count, loom_math_call_result_t result,
    loom_location_id_t location, iree_arena_allocator_t* arena,
    loom_value_id_t* out_value) {
  loom_value_id_t operands[3];
  memcpy(operands, source_operands, operand_count * sizeof(*operands));
  const loom_symbol_ref_t scalar = functions->scalars[definition];
  const uint16_t result_count =
      module->symbols.entries[scalar.symbol_id].defining_op->result_count;
  loom_symbol_ref_t callee = scalar;
  loom_type_t call_type = type;
  bool reshape = false;
  if (loom_type_is_vector(type)) {
    call_type = loom_type_shaped_1d(
        LOOM_TYPE_VECTOR, loom_type_element_type(type), lane_count, 0);
    reshape = !loom_type_equal(type, call_type);
    IREE_RETURN_IF_ERROR(loom_math_elementwise_vector_function(
        module, functions, definition, call_type, lane_count, operand_count,
        result_count, location, arena, &callee));
    if (reshape) {
      for (uint16_t arg = 0; arg < operand_count; ++arg) {
        loom_op_t* flat = NULL;
        IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(
            builder, operands[arg], type, call_type, location, &flat));
        operands[arg] = loom_vector_bitcast_result(flat);
      }
    }
  }
  loom_op_t* call = NULL;
  IREE_RETURN_IF_ERROR(
      loom_math_elementwise_call(builder, callee, operands, operand_count,
                                 call_type, result_count, location, &call));
  loom_value_id_t value;
  if (result == LOOM_MATH_CALL_QUOTIENT) {
    // Consume both outputs of one reduction before rounding the result or
    // restoring the caller's shape.
    loom_op_t* quotient = NULL;
    IREE_RETURN_IF_ERROR(loom_builder_build_binary_op(
        builder,
        loom_type_is_vector(call_type) ? LOOM_OP_VECTOR_DIVF
                                       : LOOM_OP_SCALAR_DIVF,
        0, loom_op_results(call)[0], loom_op_results(call)[1], call_type,
        location, &quotient));
    value = loom_op_results(quotient)[0];
  } else {
    value = loom_op_results(call)[result];
  }
  if (reshape) {
    loom_op_t* cast = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(builder, value, call_type,
                                                   type, location, &cast));
    value = loom_vector_bitcast_result(cast);
  }
  *out_value = value;
  return iree_ok_status();
}

iree_status_t loom_math_materialize_elementwise(
    loom_pass_t* pass, loom_rewriter_t* rewriter,
    loom_target_math_source_cache_t* functions, loom_op_t* op,
    const loom_target_math_source_binding_t* binding,
    iree_const_byte_span_t bytecode, loom_math_publish_source_fn_t publish) {
  loom_module_t* module = rewriter->module;
  const loom_location_id_t location = op->location;
  const uint16_t operand_count = op->operand_count;
  const loom_value_id_t* operands = loom_op_const_operands(op);
  loom_symbol_ref_t* scalar = &functions->scalars[binding->definition];
  if (!loom_symbol_ref_is_valid(*scalar)) {
    IREE_RETURN_IF_ERROR(
        publish(module, functions, bytecode, location, pass->arena, scalar));
  }
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_builder_set_before(&rewriter->builder, op);
  const loom_math_call_result_t result =
      binding->query.math_op == LOOM_TARGET_MATH_OP_TANF
          ? LOOM_MATH_CALL_QUOTIENT
      : binding->query.math_op == LOOM_TARGET_MATH_OP_COSF
          ? LOOM_MATH_CALL_SECOND
          : LOOM_MATH_CALL_FIRST;
  loom_value_id_t value;
  IREE_RETURN_IF_ERROR(loom_math_apply_elementwise(
      module, functions, &rewriter->builder, binding->definition, operands,
      operand_count, binding->query.value_type, binding->lane_count, result,
      location, pass->arena, &value));
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &value, 1, checkpoint));
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, &value, 1);
}

iree_status_t loom_math_materialize_embedded(
    loom_pass_t* pass, loom_rewriter_t* rewriter,
    loom_target_math_source_cache_t* functions, loom_op_t* op,
    const loom_target_math_source_binding_t* binding,
    iree_const_byte_span_t bytecode) {
  return loom_math_materialize_elementwise(pass, rewriter, functions, op,
                                           binding, bytecode,
                                           loom_math_source_clone_scalar);
}
