// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/emit/spirv/function_emitter.h"

#include "loom/codegen/low/function.h"
#include "loom/ir/context.h"
#include "loom/ir/local_value_domain.h"
#include "loom/ir/module.h"
#include "loom/ir/types.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/spirv/descriptors/descriptors.h"
#include "loom/target/arch/spirv/packet_rows.h"
#include "loom/target/arch/spirv/scalar_types.h"
#include "loom/target/emit/spirv/binary_format.h"
#include "loom/target/emit/spirv/component_math.h"
#include "loom/target/emit/spirv/function_atomic.h"
#include "loom/target/emit/spirv/function_control.h"
#include "loom/target/emit/spirv/function_memory.h"
#include "loom/target/emit/spirv/module_abi.h"
#include "loom/target/emit/spirv/module_instructions.h"
#include "loom/target/emit/spirv/module_selection.h"
#include "loom/target/emit/spirv/module_storage.h"
#include "loom/target/emit/spirv/module_types.h"
#include "loom/target/emit/spirv/module_values.h"
#include "loom/target/math_policy.h"
#include "loom/target/types.h"

iree_status_t loom_spirv_emit_label_id(loom_spirv_emit_state_t* state,
                                       uint32_t label_id) {
  const uint32_t operands[] = {label_id};
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      LOOM_SPIRV_OP_LABEL, operands, IREE_ARRAYSIZE(operands)));
  state->current_label_id = label_id;
  state->block_uniform_zero_id = 0;
  return iree_ok_status();
}

static iree_string_view_t loom_spirv_emit_string_or_empty(
    const loom_module_t* module, loom_string_id_t string_id) {
  if (string_id == LOOM_STRING_ID_INVALID ||
      string_id >= module->strings.count) {
    return iree_string_view_empty();
  }
  return loom_string_table_get(&module->strings, string_id);
}

static iree_string_view_t loom_spirv_emit_symbol_name(
    const loom_module_t* module, loom_symbol_ref_t symbol_ref) {
  if (!loom_symbol_ref_is_valid(symbol_ref) || symbol_ref.module_id != 0 ||
      symbol_ref.symbol_id >= module->symbols.count) {
    return IREE_SV("<unnamed>");
  }
  const loom_symbol_t* symbol = &module->symbols.entries[symbol_ref.symbol_id];
  return loom_spirv_emit_string_or_empty(module, symbol->name_id);
}

static iree_string_view_t loom_spirv_emit_function_name(
    const loom_spirv_emit_state_t* state) {
  return loom_spirv_emit_symbol_name(
      state->module, loom_low_function_callee(state->function_op));
}

static iree_string_view_t loom_spirv_emit_export_name(
    const loom_spirv_emit_state_t* state) {
  const iree_string_view_t export_symbol =
      loom_spirv_function_plan_target_bundle(state->function_plan)
          ->export_plan->export_symbol;
  if (!iree_string_view_is_empty(export_symbol)) {
    return export_symbol;
  }
  return loom_spirv_emit_function_name(state);
}

static iree_status_t loom_spirv_emit_op_name(loom_spirv_emit_state_t* state,
                                             const loom_op_t* source_op,
                                             uint32_t id,
                                             iree_string_view_t name) {
  if (id == 0 || iree_string_view_is_empty(name)) {
    return iree_ok_status();
  }
  const uint32_t prefix_operands[] = {id};
  return loom_spirv_module_builder_emit_string(
      state->builder, LOOM_SPIRV_MODULE_SECTION_DEBUG, LOOM_SPIRV_OP_NAME,
      prefix_operands, IREE_ARRAYSIZE(prefix_operands), name, NULL, 0,
      state->context->diagnostic_emitter, source_op, state->context->accepted);
}

static iree_status_t loom_spirv_emit_value_name(loom_spirv_emit_state_t* state,
                                                loom_value_id_t value_id,
                                                uint32_t id) {
  const loom_value_t* value = loom_module_value(state->module, value_id);
  return loom_spirv_emit_op_name(
      state,
      loom_value_is_block_arg(value)
          ? loom_value_def_block(value)->parent_region->parent_op
          : loom_value_def_op(value),
      id, loom_spirv_emit_string_or_empty(state->module, value->name_id));
}

iree_status_t loom_spirv_emit_define_value(
    loom_spirv_emit_state_t* state, loom_value_id_t value_id,
    loom_spirv_module_value_ref_t value_ref, bool emit_name) {
  loom_spirv_module_value_table_define(&state->value_table, value_id,
                                       value_ref);
  if (emit_name) {
    IREE_RETURN_IF_ERROR(
        loom_spirv_emit_value_name(state, value_id, value_ref.id));
  }
  return iree_ok_status();
}

iree_status_t loom_spirv_emit_reserve_value_ref(
    loom_spirv_emit_state_t* state, loom_value_id_t value_id, uint32_t type_id,
    loom_spirv_value_type_t value_type, uint32_t* out_result_id) {
  *out_result_id = loom_spirv_module_value_table_reserve(
      &state->value_table, state->builder, value_id, type_id, value_type);
  return iree_ok_status();
}

static iree_status_t loom_spirv_emit_prepare_packet_result(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    uint32_t type_id, loom_spirv_value_type_t value_type,
    uint32_t* out_result_id) {
  return loom_spirv_emit_reserve_value_ref(state,
                                           loom_op_const_results(packet->op)[0],
                                           type_id, value_type, out_result_id);
}

static iree_status_t loom_spirv_emit_define_packet_result(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    uint32_t id, uint32_t type_id, loom_spirv_value_type_t value_type) {
  const loom_spirv_module_value_ref_t value_ref = {
      .id = id, .type_id = type_id, .value_type = value_type};
  return loom_spirv_emit_define_value(
      state, loom_op_const_results(packet->op)[0], value_ref, true);
}

iree_status_t loom_spirv_emit_lookup_value(
    loom_spirv_emit_state_t* state, loom_value_id_t value_id,
    loom_spirv_module_value_ref_t* out_value_ref) {
  *out_value_ref =
      loom_spirv_module_value_table_lookup(&state->value_table, value_id);
  return iree_ok_status();
}

static loom_spirv_module_abi_context_t loom_spirv_emit_abi_context(
    loom_spirv_emit_state_t* state) {
  return (loom_spirv_module_abi_context_t){
      .module = state->module,
      .function_op = state->function_op,
      .function_plan = state->function_plan,
      .diagnostic_emitter = state->context->diagnostic_emitter,
      .accepted = state->context->accepted,
      .scratch_arena = state->scratch_arena,
      .builder = state->builder,
      .type_context = state->type_context,
      .shared_bda_root = state->context->shared_bda_root,
      .value_table = &state->value_table,
  };
}

static loom_spirv_module_storage_context_t loom_spirv_emit_storage_context(
    loom_spirv_emit_state_t* state) {
  return (loom_spirv_module_storage_context_t){
      .function = state->function_plan,
      .values = &state->value_table,
      .types = state->type_context,
      .function_prefix = &state->function_variables,
      .entry_interface = &state->emission_plan->entry_interface,
      .function_id = state->function_id,
      .uses_implicit_workgroup = &state->emission_plan->uses_implicit_workgroup,
      .diagnostic_emitter = state->context->diagnostic_emitter,
      .accepted = state->context->accepted,
  };
}

static iree_status_t loom_spirv_emit_builtin_variable(
    loom_spirv_emit_state_t* state, loom_spirv_builtin_variable_t variable,
    uint32_t u32_type_id, uint32_t* out_variable_id,
    uint32_t* out_value_type_id) {
  const loom_spirv_builtin_variable_info_t* info =
      &loom_spirv_builtin_variables[variable];

  uint32_t value_type_id = u32_type_id;
  if (info->component_count > 1) {
    IREE_RETURN_IF_ERROR(
        loom_spirv_emit_type_vector(state->type_context, u32_type_id,
                                    info->component_count, &value_type_id));
  }
  uint32_t variable_id = state->context->builtin_variable_ids[variable];
  if (variable_id != 0) {
    state->builtin_interface_variable_ids[variable] = variable_id;
    *out_variable_id = variable_id;
    *out_value_type_id = value_type_id;
    return iree_ok_status();
  }

  uint32_t pointer_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_pointer(
      state->type_context, LOOM_SPIRV_STORAGE_CLASS_INPUT, value_type_id,
      /*pointer_array_stride=*/0, &pointer_type_id));

  variable_id = loom_spirv_emit_allocate_id(state);
  const uint32_t decoration_operands[] = {
      variable_id,
      LOOM_SPIRV_DECORATION_BUILT_IN,
      info->builtin,
  };
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_ANNOTATION),
      LOOM_SPIRV_OP_DECORATE, decoration_operands,
      IREE_ARRAYSIZE(decoration_operands)));
  const uint32_t variable_operands[] = {
      pointer_type_id,
      variable_id,
      LOOM_SPIRV_STORAGE_CLASS_INPUT,
  };
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_DECLARATION),
      LOOM_SPIRV_OP_VARIABLE, variable_operands,
      IREE_ARRAYSIZE(variable_operands)));
  IREE_RETURN_IF_ERROR(loom_spirv_emit_op_name(state, state->function_op,
                                               variable_id, info->name));
  state->context->builtin_variable_ids[variable] = variable_id;
  state->builtin_interface_variable_ids[variable] = variable_id;
  *out_variable_id = variable_id;
  *out_value_type_id = value_type_id;
  return iree_ok_status();
}

static iree_status_t loom_spirv_emit_builtin_component(
    loom_spirv_emit_state_t* state, loom_spirv_builtin_variable_t variable,
    uint32_t component_index, uint32_t u32_type_id, uint32_t* out_id) {
  uint32_t variable_id = 0;
  uint32_t value_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_builtin_variable(
      state, variable, u32_type_id, &variable_id, &value_type_id));
  uint32_t value_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_module_emit_unary_result(
      state->builder, LOOM_SPIRV_OP_LOAD, value_type_id, variable_id,
      &value_id));
  if (value_type_id == u32_type_id) {
    *out_id = value_id;
    return iree_ok_status();
  }
  return loom_spirv_module_emit_binary_result(
      state->builder, LOOM_SPIRV_OP_COMPOSITE_EXTRACT, u32_type_id, value_id,
      component_index, out_id);
}

static loom_named_attr_slice_t loom_spirv_emit_packet_attrs(
    const loom_low_descriptor_packet_t* packet) {
  return packet->kind == LOOM_LOW_DESCRIPTOR_PACKET_CONST
             ? loom_low_const_attrs(packet->op)
             : loom_low_op_attrs(packet->op);
}

int64_t loom_spirv_emit_packet_immediate(
    const loom_low_descriptor_packet_t* packet) {
  return loom_spirv_emit_packet_attrs(packet).entries[0].value.i64;
}

// The optional arithmetic immediate defaults to the unrelaxed source contract.
static loom_target_math_fastmath_flags_t loom_spirv_emit_packet_fastmath(
    const loom_low_descriptor_packet_t* packet) {
  const loom_named_attr_slice_t attrs = loom_spirv_emit_packet_attrs(packet);
  return attrs.count
             ? (loom_target_math_fastmath_flags_t)attrs.entries[0].value.i64
             : LOOM_TARGET_MATH_FASTMATH_FLAG_NONE;
}

static void loom_spirv_emit_validate_packet_shape(
    const loom_op_t* op, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  (void)packet;
  IREE_ASSERT_EQ(
      op->result_count,
      row->result_type_ref != LOOM_SPIRV_PACKET_VALUE_TYPE_REF_UNKNOWN);
  IREE_ASSERT_EQ(op->operand_count, row->operand_count);
}

static iree_status_t loom_spirv_emit_load_packet_operands(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row,
    loom_spirv_module_value_ref_t* out_operands) {
  const loom_value_id_t* operand_values = loom_op_const_operands(packet->op);
  for (uint8_t i = 0; i < row->operand_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_spirv_emit_lookup_value(state, operand_values[i],
                                                      &out_operands[i]));
  }
  return iree_ok_status();
}

// Some Vulkan compilers encode a repeated pair of inline integers as one
// sign-extended machine operand, turning e.g. 0x0000000100000001 into 1.
// Match the high word alone: x <= C can become x < C+1 during selection.
// The all-zero and all-one pairs already sign-extend correctly.
static bool loom_spirv_needs_runtime_high_word(
    loom_spirv_scalar_type_t scalar_type, int32_t high_word) {
  return (scalar_type == LOOM_SPIRV_SCALAR_TYPE_S64 ||
          scalar_type == LOOM_SPIRV_SCALAR_TYPE_U64) &&
         ((high_word >= -16 && high_word <= -2) ||
          (high_word >= 1 && high_word <= 64));
}

// Keep the high word opaque to constant folding. Only HAL entry points own
// a dispatch root. In any executing invocation NumWorkgroups.x is nonzero,
// including in helpers shared by multiple entry points.
static iree_status_t loom_spirv_emit_uniform_zero(
    loom_spirv_emit_state_t* state, uint32_t u32_type_id, uint32_t* out_id) {
  loom_spirv_type_context_t* types = state->type_context;
  if (state->abi_plan.bda_root.variable_id) {
    return loom_spirv_module_abi_load_bda_reserved_zero(
        types, state->abi_plan.bda_root.variable_id, out_id);
  }
  uint32_t count_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_builtin_component(
      state, LOOM_SPIRV_BUILTIN_VARIABLE_WORKGROUP_COUNT, 0, u32_type_id,
      &count_id));
  uint32_t bool_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_bool(types, &bool_type_id));
  uint32_t zero_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_u32_constant(types, 0, &zero_id));
  uint32_t one_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_u32_constant(types, 1, &one_id));
  uint32_t empty_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_module_emit_binary_result(
      state->builder, LOOM_SPIRV_OP_I_EQUAL, bool_type_id, count_id, zero_id,
      &empty_id));
  *out_id = loom_spirv_emit_allocate_id(state);
  const uint32_t operands[] = {u32_type_id, *out_id, empty_id, one_id, zero_id};
  return loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      LOOM_SPIRV_OP_SELECT, operands, IREE_ARRAYSIZE(operands));
}

static iree_status_t loom_spirv_emit_split_integer_constant(
    loom_spirv_emit_state_t* state, uint32_t type_id, uint32_t result_id,
    uint32_t low_word, uint32_t high_word) {
  loom_spirv_type_context_t* types = state->type_context;
  uint32_t u32_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_u32(types, &u32_type_id));
  if (!state->block_uniform_zero_id) {
    IREE_RETURN_IF_ERROR(loom_spirv_emit_uniform_zero(
        state, u32_type_id, &state->block_uniform_zero_id));
  }
  uint32_t low_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_u32_constant(types, low_word, &low_id));
  uint32_t high_id = 0;
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_u32_constant(types, high_word, &high_id));
  uint32_t sum_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_module_emit_binary_result(
      state->builder, LOOM_SPIRV_OP_I_ADD, u32_type_id, high_id,
      state->block_uniform_zero_id, &sum_id));
  uint32_t pair_type_id = 0;
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_type_vector(types, u32_type_id, 2, &pair_type_id));
  uint32_t pair_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_module_emit_binary_result(
      state->builder, LOOM_SPIRV_OP_COMPOSITE_CONSTRUCT, pair_type_id, low_id,
      sum_id, &pair_id));
  const uint32_t operands[] = {type_id, result_id, pair_id};
  return loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      LOOM_SPIRV_OP_BITCAST, operands, IREE_ARRAYSIZE(operands));
}

static iree_status_t loom_spirv_emit_scalar_constant_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  const loom_spirv_value_type_t result_type =
      loom_spirv_packet_row_result_type(row);
  uint32_t type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_id_for_value_type(
      state->type_context, result_type, &type_id));
  uint32_t result_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
      state, packet, type_id, result_type, &result_id));
  const uint64_t literal = (uint64_t)loom_spirv_emit_packet_immediate(packet);
  const uint32_t low_word = (uint32_t)literal;
  const uint32_t high_word = (uint32_t)(literal >> 32);
  if (result_type.value_class ==
      LOOM_SPIRV_VALUE_CLASS_STORAGE_BUFFER_ADDRESS) {
    uint32_t low_id = 0;
    uint32_t high_id = 0;
    IREE_RETURN_IF_ERROR(loom_spirv_emit_i32_constant(
        state->type_context, (int32_t)low_word, &low_id));
    IREE_RETURN_IF_ERROR(loom_spirv_emit_i32_constant(
        state->type_context, (int32_t)high_word, &high_id));
    const uint32_t operands[] = {type_id, result_id, low_id, high_id};
    IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
        loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_DECLARATION),
        LOOM_SPIRV_OP_CONSTANT_COMPOSITE, operands, IREE_ARRAYSIZE(operands)));
  } else if (loom_spirv_needs_runtime_high_word(result_type.scalar_type,
                                                (int32_t)high_word)) {
    IREE_RETURN_IF_ERROR(loom_spirv_emit_split_integer_constant(
        state, type_id, result_id, low_word, high_word));
  } else {
    const uint32_t operands[] = {type_id, result_id, low_word, high_word};
    const loom_spirv_packet_payload_t* payload =
        loom_spirv_packet_row_payload(row);
    IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
        loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_DECLARATION),
        row->opcode, operands,
        2 + payload->scalar_constant.literal_word_count));
  }
  return loom_spirv_emit_define_packet_result(state, packet, result_id, type_id,
                                              result_type);
}

static iree_status_t loom_spirv_emit_boolean_constant_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  uint32_t type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_id_for_value_type(
      state->type_context, loom_spirv_packet_row_result_type(row), &type_id));
  uint32_t result_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
      state, packet, type_id, loom_spirv_packet_row_result_type(row),
      &result_id));
  const uint32_t operands[] = {
      type_id,
      result_id,
  };
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_DECLARATION),
      row->opcode, operands, IREE_ARRAYSIZE(operands)));
  return loom_spirv_emit_define_packet_result(
      state, packet, result_id, type_id,
      loom_spirv_packet_row_result_type(row));
}

// Integer range proofs and floating-point controls decorate the result ID.
// NoContraction and FPFastMathMode are mutually exclusive in SPIR-V.
static iree_status_t loom_spirv_emit_arithmetic_decoration(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row, uint32_t result_id) {
  if (iree_any_bit_set(row->flags, LOOM_SPIRV_PACKET_FLAG_NO_UNSIGNED_WRAP)) {
    state->builder->required_spirv_version = iree_max(
        state->builder->required_spirv_version, LOOM_SPIRV_VERSION_1_4);
    const uint32_t operands[] = {result_id,
                                 LOOM_SPIRV_DECORATION_NO_UNSIGNED_WRAP};
    return loom_spirv_binary_write_instruction(
        loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_ANNOTATION),
        LOOM_SPIRV_OP_DECORATE, operands, IREE_ARRAYSIZE(operands));
  }
  if (iree_any_bit_set(row->flags, LOOM_SPIRV_PACKET_FLAG_FP_FAST_MATH_NONE)) {
    const uint32_t operands[] = {result_id,
                                 LOOM_SPIRV_DECORATION_FP_FAST_MATH_MODE,
                                 LOOM_SPIRV_FP_FAST_MATH_MODE_NONE};
    return loom_spirv_binary_write_instruction(
        loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_ANNOTATION),
        LOOM_SPIRV_OP_DECORATE, operands, IREE_ARRAYSIZE(operands));
  }
  if (!iree_any_bit_set(row->flags, LOOM_SPIRV_PACKET_FLAG_NO_CONTRACTION)) {
    return iree_ok_status();
  }
  if (iree_any_bit_set(row->flags,
                       LOOM_SPIRV_PACKET_FLAG_CONTRACTION_CONTROLLED)) {
    const loom_target_math_fastmath_flags_t fastmath =
        loom_spirv_emit_packet_fastmath(packet);
    const loom_target_math_fastmath_flags_t relaxed_specials =
        LOOM_TARGET_MATH_FASTMATH_FLAG_NNAN |
        LOOM_TARGET_MATH_FASTMATH_FLAG_NINF |
        LOOM_TARGET_MATH_FASTMATH_FLAG_NSZ;
    if (iree_any_bit_set(row->flags,
                         LOOM_SPIRV_PACKET_FLAG_SPECIAL_VALUE_CONTROLLED) &&
        !iree_all_bits_set(fastmath, relaxed_specials)) {
      static const loom_spirv_feature_bits_t preservation[] = {
          [LOOM_SPIRV_SCALAR_TYPE_F16] =
              LOOM_SPIRV_FEATURE_FLOAT16_ROUNDING_RTE |
              LOOM_SPIRV_FEATURE_FLOAT16_SIGNED_ZERO_INF_NAN_PRESERVE,
          [LOOM_SPIRV_SCALAR_TYPE_F32] =
              LOOM_SPIRV_FEATURE_FLOAT32_ROUNDING_RTE |
              LOOM_SPIRV_FEATURE_FLOAT32_SIGNED_ZERO_INF_NAN_PRESERVE,
          [LOOM_SPIRV_SCALAR_TYPE_F64] =
              LOOM_SPIRV_FEATURE_FLOAT64_ROUNDING_RTE |
              LOOM_SPIRV_FEATURE_FLOAT64_SIGNED_ZERO_INF_NAN_PRESERVE,
      };
      const loom_spirv_feature_bits_t required =
          preservation[loom_spirv_packet_row_result_type(row).scalar_type] &
          loom_spirv_function_plan_target_bundle(state->function_plan)
              ->config->contract_feature_bits;
      state->required_feature_bits |= required;
      loom_spirv_module_builder_require_feature_bits(state->builder, required);
    }
    if (iree_any_bit_set(fastmath, LOOM_TARGET_MATH_FASTMATH_FLAG_CONTRACT)) {
      return iree_ok_status();
    }
  }
  const uint32_t operands[] = {result_id, LOOM_SPIRV_DECORATION_NO_CONTRACTION};
  return loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_ANNOTATION),
      LOOM_SPIRV_OP_DECORATE, operands, IREE_ARRAYSIZE(operands));
}

static iree_status_t loom_spirv_emit_binary_lhs_type_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t operands[2] = {0};
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_load_packet_operands(state, packet, row, operands));
  uint32_t result_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
      state, packet, operands[0].type_id,
      loom_spirv_packet_row_result_type(row), &result_id));
  const uint32_t instruction_operands[] = {
      operands[0].type_id,
      result_id,
      operands[0].id,
      operands[1].id,
  };
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_arithmetic_decoration(state, packet, row, result_id));
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      row->opcode, instruction_operands, IREE_ARRAYSIZE(instruction_operands)));
  return loom_spirv_emit_define_packet_result(
      state, packet, result_id, operands[0].type_id,
      loom_spirv_packet_row_result_type(row));
}

static iree_status_t loom_spirv_emit_unary_typed_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t operands[1] = {0};
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_load_packet_operands(state, packet, row, operands));
  uint32_t result_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_id_for_value_type(
      state->type_context, loom_spirv_packet_row_result_type(row),
      &result_type_id));
  uint32_t result_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
      state, packet, result_type_id, loom_spirv_packet_row_result_type(row),
      &result_id));
  const uint32_t instruction_operands[] = {
      result_type_id,
      result_id,
      operands[0].id,
  };
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_arithmetic_decoration(state, packet, row, result_id));
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      row->opcode, instruction_operands, IREE_ARRAYSIZE(instruction_operands)));
  return loom_spirv_emit_define_packet_result(
      state, packet, result_id, result_type_id,
      loom_spirv_packet_row_result_type(row));
}

static iree_status_t loom_spirv_emit_typed_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t operands[LOOM_SPIRV_PACKET_MAX_OPERAND_COUNT] =
      {0};
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_load_packet_operands(state, packet, row, operands));
  uint32_t result_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_id_for_value_type(
      state->type_context, loom_spirv_packet_row_result_type(row),
      &result_type_id));
  uint32_t result_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
      state, packet, result_type_id, loom_spirv_packet_row_result_type(row),
      &result_id));
  uint32_t instruction_operands[3 + LOOM_SPIRV_PACKET_MAX_OPERAND_COUNT] = {
      result_type_id,
      result_id,
  };
  for (uint8_t i = 0; i < row->operand_count; ++i) {
    instruction_operands[2 + i] = operands[i].id;
  }
  uint8_t instruction_operand_count = 2 + row->operand_count;
  if (row->form == LOOM_SPIRV_PACKET_FORM_TYPED_LITERAL) {
    instruction_operands[instruction_operand_count++] =
        loom_spirv_packet_row_payload(row)->typed_literal.literal;
  }
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_arithmetic_decoration(state, packet, row, result_id));
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      row->opcode, instruction_operands, instruction_operand_count));
  return loom_spirv_emit_define_packet_result(
      state, packet, result_id, result_type_id,
      loom_spirv_packet_row_result_type(row));
}

static iree_status_t loom_spirv_emit_composite_extract_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t operands[1] = {0};
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_load_packet_operands(state, packet, row, operands));
  const int64_t component_index = loom_spirv_emit_packet_immediate(packet);
  uint32_t result_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_id_for_value_type(
      state->type_context, loom_spirv_packet_row_result_type(row),
      &result_type_id));
  uint32_t result_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
      state, packet, result_type_id, loom_spirv_packet_row_result_type(row),
      &result_id));
  const uint32_t instruction_operands[] = {
      result_type_id,
      result_id,
      operands[0].id,
      (uint32_t)component_index,
  };
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      row->opcode, instruction_operands, IREE_ARRAYSIZE(instruction_operands)));
  return loom_spirv_emit_define_packet_result(
      state, packet, result_id, result_type_id,
      loom_spirv_packet_row_result_type(row));
}

static iree_status_t loom_spirv_emit_composite_insert_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t operands[2] = {0};
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_load_packet_operands(state, packet, row, operands));
  const int64_t component_index = loom_spirv_emit_packet_immediate(packet);
  uint32_t result_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_id_for_value_type(
      state->type_context, loom_spirv_packet_row_result_type(row),
      &result_type_id));
  uint32_t result_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
      state, packet, result_type_id, loom_spirv_packet_row_result_type(row),
      &result_id));
  const uint32_t instruction_operands[] = {
      result_type_id,
      result_id,
      operands[0].id,
      operands[1].id,
      (uint32_t)component_index,
  };
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      row->opcode, instruction_operands, IREE_ARRAYSIZE(instruction_operands)));
  return loom_spirv_emit_define_packet_result(
      state, packet, result_id, result_type_id,
      loom_spirv_packet_row_result_type(row));
}

static iree_status_t loom_spirv_emit_vector_shuffle_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t operands[2] = {0};
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_load_packet_operands(state, packet, row, operands));
  const loom_spirv_value_type_t result_type =
      loom_spirv_packet_row_result_type(row);
  uint32_t result_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_id_for_value_type(
      state->type_context, result_type, &result_type_id));
  uint32_t result_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
      state, packet, result_type_id, result_type, &result_id));

  uint32_t instruction_operands
      [4 + LOOM_SPIRV_PACKET_VECTOR_SHUFFLE_MAX_RESULT_LANES] = {
          result_type_id,
          result_id,
          operands[0].id,
          operands[1].id,
      };
  const loom_named_attr_slice_t selectors =
      loom_spirv_emit_packet_attrs(packet);
  // Descriptor fields are selector0 through selector3, so canonical
  // dictionary spelling order is also SPIR-V result-lane order.
  for (uint16_t i = 0; i < result_type.vector.lane_count; ++i) {
    instruction_operands[4 + i] = (uint32_t)selectors.entries[i].value.i64;
  }
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      row->opcode, instruction_operands, 4 + result_type.vector.lane_count));
  return loom_spirv_emit_define_packet_result(state, packet, result_id,
                                              result_type_id, result_type);
}

static iree_status_t loom_spirv_emit_load_builtin_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  const loom_spirv_packet_payload_t* payload =
      loom_spirv_packet_row_payload(row);
  uint32_t u32_type_id = 0;
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_type_u32(state->type_context, &u32_type_id));
  uint32_t component_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_builtin_component(
      state, payload->builtin_load.variable,
      payload->builtin_load.component_index, u32_type_id, &component_id));
  uint32_t result_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_id_for_value_type(
      state->type_context, loom_spirv_packet_row_result_type(row),
      &result_type_id));
  uint32_t result_id = component_id;
  if (result_type_id != u32_type_id) {
    IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
        state, packet, result_type_id, loom_spirv_packet_row_result_type(row),
        &result_id));
    const uint32_t bitcast_operands[] = {
        result_type_id,
        result_id,
        component_id,
    };
    IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
        loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
        LOOM_SPIRV_OP_BITCAST, bitcast_operands,
        IREE_ARRAYSIZE(bitcast_operands)));
  }
  return loom_spirv_emit_define_packet_result(
      state, packet, result_id, result_type_id,
      loom_spirv_packet_row_result_type(row));
}

static iree_status_t loom_spirv_emit_integer_mul_add_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t operands[3] = {0};
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_load_packet_operands(state, packet, row, operands));
  IREE_ASSERT_EQ(operands[0].type_id, operands[1].type_id);
  IREE_ASSERT_EQ(operands[0].type_id, operands[2].type_id);
  uint32_t product_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_module_emit_binary_result(
      state->builder, LOOM_SPIRV_OP_I_MUL, operands[0].type_id, operands[0].id,
      operands[1].id, &product_id));
  uint32_t result_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
      state, packet, operands[0].type_id,
      loom_spirv_packet_row_result_type(row), &result_id));
  const uint32_t instruction_operands[] = {
      operands[0].type_id,
      result_id,
      product_id,
      operands[2].id,
  };
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      LOOM_SPIRV_OP_I_ADD, instruction_operands,
      IREE_ARRAYSIZE(instruction_operands)));
  return loom_spirv_emit_define_packet_result(
      state, packet, result_id, operands[0].type_id,
      loom_spirv_packet_row_result_type(row));
}

static iree_status_t loom_spirv_emit_compare_same_type_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t operands[2] = {0};
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_load_packet_operands(state, packet, row, operands));
  IREE_ASSERT_EQ(operands[0].type_id, operands[1].type_id);
  uint32_t result_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_id_for_value_type(
      state->type_context, loom_spirv_packet_row_result_type(row),
      &result_type_id));
  uint32_t result_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
      state, packet, result_type_id, loom_spirv_packet_row_result_type(row),
      &result_id));
  if (operands[0].value_type.value_class ==
      LOOM_SPIRV_VALUE_CLASS_STORAGE_BUFFER_ADDRESS) {
    uint32_t mask_type_id = 0;
    IREE_RETURN_IF_ERROR(loom_spirv_emit_type_vector(
        state->type_context, result_type_id, 2, &mask_type_id));
    uint32_t mask_id = 0;
    IREE_RETURN_IF_ERROR(loom_spirv_module_emit_binary_result(
        state->builder, row->opcode, mask_type_id, operands[0].id,
        operands[1].id, &mask_id));
    const uint32_t reduction[] = {result_type_id, result_id, mask_id};
    IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
        loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
        row->opcode == LOOM_SPIRV_OP_I_EQUAL ? LOOM_SPIRV_OP_ALL
                                             : LOOM_SPIRV_OP_ANY,
        reduction, IREE_ARRAYSIZE(reduction)));
    return loom_spirv_emit_define_packet_result(
        state, packet, result_id, result_type_id,
        loom_spirv_packet_row_result_type(row));
  }
  const uint32_t instruction_operands[] = {
      result_type_id,
      result_id,
      operands[0].id,
      operands[1].id,
  };
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      row->opcode, instruction_operands, IREE_ARRAYSIZE(instruction_operands)));
  return loom_spirv_emit_define_packet_result(
      state, packet, result_id, result_type_id,
      loom_spirv_packet_row_result_type(row));
}

static iree_status_t loom_spirv_emit_select_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t operands[3] = {0};
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_load_packet_operands(state, packet, row, operands));
  IREE_ASSERT_EQ(operands[1].type_id, operands[2].type_id);
  uint32_t result_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_id_for_value_type(
      state->type_context, loom_spirv_packet_row_result_type(row),
      &result_type_id));
  IREE_ASSERT_EQ(result_type_id, operands[1].type_id);
  uint32_t result_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
      state, packet, result_type_id, loom_spirv_packet_row_result_type(row),
      &result_id));
  IREE_RETURN_IF_ERROR(loom_spirv_module_emit_selection(
      state->type_context, loom_spirv_packet_row_result_type(row),
      result_type_id, result_id, operands[0].id, operands[1].id,
      operands[2].id));
  return loom_spirv_emit_define_packet_result(
      state, packet, result_id, result_type_id,
      loom_spirv_packet_row_result_type(row));
}

// An element index has a proven signed 32-bit *byte* displacement. The
// pointer supplies the stride. An arbitrary byte offset instead needs the
// complete 64-bit add, including carries across the two address words.
static iree_status_t loom_spirv_emit_physical_address_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t operands[2] = {0};
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_load_packet_operands(state, packet, row, operands));
  const loom_spirv_value_type_t result_type =
      loom_spirv_packet_row_result_type(row);
  uint32_t result_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_id_for_value_type(
      state->type_context, result_type, &result_type_id));
  uint32_t result_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
      state, packet, result_type_id, result_type, &result_id));
  if (row->opcode == LOOM_SPIRV_OP_IN_BOUNDS_ACCESS_CHAIN) {
    // A buffer-relative array index preserves the nonnegative range across
    // the driver boundary. The base still carries the full device address.
    uint32_t block_type_id = 0;
    IREE_RETURN_IF_ERROR(loom_spirv_emit_type_ptr_bda_scalar_array(
        state->type_context, result_type.scalar_type, &block_type_id));
    uint32_t block_id = 0;
    IREE_RETURN_IF_ERROR(loom_spirv_module_emit_unary_result(
        state->builder, LOOM_SPIRV_OP_BITCAST, block_type_id, operands[0].id,
        &block_id));
    uint32_t member_id = 0;
    IREE_RETURN_IF_ERROR(
        loom_spirv_emit_i32_constant(state->type_context, 0, &member_id));
    const uint32_t arguments[] = {result_type_id, result_id, block_id,
                                  member_id, operands[1].id};
    IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
        loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
        row->opcode, arguments, IREE_ARRAYSIZE(arguments)));
  } else if (row->opcode == LOOM_SPIRV_OP_PTR_ACCESS_CHAIN) {
    uint32_t pointer_id = 0;
    IREE_RETURN_IF_ERROR(loom_spirv_module_emit_unary_result(
        state->builder, LOOM_SPIRV_OP_BITCAST, result_type_id, operands[0].id,
        &pointer_id));
    const uint32_t arguments[] = {
        result_type_id,
        result_id,
        pointer_id,
        operands[1].id,
    };
    IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
        loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
        row->opcode, arguments, IREE_ARRAYSIZE(arguments)));
  } else {
    uint32_t base_id = 0;
    IREE_RETURN_IF_ERROR(loom_spirv_module_emit_unary_result(
        state->builder, LOOM_SPIRV_OP_BITCAST, operands[1].type_id,
        operands[0].id, &base_id));
    uint32_t address_id = 0;
    IREE_RETURN_IF_ERROR(loom_spirv_module_emit_binary_result(
        state->builder, LOOM_SPIRV_OP_I_ADD, operands[1].type_id, base_id,
        operands[1].id, &address_id));
    // Convert to a typed pointer at an access or back to words for transport.
    const uint32_t arguments[] = {result_type_id, result_id, address_id};
    IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
        loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
        row->opcode, arguments, IREE_ARRAYSIZE(arguments)));
  }
  return loom_spirv_emit_define_packet_result(state, packet, result_id,
                                              result_type_id, result_type);
}

static iree_status_t loom_spirv_emit_access_chain_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t operands[2] = {0};
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_load_packet_operands(state, packet, row, operands));
  uint32_t element_index_id = operands[1].id;
  const loom_spirv_packet_payload_t* payload =
      loom_spirv_packet_row_payload(row);
  if (payload->access_chain.coordinate_byte_shift != 0) {
    // The byte-coordinate packet contract requires exact division. Keep the
    // offset's full width until it has been converted to array coordinates.
    uint32_t shift_id = 0;
    IREE_RETURN_IF_ERROR(loom_spirv_emit_u64_constant(
        state->type_context, payload->access_chain.coordinate_byte_shift,
        &shift_id));
    IREE_RETURN_IF_ERROR(loom_spirv_module_emit_binary_result(
        state->builder, LOOM_SPIRV_OP_SHIFT_RIGHT_LOGICAL, operands[1].type_id,
        element_index_id, shift_id, &element_index_id));
  }
  uint32_t result_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_id_for_value_type(
      state->type_context, loom_spirv_packet_row_result_type(row),
      &result_type_id));
  uint32_t result_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
      state, packet, result_type_id, loom_spirv_packet_row_result_type(row),
      &result_id));
  const uint32_t instruction_operands[] = {
      result_type_id,
      result_id,
      operands[0].id,
      element_index_id,
  };
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      row->opcode, instruction_operands, IREE_ARRAYSIZE(instruction_operands)));
  return loom_spirv_emit_define_packet_result(
      state, packet, result_id, result_type_id,
      loom_spirv_packet_row_result_type(row));
}

static uint32_t loom_spirv_emit_packet_memory_access_mask(
    const loom_low_descriptor_packet_t* packet) {
  const loom_memory_access_flags_t flags = packet->op->instance_flags;
  uint32_t mask = LOOM_SPIRV_MEMORY_ACCESS_ALIGNED_MASK;
  if (iree_any_bit_set(flags, LOOM_MEMORY_ACCESS_FLAG_VOLATILE)) {
    mask |= LOOM_SPIRV_MEMORY_ACCESS_VOLATILE_MASK;
  }
  if (iree_any_bit_set(flags, LOOM_MEMORY_ACCESS_FLAG_NON_TEMPORAL)) {
    mask |= LOOM_SPIRV_MEMORY_ACCESS_NONTEMPORAL_MASK;
  }
  return mask;
}

// Physical transfers can carry a stronger per-address guarantee. Other
// aligned transfers and packets without a proof use the component alignment.
static uint32_t loom_spirv_emit_packet_memory_alignment(
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  const loom_named_attr_slice_t attrs = loom_spirv_emit_packet_attrs(packet);
  return attrs.count ? UINT32_C(1) << attrs.entries[0].value.i64
                     : row->memory_alignment;
}

static iree_status_t loom_spirv_emit_address_table_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t operands[2] = {0};
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_load_packet_operands(state, packet, row, operands));
  const loom_spirv_module_value_ref_t base = operands[0];
  uint32_t table_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_ptr_bda_address_table(
      state->type_context, base.type_id, &table_type_id));
  uint32_t table_id = 0;
  IREE_RETURN_IF_ERROR(
      loom_spirv_module_emit_unary_result(state->builder, LOOM_SPIRV_OP_BITCAST,
                                          table_type_id, base.id, &table_id));
  uint32_t slot_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_pointer(
      state->type_context, LOOM_SPIRV_STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER,
      base.type_id, /*pointer_array_stride=*/0, &slot_type_id));
  uint32_t slot_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_module_abi_address_slot(
      state->type_context, slot_type_id, table_id, operands[1].id, &slot_id));
  uint32_t result_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
      state, packet, base.type_id, base.value_type, &result_id));
  const uint32_t load[] = {base.type_id, result_id, slot_id,
                           LOOM_SPIRV_MEMORY_ACCESS_ALIGNED_MASK, 8};
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      LOOM_SPIRV_OP_LOAD, load, IREE_ARRAYSIZE(load)));
  return loom_spirv_emit_define_packet_result(state, packet, result_id,
                                              base.type_id, base.value_type);
}

static iree_status_t loom_spirv_emit_aligned_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t operands[2] = {0};
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_load_packet_operands(state, packet, row, operands));
  loom_spirv_module_value_ref_t* value = &operands[1];
  if (row->opcode == LOOM_SPIRV_OP_LOAD) {
    value->value_type = loom_spirv_packet_row_result_type(row);
    IREE_RETURN_IF_ERROR(loom_spirv_emit_type_id_for_value_type(
        state->type_context, value->value_type, &value->type_id));
    IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
        state, packet, value->type_id, value->value_type, &value->id));
  }
  IREE_RETURN_IF_ERROR(loom_spirv_emit_memory_transfer(
      state, row, loom_spirv_emit_packet_memory_access_mask(packet),
      loom_spirv_emit_packet_memory_alignment(packet, row), &operands[0],
      value));
  if (row->opcode == LOOM_SPIRV_OP_LOAD) {
    return loom_spirv_emit_define_packet_result(
        state, packet, value->id, value->type_id, value->value_type);
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_emit_cooperative_matrix_load_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t operands[2] = {0};
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_load_packet_operands(state, packet, row, operands));
  uint32_t result_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_id_for_value_type(
      state->type_context, loom_spirv_packet_row_result_type(row),
      &result_type_id));
  uint32_t layout_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_u32_constant(
      state->type_context, (uint32_t)loom_spirv_emit_packet_immediate(packet),
      &layout_id));
  uint32_t result_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
      state, packet, result_type_id, loom_spirv_packet_row_result_type(row),
      &result_id));
  const uint32_t instruction_operands[] = {
      result_type_id,        result_id,
      operands[0].id,        layout_id,
      operands[1].id,        loom_spirv_emit_packet_memory_access_mask(packet),
      row->memory_alignment,
  };
  IREE_RETURN_IF_ERROR(loom_spirv_emit_aligned_instruction(
      state, row, instruction_operands, IREE_ARRAYSIZE(instruction_operands)));
  return loom_spirv_emit_define_packet_result(
      state, packet, result_id, result_type_id,
      loom_spirv_packet_row_result_type(row));
}

static iree_status_t loom_spirv_emit_cooperative_matrix_store_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t operands[3] = {0};
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_load_packet_operands(state, packet, row, operands));
  uint32_t layout_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_u32_constant(
      state->type_context, (uint32_t)loom_spirv_emit_packet_immediate(packet),
      &layout_id));
  const uint32_t instruction_operands[] = {
      operands[0].id,
      operands[1].id,
      layout_id,
      operands[2].id,
      loom_spirv_emit_packet_memory_access_mask(packet),
      row->memory_alignment,
  };
  return loom_spirv_emit_aligned_instruction(
      state, row, instruction_operands, IREE_ARRAYSIZE(instruction_operands));
}

static iree_status_t loom_spirv_emit_cooperative_matrix_mul_add_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t operands[3] = {0};
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_load_packet_operands(state, packet, row, operands));
  uint32_t result_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_id_for_value_type(
      state->type_context, loom_spirv_packet_row_result_type(row),
      &result_type_id));
  uint32_t result_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
      state, packet, result_type_id, loom_spirv_packet_row_result_type(row),
      &result_id));
  uint32_t instruction_operands[6] = {
      result_type_id, result_id, operands[0].id, operands[1].id, operands[2].id,
  };
  uint8_t operand_count = 5;
  const loom_spirv_packet_payload_t* payload =
      loom_spirv_packet_row_payload(row);
  if (payload->cooperative_matrix.operands != 0) {
    instruction_operands[operand_count++] =
        payload->cooperative_matrix.operands;
  }
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      row->opcode, instruction_operands, operand_count));
  return loom_spirv_emit_define_packet_result(
      state, packet, result_id, result_type_id,
      loom_spirv_packet_row_result_type(row));
}

static iree_status_t loom_spirv_emit_control_barrier_packet(
    loom_spirv_emit_state_t* state, const loom_spirv_packet_row_t* row) {
  const loom_spirv_packet_payload_t* payload =
      loom_spirv_packet_row_payload(row);
  uint32_t execution_scope_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_u32_constant(
      state->type_context, payload->barrier.execution_scope,
      &execution_scope_id));
  uint32_t memory_scope_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_u32_constant(
      state->type_context, payload->barrier.memory_scope, &memory_scope_id));
  uint32_t memory_semantics_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_memory_semantics(
      state, payload->barrier.memory_semantics, &memory_semantics_id));
  const uint32_t instruction_operands[] = {
      execution_scope_id,
      memory_scope_id,
      memory_semantics_id,
  };
  return loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      row->opcode, instruction_operands, IREE_ARRAYSIZE(instruction_operands));
}

static iree_status_t loom_spirv_emit_group_non_uniform_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t operands[2] = {0};
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_load_packet_operands(state, packet, row, operands));
  uint32_t result_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_id_for_value_type(
      state->type_context, loom_spirv_packet_row_result_type(row),
      &result_type_id));
  uint32_t result_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
      state, packet, result_type_id, loom_spirv_packet_row_result_type(row),
      &result_id));
  uint32_t execution_scope_id = 0;
  const loom_spirv_packet_payload_t* payload =
      loom_spirv_packet_row_payload(row);
  IREE_RETURN_IF_ERROR(loom_spirv_emit_u32_constant(
      state->type_context, payload->group_non_uniform.execution_scope,
      &execution_scope_id));
  uint32_t instruction_operands[6] = {
      result_type_id,
      result_id,
      execution_scope_id,
  };
  uint32_t instruction_operand_count = 3;
  if (row->form == LOOM_SPIRV_PACKET_FORM_GROUP_NON_UNIFORM_ARITHMETIC) {
    instruction_operands[instruction_operand_count++] =
        payload->group_non_uniform.operation;
  }
  instruction_operands[instruction_operand_count++] = operands[0].id;
  if (row->form == LOOM_SPIRV_PACKET_FORM_GROUP_NON_UNIFORM_BINARY) {
    instruction_operands[instruction_operand_count++] = operands[1].id;
  }
  if (row->form == LOOM_SPIRV_PACKET_FORM_GROUP_NON_UNIFORM_ARITHMETIC &&
      payload->group_non_uniform.operation ==
          LOOM_SPIRV_GROUP_OPERATION_CLUSTERED_REDUCE) {
    IREE_RETURN_IF_ERROR(loom_spirv_emit_u32_constant(
        state->type_context, (uint32_t)loom_spirv_emit_packet_immediate(packet),
        &instruction_operands[instruction_operand_count++]));
  }
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      row->opcode, instruction_operands, instruction_operand_count));
  return loom_spirv_emit_define_packet_result(
      state, packet, result_id, result_type_id,
      loom_spirv_packet_row_result_type(row));
}

static loom_spirv_function_emission_plan_t* loom_spirv_emit_lookup_function(
    loom_spirv_emit_state_t* state, loom_symbol_ref_t function_ref) {
  IREE_ASSERT(loom_symbol_ref_is_valid(function_ref) &&
              function_ref.module_id == 0 &&
              function_ref.symbol_id < state->context->program->symbol_count);
  const uint32_t function_index =
      state->context->program
          ->function_indices_by_symbol[function_ref.symbol_id];
  IREE_ASSERT_NE(function_index, LOOM_SPIRV_PROGRAM_FUNCTION_INDEX_NONE);
  IREE_ASSERT_LT(function_index, state->context->program->function_count);
  return &state->context->emission_plans[function_index];
}

static iree_status_t loom_spirv_emit_merge_function_requirements(
    loom_spirv_emit_state_t* state,
    loom_spirv_function_emission_plan_t* callee) {
  IREE_ASSERT(callee->emission_complete,
              "SPIR-V functions must be emitted callee-before-caller");
  state->required_feature_bits |= callee->required_feature_bits;
  IREE_RETURN_IF_ERROR(
      loom_spirv_include_function_memory(state, &callee->memory));
  state->emission_plan->uses_implicit_workgroup |=
      callee->uses_implicit_workgroup;
  for (iree_host_size_t i = 0; i < LOOM_SPIRV_BUILTIN_VARIABLE_COUNT; ++i) {
    const uint32_t variable_id = callee->builtin_interface_variable_ids[i];
    if (variable_id == 0) {
      continue;
    }
    IREE_ASSERT(state->builtin_interface_variable_ids[i] == 0 ||
                state->builtin_interface_variable_ids[i] == variable_id);
    state->builtin_interface_variable_ids[i] = variable_id;
  }
  return loom_spirv_entry_interface_include(
      &state->emission_plan->entry_interface, state->function_id,
      &callee->entry_interface, state->scratch_arena);
}

static iree_status_t loom_spirv_emit_math_packet(
    loom_spirv_emit_state_t* state, const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t operands[LOOM_SPIRV_PACKET_MAX_OPERAND_COUNT] =
      {0};
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_load_packet_operands(state, packet, row, operands));
  uint32_t result_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_id_for_value_type(
      state->type_context, loom_spirv_packet_row_result_type(row),
      &result_type_id));
  uint32_t result_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_packet_result(
      state, packet, result_type_id, loom_spirv_packet_row_result_type(row),
      &result_id));
  uint32_t instruction_set_id = 0;
  const loom_spirv_packet_payload_t* payload =
      loom_spirv_packet_row_payload(row);
  uint32_t instruction_operands[4 + LOOM_SPIRV_PACKET_MAX_OPERAND_COUNT] = {
      result_type_id,
      result_id,
  };
  loom_spirv_function_emission_plan_t* callee = NULL;
  if (row->form == LOOM_SPIRV_PACKET_FORM_COMPONENT_CALL) {
    callee = loom_spirv_emit_lookup_function(
        state, loom_low_op_attrs(packet->op).entries[0].value.symbol);
    IREE_RETURN_IF_ERROR(
        loom_spirv_emit_merge_function_requirements(state, callee));
  } else {
    IREE_RETURN_IF_ERROR(
        loom_spirv_module_builder_import_extended_instruction_set(
            state->builder, payload->extended_instruction.instruction_set,
            &instruction_set_id));
    instruction_operands[2] = instruction_set_id;
    instruction_operands[3] = payload->extended_instruction.instruction;
  }
  uint16_t opcode = row->opcode;
  uint8_t prefix_count = 4;
  if (callee || payload->extended_instruction.component_function != 0) {
    IREE_RETURN_IF_ERROR(loom_spirv_emit_component_math_function(
        state->context, row, result_type_id, instruction_set_id, callee,
        &instruction_operands[2]));
    opcode = LOOM_SPIRV_OP_FUNCTION_CALL;
    prefix_count = 3;
  }
  for (uint8_t i = 0; i < row->operand_count; ++i) {
    instruction_operands[prefix_count + i] = operands[i].id;
  }
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      opcode, instruction_operands, prefix_count + row->operand_count));
  return loom_spirv_emit_define_packet_result(
      state, packet, result_id, result_type_id,
      loom_spirv_packet_row_result_type(row));
}

static iree_status_t loom_spirv_emit_transfer(loom_spirv_emit_state_t* state,
                                              const loom_op_t* op) {
  loom_spirv_module_value_ref_t source = {0};
  IREE_RETURN_IF_ERROR(loom_spirv_emit_lookup_value(
      state, loom_op_const_operands(op)[0], &source));
  return loom_spirv_emit_define_value(state, loom_op_const_results(op)[0],
                                      source, false);
}

static iree_status_t loom_spirv_emit_descriptor_packet(
    loom_spirv_emit_state_t* state, const loom_op_t* op,
    const loom_low_descriptor_packet_t* packet) {
  const loom_low_descriptor_layout_t* descriptor_layout =
      loom_low_descriptor_layout(state->function_plan->descriptor_set,
                                 packet->descriptor);
  for (uint16_t i = 0; i < descriptor_layout->feature_mask_word_count; ++i) {
    const uint32_t feature_mask_row =
        descriptor_layout->feature_mask_word_start + i;
    const uint64_t feature_bits = state->function_plan->descriptor_set
                                      ->feature_mask_words[feature_mask_row];
    IREE_ASSERT(i == 0 || feature_bits == 0);
    state->required_feature_bits |= (loom_spirv_feature_bits_t)feature_bits;
    loom_spirv_module_builder_require_feature_bits(
        state->builder, (loom_spirv_feature_bits_t)feature_bits);
  }

  const loom_spirv_packet_row_t* row =
      loom_spirv_packet_row_for_descriptor_ordinal(packet->descriptor_ordinal);
  IREE_ASSERT(row != NULL);
  loom_spirv_emit_validate_packet_shape(op, packet, row);
  switch (row->form) {
    case LOOM_SPIRV_PACKET_FORM_SCALAR_CONSTANT:
      return loom_spirv_emit_scalar_constant_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_BOOLEAN_CONSTANT:
      return loom_spirv_emit_boolean_constant_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_BINARY_LHS_TYPE:
      return loom_spirv_emit_binary_lhs_type_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_UNARY_TYPED:
      return loom_spirv_emit_unary_typed_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_COMPOSITE_CONSTRUCT:
    case LOOM_SPIRV_PACKET_FORM_TYPED:
    case LOOM_SPIRV_PACKET_FORM_TYPED_LITERAL:
      return loom_spirv_emit_typed_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_COMPOSITE_EXTRACT:
      return loom_spirv_emit_composite_extract_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_COMPOSITE_INSERT:
      return loom_spirv_emit_composite_insert_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_VECTOR_SHUFFLE:
      return loom_spirv_emit_vector_shuffle_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_LOAD_BUILTIN:
      return loom_spirv_emit_load_builtin_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_INTEGER_MUL_ADD:
      return loom_spirv_emit_integer_mul_add_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_COMPARE_SAME_TYPE:
      return loom_spirv_emit_compare_same_type_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_SELECT:
      return loom_spirv_emit_select_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_PHYSICAL_ADDRESS:
      return loom_spirv_emit_physical_address_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_ACCESS_CHAIN:
      return loom_spirv_emit_access_chain_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_LOAD_ADDRESS_TABLE:
      return loom_spirv_emit_address_table_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_LOAD_ALIGNED:
    case LOOM_SPIRV_PACKET_FORM_STORE_ALIGNED:
      return loom_spirv_emit_aligned_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_COOPERATIVE_MATRIX_LOAD:
      return loom_spirv_emit_cooperative_matrix_load_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_COOPERATIVE_MATRIX_STORE:
      return loom_spirv_emit_cooperative_matrix_store_packet(state, packet,
                                                             row);
    case LOOM_SPIRV_PACKET_FORM_COOPERATIVE_MATRIX_MUL_ADD:
      return loom_spirv_emit_cooperative_matrix_mul_add_packet(state, packet,
                                                               row);
    case LOOM_SPIRV_PACKET_FORM_CONTROL_BARRIER:
      return loom_spirv_emit_control_barrier_packet(state, row);
    case LOOM_SPIRV_PACKET_FORM_GROUP_NON_UNIFORM_UNARY:
    case LOOM_SPIRV_PACKET_FORM_GROUP_NON_UNIFORM_ARITHMETIC:
    case LOOM_SPIRV_PACKET_FORM_GROUP_NON_UNIFORM_BINARY:
      return loom_spirv_emit_group_non_uniform_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_ATOMIC:
      return loom_spirv_emit_atomic_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_ATOMIC_COMPARE_EXCHANGE:
      return loom_spirv_emit_atomic_compare_exchange_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_ATOMIC_FLOAT_BITCAST:
      return loom_spirv_emit_atomic_float_bitcast_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_ATOMIC_FLOAT_CAS:
      return loom_spirv_emit_atomic_float_cas_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_ATOMIC_FLOAT_COMPARE_EXCHANGE:
      return loom_spirv_emit_atomic_float_compare_exchange_packet(state, packet,
                                                                  row);
    case LOOM_SPIRV_PACKET_FORM_EXTENDED_INSTRUCTION:
    case LOOM_SPIRV_PACKET_FORM_COMPONENT_CALL:
      return loom_spirv_emit_math_packet(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_UNSUPPORTED:
      break;
  }
  IREE_CHECK_UNREACHABLE("verified SPIR-V binary packet row");
  return iree_ok_status();
}

static iree_status_t loom_spirv_emit_low_func_call(
    loom_spirv_emit_state_t* state, const loom_op_t* op) {
  loom_spirv_function_emission_plan_t* callee =
      loom_spirv_emit_lookup_function(state, loom_low_func_call_callee(op));
  const loom_value_slice_t arguments = loom_low_func_call_operands(op);
  const iree_host_size_t operand_count = arguments.count + 3;
  uint32_t inline_operands[16] = {0};
  uint32_t* operands = inline_operands;
  if (operand_count > IREE_ARRAYSIZE(inline_operands)) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(state->scratch_arena, operand_count,
                                  sizeof(*operands), (void**)&operands));
  }

  const uint32_t call_result_id = loom_spirv_emit_allocate_id(state);
  operands[0] = callee->result_type_id;
  operands[1] = call_result_id;
  operands[2] = callee->function_id;
  for (iree_host_size_t i = 0; i < arguments.count; ++i) {
    loom_spirv_module_value_ref_t argument = {0};
    IREE_RETURN_IF_ERROR(
        loom_spirv_emit_lookup_value(state, arguments.values[i], &argument));
    operands[3 + i] = argument.id;
  }
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      LOOM_SPIRV_OP_FUNCTION_CALL, operands, operand_count));
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_merge_function_requirements(state, callee));

  const loom_value_slice_t results = loom_low_func_call_results(op);
  if (results.count == 0) {
    return iree_ok_status();
  }
  if (results.count == 1) {
    const loom_spirv_module_value_ref_t result_ref = {
        .id = call_result_id,
        .type_id = callee->result_type_ids[0],
        .value_type = callee->function->result_types[0],
    };
    return loom_spirv_emit_define_value(state, results.values[0], result_ref,
                                        /*emit_name=*/true);
  }
  for (uint16_t i = 0; i < results.count; ++i) {
    const uint32_t result_id = loom_spirv_emit_allocate_id(state);
    const uint32_t extract_operands[] = {
        callee->result_type_ids[i],
        result_id,
        call_result_id,
        i,
    };
    IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
        loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
        LOOM_SPIRV_OP_COMPOSITE_EXTRACT, extract_operands,
        IREE_ARRAYSIZE(extract_operands)));
    const loom_spirv_module_value_ref_t result_ref = {
        .id = result_id,
        .type_id = callee->result_type_ids[i],
        .value_type = callee->function->result_types[i],
    };
    IREE_RETURN_IF_ERROR(loom_spirv_emit_define_value(
        state, results.values[i], result_ref, /*emit_name=*/true));
  }
  return iree_ok_status();
}

iree_status_t loom_spirv_emit_low_op(loom_spirv_emit_state_t* state,
                                     const loom_op_t* op) {
  if (loom_traits_are_compile_time_only(op->traits)) {
    if (op->result_count == 0) {
      return iree_ok_status();
    }
    IREE_ASSERT(loom_traits_are_fact_identity(op->traits));
    IREE_ASSERT_EQ(op->operand_count, op->result_count);
    const loom_value_id_t* operands = loom_op_const_operands(op);
    const loom_value_id_t* results = loom_op_const_results(op);
    for (uint16_t i = 0; i < op->result_count; ++i) {
      loom_spirv_module_value_ref_t value_ref = {0};
      IREE_RETURN_IF_ERROR(
          loom_spirv_emit_lookup_value(state, operands[i], &value_ref));
      IREE_RETURN_IF_ERROR(loom_spirv_emit_define_value(
          state, results[i], value_ref, /*emit_name=*/false));
    }
    return iree_ok_status();
  }
  if (loom_low_scf_if_isa(op)) {
    return loom_spirv_emit_scf_if(state, op);
  }
  if (loom_low_unreachable_isa(op)) {
    return loom_spirv_binary_write_instruction(
        loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
        LOOM_SPIRV_OP_UNREACHABLE, NULL, 0);
  }
  if (loom_low_scf_for_isa(op)) {
    return loom_spirv_emit_scf_for(state, op);
  }
  if (loom_low_scf_while_isa(op)) {
    return loom_spirv_emit_scf_while(state, op);
  }
  if (loom_low_func_call_isa(op)) {
    return loom_spirv_emit_low_func_call(state, op);
  }
  if (loom_low_func_exit_isa(op)) {
    return loom_spirv_emit_func_exit(state, op);
  }
  if (loom_low_scf_yield_isa(op) || loom_low_scf_condition_isa(op)) {
    IREE_CHECK_UNREACHABLE("verified SPIR-V low.scf terminator parent");
    return iree_ok_status();
  }
  if (loom_low_resource_isa(op)) {
    IREE_ASSERT_EQ(state->abi_plan.kind,
                   LOOM_SPIRV_MODULE_ABI_PLAN_HAL_KERNEL_RAW_BDA);
    loom_spirv_module_abi_context_t context =
        loom_spirv_emit_abi_context(state);
    return loom_spirv_module_abi_materialize_resource(&context,
                                                      &state->abi_plan, op);
  }
  if (loom_low_storage_reserve_isa(op) || loom_low_storage_address_isa(op)) {
    const loom_spirv_module_storage_context_t storage_context =
        loom_spirv_emit_storage_context(state);
    if (loom_low_storage_reserve_isa(op)) {
      return loom_spirv_module_storage_reserve(&state->storage,
                                               &storage_context, op);
    }
    loom_spirv_module_value_ref_t value_ref = {0};
    IREE_RETURN_IF_ERROR(loom_spirv_module_storage_emit_address(
        &state->storage, &storage_context, op, &value_ref));
    const loom_spirv_feature_bits_t feature_bits =
        loom_spirv_scalar_type_descriptor(value_ref.value_type.scalar_type)
            ->required_feature_bits;
    state->required_feature_bits |= feature_bits;
    loom_spirv_module_builder_require_feature_bits(state->builder,
                                                   feature_bits);
    return loom_spirv_emit_define_value(
        state, loom_low_storage_address_result(op), value_ref, true);
  }
  if (loom_low_copy_isa(op) || loom_low_move_isa(op)) {
    return loom_spirv_emit_transfer(state, op);
  }

  loom_low_descriptor_packet_t packet = {0};
  loom_low_descriptor_packet_initialize(state->function_plan->descriptor_set,
                                        op, &packet);
  if (packet.kind == LOOM_LOW_DESCRIPTOR_PACKET_NONE) {
    IREE_CHECK_UNREACHABLE("verified SPIR-V structural op");
    return iree_ok_status();
  }
  return loom_spirv_emit_descriptor_packet(state, op, &packet);
}

iree_status_t loom_spirv_emit_return(loom_spirv_emit_state_t* state,
                                     const loom_op_t* op) {
  if (state->function_plan->is_entry) {
    loom_spirv_module_abi_context_t context =
        loom_spirv_emit_abi_context(state);
    IREE_RETURN_IF_ERROR(loom_spirv_module_abi_store_return_values(
        &context, &state->abi_plan, op));
    return loom_spirv_binary_write_instruction(
        loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
        LOOM_SPIRV_OP_RETURN, NULL, 0);
  }

  const loom_value_slice_t values = loom_low_return_values(op);
  if (values.count == 0) {
    return loom_spirv_binary_write_instruction(
        loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
        LOOM_SPIRV_OP_RETURN, NULL, 0);
  }
  loom_spirv_module_value_ref_t inline_values[8] = {0};
  loom_spirv_module_value_ref_t* value_refs = inline_values;
  if (values.count > IREE_ARRAYSIZE(inline_values)) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(state->scratch_arena, values.count,
                                  sizeof(*value_refs), (void**)&value_refs));
  }
  for (uint16_t i = 0; i < values.count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_spirv_emit_lookup_value(state, values.values[i], &value_refs[i]));
  }
  uint32_t return_value_id = value_refs[0].id;
  if (values.count > 1) {
    const iree_host_size_t operand_count = values.count + 2;
    uint32_t inline_operands[10] = {0};
    uint32_t* operands = inline_operands;
    if (operand_count > IREE_ARRAYSIZE(inline_operands)) {
      IREE_RETURN_IF_ERROR(
          iree_arena_allocate_array(state->scratch_arena, operand_count,
                                    sizeof(*operands), (void**)&operands));
    }
    return_value_id = loom_spirv_emit_allocate_id(state);
    operands[0] = state->emission_plan->result_type_id;
    operands[1] = return_value_id;
    for (uint16_t i = 0; i < values.count; ++i) {
      operands[2 + i] = value_refs[i].id;
    }
    IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
        loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
        LOOM_SPIRV_OP_COMPOSITE_CONSTRUCT, operands, operand_count));
  }
  const uint32_t return_operands[] = {return_value_id};
  return loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      LOOM_SPIRV_OP_RETURN_VALUE, return_operands,
      IREE_ARRAYSIZE(return_operands));
}

static iree_status_t loom_spirv_emit_float_execution_mode(
    loom_spirv_emit_state_t* state, loom_spirv_feature_bits_t required_feature,
    loom_spirv_execution_mode_t execution_mode, uint32_t bit_width) {
  if (!iree_any_bit_set(state->required_feature_bits, required_feature)) {
    return iree_ok_status();
  }
  const uint32_t operands[] = {
      state->function_id,
      execution_mode,
      bit_width,
  };
  return loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_EXECUTION_MODE),
      LOOM_SPIRV_OP_EXECUTION_MODE, operands, IREE_ARRAYSIZE(operands));
}

static iree_status_t loom_spirv_emit_entry_metadata(
    loom_spirv_emit_state_t* state) {
  const iree_string_view_t entry_name = loom_spirv_emit_export_name(state);
  loom_spirv_module_abi_context_t context = loom_spirv_emit_abi_context(state);
  IREE_RETURN_IF_ERROR(loom_spirv_module_abi_emit_entry_metadata(
      &context, &state->abi_plan, entry_name));
  if (state->abi_plan.kind == LOOM_SPIRV_MODULE_ABI_PLAN_SHADER_ENTRY) {
    const loom_spirv_module_abi_slot_t* slots[] = {state->abi_plan.args,
                                                   state->abi_plan.results};
    const iree_host_size_t counts[] = {state->abi_plan.arg_count,
                                       state->abi_plan.result_count};
    for (iree_host_size_t group = 0; group < IREE_ARRAYSIZE(slots); ++group) {
      for (iree_host_size_t i = 0; i < counts[group]; ++i) {
        IREE_RETURN_IF_ERROR(loom_spirv_entry_interface_declare(
            &state->emission_plan->entry_interface, state->function_id,
            slots[group][i].variable_id, state->scratch_arena));
      }
    }
  } else if (state->abi_plan.bda_root.variable_id != 0) {
    IREE_RETURN_IF_ERROR(loom_spirv_entry_interface_declare(
        &state->emission_plan->entry_interface, state->function_id,
        state->abi_plan.bda_root.variable_id, state->scratch_arena));
  }
  uint32_t workgroup_size_x = 1;
  uint32_t workgroup_size_y = 1;
  uint32_t workgroup_size_z = 1;
  if (loom_low_kernel_def_isa(state->function_op)) {
    const int64_t x = loom_low_kernel_def_workgroup_size_x(state->function_op);
    const int64_t y = loom_low_kernel_def_workgroup_size_y(state->function_op);
    const int64_t z = loom_low_kernel_def_workgroup_size_z(state->function_op);
    workgroup_size_x = x > 0 ? (uint32_t)x : 1u;
    workgroup_size_y = y > 0 ? (uint32_t)y : 1u;
    workgroup_size_z = z > 0 ? (uint32_t)z : 1u;
  }
  const uint32_t execution_mode_operands[] = {
      state->function_id, LOOM_SPIRV_EXECUTION_MODE_LOCAL_SIZE,
      workgroup_size_x,   workgroup_size_y,
      workgroup_size_z,
  };
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_EXECUTION_MODE),
      LOOM_SPIRV_OP_EXECUTION_MODE, execution_mode_operands,
      IREE_ARRAYSIZE(execution_mode_operands)));
  IREE_RETURN_IF_ERROR(loom_spirv_emit_float_execution_mode(
      state, LOOM_SPIRV_FEATURE_FLOAT32_DENORM_PRESERVE,
      LOOM_SPIRV_EXECUTION_MODE_DENORM_PRESERVE, 32));
  IREE_RETURN_IF_ERROR(loom_spirv_emit_float_execution_mode(
      state,
      LOOM_SPIRV_FEATURE_FLOAT16_64_DENORM_PRESERVE |
          LOOM_SPIRV_FEATURE_FLOAT16_DENORM_PRESERVE,
      LOOM_SPIRV_EXECUTION_MODE_DENORM_PRESERVE, 16));
  IREE_RETURN_IF_ERROR(loom_spirv_emit_float_execution_mode(
      state,
      LOOM_SPIRV_FEATURE_FLOAT16_64_DENORM_PRESERVE |
          LOOM_SPIRV_FEATURE_FLOAT64_DENORM_PRESERVE,
      LOOM_SPIRV_EXECUTION_MODE_DENORM_PRESERVE, 64));
  IREE_RETURN_IF_ERROR(loom_spirv_emit_float_execution_mode(
      state,
      LOOM_SPIRV_FEATURE_FLOAT16_64_ROUNDING_RTE |
          LOOM_SPIRV_FEATURE_FLOAT16_ROUNDING_RTE,
      LOOM_SPIRV_EXECUTION_MODE_ROUNDING_MODE_RTE, 16));
  IREE_RETURN_IF_ERROR(loom_spirv_emit_float_execution_mode(
      state,
      LOOM_SPIRV_FEATURE_FLOAT16_64_ROUNDING_RTE |
          LOOM_SPIRV_FEATURE_FLOAT64_ROUNDING_RTE,
      LOOM_SPIRV_EXECUTION_MODE_ROUNDING_MODE_RTE, 64));
  IREE_RETURN_IF_ERROR(loom_spirv_emit_float_execution_mode(
      state, LOOM_SPIRV_FEATURE_FLOAT32_ROUNDING_RTE,
      LOOM_SPIRV_EXECUTION_MODE_ROUNDING_MODE_RTE, 32));
  IREE_RETURN_IF_ERROR(loom_spirv_emit_float_execution_mode(
      state, LOOM_SPIRV_FEATURE_FLOAT16_SIGNED_ZERO_INF_NAN_PRESERVE,
      LOOM_SPIRV_EXECUTION_MODE_SIGNED_ZERO_INF_NAN_PRESERVE, 16));
  IREE_RETURN_IF_ERROR(loom_spirv_emit_float_execution_mode(
      state, LOOM_SPIRV_FEATURE_FLOAT32_SIGNED_ZERO_INF_NAN_PRESERVE,
      LOOM_SPIRV_EXECUTION_MODE_SIGNED_ZERO_INF_NAN_PRESERVE, 32));
  IREE_RETURN_IF_ERROR(loom_spirv_emit_float_execution_mode(
      state, LOOM_SPIRV_FEATURE_FLOAT64_SIGNED_ZERO_INF_NAN_PRESERVE,
      LOOM_SPIRV_EXECUTION_MODE_SIGNED_ZERO_INF_NAN_PRESERVE, 64));
  return iree_ok_status();
}

static iree_status_t loom_spirv_emit_prepare_function_signature(
    loom_spirv_emit_state_t* state) {
  loom_spirv_function_emission_plan_t* emission = state->emission_plan;
  const loom_spirv_function_plan_t* function = emission->function;
  if (function->is_entry) {
    IREE_RETURN_IF_ERROR(loom_spirv_emit_type_void(state->type_context,
                                                   &emission->result_type_id));
  } else {
    uint32_t* parameter_type_ids = NULL;
    if (function->parameter_count != 0) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          state->scratch_arena, function->parameter_count,
          sizeof(*parameter_type_ids), (void**)&parameter_type_ids));
    }
    for (uint16_t i = 0; i < function->parameter_count; ++i) {
      IREE_RETURN_IF_ERROR(loom_spirv_emit_type_id_for_value_type(
          state->type_context, function->parameter_types[i],
          &parameter_type_ids[i]));
    }
    emission->parameter_type_ids = parameter_type_ids;

    uint32_t* result_type_ids = NULL;
    if (function->result_count != 0) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          state->scratch_arena, function->result_count,
          sizeof(*result_type_ids), (void**)&result_type_ids));
    }
    for (uint16_t i = 0; i < function->result_count; ++i) {
      IREE_RETURN_IF_ERROR(loom_spirv_emit_type_id_for_value_type(
          state->type_context, function->result_types[i], &result_type_ids[i]));
    }
    emission->result_type_ids = result_type_ids;
    if (function->result_count == 0) {
      IREE_RETURN_IF_ERROR(loom_spirv_emit_type_void(
          state->type_context, &emission->result_type_id));
    } else if (function->result_count == 1) {
      emission->result_type_id = result_type_ids[0];
    } else {
      IREE_RETURN_IF_ERROR(loom_spirv_emit_type_struct(
          state->type_context, result_type_ids, function->result_count,
          &emission->result_type_id, /*out_emitted=*/NULL));
    }
  }
  return loom_spirv_emit_type_function(
      state->type_context, emission->result_type_id,
      emission->parameter_type_ids,
      function->is_entry ? 0 : function->parameter_count,
      &emission->function_type_id);
}

static iree_status_t loom_spirv_emit_function_declaration(
    loom_spirv_emit_state_t* state) {
  const loom_func_like_t function =
      loom_func_like_cast(state->module, state->function_op);
  uint32_t function_control = LOOM_SPIRV_FUNCTION_CONTROL_NONE;
  switch (loom_func_like_inline_policy(function)) {
    case LOOM_INLINE_POLICY_INLINE:
      function_control = LOOM_SPIRV_FUNCTION_CONTROL_INLINE_MASK;
      break;
    case LOOM_INLINE_POLICY_NOINLINE:
      function_control = LOOM_SPIRV_FUNCTION_CONTROL_DONT_INLINE_MASK;
      break;
    case LOOM_INLINE_POLICY_UNSPECIFIED:
    case LOOM_INLINE_POLICY_COUNT_:
      break;
  }
  const uint32_t function_operands[] = {
      state->emission_plan->result_type_id,
      state->function_id,
      function_control,
      state->emission_plan->function_type_id,
  };
  return loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      LOOM_SPIRV_OP_FUNCTION, function_operands,
      IREE_ARRAYSIZE(function_operands));
}

static iree_status_t loom_spirv_emit_function_parameters(
    loom_spirv_emit_state_t* state, const loom_block_t* block) {
  if (state->function_plan->is_entry) {
    return iree_ok_status();
  }
  IREE_ASSERT_EQ(block->arg_count, state->function_plan->parameter_count);
  for (uint16_t i = 0; i < block->arg_count; ++i) {
    const uint32_t parameter_id = loom_spirv_emit_allocate_id(state);
    const uint32_t operands[] = {
        state->emission_plan->parameter_type_ids[i],
        parameter_id,
    };
    IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
        loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
        LOOM_SPIRV_OP_FUNCTION_PARAMETER, operands, IREE_ARRAYSIZE(operands)));
    const loom_spirv_module_value_ref_t parameter_ref = {
        .id = parameter_id,
        .type_id = state->emission_plan->parameter_type_ids[i],
        .value_type = state->function_plan->parameter_types[i],
    };
    IREE_RETURN_IF_ERROR(loom_spirv_emit_define_value(
        state, loom_block_arg_id(block, i), parameter_ref, /*emit_name=*/true));
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_emit_function_entry_block(
    loom_spirv_emit_state_t* state, const loom_block_t* block) {
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_label_id(state, loom_spirv_emit_allocate_id(state)));
  state->function_variable_position =
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION)
          ->word_count;
  if (state->function_plan->is_entry) {
    loom_spirv_module_abi_context_t context =
        loom_spirv_emit_abi_context(state);
    IREE_RETURN_IF_ERROR(loom_spirv_module_abi_materialize_entry_args(
        &context, &state->abi_plan));
  }
  for (const loom_op_t* op = block->first_op; op != NULL; op = op->next_op) {
    if (loom_low_return_isa(op)) {
      IREE_RETURN_IF_ERROR(loom_spirv_emit_return(state, op));
    } else {
      IREE_RETURN_IF_ERROR(loom_spirv_emit_low_op(state, op));
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_emit_function_body(
    loom_spirv_emit_state_t* state) {
  const loom_block_t* block = loom_region_const_entry_block(state->body);
  IREE_RETURN_IF_ERROR(loom_spirv_emit_function_entry_block(state, block));
  return loom_spirv_binary_write_instruction(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      LOOM_SPIRV_OP_FUNCTION_END, NULL, 0);
}

static iree_status_t loom_spirv_emit_function_contents(
    loom_spirv_emit_state_t* state) {
  const loom_region_t* body = loom_low_function_const_body(state->function_op);
  IREE_ASSERT(body != NULL);
  IREE_ASSERT_NE(body->block_count, 0u);
  state->body = body;
  const loom_block_t* entry_block = loom_region_const_entry_block(body);
  IREE_ASSERT_EQ(state->emission_plan->function_id, 0u);
  state->function_id = loom_spirv_emit_allocate_id(state);
  state->emission_plan->function_id = state->function_id;
  IREE_RETURN_IF_ERROR(
      loom_spirv_emit_op_name(state, state->function_op, state->function_id,
                              loom_spirv_emit_function_name(state)));
  if (state->function_plan->is_entry) {
    loom_spirv_module_abi_context_t context =
        loom_spirv_emit_abi_context(state);
    IREE_RETURN_IF_ERROR(loom_spirv_module_abi_build_plan(&context, entry_block,
                                                          &state->abi_plan));
  }
  IREE_RETURN_IF_ERROR(loom_spirv_emit_prepare_function_signature(state));
  IREE_RETURN_IF_ERROR(loom_spirv_emit_function_declaration(state));
  IREE_RETURN_IF_ERROR(loom_spirv_emit_function_parameters(state, entry_block));
  IREE_RETURN_IF_ERROR(loom_spirv_emit_function_body(state));
  const loom_spirv_module_storage_context_t storage_context =
      loom_spirv_emit_storage_context(state);
  IREE_RETURN_IF_ERROR(loom_spirv_module_storage_finish(
      &state->storage, &storage_context, &state->required_feature_bits));
  if (!*state->context->accepted) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_spirv_binary_insert_words(
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION),
      state->function_variable_position, state->function_variables.words,
      state->function_variables.word_count));
  state->emission_plan->memory.prefix_word_count =
      state->function_variables.word_count;
  state->required_feature_bits = loom_spirv_feature_bits_with_float_modes(
      state->required_feature_bits,
      loom_spirv_function_plan_target_bundle(state->function_plan)
          ->config->contract_feature_bits);
  state->emission_plan->required_feature_bits = state->required_feature_bits;
  for (iree_host_size_t i = 0; i < LOOM_SPIRV_BUILTIN_VARIABLE_COUNT; ++i) {
    state->emission_plan->builtin_interface_variable_ids[i] =
        state->builtin_interface_variable_ids[i];
  }
  state->emission_plan->emission_complete = true;
  return state->function_plan->is_entry ? loom_spirv_emit_entry_metadata(state)
                                        : iree_ok_status();
}

static void loom_spirv_emit_function_state_deinitialize(
    loom_spirv_emit_state_t* state) {
  loom_spirv_binary_writer_deinitialize(&state->function_variables);
  if (loom_local_value_domain_is_acquired(&state->value_domain)) {
    loom_local_value_domain_release(&state->value_domain);
  }
}

static iree_status_t loom_spirv_emit_function_state_initialize(
    loom_spirv_function_emission_context_t* context,
    loom_spirv_function_emission_plan_t* emission_plan,
    loom_spirv_emit_state_t* out_state) {
  const loom_spirv_function_plan_t* function_plan = emission_plan->function;
  loom_op_t* low_function_op = function_plan->function_op;
  *out_state = (loom_spirv_emit_state_t){
      .context = context,
      .module = context->module,
      .function_op = low_function_op,
      .function_plan = function_plan,
      .emission_plan = emission_plan,
      .scratch_arena = context->scratch_arena,
      .builder = context->builder,
      .type_context = context->type_context,
  };
  loom_spirv_binary_writer_initialize(context->builder->allocator,
                                      &out_state->function_variables);

  const loom_region_t* body = loom_low_function_const_body(low_function_op);
  iree_status_t status = loom_local_value_domain_acquire_for_region_tree(
      context->module, body, context->scratch_arena, &out_state->value_domain);
  if (iree_status_is_ok(status)) {
    status = loom_spirv_module_value_table_initialize(&out_state->value_domain,
                                                      context->scratch_arena,
                                                      &out_state->value_table);
  }
  if (!iree_status_is_ok(status)) {
    loom_spirv_emit_function_state_deinitialize(out_state);
  }
  return status;
}

iree_status_t loom_spirv_emit_low_function(
    loom_spirv_function_emission_context_t* context,
    loom_spirv_function_emission_plan_t* emission_plan) {
  loom_spirv_emit_state_t function_state = {0};
  iree_status_t status = loom_spirv_emit_function_state_initialize(
      context, emission_plan, &function_state);
  if (iree_status_is_ok(status)) {
    status = loom_spirv_emit_function_contents(&function_state);
  }
  loom_spirv_emit_function_state_deinitialize(&function_state);
  return status;
}

iree_status_t loom_spirv_emit_entry_interfaces(
    const loom_spirv_program_plan_t* program,
    const loom_spirv_function_emission_plan_t* emission_plans,
    loom_spirv_module_builder_t* builder, iree_arena_allocator_t* arena,
    iree_diagnostic_emitter_t emitter, bool* accepted) {
  const bool all_globals =
      builder->feature_set.minimum_spirv_version >= LOOM_SPIRV_VERSION_1_4;
  uint32_t inline_operands[16];
  uint32_t* overflow_operands = NULL;
  iree_host_size_t capacity = 0;
  for (iree_host_size_t i = 0; i < program->function_count && *accepted; ++i) {
    const loom_spirv_function_emission_plan_t* plan = &emission_plans[i];
    if (!plan->function->is_entry) {
      continue;
    }
    const iree_host_size_t count_bound =
        LOOM_SPIRV_BUILTIN_VARIABLE_COUNT +
        (all_globals ? plan->entry_interface.count : 0);
    uint32_t* operands = inline_operands;
    if (count_bound > IREE_ARRAYSIZE(inline_operands)) {
      IREE_RETURN_IF_ERROR(iree_arena_grow_array(
          arena, 0, count_bound, sizeof(*overflow_operands), &capacity,
          (void**)&overflow_operands));
      operands = overflow_operands;
    }
    iree_host_size_t count = 0;
    for (iree_host_size_t j = 0; j < LOOM_SPIRV_BUILTIN_VARIABLE_COUNT; ++j) {
      if (plan->builtin_interface_variable_ids[j]) {
        operands[count++] = plan->builtin_interface_variable_ids[j];
      }
    }
    if (all_globals) {
      for (iree_host_size_t j = 0; j < plan->entry_interface.count; ++j) {
        operands[count++] = plan->entry_interface.variables[j]->id;
      }
    }
    iree_string_view_t entry_name =
        loom_spirv_function_plan_target_bundle(plan->function)
            ->export_plan->export_symbol;
    if (iree_string_view_is_empty(entry_name)) {
      entry_name = loom_spirv_emit_symbol_name(program->module,
                                               plan->function->symbol_ref);
    }
    const uint32_t prefix[] = {LOOM_SPIRV_EXECUTION_MODEL_GL_COMPUTE,
                               plan->function_id};
    loom_diagnostic_export_scope_t scope = {
        .export_name =
            loom_target_facts_export_name(plan->function->target_facts),
        .target = emitter,
    };
    IREE_RETURN_IF_ERROR(loom_spirv_module_builder_emit_string(
        builder, LOOM_SPIRV_MODULE_SECTION_ENTRY_POINT,
        LOOM_SPIRV_OP_ENTRY_POINT, prefix, IREE_ARRAYSIZE(prefix), entry_name,
        operands, count, loom_diagnostic_export_scope_emitter(&scope),
        plan->function->function_op, accepted));
  }
  return iree_ok_status();
}
