// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/emit/wasm/function_body.h"

#include <string.h>

#include "iree/base/internal/math.h"
#include "loom/codegen/low/representation_binding.h"
#include "loom/error/error_catalog.h"
#include "loom/error/parameter.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/low/storage.h"
#include "loom/ops/op_defs.h"
#include "loom/target/arch/wasm/descriptors/descriptors.h"
#include "loom/target/artifact_diagnostics.h"
#include "loom/target/emit/wasm/binary_writer.h"
#include "loom/target/emit/wasm/types.h"

enum {
  LOOM_WASM_OPCODE_UNREACHABLE = 0x00,
  LOOM_WASM_OPCODE_BLOCK = 0x02,
  LOOM_WASM_OPCODE_LOOP = 0x03,
  LOOM_WASM_OPCODE_END = 0x0B,
  LOOM_WASM_OPCODE_ELSE = 0x05,
  LOOM_WASM_OPCODE_IF = 0x04,
  LOOM_WASM_OPCODE_BR = 0x0C,
  LOOM_WASM_OPCODE_CALL = 0x10,
  LOOM_WASM_OPCODE_RETURN = 0x0F,
  LOOM_WASM_OPCODE_SELECT = 0x1B,
  LOOM_WASM_OPCODE_LOCAL_GET = 0x20,
  LOOM_WASM_OPCODE_LOCAL_SET = 0x21,
  LOOM_WASM_OPCODE_I32_EQZ = 0x45,
  LOOM_WASM_OPCODE_I32_LT_S = 0x48,
  LOOM_WASM_OPCODE_I32_LT_U = 0x49,
  LOOM_WASM_OPCODE_I32_ADD = 0x6A,
  LOOM_WASM_OPCODE_I32_SUB = 0x6B,
};

enum {
  LOOM_WASM_BLOCK_TYPE_EMPTY = 0x40,
};

typedef struct loom_wasm_local_layout_t {
  // Allocator used for local metadata arrays.
  iree_allocator_t allocator;
  // Wasm value types indexed by final Wasm local index.
  loom_wasm_value_type_t* local_types;
  // Number of Wasm locals including parameters.
  iree_host_size_t local_type_count;
  // Allocated local type capacity.
  iree_host_size_t local_type_capacity;
  // Number of ABI parameter locals at the start of |local_types|.
  uint32_t parameter_count;
} loom_wasm_local_layout_t;

typedef struct loom_wasm_emit_state_t {
  // Prepared module-wide physical program.
  const loom_wasm_program_plan_t* program;
  // Prepared function being emitted.
  const loom_wasm_function_plan_t* function;
  // Source-scoped sink for program and format rejection.
  iree_diagnostic_emitter_t diagnostic_emitter;
  // False after rejection, independently of diagnostic-sink success.
  bool accepted;
  // Next allocation-resolved structural copy group in source order.
  uint32_t next_packet_move;
  // Mutable copy of the prepared local namespace.
  loom_wasm_local_layout_t locals;
  // Mutable body payload writer.
  loom_wasm_binary_writer_t writer;
  // Structural facts observed while emitting the function body.
  loom_wasm_function_body_flags_t flags;
} loom_wasm_emit_state_t;

static iree_status_t loom_wasm_write_opcode(loom_wasm_binary_writer_t* writer,
                                            uint32_t encoding_id) {
  if (encoding_id <= UINT8_MAX) {
    return loom_wasm_binary_write_u8(writer, (uint8_t)encoding_id);
  }
  const uint32_t prefix = encoding_id >> 8;
  const uint32_t subopcode = encoding_id & 0xFFu;
  IREE_RETURN_IF_ERROR(loom_wasm_binary_write_u8(writer, (uint8_t)prefix));
  return loom_wasm_binary_write_u32_leb(writer, subopcode);
}

static void loom_wasm_local_layout_deinitialize(
    loom_wasm_local_layout_t* layout) {
  iree_allocator_free(layout->allocator, layout->local_types);
  *layout = (loom_wasm_local_layout_t){0};
}

static iree_status_t loom_wasm_local_layout_reserve_types(
    loom_wasm_local_layout_t* layout, iree_host_size_t minimum_capacity) {
  if (minimum_capacity <= layout->local_type_capacity) {
    return iree_ok_status();
  }
  iree_host_size_t new_capacity =
      layout->local_type_capacity ? layout->local_type_capacity * 2 : 16;
  if (new_capacity < layout->local_type_capacity ||
      new_capacity < minimum_capacity) {
    new_capacity = minimum_capacity;
  }
  iree_host_size_t byte_length = 0;
  if (!iree_host_size_checked_mul(new_capacity, sizeof(*layout->local_types),
                                  &byte_length)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "Wasm local type table size overflow");
  }
  IREE_RETURN_IF_ERROR(iree_allocator_realloc(layout->allocator, byte_length,
                                              (void**)&layout->local_types));
  layout->local_type_capacity = new_capacity;
  return iree_ok_status();
}

static iree_status_t loom_wasm_local_layout_append_type(
    loom_wasm_emit_state_t* state, const loom_op_t* op,
    loom_wasm_value_type_t value_type, uint32_t* out_local_index) {
  loom_wasm_local_layout_t* layout = &state->locals;
  if (layout->local_type_count >= UINT32_MAX) {
    state->accepted = false;
    return loom_target_artifact_emit_limit(
        state->diagnostic_emitter, op, IREE_SV("Wasm"), IREE_SV("local count"),
        (uint64_t)layout->local_type_count + 1, UINT32_MAX);
  }
  IREE_RETURN_IF_ERROR(loom_wasm_local_layout_reserve_types(
      layout, layout->local_type_count + 1));
  *out_local_index = (uint32_t)layout->local_type_count;
  layout->local_types[layout->local_type_count++] = value_type;
  return iree_ok_status();
}

static iree_status_t loom_wasm_local_layout_initialize(
    const loom_wasm_function_plan_t* function, iree_allocator_t allocator,
    loom_wasm_local_layout_t* out_layout) {
  *out_layout = (loom_wasm_local_layout_t){
      .allocator = allocator,
      .parameter_count = function->parameter_count,
  };
  if (function->local_count == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_wasm_local_layout_reserve_types(out_layout, function->local_count));
  memcpy(out_layout->local_types, function->local_types,
         function->local_count * sizeof(*function->local_types));
  out_layout->local_type_count = function->local_count;
  return iree_ok_status();
}

static void loom_wasm_value_ordinals_acquire(
    const loom_wasm_emit_state_t* state) {
  loom_module_t* module = state->program->module;
  loom_module_value_ordinal_scratch_acquire(module);
  for (loom_value_ordinal_t value_ordinal = 0;
       value_ordinal < state->function->value_count; ++value_ordinal) {
    loom_module_value_ordinal_scratch_set(
        module, state->function->value_ids[value_ordinal], value_ordinal);
  }
}

static void loom_wasm_value_ordinals_release(
    const loom_wasm_emit_state_t* state) {
  loom_module_t* module = state->program->module;
  for (loom_value_ordinal_t value_ordinal = 0;
       value_ordinal < state->function->value_count; ++value_ordinal) {
    loom_module_value_ordinal_scratch_clear(
        module, state->function->value_ids[value_ordinal]);
  }
  loom_module_value_ordinal_scratch_release(module);
}

// Returns the planned register-unit span, including dead units. Unused
// structured results have an empty span and need no destination writes.
static loom_wasm_value_locals_t loom_wasm_value_locals(
    const loom_wasm_emit_state_t* state, loom_value_id_t value_id) {
  const loom_value_ordinal_t value_ordinal =
      loom_module_value_ordinal_scratch_lookup(state->program->module,
                                               value_id);
  IREE_ASSERT(value_ordinal != LOOM_VALUE_ORDINAL_INVALID &&
                  value_ordinal < state->function->value_count,
              "prepared Wasm value %u must be in the function value domain",
              (unsigned)value_id);
  IREE_ASSERT_EQ(state->function->value_ids[value_ordinal], value_id);
  return state->function->locals_by_value_ordinal[value_ordinal];
}

// Instruction packets and callable ABI values each occupy one register unit.
static uint32_t loom_wasm_local_index(const loom_wasm_emit_state_t* state,
                                      loom_value_id_t value_id) {
  const loom_wasm_value_locals_t locals =
      loom_wasm_value_locals(state, value_id);
  IREE_ASSERT_EQ(locals.count, 1);
  const uint32_t local_index = state->function->local_indices[locals.start];
  IREE_ASSERT(local_index != LOOM_WASM_PROGRAM_INDEX_NONE,
              "prepared Wasm value %u must have a physical local",
              (unsigned)value_id);
  return local_index;
}

static iree_status_t loom_wasm_emit_local_get_index(
    loom_wasm_emit_state_t* state, uint32_t local_index) {
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_LOCAL_GET));
  return loom_wasm_binary_write_u32_leb(&state->writer, local_index);
}

// Keep local access encoding shared across instruction handlers instead of
// duplicating the variable-length write and buffer-growth paths in each one.
IREE_ATTRIBUTE_NOINLINE static iree_status_t loom_wasm_emit_local_get(
    loom_wasm_emit_state_t* state, loom_value_id_t value_id) {
  return loom_wasm_emit_local_get_index(state,
                                        loom_wasm_local_index(state, value_id));
}

static iree_status_t loom_wasm_emit_local_set_index(
    loom_wasm_emit_state_t* state, uint32_t local_index) {
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_LOCAL_SET));
  return loom_wasm_binary_write_u32_leb(&state->writer, local_index);
}

// Share the same encoding boundary for writes as for local reads.
IREE_ATTRIBUTE_NOINLINE static iree_status_t loom_wasm_emit_local_set(
    loom_wasm_emit_state_t* state, loom_value_id_t value_id) {
  return loom_wasm_emit_local_set_index(state,
                                        loom_wasm_local_index(state, value_id));
}

// Memargs use the natural alignment of the access even for unaligned
// addresses. Wasm treats it as a hint. A lane access encodes its lane byte
// after the optional unsigned displacement, which defaults to zero.
static iree_status_t loom_wasm_emit_memarg(
    loom_wasm_emit_state_t* state, const loom_low_descriptor_layout_t* layout,
    loom_named_attr_slice_t attrs) {
  state->flags |= LOOM_WASM_FUNCTION_BODY_FLAG_USES_MEMORY;
  const loom_low_descriptor_set_t* descriptor_set =
      loom_wasm_core_simd128_descriptor_set();
  const uint32_t width_bytes =
      descriptor_set->effects[layout->effect_start].width_bits / 8u;
  const bool has_lane =
      layout->encoding_format_id == WASM_CORE_SIMD128_FORMAT_LANE_MEMARG;
  const loom_attribute_t offset =
      has_lane ? loom_wasm_core_simd128_format_lane_memarg_offset(attrs)
               : loom_wasm_core_simd128_format_memarg_offset(attrs);
  IREE_RETURN_IF_ERROR(loom_wasm_binary_write_u32_leb(
      &state->writer, iree_math_count_trailing_zeros_u32(width_bytes)));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u32_leb(&state->writer, (uint32_t)offset.i64));
  if (has_lane) {
    IREE_RETURN_IF_ERROR(loom_wasm_binary_write_u8(
        &state->writer,
        (uint8_t)loom_wasm_core_simd128_format_lane_memarg_lane(attrs).i64));
  }
  return iree_ok_status();
}

// The canonical dictionary sorts lane10 before lane2. The binary mask is
// always in numeric lane order.
static iree_status_t loom_wasm_emit_shuffle(loom_wasm_binary_writer_t* writer,
                                            loom_named_attr_slice_t attrs) {
  const uint8_t lanes[] = {
      (uint8_t)loom_wasm_core_simd128_format_shuffle_lane0(attrs).i64,
      (uint8_t)loom_wasm_core_simd128_format_shuffle_lane1(attrs).i64,
      (uint8_t)loom_wasm_core_simd128_format_shuffle_lane2(attrs).i64,
      (uint8_t)loom_wasm_core_simd128_format_shuffle_lane3(attrs).i64,
      (uint8_t)loom_wasm_core_simd128_format_shuffle_lane4(attrs).i64,
      (uint8_t)loom_wasm_core_simd128_format_shuffle_lane5(attrs).i64,
      (uint8_t)loom_wasm_core_simd128_format_shuffle_lane6(attrs).i64,
      (uint8_t)loom_wasm_core_simd128_format_shuffle_lane7(attrs).i64,
      (uint8_t)loom_wasm_core_simd128_format_shuffle_lane8(attrs).i64,
      (uint8_t)loom_wasm_core_simd128_format_shuffle_lane9(attrs).i64,
      (uint8_t)loom_wasm_core_simd128_format_shuffle_lane10(attrs).i64,
      (uint8_t)loom_wasm_core_simd128_format_shuffle_lane11(attrs).i64,
      (uint8_t)loom_wasm_core_simd128_format_shuffle_lane12(attrs).i64,
      (uint8_t)loom_wasm_core_simd128_format_shuffle_lane13(attrs).i64,
      (uint8_t)loom_wasm_core_simd128_format_shuffle_lane14(attrs).i64,
      (uint8_t)loom_wasm_core_simd128_format_shuffle_lane15(attrs).i64,
  };
  return loom_wasm_binary_write_bytes(writer, lanes, sizeof(lanes));
}

// The descriptor determines the wire format. Its generated field readers
// only exist when every instruction in that format agrees on the schema.
static iree_status_t loom_wasm_emit_immediates(
    loom_wasm_emit_state_t* state, const loom_low_descriptor_layout_t* layout,
    loom_named_attr_slice_t attrs) {
  loom_wasm_binary_writer_t* writer = &state->writer;
  switch (layout->encoding_format_id) {
    case WASM_CORE_SIMD128_FORMAT_SLEB32:
      return loom_wasm_binary_write_i32_leb(
          writer, (int32_t)(uint32_t)
                      loom_wasm_core_simd128_format_sleb32_i32_value(attrs)
                          .i64);
    case WASM_CORE_SIMD128_FORMAT_SLEB64:
      return loom_wasm_binary_write_i64_leb(
          writer, loom_wasm_core_simd128_format_sleb64_i64_value(attrs).i64);
    case WASM_CORE_SIMD128_FORMAT_F32:
      return loom_wasm_binary_write_u32_le(
          writer, (uint32_t)loom_wasm_core_simd128_format_f32_bits(attrs).i64);
    case WASM_CORE_SIMD128_FORMAT_F64:
      return loom_wasm_binary_write_u64_le(
          writer, (uint64_t)loom_wasm_core_simd128_format_f64_bits(attrs).i64);
    case WASM_CORE_SIMD128_FORMAT_V128: {
      IREE_RETURN_IF_ERROR(loom_wasm_binary_write_u64_le(
          writer,
          (uint64_t)loom_wasm_core_simd128_format_v128_lo64(attrs).i64));
      return loom_wasm_binary_write_u64_le(
          writer, (uint64_t)loom_wasm_core_simd128_format_v128_hi64(attrs).i64);
    }
    case WASM_CORE_SIMD128_FORMAT_LANE_INDEX:
      return loom_wasm_binary_write_u8(
          writer,
          (uint8_t)loom_wasm_core_simd128_format_lane_index_lane(attrs).i64);
    case WASM_CORE_SIMD128_FORMAT_SHUFFLE:
      return loom_wasm_emit_shuffle(writer, attrs);
    case WASM_CORE_SIMD128_FORMAT_MEMARG:
    case WASM_CORE_SIMD128_FORMAT_LANE_MEMARG:
      return loom_wasm_emit_memarg(state, layout, attrs);
    default:
      IREE_ASSERT_UNREACHABLE("instruction has no immediate payload");
      IREE_BUILTIN_UNREACHABLE();
  }
}

static iree_status_t loom_wasm_emit_descriptor_packet(
    loom_wasm_emit_state_t* state, const loom_low_descriptor_packet_t* packet) {
  const loom_op_t* op = packet->op;
  const loom_low_descriptor_t* descriptor = packet->descriptor;
  const loom_low_descriptor_set_t* descriptor_set =
      loom_wasm_core_simd128_descriptor_set();
  const loom_low_descriptor_layout_t* layout =
      loom_low_descriptor_layout(descriptor_set, descriptor);
  if (layout->encoding_format_id == WASM_CORE_SIMD128_FORMAT_CONTROL) {
    iree_string_view_t key = loom_low_descriptor_set_string(
        descriptor_set,
        loom_low_descriptor_key_string_ref(descriptor_set, descriptor));
    state->accepted = false;
    const loom_diagnostic_param_t params[] = {
        loom_param_string(state->function->name),
        loom_param_string(key),
        loom_param_string(IREE_SV("wasm.core.simd128")),
        loom_param_string(IREE_SV("wasm-binary")),
    };
    return iree_diagnostic_emit(
        state->diagnostic_emitter,
        &(loom_diagnostic_emission_t){.op = op,
                                      .error = LOOM_ERR_TARGET_053,
                                      .params = params,
                                      .param_count = IREE_ARRAYSIZE(params)});
  }

  // Verified packet operands follow stack order. Every instruction has at
  // most one result, assigned to its prepared Wasm local.
  const loom_value_id_t* operands = loom_op_operands(op);
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_wasm_emit_local_get(state, operands[i]));
  }
  IREE_RETURN_IF_ERROR(
      loom_wasm_write_opcode(&state->writer, descriptor->encoding_id));
  if (layout->encoding_format_id != WASM_CORE_SIMD128_FORMAT_STACK) {
    IREE_RETURN_IF_ERROR(loom_wasm_emit_immediates(
        state, layout, loom_low_descriptor_packet_attrs(op, packet->kind)));
  }
  if (descriptor->result_count) {
    IREE_RETURN_IF_ERROR(
        loom_wasm_emit_local_set(state, loom_op_results(op)[0]));
  }
  return iree_ok_status();
}

static iree_status_t loom_wasm_emit_low_func_call(loom_wasm_emit_state_t* state,
                                                  const loom_op_t* op) {
  loom_value_slice_t operands = loom_low_func_call_operands(op);
  for (iree_host_size_t i = 0; i < operands.count; ++i) {
    IREE_RETURN_IF_ERROR(loom_wasm_emit_local_get(state, operands.values[i]));
  }

  const loom_symbol_ref_t callee = loom_low_func_call_callee(op);
  IREE_ASSERT(loom_symbol_ref_is_valid(callee) && callee.module_id == 0,
              "prepared Wasm calls must name local functions");
  IREE_ASSERT(callee.symbol_id < state->program->symbol_count,
              "prepared Wasm call symbol must be in range");
  const uint32_t function_index =
      state->program->function_indices_by_symbol[callee.symbol_id];
  IREE_ASSERT(function_index != LOOM_WASM_PROGRAM_INDEX_NONE,
              "prepared Wasm call must name an emitted function");
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_CALL));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u32_leb(&state->writer, function_index));

  loom_value_slice_t results = loom_low_func_call_results(op);
  for (iree_host_size_t i = results.count; i > 0; --i) {
    IREE_RETURN_IF_ERROR(
        loom_wasm_emit_local_set(state, results.values[i - 1]));
  }
  return iree_ok_status();
}

static iree_status_t loom_wasm_emit_low_return(loom_wasm_emit_state_t* state,
                                               const loom_op_t* op) {
  loom_value_slice_t values = loom_low_return_values(op);
  for (iree_host_size_t i = 0; i < values.count; ++i) {
    IREE_RETURN_IF_ERROR(loom_wasm_emit_local_get(state, values.values[i]));
  }
  return loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_RETURN);
}

static iree_status_t loom_wasm_emit_op(loom_wasm_emit_state_t* state,
                                       const loom_op_t* op);

static iree_status_t loom_wasm_emit_structured_region_before_terminator(
    loom_wasm_emit_state_t* state, const loom_region_t* region,
    const loom_op_t* terminator) {
  IREE_ASSERT(region != NULL && region->block_count == 1,
              "verified Wasm structured region must have one block");
  IREE_ASSERT(!iree_any_bit_set(region->flags, LOOM_REGION_INSTANCE_FLAG_CFG),
              "verified Wasm structured region must not be CFG form");
  IREE_ASSERT(terminator != NULL,
              "verified Wasm structured region must have a terminator");

  const loom_block_t* block = loom_region_const_entry_block(region);
  const loom_op_t* op = block->first_op;
  for (; op && op != terminator && state->accepted; op = op->next_op) {
    IREE_RETURN_IF_ERROR(loom_wasm_emit_op(state, op));
  }
  IREE_ASSERT(!state->accepted || op == terminator,
              "verified Wasm terminator must belong to its region");
  return iree_ok_status();
}

static iree_status_t loom_wasm_emit_low_func_exit(loom_wasm_emit_state_t* state,
                                                  const loom_op_t* op) {
  const loom_region_t* body = loom_low_func_exit_body(op);
  const loom_block_t* block = loom_region_const_entry_block(body);
  const loom_op_t* return_op = block->last_op;
  IREE_ASSERT(return_op != NULL && loom_low_return_isa(return_op),
              "verified low.func.exit must terminate with low.return");

  IREE_RETURN_IF_ERROR(
      loom_wasm_emit_local_get(state, loom_low_func_exit_condition(op)));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_IF));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_BLOCK_TYPE_EMPTY));
  IREE_RETURN_IF_ERROR(loom_wasm_emit_structured_region_before_terminator(
      state, body, return_op));
  if (!state->accepted) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_wasm_emit_low_return(state, return_op));
  return loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_END);
}

typedef struct loom_wasm_value_move_span_t {
  // Values read before any target local is overwritten.
  const loom_value_id_t* source_values;
  // Values naming the destination locals.
  const loom_value_id_t* target_values;
  // Number of source/target pairs in the span.
  iree_host_size_t value_count;
} loom_wasm_value_move_span_t;

static iree_status_t loom_wasm_emit_parallel_value_move_spans(
    loom_wasm_emit_state_t* state, const loom_wasm_value_move_span_t* spans,
    iree_host_size_t span_count) {
  // Wasm's operand stack acts as cycle scratch: push every original source in
  // forward order and pop them into target locals in reverse order. Expand all
  // units before writing any of them, including across different SSA values.
  const uint32_t* local_indices = state->function->local_indices;
  for (iree_host_size_t span_index = 0; span_index < span_count; ++span_index) {
    const loom_wasm_value_move_span_t* span = &spans[span_index];
    for (iree_host_size_t i = 0; i < span->value_count; ++i) {
      const loom_wasm_value_locals_t target =
          loom_wasm_value_locals(state, span->target_values[i]);
      const loom_wasm_value_locals_t source =
          loom_wasm_value_locals(state, span->source_values[i]);
      for (uint32_t unit = 0; unit < target.count; ++unit) {
        const uint32_t target_local = local_indices[target.start + unit];
        if (target_local == LOOM_WASM_PROGRAM_INDEX_NONE) {
          continue;
        }
        const uint32_t source_local = local_indices[source.start + unit];
        IREE_ASSERT(source_local != LOOM_WASM_PROGRAM_INDEX_NONE,
                    "Wasm edge %u -> %u unit %u must have a live source",
                    span->source_values[i], span->target_values[i], unit);
        if (source_local == target_local) {
          continue;
        }
        IREE_RETURN_IF_ERROR(
            loom_wasm_emit_local_get_index(state, source_local));
      }
    }
  }
  for (iree_host_size_t span_index = span_count; span_index > 0; --span_index) {
    const loom_wasm_value_move_span_t* span = &spans[span_index - 1];
    for (iree_host_size_t i = span->value_count; i > 0; --i) {
      const loom_wasm_value_locals_t target =
          loom_wasm_value_locals(state, span->target_values[i - 1]);
      const loom_wasm_value_locals_t source =
          loom_wasm_value_locals(state, span->source_values[i - 1]);
      for (uint32_t unit = target.count; unit > 0; --unit) {
        const uint32_t target_local = local_indices[target.start + unit - 1];
        if (target_local == LOOM_WASM_PROGRAM_INDEX_NONE) {
          continue;
        }
        const uint32_t source_local = local_indices[source.start + unit - 1];
        if (source_local == target_local) {
          continue;
        }
        IREE_RETURN_IF_ERROR(
            loom_wasm_emit_local_set_index(state, target_local));
      }
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_wasm_emit_value_moves(
    loom_wasm_emit_state_t* state, const loom_value_id_t* source_values,
    const loom_value_id_t* target_values, iree_host_size_t value_count) {
  const loom_wasm_value_move_span_t span = {
      .source_values = source_values,
      .target_values = target_values,
      .value_count = value_count,
  };
  return loom_wasm_emit_parallel_value_move_spans(state, &span, 1);
}

static iree_status_t loom_wasm_emit_packet_moves(loom_wasm_emit_state_t* state,
                                                 const loom_op_t* op) {
  if (state->next_packet_move == state->function->packet_move_count ||
      state->function->packet_moves[state->next_packet_move].op != op) {
    return iree_ok_status();
  }
  const loom_wasm_packet_moves_t* group =
      &state->function->packet_moves[state->next_packet_move++];
  for (iree_host_size_t i = 0; i < group->count; ++i) {
    const loom_wasm_local_move_t* move =
        &state->function->local_moves[group->start + i];
    IREE_RETURN_IF_ERROR(loom_wasm_emit_local_get_index(state, move->source));
    IREE_RETURN_IF_ERROR(loom_wasm_emit_local_set_index(state, move->target));
  }
  return iree_ok_status();
}

static iree_status_t loom_wasm_emit_low_scf_yield_to_results(
    loom_wasm_emit_state_t* state, const loom_op_t* yield,
    const loom_value_id_t* result_values, iree_host_size_t result_count) {
  if (result_count == 0) {
    return iree_ok_status();
  }
  IREE_ASSERT(yield != NULL,
              "verified resultful low.scf region must have a yield");
  loom_value_slice_t yielded_values = loom_low_scf_yield_values(yield);
  IREE_ASSERT_EQ(yielded_values.count, result_count,
                 "verified low.scf yield/result counts must match");
  return loom_wasm_emit_value_moves(state, yielded_values.values, result_values,
                                    result_count);
}

static iree_status_t loom_wasm_emit_low_scf_if(loom_wasm_emit_state_t* state,
                                               const loom_op_t* op) {
  loom_value_slice_t results = loom_low_scf_if_results(op);
  loom_region_t* then_region = loom_low_scf_if_then_region(op);
  loom_region_t* else_region = loom_low_scf_if_else_region(op);

  IREE_ASSERT(results.count == 0 || else_region != NULL,
              "verified resultful low.scf.if must have an else region");
  loom_region_branch_t branch =
      loom_region_branch_cast(state->program->module, (loom_op_t*)op);
  loom_op_t* then_yield =
      loom_region_branch_region_terminator(state->program->module, branch, 0);

  IREE_RETURN_IF_ERROR(
      loom_wasm_emit_local_get(state, loom_low_scf_if_condition(op)));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_IF));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_BLOCK_TYPE_EMPTY));

  IREE_RETURN_IF_ERROR(loom_wasm_emit_structured_region_before_terminator(
      state, then_region, then_yield));
  if (!state->accepted) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_wasm_emit_low_scf_yield_to_results(
      state, then_yield, results.values, results.count));

  if (else_region != NULL) {
    loom_op_t* else_yield =
        loom_region_branch_region_terminator(state->program->module, branch, 1);
    IREE_RETURN_IF_ERROR(
        loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_ELSE));
    IREE_RETURN_IF_ERROR(loom_wasm_emit_structured_region_before_terminator(
        state, else_region, else_yield));
    if (!state->accepted) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_wasm_emit_low_scf_yield_to_results(
        state, else_yield, results.values, results.count));
  }
  return loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_END);
}

static iree_status_t loom_wasm_emit_branch_depth(loom_wasm_emit_state_t* state,
                                                 uint8_t opcode,
                                                 uint32_t depth) {
  IREE_RETURN_IF_ERROR(loom_wasm_binary_write_u8(&state->writer, opcode));
  return loom_wasm_binary_write_u32_leb(&state->writer, depth);
}

static iree_status_t loom_wasm_emit_low_scf_for(loom_wasm_emit_state_t* state,
                                                const loom_op_t* op) {
  const loom_region_t* body_region = loom_low_scf_for_body(op);
  const loom_block_t* body_block = loom_region_const_entry_block(body_region);
  IREE_ASSERT(body_block != NULL && body_block->arg_count > 0,
              "verified Wasm low.scf.for must have a body entry block");
  const loom_op_t* yield = body_block->last_op;
  IREE_ASSERT(yield != NULL && loom_low_scf_yield_isa(yield),
              "verified Wasm low.scf.for must terminate with low.scf.yield");

  const loom_value_slice_t iter_args = loom_low_scf_for_iter_args(op);
  const loom_value_slice_t results = loom_low_scf_for_results(op);
  const loom_value_slice_t yielded_values = loom_low_scf_yield_values(yield);
  IREE_ASSERT_EQ(body_block->arg_count, iter_args.count + 1,
                 "verified Wasm low.scf.for body args must match iter args");
  IREE_ASSERT_EQ(results.count, iter_args.count,
                 "verified Wasm low.scf.for results must match iter args");
  IREE_ASSERT_EQ(yielded_values.count, iter_args.count,
                 "verified Wasm low.scf.for yield must match iter args");

  const loom_value_id_t lower_bound = loom_low_scf_for_lower_bound(op);
  const loom_value_id_t upper_bound = loom_low_scf_for_upper_bound(op);
  const loom_value_id_t step = loom_low_scf_for_step(op);
  const uint8_t compare_opcode =
      loom_low_scf_for_signedness(op) == LOOM_LOW_SCF_FOR_SIGNEDNESS_UNSIGNED
          ? LOOM_WASM_OPCODE_I32_LT_U
          : LOOM_WASM_OPCODE_I32_LT_S;

  // Compute the continuation threshold once. For a nonempty domain the
  // unsigned distance upper - lower is exact, including signed zero crossings.
  // Clamp upper - step to lower when the step spans that distance, so the
  // threshold is representable and the loop can test before incrementing.
  uint32_t threshold_local = 0;
  IREE_RETURN_IF_ERROR(loom_wasm_local_layout_append_type(
      state, op, LOOM_WASM_VALUE_TYPE_I32, &threshold_local));
  if (!state->accepted) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_wasm_emit_local_get(state, upper_bound));
  IREE_RETURN_IF_ERROR(loom_wasm_emit_local_get(state, step));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_I32_SUB));
  IREE_RETURN_IF_ERROR(loom_wasm_emit_local_get(state, lower_bound));
  IREE_RETURN_IF_ERROR(loom_wasm_emit_local_get(state, step));
  IREE_RETURN_IF_ERROR(loom_wasm_emit_local_get(state, upper_bound));
  IREE_RETURN_IF_ERROR(loom_wasm_emit_local_get(state, lower_bound));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_I32_SUB));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_I32_LT_U));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_SELECT));
  IREE_RETURN_IF_ERROR(loom_wasm_emit_local_set_index(state, threshold_local));

  const loom_value_id_t iv_value = loom_block_arg_id(body_block, 0);
  const loom_wasm_value_move_span_t initial_move_spans[] = {
      {
          .source_values = &lower_bound,
          .target_values = &iv_value,
          .value_count = 1,
      },
      {
          .source_values = iter_args.values,
          .target_values = &body_block->arg_ids[1],
          .value_count = iter_args.count,
      },
  };
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_BLOCK));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_BLOCK_TYPE_EMPTY));
  IREE_RETURN_IF_ERROR(loom_wasm_emit_local_get(state, lower_bound));
  IREE_RETURN_IF_ERROR(loom_wasm_emit_local_get(state, upper_bound));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, compare_opcode));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_I32_EQZ));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_IF));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_BLOCK_TYPE_EMPTY));
  IREE_RETURN_IF_ERROR(loom_wasm_emit_value_moves(
      state, iter_args.values, results.values, results.count));
  IREE_RETURN_IF_ERROR(
      loom_wasm_emit_branch_depth(state, LOOM_WASM_OPCODE_BR, /*depth=*/1));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_END));

  IREE_RETURN_IF_ERROR(loom_wasm_emit_parallel_value_move_spans(
      state, initial_move_spans, IREE_ARRAYSIZE(initial_move_spans)));

  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_LOOP));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_BLOCK_TYPE_EMPTY));

  IREE_RETURN_IF_ERROR(loom_wasm_emit_structured_region_before_terminator(
      state, body_region, yield));
  if (!state->accepted) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_wasm_emit_local_get(state, iv_value));
  IREE_RETURN_IF_ERROR(loom_wasm_emit_local_get_index(state, threshold_local));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, compare_opcode));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_I32_EQZ));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_IF));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_BLOCK_TYPE_EMPTY));
  IREE_RETURN_IF_ERROR(loom_wasm_emit_value_moves(
      state, yielded_values.values, results.values, results.count));
  IREE_RETURN_IF_ERROR(
      loom_wasm_emit_branch_depth(state, LOOM_WASM_OPCODE_BR, /*depth=*/2));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_END));

  IREE_RETURN_IF_ERROR(loom_wasm_emit_value_moves(state, yielded_values.values,
                                                  &body_block->arg_ids[1],
                                                  yielded_values.count));

  IREE_RETURN_IF_ERROR(loom_wasm_emit_local_get(state, iv_value));
  IREE_RETURN_IF_ERROR(loom_wasm_emit_local_get(state, step));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_I32_ADD));
  IREE_RETURN_IF_ERROR(loom_wasm_emit_local_set(state, iv_value));
  IREE_RETURN_IF_ERROR(
      loom_wasm_emit_branch_depth(state, LOOM_WASM_OPCODE_BR, /*depth=*/0));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_END));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_END));

  return iree_ok_status();
}

static iree_status_t loom_wasm_emit_low_scf_while(loom_wasm_emit_state_t* state,
                                                  const loom_op_t* op) {
  const loom_region_t* before_region = loom_low_scf_while_before(op);
  const loom_region_t* after_region = loom_low_scf_while_after(op);
  const loom_block_t* before_block =
      loom_region_const_entry_block(before_region);
  const loom_block_t* after_block = loom_region_const_entry_block(after_region);
  IREE_ASSERT(before_block != NULL && after_block != NULL,
              "verified Wasm low.scf.while must have both entry blocks");
  const loom_op_t* condition = before_block->last_op;
  const loom_op_t* yield = after_block->last_op;
  IREE_ASSERT(condition != NULL && loom_low_scf_condition_isa(condition),
              "verified Wasm while condition region must terminate with "
              "low.scf.condition");
  IREE_ASSERT(yield != NULL && loom_low_scf_yield_isa(yield),
              "verified Wasm while body must terminate with low.scf.yield");

  const loom_value_slice_t iter_args = loom_low_scf_while_iter_args(op);
  const loom_value_slice_t results = loom_low_scf_while_results(op);
  const loom_value_slice_t forwarded =
      loom_low_scf_condition_forwarded(condition);
  const loom_value_slice_t yielded = loom_low_scf_yield_values(yield);
  IREE_ASSERT_EQ(before_block->arg_count, iter_args.count,
                 "verified Wasm while condition args must match iter args");
  IREE_ASSERT_EQ(after_block->arg_count, results.count,
                 "verified Wasm while body args must match results");
  IREE_ASSERT_EQ(forwarded.count, results.count,
                 "verified Wasm while condition payload must match results");
  IREE_ASSERT_EQ(yielded.count, iter_args.count,
                 "verified Wasm while yield must match iter args");

  IREE_RETURN_IF_ERROR(loom_wasm_emit_value_moves(
      state, iter_args.values, before_block->arg_ids, iter_args.count));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_BLOCK));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_BLOCK_TYPE_EMPTY));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_LOOP));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_BLOCK_TYPE_EMPTY));

  IREE_RETURN_IF_ERROR(loom_wasm_emit_structured_region_before_terminator(
      state, before_region, condition));
  if (!state->accepted) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_wasm_emit_local_get(
      state, loom_low_scf_condition_condition(condition)));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_I32_EQZ));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_IF));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_BLOCK_TYPE_EMPTY));
  IREE_RETURN_IF_ERROR(loom_wasm_emit_value_moves(
      state, forwarded.values, results.values, forwarded.count));
  IREE_RETURN_IF_ERROR(
      loom_wasm_emit_branch_depth(state, LOOM_WASM_OPCODE_BR, /*depth=*/2));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_END));

  IREE_RETURN_IF_ERROR(loom_wasm_emit_value_moves(
      state, forwarded.values, after_block->arg_ids, forwarded.count));

  IREE_RETURN_IF_ERROR(loom_wasm_emit_structured_region_before_terminator(
      state, after_region, yield));
  if (!state->accepted) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_wasm_emit_value_moves(
      state, yielded.values, before_block->arg_ids, yielded.count));
  IREE_RETURN_IF_ERROR(
      loom_wasm_emit_branch_depth(state, LOOM_WASM_OPCODE_BR, /*depth=*/0));
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_END));
  return loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_END);
}

static iree_status_t loom_wasm_emit_structural_op(loom_wasm_emit_state_t* state,
                                                  const loom_op_t* op) {
  if (loom_low_register_transfer_kind(op) != LOOM_LOW_REGISTER_TRANSFER_NONE) {
    return loom_wasm_emit_packet_moves(state, op);
  }
  if (loom_low_func_call_isa(op)) {
    return loom_wasm_emit_low_func_call(state, op);
  }
  if (loom_low_return_isa(op)) {
    return loom_wasm_emit_low_return(state, op);
  }
  if (loom_low_unreachable_isa(op)) {
    return loom_wasm_binary_write_u8(&state->writer,
                                     LOOM_WASM_OPCODE_UNREACHABLE);
  }
  if (loom_low_func_exit_isa(op)) {
    return loom_wasm_emit_low_func_exit(state, op);
  }
  if (loom_low_scf_if_isa(op)) {
    return loom_wasm_emit_low_scf_if(state, op);
  }
  if (loom_low_scf_for_isa(op)) {
    return loom_wasm_emit_low_scf_for(state, op);
  }
  if (loom_low_scf_while_isa(op)) {
    return loom_wasm_emit_low_scf_while(state, op);
  }
  state->accepted = false;
  return loom_target_artifact_emit_requirement(
      state->diagnostic_emitter, op, IREE_SV("Wasm"),
      IREE_SV("an operation supported by Wasm instruction emission"));
}

static iree_status_t loom_wasm_emit_op(loom_wasm_emit_state_t* state,
                                       const loom_op_t* op) {
  if (loom_traits_are_compile_time_only(op->traits)) {
    return iree_ok_status();
  }
  loom_low_descriptor_packet_t packet = {0};
  loom_low_descriptor_packet_initialize(loom_wasm_core_simd128_descriptor_set(),
                                        op, &packet);
  if (packet.kind == LOOM_LOW_DESCRIPTOR_PACKET_NONE) {
    return loom_wasm_emit_structural_op(state, op);
  }
  return loom_wasm_emit_descriptor_packet(state, &packet);
}

static iree_status_t loom_wasm_emit_local_declarations(
    loom_wasm_emit_state_t* state) {
  uint32_t declaration_count = 0;
  for (iree_host_size_t i = state->locals.parameter_count;
       i < state->locals.local_type_count;) {
    ++declaration_count;
    loom_wasm_value_type_t value_type = state->locals.local_types[i++];
    while (i < state->locals.local_type_count &&
           state->locals.local_types[i] == value_type) {
      ++i;
    }
  }
  IREE_RETURN_IF_ERROR(
      loom_wasm_binary_write_u32_leb(&state->writer, declaration_count));
  for (iree_host_size_t i = state->locals.parameter_count;
       i < state->locals.local_type_count;) {
    loom_wasm_value_type_t value_type = state->locals.local_types[i++];
    uint32_t run_length = 1;
    while (i < state->locals.local_type_count &&
           state->locals.local_types[i] == value_type) {
      ++run_length;
      ++i;
    }
    IREE_RETURN_IF_ERROR(
        loom_wasm_binary_write_u32_leb(&state->writer, run_length));
    IREE_RETURN_IF_ERROR(loom_wasm_binary_write_u8(&state->writer, value_type));
  }
  return iree_ok_status();
}

static iree_status_t loom_wasm_emit_region(loom_wasm_emit_state_t* state,
                                           const loom_region_t* region) {
  const loom_block_t* block = loom_region_const_entry_block(region);
  for (const loom_op_t* op = block->first_op; op && state->accepted;
       op = op->next_op) {
    IREE_RETURN_IF_ERROR(loom_wasm_emit_op(state, op));
  }
  return iree_ok_status();
}

static iree_status_t loom_wasm_emit_function_body_payload(
    loom_wasm_emit_state_t* state) {
  IREE_RETURN_IF_ERROR(loom_wasm_emit_region(state, state->function->body));
  if (!state->accepted) {
    return iree_ok_status();
  }
  return loom_wasm_binary_write_u8(&state->writer, LOOM_WASM_OPCODE_END);
}

void loom_wasm_function_body_deinitialize(loom_wasm_function_body_t* body,
                                          iree_allocator_t allocator) {
  if (!body) {
    return;
  }
  iree_allocator_free(allocator, body->data);
  *body = (loom_wasm_function_body_t){0};
}

iree_status_t loom_wasm_emit_function_body(
    const loom_wasm_program_plan_t* program,
    const loom_wasm_function_plan_t* function,
    iree_diagnostic_emitter_t diagnostic_emitter, iree_allocator_t allocator,
    bool* out_accepted, loom_wasm_function_body_t* out_body) {
  IREE_ASSERT_ARGUMENT(program);
  IREE_ASSERT_ARGUMENT(function);
  IREE_ASSERT_ARGUMENT(out_body);
  *out_accepted = false;
  *out_body = (loom_wasm_function_body_t){0};
  loom_diagnostic_export_scope_t diagnostic_scope = {
      .export_name = function->source_export_name,
      .target = diagnostic_emitter,
  };
  loom_wasm_emit_state_t state = {
      .program = program,
      .function = function,
      .diagnostic_emitter =
          loom_diagnostic_export_scope_emitter(&diagnostic_scope),
      .accepted = true,
  };
  loom_wasm_value_ordinals_acquire(&state);
  loom_wasm_binary_writer_initialize(allocator, &state.writer);
  iree_status_t status =
      loom_wasm_local_layout_initialize(function, allocator, &state.locals);
  if (iree_status_is_ok(status)) {
    status = loom_wasm_emit_function_body_payload(&state);
  }
  // Structured emission may allocate local temporaries. Append declarations
  // after the instructions so that the complete local namespace is known,
  // then serialize the two spans in Wasm's required declarations-first order.
  const iree_host_size_t instruction_length = state.writer.length;
  if (iree_status_is_ok(status) && state.accepted) {
    status = loom_wasm_emit_local_declarations(&state);
  }

  loom_wasm_binary_writer_t output_writer;
  loom_wasm_binary_writer_initialize(allocator, &output_writer);
  if (iree_status_is_ok(status) && state.accepted &&
      state.writer.length > UINT32_MAX) {
    state.accepted = false;
    status = loom_target_artifact_emit_limit(
        state.diagnostic_emitter, function->body->parent_op, IREE_SV("Wasm"),
        IREE_SV("function body byte length"), state.writer.length, UINT32_MAX);
  }
  if (iree_status_is_ok(status) && state.accepted) {
    status = loom_wasm_binary_write_u32_leb(&output_writer,
                                            (uint32_t)state.writer.length);
  }
  if (iree_status_is_ok(status) && state.accepted) {
    status = loom_wasm_binary_write_bytes(
        &output_writer, state.writer.data + instruction_length,
        state.writer.length - instruction_length);
  }
  if (iree_status_is_ok(status) && state.accepted) {
    status = loom_wasm_binary_write_bytes(&output_writer, state.writer.data,
                                          instruction_length);
  }
  if (iree_status_is_ok(status) && state.accepted) {
    *out_body = (loom_wasm_function_body_t){
        .data = output_writer.data,
        .data_length = output_writer.length,
        .body_length = state.writer.length,
        .parameter_count = state.locals.parameter_count,
        .local_count = (uint32_t)state.locals.local_type_count,
        .flags = state.flags,
    };
    output_writer.data = NULL;
    *out_accepted = true;
  }

  loom_wasm_binary_writer_deinitialize(&output_writer);
  loom_wasm_binary_writer_deinitialize(&state.writer);
  loom_wasm_local_layout_deinitialize(&state.locals);
  loom_wasm_value_ordinals_release(&state);
  return status;
}
