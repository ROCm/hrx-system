// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/task_writer.h"

#include "loom/ir/module.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/amd/xdna/aie4/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/layout.h"
#include "loom/target/arch/amd/xdna/aie4/task_list.h"

typedef struct loom_aie4_writer_t {
  // Insertion point in a closed core function.
  loom_builder_t* builder;
  // Resolved AIE4 instruction and register descriptions.
  const loom_low_descriptor_set_t* set;
  // One scalar word.
  loom_type_t scalar;
  // Core-local address.
  loom_type_t pointer;
  // Immediate name for constant materialization.
  loom_string_id_t integer;
  // Immediate name for byte offsets of SRAM loads.
  loom_string_id_t offset;
} loom_aie4_writer_t;

static iree_status_t loom_aie4_writer_constant(loom_aie4_writer_t* code,
                                               bool pointer, int32_t value,
                                               loom_value_id_t* out_value) {
  const uint32_t descriptor = pointer ? AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_P
                              : value < 128
                                  ? AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_R
                                  : AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_R_LONG;
  const loom_named_attr_t immediate = {.name_id = code->integer,
                                       .value = loom_attr_i64(value)};
  loom_op_t* op;
  IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_const(
      code->builder, code->set, &code->set->descriptors[descriptor],
      loom_make_named_attr_slice(&immediate, 1),
      pointer ? code->pointer : code->scalar, LOOM_LOCATION_UNKNOWN, &op));
  *out_value = loom_low_const_result(op);
  return iree_ok_status();
}

static iree_status_t loom_aie4_writer_load(loom_aie4_writer_t* code,
                                           loom_value_id_t address,
                                           int32_t word,
                                           loom_value_id_t* out_value) {
  const loom_named_attr_t offset = {.name_id = code->offset,
                                    .value = loom_attr_i64(4 * word)};
  loom_op_t* op;
  IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_op(
      code->builder, code->set,
      &code->set->descriptors[AIE4_CORE_DESCRIPTOR_REF_CORE_LOAD_R_32], 0,
      &address, 1, loom_make_named_attr_slice(&offset, 1), &code->scalar, 1,
      NULL, 0, LOOM_LOCATION_UNKNOWN, &op));
  *out_value = loom_op_results(op)[0];
  return iree_ok_status();
}

static iree_status_t loom_aie4_writer_binary(loom_aie4_writer_t* code,
                                             uint32_t descriptor,
                                             loom_value_id_t lhs,
                                             loom_value_id_t rhs,
                                             loom_value_id_t* out_value) {
  const loom_value_id_t operands[] = {lhs, rhs};
  const loom_type_t result = descriptor == AIE4_CORE_DESCRIPTOR_REF_CORE_ADD_P
                                 ? code->pointer
                                 : code->scalar;
  loom_op_t* op;
  IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_op(
      code->builder, code->set, &code->set->descriptors[descriptor], 0,
      operands, 2, loom_named_attr_slice_empty(), &result, 1, NULL, 0,
      LOOM_LOCATION_UNKNOWN, &op));
  *out_value = loom_op_results(op)[0];
  return iree_ok_status();
}

// Each request updates a free shim descriptor and then its queue. The two
// writes are one packet at the shared control port.
static iree_status_t loom_aie4_writer_send(
    loom_aie4_writer_t* code, loom_value_id_t destination, loom_value_id_t high,
    loom_value_id_t low, loom_value_id_t length, loom_value_id_t wrap,
    loom_value_id_t queue, loom_value_id_t slot, bool last) {
  const loom_value_id_t words[] = {destination, high,  low, length,
                                   wrap,        queue, slot};
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(words); ++i) {
    if (words[i] == LOOM_VALUE_ID_INVALID) {
      continue;
    }
    const uint32_t op = last && i == IREE_ARRAYSIZE(words) - 1
                            ? AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_MS_LAST
                            : AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_MS;
    loom_op_t* sent;
    IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_op(
        code->builder, code->set, &code->set->descriptors[op], 0, &words[i], 1,
        loom_named_attr_slice_empty(), NULL, 0, NULL, 0, LOOM_LOCATION_UNKNOWN,
        &sent));
  }
  return iree_ok_status();
}

static iree_status_t loom_aie4_writer_result(loom_aie4_writer_t* code,
                                             loom_value_id_t base,
                                             const loom_value_id_t* result,
                                             int32_t count) {
  loom_op_t* op;
  for (int32_t i = 0; i < count; ++i) {
    const loom_named_attr_t offset = {.name_id = code->offset,
                                      .value = loom_attr_i64(4 * (i - 8))};
    const loom_value_id_t operands[] = {result[i], base};
    IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_op(
        code->builder, code->set,
        &code->set->descriptors[AIE4_CORE_DESCRIPTOR_REF_CORE_STORE_R_32], 0,
        operands, IREE_ARRAYSIZE(operands),
        loom_make_named_attr_slice(&offset, 1), NULL, 0, NULL, 0,
        LOOM_LOCATION_UNKNOWN, &op));
  }
  return iree_ok_status();
}

static iree_status_t loom_aie4_build_repeat(loom_aie4_writer_t* code,
                                            loom_value_id_t base) {
  loom_value_id_t argument[AIE4_REPEAT_ARGUMENTS];
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(argument); ++i) {
    IREE_RETURN_IF_ERROR(
        loom_aie4_writer_load(code, base, (int32_t)i - 8, &argument[i]));
  }
  // A zero limit must leave the shim idle. The only two possible
  // destinations are fixed by the controller's engine assignment.
  loom_value_id_t zero, pointer, length, active, address, units, task;
  IREE_RETURN_IF_ERROR(loom_aie4_writer_constant(code, false, 0, &zero));
#define BINARY(out, name, a, b)                 \
  IREE_RETURN_IF_ERROR(loom_aie4_writer_binary( \
      code, AIE4_CORE_DESCRIPTOR_REF_CORE_##name, (a), (b), &(out)))
  BINARY(pointer, ADD_P, argument[AIE4_REPEAT_LENGTH], zero);
  IREE_RETURN_IF_ERROR(loom_aie4_writer_load(code, pointer, 0, &length));
  BINARY(active, CMP_NE, length, zero);
  BINARY(address, MUL_R, active, argument[AIE4_REPEAT_QUEUE_DELTA]);
  BINARY(address, ADD_R, address, argument[AIE4_REPEAT_SCRATCH]);
  BINARY(units, LSHL_R, length, argument[AIE4_REPEAT_SHIFT]);
  BINARY(task, MUL_R, units, argument[AIE4_REPEAT_SCALE]);
  BINARY(task, ADD_R, task, argument[AIE4_REPEAT_FIRST_SLOT]);
#undef BINARY
  const loom_value_id_t result[] = {address, task};
  IREE_RETURN_IF_ERROR(
      loom_aie4_writer_result(code, base, result, IREE_ARRAYSIZE(result)));
  loom_op_t* op;
  return loom_low_return_build(code->builder, NULL, 0, LOOM_LOCATION_UNKNOWN,
                               &op);
}

iree_status_t loom_aie4_build_task_writer(loom_builder_t* builder,
                                          loom_region_t* region,
                                          uint32_t argument_address,
                                          uint32_t mode) {
  loom_module_t* module = builder->module;
  loom_aie4_writer_t code = {.builder = builder,
                             .set = loom_aie4_core_descriptor_set()};
  IREE_RETURN_IF_ERROR(loom_low_build_register_type(
      code.set, AIE4_CORE_REG_CLASS_ID_AIE4_R, 1, &code.scalar));
  IREE_RETURN_IF_ERROR(loom_low_build_register_type(
      code.set, AIE4_CORE_REG_CLASS_ID_AIE4_P, 1, &code.pointer));
  IREE_RETURN_IF_ERROR(
      loom_module_intern_string(module, IREE_SV("i"), &code.integer));
  IREE_RETURN_IF_ERROR(
      loom_module_intern_string(module, IREE_SV("imm"), &code.offset));

  loom_value_id_t base, argument[AIE4_LIST_ZERO];
  // A signed four-bit word displacement addresses the whole argument
  // record from its middle.
  IREE_RETURN_IF_ERROR(loom_aie4_writer_constant(
      &code, true, (int32_t)argument_address + 32, &base));
  if (mode == AIE4_TASK_REPEAT) {
    return loom_aie4_build_repeat(&code, base);
  }
  const uint32_t count = AIE4_LIST_FULL_LENGTH + !!(mode & AIE4_LIST_PITCHED);
  for (uint32_t i = 0; i < count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_aie4_writer_load(&code, base, (int32_t)i - 8, &argument[i]));
  }
  loom_value_id_t zero, one, mask, stride;
  IREE_RETURN_IF_ERROR(loom_aie4_writer_constant(&code, false, 0, &zero));
  IREE_RETURN_IF_ERROR(loom_aie4_writer_constant(&code, false, 1, &one));
  IREE_RETURN_IF_ERROR(
      loom_aie4_writer_constant(&code, false, AIE4_LIST_DEPTH - 1, &mask));
  IREE_RETURN_IF_ERROR(loom_aie4_writer_constant(
      &code, false, AIE4_COLUMN_BD_BYTES / 4, &stride));
  const bool panel = (mode & AIE4_LIST_PANEL) != 0;
  loom_block_t *header, *read = NULL, *issue, *advance, *finish;
  IREE_RETURN_IF_ERROR(loom_region_append_block(module, region, &header));
  if (!panel) {
    IREE_RETURN_IF_ERROR(loom_region_append_block(module, region, &read));
  }
  IREE_RETURN_IF_ERROR(loom_region_append_block(module, region, &issue));
  IREE_RETURN_IF_ERROR(loom_region_append_block(module, region, &advance));
  IREE_RETURN_IF_ERROR(loom_region_append_block(module, region, &finish));
  loom_value_id_t index, slot;
  IREE_RETURN_IF_ERROR(
      loom_builder_define_block_arg(builder, header, code.scalar, &index));
  IREE_RETURN_IF_ERROR(
      loom_builder_define_block_arg(builder, header, code.scalar, &slot));
  loom_op_t* terminator;
  const loom_value_id_t start[] = {zero, zero};
  IREE_RETURN_IF_ERROR(loom_low_br_build(builder, header, start, 2,
                                         LOOM_LOCATION_UNKNOWN, &terminator));

#define BINARY(out, name, a, b)                 \
  IREE_RETURN_IF_ERROR(loom_aie4_writer_binary( \
      &code, AIE4_CORE_DESCRIPTOR_REF_CORE_##name, (a), (b), &(out)))

  loom_builder_set_block(builder, header);
  loom_value_id_t ordinal, active;
  BINARY(ordinal, MUL_R, index, argument[AIE4_LIST_STEP]);
  BINARY(active, CMP_ULT, ordinal, argument[AIE4_LIST_BOUND]);
  IREE_RETURN_IF_ERROR(
      loom_low_cond_br_build(builder, active, panel ? issue : read, finish,
                             LOOM_LOCATION_UNKNOWN, &terminator));

  // An empty segment advances the input list without consuming a slot or
  // issuing a task. All three counts (segments, tasks, records) can differ.
  loom_value_id_t position, pointer;
  loom_value_id_t length = argument[AIE4_PANEL_SEGMENT_WORDS], nonempty = one;
  if (!panel) {
    loom_builder_set_block(builder, read);
    BINARY(position, MUL_R, index, argument[AIE4_LIST_LENGTH_STRIDE]);
    BINARY(pointer, ADD_P, position, argument[AIE4_LIST_LENGTHS]);
    IREE_RETURN_IF_ERROR(loom_aie4_writer_load(&code, pointer, 0, &length));
    BINARY(nonempty, CMP_NE, length, zero);
    IREE_RETURN_IF_ERROR(loom_low_cond_br_build(
        builder, nonempty, issue, advance, LOOM_LOCATION_UNKNOWN, &terminator));
  }

  loom_builder_set_block(builder, issue);
  loom_value_id_t displacement, high, low, carry;
  BINARY(position, MUL_R, index, argument[AIE4_LIST_OFFSET_STRIDE]);
  BINARY(pointer, ADD_P, position, argument[AIE4_LIST_OFFSETS]);
  IREE_RETURN_IF_ERROR(loom_aie4_writer_load(&code, pointer, 0, &displacement));
  BINARY(low, ADD_R, argument[AIE4_LIST_BASE_LOW], displacement);
  BINARY(carry, CMP_ULT, low, displacement);
  BINARY(high, ADD_R, argument[AIE4_LIST_BASE_HIGH], carry);
  if (mode & AIE4_LIST_WIDE) {
    IREE_RETURN_IF_ERROR(
        loom_aie4_writer_load(&code, pointer, 1, &displacement));
    BINARY(high, ADD_R, high, displacement);
  }
  loom_value_id_t units = LOOM_VALUE_ID_INVALID;
  if (!panel) {
    BINARY(units, LSHL_R, length, argument[AIE4_LIST_LENGTH_SHIFT]);
    BINARY(length, MUL_R, units, argument[AIE4_LIST_LENGTH_SCALE]);
  }
  loom_value_id_t wrap = LOOM_VALUE_ID_INVALID;
  if (mode & AIE4_LIST_PITCHED) {
    loom_value_id_t burst;
    IREE_RETURN_IF_ERROR(
        loom_aie4_writer_constant(&code, false, AIE4_SHIM_BURST, &burst));
    BINARY(wrap, MUL_R, units, argument[AIE4_LIST_WRAP_SCALE]);
    BINARY(wrap, OR_R, burst, wrap);
  }
  loom_value_id_t destination, push;
  BINARY(position, MUL_R, slot, stride);
  BINARY(destination, ADD_R, argument[AIE4_LIST_DESCRIPTOR], position);
  BINARY(push, ADD_R, argument[AIE4_LIST_FIRST_SLOT], slot);
  IREE_RETURN_IF_ERROR(
      loom_aie4_writer_send(&code, destination, high, low, length, wrap,
                            argument[AIE4_LIST_QUEUE], push, false));
  IREE_RETURN_IF_ERROR(loom_low_br_build(builder, advance, NULL, 0,
                                         LOOM_LOCATION_UNKNOWN, &terminator));

  loom_builder_set_block(builder, advance);
  loom_value_id_t next[2];
  BINARY(next[0], ADD_R, index, one);
  BINARY(next[1], ADD_R, slot, nonempty);
  BINARY(next[1], AND_R, next[1], mask);
  IREE_RETURN_IF_ERROR(loom_low_br_build(builder, header, next, 2,
                                         LOOM_LOCATION_UNKNOWN, &terminator));

  // Use the extra, unqueued slot for all terminal writes. Arrival of the
  // last word proves that the engine returned every outstanding credit.
  loom_builder_set_block(builder, finish);
  if (panel) {
    // The actual number of segments is already available as the terminal
    // index, including a count expressed in units other than one.
    loom_value_id_t result[AIE4_PANEL_RESULTS], total;
    BINARY(result[AIE4_PANEL_COLUMN_STRIDE], MUL_R, index,
           argument[AIE4_PANEL_PIECE_WORDS]);
    BINARY(total, MUL_R, index, argument[AIE4_PANEL_SEGMENT_WORDS]);
    BINARY(result[AIE4_PANEL_CORE_LENGTH], OR_R, argument[AIE4_PANEL_ORIGIN],
           result[AIE4_PANEL_COLUMN_STRIDE]);
    BINARY(result[AIE4_PANEL_COLUMN_LENGTH], OR_R, argument[AIE4_PANEL_ACQUIRE],
           total);
    IREE_RETURN_IF_ERROR(
        loom_aie4_writer_result(&code, base, result, IREE_ARRAYSIZE(result)));
  }
  loom_value_id_t marker = argument[AIE4_LIST_MARKER];
  loom_value_id_t words;
  const bool pitched = (mode & AIE4_LIST_PITCHED) != 0;
  IREE_RETURN_IF_ERROR(loom_aie4_writer_constant(
      &code, false, (2 + (int32_t)pitched) << 21, &words));
  BINARY(destination, OR_R, marker, words);
#undef BINARY
  for (uint32_t i = 0; i < AIE4_LIST_DEPTH; ++i) {
    const bool last = i + 1 == AIE4_LIST_DEPTH;
    IREE_RETURN_IF_ERROR(
        loom_aie4_writer_send(&code, destination, zero, zero, zero,
                              pitched ? zero : LOOM_VALUE_ID_INVALID, marker,
                              last ? one : zero, last));
  }
  return loom_low_return_build(builder, NULL, 0, LOOM_LOCATION_UNKNOWN,
                               &terminator);
}
