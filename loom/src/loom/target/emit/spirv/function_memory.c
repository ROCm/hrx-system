// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/emit/spirv/function_memory.h"

#include "loom/target/emit/spirv/binary_format.h"
#include "loom/target/emit/spirv/module_instructions.h"
#include "loom/target/emit/spirv/module_types.h"

static iree_status_t loom_spirv_emit_transfer_instruction(
    loom_spirv_binary_writer_t* writer, uint32_t opcode, uint32_t access_mask,
    uint32_t alignment, uint32_t pointer_id, uint32_t type_id,
    uint32_t value_id) {
  if (opcode == LOOM_SPIRV_OP_LOAD) {
    const uint32_t operands[] = {type_id, value_id, pointer_id, access_mask,
                                 alignment};
    return loom_spirv_binary_write_instruction(writer, opcode, operands,
                                               IREE_ARRAYSIZE(operands));
  }
  const uint32_t operands[] = {pointer_id, value_id, access_mask, alignment};
  return loom_spirv_binary_write_instruction(writer, opcode, operands,
                                             IREE_ARRAYSIZE(operands));
}

iree_status_t loom_spirv_emit_memory_transfer(
    loom_spirv_emit_state_t* state, const loom_spirv_packet_row_t* row,
    uint32_t access_mask, uint32_t alignment,
    const loom_spirv_module_value_ref_t* pointer,
    const loom_spirv_module_value_ref_t* value) {
  loom_spirv_binary_writer_t* writer =
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION);
  const uint32_t lane_count = pointer->value_type.vector.lane_count;
  const uint32_t lane_bytes = row->memory_alignment;
  const loom_spirv_scalar_type_t storage_type = pointer->value_type.scalar_type;
  const loom_spirv_scalar_type_t register_type = value->value_type.scalar_type;
  // Some Vulkan compilers round a narrow vector address down to the packed
  // halfword or word even when Aligned guarantees only component alignment.
  // Preserve the vector transfer whenever that rounding is a no-op.
  if (pointer->value_type.value_class !=
          LOOM_SPIRV_VALUE_CLASS_PTR_PHYSICAL_STORAGE_BUFFER ||
      !lane_count ||
      (storage_type == register_type &&
       alignment >= iree_min(4u, lane_count * lane_bytes))) {
    return loom_spirv_emit_transfer_instruction(
        writer, row->opcode, access_mask, alignment, pointer->id,
        value->type_id, value->id);
  }

  uint32_t pointer_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_ptr_physical_storage_buffer_scalar(
      state->type_context, storage_type, &pointer_type_id));
  uint32_t storage_type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_scalar(
      state->type_context, storage_type, &storage_type_id));
  uint32_t register_type_id = storage_type_id;
  if (register_type != storage_type) {
    IREE_RETURN_IF_ERROR(loom_spirv_emit_type_scalar(
        state->type_context, register_type, &register_type_id));
  }
  // Physical vector pointers have at most four lanes. Only register values
  // may participate in composite instructions on storage-only profiles.
  uint32_t composite[2 + 4] = {value->type_id, value->id};
  for (uint32_t lane = 0; lane < lane_count; ++lane) {
    uint32_t index_id = 0;
    IREE_RETURN_IF_ERROR(
        loom_spirv_emit_u32_constant(state->type_context, lane, &index_id));
    uint32_t lane_pointer_id = 0;
    IREE_RETURN_IF_ERROR(loom_spirv_module_emit_access_chain(
        state->builder, pointer_type_id, pointer->id, &index_id, 1,
        &lane_pointer_id));
    // The low bit is the common power of two of the base and displacement.
    const uint32_t factors = alignment | (lane * lane_bytes);
    const uint32_t lane_alignment = factors & (~factors + 1u);
    if (row->opcode == LOOM_SPIRV_OP_LOAD) {
      const uint32_t lane_id = loom_spirv_emit_allocate_id(state);
      IREE_RETURN_IF_ERROR(loom_spirv_emit_transfer_instruction(
          writer, row->opcode, access_mask, lane_alignment, lane_pointer_id,
          storage_type_id, lane_id));
      composite[2 + lane] = lane_id;
      if (register_type != storage_type) {
        IREE_RETURN_IF_ERROR(loom_spirv_module_emit_unary_result(
            state->builder, LOOM_SPIRV_OP_U_CONVERT, register_type_id, lane_id,
            &composite[2 + lane]));
      }
    } else {
      uint32_t lane_id = 0;
      IREE_RETURN_IF_ERROR(loom_spirv_module_emit_binary_result(
          state->builder, LOOM_SPIRV_OP_COMPOSITE_EXTRACT, register_type_id,
          value->id, lane, &lane_id));
      if (register_type != storage_type) {
        IREE_RETURN_IF_ERROR(loom_spirv_module_emit_unary_result(
            state->builder, LOOM_SPIRV_OP_U_CONVERT, storage_type_id, lane_id,
            &lane_id));
      }
      IREE_RETURN_IF_ERROR(loom_spirv_emit_transfer_instruction(
          writer, row->opcode, access_mask, lane_alignment, lane_pointer_id,
          storage_type_id, lane_id));
    }
  }
  if (row->opcode == LOOM_SPIRV_OP_LOAD) {
    return loom_spirv_binary_write_instruction(
        writer, LOOM_SPIRV_OP_COMPOSITE_CONSTRUCT, composite, 2 + lane_count);
  }
  return iree_ok_status();
}
