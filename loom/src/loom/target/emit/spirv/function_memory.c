// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/emit/spirv/function_memory.h"

#include "loom/target/emit/spirv/binary_format.h"
#include "loom/target/emit/spirv/module_instructions.h"
#include "loom/target/emit/spirv/module_types.h"

static const uint32_t kSharedMemoryClasses =
    LOOM_SPIRV_MEMORY_SEMANTICS_UNIFORM_MEMORY_MASK |
    LOOM_SPIRV_MEMORY_SEMANTICS_WORKGROUP_MEMORY_MASK;

typedef struct loom_spirv_memory_caller_t {
  // Caller in the module's stable emission plan.
  const loom_spirv_function_memory_t* memory;
  // Earlier callers of the same function.
  struct loom_spirv_memory_caller_t* next;
} loom_spirv_memory_caller_t;

typedef struct loom_spirv_memory_access_t {
  // Function-section word before this body's variable prefix was inserted.
  iree_host_size_t position;
  // Storage class semantics bit for the accessed pointer.
  uint32_t storage;
} loom_spirv_memory_access_t;

typedef struct loom_spirv_memory_constant_t {
  // Prior symbolic constant in this function.
  struct loom_spirv_memory_constant_t* next;
  // Declaration-section position of the OpConstant literal.
  iree_host_size_t position;
  // Atomic ordering or barrier ordering and explicit storage class.
  uint32_t semantics;
  // Stable result ID used by the function before model selection.
  uint32_t id;
} loom_spirv_memory_constant_t;

iree_status_t loom_spirv_emit_aligned_instruction(
    loom_spirv_emit_state_t* state, const loom_spirv_packet_row_t* row,
    const uint32_t* operands, iree_host_size_t operand_count) {
  loom_spirv_binary_writer_t* writer =
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION);
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      writer, row->opcode, operands, operand_count));
  // The descriptor traits mark barriers as fences and atomics as observable.
  // Without internal calls the entry's traits cover every possible handoff.
  if (state->context->program->function_count ==
          state->context->program->entry_count &&
      !iree_any_bit_set(
          state->value_domain.operation_traits,
          LOOM_TRAIT_MEMORY_FENCE | LOOM_TRAIT_OBSERVABLE_EFFECT)) {
    return iree_ok_status();
  }
  const loom_spirv_value_type_t pointer =
      loom_spirv_packet_row_operand_type(row, 0);
  uint32_t storage = 0;
  if (pointer.value_class ==
      LOOM_SPIRV_VALUE_CLASS_PTR_PHYSICAL_STORAGE_BUFFER) {
    storage = LOOM_SPIRV_MEMORY_SEMANTICS_UNIFORM_MEMORY_MASK;
  } else if (pointer.value_class == LOOM_SPIRV_VALUE_CLASS_PTR_WORKGROUP) {
    storage = LOOM_SPIRV_MEMORY_SEMANTICS_WORKGROUP_MEMORY_MASK;
  } else {
    return iree_ok_status();
  }
  loom_spirv_function_memory_t* memory = &state->emission_plan->memory;
  memory->accessed_classes |= storage;
  if (state->builder->required_memory_model ==
      LOOM_SPIRV_MEMORY_MODEL_GLSL450) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_grow_array(
      state->scratch_arena, memory->access_count, memory->access_count + 1,
      sizeof(*memory->accesses), &memory->access_capacity,
      (void**)&memory->accesses));
  memory->accesses[memory->access_count++] = (loom_spirv_memory_access_t){
      .position = writer->word_count - 2, .storage = storage};
  return iree_ok_status();
}

iree_status_t loom_spirv_emit_memory_semantics(loom_spirv_emit_state_t* state,
                                               uint32_t semantics,
                                               uint32_t* out_id) {
  if (semantics == LOOM_SPIRV_MEMORY_SEMANTICS_NONE) {
    return loom_spirv_emit_u32_constant(state->type_context, semantics, out_id);
  }
  loom_spirv_function_memory_t* memory = &state->emission_plan->memory;
  for (const loom_spirv_memory_constant_t* it = memory->constants; it;
       it = it->next) {
    if (it->semantics == semantics) {
      *out_id = it->id;
      return iree_ok_status();
    }
  }
  const uint32_t storage = semantics & kSharedMemoryClasses;
  memory->ordered_classes |= storage ? storage : kSharedMemoryClasses;
  // The literal depends on the final memory model and calling context.
  // Keep it separate from interned integers with the same initial bits.
  uint32_t type_id = 0;
  IREE_RETURN_IF_ERROR(loom_spirv_emit_type_u32(state->type_context, &type_id));
  *out_id = loom_spirv_emit_allocate_id(state);
  const uint32_t operands[] = {type_id, *out_id, semantics};
  loom_spirv_binary_writer_t* writer =
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_DECLARATION);
  IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
      writer, LOOM_SPIRV_OP_CONSTANT, operands, IREE_ARRAYSIZE(operands)));
  loom_spirv_memory_constant_t* constant = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      state->scratch_arena, sizeof(*constant), (void**)&constant));
  *constant = (loom_spirv_memory_constant_t){
      .next = memory->constants,
      .position = writer->word_count - 1,
      .semantics = semantics,
      .id = *out_id,
  };
  memory->constants = constant;
  return iree_ok_status();
}

iree_status_t loom_spirv_include_function_memory(
    loom_spirv_emit_state_t* state, loom_spirv_function_memory_t* callee) {
  loom_spirv_function_memory_t* caller = &state->emission_plan->memory;
  caller->ordered_classes |= callee->ordered_classes;
  caller->accessed_classes |= callee->accessed_classes;
  // Calls from one function arrive together. Only callees accessing memory
  // can need the caller's classes when resolving their operands.
  if (!callee->accessed_classes ||
      (callee->callers && callee->callers->memory == caller)) {
    return iree_ok_status();
  }
  loom_spirv_memory_caller_t* edge = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(state->scratch_arena, sizeof(*edge), (void**)&edge));
  *edge =
      (loom_spirv_memory_caller_t){.memory = caller, .next = callee->callers};
  callee->callers = edge;
  return iree_ok_status();
}

void loom_spirv_resolve_function_memory(loom_spirv_function_memory_t* memory,
                                        loom_spirv_module_builder_t* builder) {
  for (const loom_spirv_memory_caller_t* caller = memory->callers; caller;
       caller = caller->next) {
    memory->ordered_classes |= caller->memory->ordered_classes;
    memory->accessed_classes |= caller->memory->accessed_classes;
  }
  if (!memory->ordered_classes) {
    return;
  }

  const bool uses_vulkan_model =
      builder->feature_set.memory_model == LOOM_SPIRV_MEMORY_MODEL_VULKAN;
  loom_spirv_binary_writer_t* declarations = loom_spirv_module_builder_section(
      builder, LOOM_SPIRV_MODULE_SECTION_DECLARATION);
  for (const loom_spirv_memory_constant_t* constant = memory->constants;
       constant; constant = constant->next) {
    uint32_t semantics = constant->semantics;
    if (!iree_any_bit_set(semantics, kSharedMemoryClasses)) {
      semantics |= memory->accessed_classes;
    }
    // Under the Vulkan memory model, ordering alone leaves ordinary writes
    // unavailable to other invocations. Publish on release and make those
    // writes visible on acquire, including an acquiring failed comparison.
    if (uses_vulkan_model) {
      if (iree_any_bit_set(
              semantics,
              LOOM_SPIRV_MEMORY_SEMANTICS_RELEASE_MASK |
                  LOOM_SPIRV_MEMORY_SEMANTICS_ACQUIRE_RELEASE_MASK)) {
        semantics |= LOOM_SPIRV_MEMORY_SEMANTICS_MAKE_AVAILABLE_MASK;
      }
      if (iree_any_bit_set(
              semantics,
              LOOM_SPIRV_MEMORY_SEMANTICS_ACQUIRE_MASK |
                  LOOM_SPIRV_MEMORY_SEMANTICS_ACQUIRE_RELEASE_MASK)) {
        semantics |= LOOM_SPIRV_MEMORY_SEMANTICS_MAKE_VISIBLE_MASK;
      }
    }
    declarations->words[constant->position] = semantics;
  }
  if (!uses_vulkan_model) {
    return;
  }
  // Independent physical pointers can alias. Every ordinary access in
  // an ordered class must participate in inter-invocation ordering.
  loom_spirv_binary_writer_t* functions = loom_spirv_module_builder_section(
      builder, LOOM_SPIRV_MODULE_SECTION_FUNCTION);
  for (iree_host_size_t i = 0; i < memory->access_count; ++i) {
    const loom_spirv_memory_access_t access = memory->accesses[i];
    if (iree_any_bit_set(memory->ordered_classes, access.storage)) {
      functions->words[access.position + memory->prefix_word_count] |=
          LOOM_SPIRV_MEMORY_ACCESS_NON_PRIVATE_POINTER_MASK;
    }
  }
}

// A restricted storage type may only be loaded, stored, and converted
// to/from a wider register type. Apply that conversion to the whole
// transfer before any lane enters a composite instruction. Only the low
// bits of the signed register lanes belong to the authored element.
static iree_status_t loom_spirv_emit_transfer(
    loom_spirv_emit_state_t* state, const loom_spirv_packet_row_t* row,
    uint32_t access_mask, uint32_t alignment, uint32_t pointer_id,
    uint32_t storage_type_id, uint32_t register_type_id, uint32_t value_id) {
  const bool promoted = storage_type_id != register_type_id;
  const uint32_t storage_id =
      promoted ? loom_spirv_emit_allocate_id(state) : value_id;
  loom_spirv_binary_writer_t* writer =
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION);
  if (row->opcode == LOOM_SPIRV_OP_LOAD) {
    const uint32_t operands[] = {storage_type_id, storage_id, pointer_id,
                                 access_mask, alignment};
    IREE_RETURN_IF_ERROR(loom_spirv_emit_aligned_instruction(
        state, row, operands, IREE_ARRAYSIZE(operands)));
    if (!promoted) {
      return iree_ok_status();
    }
    const uint32_t convert[] = {register_type_id, value_id, storage_id};
    return loom_spirv_binary_write_instruction(
        writer, LOOM_SPIRV_OP_S_CONVERT, convert, IREE_ARRAYSIZE(convert));
  }
  if (promoted) {
    const uint32_t convert[] = {storage_type_id, storage_id, value_id};
    IREE_RETURN_IF_ERROR(loom_spirv_binary_write_instruction(
        writer, LOOM_SPIRV_OP_U_CONVERT, convert, IREE_ARRAYSIZE(convert)));
  }
  const uint32_t operands[] = {pointer_id, storage_id, access_mask, alignment};
  return loom_spirv_emit_aligned_instruction(state, row, operands,
                                             IREE_ARRAYSIZE(operands));
}

iree_status_t loom_spirv_emit_memory_transfer(
    loom_spirv_emit_state_t* state, const loom_spirv_packet_row_t* row,
    uint32_t access_mask, uint32_t alignment,
    const loom_spirv_module_value_ref_t* pointer,
    const loom_spirv_module_value_ref_t* value) {
  loom_spirv_binary_writer_t* writer =
      loom_spirv_emit_section(state, LOOM_SPIRV_MODULE_SECTION_FUNCTION);
  const uint32_t lane_count =
      pointer->value_type.value_class ==
              LOOM_SPIRV_VALUE_CLASS_PTR_PHYSICAL_STORAGE_BUFFER
          ? pointer->value_type.vector.lane_count
          : 0;
  const uint32_t lane_bytes = row->memory_alignment;
  const loom_spirv_scalar_type_t storage_type = pointer->value_type.scalar_type;
  const loom_spirv_scalar_type_t register_type = value->value_type.scalar_type;
  // Some Vulkan compilers round a narrow vector address down to the packed
  // halfword or word even when Aligned guarantees only component alignment.
  // Preserve the vector transfer whenever that rounding is a no-op.
  if (!lane_count || alignment >= iree_min(4u, lane_count * lane_bytes)) {
    uint32_t storage_type_id = value->type_id;
    if (lane_count && storage_type != register_type) {
      uint32_t scalar_type_id = 0;
      IREE_RETURN_IF_ERROR(loom_spirv_emit_type_scalar(
          state->type_context, storage_type, &scalar_type_id));
      IREE_RETURN_IF_ERROR(loom_spirv_emit_type_vector(
          state->type_context, scalar_type_id, lane_count, &storage_type_id));
    }
    return loom_spirv_emit_transfer(state, row, access_mask, alignment,
                                    pointer->id, storage_type_id,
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
    uint32_t lane_id = 0;
    if (row->opcode == LOOM_SPIRV_OP_LOAD) {
      lane_id = loom_spirv_emit_allocate_id(state);
      composite[2 + lane] = lane_id;
    } else {
      IREE_RETURN_IF_ERROR(loom_spirv_module_emit_binary_result(
          state->builder, LOOM_SPIRV_OP_COMPOSITE_EXTRACT, register_type_id,
          value->id, lane, &lane_id));
    }
    IREE_RETURN_IF_ERROR(loom_spirv_emit_transfer(
        state, row, access_mask, lane_alignment, lane_pointer_id,
        storage_type_id, register_type_id, lane_id));
  }
  if (row->opcode == LOOM_SPIRV_OP_LOAD) {
    return loom_spirv_binary_write_instruction(
        writer, LOOM_SPIRV_OP_COMPOSITE_CONSTRUCT, composite, 2 + lane_count);
  }
  return iree_ok_status();
}
