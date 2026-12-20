// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/vm/function_plan.h"

#include <string.h>

#include "iree/vm/bytecode/wire/core.h"
#include "loom/codegen/low/allocation/move_sequence.h"
#include "loom/codegen/low/frame.h"
#include "loom/codegen/low/storage_layout.h"
#include "loom/ir/context.h"
#include "loom/ops/global/ops.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/low/storage.h"
#include "loom/target/arch/vm/descriptors/descriptors.h"
#include "loom/target/artifact_diagnostics.h"

// Branch displacement fields are patched after the single emission walk. Dense
// target indices come directly from the shared CFG, in scheduled block order.
typedef struct loom_vm_branch_fixup_t {
  // Absolute stream offset of the signed word-displacement field.
  iree_io_stream_pos_t offset;
  // Dense target block index in the shared schedule.
  uint16_t target_block;
} loom_vm_branch_fixup_t;

// Invocation storage projected once before bytecode transfer emission.
typedef struct loom_vm_function_storage_t {
  // Byte base of ordinary local values after the largest outgoing packet.
  uint16_t local_base;
  // Local reference base after the largest outgoing packet.
  uint32_t packet_ref_count;
  // Value offsets or reference slots indexed by final move-storage cell.
  uint16_t* move_locations;
  // Value offsets or reference slots indexed by final value-storage binding.
  uint16_t* binding_locations;
  // Disjoint byte cell preserving a temporarily borrowed value register.
  uint16_t borrowed_value;
  // Disjoint carrier slot preserving a temporarily borrowed reference register.
  uint16_t borrowed_ref;
} loom_vm_function_storage_t;

// Transfers whole value cells between physical registers and frame-local
// bytes. Core lane groups preserve every scalar format without byte packing.
static iree_status_t loom_vm_function_transfer_stack(iree_io_stream_t* stream,
                                                     uint16_t byte_offset,
                                                     uint16_t register_base,
                                                     uint16_t count,
                                                     bool is_store) {
  iree_status_t status = iree_ok_status();
  for (uint16_t i = 0; i < count && iree_status_is_ok(status);) {
    const uint8_t lane_log2 =
        (uint8_t)iree_min(3, 31 - iree_math_count_leading_zeros_u32(count - i));
    const uint8_t format = IREE_VM_BYTECODE_MEMORY_FORMAT_I64_X1 + lane_log2;
    if (is_store) {
      const iree_vm_bytecode_stack_store_t instruction = {
          .opcode = IREE_VM_BYTECODE_OPCODE_STACK_STORE,
          .base_u16 = byte_offset + i * sizeof(uint64_t),
          .source_v8 = (uint8_t)(register_base + i),
          .format_u8 = format,
      };
      status = iree_io_stream_write(stream, sizeof(instruction), &instruction);
    } else {
      const iree_vm_bytecode_stack_load_t instruction = {
          .opcode = IREE_VM_BYTECODE_OPCODE_STACK_LOAD,
          .destination_v8 = (uint8_t)(register_base + i),
          .base_u16 = byte_offset + i * sizeof(uint64_t),
          .format_u8 = format,
      };
      status = iree_io_stream_write(stream, sizeof(instruction), &instruction);
    }
    i += 1u << lane_log2;
  }
  return status;
}

// Ref-slot transfers share a register/slot encoding. The selected opcode states
// whether a transfer copies its complete state or moves and clears its source.
static iree_status_t loom_vm_function_transfer_refs(iree_io_stream_t* stream,
                                                    uint8_t opcode,
                                                    uint16_t slot_base,
                                                    uint16_t register_base,
                                                    uint16_t count) {
  iree_status_t status = iree_ok_status();
  for (uint16_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    const iree_vm_bytecode_ref_stack_load_copy_t instruction = {
        .opcode = opcode,
        .destination_r8 = (uint8_t)(register_base + i),
        .slot_u16 = slot_base + i,
    };
    status = iree_io_stream_write(stream, sizeof(instruction), &instruction);
  }
  return status;
}

// A local reference slot holds a complete carrier, not a byte range. Borrow
// one register for the transfer and restore its previous state before any
// other value can observe it. The saved cell is disjoint from packets and
// homes.
static iree_status_t loom_vm_function_copy_ref(
    iree_io_stream_t* stream, const loom_vm_function_storage_t* storage,
    uint16_t destination, uint16_t source, uint8_t load_opcode,
    uint8_t store_opcode) {
  const iree_vm_bytecode_ref_stack_load_copy_t instructions[] = {
      {.opcode = IREE_VM_BYTECODE_OPCODE_REF_STACK_STORE_MOVE,
       .destination_r8 = 0,
       .slot_u16 = storage->borrowed_ref},
      {.opcode = load_opcode, .destination_r8 = 0, .slot_u16 = source},
      {.opcode = store_opcode, .destination_r8 = 0, .slot_u16 = destination},
      {.opcode = IREE_VM_BYTECODE_OPCODE_REF_STACK_LOAD_MOVE,
       .destination_r8 = 0,
       .slot_u16 = storage->borrowed_ref},
  };
  return iree_io_stream_write(stream, sizeof(instructions), instructions);
}

static iree_status_t loom_vm_function_copy_value(iree_io_stream_t* stream,
                                                 uint16_t destination,
                                                 uint16_t source) {
  const iree_vm_bytecode_stack_copy_t instruction = {
      .opcode = IREE_VM_BYTECODE_OPCODE_STACK_COPY,
      .target_u16 = destination,
      .source_u16 = source,
      .length_u16 = sizeof(uint64_t),
  };
  return iree_io_stream_write(stream, sizeof(instruction), &instruction);
}

static bool loom_vm_move_location_is_storage(
    const loom_low_move_location_t* location) {
  return location->location_kind == LOOM_LOW_ALLOCATION_LOCATION_MOVE_STORAGE ||
         location->location_kind == LOOM_LOW_ALLOCATION_LOCATION_STORAGE ||
         location->location_kind == LOOM_LOW_ALLOCATION_LOCATION_CALL_STORAGE;
}

// The shared plan owns the storage category and coordinate. Frame layout only
// translates it to the VM's byte offset or reference-slot ordinal.
static uint16_t loom_vm_move_storage_location(
    const loom_vm_function_storage_t* storage,
    const loom_low_move_location_t* location) {
  switch (location->location_kind) {
    case LOOM_LOW_ALLOCATION_LOCATION_MOVE_STORAGE:
      return storage->move_locations[location->location];
    case LOOM_LOW_ALLOCATION_LOCATION_STORAGE:
      return storage->binding_locations[location->location];
    case LOOM_LOW_ALLOCATION_LOCATION_CALL_STORAGE:
      return (uint16_t)(location->location *
                        (location->descriptor_reg_class_id ==
                                 VM_CORE_REG_CLASS_ID_REF
                             ? 1
                             : sizeof(uint64_t)));
    default:
      IREE_ASSERT_UNREACHABLE("move does not name a storage cell");
      IREE_BUILTIN_UNREACHABLE();
  }
}

// Reference transport has the same ownership contract in registers and slots.
typedef struct loom_vm_ref_move_opcodes_t {
  // Register-to-register transport.
  uint8_t register_opcode;
  // Local-slot-to-register transport.
  uint8_t load_opcode;
  // Register-to-local-slot transport.
  uint8_t store_opcode;
} loom_vm_ref_move_opcodes_t;

static const loom_vm_ref_move_opcodes_t loom_vm_ref_move_opcodes[] = {
    [LOOM_LOW_MOVE_KIND_COPY] = {IREE_VM_BYTECODE_OPCODE_REF_COPY,
                                 IREE_VM_BYTECODE_OPCODE_REF_STACK_LOAD_COPY,
                                 IREE_VM_BYTECODE_OPCODE_REF_STACK_STORE_COPY},
    [LOOM_LOW_MOVE_KIND_TRANSFER] =
        {IREE_VM_BYTECODE_OPCODE_REF_MOVE,
         IREE_VM_BYTECODE_OPCODE_REF_STACK_LOAD_MOVE,
         IREE_VM_BYTECODE_OPCODE_REF_STACK_STORE_MOVE},
    [LOOM_LOW_MOVE_KIND_BORROW] =
        {IREE_VM_BYTECODE_OPCODE_REF_BORROW,
         IREE_VM_BYTECODE_OPCODE_REF_STACK_LOAD_BORROW,
         IREE_VM_BYTECODE_OPCODE_REF_STACK_STORE_BORROW},
};

static iree_status_t loom_vm_function_moves(
    const loom_low_move_t* moves, loom_low_move_range_t range,
    const loom_vm_function_storage_t* storage, iree_io_stream_t* stream) {
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < range.count && iree_status_is_ok(status);
       ++i) {
    const loom_low_move_t* move = &moves[range.start + i];
    const bool is_store = loom_vm_move_location_is_storage(&move->destination);
    const bool is_load = loom_vm_move_location_is_storage(&move->source);
    const bool is_ref =
        move->source.descriptor_reg_class_id == VM_CORE_REG_CLASS_ID_REF;
    const loom_vm_ref_move_opcodes_t* ref_opcodes =
        &loom_vm_ref_move_opcodes[move->kind];
    if (is_store && is_load) {
      const uint16_t source =
          loom_vm_move_storage_location(storage, &move->source);
      const uint16_t destination =
          loom_vm_move_storage_location(storage, &move->destination);
      status = is_ref
                   ? loom_vm_function_copy_ref(
                         stream, storage, destination, source,
                         ref_opcodes->load_opcode,
                         IREE_VM_BYTECODE_OPCODE_REF_STACK_STORE_MOVE)
                   : loom_vm_function_copy_value(stream, destination, source);
    } else if (is_store || is_load) {
      const loom_low_move_location_t* cell =
          is_store ? &move->destination : &move->source;
      const loom_low_move_location_t* reg =
          is_store ? &move->source : &move->destination;
      const uint16_t location = loom_vm_move_storage_location(storage, cell);
      if (is_ref) {
        status = loom_vm_function_transfer_refs(
            stream,
            is_store ? ref_opcodes->store_opcode : ref_opcodes->load_opcode,
            location, (uint16_t)reg->location, 1);
      } else {
        status = loom_vm_function_transfer_stack(
            stream, location, (uint16_t)reg->location, 1, is_store);
      }
    } else {
      // Register-pair encodings share operand locations. Allocation retains
      // whether transport borrows, copies, or transfers a reference carrier.
      const iree_vm_bytecode_value_copy_t instruction = {
          .opcode = is_ref ? ref_opcodes->register_opcode
                           : IREE_VM_BYTECODE_OPCODE_VALUE_COPY,
          .destination_v8 = (uint8_t)move->destination.location,
          .source_v8 = (uint8_t)move->source.location,
      };
      status = iree_io_stream_write(stream, sizeof(instruction), &instruction);
    }
  }
  return status;
}

static iree_status_t loom_vm_function_branch(
    iree_io_stream_t* stream, uint8_t opcode, uint8_t condition,
    uint16_t target_block, loom_vm_branch_fixup_t* out_fixup) {
  // The wide branch family shares one encoding. An unconditional branch has
  // zero in the condition byte, which is reserved padding in that form.
  const iree_vm_bytecode_control_branch_if_s32_t instruction = {
      .opcode = opcode,
      .condition_v8 = condition,
  };
  *out_fixup = (loom_vm_branch_fixup_t){
      .offset = iree_io_stream_offset(stream) +
                offsetof(iree_vm_bytecode_control_branch_if_s32_t,
                         target_word_offset_s32),
      .target_block = target_block,
  };
  return iree_io_stream_write(stream, sizeof(instruction), &instruction);
}

typedef struct loom_vm_return_state_t {
  // ABI result registers remain live even when their identity moves are elided.
  uint16_t result_count;
  // Function register high water, including any return-cycle temporary.
  uint16_t register_count;
} loom_vm_return_state_t;

// Cycle scratch excludes the complete result prefix and preserved references.
// Numeric sources outside that prefix are dead once their return moves finish.
// Identity results survive too. No temporary is reserved throughout the rest
// of the function.
static iree_status_t loom_vm_return_temporary(
    void* user_data, const loom_low_move_location_t* storage_class,
    const loom_low_move_sequence_location_set_t* occupied_locations,
    bool can_compose, loom_low_move_location_t* out_temporary,
    loom_low_move_cycle_resolution_t* out_resolution) {
  loom_vm_return_state_t* states = user_data;
  loom_vm_return_state_t* state =
      &states[storage_class->descriptor_reg_class_id];
  *out_temporary = *storage_class;
  out_temporary->location = state->result_count;
  while (loom_low_move_sequence_location_set_contains(occupied_locations,
                                                      out_temporary)) {
    ++out_temporary->location;
  }
  state->register_count =
      iree_max(state->register_count, out_temporary->location + 1);
  *out_resolution = LOOM_LOW_MOVE_CYCLE_TEMPORARY;
  return iree_ok_status();
}

IREE_ATTRIBUTE_NOINLINE static iree_status_t loom_vm_function_return(
    const loom_low_emission_frame_t* frame,
    const loom_low_schedule_node_t* node,
    loom_low_move_sequence_scratch_t* scratch,
    const loom_vm_function_storage_t* storage, iree_io_stream_t* stream,
    const loom_vm_function_signature_t* signature,
    iree_vm_bytecode_v0_function_row_t* out_row) {
  loom_vm_return_state_t states[] = {
      [VM_CORE_REG_CLASS_ID_VALUE] =
          {.result_count = iree_min(16, signature->row.result_value_count_u16),
           .register_count = out_row->value_register_count_u16},
      [VM_CORE_REG_CLASS_ID_REF] =
          {.result_count = iree_min(16, signature->row.result_ref_count_u16),
           .register_count = out_row->ref_register_count_u16},
  };
  uint16_t ordinals_by_bank[IREE_ARRAYSIZE(states)] = {0};
  const loom_value_ordinal_t* ordinals =
      loom_low_schedule_node_const_operand_ordinals(node);
  uint16_t direct_count = 0;
  iree_status_t status = iree_ok_status();
  for (uint16_t i = 0; i < node->operand_count && iree_status_is_ok(status);
       ++i) {
    const loom_low_allocation_assignment_t* assignment =
        loom_low_allocation_assignment_for_value_ordinal(&frame->allocation,
                                                         ordinals[i], NULL);
    const loom_low_move_location_t source = {
        .location_kind = assignment->location_kind,
        .descriptor_reg_class_id = assignment->descriptor_reg_class_id,
        .location = assignment->location_base,
    };
    const uint16_t ordinal =
        ordinals_by_bank[assignment->descriptor_reg_class_id]++;
    if (ordinal >= 16) {
      if (assignment->location_kind == LOOM_LOW_ALLOCATION_LOCATION_STORAGE) {
        const uint16_t location = storage->binding_locations[source.location];
        if (source.descriptor_reg_class_id == VM_CORE_REG_CLASS_ID_REF) {
          status = loom_vm_function_copy_ref(
              stream, storage, ordinal - 16, location,
              IREE_VM_BYTECODE_OPCODE_REF_STACK_LOAD_COPY,
              IREE_VM_BYTECODE_OPCODE_REF_ABI_RESULT_STORE_MOVE);
        } else {
          status = loom_vm_function_transfer_stack(
              stream, storage->borrowed_value, 0, 1, true);
          if (iree_status_is_ok(status)) {
            status =
                loom_vm_function_transfer_stack(stream, location, 0, 1, false);
          }
          if (iree_status_is_ok(status)) {
            const iree_vm_bytecode_value_abi_result_store_t instruction = {
                .opcode = IREE_VM_BYTECODE_OPCODE_VALUE_ABI_RESULT_STORE,
                .source_v8 = 0,
                .slot_u16 = ordinal - 16,
            };
            status =
                iree_io_stream_write(stream, sizeof(instruction), &instruction);
          }
          if (iree_status_is_ok(status)) {
            status = loom_vm_function_transfer_stack(
                stream, storage->borrowed_value, 0, 1, false);
          }
        }
        continue;
      }
      if (assignment->descriptor_reg_class_id == VM_CORE_REG_CLASS_ID_REF) {
        // Overflow publication consumes its source, which may also appear in
        // another result. A disjoint slot preserves its carrier without
        // overwriting a stored result that remains live at this return.
        const iree_vm_bytecode_ref_stack_load_copy_t transfers[] = {
            {.opcode = IREE_VM_BYTECODE_OPCODE_REF_STACK_STORE_COPY,
             .destination_r8 = (uint8_t)source.location,
             .slot_u16 = storage->borrowed_ref},
            {.opcode = IREE_VM_BYTECODE_OPCODE_REF_ABI_RESULT_STORE_MOVE,
             .destination_r8 = (uint8_t)source.location,
             .slot_u16 = ordinal - 16},
            {.opcode = IREE_VM_BYTECODE_OPCODE_REF_STACK_LOAD_MOVE,
             .destination_r8 = (uint8_t)source.location,
             .slot_u16 = storage->borrowed_ref},
        };
        status = iree_io_stream_write(stream, sizeof(transfers), transfers);
        continue;
      }
      const iree_vm_bytecode_value_abi_result_store_t instruction = {
          .opcode = IREE_VM_BYTECODE_OPCODE_VALUE_ABI_RESULT_STORE,
          .source_v8 = (uint8_t)source.location,
          .slot_u16 = ordinal - 16,
      };
      status = iree_io_stream_write(stream, sizeof(instruction), &instruction);
      continue;
    }
    scratch->moves[direct_count] =
        (loom_low_move_t){.source = source, .destination = source};
    if (assignment->location_kind == LOOM_LOW_ALLOCATION_LOCATION_STORAGE) {
      const loom_low_storage_transport_t* transport =
          frame->allocation.storage_transport;
      if (transport->bindings[transport->bindings_by_value_ordinal[ordinals[i]]]
              .moves_source) {
        scratch->moves[direct_count].kind = LOOM_LOW_MOVE_KIND_TRANSFER;
      }
    }
    scratch->moves[direct_count].destination.location_kind =
        LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER;
    scratch->moves[direct_count++].destination.location = ordinal;
  }
  IREE_RETURN_IF_ERROR(status);
  const loom_low_move_sequence_options_t options = {
      .descriptor_set = frame->target.descriptor_set,
      .resolve_temporary = {.fn = loom_vm_return_temporary,
                            .user_data = states},
  };
  // Each direct bank has at most 16 results. Each cycle adds at most one
  // save for two original moves, so this also covers every cyclic permutation.
  loom_low_move_t moves[24 * IREE_ARRAYSIZE(states)];
  iree_host_size_t move_count = 0;
  bool complete = false;
  IREE_RETURN_IF_ERROR(loom_low_move_sequence_resolve(
      scratch, direct_count, &options, IREE_ARRAYSIZE(moves), moves,
      &move_count, /*out_input_flags=*/NULL, &complete));
  // Capacity covers the worst permutation and the temporary always resolves.
  IREE_ASSERT(complete);
  out_row->value_register_count_u16 =
      states[VM_CORE_REG_CLASS_ID_VALUE].register_count;
  out_row->ref_register_count_u16 =
      states[VM_CORE_REG_CLASS_ID_REF].register_count;
  IREE_RETURN_IF_ERROR(loom_vm_function_moves(
      moves, (loom_low_move_range_t){.count = move_count}, storage, stream));
  const iree_vm_bytecode_control_return_t instruction = {
      .opcode = IREE_VM_BYTECODE_OPCODE_CONTROL_RETURN,
  };
  return iree_io_stream_write(stream, sizeof(instruction), &instruction);
}

// Assign each referenced payload its image ordinal at first use.
static iree_status_t loom_vm_function_rodata(const loom_module_t* module,
                                             loom_symbol_ref_t symbol,
                                             loom_vm_program_build_t* plan,
                                             iree_diagnostic_emitter_t emitter,
                                             bool* out_accepted,
                                             uint64_t* out_ordinal) {
  *out_accepted = false;
  uint16_t* ordinal = &plan->rodata.ordinals_by_symbol[symbol.symbol_id];
  if (*ordinal == UINT16_MAX) {
    const loom_op_t* definition =
        module->symbols.entries[symbol.symbol_id].defining_op;
    const int64_t alignment = loom_global_rodata_def_alignment(definition);
    if (alignment > UINT32_MAX) {
      return loom_target_artifact_emit_limit(
          emitter, definition, IREE_SV("VM"),
          IREE_SV("read-only data alignment"), (uint64_t)alignment, UINT32_MAX);
    }
    *ordinal = (uint16_t)plan->rodata.count;
    plan->rodata.values[plan->rodata.count++] = definition;
    plan->rodata.alignment =
        iree_max(plan->rodata.alignment, (uint32_t)alignment);
  }
  *out_ordinal = *ordinal;
  *out_accepted = true;
  return iree_ok_status();
}

// Keep field encoding in its own compilation boundary instead of growing the
// register-allocation scope of frame and control-flow emission.
IREE_ATTRIBUTE_NOINLINE static iree_status_t loom_vm_function_packet(
    const loom_low_emission_frame_t* frame,
    const loom_low_schedule_node_t* node, loom_vm_program_build_t* module_plan,
    iree_diagnostic_emitter_t emitter, iree_io_stream_t* stream,
    bool* out_accepted) {
  *out_accepted = true;
  const loom_low_descriptor_t* descriptor = node->descriptor;
  const loom_value_ordinal_t* results =
      loom_low_schedule_node_const_result_ordinals(node);
  const loom_value_ordinal_t* inputs =
      loom_low_schedule_node_const_operand_ordinals(node);
  uint8_t packet[sizeof(iree_vm_bytecode_constant_i64_t)] = {
      (uint8_t)descriptor->encoding_id,
  };
  for (uint16_t i = 0; i < descriptor->operand_count; ++i) {
    const loom_low_operand_t* operand = loom_low_descriptor_operand(
        frame->target.descriptor_set, descriptor, i);
    const loom_value_ordinal_t ordinal =
        (operand->role == LOOM_LOW_OPERAND_ROLE_RESULT
             ? results
             : inputs)[operand->source_value_index];
    const loom_low_allocation_assignment_t* assignment =
        loom_low_allocation_assignment_for_value_ordinal(&frame->allocation,
                                                         ordinal, NULL);
    packet[operand->encoding_field_id] = (uint8_t)assignment->location_base;
  }
  const loom_low_descriptor_layout_t* descriptor_layout =
      loom_low_descriptor_layout(frame->target.descriptor_set, descriptor);
  iree_host_size_t packet_length = descriptor_layout->encoding_format_id;
  if (descriptor_layout->immediate_count) {
    // Required descriptor immediates and canonical IR dictionaries share name
    // order, established by the projection and Low verifier.
    const loom_named_attr_slice_t attributes =
        loom_low_const_isa(node->op) ? loom_low_const_attrs(node->op)
                                     : loom_low_op_attrs(node->op);
    // Keep constants canonical through Low CSE, including those synthesized by
    // address materializers. Select the shortest encoding of the complete cell
    // here; its high half also matters to untyped register copies and spills.
    if (packet[0] == IREE_VM_BYTECODE_OPCODE_CONSTANT_I32 ||
        packet[0] == IREE_VM_BYTECODE_OPCODE_CONSTANT_I64) {
      // Verified i32 immediates already have a zero high half.
      const loom_attribute_t bits_attr =
          packet[0] == IREE_VM_BYTECODE_OPCODE_CONSTANT_I32
              ? loom_vm_core_constant_i32_bits(attributes)
              : loom_vm_core_constant_i64_bits(attributes);
      const uint64_t bits = (uint64_t)bits_attr.i64;
      if (bits == 0) {
        packet[0] = IREE_VM_BYTECODE_OPCODE_CONSTANT_ZERO;
        packet_length = sizeof(iree_vm_bytecode_constant_zero_t);
      } else if (bits + UINT64_C(32768) <= UINT64_C(65535)) {
        packet[0] = IREE_VM_BYTECODE_OPCODE_CONSTANT_S16;
        memcpy(
            packet + offsetof(iree_vm_bytecode_constant_s16_t, immediate_i16),
            &bits, sizeof(int16_t));
        packet_length = sizeof(iree_vm_bytecode_constant_s16_t);
      } else {
        if (bits <= UINT32_MAX) {
          packet[0] = IREE_VM_BYTECODE_OPCODE_CONSTANT_I32;
          packet_length = sizeof(iree_vm_bytecode_constant_i32_t);
        }
        memcpy(packet + offsetof(iree_vm_bytecode_constant_i32_t, bits_u32),
               &bits,
               packet_length -
                   offsetof(iree_vm_bytecode_constant_i32_t, bits_u32));
      }
    } else {
      for (uint16_t i = 0; i < descriptor_layout->immediate_count; ++i) {
        const loom_low_immediate_t* immediate =
            &frame->target.descriptor_set
                 ->immediates[descriptor_layout->immediate_start + i];
        const loom_attribute_t value = attributes.entries[i].value;
        uint64_t bits;
        if (immediate->kind == LOOM_LOW_IMMEDIATE_KIND_SYMBOL) {
          IREE_RETURN_IF_ERROR(
              loom_vm_function_rodata(frame->module, value.symbol, module_plan,
                                      emitter, out_accepted, &bits));
          if (!*out_accepted) {
            return iree_ok_status();
          }
        } else {
          bits = (uint64_t)value.i64;
        }
        if (immediate->bit_width <= 8) {
          // Packed selector components share a zero-initialized packet byte.
          packet[immediate->encoding_field_id] |=
              (uint8_t)(bits << immediate->encoding_id);
        } else {
          memcpy(packet + immediate->encoding_field_id, &bits,
                 immediate->bit_width / 8);
        }
      }
    }
  }
  return iree_io_stream_write(stream, packet_length, packet);
}

// The scheduler retains call sites; module collection retains their signatures.
// Reserve the canonical offset-zero packet before projecting local storage.
static bool loom_vm_function_plan_calls(
    const loom_low_emission_frame_t* frame,
    const loom_vm_program_build_t* functions,
    loom_vm_function_storage_t* storage) {
  uint32_t packet_bytes = 0;
  uint32_t packet_refs = 0;
  for (iree_host_size_t i = 0; i < frame->schedule.call_node_count; ++i) {
    const loom_low_schedule_node_t* node =
        &frame->schedule.nodes[frame->schedule.call_node_indices[i]];
    const loom_vm_program_callable_t* binding =
        functions
            ->bindings_by_symbol[loom_low_func_call_callee(node->op).symbol_id];
    const iree_vm_bytecode_v0_signature_row_t* signature =
        &binding->signature.row;
    const uint32_t argument_overflow =
        signature->argument_value_count_u16 -
        iree_min(16, signature->argument_value_count_u16);
    const uint32_t result_overflow =
        signature->result_value_count_u16 -
        iree_min(16, signature->result_value_count_u16);
    packet_bytes = iree_max(
        packet_bytes, (argument_overflow + result_overflow) * sizeof(uint64_t));
    packet_refs = iree_max(packet_refs,
                           signature->argument_ref_count_u16 -
                               iree_min(16, signature->argument_ref_count_u16) +
                               signature->result_ref_count_u16 -
                               iree_min(16, signature->result_ref_count_u16));
  }
  if (packet_bytes > UINT16_MAX ||
      frame->schedule.requirements.storage_layout.space_sizes.stack_bytes >
          UINT16_MAX - packet_bytes) {
    return false;
  }
  storage->local_base = (uint16_t)packet_bytes;
  storage->packet_ref_count = packet_refs;
  return true;
}

// The shared plan preserves live callers and sequences the entire register and
// packet transfer graph. Emission carries no separate overflow ownership rule.
IREE_ATTRIBUTE_NOINLINE static iree_status_t loom_vm_function_call(
    const loom_low_emission_frame_t* frame, uint32_t node_index,
    const loom_vm_program_build_t* functions,
    const loom_vm_function_storage_t* storage,
    iree_diagnostic_emitter_t emitter, iree_io_stream_t* stream, bool* accepted,
    iree_vm_bytecode_v0_function_row_t* out_row) {
  const loom_low_schedule_node_t* node = &frame->schedule.nodes[node_index];
  const loom_vm_program_callable_t* binding =
      functions
          ->bindings_by_symbol[loom_low_func_call_callee(node->op).symbol_id];
  const iree_vm_bytecode_v0_signature_row_t* signature =
      &binding->signature.row;
  if (binding->may_yield &&
      !iree_any_bit_set(out_row->flags_u16,
                        IREE_VM_BYTECODE_FUNCTION_FLAG_MAY_YIELD)) {
    *accepted = false;
    return loom_target_artifact_emit_requirement(
        emitter, node->op, IREE_SV("VM"),
        IREE_SV("a may_yield caller for a call that may suspend"));
  }
  const loom_low_allocation_call_moves_t* moves =
      loom_low_allocation_find_call_moves_by_source_ordinal(&frame->allocation,
                                                            node_index);
  out_row->flags_u16 |= IREE_VM_BYTECODE_FUNCTION_FLAG_HAS_CALL;
  if (signature->argument_count_u16 !=
      (uint32_t)signature->argument_value_count_u16 +
          signature->argument_ref_count_u16 +
          signature->argument_function_count_u16) {
    out_row->call_value_scratch_count_u16 =
        iree_max(out_row->call_value_scratch_count_u16,
                 signature->argument_value_count_u16);
  }
  out_row->value_register_count_u16 =
      iree_max(out_row->value_register_count_u16,
               iree_min(16, iree_max(signature->argument_value_count_u16,
                                     signature->result_value_count_u16)));
  out_row->ref_register_count_u16 =
      iree_max(out_row->ref_register_count_u16,
               iree_min(16, iree_max(signature->argument_ref_count_u16,
                                     signature->result_ref_count_u16)));
  IREE_RETURN_IF_ERROR(loom_vm_function_moves(
      frame->allocation.moves, moves->arguments.moves, storage, stream));
  // Live source homes and repeated fields are preserved by the shared move
  // plan. Every direct argument cell therefore transfers its complete state.
  const iree_vm_bytecode_control_call_t instruction = {
      .opcode = IREE_VM_BYTECODE_OPCODE_CONTROL_CALL,
      .target_kind_u8 = binding->target_kind,
      .target_ordinal_u16 = binding->ordinal,
      .direct_ref_move_mask_u16 =
          (uint16_t)((1u << iree_min(16, signature->argument_ref_count_u16)) -
                     1),
  };
  IREE_RETURN_IF_ERROR(
      iree_io_stream_write(stream, sizeof(instruction), &instruction));
  return loom_vm_function_moves(frame->allocation.moves, moves->results.moves,
                                storage, stream);
}

// A frame address is a byte offset interpreted by the checked local-memory
// instructions. It never exposes a host address to VM value registers.
static iree_status_t loom_vm_function_storage_address(
    const loom_low_emission_frame_t* frame,
    const loom_low_schedule_node_t* node,
    const loom_vm_function_storage_t* storage, iree_io_stream_t* stream) {
  const loom_low_storage_layout_t* layout =
      &frame->schedule.requirements.storage_layout;
  loom_low_storage_layout_reference_t reference;
  loom_low_storage_layout_lookup_reference(
      &layout->index, layout->records,
      loom_low_storage_address_storage(node->op), &reference);
  const bool is_reference =
      reference.reservation.space == LOOM_STORAGE_SPACE_PRIVATE;
  const uint32_t cell_bytes =
      frame->target.descriptor_set->reg_classes[VM_CORE_REG_CLASS_ID_REF]
          .alloc_unit_bits /
      8;
  const uint32_t base = is_reference ? storage->packet_ref_count * cell_bytes
                                     : storage->local_base;
  const loom_low_allocation_assignment_t* assignment =
      loom_low_allocation_assignment_for_value_ordinal(
          &frame->allocation,
          loom_low_schedule_node_const_result_ordinals(node)[0], NULL);
  if (assignment->descriptor_reg_class_id != VM_CORE_REG_CLASS_ID_VALUE ||
      assignment->location_count != 1) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "VM frame addresses require one value register");
  }
  const iree_vm_bytecode_constant_i32_t instruction = {
      .opcode = IREE_VM_BYTECODE_OPCODE_CONSTANT_I32,
      .destination_v8 = (uint8_t)assignment->location_base,
      .bits_u32 = (uint32_t)(base + reference.reservation.byte_offset +
                             reference.byte_offset +
                             loom_low_storage_address_offset(node->op)),
  };
  return iree_io_stream_write(stream, sizeof(instruction), &instruction);
}

static iree_status_t loom_vm_function_storage(
    const loom_low_emission_frame_t* frame,
    const loom_low_schedule_node_t* node,
    const loom_vm_function_storage_t* storage,
    iree_diagnostic_emitter_t emitter, iree_io_stream_t* stream,
    bool* out_accepted) {
  *out_accepted = true;
  const bool is_store = loom_low_storage_store_isa(node->op);
  const loom_value_id_t storage_value =
      is_store ? loom_low_storage_store_storage(node->op)
               : loom_low_storage_load_storage(node->op);
  const uint64_t relative_offset = loom_low_storage_transfer_offset(node->op);
  const loom_low_storage_layout_t* layout =
      &frame->schedule.requirements.storage_layout;
  loom_low_storage_layout_reference_t reference;
  loom_low_storage_layout_lookup_reference(&layout->index, layout->records,
                                           storage_value, &reference);
  const loom_value_ordinal_t value_ordinal =
      (is_store ? loom_low_schedule_node_const_operand_ordinals(node)
                : loom_low_schedule_node_const_result_ordinals(node))[0];
  const loom_low_allocation_assignment_t* assignment =
      loom_low_allocation_assignment_for_value_ordinal(&frame->allocation,
                                                       value_ordinal, NULL);
  if (assignment->location_kind == LOOM_LOW_ALLOCATION_LOCATION_STORAGE) {
    return iree_ok_status();
  }
  const loom_low_reg_class_t* register_class =
      &frame->target.descriptor_set
           ->reg_classes[assignment->descriptor_reg_class_id];
  // Low verification establishes the byte offset. The descriptor cell size
  // includes padding in narrow scalar values and the managed reference cells.
  const uint32_t cell_bytes = register_class->alloc_unit_bits / 8;
  if ((uint64_t)assignment->location_count * cell_bytes >
      reference.byte_length - relative_offset) {
    *out_accepted = false;
    return loom_target_artifact_emit_requirement(
        emitter, node->op, IREE_SV("VM"),
        IREE_SV("a register transfer that fits within its storage span"));
  }
  const uint64_t byte_offset = reference.reservation.byte_offset +
                               reference.byte_offset + relative_offset;
  const bool is_reference =
      assignment->descriptor_reg_class_id == VM_CORE_REG_CLASS_ID_REF;
  if (reference.reservation.space !=
      (is_reference ? LOOM_STORAGE_SPACE_PRIVATE : LOOM_STORAGE_SPACE_STACK)) {
    *out_accepted = false;
    return loom_target_artifact_emit_requirement(
        emitter, node->op, IREE_SV("VM"),
        IREE_SV("private storage for references and stack storage for values"));
  }
  if (is_reference) {
    if (byte_offset % cell_bytes != 0) {
      *out_accepted = false;
      return loom_target_artifact_emit_requirement(
          emitter, node->op, IREE_SV("VM"),
          IREE_SV("cell-aligned reference storage offsets"));
    }
    const bool moves = loom_low_storage_transfer_moves(node->op);
    // Copying transfers preserve the source; moving transfers clear it.
    return loom_vm_function_transfer_refs(
        stream,
        is_store ? (moves ? IREE_VM_BYTECODE_OPCODE_REF_STACK_STORE_MOVE
                          : IREE_VM_BYTECODE_OPCODE_REF_STACK_STORE_COPY)
                 : (moves ? IREE_VM_BYTECODE_OPCODE_REF_STACK_LOAD_MOVE
                          : IREE_VM_BYTECODE_OPCODE_REF_STACK_LOAD_COPY),
        (uint16_t)(storage->packet_ref_count + byte_offset / cell_bytes),
        (uint16_t)assignment->location_base,
        (uint16_t)assignment->location_count);
  }
  return loom_vm_function_transfer_stack(
      stream, (uint16_t)(storage->local_base + byte_offset),
      (uint16_t)assignment->location_base, (uint16_t)assignment->location_count,
      is_store);
}

static iree_status_t loom_vm_function_borrow(
    const loom_low_emission_frame_t* frame,
    const loom_low_schedule_node_t* node, iree_io_stream_t* stream) {
  const loom_low_allocation_assignment_t* owner =
      loom_low_allocation_assignment_for_value_ordinal(
          &frame->allocation,
          loom_low_schedule_node_const_operand_ordinals(node)[0], NULL);
  const loom_low_allocation_assignment_t* pointer =
      loom_low_allocation_assignment_for_value_ordinal(
          &frame->allocation,
          loom_low_schedule_node_const_result_ordinals(node)[0], NULL);
  const iree_vm_bytecode_ref_retain_t instruction = {
      .opcode =
          frame->schedule.borrows
                      .values[loom_low_schedule_node_const_result_ordinals(
                          node)[0]] == LOOM_LOW_BORROW_COVERED
              ? IREE_VM_BYTECODE_OPCODE_REF_BORROW
              : IREE_VM_BYTECODE_OPCODE_REF_RETAIN,
      .destination_r8 = (uint8_t)pointer->location_base,
      .source_r8 = (uint8_t)owner->location_base,
  };
  return iree_io_stream_write(stream, sizeof(instruction), &instruction);
}

static iree_status_t loom_vm_function_release(
    const loom_low_emission_frame_t* frame,
    const loom_low_schedule_node_t* node, iree_io_stream_t* stream) {
  const loom_value_ordinal_t value_ordinal =
      loom_low_schedule_node_const_operand_ordinals(node)[0];
  const loom_low_allocation_assignment_t* assignment =
      loom_low_allocation_assignment_for_value_ordinal(&frame->allocation,
                                                       value_ordinal, NULL);
  const iree_vm_bytecode_ref_discard_t instruction = {
      .opcode = IREE_VM_BYTECODE_OPCODE_REF_DISCARD,
      .source_r8 = (uint8_t)assignment->location_base,
  };
  return iree_io_stream_write(stream, sizeof(instruction), &instruction);
}

// Static register parameters occupy the entry prefix of the local value
// domain. Unused overflow arguments have no assignment and need no load.
static iree_status_t loom_vm_function_arguments(
    const loom_low_emission_frame_t* frame,
    const loom_vm_function_signature_t* signature, uint16_t argument_count,
    const loom_vm_function_storage_t* storage, iree_io_stream_t* stream) {
  iree_status_t status = iree_ok_status();
  for (uint16_t i = 0; i < argument_count && iree_status_is_ok(status); ++i) {
    const loom_low_allocation_abi_location_t* source = &signature->locations[i];
    if (source->location_kind != LOOM_LOW_ALLOCATION_LOCATION_CALL_STORAGE) {
      continue;
    }
    const loom_low_allocation_assignment_t* assignment =
        loom_low_allocation_assignment_for_value_ordinal(&frame->allocation, i,
                                                         NULL);
    if (!assignment) {
      continue;
    }
    const bool is_ref =
        source->descriptor_reg_class_id == VM_CORE_REG_CLASS_ID_REF;
    const bool spilled =
        assignment->location_kind == LOOM_LOW_ALLOCATION_LOCATION_STORAGE;
    const uint16_t destination =
        spilled ? storage->binding_locations[assignment->location_base]
                : assignment->location_base;
    if (spilled && is_ref) {
      status = loom_vm_function_copy_ref(
          stream, storage, destination, source->location_base,
          IREE_VM_BYTECODE_OPCODE_REF_ABI_ARGUMENT_LOAD_MOVE,
          IREE_VM_BYTECODE_OPCODE_REF_STACK_STORE_MOVE);
      continue;
    }
    if (spilled) {
      status = loom_vm_function_transfer_stack(stream, storage->borrowed_value,
                                               0, 1, true);
    }
    for (uint32_t unit = 0;
         unit < assignment->unit_count && iree_status_is_ok(status); ++unit) {
      const uint32_t point = assignment->unit_point_start + unit;
      // A dead pair lane can share its location with another live argument.
      // Entry loads obey the same per-unit liveness as register allocation.
      if (frame->allocation.unit_start_points[point] ==
          frame->allocation.unit_end_points[point]) {
        continue;
      }
      const iree_vm_bytecode_value_abi_argument_load_t instruction = {
          .opcode = is_ref ? IREE_VM_BYTECODE_OPCODE_REF_ABI_ARGUMENT_LOAD_MOVE
                           : IREE_VM_BYTECODE_OPCODE_VALUE_ABI_ARGUMENT_LOAD,
          .destination_v8 = spilled ? 0 : (uint8_t)(destination + unit),
          .slot_u16 = source->location_base + unit,
      };
      status = iree_io_stream_write(stream, sizeof(instruction), &instruction);
      if (iree_status_is_ok(status) && spilled) {
        status = loom_vm_function_transfer_stack(
            stream, destination + unit * sizeof(uint64_t), 0, 1, true);
      }
    }
    if (iree_status_is_ok(status) && spilled) {
      status = loom_vm_function_transfer_stack(stream, storage->borrowed_value,
                                               0, 1, false);
    }
  }
  return status;
}

static const loom_low_call_contract_t* loom_vm_function_call_contract_query(
    void* user_data, loom_symbol_ref_t callee) {
  const loom_vm_program_build_t* program = user_data;
  const loom_vm_program_callable_t* binding =
      program->bindings_by_symbol[callee.symbol_id];
  return binding != NULL ? &binding->call_contract : NULL;
}

iree_status_t loom_vm_function_plan_write(
    loom_module_t* module, loom_func_like_t function,
    const loom_target_function_version_t* function_version,
    const loom_low_descriptor_registry_t* descriptor_registry,
    iree_diagnostic_emitter_t diagnostic_emitter,
    const loom_vm_function_signature_t* signature,
    loom_vm_program_build_t* functions, iree_arena_allocator_t* arena,
    iree_io_stream_t* stream, bool* out_accepted,
    iree_vm_bytecode_v0_function_row_t* out_row) {
  *out_accepted = false;
  loom_diagnostic_export_scope_t diagnostic_scope = {
      .export_name = loom_target_facts_export_name(
          function_version != NULL ? function_version->function_target_facts
                                   : NULL),
      .target = diagnostic_emitter,
  };
  diagnostic_emitter = loom_diagnostic_export_scope_emitter(&diagnostic_scope);
  uint16_t argument_count = 0;
  loom_func_like_arg_ids(function, &argument_count);
  const loom_low_emission_frame_options_t options = {
      .descriptor_registry = descriptor_registry,
      .function_target_facts = function_version != NULL
                                   ? function_version->function_target_facts
                                   : NULL,
      .memory_accesses =
          function_version != NULL ? function_version->memory_accesses : NULL,
      .loop_execution =
          function_version != NULL ? function_version->loop_execution : NULL,
      .schedule_strategy = LOOM_LOW_SCHEDULE_STRATEGY_SOURCE_PRIORITY,
      .allocation_entry_locations = signature->locations,
      .allocation_entry_location_count = argument_count,
      .call_contracts =
          {
              .query = loom_vm_function_call_contract_query,
              .user_data = functions,
          },
      .synchronous_storage_spaces =
          LOOM_LOW_STORAGE_SPACE_SET_STACK | LOOM_LOW_STORAGE_SPACE_SET_PRIVATE,
      .emitter = diagnostic_emitter,
  };
  const loom_low_emission_frame_spill_free_options_t spill_options = {
      .materialization_options =
          {
              .has_supported_storage_spaces = true,
              .supported_storage_spaces = LOOM_LOW_STORAGE_SPACE_SET_STACK |
                                          LOOM_LOW_STORAGE_SPACE_SET_PRIVATE,
          },
  };
  loom_low_emission_frame_t frame = {0};
  bool frame_accepted = false;
  IREE_RETURN_IF_ERROR(loom_low_emission_frame_build_spill_free(
      module, function.op, &options, &spill_options, arena, &frame,
      &frame_accepted));
  if (!frame_accepted) {
    return iree_ok_status();
  }
  const loom_low_storage_layout_space_sizes_t local_storage =
      frame.schedule.requirements.storage_layout.space_sizes;
  if (local_storage.scratch_bytes || local_storage.workgroup_bytes) {
    return loom_target_artifact_emit_requirement(
        diagnostic_emitter, function.op, IREE_SV("VM"),
        IREE_SV("stack or private local storage"));
  }
  // Preparation projects invocation storage once; calls consume retained moves.
  loom_vm_function_storage_t storage = {0};
  if (!loom_vm_function_plan_calls(&frame, functions, &storage)) {
    return loom_target_artifact_emit_requirement(
        diagnostic_emitter, function.op, IREE_SV("VM"),
        IREE_SV("at most 65535 bytes of local storage including call packets"));
  }
  uint64_t local_byte_length = storage.local_base + local_storage.stack_bytes;
  const uint32_t ref_cell_bytes =
      frame.target.descriptor_set->reg_classes[VM_CORE_REG_CLASS_ID_REF]
          .alloc_unit_bits /
      8;
  const uint64_t private_ref_count =
      iree_device_size_ceil_div(local_storage.private_bytes, ref_cell_bytes);
  uint64_t local_ref_count = storage.packet_ref_count + private_ref_count;
  if (frame.allocation.move_storage_count) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, frame.allocation.move_storage_count,
        sizeof(*storage.move_locations), (void**)&storage.move_locations));
    for (iree_host_size_t i = 0; i < frame.allocation.move_storage_count; ++i) {
      const loom_low_move_storage_t* cell = &frame.allocation.move_storage[i];
      if (cell->register_class == VM_CORE_REG_CLASS_ID_REF) {
        storage.move_locations[i] = (uint16_t)local_ref_count;
        local_ref_count += cell->byte_length / ref_cell_bytes;
      } else {
        // The authored frame is bounded above before these register-sized
        // temporaries are appended. Their u32 count cannot overflow u64.
        const uint64_t byte_offset =
            iree_align_uint64(local_byte_length, cell->byte_alignment);
        local_byte_length = byte_offset + cell->byte_length;
        storage.move_locations[i] = (uint16_t)byte_offset;
      }
    }
  }
  const loom_low_storage_transport_t* transport =
      frame.allocation.storage_transport;
  bool needs_value_scratch = false;
  bool needs_ref_scratch = signature->row.result_ref_count_u16 > 16;
  if (transport) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, transport->binding_count, sizeof(*storage.binding_locations),
        (void**)&storage.binding_locations));
    for (iree_host_size_t i = 0; i < transport->binding_count; ++i) {
      const loom_low_storage_transport_binding_t* binding =
          &transport->bindings[i];
      const bool is_ref = binding->register_class == VM_CORE_REG_CLASS_ID_REF;
      if (binding->space !=
          (is_ref ? LOOM_STORAGE_SPACE_PRIVATE : LOOM_STORAGE_SPACE_STACK)) {
        return loom_target_artifact_emit_requirement(
            diagnostic_emitter, binding->op, IREE_SV("VM"),
            IREE_SV(
                "private storage for references and stack storage for values"));
      }
      if (is_ref && binding->byte_offset % ref_cell_bytes) {
        return loom_target_artifact_emit_requirement(
            diagnostic_emitter, binding->op, IREE_SV("VM"),
            IREE_SV("cell-aligned reference storage offsets"));
      }
      storage.binding_locations[i] =
          (uint16_t)(is_ref ? storage.packet_ref_count +
                                  binding->byte_offset / ref_cell_bytes
                            : storage.local_base + binding->byte_offset);
      // Direct ABI registers transfer to storage without a borrowed register.
      // Byte-stack packet copies do too; only incoming/return overflow needs
      // value scratch. Reference packet copies preserve an owner in a slot.
      if (is_ref) {
        needs_ref_scratch |= signature->row.argument_ref_count_u16 > 16 ||
                             storage.packet_ref_count != 0;
      } else {
        needs_value_scratch |= signature->row.argument_value_count_u16 > 16 ||
                               signature->row.result_value_count_u16 > 16;
      }
    }
  }
  if (needs_value_scratch) {
    const uint64_t byte_offset =
        iree_align_uint64(local_byte_length, sizeof(uint64_t));
    local_byte_length = byte_offset + sizeof(uint64_t);
    storage.borrowed_value = (uint16_t)byte_offset;
  }
  if (needs_ref_scratch) {
    storage.borrowed_ref = (uint16_t)local_ref_count++;
  }
  if (local_byte_length > UINT16_MAX) {
    return loom_target_artifact_emit_limit(
        diagnostic_emitter, function.op, IREE_SV("VM"),
        IREE_SV("local storage byte length"), local_byte_length, UINT16_MAX);
  }
  out_row->local_byte_length_u16 = (uint16_t)local_byte_length;
  if (local_ref_count > (uint64_t)UINT16_MAX + 1) {
    return loom_target_artifact_emit_limit(
        diagnostic_emitter, function.op, IREE_SV("VM"),
        IREE_SV("local reference count"), local_ref_count,
        (uint32_t)UINT16_MAX + 1);
  }
  out_row->local_ref_count_u32 = (uint32_t)local_ref_count;
  out_row->value_register_count_u16 = (uint16_t)iree_max(
      iree_min(16, iree_max(signature->row.argument_value_count_u16,
                            signature->row.result_value_count_u16)),
      frame.allocation.physical_extents
          .ends_by_reg_class[VM_CORE_REG_CLASS_ID_VALUE]);
  out_row->ref_register_count_u16 = (uint16_t)iree_max(
      iree_min(16, iree_max(signature->row.argument_ref_count_u16,
                            signature->row.result_ref_count_u16)),
      frame.allocation.physical_extents
          .ends_by_reg_class[VM_CORE_REG_CLASS_ID_REF]);
  out_row->block_count_u32 = (uint32_t)frame.schedule.block_count;
  loom_low_move_sequence_scratch_t return_scratch = {0};
  IREE_RETURN_IF_ERROR(loom_low_move_sequence_scratch_initialize(
      arena,
      iree_min(16, signature->row.result_value_count_u16) +
          iree_min(16, signature->row.result_ref_count_u16),
      &return_scratch));
  const loom_cfg_graph_t* graph = &frame.schedule.cfg_graph;
  iree_io_stream_pos_t* block_offsets = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, graph->block_count,
                                                 sizeof(*block_offsets),
                                                 (void**)&block_offsets));
  loom_vm_branch_fixup_t* fixups = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, graph->edge_count, sizeof(*fixups), (void**)&fixups));
  iree_host_size_t fixup_count = 0;
  iree_host_size_t edge_copy_index = 0;

  const iree_io_stream_pos_t start = iree_io_stream_offset(stream);
  bool accepted = true;
  iree_status_t status = iree_ok_status();
  if (frame.allocation.entry_moves.moves.count != 0 ||
      signature->row.argument_value_count_u16 > 16 ||
      signature->row.argument_ref_count_u16 > 16) {
    // The ABI prologue executes once. Branches to the first body block carry
    // their own arguments and must not reload the original invocation inputs.
    const iree_vm_bytecode_control_block_t instruction = {
        .opcode = IREE_VM_BYTECODE_OPCODE_CONTROL_BLOCK,
    };
    status = iree_io_stream_write(stream, sizeof(instruction), &instruction);
    if (iree_status_is_ok(status)) {
      status = loom_vm_function_moves(frame.allocation.moves,
                                      frame.allocation.entry_moves.moves,
                                      &storage, stream);
    }
    if (iree_status_is_ok(status)) {
      status = loom_vm_function_arguments(&frame, signature, argument_count,
                                          &storage, stream);
    }
    ++out_row->block_count_u32;
  }
  for (iree_host_size_t b = 0;
       b < frame.schedule.block_count && iree_status_is_ok(status) && accepted;
       ++b) {
    const loom_low_schedule_block_t* block = &frame.schedule.blocks[b];
    block_offsets[b] = iree_io_stream_offset(stream);
    const iree_vm_bytecode_control_block_t instruction = {
        .opcode = IREE_VM_BYTECODE_OPCODE_CONTROL_BLOCK,
    };
    status = iree_io_stream_write(stream, sizeof(instruction), &instruction);
    for (uint32_t i = 0; i < block->scheduled_node_count &&
                         iree_status_is_ok(status) && accepted;
         ++i) {
      const uint32_t node_index =
          frame.schedule
              .scheduled_node_indices[block->scheduled_node_start + i];
      const loom_low_schedule_node_t* node = &frame.schedule.nodes[node_index];
      if (loom_traits_are_compile_time_only(node->traits)) {
        continue;
      }
      if (node->descriptor) {
        status = loom_vm_function_packet(&frame, node, functions,
                                         diagnostic_emitter, stream, &accepted);
      } else {
        switch (node->op->kind) {
          case LOOM_OP_LOW_FUNC_CALL:
            status = loom_vm_function_call(&frame, node_index, functions,
                                           &storage, diagnostic_emitter, stream,
                                           &accepted, out_row);
            break;
          case LOOM_OP_LOW_STORAGE_RESERVE:
          case LOOM_OP_LOW_STORAGE_VIEW:
            // Storage layout is already fixed by the shared scheduler.
            break;
          case LOOM_OP_LOW_STORAGE_ADDRESS:
            status = loom_vm_function_storage_address(&frame, node, &storage,
                                                      stream);
            break;
          case LOOM_OP_LOW_SPILL:
          case LOOM_OP_LOW_RELOAD:
          case LOOM_OP_LOW_SPILL_MOVE:
          case LOOM_OP_LOW_RELOAD_MOVE:
            status = loom_vm_function_storage(
                &frame, node, &storage, diagnostic_emitter, stream, &accepted);
            break;
          case LOOM_OP_LOW_RELEASE:
            status = loom_vm_function_release(&frame, node, stream);
            break;
          case LOOM_OP_LOW_BORROW:
            status = loom_vm_function_borrow(&frame, node, stream);
            break;
          case LOOM_OP_LOW_RETURN:
            status =
                loom_vm_function_return(&frame, node, &return_scratch, &storage,
                                        stream, signature, out_row);
            break;
          case LOOM_OP_LOW_UNREACHABLE: {
            const iree_vm_bytecode_control_return_t instruction = {
                .opcode = IREE_VM_BYTECODE_OPCODE_CONTROL_RETURN,
            };
            status =
                iree_io_stream_write(stream, sizeof(instruction), &instruction);
            break;
          }
          case LOOM_OP_LOW_COND_BR: {
            const uint16_t* targets =
                graph->successor_indices + graph->blocks[b].successor_start;
            const loom_value_ordinal_t condition_ordinal =
                loom_low_schedule_node_const_operand_ordinals(node)[0];
            const uint8_t condition =
                (uint8_t)loom_low_allocation_assignment_for_value_ordinal(
                    &frame.allocation, condition_ordinal, NULL)
                    ->location_base;
            // Invert the condition when the true edge can fall through.
            // Otherwise branch on true and emit the false jump only if it
            // cannot fall through.
            if (targets[0] == b + 1) {
              status = loom_vm_function_branch(
                  stream, IREE_VM_BYTECODE_OPCODE_CONTROL_BRANCH_UNLESS_S32,
                  condition, targets[1], &fixups[fixup_count++]);
            } else {
              status = loom_vm_function_branch(
                  stream, IREE_VM_BYTECODE_OPCODE_CONTROL_BRANCH_IF_S32,
                  condition, targets[0], &fixups[fixup_count++]);
              if (iree_status_is_ok(status) && targets[1] != b + 1) {
                status = loom_vm_function_branch(
                    stream, IREE_VM_BYTECODE_OPCODE_CONTROL_BRANCH_S32, 0,
                    targets[1], &fixups[fixup_count++]);
              }
            }
            break;
          }
          case LOOM_OP_LOW_COPY:
          case LOOM_OP_LOW_MOVE:
          case LOOM_OP_LOW_SLICE:
          case LOOM_OP_LOW_CONCAT: {
            const loom_low_allocation_packet_move_group_t* group =
                loom_low_allocation_find_packet_move_group_by_source_ordinal(
                    &frame.allocation, node_index);
            if (group) {
              const loom_low_move_range_t range = group->move_group.moves;
              status = loom_vm_function_moves(frame.allocation.moves, range,
                                              &storage, stream);
            }
            break;
          }
          default: {
            if (!loom_direct_branch_isa(node->op)) {
              accepted = false;
              status = loom_target_artifact_emit_requirement(
                  diagnostic_emitter, node->op, IREE_SV("VM"),
                  IREE_SV("an operation supported by VM instruction emission"));
              break;
            }
            // Allocation records one group for each payload-bearing branch, in
            // source block order, including groups whose moves all coalesced.
            if (node->operand_count) {
              const loom_low_move_range_t range =
                  frame.allocation.edge_copy_groups[edge_copy_index++]
                      .move_group.moves;
              status = loom_vm_function_moves(frame.allocation.moves, range,
                                              &storage, stream);
            }
            const uint16_t target =
                graph->successor_indices[graph->blocks[b].successor_start];
            if (iree_status_is_ok(status) && target != b + 1) {
              status = loom_vm_function_branch(
                  stream, IREE_VM_BYTECODE_OPCODE_CONTROL_BRANCH_S32, 0, target,
                  &fixups[fixup_count++]);
            }
            break;
          }
        }
      }
    }
  }
  if (iree_status_is_ok(status) && accepted) {
    const iree_io_stream_pos_t end = iree_io_stream_offset(stream);
    const iree_io_stream_pos_t length = end - start;
    if (length > INT32_MAX) {
      accepted = false;
      status = loom_target_artifact_emit_limit(
          diagnostic_emitter, function.op, IREE_SV("VM"),
          IREE_SV("function bytecode length"), (uint64_t)length, INT32_MAX);
    } else {
      out_row->bytecode_length_u32 = (uint32_t)length;
    }
    for (iree_host_size_t i = 0;
         i < fixup_count && iree_status_is_ok(status) && accepted; ++i) {
      const loom_vm_branch_fixup_t fixup = fixups[i];
      const int32_t displacement =
          (int32_t)((block_offsets[fixup.target_block] - fixup.offset -
                     (iree_io_stream_pos_t)sizeof(int32_t)) /
                    4);
      status =
          iree_io_stream_seek(stream, IREE_IO_STREAM_SEEK_SET, fixup.offset);
      if (iree_status_is_ok(status)) {
        status =
            iree_io_stream_write(stream, sizeof(displacement), &displacement);
      }
    }
    if (fixup_count && iree_status_is_ok(status) && accepted) {
      status = iree_io_stream_seek(stream, IREE_IO_STREAM_SEEK_SET, end);
    }
  }
  if (iree_status_is_ok(status) && accepted) {
    *out_accepted = true;
  }
  return status;
}
