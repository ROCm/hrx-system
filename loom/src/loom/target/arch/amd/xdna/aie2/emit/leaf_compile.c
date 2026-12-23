// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/emit/leaf_compile.h"

#include <string.h>

#include "loom/codegen/low/diagnostics.h"
#include "loom/codegen/low/frame.h"
#include "loom/codegen/low/packet.h"
#include "loom/codegen/low/schedule/physical_issue.h"
#include "loom/error/parameter.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/amd/xdna/aie/branch.h"
#include "loom/target/arch/amd/xdna/aie/instruction.h"
#include "loom/target/arch/amd/xdna/aie/program_capacity.h"
#include "loom/target/arch/amd/xdna/aie2/call_abi.h"
#include "loom/target/arch/amd/xdna/aie2/core_structure.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/encoding.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/low_registry.h"
#include "loom/target/arch/amd/xdna/aie2/emit/function_envelope.h"
#include "loom/target/arch/amd/xdna/aie2/emit/spill.h"
#include "loom/target/arch/amd/xdna/aie2/emit/stack_frame.h"
#include "loom/target/arch/amd/xdna/aie2/encoding/encoding.h"
#include "loom/target/arch/amd/xdna/aie2/machine/machine.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"
#include "loom/target/registers.h"

#define LOOM_AIE2_EMIT_PACKET_NONE UINT32_MAX
#define LOOM_AIE2_EMIT_BLOCK_ALIGNMENT 16u

typedef struct loom_aie2_emit_cycle_t {
  // Bundle format selecting physical slot windows.
  loom_aie2_bundle_format_id_t format;
  // Encoded slots in this bundle (one for ordinary instructions).
  loom_aie2_encoded_slot_t slots[LOOM_AIE2_ENCODING_MAX_BUNDLE_SLOT_COUNT];
  // Number of populated entries in |slots|.
  uint8_t slot_count;
  // Bundle byte length.
  uint8_t byte_length;
  // Byte offset in the contribution code section.
  uint32_t byte_offset;
  // Source block containing this bundle.
  uint32_t block_index;
  // Logical Low issue cycle represented by this bundle.
  uint32_t logical_issue_cycle;
  // True when this cycle carries only synthetic idle NOPs.
  bool idle;
} loom_aie2_emit_cycle_t;

typedef struct loom_aie2_pending_branch_t {
  // Cycle carrying the branch instruction.
  uint32_t cycle_index;
  // Physical slot occupied by the branch.
  uint16_t slot_id;
  // Branch descriptor ordinal.
  uint32_t descriptor_ordinal;
  // Condition physical register ID, or UINT16_MAX for a direct jump.
  uint16_t condition_register;
  // Destination scheduled block ordinal.
  uint32_t target_block_index;
} loom_aie2_pending_branch_t;

typedef struct loom_aie2_pending_call_t {
  // Cycle carrying the JL instruction.
  uint32_t cycle_index;
  // Arena-owned callee name.
  iree_string_view_t target_name;
} loom_aie2_pending_call_t;

typedef struct loom_aie2_leaf_builder_t {
  // Emission frame owning schedule and allocation.
  const loom_low_emission_frame_t* frame;
  // Descriptor vocabulary.
  const loom_low_descriptor_set_t* descriptors;
  // Schedule model.
  const loom_low_schedule_model_t* schedule_model;
  // Structured diagnostic sink.
  iree_diagnostic_emitter_t emitter;
  // Retained physical issue admission state.
  loom_low_physical_issue_t issue;
  // Arena owned by the caller receiving the final contribution.
  iree_arena_allocator_t* arena;
  // Scratch arena retained through planning.
  iree_arena_allocator_t* scratch;
  // Dense issue-cycle bundle array.
  loom_aie2_emit_cycle_t* cycles;
  iree_host_size_t cycle_capacity;
  uint32_t cycle_count;
  // Encoded byte length of all appended cycles.
  uint32_t byte_length;
  // Message-local branch and call fixup records.
  loom_aie2_pending_branch_t* branches;
  iree_host_size_t branch_capacity;
  iree_host_size_t branch_count;
  loom_aie2_pending_call_t* calls;
  iree_host_size_t call_capacity;
  iree_host_size_t call_count;
  // Last native instruction issue cycle, or zero when none.
  uint32_t last_native_cycle;
  // Function entry/exit stack adjustment sequences.
  const loom_aie2_function_envelope_t* envelope;
  // True for a resident entry program ending in DONE.
  bool is_entry;
  // True when a diagnostic was already emitted.
  bool rejected;
  // Saved link-register slot offset for helpers containing nested calls.
  bool saves_link_register;
  int64_t link_save_offset;
} loom_aie2_leaf_builder_t;

static iree_status_t loom_aie2_leaf_bad(loom_aie2_leaf_builder_t* builder,
                                        const loom_op_t* op,
                                        iree_string_view_t requirement) {
  builder->rejected = true;
  const loom_diagnostic_param_t params[] = {
      loom_param_string(requirement),
  };
  const loom_diagnostic_emission_t emission = {
      .op = op,
      .error = LOOM_ERR_XDNA_051,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params),
  };
  return iree_diagnostic_emit(builder->emitter, &emission);
}

static uint16_t loom_aie2_first_candidate_register(
    const loom_low_descriptor_set_t* set, const loom_low_operand_t* operand) {
  IREE_ASSERT_GT(operand->reg_class_alt_count, 0);
  const uint16_t reg_class_id =
      set->reg_class_alts[operand->reg_class_alt_start].reg_class_id;
  const loom_low_reg_class_t* reg_class = &set->reg_classes[reg_class_id];
  return set->physical_register_candidate_ids
      [reg_class->physical_register_candidate_start];
}

static bool loom_aie2_operand_accepts_register(
    const loom_low_descriptor_set_t* set, const loom_low_operand_t* operand,
    uint16_t physical_register) {
  for (uint16_t i = 0; i < operand->reg_class_alt_count; ++i) {
    const uint16_t reg_class_id =
        set->reg_class_alts[operand->reg_class_alt_start + i].reg_class_id;
    if (loom_low_descriptor_set_find_physical_register_candidate(
            set, reg_class_id, physical_register, NULL)) {
      return true;
    }
  }
  return false;
}

static bool loom_aie2_is_copy_semantic_tag(iree_string_view_t tag) {
  return iree_string_view_equal(tag, IREE_SV("mov_mv_scl")) ||
         iree_string_view_equal(tag, IREE_SV("mov_d1")) ||
         iree_string_view_equal(tag, IREE_SV("mov_d2")) ||
         iree_string_view_equal(tag, IREE_SV("mov_d3")) ||
         iree_string_view_equal(tag, IREE_SV("mov_d4")) ||
         iree_string_view_equal(tag, IREE_SV("mov_d5")) ||
         iree_string_view_equal(tag, IREE_SV("mov_d6")) ||
         iree_string_view_equal(tag, IREE_SV("vmov_mv_w")) ||
         iree_string_view_equal(tag, IREE_SV("vmov_mv_x")) ||
         iree_string_view_equal(tag, IREE_SV("vmov_mv_cm")) ||
         iree_string_view_equal(tag, IREE_SV("vmov_d"));
}

// Finds one native copy descriptor that accepts both physical registers.
static uint32_t loom_aie2_find_move_descriptor(
    const loom_low_descriptor_set_t* set, uint16_t destination_register,
    uint16_t source_register) {
  for (uint32_t ordinal = 0; ordinal < set->descriptor_ordinal_count;
       ++ordinal) {
    const loom_low_descriptor_t* descriptor = &set->descriptors[ordinal];
    if (descriptor->result_count != 1 || descriptor->operand_count != 2) {
      continue;
    }
    const loom_low_descriptor_layout_t* layout =
        loom_low_descriptor_layout(set, descriptor);
    if (layout->immediate_count != 0) {
      continue;
    }
    const iree_string_view_t tag = loom_low_descriptor_set_string(
        set, loom_low_descriptor_semantic_tag_string_ref(set, descriptor));
    if (!loom_aie2_is_copy_semantic_tag(tag)) {
      continue;
    }
    const loom_low_operand_t* result =
        loom_low_descriptor_operand(set, descriptor, 0);
    const loom_low_operand_t* operand =
        loom_low_descriptor_operand(set, descriptor, 1);
    if (result->role != LOOM_LOW_OPERAND_ROLE_RESULT ||
        operand->role != LOOM_LOW_OPERAND_ROLE_OPERAND ||
        result->encoding_field_id == 0 || operand->encoding_field_id == 0) {
      continue;
    }
    if (loom_aie2_operand_accepts_register(set, result, destination_register) &&
        loom_aie2_operand_accepts_register(set, operand, source_register)) {
      return ordinal;
    }
  }
  return LOOM_LOW_DESCRIPTOR_ORDINAL_NONE;
}

static iree_status_t loom_aie2_reserve_cycles(loom_aie2_leaf_builder_t* builder,
                                              uint32_t required_count) {
  if (required_count <= builder->cycle_capacity) {
    return iree_ok_status();
  }
  iree_host_size_t new_capacity =
      builder->cycle_capacity ? builder->cycle_capacity : 64;
  while (new_capacity < required_count) {
    new_capacity *= 2;
  }
  return iree_arena_grow_array(builder->scratch, builder->cycle_capacity,
                               new_capacity, sizeof(*builder->cycles),
                               &builder->cycle_capacity,
                               (void**)&builder->cycles);
}

static void loom_aie2_append_idle_cycle(loom_aie2_leaf_builder_t* builder,
                                        uint8_t byte_length) {
  IREE_ASSERT(byte_length >= 2 && byte_length <= 16 && (byte_length % 2) == 0);
  loom_aie2_decoded_bundle_t decoded;
  loom_aie2_encoding_idle_bundle(byte_length, &decoded);
  IREE_ASSERT_LE(decoded.slot_count, LOOM_AIE2_ENCODING_MAX_BUNDLE_SLOT_COUNT);
  IREE_ASSERT_LT(builder->cycle_count, builder->cycle_capacity);
  loom_aie2_emit_cycle_t* cycle = &builder->cycles[builder->cycle_count++];
  memset(cycle, 0, sizeof(*cycle));
  cycle->format = decoded.format;
  cycle->slot_count = decoded.slot_count;
  for (uint8_t i = 0; i < decoded.slot_count; ++i) {
    cycle->slots[i] = decoded.slots[i];
  }
  cycle->byte_length = byte_length;
  cycle->byte_offset = builder->byte_length;
  cycle->idle = true;
  builder->byte_length += byte_length;
}

static void loom_aie2_align_block(loom_aie2_leaf_builder_t* builder) {
  const uint32_t offset = builder->byte_length % LOOM_AIE2_EMIT_BLOCK_ALIGNMENT;
  if (offset == 0) {
    return;
  }
  const uint32_t padding = LOOM_AIE2_EMIT_BLOCK_ALIGNMENT - offset;
  IREE_ASSERT(padding >= 2 && padding <= LOOM_AIE2_EMIT_BLOCK_ALIGNMENT);
  loom_aie2_append_idle_cycle(builder, (uint8_t)padding);
}

static uint16_t loom_aie2_descriptor_register(
    loom_aie2_leaf_builder_t* builder, const loom_low_packet_view_t* packet,
    const loom_low_descriptor_t* descriptor, uint16_t operand_index,
    const loom_low_allocation_assignment_t** out_assignment,
    loom_low_allocation_assignment_t* implicit_storage) {
  const loom_low_descriptor_set_t* set = builder->descriptors;
  const loom_low_operand_t* operand =
      loom_low_descriptor_operand(set, descriptor, operand_index);
  if (out_assignment) {
    *out_assignment = NULL;
  }
  if (operand->role == LOOM_LOW_OPERAND_ROLE_IMPLICIT) {
    const uint16_t physical_register =
        loom_aie2_first_candidate_register(set, operand);
    if (implicit_storage != NULL) {
      const uint16_t reg_class_id =
          set->reg_class_alts[operand->reg_class_alt_start].reg_class_id;
      *implicit_storage = (loom_low_allocation_assignment_t){
          .descriptor_reg_class_id = reg_class_id,
          .unit_count = 1,
          .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
          .location_base = physical_register,
          .location_count = 1,
      };
      *out_assignment = implicit_storage;
    }
    return physical_register;
  }
  const loom_low_allocation_assignment_t* assignment =
      packet ? loom_low_packet_descriptor_operand_assignment(
                   &builder->frame->allocation, packet, operand_index)
             : NULL;
  if (assignment == NULL) {
    return loom_aie2_first_candidate_register(set, operand);
  }
  if (assignment->location_kind !=
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER) {
    return loom_aie2_first_candidate_register(set, operand);
  }
  if (out_assignment) {
    *out_assignment = assignment;
  }
  return (uint16_t)assignment->location_base;
}

static iree_status_t loom_aie2_emit_instruction_slot(
    loom_aie2_leaf_builder_t* builder, uint32_t descriptor_ordinal,
    loom_aie2_encoded_slot_t encoded_slot, const uint16_t* physical_registers,
    uint32_t packet_index, uint32_t logical_issue_cycle,
    uint32_t* out_cycle_index) {
  const loom_low_descriptor_t* descriptor =
      &builder->descriptors->descriptors[descriptor_ordinal];
  const loom_low_physical_instruction_t instruction =
      loom_low_physical_instruction_make(
          builder->descriptors, builder->schedule_model, descriptor_ordinal,
          physical_registers);
  uint32_t proposed = builder->cycle_count;
  if (packet_index != LOOM_AIE2_EMIT_PACKET_NONE) {
    proposed = iree_max(proposed, loom_low_physical_issue_source_ready_cycle(
                                      &builder->issue, packet_index));
  }
  while (builder->cycle_count < proposed) {
    IREE_RETURN_IF_ERROR(
        loom_aie2_reserve_cycles(builder, builder->cycle_count + 1));
    loom_aie2_append_idle_cycle(builder, 2);
  }
  uint32_t cycle = loom_low_physical_issue_find_earliest_issue_cycle(
      &builder->issue, &instruction, 1, builder->cycle_count);
  while (builder->cycle_count < cycle) {
    IREE_RETURN_IF_ERROR(
        loom_aie2_reserve_cycles(builder, builder->cycle_count + 1));
    loom_aie2_append_idle_cycle(builder, 2);
  }
  IREE_RETURN_IF_ERROR(
      loom_aie2_reserve_cycles(builder, builder->cycle_count + 1));
  IREE_RETURN_IF_ERROR(
      loom_low_physical_issue_commit(&builder->issue, &instruction, 1, cycle));
  const loom_aie2_bundle_format_id_t format =
      loom_aie2_encoding_extend_bundle_format(
          LOOM_AIE2_BUNDLE_FORMAT_ID_INVALID, encoded_slot.slot);
  if (format == LOOM_AIE2_BUNDLE_FORMAT_ID_INVALID) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "AIE2 single-slot bundle format is unavailable");
  }
  loom_aie2_bundle_format_info_t format_info;
  const bool found =
      loom_aie2_encoding_query_bundle_format_info(format, &format_info);
  if (!found || (format_info.bit_count % 8) != 0) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "AIE2 bundle format has non-byte width");
  }
  const uint32_t cycle_index = builder->cycle_count++;
  loom_aie2_emit_cycle_t* cycle_row = &builder->cycles[cycle_index];
  memset(cycle_row, 0, sizeof(*cycle_row));
  cycle_row->format = format;
  cycle_row->slot_count = 1;
  cycle_row->slots[0] = encoded_slot;
  cycle_row->byte_length = (uint8_t)(format_info.bit_count / 8);
  cycle_row->byte_offset = builder->byte_length;
  cycle_row->block_index = 0;
  cycle_row->logical_issue_cycle = logical_issue_cycle;
  builder->byte_length += cycle_row->byte_length;
  builder->last_native_cycle = cycle;
  if (out_cycle_index) {
    *out_cycle_index = cycle_index;
  }
  (void)descriptor;
  return iree_ok_status();
}

static void loom_aie2_reserve_control_delay(loom_aie2_leaf_builder_t* builder,
                                            uint32_t descriptor_ordinal) {
  const loom_low_descriptor_t* descriptor =
      &builder->descriptors->descriptors[descriptor_ordinal];
  loom_aie2_instruction_info_t info;
  const bool found =
      loom_aie2_encoding_query_instruction_info(descriptor->encoding_id, &info);
  IREE_ASSERT(found);
  for (uint8_t i = 0; i < info.delay_slot_count; ++i) {
    loom_aie2_append_idle_cycle(builder, 2);
  }
}

static iree_status_t loom_aie2_build_frame(
    loom_module_t* module, loom_op_t* function_op,
    const loom_aie2_leaf_compile_options_t* options,
    const loom_low_allocation_reserved_range_t* reserved_ranges,
    iree_host_size_t reserved_range_count, loom_aie2_stack_layout_t* layout,
    iree_arena_allocator_t* scratch, loom_low_emission_frame_t* out_frame,
    bool* out_accepted) {
  const loom_low_emission_frame_options_t frame_options = {
      .descriptor_registry = options->descriptor_registry,
      .function_target_facts = options->function_target_facts,
      .allocation_fixed_values = options->allocation_fixed_values,
      .allocation_fixed_value_count = options->allocation_fixed_value_count,
      .allocation_entry_locations = options->allocation_entry_locations,
      .allocation_entry_location_count =
          options->allocation_entry_location_count,
      .allocation_exit_locations = options->allocation_exit_locations,
      .allocation_exit_location_count = options->allocation_exit_location_count,
      .call_contracts = options->call_contracts,
      .allocation_reserved_ranges = reserved_ranges,
      .allocation_reserved_range_count = reserved_range_count,
      .allocation_diagnostic_flags = options->allocation_diagnostic_flags,
      .memory_accesses = options->memory_accesses,
      .loop_execution = options->loop_execution,
      .schedule_structural_models = loom_aie2_low_structural_schedule_models(),
      .schedule_strategy = LOOM_LOW_SCHEDULE_STRATEGY_RESOURCE_STALL,
      .schedule_flags = LOOM_LOW_SCHEDULE_FLAG_RETAIN_DEPENDENCY_INDEX,
      .emitter = options->diagnostic_emitter,
  };
  const loom_low_emission_frame_spill_free_options_t spill_free_options = {
      .schedule_policy = LOOM_LOW_SPILL_SCHEDULE_COMPARE_TRAFFIC,
      .materialization_options =
          {
              .has_supported_storage_spaces = true,
              .supported_storage_spaces = LOOM_LOW_STORAGE_SPACE_SET_STACK,
              .plan_traffic = loom_aie2_spill_plan,
              .plan_traffic_user_data = layout,
              .emitter = options->diagnostic_emitter,
          },
  };
  return loom_low_emission_frame_build_spill_free(
      module, function_op, &frame_options, &spill_free_options, scratch,
      out_frame, out_accepted);
}

static iree_status_t loom_aie2_emit_copy_move(loom_aie2_leaf_builder_t* builder,
                                              const loom_low_move_t* move,
                                              uint32_t logical_issue_cycle) {
  if (move->kind != LOOM_LOW_MOVE_KIND_COPY &&
      move->kind != LOOM_LOW_MOVE_KIND_BORROW) {
    return loom_aie2_leaf_bad(builder, NULL,
                              IREE_SV("copy-only physical allocation moves"));
  }
  if (move->destination.location_kind !=
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER ||
      move->source.location_kind !=
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER) {
    return loom_aie2_leaf_bad(builder, NULL,
                              IREE_SV("register-only allocation moves"));
  }
  const uint16_t destination_register = (uint16_t)move->destination.location;
  const uint16_t source_register = (uint16_t)move->source.location;
  const uint32_t ordinal = loom_aie2_find_move_descriptor(
      builder->descriptors, destination_register, source_register);
  if (ordinal == LOOM_LOW_DESCRIPTOR_ORDINAL_NONE) {
    return loom_aie2_leaf_bad(
        builder, NULL,
        IREE_SV("a native AIE2 register copy for the allocation move"));
  }
  const loom_low_descriptor_t* descriptor =
      &builder->descriptors->descriptors[ordinal];
  loom_low_allocation_assignment_t destination = {
      .descriptor_reg_class_id = move->destination.descriptor_reg_class_id,
      .unit_count = 1,
      .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      .location_base = destination_register,
      .location_count = 1,
  };
  loom_low_allocation_assignment_t source = {
      .descriptor_reg_class_id = move->source.descriptor_reg_class_id,
      .unit_count = 1,
      .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      .location_base = source_register,
      .location_count = 1,
  };
  const loom_low_allocation_assignment_t* assignments[2] = {&destination,
                                                            &source};
  uint16_t registers[2];
  for (uint16_t i = 0; i < descriptor->operand_count; ++i) {
    const loom_low_operand_t* operand =
        loom_low_descriptor_operand(builder->descriptors, descriptor, i);
    if (operand->role == LOOM_LOW_OPERAND_ROLE_RESULT) {
      assignments[i] = &destination;
      registers[i] = destination_register;
    } else {
      assignments[i] = &source;
      registers[i] = source_register;
    }
  }
  const loom_aie2_encoded_slot_t slot = loom_aie2_descriptor_encode(
      builder->descriptors, ordinal, assignments, NULL);
  return loom_aie2_emit_instruction_slot(builder, ordinal, slot, registers,
                                         LOOM_AIE2_EMIT_PACKET_NONE,
                                         logical_issue_cycle, NULL);
}

static iree_status_t loom_aie2_emit_move_range(
    loom_aie2_leaf_builder_t* builder, loom_low_move_range_t moves,
    uint32_t logical_issue_cycle, uint32_t* out_last_cycle) {
  if (out_last_cycle) {
    *out_last_cycle = 0;
  }
  for (iree_host_size_t i = 0; i < moves.count; ++i) {
    const loom_low_move_t* move =
        &builder->frame->allocation.moves[moves.start + i];
    IREE_RETURN_IF_ERROR(
        loom_aie2_emit_copy_move(builder, move, logical_issue_cycle));
    if (builder->rejected) {
      return iree_ok_status();
    }
    if (out_last_cycle) {
      *out_last_cycle = builder->last_native_cycle;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_aie2_encode_descriptor_packet(
    loom_aie2_leaf_builder_t* builder, const loom_low_packet_view_t* packet,
    loom_aie2_encoded_slot_t* out_slot,
    const loom_low_allocation_assignment_t** assignments, uint16_t* registers,
    int64_t* immediates) {
  const loom_low_descriptor_set_t* set = builder->descriptors;
  const loom_low_descriptor_t* descriptor = packet->descriptor;
  loom_low_allocation_assignment_t implicit_storage[16];
  IREE_ASSERT_LE(descriptor->operand_count, IREE_ARRAYSIZE(implicit_storage));
  const loom_low_descriptor_layout_t* layout =
      loom_low_descriptor_layout(set, descriptor);
  for (uint16_t i = 0; i < descriptor->operand_count; ++i) {
    const loom_low_operand_t* operand =
        loom_low_descriptor_operand(set, descriptor, i);
    const loom_low_allocation_assignment_t* assignment = NULL;
    const uint16_t reg = loom_aie2_descriptor_register(
        builder, packet, descriptor, i, &assignment,
        i < IREE_ARRAYSIZE(implicit_storage) ? &implicit_storage[i] : NULL);
    registers[i] = reg;
    assignments[i] = operand->encoding_field_id != 0 ? assignment : NULL;
  }
  for (uint16_t i = 0; i < layout->immediate_count; ++i) {
    immediates[i] = loom_low_packet_immediate_i64(
        packet, &set->immediates[layout->immediate_start + i]);
  }
  *out_slot = loom_aie2_descriptor_encode(builder->descriptors,
                                          packet->descriptor_ordinal,
                                          assignments, immediates);
  return iree_ok_status();
}

static iree_status_t loom_aie2_emit_descriptor_packet(
    loom_aie2_leaf_builder_t* builder, const loom_low_packet_view_t* packet,
    uint32_t block_index) {
  const loom_low_descriptor_set_t* set = builder->descriptors;
  const loom_low_descriptor_t* descriptor = packet->descriptor;
  const uint16_t max_operands = set->maximum_descriptor_operand_count;
  const loom_low_allocation_assignment_t** assignments =
      (const loom_low_allocation_assignment_t**)iree_alloca(
          max_operands * sizeof(*assignments));
  uint16_t* registers =
      (uint16_t*)iree_alloca(max_operands * sizeof(*registers));
  const loom_low_descriptor_layout_t* layout =
      loom_low_descriptor_layout(set, descriptor);
  int64_t* immediates =
      layout->immediate_count
          ? (int64_t*)iree_alloca(layout->immediate_count * sizeof(*immediates))
          : NULL;
  loom_aie2_encoded_slot_t slot;
  IREE_RETURN_IF_ERROR(loom_aie2_encode_descriptor_packet(
      builder, packet, &slot, assignments, registers, immediates));
  uint32_t cycle_index = 0;
  IREE_RETURN_IF_ERROR(loom_aie2_emit_instruction_slot(
      builder, packet->descriptor_ordinal, slot, registers,
      packet->packet_index, packet->node->issue_cycle, &cycle_index));
  if (builder->cycle_count > 0) {
    builder->cycles[cycle_index].block_index = block_index;
  }
  loom_low_physical_issue_commit_source(&builder->issue,
                                        (uint32_t)packet->packet_index,
                                        builder->last_native_cycle);
  return iree_ok_status();
}

static iree_status_t loom_aie2_emit_link_slot(loom_aie2_leaf_builder_t* builder,
                                              iree_string_view_t key,
                                              int64_t offset,
                                              uint32_t block_index) {
  const loom_low_descriptor_set_t* set = builder->descriptors;
  const uint32_t ordinal = loom_low_descriptor_set_lookup_descriptor(set, key);
  if (ordinal == LOOM_LOW_DESCRIPTOR_ORDINAL_NONE) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "missing AIE2 link spill descriptor");
  }
  const loom_low_descriptor_t* descriptor = &set->descriptors[ordinal];
  IREE_ASSERT_LE(descriptor->operand_count, 4);
  const loom_low_allocation_assignment_t* assignments[4] = {NULL};
  loom_low_allocation_assignment_t storage[4] = {0};
  uint16_t registers[4] = {0};
  for (uint16_t i = 0; i < descriptor->operand_count; ++i) {
    const loom_low_operand_t* operand =
        loom_low_descriptor_operand(set, descriptor, i);
    registers[i] = loom_aie2_first_candidate_register(set, operand);
    if (operand->encoding_field_id != 0) {
      storage[i] = (loom_low_allocation_assignment_t){
          .descriptor_reg_class_id =
              set->reg_class_alts[operand->reg_class_alt_start].reg_class_id,
          .unit_count = 1,
          .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
          .location_base = registers[i],
          .location_count = 1,
      };
      assignments[i] = &storage[i];
    }
  }
  const int64_t immediates[] = {offset};
  const loom_aie2_encoded_slot_t slot =
      loom_aie2_descriptor_encode(set, ordinal, assignments, immediates);
  uint32_t cycle_index = 0;
  IREE_RETURN_IF_ERROR(loom_aie2_emit_instruction_slot(
      builder, ordinal, slot, registers, LOOM_AIE2_EMIT_PACKET_NONE, 0,
      &cycle_index));
  if (builder->cycle_count > 0) {
    builder->cycles[cycle_index].block_index = block_index;
  }
  return iree_ok_status();
}

static iree_status_t loom_aie2_emit_envelope_sequence(
    loom_aie2_leaf_builder_t* builder,
    const loom_aie2_function_envelope_sequence_t* sequence,
    uint32_t block_index) {
  for (uint8_t i = 0; i < sequence->count; ++i) {
    const loom_aie2_envelope_instruction_t* instruction =
        &sequence->instructions[i];
    const loom_low_descriptor_t* descriptor =
        &builder->descriptors->descriptors[instruction->descriptor_ordinal];
    uint16_t registers[4] = {0};
    IREE_ASSERT_LE(descriptor->operand_count, 4);
    for (uint16_t j = 0; j < descriptor->operand_count; ++j) {
      const loom_low_operand_t* operand =
          loom_low_descriptor_operand(builder->descriptors, descriptor, j);
      registers[j] =
          loom_aie2_first_candidate_register(builder->descriptors, operand);
    }
    uint32_t cycle_index = 0;
    IREE_RETURN_IF_ERROR(loom_aie2_emit_instruction_slot(
        builder, instruction->descriptor_ordinal, instruction->encoded_slot,
        registers, LOOM_AIE2_EMIT_PACKET_NONE, 0, &cycle_index));
    if (builder->cycle_count > 0) {
      builder->cycles[cycle_index].block_index = block_index;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_aie2_emit_terminator(
    loom_aie2_leaf_builder_t* builder, uint32_t descriptor_ordinal,
    uint32_t block_index) {
  const loom_low_descriptor_t* descriptor =
      &builder->descriptors->descriptors[descriptor_ordinal];
  uint16_t registers[4] = {0};
  IREE_ASSERT_LE(descriptor->operand_count, 4);
  for (uint16_t i = 0; i < descriptor->operand_count; ++i) {
    const loom_low_operand_t* operand =
        loom_low_descriptor_operand(builder->descriptors, descriptor, i);
    registers[i] =
        loom_aie2_first_candidate_register(builder->descriptors, operand);
  }
  const loom_aie2_encoded_slot_t slot = loom_aie2_descriptor_encode(
      builder->descriptors, descriptor_ordinal, NULL, NULL);
  uint32_t cycle_index = 0;
  IREE_RETURN_IF_ERROR(loom_aie2_emit_instruction_slot(
      builder, descriptor_ordinal, slot, registers, LOOM_AIE2_EMIT_PACKET_NONE,
      0, &cycle_index));
  builder->cycles[cycle_index].block_index = block_index;
  loom_aie2_reserve_control_delay(builder, descriptor_ordinal);
  return iree_ok_status();
}

static iree_status_t loom_aie2_encode_branch(loom_aie2_leaf_builder_t* builder,
                                             uint32_t descriptor_ordinal,
                                             uint16_t condition_register,
                                             int64_t target_address,
                                             loom_aie2_encoded_slot_t* out_slot,
                                             uint16_t* out_registers) {
  const loom_low_descriptor_set_t* set = builder->descriptors;
  const loom_low_descriptor_t* descriptor =
      &set->descriptors[descriptor_ordinal];
  const loom_low_descriptor_layout_t* layout =
      loom_low_descriptor_layout(set, descriptor);
  loom_low_allocation_assignment_t condition_assignment = {
      .descriptor_reg_class_id = AIE2_CORE_REG_CLASS_ID_ER,
      .unit_count = 1,
      .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      .location_base = condition_register,
      .location_count = 1,
  };
  const loom_low_allocation_assignment_t* assignments[4] = {NULL};
  for (uint16_t i = 0; i < descriptor->operand_count; ++i) {
    const loom_low_operand_t* operand =
        loom_low_descriptor_operand(set, descriptor, i);
    if (operand->encoding_field_id != 0) {
      assignments[i] = &condition_assignment;
      out_registers[i] = condition_register;
    } else {
      out_registers[i] = loom_aie2_first_candidate_register(set, operand);
    }
  }
  const int64_t immediates[] = {target_address};
  IREE_ASSERT_EQ(layout->immediate_count, 1u);
  *out_slot = loom_aie2_descriptor_encode(set, descriptor_ordinal, assignments,
                                          immediates);
  return iree_ok_status();
}

static iree_status_t loom_aie2_emit_branch(loom_aie2_leaf_builder_t* builder,
                                           uint32_t descriptor_ordinal,
                                           uint16_t condition_register,
                                           uint32_t target_block_index,
                                           uint32_t block_index,
                                           uint32_t logical_issue_cycle) {
  loom_aie2_encoded_slot_t slot;
  uint16_t registers[4] = {0};
  IREE_RETURN_IF_ERROR(loom_aie2_encode_branch(
      builder, descriptor_ordinal, condition_register, 0, &slot, registers));
  uint32_t cycle_index = 0;
  IREE_RETURN_IF_ERROR(loom_aie2_emit_instruction_slot(
      builder, descriptor_ordinal, slot, registers, LOOM_AIE2_EMIT_PACKET_NONE,
      logical_issue_cycle, &cycle_index));
  builder->cycles[cycle_index].block_index = block_index;
  if (builder->branch_count == builder->branch_capacity) {
    const iree_host_size_t new_capacity =
        iree_max(builder->branch_count + 1, 8u);
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        builder->scratch, builder->branch_count, new_capacity,
        sizeof(*builder->branches), &builder->branch_capacity,
        (void**)&builder->branches));
  }
  builder->branches[builder->branch_count++] = (loom_aie2_pending_branch_t){
      .cycle_index = cycle_index,
      .slot_id = slot.slot,
      .descriptor_ordinal = descriptor_ordinal,
      .condition_register = condition_register,
      .target_block_index = target_block_index,
  };
  loom_aie2_reserve_control_delay(builder, descriptor_ordinal);
  return iree_ok_status();
}

static iree_status_t loom_aie2_emit_call(loom_aie2_leaf_builder_t* builder,
                                         const loom_low_packet_view_t* packet,
                                         uint32_t block_index) {
  const loom_low_allocation_call_moves_t* moves =
      loom_low_allocation_find_call_moves_by_source_ordinal(
          &builder->frame->allocation, packet->node_index);
  uint32_t last_move_cycle = 0;
  if (moves != NULL) {
    IREE_RETURN_IF_ERROR(
        loom_aie2_emit_move_range(builder, moves->arguments.moves,
                                  packet->node->issue_cycle, &last_move_cycle));
    if (builder->rejected) {
      return iree_ok_status();
    }
  }
  const uint32_t ordinal = AIE2_CORE_DESCRIPTOR_REF_JL;
  const loom_low_descriptor_t* descriptor =
      &builder->descriptors->descriptors[ordinal];
  uint16_t registers[4] = {0};
  IREE_ASSERT_LE(descriptor->operand_count, 4);
  for (uint16_t i = 0; i < descriptor->operand_count; ++i) {
    const loom_low_operand_t* operand =
        loom_low_descriptor_operand(builder->descriptors, descriptor, i);
    registers[i] =
        loom_aie2_first_candidate_register(builder->descriptors, operand);
  }
  const int64_t immediate[] = {0};
  const loom_aie2_encoded_slot_t slot = loom_aie2_descriptor_encode(
      builder->descriptors, ordinal, NULL, immediate);
  uint32_t call_cycle_index = 0;
  IREE_RETURN_IF_ERROR(loom_aie2_emit_instruction_slot(
      builder, ordinal, slot, registers, LOOM_AIE2_EMIT_PACKET_NONE,
      packet->node->issue_cycle, &call_cycle_index));
  builder->cycles[call_cycle_index].block_index = block_index;
  loom_aie2_reserve_control_delay(builder, ordinal);
  if (builder->call_count == builder->call_capacity) {
    const iree_host_size_t new_capacity = iree_max(builder->call_count + 1, 4u);
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        builder->scratch, builder->call_count, new_capacity,
        sizeof(*builder->calls), &builder->call_capacity,
        (void**)&builder->calls));
  }
  const iree_string_view_t callee_name = loom_low_diagnostic_symbol_name(
      builder->frame->module, loom_low_func_call_callee(packet->node->op));
  char* name_copy = NULL;
  if (!iree_string_view_is_empty(callee_name)) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate(builder->arena, callee_name.size,
                                             (void**)&name_copy));
    memcpy(name_copy, callee_name.data, callee_name.size);
  }
  builder->calls[builder->call_count++] = (loom_aie2_pending_call_t){
      .cycle_index = call_cycle_index,
      .target_name = iree_make_string_view(name_copy, callee_name.size),
  };
  if (moves != NULL) {
    IREE_RETURN_IF_ERROR(
        loom_aie2_emit_move_range(builder, moves->results.moves,
                                  packet->node->issue_cycle, &last_move_cycle));
  }
  loom_low_physical_issue_commit_completed_source(
      &builder->issue, (uint32_t)packet->packet_index,
      last_move_cycle ? last_move_cycle : builder->last_native_cycle);
  return iree_ok_status();
}

static iree_status_t loom_aie2_emit_packet(loom_aie2_leaf_builder_t* builder,
                                           const loom_low_packet_view_t* packet,
                                           uint32_t block_index) {
  if (loom_low_packet_is_compile_time_only(packet)) {
    loom_low_physical_issue_commit_source(&builder->issue,
                                          (uint32_t)packet->packet_index, 0);
    return iree_ok_status();
  }
  if (packet->descriptor != NULL) {
    return loom_aie2_emit_descriptor_packet(builder, packet, block_index);
  }
  const loom_aie2_core_structure_kind_t kind =
      loom_aie2_core_structure_classify(packet->node->op);
  if (kind == LOOM_AIE2_CORE_STRUCTURE_DECLARATION) {
    loom_low_physical_issue_commit_source(&builder->issue,
                                          (uint32_t)packet->packet_index, 0);
    return iree_ok_status();
  }
  if (kind == LOOM_AIE2_CORE_STRUCTURE_STORAGE_ADDRESS) {
    return loom_aie2_leaf_bad(
        builder, packet->node->op,
        IREE_SV("native materialization of low.storage_address"));
  }
  if (kind == LOOM_AIE2_CORE_STRUCTURE_REGISTER_MOVE) {
    const loom_low_allocation_packet_move_group_t* group =
        loom_low_allocation_find_packet_move_group_by_source_ordinal(
            &builder->frame->allocation, packet->node_index);
    uint32_t last_cycle = 0;
    if (group != NULL) {
      IREE_RETURN_IF_ERROR(
          loom_aie2_emit_move_range(builder, group->move_group.moves,
                                    packet->node->issue_cycle, &last_cycle));
      if (builder->rejected) {
        return iree_ok_status();
      }
    }
    loom_low_physical_issue_commit_source(
        &builder->issue, (uint32_t)packet->packet_index, last_cycle);
    return iree_ok_status();
  }
  if (kind == LOOM_AIE2_CORE_STRUCTURE_CALL) {
    return loom_aie2_emit_call(builder, packet, block_index);
  }
  return loom_aie2_leaf_bad(
      builder, packet->node->op,
      IREE_SV("a supported leaf instruction or structural declaration"));
}

static const loom_aie_branches_t* loom_aie2_previous_branches(
    const loom_aie_branches_t* branches_by_block, uint32_t block_index) {
  return block_index > 0 ? &branches_by_block[block_index - 1] : NULL;
}

static iree_status_t loom_aie2_emit_block(
    loom_aie2_leaf_builder_t* builder, uint32_t block_index,
    loom_aie_branches_t* branches_by_block) {
  const loom_low_schedule_table_t* schedule = &builder->frame->schedule;
  const loom_low_schedule_block_t* block = &schedule->blocks[block_index];
  if (block->scheduled_node_count == 0) {
    return loom_aie2_leaf_bad(builder, NULL,
                              IREE_SV("a non-empty scheduled core block"));
  }
  const uint32_t last_ordinal = block->scheduled_node_count - 1;
  for (uint32_t ordinal = 0; ordinal < last_ordinal; ++ordinal) {
    const loom_low_packet_view_t packet =
        loom_low_packet_at_block_ordinal(schedule, block_index, ordinal);
    const loom_op_t* op = packet.node->op;
    if (loom_low_return_isa(op) || loom_low_cond_br_isa(op) ||
        loom_low_br_isa(op) || loom_low_unreachable_isa(op)) {
      return loom_aie2_leaf_bad(
          builder, op,
          IREE_SV("block terminators at the end of their source block"));
    }
    IREE_RETURN_IF_ERROR(loom_aie2_emit_packet(builder, &packet, block_index));
    if (builder->rejected) {
      return iree_ok_status();
    }
  }
  const loom_low_packet_view_t terminator =
      loom_low_packet_at_block_ordinal(schedule, block_index, last_ordinal);
  const loom_op_t* terminator_op = terminator.node->op;
  if (loom_low_return_isa(terminator_op)) {
    const loom_low_allocation_exit_moves_t* exit_moves =
        loom_low_allocation_find_exit_moves_by_source_ordinal(
            &builder->frame->allocation, terminator.node_index);
    uint32_t last_cycle = 0;
    if (exit_moves != NULL) {
      IREE_RETURN_IF_ERROR(
          loom_aie2_emit_move_range(builder, exit_moves->results.moves,
                                    terminator.node->issue_cycle, &last_cycle));
      if (builder->rejected) {
        return iree_ok_status();
      }
    }
    loom_low_physical_issue_commit_source(
        &builder->issue, (uint32_t)terminator.packet_index, last_cycle);
    if (builder->saves_link_register) {
      IREE_RETURN_IF_ERROR(loom_aie2_emit_link_slot(
          builder, IREE_SV("amd.xdna.aie2.stack.load.link"),
          builder->link_save_offset, block_index));
    }
    if (builder->envelope != NULL) {
      IREE_RETURN_IF_ERROR(loom_aie2_emit_envelope_sequence(
          builder, &builder->envelope->exit, block_index));
    }
    const uint32_t descriptor_ordinal = builder->is_entry
                                            ? AIE2_CORE_DESCRIPTOR_REF_DONE
                                            : AIE2_CORE_DESCRIPTOR_REF_RET;
    return loom_aie2_emit_terminator(builder, descriptor_ordinal, block_index);
  }
  if (loom_low_br_isa(terminator_op) || loom_low_cond_br_isa(terminator_op)) {
    const loom_low_allocation_edge_copy_group_t* edge_copy_group =
        loom_low_allocation_find_edge_copy_group_by_source_ordinal(
            &builder->frame->allocation, terminator.node_index);
    uint32_t last_move_cycle = 0;
    if (edge_copy_group != NULL) {
      IREE_RETURN_IF_ERROR(loom_aie2_emit_move_range(
          builder, edge_copy_group->move_group.moves,
          terminator.node->issue_cycle, &last_move_cycle));
      if (builder->rejected) {
        return iree_ok_status();
      }
    }
    loom_low_physical_issue_commit_source(
        &builder->issue, (uint32_t)terminator.packet_index, last_move_cycle);
    const loom_aie_branch_forms_t forms = {
        .direct = AIE2_CORE_DESCRIPTOR_REF_J_JUMP_IMM,
        .zero = AIE2_CORE_DESCRIPTOR_REF_JZ,
        .nonzero = AIE2_CORE_DESCRIPTOR_REF_JNZ,
        .eqz = (uint16_t)LOOM_LOW_DESCRIPTOR_ORDINAL_NONE,
        .nez = (uint16_t)LOOM_LOW_DESCRIPTOR_ORDINAL_NONE,
    };
    loom_aie_branches_t branches = loom_aie_select_branches(
        forms, schedule, &terminator,
        loom_aie2_previous_branches(branches_by_block, block_index));
    branches_by_block[block_index] = branches;
    uint16_t condition_register = UINT16_MAX;
    if (branches.count != 0) {
      const loom_low_descriptor_t* branch_descriptor =
          &builder->descriptors
               ->descriptors[branches.values[0].descriptor_ordinal];
      if (branch_descriptor->operand_count != 0) {
        const loom_low_allocation_assignment_t* condition =
            loom_low_allocation_assignment_for_value_ordinal(
                &builder->frame->allocation, branches.condition_value_ordinal,
                NULL);
        if (condition == NULL ||
            condition->location_kind !=
                LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER ||
            condition->unit_count != 1) {
          return loom_aie2_leaf_bad(
              builder, terminator_op,
              IREE_SV("an allocated scalar condition for the core branch"));
        }
        condition_register = (uint16_t)condition->location_base;
      }
    }
    for (uint8_t i = 0; i < branches.count; ++i) {
      const loom_aie_branch_t* branch = &branches.values[i];
      IREE_RETURN_IF_ERROR(
          loom_aie2_emit_branch(builder, branch->descriptor_ordinal,
                                condition_register, branch->target_block_index,
                                block_index, terminator.node->issue_cycle));
    }
    return iree_ok_status();
  }
  return loom_aie2_leaf_bad(
      builder, terminator_op,
      IREE_SV("a return, direct branch, or conditional branch terminator"));
}

static iree_status_t loom_aie2_finalize_branches(
    loom_aie2_leaf_builder_t* builder, const uint32_t* block_byte_offsets,
    loom_aie2_leaf_branch_fixup_t* out_fixups) {
  for (iree_host_size_t i = 0; i < builder->branch_count; ++i) {
    const loom_aie2_pending_branch_t* pending = &builder->branches[i];
    const uint32_t target_address =
        block_byte_offsets[pending->target_block_index];
    loom_aie2_encoded_slot_t slot;
    uint16_t registers[4] = {0};
    IREE_RETURN_IF_ERROR(loom_aie2_encode_branch(
        builder, pending->descriptor_ordinal, pending->condition_register,
        target_address, &slot, registers));
    loom_aie2_emit_cycle_t* cycle = &builder->cycles[pending->cycle_index];
    bool patched = false;
    for (uint8_t j = 0; j < cycle->slot_count; ++j) {
      if (cycle->slots[j].slot == pending->slot_id) {
        cycle->slots[j] = slot;
        patched = true;
        break;
      }
    }
    if (!patched) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "AIE2 branch slot was not retained");
    }
    out_fixups[i] = (loom_aie2_leaf_branch_fixup_t){
        .byte_offset = cycle->byte_offset,
        .target_byte_offset = target_address,
    };
  }
  return iree_ok_status();
}

static iree_status_t loom_aie2_serialize_code(
    loom_aie2_leaf_builder_t* builder, uint8_t** out_code,
    iree_host_size_t* out_code_length) {
  uint8_t* code = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(builder->arena, builder->byte_length, (void**)&code));
  iree_host_size_t offset = 0;
  for (uint32_t i = 0; i < builder->cycle_count; ++i) {
    const loom_aie2_emit_cycle_t* cycle = &builder->cycles[i];
    uint64_t slot_values[LOOM_AIE2_SLOT_COUNT + 1] = {0};
    for (uint8_t j = 0; j < cycle->slot_count; ++j) {
      const uint8_t slot_id = (uint8_t)cycle->slots[j].slot;
      IREE_ASSERT_LT(slot_id, IREE_ARRAYSIZE(slot_values));
      slot_values[slot_id] = cycle->slots[j].value;
    }
    loom_aie2_encoding_packet_t packet;
    loom_aie2_encoding_pack_verified_bundle(cycle->format, slot_values,
                                            &packet);
    if (packet.data_length != cycle->byte_length ||
        offset + packet.data_length > builder->byte_length) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "AIE2 packed bundle differs from planned width");
    }
    memcpy(code + offset, packet.data, packet.data_length);
    offset += packet.data_length;
  }
  *out_code = code;
  *out_code_length = builder->byte_length;
  return iree_ok_status();
}

iree_status_t loom_aie2_leaf_compile(
    loom_module_t* module, loom_op_t* function_op,
    const loom_aie2_leaf_compile_options_t* options,
    iree_arena_allocator_t* arena, bool* out_compiled,
    loom_aie2_leaf_contribution_t* out_contribution) {
  *out_compiled = false;
  *out_contribution = (loom_aie2_leaf_contribution_t){0};
  iree_arena_allocator_t scratch_arena;
  iree_arena_initialize(arena->block_pool, &scratch_arena);
  iree_arena_allocator_t stack_arena;
  iree_arena_initialize(arena->block_pool, &stack_arena);
  loom_aie2_stack_layout_t stack_layout = {.arena = &stack_arena};
  const loom_low_allocation_reserved_range_t* reserved_ranges =
      options->allocation_reserved_ranges;
  iree_host_size_t reserved_range_count =
      options->allocation_reserved_range_count;
  if (reserved_ranges == NULL && reserved_range_count == 0) {
    reserved_range_count = loom_aie2_call_abi_reserved_ranges(&reserved_ranges);
  }
  loom_low_emission_frame_t frame = {0};
  bool frame_accepted = false;
  iree_status_t status = loom_aie2_build_frame(
      module, function_op, options, reserved_ranges, reserved_range_count,
      &stack_layout, &scratch_arena, &frame, &frame_accepted);
  loom_aie2_stack_frame_t stack = {0};
  bool stack_accepted = false;
  bool saves_link_register = false;
  uint64_t link_save_depth = 0;
  if (iree_status_is_ok(status) && frame_accepted && !options->is_entry &&
      frame.schedule.call_node_count != 0) {
    link_save_depth = stack_layout.byte_length + 4;
    stack_layout.byte_length = link_save_depth;
    stack_layout.minimum_alignment =
        iree_max(stack_layout.minimum_alignment, (uint64_t)4);
    saves_link_register = true;
  }
  if (iree_status_is_ok(status) && frame_accepted) {
    status = loom_aie2_stack_frame_build(
        module, function_op, &frame.schedule.requirements.storage_layout,
        &stack_layout, options->callee_stack_byte_length, options->is_helper,
        options->diagnostic_emitter, &stack_accepted, &stack);
  }
  if (iree_status_is_ok(status) && stack_accepted &&
      frame.schedule.call_node_count != 0) {
    if (options->call_contracts.query == NULL) {
      loom_aie2_leaf_builder_t reject_builder = {
          .emitter = options->diagnostic_emitter};
      status = loom_aie2_leaf_bad(
          &reject_builder,
          frame.schedule.nodes[frame.schedule.call_node_indices[0]].op,
          IREE_SV("a direct-call ABI contract for every core call"));
      stack_accepted = false;
    }
  }
  loom_aie2_leaf_builder_t builder = {
      .frame = &frame,
      .descriptors = frame.target.descriptor_set,
      .schedule_model = frame.target.schedule_model,
      .emitter = options->diagnostic_emitter,
      .arena = arena,
      .scratch = &scratch_arena,
      .cycle_capacity = 0,
      .is_entry = options->is_entry,
      .saves_link_register = saves_link_register,
      .link_save_offset = -(int64_t)link_save_depth,
  };
  if (iree_status_is_ok(status) && stack_accepted) {
    status = loom_low_physical_issue_initialize(&frame.schedule, &scratch_arena,
                                                &builder.issue);
  }
  uint32_t* block_byte_offsets = NULL;
  loom_aie_branches_t* branches_by_block = NULL;
  const iree_host_size_t block_count = frame.schedule.block_count;
  if (iree_status_is_ok(status) && stack_accepted && block_count != 0) {
    status = iree_arena_allocate_array(&scratch_arena, block_count,
                                       sizeof(*block_byte_offsets),
                                       (void**)&block_byte_offsets);
    if (iree_status_is_ok(status)) {
      status = iree_arena_allocate_array(&scratch_arena, block_count,
                                         sizeof(*branches_by_block),
                                         (void**)&branches_by_block);
    }
    if (iree_status_is_ok(status)) {
      memset(branches_by_block, 0, block_count * sizeof(*branches_by_block));
    }
  }
  loom_aie2_function_envelope_t envelope = {0};
  if (iree_status_is_ok(status) && stack_accepted) {
    loom_aie2_function_envelope_build(builder.descriptors, stack.byte_length,
                                      &envelope);
    builder.envelope = &envelope;
    status = loom_aie2_emit_envelope_sequence(&builder, &envelope.entry, 0);
    if (iree_status_is_ok(status) && builder.saves_link_register) {
      status = loom_aie2_emit_link_slot(
          &builder, IREE_SV("amd.xdna.aie2.stack.store.link"),
          builder.link_save_offset, 0);
    }
  }
  if (iree_status_is_ok(status) && stack_accepted && !builder.rejected) {
    status = loom_aie2_emit_move_range(
        &builder, frame.allocation.entry_moves.moves, 0, NULL);
  }
  for (uint32_t block_index = 0; iree_status_is_ok(status) && stack_accepted &&
                                 !builder.rejected && block_index < block_count;
       ++block_index) {
    if (block_index != 0) {
      loom_aie2_align_block(&builder);
    }
    block_byte_offsets[block_index] = builder.byte_length;
    status = loom_aie2_emit_block(&builder, block_index, branches_by_block);
    if (iree_status_is_ok(status) && !builder.rejected &&
        block_index + 1 < block_count) {
      const uint64_t quiescent =
          loom_low_physical_issue_quiescent_cycle(&builder.issue);
      while (builder.cycle_count < quiescent) {
        loom_aie2_reserve_cycles(&builder, builder.cycle_count + 1);
        loom_aie2_append_idle_cycle(&builder, 2);
      }
      loom_low_physical_issue_reset_execution_state(&builder.issue);
    }
  }
  loom_aie2_leaf_branch_fixup_t* branch_fixups = NULL;
  if (iree_status_is_ok(status) && stack_accepted && !builder.rejected &&
      builder.branch_count != 0) {
    status = iree_arena_allocate_array(arena, builder.branch_count,
                                       sizeof(*branch_fixups),
                                       (void**)&branch_fixups);
    if (iree_status_is_ok(status)) {
      status = loom_aie2_finalize_branches(&builder, block_byte_offsets,
                                           branch_fixups);
    }
  }
  loom_aie2_leaf_call_fixup_t* call_fixups = NULL;
  if (iree_status_is_ok(status) && stack_accepted && !builder.rejected &&
      builder.call_count != 0) {
    status = iree_arena_allocate_array(
        arena, builder.call_count, sizeof(*call_fixups), (void**)&call_fixups);
    for (iree_host_size_t i = 0;
         iree_status_is_ok(status) && i < builder.call_count; ++i) {
      const loom_aie2_pending_call_t* pending = &builder.calls[i];
      call_fixups[i] = (loom_aie2_leaf_call_fixup_t){
          .byte_offset = builder.cycles[pending->cycle_index].byte_offset,
          .target_name = pending->target_name,
      };
    }
  }
  uint8_t* code = NULL;
  iree_host_size_t code_length = 0;
  if (iree_status_is_ok(status) && stack_accepted && !builder.rejected) {
    if (builder.byte_length > LOOM_AIE2_CORE_PROGRAM_MEMORY_SIZE) {
      status = loom_aie_report_program_overflow(
          module, function_op, builder.byte_length,
          LOOM_AIE2_CORE_PROGRAM_MEMORY_SIZE, options->diagnostic_emitter);
      stack_accepted = false;
    } else {
      status = loom_aie2_serialize_code(&builder, &code, &code_length);
    }
  }
  if (iree_status_is_ok(status) && stack_accepted && !builder.rejected) {
    const iree_string_view_t name =
        loom_low_diagnostic_function_name(module, function_op);
    char* name_copy = NULL;
    if (!iree_string_view_is_empty(name)) {
      status = iree_arena_allocate(arena, name.size, (void**)&name_copy);
      if (iree_status_is_ok(status)) {
        memcpy(name_copy, name.data, name.size);
      }
    }
    if (iree_status_is_ok(status)) {
      *out_contribution = (loom_aie2_leaf_contribution_t){
          .function_name = iree_make_string_view(name_copy, name.size),
          .code = code,
          .code_length = code_length,
          .stack_frame_byte_length = stack.byte_length,
          .stack_storage_byte_length = stack.storage_byte_length,
          .stack_storage_minimum_alignment = stack.storage_minimum_alignment,
          .branch_fixups = branch_fixups,
          .branch_fixup_count = builder.branch_count,
          .call_fixups = call_fixups,
          .call_fixup_count = builder.call_count,
          .issue_cycle_count = builder.cycle_count,
      };
      *out_compiled = true;
    }
  }
  iree_arena_deinitialize(&stack_arena);
  iree_arena_deinitialize(&scratch_arena);
  return status;
}
