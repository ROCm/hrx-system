// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/worker.h"

#include "loom/codegen/low/frame.h"
#include "loom/codegen/low/packet.h"
#include "loom/codegen/low/schedule/physical_issue.h"
#include "loom/codegen/low/target_binding.h"
#include "loom/error/parameter.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/amd/xdna/aie/bundle.h"
#include "loom/target/arch/amd/xdna/aie/instruction.h"
#include "loom/target/arch/amd/xdna/aie4/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/core_encoding_types.inl"
#include "loom/target/arch/amd/xdna/error_catalog.h"

typedef struct loom_aie4_register_domain_t {
  // Physical ID of the native register at Low allocation ordinal zero.
  uint16_t first;
  // Log2 of the number of allocation units in one native register.
  uint8_t shift;
} loom_aie4_register_domain_t;

typedef struct loom_aie4_form_t {
  // Opcode bits outside the encoded fields.
  uint64_t fixed;
  // First physical register field.
  uint16_t field_start;
  // Base of the schedule choices for this instruction.
  uint16_t choice_base;
  // Number of encoded register fields, including mirrors.
  uint8_t field_count;
  // Issue slot occupied in a bundle.
  uint8_t slot;
  // Per-operand projections from Low allocation ordinals to physical IDs.
  loom_aie4_register_domain_t registers[LOOM_AIE4_MAX_REGISTERS];
} loom_aie4_form_t;

typedef struct loom_aie4_field_t {
  // Added to the Low physical ID to index the field-specific register map.
  int16_t bias;
  // Encoded field width and low bit.
  uint16_t placement;
  // Register assignment supplying both bits and issue port.
  uint8_t operand;
} loom_aie4_field_t;

typedef struct loom_aie4_register_t {
  // Encoded value of the native operand after any register adapter.
  loom_aie4_register_code_t code;
  // Contribution to the schedule choice for this physical instruction.
  loom_aie4_register_port_t port;
} loom_aie4_register_t;

typedef struct loom_aie4_format_t {
  // Zero-extended prefix containing all fixed bits in little-endian order.
  uint8_t fixed[LOOM_AIE4_PACKET_FIXED_BYTES];
  // First packed slot in kWindows.
  uint16_t start;
  // Number of occupied slots.
  uint8_t count;
  // Encoded length in bytes.
  uint8_t length;
} loom_aie4_format_t;

#include "loom/target/arch/amd/xdna/aie4/core_encoding.inl"

// A short packet can touch the next packet's empty storage. The reserved tail
// provides the same space for the last packet before DONE.
static_assert(sizeof(kTail) >= LOOM_AIE4_PACKET_FIXED_BYTES &&
                  sizeof(kTail) >= sizeof(uint64_t),
              "the worker tail must back the final packet's prefix and window");

typedef struct loom_aie4_cycle_t {
  // Native bits in each occupied slot.
  uint64_t slots[LOOM_AIE4_SLOT_COUNT];
  // Bitset of occupied slots. Zero denotes one idle cycle.
  uint32_t mask;
} loom_aie4_cycle_t;

static iree_status_t loom_aie4_bad_worker(
    const loom_target_emit_request_t* request, const loom_op_t* op,
    iree_string_view_t requirement) {
  const loom_diagnostic_param_t params[] = {loom_param_string(requirement)};
  const loom_diagnostic_emission_t error = {
      .op = op,
      .error = LOOM_ERR_XDNA_051,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params)};
  return iree_diagnostic_emit(request->diagnostic_emitter, &error);
}

// Resolve the encoded fields and the physical itinerary together, including
// the ignored source field that mirrors the destination of a multiply.
static uint64_t loom_aie4_instruction(
    const loom_low_emission_frame_t* frame,
    const loom_low_packet_view_t* packet, uint16_t* registers,
    loom_low_physical_instruction_t* instruction) {
  const loom_low_descriptor_set_t* set = frame->target.descriptor_set;
  const loom_aie4_form_t* form = &kForms[packet->descriptor_ordinal];
  const uint16_t results = packet->node->result_count;
  const uint16_t count = results + packet->node->operand_count;
  for (uint16_t i = 0; i < count; ++i) {
    const loom_low_allocation_assignment_t* assignment =
        i < results
            ? loom_low_packet_result_assignment(&frame->allocation, packet, i)
            : loom_low_packet_operand_assignment(&frame->allocation, packet,
                                                 i - results);
    // Only the matrix instruction reads a whole DM. A store sees the
    // selected CM half in both its encoding and physical hazard checks.
    const loom_aie4_register_domain_t domain = form->registers[i];
    registers[i] =
        (uint16_t)(domain.first + (assignment->location_base >> domain.shift));
  }
  uint64_t bits = form->fixed;
  uint32_t choice = form->choice_base;
  for (uint8_t i = 0; i < form->field_count; ++i) {
    const loom_aie4_field_t field = kFields[form->field_start + i];
    const loom_aie4_register_t reg =
        kRegisters[field.bias + registers[field.operand]];
    bits |= loom_aie_instruction_bits(field.placement, reg.code);
    choice += reg.port;
  }
  const loom_low_descriptor_layout_t* layout =
      loom_low_descriptor_layout(set, packet->descriptor);
  for (uint16_t i = 0; i < layout->immediate_count; ++i) {
    const loom_low_immediate_t* immediate =
        &set->immediates[layout->immediate_start + i];
    bits |= loom_aie_instruction_immediate_bits(
        set, immediate, loom_low_packet_immediate_i64(packet, immediate));
  }
  *instruction = (loom_low_physical_instruction_t){
      .descriptor_ordinal = packet->descriptor_ordinal,
      .schedule_class_row_id = loom_low_schedule_model_schedule_class_row_id(
          frame->target.schedule_model, kChoices[choice]),
      .physical_registers = registers,
  };
  return bits;
}

// Preserve the Low dependency graph while replacing the provisional resource
// reservations with the exact ports selected by physical allocation.
static iree_status_t loom_aie4_encode(const loom_target_emit_request_t* request,
                                      const loom_op_t* function,
                                      const loom_low_emission_frame_t* frame,
                                      uint32_t capacity,
                                      iree_const_byte_span_t* out_contents) {
  iree_arena_allocator_t* arena = request->scratch_arena;
  if (frame->allocation.packet_move_count) {
    return loom_aie4_bad_worker(
        request, function,
        IREE_SV("register views that share their assigned storage"));
  }
  loom_low_physical_issue_t issue;
  IREE_RETURN_IF_ERROR(
      loom_low_physical_issue_initialize(&frame->schedule, arena, &issue));
  loom_aie4_cycle_t* cycles = NULL;
  iree_host_size_t storage = 0;
  uint32_t count = 0, end = 0;
  // Every cycle costs at least one NOP. Accumulate only the extra bytes
  // contributed by filled packets, even when a later operation shares one.
  uint32_t payload = 0;
  const uint32_t packets = loom_low_packet_count(&frame->schedule);
  for (uint32_t i = 0; i < packets; ++i) {
    const loom_low_packet_view_t packet =
        loom_low_packet_at(&frame->schedule, i);
    uint32_t cycle = loom_low_physical_issue_source_ready_cycle(&issue, i);
    if (!packet.descriptor) {
      // A coalesced view has no instruction. Forward its dependencies and
      // let physical issue observe the producer of each register unit.
      if (loom_low_slice_isa(packet.node->op) ||
          loom_low_concat_isa(packet.node->op)) {
        loom_low_physical_issue_commit_source(&issue, i, cycle);
        continue;
      }
      if (!loom_low_return_isa(packet.node->op)) {
        return loom_aie4_bad_worker(
            request, packet.node->op,
            IREE_SV("a straight-line native AIE4 worker"));
      }
      end = iree_max(end, cycle);
      break;
    }
    uint16_t registers[LOOM_AIE4_MAX_REGISTERS];
    loom_low_physical_instruction_t instruction;
    const uint64_t bits =
        loom_aie4_instruction(frame, &packet, registers, &instruction);
    const uint32_t slot = kForms[packet.descriptor_ordinal].slot;
    const uint32_t bit = 1u << slot;
    for (;;) {
      cycle = loom_low_physical_issue_find_earliest_issue_cycle(
          &issue, &instruction, 1, cycle);
      if (cycle >= count) {
        break;
      }
      const uint32_t mask = cycles[cycle].mask;
      if (!(mask & bit) && kBundleIDs[mask | bit]) {
        break;
      }
      ++cycle;
    }
    if (cycle >= count) {
      if (cycle >= capacity / sizeof(kNop)) {
        return loom_aie4_bad_worker(
            request, function,
            IREE_SV("a worker that fits in tile program memory"));
      }
      IREE_RETURN_IF_ERROR(iree_arena_grow_array(
          arena, count, cycle + 1, sizeof(*cycles), &storage, (void**)&cycles));
      memset(cycles + count, 0, (cycle + 1 - count) * sizeof(*cycles));
      count = cycle + 1;
    }
    IREE_RETURN_IF_ERROR(
        loom_low_physical_issue_commit(&issue, &instruction, 1, cycle));
    loom_low_physical_issue_commit_source(&issue, i, cycle);
    loom_aie4_cycle_t* bundle = &cycles[cycle];
    const uint32_t previous =
        bundle->mask ? kFormats[kBundleIDs[bundle->mask]].length : sizeof(kNop);
    bundle->slots[slot] = bits;
    bundle->mask |= bit;
    payload = payload + kFormats[kBundleIDs[bundle->mask]].length - previous;
    const uint32_t latency =
        frame->target.schedule_model
            ->schedule_classes[instruction.schedule_class_row_id]
            .latency_cycles;
    end = iree_max(end, cycle + latency);
  }
  end =
      iree_max(end, (uint32_t)loom_low_physical_issue_quiescent_cycle(&issue));
  // Drain pending results and transfers before DONE. The core may continue
  // fetching through RET's delay slots until the controller resets it.
  const iree_host_size_t size =
      iree_host_align(payload + end * sizeof(kNop) + sizeof(kTail), 32);
  if (size > capacity) {
    return loom_aie4_bad_worker(
        request, function,
        IREE_SV("a worker that fits in tile program memory"));
  }
  uint8_t* data;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(arena, size, (void**)&data));
  memset(data, 0, size);
  uint8_t* cursor = data;
  for (uint32_t i = 0; i < end; ++i) {
    if (i >= count || !cycles[i].mask) {
      memcpy(cursor, kNop, sizeof(kNop));
      cursor += sizeof(kNop);
      continue;
    }
    const loom_aie4_format_t format = kFormats[kBundleIDs[cycles[i].mask]];
    loom_aie_bundle_pack(format.fixed, sizeof(format.fixed),
                         &kWindows[format.start], format.count, cycles[i].slots,
                         cursor);
    cursor += format.length;
  }
  memcpy(cursor, kTail, sizeof(kTail));
  cursor += sizeof(kTail);
  for (; cursor < data + size; cursor += sizeof(kNop)) {
    memcpy(cursor, kNop, sizeof(kNop));
  }
  *out_contents = iree_make_const_byte_span(data, size);
  return iree_ok_status();
}

iree_status_t loom_aie4_worker_image(const loom_target_emit_request_t* request,
                                     loom_aie4_workers_t* workers,
                                     const loom_op_t* run,
                                     loom_symbol_ref_t symbol,
                                     uint32_t capacity,
                                     iree_const_byte_span_t* out_contents) {
  *out_contents = iree_const_byte_span_empty();
  loom_module_t* module = request->module;
  if (symbol.module_id || symbol.symbol_id >= module->symbols.count) {
    return loom_aie4_bad_worker(request, run,
                                IREE_SV("a worker defined in the same module"));
  }
  if (!workers->images) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        request->scratch_arena, module->symbols.count, sizeof(*workers->images),
        (void**)&workers->images));
    memset(workers->images, 0,
           module->symbols.count * sizeof(*workers->images));
  }
  iree_const_byte_span_t* image = &workers->images[symbol.symbol_id];
  if (!image->data_length) {
    loom_op_t* function = module->symbols.entries[symbol.symbol_id].defining_op;
    if (!function || !loom_low_func_def_isa(function)) {
      return loom_aie4_bad_worker(request, run,
                                  IREE_SV("a defined Low core worker"));
    }
    const loom_target_function_version_t* version =
        loom_target_function_version_snapshot_at(&workers->sources->versions,
                                                 symbol.symbol_id);
    loom_low_resolved_target_t target;
    IREE_RETURN_IF_ERROR(loom_low_resolve_function_target(
        module, &workers->sources->symbols, function,
        version ? version->function_target_facts : NULL,
        request->low_descriptor_registry, request->diagnostic_emitter,
        &target));
    if (!target.descriptor_set) {
      return iree_ok_status();
    }
    const loom_region_t* body = loom_low_func_def_body(function);
    // Outlined core workers have no export ABI. Explicitly exported Low
    // functions must use the core object ABI and the same empty signature.
    if (target.descriptor_set->stable_id != AIE4_CORE_DESCRIPTOR_SET_ID ||
        (loom_low_func_def_has_abi(function) &&
         loom_low_func_def_abi(function) != LOOM_TARGET_ABI_OBJECT_FUNCTION) ||
        body->block_count != 1 ||
        loom_region_const_entry_block(body)->arg_count ||
        function->result_count) {
      return loom_aie4_bad_worker(
          request, run, IREE_SV("a closed, single-block AIE4 core worker"));
    }
    const loom_low_emission_frame_options_t options = {
        .resolved_target = &target,
        .descriptor_registry = request->low_descriptor_registry,
        .memory_accesses = version ? version->memory_accesses : NULL,
        .emitter = request->diagnostic_emitter,
        .schedule_strategy = LOOM_LOW_SCHEDULE_STRATEGY_RESOURCE_STALL,
        .schedule_flags = LOOM_LOW_SCHEDULE_FLAG_RETAIN_DEPENDENCY_INDEX,
    };
    loom_low_emission_frame_t frame;
    bool accepted = false;
    IREE_RETURN_IF_ERROR(loom_low_emission_frame_build(
        module, function, &options, request->scratch_arena, &frame, &accepted));
    if (!accepted) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(
        loom_aie4_encode(request, function, &frame, capacity, image));
  }
  *out_contents = *image;
  return iree_ok_status();
}
