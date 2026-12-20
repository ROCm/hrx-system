// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/worker.h"

#include "loom/codegen/low/frame.h"
#include "loom/codegen/low/packet.h"
#include "loom/codegen/low/read_only_data.h"
#include "loom/codegen/low/schedule/physical_issue.h"
#include "loom/codegen/low/storage_layout.h"
#include "loom/codegen/low/target_binding.h"
#include "loom/error/parameter.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/amd/xdna/aie/branch.h"
#include "loom/target/arch/amd/xdna/aie/bundle.h"
#include "loom/target/arch/amd/xdna/aie/control_issue.h"
#include "loom/target/arch/amd/xdna/aie/instruction.h"
#include "loom/target/arch/amd/xdna/aie/program_capacity.h"
#include "loom/target/arch/amd/xdna/aie/spill.h"
#include "loom/target/arch/amd/xdna/aie4/call_abi.h"
#include "loom/target/arch/amd/xdna/aie4/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/layout.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"
#include "loom/target/reporting/low.h"
#include "loom/util/call_graph.h"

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
  // Architectural delay positions following a control transfer.
  uint8_t delay_slots : 6;
  // Physical cascade port needed for this transfer.
  uint8_t cascade : 2;
  // Operand positions whose atomic register units are externally clobbered.
  uint8_t write_mask;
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

typedef struct loom_aie4_loop_format_t {
  // All native slots admitted by the full fetch group.
  uint32_t mask;
  // Index of its packet in kFormats.
  uint16_t format;
} loom_aie4_loop_format_t;

typedef struct loom_aie4_loop_fixup_t {
  // Encoded field width and low bit in a standalone MOVXM packet.
  uint16_t placement;
  // Setup packet and corresponding value in LS, LE, LC order.
  uint8_t packet;
  // First source bit of this immediate slice.
  uint8_t shift;
} loom_aie4_loop_fixup_t;

typedef struct loom_aie4_idle_packet_t {
  // Byte offset into the native idle packet encodings.
  uint8_t offset;
  // Largest single packet size within the requested byte limit.
  uint8_t length;
} loom_aie4_idle_packet_t;

#include "loom/target/arch/amd/xdna/aie4/core_encoding.inl"

enum {
  LOOM_AIE4_LOOP_SETUP_DISTANCE = 4,
  LOOM_AIE4_JUMP_TO_LOOP_END_BYTES = 192,
};

// A short packet can touch the next packet's empty storage. The reserved tail
// provides the same space for the last packet before DONE or RET.
static_assert(sizeof(kTail) >= LOOM_AIE4_PACKET_FIXED_BYTES &&
                  sizeof(kTail) >= sizeof(uint64_t) &&
                  sizeof(kReturn) >= LOOM_AIE4_PACKET_FIXED_BYTES &&
                  sizeof(kReturn) >= sizeof(uint64_t),
              "the worker tail must back the final packet's prefix and window");

typedef struct loom_aie4_cycle_t {
  // Native bits in each occupied slot.
  uint64_t slots[LOOM_AIE4_SLOT_COUNT];
  // Bitset of occupied slots. Zero denotes one idle cycle.
  uint32_t mask;
  // Selected compact or full packet. Format zero has the width of one NOP.
  uint16_t format;
  // Extra bytes distributed over a call's delay slots to align its return PC.
  uint8_t return_padding;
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

typedef struct loom_aie4_block_t {
  // Selected native transfers out of this basic block.
  loom_aie_branches_t branches;
  // Address fixups for ordinary branches or a counted body.
  union {
    // Issue positions of the jumps, in the same order as |branches|.
    uint32_t jump_cycles[2];
    // Aligned LE address of a counted body, which has no jumps.
    uint32_t loop_end_address;
  };
  // Final byte address, relative to the core's program memory.
  uint32_t address;
  // First issue cycle, after any incoming jump alignment.
  uint32_t first_cycle;
  // Positive on comparison headers replaced by LS, LE and LC setup.
  uint32_t trip_count;
  // Trailing idle cycles encoded in the padding before a jump target or at LE.
  uint8_t drain_cycles;
  // Bytes added to idle packets in the body before a useful LE packet.
  uint8_t idle_padding;
  // At least one incoming jump requires an aligned destination.
  bool aligned;
} loom_aie4_block_t;

typedef struct loom_aie4_call_site_t {
  // Source callee, resolved after the entry and helpers have final addresses.
  loom_symbol_id_t symbol;
  // Issue cycle of the jump-and-link packet.
  uint32_t cycle;
} loom_aie4_call_site_t;

typedef struct loom_aie4_data_site_t {
  // Previous symbolic address in this function, or NULL.
  struct loom_aie4_data_site_t* next;
  // Immutable definition referenced by the pointer move.
  loom_symbol_ref_t symbol;
  // Issue cycle of the move before placement of the linked worker's data.
  uint32_t cycle;
} loom_aie4_data_site_t;

typedef struct loom_aie4_function_t {
  // Arguments, results and transitive writes visible at a native call.
  loom_low_call_contract_t abi;
  // Physical storage units written by this function and its callees.
  loom_aie4_register_set_t writes;
  // Placed instruction and control packets, retained until final serialization.
  loom_aie4_cycle_t* cycles;
  // Number of allocated cycles, excluding trailing idle time.
  uint32_t cycle_count;
  // Control flow and final local addresses; includes the common exit.
  loom_aie4_block_t* blocks;
  // Inline layout for the common single-block worker.
  loom_aie4_block_t small_blocks[2];
  // Number of source blocks before the common exit.
  uint32_t block_count;
  // End of the common epilogue, before the terminal instruction.
  uint32_t end_cycle;
  // Final local byte address of the terminal instruction.
  uint32_t tail_address;
  // Call-site fixups in native issue order.
  loom_aie4_call_site_t* calls;
  // Number of emitted call sites.
  uint32_t call_count;
  // Pointer moves whose addresses depend on the linked storage footprint.
  loom_aie4_data_site_t* data_sites;
  // Byte address of this function's first packet in core program memory.
  uint32_t address;
  // Complete extent including the terminal sequence and fetch padding.
  uint32_t length;
  // Bytes below this function and its largest callee's local storage.
  uint32_t resident_capacity;
  // The worker entry ends in DONE. Internal helpers return through LR.
  bool entry;
  // Physical cascade ports used by emitted instructions in this function.
  uint8_t cascade;
} loom_aie4_function_t;

typedef struct loom_aie4_function_report_t {
  // Function-local rows borrow names from the module and target descriptors.
  loom_target_compile_report_t frame;
  // Calls per worker execution, accumulated from direct callers.
  loom_target_compile_report_function_merge_options_t invocations;
} loom_aie4_function_report_t;

typedef struct loom_aie4_link_t {
  // Callee-first components and direct symbol index for this worker.
  const loom_call_graph_t* graph;
  // One function image per reachable definition in graph node order.
  loom_aie4_function_t* functions;
  // Union of the immutable data inventories from the reachable functions.
  loom_low_read_only_data_builder_t data;
  // Per-function evidence in link scratch when a compile report is requested.
  loom_aie4_function_report_t* reports;
} loom_aie4_link_t;

static loom_aie4_function_t* loom_aie4_callee(const loom_aie4_link_t* link,
                                              loom_symbol_id_t symbol) {
  const loom_call_graph_node_t* node =
      loom_call_graph_node(link->graph, symbol);
  return node ? &link->functions[node - link->graph->nodes] : NULL;
}

static const loom_low_call_contract_t* loom_aie4_call_contract(
    void* user_data, loom_symbol_ref_t symbol) {
  const loom_aie4_function_t* function =
      loom_aie4_callee(user_data, symbol.symbol_id);
  return function ? &function->abi : NULL;
}

static iree_status_t loom_aie4_prepare_abi(
    const loom_target_emit_request_t* request, loom_op_t* function,
    loom_aie4_function_t* native, bool saves_link, bool* accepted) {
  const loom_block_t* entry =
      loom_region_const_entry_block(loom_low_func_def_body(function));
  const uint16_t inputs = entry->arg_count, outputs = function->result_count;
  const uint32_t count = (uint32_t)inputs + outputs;
  loom_low_allocation_abi_location_t* locations = NULL;
  if (count) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        request->scratch_arena, count, sizeof(*locations), (void**)&locations));
    if (!loom_aie4_call_bind_values(request->module, entry->arg_ids, inputs,
                                    saves_link, locations, &native->writes) ||
        !loom_aie4_call_bind_values(request->module, loom_op_results(function),
                                    outputs, saves_link, locations + inputs,
                                    &native->writes)) {
      *accepted = false;
      return loom_aie4_bad_worker(
          request, function,
          IREE_SV("a helper signature that fits the core register banks"));
    }
  }
  native->abi = (loom_low_call_contract_t){
      .argument_count = inputs,
      .arguments = locations,
      .result_count = outputs,
      .results = outputs ? locations + inputs : NULL,
  };
  return iree_ok_status();
}

// After packet formation the core retains only instruction bits. Carry the
// selected bindings across the backedge for the few cycles that can overlap.
typedef struct loom_aie4_loop_access_t {
  // Descriptor owning the timed reads and writes.
  uint32_t ordinal;
  // Issue cycle relative to LS.
  uint16_t cycle;
  // Actual port itinerary selected by the allocated registers.
  uint16_t schedule_class_row_id;
  // One physical ID per descriptor operand, including implicit state.
  uint16_t registers[LOOM_AIE4_MAX_REGISTERS];
} loom_aie4_loop_access_t;

typedef struct loom_aie4_loop_issue_t {
  // Absolute issue cycle at LS.
  uint32_t first_cycle;
  // Number of cycles with useful slots, across the entire body.
  uint32_t occupied_cycles;
  // Number of bindings captured in the prefix.
  uint32_t access_count;
  // One bounded prefix, reused across all counted loops in the worker.
  loom_aie4_loop_access_t
      accesses[LOOM_AIE4_LOOP_OVERLAP_CYCLES * LOOM_AIE4_SLOT_COUNT];
} loom_aie4_loop_issue_t;

typedef struct loom_aie4_core_program_t {
  // Borrowed logical schedule, register allocation and physical model.
  const loom_low_emission_frame_t* frame;
  // Holds the native packets until all block addresses are final.
  iree_arena_allocator_t* arena;
  // Caller-visible register writes when emitting a callable helper.
  loom_aie4_register_set_t* writes;
  // Symbolic data moves in this layout attempt.
  loom_aie4_data_site_t* data_sites;
  // Source and physical dependencies of the current block.
  loom_low_physical_issue_t issue;
  // Borrowed during issue of a counted body only.
  loom_aie4_loop_issue_t* loop;
  // One set of slots per issue cycle. Idle cycles have an empty mask.
  loom_aie4_cycle_t* cycles;
  // Allocated capacity of |cycles|.
  iree_host_size_t storage;
  // Initialized prefix of |cycles|.
  uint32_t count;
  // First cycle at which all results and delay slots have completed.
  uint32_t end;
  // First packet that can be delayed as part of an ordered suffix.
  uint32_t first_movable_cycle;
  // Bytes from occupied slots and loop control above one NOP per cycle.
  uint32_t extra_bytes;
} loom_aie4_core_program_t;

static uint32_t loom_aie4_position(const loom_aie4_core_program_t* program) {
  return program->end * sizeof(kNop) + program->extra_bytes;
}

// Allocated packets, parallel copies and structural branches all enter the
// same physical port and dependency model.
static iree_status_t loom_aie4_issue(loom_aie4_core_program_t* program,
                                     uint32_t ordinal,
                                     const uint16_t* registers,
                                     uint64_t immediates,
                                     uint32_t* inout_cycle) {
  const loom_aie4_form_t* form = &kForms[ordinal];
  const loom_low_schedule_model_t* model =
      program->frame->target.schedule_model;
  uint64_t bits = form->fixed | immediates;
  uint32_t choice = form->choice_base;
  for (uint8_t i = 0; i < form->field_count; ++i) {
    const loom_aie4_field_t field = kFields[form->field_start + i];
    const loom_aie4_register_t reg =
        kRegisters[field.bias + registers[field.operand]];
    bits |= loom_aie_instruction_bits(field.placement, reg.code);
    choice += reg.port;
  }
  const loom_low_physical_instruction_t instruction = {
      .descriptor_ordinal = ordinal,
      .schedule_class_row_id = loom_low_schedule_model_schedule_class_row_id(
          model, kChoices[choice]),
      .physical_registers = registers,
  };
  const uint32_t bit = 1u << form->slot;
  uint32_t cycle = *inout_cycle;
  for (;;) {
    cycle = loom_low_physical_issue_find_earliest_issue_cycle(
        &program->issue, &instruction, 1, cycle);
    if (cycle >= program->count) {
      break;
    }
    const uint32_t mask = program->cycles[cycle].mask;
    if (!(mask & bit) && kBundleIDs[mask | bit]) {
      break;
    }
    ++cycle;
  }
  if (cycle >= program->count) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        program->arena, program->count, cycle + 1, sizeof(*program->cycles),
        &program->storage, (void**)&program->cycles));
    memset(program->cycles + program->count, 0,
           (cycle + 1 - program->count) * sizeof(*program->cycles));
    program->count = cycle + 1;
  }
  IREE_RETURN_IF_ERROR(
      loom_low_physical_issue_commit(&program->issue, &instruction, 1, cycle));
  loom_aie_update_branch_tail(&program->issue, cycle,
                              &program->first_movable_cycle);
  if (program->writes && form->write_mask) {
    loom_aie4_call_record_writes(program->frame->target.descriptor_set,
                                 form->write_mask, registers, program->writes);
  }
  loom_aie4_cycle_t* bundle = &program->cycles[cycle];
  loom_aie4_loop_issue_t* loop = program->loop;
  if (loop) {
    loop->occupied_cycles += bundle->mask == 0;
    const uint32_t offset = cycle - loop->first_cycle;
    if (offset < LOOM_AIE4_LOOP_OVERLAP_CYCLES) {
      loom_aie4_loop_access_t* access = &loop->accesses[loop->access_count++];
      access->ordinal = ordinal;
      access->cycle = (uint16_t)offset;
      access->schedule_class_row_id = instruction.schedule_class_row_id;
      const uint16_t count =
          program->frame->target.descriptor_set->descriptors[ordinal]
              .operand_count;
      memcpy(access->registers, registers, count * sizeof(*registers));
    }
  }
  const uint32_t previous = kFormats[bundle->format].length;
  bundle->slots[form->slot] = bits;
  bundle->mask |= bit;
  bundle->format = kBundleIDs[bundle->mask];
  program->extra_bytes += kFormats[bundle->format].length - previous;
  const uint32_t latency =
      model->schedule_classes[instruction.schedule_class_row_id].latency_cycles;
  program->end =
      iree_max(program->end, cycle + iree_max(latency, 1u + form->delay_slots));
  *inout_cycle = cycle;
  return iree_ok_status();
}

// Resolve the fields and itinerary together, including mirrored fields and
// the physical half or pair used by a narrow or wide transfer.
static iree_status_t loom_aie4_issue_packet(
    loom_aie4_core_program_t* program, const loom_low_packet_view_t* packet,
    uint32_t* cycle) {
  const loom_low_emission_frame_t* frame = program->frame;
  const loom_low_descriptor_set_t* set = frame->target.descriptor_set;
  const loom_aie4_form_t* form = &kForms[packet->descriptor_ordinal];
  uint16_t registers[LOOM_AIE4_MAX_REGISTERS];
  const uint16_t results = packet->node->result_count;
  const uint16_t count = results + packet->node->operand_count;
  for (uint16_t i = 0; i < count; ++i) {
    const loom_low_allocation_assignment_t* assignment =
        i < results
            ? loom_low_packet_result_assignment(&frame->allocation, packet, i)
            : loom_low_packet_operand_assignment(&frame->allocation, packet,
                                                 i - results);
    const loom_aie4_register_domain_t domain = form->registers[i];
    registers[i] =
        (uint16_t)(domain.first + (assignment->location_base >> domain.shift));
  }
  // Fixed architectural clobbers follow the allocated results and operands.
  for (uint16_t i = count; i < packet->descriptor->operand_count; ++i) {
    registers[i] = form->registers[i].first;
  }
  uint64_t bits = 0;
  const loom_low_descriptor_layout_t* layout =
      loom_low_descriptor_layout(set, packet->descriptor);
  if (packet->descriptor_ordinal ==
      AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_LOCAL_ADDRESS) {
    const loom_attribute_t address = loom_low_packet_immediate_attr(
        packet, &set->immediates[layout->immediate_start]);
    if (address.kind == LOOM_ATTR_SYMBOL) {
      IREE_RETURN_IF_ERROR(loom_aie4_issue(program, packet->descriptor_ordinal,
                                           registers, 0, cycle));
      loom_aie4_data_site_t* site = NULL;
      IREE_RETURN_IF_ERROR(
          iree_arena_allocate(program->arena, sizeof(*site), (void**)&site));
      *site = (loom_aie4_data_site_t){.next = program->data_sites,
                                      .symbol = loom_attr_as_symbol(address),
                                      .cycle = *cycle};
      program->data_sites = site;
      // Data relocations retain absolute issue cycles through final linking.
      program->first_movable_cycle =
          iree_max(program->first_movable_cycle, *cycle + 1);
      return iree_ok_status();
    }
  }
  for (uint16_t i = 0; i < layout->immediate_count; ++i) {
    const loom_low_immediate_t* immediate =
        &set->immediates[layout->immediate_start + i];
    bits |= loom_aie_instruction_immediate_bits(
        set, immediate, loom_low_packet_immediate_i64(packet, immediate));
  }
  return loom_aie4_issue(program, packet->descriptor_ordinal, registers, bits,
                         cycle);
}

// Pack down from the top of the shared core address aperture. This leaves
// pipeline storage at the bottom and keeps the image independent of how
// much data a particular run has resident in that tile.
static bool loom_aie4_place_storage(const loom_xdna_tile_memory_facts_t* memory,
                                    const loom_low_storage_layout_t* layout,
                                    uint32_t bases[LOOM_STORAGE_SPACE_COUNT_],
                                    uint32_t* out_capacity) {
  uint64_t end = (uint64_t)memory->local_load_base + memory->local_capacity;
  for (loom_storage_space_t space = 0; space < LOOM_STORAGE_SPACE_COUNT_;
       ++space) {
    const loom_low_storage_layout_requirement_t requirement =
        loom_low_storage_layout_requirement(layout, space);
    if (!requirement.minimum_alignment) {
      continue;
    }
    if (requirement.byte_length > end) {
      return false;
    }
    end =
        (end - requirement.byte_length) & ~(requirement.minimum_alignment - 1);
    if (end < memory->local_load_base) {
      return false;
    }
    bases[space] = (uint32_t)end;
  }
  *out_capacity = (uint32_t)end - memory->local_load_base;
  return true;
}

// Reservations and views have no instruction. The indexed address becomes
// an ordinary MOVXM with its allocated pointer port and write latency.
static iree_status_t loom_aie4_issue_address(
    loom_aie4_core_program_t* program, const loom_op_t* op,
    const uint32_t bases[LOOM_STORAGE_SPACE_COUNT_], uint16_t pointer,
    uint32_t* cycle) {
  const loom_low_storage_layout_t* layout =
      &program->frame->schedule.requirements.storage_layout;
  loom_low_storage_layout_reference_t reference;
  loom_low_storage_layout_lookup_reference(&layout->index, layout->records,
                                           loom_low_storage_address_storage(op),
                                           &reference);
  const int64_t address =
      bases[reference.reservation.space] + reference.reservation.byte_offset +
      reference.byte_offset + loom_low_storage_address_offset(op);
  const uint32_t ordinal = AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_P;
  const loom_low_descriptor_set_t* set = program->frame->target.descriptor_set;
  const loom_low_descriptor_layout_t* fields =
      loom_low_descriptor_layout(set, &set->descriptors[ordinal]);
  const uint64_t bits = loom_aie_instruction_immediate_bits(
      set, &set->immediates[fields->immediate_start], address);
  const uint16_t destination = kForms[ordinal].registers[0].first + pointer;
  return loom_aie4_issue(program, ordinal, &destination, bits, cycle);
}

// Allocation decomposes tuples and schedules parallel copies, including
// cycle breaks. Overlapping classes carry physical IDs into move resolution.
static uint32_t loom_aie4_move_descriptor(uint16_t reg_class) {
  switch (reg_class) {
    case AIE4_CORE_REG_CLASS_ID_AIE4_R:
    case AIE4_CORE_REG_CLASS_ID_AIE4_RV8:
    case AIE4_CORE_REG_CLASS_ID_AIE4_RS8:
    case AIE4_CORE_REG_CLASS_ID_AIE4_RCMP:
    case AIE4_CORE_REG_CLASS_ID_AIE4_RMASK32:
    case AIE4_CORE_REG_CLASS_ID_AIE4_RMASK64:
    case AIE4_CORE_REG_CLASS_ID_AIE4_RACQ:
    case AIE4_CORE_REG_CLASS_ID_AIE4_RREL:
    case AIE4_CORE_REG_CLASS_ID_AIE4_RSEL:
    case AIE4_CORE_REG_CLASS_ID_AIE4_RLAST:
    case AIE4_CORE_REG_CLASS_ID_AIE4_RINSERT:
    case AIE4_CORE_REG_CLASS_ID_AIE4_RDIV:
      return AIE4_CORE_DESCRIPTOR_REF_CORE_COPY_R;
    case AIE4_CORE_REG_CLASS_ID_AIE4_DJ:
      return AIE4_CORE_DESCRIPTOR_REF_CORE_COPY_DJ;
    case AIE4_CORE_REG_CLASS_ID_AIE4_P:
      return AIE4_CORE_DESCRIPTOR_REF_CORE_COPY_P;
    case AIE4_CORE_REG_CLASS_ID_AIE4_X:
    case AIE4_CORE_REG_CLASS_ID_AIE4_X0:
      return AIE4_CORE_DESCRIPTOR_REF_CORE_COPY_X;
    case AIE4_CORE_REG_CLASS_ID_AIE4_CM:
      return AIE4_CORE_DESCRIPTOR_REF_CORE_COPY_CM;
    default:
      return LOOM_LOW_DESCRIPTOR_ORDINAL_NONE;
  }
}

static loom_low_move_range_t loom_aie4_moves(
    const loom_low_allocation_table_t* allocation,
    const loom_low_packet_view_t* packet) {
  if (loom_low_br_isa(packet->node->op)) {
    const loom_low_allocation_edge_copy_group_t* group =
        loom_low_allocation_find_edge_copy_group_by_source_ordinal(
            allocation, packet->node_index);
    return group ? group->move_group.moves : (loom_low_move_range_t){0};
  }
  const loom_low_allocation_packet_move_group_t* group =
      loom_low_allocation_find_packet_move_group_by_source_ordinal(
          allocation, packet->node_index);
  return group ? group->move_group.moves : (loom_low_move_range_t){0};
}

// A Low transfer may name different classes within one bank. Its source
// and destination must both be addressable by the same native copy.
static uint32_t loom_aie4_resolve_move(const loom_low_move_t* move,
                                       uint16_t registers[2]) {
  const uint32_t ordinal =
      loom_aie4_move_descriptor(move->source.descriptor_reg_class_id);
  if (ordinal == LOOM_LOW_DESCRIPTOR_ORDINAL_NONE ||
      ordinal != loom_aie4_move_descriptor(
                     move->destination.descriptor_reg_class_id) ||
      move->destination.location_kind !=
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER ||
      move->source.location_kind !=
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER) {
    return LOOM_LOW_DESCRIPTOR_ORDINAL_NONE;
  }
  const bool physical = ordinal == AIE4_CORE_DESCRIPTOR_REF_CORE_COPY_R ||
                        ordinal == AIE4_CORE_DESCRIPTOR_REF_CORE_COPY_X;
  const uint16_t base = physical ? 0 : kForms[ordinal].registers[0].first;
  registers[0] = (uint16_t)(base + move->destination.location);
  registers[1] = (uint16_t)(base + move->source.location);
  return ordinal;
}

static iree_status_t loom_aie4_issue_moves(
    const loom_target_emit_request_t* request, const loom_op_t* op,
    loom_aie4_core_program_t* program, loom_low_move_range_t moves,
    uint32_t* cycle, bool* accepted) {
  for (iree_host_size_t m = 0; m < moves.count; ++m) {
    const loom_low_move_t* move =
        &program->frame->allocation.moves[moves.start + m];
    uint16_t registers[2];
    const uint32_t ordinal = loom_aie4_resolve_move(move, registers);
    if (ordinal == LOOM_LOW_DESCRIPTOR_ORDINAL_NONE) {
      *accepted = false;
      return loom_aie4_bad_worker(
          request, op, IREE_SV("a physical copy within one register bank"));
    }
    if (IREE_UNLIKELY(move->kind == LOOM_LOW_MOVE_KIND_EXCHANGE)) {
      // Only homogeneous R and X cycles without scratch use exchanges.
      // Issue all three writes through the normal dependency and port model.
      const uint32_t bit_xor = ordinal == AIE4_CORE_DESCRIPTOR_REF_CORE_COPY_X
                                   ? AIE4_CORE_DESCRIPTOR_REF_CORE_VBXOR_X
                                   : AIE4_CORE_DESCRIPTOR_REF_CORE_XOR_R;
      for (uint32_t step = 0; step < 3; ++step) {
        const uint16_t operands[] = {registers[step & 1], registers[0],
                                     registers[1]};
        IREE_RETURN_IF_ERROR(
            loom_aie4_issue(program, bit_xor, operands, 0, cycle));
      }
    } else {
      IREE_RETURN_IF_ERROR(
          loom_aie4_issue(program, ordinal, registers, 0, cycle));
    }
  }
  return iree_ok_status();
}

// P7 is a transient address carrier at function boundaries. Saving LR in the
// function's statically placed local frame lets nested helpers use JL freely.
static iree_status_t loom_aie4_transfer_link(loom_aie4_core_program_t* program,
                                             uint32_t address, bool restore) {
  const loom_low_descriptor_set_t* set = program->frame->target.descriptor_set;
  const uint32_t mov = AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_P;
  const loom_low_descriptor_layout_t* layout =
      loom_low_descriptor_layout(set, &set->descriptors[mov]);
  const uint16_t registers[] = {LOOM_AIE4_LINK_REGISTER,
                                LOOM_AIE4_LINK_POINTER};
  uint32_t cycle = program->end;
  const uint64_t bits = loom_aie_instruction_immediate_bits(
      set, &set->immediates[layout->immediate_start], address);
  IREE_RETURN_IF_ERROR(
      loom_aie4_issue(program, mov, &registers[1], bits, &cycle));
  return loom_aie4_issue(program,
                         restore ? AIE4_CORE_DESCRIPTOR_REF_CORE_LOAD_LINK
                                 : AIE4_CORE_DESCRIPTOR_REF_CORE_STORE_LINK,
                         registers, 0, &cycle);
}

static const loom_aie_branch_forms_t kBranches = {
    .direct = AIE4_CORE_DESCRIPTOR_REF_CORE_JUMP,
    .zero = AIE4_CORE_DESCRIPTOR_REF_CORE_JZ,
    .nonzero = AIE4_CORE_DESCRIPTOR_REF_CORE_JNZ,
    .eqz = AIE4_CORE_DESCRIPTOR_REF_CORE_CMP_EQZ,
    .nez = AIE4_CORE_DESCRIPTOR_REF_CORE_CMP_NEZ,
};

// Early returns jump to the common epilogue after the scheduled body; the
// last block falls through to it.
static const loom_op_t* loom_aie4_select_edges(
    const loom_low_schedule_table_t* schedule, loom_aie4_block_t* blocks) {
  for (uint32_t b = 0; b < schedule->block_count; ++b) {
    if (blocks[b].trip_count) {
      ++b;  // Hardware replaces the header test and the latch jump.
      continue;
    }
    const loom_low_packet_view_t terminator = loom_low_packet_at_block_ordinal(
        schedule, b, schedule->blocks[b].scheduled_node_count - 1);
    const loom_op_t* op = terminator.node->op;
    loom_aie_branches_t* branches = &blocks[b].branches;
    if (loom_low_return_isa(op)) {
      if (b + 1 != schedule->block_count) {
        branches->values[branches->count++] = (loom_aie_branch_t){
            kBranches.direct, (uint16_t)schedule->block_count};
      }
    } else if (loom_low_br_isa(op) || loom_low_cond_br_isa(op)) {
      *branches = loom_aie_select_branches(kBranches, schedule, &terminator,
                                           b ? &blocks[b - 1].branches : NULL);
    } else {
      return op;
    }
    for (uint8_t i = 0; i < branches->count; ++i) {
      blocks[branches->values[i].target_block_index].aligned = true;
    }
  }
  return NULL;
}

// Place the first jump in the block's drain window. All work in its delay
// slots runs on both outcomes. Any second jump starts after that window.
static iree_status_t loom_aie4_end_block(loom_aie4_core_program_t* program,
                                         loom_aie4_block_t* layout,
                                         uint32_t first, uint16_t predicate) {
  program->end = iree_max(
      program->end,
      (uint32_t)loom_low_physical_issue_quiescent_cycle(&program->issue));
  for (uint8_t i = 0; i < layout->branches.count; ++i) {
    const uint32_t ordinal = layout->branches.values[i].descriptor_ordinal;
    const uint32_t window = 1u + kForms[ordinal].delay_slots;
    const uint32_t retire = program->end;
    const uint32_t issued = program->count;
    uint32_t cycle = iree_max(first + window, retire) - window;
    IREE_RETURN_IF_ERROR(
        loom_aie4_issue(program, ordinal, &predicate, 0, &cycle));
    if (cycle == issued) {
      const loom_low_physical_instruction_t jump = {
          .descriptor_ordinal = ordinal, .physical_registers = &predicate};
      const uint32_t earlier = loom_aie_branch_tail_cycle(
          &program->issue, &jump, iree_max(first, program->first_movable_cycle),
          retire, window, cycle);
      if (earlier < cycle) {
        const loom_aie4_cycle_t transfer = program->cycles[cycle];
        memmove(&program->cycles[earlier + 1], &program->cycles[earlier],
                (cycle - earlier) * sizeof(*program->cycles));
        program->cycles[earlier] = transfer;
        cycle = earlier;
        program->end = cycle + window;
      }
    }
    layout->jump_cycles[i] = cycle;
    first = program->end;
  }
  return iree_ok_status();
}

// A jump destination starts a fetch group. Replace trailing idle cycles with
// wide idle packets, adding cycles only if the predecessor has too few.
static void loom_aie4_begin_block(loom_aie4_core_program_t* program,
                                  loom_aie4_block_t* previous, uint32_t first) {
  loom_aie4_block_t* layout = previous + 1;
  uint32_t address = loom_aie4_position(program);
  const uint32_t padding = (0u - address) & (LOOM_AIE4_FETCH_BYTES - 1);
  if (layout->aligned && padding) {
    // |first| also excludes a closed call window. The generated idle forms
    // cover any remaining gap in at most two packets.
    const uint32_t idle = program->end - iree_max(first, program->count);
    const uint32_t width = padding + (idle ? sizeof(kNop) : 0);
    const uint8_t packets =
        kIdlePackets[width / sizeof(kNop)].length == width ? 1 : 2;
    const uint32_t added = packets - iree_min(idle, (uint32_t)packets);
    previous->drain_cycles = packets;
    program->end += added;
    program->extra_bytes += padding - added * sizeof(kNop);
    address += padding;
  }
  layout->address = address;
  layout->first_cycle = program->end;
}

// The preceding block drains before writing LS, LE and finally LC. These
// fixed packets have no operands in the allocated register banks. Account
// for their size here and schedule the body once, for any trip count.
static void loom_aie4_begin_loop(loom_aie4_core_program_t* program,
                                 loom_aie4_block_t* body,
                                 loom_aie4_loop_issue_t* loop) {
  program->loop = loop;
  loop->first_cycle = program->end;
  loop->occupied_cycles = 0;
  loop->access_count = 0;
  const uint32_t position = loom_aie4_position(program);
  body->address = (uint32_t)iree_host_align(position + sizeof(kLoopSetup),
                                            LOOM_AIE4_FETCH_BYTES);
  body->first_cycle = program->end;
  program->extra_bytes += body->address - position;
}

// Spend alignment bytes on an existing idle cycle, preserving issue times.
static loom_aie4_idle_packet_t loom_aie4_widen_idle(uint32_t* padding) {
  const loom_aie4_idle_packet_t packet =
      kIdlePackets[1 + *padding / sizeof(kNop)];
  *padding -= packet.length - sizeof(kNop);
  return packet;
}

// The last useful instruction group can occupy LE if it repeats safely
// at its issued period and the preceding packets can fill the alignment
// gap. Leave the drain at the original cycles on the fallthrough path.
static bool loom_aie4_try_fill_loop_end(loom_aie4_core_program_t* program,
                                        loom_aie4_block_t* body,
                                        uint32_t trip_count,
                                        uint32_t ready_cycle) {
  const uint32_t issued = program->count;
  if (issued <= body->first_cycle + LOOM_AIE4_LOOP_SETUP_DISTANCE ||
      issued < ready_cycle) {
    return false;
  }
  const uint32_t period = issued - body->first_cycle;
  loom_aie4_cycle_t* last = &program->cycles[issued - 1];
  const uint32_t length = kFormats[last->format].length;
  const uint32_t address =
      issued * sizeof(kNop) + program->extra_bytes - length;
  const uint32_t padding = (0u - address) & (LOOM_AIE4_FETCH_BYTES - 1);
  const loom_aie4_loop_issue_t* loop = program->loop;
  uint32_t remaining = padding;
  for (uint32_t idle = period - loop->occupied_cycles; idle && remaining;
       --idle) {
    loom_aie4_widen_idle(&remaining);
  }
  if (remaining) {
    return false;
  }

  // Semantic publication order need not match issue order. Every concrete
  // binding within the maximum overlap was captured at admission.
  const uint32_t end =
      loom_aie_loop_overlap_end(&program->issue, period, trip_count);
  for (uint32_t i = 0; i < loop->access_count; ++i) {
    const loom_aie4_loop_access_t* access = &loop->accesses[i];
    const uint32_t cycle = body->first_cycle + access->cycle;
    if (cycle >= end) {
      continue;
    }
    const loom_low_physical_instruction_t instruction = {
        .descriptor_ordinal = access->ordinal,
        .schedule_class_row_id = access->schedule_class_row_id,
        .physical_registers = access->registers,
    };
    if (!loom_aie_loop_instruction_can_repeat(&program->issue, period,
                                              trip_count, cycle, &instruction,
                                              NULL, 0)) {
      return false;
    }
  }

  // The generator proves that every legal slot union has a full-width
  // packet. Give its unused slots their own native NOPs.
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(kLoopFormats); ++i) {
    if ((last->mask & kLoopFormats[i].mask) == last->mask) {
      last->format = kLoopFormats[i].format;
      break;
    }
  }
  for (uint32_t i = 0; i < LOOM_AIE4_SLOT_COUNT; ++i) {
    if (!(last->mask & (1u << i))) {
      last->slots[i] = kSlotNops[i];
    }
  }
  body->idle_padding = (uint8_t)padding;
  body->loop_end_address = address + padding;
  program->extra_bytes += padding + LOOM_AIE4_FETCH_BYTES - length;
  return true;
}

// Keep the continuation outside the LE fetch group. Four packets must
// separate LC from LE even when LS immediately follows the setup.
static void loom_aie4_end_loop(loom_aie4_core_program_t* program,
                               loom_aie4_block_t* header, uint32_t ready_cycle,
                               uint32_t minimum_end) {
  loom_aie4_block_t* body = &header[1];
  if (!loom_aie4_try_fill_loop_end(program, body, header->trip_count,
                                   ready_cycle)) {
    program->end = iree_max(
        program->end, body->first_cycle + LOOM_AIE4_LOOP_SETUP_DISTANCE + 1);
    // A partial fetch group fits in two idle packets. Those packets and
    // the full group at LE can cover up to three required drain cycles.
    const uint32_t issued = iree_max(program->count, body->first_cycle);
    body->drain_cycles = (uint8_t)iree_min(program->end - issued, 3u);
    const uint32_t position = loom_aie4_position(program);
    body->loop_end_address = (uint32_t)iree_host_align(
        position - (body->drain_cycles ? sizeof(kNop) : 0),
        LOOM_AIE4_FETCH_BYTES);
    program->extra_bytes +=
        body->loop_end_address + LOOM_AIE4_FETCH_BYTES - position;
  }
  // Keep incoming jumps far enough from LE. Extra groups before LS run
  // once on entry. The straight-line body has no branch fixups.
  const uint32_t gap =
      (uint32_t)iree_host_align(iree_max(body->loop_end_address, minimum_end),
                                LOOM_AIE4_FETCH_BYTES) -
      body->loop_end_address;
  body->address += gap;
  body->loop_end_address += gap;
  program->extra_bytes += gap;
  program->loop = NULL;
}

static void loom_aie4_write_loop(uint8_t* data, const loom_aie4_block_t* header,
                                 uint32_t base) {
  const uint32_t values[] = {base + header[1].address,
                             base + header[1].loop_end_address,
                             header->trip_count};
  uint64_t packets[IREE_ARRAYSIZE(kLoopSetup)];
  memcpy(packets, kLoopSetup, sizeof(packets));
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(kLoopFixups); ++i) {
    const loom_aie4_loop_fixup_t fixup = kLoopFixups[i];
    packets[fixup.packet] |= loom_aie_instruction_bits(
        fixup.placement, values[fixup.packet] >> fixup.shift);
  }
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(packets); ++i) {
    iree_unaligned_store_le_u64(data + i * sizeof(packets[0]), packets[i]);
  }
}

// Work backward so LE occupies one full packet. Leave at least one short
// NOP per remaining drain cycle and take the widest idle that still fits.
static void loom_aie4_write_padding(uint8_t* start, uint8_t* end,
                                    uint32_t drain_cycles) {
  while (end > start) {
    if (drain_cycles) {
      --drain_cycles;
    }
    const uint32_t available =
        (uint32_t)(end - start) - drain_cycles * sizeof(kNop);
    const loom_aie4_idle_packet_t packet =
        kIdlePackets[iree_min(available, LOOM_AIE4_FETCH_BYTES) / sizeof(kNop)];
    end -= packet.length;
    memcpy(end, kPadding + packet.offset, packet.length);
  }
}

// All local branches, calls and data moves retain a zero address field
// until their destinations have been placed.
static void loom_aie4_resolve_address(const loom_low_descriptor_set_t* set,
                                      loom_aie4_cycle_t* cycle,
                                      uint32_t ordinal, uint32_t address) {
  const loom_low_descriptor_layout_t* layout =
      loom_low_descriptor_layout(set, &set->descriptors[ordinal]);
  cycle->slots[kForms[ordinal].slot] |= loom_aie_instruction_immediate_bits(
      set, &set->immediates[layout->immediate_start], address);
}

static void loom_aie4_resolve_jumps(const loom_low_descriptor_set_t* set,
                                    const loom_aie4_block_t* blocks,
                                    uint32_t count, uint32_t base,
                                    loom_aie4_cycle_t* cycles) {
  for (uint32_t b = 0; b < count; ++b) {
    const loom_aie4_block_t* block = &blocks[b];
    for (uint8_t i = 0; i < block->branches.count; ++i) {
      const loom_aie_branch_t branch = block->branches.values[i];
      loom_aie4_resolve_address(
          set, &cycles[block->jump_cycles[i]], branch.descriptor_ordinal,
          base + blocks[branch.target_block_index].address);
    }
  }
}

// Preserve the Low dependency graph while replacing the provisional resource
// reservations with the exact ports selected by physical allocation.
static iree_status_t loom_aie4_layout_function(
    const loom_target_emit_request_t* request, const loom_op_t* function,
    const loom_low_emission_frame_t* frame,
    const loom_xdna_tile_memory_facts_t* memory, bool allow_counted_loops,
    iree_arena_allocator_t* frame_arena, loom_aie4_function_t* native) {
  const uint32_t capacity = memory->program_capacity;
  uint32_t bases[LOOM_STORAGE_SPACE_COUNT_];
  const iree_host_size_t calls =
      frame->schedule.requirements.call_boundaries.count;
  const bool save_link = !native->entry && calls != 0;
  loom_xdna_tile_memory_facts_t storage = *memory;
  if (save_link) {
    if (storage.local_capacity < sizeof(uint32_t)) {
      return loom_aie4_bad_worker(
          request, function,
          IREE_SV("space for a saved call link in tile SRAM"));
    }
    storage.local_capacity =
        (storage.local_capacity - sizeof(uint32_t)) & ~UINT32_C(3);
  }
  const uint32_t link_address =
      storage.local_load_base + storage.local_capacity;
  if (!loom_aie4_place_storage(&storage,
                               &frame->schedule.requirements.storage_layout,
                               bases, &native->resident_capacity)) {
    return loom_aie4_bad_worker(
        request, function, IREE_SV("local reservations that fit in tile SRAM"));
  }
  iree_arena_allocator_t* arena = request->scratch_arena;
  const loom_cfg_loop_nest_t* nest = &frame->schedule.loop_nest;
  iree_arena_checkpoint_t checkpoint;
  if (allow_counted_loops && nest->loop_count) {
    checkpoint = iree_arena_checkpoint_save(arena);
  }
  const loom_low_descriptor_set_t* set = frame->target.descriptor_set;
  const uint32_t block_count = (uint32_t)frame->schedule.block_count;
  loom_aie4_block_t* blocks = native->small_blocks;
  memset(blocks, 0, sizeof(native->small_blocks));
  if (block_count > 1) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, block_count + 1, sizeof(*blocks), (void**)&blocks));
    memset(blocks, 0, (block_count + 1) * sizeof(*blocks));
  }
  if (calls) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, calls, sizeof(*native->calls), (void**)&native->calls));
  }
  native->call_count = 0;
  bool has_counted_loop = false;
  if (allow_counted_loops) {
    uint8_t* calls_in_block = NULL;
    if (calls && nest->loop_count) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate(frame_arena, block_count,
                                               (void**)&calls_in_block));
      memset(calls_in_block, 0, block_count);
      for (iree_host_size_t i = 0; i < calls; ++i) {
        const loom_op_t* call =
            frame->schedule.requirements.call_boundaries.calls[i];
        calls_in_block[call->parent_block->region_index] = 1;
      }
    }
    for (iree_host_size_t i = 0; i < nest->loop_count; ++i) {
      const loom_aie_counted_loop_t loop =
          loom_aie_select_counted_loop(&frame->schedule, &nest->loops[i]);
      if (loop.trip_count &&
          !(calls_in_block && calls_in_block[loop.body_block_index])) {
        blocks[loop.header_block_index].trip_count = loop.trip_count;
        has_counted_loop = true;
      }
    }
  }
  const loom_op_t* unsupported =
      loom_aie4_select_edges(&frame->schedule, blocks);
  if (unsupported) {
    return loom_aie4_bad_worker(
        request, unsupported,
        IREE_SV("a direct branch, conditional branch or return"));
  }
  loom_aie4_loop_issue_t loop;
  loom_aie4_core_program_t program = {
      .frame = frame,
      .arena = arena,
      .writes = native->entry ? NULL : &native->writes};
  IREE_RETURN_IF_ERROR(loom_low_physical_issue_initialize(
      &frame->schedule, frame_arena, &program.issue));
  if (save_link) {
    IREE_RETURN_IF_ERROR(
        loom_aie4_transfer_link(&program, link_address, false));
  }
  bool accepted = true;
  uint32_t first = program.end;
  IREE_RETURN_IF_ERROR(loom_aie4_issue_moves(
      request, function, &program, frame->allocation.entry_moves.moves, &first,
      &accepted));
  if (!accepted) {
    return iree_ok_status();
  }
  uint32_t minimum_loop_end =
      blocks[0].aligned ? LOOM_AIE4_JUMP_TO_LOOP_END_BYTES : 0;
  const uint32_t packets = loom_low_packet_count(&frame->schedule);
  for (uint32_t i = blocks[0].branches.folded_compare; i < packets; ++i) {
    if (loom_aie4_position(&program) > capacity) {
      break;
    }
    const loom_low_packet_view_t packet =
        loom_low_packet_at(&frame->schedule, i);
    const loom_op_t* op = packet.node->op;
    uint32_t cycle = iree_max(
        first, loom_low_physical_issue_source_ready_cycle(&program.issue, i));
    if (packet.descriptor) {
      native->cascade |= kForms[packet.descriptor_ordinal].cascade;
      IREE_RETURN_IF_ERROR(loom_aie4_issue_packet(&program, &packet, &cycle));
      loom_low_physical_issue_commit_source(&program.issue, i, cycle);
      continue;
    }
    if (loom_low_storage_reserve_isa(op) || loom_low_storage_view_isa(op) ||
        loom_low_packet_is_compile_time_only(&packet)) {
      loom_low_physical_issue_commit_source(&program.issue, i, cycle);
      continue;
    }
    if (loom_low_storage_address_isa(op)) {
      const loom_low_allocation_assignment_t* assignment =
          loom_low_packet_result_assignment(&frame->allocation, &packet, 0);
      if (assignment->descriptor_reg_class_id !=
              AIE4_CORE_REG_CLASS_ID_AIE4_P ||
          assignment->location_count != 1) {
        return loom_aie4_bad_worker(
            request, op, IREE_SV("one pointer register for a local address"));
      }
      IREE_RETURN_IF_ERROR(loom_aie4_issue_address(
          &program, op, bases, (uint16_t)assignment->location_base, &cycle));
      loom_low_physical_issue_commit_source(&program.issue, i, cycle);
      continue;
    }
    const bool view = loom_low_slice_isa(op) || loom_low_concat_isa(op) ||
                      loom_low_move_isa(op) || loom_low_copy_isa(op);
    if (view || loom_low_br_isa(op)) {
      const loom_low_move_range_t moves =
          loom_aie4_moves(&frame->allocation, &packet);
      IREE_RETURN_IF_ERROR(loom_aie4_issue_moves(request, op, &program, moves,
                                                 &cycle, &accepted));
      if (!accepted) {
        return iree_ok_status();
      }
      if (view) {
        loom_low_physical_issue_commit_source(&program.issue, i, cycle);
        continue;
      }
    }
    if (loom_low_func_call_isa(op)) {
      const loom_low_allocation_call_moves_t* transport =
          loom_low_allocation_find_call_moves_by_source_ordinal(
              &frame->allocation, packet.node_index);
      IREE_RETURN_IF_ERROR(loom_aie4_issue_moves(request, op, &program,
                                                 transport->arguments.moves,
                                                 &cycle, &accepted));
      if (!accepted) {
        return iree_ok_status();
      }
      // A callee owns the tile until RET. End all caller work before transfer,
      // then start a new register/resource timeline for its continuation.
      cycle = iree_max(
          program.end,
          (uint32_t)loom_low_physical_issue_quiescent_cycle(&program.issue));
      const uint16_t lr = LOOM_AIE4_LINK_REGISTER;
      IREE_RETURN_IF_ERROR(loom_aie4_issue(
          &program, AIE4_CORE_DESCRIPTOR_REF_CORE_JUMP_LINK, &lr, 0, &cycle));
      // The return PC is captured after five delay slots and must start a
      // fetch group. Widen those idle packets while keeping their cycle count.
      const uint32_t continuation_cycle =
          cycle + 1 +
          kForms[AIE4_CORE_DESCRIPTOR_REF_CORE_JUMP_LINK].delay_slots;
      const uint32_t continuation_address =
          loom_aie4_position(&program) -
          (program.end - continuation_cycle) * sizeof(kNop);
      const uint8_t padding =
          (uint8_t)((0u - continuation_address) & (LOOM_AIE4_FETCH_BYTES - 1));
      program.cycles[cycle].return_padding = padding;
      program.extra_bytes += padding;
      native->calls[native->call_count++] = (loom_aie4_call_site_t){
          .symbol = loom_low_func_call_callee(op).symbol_id, .cycle = cycle};
      loom_low_physical_issue_reset_execution_state(&program.issue);
      first = cycle = program.end;
      IREE_RETURN_IF_ERROR(loom_aie4_issue_moves(
          request, op, &program, transport->results.moves, &cycle, &accepted));
      if (!accepted) {
        return iree_ok_status();
      }
      loom_low_physical_issue_commit_source(&program.issue, i, cycle);
      continue;
    }
    if (loom_low_return_isa(op)) {
      const loom_low_allocation_exit_moves_t* transport =
          loom_low_allocation_find_exit_moves_by_source_ordinal(
              &frame->allocation, packet.node_index);
      if (transport) {
        IREE_RETURN_IF_ERROR(loom_aie4_issue_moves(request, op, &program,
                                                   transport->results.moves,
                                                   &cycle, &accepted));
        if (!accepted) {
          return iree_ok_status();
        }
      }
    }
    // Edge selection has already admitted each block's terminator.
    if (!iree_any_bit_set(packet.node->traits, LOOM_TRAIT_TERMINATOR)) {
      return loom_aie4_bad_worker(request, op,
                                  IREE_SV("a closed native AIE4 worker"));
    }
    const uint32_t b = packet.node->block_index;
    const loom_aie_branches_t* branches = &blocks[b].branches;
    uint16_t predicate = 0;
    if (branches->count &&
        branches->values[0].descriptor_ordinal != kBranches.direct) {
      const loom_low_allocation_assignment_t* assignment =
          loom_low_allocation_assignment_for_value_ordinal(
              &frame->allocation, branches->condition_value_ordinal, NULL);
      if (assignment->location_count != 1 ||
          loom_aie4_move_descriptor(assignment->descriptor_reg_class_id) !=
              AIE4_CORE_DESCRIPTOR_REF_CORE_COPY_R) {
        return loom_aie4_bad_worker(request, op,
                                    IREE_SV("a scalar word branch condition"));
      }
      predicate = loom_low_descriptor_set_physical_register_candidate(
          set, assignment->descriptor_reg_class_id,
          (uint16_t)assignment->location_base);
    }
    program.end = iree_max(program.end, cycle);
    IREE_RETURN_IF_ERROR(
        loom_aie4_end_block(&program, &blocks[b], first, predicate));
    if (b && blocks[b - 1].trip_count) {
      loom_aie4_end_loop(&program, &blocks[b - 1], cycle, minimum_loop_end);
    }
    loom_aie4_begin_block(&program, &blocks[b], first);
    // A jump may enter a target from anywhere or fall through its delay
    // slots. Count the guaranteed instruction bytes from that boundary.
    if (blocks[b].branches.count || blocks[b + 1].aligned) {
      minimum_loop_end =
          blocks[b + 1].address + LOOM_AIE4_JUMP_TO_LOOP_END_BYTES;
    }
    if (blocks[b + 1].trip_count) {
      i += frame->schedule.blocks[b + 1].scheduled_node_count;
      loom_aie4_begin_loop(&program, &blocks[b + 2], &loop);
    } else {
      i += blocks[b + 1].branches.folded_compare;
    }
    first = program.end;
  }
  if (save_link) {
    IREE_RETURN_IF_ERROR(loom_aie4_transfer_link(&program, link_address, true));
    program.end = iree_max(
        program.end,
        (uint32_t)loom_low_physical_issue_quiescent_cycle(&program.issue));
  }
  const iree_host_size_t size =
      iree_host_align(loom_aie4_position(&program) +
                          (native->entry ? sizeof(kTail) : sizeof(kReturn)),
                      LOOM_AIE4_FETCH_BYTES);
  if (size > capacity) {
    // Fetch-group padding can make a counted loop larger than its branches.
    // Discard this layout and use the same Low schedule and register
    // allocation for a single layout with ordinary branches.
    if (has_counted_loop) {
      iree_arena_checkpoint_restore(&checkpoint);
      return loom_aie4_layout_function(request, function, frame, memory, false,
                                       frame_arena, native);
    }
    return loom_aie_report_program_overflow(
        request->module, function, size, capacity, request->diagnostic_emitter);
  }
  native->blocks = blocks;
  native->block_count = block_count;
  native->cycles = program.cycles;
  native->data_sites = program.data_sites;
  native->cycle_count = program.count;
  native->end_cycle = program.end;
  native->tail_address = loom_aie4_position(&program);
  native->length = (uint32_t)size;
  return iree_ok_status();
}

static void loom_aie4_write_function(const loom_aie4_link_t* link,
                                     const loom_aie4_function_t* native,
                                     uint8_t* data) {
  const loom_low_descriptor_set_t* set = loom_aie4_core_descriptor_set();
  const loom_aie4_block_t* blocks = native->blocks;
  const uint32_t block_count = native->block_count;
  loom_aie4_cycle_t* cycles = native->cycles;
  loom_aie4_resolve_jumps(set, blocks, block_count, native->address, cycles);
  for (uint32_t i = 0; i < native->call_count; ++i) {
    const loom_aie4_call_site_t site = native->calls[i];
    loom_aie4_resolve_address(set, &cycles[site.cycle],
                              AIE4_CORE_DESCRIPTOR_REF_CORE_JUMP_LINK,
                              loom_aie4_callee(link, site.symbol)->address);
  }
  uint8_t* cursor = data;
  for (uint32_t b = 0; b <= block_count; ++b) {
    if (blocks[b].trip_count) {
      loom_aie4_write_loop(cursor, &blocks[b], native->address);
      cursor += sizeof(kLoopSetup);
    }
    const uint32_t end_cycle =
        b == block_count ? native->end_cycle
                         : blocks[b + 1].first_cycle - blocks[b].drain_cycles;
    uint32_t padding = blocks[b].idle_padding;
    for (uint32_t i = blocks[b].first_cycle; i < end_cycle; ++i) {
      if (i >= native->cycle_count || !cycles[i].mask) {
        if (padding) {
          const loom_aie4_idle_packet_t packet = loom_aie4_widen_idle(&padding);
          memcpy(cursor, kPadding + packet.offset, packet.length);
          cursor += packet.length;
          continue;
        }
        memcpy(cursor, kNop, sizeof(kNop));
        cursor += sizeof(kNop);
        continue;
      }
      const loom_aie4_format_t format = kFormats[cycles[i].format];
      loom_aie_bundle_pack(format.fixed, sizeof(format.fixed),
                           &kWindows[format.start], format.count,
                           cycles[i].slots, cursor);
      cursor += format.length;
      if (cycles[i].return_padding) {
        uint32_t delay_padding = cycles[i].return_padding;
        const uint8_t delay =
            kForms[AIE4_CORE_DESCRIPTOR_REF_CORE_JUMP_LINK].delay_slots;
        for (uint8_t j = 0; j < delay; ++j) {
          const loom_aie4_idle_packet_t idle =
              loom_aie4_widen_idle(&delay_padding);
          memcpy(cursor, kPadding + idle.offset, idle.length);
          cursor += idle.length;
        }
        i += delay;
      }
    }
    uint8_t* next = data + (b == block_count ? native->tail_address
                                             : blocks[b + 1].address);
    if (cursor != next) {
      loom_aie4_write_padding(cursor, next, blocks[b].drain_cycles);
      cursor = next;
    }
  }
  const uint32_t tail_length = native->entry ? sizeof(kTail) : sizeof(kReturn);
  memcpy(cursor, native->entry ? kTail : kReturn, tail_length);
  cursor += tail_length;
  for (; cursor < data + native->length; cursor += sizeof(kNop)) {
    memcpy(cursor, kNop, sizeof(kNop));
  }
}

// The worker layout assigns ordinary private reservations, including spills,
// disjoint SRAM below its callees. No stack adjustment is needed at calls.
static iree_status_t loom_aie4_plan_spills(
    void* user_data, const loom_low_allocation_table_t* table,
    const loom_low_allocation_spill_plan_t* spill_plans,
    iree_host_size_t spill_plan_count,
    const loom_low_spill_materialization_plan_t* materialization_plan,
    iree_arena_allocator_t* arena, iree_diagnostic_emitter_t emitter,
    bool* out_accepted,
    loom_low_spill_materialization_traffic_plan_t* out_plan) {
  (void)user_data;
  (void)spill_plan_count;
  (void)emitter;
  static const loom_aie_spill_set_t kPrivate = {
      .class_recipes = kSpillClassRecipes,
      .recipes = kSpillRecipes,
      .pieces = kSpillPieces,
      .pointer_class = AIE4_CORE_REG_CLASS_ID_AIE4_P,
  };
  *out_accepted = true;
  return loom_aie_spill_plan_native(&kPrivate, NULL, table, spill_plans,
                                    materialization_plan, arena, out_plan);
}

static iree_status_t loom_aie4_prepare_function(
    const loom_target_emit_request_t* request, loom_xdna_sources_t* sources,
    const loom_op_t* run, loom_symbol_id_t symbol,
    const loom_xdna_tile_memory_facts_t* memory, loom_aie4_link_t* link,
    iree_arena_allocator_t* frame_arena, uint16_t index) {
  loom_aie4_function_t* native = &link->functions[index];
  loom_target_compile_report_t* report =
      link->reports ? &link->reports[index].frame : NULL;
  loom_module_t* module = request->module;
  loom_op_t* function = module->symbols.entries[symbol].defining_op;
  if (!function || !loom_low_func_def_isa(function)) {
    return loom_aie4_bad_worker(request, run,
                                IREE_SV("a defined Low core function"));
  }
  const loom_target_function_version_t* version =
      loom_target_function_version_snapshot_at(&sources->versions, symbol);
  loom_low_resolved_target_t target;
  IREE_RETURN_IF_ERROR(loom_low_resolve_function_target(
      module, &sources->symbols, function,
      version ? version->function_target_facts : NULL,
      request->low_descriptor_registry, request->diagnostic_emitter, &target));
  if (!target.descriptor_set) {
    return iree_ok_status();
  }
  const loom_block_t* entry =
      loom_region_const_entry_block(loom_low_func_def_body(function));
  if (target.descriptor_set->stable_id != AIE4_CORE_DESCRIPTOR_SET_ID ||
      (loom_low_func_def_has_abi(function) &&
       loom_low_func_def_abi(function) != LOOM_TARGET_ABI_OBJECT_FUNCTION) ||
      (native->entry && (entry->arg_count || function->result_count))) {
    return loom_aie4_bad_worker(request, function,
                                IREE_SV("a module-local AIE4 core function and "
                                        "a parameterless worker entry"));
  }
  bool accepted = true;
  const loom_call_graph_node_t* node =
      link->graph ? loom_call_graph_node(link->graph, symbol) : NULL;
  if (!native->entry) {
    IREE_RETURN_IF_ERROR(loom_aie4_prepare_abi(
        request, function, native, node->callee_count != 0, &accepted));
    if (!accepted) {
      return iree_ok_status();
    }
  }
  loom_xdna_tile_memory_facts_t storage = *memory;
  if (node) {
    for (uint16_t i = 0; i < node->callee_count; ++i) {
      const loom_aie4_function_t* child =
          loom_aie4_callee(link, node->callees[i]);
      if (!child) {
        return loom_aie4_bad_worker(
            request, function, IREE_SV("defined module-local helper calls"));
      }
      storage.local_capacity =
          iree_min(storage.local_capacity, child->resident_capacity);
      if (!native->entry) {
        for (iree_host_size_t j = 0; j < IREE_ARRAYSIZE(native->writes.words);
             ++j) {
          native->writes.words[j] |= child->writes.words[j];
        }
      }
    }
  }
  loom_low_planning_statistics_t statistics;
  const loom_low_emission_frame_options_t options = {
      .resolved_target = &target,
      .descriptor_registry = request->low_descriptor_registry,
      .memory_accesses = version ? version->memory_accesses : NULL,
      .loop_execution = version ? version->loop_execution : NULL,
      .emitter = request->diagnostic_emitter,
      .schedule_strategy = LOOM_LOW_SCHEDULE_STRATEGY_RESOURCE_STALL,
      .schedule_flags =
          LOOM_LOW_SCHEDULE_FLAG_RETAIN_DEPENDENCY_INDEX |
          loom_target_compile_report_required_schedule_flags(report),
      .statistics = report ? &statistics : NULL,
      .allocation_entry_locations = native->abi.arguments,
      .allocation_entry_location_count = native->abi.argument_count,
      .allocation_exit_locations = native->abi.results,
      .allocation_exit_location_count = native->abi.result_count,
      .call_contracts = {.query = link->graph ? loom_aie4_call_contract : NULL,
                         .user_data = link},
  };
  const loom_low_emission_frame_spill_free_options_t repair = {
      .schedule_policy = LOOM_LOW_SPILL_SCHEDULE_COMPARE_TRAFFIC,
      .materialization_options =
          {
              .has_supported_storage_spaces = true,
              .supported_storage_spaces = LOOM_LOW_STORAGE_SPACE_SET_PRIVATE,
              .plan_traffic = loom_aie4_plan_spills,
              .record_materialized_spills =
                  loom_target_compile_report_wants_details(
                      report, LOOM_TARGET_COMPILE_REPORT_DETAIL_SPILL_ROWS),
          },
  };
  loom_low_emission_frame_t frame;
  IREE_RETURN_IF_ERROR(loom_low_emission_frame_build_spill_free(
      module, function, &options, &repair, frame_arena, &frame, &accepted));
  if (report) {
    loom_target_compile_report_record_low_planning(report, &statistics);
    IREE_RETURN_IF_ERROR(loom_target_compile_report_record_low_frame_result(
        report, &frame, accepted));
  }
  if (!accepted) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_aie4_layout_function(
      request, function, &frame, &storage, true, frame_arena, native));
  if (native->data_sites) {
    IREE_RETURN_IF_ERROR(loom_low_read_only_data_builder_extend(
        &link->data, &frame.schedule.requirements.read_only_data,
        request->scratch_arena));
  }
  if (!native->entry && native->length) {
    IREE_RETURN_IF_ERROR(loom_aie4_call_clobbers(
        &native->writes, request->scratch_arena, &native->abi.clobbers));
  }
  return iree_ok_status();
}

// One compiled image owns one entry row, regardless of how many tiles install
// it. Its helpers contribute their resident code once and their dynamic mix
// for each invocation reachable from the entry.
static iree_status_t loom_aie4_record_worker_report(
    const loom_aie4_link_t* link, uint16_t count, bool emitted,
    loom_target_compile_report_t* report) {
  if (!emitted) {
    // A later rejection can follow several successful allocations. Their rows
    // remain useful, but this program has no executable entry or call totals.
    for (uint16_t i = 0; i < count; ++i) {
      const loom_target_compile_report_t* frame = &link->reports[i].frame;
      if (frame->detail_flags) {
        IREE_RETURN_IF_ERROR(
            loom_target_compile_report_merge_evidence(report, frame));
      }
    }
    return iree_ok_status();
  }
  loom_target_compile_report_t* entry = &link->reports[0].frame;
  if (count > 1) {
    const loom_call_graph_t* graph = link->graph;
    link->reports[0].invocations.invocation_count = 1;
    for (iree_host_size_t i = graph->components.count; i > 0; --i) {
      const uint16_t index = graph->components.values[i - 1].nodes[0];
      loom_aie4_function_report_t* caller = &link->reports[index];
      for (const loom_target_compile_report_vec_t* vec =
               caller->frame.call_edge_rows.head;
           vec; vec = vec->next) {
        const loom_target_compile_report_call_edge_t* edges =
            loom_target_compile_report_vec_const_rows(vec);
        for (iree_host_size_t j = 0; j < vec->count; ++j) {
          const loom_call_graph_node_t* callee =
              loom_call_graph_node(graph, edges[j].callee.symbol_id);
          loom_target_compile_report_accumulate_call_invocations(
              &caller->invocations, &edges[j],
              &link->reports[callee - graph->nodes].invocations);
        }
      }
      if (index != 0) {
        IREE_RETURN_IF_ERROR(loom_target_compile_report_merge_function_evidence(
            entry, &caller->frame, &caller->invocations));
      }
    }
  }
  return loom_target_compile_report_record_entry_report(report, entry);
}

// Place definitions below all reachable frames, packing each bank from
// its high end. A bank exclusion applies only to the current definition.
// Later tables can still occupy the free prefix of either bank.
static bool loom_aie4_place_data(const loom_xdna_tile_memory_facts_t* memory,
                                 const loom_low_read_only_data_set_t* data,
                                 loom_aie4_worker_data_t* placements,
                                 uint32_t* capacity) {
  const uint32_t bank_bytes = memory->local_capacity / memory->bank_count;
  uint32_t ends[LOOM_AIE4_CORE_BANK_COUNT];
  for (uint32_t bank = 0; bank < memory->bank_count; ++bank) {
    // The controller installs whole words, including a short final word.
    ends[bank] = iree_min((bank + 1) * bank_bytes, *capacity) & ~UINT32_C(3);
  }
  for (uint32_t i = 0; i < data->count; ++i) {
    const loom_low_read_only_data_requirement_t* item = &data->values[i];
    bool excluded[LOOM_AIE4_CORE_BANK_COUNT] = {false};
    for (iree_host_size_t j = 0; j < item->bank_conflicts.count; ++j) {
      const uint32_t other =
          loom_low_read_only_data_ordinal(data, item->bank_conflicts.values[j]);
      if (other >= i || !placements[other].contents.data_length) {
        continue;
      }
      const uint32_t first = placements[other].offset;
      const uint32_t last =
          first + (uint32_t)placements[other].contents.data_length - 1;
      for (uint32_t bank = first / bank_bytes; bank <= last / bank_bytes;
           ++bank) {
        excluded[bank] = true;
      }
    }

    const iree_host_size_t length = item->contents.data_length;
    const uint64_t alignment = iree_max(item->minimum_alignment, 4);
    const bool single_bank = item->bank_conflicts.count && length <= bank_bytes;
    uint32_t end = 0;
    bool placed = false;
    for (uint32_t b = memory->bank_count; b > 0; --b) {
      const uint32_t bank = b - 1;
      const uint32_t begin = bank * bank_bytes;
      if (excluded[bank]) {
        end = 0;
        continue;
      }
      // Adjacent free banks can hold a single larger constant. Any used
      // suffix interrupts that contiguous span.
      if (single_bank || !end || ends[bank] != b * bank_bytes) {
        end = ends[bank];
      }
      if (end < begin || length > end - begin) {
        continue;
      }
      const uint64_t address =
          ((uint64_t)memory->local_load_base + end - length) & ~(alignment - 1);
      if (address < (uint64_t)memory->local_load_base + begin) {
        continue;
      }
      const uint32_t offset = (uint32_t)(address - memory->local_load_base);
      placements[i] = (loom_aie4_worker_data_t){.contents = item->contents,
                                                .offset = offset};
      if (length) {
        ends[bank] = offset;
        for (uint32_t next = b; next * bank_bytes < offset + length; ++next) {
          ends[next] = next * bank_bytes;
        }
        *capacity = iree_min(*capacity, offset);
      }
      placed = true;
      break;
    }
    if (!placed) {
      return false;
    }
  }
  return true;
}

static iree_status_t loom_aie4_emit_linked_worker(
    const loom_target_emit_request_t* request, loom_xdna_sources_t* sources,
    const loom_op_t* run, loom_symbol_id_t symbol,
    const loom_xdna_tile_memory_facts_t* memory, loom_aie4_link_t* link,
    uint16_t count, iree_arena_allocator_t* image_arena,
    loom_aie4_worker_image_t* image) {
  uint32_t length = 0;
  if (link->graph) {
    for (iree_host_size_t i = 0; i < link->graph->components.count; ++i) {
      const loom_scc_t* component = &link->graph->components.values[i];
      const uint16_t index = component->nodes[0];
      const loom_symbol_id_t id = link->graph->nodes[index].symbol_id;
      if (component->is_cycle) {
        return loom_aie4_bad_worker(
            request, request->module->symbols.entries[id].defining_op,
            IREE_SV("an acyclic native helper call graph"));
      }
      // Callers only need the emitted layout and the published ABI. Release
      // each callee's schedule, allocation, and scoreboard before the next.
      iree_arena_allocator_t frame_arena;
      iree_arena_initialize(request->scratch_arena->block_pool, &frame_arena);
      iree_status_t status = loom_aie4_prepare_function(
          request, sources, run, id, memory, link, &frame_arena, index);
      iree_arena_deinitialize(&frame_arena);
      IREE_RETURN_IF_ERROR(status);
      if (!link->functions[index].length) {
        return iree_ok_status();
      }
    }
    // At most UINT16_MAX functions of at most 32 KiB each fit in this sum.
    for (uint16_t i = 0; i < count; ++i) {
      link->functions[i].address = length;
      length += link->functions[i].length;
    }
    if (length > memory->program_capacity) {
      return loom_aie_report_program_overflow(
          request->module, request->module->symbols.entries[symbol].defining_op,
          length, memory->program_capacity, request->diagnostic_emitter);
    }
  } else {
    IREE_RETURN_IF_ERROR(loom_aie4_prepare_function(request, sources, run,
                                                    symbol, memory, link,
                                                    request->scratch_arena, 0));
    length = link->functions[0].length;
    if (!length) {
      return iree_ok_status();
    }
  }
  const loom_low_read_only_data_set_t definitions =
      loom_low_read_only_data_builder_finish(&link->data);
  uint32_t available = link->functions[0].resident_capacity;
  loom_aie4_worker_data_t* placements = NULL;
  if (definitions.count) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(image_arena, definitions.count,
                                  sizeof(*placements), (void**)&placements));
    if (!loom_aie4_place_data(memory, &definitions, placements, &available)) {
      return loom_aie4_bad_worker(
          request, run,
          IREE_SV("worker constants and frames that fit in tile data memory"));
    }
  }
  uint8_t* data = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(image_arena, length, (void**)&data));
  memset(data, 0, length);
  uint8_t cascade = 0;
  for (uint16_t i = 0; i < count; ++i) {
    const loom_aie4_function_t* native = &link->functions[i];
    cascade |= native->cascade;
    for (const loom_aie4_data_site_t* site = native->data_sites; site;
         site = site->next) {
      const uint32_t ordinal =
          loom_low_read_only_data_ordinal(&definitions, site->symbol);
      loom_aie4_resolve_address(
          loom_aie4_core_descriptor_set(), &native->cycles[site->cycle],
          AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_LOCAL_ADDRESS,
          memory->local_load_base + placements[ordinal].offset);
    }
    loom_aie4_write_function(link, native, data + native->address);
  }
  *image = (loom_aie4_worker_image_t){
      .contents = iree_make_const_byte_span(data, length),
      .data = placements,
      .data_count = (uint32_t)definitions.count,
      .resident_capacity = available,
      .cascade = cascade};
  return iree_ok_status();
}

static iree_status_t loom_aie4_link_worker(
    const loom_target_emit_request_t* request, loom_xdna_sources_t* sources,
    const loom_op_t* run, loom_symbol_id_t symbol,
    const loom_xdna_tile_memory_facts_t* memory,
    iree_arena_allocator_t* image_arena, loom_aie4_worker_image_t* image) {
  loom_aie4_function_t one = {.entry = true};
  loom_aie4_link_t link = {.functions = &one};
  uint16_t count = 1;
  loom_call_graph_t graph;
  if (loom_module_has_low_internal_calls(request->module)) {
    const loom_call_graph_options_t options = {.roots = &symbol,
                                               .root_count = 1};
    IREE_RETURN_IF_ERROR(loom_call_graph_build(request->module, &options,
                                               request->scratch_arena, &graph));
    count = graph.node_count;
    if (!count) {
      return loom_aie4_bad_worker(request, run,
                                  IREE_SV("a defined Low core worker"));
    }
    if (count > 1) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          request->scratch_arena, count, sizeof(*link.functions),
          (void**)&link.functions));
      memset(link.functions, 0, count * sizeof(*link.functions));
    }
    link.functions[0].entry = true;
    link.graph = &graph;
  }
  if (request->compile_report) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(request->scratch_arena,
                                                   count, sizeof(*link.reports),
                                                   (void**)&link.reports));
    const iree_allocator_t allocator =
        iree_arena_allocator(request->scratch_arena);
    for (uint16_t i = 0; i < count; ++i) {
      loom_target_compile_report_initialize(allocator, &link.reports[i].frame);
      link.reports[i].frame.requested_detail_flags =
          request->compile_report->requested_detail_flags;
      link.reports[i].invocations =
          (loom_target_compile_report_function_merge_options_t){
              .has_exact_invocation_count = true};
    }
  }
  IREE_RETURN_IF_ERROR(loom_aie4_emit_linked_worker(
      request, sources, run, symbol, memory, &link, count, image_arena, image));
  return link.reports ? loom_aie4_record_worker_report(
                            &link, count, image->contents.data_length != 0,
                            request->compile_report)
                      : iree_ok_status();
}

iree_status_t loom_aie4_worker_image(
    const loom_target_emit_request_t* request, loom_aie4_workers_t* workers,
    const loom_op_t* run, loom_symbol_ref_t symbol,
    const loom_xdna_tile_memory_facts_t* memory,
    const loom_aie4_worker_image_t** out_image) {
  *out_image = NULL;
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
  loom_aie4_worker_image_t* image = &workers->images[symbol.symbol_id];
  if (!image->contents.data_length) {
    // Only the final packed image lives as long as the worker cache.
    iree_arena_allocator_t scratch;
    iree_arena_initialize(request->scratch_arena->block_pool, &scratch);
    loom_target_emit_request_t layout_request = *request;
    layout_request.scratch_arena = &scratch;
    iree_status_t status = loom_aie4_link_worker(
        &layout_request, workers->sources, run, symbol.symbol_id, memory,
        request->scratch_arena, image);
    iree_arena_deinitialize(&scratch);
    IREE_RETURN_IF_ERROR(status);
    if (!image->contents.data_length) {
      return iree_ok_status();
    }
  }
  *out_image = image;
  return iree_ok_status();
}
