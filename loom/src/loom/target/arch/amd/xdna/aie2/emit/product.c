// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/emit/product.h"

#include <string.h>

#include "iree/base/internal/math.h"
#include "iree/schemas/xdna_transaction.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/amd/xdna/aie2/call_abi.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/low_registry.h"
#include "loom/target/arch/amd/xdna/aie2/encoding/encoding.h"
#include "loom/target/arch/amd/xdna/aie2/facts.h"
#include "loom/target/arch/amd/xdna/aie2/machine/machine.h"
#include "loom/target/arch/amd/xdna/aie2/profile.h"
#include "loom/target/arch/amd/xdna/array/facts.h"
#include "loom/target/arch/amd/xdna/array/registers.h"
#include "loom/target/profile.h"

enum {
  LOOM_AIE2_PRODUCT_CORE_DONE_BIT = 1u << 20,
  LOOM_AIE2_PRODUCT_SHIM_MUX_DMA_SELECTION = 1,
};

static bool loom_aie2_product_issue(loom_aie2_product_issue_t* issue,
                                    loom_aie2_product_issue_kind_t kind,
                                    uint32_t ordinal, uint64_t actual,
                                    uint64_t minimum, uint64_t maximum) {
  if (issue) {
    *issue = (loom_aie2_product_issue_t){
        .kind = kind,
        .ordinal = ordinal,
        .actual = actual,
        .minimum = minimum,
        .maximum = maximum,
    };
  }
  return false;
}

static bool loom_aie2_symbol_equal(loom_symbol_ref_t lhs,
                                   loom_symbol_ref_t rhs) {
  return lhs.module_id == rhs.module_id && lhs.symbol_id == rhs.symbol_id;
}

static const loom_aie2_program_image_t* loom_aie2_find_program(
    const loom_aie2_program_set_t* programs, loom_symbol_ref_t entry) {
  if (!programs) {
    return NULL;
  }
  for (uint32_t i = 0; i < programs->program_count; ++i) {
    if (loom_aie2_symbol_equal(programs->programs[i].entry, entry)) {
      return &programs->programs[i];
    }
  }
  return NULL;
}

static iree_status_t loom_aie2_patch_code_target(uint8_t* code,
                                                 iree_host_size_t code_length,
                                                 uint32_t fixup_offset,
                                                 uint64_t target_address,
                                                 bool is_call) {
  if ((iree_host_size_t)fixup_offset >= code_length) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "AIE2 code fixup lies outside the program");
  }
  loom_aie2_decoded_bundle_t bundle;
  iree_host_size_t bundle_length = 0;
  IREE_RETURN_IF_ERROR(loom_aie2_encoding_decode_bundle_prefix(
      iree_make_const_byte_span(code + fixup_offset,
                                iree_min(code_length - fixup_offset, 16u)),
      &bundle, &bundle_length));
  loom_aie2_encoded_slot_t* branch_slot = NULL;
  for (uint8_t i = 0; i < bundle.slot_count; ++i) {
    if (bundle.slots[i].slot == LOOM_AIE2_SLOT_LNG) {
      branch_slot = &bundle.slots[i];
      break;
    }
  }
  if (branch_slot == NULL) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "AIE2 code fixup requires an LNG slot");
  }
  loom_aie2_instruction_id_t candidates[16];
  const iree_host_size_t candidate_count =
      loom_aie2_encoding_query_instruction_candidates(
          branch_slot->slot, branch_slot->value, IREE_ARRAYSIZE(candidates),
          candidates);
  loom_aie2_instruction_id_t selected = LOOM_AIE2_INSTRUCTION_ID_INVALID;
  for (iree_host_size_t i = 0; i < candidate_count; ++i) {
    loom_aie2_machine_form_info_t form;
    if (!loom_aie2_machine_query_form(
            (loom_aie2_machine_form_id_t)candidates[i], &form)) {
      continue;
    }
    const bool matches =
        is_call
            ? form.control_flow_kind == LOOM_AIE2_CONTROL_FLOW_CALL_DIRECT
            : form.control_flow_kind == LOOM_AIE2_CONTROL_FLOW_BRANCH_DIRECT ||
                  form.control_flow_kind ==
                      LOOM_AIE2_CONTROL_FLOW_BRANCH_CONDITIONAL_ZERO ||
                  form.control_flow_kind ==
                      LOOM_AIE2_CONTROL_FLOW_BRANCH_CONDITIONAL_NONZERO;
    if (matches) {
      selected = candidates[i];
      break;
    }
  }
  if (selected == LOOM_AIE2_INSTRUCTION_ID_INVALID) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "AIE2 code fixup has no matching control form");
  }
  loom_aie2_machine_form_info_t form;
  loom_aie2_machine_query_form((loom_aie2_machine_form_id_t)selected, &form);
  loom_aie2_machine_operand_info_t immediate_operand = {0};
  const uint8_t input_count = form.input_count;
  bool found_immediate = false;
  for (uint8_t i = 0; i < input_count; ++i) {
    loom_aie2_machine_operand_info_t operand;
    if (!loom_aie2_machine_query_form_operand(
            (loom_aie2_machine_form_id_t)selected,
            (uint8_t)(form.output_count + i), &operand)) {
      continue;
    }
    if (operand.kind == LOOM_AIE2_MACHINE_OPERAND_KIND_IMMEDIATE) {
      immediate_operand = operand;
      found_immediate = true;
      break;
    }
  }
  if (!found_immediate) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "AIE2 control form has no immediate operand");
  }
  loom_aie2_encoding_field_value_t fields[8];
  iree_host_size_t field_count = 0;
  IREE_RETURN_IF_ERROR(loom_aie2_encoding_unpack_instruction(
      selected, branch_slot->value, IREE_ARRAYSIZE(fields), fields,
      &field_count));
  const loom_aie2_encoding_field_id_t target_field =
      loom_aie2_encoding_find_field(immediate_operand.name);
  uint64_t encoded_target = 0;
  IREE_RETURN_IF_ERROR(loom_aie2_machine_encode_immediate(
      (loom_aie2_immediate_id_t)immediate_operand.type_id,
      (int64_t)target_address, &encoded_target));
  bool found_field = false;
  for (iree_host_size_t i = 0; i < field_count; ++i) {
    if (fields[i].field_id == target_field) {
      fields[i].value = encoded_target;
      found_field = true;
    }
  }
  if (!found_field) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "AIE2 control target field is missing");
  }
  IREE_RETURN_IF_ERROR(loom_aie2_encoding_pack_instruction(
      selected, fields, field_count, &branch_slot->value));
  loom_aie2_encoding_packet_t packet;
  IREE_RETURN_IF_ERROR(loom_aie2_encoding_pack_bundle(
      bundle.format, bundle.slots, bundle.slot_count, &packet));
  if (packet.data_length != bundle_length) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "AIE2 patched bundle width changed");
  }
  memcpy(code + fixup_offset, packet.data, packet.data_length);
  return iree_ok_status();
}

typedef struct loom_aie2_compiled_symbol_t {
  bool compiled;
  bool visiting;
  loom_aie2_leaf_contribution_t contribution;
} loom_aie2_compiled_symbol_t;

typedef struct loom_aie2_closure_context_t {
  loom_module_t* module;
  const loom_low_descriptor_set_t* descriptors;
  const loom_low_call_contract_t* contracts;
  const loom_low_call_clobber_t* clobbers;
  iree_host_size_t clobber_count;
} loom_aie2_closure_context_t;

static const loom_low_call_contract_t* loom_aie2_closure_call_contract(
    void* user_data, loom_symbol_ref_t callee) {
  const loom_aie2_closure_context_t* context = user_data;
  if (!loom_symbol_ref_is_valid(callee) ||
      callee.symbol_id >= context->module->symbols.count) {
    return NULL;
  }
  return &context->contracts[callee.symbol_id];
}

static iree_status_t loom_aie2_closure_prepare_contracts(
    loom_module_t* module, iree_arena_allocator_t* arena,
    loom_aie2_closure_context_t* out_context) {
  const loom_low_descriptor_set_t* descriptors =
      loom_aie2_core_descriptor_set();
  const iree_host_size_t symbol_count = module->symbols.count;
  loom_low_call_contract_t* contracts = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(arena, symbol_count ? symbol_count : 1,
                                sizeof(*contracts), (void**)&contracts));
  memset(contracts, 0, (symbol_count ? symbol_count : 1) * sizeof(*contracts));
  loom_low_allocation_abi_location_t** location_arrays = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, symbol_count ? symbol_count : 1, sizeof(*location_arrays),
      (void**)&location_arrays));
  memset(location_arrays, 0,
         (symbol_count ? symbol_count : 1) * sizeof(*location_arrays));
  for (iree_host_size_t i = 0; i < symbol_count; ++i) {
    const loom_symbol_t* symbol = &module->symbols.entries[i];
    loom_op_t* op = symbol->defining_op;
    if (!op || !loom_low_func_def_isa(op)) {
      continue;
    }
    const loom_block_t* entry =
        loom_region_const_entry_block(loom_low_func_def_body(op));
    const uint16_t argument_count = entry->arg_count;
    const uint16_t result_count = op->result_count;
    const iree_host_size_t location_count =
        (iree_host_size_t)argument_count + result_count;
    loom_low_allocation_abi_location_t* locations = NULL;
    if (location_count != 0) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          arena, location_count, sizeof(*locations), (void**)&locations));
      for (uint16_t side = 0; side < 2; ++side) {
        loom_aie2_call_abi_requirements_t cursor = {0};
        const uint16_t count = side == 0 ? argument_count : result_count;
        for (uint16_t j = 0; j < count; ++j) {
          const loom_value_id_t value =
              side == 0 ? entry->arg_ids[j] : loom_op_results(op)[j];
          const loom_type_t type = loom_module_value_type(module, value);
          if (!loom_low_type_is_register(type)) {
            return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                    "AIE2 call ABI requires register values");
          }
          locations[(side == 0 ? 0 : argument_count) + j] =
              loom_aie2_call_abi_select_location(type, &cursor);
        }
      }
      location_arrays[i] = locations;
    }
    contracts[i] = (loom_low_call_contract_t){
        .arguments = locations,
        .argument_count = argument_count,
        .results = result_count != 0 ? locations + argument_count : NULL,
        .result_count = result_count,
    };
  }
  // Conservative clobbers: every candidate of the native call-carrier classes.
  const uint16_t clobber_classes[] = {
      AIE2_CORE_REG_CLASS_ID_ER,      AIE2_CORE_REG_CLASS_ID_EP,
      AIE2_CORE_REG_CLASS_ID_EL,      AIE2_CORE_REG_CLASS_ID_VEC128,
      AIE2_CORE_REG_CLASS_ID_VEC256,  AIE2_CORE_REG_CLASS_ID_VEC512,
      AIE2_CORE_REG_CLASS_ID_VEC1024, AIE2_CORE_REG_CLASS_ID_ACC256,
      AIE2_CORE_REG_CLASS_ID_ACC512,  AIE2_CORE_REG_CLASS_ID_ACC1024,
  };
  iree_host_size_t clobber_capacity = 0;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(clobber_classes); ++i) {
    clobber_capacity +=
        descriptors->reg_classes[clobber_classes[i]].allocatable_count;
  }
  loom_low_call_clobber_t* clobbers = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(arena, clobber_capacity ? clobber_capacity : 1,
                                sizeof(*clobbers), (void**)&clobbers));
  iree_host_size_t clobber_count = 0;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(clobber_classes); ++i) {
    const uint16_t class_id = clobber_classes[i];
    const loom_low_reg_class_t* reg_class = &descriptors->reg_classes[class_id];
    for (uint16_t j = 0; j < reg_class->allocatable_count; ++j) {
      clobbers[clobber_count++] = (loom_low_call_clobber_t){
          .register_class = class_id,
          .location = loom_low_descriptor_set_physical_register_candidate(
              descriptors, class_id, j),
          .count = 1,
      };
    }
  }
  for (iree_host_size_t i = 0; i < symbol_count; ++i) {
    contracts[i].clobbers =
        (loom_low_call_clobber_list_t){clobbers, clobber_count};
  }
  *out_context = (loom_aie2_closure_context_t){
      .module = module,
      .descriptors = descriptors,
      .contracts = contracts,
      .clobbers = clobbers,
      .clobber_count = clobber_count,
  };
  (void)location_arrays;
  return iree_ok_status();
}

static iree_status_t loom_aie2_compile_closure_symbol(
    uint32_t symbol_id, bool is_entry,
    const loom_aie2_leaf_compile_options_t* base_options,
    loom_aie2_closure_context_t* context, loom_aie2_compiled_symbol_t* cache,
    iree_arena_allocator_t* arena, loom_aie2_product_issue_t* out_issue) {
  if (symbol_id >= context->module->symbols.count) {
    loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_ENTRY,
                            symbol_id, symbol_id, 0,
                            context->module->symbols.count
                                ? context->module->symbols.count - 1
                                : 0);
    return iree_ok_status();
  }
  if (cache[symbol_id].compiled) {
    return iree_ok_status();
  }
  if (cache[symbol_id].visiting) {
    loom_aie2_product_issue(out_issue,
                            LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_CALL_FIXUP,
                            symbol_id, 1, 0, 0);
    return iree_ok_status();
  }
  const loom_symbol_t* symbol = &context->module->symbols.entries[symbol_id];
  loom_op_t* op = symbol->defining_op;
  if (!op || !loom_low_func_def_isa(op)) {
    loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_ENTRY,
                            symbol_id, symbol_id, 0, 0);
    return iree_ok_status();
  }
  cache[symbol_id].visiting = true;
  loom_aie2_leaf_compile_options_t options =
      base_options ? *base_options : (loom_aie2_leaf_compile_options_t){0};
  options.is_entry = is_entry;
  options.is_helper = !is_entry;
  options.call_contracts = (loom_low_call_contract_provider_t){
      .query = loom_aie2_closure_call_contract,
      .user_data = context,
  };
  const loom_low_call_contract_t* contract = &context->contracts[symbol_id];
  if (!is_entry) {
    options.allocation_entry_locations = contract->arguments;
    options.allocation_entry_location_count = contract->argument_count;
    options.allocation_exit_locations = contract->results;
    options.allocation_exit_location_count = contract->result_count;
  }
  bool compiled = false;
  IREE_RETURN_IF_ERROR(loom_aie2_leaf_compile(context->module, op, &options,
                                              arena, &compiled,
                                              &cache[symbol_id].contribution));
  if (!compiled) {
    cache[symbol_id].visiting = false;
    loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_COMPILE,
                            symbol_id, 0, 0, 0);
    return iree_ok_status();
  }
  for (iree_host_size_t i = 0;
       i < cache[symbol_id].contribution.call_fixup_count; ++i) {
    const iree_string_view_t name =
        cache[symbol_id].contribution.call_fixups[i].target_name;
    const loom_string_id_t name_id =
        loom_module_lookup_string(context->module, name);
    uint32_t target_id = UINT32_MAX;
    for (iree_host_size_t j = 0; j < context->module->symbols.count; ++j) {
      if (context->module->symbols.entries[j].name_id == name_id &&
          context->module->symbols.entries[j].defining_op) {
        target_id = (uint32_t)j;
        break;
      }
    }
    if (target_id == UINT32_MAX) {
      cache[symbol_id].visiting = false;
      loom_aie2_product_issue(out_issue,
                              LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_CALL_FIXUP,
                              symbol_id, i, 0, 0);
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_aie2_compile_closure_symbol(
        target_id, false, base_options, context, cache, arena, out_issue));
    if (out_issue && out_issue->kind != LOOM_AIE2_PRODUCT_ISSUE_NONE) {
      cache[symbol_id].visiting = false;
      return iree_ok_status();
    }
  }
  cache[symbol_id].visiting = false;
  cache[symbol_id].compiled = true;
  return iree_ok_status();
}

static bool loom_aie2_lookup_symbol_id(const loom_module_t* module,
                                       iree_string_view_t name,
                                       uint32_t* out_symbol_id) {
  const loom_string_id_t name_id = loom_module_lookup_string(module, name);
  if (name_id == LOOM_STRING_ID_INVALID) {
    return false;
  }
  for (iree_host_size_t i = 0; i < module->symbols.count; ++i) {
    if (module->symbols.entries[i].name_id == name_id &&
        module->symbols.entries[i].defining_op) {
      *out_symbol_id = (uint32_t)i;
      return true;
    }
  }
  return false;
}

static iree_status_t loom_aie2_collect_helper_order(
    uint32_t symbol_id, const loom_aie2_closure_context_t* context,
    const loom_aie2_compiled_symbol_t* cache, uint8_t* state, uint32_t* order,
    uint32_t* order_count) {
  if (state[symbol_id] == 2) {
    return iree_ok_status();
  }
  state[symbol_id] = 1;
  const loom_aie2_leaf_contribution_t* contribution =
      &cache[symbol_id].contribution;
  for (iree_host_size_t i = 0; i < contribution->call_fixup_count; ++i) {
    uint32_t target_id = UINT32_MAX;
    if (!loom_aie2_lookup_symbol_id(context->module,
                                    contribution->call_fixups[i].target_name,
                                    &target_id)) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "AIE2 helper target symbol is missing");
    }
    IREE_RETURN_IF_ERROR(loom_aie2_collect_helper_order(
        target_id, context, cache, state, order, order_count));
  }
  if (state[symbol_id] == 1) {
    const uint32_t ordinal = (*order_count)++;
    order[ordinal] = symbol_id;
  }
  state[symbol_id] = 2;
  return iree_ok_status();
}

static iree_status_t loom_aie2_pad_code_gap(uint8_t* code,
                                            iree_host_size_t* offset,
                                            iree_host_size_t aligned) {
  if (*offset >= aligned) {
    return iree_ok_status();
  }
  const iree_host_size_t pad = aligned - *offset;
  if (pad < 2 || pad > 16 || (pad % 2) != 0) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "AIE2 code gap is not one legal NOP bundle");
  }
  loom_aie2_decoded_bundle_t decoded;
  loom_aie2_encoding_idle_bundle((uint8_t)pad, &decoded);
  loom_aie2_encoding_packet_t packet;
  IREE_RETURN_IF_ERROR(loom_aie2_encoding_pack_bundle(
      decoded.format, decoded.slots, decoded.slot_count, &packet));
  if (packet.data_length != pad) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "AIE2 idle gap width mismatch");
  }
  memcpy(code + *offset, packet.data, pad);
  *offset += pad;
  return iree_ok_status();
}

iree_status_t loom_aie2_program_assemble(
    loom_module_t* module, const loom_aie2_array_plan_t* plan,
    const loom_aie2_leaf_compile_options_t* options,
    iree_arena_allocator_t* arena, bool* out_assembled,
    loom_aie2_program_set_t* out_programs,
    loom_aie2_product_issue_t* out_issue) {
  *out_assembled = false;
  *out_programs = (loom_aie2_program_set_t){0};
  if (out_issue) {
    *out_issue = (loom_aie2_product_issue_t){0};
  }
  if (!module || !plan || !arena) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "module, plan, and arena are required");
  }
  if (!plan->family ||
      plan->family->architecture != LOOM_XDNA_ARCHITECTURE_AIE2) {
    loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_FAMILY,
                            UINT32_MAX, UINT32_MAX, 0, 0);
    return iree_ok_status();
  }
  if (plan->program_count == 0) {
    *out_assembled = true;
    return iree_ok_status();
  }
  if (plan->program_count > IREE_XDNA_TRANSACTION_MAX_TABLE_RECORD_COUNT) {
    loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_TABLE_COUNT,
                            UINT32_MAX, plan->program_count, 0,
                            IREE_XDNA_TRANSACTION_MAX_TABLE_RECORD_COUNT);
    return iree_ok_status();
  }

  loom_aie2_program_image_t* images = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, plan->program_count, sizeof(*images), (void**)&images));
  memset(images, 0, plan->program_count * sizeof(*images));

  loom_target_low_descriptor_registry_t local_registry = {};
  loom_aie2_leaf_compile_options_t compile_options =
      options ? *options : (loom_aie2_leaf_compile_options_t){0};
  if (!compile_options.descriptor_registry) {
    loom_aie2_low_descriptor_registry_initialize(&local_registry);
    compile_options.descriptor_registry = &local_registry.registry;
  }
  loom_target_facts_t* projected_facts = NULL;
  if (!compile_options.function_target_facts) {
    const loom_target_profile_t* profile = NULL;
    IREE_RETURN_IF_ERROR(loom_aie2_select_profile(IREE_SV("core"), &profile));
    IREE_RETURN_IF_ERROR(
        loom_target_profile_project_facts(profile, arena, &projected_facts));
    compile_options.function_target_facts = projected_facts;
  }
  compile_options.is_entry = true;
  compile_options.is_helper = false;

  loom_aie2_closure_context_t closure_context = {0};
  IREE_RETURN_IF_ERROR(
      loom_aie2_closure_prepare_contracts(module, arena, &closure_context));
  const iree_host_size_t symbol_count =
      module->symbols.count ? module->symbols.count : 1;
  loom_aie2_compiled_symbol_t* cache = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, symbol_count, sizeof(*cache), (void**)&cache));
  memset(cache, 0, symbol_count * sizeof(*cache));
  uint8_t* collect_state = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, symbol_count, sizeof(*collect_state), (void**)&collect_state));
  uint32_t* helper_order = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, symbol_count, sizeof(*helper_order), (void**)&helper_order));
  uint32_t* symbol_bases = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, symbol_count, sizeof(*symbol_bases), (void**)&symbol_bases));

  uint32_t image_count = 0;
  for (uint32_t i = 0; i < plan->program_count; ++i) {
    const loom_aie2_array_program_plan_t* program_plan = &plan->programs[i];
    const loom_symbol_ref_t entry = program_plan->entry;
    if (!loom_symbol_ref_is_valid(entry) ||
        entry.symbol_id >= module->symbols.count) {
      loom_aie2_product_issue(
          out_issue, LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_ENTRY, i, entry.symbol_id,
          0, module->symbols.count ? module->symbols.count - 1 : 0);
      return iree_ok_status();
    }
    if (loom_aie2_find_program(&(loom_aie2_program_set_t){images, image_count},
                               entry)) {
      continue;
    }
    const loom_symbol_t* symbol = &module->symbols.entries[entry.symbol_id];
    if (!symbol->defining_op || !loom_low_func_def_isa(symbol->defining_op)) {
      loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_ENTRY,
                              i, entry.symbol_id, 0, 0);
      return iree_ok_status();
    }
    const loom_string_id_t descriptor_set =
        loom_low_func_def_descriptor_set(symbol->defining_op);
    if (descriptor_set >= module->strings.count ||
        !iree_string_view_equal(
            loom_string_table_get(&module->strings, descriptor_set),
            IREE_SV("amd.xdna.aie2.core"))) {
      loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_ENTRY,
                              i, descriptor_set, 0, 0);
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_aie2_compile_closure_symbol(
        (uint32_t)entry.symbol_id, true, &compile_options, &closure_context,
        cache, arena, out_issue));
    if (out_issue && out_issue->kind != LOOM_AIE2_PRODUCT_ISSUE_NONE) {
      return iree_ok_status();
    }
    if (!cache[entry.symbol_id].compiled) {
      loom_aie2_product_issue(
          out_issue, LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_COMPILE, i, 0, 0, 0);
      return iree_ok_status();
    }
    memset(collect_state, 0, symbol_count * sizeof(*collect_state));
    uint32_t helper_count = 0;
    IREE_RETURN_IF_ERROR(loom_aie2_collect_helper_order(
        (uint32_t)entry.symbol_id, &closure_context, cache, collect_state,
        helper_order, &helper_count));
    const loom_xdna_tile_facts_t* tile_facts =
        loom_xdna_array_tile_facts(plan->family, program_plan->tile);
    const uint64_t maximum_code_length =
        tile_facts ? tile_facts->memory.program_capacity
                   : LOOM_AIE2_CORE_PROGRAM_MEMORY_SIZE;
    const loom_aie2_leaf_contribution_t* root =
        &cache[entry.symbol_id].contribution;
    const loom_aie2_leaf_contribution_t** contributions = NULL;
    uint32_t* helper_ids = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, helper_count ? helper_count : 1, sizeof(*contributions),
        (void**)&contributions));
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, helper_count ? helper_count : 1,
                                  sizeof(*helper_ids), (void**)&helper_ids));
    memset(symbol_bases, 0xFF, symbol_count * sizeof(*symbol_bases));
    uint64_t linked_length = root->code_length;
    symbol_bases[entry.symbol_id] = 0;
    uint32_t linked_helper_count = 0;
    for (uint32_t h = 0; h < helper_count; ++h) {
      if (helper_order[h] == (uint32_t)entry.symbol_id) {
        continue;
      }
      const uint32_t helper_id = helper_order[h];
      const loom_aie2_leaf_contribution_t* helper =
          &cache[helper_id].contribution;
      linked_length = (linked_length + 15u) & ~(uint64_t)15u;
      if (linked_length > maximum_code_length ||
          helper->code_length > maximum_code_length - linked_length) {
        loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_CODE,
                                i, linked_length + helper->code_length, 1,
                                maximum_code_length);
        return iree_ok_status();
      }
      symbol_bases[helper_id] = (uint32_t)linked_length;
      helper_ids[linked_helper_count] = helper_id;
      contributions[linked_helper_count] = helper;
      ++linked_helper_count;
      linked_length += helper->code_length;
    }
    if (linked_length == 0 || linked_length > maximum_code_length ||
        linked_length > UINT32_MAX) {
      loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_CODE,
                              i, linked_length, 1, maximum_code_length);
      return iree_ok_status();
    }
    uint8_t* code = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate(
        arena, (iree_host_size_t)linked_length, (void**)&code));
    memset(code, 0, (iree_host_size_t)linked_length);
    memcpy(code, root->code, (iree_host_size_t)root->code_length);
    iree_host_size_t cursor = (iree_host_size_t)root->code_length;
    for (uint32_t h = 0; h < linked_helper_count; ++h) {
      const iree_host_size_t aligned = (cursor + 15u) & ~(iree_host_size_t)15u;
      IREE_RETURN_IF_ERROR(loom_aie2_pad_code_gap(code, &cursor, aligned));
      memcpy(code + cursor, contributions[h]->code,
             (iree_host_size_t)contributions[h]->code_length);
      cursor += (iree_host_size_t)contributions[h]->code_length;
    }
    for (uint32_t h = 0; h <= linked_helper_count; ++h) {
      const loom_aie2_leaf_contribution_t* contribution =
          h == 0 ? root : contributions[h - 1];
      const uint32_t base = h == 0 ? 0 : symbol_bases[helper_ids[h - 1]];
      for (iree_host_size_t b = 0; b < contribution->branch_fixup_count; ++b) {
        IREE_RETURN_IF_ERROR(loom_aie2_patch_code_target(
            code, (iree_host_size_t)linked_length,
            base + contribution->branch_fixups[b].byte_offset,
            (uint64_t)base + contribution->branch_fixups[b].target_byte_offset,
            false));
      }
      for (iree_host_size_t c = 0; c < contribution->call_fixup_count; ++c) {
        uint32_t target_id = UINT32_MAX;
        if (!loom_aie2_lookup_symbol_id(
                module, contribution->call_fixups[c].target_name, &target_id) ||
            symbol_bases[target_id] == UINT32_MAX) {
          loom_aie2_product_issue(out_issue,
                                  LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_CALL_FIXUP, i,
                                  c, 0, 0);
          return iree_ok_status();
        }
        IREE_RETURN_IF_ERROR(loom_aie2_patch_code_target(
            code, (iree_host_size_t)linked_length,
            base + contribution->call_fixups[c].byte_offset,
            (uint64_t)symbol_bases[target_id], true));
      }
    }
    iree_string_view_t name = program_plan->entry_name;
    if (iree_string_view_is_empty(name)) {
      name = root->function_name;
    }
    images[image_count++] = (loom_aie2_program_image_t){
        .entry = entry,
        .name = name,
        .code = code,
        .code_length = (uint32_t)linked_length,
        .stack_frame_byte_length = root->stack_frame_byte_length,
        .stack_storage_byte_length = root->stack_storage_byte_length,
        .stack_storage_minimum_alignment =
            root->stack_storage_minimum_alignment,
        .issue_cycle_count = root->issue_cycle_count,
    };
  }
  *out_programs = (loom_aie2_program_set_t){
      .programs = images,
      .program_count = image_count,
  };
  *out_assembled = true;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Transaction command builder
//===----------------------------------------------------------------------===//

typedef struct loom_aie2_field_update_t {
  uint32_t address;
  uint32_t mask;
  uint32_t value;
  bool requires_mask;
} loom_aie2_field_update_t;

typedef struct loom_aie2_temp_relocation_t {
  uint32_t command_index;
  uint32_t command_offset;
  uint32_t source_ordinal;
  int64_t addend;
  uint64_t minimum_value;
  uint64_t maximum_value;
  uint64_t alignment;
} loom_aie2_temp_relocation_t;

typedef struct loom_aie2_command_bytes_t {
  const uint8_t* data;
  uint32_t length;
} loom_aie2_command_bytes_t;

typedef struct loom_aie2_builder_t {
  const loom_aie2_array_plan_t* plan;
  const loom_xdna_array_family_t* family;
  const loom_aie2_program_set_t* programs;
  const loom_aie2_transaction_product_options_t* options;
  iree_arena_allocator_t* arena;
  loom_aie2_product_issue_t* issue;
  uint8_t header_column_count;
  // Current transaction command buffer.
  uint8_t* current;
  iree_host_size_t current_length;
  iree_host_size_t current_capacity;
  uint32_t current_op_count;
  bool command_active;
  // Finished command buffers.
  loom_aie2_command_bytes_t* commands;
  uint32_t command_count;
  uint32_t command_capacity;
  // Failed descriptor relocations with command-relative offsets.
  loom_aie2_temp_relocation_t* relocations;
  uint32_t relocation_count;
  iree_host_size_t relocation_capacity;
  // Reusable merged register updates during initialization.
  loom_aie2_field_update_t* updates;
  iree_host_size_t update_count;
  iree_host_size_t update_capacity;
  bool rejected;
} loom_aie2_builder_t;

static bool loom_aie2_builder_reject(loom_aie2_builder_t* builder,
                                     loom_aie2_product_issue_kind_t kind,
                                     uint32_t ordinal, uint64_t actual,
                                     uint64_t minimum, uint64_t maximum) {
  if (!builder->rejected) {
    loom_aie2_product_issue(builder->issue, kind, ordinal, actual, minimum,
                            maximum);
    builder->rejected = true;
  }
  return false;
}

static uint32_t loom_aie2_field_mask(loom_xdna_register_field_id_t field_id) {
  const loom_xdna_register_field_info_t info =
      loom_xdna_register_field_info(field_id);
  const uint32_t value_mask =
      info.bit_width == 32 ? UINT32_MAX : (UINT32_C(1) << info.bit_width) - 1u;
  return value_mask << info.least_significant_bit;
}

static bool loom_aie2_resolve_field_update(
    const loom_xdna_array_family_t* family,
    loom_xdna_register_field_id_t field_id,
    loom_xdna_tile_coordinate_t coordinate, const uint16_t* indices,
    int64_t value, bool requires_mask, loom_aie2_field_update_t* out_update) {
  if (field_id == LOOM_XDNA_REGISTER_FIELD_INVALID) {
    return false;
  }
  const uint64_t address =
      loom_xdna_register_field_address(family, field_id, coordinate, indices);
  if (address > UINT32_MAX) {
    return false;
  }
  *out_update = (loom_aie2_field_update_t){
      .address = (uint32_t)address,
      .mask = loom_aie2_field_mask(field_id),
      .value = loom_xdna_register_field_encode(field_id, value),
      .requires_mask = requires_mask,
  };
  return true;
}

static bool loom_aie2_merge_update(loom_aie2_builder_t* builder,
                                   uint32_t ordinal,
                                   const loom_aie2_field_update_t* source,
                                   loom_aie2_field_update_t* target) {
  if (target->address != source->address) {
    return loom_aie2_builder_reject(
        builder, LOOM_AIE2_PRODUCT_ISSUE_REGISTER_CONFLICT, ordinal,
        source->address, target->address, target->address);
  }
  const uint32_t overlap = target->mask & source->mask;
  if (((target->value ^ source->value) & overlap) != 0) {
    return loom_aie2_builder_reject(builder,
                                    LOOM_AIE2_PRODUCT_ISSUE_REGISTER_CONFLICT,
                                    ordinal, target->address, 0, UINT32_MAX);
  }
  target->value = (target->value & ~source->mask) | source->value;
  target->mask |= source->mask;
  target->requires_mask |= source->requires_mask;
  return true;
}

static bool loom_aie2_accumulate_update(
    loom_aie2_builder_t* builder, uint32_t ordinal,
    const loom_aie2_field_update_t* update) {
  for (iree_host_size_t i = 0; i < builder->update_count; ++i) {
    loom_aie2_field_update_t* existing = &builder->updates[i];
    if (existing->address == update->address) {
      return loom_aie2_merge_update(builder, ordinal, update, existing);
    }
  }
  if (builder->update_count == builder->update_capacity) {
    iree_host_size_t new_capacity =
        iree_max((iree_host_size_t)8, builder->update_capacity * 2u);
    iree_status_t status = iree_arena_grow_array(
        builder->arena, builder->update_count, new_capacity,
        sizeof(*builder->updates), &builder->update_capacity,
        (void**)&builder->updates);
    if (!iree_status_is_ok(status)) {
      iree_status_ignore(status);
      builder->rejected = true;
      return false;
    }
  }
  builder->updates[builder->update_count++] = *update;
  return true;
}

static iree_status_t loom_aie2_command_reserve(loom_aie2_builder_t* builder,
                                               iree_host_size_t byte_count,
                                               uint8_t** out_record) {
  if (byte_count > IREE_HOST_SIZE_MAX - builder->current_length) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "AIE2 transaction command overflows");
  }
  const iree_host_size_t required = builder->current_length + byte_count;
  IREE_RETURN_IF_ERROR(iree_arena_grow_array(
      builder->arena, builder->current_length, required, 1,
      &builder->current_capacity, (void**)&builder->current));
  uint8_t* record = builder->current + builder->current_length;
  memset(record, 0, byte_count);
  builder->current_length = required;
  *out_record = record;
  return iree_ok_status();
}

static iree_status_t loom_aie2_begin_command(loom_aie2_builder_t* builder) {
  if (builder->command_active) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "AIE2 transaction command already active");
  }
  uint8_t* header = NULL;
  IREE_RETURN_IF_ERROR(loom_aie2_command_reserve(
      builder, IREE_XDNA_TRANSACTION_FORMAT_HEADER_SIZE, &header));
  builder->current_op_count = 0;
  builder->command_active = true;
  return iree_ok_status();
}

static iree_status_t loom_aie2_finish_command(loom_aie2_builder_t* builder) {
  if (!builder->command_active) {
    return iree_ok_status();
  }
  if (builder->current_length > UINT32_MAX ||
      builder->current_length >
          IREE_XDNA_TRANSACTION_MAX_INSTRUCTION_BYTE_LENGTH) {
    loom_aie2_builder_reject(
        builder, LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
        builder->command_count, builder->current_length, 16,
        IREE_XDNA_TRANSACTION_MAX_INSTRUCTION_BYTE_LENGTH);
    return iree_ok_status();
  }
  uint8_t* header = builder->current;
  header[0] = IREE_XDNA_TRANSACTION_FORMAT_MAJOR;
  header[1] = IREE_XDNA_TRANSACTION_FORMAT_MINOR;
  header[2] = IREE_XDNA_TRANSACTION_DEVICE_GENERATION;
  header[3] = IREE_XDNA_TRANSACTION_ROW_COUNT;
  header[4] = builder->header_column_count;
  header[5] = IREE_XDNA_TRANSACTION_RAW_MEMORY_ROW_COUNT;
  header[6] = 0;
  header[7] = 0;
  iree_unaligned_store_le_u32(header + 8, builder->current_op_count);
  iree_unaligned_store_le_u32(header + 12, (uint32_t)builder->current_length);
  if (builder->command_count >= builder->command_capacity) {
    loom_aie2_builder_reject(builder,
                             LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
                             builder->command_count, builder->command_count, 0,
                             builder->command_capacity);
    return iree_ok_status();
  }
  uint8_t* copy = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      builder->arena, builder->current_length, (void**)&copy));
  memcpy(copy, builder->current, builder->current_length);
  builder->commands[builder->command_count] = (loom_aie2_command_bytes_t){
      .data = copy,
      .length = (uint32_t)builder->current_length,
  };
  ++builder->command_count;
  builder->current_length = 0;
  builder->current_op_count = 0;
  builder->command_active = false;
  return iree_ok_status();
}

static iree_status_t loom_aie2_append_write32(loom_aie2_builder_t* builder,
                                              uint32_t address,
                                              uint32_t value) {
  uint8_t* record = NULL;
  IREE_RETURN_IF_ERROR(loom_aie2_command_reserve(builder, 24, &record));
  record[0] = IREE_XDNA_TRANSACTION_OPCODE_WRITE;
  iree_unaligned_store_le_u32(record + 8, address);
  iree_unaligned_store_le_u32(record + 16, value);
  iree_unaligned_store_le_u32(record + 20, 24);
  ++builder->current_op_count;
  return iree_ok_status();
}

static iree_status_t loom_aie2_append_mask_op(loom_aie2_builder_t* builder,
                                              uint8_t opcode, uint32_t address,
                                              uint32_t value, uint32_t mask) {
  uint8_t* record = NULL;
  IREE_RETURN_IF_ERROR(loom_aie2_command_reserve(builder, 32, &record));
  record[0] = opcode;
  iree_unaligned_store_le_u32(record + 8, address);
  iree_unaligned_store_le_u32(record + 16, value);
  iree_unaligned_store_le_u32(record + 20, mask);
  iree_unaligned_store_le_u32(record + 24, 32);
  ++builder->current_op_count;
  return iree_ok_status();
}

static iree_status_t loom_aie2_append_maskwrite32(loom_aie2_builder_t* builder,
                                                  uint32_t address,
                                                  uint32_t mask,
                                                  uint32_t value) {
  return loom_aie2_append_mask_op(
      builder, IREE_XDNA_TRANSACTION_OPCODE_MASKWRITE, address, value, mask);
}

static iree_status_t loom_aie2_append_maskpoll32(loom_aie2_builder_t* builder,
                                                 uint32_t address,
                                                 uint32_t mask,
                                                 uint32_t value) {
  return loom_aie2_append_mask_op(
      builder, IREE_XDNA_TRANSACTION_OPCODE_MASKPOLL, address, value, mask);
}

static iree_status_t loom_aie2_append_blockwrite(
    loom_aie2_builder_t* builder, loom_xdna_tile_coordinate_t tile,
    uint32_t address, const uint32_t* words, uint32_t word_count) {
  if (word_count == 0 || word_count > (UINT32_MAX - 16u) / sizeof(uint32_t)) {
    loom_aie2_builder_reject(builder,
                             LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
                             builder->command_count, word_count, 1,
                             (UINT32_MAX - 16u) / sizeof(uint32_t));
    return iree_ok_status();
  }
  const iree_host_size_t record_bytes = 16u + word_count * 4u;
  uint8_t* record = NULL;
  IREE_RETURN_IF_ERROR(
      loom_aie2_command_reserve(builder, record_bytes, &record));
  const uint32_t column =
      (uint32_t)tile.column + builder->family->physical_column_origin;
  const uint32_t row = builder->family->rows[tile.row].first_address_row;
  record[0] = IREE_XDNA_TRANSACTION_OPCODE_BLOCKWRITE;
  record[4] = (uint8_t)column;
  record[5] = (uint8_t)row;
  iree_unaligned_store_le_u32(record + 8, address);
  iree_unaligned_store_le_u32(record + 12, (uint32_t)record_bytes);
  for (uint32_t i = 0; i < word_count; ++i) {
    iree_unaligned_store_le_u32(record + 16 + i * 4, words[i]);
  }
  ++builder->current_op_count;
  return iree_ok_status();
}

static iree_status_t loom_aie2_append_relocation(
    loom_aie2_builder_t* builder, uint32_t command_offset,
    uint32_t source_ordinal, int64_t addend, uint64_t minimum_value,
    uint64_t maximum_value, uint64_t alignment) {
  if ((iree_host_size_t)builder->relocation_count ==
      builder->relocation_capacity) {
    const iree_host_size_t minimum_capacity =
        (iree_host_size_t)builder->relocation_count + 1u;
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        builder->arena, builder->relocation_count, minimum_capacity,
        sizeof(*builder->relocations), &builder->relocation_capacity,
        (void**)&builder->relocations));
  }
  builder->relocations[builder->relocation_count++] =
      (loom_aie2_temp_relocation_t){
          .command_index = builder->command_count,
          .command_offset = command_offset,
          .source_ordinal = source_ordinal,
          .addend = addend,
          .minimum_value = minimum_value,
          .maximum_value = maximum_value,
          .alignment = alignment,
      };
  return iree_ok_status();
}

static bool loom_aie2_stream_master_enable_field(
    loom_xdna_tile_kind_t tile_kind, loom_xdna_register_field_id_t* out_field) {
  switch (tile_kind) {
    case LOOM_XDNA_TILE_KIND_SHIM_NOC:
      *out_field =
          LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_STREAM_MASTER_CONFIG_ENABLE;
      return true;
    case LOOM_XDNA_TILE_KIND_MEMORY:
      *out_field =
          LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_STREAM_MASTER_CONFIG_ENABLE;
      return true;
    case LOOM_XDNA_TILE_KIND_COMPUTE:
      *out_field = LOOM_XDNA_REGISTER_FIELD_CORE_STREAM_MASTER_CONFIG_ENABLE;
      return true;
  }
  return false;
}

static bool loom_aie2_stream_master_configuration_field(
    loom_xdna_tile_kind_t tile_kind, loom_xdna_register_field_id_t* out_field) {
  switch (tile_kind) {
    case LOOM_XDNA_TILE_KIND_SHIM_NOC:
      *out_field =
          LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_STREAM_MASTER_CONFIG_CONFIGURATION;
      return true;
    case LOOM_XDNA_TILE_KIND_MEMORY:
      *out_field =
          LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_STREAM_MASTER_CONFIG_CONFIGURATION;
      return true;
    case LOOM_XDNA_TILE_KIND_COMPUTE:
      *out_field =
          LOOM_XDNA_REGISTER_FIELD_CORE_STREAM_MASTER_CONFIG_CONFIGURATION;
      return true;
  }
  return false;
}

static bool loom_aie2_stream_slave_enable_field(
    loom_xdna_tile_kind_t tile_kind, loom_xdna_register_field_id_t* out_field) {
  switch (tile_kind) {
    case LOOM_XDNA_TILE_KIND_SHIM_NOC:
      *out_field = LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_STREAM_SLAVE_CONFIG_ENABLE;
      return true;
    case LOOM_XDNA_TILE_KIND_MEMORY:
      *out_field =
          LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_STREAM_SLAVE_CONFIG_ENABLE;
      return true;
    case LOOM_XDNA_TILE_KIND_COMPUTE:
      *out_field = LOOM_XDNA_REGISTER_FIELD_CORE_STREAM_SLAVE_CONFIG_ENABLE;
      return true;
  }
  return false;
}

static bool loom_aie2_stream_ordinal(const loom_xdna_array_family_t* family,
                                     loom_xdna_tile_coordinate_t tile,
                                     loom_xdna_stream_direction_t direction,
                                     loom_xdna_stream_port_t port,
                                     uint8_t channel, uint16_t* out_ordinal) {
  const loom_xdna_tile_facts_t* facts =
      loom_xdna_array_tile_facts(family, tile);
  const loom_xdna_stream_port_range_t* range =
      loom_xdna_array_stream_port_range_lookup(family, facts->kind, direction,
                                               port);
  if (!range || channel >= range->count) {
    return false;
  }
  *out_ordinal = (uint16_t)(range->ordinal + channel);
  return true;
}

static iree_status_t loom_aie2_emit_routes(loom_aie2_builder_t* builder) {
  const loom_xdna_array_family_t* family = builder->family;
  for (iree_host_size_t i = 0; i < builder->plan->routing.route_count; ++i) {
    const loom_xdna_array_route_plan_t* route =
        &builder->plan->routing.routes[i];
    loom_aie2_field_update_t update = {0};
    if (route->switch_kind == LOOM_XDNA_ARRAY_SWITCH_KIND_SHIM_MUX) {
      loom_xdna_dma_direction_t direction = 0;
      uint8_t south_channel = 0;
      if (route->source_port == LOOM_XDNA_STREAM_PORT_DMA &&
          route->destination_port == LOOM_XDNA_STREAM_PORT_NORTH) {
        direction = LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM;
        south_channel = route->destination_channel;
      } else if (route->source_port == LOOM_XDNA_STREAM_PORT_NORTH &&
                 route->destination_port == LOOM_XDNA_STREAM_PORT_DMA) {
        direction = LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY;
        south_channel = route->source_channel;
      } else {
        loom_aie2_builder_reject(builder,
                                 LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
                                 (uint32_t)i, 0, 0, 0);
        return iree_ok_status();
      }
      const loom_xdna_register_field_id_t field =
          loom_xdna_shim_dma_mux_field(family, direction, south_channel);
      if (!loom_aie2_resolve_field_update(
              family, field, route->coordinate, NULL,
              LOOM_AIE2_PRODUCT_SHIM_MUX_DMA_SELECTION,
              /*requires_mask=*/true, &update) ||
          !loom_aie2_accumulate_update(builder, (uint32_t)i, &update)) {
        if (!builder->rejected) {
          loom_aie2_builder_reject(
              builder, LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
              (uint32_t)i, (uint64_t)field, 0, 0);
        }
        return iree_ok_status();
      }
      continue;
    }
    if (route->switch_kind != LOOM_XDNA_ARRAY_SWITCH_KIND_STREAM_SWITCH) {
      loom_aie2_builder_reject(builder,
                               LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
                               (uint32_t)i, (uint64_t)route->switch_kind, 0, 0);
      return iree_ok_status();
    }
    const loom_xdna_tile_facts_t* tile =
        loom_xdna_array_tile_facts(family, route->coordinate);
    uint16_t source_ordinal = 0;
    uint16_t destination_ordinal = 0;
    if (!loom_aie2_stream_ordinal(
            family, route->coordinate, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
            route->source_port, route->source_channel, &source_ordinal) ||
        !loom_aie2_stream_ordinal(
            family, route->coordinate, LOOM_XDNA_STREAM_DIRECTION_MASTER,
            route->destination_port, route->destination_channel,
            &destination_ordinal)) {
      loom_aie2_builder_reject(builder,
                               LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
                               (uint32_t)i, 0, 0, 0);
      return iree_ok_status();
    }
    loom_xdna_register_field_id_t master_enable_field = 0;
    loom_xdna_register_field_id_t master_configuration_field = 0;
    loom_xdna_register_field_id_t slave_enable_field = 0;
    if (!loom_aie2_stream_master_enable_field(tile->kind,
                                              &master_enable_field) ||
        !loom_aie2_stream_master_configuration_field(
            tile->kind, &master_configuration_field) ||
        !loom_aie2_stream_slave_enable_field(tile->kind, &slave_enable_field)) {
      loom_aie2_builder_reject(builder,
                               LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
                               (uint32_t)i, (uint64_t)tile->kind, 0, 0);
      return iree_ok_status();
    }
    const uint16_t master_indices[] = {destination_ordinal};
    loom_aie2_field_update_t master = {0};
    loom_aie2_field_update_t configuration = {0};
    if (!loom_aie2_resolve_field_update(family, master_enable_field,
                                        route->coordinate, master_indices, 1,
                                        false, &master) ||
        !loom_aie2_resolve_field_update(
            family, master_configuration_field, route->coordinate,
            master_indices, source_ordinal, false, &configuration) ||
        !loom_aie2_merge_update(builder, (uint32_t)i, &configuration,
                                &master) ||
        !loom_aie2_accumulate_update(builder, (uint32_t)i, &master)) {
      if (!builder->rejected) {
        loom_aie2_builder_reject(builder,
                                 LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
                                 (uint32_t)i, 0, 0, 0);
      }
      return iree_ok_status();
    }
    const uint16_t slave_indices[] = {source_ordinal};
    loom_aie2_field_update_t slave = {0};
    if (!loom_aie2_resolve_field_update(family, slave_enable_field,
                                        route->coordinate, slave_indices, 1,
                                        false, &slave) ||
        !loom_aie2_accumulate_update(builder, (uint32_t)i, &slave)) {
      if (!builder->rejected) {
        loom_aie2_builder_reject(builder,
                                 LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
                                 (uint32_t)i, 0, 0, 0);
      }
      return iree_ok_status();
    }
  }
  for (iree_host_size_t i = 0; i < builder->update_count; ++i) {
    const loom_aie2_field_update_t* update = &builder->updates[i];
    if (update->requires_mask) {
      IREE_RETURN_IF_ERROR(loom_aie2_append_maskwrite32(
          builder, update->address, update->mask, update->value));
    } else {
      IREE_RETURN_IF_ERROR(
          loom_aie2_append_write32(builder, update->address, update->value));
    }
    if (builder->rejected) {
      return iree_ok_status();
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_aie2_emit_initialization(
    loom_aie2_builder_t* builder) {
  const loom_aie2_array_plan_t* plan = builder->plan;
  for (uint32_t i = 0; i < plan->lock_count; ++i) {
    const loom_aie2_array_lock_plan_t* lock = &plan->locks[i];
    const uint16_t indices[] = {lock->lock};
    loom_aie2_field_update_t update = {0};
    if (!loom_aie2_resolve_field_update(
            builder->family,
            LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_LOCK_VALUE_VALUE,
            lock->tile, indices, lock->value, false, &update)) {
      loom_aie2_builder_reject(
          builder, LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION, i, 0, 0, 0);
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(
        loom_aie2_append_write32(builder, update.address, update.value));
  }
  IREE_RETURN_IF_ERROR(loom_aie2_emit_routes(builder));
  return iree_ok_status();
}

static iree_status_t loom_aie2_emit_program_launch(
    loom_aie2_builder_t* builder, const loom_aie2_array_program_plan_t* program,
    const loom_aie2_program_image_t* image) {
  const loom_xdna_tile_facts_t* tile_facts =
      loom_xdna_array_tile_facts(builder->family, program->tile);
  const uint32_t control_address = (uint32_t)program->core_control_address;
  loom_aie2_field_update_t reset = {0};
  loom_aie2_field_update_t disable = {0};
  loom_aie2_field_update_t reset_and_disable = {0};
  if (!loom_aie2_resolve_field_update(
          builder->family, LOOM_XDNA_REGISTER_FIELD_CORE_CONTROL_RESET,
          program->tile, NULL, 1, false, &reset) ||
      !loom_aie2_resolve_field_update(
          builder->family, LOOM_XDNA_REGISTER_FIELD_CORE_CONTROL_ENABLE,
          program->tile, NULL, 0, false, &disable)) {
    loom_aie2_builder_reject(builder,
                             LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
                             program->action_index, 0, 0, 0);
    return iree_ok_status();
  }
  reset_and_disable = reset;
  if (!loom_aie2_merge_update(builder, program->action_index, &disable,
                              &reset_and_disable)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_aie2_append_maskwrite32(builder, control_address,
                                                    reset_and_disable.mask,
                                                    reset_and_disable.value));
  if (program->needs_program_load) {
    const uint32_t word_count = (image->code_length + 3u) / 4u;
    uint32_t* words = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        builder->arena, word_count, sizeof(*words), (void**)&words));
    for (uint32_t i = 0; i < word_count; ++i) {
      uint32_t value = 0;
      for (uint32_t b = 0; b < 4; ++b) {
        const uint32_t offset = i * 4u + b;
        if (offset < image->code_length) {
          value |= (uint32_t)image->code[offset] << (b * 8u);
        }
      }
      words[i] = value;
    }
    if (!tile_facts) {
      loom_aie2_builder_reject(builder,
                               LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
                               program->action_index, 0, 0, 0);
      return iree_ok_status();
    }
    const uint64_t program_address = loom_xdna_array_tile_address(
        builder->family, program->tile,
        tile_facts->memory.program_configuration_offset);
    if (program_address > UINT32_MAX) {
      loom_aie2_builder_reject(
          builder, LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
          program->action_index, program_address, 0, UINT32_MAX);
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_aie2_append_blockwrite(
        builder, program->tile, (uint32_t)program_address, words, word_count));
  }
  IREE_RETURN_IF_ERROR(
      loom_aie2_append_maskwrite32(builder, control_address, reset.mask, 0));
  loom_aie2_field_update_t enable = {0};
  if (!loom_aie2_resolve_field_update(
          builder->family, LOOM_XDNA_REGISTER_FIELD_CORE_CONTROL_ENABLE,
          program->tile, NULL, 1, false, &enable)) {
    loom_aie2_builder_reject(builder,
                             LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
                             program->action_index, 0, 0, 0);
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_aie2_append_maskwrite32(builder, control_address,
                                                    enable.mask, enable.value));
  return iree_ok_status();
}

static iree_status_t loom_aie2_emit_program_completion(
    loom_aie2_builder_t* builder,
    const loom_aie2_array_program_plan_t* program) {
  IREE_RETURN_IF_ERROR(loom_aie2_append_maskpoll32(
      builder, (uint32_t)program->core_status_address,
      LOOM_AIE2_PRODUCT_CORE_DONE_BIT, LOOM_AIE2_PRODUCT_CORE_DONE_BIT));
  loom_aie2_field_update_t reset = {0};
  loom_aie2_field_update_t disable = {0};
  loom_aie2_field_update_t reset_and_disable = {0};
  if (!loom_aie2_resolve_field_update(
          builder->family, LOOM_XDNA_REGISTER_FIELD_CORE_CONTROL_RESET,
          program->tile, NULL, 1, false, &reset) ||
      !loom_aie2_resolve_field_update(
          builder->family, LOOM_XDNA_REGISTER_FIELD_CORE_CONTROL_ENABLE,
          program->tile, NULL, 0, false, &disable)) {
    loom_aie2_builder_reject(builder,
                             LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
                             program->action_index, 0, 0, 0);
    return iree_ok_status();
  }
  reset_and_disable = reset;
  if (!loom_aie2_merge_update(builder, program->action_index, &disable,
                              &reset_and_disable)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_aie2_append_maskwrite32(
      builder, (uint32_t)program->core_control_address, reset_and_disable.mask,
      reset_and_disable.value));
  return iree_ok_status();
}

static bool loom_aie2_shim_queue_start_field(
    loom_xdna_dma_direction_t direction,
    loom_xdna_register_field_id_t* out_field) {
  switch (direction) {
    case LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM:
      *out_field =
          LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_MM2S_TASK_QUEUE_START_BD_ID;
      return true;
    case LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY:
      *out_field =
          LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_TASK_QUEUE_START_BD_ID;
      return true;
  }
  return false;
}

static bool loom_aie2_compute_queue_start_field(
    loom_xdna_dma_direction_t direction,
    loom_xdna_register_field_id_t* out_field) {
  switch (direction) {
    case LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM:
      *out_field =
          LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_START_QUEUE_START_BD_ID;
      return true;
    case LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY:
      *out_field =
          LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_START_QUEUE_START_BD_ID;
      return true;
  }
  return false;
}

static bool loom_aie2_shim_status_field(
    loom_xdna_dma_direction_t direction,
    loom_xdna_register_field_id_t* out_field) {
  switch (direction) {
    case LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM:
      *out_field =
          LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_MM2S_STATUS_CHANNEL_RUNNING;
      return true;
    case LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY:
      *out_field =
          LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_STATUS_CHANNEL_RUNNING;
      return true;
  }
  return false;
}

static bool loom_aie2_compute_status_field(
    loom_xdna_dma_direction_t direction,
    loom_xdna_register_field_id_t* out_field) {
  switch (direction) {
    case LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM:
      *out_field =
          LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_STATUS_CHANNEL_RUNNING;
      return true;
    case LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY:
      *out_field =
          LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_STATUS_CHANNEL_RUNNING;
      return true;
  }
  return false;
}

static uint32_t loom_aie2_dma_status_mask(bool shim,
                                          loom_xdna_dma_direction_t direction) {
  static const loom_xdna_register_field_id_t kShimMm2sStatusFields[] = {
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_MM2S_STATUS_CHANNEL_RUNNING,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_MM2S_STATUS_STALLED_COMPLETION_TOKEN,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_MM2S_STATUS_STALLED_LOCK_ACQUIRE,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_MM2S_STATUS_STALLED_LOCK_RELEASE,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_MM2S_STATUS_STALLED_STREAM_BACKPRESSURE,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_MM2S_STATUS_TASK_QUEUE_SIZE,
  };
  static const loom_xdna_register_field_id_t kShimS2mmStatusFields[] = {
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_STATUS_CHANNEL_RUNNING,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_STATUS_STALLED_LOCK_ACQUIRE,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_STATUS_STALLED_LOCK_RELEASE,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_STATUS_STALLED_STREAM_STARVATION,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_STATUS_STALLED_TOKEN_OR_COUNT_FIFO,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_STATUS_TASK_QUEUE_SIZE,
  };
  static const loom_xdna_register_field_id_t kComputeMm2sStatusFields[] = {
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_STATUS_CHANNEL_RUNNING,
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_STATUS_STALLED_COMPLETION_TOKEN,
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_STATUS_STALLED_LOCK_ACQUIRE,
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_STATUS_STALLED_LOCK_RELEASE,
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_STATUS_STALLED_STREAM_BACKPRESSURE,
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_STATUS_TASK_QUEUE_SIZE,
  };
  static const loom_xdna_register_field_id_t kComputeS2mmStatusFields[] = {
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_STATUS_CHANNEL_RUNNING,
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_STATUS_STALLED_LOCK_ACQUIRE,
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_STATUS_STALLED_LOCK_RELEASE,
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_STATUS_STALLED_STREAM_STARVATION,
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_STATUS_STALLED_TOKEN_OR_COUNT_FIFO,
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_STATUS_TASK_QUEUE_SIZE,
  };
  const bool mm2s = direction == LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM;
  const loom_xdna_register_field_id_t* fields =
      shim ? (mm2s ? kShimMm2sStatusFields : kShimS2mmStatusFields)
           : (mm2s ? kComputeMm2sStatusFields : kComputeS2mmStatusFields);
  const iree_host_size_t count =
      shim ? (mm2s ? IREE_ARRAYSIZE(kShimMm2sStatusFields)
                   : IREE_ARRAYSIZE(kShimS2mmStatusFields))
           : (mm2s ? IREE_ARRAYSIZE(kComputeMm2sStatusFields)
                   : IREE_ARRAYSIZE(kComputeS2mmStatusFields));
  uint32_t mask = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    mask |= loom_aie2_field_mask(fields[i]);
  }
  return mask;
}

static iree_status_t loom_aie2_emit_dma_launch(
    loom_aie2_builder_t* builder, const loom_aie2_array_dma_plan_t* dma) {
  const loom_xdna_array_family_t* family = builder->family;
  const loom_xdna_tile_coordinate_t shim_tile = dma->shim_endpoint.tile;
  const loom_xdna_tile_coordinate_t compute_tile = dma->compute_endpoint.tile;

  uint32_t shim_words[8] = {0};
  for (uint32_t i = 0; i < dma->shim_endpoint.descriptor_word_count; ++i) {
    shim_words[i] = dma->shim_endpoint.descriptor_words[i];
  }
  if (dma->shim_endpoint.descriptor_word_count != 8) {
    loom_aie2_builder_reject(
        builder, LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
        dma->action_index, dma->shim_endpoint.descriptor_word_count, 8, 8);
    return iree_ok_status();
  }
  const uint16_t shim_descriptor_indices[] = {dma->shim_endpoint.descriptor};
  const uint64_t shim_descriptor_address = loom_xdna_register_field_address(
      family, LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD0_BUFFER_LENGTH,
      shim_tile, shim_descriptor_indices);
  if (shim_descriptor_address > UINT32_MAX) {
    loom_aie2_builder_reject(
        builder, LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
        dma->action_index, shim_descriptor_address, 0, UINT32_MAX);
    return iree_ok_status();
  }
  const uint32_t shim_record_start = (uint32_t)builder->current_length;
  IREE_RETURN_IF_ERROR(loom_aie2_append_blockwrite(
      builder, shim_tile, (uint32_t)shim_descriptor_address, shim_words, 8));
  const loom_xdna_tile_facts_t* shim_facts =
      loom_xdna_array_tile_facts(family, shim_tile);
  if (!shim_facts || dma->binding >= builder->plan->binding_count ||
      builder->plan->bindings[dma->binding].kind !=
          LOOM_AIE2_ARRAY_BINDING_KIND_BUFFER) {
    loom_aie2_builder_reject(
        builder, LOOM_AIE2_PRODUCT_ISSUE_BINDING, dma->action_index,
        dma->binding, 0,
        builder->plan->binding_count ? builder->plan->binding_count - 1 : 0);
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_aie2_append_relocation(
      builder, shim_record_start + 16u + 4u, dma->binding,
      (int64_t)dma->relocation_addend, IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIAS,
      IREE_XDNA_TRANSACTION_DMA_ADDRESS_MAXIMUM,
      shim_facts->dma.address_alignment));

  uint32_t compute_words[8] = {0};
  for (uint32_t i = 0; i < dma->compute_endpoint.descriptor_word_count; ++i) {
    compute_words[i] = dma->compute_endpoint.descriptor_words[i];
  }
  if (dma->compute_endpoint.descriptor_word_count != 6) {
    loom_aie2_builder_reject(
        builder, LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
        dma->action_index, dma->compute_endpoint.descriptor_word_count, 6, 6);
    return iree_ok_status();
  }
  const uint16_t compute_descriptor_indices[] = {
      dma->compute_endpoint.descriptor};
  const uint64_t compute_descriptor_address = loom_xdna_register_field_address(
      family,
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD0_BUFFER_LENGTH,
      compute_tile, compute_descriptor_indices);
  if (compute_descriptor_address > UINT32_MAX) {
    loom_aie2_builder_reject(
        builder, LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
        dma->action_index, compute_descriptor_address, 0, UINT32_MAX);
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_aie2_append_blockwrite(
      builder, compute_tile, (uint32_t)compute_descriptor_address,
      compute_words, 6));

  loom_xdna_register_field_id_t shim_start_field = 0;
  loom_xdna_register_field_id_t compute_start_field = 0;
  if (!loom_aie2_shim_queue_start_field(dma->shim_endpoint.direction,
                                        &shim_start_field) ||
      !loom_aie2_compute_queue_start_field(dma->compute_endpoint.direction,
                                           &compute_start_field)) {
    loom_aie2_builder_reject(builder,
                             LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
                             dma->action_index, 0, 0, 0);
    return iree_ok_status();
  }
  const uint16_t shim_engine_indices[] = {dma->shim_endpoint.engine};
  const uint16_t compute_engine_indices[] = {dma->compute_endpoint.engine};
  const uint64_t shim_queue_address = loom_xdna_register_field_address(
      family, shim_start_field, shim_tile, shim_engine_indices);
  const uint64_t compute_queue_address = loom_xdna_register_field_address(
      family, compute_start_field, compute_tile, compute_engine_indices);
  if (shim_queue_address > UINT32_MAX || compute_queue_address > UINT32_MAX) {
    loom_aie2_builder_reject(
        builder, LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
        dma->action_index, shim_queue_address, 0, UINT32_MAX);
    return iree_ok_status();
  }
  const uint32_t shim_queue_value = loom_xdna_register_field_encode(
      shim_start_field, dma->shim_endpoint.descriptor);
  const uint32_t compute_queue_value = loom_xdna_register_field_encode(
      compute_start_field, dma->compute_endpoint.descriptor);
  if (dma->load) {
    // Arm the compute S2MM receiver before the shim MM2S sender.
    IREE_RETURN_IF_ERROR(loom_aie2_append_write32(
        builder, (uint32_t)compute_queue_address, compute_queue_value));
    IREE_RETURN_IF_ERROR(loom_aie2_append_write32(
        builder, (uint32_t)shim_queue_address, shim_queue_value));
  } else {
    // Arm the shim S2MM receiver before the compute MM2S sender.
    IREE_RETURN_IF_ERROR(loom_aie2_append_write32(
        builder, (uint32_t)shim_queue_address, shim_queue_value));
    IREE_RETURN_IF_ERROR(loom_aie2_append_write32(
        builder, (uint32_t)compute_queue_address, compute_queue_value));
  }
  return iree_ok_status();
}

static iree_status_t loom_aie2_emit_dma_completion(
    loom_aie2_builder_t* builder, const loom_aie2_array_dma_plan_t* dma) {
  const loom_xdna_array_family_t* family = builder->family;
  const loom_xdna_tile_coordinate_t shim_tile = dma->shim_endpoint.tile;
  const loom_xdna_tile_coordinate_t compute_tile = dma->compute_endpoint.tile;
  loom_xdna_register_field_id_t shim_status_field = 0;
  loom_xdna_register_field_id_t compute_status_field = 0;
  if (!loom_aie2_shim_status_field(dma->shim_endpoint.direction,
                                   &shim_status_field) ||
      !loom_aie2_compute_status_field(dma->compute_endpoint.direction,
                                      &compute_status_field)) {
    loom_aie2_builder_reject(builder,
                             LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
                             dma->action_index, 0, 0, 0);
    return iree_ok_status();
  }
  const uint16_t shim_indices[] = {dma->shim_endpoint.engine};
  const uint16_t compute_indices[] = {dma->compute_endpoint.engine};
  const uint64_t shim_status_address = loom_xdna_register_field_address(
      family, shim_status_field, shim_tile, shim_indices);
  const uint64_t compute_status_address = loom_xdna_register_field_address(
      family, compute_status_field, compute_tile, compute_indices);
  if (shim_status_address > UINT32_MAX || compute_status_address > UINT32_MAX) {
    loom_aie2_builder_reject(
        builder, LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
        dma->action_index, shim_status_address, 0, UINT32_MAX);
    return iree_ok_status();
  }
  const uint32_t shim_mask =
      loom_aie2_dma_status_mask(true, dma->shim_endpoint.direction);
  const uint32_t compute_mask =
      loom_aie2_dma_status_mask(false, dma->compute_endpoint.direction);
  IREE_RETURN_IF_ERROR(loom_aie2_append_maskpoll32(
      builder, (uint32_t)shim_status_address, shim_mask, 0));
  IREE_RETURN_IF_ERROR(loom_aie2_append_maskpoll32(
      builder, (uint32_t)compute_status_address, compute_mask, 0));
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Product assembly
//===----------------------------------------------------------------------===//

static iree_status_t loom_aie2_emit_commands(loom_aie2_builder_t* builder) {
  const loom_aie2_array_plan_t* plan = builder->plan;
  const uint32_t command_capacity = plan->group_count ? plan->group_count : 1u;
  if (command_capacity > IREE_XDNA_TRANSACTION_MAX_TABLE_RECORD_COUNT) {
    loom_aie2_builder_reject(builder, LOOM_AIE2_PRODUCT_ISSUE_TABLE_COUNT,
                             UINT32_MAX, command_capacity, 1,
                             IREE_XDNA_TRANSACTION_MAX_TABLE_RECORD_COUNT);
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      builder->arena, command_capacity, sizeof(*builder->commands),
      (void**)&builder->commands));
  builder->command_capacity = command_capacity;
  memset(builder->commands, 0, command_capacity * sizeof(*builder->commands));

  IREE_RETURN_IF_ERROR(loom_aie2_begin_command(builder));
  IREE_RETURN_IF_ERROR(loom_aie2_emit_initialization(builder));
  if (builder->rejected) {
    return iree_ok_status();
  }
  for (uint32_t group_index = 0; group_index < plan->group_count;
       ++group_index) {
    if (group_index != 0) {
      IREE_RETURN_IF_ERROR(loom_aie2_finish_command(builder));
      if (builder->rejected) {
        return iree_ok_status();
      }
      IREE_RETURN_IF_ERROR(loom_aie2_begin_command(builder));
    }
    const loom_aie2_array_group_plan_t* group = &plan->groups[group_index];
    if ((uint64_t)group->action_start + group->action_count >
        plan->action_count) {
      loom_aie2_builder_reject(
          builder, LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION, group_index,
          group->action_start, 0, plan->action_count);
      return iree_ok_status();
    }
    // Launch every action in the completion group before waiting on any.
    for (uint32_t i = 0; i < group->action_count; ++i) {
      const loom_aie2_array_action_plan_t* action =
          &plan->actions[group->action_start + i];
      if (action->kind == LOOM_AIE2_ARRAY_ACTION_PROGRAM_RUN) {
        if (action->plan_index >= plan->program_count) {
          loom_aie2_builder_reject(
              builder, LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_UNRESOLVED,
              action->plan_index, action->plan_index, 0, plan->program_count);
          return iree_ok_status();
        }
        const loom_aie2_array_program_plan_t* program =
            &plan->programs[action->plan_index];
        const loom_aie2_program_image_t* image =
            loom_aie2_find_program(builder->programs, program->entry);
        if (!image) {
          loom_aie2_builder_reject(
              builder, LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_UNRESOLVED,
              action->plan_index, action->plan_index, 0,
              builder->programs ? builder->programs->program_count : 0);
          return iree_ok_status();
        }
        IREE_RETURN_IF_ERROR(
            loom_aie2_emit_program_launch(builder, program, image));
      } else if (action->kind == LOOM_AIE2_ARRAY_ACTION_DMA_LOAD ||
                 action->kind == LOOM_AIE2_ARRAY_ACTION_DMA_STORE) {
        if (action->plan_index >= plan->dma_count) {
          loom_aie2_builder_reject(
              builder, LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
              action->plan_index, action->plan_index, 0, plan->dma_count);
          return iree_ok_status();
        }
        IREE_RETURN_IF_ERROR(loom_aie2_emit_dma_launch(
            builder, &plan->dmas[action->plan_index]));
      } else {
        loom_aie2_builder_reject(builder,
                                 LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
                                 group_index, action->kind, 0, 0);
        return iree_ok_status();
      }
      if (builder->rejected) {
        return iree_ok_status();
      }
    }
    // Wait for all completion resources in the group.
    for (uint32_t i = 0; i < group->action_count; ++i) {
      const loom_aie2_array_action_plan_t* action =
          &plan->actions[group->action_start + i];
      if (action->kind == LOOM_AIE2_ARRAY_ACTION_PROGRAM_RUN) {
        IREE_RETURN_IF_ERROR(loom_aie2_emit_program_completion(
            builder, &plan->programs[action->plan_index]));
      }
      if (builder->rejected) {
        return iree_ok_status();
      }
    }
    for (uint32_t i = 0; i < group->action_count; ++i) {
      const loom_aie2_array_action_plan_t* action =
          &plan->actions[group->action_start + i];
      if (action->kind == LOOM_AIE2_ARRAY_ACTION_DMA_LOAD ||
          action->kind == LOOM_AIE2_ARRAY_ACTION_DMA_STORE) {
        IREE_RETURN_IF_ERROR(loom_aie2_emit_dma_completion(
            builder, &plan->dmas[action->plan_index]));
      }
      if (builder->rejected) {
        return iree_ok_status();
      }
    }
  }
  IREE_RETURN_IF_ERROR(loom_aie2_finish_command(builder));
  return iree_ok_status();
}

static bool loom_aie2_transaction_binding(
    const loom_aie2_array_binding_plan_t* binding,
    iree_xdna_transaction_binding_record_t* out_record) {
  *out_record = (iree_xdna_transaction_binding_record_t){0};
  if (binding->kind == LOOM_AIE2_ARRAY_BINDING_KIND_NONE) {
    return true;
  }
  if (binding->kind != LOOM_AIE2_ARRAY_BINDING_KIND_BUFFER ||
      binding->access == 0 ||
      (binding->access & ~(LOOM_AIE2_ARRAY_BINDING_ACCESS_READ |
                           LOOM_AIE2_ARRAY_BINDING_ACCESS_WRITE)) != 0 ||
      binding->minimum_alignment == 0 ||
      !iree_is_power_of_two_uint64(binding->minimum_alignment)) {
    return false;
  }
  uint16_t access = 0;
  if (binding->access & LOOM_AIE2_ARRAY_BINDING_ACCESS_READ) {
    access |= IREE_XDNA_TRANSACTION_BINDING_ACCESS_READ;
  }
  if (binding->access & LOOM_AIE2_ARRAY_BINDING_ACCESS_WRITE) {
    access |= IREE_XDNA_TRANSACTION_BINDING_ACCESS_WRITE;
  }
  *out_record = (iree_xdna_transaction_binding_record_t){
      .kind = IREE_XDNA_TRANSACTION_BINDING_KIND_BUFFER,
      .address_space = IREE_XDNA_TRANSACTION_BINDING_ADDRESS_SPACE_GLOBAL,
      .access = access,
      .usage = IREE_XDNA_TRANSACTION_BINDING_USAGE_DEVICE_VISIBLE,
      .minimum_byte_length = binding->minimum_byte_length,
      .minimum_alignment = binding->minimum_alignment,
      .minimum_byte_offset = 0,
      .maximum_byte_offset = UINT64_MAX,
  };
  return true;
}

iree_status_t loom_aie2_transaction_product_emit(
    const loom_aie2_array_plan_t* plan, const loom_aie2_program_set_t* programs,
    const loom_aie2_transaction_product_options_t* options,
    iree_arena_allocator_t* arena, bool* out_emitted,
    loom_aie2_transaction_product_t* out_product,
    loom_aie2_product_issue_t* out_issue) {
  *out_emitted = false;
  *out_product = (loom_aie2_transaction_product_t){0};
  if (out_issue) {
    *out_issue = (loom_aie2_product_issue_t){0};
  }
  if (!plan || !options || !arena) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "plan, options, and arena are required");
  }
  if (!plan->family ||
      plan->family->architecture != LOOM_XDNA_ARCHITECTURE_AIE2) {
    loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_FAMILY,
                            UINT32_MAX, UINT32_MAX, 0, 0);
    return iree_ok_status();
  }
  const loom_xdna_array_family_t* family = plan->family;
  if (options->entry_name.size == 0 ||
      options->entry_name.size > IREE_XDNA_ELF_MAX_ENTRY_NAME_LENGTH) {
    loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_ENTRY_NAME,
                            UINT32_MAX, options->entry_name.size, 1,
                            IREE_XDNA_ELF_MAX_ENTRY_NAME_LENGTH);
    return iree_ok_status();
  }
  const uint16_t required_columns =
      options->column_count ? options->column_count : family->column_count;
  if (required_columns == 0 || required_columns > family->column_count ||
      required_columns > IREE_XDNA_TRANSACTION_USABLE_COLUMN_COUNT) {
    loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_COLUMN_COUNT,
                            UINT32_MAX, required_columns, 1,
                            IREE_XDNA_TRANSACTION_USABLE_COLUMN_COUNT);
    return iree_ok_status();
  }
  const uint8_t header_columns =
      options->header_column_count
          ? options->header_column_count
          : IREE_XDNA_TRANSACTION_CANONICAL_HEADER_COLUMN_COUNT;
  if (header_columns != 4 &&
      header_columns != IREE_XDNA_TRANSACTION_CANONICAL_HEADER_COLUMN_COUNT) {
    loom_aie2_product_issue(
        out_issue, LOOM_AIE2_PRODUCT_ISSUE_HEADER_COLUMN_COUNT, UINT32_MAX,
        header_columns, 4, IREE_XDNA_TRANSACTION_CANONICAL_HEADER_COLUMN_COUNT);
    return iree_ok_status();
  }
  const uint32_t max_chain_commands =
      options->max_chain_commands ? options->max_chain_commands
                                  : IREE_XDNA_TRANSACTION_MAX_CHAIN_COMMANDS;
  if (max_chain_commands == 0 ||
      max_chain_commands > IREE_XDNA_TRANSACTION_MAX_CHAIN_COMMANDS) {
    loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_CHAIN_LIMIT,
                            UINT32_MAX, max_chain_commands, 1,
                            IREE_XDNA_TRANSACTION_MAX_CHAIN_COMMANDS);
    return iree_ok_status();
  }
  if (plan->binding_count > IREE_XDNA_TRANSACTION_MAX_TABLE_RECORD_COUNT ||
      plan->dma_count > IREE_XDNA_TRANSACTION_MAX_TABLE_RECORD_COUNT ||
      plan->group_count > IREE_XDNA_TRANSACTION_MAX_TABLE_RECORD_COUNT) {
    loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_TABLE_COUNT,
                            UINT32_MAX, plan->group_count, 0,
                            IREE_XDNA_TRANSACTION_MAX_TABLE_RECORD_COUNT);
    return iree_ok_status();
  }
  for (uint32_t i = 0; i < plan->binding_count; ++i) {
    iree_xdna_transaction_binding_record_t ignored = {0};
    if (!loom_aie2_transaction_binding(&plan->bindings[i], &ignored)) {
      loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_BINDING, i,
                              plan->bindings[i].kind, 1, 3);
      return iree_ok_status();
    }
  }

  loom_aie2_builder_t builder = {
      .plan = plan,
      .family = family,
      .programs = programs,
      .options = options,
      .arena = arena,
      .issue = out_issue,
      .header_column_count = header_columns,
  };
  IREE_RETURN_IF_ERROR(loom_aie2_emit_commands(&builder));
  if (builder.rejected) {
    return iree_ok_status();
  }
  if (builder.command_count == 0) {
    loom_aie2_product_issue(out_issue,
                            LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
                            UINT32_MAX, 0, 1, 1);
    return iree_ok_status();
  }
  const uint32_t invocation_count =
      (builder.command_count + max_chain_commands - 1u) / max_chain_commands;
  if (builder.command_count > IREE_XDNA_TRANSACTION_MAX_TABLE_RECORD_COUNT ||
      builder.relocation_count > IREE_XDNA_TRANSACTION_MAX_TABLE_RECORD_COUNT ||
      invocation_count > IREE_XDNA_TRANSACTION_MAX_TABLE_RECORD_COUNT) {
    loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_TABLE_COUNT,
                            UINT32_MAX, builder.command_count, 0,
                            IREE_XDNA_TRANSACTION_MAX_TABLE_RECORD_COUNT);
    return iree_ok_status();
  }

  // Sort relocations by destination-ordered byte offset.
  for (uint32_t i = 1; i < builder.relocation_count; ++i) {
    loom_aie2_temp_relocation_t key = builder.relocations[i];
    const uint64_t key_offset =
        (uint64_t)key.command_index *
            IREE_XDNA_TRANSACTION_INSTRUCTION_ALIGNMENT +
        key.command_offset;
    uint32_t j = i;
    while (j > 0) {
      const loom_aie2_temp_relocation_t* previous = &builder.relocations[j - 1];
      const uint64_t previous_offset =
          (uint64_t)previous->command_index *
              IREE_XDNA_TRANSACTION_INSTRUCTION_ALIGNMENT +
          previous->command_offset;
      if (previous_offset <= key_offset) {
        break;
      }
      builder.relocations[j] = builder.relocations[j - 1];
      --j;
    }
    builder.relocations[j] = key;
  }

  uint64_t payload_length = 0;
  for (uint32_t i = 0; i < builder.command_count; ++i) {
    if (payload_length + builder.commands[i].length > UINT32_MAX) {
      loom_aie2_product_issue(out_issue,
                              LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
                              UINT32_MAX, payload_length, 0, UINT32_MAX);
      return iree_ok_status();
    }
    payload_length += builder.commands[i].length;
  }
  uint8_t* payload = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      arena, payload_length ? payload_length : 1, (void**)&payload));
  uint32_t source_offset = 0;
  for (uint32_t i = 0; i < builder.command_count; ++i) {
    memcpy(payload + source_offset, builder.commands[i].data,
           builder.commands[i].length);
    source_offset += builder.commands[i].length;
  }

  iree_xdna_transaction_load_record_t* loads = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, builder.command_count, sizeof(*loads), (void**)&loads));
  iree_xdna_transaction_command_record_t* commands = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, builder.command_count, sizeof(*commands), (void**)&commands));
  uint32_t cumulative_source = 0;
  for (uint32_t i = 0; i < builder.command_count; ++i) {
    const uint32_t destination_offset =
        i * (uint32_t)IREE_XDNA_TRANSACTION_INSTRUCTION_ALIGNMENT;
    loads[i] = (iree_xdna_transaction_load_record_t){
        .allocation_ordinal = 0,
        .destination_offset = destination_offset,
        .source_offset = cumulative_source,
        .file_size = builder.commands[i].length,
        .memory_size = builder.commands[i].length,
        .alignment = 4,
    };
    cumulative_source += builder.commands[i].length;
    commands[i] = (iree_xdna_transaction_command_record_t){
        .allocation_use = 0,
        .byte_offset = destination_offset,
        .byte_length = builder.commands[i].length,
        .flags = 0,
    };
  }
  const uint64_t allocation_byte_length =
      (uint64_t)(builder.command_count - 1u) *
          IREE_XDNA_TRANSACTION_INSTRUCTION_ALIGNMENT +
      builder.commands[builder.command_count - 1u].length;
  const iree_xdna_transaction_allocation_record_t allocation = {
      .domain = IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_COMMAND,
      .flags = 0,
      .byte_length = allocation_byte_length,
      .alignment = IREE_XDNA_TRANSACTION_INSTRUCTION_ALIGNMENT,
      .first_load = 0,
      .load_count = builder.command_count,
  };
  const uint32_t allocation_use = 0;

  iree_xdna_transaction_binding_record_t* bindings = NULL;
  if (plan->binding_count) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, plan->binding_count, sizeof(*bindings), (void**)&bindings));
    for (uint32_t i = 0; i < plan->binding_count; ++i) {
      if (!loom_aie2_transaction_binding(&plan->bindings[i], &bindings[i])) {
        loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_BINDING, i,
                                plan->bindings[i].kind, 1, 3);
        return iree_ok_status();
      }
    }
  }

  iree_xdna_transaction_invocation_record_t* invocations = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, invocation_count, sizeof(*invocations), (void**)&invocations));
  uint32_t next_command = 0;
  for (uint32_t i = 0; i < invocation_count; ++i) {
    const uint32_t remaining = builder.command_count - next_command;
    const uint32_t command_count = iree_min(max_chain_commands, remaining);
    invocations[i] = (iree_xdna_transaction_invocation_record_t){
        .first_command = next_command,
        .command_count = command_count,
        .next_invocation = i + 1u < invocation_count ? i + 1u : i,
        .flags = 0,
    };
    next_command += command_count;
  }

  iree_xdna_transaction_relocation_record_t* relocations = NULL;
  if (builder.relocation_count) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, builder.relocation_count,
                                  sizeof(*relocations), (void**)&relocations));
    for (uint32_t i = 0; i < builder.relocation_count; ++i) {
      const loom_aie2_temp_relocation_t* source = &builder.relocations[i];
      relocations[i] = (iree_xdna_transaction_relocation_record_t){
          .destination_use = 0,
          .source_ordinal = source->source_ordinal,
          .byte_offset =
              (uint32_t)((uint64_t)source->command_index *
                             IREE_XDNA_TRANSACTION_INSTRUCTION_ALIGNMENT +
                         source->command_offset),
          .kind = IREE_XDNA_TRANSACTION_RELOCATION_KIND_DMA_ADDRESS_48,
          .addend = source->addend,
          .minimum_value = source->minimum_value,
          .maximum_value = source->maximum_value,
          .alignment = source->alignment,
      };
    }
  }

  const iree_xdna_transaction_entry_record_t entry = {
      .name_offset = 0,
      .name_length = (uint32_t)options->entry_name.size,
      .first_allocation_use = 0,
      .allocation_use_count = 1,
      .first_binding = 0,
      .binding_count = plan->binding_count,
      .first_static_relocation = 0,
      .static_relocation_count = 0,
      .first_dynamic_relocation = 0,
      .dynamic_relocation_count = builder.relocation_count,
      .first_command = 0,
      .command_count = builder.command_count,
      .first_invocation = 0,
      .invocation_count = invocation_count,
  };

  iree_xdna_transaction_header_t header = {0};
  iree_xdna_transaction_header_initialize_phoenix(required_columns,
                                                  header_columns, &header);
  const iree_xdna_transaction_desc_t desc = {
      .header = header,
      .allocations = &allocation,
      .allocation_count = 1,
      .allocation_uses = &allocation_use,
      .allocation_use_count = 1,
      .loads = loads,
      .load_count = builder.command_count,
      .entries = &entry,
      .entry_count = 1,
      .bindings = bindings,
      .binding_count = plan->binding_count,
      .relocations = relocations,
      .relocation_count = builder.relocation_count,
      .commands = commands,
      .command_count = builder.command_count,
      .invocations = invocations,
      .invocation_count = invocation_count,
      .names = iree_make_const_byte_span(options->entry_name.data,
                                         options->entry_name.size),
      .payload = iree_make_const_byte_span(payload, (size_t)payload_length),
  };
  uint32_t image_size = 0;
  iree_xdna_transaction_issue_t transaction_issue = {0};
  iree_status_t status =
      iree_xdna_transaction_image_size(&desc, &image_size, &transaction_issue);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_SERIALIZE,
                            transaction_issue.record_ordinal,
                            transaction_issue.actual, transaction_issue.minimum,
                            transaction_issue.maximum);
    return iree_ok_status();
  }
  uint8_t* image = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(arena, image_size, (void**)&image));
  status = iree_xdna_transaction_image_serialize(
      &desc, iree_make_byte_span(image, image_size), &transaction_issue);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_SERIALIZE,
                            transaction_issue.record_ordinal,
                            transaction_issue.actual, transaction_issue.minimum,
                            transaction_issue.maximum);
    return iree_ok_status();
  }
  *out_product = (loom_aie2_transaction_product_t){
      .image = iree_make_byte_span(image, image_size),
      .command_count = builder.command_count,
      .invocation_count = invocation_count,
      .binding_count = plan->binding_count,
      .relocation_count = builder.relocation_count,
  };
  *out_emitted = true;
  return iree_ok_status();
}

typedef struct loom_aie2_single_product_t {
  loom_aie2_transaction_product_t product;
  iree_xdna_transaction_image_t image;
  iree_string_view_t name;
  uint32_t command_base;
} loom_aie2_single_product_t;

iree_status_t loom_aie2_transaction_product_emit_entries(
    const loom_aie2_transaction_product_entry_t* entries, uint32_t entry_count,
    const loom_aie2_transaction_product_options_t* options,
    iree_arena_allocator_t* arena, bool* out_emitted,
    loom_aie2_transaction_product_t* out_product,
    loom_aie2_product_issue_t* out_issue) {
  *out_emitted = false;
  *out_product = (loom_aie2_transaction_product_t){0};
  if (out_issue) {
    *out_issue = (loom_aie2_product_issue_t){0};
  }
  if (!entries || entry_count == 0 || !options || !arena) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "entries, options, and arena are required");
  }
  const loom_xdna_array_family_t* first_family =
      entries[0].plan ? entries[0].plan->family : NULL;
  if (!first_family ||
      first_family->architecture != LOOM_XDNA_ARCHITECTURE_AIE2) {
    loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_FAMILY,
                            UINT32_MAX, UINT32_MAX, 0, 0);
    return iree_ok_status();
  }
  const uint16_t required_columns = options->column_count
                                        ? options->column_count
                                        : first_family->column_count;
  const uint8_t header_columns =
      options->header_column_count
          ? options->header_column_count
          : IREE_XDNA_TRANSACTION_CANONICAL_HEADER_COLUMN_COUNT;
  if (header_columns != 4 &&
      header_columns != IREE_XDNA_TRANSACTION_CANONICAL_HEADER_COLUMN_COUNT) {
    loom_aie2_product_issue(
        out_issue, LOOM_AIE2_PRODUCT_ISSUE_HEADER_COLUMN_COUNT, UINT32_MAX,
        header_columns, 4, IREE_XDNA_TRANSACTION_CANONICAL_HEADER_COLUMN_COUNT);
    return iree_ok_status();
  }
  const uint32_t max_chain_commands =
      options->max_chain_commands ? options->max_chain_commands
                                  : IREE_XDNA_TRANSACTION_MAX_CHAIN_COMMANDS;
  if (max_chain_commands == 0 ||
      max_chain_commands > IREE_XDNA_TRANSACTION_MAX_CHAIN_COMMANDS) {
    loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_CHAIN_LIMIT,
                            UINT32_MAX, max_chain_commands, 1,
                            IREE_XDNA_TRANSACTION_MAX_CHAIN_COMMANDS);
    return iree_ok_status();
  }
  loom_aie2_single_product_t* singles = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, entry_count, sizeof(*singles), (void**)&singles));
  memset(singles, 0, entry_count * sizeof(*singles));
  uint32_t total_commands = 0, total_invocations = 0, total_bindings = 0;
  uint32_t total_relocations = 0, total_name_bytes = 0;
  iree_xdna_transaction_target_t parse_target = {};
  iree_xdna_transaction_target_initialize_phoenix(required_columns,
                                                  &parse_target);
  for (uint32_t i = 0; i < entry_count; ++i) {
    if (!entries[i].plan || !entries[i].plan->family ||
        entries[i].plan->family->architecture != LOOM_XDNA_ARCHITECTURE_AIE2 ||
        (options->column_count == 0 &&
         entries[i].plan->family->column_count != first_family->column_count)) {
      loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_FAMILY, i,
                              UINT32_MAX, 0, 0);
      return iree_ok_status();
    }
    loom_aie2_transaction_product_options_t single_options = *options;
    single_options.entry_name = entries[i].entry_name;
    bool emitted = false;
    IREE_RETURN_IF_ERROR(loom_aie2_transaction_product_emit(
        entries[i].plan, entries[i].programs, &single_options, arena, &emitted,
        &singles[i].product, out_issue));
    if (!emitted) {
      return iree_ok_status();
    }
    iree_xdna_transaction_issue_t parse_issue = {0};
    IREE_RETURN_IF_ERROR(iree_xdna_transaction_image_parse(
        iree_make_const_byte_span(singles[i].product.image.data,
                                  singles[i].product.image.data_length),
        &parse_target, &singles[i].image, &parse_issue));
    const iree_xdna_transaction_entry_record_t row =
        iree_xdna_transaction_image_entry(&singles[i].image, 0);
    singles[i].name =
        iree_xdna_transaction_image_entry_name(&singles[i].image, &row);
    singles[i].command_base = total_commands;
    total_commands += singles[i].image.header.command_count;
    total_invocations += singles[i].image.header.invocation_count;
    total_bindings += singles[i].image.header.binding_count;
    total_relocations += row.dynamic_relocation_count;
    total_name_bytes += (uint32_t)singles[i].name.size;
  }
  iree_xdna_transaction_load_record_t* loads = NULL;
  iree_xdna_transaction_command_record_t* commands = NULL;
  iree_xdna_transaction_binding_record_t* bindings = NULL;
  iree_xdna_transaction_relocation_record_t* relocations = NULL;
  iree_xdna_transaction_invocation_record_t* invocations = NULL;
  iree_xdna_transaction_entry_record_t* merged_entries = NULL;
  uint8_t* names = NULL;
  uint8_t* payload = NULL;
  if (total_commands) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, total_commands, sizeof(*loads), (void**)&loads));
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, total_commands, sizeof(*commands), (void**)&commands));
  }
  if (total_bindings) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, total_bindings, sizeof(*bindings), (void**)&bindings));
  }
  if (total_relocations) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, total_relocations, sizeof(*relocations), (void**)&relocations));
  }
  if (total_invocations) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, total_invocations, sizeof(*invocations), (void**)&invocations));
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, entry_count, sizeof(*merged_entries), (void**)&merged_entries));
  if (total_name_bytes) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate(arena, total_name_bytes, (void**)&names));
  }
  uint64_t total_payload = 0;
  for (uint32_t i = 0; i < entry_count; ++i) {
    for (uint32_t c = 0; c < singles[i].image.header.command_count; ++c) {
      const iree_xdna_transaction_load_record_t load =
          iree_xdna_transaction_decode_load(
              singles[i].image.loads +
              (iree_host_size_t)c * IREE_XDNA_TRANSACTION_LOAD_RECORD_SIZE);
      total_payload += load.file_size;
    }
  }
  if (total_payload) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate(
        arena, (iree_host_size_t)total_payload, (void**)&payload));
  }
  uint32_t name_cursor = 0;
  uint32_t command_cursor = 0;
  uint32_t invocation_cursor = 0;
  uint32_t binding_cursor = 0;
  uint32_t relocation_cursor = 0;
  uint64_t payload_cursor = 0;
  for (uint32_t i = 0; i < entry_count; ++i) {
    const iree_xdna_transaction_image_t* image = &singles[i].image;
    const iree_xdna_transaction_entry_record_t single_entry =
        iree_xdna_transaction_image_entry(image, 0);
    const iree_host_size_t name_length = singles[i].name.size;
    memcpy(names + name_cursor, singles[i].name.data, name_length);
    merged_entries[i] = (iree_xdna_transaction_entry_record_t){
        .name_offset = name_cursor,
        .name_length = (uint32_t)name_length,
        .first_allocation_use = i,
        .allocation_use_count = 1,
        .first_binding = binding_cursor,
        .binding_count = image->header.binding_count,
        .first_static_relocation = relocation_cursor,
        .static_relocation_count = 0,
        .first_dynamic_relocation = relocation_cursor,
        .dynamic_relocation_count = single_entry.dynamic_relocation_count,
        .first_command = command_cursor,
        .command_count = image->header.command_count,
        .first_invocation = invocation_cursor,
        .invocation_count = image->header.invocation_count,
    };
    name_cursor += (uint32_t)name_length;
    for (uint32_t b = 0; b < image->header.binding_count; ++b) {
      bindings[binding_cursor++] =
          iree_xdna_transaction_image_binding(image, b);
    }
    for (uint32_t r = 0; r < single_entry.dynamic_relocation_count; ++r) {
      iree_xdna_transaction_relocation_record_t row =
          iree_xdna_transaction_image_relocation(image, r);
      // Source ordinals are entry-local binding indices; the destination
      // allocation is shared, so its byte offsets shift with the command base.
      row.byte_offset +=
          singles[i].command_base * IREE_XDNA_TRANSACTION_INSTRUCTION_ALIGNMENT;
      relocations[relocation_cursor++] = row;
    }
    for (uint32_t c = 0; c < image->header.command_count; ++c) {
      const iree_xdna_transaction_load_record_t load =
          iree_xdna_transaction_decode_load(
              image->loads +
              (iree_host_size_t)c * IREE_XDNA_TRANSACTION_LOAD_RECORD_SIZE);
      const iree_xdna_transaction_command_record_t command =
          iree_xdna_transaction_decode_command(
              image->commands +
              (iree_host_size_t)c * IREE_XDNA_TRANSACTION_COMMAND_RECORD_SIZE);
      memcpy(payload + payload_cursor, image->payload + load.source_offset,
             load.file_size);
      const uint32_t destination_offset =
          command_cursor * IREE_XDNA_TRANSACTION_INSTRUCTION_ALIGNMENT;
      loads[command_cursor] = (iree_xdna_transaction_load_record_t){
          .allocation_ordinal = 0,
          .destination_offset = destination_offset,
          .source_offset = (uint32_t)payload_cursor,
          .file_size = load.file_size,
          .memory_size = load.memory_size,
          .alignment = load.alignment,
      };
      commands[command_cursor] = (iree_xdna_transaction_command_record_t){
          .allocation_use = 0,
          .byte_offset = destination_offset,
          .byte_length = command.byte_length,
          .flags = 0,
      };
      payload_cursor += load.file_size;
      ++command_cursor;
    }
    for (uint32_t v = 0; v < image->header.invocation_count; ++v) {
      iree_xdna_transaction_invocation_record_t row =
          iree_xdna_transaction_decode_invocation(
              image->invocations +
              (iree_host_size_t)v *
                  IREE_XDNA_TRANSACTION_INVOCATION_RECORD_SIZE);
      invocations[invocation_cursor++] = row;
    }
  }
  for (uint32_t i = 1; i < total_relocations; ++i) {
    iree_xdna_transaction_relocation_record_t key = relocations[i];
    uint32_t j = i;
    while (j > 0 && relocations[j - 1].byte_offset > key.byte_offset) {
      relocations[j] = relocations[j - 1];
      --j;
    }
    relocations[j] = key;
  }
  if (total_commands == 0) {
    loom_aie2_product_issue(out_issue,
                            LOOM_AIE2_PRODUCT_ISSUE_TRANSACTION_OPERATION,
                            UINT32_MAX, 0, 1, 1);
    return iree_ok_status();
  }
  const uint64_t allocation_byte_length =
      (uint64_t)(total_commands - 1u) *
          IREE_XDNA_TRANSACTION_INSTRUCTION_ALIGNMENT +
      commands[total_commands - 1u].byte_length;
  const iree_xdna_transaction_allocation_record_t allocation = {
      .domain = IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_COMMAND,
      .flags = 0,
      .byte_length = allocation_byte_length,
      .alignment = IREE_XDNA_TRANSACTION_INSTRUCTION_ALIGNMENT,
      .first_load = 0,
      .load_count = total_commands,
  };
  uint32_t* allocation_uses = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, entry_count, sizeof(*allocation_uses), (void**)&allocation_uses));
  memset(allocation_uses, 0, entry_count * sizeof(*allocation_uses));
  iree_xdna_transaction_header_t header = {0};
  iree_xdna_transaction_header_initialize_phoenix(required_columns,
                                                  header_columns, &header);
  const iree_xdna_transaction_desc_t desc = {
      .header = header,
      .allocations = &allocation,
      .allocation_count = 1,
      .allocation_uses = allocation_uses,
      .allocation_use_count = entry_count,
      .loads = loads,
      .load_count = total_commands,
      .entries = merged_entries,
      .entry_count = entry_count,
      .bindings = bindings,
      .binding_count = total_bindings,
      .relocations = relocations,
      .relocation_count = total_relocations,
      .commands = commands,
      .command_count = total_commands,
      .invocations = invocations,
      .invocation_count = total_invocations,
      .names = iree_make_const_byte_span(names, total_name_bytes),
      .payload = iree_make_const_byte_span(payload, (size_t)total_payload),
  };
  uint32_t image_size = 0;
  iree_xdna_transaction_issue_t transaction_issue = {0};
  iree_status_t status =
      iree_xdna_transaction_image_size(&desc, &image_size, &transaction_issue);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_SERIALIZE,
                            transaction_issue.record_ordinal,
                            transaction_issue.actual, transaction_issue.minimum,
                            transaction_issue.maximum);
    return iree_ok_status();
  }
  uint8_t* image = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(arena, image_size, (void**)&image));
  status = iree_xdna_transaction_image_serialize(
      &desc, iree_make_byte_span(image, image_size), &transaction_issue);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_SERIALIZE,
                            transaction_issue.record_ordinal,
                            transaction_issue.actual, transaction_issue.minimum,
                            transaction_issue.maximum);
    return iree_ok_status();
  }
  *out_product = (loom_aie2_transaction_product_t){
      .image = iree_make_byte_span(image, image_size),
      .command_count = total_commands,
      .invocation_count = total_invocations,
      .binding_count = total_bindings,
      .relocation_count = total_relocations,
  };
  *out_emitted = true;
  return iree_ok_status();
}
