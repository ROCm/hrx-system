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
#include "loom/target/arch/amd/xdna/aie2/descriptors/low_registry.h"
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

    bool compiled = false;
    loom_aie2_leaf_contribution_t contribution = {0};
    IREE_RETURN_IF_ERROR(loom_aie2_leaf_compile(module, symbol->defining_op,
                                                &compile_options, arena,
                                                &compiled, &contribution));
    if (!compiled) {
      loom_aie2_product_issue(
          out_issue, LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_COMPILE, i, 0, 0, 0);
      return iree_ok_status();
    }
    if (contribution.call_fixup_count != 0) {
      loom_aie2_product_issue(out_issue,
                              LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_CALL_FIXUP, i,
                              contribution.call_fixup_count, 0, 0);
      return iree_ok_status();
    }
    const loom_xdna_tile_facts_t* tile_facts =
        loom_xdna_array_tile_facts(plan->family, program_plan->tile);
    const uint64_t maximum_code_length =
        tile_facts ? tile_facts->memory.program_capacity
                   : LOOM_AIE2_CORE_PROGRAM_MEMORY_SIZE;
    if (contribution.code_length == 0 ||
        contribution.code_length > maximum_code_length ||
        contribution.code_length > UINT32_MAX) {
      loom_aie2_product_issue(out_issue, LOOM_AIE2_PRODUCT_ISSUE_PROGRAM_CODE,
                              i, contribution.code_length, 1,
                              maximum_code_length);
      return iree_ok_status();
    }
    iree_string_view_t name = program_plan->entry_name;
    if (iree_string_view_is_empty(name)) {
      name = contribution.function_name;
    }
    images[image_count++] = (loom_aie2_program_image_t){
        .entry = entry,
        .name = name,
        .code = contribution.code,
        .code_length = (uint32_t)contribution.code_length,
        .stack_frame_byte_length = contribution.stack_frame_byte_length,
        .stack_storage_byte_length = contribution.stack_storage_byte_length,
        .stack_storage_minimum_alignment =
            contribution.stack_storage_minimum_alignment,
        .issue_cycle_count = contribution.issue_cycle_count,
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
