// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/schemas/xdna_transaction.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static void iree_xdna_transaction_store_u16(uint8_t* target, uint16_t value) {
  iree_unaligned_store_le_u16(target, value);
}

static void iree_xdna_transaction_store_u32(uint8_t* target, uint32_t value) {
  iree_unaligned_store_le_u32(target, value);
}

static void iree_xdna_transaction_store_u64(uint8_t* target, uint64_t value) {
  iree_unaligned_store_le_u64(target, value);
}

static iree_status_t iree_xdna_transaction_issue(
    iree_xdna_transaction_issue_t* issue,
    iree_xdna_transaction_issue_kind_t kind, uint32_t entry_ordinal,
    uint32_t record_ordinal, uint64_t actual, uint64_t minimum,
    uint64_t maximum, iree_status_code_t code, const char* format, ...) {
  if (issue != NULL) {
    *issue = (iree_xdna_transaction_issue_t){
        .kind = kind,
        .entry_ordinal = entry_ordinal,
        .record_ordinal = record_ordinal,
        .actual = actual,
        .minimum = minimum,
        .maximum = maximum,
    };
  }
  char message[256];
  va_list varargs;
  va_start(varargs, format);
  vsnprintf(message, sizeof(message), format, varargs);
  va_end(varargs);
  return iree_make_status(code, "%s", message);
}

static uint64_t iree_xdna_transaction_align_u64(uint64_t value,
                                                uint64_t alignment) {
  return (value + alignment - 1u) & ~(alignment - 1u);
}

static bool iree_xdna_transaction_range_fits(uint64_t offset, uint64_t length,
                                             uint64_t capacity) {
  return offset <= capacity && length <= capacity - offset;
}

static bool iree_xdna_transaction_add_u64(uint64_t lhs, uint64_t rhs,
                                          uint64_t* out_value) {
  if (lhs > UINT64_MAX - rhs) {
    return false;
  }
  *out_value = lhs + rhs;
  return true;
}

static bool iree_xdna_transaction_mul_u64(uint64_t lhs, uint64_t rhs,
                                          uint64_t* out_value) {
  if (lhs != 0 && rhs > UINT64_MAX / lhs) {
    return false;
  }
  *out_value = lhs * rhs;
  return true;
}

void iree_xdna_transaction_header_initialize_phoenix(
    uint16_t required_column_count, uint8_t header_column_count,
    iree_xdna_transaction_header_t* out_header) {
  *out_header = (iree_xdna_transaction_header_t){
      .magic = IREE_XDNA_TRANSACTION_MAGIC,
      .version = IREE_XDNA_TRANSACTION_VERSION,
      .header_byte_length = IREE_XDNA_TRANSACTION_HEADER_RECORD_SIZE,
      .target_generation = IREE_XDNA_TARGET_GENERATION_AIE2,
      .device_profile_revision = 1,
      .device_profile_id = IREE_XDNA_ELF_PROFILE_AIE2,
      .firmware_abi_id = IREE_XDNA_ELF_ABI_NPU1_TRANSACTION_0_1,
      .transaction_format_major = IREE_XDNA_TRANSACTION_FORMAT_MAJOR,
      .transaction_format_minor = IREE_XDNA_TRANSACTION_FORMAT_MINOR,
      .transaction_generation = IREE_XDNA_TRANSACTION_DEVICE_GENERATION,
      .transaction_header_column_count = header_column_count,
      .required_column_count = required_column_count,
      .required_row_count = IREE_XDNA_TRANSACTION_ROW_COUNT,
      .raw_column_origin = IREE_XDNA_TRANSACTION_RAW_COLUMN_ORIGIN,
      .raw_column_count = IREE_XDNA_TRANSACTION_RAW_COLUMN_COUNT,
      .raw_row_count = IREE_XDNA_TRANSACTION_RAW_ROW_COUNT,
      .raw_memory_row_count = IREE_XDNA_TRANSACTION_RAW_MEMORY_ROW_COUNT,
      .usable_column_count = IREE_XDNA_TRANSACTION_USABLE_COLUMN_COUNT,
      .physical_column_origin = IREE_XDNA_TRANSACTION_PHYSICAL_COLUMN_ORIGIN,
      .column_shift = IREE_XDNA_TRANSACTION_COLUMN_SHIFT,
      .row_shift = IREE_XDNA_TRANSACTION_ROW_SHIFT,
      .dma_address_bit_count = IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIT_COUNT,
      .raw_column_mask = IREE_XDNA_TRANSACTION_RAW_COLUMN_MASK,
      .available_column_mask = IREE_XDNA_TRANSACTION_AVAILABLE_COLUMN_MASK,
      .dma_address_bias = IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIAS,
  };
}

void iree_xdna_transaction_target_initialize_phoenix(
    uint16_t column_count, iree_xdna_transaction_target_t* out_target) {
  *out_target = (iree_xdna_transaction_target_t){
      .target_generation = IREE_XDNA_TARGET_GENERATION_AIE2,
      .device_profile_revision = 1,
      .device_profile_id = IREE_XDNA_ELF_PROFILE_AIE2,
      .firmware_abi_id = IREE_XDNA_ELF_ABI_NPU1_TRANSACTION_0_1,
      .column_count = column_count,
      .row_count = IREE_XDNA_TRANSACTION_ROW_COUNT,
      .instruction_alignment = IREE_XDNA_TRANSACTION_INSTRUCTION_ALIGNMENT,
      .instruction_byte_length_granularity =
          IREE_XDNA_TRANSACTION_INSTRUCTION_GRANULARITY,
      .dma_address_bias = IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIAS,
      .dma_address_bit_count = IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIT_COUNT,
  };
}

void iree_xdna_transaction_encode_header(
    const iree_xdna_transaction_header_t* value, uint8_t* storage) {
  memset(storage, 0, IREE_XDNA_TRANSACTION_HEADER_RECORD_SIZE);
  iree_xdna_transaction_store_u32(storage + 0, value->magic);
  iree_xdna_transaction_store_u16(storage + 4, value->version);
  iree_xdna_transaction_store_u16(storage + 6, value->header_byte_length);
  iree_xdna_transaction_store_u32(storage + 8, value->target_generation);
  iree_xdna_transaction_store_u32(storage + 12, value->device_profile_revision);
  iree_xdna_transaction_store_u64(storage + 16, value->device_profile_id);
  iree_xdna_transaction_store_u64(storage + 24, value->firmware_abi_id);
  storage[32] = value->transaction_format_major;
  storage[33] = value->transaction_format_minor;
  storage[34] = value->transaction_generation;
  storage[35] = value->transaction_header_column_count;
  iree_xdna_transaction_store_u16(storage + 36, value->required_column_count);
  iree_xdna_transaction_store_u16(storage + 38, value->required_row_count);
  iree_xdna_transaction_store_u16(storage + 40, value->raw_column_origin);
  iree_xdna_transaction_store_u16(storage + 42, value->raw_column_count);
  iree_xdna_transaction_store_u16(storage + 44, value->raw_row_count);
  iree_xdna_transaction_store_u16(storage + 46, value->raw_memory_row_count);
  iree_xdna_transaction_store_u16(storage + 48, value->usable_column_count);
  iree_xdna_transaction_store_u16(storage + 50, value->physical_column_origin);
  storage[52] = value->column_shift;
  storage[53] = value->row_shift;
  storage[54] = value->dma_address_bit_count;
  storage[55] = value->reserved0;
  iree_xdna_transaction_store_u64(storage + 56, value->raw_column_mask);
  iree_xdna_transaction_store_u64(storage + 64, value->available_column_mask);
  iree_xdna_transaction_store_u32(storage + 72, value->dma_address_bias);
  iree_xdna_transaction_store_u32(storage + 76, value->reserved1);
  iree_xdna_transaction_store_u32(storage + 80, value->allocation_count);
  iree_xdna_transaction_store_u32(storage + 84, value->allocation_use_count);
  iree_xdna_transaction_store_u32(storage + 88, value->load_count);
  iree_xdna_transaction_store_u32(storage + 92, value->entry_count);
  iree_xdna_transaction_store_u32(storage + 96, value->binding_count);
  iree_xdna_transaction_store_u32(storage + 100, value->relocation_count);
  iree_xdna_transaction_store_u32(storage + 104, value->command_count);
  iree_xdna_transaction_store_u32(storage + 108, value->invocation_count);
  iree_xdna_transaction_store_u32(storage + 112, value->string_byte_length);
  iree_xdna_transaction_store_u32(storage + 116, value->file_byte_length);
  iree_xdna_transaction_store_u64(storage + 120, value->reserved2);
}

iree_xdna_transaction_header_t iree_xdna_transaction_decode_header(
    const uint8_t* storage) {
  return (iree_xdna_transaction_header_t){
      .magic = iree_unaligned_load_le_u32(storage + 0),
      .version = iree_unaligned_load_le_u16(storage + 4),
      .header_byte_length = iree_unaligned_load_le_u16(storage + 6),
      .target_generation = iree_unaligned_load_le_u32(storage + 8),
      .device_profile_revision = iree_unaligned_load_le_u32(storage + 12),
      .device_profile_id = iree_unaligned_load_le_u64(storage + 16),
      .firmware_abi_id = iree_unaligned_load_le_u64(storage + 24),
      .transaction_format_major = storage[32],
      .transaction_format_minor = storage[33],
      .transaction_generation = storage[34],
      .transaction_header_column_count = storage[35],
      .required_column_count = iree_unaligned_load_le_u16(storage + 36),
      .required_row_count = iree_unaligned_load_le_u16(storage + 38),
      .raw_column_origin = iree_unaligned_load_le_u16(storage + 40),
      .raw_column_count = iree_unaligned_load_le_u16(storage + 42),
      .raw_row_count = iree_unaligned_load_le_u16(storage + 44),
      .raw_memory_row_count = iree_unaligned_load_le_u16(storage + 46),
      .usable_column_count = iree_unaligned_load_le_u16(storage + 48),
      .physical_column_origin = iree_unaligned_load_le_u16(storage + 50),
      .column_shift = storage[52],
      .row_shift = storage[53],
      .dma_address_bit_count = storage[54],
      .reserved0 = storage[55],
      .raw_column_mask = iree_unaligned_load_le_u64(storage + 56),
      .available_column_mask = iree_unaligned_load_le_u64(storage + 64),
      .dma_address_bias = iree_unaligned_load_le_u32(storage + 72),
      .reserved1 = iree_unaligned_load_le_u32(storage + 76),
      .allocation_count = iree_unaligned_load_le_u32(storage + 80),
      .allocation_use_count = iree_unaligned_load_le_u32(storage + 84),
      .load_count = iree_unaligned_load_le_u32(storage + 88),
      .entry_count = iree_unaligned_load_le_u32(storage + 92),
      .binding_count = iree_unaligned_load_le_u32(storage + 96),
      .relocation_count = iree_unaligned_load_le_u32(storage + 100),
      .command_count = iree_unaligned_load_le_u32(storage + 104),
      .invocation_count = iree_unaligned_load_le_u32(storage + 108),
      .string_byte_length = iree_unaligned_load_le_u32(storage + 112),
      .file_byte_length = iree_unaligned_load_le_u32(storage + 116),
      .reserved2 = iree_unaligned_load_le_u64(storage + 120),
  };
}

void iree_xdna_transaction_encode_allocation(
    const iree_xdna_transaction_allocation_record_t* value, uint8_t* storage) {
  memset(storage, 0, IREE_XDNA_TRANSACTION_ALLOCATION_RECORD_SIZE);
  iree_xdna_transaction_store_u32(storage + 0, value->domain);
  iree_xdna_transaction_store_u32(storage + 4, value->flags);
  iree_xdna_transaction_store_u64(storage + 8, value->byte_length);
  iree_xdna_transaction_store_u64(storage + 16, value->alignment);
  iree_xdna_transaction_store_u32(storage + 24, value->first_load);
  iree_xdna_transaction_store_u32(storage + 28, value->load_count);
}

iree_xdna_transaction_allocation_record_t
iree_xdna_transaction_decode_allocation(const uint8_t* storage) {
  return (iree_xdna_transaction_allocation_record_t){
      .domain = iree_unaligned_load_le_u32(storage + 0),
      .flags = iree_unaligned_load_le_u32(storage + 4),
      .byte_length = iree_unaligned_load_le_u64(storage + 8),
      .alignment = iree_unaligned_load_le_u64(storage + 16),
      .first_load = iree_unaligned_load_le_u32(storage + 24),
      .load_count = iree_unaligned_load_le_u32(storage + 28),
  };
}

void iree_xdna_transaction_encode_load(
    const iree_xdna_transaction_load_record_t* value, uint8_t* storage) {
  memset(storage, 0, IREE_XDNA_TRANSACTION_LOAD_RECORD_SIZE);
  iree_xdna_transaction_store_u32(storage + 0, value->allocation_ordinal);
  iree_xdna_transaction_store_u32(storage + 4, value->destination_offset);
  iree_xdna_transaction_store_u32(storage + 8, value->source_offset);
  iree_xdna_transaction_store_u32(storage + 12, value->file_size);
  iree_xdna_transaction_store_u32(storage + 16, value->memory_size);
  iree_xdna_transaction_store_u32(storage + 20, value->alignment);
}

iree_xdna_transaction_load_record_t iree_xdna_transaction_decode_load(
    const uint8_t* storage) {
  return (iree_xdna_transaction_load_record_t){
      .allocation_ordinal = iree_unaligned_load_le_u32(storage + 0),
      .destination_offset = iree_unaligned_load_le_u32(storage + 4),
      .source_offset = iree_unaligned_load_le_u32(storage + 8),
      .file_size = iree_unaligned_load_le_u32(storage + 12),
      .memory_size = iree_unaligned_load_le_u32(storage + 16),
      .alignment = iree_unaligned_load_le_u32(storage + 20),
  };
}

void iree_xdna_transaction_encode_entry(
    const iree_xdna_transaction_entry_record_t* value, uint8_t* storage) {
  memset(storage, 0, IREE_XDNA_TRANSACTION_ENTRY_RECORD_SIZE);
  iree_xdna_transaction_store_u32(storage + 0, value->name_offset);
  iree_xdna_transaction_store_u32(storage + 4, value->name_length);
  iree_xdna_transaction_store_u32(storage + 8, value->first_allocation_use);
  iree_xdna_transaction_store_u32(storage + 12, value->allocation_use_count);
  iree_xdna_transaction_store_u32(storage + 16, value->first_binding);
  iree_xdna_transaction_store_u32(storage + 20, value->binding_count);
  iree_xdna_transaction_store_u32(storage + 24, value->first_static_relocation);
  iree_xdna_transaction_store_u32(storage + 28, value->static_relocation_count);
  iree_xdna_transaction_store_u32(storage + 32,
                                  value->first_dynamic_relocation);
  iree_xdna_transaction_store_u32(storage + 36,
                                  value->dynamic_relocation_count);
  iree_xdna_transaction_store_u32(storage + 40, value->first_command);
  iree_xdna_transaction_store_u32(storage + 44, value->command_count);
  iree_xdna_transaction_store_u32(storage + 48, value->first_invocation);
  iree_xdna_transaction_store_u32(storage + 52, value->invocation_count);
}

iree_xdna_transaction_entry_record_t iree_xdna_transaction_decode_entry(
    const uint8_t* storage) {
  return (iree_xdna_transaction_entry_record_t){
      .name_offset = iree_unaligned_load_le_u32(storage + 0),
      .name_length = iree_unaligned_load_le_u32(storage + 4),
      .first_allocation_use = iree_unaligned_load_le_u32(storage + 8),
      .allocation_use_count = iree_unaligned_load_le_u32(storage + 12),
      .first_binding = iree_unaligned_load_le_u32(storage + 16),
      .binding_count = iree_unaligned_load_le_u32(storage + 20),
      .first_static_relocation = iree_unaligned_load_le_u32(storage + 24),
      .static_relocation_count = iree_unaligned_load_le_u32(storage + 28),
      .first_dynamic_relocation = iree_unaligned_load_le_u32(storage + 32),
      .dynamic_relocation_count = iree_unaligned_load_le_u32(storage + 36),
      .first_command = iree_unaligned_load_le_u32(storage + 40),
      .command_count = iree_unaligned_load_le_u32(storage + 44),
      .first_invocation = iree_unaligned_load_le_u32(storage + 48),
      .invocation_count = iree_unaligned_load_le_u32(storage + 52),
  };
}

void iree_xdna_transaction_encode_binding(
    const iree_xdna_transaction_binding_record_t* value, uint8_t* storage) {
  memset(storage, 0, IREE_XDNA_TRANSACTION_BINDING_RECORD_SIZE);
  iree_xdna_transaction_store_u16(storage + 0, value->kind);
  iree_xdna_transaction_store_u16(storage + 2, value->address_space);
  iree_xdna_transaction_store_u16(storage + 4, value->access);
  iree_xdna_transaction_store_u16(storage + 6, value->usage);
  iree_xdna_transaction_store_u64(storage + 8, value->minimum_byte_length);
  iree_xdna_transaction_store_u64(storage + 16, value->minimum_alignment);
  iree_xdna_transaction_store_u64(storage + 24, value->minimum_byte_offset);
  iree_xdna_transaction_store_u64(storage + 32, value->maximum_byte_offset);
}

iree_xdna_transaction_binding_record_t iree_xdna_transaction_decode_binding(
    const uint8_t* storage) {
  return (iree_xdna_transaction_binding_record_t){
      .kind = iree_unaligned_load_le_u16(storage + 0),
      .address_space = iree_unaligned_load_le_u16(storage + 2),
      .access = iree_unaligned_load_le_u16(storage + 4),
      .usage = iree_unaligned_load_le_u16(storage + 6),
      .minimum_byte_length = iree_unaligned_load_le_u64(storage + 8),
      .minimum_alignment = iree_unaligned_load_le_u64(storage + 16),
      .minimum_byte_offset = iree_unaligned_load_le_u64(storage + 24),
      .maximum_byte_offset = iree_unaligned_load_le_u64(storage + 32),
  };
}

void iree_xdna_transaction_encode_relocation(
    const iree_xdna_transaction_relocation_record_t* value, uint8_t* storage) {
  memset(storage, 0, IREE_XDNA_TRANSACTION_RELOCATION_RECORD_SIZE);
  iree_xdna_transaction_store_u32(storage + 0, value->destination_use);
  iree_xdna_transaction_store_u32(storage + 4, value->source_ordinal);
  iree_xdna_transaction_store_u32(storage + 8, value->byte_offset);
  iree_xdna_transaction_store_u32(storage + 12, value->kind);
  iree_xdna_transaction_store_u64(storage + 16, (uint64_t)value->addend);
  iree_xdna_transaction_store_u64(storage + 24, value->minimum_value);
  iree_xdna_transaction_store_u64(storage + 32, value->maximum_value);
  iree_xdna_transaction_store_u64(storage + 40, value->alignment);
}

iree_xdna_transaction_relocation_record_t
iree_xdna_transaction_decode_relocation(const uint8_t* storage) {
  return (iree_xdna_transaction_relocation_record_t){
      .destination_use = iree_unaligned_load_le_u32(storage + 0),
      .source_ordinal = iree_unaligned_load_le_u32(storage + 4),
      .byte_offset = iree_unaligned_load_le_u32(storage + 8),
      .kind = iree_unaligned_load_le_u32(storage + 12),
      .addend = (int64_t)iree_unaligned_load_le_u64(storage + 16),
      .minimum_value = iree_unaligned_load_le_u64(storage + 24),
      .maximum_value = iree_unaligned_load_le_u64(storage + 32),
      .alignment = iree_unaligned_load_le_u64(storage + 40),
  };
}

void iree_xdna_transaction_encode_command(
    const iree_xdna_transaction_command_record_t* value, uint8_t* storage) {
  memset(storage, 0, IREE_XDNA_TRANSACTION_COMMAND_RECORD_SIZE);
  iree_xdna_transaction_store_u32(storage + 0, value->allocation_use);
  iree_xdna_transaction_store_u32(storage + 4, value->byte_offset);
  iree_xdna_transaction_store_u32(storage + 8, value->byte_length);
  iree_xdna_transaction_store_u32(storage + 12, value->flags);
}

iree_xdna_transaction_command_record_t iree_xdna_transaction_decode_command(
    const uint8_t* storage) {
  return (iree_xdna_transaction_command_record_t){
      .allocation_use = iree_unaligned_load_le_u32(storage + 0),
      .byte_offset = iree_unaligned_load_le_u32(storage + 4),
      .byte_length = iree_unaligned_load_le_u32(storage + 8),
      .flags = iree_unaligned_load_le_u32(storage + 12),
  };
}

void iree_xdna_transaction_encode_invocation(
    const iree_xdna_transaction_invocation_record_t* value, uint8_t* storage) {
  memset(storage, 0, IREE_XDNA_TRANSACTION_INVOCATION_RECORD_SIZE);
  iree_xdna_transaction_store_u32(storage + 0, value->first_command);
  iree_xdna_transaction_store_u32(storage + 4, value->command_count);
  iree_xdna_transaction_store_u32(storage + 8, value->next_invocation);
  iree_xdna_transaction_store_u32(storage + 12, value->flags);
}

iree_xdna_transaction_invocation_record_t
iree_xdna_transaction_decode_invocation(const uint8_t* storage) {
  return (iree_xdna_transaction_invocation_record_t){
      .first_command = iree_unaligned_load_le_u32(storage + 0),
      .command_count = iree_unaligned_load_le_u32(storage + 4),
      .next_invocation = iree_unaligned_load_le_u32(storage + 8),
      .flags = iree_unaligned_load_le_u32(storage + 12),
  };
}

uint64_t iree_xdna_transaction_chain_envelope_byte_length(
    uint32_t command_count) {
  return (uint64_t)command_count * IREE_XDNA_TRANSACTION_CHAIN_SLOT_BYTE_LENGTH;
}

iree_status_t iree_xdna_transaction_resolve_relocation_address(
    const iree_xdna_transaction_relocation_record_t* relocation,
    uint64_t source_address, uint64_t* out_address) {
  if (relocation == NULL || out_address == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "relocation and output address are required");
  }
  *out_address = 0;
  if (relocation->kind !=
      IREE_XDNA_TRANSACTION_RELOCATION_KIND_DMA_ADDRESS_48) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported AIE2 relocation kind %u",
                            relocation->kind);
  }
  if (relocation->alignment < 4 ||
      !iree_is_power_of_two_uint64(relocation->alignment)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "AIE2 relocation alignment is invalid");
  }
  uint64_t address = 0;
  if (relocation->addend < 0) {
    const uint64_t magnitude = UINT64_C(0) - (uint64_t)relocation->addend;
    if (source_address < magnitude) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "AIE2 relocation addend underflows");
    }
    address = source_address - magnitude;
  } else {
    if (source_address > UINT64_MAX - (uint64_t)relocation->addend) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "AIE2 relocation addend overflows");
    }
    address = source_address + (uint64_t)relocation->addend;
  }
  if (address < IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIAS ||
      address > IREE_XDNA_TRANSACTION_DMA_ADDRESS_MAXIMUM ||
      address < relocation->minimum_value ||
      address > relocation->maximum_value ||
      (address & (relocation->alignment - 1u)) != 0) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "AIE2 relocated DMA address 0x%llx violates [0x%llx, 0x%llx]",
        (unsigned long long)address,
        (unsigned long long)relocation->minimum_value,
        (unsigned long long)relocation->maximum_value);
  }
  *out_address = address;
  return iree_ok_status();
}

void iree_xdna_transaction_patch_dma_address_48(uint8_t* field,
                                                uint64_t address) {
  const uint32_t low = iree_unaligned_load_le_u32(field);
  const uint32_t high = iree_unaligned_load_le_u32(field + 4);
  iree_unaligned_store_le_u32(field, (low & 3u) | (uint32_t)address);
  iree_unaligned_store_le_u32(
      field + 4, (high & UINT32_C(0xFFFF0000)) |
                     (uint32_t)((address >> 32) & UINT32_C(0xFFFF)));
}

typedef struct iree_xdna_transaction_layout_t {
  uint64_t allocations_offset;
  uint64_t allocation_uses_offset;
  uint64_t loads_offset;
  uint64_t entries_offset;
  uint64_t bindings_offset;
  uint64_t relocations_offset;
  uint64_t commands_offset;
  uint64_t invocations_offset;
  uint64_t names_offset;
  uint64_t metadata_end;
  uint64_t payload_offset;
} iree_xdna_transaction_layout_t;

static iree_status_t iree_xdna_transaction_compute_layout(
    const iree_xdna_transaction_header_t* header,
    iree_xdna_transaction_layout_t* out_layout,
    iree_xdna_transaction_issue_t* out_issue) {
  uint64_t offset = IREE_XDNA_TRANSACTION_HEADER_RECORD_SIZE;
  iree_xdna_transaction_layout_t layout = {0};
#define IREE_XDNA_TRANSACTION_ADVANCE(count_value, record_size_value,      \
                                      start_field, label)                  \
  do {                                                                     \
    layout.start_field = offset;                                           \
    uint64_t bytes_ = 0;                                                   \
    if (!iree_xdna_transaction_mul_u64((count_value), (record_size_value), \
                                       &bytes_) ||                         \
        !iree_xdna_transaction_add_u64(offset, bytes_, &offset)) {         \
      return iree_xdna_transaction_issue(                                  \
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_TABLE_LAYOUT, UINT32_MAX, \
          UINT32_MAX, offset, 0, UINT64_MAX, IREE_STATUS_OUT_OF_RANGE,     \
          "AIE2 transaction %s table overflows", label);                   \
    }                                                                      \
  } while (0)

  IREE_XDNA_TRANSACTION_ADVANCE(header->allocation_count,
                                IREE_XDNA_TRANSACTION_ALLOCATION_RECORD_SIZE,
                                allocations_offset, "allocation");
  IREE_XDNA_TRANSACTION_ADVANCE(header->allocation_use_count, sizeof(uint32_t),
                                allocation_uses_offset, "allocation-use");
  IREE_XDNA_TRANSACTION_ADVANCE(header->load_count,
                                IREE_XDNA_TRANSACTION_LOAD_RECORD_SIZE,
                                loads_offset, "load");
  IREE_XDNA_TRANSACTION_ADVANCE(header->entry_count,
                                IREE_XDNA_TRANSACTION_ENTRY_RECORD_SIZE,
                                entries_offset, "entry");
  IREE_XDNA_TRANSACTION_ADVANCE(header->binding_count,
                                IREE_XDNA_TRANSACTION_BINDING_RECORD_SIZE,
                                bindings_offset, "binding");
  IREE_XDNA_TRANSACTION_ADVANCE(header->relocation_count,
                                IREE_XDNA_TRANSACTION_RELOCATION_RECORD_SIZE,
                                relocations_offset, "relocation");
  IREE_XDNA_TRANSACTION_ADVANCE(header->command_count,
                                IREE_XDNA_TRANSACTION_COMMAND_RECORD_SIZE,
                                commands_offset, "command");
  IREE_XDNA_TRANSACTION_ADVANCE(header->invocation_count,
                                IREE_XDNA_TRANSACTION_INVOCATION_RECORD_SIZE,
                                invocations_offset, "invocation");
#undef IREE_XDNA_TRANSACTION_ADVANCE
  layout.names_offset = offset;
  if (!iree_xdna_transaction_add_u64(offset, header->string_byte_length,
                                     &layout.metadata_end)) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_TABLE_LAYOUT, UINT32_MAX,
        UINT32_MAX, offset, 0, UINT64_MAX, IREE_STATUS_OUT_OF_RANGE,
        "AIE2 transaction name table overflows");
  }
  layout.payload_offset =
      iree_xdna_transaction_align_u64(layout.metadata_end, 4);
  *out_layout = layout;
  return iree_ok_status();
}

iree_status_t iree_xdna_transaction_image_size(
    const iree_xdna_transaction_desc_t* desc, uint32_t* out_byte_length,
    iree_xdna_transaction_issue_t* out_issue) {
  if (out_issue != NULL) {
    *out_issue = (iree_xdna_transaction_issue_t){0};
  }
  if (desc == NULL || out_byte_length == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "transaction description and output size required");
  }
  *out_byte_length = 0;
  const uint32_t counts[] = {
      desc->allocation_count, desc->allocation_use_count,
      desc->load_count,       desc->entry_count,
      desc->binding_count,    desc->relocation_count,
      desc->command_count,    desc->invocation_count,
  };
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(counts); ++i) {
    if (counts[i] > IREE_XDNA_TRANSACTION_MAX_TABLE_RECORD_COUNT) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_TABLE_COUNT, UINT32_MAX,
          (uint32_t)i, counts[i], 0,
          IREE_XDNA_TRANSACTION_MAX_TABLE_RECORD_COUNT,
          IREE_STATUS_OUT_OF_RANGE,
          "AIE2 transaction table %u has too many records", (unsigned)i);
    }
  }
  if (desc->names.data_length > UINT32_MAX ||
      desc->payload.data_length > UINT32_MAX) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_FILE_LENGTH, UINT32_MAX,
        UINT32_MAX, desc->payload.data_length, 0, UINT32_MAX,
        IREE_STATUS_OUT_OF_RANGE, "AIE2 transaction payload is too large");
  }
  iree_xdna_transaction_header_t header = desc->header;
  header.allocation_count = desc->allocation_count;
  header.allocation_use_count = desc->allocation_use_count;
  header.load_count = desc->load_count;
  header.entry_count = desc->entry_count;
  header.binding_count = desc->binding_count;
  header.relocation_count = desc->relocation_count;
  header.command_count = desc->command_count;
  header.invocation_count = desc->invocation_count;
  header.string_byte_length = (uint32_t)desc->names.data_length;
  iree_xdna_transaction_layout_t layout;
  IREE_RETURN_IF_ERROR(
      iree_xdna_transaction_compute_layout(&header, &layout, out_issue));
  if (layout.metadata_end > IREE_XDNA_TRANSACTION_MAX_METADATA_BYTE_LENGTH) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_TABLE_LAYOUT, UINT32_MAX,
        UINT32_MAX, layout.metadata_end, 0,
        IREE_XDNA_TRANSACTION_MAX_METADATA_BYTE_LENGTH,
        IREE_STATUS_OUT_OF_RANGE,
        "AIE2 transaction metadata exceeds the size limit");
  }
  uint64_t total = 0;
  if (!iree_xdna_transaction_add_u64(layout.payload_offset,
                                     desc->payload.data_length, &total) ||
      total > UINT32_MAX) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_FILE_LENGTH, UINT32_MAX,
        UINT32_MAX, total, 0, UINT32_MAX, IREE_STATUS_OUT_OF_RANGE,
        "AIE2 transaction image exceeds the 32-bit file length");
  }
  *out_byte_length = (uint32_t)total;
  return iree_ok_status();
}

static bool iree_xdna_transaction_desc_table_valid(const void* pointer,
                                                   uint32_t count) {
  return count == 0 || pointer != NULL;
}

iree_status_t iree_xdna_transaction_image_serialize(
    const iree_xdna_transaction_desc_t* desc, iree_byte_span_t storage,
    iree_xdna_transaction_issue_t* out_issue) {
  if (out_issue != NULL) {
    *out_issue = (iree_xdna_transaction_issue_t){0};
  }
  if (desc == NULL || (storage.data == NULL && storage.data_length != 0)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "transaction description and storage required");
  }
  if (!iree_xdna_transaction_desc_table_valid(desc->allocations,
                                              desc->allocation_count) ||
      !iree_xdna_transaction_desc_table_valid(desc->allocation_uses,
                                              desc->allocation_use_count) ||
      !iree_xdna_transaction_desc_table_valid(desc->loads, desc->load_count) ||
      !iree_xdna_transaction_desc_table_valid(desc->entries,
                                              desc->entry_count) ||
      !iree_xdna_transaction_desc_table_valid(desc->bindings,
                                              desc->binding_count) ||
      !iree_xdna_transaction_desc_table_valid(desc->relocations,
                                              desc->relocation_count) ||
      !iree_xdna_transaction_desc_table_valid(desc->commands,
                                              desc->command_count) ||
      !iree_xdna_transaction_desc_table_valid(desc->invocations,
                                              desc->invocation_count) ||
      (desc->names.data == NULL && desc->names.data_length != 0) ||
      (desc->payload.data == NULL && desc->payload.data_length != 0)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "transaction description has a null table");
  }
  uint32_t byte_length = 0;
  IREE_RETURN_IF_ERROR(
      iree_xdna_transaction_image_size(desc, &byte_length, out_issue));
  if (storage.data_length != byte_length) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_FILE_LENGTH, UINT32_MAX,
        UINT32_MAX, storage.data_length, byte_length, byte_length,
        IREE_STATUS_INVALID_ARGUMENT,
        "AIE2 transaction storage must be exactly %u bytes", byte_length);
  }
  iree_xdna_transaction_header_t header = desc->header;
  header.magic = IREE_XDNA_TRANSACTION_MAGIC;
  header.version = IREE_XDNA_TRANSACTION_VERSION;
  header.header_byte_length = IREE_XDNA_TRANSACTION_HEADER_RECORD_SIZE;
  header.allocation_count = desc->allocation_count;
  header.allocation_use_count = desc->allocation_use_count;
  header.load_count = desc->load_count;
  header.entry_count = desc->entry_count;
  header.binding_count = desc->binding_count;
  header.relocation_count = desc->relocation_count;
  header.command_count = desc->command_count;
  header.invocation_count = desc->invocation_count;
  header.string_byte_length = (uint32_t)desc->names.data_length;
  header.file_byte_length = byte_length;
  iree_xdna_transaction_layout_t layout;
  IREE_RETURN_IF_ERROR(
      iree_xdna_transaction_compute_layout(&header, &layout, out_issue));
  uint8_t* out = storage.data;
  memset(out, 0, byte_length);
  iree_xdna_transaction_encode_header(&header, out);
  for (uint32_t i = 0; i < desc->allocation_count; ++i) {
    iree_xdna_transaction_encode_allocation(
        &desc->allocations[i],
        out + layout.allocations_offset +
            (uint64_t)i * IREE_XDNA_TRANSACTION_ALLOCATION_RECORD_SIZE);
  }
  for (uint32_t i = 0; i < desc->allocation_use_count; ++i) {
    iree_xdna_transaction_store_u32(
        out + layout.allocation_uses_offset + (uint64_t)i * sizeof(uint32_t),
        desc->allocation_uses[i]);
  }
  for (uint32_t i = 0; i < desc->load_count; ++i) {
    iree_xdna_transaction_encode_load(
        &desc->loads[i],
        out + layout.loads_offset +
            (uint64_t)i * IREE_XDNA_TRANSACTION_LOAD_RECORD_SIZE);
  }
  for (uint32_t i = 0; i < desc->entry_count; ++i) {
    iree_xdna_transaction_encode_entry(
        &desc->entries[i],
        out + layout.entries_offset +
            (uint64_t)i * IREE_XDNA_TRANSACTION_ENTRY_RECORD_SIZE);
  }
  for (uint32_t i = 0; i < desc->binding_count; ++i) {
    iree_xdna_transaction_encode_binding(
        &desc->bindings[i],
        out + layout.bindings_offset +
            (uint64_t)i * IREE_XDNA_TRANSACTION_BINDING_RECORD_SIZE);
  }
  for (uint32_t i = 0; i < desc->relocation_count; ++i) {
    iree_xdna_transaction_encode_relocation(
        &desc->relocations[i],
        out + layout.relocations_offset +
            (uint64_t)i * IREE_XDNA_TRANSACTION_RELOCATION_RECORD_SIZE);
  }
  for (uint32_t i = 0; i < desc->command_count; ++i) {
    iree_xdna_transaction_encode_command(
        &desc->commands[i],
        out + layout.commands_offset +
            (uint64_t)i * IREE_XDNA_TRANSACTION_COMMAND_RECORD_SIZE);
  }
  for (uint32_t i = 0; i < desc->invocation_count; ++i) {
    iree_xdna_transaction_encode_invocation(
        &desc->invocations[i],
        out + layout.invocations_offset +
            (uint64_t)i * IREE_XDNA_TRANSACTION_INVOCATION_RECORD_SIZE);
  }
  if (desc->names.data_length != 0) {
    memcpy(out + layout.names_offset, desc->names.data,
           desc->names.data_length);
  }
  if (desc->payload.data_length != 0) {
    memcpy(out + layout.payload_offset, desc->payload.data,
           desc->payload.data_length);
  }
  return iree_ok_status();
}

// Returns true when a range in an allocation is covered by its load memory
// extents (including explicit zero-fill tails).
static bool iree_xdna_transaction_allocation_range_initialized(
    const iree_xdna_transaction_image_t* image,
    const iree_xdna_transaction_allocation_record_t* allocation,
    uint64_t offset, uint64_t length) {
  if (!iree_xdna_transaction_range_fits(offset, length,
                                        allocation->byte_length)) {
    return false;
  }
  uint64_t covered = offset;
  const uint64_t end = offset + length;
  for (uint32_t i = 0; i < allocation->load_count && covered < end; ++i) {
    const iree_xdna_transaction_load_record_t load =
        iree_xdna_transaction_image_load(image, allocation->first_load + i);
    if ((uint64_t)load.destination_offset > covered) {
      return false;
    }
    const uint64_t load_end =
        (uint64_t)load.destination_offset + load.memory_size;
    if (load_end > covered) {
      covered = load_end;
    }
  }
  return covered >= end;
}

// Reads a range from an allocation's initialized load image, applying explicit
// zero-fill tails. Returns false when any byte is uninitialized.
static bool iree_xdna_transaction_read_allocation_range(
    const iree_xdna_transaction_image_t* image,
    const iree_xdna_transaction_allocation_record_t* allocation,
    uint64_t offset, uint64_t length, uint8_t* out_bytes) {
  if (!iree_xdna_transaction_range_fits(offset, length,
                                        allocation->byte_length)) {
    return false;
  }
  uint64_t current = offset;
  const uint64_t end = offset + length;
  uint8_t* out = out_bytes;
  while (current < end) {
    bool found = false;
    iree_xdna_transaction_load_record_t load = {0};
    for (uint32_t i = 0; i < allocation->load_count; ++i) {
      const iree_xdna_transaction_load_record_t candidate =
          iree_xdna_transaction_image_load(image, allocation->first_load + i);
      const uint64_t load_start = candidate.destination_offset;
      const uint64_t load_end = load_start + candidate.memory_size;
      if (current >= load_start && current < load_end) {
        load = candidate;
        found = true;
        break;
      }
      if (load_start > current) {
        break;
      }
    }
    if (!found) {
      return false;
    }
    const uint64_t within = current - load.destination_offset;
    const uint64_t available = load.memory_size - within;
    uint64_t chunk = end - current;
    if (chunk > available) {
      chunk = available;
    }
    if (within < load.file_size) {
      uint64_t file_available = load.file_size - within;
      if (file_available > chunk) {
        file_available = chunk;
      }
      if (file_available != 0) {
        memcpy(out, image->payload + load.source_offset + within,
               (size_t)file_available);
      }
      if (file_available < chunk) {
        memset(out + file_available, 0, (size_t)(chunk - file_available));
      }
    } else {
      memset(out, 0, (size_t)chunk);
    }
    current += chunk;
    out += chunk;
  }
  return true;
}

static bool iree_xdna_transaction_decode_tile_address(uint32_t address,
                                                      uint16_t* out_column,
                                                      uint16_t* out_row) {
  const uint32_t column = address >> IREE_XDNA_TRANSACTION_COLUMN_SHIFT;
  const uint32_t row_mask =
      (UINT32_C(1) << (IREE_XDNA_TRANSACTION_COLUMN_SHIFT -
                       IREE_XDNA_TRANSACTION_ROW_SHIFT)) -
      1u;
  const uint32_t row = (address >> IREE_XDNA_TRANSACTION_ROW_SHIFT) & row_mask;
  if (column < IREE_XDNA_TRANSACTION_PHYSICAL_COLUMN_ORIGIN ||
      column >= IREE_XDNA_TRANSACTION_PHYSICAL_COLUMN_ORIGIN +
                    IREE_XDNA_TRANSACTION_USABLE_COLUMN_COUNT ||
      row >= IREE_XDNA_TRANSACTION_ROW_COUNT) {
    return false;
  }
  *out_column = (uint16_t)column;
  *out_row = (uint16_t)row;
  return true;
}

static iree_status_t iree_xdna_transaction_validate_transaction_operation(
    const uint8_t* record, uint64_t record_offset, uint64_t byte_length,
    iree_xdna_transaction_issue_t* out_issue, uint32_t entry_ordinal,
    uint32_t command_ordinal) {
  const uint8_t opcode = record[0];
  if (record[1] != 0 || record[2] != 0 || record[3] != 0) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION, entry_ordinal,
        command_ordinal, opcode, 0, UINT8_MAX, IREE_STATUS_INVALID_ARGUMENT,
        "AIE2 transaction operation at byte %llu has nonzero reserved bytes",
        (unsigned long long)record_offset);
  }
  switch (opcode) {
    case IREE_XDNA_TRANSACTION_OPCODE_NOOP:
      if (byte_length < 4) {
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
            entry_ordinal, command_ordinal, byte_length, 4, 4,
            IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 transaction NOOP at byte %llu is truncated",
            (unsigned long long)record_offset);
      }
      return iree_ok_status();
    case IREE_XDNA_TRANSACTION_OPCODE_WRITE: {
      if (byte_length < 24) {
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
            entry_ordinal, command_ordinal, byte_length, 24, 24,
            IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 transaction WRITE at byte %llu is truncated",
            (unsigned long long)record_offset);
      }
      const uint32_t size = iree_unaligned_load_le_u32(record + 20);
      if (size != 24 || iree_unaligned_load_le_u32(record + 4) != 0 ||
          iree_unaligned_load_le_u32(record + 12) != 0) {
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
            entry_ordinal, command_ordinal, size, 24, 24,
            IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 transaction WRITE has invalid size or reserved fields");
      }
      uint16_t column = 0, row = 0;
      if (!iree_xdna_transaction_decode_tile_address(
              iree_unaligned_load_le_u32(record + 8), &column, &row)) {
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_GEOMETRY,
            entry_ordinal, command_ordinal,
            iree_unaligned_load_le_u32(record + 8), 0, UINT32_MAX,
            IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 transaction WRITE targets a tile outside physical columns "
            "1..4 rows 0..5");
      }
      return iree_ok_status();
    }
    case IREE_XDNA_TRANSACTION_OPCODE_BLOCKWRITE: {
      if (byte_length < 16) {
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
            entry_ordinal, command_ordinal, byte_length, 16, UINT64_MAX,
            IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 transaction BLOCKWRITE at byte %llu is truncated",
            (unsigned long long)record_offset);
      }
      const uint32_t size = iree_unaligned_load_le_u32(record + 12);
      if (size < 16 || size % 4 != 0 || size > byte_length) {
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
            entry_ordinal, command_ordinal, size, 16, byte_length,
            IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 transaction BLOCKWRITE has invalid size %u", size);
      }
      const uint16_t column = record[4];
      const uint16_t row = record[5];
      uint16_t address_column = 0, address_row = 0;
      if (record[6] != 0 || record[7] != 0 ||
          !iree_xdna_transaction_decode_tile_address(
              iree_unaligned_load_le_u32(record + 8), &address_column,
              &address_row) ||
          column != address_column || row != address_row) {
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_GEOMETRY,
            entry_ordinal, command_ordinal, ((uint32_t)column << 8) | row,
            IREE_XDNA_TRANSACTION_PHYSICAL_COLUMN_ORIGIN,
            IREE_XDNA_TRANSACTION_PHYSICAL_COLUMN_ORIGIN +
                IREE_XDNA_TRANSACTION_USABLE_COLUMN_COUNT - 1u,
            IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 transaction BLOCKWRITE tile coordinate is outside physical "
            "columns 1..4 rows 0..5 or disagrees with its address");
      }
      return iree_ok_status();
    }
    case IREE_XDNA_TRANSACTION_OPCODE_MASKWRITE:
    case IREE_XDNA_TRANSACTION_OPCODE_MASKPOLL: {
      if (byte_length < 28) {
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
            entry_ordinal, command_ordinal, byte_length, 28, UINT64_MAX,
            IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 transaction masked operation at byte %llu is truncated",
            (unsigned long long)record_offset);
      }
      const uint32_t size = iree_unaligned_load_le_u32(record + 24);
      if (size < 28 || size % 4 != 0 || size > byte_length ||
          iree_unaligned_load_le_u32(record + 4) != 0 ||
          iree_unaligned_load_le_u32(record + 12) != 0) {
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
            entry_ordinal, command_ordinal, size, 28, byte_length,
            IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 transaction masked operation has invalid size or reserved "
            "fields");
      }
      uint16_t column = 0, row = 0;
      if (!iree_xdna_transaction_decode_tile_address(
              iree_unaligned_load_le_u32(record + 8), &column, &row)) {
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_GEOMETRY,
            entry_ordinal, command_ordinal,
            iree_unaligned_load_le_u32(record + 8), 0, UINT32_MAX,
            IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 transaction masked operation targets a tile outside physical "
            "columns 1..4 rows 0..5");
      }
      return iree_ok_status();
    }
    case IREE_XDNA_TRANSACTION_OPCODE_SYNC: {
      if (byte_length < 16) {
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
            entry_ordinal, command_ordinal, byte_length, 16, 16,
            IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 transaction SYNC at byte %llu is truncated",
            (unsigned long long)record_offset);
      }
      const uint32_t size = iree_unaligned_load_le_u32(record + 4);
      if (size != 16) {
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
            entry_ordinal, command_ordinal, size, 16, 16,
            IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 transaction SYNC has invalid size %u", size);
      }
      const uint32_t descriptor = iree_unaligned_load_le_u32(record + 8);
      const uint32_t config = iree_unaligned_load_le_u32(record + 12);
      const uint32_t direction = descriptor & 0xFFu;
      const uint32_t row = (descriptor >> 8) & 0xFFu;
      const uint32_t column = (descriptor >> 16) & 0xFFu;
      const uint32_t row_count = (config >> 8) & 0xFFu;
      const uint32_t column_count = (config >> 16) & 0xFFu;
      if (direction > 1 ||
          column < IREE_XDNA_TRANSACTION_PHYSICAL_COLUMN_ORIGIN ||
          column + column_count >
              IREE_XDNA_TRANSACTION_PHYSICAL_COLUMN_ORIGIN +
                  IREE_XDNA_TRANSACTION_USABLE_COLUMN_COUNT ||
          column_count == 0 || row >= IREE_XDNA_TRANSACTION_ROW_COUNT ||
          row + row_count > IREE_XDNA_TRANSACTION_ROW_COUNT || row_count == 0) {
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_GEOMETRY,
            entry_ordinal, command_ordinal, descriptor, 0, UINT32_MAX,
            IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 transaction SYNC targets a tile range outside physical "
            "columns 1..4 rows 0..5");
      }
      return iree_ok_status();
    }
    default:
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
          entry_ordinal, command_ordinal, opcode, 0, UINT8_MAX,
          IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 transaction operation opcode %u at byte %llu is unsupported",
          opcode, (unsigned long long)record_offset);
  }
}

static iree_status_t iree_xdna_transaction_validate_command_transaction(
    const iree_xdna_transaction_image_t* image,
    const iree_xdna_transaction_allocation_record_t* allocation,
    const iree_xdna_transaction_command_record_t* command,
    uint32_t entry_ordinal, uint32_t command_ordinal,
    iree_xdna_transaction_issue_t* out_issue) {
  if (command->byte_length < IREE_XDNA_TRANSACTION_FORMAT_HEADER_SIZE ||
      command->byte_length >
          IREE_XDNA_TRANSACTION_MAX_INSTRUCTION_BYTE_LENGTH) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_TRANSACTION_HEADER,
        entry_ordinal, command_ordinal, command->byte_length,
        IREE_XDNA_TRANSACTION_FORMAT_HEADER_SIZE,
        IREE_XDNA_TRANSACTION_MAX_INSTRUCTION_BYTE_LENGTH,
        IREE_STATUS_OUT_OF_RANGE,
        "AIE2 command transaction byte length %u is outside the device limits",
        command->byte_length);
  }
  uint8_t header[IREE_XDNA_TRANSACTION_FORMAT_HEADER_SIZE];
  if (!iree_xdna_transaction_read_allocation_range(
          image, allocation, command->byte_offset, sizeof(header), header)) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_RANGE, entry_ordinal,
        command_ordinal, command->byte_offset, 0, allocation->byte_length,
        IREE_STATUS_INVALID_ARGUMENT,
        "AIE2 command transaction header is uninitialized");
  }
  if (header[0] != IREE_XDNA_TRANSACTION_FORMAT_MAJOR ||
      header[1] != IREE_XDNA_TRANSACTION_FORMAT_MINOR) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_TRANSACTION_HEADER,
        entry_ordinal, command_ordinal, ((uint32_t)header[0] << 8) | header[1],
        0, 0x0101u, IREE_STATUS_INVALID_ARGUMENT,
        "AIE2 command transaction format is not version 0.1");
  }
  if (header[2] != IREE_XDNA_TRANSACTION_DEVICE_GENERATION ||
      header[3] != IREE_XDNA_TRANSACTION_ROW_COUNT ||
      (header[4] != 4 &&
       header[4] != IREE_XDNA_TRANSACTION_CANONICAL_HEADER_COLUMN_COUNT) ||
      header[5] != IREE_XDNA_TRANSACTION_RAW_MEMORY_ROW_COUNT ||
      header[6] != 0 || header[7] != 0) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_TRANSACTION_HEADER,
        entry_ordinal, command_ordinal,
        ((uint32_t)header[2] << 24) | ((uint32_t)header[3] << 16) |
            ((uint32_t)header[4] << 8) | header[5],
        0, UINT32_MAX, IREE_STATUS_INVALID_ARGUMENT,
        "AIE2 command transaction header does not match Phoenix generation 3 "
        "geometry");
  }
  const uint32_t operation_count = iree_unaligned_load_le_u32(header + 8);
  const uint32_t total_byte_length = iree_unaligned_load_le_u32(header + 12);
  if (total_byte_length != command->byte_length) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_TRANSACTION_HEADER,
        entry_ordinal, command_ordinal, total_byte_length, command->byte_length,
        command->byte_length, IREE_STATUS_INVALID_ARGUMENT,
        "AIE2 command transaction byte length field %u disagrees with command "
        "range %u",
        total_byte_length, command->byte_length);
  }
  uint64_t offset = IREE_XDNA_TRANSACTION_FORMAT_HEADER_SIZE;
  uint32_t parsed_operations = 0;
  while (offset < command->byte_length) {
    if (parsed_operations >= operation_count) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_TRANSACTION_HEADER,
          entry_ordinal, command_ordinal, parsed_operations + 1u,
          operation_count, operation_count, IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 command transaction contains more operations than declared");
    }
    if (command->byte_length - offset < 4) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
          entry_ordinal, command_ordinal, command->byte_length - offset, 4, 4,
          IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 command transaction has a truncated operation header");
    }
    uint8_t opcode_byte = 0;
    if (!iree_xdna_transaction_read_allocation_range(
            image, allocation, command->byte_offset + offset, 1,
            &opcode_byte)) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_RANGE, entry_ordinal,
          command_ordinal, command->byte_offset + offset, 0,
          allocation->byte_length, IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 command transaction operation is uninitialized");
    }
    uint64_t record_size = 0;
    switch (opcode_byte) {
      case IREE_XDNA_TRANSACTION_OPCODE_NOOP:
        record_size = 4;
        break;
      case IREE_XDNA_TRANSACTION_OPCODE_WRITE:
        record_size = 24;
        break;
      case IREE_XDNA_TRANSACTION_OPCODE_BLOCKWRITE: {
        if (command->byte_length - offset < 16) {
          return iree_xdna_transaction_issue(
              out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
              entry_ordinal, command_ordinal, command->byte_length - offset, 16,
              UINT64_MAX, IREE_STATUS_INVALID_ARGUMENT,
              "AIE2 command transaction BLOCKWRITE header is truncated");
        }
        uint8_t size_bytes[4];
        if (!iree_xdna_transaction_read_allocation_range(
                image, allocation, command->byte_offset + offset + 12, 4,
                size_bytes)) {
          return iree_xdna_transaction_issue(
              out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_RANGE,
              entry_ordinal, command_ordinal,
              command->byte_offset + offset + 12, 0, allocation->byte_length,
              IREE_STATUS_INVALID_ARGUMENT,
              "AIE2 command transaction BLOCKWRITE size is uninitialized");
        }
        record_size = iree_unaligned_load_le_u32(size_bytes);
        break;
      }
      case IREE_XDNA_TRANSACTION_OPCODE_MASKWRITE:
      case IREE_XDNA_TRANSACTION_OPCODE_MASKPOLL: {
        if (command->byte_length - offset < 28) {
          return iree_xdna_transaction_issue(
              out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
              entry_ordinal, command_ordinal, command->byte_length - offset, 28,
              UINT64_MAX, IREE_STATUS_INVALID_ARGUMENT,
              "AIE2 command transaction masked operation is truncated");
        }
        uint8_t size_bytes[4];
        if (!iree_xdna_transaction_read_allocation_range(
                image, allocation, command->byte_offset + offset + 24, 4,
                size_bytes)) {
          return iree_xdna_transaction_issue(
              out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_RANGE,
              entry_ordinal, command_ordinal,
              command->byte_offset + offset + 24, 0, allocation->byte_length,
              IREE_STATUS_INVALID_ARGUMENT,
              "AIE2 command transaction masked operation size is "
              "uninitialized");
        }
        record_size = iree_unaligned_load_le_u32(size_bytes);
        break;
      }
      case IREE_XDNA_TRANSACTION_OPCODE_SYNC:
        record_size = 16;
        break;
      default:
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
            entry_ordinal, command_ordinal, opcode_byte, 0, UINT8_MAX,
            IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 transaction operation opcode %u is unsupported", opcode_byte);
    }
    const bool is_blockwrite =
        opcode_byte == IREE_XDNA_TRANSACTION_OPCODE_BLOCKWRITE;
    if (record_size == 0 || record_size > command->byte_length - offset ||
        (!is_blockwrite && record_size > 64)) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
          entry_ordinal, command_ordinal, record_size, 4,
          command->byte_length - offset, IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 transaction operation has invalid byte length");
    }
    // BLOCKWRITE payloads are opaque and may exceed the fixed record header.
    // Validate only the fixed header and skip the payload without copying it.
    if (is_blockwrite) {
      if (record_size < 16 || record_size % 4 != 0) {
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
            entry_ordinal, command_ordinal, record_size, 16,
            command->byte_length - offset, IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 transaction BLOCKWRITE record size is invalid");
      }
      uint8_t record_header[16];
      if (!iree_xdna_transaction_read_allocation_range(
              image, allocation, command->byte_offset + offset,
              sizeof(record_header), record_header)) {
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_RANGE, entry_ordinal,
            command_ordinal, command->byte_offset + offset, 0,
            allocation->byte_length, IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 transaction BLOCKWRITE header is uninitialized");
      }
      IREE_RETURN_IF_ERROR(iree_xdna_transaction_validate_transaction_operation(
          record_header, offset, record_size, out_issue, entry_ordinal,
          command_ordinal));
    } else {
      uint8_t record[64];
      if (!iree_xdna_transaction_read_allocation_range(
              image, allocation, command->byte_offset + offset, record_size,
              record)) {
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_RANGE, entry_ordinal,
            command_ordinal, command->byte_offset + offset, 0,
            allocation->byte_length, IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 command transaction operation is uninitialized");
      }
      IREE_RETURN_IF_ERROR(iree_xdna_transaction_validate_transaction_operation(
          record, offset, record_size, out_issue, entry_ordinal,
          command_ordinal));
    }
    offset += record_size;
    ++parsed_operations;
  }
  if (parsed_operations != operation_count) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_TRANSACTION_HEADER,
        entry_ordinal, command_ordinal, parsed_operations, operation_count,
        operation_count, IREE_STATUS_INVALID_ARGUMENT,
        "AIE2 command transaction operation count %u disagrees with header %u",
        parsed_operations, operation_count);
  }
  return iree_ok_status();
}

static iree_status_t iree_xdna_transaction_validate_entry(
    const iree_xdna_transaction_image_t* image,
    const iree_xdna_transaction_target_t* target, uint32_t entry_ordinal,
    const iree_xdna_transaction_entry_record_t* entry,
    uint32_t* next_allocation_use, uint32_t* next_binding,
    uint32_t* next_relocation, uint32_t* next_command,
    uint32_t* next_invocation, iree_xdna_transaction_issue_t* out_issue) {
  if (entry->name_length == 0 ||
      entry->name_length > IREE_XDNA_ELF_MAX_ENTRY_NAME_LENGTH ||
      !iree_xdna_transaction_range_fits(entry->name_offset, entry->name_length,
                                        image->header.string_byte_length)) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_ENTRY_NAME, entry_ordinal,
        UINT32_MAX, entry->name_length, 1, IREE_XDNA_ELF_MAX_ENTRY_NAME_LENGTH,
        IREE_STATUS_INVALID_ARGUMENT, "AIE2 entry %u has an invalid name range",
        entry_ordinal);
  }
  if (entry->allocation_use_count == 0 || entry->command_count == 0 ||
      entry->invocation_count == 0 ||
      entry->first_allocation_use != *next_allocation_use ||
      entry->first_binding != *next_binding ||
      entry->first_static_relocation != *next_relocation ||
      entry->first_dynamic_relocation !=
          entry->first_static_relocation + entry->static_relocation_count ||
      entry->first_command != *next_command ||
      entry->first_invocation != *next_invocation ||
      !iree_xdna_transaction_range_fits(*next_allocation_use,
                                        entry->allocation_use_count,
                                        image->header.allocation_use_count) ||
      !iree_xdna_transaction_range_fits(*next_binding, entry->binding_count,
                                        image->header.binding_count) ||
      !iree_xdna_transaction_range_fits(entry->first_static_relocation,
                                        entry->static_relocation_count,
                                        image->header.relocation_count) ||
      !iree_xdna_transaction_range_fits(entry->first_dynamic_relocation,
                                        entry->dynamic_relocation_count,
                                        image->header.relocation_count) ||
      !iree_xdna_transaction_range_fits(*next_command, entry->command_count,
                                        image->header.command_count) ||
      !iree_xdna_transaction_range_fits(*next_invocation,
                                        entry->invocation_count,
                                        image->header.invocation_count)) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_ENTRY_RANGES, entry_ordinal,
        UINT32_MAX, entry->first_invocation, 0, UINT32_MAX,
        IREE_STATUS_INVALID_ARGUMENT, "AIE2 entry %u table ranges are invalid",
        entry_ordinal);
  }
  uint32_t previous_allocation = 0;
  for (uint32_t i = 0; i < entry->allocation_use_count; ++i) {
    const uint32_t ordinal = iree_xdna_transaction_image_allocation_use(
        image, entry->first_allocation_use + i);
    if (ordinal >= image->header.allocation_count ||
        (i != 0 && ordinal <= previous_allocation)) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_ENTRY_RANGES, entry_ordinal, i,
          ordinal, 0, image->header.allocation_count - 1u,
          IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 entry %u allocation uses must be unique and ordered",
          entry_ordinal);
    }
    previous_allocation = ordinal;
  }

  // Validate relocations. Static and dynamic slices must each be ordered by
  // (destination_use, byte_offset), target initialized storage, and not
  // overlap one another.
  uint32_t previous_static_use = 0;
  uint64_t previous_static_end = 0;
  for (uint32_t i = 0; i < entry->static_relocation_count; ++i) {
    const uint32_t relocation_ordinal = entry->first_static_relocation + i;
    const iree_xdna_transaction_relocation_record_t relocation =
        iree_xdna_transaction_image_relocation(image, relocation_ordinal);
    if (relocation.destination_use >= entry->allocation_use_count ||
        relocation.source_ordinal >= entry->allocation_use_count ||
        relocation.byte_offset % 4 != 0 ||
        relocation.minimum_value > relocation.maximum_value ||
        relocation.maximum_value > IREE_XDNA_TRANSACTION_DMA_ADDRESS_MAXIMUM ||
        relocation.minimum_value < IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIAS ||
        relocation.alignment < 4 ||
        !iree_is_power_of_two_uint64(relocation.alignment) ||
        relocation.destination_use < previous_static_use ||
        (relocation.destination_use == previous_static_use &&
         relocation.byte_offset < previous_static_end)) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_FIELDS,
          entry_ordinal, i, relocation.byte_offset, 0, UINT64_MAX,
          IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 static relocation %u of entry %u is invalid", i, entry_ordinal);
    }
    const uint32_t destination_allocation_ordinal =
        iree_xdna_transaction_image_allocation_use(
            image, entry->first_allocation_use + relocation.destination_use);
    const iree_xdna_transaction_allocation_record_t destination_allocation =
        iree_xdna_transaction_image_allocation(image,
                                               destination_allocation_ordinal);
    if (!iree_xdna_transaction_range_fits(relocation.byte_offset, 8,
                                          destination_allocation.byte_length) ||
        !iree_xdna_transaction_allocation_range_initialized(
            image, &destination_allocation, relocation.byte_offset, 8)) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_TARGET,
          entry_ordinal, i, relocation.byte_offset, 0,
          destination_allocation.byte_length, IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 static relocation %u targets uninitialized storage", i);
    }
    const uint32_t source_allocation_ordinal =
        iree_xdna_transaction_image_allocation_use(
            image, entry->first_allocation_use + relocation.source_ordinal);
    const iree_xdna_transaction_allocation_record_t source_allocation =
        iree_xdna_transaction_image_allocation(image,
                                               source_allocation_ordinal);
    if (source_allocation.domain !=
        IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_DMA) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_SOURCE,
          entry_ordinal, i, source_allocation.domain,
          IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_DMA,
          IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_DMA,
          IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 static relocation %u requires a DMA source allocation", i);
    }
    previous_static_use = relocation.destination_use;
    previous_static_end = (uint64_t)relocation.byte_offset + 8;
  }
  uint32_t previous_dynamic_use = 0;
  uint64_t previous_dynamic_end = 0;
  uint32_t static_index = 0;
  for (uint32_t i = 0; i < entry->dynamic_relocation_count; ++i) {
    const uint32_t relocation_ordinal = entry->first_dynamic_relocation + i;
    const iree_xdna_transaction_relocation_record_t relocation =
        iree_xdna_transaction_image_relocation(image, relocation_ordinal);
    if (relocation.destination_use >= entry->allocation_use_count ||
        relocation.source_ordinal >= entry->binding_count ||
        relocation.byte_offset % 4 != 0 ||
        relocation.minimum_value > relocation.maximum_value ||
        relocation.maximum_value > IREE_XDNA_TRANSACTION_DMA_ADDRESS_MAXIMUM ||
        relocation.minimum_value < IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIAS ||
        relocation.alignment < 4 ||
        !iree_is_power_of_two_uint64(relocation.alignment) ||
        relocation.destination_use < previous_dynamic_use ||
        (relocation.destination_use == previous_dynamic_use &&
         relocation.byte_offset < previous_dynamic_end)) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_FIELDS,
          entry_ordinal, i, relocation.byte_offset, 0, UINT64_MAX,
          IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 dynamic relocation %u of entry %u is invalid", i,
          entry_ordinal);
    }
    const uint32_t destination_allocation_ordinal =
        iree_xdna_transaction_image_allocation_use(
            image, entry->first_allocation_use + relocation.destination_use);
    const iree_xdna_transaction_allocation_record_t destination_allocation =
        iree_xdna_transaction_image_allocation(image,
                                               destination_allocation_ordinal);
    if ((destination_allocation.flags &
         IREE_XDNA_TRANSACTION_ALLOCATION_FLAG_IMMUTABLE) != 0 ||
        !iree_xdna_transaction_range_fits(relocation.byte_offset, 8,
                                          destination_allocation.byte_length) ||
        !iree_xdna_transaction_allocation_range_initialized(
            image, &destination_allocation, relocation.byte_offset, 8)) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_TARGET,
          entry_ordinal, i, relocation.byte_offset, 0,
          destination_allocation.byte_length, IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 dynamic relocation %u targets invalid or immutable storage", i);
    }
    const iree_xdna_transaction_binding_record_t source_binding =
        iree_xdna_transaction_image_binding(
            image, entry->first_binding + relocation.source_ordinal);
    if (source_binding.kind == IREE_XDNA_TRANSACTION_BINDING_KIND_NONE) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_SOURCE,
          entry_ordinal, i, relocation.source_ordinal, 0, entry->binding_count,
          IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 dynamic relocation %u sources an unused binding", i);
    }
    // Both relocation slices are sorted; check disjoint ownership.
    while (static_index < entry->static_relocation_count) {
      const iree_xdna_transaction_relocation_record_t static_relocation =
          iree_xdna_transaction_image_relocation(
              image, entry->first_static_relocation + static_index);
      if (static_relocation.destination_use > relocation.destination_use) {
        break;
      }
      if (static_relocation.destination_use == relocation.destination_use) {
        if ((uint64_t)static_relocation.byte_offset >=
            (uint64_t)relocation.byte_offset + 8) {
          break;
        }
        if ((uint64_t)static_relocation.byte_offset + 8 >
            relocation.byte_offset) {
          return iree_xdna_transaction_issue(
              out_issue, IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_ORDER,
              entry_ordinal, i, relocation.byte_offset, 0, UINT64_MAX,
              IREE_STATUS_INVALID_ARGUMENT,
              "AIE2 static and dynamic relocations overlap");
        }
      }
      ++static_index;
    }
    previous_dynamic_use = relocation.destination_use;
    previous_dynamic_end = (uint64_t)relocation.byte_offset + 8;
  }

  // Validate commands.
  for (uint32_t i = 0; i < entry->command_count; ++i) {
    const iree_xdna_transaction_command_record_t command =
        iree_xdna_transaction_image_command(image, entry->first_command + i);
    if (command.flags != 0 ||
        command.allocation_use >= entry->allocation_use_count) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_RANGE, entry_ordinal,
          i, command.allocation_use, 0, entry->allocation_use_count - 1u,
          IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 command %u of entry %u has invalid allocation use or flags", i,
          entry_ordinal);
    }
    const uint32_t allocation_ordinal =
        iree_xdna_transaction_image_allocation_use(
            image, entry->first_allocation_use + command.allocation_use);
    const iree_xdna_transaction_allocation_record_t allocation =
        iree_xdna_transaction_image_allocation(image, allocation_ordinal);
    if (allocation.domain != IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_COMMAND ||
        allocation.alignment < target->instruction_alignment ||
        command.byte_offset % target->instruction_alignment != 0 ||
        command.byte_length == 0 ||
        command.byte_length % target->instruction_byte_length_granularity !=
            0 ||
        command.byte_length >
            IREE_XDNA_TRANSACTION_MAX_INSTRUCTION_BYTE_LENGTH ||
        !iree_xdna_transaction_range_fits(
            command.byte_offset, command.byte_length, allocation.byte_length) ||
        !iree_xdna_transaction_allocation_range_initialized(
            image, &allocation, command.byte_offset, command.byte_length)) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_COMMAND_ALIGNMENT,
          entry_ordinal, i, command.byte_length, 1,
          IREE_XDNA_TRANSACTION_MAX_INSTRUCTION_BYTE_LENGTH,
          IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 command %u of entry %u is not a valid initialized COMMAND "
          "allocation range",
          i, entry_ordinal);
    }
    IREE_RETURN_IF_ERROR(iree_xdna_transaction_validate_command_transaction(
        image, &allocation, &command, entry_ordinal, i, out_issue));
  }

  // Validate invocations/chains. Invocations partition the entry command slice
  // in order and form the lifecycle 0 -> 1 -> ... -> N-1 -> N-1.
  uint32_t expected_command = 0;
  for (uint32_t i = 0; i < entry->invocation_count; ++i) {
    const iree_xdna_transaction_invocation_record_t invocation =
        iree_xdna_transaction_image_invocation(image,
                                               entry->first_invocation + i);
    if (invocation.flags != 0 || invocation.first_command != expected_command ||
        invocation.command_count == 0 ||
        !iree_xdna_transaction_range_fits(invocation.first_command,
                                          invocation.command_count,
                                          entry->command_count)) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_INVOCATION_RANGES,
          entry_ordinal, i, invocation.command_count, 1, entry->command_count,
          IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 invocation %u of entry %u does not partition the command "
          "slice",
          i, entry_ordinal);
    }
    if (invocation.command_count > IREE_XDNA_TRANSACTION_MAX_CHAIN_COMMANDS) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_INVOCATION_CHAIN_COMMANDS,
          entry_ordinal, i, invocation.command_count, 1,
          IREE_XDNA_TRANSACTION_MAX_CHAIN_COMMANDS, IREE_STATUS_OUT_OF_RANGE,
          "AIE2 invocation %u of entry %u has %u commands; the driver chain "
          "limit is %u",
          i, entry_ordinal, invocation.command_count,
          IREE_XDNA_TRANSACTION_MAX_CHAIN_COMMANDS);
    }
    const uint64_t envelope_bytes =
        iree_xdna_transaction_chain_envelope_byte_length(
            invocation.command_count);
    if (envelope_bytes > IREE_XDNA_TRANSACTION_CHAIN_ENVELOPE_BYTE_CAPACITY) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_INVOCATION_CHAIN_ENVELOPE,
          entry_ordinal, i, envelope_bytes, 0,
          IREE_XDNA_TRANSACTION_CHAIN_ENVELOPE_BYTE_CAPACITY,
          IREE_STATUS_OUT_OF_RANGE,
          "AIE2 invocation %u of entry %u exceeds the 4 KiB driver chain "
          "envelope",
          i, entry_ordinal);
    }
    expected_command += invocation.command_count;
    const uint32_t expected_next =
        i + 1u < entry->invocation_count ? i + 1u : i;
    if (invocation.next_invocation != expected_next) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_INVOCATION_LIFECYCLE,
          entry_ordinal, i, invocation.next_invocation, expected_next,
          expected_next, IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 invocation %u of entry %u has invalid continuation %u "
          "(expected %u)",
          i, entry_ordinal, invocation.next_invocation, expected_next);
    }
  }
  if (expected_command != entry->command_count) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_INVOCATION_RANGES, entry_ordinal,
        UINT32_MAX, expected_command, entry->command_count,
        entry->command_count, IREE_STATUS_INVALID_ARGUMENT,
        "AIE2 entry %u invocations do not cover all commands", entry_ordinal);
  }

  *next_allocation_use += entry->allocation_use_count;
  *next_binding += entry->binding_count;
  *next_relocation +=
      entry->static_relocation_count + entry->dynamic_relocation_count;
  *next_command += entry->command_count;
  *next_invocation += entry->invocation_count;
  return iree_ok_status();
}

iree_status_t iree_xdna_transaction_image_parse(
    iree_const_byte_span_t storage,
    const iree_xdna_transaction_target_t* target,
    iree_xdna_transaction_image_t* out_image,
    iree_xdna_transaction_issue_t* out_issue) {
  if (out_issue != NULL) {
    *out_issue = (iree_xdna_transaction_issue_t){0};
  }
  if (out_image != NULL) {
    *out_image = (iree_xdna_transaction_image_t){0};
  }
  if (storage.data == NULL || target == NULL || out_image == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "storage, target, and output image are required");
  }
  if (storage.data_length < IREE_XDNA_TRANSACTION_HEADER_RECORD_SIZE) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_HEADER_SIZE, UINT32_MAX,
        UINT32_MAX, storage.data_length,
        IREE_XDNA_TRANSACTION_HEADER_RECORD_SIZE,
        IREE_XDNA_TRANSACTION_HEADER_RECORD_SIZE, IREE_STATUS_INVALID_ARGUMENT,
        "AIE2 transaction image is truncated before its header");
  }
  const iree_xdna_transaction_header_t header =
      iree_xdna_transaction_decode_header(storage.data);
  if (header.magic != IREE_XDNA_TRANSACTION_MAGIC) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_HEADER_MAGIC, UINT32_MAX,
        UINT32_MAX, header.magic, IREE_XDNA_TRANSACTION_MAGIC,
        IREE_XDNA_TRANSACTION_MAGIC, IREE_STATUS_INVALID_ARGUMENT,
        "AIE2 transaction image has an invalid magic");
  }
  if (header.version != IREE_XDNA_TRANSACTION_VERSION) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_HEADER_VERSION, UINT32_MAX,
        UINT32_MAX, header.version, IREE_XDNA_TRANSACTION_VERSION,
        IREE_XDNA_TRANSACTION_VERSION, IREE_STATUS_INVALID_ARGUMENT,
        "AIE2 transaction image version %u is unsupported", header.version);
  }
  if (header.header_byte_length != IREE_XDNA_TRANSACTION_HEADER_RECORD_SIZE) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_HEADER_SIZE, UINT32_MAX,
        UINT32_MAX, header.header_byte_length,
        IREE_XDNA_TRANSACTION_HEADER_RECORD_SIZE,
        IREE_XDNA_TRANSACTION_HEADER_RECORD_SIZE, IREE_STATUS_INVALID_ARGUMENT,
        "AIE2 transaction header size %u is unsupported",
        header.header_byte_length);
  }
  if (header.file_byte_length != storage.data_length) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_FILE_LENGTH, UINT32_MAX,
        UINT32_MAX, header.file_byte_length, storage.data_length,
        storage.data_length, IREE_STATUS_INVALID_ARGUMENT,
        "AIE2 transaction file length %u disagrees with source length %zu",
        header.file_byte_length, storage.data_length);
  }
  if (header.target_generation != target->target_generation ||
      header.device_profile_revision != target->device_profile_revision ||
      header.device_profile_id != target->device_profile_id ||
      header.firmware_abi_id != target->firmware_abi_id) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_TARGET_IDENTITY, UINT32_MAX,
        UINT32_MAX, header.device_profile_id, target->device_profile_id,
        target->device_profile_id, IREE_STATUS_FAILED_PRECONDITION,
        "AIE2 transaction image does not match the admitted target identity");
  }
  if (header.transaction_format_major != IREE_XDNA_TRANSACTION_FORMAT_MAJOR ||
      header.transaction_format_minor != IREE_XDNA_TRANSACTION_FORMAT_MINOR ||
      header.transaction_generation !=
          IREE_XDNA_TRANSACTION_DEVICE_GENERATION ||
      (header.transaction_header_column_count != 4 &&
       header.transaction_header_column_count !=
           IREE_XDNA_TRANSACTION_CANONICAL_HEADER_COLUMN_COUNT) ||
      header.reserved0 != 0 || header.reserved1 != 0 || header.reserved2 != 0) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_TRANSACTION_FORMAT, UINT32_MAX,
        UINT32_MAX,
        ((uint32_t)header.transaction_format_major << 24) |
            ((uint32_t)header.transaction_format_minor << 16) |
            ((uint32_t)header.transaction_generation << 8) |
            header.transaction_header_column_count,
        0, UINT32_MAX, IREE_STATUS_INVALID_ARGUMENT,
        "AIE2 transaction format or generation does not match Phoenix 0.1/3");
  }
  if (header.required_column_count != target->column_count ||
      header.required_row_count != target->row_count ||
      header.required_column_count < 1 ||
      header.required_column_count >
          IREE_XDNA_TRANSACTION_USABLE_COLUMN_COUNT ||
      header.required_row_count != IREE_XDNA_TRANSACTION_ROW_COUNT ||
      header.raw_column_origin != IREE_XDNA_TRANSACTION_RAW_COLUMN_ORIGIN ||
      header.raw_column_count != IREE_XDNA_TRANSACTION_RAW_COLUMN_COUNT ||
      header.raw_row_count != IREE_XDNA_TRANSACTION_RAW_ROW_COUNT ||
      header.raw_memory_row_count !=
          IREE_XDNA_TRANSACTION_RAW_MEMORY_ROW_COUNT ||
      header.usable_column_count != IREE_XDNA_TRANSACTION_USABLE_COLUMN_COUNT ||
      header.physical_column_origin !=
          IREE_XDNA_TRANSACTION_PHYSICAL_COLUMN_ORIGIN ||
      header.column_shift != IREE_XDNA_TRANSACTION_COLUMN_SHIFT ||
      header.row_shift != IREE_XDNA_TRANSACTION_ROW_SHIFT ||
      header.dma_address_bit_count !=
          IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIT_COUNT ||
      header.raw_column_mask != IREE_XDNA_TRANSACTION_RAW_COLUMN_MASK ||
      header.available_column_mask !=
          IREE_XDNA_TRANSACTION_AVAILABLE_COLUMN_MASK ||
      header.dma_address_bias != IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIAS ||
      target->target_generation != IREE_XDNA_TARGET_GENERATION_AIE2 ||
      target->device_profile_revision != 1 ||
      target->device_profile_id != IREE_XDNA_ELF_PROFILE_AIE2 ||
      target->firmware_abi_id != IREE_XDNA_ELF_ABI_NPU1_TRANSACTION_0_1 ||
      target->row_count != IREE_XDNA_TRANSACTION_ROW_COUNT ||
      target->instruction_alignment !=
          IREE_XDNA_TRANSACTION_INSTRUCTION_ALIGNMENT ||
      target->instruction_byte_length_granularity !=
          IREE_XDNA_TRANSACTION_INSTRUCTION_GRANULARITY ||
      target->dma_address_bias != IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIAS ||
      target->dma_address_bit_count !=
          IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIT_COUNT) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_GEOMETRY, UINT32_MAX, UINT32_MAX,
        header.required_column_count, 1,
        IREE_XDNA_TRANSACTION_USABLE_COLUMN_COUNT,
        IREE_STATUS_FAILED_PRECONDITION,
        "AIE2 transaction geometry or target facts do not match Phoenix");
  }
  const uint32_t counts[] = {
      header.allocation_count, header.allocation_use_count,
      header.load_count,       header.entry_count,
      header.binding_count,    header.relocation_count,
      header.command_count,    header.invocation_count,
  };
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(counts); ++i) {
    if (counts[i] > IREE_XDNA_TRANSACTION_MAX_TABLE_RECORD_COUNT) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_TABLE_COUNT, UINT32_MAX,
          (uint32_t)i, counts[i], 0,
          IREE_XDNA_TRANSACTION_MAX_TABLE_RECORD_COUNT,
          IREE_STATUS_OUT_OF_RANGE,
          "AIE2 transaction table %u exceeds the record limit", (unsigned)i);
    }
  }
  if (header.allocation_count == 0 || header.entry_count == 0 ||
      header.command_count == 0 || header.invocation_count == 0) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_TABLE_COUNT, UINT32_MAX,
        UINT32_MAX, header.allocation_count, 1, UINT32_MAX,
        IREE_STATUS_INVALID_ARGUMENT,
        "AIE2 transaction image must contain allocations, entries, commands, "
        "and invocations");
  }
  iree_xdna_transaction_layout_t layout;
  IREE_RETURN_IF_ERROR(
      iree_xdna_transaction_compute_layout(&header, &layout, out_issue));
  if (layout.metadata_end > IREE_XDNA_TRANSACTION_MAX_METADATA_BYTE_LENGTH ||
      layout.payload_offset > header.file_byte_length) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_TABLE_LAYOUT, UINT32_MAX,
        UINT32_MAX, layout.metadata_end, 0,
        IREE_XDNA_TRANSACTION_MAX_METADATA_BYTE_LENGTH,
        IREE_STATUS_OUT_OF_RANGE,
        "AIE2 transaction tables do not fit inside the image");
  }
  for (uint64_t i = layout.metadata_end; i < layout.payload_offset; ++i) {
    if (storage.data[i] != 0) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_TABLE_LAYOUT, UINT32_MAX,
          UINT32_MAX, storage.data[i], 0, 0, IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 transaction alignment padding is not zero");
    }
  }
  iree_xdna_transaction_image_t image = {
      .storage = storage.data,
      .storage_length = storage.data_length,
      .header = header,
      .allocations = storage.data + layout.allocations_offset,
      .allocation_uses = storage.data + layout.allocation_uses_offset,
      .loads = storage.data + layout.loads_offset,
      .entries = storage.data + layout.entries_offset,
      .bindings = storage.data + layout.bindings_offset,
      .relocations = storage.data + layout.relocations_offset,
      .commands = storage.data + layout.commands_offset,
      .invocations = storage.data + layout.invocations_offset,
      .names = storage.data + layout.names_offset,
      .payload = storage.data + layout.payload_offset,
      .payload_length = header.file_byte_length - layout.payload_offset,
  };

  // Validate allocations and loads.
  uint32_t next_load = 0;
  for (uint32_t i = 0; i < header.allocation_count; ++i) {
    const iree_xdna_transaction_allocation_record_t allocation =
        iree_xdna_transaction_image_allocation(&image, i);
    if (allocation.domain != IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_COMMAND &&
        allocation.domain != IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_DMA) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_ALLOCATION_DOMAIN, UINT32_MAX,
          i, allocation.domain, IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_COMMAND,
          IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_DMA,
          IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 allocation %u has an invalid domain", i);
    }
    if ((allocation.flags &
         ~(IREE_XDNA_TRANSACTION_ALLOCATION_FLAG_IMMUTABLE |
           IREE_XDNA_TRANSACTION_ALLOCATION_FLAG_DEVICE_WRITE)) != 0 ||
        ((allocation.flags & IREE_XDNA_TRANSACTION_ALLOCATION_FLAG_IMMUTABLE) !=
             0 &&
         (allocation.flags &
          IREE_XDNA_TRANSACTION_ALLOCATION_FLAG_DEVICE_WRITE) != 0)) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_ALLOCATION_FLAGS, UINT32_MAX,
          i, allocation.flags, 0,
          IREE_XDNA_TRANSACTION_ALLOCATION_FLAG_IMMUTABLE |
              IREE_XDNA_TRANSACTION_ALLOCATION_FLAG_DEVICE_WRITE,
          IREE_STATUS_INVALID_ARGUMENT, "AIE2 allocation %u has invalid flags",
          i);
    }
    if (allocation.byte_length == 0 ||
        allocation.byte_length > IREE_HOST_SIZE_MAX) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_ALLOCATION_LENGTH, UINT32_MAX,
          i, allocation.byte_length, 1, IREE_HOST_SIZE_MAX,
          IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 allocation %u has an invalid byte length", i);
    }
    if (allocation.alignment == 0 ||
        !iree_is_power_of_two_uint64(allocation.alignment) ||
        (allocation.domain == IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_COMMAND &&
         allocation.alignment < target->instruction_alignment)) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_ALLOCATION_ALIGNMENT,
          UINT32_MAX, i, allocation.alignment, 1, UINT64_MAX,
          IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 allocation %u alignment is invalid for its domain", i);
    }
    if (allocation.first_load != next_load ||
        !iree_xdna_transaction_range_fits(next_load, allocation.load_count,
                                          header.load_count)) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_ALLOCATION_LOADS, UINT32_MAX,
          i, allocation.first_load, next_load, header.load_count,
          IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 allocation %u load slice is invalid", i);
    }
    uint64_t previous_end = 0;
    for (uint32_t j = 0; j < allocation.load_count; ++j) {
      const iree_xdna_transaction_load_record_t load =
          iree_xdna_transaction_image_load(&image, next_load + j);
      if (load.allocation_ordinal != i || load.memory_size == 0 ||
          load.file_size > load.memory_size || load.alignment == 0 ||
          !iree_is_power_of_two_uint64(load.alignment) ||
          load.destination_offset % load.alignment !=
              load.source_offset % load.alignment ||
          !iree_xdna_transaction_range_fits(load.destination_offset,
                                            load.memory_size,
                                            allocation.byte_length) ||
          !iree_xdna_transaction_range_fits(load.source_offset, load.file_size,
                                            image.payload_length)) {
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_LOAD_RANGE, UINT32_MAX,
            next_load + j, load.destination_offset, 0, allocation.byte_length,
            IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 load %u has an invalid range or alignment", next_load + j);
      }
      if (j != 0 && load.destination_offset < previous_end) {
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_LOAD_ORDER, UINT32_MAX,
            next_load + j, load.destination_offset, previous_end,
            allocation.byte_length, IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 load %u is not destination ordered", next_load + j);
      }
      previous_end = (uint64_t)load.destination_offset + load.memory_size;
    }
    next_load += allocation.load_count;
  }
  if (next_load != header.load_count) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_ALLOCATION_LOADS, UINT32_MAX,
        UINT32_MAX, next_load, header.load_count, header.load_count,
        IREE_STATUS_INVALID_ARGUMENT, "AIE2 image has unowned load rows");
  }

  // Validate bindings.
  for (uint32_t i = 0; i < header.binding_count; ++i) {
    const iree_xdna_transaction_binding_record_t binding =
        iree_xdna_transaction_image_binding(&image, i);
    if (binding.kind == IREE_XDNA_TRANSACTION_BINDING_KIND_NONE) {
      if (binding.address_space !=
              IREE_XDNA_TRANSACTION_BINDING_ADDRESS_SPACE_NONE ||
          binding.access != 0 || binding.usage != 0 ||
          binding.minimum_byte_length != 0 || binding.minimum_alignment != 0 ||
          binding.minimum_byte_offset != 0 ||
          binding.maximum_byte_offset != 0) {
        return iree_xdna_transaction_issue(
            out_issue, IREE_XDNA_TRANSACTION_ISSUE_BINDING_FIELDS, UINT32_MAX,
            i, binding.kind, 0, 0, IREE_STATUS_INVALID_ARGUMENT,
            "AIE2 unused binding %u must be all zero", i);
      }
      continue;
    }
    if (binding.kind != IREE_XDNA_TRANSACTION_BINDING_KIND_BUFFER ||
        (binding.address_space !=
             IREE_XDNA_TRANSACTION_BINDING_ADDRESS_SPACE_GLOBAL &&
         binding.address_space !=
             IREE_XDNA_TRANSACTION_BINDING_ADDRESS_SPACE_HOST) ||
        binding.access == 0 ||
        (binding.access & ~IREE_XDNA_TRANSACTION_KNOWN_BINDING_ACCESS) != 0 ||
        (binding.usage & ~IREE_XDNA_TRANSACTION_KNOWN_BINDING_USAGE) != 0 ||
        binding.minimum_byte_offset > binding.maximum_byte_offset ||
        !iree_is_power_of_two_uint64(binding.minimum_alignment)) {
      return iree_xdna_transaction_issue(
          out_issue, IREE_XDNA_TRANSACTION_ISSUE_BINDING_FIELDS, UINT32_MAX, i,
          binding.kind, 0, UINT32_MAX, IREE_STATUS_INVALID_ARGUMENT,
          "AIE2 binding %u has invalid fields", i);
    }
  }

  // Validate entries and exhaust all remaining tables.
  uint32_t next_allocation_use = 0;
  uint32_t next_binding = 0;
  uint32_t next_relocation = 0;
  uint32_t next_command = 0;
  uint32_t next_invocation = 0;
  for (uint32_t i = 0; i < header.entry_count; ++i) {
    const iree_xdna_transaction_entry_record_t entry =
        iree_xdna_transaction_image_entry(&image, i);
    IREE_RETURN_IF_ERROR(iree_xdna_transaction_validate_entry(
        &image, target, i, &entry, &next_allocation_use, &next_binding,
        &next_relocation, &next_command, &next_invocation, out_issue));
  }
  if (next_allocation_use != header.allocation_use_count ||
      next_binding != header.binding_count ||
      next_relocation != header.relocation_count ||
      next_command != header.command_count ||
      next_invocation != header.invocation_count) {
    return iree_xdna_transaction_issue(
        out_issue, IREE_XDNA_TRANSACTION_ISSUE_ENTRY_RANGES, UINT32_MAX,
        UINT32_MAX, next_invocation, header.invocation_count,
        header.invocation_count, IREE_STATUS_INVALID_ARGUMENT,
        "AIE2 transaction metadata contains unowned rows");
  }
  *out_image = image;
  return iree_ok_status();
}

iree_xdna_transaction_allocation_record_t
iree_xdna_transaction_image_allocation(
    const iree_xdna_transaction_image_t* image, uint32_t ordinal) {
  return iree_xdna_transaction_decode_allocation(
      image->allocations +
      (uint64_t)ordinal * IREE_XDNA_TRANSACTION_ALLOCATION_RECORD_SIZE);
}

uint32_t iree_xdna_transaction_image_allocation_use(
    const iree_xdna_transaction_image_t* image, uint32_t ordinal) {
  return iree_unaligned_load_le_u32(image->allocation_uses +
                                    (uint64_t)ordinal * sizeof(uint32_t));
}

iree_xdna_transaction_load_record_t iree_xdna_transaction_image_load(
    const iree_xdna_transaction_image_t* image, uint32_t ordinal) {
  return iree_xdna_transaction_decode_load(
      image->loads +
      (uint64_t)ordinal * IREE_XDNA_TRANSACTION_LOAD_RECORD_SIZE);
}

iree_xdna_transaction_entry_record_t iree_xdna_transaction_image_entry(
    const iree_xdna_transaction_image_t* image, uint32_t ordinal) {
  return iree_xdna_transaction_decode_entry(
      image->entries +
      (uint64_t)ordinal * IREE_XDNA_TRANSACTION_ENTRY_RECORD_SIZE);
}

iree_xdna_transaction_binding_record_t iree_xdna_transaction_image_binding(
    const iree_xdna_transaction_image_t* image, uint32_t ordinal) {
  return iree_xdna_transaction_decode_binding(
      image->bindings +
      (uint64_t)ordinal * IREE_XDNA_TRANSACTION_BINDING_RECORD_SIZE);
}

iree_xdna_transaction_relocation_record_t
iree_xdna_transaction_image_relocation(
    const iree_xdna_transaction_image_t* image, uint32_t ordinal) {
  return iree_xdna_transaction_decode_relocation(
      image->relocations +
      (uint64_t)ordinal * IREE_XDNA_TRANSACTION_RELOCATION_RECORD_SIZE);
}

iree_xdna_transaction_command_record_t iree_xdna_transaction_image_command(
    const iree_xdna_transaction_image_t* image, uint32_t ordinal) {
  return iree_xdna_transaction_decode_command(
      image->commands +
      (uint64_t)ordinal * IREE_XDNA_TRANSACTION_COMMAND_RECORD_SIZE);
}

iree_xdna_transaction_invocation_record_t
iree_xdna_transaction_image_invocation(
    const iree_xdna_transaction_image_t* image, uint32_t ordinal) {
  return iree_xdna_transaction_decode_invocation(
      image->invocations +
      (uint64_t)ordinal * IREE_XDNA_TRANSACTION_INVOCATION_RECORD_SIZE);
}

iree_string_view_t iree_xdna_transaction_image_entry_name(
    const iree_xdna_transaction_image_t* image,
    const iree_xdna_transaction_entry_record_t* entry) {
  return iree_make_string_view((const char*)image->names + entry->name_offset,
                               entry->name_length);
}
