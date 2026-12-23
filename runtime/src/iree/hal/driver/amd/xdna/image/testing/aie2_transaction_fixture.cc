// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/xdna/image/testing/aie2_transaction_fixture.h"

#include <algorithm>
#include <array>
#include <cstring>

#include "iree/schemas/xdna_transaction.h"

namespace iree::hal::amd::xdna::testing {
namespace {

constexpr uint32_t kColumnShift = 25;
constexpr uint32_t kRowShift = 20;

uint32_t TileAddress(uint32_t column, uint32_t row, uint32_t offset = 0) {
  return (column << kColumnShift) | (row << kRowShift) | offset;
}

void WriteU32(std::vector<uint8_t>& bytes, size_t offset, uint32_t value) {
  for (uint32_t i = 0; i < 4; ++i) {
    bytes[offset + i] = static_cast<uint8_t>(value >> (i * 8));
  }
}

void BeginTransaction(std::vector<uint8_t>& bytes, uint8_t column_count) {
  bytes.assign(IREE_XDNA_TRANSACTION_FORMAT_HEADER_SIZE, 0);
  bytes[1] = 1;
  bytes[2] = IREE_XDNA_TRANSACTION_DEVICE_GENERATION;
  bytes[3] = IREE_XDNA_TRANSACTION_ROW_COUNT;
  bytes[4] = column_count;
  bytes[5] = IREE_XDNA_TRANSACTION_RAW_MEMORY_ROW_COUNT;
}

void FinishTransaction(std::vector<uint8_t>& bytes, uint32_t operation_count) {
  WriteU32(bytes, 8, operation_count);
  WriteU32(bytes, 12, static_cast<uint32_t>(bytes.size()));
}

void AppendNoOps(std::vector<uint8_t>& bytes, uint32_t count) {
  for (uint32_t i = 0; i < count; ++i) {
    const size_t offset = bytes.size();
    bytes.resize(offset + 4, 0);
    bytes[offset] = IREE_XDNA_TRANSACTION_OPCODE_NOOP;
  }
}

void AppendWrite32(std::vector<uint8_t>& bytes, uint32_t address,
                   uint32_t value) {
  const size_t offset = bytes.size();
  bytes.resize(offset + 24, 0);
  bytes[offset] = IREE_XDNA_TRANSACTION_OPCODE_WRITE;
  WriteU32(bytes, offset + 8, address);
  WriteU32(bytes, offset + 16, value);
  WriteU32(bytes, offset + 20, 24);
}

void AppendMaskWrite32(std::vector<uint8_t>& bytes, uint32_t address,
                       uint32_t value, uint32_t mask) {
  const size_t offset = bytes.size();
  bytes.resize(offset + 32, 0);
  bytes[offset] = IREE_XDNA_TRANSACTION_OPCODE_MASKWRITE;
  WriteU32(bytes, offset + 8, address);
  WriteU32(bytes, offset + 16, value);
  WriteU32(bytes, offset + 20, mask);
  WriteU32(bytes, offset + 24, 32);
}

void AppendMaskPoll32(std::vector<uint8_t>& bytes, uint32_t address,
                      uint32_t value, uint32_t mask) {
  const size_t offset = bytes.size();
  bytes.resize(offset + 32, 0);
  bytes[offset] = IREE_XDNA_TRANSACTION_OPCODE_MASKPOLL;
  WriteU32(bytes, offset + 8, address);
  WriteU32(bytes, offset + 16, value);
  WriteU32(bytes, offset + 20, mask);
  WriteU32(bytes, offset + 24, 32);
}

void AppendBlockWrite32(std::vector<uint8_t>& bytes, uint32_t column,
                        uint32_t row, uint32_t address, const uint32_t* words,
                        uint32_t word_count) {
  const uint32_t record_bytes = 16 + word_count * 4;
  const size_t offset = bytes.size();
  bytes.resize(offset + record_bytes, 0);
  bytes[offset] = IREE_XDNA_TRANSACTION_OPCODE_BLOCKWRITE;
  bytes[offset + 4] = static_cast<uint8_t>(column);
  bytes[offset + 5] = static_cast<uint8_t>(row);
  WriteU32(bytes, offset + 8, address);
  WriteU32(bytes, offset + 12, record_bytes);
  for (uint32_t i = 0; i < word_count; ++i) {
    WriteU32(bytes, offset + 16 + i * 4, words[i]);
  }
}

struct ProductBuilder {
  iree_xdna_transaction_header_t header = {};
  std::vector<iree_xdna_transaction_allocation_record_t> allocations;
  std::vector<uint32_t> allocation_uses;
  std::vector<iree_xdna_transaction_load_record_t> loads;
  std::vector<iree_xdna_transaction_entry_record_t> entries;
  std::vector<iree_xdna_transaction_binding_record_t> bindings;
  std::vector<iree_xdna_transaction_relocation_record_t> relocations;
  std::vector<iree_xdna_transaction_command_record_t> commands;
  std::vector<iree_xdna_transaction_invocation_record_t> invocations;
  std::vector<uint8_t> names = {'m', 'a', 'i', 'n'};
  std::vector<uint8_t> payload;

  std::vector<uint8_t> Build() const {
    iree_xdna_transaction_desc_t desc = {};
    desc.header = header;
    desc.allocations = allocations.data();
    desc.allocation_count = static_cast<uint32_t>(allocations.size());
    desc.allocation_uses = allocation_uses.data();
    desc.allocation_use_count = static_cast<uint32_t>(allocation_uses.size());
    desc.loads = loads.data();
    desc.load_count = static_cast<uint32_t>(loads.size());
    desc.entries = entries.data();
    desc.entry_count = static_cast<uint32_t>(entries.size());
    desc.bindings = bindings.data();
    desc.binding_count = static_cast<uint32_t>(bindings.size());
    desc.relocations = relocations.data();
    desc.relocation_count = static_cast<uint32_t>(relocations.size());
    desc.commands = commands.data();
    desc.command_count = static_cast<uint32_t>(commands.size());
    desc.invocations = invocations.data();
    desc.invocation_count = static_cast<uint32_t>(invocations.size());
    desc.names = iree_make_const_byte_span(names.data(), names.size());
    desc.payload = iree_make_const_byte_span(payload.data(), payload.size());
    uint32_t size = 0;
    IREE_CHECK_OK(iree_xdna_transaction_image_size(&desc, &size, nullptr));
    std::vector<uint8_t> bytes(size);
    IREE_CHECK_OK(iree_xdna_transaction_image_serialize(
        &desc, iree_make_byte_span(bytes.data(), bytes.size()), nullptr));
    return bytes;
  }
};

std::vector<uint8_t> BuildNoOpTransaction(uint8_t header_column_count,
                                          uint32_t noop_count) {
  std::vector<uint8_t> transaction;
  BeginTransaction(transaction, header_column_count);
  AppendNoOps(transaction, noop_count);
  FinishTransaction(transaction, noop_count);
  return transaction;
}

void BuildDmaLoopbackTransaction(std::vector<uint8_t>& transaction,
                                 uint8_t header_column_count,
                                 uint32_t field_offsets[2]) {
  constexpr uint32_t kColumn = 1;
  constexpr uint32_t kOrigin = kColumn << kColumnShift;
  constexpr uint32_t kDataBytes = 64;
  const uint32_t bd[8] = {
      kDataBytes / 4, 0, 0, 0, 2u << 30, 2u << 24, 0, 1u << 25,
  };
  BeginTransaction(transaction, header_column_count);
  AppendMaskWrite32(transaction, kOrigin + 0x0001F000, 0x00000400, 0x00000C00);
  AppendMaskWrite32(transaction, kOrigin + 0x0001F004, 0x00000010, 0x00000030);
  AppendWrite32(transaction, kOrigin + 0x0003F114, 0x80000000u);
  AppendWrite32(transaction, kOrigin + 0x0003F010, 0x80000005u);
  const uint32_t first_block_offset = static_cast<uint32_t>(transaction.size());
  AppendBlockWrite32(transaction, kColumn, 0, kOrigin + 0x0001D000, bd, 8);
  const uint32_t second_block_offset =
      static_cast<uint32_t>(transaction.size());
  AppendBlockWrite32(transaction, kColumn, 0, kOrigin + 0x0001D020, bd, 8);
  AppendWrite32(transaction, kOrigin + 0x0001D204, 0);
  AppendWrite32(transaction, kOrigin + 0x0001D214, 1);
  AppendMaskPoll32(transaction, kOrigin + 0x0001D220, 0, 0x0078003Cu);
  AppendMaskPoll32(transaction, kOrigin + 0x0001D228, 0, 0x0078003Cu);
  FinishTransaction(transaction, 10);
  field_offsets[0] = first_block_offset + 16 + 4;
  field_offsets[1] = second_block_offset + 16 + 4;
}

}  // namespace

iree_hal_amd_xdna_image_target_t MakeAie2ImageTarget(uint16_t column_count) {
  auto target = iree_hal_amd_xdna_image_target_aie2(column_count, 6);
  target.instruction_alignment = IREE_XDNA_TRANSACTION_INSTRUCTION_ALIGNMENT;
  target.instruction_granularity =
      IREE_XDNA_TRANSACTION_INSTRUCTION_GRANULARITY;
  return target;
}

std::vector<uint8_t> BuildAie2NoOpTransactionProduct(
    uint16_t column_count, uint8_t header_column_count, uint32_t noop_count) {
  const std::vector<uint8_t> transaction =
      BuildNoOpTransaction(header_column_count, noop_count);
  ProductBuilder product;
  iree_xdna_transaction_header_initialize_phoenix(
      column_count, header_column_count, &product.header);
  product.allocations.push_back({
      .domain = IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_COMMAND,
      .flags = 0,
      .byte_length = transaction.size(),
      .alignment = IREE_XDNA_TRANSACTION_INSTRUCTION_ALIGNMENT,
      .first_load = 0,
      .load_count = 1,
  });
  product.allocation_uses.push_back(0);
  product.loads.push_back({
      .allocation_ordinal = 0,
      .destination_offset = 0,
      .source_offset = 0,
      .file_size = static_cast<uint32_t>(transaction.size()),
      .memory_size = static_cast<uint32_t>(transaction.size()),
      .alignment = 4,
  });
  product.entries.push_back({
      .name_offset = 0,
      .name_length = static_cast<uint32_t>(product.names.size()),
      .first_allocation_use = 0,
      .allocation_use_count = 1,
      .first_binding = 0,
      .binding_count = 0,
      .first_static_relocation = 0,
      .static_relocation_count = 0,
      .first_dynamic_relocation = 0,
      .dynamic_relocation_count = 0,
      .first_command = 0,
      .command_count = 1,
      .first_invocation = 0,
      .invocation_count = 1,
  });
  product.commands.push_back({
      .allocation_use = 0,
      .byte_offset = 0,
      .byte_length = static_cast<uint32_t>(transaction.size()),
      .flags = 0,
  });
  product.invocations.push_back({
      .first_command = 0,
      .command_count = 1,
      .next_invocation = 0,
      .flags = 0,
  });
  product.payload = transaction;
  return product.Build();
}

std::vector<uint8_t> BuildAie2ChainTransactionProduct(uint32_t command_count,
                                                      uint16_t column_count) {
  const std::vector<uint8_t> transaction = BuildNoOpTransaction(5, 1);
  const uint32_t stride = IREE_XDNA_TRANSACTION_INSTRUCTION_ALIGNMENT;
  const uint64_t allocation_length =
      (uint64_t)(command_count - 1u) * stride + transaction.size();
  ProductBuilder product;
  iree_xdna_transaction_header_initialize_phoenix(column_count, 5,
                                                  &product.header);
  product.allocations.push_back({
      .domain = IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_COMMAND,
      .flags = 0,
      .byte_length = allocation_length,
      .alignment = stride,
      .first_load = 0,
      .load_count = command_count,
  });
  product.allocation_uses.push_back(0);
  for (uint32_t i = 0; i < command_count; ++i) {
    product.loads.push_back({
        .allocation_ordinal = 0,
        .destination_offset = i * stride,
        .source_offset = i * static_cast<uint32_t>(transaction.size()),
        .file_size = static_cast<uint32_t>(transaction.size()),
        .memory_size = static_cast<uint32_t>(transaction.size()),
        .alignment = 4,
    });
    product.commands.push_back({
        .allocation_use = 0,
        .byte_offset = i * stride,
        .byte_length = static_cast<uint32_t>(transaction.size()),
        .flags = 0,
    });
    product.payload.insert(product.payload.end(), transaction.begin(),
                           transaction.end());
  }
  product.entries.push_back({
      .name_offset = 0,
      .name_length = static_cast<uint32_t>(product.names.size()),
      .first_allocation_use = 0,
      .allocation_use_count = 1,
      .first_binding = 0,
      .binding_count = 0,
      .first_static_relocation = 0,
      .static_relocation_count = 0,
      .first_dynamic_relocation = 0,
      .dynamic_relocation_count = 0,
      .first_command = 0,
      .command_count = command_count,
      .first_invocation = 0,
      .invocation_count = 1,
  });
  product.invocations.push_back({
      .first_command = 0,
      .command_count = command_count,
      .next_invocation = 0,
      .flags = 0,
  });
  return product.Build();
}

std::vector<uint8_t> BuildAie2DmaLoopbackChainTransactionProduct(
    uint32_t command_count, uint16_t column_count,
    uint8_t header_column_count) {
  std::vector<uint8_t> transaction;
  uint32_t field_offsets[2] = {0, 0};
  BuildDmaLoopbackTransaction(transaction, header_column_count, field_offsets);
  const uint32_t stride = IREE_XDNA_TRANSACTION_INSTRUCTION_ALIGNMENT;
  const uint64_t allocation_length =
      (uint64_t)(command_count - 1u) * stride + transaction.size();
  ProductBuilder product;
  iree_xdna_transaction_header_initialize_phoenix(
      column_count, header_column_count, &product.header);
  product.allocations.push_back({
      .domain = IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_COMMAND,
      .flags = 0,
      .byte_length = allocation_length,
      .alignment = stride,
      .first_load = 0,
      .load_count = command_count,
  });
  product.allocation_uses.push_back(0);
  for (uint32_t i = 0; i < command_count; ++i) {
    product.loads.push_back({
        .allocation_ordinal = 0,
        .destination_offset = i * stride,
        .source_offset = i * static_cast<uint32_t>(transaction.size()),
        .file_size = static_cast<uint32_t>(transaction.size()),
        .memory_size = static_cast<uint32_t>(transaction.size()),
        .alignment = 4,
    });
    product.commands.push_back({
        .allocation_use = 0,
        .byte_offset = i * stride,
        .byte_length = static_cast<uint32_t>(transaction.size()),
        .flags = 0,
    });
    product.payload.insert(product.payload.end(), transaction.begin(),
                           transaction.end());
  }
  product.entries.push_back({
      .name_offset = 0,
      .name_length = static_cast<uint32_t>(product.names.size()),
      .first_allocation_use = 0,
      .allocation_use_count = 1,
      .first_binding = 0,
      .binding_count = 2,
      .first_static_relocation = 0,
      .static_relocation_count = 0,
      .first_dynamic_relocation = 0,
      .dynamic_relocation_count = 2 * command_count,
      .first_command = 0,
      .command_count = command_count,
      .first_invocation = 0,
      .invocation_count = 1,
  });
  product.bindings.push_back({
      .kind = IREE_XDNA_TRANSACTION_BINDING_KIND_BUFFER,
      .address_space = IREE_XDNA_TRANSACTION_BINDING_ADDRESS_SPACE_GLOBAL,
      .access = IREE_XDNA_TRANSACTION_BINDING_ACCESS_READ |
                IREE_XDNA_TRANSACTION_BINDING_ACCESS_WRITE,
      .usage = IREE_XDNA_TRANSACTION_BINDING_USAGE_DEVICE_VISIBLE,
      .minimum_byte_length = 512,
      .minimum_alignment = 4,
      .minimum_byte_offset = 0,
      .maximum_byte_offset = UINT64_MAX,
  });
  product.bindings.push_back({
      .kind = IREE_XDNA_TRANSACTION_BINDING_KIND_BUFFER,
      .address_space = IREE_XDNA_TRANSACTION_BINDING_ADDRESS_SPACE_GLOBAL,
      .access = IREE_XDNA_TRANSACTION_BINDING_ACCESS_READ,
      .usage = IREE_XDNA_TRANSACTION_BINDING_USAGE_DEVICE_VISIBLE,
      .minimum_byte_length = 512,
      .minimum_alignment = 4,
      .minimum_byte_offset = 0,
      .maximum_byte_offset = UINT64_MAX,
  });
  for (uint32_t i = 0; i < command_count; ++i) {
    for (uint32_t j = 0; j < 2; ++j) {
      product.relocations.push_back({
          .destination_use = 0,
          .source_ordinal = j,
          .byte_offset = i * stride + field_offsets[j],
          .kind = IREE_XDNA_TRANSACTION_RELOCATION_KIND_DMA_ADDRESS_48,
          .addend = 128,
          .minimum_value = IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIAS,
          .maximum_value = IREE_XDNA_TRANSACTION_DMA_ADDRESS_MAXIMUM,
          .alignment = 4,
      });
    }
  }
  product.invocations.push_back({
      .first_command = 0,
      .command_count = command_count,
      .next_invocation = 0,
      .flags = 0,
  });
  return product.Build();
}

std::vector<uint8_t> BuildAie2DmaLoopbackTransactionProduct(
    uint16_t column_count, uint8_t header_column_count) {
  return BuildAie2DmaLoopbackChainTransactionProduct(1, column_count,
                                                     header_column_count);
}

}  // namespace iree::hal::amd::xdna::testing
