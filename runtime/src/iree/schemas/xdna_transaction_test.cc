// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/schemas/xdna_transaction.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree {
namespace {

using ::iree::StatusCode;
using ::iree::testing::status::StatusIs;

constexpr uint32_t kPhoenixColumnShift = 25;
constexpr uint32_t kPhoenixRowShift = 20;
constexpr uint32_t kPhoenixDmaBias = 0x80000000u;

uint32_t PhoenixTileAddress(uint32_t column, uint32_t row,
                            uint32_t offset = 0) {
  return (column << kPhoenixColumnShift) | (row << kPhoenixRowShift) | offset;
}

void WriteU32(std::vector<uint8_t>& bytes, size_t offset, uint32_t value) {
  for (uint32_t i = 0; i < 4; ++i) {
    bytes[offset + i] = static_cast<uint8_t>(value >> (i * 8));
  }
}

void BeginTransaction(std::vector<uint8_t>& bytes, uint8_t column_count = 5) {
  bytes.assign(IREE_XDNA_TRANSACTION_FORMAT_HEADER_SIZE, 0);
  bytes[1] = 1;  // Version 0.1.
  bytes[2] = 3;  // Phoenix generation.
  bytes[3] = 6;  // Rows.
  bytes[4] = column_count;
  bytes[5] = 1;  // Memory-tile rows.
}

void FinishTransaction(std::vector<uint8_t>& bytes, uint32_t operation_count) {
  WriteU32(bytes, 8, operation_count);
  WriteU32(bytes, 12, static_cast<uint32_t>(bytes.size()));
}

void AppendNoOps(std::vector<uint8_t>& bytes, uint32_t count) {
  for (uint32_t i = 0; i < count; ++i) {
    const size_t offset = bytes.size();
    bytes.resize(offset + 4, 0);
    bytes[offset] = 5;
  }
}

void AppendWrite32(std::vector<uint8_t>& bytes, uint32_t address,
                   uint32_t value) {
  const size_t offset = bytes.size();
  bytes.resize(offset + 24, 0);
  bytes[offset] = 0;
  WriteU32(bytes, offset + 8, address);
  WriteU32(bytes, offset + 16, value);
  WriteU32(bytes, offset + 20, 24);
}

void AppendMaskWrite32(std::vector<uint8_t>& bytes, uint32_t address,
                       uint32_t value, uint32_t mask) {
  const size_t offset = bytes.size();
  bytes.resize(offset + 32, 0);
  bytes[offset] = 3;
  WriteU32(bytes, offset + 8, address);
  WriteU32(bytes, offset + 16, value);
  WriteU32(bytes, offset + 20, mask);
  WriteU32(bytes, offset + 24, 32);
}

void AppendMaskPoll32(std::vector<uint8_t>& bytes, uint32_t address,
                      uint32_t value, uint32_t mask) {
  const size_t offset = bytes.size();
  bytes.resize(offset + 32, 0);
  bytes[offset] = 4;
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
  bytes[offset] = 1;
  bytes[offset + 4] = static_cast<uint8_t>(column);
  bytes[offset + 5] = static_cast<uint8_t>(row);
  WriteU32(bytes, offset + 8, address);
  WriteU32(bytes, offset + 12, record_bytes);
  for (uint32_t i = 0; i < word_count; ++i) {
    WriteU32(bytes, offset + 16 + i * 4, words[i]);
  }
}

void AppendSync(std::vector<uint8_t>& bytes, uint32_t direction,
                uint32_t column, uint32_t row, uint32_t column_count,
                uint32_t row_count, uint32_t channel) {
  const size_t offset = bytes.size();
  bytes.resize(offset + 16, 0);
  bytes[offset] = 128;
  WriteU32(bytes, offset + 4, 16);
  WriteU32(
      bytes, offset + 8,
      (direction & 0xFFu) | ((row & 0xFFu) << 8) | ((column & 0xFFu) << 16));
  WriteU32(bytes, offset + 12,
           ((row_count & 0xFFu) << 8) | ((column_count & 0xFFu) << 16) |
               ((channel & 0xFFu) << 24));
}

std::vector<uint8_t> MakeNoOpOracleTransaction() {
  std::vector<uint8_t> bytes;
  BeginTransaction(bytes, 5);
  AppendNoOps(bytes, 12);
  FinishTransaction(bytes, 12);
  return bytes;
}

iree_xdna_transaction_target_t MakePhoenixTarget(uint16_t column_count = 4) {
  iree_xdna_transaction_target_t target = {};
  iree_xdna_transaction_target_initialize_phoenix(column_count, &target);
  return target;
}

struct Product {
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

  iree_xdna_transaction_desc_t desc() const {
    iree_xdna_transaction_desc_t result = {};
    result.header = header;
    result.allocations = allocations.data();
    result.allocation_count = static_cast<uint32_t>(allocations.size());
    result.allocation_uses = allocation_uses.data();
    result.allocation_use_count = static_cast<uint32_t>(allocation_uses.size());
    result.loads = loads.data();
    result.load_count = static_cast<uint32_t>(loads.size());
    result.entries = entries.data();
    result.entry_count = static_cast<uint32_t>(entries.size());
    result.bindings = bindings.data();
    result.binding_count = static_cast<uint32_t>(bindings.size());
    result.relocations = relocations.data();
    result.relocation_count = static_cast<uint32_t>(relocations.size());
    result.commands = commands.data();
    result.command_count = static_cast<uint32_t>(commands.size());
    result.invocations = invocations.data();
    result.invocation_count = static_cast<uint32_t>(invocations.size());
    result.names = iree_make_const_byte_span(names.data(), names.size());
    result.payload = iree_make_const_byte_span(payload.data(), payload.size());
    return result;
  }
};

Product MakeSimpleProduct(const std::vector<uint8_t>& transaction,
                          uint16_t required_columns = 4,
                          uint8_t header_columns = 5) {
  Product product;
  iree_xdna_transaction_header_initialize_phoenix(
      required_columns, header_columns, &product.header);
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
  return product;
}

Status SerializeProduct(const Product& product, std::vector<uint8_t>* out_bytes,
                        iree_xdna_transaction_issue_t* out_issue) {
  iree_xdna_transaction_desc_t desc = product.desc();
  uint32_t size = 0;
  iree_status_t status =
      iree_xdna_transaction_image_size(&desc, &size, out_issue);
  if (!iree_status_is_ok(status)) {
    return Status(std::move(status));
  }
  std::vector<uint8_t> bytes(size);
  status = iree_xdna_transaction_image_serialize(
      &desc, iree_make_byte_span(bytes.data(), bytes.size()), out_issue);
  if (iree_status_is_ok(status)) {
    *out_bytes = std::move(bytes);
  }
  return Status(std::move(status));
}

Status ParseProduct(const std::vector<uint8_t>& bytes,
                    const iree_xdna_transaction_target_t& target,
                    iree_xdna_transaction_image_t* out_image,
                    iree_xdna_transaction_issue_t* out_issue) {
  iree_status_t status = iree_xdna_transaction_image_parse(
      iree_make_const_byte_span(bytes.data(), bytes.size()), &target, out_image,
      out_issue);
  return Status(std::move(status));
}

void ExpectParseIssue(const Product& product,
                      const iree_xdna_transaction_target_t& target,
                      iree_xdna_transaction_issue_kind_t expected_kind,
                      StatusCode expected_code) {
  std::vector<uint8_t> bytes;
  iree_xdna_transaction_issue_t issue = {};
  IREE_ASSERT_OK(SerializeProduct(product, &bytes, &issue));
  iree_xdna_transaction_image_t image = {};
  issue = {};
  Status status = ParseProduct(bytes, target, &image, &issue);
  EXPECT_THAT(status, StatusIs(expected_code)) << issue.kind;
  EXPECT_EQ(issue.kind, expected_kind);
}

void ExpectParseIssue(const std::vector<uint8_t>& bytes,
                      const iree_xdna_transaction_target_t& target,
                      iree_xdna_transaction_issue_kind_t expected_kind,
                      StatusCode expected_code) {
  iree_xdna_transaction_image_t image = {};
  iree_xdna_transaction_issue_t issue = {};
  Status status = ParseProduct(bytes, target, &image, &issue);
  EXPECT_THAT(status, StatusIs(expected_code)) << issue.kind;
  EXPECT_EQ(issue.kind, expected_kind);
}

TEST(XdnaTransactionTest, SerializesAndValidatesPhoenixNoOpOracleFixture) {
  const std::vector<uint8_t> transaction = MakeNoOpOracleTransaction();
  ASSERT_EQ(transaction.size(), 64u);
  Product product = MakeSimpleProduct(transaction, /*required_columns=*/4,
                                      /*header_columns=*/5);
  std::vector<uint8_t> bytes;
  iree_xdna_transaction_issue_t issue = {};
  IREE_ASSERT_OK(SerializeProduct(product, &bytes, &issue));

  // 128 header + 32 allocation + 4 use + 24 load + 56 entry + 16 command +
  // 16 invocation + 4 name = 280; payload starts aligned at 280.
  ASSERT_EQ(bytes.size(), 280u + transaction.size());
  const auto header = iree_xdna_transaction_decode_header(bytes.data());
  EXPECT_EQ(header.magic, IREE_XDNA_TRANSACTION_MAGIC);
  EXPECT_EQ(header.version, IREE_XDNA_TRANSACTION_VERSION);
  EXPECT_EQ(header.header_byte_length,
            IREE_XDNA_TRANSACTION_HEADER_RECORD_SIZE);
  EXPECT_EQ(header.target_generation, IREE_XDNA_TARGET_GENERATION_AIE2);
  EXPECT_EQ(header.device_profile_id, IREE_XDNA_ELF_PROFILE_AIE2);
  EXPECT_EQ(header.firmware_abi_id, IREE_XDNA_ELF_ABI_NPU1_TRANSACTION_0_1);
  EXPECT_EQ(header.transaction_generation, 3u);
  EXPECT_EQ(header.transaction_header_column_count, 5u);
  EXPECT_EQ(header.required_column_count, 4u);
  EXPECT_EQ(header.raw_column_count, 5u);
  EXPECT_EQ(header.usable_column_count, 4u);
  EXPECT_EQ(header.physical_column_origin, 1u);
  EXPECT_EQ(header.raw_column_mask, UINT64_C(0x1F));
  EXPECT_EQ(header.available_column_mask, UINT64_C(0xF));
  EXPECT_EQ(header.file_byte_length, bytes.size());
  EXPECT_EQ(
      std::memcmp(bytes.data() + 280, transaction.data(), transaction.size()),
      0);

  const auto target = MakePhoenixTarget(4);
  iree_xdna_transaction_image_t image = {};
  issue = {};
  IREE_ASSERT_OK(ParseProduct(bytes, target, &image, &issue));
  EXPECT_EQ(image.payload_length, transaction.size());
  EXPECT_EQ(std::memcmp(image.payload, transaction.data(), transaction.size()),
            0);
  const auto entry = iree_xdna_transaction_image_entry(&image, 0);
  const auto name = iree_xdna_transaction_image_entry_name(&image, &entry);
  EXPECT_TRUE(iree_string_view_equal(name, IREE_SV("main")));
  const auto command = iree_xdna_transaction_image_command(&image, 0);
  EXPECT_EQ(command.byte_length, 64u);
  const auto invocation = iree_xdna_transaction_image_invocation(&image, 0);
  EXPECT_EQ(invocation.command_count, 1u);
  EXPECT_EQ(invocation.next_invocation, 0u);
}

TEST(XdnaTransactionTest, AcceptsFourColumnHeaderAndRejectsColumnZeroTarget) {
  std::vector<uint8_t> transaction;
  BeginTransaction(transaction, /*column_count=*/4);
  AppendWrite32(transaction, PhoenixTileAddress(1, 1, 0x1000), 0x5a17c0de);
  AppendMaskPoll32(transaction, PhoenixTileAddress(1, 1, 0x1000), 0x5a17c0de,
                   0xffffffffu);
  AppendWrite32(transaction, PhoenixTileAddress(2, 2, 0x2000), 0xc0de1502);
  AppendMaskPoll32(transaction, PhoenixTileAddress(2, 2, 0x2000), 0xc0de1502,
                   0xffffffffu);
  FinishTransaction(transaction, 4);
  Product product = MakeSimpleProduct(transaction, /*required_columns=*/4,
                                      /*header_columns=*/4);
  const auto target = MakePhoenixTarget(4);
  std::vector<uint8_t> bytes;
  iree_xdna_transaction_issue_t issue = {};
  IREE_ASSERT_OK(SerializeProduct(product, &bytes, &issue));
  iree_xdna_transaction_image_t image = {};
  IREE_ASSERT_OK(ParseProduct(bytes, target, &image, &issue));
  EXPECT_EQ(image.header.transaction_header_column_count, 4u);

  // Column zero is raw ShimPL/not placeable and is rejected even though the
  // low-level firmware oracle can address it in a full-array context.
  transaction.clear();
  BeginTransaction(transaction, 5);
  AppendWrite32(transaction, PhoenixTileAddress(0, 1, 0x1000), 1);
  FinishTransaction(transaction, 1);
  Product column_zero = MakeSimpleProduct(transaction);
  ExpectParseIssue(column_zero, target,
                   IREE_XDNA_TRANSACTION_ISSUE_COMMAND_GEOMETRY,
                   StatusCode::kInvalidArgument);

  // Physical column 5 and row 6 are outside the usable 4x6 array.
  transaction.clear();
  BeginTransaction(transaction, 5);
  AppendWrite32(transaction, PhoenixTileAddress(5, 2, 0x2000), 1);
  FinishTransaction(transaction, 1);
  Product column_five = MakeSimpleProduct(transaction);
  ExpectParseIssue(column_five, target,
                   IREE_XDNA_TRANSACTION_ISSUE_COMMAND_GEOMETRY,
                   StatusCode::kInvalidArgument);
  transaction.clear();
  BeginTransaction(transaction, 5);
  AppendWrite32(transaction, PhoenixTileAddress(1, 6, 0x2000), 1);
  FinishTransaction(transaction, 1);
  Product row_six = MakeSimpleProduct(transaction);
  ExpectParseIssue(row_six, target,
                   IREE_XDNA_TRANSACTION_ISSUE_COMMAND_GEOMETRY,
                   StatusCode::kInvalidArgument);
}

TEST(XdnaTransactionTest, RejectsMismatchedTargetAndGeometry) {
  const auto target = MakePhoenixTarget(4);
  Product product =
      MakeSimpleProduct(MakeNoOpOracleTransaction(), /*required_columns=*/4);

  Product wrong_columns = product;
  wrong_columns.header.required_column_count = 2;
  ExpectParseIssue(wrong_columns, target, IREE_XDNA_TRANSACTION_ISSUE_GEOMETRY,
                   StatusCode::kFailedPrecondition);

  Product wrong_raw_columns = product;
  wrong_raw_columns.header.raw_column_count = 4;
  ExpectParseIssue(wrong_raw_columns, target,
                   IREE_XDNA_TRANSACTION_ISSUE_GEOMETRY,
                   StatusCode::kFailedPrecondition);

  Product wrong_origin = product;
  wrong_origin.header.physical_column_origin = 0;
  ExpectParseIssue(wrong_origin, target, IREE_XDNA_TRANSACTION_ISSUE_GEOMETRY,
                   StatusCode::kFailedPrecondition);

  Product wrong_mask = product;
  wrong_mask.header.available_column_mask = UINT64_C(0x1F);
  ExpectParseIssue(wrong_mask, target, IREE_XDNA_TRANSACTION_ISSUE_GEOMETRY,
                   StatusCode::kFailedPrecondition);

  Product wrong_bias = product;
  wrong_bias.header.dma_address_bias = 0;
  ExpectParseIssue(wrong_bias, target, IREE_XDNA_TRANSACTION_ISSUE_GEOMETRY,
                   StatusCode::kFailedPrecondition);

  Product wrong_generation = product;
  wrong_generation.header.transaction_generation = 4;
  ExpectParseIssue(wrong_generation, target,
                   IREE_XDNA_TRANSACTION_ISSUE_TRANSACTION_FORMAT,
                   StatusCode::kInvalidArgument);

  Product wrong_header_columns = product;
  wrong_header_columns.header.transaction_header_column_count = 6;
  ExpectParseIssue(wrong_header_columns, target,
                   IREE_XDNA_TRANSACTION_ISSUE_TRANSACTION_FORMAT,
                   StatusCode::kInvalidArgument);

  auto wrong_target = target;
  wrong_target.device_profile_id = IREE_XDNA_ELF_PROFILE_AIE4;
  std::vector<uint8_t> bytes;
  iree_xdna_transaction_issue_t issue = {};
  IREE_ASSERT_OK(SerializeProduct(product, &bytes, &issue));
  ExpectParseIssue(bytes, wrong_target,
                   IREE_XDNA_TRANSACTION_ISSUE_TARGET_IDENTITY,
                   StatusCode::kFailedPrecondition);

  auto wrong_target_columns = target;
  wrong_target_columns.column_count = 2;
  ExpectParseIssue(bytes, wrong_target_columns,
                   IREE_XDNA_TRANSACTION_ISSUE_GEOMETRY,
                   StatusCode::kFailedPrecondition);
}

TEST(XdnaTransactionTest, ValidatesStaticAndDynamicFixupsWith48BitBias) {
  constexpr uint32_t kColumn = 1;
  constexpr uint32_t kRow = 0;
  constexpr uint32_t kShimBdBase = 0x0001D000;
  constexpr uint32_t kFirstBlockOffset = 16;
  constexpr uint32_t kSecondBlockOffset = 64;
  constexpr uint32_t kFirstFieldOffset = kFirstBlockOffset + 16 + 4;
  constexpr uint32_t kSecondFieldOffset = kSecondBlockOffset + 16 + 4;

  const uint32_t first_words[8] = {
      16, 0x00000003u, 0x12340000u, 0, 2u << 30, 2u << 24, 0, 1u << 25};
  const uint32_t second_words[8] = {
      16, 0x00000000u, 0xABCD0000u, 0, 2u << 30, 2u << 24, 0, 1u << 25};
  std::vector<uint8_t> transaction;
  BeginTransaction(transaction, 5);
  AppendBlockWrite32(transaction, kColumn, kRow,
                     PhoenixTileAddress(kColumn, kRow, kShimBdBase),
                     first_words, 8);
  AppendBlockWrite32(transaction, kColumn, kRow,
                     PhoenixTileAddress(kColumn, kRow, kShimBdBase + 0x20),
                     second_words, 8);
  FinishTransaction(transaction, 2);
  ASSERT_EQ(transaction.size(), 112u);

  Product product = MakeSimpleProduct(transaction, /*required_columns=*/4);
  // Add a DMA allocation used by the static relocation.
  product.allocations.push_back({
      .domain = IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_DMA,
      .flags = IREE_XDNA_TRANSACTION_ALLOCATION_FLAG_IMMUTABLE,
      .byte_length = 512,
      .alignment = 256,
      .first_load = 1,
      .load_count = 1,
  });
  product.loads.push_back({
      .allocation_ordinal = 1,
      .destination_offset = 0,
      .source_offset = static_cast<uint32_t>(transaction.size()),
      .file_size = 512,
      .memory_size = 512,
      .alignment = 4,
  });
  product.payload.resize(transaction.size() + 512, 0);
  std::memcpy(product.payload.data(), transaction.data(), transaction.size());
  product.allocation_uses = {0, 1};
  product.entries[0].allocation_use_count = 2;
  product.entries[0].binding_count = 1;
  product.entries[0].static_relocation_count = 1;
  product.entries[0].first_dynamic_relocation = 1;
  product.entries[0].dynamic_relocation_count = 1;
  product.bindings.push_back({
      .kind = IREE_XDNA_TRANSACTION_BINDING_KIND_BUFFER,
      .address_space = IREE_XDNA_TRANSACTION_BINDING_ADDRESS_SPACE_GLOBAL,
      .access = IREE_XDNA_TRANSACTION_BINDING_ACCESS_READ,
      .usage = IREE_XDNA_TRANSACTION_BINDING_USAGE_DEVICE_VISIBLE,
      .minimum_byte_length = 256,
      .minimum_alignment = 256,
      .minimum_byte_offset = 0,
      .maximum_byte_offset = UINT64_MAX,
  });
  product.relocations.push_back({
      .destination_use = 0,
      .source_ordinal = 1,
      .byte_offset = kFirstFieldOffset,
      .kind = IREE_XDNA_TRANSACTION_RELOCATION_KIND_DMA_ADDRESS_48,
      .addend = 128,
      .minimum_value = IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIAS,
      .maximum_value = IREE_XDNA_TRANSACTION_DMA_ADDRESS_MAXIMUM,
      .alignment = 4,
  });
  product.relocations.push_back({
      .destination_use = 0,
      .source_ordinal = 0,
      .byte_offset = kSecondFieldOffset,
      .kind = IREE_XDNA_TRANSACTION_RELOCATION_KIND_DMA_ADDRESS_48,
      .addend = 64,
      .minimum_value = IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIAS,
      .maximum_value = IREE_XDNA_TRANSACTION_DMA_ADDRESS_MAXIMUM,
      .alignment = 4,
  });

  std::vector<uint8_t> bytes;
  iree_xdna_transaction_issue_t issue = {};
  IREE_ASSERT_OK(SerializeProduct(product, &bytes, &issue));
  const auto target = MakePhoenixTarget(4);
  iree_xdna_transaction_image_t image = {};
  IREE_ASSERT_OK(ParseProduct(bytes, target, &image, &issue));
  ASSERT_EQ(image.header.relocation_count, 2u);
  const auto static_relocation =
      iree_xdna_transaction_image_relocation(&image, 0);
  const auto dynamic_relocation =
      iree_xdna_transaction_image_relocation(&image, 1);
  EXPECT_EQ(static_relocation.kind,
            IREE_XDNA_TRANSACTION_RELOCATION_KIND_DMA_ADDRESS_48);
  EXPECT_EQ(dynamic_relocation.kind,
            IREE_XDNA_TRANSACTION_RELOCATION_KIND_DMA_ADDRESS_48);

  const uint64_t static_source = UINT64_C(0x0000800012345000);
  const uint64_t dynamic_source = UINT64_C(0x00008000AABBCC00);
  EXPECT_GE(static_source, kPhoenixDmaBias);
  EXPECT_GE(dynamic_source, kPhoenixDmaBias);
  EXPECT_LT(static_source, UINT64_C(1) << 48);
  EXPECT_LT(dynamic_source, UINT64_C(1) << 48);
  uint64_t static_address = 0;
  uint64_t dynamic_address = 0;
  IREE_ASSERT_OK(iree_xdna_transaction_resolve_relocation_address(
      &static_relocation, static_source, &static_address));
  IREE_ASSERT_OK(iree_xdna_transaction_resolve_relocation_address(
      &dynamic_relocation, dynamic_source, &dynamic_address));
  EXPECT_EQ(static_address, static_source + 128);
  EXPECT_EQ(dynamic_address, dynamic_source + 64);

  std::vector<uint8_t> loaded(image.payload,
                              image.payload + image.payload_length);
  iree_xdna_transaction_patch_dma_address_48(loaded.data() + kFirstFieldOffset,
                                             static_address);
  iree_xdna_transaction_patch_dma_address_48(loaded.data() + kSecondFieldOffset,
                                             dynamic_address);
  EXPECT_EQ(iree_unaligned_load_le_u32(loaded.data() + kFirstFieldOffset),
            (0x00000003u & 3u) | (uint32_t)static_address);
  EXPECT_EQ(iree_unaligned_load_le_u32(loaded.data() + kFirstFieldOffset + 4),
            (0x12340000u & 0xFFFF0000u) |
                (uint32_t)((static_address >> 32) & 0xFFFFu));
  EXPECT_EQ(iree_unaligned_load_le_u32(loaded.data() + kSecondFieldOffset),
            (0x00000000u & 3u) | (uint32_t)dynamic_address);
  EXPECT_EQ(iree_unaligned_load_le_u32(loaded.data() + kSecondFieldOffset + 4),
            (0xABCD0000u & 0xFFFF0000u) |
                (uint32_t)((dynamic_address >> 32) & 0xFFFFu));

  // Negative relocation cases.
  Product below_bias = product;
  below_bias.relocations[0].minimum_value =
      IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIAS - 1u;
  ExpectParseIssue(below_bias, target,
                   IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_FIELDS,
                   StatusCode::kInvalidArgument);

  Product above_48_bits = product;
  above_48_bits.relocations[0].maximum_value =
      IREE_XDNA_TRANSACTION_DMA_ADDRESS_MAXIMUM + 1u;
  ExpectParseIssue(above_48_bits, target,
                   IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_FIELDS,
                   StatusCode::kInvalidArgument);

  Product bad_alignment = product;
  bad_alignment.relocations[0].alignment = 3;
  ExpectParseIssue(bad_alignment, target,
                   IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_FIELDS,
                   StatusCode::kInvalidArgument);

  Product bad_field_offset = product;
  bad_field_offset.relocations[0].byte_offset = kFirstFieldOffset + 1;
  ExpectParseIssue(bad_field_offset, target,
                   IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_FIELDS,
                   StatusCode::kInvalidArgument);

  Product non_dma_static_source = product;
  non_dma_static_source.relocations[0].source_ordinal = 0;
  ExpectParseIssue(non_dma_static_source, target,
                   IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_SOURCE,
                   StatusCode::kInvalidArgument);

  Product unused_dynamic_source = product;
  unused_dynamic_source.bindings[0] = {};
  ExpectParseIssue(unused_dynamic_source, target,
                   IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_SOURCE,
                   StatusCode::kInvalidArgument);

  Product immutable_dynamic_destination = product;
  immutable_dynamic_destination.allocations[0].flags =
      IREE_XDNA_TRANSACTION_ALLOCATION_FLAG_IMMUTABLE;
  ExpectParseIssue(immutable_dynamic_destination, target,
                   IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_TARGET,
                   StatusCode::kInvalidArgument);

  Product outside_storage = product;
  outside_storage.relocations[0].byte_offset =
      static_cast<uint32_t>(transaction.size());
  ExpectParseIssue(outside_storage, target,
                   IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_TARGET,
                   StatusCode::kInvalidArgument);

  Product overlapping = product;
  overlapping.relocations[1].byte_offset = kFirstFieldOffset;
  ExpectParseIssue(overlapping, target,
                   IREE_XDNA_TRANSACTION_ISSUE_RELOCATION_ORDER,
                   StatusCode::kInvalidArgument);

  uint64_t resolved = 0;
  EXPECT_THAT(Status(iree_xdna_transaction_resolve_relocation_address(
                  &static_relocation, kPhoenixDmaBias - 200u, &resolved)),
              StatusIs(StatusCode::kOutOfRange));
  EXPECT_THAT(Status(iree_xdna_transaction_resolve_relocation_address(
                  &static_relocation, UINT64_MAX - 8u, &resolved)),
              StatusIs(StatusCode::kOutOfRange));
  auto misaligned = static_relocation;
  misaligned.addend = 129;
  EXPECT_THAT(Status(iree_xdna_transaction_resolve_relocation_address(
                  &misaligned, static_source, &resolved)),
              StatusIs(StatusCode::kOutOfRange));
}

TEST(XdnaTransactionTest, ValidatesPhoenixDmaLoopbackOracleFixture) {
  constexpr uint32_t kColumn = 1;
  constexpr uint32_t kOrigin = kColumn << kPhoenixColumnShift;
  constexpr uint32_t kDataBytes = 64;
  const uint64_t static_source = UINT64_C(0x0000800012345000);
  const uint64_t destination_dma = static_source + 128;
  const uint64_t source_dma = static_source + 256;
  const uint32_t bd0[8] = {
      kDataBytes / 4,
      static_cast<uint32_t>(destination_dma),
      static_cast<uint32_t>(destination_dma >> 32) & 0xFFFFu,
      0,
      2u << 30,
      2u << 24,
      0,
      1u << 25,
  };
  const uint32_t bd1[8] = {
      kDataBytes / 4,
      static_cast<uint32_t>(source_dma),
      static_cast<uint32_t>(source_dma >> 32) & 0xFFFFu,
      0,
      2u << 30,
      2u << 24,
      0,
      1u << 25,
  };
  std::vector<uint8_t> transaction;
  BeginTransaction(transaction, 5);
  AppendMaskWrite32(transaction, kOrigin + 0x0001F000, 0x00000400, 0x00000C00);
  AppendMaskWrite32(transaction, kOrigin + 0x0001F004, 0x00000010, 0x00000030);
  AppendWrite32(transaction, kOrigin + 0x0003F114, 0x80000000u);
  AppendWrite32(transaction, kOrigin + 0x0003F010, 0x80000005u);
  const uint32_t first_block_offset = static_cast<uint32_t>(transaction.size());
  AppendBlockWrite32(transaction, kColumn, 0, kOrigin + 0x0001D000, bd0, 8);
  const uint32_t second_block_offset =
      static_cast<uint32_t>(transaction.size());
  AppendBlockWrite32(transaction, kColumn, 0, kOrigin + 0x0001D020, bd1, 8);
  AppendWrite32(transaction, kOrigin + 0x0001D204, 0);
  AppendWrite32(transaction, kOrigin + 0x0001D214, 1);
  AppendMaskPoll32(transaction, kOrigin + 0x0001D220, 0, 0x0078003Cu);
  AppendMaskPoll32(transaction, kOrigin + 0x0001D228, 0, 0x0078003Cu);
  FinishTransaction(transaction, 10);
  ASSERT_EQ(transaction.size(), 336u);

  Product product = MakeSimpleProduct(transaction, /*required_columns=*/4);
  product.allocations.push_back({
      .domain = IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_DMA,
      .flags = IREE_XDNA_TRANSACTION_ALLOCATION_FLAG_IMMUTABLE,
      .byte_length = 512,
      .alignment = 256,
      .first_load = 1,
      .load_count = 1,
  });
  product.loads.push_back({
      .allocation_ordinal = 1,
      .destination_offset = 0,
      .source_offset = static_cast<uint32_t>(transaction.size()),
      .file_size = 512,
      .memory_size = 512,
      .alignment = 4,
  });
  product.payload.resize(transaction.size() + 512, 0);
  std::memcpy(product.payload.data(), transaction.data(), transaction.size());
  product.allocation_uses = {0, 1};
  product.entries[0].allocation_use_count = 2;
  product.entries[0].static_relocation_count = 2;
  product.entries[0].first_dynamic_relocation = 2;
  product.entries[0].dynamic_relocation_count = 0;
  const uint32_t field_offsets[] = {
      first_block_offset + 16 + 4,
      second_block_offset + 16 + 4,
  };
  const int64_t addends[] = {128, 256};
  for (int i = 0; i < 2; ++i) {
    product.relocations.push_back({
        .destination_use = 0,
        .source_ordinal = 1,
        .byte_offset = field_offsets[i],
        .kind = IREE_XDNA_TRANSACTION_RELOCATION_KIND_DMA_ADDRESS_48,
        .addend = addends[i],
        .minimum_value = IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIAS,
        .maximum_value = IREE_XDNA_TRANSACTION_DMA_ADDRESS_MAXIMUM,
        .alignment = 4,
    });
  }

  std::vector<uint8_t> bytes;
  iree_xdna_transaction_issue_t issue = {};
  IREE_ASSERT_OK(SerializeProduct(product, &bytes, &issue));
  const auto target = MakePhoenixTarget(4);
  iree_xdna_transaction_image_t image = {};
  IREE_ASSERT_OK(ParseProduct(bytes, target, &image, &issue));
  ASSERT_EQ(image.header.command_count, 1u);
  ASSERT_EQ(image.header.relocation_count, 2u);
  const auto command = iree_xdna_transaction_image_command(&image, 0);
  EXPECT_EQ(command.byte_length, 336u);
  const auto invocation = iree_xdna_transaction_image_invocation(&image, 0);
  EXPECT_EQ(invocation.command_count, 1u);
  const uint32_t total_length = iree_unaligned_load_le_u32(image.payload + 12);
  EXPECT_EQ(total_length, 336u);
  const uint32_t operation_count =
      iree_unaligned_load_le_u32(image.payload + 8);
  EXPECT_EQ(operation_count, 10u);
}

TEST(XdnaTransactionTest, AcceptsTransactionPayloadLargerThan4KiB) {
  std::vector<uint8_t> transaction;
  BeginTransaction(transaction, 5);
  constexpr uint32_t kNoOpCount = 1100;
  AppendNoOps(transaction, kNoOpCount);
  FinishTransaction(transaction, kNoOpCount);
  ASSERT_GT(transaction.size(),
            IREE_XDNA_TRANSACTION_CHAIN_ENVELOPE_BYTE_CAPACITY);
  Product product = MakeSimpleProduct(transaction);
  const auto target = MakePhoenixTarget(4);
  std::vector<uint8_t> bytes;
  iree_xdna_transaction_issue_t issue = {};
  IREE_ASSERT_OK(SerializeProduct(product, &bytes, &issue));
  iree_xdna_transaction_image_t image = {};
  IREE_ASSERT_OK(ParseProduct(bytes, target, &image, &issue));
  EXPECT_EQ(image.payload_length, transaction.size());
  const auto command = iree_xdna_transaction_image_command(&image, 0);
  EXPECT_EQ(command.byte_length, transaction.size());
}

Product MakeChainProduct(uint32_t command_count) {
  std::vector<uint8_t> transaction;
  BeginTransaction(transaction, 5);
  AppendNoOps(transaction, 1);
  FinishTransaction(transaction, 1);

  Product product;
  iree_xdna_transaction_header_initialize_phoenix(4, 5, &product.header);
  const uint32_t stride = IREE_XDNA_TRANSACTION_INSTRUCTION_ALIGNMENT;
  const uint64_t allocation_length =
      (uint64_t)(command_count - 1u) * stride + transaction.size();
  product.allocations.push_back({
      .domain = IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_COMMAND,
      .flags = 0,
      .byte_length = allocation_length,
      .alignment = stride,
      .first_load = 0,
      .load_count = command_count,
  });
  product.allocation_uses.push_back(0);
  product.payload.reserve(command_count * transaction.size());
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
  return product;
}

TEST(XdnaTransactionTest, EnforcesDriverChainLimitsAndEnvelope) {
  EXPECT_EQ(iree_xdna_transaction_chain_envelope_byte_length(32), 3584u);
  EXPECT_LE(iree_xdna_transaction_chain_envelope_byte_length(32),
            IREE_XDNA_TRANSACTION_CHAIN_ENVELOPE_BYTE_CAPACITY);
  EXPECT_EQ(iree_xdna_transaction_chain_envelope_byte_length(33), 3696u);
  EXPECT_LE(iree_xdna_transaction_chain_envelope_byte_length(36),
            IREE_XDNA_TRANSACTION_CHAIN_ENVELOPE_BYTE_CAPACITY);
  EXPECT_GT(iree_xdna_transaction_chain_envelope_byte_length(37),
            IREE_XDNA_TRANSACTION_CHAIN_ENVELOPE_BYTE_CAPACITY);

  const auto target = MakePhoenixTarget(4);
  Product product_32 = MakeChainProduct(32);
  std::vector<uint8_t> bytes;
  iree_xdna_transaction_issue_t issue = {};
  IREE_ASSERT_OK(SerializeProduct(product_32, &bytes, &issue));
  iree_xdna_transaction_image_t image = {};
  IREE_ASSERT_OK(ParseProduct(bytes, target, &image, &issue));
  ASSERT_EQ(image.header.command_count, 32u);
  const auto invocation = iree_xdna_transaction_image_invocation(&image, 0);
  EXPECT_EQ(invocation.command_count, 32u);

  Product product_33 = MakeChainProduct(33);
  ExpectParseIssue(product_33, target,
                   IREE_XDNA_TRANSACTION_ISSUE_INVOCATION_CHAIN_COMMANDS,
                   StatusCode::kOutOfRange);
}

Product MakeTwoInvocationProduct() {
  std::vector<uint8_t> transaction;
  BeginTransaction(transaction, 5);
  AppendNoOps(transaction, 1);
  FinishTransaction(transaction, 1);

  Product product;
  iree_xdna_transaction_header_initialize_phoenix(4, 5, &product.header);
  const uint32_t stride = IREE_XDNA_TRANSACTION_INSTRUCTION_ALIGNMENT;
  const uint64_t allocation_length = stride + transaction.size();
  product.allocations.push_back({
      .domain = IREE_XDNA_TRANSACTION_ALLOCATION_DOMAIN_COMMAND,
      .flags = 0,
      .byte_length = allocation_length,
      .alignment = stride,
      .first_load = 0,
      .load_count = 2,
  });
  product.allocation_uses.push_back(0);
  product.payload = transaction;
  product.payload.insert(product.payload.end(), transaction.begin(),
                         transaction.end());
  product.loads.push_back({
      .allocation_ordinal = 0,
      .destination_offset = 0,
      .source_offset = 0,
      .file_size = static_cast<uint32_t>(transaction.size()),
      .memory_size = static_cast<uint32_t>(transaction.size()),
      .alignment = 4,
  });
  product.loads.push_back({
      .allocation_ordinal = 0,
      .destination_offset = stride,
      .source_offset = static_cast<uint32_t>(transaction.size()),
      .file_size = static_cast<uint32_t>(transaction.size()),
      .memory_size = static_cast<uint32_t>(transaction.size()),
      .alignment = 4,
  });
  for (uint32_t i = 0; i < 2; ++i) {
    product.commands.push_back({
        .allocation_use = 0,
        .byte_offset = i * stride,
        .byte_length = static_cast<uint32_t>(transaction.size()),
        .flags = 0,
    });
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
      .command_count = 2,
      .first_invocation = 0,
      .invocation_count = 2,
  });
  product.invocations.push_back({
      .first_command = 0,
      .command_count = 1,
      .next_invocation = 1,
      .flags = 0,
  });
  product.invocations.push_back({
      .first_command = 1,
      .command_count = 1,
      .next_invocation = 1,
      .flags = 0,
  });
  return product;
}

TEST(XdnaTransactionTest, ValidatesInvocationLifecycleAndPartitioning) {
  const auto target = MakePhoenixTarget(4);
  Product product = MakeTwoInvocationProduct();
  std::vector<uint8_t> bytes;
  iree_xdna_transaction_issue_t issue = {};
  IREE_ASSERT_OK(SerializeProduct(product, &bytes, &issue));
  iree_xdna_transaction_image_t image = {};
  IREE_ASSERT_OK(ParseProduct(bytes, target, &image, &issue));
  const auto invocation0 = iree_xdna_transaction_image_invocation(&image, 0);
  const auto invocation1 = iree_xdna_transaction_image_invocation(&image, 1);
  EXPECT_EQ(invocation0.next_invocation, 1u);
  EXPECT_EQ(invocation1.next_invocation, 1u);

  Product out_of_range = product;
  out_of_range.invocations[1].next_invocation = 2;
  ExpectParseIssue(out_of_range, target,
                   IREE_XDNA_TRANSACTION_ISSUE_INVOCATION_LIFECYCLE,
                   StatusCode::kInvalidArgument);

  Product unreachable = product;
  unreachable.invocations[0].next_invocation = 0;
  ExpectParseIssue(unreachable, target,
                   IREE_XDNA_TRANSACTION_ISSUE_INVOCATION_LIFECYCLE,
                   StatusCode::kInvalidArgument);

  Product backward = product;
  backward.invocations[1].next_invocation = 0;
  ExpectParseIssue(backward, target,
                   IREE_XDNA_TRANSACTION_ISSUE_INVOCATION_LIFECYCLE,
                   StatusCode::kInvalidArgument);

  Product bad_partition = product;
  bad_partition.invocations[0].first_command = 1;
  ExpectParseIssue(bad_partition, target,
                   IREE_XDNA_TRANSACTION_ISSUE_INVOCATION_RANGES,
                   StatusCode::kInvalidArgument);

  Product zero_commands = product;
  zero_commands.invocations[0].command_count = 0;
  ExpectParseIssue(zero_commands, target,
                   IREE_XDNA_TRANSACTION_ISSUE_INVOCATION_RANGES,
                   StatusCode::kInvalidArgument);

  Product nonzero_flags = product;
  nonzero_flags.invocations[0].flags = 1;
  ExpectParseIssue(nonzero_flags, target,
                   IREE_XDNA_TRANSACTION_ISSUE_INVOCATION_RANGES,
                   StatusCode::kInvalidArgument);
}

TEST(XdnaTransactionTest, ValidatesAdditionalSupportedOperations) {
  // Mask-write records are accepted in both the 28-byte canonical form and
  // the 32-byte padded form used by the Phoenix CTS oracle. A valid TCT sync
  // operation is also accepted.
  std::vector<uint8_t> transaction;
  BeginTransaction(transaction, 5);
  {
    const size_t offset = transaction.size();
    transaction.resize(offset + 28, 0);
    transaction[offset] = 3;
    WriteU32(transaction, offset + 8, PhoenixTileAddress(1, 1, 0x1000));
    WriteU32(transaction, offset + 16, 1);
    WriteU32(transaction, offset + 20, 0xff);
    WriteU32(transaction, offset + 24, 28);
  }
  AppendSync(transaction, /*direction=*/0, /*column=*/1, /*row=*/1,
             /*column_count=*/2, /*row_count=*/1, /*channel=*/0);
  FinishTransaction(transaction, 2);
  Product product = MakeSimpleProduct(transaction);
  const auto target = MakePhoenixTarget(4);
  std::vector<uint8_t> bytes;
  iree_xdna_transaction_issue_t issue = {};
  IREE_ASSERT_OK(SerializeProduct(product, &bytes, &issue));
  iree_xdna_transaction_image_t image = {};
  IREE_ASSERT_OK(ParseProduct(bytes, target, &image, &issue));

  // Invalid TCT geometry and unsupported operations are rejected.
  transaction.clear();
  BeginTransaction(transaction, 5);
  AppendSync(transaction, 0, /*column=*/0, /*row=*/1, 1, 1, 0);
  FinishTransaction(transaction, 1);
  Product column_zero_sync = MakeSimpleProduct(transaction);
  ExpectParseIssue(column_zero_sync, target,
                   IREE_XDNA_TRANSACTION_ISSUE_COMMAND_GEOMETRY,
                   StatusCode::kInvalidArgument);

  for (const uint8_t opcode : {uint8_t{6}, uint8_t{8}, uint8_t{129}}) {
    transaction.clear();
    BeginTransaction(transaction, 5);
    const size_t offset = transaction.size();
    transaction.resize(offset + 16, 0);
    transaction[offset] = opcode;
    WriteU32(transaction, offset + 4, 16);
    FinishTransaction(transaction, 1);
    Product unsupported = MakeSimpleProduct(transaction);
    ExpectParseIssue(unsupported, target,
                     IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
                     StatusCode::kInvalidArgument);
  }

  transaction.clear();
  BeginTransaction(transaction, 5);
  AppendBlockWrite32(transaction, /*column=*/0, /*row=*/0,
                     PhoenixTileAddress(0, 0, 0x1D000),
                     std::array<uint32_t, 8>{}.data(), 8);
  FinishTransaction(transaction, 1);
  Product block_column_zero = MakeSimpleProduct(transaction);
  ExpectParseIssue(block_column_zero, target,
                   IREE_XDNA_TRANSACTION_ISSUE_COMMAND_GEOMETRY,
                   StatusCode::kInvalidArgument);
}

TEST(XdnaTransactionTest, RejectsMalformedImagesAndTables) {
  const auto target = MakePhoenixTarget(4);
  Product product = MakeSimpleProduct(MakeNoOpOracleTransaction());
  std::vector<uint8_t> bytes;
  iree_xdna_transaction_issue_t issue = {};
  IREE_ASSERT_OK(SerializeProduct(product, &bytes, &issue));

  ExpectParseIssue(std::vector<uint8_t>(bytes.begin(), bytes.begin() + 127),
                   target, IREE_XDNA_TRANSACTION_ISSUE_HEADER_SIZE,
                   StatusCode::kInvalidArgument);

  auto bad_magic = bytes;
  bad_magic[0] ^= 0xFF;
  ExpectParseIssue(bad_magic, target, IREE_XDNA_TRANSACTION_ISSUE_HEADER_MAGIC,
                   StatusCode::kInvalidArgument);

  auto bad_version = bytes;
  bad_version[4] = 2;
  ExpectParseIssue(bad_version, target,
                   IREE_XDNA_TRANSACTION_ISSUE_HEADER_VERSION,
                   StatusCode::kInvalidArgument);

  auto bad_header_size = bytes;
  bad_header_size[6] = 64;
  ExpectParseIssue(bad_header_size, target,
                   IREE_XDNA_TRANSACTION_ISSUE_HEADER_SIZE,
                   StatusCode::kInvalidArgument);

  auto bad_file_length = bytes;
  bad_file_length.push_back(0);
  ExpectParseIssue(bad_file_length, target,
                   IREE_XDNA_TRANSACTION_ISSUE_FILE_LENGTH,
                   StatusCode::kInvalidArgument);

  // Nonzero table padding is rejected.
  Product padded = product;
  padded.names = {'a', 'b', 'c'};
  padded.entries[0].name_length = 3;
  std::vector<uint8_t> padded_bytes;
  IREE_ASSERT_OK(SerializeProduct(padded, &padded_bytes, &issue));
  // The payload begins after one zero alignment byte. Corrupt that byte.
  const size_t payload_offset = padded_bytes.size() - padded.payload.size();
  ASSERT_EQ(payload_offset % 4, 0u);
  padded_bytes[payload_offset - 1] = 1;
  ExpectParseIssue(padded_bytes, target,
                   IREE_XDNA_TRANSACTION_ISSUE_TABLE_LAYOUT,
                   StatusCode::kInvalidArgument);

  // Invalid allocation domain/flags/alignment and unowned load rows.
  Product bad_domain = product;
  bad_domain.allocations[0].domain = 9;
  ExpectParseIssue(bad_domain, target,
                   IREE_XDNA_TRANSACTION_ISSUE_ALLOCATION_DOMAIN,
                   StatusCode::kInvalidArgument);

  Product bad_flags = product;
  bad_flags.allocations[0].flags =
      IREE_XDNA_TRANSACTION_ALLOCATION_FLAG_IMMUTABLE |
      IREE_XDNA_TRANSACTION_ALLOCATION_FLAG_DEVICE_WRITE;
  ExpectParseIssue(bad_flags, target,
                   IREE_XDNA_TRANSACTION_ISSUE_ALLOCATION_FLAGS,
                   StatusCode::kInvalidArgument);

  Product bad_alignment = product;
  bad_alignment.allocations[0].alignment = 4;
  ExpectParseIssue(bad_alignment, target,
                   IREE_XDNA_TRANSACTION_ISSUE_ALLOCATION_ALIGNMENT,
                   StatusCode::kInvalidArgument);

  Product bad_load = product;
  bad_load.loads[0].source_offset = 1000;
  ExpectParseIssue(bad_load, target, IREE_XDNA_TRANSACTION_ISSUE_LOAD_RANGE,
                   StatusCode::kInvalidArgument);

  Product bad_name = product;
  bad_name.entries[0].name_length = 0;
  ExpectParseIssue(bad_name, target, IREE_XDNA_TRANSACTION_ISSUE_ENTRY_NAME,
                   StatusCode::kInvalidArgument);

  Product bad_binding = product;
  bad_binding.entries[0].binding_count = 1;
  bad_binding.bindings.push_back({
      .kind = IREE_XDNA_TRANSACTION_BINDING_KIND_BUFFER,
      .address_space = IREE_XDNA_TRANSACTION_BINDING_ADDRESS_SPACE_GLOBAL,
      .access = 0,
      .usage = IREE_XDNA_TRANSACTION_BINDING_USAGE_DEVICE_VISIBLE,
      .minimum_byte_length = 0,
      .minimum_alignment = 4,
      .minimum_byte_offset = 0,
      .maximum_byte_offset = 0,
  });
  ExpectParseIssue(bad_binding, target,
                   IREE_XDNA_TRANSACTION_ISSUE_BINDING_FIELDS,
                   StatusCode::kInvalidArgument);

  Product bad_entry_ranges = product;
  bad_entry_ranges.entries[0].command_count = 2;
  bad_entry_ranges.commands.push_back(bad_entry_ranges.commands[0]);
  // Invocation still covers one command, leaving the second unowned.
  ExpectParseIssue(bad_entry_ranges, target,
                   IREE_XDNA_TRANSACTION_ISSUE_INVOCATION_RANGES,
                   StatusCode::kInvalidArgument);

  // Transaction header/operation negative cases.
  auto transaction = MakeNoOpOracleTransaction();
  transaction[8] = 13;  // Operation count mismatch.
  ExpectParseIssue(MakeSimpleProduct(transaction), target,
                   IREE_XDNA_TRANSACTION_ISSUE_COMMAND_TRANSACTION_HEADER,
                   StatusCode::kInvalidArgument);

  transaction = MakeNoOpOracleTransaction();
  WriteU32(transaction, 12, 60);  // Total length mismatch.
  ExpectParseIssue(MakeSimpleProduct(transaction), target,
                   IREE_XDNA_TRANSACTION_ISSUE_COMMAND_TRANSACTION_HEADER,
                   StatusCode::kInvalidArgument);

  transaction = MakeNoOpOracleTransaction();
  transaction[16 + 1] = 1;  // NOOP reserved byte.
  ExpectParseIssue(MakeSimpleProduct(transaction), target,
                   IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
                   StatusCode::kInvalidArgument);

  transaction.clear();
  BeginTransaction(transaction, 5);
  AppendWrite32(transaction, PhoenixTileAddress(1, 1, 0x1000), 1);
  WriteU32(transaction, 16 + 20, 28);  // WRITE record size must be 24.
  FinishTransaction(transaction, 1);
  ExpectParseIssue(MakeSimpleProduct(transaction), target,
                   IREE_XDNA_TRANSACTION_ISSUE_COMMAND_OPERATION,
                   StatusCode::kInvalidArgument);

  // A command range that is not covered by its load is rejected.
  Product uninitialized = product;
  uninitialized.loads[0].file_size = 16;
  uninitialized.loads[0].memory_size = 16;
  ExpectParseIssue(uninitialized, target,
                   IREE_XDNA_TRANSACTION_ISSUE_COMMAND_ALIGNMENT,
                   StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace iree
