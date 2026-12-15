// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/cmd/lower/program_writer.h"

#include <cstring>
#include <utility>

#include "iree/base/alignment.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/command/format.h"
#include "loom/runtime/command/program.h"

namespace loom {
namespace {

TEST(CmdProgramWriterTest, OwnsInputTablesAndPayloads) {
  loom_cmd_program_launch_binding_t bindings[] = {
      {LOOM_CMD_PROGRAM_BUFFER_ROLE_REBINDABLE, 0},
      {LOOM_CMD_PROGRAM_BUFFER_ROLE_FIXED, 0},
  };
  loom_cmd_program_buffer_ref_t buffer_refs[] = {
      {LOOM_CMD_PROGRAM_BUFFER_ROLE_FIXED, 0, 32, 16},
      {LOOM_CMD_PROGRAM_BUFFER_ROLE_REBINDABLE, 0, 8, 16},
  };
  loom_cmd_program_entry_schema_t schemas[] = {{0, 0, 2, 16}};
  uint8_t schema_kinds[] = {LOOM_CMD_PROGRAM_ARGUMENT_KIND_INDEX,
                            LOOM_CMD_PROGRAM_ARGUMENT_KIND_OFFSET};
  uint8_t arguments[16];
  iree_unaligned_store_le_u64(arguments, UINT64_MAX - 6);
  iree_unaligned_store_le_u64(arguments + 8, UINT64_C(0x100000040));
  loom_cmd_program_command_t commands[2] = {};
  commands[0].kind = LOOM_CMD_PROGRAM_COMMAND_KIND_COPY;
  commands[0].payload.copy.source_buffer_ref = 0;
  commands[0].payload.copy.target_buffer_ref = 1;
  commands[1].kind = LOOM_CMD_PROGRAM_COMMAND_KIND_DISPATCH_DIRECT_BARRIER;
  commands[1].payload.dispatch_direct.workgroup_count_x = 7;
  commands[1].payload.dispatch_direct.workgroup_count_y = 3;
  commands[1].payload.dispatch_direct.workgroup_count_z = 1;
  char key[] = "weights";
  loom_cmd_program_parameter_root_t roots[] = {{0, 48, 16}};
  loom_cmd_program_parameter_t parameters[] = {
      {iree_make_string_view(key, sizeof(key) - 1), 0, 32, 16, 16},
  };
  loom_cmd_program_tables_t tables = {};
  tables.requirements.fixed_buffer_count = 1;
  tables.requirements.rebindable_binding_count = 1;
  tables.requirements.executable_count = 1;
  tables.requirements.entry_count = 1;
  tables.requirements.transient.binding_index = UINT32_MAX;
  tables.requirements.launch_counts.binding_index = UINT32_MAX;
  tables.launch_bindings = bindings;
  tables.launch_binding_count = IREE_ARRAYSIZE(bindings);
  tables.buffer_refs = buffer_refs;
  tables.buffer_ref_count = IREE_ARRAYSIZE(buffer_refs);
  tables.entry_schemas = schemas;
  tables.entry_schema_count = IREE_ARRAYSIZE(schemas);
  tables.entry_schema_kinds = schema_kinds;
  tables.entry_schema_kind_count = IREE_ARRAYSIZE(schema_kinds);
  tables.argument_data = arguments;
  tables.argument_data_length = sizeof(arguments);
  tables.commands = commands;
  tables.command_count = IREE_ARRAYSIZE(commands);
  tables.parameter_roots = roots;
  tables.parameter_root_count = IREE_ARRAYSIZE(roots);
  tables.parameters = parameters;
  tables.parameter_count = IREE_ARRAYSIZE(parameters);
  tables.parameter_key_length = sizeof(key) - 1;

  iree_byte_span_t data = iree_byte_span_empty();
  IREE_ASSERT_OK(
      loom_cmd_program_write(&tables, iree_allocator_system(), &data));
  std::memset(bindings, 0, sizeof(bindings));
  std::memset(buffer_refs, 0, sizeof(buffer_refs));
  std::memset(schemas, 0, sizeof(schemas));
  std::memset(schema_kinds, 0, sizeof(schema_kinds));
  std::memset(arguments, 0, sizeof(arguments));
  std::memset(commands, 0, sizeof(commands));
  std::memset(roots, 0, sizeof(roots));
  std::memset(parameters, 0, sizeof(parameters));
  std::memset(key, 0, sizeof(key));
  std::memset(&tables, 0, sizeof(tables));

  // Programs without issue arguments keep the version 2 header.
  EXPECT_EQ(iree_unaligned_load_le_u16(data.data +
                                       LOOM_CMD_PROGRAM_HEADER_VERSION_OFFSET),
            LOOM_CMD_PROGRAM_FORMAT_VERSION);
  EXPECT_EQ(iree_unaligned_load_le_u16(data.data +
                                       LOOM_CMD_PROGRAM_HEADER_SIZE_OFFSET),
            LOOM_CMD_PROGRAM_HEADER_SIZE);
  loom_cmd_program_t program = {};
  IREE_ASSERT_OK(loom_cmd_program_parse(
      iree_make_const_byte_span(data.data, data.data_length), &program));
  EXPECT_EQ(program.issue_arguments.count, 0u);
  EXPECT_EQ(program.requirements.transient.binding_index, UINT32_MAX);
  EXPECT_EQ(program.requirements.launch_counts.binding_index, UINT32_MAX);
  EXPECT_EQ(loom_cmd_program_launch_binding_at(&program, 0).role,
            LOOM_CMD_PROGRAM_BUFFER_ROLE_REBINDABLE);
  EXPECT_EQ(loom_cmd_program_launch_binding_at(&program, 1).role,
            LOOM_CMD_PROGRAM_BUFFER_ROLE_FIXED);
  const auto source = loom_cmd_program_buffer_ref_at(&program, 0);
  EXPECT_EQ(source.byte_offset, 32u);
  EXPECT_EQ(source.byte_length, 16u);
  const auto parameter = loom_cmd_program_parameter_at(&program, 0);
  EXPECT_TRUE(iree_string_view_equal(parameter.key, IREE_SV("weights")));
  EXPECT_EQ(parameter.byte_offset, 32u);
  EXPECT_EQ(parameter.byte_length, 16u);
  EXPECT_EQ(
      loom_cmd_program_parameter_root_at(&program, 0).required_byte_length,
      48u);
  const auto schema = loom_cmd_program_entry_schema_at(&program, 0);
  EXPECT_EQ(loom_cmd_program_entry_schema_kind_at(&program, &schema, 0),
            LOOM_CMD_PROGRAM_ARGUMENT_KIND_INDEX);
  EXPECT_EQ(loom_cmd_program_entry_schema_kind_at(&program, &schema, 1),
            LOOM_CMD_PROGRAM_ARGUMENT_KIND_OFFSET);
  const auto dispatch = loom_cmd_program_command_at(&program, 1);
  EXPECT_EQ(dispatch.kind,
            LOOM_CMD_PROGRAM_COMMAND_KIND_DISPATCH_DIRECT_BARRIER);
  EXPECT_EQ(dispatch.payload.dispatch_direct.workgroup_count_x, 7u);
  EXPECT_EQ(dispatch.payload.dispatch_direct.workgroup_count_y, 3u);
  EXPECT_EQ(dispatch.payload.dispatch_direct.workgroup_count_z, 1u);
  const auto payload =
      loom_cmd_program_command_argument_data(&program, &dispatch);
  EXPECT_EQ(iree_unaligned_load_le_u64(payload.data), UINT64_MAX - 6);
  EXPECT_EQ(iree_unaligned_load_le_u64(payload.data + 8),
            UINT64_C(0x100000040));
  iree_allocator_free(iree_allocator_system(), data.data);
}

// One dispatch taking (index, b32, buffer) with both scalars supplied at issue.
class CmdProgramIssueArgumentTest : public ::testing::Test {
 protected:
  void SetUp() override {
    std::memset(arguments_, 0, sizeof(arguments_));
    iree_unaligned_store_le_u32(
        arguments_ + 12 + LOOM_CMD_PROGRAM_BUFFER_REF_ROLE_OFFSET,
        LOOM_CMD_PROGRAM_BUFFER_ROLE_REBINDABLE);
    iree_unaligned_store_le_u64(
        arguments_ + 12 + LOOM_CMD_PROGRAM_BUFFER_REF_BYTE_LENGTH_OFFSET, 16);
    commands_[0].kind = LOOM_CMD_PROGRAM_COMMAND_KIND_DISPATCH_DIRECT;
    commands_[0].payload.dispatch_direct.workgroup_count_x = 1;
    commands_[0].payload.dispatch_direct.workgroup_count_y = 1;
    commands_[0].payload.dispatch_direct.workgroup_count_z = 1;
    issue_arguments_[0] = {0, LOOM_CMD_PROGRAM_ARGUMENT_KIND_INDEX, 0};
    issue_arguments_[1] = {8, LOOM_CMD_PROGRAM_ARGUMENT_KIND_B32, 1};
  }

  iree_status_t WriteAndParse(loom_cmd_program_t* out_program) {
    loom_cmd_program_tables_t tables = {};
    tables.requirements.rebindable_binding_count = 1;
    tables.requirements.executable_count = 1;
    tables.requirements.entry_count = 1;
    tables.requirements.transient.binding_index = UINT32_MAX;
    tables.requirements.launch_counts.binding_index = UINT32_MAX;
    tables.entry_schemas = schemas_;
    tables.entry_schema_count = IREE_ARRAYSIZE(schemas_);
    tables.entry_schema_kinds = schema_kinds_;
    tables.entry_schema_kind_count = IREE_ARRAYSIZE(schema_kinds_);
    tables.argument_data = arguments_;
    tables.argument_data_length = sizeof(arguments_);
    tables.commands = commands_;
    tables.command_count = IREE_ARRAYSIZE(commands_);
    tables.issue_arguments = issue_arguments_;
    tables.issue_argument_count = issue_argument_count_;
    iree_allocator_free(iree_allocator_system(), data_.data);
    data_ = iree_byte_span_empty();
    IREE_RETURN_IF_ERROR(
        loom_cmd_program_write(&tables, iree_allocator_system(), &data_));
    return loom_cmd_program_parse(
        iree_make_const_byte_span(data_.data, data_.data_length), out_program);
  }

  void TearDown() override {
    iree_allocator_free(iree_allocator_system(), data_.data);
  }

  loom_cmd_program_entry_schema_t schemas_[1] = {
      {0, 0, 3, 12 + LOOM_CMD_PROGRAM_BUFFER_REF_SIZE}};
  uint8_t schema_kinds_[3] = {LOOM_CMD_PROGRAM_ARGUMENT_KIND_INDEX,
                              LOOM_CMD_PROGRAM_ARGUMENT_KIND_B32,
                              LOOM_CMD_PROGRAM_ARGUMENT_KIND_BUFFER};
  uint8_t arguments_[12 + LOOM_CMD_PROGRAM_BUFFER_REF_SIZE];
  loom_cmd_program_command_t commands_[1] = {};
  loom_cmd_program_issue_argument_t issue_arguments_[2] = {};
  uint32_t issue_argument_count_ = 2;
  iree_byte_span_t data_ = iree_byte_span_empty();
};

TEST_F(CmdProgramIssueArgumentTest, RoundTripsPlaceholders) {
  loom_cmd_program_t program = {};
  IREE_ASSERT_OK(WriteAndParse(&program));
  EXPECT_EQ(iree_unaligned_load_le_u16(data_.data +
                                       LOOM_CMD_PROGRAM_HEADER_VERSION_OFFSET),
            LOOM_CMD_PROGRAM_FORMAT_VERSION_ISSUE_ARGUMENTS);
  EXPECT_EQ(iree_unaligned_load_le_u16(data_.data +
                                       LOOM_CMD_PROGRAM_HEADER_SIZE_OFFSET),
            LOOM_CMD_PROGRAM_ISSUE_ARGUMENT_HEADER_SIZE);
  ASSERT_EQ(program.issue_arguments.count, 2u);
  EXPECT_EQ(program.issue_value_count, 2u);
  const auto first = loom_cmd_program_issue_argument_at(&program, 0);
  EXPECT_EQ(first.argument_offset, 0u);
  EXPECT_EQ(first.kind, LOOM_CMD_PROGRAM_ARGUMENT_KIND_INDEX);
  EXPECT_EQ(first.value_ordinal, 0u);
  const auto second = loom_cmd_program_issue_argument_at(&program, 1);
  EXPECT_EQ(second.argument_offset, 8u);
  EXPECT_EQ(second.kind, LOOM_CMD_PROGRAM_ARGUMENT_KIND_B32);
  EXPECT_EQ(second.value_ordinal, 1u);
}

TEST_F(CmdProgramIssueArgumentTest, AcceptsSharedValues) {
  issue_arguments_[1].value_ordinal = 0;
  loom_cmd_program_t program = {};
  IREE_ASSERT_OK(WriteAndParse(&program));
  EXPECT_EQ(program.issue_value_count, 1u);
}

TEST_F(CmdProgramIssueArgumentTest, RejectsNonzeroPlaceholder) {
  arguments_[8] = 1;
  loom_cmd_program_t program = {};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, WriteAndParse(&program));
}

TEST_F(CmdProgramIssueArgumentTest, RejectsKindMismatch) {
  issue_arguments_[1].kind = LOOM_CMD_PROGRAM_ARGUMENT_KIND_B16;
  loom_cmd_program_t program = {};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, WriteAndParse(&program));
}

TEST_F(CmdProgramIssueArgumentTest, RejectsMisalignedPlaceholder) {
  issue_arguments_[1].argument_offset = 9;
  issue_arguments_[1].kind = LOOM_CMD_PROGRAM_ARGUMENT_KIND_B8;
  loom_cmd_program_t program = {};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, WriteAndParse(&program));
}

TEST_F(CmdProgramIssueArgumentTest, RejectsBufferArgument) {
  issue_arguments_[1] = {12, LOOM_CMD_PROGRAM_ARGUMENT_KIND_BUFFER, 1};
  loom_cmd_program_t program = {};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, WriteAndParse(&program));
}

TEST_F(CmdProgramIssueArgumentTest, RejectsUnorderedRecords) {
  // Keep value ordinals in first-use order so only payload order is wrong.
  std::swap(issue_arguments_[0], issue_arguments_[1]);
  issue_arguments_[0].value_ordinal = 0;
  issue_arguments_[1].value_ordinal = 1;
  loom_cmd_program_t program = {};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, WriteAndParse(&program));
}

TEST_F(CmdProgramIssueArgumentTest, RejectsEmptyVersion3Table) {
  loom_cmd_program_t program = {};
  IREE_ASSERT_OK(WriteAndParse(&program));
  iree_unaligned_store_le_u32(
      data_.data + LOOM_CMD_PROGRAM_HEADER_ISSUE_ARGUMENT_COUNT_OFFSET, 0);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_cmd_program_parse(
          iree_make_const_byte_span(data_.data, data_.data_length), &program));
}

TEST_F(CmdProgramIssueArgumentTest, RejectsSparseValueOrdinal) {
  issue_arguments_[1].value_ordinal = 2;
  loom_cmd_program_t program = {};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, WriteAndParse(&program));
}

// Issue values are numbered from zero in first-use order: the parser counts
// one value per ordinal and rejects an ordinal used before its predecessors.
TEST_F(CmdProgramIssueArgumentTest, CountsSharedValueOnce) {
  issue_arguments_[1].value_ordinal = 0;
  loom_cmd_program_t program = {};
  IREE_ASSERT_OK(WriteAndParse(&program));
  EXPECT_EQ(program.issue_value_count, 1u);
}

TEST_F(CmdProgramIssueArgumentTest, CountsDistinctValues) {
  loom_cmd_program_t program = {};
  IREE_ASSERT_OK(WriteAndParse(&program));
  EXPECT_EQ(program.issue_value_count, 2u);
}

TEST_F(CmdProgramIssueArgumentTest, RejectsValueNumberingWithoutZero) {
  issue_arguments_[0].value_ordinal = 1;
  issue_arguments_[1].value_ordinal = 1;
  loom_cmd_program_t program = {};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, WriteAndParse(&program));
}

TEST_F(CmdProgramIssueArgumentTest, RejectsValueNumberingOutOfFirstUseOrder) {
  issue_arguments_[0].value_ordinal = 1;
  issue_arguments_[1].value_ordinal = 0;
  loom_cmd_program_t program = {};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, WriteAndParse(&program));
}

TEST(CmdProgramWriterTest, AllocationFailureLeavesEmptyOutput) {
  loom_cmd_program_tables_t tables = {};
  tables.requirements.transient.binding_index = UINT32_MAX;
  tables.requirements.launch_counts.binding_index = UINT32_MAX;
  uint8_t sentinel = 0;
  iree_byte_span_t data = iree_make_byte_span(&sentinel, sizeof(sentinel));
  IREE_ALLOCATOR_INLINE_STORAGE(storage, 1);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_cmd_program_write(
          &tables, iree_allocator_inline_arena(&storage.header), &data));
  EXPECT_EQ(data.data, nullptr);
  EXPECT_EQ(data.data_length, 0u);
}

}  // namespace
}  // namespace loom
