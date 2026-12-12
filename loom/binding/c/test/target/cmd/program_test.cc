// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/command/program.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loomc/byte_sequence.h"
#include "loomc/context.h"
#include "loomc/interop.h"
#include "loomc/link_index.h"
#include "loomc/module.h"
#include "loomc/result.h"
#include "loomc/source.h"
#include "loomc/status.h"
#include "loomc/target/cmd.h"
#include "loomc/workspace.h"
#include "test/util.h"

namespace {

using CommandCompilerPtr =
    loomc::testing::HandlePtr<loomc_cmd_compiler_t, loomc_cmd_compiler_release>;

CommandCompilerPtr CreateCommandCompiler(loomc_link_index_t* index) {
  loomc_cmd_compiler_t* compiler = nullptr;
  LOOMC_EXPECT_OK(loomc_cmd_compiler_create(
      index, nullptr, loomc_allocator_system(), &compiler));
  return CommandCompilerPtr(compiler);
}

using loomc::testing::HandlePtr;

using BuilderPtr =
    HandlePtr<loomc_link_index_builder_t, loomc_link_index_builder_free>;
using ByteSequencePtr =
    HandlePtr<loomc_byte_sequence_t, loomc_byte_sequence_release>;
using ContextPtr = HandlePtr<loomc_context_t, loomc_context_release>;
using LinkIndexPtr = HandlePtr<loomc_link_index_t, loomc_link_index_release>;
using ModulePtr = HandlePtr<loomc_module_t, loomc_module_release>;
using ProductPtr = HandlePtr<loomc_product_t, loomc_product_release>;
using RequestPtr = HandlePtr<loomc_request_t, loomc_request_release>;
using ResultPtr = HandlePtr<loomc_result_t, loomc_result_release>;
using SourcePtr = HandlePtr<loomc_source_t, loomc_source_release>;
using WorkspacePtr = HandlePtr<loomc_workspace_t, loomc_workspace_release>;

std::string ToString(loomc_string_view_t value) {
  return value.data ? std::string(value.data, value.size) : std::string();
}

std::string ToString(const loomc_byte_sequence_t* value) {
  loomc_byte_span_t contents = loomc_byte_span_empty();
  LOOMC_EXPECT_OK(
      loomc_byte_sequence_clone(value, loomc_allocator_system(), &contents));
  std::string result(reinterpret_cast<const char*>(contents.data),
                     contents.data_length);
  loomc_allocator_free(loomc_allocator_system(), (void*)contents.data);
  return result;
}

void ExpectSucceededResult(const loomc_result_t* result) {
  if (result && !loomc_result_succeeded(result)) {
    for (loomc_host_size_t i = 0; i < loomc_result_diagnostic_count(result);
         ++i) {
      const loomc_diagnostic_t* diagnostic =
          loomc_result_diagnostic_at(result, i);
      ADD_FAILURE() << ToString(diagnostic->code) << ": "
                    << ToString(diagnostic->message);
    }
  }
  EXPECT_TRUE(result && loomc_result_succeeded(result));
}

ContextPtr CreateContext() {
  loomc_context_t* context = nullptr;
  loomc_status_t status =
      loomc_context_create(nullptr, loomc_allocator_system(), &context);
  LOOMC_EXPECT_OK(status);
  return ContextPtr(context);
}

WorkspacePtr CreateWorkspace() {
  loomc_workspace_t* workspace = nullptr;
  loomc_status_t status =
      loomc_workspace_create(nullptr, loomc_allocator_system(), &workspace);
  LOOMC_EXPECT_OK(status);
  return WorkspacePtr(workspace);
}

SourcePtr CreateTextSource(const char* identifier, const char* contents) {
  loomc_source_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SOURCE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .format = LOOMC_SOURCE_FORMAT_TEXT,
      .identifier = loomc_make_cstring_view(identifier),
      .contents = loomc_make_byte_span(contents, std::strlen(contents)),
      .storage = LOOMC_SOURCE_STORAGE_COPY,
  };
  loomc_source_t* source = nullptr;
  loomc_status_t status =
      loomc_source_create(&options, loomc_allocator_system(), &source);
  LOOMC_EXPECT_OK(status);
  return SourcePtr(source);
}

ModulePtr DeserializeModule(loomc_context_t* context,
                            loomc_workspace_t* workspace,
                            const loomc_source_t* source) {
  loomc_module_t* module = nullptr;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_module_deserialize_from_source(
      context, workspace, source, nullptr, loomc_allocator_system(), &module,
      &result);
  LOOMC_EXPECT_OK(status);
  ResultPtr result_ptr(result);
  ExpectSucceededResult(result_ptr.get());
  EXPECT_TRUE(result_ptr && loomc_result_succeeded(result_ptr.get()));
  return ModulePtr(module);
}

SourcePtr SerializeModuleToBytecode(const loomc_module_t* module,
                                    const char* identifier) {
  loomc_module_serialize_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_SERIALIZE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .format = LOOMC_SOURCE_FORMAT_BYTECODE,
      .identifier = loomc_make_cstring_view(identifier),
  };
  loomc_source_t* source = nullptr;
  loomc_status_t status = loomc_module_serialize_to_source(
      module, &options, loomc_allocator_system(), &source);
  LOOMC_EXPECT_OK(status);
  return SourcePtr(source);
}

BuilderPtr CreateIndexBuilder(loomc_context_t* context) {
  loomc_link_index_builder_t* builder = nullptr;
  loomc_status_t status = loomc_link_index_builder_allocate(
      context, nullptr, loomc_allocator_system(), &builder);
  LOOMC_EXPECT_OK(status);
  return BuilderPtr(builder);
}

LinkIndexPtr FinishIndex(loomc_link_index_builder_t* builder) {
  loomc_link_index_t* link_index = nullptr;
  loomc_result_t* result = nullptr;
  loomc_status_t status =
      loomc_link_index_builder_finish(builder, &link_index, &result);
  LOOMC_EXPECT_OK(status);
  ResultPtr result_ptr(result);
  ExpectSucceededResult(result_ptr.get());
  return LinkIndexPtr(link_index);
}

struct RequestCapture {
  std::vector<RequestPtr> requests;
};

loomc_status_t CaptureRequest(void* user_data, loomc_request_t* request) {
  RequestCapture* capture = static_cast<RequestCapture*>(user_data);
  capture->requests.push_back(RequestPtr(request));
  return loomc_ok_status();
}

struct RejectRequestState {
  loomc_host_size_t publish_count = 0;
};

loomc_status_t RejectRequest(void* user_data, loomc_request_t* request) {
  RejectRequestState* state = static_cast<RejectRequestState*>(user_data);
  ++state->publish_count;
  loomc_request_release(request);
  return loomc_make_status(LOOMC_STATUS_ABORTED,
                           "embedding rejected kernel request");
}

using IssueFunctionPtr =
    HandlePtr<loomc_cmd_issue_function_t, loomc_cmd_issue_function_release>;

// Two candidate kernels share one live row count. Each command masks the
// candidate it does not select by giving it zero workgroups.
constexpr char kIssueScalarSource[] = R"(
kernel.def @rows(%m: index) {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%m, %one, %one) workgroup_size(%one, %one, %one) : index
} launch() {
  kernel.return
}

kernel.def @matrix(%m: index) {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%m, %one, %one) workgroup_size(%one, %one, %one) : index
} launch() {
  kernel.return
}

command.def public @masked(%m: index) launch() where [range(%m, 1, 2147483647)] {
  %zero = index.constant 0 : index
  %sixteen = index.constant 16 : index
  %below = index.cmp ult, %m, %sixteen : index
  %x = scf.select %below, %m, %zero : index
  %y = scf.select %below, %zero, %m : index
  kernel.launch @rows[%x]() : [index]()
  kernel.launch @matrix[%y]() : [index]()
  command.return
}

command.def public @fixed() launch() {
  %three = index.constant 3 : index
  kernel.launch @rows[%three]() : [index]()
  command.return
}
)";

struct IssueScalarProduct {
  loomc_status_code_t status_code = LOOMC_STATUS_OK;
  ProductPtr product;
  ResultPtr result;
};

IssueScalarProduct BuildIssueScalarProduct(
    loomc_workspace_t* workspace, const loomc_module_t* module,
    const char* root, loomc_cmd_program_product_flags_t flags) {
  const loomc_string_view_t roots[] = {loomc_make_cstring_view(root)};
  RequestCapture capture;
  const loomc_cmd_program_module_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_CMD_PROGRAM_MODULE_OPTIONS,
      .structure_size = sizeof(options),
      .provider_name = loomc_make_cstring_view("issue"),
      .root_symbols = roots,
      .root_symbol_count = std::size(roots),
      .flags = flags,
      .request_sink = {.publish = CaptureRequest, .user_data = &capture},
  };
  loomc_product_t* product = nullptr;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_cmd_program_product_build_module(
      workspace, module, &options, loomc_allocator_system(), &product, &result);
  const loomc_status_code_t status_code = loomc_status_code(status);
  loomc_status_free(status);
  return {status_code, ProductPtr(product), ResultPtr(result)};
}

TEST(TargetCmdProgramTest, IssueScalarsSelectCandidatesFromOneArtifact) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  SourcePtr source = CreateTextSource("issue.loom", kIssueScalarSource);
  ModulePtr module =
      DeserializeModule(context.get(), workspace.get(), source.get());
  IssueScalarProduct built =
      BuildIssueScalarProduct(workspace.get(), module.get(), "@masked",
                              LOOMC_CMD_PROGRAM_PRODUCT_FLAG_ISSUE_SCALARS);
  ASSERT_EQ(built.status_code, LOOMC_STATUS_OK);
  ExpectSucceededResult(built.result.get());
  ASSERT_NE(built.product, nullptr);
  ASSERT_EQ(loomc_cmd_program_product_program_count(built.product.get()), 1u);

  loomc_artifact_t artifact = {};
  ASSERT_TRUE(loomc_cmd_program_product_issue_artifact_at(built.product.get(),
                                                          0, &artifact));
  EXPECT_EQ(artifact.kind, LOOMC_ARTIFACT_KIND_MODULE);
  EXPECT_EQ(ToString(artifact.format), LOOMC_ARTIFACT_FORMAT_LOOM_BYTECODE);
  EXPECT_EQ(ToString(artifact.identifier), "masked");
  EXPECT_EQ(loomc_cmd_issue_function_argument_count(nullptr), 0u);
  EXPECT_FALSE(loomc_cmd_program_product_issue_artifact_at(built.product.get(),
                                                           1, &artifact));

  // The loaded function must not depend on the product or compiler state.
  loomc_byte_sequence_retain(artifact.contents);
  ByteSequencePtr contents(artifact.contents);
  built.product.reset();
  module.reset();
  workspace.reset();
  context.reset();

  loomc_cmd_issue_function_t* function_raw = nullptr;
  LOOMC_ASSERT_OK(loomc_cmd_issue_function_load(
      &artifact, loomc_allocator_system(), &function_raw));
  IssueFunctionPtr function(function_raw);
  EXPECT_EQ(loomc_cmd_issue_function_scalar_count(function.get()), 1u);
  ASSERT_EQ(loomc_cmd_issue_function_launch_count_size(function.get()), 6u);

  struct Case {
    uint64_t m;
    std::vector<uint32_t> counts;
  };
  const Case cases[] = {
      {1, {1, 1, 1, 0, 1, 1}},
      {15, {15, 1, 1, 0, 1, 1}},
      {16, {0, 1, 1, 16, 1, 1}},
      {2147483647, {0, 1, 1, 2147483647, 1, 1}},
  };
  for (const Case& test_case : cases) {
    std::vector<uint32_t> counts(6, 0xFFFFFFFFu);
    LOOMC_ASSERT_OK(loomc_cmd_issue_function_evaluate(
        function.get(), &test_case.m, 1, counts.size(), /*argument_capacity=*/0,
        counts.data(), /*out_arguments=*/nullptr));
    EXPECT_EQ(counts, test_case.counts) << "M=" << test_case.m;
  }

  std::vector<uint32_t> untouched(6, 7u);
  const uint64_t zero = 0;
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_INVALID_ARGUMENT,
                         loomc_cmd_issue_function_evaluate(
                             function.get(), &zero, 1, untouched.size(), 0,
                             untouched.data(), nullptr));
  EXPECT_EQ(untouched, std::vector<uint32_t>(6, 7u));
  const uint64_t sixteen = 16;
  LOOMC_EXPECT_STATUS_IS(
      LOOMC_STATUS_INVALID_ARGUMENT,
      loomc_cmd_issue_function_evaluate(function.get(), &sixteen, 1, 5, 0,
                                        untouched.data(), nullptr));
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_INVALID_ARGUMENT,
                         loomc_cmd_issue_function_evaluate(
                             function.get(), nullptr, 0, untouched.size(), 0,
                             untouched.data(), nullptr));
}

// Two issue scalars with a predicate relating them. The evaluator must see
// both values before deciding `lt(%m, %n)`.
constexpr char kRelatedIssueScalarSource[] = R"(
kernel.def @grid(%x: index, %y: index) {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%x, %y, %one) workgroup_size(%one, %one, %one) : index
} launch() {
  kernel.return
}

command.def public @pair(%m: index, %n: index) launch()
    where [range(%m, 1, 64), range(%n, 1, 64), lt(%m, %n)] {
  kernel.launch @grid[%m, %n]() : [index, index]()
  command.return
}
)";

TEST(TargetCmdProgramTest, IssueScalarsCheckPredicatesOverAllScalars) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  SourcePtr source = CreateTextSource("pair.loom", kRelatedIssueScalarSource);
  ModulePtr module =
      DeserializeModule(context.get(), workspace.get(), source.get());
  IssueScalarProduct built =
      BuildIssueScalarProduct(workspace.get(), module.get(), "@pair",
                              LOOMC_CMD_PROGRAM_PRODUCT_FLAG_ISSUE_SCALARS);
  ASSERT_EQ(built.status_code, LOOMC_STATUS_OK);
  ExpectSucceededResult(built.result.get());
  loomc_artifact_t artifact = {};
  ASSERT_TRUE(loomc_cmd_program_product_issue_artifact_at(built.product.get(),
                                                          0, &artifact));
  loomc_cmd_issue_function_t* function_raw = nullptr;
  LOOMC_ASSERT_OK(loomc_cmd_issue_function_load(
      &artifact, loomc_allocator_system(), &function_raw));
  IssueFunctionPtr function(function_raw);
  ASSERT_EQ(loomc_cmd_issue_function_scalar_count(function.get()), 2u);
  ASSERT_EQ(loomc_cmd_issue_function_launch_count_size(function.get()), 3u);

  const uint64_t valid[] = {4, 8};
  std::vector<uint32_t> counts(3, 0xFFFFFFFFu);
  LOOMC_ASSERT_OK(loomc_cmd_issue_function_evaluate(
      function.get(), valid, 2, counts.size(), 0, counts.data(), nullptr));
  EXPECT_EQ(counts, (std::vector<uint32_t>{4, 8, 1}));

  const uint64_t swapped[] = {8, 4};
  std::vector<uint32_t> untouched(3, 7u);
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_INVALID_ARGUMENT,
                         loomc_cmd_issue_function_evaluate(
                             function.get(), swapped, 2, untouched.size(), 0,
                             untouched.data(), nullptr));
  EXPECT_EQ(untouched, std::vector<uint32_t>(3, 7u));
}

// Builds a Loom bytecode artifact from |text| as a command product would
// publish it, for testing the issue-function loader directly.
ByteSequencePtr IssueArtifactBytes(loomc_context_t* context,
                                   loomc_workspace_t* workspace,
                                   const char* text) {
  SourcePtr source = CreateTextSource("issue.loom", text);
  ModulePtr module = DeserializeModule(context, workspace, source.get());
  const loomc_module_serialize_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_SERIALIZE_OPTIONS,
      .structure_size = sizeof(options),
      .format = LOOMC_SOURCE_FORMAT_BYTECODE,
      .identifier = loomc_make_cstring_view("issue.loombc"),
  };
  loomc_source_t* serialized = nullptr;
  LOOMC_EXPECT_OK(loomc_module_serialize_to_source(
      module.get(), &options, loomc_allocator_system(), &serialized));
  SourcePtr bytecode(serialized);
  loomc_byte_sequence_t* sequence = nullptr;
  LOOMC_EXPECT_OK(
      loomc_byte_sequence_create_copy(loomc_source_contents(bytecode.get()),
                                      loomc_allocator_system(), &sequence));
  return ByteSequencePtr(sequence);
}

loomc_status_code_t LoadIssueArtifact(loomc_byte_sequence_t* contents) {
  const loomc_artifact_t artifact = {
      .kind = LOOMC_ARTIFACT_KIND_MODULE,
      .format = loomc_make_cstring_view(LOOMC_ARTIFACT_FORMAT_LOOM_BYTECODE),
      .identifier = loomc_make_cstring_view("issue"),
      .contents = contents,
  };
  loomc_cmd_issue_function_t* function_raw = nullptr;
  loomc_status_t status = loomc_cmd_issue_function_load(
      &artifact, loomc_allocator_system(), &function_raw);
  IssueFunctionPtr function(function_raw);
  const loomc_status_code_t code = loomc_status_code(status);
  loomc_status_free(status);
  return code;
}

constexpr char kLaunchCountsFunction[] = R"(
func.def public pure @launch_counts(%m: index) -> (index, index, index) {
  %one = index.constant 1 : index
  func.return %m, %one, %one : index, index, index
}
)";

TEST(TargetCmdProgramTest, IssueArtifactRequiresMatchingScalarTypes) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  const std::string matching = std::string(kLaunchCountsFunction) + R"(
func.def public pure @arguments(%m: index) -> (index) {
  func.return %m : index
}
)";
  const std::string mismatched = std::string(kLaunchCountsFunction) + R"(
func.def public pure @arguments(%m: i8) -> (index) {
  %wide = index.cast %m : i8 to index
  func.return %wide : index
}
)";
  ByteSequencePtr counts_only =
      IssueArtifactBytes(context.get(), workspace.get(), kLaunchCountsFunction);
  ByteSequencePtr both =
      IssueArtifactBytes(context.get(), workspace.get(), matching.c_str());
  ByteSequencePtr wrong =
      IssueArtifactBytes(context.get(), workspace.get(), mismatched.c_str());
  EXPECT_EQ(LoadIssueArtifact(counts_only.get()), LOOMC_STATUS_OK);
  EXPECT_EQ(LoadIssueArtifact(both.get()), LOOMC_STATUS_OK);
  EXPECT_EQ(LoadIssueArtifact(wrong.get()), LOOMC_STATUS_INVALID_ARGUMENT);
}

// Both candidates receive the live row count as a row guard and a value
// computed from it; the matrix grid is the ceiling of M / 16.
constexpr char kIssueArgumentSource[] = R"(
kernel.def @rows(%m: index) {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%m, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%rows: index, %bytes: i32) {
  kernel.return
}

kernel.def @matrix(%m: index) {
  %one = index.constant 1 : index
  %fifteen = index.constant 15 : index
  %sixteen = index.constant 16 : index
  %padded = index.add %m, %fifteen : index
  %tiles = index.div %padded, %sixteen : index
  kernel.launch.config workgroups(%tiles, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%rows: index, %bytes: i32) {
  kernel.return
}

command.def public @guarded(%m: index) launch() where [range(%m, 1, 2147483647)] {
  %zero = index.constant 0 : index
  %four = index.constant 4 : index
  %sixteen = index.constant 16 : index
  %below = index.cmp ult, %m, %sixteen : index
  %x = scf.select %below, %m, %zero : index
  %y = scf.select %below, %zero, %m : index
  %row_bytes = index.mul %m, %four : index
  %bytes = index.cast %row_bytes : index to i32
  kernel.launch @rows[%x](%m, %bytes) : [index](index, i32)
  kernel.launch @matrix[%y](%m, %bytes) : [index](index, i32)
  command.return
}
)";

TEST(TargetCmdProgramTest, IssueScalarsSupplyKernelArguments) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  SourcePtr source = CreateTextSource("guarded.loom", kIssueArgumentSource);
  ModulePtr module =
      DeserializeModule(context.get(), workspace.get(), source.get());
  IssueScalarProduct built =
      BuildIssueScalarProduct(workspace.get(), module.get(), "@guarded",
                              LOOMC_CMD_PROGRAM_PRODUCT_FLAG_ISSUE_SCALARS);
  ASSERT_EQ(built.status_code, LOOMC_STATUS_OK);
  ExpectSucceededResult(built.result.get());
  ASSERT_NE(built.product, nullptr);

  // Each dispatch carries an index and a b32 placeholder for the two issue
  // values, in payload order.
  loomc_cmd_program_t command = {};
  ASSERT_TRUE(
      loomc_cmd_program_product_program_at(built.product.get(), 0, &command));
  const std::string command_bytes = ToString(command.artifact.contents);
  loom_cmd_program_t program = {};
  IREE_ASSERT_OK(loom_cmd_program_parse(
      iree_make_const_byte_span(command_bytes.data(), command_bytes.size()),
      &program));
  EXPECT_EQ(program.issue_value_count, 2u);
  ASSERT_EQ(program.issue_arguments.count, 4u);
  for (uint32_t i = 0; i < program.issue_arguments.count; ++i) {
    const loom_cmd_program_issue_argument_t record =
        loom_cmd_program_issue_argument_at(&program, i);
    EXPECT_EQ(record.value_ordinal, i % 2);
    EXPECT_EQ(record.kind, i % 2 == 0 ? LOOM_CMD_PROGRAM_ARGUMENT_KIND_INDEX
                                      : LOOM_CMD_PROGRAM_ARGUMENT_KIND_B32);
  }

  loomc_artifact_t artifact = {};
  ASSERT_TRUE(loomc_cmd_program_product_issue_artifact_at(built.product.get(),
                                                          0, &artifact));
  loomc_cmd_issue_function_t* function_raw = nullptr;
  LOOMC_ASSERT_OK(loomc_cmd_issue_function_load(
      &artifact, loomc_allocator_system(), &function_raw));
  IssueFunctionPtr function(function_raw);
  ASSERT_EQ(loomc_cmd_issue_function_launch_count_size(function.get()), 6u);
  ASSERT_EQ(loomc_cmd_issue_function_argument_count(function.get()), 2u);

  struct Case {
    uint64_t m;
    std::vector<uint32_t> counts;
    std::vector<uint64_t> arguments;
  };
  const Case cases[] = {
      {1, {1, 1, 1, 0, 1, 1}, {1, 4}},
      {15, {15, 1, 1, 0, 1, 1}, {15, 60}},
      {16, {0, 1, 1, 1, 1, 1}, {16, 64}},
      {129, {0, 1, 1, 9, 1, 1}, {129, 516}},
  };
  for (const Case& test_case : cases) {
    std::vector<uint32_t> counts(6, 0xFFFFFFFFu);
    std::vector<uint64_t> arguments(2, UINT64_MAX);
    LOOMC_ASSERT_OK(loomc_cmd_issue_function_evaluate(
        function.get(), &test_case.m, 1, counts.size(), arguments.size(),
        counts.data(), arguments.data()));
    EXPECT_EQ(counts, test_case.counts) << "M=" << test_case.m;
    EXPECT_EQ(arguments, test_case.arguments) << "M=" << test_case.m;
  }

  std::vector<uint32_t> counts(6, 7u);
  std::vector<uint64_t> arguments(2, 7u);
  const uint64_t zero = 0;
  LOOMC_EXPECT_STATUS_IS(
      LOOMC_STATUS_INVALID_ARGUMENT,
      loomc_cmd_issue_function_evaluate(function.get(), &zero, 1, counts.size(),
                                        arguments.size(), counts.data(),
                                        arguments.data()));
  EXPECT_EQ(counts, std::vector<uint32_t>(6, 7u));
  EXPECT_EQ(arguments, std::vector<uint64_t>(2, 7u));
  const uint64_t one = 1;
  LOOMC_EXPECT_STATUS_IS(
      LOOMC_STATUS_INVALID_ARGUMENT,
      loomc_cmd_issue_function_evaluate(function.get(), &one, 1, counts.size(),
                                        1, counts.data(), arguments.data()));
}

// Builds |root| from |text| with issue scalars and loads its issue function.
// When |out_issue_text| is set, it receives the issue module printed as text.
IssueFunctionPtr LoadRootIssueFunction(const char* text, const char* root,
                                       std::string* out_issue_text = nullptr) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  SourcePtr source = CreateTextSource("issue.loom", text);
  ModulePtr module =
      DeserializeModule(context.get(), workspace.get(), source.get());
  IssueScalarProduct built =
      BuildIssueScalarProduct(workspace.get(), module.get(), root,
                              LOOMC_CMD_PROGRAM_PRODUCT_FLAG_ISSUE_SCALARS);
  EXPECT_EQ(built.status_code, LOOMC_STATUS_OK);
  ExpectSucceededResult(built.result.get());
  loomc_artifact_t artifact = {};
  if (!built.product || !loomc_cmd_program_product_issue_artifact_at(
                            built.product.get(), 0, &artifact)) {
    ADD_FAILURE() << "root " << root << " has no issue artifact";
    return IssueFunctionPtr(nullptr);
  }
  if (out_issue_text) {
    const std::string bytes = ToString(artifact.contents);
    const loomc_source_options_t options = {
        .type = LOOMC_STRUCTURE_TYPE_SOURCE_OPTIONS,
        .structure_size = sizeof(options),
        .format = LOOMC_SOURCE_FORMAT_BYTECODE,
        .identifier = loomc_make_cstring_view("issue.loombc"),
        .contents = loomc_make_byte_span(bytes.data(), bytes.size()),
        .storage = LOOMC_SOURCE_STORAGE_COPY,
    };
    loomc_source_t* bytecode_raw = nullptr;
    LOOMC_EXPECT_OK(
        loomc_source_create(&options, loomc_allocator_system(), &bytecode_raw));
    SourcePtr bytecode(bytecode_raw);
    ModulePtr issue_module =
        DeserializeModule(context.get(), workspace.get(), bytecode.get());
    const loomc_module_serialize_options_t text_options = {
        .type = LOOMC_STRUCTURE_TYPE_MODULE_SERIALIZE_OPTIONS,
        .structure_size = sizeof(text_options),
        .format = LOOMC_SOURCE_FORMAT_TEXT,
        .identifier = loomc_make_cstring_view("issue.loom"),
    };
    loomc_source_t* printed_raw = nullptr;
    LOOMC_EXPECT_OK(loomc_module_serialize_to_source(
        issue_module.get(), &text_options, loomc_allocator_system(),
        &printed_raw));
    SourcePtr printed(printed_raw);
    const loomc_byte_span_t contents = loomc_source_contents(printed.get());
    out_issue_text->assign(reinterpret_cast<const char*>(contents.data),
                           contents.data_length);
  }
  loomc_cmd_issue_function_t* function_raw = nullptr;
  LOOMC_EXPECT_OK(loomc_cmd_issue_function_load(
      &artifact, loomc_allocator_system(), &function_raw));
  return IssueFunctionPtr(function_raw);
}

// Evaluates the scalar kernel arguments of |function| for |scalars|.
std::vector<uint64_t> EvaluateIssueArguments(
    loomc_cmd_issue_function_t* function, std::vector<uint64_t> scalars) {
  std::vector<uint64_t> arguments(
      loomc_cmd_issue_function_argument_count(function), UINT64_MAX);
  std::vector<uint32_t> counts(
      loomc_cmd_issue_function_launch_count_size(function), 0xFFFFFFFFu);
  LOOMC_EXPECT_OK(loomc_cmd_issue_function_evaluate(
      function, scalars.data(), scalars.size(), counts.size(), arguments.size(),
      counts.data(), arguments.data()));
  return arguments;
}

constexpr char kIssueArgumentKernels[] = R"(
kernel.def @take_index() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%value: index) {
  kernel.return
}

kernel.def @take_i32() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%value: i32) {
  kernel.return
}

kernel.def @take_i32_pair() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%first: i32, %second: i32) {
  kernel.return
}

kernel.def @take_i1() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%value: i1) {
  kernel.return
}
)";

// An issue value can depend on values that an operation references through an
// attribute, such as the operands of an assumption's predicate.
TEST(TargetCmdProgramTest, IssueScalarsFollowAttributeReferences) {
  const std::string text = std::string(kIssueArgumentKernels) + R"(
command.def public @assumed(%m: index) launch() where [range(%m, 1, 256)] {
  %two = index.constant 2 : index
  %limit = index.add %m, %two : index
  %bounded = index.assume %m [lt(%m, %limit)] : index
  kernel.launch @take_index(%bounded) : (index)
  command.return
}
)";
  IssueFunctionPtr function = LoadRootIssueFunction(text.c_str(), "@assumed");
  ASSERT_NE(function, nullptr);
  EXPECT_EQ(EvaluateIssueArguments(function.get(), {7}),
            std::vector<uint64_t>{7});
  EXPECT_EQ(EvaluateIssueArguments(function.get(), {256}),
            std::vector<uint64_t>{256});
}

// Host issue functions run only arithmetic whose result is the same under
// every target carrier width. Carrier-dependent kernel arguments are rejected
// at build time instead of failing at issue, and their portable forms are
// evaluated on the host.
TEST(TargetCmdProgramTest, IssueScalarsRejectCarrierDependentArguments) {
  const std::string text = std::string(kIssueArgumentKernels) + R"(
command.def public @signed_nibble(%m: index) launch() where [range(%m, 1, 16)] {
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %mask = index.constant 15 : index
  %negative = index.sub %zero, %m : index
  %shifted = index.shrui %negative, %one : index
  %nibble = index.andi %shifted, %mask : index
  %value = index.cast %nibble : index to i32
  kernel.launch @take_i32(%value) : (i32)
  command.return
}

command.def public @wrapped_offset(%m: index) launch() where [range(%m, 1, 256)] {
  %bytes = index.cast %m : index to offset
  %zero = index.constant 0 : offset
  %mask = scalar.constant 7 : i32
  %negative = index.sub %zero, %bytes : offset
  %low = index.cast %negative : offset to i32
  %value = scalar.andi %low, %mask : i32
  kernel.launch @take_i32(%value) : (i32)
  command.return
}

command.def public @unsigned_nibble(%m: index) launch() where [range(%m, 1, 16)] {
  %one = index.constant 1 : index
  %mask = index.constant 15 : index
  %shifted = index.shrui %m, %one : index
  %nibble = index.andi %shifted, %mask : index
  %value = index.cast %nibble : index to i32
  kernel.launch @take_i32(%value) : (i32)
  command.return
}

command.def public @padded_offset(%m: index) launch() where [range(%m, 1, 256)] {
  %bytes = index.cast %m : index to offset
  %pad = index.constant 16 : offset
  %padded = index.add %bytes, %pad : offset
  %value = index.cast %padded : offset to i32
  kernel.launch @take_i32(%value) : (i32)
  command.return
}
)";
  for (const char* root : {"@signed_nibble", "@wrapped_offset"}) {
    ContextPtr context = CreateContext();
    WorkspacePtr workspace = CreateWorkspace();
    SourcePtr source = CreateTextSource("issue.loom", text.c_str());
    ModulePtr module =
        DeserializeModule(context.get(), workspace.get(), source.get());
    IssueScalarProduct built =
        BuildIssueScalarProduct(workspace.get(), module.get(), root,
                                LOOMC_CMD_PROGRAM_PRODUCT_FLAG_ISSUE_SCALARS);
    // The non-exact argument is reported as LOWERING/052, as without issue
    // scalars.
    EXPECT_EQ(built.status_code, LOOMC_STATUS_OK) << root;
    ASSERT_NE(built.result, nullptr) << root;
    EXPECT_FALSE(loomc_result_succeeded(built.result.get())) << root;
    EXPECT_EQ(built.product, nullptr) << root;
  }

  IssueFunctionPtr unsigned_nibble =
      LoadRootIssueFunction(text.c_str(), "@unsigned_nibble");
  ASSERT_NE(unsigned_nibble, nullptr);
  for (uint64_t m = 1; m <= 16; ++m) {
    EXPECT_EQ(EvaluateIssueArguments(unsigned_nibble.get(), {m}),
              std::vector<uint64_t>{(m >> 1) & 15})
        << "M=" << m;
  }
  IssueFunctionPtr padded_offset =
      LoadRootIssueFunction(text.c_str(), "@padded_offset");
  ASSERT_NE(padded_offset, nullptr);
  EXPECT_EQ(EvaluateIssueArguments(padded_offset.get(), {7}),
            std::vector<uint64_t>{23});
}

// Retained predicates on floating-point scalars are enforced.
TEST(TargetCmdProgramTest, IssueScalarsEnforceFloatPredicates) {
  const std::string text = std::string(kIssueArgumentKernels) + R"(
command.def public @finite_scale(%m: index, %scale: f32) launch()
    where [range(%m, 1, 256), finite(%scale)] {
  %value = index.cast %m : index to i32
  kernel.launch @take_i32(%value) : (i32)
  command.return
}
)";
  IssueFunctionPtr function =
      LoadRootIssueFunction(text.c_str(), "@finite_scale");
  ASSERT_NE(function, nullptr);
  const uint64_t one = 0x3F800000u;
  EXPECT_EQ(EvaluateIssueArguments(function.get(), {7, one}),
            std::vector<uint64_t>{7});
  for (const uint64_t scale : {UINT64_C(0x7F800000), UINT64_C(0x7FC00000)}) {
    const uint64_t scalars[] = {7, scale};
    uint64_t argument = 42;
    LOOMC_EXPECT_STATUS_IS(
        LOOMC_STATUS_INVALID_ARGUMENT,
        loomc_cmd_issue_function_evaluate(function.get(), scalars, 2, 0, 1,
                                          nullptr, &argument));
    EXPECT_EQ(argument, 42u);
  }
}

// A compile-time query requires its value during specialization. An
// unresolved one is never evaluated per issue; a resolved one is an ordinary
// constant.
TEST(TargetCmdProgramTest,
     IssueScalarsLeaveCompileTimeQueriesToSpecialization) {
  const std::string text = std::string(kIssueArgumentKernels) + R"(
command.def public @live(%m: index) launch() where [range(%m, 1, 256)] {
  %wide = index.cast %m : index to i32
  %value = scalar.constexpr %wide : i32
  kernel.launch @take_i32(%value) : (i32)
  command.return
}

command.def public @known() launch() {
  %m = index.constant 7 : index
  %wide = index.cast %m : index to i32
  %value = scalar.constexpr %wide : i32
  kernel.launch @take_i32(%value) : (i32)
  command.return
}
)";
  for (bool issue : {false, true}) {
    ContextPtr context = CreateContext();
    WorkspacePtr workspace = CreateWorkspace();
    SourcePtr source = CreateTextSource("constexpr.loom", text.c_str());
    ModulePtr module =
        DeserializeModule(context.get(), workspace.get(), source.get());
    const loomc_cmd_program_product_flags_t flags =
        issue ? LOOMC_CMD_PROGRAM_PRODUCT_FLAG_ISSUE_SCALARS : 0;
    IssueScalarProduct live =
        BuildIssueScalarProduct(workspace.get(), module.get(), "@live", flags);
    ASSERT_NE(live.result, nullptr);
    EXPECT_FALSE(loomc_result_succeeded(live.result.get())) << issue;
    EXPECT_EQ(live.product, nullptr) << issue;

    IssueScalarProduct known =
        BuildIssueScalarProduct(workspace.get(), module.get(), "@known", flags);
    ASSERT_EQ(known.status_code, LOOMC_STATUS_OK);
    ExpectSucceededResult(known.result.get());
    ASSERT_NE(known.product, nullptr);
    loomc_artifact_t artifact = {};
    EXPECT_FALSE(loomc_cmd_program_product_issue_artifact_at(
        known.product.get(), 0, &artifact))
        << issue;
  }
}

TEST(TargetCmdProgramTest, IssueScalarsSupplyBooleanArguments) {
  const std::string text = std::string(kIssueArgumentKernels) + R"(
command.def public @small(%m: index) launch() where [range(%m, 1, 256)] {
  %eight = index.constant 8 : index
  %below = index.cmp ult, %m, %eight : index
  kernel.launch @take_i1(%below) : (i1)
  command.return
}
)";
  IssueFunctionPtr function = LoadRootIssueFunction(text.c_str(), "@small");
  ASSERT_NE(function, nullptr);
  EXPECT_EQ(EvaluateIssueArguments(function.get(), {7}),
            std::vector<uint64_t>{1});
  EXPECT_EQ(EvaluateIssueArguments(function.get(), {8}),
            std::vector<uint64_t>{0});
}

// A floating-point specialization argument is passed to the issue functions
// but never contributes to an issue value.
TEST(TargetCmdProgramTest, IssueScalarsAcceptUnusedFloatScalars) {
  const std::string text = std::string(kIssueArgumentKernels) + R"(
command.def public @mixed(%m: index, %scale: f32) launch() where [range(%m, 1, 256)] {
  %value = index.cast %m : index to i32
  kernel.launch @take_i32(%value) : (i32)
  command.return
}
)";
  IssueFunctionPtr function = LoadRootIssueFunction(text.c_str(), "@mixed");
  ASSERT_NE(function, nullptr);
  ASSERT_EQ(loomc_cmd_issue_function_scalar_count(function.get()), 2u);
  const uint64_t one_and_a_half_bits = 0x3FC00000u;
  EXPECT_EQ(EvaluateIssueArguments(function.get(), {7, one_and_a_half_bits}),
            std::vector<uint64_t>{7});
}

// Two results of one operation become two issue values; the host function
// computes the operation once.
TEST(TargetCmdProgramTest, IssueScalarsCloneMultiResultOperationsOnce) {
  const std::string text = std::string(kIssueArgumentKernels) + R"(
command.def public @carry(%m: index) launch() where [range(%m, 1, 256)] {
  %x = index.cast %m : index to i32
  %y = scalar.constant -10 : i32
  %sum, %carry = scalar.addcarryui %x, %y : i32
  %wide = scalar.extui %carry : i1 to i32
  kernel.launch @take_i32_pair(%sum, %wide) : (i32, i32)
  command.return
}
)";
  std::string issue_text;
  IssueFunctionPtr function =
      LoadRootIssueFunction(text.c_str(), "@carry", &issue_text);
  ASSERT_NE(function, nullptr);
  size_t addcarry_count = 0;
  for (size_t position = issue_text.find("scalar.addcarryui");
       position != std::string::npos;
       position = issue_text.find("scalar.addcarryui", position + 1)) {
    ++addcarry_count;
  }
  EXPECT_EQ(addcarry_count, 1u) << issue_text;
  // The issuer stores the low 32 bits of each b32 argument. 7 + (2^32 - 10)
  // is 2^32 - 3 without a carry; 12 + (2^32 - 10) wraps to 2 with a carry.
  const auto low_words = [](std::vector<uint64_t> values) {
    for (uint64_t& value : values) {
      value &= 0xFFFFFFFFu;
    }
    return values;
  };
  EXPECT_EQ(low_words(EvaluateIssueArguments(function.get(), {7})),
            (std::vector<uint64_t>{0xFFFFFFFDu, 0}));
  EXPECT_EQ(low_words(EvaluateIssueArguments(function.get(), {12})),
            (std::vector<uint64_t>{2, 1}));
}

TEST(TargetCmdProgramTest, IssueScalarsRejectCountsWithTargetQueries) {
  // The count's operand chain reaches a target query, which only a bound kernel
  // can answer. The whole count therefore needs device realization; host
  // evaluation must not adopt the partially evaluable chain.
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  SourcePtr source = CreateTextSource("target_query.loom", R"(
kernel.def @rows(%x: index) {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%x, %one, %one) workgroup_size(%one, %one, %one) : index
} launch() {
  kernel.return
}

command.def public @target_query(%m: index) launch() where [range(%m, 1, 65536)] {
  %one = index.constant 1 : index
  %max_width = index.constant 64 : index
  %queried = target.subgroup.size : index
  %width = index.min %queried, %max_width : index
  %lanes = index.mul %m, %width : index
  %count = index.add %lanes, %one : index
  kernel.launch @rows[%count]() : [index]()
  command.return
}
)");
  ModulePtr module =
      DeserializeModule(context.get(), workspace.get(), source.get());
  IssueScalarProduct built =
      BuildIssueScalarProduct(workspace.get(), module.get(), "@target_query",
                              LOOMC_CMD_PROGRAM_PRODUCT_FLAG_ISSUE_SCALARS);
  // Before the fix, the parent adopted the rejected chain and host-function
  // construction failed with NOT_FOUND on the unmapped target query.
  EXPECT_EQ(built.status_code, LOOMC_STATUS_UNIMPLEMENTED);
  EXPECT_EQ(built.product, nullptr);
}

TEST(TargetCmdProgramTest, IssueScalarsAreOptIn) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  SourcePtr source = CreateTextSource("issue.loom", kIssueScalarSource);
  ModulePtr module =
      DeserializeModule(context.get(), workspace.get(), source.get());

  // Without the flag an open row count still needs an exact value.
  IssueScalarProduct open =
      BuildIssueScalarProduct(workspace.get(), module.get(), "@masked", 0);
  EXPECT_EQ(open.status_code, LOOMC_STATUS_UNIMPLEMENTED);
  EXPECT_EQ(open.product, nullptr);

  // Exact counts keep direct dispatch and need no issue function.
  IssueScalarProduct exact =
      BuildIssueScalarProduct(workspace.get(), module.get(), "@fixed",
                              LOOMC_CMD_PROGRAM_PRODUCT_FLAG_ISSUE_SCALARS);
  ASSERT_EQ(exact.status_code, LOOMC_STATUS_OK);
  ExpectSucceededResult(exact.result.get());
  ASSERT_NE(exact.product, nullptr);
  loomc_artifact_t artifact = {};
  EXPECT_FALSE(loomc_cmd_program_product_issue_artifact_at(exact.product.get(),
                                                           0, &artifact));
}

TEST(TargetCmdProgramTest, BuildsNamedRootsDirectlyFromOneMaterializedModule) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  SourcePtr source = CreateTextSource("materialized.loom", R"(
kernel.def @first() {
  %unit = index.constant 1 : index
  kernel.launch.config workgroups(%unit, %unit, %unit) workgroup_size(%unit, %unit, %unit) : index
} launch(%storage: buffer) {
  kernel.return
}

kernel.def @second() {
  %unit = index.constant 1 : index
  kernel.launch.config workgroups(%unit, %unit, %unit) workgroup_size(%unit, %unit, %unit) : index
} launch(%storage: buffer) {
  kernel.return
}

command.def @private_root() launch(%storage: buffer) {
  kernel.launch @first(%storage) : (buffer)
  command.return
}

command.def public @public_root() launch(%storage: buffer) {
  kernel.launch @first(%storage) : (buffer)
  kernel.launch @second(%storage) : (buffer)
  command.return
}
)");
  ModulePtr module =
      DeserializeModule(context.get(), workspace.get(), source.get());

  RequestCapture capture;
  const loomc_string_view_t roots[] = {
      loomc_make_cstring_view("@private_root"),
  };
  const loomc_cmd_program_module_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_CMD_PROGRAM_MODULE_OPTIONS,
      .structure_size = sizeof(options),
      .provider_name = loomc_make_cstring_view("materialized"),
      .root_symbols = roots,
      .root_symbol_count = std::size(roots),
      .flags = LOOMC_CMD_PROGRAM_PRODUCT_FLAG_INCLUDE_INPUT_EXPORTS,
      .request_sink = {.publish = CaptureRequest, .user_data = &capture},
  };
  loomc_product_t* product_raw = nullptr;
  loomc_result_t* result_raw = nullptr;
  LOOMC_ASSERT_OK(loomc_cmd_program_product_build_module(
      workspace.get(), module.get(), &options, loomc_allocator_system(),
      &product_raw, &result_raw));
  ProductPtr product(product_raw);
  ResultPtr result(result_raw);
  ExpectSucceededResult(result.get());
  EXPECT_EQ(loomc_result_artifact_count(result.get()), 0u);

  ASSERT_EQ(loomc_cmd_program_product_program_count(product.get()), 2u);
  loomc_cmd_program_t private_program = {};
  ASSERT_TRUE(
      loomc_cmd_program_product_program_at(product.get(), 0, &private_program));
  EXPECT_EQ(ToString(private_program.symbol), "private_root");
  EXPECT_EQ(private_program.entry_requirement_count, 1u);
  loomc_cmd_program_t public_program = {};
  ASSERT_TRUE(
      loomc_cmd_program_product_program_at(product.get(), 1, &public_program));
  EXPECT_EQ(ToString(public_program.symbol), "public_root");
  EXPECT_EQ(public_program.entry_requirement_count, 2u);
  EXPECT_EQ(capture.requests.size(), 2u);

  auto listing_options = options;
  listing_options.artifact_flags = LOOMC_EMIT_ARTIFACT_FLAG_TARGET_LISTING;
  LOOMC_ASSERT_OK(loomc_cmd_program_product_build_module(
      workspace.get(), module.get(), &listing_options, loomc_allocator_system(),
      &product_raw, &result_raw));
  ProductPtr listing_product(product_raw);
  ResultPtr listing_result(result_raw);
  ExpectSucceededResult(listing_result.get());
  ASSERT_EQ(loomc_result_artifact_count(listing_result.get()), 1u);
  const loomc_artifact_t* listing =
      loomc_result_artifact_at(listing_result.get(), 0);
  EXPECT_EQ(listing->kind, LOOMC_ARTIFACT_KIND_TEXT);
  EXPECT_EQ(ToString(listing->format),
            LOOMC_ARTIFACT_FORMAT_CMD_PROGRAM_LISTING);
  EXPECT_EQ(ToString(listing->identifier), "command-program.listing");
  const std::string listing_text = ToString(listing->contents);
  EXPECT_FALSE(listing_text.empty());
  ASSERT_EQ(loomc_product_artifact_count(listing_product.get()), 2u);
  for (loomc_host_size_t i = 0; i < 2; ++i) {
    EXPECT_EQ(
        ToString(loomc_product_artifact_at(product.get(), i)->contents),
        ToString(
            loomc_product_artifact_at(listing_product.get(), i)->contents));
  }
  EXPECT_EQ(capture.requests.size(), 4u);

  listing_options.artifact_flags = 1u << 31;
  LOOMC_EXPECT_STATUS_IS(
      LOOMC_STATUS_INVALID_ARGUMENT,
      loomc_cmd_program_product_build_module(
          workspace.get(), module.get(), &listing_options,
          loomc_allocator_system(), &product_raw, &result_raw));
  EXPECT_EQ(product_raw, nullptr);
  EXPECT_EQ(result_raw, nullptr);

  module.reset();
  source.reset();
  workspace.reset();
  context.reset();
  listing_product.reset();
  EXPECT_EQ(ToString(listing->contents), listing_text);
  const std::string image_contents =
      ToString(private_program.artifact.contents);
  EXPECT_FALSE(image_contents.empty());
  loomc_byte_sequence_retain(private_program.artifact.contents);
  ByteSequencePtr retained_image(private_program.artifact.contents);
  loomc_byte_span_t image_span = {};
  ASSERT_TRUE(loomc_byte_sequence_try_get_contiguous_span(retained_image.get(),
                                                          &image_span));
  product.reset();
  EXPECT_EQ(std::string(reinterpret_cast<const char*>(image_span.data),
                        image_span.data_length),
            image_contents);
}

TEST(TargetCmdProgramTest,
     ComposesMixedProvidersAndPublishesDurableKernelRequests) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();

  SourcePtr requester_source = CreateTextSource("requester.loom", R"(
template.decl @request.schedule(%size: index)

kernel.def @classified() {
  %unit = index.constant 1 : index
  kernel.launch.config workgroups(%unit, %unit, %unit) workgroup_size(%unit, %unit, %unit) : index
} launch(%size: index, %storage: buffer) {
  template.apply<@request.schedule>(%size) : (index)
  kernel.return
}

kernel.entry.decl @external(%storage: buffer)

command.def public @public_root() launch(%storage: buffer) {
  %small = index.constant 64 : index
  %large = index.constant 256 : index
  %unit = index.constant 1 : index
  kernel.launch @classified(%small, %storage) : (index, buffer)
  kernel.launch @classified(%large, %storage) : (index, buffer)
  kernel.dispatch @external[%unit](%storage) : [index](buffer)
  command.return
}

command.def @private_root() launch(%storage: buffer) {
  %small = index.constant 64 : index
  kernel.launch @classified(%small, %storage) : (index, buffer)
  command.return
}
)");
  SourcePtr kernel_text_source = CreateTextSource("large_schedule.loom", R"(
template.decl @request.schedule(%size: index)

template.def<@request.schedule> priority(10) @large(%size: index) where [ge(%size, 128)] {
  template.return
}
)");
  ModulePtr kernel_module = DeserializeModule(context.get(), workspace.get(),
                                              kernel_text_source.get());
  SourcePtr kernel_bytecode =
      SerializeModuleToBytecode(kernel_module.get(), "large_schedule.loombc");

  SourcePtr schedule_source = CreateTextSource("schedule.loom", R"(
template.decl @request.schedule(%size: index)

template.def<@request.schedule> priority(1) @small(%size: index) {
  template.return
}
)");

  BuilderPtr builder = CreateIndexBuilder(context.get());
  loomc_link_index_source_options_t requester_options = {
      .provider_name = loomc_make_cstring_view("requester"),
      .role = LOOMC_LINK_PROVIDER_ROLE_INPUT,
  };
  loomc_link_index_source_slot_t requester_slot = {};
  LOOMC_ASSERT_OK(
      loomc_link_index_builder_add_source(builder.get(), requester_source.get(),
                                          &requester_options, &requester_slot));
  loomc_link_index_source_options_t schedule_options = {
      .provider_name = loomc_make_cstring_view("schedule"),
      .role = LOOMC_LINK_PROVIDER_ROLE_LIBRARY,
  };
  LOOMC_ASSERT_OK(loomc_link_index_builder_add_source(
      builder.get(), schedule_source.get(), &schedule_options, nullptr));
  loomc_link_index_source_options_t kernel_options = {
      .provider_name = loomc_make_cstring_view("kernel"),
      .role = LOOMC_LINK_PROVIDER_ROLE_LIBRARY,
  };
  LOOMC_ASSERT_OK(loomc_link_index_builder_add_source(
      builder.get(), kernel_bytecode.get(), &kernel_options, nullptr));
  LinkIndexPtr link_index = FinishIndex(builder.get());
  CommandCompilerPtr command_compiler = CreateCommandCompiler(link_index.get());
  builder.reset();

  loomc_link_index_provider_t requester_provider = {};
  ASSERT_TRUE(loomc_link_index_provider_at(
      link_index.get(), requester_slot.ordinal, &requester_provider));
  ASSERT_EQ(requester_provider.module_count, 1u);
  loomc_link_index_module_t requester_index_module = {};
  ASSERT_TRUE(loomc_link_index_module_at(
      link_index.get(), requester_provider.module_start_ordinal,
      &requester_index_module));
  loomc_link_index_symbol_t private_root = {};
  ASSERT_TRUE(loomc_link_index_lookup_private(
      link_index.get(), &requester_index_module,
      loomc_make_cstring_view("private_root"), &private_root));
  loomc_link_index_symbol_t public_root = {};
  ASSERT_TRUE(loomc_link_index_lookup_global(
      link_index.get(), loomc_make_cstring_view("public_root"), &public_root));

  RequestCapture capture;
  const loomc_host_size_t explicit_roots[] = {private_root.ordinal};
  loomc_cmd_program_product_options_t product_options = {
      .type = LOOMC_STRUCTURE_TYPE_CMD_PROGRAM_PRODUCT_OPTIONS,
      .structure_size = sizeof(product_options),
      .next = nullptr,
      .compiler = command_compiler.get(),
      .root_symbol_ordinals = explicit_roots,
      .root_symbol_count = std::size(explicit_roots),
      .flags = LOOMC_CMD_PROGRAM_PRODUCT_FLAG_INCLUDE_INPUT_EXPORTS,
      .artifact_flags = LOOMC_EMIT_ARTIFACT_FLAG_TARGET_LISTING,
      .config =
          {
              .json_object = loomc_make_cstring_view(
                  R"({"unused":{"value":"not a typed Loom value"}})"),
          },
      .request_sink =
          {
              .publish = CaptureRequest,
              .user_data = &capture,
          },
  };
  loomc_product_t* product = nullptr;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_cmd_program_product_build(
      workspace.get(), &product_options, loomc_allocator_system(), &product,
      &result);
  LOOMC_ASSERT_OK(status);
  ProductPtr product_ptr(product);
  ResultPtr result_ptr(result);
  ExpectSucceededResult(result_ptr.get());
  ASSERT_TRUE(result_ptr && loomc_result_succeeded(result_ptr.get()));
  ASSERT_EQ(loomc_result_artifact_count(result_ptr.get()), 1u);
  const loomc_artifact_t* listing =
      loomc_result_artifact_at(result_ptr.get(), 0);
  EXPECT_EQ(ToString(listing->format),
            LOOMC_ARTIFACT_FORMAT_CMD_PROGRAM_LISTING);
  const std::string listing_text = ToString(listing->contents);
  EXPECT_FALSE(listing_text.empty());

  EXPECT_EQ(loomc_product_descriptor(product_ptr.get()),
            loomc_cmd_program_product_descriptor());
  EXPECT_EQ(loomc_product_artifact_count(product_ptr.get()), 2u);
  EXPECT_EQ(loomc_product_export_count(product_ptr.get()), 2u);
  EXPECT_EQ(loomc_product_requirement_count(product_ptr.get()), 3u);
  ASSERT_EQ(loomc_cmd_program_product_program_count(product_ptr.get()), 2u);
  loomc_cmd_program_t private_program = {};
  ASSERT_TRUE(loomc_cmd_program_product_program_at(product_ptr.get(), 0,
                                                   &private_program));
  EXPECT_EQ(ToString(private_program.symbol), "private_root");
  EXPECT_EQ(private_program.artifact.kind, LOOMC_ARTIFACT_KIND_EXECUTABLE);
  EXPECT_EQ(ToString(private_program.artifact.format),
            LOOMC_ARTIFACT_FORMAT_CMD_PROGRAM);
  EXPECT_EQ(ToString(private_program.artifact.identifier), "private_root");
  EXPECT_GT(loomc_byte_sequence_length(private_program.artifact.contents), 0u);
  EXPECT_EQ(private_program.entry_requirement_count, 1u);
  const loomc_artifact_t* private_artifact =
      loomc_product_artifact_at(product_ptr.get(), 0);
  ASSERT_NE(private_artifact, nullptr);
  EXPECT_EQ(private_artifact->contents, private_program.artifact.contents);

  loomc_cmd_program_t public_program = {};
  ASSERT_TRUE(loomc_cmd_program_product_program_at(product_ptr.get(), 1,
                                                   &public_program));
  EXPECT_EQ(ToString(public_program.symbol), "public_root");
  EXPECT_GT(loomc_byte_sequence_length(public_program.artifact.contents), 0u);
  EXPECT_EQ(public_program.entry_requirement_count, 3u);

  ASSERT_EQ(capture.requests.size(), 2u);
  std::vector<loomc_requirement_ordinal_t> request_requirement_ordinals;
  for (const RequestPtr& request : capture.requests) {
    ASSERT_NE(request, nullptr);
    EXPECT_EQ(loomc_request_root_count(request.get()), 1u);
    EXPECT_EQ(loomc_request_binding_count(request.get()), 1u);
    loomc_request_binding_t binding = {};
    ASSERT_TRUE(loomc_request_binding_at(request.get(), 0, &binding));
    EXPECT_EQ(binding.root_ordinal, 0u);
    request_requirement_ordinals.push_back(binding.requirement_ordinal);
    loomc_source_t* request_source = loomc_request_source(request.get());
    ASSERT_NE(request_source, nullptr);
    EXPECT_EQ(loomc_source_format(request_source),
              LOOMC_SOURCE_FORMAT_BYTECODE);
  }

  ASSERT_EQ(
      loomc_cmd_program_product_entry_requirement_count(product_ptr.get()), 3u);
  loomc_host_size_t classified_requirement_count = 0;
  loomc_host_size_t external_requirement_count = 0;
  for (loomc_host_size_t i = 0; i < 3; ++i) {
    loomc_cmd_entry_requirement_t requirement = {};
    ASSERT_TRUE(loomc_cmd_program_product_entry_requirement_at(
        product_ptr.get(), i, &requirement));
    if (ToString(requirement.symbol) == "classified") {
      ++classified_requirement_count;
    } else {
      ++external_requirement_count;
      EXPECT_EQ(ToString(requirement.symbol), "external");
    }
  }
  EXPECT_EQ(classified_requirement_count, 2u);
  EXPECT_EQ(external_requirement_count, 1u);
  std::sort(request_requirement_ordinals.begin(),
            request_requirement_ordinals.end());
  EXPECT_EQ(request_requirement_ordinals,
            (std::vector<loomc_requirement_ordinal_t>{0, 1}));

  const loomc_host_size_t repeated_roots[] = {
      public_root.ordinal,
      public_root.ordinal,
  };
  product_options.root_symbol_ordinals = repeated_roots;
  product_options.root_symbol_count = std::size(repeated_roots);
  product_options.flags = 0;
  product_options.request_sink = {};
  loomc_product_t* repeated_product = nullptr;
  loomc_result_t* repeated_result = nullptr;
  LOOMC_ASSERT_OK(loomc_cmd_program_product_build(
      workspace.get(), &product_options, loomc_allocator_system(),
      &repeated_product, &repeated_result));
  ProductPtr repeated_product_ptr(repeated_product);
  ResultPtr repeated_result_ptr(repeated_result);
  ExpectSucceededResult(repeated_result_ptr.get());
  ASSERT_EQ(loomc_cmd_program_product_program_count(repeated_product_ptr.get()),
            2u);
  loomc_cmd_program_t repeated_programs[2] = {};
  ASSERT_TRUE(loomc_cmd_program_product_program_at(repeated_product_ptr.get(),
                                                   0, &repeated_programs[0]));
  ASSERT_TRUE(loomc_cmd_program_product_program_at(repeated_product_ptr.get(),
                                                   1, &repeated_programs[1]));
  EXPECT_EQ(ToString(repeated_programs[0].symbol), "public_root");
  EXPECT_EQ(ToString(repeated_programs[1].symbol), "public_root");
  EXPECT_EQ(ToString(repeated_programs[0].artifact.contents),
            ToString(repeated_programs[1].artifact.contents));

  RejectRequestState reject_state;
  const loomc_host_size_t public_roots[] = {public_root.ordinal};
  product_options.root_symbol_ordinals = public_roots;
  product_options.root_symbol_count = std::size(public_roots);
  product_options.flags = 0;
  product_options.request_sink = {
      .publish = RejectRequest,
      .user_data = &reject_state,
  };
  for (const char* invalid_json :
       {"[1]", R"({"unused":1,"@unused":2})", R"({"unused":""})"}) {
    SCOPED_TRACE(invalid_json);
    product_options.config.json_object = loomc_make_cstring_view(invalid_json);
    loomc_product_t* invalid_product = nullptr;
    loomc_result_t* invalid_result = nullptr;
    LOOMC_ASSERT_OK(loomc_cmd_program_product_build(
        workspace.get(), &product_options, loomc_allocator_system(),
        &invalid_product, &invalid_result));
    ProductPtr invalid_product_ptr(invalid_product);
    ResultPtr invalid_result_ptr(invalid_result);
    EXPECT_EQ(invalid_product, nullptr);
    ASSERT_NE(invalid_result, nullptr);
    EXPECT_FALSE(loomc_result_succeeded(invalid_result));
    ASSERT_EQ(loomc_result_diagnostic_count(invalid_result), 1u);
    EXPECT_EQ(ToString(loomc_result_diagnostic_at(invalid_result, 0)->code),
              "CONFIG/INVALID");
    EXPECT_EQ(reject_state.publish_count, 0u);
  }
  product_options.config = {};
  product = reinterpret_cast<loomc_product_t*>(0x1);
  result = reinterpret_cast<loomc_result_t*>(0x1);
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_ABORTED,
                         loomc_cmd_program_product_build(
                             workspace.get(), &product_options,
                             loomc_allocator_system(), &product, &result));
  EXPECT_EQ(product, nullptr);
  EXPECT_EQ(result, nullptr);
  EXPECT_EQ(reject_state.publish_count, 1u);

  command_compiler.reset();
  link_index.reset();
  kernel_module.reset();
  requester_source.reset();
  kernel_text_source.reset();
  kernel_bytecode.reset();
  schedule_source.reset();
  workspace.reset();
  context.reset();

  EXPECT_EQ(ToString(listing->contents), listing_text);

  ContextPtr restored_context = CreateContext();
  for (const RequestPtr& request : capture.requests) {
    loomc_request_root_t root = {};
    ASSERT_TRUE(loomc_request_root_at(request.get(), 0, &root));
    BuilderPtr restored_builder = CreateIndexBuilder(restored_context.get());
    loomc_link_index_source_options_t options = {
        .provider_name = loomc_make_cstring_view("restored_request"),
        .role = LOOMC_LINK_PROVIDER_ROLE_INPUT,
    };
    LOOMC_ASSERT_OK(loomc_link_index_builder_add_source(
        restored_builder.get(), loomc_request_source(request.get()), &options,
        nullptr));
    LinkIndexPtr restored_index = FinishIndex(restored_builder.get());
    loomc_link_index_provider_t provider = {};
    ASSERT_TRUE(
        loomc_link_index_provider_at(restored_index.get(), 0, &provider));
    ASSERT_LT(root.module_ordinal, provider.module_count);
    loomc_link_index_module_t module = {};
    ASSERT_TRUE(loomc_link_index_module_at(
        restored_index.get(),
        provider.module_start_ordinal + root.module_ordinal, &module));
    ASSERT_LT(root.symbol_ordinal, module.symbol_count);
    loomc_link_index_symbol_t symbol = {};
    ASSERT_TRUE(loomc_link_index_symbol_at(
        restored_index.get(), module.symbol_start_ordinal + root.symbol_ordinal,
        &symbol));
    EXPECT_EQ(ToString(symbol.name), "classified");
  }

  EXPECT_EQ(ToString(private_program.symbol), "private_root");
  EXPECT_GT(loomc_byte_sequence_length(private_program.artifact.contents), 0u);
  const std::string image_contents =
      ToString(private_program.artifact.contents);
  loomc_byte_sequence_retain(private_program.artifact.contents);
  ByteSequencePtr retained_image(private_program.artifact.contents);
  loomc_byte_span_t image_span = {};
  ASSERT_TRUE(loomc_byte_sequence_try_get_contiguous_span(retained_image.get(),
                                                          &image_span));
  product_ptr.reset();
  EXPECT_EQ(std::string(reinterpret_cast<const char*>(image_span.data),
                        image_span.data_length),
            image_contents);
}

TEST(TargetCmdProgramTest,
     DiagnosesUnresolvedConfigurationHelpersBeforePublishingRequests) {
  for (bool export_helper : {false, true}) {
    SCOPED_TRACE(export_helper);
    ContextPtr context = CreateContext();
    WorkspacePtr workspace = CreateWorkspace();
    const char* helper_definition =
        export_helper
            ? "func.def public pure inline @group_count() -> (index) {\n"
            : "func.def pure inline @group_count() -> (index) {\n";
    std::string helper_text = helper_definition;
    helper_text += R"(
  %count = index.constant 4 : index
  func.return %count : index
}
)";
    SourcePtr helper_source =
        CreateTextSource("helper.loom", helper_text.c_str());
    SourcePtr kernel_source = CreateTextSource("kernel.loom", R"(
func.decl pure @group_count() -> (index)

kernel.def @configured() {
  %one = index.constant 1 : index
  %count = func.call pure @group_count() : () -> (index)
  kernel.launch.config workgroups(%one, %count, %one) workgroup_size(%one, %one, %one) : index
} launch() {
  kernel.return
}
)");
    SourcePtr command_source = CreateTextSource("command.loom", R"(
kernel.decl @configured() launch()
kernel.entry.decl @external()

command.def public @entry() launch() {
  %one = index.constant 1 : index
  kernel.launch @configured() : ()
  kernel.dispatch @external[%one]() : [index]()
  command.return
}
)");

    BuilderPtr builder = CreateIndexBuilder(context.get());
    const auto add_library = [&](const char* name, loomc_source_t* source) {
      const loomc_link_index_source_options_t source_options = {
          .provider_name = loomc_make_cstring_view(name),
          .role = LOOMC_LINK_PROVIDER_ROLE_LIBRARY,
      };
      LOOMC_ASSERT_OK(loomc_link_index_builder_add_source(
          builder.get(), source, &source_options, nullptr));
    };
    add_library("helper", helper_source.get());
    add_library("kernel", kernel_source.get());
    add_library("command", command_source.get());
    LinkIndexPtr index = FinishIndex(builder.get());
    CommandCompilerPtr command_compiler = CreateCommandCompiler(index.get());

    loomc_link_index_symbol_t entry = {};
    ASSERT_TRUE(loomc_link_index_lookup_global(
        index.get(), loomc_make_cstring_view("entry"), &entry));
    const loomc_host_size_t root_symbol_ordinals[] = {entry.ordinal};
    RequestCapture capture;
    const loomc_cmd_program_product_options_t options = {
        .type = LOOMC_STRUCTURE_TYPE_CMD_PROGRAM_PRODUCT_OPTIONS,
        .structure_size = sizeof(options),
        .compiler = command_compiler.get(),
        .root_symbol_ordinals = root_symbol_ordinals,
        .root_symbol_count = std::size(root_symbol_ordinals),
        .request_sink = {.publish = CaptureRequest, .user_data = &capture},
    };
    loomc_product_t* product_raw = nullptr;
    loomc_result_t* result_raw = nullptr;
    LOOMC_ASSERT_OK(loomc_cmd_program_product_build(workspace.get(), &options,
                                                    loomc_allocator_system(),
                                                    &product_raw, &result_raw));
    ProductPtr product(product_raw);
    ResultPtr result(result_raw);
    ASSERT_NE(result, nullptr);

    if (export_helper) {
      ExpectSucceededResult(result.get());
      ASSERT_NE(product, nullptr);
      EXPECT_EQ(loomc_cmd_program_product_program_count(product.get()), 1u);
      EXPECT_EQ(
          loomc_cmd_program_product_entry_requirement_count(product.get()), 2u);
      EXPECT_EQ(capture.requests.size(), 1u);
    } else {
      EXPECT_EQ(product, nullptr);
      EXPECT_FALSE(loomc_result_succeeded(result.get()));
      EXPECT_TRUE(capture.requests.empty());
      ASSERT_EQ(loomc_result_diagnostic_count(result.get()), 1u);
      const loomc_diagnostic_t* diagnostic =
          loomc_result_diagnostic_at(result.get(), 0);
      EXPECT_EQ(ToString(diagnostic->code), "SYMBOL/002");
      EXPECT_NE(ToString(diagnostic->message).find("@group_count"),
                std::string::npos);
      ASSERT_NE(diagnostic->range.source, nullptr);
      EXPECT_EQ(ToString(loomc_source_identifier(diagnostic->range.source)),
                "kernel.loom");
      EXPECT_GT(diagnostic->range.start_line, 0u);
    }
  }
}

TEST(TargetCmdProgramTest, PublishesOwnedPipelineSpecializations) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  SourcePtr source = CreateTextSource("staged_pipeline.loom", R"(
func.decl @consume(%width: index, %parameters: view<[%width]xi8>, %pattern: vector<[%width]xi32>)
pipeline.def<kernel> @resident(%pattern: vector<[%width]xi32>, %width: index) run(%parameters: view<[%width]xi8>, %output: buffer) where [multiple_of(%width, 16)] {
  func.call @consume(%width, %parameters, %pattern) : (index, view<[%width]xi8>, vector<[%width]xi32>)
  pipeline.finish
}
command.def public @embed() launch(%checkpoint: buffer, %output: buffer) {
  %small = index.constant 64 : index
  %large = index.constant 128 : index
  %zero = index.constant 0 : index
  %pattern_small = vector.splati 7 : vector<[%small]xi32>
  %pattern_large = vector.splati 9 : vector<[%large]xi32>
  %pattern_empty = vector.splati 0 : vector<[%zero]xi32>
  %parameters_empty = command.parameter %checkpoint, "empty" : view<[%zero]xi8>
  %parameters_small = command.parameter %checkpoint, "small" : view<[%small]xi8>
  %parameters_large = command.parameter %checkpoint, "large" : view<[%large]xi8>
  kernel.launch @resident[%pattern_small, %small](%parameters_small, %output) : [vector<[%small]xi32>, index](view<[%small]xi8>, buffer)
  kernel.launch @resident[%pattern_large, %large](%parameters_large, %output) : [vector<[%large]xi32>, index](view<[%large]xi8>, buffer)
  kernel.launch @resident[%pattern_small, %small](%parameters_small, %output) : [vector<[%small]xi32>, index](view<[%small]xi8>, buffer)
  kernel.launch @resident[%pattern_empty, %zero](%parameters_empty, %output) : [vector<[%zero]xi32>, index](view<[%zero]xi8>, buffer)
  command.return
}
)");
  BuilderPtr builder = CreateIndexBuilder(context.get());
  loomc_link_index_source_options_t source_options = {
      .provider_name = loomc_make_cstring_view("model"),
      .role = LOOMC_LINK_PROVIDER_ROLE_INPUT,
  };
  LOOMC_ASSERT_OK(loomc_link_index_builder_add_source(
      builder.get(), source.get(), &source_options, nullptr));
  LinkIndexPtr index = FinishIndex(builder.get());
  CommandCompilerPtr command_compiler = CreateCommandCompiler(index.get());
  RequestCapture capture;
  loomc_cmd_program_product_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_CMD_PROGRAM_PRODUCT_OPTIONS,
      .structure_size = sizeof(options),
      .compiler = command_compiler.get(),
      .flags = LOOMC_CMD_PROGRAM_PRODUCT_FLAG_INCLUDE_INPUT_EXPORTS,
      .request_sink = {.publish = CaptureRequest, .user_data = &capture},
  };
  loomc_product_t* product_raw = nullptr;
  loomc_result_t* result_raw = nullptr;
  LOOMC_ASSERT_OK(loomc_cmd_program_product_build(workspace.get(), &options,
                                                  loomc_allocator_system(),
                                                  &product_raw, &result_raw));
  ProductPtr product(product_raw);
  ResultPtr result(result_raw);
  ExpectSucceededResult(result.get());
  ASSERT_TRUE(result && loomc_result_succeeded(result.get()));
  // Equal staged tuples share a request; distinct widths and literals do not.
  ASSERT_EQ(capture.requests.size(), 3u);
  EXPECT_EQ(loomc_cmd_program_product_program_count(product.get()), 1u);
  EXPECT_EQ(loomc_cmd_program_product_entry_requirement_count(product.get()),
            3u);
  // An external binding cannot encode the staged tuple by symbol name alone.
  options.request_sink = {};
  loomc_product_t* unpublished_product = nullptr;
  loomc_result_t* unpublished_result = nullptr;
  LOOMC_EXPECT_STATUS_IS(
      LOOMC_STATUS_FAILED_PRECONDITION,
      loomc_cmd_program_product_build(
          workspace.get(), &options, loomc_allocator_system(),
          &unpublished_product, &unpublished_result));
  EXPECT_EQ(unpublished_product, nullptr);
  EXPECT_EQ(unpublished_result, nullptr);
  result.reset();
  product.reset();
  command_compiler.reset();
  index.reset();
  builder.reset();
  source.reset();
  workspace.reset();
  context.reset();

  // Requests retain their specialized source after every source owner is
  // destroyed, including the originating workspace and context.
  ContextPtr restored_context = CreateContext();
  WorkspacePtr restored_workspace = CreateWorkspace();
  std::vector<std::string> sources;
  for (const RequestPtr& request : capture.requests) {
    ModulePtr module =
        DeserializeModule(restored_context.get(), restored_workspace.get(),
                          loomc_request_source(request.get()));
    ASSERT_NE(module, nullptr);
    loomc_module_interop_view_t view = {};
    loomc_result_t* verification_raw = nullptr;
    LOOMC_ASSERT_OK(loomc_module_get_interop_view(
        module.get(), loomc_allocator_system(), &view, &verification_raw));
    ResultPtr verification(verification_raw);
    ExpectSucceededResult(verification.get());
    ASSERT_TRUE(loomc_result_succeeded(verification.get()));
    loomc_module_serialize_options_t serialize_options = {
        .type = LOOMC_STRUCTURE_TYPE_MODULE_SERIALIZE_OPTIONS,
        .structure_size = sizeof(serialize_options),
        .format = LOOMC_SOURCE_FORMAT_TEXT,
    };
    loomc_source_t* text = nullptr;
    LOOMC_ASSERT_OK(loomc_module_serialize_to_source(
        module.get(), &serialize_options, loomc_allocator_system(), &text));
    SourcePtr text_source(text);
    const loomc_byte_span_t contents = loomc_source_contents(text_source.get());
    sources.emplace_back(reinterpret_cast<const char*>(contents.data),
                         contents.data_length);
  }
  EXPECT_NE(sources[0], sources[1]);
  EXPECT_NE(sources[0].find("run(%parameters: view<64xi8>, %output: buffer)"),
            std::string::npos)
      << sources[0];
  EXPECT_NE(sources[1].find("run(%parameters: view<128xi8>, %output: buffer)"),
            std::string::npos)
      << sources[1];
  EXPECT_NE(sources[2].find("run(%parameters: view<0xi8>, %output: buffer)"),
            std::string::npos)
      << sources[2];
}

TEST(TargetCmdProgramTest, RejectsUnresolvedPipelineSpecializations) {
  for (int scenario = 0; scenario < 3; ++scenario) {
    SCOPED_TRACE(scenario);
    ContextPtr context = CreateContext();
    WorkspacePtr workspace = CreateWorkspace();
    const std::string declaration =
        scenario == 2 ? "pipeline.decl<kernel> @resident(%width: index) "
                        "run(%output: buffer)\n"
                      : "pipeline.def<kernel> @resident(%width: index) "
                        "run(%output: buffer) "
                        "where [ge(%width, 64)] { pipeline.finish }\n";
    const std::string command =
        scenario == 0
            ? "command.def public @embed(%width: index) "
              "launch(%output: buffer) {\n"
            : "command.def public @embed() launch(%output: buffer) {\n"
              "%width = index.constant " +
                  std::string(scenario == 1 ? "63" : "64") + " : index\n";
    const std::string text = declaration + command +
                             "kernel.launch @resident[%width](%output) : "
                             "[index](buffer)\ncommand.return\n}\n";
    SourcePtr source =
        CreateTextSource("unresolved_pipeline.loom", text.c_str());
    BuilderPtr builder = CreateIndexBuilder(context.get());
    loomc_link_index_source_options_t source_options = {
        .provider_name = loomc_make_cstring_view("model"),
        .role = LOOMC_LINK_PROVIDER_ROLE_INPUT,
    };
    LOOMC_ASSERT_OK(loomc_link_index_builder_add_source(
        builder.get(), source.get(), &source_options, nullptr));
    LinkIndexPtr index = FinishIndex(builder.get());
    CommandCompilerPtr command_compiler = CreateCommandCompiler(index.get());
    RequestCapture capture;
    loomc_cmd_program_product_options_t options = {
        .type = LOOMC_STRUCTURE_TYPE_CMD_PROGRAM_PRODUCT_OPTIONS,
        .structure_size = sizeof(options),
        .compiler = command_compiler.get(),
        .flags = LOOMC_CMD_PROGRAM_PRODUCT_FLAG_INCLUDE_INPUT_EXPORTS,
        .request_sink = {.publish = CaptureRequest, .user_data = &capture},
    };
    loomc_product_t* product = nullptr;
    loomc_result_t* result = nullptr;
    LOOMC_EXPECT_STATUS_IS(scenario == 2 ? LOOMC_STATUS_FAILED_PRECONDITION
                                         : LOOMC_STATUS_INVALID_ARGUMENT,
                           loomc_cmd_program_product_build(
                               workspace.get(), &options,
                               loomc_allocator_system(), &product, &result));
    EXPECT_EQ(product, nullptr);
    EXPECT_EQ(result, nullptr);
    EXPECT_TRUE(capture.requests.empty());
  }
}

TEST(TargetCmdProgramTest, VerifiesLinkedSourcesBeforePublishingRequests) {
  struct InvalidLaunch {
    // Authored invocation crossing the public source boundary.
    const char* source;
    // Structured verifier identity retained in the public result.
    const char* diagnostic_code;
  };
  const InvalidLaunch launches[] = {
      {"kernel.launch @resident(%width, %output) : (index, buffer)",
       "STRUCTURE/013"},
      {"kernel.launch @resident[%width, %width](%output) : "
       "[index, index](buffer)",
       "STRUCTURE/013"},
      {"kernel.launch @resident[%value](%output) : [f32](buffer)", "TYPE/001"},
      {"kernel.launch @resident[%width]() : [index]()", "STRUCTURE/013"},
      {"kernel.launch @resident[%width](%output, %output) : "
       "[index](buffer, buffer)",
       "STRUCTURE/013"},
      {"kernel.launch @resident[%width](%value) : [index](f32)", "TYPE/001"},
      {"kernel.launch @ordinary(%output) : (buffer)", "STRUCTURE/013"},
      {"kernel.launch @ordinary[%value](%output) : [f32](buffer)", "TYPE/001"},
      {"kernel.launch @ordinary[%width]() : [index]()", "STRUCTURE/013"},
      {"kernel.launch @ordinary[%width](%value) : [index](f32)", "TYPE/001"},
  };
  for (const auto& launch : launches) {
    SCOPED_TRACE(launch.source);
    for (bool bytecode : {false, true}) {
      SCOPED_TRACE(bytecode);
      ContextPtr context = CreateContext();
      WorkspacePtr workspace = CreateWorkspace();
      std::string text = R"(
pipeline.def<kernel> @resident(%width: index) run(%output: view<4xf32>) {
  pipeline.finish
}
kernel.def @ordinary(%width: index) {
  %unit = index.constant 1 : index
  kernel.launch.config workgroups(%width, %unit, %unit) workgroup_size(%unit, %unit, %unit) : index
} launch(%output: buffer) {
  kernel.return
}
command.def public @embed() launch(%output: buffer) {
  %width = index.constant 64 : index
  %value = scalar.constant 1.0 : f32
)";
      text += launch.source;
      text += "\ncommand.return\n}\n";
      SourcePtr source = CreateTextSource("invalid_launch.loom", text.c_str());
      if (bytecode) {
        ModulePtr module =
            DeserializeModule(context.get(), workspace.get(), source.get());
        source =
            SerializeModuleToBytecode(module.get(), "invalid_launch.loombc");
      }
      BuilderPtr builder = CreateIndexBuilder(context.get());
      loomc_link_index_source_options_t source_options = {
          .provider_name = loomc_make_cstring_view("model"),
          .role = LOOMC_LINK_PROVIDER_ROLE_INPUT,
      };
      LOOMC_ASSERT_OK(loomc_link_index_builder_add_source(
          builder.get(), source.get(), &source_options, nullptr));
      LinkIndexPtr index = FinishIndex(builder.get());
      CommandCompilerPtr command_compiler = CreateCommandCompiler(index.get());
      for (bool publish : {false, true}) {
        SCOPED_TRACE(publish);
        RequestCapture capture;
        loomc_cmd_program_product_options_t options = {
            .type = LOOMC_STRUCTURE_TYPE_CMD_PROGRAM_PRODUCT_OPTIONS,
            .structure_size = sizeof(options),
            .compiler = command_compiler.get(),
            .flags = LOOMC_CMD_PROGRAM_PRODUCT_FLAG_INCLUDE_INPUT_EXPORTS,
        };
        if (publish) {
          options.request_sink = {
              .publish = CaptureRequest,
              .user_data = &capture,
          };
        }
        loomc_product_t* product_raw = nullptr;
        loomc_result_t* result_raw = nullptr;
        LOOMC_ASSERT_OK(loomc_cmd_program_product_build(
            workspace.get(), &options, loomc_allocator_system(), &product_raw,
            &result_raw));
        ProductPtr product(product_raw);
        ResultPtr result(result_raw);
        EXPECT_EQ(product, nullptr);
        ASSERT_NE(result, nullptr);
        EXPECT_FALSE(loomc_result_succeeded(result.get()));
        EXPECT_TRUE(capture.requests.empty());
        ASSERT_GT(loomc_result_diagnostic_count(result.get()), 0u);
        const loomc_diagnostic_t* diagnostic =
            loomc_result_diagnostic_at(result.get(), 0);
        EXPECT_EQ(ToString(diagnostic->code), launch.diagnostic_code);
        ASSERT_NE(diagnostic->range.source, nullptr);
        EXPECT_EQ(ToString(loomc_source_identifier(diagnostic->range.source)),
                  "invalid_launch.loom");
        EXPECT_GT(diagnostic->range.start_line, 0u);
        EXPECT_GT(diagnostic->related_location_count, 0u);
      }
    }
  }
}

}  // namespace
