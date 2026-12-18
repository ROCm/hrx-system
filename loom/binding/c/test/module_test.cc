// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loomc/module.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "iree/testing/gtest.h"
#include "loom/binding/c/test/testdata/diagnostic_types/diagnostic_type_testdata.h"
#include "loomc/compile.h"
#include "loomc/context.h"
#include "loomc/diagnostic.h"
#include "loomc/link_index.h"
#include "loomc/result.h"
#include "loomc/source.h"
#include "module.h"
#include "test/util.h"

namespace {

using loomc::testing::HandlePtr;

using ContextPtr = HandlePtr<loomc_context_t, loomc_context_release>;

using SourcePtr = HandlePtr<loomc_source_t, loomc_source_release>;

using WorkspacePtr = HandlePtr<loomc_workspace_t, loomc_workspace_release>;

using ModulePtr = HandlePtr<loomc_module_t, loomc_module_release>;

using ResultPtr = HandlePtr<loomc_result_t, loomc_result_release>;

struct TrackedAllocator {
  // Successful allocation requests, including reallocations.
  std::atomic<size_t> allocations = 0;
  // Allocations still owned by objects using this allocator.
  std::atomic<size_t> live_allocations = 0;
  // Allocation request ordinal, including failed requests.
  std::atomic<size_t> requests = 0;
  // Allocation request to reject; SIZE_MAX leaves every request enabled.
  std::atomic<size_t> fail_on = SIZE_MAX;

  loomc_allocator_t allocator() {
    return {
        .self = this,
        .ctl = [](void* self, loomc_allocator_command_t command,
                  const void* params, void** inout_ptr) -> loomc_status_t {
          auto& tracking = *static_cast<TrackedAllocator*>(self);
          if (command != LOOMC_ALLOCATOR_COMMAND_FREE &&
              tracking.requests.fetch_add(1) == tracking.fail_on.load()) {
            return loomc_status_from_code(LOOMC_STATUS_RESOURCE_EXHAUSTED);
          }
          const bool was_allocated =
              (command == LOOMC_ALLOCATOR_COMMAND_FREE ||
               command == LOOMC_ALLOCATOR_COMMAND_REALLOC) &&
              *inout_ptr != nullptr;
          const auto system = loomc_allocator_system();
          auto status = system.ctl(system.self, command, params, inout_ptr);
          if (loomc_status_is_ok(status)) {
            if (command == LOOMC_ALLOCATOR_COMMAND_FREE) {
              tracking.live_allocations -= was_allocated;
            } else {
              ++tracking.allocations;
              tracking.live_allocations += !was_allocated;
            }
          }
          return status;
        },
    };
  }
};

ContextPtr CreateContext(
    loomc_source_retention_t source_retention = LOOMC_SOURCE_RETENTION_EXACT) {
  const loomc_context_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_CONTEXT_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .source_retention = source_retention,
  };
  loomc_context_t* context = nullptr;
  loomc_status_t status =
      loomc_context_create(&options, loomc_allocator_system(), &context);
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

SourcePtr CreateSource(loomc_source_format_t format, const char* identifier,
                       const char* contents) {
  loomc_source_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SOURCE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .format = format,
      .identifier = loomc_make_cstring_view(identifier),
      .contents = loomc_make_byte_span(contents, strlen(contents)),
      .storage = LOOMC_SOURCE_STORAGE_COPY,
  };
  loomc_source_t* source = nullptr;
  loomc_status_t status =
      loomc_source_create(&options, loomc_allocator_system(), &source);
  LOOMC_EXPECT_OK(status);
  return SourcePtr(source);
}

SourcePtr CreateTextSource(const char* identifier, const char* contents) {
  return CreateSource(LOOMC_SOURCE_FORMAT_TEXT, identifier, contents);
}

std::string ToString(loomc_string_view_t value) {
  return value.data ? std::string(value.data, value.size) : std::string();
}

void ExpectSucceededResult(const loomc_result_t* result) {
  ASSERT_NE(result, nullptr);
  if (!loomc_result_succeeded(result) &&
      loomc_result_diagnostic_count(result) != 0) {
    const loomc_diagnostic_t* diagnostic =
        loomc_result_diagnostic_at(result, 0);
    ASSERT_NE(diagnostic, nullptr);
    ADD_FAILURE() << ToString(diagnostic->message);
  }
  EXPECT_TRUE(loomc_result_succeeded(result));
}

void ExpectFailedResultCode(const loomc_result_t* result, const char* code) {
  ASSERT_NE(result, nullptr);
  EXPECT_FALSE(loomc_result_succeeded(result));
  const loomc_host_size_t diagnostic_count =
      loomc_result_diagnostic_count(result);
  ASSERT_NE(diagnostic_count, 0u);
  bool found = false;
  for (loomc_host_size_t i = 0; i < diagnostic_count; ++i) {
    const loomc_diagnostic_t* diagnostic =
        loomc_result_diagnostic_at(result, i);
    ASSERT_NE(diagnostic, nullptr);
    found |= ToString(diagnostic->code) == code;
  }
  EXPECT_TRUE(found);
}

ModulePtr DeserializeTextModule(loomc_context_t* context,
                                loomc_workspace_t* workspace,
                                const loomc_source_t* source) {
  loomc_module_t* module = nullptr;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_module_deserialize_text_from_source(
      context, workspace, source, nullptr, loomc_allocator_system(), &module,
      &result);
  LOOMC_EXPECT_OK(status);
  ResultPtr result_ptr(result);
  ExpectSucceededResult(result_ptr.get());
  return ModulePtr(module);
}

ModulePtr CreateFunctionModule(loomc_context_t* context,
                               loomc_workspace_t* workspace) {
  SourcePtr source = CreateTextSource("functions.loom", R"(
func.def public @helper(%x: i32) -> (i32) {
  func.return %x : i32
}

kernel.def export("dispatch") @entry() {
  %workgroups_z = index.constant 4 : index
  %workgroups_y = index.constant 3 : index
  %workgroups_x = index.constant 2 : index
  %workgroup_size_z = index.constant 1 : index
  %workgroup_size_y = index.constant 6 : index
  %workgroup_size_x = index.constant 5 : index
  kernel.launch.config workgroups(%workgroups_x, %workgroups_y, %workgroups_z) workgroup_size(%workgroup_size_x, %workgroup_size_y, %workgroup_size_z) : index
} launch() {
  kernel.return
}
)");
  return DeserializeTextModule(context, workspace, source.get());
}

ModulePtr CreateMixedSymbolModule(loomc_context_t* context,
                                  loomc_workspace_t* workspace) {
  SourcePtr source = CreateTextSource("mixed_symbols.loom", R"(
global.constant @answer : index = 40

func.def public @helper(%x: i32) -> (i32) {
  func.return %x : i32
}

global.variable @state : index = 0

kernel.def export("dispatch") @entry() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch() {
  kernel.return
}
)");
  return DeserializeTextModule(context, workspace, source.get());
}

TEST(ModuleTest, VerifiesModuleWithDefaultAndVersionedOptions) {
  auto context = CreateContext();
  auto workspace = CreateWorkspace();
  auto module = CreateFunctionModule(context.get(), workspace.get());
  const loomc_module_verify_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_VERIFY_OPTIONS,
      .structure_size = sizeof(options),
      .max_errors = 1,
  };
  for (const auto* selected_options :
       {static_cast<const loomc_module_verify_options_t*>(nullptr), &options}) {
    loomc_result_t* result = nullptr;
    LOOMC_ASSERT_OK(loomc_module_verify(module.get(), selected_options,
                                        loomc_allocator_system(), &result));
    ResultPtr result_owner(result);
    ExpectSucceededResult(result);
    EXPECT_EQ(loomc_result_diagnostic_count(result), 0u);
    EXPECT_EQ(loomc_result_artifact_count(result), 0u);
  }
}

TEST(ModuleTest, TextLocationsAreOptionalAndBytecodePreservesThemByDefault) {
  auto context = CreateContext();
  auto workspace = CreateWorkspace();
  auto source = CreateTextSource("locations.loom", R"(
func.def @entry() {
  func.return loc("authored.loom":7:3)
}
)");
  auto module =
      DeserializeTextModule(context.get(), workspace.get(), source.get());
  for (auto presentation : {LOOMC_MODULE_TEXT_PRESENTATION_DEFAULT,
                            LOOMC_MODULE_TEXT_PRESENTATION_GENERIC,
                            LOOMC_MODULE_TEXT_PRESENTATION_PRESERVE}) {
    for (bool print_locations : {false, true}) {
      const loomc_module_serialize_options_t options = {
          .type = LOOMC_STRUCTURE_TYPE_MODULE_SERIALIZE_OPTIONS,
          .structure_size = sizeof(options),
          .text_presentation = presentation,
          .print_locations = print_locations,
      };
      for (auto write_text : {loomc_module_serialize_text_to_source,
                              loomc_module_print_text_to_source}) {
        loomc_source_t* raw_output = nullptr;
        LOOMC_ASSERT_OK(write_text(module.get(), &options,
                                   loomc_allocator_system(), &raw_output));
        SourcePtr output(raw_output);
        auto contents = loomc_source_contents(output.get());
        std::string text(reinterpret_cast<const char*>(contents.data),
                         contents.data_length);
        EXPECT_EQ(text.find("loc(\"authored.loom\":7:3)") != std::string::npos,
                  print_locations);
      }
    }
  }
  struct SerializeOptionsPrefix {
    // Structure discriminator in the original prefix.
    loomc_structure_type_t type;
    // Caller-provided prefix size.
    loomc_host_size_t structure_size;
    // Original extension chain.
    const void* next;
    // Original output format.
    loomc_source_format_t format;
    // Original output source identity.
    loomc_string_view_t identifier;
    // Last member before the appended location control.
    loomc_module_text_presentation_t text_presentation;
  } prefix;
  static_assert(sizeof(prefix) <=
                offsetof(loomc_module_serialize_options_t, print_locations));
  memset(&prefix, 0xFF, sizeof(prefix));
  prefix.type = LOOMC_STRUCTURE_TYPE_MODULE_SERIALIZE_OPTIONS;
  prefix.structure_size = sizeof(prefix);
  prefix.next = nullptr;
  prefix.format = LOOMC_SOURCE_FORMAT_TEXT;
  prefix.identifier = loomc_string_view_empty();
  prefix.text_presentation = LOOMC_MODULE_TEXT_PRESENTATION_DEFAULT;
  for (auto write_text : {loomc_module_serialize_text_to_source,
                          loomc_module_print_text_to_source}) {
    loomc_source_t* raw_output = nullptr;
    LOOMC_ASSERT_OK(write_text(
        module.get(),
        reinterpret_cast<const loomc_module_serialize_options_t*>(&prefix),
        loomc_allocator_system(), &raw_output));
    SourcePtr output(raw_output);
    auto contents = loomc_source_contents(output.get());
    EXPECT_EQ(std::string(reinterpret_cast<const char*>(contents.data),
                          contents.data_length)
                  .find("loc("),
              std::string::npos);
  }

  loomc_source_t* raw_output = nullptr;
  LOOMC_ASSERT_OK(loomc_module_serialize_bytecode_to_source(
      module.get(), nullptr, loomc_allocator_system(), &raw_output));
  SourcePtr output(raw_output);
  loomc_module_t* raw_module = nullptr;
  loomc_result_t* raw_result = nullptr;
  LOOMC_ASSERT_OK(loomc_module_deserialize_bytecode_from_source(
      context.get(), workspace.get(), output.get(), nullptr,
      loomc_allocator_system(), &raw_module, &raw_result));
  ResultPtr result(raw_result);
  ExpectSucceededResult(result.get());
  module.reset(raw_module);
  const loomc_module_serialize_options_t options = {
      .structure_size = sizeof(options),
      .print_locations = true,
  };
  std::vector<SourcePtr> outputs;
  for (auto write_text : {loomc_module_serialize_text_to_source,
                          loomc_module_print_text_to_source}) {
    LOOMC_ASSERT_OK(write_text(module.get(), &options, loomc_allocator_system(),
                               &raw_output));
    outputs.emplace_back(raw_output);
  }
  module.reset();
  source.reset();
  workspace.reset();
  context.reset();
  for (const auto& printed : outputs) {
    auto contents = loomc_source_contents(printed.get());
    EXPECT_NE(std::string(reinterpret_cast<const char*>(contents.data),
                          contents.data_length)
                  .find("loc(\"authored.loom\":7:3)"),
              std::string::npos);
  }
}

TEST(ModuleTest, BytecodeStrippingIsAnExplicitSerializationPolicy) {
  auto context = CreateContext();
  auto workspace = CreateWorkspace();
  auto module = CreateFunctionModule(context.get(), workspace.get());
  loomc_module_serialize_options_t options = {
      .structure_size = sizeof(options),
      .bytecode_flags = LOOMC_MODULE_BYTECODE_FLAG_STRIP_DEBUG,
  };
  loomc_source_t* raw_source = nullptr;
  LOOMC_ASSERT_OK(loomc_module_serialize_bytecode_to_source(
      module.get(), &options, loomc_allocator_system(), &raw_source));
  SourcePtr stripped(raw_source);
  // A descriptor ending before the appended field keeps the default policy.
  options.structure_size =
      offsetof(loomc_module_serialize_options_t, bytecode_flags);
  LOOMC_ASSERT_OK(loomc_module_serialize_bytecode_to_source(
      module.get(), &options, loomc_allocator_system(), &raw_source));
  SourcePtr preserved(raw_source);
  EXPECT_LT(loomc_source_contents(stripped.get()).data_length,
            loomc_source_contents(preserved.get()).data_length);

  options.structure_size = sizeof(options);
  LOOMC_ASSERT_STATUS_IS(
      LOOMC_STATUS_INVALID_ARGUMENT,
      loomc_module_serialize_text_to_source(
          module.get(), &options, loomc_allocator_system(), &raw_source));
  EXPECT_EQ(raw_source, nullptr);
  options.bytecode_flags = 1u << 31;
  LOOMC_ASSERT_STATUS_IS(
      LOOMC_STATUS_INVALID_ARGUMENT,
      loomc_module_serialize_bytecode_to_source(
          module.get(), &options, loomc_allocator_system(), &raw_source));
  EXPECT_EQ(raw_source, nullptr);
}

TEST(ModuleTest, PrintsSelectedTopLevelDialectForInspection) {
  auto context = CreateContext();
  auto workspace = CreateWorkspace();
  auto module = CreateMixedSymbolModule(context.get(), workspace.get());
  const loomc_module_serialize_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_SERIALIZE_OPTIONS,
      .structure_size = sizeof(options),
      .format = LOOMC_SOURCE_FORMAT_TEXT,
      .top_level_dialect = loomc_make_cstring_view("global"),
  };

  loomc_source_t* raw_output = nullptr;
  LOOMC_ASSERT_OK(loomc_module_print_text_to_source(
      module.get(), &options, loomc_allocator_system(), &raw_output));
  SourcePtr output(raw_output);
  const loomc_byte_span_t contents = loomc_source_contents(output.get());
  const std::string text(reinterpret_cast<const char*>(contents.data),
                         contents.data_length);
  EXPECT_NE(text.find("global.constant"), std::string::npos);
  EXPECT_NE(text.find("global.variable"), std::string::npos);
  EXPECT_EQ(text.find("func.def"), std::string::npos);
  EXPECT_EQ(text.find("kernel.def"), std::string::npos);

  raw_output = reinterpret_cast<loomc_source_t*>(0x1);
  LOOMC_EXPECT_STATUS_IS(
      LOOMC_STATUS_INVALID_ARGUMENT,
      loomc_module_serialize_text_to_source(
          module.get(), &options, loomc_allocator_system(), &raw_output));
  EXPECT_EQ(raw_output, nullptr);
}

TEST(ModuleTest, VerificationBoundsAndRetainsDiagnostics) {
  auto context = CreateContext();
  auto workspace = CreateWorkspace();
  auto source = CreateTextSource("invalid_returns.loom", R"(
func.def @first() -> (i32) { func.return }
func.def @second() -> (i32) { func.return }
)");
  auto module =
      DeserializeTextModule(context.get(), workspace.get(), source.get());
  std::vector<ResultPtr> results;
  for (uint32_t max_errors : {1u, 2u, 0u}) {
    const loomc_module_verify_options_t options = {.max_errors = max_errors};
    loomc_result_t* result = nullptr;
    LOOMC_ASSERT_OK(loomc_module_verify(module.get(), &options,
                                        loomc_allocator_system(), &result));
    results.emplace_back(result);
    EXPECT_FALSE(loomc_result_succeeded(result));
    EXPECT_EQ(loomc_result_diagnostic_count(result), max_errors == 1 ? 1u : 2u);
  }
  module.reset();
  source.reset();
  workspace.reset();
  context.reset();
  for (const auto& result : results) {
    const auto* diagnostic = loomc_result_diagnostic_at(result.get(), 0);
    ASSERT_NE(diagnostic, nullptr);
    EXPECT_FALSE(ToString(diagnostic->code).empty());
    ASSERT_NE(diagnostic->range.source, nullptr);
    EXPECT_EQ(ToString(loomc_source_identifier(diagnostic->range.source)),
              "invalid_returns.loom");
  }
}

TEST(ModuleTest, VerificationRejectsInvalidArgumentsAndAllocationFailure) {
  auto context = CreateContext();
  auto workspace = CreateWorkspace();
  auto module = CreateFunctionModule(context.get(), workspace.get());
  const loomc_module_verify_options_t invalid_options[] = {
      {.type = LOOMC_STRUCTURE_TYPE_COMPILE_OPTIONS},
      {.structure_size = offsetof(loomc_module_verify_options_t, reserved) - 1},
      {
          .structure_size = sizeof(loomc_module_verify_options_t),
          .scope = static_cast<loomc_module_verify_scope_t>(99),
      },
  };
  for (const auto& options : invalid_options) {
    loomc_result_t* result = reinterpret_cast<loomc_result_t*>(0x1);
    LOOMC_EXPECT_STATUS_IS(
        LOOMC_STATUS_INVALID_ARGUMENT,
        loomc_module_verify(module.get(), &options, loomc_allocator_system(),
                            &result));
    EXPECT_EQ(result, nullptr);
  }
  const loomc_module_verify_options_t extension = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_VERIFY_OPTIONS,
      .structure_size = sizeof(extension),
  };
  const loomc_module_verify_options_t options = {.next = &extension};
  loomc_result_t* result = nullptr;
  LOOMC_EXPECT_STATUS_IS(
      LOOMC_STATUS_UNIMPLEMENTED,
      loomc_module_verify(module.get(), &options, loomc_allocator_system(),
                          &result));
  EXPECT_EQ(result, nullptr);
  LOOMC_EXPECT_STATUS_IS(
      LOOMC_STATUS_INVALID_ARGUMENT,
      loomc_module_verify(nullptr, nullptr, loomc_allocator_system(), &result));
  EXPECT_EQ(result, nullptr);
  LOOMC_EXPECT_STATUS_IS(
      LOOMC_STATUS_INVALID_ARGUMENT,
      loomc_module_verify(module.get(), nullptr, loomc_allocator_system(),
                          nullptr));
  const loomc_allocator_t allocator = {
      .ctl =
          [](void*, loomc_allocator_command_t, const void*, void**) {
            return loomc_status_from_code(LOOMC_STATUS_RESOURCE_EXHAUSTED);
          },
  };
  LOOMC_EXPECT_STATUS_IS(
      LOOMC_STATUS_RESOURCE_EXHAUSTED,
      loomc_module_verify(module.get(), nullptr, allocator, &result));
  EXPECT_EQ(result, nullptr);
}

TEST(ModuleTest, ExplicitSourceFormatsBypassMetadataAndRoundTrip) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  SourcePtr text_source =
      CreateSource(LOOMC_SOURCE_FORMAT_BYTECODE, "explicit.loom", R"(
func.def public @identity(%x: i32) -> (i32) {
  func.return %x : i32
}
)");
  ModulePtr text_module =
      DeserializeTextModule(context.get(), workspace.get(), text_source.get());
  ASSERT_NE(text_module.get(), nullptr);

  loomc_module_serialize_options_t text_serialize_options = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_SERIALIZE_OPTIONS,
      .structure_size = sizeof(text_serialize_options),
      .next = nullptr,
      .format = LOOMC_SOURCE_FORMAT_UNKNOWN,
      .identifier = loomc_make_cstring_view("roundtrip.loom"),
  };
  loomc_source_t* serialized_text_source = nullptr;
  LOOMC_ASSERT_OK(loomc_module_serialize_text_to_source(
      text_module.get(), &text_serialize_options, loomc_allocator_system(),
      &serialized_text_source));
  SourcePtr serialized_text_source_ptr(serialized_text_source);
  EXPECT_EQ(loomc_source_format(serialized_text_source_ptr.get()),
            LOOMC_SOURCE_FORMAT_TEXT);
  EXPECT_EQ(ToString(loomc_source_identifier(serialized_text_source_ptr.get())),
            "roundtrip.loom");

  loomc_module_serialize_options_t serialize_options = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_SERIALIZE_OPTIONS,
      .structure_size = sizeof(serialize_options),
      .next = nullptr,
      .format = LOOMC_SOURCE_FORMAT_UNKNOWN,
      .identifier = loomc_make_cstring_view("explicit.loombc"),
  };
  loomc_source_t* bytecode_source = nullptr;
  LOOMC_ASSERT_OK(loomc_module_serialize_bytecode_to_source(
      text_module.get(), &serialize_options, loomc_allocator_system(),
      &bytecode_source));
  SourcePtr bytecode_source_ptr(bytecode_source);
  EXPECT_EQ(loomc_source_format(bytecode_source_ptr.get()),
            LOOMC_SOURCE_FORMAT_BYTECODE);

  const loomc_source_options_t mislabeled_bytecode_options = {
      .type = LOOMC_STRUCTURE_TYPE_SOURCE_OPTIONS,
      .structure_size = sizeof(mislabeled_bytecode_options),
      .next = nullptr,
      .format = LOOMC_SOURCE_FORMAT_TEXT,
      .identifier = loomc_make_cstring_view("explicit.loombc"),
      .contents = loomc_source_contents(bytecode_source_ptr.get()),
      .storage = LOOMC_SOURCE_STORAGE_COPY,
  };
  loomc_source_t* mislabeled_bytecode_source = nullptr;
  LOOMC_ASSERT_OK(loomc_source_create(&mislabeled_bytecode_options,
                                      loomc_allocator_system(),
                                      &mislabeled_bytecode_source));
  SourcePtr mislabeled_bytecode_source_ptr(mislabeled_bytecode_source);

  loomc_module_t* bytecode_module = nullptr;
  loomc_result_t* bytecode_result = nullptr;
  LOOMC_ASSERT_OK(loomc_module_deserialize_bytecode_from_source(
      context.get(), workspace.get(), mislabeled_bytecode_source_ptr.get(),
      nullptr, loomc_allocator_system(), &bytecode_module, &bytecode_result));
  ModulePtr bytecode_module_ptr(bytecode_module);
  ResultPtr bytecode_result_ptr(bytecode_result);
  ExpectSucceededResult(bytecode_result_ptr.get());
}

TEST(ModuleTest, BytecodeSerializationReusesWorkspaceScratch) {
  TrackedAllocator workspace_allocator;
  TrackedAllocator output_allocator;
  auto context = CreateContext();
  loomc_workspace_t* raw_workspace = nullptr;
  LOOMC_ASSERT_OK(loomc_workspace_create(
      nullptr, workspace_allocator.allocator(), &raw_workspace));
  WorkspacePtr workspace(raw_workspace);
  auto module = CreateMixedSymbolModule(context.get(), workspace.get());
  loomc_workspace_trim(workspace.get());

  loomc_source_t* raw_source = nullptr;
  LOOMC_ASSERT_OK(loomc_module_serialize_bytecode_to_source(
      module.get(), nullptr, output_allocator.allocator(), &raw_source));
  SourcePtr source(raw_source);
  const auto contents = loomc_source_contents(source.get());
  const std::string expected(reinterpret_cast<const char*>(contents.data),
                             contents.data_length);
  // The small source needs one stream header, byte buffer, source header, and
  // identifier. Numbering and traversal scratch belong to the workspace.
  EXPECT_EQ(output_allocator.allocations.load(), 4u);
  const size_t warmed_allocations = workspace_allocator.allocations.load();
  for (int i = 0; i < 4; ++i) {
    loomc_source_t* raw_repeated = nullptr;
    LOOMC_ASSERT_OK(loomc_module_serialize_bytecode_to_source(
        module.get(), nullptr, output_allocator.allocator(), &raw_repeated));
    SourcePtr repeated(raw_repeated);
    const auto bytes = loomc_source_contents(repeated.get());
    EXPECT_EQ(std::string(reinterpret_cast<const char*>(bytes.data),
                          bytes.data_length),
              expected);
  }
  EXPECT_EQ(output_allocator.allocations.load(), 20u);
  EXPECT_EQ(workspace_allocator.allocations.load(), warmed_allocations);

  module.reset();
  workspace.reset();
  context.reset();
  EXPECT_EQ(workspace_allocator.live_allocations.load(), 0u);
  const auto retained = loomc_source_contents(source.get());
  EXPECT_EQ(std::string(reinterpret_cast<const char*>(retained.data),
                        retained.data_length),
            expected);
  source.reset();
  EXPECT_EQ(output_allocator.live_allocations.load(), 0u);
}

TEST(ModuleTest, BytecodeSerializationReturnsScratchAfterOutputFailure) {
  TrackedAllocator workspace_allocator;
  auto context = CreateContext();
  loomc_workspace_t* raw_workspace = nullptr;
  LOOMC_ASSERT_OK(loomc_workspace_create(
      nullptr, workspace_allocator.allocator(), &raw_workspace));
  WorkspacePtr workspace(raw_workspace);
  auto module = CreateMixedSymbolModule(context.get(), workspace.get());
  loomc_source_t* raw_reference = nullptr;
  LOOMC_ASSERT_OK(loomc_module_serialize_bytecode_to_source(
      module.get(), nullptr, loomc_allocator_system(), &raw_reference));
  SourcePtr reference(raw_reference);
  const auto expected = loomc_source_contents(reference.get());
  const size_t warmed_allocations = workspace_allocator.allocations.load();
  for (size_t failure = 0; failure < 4; ++failure) {
    TrackedAllocator output_allocator;
    output_allocator.fail_on = failure;
    loomc_source_t* output = nullptr;
    LOOMC_EXPECT_STATUS_IS(
        LOOMC_STATUS_RESOURCE_EXHAUSTED,
        loomc_module_serialize_bytecode_to_source(
            module.get(), nullptr, output_allocator.allocator(), &output));
    SourcePtr output_owner(output);
    EXPECT_EQ(output, nullptr);
    EXPECT_EQ(output_allocator.live_allocations.load(), 0u);
  }
  loomc_source_t* raw_retried = nullptr;
  LOOMC_ASSERT_OK(loomc_module_serialize_bytecode_to_source(
      module.get(), nullptr, loomc_allocator_system(), &raw_retried));
  SourcePtr retried(raw_retried);
  const auto actual = loomc_source_contents(retried.get());
  ASSERT_EQ(actual.data_length, expected.data_length);
  EXPECT_EQ(std::memcmp(actual.data, expected.data, actual.data_length), 0);
  EXPECT_EQ(workspace_allocator.allocations.load(), warmed_allocations);
  module.reset();
  workspace.reset();
  EXPECT_EQ(workspace_allocator.live_allocations.load(), 0u);
}

TEST(ModuleTest, BytecodeSerializationSharesScratchPoolAcrossReaders) {
  TrackedAllocator workspace_allocator;
  auto context = CreateContext();
  loomc_workspace_t* raw_workspace = nullptr;
  LOOMC_ASSERT_OK(loomc_workspace_create(
      nullptr, workspace_allocator.allocator(), &raw_workspace));
  WorkspacePtr workspace(raw_workspace);
  auto module = CreateMixedSymbolModule(context.get(), workspace.get());
  std::array<loomc_status_t, 4> statuses = {};
  std::array<SourcePtr, 4> outputs;
  std::vector<std::thread> readers;
  for (size_t reader = 0; reader < outputs.size(); ++reader) {
    readers.emplace_back([&, reader] {
      for (int i = 0; i < 16 && loomc_status_is_ok(statuses[reader]); ++i) {
        loomc_source_t* source = nullptr;
        statuses[reader] = loomc_module_serialize_bytecode_to_source(
            module.get(), nullptr, loomc_allocator_system(), &source);
        outputs[reader].reset(source);
      }
    });
  }
  for (auto& reader : readers) {
    reader.join();
  }
  for (auto& status : statuses) {
    LOOMC_EXPECT_OK(status);
  }
  for (const auto& output : outputs) {
    ASSERT_NE(output, nullptr);
  }
  module.reset();
  workspace.reset();
  EXPECT_EQ(workspace_allocator.live_allocations.load(), 0u);
  const auto expected = loomc_source_contents(outputs[0].get());
  for (const auto& output : outputs) {
    const auto actual = loomc_source_contents(output.get());
    ASSERT_EQ(actual.data_length, expected.data_length);
    EXPECT_EQ(std::memcmp(actual.data, expected.data, actual.data_length), 0);
  }
}

TEST(ModuleTest, RejectsContradictoryExplicitSerializeFormat) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  SourcePtr source = CreateTextSource("explicit.loom", "");
  ModulePtr module =
      DeserializeTextModule(context.get(), workspace.get(), source.get());
  loomc_module_serialize_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_SERIALIZE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .format = LOOMC_SOURCE_FORMAT_BYTECODE,
  };
  for (auto write_text : {loomc_module_serialize_text_to_source,
                          loomc_module_print_text_to_source}) {
    loomc_source_t* serialized_source = reinterpret_cast<loomc_source_t*>(0x1);
    loomc_status_t status = write_text(
        module.get(), &options, loomc_allocator_system(), &serialized_source);
    LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_INVALID_ARGUMENT, status);
    EXPECT_EQ(serialized_source, nullptr);
  }
}

TEST(ModuleTest, DeserializeRequestPreservesExactRootOrderAndOwnership) {
  auto context = CreateContext();
  auto workspace = CreateWorkspace();
  auto authored = CreateMixedSymbolModule(context.get(), workspace.get());
  loomc_source_t* source = nullptr;
  LOOMC_ASSERT_OK(loomc_module_serialize_bytecode_to_source(
      authored.get(), nullptr, loomc_allocator_system(), &source));
  SourcePtr source_owner(source);
  authored.reset();

  // Resolve source-local addresses through the same public index available to
  // request producers. Include non-functions and a repeated out-of-order root.
  loomc_link_index_builder_t* builder = nullptr;
  LOOMC_ASSERT_OK(loomc_link_index_builder_allocate(
      context.get(), nullptr, loomc_allocator_system(), &builder));
  HandlePtr<loomc_link_index_builder_t, loomc_link_index_builder_free>
      builder_owner(builder);
  LOOMC_ASSERT_OK(
      loomc_link_index_builder_add_source(builder, source, nullptr, nullptr));
  loomc_link_index_t* index = nullptr;
  loomc_result_t* result = nullptr;
  LOOMC_ASSERT_OK(loomc_link_index_builder_finish(builder, &index, &result));
  HandlePtr<loomc_link_index_t, loomc_link_index_release> index_owner(index);
  ResultPtr result_owner(result);
  ExpectSucceededResult(result);
  const char* names[] = {"entry", "answer", "helper", "entry"};
  loomc_request_root_t roots[4] = {};
  for (size_t i = 0; i < 4; ++i) {
    bool found = false;
    for (loomc_host_size_t j = 0; j < loomc_link_index_symbol_count(index);
         ++j) {
      loomc_link_index_symbol_t symbol;
      ASSERT_TRUE(loomc_link_index_symbol_at(index, j, &symbol));
      if (ToString(symbol.name) == names[i]) {
        roots[i] = {static_cast<uint32_t>(symbol.provider_module_ordinal),
                    static_cast<uint32_t>(symbol.module_symbol_ordinal)};
        found = true;
        break;
      }
    }
    ASSERT_TRUE(found) << names[i];
  }
  loomc_request_t* request = nullptr;
  LOOMC_ASSERT_OK(loomc_request_create(
      loomc_compiled_module_product_descriptor(), source, roots, 4, nullptr, 0,
      loomc_allocator_system(), &request));
  HandlePtr<loomc_request_t, loomc_request_release> request_owner(request);
  index_owner.reset();
  builder_owner.reset();
  source_owner.reset();

  loomc_module_t* module = nullptr;
  loomc_string_view_t symbols[4] = {};
  result = nullptr;
  LOOMC_ASSERT_OK(loomc_module_deserialize_request(
      context.get(), workspace.get(), request, loomc_allocator_system(),
      &module, symbols, &result));
  ModulePtr module_owner(module);
  result_owner.reset(result);
  ExpectSucceededResult(result);
  request_owner.reset();
  result_owner.reset();
  workspace.reset();
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(ToString(symbols[i]), names[i]);
  }
}

TEST(ModuleTest, ParseDiagnosticRetainsRemappedIdentityAndText) {
  auto context = CreateContext();
  auto workspace = CreateWorkspace();
  auto source = CreateTextSource("physical.loom", "?");
  loomc_module_deserialize_options_t options = {
      .identifier = loomc_make_cstring_view("virtual/main.loom"),
  };
  loomc_module_t* module = nullptr;
  loomc_result_t* result = nullptr;
  LOOMC_ASSERT_OK(loomc_module_deserialize_text_from_source(
      context.get(), workspace.get(), source.get(), &options,
      loomc_allocator_system(), &module, &result));
  ModulePtr module_owner(module);
  ResultPtr result_owner(result);
  EXPECT_FALSE(loomc_result_succeeded(result));
  module_owner.reset();
  source.reset();
  context.reset();
  workspace.reset();
  ASSERT_NE(loomc_result_diagnostic_count(result), 0u);
  const auto& range = loomc_result_diagnostic_at(result, 0)->range;
  ASSERT_NE(range.source, nullptr);
  EXPECT_EQ(ToString(loomc_source_identifier(range.source)),
            "virtual/main.loom");
  auto contents = loomc_source_contents(range.source);
  EXPECT_EQ(std::string(reinterpret_cast<const char*>(contents.data),
                        contents.data_length),
            "?");
  EXPECT_EQ(range.start_line, 1u);
  EXPECT_EQ(range.start_column, 1u);
}

TEST(ModuleTest, ParseDiagnosticCanRetainLocationWithoutText) {
  auto context = CreateContext(LOOMC_SOURCE_RETENTION_METADATA_ONLY);
  auto workspace = CreateWorkspace();
  auto source = CreateTextSource("physical.loom", "?");
  loomc_module_deserialize_options_t options = {
      .identifier = loomc_make_cstring_view("virtual/main.loom"),
  };
  loomc_module_t* module = nullptr;
  loomc_result_t* result = nullptr;
  LOOMC_ASSERT_OK(loomc_module_deserialize_text_from_source(
      context.get(), workspace.get(), source.get(), &options,
      loomc_allocator_system(), &module, &result));
  ModulePtr module_owner(module);
  ResultPtr result_owner(result);
  EXPECT_FALSE(loomc_result_succeeded(result));
  module_owner.reset();
  source.reset();
  context.reset();
  workspace.reset();

  ASSERT_NE(loomc_result_diagnostic_count(result), 0u);
  const auto& range = loomc_result_diagnostic_at(result, 0)->range;
  ASSERT_NE(range.source, nullptr);
  EXPECT_EQ(ToString(loomc_source_identifier(range.source)),
            "virtual/main.loom");
  EXPECT_EQ(loomc_source_contents(range.source).data_length, 0u);
  EXPECT_EQ(range.start, 0u);
  EXPECT_EQ(range.end, 1u);
  EXPECT_EQ(range.start_line, 1u);
  EXPECT_EQ(range.start_column, 1u);
}

TEST(ModuleTest, ParserDiagnosticsPreserveModuleOwnedTypes) {
  struct TestCase {
    // Source containing one mismatched operand type annotation.
    const char* filename;
    // Full type of the operand's value.
    const char* actual_type;
    // Full type written in the mismatched annotation.
    const char* annotated_type;
  };
  const TestCase cases[] = {
      {"scalar.loom-test", "f32", "i32"},
      {"overflow.loom-test", "vector<2x3x4xf32>", "vector<2x3x5xf32>"},
      {"dynamic.loom-test", "vector<[%extent]x4xf32>",
       "vector<[%extent]x8xf32>"},
      {"function.loom-test", "(i32) -> (i32)", "(i32) -> (f32)"},
      {"encoding.loom-test", "tile<4xi8, #encoding.i8<payload_elements=32>>",
       "tile<8xi8, #encoding.i8<payload_elements=32>>"},
  };
  const auto* files = loomc_diagnostic_type_testdata_create();
  const auto* files_end = files + loomc_diagnostic_type_testdata_size();
  for (const auto& test_case : cases) {
    SCOPED_TRACE(test_case.filename);
    const auto* file = std::find_if(files, files_end, [&](const auto& file) {
      return strcmp(file.name, test_case.filename) == 0;
    });
    ASSERT_NE(file, files_end);
    auto context = CreateContext();
    auto workspace = CreateWorkspace();
    auto source = CreateTextSource(test_case.filename, file->data);
    loomc_module_t* module = nullptr;
    loomc_result_t* result = nullptr;
    LOOMC_ASSERT_OK(loomc_module_deserialize_text_from_source(
        context.get(), workspace.get(), source.get(), nullptr,
        loomc_allocator_system(), &module, &result));
    ModulePtr module_owner(module);
    ResultPtr result_owner(result);
    EXPECT_EQ(module, nullptr);
    EXPECT_FALSE(loomc_result_succeeded(result));
    workspace.reset();
    context.reset();
    source.reset();
    ASSERT_EQ(loomc_result_diagnostic_count(result), 1u);
    const auto* diagnostic = loomc_result_diagnostic_at(result, 0);
    EXPECT_EQ(ToString(diagnostic->code), "TYPE/001");
    ASSERT_EQ(diagnostic->parameter_count, 4u);
    EXPECT_EQ(ToString(diagnostic->parameters[1].value), test_case.actual_type);
    EXPECT_EQ(ToString(diagnostic->parameters[3].value),
              test_case.annotated_type);
    EXPECT_EQ(ToString(diagnostic->message),
              "'operands[0]' type " + std::string(test_case.actual_type) +
                  " does not match 'type annotation' type " +
                  test_case.annotated_type);
    const auto json = ToString(diagnostic->formatted_json);
    EXPECT_NE(
        json.find("\"type_a\":\"" + std::string(test_case.actual_type) + "\""),
        std::string::npos);
    EXPECT_NE(json.find("\"type_b\":\"" +
                        std::string(test_case.annotated_type) + "\""),
              std::string::npos);
  }
}

TEST(ModuleTest, BytecodeReaderDiagnosticRetainsContainerAndOffsets) {
  for (const char* identifier : {"invalid.loombc", "virtual/input.loombc"}) {
    SCOPED_TRACE(identifier);
    auto context = CreateContext();
    auto workspace = CreateWorkspace();
    std::string bytes(64, '?');
    auto source = CreateSource(LOOMC_SOURCE_FORMAT_BYTECODE, "invalid.loombc",
                               bytes.c_str());
    const auto* original_source = source.get();
    loomc_module_deserialize_options_t options = {
        .identifier = loomc_make_cstring_view(identifier),
    };
    loomc_module_t* module = nullptr;
    loomc_result_t* result = nullptr;
    LOOMC_ASSERT_OK(loomc_module_deserialize_bytecode_from_source(
        context.get(), workspace.get(), source.get(), &options,
        loomc_allocator_system(), &module, &result));
    ModulePtr module_owner(module);
    ResultPtr result_owner(result);
    EXPECT_FALSE(loomc_result_succeeded(result));
    module_owner.reset();
    source.reset();
    context.reset();
    workspace.reset();
    ASSERT_NE(loomc_result_diagnostic_count(result), 0u);
    const auto* diagnostic = loomc_result_diagnostic_at(result, 0);
    EXPECT_EQ(ToString(diagnostic->code), "BYTECODE/001");
    const auto& range = diagnostic->range;
    ASSERT_NE(range.source, nullptr);
    if (strcmp(identifier, "invalid.loombc") == 0) {
      EXPECT_EQ(range.source, original_source);
    }
    EXPECT_EQ(ToString(loomc_source_identifier(range.source)), identifier);
    EXPECT_EQ(loomc_source_format(range.source), LOOMC_SOURCE_FORMAT_BYTECODE);
    auto contents = loomc_source_contents(range.source);
    EXPECT_EQ(std::string(reinterpret_cast<const char*>(contents.data),
                          contents.data_length),
              bytes);
    EXPECT_EQ(range.start, 0u);
    EXPECT_EQ(range.end, 4u);
    EXPECT_EQ(range.start_line, 0u);
  }
}

TEST(ModuleTest, BytecodeReaderDiagnosticCanRetainIdentityWithoutContainer) {
  auto context = CreateContext(LOOMC_SOURCE_RETENTION_METADATA_ONLY);
  auto workspace = CreateWorkspace();
  std::string bytes(64, '?');
  auto source = CreateSource(LOOMC_SOURCE_FORMAT_BYTECODE,
                             "virtual/input.loombc", bytes.c_str());
  loomc_module_t* module = nullptr;
  loomc_result_t* result = nullptr;
  LOOMC_ASSERT_OK(loomc_module_deserialize_bytecode_from_source(
      context.get(), workspace.get(), source.get(), nullptr,
      loomc_allocator_system(), &module, &result));
  ModulePtr module_owner(module);
  ResultPtr result_owner(result);
  EXPECT_FALSE(loomc_result_succeeded(result));
  module_owner.reset();
  source.reset();
  context.reset();
  workspace.reset();

  ASSERT_NE(loomc_result_diagnostic_count(result), 0u);
  const auto* diagnostic = loomc_result_diagnostic_at(result, 0);
  EXPECT_EQ(ToString(diagnostic->code), "BYTECODE/001");
  const auto& range = diagnostic->range;
  ASSERT_NE(range.source, nullptr);
  EXPECT_EQ(ToString(loomc_source_identifier(range.source)),
            "virtual/input.loombc");
  EXPECT_EQ(loomc_source_format(range.source), LOOMC_SOURCE_FORMAT_BYTECODE);
  EXPECT_EQ(loomc_source_contents(range.source).data_length, 0u);
  EXPECT_EQ(range.start, 0u);
  EXPECT_EQ(range.end, 4u);
  EXPECT_EQ(range.start_line, 0u);
}

TEST(ModuleTest, RejectsMalformedSerializeIdentifier) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  SourcePtr source = CreateTextSource("explicit.loom", "");
  ModulePtr module =
      DeserializeTextModule(context.get(), workspace.get(), source.get());
  loomc_module_serialize_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_SERIALIZE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .format = LOOMC_SOURCE_FORMAT_TEXT,
      .identifier = loomc_make_string_view(nullptr, 1),
  };
  for (auto write_text : {loomc_module_serialize_text_to_source,
                          loomc_module_print_text_to_source}) {
    loomc_source_t* serialized_source = reinterpret_cast<loomc_source_t*>(0x1);
    loomc_status_t status = write_text(
        module.get(), &options, loomc_allocator_system(), &serialized_source);
    LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_INVALID_ARGUMENT, status);
    EXPECT_EQ(serialized_source, nullptr);
  }
}

TEST(ModuleTest, RejectsMissingTextOutputArguments) {
  auto context = CreateContext();
  auto workspace = CreateWorkspace();
  auto module = CreateFunctionModule(context.get(), workspace.get());
  for (auto write_text : {loomc_module_serialize_text_to_source,
                          loomc_module_print_text_to_source}) {
    LOOMC_EXPECT_STATUS_IS(
        LOOMC_STATUS_INVALID_ARGUMENT,
        write_text(module.get(), nullptr, loomc_allocator_system(), nullptr));
    loomc_source_t* output = reinterpret_cast<loomc_source_t*>(0x1);
    LOOMC_EXPECT_STATUS_IS(
        LOOMC_STATUS_INVALID_ARGUMENT,
        write_text(nullptr, nullptr, loomc_allocator_system(), &output));
    EXPECT_EQ(output, nullptr);
  }
}

TEST(ModuleTest, RejectsContradictoryExplicitSourceFormat) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  SourcePtr source = CreateTextSource("explicit.loom", "module {}\n");
  loomc_module_deserialize_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_DESERIALIZE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .format = LOOMC_SOURCE_FORMAT_BYTECODE,
  };
  loomc_module_t* module = reinterpret_cast<loomc_module_t*>(0x1);
  loomc_result_t* result = reinterpret_cast<loomc_result_t*>(0x1);
  loomc_status_t status = loomc_module_deserialize_text_from_source(
      context.get(), workspace.get(), source.get(), &options,
      loomc_allocator_system(), &module, &result);
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_INVALID_ARGUMENT, status);
  EXPECT_EQ(module, nullptr);
  EXPECT_EQ(result, nullptr);
}

TEST(ModuleTest, RejectsMalformedDeserializeIdentifier) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  SourcePtr source = CreateTextSource("explicit.loom", "module {}\n");
  loomc_module_deserialize_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_DESERIALIZE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .format = LOOMC_SOURCE_FORMAT_TEXT,
      .identifier = loomc_make_string_view(nullptr, 1),
  };
  loomc_module_t* module = reinterpret_cast<loomc_module_t*>(0x1);
  loomc_result_t* result = reinterpret_cast<loomc_result_t*>(0x1);
  loomc_status_t status = loomc_module_deserialize_text_from_source(
      context.get(), workspace.get(), source.get(), &options,
      loomc_allocator_system(), &module, &result);
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_INVALID_ARGUMENT, status);
  EXPECT_EQ(module, nullptr);
  EXPECT_EQ(result, nullptr);
}

TEST(ModuleTest, DeserializationErrorBudgetUsesVersionedOptions) {
  const auto* files = loomc_diagnostic_type_testdata_create();
  const auto* files_end = files + loomc_diagnostic_type_testdata_size();
  const auto* file = std::find_if(files, files_end, [](const auto& file) {
    return strcmp(file.name, "scalar.loom-test") == 0;
  });
  ASSERT_NE(file, files_end);
  auto context = CreateContext();
  auto workspace = CreateWorkspace();
  auto source = CreateTextSource(file->name, file->data);
  std::vector<ResultPtr> results;
  const loomc_module_deserialize_options_t cases[] = {
      {},
      {.structure_size = sizeof(loomc_module_deserialize_options_t)},
      {
          .structure_size = sizeof(loomc_module_deserialize_options_t),
          .max_errors = 1,
      },
      {
          .structure_size = sizeof(loomc_module_deserialize_options_t),
          .max_errors = 100,
      },
      {
          .structure_size =
              offsetof(loomc_module_deserialize_options_t, max_errors),
          .max_errors = 1,
      },
      {.max_errors = 1},
  };
  for (const auto& options : cases) {
    loomc_module_t* module = nullptr;
    loomc_result_t* result = nullptr;
    LOOMC_ASSERT_OK(loomc_module_deserialize_from_source(
        context.get(), workspace.get(), source.get(), &options,
        loomc_allocator_system(), &module, &result));
    results.emplace_back(result);
    ModulePtr module_owner(module);
    EXPECT_EQ(module, nullptr);
    EXPECT_FALSE(loomc_result_succeeded(result));
    const bool limited =
        options.structure_size == sizeof(options) && options.max_errors == 1;
    ASSERT_EQ(loomc_result_diagnostic_count(result), limited ? 2u : 1u);
    EXPECT_EQ(ToString(loomc_result_diagnostic_at(result, 0)->code),
              "TYPE/001");
    if (limited) {
      EXPECT_EQ(ToString(loomc_result_diagnostic_at(result, 1)->code),
                "PARSE/012");
    }
  }
  source.reset();
  workspace.reset();
  context.reset();
  for (const auto& result : results) {
    const auto* diagnostic = loomc_result_diagnostic_at(result.get(), 0);
    ASSERT_NE(diagnostic->range.source, nullptr);
    EXPECT_EQ(ToString(loomc_source_identifier(diagnostic->range.source)),
              "scalar.loom-test");
  }
}

const loomc_module_function_t* FindFunction(
    const std::vector<loomc_module_function_t>& functions, const char* name) {
  for (const loomc_module_function_t& function : functions) {
    if (ToString(function.symbol_name) == name) {
      return &function;
    }
  }
  return nullptr;
}

const loomc_module_global_t* FindGlobal(
    const std::vector<loomc_module_global_t>& globals, const char* name) {
  for (const loomc_module_global_t& global : globals) {
    if (ToString(global.symbol_name) == name) {
      return &global;
    }
  }
  return nullptr;
}

TEST(ModuleTest, QueriesFunctionsAndKernelSidecars) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  ModulePtr module = CreateFunctionModule(context.get(), workspace.get());

  loomc_module_function_query_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_FUNCTION_QUERY_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .function_symbol = loomc_string_view_empty(),
      .kind = LOOMC_MODULE_FUNCTION_KIND_UNKNOWN,
  };
  loomc_host_size_t function_count = 0;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_module_query_functions(
      module.get(), &options, loomc_allocator_system(), 0, nullptr,
      &function_count, &result);
  LOOMC_ASSERT_OK(status);
  ResultPtr count_result(result);
  ExpectSucceededResult(count_result.get());
  ASSERT_EQ(function_count, 2u);

  std::vector<loomc_module_function_t> functions(function_count);
  result = nullptr;
  status = loomc_module_query_functions(
      module.get(), &options, loomc_allocator_system(), functions.size(),
      functions.data(), &function_count, &result);
  LOOMC_ASSERT_OK(status);
  ResultPtr query_result(result);
  ExpectSucceededResult(query_result.get());
  ASSERT_EQ(function_count, functions.size());

  const loomc_module_function_t* helper = FindFunction(functions, "helper");
  ASSERT_NE(helper, nullptr);
  EXPECT_EQ(helper->function_ordinal, 0u);
  EXPECT_EQ(helper->kind, LOOMC_MODULE_FUNCTION_KIND_FUNCTION);
  EXPECT_TRUE(helper->flags & LOOMC_MODULE_FUNCTION_FLAG_PUBLIC);
  loomc_module_function_export_info_t export_info = {};
  EXPECT_FALSE(loomc_module_function_try_get_export_info_at(
      module.get(), helper->function_ordinal, &export_info));
  status = loomc_module_function_get_export_info_at(
      module.get(), helper->function_ordinal, &export_info);
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_NOT_FOUND, status);

  const loomc_module_function_t* entry = FindFunction(functions, "entry");
  ASSERT_NE(entry, nullptr);
  EXPECT_EQ(entry->function_ordinal, 1u);
  EXPECT_EQ(entry->kind, LOOMC_MODULE_FUNCTION_KIND_KERNEL);
  EXPECT_TRUE(entry->flags & LOOMC_MODULE_FUNCTION_FLAG_HAS_EXPORT_INFO);
  EXPECT_TRUE(entry->flags & LOOMC_MODULE_FUNCTION_FLAG_KERNEL_ENTRY);
  EXPECT_TRUE(loomc_module_function_is_kernel_entry(*entry));

  export_info = {};
  ASSERT_TRUE(loomc_module_function_try_get_export_info(module.get(), entry,
                                                        &export_info));
  ASSERT_TRUE(loomc_module_function_try_get_export_info_at(
      module.get(), entry->function_ordinal, &export_info));
  EXPECT_TRUE(export_info.flags & LOOMC_MODULE_FUNCTION_EXPORT_FLAG_HAS_SYMBOL);
  EXPECT_EQ(ToString(export_info.export_symbol), "dispatch");
}

TEST(ModuleTest, LooksUpFunctionNamesWithOrWithoutSigil) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  ModulePtr module = CreateFunctionModule(context.get(), workspace.get());

  loomc_module_function_t by_plain_name = {};
  loomc_status_t status = loomc_module_lookup_function(
      module.get(), loomc_make_cstring_view("entry"), &by_plain_name);
  LOOMC_ASSERT_OK(status);
  EXPECT_EQ(ToString(by_plain_name.symbol_name), "entry");

  loomc_module_function_t by_symbol_name = {};
  ASSERT_TRUE(loomc_module_try_lookup_function(
      module.get(), loomc_make_cstring_view("@entry"), &by_symbol_name));
  EXPECT_EQ(by_symbol_name.function_ordinal, by_plain_name.function_ordinal);
  EXPECT_EQ(by_symbol_name.kind, LOOMC_MODULE_FUNCTION_KIND_KERNEL);
}

TEST(ModuleTest, ClonePreservesForwardCallEffectsInCommandPreparation) {
  auto context = CreateContext();
  auto workspace = CreateWorkspace();
  auto source = CreateTextSource("views.loom", R"(
command.def public @submit() launch(%storage: buffer) {
  %view = func.call pure @window(%storage) : (buffer) -> (view<8xi32>)
  command.return
}

func.def pure @window(%storage: buffer) -> (view<8xi32>) {
  %start = func.call pure @origin() : () -> (offset)
  %view = buffer.view %storage[%start] : buffer -> view<8xi32>
  func.return %view : view<8xi32>
}

func.def pure @origin() -> (offset) {
  %zero = index.constant 0 : offset
  func.return %zero : offset
}
)");
  auto module =
      DeserializeTextModule(context.get(), workspace.get(), source.get());
  loomc_module_t* raw_clone = nullptr;
  LOOMC_ASSERT_OK(loomc_module_clone(module.get(), workspace.get(),
                                     loomc_allocator_system(), &raw_clone));
  ModulePtr clone(raw_clone);
  module.reset();
  loomc_result_t* result = nullptr;
  LOOMC_ASSERT_OK(loomc_module_verify(clone.get(), nullptr,
                                      loomc_allocator_system(), &result));
  ResultPtr result_owner(result);
  ExpectSucceededResult(result);
}

TEST(ModuleTest, ClonePreservesContextSourceRetention) {
  for (loomc_source_retention_t source_retention : {
           LOOMC_SOURCE_RETENTION_EXACT,
           LOOMC_SOURCE_RETENTION_METADATA_ONLY,
       }) {
    SCOPED_TRACE(source_retention);
    ContextPtr context = CreateContext(source_retention);
    WorkspacePtr source_workspace = CreateWorkspace();
    ModulePtr source =
        CreateMixedSymbolModule(context.get(), source_workspace.get());
    source_workspace.reset();

    WorkspacePtr clone_workspace = CreateWorkspace();
    loomc_module_t* raw_clone = nullptr;
    loomc_status_t status =
        loomc_module_clone(source.get(), clone_workspace.get(),
                           loomc_allocator_system(), &raw_clone);
    LOOMC_ASSERT_OK(status);
    ModulePtr clone(raw_clone);
    clone_workspace.reset();
    source.reset();

    loomc_module_function_t function = {};
    status = loomc_module_lookup_function(
        clone.get(), loomc_make_cstring_view("@entry"), &function);
    LOOMC_ASSERT_OK(status);
    EXPECT_EQ(function.kind, LOOMC_MODULE_FUNCTION_KIND_KERNEL);

    loomc_module_global_t global = {};
    status = loomc_module_lookup_global(
        clone.get(), loomc_make_cstring_view("@answer"), &global);
    LOOMC_ASSERT_OK(status);
    EXPECT_EQ(global.kind, LOOMC_MODULE_GLOBAL_KIND_CONSTANT);

    const loom_source_table_resolver_t* source_table =
        loomc_module_source_table(clone.get());
    ASSERT_NE(source_table, nullptr);
    if (source_retention == LOOMC_SOURCE_RETENTION_EXACT) {
      ASSERT_GT(source_table->count, 0u);
      EXPECT_EQ(std::string(source_table->entries[0].filename.data,
                            source_table->entries[0].filename.size),
                "mixed_symbols.loom");
      EXPECT_GT(source_table->entries[0].source.size, 0u);
    } else {
      EXPECT_EQ(source_table->count, 0u);
    }
  }
}

TEST(ModuleTest, WorkspaceTrimReclaimsIdleBlocksDuringCloning) {
  auto context = CreateContext();
  auto source_workspace = CreateWorkspace();
  auto source = CreateMixedSymbolModule(context.get(), source_workspace.get());
  TrackedAllocator tracking;
  const loomc_allocator_t allocator = tracking.allocator();
  loomc_workspace_t* raw_workspace = nullptr;
  LOOMC_ASSERT_OK(loomc_workspace_create(nullptr, allocator, &raw_workspace));
  WorkspacePtr workspace(raw_workspace);
  const size_t empty_allocations = tracking.live_allocations.load();
  loomc_module_t* raw_retained = nullptr;
  LOOMC_ASSERT_OK(loomc_module_clone(source.get(), workspace.get(),
                                     loomc_allocator_system(), &raw_retained));
  ModulePtr retained(raw_retained);

  std::atomic<bool> complete = false;
  loomc_status_t clone_status = loomc_ok_status();
  std::thread compiler([&] {
    for (int i = 0; i < 256 && loomc_status_is_ok(clone_status); ++i) {
      loomc_module_t* clone = nullptr;
      clone_status = loomc_module_clone(source.get(), workspace.get(),
                                        loomc_allocator_system(), &clone);
      loomc_module_release(clone);
    }
    complete.store(true, std::memory_order_release);
  });
  do {
    loomc_workspace_trim(workspace.get());
  } while (!complete.load(std::memory_order_acquire));
  compiler.join();
  LOOMC_ASSERT_OK(clone_status);

  // The retained module remains readable while only its own blocks survive.
  loomc_workspace_trim(workspace.get());
  EXPECT_GT(tracking.live_allocations.load(), empty_allocations);
  loomc_module_function_t function = {};
  LOOMC_ASSERT_OK(loomc_module_lookup_function(
      retained.get(), loomc_make_cstring_view("@entry"), &function));
  EXPECT_EQ(function.kind, LOOMC_MODULE_FUNCTION_KIND_KERNEL);
  retained.reset();
  loomc_workspace_trim(workspace.get());
  EXPECT_EQ(tracking.live_allocations.load(), empty_allocations);
  workspace.reset();
  EXPECT_EQ(tracking.live_allocations.load(), 0u);
}

TEST(ModuleTest, GetsFunctionsByPublicOrdinal) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  ModulePtr module = CreateFunctionModule(context.get(), workspace.get());

  loomc_module_function_t function = {};
  ASSERT_TRUE(loomc_module_try_get_function_at(module.get(), 0, &function));
  EXPECT_EQ(ToString(function.symbol_name), "helper");
  EXPECT_EQ(function.function_ordinal, 0u);

  loomc_status_t status =
      loomc_module_get_function_at(module.get(), 1, &function);
  LOOMC_ASSERT_OK(status);
  EXPECT_EQ(ToString(function.symbol_name), "entry");
  EXPECT_EQ(function.function_ordinal, 1u);

  EXPECT_FALSE(loomc_module_try_get_function_at(module.get(), 2, &function));
  status = loomc_module_get_function_at(module.get(), 2, &function);
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_NOT_FOUND, status);
}

TEST(ModuleTest, QueryReportsTotalFunctionCountForPartialStorage) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  ModulePtr module = CreateFunctionModule(context.get(), workspace.get());

  loomc_module_function_query_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_FUNCTION_QUERY_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .function_symbol = loomc_string_view_empty(),
      .kind = LOOMC_MODULE_FUNCTION_KIND_UNKNOWN,
  };
  loomc_module_function_t function = {};
  loomc_host_size_t function_count = 0;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_module_query_functions(
      module.get(), &options, loomc_allocator_system(), 1, &function,
      &function_count, &result);
  LOOMC_ASSERT_OK(status);
  ResultPtr result_ptr(result);
  ExpectSucceededResult(result_ptr.get());
  EXPECT_EQ(function_count, 2u);
  EXPECT_FALSE(ToString(function.symbol_name).empty());
}

TEST(ModuleTest, RejectsMalformedFunctionViewsWithoutCrashing) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  ModulePtr module = CreateFunctionModule(context.get(), workspace.get());

  loomc_module_function_t lookup_function = {};
  loomc_string_view_t invalid_symbol_name = loomc_make_string_view(nullptr, 1);
  EXPECT_FALSE(loomc_module_try_lookup_function(
      module.get(), invalid_symbol_name, &lookup_function));
  loomc_status_t status = loomc_module_lookup_function(
      module.get(), invalid_symbol_name, &lookup_function);
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_INVALID_ARGUMENT, status);

  loomc_module_function_t function = {};
  status = loomc_module_lookup_function(
      module.get(), loomc_make_cstring_view("entry"), &function);
  LOOMC_ASSERT_OK(status);
  function.symbol_name =
      loomc_make_string_view(nullptr, function.symbol_name.size);

  loomc_module_function_export_info_t export_info = {};
  EXPECT_FALSE(loomc_module_function_try_get_export_info(
      module.get(), &function, &export_info));
  status = loomc_module_function_get_export_info(module.get(), &function,
                                                 &export_info);
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_INVALID_ARGUMENT, status);
}

TEST(ModuleTest, ReportsNamedFunctionQueryMissInResult) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  ModulePtr module = CreateFunctionModule(context.get(), workspace.get());

  loomc_module_function_query_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_FUNCTION_QUERY_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .function_symbol = loomc_make_cstring_view("@missing"),
      .kind = LOOMC_MODULE_FUNCTION_KIND_UNKNOWN,
  };
  loomc_module_function_t function = {};
  loomc_host_size_t function_count = 1;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_module_query_functions(
      module.get(), &options, loomc_allocator_system(), 1, &function,
      &function_count, &result);
  LOOMC_ASSERT_OK(status);
  ResultPtr result_ptr(result);
  EXPECT_EQ(function_count, 0u);
  ExpectFailedResultCode(result_ptr.get(), "MODULE_FUNCTION/NOT_FOUND");
}

TEST(ModuleTest, QueriesGlobalsInMixedModule) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  ModulePtr module = CreateMixedSymbolModule(context.get(), workspace.get());

  loomc_module_global_query_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_GLOBAL_QUERY_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .global_symbol = loomc_string_view_empty(),
      .kind = LOOMC_MODULE_GLOBAL_KIND_UNKNOWN,
  };
  loomc_host_size_t global_count = 0;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_module_query_globals(
      module.get(), &options, loomc_allocator_system(), 0, nullptr,
      &global_count, &result);
  LOOMC_ASSERT_OK(status);
  ResultPtr count_result(result);
  ExpectSucceededResult(count_result.get());
  ASSERT_EQ(global_count, 2u);

  std::vector<loomc_module_global_t> globals(global_count);
  result = nullptr;
  status = loomc_module_query_globals(module.get(), &options,
                                      loomc_allocator_system(), globals.size(),
                                      globals.data(), &global_count, &result);
  LOOMC_ASSERT_OK(status);
  ResultPtr query_result(result);
  ExpectSucceededResult(query_result.get());
  ASSERT_EQ(global_count, globals.size());

  const loomc_module_global_t* answer = FindGlobal(globals, "answer");
  ASSERT_NE(answer, nullptr);
  EXPECT_EQ(answer->global_ordinal, 0u);
  EXPECT_EQ(answer->kind, LOOMC_MODULE_GLOBAL_KIND_CONSTANT);

  const loomc_module_global_t* state = FindGlobal(globals, "state");
  ASSERT_NE(state, nullptr);
  EXPECT_EQ(state->global_ordinal, 1u);
  EXPECT_EQ(state->kind, LOOMC_MODULE_GLOBAL_KIND_VARIABLE);

  loomc_module_function_query_options_t function_options = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_FUNCTION_QUERY_OPTIONS,
      .structure_size = sizeof(function_options),
      .next = nullptr,
      .function_symbol = loomc_string_view_empty(),
      .kind = LOOMC_MODULE_FUNCTION_KIND_UNKNOWN,
  };
  loomc_host_size_t function_count = 0;
  result = nullptr;
  status = loomc_module_query_functions(module.get(), &function_options,
                                        loomc_allocator_system(), 0, nullptr,
                                        &function_count, &result);
  LOOMC_ASSERT_OK(status);
  ResultPtr function_result(result);
  ExpectSucceededResult(function_result.get());
  EXPECT_EQ(function_count, 2u);
}

TEST(ModuleTest, FiltersGlobalsByKind) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  ModulePtr module = CreateMixedSymbolModule(context.get(), workspace.get());

  loomc_module_global_query_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_GLOBAL_QUERY_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .global_symbol = loomc_string_view_empty(),
      .kind = LOOMC_MODULE_GLOBAL_KIND_CONSTANT,
  };
  loomc_module_global_t global = {};
  loomc_host_size_t global_count = 0;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_module_query_globals(
      module.get(), &options, loomc_allocator_system(), 1, &global,
      &global_count, &result);
  LOOMC_ASSERT_OK(status);
  ResultPtr constant_result(result);
  ExpectSucceededResult(constant_result.get());
  ASSERT_EQ(global_count, 1u);
  EXPECT_EQ(ToString(global.symbol_name), "answer");
  EXPECT_EQ(global.kind, LOOMC_MODULE_GLOBAL_KIND_CONSTANT);

  options.kind = LOOMC_MODULE_GLOBAL_KIND_VARIABLE;
  global = {};
  result = nullptr;
  status = loomc_module_query_globals(module.get(), &options,
                                      loomc_allocator_system(), 1, &global,
                                      &global_count, &result);
  LOOMC_ASSERT_OK(status);
  ResultPtr variable_result(result);
  ExpectSucceededResult(variable_result.get());
  ASSERT_EQ(global_count, 1u);
  EXPECT_EQ(ToString(global.symbol_name), "state");
  EXPECT_EQ(global.kind, LOOMC_MODULE_GLOBAL_KIND_VARIABLE);

  options.kind = static_cast<loomc_module_global_kind_t>(1234);
  result = nullptr;
  status = loomc_module_query_globals(module.get(), &options,
                                      loomc_allocator_system(), 0, nullptr,
                                      &global_count, &result);
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_INVALID_ARGUMENT, status);
  EXPECT_EQ(result, nullptr);
}

TEST(ModuleTest, LooksUpGlobalNamesWithOrWithoutSigil) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  ModulePtr module = CreateMixedSymbolModule(context.get(), workspace.get());

  loomc_module_global_t by_plain_name = {};
  loomc_status_t status = loomc_module_lookup_global(
      module.get(), loomc_make_cstring_view("answer"), &by_plain_name);
  LOOMC_ASSERT_OK(status);
  EXPECT_EQ(ToString(by_plain_name.symbol_name), "answer");
  EXPECT_EQ(by_plain_name.kind, LOOMC_MODULE_GLOBAL_KIND_CONSTANT);

  loomc_module_global_t by_symbol_name = {};
  ASSERT_TRUE(loomc_module_try_lookup_global(
      module.get(), loomc_make_cstring_view("@answer"), &by_symbol_name));
  EXPECT_EQ(by_symbol_name.global_ordinal, by_plain_name.global_ordinal);
  EXPECT_EQ(by_symbol_name.kind, LOOMC_MODULE_GLOBAL_KIND_CONSTANT);
}

TEST(ModuleTest, GetsGlobalsByOrdinal) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  ModulePtr module = CreateMixedSymbolModule(context.get(), workspace.get());

  loomc_module_global_t global = {};
  ASSERT_TRUE(loomc_module_try_get_global_at(module.get(), 0, &global));
  EXPECT_EQ(ToString(global.symbol_name), "answer");
  EXPECT_EQ(global.global_ordinal, 0u);

  loomc_status_t status = loomc_module_get_global_at(module.get(), 1, &global);
  LOOMC_ASSERT_OK(status);
  EXPECT_EQ(ToString(global.symbol_name), "state");
  EXPECT_EQ(global.global_ordinal, 1u);

  EXPECT_FALSE(loomc_module_try_get_global_at(module.get(), 2, &global));
  status = loomc_module_get_global_at(module.get(), 2, &global);
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_NOT_FOUND, status);
}

TEST(ModuleTest, QueryReportsTotalGlobalCountForPartialStorage) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  ModulePtr module = CreateMixedSymbolModule(context.get(), workspace.get());

  loomc_module_global_query_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_GLOBAL_QUERY_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .global_symbol = loomc_string_view_empty(),
      .kind = LOOMC_MODULE_GLOBAL_KIND_UNKNOWN,
  };
  loomc_module_global_t global = {};
  loomc_host_size_t global_count = 0;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_module_query_globals(
      module.get(), &options, loomc_allocator_system(), 1, &global,
      &global_count, &result);
  LOOMC_ASSERT_OK(status);
  ResultPtr result_ptr(result);
  ExpectSucceededResult(result_ptr.get());
  EXPECT_EQ(global_count, 2u);
  EXPECT_FALSE(ToString(global.symbol_name).empty());
}

TEST(ModuleTest, HandlesMissingAndWrongKindGlobalProbesWithoutStatus) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  ModulePtr module = CreateMixedSymbolModule(context.get(), workspace.get());

  loomc_module_global_t global = {};
  EXPECT_FALSE(loomc_module_try_lookup_global(
      module.get(), loomc_make_cstring_view("missing"), &global));
  EXPECT_EQ(global.global_ordinal, 0u);
  EXPECT_TRUE(loomc_string_view_is_empty(global.symbol_name));

  EXPECT_FALSE(loomc_module_try_lookup_global(
      module.get(), loomc_make_cstring_view("entry"), &global));
  EXPECT_EQ(global.global_ordinal, 0u);
  EXPECT_TRUE(loomc_string_view_is_empty(global.symbol_name));

  loomc_status_t status = loomc_module_lookup_global(
      module.get(), loomc_make_cstring_view("entry"), &global);
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_NOT_FOUND, status);
}

TEST(ModuleTest, RejectsMalformedGlobalQueriesWithoutCrashing) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  ModulePtr module = CreateMixedSymbolModule(context.get(), workspace.get());

  loomc_module_global_t global = {};
  loomc_string_view_t invalid_symbol_name = loomc_make_string_view(nullptr, 1);
  EXPECT_FALSE(loomc_module_try_lookup_global(module.get(), invalid_symbol_name,
                                              &global));
  loomc_status_t status =
      loomc_module_lookup_global(module.get(), invalid_symbol_name, &global);
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_INVALID_ARGUMENT, status);

  loomc_module_global_query_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_GLOBAL_QUERY_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .global_symbol = invalid_symbol_name,
      .kind = LOOMC_MODULE_GLOBAL_KIND_UNKNOWN,
  };
  loomc_host_size_t global_count = 0;
  loomc_result_t* result = nullptr;
  status = loomc_module_query_globals(module.get(), &options,
                                      loomc_allocator_system(), 0, nullptr,
                                      &global_count, &result);
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_INVALID_ARGUMENT, status);
  EXPECT_EQ(result, nullptr);
}

TEST(ModuleTest, ReportsNamedGlobalQueryMissInResult) {
  ContextPtr context = CreateContext();
  WorkspacePtr workspace = CreateWorkspace();
  ModulePtr module = CreateMixedSymbolModule(context.get(), workspace.get());

  loomc_module_global_query_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_MODULE_GLOBAL_QUERY_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .global_symbol = loomc_make_cstring_view("@missing"),
      .kind = LOOMC_MODULE_GLOBAL_KIND_UNKNOWN,
  };
  loomc_module_global_t global = {};
  loomc_host_size_t global_count = 1;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_module_query_globals(
      module.get(), &options, loomc_allocator_system(), 1, &global,
      &global_count, &result);
  LOOMC_ASSERT_OK(status);
  ResultPtr missing_result(result);
  EXPECT_EQ(global_count, 0u);
  ExpectFailedResultCode(missing_result.get(), "MODULE_GLOBAL/NOT_FOUND");

  options.global_symbol = loomc_make_cstring_view("@helper");
  result = nullptr;
  global_count = 1;
  status = loomc_module_query_globals(module.get(), &options,
                                      loomc_allocator_system(), 1, &global,
                                      &global_count, &result);
  LOOMC_ASSERT_OK(status);
  ResultPtr wrong_kind_result(result);
  EXPECT_EQ(global_count, 0u);
  ExpectFailedResultCode(wrong_kind_result.get(), "MODULE_GLOBAL/NOT_FOUND");
}

}  // namespace
