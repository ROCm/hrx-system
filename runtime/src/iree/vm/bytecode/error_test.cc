// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/vm/bytecode/error_testdata.h"
#include "iree/vm/bytecode/module.h"
#include "iree/vm/bytecode/module_fixture.h"
#include "iree/vm/reflection.h"
#include "iree/vm/sync.h"
#include "iree/vm/test_allocator.h"

namespace {

iree_string_view_t Assembly() {
  const auto* file = iree_vm_bytecode_error_testdata_create();
  return iree_make_string_view(reinterpret_cast<const char*>(file->data),
                               file->size);
}

TEST(VMErrorSignatureTest, RejectsInvalidErrorsBeforeModuleCreation) {
  const auto assembly = Assembly();
  for (const auto& replacement : {
           std::pair{"error.constant aborted", "error.constant ok"},
           std::pair{"@rodata1 {line", "@rodata2 {line"},
           std::pair{"(ref(@ref_type0)) ->", "(raised(@ref_type0)) ->"},
           std::pair{"(ref(@ref_type0)) ->", "(span<raised(@ref_type0)>) ->"},
           std::pair{"raised(@ref_type0), ref", "raised(@ref_type0), raised"},
           std::pair{"\"error\"", "\"buffer\""},
           std::pair{"\"vm\"", "\"other\""},
       }) {
    std::string source(assembly.data, assembly.size);
    const std::string original = replacement.first;
    const size_t position = source.find(original);
    ASSERT_NE(position, std::string::npos);
    source.replace(position, original.size(), replacement.second);
    iree_vm_bytecode_module_fixture_t fixture = {};
    SCOPED_TRACE(replacement.second);
    iree_status_t status = iree_vm_bytecode_module_fixture_initialize(
        iree_make_string_view(source.data(), source.size()),
        iree_allocator_system(), &fixture);
    if (iree_status_is_ok(status)) {
      status = iree_vm_bytecode_module_verify(
          iree_const_cast_byte_span(fixture.contents), iree_allocator_system());
    }
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
    iree_vm_bytecode_module_fixture_deinitialize(&fixture);
  }
}

class VMErrorResultTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const iree_allocator_t allocator = iree_allocator_system();
    IREE_ASSERT_OK(iree_vm_environment_allocate(allocator, &environment_));
    IREE_ASSERT_OK(iree_vm_ref_types_resolve(
        iree_vm_environment_lookup_ref_type_table(environment_, IREE_SV("vm")),
        &types_));
    IREE_ASSERT_OK(iree_vm_bytecode_module_fixture_initialize(
        Assembly(), allocator, &fixture_));
    IREE_ASSERT_OK(iree_vm_bytecode_module_create(
        environment_, IREE_SV("checks"),
        {iree_const_cast_byte_span(fixture_.contents), iree_allocator_null()},
        allocator, &module_));
    IREE_ASSERT_OK(iree_vm_program_create(
        {module_, iree_vm_module_span_empty()}, allocator, &program_));
    IREE_ASSERT_OK(iree_vm_invocation_allocate(16384, allocator, &invocation_));
    iree_vm_variant_t argument = iree_vm_variant_null();
    iree_vm_error_t* raised = nullptr;
    IREE_ASSERT_OK(iree_vm_process_create(program_, invocation_, {&argument, 1},
                                          allocator, &process_, &raised));
    ASSERT_EQ(raised, nullptr);
    ASSERT_NE(process_, nullptr);
    IREE_ASSERT_OK(iree_vm_error_from_status_move(
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "rejected"), allocator,
        &cause_));
  }

  void TearDown() override {
    iree_vm_error_release(cause_);
    ReleaseProgram();
    iree_vm_environment_free(environment_);
  }

  void ReleaseProgram() {
    iree_vm_process_release(std::exchange(process_, nullptr));
    iree_vm_invocation_free(std::exchange(invocation_, nullptr));
    iree_vm_program_release(std::exchange(program_, nullptr));
    iree_vm_module_release(std::exchange(module_, nullptr));
    iree_vm_bytecode_module_fixture_deinitialize(&fixture_);
  }

  iree_vm_function_t Lookup(iree_string_view_t name) {
    iree_vm_function_t function = iree_vm_function_null();
    IREE_EXPECT_OK(iree_vm_process_lookup_function(process_, IREE_SV("checks"),
                                                   name, &function));
    return function;
  }

  // Owns the builtin descriptor table.
  iree_vm_environment_t* environment_ = nullptr;
  // Canonical identities of the error and buffer types.
  iree_vm_ref_types_t types_ = {};
  // Assembled storage borrowed by the module.
  iree_vm_bytecode_module_fixture_t fixture_ = {};
  // Verified executable with a yielding initializer.
  iree_vm_module_t* module_ = nullptr;
  // Owns the linked callable contracts.
  iree_vm_program_t* program_ = nullptr;
  // Reusable storage for synchronous and suspended calls.
  iree_vm_invocation_t* invocation_ = nullptr;
  // Process published after successful initialization.
  iree_vm_process_t* process_ = nullptr;
  // Shared diagnostic owned independently of all VM frames.
  iree_vm_error_t* cause_ = nullptr;
};

TEST_F(VMErrorResultTest, RaisedInitializerReleasesUnpublishedProcess) {
  iree::vm::testing::CountingAllocator allocator;
  iree_vm_variant_t argument =
      iree_vm_error_variant_from_ptr_retained(&types_, cause_);
  iree_vm_process_create_outcome_t outcome = {};
  iree_vm_error_t* raised = nullptr;
  IREE_ASSERT_OK(
      iree_vm_process_create_start(program_, invocation_, {&argument, 1}, {},
                                   allocator.allocator(), &outcome, &raised));
  EXPECT_EQ(outcome.execution_outcome, IREE_VM_EXECUTION_OUTCOME_SUSPENDED);
  EXPECT_EQ(outcome.process, nullptr);
  EXPECT_EQ(raised, nullptr);
  EXPECT_EQ(allocator.free_count(), 0u);
  IREE_ASSERT_OK(iree_vm_process_create_resume(invocation_, &outcome, &raised));
  EXPECT_EQ(outcome.execution_outcome, IREE_VM_EXECUTION_OUTCOME_COMPLETED);
  EXPECT_EQ(outcome.process, nullptr);
  EXPECT_EQ(allocator.free_count(), allocator.allocation_count());
  EXPECT_EQ(raised, cause_);
  iree_vm_error_release(raised);
}

TEST_F(VMErrorResultTest, OrdinaryPositionsSkipTheMarkedResult) {
  iree_vm_export_t exported;
  IREE_ASSERT_OK(
      iree_vm_module_lookup_export(module_, IREE_SV("middle"), &exported));
  iree_host_size_t size = 0;
  IREE_ASSERT_OK(iree_vm_export_query_description(
      exported, iree_byte_span_empty(), &size, nullptr));
  std::vector<std::max_align_t> storage((size + sizeof(std::max_align_t) - 1) /
                                        sizeof(std::max_align_t));
  iree_vm_export_description_t description;
  IREE_ASSERT_OK(iree_vm_export_query_description(
      exported, iree_make_byte_span(storage.data(), size), &size,
      &description));
  ASSERT_EQ(description.results.count, 4u);
  EXPECT_EQ(description.results.data[1].type.kind,
            IREE_VM_SIGNATURE_TYPE_KIND_RAISED);
  EXPECT_EQ(description.results.data[1].type.value.ref, types_.error);
  EXPECT_EQ(description.results.data[2].type.kind,
            IREE_VM_SIGNATURE_TYPE_KIND_REF);

  iree_vm_variant_t argument =
      iree_vm_error_variant_from_ptr_borrowed(&types_, cause_);
  iree_vm_variant_t results[3] = {};
  iree_vm_error_t* raised = nullptr;
  IREE_ASSERT_OK(
      iree_vm_invoke(invocation_, Lookup(IREE_SV("middle")), {&argument, 1},
                     iree_vm_variant_span_from_array(results), &raised));
  EXPECT_EQ(raised, nullptr);
  int32_t value = 0;
  IREE_ASSERT_OK(iree_vm_i32_from_variant(results[0], &value));
  EXPECT_EQ(value, 19);
  iree_vm_error_t* ordinary = nullptr;
  IREE_ASSERT_OK(
      iree_vm_error_ptr_from_variant_borrowed(&types_, results[1], &ordinary));
  EXPECT_EQ(ordinary, cause_);
  IREE_ASSERT_OK(iree_vm_i32_from_variant(results[2], &value));
  EXPECT_EQ(value, 37);
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
}

TEST_F(VMErrorResultTest, IndirectCallRequiresAnExactResultRole) {
  for (bool propagates : {false, true}) {
    iree_vm_export_t exported;
    IREE_ASSERT_OK(iree_vm_module_lookup_export(
        module_, propagates ? IREE_SV("propagate") : IREE_SV("data"),
        &exported));
    iree_vm_function_ref_t callee;
    IREE_ASSERT_OK(
        iree_vm_function_ref_from_export(program_, exported, &callee));
    iree_vm_variant_t arguments[] = {
        iree_vm_variant_from_function_ref(callee),
        iree_vm_error_variant_from_ptr_retained(&types_, cause_)};
    iree_vm_error_t* raised = nullptr;
    iree_status_t status =
        iree_vm_invoke(invocation_, Lookup(IREE_SV("indirect")),
                       iree_vm_variant_span_from_array(arguments), {}, &raised);
    if (propagates) {
      IREE_ASSERT_OK(status);
      EXPECT_EQ(raised, cause_);
    } else {
      IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
      EXPECT_EQ(raised, nullptr);
    }
    iree_vm_error_release(raised);
  }
}

TEST_F(VMErrorResultTest, JoinsOriginalCauseAndLiteralAcrossImageTeardown) {
  iree_vm_error_t* reports[2] = {};
  for (int i = 0; i < 2; ++i) {
    iree_vm_variant_t argument =
        iree_vm_error_variant_from_ptr_borrowed(&types_, i ? cause_ : nullptr);
    iree_vm_variant_t results[3] = {};
    iree_vm_error_t* raised = nullptr;
    IREE_ASSERT_OK(
        iree_vm_invoke(invocation_, Lookup(IREE_SV("report")), {&argument, 1},
                       iree_vm_variant_span_from_array(results), &raised));
    EXPECT_EQ(raised, nullptr);
    int32_t code = 0;
    IREE_ASSERT_OK(iree_vm_i32_from_variant(results[0], &code));
    EXPECT_EQ(code, i ? IREE_STATUS_INVALID_ARGUMENT : IREE_STATUS_OK);
    IREE_ASSERT_OK(iree_vm_i32_from_variant(results[2], &code));
    EXPECT_EQ(code, i ? IREE_STATUS_INVALID_ARGUMENT : IREE_STATUS_ABORTED);
    IREE_ASSERT_OK(
        iree_vm_error_ptr_from_variant_move(&types_, &results[1], &reports[i]));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  }
  ReleaseProgram();
  ASSERT_EQ(iree_vm_error_diagnostic_count(reports[0]), 1u);
  ASSERT_EQ(iree_vm_error_diagnostic_count(reports[1]), 2u);
  EXPECT_EQ(iree_vm_error_diagnostic_at(reports[1], 0),
            iree_vm_error_diagnostic_at(cause_, 0));
  for (int i = 0; i < 2; ++i) {
    const iree_status_t* literal = iree_vm_error_diagnostic_at(reports[i], i);
    EXPECT_EQ(iree_status_code(*literal), IREE_STATUS_ABORTED);
#if IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS
    EXPECT_TRUE(iree_string_view_equal(iree_status_message(*literal),
                                       IREE_SV("cleanup")));
#endif
#if IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_SOURCE_LOCATION
    const auto origin = iree_status_source_location(*literal);
    EXPECT_STREQ(origin.file, "work.loom");
    EXPECT_EQ(origin.line, 42u);
#endif
    iree_vm_error_release(reports[i]);
  }
}

TEST_F(VMErrorResultTest, CheckedThrowPreservesIdentityAndRejectsEmpty) {
  iree_vm_error_t* raised = nullptr;
  iree_vm_variant_t argument = iree_vm_variant_null();
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        iree_vm_invoke(invocation_, Lookup(IREE_SV("require")),
                                       {&argument, 1}, {}, &raised));
  EXPECT_EQ(raised, nullptr);
  argument = iree_vm_error_variant_from_ptr_borrowed(&types_, cause_);
  IREE_ASSERT_OK(iree_vm_invoke(invocation_, Lookup(IREE_SV("require")),
                                {&argument, 1}, {}, &raised));
  EXPECT_EQ(raised, cause_);
  iree_vm_error_release(raised);
}

TEST_F(VMErrorResultTest, WrongDynamicDescriptorFailsTerminally) {
  iree_vm_variant_t argument = iree_vm_variant_null();
  iree_vm_error_t* raised = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_vm_invoke(invocation_, Lookup(IREE_SV("wrong_type")), {&argument, 1},
                     {}, &raised));
  EXPECT_EQ(raised, nullptr);
}

}  // namespace
