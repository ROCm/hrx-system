// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/array/verify.h"

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/codegen/low/text_asm.h"
#include "loom/codegen/low/verify.h"
#include "loom/error/error_catalog.h"
#include "loom/format/text/parser.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/target/ops.h"
#include "loom/ops/test/ops.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"
#include "loom/target/test/descriptors.h"
#include "loom/testing/diagnostic_matchers.h"
#include "loom/testing/module_ptr.h"

namespace {

using ::loom::testing::DiagnosticEmissionCapture;
using ModulePtr = ::loom::testing::ModulePtr;

const loom_low_descriptor_set_provider_t kArrayVerifyDescriptorSetProviders[] =
    {
        loom_test_low_core_descriptor_set,
};

iree_status_t VerifyArrayEntry(const loom_low_verify_provider_t* provider,
                               loom_low_verify_context_t* context,
                               void** out_provider_state) {
  (void)provider;
  *out_provider_state = NULL;
  bool valid = false;
  IREE_RETURN_IF_ERROR(loom_xdna_array_verify_abi_layout(context, &valid));
  if (!valid) {
    return iree_ok_status();
  }
  return loom_xdna_array_verify_empty_signature(context,
                                                IREE_SV("test-array-entry"));
}

class XdnaArrayVerifyTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &block_pool_);
    loom_context_initialize(iree_allocator_system(), &context_);
    RegisterDialect(LOOM_DIALECT_TARGET, loom_target_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_FUNC, loom_func_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_LOW, loom_low_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_TEST, loom_test_dialect_vtables);
    IREE_ASSERT_OK(loom_context_finalize(&context_));
    registry_ = (loom_low_descriptor_registry_t){
        .descriptor_set_providers = kArrayVerifyDescriptorSetProviders,
        .descriptor_set_provider_count =
            IREE_ARRAYSIZE(kArrayVerifyDescriptorSetProviders),
    };
    const loom_low_descriptor_set_t* descriptor_set =
        loom_low_descriptor_registry_lookup(&registry_,
                                            IREE_SV("test.low.core"));
    ASSERT_NE(descriptor_set, nullptr);
    provider_ = (loom_low_verify_provider_t){
        .name = IREE_SVL("test-array-entry"),
        .scope = {.descriptor_set_stable_id = descriptor_set->stable_id},
        .begin_function = VerifyArrayEntry,
    };
  }

  void TearDown() override {
    loom_context_deinitialize(&context_);
    iree_arena_block_pool_deinitialize(&block_pool_);
  }

  using DialectVtablesFn =
      const loom_op_vtable_t* const* (*)(iree_host_size_t*);

  void RegisterDialect(loom_dialect_id_t dialect_id, DialectVtablesFn fn) {
    iree_host_size_t vtable_count = 0;
    const loom_op_vtable_t* const* vtables = fn(&vtable_count);
    IREE_ASSERT_OK(loom_context_register_dialect(&context_, dialect_id, vtables,
                                                 (uint16_t)vtable_count));
  }

  ModulePtr ParseModule(const char* source) {
    loom_text_parse_options_t options = {.max_errors = 20};
    loom_low_descriptor_text_asm_environment_initialize(
        &registry_, &options.low_asm_environment);
    loom_module_t* module = nullptr;
    IREE_CHECK_OK(loom_text_parse(iree_make_cstring_view(source),
                                  IREE_SV("array_verify_test.loom"), &context_,
                                  &block_pool_, &options, &module));
    return ModulePtr(module);
  }

  void VerifyModule(loom_module_t* module, DiagnosticEmissionCapture* capture,
                    loom_low_verify_result_t* out_result) {
    const loom_low_verify_provider_t* providers[] = {&provider_};
    loom_low_verify_options_t options = {
        .descriptor_registry = &registry_,
        .emitter = capture->emitter(),
        .provider_list = loom_low_verify_provider_list_make(
            providers, IREE_ARRAYSIZE(providers)),
        .max_errors = 20,
    };
    loom_low_verify_scratch_t scratch =
        loom_low_verify_scratch_for_module(module);
    IREE_ASSERT_OK(
        loom_low_verify_module(module, &options, &scratch, out_result));
  }

  iree_arena_block_pool_t block_pool_;
  loom_context_t context_ = {};
  loom_low_descriptor_registry_t registry_ = {};
  loom_low_verify_provider_t provider_ = {};
};

TEST_F(XdnaArrayVerifyTest, AcceptsArrayEntryLayoutAndEmptySignature) {
  ModulePtr module = ParseModule(R"(
test.target<low_core> @target
low.func.def target<test.low.core>(@target) abi_layout({binding_count = 4}) @entry() {
  low.return
}
)");
  DiagnosticEmissionCapture capture;
  loom_low_verify_result_t result = {};
  VerifyModule(module.get(), &capture, &result);
  EXPECT_EQ(result.error_count, 0u);
  EXPECT_TRUE(capture.emissions.empty());
}

TEST_F(XdnaArrayVerifyTest, RejectsUnknownArrayLayoutField) {
  ModulePtr module = ParseModule(R"(
test.target<low_core> @target
low.func.def target<test.low.core>(@target) abi_layout({foo = 7}) @entry() {
  low.return
}
)");
  DiagnosticEmissionCapture capture;
  loom_low_verify_result_t result = {};
  VerifyModule(module.get(), &capture, &result);
  EXPECT_EQ(result.error_count, 1u);
  ASSERT_EQ(capture.emissions.size(), 1u);
  EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_030);
  ASSERT_EQ(capture.emissions[0].string_params.size(), 2u);
  EXPECT_EQ(capture.emissions[0].string_params[1], "foo");
}

TEST_F(XdnaArrayVerifyTest, RejectsNonIntegerBindingCount) {
  ModulePtr module = ParseModule(R"(
test.target<low_core> @target
low.func.def target<test.low.core>(@target) abi_layout({binding_count = true}) @entry() {
  low.return
}
)");
  DiagnosticEmissionCapture capture;
  loom_low_verify_result_t result = {};
  VerifyModule(module.get(), &capture, &result);
  EXPECT_EQ(result.error_count, 1u);
  ASSERT_EQ(capture.emissions.size(), 1u);
  EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_TYPE_005);
}

TEST_F(XdnaArrayVerifyTest, RejectsBindingCountAboveTableLimit) {
  ModulePtr module = ParseModule(R"(
test.target<low_core> @target
low.func.def target<test.low.core>(@target) abi_layout({binding_count = 65536}) @entry() {
  low.return
}
)");
  DiagnosticEmissionCapture capture;
  loom_low_verify_result_t result = {};
  VerifyModule(module.get(), &capture, &result);
  EXPECT_EQ(result.error_count, 1u);
  ASSERT_EQ(capture.emissions.size(), 1u);
  EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_STRUCTURE_014);
}

TEST_F(XdnaArrayVerifyTest, RejectsNonEmptyArrayEntrySignature) {
  ModulePtr module = ParseModule(R"(
test.target<low_core> @target
low.func.def target<test.low.core>(@target) abi_layout({binding_count = 0}) @entry(%value: i32) {
  low.return
}
)");
  DiagnosticEmissionCapture capture;
  loom_low_verify_result_t result = {};
  VerifyModule(module.get(), &capture, &result);
  EXPECT_EQ(result.error_count, 1u);
  ASSERT_EQ(capture.emissions.size(), 1u);
  EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_TARGET_054);
}

}  // namespace
