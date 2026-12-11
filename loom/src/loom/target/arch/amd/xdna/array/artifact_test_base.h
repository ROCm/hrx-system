// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_ARTIFACT_TEST_BASE_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_ARTIFACT_TEST_BASE_H_

#include "iree/hal/driver/amd/xdna/image/image.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/codegen/low/text_asm.h"
#include "loom/format/text/parser.h"
#include "loom/ir/context.h"
#include "loom/ops/op_registry.h"
#include "loom/target/arch/amd/xdna/array/artifact.h"
#include "loom/target/low_descriptor_registry.h"
#include "loom/target/reporting/report.h"
#include "loom/testing/module_ptr.h"

namespace loom::testing {

// Parses native Low and passes its emitted product to the HAL image reader.
template <const loom_target_provider_t* Provider,
          const loom_xdna_artifact_backend_t* Backend>
class XdnaArtifactTestBase : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &module_block_pool_);
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &scratch_block_pool_);
    iree_arena_initialize(&scratch_block_pool_, &scratch_arena_);
    loom_context_initialize(iree_allocator_system(), &context_);
    IREE_ASSERT_OK(loom_op_registry_register_all_dialects(&context_));
    IREE_ASSERT_OK(Provider->register_context(&context_));
    IREE_ASSERT_OK(loom_context_finalize(&context_));
    Provider->initialize_low_descriptor_registry(&low_registry_);
  }

  void TearDown() override {
    iree_hal_amd_xdna_image_free(image_);
    loom_target_emit_artifact_release(&artifact_);
    loom_target_compile_report_deinitialize(&compile_report_);
    loom_context_deinitialize(&context_);
    iree_arena_deinitialize(&scratch_arena_);
    iree_arena_block_pool_deinitialize(&scratch_block_pool_);
    iree_arena_block_pool_deinitialize(&module_block_pool_);
  }

  iree_status_t ParseModule(iree_string_view_t source, ModulePtr* out_module) {
    loom_text_parse_options_t options = {
        .diagnostic_sink = {},
        .max_errors = 20,
    };
    loom_low_descriptor_text_asm_environment_initialize(
        &low_registry_.registry, &options.low_asm_environment);
    loom_module_t* module = nullptr;
    IREE_RETURN_IF_ERROR(
        loom_text_parse(source, IREE_SV("xdna_artifact_test.loom"), &context_,
                        &module_block_pool_, &options, &module));
    if (!module) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "failed to parse XDNA artifact test input");
    }
    *out_module = ModulePtr(module);
    return iree_ok_status();
  }

  iree_status_t Compile(loom_module_t* module,
                        iree_diagnostic_emitter_t emitter,
                        loom_target_compile_report_t* report,
                        iree_allocator_t allocator, bool* out_emitted) {
    loom_target_emit_request_t request = {};
    request.module = module;
    request.low_descriptor_registry = &low_registry_.registry;
    request.flags = LOOM_TARGET_EMIT_REQUEST_FLAG_RETAIN_TARGET_BUNDLE;
    request.compile_report = report;
    request.diagnostic_emitter = emitter;
    request.scratch_arena = &scratch_arena_;
    request.allocator = allocator;
    const loom_xdna_artifact_backend_t* backends[] = {Backend};
    return loom_xdna_emit_artifact(&request, backends, IREE_ARRAYSIZE(backends),
                                   out_emitted, &artifact_);
  }

  iree_arena_block_pool_t module_block_pool_;
  iree_arena_block_pool_t scratch_block_pool_;
  iree_arena_allocator_t scratch_arena_;
  loom_context_t context_ = {};
  loom_target_low_descriptor_registry_t low_registry_ = {};
  loom_target_compile_report_t compile_report_ = {};
  loom_target_emit_artifact_t artifact_ = {};
  iree_hal_amd_xdna_image_t* image_ = nullptr;
};

}  // namespace loom::testing

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_ARTIFACT_TEST_BASE_H_
