// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tooling/execution/hal/parameter_bank.h"

#include <array>
#include <cstring>

#include "iree/base/alignment.h"
#include "iree/base/internal/arena.h"
#include "iree/base/tooling/flags.h"
#include "iree/hal/memory/heap_pool.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/ir/context.h"
#include "loom/runtime/command/format.h"
#include "loomc/iree.h"
#include "loomc/target/cpu/iree_hal.h"
#include "loomc/target/vm.h"
#include "loomc/target/x86.h"

IREE_FLAG(string, bank_source, "", "Original tiny GGUF input.");
IREE_FLAG(string, bank_policy, "", "Existing canonical-byte weight policy.");

namespace {

class ParameterBankTest : public ::testing::Test {
 protected:
  void SetUp() override {
    loomc_target_environment_t* parts[2] = {};
    IREE_ASSERT_OK(iree_status_from_loomc(loomc_target_environment_create_x86(
        loomc_allocator_system(), &parts[0])));
    IREE_ASSERT_OK(iree_status_from_loomc(loomc_target_environment_create_vm(
        loomc_allocator_system(), &parts[1])));
    IREE_ASSERT_OK(iree_status_from_loomc(loomc_target_environment_create(
        2, parts, loomc_allocator_system(), &environment_)));
    for (auto* part : parts) {
      loomc_target_environment_release(part);
    }
    route_ = {IREE_SV("task"), loomc_cpu_iree_hal_target_provider()};
    loom_run_hal_testbench_context_initialize(environment_, &route_, 1,
                                              allocator_, &context_);
    loom_run_hal_runtime_options_t runtime_options;
    loom_run_hal_runtime_options_initialize(IREE_SV("task"), &runtime_options);
    IREE_ASSERT_OK(loom_run_hal_runtime_initialize(&runtime_options, allocator_,
                                                   &context_.runtime));
    context_.runtime_initialized = true;
    IREE_ASSERT_OK(
        loom_run_hal_parameter_loader_create(&context_, nullptr, &loader_));

    iree_arena_block_pool_initialize(4096, allocator_, &arena_);
    loom_context_initialize(allocator_, &ir_context_);
    IREE_ASSERT_OK(loom_context_finalize(&ir_context_));
    IREE_ASSERT_OK(loom_module_allocate(&ir_context_, IREE_SV("loader_test"),
                                        &arena_, nullptr, allocator_,
                                        &module_));
    IREE_ASSERT_OK(loom_module_intern_string(
        module_, iree_make_cstring_view(FLAG_bank_source), &source_id_));
    input_ = {.root = 0,
              .sources = {&source_id_, 1},
              .policy = iree_make_cstring_view(FLAG_bank_policy)};

    // Trusted reflection records in the public command format: one fixed root
    // containing the original fixture's 2x2 f32 tensor. No IR parser/compiler
    // fixtures or private loader inspection hooks are needed for this API test.
    iree_unaligned_store_le_u64(
        roots_.data() +
            LOOM_CMD_PROGRAM_PARAMETER_ROOT_REQUIRED_BYTE_LENGTH_OFFSET,
        16);
    iree_unaligned_store_le_u64(
        roots_.data() +
            LOOM_CMD_PROGRAM_PARAMETER_ROOT_MINIMUM_ALIGNMENT_OFFSET,
        256);
    iree_unaligned_store_le_u32(
        parameters_.data() + LOOM_CMD_PROGRAM_PARAMETER_KEY_LENGTH_OFFSET, 7);
    iree_unaligned_store_le_u64(
        parameters_.data() + LOOM_CMD_PROGRAM_PARAMETER_BYTE_LENGTH_OFFSET, 16);
    iree_unaligned_store_le_u64(
        parameters_.data() +
            LOOM_CMD_PROGRAM_PARAMETER_MINIMUM_ALIGNMENT_OFFSET,
        256);
    program_.requirements.fixed_buffer_count = 1;
    program_.parameter_roots = {roots_.data(), 1};
    program_.parameters = {parameters_.data(), 1};
    program_.parameter_keys = iree_make_const_byte_span("tensor0", 7);

    const iree_hal_pool_host_access_t access = {
        .access = IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
        .modes = IREE_HAL_MAPPING_MODE_SCOPED,
    };
    IREE_ASSERT_OK(
        iree_hal_heap_pool_create(access, allocator_, allocator_, &pool_));
    loom_testbench_value_materializer_options_initialize(&options_);
    options_.target_pool = pool_;
  }

  void TearDown() override {
    IREE_EXPECT_OK(loom_run_hal_parameter_loader_free(loader_));
    iree_hal_pool_release(pool_);
    loom_module_free(module_);
    loom_context_deinitialize(&ir_context_);
    iree_arena_block_pool_deinitialize(&arena_);
    loom_run_hal_testbench_context_deinitialize(&context_);
    loomc_target_environment_release(environment_);
  }

  iree_status_t Load(iree_hal_buffer_view_t** result) {
    return loom_run_hal_parameter_loader_load(loader_, &program_, &options_,
                                              module_, &input_, 16, result);
  }

  void ExpectNoTemporaryRoot() {
    iree_hal_pool_stats_t statistics;
    iree_hal_pool_query_stats(context_.runtime.staging_pool, &statistics);
    EXPECT_EQ(statistics.reservation_count, 0u);
    EXPECT_EQ(statistics.bytes_abandoned, 0u);
  }

  void ExpectOriginalValues(iree_hal_buffer_view_t* view) {
    ASSERT_NE(view, nullptr);
    iree_hal_buffer_mapping_t mapping = {};
    IREE_ASSERT_OK(iree_hal_buffer_map_range(
        iree_hal_buffer_view_buffer(view), IREE_HAL_MAPPING_MODE_SCOPED,
        IREE_HAL_MEMORY_ACCESS_READ, IREE_HAL_BUFFER_MAP_FLAG_NONE, 0, 16,
        &mapping));
    EXPECT_EQ(reinterpret_cast<uintptr_t>(mapping.contents.data) % 256u, 0u);
    float values[4];
    std::memcpy(values, mapping.contents.data, sizeof(values));
    IREE_ASSERT_OK(iree_hal_buffer_unmap_range(&mapping));
    for (float value : values) {
      EXPECT_EQ(value, 1.0f);
    }
  }

  iree_allocator_t allocator_ = iree_allocator_system();
  loomc_target_environment_t* environment_ = nullptr;
  loom_run_hal_target_route_t route_ = {};
  loom_run_hal_testbench_context_t context_ = {};
  loom_run_hal_parameter_loader_t* loader_ = nullptr;
  iree_arena_block_pool_t arena_ = {};
  loom_context_t ir_context_ = {};
  loom_module_t* module_ = nullptr;
  loom_string_id_t source_id_ = 0;
  loom_testbench_parameter_bank_source_plan_t input_ = {};
  std::array<uint8_t, LOOM_CMD_PROGRAM_PARAMETER_ROOT_SIZE> roots_ = {};
  std::array<uint8_t, LOOM_CMD_PROGRAM_PARAMETER_SIZE> parameters_ = {};
  loom_cmd_program_t program_ = {};
  iree_hal_pool_t* pool_ = nullptr;
  loom_testbench_value_materializer_options_t options_ = {};
};

TEST_F(ParameterBankTest, MissingTensorRetiresSetupThenAllowsFreshLoad) {
  program_.parameter_keys = iree_make_const_byte_span("missing", 7);
  iree_hal_buffer_view_t* view = nullptr;
  iree_status_t status = Load(&view);
  EXPECT_FALSE(iree_status_is_ok(status));
  iree_status_free(status);
  EXPECT_EQ(view, nullptr);
  ExpectNoTemporaryRoot();

  program_.parameter_keys = iree_make_const_byte_span("tensor0", 7);
  IREE_ASSERT_OK(Load(&view));
  ExpectOriginalValues(view);
  ExpectNoTemporaryRoot();
  iree_hal_buffer_view_release(view);
}

TEST_F(ParameterBankTest, FailedFinalCopyRetiresLoadedRootThenAllowsFreshLoad) {
  const iree_allocator_t failing_allocator = {
      .self = nullptr,
      .ctl =
          [](void*, iree_allocator_command_t command, const void*, void**) {
            return command == IREE_ALLOCATOR_COMMAND_FREE
                       ? iree_ok_status()
                       : iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
          },
  };
  const iree_hal_pool_host_access_t access = {
      .access = IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
      .modes = IREE_HAL_MAPPING_MODE_SCOPED,
  };
  iree_hal_pool_t* failing_pool = nullptr;
  IREE_ASSERT_OK(iree_hal_heap_pool_create(access, failing_allocator,
                                           allocator_, &failing_pool));
  options_.target_pool = failing_pool;
  iree_hal_buffer_view_t* view = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, Load(&view));
  EXPECT_EQ(view, nullptr);
  ExpectNoTemporaryRoot();
  iree_hal_pool_release(failing_pool);

  options_.target_pool = pool_;
  IREE_ASSERT_OK(Load(&view));
  ExpectOriginalValues(view);
  ExpectNoTemporaryRoot();
  iree_hal_buffer_view_release(view);
}

}  // namespace
