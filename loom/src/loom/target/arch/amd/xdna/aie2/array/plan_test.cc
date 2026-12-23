// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/array/plan.h"

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/codegen/low/text_asm.h"
#include "loom/format/text/parser.h"
#include "loom/ir/context.h"
#include "loom/ops/op_registry.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/low_registry.h"
#include "loom/target/arch/amd/xdna/aie2/ops/registry.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"
#include "loom/target/low_descriptor_registry.h"
#include "loom/testing/diagnostic_matchers.h"

namespace loom {
namespace {

using ::loom::testing::DiagnosticEmissionCapture;

class Aie2ArrayPlanTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &block_pool_);
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &plan_block_pool_);
    iree_arena_initialize(&plan_block_pool_, &plan_arena_);
    loom_context_initialize(iree_allocator_system(), &context_);
    IREE_ASSERT_OK(loom_op_registry_register_all_dialects(&context_));
    IREE_ASSERT_OK(loom_aie2_register_context(&context_));
    IREE_ASSERT_OK(loom_context_finalize(&context_));
    loom_aie2_low_descriptor_registry_initialize(&registry_);
  }

  void TearDown() override {
    loom_context_deinitialize(&context_);
    iree_arena_deinitialize(&plan_arena_);
    iree_arena_block_pool_deinitialize(&plan_block_pool_);
    iree_arena_block_pool_deinitialize(&block_pool_);
  }

  loom_module_t* Parse(const char* source) {
    loom_text_parse_options_t options = {.max_errors = 20};
    loom_low_descriptor_text_asm_environment_initialize(
        &registry_.registry, &options.low_asm_environment);
    loom_module_t* module = nullptr;
    IREE_CHECK_OK(loom_text_parse(iree_make_cstring_view(source),
                                  IREE_SV("array_plan_test.loom"), &context_,
                                  &block_pool_, &options, &module));
    return module;
  }

  loom_op_t* FindFunction(loom_module_t* module, const char* name) {
    const loom_string_id_t name_id =
        loom_module_lookup_string(module, iree_make_cstring_view(name));
    if (name_id == LOOM_STRING_ID_INVALID) {
      return nullptr;
    }
    for (iree_host_size_t i = 0; i < module->symbols.count; ++i) {
      const loom_symbol_t* symbol = &module->symbols.entries[i];
      if (symbol->name_id == name_id && symbol->defining_op) {
        return symbol->defining_op;
      }
    }
    return nullptr;
  }

  bool Plan(const char* source, loom_aie2_array_plan_t* out_plan,
            DiagnosticEmissionCapture* capture) {
    loom_module_t* module = Parse(source);
    loom_op_t* entry = FindFunction(module, "entry");
    EXPECT_NE(entry, nullptr);
    const loom_xdna_array_family_t* family = loom_xdna_npu1_array_family();
    bool valid = false;
    IREE_CHECK_OK(loom_aie2_array_plan_build(module, entry, family,
                                             &plan_arena_, capture->emitter(),
                                             out_plan, &valid));
    return valid;
  }

  iree_arena_block_pool_t block_pool_;
  iree_arena_block_pool_t plan_block_pool_;
  iree_arena_allocator_t plan_arena_;
  loom_context_t context_ = {};
  loom_target_low_descriptor_registry_t registry_ = {};
};

TEST_F(Aie2ArrayPlanTest, PlansProgramsDmaEnginesLocksAndRoutes) {
  constexpr char kSource[] = R"(
aie2.target<core> @core
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.core>(@core) @worker() asm {
  return
}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 1}) @entry() asm {
  lock.init 0, 2, 0, 1
  lock.init 0, 2, 1, 0
  group 2
  program.run @worker, 0, 2 {storage_bytes = 64}
  dma.load 0, 0, 0, 2, 0, 16 {acquire_lock = 0, release_lock = 1}
  group 1
  dma.store 0, 0, 0, 2, 64, 64 {acquire_lock = 1, release_lock = 0, word_d0_wrap = 4, word_d1_step = 12}
  return
}
)";
  DiagnosticEmissionCapture capture;
  loom_aie2_array_plan_t plan = {};
  ASSERT_TRUE(Plan(kSource, &plan, &capture));
  EXPECT_TRUE(capture.emissions.empty());
  EXPECT_EQ(plan.binding_count, 1u);
  ASSERT_NE(plan.bindings, nullptr);
  EXPECT_EQ(plan.bindings[0].kind, LOOM_AIE2_ARRAY_BINDING_KIND_BUFFER);
  EXPECT_EQ(plan.bindings[0].access, (LOOM_AIE2_ARRAY_BINDING_ACCESS_READ |
                                      LOOM_AIE2_ARRAY_BINDING_ACCESS_WRITE));
  EXPECT_EQ(plan.bindings[0].minimum_alignment, 4u);
  EXPECT_GE(plan.bindings[0].minimum_byte_length, 160u);

  ASSERT_EQ(plan.lock_count, 2u);
  EXPECT_EQ(plan.locks[0].tile.column, 0u);
  EXPECT_EQ(plan.locks[0].tile.row, 2u);
  EXPECT_EQ(plan.locks[0].lock, 0u);
  EXPECT_EQ(plan.locks[0].value, 1);
  EXPECT_EQ(plan.locks[1].lock, 1u);
  EXPECT_EQ(plan.locks[1].value, 0);

  ASSERT_EQ(plan.group_count, 2u);
  EXPECT_EQ(plan.groups[0].action_count, 2u);
  EXPECT_EQ(plan.groups[0].completion, LOOM_AIE2_ARRAY_COMPLETION_GROUP);
  EXPECT_EQ(plan.groups[1].action_count, 1u);
  EXPECT_EQ(plan.groups[1].completion, LOOM_AIE2_ARRAY_COMPLETION_DMA_IDLE);
  ASSERT_EQ(plan.action_count, 3u);
  EXPECT_EQ(plan.actions[0].kind, LOOM_AIE2_ARRAY_ACTION_PROGRAM_RUN);
  EXPECT_EQ(plan.actions[1].kind, LOOM_AIE2_ARRAY_ACTION_DMA_LOAD);
  EXPECT_EQ(plan.actions[2].kind, LOOM_AIE2_ARRAY_ACTION_DMA_STORE);

  ASSERT_EQ(plan.program_count, 1u);
  EXPECT_EQ(plan.programs[0].tile.column, 0u);
  EXPECT_EQ(plan.programs[0].tile.row, 2u);
  EXPECT_EQ(plan.programs[0].storage_bytes, 64u);
  EXPECT_TRUE(plan.programs[0].needs_program_load);
  EXPECT_EQ(plan.programs[0].completion, LOOM_AIE2_ARRAY_COMPLETION_CORE_DONE);
  EXPECT_EQ(plan.programs[0].core_control_address, UINT64_C(0x02232000));
  EXPECT_EQ(plan.programs[0].core_status_address, UINT64_C(0x02232004));
  EXPECT_EQ(plan.program_load_count, 1u);

  ASSERT_EQ(plan.dma_count, 2u);
  const loom_aie2_array_dma_plan_t& load = plan.dmas[0];
  EXPECT_TRUE(load.load);
  EXPECT_EQ(load.transport, LOOM_AIE2_ARRAY_DMA_EXTERNAL);
  EXPECT_EQ(load.local_tile.column, 0u);
  EXPECT_EQ(load.local_tile.row, 2u);
  EXPECT_EQ(load.local_offset, 0u);
  EXPECT_EQ(load.length, 16u);
  EXPECT_EQ(load.binding, 0u);
  EXPECT_EQ(load.binding_offset, 0u);
  EXPECT_EQ(load.span_byte_length, 16u);
  EXPECT_EQ(load.dimension_count, 0u);
  EXPECT_EQ(load.acquire_lock, 0u);
  EXPECT_EQ(load.release_lock, 1u);
  EXPECT_EQ(load.shim_endpoint.tile.row, 0u);
  EXPECT_EQ(load.shim_endpoint.direction,
            LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM);
  EXPECT_EQ(load.shim_endpoint.engine, 0u);
  EXPECT_EQ(load.shim_endpoint.descriptor, 0u);
  EXPECT_EQ(load.shim_endpoint.descriptor_word_count, 8u);
  EXPECT_EQ(load.compute_endpoint.direction,
            LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY);
  EXPECT_EQ(load.compute_endpoint.engine, 0u);
  EXPECT_EQ(load.compute_endpoint.descriptor_word_count, 6u);
  EXPECT_EQ(load.compute_endpoint.descriptor_words[0] & 0x3fffu, 4u);
  EXPECT_NE(load.compute_endpoint.descriptor_words[5] & (1u << 25), 0u);
  EXPECT_GT(load.route_count, 0u);
  EXPECT_EQ(load.completion, LOOM_AIE2_ARRAY_COMPLETION_DMA_IDLE);

  const loom_aie2_array_dma_plan_t& store = plan.dmas[1];
  EXPECT_FALSE(store.load);
  EXPECT_EQ(store.binding_offset, 0u);
  EXPECT_EQ(store.local_offset, 64u);
  EXPECT_EQ(store.span_byte_length, 160u);
  EXPECT_EQ(store.dimension_count, 2u);
  EXPECT_EQ(store.dimensions[0].step_size, 1u);
  EXPECT_EQ(store.dimensions[0].wrap, 4u);
  EXPECT_EQ(store.dimensions[1].step_size, 12u);
  EXPECT_EQ(store.dimensions[1].wrap, 0u);
  EXPECT_EQ(store.shim_endpoint.direction,
            LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY);
  EXPECT_EQ(store.compute_endpoint.direction,
            LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM);
  EXPECT_GT(store.route_count, 0u);

  const loom_aie2_array_tile_plan_t& tile =
      plan.tiles[loom_xdna_array_physical_tile_index(plan.family, {0, 2})];
  EXPECT_EQ(tile.initialized_locks, 2u);
  EXPECT_EQ(tile.initialized_lock_mask, 3u);
  EXPECT_EQ(tile.program_load_count, 1u);
  EXPECT_EQ(tile.max_storage_bytes, 64u);
  EXPECT_EQ(tile.max_dma_channels[0], 1u);
  EXPECT_EQ(tile.max_dma_channels[1], 1u);
  EXPECT_GE(tile.max_descriptor_total, 1u);
  const loom_aie2_array_tile_plan_t& shim =
      plan.tiles[loom_xdna_array_physical_tile_index(plan.family, {0, 0})];
  EXPECT_EQ(shim.kind, LOOM_XDNA_TILE_KIND_SHIM_NOC);
  EXPECT_EQ(shim.max_dma_channels[0], 1u);
  EXPECT_EQ(shim.max_dma_channels[1], 1u);
  EXPECT_EQ(shim.max_descriptor_total, 1u);
  EXPECT_GE(plan.routing.route_count, 2u);
}

TEST_F(Aie2ArrayPlanTest, ReusesResidentProgramAndDetectsReplacement) {
  constexpr char kSource[] = R"(
aie2.target<core> @core
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.core>(@core) @first() asm {
  return
}
low.func.def target<amd.xdna.aie2.core>(@core) @second() asm {
  return
}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 0}) @entry() asm {
  group 2
  program.run @first, 0, 2
  program.run @first, 0, 3
  group 1
  program.run @first, 0, 2
  group 1
  program.run @second, 0, 2
  return
}
)";
  DiagnosticEmissionCapture capture;
  loom_aie2_array_plan_t plan = {};
  ASSERT_TRUE(Plan(kSource, &plan, &capture));
  ASSERT_EQ(plan.program_count, 4u);
  EXPECT_TRUE(plan.programs[0].needs_program_load);
  EXPECT_TRUE(plan.programs[1].needs_program_load);
  EXPECT_FALSE(plan.programs[2].needs_program_load);
  EXPECT_TRUE(plan.programs[3].needs_program_load);
  EXPECT_EQ(plan.program_load_count, 3u);
  EXPECT_EQ(plan.tiles[loom_xdna_array_physical_tile_index(plan.family, {0, 2})]
                .program_load_count,
            2u);
}

TEST_F(Aie2ArrayPlanTest,
       DiagnosesConcurrentCoreConflictEngineExhaustionAndBadLocks) {
  constexpr char kDuplicateCore[] = R"(
aie2.target<core> @core
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.core>(@core) @worker() asm {
  return
}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 0}) @entry() asm {
  group 2
  program.run @worker, 0, 2
  program.run @worker, 0, 2
  return
}
)";
  {
    DiagnosticEmissionCapture capture;
    loom_aie2_array_plan_t plan = {};
    EXPECT_FALSE(Plan(kDuplicateCore, &plan, &capture));
    ASSERT_EQ(capture.emissions.size(), 1u);
    EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_051);
  }

  constexpr char kEngineExhaustion[] = R"(
aie2.target<core> @core
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 1}) @entry() asm {
  lock.init 0, 2, 0, 1
  lock.init 0, 2, 1, 0
  group 3
  dma.load 0, 0, 0, 2, 0, 16 {acquire_lock = 0, release_lock = 1}
  dma.load 0, 16, 0, 2, 16, 16 {acquire_lock = 0, release_lock = 1}
  dma.load 0, 32, 0, 2, 32, 16 {acquire_lock = 0, release_lock = 1}
  return
}
)";
  {
    DiagnosticEmissionCapture capture;
    loom_aie2_array_plan_t plan = {};
    EXPECT_FALSE(Plan(kEngineExhaustion, &plan, &capture));
    ASSERT_EQ(capture.emissions.size(), 1u);
    EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_051);
  }

  constexpr char kUninitializedLock[] = R"(
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 1}) @entry() asm {
  group 1
  dma.load 0, 0, 0, 2, 0, 16 {acquire_lock = 0, release_lock = 1}
  return
}
)";
  {
    DiagnosticEmissionCapture capture;
    loom_aie2_array_plan_t plan = {};
    EXPECT_FALSE(Plan(kUninitializedLock, &plan, &capture));
    ASSERT_EQ(capture.emissions.size(), 1u);
    EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_051);
  }

  constexpr char kInvalidLock[] = R"(
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 0}) @entry() asm {
  lock.init 0, 2, 16, 1
  return
}
)";
  {
    DiagnosticEmissionCapture capture;
    loom_aie2_array_plan_t plan = {};
    EXPECT_FALSE(Plan(kInvalidLock, &plan, &capture));
    ASSERT_EQ(capture.emissions.size(), 1u);
    EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_051);
  }

  constexpr char kBadWordDims[] = R"(
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 1}) @entry() asm {
  lock.init 0, 2, 0, 1
  lock.init 0, 2, 1, 0
  group 1
  dma.store 0, 0, 0, 2, 0, 64 {acquire_lock = 1, release_lock = 0, word_d0_wrap = 3, word_d1_step = 12}
  return
}
)";
  {
    DiagnosticEmissionCapture capture;
    loom_aie2_array_plan_t plan = {};
    EXPECT_FALSE(Plan(kBadWordDims, &plan, &capture));
    ASSERT_EQ(capture.emissions.size(), 1u);
    EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_051);
  }

  constexpr char kBadBinding[] = R"(
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 1}) @entry() asm {
  lock.init 0, 2, 0, 1
  lock.init 0, 2, 1, 0
  group 1
  dma.load 1, 0, 0, 2, 0, 16 {acquire_lock = 0, release_lock = 1}
  return
}
)";
  {
    DiagnosticEmissionCapture capture;
    loom_aie2_array_plan_t plan = {};
    EXPECT_FALSE(Plan(kBadBinding, &plan, &capture));
    ASSERT_EQ(capture.emissions.size(), 1u);
    EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_051);
  }

  constexpr char kUngroupedAction[] = R"(
aie2.target<core> @core
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.core>(@core) @worker() asm {
  return
}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 0}) @entry() asm {
  program.run @worker, 0, 2
  return
}
)";
  {
    DiagnosticEmissionCapture capture;
    loom_aie2_array_plan_t plan = {};
    EXPECT_FALSE(Plan(kUngroupedAction, &plan, &capture));
    ASSERT_EQ(capture.emissions.size(), 1u);
    EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_051);
  }

  constexpr char kBadTile[] = R"(
aie2.target<core> @core
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.core>(@core) @worker() asm {
  return
}
low.func.def target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 0}) @entry() asm {
  group 1
  program.run @worker, 0, 1
  return
}
)";
  {
    DiagnosticEmissionCapture capture;
    loom_aie2_array_plan_t plan = {};
    EXPECT_FALSE(Plan(kBadTile, &plan, &capture));
    ASSERT_EQ(capture.emissions.size(), 1u);
    EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_051);
  }
}

}  // namespace
}  // namespace loom
