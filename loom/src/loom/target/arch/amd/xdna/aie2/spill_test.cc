// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/emit/spill.h"

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/codegen/low/allocation/spill_plan.h"
#include "loom/codegen/low/builder.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2/emit/stack_frame.h"
#include "loom/target/registers.h"

namespace loom {
namespace {

struct DiagnosticCapture {
  uint32_t count = 0;
};

iree_status_t CaptureDiagnostic(void* user_data,
                                const loom_diagnostic_emission_t* emission) {
  (void)emission;
  ++static_cast<DiagnosticCapture*>(user_data)->count;
  return iree_ok_status();
}

class Aie2SpillTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool_);
    iree_arena_initialize(&pool_, &arena_);
    loom_context_initialize(iree_allocator_system(), &context_);
    iree_host_size_t count = 0;
    const loom_op_vtable_t* const* vtables = loom_low_dialect_vtables(&count);
    IREE_ASSERT_OK(loom_context_register_dialect(&context_, LOOM_DIALECT_LOW,
                                                 vtables, (uint16_t)count));
    IREE_ASSERT_OK(loom_context_finalize(&context_));
    IREE_ASSERT_OK(loom_module_allocate(&context_, IREE_SV("spill"), &pool_,
                                        nullptr, iree_allocator_system(),
                                        &module_));
    loom_builder_initialize(module_, &module_->arena,
                            loom_module_block(module_), &builder_);
  }

  void TearDown() override {
    loom_module_free(module_);
    loom_context_deinitialize(&context_);
    iree_arena_deinitialize(&arena_);
    iree_arena_block_pool_deinitialize(&pool_);
  }

  void PlanTransfer(uint16_t reg_class_id, uint32_t units, uint32_t bytes,
                    uint32_t alignment, uint64_t initial_stack_bytes,
                    bool expect_accepted, uint32_t expect_diagnostics,
                    bool inspect_ops, int64_t expect_immediate,
                    bool expect_far = false) {
    const loom_low_descriptor_set_t* descriptors =
        loom_aie2_core_descriptor_set();
    const loom_type_t type =
        loom_low_register_type(descriptors->stable_id, reg_class_id, units);
    loom_value_id_t value;
    IREE_ASSERT_OK(loom_module_define_value(module_, type, &value));
    loom_low_allocation_table_t table = {
        .module = module_,
        .function_op = NULL,
        .target = {.descriptor_set = descriptors},
    };
    const loom_low_allocation_spill_plan_t spill = {
        .value_id = value,
        .slot_space = LOOM_LOW_SPILL_SLOT_SPACE_STACK,
        .byte_size = bytes,
        .byte_alignment = alignment,
    };
    loom_low_spill_materialization_action_t actions[] = {
        {.kind = LOOM_LOW_SPILL_MATERIALIZATION_ACTION_DEFINITION_STORE},
        {.kind = LOOM_LOW_SPILL_MATERIALIZATION_ACTION_OPERAND_RELOAD},
    };
    const loom_low_spill_materialization_instruction_t instructions[] = {
        {.action_index_and_after = 0},
        {.action_index_and_after = 1},
    };
    const loom_low_spill_materialization_record_t record = {
        .store_count = 1,
        .store_bytes = bytes,
        .reload_count = 1,
        .reload_bytes = bytes,
    };
    const loom_low_spill_materialization_plan_t materialization = {
        .actions = actions,
        .action_count = 2,
        .instructions = instructions,
        .instruction_count = 2,
        .records = &record,
        .record_count = 1,
    };
    loom_aie2_stack_layout_t layout = {
        .arena = &arena_,
        .byte_length = initial_stack_bytes,
    };
    DiagnosticCapture capture;
    const iree_diagnostic_emitter_t emitter = {CaptureDiagnostic, &capture};
    loom_low_spill_materialization_traffic_plan_t plan = {};
    bool accepted = false;
    IREE_ASSERT_OK(loom_aie2_spill_plan(&layout, &table, &spill, 1,
                                        &materialization, &arena_, emitter,
                                        &accepted, &plan));
    EXPECT_EQ(accepted, expect_accepted);
    EXPECT_EQ(capture.count, expect_diagnostics);
    if (!expect_accepted) {
      return;
    }
    if (!inspect_ops) {
      return;
    }
    loom_op_t* anchor = loom_module_block(module_)->last_op;
    loom_low_spill_materialized_action_t emitted = {};
    IREE_ASSERT_OK(plan.emit(plan.user_data, 0, &builder_,
                             LOOM_VALUE_ID_INVALID, value,
                             LOOM_LOCATION_UNKNOWN, &arena_, &emitted));
    bool saw_store = false;
    uint32_t low_op_count = 0;
    loom_op_t* first =
        anchor ? anchor->next_op : loom_module_block(module_)->first_op;
    for (loom_op_t* op = first; op != NULL; op = op->next_op) {
      if (loom_low_op_isa(op)) {
        saw_store = true;
        ++low_op_count;
        if (!expect_far) {
          const loom_low_descriptor_t* descriptor =
              &descriptors->descriptors[loom_low_op_descriptor(op)];
          const loom_low_descriptor_layout_t* descriptor_layout =
              loom_low_descriptor_layout(descriptors, descriptor);
          ASSERT_EQ(descriptor_layout->immediate_count, 1u);
          EXPECT_EQ(loom_attr_as_i64(loom_low_op_attrs(op).entries[0].value),
                    expect_immediate);
        }
      }
    }
    EXPECT_TRUE(saw_store);
    if (expect_far) {
      EXPECT_EQ(low_op_count, 3u);
    }
    anchor = loom_module_block(module_)->last_op;
    IREE_ASSERT_OK(plan.emit(plan.user_data, 1, &builder_,
                             LOOM_VALUE_ID_INVALID, value,
                             LOOM_LOCATION_UNKNOWN, &arena_, &emitted));
    EXPECT_NE(emitted.value_id, LOOM_VALUE_ID_INVALID);
  }

  iree_arena_block_pool_t pool_;
  iree_arena_allocator_t arena_;
  loom_context_t context_ = {};
  loom_module_t* module_ = nullptr;
  loom_builder_t builder_ = {};
};

TEST_F(Aie2SpillTest, EmitsScalarStackStoreAndReload) {
  PlanTransfer(AIE2_CORE_REG_CLASS_ID_ER, 1, 4, 4, 0, true, 0, true, -4);
}

TEST_F(Aie2SpillTest, AcceptsDeepestScalarSpillImmediate) {
  PlanTransfer(AIE2_CORE_REG_CLASS_ID_ER, 1, 4, 4, 8188, true, 0, true, -8192);
}

TEST_F(Aie2SpillTest, EmitsFarScalarStackStoreAndReloadThroughPointer) {
  PlanTransfer(AIE2_CORE_REG_CLASS_ID_ER, 1, 4, 4, 8192, true, 0, true, 0,
               /*expect_far=*/true);
}

TEST_F(Aie2SpillTest, EmitsVector256StackStoreAndReload) {
  PlanTransfer(AIE2_CORE_REG_CLASS_ID_VEC256, 1, 32, 32, 0, true, 0, true, -32);
}

TEST_F(Aie2SpillTest, EmitsFarPointerStackStoreAndReloadThroughPointer) {
  PlanTransfer(AIE2_CORE_REG_CLASS_ID_EP, 1, 4, 4, 8192, true, 0, true, 0,
               /*expect_far=*/true);
}

TEST_F(Aie2SpillTest, EmitsFarVector128StackStoreAndReloadThroughPointer) {
  PlanTransfer(AIE2_CORE_REG_CLASS_ID_VEC128, 1, 16, 16, 70000, true, 0, true,
               0,
               /*expect_far=*/true);
}

TEST_F(Aie2SpillTest, RejectsUnsupportedMultiPieceCarriers) {
  PlanTransfer(AIE2_CORE_REG_CLASS_ID_VEC512, 1, 64, 32, 0, false, 1, false, 0);
  PlanTransfer(AIE2_CORE_REG_CLASS_ID_VEC1024, 1, 128, 32, 0, false, 1, false,
               0);
  PlanTransfer(AIE2_CORE_REG_CLASS_ID_ACC512, 1, 64, 32, 0, false, 1, false, 0);
  PlanTransfer(AIE2_CORE_REG_CLASS_ID_ACC1024, 1, 128, 32, 0, false, 1, false,
               0);
  PlanTransfer(AIE2_CORE_REG_CLASS_ID_EL, 1, 8, 4, 0, false, 1, false, 0);
  PlanTransfer(AIE2_CORE_REG_CLASS_ID_ED, 1, 8, 4, 0, false, 1, false, 0);
  PlanTransfer(AIE2_CORE_REG_CLASS_ID_EDS, 1, 8, 4, 0, false, 1, false, 0);
}

}  // namespace
}  // namespace loom
