// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/emit/stack_frame.h"

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2/emit/function_envelope.h"

namespace loom {
namespace {

TEST(Aie2StackFrameTest, AlignsFramesToNativeAdjustmentGranularity) {
  iree_arena_block_pool_t pool;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&pool, &arena);
  loom_aie2_stack_layout_t layout = {.arena = &arena};
  uint64_t depth = 0;
  IREE_ASSERT_OK(loom_aie2_stack_layout_append(LOOM_STORAGE_SPACE_STACK, 4, 4,
                                               &layout, &depth));
  EXPECT_EQ(depth, 4u);
  IREE_ASSERT_OK(loom_aie2_stack_layout_append(LOOM_STORAGE_SPACE_STACK, 64, 32,
                                               &layout, &depth));
  EXPECT_EQ(depth, 96u);
  loom_low_storage_layout_record_t records[2] = {};
  loom_low_storage_layout_t source = {.records = records};
  loom_low_storage_layout_pack_reservation(LOOM_STORAGE_SPACE_STACK, 4, 4,
                                           &source.space_sizes,
                                           &records[0].reservation);
  records[0].reservation.byte_size = 4;
  records[0].reservation.byte_alignment = 4;
  loom_low_storage_layout_pack_reservation(LOOM_STORAGE_SPACE_STACK, 64, 32,
                                           &source.space_sizes,
                                           &records[1].reservation);
  source.record_count = 2;
  bool accepted = false;
  loom_aie2_stack_frame_t worker = {};
  IREE_ASSERT_OK(loom_aie2_stack_frame_build(
      nullptr, nullptr, &source, &layout, /*callee_byte_length=*/64,
      /*is_helper=*/false, {}, &accepted, &worker));
  ASSERT_TRUE(accepted);
  EXPECT_EQ(worker.byte_length, 96u);
  EXPECT_EQ(worker.storage_byte_length, 160u);
  EXPECT_EQ(worker.storage_minimum_alignment, 32u);
  EXPECT_EQ(worker.storage_layout.records[0].reservation.byte_offset, 92u);
  EXPECT_EQ(worker.storage_layout.records[1].reservation.byte_offset, 0u);

  loom_aie2_stack_layout_t helper_layout = {.arena = &arena};
  loom_aie2_stack_frame_t helper = {};
  IREE_ASSERT_OK(loom_aie2_stack_frame_build(
      nullptr, nullptr, &source, &helper_layout, /*callee_byte_length=*/0,
      /*is_helper=*/true, {}, &accepted, &helper));
  ASSERT_TRUE(accepted);
  EXPECT_EQ(helper.byte_length, worker.byte_length);
  EXPECT_EQ(helper.storage_byte_length, 0u);
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&pool);
}

TEST(Aie2FunctionEnvelopeTest, AdjustsStackAroundBody) {
  iree_arena_block_pool_t pool;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&pool, &arena);
  const loom_low_descriptor_set_t* descriptors =
      loom_aie2_core_descriptor_set();
  loom_aie2_function_envelope_t envelope = {};
  loom_aie2_function_envelope_build(descriptors, 128, &envelope);
  ASSERT_EQ(envelope.entry.count, 1u);
  ASSERT_EQ(envelope.exit.count, 1u);
  const int64_t entry_immediate[] = {128};
  const int64_t exit_immediate[] = {-128};
  const loom_aie2_encoded_slot_t expected_entry = loom_aie2_descriptor_encode(
      descriptors, AIE2_CORE_DESCRIPTOR_REF_PADDA_SP_IMM, NULL,
      entry_immediate);
  const loom_aie2_encoded_slot_t expected_exit = loom_aie2_descriptor_encode(
      descriptors, AIE2_CORE_DESCRIPTOR_REF_PADDA_SP_IMM, NULL, exit_immediate);
  EXPECT_EQ(envelope.entry.instructions[0].encoded_slot.slot,
            expected_entry.slot);
  EXPECT_EQ(envelope.entry.instructions[0].encoded_slot.value,
            expected_entry.value);
  EXPECT_EQ(envelope.exit.instructions[0].encoded_slot.slot,
            expected_exit.slot);
  EXPECT_EQ(envelope.exit.instructions[0].encoded_slot.value,
            expected_exit.value);
  loom_aie2_function_envelope_t leaf = {};
  loom_aie2_function_envelope_build(descriptors, 0, &leaf);
  EXPECT_EQ(leaf.entry.count, 0u);
  EXPECT_EQ(leaf.exit.count, 0u);
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&pool);
}

}  // namespace
}  // namespace loom
