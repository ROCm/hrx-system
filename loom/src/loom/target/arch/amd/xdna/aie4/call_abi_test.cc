// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/call_abi.h"

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/target/arch/amd/xdna/aie4/core_descriptors.h"
#include "loom/target/registers.h"

namespace loom {
namespace {

class CallAbiTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool_);
    loom_context_initialize(iree_allocator_system(), &context_);
    IREE_ASSERT_OK(loom_context_finalize(&context_));
    IREE_ASSERT_OK(loom_module_allocate(&context_, IREE_SV("call"), &pool_,
                                        nullptr, iree_allocator_system(),
                                        &module_));
  }

  void TearDown() override {
    loom_module_free(module_);
    loom_context_deinitialize(&context_);
    iree_arena_block_pool_deinitialize(&pool_);
  }

  loom_value_id_t Value(uint16_t bank, uint16_t units = 1) {
    loom_value_id_t value;
    IREE_CHECK_OK(loom_module_define_value(
        module_,
        loom_low_register_type(AIE4_CORE_DESCRIPTOR_SET_ID, bank, units),
        &value));
    return value;
  }

  // Low signatures whose value types feed the allocator.
  loom_module_t* module_ = nullptr;
  // Context owning type information.
  loom_context_t context_ = {};
  // Storage for the module and the derived clobber list.
  iree_arena_block_pool_t pool_ = {};
};

TEST_F(CallAbiTest, TupleAssignmentsAndClobbersUseTheirOwnCoordinates) {
  const uint16_t x = AIE4_CORE_REG_CLASS_ID_AIE4_X;
  const uint16_t x0 = AIE4_CORE_REG_CLASS_ID_AIE4_X0;
  const uint16_t p = AIE4_CORE_REG_CLASS_ID_AIE4_P;
  const auto* set = loom_aie4_core_descriptor_set();
  const loom_value_id_t values[] = {Value(x0), Value(x, 2), Value(x), Value(p)};
  loom_low_allocation_abi_location_t locations[IREE_ARRAYSIZE(values)] = {};
  loom_aie4_register_set_t writes = {};
  ASSERT_TRUE(loom_aie4_call_bind_values(
      module_, values, IREE_ARRAYSIZE(values), false, locations, &writes));
  // X0 aliases the first X. The pair skips its odd neighbor, which the next
  // singleton can fill; P0 is independent. All four bindings are ordinals.
  constexpr uint32_t bases[] = {0, 2, 1, 0};
  for (size_t i = 0; i < IREE_ARRAYSIZE(values); ++i) {
    EXPECT_EQ(locations[i].location_base, bases[i]);
  }
  iree_arena_allocator_t arena;
  iree_arena_initialize(&pool_, &arena);
  loom_low_call_clobber_list_t effects = {};
  IREE_EXPECT_OK(loom_aie4_call_clobbers(&writes, &arena, &effects));
  EXPECT_EQ(effects.count, 5u);
  if (effects.count == 5) {
    for (uint16_t i = 0; i < 4; ++i) {
      EXPECT_EQ(effects.values[i].register_class, x);
      EXPECT_EQ(effects.values[i].location,
                loom_low_descriptor_set_physical_register_candidate(set, x, i));
    }
    EXPECT_EQ(effects.values[4].register_class, p);
    EXPECT_EQ(effects.values[4].location, 0u);
  }
  iree_arena_deinitialize(&arena);
}

TEST_F(CallAbiTest, LeafUsesAllPointerArgumentsAndNonleafCanSaveItsLink) {
  loom_value_id_t pointers[8];
  for (auto& pointer : pointers) {
    pointer = Value(AIE4_CORE_REG_CLASS_ID_AIE4_P);
  }
  loom_low_allocation_abi_location_t locations[IREE_ARRAYSIZE(pointers)] = {};
  loom_aie4_register_set_t writes = {};
  EXPECT_TRUE(loom_aie4_call_bind_values(module_, pointers, 8, false, locations,
                                         &writes));
  EXPECT_TRUE(loom_aie4_call_bind_values(module_, pointers, 7, true, locations,
                                         &writes));
  EXPECT_FALSE(loom_aie4_call_bind_values(module_, pointers, 8, true, locations,
                                          &writes));
}

}  // namespace
}  // namespace loom
