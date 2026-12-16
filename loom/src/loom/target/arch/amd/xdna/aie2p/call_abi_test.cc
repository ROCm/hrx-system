// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2p/call_abi.h"

#include "iree/testing/gtest.h"
#include "loom/ir/scalar_type.h"
#include "loom/target/arch/amd/xdna/aie2p/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2p/machine/machine.h"
#include "loom/target/registers.h"

namespace loom {
namespace {

TEST(Aie2pCallAbiTest, ClassifiesCompleteScalarFamily) {
  for (loom_scalar_type_t scalar_type = LOOM_SCALAR_TYPE_INDEX;
       scalar_type < LOOM_SCALAR_TYPE_COUNT_; ++scalar_type) {
    loom_aie2p_call_abi_requirements_t requirements = {};
    const bool supported = loom_aie2p_call_abi_add_source_type(
        loom_type_scalar(scalar_type), &requirements);
    const bool expected = scalar_type != LOOM_SCALAR_TYPE_I64 &&
                          scalar_type != LOOM_SCALAR_TYPE_F64;
    EXPECT_EQ(supported, expected) << static_cast<int>(scalar_type);
    if (expected) {
      EXPECT_EQ(requirements.scalar_count, 1);
      EXPECT_EQ(requirements.pointer_count, 0);
    }
  }
}

TEST(Aie2pCallAbiTest, ClassifiesPointerAndLowCarriers) {
  loom_aie2p_call_abi_requirements_t requirements = {};
  EXPECT_TRUE(
      loom_aie2p_call_abi_add_source_type(loom_type_buffer(), &requirements));
  EXPECT_EQ(requirements.scalar_count, 0);
  EXPECT_EQ(requirements.pointer_count, 1);

  requirements = {};
  EXPECT_TRUE(loom_aie2p_call_abi_add_low_type(
      loom_low_register_type(AIE2P_CORE_DESCRIPTOR_SET_ID,
                             AIE2P_CORE_REG_CLASS_ID_AIE2P_ER, 1),
      &requirements));
  EXPECT_TRUE(loom_aie2p_call_abi_add_low_type(
      loom_low_register_type(AIE2P_CORE_DESCRIPTOR_SET_ID,
                             AIE2P_CORE_REG_CLASS_ID_AIE2P_EP, 1),
      &requirements));
  EXPECT_EQ(requirements.scalar_count, 1);
  EXPECT_EQ(requirements.pointer_count, 1);
}

TEST(Aie2pCallAbiTest, RejectsNonAbiLowCarriers) {
  loom_aie2p_call_abi_requirements_t requirements = {};
  EXPECT_FALSE(loom_aie2p_call_abi_add_low_type(
      loom_low_register_type(AIE2P_CORE_DESCRIPTOR_SET_ID,
                             AIE2P_CORE_REG_CLASS_ID_AIE2P_ER, 2),
      &requirements));
  EXPECT_FALSE(loom_aie2p_call_abi_add_low_type(
      loom_low_register_type(AIE2P_CORE_DESCRIPTOR_SET_ID,
                             AIE2P_CORE_REG_CLASS_ID_AIE2P_VEC256, 3),
      &requirements));
  EXPECT_FALSE(loom_aie2p_call_abi_add_low_type(
      loom_low_register_type(AIE2P_CORE_DESCRIPTOR_SET_ID + 1,
                             AIE2P_CORE_REG_CLASS_ID_AIE2P_ER, 1),
      &requirements));
}

TEST(Aie2pCallAbiTest, EnforcesIndependentRegisterBankCapacity) {
  loom_aie2p_call_abi_requirements_t requirements = {
      .scalar_count = LOOM_AIE2P_CALL_ABI_SCALAR_REGISTER_COUNT,
  };
  EXPECT_TRUE(loom_aie2p_call_abi_requirements_fit(requirements));
  ++requirements.scalar_count;
  EXPECT_FALSE(loom_aie2p_call_abi_requirements_fit(requirements));

  requirements = {
      .pointer_count = static_cast<uint16_t>(
          loom_aie2p_core_descriptor_set()
              ->reg_classes[AIE2P_CORE_REG_CLASS_ID_AIE2P_EP]
              .allocatable_count -
          2),
  };
  EXPECT_TRUE(loom_aie2p_call_abi_requirements_fit(requirements));
  ++requirements.pointer_count;
  EXPECT_FALSE(loom_aie2p_call_abi_requirements_fit(requirements));
}

TEST(Aie2pCallAbiTest, KeepsLoadFifoPointerTuplesOutsideTheAbi) {
  const loom_low_descriptor_set_t* descriptor_set =
      loom_aie2p_core_descriptor_set();
  const loom_type_t scalar_type = loom_low_register_type(
      AIE2P_CORE_DESCRIPTOR_SET_ID, AIE2P_CORE_REG_CLASS_ID_AIE2P_ER, 1);
  const loom_type_t pointer_type = loom_low_register_type(
      AIE2P_CORE_DESCRIPTOR_SET_ID, AIE2P_CORE_REG_CLASS_ID_AIE2P_EP, 1);
  loom_aie2p_call_abi_requirements_t requirements = {};
  auto location =
      loom_aie2p_call_abi_select_location(scalar_type, &requirements);
  EXPECT_EQ(location.location_base,
            loom_low_descriptor_set_physical_register_candidate(
                descriptor_set, AIE2P_CORE_REG_CLASS_ID_AIE2P_ER, 0));
  for (uint16_t i = 0; i < 4; ++i) {
    location = loom_aie2p_call_abi_select_location(pointer_type, &requirements);
    EXPECT_EQ(location.location_base,
              loom_low_descriptor_set_physical_register_candidate(
                  descriptor_set, AIE2P_CORE_REG_CLASS_ID_AIE2P_EP,
                  LOOM_AIE2P_CALL_ABI_POINTER_REGISTER_OFFSET + i));
  }
}

TEST(Aie2pCallAbiTest, NamedViewsCoverDisjointAlignedTuples) {
  const auto* descriptors = loom_aie2p_core_descriptor_set();
  for (uint16_t bank : {AIE2P_CORE_REG_CLASS_ID_AIE2P_VEC256,
                        AIE2P_CORE_REG_CLASS_ID_AIE2P_MBMS}) {
    loom_aie2p_call_abi_requirements_t admission = {}, cursor = {};
    const uint32_t capacity = descriptors->reg_classes[bank].allocatable_count;
    for (uint32_t base = 0; base < capacity; base += 4) {
      const auto bind = [&](uint32_t units) {
        const auto type =
            loom_low_register_type(AIE2P_CORE_DESCRIPTOR_SET_ID, bank, units);
        EXPECT_TRUE(loom_aie2p_call_abi_add_low_type(type, &admission));
        EXPECT_TRUE(loom_aie2p_call_abi_requirements_fit(admission));
        return loom_aie2p_call_abi_select_location(type, &cursor).location_base;
      };
      auto whole_cursor = cursor;
      const auto whole = loom_aie2p_call_abi_select_location(
          loom_low_register_type(AIE2P_CORE_DESCRIPTOR_SET_ID, bank, 4),
          &whole_cursor);
      const auto* view = loom_low_descriptor_set_find_physical_register_view(
          descriptors, bank, whole.location_base, 4);
      ASSERT_NE(view, nullptr);
      const auto* ordinals =
          loom_low_descriptor_set_physical_register_view_unit_candidate_ordinals(
              descriptors, view);
      EXPECT_EQ(bind(1), loom_low_descriptor_set_physical_register_candidate(
                             descriptors, bank, ordinals[0]));
      // The next pair skips the unused second single.
      const auto* pair = loom_low_descriptor_set_find_physical_register_view(
          descriptors, bank, bind(2), 2);
      ASSERT_NE(pair, nullptr);
      const auto* pair_ordinals =
          loom_low_descriptor_set_physical_register_view_unit_candidate_ordinals(
              descriptors, pair);
      EXPECT_EQ(pair_ordinals[0], ordinals[2]);
      EXPECT_EQ(pair_ordinals[1], ordinals[3]);
    }
    EXPECT_TRUE(loom_aie2p_call_abi_add_low_type(
        loom_low_register_type(AIE2P_CORE_DESCRIPTOR_SET_ID, bank, 1),
        &admission));
    EXPECT_FALSE(loom_aie2p_call_abi_requirements_fit(admission));
  }
}

TEST(Aie2pCallAbiTest, SeparatesBoundaryAndPreservedScalarBanks) {
  const iree_string_view_t expected_registers[] = {
      IREE_SV("r15"), IREE_SV("r18"), IREE_SV("r19"),
      IREE_SV("r20"), IREE_SV("r21"), IREE_SV("r22"),
  };
  static_assert(IREE_ARRAYSIZE(expected_registers) ==
                LOOM_AIE2P_CALL_ABI_PRESERVED_SCALAR_REGISTER_COUNT);
  for (uint16_t i = 0; i < IREE_ARRAYSIZE(expected_registers); ++i) {
    EXPECT_EQ(loom_aie2p_call_abi_preserved_scalar_register(i),
              loom_aie2p_machine_find_physical_register(expected_registers[i]));
  }
}

}  // namespace
}  // namespace loom
