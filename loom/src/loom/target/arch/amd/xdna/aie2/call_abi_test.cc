// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/call_abi.h"

#include "iree/testing/gtest.h"
#include "loom/ir/types.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2/machine/machine.h"
#include "loom/target/registers.h"

namespace loom {
namespace {

loom_type_t ScalarType(loom_scalar_type_t element) {
  return loom_type_scalar(element);
}

TEST(Aie2CallAbiTest, ClassifiesSourceAndLowSignatureTypes) {
  loom_aie2_call_abi_requirements_t requirements = {0};
  ASSERT_TRUE(loom_aie2_call_abi_add_source_type(
      ScalarType(LOOM_SCALAR_TYPE_I32), &requirements));
  ASSERT_TRUE(loom_aie2_call_abi_add_source_type(
      ScalarType(LOOM_SCALAR_TYPE_I64), &requirements));
  ASSERT_TRUE(
      loom_aie2_call_abi_add_source_type(loom_type_buffer(), &requirements));
  const loom_type_t vector = loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_F32, loom_dim_pack_static(16), 0);
  ASSERT_TRUE(loom_aie2_call_abi_add_source_type(vector, &requirements));
  EXPECT_EQ(requirements.scalar_units, 3u);
  EXPECT_EQ(requirements.pointer_units, 1u);
  EXPECT_EQ(requirements.vec512_units, 1u);
  EXPECT_TRUE(loom_aie2_call_abi_requirements_fit(requirements));
  EXPECT_TRUE(loom_aie2_call_abi_results_fit(
      (loom_aie2_call_abi_requirements_t){.scalar_units = 2}));
  EXPECT_FALSE(loom_aie2_call_abi_results_fit(
      (loom_aie2_call_abi_requirements_t){.scalar_units = 3}));

  const loom_type_t fp8 = loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_F8E4M3, loom_dim_pack_static(64), 0);
  EXPECT_FALSE(loom_aie2_call_abi_add_source_type(fp8, &requirements));

  const loom_type_t low = loom_low_register_type(AIE2_CORE_DESCRIPTOR_SET_ID,
                                                 AIE2_CORE_REG_CLASS_ID_ER, 1);
  loom_aie2_call_abi_requirements_t low_requirements = {0};
  ASSERT_TRUE(loom_aie2_call_abi_add_low_type(low, &low_requirements));
  EXPECT_EQ(low_requirements.scalar_units, 1u);
}

TEST(Aie2CallAbiTest, SelectsArgumentRegistersInDocumentedOrder) {
  const loom_low_descriptor_set_t* set = loom_aie2_core_descriptor_set();
  (void)set;
  const loom_type_t scalar = loom_low_register_type(
      AIE2_CORE_DESCRIPTOR_SET_ID, AIE2_CORE_REG_CLASS_ID_ER, 1);
  const loom_type_t pointer = loom_low_register_type(
      AIE2_CORE_DESCRIPTOR_SET_ID, AIE2_CORE_REG_CLASS_ID_EP, 1);
  const loom_type_t vector = loom_low_register_type(
      AIE2_CORE_DESCRIPTOR_SET_ID, AIE2_CORE_REG_CLASS_ID_VEC512, 1);
  loom_aie2_call_abi_requirements_t cursor = {0};
  const auto scalar0 = loom_aie2_call_abi_select_location(scalar, &cursor);
  const auto scalar1 = loom_aie2_call_abi_select_location(scalar, &cursor);
  const auto pointer0 = loom_aie2_call_abi_select_location(pointer, &cursor);
  const auto vector0 = loom_aie2_call_abi_select_location(vector, &cursor);
  EXPECT_EQ(scalar0.location_base,
            loom_aie2_machine_find_physical_register(IREE_SV("r0")));
  EXPECT_EQ(scalar1.location_base,
            loom_aie2_machine_find_physical_register(IREE_SV("r1")));
  EXPECT_EQ(pointer0.location_base,
            loom_aie2_machine_find_physical_register(IREE_SV("p0")));
  EXPECT_EQ(vector0.location_base,
            loom_aie2_machine_find_physical_register(IREE_SV("x0")));
  EXPECT_EQ(vector0.descriptor_reg_class_id, AIE2_CORE_REG_CLASS_ID_VEC512);
}

TEST(Aie2CallAbiTest, ReservesCalleeSavedPhysicalRegisters) {
  const loom_low_allocation_reserved_range_t* ranges = NULL;
  const iree_host_size_t count = loom_aie2_call_abi_reserved_ranges(&ranges);
  ASSERT_EQ(count, 10u);
  const iree_string_view_t expected[] = {
      IREE_SV("r16"), IREE_SV("r17"), IREE_SV("r18"), IREE_SV("r19"),
      IREE_SV("r20"), IREE_SV("r21"), IREE_SV("r22"), IREE_SV("r23"),
      IREE_SV("p6"),  IREE_SV("p7"),
  };
  for (iree_host_size_t i = 0; i < count; ++i) {
    EXPECT_EQ(ranges[i].location_base,
              loom_aie2_machine_find_physical_register(expected[i]));
    EXPECT_EQ(ranges[i].location_count, 1u);
    EXPECT_EQ(ranges[i].location_kind,
              LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER);
  }
}

}  // namespace
}  // namespace loom
