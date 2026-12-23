// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/vector_carrier.h"

#include "iree/testing/gtest.h"
#include "loom/ir/types.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"

namespace {

TEST(Aie2VectorCarrierTest, SelectsNativeBucketByPhysicalPayloadWidth) {
  struct TestCase {
    loom_scalar_type_t element_type;
    uint32_t element_count;
    uint16_t reg_class_id;
  };
  const TestCase test_cases[] = {
      {LOOM_SCALAR_TYPE_I8, 16, AIE2_CORE_REG_CLASS_ID_VEC128},
      {LOOM_SCALAR_TYPE_I32, 8, AIE2_CORE_REG_CLASS_ID_VEC256},
      {LOOM_SCALAR_TYPE_BF16, 32, AIE2_CORE_REG_CLASS_ID_VEC512},
      {LOOM_SCALAR_TYPE_F32, 32, AIE2_CORE_REG_CLASS_ID_VEC1024},
      {LOOM_SCALAR_TYPE_I64, 16, AIE2_CORE_REG_CLASS_ID_VEC1024},
  };
  for (const TestCase& test_case : test_cases) {
    SCOPED_TRACE(test_case.reg_class_id);
    const loom_type_t type =
        loom_type_shaped_1d(LOOM_TYPE_VECTOR, test_case.element_type,
                            loom_dim_pack_static(test_case.element_count), 0);
    const loom_aie2_vector_carrier_t carrier =
        loom_aie2_vector_carrier_for_type(type);
    EXPECT_EQ(carrier.kind, LOOM_AIE2_VECTOR_CARRIER_ORDINARY);
    EXPECT_EQ(carrier.reg_class_id, test_case.reg_class_id);
    EXPECT_EQ(carrier.unit_count, 1u);
  }
}

TEST(Aie2VectorCarrierTest, PacksSmallPredicateVectorsInMaskRegister) {
  for (uint32_t lane_count : {1u, 16u, 64u}) {
    SCOPED_TRACE(lane_count);
    const loom_type_t type =
        loom_type_shaped_1d(LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_I1,
                            loom_dim_pack_static(lane_count), 0);
    const loom_aie2_vector_carrier_t carrier =
        loom_aie2_vector_carrier_for_type(type);
    EXPECT_EQ(carrier.kind, LOOM_AIE2_VECTOR_CARRIER_PREDICATE);
    EXPECT_EQ(carrier.reg_class_id, AIE2_CORE_REG_CLASS_ID_EL);
    EXPECT_EQ(carrier.unit_count, 1u);
  }
  const loom_type_t wide = loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_I1, loom_dim_pack_static(65), 0);
  EXPECT_EQ(loom_aie2_vector_carrier_for_type(wide).kind,
            LOOM_AIE2_VECTOR_CARRIER_NONE);
}

TEST(Aie2VectorCarrierTest, RejectsUnsupportedShapesAndFormats) {
  const loom_type_t dynamic = loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_F32, loom_dim_pack_dynamic(0), 0);
  EXPECT_EQ(loom_aie2_vector_carrier_for_type(dynamic).kind,
            LOOM_AIE2_VECTOR_CARRIER_NONE);
  const loom_type_t oversized = loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_F32, loom_dim_pack_static(33), 0);
  EXPECT_EQ(loom_aie2_vector_carrier_for_type(oversized).kind,
            LOOM_AIE2_VECTOR_CARRIER_NONE);
  const loom_type_t fp8 = loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_F8E4M3, loom_dim_pack_static(64), 0);
  EXPECT_EQ(loom_aie2_vector_carrier_for_type(fp8).kind,
            LOOM_AIE2_VECTOR_CARRIER_NONE);
  EXPECT_EQ(loom_aie2_scalar_type_physical_bit_count(LOOM_SCALAR_TYPE_INDEX),
            32u);
  EXPECT_EQ(loom_aie2_scalar_type_physical_bit_count(LOOM_SCALAR_TYPE_OFFSET),
            32u);
}

}  // namespace
