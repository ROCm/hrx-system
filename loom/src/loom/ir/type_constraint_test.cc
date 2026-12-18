// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ir/type_constraint.h"

#include "iree/testing/gtest.h"
#include "loom/ir/scalar_type.h"

namespace {

TEST(TypeConstraintTest, PayloadScalar) {
  const loom_scalar_type_t accepted_types[] = {
      LOOM_SCALAR_TYPE_I1,     LOOM_SCALAR_TYPE_I8,  LOOM_SCALAR_TYPE_I16,
      LOOM_SCALAR_TYPE_I32,    LOOM_SCALAR_TYPE_I64, LOOM_SCALAR_TYPE_F8E4M3,
      LOOM_SCALAR_TYPE_F8E5M2, LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_BF16,
      LOOM_SCALAR_TYPE_F32,    LOOM_SCALAR_TYPE_F64,
  };
  for (loom_scalar_type_t type : accepted_types) {
    EXPECT_TRUE(loom_type_satisfies_constraint(
        loom_type_scalar(type), LOOM_TYPE_CONSTRAINT_PAYLOAD_SCALAR));
  }

  const loom_scalar_type_t rejected_types[] = {
      LOOM_SCALAR_TYPE_INDEX,
      LOOM_SCALAR_TYPE_OFFSET,
  };
  for (loom_scalar_type_t type : rejected_types) {
    EXPECT_FALSE(loom_type_satisfies_constraint(
        loom_type_scalar(type), LOOM_TYPE_CONSTRAINT_PAYLOAD_SCALAR));
  }

  loom_type_t vector_i32 = loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_I32, loom_dim_pack_static(1), 0);
  EXPECT_FALSE(loom_type_satisfies_constraint(
      vector_i32, LOOM_TYPE_CONSTRAINT_PAYLOAD_SCALAR));
}

TEST(TypeConstraintTest, BytePatterns) {
  const loom_scalar_type_t accepted_types[] = {
      LOOM_SCALAR_TYPE_I8,  LOOM_SCALAR_TYPE_I16,    LOOM_SCALAR_TYPE_I32,
      LOOM_SCALAR_TYPE_I64, LOOM_SCALAR_TYPE_F8E4M3, LOOM_SCALAR_TYPE_F8E5M2,
      LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_BF16,   LOOM_SCALAR_TYPE_F32,
      LOOM_SCALAR_TYPE_F64,
  };
  for (loom_scalar_type_t type : accepted_types) {
    EXPECT_TRUE(loom_type_satisfies_constraint(
        loom_type_scalar(type), LOOM_TYPE_CONSTRAINT_BYTE_PATTERN_SCALAR));
    loom_type_t vector_type =
        loom_type_shaped_1d(LOOM_TYPE_VECTOR, type, loom_dim_pack_static(1), 0);
    EXPECT_TRUE(loom_type_satisfies_constraint(
        vector_type, LOOM_TYPE_CONSTRAINT_BYTE_PATTERN_ELEMENT));
  }

  const loom_scalar_type_t rejected_types[] = {
      LOOM_SCALAR_TYPE_INDEX,
      LOOM_SCALAR_TYPE_OFFSET,
      LOOM_SCALAR_TYPE_I1,
  };
  for (loom_scalar_type_t type : rejected_types) {
    EXPECT_FALSE(loom_type_satisfies_constraint(
        loom_type_scalar(type), LOOM_TYPE_CONSTRAINT_BYTE_PATTERN_SCALAR));
    loom_type_t vector_type =
        loom_type_shaped_1d(LOOM_TYPE_VECTOR, type, loom_dim_pack_static(1), 0);
    EXPECT_FALSE(loom_type_satisfies_constraint(
        vector_type, LOOM_TYPE_CONSTRAINT_BYTE_PATTERN_ELEMENT));
  }

  loom_type_t vector_i32 = loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_I32, loom_dim_pack_static(1), 0);
  EXPECT_FALSE(loom_type_satisfies_constraint(
      vector_i32, LOOM_TYPE_CONSTRAINT_BYTE_PATTERN_SCALAR));
  EXPECT_FALSE(loom_type_satisfies_constraint(
      loom_type_scalar(LOOM_SCALAR_TYPE_I32),
      LOOM_TYPE_CONSTRAINT_BYTE_PATTERN_ELEMENT));
}

TEST(TypeConstraintTest, ExactI32) {
  EXPECT_TRUE(loom_type_satisfies_constraint(
      loom_type_scalar(LOOM_SCALAR_TYPE_I32), LOOM_TYPE_CONSTRAINT_I32));
  EXPECT_FALSE(loom_type_satisfies_constraint(
      loom_type_scalar(LOOM_SCALAR_TYPE_I64), LOOM_TYPE_CONSTRAINT_I32));
}

TEST(TypeConstraintTest, ErrorIsIndependentOfItsTargetRepresentation) {
  const loom_type_t error = loom_type_error();
  EXPECT_TRUE(
      loom_type_satisfies_constraint(error, LOOM_TYPE_CONSTRAINT_ERROR));
  EXPECT_FALSE(loom_type_satisfies_constraint(error, LOOM_TYPE_CONSTRAINT_I32));
  EXPECT_FALSE(loom_type_satisfies_constraint(
      error, LOOM_TYPE_CONSTRAINT_MANAGED_REFERENCE));
  EXPECT_FALSE(loom_type_satisfies_constraint(
      loom_type_scalar(LOOM_SCALAR_TYPE_I32), LOOM_TYPE_CONSTRAINT_ERROR));
  EXPECT_FALSE(loom_type_satisfies_constraint(
      loom_type_reference(LOOM_REFERENCE_OWNERSHIP_OWNED, 1, 2, 3),
      LOOM_TYPE_CONSTRAINT_ERROR));
}

TEST(TypeConstraintTest, Group) {
  const loom_type_t group =
      loom_type_group_2d(loom_dim_pack_static(2), loom_dim_pack_static(4));
  EXPECT_TRUE(
      loom_type_satisfies_constraint(group, LOOM_TYPE_CONSTRAINT_GROUP));
  EXPECT_FALSE(loom_type_satisfies_constraint(loom_type_pool(),
                                              LOOM_TYPE_CONSTRAINT_GROUP));
}

TEST(TypeConstraintTest, ManagedReferences) {
  for (loom_reference_ownership_t ownership : {
           LOOM_REFERENCE_OWNERSHIP_OWNED,
           LOOM_REFERENCE_OWNERSHIP_BORROWED,
       }) {
    const loom_type_t type = loom_type_reference(ownership, 1, 2, 3);
    EXPECT_TRUE(loom_type_satisfies_constraint(
        type, LOOM_TYPE_CONSTRAINT_MANAGED_REFERENCE));
    EXPECT_FALSE(
        loom_type_satisfies_constraint(type, LOOM_TYPE_CONSTRAINT_SCALAR));
  }
  for (loom_type_t type : {loom_type_scalar(LOOM_SCALAR_TYPE_I64),
                           loom_type_pool(), loom_type_buffer()}) {
    EXPECT_FALSE(loom_type_satisfies_constraint(
        type, LOOM_TYPE_CONSTRAINT_MANAGED_REFERENCE));
  }
}

}  // namespace
