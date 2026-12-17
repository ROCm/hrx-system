// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/import/cxx/binding/operation_projection.h"

#include <string_view>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/import/cxx/binding/scalar_bindings.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/op_registry.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"

namespace loom::cxx_import {
namespace {

TEST(OperationProjection, RegisteredAndSourceProjectionsAreDisjoint) {
  loom_context_t context;
  loom_context_initialize(iree_allocator_system(), &context);
  IREE_ASSERT_OK(loom_op_registry_register_all_dialects(&context));
  IREE_ASSERT_OK(loom_context_finalize(&context));
  const auto& names = context.op_name_table;
  for (uint32_t i = 0; i < names.capacity; ++i) {
    const auto& entry = names.entries[i];
    if (!entry.vtable) {
      continue;
    }
    std::string_view name(entry.name.data, entry.name.size);
    EXPECT_EQ(project_source_operation(name), OperationProjection{}) << name;
    if (loom_cxx_scalar_binding_for_op(entry.kind)) {
      EXPECT_EQ(project_registered_operation(entry.kind), OperationProjection{})
          << name;
    }
  }
  loom_context_deinitialize(&context);
}

TEST(OperationProjection, MembersShareDialectsAcrossOwners) {
  EXPECT_EQ(project_registered_operation(LOOM_OP_BUFFER_FENCE),
            OperationProjection(FixedOperation::Fence));
  EXPECT_EQ(project_registered_operation(LOOM_OP_VIEW_ATOMIC_LOAD),
            OperationProjection(AtomicIntrinsic::Operation::Load));
  EXPECT_EQ(project_registered_operation(LOOM_OP_KERNEL_SUBGROUP_ID),
            OperationProjection(KernelCollectiveIntrinsic::Operation::Id));
  EXPECT_EQ(project_registered_operation(LOOM_OP_VECTOR_MMA),
            OperationProjection(FragmentIntrinsic::Operation::Mma));
  EXPECT_EQ(project_registered_operation(LOOM_OP_VECTOR_BITUNPACKS),
            OperationProjection(ShapedIntrinsic::Member::BitUnpackSigned));
  EXPECT_EQ(project_registered_operation(LOOM_OP_VECTOR_BITUNPACKU),
            OperationProjection(ShapedIntrinsic::Member::BitUnpackUnsigned));
  EXPECT_EQ(project_registered_operation(LOOM_OP_VECTOR_TABLE_LOOKUP),
            OperationProjection(ShapedIntrinsic::Member::TableLookup));
}

TEST(OperationProjection, SourceFormsKeepTheirOwnTypeRules) {
  EXPECT_EQ(project_source_operation("vector.add"),
            OperationProjection(VectorArithmeticIntrinsic::Family::Add));
  EXPECT_EQ(project_source_operation("buffer.cast"),
            OperationProjection(BufferIntrinsic::Operation::Cast));
  EXPECT_EQ(project_source_operation("view.element"),
            OperationProjection(ViewIntrinsic::Operation::Element));
  EXPECT_EQ(project_source_operation("low.assembly"),
            OperationProjection(FixedOperation::Assembly));
  EXPECT_EQ(project_source_operation("vector.addi"), OperationProjection{});
  EXPECT_EQ(project_registered_operation(LOOM_OP_VECTOR_ADDI),
            OperationProjection{});
  EXPECT_EQ(project_registered_operation(LOOM_OP_SCALAR_EXPF),
            OperationProjection{});
}

}  // namespace
}  // namespace loom::cxx_import
