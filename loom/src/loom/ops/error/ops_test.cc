// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/error/ops.h"

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"

namespace {

class ErrorBuilderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool_);
    loom_context_initialize(iree_allocator_system(), &context_);
    iree_host_size_t count = 0;
    const loom_op_vtable_t* const* vtables = loom_error_dialect_vtables(&count);
    IREE_ASSERT_OK(loom_context_register_dialect(&context_, LOOM_DIALECT_ERROR,
                                                 vtables, (uint16_t)count));
    IREE_ASSERT_OK(loom_context_finalize(&context_));
    IREE_ASSERT_OK(loom_module_allocate(&context_, IREE_SV("errors"), &pool_,
                                        nullptr, iree_allocator_system(),
                                        &module_));
    loom_builder_initialize(module_, &module_->arena,
                            loom_module_block(module_), &builder_);
  }

  void TearDown() override {
    loom_module_free(module_);
    loom_context_deinitialize(&context_);
    iree_arena_block_pool_deinitialize(&pool_);
  }

  iree_arena_block_pool_t pool_;
  loom_context_t context_;
  loom_module_t* module_ = nullptr;
  loom_builder_t builder_;
};

TEST_F(ErrorBuilderTest, BuildersSupplyExactTypes) {
  loom_string_id_t message;
  IREE_ASSERT_OK(
      loom_module_intern_string(module_, IREE_SV("no last row"), &message));
  loom_op_t* cause;
  IREE_ASSERT_OK(loom_error_constant_build(
      &builder_, LOOM_ERROR_CONSTANT_BUILD_FLAG_HAS_MESSAGE,
      IREE_STATUS_OUT_OF_RANGE, message, LOOM_LOCATION_UNKNOWN, &cause));
  EXPECT_EQ(loom_error_constant_message(cause), message);
  EXPECT_EQ(loom_error_constant_code(cause), IREE_STATUS_OUT_OF_RANGE);

  loom_op_t* none;
  IREE_ASSERT_OK(
      loom_error_none_build(&builder_, LOOM_LOCATION_UNKNOWN, &none));
  loom_op_t* join;
  IREE_ASSERT_OK(loom_error_join_build(
      &builder_, loom_error_constant_result(cause),
      loom_error_none_result(none), LOOM_LOCATION_UNKNOWN, &join));
  loom_op_t* empty;
  IREE_ASSERT_OK(loom_error_compare_none_build(
      &builder_, loom_error_join_result(join), LOOM_LOCATION_UNKNOWN, &empty));
  EXPECT_TRUE(loom_type_equal(
      loom_module_value_type(module_, loom_error_compare_none_result(empty)),
      loom_type_scalar(LOOM_SCALAR_TYPE_I1)));
  loom_op_t* code;
  IREE_ASSERT_OK(loom_error_code_build(&builder_, loom_error_join_result(join),
                                       LOOM_LOCATION_UNKNOWN, &code));
  for (auto value :
       {loom_error_constant_result(cause), loom_error_none_result(none),
        loom_error_join_result(join)}) {
    EXPECT_TRUE(loom_type_is_error(loom_module_value_type(module_, value)));
  }
  EXPECT_TRUE(loom_type_equal(
      loom_module_value_type(module_, loom_error_code_result(code)),
      loom_type_scalar(LOOM_SCALAR_TYPE_I32)));
}

TEST_F(ErrorBuilderTest, NamedLiteralsMatchCanonicalStatusCodes) {
  loom_op_t* literal;
  IREE_ASSERT_OK(loom_error_constant_build(&builder_, 0, IREE_STATUS_CANCELLED,
                                           LOOM_STRING_ID_INVALID,
                                           LOOM_LOCATION_UNKNOWN, &literal));
  EXPECT_TRUE(loom_attr_is_absent(loom_error_constant_message_attr(literal)));
  const auto* descriptor =
      loom_error_constant_code_descriptor(module_, literal);
  for (uint32_t ordinal = 0; ordinal <= UINT8_MAX; ++ordinal) {
    SCOPED_TRACE(ordinal);
    auto keyword =
        loom_attr_descriptor_enum_case_name(descriptor, (uint8_t)ordinal);
    if (ordinal == IREE_STATUS_OK || ordinal == IREE_STATUS_DEFERRED ||
        ordinal > IREE_STATUS_CODE_MASK) {
      EXPECT_EQ(keyword, nullptr);
      continue;
    }
    auto expected = iree_make_cstring_view(
        iree_status_code_string((iree_status_code_t)ordinal));
    if (iree_string_view_is_empty(expected)) {
      EXPECT_EQ(keyword, nullptr);
    } else {
      ASSERT_NE(keyword, nullptr);
      EXPECT_TRUE(
          iree_string_view_equal_case(loom_bstring_view(keyword), expected));
    }
  }
}

}  // namespace
