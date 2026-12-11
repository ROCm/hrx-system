// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/rewrite/callable.h"

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/cfg/ops.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/template/ops.h"
#include "loom/ops/test/ops.h"
#include "loom/verify/verify.h"

namespace loom {
namespace {

class CallableInlineTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &block_pool_);
    loom_context_initialize(iree_allocator_system(), &context_);
    RegisterDialect(LOOM_DIALECT_CFG, loom_cfg_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_FUNC, loom_func_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_TEMPLATE, loom_template_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_TEST, loom_test_dialect_vtables);
    IREE_ASSERT_OK(loom_context_finalize(&context_));
    IREE_ASSERT_OK(loom_module_allocate(&context_, IREE_SV("test"),
                                        &block_pool_, nullptr,
                                        iree_allocator_system(), &module_));
    loom_builder_initialize(module_, &module_->arena,
                            loom_module_block(module_), &module_builder_);
    iree_arena_initialize(&block_pool_, &rewriter_arena_);
  }

  void TearDown() override {
    iree_arena_deinitialize(&rewriter_arena_);
    loom_module_free(module_);
    loom_context_deinitialize(&context_);
    iree_arena_block_pool_deinitialize(&block_pool_);
  }

  using VTableFn = const loom_op_vtable_t* const* (*)(iree_host_size_t*);

  void RegisterDialect(loom_dialect_id_t dialect_id, VTableFn vtables_fn) {
    iree_host_size_t vtable_count = 0;
    const loom_op_vtable_t* const* vtables = vtables_fn(&vtable_count);
    IREE_ASSERT_OK(loom_context_register_dialect(&context_, dialect_id, vtables,
                                                 (uint16_t)vtable_count));
  }

  loom_symbol_ref_t MakeSymbol(iree_string_view_t name) {
    loom_string_id_t name_id = InternString(name);
    uint16_t symbol_id = LOOM_SYMBOL_ID_INVALID;
    IREE_CHECK_OK(loom_module_add_symbol(module_, name_id, &symbol_id));
    return loom_symbol_ref_t{.module_id = 0, .symbol_id = symbol_id};
  }

  loom_string_id_t InternString(iree_string_view_t string) {
    loom_string_id_t string_id = LOOM_STRING_ID_INVALID;
    IREE_CHECK_OK(
        loom_builder_intern_string(&module_builder_, string, &string_id));
    return string_id;
  }

  void SetValueName(loom_value_id_t value_id, iree_string_view_t name) {
    loom_string_id_t name_id = InternString(name);
    loom_module_value(module_, value_id)->name_id = name_id;
  }

  loom_availability_analysis_t InitializeAvailability() {
    loom_availability_analysis_t availability = {};
    IREE_CHECK_OK(loom_availability_analysis_initialize(
        module_, &rewriter_arena_, &availability));
    return availability;
  }

  loom_builder_t BodyBuilder(loom_op_t* func_op) {
    loom_func_like_t func = loom_func_like_cast(module_, func_op);
    loom_builder_t builder = {};
    loom_builder_initialize(module_, &module_->arena,
                            loom_region_entry_block(loom_func_like_body(func)),
                            &builder);
    builder.ip.parent_op = func_op;
    return builder;
  }

  loom_op_t* BuildNegateFunction(loom_symbol_ref_t callee,
                                 loom_type_t value_type) {
    loom_op_t* func_op = nullptr;
    IREE_CHECK_OK(loom_func_def_build(
        &module_builder_, 0, 0, /*linkage=*/0, 0, 0, 0, 0, 0,
        loom_symbol_ref_null(),
        /*source_signature=*/loom_attr_absent(), 0,
        loom_named_attr_slice_empty(), LOOM_STRING_ID_INVALID,
        loom_named_attr_slice_empty(), callee, &value_type, 1,
        /*signature_flags=*/iree_const_byte_span_empty(), &value_type, 1,
        nullptr, 0, loom_parameterized_attr_array_empty(), nullptr, 0,
        LOOM_LOCATION_UNKNOWN, &func_op));
    loom_func_like_t func = loom_func_like_cast(module_, func_op);
    uint16_t arg_count = 0;
    const loom_value_id_t* args = loom_func_like_arg_ids(func, &arg_count);
    IREE_ASSERT_EQ(arg_count, 1);

    loom_builder_t body_builder = BodyBuilder(func_op);
    loom_op_t* neg_op = nullptr;
    IREE_CHECK_OK(loom_test_neg_build(&body_builder, args[0], value_type,
                                      LOOM_LOCATION_UNKNOWN, &neg_op));
    loom_value_id_t negated = loom_test_neg_result(neg_op);
    loom_op_t* return_op = nullptr;
    IREE_CHECK_OK(loom_func_return_build(&body_builder, &negated, 1,
                                         LOOM_LOCATION_UNKNOWN, &return_op));
    return func_op;
  }

  loom_op_t* BuildNonReturningFunction(loom_symbol_ref_t callee) {
    loom_op_t* func_op = nullptr;
    IREE_CHECK_OK(loom_func_def_build(
        &module_builder_, 0, 0, /*linkage=*/0, 0, 0, 0, 0, 0,
        loom_symbol_ref_null(),
        /*source_signature=*/loom_attr_absent(), 0,
        loom_named_attr_slice_empty(), LOOM_STRING_ID_INVALID,
        loom_named_attr_slice_empty(), callee, nullptr, 0,
        /*signature_flags=*/iree_const_byte_span_empty(), nullptr, 0, nullptr,
        0, loom_parameterized_attr_array_empty(), nullptr, 0,
        LOOM_LOCATION_UNKNOWN, &func_op));
    loom_func_like_t func = loom_func_like_cast(module_, func_op);
    loom_builder_t body_builder = BodyBuilder(func_op);
    loom_block_t* loop_block = nullptr;
    IREE_CHECK_OK(loom_region_append_block(module_, loom_func_like_body(func),
                                           &loop_block));
    loom_op_t* entry_branch = nullptr;
    IREE_CHECK_OK(loom_cfg_br_build(&body_builder, loop_block, nullptr, 0,
                                    LOOM_LOCATION_UNKNOWN, &entry_branch));
    loom_builder_set_block(&body_builder, loop_block);
    loom_op_t* loop_branch = nullptr;
    IREE_CHECK_OK(loom_cfg_br_build(&body_builder, loop_block, nullptr, 0,
                                    LOOM_LOCATION_UNKNOWN, &loop_branch));
    return func_op;
  }

  loom_op_t* BuildNegateTemplate(loom_symbol_ref_t callee,
                                 loom_type_t value_type) {
    const loom_symbol_ref_t family = MakeSymbol(IREE_SV("test.neg"));
    loom_op_t* func_op = nullptr;
    IREE_CHECK_OK(loom_template_def_build(
        &module_builder_, /*build_flags=*/0, family, /*visibility=*/0,
        /*retain=*/0, /*cc=*/0, /*effect_contract=*/0, /*temperature=*/0,
        loom_symbol_ref_null(), /*priority=*/0, callee, &value_type, 1,
        /*signature_flags=*/iree_const_byte_span_empty(), &value_type, 1,
        nullptr, 0, loom_parameterized_attr_array_empty(), nullptr, 0,
        LOOM_LOCATION_UNKNOWN, &func_op));
    loom_func_like_t func = loom_func_like_cast(module_, func_op);
    uint16_t arg_count = 0;
    const loom_value_id_t* args = loom_func_like_arg_ids(func, &arg_count);
    IREE_ASSERT_EQ(arg_count, 1);

    loom_builder_t body_builder = BodyBuilder(func_op);
    loom_op_t* neg_op = nullptr;
    IREE_CHECK_OK(loom_test_neg_build(&body_builder, args[0], value_type,
                                      LOOM_LOCATION_UNKNOWN, &neg_op));
    loom_value_id_t negated = loom_test_neg_result(neg_op);
    loom_op_t* return_op = nullptr;
    IREE_CHECK_OK(loom_template_return_build(
        &body_builder, &negated, 1, LOOM_LOCATION_UNKNOWN, &return_op));
    return func_op;
  }

  loom_op_t* BuildSwapAndNegateFunction(loom_symbol_ref_t callee,
                                        loom_type_t value_type) {
    loom_type_t arg_types[2] = {value_type, value_type};
    loom_type_t result_types[2] = {value_type, value_type};
    loom_op_t* func_op = nullptr;
    IREE_CHECK_OK(loom_func_def_build(
        &module_builder_, 0, 0, /*linkage=*/0, 0, 0, 0, 0, 0,
        loom_symbol_ref_null(),
        /*source_signature=*/loom_attr_absent(), 0,
        loom_named_attr_slice_empty(), LOOM_STRING_ID_INVALID,
        loom_named_attr_slice_empty(), callee, arg_types,
        IREE_ARRAYSIZE(arg_types),
        /*signature_flags=*/iree_const_byte_span_empty(), result_types,
        IREE_ARRAYSIZE(result_types), nullptr, 0,
        loom_parameterized_attr_array_empty(), nullptr, 0,
        LOOM_LOCATION_UNKNOWN, &func_op));
    loom_func_like_t func = loom_func_like_cast(module_, func_op);
    uint16_t arg_count = 0;
    const loom_value_id_t* args = loom_func_like_arg_ids(func, &arg_count);
    IREE_ASSERT_EQ(arg_count, 2);

    loom_builder_t body_builder = BodyBuilder(func_op);
    loom_op_t* neg_op = nullptr;
    IREE_CHECK_OK(loom_test_neg_build(&body_builder, args[0], value_type,
                                      LOOM_LOCATION_UNKNOWN, &neg_op));
    loom_value_id_t returned[2] = {args[1], loom_test_neg_result(neg_op)};
    loom_op_t* return_op = nullptr;
    IREE_CHECK_OK(loom_func_return_build(&body_builder, returned,
                                         IREE_ARRAYSIZE(returned),
                                         LOOM_LOCATION_UNKNOWN, &return_op));
    return func_op;
  }

  loom_op_t* BuildCaller(loom_symbol_ref_t caller, loom_symbol_ref_t callee,
                         loom_type_t value_type, loom_op_t** out_call_op) {
    loom_op_t* func_op = nullptr;
    IREE_CHECK_OK(loom_func_def_build(
        &module_builder_, 0, 0, /*linkage=*/0, 0, 0, 0, 0, 0,
        loom_symbol_ref_null(),
        /*source_signature=*/loom_attr_absent(), 0,
        loom_named_attr_slice_empty(), LOOM_STRING_ID_INVALID,
        loom_named_attr_slice_empty(), caller, &value_type, 1,
        /*signature_flags=*/iree_const_byte_span_empty(), &value_type, 1,
        nullptr, 0, loom_parameterized_attr_array_empty(), nullptr, 0,
        LOOM_LOCATION_UNKNOWN, &func_op));
    loom_func_like_t func = loom_func_like_cast(module_, func_op);
    uint16_t arg_count = 0;
    const loom_value_id_t* args = loom_func_like_arg_ids(func, &arg_count);
    IREE_ASSERT_EQ(arg_count, 1);

    loom_builder_t body_builder = BodyBuilder(func_op);
    loom_op_t* call_op = nullptr;
    IREE_CHECK_OK(loom_func_call_build(&body_builder, 0, 0, 0, 0, callee, args,
                                       1, &value_type, 1, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &call_op));
    loom_value_id_t call_result = loom_func_call_results(call_op).values[0];
    SetValueName(call_result, IREE_SV("call_result"));
    loom_op_t* return_op = nullptr;
    IREE_CHECK_OK(loom_func_return_build(&body_builder, &call_result, 1,
                                         LOOM_LOCATION_UNKNOWN, &return_op));
    *out_call_op = call_op;
    return func_op;
  }

  loom_op_t* BuildTemplateCaller(loom_symbol_ref_t caller,
                                 loom_symbol_ref_t callee,
                                 loom_type_t value_type,
                                 loom_op_t** out_call_op) {
    loom_op_t* func_op = nullptr;
    IREE_CHECK_OK(loom_func_def_build(
        &module_builder_, 0, 0, /*linkage=*/0, 0, 0, 0, 0, 0,
        loom_symbol_ref_null(),
        /*source_signature=*/loom_attr_absent(), 0,
        loom_named_attr_slice_empty(), LOOM_STRING_ID_INVALID,
        loom_named_attr_slice_empty(), caller, &value_type, 1,
        /*signature_flags=*/iree_const_byte_span_empty(), &value_type, 1,
        nullptr, 0, loom_parameterized_attr_array_empty(), nullptr, 0,
        LOOM_LOCATION_UNKNOWN, &func_op));
    loom_func_like_t func = loom_func_like_cast(module_, func_op);
    uint16_t arg_count = 0;
    const loom_value_id_t* args = loom_func_like_arg_ids(func, &arg_count);
    IREE_ASSERT_EQ(arg_count, 1);

    loom_builder_t body_builder = BodyBuilder(func_op);
    loom_op_t* call_op = nullptr;
    IREE_CHECK_OK(loom_template_call_build(
        &body_builder, /*build_flags=*/0, /*effect_contract=*/0,
        /*temperature=*/0, callee, args, 1, &value_type, 1, nullptr, 0,
        LOOM_LOCATION_UNKNOWN, &call_op));
    loom_value_id_t call_result = loom_template_call_results(call_op).values[0];
    SetValueName(call_result, IREE_SV("call_result"));
    loom_op_t* return_op = nullptr;
    IREE_CHECK_OK(loom_func_return_build(&body_builder, &call_result, 1,
                                         LOOM_LOCATION_UNKNOWN, &return_op));
    *out_call_op = call_op;
    return func_op;
  }

  loom_op_t* BuildTwoResultCaller(loom_symbol_ref_t caller,
                                  loom_symbol_ref_t callee,
                                  loom_type_t value_type,
                                  loom_op_t** out_call_op) {
    loom_type_t arg_types[2] = {value_type, value_type};
    loom_type_t result_types[2] = {value_type, value_type};
    loom_op_t* func_op = nullptr;
    IREE_CHECK_OK(loom_func_def_build(
        &module_builder_, 0, 0, /*linkage=*/0, 0, 0, 0, 0, 0,
        loom_symbol_ref_null(),
        /*source_signature=*/loom_attr_absent(), 0,
        loom_named_attr_slice_empty(), LOOM_STRING_ID_INVALID,
        loom_named_attr_slice_empty(), caller, arg_types,
        IREE_ARRAYSIZE(arg_types),
        /*signature_flags=*/iree_const_byte_span_empty(), result_types,
        IREE_ARRAYSIZE(result_types), nullptr, 0,
        loom_parameterized_attr_array_empty(), nullptr, 0,
        LOOM_LOCATION_UNKNOWN, &func_op));
    loom_func_like_t func = loom_func_like_cast(module_, func_op);
    uint16_t arg_count = 0;
    const loom_value_id_t* args = loom_func_like_arg_ids(func, &arg_count);
    IREE_ASSERT_EQ(arg_count, 2);

    loom_builder_t body_builder = BodyBuilder(func_op);
    loom_op_t* call_op = nullptr;
    IREE_CHECK_OK(loom_func_call_build(&body_builder, 0, 0, 0, 0, callee, args,
                                       IREE_ARRAYSIZE(arg_types), result_types,
                                       IREE_ARRAYSIZE(result_types), nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &call_op));
    loom_value_slice_t call_results = loom_func_call_results(call_op);
    SetValueName(call_results.values[0], IREE_SV("swapped"));
    SetValueName(call_results.values[1], IREE_SV("negated"));
    loom_op_t* return_op = nullptr;
    IREE_CHECK_OK(loom_func_return_build(&body_builder, call_results.values,
                                         call_results.count,
                                         LOOM_LOCATION_UNKNOWN, &return_op));
    *out_call_op = call_op;
    return func_op;
  }

  iree_arena_block_pool_t block_pool_;
  loom_context_t context_;
  loom_module_t* module_ = nullptr;
  loom_builder_t module_builder_ = {};
  iree_arena_allocator_t rewriter_arena_;
};

TEST_F(CallableInlineTest, InlinesDirectCallAndReplacesReturnOperand) {
  loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_symbol_ref_t callee_ref = MakeSymbol(IREE_SV("negate"));
  loom_symbol_ref_t caller_ref = MakeSymbol(IREE_SV("caller"));
  loom_op_t* callee_op = BuildNegateFunction(callee_ref, i32);
  loom_op_t* call_op = nullptr;
  loom_op_t* caller_op = BuildCaller(caller_ref, callee_ref, i32, &call_op);

  loom_rewriter_t rewriter = {};
  loom_rewriter_initialize(&rewriter, module_, &rewriter_arena_);
  IREE_ASSERT_OK(loom_callable_inline_direct_call(&rewriter, call_op));
  loom_rewriter_deinitialize(&rewriter);

  EXPECT_TRUE(iree_any_bit_set(call_op->flags, LOOM_OP_FLAG_DEAD));
  loom_region_t* caller_body =
      loom_func_like_body(loom_func_like_cast(module_, caller_op));
  loom_block_t* caller_block = loom_region_entry_block(caller_body);
  ASSERT_EQ(caller_block->op_count, 2u);
  ASSERT_TRUE(loom_test_neg_isa(loom_block_op(caller_block, 0)));
  ASSERT_TRUE(loom_func_return_isa(loom_block_op(caller_block, 1)));
  EXPECT_EQ(loom_block_op(caller_block, 0)->parent_op, caller_op);

  loom_value_id_t negated =
      loom_test_neg_result(loom_block_op(caller_block, 0));
  EXPECT_TRUE(iree_string_view_equal(
      loom_string_table_get(&module_->strings,
                            loom_module_value(module_, negated)->name_id),
      IREE_SV("call_result")));
  loom_value_slice_t returned =
      loom_func_return_operands(loom_block_op(caller_block, 1));
  ASSERT_EQ(returned.count, 1u);
  EXPECT_EQ(returned.values[0], negated);

  loom_region_t* callee_body =
      loom_func_like_body(loom_func_like_cast(module_, callee_op));
  EXPECT_EQ(loom_region_entry_block(callee_body)->op_count, 2u);
}

TEST_F(CallableInlineTest, AppendsArgumentsPreservingUsesAndPresentation) {
  const loom_type_t type = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  const loom_symbol_ref_t callee_ref = MakeSymbol(IREE_SV("negate"));
  loom_op_t* callee = BuildNegateFunction(callee_ref, type);
  loom_op_t* original = nullptr;
  loom_op_t* caller =
      BuildCaller(MakeSymbol(IREE_SV("caller")), callee_ref, type, &original);
  loom_value_id_t argument = loom_op_const_operands(original)[0];
  const iree_string_view_t comment = IREE_SV("Retained helper call.");
  IREE_ASSERT_OK(
      loom_module_attach_op_comments(module_, original, &comment, 1));
  // The owner publishes the callee's extended interface before rewriting calls.
  loom_value_id_t formal;
  IREE_ASSERT_OK(loom_module_define_value(module_, type, &formal));
  IREE_ASSERT_OK(loom_block_add_arg(module_,
                                    loom_region_entry_block(loom_func_like_body(
                                        loom_func_like_cast(module_, callee))),
                                    formal));

  loom_rewriter_t rewriter = {};
  loom_rewriter_initialize(&rewriter, module_, &rewriter_arena_);
  loom_op_t* replacement = nullptr;
  IREE_ASSERT_OK(loom_callable_append_arguments(&rewriter, original,
                                                {&argument, 1}, &replacement));
  loom_rewriter_deinitialize(&rewriter);

  EXPECT_TRUE(iree_any_bit_set(original->flags, LOOM_OP_FLAG_DEAD));
  ASSERT_EQ(replacement->operand_count, 2u);
  EXPECT_EQ(loom_op_const_operands(replacement)[0], argument);
  EXPECT_EQ(loom_op_const_operands(replacement)[1], argument);
  EXPECT_EQ(replacement->parent_op, caller);
  const loom_value_id_t result = loom_op_const_results(replacement)[0];
  const loom_block_t* body = loom_region_entry_block(
      loom_func_like_body(loom_func_like_cast(module_, caller)));
  EXPECT_EQ(loom_func_return_operands(body->last_op).values[0], result);
  EXPECT_TRUE(iree_string_view_equal(
      loom_string_table_get(&module_->strings,
                            loom_module_value(module_, result)->name_id),
      IREE_SV("call_result")));
  iree_host_size_t comment_count;
  const auto* comments =
      loom_module_op_comments(module_, replacement, &comment_count);
  ASSERT_EQ(comment_count, 1u);
  EXPECT_TRUE(iree_string_view_equal(comments[0], comment));
}

TEST_F(CallableInlineTest, EmptyBodyIsNotLinear) {
  const loom_symbol_ref_t callee_ref = MakeSymbol(IREE_SV("empty"));
  loom_op_t* callee_op = nullptr;
  IREE_ASSERT_OK(loom_func_def_build(
      &module_builder_, 0, 0, /*linkage=*/0, 0, 0, 0, 0, 0,
      loom_symbol_ref_null(),
      /*source_signature=*/loom_attr_absent(), 0, loom_named_attr_slice_empty(),
      LOOM_STRING_ID_INVALID, loom_named_attr_slice_empty(), callee_ref,
      nullptr, 0,
      /*signature_flags=*/iree_const_byte_span_empty(), nullptr, 0, nullptr, 0,
      loom_parameterized_attr_array_empty(), nullptr, 0, LOOM_LOCATION_UNKNOWN,
      &callee_op));

  EXPECT_FALSE(loom_callable_body_is_linear(
      module_, loom_func_like_cast(module_, callee_op)));
}

TEST_F(CallableInlineTest, AppendsLexicallyClosedCfgSplice) {
  const loom_symbol_ref_t callee_ref = MakeSymbol(IREE_SV("spin"));
  const loom_symbol_ref_t caller_ref = MakeSymbol(IREE_SV("caller"));
  loom_op_t* callee_op = BuildNonReturningFunction(callee_ref);
  loom_func_like_t callee = loom_func_like_cast(module_, callee_op);
  loom_block_t* callee_block =
      loom_region_entry_block(loom_func_like_body(callee));
  EXPECT_FALSE(loom_callable_body_is_linear(module_, callee));

  loom_op_t* caller_op = nullptr;
  IREE_ASSERT_OK(loom_func_def_build(
      &module_builder_, 0, 0, /*linkage=*/0, 0, 0, 0, 0, 0,
      loom_symbol_ref_null(),
      /*source_signature=*/loom_attr_absent(), 0, loom_named_attr_slice_empty(),
      LOOM_STRING_ID_INVALID, loom_named_attr_slice_empty(), caller_ref,
      nullptr, 0,
      /*signature_flags=*/iree_const_byte_span_empty(), nullptr, 0, nullptr, 0,
      loom_parameterized_attr_array_empty(), nullptr, 0, LOOM_LOCATION_UNKNOWN,
      &caller_op));
  loom_builder_t caller_builder = BodyBuilder(caller_op);
  loom_op_t* call_op = nullptr;
  IREE_ASSERT_OK(loom_func_call_build(&caller_builder, 0, 0, 0, 0, callee_ref,
                                      nullptr, 0, nullptr, 0, nullptr, 0,
                                      LOOM_LOCATION_UNKNOWN, &call_op));
  loom_op_t* return_op = nullptr;
  IREE_ASSERT_OK(loom_func_return_build(&caller_builder, nullptr, 0,
                                        LOOM_LOCATION_UNKNOWN, &return_op));
  loom_region_t* caller_body =
      loom_func_like_body(loom_func_like_cast(module_, caller_op));
  loom_block_t* preexisting_block = nullptr;
  IREE_ASSERT_OK(
      loom_region_append_block(module_, caller_body, &preexisting_block));
  loom_builder_set_block(&caller_builder, preexisting_block);
  loom_op_t* preexisting_return = nullptr;
  IREE_ASSERT_OK(loom_func_return_build(
      &caller_builder, nullptr, 0, LOOM_LOCATION_UNKNOWN, &preexisting_return));

  loom_rewriter_t rewriter = {};
  loom_rewriter_initialize(&rewriter, module_, &rewriter_arena_);
  IREE_ASSERT_OK(loom_callable_inline_direct_call(&rewriter, call_op));
  loom_rewriter_deinitialize(&rewriter);

  ASSERT_EQ(caller_body->block_count, 5u);
  loom_block_t* caller_entry = loom_region_block(caller_body, 0);
  EXPECT_EQ(loom_region_block(caller_body, 1), preexisting_block);
  EXPECT_EQ(preexisting_block->last_op, preexisting_return);
  loom_block_t* cloned_entry = loom_region_block(caller_body, 2);
  loom_block_t* cloned_loop = loom_region_block(caller_body, 3);
  loom_block_t* continuation = loom_region_block(caller_body, 4);
  EXPECT_NE(cloned_entry, callee_block);
  ASSERT_TRUE(loom_cfg_br_isa(caller_entry->last_op));
  EXPECT_EQ(loom_cfg_br_dest(caller_entry->last_op), cloned_entry);
  EXPECT_EQ(loom_cfg_br_dest(cloned_entry->last_op), cloned_loop);
  ASSERT_TRUE(loom_cfg_br_isa(cloned_loop->last_op));
  EXPECT_EQ(loom_cfg_br_dest(cloned_loop->last_op), cloned_loop);
  ASSERT_TRUE(loom_func_return_isa(continuation->last_op));

  const loom_verify_options_t verify_options = {};
  loom_verify_result_t verify_result = {};
  IREE_ASSERT_OK(loom_verify_module(module_, &verify_options, &verify_result));
  EXPECT_EQ(verify_result.error_count, 0u);
}

TEST_F(CallableInlineTest, OrdersCfgSpliceBeforeExternalTailResultUse) {
  const loom_type_t f32 = loom_type_scalar(LOOM_SCALAR_TYPE_F32);
  const loom_symbol_ref_t callee_ref = MakeSymbol(IREE_SV("spin"));
  const loom_symbol_ref_t caller_ref = MakeSymbol(IREE_SV("caller"));
  loom_op_t* callee_op = BuildNonReturningFunction(callee_ref);
  loom_block_t* callee_block = loom_region_entry_block(
      loom_func_like_body(loom_func_like_cast(module_, callee_op)));

  loom_op_t* caller_op = nullptr;
  IREE_ASSERT_OK(loom_func_def_build(
      &module_builder_, 0, 0, /*linkage=*/0, 0, 0, 0, 0, 0,
      loom_symbol_ref_null(),
      /*source_signature=*/loom_attr_absent(), 0, loom_named_attr_slice_empty(),
      LOOM_STRING_ID_INVALID, loom_named_attr_slice_empty(), caller_ref, &f32,
      1,
      /*signature_flags=*/iree_const_byte_span_empty(), &f32, 1, nullptr, 0,
      loom_parameterized_attr_array_empty(), nullptr, 0, LOOM_LOCATION_UNKNOWN,
      &caller_op));
  loom_func_like_t caller = loom_func_like_cast(module_, caller_op);
  uint16_t caller_arg_count = 0;
  const loom_value_id_t* caller_args =
      loom_func_like_arg_ids(caller, &caller_arg_count);
  ASSERT_EQ(caller_arg_count, 1u);
  loom_region_t* caller_body = loom_func_like_body(caller);
  loom_block_t* exit_block = nullptr;
  IREE_ASSERT_OK(loom_region_append_block(module_, caller_body, &exit_block));

  loom_builder_t caller_builder = BodyBuilder(caller_op);
  loom_op_t* call_op = nullptr;
  IREE_ASSERT_OK(loom_func_call_build(&caller_builder, 0, 0, 0, 0, callee_ref,
                                      nullptr, 0, nullptr, 0, nullptr, 0,
                                      LOOM_LOCATION_UNKNOWN, &call_op));
  loom_op_t* neg_op = nullptr;
  IREE_ASSERT_OK(loom_test_neg_build(&caller_builder, caller_args[0], f32,
                                     LOOM_LOCATION_UNKNOWN, &neg_op));
  const loom_value_id_t negated = loom_test_neg_result(neg_op);
  loom_op_t* exit_branch = nullptr;
  IREE_ASSERT_OK(loom_cfg_br_build(&caller_builder, exit_block, nullptr, 0,
                                   LOOM_LOCATION_UNKNOWN, &exit_branch));
  loom_builder_set_block(&caller_builder, exit_block);
  loom_op_t* return_op = nullptr;
  IREE_ASSERT_OK(loom_func_return_build(&caller_builder, &negated, 1,
                                        LOOM_LOCATION_UNKNOWN, &return_op));

  loom_rewriter_t rewriter = {};
  loom_rewriter_initialize(&rewriter, module_, &rewriter_arena_);
  IREE_ASSERT_OK(loom_callable_inline_direct_call(&rewriter, call_op));
  loom_rewriter_deinitialize(&rewriter);

  ASSERT_EQ(caller_body->block_count, 5u);
  loom_block_t* caller_entry = loom_region_block(caller_body, 0);
  loom_block_t* cloned_entry = loom_region_block(caller_body, 1);
  loom_block_t* cloned_loop = loom_region_block(caller_body, 2);
  loom_block_t* continuation = loom_region_block(caller_body, 3);
  EXPECT_EQ(loom_region_block(caller_body, 4), exit_block);
  EXPECT_NE(cloned_entry, callee_block);
  EXPECT_EQ(loom_cfg_br_dest(caller_entry->last_op), cloned_entry);
  EXPECT_EQ(loom_cfg_br_dest(cloned_entry->last_op), cloned_loop);
  EXPECT_EQ(loom_cfg_br_dest(cloned_loop->last_op), cloned_loop);
  EXPECT_EQ(continuation->first_op, neg_op);
  EXPECT_EQ(continuation->last_op, exit_branch);
  EXPECT_EQ(loom_cfg_br_dest(exit_branch), exit_block);
  EXPECT_EQ(exit_block->last_op, return_op);
  EXPECT_EQ(loom_func_return_operands(return_op).values[0], negated);

  const loom_verify_options_t verify_options = {
      .sink = {loom_diagnostic_stderr_sink, nullptr},
  };
  loom_verify_result_t verify_result = {};
  IREE_ASSERT_OK(loom_verify_module(module_, &verify_options, &verify_result));
  EXPECT_EQ(verify_result.error_count, 0u);
}

TEST_F(CallableInlineTest,
       RejectsCfgSpliceIntoSingleBlockRegionBeforeMutation) {
  const loom_type_t f32 = loom_type_scalar(LOOM_SCALAR_TYPE_F32);
  const loom_type_t tile = loom_type_shaped_1d(
      LOOM_TYPE_TILE, LOOM_SCALAR_TYPE_F32, loom_dim_pack_static(4), 0);
  const loom_symbol_ref_t callee_ref = MakeSymbol(IREE_SV("forward"));
  const loom_symbol_ref_t caller_ref = MakeSymbol(IREE_SV("caller"));

  loom_op_t* callee_op = nullptr;
  IREE_ASSERT_OK(loom_func_def_build(
      &module_builder_, 0, 0, /*linkage=*/0, 0, 0, 0, 0, 0,
      loom_symbol_ref_null(),
      /*source_signature=*/loom_attr_absent(), 0, loom_named_attr_slice_empty(),
      LOOM_STRING_ID_INVALID, loom_named_attr_slice_empty(), callee_ref, &f32,
      1,
      /*signature_flags=*/iree_const_byte_span_empty(), &f32, 1, nullptr, 0,
      loom_parameterized_attr_array_empty(), nullptr, 0, LOOM_LOCATION_UNKNOWN,
      &callee_op));
  loom_func_like_t callee = loom_func_like_cast(module_, callee_op);
  uint16_t callee_arg_count = 0;
  const loom_value_id_t* callee_args =
      loom_func_like_arg_ids(callee, &callee_arg_count);
  ASSERT_EQ(callee_arg_count, 1u);
  loom_region_t* callee_body = loom_func_like_body(callee);
  loom_block_t* exit_block = nullptr;
  IREE_ASSERT_OK(loom_region_append_block(module_, callee_body, &exit_block));
  loom_builder_t callee_builder = BodyBuilder(callee_op);
  loom_value_id_t forwarded = LOOM_VALUE_ID_INVALID;
  IREE_ASSERT_OK(loom_builder_define_block_arg(&callee_builder, exit_block, f32,
                                               &forwarded));
  loom_op_t* branch_op = nullptr;
  IREE_ASSERT_OK(loom_cfg_br_build(&callee_builder, exit_block, callee_args, 1,
                                   LOOM_LOCATION_UNKNOWN, &branch_op));
  loom_builder_set_block(&callee_builder, exit_block);
  loom_op_t* callee_return_op = nullptr;
  IREE_ASSERT_OK(loom_func_return_build(&callee_builder, &forwarded, 1,
                                        LOOM_LOCATION_UNKNOWN,
                                        &callee_return_op));

  loom_op_t* caller_op = nullptr;
  IREE_ASSERT_OK(loom_func_def_build(
      &module_builder_, 0, 0, /*linkage=*/0, 0, 0, 0, 0, 0,
      loom_symbol_ref_null(),
      /*source_signature=*/loom_attr_absent(), 0, loom_named_attr_slice_empty(),
      LOOM_STRING_ID_INVALID, loom_named_attr_slice_empty(), caller_ref, &tile,
      1,
      /*signature_flags=*/iree_const_byte_span_empty(), &tile, 1, nullptr, 0,
      loom_parameterized_attr_array_empty(), nullptr, 0, LOOM_LOCATION_UNKNOWN,
      &caller_op));
  loom_func_like_t caller = loom_func_like_cast(module_, caller_op);
  uint16_t caller_arg_count = 0;
  const loom_value_id_t* caller_args =
      loom_func_like_arg_ids(caller, &caller_arg_count);
  ASSERT_EQ(caller_arg_count, 1u);
  loom_builder_t caller_builder = BodyBuilder(caller_op);
  loom_op_t* map_op = nullptr;
  IREE_ASSERT_OK(loom_test_map_build(&caller_builder, caller_args, 1, tile,
                                     nullptr, 0, LOOM_LOCATION_UNKNOWN,
                                     &map_op));
  loom_region_t* map_body = loom_test_map_body(map_op);
  loom_builder_ip_t saved_ip =
      loom_builder_enter_region(&caller_builder, map_op, map_body);
  const loom_value_id_t element = loom_region_entry_arg_id(map_body, 0);
  loom_op_t* call_op = nullptr;
  IREE_ASSERT_OK(loom_func_call_build(&caller_builder, 0, 0, 0, 0, callee_ref,
                                      &element, 1, &f32, 1, nullptr, 0,
                                      LOOM_LOCATION_UNKNOWN, &call_op));
  const loom_value_id_t call_result = loom_func_call_results(call_op).values[0];
  loom_op_t* yield_op = nullptr;
  IREE_ASSERT_OK(loom_test_yield_build(&caller_builder, &call_result, 1,
                                       LOOM_LOCATION_UNKNOWN, &yield_op));
  loom_builder_restore(&caller_builder, saved_ip);
  const loom_value_id_t map_result = loom_test_map_result(map_op);
  loom_op_t* caller_return_op = nullptr;
  IREE_ASSERT_OK(loom_func_return_build(&caller_builder, &map_result, 1,
                                        LOOM_LOCATION_UNKNOWN,
                                        &caller_return_op));

  const loom_verify_options_t verify_options = {};
  loom_verify_result_t verify_result = {};
  IREE_ASSERT_OK(loom_verify_module(module_, &verify_options, &verify_result));
  ASSERT_EQ(verify_result.error_count, 0u);
  ASSERT_FALSE(loom_callable_call_site_allows_cfg_splice(module_, call_op));
  const uint32_t value_count = module_->values.count;

  loom_rewriter_t rewriter = {};
  loom_rewriter_initialize(&rewriter, module_, &rewriter_arena_);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        loom_callable_inline_direct_call(&rewriter, call_op));
  loom_rewriter_deinitialize(&rewriter);

  EXPECT_FALSE(iree_any_bit_set(call_op->flags, LOOM_OP_FLAG_DEAD));
  EXPECT_EQ(call_op->parent_block, loom_region_entry_block(map_body));
  EXPECT_EQ(loom_region_entry_block(map_body)->op_count, 2u);
  EXPECT_EQ(map_body->block_count, 1u);
  EXPECT_EQ(loom_func_like_body(caller)->block_count, 1u);
  EXPECT_EQ(callee_body->block_count, 2u);
  EXPECT_EQ(module_->values.count, value_count);
  verify_result = {};
  IREE_ASSERT_OK(loom_verify_module(module_, &verify_options, &verify_result));
  EXPECT_EQ(verify_result.error_count, 0u);
}

TEST_F(CallableInlineTest, InlinesFuncLikeWithDeclaredTerminator) {
  loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_symbol_ref_t callee_ref = MakeSymbol(IREE_SV("test_negate"));
  loom_symbol_ref_t caller_ref = MakeSymbol(IREE_SV("caller"));

  loom_op_t* callee_op = nullptr;
  IREE_ASSERT_OK(loom_test_func_build(&module_builder_, 0, 0, 0, callee_ref,
                                      &i32, 1, &i32, 1, nullptr, 0, nullptr, 0,
                                      LOOM_LOCATION_UNKNOWN, &callee_op));
  loom_func_like_t callee = loom_func_like_cast(module_, callee_op);
  uint16_t callee_arg_count = 0;
  const loom_value_id_t* callee_args =
      loom_func_like_arg_ids(callee, &callee_arg_count);
  ASSERT_EQ(callee_arg_count, 1u);
  loom_builder_t callee_builder = BodyBuilder(callee_op);
  loom_op_t* neg_op = nullptr;
  IREE_ASSERT_OK(loom_test_neg_build(&callee_builder, callee_args[0], i32,
                                     LOOM_LOCATION_UNKNOWN, &neg_op));
  loom_value_id_t negated = loom_test_neg_result(neg_op);
  loom_op_t* yield_op = nullptr;
  IREE_ASSERT_OK(loom_test_yield_build(&callee_builder, &negated, 1,
                                       LOOM_LOCATION_UNKNOWN, &yield_op));

  loom_op_t* caller_op = nullptr;
  IREE_ASSERT_OK(loom_func_def_build(
      &module_builder_, 0, 0, /*linkage=*/0, 0, 0, 0, 0, 0,
      loom_symbol_ref_null(),
      /*source_signature=*/loom_attr_absent(), 0, loom_named_attr_slice_empty(),
      LOOM_STRING_ID_INVALID, loom_named_attr_slice_empty(), caller_ref, &i32,
      1,
      /*signature_flags=*/iree_const_byte_span_empty(), &i32, 1, nullptr, 0,
      loom_parameterized_attr_array_empty(), nullptr, 0, LOOM_LOCATION_UNKNOWN,
      &caller_op));
  loom_func_like_t caller = loom_func_like_cast(module_, caller_op);
  uint16_t caller_arg_count = 0;
  const loom_value_id_t* caller_args =
      loom_func_like_arg_ids(caller, &caller_arg_count);
  ASSERT_EQ(caller_arg_count, 1u);
  loom_builder_t caller_builder = BodyBuilder(caller_op);
  loom_op_t* invoke_op = nullptr;
  IREE_ASSERT_OK(loom_test_invoke_build(&caller_builder, callee_ref,
                                        caller_args, 1, &i32, 1, nullptr, 0,
                                        LOOM_LOCATION_UNKNOWN, &invoke_op));
  loom_value_id_t invoke_result = loom_test_invoke_results(invoke_op).values[0];
  loom_op_t* return_op = nullptr;
  IREE_ASSERT_OK(loom_func_return_build(&caller_builder, &invoke_result, 1,
                                        LOOM_LOCATION_UNKNOWN, &return_op));

  loom_rewriter_t rewriter = {};
  loom_rewriter_initialize(&rewriter, module_, &rewriter_arena_);
  IREE_ASSERT_OK(loom_callable_inline_direct_call(&rewriter, invoke_op));
  loom_rewriter_deinitialize(&rewriter);

  EXPECT_TRUE(iree_any_bit_set(invoke_op->flags, LOOM_OP_FLAG_DEAD));
  loom_block_t* caller_block =
      loom_region_entry_block(loom_func_like_body(caller));
  ASSERT_EQ(caller_block->op_count, 2u);
  ASSERT_TRUE(loom_test_neg_isa(loom_block_op(caller_block, 0)));
  ASSERT_TRUE(loom_func_return_isa(loom_block_op(caller_block, 1)));
  loom_value_slice_t returned =
      loom_func_return_operands(loom_block_op(caller_block, 1));
  ASSERT_EQ(returned.count, 1u);
  EXPECT_EQ(returned.values[0],
            loom_test_neg_result(loom_block_op(caller_block, 0)));
}

TEST_F(CallableInlineTest, ConsumingInlineMovesBodyAndErasesCallee) {
  loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_symbol_ref_t callee_ref = MakeSymbol(IREE_SV("negate"));
  loom_symbol_ref_t caller_ref = MakeSymbol(IREE_SV("caller"));
  loom_op_t* callee_op = BuildNegateFunction(callee_ref, i32);
  loom_func_like_t callee = loom_func_like_cast(module_, callee_op);
  loom_block_t* callee_block =
      loom_region_entry_block(loom_func_like_body(callee));
  loom_op_t* moved_neg_op = loom_block_op(callee_block, 0);
  loom_op_t* call_op = nullptr;
  loom_op_t* caller_op = BuildCaller(caller_ref, callee_ref, i32, &call_op);

  loom_rewriter_t rewriter = {};
  loom_rewriter_initialize(&rewriter, module_, &rewriter_arena_);
  loom_availability_analysis_t availability = InitializeAvailability();
  IREE_ASSERT_OK(loom_callable_inline_consuming_call(&rewriter, &availability,
                                                     call_op, callee));
  loom_rewriter_deinitialize(&rewriter);

  EXPECT_TRUE(iree_any_bit_set(call_op->flags, LOOM_OP_FLAG_DEAD));
  EXPECT_TRUE(iree_any_bit_set(callee_op->flags, LOOM_OP_FLAG_DEAD));
  EXPECT_EQ(module_->symbols.entries[callee_ref.symbol_id].defining_op,
            nullptr);
  EXPECT_EQ(module_->symbols.entries[callee_ref.symbol_id].kind,
            LOOM_SYMBOL_NONE);

  loom_func_like_t caller = loom_func_like_cast(module_, caller_op);
  loom_block_t* caller_block =
      loom_region_entry_block(loom_func_like_body(caller));
  ASSERT_EQ(caller_block->op_count, 2u);
  EXPECT_EQ(loom_block_op(caller_block, 0), moved_neg_op);
  ASSERT_TRUE(loom_func_return_isa(loom_block_op(caller_block, 1)));
  loom_value_id_t negated = loom_test_neg_result(moved_neg_op);
  loom_value_slice_t returned =
      loom_func_return_operands(loom_block_op(caller_block, 1));
  ASSERT_EQ(returned.count, 1u);
  EXPECT_EQ(returned.values[0], negated);
  EXPECT_TRUE(iree_string_view_equal(
      loom_string_table_get(&module_->strings,
                            loom_module_value(module_, negated)->name_id),
      IREE_SV("call_result")));
}

TEST_F(CallableInlineTest, ConsumingInlineMovesCfgBlocksAndErasesCallee) {
  const loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  const loom_symbol_ref_t callee_ref = MakeSymbol(IREE_SV("forward"));
  const loom_symbol_ref_t caller_ref = MakeSymbol(IREE_SV("caller"));

  loom_op_t* callee_op = nullptr;
  IREE_ASSERT_OK(loom_func_def_build(
      &module_builder_, 0, 0, /*linkage=*/0, 0, 0, 0, 0, 0,
      loom_symbol_ref_null(),
      /*source_signature=*/loom_attr_absent(), 0, loom_named_attr_slice_empty(),
      LOOM_STRING_ID_INVALID, loom_named_attr_slice_empty(), callee_ref, &i32,
      1,
      /*signature_flags=*/iree_const_byte_span_empty(), &i32, 1, nullptr, 0,
      loom_parameterized_attr_array_empty(), nullptr, 0, LOOM_LOCATION_UNKNOWN,
      &callee_op));
  loom_func_like_t callee = loom_func_like_cast(module_, callee_op);
  uint16_t callee_arg_count = 0;
  const loom_value_id_t* callee_args =
      loom_func_like_arg_ids(callee, &callee_arg_count);
  ASSERT_EQ(callee_arg_count, 1u);
  loom_region_t* callee_body = loom_func_like_body(callee);
  loom_block_t* old_entry = loom_region_entry_block(callee_body);
  const iree_string_view_t entry_comments[] = {IREE_SV(" moved entry")};
  IREE_ASSERT_OK(loom_module_attach_block_comments(
      module_, old_entry, entry_comments, IREE_ARRAYSIZE(entry_comments)));
  loom_block_t* exit_block = nullptr;
  IREE_ASSERT_OK(loom_region_append_block(module_, callee_body, &exit_block));
  loom_builder_t callee_builder = BodyBuilder(callee_op);
  loom_value_id_t forwarded = LOOM_VALUE_ID_INVALID;
  IREE_ASSERT_OK(loom_builder_define_block_arg(&callee_builder, exit_block, i32,
                                               &forwarded));
  loom_op_t* entry_branch = nullptr;
  IREE_ASSERT_OK(loom_cfg_br_build(&callee_builder, exit_block, callee_args, 1,
                                   LOOM_LOCATION_UNKNOWN, &entry_branch));
  loom_builder_set_block(&callee_builder, exit_block);
  loom_op_t* callee_return = nullptr;
  IREE_ASSERT_OK(loom_func_return_build(&callee_builder, &forwarded, 1,
                                        LOOM_LOCATION_UNKNOWN, &callee_return));

  loom_op_t* call_op = nullptr;
  loom_op_t* caller_op = BuildCaller(caller_ref, callee_ref, i32, &call_op);
  loom_func_like_t caller = loom_func_like_cast(module_, caller_op);
  uint16_t caller_arg_count = 0;
  const loom_value_id_t* caller_args =
      loom_func_like_arg_ids(caller, &caller_arg_count);
  ASSERT_EQ(caller_arg_count, 1u);

  loom_rewriter_t rewriter = {};
  loom_rewriter_initialize(&rewriter, module_, &rewriter_arena_);
  loom_availability_analysis_t availability = InitializeAvailability();
  IREE_ASSERT_OK(loom_callable_inline_consuming_call(&rewriter, &availability,
                                                     call_op, callee));
  loom_rewriter_deinitialize(&rewriter);

  EXPECT_TRUE(iree_any_bit_set(call_op->flags, LOOM_OP_FLAG_DEAD));
  EXPECT_TRUE(iree_any_bit_set(callee_op->flags, LOOM_OP_FLAG_DEAD));
  EXPECT_TRUE(iree_any_bit_set(callee_return->flags, LOOM_OP_FLAG_DEAD));
  ASSERT_EQ(callee_body->block_count, 1u);
  EXPECT_EQ(loom_region_entry_block(callee_body), old_entry);
  EXPECT_EQ(old_entry->op_count, 0u);
  EXPECT_EQ(old_entry->arg_count, 0u);

  loom_region_t* caller_body = loom_func_like_body(caller);
  ASSERT_EQ(caller_body->block_count, 4u);
  loom_block_t* caller_entry = loom_region_block(caller_body, 0);
  loom_block_t* moved_entry = loom_region_block(caller_body, 1);
  loom_block_t* moved_exit = loom_region_block(caller_body, 2);
  loom_block_t* continuation = loom_region_block(caller_body, 3);
  EXPECT_NE(moved_entry, old_entry);
  EXPECT_EQ(moved_exit, exit_block);
  iree_host_size_t moved_comment_count = 0;
  const iree_string_view_t* moved_comments =
      loom_module_block_comments(module_, moved_entry, &moved_comment_count);
  ASSERT_EQ(moved_comment_count, IREE_ARRAYSIZE(entry_comments));
  ASSERT_NE(moved_comments, nullptr);
  EXPECT_TRUE(iree_string_view_equal(moved_comments[0], entry_comments[0]));
  EXPECT_EQ(moved_entry->last_op, entry_branch);
  EXPECT_EQ(entry_branch->parent_op, caller_op);
  EXPECT_EQ(loom_cfg_br_dest(caller_entry->last_op), moved_entry);
  EXPECT_EQ(loom_cfg_br_args(caller_entry->last_op).count, 0u);
  EXPECT_EQ(moved_entry->arg_count, 0u);
  EXPECT_EQ(loom_cfg_br_dest(entry_branch), moved_exit);
  EXPECT_EQ(loom_cfg_br_args(entry_branch).values[0], caller_args[0]);
  ASSERT_TRUE(loom_cfg_br_isa(moved_exit->last_op));
  EXPECT_EQ(loom_cfg_br_dest(moved_exit->last_op), continuation);
  ASSERT_EQ(continuation->arg_count, 1u);
  const loom_value_id_t continuation_value = loom_block_arg_id(continuation, 0);
  EXPECT_TRUE(iree_string_view_equal(
      loom_string_table_get(
          &module_->strings,
          loom_module_value(module_, continuation_value)->name_id),
      IREE_SV("call_result")));
  ASSERT_TRUE(loom_func_return_isa(continuation->last_op));
  EXPECT_EQ(loom_func_return_operands(continuation->last_op).values[0],
            continuation_value);

  const loom_verify_options_t verify_options = {};
  loom_verify_result_t verify_result = {};
  IREE_ASSERT_OK(loom_verify_module(module_, &verify_options, &verify_result));
  EXPECT_EQ(verify_result.error_count, 0u);
}

TEST_F(CallableInlineTest, ConsumingInlinePreservesNonReturningLoop) {
  const loom_symbol_ref_t callee_ref = MakeSymbol(IREE_SV("spin"));
  const loom_symbol_ref_t caller_ref = MakeSymbol(IREE_SV("caller"));
  loom_op_t* callee_op = nullptr;
  IREE_ASSERT_OK(loom_func_def_build(
      &module_builder_, 0, 0, /*linkage=*/0, 0, 0, 0, 0, 0,
      loom_symbol_ref_null(),
      /*source_signature=*/loom_attr_absent(), 0, loom_named_attr_slice_empty(),
      LOOM_STRING_ID_INVALID, loom_named_attr_slice_empty(), callee_ref,
      nullptr, 0,
      /*signature_flags=*/iree_const_byte_span_empty(), nullptr, 0, nullptr, 0,
      loom_parameterized_attr_array_empty(), nullptr, 0, LOOM_LOCATION_UNKNOWN,
      &callee_op));
  loom_func_like_t callee = loom_func_like_cast(module_, callee_op);
  loom_region_t* callee_body = loom_func_like_body(callee);
  loom_block_t* old_entry = loom_region_entry_block(callee_body);
  loom_builder_t callee_builder = BodyBuilder(callee_op);
  loom_block_t* loop_block = nullptr;
  IREE_ASSERT_OK(loom_region_append_block(module_, callee_body, &loop_block));
  loom_op_t* entry_branch = nullptr;
  IREE_ASSERT_OK(loom_cfg_br_build(&callee_builder, loop_block, nullptr, 0,
                                   LOOM_LOCATION_UNKNOWN, &entry_branch));
  loom_builder_set_block(&callee_builder, loop_block);
  loom_op_t* loop_branch = nullptr;
  IREE_ASSERT_OK(loom_cfg_br_build(&callee_builder, loop_block, nullptr, 0,
                                   LOOM_LOCATION_UNKNOWN, &loop_branch));

  loom_op_t* caller_op = nullptr;
  IREE_ASSERT_OK(loom_func_def_build(
      &module_builder_, 0, 0, /*linkage=*/0, 0, 0, 0, 0, 0,
      loom_symbol_ref_null(),
      /*source_signature=*/loom_attr_absent(), 0, loom_named_attr_slice_empty(),
      LOOM_STRING_ID_INVALID, loom_named_attr_slice_empty(), caller_ref,
      nullptr, 0,
      /*signature_flags=*/iree_const_byte_span_empty(), nullptr, 0, nullptr, 0,
      loom_parameterized_attr_array_empty(), nullptr, 0, LOOM_LOCATION_UNKNOWN,
      &caller_op));
  loom_builder_t caller_builder = BodyBuilder(caller_op);
  loom_op_t* call_op = nullptr;
  IREE_ASSERT_OK(loom_func_call_build(&caller_builder, 0, 0, 0, 0, callee_ref,
                                      nullptr, 0, nullptr, 0, nullptr, 0,
                                      LOOM_LOCATION_UNKNOWN, &call_op));
  loom_op_t* return_op = nullptr;
  IREE_ASSERT_OK(loom_func_return_build(&caller_builder, nullptr, 0,
                                        LOOM_LOCATION_UNKNOWN, &return_op));

  loom_rewriter_t rewriter = {};
  loom_rewriter_initialize(&rewriter, module_, &rewriter_arena_);
  loom_availability_analysis_t availability = InitializeAvailability();
  IREE_ASSERT_OK(loom_callable_inline_consuming_call(&rewriter, &availability,
                                                     call_op, callee));
  loom_rewriter_deinitialize(&rewriter);

  loom_region_t* caller_body =
      loom_func_like_body(loom_func_like_cast(module_, caller_op));
  ASSERT_EQ(caller_body->block_count, 4u);
  loom_block_t* moved_entry = loom_region_block(caller_body, 1);
  EXPECT_NE(moved_entry, old_entry);
  EXPECT_EQ(moved_entry->last_op, entry_branch);
  EXPECT_EQ(loom_cfg_br_dest(entry_branch), loop_block);
  EXPECT_EQ(loom_region_block(caller_body, 2), loop_block);
  EXPECT_EQ(loom_cfg_br_dest(loop_branch), loop_block);
  EXPECT_EQ(loop_branch->parent_op, caller_op);

  const loom_verify_options_t verify_options = {};
  loom_verify_result_t verify_result = {};
  IREE_ASSERT_OK(loom_verify_module(module_, &verify_options, &verify_result));
  EXPECT_EQ(verify_result.error_count, 0u);
}

TEST_F(CallableInlineTest, InlinesExactTemplateCall) {
  loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_symbol_ref_t callee_ref = MakeSymbol(IREE_SV("template_negate"));
  loom_symbol_ref_t caller_ref = MakeSymbol(IREE_SV("caller"));
  BuildNegateTemplate(callee_ref, i32);
  loom_op_t* call_op = nullptr;
  loom_op_t* caller_op =
      BuildTemplateCaller(caller_ref, callee_ref, i32, &call_op);

  loom_rewriter_t rewriter = {};
  loom_rewriter_initialize(&rewriter, module_, &rewriter_arena_);
  IREE_ASSERT_OK(loom_callable_inline_direct_call(&rewriter, call_op));
  loom_rewriter_deinitialize(&rewriter);

  EXPECT_TRUE(iree_any_bit_set(call_op->flags, LOOM_OP_FLAG_DEAD));
  loom_region_t* caller_body =
      loom_func_like_body(loom_func_like_cast(module_, caller_op));
  loom_block_t* caller_block = loom_region_entry_block(caller_body);
  ASSERT_EQ(caller_block->op_count, 2u);
  ASSERT_TRUE(loom_test_neg_isa(loom_block_op(caller_block, 0)));
  ASSERT_TRUE(loom_func_return_isa(loom_block_op(caller_block, 1)));
}

TEST_F(CallableInlineTest, InlinesMultiResultCall) {
  loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_symbol_ref_t callee_ref = MakeSymbol(IREE_SV("swap_and_negate"));
  loom_symbol_ref_t caller_ref = MakeSymbol(IREE_SV("caller"));
  BuildSwapAndNegateFunction(callee_ref, i32);
  loom_op_t* call_op = nullptr;
  loom_op_t* caller_op =
      BuildTwoResultCaller(caller_ref, callee_ref, i32, &call_op);
  loom_func_like_t caller = loom_func_like_cast(module_, caller_op);
  uint16_t arg_count = 0;
  const loom_value_id_t* args = loom_func_like_arg_ids(caller, &arg_count);
  ASSERT_EQ(arg_count, 2u);

  loom_rewriter_t rewriter = {};
  loom_rewriter_initialize(&rewriter, module_, &rewriter_arena_);
  IREE_ASSERT_OK(loom_callable_inline_direct_call(&rewriter, call_op));
  loom_rewriter_deinitialize(&rewriter);

  EXPECT_TRUE(iree_any_bit_set(call_op->flags, LOOM_OP_FLAG_DEAD));
  loom_region_t* caller_body = loom_func_like_body(caller);
  loom_block_t* caller_block = loom_region_entry_block(caller_body);
  ASSERT_EQ(caller_block->op_count, 2u);
  ASSERT_TRUE(loom_test_neg_isa(loom_block_op(caller_block, 0)));
  ASSERT_TRUE(loom_func_return_isa(loom_block_op(caller_block, 1)));
  loom_value_id_t negated =
      loom_test_neg_result(loom_block_op(caller_block, 0));
  EXPECT_TRUE(iree_string_view_equal(
      loom_string_table_get(&module_->strings,
                            loom_module_value(module_, negated)->name_id),
      IREE_SV("negated")));
  loom_value_slice_t returned =
      loom_func_return_operands(loom_block_op(caller_block, 1));
  ASSERT_EQ(returned.count, 2u);
  EXPECT_EQ(returned.values[0], args[1]);
  EXPECT_EQ(returned.values[1], negated);
}

TEST_F(CallableInlineTest, RejectsRecursiveSelfInline) {
  loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_symbol_ref_t self_ref = MakeSymbol(IREE_SV("self"));
  loom_op_t* func_op = nullptr;
  IREE_ASSERT_OK(loom_func_def_build(
      &module_builder_, 0, 0, /*linkage=*/0, 0, 0, 0, 0, 0,
      loom_symbol_ref_null(),
      /*source_signature=*/loom_attr_absent(), 0, loom_named_attr_slice_empty(),
      LOOM_STRING_ID_INVALID, loom_named_attr_slice_empty(), self_ref, &i32, 1,
      /*signature_flags=*/iree_const_byte_span_empty(), &i32, 1, nullptr, 0,
      loom_parameterized_attr_array_empty(), nullptr, 0, LOOM_LOCATION_UNKNOWN,
      &func_op));
  loom_func_like_t func = loom_func_like_cast(module_, func_op);
  uint16_t arg_count = 0;
  const loom_value_id_t* args = loom_func_like_arg_ids(func, &arg_count);
  ASSERT_EQ(arg_count, 1u);

  loom_builder_t body_builder = BodyBuilder(func_op);
  loom_op_t* call_op = nullptr;
  IREE_ASSERT_OK(loom_func_call_build(&body_builder, 0, 0, 0, 0, self_ref, args,
                                      1, &i32, 1, nullptr, 0,
                                      LOOM_LOCATION_UNKNOWN, &call_op));
  loom_value_id_t call_result = loom_func_call_results(call_op).values[0];
  loom_op_t* return_op = nullptr;
  IREE_ASSERT_OK(loom_func_return_build(&body_builder, &call_result, 1,
                                        LOOM_LOCATION_UNKNOWN, &return_op));

  loom_rewriter_t rewriter = {};
  loom_rewriter_initialize(&rewriter, module_, &rewriter_arena_);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        loom_callable_inline_direct_call(&rewriter, call_op));
  loom_rewriter_deinitialize(&rewriter);
}

TEST_F(CallableInlineTest, RejectsMoveIntoDescendantBlockBeforeMutation) {
  loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_symbol_ref_t function_ref = MakeSymbol(IREE_SV("negate"));
  loom_op_t* function_op = BuildNegateFunction(function_ref, i32);
  loom_block_t* module_block = loom_module_block(module_);
  loom_block_t* body_block = loom_region_entry_block(
      loom_func_like_body(loom_func_like_cast(module_, function_op)));
  ASSERT_NE(body_block, nullptr);

  loom_rewriter_t rewriter = {};
  loom_rewriter_initialize(&rewriter, module_, &rewriter_arena_);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        loom_rewriter_move_to_block_end(
                            &rewriter, function_op, body_block, function_op));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_FAILED_PRECONDITION,
      loom_rewriter_move_to_block_end(&rewriter, function_op, body_block,
                                      /*target_parent_op=*/nullptr));
  loom_rewriter_deinitialize(&rewriter);

  EXPECT_EQ(function_op->parent_block, module_block);
  EXPECT_EQ(function_op->parent_op, nullptr);
  EXPECT_EQ(module_block->op_count, 1u);
  EXPECT_EQ(body_block->op_count, 2u);
}

TEST_F(CallableInlineTest, CloneDefinitionRemapsOnlySelfReferences) {
  loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_symbol_ref_t helper_ref = MakeSymbol(IREE_SV("helper"));
  BuildNegateFunction(helper_ref, i32);
  loom_symbol_ref_t source_ref = MakeSymbol(IREE_SV("source"));
  loom_op_t* source_self_call = nullptr;
  loom_op_t* source_op =
      BuildCaller(source_ref, source_ref, i32, &source_self_call);

  loom_func_like_t source = loom_func_like_cast(module_, source_op);
  uint16_t arg_count = 0;
  const loom_value_id_t* args = loom_func_like_arg_ids(source, &arg_count);
  ASSERT_EQ(arg_count, 1u);
  loom_block_t* source_block =
      loom_region_entry_block(loom_func_like_body(source));
  loom_op_t* source_return = loom_block_op(source_block, 1);
  loom_builder_t body_builder = BodyBuilder(source_op);
  loom_builder_set_before(&body_builder, source_return);
  loom_op_t* source_helper_call = nullptr;
  IREE_ASSERT_OK(loom_func_call_build(
      &body_builder, 0, 0, 0, 0, helper_ref, args, 1, &i32, 1, nullptr, 0,
      LOOM_LOCATION_UNKNOWN, &source_helper_call));

  loom_symbol_ref_t target_ref = MakeSymbol(IREE_SV("target"));
  loom_ir_remap_op_projection_t calls[] = {{source_self_call, nullptr},
                                           {source_helper_call, nullptr}};
  loom_ir_remap_t retained_remap;
  const loom_callable_clone_options_t options = {
      .observer = {},
      .op_projection = {calls, IREE_ARRAYSIZE(calls)},
      .retained_remap = &retained_remap,
  };
  loom_func_like_t cloned = {};
  IREE_ASSERT_OK(loom_callable_clone_definition(&module_builder_, source,
                                                target_ref, &options,
                                                &rewriter_arena_, &cloned));

  ASSERT_EQ(source_block->op_count, 3u);
  EXPECT_EQ(loom_func_call_callee(source_self_call).symbol_id,
            source_ref.symbol_id);
  EXPECT_EQ(loom_func_call_callee(source_helper_call).symbol_id,
            helper_ref.symbol_id);

  ASSERT_TRUE(loom_func_like_isa(cloned));
  EXPECT_NE(cloned.op, source.op);
  EXPECT_EQ(loom_func_like_callee(cloned).symbol_id, target_ref.symbol_id);
  EXPECT_EQ(module_->symbols.entries[target_ref.symbol_id].defining_op,
            cloned.op);
  loom_block_t* cloned_block =
      loom_region_entry_block(loom_func_like_body(cloned));
  ASSERT_EQ(cloned_block->op_count, 3u);
  loom_op_t* cloned_self_call = loom_block_op(cloned_block, 0);
  loom_op_t* cloned_helper_call = loom_block_op(cloned_block, 1);
  EXPECT_EQ(calls[0].target_op, cloned_self_call);
  EXPECT_EQ(calls[1].target_op, cloned_helper_call);
  loom_value_id_t cloned_argument;
  ASSERT_TRUE(loom_ir_remap_try_lookup_value(&retained_remap, args[0],
                                             &cloned_argument));
  EXPECT_EQ(cloned_argument, cloned_block->arg_ids[0]);
  loom_attribute_t projected_symbol;
  IREE_ASSERT_OK(loom_ir_remap_attribute(
      &retained_remap, loom_attr_symbol(source_ref), &projected_symbol));
  EXPECT_EQ(loom_attr_as_symbol(projected_symbol).symbol_id,
            target_ref.symbol_id);
  // Retained correspondence outlives invocation-local observers and selected
  // operation arrays. It keeps the symbol transform, but neither callback.
  EXPECT_EQ(retained_remap.clone_observer.fn, nullptr);
  EXPECT_EQ(retained_remap.clone_observer.finish_fn, nullptr);
  EXPECT_EQ(retained_remap.clone_observer.user_data, nullptr);
  EXPECT_EQ(retained_remap.op_projection.entries, nullptr);
  EXPECT_EQ(retained_remap.op_projection.count, 0u);
  ASSERT_TRUE(loom_func_call_isa(cloned_self_call));
  ASSERT_TRUE(loom_func_call_isa(cloned_helper_call));
  EXPECT_EQ(loom_func_call_callee(cloned_self_call).symbol_id,
            target_ref.symbol_id);
  EXPECT_EQ(loom_func_call_callee(cloned_helper_call).symbol_id,
            helper_ref.symbol_id);
}

class CallableBatchTest : public CallableInlineTest,
                          public ::testing::WithParamInterface<bool> {};

TEST_P(CallableBatchTest, PublishesBlockOrderAcrossInterleavedCallers) {
  const bool external_result_use = GetParam();
  const loom_type_t f32 = loom_type_scalar(LOOM_SCALAR_TYPE_F32);
  const loom_symbol_ref_t callee_ref = MakeSymbol(IREE_SV("negate"));
  loom_op_t* callee_op = BuildNegateFunction(callee_ref, f32);
  loom_func_like_t callee = loom_func_like_cast(module_, callee_op);
  loom_region_t* callee_body = loom_func_like_body(callee);
  loom_block_t* callee_entry = loom_region_entry_block(callee_body);
  loom_block_t* callee_exit = nullptr;
  IREE_ASSERT_OK(loom_region_append_block(module_, callee_body, &callee_exit));
  loom_rewriter_t rewriter = {};
  loom_rewriter_initialize(&rewriter, module_, &rewriter_arena_);
  IREE_ASSERT_OK(loom_rewriter_move_to_block_end(
      &rewriter, callee_entry->last_op, callee_exit, callee_op));
  loom_builder_t callee_builder = BodyBuilder(callee_op);
  loom_op_t* branch = nullptr;
  IREE_ASSERT_OK(loom_cfg_br_build(&callee_builder, callee_exit, nullptr, 0,
                                   LOOM_LOCATION_UNKNOWN, &branch));

  loom_callable_inline_site_t sites[4];
  loom_region_t* callers[2];
  loom_block_t* original_exits[2];
  const iree_string_view_t names[] = {IREE_SV("left"), IREE_SV("right")};
  for (int i = 0; i < 2; ++i) {
    loom_op_t* first_call = nullptr;
    loom_op_t* caller_op =
        BuildCaller(MakeSymbol(names[i]), callee_ref, f32, &first_call);
    callers[i] = loom_func_like_body(loom_func_like_cast(module_, caller_op));
    loom_block_t* entry = loom_region_entry_block(callers[i]);
    loom_op_t* return_op = entry->last_op;
    loom_builder_t builder = BodyBuilder(caller_op);
    loom_builder_set_before(&builder, return_op);
    const loom_value_id_t input =
        external_result_use ? loom_func_call_results(first_call).values[0]
                            : loom_block_arg_id(entry, 0);
    loom_op_t* second_call = nullptr;
    IREE_ASSERT_OK(loom_func_call_build(&builder, 0, 0, 0, 0, callee_ref,
                                        &input, 1, &f32, 1, nullptr, 0,
                                        LOOM_LOCATION_UNKNOWN, &second_call));
    IREE_ASSERT_OK(loom_rewriter_set_operand(
        &rewriter, return_op, 0,
        loom_func_call_results(second_call).values[0]));
    IREE_ASSERT_OK(
        loom_region_append_block(module_, callers[i], &original_exits[i]));
    if (external_result_use) {
      IREE_ASSERT_OK(loom_rewriter_move_to_block_end(
          &rewriter, return_op, original_exits[i], caller_op));
      loom_builder_set_block(&builder, entry);
      IREE_ASSERT_OK(loom_cfg_br_build(&builder, original_exits[i], nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &branch));
    } else {
      loom_builder_set_block(&builder, original_exits[i]);
      const loom_value_id_t argument = loom_block_arg_id(entry, 0);
      IREE_ASSERT_OK(loom_func_return_build(&builder, &argument, 1,
                                            LOOM_LOCATION_UNKNOWN, &return_op));
    }
    // Interleave the two destinations, preserving right-to-left call order.
    sites[i] = {second_call, callee, loom_cfg_br_build};
    sites[i + 2] = {first_call, callee, loom_cfg_br_build};
  }
  IREE_ASSERT_OK(loom_callable_inline_calls_with_branch(&rewriter, nullptr, 0));
  IREE_ASSERT_OK(loom_callable_inline_calls_with_branch(&rewriter, sites,
                                                        IREE_ARRAYSIZE(sites)));
  loom_rewriter_deinitialize(&rewriter);

  for (int i = 0; i < 2; ++i) {
    loom_region_t* body = callers[i];
    ASSERT_EQ(body->block_count, 8u);
    EXPECT_EQ(body->blocks[external_result_use ? 7 : 1], original_exits[i]);
    const uint16_t first_index = external_result_use ? 1 : 5;
    const uint16_t second_index = external_result_use ? 4 : 2;
    EXPECT_EQ(loom_cfg_br_dest(body->blocks[0]->last_op),
              body->blocks[first_index]);
    EXPECT_EQ(loom_cfg_br_dest(body->blocks[first_index + 2]->last_op),
              body->blocks[second_index]);
    for (uint16_t j = 0; j < body->block_count; ++j) {
      EXPECT_EQ(body->blocks[j]->parent_region, body);
      EXPECT_EQ(body->blocks[j]->region_index, j);
    }
  }
  EXPECT_EQ(callee_body->block_count, 2u);
  const loom_verify_options_t verify_options = {
      .sink = {loom_diagnostic_stderr_sink, nullptr},
  };
  loom_verify_result_t verify_result = {};
  IREE_ASSERT_OK(loom_verify_module(module_, &verify_options, &verify_result));
  EXPECT_EQ(verify_result.error_count, 0u);
}

INSTANTIATE_TEST_SUITE_P(AppendAndOrdered, CallableBatchTest,
                         ::testing::Bool());

}  // namespace
}  // namespace loom
