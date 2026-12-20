// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/callable_effects.h"

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/test/ops.h"
#include "loom/rewrite/rewriter.h"

namespace loom {
namespace {

class CallableEffectsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &block_pool_);
    loom_context_initialize(iree_allocator_system(), &context_);
    iree_host_size_t vtable_count = 0;
    const loom_op_vtable_t* const* vtables =
        loom_func_dialect_vtables(&vtable_count);
    IREE_ASSERT_OK(loom_context_register_dialect(
        &context_, LOOM_DIALECT_FUNC, vtables, (uint16_t)vtable_count));
    vtables = loom_test_dialect_vtables(&vtable_count);
    IREE_ASSERT_OK(loom_context_register_dialect(
        &context_, LOOM_DIALECT_TEST, vtables, (uint16_t)vtable_count));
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

  void AddSymbol(iree_string_view_t name, loom_symbol_ref_t* out_symbol) {
    loom_string_id_t name_id = LOOM_STRING_ID_INVALID;
    IREE_ASSERT_OK(loom_module_intern_string(module_, name, &name_id));
    loom_symbol_id_t symbol_id = LOOM_SYMBOL_ID_INVALID;
    IREE_ASSERT_OK(loom_module_add_symbol(module_, name_id, &symbol_id));
    *out_symbol = loom_symbol_ref_t{.module_id = 0, .symbol_id = symbol_id};
  }

  void BuildDeclaration(iree_string_view_t name, uint8_t effect_contract,
                        loom_func_like_t* out_function) {
    loom_symbol_ref_t symbol = loom_symbol_ref_null();
    AddSymbol(name, &symbol);
    const loom_func_decl_build_flags_t build_flags =
        effect_contract != 0 ? LOOM_FUNC_DECL_BUILD_FLAG_HAS_EFFECT_CONTRACT
                             : 0;
    loom_op_t* function_op = nullptr;
    IREE_ASSERT_OK(loom_func_decl_build(
        &module_builder_, build_flags, /*visibility=*/0, /*retain=*/0,
        /*import_module=*/LOOM_STRING_ID_INVALID,
        /*import_symbol=*/LOOM_STRING_ID_INVALID, /*cc=*/0, effect_contract,
        /*temperature=*/0, /*inline_policy=*/0, loom_symbol_ref_null(),
        /*source_signature=*/loom_attr_absent(), /*abi=*/0,
        loom_named_attr_slice_empty(), LOOM_STRING_ID_INVALID,
        loom_named_attr_slice_empty(), symbol,
        /*arg_types=*/nullptr, /*arg_types_count=*/0,
        /*signature_flags=*/iree_const_byte_span_empty(),
        /*result_types=*/nullptr, /*result_count=*/0,
        /*tied_results=*/nullptr, /*tied_result_count=*/0,
        loom_parameterized_attr_array_empty(),
        /*predicates=*/nullptr, /*predicates_count=*/0, LOOM_LOCATION_UNKNOWN,
        &function_op));
    *out_function = loom_func_like_cast(module_, function_op);
    ASSERT_TRUE(loom_func_like_isa(*out_function));
  }

  void BuildDefinition(iree_string_view_t name,
                       loom_func_like_t* out_function) {
    loom_symbol_ref_t symbol = loom_symbol_ref_null();
    AddSymbol(name, &symbol);
    loom_op_t* function_op = nullptr;
    IREE_ASSERT_OK(loom_func_def_build(
        &module_builder_, /*build_flags=*/0, /*visibility=*/0, /*linkage=*/0,
        /*retain=*/0,
        /*cc=*/0, /*effect_contract=*/0, /*temperature=*/0, /*inline_policy=*/0,
        loom_symbol_ref_null(),
        /*source_signature=*/loom_attr_absent(),
        /*abi=*/0, loom_named_attr_slice_empty(), LOOM_STRING_ID_INVALID,
        loom_named_attr_slice_empty(), symbol,
        /*arg_types=*/nullptr, /*arg_types_count=*/0,
        /*signature_flags=*/iree_const_byte_span_empty(),
        /*result_types=*/nullptr, /*result_count=*/0,
        /*tied_results=*/nullptr, /*tied_result_count=*/0,
        loom_parameterized_attr_array_empty(),
        /*predicates=*/nullptr, /*predicates_count=*/0, LOOM_LOCATION_UNKNOWN,
        &function_op));
    *out_function = loom_func_like_cast(module_, function_op);
    ASSERT_TRUE(loom_func_like_isa(*out_function));
  }

  loom_builder_t BodyBuilder(loom_func_like_t function) {
    loom_builder_t builder;
    loom_builder_initialize(
        module_, &module_->arena,
        loom_region_entry_block(loom_func_like_body(function)), &builder);
    builder.ip.parent_op = function.op;
    return builder;
  }

  void AppendCall(loom_func_like_t caller, loom_func_like_t callee,
                  loom_op_t** out_call_op) {
    loom_builder_t builder = BodyBuilder(caller);
    IREE_ASSERT_OK(loom_func_call_build(
        &builder, /*build_flags=*/0, /*effect_contract=*/0, /*temperature=*/0,
        /*inline_policy=*/0, loom_func_like_callee(callee),
        /*operands=*/nullptr, /*operands_count=*/0,
        /*result_types=*/nullptr, /*result_count=*/0,
        /*tied_results=*/nullptr, /*tied_result_count=*/0,
        LOOM_LOCATION_UNKNOWN, out_call_op));
  }

  void AppendReturn(loom_func_like_t function) {
    loom_builder_t builder = BodyBuilder(function);
    loom_op_t* return_op = nullptr;
    IREE_ASSERT_OK(loom_func_return_build(&builder, /*operands=*/nullptr,
                                          /*operands_count=*/0,
                                          LOOM_LOCATION_UNKNOWN, &return_op));
  }

  void AppendAllocation(loom_func_like_t function) {
    loom_builder_t builder = BodyBuilder(function);
    loom_op_t* size_op = nullptr;
    IREE_ASSERT_OK(loom_test_constant_build(
        &builder, loom_attr_i64(16), loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
        LOOM_LOCATION_UNKNOWN, &size_op));
    loom_op_t* allocation_op = nullptr;
    IREE_ASSERT_OK(loom_test_alloc_build(
        &builder, loom_test_constant_result(size_op), loom_type_pool(),
        LOOM_LOCATION_UNKNOWN, &allocation_op));
  }

  iree_arena_block_pool_t block_pool_;
  loom_context_t context_;
  loom_module_t* module_ = nullptr;
  loom_builder_t module_builder_ = {};
  iree_arena_allocator_t rewriter_arena_;
};

TEST_F(CallableEffectsTest, DeclarationsUseExplicitEffectContracts) {
  loom_func_like_t unspecified = {};
  BuildDeclaration(IREE_SV("unspecified"), /*effect_contract=*/0, &unspecified);
  EXPECT_FALSE(loom_callable_effects_is_pure(unspecified));
  EXPECT_TRUE(loom_callable_effects_may_access_memory(unspecified));
  EXPECT_TRUE(loom_callable_effects_may_create_resources(unspecified));
  EXPECT_EQ(loom_callable_effects_read_memory_spaces(unspecified),
            1u << LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN);
  EXPECT_EQ(loom_callable_effects_written_memory_spaces(unspecified),
            1u << LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN);

  loom_func_like_t pure = {};
  BuildDeclaration(IREE_SV("pure"), LOOM_CALLABLE_EFFECT_CONTRACT_PURE, &pure);
  EXPECT_TRUE(loom_callable_effects_is_pure(pure));
  EXPECT_FALSE(loom_callable_effects_has_readonly_contract(pure));
  EXPECT_FALSE(loom_callable_effects_may_access_memory(pure));
  EXPECT_FALSE(loom_callable_effects_may_create_resources(pure));
  EXPECT_EQ(loom_callable_effects_read_memory_spaces(pure), 0);
  EXPECT_EQ(loom_callable_effects_written_memory_spaces(pure), 0);

  loom_func_like_t readonly = {};
  BuildDeclaration(IREE_SV("readonly"), LOOM_CALLABLE_EFFECT_CONTRACT_READONLY,
                   &readonly);
  EXPECT_FALSE(loom_callable_effects_is_pure(readonly));
  EXPECT_TRUE(loom_callable_effects_has_readonly_contract(readonly));
  EXPECT_TRUE(loom_callable_effects_may_access_memory(readonly));
  EXPECT_FALSE(loom_callable_effects_may_create_resources(readonly));
  EXPECT_EQ(loom_callable_effects_read_memory_spaces(readonly),
            1u << LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN);
  EXPECT_EQ(loom_callable_effects_written_memory_spaces(readonly), 0);
}

TEST_F(CallableEffectsTest, EffectContractSatisfactionIsDirectional) {
  EXPECT_TRUE(loom_callable_effects_contract_satisfies(
      LOOM_CALLABLE_EFFECT_CONTRACT_PURE, LOOM_CALLABLE_EFFECT_CONTRACT_PURE));
  EXPECT_TRUE(loom_callable_effects_contract_satisfies(
      LOOM_CALLABLE_EFFECT_CONTRACT_PURE,
      LOOM_CALLABLE_EFFECT_CONTRACT_READONLY));
  EXPECT_TRUE(loom_callable_effects_contract_satisfies(
      LOOM_CALLABLE_EFFECT_CONTRACT_READONLY,
      LOOM_CALLABLE_EFFECT_CONTRACT_READONLY));
  EXPECT_FALSE(loom_callable_effects_contract_satisfies(
      LOOM_CALLABLE_EFFECT_CONTRACT_READONLY,
      LOOM_CALLABLE_EFFECT_CONTRACT_PURE));
  EXPECT_TRUE(loom_callable_effects_contract_satisfies(
      LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED,
      LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED));
  EXPECT_FALSE(loom_callable_effects_contract_satisfies(
      LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED,
      LOOM_CALLABLE_EFFECT_CONTRACT_READONLY));
}

TEST_F(CallableEffectsTest, DefinitionsUseBodyEffects) {
  loom_func_like_t pure = {};
  BuildDefinition(IREE_SV("pure"), &pure);
  AppendReturn(pure);
  EXPECT_TRUE(loom_callable_effects_is_pure(pure));
  EXPECT_FALSE(loom_callable_effects_may_access_memory(pure));
  EXPECT_EQ(loom_callable_effects_written_memory_spaces(pure), 0);

  loom_func_like_t unknown_effects = {};
  BuildDeclaration(IREE_SV("unknown_effects"), /*effect_contract=*/0,
                   &unknown_effects);
  loom_func_like_t impure = {};
  BuildDefinition(IREE_SV("impure"), &impure);
  loom_op_t* call_op = nullptr;
  AppendCall(impure, unknown_effects, &call_op);
  AppendReturn(impure);
  EXPECT_FALSE(loom_callable_effects_is_pure(impure));
  EXPECT_TRUE(loom_callable_effects_may_access_memory(impure));
  EXPECT_TRUE(loom_callable_effects_may_create_resources(impure));
  EXPECT_EQ(loom_callable_effects_written_memory_spaces(impure),
            1u << LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN);
}

TEST_F(CallableEffectsTest, FreshIdentityPreventsPureCallCanonicalization) {
  loom_func_like_t allocator = {};
  BuildDefinition(IREE_SV("allocator"), &allocator);
  AppendAllocation(allocator);
  AppendReturn(allocator);
  EXPECT_TRUE(loom_region_may_create_resources(loom_func_like_body(allocator)));
  EXPECT_TRUE(loom_callable_effects_may_create_resources(allocator));
  EXPECT_FALSE(loom_callable_effects_is_pure(allocator));
  EXPECT_EQ(loom_callable_effects_callee_contract(
                module_, loom_func_like_callee(allocator)),
            LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED);

  loom_func_like_t caller = {};
  BuildDefinition(IREE_SV("caller"), &caller);
  loom_op_t* call_op = nullptr;
  AppendCall(caller, allocator, &call_op);
  AppendReturn(caller);

  loom_rewriter_t rewriter = {};
  loom_rewriter_initialize(&rewriter, module_, &rewriter_arena_);
  IREE_EXPECT_OK(loom_func_call_canonicalize(call_op, &rewriter));
  loom_rewriter_deinitialize(&rewriter);

  EXPECT_EQ(loom_func_call_effect_contract(call_op),
            LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED);
  EXPECT_TRUE(loom_callable_effects_may_create_resources(caller));
}

TEST_F(CallableEffectsTest, PropagationRefreshesCallerEffects) {
  loom_func_like_t pure = {};
  BuildDefinition(IREE_SV("pure"), &pure);
  AppendReturn(pure);

  loom_func_like_t caller = {};
  BuildDefinition(IREE_SV("caller"), &caller);
  loom_op_t* call_op = nullptr;
  AppendCall(caller, pure, &call_op);
  AppendReturn(caller);
  EXPECT_TRUE(loom_region_has_read_effects(loom_func_like_body(caller)));
  EXPECT_TRUE(loom_callable_effects_may_access_memory(caller));
  EXPECT_TRUE(loom_callable_effects_may_create_resources(caller));
  EXPECT_EQ(loom_callable_effects_written_memory_spaces(caller),
            1u << LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN);
  EXPECT_EQ(loom_func_call_effective_traits(module_, call_op),
            LOOM_TRAIT_CALLABLE_BOUNDARY | LOOM_TRAIT_UNKNOWN_EFFECTS);
  EXPECT_TRUE(iree_any_bit_set(call_op->traits, LOOM_TRAIT_CALLABLE_BOUNDARY));

  loom_rewriter_t rewriter = {};
  loom_rewriter_initialize(&rewriter, module_, &rewriter_arena_);
  EXPECT_EQ(loom_callable_effects_callee_contract(module_,
                                                  loom_func_like_callee(pure)),
            LOOM_CALLABLE_EFFECT_CONTRACT_PURE);
  IREE_EXPECT_OK(loom_func_call_canonicalize(call_op, &rewriter));
  loom_rewriter_deinitialize(&rewriter);

  EXPECT_EQ(loom_func_call_effect_contract(call_op),
            LOOM_CALLABLE_EFFECT_CONTRACT_PURE);
  EXPECT_EQ(loom_func_call_effective_traits(module_, call_op),
            LOOM_TRAIT_CALLABLE_BOUNDARY | LOOM_TRAIT_PURE);
  EXPECT_TRUE(iree_any_bit_set(call_op->traits, LOOM_TRAIT_CALLABLE_BOUNDARY));
  EXPECT_FALSE(loom_region_has_read_effects(loom_func_like_body(caller)));
  EXPECT_FALSE(loom_region_has_write_effects(loom_func_like_body(caller)));
  EXPECT_FALSE(loom_callable_effects_may_access_memory(caller));
  EXPECT_FALSE(loom_callable_effects_may_create_resources(caller));
  EXPECT_EQ(loom_callable_effects_written_memory_spaces(caller), 0);
  EXPECT_FALSE(loom_region_has_convergent_effects(loom_func_like_body(caller)));
}

TEST_F(CallableEffectsTest, ReadonlyPropagationRetainsReadEffects) {
  loom_func_like_t readonly = {};
  BuildDeclaration(IREE_SV("readonly"), LOOM_CALLABLE_EFFECT_CONTRACT_READONLY,
                   &readonly);

  loom_func_like_t caller = {};
  BuildDefinition(IREE_SV("caller"), &caller);
  loom_op_t* call_op = nullptr;
  AppendCall(caller, readonly, &call_op);
  AppendReturn(caller);

  loom_rewriter_t rewriter = {};
  loom_rewriter_initialize(&rewriter, module_, &rewriter_arena_);
  IREE_EXPECT_OK(loom_func_call_canonicalize(call_op, &rewriter));
  loom_rewriter_deinitialize(&rewriter);

  EXPECT_EQ(loom_func_call_effect_contract(call_op),
            LOOM_CALLABLE_EFFECT_CONTRACT_READONLY);
  EXPECT_EQ(loom_func_call_effective_traits(module_, call_op),
            LOOM_TRAIT_CALLABLE_BOUNDARY | LOOM_TRAIT_READS_MEMORY);
  EXPECT_TRUE(loom_region_has_read_effects(loom_func_like_body(caller)));
  EXPECT_FALSE(loom_region_has_write_effects(loom_func_like_body(caller)));
  EXPECT_TRUE(loom_callable_effects_may_access_memory(caller));
  EXPECT_EQ(loom_callable_effects_written_memory_spaces(caller), 0);
  EXPECT_FALSE(loom_callable_effects_may_create_resources(caller));
}

TEST_F(CallableEffectsTest, RetargetingRefreshesRaiseEffects) {
  loom_func_like_t visible = {};
  BuildDefinition(IREE_SV("visible"), &visible);
  AppendReturn(visible);
  loom_func_like_t raising = {};
  BuildDeclaration(IREE_SV("raising"), LOOM_CALLABLE_EFFECT_CONTRACT_PURE,
                   &raising);
  EXPECT_FALSE(module_->may_have_throws);
  IREE_ASSERT_OK(loom_op_set_attr(
      module_, raising.op, raising.vtable->raise_contract_attr_index,
      loom_attr_enum(LOOM_FUNC_RAISE_CONTRACT_THROWS)));
  EXPECT_TRUE(module_->may_have_throws);
  EXPECT_TRUE(loom_func_like_declares_throws(raising));
  loom_func_like_t caller = {};
  BuildDefinition(IREE_SV("caller"), &caller);
  loom_op_t* op = nullptr;
  AppendCall(caller, visible, &op);
  AppendReturn(caller);

  const loom_call_like_t call = loom_call_like_cast(module_, op);
  loom_call_like_set_effect_contract(module_, call,
                                     LOOM_CALLABLE_EFFECT_CONTRACT_PURE);
  const loom_region_t* body = loom_func_like_body(caller);
  EXPECT_FALSE(loom_region_has_observable_effects(body));
  loom_call_like_set_callee(module_, call, loom_func_like_callee(raising));
  EXPECT_TRUE(loom_region_has_observable_effects(body));
  EXPECT_FALSE(loom_region_has_write_effects(body));
  loom_call_like_set_callee(module_, call, loom_func_like_callee(visible));
  EXPECT_FALSE(loom_region_has_observable_effects(body));
}

}  // namespace
}  // namespace loom
