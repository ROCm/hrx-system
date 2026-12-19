// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstdint>
#include <tuple>
#include <utility>

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/cfg/ops.h"
#include "loom/ops/error/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/test/ops.h"
#include "loom/pass/value_facts.h"
#include "loom/rewrite/fact_propagation.h"
#include "loom/rewrite/rewriter.h"

namespace loom {
namespace {

class FactSummaryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &block_pool_);
    loom_context_initialize(iree_allocator_system(), &context_);
    iree_host_size_t vtable_count = 0;
    const loom_op_vtable_t* const* vtables =
        loom_test_dialect_vtables(&vtable_count);
    IREE_ASSERT_OK(loom_context_register_dialect(
        &context_, LOOM_DIALECT_TEST, vtables, (uint16_t)vtable_count));
    vtables = loom_scf_dialect_vtables(&vtable_count);
    IREE_ASSERT_OK(loom_context_register_dialect(
        &context_, LOOM_DIALECT_SCF, vtables, (uint16_t)vtable_count));
    vtables = loom_cfg_dialect_vtables(&vtable_count);
    IREE_ASSERT_OK(loom_context_register_dialect(
        &context_, LOOM_DIALECT_CFG, vtables, (uint16_t)vtable_count));
    vtables = loom_error_dialect_vtables(&vtable_count);
    IREE_ASSERT_OK(loom_context_register_dialect(
        &context_, LOOM_DIALECT_ERROR, vtables, (uint16_t)vtable_count));
    IREE_ASSERT_OK(loom_context_finalize(&context_));
    IREE_ASSERT_OK(loom_module_allocate(&context_, IREE_SV("test"),
                                        &block_pool_, nullptr,
                                        iree_allocator_system(), &module_));

    loom_builder_t module_builder;
    loom_builder_initialize(module_, &module_->arena,
                            loom_module_block(module_), &module_builder);
    loom_string_id_t name_id = LOOM_STRING_ID_INVALID;
    IREE_ASSERT_OK(loom_builder_intern_string(&module_builder,
                                              IREE_SV("test_fn"), &name_id));
    uint16_t symbol_id = LOOM_SYMBOL_ID_INVALID;
    IREE_ASSERT_OK(loom_module_add_symbol(module_, name_id, &symbol_id));
    loom_symbol_ref_t callee = {.module_id = 0, .symbol_id = symbol_id};
    loom_op_t* func_op = nullptr;
    IREE_ASSERT_OK(loom_test_func_build(
        &module_builder, 0, 0, 0, callee, nullptr, 0, nullptr, 0, nullptr, 0,
        nullptr, 0, LOOM_LOCATION_UNKNOWN, &func_op));
    function_ = loom_func_like_cast(module_, func_op);
    loom_builder_initialize(
        module_, &module_->arena,
        loom_region_entry_block(loom_func_like_body(function_)), &builder_);
    loom_builder_enter_region(&builder_, function_.op,
                              loom_func_like_body(function_));
  }

  void TearDown() override {
    loom_module_free(module_);
    loom_context_deinitialize(&context_);
    iree_arena_block_pool_deinitialize(&block_pool_);
  }

  // Compare every current definition, including block arguments and users
  // outside the edited region, against an independently evaluated scope.
  void CheckFreshFacts(const loom_value_fact_table_t* facts) {
    loom_pass_value_fact_owner_t owner;
    loom_pass_value_fact_owner_initialize(&block_pool_, &owner);
    loom_value_fact_table_t* fresh = nullptr;
    IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
        &owner, module_, loom_pass_value_fact_scope_function(function_),
        &fresh));
    loom_value_fact_scope_iterator_t iterator;
    loom_value_fact_table_scope_begin(fresh, &iterator);
    for (auto value = loom_value_fact_scope_next(&iterator);
         value != LOOM_VALUE_ID_INVALID;
         value = loom_value_fact_scope_next(&iterator)) {
      EXPECT_TRUE(loom_value_fact_table_facts_equal_for_type(
          module_, loom_module_value_type(module_, value), facts,
          loom_value_fact_table_lookup(facts, value), fresh,
          loom_value_fact_table_lookup(fresh, value)))
          << value;
    }
    loom_pass_value_fact_owner_deinitialize(&owner);
  }

  // Shared backing for module and analysis arenas.
  iree_arena_block_pool_t block_pool_;
  // Registered operation semantics used by the fixture.
  loom_context_t context_;
  // Source module owned by the fixture.
  loom_module_t* module_ = nullptr;
  // Function whose body is transformed.
  loom_func_like_t function_;
  // Builder positioned in the function body.
  loom_builder_t builder_;
};

// Changing the destination of a terminator must withdraw its old proof, even
// when that was the last local exit. Compare both the scope and a downstream
// user with a fresh solve after each completed edit.
TEST_F(FactSummaryTest, OrderedScopeEditsTrackOnlyLocalYields) {
  const auto type = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_op_t* op = nullptr;
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(1), type,
                                          LOOM_LOCATION_UNKNOWN, &op));
  const auto one = loom_test_constant_result(op);
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(2), type,
                                          LOOM_LOCATION_UNKNOWN, &op));
  const auto two = loom_test_constant_result(op);
  loom_op_t* scope = nullptr;
  IREE_ASSERT_OK(loom_scf_try_build(
      &builder_,
      LOOM_SCF_TRY_BUILD_FLAG_HAS_HANDLER | LOOM_SCF_TRY_BUILD_FLAG_HAS_CLEANUP,
      &type, 1, nullptr, 0, LOOM_LOCATION_UNKNOWN, &scope));
  auto* body = loom_scf_try_body(scope);
  auto* handler = loom_scf_try_handler(scope);
  auto* cleanup = loom_scf_try_cleanup(scope);
  auto ready = [&] {
    return loom_rewriter_nested_region_summary_is_ready(
        scope, loom_op_vtable(module_, scope));
  };
  auto at = [scope](loom_builder_t builder, loom_region_t* region) {
    loom_builder_enter_region(&builder, scope, region);
    loom_builder_set_block(&builder, loom_region_entry_block(region));
    return builder;
  };
  EXPECT_FALSE(ready());
  auto nested = at(builder_, body);
  loom_op_t* body_exit = nullptr;
  IREE_ASSERT_OK(loom_scf_yield_build(&nested, &two, 1, LOOM_LOCATION_UNKNOWN,
                                      &body_exit));
  nested = at(builder_, handler);
  loom_op_t* handler_exit = nullptr;
  IREE_ASSERT_OK(loom_scf_yield_build(&nested, &one, 1, LOOM_LOCATION_UNKNOWN,
                                      &handler_exit));
  nested = at(builder_, cleanup);
  IREE_ASSERT_OK(
      loom_scf_yield_build(&nested, nullptr, 0, LOOM_LOCATION_UNKNOWN, &op));
  const auto result = loom_op_results(scope)[0];
  IREE_ASSERT_OK(loom_test_addi_build(&builder_, result, one, type,
                                      LOOM_LOCATION_UNKNOWN, &op));
  IREE_ASSERT_OK(
      loom_test_yield_build(&builder_, nullptr, 0, LOOM_LOCATION_UNKNOWN, &op));

  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &owner);
  const auto function = loom_pass_value_fact_scope_function(function_);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(
      loom_pass_value_fact_owner_acquire(&owner, module_, function, &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  loom_rewriter_attach_value_facts(&rewriter, facts);
  auto check = [&](int64_t lower, int64_t upper) {
    EXPECT_TRUE(ready());
    IREE_ASSERT_OK(loom_rewriter_propagate_value_facts(&rewriter));
    const auto current = loom_value_fact_table_lookup(facts, result);
    EXPECT_EQ(current.range_lo, lower);
    EXPECT_EQ(current.range_hi, upper);
    EXPECT_EQ(loom_value_facts_is_cluster_uniform(current), lower == upper);
    CheckFreshFacts(facts);
  };
  check(1, 2);
  IREE_ASSERT_OK(loom_rewriter_set_operand(&rewriter, handler_exit, 0, two));
  check(2, 2);

  IREE_ASSERT_OK(loom_rewriter_erase(&rewriter, handler_exit));
  EXPECT_FALSE(ready());
  IREE_ASSERT_OK(loom_rewriter_propagate_value_facts(&rewriter));
  EXPECT_FALSE(
      loom_value_facts_is_exact(loom_value_fact_table_lookup(facts, result)));
  nested = at(rewriter.builder, handler);
  IREE_ASSERT_OK(loom_scf_throw_build(&nested,
                                      loom_region_entry_arg_id(handler, 0),
                                      LOOM_LOCATION_UNKNOWN, &handler_exit));
  check(2, 2);

  IREE_ASSERT_OK(loom_rewriter_erase(&rewriter, body_exit));
  nested = at(rewriter.builder, body);
  // The test callable's own zero-result return bypasses the scope result.
  IREE_ASSERT_OK(loom_test_yield_build(&nested, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &body_exit));
  check(INT32_MIN, INT32_MAX);

  IREE_ASSERT_OK(loom_rewriter_erase(&rewriter, handler_exit));
  nested = at(rewriter.builder, handler);
  IREE_ASSERT_OK(loom_scf_yield_build(&nested, &one, 1, LOOM_LOCATION_UNKNOWN,
                                      &handler_exit));
  check(1, 1);
  IREE_ASSERT_OK(loom_rewriter_erase(&rewriter, body_exit));
  nested = at(rewriter.builder, body);
  IREE_ASSERT_OK(loom_scf_yield_build(&nested, &two, 1, LOOM_LOCATION_UNKNOWN,
                                      &body_exit));
  check(1, 2);
  IREE_ASSERT_OK(loom_rewriter_erase(&rewriter, handler_exit));
  loom_op_set_region(scope, handler->parent_index, nullptr);
  check(2, 2);
  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&owner);
  iree_arena_deinitialize(&arena);
}

class NestedSummaryTest : public FactSummaryTest,
                          public ::testing::WithParamInterface<bool> {};

// Lexical containment alone creates no fact dependency. When the inner result
// is yielded by the outer branch, semantic closure queues both summaries.
// The parent must receive the child's final publication even if its summary
// ran first. Unaffected sibling bodies keep their own facts.
TEST_P(NestedSummaryTest, ResultDependencies) {
  const bool uses_inner_result = GetParam();
  const auto i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_op_t* constants[4] = {};
  const int64_t values[] = {1, 2, 9, 1};
  for (int i = 0; i < 4; ++i) {
    IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(values[i]),
                                            i32, LOOM_LOCATION_UNKNOWN,
                                            &constants[i]));
  }
  const auto one = loom_test_constant_result(constants[0]);
  const auto two = loom_test_constant_result(constants[1]);
  const auto nine = loom_test_constant_result(constants[2]);
  loom_op_t* dynamic = nullptr;
  IREE_ASSERT_OK(loom_test_convergent_build(&builder_, one, i32,
                                            LOOM_LOCATION_UNKNOWN, &dynamic));
  loom_op_t* outer = nullptr;
  IREE_ASSERT_OK(loom_test_branch_build(
      &builder_, loom_test_constant_result(constants[3]), &i32, 1, nullptr, 0,
      LOOM_LOCATION_UNKNOWN, &outer));
  loom_op_t* inner = nullptr;
  loom_op_t* sibling = nullptr;
  loom_op_t* producer = nullptr;
  for (int branch_index = 0; branch_index < 2; ++branch_index) {
    auto* region = loom_op_regions(outer)[branch_index];
    auto nested = builder_;
    loom_builder_enter_region(&nested, outer, region);
    loom_builder_set_block(&nested, loom_region_entry_block(region));
    if (branch_index == 0) {
      IREE_ASSERT_OK(loom_test_branch_build(&nested, one, &i32, 1, nullptr, 0,
                                            LOOM_LOCATION_UNKNOWN, &inner));
      for (int inner_index = 0; inner_index < 2; ++inner_index) {
        auto* inner_region = loom_op_regions(inner)[inner_index];
        auto inner_builder = nested;
        loom_builder_enter_region(&inner_builder, inner, inner_region);
        loom_builder_set_block(&inner_builder,
                               loom_region_entry_block(inner_region));
        loom_op_t* add = nullptr;
        IREE_ASSERT_OK(loom_test_addi_build(&inner_builder, two, two, i32,
                                            LOOM_LOCATION_UNKNOWN, &add));
        if (inner_index == 0) {
          producer = add;
        }
        const auto value = loom_test_addi_result(add);
        loom_op_t* yield = nullptr;
        IREE_ASSERT_OK(loom_test_yield_build(&inner_builder, &value, 1,
                                             LOOM_LOCATION_UNKNOWN, &yield));
      }
      loom_op_t* use = nullptr;
      IREE_ASSERT_OK(loom_test_use_build(&nested, loom_op_results(inner), 1,
                                         LOOM_LOCATION_UNKNOWN, &use));
    } else {
      IREE_ASSERT_OK(loom_test_branch_build(&nested, one, &i32, 1, nullptr, 0,
                                            LOOM_LOCATION_UNKNOWN, &sibling));
      for (int sibling_index = 0; sibling_index < 2; ++sibling_index) {
        auto* sibling_region = loom_op_regions(sibling)[sibling_index];
        auto sibling_builder = nested;
        loom_builder_enter_region(&sibling_builder, sibling, sibling_region);
        loom_builder_set_block(&sibling_builder,
                               loom_region_entry_block(sibling_region));
        loom_op_t* yield = nullptr;
        IREE_ASSERT_OK(loom_test_yield_build(&sibling_builder, &two, 1,
                                             LOOM_LOCATION_UNKNOWN, &yield));
      }
    }
    const auto outer_value = branch_index == 0 && uses_inner_result
                                 ? loom_op_results(inner)[0]
                                 : two;
    loom_op_t* yield = nullptr;
    IREE_ASSERT_OK(loom_test_yield_build(&nested, &outer_value, 1,
                                         LOOM_LOCATION_UNKNOWN, &yield));
  }
  loom_op_t* return_op = nullptr;
  IREE_ASSERT_OK(loom_test_yield_build(&builder_, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &return_op));
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &owner);
  const auto scope = loom_pass_value_fact_scope_function(function_);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(
      loom_pass_value_fact_owner_acquire(&owner, module_, scope, &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  IREE_ASSERT_OK(loom_rewriter_enable_worklist(&rewriter));
  loom_rewriter_attach_value_facts(&rewriter, facts);
  struct Observer {
    // Production listener preserving pending-summary coalescing.
    decltype(facts->summary_computed) previous;
    // Enclosing owner with an optional dependency on the inner result.
    const loom_op_t* outer;
    // Direct owner of the mutated result equation.
    const loom_op_t* inner;
    // Independent body whose facts stay current across result-only changes.
    const loom_op_t* sibling;
    // Completed enclosing summaries during this publication.
    size_t outer_count = 0;
    // Completed direct summaries during this publication.
    size_t inner_count = 0;
    // Completed independent summaries during this publication.
    size_t sibling_count = 0;
  } observer{facts->summary_computed, outer, inner, sibling};
  facts->summary_computed = {
      .user_data = &observer,
      .fn =
          [](void* user_data, const loom_op_t* op) {
            auto* observer = static_cast<Observer*>(user_data);
            observer->outer_count += op == observer->outer;
            observer->inner_count += op == observer->inner;
            observer->sibling_count += op == observer->sibling;
            observer->previous.fn(observer->previous.user_data, op);
          },
  };
  for (auto replacement : {nine, two, nine, two}) {
    observer.outer_count = 0;
    observer.inner_count = 0;
    observer.sibling_count = 0;
    IREE_ASSERT_OK(
        loom_rewriter_set_operand(&rewriter, producer, 0, replacement));
    IREE_ASSERT_OK(loom_rewriter_propagate_value_facts(&rewriter));
    EXPECT_EQ(observer.outer_count != 0, uses_inner_result);
    EXPECT_LE(observer.outer_count, 2u);
    EXPECT_EQ(observer.inner_count, 1u);
    EXPECT_EQ(observer.sibling_count, 0u);
    const int64_t selected = replacement == nine ? 11 : 4;
    const auto inner_facts =
        loom_value_fact_table_lookup(facts, loom_op_results(inner)[0]);
    const auto outer_facts =
        loom_value_fact_table_lookup(facts, loom_op_results(outer)[0]);
    EXPECT_TRUE(loom_value_facts_is_exact(inner_facts));
    EXPECT_TRUE(loom_value_facts_is_exact(outer_facts));
    EXPECT_EQ(inner_facts.range_lo, selected);
    EXPECT_EQ(outer_facts.range_lo, uses_inner_result ? selected : 2);
    bool saw_outer_rewrite = false;
    while (auto* op = loom_rewriter_pop(&rewriter)) {
      saw_outer_rewrite |= op == outer;
    }
    EXPECT_TRUE(saw_outer_rewrite);
    CheckFreshFacts(facts);
  }
  // A direct selector edit changes which yield supplies the result.
  // Coalesce it with the yielded-value edit in either order, then compare
  // every live fact.
  for (bool selector_first : {false, true}) {
    auto change_selector = [&]() {
      return loom_test_constant_rewrite_value(
          &rewriter, constants[3], loom_attr_i64(selector_first ? 1 : 0));
    };
    if (selector_first) {
      IREE_ASSERT_OK(change_selector());
    }
    IREE_ASSERT_OK(loom_rewriter_set_operand(&rewriter, producer, 0,
                                             selector_first ? two : nine));
    if (!selector_first) {
      IREE_ASSERT_OK(change_selector());
    }
    observer.sibling_count = 0;
    IREE_ASSERT_OK(loom_rewriter_propagate_value_facts(&rewriter));
    EXPECT_EQ(observer.sibling_count, 0u);
    EXPECT_EQ(loom_value_fact_table_lookup_branch_selection(facts, outer),
              selector_first ? 0 : 1);
    CheckFreshFacts(facts);
  }
  // An unknown selector withdraws the decision even when the yielded
  // facts agree. A later exact input restores it.
  for (bool exact : {false, true}) {
    IREE_ASSERT_OK(loom_rewriter_set_operand(
        &rewriter, outer, 0,
        exact ? one : loom_test_convergent_result(dynamic)));
    IREE_ASSERT_OK(loom_rewriter_propagate_value_facts(&rewriter));
    EXPECT_EQ(loom_value_fact_table_lookup_branch_selection(facts, outer),
              exact ? 0 : LOOM_REGION_INDEX_NONE);
    const auto value =
        loom_value_fact_table_lookup(facts, loom_op_results(outer)[0]);
    EXPECT_EQ(value.range_lo, uses_inner_result && exact ? 4 : 2);
    EXPECT_EQ(value.range_hi, uses_inner_result ? 4 : 2);
  }
  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&owner);
  iree_arena_deinitialize(&arena);
}

INSTANTIATE_TEST_SUITE_P(Dependencies, NestedSummaryTest, ::testing::Bool());

class SummaryChainTest
    : public FactSummaryTest,
      public ::testing::WithParamInterface<std::tuple<int, bool>> {};

// Each result feeds the next branch's selector and both yielded values. A
// head mutation closes that complete semantic dependency graph once, even
// while numeric changes revisit joins. Separate publications must still
// propagate each alternating edit, with or without rewrite notifications.
TEST_P(SummaryChainTest, PublishesSemanticClosureOnce) {
  const auto [branch_count, track_rewrites] = GetParam();
  const auto type = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_op_t* seed = nullptr;
  loom_op_t* zero = nullptr;
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(1), type,
                                          LOOM_LOCATION_UNKNOWN, &seed));
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(0), type,
                                          LOOM_LOCATION_UNKNOWN, &zero));
  auto value = loom_test_constant_result(seed);
  for (int i = 0; i < branch_count; ++i) {
    loom_op_t* branch = nullptr;
    IREE_ASSERT_OK(loom_test_branch_build(&builder_, value, &type, 1, nullptr,
                                          0, LOOM_LOCATION_UNKNOWN, &branch));
    for (int region_index = 0; region_index < 2; ++region_index) {
      auto nested = builder_;
      auto* region = loom_op_regions(branch)[region_index];
      loom_builder_enter_region(&nested, branch, region);
      loom_builder_set_block(&nested, loom_region_entry_block(region));
      loom_op_t* addition = nullptr;
      IREE_ASSERT_OK(loom_test_addi_build(&nested, value,
                                          loom_test_constant_result(zero), type,
                                          LOOM_LOCATION_UNKNOWN, &addition));
      const auto result = loom_test_addi_result(addition);
      loom_op_t* yield = nullptr;
      IREE_ASSERT_OK(loom_test_yield_build(&nested, &result, 1,
                                           LOOM_LOCATION_UNKNOWN, &yield));
    }
    value = loom_op_results(branch)[0];
  }
  loom_op_t* end = nullptr;
  IREE_ASSERT_OK(loom_test_yield_build(&builder_, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &end));
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &owner);
  const auto scope = loom_pass_value_fact_scope_function(function_);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(
      loom_pass_value_fact_owner_acquire(&owner, module_, scope, &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  if (track_rewrites) {
    IREE_ASSERT_OK(loom_rewriter_enable_worklist(&rewriter));
  }
  loom_rewriter_attach_value_facts(&rewriter, facts);
  struct Observer {
    // Normal publication consumer, including pending-membership retirement.
    decltype(facts->summary_computed) previous;
    // Completed joins since the most recent mutation batch.
    size_t count = 0;
  } observer{facts->summary_computed};
  facts->summary_computed = {
      .user_data = &observer,
      .fn =
          [](void* user_data, const loom_op_t* op) {
            auto* observer = static_cast<Observer*>(user_data);
            ++observer->count;
            observer->previous.fn(observer->previous.user_data, op);
          },
  };
  iree_host_size_t retained_rewrite_bytes = 0;
  size_t publication_count = 0;
  for (int64_t replacement : {2, 1, 2, 1}) {
    observer.count = 0;
    IREE_ASSERT_OK(loom_test_constant_rewrite_value(
        &rewriter, seed, loom_attr_i64(replacement)));
    IREE_ASSERT_OK(loom_rewriter_propagate_value_facts(&rewriter));
    EXPECT_LE(observer.count, 2u * branch_count);
    EXPECT_EQ(loom_value_fact_table_lookup(facts, value).range_lo, replacement);
    EXPECT_EQ(loom_value_fact_table_lookup(facts, value).range_hi, replacement);
    while (loom_rewriter_pop(&rewriter)) {
    }
    if (publication_count++ >= 2) {
      EXPECT_EQ(arena.used_allocation_size, retained_rewrite_bytes);
    }
    retained_rewrite_bytes = arena.used_allocation_size;
    CheckFreshFacts(facts);
  }
  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&owner);
  iree_arena_deinitialize(&arena);
}

INSTANTIATE_TEST_SUITE_P(LengthsAndRewriteNotifications, SummaryChainTest,
                         ::testing::Combine(::testing::Values(1, 16, 64),
                                            ::testing::Bool()));

class NewBranchContextTest
    : public FactSummaryTest,
      public ::testing::WithParamInterface<std::tuple<bool, bool>> {};

TEST_P(NewBranchContextTest, PublishesContextBeforeBodyConstruction) {
  const auto [keyed, has_result] = GetParam();
  const uint16_t result_count = has_result ? 1 : 0;
  const auto type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  loom_op_t* zero = nullptr;
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(0), type,
                                          LOOM_LOCATION_UNKNOWN, &zero));
  loom_op_t* dynamic = nullptr;
  IREE_ASSERT_OK(
      loom_test_convergent_build(&builder_, loom_test_constant_result(zero),
                                 type, LOOM_LOCATION_UNKNOWN, &dynamic));
  loom_op_t* constant = nullptr;
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(1), type,
                                          LOOM_LOCATION_UNKNOWN, &constant));
  const auto one = loom_test_constant_result(constant);
  loom_op_t* function_yield = nullptr;
  IREE_ASSERT_OK(loom_test_yield_build(&builder_, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &function_yield));
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &owner);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module_, loom_pass_value_fact_scope_function(function_), &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  loom_rewriter_attach_value_facts(&rewriter, facts);
  loom_builder_set_before(&rewriter.builder, function_yield);
  loom_op_t* branch = nullptr;
  if (keyed) {
    // The last representable region must remain distinct from an unknown
    // choice. One misses every key and zero selects the last key.
    int64_t keys[UINT8_MAX - 1];
    for (int i = 0; i < UINT8_MAX - 1; ++i) {
      keys[i] = i - (UINT8_MAX - 2);
    }
    IREE_ASSERT_OK(loom_scf_switch_build(
        &rewriter.builder, one, &type, result_count, nullptr, 0, keys,
        IREE_ARRAYSIZE(keys), LOOM_LOCATION_UNKNOWN, &branch));
  } else {
    IREE_ASSERT_OK(loom_test_branch_build(&rewriter.builder, one, &type,
                                          result_count, nullptr, 0,
                                          LOOM_LOCATION_UNKNOWN, &branch));
  }
  // Entry context belongs to the region producer, before any child inference.
  EXPECT_EQ(
      loom_value_fact_table_lookup_region_branch_truth(
          facts, loom_op_regions(branch)[0]),
      keyed ? LOOM_REGION_BRANCH_TRUTH_UNKNOWN : LOOM_REGION_BRANCH_TRUTH_TRUE);
  EXPECT_EQ(loom_value_fact_table_lookup_region_branch_truth(
                facts, loom_op_regions(branch)[1]),
            keyed ? LOOM_REGION_BRANCH_TRUTH_UNKNOWN
                  : LOOM_REGION_BRANCH_TRUTH_FALSE);
  if (!has_result) {
    EXPECT_EQ(loom_value_fact_table_lookup_branch_selection(facts, branch), 0);
  }
  for (int region_index = 0; region_index < branch->region_count;
       ++region_index) {
    auto* region = loom_op_regions(branch)[region_index];
    auto nested = rewriter.builder;
    loom_builder_enter_region(&nested, branch, region);
    loom_builder_set_block(&nested, loom_region_entry_block(region));
    loom_op_t* yield = nullptr;
    if (keyed) {
      IREE_ASSERT_OK(loom_scf_yield_build(&nested, &one, result_count,
                                          LOOM_LOCATION_UNKNOWN, &yield));
    } else {
      IREE_ASSERT_OK(loom_test_yield_build(&nested, &one, result_count,
                                           LOOM_LOCATION_UNKNOWN, &yield));
    }
  }
  IREE_ASSERT_OK(loom_rewriter_propagate_value_facts(&rewriter));
  EXPECT_EQ(
      loom_value_fact_table_lookup_region_branch_truth(
          facts, loom_op_regions(branch)[0]),
      keyed ? LOOM_REGION_BRANCH_TRUTH_UNKNOWN : LOOM_REGION_BRANCH_TRUTH_TRUE);
  EXPECT_EQ(loom_value_fact_table_lookup_region_branch_truth(
                facts, loom_op_regions(branch)[1]),
            keyed ? LOOM_REGION_BRANCH_TRUTH_UNKNOWN
                  : LOOM_REGION_BRANCH_TRUTH_FALSE);
  // The input changes the choice without changing any result facts.
  EXPECT_EQ(loom_value_fact_table_lookup_branch_selection(facts, branch), 0);
  const std::pair<loom_value_id_t, uint8_t> edits[] = {
      {loom_test_constant_result(zero), branch->region_count - 1},
      {loom_test_convergent_result(dynamic), LOOM_REGION_INDEX_NONE},
      {one, 0},
  };
  for (const auto& [selector, selected] : edits) {
    IREE_ASSERT_OK(loom_rewriter_set_operand(&rewriter, branch, 0, selector));
    IREE_ASSERT_OK(loom_rewriter_propagate_value_facts(&rewriter));
    EXPECT_EQ(loom_value_fact_table_lookup_branch_selection(facts, branch),
              selected);
    loom_pass_value_fact_owner_t fresh_owner;
    loom_pass_value_fact_owner_initialize(&block_pool_, &fresh_owner);
    loom_value_fact_table_t* fresh = nullptr;
    IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
        &fresh_owner, module_, loom_pass_value_fact_scope_function(function_),
        &fresh));
    EXPECT_EQ(loom_value_fact_table_lookup_branch_selection(fresh, branch),
              selected);
    loom_pass_value_fact_owner_deinitialize(&fresh_owner);
    if (has_result) {
      EXPECT_TRUE(loom_value_facts_equal(
          loom_value_fact_table_lookup(facts, loom_op_results(branch)[0]),
          loom_value_fact_table_lookup(facts, one)));
    }
  }
  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&owner);
  iree_arena_deinitialize(&arena);
}

INSTANTIATE_TEST_SUITE_P(BooleanAndKeyed, NewBranchContextTest,
                         ::testing::Combine(::testing::Bool(),
                                            ::testing::Bool()));

enum class PendingBranchEdit { kKeep, kMove, kErase };

class NestedFeedbackTest
    : public FactSummaryTest,
      public ::testing::WithParamInterface<
          std::tuple<bool, PendingBranchEdit, bool, bool>> {};

// Semantic edits can invalidate feedback even when derived rows are already
// broad. Publishing through a nested summary must both weaken and recover the
// enclosing loop's facts, without relying on the optional rewrite worklist.
// Within a CFG cycle, only the summary's published results reach CFG users;
// child yields cannot schedule that cycle during the loop's feedback solve.
TEST_P(NestedFeedbackTest, RestoresExactState) {
  const auto [is_conditional_loop, branch_edit, track_rewrites, in_cfg_cycle] =
      GetParam();
  const auto i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  const auto index = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  auto constant = [&](int64_t value, loom_type_t type) {
    loom_op_t* op = nullptr;
    IREE_EXPECT_OK(loom_test_constant_build(&builder_, loom_attr_i64(value),
                                            type, LOOM_LOCATION_UNKNOWN, &op));
    return op;
  };
  const auto begin = loom_test_constant_result(constant(0, index));
  auto* limit_op = constant(4, index);
  const auto limit = loom_test_constant_result(limit_op);
  const auto step = loom_test_constant_result(constant(1, index));
  auto* initial_op = constant(2, i32);
  const auto initial = loom_test_constant_result(initial_op);
  const auto stable = loom_test_constant_result(constant(2, i32));
  const auto selector = loom_test_constant_result(constant(1, i32));
  auto* increment = constant(0, i32);
  loom_block_t* cfg_header = nullptr;
  loom_block_t* cfg_egress = nullptr;
  loom_block_t* cfg_exit = nullptr;
  loom_value_id_t cfg_selector = LOOM_VALUE_ID_INVALID;
  loom_value_id_t cfg_result = LOOM_VALUE_ID_INVALID;
  if (in_cfg_cycle) {
    const auto i1 = loom_type_scalar(LOOM_SCALAR_TYPE_I1);
    const auto enabled = loom_test_constant_result(constant(1, i1));
    loom_op_t* unknown = nullptr;
    IREE_ASSERT_OK(loom_test_attrs_build(&builder_, 0, enabled, {}, i1,
                                         LOOM_LOCATION_UNKNOWN, &unknown));
    cfg_selector = loom_test_attrs_result(unknown);
    auto* region = loom_func_like_body(function_);
    region->flags |= LOOM_REGION_INSTANCE_FLAG_CFG;
    IREE_ASSERT_OK(loom_region_append_block(module_, region, &cfg_header));
    IREE_ASSERT_OK(loom_region_append_block(module_, region, &cfg_egress));
    IREE_ASSERT_OK(loom_region_append_block(module_, region, &cfg_exit));
    IREE_ASSERT_OK(
        loom_builder_define_block_arg(&builder_, cfg_exit, i32, &cfg_result));
    loom_op_t* entry = nullptr;
    IREE_ASSERT_OK(loom_cfg_br_build(&builder_, cfg_header, nullptr, 0,
                                     LOOM_LOCATION_UNKNOWN, &entry));
    loom_builder_set_block(&builder_, cfg_header);
  }
  loom_op_t* loop = nullptr;
  if (is_conditional_loop) {
    const auto enabled = loom_test_constant_result(
        constant(1, loom_type_scalar(LOOM_SCALAR_TYPE_I1)));
    loom_op_t* unknown = nullptr;
    IREE_ASSERT_OK(loom_test_attrs_build(&builder_, 0, enabled, {},
                                         loom_type_scalar(LOOM_SCALAR_TYPE_I1),
                                         LOOM_LOCATION_UNKNOWN, &unknown));
    IREE_ASSERT_OK(loom_scf_while_build(&builder_, &initial, 1, nullptr,
                                        nullptr, 1, nullptr, 0,
                                        LOOM_LOCATION_UNKNOWN, &loop));
    auto* before =
        loom_loop_like_condition_region(loom_loop_like_cast(module_, loop));
    auto* before_block = loom_region_entry_block(before);
    auto before_builder = builder_;
    loom_builder_enter_region(&before_builder, loop, before);
    loom_builder_set_block(&before_builder, before_block);
    const auto before_value = loom_block_arg_id(before_block, 0);
    loom_op_t* condition = nullptr;
    IREE_ASSERT_OK(loom_scf_condition_build(
        &before_builder, loom_test_attrs_result(unknown), &before_value, 1,
        LOOM_LOCATION_UNKNOWN, &condition));
  } else {
    IREE_ASSERT_OK(loom_scf_for_build(
        &builder_, 0, begin, limit, step, &initial, 1, nullptr, nullptr, 0,
        LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID, 0, 0,
        LOOM_LOCATION_UNKNOWN, &loop));
  }
  auto* body = loom_loop_like_body(loom_loop_like_cast(module_, loop));
  auto* block = loom_region_entry_block(body);
  const auto carried = loom_block_arg_id(block, is_conditional_loop ? 0 : 1);
  auto body_builder = builder_;
  loom_builder_enter_region(&body_builder, loop, body);
  loom_builder_set_block(&body_builder, block);
  loom_op_t* iv_user = nullptr;
  if (!is_conditional_loop) {
    IREE_ASSERT_OK(loom_test_addi_build(
        &body_builder, loom_loop_like_iv(loom_loop_like_cast(module_, loop)),
        step, index, LOOM_LOCATION_UNKNOWN, &iv_user));
  }
  loom_op_t* branch = nullptr;
  IREE_ASSERT_OK(loom_test_branch_build(&body_builder, selector, &i32, 1,
                                        nullptr, 0, LOOM_LOCATION_UNKNOWN,
                                        &branch));
  loom_op_t* additions[2] = {};
  for (int i = 0; i < 2; ++i) {
    auto* region = loom_op_regions(branch)[i];
    auto inner_builder = body_builder;
    loom_builder_enter_region(&inner_builder, branch, region);
    loom_builder_set_block(&inner_builder, loom_region_entry_block(region));
    IREE_ASSERT_OK(loom_test_addi_build(
        &inner_builder, carried, loom_test_constant_result(increment), i32,
        LOOM_LOCATION_UNKNOWN, &additions[i]));
    const auto value = loom_test_addi_result(additions[i]);
    loom_op_t* yield = nullptr;
    IREE_ASSERT_OK(loom_test_yield_build(&inner_builder, &value, 1,
                                         LOOM_LOCATION_UNKNOWN, &yield));
  }
  loom_op_t* independent = nullptr;
  IREE_ASSERT_OK(loom_test_branch_build(&body_builder, selector, &i32, 1,
                                        nullptr, 0, LOOM_LOCATION_UNKNOWN,
                                        &independent));
  for (int i = 0; i < 2; ++i) {
    auto nested = body_builder;
    loom_builder_enter_region(&nested, independent,
                              loom_op_regions(independent)[i]);
    loom_op_t* yield = nullptr;
    IREE_ASSERT_OK(loom_test_yield_build(&nested, &stable, 1,
                                         LOOM_LOCATION_UNKNOWN, &yield));
  }
  loom_op_t* yield = nullptr;
  IREE_ASSERT_OK(loom_scf_yield_build(&body_builder, loom_op_results(branch), 1,
                                      LOOM_LOCATION_UNKNOWN, &yield));
  loom_op_t* end = nullptr;
  if (in_cfg_cycle) {
    IREE_ASSERT_OK(loom_cfg_cond_br_build(&builder_, cfg_selector, cfg_header,
                                          cfg_egress, LOOM_LOCATION_UNKNOWN,
                                          &end));
    loom_builder_set_block(&builder_, cfg_egress);
    IREE_ASSERT_OK(loom_cfg_br_build(&builder_, cfg_exit, loom_op_results(loop),
                                     1, LOOM_LOCATION_UNKNOWN, &end));
    loom_builder_set_block(&builder_, cfg_exit);
    IREE_ASSERT_OK(loom_test_use_build(&builder_, &cfg_result, 1,
                                       LOOM_LOCATION_UNKNOWN, &end));
  }
  IREE_ASSERT_OK(loom_test_yield_build(&builder_, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &end));
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &owner);
  const auto scope = loom_pass_value_fact_scope_function(function_);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(
      loom_pass_value_fact_owner_acquire(&owner, module_, scope, &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  if (track_rewrites) {
    IREE_ASSERT_OK(loom_rewriter_enable_worklist(&rewriter));
  }
  loom_rewriter_attach_value_facts(&rewriter, facts);
  struct Observer {
    // Production completion consumer that retires pending equations.
    decltype(facts->summary_computed) previous;
    // Loop whose maintained solve must consume its own region publication.
    const loom_op_t* loop;
    // Body independent of loop feedback, including its execution scope.
    const loom_op_t* independent;
    // Complete evaluations of the maintained loop summary.
    size_t loop_count = 0;
    // Complete evaluations of that body's result join.
    size_t independent_count = 0;
  } observer{facts->summary_computed, loop, independent};
  facts->summary_computed = {
      .user_data = &observer,
      .fn =
          [](void* user_data, const loom_op_t* op) {
            auto* observer = static_cast<Observer*>(user_data);
            observer->loop_count += op == observer->loop;
            observer->independent_count += op == observer->independent;
            observer->previous.fn(observer->previous.user_data, op);
          },
  };
  for (int64_t delta : {1, 0, 1, 0}) {
    observer.loop_count = 0;
    observer.independent_count = 0;
    IREE_ASSERT_OK(loom_test_constant_rewrite_value(&rewriter, increment,
                                                    loom_attr_i64(delta)));
    if (branch_edit == PendingBranchEdit::kMove) {
      // Queue the old ownership before moving, then transfer that pending
      // subtree into and out of the loop without changing its valid SSA uses.
      IREE_ASSERT_OK(
          loom_rewriter_add_fact_user_to_worklist(&rewriter, independent));
      IREE_ASSERT_OK(loom_rewriter_move_before(&rewriter, independent,
                                               delta ? loop : branch));
    } else if (branch_edit == PendingBranchEdit::kErase &&
               !(independent->flags & LOOM_OP_FLAG_DEAD)) {
      IREE_ASSERT_OK(
          loom_rewriter_add_fact_user_to_worklist(&rewriter, independent));
      IREE_ASSERT_OK(loom_rewriter_erase(&rewriter, independent));
    }
#ifndef NDEBUG
    const uint64_t generation = facts->observation.generation;
#endif
    IREE_ASSERT_OK(loom_rewriter_propagate_value_facts(&rewriter));
#ifndef NDEBUG
    EXPECT_EQ(facts->observation.generation, generation);
    EXPECT_FALSE(facts->observation.pending);
#endif
    while (loom_rewriter_pop(&rewriter)) {
    }
    if (branch_edit == PendingBranchEdit::kKeep) {
      EXPECT_EQ(observer.loop_count, 1u);
      EXPECT_EQ(observer.independent_count, 0u);
    }
    loom_pass_value_fact_owner_t fresh_owner;
    loom_pass_value_fact_owner_initialize(&block_pool_, &fresh_owner);
    loom_value_fact_table_t* fresh = nullptr;
    IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(&fresh_owner, module_,
                                                      scope, &fresh));
    for (auto value :
         {carried, loom_test_addi_result(additions[0]),
          loom_test_addi_result(additions[1]), loom_op_results(branch)[0],
          loom_op_results(loop)[0], loom_op_results(independent)[0]}) {
      if ((independent->flags & LOOM_OP_FLAG_DEAD) &&
          value == loom_op_results(independent)[0]) {
        continue;
      }
      EXPECT_TRUE(loom_value_fact_table_facts_equal_for_type(
          module_, i32, facts, loom_value_fact_table_lookup(facts, value),
          fresh, loom_value_fact_table_lookup(fresh, value)))
          << delta << ":" << value;
      if (delta == 0) {
        EXPECT_EQ(loom_value_fact_table_lookup(facts, value).range_lo, 2);
        EXPECT_EQ(loom_value_fact_table_lookup(facts, value).range_hi, 2);
      }
    }
    if (in_cfg_cycle) {
      const auto actual = loom_value_fact_table_lookup(facts, cfg_result);
      EXPECT_TRUE(loom_value_fact_table_facts_equal_for_type(
          module_, i32, facts, actual, fresh,
          loom_value_fact_table_lookup(fresh, cfg_result)));
      EXPECT_EQ(actual.range_lo,
                loom_value_fact_table_lookup(facts, loom_op_results(loop)[0])
                    .range_lo);
      EXPECT_EQ(actual.range_hi,
                loom_value_fact_table_lookup(facts, loom_op_results(loop)[0])
                    .range_hi);
    }
    loom_pass_value_fact_owner_deinitialize(&fresh_owner);
  }
  if (branch_edit == PendingBranchEdit::kKeep) {
    auto check_input_edit = [&](loom_op_t* input, int64_t value) {
      observer.loop_count = 0;
      observer.independent_count = 0;
      IREE_ASSERT_OK(loom_test_constant_rewrite_value(&rewriter, input,
                                                      loom_attr_i64(value)));
      IREE_ASSERT_OK(loom_rewriter_propagate_value_facts(&rewriter));
      while (loom_rewriter_pop(&rewriter)) {
      }
      EXPECT_EQ(observer.loop_count, 1u);
      EXPECT_EQ(observer.independent_count, 0u);

      CheckFreshFacts(facts);
    };
    // Initial state changes update both loop forms without revisiting an
    // independent nested branch.
    check_input_edit(initial_op, 3);
    check_input_edit(initial_op, 2);
    if (iv_user) {
      // Counted-domain changes also republish IV users even when they are not
      // part of the loop's carried result tuple.
      check_input_edit(limit_op, 5);
      check_input_edit(limit_op, 4);
    }

    // Withdraw and restore each edge in place. A missing backedge leaves
    // only the first header observation. A missing condition withdraws the
    // body arguments and every proof depending on them.
    loom_builder_set_before(&rewriter.builder, loop);
    loom_op_t* cause = nullptr;
    IREE_ASSERT_OK(loom_error_constant_build(
        &rewriter.builder, 0, IREE_STATUS_ABORTED, LOOM_STRING_ID_INVALID,
        LOOM_LOCATION_UNKNOWN, &cause));
    const auto result = loom_op_results(loop)[0];
    auto replace_with_throw = [&](loom_op_t* terminator) {
      auto* region = terminator->parent_block->parent_region;
      IREE_ASSERT_OK(loom_rewriter_erase(&rewriter, terminator));
      IREE_ASSERT_OK(loom_rewriter_propagate_value_facts(&rewriter));
      EXPECT_FALSE(loom_value_facts_is_exact(
          loom_value_fact_table_lookup(facts, result)));
      CheckFreshFacts(facts);
      loom_builder_enter_region(&rewriter.builder, loop, region);
      loom_op_t* raised = nullptr;
      IREE_ASSERT_OK(loom_scf_throw_build(&rewriter.builder,
                                          loom_error_constant_result(cause),
                                          LOOM_LOCATION_UNKNOWN, &raised));
      IREE_ASSERT_OK(loom_rewriter_propagate_value_facts(&rewriter));
      CheckFreshFacts(facts);
    };
    replace_with_throw(yield);
    // The counted range is nonempty. The condition loop may still exit
    // immediately with its initial value.
    EXPECT_EQ(
        loom_value_facts_is_exact(loom_value_fact_table_lookup(facts, result)),
        is_conditional_loop);
    if (iv_user) {
      check_input_edit(limit_op, 0);
      EXPECT_TRUE(loom_value_facts_is_exact(
          loom_value_fact_table_lookup(facts, result)));
      check_input_edit(limit_op, 4);
    }
    IREE_ASSERT_OK(loom_rewriter_erase(&rewriter, block->last_op));
    loom_builder_enter_region(&rewriter.builder, loop, block->parent_region);
    IREE_ASSERT_OK(loom_scf_yield_build(&rewriter.builder,
                                        loom_op_results(branch), 1,
                                        LOOM_LOCATION_UNKNOWN, &yield));
    IREE_ASSERT_OK(loom_rewriter_propagate_value_facts(&rewriter));
    CheckFreshFacts(facts);
    if (is_conditional_loop) {
      auto* before = loom_region_entry_block(loom_scf_while_before(loop));
      const auto predicate = loom_op_const_operands(before->last_op)[0];
      const auto forwarded = loom_op_const_operands(before->last_op)[1];
      replace_with_throw(before->last_op);
      EXPECT_FALSE(loom_value_facts_is_exact(
          loom_value_fact_table_lookup(facts, result)));
      EXPECT_FALSE(loom_value_facts_is_exact(
          loom_value_fact_table_lookup(facts, carried)));
      IREE_ASSERT_OK(loom_rewriter_erase(&rewriter, before->last_op));
      loom_builder_enter_region(&rewriter.builder, loop, before->parent_region);
      loom_op_t* condition = nullptr;
      IREE_ASSERT_OK(
          loom_scf_condition_build(&rewriter.builder, predicate, &forwarded, 1,
                                   LOOM_LOCATION_UNKNOWN, &condition));
      IREE_ASSERT_OK(loom_rewriter_propagate_value_facts(&rewriter));
      CheckFreshFacts(facts);
    }
    EXPECT_TRUE(
        loom_value_facts_is_exact(loom_value_fact_table_lookup(facts, result)));
  }
  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&owner);
  iree_arena_deinitialize(&arena);
}

INSTANTIATE_TEST_SUITE_P(
    CountedAndConditional, NestedFeedbackTest,
    ::testing::Combine(::testing::Bool(),
                       ::testing::Values(PendingBranchEdit::kKeep,
                                         PendingBranchEdit::kMove,
                                         PendingBranchEdit::kErase),
                       ::testing::Bool(), ::testing::Bool()));
}  // namespace
}  // namespace loom
