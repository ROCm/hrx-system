// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/pass/value_facts.h"

#include <cstdint>
#include <string>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/ir/module.h"
#include "loom/ops/test/ops.h"
#include "loom/pass/test/harness.h"
#include "loom/target/facts.h"

namespace loom {
namespace {

static const loom_target_fact_type_t kTestTargetFactType = {
    .name = IREE_SVL("test"),
    .storage_size = sizeof(loom_target_facts_t),
};

static void InitializeTestTargetFacts(iree_string_view_t name,
                                      loom_target_facts_t* out_facts) {
  *out_facts = {
      .fact_type = &kTestTargetFactType,
      .selector = 0,
      .explicit_fields = 0,
      .storage =
          {
              .snapshot = {.name = name},
              .export_plan = {.name = name},
              .config = {.name = name},
              .bundle = {.name = name},
          },
  };
  loom_target_bundle_storage_rebind(&out_facts->storage);
}

class PassValueFactsTest : public PassTestHarness {
 protected:
  loom_value_id_t FirstConstantResult(loom_func_like_t function) {
    loom_region_t* body = loom_func_like_body(function);
    if (!body) {
      ADD_FAILURE() << "function body required";
      return LOOM_VALUE_ID_INVALID;
    }
    const loom_op_t* op = loom_block_const_op(loom_region_entry_block(body), 0);
    if (!op) {
      ADD_FAILURE() << "first op required";
      return LOOM_VALUE_ID_INVALID;
    }
    if (!loom_test_constant_isa(op)) {
      ADD_FAILURE() << "first op must be test.constant";
      return LOOM_VALUE_ID_INVALID;
    }
    return loom_test_constant_result(op);
  }

  loom_value_id_t FirstConstantResult(loom_region_t* region) {
    if (!region) {
      ADD_FAILURE() << "region required";
      return LOOM_VALUE_ID_INVALID;
    }
    const loom_op_t* op =
        loom_block_const_op(loom_region_entry_block(region), 0);
    if (!op) {
      ADD_FAILURE() << "first op required";
      return LOOM_VALUE_ID_INVALID;
    }
    if (!loom_test_constant_isa(op)) {
      ADD_FAILURE() << "first op must be test.constant";
      return LOOM_VALUE_ID_INVALID;
    }
    return loom_test_constant_result(op);
  }
};

TEST_F(PassValueFactsTest, FunctionScopeComputesAndReusesCurrentFunction) {
  loom_module_t* module =
      Parse(IREE_SV("test.func @first() {\n"
                    "  %value = test.constant 42 : i32\n"
                    "  test.yield\n"
                    "}\n"
                    "test.func @second() {\n"
                    "  %value = test.constant 7 : i32\n"
                    "  test.yield\n"
                    "}\n"));
  ASSERT_NE(module, nullptr);
  loom_func_like_t first = Function(module, 0);
  loom_func_like_t second = Function(module, 1);
  loom_value_id_t first_value = FirstConstantResult(first);
  loom_value_id_t second_value = FirstConstantResult(second);
  ASSERT_NE(first_value, LOOM_VALUE_ID_INVALID);
  ASSERT_NE(second_value, LOOM_VALUE_ID_INVALID);

  loom_pass_value_fact_owner_t owner = {};
  loom_pass_value_fact_owner_initialize(block_pool(), &owner);

  const auto first_scope = loom_pass_value_fact_scope_function(first);
  const auto second_scope = loom_pass_value_fact_scope_function(second);
  EXPECT_EQ(loom_pass_value_fact_owner_lookup(&owner, module, first_scope),
            nullptr);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(
      loom_pass_value_fact_owner_acquire(&owner, module, first_scope, &facts));
  ASSERT_NE(facts, nullptr);
  EXPECT_EQ(loom_pass_value_fact_owner_lookup(&owner, module, second_scope),
            nullptr);
  EXPECT_EQ(loom_pass_value_fact_owner_lookup(&owner, module, first_scope),
            facts);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, first_value).range_lo, 42);
  EXPECT_TRUE(loom_value_facts_is_unknown(
      loom_value_fact_table_lookup(facts, second_value)));
  iree_host_size_t touched_count = facts->touched_count;

  loom_value_fact_table_t* reused_facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(&owner, module, first_scope,
                                                    &reused_facts));
  EXPECT_EQ(reused_facts, facts);
  EXPECT_EQ(reused_facts->touched_count, touched_count);

  loom_value_fact_table_t* second_facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module, second_scope, &second_facts));
  EXPECT_EQ(second_facts, facts);
  EXPECT_TRUE(loom_value_facts_is_unknown(
      loom_value_fact_table_lookup(second_facts, first_value)));
  EXPECT_EQ(loom_value_fact_table_lookup(second_facts, second_value).range_lo,
            7);

  loom_pass_value_fact_owner_deinitialize(&owner);
}

TEST_F(PassValueFactsTest, ScopeConstructorsPopulateNamedFields) {
  loom_module_t* module =
      Parse(IREE_SV("test.func @main() {\n"
                    "  %value = test.constant 42 : i32\n"
                    "  test.yield\n"
                    "}\n"));
  ASSERT_NE(module, nullptr);
  loom_func_like_t function = Function(module, 0);
  loom_region_t* region = loom_func_like_body(function);
  loom_target_facts_t target_facts;
  InitializeTestTargetFacts(IREE_SV("test"), &target_facts);

  const loom_pass_value_fact_scope_t none_scope =
      loom_pass_value_fact_scope_none();
  EXPECT_EQ(none_scope.kind, LOOM_PASS_VALUE_FACT_SCOPE_NONE);
  EXPECT_EQ(none_scope.function.op, nullptr);
  EXPECT_EQ(none_scope.function.vtable, nullptr);
  EXPECT_EQ(none_scope.region, nullptr);
  EXPECT_EQ(none_scope.parent_op, nullptr);
  EXPECT_EQ(none_scope.target_facts, nullptr);

  const loom_pass_value_fact_scope_t function_scope =
      loom_pass_value_fact_scope_function(function);
  EXPECT_EQ(function_scope.kind, LOOM_PASS_VALUE_FACT_SCOPE_FUNCTION);
  EXPECT_EQ(function_scope.function.op, function.op);
  EXPECT_EQ(function_scope.function.vtable, function.vtable);
  EXPECT_EQ(function_scope.region, nullptr);
  EXPECT_EQ(function_scope.parent_op, nullptr);
  EXPECT_EQ(function_scope.target_facts, nullptr);

  const loom_pass_value_fact_scope_t target_function_scope =
      loom_pass_value_fact_scope_function_for_target(function, &target_facts);
  EXPECT_EQ(target_function_scope.kind, LOOM_PASS_VALUE_FACT_SCOPE_FUNCTION);
  EXPECT_EQ(target_function_scope.function.op, function.op);
  EXPECT_EQ(target_function_scope.function.vtable, function.vtable);
  EXPECT_EQ(target_function_scope.region, nullptr);
  EXPECT_EQ(target_function_scope.parent_op, nullptr);
  EXPECT_EQ(target_function_scope.target_facts, &target_facts);

  const loom_pass_value_fact_scope_t region_scope =
      loom_pass_value_fact_scope_region(function, region, function.op);
  EXPECT_EQ(region_scope.kind, LOOM_PASS_VALUE_FACT_SCOPE_REGION);
  EXPECT_EQ(region_scope.function.op, function.op);
  EXPECT_EQ(region_scope.function.vtable, function.vtable);
  EXPECT_EQ(region_scope.region, region);
  EXPECT_EQ(region_scope.parent_op, function.op);
  EXPECT_EQ(region_scope.target_facts, nullptr);

  const loom_pass_value_fact_scope_t target_region_scope =
      loom_pass_value_fact_scope_region_for_target(function, region,
                                                   function.op, &target_facts);
  EXPECT_EQ(target_region_scope.kind, LOOM_PASS_VALUE_FACT_SCOPE_REGION);
  EXPECT_EQ(target_region_scope.function.op, function.op);
  EXPECT_EQ(target_region_scope.function.vtable, function.vtable);
  EXPECT_EQ(target_region_scope.region, region);
  EXPECT_EQ(target_region_scope.parent_op, function.op);
  EXPECT_EQ(target_region_scope.target_facts, &target_facts);

  const loom_pass_value_fact_scope_t module_scope =
      loom_pass_value_fact_scope_module();
  EXPECT_EQ(module_scope.kind, LOOM_PASS_VALUE_FACT_SCOPE_MODULE);
  EXPECT_EQ(module_scope.function.op, nullptr);
  EXPECT_EQ(module_scope.function.vtable, nullptr);
  EXPECT_EQ(module_scope.region, nullptr);
  EXPECT_EQ(module_scope.parent_op, nullptr);
  EXPECT_EQ(module_scope.target_facts, nullptr);

  loom_pass_value_fact_owner_t owner = {};
  loom_pass_value_fact_owner_initialize(block_pool(), &owner);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module, target_function_scope, &facts));
  ASSERT_NE(facts, nullptr);
  EXPECT_EQ(facts->context.target_facts, &target_facts);
  loom_pass_value_fact_owner_deinitialize(&owner);
}

TEST_F(PassValueFactsTest, ProducerRangeControlsInitialStorage) {
  loom_module_t* module =
      Parse(IREE_SV("test.func @first() {\n"
                    "  %value = test.constant 42 : i32\n"
                    "  test.yield\n"
                    "}\n"
                    "test.func @second() {\n"
                    "  %value = test.constant 7 : i32\n"
                    "  test.yield\n"
                    "}\n"));
  ASSERT_NE(module, nullptr);
  loom_func_like_t second = Function(module, 1);
  const loom_value_id_t second_value = FirstConstantResult(second);
  ASSERT_NE(second_value, LOOM_VALUE_ID_INVALID);

  loom_pass_value_fact_owner_t owner = {};
  loom_pass_value_fact_owner_initialize(block_pool(), &owner);
  loom_pass_value_fact_scope_t scope =
      loom_pass_value_fact_scope_function(second);
  const loom_value_fact_range_t reserved_values = {
      .first_value_id = second_value,
      .capacity = 1,
  };
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_prepare_range(
      &owner, module, scope, reserved_values, &facts));
  EXPECT_LT(facts->page_count * LOOM_VALUE_FACT_SEGMENT_CAPACITY,
            loom_value_table_capacity(&module->values));
  EXPECT_TRUE(loom_value_facts_is_unknown(
      loom_value_fact_table_lookup(facts, second_value)));
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire_range(
      &owner, module, scope, reserved_values, &facts));
  ASSERT_NE(facts, nullptr);
  EXPECT_EQ(facts->first_page, second_value >> LOOM_VALUE_FACT_SEGMENT_SHIFT);
  EXPECT_EQ(facts->page_count, 1u);
  EXPECT_LT(facts->page_count * LOOM_VALUE_FACT_SEGMENT_CAPACITY,
            loom_value_table_capacity(&module->values));
  EXPECT_EQ(loom_value_fact_table_lookup(facts, second_value).range_lo, 7);

  loom_pass_value_fact_owner_deinitialize(&owner);
}

TEST_F(PassValueFactsTest, ProducerRangeReplacesDeadStorage) {
  std::string source = "test.func @first() {\n";
  for (int i = 0; i < 64; ++i) {
    source += "  %first" + std::to_string(i) + " = test.constant 0 : i32\n";
  }
  source += R"(  test.yield
}
test.func @second() {
  %second = test.constant 7 : i32
  test.yield
}
)";
  loom_module_t* module =
      Parse(iree_make_string_view(source.data(), source.size()));
  ASSERT_NE(module, nullptr);
  loom_func_like_t first = Function(module, 0);
  loom_func_like_t second = Function(module, 1);
  const loom_value_id_t first_value = FirstConstantResult(first);
  const loom_value_id_t second_value = FirstConstantResult(second);
  ASSERT_EQ(first_value, 0u);
  ASSERT_EQ(second_value, 64u);

  loom_pass_value_fact_owner_t owner = {};
  loom_pass_value_fact_owner_initialize(block_pool(), &owner);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire_range(
      &owner, module, loom_pass_value_fact_scope_function(first),
      (loom_value_fact_range_t){
          .first_value_id = 0,
          .capacity = second_value,
      },
      &facts));
  ASSERT_NE(facts, nullptr);
  EXPECT_EQ(facts->first_page, 0u);
  EXPECT_EQ(facts->page_count * LOOM_VALUE_FACT_SEGMENT_CAPACITY, second_value);

  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire_range(
      &owner, module, loom_pass_value_fact_scope_function(second),
      (loom_value_fact_range_t){
          .first_value_id = second_value,
          .capacity = loom_value_table_capacity(&module->values) - second_value,
      },
      &facts));
  EXPECT_EQ(facts->first_page, second_value >> LOOM_VALUE_FACT_SEGMENT_SHIFT);
  EXPECT_EQ(facts->page_count * LOOM_VALUE_FACT_SEGMENT_CAPACITY,
            loom_value_table_capacity(&module->values) - second_value);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, second_value).range_lo, 7);

  loom_pass_value_fact_owner_deinitialize(&owner);
}

TEST_F(PassValueFactsTest, ModuleScopeComputesAllFunctionsExplicitly) {
  loom_module_t* module =
      Parse(IREE_SV("test.func @first() {\n"
                    "  %value = test.constant 42 : i32\n"
                    "  test.yield\n"
                    "}\n"
                    "test.func @second() {\n"
                    "  %value = test.constant 7 : i32\n"
                    "  test.yield\n"
                    "}\n"));
  ASSERT_NE(module, nullptr);
  loom_value_id_t first_value = FirstConstantResult(Function(module, 0));
  loom_value_id_t second_value = FirstConstantResult(Function(module, 1));
  ASSERT_NE(first_value, LOOM_VALUE_ID_INVALID);
  ASSERT_NE(second_value, LOOM_VALUE_ID_INVALID);

  loom_pass_value_fact_owner_t owner = {};
  loom_pass_value_fact_owner_initialize(block_pool(), &owner);

  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module, loom_pass_value_fact_scope_module(), &facts));
  ASSERT_NE(facts, nullptr);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, first_value).range_lo, 42);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, second_value).range_lo, 7);

  loom_pass_value_fact_owner_deinitialize(&owner);
}

TEST_F(PassValueFactsTest, RegionScopeComputesRequestedProjection) {
  loom_module_t* module =
      Parse(IREE_SV("test.split_func @projected(%arg: i32) {\n"
                    "  %config = test.constant 7 : i32\n"
                    "  test.yield\n"
                    "} launch {\n"
                    "  %body = test.constant 42 : i32\n"
                    "  test.yield\n"
                    "}\n"));
  ASSERT_NE(module, nullptr);
  loom_func_like_t function = Function(module, 0);
  loom_region_t* body = loom_func_like_body(function);
  loom_region_t* config = loom_test_split_func_config(function.op);
  loom_value_id_t body_value = FirstConstantResult(body);
  loom_value_id_t config_value = FirstConstantResult(config);
  ASSERT_NE(body_value, LOOM_VALUE_ID_INVALID);
  ASSERT_NE(config_value, LOOM_VALUE_ID_INVALID);

  loom_pass_value_fact_owner_t owner = {};
  loom_pass_value_fact_owner_initialize(block_pool(), &owner);
  loom_pass_value_fact_lifecycle_counts_t counts = {};
  owner.lifecycle_counts = &counts;

  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module,
      loom_pass_value_fact_scope_region(function, config, function.op),
      &facts));
  ASSERT_NE(facts, nullptr);
  EXPECT_TRUE(loom_value_facts_is_unknown(
      loom_value_fact_table_lookup(facts, body_value)));
  EXPECT_EQ(loom_value_fact_table_lookup(facts, config_value).range_lo, 7);
  iree_host_size_t touched_count = facts->touched_count;

  loom_value_fact_table_t* reused_facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module,
      loom_pass_value_fact_scope_region(function, config, function.op),
      &reused_facts));
  EXPECT_EQ(reused_facts, facts);
  EXPECT_EQ(reused_facts->touched_count, touched_count);

  // Expanding another region can append module values without invalidating
  // this region's analysis. Its existing fact storage and scope stay reusable.
  const loom_value_facts_t* const config_entry =
      loom_value_fact_table_find_entry(facts, config_value);
  const iree_host_size_t initial_capacity =
      facts->page_count * LOOM_VALUE_FACT_SEGMENT_CAPACITY;
  loom_builder_t builder;
  loom_builder_initialize(module, &module->arena, loom_region_entry_block(body),
                          &builder);
  loom_builder_set_before(&builder, loom_region_entry_block(body)->last_op);
  loom_op_t* appended_constant = nullptr;
  while (module->values.count <= initial_capacity) {
    IREE_ASSERT_OK(loom_test_constant_build(
        &builder, loom_attr_i64(23), loom_type_scalar(LOOM_SCALAR_TYPE_I32),
        LOOM_LOCATION_UNKNOWN, &appended_constant));
  }
  const loom_value_id_t appended_value =
      loom_test_constant_result(appended_constant);
  ASSERT_GT(loom_value_table_capacity(&module->values), initial_capacity);
  loom_pass_value_fact_scope_t config_scope =
      loom_pass_value_fact_scope_region(function, config, function.op);
  // Storage reservations do not change an already-computed scope or its
  // borrows.
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire_range(
      &owner, module, config_scope,
      (loom_value_fact_range_t){
          .first_value_id = 0,
          .capacity = appended_value + 1,
      },
      &reused_facts));
  EXPECT_EQ(loom_value_fact_table_find_entry(reused_facts, config_value),
            config_entry);
  EXPECT_EQ(reused_facts->page_count * LOOM_VALUE_FACT_SEGMENT_CAPACITY,
            initial_capacity);
  EXPECT_EQ(counts.recomputation_count, 1u);
  EXPECT_EQ(counts.cache_hit_count, 2u);
  EXPECT_EQ(counts.scope_clear_count, 0u);
  EXPECT_EQ(counts.computed_value_count, touched_count);
  EXPECT_FALSE(loom_value_fact_table_has_entry(reused_facts, appended_value));

  loom_value_fact_table_t* body_facts = nullptr;
  loom_pass_value_fact_scope_t body_scope =
      loom_pass_value_fact_scope_function(function);
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(&owner, module, body_scope,
                                                    &body_facts));
  EXPECT_EQ(body_facts, facts);
  EXPECT_EQ(loom_value_fact_table_lookup(body_facts, body_value).range_lo, 42);
  EXPECT_EQ(loom_value_fact_table_lookup(body_facts, config_value).range_lo, 7);
  EXPECT_EQ(loom_value_fact_table_lookup(body_facts, appended_value).range_lo,
            23);
  EXPECT_GT(body_facts->page_count * LOOM_VALUE_FACT_SEGMENT_CAPACITY,
            initial_capacity);
  const iree_host_size_t body_touched_count = body_facts->touched_count;
  const loom_value_facts_t* const appended_entry =
      loom_value_fact_table_find_entry(body_facts, appended_value);

  // Preparing the small region again clears only populated entries and keeps
  // the enlarged storage; no facts from the expanded body can leak into it.
  IREE_ASSERT_OK(loom_pass_value_fact_owner_prepare(
      &owner, module,
      loom_pass_value_fact_scope_region(function, config, function.op),
      &reused_facts));
  EXPECT_EQ(loom_value_fact_table_find_entry(reused_facts, appended_value),
            appended_entry);
  EXPECT_EQ(reused_facts->touched_count, 0u);
  EXPECT_EQ(counts.scope_clear_count, 2u);
  EXPECT_EQ(counts.cleared_value_count, touched_count + body_touched_count);
  EXPECT_FALSE(loom_value_fact_table_has_entry(reused_facts, appended_value));
  EXPECT_FALSE(loom_value_fact_table_has_entry(reused_facts, config_value));

  // A later producer range grows through pooled segments without replacing
  // payloads retained for values in the current scope.
  const iree_host_size_t previous_capacity =
      reused_facts->page_count * LOOM_VALUE_FACT_SEGMENT_CAPACITY;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire_range(
      &owner, module, body_scope,
      (loom_value_fact_range_t){
          .first_value_id = 0,
          .capacity = 2 * previous_capacity,
      },
      &reused_facts));
  EXPECT_GE(reused_facts->page_count * LOOM_VALUE_FACT_SEGMENT_CAPACITY,
            2 * previous_capacity);
  EXPECT_EQ(loom_value_fact_table_find_entry(reused_facts, appended_value),
            appended_entry);
  EXPECT_EQ(loom_value_fact_table_lookup(reused_facts, appended_value).range_lo,
            23);

  loom_pass_value_fact_owner_deinitialize(&owner);
}

TEST_F(PassValueFactsTest, TargetScopeIncludesTargetFacts) {
  loom_module_t* module =
      Parse(IREE_SV("test.func @main() {\n"
                    "  %value = test.constant 42 : i32\n"
                    "  test.yield\n"
                    "}\n"));
  ASSERT_NE(module, nullptr);
  loom_func_like_t function = Function(module, 0);
  loom_value_id_t value = FirstConstantResult(function);
  ASSERT_NE(value, LOOM_VALUE_ID_INVALID);

  loom_target_facts_t first_target_facts;
  InitializeTestTargetFacts(IREE_SV("first"), &first_target_facts);
  loom_target_facts_t second_target_facts;
  InitializeTestTargetFacts(IREE_SV("second"), &second_target_facts);

  loom_pass_value_fact_owner_t owner = {};
  loom_pass_value_fact_owner_initialize(block_pool(), &owner);

  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module,
      loom_pass_value_fact_scope_function_for_target(function,
                                                     &first_target_facts),
      &facts));
  ASSERT_NE(facts, nullptr);
  EXPECT_EQ(facts->context.target_facts, &first_target_facts);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, value).range_lo, 42);

  loom_value_fact_table_t* retargeted_facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module,
      loom_pass_value_fact_scope_function_for_target(function,
                                                     &second_target_facts),
      &retargeted_facts));
  EXPECT_EQ(retargeted_facts, facts);
  EXPECT_EQ(retargeted_facts->context.target_facts, &second_target_facts);
  EXPECT_EQ(loom_value_fact_table_lookup(retargeted_facts, value).range_lo, 42);

  loom_pass_value_fact_owner_deinitialize(&owner);
}

TEST_F(PassValueFactsTest, InvalidateClearsActiveScopeWithoutLosingStorage) {
  loom_module_t* module =
      Parse(IREE_SV("test.func @main() {\n"
                    "  %value = test.constant 99 : i32\n"
                    "  test.yield\n"
                    "}\n"));
  ASSERT_NE(module, nullptr);
  loom_func_like_t function = Function(module, 0);
  loom_value_id_t value = FirstConstantResult(function);
  ASSERT_NE(value, LOOM_VALUE_ID_INVALID);

  loom_pass_value_fact_owner_t owner = {};
  loom_pass_value_fact_owner_initialize(block_pool(), &owner);

  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module, loom_pass_value_fact_scope_function(function), &facts));
  ASSERT_NE(facts, nullptr);
  const auto* entry = loom_value_fact_table_find_entry(&owner.table, value);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, value).range_lo, 99);

  loom_pass_value_fact_owner_invalidate(&owner);

  EXPECT_EQ(loom_pass_value_fact_owner_lookup(
                &owner, module, loom_pass_value_fact_scope_function(function)),
            nullptr);
  EXPECT_EQ(loom_value_fact_table_find_entry(&owner.table, value), entry);
  EXPECT_TRUE(loom_value_facts_is_unknown(
      loom_value_fact_table_lookup(&owner.table, value)));
  EXPECT_EQ(owner.table.touched_count, 0u);

  loom_pass_value_fact_owner_deinitialize(&owner);
}

TEST_F(PassValueFactsTest,
       LifecycleCountsDistinguishReuseAndRedundantInvalidation) {
  loom_module_t* module =
      Parse(IREE_SV("test.func @main() {\n"
                    "  %value = test.constant 99 : i32\n"
                    "  test.yield\n"
                    "}\n"));
  ASSERT_NE(module, nullptr);
  loom_func_like_t function = Function(module, 0);

  loom_pass_value_fact_owner_t owner = {};
  loom_pass_value_fact_owner_initialize(block_pool(), &owner);
  loom_pass_value_fact_lifecycle_counts_t counts = {};
  owner.lifecycle_counts = &counts;

  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module, loom_pass_value_fact_scope_function(function), &facts));
  ASSERT_NE(facts, nullptr);
  const iree_host_size_t populated_value_count = facts->touched_count;
  EXPECT_GT(populated_value_count, 0u);

  loom_value_fact_table_t* reused_facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module, loom_pass_value_fact_scope_function(function),
      &reused_facts));
  EXPECT_EQ(reused_facts, facts);
  EXPECT_EQ(counts.acquisition_count, 2u);
  EXPECT_EQ(counts.cache_hit_count, 1u);
  EXPECT_EQ(counts.recomputation_count, 1u);
  EXPECT_EQ(counts.computed_value_count, populated_value_count);

  loom_pass_value_fact_owner_invalidate(&owner);
  loom_pass_value_fact_owner_invalidate(&owner);
  EXPECT_EQ(counts.invalidation_count, 2u);
  EXPECT_EQ(counts.scope_clear_count, 1u);
  EXPECT_EQ(counts.cleared_value_count, populated_value_count);

  loom_value_fact_table_t* prepared_facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_prepare(
      &owner, module, loom_pass_value_fact_scope_function(function),
      &prepared_facts));
  EXPECT_EQ(prepared_facts, facts);
  EXPECT_EQ(counts.preparation_count, 1u);
  EXPECT_EQ(counts.scope_clear_count, 1u);

  owner.lifecycle_counts = nullptr;
  loom_pass_value_fact_owner_deinitialize(&owner);
}

TEST_F(PassValueFactsTest, SeededScopesPreserveInputsAndSeparateInvocations) {
  loom_module_t* module = AllocateModule();
  loom_builder_t builder;
  loom_builder_initialize(module, &module->arena, loom_module_block(module),
                          &builder);
  loom_string_id_t name;
  IREE_ASSERT_OK(loom_module_intern_string(module, IREE_SV("worker"), &name));
  loom_symbol_id_t symbol;
  IREE_ASSERT_OK(loom_module_add_symbol(module, name, &symbol));
  const loom_type_t type = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_op_t* definition = nullptr;
  IREE_ASSERT_OK(loom_test_func_build(&builder, 0, 0, 0, {0, symbol}, &type, 1,
                                      nullptr, 0, nullptr, 0, nullptr, 0,
                                      LOOM_LOCATION_UNKNOWN, &definition));
  const loom_func_like_t function = loom_func_like_cast(module, definition);
  loom_region_t* body = loom_func_like_body(function);
  body->flags |= LOOM_REGION_INSTANCE_FLAG_CFG;
  const loom_value_id_t argument =
      loom_block_arg_id(loom_region_entry_block(body), 0);
  loom_builder_enter_region(&builder, definition, body);
  loom_op_t* add = nullptr;
  IREE_ASSERT_OK(loom_test_addi_build(&builder, argument, argument, type,
                                      LOOM_LOCATION_UNKNOWN, &add));
  const loom_value_id_t result = loom_test_addi_result(add);
  loom_op_t* terminator = nullptr;
  IREE_ASSERT_OK(loom_test_yield_build(&builder, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &terminator));

  loom_value_fact_table_t first_inputs;
  loom_value_fact_table_t second_inputs;
  IREE_ASSERT_OK(
      loom_value_fact_table_initialize(&first_inputs, scratch_arena(), 0));
  IREE_ASSERT_OK(
      loom_value_fact_table_initialize(&second_inputs, scratch_arena(), 0));
  IREE_ASSERT_OK(loom_value_fact_table_define(&first_inputs, argument,
                                              loom_value_facts_exact_i64(7)));
  IREE_ASSERT_OK(loom_value_fact_table_define(&second_inputs, argument,
                                              loom_value_facts_exact_i64(11)));

  loom_pass_value_fact_owner_t owner;
  loom_pass_value_fact_owner_initialize(block_pool(), &owner);
  loom_pass_value_fact_lifecycle_counts_t counts = {};
  owner.lifecycle_counts = &counts;
  loom_pass_value_fact_scope_t scope =
      loom_pass_value_fact_scope_function(function);
  scope.seed_facts = {&first_inputs, &argument, 1};
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(
      loom_pass_value_fact_owner_acquire(&owner, module, scope, &facts));
  EXPECT_EQ(loom_value_fact_table_lookup(facts, result).range_lo, 14);
  IREE_ASSERT_OK(
      loom_pass_value_fact_owner_acquire(&owner, module, scope, &facts));
  EXPECT_EQ(counts.cache_hit_count, 1u);
  EXPECT_EQ(counts.recomputation_count, 1u);

  scope.kind = LOOM_PASS_VALUE_FACT_SCOPE_CONDITIONED_FUNCTION;
  IREE_ASSERT_OK(
      loom_pass_value_fact_owner_acquire(&owner, module, scope, &facts));
  EXPECT_EQ(loom_value_fact_table_lookup(facts, result).range_lo, 14);
  EXPECT_EQ(counts.scope_clear_count, 0u);

  auto ordinary_scope = scope;
  ordinary_scope.kind = LOOM_PASS_VALUE_FACT_SCOPE_FUNCTION;
  EXPECT_EQ(loom_pass_value_fact_owner_lookup(&owner, module, ordinary_scope),
            facts);
  EXPECT_EQ(owner.active_scope.kind,
            LOOM_PASS_VALUE_FACT_SCOPE_CONDITIONED_FUNCTION);
  scope.seed_facts = {&second_inputs, &argument, 1};
  EXPECT_EQ(loom_pass_value_fact_owner_lookup(&owner, module, scope), nullptr);
  IREE_ASSERT_OK(
      loom_pass_value_fact_owner_acquire(&owner, module, scope, &facts));
  EXPECT_EQ(loom_value_fact_table_lookup(facts, result).range_lo, 22);
  EXPECT_EQ(counts.scope_clear_count, 1u);

  loom_pass_value_fact_owner_invalidate(&owner);
  IREE_ASSERT_OK(loom_value_fact_table_define(&second_inputs, argument,
                                              loom_value_facts_exact_i64(17)));
  IREE_ASSERT_OK(
      loom_pass_value_fact_owner_acquire(&owner, module, scope, &facts));
  EXPECT_EQ(loom_value_fact_table_lookup(facts, result).range_lo, 34);

  scope = loom_pass_value_fact_scope_region(function, body, definition);
  scope.seed_facts = {&first_inputs, &argument, 1};
  IREE_ASSERT_OK(
      loom_pass_value_fact_owner_prepare(&owner, module, scope, &facts));
  EXPECT_EQ(loom_value_fact_table_lookup(facts, argument).range_lo, 7);
  EXPECT_FALSE(loom_value_fact_table_has_entry(facts, result));
  IREE_ASSERT_OK(loom_value_fact_table_compute_region(facts, module, function,
                                                      body, definition));
  EXPECT_EQ(loom_value_fact_table_lookup(facts, result).range_lo, 14);

  scope = loom_pass_value_fact_scope_function(function);
  IREE_ASSERT_OK(
      loom_pass_value_fact_owner_acquire(&owner, module, scope, &facts));
  EXPECT_FALSE(
      loom_value_facts_is_exact(loom_value_fact_table_lookup(facts, result)));
  loom_pass_value_fact_owner_deinitialize(&owner);
}

TEST_F(PassValueFactsTest, NativeDomainsPreserveSeededWideArguments) {
  loom_module_t* module = AllocateModule();
  loom_builder_t builder;
  loom_builder_initialize(module, &module->arena, loom_module_block(module),
                          &builder);
  loom_string_id_t name;
  IREE_ASSERT_OK(loom_module_intern_string(module, IREE_SV("worker"), &name));
  loom_symbol_id_t symbol;
  IREE_ASSERT_OK(loom_module_add_symbol(module, name, &symbol));
  const loom_type_t types[] = {loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
                               loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET)};
  loom_op_t* definition = nullptr;
  IREE_ASSERT_OK(loom_test_func_build(&builder, 0, 0, 0, {0, symbol}, types, 2,
                                      nullptr, 0, nullptr, 0, nullptr, 0,
                                      LOOM_LOCATION_UNKNOWN, &definition));
  const loom_func_like_t function = loom_func_like_cast(module, definition);
  loom_region_t* body = loom_func_like_body(function);
  loom_builder_enter_region(&builder, definition, body);
  loom_op_t* terminator = nullptr;
  IREE_ASSERT_OK(loom_test_yield_build(&builder, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &terminator));
  const loom_value_id_t arguments[] = {
      loom_block_arg_id(loom_region_entry_block(body), 0),
      loom_block_arg_id(loom_region_entry_block(body), 1)};
  const loom_value_facts_t wide_range =
      loom_value_facts_make(INT64_C(4294967296), INT64_C(4294967300), 4);
  loom_value_fact_table_t inputs;
  IREE_ASSERT_OK(loom_value_fact_table_initialize(&inputs, scratch_arena(), 0));
  for (loom_value_id_t argument : arguments) {
    IREE_ASSERT_OK(loom_value_fact_table_define(&inputs, argument, wide_range));
  }

  loom_target_facts_t target;
  InitializeTestTargetFacts(IREE_SV("native32"), &target);
  target.storage.snapshot.index_bitwidth = 32;
  target.storage.snapshot.offset_bitwidth = 32;
  loom_pass_value_fact_owner_t owner;
  loom_pass_value_fact_owner_initialize(block_pool(), &owner);
  loom_pass_value_fact_scope_t scope =
      loom_pass_value_fact_scope_function_for_target(function, &target);
  scope.seed_facts = {&inputs, arguments, IREE_ARRAYSIZE(arguments)};
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(
      loom_pass_value_fact_owner_acquire(&owner, module, scope, &facts));
  for (loom_value_id_t argument : arguments) {
    EXPECT_TRUE(loom_value_facts_equal(
        loom_value_fact_table_lookup(facts, argument), wide_range));
  }
  loom_pass_value_fact_owner_deinitialize(&owner);
}

}  // namespace
}  // namespace loom
