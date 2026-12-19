// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/rewrite/fact_propagation.h"

#include <cstdint>
#include <iterator>
#include <tuple>
#include <vector>

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/analysis/control_uniformity.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/cfg/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/test/ops.h"
#include "loom/pass/value_facts.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/facts.h"
#include "loom/target/types.h"
#include "loom/util/fact_cfg.h"

namespace loom {
namespace {

static const loom_target_fact_type_t kTestTargetFactType = {
    .name = IREE_SVL("test"),
    .storage_size = sizeof(loom_target_facts_t),
};

static void InitializeTestTargetFacts(loom_target_facts_t* out_facts) {
  *out_facts = {
      .fact_type = &kTestTargetFactType,
      .selector = 0,
      .explicit_fields = 0,
      .storage =
          {
              .snapshot = {.name = IREE_SVL("test")},
              .export_plan = {.name = IREE_SVL("test")},
              .config = {.name = IREE_SVL("test")},
              .bundle = {.name = IREE_SVL("test")},
          },
  };
  loom_target_bundle_storage_rebind(&out_facts->storage);
}

class FactPropagationTest : public ::testing::Test {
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
    vtables = loom_cfg_dialect_vtables(&vtable_count);
    IREE_ASSERT_OK(loom_context_register_dialect(
        &context_, LOOM_DIALECT_CFG, vtables, (uint16_t)vtable_count));
    vtables = loom_buffer_dialect_vtables(&vtable_count);
    IREE_ASSERT_OK(loom_context_register_dialect(
        &context_, LOOM_DIALECT_BUFFER, vtables, (uint16_t)vtable_count));
    vtables = loom_scf_dialect_vtables(&vtable_count);
    IREE_ASSERT_OK(loom_context_register_dialect(
        &context_, LOOM_DIALECT_SCF, vtables, (uint16_t)vtable_count));
    vtables = loom_index_dialect_vtables(&vtable_count);
    IREE_ASSERT_OK(loom_context_register_dialect(
        &context_, LOOM_DIALECT_INDEX, vtables, (uint16_t)vtable_count));
    vtables = loom_scalar_dialect_vtables(&vtable_count);
    IREE_ASSERT_OK(loom_context_register_dialect(
        &context_, LOOM_DIALECT_SCALAR, vtables, (uint16_t)vtable_count));
    IREE_ASSERT_OK(loom_context_finalize(&context_));
    IREE_ASSERT_OK(loom_module_allocate(&context_, IREE_SV("test"),
                                        &block_pool_, NULL,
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
    loom_op_t* func_op = NULL;
    IREE_ASSERT_OK(loom_test_func_build(&module_builder, 0, 0, 0, callee, NULL,
                                        0, NULL, 0, NULL, 0, NULL, 0,
                                        LOOM_LOCATION_UNKNOWN, &func_op));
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

TEST_F(FactPropagationTest,
       AttributeMutationRefreshesConstantFactsWithoutWorklist) {
  loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_op_t* constant_op = NULL;
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(1), i32,
                                          LOOM_LOCATION_UNKNOWN, &constant_op));
  loom_value_id_t result = loom_test_constant_result(constant_op);

  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t fact_owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &fact_owner);
  loom_value_fact_table_t* facts = NULL;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_prepare(
      &fact_owner, module_, loom_pass_value_fact_scope_function(function_),
      &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  IREE_ASSERT_OK(loom_rewriter_enable_analysis(&rewriter, function_, facts));

  int64_t value = 0;
  ASSERT_TRUE(loom_value_facts_as_exact_i64(
      loom_rewriter_value_facts(&rewriter, result), &value));
  EXPECT_EQ(value, 1);
  IREE_ASSERT_OK(loom_test_constant_rewrite_value(&rewriter, constant_op,
                                                  loom_attr_i64(7)));
  ASSERT_TRUE(loom_value_facts_as_exact_i64(
      loom_rewriter_value_facts(&rewriter, result), &value));
  EXPECT_EQ(value, 7);
  EXPECT_EQ(rewriter.worklist_chunk, nullptr);
  EXPECT_FALSE(constant_op->flags & LOOM_OP_FLAG_ON_WORKLIST);

  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&fact_owner);
  iree_arena_deinitialize(&arena);
}

TEST_F(FactPropagationTest, UserVisitOrderIsIndependentOfFactPublication) {
  const loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_op_t* first = nullptr;
  loom_op_t* second = nullptr;
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(7), i32,
                                          LOOM_LOCATION_UNKNOWN, &first));
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(7), i32,
                                          LOOM_LOCATION_UNKNOWN, &second));
  loom_op_t* nine = nullptr;
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(9), i32,
                                          LOOM_LOCATION_UNKNOWN, &nine));
  loom_op_t* producer = nullptr;
  IREE_ASSERT_OK(loom_test_addi_build(
      &builder_, loom_test_constant_result(first),
      loom_test_constant_result(first), i32, LOOM_LOCATION_UNKNOWN, &producer));
  loom_op_t* user = nullptr;
  IREE_ASSERT_OK(loom_test_addi_build(
      &builder_, loom_test_addi_result(producer),
      loom_test_constant_result(first), i32, LOOM_LOCATION_UNKNOWN, &user));

  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t fact_owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &fact_owner);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &fact_owner, module_, loom_pass_value_fact_scope_function(function_),
      &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  IREE_ASSERT_OK(loom_rewriter_enable_worklist(&rewriter));
  loom_rewriter_attach_value_facts(&rewriter, facts);

  const loom_value_facts_t before =
      loom_rewriter_value_facts(&rewriter, loom_test_addi_result(producer));
  EXPECT_EQ(before.range_lo, 14);
  IREE_ASSERT_OK(loom_rewriter_set_operand(&rewriter, producer, 0,
                                           loom_test_constant_result(second)));
  EXPECT_TRUE(loom_value_fact_table_facts_equal_for_type(
      module_, i32, facts, before, facts,
      loom_rewriter_value_facts(&rewriter, loom_test_addi_result(producer))));

  // Equal facts still schedule the user first on the default stack.
  IREE_ASSERT_OK(loom_rewriter_propagate_value_facts(&rewriter));
  EXPECT_EQ(loom_rewriter_pop(&rewriter), user);
  EXPECT_EQ(loom_rewriter_pop(&rewriter), producer);
  EXPECT_EQ(loom_rewriter_pop(&rewriter), nullptr);

  // An existing user and a newly built one both see the two publications.
  // The direct edit runs first, then the new definition, then the user
  // enrolled by transitive invalidation. Each user is visited just once.
  IREE_ASSERT_OK(loom_rewriter_add_fact_user_to_worklist(&rewriter, producer));
  rewriter.batched_creation_dialect = LOOM_DIALECT_SCALAR;
  loom_builder_set_block(&rewriter.builder, producer->parent_block);
  loom_op_t* created = nullptr;
  IREE_ASSERT_OK(loom_scalar_addi_build(
      &rewriter.builder, /*instance_flags=*/0, loom_test_addi_result(producer),
      loom_test_constant_result(first), i32, LOOM_LOCATION_UNKNOWN, &created));
  rewriter.batched_creation_dialect = LOOM_DIALECT_UNKNOWN;
  for (loom_op_t* replacement : {nine, second}) {
    rewriter.flags = 0;
    IREE_ASSERT_OK(loom_rewriter_replace_all_uses_with(
        &rewriter, loom_test_addi_lhs(producer),
        loom_test_constant_result(replacement)));
    rewriter.flags |= LOOM_REWRITER_FLAG_BATCH_TRANSITIVE_USERS;
    IREE_ASSERT_OK(loom_rewriter_propagate_value_facts(&rewriter));
    const loom_value_facts_t user_facts =
        loom_rewriter_value_facts(&rewriter, loom_test_addi_result(user));
    EXPECT_EQ(user_facts.range_lo, replacement == nine ? 23 : 21);
    const loom_value_facts_t created_facts =
        loom_rewriter_value_facts(&rewriter, loom_scalar_addi_result(created));
    EXPECT_EQ(created_facts.range_lo, user_facts.range_lo);
    EXPECT_EQ(loom_rewriter_pop(&rewriter), producer);
  }
  EXPECT_EQ(loom_rewriter_pop(&rewriter), created);
  EXPECT_EQ(loom_rewriter_pop(&rewriter), user);
  EXPECT_EQ(loom_rewriter_pop(&rewriter), nullptr);

  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&fact_owner);
  iree_arena_deinitialize(&arena);
}

TEST_F(FactPropagationTest, BatchedReplacementsPublishInDefinitionOrder) {
  const loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_op_t* one = nullptr;
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(1), i32,
                                          LOOM_LOCATION_UNKNOWN, &one));
  loom_op_t* inputs[8];
  loom_op_t* sums[IREE_ARRAYSIZE(inputs)];
  loom_value_id_t previous = loom_test_constant_result(one);
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(inputs); ++i) {
    IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(2), i32,
                                            LOOM_LOCATION_UNKNOWN, &inputs[i]));
    IREE_ASSERT_OK(loom_test_addi_build(&builder_, previous,
                                        loom_test_constant_result(inputs[i]),
                                        i32, LOOM_LOCATION_UNKNOWN, &sums[i]));
    previous = loom_test_addi_result(sums[i]);
  }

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

  for (iree_host_size_t i = IREE_ARRAYSIZE(inputs); i > 0; --i) {
    IREE_ASSERT_OK(loom_rewriter_replace_all_uses_with(
        &rewriter, loom_test_constant_result(inputs[i - 1]),
        loom_test_constant_result(one)));
  }
  std::vector<const loom_op_t*> evaluated;
  facts->context.refine_operands.user_data = &evaluated;
  facts->context.refine_operands.fn =
      [](void* data, const loom_value_fact_table_t*, const loom_op_t* op,
         loom_value_facts_t*) {
        static_cast<std::vector<const loom_op_t*>*>(data)->push_back(op);
        return loom_op_const_operands(op);
      };
  IREE_ASSERT_OK(loom_rewriter_publish_block_value_facts(
      &rewriter, loom_region_entry_block(loom_func_like_body(function_))));
  EXPECT_EQ(evaluated,
            std::vector<const loom_op_t*>(std::begin(sums), std::end(sums)));
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(sums); ++i) {
    int64_t value = 0;
    EXPECT_TRUE(loom_value_facts_as_exact_i64(
        loom_rewriter_value_facts(&rewriter, loom_test_addi_result(sums[i])),
        &value));
    EXPECT_EQ(value, static_cast<int64_t>(i + 2));
  }

  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&owner);
  iree_arena_deinitialize(&arena);
}

TEST_F(FactPropagationTest, OperandTupleMutationPublishesFinalStateOnce) {
  const loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_op_t* constants[4] = {};
  for (int64_t i = 0; i < 4; ++i) {
    IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(i + 1),
                                            i32, LOOM_LOCATION_UNKNOWN,
                                            &constants[i]));
  }
  loom_op_t* producer = nullptr;
  IREE_ASSERT_OK(loom_test_addi_build(&builder_,
                                      loom_test_constant_result(constants[0]),
                                      loom_test_constant_result(constants[1]),
                                      i32, LOOM_LOCATION_UNKNOWN, &producer));
  loom_op_t* user = nullptr;
  IREE_ASSERT_OK(loom_test_neg_build(&builder_, loom_test_addi_result(producer),
                                     i32, LOOM_LOCATION_UNKNOWN, &user));

  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t fact_owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &fact_owner);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &fact_owner, module_, loom_pass_value_fact_scope_function(function_),
      &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  IREE_ASSERT_OK(loom_rewriter_enable_worklist(&rewriter));
  loom_rewriter_attach_value_facts(&rewriter, facts);

  int64_t exact_value = 0;
  ASSERT_TRUE(loom_value_facts_as_exact_i64(
      loom_rewriter_value_facts(&rewriter, loom_test_addi_result(producer)),
      &exact_value));
  EXPECT_EQ(exact_value, 3);

  const loom_value_id_t replacement_operands[] = {
      loom_test_constant_result(constants[2]),
      loom_test_constant_result(constants[3]),
  };
  IREE_ASSERT_OK(
      loom_rewriter_set_operands(&rewriter, producer, replacement_operands));
  EXPECT_EQ(loom_test_addi_lhs(producer), replacement_operands[0]);
  EXPECT_EQ(loom_test_addi_rhs(producer), replacement_operands[1]);
  EXPECT_EQ(loom_module_value(module_, loom_test_constant_result(constants[0]))
                ->use_count,
            0u);
  EXPECT_EQ(loom_module_value(module_, loom_test_constant_result(constants[1]))
                ->use_count,
            0u);
  for (uint16_t i = 0; i < 2; ++i) {
    const loom_value_t* value =
        loom_module_value(module_, replacement_operands[i]);
    ASSERT_EQ(value->use_count, 1u);
    EXPECT_EQ(loom_use_user_op(loom_value_uses(value)[0]), producer);
    EXPECT_EQ(loom_use_operand_index(loom_value_uses(value)[0]), i);
  }
  ASSERT_TRUE(loom_value_facts_as_exact_i64(
      loom_rewriter_value_facts(&rewriter, loom_test_addi_result(producer)),
      &exact_value));
  EXPECT_EQ(exact_value, 7);

  bool saw_producer = false;
  bool saw_user = false;
  while (loom_op_t* op = loom_rewriter_pop(&rewriter)) {
    saw_producer |= op == producer;
    saw_user |= op == user;
  }
  EXPECT_TRUE(saw_producer);
  EXPECT_TRUE(saw_user);

  rewriter.flags = 0;
  IREE_ASSERT_OK(
      loom_rewriter_set_operands(&rewriter, producer, replacement_operands));
  EXPECT_EQ(rewriter.flags, 0u);
  EXPECT_EQ(loom_rewriter_pop(&rewriter), nullptr);

  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&fact_owner);
  iree_arena_deinitialize(&arena);
}

TEST_F(FactPropagationTest, CyclicFactsNarrowAfterSemanticUpdates) {
  loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_region_t* body = loom_func_like_body(function_);
  body->flags |= LOOM_REGION_INSTANCE_FLAG_CFG;
  loom_op_t* seed = nullptr;
  loom_op_t* increment = nullptr;
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(2), i32,
                                          LOOM_LOCATION_UNKNOWN, &seed));
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(0), i32,
                                          LOOM_LOCATION_UNKNOWN, &increment));
  loom_block_t* header = nullptr;
  IREE_ASSERT_OK(loom_region_append_block(module_, body, &header));
  loom_value_id_t carried = LOOM_VALUE_ID_INVALID;
  IREE_ASSERT_OK(
      loom_builder_define_block_arg(&builder_, header, i32, &carried));
  loom_value_id_t seed_value = loom_test_constant_result(seed);
  loom_op_t* entry_branch = nullptr;
  IREE_ASSERT_OK(loom_cfg_br_build(&builder_, header, &seed_value, 1,
                                   LOOM_LOCATION_UNKNOWN, &entry_branch));
  loom_builder_set_block(&builder_, header);
  loom_op_t* sum = nullptr;
  IREE_ASSERT_OK(loom_test_addi_build(&builder_, carried,
                                      loom_test_constant_result(increment), i32,
                                      LOOM_LOCATION_UNKNOWN, &sum));
  loom_value_id_t sum_value = loom_test_addi_result(sum);
  loom_op_t* backedge = nullptr;
  IREE_ASSERT_OK(loom_cfg_br_build(&builder_, header, &sum_value, 1,
                                   LOOM_LOCATION_UNKNOWN, &backedge));

  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &owner);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module_, loom_pass_value_fact_scope_function(function_), &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  IREE_ASSERT_OK(loom_rewriter_enable_worklist(&rewriter));
  loom_rewriter_attach_value_facts(&rewriter, facts);
  iree_host_size_t touched_count = facts->touched_count;
  EXPECT_TRUE(
      loom_value_facts_is_exact(loom_rewriter_value_facts(&rewriter, carried)));
  EXPECT_EQ(loom_rewriter_value_facts(&rewriter, carried).range_lo, 2);

  // Changing the recurrence first widens the loop, then restores its exact
  // fixed point. Old arithmetic feedback must not survive the second edit.
  for (int64_t delta : {1, 0, 1, 0}) {
    IREE_ASSERT_OK(loom_test_constant_rewrite_value(&rewriter, increment,
                                                    loom_attr_i64(delta)));
    while (loom_op_t* op = loom_rewriter_pop(&rewriter)) {
      bool folded = false;
      IREE_ASSERT_OK(loom_rewriter_try_fold(&rewriter, op, &folded));
      EXPECT_FALSE(folded);
    }
    loom_pass_value_fact_owner_t fresh_owner;
    loom_pass_value_fact_owner_initialize(&block_pool_, &fresh_owner);
    loom_value_fact_table_t* fresh = nullptr;
    IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
        &fresh_owner, module_, loom_pass_value_fact_scope_function(function_),
        &fresh));
    for (loom_value_id_t value : {carried, sum_value}) {
      EXPECT_TRUE(loom_value_fact_table_facts_equal_for_type(
          module_, i32, facts, loom_value_fact_table_lookup(facts, value),
          fresh, loom_value_fact_table_lookup(fresh, value)));
    }
    EXPECT_EQ(loom_value_facts_is_exact(
                  loom_rewriter_value_facts(&rewriter, carried)),
              delta == 0);
    EXPECT_EQ(facts->touched_count, touched_count);
    loom_pass_value_fact_owner_deinitialize(&fresh_owner);
  }
  // Structural snapshots belong to the fact owner and survive rewriter
  // detachment. Scope invalidation retires them before table storage resets.
  std::vector<const loom_cfg_graph_t*> graphs;
  loom_value_fact_cfg_graph_callback_t callback = {
      .user_data = &graphs,
      .fn =
          [](void* user_data, const loom_cfg_graph_t* graph) {
            static_cast<std::vector<const loom_cfg_graph_t*>*>(user_data)
                ->push_back(graph);
            return iree_ok_status();
          },
  };
  // Non-CFG region context must not be exposed as a structural snapshot.
  IREE_ASSERT_OK(loom_value_fact_table_set_region_temporal_scope(
      facts, module_->body, nullptr, loom_value_facts_unknown(),
      /*may_repeat=*/false));
  IREE_ASSERT_OK(loom_rewriter_refresh_cfg_facts(&rewriter, body));
  IREE_ASSERT_OK(loom_rewriter_refresh_cfg_facts(&rewriter, body));
  EXPECT_NE(loom_value_fact_table_lookup_cfg_graph(facts, body), nullptr);
  IREE_ASSERT_OK(loom_value_fact_table_enumerate_cfg_graphs(facts, callback));
  EXPECT_THAT(graphs, ::testing::ElementsAre(
                          loom_value_fact_table_lookup_cfg_graph(facts, body)));
  loom_value_fact_cfg_graph_callback_t failing_callback = {
      .fn =
          [](void*, const loom_cfg_graph_t*) {
            return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED);
          },
  };
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_value_fact_table_enumerate_cfg_graphs(facts, failing_callback));
  IREE_ASSERT_OK(loom_rewriter_enable_analysis(&rewriter, function_, facts));
  IREE_ASSERT_OK(loom_rewriter_refresh_cfg_facts(&rewriter, body));
  loom_rewriter_deinitialize(&rewriter);
  EXPECT_NE(loom_value_fact_table_lookup_cfg_graph(facts, body), nullptr);
  graphs.clear();
  IREE_ASSERT_OK(loom_value_fact_table_enumerate_cfg_graphs(facts, callback));
  EXPECT_THAT(graphs, ::testing::ElementsAre(
                          loom_value_fact_table_lookup_cfg_graph(facts, body)));
  loom_pass_value_fact_owner_invalidate(&owner);
  EXPECT_EQ(loom_value_fact_table_lookup_cfg_graph(facts, body), nullptr);
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module_, loom_pass_value_fact_scope_function(function_), &facts));
  ASSERT_NE(loom_value_fact_table_lookup_cfg_graph(facts, body), nullptr);
  loom_module_t* second_module = nullptr;
  IREE_ASSERT_OK(loom_module_allocate(&context_, IREE_SV("second"),
                                      &block_pool_, nullptr,
                                      iree_allocator_system(), &second_module));
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, second_module, loom_pass_value_fact_scope_module(), &facts));
  EXPECT_EQ(loom_value_fact_table_lookup_cfg_graph(facts, body), nullptr);
  loom_pass_value_fact_owner_deinitialize(&owner);
  loom_module_free(second_module);
  iree_arena_deinitialize(&arena);
}

TEST_F(FactPropagationTest, CyclicFeedbackPrecisionSurvivesSemanticUpdates) {
  const loom_type_t type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  loom_region_t* body = loom_func_like_body(function_);
  body->flags |= LOOM_REGION_INSTANCE_FLAG_CFG;
  loom_op_t* seed = nullptr;
  loom_op_t* mask = nullptr;
  IREE_ASSERT_OK(loom_index_constant_build(&builder_, loom_attr_i64(0), type,
                                           LOOM_LOCATION_UNKNOWN, &seed));
  IREE_ASSERT_OK(loom_index_constant_build(&builder_, loom_attr_i64(5760), type,
                                           LOOM_LOCATION_UNKNOWN, &mask));
  loom_block_t* header = nullptr;
  IREE_ASSERT_OK(loom_region_append_block(module_, body, &header));
  loom_value_id_t carried = LOOM_VALUE_ID_INVALID;
  IREE_ASSERT_OK(
      loom_builder_define_block_arg(&builder_, header, type, &carried));
  const loom_value_id_t seed_value = loom_index_constant_result(seed);
  loom_op_t* branch = nullptr;
  IREE_ASSERT_OK(loom_cfg_br_build(&builder_, header, &seed_value, 1,
                                   LOOM_LOCATION_UNKNOWN, &branch));
  loom_builder_set_block(&builder_, header);
  loom_op_t* xor_op = nullptr;
  IREE_ASSERT_OK(loom_index_xori_build(&builder_, carried,
                                       loom_index_constant_result(mask),
                                       LOOM_LOCATION_UNKNOWN, &xor_op));
  const loom_value_id_t next = loom_index_xori_result(xor_op);
  IREE_ASSERT_OK(loom_cfg_br_build(&builder_, header, &next, 1,
                                   LOOM_LOCATION_UNKNOWN, &branch));

  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &owner);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module_, loom_pass_value_fact_scope_function(function_), &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  IREE_ASSERT_OK(loom_rewriter_enable_worklist(&rewriter));
  loom_rewriter_attach_value_facts(&rewriter, facts);

  auto check = [&](int64_t expected_upper, int64_t expected_divisor) {
    while (loom_op_t* op = loom_rewriter_pop(&rewriter)) {
      bool folded = false;
      IREE_ASSERT_OK(loom_rewriter_try_fold(&rewriter, op, &folded));
      EXPECT_FALSE(folded);
    }
    loom_pass_value_fact_owner_t fresh_owner;
    loom_pass_value_fact_owner_initialize(&block_pool_, &fresh_owner);
    loom_value_fact_table_t* fresh = nullptr;
    IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
        &fresh_owner, module_, loom_pass_value_fact_scope_function(function_),
        &fresh));
    for (loom_value_id_t value : {carried, next}) {
      SCOPED_TRACE(value);
      const loom_value_facts_t actual =
          loom_rewriter_value_facts(&rewriter, value);
      EXPECT_EQ(actual.range_lo, 0);
      EXPECT_EQ(actual.range_hi, expected_upper);
      EXPECT_EQ(actual.known_divisor, expected_divisor);
      EXPECT_TRUE(loom_value_fact_table_facts_equal_for_type(
          module_, type, facts, actual, fresh,
          loom_value_fact_table_lookup(fresh, value)));
    }
    loom_pass_value_fact_owner_deinitialize(&fresh_owner);
  };

  check(8064, 128);
  for (int64_t mask_value : {3840, 5760}) {
    IREE_ASSERT_OK(
        loom_rewriter_set_attr(&rewriter, mask, 0, loom_attr_i64(mask_value)));
    check(mask_value == 3840 ? 3840 : 8064, mask_value == 3840 ? 256 : 128);
  }

  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&owner);
  iree_arena_deinitialize(&arena);
}

TEST_F(FactPropagationTest, InductionFactsTrackSemanticAndTopologyEdits) {
  const auto type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  const auto offset_type = loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET);
  auto* region = loom_func_like_body(function_);
  region->flags |= LOOM_REGION_INSTANCE_FLAG_CFG;
  loom_op_t* initial = nullptr;
  loom_op_t* upper = nullptr;
  loom_op_t* step = nullptr;
  IREE_ASSERT_OK(loom_index_constant_build(&builder_, loom_attr_i64(0), type,
                                           LOOM_LOCATION_UNKNOWN, &initial));
  IREE_ASSERT_OK(loom_index_constant_build(&builder_, loom_attr_i64(4), type,
                                           LOOM_LOCATION_UNKNOWN, &upper));
  IREE_ASSERT_OK(loom_index_constant_build(&builder_, loom_attr_i64(1), type,
                                           LOOM_LOCATION_UNKNOWN, &step));
  loom_op_t* cursor_initial = nullptr;
  loom_op_t* first_increment = nullptr;
  loom_op_t* second_increment = nullptr;
  IREE_ASSERT_OK(loom_index_constant_build(&builder_, loom_attr_i64(0),
                                           offset_type, LOOM_LOCATION_UNKNOWN,
                                           &cursor_initial));
  IREE_ASSERT_OK(loom_index_constant_build(&builder_, loom_attr_i64(64),
                                           offset_type, LOOM_LOCATION_UNKNOWN,
                                           &first_increment));
  IREE_ASSERT_OK(loom_index_constant_build(&builder_, loom_attr_i64(64),
                                           offset_type, LOOM_LOCATION_UNKNOWN,
                                           &second_increment));
  loom_block_t* header = nullptr;
  loom_block_t* body = nullptr;
  loom_block_t* exit = nullptr;
  IREE_ASSERT_OK(loom_region_append_block(module_, region, &header));
  IREE_ASSERT_OK(loom_region_append_block(module_, region, &body));
  IREE_ASSERT_OK(loom_region_append_block(module_, region, &exit));
  loom_value_id_t counter = LOOM_VALUE_ID_INVALID;
  IREE_ASSERT_OK(
      loom_builder_define_block_arg(&builder_, header, type, &counter));
  loom_value_id_t cursor = LOOM_VALUE_ID_INVALID;
  IREE_ASSERT_OK(
      loom_builder_define_block_arg(&builder_, header, offset_type, &cursor));
  loom_value_id_t initial_values[] = {
      loom_index_constant_result(initial),
      loom_index_constant_result(cursor_initial),
  };
  loom_op_t* entry = nullptr;
  IREE_ASSERT_OK(loom_cfg_br_build(&builder_, header, initial_values, 2,
                                   LOOM_LOCATION_UNKNOWN, &entry));
  loom_builder_set_block(&builder_, header);
  loom_op_t* compare = nullptr;
  loom_op_t* guard = nullptr;
  IREE_ASSERT_OK(loom_index_cmp_build(
      &builder_, LOOM_INDEX_CMP_PREDICATE_SLT, counter,
      loom_index_constant_result(upper), LOOM_LOCATION_UNKNOWN, &compare));
  IREE_ASSERT_OK(loom_cfg_cond_br_build(&builder_,
                                        loom_index_cmp_result(compare), body,
                                        exit, LOOM_LOCATION_UNKNOWN, &guard));
  loom_builder_set_block(&builder_, body);
  loom_op_t* add = nullptr;
  IREE_ASSERT_OK(loom_index_add_build(&builder_, counter,
                                      loom_index_constant_result(step), type,
                                      LOOM_LOCATION_UNKNOWN, &add));
  auto next = loom_index_add_result(add);
  loom_op_t* first_add = nullptr;
  loom_op_t* second_add = nullptr;
  IREE_ASSERT_OK(loom_index_add_build(
      &builder_, cursor, loom_index_constant_result(first_increment),
      offset_type, LOOM_LOCATION_UNKNOWN, &first_add));
  const auto cursor_middle = loom_index_add_result(first_add);
  IREE_ASSERT_OK(loom_index_add_build(
      &builder_, cursor_middle, loom_index_constant_result(second_increment),
      offset_type, LOOM_LOCATION_UNKNOWN, &second_add));
  const auto cursor_next = loom_index_add_result(second_add);
  loom_value_id_t next_values[] = {next, cursor_next};
  loom_op_t* backedge = nullptr;
  IREE_ASSERT_OK(loom_cfg_br_build(&builder_, header, next_values, 2,
                                   LOOM_LOCATION_UNKNOWN, &backedge));
  loom_builder_set_block(&builder_, exit);
  loom_op_t* return_op = nullptr;
  IREE_ASSERT_OK(loom_test_yield_build(&builder_, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &return_op));

  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &owner);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module_, loom_pass_value_fact_scope_function(function_), &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  IREE_ASSERT_OK(loom_rewriter_enable_worklist(&rewriter));
  loom_rewriter_attach_value_facts(&rewriter, facts);
  int check_index = 0;
  auto check = [&](int64_t expected_lo, int64_t expected_hi) {
    SCOPED_TRACE(check_index++);
    while (auto* op = loom_rewriter_pop(&rewriter)) {
      bool folded = false;
      IREE_ASSERT_OK(loom_rewriter_try_fold(&rewriter, op, &folded));
    }
    loom_pass_value_fact_owner_t fresh_owner;
    loom_pass_value_fact_owner_initialize(&block_pool_, &fresh_owner);
    loom_value_fact_table_t* fresh = nullptr;
    IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
        &fresh_owner, module_, loom_pass_value_fact_scope_function(function_),
        &fresh));
    for (auto value : {counter, next, cursor, cursor_middle, cursor_next,
                       loom_index_cmp_result(compare)}) {
      SCOPED_TRACE(value);
      const auto value_type = loom_module_value_type(module_, value);
      EXPECT_TRUE(loom_value_fact_table_facts_equal_for_type(
          module_, value_type, facts,
          loom_value_fact_table_lookup(facts, value), fresh,
          loom_value_fact_table_lookup(fresh, value)));
    }
    const auto actual = loom_value_fact_table_lookup(facts, counter);
    EXPECT_EQ(actual.range_lo, expected_lo);
    EXPECT_EQ(actual.range_hi, expected_hi);
    const auto* retained =
        loom_value_fact_table_lookup_cfg_region(facts, region);
    const auto* rebuilt =
        loom_value_fact_table_lookup_cfg_region(fresh, region);
    EXPECT_EQ(retained->loops.loop_count, rebuilt->loops.loop_count);
    for (size_t i = 0; i < retained->loops.loop_count; ++i) {
      const auto old_proof = loom_value_fact_induction_facts(
          facts, module_, &retained->inductions[i]);
      const auto new_proof = loom_value_fact_induction_facts(
          fresh, module_, &rebuilt->inductions[i]);
      EXPECT_EQ(old_proof.trip_count_kind, new_proof.trip_count_kind);
      EXPECT_EQ(old_proof.trip_count, new_proof.trip_count);
    }
    loom_pass_value_fact_owner_deinitialize(&fresh_owner);
  };
  check(0, 4);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, cursor).range_hi, 512);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, cursor_middle).range_lo, 64);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, cursor_middle).range_hi, 576);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, cursor_next).range_lo, 128);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, cursor_next).range_hi, 640);

  // The branch payload is unchanged: edits inside the two-add chain must
  // replace its retained equation, including cached literal semantics.
  for (int64_t increment : {96, 64}) {
    IREE_ASSERT_OK(loom_index_constant_rewrite_value(&rewriter, first_increment,
                                                     loom_attr_i64(increment)));
    check(0, 4);
    EXPECT_EQ(loom_value_fact_table_lookup(facts, cursor).range_hi,
              4 * (increment + 64));
  }
  IREE_ASSERT_OK(loom_rewriter_set_operand(
      &rewriter, first_add, 1, loom_index_constant_result(second_increment)));
  check(0, 4);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, cursor).range_hi, 512);
  IREE_ASSERT_OK(loom_index_constant_rewrite_value(&rewriter, second_increment,
                                                   loom_attr_i64(96)));
  check(0, 4);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, cursor).range_hi, 768);
  IREE_ASSERT_OK(loom_rewriter_set_operand(&rewriter, first_add, 1, cursor));
  check(0, 4);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, cursor).range_lo, 0);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, cursor).range_hi, INT64_MAX);
  IREE_ASSERT_OK(loom_rewriter_set_operand(
      &rewriter, first_add, 1, loom_index_constant_result(first_increment)));
  check(0, 4);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, cursor).range_hi, 640);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, cursor_middle).range_lo, 64);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, cursor_middle).range_hi, 704);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, cursor_next).range_lo, 160);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, cursor_next).range_hi, 800);
  IREE_ASSERT_OK(loom_index_constant_rewrite_value(&rewriter, second_increment,
                                                   loom_attr_i64(64)));
  check(0, 4);
  EXPECT_EQ(loom_value_fact_table_lookup(facts, cursor).range_hi, 512);

  for (int64_t bound : {5, 4}) {
    IREE_ASSERT_OK(loom_index_constant_rewrite_value(&rewriter, upper,
                                                     loom_attr_i64(bound)));
    check(0, bound);
    EXPECT_EQ(loom_value_fact_table_lookup(facts, cursor).range_hi,
              128 * bound);
  }
  for (int64_t value : {3, 1, 2, 1}) {
    IREE_ASSERT_OK(loom_index_constant_rewrite_value(&rewriter, step,
                                                     loom_attr_i64(value)));
    check(0, value == 3 ? 6 : 4);
    EXPECT_EQ(loom_value_fact_table_lookup(facts, cursor).range_hi,
              128 * ((4 + value - 1) / value));
  }
  IREE_ASSERT_OK(
      loom_index_constant_rewrite_value(&rewriter, initial, loom_attr_i64(-2)));
  check(-2, 4);
  IREE_ASSERT_OK(loom_index_cmp_rewrite_predicate(
      &rewriter, compare, loom_attr_enum(LOOM_INDEX_CMP_PREDICATE_SLE)));
  check(-2, 5);
  IREE_ASSERT_OK(loom_index_cmp_rewrite_predicate(
      &rewriter, compare, loom_attr_enum(LOOM_INDEX_CMP_PREDICATE_NE)));
  check(INT64_MIN, INT64_MAX);
  IREE_ASSERT_OK(loom_index_cmp_rewrite_predicate(
      &rewriter, compare, loom_attr_enum(LOOM_INDEX_CMP_PREDICATE_SLT)));
  check(-2, 4);
  IREE_ASSERT_OK(loom_rewriter_set_operand(&rewriter, backedge, 0, counter));
  check(-2, -2);
  IREE_ASSERT_OK(loom_rewriter_set_operand(&rewriter, backedge, 0, next));
  check(-2, 4);
  IREE_ASSERT_OK(loom_rewriter_refresh_cfg_facts(&rewriter, region));
  check(-2, 4);
  loom_op_successors(guard)[0] = exit;
  loom_op_successors(guard)[1] = body;
  IREE_ASSERT_OK(loom_rewriter_refresh_cfg_facts(&rewriter, region));
  // Reversing the successors makes the initially true comparison exit before
  // any backedge. The refreshed equation retains only the initial value.
  check(-2, -2);
  loom_op_successors(guard)[0] = body;
  loom_op_successors(guard)[1] = exit;
  IREE_ASSERT_OK(loom_rewriter_refresh_cfg_facts(&rewriter, region));
  check(-2, 4);
  loom_builder_set_before(&rewriter.builder, guard);
  loom_op_t* false_condition = nullptr;
  IREE_ASSERT_OK(loom_test_constant_build(&rewriter.builder, loom_attr_i64(0),
                                          loom_type_scalar(LOOM_SCALAR_TYPE_I1),
                                          LOOM_LOCATION_UNKNOWN,
                                          &false_condition));
  IREE_ASSERT_OK(loom_rewriter_set_operand(
      &rewriter, guard, 0, loom_test_constant_result(false_condition)));
  check(-2, -2);
  IREE_ASSERT_OK(loom_rewriter_set_operand(&rewriter, guard, 0,
                                           loom_index_cmp_result(compare)));
  check(-2, 4);
  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&owner);
  iree_arena_deinitialize(&arena);
}

TEST_F(FactPropagationTest, SelectorEditsRefreshNonlocalAndCyclicControlFacts) {
  const loom_type_t i1 = loom_type_scalar(LOOM_SCALAR_TYPE_I1);
  const loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_region_t* region = loom_func_like_body(function_);
  region->flags |= LOOM_REGION_INSTANCE_FLAG_CFG;
  loom_op_t* uniform = nullptr;
  loom_op_t* unknown = nullptr;
  loom_op_t* lhs = nullptr;
  loom_op_t* rhs = nullptr;
  loom_op_t* step = nullptr;
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(1), i1,
                                          LOOM_LOCATION_UNKNOWN, &uniform));
  const loom_value_id_t uniform_id = loom_test_constant_result(uniform);
  IREE_ASSERT_OK(loom_test_attrs_build(&builder_, 0, uniform_id, {}, i1,
                                       LOOM_LOCATION_UNKNOWN, &unknown));
  const loom_value_id_t unknown_id = loom_test_attrs_result(unknown);
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(10), i32,
                                          LOOM_LOCATION_UNKNOWN, &lhs));
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(20), i32,
                                          LOOM_LOCATION_UNKNOWN, &rhs));
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(1), i32,
                                          LOOM_LOCATION_UNKNOWN, &step));
  loom_block_t* left = nullptr;
  loom_block_t* left_more = nullptr;
  loom_block_t* right = nullptr;
  loom_block_t* header = nullptr;
  loom_block_t* body = nullptr;
  loom_block_t* exit = nullptr;
  for (loom_block_t** block :
       {&left, &left_more, &right, &header, &body, &exit}) {
    IREE_ASSERT_OK(loom_region_append_block(module_, region, block));
  }
  loom_value_id_t carried = LOOM_VALUE_ID_INVALID;
  IREE_ASSERT_OK(
      loom_builder_define_block_arg(&builder_, header, i32, &carried));
  loom_op_t* entry_selector = nullptr;
  IREE_ASSERT_OK(loom_cfg_cond_br_build(&builder_, uniform_id, left, right,
                                        LOOM_LOCATION_UNKNOWN,
                                        &entry_selector));
  loom_op_t* branch = nullptr;
  loom_builder_set_block(&builder_, left);
  IREE_ASSERT_OK(loom_cfg_br_build(&builder_, left_more, nullptr, 0,
                                   LOOM_LOCATION_UNKNOWN, &branch));
  const loom_value_id_t lhs_id = loom_test_constant_result(lhs);
  loom_builder_set_block(&builder_, left_more);
  IREE_ASSERT_OK(loom_cfg_br_build(&builder_, header, &lhs_id, 1,
                                   LOOM_LOCATION_UNKNOWN, &branch));
  const loom_value_id_t rhs_id = loom_test_constant_result(rhs);
  loom_builder_set_block(&builder_, right);
  IREE_ASSERT_OK(loom_cfg_br_build(&builder_, header, &rhs_id, 1,
                                   LOOM_LOCATION_UNKNOWN, &branch));
  loom_builder_set_block(&builder_, header);
  loom_op_t* loop_selector = nullptr;
  IREE_ASSERT_OK(loom_cfg_cond_br_build(&builder_, uniform_id, body, exit,
                                        LOOM_LOCATION_UNKNOWN, &loop_selector));
  loom_builder_set_block(&builder_, body);
  loom_op_t* increment = nullptr;
  IREE_ASSERT_OK(loom_test_addi_build(&builder_, carried,
                                      loom_test_constant_result(step), i32,
                                      LOOM_LOCATION_UNKNOWN, &increment));
  const loom_value_id_t next = loom_test_addi_result(increment);
  IREE_ASSERT_OK(loom_cfg_br_build(&builder_, header, &next, 1,
                                   LOOM_LOCATION_UNKNOWN, &branch));
  loom_builder_set_block(&builder_, exit);
  loom_op_t* use = nullptr;
  IREE_ASSERT_OK(
      loom_test_use_build(&builder_, &carried, 1, LOOM_LOCATION_UNKNOWN, &use));
  IREE_ASSERT_OK(loom_test_yield_build(&builder_, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &branch));

  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &owner);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module_, loom_pass_value_fact_scope_function(function_), &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  IREE_ASSERT_OK(loom_rewriter_enable_worklist(&rewriter));
  loom_rewriter_attach_value_facts(&rewriter, facts);

  auto check_fresh = [&](bool expected_uniform) {
    while (loom_op_t* op = loom_rewriter_pop(&rewriter)) {
      bool folded = false;
      IREE_ASSERT_OK(loom_rewriter_try_fold(&rewriter, op, &folded));
      EXPECT_FALSE(folded);
    }
    loom_pass_value_fact_owner_t fresh_owner;
    loom_pass_value_fact_owner_initialize(&block_pool_, &fresh_owner);
    loom_value_fact_table_t* fresh = nullptr;
    IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
        &fresh_owner, module_, loom_pass_value_fact_scope_function(function_),
        &fresh));
    for (loom_value_id_t value : {carried, next}) {
      EXPECT_TRUE(loom_value_fact_table_facts_equal_for_type(
          module_, i32, facts, loom_value_fact_table_lookup(facts, value),
          fresh, loom_value_fact_table_lookup(fresh, value)));
      EXPECT_EQ(loom_value_facts_is_cluster_uniform(
                    loom_value_fact_table_lookup(facts, value)),
                expected_uniform);
    }
    loom_pass_value_fact_owner_deinitialize(&fresh_owner);
  };
  for (loom_op_t* selector : {entry_selector, loop_selector}) {
    for (loom_value_id_t condition :
         {unknown_id, uniform_id, unknown_id, uniform_id}) {
      IREE_ASSERT_OK(
          loom_rewriter_set_operand(&rewriter, selector, 0, condition));
      check_fresh(condition == uniform_id);
      loom_control_uniformity_info_t info;
      loom_control_uniformity_info_initialize(module_, facts, &arena, &info);
      loom_control_uniformity_failure_t failure;
      const loom_op_t* governed =
          selector == entry_selector ? left_more->last_op : increment;
      EXPECT_EQ(
          loom_control_uniformity_prove_enclosing(
              &info, governed, LOOM_VALUE_FACT_UNIFORM_SCOPE_CLUSTER, &failure),
          condition == uniform_id);
      if (condition == unknown_id) {
        EXPECT_EQ(failure.control_value, unknown_id);
      }
    }
  }
  // A remote topology edit changes which selector governs the incoming values
  // without changing the loop's immediate predecessor edges or reachability.
  loom_block_t* gate = nullptr;
  IREE_ASSERT_OK(loom_region_append_block(module_, region, &gate));
  loom_builder_set_block(&builder_, gate);
  IREE_ASSERT_OK(loom_cfg_cond_br_build(&builder_, uniform_id, left, right,
                                        LOOM_LOCATION_UNKNOWN, &branch));
  IREE_ASSERT_OK(
      loom_rewriter_set_operand(&rewriter, entry_selector, 0, unknown_id));
  for (bool use_gate : {true, false, true, false}) {
    loom_op_successors(entry_selector)[0] = use_gate ? gate : left;
    loom_op_successors(entry_selector)[1] = use_gate ? gate : right;
    IREE_ASSERT_OK(loom_rewriter_refresh_cfg_facts(&rewriter, region));
    check_fresh(use_gate);
  }
  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&owner);
  iree_arena_deinitialize(&arena);
}

class TemporalFactsRewriteTest : public FactPropagationTest,
                                 public ::testing::WithParamInterface<bool> {};

TEST_P(TemporalFactsRewriteTest, TracksSelectorsAndMovedObservers) {
  // Shared storage has uniform identity only within its workgroup. Divergent
  // cycle observations can lose that proof even when the byte count is fixed.
  const bool has_carried_argument = GetParam();
  const loom_type_t i1 = loom_type_scalar(LOOM_SCALAR_TYPE_I1);
  const loom_type_t offset = loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET);
  const loom_type_t buffer = loom_type_buffer();
  loom_region_t* region = loom_func_like_body(function_);
  region->flags |= LOOM_REGION_INSTANCE_FLAG_CFG;
  loom_op_t* uniform = nullptr;
  loom_op_t* unknown = nullptr;
  loom_op_t* length = nullptr;
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(1), i1,
                                          LOOM_LOCATION_UNKNOWN, &uniform));
  const loom_value_id_t uniform_id = loom_test_constant_result(uniform);
  IREE_ASSERT_OK(loom_test_attrs_build(&builder_, 0, uniform_id, {}, i1,
                                       LOOM_LOCATION_UNKNOWN, &unknown));
  const loom_value_id_t unknown_id = loom_test_attrs_result(unknown);
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(16), offset,
                                          LOOM_LOCATION_UNKNOWN, &length));
  const loom_value_id_t length_id = loom_test_constant_result(length);
  loom_block_t* header = nullptr;
  loom_block_t* body = nullptr;
  loom_block_t* exit = nullptr;
  for (loom_block_t** block : {&header, &body, &exit}) {
    IREE_ASSERT_OK(loom_region_append_block(module_, region, block));
  }
  loom_value_id_t carried = LOOM_VALUE_ID_INVALID;
  if (has_carried_argument) {
    IREE_ASSERT_OK(
        loom_builder_define_block_arg(&builder_, header, offset, &carried));
  }
  const iree_host_size_t payload_count = has_carried_argument ? 1 : 0;
  loom_op_t* entry_branch = nullptr;
  IREE_ASSERT_OK(loom_cfg_br_build(&builder_, header, &length_id, payload_count,
                                   LOOM_LOCATION_UNKNOWN, &entry_branch));
  loom_builder_set_block(&builder_, header);
  loom_op_t* allocation = nullptr;
  IREE_ASSERT_OK(loom_buffer_alloca_build(
      &builder_, /*build_flags=*/0, LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP,
      LOOM_VALUE_ID_INVALID, 16, length_id, buffer, LOOM_LOCATION_UNKNOWN,
      &allocation));
  const loom_value_id_t allocation_id = loom_buffer_alloca_result(allocation);
  loom_op_t* use = nullptr;
  IREE_ASSERT_OK(loom_test_use_build(&builder_, &allocation_id, 1,
                                     LOOM_LOCATION_UNKNOWN, &use));
  loom_op_t* allocation_use = use;
  loom_op_t* nested_owner = nullptr;
  IREE_ASSERT_OK(loom_test_block_args_build(
      &builder_, nullptr, 0, LOOM_LOCATION_UNKNOWN, &nested_owner));
  loom_op_t* selector = nullptr;
  IREE_ASSERT_OK(loom_cfg_cond_br_build(&builder_, uniform_id, body, exit,
                                        LOOM_LOCATION_UNKNOWN, &selector));
  const loom_builder_ip_t saved = loom_builder_enter_region(
      &builder_, nested_owner, loom_test_block_args_body(nested_owner));
  loom_op_t* nested_allocation = nullptr;
  IREE_ASSERT_OK(loom_buffer_alloca_build(
      &builder_, /*build_flags=*/0, LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP,
      LOOM_VALUE_ID_INVALID, 16, length_id, buffer, LOOM_LOCATION_UNKNOWN,
      &nested_allocation));
  const loom_value_id_t nested_id =
      loom_buffer_alloca_result(nested_allocation);
  IREE_ASSERT_OK(loom_test_use_build(&builder_, &nested_id, 1,
                                     LOOM_LOCATION_UNKNOWN, &use));
  loom_op_t* nested_use = use;
  loom_op_t* terminator = nullptr;
  IREE_ASSERT_OK(loom_test_yield_build(&builder_, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &terminator));
  loom_builder_restore(&builder_, saved);
  loom_builder_set_block(&builder_, body);
  IREE_ASSERT_OK(loom_cfg_br_build(&builder_, header, &carried, payload_count,
                                   LOOM_LOCATION_UNKNOWN, &terminator));
  loom_builder_set_block(&builder_, exit);
  IREE_ASSERT_OK(loom_test_yield_build(&builder_, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &terminator));

  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &owner);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module_, loom_pass_value_fact_scope_function(function_), &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  IREE_ASSERT_OK(loom_rewriter_enable_worklist(&rewriter));
  loom_rewriter_attach_value_facts(&rewriter, facts);

  auto check_fresh = [&](loom_value_id_t value, bool expected_uniform) {
    while (loom_op_t* op = loom_rewriter_pop(&rewriter)) {
      bool folded = false;
      IREE_ASSERT_OK(loom_rewriter_try_fold(&rewriter, op, &folded));
      EXPECT_FALSE(folded);
    }
    loom_pass_value_fact_owner_t fresh_owner;
    loom_pass_value_fact_owner_initialize(&block_pool_, &fresh_owner);
    loom_value_fact_table_t* fresh = nullptr;
    IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
        &fresh_owner, module_, loom_pass_value_fact_scope_function(function_),
        &fresh));
    for (loom_value_id_t compared : {allocation_id, nested_id, value}) {
      EXPECT_TRUE(loom_value_fact_table_facts_equal_for_type(
          module_, buffer, facts, loom_value_fact_table_lookup(facts, compared),
          fresh, loom_value_fact_table_lookup(fresh, compared)))
          << "value " << compared;
      EXPECT_EQ(loom_value_fact_table_definition_uniform_scope(facts, compared),
                loom_value_fact_table_definition_uniform_scope(fresh, compared))
          << "value " << compared;
    }
    for (loom_op_t* observer : {allocation_use, nested_use}) {
      const auto observed = loom_op_const_operands(observer)[0];
      const auto local =
          loom_value_fact_table_lookup_at(facts, module_, observed, observer);
      EXPECT_TRUE(loom_value_facts_is_workgroup_uniform(local));
      EXPECT_EQ(loom_value_facts_uniform_scope(local),
                loom_value_facts_uniform_scope(loom_value_fact_table_lookup_at(
                    fresh, module_, observed, observer)));
    }
    // The same surviving definition can become an escaping observation when
    // a backedge is restored. Its local proof must not leak across that exit.
    EXPECT_EQ(loom_value_facts_uniform_scope(loom_value_fact_table_lookup_at(
                  facts, module_, allocation_id, exit->last_op)),
              loom_value_facts_uniform_scope(loom_value_fact_table_lookup_at(
                  fresh, module_, allocation_id, exit->last_op)));
    EXPECT_EQ(loom_value_facts_is_workgroup_uniform(
                  loom_value_fact_table_lookup(facts, value)),
              expected_uniform);
    loom_pass_value_fact_owner_deinitialize(&fresh_owner);
  };
  check_fresh(allocation_id, true);
  for (loom_value_id_t condition :
       {unknown_id, uniform_id, unknown_id, uniform_id, unknown_id}) {
    IREE_ASSERT_OK(
        loom_rewriter_set_operand(&rewriter, selector, 0, condition));
    check_fresh(allocation_id, condition == uniform_id);
    check_fresh(nested_id, condition == uniform_id);
  }
  // Moving an ordinary region owner must refresh its inherited cycle context,
  // even though that owner does not have a structured result-fact summary.
  for (loom_op_t* insertion :
       {exit->last_op, selector, exit->last_op, selector}) {
    IREE_ASSERT_OK(
        loom_rewriter_move_before(&rewriter, nested_owner, insertion));
    check_fresh(nested_id, insertion == exit->last_op);
  }
  IREE_ASSERT_OK(
      loom_rewriter_move_before(&rewriter, allocation, entry_branch));
  check_fresh(allocation_id, true);
  IREE_ASSERT_OK(
      loom_rewriter_move_before(&rewriter, allocation, nested_owner));
  check_fresh(allocation_id, false);

  // Removing and restoring the backedge changes cyclic membership while the
  // surviving blocks and their observer identities remain the same.
  for (bool has_cycle : {false, true, false, true}) {
    if (has_carried_argument) {
      break;
    }
    loom_op_successors(body->last_op)[0] = has_cycle ? header : exit;
    IREE_ASSERT_OK(loom_rewriter_refresh_cfg_facts(&rewriter, region));
    check_fresh(allocation_id, !has_cycle);
    check_fresh(nested_id, !has_cycle);
  }
  if (!has_carried_argument) {
    // A backedge may include the entry block. Its ordinary definitions still
    // need to be revisited when that cycle is broken again.
    for (loom_block_t* destination :
         {loom_region_entry_block(region), exit,
          loom_region_entry_block(region), header}) {
      loom_op_successors(body->last_op)[0] = destination;
      IREE_ASSERT_OK(loom_rewriter_refresh_cfg_facts(&rewriter, region));
      check_fresh(allocation_id, destination == exit);
    }
  }

  // Builder callbacks seed an ordinary region before its first observer is
  // finalized, without requiring another whole-function analysis.
  loom_builder_set_before(&rewriter.builder, exit->last_op);
  loom_op_t* created_owner = nullptr;
  IREE_ASSERT_OK(loom_test_block_args_build(
      &rewriter.builder, nullptr, 0, LOOM_LOCATION_UNKNOWN, &created_owner));
  loom_builder_enter_region(&rewriter.builder, created_owner,
                            loom_test_block_args_body(created_owner));
  loom_op_t* created_allocation = nullptr;
  IREE_ASSERT_OK(loom_buffer_alloca_build(
      &rewriter.builder, /*build_flags=*/0,
      LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP, LOOM_VALUE_ID_INVALID, 16,
      length_id, buffer, LOOM_LOCATION_UNKNOWN, &created_allocation));
  const loom_value_id_t created_id =
      loom_buffer_alloca_result(created_allocation);
  EXPECT_TRUE(loom_value_facts_is_workgroup_uniform(
      loom_value_fact_table_lookup(facts, created_id)));
  IREE_ASSERT_OK(loom_test_use_build(&rewriter.builder, &created_id, 1,
                                     LOOM_LOCATION_UNKNOWN, &use));
  IREE_ASSERT_OK(loom_test_yield_build(&rewriter.builder, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &terminator));
  check_fresh(created_id, true);
  IREE_ASSERT_OK(loom_rewriter_move_before(&rewriter, created_owner, selector));
  check_fresh(created_id, false);
  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&owner);
  iree_arena_deinitialize(&arena);
}

INSTANTIATE_TEST_SUITE_P(CarriedAndObserverOnlyCycles, TemporalFactsRewriteTest,
                         ::testing::Bool());

TEST_F(FactPropagationTest, ForwardingComponentsTrackPayloadReplacements) {
  loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_region_t* body = loom_func_like_body(function_);
  body->flags |= LOOM_REGION_INSTANCE_FLAG_CFG;
  loom_value_id_t seeds[2];
  for (int i = 0; i < 2; ++i) {
    loom_op_t* constant = nullptr;
    IREE_ASSERT_OK(loom_test_constant_build(&builder_,
                                            loom_attr_i64(i == 0 ? 2 : 9), i32,
                                            LOOM_LOCATION_UNKNOWN, &constant));
    seeds[i] = loom_test_constant_result(constant);
  }
  loom_block_t* header = nullptr;
  IREE_ASSERT_OK(loom_region_append_block(module_, body, &header));
  loom_value_id_t carried[2];
  for (auto& value : carried) {
    IREE_ASSERT_OK(
        loom_builder_define_block_arg(&builder_, header, i32, &value));
  }
  loom_op_t* entry_branch = nullptr;
  IREE_ASSERT_OK(loom_cfg_br_build(&builder_, header, seeds, 2,
                                   LOOM_LOCATION_UNKNOWN, &entry_branch));
  loom_builder_set_block(&builder_, header);
  loom_value_id_t swapped[2] = {carried[1], carried[0]};
  loom_op_t* backedge = nullptr;
  IREE_ASSERT_OK(loom_cfg_br_build(&builder_, header, swapped, 2,
                                   LOOM_LOCATION_UNKNOWN, &backedge));

  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &owner);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module_, loom_pass_value_fact_scope_function(function_), &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  IREE_ASSERT_OK(loom_rewriter_enable_worklist(&rewriter));
  loom_rewriter_attach_value_facts(&rewriter, facts);

  auto check_facts = [&](bool expect_exact) {
    while (loom_op_t* op = loom_rewriter_pop(&rewriter)) {
      bool folded = false;
      IREE_ASSERT_OK(loom_rewriter_try_fold(&rewriter, op, &folded));
    }
    loom_pass_value_fact_owner_t fresh_owner;
    loom_pass_value_fact_owner_initialize(&block_pool_, &fresh_owner);
    loom_value_fact_table_t* fresh = nullptr;
    IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
        &fresh_owner, module_, loom_pass_value_fact_scope_function(function_),
        &fresh));
    for (loom_value_id_t value : carried) {
      EXPECT_TRUE(loom_value_fact_table_facts_equal_for_type(
          module_, i32, facts, loom_value_fact_table_lookup(facts, value),
          fresh, loom_value_fact_table_lookup(fresh, value)));
    }
    EXPECT_EQ(loom_value_facts_is_exact(
                  loom_rewriter_value_facts(&rewriter, carried[0])),
              expect_exact);
    loom_pass_value_fact_owner_deinitialize(&fresh_owner);
  };

  // Split and rejoin a mutual forwarding cycle without changing CFG edges.
  // Once the first argument forwards itself, it only receives the seed 2.
  for (int edit = 0; edit < 3; ++edit) {
    if (edit == 0) {
      IREE_ASSERT_OK(
          loom_rewriter_set_operand(&rewriter, backedge, 0, carried[0]));
    } else if (edit == 1) {
      IREE_ASSERT_OK(loom_rewriter_replace_all_uses_with(&rewriter, carried[1],
                                                         carried[0]));
    } else {
      IREE_ASSERT_OK(loom_rewriter_replace_all_uses_except(
          &rewriter, carried[1], carried[0], entry_branch));
    }
    check_facts(true);
    IREE_ASSERT_OK(
        loom_rewriter_set_operand(&rewriter, backedge, 0, carried[1]));
    check_facts(false);
  }
  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&owner);
  iree_arena_deinitialize(&arena);
}

class ForwardingFactsRewriteTest
    : public FactPropagationTest,
      public ::testing::WithParamInterface<std::tuple<uint16_t, bool>> {};

TEST_P(ForwardingFactsRewriteTest, OpenQueuesRestartAcrossSemanticEdits) {
  const uint16_t count = std::get<0>(GetParam());
  const bool reverse_layout = std::get<1>(GetParam());
  const loom_type_t i1 = loom_type_scalar(LOOM_SCALAR_TYPE_I1);
  const loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_region_t* region = loom_func_like_body(function_);
  region->flags |= LOOM_REGION_INSTANCE_FLAG_CFG;
  std::vector<loom_value_id_t> seeds(count);
  std::vector<loom_value_id_t> carried(count);
  std::vector<loom_value_id_t> forwarded(count);
  for (uint16_t i = 0; i < count; ++i) {
    loom_op_t* constant = nullptr;
    IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(i), i32,
                                            LOOM_LOCATION_UNKNOWN, &constant));
    seeds[i] = loom_test_constant_result(constant);
  }
  loom_op_t* injected = nullptr;
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(count + 8),
                                          i32, LOOM_LOCATION_UNKNOWN,
                                          &injected));
  const loom_value_id_t injected_id = loom_test_constant_result(injected);
  loom_op_t* uniform = nullptr;
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(1), i1,
                                          LOOM_LOCATION_UNKNOWN, &uniform));
  const loom_value_id_t uniform_id = loom_test_constant_result(uniform);
  loom_op_t* unknown = nullptr;
  IREE_ASSERT_OK(loom_test_attrs_build(&builder_, 0, uniform_id, {}, i1,
                                       LOOM_LOCATION_UNKNOWN, &unknown));
  const loom_value_id_t unknown_id = loom_test_attrs_result(unknown);
  loom_op_t* unknown_input = nullptr;
  IREE_ASSERT_OK(loom_test_attrs_build(&builder_, 0, injected_id, {}, i32,
                                       LOOM_LOCATION_UNKNOWN, &unknown_input));
  const loom_value_id_t unknown_input_id =
      loom_test_attrs_result(unknown_input);
  loom_block_t* header = nullptr;
  loom_block_t* latch = nullptr;
  loom_block_t* exit = nullptr;
  const auto block_order = reverse_layout ? std::vector{&exit, &latch, &header}
                                          : std::vector{&header, &latch, &exit};
  for (loom_block_t** block : block_order) {
    IREE_ASSERT_OK(loom_region_append_block(module_, region, block));
  }
  for (loom_value_id_t& value : carried) {
    IREE_ASSERT_OK(
        loom_builder_define_block_arg(&builder_, header, i32, &value));
  }
  for (uint16_t i = 0; i < count; ++i) {
    forwarded[i] = i + 1 < count ? carried[i + 1] : injected_id;
  }
  loom_op_t* branch = nullptr;
  IREE_ASSERT_OK(loom_cfg_br_build(&builder_, header, seeds.data(), count,
                                   LOOM_LOCATION_UNKNOWN, &branch));
  loom_builder_set_block(&builder_, header);
  loom_op_t* selector = nullptr;
  IREE_ASSERT_OK(loom_cfg_cond_br_build(&builder_, uniform_id, latch, exit,
                                        LOOM_LOCATION_UNKNOWN, &selector));
  loom_builder_set_block(&builder_, latch);
  loom_op_t* backedge = nullptr;
  IREE_ASSERT_OK(loom_cfg_br_build(&builder_, header, forwarded.data(), count,
                                   LOOM_LOCATION_UNKNOWN, &backedge));
  loom_builder_set_block(&builder_, exit);
  IREE_ASSERT_OK(loom_test_use_build(&builder_, carried.data(), count,
                                     LOOM_LOCATION_UNKNOWN, &branch));
  IREE_ASSERT_OK(loom_test_yield_build(&builder_, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &branch));

  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &owner);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module_, loom_pass_value_fact_scope_function(function_), &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  IREE_ASSERT_OK(loom_rewriter_enable_worklist(&rewriter));
  loom_rewriter_attach_value_facts(&rewriter, facts);

  enum class QueueState { kOpenUniform, kOpenUnknown, kClosed, kUnknownInput };
  int64_t injected_value = count + 8;
  auto check = [&](QueueState state) {
    while (loom_op_t* op = loom_rewriter_pop(&rewriter)) {
      bool folded = false;
      IREE_ASSERT_OK(loom_rewriter_try_fold(&rewriter, op, &folded));
    }
    loom_pass_value_fact_owner_t fresh_owner;
    loom_pass_value_fact_owner_initialize(&block_pool_, &fresh_owner);
    loom_value_fact_table_t* fresh = nullptr;
    IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
        &fresh_owner, module_, loom_pass_value_fact_scope_function(function_),
        &fresh));
    for (uint16_t i = 0; i < count; ++i) {
      SCOPED_TRACE(i);
      const loom_value_facts_t value =
          loom_rewriter_value_facts(&rewriter, carried[i]);
      EXPECT_TRUE(loom_value_fact_table_facts_equal_for_type(
          module_, i32, facts, value, fresh,
          loom_value_fact_table_lookup(fresh, carried[i])));
      if (state != QueueState::kUnknownInput) {
        EXPECT_EQ(value.range_lo, state == QueueState::kClosed ? 0 : i);
        EXPECT_EQ(value.range_hi,
                  state == QueueState::kClosed ? count - 1 : injected_value);
      }
      EXPECT_EQ(
          loom_value_facts_is_cluster_uniform(value),
          state == QueueState::kOpenUniform || state == QueueState::kClosed);
    }
    loom_pass_value_fact_owner_deinitialize(&fresh_owner);
  };
  check(QueueState::kOpenUniform);

  for (int edit = 0; edit < 3; ++edit) {
    // Changing an external producer must reach the entire queue and preserve
    // each suffix's independent lower bound.
    injected_value += count;
    IREE_ASSERT_OK(loom_test_constant_rewrite_value(
        &rewriter, injected, loom_attr_i64(injected_value)));
    check(QueueState::kOpenUniform);
    IREE_ASSERT_OK(
        loom_rewriter_set_operand(&rewriter, selector, 0, unknown_id));
    check(QueueState::kOpenUnknown);
    IREE_ASSERT_OK(
        loom_rewriter_set_operand(&rewriter, selector, 0, uniform_id));
    check(QueueState::kOpenUniform);

    // Joining every slot into a cycle changes the component count. Reopening
    // it must restore dependency order instead of retaining the broad cycle.
    IREE_ASSERT_OK(
        loom_rewriter_set_operand(&rewriter, backedge, count - 1, carried[0]));
    check(QueueState::kClosed);
    IREE_ASSERT_OK(
        loom_rewriter_set_operand(&rewriter, backedge, count - 1, injected_id));
    check(QueueState::kOpenUniform);
    IREE_ASSERT_OK(loom_rewriter_set_operand(&rewriter, backedge, count - 1,
                                             unknown_input_id));
    check(QueueState::kUnknownInput);
    IREE_ASSERT_OK(
        loom_rewriter_set_operand(&rewriter, backedge, count - 1, injected_id));
    check(QueueState::kOpenUniform);
  }
  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&owner);
  iree_arena_deinitialize(&arena);
}

INSTANTIATE_TEST_SUITE_P(IndependentQueueDepth, ForwardingFactsRewriteTest,
                         ::testing::Combine(::testing::Values(1, 2, 17, 65),
                                            ::testing::Bool()));

TEST_F(FactPropagationTest, NonEquationEditsPreserveCyclicFacts) {
  loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_region_t* body = loom_func_like_body(function_);
  body->flags |= LOOM_REGION_INSTANCE_FLAG_CFG;
  loom_op_t* seed = nullptr;
  loom_op_t* input = nullptr;
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(2), i32,
                                          LOOM_LOCATION_UNKNOWN, &seed));
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(9), i32,
                                          LOOM_LOCATION_UNKNOWN, &input));
  loom_value_id_t seed_value = loom_test_constant_result(seed);
  loom_block_t* header = nullptr;
  IREE_ASSERT_OK(loom_region_append_block(module_, body, &header));
  loom_value_id_t carried = LOOM_VALUE_ID_INVALID;
  IREE_ASSERT_OK(
      loom_builder_define_block_arg(&builder_, header, i32, &carried));
  loom_op_t* entry_branch = nullptr;
  IREE_ASSERT_OK(loom_cfg_br_build(&builder_, header, &seed_value, 1,
                                   LOOM_LOCATION_UNKNOWN, &entry_branch));
  loom_builder_set_block(&builder_, header);
  loom_op_t* opaque = nullptr;
  IREE_ASSERT_OK(
      loom_test_convergent_build(&builder_, loom_test_constant_result(input),
                                 i32, LOOM_LOCATION_UNKNOWN, &opaque));
  loom_op_t* backedge = nullptr;
  IREE_ASSERT_OK(loom_cfg_br_build(&builder_, header, &carried, 1,
                                   LOOM_LOCATION_UNKNOWN, &backedge));

  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &owner);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module_, loom_pass_value_fact_scope_function(function_), &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  IREE_ASSERT_OK(loom_rewriter_enable_worklist(&rewriter));
  loom_rewriter_attach_value_facts(&rewriter, facts);
  auto drain = [&]() {
    iree_host_size_t count = 0;
    while (loom_op_t* op = loom_rewriter_pop(&rewriter)) {
      bool folded = false;
      IREE_EXPECT_OK(loom_rewriter_try_fold(&rewriter, op, &folded));
      EXPECT_FALSE(folded);
      ++count;
    }
    return count;
  };

  // Creating and removing an unused definition only visits the new operation
  // and its operand providers. The loop's payload equation does not change.
  loom_builder_set_before(&rewriter.builder, backedge);
  loom_op_t* unused = nullptr;
  IREE_ASSERT_OK(loom_test_addi_build(&rewriter.builder, carried, seed_value,
                                      i32, LOOM_LOCATION_UNKNOWN, &unused));
  EXPECT_EQ(drain(), 1u);
  IREE_ASSERT_OK(loom_rewriter_erase(&rewriter, unused));
  EXPECT_EQ(drain(), 1u);

  // An opaque operation must be revisited after input replacement, while its
  // unknown result facts do not acquire an input-dependent equation.
  IREE_ASSERT_OK(loom_rewriter_replace_all_uses_and_erase(&rewriter, input,
                                                          &seed_value, 1));
  EXPECT_EQ(drain(), 1u);
  IREE_ASSERT_OK(loom_rewriter_set_operand(&rewriter, opaque, 0, carried));
  EXPECT_EQ(drain(), 1u);

  // The branch has no inference callback either, but it feeds the cyclic join.
  // Replacing its payload must both weaken and recover the loop's facts.
  loom_value_id_t opaque_value = loom_test_convergent_result(opaque);
  for (loom_value_id_t payload : {opaque_value, carried}) {
    IREE_ASSERT_OK(loom_rewriter_set_operand(&rewriter, backedge, 0, payload));
    drain();
    loom_pass_value_fact_owner_t fresh_owner;
    loom_pass_value_fact_owner_initialize(&block_pool_, &fresh_owner);
    loom_value_fact_table_t* fresh = nullptr;
    IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
        &fresh_owner, module_, loom_pass_value_fact_scope_function(function_),
        &fresh));
    for (loom_value_id_t value : {carried, opaque_value}) {
      EXPECT_TRUE(loom_value_fact_table_facts_equal_for_type(
          module_, i32, facts, loom_value_fact_table_lookup(facts, value),
          fresh, loom_value_fact_table_lookup(fresh, value)));
    }
    EXPECT_EQ(loom_value_facts_is_exact(
                  loom_rewriter_value_facts(&rewriter, carried)),
              payload == carried);
    loom_pass_value_fact_owner_deinitialize(&fresh_owner);
  }

  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&owner);
  iree_arena_deinitialize(&arena);
}

enum class BranchResultDependency { kNoResult, kIndependent, kChangedValue };

class BranchFactDependencyTest
    : public FactPropagationTest,
      public ::testing::WithParamInterface<BranchResultDependency> {};

TEST_P(BranchFactDependencyTest, BodyEditsPublishThroughYieldedValues) {
  const bool has_result = GetParam() != BranchResultDependency::kNoResult;
  const bool yields_changed_value =
      GetParam() == BranchResultDependency::kChangedValue;
  const auto i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_op_t* constants[3] = {};
  const int64_t values[] = {1, 2, 9};
  for (int i = 0; i < 3; ++i) {
    IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(values[i]),
                                            i32, LOOM_LOCATION_UNKNOWN,
                                            &constants[i]));
  }
  loom_op_t* branch = nullptr;
  IREE_ASSERT_OK(loom_test_branch_build(
      &builder_, loom_test_constant_result(constants[0]), &i32,
      has_result ? 1 : 0, nullptr, 0, LOOM_LOCATION_UNKNOWN, &branch));
  loom_op_t* producers[2] = {};
  for (int i = 0; i < 2; ++i) {
    loom_region_t* region = loom_op_regions(branch)[i];
    loom_builder_t nested = builder_;
    loom_builder_enter_region(&nested, branch, region);
    loom_builder_set_block(&nested, loom_region_entry_block(region));
    IREE_ASSERT_OK(
        loom_test_addi_build(&nested, loom_test_constant_result(constants[1]),
                             loom_test_constant_result(constants[1]), i32,
                             LOOM_LOCATION_UNKNOWN, &producers[i]));
    const auto value = loom_test_addi_result(producers[i]);
    loom_op_t* use = nullptr;
    IREE_ASSERT_OK(
        loom_test_use_build(&nested, &value, 1, LOOM_LOCATION_UNKNOWN, &use));
    const auto yielded =
        yields_changed_value ? value : loom_test_constant_result(constants[1]);
    loom_op_t* yield = nullptr;
    IREE_ASSERT_OK(loom_test_yield_build(&nested, &yielded, has_result ? 1 : 0,
                                         LOOM_LOCATION_UNKNOWN, &yield));
  }
  loom_op_t* return_op = nullptr;
  IREE_ASSERT_OK(loom_test_yield_build(&builder_, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &return_op));
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &owner);
  loom_value_fact_table_t* facts = nullptr;
  const auto scope = loom_pass_value_fact_scope_function(function_);
  IREE_ASSERT_OK(
      loom_pass_value_fact_owner_acquire(&owner, module_, scope, &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  IREE_ASSERT_OK(loom_rewriter_enable_worklist(&rewriter));
  loom_rewriter_attach_value_facts(&rewriter, facts);
  struct SummaryObserver {
    // Original production listener retained for queue coalescing.
    decltype(facts->summary_computed) previous;
    // Number of summaries completed since the last mutation.
    size_t count = 0;
  } observer{facts->summary_computed};
  facts->summary_computed = {
      .user_data = &observer,
      .fn =
          [](void* user_data, const loom_op_t* op) {
            auto* observer = static_cast<SummaryObserver*>(user_data);
            ++observer->count;
            observer->previous.fn(observer->previous.user_data, op);
          },
  };
  auto publish = [&](bool expects_summary) {
    IREE_ASSERT_OK(loom_rewriter_propagate_value_facts(&rewriter));
    EXPECT_EQ(observer.count != 0, expects_summary);
    observer.count = 0;
    // Rewrite policy still sees the parent in every case.
    bool visited_branch = false;
    while (auto* op = loom_rewriter_pop(&rewriter)) {
      visited_branch |= op == branch;
    }
    EXPECT_TRUE(visited_branch);
    loom_pass_value_fact_owner_t fresh_owner;
    loom_pass_value_fact_owner_initialize(&block_pool_, &fresh_owner);
    loom_value_fact_table_t* fresh = nullptr;
    IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(&fresh_owner, module_,
                                                      scope, &fresh));
    for (auto* op : {producers[0], producers[1], branch}) {
      for (uint16_t i = 0; i < op->result_count; ++i) {
        const auto value = loom_op_results(op)[i];
        EXPECT_TRUE(loom_value_fact_table_facts_equal_for_type(
            module_, i32, facts, loom_value_fact_table_lookup(facts, value),
            fresh, loom_value_fact_table_lookup(fresh, value)));
      }
    }
    loom_pass_value_fact_owner_deinitialize(&fresh_owner);
  };
  // Local body consumers do not change an enclosing branch's result equation.
  // A yielded value does, even when the branch's selector remains unchanged.
  IREE_ASSERT_OK(loom_rewriter_set_operand(
      &rewriter, producers[0], 0, loom_test_constant_result(constants[2])));
  publish(yields_changed_value);
  EXPECT_EQ(
      loom_rewriter_value_facts(&rewriter, loom_test_addi_result(producers[0]))
          .range_lo,
      11);
  // Replacing a terminator publishes its payload, but an empty branch yield
  // has no outward equation to solve.
  auto* old_yield =
      loom_region_entry_block(loom_op_regions(branch)[0])->last_op;
  loom_builder_set_before(&rewriter.builder, old_yield);
  const auto yielded = yields_changed_value
                           ? loom_test_addi_result(producers[0])
                           : loom_test_constant_result(constants[1]);
  loom_op_t* replacement = nullptr;
  IREE_ASSERT_OK(loom_test_yield_build(&rewriter.builder, &yielded,
                                       has_result ? 1 : 0,
                                       LOOM_LOCATION_UNKNOWN, &replacement));
  IREE_ASSERT_OK(loom_rewriter_erase(&rewriter, old_yield));
  publish(has_result);
  // Direct selector edits still refresh execution facts in both nested bodies.
  IREE_ASSERT_OK(loom_test_constant_rewrite_value(&rewriter, constants[0],
                                                  loom_attr_i64(0)));
  publish(true);
  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&owner);
  iree_arena_deinitialize(&arena);
}

INSTANTIATE_TEST_SUITE_P(
    ResultDependencies, BranchFactDependencyTest,
    ::testing::Values(BranchResultDependency::kNoResult,
                      BranchResultDependency::kIndependent,
                      BranchResultDependency::kChangedValue));

class ConditionInductionFactsRewriteTest
    : public FactPropagationTest,
      public ::testing::WithParamInterface<
          std::tuple<loom_scalar_type_t, uint8_t, bool>> {};

TEST_P(ConditionInductionFactsRewriteTest, SemanticEditsMatchFreshAnalysis) {
  const auto scalar_type = std::get<0>(GetParam());
  const auto bitwidth = std::get<1>(GetParam());
  const auto permute = std::get<2>(GetParam());
  const auto type = loom_type_scalar(scalar_type);
  const int64_t domain_minimum =
      scalar_type == LOOM_SCALAR_TYPE_OFFSET ? 0 : INT64_MIN;
  const int64_t domain_maximum =
      scalar_type == LOOM_SCALAR_TYPE_OFFSET && bitwidth < 63
          ? (int64_t)((UINT64_C(1) << bitwidth) - 1)
          : INT64_MAX;
  auto constant = [&](int64_t value) {
    loom_op_t* op = nullptr;
    IREE_EXPECT_OK(loom_index_constant_build(&builder_, loom_attr_i64(value),
                                             type, LOOM_LOCATION_UNKNOWN, &op));
    return op;
  };
  auto* initial = constant(0);
  auto* upper = constant(4);
  auto* step = constant(1);
  auto* payload = constant(17);
  const loom_value_id_t seeds[] = {loom_index_constant_result(initial),
                                   loom_index_constant_result(payload)};
  loom_op_t* loop = nullptr;
  IREE_ASSERT_OK(loom_scf_while_build(&builder_, seeds, 2,
                                      /*iter_args_types=*/nullptr,
                                      /*result_types=*/nullptr,
                                      /*result_count=*/2, nullptr, 0,
                                      LOOM_LOCATION_UNKNOWN, &loop));
  const auto loop_like = loom_loop_like_cast(module_, loop);
  auto* before = loom_loop_like_condition_region(loop_like);
  auto* body = loom_loop_like_body(loop_like);
  auto* before_block = loom_region_entry_block(before);
  auto* body_block = loom_region_entry_block(body);
  const auto counter = loom_block_arg_id(before_block, 0);
  const auto position = loom_block_arg_id(body_block, permute ? 1 : 0);
  loom_builder_t before_builder = builder_;
  loom_builder_enter_region(&before_builder, loop, before);
  loom_builder_set_block(&before_builder, before_block);
  loom_op_t* compare = nullptr;
  IREE_ASSERT_OK(loom_index_cmp_build(
      &before_builder, LOOM_INDEX_CMP_PREDICATE_SLT, counter,
      loom_index_constant_result(upper), LOOM_LOCATION_UNKNOWN, &compare));
  const loom_value_id_t forwarded[] = {
      loom_block_arg_id(before_block, permute ? 1 : 0),
      loom_block_arg_id(before_block, permute ? 0 : 1)};
  loom_op_t* condition = nullptr;
  IREE_ASSERT_OK(loom_scf_condition_build(
      &before_builder, loom_index_cmp_result(compare), forwarded, 2,
      LOOM_LOCATION_UNKNOWN, &condition));
  loom_builder_t body_builder = builder_;
  loom_builder_enter_region(&body_builder, loop, body);
  loom_builder_set_block(&body_builder, body_block);
  loom_op_t* add = nullptr;
  IREE_ASSERT_OK(
      loom_index_add_build(&body_builder, loom_index_constant_result(step),
                           position, type, LOOM_LOCATION_UNKNOWN, &add));
  const auto next = loom_index_add_result(add);
  const loom_value_id_t yielded[] = {
      next, loom_block_arg_id(body_block, permute ? 0 : 1)};
  loom_op_t* yield = nullptr;
  IREE_ASSERT_OK(loom_scf_yield_build(&body_builder, yielded, 2,
                                      LOOM_LOCATION_UNKNOWN, &yield));
  loom_op_t* return_op = nullptr;
  IREE_ASSERT_OK(loom_test_yield_build(&builder_, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &return_op));

  loom_target_facts_t target_facts;
  InitializeTestTargetFacts(&target_facts);
  target_facts.storage.snapshot.index_bitwidth = bitwidth;
  target_facts.storage.snapshot.offset_bitwidth = bitwidth;
  const auto scope =
      loom_pass_value_fact_scope_function_for_target(function_, &target_facts);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &owner);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(
      loom_pass_value_fact_owner_acquire(&owner, module_, scope, &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  IREE_ASSERT_OK(loom_rewriter_enable_worklist(&rewriter));
  loom_rewriter_attach_value_facts(&rewriter, facts);
  int check_index = 0;
  auto check = [&](int64_t first, int64_t last_body, int64_t terminal,
                   uint64_t trips) {
    SCOPED_TRACE(check_index++);
    while (auto* op = loom_rewriter_pop(&rewriter)) {
      bool folded = false;
      IREE_ASSERT_OK(loom_rewriter_try_fold(&rewriter, op, &folded));
    }
    loom_pass_value_fact_owner_t fresh_owner;
    loom_pass_value_fact_owner_initialize(&block_pool_, &fresh_owner);
    loom_value_fact_table_t* fresh = nullptr;
    IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(&fresh_owner, module_,
                                                      scope, &fresh));
    for (auto value : {counter, position, next, loom_op_results(loop)[0],
                       loom_op_results(loop)[1]}) {
      EXPECT_TRUE(loom_value_fact_table_facts_equal_for_type(
          module_, type, facts, loom_value_fact_table_lookup(facts, value),
          fresh, loom_value_fact_table_lookup(fresh, value)));
    }
    const auto* retained =
        loom_value_fact_table_lookup_condition_induction(facts, before);
    const auto* rebuilt =
        loom_value_fact_table_lookup_condition_induction(fresh, before);
    ASSERT_NE(retained, nullptr);
    ASSERT_NE(rebuilt, nullptr);
    const auto proof =
        loom_value_fact_induction_facts(facts, module_, retained);
    const auto fresh_proof =
        loom_value_fact_induction_facts(fresh, module_, rebuilt);
    EXPECT_EQ(proof.trip_count_kind, fresh_proof.trip_count_kind);
    EXPECT_EQ(proof.trip_count, fresh_proof.trip_count);
    EXPECT_EQ(proof.trip_count_kind == LOOM_LOOP_TRIP_COUNT_EXACT,
              trips != UINT64_MAX);
    auto expect_range = [&](loom_value_id_t value, int64_t lo, int64_t hi) {
      const auto actual = loom_value_fact_table_lookup(facts, value);
      EXPECT_EQ(actual.range_lo, lo);
      EXPECT_EQ(actual.range_hi, hi);
    };
    if (trips == UINT64_MAX) {
      expect_range(counter, first, terminal);
      expect_range(position, first, last_body);
    } else {
      EXPECT_EQ(proof.trip_count, trips);
      expect_range(counter, first, terminal);
      if (trips != 0) {
        expect_range(position, first, last_body);
      }
      expect_range(loom_op_results(loop)[permute ? 1 : 0], terminal, terminal);
      expect_range(loom_op_results(loop)[permute ? 0 : 1], 17, 17);
    }
    loom_pass_value_fact_owner_deinitialize(&fresh_owner);
  };
  auto set_constant = [&](loom_op_t* op, int64_t value) {
    IREE_ASSERT_OK(
        loom_index_constant_rewrite_value(&rewriter, op, loom_attr_i64(value)));
  };
  check(0, 3, 4, 4);
  set_constant(upper, 5);
  check(0, 4, 5, 5);
  set_constant(step, 3);
  check(0, 3, 6, 2);
  set_constant(upper, 4);
  set_constant(step, 1);
  // Offset constants stay in their unsigned domain; index also exercises a
  // negative initial value. Both cases change the recurrence's trip count.
  const int64_t edited_initial =
      scalar_type == LOOM_SCALAR_TYPE_OFFSET ? 2 : -2;
  set_constant(initial, edited_initial);
  check(edited_initial, 3, 4, 4 - edited_initial);
  IREE_ASSERT_OK(loom_index_cmp_rewrite_predicate(
      &rewriter, compare, loom_attr_enum(LOOM_INDEX_CMP_PREDICATE_SLE)));
  check(edited_initial, 4, 5, 5 - edited_initial);
  IREE_ASSERT_OK(loom_index_cmp_rewrite_predicate(
      &rewriter, compare, loom_attr_enum(LOOM_INDEX_CMP_PREDICATE_NE)));
  check(domain_minimum, domain_maximum, domain_maximum, UINT64_MAX);
  IREE_ASSERT_OK(loom_index_cmp_rewrite_predicate(
      &rewriter, compare, loom_attr_enum(LOOM_INDEX_CMP_PREDICATE_SLT)));
  check(edited_initial, 3, 4, 4 - edited_initial);
  set_constant(initial, 9);
  check(9, 0, 9, 0);
  IREE_ASSERT_OK(loom_rewriter_set_operand(&rewriter, yield, 0, position));
  check(9, 0, 9, 0);
  IREE_ASSERT_OK(loom_rewriter_set_operand(&rewriter, yield, 0, next));
  set_constant(initial, 0);
  check(0, 3, 4, 4);
  // Changing the before-to-body projection breaks the recurrence even when
  // the backedge still adds the same literal step.
  IREE_ASSERT_OK(
      loom_rewriter_set_operand(&rewriter, condition, permute ? 2 : 1,
                                loom_index_constant_result(initial)));
  check(0, 0, 1, UINT64_MAX);
  IREE_ASSERT_OK(loom_rewriter_set_operand(&rewriter, condition,
                                           permute ? 2 : 1, counter));
  check(0, 3, 4, 4);
  IREE_ASSERT_OK(loom_rewriter_set_operand(&rewriter, add, 0, position));
  check(0, 0, 0, UINT64_MAX);
  IREE_ASSERT_OK(loom_rewriter_set_operand(&rewriter, add, 0,
                                           loom_index_constant_result(step)));
  check(0, 3, 4, 4);
  loom_builder_set_before(&rewriter.builder, loop);
  loom_op_t* false_condition = nullptr;
  IREE_ASSERT_OK(loom_test_constant_build(&rewriter.builder, loom_attr_i64(0),
                                          loom_type_scalar(LOOM_SCALAR_TYPE_I1),
                                          LOOM_LOCATION_UNKNOWN,
                                          &false_condition));
  IREE_ASSERT_OK(loom_rewriter_set_operand(
      &rewriter, condition, 0, loom_test_constant_result(false_condition)));
  check(0, 0, 0, 0);
  IREE_ASSERT_OK(loom_rewriter_set_operand(&rewriter, condition, 0,
                                           loom_index_cmp_result(compare)));
  check(0, 3, 4, 4);
  const int64_t maximum = INT64_MAX >> (64 - bitwidth);
  set_constant(initial, maximum - 1);
  set_constant(upper, maximum);
  set_constant(step, 2);
  // An even initial value and increment retain parity across unsigned wrap.
  // Finite domains exclude their odd maximum; unbounded sentinels stay open.
  const int64_t even_domain_maximum =
      domain_maximum == INT64_MAX ? domain_maximum : domain_maximum - 1;
  check(domain_minimum, even_domain_maximum, even_domain_maximum, UINT64_MAX);
  for (auto value : {counter, position, next}) {
    EXPECT_EQ(loom_value_fact_table_lookup(facts, value).known_divisor, 2);
  }
  set_constant(initial, 0);
  set_constant(upper, 4);
  set_constant(step, 1);
  check(0, 3, 4, 4);
  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&owner);
  iree_arena_deinitialize(&arena);
}

INSTANTIATE_TEST_SUITE_P(
    IndexAndOffset, ConditionInductionFactsRewriteTest,
    ::testing::Combine(::testing::Values(LOOM_SCALAR_TYPE_INDEX,
                                         LOOM_SCALAR_TYPE_OFFSET),
                       ::testing::Values(uint8_t{32}, uint8_t{64}),
                       ::testing::Bool()));

// An inner condition loop can consume the evolving induction value of its
// enclosing loop without carrying that value itself. Re-evaluating the outer
// feedback must rebuild the inner recurrence for each outer state; facts from
// the first inner iteration cannot escape as its maintained summary.
class NestedConditionLoopFactsRewriteTest
    : public FactPropagationTest,
      public ::testing::WithParamInterface<bool> {};

TEST_P(NestedConditionLoopFactsRewriteTest,
       MaintainsInnerSummaryWhileOuterFactsWiden) {
  const bool scalar = GetParam();
  const auto type =
      loom_type_scalar(scalar ? LOOM_SCALAR_TYPE_I64 : LOOM_SCALAR_TYPE_INDEX);
  auto constant = [&](int64_t value) {
    loom_op_t* op = nullptr;
    IREE_EXPECT_OK(loom_test_constant_build(&builder_, loom_attr_i64(value),
                                            type, LOOM_LOCATION_UNKNOWN, &op));
    return op;
  };
  auto* zero = constant(0);
  auto* outer_step = constant(1);
  auto* limit = constant(4);
  auto* inner_step = constant(1);
  struct LoopBody {
    loom_op_t* loop;
    loom_value_id_t position;
    loom_builder_t builder;
  };
  auto build_loop = [&](loom_builder_t* parent, loom_value_id_t initial,
                        loom_value_id_t limit) {
    loom_op_t* loop = nullptr;
    IREE_EXPECT_OK(
        loom_scf_while_build(parent, &initial, 1, /*iter_args_types=*/nullptr,
                             /*result_types=*/nullptr, /*result_count=*/1,
                             nullptr, 0, LOOM_LOCATION_UNKNOWN, &loop));
    const auto loop_like = loom_loop_like_cast(module_, loop);
    auto* before = loom_loop_like_condition_region(loop_like);
    auto* before_block = loom_region_entry_block(before);
    const auto counter = loom_block_arg_id(before_block, 0);
    auto before_builder = *parent;
    loom_builder_enter_region(&before_builder, loop, before);
    loom_builder_set_block(&before_builder, before_block);
    loom_op_t* compare = nullptr;
    if (scalar) {
      IREE_EXPECT_OK(loom_scalar_cmpi_build(
          &before_builder, LOOM_SCALAR_CMPI_PREDICATE_SLT, counter, limit,
          LOOM_LOCATION_UNKNOWN, &compare));
    } else {
      IREE_EXPECT_OK(loom_index_cmp_build(
          &before_builder, LOOM_INDEX_CMP_PREDICATE_SLT, counter, limit,
          LOOM_LOCATION_UNKNOWN, &compare));
    }
    loom_op_t* condition_op = nullptr;
    IREE_EXPECT_OK(loom_scf_condition_build(
        &before_builder, *loom_op_results(compare), &counter, 1,
        LOOM_LOCATION_UNKNOWN, &condition_op));

    auto* body = loom_loop_like_body(loop_like);
    auto* body_block = loom_region_entry_block(body);
    auto body_builder = *parent;
    loom_builder_enter_region(&body_builder, loop, body);
    loom_builder_set_block(&body_builder, body_block);
    return LoopBody{loop, loom_block_arg_id(body_block, 0), body_builder};
  };

  const auto zero_value = loom_test_constant_result(zero);
  auto outer =
      build_loop(&builder_, zero_value, loom_test_constant_result(limit));
  auto inner = build_loop(&outer.builder, zero_value, outer.position);
  loom_op_t* inner_next = nullptr;
  if (scalar) {
    IREE_ASSERT_OK(loom_scalar_addi_build(&inner.builder, 0, inner.position,
                                          loom_test_constant_result(inner_step),
                                          type, LOOM_LOCATION_UNKNOWN,
                                          &inner_next));
  } else {
    IREE_ASSERT_OK(loom_index_add_build(
        &inner.builder, inner.position, loom_test_constant_result(inner_step),
        type, LOOM_LOCATION_UNKNOWN, &inner_next));
  }
  const auto inner_next_value = *loom_op_results(inner_next);
  loom_op_t* inner_yield = nullptr;
  IREE_ASSERT_OK(loom_scf_yield_build(&inner.builder, &inner_next_value, 1,
                                      LOOM_LOCATION_UNKNOWN, &inner_yield));

  loom_op_t* outer_next = nullptr;
  if (scalar) {
    IREE_ASSERT_OK(loom_scalar_addi_build(&outer.builder, 0, outer.position,
                                          loom_test_constant_result(outer_step),
                                          type, LOOM_LOCATION_UNKNOWN,
                                          &outer_next));
  } else {
    IREE_ASSERT_OK(loom_index_add_build(
        &outer.builder, outer.position, loom_test_constant_result(outer_step),
        type, LOOM_LOCATION_UNKNOWN, &outer_next));
  }
  const auto outer_next_value = *loom_op_results(outer_next);
  loom_op_t* outer_yield = nullptr;
  IREE_ASSERT_OK(loom_scf_yield_build(&outer.builder, &outer_next_value, 1,
                                      LOOM_LOCATION_UNKNOWN, &outer_yield));
  loom_op_t* return_op = nullptr;
  IREE_ASSERT_OK(loom_test_yield_build(&builder_, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &return_op));

  const auto scope = loom_pass_value_fact_scope_function(function_);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &owner);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(
      loom_pass_value_fact_owner_acquire(&owner, module_, scope, &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  IREE_ASSERT_OK(loom_rewriter_enable_worklist(&rewriter));
  loom_rewriter_attach_value_facts(&rewriter, facts);

  for (int iteration = 0; iteration < 2; ++iteration) {
    IREE_ASSERT_OK(
        loom_rewriter_add_fact_user_to_worklist(&rewriter, outer.loop));
    IREE_ASSERT_OK(loom_rewriter_propagate_value_facts(&rewriter));
    bool observed_inner_update = false;
    while (loom_op_t* op = loom_rewriter_pop(&rewriter)) {
      // The greedy driver publishes pending facts before each rewrite
      // observation. A provisional zero-trip inner summary must not escape
      // while the enclosing loop is still widening its captured bound.
      IREE_ASSERT_OK(loom_rewriter_propagate_value_facts(&rewriter));
      if (op == inner_next) {
        observed_inner_update = true;
        EXPECT_FALSE(loom_value_facts_is_exact(
            loom_value_fact_table_lookup(facts, inner.position)));
      }
    }
    EXPECT_TRUE(observed_inner_update);

    loom_pass_value_fact_owner_t fresh_owner;
    loom_pass_value_fact_owner_initialize(&block_pool_, &fresh_owner);
    loom_value_fact_table_t* fresh = nullptr;
    IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(&fresh_owner, module_,
                                                      scope, &fresh));
    loom_value_fact_scope_iterator_t iterator;
    loom_value_fact_table_scope_begin(fresh, &iterator);
    for (loom_value_id_t value = loom_value_fact_scope_next(&iterator);
         value != LOOM_VALUE_ID_INVALID;
         value = loom_value_fact_scope_next(&iterator)) {
      const auto actual = loom_value_fact_table_lookup(facts, value);
      const auto expected = loom_value_fact_table_lookup(fresh, value);
      EXPECT_TRUE(loom_value_fact_table_facts_equal_for_type(
          module_, loom_module_value_type(module_, value), facts, actual, fresh,
          expected))
          << iteration << ":" << value << " actual [" << actual.range_lo << ", "
          << actual.range_hi << "] expected [" << expected.range_lo << ", "
          << expected.range_hi << "]";
    }
    loom_pass_value_fact_owner_deinitialize(&fresh_owner);
  }

  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&owner);
  iree_arena_deinitialize(&arena);
}

INSTANTIATE_TEST_SUITE_P(IndexAndScalar, NestedConditionLoopFactsRewriteTest,
                         ::testing::Bool());

class StructuredForwardingFactsRewriteTest
    : public FactPropagationTest,
      public ::testing::WithParamInterface<std::tuple<uint16_t, bool>> {};

TEST_P(StructuredForwardingFactsRewriteTest,
       RebuildsAfterYieldAndConditionEdits) {
  const uint16_t count = std::get<0>(GetParam());
  const bool is_while = std::get<1>(GetParam());
  const loom_type_t i1 = loom_type_scalar(LOOM_SCALAR_TYPE_I1);
  const loom_type_t i32 = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  const loom_type_t index = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  auto constant = [&](int64_t value, loom_type_t type) {
    loom_op_t* op = nullptr;
    IREE_EXPECT_OK(loom_test_constant_build(&builder_, loom_attr_i64(value),
                                            type, LOOM_LOCATION_UNKNOWN, &op));
    return op;
  };
  std::vector<loom_value_id_t> seeds(count);
  for (uint16_t i = 0; i < count; ++i) {
    seeds[i] = loom_test_constant_result(constant(i, i32));
  }
  loom_op_t* injected = constant(count + 8, i32);
  const auto injected_id = loom_test_constant_result(injected);
  const auto begin = loom_test_constant_result(constant(0, index));
  constexpr int64_t kTripCount = 4;
  const auto limit = loom_test_constant_result(constant(kTripCount, index));
  const auto step = loom_test_constant_result(constant(1, index));
  const auto enabled = loom_test_constant_result(constant(1, i1));
  loom_op_t* unknown_input = nullptr;
  IREE_ASSERT_OK(loom_test_attrs_build(&builder_, 0, injected_id, {}, i32,
                                       LOOM_LOCATION_UNKNOWN, &unknown_input));
  const auto unknown_input_id = loom_test_attrs_result(unknown_input);
  loom_op_t* selector = nullptr;
  IREE_ASSERT_OK(loom_test_attrs_build(&builder_, 0, enabled, {}, i1,
                                       LOOM_LOCATION_UNKNOWN, &selector));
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
  IREE_ASSERT_OK(loom_rewriter_enable_worklist(&rewriter));
  loom_rewriter_attach_value_facts(&rewriter, facts);
  loom_builder_set_before(&rewriter.builder, function_yield);

  // Real rewriter builders publish the shell before its region terminators.
  // The attached fact owner must recover as each region is completed.
  loom_op_t* loop = nullptr;
  if (is_while) {
    IREE_ASSERT_OK(loom_scf_while_build(&rewriter.builder, seeds.data(), count,
                                        /*iter_args_types=*/nullptr,
                                        /*result_types=*/nullptr, count,
                                        nullptr, 0, LOOM_LOCATION_UNKNOWN,
                                        &loop));
  } else {
    IREE_ASSERT_OK(loom_scf_for_build(
        &rewriter.builder, 0, begin, limit, step, seeds.data(), count,
        /*result_types=*/nullptr, nullptr, 0, LOOM_VALUE_ID_INVALID,
        LOOM_VALUE_ID_INVALID, 0, 0, LOOM_LOCATION_UNKNOWN, &loop));
  }
  auto expect_summary_deferred = [&]() {
    for (uint16_t i = 0; i < count; ++i) {
      EXPECT_FALSE(
          loom_value_fact_table_has_entry(facts, loom_op_results(loop)[i]));
    }
  };
  expect_summary_deferred();
  const auto loop_like = loom_loop_like_cast(module_, loop);
  loom_region_t* body = loom_loop_like_body(loop_like);
  loom_region_t* before = loom_loop_like_condition_region(loop_like);
  loom_block_t* body_block = loom_region_entry_block(body);
  loom_block_t* before_block =
      before ? loom_region_entry_block(before) : body_block;
  std::vector<loom_value_id_t> carried(count);
  std::vector<loom_value_id_t> body_args(count);
  for (uint16_t i = 0; i < count; ++i) {
    carried[i] = loom_block_arg_id(before_block, i + (is_while ? 0 : 1));
    body_args[i] = loom_block_arg_id(body_block, i + (is_while ? 0 : 1));
  }
  loom_op_t* condition = nullptr;
  if (is_while) {
    loom_builder_t condition_builder = rewriter.builder;
    loom_builder_enter_region(&condition_builder, loop, before);
    loom_builder_set_block(&condition_builder, before_block);
    std::vector<loom_value_id_t> reversed(carried.rbegin(), carried.rend());
    IREE_ASSERT_OK(loom_scf_condition_build(
        &condition_builder, loom_test_attrs_result(selector), reversed.data(),
        count, LOOM_LOCATION_UNKNOWN, &condition));
    expect_summary_deferred();
  }
  loom_builder_t body_builder = rewriter.builder;
  loom_builder_enter_region(&body_builder, loop, body);
  loom_builder_set_block(&body_builder, body_block);
  std::vector<loom_value_id_t> yielded(count);
  for (uint16_t i = 0; i < count; ++i) {
    yielded[i] = i + 1 == count ? injected_id
                                : body_args[is_while ? count - 2 - i : i + 1];
  }
  loom_op_t* yield = nullptr;
  IREE_ASSERT_OK(loom_scf_yield_build(&body_builder, yielded.data(), count,
                                      LOOM_LOCATION_UNKNOWN, &yield));
  loom_op_t* use = nullptr;
  IREE_ASSERT_OK(loom_test_use_build(&rewriter.builder, loom_op_results(loop),
                                     count, LOOM_LOCATION_UNKNOWN, &use));
  enum class State { kOpen, kClosed, kConditionInput, kUnknownInput };
  int64_t injected_value = count + 8;
  auto check = [&](State state) {
    SCOPED_TRACE(static_cast<int>(state));
    while (loom_op_t* op = loom_rewriter_pop(&rewriter)) {
      bool folded = false;
      IREE_ASSERT_OK(loom_rewriter_try_fold(&rewriter, op, &folded));
    }
    loom_pass_value_fact_owner_t fresh_owner;
    loom_pass_value_fact_owner_initialize(&block_pool_, &fresh_owner);
    loom_value_fact_table_t* fresh = nullptr;
    IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
        &fresh_owner, module_, loom_pass_value_fact_scope_function(function_),
        &fresh));
    for (uint16_t i = 0; i < count; ++i) {
      SCOPED_TRACE(i);
      // Both region projections and the externally visible results must match
      // recomputation, including stronger facts after reopening a rotation.
      for (auto value : {carried[i], body_args[i], loom_op_results(loop)[i]}) {
        EXPECT_TRUE(loom_value_fact_table_facts_equal_for_type(
            module_, i32, facts, loom_value_fact_table_lookup(facts, value),
            fresh, loom_value_fact_table_lookup(fresh, value)));
      }
      const auto value = loom_value_fact_table_lookup(facts, carried[i]);
      if (!is_while && state != State::kClosed) {
        const bool transfer_reaches_body = i + kTripCount - 1 >= count;
        if (state == State::kUnknownInput && transfer_reaches_body) {
          EXPECT_FALSE(loom_value_facts_is_cluster_uniform(value));
        } else {
          EXPECT_EQ(value.range_lo, i);
          EXPECT_EQ(value.range_hi, transfer_reaches_body ? injected_value
                                                          : i + kTripCount - 1);
          EXPECT_TRUE(loom_value_facts_is_cluster_uniform(value));
        }
        const auto output =
            loom_value_fact_table_lookup(facts, loom_op_results(loop)[i]);
        const bool transfer_reaches_result = i + kTripCount >= count;
        if (state == State::kUnknownInput && transfer_reaches_result) {
          EXPECT_FALSE(loom_value_facts_is_cluster_uniform(output));
        } else {
          const int64_t expected =
              transfer_reaches_result ? injected_value : i + kTripCount;
          EXPECT_EQ(output.range_lo, expected);
          EXPECT_EQ(output.range_hi, expected);
          EXPECT_TRUE(loom_value_facts_is_cluster_uniform(output));
        }
      } else if (state != State::kUnknownInput) {
        EXPECT_EQ(value.range_lo, state == State::kClosed ? 0 : i);
        EXPECT_EQ(value.range_hi,
                  state == State::kClosed ? count - 1 : injected_value);
        EXPECT_TRUE(loom_value_facts_is_cluster_uniform(value));
      } else {
        EXPECT_FALSE(loom_value_facts_is_cluster_uniform(value));
      }
      if (state == State::kConditionInput && i == count - 1) {
        const auto output =
            loom_value_fact_table_lookup(facts, loom_op_results(loop)[i]);
        EXPECT_EQ(output.range_lo, injected_value);
        EXPECT_EQ(output.range_hi, injected_value);
      }
    }
    loom_pass_value_fact_owner_deinitialize(&fresh_owner);
  };
  check(State::kOpen);
  for (int edit = 0; edit < 3; ++edit) {
    injected_value += count;
    IREE_ASSERT_OK(loom_test_constant_rewrite_value(
        &rewriter, injected, loom_attr_i64(injected_value)));
    check(State::kOpen);
    IREE_ASSERT_OK(loom_rewriter_set_operand(
        &rewriter, yield, count - 1, body_args[is_while ? count - 1 : 0]));
    check(State::kClosed);
    if (is_while) {
      // Only the condition changes: transport through the before/after join
      // must break and restore the closed rotation without a yield edit.
      IREE_ASSERT_OK(
          loom_rewriter_set_operand(&rewriter, condition, count, injected_id));
      check(State::kConditionInput);
      IREE_ASSERT_OK(
          loom_rewriter_set_operand(&rewriter, condition, count, carried[0]));
      check(State::kClosed);
    }
    IREE_ASSERT_OK(
        loom_rewriter_set_operand(&rewriter, yield, count - 1, injected_id));
    check(State::kOpen);
    IREE_ASSERT_OK(loom_rewriter_set_operand(&rewriter, yield, count - 1,
                                             unknown_input_id));
    check(State::kUnknownInput);
    IREE_ASSERT_OK(
        loom_rewriter_set_operand(&rewriter, yield, count - 1, injected_id));
    check(State::kOpen);
  }
  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&owner);
  iree_arena_deinitialize(&arena);
}

INSTANTIATE_TEST_SUITE_P(IndependentQueueDepth,
                         StructuredForwardingFactsRewriteTest,
                         ::testing::Combine(::testing::Values(1, 2, 17, 65),
                                            ::testing::Bool()));

TEST_F(FactPropagationTest,
       CountedLoopShellPublishesInductionFactsBeforeBodyCompletion) {
  const loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  auto constant = [&](int64_t value) {
    loom_op_t* op = nullptr;
    IREE_EXPECT_OK(loom_test_constant_build(&builder_, loom_attr_i64(value),
                                            index_type, LOOM_LOCATION_UNKNOWN,
                                            &op));
    return loom_test_constant_result(op);
  };
  const loom_value_id_t lower_bound = constant(0);
  const loom_value_id_t upper_bound = constant(64);
  const loom_value_id_t step = constant(32);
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

  loom_op_t* loop = nullptr;
  IREE_ASSERT_OK(loom_scf_for_build(
      &rewriter.builder, /*build_flags=*/0, lower_bound, upper_bound, step,
      /*iter_args=*/nullptr, /*iter_args_count=*/0,
      /*result_types=*/nullptr, /*tied_results=*/nullptr,
      /*tied_result_count=*/0,
      /*pipeline_depth=*/LOOM_VALUE_ID_INVALID,
      /*unroll_factor=*/LOOM_VALUE_ID_INVALID, /*unroll_policy=*/0,
      /*unroll_schedule=*/0, LOOM_LOCATION_UNKNOWN, &loop));
  const loom_loop_like_t loop_like = loom_loop_like_cast(module_, loop);
  const loom_value_facts_t iv_facts =
      loom_rewriter_value_facts(&rewriter, loom_loop_like_iv(loop_like));
  EXPECT_EQ(iv_facts.range_lo, 0);
  EXPECT_EQ(iv_facts.range_hi, 32);
  EXPECT_EQ(iv_facts.known_divisor, 32);

  loom_builder_t body_builder = rewriter.builder;
  loom_builder_enter_region(&body_builder, loop,
                            loom_loop_like_body(loop_like));
  loom_op_t* loop_yield = nullptr;
  IREE_ASSERT_OK(loom_scf_yield_build(&body_builder, nullptr, 0,
                                      LOOM_LOCATION_UNKNOWN, &loop_yield));
  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&owner);
  iree_arena_deinitialize(&arena);
}

TEST_F(FactPropagationTest,
       AttributeOnlyUsersAreScheduledOnFactChangeAndReplacement) {
  loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  loom_op_t* input_op = nullptr;
  loom_op_t* bound_op = nullptr;
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(0),
                                          index_type, LOOM_LOCATION_UNKNOWN,
                                          &input_op));
  IREE_ASSERT_OK(loom_test_constant_build(&builder_, loom_attr_i64(8),
                                          index_type, LOOM_LOCATION_UNKNOWN,
                                          &bound_op));
  loom_value_id_t input = loom_test_constant_result(input_op);
  loom_value_id_t bound = loom_test_constant_result(bound_op);
  loom_predicate_t predicate = {LOOM_PREDICATE_LT,
                                2,
                                {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_VALUE},
                                {},
                                {input, bound}};
  loom_op_t* predicate_user = nullptr;
  IREE_ASSERT_OK(loom_test_assume_build(&builder_, &input, 1, &predicate, 1,
                                        &index_type, 1, LOOM_LOCATION_UNKNOWN,
                                        &predicate_user));

  loom_type_t shape =
      loom_type_shaped_1d(LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_INDEX,
                          loom_dim_pack_dynamic(bound), 0);
  loom_type_id_t shape_id = LOOM_TYPE_ID_INVALID;
  IREE_ASSERT_OK(loom_module_intern_type_id(module_, shape, &shape_id));
  loom_string_id_t shape_key = LOOM_STRING_ID_INVALID;
  IREE_ASSERT_OK(
      loom_module_intern_string(module_, IREE_SV("shape"), &shape_key));
  const loom_named_attr_t attribute = {shape_key, {}, loom_attr_type(shape_id)};
  loom_op_t* type_user = nullptr;
  IREE_ASSERT_OK(
      loom_test_attrs_build(&builder_, LOOM_TEST_ATTRS_BUILD_FLAG_HAS_DICT,
                            input, loom_make_named_attr_slice(&attribute, 1),
                            index_type, LOOM_LOCATION_UNKNOWN, &type_user));
  ASSERT_EQ(loom_module_value(module_, bound)->use_count, 0u);

  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_pass_value_fact_owner_t owner;
  loom_pass_value_fact_owner_initialize(&block_pool_, &owner);
  loom_value_fact_table_t* facts = nullptr;
  IREE_ASSERT_OK(loom_pass_value_fact_owner_acquire(
      &owner, module_, loom_pass_value_fact_scope_function(function_), &facts));
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module_, &arena);
  IREE_ASSERT_OK(loom_rewriter_enable_worklist(&rewriter));
  loom_rewriter_attach_value_facts(&rewriter, facts);
  auto expect_users = [&]() {
    bool saw_predicate = false;
    bool saw_type = false;
    while (loom_op_t* op = loom_rewriter_pop(&rewriter)) {
      saw_predicate |= op == predicate_user;
      saw_type |= op == type_user;
    }
    EXPECT_TRUE(saw_predicate);
    EXPECT_TRUE(saw_type);
  };
  IREE_ASSERT_OK(
      loom_test_constant_rewrite_value(&rewriter, bound_op, loom_attr_i64(16)));
  expect_users();
  IREE_ASSERT_OK(loom_rewriter_replace_all_uses_with(&rewriter, bound, input));
  expect_users();

  loom_rewriter_deinitialize(&rewriter);
  loom_pass_value_fact_owner_deinitialize(&owner);
  iree_arena_deinitialize(&arena);
}

}  // namespace
}  // namespace loom
