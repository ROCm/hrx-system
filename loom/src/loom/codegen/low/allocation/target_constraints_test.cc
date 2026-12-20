// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/allocation/target_constraints.h"

#include <algorithm>
#include <vector>

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/error/error_catalog.h"
#include "loom/error/parameter.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ir/types.h"
#include "loom/ops/low/ops.h"
#include "loom/target/facts_builder.h"
#include "loom/target/registers.h"
#include "loom/target/test/descriptors.h"
#include "loom/target/test/target_records.h"

namespace loom {
namespace {

typedef struct DiagnosticCapture {
  // Most recently emitted error definition, borrowed from the catalog.
  const loom_error_def_t* error;
  // Borrowed operation identifying the owner of the last diagnostic.
  const loom_op_t* op;
  // Number of diagnostic emissions delivered to this capture.
  iree_host_size_t count;
  // Last parameter values; referenced strings retain their original ownership.
  std::vector<loom_diagnostic_param_t> parameters;
} DiagnosticCapture;

static iree_status_t CaptureDiagnostic(
    void* user_data, const loom_diagnostic_emission_t* emission) {
  DiagnosticCapture* capture = static_cast<DiagnosticCapture*>(user_data);
  capture->error = emission->error;
  capture->op = emission->op;
  capture->parameters.assign(emission->params,
                             emission->params + emission->param_count);
  ++capture->count;
  return iree_ok_status();
}

class LowAllocationTargetConstraintsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(/*block_size=*/4096,
                                     iree_allocator_system(), &block_pool_);
    iree_arena_initialize(&block_pool_, &arena_);
    const loom_target_bundle_t* target_bundle = loom_target_bundle_table_lookup(
        &loom_test_target_bundles, LOOM_TEST_TARGET_KIND_LOW_CORE);
    IREE_ASSERT(target_bundle != nullptr);
    loom_target_facts_builder_initialize(&loom_test_target_fact_type,
                                         target_bundle, &target_facts_);
    target_ = loom_low_resolved_target_t{
        .target_facts = &target_facts_,
        .target_name = target_bundle->name,
        .descriptor_set_key = target_bundle->config->contract_set.spelling,
        .feature_bits = target_bundle->config->contract_feature_bits,
        .descriptor_set = loom_test_low_core_descriptor_set(),
    };

    loom_context_initialize(iree_allocator_system(), &context_);
    iree_host_size_t vtable_count = 0;
    const auto* vtables = loom_low_dialect_vtables(&vtable_count);
    IREE_ASSERT_OK(loom_context_register_dialect(
        &context_, LOOM_DIALECT_LOW, vtables, (uint16_t)vtable_count));
    IREE_ASSERT_OK(loom_context_finalize(&context_));
    IREE_ASSERT_OK(loom_module_allocate(&context_, IREE_SV("constraints"),
                                        &block_pool_, nullptr,
                                        iree_allocator_system(), &module_));
    loom_builder_t builder;
    loom_builder_initialize(module_, &module_->arena,
                            loom_module_block(module_), &builder);
    loom_string_id_t name;
    IREE_ASSERT_OK(
        loom_builder_intern_string(&builder, IREE_SV("owner"), &name));
    loom_symbol_id_t symbol;
    IREE_ASSERT_OK(loom_module_add_symbol(module_, name, &symbol));
    loom_string_id_t descriptor_set;
    IREE_ASSERT_OK(loom_builder_intern_string(
        &builder, target_.descriptor_set_key, &descriptor_set));
    IREE_ASSERT_OK(loom_low_func_def_build(
        &builder, 0, /*visibility=*/0, /*retain=*/0, /*cc=*/0,
        /*effect_contract=*/0, /*temperature=*/0, /*inline_policy=*/0,
        /*allocation=*/0,
        /*schedule=*/0, descriptor_set, /*target=*/{}, /*abi=*/0, {}, {},
        LOOM_STRING_ID_INVALID, {}, loom_symbol_ref_t{0, symbol},
        /*arg_types=*/nullptr, /*arg_types_count=*/0,
        /*signature_flags=*/iree_const_byte_span_empty(),
        /*result_types=*/nullptr, /*result_count=*/0,
        /*tied_results=*/nullptr, /*tied_result_count=*/0,
        loom_parameterized_attr_array_empty(),
        /*predicates=*/nullptr, /*predicates_count=*/0, LOOM_LOCATION_UNKNOWN,
        &function_op_));
    loom_builder_enter_region(&builder, function_op_,
                              loom_low_func_def_body(function_op_));
    loom_op_t* return_op = nullptr;
    IREE_ASSERT_OK(loom_low_return_build(&builder, nullptr, 0,
                                         LOOM_LOCATION_UNKNOWN, &return_op));
  }

  void TearDown() override {
    iree_arena_deinitialize(&arena_);
    loom_module_free(module_);
    loom_context_deinitialize(&context_);
    iree_arena_block_pool_deinitialize(&block_pool_);
  }

  uint16_t RegisterClassId(iree_string_view_t name) const {
    uint16_t reg_class_id = LOOM_LOW_REG_CLASS_NONE;
    EXPECT_TRUE(loom_low_descriptor_set_lookup_register_class(
        target_.descriptor_set, name, &reg_class_id, nullptr));
    return reg_class_id;
  }

  // Reusable blocks for native constraint data and diagnostic ownership.
  iree_arena_block_pool_t block_pool_;
  // Owns resolved constraints and indexes.
  iree_arena_allocator_t arena_;
  // Registered Low operations used by the diagnostic owner.
  loom_context_t context_;
  // Owns function and value identities used by the constraints.
  loom_module_t* module_ = nullptr;
  // Empty Low function anchoring diagnostics, not an allocator input program.
  loom_op_t* function_op_ = nullptr;
  // Complete synthetic target facts borrowed by |target_|.
  loom_target_facts_t target_facts_ = {};
  // Resolved target whose register contract is under test.
  loom_low_resolved_target_t target_ = {};
};

TEST_F(LowAllocationTargetConstraintsTest, RejectsUnknownBudgetClass) {
  const loom_low_allocation_budget_t budgets[] = {
      {IREE_SV("test.i32"), 7},
      {IREE_SV("test.missing"), 1},
      {IREE_SV("test.phys"), 8},
  };
  DiagnosticCapture capture = {};
  const iree_diagnostic_emitter_t emitter = {CaptureDiagnostic, &capture};
  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module_, function_op_, &target_, budgets, IREE_ARRAYSIZE(budgets),
      /*reserved_ranges=*/nullptr, /*reserved_range_count=*/0, emitter, &arena_,
      &constraints));

  EXPECT_EQ(capture.error, LOOM_ERR_BACKEND_023);
  EXPECT_EQ(capture.op, function_op_);
  EXPECT_EQ(capture.count, 1u);
  EXPECT_EQ(constraints.error_count, 1u);
  ASSERT_EQ(constraints.budget_count, 2u);
  EXPECT_EQ(constraints.budgets[0].descriptor_reg_class_id,
            RegisterClassId(IREE_SV("test.i32")));
  EXPECT_EQ(constraints.budgets[0].max_units, 7u);
  EXPECT_EQ(constraints.budgets[1].descriptor_reg_class_id,
            RegisterClassId(IREE_SV("test.phys")));
  EXPECT_EQ(constraints.budgets[1].max_units, 8u);
}

TEST_F(LowAllocationTargetConstraintsTest, RejectsDuplicateBudgetBanks) {
  const iree_string_view_t classes[][2] = {
      {IREE_SV("test.i32"), IREE_SV("test.i32")},
      {IREE_SV("test.alias32"), IREE_SV("test.alias64")},
      {IREE_SV("test.alias64"), IREE_SV("test.alias32")},
      {IREE_SV("test.explicit32"), IREE_SV("test.spillable.explicit32")},
      {IREE_SV("test.spillable.explicit32"), IREE_SV("test.explicit32")},
  };
  for (const auto& pair : classes) {
    SCOPED_TRACE(pair[0].data);
    const loom_low_allocation_budget_t budgets[] = {{pair[0], 1}, {pair[1], 2}};
    DiagnosticCapture capture = {};
    const iree_diagnostic_emitter_t emitter = {CaptureDiagnostic, &capture};
    loom_low_allocation_target_constraints_t constraints = {};
    IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
        module_, function_op_, &target_, budgets, IREE_ARRAYSIZE(budgets),
        /*reserved_ranges=*/nullptr, /*reserved_range_count=*/0, emitter,
        &arena_, &constraints));

    EXPECT_EQ(capture.error, LOOM_ERR_BACKEND_024);
    EXPECT_EQ(capture.op, function_op_);
    EXPECT_EQ(capture.count, 1u);
    EXPECT_EQ(constraints.error_count, 1u);
    ASSERT_EQ(constraints.budget_count, 1u);
    EXPECT_EQ(constraints.budgets[0].descriptor_reg_class_id,
              RegisterClassId(pair[0]));
    EXPECT_EQ(constraints.budgets[0].max_units, 1u);
    for (const auto& name : pair) {
      loom_low_allocation_class_capacity_t capacity = {};
      IREE_ASSERT_OK(loom_low_allocation_target_constraints_reg_class_capacity(
          &constraints, RegisterClassId(name), &capacity));
      EXPECT_TRUE(capacity.is_bounded);
      EXPECT_EQ(capacity.max_units, 1u);
    }
  }
}

TEST_F(LowAllocationTargetConstraintsTest, ClampsBudgetToDescriptorCapacity) {
  loom_low_allocation_budget_t budget = {
      .register_class = IREE_SV("test.phys"),
      .max_units = 64,
  };

  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module_, function_op_, &target_, &budget, /*budget_count=*/1,
      /*reserved_ranges=*/nullptr, /*reserved_range_count=*/0,
      /*emitter=*/iree_diagnostic_emitter_t{}, &arena_, &constraints));

  loom_low_allocation_class_capacity_t capacity = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_reg_class_capacity(
      &constraints, RegisterClassId(IREE_SV("test.phys")), &capacity));
  EXPECT_TRUE(capacity.is_bounded);
  EXPECT_TRUE(capacity.is_spillable);
  EXPECT_EQ(capacity.max_units, 32u);
  EXPECT_EQ(capacity.location_kind,
            LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER);
}

TEST_F(LowAllocationTargetConstraintsTest, AppliesBudgetToUnboundedClass) {
  loom_low_allocation_budget_t budget = {
      .register_class = IREE_SV("test.i32"),
      .max_units = 7,
  };

  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module_, function_op_, &target_, &budget, /*budget_count=*/1,
      /*reserved_ranges=*/nullptr, /*reserved_range_count=*/0,
      /*emitter=*/iree_diagnostic_emitter_t{}, &arena_, &constraints));

  loom_low_allocation_class_capacity_t capacity = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_reg_class_capacity(
      &constraints, RegisterClassId(IREE_SV("test.i32")), &capacity));
  EXPECT_TRUE(capacity.is_bounded);
  EXPECT_EQ(capacity.max_units, 7u);
}

TEST_F(LowAllocationTargetConstraintsTest, OperandLimitMustNarrowTheBudget) {
  const iree_string_view_t class_name = IREE_SV("test.phys");
  const loom_low_allocation_budget_t budget = {class_name, 8};
  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module_, function_op_, &target_, &budget, 1, nullptr, 0, {}, &arena_,
      &constraints));
  loom_liveness_interval_t interval = {};
  interval.value_class.type_kind = LOOM_TYPE_REGISTER;
  interval.value_class.register_descriptor_set_stable_id =
      target_.descriptor_set->stable_id;
  interval.value_class.register_class_id = RegisterClassId(class_name);
  interval.unit_count = 1;
  loom_liveness_analysis_t liveness = {
      .intervals = &interval,
      .interval_count = 1,
  };
  loom_low_placement_operand_constraints_t operand = {};
  loom_low_placement_table_t placement = {
      .operand_constraints_by_interval = &operand,
  };
  for (uint16_t limit : {4, 8, 16, 0}) {
    SCOPED_TRACE(limit);
    operand.addressable_unit_count = limit;
    loom_low_allocation_class_capacity_t capacity = {};
    IREE_ASSERT_OK(loom_low_allocation_target_constraints_interval_capacity(
        &constraints, &liveness, &placement, &interval, &capacity));
    EXPECT_TRUE(capacity.is_bounded);
    EXPECT_EQ(capacity.is_operand_limited, limit == 4);
    EXPECT_EQ(capacity.max_units, limit == 4 ? 4u : 8u);
  }
}

TEST_F(LowAllocationTargetConstraintsTest,
       PrefixPackingRequiresUniformPressureOnOneLinearBank) {
  const auto& descriptors = *target_.descriptor_set;
  const auto& linear =
      descriptors.reg_classes[RegisterClassId(IREE_SV("test.phys"))];
  const loom_low_reg_class_t classes[] = {
      linear,
      linear,
      descriptors
          .reg_classes[RegisterClassId(IREE_SV("test.pressure.alias32"))],
      descriptors.reg_classes[RegisterClassId(IREE_SV("test.explicit32"))],
      descriptors.reg_classes[RegisterClassId(IREE_SV("test.i32"))],
      descriptors
          .reg_classes[RegisterClassId(IREE_SV("test.pressure.alias64"))]};
  const loom_low_descriptor_set_t banks = {
      .reg_classes = classes,
      .reg_class_count = IREE_ARRAYSIZE(classes),
  };
  auto capacity = [](uint16_t id, uint16_t units, bool limited = true) {
    return loom_low_allocation_class_capacity_t{
        .descriptor_reg_class_id = id,
        .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
        .max_units = units,
        .is_bounded = true,
        .is_operand_limited = limited,
    };
  };
  auto common = [&](auto first, auto second) {
    loom_low_allocation_register_prefix_t prefix = {};
    // Once two misses disagree, later misses cannot restore the preference.
    for (auto miss : {first, second, first}) {
      loom_low_allocation_register_prefix_record_miss(&banks, &miss, &prefix);
    }
    return prefix.unit_count;
  };
  const auto narrow = capacity(0, 2);
  EXPECT_EQ(common(narrow, narrow), 2);
  for (auto other : {capacity(0, 1), capacity(1, 2), capacity(0, 32, false)}) {
    EXPECT_EQ(common(narrow, other), 0);
    EXPECT_EQ(common(other, narrow), 0);
  }
  auto virtual_class = capacity(4, 2);
  virtual_class.location_kind = LOOM_LOW_ALLOCATION_LOCATION_TARGET_ID;
  EXPECT_EQ(common(capacity(2, 2), capacity(5, 2)), 2);
  EXPECT_EQ(common(capacity(2, 2), capacity(5, 1)), 0);
  EXPECT_EQ(common(capacity(2, 2), narrow), 0);
  for (auto other : {capacity(3, 2), virtual_class}) {
    EXPECT_EQ(common(other, other), 0);
  }
}

TEST_F(LowAllocationTargetConstraintsTest,
       ExplicitBudgetsRemainWithinTargetBanks) {
  const uint16_t first_id = RegisterClassId(IREE_SV("test.explicit32"));
  const uint16_t second_id =
      RegisterClassId(IREE_SV("test.spillable.explicit32"));
  loom_low_descriptor_set_t descriptor_set = *target_.descriptor_set;
  std::vector<loom_low_reg_class_t> reg_classes(
      descriptor_set.reg_classes,
      descriptor_set.reg_classes + descriptor_set.reg_class_count);
  reg_classes[first_id].target_bank_id = 1;
  reg_classes[second_id].target_bank_id = 2;
  descriptor_set.reg_classes = reg_classes.data();
  target_.descriptor_set = &descriptor_set;

  const loom_low_allocation_budget_t budgets[] = {
      {IREE_SV("test.explicit32"), 2},
      {IREE_SV("test.spillable.explicit32"), 3},
  };
  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module_, function_op_, &target_, budgets, IREE_ARRAYSIZE(budgets),
      /*reserved_ranges=*/nullptr, /*reserved_range_count=*/0,
      /*emitter=*/iree_diagnostic_emitter_t{}, &arena_, &constraints));

  loom_low_allocation_class_capacity_t capacity = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_reg_class_capacity(
      &constraints, first_id, &capacity));
  EXPECT_EQ(capacity.max_units, 2u);
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_reg_class_capacity(
      &constraints, second_id, &capacity));
  EXPECT_EQ(capacity.max_units, 3u);
}

TEST_F(LowAllocationTargetConstraintsTest,
       LocationCapacityUsesCandidateExtent) {
  const struct {
    // Canonical target register representation being queried.
    const char* class_name;
    // Linear location, physical view ID, or candidate-range start.
    uint32_t location_base;
    // Number of allocation units in the location.
    uint32_t location_count;
    // Smallest budget containing every candidate used by this location.
    uint32_t minimum_capacity;
  } cases[] = {
      {"test.i32", 0, 1, 1},
      {"test.i32", 1, 2, 3},
      {"test.phys", 0, 1, 1},
      {"test.phys", 1, 2, 3},
      {"test.explicit32", 0, 1, 1},
      {"test.explicit32", 1, 1, 2},
      {"test.explicit32", 2, 1, 3},
      {"test.explicit32", 3, 1, 4},
      // l0={r0,r2}, l1={r1,r3}, and q0={r0,r1,r2,r3}. View IDs
      // are not candidate ordinals or the start of a linear range.
      {"test.explicit32", 4, 2, 3},
      {"test.explicit32", 5, 2, 4},
      {"test.explicit32", 6, 4, 4},
      // This class's locations are contiguous candidate ordinals, despite
      // its physical register names being ordered r1,r0,r3,r2.
      {"test.explicit_range32", 0, 2, 2},
      {"test.explicit_range32", 1, 2, 3},
      {"test.explicit_range32", 2, 2, 4},
  };
  for (const auto& test_case : cases) {
    SCOPED_TRACE(test_case.class_name);
    SCOPED_TRACE(test_case.location_base);
    const auto class_name = iree_make_cstring_view(test_case.class_name);
    for (uint32_t units = 0; units <= 5; ++units) {
      SCOPED_TRACE(units);
      // The last iteration uses the descriptor's natural capacity, including
      // the unbounded virtual class; the others restrict it to zero-four.
      const bool has_budget = units < 5;
      const loom_low_allocation_budget_t budget = {class_name, units};
      loom_low_allocation_target_constraints_t constraints = {};
      IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
          module_, function_op_, &target_, &budget, has_budget ? 1 : 0,
          /*reserved_ranges=*/nullptr, /*reserved_range_count=*/0, {}, &arena_,
          &constraints));
      ASSERT_EQ(constraints.error_count, 0u);
      loom_low_allocation_class_capacity_t capacity = {};
      IREE_ASSERT_OK(loom_low_allocation_target_constraints_reg_class_capacity(
          &constraints, RegisterClassId(class_name), &capacity));
      EXPECT_EQ(
          loom_low_allocation_target_constraints_location_range_fits_capacity(
              target_.descriptor_set, &capacity, capacity.location_kind,
              test_case.location_base, test_case.location_count),
          !has_budget || units >= test_case.minimum_capacity);
    }
  }
}

TEST_F(LowAllocationTargetConstraintsTest,
       SchedulableCapacityExcludesReservedAliasRanges) {
  const loom_low_allocation_budget_t budget = {
      .register_class = IREE_SV("test.pressure.alias32"),
      .max_units = 7,
  };
  const loom_low_allocation_reserved_range_t reserved_ranges[] = {
      {IREE_SV("test.pressure.alias64"),
       LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, 1, 2},
      {IREE_SV("test.pressure.alias32"),
       LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, 5, 1},
  };
  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module_, function_op_, &target_, &budget, /*budget_count=*/1,
      reserved_ranges, IREE_ARRAYSIZE(reserved_ranges), {}, &arena_,
      &constraints));

  EXPECT_EQ(
      loom_low_allocation_target_constraints_reg_class_schedulable_unit_capacity(
          &constraints, RegisterClassId(IREE_SV("test.pressure.alias32"))),
      4u);
  EXPECT_EQ(
      loom_low_allocation_target_constraints_reg_class_schedulable_unit_capacity(
          &constraints, RegisterClassId(IREE_SV("test.pressure.alias64"))),
      4u);
}

TEST_F(LowAllocationTargetConstraintsTest,
       CallCapacityUnionsReservationsAndAliasClobbers) {
  const loom_low_allocation_reserved_range_t reservation = {
      IREE_SV("test.pressure.alias32"),
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, 1, 2};
  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module_, function_op_, &target_, /*budgets=*/nullptr,
      /*budget_count=*/0, &reservation, /*reserved_range_count=*/1, {}, &arena_,
      &constraints));

  const loom_low_call_clobber_t common_clobbers[] = {
      {RegisterClassId(IREE_SV("test.pressure.alias64")), 2, 3},
      {RegisterClassId(IREE_SV("test.pressure.alias64")), 9, 1},
  };
  const loom_low_call_clobber_t callee_clobber = {
      RegisterClassId(IREE_SV("test.pressure.alias32")), 4, 2};
  const uint16_t reg_class_id =
      RegisterClassId(IREE_SV("test.pressure.alias32"));
  EXPECT_EQ(
      loom_low_allocation_target_constraints_reg_class_schedulable_unit_capacity(
          &constraints, reg_class_id),
      6u);
  EXPECT_EQ(
      loom_low_allocation_target_constraints_reg_class_call_preserved_unit_capacity(
          &constraints, reg_class_id,
          loom_low_call_clobber_list_t{common_clobbers,
                                       IREE_ARRAYSIZE(common_clobbers)},
          loom_low_call_clobber_list_t{&callee_clobber, 1}),
      3u);
}

TEST_F(LowAllocationTargetConstraintsTest,
       ExplicitCallCapacityUsesSharedPhysicalStorage) {
  const uint16_t explicit_id = RegisterClassId(IREE_SV("test.explicit32"));
  const uint16_t spillable_id =
      RegisterClassId(IREE_SV("test.spillable.explicit32"));
  const uint16_t fixed_r2_id = RegisterClassId(IREE_SV("test.fixed.r2"));
  const loom_low_descriptor_set_t* descriptor_set = target_.descriptor_set;
  const uint32_t r0 = loom_low_descriptor_set_physical_register_candidate(
      descriptor_set, explicit_id, 0);
  const uint32_t r1 = loom_low_descriptor_set_physical_register_candidate(
      descriptor_set, explicit_id, 1);
  const uint32_t r2 = loom_low_descriptor_set_physical_register_candidate(
      descriptor_set, explicit_id, 2);
  const loom_low_allocation_reserved_range_t reservation = {
      IREE_SV("test.explicit32"),
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, r0, 1};
  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module_, function_op_, &target_, /*budgets=*/nullptr,
      /*budget_count=*/0, &reservation, /*reserved_range_count=*/1, {}, &arena_,
      &constraints));

  const loom_low_call_clobber_t common_clobber = {spillable_id, r1, 1};
  // The assignment uses candidate zero, but the clobber names r2 itself.
  const loom_low_call_clobber_t callee_clobber = {fixed_r2_id, r2, 1};
  EXPECT_EQ(
      loom_low_allocation_target_constraints_reg_class_call_preserved_unit_capacity(
          &constraints, explicit_id,
          loom_low_call_clobber_list_t{&common_clobber, 1},
          loom_low_call_clobber_list_t{&callee_clobber, 1}),
      1u);
}

TEST_F(LowAllocationTargetConstraintsTest,
       LinearCapacityDoesNotWalkLargeBudgets) {
  const loom_low_allocation_budget_t budget = {
      .register_class = IREE_SV("test.i32"),
      .max_units = UINT32_MAX - 1,
  };
  const loom_low_allocation_reserved_range_t reservation = {
      IREE_SV("test.i32"), LOOM_LOW_ALLOCATION_LOCATION_TARGET_ID, 5, 2};
  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module_, function_op_, &target_, &budget, /*budget_count=*/1,
      &reservation, /*reserved_range_count=*/1, {}, &arena_, &constraints));

  EXPECT_EQ(
      loom_low_allocation_target_constraints_reg_class_schedulable_unit_capacity(
          &constraints, RegisterClassId(IREE_SV("test.i32"))),
      UINT32_MAX - 3);
}

TEST_F(LowAllocationTargetConstraintsTest,
       MoveFailureRetainsDescriptorClassIdentity) {
  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module_, function_op_, &target_, nullptr, 0, nullptr, 0, {}, &arena_,
      &constraints));
  const uint16_t reg_class_id = RegisterClassId(IREE_SV("test.phys"));
  loom_low_allocation_target_constraints_record_move_failure(
      &constraints, function_op_, reg_class_id, 2, 3,
      IREE_SV("parallel-move-no-scratch-unit"));

  EXPECT_EQ(constraints.error_count, 1u);
  EXPECT_EQ(constraints.failure.op, function_op_);
  EXPECT_EQ(constraints.failure.value_id, LOOM_VALUE_ID_INVALID);
  EXPECT_EQ(constraints.failure.descriptor_reg_class_id, reg_class_id);
  EXPECT_EQ(constraints.failure.value_class.type_kind, LOOM_TYPE_REGISTER);
  EXPECT_EQ(constraints.failure.value_class.register_class_id, reg_class_id);
  EXPECT_EQ(constraints.failure.value_class.register_descriptor_set_stable_id,
            target_.descriptor_set->stable_id);
  EXPECT_EQ(constraints.failure.budget_units, 2u);
  EXPECT_EQ(constraints.failure.required_unit_count, 3u);
}

TEST_F(LowAllocationTargetConstraintsTest, ReferenceSpillingIsTargetDeclared) {
  const uint16_t reg_class_id = RegisterClassId(IREE_SV("test.i32"));
  loom_low_descriptor_set_t descriptor_set = *target_.descriptor_set;
  std::vector<loom_low_reg_class_t> reg_classes(
      descriptor_set.reg_classes,
      descriptor_set.reg_classes + descriptor_set.reg_class_count);
  reg_classes[reg_class_id].flags |= LOOM_LOW_REG_CLASS_FLAG_REFERENCE;
  descriptor_set.reg_classes = reg_classes.data();
  target_.descriptor_set = &descriptor_set;

  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module_, function_op_, &target_, /*budgets=*/nullptr,
      /*budget_count=*/0, /*reserved_ranges=*/nullptr,
      /*reserved_range_count=*/0, /*emitter=*/iree_diagnostic_emitter_t{},
      &arena_, &constraints));

  loom_low_allocation_class_capacity_t capacity = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_reg_class_capacity(
      &constraints, reg_class_id, &capacity));
  EXPECT_TRUE(capacity.is_spillable);

  reg_classes[reg_class_id].flags |= LOOM_LOW_REG_CLASS_FLAG_UNSPILLABLE;
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_reg_class_capacity(
      &constraints, reg_class_id, &capacity));
  EXPECT_FALSE(capacity.is_spillable);
}

TEST_F(LowAllocationTargetConstraintsTest,
       ValidatesAllocatableAndFixedLocationWindowsSeparately) {
  loom_low_allocation_budget_t budget = {
      .register_class = IREE_SV("test.phys"),
      .max_units = 16,
  };

  DiagnosticCapture capture = {};
  const iree_diagnostic_emitter_t emitter = {
      .fn = CaptureDiagnostic,
      .user_data = &capture,
  };
  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module_, function_op_, &target_, &budget, /*budget_count=*/1,
      /*reserved_ranges=*/nullptr, /*reserved_range_count=*/0, emitter, &arena_,
      &constraints));

  const uint16_t reg_class_id = RegisterClassId(IREE_SV("test.phys"));
  bool valid = false;
  IREE_ASSERT_OK(
      loom_low_allocation_target_constraints_validate_register_location_capacity(
          &constraints, reg_class_id,
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
          /*location_base=*/15, /*location_count=*/1, IREE_SV("test"),
          function_op_, &valid));
  EXPECT_TRUE(valid);

  IREE_ASSERT_OK(
      loom_low_allocation_target_constraints_validate_register_location_capacity(
          &constraints, reg_class_id,
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
          /*location_base=*/20, /*location_count=*/1, IREE_SV("test"),
          function_op_, &valid));
  EXPECT_FALSE(valid);

  IREE_ASSERT_OK(
      loom_low_allocation_target_constraints_validate_register_location_capacity(
          &constraints, reg_class_id,
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
          /*location_base=*/32, /*location_count=*/8, IREE_SV("test"),
          function_op_, &valid));
  EXPECT_TRUE(valid);

  IREE_ASSERT_OK(
      loom_low_allocation_target_constraints_validate_register_location_capacity(
          &constraints, reg_class_id,
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
          /*location_base=*/31, /*location_count=*/2, IREE_SV("test"),
          function_op_, &valid));
  EXPECT_FALSE(valid);

  IREE_ASSERT_OK(
      loom_low_allocation_target_constraints_validate_register_location_capacity(
          &constraints, reg_class_id,
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
          /*location_base=*/40, /*location_count=*/1, IREE_SV("test"),
          function_op_, &valid));
  EXPECT_FALSE(valid);
  EXPECT_EQ(capture.count, 3u);
  EXPECT_EQ(capture.error, LOOM_ERR_BACKEND_022);
  EXPECT_EQ(capture.op, function_op_);
  EXPECT_EQ(constraints.error_count, 3u);
  ASSERT_EQ(capture.parameters.size(), 10u);
  EXPECT_TRUE(
      iree_string_view_equal(capture.parameters[4].string, IREE_SV("test")));
  EXPECT_TRUE(iree_string_view_equal(capture.parameters[5].string,
                                     IREE_SV("test.phys")));
  EXPECT_EQ(capture.parameters[6].u32, 40u);  // Location base.
  EXPECT_EQ(capture.parameters[7].u32, 1u);   // Location count.
  EXPECT_EQ(capture.parameters[8].u64, 41u);  // Exclusive end.
  EXPECT_EQ(capture.parameters[9].u32, 16u);  // Allocatable budget.
}

TEST_F(LowAllocationTargetConstraintsTest,
       ArchitecturalReservationSurvivesNarrowerAllocationBudget) {
  // Linear and explicit physical classes both reserve architectural state
  // outside the candidate window available to ordinary values.
  const iree_string_view_t class_names[] = {IREE_SV("test.phys"),
                                            IREE_SV("test.explicit32")};
  for (iree_string_view_t class_name : class_names) {
    const uint16_t class_id = RegisterClassId(class_name);
    const auto* descriptor_set = target_.descriptor_set;
    const auto* reg_class = &descriptor_set->reg_classes[class_id];
    const uint32_t reserved_location =
        loom_low_reg_class_uses_explicit_physical_registers(reg_class)
            ? loom_low_descriptor_set_physical_register_candidate(
                  descriptor_set, class_id, /*ordinal=*/2)
            : 6;
    const loom_low_allocation_budget_t budget = {class_name, 2};
    const loom_low_allocation_reserved_range_t reservation = {
        class_name, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
        reserved_location, 1};
    DiagnosticCapture capture = {};
    const iree_diagnostic_emitter_t emitter = {CaptureDiagnostic, &capture};
    loom_low_allocation_target_constraints_t constraints = {};
    IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
        module_, function_op_, &target_, &budget, /*budget_count=*/1,
        &reservation, /*reserved_range_count=*/1, emitter, &arena_,
        &constraints));
    EXPECT_EQ(capture.count, 0u);
    ASSERT_EQ(constraints.error_count, 0u);
    ASSERT_EQ(constraints.reserved_range_count, 1u);
    EXPECT_EQ(constraints.reserved_ranges[0].location_base, reserved_location);

    loom_low_allocation_class_capacity_t capacity = {};
    IREE_ASSERT_OK(loom_low_allocation_target_constraints_reg_class_capacity(
        &constraints, class_id, &capacity));
    EXPECT_EQ(capacity.max_units, 2u);
    EXPECT_FALSE(
        loom_low_allocation_target_constraints_location_range_fits_capacity(
            descriptor_set, &capacity,
            LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, reserved_location,
            /*location_count=*/1));
  }
}

TEST_F(LowAllocationTargetConstraintsTest,
       ReportsOverlappingReservedRangesAsDiagnostic) {
  loom_low_allocation_reserved_range_t reserved_ranges[2] = {};
  reserved_ranges[0].register_class = IREE_SV("test.phys");
  reserved_ranges[0].location_kind =
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER;
  reserved_ranges[0].location_base = 4;
  reserved_ranges[0].location_count = 4;
  reserved_ranges[1].register_class = IREE_SV("test.phys");
  reserved_ranges[1].location_kind =
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER;
  reserved_ranges[1].location_base = 7;
  reserved_ranges[1].location_count = 2;

  DiagnosticCapture capture = {};
  const iree_diagnostic_emitter_t emitter = {
      .fn = CaptureDiagnostic,
      .user_data = &capture,
  };
  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module_, function_op_, &target_, /*budgets=*/nullptr,
      /*budget_count=*/0, reserved_ranges, IREE_ARRAYSIZE(reserved_ranges),
      emitter, &arena_, &constraints));
  EXPECT_EQ(constraints.error_count, 1u);
  EXPECT_EQ(constraints.reserved_range_count, 1u);
  EXPECT_EQ(capture.count, 1u);
  EXPECT_EQ(capture.error, LOOM_ERR_BACKEND_031);
}

TEST_F(LowAllocationTargetConstraintsTest,
       SearchLimitIncludesAssignmentsAndReservedRanges) {
  loom_low_allocation_reserved_range_t reserved_range = {
      .register_class = IREE_SV("test.phys"),
      .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      .location_base = 10,
      .location_count = 2,
  };

  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module_, function_op_, &target_, /*budgets=*/nullptr,
      /*budget_count=*/0, &reserved_range, /*reserved_range_count=*/1,
      /*emitter=*/iree_diagnostic_emitter_t{}, &arena_, &constraints));

  const uint16_t phys_reg_class_id = RegisterClassId(IREE_SV("test.phys"));
  loom_low_allocation_target_constraints_record_location_extent(
      &constraints, phys_reg_class_id,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/4,
      /*location_count=*/3);

  EXPECT_EQ(
      loom_low_allocation_target_constraints_assigned_location_search_limit(
          &constraints, phys_reg_class_id,
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER),
      12u);
}

TEST_F(LowAllocationTargetConstraintsTest,
       PhysicalExtentsSeparateAbiFixedLocationWindow) {
  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module_, function_op_, &target_, /*budgets=*/nullptr,
      /*budget_count=*/0, /*reserved_ranges=*/nullptr,
      /*reserved_range_count=*/0, /*emitter=*/iree_diagnostic_emitter_t{},
      &arena_, &constraints));

  const uint16_t reg_class_id = RegisterClassId(IREE_SV("test.phys"));
  loom_low_allocation_target_constraints_record_location_extent(
      &constraints, reg_class_id,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/5,
      /*location_count=*/1);
  loom_low_allocation_target_constraints_record_location_extent(
      &constraints, reg_class_id,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/32,
      /*location_count=*/8);

  EXPECT_EQ(
      loom_low_allocation_target_constraints_assigned_location_search_limit(
          &constraints, reg_class_id,
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER),
      6u);
  EXPECT_EQ(constraints.max_assigned_location_end_by_reg_class[reg_class_id],
            6u);
  EXPECT_EQ(constraints.max_fixed_location_end_by_reg_class[reg_class_id], 40u);
}

TEST_F(LowAllocationTargetConstraintsTest,
       PhysicalExtentsIncludeMoveScratchLocations) {
  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module_, function_op_, &target_, /*budgets=*/nullptr,
      /*budget_count=*/0, /*reserved_ranges=*/nullptr,
      /*reserved_range_count=*/0, /*emitter=*/iree_diagnostic_emitter_t{},
      &arena_, &constraints));

  const uint16_t reg_class_id = RegisterClassId(IREE_SV("test.phys"));
  loom_low_allocation_target_constraints_record_location_extent(
      &constraints, reg_class_id,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/0,
      /*location_count=*/4);
  loom_low_allocation_target_constraints_record_location_extent(
      &constraints, reg_class_id,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/4,
      /*location_count=*/1);

  EXPECT_EQ(
      loom_low_allocation_target_constraints_assigned_location_search_limit(
          &constraints, reg_class_id,
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER),
      5u);
}

TEST_F(LowAllocationTargetConstraintsTest,
       ReservedRangesConflictAcrossAliasedClasses) {
  loom_low_allocation_reserved_range_t reserved_range = {
      .register_class = IREE_SV("test.pressure.alias32"),
      .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      .location_base = 2,
      .location_count = 2,
  };

  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module_, function_op_, &target_, /*budgets=*/nullptr,
      /*budget_count=*/0, &reserved_range, /*reserved_range_count=*/1,
      /*emitter=*/iree_diagnostic_emitter_t{}, &arena_, &constraints));

  EXPECT_TRUE(loom_low_allocation_target_constraints_reserved_range_conflicts(
      &constraints, RegisterClassId(IREE_SV("test.pressure.alias64")),
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/3,
      /*location_count=*/1));
  EXPECT_EQ(
      loom_low_allocation_target_constraints_assigned_location_search_limit(
          &constraints, RegisterClassId(IREE_SV("test.pressure.alias64")),
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER),
      4u);

  loom_low_allocation_assignment_t candidate = {
      .value_id = LOOM_VALUE_ID_INVALID,
      .descriptor_reg_class_id =
          RegisterClassId(IREE_SV("test.pressure.alias64")),
      .unit_count = 1,
      .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      .location_count = 1,
  };
  ASSERT_TRUE(
      loom_low_allocation_target_constraints_can_order_reserved_candidate(
          &constraints, &candidate));
  uint32_t location = UINT32_MAX;
  EXPECT_TRUE(
      loom_low_allocation_target_constraints_find_next_unreserved_location(
          &constraints, &candidate, /*minimum_base=*/2, /*maximum_base=*/7,
          &location));
  EXPECT_EQ(location, 4u);
  EXPECT_TRUE(
      loom_low_allocation_target_constraints_find_previous_unreserved_location(
          &constraints, &candidate, /*minimum_base=*/0, /*maximum_base=*/3,
          &location));
  EXPECT_EQ(location, 1u);
}

TEST_F(LowAllocationTargetConstraintsTest,
       OrderedReservationQueriesMatchAuthoritativeConflicts) {
  const loom_low_allocation_reserved_range_t reserved_ranges[] = {
      {IREE_SV("test.i32"), LOOM_LOW_ALLOCATION_LOCATION_TARGET_ID, 12, 3},
      {IREE_SV("test.i32"), LOOM_LOW_ALLOCATION_LOCATION_TARGET_ID, 2, 2},
      {IREE_SV("test.i32"), LOOM_LOW_ALLOCATION_LOCATION_TARGET_ID, 20, 1},
      {IREE_SV("test.i32"), LOOM_LOW_ALLOCATION_LOCATION_TARGET_ID, 8, 4},
      {IREE_SV("test.i32"), LOOM_LOW_ALLOCATION_LOCATION_TARGET_ID, 0, 2},
  };
  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module_, function_op_, &target_, /*budgets=*/nullptr,
      /*budget_count=*/0, reserved_ranges, IREE_ARRAYSIZE(reserved_ranges),
      /*emitter=*/iree_diagnostic_emitter_t{}, &arena_, &constraints));
  ASSERT_EQ(constraints.error_count, 0u);
  ASSERT_EQ(constraints.reserved_range_count, IREE_ARRAYSIZE(reserved_ranges));

  loom_low_allocation_assignment_t candidate = {
      .value_id = LOOM_VALUE_ID_INVALID,
      .descriptor_reg_class_id = RegisterClassId(IREE_SV("test.i32")),
      .unit_count = 1,
      .location_kind = LOOM_LOW_ALLOCATION_LOCATION_TARGET_ID,
      .location_count = 1,
  };
  ASSERT_TRUE(
      loom_low_allocation_target_constraints_can_order_reserved_candidate(
          &constraints, &candidate));

  constexpr uint32_t kLocationCount = 24;
  bool occupied[kLocationCount] = {};
  for (const auto& reserved_range : reserved_ranges) {
    for (uint32_t location = reserved_range.location_base;
         location <
         reserved_range.location_base + reserved_range.location_count;
         ++location) {
      occupied[location] = true;
    }
  }
  for (uint32_t location = 0; location < kLocationCount; ++location) {
    EXPECT_EQ(loom_low_allocation_target_constraints_reserved_range_conflicts(
                  &constraints, candidate.descriptor_reg_class_id,
                  candidate.location_kind, location, /*location_count=*/1),
              occupied[location]);
  }
  for (uint32_t location = 0; location < kLocationCount; ++location) {
    for (uint32_t location_count = 1;
         location_count <= kLocationCount - location; ++location_count) {
      bool expected_conflict = false;
      for (uint32_t offset = 0; offset < location_count; ++offset) {
        expected_conflict |= occupied[location + offset];
      }
      EXPECT_EQ(loom_low_allocation_target_constraints_reserved_range_conflicts(
                    &constraints, candidate.descriptor_reg_class_id,
                    candidate.location_kind, location, location_count),
                expected_conflict)
          << "candidate [" << location << ", " << location + location_count
          << ")";
    }
  }
  for (uint32_t minimum = 0; minimum < kLocationCount; ++minimum) {
    for (uint32_t maximum = minimum; maximum < kLocationCount; ++maximum) {
      uint32_t expected_next = minimum;
      while (expected_next <= maximum && occupied[expected_next]) {
        ++expected_next;
      }
      uint32_t actual = UINT32_MAX;
      const bool found_next =
          loom_low_allocation_target_constraints_find_next_unreserved_location(
              &constraints, &candidate, minimum, maximum, &actual);
      EXPECT_EQ(found_next, expected_next <= maximum)
          << "range [" << minimum << ", " << maximum << "]";
      if (found_next) {
        EXPECT_EQ(actual, expected_next)
            << "range [" << minimum << ", " << maximum << "]";
      }

      uint32_t expected_previous = maximum;
      while (expected_previous >= minimum && occupied[expected_previous]) {
        if (expected_previous == 0) {
          break;
        }
        --expected_previous;
      }
      const bool expected_previous_found =
          expected_previous >= minimum && !occupied[expected_previous];
      actual = UINT32_MAX;
      const bool found_previous =
          loom_low_allocation_target_constraints_find_previous_unreserved_location(
              &constraints, &candidate, minimum, maximum, &actual);
      EXPECT_EQ(found_previous, expected_previous_found)
          << "range [" << minimum << ", " << maximum << "]";
      if (found_previous) {
        EXPECT_EQ(actual, expected_previous)
            << "range [" << minimum << ", " << maximum << "]";
      }
    }
  }
}

TEST_F(LowAllocationTargetConstraintsTest, FixedBindingsRequireLiveRegisters) {
  const loom_type_t register_type = loom_low_register_type(
      target_.descriptor_set->stable_id, RegisterClassId(IREE_SV("test.i32")),
      /*unit_count=*/1);
  const loom_type_t types[] = {
      register_type, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX), register_type};
  loom_value_id_t values[IREE_ARRAYSIZE(types)];
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(types); ++i) {
    IREE_ASSERT_OK(loom_module_define_value(module_, types[i], &values[i]));
  }
  loom_local_value_domain_t domain = {};
  IREE_ASSERT_OK(loom_local_value_domain_acquire_for_region(
      module_, loom_low_func_def_body(function_op_), &arena_, &domain));
  for (uint32_t i = 0; i < 2; ++i) {
    loom_value_ordinal_t ordinal;
    IREE_ASSERT_OK(
        loom_local_value_domain_register_value(&domain, values[i], &ordinal));
    ASSERT_EQ(ordinal, i);
  }
  // The local register is dead; the scalar has a lifetime but no register
  // storage. The third value belongs to the module, not this local domain.
  const loom_liveness_interval_t interval = {
      .value_id = values[1],
      .start_point = 0,
      .end_point = 1,
      .block_count = 1,
      .value_class =
          {
              .type_kind = LOOM_TYPE_SCALAR,
              .element_type = LOOM_SCALAR_TYPE_INDEX,
          },
      .unit_count = 1,
      .definition_point = UINT32_MAX,
  };
  const uint32_t interval_indices[] = {UINT32_MAX, 0};
  const loom_liveness_analysis_t liveness = {
      .intervals = &interval,
      .interval_count = 1,
      .value_ids = domain.value_ids,
      .value_count = domain.value_count,
      .value_interval_indices = interval_indices,
  };
  for (loom_value_id_t value :
       {values[0], values[1], values[2], LOOM_VALUE_ID_INVALID}) {
    SCOPED_TRACE(value);
    DiagnosticCapture capture = {};
    const iree_diagnostic_emitter_t emitter = {CaptureDiagnostic, &capture};
    loom_low_allocation_target_constraints_t constraints = {};
    IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
        module_, function_op_, &target_, nullptr, 0, nullptr, 0, emitter,
        &arena_, &constraints));
    const loom_low_allocation_fixed_value_t fixed = {
        value, LOOM_LOW_ALLOCATION_LOCATION_TARGET_ID, 0, 1};
    IREE_ASSERT_OK(
        loom_low_allocation_target_constraints_resolve_fixed_locations(
            &constraints, &liveness, &domain, nullptr, nullptr, &fixed, 1,
            &arena_));
    const bool invalid_id = value == LOOM_VALUE_ID_INVALID;
    EXPECT_EQ(capture.count, 1u);
    EXPECT_EQ(capture.error,
              invalid_id ? LOOM_ERR_BACKEND_032 : LOOM_ERR_BACKEND_033);
    EXPECT_EQ(capture.op, function_op_);
    EXPECT_EQ(constraints.error_count, 1u);
    EXPECT_EQ(constraints.fixed_value_count, 0u);
    ASSERT_EQ(capture.parameters.size(), invalid_id ? 7u : 6u);
    EXPECT_EQ(capture.parameters[5].u32, value);
    if (invalid_id) {
      EXPECT_EQ(capture.parameters[4].u64, 0u);
      EXPECT_EQ(capture.parameters[6].u64, module_->values.count);
    }
  }
  loom_local_value_domain_release(&domain);
}

TEST_F(LowAllocationTargetConstraintsTest,
       FixedBindingsRequireExactUnitCounts) {
  struct BindingClass {
    // Register class defining the requested two-unit value.
    iree_string_view_t name;
    // Target coordinate space of the binding.
    loom_low_allocation_location_kind_t location_kind;
    // First linear unit, explicit aggregate view, or candidate ordinal.
    uint32_t location_base;
  };
  const BindingClass classes[] = {
      {IREE_SV("test.i32"), LOOM_LOW_ALLOCATION_LOCATION_TARGET_ID, 0},
      {IREE_SV("test.phys"), LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, 0},
      {IREE_SV("test.explicit32"),
       LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, 4},
      {IREE_SV("test.explicit_range32"),
       LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, 0},
  };
  for (const auto& binding : classes) {
    SCOPED_TRACE(binding.name.data);
    const uint16_t class_id = RegisterClassId(binding.name);
    loom_value_id_t value;
    IREE_ASSERT_OK(loom_module_define_value(
        module_,
        loom_low_register_type(target_.descriptor_set->stable_id, class_id,
                               /*unit_count=*/2),
        &value));
    loom_local_value_domain_t domain = {};
    IREE_ASSERT_OK(loom_local_value_domain_acquire_for_region(
        module_, loom_low_func_def_body(function_op_), &arena_, &domain));
    loom_value_ordinal_t ordinal;
    IREE_ASSERT_OK(
        loom_local_value_domain_register_value(&domain, value, &ordinal));
    ASSERT_EQ(ordinal, 0u);
    const loom_liveness_interval_t interval = {
        .value_id = value,
        .start_point = 0,
        .end_point = 1,
        .block_count = 1,
        .value_class =
            {
                .type_kind = LOOM_TYPE_REGISTER,
                .register_class_id = class_id,
                .register_descriptor_set_stable_id =
                    target_.descriptor_set->stable_id,
            },
        .unit_count = 2,
        .definition_point = UINT32_MAX,
    };
    uint32_t interval_index = 0;
    const loom_liveness_analysis_t liveness = {
        .intervals = &interval,
        .interval_count = 1,
        .value_ids = &value,
        .value_count = 1,
        .value_interval_indices = &interval_index,
    };
    for (uint32_t count : {0u, 1u, 2u, 3u}) {
      SCOPED_TRACE(count);
      DiagnosticCapture capture = {};
      const iree_diagnostic_emitter_t emitter = {CaptureDiagnostic, &capture};
      loom_low_allocation_target_constraints_t constraints = {};
      IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
          module_, function_op_, &target_, nullptr, 0, nullptr, 0, emitter,
          &arena_, &constraints));
      const loom_low_allocation_fixed_value_t fixed = {
          value, binding.location_kind, binding.location_base, count};
      IREE_ASSERT_OK(
          loom_low_allocation_target_constraints_resolve_fixed_locations(
              &constraints, &liveness, &domain, nullptr, nullptr, &fixed, 1,
              &arena_));
      if (count == interval.unit_count) {
        EXPECT_EQ(capture.count, 0u);
        EXPECT_EQ(constraints.error_count, 0u);
        ASSERT_EQ(constraints.fixed_value_count, 1u);
        EXPECT_EQ(constraints.fixed_values[0].assignment.location_count, count);
      } else {
        EXPECT_EQ(capture.count, 1u);
        EXPECT_EQ(capture.error, LOOM_ERR_BACKEND_034);
        EXPECT_EQ(capture.op, function_op_);
        EXPECT_EQ(constraints.error_count, 1u);
        EXPECT_EQ(constraints.fixed_value_count, 0u);
        ASSERT_EQ(capture.parameters.size(), 8u);
        EXPECT_EQ(capture.parameters[5].u32, value);
        EXPECT_EQ(capture.parameters[6].u32, interval.unit_count);
        EXPECT_EQ(capture.parameters[7].u32, count);
      }
    }
    loom_local_value_domain_release(&domain);
  }
}

TEST_F(LowAllocationTargetConstraintsTest,
       PropagatesFixedBindingsAcrossRetainedTiedOrigins) {
  loom_module_t* module = module_;
  // Placement retains one origin for the required chain 1 -> 2 -> 0,
  // independently of local value registration order. Exercise every nonempty
  // subset and ordering of explicit bindings, including an inferred origin and
  // conflicting requests after each matching prefix.
  constexpr uint32_t kValueCount = 3;
  const iree_string_view_t names[] = {IREE_SV("last"), IREE_SV("seed"),
                                      IREE_SV("first")};
  loom_value_id_t values[kValueCount];
  loom_liveness_interval_t intervals[kValueCount] = {};
  uint32_t interval_indices[] = {0, 1, 2};
  loom_low_allocation_unit_liveness_value_t unit_values[] = {
      {0, 2}, {1, 0}, {2, 1}};
  uint32_t unit_start_points[] = {2, 0, 1, 0};
  uint32_t unit_end_points[] = {3, 2, 3, 3};
  const uint16_t reg_class_id = RegisterClassId(IREE_SV("test.phys"));
  loom_liveness_value_class_t value_class = {
      .type_kind = LOOM_TYPE_REGISTER,
      .register_class_id = reg_class_id,
      .register_descriptor_set_stable_id = target_.descriptor_set->stable_id,
  };
  loom_module_value_ordinal_scratch_acquire(module);
  for (uint32_t i = 0; i < kValueCount; ++i) {
    IREE_ASSERT_OK(loom_module_define_value(
        module,
        loom_low_register_type(target_.descriptor_set->stable_id, reg_class_id,
                               1),
        &values[i]));
    loom_string_id_t name;
    IREE_ASSERT_OK(loom_module_intern_string(module, names[i], &name));
    IREE_ASSERT_OK(loom_module_set_value_name(module, values[i], name));
    loom_module_value_ordinal_scratch_set(module, values[i], i);
    intervals[i].value_id = values[i];
    intervals[i].value_class = value_class;
    intervals[i].unit_count = 1;
    intervals[i].start_point = unit_start_points[i];
    intervals[i].end_point = unit_end_points[i];
  }
  loom_local_value_domain_t domain = {
      .module = module,
      .value_ids = values,
      .value_count = kValueCount,
      .flags = LOOM_LOCAL_VALUE_DOMAIN_FLAG_ACQUIRED,
  };
  loom_liveness_analysis_t liveness = {
      .intervals = intervals,
      .interval_count = kValueCount,
      .value_ids = values,
      .value_count = kValueCount,
      .value_interval_indices = interval_indices,
  };
  loom_low_allocation_unit_liveness_t unit_liveness = {
      .values = unit_values,
      .start_points = unit_start_points,
      .end_points = unit_end_points,
      .point_count = IREE_ARRAYSIZE(unit_end_points),
  };
  uint64_t incomplete_storage_words[] = {0};
  unit_liveness.values_with_incomplete_storage_segments = {
      kValueCount, incomplete_storage_words};
  loom_low_placement_relation_t relations[2] = {};
  relations[0].result_ordinal = 0;
  relations[0].source_ordinal = 2;
  relations[1].result_ordinal = 2;
  relations[1].source_ordinal = 1;
  for (auto& relation : relations) {
    relation.kind = LOOM_LOW_PLACEMENT_RELATION_SAME_STORAGE;
    relation.cause = LOOM_LOW_PLACEMENT_CAUSE_TIED_RESULT;
    relation.flags = LOOM_LOW_PLACEMENT_RELATION_FLAG_HARD |
                     LOOM_LOW_PLACEMENT_RELATION_FLAG_CAN_ALIAS_STORAGE;
    relation.unit_count = 1;
  }
  loom_low_placement_table_t placement = {
      .relations = relations,
      .relation_count = IREE_ARRAYSIZE(relations),
  };
  const loom_value_ordinal_t tied_storage_origins[] = {1, 1, 1};
  placement.tied_storage_origins_by_value_ordinal = tied_storage_origins;
  for (uint32_t mask = 1; mask < (1u << kValueCount); ++mask) {
    uint32_t order[] = {0, 1, 2};
    do {
      SCOPED_TRACE(::testing::Message() << "mask=" << mask << " order="
                                        << order[0] << order[1] << order[2]);
      std::vector<loom_low_allocation_fixed_value_t> fixed;
      for (uint32_t i : order) {
        if (mask & (1u << i)) {
          fixed.push_back({values[i],
                           LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, 6,
                           1});
        }
      }
      for (size_t matching_count = fixed.size(); matching_count > 0;
           --matching_count) {
        SCOPED_TRACE(::testing::Message()
                     << "matching_count=" << matching_count);
        for (size_t i = matching_count; i < fixed.size(); ++i) {
          fixed[i].location_base = 7 + (uint32_t)(i - matching_count);
        }
        DiagnosticCapture capture = {};
        loom_low_allocation_target_constraints_t constraints = {};
        IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
            module, function_op_, &target_, nullptr, 0, nullptr, 0,
            {CaptureDiagnostic, &capture}, &arena_, &constraints));
        IREE_ASSERT_OK(
            loom_low_allocation_target_constraints_resolve_fixed_locations(
                &constraints, &liveness, &domain,
                placement.operand_constraints_by_interval,
                placement.tied_storage_origins_by_value_ordinal, fixed.data(),
                fixed.size(), &arena_));
        const size_t conflict_count = fixed.size() - matching_count;
        EXPECT_EQ(constraints.error_count, conflict_count);
        EXPECT_EQ(capture.count, conflict_count);
        if (conflict_count != 0) {
          EXPECT_EQ(capture.error, LOOM_ERR_BACKEND_049);
          EXPECT_EQ(capture.op, function_op_);
          EXPECT_EQ(constraints.fixed_value_count, fixed.size());
          EXPECT_EQ(constraints.preassigned_fixed_value_count, fixed.size());
          ASSERT_EQ(capture.parameters.size(), 8u);
          EXPECT_TRUE(
              iree_string_view_equal(capture.parameters[4].string,
                                     names[loom_local_value_domain_ordinal(
                                         &domain, fixed.front().value_id)]));
          EXPECT_EQ(capture.parameters[5].u32, fixed.front().location_base);
          EXPECT_TRUE(
              iree_string_view_equal(capture.parameters[6].string,
                                     names[loom_local_value_domain_ordinal(
                                         &domain, fixed.back().value_id)]));
          EXPECT_EQ(capture.parameters[7].u32, fixed.back().location_base);
          continue;
        }
        if (constraints.error_count == 0) {
          IREE_ASSERT_OK(
              loom_low_allocation_target_constraints_finalize_fixed_values(
                  &constraints, &liveness, &unit_liveness, &arena_));
        }
        ASSERT_EQ(constraints.error_count, 0u);
        EXPECT_EQ(constraints.fixed_value_count, kValueCount);
        EXPECT_EQ(constraints.preassigned_fixed_value_count, kValueCount);
        EXPECT_NE(constraints.fixed_index.subtree_tied_roots, nullptr);
        for (size_t i = 0; i < fixed.size(); ++i) {
          EXPECT_EQ(constraints.fixed_values[i].assignment.value_id,
                    fixed[i].value_id);
        }
        for (auto value : values) {
          const auto* binding =
              loom_low_allocation_target_constraints_preassigned_fixed_value_for_value(
                  &constraints, value);
          ASSERT_NE(binding, nullptr);
          EXPECT_EQ(binding->assignment.value_id, value);
          EXPECT_EQ(binding->tied_root_ordinal, 1u);
          EXPECT_EQ(binding->assignment.location_base, 6u);
          EXPECT_FALSE(
              loom_low_allocation_target_constraints_fixed_storage_conflicts(
                  &constraints, &unit_liveness, &binding->assignment,
                  /*ignored_value_ids=*/nullptr, /*ignored_value_count=*/0));
          // A temporary may overlap the component only after its owner is
          // excluded. Every required alias releases the same reservation.
          loom_low_allocation_assignment_t temporary = binding->assignment;
          temporary.value_id = LOOM_VALUE_ID_INVALID;
          temporary.start_point = 0;
          temporary.end_point = 3;
          temporary.unit_point_start = 3;
          EXPECT_TRUE(
              loom_low_allocation_target_constraints_fixed_storage_conflicts(
                  &constraints, &unit_liveness, &temporary, nullptr, 0));
          EXPECT_FALSE(
              loom_low_allocation_target_constraints_fixed_storage_conflicts(
                  &constraints, &unit_liveness, &temporary, &value, 1));
        }
      }
    } while (std::next_permutation(std::begin(order), std::end(order)));
  }
  loom_local_value_domain_release(&domain);
}

TEST_F(LowAllocationTargetConstraintsTest,
       FixedValuesRespectRetainedOperandWindow) {
  loom_module_t* module = module_;
  const uint16_t reg_class_id = RegisterClassId(IREE_SV("test.phys"));
  constexpr uint32_t kUnitCount = 2;
  loom_value_id_t value;
  IREE_ASSERT_OK(loom_module_define_value(
      module,
      loom_low_register_type(target_.descriptor_set->stable_id, reg_class_id,
                             kUnitCount),
      &value));
  loom_module_value_ordinal_scratch_acquire(module);
  loom_module_value_ordinal_scratch_set(module, value, 0);
  loom_local_value_domain_t domain = {
      .module = module,
      .value_ids = &value,
      .value_count = 1,
      .flags = LOOM_LOCAL_VALUE_DOMAIN_FLAG_ACQUIRED,
  };
  loom_liveness_interval_t interval = {
      .value_id = value,
  };
  interval.value_class.type_kind = LOOM_TYPE_REGISTER;
  interval.value_class.register_descriptor_set_stable_id =
      target_.descriptor_set->stable_id;
  interval.value_class.register_class_id = reg_class_id;
  interval.unit_count = kUnitCount;
  interval.end_point = 1;
  uint32_t interval_index = 0;
  loom_liveness_analysis_t liveness = {
      .intervals = &interval,
      .interval_count = 1,
      .value_ids = &value,
      .value_count = 1,
      .value_interval_indices = &interval_index,
  };
  loom_low_allocation_unit_liveness_value_t unit_value = {};
  uint32_t start_points[kUnitCount] = {0, 0};
  uint32_t end_points[kUnitCount] = {1, 1};
  loom_low_allocation_unit_liveness_t unit_liveness = {
      .values = &unit_value,
      .start_points = start_points,
      .end_points = end_points,
      .point_count = kUnitCount,
  };
  uint64_t incomplete_storage_words[] = {0};
  unit_liveness.values_with_incomplete_storage_segments = {
      1, incomplete_storage_words};
  loom_low_placement_operand_constraints_t operand = {
      .addressable_unit_count = 8,
  };
  loom_low_placement_table_t placement = {
      .operand_constraints_by_interval = &operand,
  };
  // Only the first pair fits in the low subset. The pair at 7 straddles
  // its end. Even the class's ABI-fixed range at 32 obeys this limit.
  for (uint32_t location : {6, 7, 8, 32}) {
    DiagnosticCapture capture = {};
    const iree_diagnostic_emitter_t emitter = {CaptureDiagnostic, &capture};
    loom_low_allocation_target_constraints_t constraints = {};
    IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
        module, function_op_, &target_, nullptr, 0, nullptr, 0, emitter,
        &arena_, &constraints));
    const loom_low_allocation_fixed_value_t fixed = {
        value, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, location,
        kUnitCount};
    IREE_ASSERT_OK(
        loom_low_allocation_target_constraints_resolve_fixed_locations(
            &constraints, &liveness, &domain,
            placement.operand_constraints_by_interval,
            placement.tied_storage_origins_by_value_ordinal, &fixed, 1,
            &arena_));
    if (constraints.error_count == 0) {
      IREE_ASSERT_OK(
          loom_low_allocation_target_constraints_finalize_fixed_values(
              &constraints, &liveness, &unit_liveness, &arena_));
    }
    EXPECT_EQ(constraints.error_count, location == 6 ? 0u : 1u);
    EXPECT_EQ(constraints.fixed_value_count, location == 6 ? 1u : 0u);
    if (location != 6) {
      EXPECT_EQ(capture.error, LOOM_ERR_BACKEND_022);
    }
  }
  loom_local_value_domain_release(&domain);
}

TEST_F(LowAllocationTargetConstraintsTest,
       IndexesFixedValuesAndLifetimeOverlap) {
  loom_module_t* module = module_;
  const uint32_t ranges[][3] = {
      {12, 18, 0}, {2, 60, 1},  {8, 10, 0}, {2, 3, 0},
      {36, 40, 0}, {22, 25, 2}, {8, 12, 0}, {50, 52, 0},
  };
  constexpr uint32_t kFixedCount = IREE_ARRAYSIZE(ranges);
  constexpr uint32_t kValueCount = kFixedCount + 1;
  loom_value_id_t values[kValueCount];
  loom_liveness_interval_t intervals[kValueCount] = {};
  loom_liveness_segment_t segments[kValueCount + 1] = {};
  loom_liveness_segment_range_t segment_ranges[kValueCount] = {};
  loom_liveness_segment_range_t semantic_ranges[kValueCount] = {};
  uint32_t interval_indices[kValueCount];
  loom_low_allocation_unit_liveness_value_t unit_values[kValueCount];
  uint32_t unit_starts[kValueCount];
  uint32_t unit_ends[kValueCount];
  loom_low_allocation_fixed_value_t fixed_values[kFixedCount] = {};
  const uint16_t reg_class_id = RegisterClassId(IREE_SV("test.i32"));
  loom_liveness_value_class_t value_class = {
      .type_kind = LOOM_TYPE_REGISTER,
      .register_class_id = reg_class_id,
      .register_descriptor_set_stable_id = target_.descriptor_set->stable_id,
  };
  loom_module_value_ordinal_scratch_acquire(module);
  uint32_t segment_count = 0;
  for (uint32_t i = 0; i < kValueCount; ++i) {
    IREE_ASSERT_OK(loom_module_define_value(
        module,
        loom_low_register_type(target_.descriptor_set->stable_id, reg_class_id,
                               /*unit_count=*/1),
        &values[i]));
    loom_module_value_ordinal_scratch_set(module, values[i], i);
    intervals[i].value_id = values[i];
    intervals[i].value_class = value_class;
    intervals[i].unit_count = 1;
    intervals[i].start_point = i < kFixedCount ? ranges[i][0] : 0;
    intervals[i].end_point = i < kFixedCount ? ranges[i][1] : 64;
    segment_ranges[i].start = segment_count;
    if (i == 5) {
      segments[segment_count++] = {22, 23};
      segments[segment_count++] = {24, 25};
      segment_ranges[i].count = 2;
    } else {
      segments[segment_count++] = {intervals[i].start_point,
                                   intervals[i].end_point};
      segment_ranges[i].count = 1;
    }
    semantic_ranges[i] = segment_ranges[i];
    interval_indices[i] = i;
    unit_values[i] = {i, intervals[i].start_point};
    unit_starts[i] = intervals[i].start_point;
    unit_ends[i] = intervals[i].end_point;
    if (i < kFixedCount) {
      fixed_values[i].value_id = values[i];
      fixed_values[i].location_kind = LOOM_LOW_ALLOCATION_LOCATION_TARGET_ID;
      fixed_values[i].location_base = ranges[i][2];
      fixed_values[i].location_count = 1;
    }
  }
  // The sparse value is semantically dead at 23, but a tied result retains its
  // storage at [24, 25). Fixed claims must include that physical extension and
  // preserve the hole at [23, 24), not use either semantic or linear liveness.
  semantic_ranges[5].count = 1;
  intervals[5].end_point = 23;
  loom_local_value_domain_t domain = {
      .module = module,
      .value_ids = values,
      .value_count = kValueCount,
      .flags = LOOM_LOCAL_VALUE_DOMAIN_FLAG_ACQUIRED,
  };
  loom_liveness_analysis_t liveness = {
      .intervals = intervals,
      .interval_count = kValueCount,
      .value_ids = values,
      .value_count = kValueCount,
      .value_interval_indices = interval_indices,
      .segments = segments,
  };
  liveness.segment_count = segment_count;
  liveness.value_segment_ranges = semantic_ranges;
  loom_low_allocation_unit_liveness_t unit_liveness = {
      .values = unit_values,
      .start_points = unit_starts,
      .end_points = unit_ends,
      .point_count = kValueCount,
  };
  uint64_t incomplete_storage_words[] = {1u << 5};
  unit_liveness.values_with_incomplete_storage_segments = {
      kValueCount, incomplete_storage_words};
  unit_liveness.storage_segments.entries = segments;
  unit_liveness.storage_segments.refined_ranges = segment_ranges;
  DiagnosticCapture capture = {};
  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module, function_op_, &target_, nullptr, 0, nullptr, 0,
      {CaptureDiagnostic, &capture}, &arena_, &constraints));
  const loom_low_placement_table_t placement = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_resolve_fixed_locations(
      &constraints, &liveness, &domain,
      placement.operand_constraints_by_interval,
      placement.tied_storage_origins_by_value_ordinal, fixed_values,
      kFixedCount, &arena_));
  if (constraints.error_count == 0) {
    IREE_ASSERT_OK(loom_low_allocation_target_constraints_finalize_fixed_values(
        &constraints, &liveness, &unit_liveness, &arena_));
  }
  ASSERT_EQ(constraints.error_count, 0u);
  EXPECT_EQ(constraints.fixed_index.subtree_tied_roots, nullptr);
  EXPECT_EQ(
      loom_low_allocation_target_constraints_assigned_location_search_limit(
          &constraints, reg_class_id, LOOM_LOW_ALLOCATION_LOCATION_TARGET_ID),
      3u);
  for (uint32_t i = 0; i < kFixedCount; ++i) {
    EXPECT_EQ(loom_low_allocation_target_constraints_fixed_value_for_value(
                  &constraints, values[i]),
              &constraints.fixed_values[i]);
  }
  EXPECT_EQ(loom_low_allocation_target_constraints_fixed_value_for_value(
                &constraints, values[kFixedCount]),
            nullptr);
  EXPECT_EQ(loom_low_allocation_target_constraints_fixed_value_for_value(
                &constraints, LOOM_VALUE_ID_INVALID),
            nullptr);

  loom_low_allocation_assignment_t candidate = {
      .value_id = values[kFixedCount],
      .descriptor_reg_class_id = reg_class_id,
      .unit_count = 1,
      .location_kind = LOOM_LOW_ALLOCATION_LOCATION_TARGET_ID,
      .location_count = 1,
      .unit_point_start = kFixedCount,
  };
  loom_low_allocation_fixed_availability_t availability = {};
  IREE_ASSERT_OK(loom_low_allocation_fixed_availability_initialize(
      &constraints, &arena_, &availability));
  // Disordered starts, equal starts, nested ranges, touching endpoints, and
  // ignored values all use the same half-open lifetime contract.
  for (uint32_t start = 0; start <= 64; ++start) {
    for (uint32_t length : {1u, 5u, 32u}) {
      candidate.start_point = start;
      candidate.end_point = start + length;
      unit_ends[kFixedCount] = candidate.end_point;
      bool fixed_conflicts[5] = {};
      for (uint32_t location = 0; location < 3; ++location) {
        candidate.location_base = location;
        for (uint16_t ignored_count : {0, 1}) {
          bool expected = false;
          for (uint32_t i = ignored_count; i < kFixedCount; ++i) {
            if (ranges[i][2] != location) {
              continue;
            }
            for (uint32_t j = 0; j < segment_ranges[i].count; ++j) {
              const loom_liveness_segment_t& segment =
                  segments[segment_ranges[i].start + j];
              expected |= segment.start_point < start + length &&
                          start < segment.end_point;
            }
          }
          EXPECT_EQ(
              loom_low_allocation_target_constraints_fixed_storage_conflicts(
                  &constraints, &unit_liveness, &candidate, values,
                  ignored_count),
              expected)
              << "start=" << start << " length=" << length
              << " location=" << location << " ignored=" << ignored_count;
          if (ignored_count == 0) {
            fixed_conflicts[location] = expected;
          }
        }
      }
      for (uint32_t minimum = 0; minimum < IREE_ARRAYSIZE(fixed_conflicts);
           ++minimum) {
        for (uint32_t maximum = minimum;
             maximum < IREE_ARRAYSIZE(fixed_conflicts); ++maximum) {
          uint32_t expected_next = minimum;
          while (expected_next <= maximum && fixed_conflicts[expected_next]) {
            ++expected_next;
          }
          uint32_t actual = UINT32_MAX;
          const bool found_next =
              loom_low_allocation_fixed_availability_find_next_location(
                  &availability, &candidate, minimum, maximum, &actual);
          EXPECT_EQ(found_next, expected_next <= maximum)
              << "start=" << start << " length=" << length << " range=["
              << minimum << ", " << maximum << "]";
          if (found_next) {
            EXPECT_EQ(actual, expected_next)
                << "start=" << start << " length=" << length << " range=["
                << minimum << ", " << maximum << "]";
          }

          uint32_t expected_previous = maximum;
          bool expected_previous_found = false;
          while (true) {
            if (!fixed_conflicts[expected_previous]) {
              expected_previous_found = true;
              break;
            }
            if (expected_previous == minimum) {
              break;
            }
            --expected_previous;
          }
          actual = UINT32_MAX;
          const bool found_previous =
              loom_low_allocation_fixed_availability_find_previous_location(
                  &availability, &candidate, minimum, maximum, &actual);
          EXPECT_EQ(found_previous, expected_previous_found)
              << "start=" << start << " length=" << length << " range=["
              << minimum << ", " << maximum << "]";
          if (found_previous) {
            EXPECT_EQ(actual, expected_previous)
                << "start=" << start << " length=" << length << " range=["
                << minimum << ", " << maximum << "]";
          }
        }
      }
    }
  }
  constraints.fixed_index.generation = UINT32_MAX;
  candidate.start_point = 23;
  candidate.end_point = 24;
  candidate.location_base = 2;
  candidate.liveness_segments = {};
  unit_ends[kFixedCount] = candidate.end_point;
  EXPECT_FALSE(loom_low_allocation_target_constraints_fixed_storage_conflicts(
      &constraints, &unit_liveness, &candidate,
      /*ignored_value_ids=*/nullptr, /*ignored_value_count=*/0));

  candidate.start_point = 0;
  candidate.end_point = 64;
  candidate.liveness_segments = segment_ranges[kFixedCount];
  unit_ends[kFixedCount] = candidate.end_point;
  segments[segment_ranges[kFixedCount].start] = {0, 1};
  EXPECT_FALSE(loom_low_allocation_target_constraints_fixed_storage_conflicts(
      &constraints, &unit_liveness, &candidate,
      /*ignored_value_ids=*/nullptr, /*ignored_value_count=*/0));
  segments[segment_ranges[kFixedCount].start] = {23, 24};
  EXPECT_FALSE(loom_low_allocation_target_constraints_fixed_storage_conflicts(
      &constraints, &unit_liveness, &candidate,
      /*ignored_value_ids=*/nullptr, /*ignored_value_count=*/0));
  segments[segment_ranges[kFixedCount].start] = {22, 23};
  EXPECT_TRUE(loom_low_allocation_target_constraints_fixed_storage_conflicts(
      &constraints, &unit_liveness, &candidate,
      /*ignored_value_ids=*/nullptr, /*ignored_value_count=*/0));

  // A conflicting fixed request reports its own owner and concrete span.
  loom_string_id_t candidate_name;
  IREE_ASSERT_OK(
      loom_module_intern_string(module, IREE_SV("contender"), &candidate_name));
  IREE_ASSERT_OK(
      loom_module_set_value_name(module, candidate.value_id, candidate_name));
  IREE_ASSERT_OK(
      loom_low_allocation_target_constraints_emit_fixed_value_conflict(
          &constraints, &candidate));
  EXPECT_EQ(constraints.error_count, 1u);
  EXPECT_EQ(capture.count, 1u);
  EXPECT_EQ(capture.error, LOOM_ERR_BACKEND_050);
  EXPECT_EQ(capture.op, function_op_);
  ASSERT_EQ(capture.parameters.size(), 8u);
  EXPECT_TRUE(
      iree_string_view_equal(capture.parameters[3].string, IREE_SV("owner")));
  EXPECT_TRUE(iree_string_view_equal(capture.parameters[4].string,
                                     IREE_SV("contender")));
  EXPECT_TRUE(iree_string_view_equal(capture.parameters[5].string,
                                     IREE_SV("target_id")));
  EXPECT_EQ(capture.parameters[6].u32, candidate.location_base);
  EXPECT_EQ(capture.parameters[7].u32, candidate.location_count);
  loom_local_value_domain_release(&domain);
}

TEST_F(LowAllocationTargetConstraintsTest,
       IndexesExplicitWideAndNarrowPhysicalAliases) {
  loom_module_t* module = module_;

  const uint16_t wide_reg_class_id =
      RegisterClassId(IREE_SV("test.atomic.narrow"));
  const uint16_t narrow_reg_class_id =
      RegisterClassId(IREE_SV("test.explicit32"));
  constexpr uint32_t kValueCount = 2;
  loom_value_id_t values[kValueCount];
  loom_liveness_interval_t intervals[kValueCount] = {};
  uint32_t interval_indices[] = {0, 1};
  loom_low_allocation_unit_liveness_value_t unit_values[] = {{0, 0}, {1, 0}};
  uint32_t unit_starts[] = {0, 0};
  uint32_t unit_ends[] = {10, 10};
  loom_module_value_ordinal_scratch_acquire(module);
  for (uint32_t i = 0; i < kValueCount; ++i) {
    const uint16_t reg_class_id =
        i == 0 ? wide_reg_class_id : narrow_reg_class_id;
    IREE_ASSERT_OK(loom_module_define_value(
        module,
        loom_low_register_type(target_.descriptor_set->stable_id, reg_class_id,
                               /*unit_count=*/1),
        &values[i]));
    loom_module_value_ordinal_scratch_set(module, values[i], i);
    intervals[i].value_id = values[i];
    intervals[i].start_point = 0;
    intervals[i].end_point = 10;
    intervals[i].unit_count = 1;
    intervals[i].value_class.type_kind = LOOM_TYPE_REGISTER;
    intervals[i].value_class.register_descriptor_set_stable_id =
        target_.descriptor_set->stable_id;
    intervals[i].value_class.register_class_id = reg_class_id;
  }
  loom_local_value_domain_t domain = {
      .module = module,
      .value_ids = values,
      .value_count = kValueCount,
      .flags = LOOM_LOCAL_VALUE_DOMAIN_FLAG_ACQUIRED,
  };
  loom_liveness_analysis_t liveness = {
      .intervals = intervals,
      .interval_count = kValueCount,
      .value_ids = values,
      .value_count = kValueCount,
      .value_interval_indices = interval_indices,
  };
  loom_low_allocation_unit_liveness_t unit_liveness = {
      .values = unit_values,
      .start_points = unit_starts,
      .end_points = unit_ends,
      .point_count = kValueCount,
  };
  uint64_t incomplete_storage_words[] = {0};
  unit_liveness.values_with_incomplete_storage_segments = {
      kValueCount, incomplete_storage_words};

  const uint32_t wide_register_id =
      loom_low_descriptor_set_physical_register_candidate(
          target_.descriptor_set, wide_reg_class_id, /*ordinal=*/0);
  const loom_low_allocation_fixed_value_t fixed_value = {
      values[0], LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      wide_register_id, 1};
  loom_low_allocation_target_constraints_t constraints = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_initialize(
      module, function_op_, &target_, nullptr, 0, nullptr, 0, {}, &arena_,
      &constraints));
  const loom_low_placement_table_t placement = {};
  IREE_ASSERT_OK(loom_low_allocation_target_constraints_resolve_fixed_locations(
      &constraints, &liveness, &domain,
      placement.operand_constraints_by_interval,
      placement.tied_storage_origins_by_value_ordinal, &fixed_value,
      /*fixed_value_count=*/1, &arena_));
  if (constraints.error_count == 0) {
    IREE_ASSERT_OK(loom_low_allocation_target_constraints_finalize_fixed_values(
        &constraints, &liveness, &unit_liveness, &arena_));
  }
  ASSERT_EQ(constraints.error_count, 0u);

  loom_low_allocation_assignment_t candidate = {
      .value_id = values[1],
      .descriptor_reg_class_id = narrow_reg_class_id,
      .start_point = 0,
      .end_point = 10,
      .unit_count = 1,
      .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      .location_count = 1,
      .unit_point_start = 1,
  };
  for (uint16_t ordinal = 0; ordinal < 3; ++ordinal) {
    candidate.location_base =
        loom_low_descriptor_set_physical_register_candidate(
            target_.descriptor_set, narrow_reg_class_id, ordinal);
    EXPECT_EQ(loom_low_allocation_target_constraints_fixed_storage_conflicts(
                  &constraints, &unit_liveness, &candidate,
                  /*ignored_value_ids=*/nullptr, /*ignored_value_count=*/0),
              ordinal == 0 || ordinal == 2);
  }

  loom_local_value_domain_release(&domain);
}

}  // namespace
}  // namespace loom
