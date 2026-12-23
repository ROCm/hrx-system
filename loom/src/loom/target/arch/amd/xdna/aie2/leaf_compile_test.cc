// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/emit/leaf_compile.h"

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/codegen/low/builder.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/op_registry.h"
#include "loom/target/arch/amd/xdna/aie2/call_abi.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/encoding.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/low_registry.h"
#include "loom/target/arch/amd/xdna/aie2/emit/stack_frame.h"
#include "loom/target/arch/amd/xdna/aie2/encoding/encoding.h"
#include "loom/target/arch/amd/xdna/aie2/machine/machine.h"
#include "loom/target/arch/amd/xdna/aie2/profile.h"
#include "loom/target/profile.h"
#include "loom/target/registers.h"

namespace loom {
namespace {

struct DiagnosticCapture {
  uint32_t count = 0;
};

iree_status_t CaptureDiagnostic(void* user_data,
                                const loom_diagnostic_emission_t* emission) {
  (void)emission;
  ++static_cast<DiagnosticCapture*>(user_data)->count;
  return iree_ok_status();
}

class Aie2LeafCompileTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool_);
    iree_arena_initialize(&pool_, &arena_);
    loom_context_initialize(iree_allocator_system(), &context_);
    IREE_ASSERT_OK(loom_op_registry_register_all_dialects(&context_));
    IREE_ASSERT_OK(loom_context_finalize(&context_));
    IREE_ASSERT_OK(loom_module_allocate(&context_, IREE_SV("leaf"), &pool_,
                                        nullptr, iree_allocator_system(),
                                        &module_));
    IREE_ASSERT_OK(loom_module_intern_string(
        module_, IREE_SV("amd.xdna.aie2.core"), &contract_));
    loom_aie2_low_descriptor_registry_initialize(&low_registry_);
    const loom_target_profile_t* profile = nullptr;
    IREE_ASSERT_OK(loom_aie2_select_profile(IREE_SV("core"), &profile));
    IREE_ASSERT_OK(
        loom_target_profile_project_facts(profile, &arena_, &facts_));
    IREE_ASSERT_OK(
        loom_module_intern_string(module_, IREE_SV("i"), &integer_name_));
  }

  void TearDown() override {
    loom_module_free(module_);
    loom_context_deinitialize(&context_);
    iree_arena_deinitialize(&arena_);
    iree_arena_block_pool_deinitialize(&pool_);
  }

  loom_symbol_id_t AddSymbol(iree_string_view_t name) {
    loom_string_id_t name_id = LOOM_STRING_ID_INVALID;
    IREE_CHECK_OK(loom_module_intern_string(module_, name, &name_id));
    loom_symbol_id_t symbol_id = LOOM_SYMBOL_ID_INVALID;
    IREE_CHECK_OK(loom_module_add_symbol(module_, name_id, &symbol_id));
    return symbol_id;
  }

  loom_op_t* BuildFunction(iree_string_view_t name,
                           const loom_type_t* arg_types, uint16_t arg_count,
                           const loom_type_t* result_types,
                           uint16_t result_count) {
    const loom_symbol_id_t symbol = AddSymbol(name);
    loom_builder_t builder;
    loom_builder_initialize(module_, &module_->arena,
                            loom_module_block(module_), &builder);
    loom_op_t* function = nullptr;
    IREE_CHECK_OK(loom_low_func_def_build(
        &builder, 0, 0, 0, 0, 0, 0, 0, 0, 0, contract_, loom_symbol_ref_null(),
        0, loom_named_attr_slice_empty(), loom_named_attr_slice_empty(),
        LOOM_STRING_ID_INVALID, loom_named_attr_slice_empty(),
        loom_symbol_ref_t{.module_id = 0, .symbol_id = symbol}, arg_types,
        arg_count, iree_const_byte_span_empty(), result_types, result_count,
        nullptr, 0, loom_parameterized_attr_array_empty(), nullptr, 0,
        LOOM_LOCATION_UNKNOWN, &function));
    return function;
  }

  loom_builder_t EnterBody(loom_op_t* function) {
    loom_builder_t builder;
    loom_builder_initialize(
        module_, &module_->arena,
        loom_region_entry_block(loom_low_func_def_body(function)), &builder);
    loom_builder_enter_region(&builder, function,
                              loom_low_func_def_body(function));
    return builder;
  }

  void Compile(loom_op_t* function, bool is_entry,
               const loom_aie2_leaf_compile_options_t& extra, bool* compiled,
               loom_aie2_leaf_contribution_t* contribution,
               DiagnosticCapture* capture) {
    loom_aie2_leaf_compile_options_t options = extra;
    options.descriptor_registry = &low_registry_.registry;
    options.function_target_facts = facts_;
    options.is_entry = is_entry;
    options.is_helper = !is_entry;
    options.diagnostic_emitter.fn = CaptureDiagnostic;
    options.diagnostic_emitter.user_data = capture;
    IREE_ASSERT_OK(loom_aie2_leaf_compile(module_, function, &options, &arena_,
                                          compiled, contribution));
  }

  // Shared fixtures.
  iree_arena_block_pool_t pool_;
  iree_arena_allocator_t arena_;
  loom_context_t context_ = {};
  loom_module_t* module_ = nullptr;
  loom_string_id_t contract_ = LOOM_STRING_ID_INVALID;
  loom_string_id_t integer_name_ = LOOM_STRING_ID_INVALID;
  loom_target_low_descriptor_registry_t low_registry_ = {};
  loom_target_facts_t* facts_ = nullptr;
};

TEST_F(Aie2LeafCompileTest, CompilesEmptyEntryAsPinnedDoneBytes) {
  loom_op_t* function =
      BuildFunction(IREE_SV("empty_entry"), nullptr, 0, nullptr, 0);
  loom_builder_t body = EnterBody(function);
  loom_op_t* ret = nullptr;
  IREE_ASSERT_OK(
      loom_low_return_build(&body, nullptr, 0, LOOM_LOCATION_UNKNOWN, &ret));
  DiagnosticCapture capture;
  bool compiled = false;
  loom_aie2_leaf_contribution_t contribution = {};
  Compile(function, true, loom_aie2_leaf_compile_options_t{}, &compiled,
          &contribution, &capture);
  ASSERT_TRUE(compiled);
  EXPECT_EQ(capture.count, 0u);
  ASSERT_EQ(contribution.code_length, 4u);
  const uint8_t expected[] = {0x19, 0x08, 0x00, 0x10};
  EXPECT_EQ(memcmp(contribution.code, expected, sizeof(expected)), 0);
  EXPECT_EQ(contribution.stack_frame_byte_length, 0u);
  EXPECT_EQ(contribution.issue_cycle_count, 1u);
  EXPECT_EQ(contribution.call_fixup_count, 0u);
  EXPECT_EQ(contribution.branch_fixup_count, 0u);
}

TEST_F(Aie2LeafCompileTest, CompilesConstantReturnToPinnedEncoding) {
  const loom_type_t result_type = loom_low_register_type(
      AIE2_CORE_DESCRIPTOR_SET_ID, AIE2_CORE_REG_CLASS_ID_ER, 1);
  loom_op_t* function =
      BuildFunction(IREE_SV("constant_entry"), nullptr, 0, &result_type, 1);
  loom_builder_t body = EnterBody(function);
  const loom_named_attr_t value = {.name_id = integer_name_,
                                   .value = loom_attr_i64(0x1502c0de)};
  loom_op_t* constant = nullptr;
  IREE_ASSERT_OK(loom_low_build_resolved_descriptor_const(
      &body, loom_aie2_core_descriptor_set(),
      &loom_aie2_core_descriptor_set()->descriptors
           [AIE2_CORE_DESCRIPTOR_REF_MOVXM_LNG_CG_BANK_MMVSCLDSTCG_ER],
      loom_make_named_attr_slice(&value, 1), result_type, LOOM_LOCATION_UNKNOWN,
      &constant));
  const loom_value_id_t result = loom_low_const_result(constant);
  loom_op_t* ret = nullptr;
  IREE_ASSERT_OK(
      loom_low_return_build(&body, &result, 1, LOOM_LOCATION_UNKNOWN, &ret));
  loom_aie2_call_abi_requirements_t cursor = {0};
  const loom_low_allocation_abi_location_t exit_location =
      loom_aie2_call_abi_select_location(result_type, &cursor);
  loom_aie2_leaf_compile_options_t options = {};
  options.allocation_exit_locations = &exit_location;
  options.allocation_exit_location_count = 1;
  DiagnosticCapture capture;
  bool compiled = false;
  loom_aie2_leaf_contribution_t contribution = {};
  Compile(function, true, options, &compiled, &contribution, &capture);
  ASSERT_TRUE(compiled);
  EXPECT_EQ(capture.count, 0u);
  ASSERT_EQ(contribution.code_length, 10u);
  const uint8_t expected[] = {0x55, 0xbc, 0x01, 0xc0, 0x02,
                              0x15, 0x19, 0x08, 0x00, 0x10};
  EXPECT_EQ(memcmp(contribution.code, expected, sizeof(expected)), 0);
  EXPECT_EQ(contribution.issue_cycle_count, 2u);
}

TEST_F(Aie2LeafCompileTest, RejectsStorageAddressMaterialization) {
  const loom_type_t pointer_type = loom_low_register_type(
      AIE2_CORE_DESCRIPTOR_SET_ID, AIE2_CORE_REG_CLASS_ID_EP, 1);
  loom_op_t* function =
      BuildFunction(IREE_SV("storage_entry"), nullptr, 0, &pointer_type, 1);
  loom_builder_t body = EnterBody(function);
  loom_op_t* reserve = nullptr;
  IREE_ASSERT_OK(loom_low_storage_reserve_build(
      &body, 4, 4, loom_type_storage(LOOM_STORAGE_SPACE_PRIVATE),
      LOOM_LOCATION_UNKNOWN, &reserve));
  const loom_value_id_t storage = loom_low_storage_reserve_storage(reserve);
  loom_op_t* address = nullptr;
  IREE_ASSERT_OK(loom_low_storage_address_build(
      &body, storage, 0, pointer_type, LOOM_LOCATION_UNKNOWN, &address));
  const loom_value_id_t result = loom_low_storage_address_result(address);
  loom_op_t* ret = nullptr;
  IREE_ASSERT_OK(
      loom_low_return_build(&body, &result, 1, LOOM_LOCATION_UNKNOWN, &ret));
  DiagnosticCapture capture;
  bool compiled = false;
  loom_aie2_leaf_contribution_t contribution = {};
  Compile(function, true, loom_aie2_leaf_compile_options_t{}, &compiled,
          &contribution, &capture);
  EXPECT_FALSE(compiled);
  EXPECT_EQ(capture.count, 1u);
}

TEST_F(Aie2LeafCompileTest, RejectsOversizedStackFrame) {
  iree_arena_allocator_t stack_arena;
  iree_arena_initialize(&pool_, &stack_arena);
  loom_aie2_stack_layout_t layout = {
      .arena = &stack_arena,
      .byte_length = LOOM_AIE2_STACK_MAX_FRAME_BYTES + 32,
  };
  loom_low_storage_layout_t source = {};
  DiagnosticCapture capture;
  const iree_diagnostic_emitter_t emitter = {CaptureDiagnostic, &capture};
  bool accepted = true;
  loom_aie2_stack_frame_t frame = {};
  IREE_ASSERT_OK(loom_aie2_stack_frame_build(module_, nullptr, &source, &layout,
                                             0, false, emitter, &accepted,
                                             &frame));
  EXPECT_FALSE(accepted);
  EXPECT_EQ(capture.count, 1u);
  iree_arena_deinitialize(&stack_arena);
}

TEST_F(Aie2LeafCompileTest, CompilesScalarAddAndReturns) {
  const loom_type_t scalar = loom_low_register_type(
      AIE2_CORE_DESCRIPTOR_SET_ID, AIE2_CORE_REG_CLASS_ID_ER, 1);
  const loom_type_t arg_types[] = {scalar, scalar};
  loom_op_t* function =
      BuildFunction(IREE_SV("add_entry"), arg_types, 2, &scalar, 1);
  loom_builder_t body = EnterBody(function);
  const loom_value_id_t* args =
      loom_region_entry_block(loom_low_func_def_body(function))->arg_ids;
  loom_op_t* add = nullptr;
  IREE_ASSERT_OK(loom_low_build_resolved_descriptor_op(
      &body, loom_aie2_core_descriptor_set(),
      &loom_aie2_core_descriptor_set()
           ->descriptors[AIE2_CORE_DESCRIPTOR_REF_ADD],
      0, args, 2, loom_named_attr_slice_empty(), &scalar, 1, nullptr, 0,
      LOOM_LOCATION_UNKNOWN, &add));
  const loom_value_id_t result = loom_low_op_results(add).values[0];
  loom_op_t* ret = nullptr;
  IREE_ASSERT_OK(
      loom_low_return_build(&body, &result, 1, LOOM_LOCATION_UNKNOWN, &ret));
  loom_aie2_call_abi_requirements_t argument_cursor = {0};
  loom_low_allocation_abi_location_t entry_locations[2] = {
      loom_aie2_call_abi_select_location(scalar, &argument_cursor),
      loom_aie2_call_abi_select_location(scalar, &argument_cursor),
  };
  loom_aie2_call_abi_requirements_t result_cursor = {0};
  const loom_low_allocation_abi_location_t exit_location =
      loom_aie2_call_abi_select_location(scalar, &result_cursor);
  loom_aie2_leaf_compile_options_t options = {};
  options.allocation_entry_locations = entry_locations;
  options.allocation_entry_location_count = 2;
  options.allocation_exit_locations = &exit_location;
  options.allocation_exit_location_count = 1;
  DiagnosticCapture capture;
  bool compiled = false;
  loom_aie2_leaf_contribution_t contribution = {};
  Compile(function, true, options, &compiled, &contribution, &capture);
  ASSERT_TRUE(compiled);
  EXPECT_EQ(capture.count, 0u);
  EXPECT_GT(contribution.code_length, 4u);
  // Decode the emitted stream and prove the ADD instruction and DONE
  // terminator are both present.
  const loom_aie2_instruction_id_t add_instruction =
      loom_aie2_encoding_find_instruction(IREE_SV("ADD"));
  const loom_aie2_instruction_id_t done_instruction =
      loom_aie2_encoding_find_instruction(IREE_SV("DONE"));
  bool found_add = false;
  bool found_done = false;
  iree_host_size_t offset = 0;
  while (offset < contribution.code_length) {
    loom_aie2_decoded_bundle_t bundle;
    iree_host_size_t length = 0;
    IREE_ASSERT_OK(loom_aie2_encoding_decode_bundle_prefix(
        iree_make_const_byte_span(
            contribution.code + offset,
            iree_min(contribution.code_length - offset, 16u)),
        &bundle, &length));
    for (uint8_t i = 0; i < bundle.slot_count; ++i) {
      loom_aie2_instruction_id_t candidates[16];
      const iree_host_size_t count =
          loom_aie2_encoding_query_instruction_candidates(
              bundle.slots[i].slot, bundle.slots[i].value,
              IREE_ARRAYSIZE(candidates), candidates);
      for (iree_host_size_t j = 0; j < count; ++j) {
        found_add |= candidates[j] == add_instruction;
        found_done |= candidates[j] == done_instruction;
      }
    }
    offset += length;
  }
  EXPECT_TRUE(found_add);
  EXPECT_TRUE(found_done);
}

TEST_F(Aie2LeafCompileTest, CompilesHelperReturningRet) {
  loom_op_t* function =
      BuildFunction(IREE_SV("empty_helper"), nullptr, 0, nullptr, 0);
  loom_builder_t body = EnterBody(function);
  loom_op_t* ret = nullptr;
  IREE_ASSERT_OK(
      loom_low_return_build(&body, nullptr, 0, LOOM_LOCATION_UNKNOWN, &ret));
  DiagnosticCapture capture;
  bool compiled = false;
  loom_aie2_leaf_contribution_t contribution = {};
  Compile(function, false, loom_aie2_leaf_compile_options_t{}, &compiled,
          &contribution, &capture);
  ASSERT_TRUE(compiled);
  ASSERT_EQ(contribution.code_length, 14u);
  const uint8_t done_bytes[] = {0x19, 0x08, 0x00, 0x10};
  EXPECT_NE(memcmp(contribution.code, done_bytes, sizeof(done_bytes)), 0);
  loom_aie2_decoded_bundle_t bundle;
  iree_host_size_t length = 0;
  IREE_ASSERT_OK(loom_aie2_encoding_decode_bundle_prefix(
      iree_make_const_byte_span(contribution.code, 4u), &bundle, &length));
  ASSERT_EQ(bundle.slot_count, 1u);
  loom_aie2_instruction_id_t candidates[16];
  const iree_host_size_t count =
      loom_aie2_encoding_query_instruction_candidates(
          bundle.slots[0].slot, bundle.slots[0].value,
          IREE_ARRAYSIZE(candidates), candidates);
  bool found_ret = false;
  for (iree_host_size_t i = 0; i < count; ++i) {
    found_ret |=
        candidates[i] == loom_aie2_encoding_find_instruction(IREE_SV("RET"));
  }
  EXPECT_TRUE(found_ret);
}

static const loom_low_call_contract_t* EmptyCallContract(
    void* user_data, loom_symbol_ref_t callee) {
  (void)user_data;
  (void)callee;
  static const loom_low_call_contract_t kEmpty = {0};
  return &kEmpty;
}

TEST_F(Aie2LeafCompileTest, CompilesDirectCallWithFixup) {
  loom_op_t* helper = BuildFunction(IREE_SV("helper"), nullptr, 0, nullptr, 0);
  loom_builder_t helper_body = EnterBody(helper);
  loom_op_t* helper_ret = nullptr;
  IREE_ASSERT_OK(loom_low_return_build(&helper_body, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &helper_ret));
  loom_op_t* entry = BuildFunction(IREE_SV("caller"), nullptr, 0, nullptr, 0);
  loom_builder_t body = EnterBody(entry);
  loom_op_t* call = nullptr;
  IREE_ASSERT_OK(loom_low_func_call_build(
      &body, 0, 0, 0, 0, loom_low_func_def_callee(helper), nullptr, 0, nullptr,
      0, nullptr, 0, LOOM_LOCATION_UNKNOWN, &call));
  loom_op_t* ret = nullptr;
  IREE_ASSERT_OK(
      loom_low_return_build(&body, nullptr, 0, LOOM_LOCATION_UNKNOWN, &ret));
  loom_aie2_leaf_compile_options_t options = {};
  options.call_contracts.query = EmptyCallContract;
  DiagnosticCapture capture;
  bool compiled = false;
  loom_aie2_leaf_contribution_t contribution = {};
  Compile(entry, true, options, &compiled, &contribution, &capture);
  ASSERT_TRUE(compiled);
  EXPECT_EQ(capture.count, 0u);
  ASSERT_EQ(contribution.call_fixup_count, 1u);
  EXPECT_EQ(contribution.call_fixup_count, 1u);
  EXPECT_EQ(contribution.call_fixups[0].byte_offset, 0u);
  EXPECT_TRUE(iree_string_view_equal(contribution.call_fixups[0].target_name,
                                     IREE_SV("helper")));
  // JL is a 6-byte LNG bundle followed by its 5 two-byte delay cycles and DONE.
  ASSERT_EQ(contribution.code_length, 20u);
  EXPECT_EQ(contribution.issue_cycle_count, 7u);
}

TEST_F(Aie2LeafCompileTest, CompilesNestedHelperWithLinkSaveRestore) {
  loom_op_t* inner = BuildFunction(IREE_SV("inner"), nullptr, 0, nullptr, 0);
  loom_builder_t inner_body = EnterBody(inner);
  loom_op_t* inner_ret = nullptr;
  IREE_ASSERT_OK(loom_low_return_build(&inner_body, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &inner_ret));
  loom_op_t* outer = BuildFunction(IREE_SV("outer"), nullptr, 0, nullptr, 0);
  loom_builder_t body = EnterBody(outer);
  loom_op_t* call = nullptr;
  IREE_ASSERT_OK(loom_low_func_call_build(
      &body, 0, 0, 0, 0, loom_low_func_def_callee(inner), nullptr, 0, nullptr,
      0, nullptr, 0, LOOM_LOCATION_UNKNOWN, &call));
  loom_op_t* ret = nullptr;
  IREE_ASSERT_OK(
      loom_low_return_build(&body, nullptr, 0, LOOM_LOCATION_UNKNOWN, &ret));
  loom_aie2_leaf_compile_options_t options = {};
  options.call_contracts.query = EmptyCallContract;
  DiagnosticCapture capture;
  bool compiled = false;
  loom_aie2_leaf_contribution_t contribution = {};
  Compile(outer, false, options, &compiled, &contribution, &capture);
  ASSERT_TRUE(compiled);
  EXPECT_EQ(capture.count, 0u);
  ASSERT_EQ(contribution.call_fixup_count, 1u);
  EXPECT_EQ(contribution.stack_frame_byte_length, 32u);
  // Prologue stack adjust, link store, JL+delays, link load, exit adjust, RET.
  EXPECT_GT(contribution.code_length, 32u);
}

TEST_F(Aie2LeafCompileTest, CompilesConditionalBranchWithResolvedTargets) {
  const loom_type_t scalar = loom_low_register_type(
      AIE2_CORE_DESCRIPTOR_SET_ID, AIE2_CORE_REG_CLASS_ID_ER, 1);
  loom_op_t* function =
      BuildFunction(IREE_SV("branch_entry"), &scalar, 1, nullptr, 0);
  loom_builder_t body = EnterBody(function);
  const loom_value_id_t condition =
      loom_region_entry_block(loom_low_func_def_body(function))->arg_ids[0];
  loom_region_t* region = loom_low_func_def_body(function);
  loom_block_t* then_block = nullptr;
  loom_block_t* else_block = nullptr;
  IREE_ASSERT_OK(loom_region_append_block(module_, region, &then_block));
  IREE_ASSERT_OK(loom_region_append_block(module_, region, &else_block));
  loom_op_t* cond = nullptr;
  IREE_ASSERT_OK(loom_low_cond_br_build(
      &body, condition, then_block, else_block, LOOM_LOCATION_UNKNOWN, &cond));
  loom_builder_set_block(&body, then_block);
  loom_op_t* then_ret = nullptr;
  IREE_ASSERT_OK(loom_low_return_build(&body, nullptr, 0, LOOM_LOCATION_UNKNOWN,
                                       &then_ret));
  loom_builder_set_block(&body, else_block);
  loom_op_t* else_ret = nullptr;
  IREE_ASSERT_OK(loom_low_return_build(&body, nullptr, 0, LOOM_LOCATION_UNKNOWN,
                                       &else_ret));
  loom_aie2_call_abi_requirements_t cursor = {0};
  const loom_low_allocation_abi_location_t entry_location =
      loom_aie2_call_abi_select_location(scalar, &cursor);
  loom_aie2_leaf_compile_options_t options = {};
  options.allocation_entry_locations = &entry_location;
  options.allocation_entry_location_count = 1;
  DiagnosticCapture capture;
  bool compiled = false;
  loom_aie2_leaf_contribution_t contribution = {};
  Compile(function, true, options, &compiled, &contribution, &capture);
  ASSERT_TRUE(compiled);
  EXPECT_EQ(capture.count, 0u);
  EXPECT_GE(contribution.branch_fixup_count, 1u);
  for (iree_host_size_t i = 0; i < contribution.branch_fixup_count; ++i) {
    EXPECT_LT(contribution.branch_fixups[i].target_byte_offset,
              contribution.code_length);
    EXPECT_EQ(contribution.branch_fixups[i].target_byte_offset % 16, 0u);
  }
}

TEST_F(Aie2LeafCompileTest, EmitsStackPrologueAndEpilogueForReservations) {
  loom_op_t* function =
      BuildFunction(IREE_SV("stack_entry"), nullptr, 0, nullptr, 0);
  loom_builder_t body = EnterBody(function);
  loom_op_t* reserve = nullptr;
  IREE_ASSERT_OK(loom_low_storage_reserve_build(
      &body, 64, 32, loom_type_storage(LOOM_STORAGE_SPACE_STACK),
      LOOM_LOCATION_UNKNOWN, &reserve));
  (void)reserve;
  loom_op_t* ret = nullptr;
  IREE_ASSERT_OK(
      loom_low_return_build(&body, nullptr, 0, LOOM_LOCATION_UNKNOWN, &ret));
  DiagnosticCapture capture;
  bool compiled = false;
  loom_aie2_leaf_contribution_t contribution = {};
  Compile(function, true, loom_aie2_leaf_compile_options_t{}, &compiled,
          &contribution, &capture);
  ASSERT_TRUE(compiled);
  EXPECT_EQ(capture.count, 0u);
  EXPECT_EQ(contribution.stack_frame_byte_length, 64u);
  // Entry PADDA +64, exit PADDA -64, and DONE.
  EXPECT_EQ(contribution.code_length, 12u);
  EXPECT_EQ(contribution.issue_cycle_count, 3u);
  const int64_t entry_immediate[] = {64};
  const loom_aie2_encoded_slot_t expected_entry = loom_aie2_descriptor_encode(
      loom_aie2_core_descriptor_set(), AIE2_CORE_DESCRIPTOR_REF_PADDA_SP_IMM,
      nullptr, entry_immediate);
  const int64_t exit_immediate[] = {-64};
  const loom_aie2_encoded_slot_t expected_exit = loom_aie2_descriptor_encode(
      loom_aie2_core_descriptor_set(), AIE2_CORE_DESCRIPTOR_REF_PADDA_SP_IMM,
      nullptr, exit_immediate);
  loom_aie2_decoded_bundle_t bundle;
  iree_host_size_t length = 0;
  IREE_ASSERT_OK(loom_aie2_encoding_decode_bundle_prefix(
      iree_make_const_byte_span(contribution.code, contribution.code_length),
      &bundle, &length));
  ASSERT_EQ(length, 4u);
  ASSERT_EQ(bundle.slot_count, 1u);
  EXPECT_EQ(bundle.slots[0].slot, expected_entry.slot);
  EXPECT_EQ(bundle.slots[0].value, expected_entry.value);
  IREE_ASSERT_OK(loom_aie2_encoding_decode_bundle_prefix(
      iree_make_const_byte_span(contribution.code + 4,
                                contribution.code_length - 4),
      &bundle, &length));
  ASSERT_EQ(length, 4u);
  ASSERT_EQ(bundle.slot_count, 1u);
  EXPECT_EQ(bundle.slots[0].slot, expected_exit.slot);
  EXPECT_EQ(bundle.slots[0].value, expected_exit.value);
}

TEST_F(Aie2LeafCompileTest, EmitsAbiResultMoveBeforeTerminator) {
  const loom_type_t scalar = loom_low_register_type(
      AIE2_CORE_DESCRIPTOR_SET_ID, AIE2_CORE_REG_CLASS_ID_ER, 1);
  loom_op_t* function =
      BuildFunction(IREE_SV("identity_entry"), &scalar, 1, &scalar, 1);
  loom_builder_t body = EnterBody(function);
  const loom_value_id_t arg =
      loom_region_entry_block(loom_low_func_def_body(function))->arg_ids[0];
  loom_op_t* ret = nullptr;
  IREE_ASSERT_OK(
      loom_low_return_build(&body, &arg, 1, LOOM_LOCATION_UNKNOWN, &ret));
  loom_low_allocation_abi_location_t locations[2] = {
      {.location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
       .descriptor_reg_class_id = AIE2_CORE_REG_CLASS_ID_ER,
       .location_base =
           loom_aie2_machine_find_physical_register(IREE_SV("r0"))},
      {.location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
       .descriptor_reg_class_id = AIE2_CORE_REG_CLASS_ID_ER,
       .location_base =
           loom_aie2_machine_find_physical_register(IREE_SV("r2"))},
  };
  loom_aie2_leaf_compile_options_t options = {};
  options.allocation_entry_locations = &locations[0];
  options.allocation_entry_location_count = 1;
  options.allocation_exit_locations = &locations[1];
  options.allocation_exit_location_count = 1;
  DiagnosticCapture capture;
  bool compiled = false;
  loom_aie2_leaf_contribution_t contribution = {};
  Compile(function, true, options, &compiled, &contribution, &capture);
  ASSERT_TRUE(compiled);
  EXPECT_EQ(capture.count, 0u);
  ASSERT_EQ(contribution.code_length, 8u);
  EXPECT_EQ(contribution.issue_cycle_count, 2u);
}

}  // namespace
}  // namespace loom
