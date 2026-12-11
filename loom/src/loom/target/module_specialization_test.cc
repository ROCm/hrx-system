// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/module_specialization.h"

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/format/text/parser.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/target/ops.h"
#include "loom/ops/template/ops.h"
#include "loom/ops/test/ops.h"
#include "loom/target/provider.h"
#include "loom/target/test/target_records.h"
#include "loom/testing/module_ptr.h"

namespace loom {
namespace {

using ModulePtr = ::loom::testing::ModulePtr;

typedef struct TestTargetProfile {
  // Generic target profile base.
  loom_target_profile_t base;

  // Test target selector projected into facts.
  loom_test_target_kind_t kind;
} TestTargetProfile;

static iree_status_t ProjectTestProfileFacts(
    const loom_target_profile_t* base_profile, iree_arena_allocator_t* arena,
    loom_target_facts_t* out_facts) {
  (void)arena;
  const auto* profile =
      reinterpret_cast<const TestTargetProfile*>(base_profile);
  out_facts->selector = profile->kind;
  return iree_ok_status();
}

static iree_status_t MaterializeTestTargetDefinition(
    loom_builder_t* builder, const loom_resolved_target_t* resolved_target,
    loom_symbol_ref_t symbol, loom_location_id_t location) {
  const loom_target_facts_t* facts = resolved_target->facts;
  const auto build_flags =
      static_cast<loom_test_target_build_flags_t>(facts->explicit_fields);
  loom_string_id_t export_symbol = LOOM_STRING_ID_INVALID;
  if (iree_any_bit_set(build_flags,
                       LOOM_TEST_TARGET_BUILD_FLAG_HAS_EXPORT_SYMBOL)) {
    IREE_RETURN_IF_ERROR(loom_builder_intern_string(
        builder, facts->storage.export_plan.export_symbol, &export_symbol));
  }
  loom_string_id_t contract_set_key = LOOM_STRING_ID_INVALID;
  if (iree_any_bit_set(build_flags,
                       LOOM_TEST_TARGET_BUILD_FLAG_HAS_CONTRACT_SET_KEY)) {
    IREE_RETURN_IF_ERROR(loom_builder_intern_string(
        builder, facts->storage.config.contract_set.spelling,
        &contract_set_key));
  }
  const loom_target_snapshot_t* snapshot = &facts->storage.snapshot;
  const loom_target_export_plan_t* export_plan = &facts->storage.export_plan;
  const loom_target_config_t* config = &facts->storage.config;
  loom_op_t* target_op = nullptr;
  return loom_test_target_build(
      builder, build_flags,
      static_cast<loom_test_target_kind_t>(facts->selector), symbol,
      snapshot->codegen_format, snapshot->artifact_format,
      snapshot->default_pointer_bitwidth, snapshot->index_bitwidth,
      snapshot->offset_bitwidth, snapshot->max_workgroup_size.x,
      snapshot->max_workgroup_size.y, snapshot->max_workgroup_size.z,
      snapshot->max_flat_workgroup_size, snapshot->max_workgroup_storage_bytes,
      snapshot->subgroup_size, snapshot->execution_unit_count,
      snapshot->max_grid_size.x, snapshot->max_grid_size.y,
      snapshot->max_grid_size.z, snapshot->max_flat_grid_size,
      snapshot->max_workgroup_count.x, snapshot->max_workgroup_count.y,
      snapshot->max_workgroup_count.z, snapshot->memory_spaces.generic,
      snapshot->memory_spaces.global, snapshot->memory_spaces.workgroup,
      snapshot->memory_spaces.constant, snapshot->memory_spaces.private_memory,
      snapshot->memory_spaces.host, snapshot->memory_spaces.descriptor,
      export_plan->abi_kind, export_symbol, export_plan->linkage,
      contract_set_key, config->contract_feature_bits, location, &target_op);
}

static const loom_target_profile_type_t kTestProfileType = {
    .name = IREE_SVL("module-specialization-test"),
    .storage_size = sizeof(TestTargetProfile),
    .fact_type = &loom_test_target_fact_type,
    .project_facts = ProjectTestProfileFacts,
    .equal =
        [](const loom_target_profile_t* lhs, const loom_target_profile_t* rhs) {
          return loom_target_profile_equal_common(lhs, rhs) &&
                 reinterpret_cast<const TestTargetProfile*>(lhs)->kind ==
                     reinterpret_cast<const TestTargetProfile*>(rhs)->kind;
        },
};

static const loom_target_provider_t kTestProvider = {
    .profile_type = &kTestProfileType,
    .materialize_definition = MaterializeTestTargetDefinition,
};

static const loom_target_provider_t* const kTestProviders[] = {
    &kTestProvider,
};

static const loom_target_provider_set_t kTestProviderSet =
    loom_target_provider_set_make(kTestProviders,
                                  IREE_ARRAYSIZE(kTestProviders));

class TargetModuleSpecializationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &block_pool_);
    loom_context_initialize(iree_allocator_system(), &context_);
    RegisterDialect(LOOM_DIALECT_FUNC, loom_func_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_TARGET, loom_target_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_TEMPLATE, loom_template_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_TEST, loom_test_dialect_vtables);
    iree_host_size_t parameterized_attr_count = 0;
    const loom_parameterized_attr_descriptor_t* parameterized_attrs =
        loom_target_dialect_parameterized_attrs(&parameterized_attr_count);
    IREE_ASSERT_OK(loom_context_register_parameterized_attrs(
        &context_, LOOM_DIALECT_TARGET, parameterized_attrs,
        parameterized_attr_count));
    IREE_ASSERT_OK(loom_context_finalize(&context_));
    IREE_ASSERT_OK(
        loom_target_environment_initialize(&kTestProviderSet, &environment_));
  }

  void TearDown() override {
    loom_target_environment_deinitialize(&environment_);
    loom_context_deinitialize(&context_);
    iree_arena_block_pool_deinitialize(&block_pool_);
  }

  using DialectVtablesFn =
      const loom_op_vtable_t* const* (*)(iree_host_size_t*);

  void RegisterDialect(loom_dialect_id_t dialect_id, DialectVtablesFn fn) {
    iree_host_size_t vtable_count = 0;
    const loom_op_vtable_t* const* vtables = fn(&vtable_count);
    IREE_ASSERT_OK(loom_context_register_dialect(
        &context_, dialect_id, vtables, static_cast<uint16_t>(vtable_count)));
  }

  ModulePtr Parse(const char* source) {
    loom_module_t* module = nullptr;
    const loom_text_parse_options_t options = {};
    IREE_CHECK_OK(
        loom_text_parse(iree_make_cstring_view(source),
                        IREE_SV("target_module_specialization_test.loom"),
                        &context_, &block_pool_, &options, &module));
    IREE_ASSERT(module != nullptr);
    return ModulePtr(module);
  }

  loom_func_like_t Function(const loom_module_t* module,
                            iree_string_view_t name) {
    const loom_string_id_t name_id = loom_module_lookup_string(module, name);
    IREE_ASSERT(name_id != LOOM_STRING_ID_INVALID);
    const loom_symbol_id_t symbol_id = loom_module_find_symbol(module, name_id);
    IREE_ASSERT(symbol_id != LOOM_SYMBOL_ID_INVALID);
    loom_func_like_t function = loom_func_like_cast(
        module, module->symbols.entries[symbol_id].defining_op);
    IREE_ASSERT(loom_func_like_isa(function));
    return function;
  }

  iree_arena_block_pool_t block_pool_;
  loom_context_t context_;
  loom_target_environment_t environment_;
};

TEST_F(TargetModuleSpecializationTest,
       DeploymentRequirementsSelectCallableExecutionMode) {
  ModulePtr module = Parse(R"(
target.decl @device

func.def public @entry() requires [#target.subgroup.size<7>] {
  func.return
}

func.def @private_helper() requires [#target.subgroup.size<7>] {
  func.return
}

template.decl public target(@device) @family() requires [#target.subgroup.size<64>]

template.def<@family> target(@device) @provider() requires [#target.subgroup.size<64>] {
  template.return
}
)");
  const TestTargetProfile profile = {
      .base =
          {
              .type = &kTestProfileType,
              .target_bundle = loom_target_bundle_table_lookup(
                  &loom_test_target_bundles, LOOM_TEST_TARGET_KIND_QUIRKY),
          },
      .kind = LOOM_TEST_TARGET_KIND_QUIRKY,
  };

  uint32_t error_count = 0;
  IREE_ASSERT_OK(loom_target_specialize_module_deployment_entries(
      &environment_, &profile.base, /*diagnostic_emitter=*/{}, &block_pool_,
      module.get(), &error_count));

  EXPECT_EQ(error_count, 0u);
  EXPECT_TRUE(loom_symbol_ref_is_valid(
      loom_func_like_target(Function(module.get(), IREE_SV("entry")))));
  EXPECT_FALSE(loom_symbol_ref_is_valid(loom_func_like_target(
      Function(module.get(), IREE_SV("private_helper")))));
  EXPECT_TRUE(loom_symbol_ref_is_valid(
      loom_func_like_target(Function(module.get(), IREE_SV("family")))));
  EXPECT_TRUE(loom_symbol_ref_is_valid(
      loom_func_like_target(Function(module.get(), IREE_SV("provider")))));
}

}  // namespace
}  // namespace loom
