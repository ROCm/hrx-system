// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/function_version_projection.h"

#include <string>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/analysis/pipeline/entries.h"
#include "loom/codegen/low/loop_execution.h"
#include "loom/codegen/low/text_asm.h"
#include "loom/format/text/parser.h"
#include "loom/format/text/printer.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/target/ops.h"
#include "loom/ops/test/ops.h"
#include "loom/target/facts_builder.h"
#include "loom/target/provider.h"
#include "loom/target/specialization.h"
#include "loom/target/test/low_registry.h"
#include "loom/target/test/target_records.h"
#include "loom/testing/module_ptr.h"

namespace loom {
namespace {

using ModulePtr = ::loom::testing::ModulePtr;

struct SpecializationResult {
  explicit SpecializationResult(iree_arena_allocator_t* arena) {
    loom_function_version_owner_initialize(arena, &function_versions);
  }

  loom_function_version_owner_t function_versions;
  uint32_t error_count = 0;
};

typedef struct TestTargetProfile {
  // Generic target profile base.
  loom_target_profile_t base;

  // Test target selector projected into facts.
  loom_test_target_kind_t kind;

  // Common target fields explicitly supplied by the profile.
  loom_target_fact_field_set_t explicit_fields;
} TestTargetProfile;

static iree_status_t ProjectTestProfileFacts(
    const loom_target_profile_t* base_profile, iree_arena_allocator_t* arena,
    loom_target_facts_t* out_facts) {
  (void)arena;
  const auto* profile =
      reinterpret_cast<const TestTargetProfile*>(base_profile);
  out_facts->selector = profile->kind;
  out_facts->explicit_fields = profile->explicit_fields;
  return iree_ok_status();
}

static const loom_target_profile_type_t kTestProfileType = {
    .name = IREE_SVL("function-version-projection-test"),
    .storage_size = sizeof(TestTargetProfile),
    .fact_type = &loom_test_target_fact_type,
    .project_facts = ProjectTestProfileFacts,
    .equal =
        [](const loom_target_profile_t* lhs, const loom_target_profile_t* rhs) {
          const auto* lhs_profile =
              reinterpret_cast<const TestTargetProfile*>(lhs);
          const auto* rhs_profile =
              reinterpret_cast<const TestTargetProfile*>(rhs);
          return loom_target_profile_equal_common(lhs, rhs) &&
                 lhs_profile->kind == rhs_profile->kind &&
                 lhs_profile->explicit_fields == rhs_profile->explicit_fields;
        },
};

static iree_status_t MaterializeTestTargetDefinition(
    loom_builder_t* builder, const loom_resolved_target_t* resolved_target,
    loom_symbol_ref_t symbol, loom_location_id_t location) {
  const loom_target_facts_t* facts = resolved_target->facts;
  static_assert(LOOM_TARGET_FACT_FIELD_COUNT_ == 31,
                "test target flags reserve the first 31 bits for common "
                "target facts");
  static_assert(LOOM_TEST_TARGET_BUILD_FLAG_HAS_CODEGEN_FORMAT ==
                    (1u << LOOM_TARGET_FACT_FIELD_CODEGEN_FORMAT),
                "test target flags must follow target fact ordinals");
  static_assert(LOOM_TEST_TARGET_BUILD_FLAG_HAS_CONTRACT_FEATURE_BITS ==
                    (1u << LOOM_TARGET_FACT_FIELD_CONTRACT_FEATURE_BITS),
                "test target flags must follow target fact ordinals");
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

static const loom_target_provider_t kTestProvider = {
    .profile_type = &kTestProfileType,
    .materialize_definition = MaterializeTestTargetDefinition,
};

static const loom_target_provider_t kMissingMaterializerProvider = {
    .profile_type = &kTestProfileType,
};

static const loom_target_provider_t* const kTestProviders[] = {
    &kTestProvider,
};

static const loom_target_provider_set_t kTestProviderSet =
    loom_target_provider_set_make(kTestProviders,
                                  IREE_ARRAYSIZE(kTestProviders));

static const loom_target_provider_t* const kMissingMaterializerProviders[] = {
    &kMissingMaterializerProvider,
};

static const loom_target_provider_set_t kMissingMaterializerProviderSet =
    loom_target_provider_set_make(
        kMissingMaterializerProviders,
        IREE_ARRAYSIZE(kMissingMaterializerProviders));

static TestTargetProfile MakeTestProfile(
    loom_test_target_kind_t kind,
    loom_target_fact_field_set_t explicit_fields = 0) {
  return TestTargetProfile{
      .base =
          {
              .type = &kTestProfileType,
              .target_bundle = loom_target_bundle_table_lookup(
                  &loom_test_target_bundles, kind),
          },
      .kind = kind,
      .explicit_fields = explicit_fields,
  };
}

class TargetFunctionVersionProjectionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &block_pool_);
    loom_context_initialize(iree_allocator_system(), &context_);
    RegisterDialect(LOOM_DIALECT_FUNC, loom_func_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_LOW, loom_low_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_TARGET, loom_target_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_TEST, loom_test_dialect_vtables);
    IREE_ASSERT_OK(loom_context_finalize(&context_));
    loom_test_low_descriptor_registry_initialize(&low_registry_);
    IREE_ASSERT_OK(
        loom_target_environment_initialize(&kTestProviderSet, &environment_));
    iree_arena_initialize(&block_pool_, &version_arena_);
  }

  void TearDown() override {
    iree_arena_deinitialize(&version_arena_);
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
    loom_text_parse_options_t options = {
        .diagnostic_sink = {loom_diagnostic_stderr_sink, nullptr},
    };
    loom_low_descriptor_text_asm_environment_initialize(
        &low_registry_.registry, &options.low_asm_environment);
    IREE_CHECK_OK(
        loom_text_parse(iree_make_cstring_view(source),
                        IREE_SV("function_version_projection_test.loom"),
                        &context_, &block_pool_, &options, &module));
    IREE_ASSERT(module != nullptr);
    return ModulePtr(module);
  }

  std::string Print(const loom_module_t* module) {
    iree_string_builder_t builder;
    iree_string_builder_initialize(iree_allocator_system(), &builder);
    IREE_CHECK_OK(loom_text_print_module_to_builder(module, &builder,
                                                    LOOM_TEXT_PRINT_DEFAULT));
    std::string text(iree_string_builder_buffer(&builder),
                     iree_string_builder_size(&builder));
    iree_string_builder_deinitialize(&builder);
    return text;
  }

  loom_symbol_id_t FindSymbol(const loom_module_t* module,
                              iree_string_view_t name) {
    const loom_string_id_t name_id = loom_module_lookup_string(module, name);
    IREE_ASSERT(name_id != LOOM_STRING_ID_INVALID);
    const loom_symbol_id_t symbol_id = loom_module_find_symbol(module, name_id);
    IREE_ASSERT(symbol_id != LOOM_SYMBOL_ID_INVALID);
    return symbol_id;
  }

  loom_func_like_t FindFunction(loom_module_t* module,
                                iree_string_view_t name) {
    const loom_symbol_id_t symbol_id = FindSymbol(module, name);
    loom_func_like_t function = loom_func_like_cast(
        module, module->symbols.entries[symbol_id].defining_op);
    IREE_ASSERT(loom_func_like_isa(function));
    return function;
  }

  iree_string_view_t FunctionTargetName(loom_module_t* module,
                                        iree_string_view_t function_name) {
    const loom_symbol_ref_t target_ref =
        loom_func_like_target(FindFunction(module, function_name));
    IREE_ASSERT(loom_symbol_ref_is_valid(target_ref));
    IREE_ASSERT_EQ(target_ref.module_id, 0);
    return loom_string_table_get(
        &module->strings,
        module->symbols.entries[target_ref.symbol_id].name_id);
  }

  const loom_op_t* FunctionTarget(loom_module_t* module,
                                  iree_string_view_t function_name) {
    const loom_symbol_ref_t target_ref =
        loom_func_like_target(FindFunction(module, function_name));
    IREE_ASSERT(loom_symbol_ref_is_valid(target_ref));
    IREE_ASSERT_EQ(target_ref.module_id, 0);
    return module->symbols.entries[target_ref.symbol_id].defining_op;
  }

  iree_host_size_t CountTestTargets(const loom_module_t* module) {
    iree_host_size_t count = 0;
    for (loom_symbol_id_t symbol_id = 0; symbol_id < module->symbols.count;
         ++symbol_id) {
      if (loom_test_target_isa(
              module->symbols.entries[symbol_id].defining_op)) {
        ++count;
      }
    }
    return count;
  }

  SpecializationResult Specialize(
      loom_module_t* module,
      const loom_target_specialization_request_t* requests,
      iree_host_size_t request_count) {
    return SpecializeWithEnvironment(&environment_, module, requests,
                                     request_count);
  }

  SpecializationResult SpecializeWithEnvironment(
      const loom_target_environment_t* environment, loom_module_t* module,
      const loom_target_specialization_request_t* requests,
      iree_host_size_t request_count) {
    SpecializationResult result(&version_arena_);
    IREE_CHECK_OK(loom_target_specialize_functions(environment, module,
                                                   {
                                                       .values = requests,
                                                       .count = request_count,
                                                   },
                                                   /*bindings=*/{},
                                                   /*diagnostic_emitter=*/{},
                                                   &result.function_versions,
                                                   &result.error_count));
    IREE_ASSERT_EQ(result.error_count, 0u);
    return result;
  }

  ModulePtr Project(const loom_module_t* source_module,
                    const loom_function_version_list_t* function_versions,
                    loom_function_version_owner_t* out_versions = nullptr) {
    loom_module_t* projected_module = nullptr;
    IREE_CHECK_OK(loom_target_function_versions_project_module(
        source_module, function_versions, &block_pool_, iree_allocator_system(),
        out_versions, &projected_module));
    return ModulePtr(projected_module);
  }

  void InitializeFacts(loom_test_target_kind_t kind,
                       loom_target_fact_field_set_t explicit_fields,
                       loom_target_facts_t* out_facts) {
    loom_target_facts_builder_initialize(
        &loom_test_target_fact_type,
        loom_target_bundle_table_lookup(&loom_test_target_bundles, kind),
        out_facts);
    out_facts->selector = kind;
    out_facts->explicit_fields = explicit_fields;
  }

  loom_target_function_version_t MakeVersion(
      loom_module_t* module, iree_string_view_t function_name,
      const loom_target_provider_t* provider,
      const loom_target_facts_t* facts) {
    return loom_target_function_version_t{
        .base =
            {
                .type = &loom_target_function_version_type,
                .function = FindFunction(module, function_name),
            },
        .authored_target_name = {},
        .target_requirement_facts = nullptr,
        .resolved_target =
            {
                .provider = provider,
                .facts = facts,
            },
        .target_context_ordinal = 0,
        .authored_target_is_exact = false,
        .function_target_facts = facts,
    };
  }

  iree_arena_block_pool_t block_pool_;
  loom_context_t context_;
  loom_target_environment_t environment_;
  loom_target_low_descriptor_registry_t low_registry_;
  iree_arena_allocator_t version_arena_;
};

TEST_F(TargetFunctionVersionProjectionTest,
       NoVersionsProducesAnExactIndependentClone) {
  ModulePtr source = Parse(R"(
test.target<low_core> @authored

func.def public target(@authored) @entry() {
  func.return
}
)");
  const std::string source_text = Print(source.get());
  loom_op_t* source_function = FindFunction(source.get(), IREE_SV("entry")).op;

  ModulePtr projected = Project(source.get(), /*function_versions=*/nullptr);

  ASSERT_NE(projected, nullptr);
  EXPECT_NE(projected.get(), source.get());
  EXPECT_NE(FindFunction(projected.get(), IREE_SV("entry")).op,
            source_function);
  EXPECT_EQ(Print(projected.get()), source_text);
  EXPECT_EQ(Print(source.get()), source_text);
}

TEST_F(TargetFunctionVersionProjectionTest,
       LoopExecutionFactsOutliveProjectedSourceModule) {
  ModulePtr source = Parse(R"(
low.func.def public target<test.low.core> @entry(
    %condition: reg<test.i32>) asm {
  low.br ^header
^header:
  low.cond_br %condition, ^body, ^exit : reg<test.i32>
^body:
  low.br ^header
^exit:
  low.return
}
)");
  loom_target_facts_t facts = {};
  InitializeFacts(LOOM_TEST_TARGET_KIND_LOW_CORE, 0, &facts);
  loom_target_function_version_t version =
      MakeVersion(source.get(), IREE_SV("entry"), &kTestProvider, &facts);
  IREE_ASSERT_OK(loom_low_loop_execution_map_allocate(&source->arena,
                                                      &version.loop_execution));
  loom_block_t* source_header =
      loom_region_block(loom_func_like_body(version.base.function), 1);
  IREE_ASSERT_OK(loom_low_loop_execution_map_insert(
      version.loop_execution, source_header->last_op,
      {.trip_count = 6, .count_kind = LOOM_LOW_LOOP_EXECUTION_COUNT_EXACT}));
  loom_function_version_t* version_values[] = {&version.base};
  const loom_function_version_list_t versions = {
      .values = version_values,
      .count = IREE_ARRAYSIZE(version_values),
  };

  iree_arena_allocator_t clone_arena;
  iree_arena_initialize(&block_pool_, &clone_arena);
  loom_function_version_owner_t cloned_versions;
  loom_function_version_owner_initialize(&clone_arena, &cloned_versions);
  ModulePtr projected = Project(source.get(), &versions, &cloned_versions);
  source.reset();

  ASSERT_EQ(cloned_versions.list.count, 1u);
  const auto* cloned_version =
      loom_target_function_version_const_cast(cloned_versions.list.values[0]);
  ASSERT_NE(cloned_version, nullptr);
  ASSERT_NE(cloned_version->loop_execution, nullptr);
  const loom_region_t* projected_body =
      loom_func_like_body(cloned_version->base.function);
  const loom_block_t* projected_header =
      loom_region_const_block(projected_body, 1);
  ASSERT_TRUE(loom_low_cond_br_isa(projected_header->last_op));
  iree_arena_allocator_t scratch_arena;
  iree_arena_initialize(&block_pool_, &scratch_arena);
  loom_low_loop_execution_index_t index = {};
  IREE_ASSERT_OK(loom_low_loop_execution_index_build(
      cloned_version->loop_execution, projected_body, &scratch_arena, &index));
  const loom_low_loop_execution_facts_t* cloned_facts =
      loom_low_loop_execution_index_lookup(&index, projected_header);
  ASSERT_NE(cloned_facts, nullptr);
  EXPECT_EQ(cloned_facts->trip_count, 6u);
  EXPECT_EQ(cloned_facts->count_kind, LOOM_LOW_LOOP_EXECUTION_COUNT_EXACT);
  iree_arena_deinitialize(&scratch_arena);
  iree_arena_deinitialize(&clone_arena);
}

TEST_F(TargetFunctionVersionProjectionTest,
       SharedTargetlessContextMaterializesOnce) {
  ModulePtr source = Parse(R"(
func.def public @left() {
  func.return
}

func.def public @right() {
  func.return
}
)");
  const TestTargetProfile profile =
      MakeTestProfile(LOOM_TEST_TARGET_KIND_LOW_CORE);
  const loom_target_specialization_request_t requests[] = {
      {
          .function_ref = loom_func_like_callee(
              FindFunction(source.get(), IREE_SV("left"))),
          .target_profile = &profile.base,
      },
      {
          .function_ref = loom_func_like_callee(
              FindFunction(source.get(), IREE_SV("right"))),
          .target_profile = &profile.base,
      },
  };
  const SpecializationResult specialization =
      Specialize(source.get(), requests, IREE_ARRAYSIZE(requests));
  ASSERT_EQ(specialization.function_versions.list.count, 2u);
  const auto* left_version = loom_target_function_version_const_cast(
      specialization.function_versions.list.values[0]);
  const auto* right_version = loom_target_function_version_const_cast(
      specialization.function_versions.list.values[1]);
  ASSERT_NE(left_version, nullptr);
  ASSERT_NE(right_version, nullptr);
  EXPECT_EQ(left_version->target_context_ordinal,
            right_version->target_context_ordinal);
  const iree_host_size_t source_symbol_count = source->symbols.count;
  const std::string source_text = Print(source.get());

  ModulePtr projected =
      Project(source.get(), &specialization.function_versions.list);

  EXPECT_EQ(source->symbols.count, source_symbol_count);
  EXPECT_EQ(Print(source.get()), source_text);
  EXPECT_EQ(projected->symbols.count, source_symbol_count + 1);
  EXPECT_EQ(CountTestTargets(projected.get()), 1u);
  EXPECT_TRUE(iree_string_view_equal(
      FunctionTargetName(projected.get(), IREE_SV("left")),
      IREE_SV("__loom_target_context_0_0")));
  EXPECT_TRUE(iree_string_view_equal(
      FunctionTargetName(projected.get(), IREE_SV("right")),
      IREE_SV("__loom_target_context_0_0")));

  const loom_op_t* left = FindFunction(source.get(), IREE_SV("left")).op;
  IREE_ASSERT_OK(loom_target_function_versions_bind_module(
      source.get(), &specialization.function_versions.list, &version_arena_));
  EXPECT_EQ(FindFunction(source.get(), IREE_SV("left")).op, left);
  EXPECT_EQ(Print(source.get()), Print(projected.get()));
}

TEST_F(TargetFunctionVersionProjectionTest,
       InexactAuthoredContextMaterializesResolvedDefinition) {
  ModulePtr source = Parse(R"(
test.target<low_core> @requirement

func.def public target(@requirement) @entry() {
  func.return
}
)");
  loom_target_fact_field_set_t explicit_fields = 0;
  loom_target_fact_field_set_insert(&explicit_fields,
                                    LOOM_TARGET_FACT_FIELD_INDEX_BITWIDTH);
  const TestTargetProfile profile =
      MakeTestProfile(LOOM_TEST_TARGET_KIND_LOW_CORE, explicit_fields);
  const loom_target_specialization_request_t request = {
      .function_ref =
          loom_func_like_callee(FindFunction(source.get(), IREE_SV("entry"))),
      .target_profile = &profile.base,
  };
  const SpecializationResult specialization =
      Specialize(source.get(), &request, 1);
  const auto* version = loom_target_function_version_const_cast(
      specialization.function_versions.list.values[0]);
  ASSERT_NE(version, nullptr);
  EXPECT_FALSE(version->authored_target_is_exact);
  const iree_host_size_t source_symbol_count = source->symbols.count;

  ModulePtr projected =
      Project(source.get(), &specialization.function_versions.list);

  const loom_op_t* projected_target =
      FunctionTarget(projected.get(), IREE_SV("entry"));
  EXPECT_EQ(projected->symbols.count, source_symbol_count + 1);
  EXPECT_EQ(CountTestTargets(projected.get()), 2u);
  EXPECT_TRUE(iree_string_view_equal(
      FunctionTargetName(projected.get(), IREE_SV("entry")),
      IREE_SV("__loom_target_context_0_0")));
  ASSERT_TRUE(loom_test_target_isa(projected_target));
  EXPECT_EQ(loom_test_target_kind(projected_target),
            LOOM_TEST_TARGET_KIND_LOW_CORE);
  ASSERT_TRUE(loom_test_target_has_index_bitwidth(projected_target));
  EXPECT_EQ(loom_test_target_index_bitwidth(projected_target), 64);
}

TEST_F(TargetFunctionVersionProjectionTest,
       MaterializedDefinitionsFollowAppendedSymbolOrder) {
  ModulePtr source = Parse(R"(
func.def public @entry() {
  func.return
}
)");
  loom_target_facts_t facts = {};
  InitializeFacts(LOOM_TEST_TARGET_KIND_LOW_CORE, 0, &facts);
  loom_target_function_version_t version =
      MakeVersion(source.get(), IREE_SV("entry"), &kTestProvider, &facts);
  loom_function_version_t* version_values[] = {&version.base};
  const loom_function_version_list_t versions = {
      .values = version_values,
      .count = IREE_ARRAYSIZE(version_values),
  };

  ModulePtr projected = Project(source.get(), &versions);

  ASSERT_EQ(projected->symbols.count, 2u);
  const loom_symbol_t* target_symbol = &projected->symbols.entries[1];
  ASSERT_TRUE(loom_test_target_isa(target_symbol->defining_op));
  EXPECT_EQ(loom_module_block(projected.get())->last_op,
            target_symbol->defining_op);
  const std::string projected_text = Print(projected.get());
  ModulePtr reparsed = Parse(projected_text.c_str());
  EXPECT_EQ(Print(reparsed.get()), projected_text);
}

TEST_F(TargetFunctionVersionProjectionTest,
       ProjectsAnExactAuthoredDefinitionDirectly) {
  ModulePtr source = Parse(R"(
test.target<low_core> @exact

func.def public target(@exact) @entry() {
  func.return
}
)");
  const TestTargetProfile profile =
      MakeTestProfile(LOOM_TEST_TARGET_KIND_LOW_CORE);
  const loom_target_specialization_request_t request = {
      .function_ref =
          loom_func_like_callee(FindFunction(source.get(), IREE_SV("entry"))),
      .target_profile = &profile.base,
  };
  const SpecializationResult specialization =
      Specialize(source.get(), &request, 1);
  const iree_host_size_t source_symbol_count = source->symbols.count;

  iree_arena_allocator_t clone_arena;
  iree_arena_initialize(&block_pool_, &clone_arena);
  loom_function_version_owner_t cloned_versions;
  loom_function_version_owner_initialize(&clone_arena, &cloned_versions);
  ModulePtr projected = Project(
      source.get(), &specialization.function_versions.list, &cloned_versions);
  source.reset();
  iree_arena_reset(&version_arena_);

  ASSERT_EQ(cloned_versions.list.count, 1u);
  const auto* cloned_version =
      loom_target_function_version_const_cast(cloned_versions.list.values[0]);
  EXPECT_EQ(
      cloned_version->base.function.op,
      projected->symbols.entries[FindSymbol(projected.get(), IREE_SV("entry"))]
          .defining_op);
  EXPECT_TRUE(iree_string_view_equal(cloned_version->authored_target_name,
                                     IREE_SV("exact")));
  EXPECT_EQ(cloned_version->function_target_facts->selector,
            LOOM_TEST_TARGET_KIND_LOW_CORE);
  EXPECT_EQ(cloned_version->function_target_facts->storage.config
                .schedule_model_stable_id,
            UINT64_C(0x235c515ddcc8fd92));
  EXPECT_TRUE(cloned_version->authored_target_is_exact);
  EXPECT_EQ(projected->symbols.count, source_symbol_count);
  EXPECT_EQ(CountTestTargets(projected.get()), 1u);
  EXPECT_TRUE(iree_string_view_equal(
      FunctionTargetName(projected.get(), IREE_SV("entry")), IREE_SV("exact")));
  iree_arena_deinitialize(&clone_arena);
}

TEST_F(TargetFunctionVersionProjectionTest,
       SharedExactContextProjectsOneAuthoredDefinition) {
  ModulePtr source = Parse(R"(
test.target<low_core> @exact

func.def public target(@exact) @first() {
  func.return
}

func.def public target(@exact) @second() {
  func.return
}
)");
  const TestTargetProfile profile =
      MakeTestProfile(LOOM_TEST_TARGET_KIND_LOW_CORE);
  const loom_target_specialization_request_t requests[] = {
      {
          .function_ref = loom_func_like_callee(
              FindFunction(source.get(), IREE_SV("first"))),
          .target_profile = &profile.base,
      },
      {
          .function_ref = loom_func_like_callee(
              FindFunction(source.get(), IREE_SV("second"))),
          .target_profile = &profile.base,
      },
  };
  const SpecializationResult specialization =
      Specialize(source.get(), requests, IREE_ARRAYSIZE(requests));
  const auto* first_version = loom_target_function_version_const_cast(
      specialization.function_versions.list.values[0]);
  const auto* second_version = loom_target_function_version_const_cast(
      specialization.function_versions.list.values[1]);
  ASSERT_NE(first_version, nullptr);
  ASSERT_NE(second_version, nullptr);
  EXPECT_TRUE(first_version->authored_target_is_exact);
  EXPECT_TRUE(second_version->authored_target_is_exact);
  EXPECT_EQ(first_version->target_context_ordinal,
            second_version->target_context_ordinal);

  ModulePtr projected =
      Project(source.get(), &specialization.function_versions.list);

  EXPECT_EQ(CountTestTargets(projected.get()), 1u);
  EXPECT_TRUE(iree_string_view_equal(
      FunctionTargetName(projected.get(), IREE_SV("first")), IREE_SV("exact")));
  EXPECT_TRUE(iree_string_view_equal(
      FunctionTargetName(projected.get(), IREE_SV("second")),
      IREE_SV("exact")));
}

TEST_F(TargetFunctionVersionProjectionTest,
       ExactContextWitnessBindsEarlierInheritedVersion) {
  ModulePtr source = Parse(R"(
test.target<low_core> @exact

func.def public @inherited() {
  func.return
}

func.def public target(@exact) @witness() {
  func.return
}
)");
  loom_target_facts_t facts = {};
  InitializeFacts(LOOM_TEST_TARGET_KIND_LOW_CORE, 0, &facts);
  loom_target_function_version_t inherited_version =
      MakeVersion(source.get(), IREE_SV("inherited"),
                  &kMissingMaterializerProvider, &facts);
  loom_target_function_version_t witness_version = MakeVersion(
      source.get(), IREE_SV("witness"), &kMissingMaterializerProvider, &facts);
  witness_version.authored_target_name = IREE_SV("exact");
  witness_version.target_requirement_facts = &facts;
  witness_version.authored_target_is_exact = true;
  loom_function_version_t* version_values[] = {
      &inherited_version.base,
      &witness_version.base,
  };
  const loom_function_version_list_t versions = {
      .values = version_values,
      .count = IREE_ARRAYSIZE(version_values),
  };

  ModulePtr projected = Project(source.get(), &versions);

  EXPECT_EQ(CountTestTargets(projected.get()), 1u);
  EXPECT_TRUE(iree_string_view_equal(
      FunctionTargetName(projected.get(), IREE_SV("inherited")),
      IREE_SV("exact")));
  EXPECT_TRUE(iree_string_view_equal(
      FunctionTargetName(projected.get(), IREE_SV("witness")),
      IREE_SV("exact")));

  IREE_ASSERT_OK(loom_target_function_versions_bind_module(
      source.get(), &versions, &version_arena_));
  EXPECT_EQ(source->symbols.count, projected->symbols.count);
  EXPECT_EQ(Print(source.get()), Print(projected.get()));
}

TEST_F(TargetFunctionVersionProjectionTest,
       EquivalentIndependentProfilesRemainDistinctContexts) {
  ModulePtr source = Parse(R"(
func.def public @left() {
  func.return
}

func.def public @right() {
  func.return
}
)");
  const TestTargetProfile left_profile =
      MakeTestProfile(LOOM_TEST_TARGET_KIND_LOW_CORE);
  const TestTargetProfile right_profile =
      MakeTestProfile(LOOM_TEST_TARGET_KIND_LOW_CORE);
  const loom_target_specialization_request_t requests[] = {
      {
          .function_ref = loom_func_like_callee(
              FindFunction(source.get(), IREE_SV("left"))),
          .target_profile = &left_profile.base,
      },
      {
          .function_ref = loom_func_like_callee(
              FindFunction(source.get(), IREE_SV("right"))),
          .target_profile = &right_profile.base,
      },
  };
  const SpecializationResult specialization =
      Specialize(source.get(), requests, IREE_ARRAYSIZE(requests));
  const auto* left_version = loom_target_function_version_const_cast(
      specialization.function_versions.list.values[0]);
  const auto* right_version = loom_target_function_version_const_cast(
      specialization.function_versions.list.values[1]);
  ASSERT_NE(left_version, nullptr);
  ASSERT_NE(right_version, nullptr);
  EXPECT_NE(left_version->target_context_ordinal,
            right_version->target_context_ordinal);
  EXPECT_TRUE(
      loom_target_facts_are_equivalent(left_version->resolved_target.facts,
                                       right_version->resolved_target.facts));

  ModulePtr projected =
      Project(source.get(), &specialization.function_versions.list);

  EXPECT_EQ(CountTestTargets(projected.get()), 2u);
  EXPECT_FALSE(iree_string_view_equal(
      FunctionTargetName(projected.get(), IREE_SV("left")),
      FunctionTargetName(projected.get(), IREE_SV("right"))));
}

TEST_F(TargetFunctionVersionProjectionTest,
       ErasurePreservesSparseContextIdentityThroughProjection) {
  ModulePtr source = Parse(R"(
func.def @left() { func.return }
func.def public @right() { func.return }
func.def @tail() { func.return }
)");
  const TestTargetProfile left_profile =
      MakeTestProfile(LOOM_TEST_TARGET_KIND_LOW_CORE);
  const TestTargetProfile right_profile =
      MakeTestProfile(LOOM_TEST_TARGET_KIND_QUIRKY);
  const loom_target_specialization_request_t requests[] = {
      {loom_func_like_callee(FindFunction(source.get(), IREE_SV("left"))),
       &left_profile.base},
      {loom_func_like_callee(FindFunction(source.get(), IREE_SV("right"))),
       &right_profile.base},
  };
  SpecializationResult specialization =
      Specialize(source.get(), requests, IREE_ARRAYSIZE(requests));
  auto* owner = &specialization.function_versions;
  ASSERT_EQ(owner->list.count, 2u);
  const auto* survivor =
      loom_target_function_version_const_cast(owner->list.values[1]);
  ASSERT_NE(survivor, nullptr);
  const auto context_ordinal = survivor->target_context_ordinal;
  ASSERT_GT(context_ordinal, 0u);

  IREE_ASSERT_OK(loom_op_erase(source.get(),
                               FindFunction(source.get(), IREE_SV("left")).op));
  EXPECT_EQ(loom_function_version_owner_prune_erased(owner), 1u);
  IREE_ASSERT_OK(loom_op_erase(source.get(),
                               FindFunction(source.get(), IREE_SV("tail")).op));

  // While the entry is externally bound, compaction can remove the tail
  // but must leave the erased first symbol vacant in both modules.
  const auto entry = requests[1].function_ref;
  iree_host_size_t removed_symbol_count = 0;
  IREE_ASSERT_OK(loom_module_compact_symbols_preserving_symbol_refs(
      source.get(), &entry, 1, &version_arena_, &removed_symbol_count));
  EXPECT_EQ(removed_symbol_count, 1u);
  EXPECT_EQ(source->symbols.entries[0].name_id, LOOM_STRING_ID_INVALID);
  ModulePtr snapshot = Project(source.get(), &owner->list);
  EXPECT_EQ(snapshot->symbols.entries[0].name_id, LOOM_STRING_ID_INVALID);
  const auto snapshot_entry = FindFunction(snapshot.get(), IREE_SV("right"));
  EXPECT_EQ(loom_func_like_callee(snapshot_entry).symbol_id, entry.symbol_id);

  // Once unbound the entry may move, but its target context stays unchanged.
  IREE_ASSERT_OK(loom_module_compact_symbols(source.get(), &version_arena_,
                                             &removed_symbol_count));
  EXPECT_EQ(removed_symbol_count, 1u);
  ASSERT_EQ(owner->list.count, 1u);
  EXPECT_EQ(owner->list.values[0], &survivor->base);
  EXPECT_EQ(survivor->target_context_ordinal, context_ordinal);
  EXPECT_GE(context_ordinal, owner->list.count);

  ModulePtr projected = Project(source.get(), &owner->list);

  EXPECT_EQ(CountTestTargets(projected.get()), 1u);
  EXPECT_EQ(
      loom_test_target_kind(FunctionTarget(projected.get(), IREE_SV("right"))),
      LOOM_TEST_TARGET_KIND_QUIRKY);
  EXPECT_EQ(survivor->target_context_ordinal, context_ordinal);
}

TEST_F(TargetFunctionVersionProjectionTest,
       HeterogeneousTargetsUseDeterministicSourceSymbolOrder) {
  ModulePtr source = Parse(R"(
func.def public @low_entry() {
  func.return
}

func.def public @low_entry_copy() {
  func.return
}

func.def public @quirky_entry() {
  func.return
}

func.def @__loom_target_context_0_17() {
  func.return
}
)");
  const TestTargetProfile low_profile =
      MakeTestProfile(LOOM_TEST_TARGET_KIND_LOW_CORE);
  const TestTargetProfile quirky_profile =
      MakeTestProfile(LOOM_TEST_TARGET_KIND_QUIRKY);
  const loom_target_specialization_request_t requests[] = {
      {
          .function_ref = loom_func_like_callee(
              FindFunction(source.get(), IREE_SV("quirky_entry"))),
          .target_profile = &quirky_profile.base,
      },
      {
          .function_ref = loom_func_like_callee(
              FindFunction(source.get(), IREE_SV("low_entry_copy"))),
          .target_profile = &low_profile.base,
      },
      {
          .function_ref = loom_func_like_callee(
              FindFunction(source.get(), IREE_SV("low_entry"))),
          .target_profile = &low_profile.base,
      },
  };
  const SpecializationResult specialization =
      Specialize(source.get(), requests, IREE_ARRAYSIZE(requests));

  ModulePtr first =
      Project(source.get(), &specialization.function_versions.list);
  ModulePtr second =
      Project(source.get(), &specialization.function_versions.list);

  EXPECT_EQ(Print(first.get()), Print(second.get()));
  EXPECT_EQ(CountTestTargets(first.get()), 2u);
  EXPECT_TRUE(iree_string_view_equal(
      FunctionTargetName(first.get(), IREE_SV("low_entry")),
      IREE_SV("__loom_target_context_1_0")));
  EXPECT_TRUE(iree_string_view_equal(
      FunctionTargetName(first.get(), IREE_SV("low_entry_copy")),
      IREE_SV("__loom_target_context_1_0")));
  EXPECT_TRUE(iree_string_view_equal(
      FunctionTargetName(first.get(), IREE_SV("quirky_entry")),
      IREE_SV("__loom_target_context_1_1")));
  EXPECT_EQ(
      loom_test_target_kind(FunctionTarget(first.get(), IREE_SV("low_entry"))),
      LOOM_TEST_TARGET_KIND_LOW_CORE);
  EXPECT_EQ(loom_test_target_kind(
                FunctionTarget(first.get(), IREE_SV("quirky_entry"))),
            LOOM_TEST_TARGET_KIND_QUIRKY);
}

TEST_F(TargetFunctionVersionProjectionTest,
       ExactAuthoredContextDoesNotRequireMaterializer) {
  ModulePtr source = Parse(R"(
test.target<low_core> @exact

func.def public target(@exact) @entry() {
  func.return
}
)");
  loom_target_environment_t environment = {};
  IREE_ASSERT_OK(loom_target_environment_initialize(
      &kMissingMaterializerProviderSet, &environment));
  const TestTargetProfile profile =
      MakeTestProfile(LOOM_TEST_TARGET_KIND_LOW_CORE);
  const loom_target_specialization_request_t request = {
      .function_ref =
          loom_func_like_callee(FindFunction(source.get(), IREE_SV("entry"))),
      .target_profile = &profile.base,
  };
  const SpecializationResult specialization =
      SpecializeWithEnvironment(&environment, source.get(), &request, 1);
  loom_target_environment_deinitialize(&environment);
  const auto* version = loom_target_function_version_const_cast(
      specialization.function_versions.list.values[0]);
  ASSERT_NE(version, nullptr);
  EXPECT_TRUE(version->authored_target_is_exact);

  ModulePtr projected =
      Project(source.get(), &specialization.function_versions.list);

  EXPECT_EQ(CountTestTargets(projected.get()), 1u);
  EXPECT_TRUE(iree_string_view_equal(
      FunctionTargetName(projected.get(), IREE_SV("entry")), IREE_SV("exact")));
}

TEST_F(TargetFunctionVersionProjectionTest,
       TargetlessContextRequiresProviderMaterializer) {
  ModulePtr source = Parse(R"(
func.def public @entry() {
  func.return
}
)");
  loom_target_environment_t environment = {};
  IREE_ASSERT_OK(loom_target_environment_initialize(
      &kMissingMaterializerProviderSet, &environment));
  const TestTargetProfile profile =
      MakeTestProfile(LOOM_TEST_TARGET_KIND_LOW_CORE);
  const loom_target_specialization_request_t request = {
      .function_ref =
          loom_func_like_callee(FindFunction(source.get(), IREE_SV("entry"))),
      .target_profile = &profile.base,
  };
  const SpecializationResult specialization =
      SpecializeWithEnvironment(&environment, source.get(), &request, 1);
  loom_target_environment_deinitialize(&environment);
  loom_module_t* projected_module = nullptr;

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_FAILED_PRECONDITION,
      loom_target_function_versions_project_module(
          source.get(), &specialization.function_versions.list, &block_pool_,
          iree_allocator_system(), nullptr, &projected_module));
  EXPECT_EQ(projected_module, nullptr);
}

TEST_F(TargetFunctionVersionProjectionTest,
       RejectsAFunctionVersionFromAnotherModule) {
  ModulePtr source = Parse(R"(
func.def public @entry() {
  func.return
}
)");
  ModulePtr foreign = Parse(R"(
func.def public @entry() {
  func.return
}
)");
  loom_target_facts_t facts = {};
  InitializeFacts(LOOM_TEST_TARGET_KIND_LOW_CORE, 0, &facts);
  loom_target_function_version_t version =
      MakeVersion(foreign.get(), IREE_SV("entry"), &kTestProvider, &facts);
  loom_function_version_t* version_values[] = {&version.base};
  const loom_function_version_list_t versions = {
      .values = version_values,
      .count = IREE_ARRAYSIZE(version_values),
  };
  loom_module_t* projected_module = nullptr;

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_FAILED_PRECONDITION,
      loom_target_function_versions_project_module(
          source.get(), &versions, &block_pool_, iree_allocator_system(),
          nullptr, &projected_module));
  EXPECT_EQ(projected_module, nullptr);
}

TEST_F(TargetFunctionVersionProjectionTest,
       RejectsAnUnrepresentableFunctionVersion) {
  ModulePtr source = Parse(R"(
func.def public @entry() {
  func.return
}
)");
  const loom_function_version_type_t other_type = {
      .name = IREE_SVL("other"),
  };
  loom_function_version_t version = {
      .type = &other_type,
      .function = FindFunction(source.get(), IREE_SV("entry")),
  };
  loom_function_version_t* version_values[] = {&version};
  const loom_function_version_list_t versions = {
      .values = version_values,
      .count = IREE_ARRAYSIZE(version_values),
  };
  loom_module_t* projected_module = nullptr;

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_FAILED_PRECONDITION,
      loom_target_function_versions_project_module(
          source.get(), &versions, &block_pool_, iree_allocator_system(),
          nullptr, &projected_module));
  EXPECT_EQ(projected_module, nullptr);
}

TEST_F(TargetFunctionVersionProjectionTest,
       PipelineScopesRemainSharedAfterSourceCompilationRetirement) {
  loom_module_t* allocated = nullptr;
  IREE_ASSERT_OK(loom_module_allocate(&context_, IREE_SV("entries"),
                                      &block_pool_, nullptr,
                                      iree_allocator_system(), &allocated));
  ModulePtr source(allocated);
  loom_builder_t builder;
  loom_builder_initialize(source.get(), &source->arena,
                          loom_module_block(source.get()), &builder);
  const TestTargetProfile profile =
      MakeTestProfile(LOOM_TEST_TARGET_KIND_LOW_CORE);
  loom_target_specialization_request_t requests[5] = {};
  const char* names[] = {"root", "start", "retire", "other", "ordinary"};
  for (size_t i = 0; i < IREE_ARRAYSIZE(names); ++i) {
    loom_builder_enter_region(&builder, nullptr, source->body);
    loom_string_id_t name;
    IREE_ASSERT_OK(loom_module_intern_string(
        source.get(), iree_make_cstring_view(names[i]), &name));
    loom_symbol_ref_t symbol = {};
    IREE_ASSERT_OK(
        loom_module_add_symbol(source.get(), name, &symbol.symbol_id));
    loom_op_t* function;
    IREE_ASSERT_OK(loom_func_def_build(
        &builder, 0, 0, 0, 0, 0, 0, 0, 0, loom_symbol_ref_null(),
        loom_attr_absent(), 0, loom_named_attr_slice_empty(),
        LOOM_STRING_ID_INVALID, loom_named_attr_slice_empty(), symbol, nullptr,
        0, iree_const_byte_span_empty(), nullptr, 0, nullptr, 0,
        loom_parameterized_attr_array_empty(), nullptr, 0,
        LOOM_LOCATION_UNKNOWN, &function));
    loom_builder_enter_region(&builder, function, loom_func_def_body(function));
    loom_op_t* returned;
    IREE_ASSERT_OK(loom_func_return_build(&builder, nullptr, 0,
                                          LOOM_LOCATION_UNKNOWN, &returned));
    requests[i] = {.function_ref = symbol, .target_profile = &profile.base};
  }
  auto specialization =
      Specialize(source.get(), requests, IREE_ARRAYSIZE(requests));
  ASSERT_EQ(specialization.function_versions.list.count, 5u);

  constexpr auto none = IREE_HOST_SIZE_MAX;
  const loom_pipeline_lifetime_t nodes[] = {
      {LOOM_PIPELINE_LIFETIME_CONCURRENT, 0, none, 1, none},
      {LOOM_PIPELINE_LIFETIME_OWNER, 0, 0, none, 2},
      {LOOM_PIPELINE_LIFETIME_SERIAL, 0, 0, 3, none},
      {LOOM_PIPELINE_LIFETIME_CONCURRENT, 1, 2, 4, none},
      {LOOM_PIPELINE_LIFETIME_OWNER, 1, 3, none, none},
  };
  const iree_host_size_t owners[] = {1, 4};
  loom_pipeline_lifetimes_t lifetimes = {
      .nodes = nodes,
      .count = IREE_ARRAYSIZE(nodes),
      .owners = owners,
      .has_serial = true,
  };
  IREE_ASSERT_OK(loom_pipeline_lifetimes_index(&version_arena_, &lifetimes));
  struct ResourceScope {
    // Shared lifetime owner embedded first for compilation projection.
    loom_pipeline_entry_scope_t base;
    // Owned per-engine resource extents, independent of source IR identities.
    uint64_t* extents;
  };
  static const loom_pipeline_entry_scope_type_t resource_type = {
      .size = sizeof(ResourceScope),
      .clone = [](const loom_pipeline_entry_scope_t* source,
                  iree_arena_allocator_t* arena,
                  loom_pipeline_entry_scope_t* target) -> iree_status_t {
        auto* copy = reinterpret_cast<ResourceScope*>(target);
        IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
            arena, 2, sizeof(*copy->extents),
            reinterpret_cast<void**>(&copy->extents)));
        const auto* original = reinterpret_cast<const ResourceScope*>(source);
        copy->extents[0] = original->extents[0];
        copy->extents[1] = original->extents[1];
        return iree_ok_status();
      },
  };
  loom_pipeline_entry_scope_t* scopes[2];
  for (size_t i = 0; i < IREE_ARRAYSIZE(scopes); ++i) {
    IREE_ASSERT_OK(loom_pipeline_entry_scope_allocate(
        i == 0 ? &resource_type : &loom_pipeline_entry_scope_type, &lifetimes,
        IREE_ARRAYSIZE(owners), &version_arena_, &scopes[i]));
  }
  auto* resources = reinterpret_cast<ResourceScope*>(scopes[0]);
  IREE_ASSERT_OK(
      iree_arena_allocate_array(&version_arena_, 2, sizeof(*resources->extents),
                                reinterpret_cast<void**>(&resources->extents)));
  resources->extents[0] = 4096;
  resources->extents[1] = 8192;
  const loom_pipeline_entry_role_t roles[] = {
      LOOM_PIPELINE_ENTRY_ROOT, LOOM_PIPELINE_ENTRY_START,
      LOOM_PIPELINE_ENTRY_RETIRE, LOOM_PIPELINE_ENTRY_COMPLETE};
  for (size_t i = 0; i < IREE_ARRAYSIZE(roles); ++i) {
    loom_pipeline_entry_binding_t* binding;
    IREE_ASSERT_OK(iree_arena_allocate(&version_arena_, sizeof(*binding),
                                       reinterpret_cast<void**>(&binding)));
    *binding = {
        .scope = scopes[i == 3],
        .owner = i ? 1u : 0u,
        .engine = 73,
        .role = roles[i],
    };
    auto* version = loom_target_function_version_cast(
        specialization.function_versions.list.values[i]);
    version->pipeline_entry = binding;
  }

  iree_arena_allocator_t clone_arena;
  iree_arena_initialize(&block_pool_, &clone_arena);
  loom_function_version_owner_t cloned_versions;
  loom_function_version_owner_initialize(&clone_arena, &cloned_versions);
  ModulePtr projected = Project(
      source.get(), &specialization.function_versions.list, &cloned_versions);
  ASSERT_EQ(cloned_versions.list.count, 5u);
  const auto* first =
      loom_target_function_version_const_cast(cloned_versions.list.values[0])
          ->pipeline_entry;
  ASSERT_NE(first, nullptr);
  EXPECT_NE(first->scope, scopes[0]);
  EXPECT_NE(first->scope->lifetimes.nodes, scopes[0]->lifetimes.nodes);
  EXPECT_NE(first->scope->lifetimes.ancestry, scopes[0]->lifetimes.ancestry);
  EXPECT_NE(first->scope->lifetimes.owners, scopes[0]->lifetimes.owners);
  EXPECT_EQ(first->scope->type, &resource_type);
  const auto* projected_resources =
      reinterpret_cast<const ResourceScope*>(first->scope);
  EXPECT_NE(projected_resources->extents, resources->extents);
  source.reset();
  iree_arena_reset(&version_arena_);
  EXPECT_EQ(projected_resources->extents[0], 4096u);
  EXPECT_EQ(projected_resources->extents[1], 8192u);

  for (size_t i = 0; i < IREE_ARRAYSIZE(roles); ++i) {
    const auto* version =
        loom_target_function_version_const_cast(cloned_versions.list.values[i]);
    const auto* binding = version->pipeline_entry;
    ASSERT_NE(binding, nullptr);
    EXPECT_EQ(binding->role, roles[i]);
    EXPECT_EQ(binding->owner, i ? 1u : 0u);
    EXPECT_EQ(binding->engine, 73u);
    EXPECT_EQ(binding->scope->owner_count, 2u);
    EXPECT_EQ(binding->scope->lifetimes.count, IREE_ARRAYSIZE(nodes));
    EXPECT_EQ(binding->scope->lifetimes.owners[1], 4u);
    EXPECT_EQ(loom_pipeline_lifetimes_common_ancestor(
                  &binding->scope->lifetimes, 1, 4),
              0u);
    EXPECT_EQ(
        version->base.function.op,
        FindFunction(projected.get(), iree_make_cstring_view(names[i])).op);
    if (i < 3) {
      EXPECT_EQ(binding->scope, first->scope);
    } else {
      EXPECT_NE(binding->scope, first->scope);
    }
  }
  EXPECT_EQ(
      loom_target_function_version_const_cast(cloned_versions.list.values[4])
          ->pipeline_entry,
      nullptr);
  iree_arena_deinitialize(&clone_arena);
}

}  // namespace
}  // namespace loom
