// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/callgraph_specialization.h"

#include <string>
#include <vector>

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/codegen/low/text_asm.h"
#include "loom/error/error_catalog.h"
#include "loom/format/text/parser.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/command/ops.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/pipeline/ops.h"
#include "loom/ops/target/ops.h"
#include "loom/ops/test/ops.h"
#include "loom/target/pass_environment.h"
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

  // Exact subgroup size projected by this profile.
  uint32_t subgroup_size;

  // Whether the subgroup size was supplied explicitly.
  bool subgroup_size_explicit;
} TestTargetProfile;

static iree_status_t ProjectTestProfileFacts(
    const loom_target_profile_t* base_profile, iree_arena_allocator_t* arena,
    loom_target_facts_t* out_facts) {
  (void)arena;
  const auto* profile =
      reinterpret_cast<const TestTargetProfile*>(base_profile);
  out_facts->selector = LOOM_TEST_TARGET_KIND_LOW_CORE;
  out_facts->storage.snapshot.subgroup_size = profile->subgroup_size;
  if (profile->subgroup_size_explicit) {
    loom_target_fact_field_set_insert(&out_facts->explicit_fields,
                                      LOOM_TARGET_FACT_FIELD_SUBGROUP_SIZE);
  }
  return iree_ok_status();
}

static const loom_target_profile_type_t kTestProfileType = {
    .name = IREE_SVL("callgraph-specialization-test"),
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
                 lhs_profile->subgroup_size == rhs_profile->subgroup_size &&
                 lhs_profile->subgroup_size_explicit ==
                     rhs_profile->subgroup_size_explicit;
        },
};

static TestTargetProfile MakeTestProfile(uint32_t subgroup_size,
                                         bool subgroup_size_explicit = false) {
  return TestTargetProfile{
      .base =
          {
              .type = &kTestProfileType,
              .target_bundle = loom_target_bundle_table_lookup(
                  &loom_test_target_bundles, LOOM_TEST_TARGET_KIND_LOW_CORE),
          },
      .subgroup_size = subgroup_size,
      .subgroup_size_explicit = subgroup_size_explicit,
  };
}

static const loom_target_provider_t kTestProvider = {
    .profile_type = &kTestProfileType,
};

static const loom_target_provider_t* const kTestProviders[] = {
    &kTestProvider,
};

static const loom_target_provider_set_t kTestProviderSet =
    loom_target_provider_set_make(kTestProviders,
                                  IREE_ARRAYSIZE(kTestProviders));

struct DiagnosticCollector {
  std::vector<const loom_error_def_t*> errors;
  std::vector<std::string> strings;
};

static iree_status_t CollectDiagnostic(
    void* user_data, const loom_diagnostic_emission_t* emission) {
  auto* collector = static_cast<DiagnosticCollector*>(user_data);
  collector->errors.push_back(emission->error);
  for (iree_host_size_t i = 0; i < emission->param_count; ++i) {
    if (emission->params[i].kind != LOOM_PARAM_STRING) {
      continue;
    }
    const iree_string_view_t value = emission->params[i].string;
    collector->strings.emplace_back(value.data, value.size);
  }
  return iree_ok_status();
}

class TargetCallgraphSpecializationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &block_pool_);
    loom_context_initialize(iree_allocator_system(), &context_);
    RegisterDialect(LOOM_DIALECT_COMMAND, loom_command_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_FUNC, loom_func_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_INDEX, loom_index_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_KERNEL, loom_kernel_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_LOW, loom_low_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_PIPELINE, loom_pipeline_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_TARGET, loom_target_dialect_vtables);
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
    loom_test_low_descriptor_registry_initialize(&low_registry_);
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
    loom_text_parse_options_t options = {};
    loom_low_descriptor_text_asm_environment_initialize(
        &low_registry_.registry, &options.low_asm_environment);
    IREE_CHECK_OK(
        loom_text_parse(iree_make_cstring_view(source),
                        IREE_SV("target_callgraph_specialization_test.loom"),
                        &context_, &block_pool_, &options, &module));
    IREE_ASSERT(module != nullptr);
    return ModulePtr(module);
  }

  loom_symbol_ref_t SymbolRef(const loom_module_t* module,
                              iree_string_view_t name) {
    const loom_string_id_t name_id = loom_module_lookup_string(module, name);
    IREE_ASSERT(name_id != LOOM_STRING_ID_INVALID);
    const loom_symbol_id_t symbol_id = loom_module_find_symbol(module, name_id);
    IREE_ASSERT(symbol_id != LOOM_SYMBOL_ID_INVALID);
    return loom_symbol_ref_t{.module_id = 0, .symbol_id = symbol_id};
  }

  loom_func_like_t Function(const loom_module_t* module,
                            loom_symbol_ref_t ref) {
    IREE_ASSERT(ref.module_id == 0);
    IREE_ASSERT(ref.symbol_id < module->symbols.count);
    loom_func_like_t function = loom_func_like_cast(
        module, module->symbols.entries[ref.symbol_id].defining_op);
    IREE_ASSERT(loom_func_like_isa(function));
    return function;
  }

  loom_func_like_t Function(const loom_module_t* module,
                            iree_string_view_t name) {
    return Function(module, SymbolRef(module, name));
  }

  loom_symbol_ref_t OnlyCalleeOfKind(const loom_module_t* module,
                                     loom_func_like_t function,
                                     loom_call_like_kind_t kind) {
    loom_symbol_ref_t callee_ref = loom_symbol_ref_null();
    iree_host_size_t call_count = 0;
    loom_block_t* block =
        loom_region_entry_block(loom_func_like_body(function));
    for (iree_host_size_t i = 0; i < block->op_count; ++i) {
      loom_call_like_t call =
          loom_call_like_cast(module, loom_block_op(block, i));
      if (!loom_call_like_isa(call) || loom_call_like_kind(call) != kind) {
        continue;
      }
      callee_ref = loom_call_like_callee(call);
      ++call_count;
    }
    EXPECT_EQ(call_count, 1u);
    return callee_ref;
  }

  loom_symbol_ref_t OnlySemanticCallee(const loom_module_t* module,
                                       loom_func_like_t function) {
    return OnlyCalleeOfKind(module, function, LOOM_CALL_LIKE_KIND_SEMANTIC);
  }

  bool ContainsSubgroupQuery(loom_func_like_t function) {
    loom_block_t* block =
        loom_region_entry_block(loom_func_like_body(function));
    for (iree_host_size_t i = 0; i < block->op_count; ++i) {
      if (loom_target_subgroup_size_isa(loom_block_op(block, i))) {
        return true;
      }
    }
    return false;
  }

  SpecializationResult Specialize(
      loom_module_t* module,
      const loom_target_specialization_request_t* requests,
      iree_host_size_t request_count) {
    SpecializationResult result(&version_arena_);
    IREE_CHECK_OK(loom_target_specialize_functions(&environment_, module,
                                                   {
                                                       .values = requests,
                                                       .count = request_count,
                                                   },
                                                   /*bindings=*/{},
                                                   /*diagnostic_emitter=*/{},
                                                   &result.function_versions,
                                                   &result.error_count));
    EXPECT_EQ(result.error_count, 0u);
    return result;
  }

  bool Run(loom_module_t* module, loom_function_version_owner_t* owner,
           DiagnosticCollector* collector = nullptr) {
    iree_arena_allocator_t pass_arena;
    iree_arena_initialize(&block_pool_, &pass_arena);
    const loom_target_pass_capability_t target_capability =
        loom_target_pass_capability_make_mutable(&environment_, owner,
                                                 /*state=*/nullptr);
    const loom_pass_environment_capability_t* capabilities[] = {
        &target_capability.base,
    };
    const loom_pass_environment_t pass_environment =
        loom_pass_environment_make(capabilities, IREE_ARRAYSIZE(capabilities));
    const loom_pass_info_t* pass_info =
        loom_target_callgraph_specialization_pass_info();
    std::vector<uint8_t> statistic_storage(
        pass_info->statistic_layout->storage_size, 0);
    loom_pass_t pass = {
        .info = pass_info,
        .module_run = loom_target_callgraph_specialization_run,
        .instance_arena = &pass_arena,
        .arena = &pass_arena,
        .statistic_storage = statistic_storage.data(),
        .environment = &pass_environment,
    };
    if (collector != nullptr) {
      pass.diagnostic_emitter = {
          .fn = CollectDiagnostic,
          .user_data = collector,
      };
    }
    IREE_CHECK_OK(loom_target_callgraph_specialization_run(&pass, module));
    const bool changed = pass.changed;
    iree_arena_deinitialize(&pass_arena);
    iree_arena_block_pool_trim(&block_pool_);
    return changed;
  }

  const loom_target_function_version_t* Version(
      const loom_function_version_owner_t& owner, loom_func_like_t function) {
    return loom_target_function_version_const_cast(
        loom_function_version_list_find(&owner.list, function));
  }

  const loom_target_function_version_t* Version(
      const loom_module_t* module, const loom_function_version_owner_t& owner,
      loom_symbol_ref_t ref) {
    return Version(owner, Function(module, ref));
  }

  iree_arena_block_pool_t block_pool_;
  loom_context_t context_;
  loom_target_environment_t environment_;
  loom_target_low_descriptor_registry_t low_registry_;
  iree_arena_allocator_t version_arena_;
};

TEST_F(TargetCallgraphSpecializationTest,
       SharesTargetlessHelpersWithinEachInvocationContext) {
  ModulePtr module = Parse(R"(
func.def @leaf() -> (index) {
  %size = target.subgroup.size : index
  func.return %size : index
}

func.def @middle() -> (index) {
  %size = func.call @leaf() : () -> (index)
  func.return %size : index
}

func.def public @left() -> (index) {
  %size = func.call @middle() : () -> (index)
  func.return %size : index
}

func.def public @right() -> (index) {
  %size = func.call @middle() : () -> (index)
  func.return %size : index
}

func.def public @wide() -> (index) {
  %size = func.call @middle() : () -> (index)
  func.return %size : index
}
)");
  const TestTargetProfile wave32 = MakeTestProfile(32);
  const TestTargetProfile wave64 = MakeTestProfile(64);
  const loom_target_specialization_request_t requests[] = {
      {
          .function_ref = SymbolRef(module.get(), IREE_SV("left")),
          .target_profile = &wave32.base,
      },
      {
          .function_ref = SymbolRef(module.get(), IREE_SV("right")),
          .target_profile = &wave32.base,
      },
      {
          .function_ref = SymbolRef(module.get(), IREE_SV("wide")),
          .target_profile = &wave64.base,
      },
  };
  SpecializationResult specialization =
      Specialize(module.get(), requests, IREE_ARRAYSIZE(requests));
  ASSERT_EQ(specialization.function_versions.list.count, 3u);
  const iree_host_size_t source_symbol_count = module->symbols.count;

  EXPECT_TRUE(Run(module.get(), &specialization.function_versions));

  EXPECT_EQ(specialization.function_versions.list.count, 7u);
  EXPECT_EQ(module->symbols.count, source_symbol_count + 2);
  const loom_func_like_t left = Function(module.get(), IREE_SV("left"));
  const loom_func_like_t right = Function(module.get(), IREE_SV("right"));
  const loom_func_like_t wide = Function(module.get(), IREE_SV("wide"));
  const loom_symbol_ref_t middle32_ref = OnlySemanticCallee(module.get(), left);
  EXPECT_EQ(OnlySemanticCallee(module.get(), right).symbol_id,
            middle32_ref.symbol_id);
  const loom_symbol_ref_t middle64_ref = OnlySemanticCallee(module.get(), wide);
  EXPECT_NE(middle64_ref.symbol_id, middle32_ref.symbol_id);

  const loom_func_like_t middle32 = Function(module.get(), middle32_ref);
  const loom_func_like_t middle64 = Function(module.get(), middle64_ref);
  const loom_symbol_ref_t leaf32_ref =
      OnlySemanticCallee(module.get(), middle32);
  const loom_symbol_ref_t leaf64_ref =
      OnlySemanticCallee(module.get(), middle64);
  EXPECT_NE(leaf64_ref.symbol_id, leaf32_ref.symbol_id);
  EXPECT_TRUE(ContainsSubgroupQuery(Function(module.get(), leaf32_ref)));
  EXPECT_TRUE(ContainsSubgroupQuery(Function(module.get(), leaf64_ref)));

  const loom_target_function_version_t* left_version =
      Version(specialization.function_versions, left);
  const loom_target_function_version_t* right_version =
      Version(specialization.function_versions, right);
  const loom_target_function_version_t* wide_version =
      Version(specialization.function_versions, wide);
  const loom_target_function_version_t* middle32_version =
      Version(module.get(), specialization.function_versions, middle32_ref);
  const loom_target_function_version_t* middle64_version =
      Version(module.get(), specialization.function_versions, middle64_ref);
  const loom_target_function_version_t* leaf32_version =
      Version(module.get(), specialization.function_versions, leaf32_ref);
  const loom_target_function_version_t* leaf64_version =
      Version(module.get(), specialization.function_versions, leaf64_ref);
  ASSERT_NE(left_version, nullptr);
  ASSERT_NE(right_version, nullptr);
  ASSERT_NE(wide_version, nullptr);
  ASSERT_NE(middle32_version, nullptr);
  ASSERT_NE(middle64_version, nullptr);
  ASSERT_NE(leaf32_version, nullptr);
  ASSERT_NE(leaf64_version, nullptr);
  EXPECT_EQ(left_version->resolved_target.provider, &kTestProvider);
  EXPECT_EQ(right_version->resolved_target.provider, &kTestProvider);
  EXPECT_EQ(wide_version->resolved_target.provider, &kTestProvider);
  EXPECT_EQ(middle32_version->resolved_target.provider, &kTestProvider);
  EXPECT_EQ(middle64_version->resolved_target.provider, &kTestProvider);
  EXPECT_EQ(leaf32_version->resolved_target.provider, &kTestProvider);
  EXPECT_EQ(leaf64_version->resolved_target.provider, &kTestProvider);
  EXPECT_EQ(left_version->resolved_target.facts,
            right_version->resolved_target.facts);
  EXPECT_EQ(left_version->resolved_target.facts,
            middle32_version->resolved_target.facts);
  EXPECT_EQ(left_version->resolved_target.facts,
            leaf32_version->resolved_target.facts);
  EXPECT_EQ(wide_version->resolved_target.facts,
            middle64_version->resolved_target.facts);
  EXPECT_EQ(wide_version->resolved_target.facts,
            leaf64_version->resolved_target.facts);
  EXPECT_NE(left_version->resolved_target.facts,
            wide_version->resolved_target.facts);
  EXPECT_EQ(left_version->target_context_ordinal,
            right_version->target_context_ordinal);
  EXPECT_EQ(left_version->target_context_ordinal,
            middle32_version->target_context_ordinal);
  EXPECT_EQ(left_version->target_context_ordinal,
            leaf32_version->target_context_ordinal);
  EXPECT_EQ(wide_version->target_context_ordinal,
            middle64_version->target_context_ordinal);
  EXPECT_EQ(wide_version->target_context_ordinal,
            leaf64_version->target_context_ordinal);
  EXPECT_NE(left_version->target_context_ordinal,
            wide_version->target_context_ordinal);
  EXPECT_FALSE(left_version->authored_target_is_exact);
  EXPECT_FALSE(middle32_version->authored_target_is_exact);
  EXPECT_FALSE(leaf32_version->authored_target_is_exact);
  EXPECT_EQ(
      middle32_version->resolved_target.facts->storage.snapshot.subgroup_size,
      32u);
  EXPECT_EQ(
      middle64_version->resolved_target.facts->storage.snapshot.subgroup_size,
      64u);
  EXPECT_EQ(
      middle32_version->function_target_facts->storage.export_plan.abi_kind,
      LOOM_TARGET_ABI_UNKNOWN);
  EXPECT_EQ(
      middle64_version->function_target_facts->storage.export_plan.abi_kind,
      LOOM_TARGET_ABI_UNKNOWN);
  // Run has released pass scratch. Export facts still own the concrete names
  // used by later lowering, emission, and diagnostics for both clone levels.
  for (const loom_symbol_ref_t ref :
       {middle32_ref, middle64_ref, leaf32_ref, leaf64_ref}) {
    const loom_target_function_version_t* version =
        Version(module.get(), specialization.function_versions, ref);
    const iree_string_view_t name = loom_string_table_get(
        &module->strings, module->symbols.entries[ref.symbol_id].name_id);
    EXPECT_TRUE(iree_string_view_equal(
        version->function_target_facts->storage.export_plan.name, name));
  }
  EXPECT_FALSE(loom_symbol_ref_is_valid(loom_func_like_target(middle32)));
  EXPECT_FALSE(loom_symbol_ref_is_valid(loom_func_like_target(middle64)));

  EXPECT_FALSE(Run(module.get(), &specialization.function_versions));
  EXPECT_EQ(specialization.function_versions.list.count, 7u);
  EXPECT_EQ(module->symbols.count, source_symbol_count + 2);

  // Execution inlining can move a retained call into a different caller's
  // context. Reprojection must rebind the entire reachable helper chain.
  const loom_call_like_t moved_call = loom_call_like_cast(
      module.get(),
      loom_region_entry_block(loom_func_like_body(right))->first_op);
  loom_call_like_set_callee(module.get(), moved_call, middle64_ref);
  EXPECT_TRUE(Run(module.get(), &specialization.function_versions));
  const loom_symbol_ref_t rebound_middle =
      OnlySemanticCallee(module.get(), right);
  const loom_symbol_ref_t rebound_leaf =
      OnlySemanticCallee(module.get(), Function(module.get(), rebound_middle));
  for (const loom_symbol_ref_t ref : {rebound_middle, rebound_leaf}) {
    const auto* version =
        Version(module.get(), specialization.function_versions, ref);
    ASSERT_NE(version, nullptr);
    EXPECT_EQ(version->target_context_ordinal,
              right_version->target_context_ordinal);
    EXPECT_EQ(version->resolved_target.facts->storage.snapshot.subgroup_size,
              32u);
  }
  EXPECT_EQ(OnlySemanticCallee(module.get(), wide).symbol_id,
            middle64_ref.symbol_id);
  EXPECT_FALSE(Run(module.get(), &specialization.function_versions));
}

TEST_F(TargetCallgraphSpecializationTest,
       RetargetsRecursiveCallsToTheirConcreteVersion) {
  ModulePtr module = Parse(R"(
func.def @recursive() {
  func.call @recursive() : ()
  func.return
}

func.def public @wave32_root() {
  func.call @recursive() : ()
  func.return
}

func.def public @wave64_root() {
  func.call @recursive() : ()
  func.return
}
)");
  const TestTargetProfile wave32 = MakeTestProfile(32);
  const TestTargetProfile wave64 = MakeTestProfile(64);
  const loom_target_specialization_request_t requests[] = {
      {
          .function_ref = SymbolRef(module.get(), IREE_SV("wave32_root")),
          .target_profile = &wave32.base,
      },
      {
          .function_ref = SymbolRef(module.get(), IREE_SV("wave64_root")),
          .target_profile = &wave64.base,
      },
  };
  SpecializationResult specialization =
      Specialize(module.get(), requests, IREE_ARRAYSIZE(requests));

  ASSERT_TRUE(Run(module.get(), &specialization.function_versions));
  ASSERT_EQ(specialization.function_versions.list.count, 4u);
  const loom_symbol_ref_t recursive32_ref = OnlySemanticCallee(
      module.get(), Function(module.get(), IREE_SV("wave32_root")));
  const loom_symbol_ref_t recursive64_ref = OnlySemanticCallee(
      module.get(), Function(module.get(), IREE_SV("wave64_root")));
  EXPECT_NE(recursive32_ref.symbol_id, recursive64_ref.symbol_id);
  const loom_symbol_ref_t recursive32_self =
      OnlySemanticCallee(module.get(), Function(module.get(), recursive32_ref));
  const loom_symbol_ref_t recursive64_self =
      OnlySemanticCallee(module.get(), Function(module.get(), recursive64_ref));
  EXPECT_EQ(recursive32_self.symbol_id, recursive32_ref.symbol_id);
  EXPECT_EQ(recursive64_self.symbol_id, recursive64_ref.symbol_id);
}

TEST_F(TargetCallgraphSpecializationTest,
       KeepsExplicitAndDefaultedTargetContextsDistinct) {
  ModulePtr module = Parse(R"(
func.def @shared() -> (index) {
  %size = target.subgroup.size : index
  func.return %size : index
}

func.def public @default_root() -> (index) {
  %size = func.call @shared() : () -> (index)
  func.return %size : index
}

func.def public @explicit_root() -> (index) {
  %size = func.call @shared() : () -> (index)
  func.return %size : index
}
)");
  const TestTargetProfile default_wave32 = MakeTestProfile(32);
  const TestTargetProfile explicit_wave32 = MakeTestProfile(32, true);
  const loom_target_specialization_request_t requests[] = {
      {
          .function_ref = SymbolRef(module.get(), IREE_SV("default_root")),
          .target_profile = &default_wave32.base,
      },
      {
          .function_ref = SymbolRef(module.get(), IREE_SV("explicit_root")),
          .target_profile = &explicit_wave32.base,
      },
  };
  SpecializationResult specialization =
      Specialize(module.get(), requests, IREE_ARRAYSIZE(requests));

  ASSERT_TRUE(Run(module.get(), &specialization.function_versions));
  ASSERT_EQ(specialization.function_versions.list.count, 4u);
  const loom_symbol_ref_t default_shared_ref = OnlySemanticCallee(
      module.get(), Function(module.get(), IREE_SV("default_root")));
  const loom_symbol_ref_t explicit_shared_ref = OnlySemanticCallee(
      module.get(), Function(module.get(), IREE_SV("explicit_root")));
  EXPECT_NE(default_shared_ref.symbol_id, explicit_shared_ref.symbol_id);

  const loom_target_function_version_t* default_shared_version = Version(
      module.get(), specialization.function_versions, default_shared_ref);
  const loom_target_function_version_t* explicit_shared_version = Version(
      module.get(), specialization.function_versions, explicit_shared_ref);
  ASSERT_NE(default_shared_version, nullptr);
  ASSERT_NE(explicit_shared_version, nullptr);
  EXPECT_EQ(default_shared_version->resolved_target.facts->storage.snapshot
                .subgroup_size,
            32u);
  EXPECT_EQ(explicit_shared_version->resolved_target.facts->storage.snapshot
                .subgroup_size,
            32u);
  EXPECT_FALSE(loom_target_facts_field_is_explicit(
      default_shared_version->resolved_target.facts,
      LOOM_TARGET_FACT_FIELD_SUBGROUP_SIZE));
  EXPECT_TRUE(loom_target_facts_field_is_explicit(
      explicit_shared_version->resolved_target.facts,
      LOOM_TARGET_FACT_FIELD_SUBGROUP_SIZE));
}

TEST_F(TargetCallgraphSpecializationTest,
       ReusesPublishedVersionWithAnAuthoredTargetRequirement) {
  ModulePtr module = Parse(R"(
test.target<low_core> @wave32 {subgroup_size = 32}

func.def target(@wave32) @helper() {
  func.return
}

func.def public @root() {
  func.call @helper() : ()
  func.return
}
)");
  const TestTargetProfile wave32 = MakeTestProfile(32);
  const loom_target_specialization_request_t request = {
      .function_ref = SymbolRef(module.get(), IREE_SV("root")),
      .target_profile = &wave32.base,
  };
  SpecializationResult specialization = Specialize(module.get(), &request, 1);

  ASSERT_TRUE(Run(module.get(), &specialization.function_versions));
  ASSERT_EQ(specialization.function_versions.list.count, 2u);
  const iree_host_size_t symbol_count = module->symbols.count;
  const loom_symbol_ref_t helper_ref =
      OnlySemanticCallee(module.get(), Function(module.get(), IREE_SV("root")));
  const loom_target_function_version_t* helper_version =
      Version(module.get(), specialization.function_versions, helper_ref);
  ASSERT_NE(helper_version, nullptr);
  ASSERT_NE(helper_version->target_requirement_facts, nullptr);
  EXPECT_EQ(
      helper_version->resolved_target.facts->storage.snapshot.subgroup_size,
      32u);
  EXPECT_TRUE(helper_version->authored_target_is_exact);
  const loom_target_function_version_t* root_version =
      Version(specialization.function_versions,
              Function(module.get(), IREE_SV("root")));
  ASSERT_NE(root_version, nullptr);
  EXPECT_NE(helper_version->target_context_ordinal,
            root_version->target_context_ordinal);
  const loom_target_context_ordinal_t helper_context_ordinal =
      helper_version->target_context_ordinal;

  EXPECT_FALSE(Run(module.get(), &specialization.function_versions));
  EXPECT_EQ(specialization.function_versions.list.count, 2u);
  EXPECT_EQ(module->symbols.count, symbol_count);
  EXPECT_EQ(
      OnlySemanticCallee(module.get(), Function(module.get(), IREE_SV("root")))
          .symbol_id,
      helper_ref.symbol_id);
  const loom_target_function_version_t* rerun_helper_version =
      Version(module.get(), specialization.function_versions, helper_ref);
  ASSERT_NE(rerun_helper_version, nullptr);
  EXPECT_EQ(rerun_helper_version->target_context_ordinal,
            helper_context_ordinal);
}

TEST_F(TargetCallgraphSpecializationTest,
       PropagatesProfilesThroughTargetDeclarationsAndCallBoundaries) {
  ModulePtr module = Parse(R"(
target.decl @device

func.def @device_helper() requires [#target.subgroup.size<32>] {
  func.return
}

kernel.def @device_kernel() requires [#target.subgroup.size<32>] {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch() {
  func.call @device_helper() : ()
  kernel.return
}

command.def public target(@device) @device_program() launch() requires [#target.subgroup.size<32>] {
  kernel.launch @device_kernel() : ()
  command.return
}

func.def public @host() {
  command.launch @device_program() : ()
  func.return
}
)");
  const TestTargetProfile host_profile = MakeTestProfile(64);
  const TestTargetProfile device_profile = MakeTestProfile(32);
  const loom_target_specialization_request_t requests[] = {
      {
          .function_ref = SymbolRef(module.get(), IREE_SV("host")),
          .target_profile = &host_profile.base,
      },
      {
          .function_ref = SymbolRef(module.get(), IREE_SV("device_program")),
          .target_profile = &device_profile.base,
      },
  };
  SpecializationResult specialization =
      Specialize(module.get(), requests, IREE_ARRAYSIZE(requests));
  ASSERT_EQ(specialization.function_versions.list.count, 2u);
  const loom_symbol_ref_t authored_target_ref =
      loom_func_like_target(Function(module.get(), IREE_SV("device_program")));

  EXPECT_TRUE(Run(module.get(), &specialization.function_versions));

  ASSERT_EQ(specialization.function_versions.list.count, 4u);
  const loom_target_function_version_t* host_version =
      Version(specialization.function_versions,
              Function(module.get(), IREE_SV("host")));
  const loom_target_function_version_t* program_version =
      Version(specialization.function_versions,
              Function(module.get(), IREE_SV("device_program")));
  const loom_target_function_version_t* kernel_version =
      Version(specialization.function_versions,
              Function(module.get(), IREE_SV("device_kernel")));
  const loom_target_function_version_t* helper_version =
      Version(specialization.function_versions,
              Function(module.get(), IREE_SV("device_helper")));
  ASSERT_NE(host_version, nullptr);
  ASSERT_NE(program_version, nullptr);
  ASSERT_NE(kernel_version, nullptr);
  ASSERT_NE(helper_version, nullptr);
  EXPECT_EQ(host_version->resolved_target.facts->storage.snapshot.subgroup_size,
            64u);
  EXPECT_EQ(
      program_version->resolved_target.facts->storage.snapshot.subgroup_size,
      32u);
  EXPECT_EQ(
      kernel_version->resolved_target.facts->storage.snapshot.subgroup_size,
      32u);
  EXPECT_EQ(
      helper_version->resolved_target.facts->storage.snapshot.subgroup_size,
      32u);
  EXPECT_NE(host_version->target_context_ordinal,
            program_version->target_context_ordinal);
  EXPECT_EQ(program_version->target_context_ordinal,
            kernel_version->target_context_ordinal);
  EXPECT_EQ(kernel_version->target_context_ordinal,
            helper_version->target_context_ordinal);
  EXPECT_TRUE(iree_string_view_equal(program_version->authored_target_name,
                                     IREE_SV("device")));
  EXPECT_EQ(program_version->target_requirement_facts, nullptr);
  EXPECT_FALSE(program_version->authored_target_is_exact);
  const loom_symbol_ref_t retained_target_ref =
      loom_func_like_target(Function(module.get(), IREE_SV("device_program")));
  EXPECT_EQ(retained_target_ref.module_id, authored_target_ref.module_id);
  EXPECT_EQ(retained_target_ref.symbol_id, authored_target_ref.symbol_id);

  EXPECT_FALSE(Run(module.get(), &specialization.function_versions));
  EXPECT_EQ(specialization.function_versions.list.count, 4u);
}

TEST_F(TargetCallgraphSpecializationTest,
       SeedsAuthoredPublicRootWithoutProfileRequests) {
  ModulePtr module = Parse(R"(
test.target<low_core> @wave32 {subgroup_size = 32}

func.def target(@wave32) @helper() {
  func.call @root() : ()
  func.return
}

func.def public target(@wave32) @root() {
  func.call @helper() : ()
  func.return
}
)");
  loom_function_version_owner_t owner = {};
  loom_function_version_owner_initialize(&version_arena_, &owner);

  EXPECT_TRUE(Run(module.get(), &owner));

  ASSERT_EQ(owner.list.count, 2u);
  const loom_target_function_version_t* root_version =
      Version(owner, Function(module.get(), IREE_SV("root")));
  const loom_target_function_version_t* helper_version =
      Version(owner, Function(module.get(), IREE_SV("helper")));
  ASSERT_NE(root_version, nullptr);
  ASSERT_NE(helper_version, nullptr);
  EXPECT_EQ(root_version->resolved_target.provider, &kTestProvider);
  EXPECT_EQ(helper_version->resolved_target.provider, &kTestProvider);
  EXPECT_EQ(root_version->target_context_ordinal,
            helper_version->target_context_ordinal);
  EXPECT_EQ(root_version->resolved_target.facts->storage.snapshot.subgroup_size,
            32u);
  EXPECT_EQ(
      helper_version->resolved_target.facts->storage.snapshot.subgroup_size,
      32u);

  EXPECT_FALSE(Run(module.get(), &owner));
  EXPECT_EQ(owner.list.count, 2u);
}

TEST_F(TargetCallgraphSpecializationTest,
       KeepsUnboundPublicDefinitionIndependentOfProfileBoundCallers) {
  ModulePtr module = Parse(R"(
func.def public @shared() {
  func.return
}

func.def public @wave32_root() {
  func.call @shared() : ()
  func.return
}

func.def public @wave64_root() {
  func.call @shared() : ()
  func.return
}
)");
  const TestTargetProfile wave32 = MakeTestProfile(32);
  const TestTargetProfile wave64 = MakeTestProfile(64);
  const loom_target_specialization_request_t requests[] = {
      {
          .function_ref = SymbolRef(module.get(), IREE_SV("wave32_root")),
          .target_profile = &wave32.base,
      },
      {
          .function_ref = SymbolRef(module.get(), IREE_SV("wave64_root")),
          .target_profile = &wave64.base,
      },
  };
  SpecializationResult specialization =
      Specialize(module.get(), requests, IREE_ARRAYSIZE(requests));
  const iree_host_size_t symbol_count = module->symbols.count;
  const iree_host_size_t string_count = module->strings.count;
  DiagnosticCollector collector;

  EXPECT_FALSE(
      Run(module.get(), &specialization.function_versions, &collector));

  EXPECT_TRUE(collector.errors.empty());
  EXPECT_EQ(Version(specialization.function_versions,
                    Function(module.get(), IREE_SV("shared"))),
            nullptr);
  EXPECT_EQ(specialization.function_versions.list.count, 2u);
  EXPECT_EQ(module->symbols.count, symbol_count);
  EXPECT_EQ(module->strings.count, string_count);
  EXPECT_EQ(OnlySemanticCallee(module.get(),
                               Function(module.get(), IREE_SV("wave32_root")))
                .symbol_id,
            SymbolRef(module.get(), IREE_SV("shared")).symbol_id);
  EXPECT_EQ(OnlySemanticCallee(module.get(),
                               Function(module.get(), IREE_SV("wave64_root")))
                .symbol_id,
            SymbolRef(module.get(), IREE_SV("shared")).symbol_id);
}

TEST_F(TargetCallgraphSpecializationTest,
       RejectsIncompatibleAuthoredCalleeTargetBeforeMutation) {
  ModulePtr module = Parse(R"(
test.target<low_core> @wave64 {subgroup_size = 64}

func.def target(@wave64) @helper() {
  func.return
}

func.def public @wave32_root() {
  func.call @helper() : ()
  func.return
}
)");
  const TestTargetProfile wave32 = MakeTestProfile(32);
  const loom_target_specialization_request_t request = {
      .function_ref = SymbolRef(module.get(), IREE_SV("wave32_root")),
      .target_profile = &wave32.base,
  };
  SpecializationResult specialization = Specialize(module.get(), &request, 1);
  const iree_host_size_t symbol_count = module->symbols.count;
  const iree_host_size_t string_count = module->strings.count;
  DiagnosticCollector collector;

  EXPECT_FALSE(
      Run(module.get(), &specialization.function_versions, &collector));

  ASSERT_EQ(collector.errors.size(), 1u);
  EXPECT_EQ(collector.errors[0], LOOM_ERR_TARGET_052);
  ASSERT_EQ(collector.strings.size(), 3u);
  EXPECT_EQ(collector.strings[0], "helper");
  EXPECT_EQ(collector.strings[1], "wave64");
  EXPECT_EQ(specialization.function_versions.list.count, 1u);
  EXPECT_EQ(module->symbols.count, symbol_count);
  EXPECT_EQ(module->strings.count, string_count);
}

TEST_F(TargetCallgraphSpecializationTest,
       ProvesCallableRequirementsBeforeCallgraphMutation) {
  ModulePtr compatible_module = Parse(R"(
func.def @wave32_helper() requires [#target.subgroup.size<32>] {
  func.return
}

func.def public @compatible_root() {
  func.call @wave32_helper() : ()
  func.return
}
)");
  const TestTargetProfile wave32 = MakeTestProfile(32);
  const loom_target_specialization_request_t compatible_request = {
      .function_ref =
          SymbolRef(compatible_module.get(), IREE_SV("compatible_root")),
      .target_profile = &wave32.base,
  };
  SpecializationResult compatible =
      Specialize(compatible_module.get(), &compatible_request, 1);
  EXPECT_TRUE(Run(compatible_module.get(), &compatible.function_versions));
  const loom_symbol_ref_t compatible_helper = OnlySemanticCallee(
      compatible_module.get(),
      Function(compatible_module.get(), IREE_SV("compatible_root")));
  const loom_target_function_version_t* compatible_version = Version(
      compatible_module.get(), compatible.function_versions, compatible_helper);
  ASSERT_NE(compatible_version, nullptr);
  EXPECT_EQ(
      compatible_version->resolved_target.facts->storage.snapshot.subgroup_size,
      32u);

  ModulePtr incompatible_module = Parse(R"(
func.def @wave64_helper() requires [#target.subgroup.size<64>] {
  func.return
}

func.def public @incompatible_root() {
  func.call @wave64_helper() : ()
  func.return
}
)");
  const loom_target_specialization_request_t incompatible_request = {
      .function_ref =
          SymbolRef(incompatible_module.get(), IREE_SV("incompatible_root")),
      .target_profile = &wave32.base,
  };
  SpecializationResult incompatible =
      Specialize(incompatible_module.get(), &incompatible_request, 1);
  const iree_host_size_t symbol_count = incompatible_module->symbols.count;
  const iree_host_size_t string_count = incompatible_module->strings.count;
  const iree_host_size_t version_count =
      incompatible.function_versions.list.count;
  DiagnosticCollector collector;

  EXPECT_FALSE(Run(incompatible_module.get(), &incompatible.function_versions,
                   &collector));

  ASSERT_EQ(collector.errors.size(), 1u);
  EXPECT_EQ(collector.errors[0], LOOM_ERR_TARGET_099);
  EXPECT_EQ(collector.strings,
            (std::vector<std::string>{"wave64_helper", "target.subgroup.size",
                                      "test-low"}));
  EXPECT_EQ(incompatible.function_versions.list.count, version_count);
  EXPECT_EQ(incompatible_module->symbols.count, symbol_count);
  EXPECT_EQ(incompatible_module->strings.count, string_count);
}

TEST_F(TargetCallgraphSpecializationTest,
       ProvesPipelineCompositionRequirements) {
  ModulePtr compatible_module = Parse(R"(
pipeline.def @child() run() requires [#target.subgroup.size<32>] {
}

pipeline.def public @root() run() {
  pipeline.compose @child() : ()
}
)");
  const TestTargetProfile wave32 = MakeTestProfile(32);
  const loom_target_specialization_request_t compatible_request = {
      .function_ref = SymbolRef(compatible_module.get(), IREE_SV("root")),
      .target_profile = &wave32.base,
  };
  SpecializationResult compatible =
      Specialize(compatible_module.get(), &compatible_request, 1);

  EXPECT_TRUE(Run(compatible_module.get(), &compatible.function_versions));

  const loom_symbol_ref_t child_ref =
      OnlyCalleeOfKind(compatible_module.get(),
                       Function(compatible_module.get(), IREE_SV("root")),
                       LOOM_CALL_LIKE_KIND_COMPOSITION);
  const loom_target_function_version_t* child_version =
      Version(compatible_module.get(), compatible.function_versions, child_ref);
  ASSERT_NE(child_version, nullptr);
  EXPECT_EQ(
      child_version->resolved_target.facts->storage.snapshot.subgroup_size,
      32u);

  ModulePtr incompatible_module = Parse(R"(
pipeline.def @child() run() requires [#target.subgroup.size<64>] {
}

pipeline.def public @root() run() {
  pipeline.compose @child() : ()
}
)");
  const loom_target_specialization_request_t incompatible_request = {
      .function_ref = SymbolRef(incompatible_module.get(), IREE_SV("root")),
      .target_profile = &wave32.base,
  };
  SpecializationResult incompatible =
      Specialize(incompatible_module.get(), &incompatible_request, 1);
  const iree_host_size_t version_count =
      incompatible.function_versions.list.count;
  const iree_host_size_t symbol_count = incompatible_module->symbols.count;
  DiagnosticCollector collector;

  EXPECT_FALSE(Run(incompatible_module.get(), &incompatible.function_versions,
                   &collector));

  ASSERT_EQ(collector.errors.size(), 1u);
  EXPECT_EQ(collector.errors[0], LOOM_ERR_TARGET_099);
  EXPECT_EQ(
      collector.strings,
      (std::vector<std::string>{"child", "target.subgroup.size", "test-low"}));
  EXPECT_EQ(incompatible.function_versions.list.count, version_count);
  EXPECT_EQ(incompatible_module->symbols.count, symbol_count);
}

TEST_F(TargetCallgraphSpecializationTest,
       ProvesNestedCommandProgramRequirements) {
  ModulePtr compatible_module = Parse(R"(
command.def @child() launch() requires [#target.subgroup.size<32>] {
  command.return
}

command.def public @root() launch() {
  command.launch @child() : ()
  command.return
}
)");
  const TestTargetProfile wave32 = MakeTestProfile(32);
  const loom_target_specialization_request_t compatible_request = {
      .function_ref = SymbolRef(compatible_module.get(), IREE_SV("root")),
      .target_profile = &wave32.base,
  };
  SpecializationResult compatible =
      Specialize(compatible_module.get(), &compatible_request, 1);

  EXPECT_TRUE(Run(compatible_module.get(), &compatible.function_versions));

  const loom_symbol_ref_t child_ref =
      OnlyCalleeOfKind(compatible_module.get(),
                       Function(compatible_module.get(), IREE_SV("root")),
                       LOOM_CALL_LIKE_KIND_COMMAND_PROGRAM);
  const loom_target_function_version_t* child_version =
      Version(compatible_module.get(), compatible.function_versions, child_ref);
  ASSERT_NE(child_version, nullptr);
  EXPECT_EQ(
      child_version->resolved_target.facts->storage.snapshot.subgroup_size,
      32u);

  ModulePtr incompatible_module = Parse(R"(
command.def @child() launch() requires [#target.subgroup.size<64>] {
  command.return
}

command.def public @root() launch() {
  command.launch @child() : ()
  command.return
}
)");
  const loom_target_specialization_request_t incompatible_request = {
      .function_ref = SymbolRef(incompatible_module.get(), IREE_SV("root")),
      .target_profile = &wave32.base,
  };
  SpecializationResult incompatible =
      Specialize(incompatible_module.get(), &incompatible_request, 1);
  const iree_host_size_t version_count =
      incompatible.function_versions.list.count;
  const iree_host_size_t symbol_count = incompatible_module->symbols.count;
  DiagnosticCollector collector;

  EXPECT_FALSE(Run(incompatible_module.get(), &incompatible.function_versions,
                   &collector));

  ASSERT_EQ(collector.errors.size(), 1u);
  EXPECT_EQ(collector.errors[0], LOOM_ERR_TARGET_099);
  EXPECT_EQ(
      collector.strings,
      (std::vector<std::string>{"child", "target.subgroup.size", "test-low"}));
  EXPECT_EQ(incompatible.function_versions.list.count, version_count);
  EXPECT_EQ(incompatible_module->symbols.count, symbol_count);
}

TEST_F(TargetCallgraphSpecializationTest,
       PropagatesRequirementsAcrossLowInvocationAndInternalCalls) {
  ModulePtr module = Parse(R"(
test.target<low_core> @wave32 {subgroup_size = 32}

low.func.def target<test.low.core>(@wave32) @inner() requires [#target.subgroup.size<32>] asm {
  return
}

low.func.def target<test.low.core>(@wave32) @outer() requires [#target.subgroup.size<32>] asm {
  low.func.call @inner() : ()
  return
}

func.def public target(@wave32) @root() {
  low.invoke @outer() : ()
  func.return
}
)");
  const TestTargetProfile wave32 = MakeTestProfile(32);
  const loom_target_specialization_request_t request = {
      .function_ref = SymbolRef(module.get(), IREE_SV("root")),
      .target_profile = &wave32.base,
  };
  SpecializationResult specialization = Specialize(module.get(), &request, 1);

  EXPECT_TRUE(Run(module.get(), &specialization.function_versions));

  ASSERT_EQ(specialization.function_versions.list.count, 3u);
  const loom_symbol_ref_t outer_ref =
      OnlyCalleeOfKind(module.get(), Function(module.get(), IREE_SV("root")),
                       LOOM_CALL_LIKE_KIND_LOW_INVOKE);
  const loom_symbol_ref_t inner_ref =
      OnlyCalleeOfKind(module.get(), Function(module.get(), outer_ref),
                       LOOM_CALL_LIKE_KIND_LOW_INTERNAL);
  const loom_target_function_version_t* root_version =
      Version(specialization.function_versions,
              Function(module.get(), IREE_SV("root")));
  const loom_target_function_version_t* outer_version =
      Version(module.get(), specialization.function_versions, outer_ref);
  const loom_target_function_version_t* inner_version =
      Version(module.get(), specialization.function_versions, inner_ref);
  ASSERT_NE(root_version, nullptr);
  ASSERT_NE(outer_version, nullptr);
  ASSERT_NE(inner_version, nullptr);
  EXPECT_EQ(root_version->target_context_ordinal,
            outer_version->target_context_ordinal);
  EXPECT_EQ(outer_version->target_context_ordinal,
            inner_version->target_context_ordinal);
  EXPECT_EQ(
      inner_version->resolved_target.facts->storage.snapshot.subgroup_size,
      32u);
}

}  // namespace
}  // namespace loom
