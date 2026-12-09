// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/link/index_materializer.h"

#include <algorithm>
#include <array>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "iree/base/internal/arena.h"
#include "iree/io/vec_stream.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/codegen/low/text_asm.h"
#include "loom/format/bytecode/writer.h"
#include "loom/format/text/parser.h"
#include "loom/format/text/printer.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/link/module_index.h"
#include "loom/link/testdata/config_providers/config_providers_testdata.h"
#include "loom/link/testdata/link_index/link_index_testdata.h"
#include "loom/ops/config/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/op_registry.h"
#include "loom/ops/test/ops.h"
#include "loom/ops/test/registry.h"
#include "loom/target/low_descriptor_registry_core_test.h"
#include "loom/verify/verify.h"

namespace loom {
namespace {

struct IndexDeleter {
  void operator()(loom_link_module_index_t* index) const {
    loom_link_module_index_free(index);
  }
};
using IndexPtr = std::unique_ptr<loom_link_module_index_t, IndexDeleter>;

enum class ProviderForm {
  kMaterialized,
  kText,
  kBytecode,
};

static iree_string_view_t ConfigFixture(iree_string_view_t name) {
  const auto* files = loom_link_config_providers_testdata_create();
  for (size_t i = 0; i < loom_link_config_providers_testdata_size(); ++i) {
    if (iree_string_view_equal(iree_make_cstring_view(files[i].name), name)) {
      return iree_make_string_view(files[i].data, files[i].size);
    }
  }
  ADD_FAILURE() << "config fixture not embedded";
  return iree_string_view_empty();
}

static iree_string_view_t LinkIndexFixture(iree_string_view_t name) {
  const auto* files = loom_link_index_testdata_create();
  for (size_t i = 0; i < loom_link_index_testdata_size(); ++i) {
    if (iree_string_view_equal(iree_make_cstring_view(files[i].name), name)) {
      return iree_make_string_view(files[i].data, files[i].size);
    }
  }
  ADD_FAILURE() << "link index fixture not embedded";
  return iree_string_view_empty();
}

class LinkIndexMaterializerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(32 * 1024, iree_allocator_system(),
                                     &block_pool_);
    loom_context_initialize(iree_allocator_system(), &context_);
    IREE_ASSERT_OK(loom_op_registry_register_all_dialects(&context_));
    IREE_ASSERT_OK(loom_test_dialect_register(&context_));
    IREE_ASSERT_OK(loom_context_finalize(&context_));
    loom_target_core_test_low_descriptor_registry_initialize(&low_registry_);
  }

  void TearDown() override {
    for (loom_module_t* module : modules_) {
      loom_module_free(module);
    }
    loom_context_deinitialize(&context_);
    iree_arena_block_pool_deinitialize(&block_pool_);
  }

  loom_module_t* Parse(iree_string_view_t source, iree_string_view_t filename) {
    loom_module_t* module = nullptr;
    loom_text_parse_options_t options = {};
    options.diagnostic_sink.fn = loom_diagnostic_stderr_sink;
    options.max_errors = 20;
    loom_low_descriptor_text_asm_environment_initialize(
        &low_registry_.registry, &options.low_asm_environment);
    IREE_CHECK_OK(loom_text_parse(source, filename, &context_, &block_pool_,
                                  &options, &module));
    modules_.push_back(module);
    return module;
  }

  std::vector<uint8_t> WriteModule(const loom_module_t* module) {
    iree_io_stream_t* stream = nullptr;
    IREE_CHECK_OK(iree_io_vec_stream_create(
        IREE_IO_STREAM_MODE_WRITABLE | IREE_IO_STREAM_MODE_SEEKABLE |
            IREE_IO_STREAM_MODE_READABLE | IREE_IO_STREAM_MODE_RESIZABLE,
        4096, iree_allocator_system(), &stream));
    loom_text_low_asm_environment_t low_asm_environment = {};
    loom_low_descriptor_text_asm_environment_initialize(&low_registry_.registry,
                                                        &low_asm_environment);
    const loom_bytecode_write_options_t options = {
        .low_repr_environment = low_asm_environment.low_repr,
    };
    IREE_CHECK_OK(
        loom_bytecode_write_module(module, stream, &options, &block_pool_));
    const iree_io_stream_pos_t length = iree_io_stream_length(stream);
    std::vector<uint8_t> bytes(length);
    IREE_CHECK_OK(iree_io_stream_seek(stream, IREE_IO_STREAM_SEEK_SET, 0));
    IREE_CHECK_OK(
        iree_io_stream_read(stream, bytes.size(), bytes.data(), nullptr));
    iree_io_stream_release(stream);
    return bytes;
  }

  std::string Print(const loom_module_t* module) {
    iree_string_builder_t builder;
    iree_string_builder_initialize(iree_allocator_system(), &builder);
    loom_text_low_asm_environment_t low_asm_environment = {};
    loom_low_descriptor_text_asm_environment_initialize(&low_registry_.registry,
                                                        &low_asm_environment);
    const loom_text_print_options_t options = {
        .flags = LOOM_TEXT_PRINT_DEFAULT,
        .low_asm_environment = low_asm_environment,
    };
    IREE_EXPECT_OK(loom_text_print_module_to_builder_with_options(
        module, &builder, &options));
    std::string result(iree_string_builder_buffer(&builder),
                       iree_string_builder_size(&builder));
    iree_string_builder_deinitialize(&builder);
    return result;
  }

  IndexPtr CreateIndex() {
    loom_link_module_index_t* index = nullptr;
    IREE_CHECK_OK(loom_link_module_index_allocate(
        &context_, &block_pool_, iree_allocator_system(), &index));
    return IndexPtr(index);
  }

  iree_host_size_t AddMaterialized(loom_link_module_index_t* index,
                                   const loom_module_t* module,
                                   iree_string_view_t name,
                                   loom_link_provider_role_t role) {
    const loom_link_module_index_add_options_t options = {
        .provider_name = name,
        .role = role,
    };
    iree_host_size_t provider_ordinal = LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL;
    IREE_CHECK_OK(loom_link_module_index_add_materialized(
        index, module, &options, &provider_ordinal));
    return provider_ordinal;
  }

  iree_host_size_t AddBytecode(loom_link_module_index_t* index,
                               const std::vector<uint8_t>& bytecode,
                               iree_string_view_t name,
                               loom_link_provider_role_t role) {
    const loom_link_module_index_add_options_t options = {
        .provider_name = name,
        .role = role,
    };
    iree_host_size_t provider_ordinal = LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL;
    IREE_CHECK_OK(loom_link_module_index_add_bytecode(
        index, iree_make_const_byte_span(bytecode.data(), bytecode.size()),
        name, /*index_options=*/nullptr, &options, &provider_ordinal));
    return provider_ordinal;
  }

  iree_host_size_t AddText(loom_link_module_index_t* index,
                           iree_string_view_t source, iree_string_view_t name,
                           loom_link_provider_role_t role) {
    const loom_link_module_index_add_options_t options = {
        .provider_name = name,
        .role = role,
    };
    loom_text_parse_options_t parse_options = {};
    parse_options.diagnostic_sink.fn = loom_diagnostic_stderr_sink;
    parse_options.max_errors = 20;
    loom_low_descriptor_text_asm_environment_initialize(
        &low_registry_.registry, &parse_options.low_asm_environment);
    iree_host_size_t provider_ordinal = LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL;
    IREE_CHECK_OK(loom_link_module_index_add_text(
        index, source, name, &parse_options, &options, &provider_ordinal));
    return provider_ordinal;
  }

  iree_host_size_t AddProvider(loom_link_module_index_t* index,
                               ProviderForm form, iree_string_view_t source,
                               const loom_module_t* module,
                               const std::vector<uint8_t>& bytecode,
                               iree_string_view_t name,
                               loom_link_provider_role_t role) {
    switch (form) {
      case ProviderForm::kMaterialized:
        return AddMaterialized(index, module, name, role);
      case ProviderForm::kText:
        return AddText(index, source, name, role);
      case ProviderForm::kBytecode:
        return AddBytecode(index, bytecode, name, role);
    }
    IREE_ASSERT_UNREACHABLE("unknown provider form");
    IREE_BUILTIN_UNREACHABLE();
  }

  iree_status_t TryMaterializeWithOptions(
      const loom_link_module_index_t* index,
      const loom_link_plan_options_t* plan_options,
      loom_link_index_materialization_t* out_materialization) {
    loom_text_low_asm_environment_t low_asm_environment = {};
    loom_low_descriptor_text_asm_environment_initialize(&low_registry_.registry,
                                                        &low_asm_environment);
    loom_link_plan_materialization_environment_t environment = {
        .context = &context_,
        .block_pool = &block_pool_,
        .low_repr_environment = low_asm_environment.low_repr,
        .allocator = iree_allocator_system(),
    };
    return loom_link_index_materialize(index, plan_options, &environment,
                                       IREE_SV("linked"), out_materialization);
  }

  iree_status_t TryMaterialize(
      const loom_link_module_index_t* index, iree_string_view_t root,
      loom_link_plan_mode_t mode,
      loom_link_plan_unresolved_policy_t unresolved_policy,
      loom_link_index_materialization_t* out_materialization) {
    const iree_string_view_t roots[] = {root};
    loom_link_plan_options_t plan_options = {
        .mode = mode,
        .root_symbols =
            {
                .count = IREE_ARRAYSIZE(roots),
                .values = roots,
            },
        .unresolved_policy = unresolved_policy,
    };
    return TryMaterializeWithOptions(index, &plan_options, out_materialization);
  }

  iree_status_t TryMerge(
      const loom_link_module_index_t* index,
      loom_link_index_materialization_t* out_materialization) {
    const loom_link_plan_options_t plan_options = {
        .mode = LOOM_LINK_PLAN_MERGE,
    };
    return TryMaterializeWithOptions(index, &plan_options, out_materialization);
  }

  loom_link_index_materialization_t MaterializeWithPolicy(
      const loom_link_module_index_t* index, iree_string_view_t root,
      loom_link_plan_unresolved_policy_t unresolved_policy) {
    loom_link_index_materialization_t materialization = {};
    IREE_CHECK_OK(TryMaterialize(index, root, LOOM_LINK_PLAN_LINK,
                                 unresolved_policy, &materialization));
    return materialization;
  }

  loom_link_index_materialization_t Materialize(
      const loom_link_module_index_t* index, iree_string_view_t root) {
    return MaterializeWithPolicy(index, root, LOOM_LINK_PLAN_UNRESOLVED_ERROR);
  }

  const loom_symbol_t* FindSymbol(const loom_module_t* module,
                                  iree_string_view_t name) {
    for (iree_host_size_t i = 0; i < module->symbols.count; ++i) {
      const loom_symbol_t* symbol = &module->symbols.entries[i];
      if (iree_string_view_equal(
              loom_string_table_get(&module->strings, symbol->name_id), name)) {
        return symbol;
      }
    }
    return nullptr;
  }

  const loom_link_module_index_symbol_t* FindIndexedProviderSymbol(
      const loom_link_module_index_t* index, iree_host_size_t provider_ordinal,
      iree_string_view_t name) {
    const loom_link_module_index_provider_t* provider =
        loom_link_module_index_provider_at(index, provider_ordinal);
    if (!provider) {
      return nullptr;
    }
    for (iree_host_size_t module_offset = 0;
         module_offset < provider->module_count; ++module_offset) {
      const loom_link_module_index_module_t* module =
          loom_link_module_index_module_at(
              index, provider->module_start_ordinal + module_offset);
      for (iree_host_size_t symbol_offset = 0;
           symbol_offset < module->symbol_count; ++symbol_offset) {
        const loom_link_module_index_symbol_t* symbol =
            loom_link_module_index_symbol_at(
                index, module->symbol_start_ordinal + symbol_offset);
        if (iree_string_view_equal(symbol->name, name)) {
          return symbol;
        }
      }
    }
    return nullptr;
  }

  std::string OptionalString(const loom_module_t* module,
                             loom_string_id_t string_id) {
    if (string_id == LOOM_STRING_ID_INVALID) {
      return {};
    }
    const iree_string_view_t value =
        loom_string_table_get(&module->strings, string_id);
    return std::string(value.data, value.size);
  }

  using LinkedSymbolShape = std::tuple<std::string, loom_symbol_flags_t, bool,
                                       std::string, std::string, std::string>;

  std::vector<LinkedSymbolShape> CaptureSymbolShapes(
      const loom_module_t* module) {
    std::vector<LinkedSymbolShape> shapes;
    shapes.reserve(module->symbols.count);
    for (iree_host_size_t i = 0; i < module->symbols.count; ++i) {
      const loom_symbol_t* symbol = &module->symbols.entries[i];
      const iree_string_view_t name =
          loom_string_table_get(&module->strings, symbol->name_id);
      std::string import_module;
      std::string import_symbol;
      std::string export_symbol;
      const loom_func_like_t function =
          loom_func_like_cast(module, symbol->defining_op);
      if (loom_func_like_isa(function)) {
        import_module =
            OptionalString(module, loom_func_like_import_module(function));
        import_symbol =
            OptionalString(module, loom_func_like_import_symbol(function));
        export_symbol =
            OptionalString(module, loom_func_like_export_symbol(function));
      }
      shapes.emplace_back(
          std::string(name.data, name.size), symbol->flags,
          loom_symbol_definition_is_declaration(symbol->definition),
          std::move(import_module), std::move(import_symbol),
          std::move(export_symbol));
    }
    std::sort(shapes.begin(), shapes.end());
    return shapes;
  }

  void Verify(const loom_module_t* module) {
    loom_verify_options_t options = {};
    options.sink.fn = loom_diagnostic_stderr_sink;
    options.max_errors = 100;
    loom_verify_result_t result = {};
    IREE_ASSERT_OK(loom_verify_module(module, &options, &result));
    EXPECT_EQ(result.error_count, 0u);
  }

  iree_arena_block_pool_t block_pool_ = {};
  loom_context_t context_ = {};
  loom_target_low_descriptor_registry_t low_registry_ = {};
  std::vector<loom_module_t*> modules_;
};

TEST_F(LinkIndexMaterializerTest,
       SelectsBytecodeProviderWithoutReadingRejectedBody) {
  loom_module_t* root = Parse(IREE_SV(R"(
template.decl @demo.choose(%x: i32) -> (i32) where [multiple_of(%x, 16)]

func.def public @entry(%x: i32) -> (i32) where [range(%x, 32, 32)] {
  %result = template.apply<@demo.choose>(%x) : (i32) -> (i32)
  func.return %result : i32
}
)"),
                              IREE_SV("root.loom"));
  loom_module_t* library = Parse(IREE_SV(R"(
template.decl @demo.choose(%x: i32) -> (i32)

template.def<@demo.choose> priority(10) @fast(%x: i32) -> (i32) {
  template.return %x : i32
}

template.def<@demo.choose> priority(1) @slow(%x: i32) -> (i32) {
  template.return %x : i32
}
)"),
                                 IREE_SV("library.loom"));
  std::vector<uint8_t> library_bytecode = WriteModule(library);

  IndexPtr index = CreateIndex();
  AddMaterialized(index.get(), root, IREE_SV("root"),
                  LOOM_LINK_PROVIDER_ROLE_INPUT);
  const iree_host_size_t library_provider =
      AddBytecode(index.get(), library_bytecode, IREE_SV("library"),
                  LOOM_LINK_PROVIDER_ROLE_LIBRARY);
  const loom_link_module_index_provider_t* indexed_library =
      loom_link_module_index_provider_at(index.get(), library_provider);
  ASSERT_NE(indexed_library, nullptr);
  const loom_bytecode_module_metadata_t* metadata =
      &indexed_library->bytecode.metadata.modules[0];
  const loom_bytecode_symbol_metadata_t* slow_metadata = nullptr;
  for (iree_host_size_t i = 0; i < metadata->symbol_count; ++i) {
    if (iree_string_view_equal(metadata->symbols[i].name, IREE_SV("slow"))) {
      slow_metadata = &metadata->symbols[i];
      break;
    }
  }
  ASSERT_NE(slow_metadata, nullptr);
  ASSERT_GT(slow_metadata->region_payload_count, 0u);
  for (uint8_t i = 0; i < slow_metadata->region_payload_count; ++i) {
    const loom_bytecode_region_payload_metadata_t* payload =
        &metadata
             ->region_payloads[slow_metadata->first_region_payload_index + i];
    std::fill_n(library_bytecode.data() + payload->absolute_offset,
                payload->length, UINT8_C(0xFF));
  }

  loom_link_index_materialization_t materialization =
      Materialize(index.get(), IREE_SV("@entry"));
  ASSERT_NE(materialization.plan, nullptr);
  ASSERT_NE(materialization.product.module, nullptr);
  Verify(materialization.product.module);
  EXPECT_NE(FindSymbol(materialization.product.module, IREE_SV("fast")),
            nullptr);
  EXPECT_EQ(FindSymbol(materialization.product.module, IREE_SV("slow")),
            nullptr);

  const loom_link_module_index_symbol_t* fast =
      loom_link_module_index_lookup_private(
          index.get(), loom_link_module_index_module_at(index.get(), 1),
          IREE_SV("fast"));
  const loom_link_module_index_symbol_t* slow =
      loom_link_module_index_lookup_private(
          index.get(), loom_link_module_index_module_at(index.get(), 1),
          IREE_SV("slow"));
  ASSERT_NE(fast, nullptr);
  ASSERT_NE(slow, nullptr);
  EXPECT_TRUE(
      loom_link_plan_contains_symbol(materialization.plan, fast->ordinal));
  EXPECT_FALSE(
      loom_link_plan_contains_symbol(materialization.plan, slow->ordinal));
  loom_link_index_materialization_deinitialize(&materialization);
}

TEST_F(LinkIndexMaterializerTest,
       PreservesTargetDependentCandidatesAcrossProviderForms) {
  const iree_string_view_t root_source =
      LinkIndexFixture(IREE_SV("target_roots.loom"));
  const iree_string_view_t provider_source =
      LinkIndexFixture(IREE_SV("target_providers.loom"));
  ASSERT_FALSE(iree_string_view_is_empty(root_source));
  ASSERT_FALSE(iree_string_view_is_empty(provider_source));
  loom_module_t* root = Parse(root_source, IREE_SV("target_roots.loom"));
  loom_module_t* provider =
      Parse(provider_source, IREE_SV("target_providers.loom"));
  ASSERT_NE(root, nullptr);
  ASSERT_NE(provider, nullptr);
  const std::vector<uint8_t> provider_bytecode = WriteModule(provider);

  for (const ProviderForm form :
       {ProviderForm::kText, ProviderForm::kBytecode}) {
    SCOPED_TRACE(form == ProviderForm::kText ? "text" : "bytecode");
    IndexPtr index = CreateIndex();
    AddMaterialized(index.get(), root, IREE_SV("root"),
                    LOOM_LINK_PROVIDER_ROLE_INPUT);
    AddProvider(index.get(), form, provider_source, provider, provider_bytecode,
                IREE_SV("providers"), LOOM_LINK_PROVIDER_ROLE_LIBRARY);

    loom_link_index_materialization_t unknown =
        Materialize(index.get(), IREE_SV("@unknown"));
    Verify(unknown.product.module);
    EXPECT_NE(FindSymbol(unknown.product.module, IREE_SV("specialized")),
              nullptr);
    EXPECT_NE(FindSymbol(unknown.product.module, IREE_SV("generic")), nullptr);
    EXPECT_EQ(FindSymbol(unknown.product.module, IREE_SV("shadowed")), nullptr);
    loom_link_index_materialization_deinitialize(&unknown);

    loom_link_index_materialization_t known =
        Materialize(index.get(), IREE_SV("@known"));
    Verify(known.product.module);
    EXPECT_NE(FindSymbol(known.product.module, IREE_SV("specialized")),
              nullptr);
    EXPECT_EQ(FindSymbol(known.product.module, IREE_SV("generic")), nullptr);
    EXPECT_EQ(FindSymbol(known.product.module, IREE_SV("shadowed")), nullptr);
    loom_link_index_materialization_deinitialize(&known);
  }
}

TEST_F(LinkIndexMaterializerTest,
       PreservesCachedContractsAcrossNestedProviderDiscovery) {
  const iree_string_view_t root_source =
      LinkIndexFixture(IREE_SV("nested_roots.loom"));
  const iree_string_view_t outer_source =
      LinkIndexFixture(IREE_SV("nested_outer.loom"));
  const iree_string_view_t inner_source =
      LinkIndexFixture(IREE_SV("nested_inner.loom"));
  ASSERT_FALSE(iree_string_view_is_empty(root_source));
  ASSERT_FALSE(iree_string_view_is_empty(outer_source));
  ASSERT_FALSE(iree_string_view_is_empty(inner_source));
  loom_module_t* root = Parse(root_source, IREE_SV("nested_roots.loom"));
  loom_module_t* outer = Parse(outer_source, IREE_SV("nested_outer.loom"));
  loom_module_t* inner = Parse(inner_source, IREE_SV("nested_inner.loom"));
  ASSERT_NE(root, nullptr);
  ASSERT_NE(outer, nullptr);
  ASSERT_NE(inner, nullptr);
  const std::vector<uint8_t> outer_bytecode = WriteModule(outer);
  const std::vector<uint8_t> inner_bytecode = WriteModule(inner);

  for (const ProviderForm outer_form :
       {ProviderForm::kMaterialized, ProviderForm::kText,
        ProviderForm::kBytecode}) {
    SCOPED_TRACE(static_cast<int>(outer_form));
    for (const ProviderForm inner_form :
         {ProviderForm::kMaterialized, ProviderForm::kText,
          ProviderForm::kBytecode}) {
      SCOPED_TRACE(static_cast<int>(inner_form));
      IndexPtr index = CreateIndex();
      AddMaterialized(index.get(), root, IREE_SV("root"),
                      LOOM_LINK_PROVIDER_ROLE_INPUT);
      AddProvider(index.get(), outer_form, outer_source, outer, outer_bytecode,
                  IREE_SV("outer"), LOOM_LINK_PROVIDER_ROLE_LIBRARY);
      AddProvider(index.get(), inner_form, inner_source, inner, inner_bytecode,
                  IREE_SV("inner"), LOOM_LINK_PROVIDER_ROLE_LIBRARY);

      loom_link_index_materialization_t materialization =
          Materialize(index.get(), IREE_SV("@entry"));
      Verify(materialization.product.module);
      EXPECT_NE(
          FindSymbol(materialization.product.module, IREE_SV("outer_selected")),
          nullptr);
      EXPECT_NE(
          FindSymbol(materialization.product.module, IREE_SV("inner_selected")),
          nullptr);
      EXPECT_NE(
          FindSymbol(materialization.product.module, IREE_SV("inner_rejected")),
          nullptr);
      EXPECT_EQ(
          FindSymbol(materialization.product.module, IREE_SV("outer_before")),
          nullptr);
      EXPECT_EQ(
          FindSymbol(materialization.product.module, IREE_SV("outer_after")),
          nullptr);
      loom_link_index_materialization_deinitialize(&materialization);
    }
  }
}

TEST_F(LinkIndexMaterializerTest,
       PreservesScopedTypesThroughSelectedBytecodeMaterialization) {
  const iree_string_view_t provider_source =
      LinkIndexFixture(IREE_SV("scoped_type_provider.loom"));
  const iree_string_view_t requester_source =
      LinkIndexFixture(IREE_SV("scoped_type_requester.loom"));
  ASSERT_FALSE(iree_string_view_is_empty(provider_source));
  ASSERT_FALSE(iree_string_view_is_empty(requester_source));
  loom_module_t* provider =
      Parse(provider_source, IREE_SV("scoped_type_provider.loom"));
  loom_module_t* requester =
      Parse(requester_source, IREE_SV("scoped_type_requester.loom"));
  ASSERT_NE(provider, nullptr);
  ASSERT_NE(requester, nullptr);
  const std::vector<uint8_t> provider_bytecode = WriteModule(provider);

  IndexPtr index = CreateIndex();
  AddMaterialized(index.get(), requester, IREE_SV("requester"),
                  LOOM_LINK_PROVIDER_ROLE_INPUT);
  AddBytecode(index.get(), provider_bytecode, IREE_SV("provider.loombc"),
              LOOM_LINK_PROVIDER_ROLE_LIBRARY);

  loom_link_index_materialization_t call =
      Materialize(index.get(), IREE_SV("@call_register_type_binding"));
  Verify(call.product.module);
  const std::string call_text = Print(call.product.module);
  EXPECT_NE(
      call_text.find("@register_type_binding(%width: reg<test.i32 : index>, "
                     "%value: reg<test.i32 : vector<[%width]xf32>>)"),
      std::string::npos);
  EXPECT_NE(
      call_text.find("@call_register_type_binding(%width: reg<test.i32 : "
                     "index>, %value: reg<test.i32 : vector<[%width]xf32>>)"),
      std::string::npos);
  EXPECT_NE(call_text.find("low.func.call @register_type_binding"),
            std::string::npos);
  EXPECT_EQ(call_text.find("low.func.decl"), std::string::npos);
  EXPECT_EQ(call_text.find("vector<?>"), std::string::npos);
  loom_link_index_materialization_deinitialize(&call);

  loom_link_index_materialization_t resource =
      Materialize(index.get(), IREE_SV("@resource_type_binding"));
  Verify(resource.product.module);
  const std::string resource_text = Print(resource.product.module);
  EXPECT_NE(resource_text.find("source_type = vector<[%width]xf32>"),
            std::string::npos);
  EXPECT_EQ(resource_text.find("low.func.decl"), std::string::npos);
  EXPECT_EQ(resource_text.find("vector<?>"), std::string::npos);
  loom_link_index_materialization_deinitialize(&resource);
}

TEST_F(LinkIndexMaterializerTest,
       SelectsBytecodeProviderFromCompleteApplicabilityContract) {
  loom_module_t* root = Parse(IREE_SV(R"(
test.target<low_core> @request_target {subgroup_size = 64}

template.decl @demo.choose(%x: i32) -> (i32)

func.def public target(@request_target) @entry(%x: i32) -> (i32) where [range(%x, 32, 32)] {
  %result = template.apply<@demo.choose>(%x) : (i32) -> (i32)
  func.return %result : i32
}
)"),
                              IREE_SV("root.loom"));
  loom_module_t* library = Parse(IREE_SV(R"(
test.target<low_core> @matching_target
test.target<quirky> @mismatched_target

template.decl @demo.choose(%x: i32) -> (i32)

template.def<@demo.choose> target(@mismatched_target) priority(50) @wrong_target(%x: i32) -> (i32) {
  template.return %x : i32
}

template.def<@demo.choose> requires [#target.subgroup.size<32>] priority(40) @wrong_requires(%x: i32) -> (i32) {
  template.return %x : i32
}

template.def<@demo.choose> priority(30) @wrong_predicate(%x: i32) -> (i32) where [range(%x, 33, 33)] {
  template.return %x : i32
}

template.def<@demo.choose> target(@matching_target) requires [#target.subgroup.size<64>] priority(20) @selected(%x: i32) -> (i32) where [multiple_of(%x, 16)] {
  template.return %x : i32
}

template.def<@demo.choose> priority(1) @fallback(%x: i32) -> (i32) {
  template.return %x : i32
}
)"),
                                 IREE_SV("library.loom"));
  std::vector<uint8_t> library_bytecode = WriteModule(library);

  IndexPtr index = CreateIndex();
  AddMaterialized(index.get(), root, IREE_SV("root"),
                  LOOM_LINK_PROVIDER_ROLE_INPUT);
  const iree_host_size_t library_provider =
      AddBytecode(index.get(), library_bytecode, IREE_SV("library"),
                  LOOM_LINK_PROVIDER_ROLE_LIBRARY);
  const loom_link_module_index_provider_t* indexed_library =
      loom_link_module_index_provider_at(index.get(), library_provider);
  ASSERT_NE(indexed_library, nullptr);
  const loom_bytecode_module_metadata_t* metadata =
      &indexed_library->bytecode.metadata.modules[0];
  const char* rejected_provider_names[] = {"wrong_target", "wrong_requires",
                                           "wrong_predicate", "fallback"};
  for (const char* rejected_provider_name : rejected_provider_names) {
    const loom_bytecode_symbol_metadata_t* rejected_metadata = nullptr;
    for (iree_host_size_t i = 0; i < metadata->symbol_count; ++i) {
      if (iree_string_view_equal(
              metadata->symbols[i].name,
              iree_make_cstring_view(rejected_provider_name))) {
        rejected_metadata = &metadata->symbols[i];
        break;
      }
    }
    ASSERT_NE(rejected_metadata, nullptr);
    ASSERT_GT(rejected_metadata->region_payload_count, 0u);
    for (uint8_t i = 0; i < rejected_metadata->region_payload_count; ++i) {
      const loom_bytecode_region_payload_metadata_t* payload =
          &metadata
               ->region_payloads[rejected_metadata->first_region_payload_index +
                                 i];
      std::fill_n(library_bytecode.data() + payload->absolute_offset,
                  payload->length, UINT8_C(0xFF));
    }
  }

  loom_link_index_materialization_t materialization =
      Materialize(index.get(), IREE_SV("@entry"));
  ASSERT_NE(materialization.plan, nullptr);
  ASSERT_NE(materialization.product.module, nullptr);
  Verify(materialization.product.module);
  EXPECT_NE(FindSymbol(materialization.product.module, IREE_SV("selected")),
            nullptr);
  EXPECT_NE(
      FindSymbol(materialization.product.module, IREE_SV("matching_target")),
      nullptr);
  for (const char* rejected_provider_name : rejected_provider_names) {
    EXPECT_EQ(FindSymbol(materialization.product.module,
                         iree_make_cstring_view(rejected_provider_name)),
              nullptr);
  }
  EXPECT_EQ(
      FindSymbol(materialization.product.module, IREE_SV("mismatched_target")),
      nullptr);
  loom_link_index_materialization_deinitialize(&materialization);
}

TEST_F(LinkIndexMaterializerTest,
       PreservesPredicatePositionsAcrossProviderRepresentations) {
  const auto root_source = IREE_SV(R"(
template.decl @choose(%left: index, %right: index) -> (index)
template.decl @produce(%input: index) -> (%first: index, %second: index)

func.def public @ascending(%left: index, %right: index) -> (index) where [eq(%left, 1), eq(%right, 32)] {
  %result = template.apply<@choose>(%left, %right) : (index, index) -> (index)
  func.return %result : index
}

func.def public @descending(%left: index, %right: index) -> (index) where [eq(%left, 32), eq(%right, 1)] {
  %result = template.apply<@choose>(%left, %right) : (index, index) -> (index)
  func.return %result : index
}

func.def public @result_unknown(%input: index) -> (index, index) where [eq(%input, 64)] {
  %first, %second = template.apply<@produce>(%input) : (index) -> (index, index)
  func.return %first, %second : index, index
}
)");
  const auto library_source = IREE_SV(R"(
template.decl @padding(%a: i32, %b: i32, %c: i32) -> (i32)
template.decl @choose(%left: index, %right: index) -> (index)
template.decl @produce(%input: index) -> (%first: index, %second: index)

template.def<@choose> priority(10) @ordered(%left: index, %right: index) -> (index) where [lt(%left, %right), eq(%right, 32)] {
  template.return %left : index
}

template.def<@choose> @fallback(%left: index, %right: index) -> (index) {
  template.return %right : index
}

template.def<@produce> priority(10) @result_constrained(%input: index) -> (%first: index, %second: index) where [eq(%second, 64)] {
  template.return %input, %input : index, index
}

template.def<@produce> @result_fallback(%input: index) -> (index, index) {
  template.return %input, %input : index, index
}
)");
  const loom_module_t* root = Parse(root_source, IREE_SV("roots.loom"));
  const loom_module_t* library = Parse(library_source, IREE_SV("library.loom"));
  const auto root_bytecode = WriteModule(root);
  const auto library_bytecode = WriteModule(library);
  for (auto root_form : {ProviderForm::kMaterialized, ProviderForm::kText,
                         ProviderForm::kBytecode}) {
    for (auto library_form : {ProviderForm::kMaterialized, ProviderForm::kText,
                              ProviderForm::kBytecode}) {
      SCOPED_TRACE(static_cast<int>(root_form));
      SCOPED_TRACE(static_cast<int>(library_form));
      IndexPtr index = CreateIndex();
      AddProvider(index.get(), root_form, root_source, root, root_bytecode,
                  IREE_SV("root"), LOOM_LINK_PROVIDER_ROLE_INPUT);
      AddProvider(index.get(), library_form, library_source, library,
                  library_bytecode, IREE_SV("library"),
                  LOOM_LINK_PROVIDER_ROLE_LIBRARY);
      for (auto entry : {IREE_SV("@ascending"), IREE_SV("@descending"),
                         IREE_SV("@result_unknown")}) {
        SCOPED_TRACE(std::string(entry.data, entry.size));
        auto materialization = Materialize(index.get(), entry);
        const loom_module_t* linked = materialization.product.module;
        ASSERT_NE(linked, nullptr);
        Verify(linked);
        const bool ascending =
            iree_string_view_equal(entry, IREE_SV("@ascending"));
        const bool descending =
            iree_string_view_equal(entry, IREE_SV("@descending"));
        EXPECT_EQ(FindSymbol(linked, IREE_SV("ordered")) != nullptr, ascending);
        EXPECT_EQ(FindSymbol(linked, IREE_SV("fallback")) != nullptr,
                  descending);
        // A provider's result requirement is still unknown before selection,
        // even when its body would return the known input in that position.
        EXPECT_EQ(FindSymbol(linked, IREE_SV("result_constrained")) != nullptr,
                  !ascending && !descending);
        EXPECT_EQ(FindSymbol(linked, IREE_SV("result_fallback")) != nullptr,
                  !ascending && !descending);
        loom_link_index_materialization_deinitialize(&materialization);
      }
    }
  }
}

TEST_F(LinkIndexMaterializerTest,
       RejectedFamilyDoesNotReadBytecodeProviderBody) {
  loom_module_t* root = Parse(IREE_SV(R"(
template.decl @demo.choose(%x: i32) -> (i32) where [multiple_of(%x, 16)]

func.def public @entry(%x: i32) -> (i32) where [range(%x, 15, 15)] {
  %result = template.apply<@demo.choose>(%x) : (i32) -> (i32)
  func.return %result : i32
}
)"),
                              IREE_SV("root.loom"));
  loom_module_t* library = Parse(IREE_SV(R"(
template.decl @demo.choose(%x: i32) -> (i32) where [multiple_of(%x, 16)]

template.def<@demo.choose> @implementation(%x: i32) -> (i32) {
  template.return %x : i32
}
)"),
                                 IREE_SV("library.loom"));
  std::vector<uint8_t> library_bytecode = WriteModule(library);

  IndexPtr index = CreateIndex();
  AddMaterialized(index.get(), root, IREE_SV("root"),
                  LOOM_LINK_PROVIDER_ROLE_INPUT);
  const iree_host_size_t library_provider =
      AddBytecode(index.get(), library_bytecode, IREE_SV("library"),
                  LOOM_LINK_PROVIDER_ROLE_LIBRARY);
  const loom_link_module_index_provider_t* indexed_library =
      loom_link_module_index_provider_at(index.get(), library_provider);
  ASSERT_NE(indexed_library, nullptr);
  const loom_bytecode_module_metadata_t* metadata =
      &indexed_library->bytecode.metadata.modules[0];
  const loom_bytecode_symbol_metadata_t* implementation_metadata = nullptr;
  for (iree_host_size_t i = 0; i < metadata->symbol_count; ++i) {
    if (iree_string_view_equal(metadata->symbols[i].name,
                               IREE_SV("implementation"))) {
      implementation_metadata = &metadata->symbols[i];
      break;
    }
  }
  ASSERT_NE(implementation_metadata, nullptr);
  ASSERT_GT(implementation_metadata->region_payload_count, 0u);
  for (uint8_t i = 0; i < implementation_metadata->region_payload_count; ++i) {
    const loom_bytecode_region_payload_metadata_t* payload =
        &metadata->region_payloads
             [implementation_metadata->first_region_payload_index + i];
    std::fill_n(library_bytecode.data() + payload->absolute_offset,
                payload->length, UINT8_C(0xFF));
  }

  loom_link_index_materialization_t materialization = MaterializeWithPolicy(
      index.get(), IREE_SV("@entry"), LOOM_LINK_PLAN_UNRESOLVED_ALLOW);
  ASSERT_NE(materialization.plan, nullptr);
  ASSERT_NE(materialization.product.module, nullptr);
  Verify(materialization.product.module);
  EXPECT_EQ(
      FindSymbol(materialization.product.module, IREE_SV("implementation")),
      nullptr);

  const loom_link_module_index_symbol_t* implementation =
      loom_link_module_index_lookup_private(
          index.get(), loom_link_module_index_module_at(index.get(), 1),
          IREE_SV("implementation"));
  ASSERT_NE(implementation, nullptr);
  EXPECT_FALSE(loom_link_plan_contains_symbol(materialization.plan,
                                              implementation->ordinal));
  loom_link_index_materialization_deinitialize(&materialization);
}

TEST_F(LinkIndexMaterializerTest,
       SelectsBytecodeProviderWithModuleDependentSignature) {
  loom_module_t* root = Parse(IREE_SV(R"(
template.decl @demo.choose(%arg: hal.buffer) -> (hal.buffer)

func.def public @entry(%arg: hal.buffer) -> (hal.buffer) {
  %result = template.apply<@demo.choose>(%arg) : (hal.buffer) -> (hal.buffer)
  func.return %result : hal.buffer
}
)"),
                              IREE_SV("root.loom"));
  loom_module_t* library = Parse(IREE_SV(R"(
template.decl @demo.choose(%arg: hal.buffer) -> (hal.buffer)

template.def<@demo.choose> priority(10) @implementation(%arg: hal.buffer) -> (hal.buffer) {
  template.return %arg : hal.buffer
}

template.def<@demo.choose> priority(1) @fallback(%arg: hal.buffer) -> (hal.buffer) {
  template.return %arg : hal.buffer
}
)"),
                                 IREE_SV("library.loom"));
  const std::vector<uint8_t> library_bytecode = WriteModule(library);

  IndexPtr index = CreateIndex();
  AddMaterialized(index.get(), root, IREE_SV("root"),
                  LOOM_LINK_PROVIDER_ROLE_INPUT);
  AddBytecode(index.get(), library_bytecode, IREE_SV("library"),
              LOOM_LINK_PROVIDER_ROLE_LIBRARY);

  loom_link_index_materialization_t materialization =
      Materialize(index.get(), IREE_SV("@entry"));
  Verify(materialization.product.module);
  EXPECT_NE(
      FindSymbol(materialization.product.module, IREE_SV("implementation")),
      nullptr);
  EXPECT_EQ(FindSymbol(materialization.product.module, IREE_SV("fallback")),
            nullptr);
  loom_link_index_materialization_deinitialize(&materialization);
}

TEST_F(LinkIndexMaterializerTest, LinkPreservesUnsatisfiedTemplateApplication) {
  loom_module_t* root = Parse(IREE_SV(R"(
template.decl @demo.missing(%x: i32) -> (i32)

func.def public @entry(%x: i32) -> (i32) {
  %result = template.apply<@demo.missing>(%x) : (i32) -> (i32)
  func.return %result : i32
}
)"),
                              IREE_SV("root.loom"));

  IndexPtr index = CreateIndex();
  AddMaterialized(index.get(), root, IREE_SV("root"),
                  LOOM_LINK_PROVIDER_ROLE_INPUT);

  loom_link_index_materialization_t materialization = {};
  IREE_ASSERT_OK(
      TryMaterialize(index.get(), IREE_SV("@entry"), LOOM_LINK_PLAN_LINK,
                     LOOM_LINK_PLAN_UNRESOLVED_ERROR, &materialization));
  Verify(materialization.product.module);
  EXPECT_NE(FindSymbol(materialization.product.module, IREE_SV("demo.missing")),
            nullptr);
  EXPECT_NE(FindSymbol(materialization.product.module, IREE_SV("entry")),
            nullptr);
  loom_link_index_materialization_deinitialize(&materialization);
}

TEST_F(LinkIndexMaterializerTest, MergeRetainsOnlyInputProviders) {
  loom_module_t* root = Parse(IREE_SV(R"(
template.decl @demo.choose(%x: i32) -> (i32)

func.def public @entry(%x: i32) -> (i32) {
  %result = template.apply<@demo.choose>(%x) : (i32) -> (i32)
  func.return %result : i32
}
)"),
                              IREE_SV("root.loom"));
  loom_module_t* library = Parse(IREE_SV(R"(
template.decl @demo.choose(%x: i32) -> (i32)

template.def<@demo.choose> priority(10) @fast(%x: i32) -> (i32) {
  template.return %x : i32
}

template.def<@demo.choose> priority(1) @slow(%x: i32) -> (i32) {
  template.return %x : i32
}
)"),
                                 IREE_SV("library.loom"));
  const std::vector<uint8_t> library_bytecode = WriteModule(library);

  IndexPtr index = CreateIndex();
  AddMaterialized(index.get(), root, IREE_SV("root"),
                  LOOM_LINK_PROVIDER_ROLE_INPUT);
  AddBytecode(index.get(), library_bytecode, IREE_SV("library"),
              LOOM_LINK_PROVIDER_ROLE_LIBRARY);

  loom_link_index_materialization_t materialization = {};
  IREE_ASSERT_OK(TryMerge(index.get(), &materialization));
  Verify(materialization.product.module);
  EXPECT_NE(FindSymbol(materialization.product.module, IREE_SV("entry")),
            nullptr);
  EXPECT_NE(FindSymbol(materialization.product.module, IREE_SV("demo.choose")),
            nullptr);
  EXPECT_EQ(FindSymbol(materialization.product.module, IREE_SV("fast")),
            nullptr);
  EXPECT_EQ(FindSymbol(materialization.product.module, IREE_SV("slow")),
            nullptr);
  loom_link_index_materialization_deinitialize(&materialization);
}

TEST_F(LinkIndexMaterializerTest,
       MergeRejectsDuplicatePublicConcreteDefinitions) {
  loom_module_t* first = Parse(IREE_SV(R"(
func.def public @same(%x: i32) -> (i32) {
  func.return %x : i32
}
)"),
                               IREE_SV("first.loom"));
  loom_module_t* second = Parse(IREE_SV(R"(
func.def public @same(%x: i32) -> (i32) {
  func.return %x : i32
}
)"),
                                IREE_SV("second.loom"));
  const std::vector<uint8_t> second_bytecode = WriteModule(second);

  IndexPtr index = CreateIndex();
  AddMaterialized(index.get(), first, IREE_SV("first"),
                  LOOM_LINK_PROVIDER_ROLE_INPUT);
  AddBytecode(index.get(), second_bytecode, IREE_SV("second"),
              LOOM_LINK_PROVIDER_ROLE_INPUT);

  loom_link_index_materialization_t materialization = {};
  IREE_EXPECT_OK(TryMerge(index.get(), &materialization));
  EXPECT_EQ(materialization.plan, nullptr);
  EXPECT_EQ(materialization.product.module, nullptr);
}

TEST_F(LinkIndexMaterializerTest,
       MergeResolvesPrivateOwnerIndependentOfProviderOrder) {
  const iree_string_view_t owner_source = IREE_SV(R"(
func.def @helper(%x: i32) -> (i32) {
  func.return %x : i32
}

func.def @local(%x: i32) -> (i32) {
  func.return %x : i32
}
)");
  const iree_string_view_t requester_source = IREE_SV(R"(
func.decl @helper(%x: i32) -> (i32)

func.def @local(%x: i32) -> (i32) {
  %sum = scalar.addi %x, %x : i32
  func.return %sum : i32
}

func.def public @entry(%x: i32) -> (i32) {
  %result = func.call @helper(%x) : (i32) -> (i32)
  func.return %result : i32
}
)");
  const iree_string_view_t companion_source = IREE_SV(R"(
func.def @sentinel(%x: i32) -> (i32) {
  func.return %x : i32
}
)");
  loom_module_t* owner = Parse(owner_source, IREE_SV("owner.loom"));
  loom_module_t* requester = Parse(requester_source, IREE_SV("requester.loom"));
  loom_module_t* companion = Parse(companion_source, IREE_SV("companion.loom"));
  const std::vector<uint8_t> owner_bytecode = WriteModule(owner);
  const std::vector<uint8_t> requester_bytecode = WriteModule(requester);
  const std::vector<uint8_t> companion_bytecode = WriteModule(companion);

  enum ProviderId {
    kOwner,
    kRequester,
    kCompanion,
  };
  struct Variant {
    const char* name;
    std::array<ProviderId, 3> insertion_order;
    std::array<ProviderForm, 3> provider_forms;
  };
  const Variant variants[] = {
      {
          "owner-first",
          {kOwner, kCompanion, kRequester},
          {ProviderForm::kMaterialized, ProviderForm::kText,
           ProviderForm::kBytecode},
      },
      {
          "requester-first",
          {kRequester, kOwner, kCompanion},
          {ProviderForm::kMaterialized, ProviderForm::kText,
           ProviderForm::kBytecode},
      },
      {
          "owner-last",
          {kCompanion, kRequester, kOwner},
          {ProviderForm::kMaterialized, ProviderForm::kText,
           ProviderForm::kBytecode},
      },
  };

  std::vector<LinkedSymbolShape> reference_symbols;
  for (const Variant& variant : variants) {
    SCOPED_TRACE(variant.name);
    IndexPtr index = CreateIndex();
    iree_host_size_t owner_provider = LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL;
    iree_host_size_t requester_provider =
        LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL;
    for (iree_host_size_t i = 0; i < variant.insertion_order.size(); ++i) {
      switch (variant.insertion_order[i]) {
        case kOwner:
          owner_provider = AddProvider(
              index.get(), variant.provider_forms[i], owner_source, owner,
              owner_bytecode, IREE_SV("owner"), LOOM_LINK_PROVIDER_ROLE_INPUT);
          break;
        case kRequester:
          requester_provider =
              AddProvider(index.get(), variant.provider_forms[i],
                          requester_source, requester, requester_bytecode,
                          IREE_SV("requester"), LOOM_LINK_PROVIDER_ROLE_INPUT);
          break;
        case kCompanion:
          AddProvider(index.get(), variant.provider_forms[i], companion_source,
                      companion, companion_bytecode, IREE_SV("companion"),
                      LOOM_LINK_PROVIDER_ROLE_INPUT);
          break;
      }
    }
    ASSERT_NE(owner_provider, LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL);
    ASSERT_NE(requester_provider, LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL);

    loom_link_index_materialization_t merged = {};
    IREE_ASSERT_OK(TryMerge(index.get(), &merged));
    Verify(merged.product.module);
    ASSERT_EQ(merged.product.module->symbols.count, 5u);
    const loom_symbol_t* helper =
        FindSymbol(merged.product.module, IREE_SV("helper"));
    ASSERT_NE(helper, nullptr);
    EXPECT_FALSE(loom_symbol_definition_is_declaration(helper->definition));
    EXPECT_EQ(FindSymbol(merged.product.module, IREE_SV("helper$link0")),
              nullptr);
    EXPECT_NE(FindSymbol(merged.product.module, IREE_SV("local")), nullptr);
    EXPECT_NE(FindSymbol(merged.product.module, IREE_SV("local$link0")),
              nullptr);
    EXPECT_NE(FindSymbol(merged.product.module, IREE_SV("entry")), nullptr);
    EXPECT_NE(FindSymbol(merged.product.module, IREE_SV("sentinel")), nullptr);

    const loom_link_module_index_symbol_t* source_definition =
        FindIndexedProviderSymbol(index.get(), owner_provider,
                                  IREE_SV("helper"));
    const loom_link_module_index_symbol_t* source_declaration =
        FindIndexedProviderSymbol(index.get(), requester_provider,
                                  IREE_SV("helper"));
    ASSERT_NE(source_definition, nullptr);
    ASSERT_NE(source_declaration, nullptr);
    const loom_symbol_ref_t definition_target =
        merged.product.target_symbols.values[source_definition->ordinal];
    const loom_symbol_ref_t declaration_target =
        merged.product.target_symbols.values[source_declaration->ordinal];
    EXPECT_EQ(declaration_target.module_id, definition_target.module_id);
    EXPECT_EQ(declaration_target.symbol_id, definition_target.symbol_id);

    const std::vector<LinkedSymbolShape> merged_symbols =
        CaptureSymbolShapes(merged.product.module);
    if (reference_symbols.empty()) {
      reference_symbols = merged_symbols;
    } else {
      EXPECT_EQ(merged_symbols, reference_symbols);
    }

    const std::vector<uint8_t> merged_bytecode =
        WriteModule(merged.product.module);
    IndexPtr linked_index = CreateIndex();
    AddBytecode(linked_index.get(), merged_bytecode, IREE_SV("merged.loombc"),
                LOOM_LINK_PROVIDER_ROLE_INPUT);
    loom_link_index_materialization_t linked =
        Materialize(linked_index.get(), IREE_SV("@entry"));
    Verify(linked.product.module);
    EXPECT_EQ(linked.product.module->symbols.count, 2u);
    EXPECT_NE(FindSymbol(linked.product.module, IREE_SV("helper")), nullptr);
    EXPECT_NE(FindSymbol(linked.product.module, IREE_SV("entry")), nullptr);
    loom_link_index_materialization_deinitialize(&linked);
    loom_link_index_materialization_deinitialize(&merged);
  }
}

TEST_F(LinkIndexMaterializerTest,
       SelectsTransitiveDiamondOnceAcrossBytecodeLibraries) {
  loom_module_t* root = Parse(IREE_SV(R"(
template.decl @demo.left(%x: i32) -> (i32)
template.decl @demo.right(%x: i32) -> (i32)

func.def public @entry(%x: i32) -> (i32) {
  %left = template.apply<@demo.left>(%x) : (i32) -> (i32)
  %right = template.apply<@demo.right>(%left) : (i32) -> (i32)
  func.return %right : i32
}
)"),
                              IREE_SV("root.loom"));
  loom_module_t* frontier = Parse(IREE_SV(R"(
template.decl @demo.left(%x: i32) -> (i32)
template.decl @demo.right(%x: i32) -> (i32)
template.decl @demo.shared(%x: i32) -> (i32)

template.def<@demo.left> @left_impl(%x: i32) -> (i32) {
  %result = template.apply<@demo.shared>(%x) : (i32) -> (i32)
  template.return %result : i32
}

template.def<@demo.right> @right_impl(%x: i32) -> (i32) {
  %result = template.apply<@demo.shared>(%x) : (i32) -> (i32)
  template.return %result : i32
}
)"),
                                  IREE_SV("frontier.loom"));
  loom_module_t* shared = Parse(IREE_SV(R"(
template.decl @demo.shared(%x: i32) -> (i32)
template.decl @demo.leaf(%x: i32) -> (i32)

template.def<@demo.shared> @shared_impl(%x: i32) -> (i32) {
  %result = template.apply<@demo.leaf>(%x) : (i32) -> (i32)
  template.return %result : i32
}
)"),
                                IREE_SV("shared.loom"));
  loom_module_t* leaf = Parse(IREE_SV(R"(
template.decl @demo.leaf(%x: i32) -> (i32)

template.def<@demo.leaf> @leaf_impl(%x: i32) -> (i32) {
  template.return %x : i32
}
)"),
                              IREE_SV("leaf.loom"));
  std::vector<uint8_t> frontier_bytecode = WriteModule(frontier);
  std::vector<uint8_t> shared_bytecode = WriteModule(shared);
  std::vector<uint8_t> leaf_bytecode = WriteModule(leaf);

  IndexPtr index = CreateIndex();
  AddMaterialized(index.get(), root, IREE_SV("root"),
                  LOOM_LINK_PROVIDER_ROLE_INPUT);
  AddBytecode(index.get(), frontier_bytecode, IREE_SV("frontier"),
              LOOM_LINK_PROVIDER_ROLE_LIBRARY);
  AddBytecode(index.get(), shared_bytecode, IREE_SV("shared"),
              LOOM_LINK_PROVIDER_ROLE_LIBRARY);
  AddBytecode(index.get(), leaf_bytecode, IREE_SV("leaf"),
              LOOM_LINK_PROVIDER_ROLE_LIBRARY);

  loom_link_index_materialization_t materialization =
      Materialize(index.get(), IREE_SV("@entry"));
  Verify(materialization.product.module);
  EXPECT_NE(FindSymbol(materialization.product.module, IREE_SV("left_impl")),
            nullptr);
  EXPECT_NE(FindSymbol(materialization.product.module, IREE_SV("right_impl")),
            nullptr);
  EXPECT_NE(FindSymbol(materialization.product.module, IREE_SV("shared_impl")),
            nullptr);
  EXPECT_NE(FindSymbol(materialization.product.module, IREE_SV("leaf_impl")),
            nullptr);

  const struct {
    iree_host_size_t module_ordinal;
    const char* name;
  } provider_sources[] = {
      {1, "left_impl"},
      {1, "right_impl"},
      {2, "shared_impl"},
      {3, "leaf_impl"},
  };
  for (const auto& provider_source : provider_sources) {
    const loom_link_module_index_module_t* module =
        loom_link_module_index_module_at(index.get(),
                                         provider_source.module_ordinal);
    ASSERT_NE(module, nullptr);
    const loom_link_module_index_symbol_t* provider =
        loom_link_module_index_lookup_private(
            index.get(), module, iree_make_cstring_view(provider_source.name));
    ASSERT_NE(provider, nullptr);
    EXPECT_TRUE(loom_link_plan_contains_symbol(materialization.plan,
                                               provider->ordinal));
  }
  loom_link_index_materialization_deinitialize(&materialization);
}

TEST_F(LinkIndexMaterializerTest, LinkRetainsViableNestedProviderSet) {
  loom_module_t* root = Parse(IREE_SV(R"(
template.decl @demo.outer(%x: i32) -> (i32)

func.def public @entry(%x: i32) -> (i32) {
  %result = template.apply<@demo.outer>(%x) : (i32) -> (i32)
  func.return %result : i32
}
)"),
                              IREE_SV("root.loom"));
  loom_module_t* library = Parse(IREE_SV(R"(
template.decl @demo.outer(%x: i32) -> (i32)
template.decl @demo.inner(%x: i32) -> (i32)

template.def<@demo.outer> @outer(%x: i32) -> (i32) {
  %result = template.apply<@demo.inner>(%x) : (i32) -> (i32)
  template.return %result : i32
}

template.def<@demo.inner> priority(10) @specialized(%x: i32) -> (i32) where [range(%x, 1, 1)] {
  template.return %x : i32
}

template.def<@demo.inner> priority(1) @fallback(%x: i32) -> (i32) {
  template.return %x : i32
}
)"),
                                 IREE_SV("library.loom"));

  const std::vector<uint8_t> library_bytecode = WriteModule(library);
  for (bool use_bytecode : {false, true}) {
    SCOPED_TRACE(use_bytecode);
    IndexPtr index = CreateIndex();
    AddMaterialized(index.get(), root, IREE_SV("root"),
                    LOOM_LINK_PROVIDER_ROLE_INPUT);
    if (use_bytecode) {
      AddBytecode(index.get(), library_bytecode, IREE_SV("library"),
                  LOOM_LINK_PROVIDER_ROLE_LIBRARY);
    } else {
      AddMaterialized(index.get(), library, IREE_SV("library"),
                      LOOM_LINK_PROVIDER_ROLE_LIBRARY);
    }
    for (auto policy :
         {LOOM_LINK_PLAN_UNRESOLVED_ERROR, LOOM_LINK_PLAN_UNRESOLVED_ALLOW}) {
      SCOPED_TRACE(policy);
      loom_link_index_materialization_t materialization =
          MaterializeWithPolicy(index.get(), IREE_SV("@entry"), policy);
      Verify(materialization.product.module);
      EXPECT_NE(FindSymbol(materialization.product.module, IREE_SV("outer")),
                nullptr);
      EXPECT_NE(
          FindSymbol(materialization.product.module, IREE_SV("specialized")),
          nullptr);
      EXPECT_NE(FindSymbol(materialization.product.module, IREE_SV("fallback")),
                nullptr);
      loom_link_index_materialization_deinitialize(&materialization);
    }
  }
}

TEST_F(LinkIndexMaterializerTest, LinkLinkInternalizesLibraryDependencies) {
  loom_module_t* requester = Parse(IREE_SV(R"(
func.decl @helper(%x: i32) -> (i32)

func.def public export("request_entry") @entry(%x: i32) -> (i32) {
  %result = func.call @helper(%x) : (i32) -> (i32)
  func.return %result : i32
}
)"),
                                   IREE_SV("requester.loom"));
  loom_module_t* library = Parse(IREE_SV(R"(
func.def public export("library_helper") @helper(%x: i32) -> (i32) {
  func.return %x : i32
}

func.def public export("unrelated") @unused(%x: i32) -> (i32) {
  func.return %x : i32
}
)"),
                                 IREE_SV("library.loom"));

  IndexPtr index = CreateIndex();
  AddMaterialized(index.get(), requester, IREE_SV("requester"),
                  LOOM_LINK_PROVIDER_ROLE_INPUT);
  AddMaterialized(index.get(), library, IREE_SV("library"),
                  LOOM_LINK_PROVIDER_ROLE_LIBRARY);

  loom_link_index_materialization_t materialization =
      Materialize(index.get(), IREE_SV("@entry"));
  Verify(materialization.product.module);

  const loom_symbol_t* entry =
      FindSymbol(materialization.product.module, IREE_SV("entry"));
  const loom_symbol_t* helper =
      FindSymbol(materialization.product.module, IREE_SV("helper"));
  ASSERT_NE(entry, nullptr);
  ASSERT_NE(helper, nullptr);
  EXPECT_EQ(FindSymbol(materialization.product.module, IREE_SV("unused")),
            nullptr);
  EXPECT_TRUE(iree_all_bits_set(
      entry->flags, LOOM_SYMBOL_FLAG_PUBLIC | LOOM_SYMBOL_FLAG_RETAIN));
  EXPECT_FALSE(iree_any_bit_set(
      helper->flags, LOOM_SYMBOL_FLAG_PUBLIC | LOOM_SYMBOL_FLAG_RETAIN));

  loom_func_like_t entry_func =
      loom_func_like_cast(materialization.product.module, entry->defining_op);
  loom_func_like_t helper_func =
      loom_func_like_cast(materialization.product.module, helper->defining_op);
  ASSERT_TRUE(loom_func_like_isa(entry_func));
  ASSERT_TRUE(loom_func_like_isa(helper_func));
  const loom_string_id_t entry_export =
      loom_func_like_export_symbol(entry_func);
  ASSERT_NE(entry_export, LOOM_STRING_ID_INVALID);
  EXPECT_TRUE(iree_string_view_equal(
      loom_string_table_get(&materialization.product.module->strings,
                            entry_export),
      IREE_SV("request_entry")));
  EXPECT_EQ(loom_func_like_export_symbol(helper_func), LOOM_STRING_ID_INVALID);

  loom_link_index_materialization_deinitialize(&materialization);
}

TEST_F(LinkIndexMaterializerTest,
       RequesterDeclarationControlsResolvedRootSurface) {
  loom_module_t* requester = Parse(IREE_SV(R"(
func.decl public export("request_identity") @identity(%x: i32) -> (i32)
)"),
                                   IREE_SV("requester.loom"));
  loom_module_t* library = Parse(IREE_SV(R"(
func.def public export("provider_identity") @identity(%x: i32) -> (i32) {
  func.return %x : i32
}
)"),
                                 IREE_SV("library.loom"));

  IndexPtr index = CreateIndex();
  AddMaterialized(index.get(), library, IREE_SV("library"),
                  LOOM_LINK_PROVIDER_ROLE_LIBRARY);
  AddMaterialized(index.get(), requester, IREE_SV("requester"),
                  LOOM_LINK_PROVIDER_ROLE_INPUT);

  loom_link_index_materialization_t materialization =
      Materialize(index.get(), IREE_SV("@identity"));
  Verify(materialization.product.module);

  const loom_link_module_index_module_t* library_module =
      loom_link_module_index_module_at(index.get(), 0);
  ASSERT_NE(library_module, nullptr);
  const loom_link_module_index_symbol_t* library_identity =
      loom_link_module_index_symbol_at(index.get(),
                                       library_module->symbol_start_ordinal);
  ASSERT_NE(library_identity, nullptr);
  EXPECT_TRUE(loom_link_plan_contains_symbol(materialization.plan,
                                             library_identity->ordinal));

  const loom_symbol_t* identity =
      FindSymbol(materialization.product.module, IREE_SV("identity"));
  ASSERT_NE(identity, nullptr);
  EXPECT_TRUE(iree_all_bits_set(
      identity->flags, LOOM_SYMBOL_FLAG_PUBLIC | LOOM_SYMBOL_FLAG_RETAIN));
  EXPECT_FALSE(loom_symbol_definition_is_declaration(identity->definition));
  loom_func_like_t identity_func = loom_func_like_cast(
      materialization.product.module, identity->defining_op);
  ASSERT_TRUE(loom_func_like_isa(identity_func));
  EXPECT_EQ(loom_func_like_import_module(identity_func),
            LOOM_STRING_ID_INVALID);
  EXPECT_EQ(loom_func_like_import_symbol(identity_func),
            LOOM_STRING_ID_INVALID);
  const loom_string_id_t export_symbol =
      loom_func_like_export_symbol(identity_func);
  ASSERT_NE(export_symbol, LOOM_STRING_ID_INVALID);
  EXPECT_TRUE(iree_string_view_equal(
      loom_string_table_get(&materialization.product.module->strings,
                            export_symbol),
      IREE_SV("request_identity")));

  loom_link_index_materialization_deinitialize(&materialization);
}

TEST_F(LinkIndexMaterializerTest,
       PlainDeclarationDoesNotOwnResolvedRootSurface) {
  loom_module_t* requester = Parse(IREE_SV(R"(
func.decl pure @limits() -> (i32)

func.def public @user() -> (i32) {
  %count = func.call pure @limits() : () -> (i32)
  func.return %count : i32
}
)"),
                                   IREE_SV("requester.loom"));
  loom_module_t* definition = Parse(IREE_SV(R"(
func.def public pure @limits() -> (i32) {
  %four = scalar.constant 4 : i32
  func.return %four : i32
}
)"),
                                    IREE_SV("definition.loom"));

  for (bool definition_first : {false, true}) {
    for (bool limits_first : {false, true}) {
      SCOPED_TRACE(definition_first ? "definition-first" : "declaration-first");
      SCOPED_TRACE(limits_first ? "limits-first" : "user-first");
      IndexPtr index = CreateIndex();
      iree_host_size_t requester_provider =
          LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL;
      iree_host_size_t definition_provider =
          LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL;
      if (definition_first) {
        definition_provider =
            AddMaterialized(index.get(), definition, IREE_SV("definition"),
                            LOOM_LINK_PROVIDER_ROLE_INPUT);
        requester_provider =
            AddMaterialized(index.get(), requester, IREE_SV("requester"),
                            LOOM_LINK_PROVIDER_ROLE_INPUT);
      } else {
        requester_provider =
            AddMaterialized(index.get(), requester, IREE_SV("requester"),
                            LOOM_LINK_PROVIDER_ROLE_INPUT);
        definition_provider =
            AddMaterialized(index.get(), definition, IREE_SV("definition"),
                            LOOM_LINK_PROVIDER_ROLE_INPUT);
      }

      const iree_string_view_t limits_first_roots[] = {
          IREE_SV("@limits"),
          IREE_SV("@user"),
      };
      const iree_string_view_t user_first_roots[] = {
          IREE_SV("@user"),
          IREE_SV("@limits"),
      };
      const loom_link_plan_options_t options = {
          .mode = LOOM_LINK_PLAN_LINK,
          .root_symbols =
              {
                  .count = IREE_ARRAYSIZE(limits_first_roots),
                  .values =
                      limits_first ? limits_first_roots : user_first_roots,
              },
      };
      loom_link_index_materialization_t materialization = {};
      IREE_ASSERT_OK(
          TryMaterializeWithOptions(index.get(), &options, &materialization));
      Verify(materialization.product.module);

      const loom_symbol_t* limits =
          FindSymbol(materialization.product.module, IREE_SV("limits"));
      const loom_symbol_t* user =
          FindSymbol(materialization.product.module, IREE_SV("user"));
      ASSERT_NE(limits, nullptr);
      ASSERT_NE(user, nullptr);
      EXPECT_TRUE(iree_all_bits_set(
          limits->flags, LOOM_SYMBOL_FLAG_PUBLIC | LOOM_SYMBOL_FLAG_RETAIN));
      EXPECT_TRUE(iree_all_bits_set(
          user->flags, LOOM_SYMBOL_FLAG_PUBLIC | LOOM_SYMBOL_FLAG_RETAIN));
      EXPECT_FALSE(loom_symbol_definition_is_declaration(limits->definition));

      const loom_link_module_index_symbol_t* indexed_declaration =
          FindIndexedProviderSymbol(index.get(), requester_provider,
                                    IREE_SV("limits"));
      const loom_link_module_index_symbol_t* indexed_definition =
          FindIndexedProviderSymbol(index.get(), definition_provider,
                                    IREE_SV("limits"));
      ASSERT_NE(indexed_declaration, nullptr);
      ASSERT_NE(indexed_definition, nullptr);
      const loom_link_plan_symbol_t* planned_declaration = nullptr;
      const loom_link_plan_symbol_t* planned_definition = nullptr;
      for (iree_host_size_t i = 0;
           i < loom_link_plan_symbol_count(materialization.plan); ++i) {
        const loom_link_plan_symbol_t* planned_symbol =
            loom_link_plan_symbol_at(materialization.plan, i);
        if (planned_symbol->symbol_ordinal == indexed_declaration->ordinal) {
          planned_declaration = planned_symbol;
        } else if (planned_symbol->symbol_ordinal ==
                   indexed_definition->ordinal) {
          planned_definition = planned_symbol;
        }
      }
      ASSERT_NE(planned_declaration, nullptr);
      ASSERT_NE(planned_definition, nullptr);
      EXPECT_EQ(planned_declaration->reason, LOOM_LINK_PLAN_LIVE_DEPENDENCY);
      EXPECT_EQ(planned_definition->reason, LOOM_LINK_PLAN_LIVE_ROOT);

      loom_link_index_materialization_deinitialize(&materialization);

      loom_link_index_materialization_t user_materialization =
          Materialize(index.get(), IREE_SV("@user"));
      Verify(user_materialization.product.module);
      const loom_symbol_t* hidden_limits =
          FindSymbol(user_materialization.product.module, IREE_SV("limits"));
      ASSERT_NE(hidden_limits, nullptr);
      EXPECT_FALSE(
          iree_any_bit_set(hidden_limits->flags,
                           LOOM_SYMBOL_FLAG_PUBLIC | LOOM_SYMBOL_FLAG_RETAIN));
      loom_link_index_materialization_deinitialize(&user_materialization);
    }
  }
}

TEST_F(LinkIndexMaterializerTest, UnresolvedRootPreservesImportSurface) {
  loom_module_t* requester = Parse(IREE_SV(R"(
func.decl public import("upstream", "identity") export("request_identity") @identity(%x: i32) -> (i32)
)"),
                                   IREE_SV("requester.loom"));

  IndexPtr index = CreateIndex();
  AddMaterialized(index.get(), requester, IREE_SV("requester"),
                  LOOM_LINK_PROVIDER_ROLE_INPUT);

  loom_link_index_materialization_t materialization = MaterializeWithPolicy(
      index.get(), IREE_SV("@identity"), LOOM_LINK_PLAN_UNRESOLVED_ALLOW);
  Verify(materialization.product.module);

  const loom_symbol_t* identity =
      FindSymbol(materialization.product.module, IREE_SV("identity"));
  ASSERT_NE(identity, nullptr);
  EXPECT_TRUE(iree_all_bits_set(
      identity->flags, LOOM_SYMBOL_FLAG_PUBLIC | LOOM_SYMBOL_FLAG_RETAIN));
  EXPECT_TRUE(loom_symbol_definition_is_declaration(identity->definition));
  loom_func_like_t identity_func = loom_func_like_cast(
      materialization.product.module, identity->defining_op);
  ASSERT_TRUE(loom_func_like_isa(identity_func));
  EXPECT_NE(loom_func_like_import_module(identity_func),
            LOOM_STRING_ID_INVALID);
  EXPECT_NE(loom_func_like_import_symbol(identity_func),
            LOOM_STRING_ID_INVALID);

  loom_link_index_materialization_deinitialize(&materialization);
}

TEST_F(LinkIndexMaterializerTest, ExplicitPrivateRootRemainsPrivate) {
  loom_module_t* requester = Parse(IREE_SV(R"(
func.def @entry(%x: i32) -> (i32) {
  func.return %x : i32
}
)"),
                                   IREE_SV("requester.loom"));

  IndexPtr index = CreateIndex();
  AddMaterialized(index.get(), requester, IREE_SV("requester"),
                  LOOM_LINK_PROVIDER_ROLE_INPUT);

  loom_link_index_materialization_t materialization =
      Materialize(index.get(), IREE_SV("@entry"));
  Verify(materialization.product.module);

  const loom_symbol_t* entry =
      FindSymbol(materialization.product.module, IREE_SV("entry"));
  ASSERT_NE(entry, nullptr);
  EXPECT_TRUE(iree_any_bit_set(entry->flags, LOOM_SYMBOL_FLAG_RETAIN));
  EXPECT_FALSE(iree_any_bit_set(entry->flags, LOOM_SYMBOL_FLAG_PUBLIC));

  loom_link_index_materialization_deinitialize(&materialization);
}

TEST_F(LinkIndexMaterializerTest, ExplicitPrivateBytecodeExportRemainsPrivate) {
  loom_module_t* source = Parse(IREE_SV(R"(
func.def export("entry") @entry(%x: i32) -> (i32) {
  func.return %x : i32
}
)"),
                                IREE_SV("library.loom"));
  std::vector<uint8_t> bytecode = WriteModule(source);

  IndexPtr index = CreateIndex();
  AddBytecode(index.get(), bytecode, IREE_SV("library.loombc"),
              LOOM_LINK_PROVIDER_ROLE_LIBRARY);

  loom_link_index_materialization_t materialization =
      Materialize(index.get(), IREE_SV("@entry"));
  Verify(materialization.product.module);

  const loom_symbol_t* entry =
      FindSymbol(materialization.product.module, IREE_SV("entry"));
  ASSERT_NE(entry, nullptr);
  EXPECT_TRUE(iree_any_bit_set(entry->flags, LOOM_SYMBOL_FLAG_RETAIN));
  EXPECT_FALSE(iree_any_bit_set(entry->flags, LOOM_SYMBOL_FLAG_PUBLIC));
  loom_func_like_t function =
      loom_func_like_cast(materialization.product.module, entry->defining_op);
  ASSERT_TRUE(loom_func_like_isa(function));
  const loom_string_id_t export_symbol = loom_func_like_export_symbol(function);
  ASSERT_NE(export_symbol, LOOM_STRING_ID_INVALID);
  EXPECT_TRUE(iree_string_view_equal(
      loom_string_table_get(&materialization.product.module->strings,
                            export_symbol),
      IREE_SV("entry")));

  loom_link_index_materialization_deinitialize(&materialization);
}

TEST_F(LinkIndexMaterializerTest, MergePreservesUnresolvedLibraryContract) {
  loom_module_t* requester = Parse(IREE_SV(R"(
func.decl @helper(%x: i32) -> (i32)

func.def public export("request_entry") @entry(%x: i32) -> (i32) {
  %result = func.call @helper(%x) : (i32) -> (i32)
  func.return %result : i32
}
)"),
                                   IREE_SV("requester.loom"));
  loom_module_t* library = Parse(IREE_SV(R"(
func.def public export("library_helper") @helper(%x: i32) -> (i32) {
  func.return %x : i32
}
)"),
                                 IREE_SV("library.loom"));

  IndexPtr index = CreateIndex();
  AddMaterialized(index.get(), requester, IREE_SV("requester"),
                  LOOM_LINK_PROVIDER_ROLE_INPUT);
  AddMaterialized(index.get(), library, IREE_SV("library"),
                  LOOM_LINK_PROVIDER_ROLE_LIBRARY);

  loom_link_index_materialization_t materialization = {};
  IREE_ASSERT_OK(TryMerge(index.get(), &materialization));
  Verify(materialization.product.module);

  const loom_symbol_t* helper =
      FindSymbol(materialization.product.module, IREE_SV("helper"));
  ASSERT_NE(helper, nullptr);
  EXPECT_TRUE(loom_symbol_definition_is_declaration(helper->definition));
  EXPECT_FALSE(iree_any_bit_set(helper->flags, LOOM_SYMBOL_FLAG_PUBLIC));

  const loom_symbol_t* entry =
      FindSymbol(materialization.product.module, IREE_SV("entry"));
  ASSERT_NE(entry, nullptr);
  EXPECT_TRUE(iree_any_bit_set(entry->flags, LOOM_SYMBOL_FLAG_PUBLIC));

  loom_link_index_materialization_deinitialize(&materialization);
}

TEST_F(LinkIndexMaterializerTest,
       LinkLinkInternalizesGenericSymbolDependencies) {
  loom_module_t* requester = Parse(IREE_SV(R"(
check.case public @case {
  check.return
}

check.benchmark<@case> @benchmark
)"),
                                   IREE_SV("requester.loom"));

  IndexPtr index = CreateIndex();
  AddMaterialized(index.get(), requester, IREE_SV("requester"),
                  LOOM_LINK_PROVIDER_ROLE_INPUT);

  loom_link_index_materialization_t materialization =
      Materialize(index.get(), IREE_SV("@benchmark"));
  Verify(materialization.product.module);

  const loom_symbol_t* check_case =
      FindSymbol(materialization.product.module, IREE_SV("case"));
  ASSERT_NE(check_case, nullptr);
  EXPECT_FALSE(iree_any_bit_set(check_case->flags, LOOM_SYMBOL_FLAG_PUBLIC));

  loom_link_index_materialization_deinitialize(&materialization);
}

TEST_F(LinkIndexMaterializerTest,
       SealedProductsAreEquivalentAcrossProviderRepresentations) {
  const iree_string_view_t requester_source = IREE_SV(R"(
func.decl public export("request_api") @api(%x: i32) -> (i32)
func.decl @provided(%x: i32) -> (i32)
func.decl @partial(%x: i32) -> (i32)

func.def @local(%x: i32) -> (i32) {
  func.return %x : i32
}

func.def @private_root(%x: i32) -> (i32) {
  func.return %x : i32
}

func.def public export("request_entry") @entry(%x: i32) -> (i32) {
  %local = func.call @local(%x) : (i32) -> (i32)
  %provided = func.call @provided(%local) : (i32) -> (i32)
  %partial = func.call @partial(%provided) : (i32) -> (i32)
  %api = func.call @api(%partial) : (i32) -> (i32)
  func.return %api : i32
}
)");
  const iree_string_view_t chosen_source = IREE_SV(R"(
func.def public export("provider_api") @api(%x: i32) -> (i32) {
  func.return %x : i32
}

func.def public export("provider_selected") @provided(%x: i32) -> (i32) {
  func.return %x : i32
}

func.def public export("provider_unused") @unused(%x: i32) -> (i32) {
  func.return %x : i32
}
)");
  const iree_string_view_t partial_source = IREE_SV(R"(
func.decl @external(%x: i32) -> (i32)

func.def public export("partial_api") @partial(%x: i32) -> (i32) {
  %result = func.call @external(%x) : (i32) -> (i32)
  func.return %result : i32
}

func.def public export("partial_unused") @partial_unused(%x: i32) -> (i32) {
  func.return %x : i32
}
)");

  loom_module_t* requester = Parse(requester_source, IREE_SV("requester.loom"));
  loom_module_t* chosen = Parse(chosen_source, IREE_SV("chosen.loom"));
  loom_module_t* partial = Parse(partial_source, IREE_SV("partial.loom"));
  const std::vector<uint8_t> requester_bytecode = WriteModule(requester);
  const std::vector<uint8_t> chosen_bytecode = WriteModule(chosen);

  IndexPtr partial_index = CreateIndex();
  AddMaterialized(partial_index.get(), partial, IREE_SV("partial-source"),
                  LOOM_LINK_PROVIDER_ROLE_INPUT);
  loom_link_index_materialization_t partial_materialization =
      MaterializeWithPolicy(partial_index.get(), IREE_SV("@partial"),
                            LOOM_LINK_PLAN_UNRESOLVED_ALLOW);
  Verify(partial_materialization.product.module);
  ASSERT_EQ(loom_link_plan_symbol_count(partial_materialization.plan), 2u);
  ASSERT_EQ(partial_materialization.product.module->symbols.count, 2u);
  const std::vector<uint8_t> partial_bytecode =
      WriteModule(partial_materialization.product.module);
  loom_link_index_materialization_deinitialize(&partial_materialization);

  enum ProviderId {
    kRequester,
    kChosen,
    kPartial,
  };
  struct Variant {
    const char* name;
    ProviderForm requester_form;
    ProviderForm chosen_form;
    std::array<ProviderId, 3> insertion_order;
  };
  const Variant variants[] = {
      {
          "materialized-requester",
          ProviderForm::kMaterialized,
          ProviderForm::kText,
          {kRequester, kChosen, kPartial},
      },
      {
          "text-requester",
          ProviderForm::kText,
          ProviderForm::kBytecode,
          {kChosen, kPartial, kRequester},
      },
      {
          "bytecode-requester",
          ProviderForm::kBytecode,
          ProviderForm::kMaterialized,
          {kPartial, kChosen, kRequester},
      },
  };

  std::vector<LinkedSymbolShape> reference_symbols;
  for (const Variant& variant : variants) {
    SCOPED_TRACE(variant.name);
    IndexPtr index = CreateIndex();
    iree_host_size_t requester_provider =
        LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL;
    iree_host_size_t chosen_provider = LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL;
    iree_host_size_t partial_provider = LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL;
    for (ProviderId provider : variant.insertion_order) {
      switch (provider) {
        case kRequester:
          requester_provider =
              AddProvider(index.get(), variant.requester_form, requester_source,
                          requester, requester_bytecode, IREE_SV("requester"),
                          LOOM_LINK_PROVIDER_ROLE_INPUT);
          break;
        case kChosen:
          chosen_provider =
              AddProvider(index.get(), variant.chosen_form, chosen_source,
                          chosen, chosen_bytecode, IREE_SV("chosen"),
                          LOOM_LINK_PROVIDER_ROLE_LIBRARY);
          break;
        case kPartial:
          partial_provider = AddBytecode(index.get(), partial_bytecode,
                                         IREE_SV("partial.loombc"),
                                         LOOM_LINK_PROVIDER_ROLE_LIBRARY);
          break;
      }
    }
    ASSERT_NE(requester_provider, LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL);
    ASSERT_NE(chosen_provider, LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL);
    ASSERT_NE(partial_provider, LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL);

    const iree_string_view_t explicit_roots[] = {
        IREE_SV("@private_root"),
    };
    loom_link_plan_options_t options = {
        .mode = LOOM_LINK_PLAN_LINK,
        .root_symbols =
            {
                .count = IREE_ARRAYSIZE(explicit_roots),
                .values = explicit_roots,
            },
        .include_input_exports = true,
        .unresolved_policy = LOOM_LINK_PLAN_UNRESOLVED_ALLOW,
    };
    loom_link_index_materialization_t materialization = {};
    IREE_ASSERT_OK(
        TryMaterializeWithOptions(index.get(), &options, &materialization));
    Verify(materialization.product.module);

    // This embedding supplies no source snapshots. Recorded locations remain
    // in the linked IR without allocating a snapshot table.
    EXPECT_EQ(materialization.product.sources.count, 0u);

    EXPECT_EQ(loom_link_plan_symbol_count(materialization.plan), 10u);
    EXPECT_EQ(materialization.product.module->symbols.count, 7u);
    const auto expect_selected = [&](iree_host_size_t provider,
                                     iree_string_view_t name, bool expected) {
      const loom_link_module_index_symbol_t* symbol =
          FindIndexedProviderSymbol(index.get(), provider, name);
      ASSERT_NE(symbol, nullptr);
      EXPECT_EQ(
          loom_link_plan_contains_symbol(materialization.plan, symbol->ordinal),
          expected);
    };
    expect_selected(chosen_provider, IREE_SV("api"), true);
    expect_selected(chosen_provider, IREE_SV("provided"), true);
    expect_selected(chosen_provider, IREE_SV("unused"), false);
    expect_selected(partial_provider, IREE_SV("partial"), true);
    expect_selected(partial_provider, IREE_SV("external"), true);
    EXPECT_EQ(FindIndexedProviderSymbol(index.get(), partial_provider,
                                        IREE_SV("partial_unused")),
              nullptr);

    const loom_symbol_t* entry =
        FindSymbol(materialization.product.module, IREE_SV("entry"));
    const loom_symbol_t* api =
        FindSymbol(materialization.product.module, IREE_SV("api"));
    const loom_symbol_t* private_root =
        FindSymbol(materialization.product.module, IREE_SV("private_root"));
    const loom_symbol_t* local =
        FindSymbol(materialization.product.module, IREE_SV("local"));
    const loom_symbol_t* provided =
        FindSymbol(materialization.product.module, IREE_SV("provided"));
    const loom_symbol_t* linked_partial =
        FindSymbol(materialization.product.module, IREE_SV("partial"));
    const loom_symbol_t* external =
        FindSymbol(materialization.product.module, IREE_SV("external"));
    ASSERT_NE(entry, nullptr);
    ASSERT_NE(api, nullptr);
    ASSERT_NE(private_root, nullptr);
    ASSERT_NE(local, nullptr);
    ASSERT_NE(provided, nullptr);
    ASSERT_NE(linked_partial, nullptr);
    ASSERT_NE(external, nullptr);
    ASSERT_EQ(materialization.product.target_source_definitions.count,
              materialization.product.module->symbols.count);
    const auto expect_source_definition =
        [&](iree_host_size_t provider, iree_string_view_t source_name,
            const loom_symbol_t* target_symbol) {
          const loom_link_module_index_symbol_t* source_symbol =
              FindIndexedProviderSymbol(index.get(), provider, source_name);
          ASSERT_NE(source_symbol, nullptr);
          const iree_host_size_t target_symbol_id =
              target_symbol - materialization.product.module->symbols.entries;
          ASSERT_LT(target_symbol_id,
                    materialization.product.target_source_definitions.count);
          EXPECT_EQ(materialization.product.target_source_definitions
                        .values[target_symbol_id],
                    source_symbol->ordinal);
        };
    expect_source_definition(requester_provider, IREE_SV("entry"), entry);
    expect_source_definition(chosen_provider, IREE_SV("api"), api);
    expect_source_definition(requester_provider, IREE_SV("private_root"),
                             private_root);
    expect_source_definition(requester_provider, IREE_SV("local"), local);
    expect_source_definition(chosen_provider, IREE_SV("provided"), provided);
    expect_source_definition(partial_provider, IREE_SV("partial"),
                             linked_partial);
    const iree_host_size_t external_symbol_id =
        external - materialization.product.module->symbols.entries;
    EXPECT_EQ(materialization.product.target_source_definitions
                  .values[external_symbol_id],
              LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL);
    EXPECT_TRUE(iree_all_bits_set(
        entry->flags, LOOM_SYMBOL_FLAG_PUBLIC | LOOM_SYMBOL_FLAG_RETAIN));
    EXPECT_TRUE(iree_all_bits_set(
        api->flags, LOOM_SYMBOL_FLAG_PUBLIC | LOOM_SYMBOL_FLAG_RETAIN));
    EXPECT_TRUE(iree_any_bit_set(private_root->flags, LOOM_SYMBOL_FLAG_RETAIN));
    EXPECT_FALSE(
        iree_any_bit_set(private_root->flags, LOOM_SYMBOL_FLAG_PUBLIC));
    EXPECT_FALSE(
        iree_any_bit_set(local->flags | provided->flags | linked_partial->flags,
                         LOOM_SYMBOL_FLAG_PUBLIC | LOOM_SYMBOL_FLAG_RETAIN));
    EXPECT_TRUE(loom_symbol_definition_is_declaration(external->definition));
    EXPECT_FALSE(iree_any_bit_set(
        external->flags, LOOM_SYMBOL_FLAG_PUBLIC | LOOM_SYMBOL_FLAG_RETAIN));
    EXPECT_EQ(FindSymbol(materialization.product.module, IREE_SV("unused")),
              nullptr);
    EXPECT_EQ(
        FindSymbol(materialization.product.module, IREE_SV("partial_unused")),
        nullptr);

    const loom_func_like_t entry_function =
        loom_func_like_cast(materialization.product.module, entry->defining_op);
    const loom_func_like_t api_function =
        loom_func_like_cast(materialization.product.module, api->defining_op);
    ASSERT_TRUE(loom_func_like_isa(entry_function));
    ASSERT_TRUE(loom_func_like_isa(api_function));
    EXPECT_EQ(OptionalString(materialization.product.module,
                             loom_func_like_export_symbol(entry_function)),
              "request_entry");
    EXPECT_EQ(OptionalString(materialization.product.module,
                             loom_func_like_export_symbol(api_function)),
              "request_api");

    const std::vector<LinkedSymbolShape> product_symbols =
        CaptureSymbolShapes(materialization.product.module);
    if (!reference_symbols.empty()) {
      EXPECT_EQ(product_symbols, reference_symbols);
    } else {
      reference_symbols = product_symbols;
    }

    loom_link_index_materialization_deinitialize(&materialization);
  }
}

TEST_F(LinkIndexMaterializerTest, ConfigProvidersPreserveValuesAndConstraints) {
  const auto requester_source = ConfigFixture(IREE_SV("requester.loom"));
  const auto defaults_source = ConfigFixture(IREE_SV("defaults.loom"));
  const auto equal_source = ConfigFixture(IREE_SV("equal.loom"));
  auto* requester = Parse(requester_source, IREE_SV("requester.loom"));
  auto* defaults = Parse(defaults_source, IREE_SV("defaults.loom"));
  auto* equal = Parse(equal_source, IREE_SV("equal.loom"));
  ASSERT_NE(requester, nullptr);
  ASSERT_NE(defaults, nullptr);
  ASSERT_NE(equal, nullptr);
  const auto requester_bytecode = WriteModule(requester);
  const auto defaults_bytecode = WriteModule(defaults);
  const auto equal_bytecode = WriteModule(equal);
  for (auto requester_form : {ProviderForm::kMaterialized, ProviderForm::kText,
                              ProviderForm::kBytecode}) {
    for (auto provider_form : {ProviderForm::kMaterialized, ProviderForm::kText,
                               ProviderForm::kBytecode}) {
      for (bool overlay_request : {false, true}) {
        IndexPtr library = CreateIndex();
        if (!overlay_request) {
          AddProvider(library.get(), requester_form, requester_source,
                      requester, requester_bytecode, IREE_SV("requester"),
                      LOOM_LINK_PROVIDER_ROLE_INPUT);
        }
        AddProvider(library.get(), provider_form, defaults_source, defaults,
                    defaults_bytecode, IREE_SV("defaults"),
                    LOOM_LINK_PROVIDER_ROLE_LIBRARY);
        AddProvider(library.get(), provider_form, equal_source, equal,
                    equal_bytecode, IREE_SV("equal"),
                    LOOM_LINK_PROVIDER_ROLE_LIBRARY);
        IndexPtr overlay;
        if (overlay_request) {
          loom_link_module_index_t* index = nullptr;
          IREE_ASSERT_OK(loom_link_module_index_allocate_overlay(
              library.get(), &block_pool_, iree_allocator_system(), &index));
          overlay.reset(index);
          AddProvider(overlay.get(), requester_form, requester_source,
                      requester, requester_bytecode, IREE_SV("requester"),
                      LOOM_LINK_PROVIDER_ROLE_INPUT);
        }
        const auto* index = overlay ? overlay.get() : library.get();
        auto linked = Materialize(index, IREE_SV("entry"));
        auto* module = linked.product.module;
        Verify(module);
        const auto* count = FindSymbol(module, IREE_SV("count"));
        ASSERT_NE(count, nullptr);
        ASSERT_TRUE(loom_config_def_isa(count->defining_op));
        EXPECT_EQ(loom_attr_as_i64(loom_config_def_value(count->defining_op)),
                  8);
        const auto predicates = loom_config_def_predicates(count->defining_op);
        EXPECT_EQ(predicates.count, 3);
        for (uint16_t i = 0; i < predicates.count; ++i) {
          EXPECT_EQ(predicates.predicate_list[i].args[0],
                    loom_config_def_type(count->defining_op));
        }
        EXPECT_EQ(linked.product.target_source_definitions
                      .values[count - module->symbols.entries],
                  LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL);
        for (auto name :
             {IREE_SV("enabled"), IREE_SV("scale"), IREE_SV("layout")}) {
          const auto* symbol = FindSymbol(module, name);
          ASSERT_NE(symbol, nullptr);
          EXPECT_TRUE(loom_config_def_isa(symbol->defining_op));
        }
        EXPECT_EQ(FindSymbol(module, IREE_SV("unused")), nullptr);
        loom_link_index_materialization_deinitialize(&linked);

        // Relocatable merge still ignores library-provided definitions.
        loom_link_index_materialization_t merged = {};
        IREE_ASSERT_OK(TryMerge(index, &merged));
        EXPECT_TRUE(loom_config_decl_isa(
            FindSymbol(merged.product.module, IREE_SV("count"))->defining_op));
        loom_link_index_materialization_deinitialize(&merged);
      }
    }
  }
}

TEST_F(LinkIndexMaterializerTest, ConfigReadRetainsItsLocalDefinition) {
  const auto source = ConfigFixture(IREE_SV("local_default.loom"));
  auto* reader = Parse(source, IREE_SV("local_default.loom"));
  ASSERT_NE(reader, nullptr);
  const auto bytecode = WriteModule(reader);
  for (auto name : {IREE_SV("equal.loom"), IREE_SV("conflict.loom")}) {
    const auto defaults_source = ConfigFixture(name);
    auto* defaults = Parse(defaults_source, name);
    ASSERT_NE(defaults, nullptr);
    const auto defaults_bytecode = WriteModule(defaults);
    for (auto form : {ProviderForm::kMaterialized, ProviderForm::kText,
                      ProviderForm::kBytecode}) {
      auto index = CreateIndex();
      // Register defaults first so name lookup and the reader's source
      // ordinal identify different copies of the configuration.
      AddProvider(index.get(), form, defaults_source, defaults,
                  defaults_bytecode, name, LOOM_LINK_PROVIDER_ROLE_INPUT);
      AddProvider(index.get(), form, source, reader, bytecode,
                  IREE_SV("reader"), LOOM_LINK_PROVIDER_ROLE_INPUT);
      loom_link_index_materialization_t linked = {};
      IREE_ASSERT_OK(TryMaterialize(index.get(), IREE_SV("entry"),
                                    LOOM_LINK_PLAN_LINK,
                                    LOOM_LINK_PLAN_UNRESOLVED_ERROR, &linked));
      if (iree_string_view_equal(name, IREE_SV("equal.loom"))) {
        ASSERT_NE(linked.product.module, nullptr);
        Verify(linked.product.module);
        const auto* count = FindSymbol(linked.product.module, IREE_SV("count"));
        ASSERT_NE(count, nullptr);
        ASSERT_TRUE(loom_config_def_isa(count->defining_op));
        EXPECT_EQ(loom_config_def_predicates(count->defining_op).count, 2);
        EXPECT_NE(Print(linked.product.module).find("config.get @count"),
                  std::string::npos);
      } else {
        EXPECT_EQ(linked.product.module, nullptr);
      }
      loom_link_index_materialization_deinitialize(&linked);
    }
  }
}

TEST_F(LinkIndexMaterializerTest, ConfigProvidersRejectIncompatibleContracts) {
  const auto requester_source = ConfigFixture(IREE_SV("requester.loom"));
  const auto defaults_source = ConfigFixture(IREE_SV("defaults.loom"));
  auto* requester = Parse(requester_source, IREE_SV("requester.loom"));
  auto* defaults = Parse(defaults_source, IREE_SV("defaults.loom"));
  ASSERT_NE(requester, nullptr);
  ASSERT_NE(defaults, nullptr);
  const auto requester_bytecode = WriteModule(requester);
  const auto defaults_bytecode = WriteModule(defaults);
  for (auto name : {IREE_SV("conflict.loom"), IREE_SV("invalid.loom"),
                    IREE_SV("wrong_type.loom")}) {
    const auto source = ConfigFixture(name);
    auto* provider = Parse(source, name);
    ASSERT_NE(provider, nullptr);
    const auto bytecode = WriteModule(provider);
    for (auto form : {ProviderForm::kMaterialized, ProviderForm::kText,
                      ProviderForm::kBytecode}) {
      IndexPtr index = CreateIndex();
      AddProvider(index.get(), form, requester_source, requester,
                  requester_bytecode, IREE_SV("requester"),
                  LOOM_LINK_PROVIDER_ROLE_INPUT);
      if (iree_string_view_equal(name, IREE_SV("conflict.loom"))) {
        AddProvider(index.get(), form, defaults_source, defaults,
                    defaults_bytecode, IREE_SV("defaults"),
                    LOOM_LINK_PROVIDER_ROLE_LIBRARY);
      }
      AddProvider(index.get(), form, source, provider, bytecode, name,
                  LOOM_LINK_PROVIDER_ROLE_LIBRARY);
      loom_link_index_materialization_t linked = {};
      IREE_EXPECT_OK(TryMaterialize(index.get(), IREE_SV("entry"),
                                    LOOM_LINK_PLAN_LINK,
                                    LOOM_LINK_PLAN_UNRESOLVED_ERROR, &linked));
      EXPECT_EQ(linked.product.module, nullptr);
      loom_link_index_materialization_deinitialize(&linked);
    }
  }
}

}  // namespace
}  // namespace loom
