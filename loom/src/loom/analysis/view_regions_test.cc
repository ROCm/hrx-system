// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/view_regions.h"

#include <cstdint>
#include <tuple>

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/ir/attribute.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/channel/ops.h"
#include "loom/ops/command/ops.h"
#include "loom/ops/encoding/ops.h"
#include "loom/ops/global/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/test/ops.h"
#include "loom/ops/type_registry.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/util/fact_table.h"

namespace loom {
namespace {

class ViewRegionsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &block_pool_);
    iree_arena_initialize(&block_pool_, &analysis_arena_);

    loom_context_initialize(iree_allocator_system(), &context_);
    IREE_ASSERT_OK(loom_type_registry_register_common_types(&context_));
    RegisterDialect(LOOM_DIALECT_BUFFER, loom_buffer_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_CHANNEL, loom_channel_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_COMMAND, loom_command_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_ENCODING, loom_encoding_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_GLOBAL, loom_global_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_INDEX, loom_index_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_KERNEL, loom_kernel_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_SCF, loom_scf_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_TEST, loom_test_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_VECTOR, loom_vector_dialect_vtables);
    RegisterDialect(LOOM_DIALECT_VIEW, loom_view_dialect_vtables);
    IREE_ASSERT_OK(loom_context_finalize(&context_));

    IREE_ASSERT_OK(loom_module_allocate(&context_, IREE_SV("test"),
                                        &block_pool_, NULL,
                                        iree_allocator_system(), &module_));
    BuildFunction();
  }

  void TearDown() override {
    loom_local_value_domain_release(&value_domain_);
    loom_module_free(module_);
    loom_context_deinitialize(&context_);
    iree_arena_deinitialize(&analysis_arena_);
    iree_arena_block_pool_deinitialize(&block_pool_);
  }

  using DialectVtablesFn =
      const loom_op_vtable_t* const* (*)(iree_host_size_t*);

  void RegisterDialect(uint8_t dialect_id, DialectVtablesFn vtables_fn) {
    iree_host_size_t vtable_count = 0;
    const loom_op_vtable_t* const* vtables = vtables_fn(&vtable_count);
    IREE_ASSERT_OK(loom_context_register_dialect(&context_, dialect_id, vtables,
                                                 (uint16_t)vtable_count));
  }

  void BuildFunction(iree_string_view_t name = IREE_SV("test_fn")) {
    loom_builder_t module_builder;
    loom_builder_initialize(module_, &module_->arena,
                            loom_module_block(module_), &module_builder);
    loom_string_id_t name_id = LOOM_STRING_ID_INVALID;
    IREE_ASSERT_OK(loom_builder_intern_string(&module_builder, name, &name_id));
    uint16_t symbol_id = LOOM_SYMBOL_ID_INVALID;
    IREE_ASSERT_OK(loom_module_add_symbol(module_, name_id, &symbol_id));
    loom_symbol_ref_t callee = {
        .module_id = 0,
        .symbol_id = symbol_id,
    };
    loom_op_t* func_op = nullptr;
    IREE_ASSERT_OK(loom_test_func_build(&module_builder, 0, 0, 0, callee, NULL,
                                        0, NULL, 0, NULL, 0, NULL, 0,
                                        LOOM_LOCATION_UNKNOWN, &func_op));
    function_ = loom_func_like_cast(module_, func_op);
    loom_builder_initialize(
        module_, &module_->arena,
        loom_region_entry_block(loom_func_like_body(function_)), &builder_);
  }

  loom_value_id_t DefineBufferArg() {
    loom_value_id_t buffer = LOOM_VALUE_ID_INVALID;
    IREE_CHECK_OK(loom_builder_define_block_arg(
        &builder_, loom_region_entry_block(loom_func_like_body(function_)),
        loom_type_buffer(), &buffer));
    return buffer;
  }

  loom_value_id_t DefineIndexArg() {
    loom_value_id_t index = LOOM_VALUE_ID_INVALID;
    IREE_CHECK_OK(loom_builder_define_block_arg(
        &builder_, loom_region_entry_block(loom_func_like_body(function_)),
        loom_type_scalar(LOOM_SCALAR_TYPE_INDEX), &index));
    return index;
  }

  loom_value_id_t DefineOffsetArg() {
    loom_value_id_t offset = LOOM_VALUE_ID_INVALID;
    IREE_CHECK_OK(loom_builder_define_block_arg(
        &builder_, loom_region_entry_block(loom_func_like_body(function_)),
        loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET), &offset));
    return offset;
  }

  loom_value_id_t DefineLayoutArg() {
    loom_value_id_t layout = LOOM_VALUE_ID_INVALID;
    IREE_CHECK_OK(loom_builder_define_block_arg(
        &builder_, loom_region_entry_block(loom_func_like_body(function_)),
        loom_type_encoding_with_role(LOOM_ENCODING_ROLE_ADDRESS_LAYOUT),
        &layout));
    return layout;
  }

  loom_value_id_t DefineStorageArg() {
    loom_value_id_t storage = LOOM_VALUE_ID_INVALID;
    IREE_CHECK_OK(loom_builder_define_block_arg(
        &builder_, loom_region_entry_block(loom_func_like_body(function_)),
        loom_type_encoding_with_role(LOOM_ENCODING_ROLE_PHYSICAL_STORAGE),
        &storage));
    return storage;
  }

  loom_op_t* BuildOffsetConstant(int64_t value) {
    loom_op_t* op = nullptr;
    IREE_CHECK_OK(loom_index_constant_build(
        &builder_, loom_attr_i64(value),
        loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET), LOOM_LOCATION_UNKNOWN, &op));
    return op;
  }

  loom_op_t* BuildIndexConstant(int64_t value) {
    loom_op_t* op = nullptr;
    IREE_CHECK_OK(loom_index_constant_build(
        &builder_, loom_attr_i64(value),
        loom_type_scalar(LOOM_SCALAR_TYPE_INDEX), LOOM_LOCATION_UNKNOWN, &op));
    return op;
  }

  loom_value_id_t BuildDenseLayout() {
    loom_op_t* op = nullptr;
    IREE_CHECK_OK(loom_encoding_layout_dense_build(
        &builder_,
        loom_type_encoding_with_role(LOOM_ENCODING_ROLE_ADDRESS_LAYOUT),
        LOOM_LOCATION_UNKNOWN, &op));
    return loom_encoding_layout_dense_result(op);
  }

  loom_value_id_t BuildDynamicStridedLayout(loom_value_id_t row_stride) {
    loom_op_t* op = nullptr;
    int64_t* static_strides = nullptr;
    IREE_CHECK_OK(
        iree_arena_allocate_array(&module_->arena, 2, sizeof(*static_strides),
                                  reinterpret_cast<void**>(&static_strides)));
    static_strides[0] = INT64_MIN;
    static_strides[1] = 1;
    IREE_CHECK_OK(loom_encoding_layout_strided_build(
        &builder_, &row_stride, 1, static_strides, 2,
        loom_type_encoding_with_role(LOOM_ENCODING_ROLE_ADDRESS_LAYOUT),
        LOOM_LOCATION_UNKNOWN, &op));
    return loom_encoding_layout_strided_result(op);
  }

  loom_value_id_t BuildStaticStridedLayout(const int64_t* strides,
                                           iree_host_size_t stride_count) {
    loom_op_t* op = nullptr;
    int64_t* stored_strides = nullptr;
    IREE_CHECK_OK(iree_arena_allocate_array(
        &module_->arena, stride_count, sizeof(*stored_strides),
        reinterpret_cast<void**>(&stored_strides)));
    for (iree_host_size_t i = 0; i < stride_count; ++i) {
      stored_strides[i] = strides[i];
    }
    IREE_CHECK_OK(loom_encoding_layout_strided_build(
        &builder_, NULL, 0, stored_strides, stride_count,
        loom_type_encoding_with_role(LOOM_ENCODING_ROLE_ADDRESS_LAYOUT),
        LOOM_LOCATION_UNKNOWN, &op));
    return loom_encoding_layout_strided_result(op);
  }

  loom_type_t ViewType1D(
      int64_t extent, loom_value_id_t layout,
      loom_scalar_type_t element_type = LOOM_SCALAR_TYPE_F32) {
    loom_type_t type = loom_type_shaped_1d(LOOM_TYPE_VIEW, element_type,
                                           loom_dim_pack_static(extent), 0);
    type.encoding_id = (uint16_t)layout;
    type.encoding_flags = LOOM_ENCODING_FLAG_SSA;
    return type;
  }

  loom_type_t ViewType2D(int64_t rows, int64_t columns,
                         loom_value_id_t layout) {
    loom_type_t type = loom_type_shaped_2d(LOOM_TYPE_VIEW, LOOM_SCALAR_TYPE_F32,
                                           loom_dim_pack_static(rows),
                                           loom_dim_pack_static(columns), 0);
    type.encoding_id = (uint16_t)layout;
    type.encoding_flags = LOOM_ENCODING_FLAG_SSA;
    return type;
  }

  loom_value_id_t BuildNoAliasBuffer(
      loom_value_id_t buffer, loom_value_fact_memory_space_t memory_space =
                                  LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL) {
    loom_op_t* space = nullptr;
    IREE_CHECK_OK(loom_buffer_assume_memory_space_build(
        &builder_, memory_space, buffer, loom_type_buffer(),
        LOOM_LOCATION_UNKNOWN, &space));
    const loom_value_id_t buffer_with_space =
        loom_buffer_assume_memory_space_result(space);
    const loom_type_t buffer_type = loom_type_buffer();
    loom_op_t* noalias = nullptr;
    IREE_CHECK_OK(loom_buffer_assume_noalias_build(
        &builder_, &buffer_with_space, 1, &buffer_type, 1,
        LOOM_LOCATION_UNKNOWN, &noalias));
    return loom_op_results(noalias)[0];
  }

  loom_value_id_t BuildView(
      loom_value_id_t buffer,
      loom_scalar_type_t element_type = LOOM_SCALAR_TYPE_F32) {
    const loom_value_id_t layout = BuildDenseLayout();
    const loom_value_id_t base =
        loom_index_constant_result(BuildOffsetConstant(0));
    loom_op_t* view = nullptr;
    IREE_CHECK_OK(loom_buffer_view_build(&builder_, buffer, base,
                                         ViewType1D(4, layout, element_type),
                                         LOOM_LOCATION_UNKNOWN, &view));
    return loom_buffer_view_result(view);
  }

  loom_op_t* BuildVectorLoad(
      loom_value_id_t view, loom_memory_access_flags_t flags = 0,
      loom_scalar_type_t element_type = LOOM_SCALAR_TYPE_F32) {
    const int64_t indices[] = {0};
    loom_op_t* load = nullptr;
    IREE_CHECK_OK(loom_vector_load_build(
        &builder_, 0, flags, view, nullptr, 0, indices, 1, 0, 0,
        VectorType1D(4, element_type), LOOM_LOCATION_UNKNOWN, &load));
    return load;
  }

  loom_op_t* BuildVectorStore(loom_value_id_t value, loom_value_id_t view,
                              loom_memory_access_flags_t flags = 0) {
    const int64_t indices[] = {0};
    loom_op_t* store = nullptr;
    IREE_CHECK_OK(loom_vector_store_build(&builder_, 0, flags, value, view,
                                          nullptr, 0, indices, 1, 0, 0,
                                          LOOM_LOCATION_UNKNOWN, &store));
    return store;
  }

  loom_value_id_t BuildReadOnlyView(loom_value_id_t buffer) {
    const loom_value_id_t view = BuildView(buffer);
    BuildVectorLoad(view);
    return view;
  }

  loom_value_id_t DefineScalarArg(loom_scalar_type_t element_type) {
    loom_value_id_t value = LOOM_VALUE_ID_INVALID;
    IREE_CHECK_OK(loom_builder_define_block_arg(
        &builder_, loom_region_entry_block(loom_func_like_body(function_)),
        loom_type_scalar(element_type), &value));
    return value;
  }

  bool AccessIsStable(loom_view_region_table_t* table, loom_value_id_t view,
                      loom_scalar_type_t alias_type = LOOM_SCALAR_TYPE_NONE) {
    const loom_view_region_t* region = nullptr;
    IREE_CHECK_OK(loom_view_region_table_get(table, view, &region));
    return loom_view_region_table_access_is_stable(
        table, region->root_value_id, region->alias_scope_id,
        region->restrict_access, alias_type, region->memory_space);
  }

  loom_type_t VectorType1D(
      int64_t extent, loom_scalar_type_t element_type = LOOM_SCALAR_TYPE_F32) {
    return loom_type_shaped_1d(LOOM_TYPE_VECTOR, element_type,
                               loom_dim_pack_static(extent), 0);
  }

  void ComputeFacts(loom_value_fact_table_t* out_facts) {
    IREE_ASSERT_OK(loom_value_fact_table_initialize(out_facts, &analysis_arena_,
                                                    module_->values.count));
    loom_type_registry_configure_fact_context(&out_facts->context);
    IREE_ASSERT_OK(
        loom_value_fact_table_compute(out_facts, module_, function_));
  }

  void DefineStaticStridedLayoutFacts(loom_value_fact_table_t* facts,
                                      loom_value_id_t layout_value_id,
                                      int64_t row_stride,
                                      int64_t column_stride) {
    loom_value_facts_t* strides = nullptr;
    IREE_CHECK_OK(
        iree_arena_allocate_array(&analysis_arena_, 2, sizeof(*strides),
                                  reinterpret_cast<void**>(&strides)));
    strides[0] = loom_value_facts_exact_i64(row_stride);
    strides[1] = loom_value_facts_exact_i64(column_stride);
    loom_value_fact_encoding_summary_t summary = {
        .role = LOOM_ENCODING_ROLE_ADDRESS_LAYOUT,
        .static_spec_encoding_id = 0,
        .address_layout =
            {
                .kind = LOOM_VALUE_FACT_ADDRESS_LAYOUT_STRIDED,
                .rank = 2,
                .strides = strides,
            },
    };
    loom_value_facts_t layout_facts = loom_value_facts_unknown();
    IREE_CHECK_OK(loom_value_facts_make_encoding_summary(
        &facts->context, summary, &layout_facts));
    IREE_CHECK_OK(
        loom_value_fact_table_define(facts, layout_value_id, layout_facts));
  }

  void Analyze(loom_value_fact_table_t* facts,
               loom_view_region_table_t* out_table,
               loom_view_storage_relocation_t* out_relocation = nullptr) {
    IREE_ASSERT_OK(loom_local_value_domain_acquire_for_region_tree(
        module_, loom_func_like_body(function_), &analysis_arena_,
        &value_domain_));
    loom_symbolic_expr_context_initialize(
        module_, &value_domain_, facts, &analysis_arena_, &expression_context_);
    IREE_ASSERT_OK(loom_view_region_table_initialize(
        &value_domain_, &expression_context_, out_table));
    out_table->relocation = out_relocation;
    IREE_ASSERT_OK(loom_view_region_table_analyze(out_table));
  }

  // Pool backing module and analysis arenas.
  iree_arena_block_pool_t block_pool_;
  // Arena retaining the fact and region analysis results.
  iree_arena_allocator_t analysis_arena_;
  // Context with the source dialects used by these programs.
  loom_context_t context_;
  // Owned module containing the analyzed function.
  loom_module_t* module_ = nullptr;
  // Function containing the source memory operations.
  loom_func_like_t function_;
  // Local value numbering retained through region analysis.
  loom_local_value_domain_t value_domain_ = {};
  // Symbolic expressions shared by analyzed view regions.
  loom_symbolic_expr_context_t expression_context_ = {};
  // Builder positioned in the function body.
  loom_builder_t builder_;
};

TEST_F(ViewRegionsTest, ClassifiesViewOnlyBufferRefinementChains) {
  const loom_value_id_t root = DefineBufferArg();
  const loom_type_t buffer_type = loom_type_buffer();

  loom_op_t* aligned_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_assume_alignment_build(
      &builder_, &root, 1, 64, &buffer_type, 1, LOOM_LOCATION_UNKNOWN,
      &aligned_op));
  const loom_value_id_t aligned =
      loom_buffer_assume_alignment_results(aligned_op).values[0];

  loom_op_t* noalias_op = nullptr;
  IREE_ASSERT_OK(
      loom_buffer_assume_noalias_build(&builder_, &aligned, 1, &buffer_type, 1,
                                       LOOM_LOCATION_UNKNOWN, &noalias_op));
  BuildView(loom_buffer_assume_noalias_results(noalias_op).values[0]);

  loom_value_fact_table_t facts;
  ComputeFacts(&facts);
  loom_view_region_table_t table;
  loom_view_storage_relocation_t relocation = {};
  Analyze(&facts, &table, &relocation);

  EXPECT_FALSE(loom_view_region_table_root_has_opaque_uses(&table, root));
  ASSERT_EQ(relocation.count, 1);
  EXPECT_EQ(relocation.results[0], aligned);
}

class MemorySpaceRefinementTest
    : public ViewRegionsTest,
      public ::testing::WithParamInterface<loom_value_fact_memory_space_t> {};

TEST_P(MemorySpaceRefinementTest, RetainsSourceRootAndSpace) {
  const loom_value_id_t root = DefineBufferArg();
  const loom_type_t buffer_type = loom_type_buffer();

  loom_op_t* aligned_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_assume_alignment_build(
      &builder_, &root, 1, 64, &buffer_type, 1, LOOM_LOCATION_UNKNOWN,
      &aligned_op));
  const loom_value_id_t aligned =
      loom_buffer_assume_alignment_results(aligned_op).values[0];

  loom_op_t* space_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_assume_memory_space_build(
      &builder_, GetParam(), aligned, buffer_type, LOOM_LOCATION_UNKNOWN,
      &space_op));
  const loom_value_id_t view =
      BuildView(loom_buffer_assume_memory_space_result(space_op));

  loom_value_fact_table_t facts;
  ComputeFacts(&facts);
  loom_view_region_table_t table;
  loom_view_storage_relocation_t relocation = {};
  Analyze(&facts, &table, &relocation);

  EXPECT_FALSE(loom_view_region_table_root_has_opaque_uses(&table, root));
  ASSERT_EQ(relocation.count, 2);
  EXPECT_EQ(relocation.results[0], aligned);
  EXPECT_EQ(relocation.results[1],
            loom_buffer_assume_memory_space_result(space_op));
  const loom_view_region_t* region = nullptr;
  IREE_ASSERT_OK(loom_view_region_table_get(&table, view, &region));
  EXPECT_EQ(region->root_value_id, root);
  EXPECT_EQ(region->memory_space, GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    ViewRegions, MemorySpaceRefinementTest,
    ::testing::Values(LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL,
                      LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP,
                      LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE,
                      LOOM_VALUE_FACT_MEMORY_SPACE_CONSTANT,
                      LOOM_VALUE_FACT_MEMORY_SPACE_HOST,
                      LOOM_VALUE_FACT_MEMORY_SPACE_DESCRIPTOR,
                      LOOM_VALUE_FACT_MEMORY_SPACE_GENERIC));

TEST_F(ViewRegionsTest, ClassifiesOpaqueBufferObservations) {
  const loom_value_id_t root = DefineBufferArg();
  loom_op_t* space_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_assume_memory_space_build(
      &builder_, LOOM_VALUE_FACT_MEMORY_SPACE_CONSTANT, root,
      loom_type_buffer(), LOOM_LOCATION_UNKNOWN, &space_op));
  loom_op_t* length_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_length_build(
      &builder_, loom_buffer_assume_memory_space_result(space_op),
      LOOM_LOCATION_UNKNOWN, &length_op));

  loom_value_fact_table_t facts;
  ComputeFacts(&facts);
  loom_view_region_table_t table;
  loom_view_storage_relocation_t relocation = {};
  Analyze(&facts, &table, &relocation);

  EXPECT_TRUE(loom_view_region_table_root_has_opaque_uses(&table, root));
}

TEST_F(ViewRegionsTest, AllocationAliasesHaveIndependentByteOrigins) {
  const auto whole = DefineBufferArg();
  const auto interior = DefineBufferArg();
  const auto condition = DefineScalarArg(LOOM_SCALAR_TYPE_I1);
  const auto buffer_type = loom_type_buffer();
  loom_op_t* aligned = nullptr;
  IREE_ASSERT_OK(
      loom_buffer_assume_alignment_build(&builder_, &whole, 1, 64, &buffer_type,
                                         1, LOOM_LOCATION_UNKNOWN, &aligned));
  loom_op_t* alias = nullptr;
  IREE_ASSERT_OK(loom_buffer_assume_same_root_build(
      &builder_, interior,
      loom_buffer_assume_alignment_results(aligned).values[0], buffer_type,
      LOOM_LOCATION_UNKNOWN, &alias));
  const auto type = ViewType1D(1, BuildDenseLayout());
  const auto make_view = [&](loom_value_id_t handle, int64_t offset) {
    const auto start = loom_index_constant_result(BuildOffsetConstant(offset));
    loom_op_t* view = nullptr;
    IREE_CHECK_OK(loom_buffer_view_build(&builder_, handle, start, type,
                                         LOOM_LOCATION_UNKNOWN, &view));
    return loom_buffer_view_result(view);
  };
  const auto first = make_view(loom_buffer_assume_same_root_result(alias), 0);
  const auto next = make_view(interior, 4);
  const auto other =
      make_view(loom_buffer_assume_alignment_results(aligned).values[0], 4);
  loom_op_t* select = nullptr;
  IREE_ASSERT_OK(loom_scf_select_build(&builder_, condition, first, other, type,
                                       LOOM_LOCATION_UNKNOWN, &select));

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  const auto region = [&](loom_value_id_t value) {
    const loom_view_region_t* result = nullptr;
    IREE_CHECK_OK(loom_view_region_table_get(&table, value, &result));
    return result;
  };
  const auto* window = region(first);
  EXPECT_EQ(window->root_value_id, whole);
  EXPECT_EQ(window->byte_origin_value_id, interior);
  EXPECT_EQ(window->root_minimum_alignment, 1u);
  EXPECT_EQ(region(other)->root_minimum_alignment, 64u);
  bool disjoint = false;
  IREE_ASSERT_OK(loom_view_regions_prove_no_overlap(&table, window,
                                                    region(next), &disjoint));
  EXPECT_TRUE(disjoint);  // Different elements measured from interior.
  IREE_ASSERT_OK(loom_view_regions_prove_no_overlap(&table, window,
                                                    region(other), &disjoint));
  EXPECT_FALSE(disjoint);  // interior may point at whole + 4.
  const auto* selected = region(loom_scf_select_result(select));
  EXPECT_EQ(selected->root_value_id, whole);
  EXPECT_EQ(selected->byte_origin_value_id, loom_scf_select_result(select));
  EXPECT_TRUE(loom_symbolic_expr_is_constant(&selected->begin_byte_offset));
  EXPECT_EQ(selected->begin_byte_offset.constant, 0);
}

TEST_F(ViewRegionsTest, SelectedViewRetainsUnknownRootRelativeOffset) {
  loom_value_id_t buffer = DefineBufferArg();
  loom_value_id_t condition = LOOM_VALUE_ID_INVALID;
  IREE_ASSERT_OK(loom_builder_define_block_arg(
      &builder_, loom_region_entry_block(loom_func_like_body(function_)),
      loom_type_scalar(LOOM_SCALAR_TYPE_I1), &condition));
  loom_value_id_t layout = BuildDenseLayout();
  loom_type_t view_type = ViewType1D(16, layout);
  loom_value_id_t zero = loom_index_constant_result(BuildOffsetConstant(0));
  loom_value_id_t second_offset =
      loom_index_constant_result(BuildOffsetConstant(128));
  loom_op_t* first_view = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, zero, view_type,
                                        LOOM_LOCATION_UNKNOWN, &first_view));
  loom_op_t* second_view = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, second_offset,
                                        view_type, LOOM_LOCATION_UNKNOWN,
                                        &second_view));
  loom_op_t* select = nullptr;
  IREE_ASSERT_OK(loom_scf_select_build(
      &builder_, condition, loom_buffer_view_result(first_view),
      loom_buffer_view_result(second_view), view_type, LOOM_LOCATION_UNKNOWN,
      &select));

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  const loom_view_region_t* selected_region = nullptr;
  IREE_ASSERT_OK(loom_view_region_table_get(
      &table, loom_scf_select_result(select), &selected_region));
  const loom_view_region_t* second_region = nullptr;
  IREE_ASSERT_OK(loom_view_region_table_get(
      &table, loom_buffer_view_result(second_view), &second_region));

  ASSERT_NE(selected_region, nullptr);
  EXPECT_EQ(selected_region->root_value_id, buffer);
  EXPECT_FALSE(
      loom_symbolic_expr_is_constant(&selected_region->begin_byte_offset));
  EXPECT_EQ(selected_region->begin_byte_offset.facts.range_lo, 0);
  EXPECT_EQ(selected_region->begin_byte_offset.facts.range_hi, 128);
  EXPECT_TRUE(loom_symbolic_expr_is_constant(&selected_region->byte_length));
  EXPECT_EQ(selected_region->byte_length.constant, 64);
  bool no_overlap = false;
  IREE_ASSERT_OK(loom_view_regions_prove_no_overlap(
      &table, selected_region, second_region, &no_overlap));
  EXPECT_FALSE(no_overlap);
}

TEST_F(ViewRegionsTest, ProvesDisjointReadAndWriteViewsInOneSlab) {
  loom_value_id_t buffer = DefineBufferArg();
  loom_value_id_t layout = BuildDenseLayout();
  loom_value_id_t zero = loom_index_constant_result(BuildOffsetConstant(0));
  loom_value_id_t one_hundred_twenty_eight =
      loom_index_constant_result(BuildOffsetConstant(128));

  loom_op_t* read_view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, zero,
                                        ViewType1D(16, layout),
                                        LOOM_LOCATION_UNKNOWN, &read_view_op));
  loom_op_t* write_view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(
      &builder_, buffer, one_hundred_twenty_eight, ViewType1D(16, layout),
      LOOM_LOCATION_UNKNOWN, &write_view_op));

  int64_t static_indices[] = {0};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_vector_load_build(
      &builder_, 0, /*instance_flags=*/0, loom_buffer_view_result(read_view_op),
      NULL, 0, static_indices, IREE_ARRAYSIZE(static_indices), 0, 0,
      VectorType1D(4), LOOM_LOCATION_UNKNOWN, &load_op));
  loom_op_t* store_op = nullptr;
  IREE_ASSERT_OK(loom_vector_store_build(
      &builder_, 0, /*instance_flags=*/0, loom_vector_load_result(load_op),
      loom_buffer_view_result(write_view_op), NULL, 0, static_indices,
      IREE_ARRAYSIZE(static_indices), 0, 0, LOOM_LOCATION_UNKNOWN, &store_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {0};
  Analyze(&facts, &table);

  const loom_view_region_t* read_region = nullptr;
  IREE_ASSERT_OK(loom_view_region_table_get(
      &table, loom_buffer_view_result(read_view_op), &read_region));
  const loom_view_region_t* write_region = nullptr;
  IREE_ASSERT_OK(loom_view_region_table_get(
      &table, loom_buffer_view_result(write_view_op), &write_region));

  ASSERT_NE(read_region, nullptr);
  ASSERT_NE(write_region, nullptr);
  EXPECT_EQ(read_region->root_value_id, buffer);
  EXPECT_EQ(write_region->root_value_id, buffer);
  EXPECT_TRUE(loom_symbolic_expr_is_constant(&read_region->begin_byte_offset));
  EXPECT_EQ(read_region->begin_byte_offset.constant, 0);
  EXPECT_TRUE(loom_symbolic_expr_is_constant(&read_region->byte_length));
  EXPECT_EQ(read_region->byte_length.constant, 64);
  EXPECT_TRUE(loom_symbolic_expr_is_constant(&read_region->end_byte_offset));
  EXPECT_EQ(read_region->end_byte_offset.constant, 64);
  EXPECT_TRUE(loom_symbolic_expr_is_constant(&write_region->begin_byte_offset));
  EXPECT_EQ(write_region->begin_byte_offset.constant, 128);
  EXPECT_EQ(write_region->begin_value_id, one_hundred_twenty_eight);
  loom_symbolic_expr_summary_t summary;
  EXPECT_FALSE(loom_symbolic_expr_context_try_lookup_summary(
      table.expression_context, one_hundred_twenty_eight, &summary));

  bool no_overlap = false;
  IREE_ASSERT_OK(loom_view_regions_prove_no_overlap(&table, read_region,
                                                    write_region, &no_overlap));
  EXPECT_TRUE(no_overlap);
  EXPECT_EQ(read_region->access_flags, LOOM_VIEW_ACCESS_READ);
  EXPECT_EQ(write_region->access_flags, LOOM_VIEW_ACCESS_WRITE);
  EXPECT_EQ(loom_view_region_table_root_access_flags(&table, buffer),
            LOOM_VIEW_ACCESS_READ | LOOM_VIEW_ACCESS_WRITE);
  EXPECT_FALSE(AccessIsStable(&table, loom_buffer_view_result(read_view_op)));
}

TEST_F(ViewRegionsTest, UnknownEffectsPreventStorageStability) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t view = BuildReadOnlyView(BuildNoAliasBuffer(buffer));
  loom_op_t* before = BuildVectorLoad(view);
  loom_op_t* opaque = nullptr;
  IREE_ASSERT_OK(loom_test_clause_copy_build(&builder_, buffer, buffer,
                                             LOOM_LOCATION_UNKNOWN, &opaque));
  loom_op_t* after = BuildVectorLoad(view);
  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  EXPECT_EQ(loom_view_region_table_root_access_flags(&table, buffer),
            LOOM_VIEW_ACCESS_READ);
  EXPECT_FALSE(AccessIsStable(&table, view));
  EXPECT_TRUE(loom_view_region_table_reads_entry_contents(&table, before));
  EXPECT_FALSE(loom_view_region_table_reads_entry_contents(&table, after));
}

class EntryMemoryReadTest
    : public ViewRegionsTest,
      public ::testing::WithParamInterface<loom_value_fact_memory_space_t> {};

TEST_P(EntryMemoryReadTest, LaterWritesDoNotInvalidateEarlierReads) {
  const loom_value_id_t input =
      BuildView(BuildNoAliasBuffer(DefineBufferArg()));
  const loom_value_id_t destination =
      BuildView(BuildNoAliasBuffer(DefineBufferArg(), GetParam()));
  loom_op_t* before = BuildVectorLoad(input);
  loom_op_t* volatile_read =
      BuildVectorLoad(input, LOOM_MEMORY_ACCESS_FLAG_VOLATILE);
  const int64_t indices[] = {0};
  loom_op_t* store = nullptr;
  IREE_ASSERT_OK(loom_vector_store_build(
      &builder_, 0, 0, loom_vector_load_result(before), destination, nullptr, 0,
      indices, 1, 0, 0, LOOM_LOCATION_UNKNOWN, &store));
  loom_op_t* after = BuildVectorLoad(input);

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  EXPECT_TRUE(loom_view_region_table_reads_entry_contents(&table, before));
  EXPECT_FALSE(
      loom_view_region_table_reads_entry_contents(&table, volatile_read));
  EXPECT_FALSE(loom_view_region_table_reads_entry_contents(&table, store));
  EXPECT_EQ(loom_view_region_table_reads_entry_contents(&table, after),
            GetParam() == LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE ||
                GetParam() == LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP);
}

INSTANTIATE_TEST_SUITE_P(
    ViewRegions, EntryMemoryReadTest,
    ::testing::Values(LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN,
                      LOOM_VALUE_FACT_MEMORY_SPACE_GENERIC,
                      LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL,
                      LOOM_VALUE_FACT_MEMORY_SPACE_HOST,
                      LOOM_VALUE_FACT_MEMORY_SPACE_DESCRIPTOR,
                      LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE,
                      LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP));

enum class WhileEffect {
  kReadOnly,
  kPriorStore,
  kBodyStore,
  kBodyAcquire,
  kBodyUnknown,
};

class WhileEntryReadTest : public ViewRegionsTest,
                           public ::testing::WithParamInterface<WhileEffect> {};

TEST_P(WhileEntryReadTest, ConditionObservesEffectsFromPreviousIterations) {
  const WhileEffect effect = GetParam();
  const loom_value_id_t source = DefineBufferArg();
  const loom_value_id_t input = BuildView(source);
  const loom_value_id_t output = BuildView(DefineBufferArg());
  const loom_value_id_t enter = DefineScalarArg(LOOM_SCALAR_TYPE_I1);
  const loom_value_id_t repeat = DefineScalarArg(LOOM_SCALAR_TYPE_I1);
  loom_op_t* initial = BuildVectorLoad(input);
  if (effect == WhileEffect::kPriorStore) {
    BuildVectorStore(loom_vector_load_result(initial), output);
  }

  const loom_type_t payload_type = VectorType1D(4);
  loom_op_t* loop = nullptr;
  IREE_ASSERT_OK(loom_scf_while_build(&builder_, &enter, 1, nullptr,
                                      &payload_type, 1, nullptr, 0,
                                      LOOM_LOCATION_UNKNOWN, &loop));
  loom_builder_ip_t saved =
      loom_builder_enter_region(&builder_, loop, loom_scf_while_before(loop));
  loom_op_t* read = BuildVectorLoad(input);
  const loom_value_id_t condition =
      loom_region_entry_arg_id(loom_scf_while_before(loop), 0);
  const loom_value_id_t value = loom_vector_load_result(read);
  loom_op_t* op = nullptr;
  IREE_ASSERT_OK(loom_scf_condition_build(&builder_, condition, &value, 1,
                                          LOOM_LOCATION_UNKNOWN, &op));
  loom_builder_restore(&builder_, saved);
  saved =
      loom_builder_enter_region(&builder_, loop, loom_scf_while_after(loop));
  if (effect == WhileEffect::kBodyStore) {
    BuildVectorStore(loom_region_entry_arg_id(loom_scf_while_after(loop), 0),
                     output);
  } else if (effect == WhileEffect::kBodyAcquire) {
    IREE_ASSERT_OK(loom_buffer_fence_build(&builder_, LOOM_ATOMIC_SCOPE_SYSTEM,
                                           LOOM_ATOMIC_ORDERING_ACQUIRE,
                                           LOOM_LOCATION_UNKNOWN, &op));
  } else if (effect == WhileEffect::kBodyUnknown) {
    IREE_ASSERT_OK(loom_test_clause_copy_build(&builder_, source, source,
                                               LOOM_LOCATION_UNKNOWN, &op));
  }
  IREE_ASSERT_OK(
      loom_scf_yield_build(&builder_, &repeat, 1, LOOM_LOCATION_UNKNOWN, &op));
  loom_builder_restore(&builder_, saved);
  loom_op_t* final = BuildVectorLoad(input);
  BuildVectorStore(loom_scf_while_results(loop).values[0], output);

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  EXPECT_FALSE(AccessIsStable(&table, input));
  EXPECT_TRUE(loom_view_region_table_reads_entry_contents(&table, initial));
  EXPECT_EQ(loom_view_region_table_reads_entry_contents(&table, read),
            effect == WhileEffect::kReadOnly);
  EXPECT_EQ(loom_view_region_table_reads_entry_contents(&table, final),
            effect == WhileEffect::kReadOnly);
}

INSTANTIATE_TEST_SUITE_P(ViewRegions, WhileEntryReadTest,
                         ::testing::Values(WhileEffect::kReadOnly,
                                           WhileEffect::kPriorStore,
                                           WhileEffect::kBodyStore,
                                           WhileEffect::kBodyAcquire,
                                           WhileEffect::kBodyUnknown));

TEST_F(ViewRegionsTest, RawByteLoadsRetainEntryContents) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t offset =
      loom_index_constant_result(BuildOffsetConstant(0));
  loom_op_t* before = nullptr;
  IREE_ASSERT_OK(loom_buffer_load_i8_u_build(&builder_, buffer, offset,
                                             LOOM_LOCATION_UNKNOWN, &before));
  loom_op_t* store = nullptr;
  IREE_ASSERT_OK(
      loom_buffer_store_i8_build(&builder_, loom_op_results(before)[0], buffer,
                                 offset, LOOM_LOCATION_UNKNOWN, &store));
  loom_op_t* after = nullptr;
  IREE_ASSERT_OK(loom_buffer_load_i8_u_build(&builder_, buffer, offset,
                                             LOOM_LOCATION_UNKNOWN, &after));
  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  EXPECT_TRUE(loom_view_region_table_reads_entry_contents(&table, before));
  EXPECT_FALSE(loom_view_region_table_reads_entry_contents(&table, after));
}

enum class GlobalStorageEffect {
  kRodataDefinition,
  kRodataDeclaration,
  kConstantRead,
  kVariableRead,
  kVariableWrite,
};

class GlobalStorageStabilityTest
    : public ViewRegionsTest,
      public ::testing::WithParamInterface<GlobalStorageEffect> {};

TEST_P(GlobalStorageStabilityTest, LoadsDoNotInvalidateOtherStorage) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t view = BuildReadOnlyView(BuildNoAliasBuffer(buffer));
  loom_builder_t module_builder;
  loom_builder_initialize(module_, &module_->arena, loom_module_block(module_),
                          &module_builder);
  loom_string_id_t name = LOOM_STRING_ID_INVALID;
  IREE_ASSERT_OK(loom_module_intern_string(module_, IREE_SV("data"), &name));
  loom_symbol_id_t symbol_id = LOOM_SYMBOL_ID_INVALID;
  IREE_ASSERT_OK(loom_module_add_symbol(module_, name, &symbol_id));
  const loom_symbol_ref_t symbol = {.module_id = 0, .symbol_id = symbol_id};
  const loom_type_t type = loom_type_buffer();
  loom_op_t* operation = nullptr;
  switch (GetParam()) {
    case GlobalStorageEffect::kRodataDefinition:
      IREE_ASSERT_OK(loom_global_rodata_def_build(
          &module_builder, 0, /*visibility=*/0, /*linkage=*/0, symbol, 0,
          loom_symbol_ref_array_t{},
          iree_make_const_byte_span("abcdefghijklmnop", 16),
          LOOM_LOCATION_UNKNOWN, &operation));
      break;
    case GlobalStorageEffect::kRodataDeclaration:
      IREE_ASSERT_OK(loom_global_rodata_decl_build(
          &module_builder, symbol, LOOM_LOCATION_UNKNOWN, &operation));
      break;
    case GlobalStorageEffect::kConstantRead:
      IREE_ASSERT_OK(loom_global_constant_build(
          &module_builder, 0, symbol, type, nullptr, 0, loom_attr_absent(),
          LOOM_LOCATION_UNKNOWN, &operation));
      break;
    case GlobalStorageEffect::kVariableRead:
    case GlobalStorageEffect::kVariableWrite:
      IREE_ASSERT_OK(loom_global_variable_build(
          &module_builder, 0, symbol, type, nullptr, 0, loom_attr_absent(),
          LOOM_LOCATION_UNKNOWN, &operation));
      break;
  }
  if (GetParam() == GlobalStorageEffect::kVariableWrite) {
    IREE_ASSERT_OK(loom_global_store_build(&builder_, buffer, symbol,
                                           LOOM_LOCATION_UNKNOWN, &operation));
  } else {
    IREE_ASSERT_OK(loom_global_load_build(&builder_, symbol, &type, 1,
                                          LOOM_LOCATION_UNKNOWN, &operation));
    BuildReadOnlyView(loom_global_load_result(operation).values[0]);
  }
  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  EXPECT_EQ(AccessIsStable(&table, view),
            GetParam() != GlobalStorageEffect::kVariableWrite);
}

INSTANTIATE_TEST_SUITE_P(
    ViewRegions, GlobalStorageStabilityTest,
    ::testing::Values(GlobalStorageEffect::kRodataDefinition,
                      GlobalStorageEffect::kRodataDeclaration,
                      GlobalStorageEffect::kConstantRead,
                      GlobalStorageEffect::kVariableRead,
                      GlobalStorageEffect::kVariableWrite));

enum class CallableStorageEffect {
  kRead,
  kWrite,
  kAcquire,
  kUnknown,
  kRecursive
};

using CallBuilder = decltype(&loom_test_invoke_build);

class CallableStorageStabilityTest
    : public ViewRegionsTest,
      public ::testing::WithParamInterface<
          std::tuple<CallBuilder, CallableStorageEffect>> {};

TEST_P(CallableStorageStabilityTest, RetainsReadsWithoutInventingWrites) {
  const auto [build_call, effect] = GetParam();
  const loom_func_like_t caller = function_;
  const loom_builder_t caller_builder = builder_;
  BuildFunction(IREE_SV("callee"));
  const loom_symbol_ref_t callee = loom_func_like_callee(function_);
  const loom_value_id_t argument = DefineBufferArg();
  const loom_value_id_t callee_view = BuildReadOnlyView(argument);
  loom_op_t* operation = nullptr;
  if (effect == CallableStorageEffect::kWrite) {
    const int64_t indices[] = {0};
    const loom_value_id_t loaded =
        loom_vector_load_result(builder_.ip.block->last_op);
    IREE_ASSERT_OK(loom_vector_store_build(&builder_, 0, 0, loaded, callee_view,
                                           nullptr, 0, indices, 1, 0, 0,
                                           LOOM_LOCATION_UNKNOWN, &operation));
  } else if (effect == CallableStorageEffect::kAcquire) {
    IREE_ASSERT_OK(loom_buffer_fence_build(&builder_, LOOM_ATOMIC_SCOPE_SYSTEM,
                                           LOOM_ATOMIC_ORDERING_ACQUIRE,
                                           LOOM_LOCATION_UNKNOWN, &operation));
  } else if (effect == CallableStorageEffect::kUnknown) {
    IREE_ASSERT_OK(loom_test_clause_copy_build(
        &builder_, argument, argument, LOOM_LOCATION_UNKNOWN, &operation));
  } else if (effect == CallableStorageEffect::kRecursive) {
    IREE_ASSERT_OK(build_call(&builder_, callee, &argument, 1, nullptr, 0,
                              nullptr, 0, LOOM_LOCATION_UNKNOWN, &operation));
  }
  IREE_ASSERT_OK(loom_test_yield_build(&builder_, nullptr, 0,
                                       LOOM_LOCATION_UNKNOWN, &operation));

  function_ = caller;
  builder_ = caller_builder;
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t unique = BuildNoAliasBuffer(buffer);
  const loom_value_id_t view = BuildView(unique);
  IREE_ASSERT_OK(build_call(&builder_, callee, &unique, 1, nullptr, 0, nullptr,
                            0, LOOM_LOCATION_UNKNOWN, &operation));
  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  EXPECT_EQ(AccessIsStable(&table, view),
            effect == CallableStorageEffect::kRead);
  if (effect == CallableStorageEffect::kRead) {
    EXPECT_EQ(loom_view_region_table_root_access_flags(&table, buffer),
              LOOM_VIEW_ACCESS_READ);
  }
}

INSTANTIATE_TEST_SUITE_P(
    ViewRegions, CallableStorageStabilityTest,
    ::testing::Combine(::testing::Values(loom_test_invoke_build,
                                         loom_test_low_call_build,
                                         loom_test_low_invoke_build),
                       ::testing::Values(CallableStorageEffect::kRead,
                                         CallableStorageEffect::kWrite,
                                         CallableStorageEffect::kAcquire,
                                         CallableStorageEffect::kUnknown,
                                         CallableStorageEffect::kRecursive)));

TEST_F(ViewRegionsTest, UnmodeledFencePreventsStorageStability) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t view = BuildReadOnlyView(BuildNoAliasBuffer(buffer));
  loom_op_t* fence = nullptr;
  IREE_ASSERT_OK(loom_test_memory_fence_build(
      &builder_, buffer, loom_type_buffer(), LOOM_LOCATION_UNKNOWN, &fence));
  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  EXPECT_EQ(loom_view_region_table_root_access_flags(&table, buffer),
            LOOM_VIEW_ACCESS_READ);
  EXPECT_FALSE(AccessIsStable(&table, view));
}

TEST_F(ViewRegionsTest, ChannelCapabilityAccessesRetainBackingRoot) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t external =
      BuildReadOnlyView(BuildNoAliasBuffer(DefineBufferArg()));
  const loom_value_id_t unique =
      BuildNoAliasBuffer(buffer, LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP);
  const loom_value_id_t layout = BuildDenseLayout();
  const loom_value_id_t origin =
      loom_index_constant_result(BuildOffsetConstant(0));
  loom_op_t* storage;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, unique, origin,
                                        ViewType2D(2, 4, layout),
                                        LOOM_LOCATION_UNKNOWN, &storage));
  loom_type_id_t payload;
  IREE_ASSERT_OK(loom_module_intern_type_id(
      module_,
      loom_type_shaped_1d(LOOM_TYPE_TILE, LOOM_SCALAR_TYPE_F32,
                          loom_dim_pack_static(4), 0),
      &payload));
  loom_type_t channel_type, read_type;
  IREE_ASSERT_OK(loom_channel_type_make(module_, payload, &channel_type));
  IREE_ASSERT_OK(loom_read_type_make(module_, 0, payload,
                                     (loom_read_type_mode_t)0, &read_type));
  const loom_value_id_t capacity =
      loom_index_constant_result(BuildIndexConstant(2));
  loom_op_t* binding;
  IREE_ASSERT_OK(
      loom_channel_bind_build(&builder_, LOOM_CHANNEL_BIND_DISCIPLINE_FIFO,
                              loom_buffer_view_result(storage), capacity,
                              channel_type, LOOM_LOCATION_UNKNOWN, &binding));
  loom_op_t* accept;
  IREE_ASSERT_OK(loom_channel_accept_build(
      &builder_, 0, 0, loom_channel_bind_result(binding), read_type,
      LOOM_LOCATION_UNKNOWN, &accept));
  loom_op_t* release;
  IREE_ASSERT_OK(loom_channel_release_build(&builder_,
                                            loom_channel_accept_read(accept),
                                            LOOM_LOCATION_UNKNOWN, &release));

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  EXPECT_EQ(loom_view_region_table_root_access_flags(&table, buffer),
            LOOM_VIEW_ACCESS_READ | LOOM_VIEW_ACCESS_WRITE);
  EXPECT_EQ(loom_view_region_table_root_access_flags(
                &table, loom_channel_bind_result(binding)),
            0);
  EXPECT_EQ(loom_view_region_table_root_access_flags(
                &table, loom_channel_accept_read(accept)),
            0);
  EXPECT_FALSE(AccessIsStable(&table, loom_buffer_view_result(storage)));
  // A standalone region cannot account for the other channel participant's
  // external writes. A disjoint payload allocation does not close that scope.
  EXPECT_FALSE(AccessIsStable(&table, external));
}

TEST_F(ViewRegionsTest, RawByteWriteSharesTypedViewRoot) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t unique = BuildNoAliasBuffer(buffer);
  const loom_value_id_t view = BuildReadOnlyView(unique);
  const loom_value_id_t base =
      loom_index_constant_result(BuildOffsetConstant(0));
  const loom_value_id_t byte = DefineScalarArg(LOOM_SCALAR_TYPE_I32);
  loom_op_t* store = nullptr;
  IREE_ASSERT_OK(loom_buffer_store_i8_build(&builder_, byte, unique, base,
                                            LOOM_LOCATION_UNKNOWN, &store));
  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  EXPECT_EQ(loom_view_region_table_root_access_flags(&table, buffer),
            LOOM_VIEW_ACCESS_READ | LOOM_VIEW_ACCESS_WRITE);
  EXPECT_FALSE(AccessIsStable(&table, view));
}

TEST_F(ViewRegionsTest, ReadOnlyStorageRequiresAliasOrConstantProof) {
  const loom_value_id_t unique =
      BuildReadOnlyView(BuildNoAliasBuffer(DefineBufferArg()));
  const loom_value_id_t unmarked = BuildReadOnlyView(DefineBufferArg());
  loom_op_t* constant = nullptr;
  IREE_ASSERT_OK(loom_buffer_assume_memory_space_build(
      &builder_, LOOM_VALUE_FACT_MEMORY_SPACE_CONSTANT, DefineBufferArg(),
      loom_type_buffer(), LOOM_LOCATION_UNKNOWN, &constant));
  const loom_value_id_t immutable =
      BuildReadOnlyView(loom_buffer_assume_memory_space_result(constant));
  const loom_value_id_t unread =
      BuildView(BuildNoAliasBuffer(DefineBufferArg()));

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  EXPECT_FALSE(
      iree_any_bit_set(table.flags, LOOM_VIEW_REGION_TABLE_RESTRICT_ACCESS));
  EXPECT_EQ(table.restrict_writes, nullptr);
  EXPECT_TRUE(AccessIsStable(&table, unique));
  EXPECT_FALSE(AccessIsStable(&table, unmarked));
  EXPECT_TRUE(AccessIsStable(&table, immutable));
  EXPECT_FALSE(AccessIsStable(&table, unread));
}

TEST_F(ViewRegionsTest, TypeDisjointWritesPreserveTypedEntryReads) {
  const loom_value_id_t integer =
      BuildView(DefineBufferArg(), LOOM_SCALAR_TYPE_I32);
  const loom_value_id_t floating_source = BuildView(DefineBufferArg());
  const loom_value_id_t floating_destination = BuildView(DefineBufferArg());
  const loom_op_t* floating_load =
      BuildVectorLoad(floating_source, LOOM_MEMORY_ACCESS_FLAG_TYPE_DISJOINT);
  BuildVectorStore(loom_vector_load_result(floating_load), floating_destination,
                   LOOM_MEMORY_ACCESS_FLAG_TYPE_DISJOINT);
  const loom_op_t* integer_load = BuildVectorLoad(
      integer, LOOM_MEMORY_ACCESS_FLAG_TYPE_DISJOINT, LOOM_SCALAR_TYPE_I32);

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);

  EXPECT_TRUE(
      loom_view_region_table_reads_entry_contents(&table, integer_load));
  EXPECT_TRUE(AccessIsStable(&table, integer, LOOM_SCALAR_TYPE_I32));
  EXPECT_FALSE(AccessIsStable(&table, integer, LOOM_SCALAR_TYPE_F32));
  EXPECT_FALSE(AccessIsStable(&table, integer));
}

TEST_F(ViewRegionsTest, CompatibleTypedWritesInvalidateEntryReads) {
  const loom_value_id_t input =
      BuildView(DefineBufferArg(), LOOM_SCALAR_TYPE_I32);
  const loom_value_id_t stored_source =
      BuildView(DefineBufferArg(), LOOM_SCALAR_TYPE_I32);
  const loom_value_id_t stored_destination =
      BuildView(DefineBufferArg(), LOOM_SCALAR_TYPE_I32);
  const loom_op_t* stored_load =
      BuildVectorLoad(stored_source, LOOM_MEMORY_ACCESS_FLAG_TYPE_DISJOINT,
                      LOOM_SCALAR_TYPE_I32);
  BuildVectorStore(loom_vector_load_result(stored_load), stored_destination,
                   LOOM_MEMORY_ACCESS_FLAG_TYPE_DISJOINT);
  const loom_op_t* input_load = BuildVectorLoad(
      input, LOOM_MEMORY_ACCESS_FLAG_TYPE_DISJOINT, LOOM_SCALAR_TYPE_I32);

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);

  EXPECT_FALSE(loom_view_region_table_reads_entry_contents(&table, input_load));
  EXPECT_FALSE(AccessIsStable(&table, input, LOOM_SCALAR_TYPE_I32));
}

TEST_F(ViewRegionsTest, TypeUniversalWritesInvalidateTypedEntryReads) {
  const loom_value_id_t integer =
      BuildView(DefineBufferArg(), LOOM_SCALAR_TYPE_I32);
  const loom_value_id_t floating_source = BuildView(DefineBufferArg());
  const loom_value_id_t floating_destination = BuildView(DefineBufferArg());
  const loom_op_t* floating_load = BuildVectorLoad(floating_source);
  BuildVectorStore(loom_vector_load_result(floating_load),
                   floating_destination);
  const loom_op_t* integer_load = BuildVectorLoad(
      integer, LOOM_MEMORY_ACCESS_FLAG_TYPE_DISJOINT, LOOM_SCALAR_TYPE_I32);

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);

  EXPECT_FALSE(
      loom_view_region_table_reads_entry_contents(&table, integer_load));
  EXPECT_FALSE(AccessIsStable(&table, integer, LOOM_SCALAR_TYPE_I32));
}

TEST_F(ViewRegionsTest, SchedulesPreserveTheirChildMemoryEffects) {
  const loom_value_id_t input =
      BuildView(BuildNoAliasBuffer(DefineBufferArg()));
  const loom_value_id_t samples = BuildNoAliasBuffer(DefineBufferArg());
  const loom_value_id_t observed_samples = BuildReadOnlyView(samples);
  const loom_value_id_t offset =
      loom_index_constant_result(BuildOffsetConstant(0));
  loom_op_t* sample = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(
      &builder_, samples, offset,
      loom_type_shaped_1d(LOOM_TYPE_VIEW, LOOM_SCALAR_TYPE_I64,
                          loom_dim_pack_static(1), 0),
      LOOM_LOCATION_UNKNOWN, &sample));

  auto build_schedule = [&](auto build, auto yield, bool captures_clock) {
    loom_op_t* schedule = nullptr;
    IREE_ASSERT_OK(build(&builder_, LOOM_LOCATION_UNKNOWN, &schedule));
    loom_builder_t body_builder;
    loom_builder_initialize(
        module_, &module_->arena,
        loom_region_entry_block(loom_op_regions(schedule)[0]), &body_builder);
    const int64_t indices[] = {0};
    loom_op_t* load = nullptr;
    IREE_ASSERT_OK(loom_vector_load_build(&body_builder, 0, 0, input, nullptr,
                                          0, indices, 1, 0, 0, VectorType1D(4),
                                          LOOM_LOCATION_UNKNOWN, &load));
    if (captures_clock) {
      loom_op_t* capture = nullptr;
      IREE_ASSERT_OK(loom_command_timestamp_build(
          &body_builder, loom_buffer_view_result(sample), LOOM_LOCATION_UNKNOWN,
          &capture));
    }
    loom_op_t* terminator = nullptr;
    IREE_ASSERT_OK(yield(&body_builder, LOOM_LOCATION_UNKNOWN, &terminator));
  };
  build_schedule(loom_command_serial_build, loom_command_yield_build, true);
  build_schedule(loom_command_concurrent_build, loom_command_yield_build, true);
  build_schedule(loom_kernel_launch_serial_build,
                 loom_kernel_launch_yield_build, false);
  build_schedule(loom_kernel_launch_concurrent_build,
                 loom_kernel_launch_yield_build, false);

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  EXPECT_TRUE(AccessIsStable(&table, input));
  EXPECT_FALSE(AccessIsStable(&table, observed_samples));
}

class AtomicStorageStabilityTest
    : public ViewRegionsTest,
      public ::testing::WithParamInterface<std::tuple<
          loom_atomic_ordering_t, loom_atomic_scope_t, bool, loom_op_kind_t>> {
};

TEST_P(AtomicStorageStabilityTest, AcquisitionInterferesWithSharedStorage) {
  const auto [ordering, scope, shared_stable, kind] = GetParam();
  const loom_value_id_t global =
      BuildReadOnlyView(BuildNoAliasBuffer(DefineBufferArg()));
  const loom_value_id_t workgroup = BuildReadOnlyView(BuildNoAliasBuffer(
      DefineBufferArg(), LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP));
  const loom_value_id_t private_view = BuildReadOnlyView(BuildNoAliasBuffer(
      DefineBufferArg(), LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE));
  const loom_value_id_t constant = BuildReadOnlyView(BuildNoAliasBuffer(
      DefineBufferArg(), LOOM_VALUE_FACT_MEMORY_SPACE_CONSTANT));
  // The token's memory space does not bound the acquired payload's space.
  const loom_value_id_t token =
      BuildView(BuildNoAliasBuffer(DefineBufferArg(),
                                   LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP),
                LOOM_SCALAR_TYPE_I32);
  const loom_value_id_t value = DefineScalarArg(LOOM_SCALAR_TYPE_I32);
  const int64_t indices[] = {0};
  loom_op_t* atomic = nullptr;
  if (kind == LOOM_OP_VIEW_ATOMIC_LOAD) {
    IREE_ASSERT_OK(loom_view_atomic_load_build(
        &builder_, 0, /*instance_flags=*/0, token, nullptr, 0, indices, 1,
        ordering, scope, 0, 0, loom_type_scalar(LOOM_SCALAR_TYPE_I32),
        LOOM_LOCATION_UNKNOWN, &atomic));
  } else if (kind == LOOM_OP_VIEW_ATOMIC_STORE) {
    IREE_ASSERT_OK(loom_view_atomic_store_build(
        &builder_, 0, /*instance_flags=*/0, value, token, nullptr, 0, indices,
        1, ordering, scope, 0, 0, LOOM_LOCATION_UNKNOWN, &atomic));
  } else {
    IREE_ASSERT_OK(loom_view_atomic_rmw_build(
        &builder_, 0, LOOM_ATOMIC_KIND_ADDI, /*instance_flags=*/0, value, token,
        nullptr, 0, indices, 1, ordering, scope, 0, 0,
        loom_type_scalar(LOOM_SCALAR_TYPE_I32), LOOM_LOCATION_UNKNOWN,
        &atomic));
  }

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  EXPECT_EQ(AccessIsStable(&table, global), shared_stable);
  EXPECT_EQ(AccessIsStable(&table, workgroup), shared_stable);
  EXPECT_TRUE(AccessIsStable(&table, private_view));
  EXPECT_TRUE(AccessIsStable(&table, constant));
  EXPECT_EQ(AccessIsStable(&table, token),
            kind == LOOM_OP_VIEW_ATOMIC_LOAD && shared_stable);
}

INSTANTIATE_TEST_SUITE_P(
    ViewRegions, AtomicStorageStabilityTest,
    ::testing::Values(
        std::make_tuple(LOOM_ATOMIC_ORDERING_RELAXED, LOOM_ATOMIC_SCOPE_DEVICE,
                        true, LOOM_OP_VIEW_ATOMIC_RMW),
        std::make_tuple(LOOM_ATOMIC_ORDERING_RELEASE, LOOM_ATOMIC_SCOPE_DEVICE,
                        true, LOOM_OP_VIEW_ATOMIC_RMW),
        std::make_tuple(LOOM_ATOMIC_ORDERING_ACQUIRE, LOOM_ATOMIC_SCOPE_DEVICE,
                        false, LOOM_OP_VIEW_ATOMIC_RMW),
        std::make_tuple(LOOM_ATOMIC_ORDERING_ACQ_REL, LOOM_ATOMIC_SCOPE_DEVICE,
                        false, LOOM_OP_VIEW_ATOMIC_RMW),
        std::make_tuple(LOOM_ATOMIC_ORDERING_SEQ_CST, LOOM_ATOMIC_SCOPE_DEVICE,
                        false, LOOM_OP_VIEW_ATOMIC_RMW),
        std::make_tuple(LOOM_ATOMIC_ORDERING_ACQUIRE, LOOM_ATOMIC_SCOPE_THREAD,
                        true, LOOM_OP_VIEW_ATOMIC_RMW),
        std::make_tuple(LOOM_ATOMIC_ORDERING_ACQUIRE,
                        LOOM_ATOMIC_SCOPE_SUBGROUP, false,
                        LOOM_OP_VIEW_ATOMIC_RMW),
        std::make_tuple(LOOM_ATOMIC_ORDERING_ACQUIRE,
                        LOOM_ATOMIC_SCOPE_WORKGROUP, false,
                        LOOM_OP_VIEW_ATOMIC_RMW),
        std::make_tuple(LOOM_ATOMIC_ORDERING_ACQUIRE, LOOM_ATOMIC_SCOPE_SYSTEM,
                        false, LOOM_OP_VIEW_ATOMIC_RMW),
        std::make_tuple(LOOM_ATOMIC_ORDERING_RELAXED, LOOM_ATOMIC_SCOPE_DEVICE,
                        true, LOOM_OP_VIEW_ATOMIC_LOAD),
        std::make_tuple(LOOM_ATOMIC_ORDERING_ACQUIRE, LOOM_ATOMIC_SCOPE_DEVICE,
                        false, LOOM_OP_VIEW_ATOMIC_LOAD),
        std::make_tuple(LOOM_ATOMIC_ORDERING_ACQUIRE, LOOM_ATOMIC_SCOPE_THREAD,
                        true, LOOM_OP_VIEW_ATOMIC_LOAD),
        std::make_tuple(LOOM_ATOMIC_ORDERING_RELEASE, LOOM_ATOMIC_SCOPE_DEVICE,
                        true, LOOM_OP_VIEW_ATOMIC_STORE)));

class CompareExchangeStorageStabilityTest
    : public ViewRegionsTest,
      public ::testing::WithParamInterface<
          std::tuple<loom_atomic_ordering_t, loom_atomic_ordering_t, bool>> {};

TEST_P(CompareExchangeStorageStabilityTest, AcquiringOrderingsInterfere) {
  const auto [success_ordering, failure_ordering, stable] = GetParam();
  const loom_value_id_t payload =
      BuildReadOnlyView(BuildNoAliasBuffer(DefineBufferArg()));
  const loom_value_id_t token =
      BuildView(BuildNoAliasBuffer(DefineBufferArg()), LOOM_SCALAR_TYPE_I32);
  const loom_value_id_t expected = DefineScalarArg(LOOM_SCALAR_TYPE_I32);
  const loom_value_id_t replacement = DefineScalarArg(LOOM_SCALAR_TYPE_I32);
  const int64_t indices[] = {0};
  loom_op_t* atomic = nullptr;
  IREE_ASSERT_OK(loom_view_atomic_cmpxchg_build(
      &builder_, 0, /*instance_flags=*/0, expected, replacement, token, nullptr,
      0, indices, 1, success_ordering, failure_ordering,
      LOOM_ATOMIC_SCOPE_DEVICE, 0, 0, loom_type_scalar(LOOM_SCALAR_TYPE_I32),
      LOOM_LOCATION_UNKNOWN, &atomic));

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  EXPECT_EQ(AccessIsStable(&table, payload), stable);
}

INSTANTIATE_TEST_SUITE_P(
    ViewRegions, CompareExchangeStorageStabilityTest,
    ::testing::Values(std::make_tuple(LOOM_ATOMIC_ORDERING_RELEASE,
                                      LOOM_ATOMIC_ORDERING_RELAXED, true),
                      std::make_tuple(LOOM_ATOMIC_ORDERING_ACQUIRE,
                                      LOOM_ATOMIC_ORDERING_RELAXED, false),
                      std::make_tuple(LOOM_ATOMIC_ORDERING_ACQ_REL,
                                      LOOM_ATOMIC_ORDERING_ACQUIRE, false)));

class FenceStorageStabilityTest
    : public ViewRegionsTest,
      public ::testing::WithParamInterface<std::tuple<
          loom_value_fact_memory_space_t, loom_atomic_ordering_t, bool, bool>> {
};

class ThreadFenceStorageStabilityTest
    : public ViewRegionsTest,
      public ::testing::WithParamInterface<
          std::tuple<loom_atomic_ordering_t, loom_atomic_scope_t, bool>> {};

TEST_P(ThreadFenceStorageStabilityTest, OnlyAcquisitionImportsSharedWrites) {
  const auto [ordering, scope, shared_stable] = GetParam();
  const loom_value_id_t global =
      BuildReadOnlyView(BuildNoAliasBuffer(DefineBufferArg()));
  const loom_value_id_t private_view = BuildReadOnlyView(BuildNoAliasBuffer(
      DefineBufferArg(), LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE));
  loom_op_t* before = BuildVectorLoad(global);
  loom_op_t* fence = nullptr;
  IREE_ASSERT_OK(loom_buffer_fence_build(&builder_, scope, ordering,
                                         LOOM_LOCATION_UNKNOWN, &fence));
  loom_op_t* after = BuildVectorLoad(global);
  loom_op_t* private_after = BuildVectorLoad(private_view);

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  EXPECT_EQ(AccessIsStable(&table, global), shared_stable);
  EXPECT_TRUE(AccessIsStable(&table, private_view));
  EXPECT_TRUE(loom_view_region_table_reads_entry_contents(&table, before));
  EXPECT_EQ(loom_view_region_table_reads_entry_contents(&table, after),
            shared_stable);
  EXPECT_TRUE(
      loom_view_region_table_reads_entry_contents(&table, private_after));
}

INSTANTIATE_TEST_SUITE_P(
    ViewRegions, ThreadFenceStorageStabilityTest,
    ::testing::Values(std::make_tuple(LOOM_ATOMIC_ORDERING_RELEASE,
                                      LOOM_ATOMIC_SCOPE_SYSTEM, true),
                      std::make_tuple(LOOM_ATOMIC_ORDERING_ACQUIRE,
                                      LOOM_ATOMIC_SCOPE_SYSTEM, false),
                      std::make_tuple(LOOM_ATOMIC_ORDERING_ACQUIRE,
                                      LOOM_ATOMIC_SCOPE_THREAD, true)));

TEST_P(FenceStorageStabilityTest, InterferenceRespectsOrderingAndMemorySpace) {
  const auto [memory_space, ordering, global_stable, workgroup_stable] =
      GetParam();
  const loom_value_id_t global =
      BuildReadOnlyView(BuildNoAliasBuffer(DefineBufferArg()));
  const loom_value_id_t workgroup = BuildReadOnlyView(BuildNoAliasBuffer(
      DefineBufferArg(), LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP));
  loom_op_t* fence = nullptr;
  IREE_ASSERT_OK(loom_kernel_barrier_build(
      &builder_, memory_space, LOOM_ATOMIC_SCOPE_WORKGROUP, ordering,
      LOOM_LOCATION_UNKNOWN, &fence));

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  EXPECT_EQ(AccessIsStable(&table, global), global_stable);
  EXPECT_EQ(AccessIsStable(&table, workgroup), workgroup_stable);
}

INSTANTIATE_TEST_SUITE_P(
    ViewRegions, FenceStorageStabilityTest,
    ::testing::Values(
        std::make_tuple(LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP,
                        LOOM_ATOMIC_ORDERING_ACQ_REL, true, false),
        std::make_tuple(LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL,
                        LOOM_ATOMIC_ORDERING_ACQUIRE, false, true),
        std::make_tuple(LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL,
                        LOOM_ATOMIC_ORDERING_RELEASE, true, true)));

TEST_F(ViewRegionsTest, SubviewWriteSharesStorageRoot) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t view = BuildReadOnlyView(BuildNoAliasBuffer(buffer));
  const int64_t indices[] = {0};
  loom_op_t* alias = nullptr;
  const loom_type_t alias_type = loom_module_value_type(module_, view);
  IREE_ASSERT_OK(loom_view_subview_build(&builder_, view, nullptr, 0, indices,
                                         1, &alias_type, 1,
                                         LOOM_LOCATION_UNKNOWN, &alias));
  loom_op_t* store = nullptr;
  IREE_ASSERT_OK(loom_view_store_build(
      &builder_, 0, 0, DefineScalarArg(LOOM_SCALAR_TYPE_F32),
      loom_view_subview_result(alias), nullptr, 0, indices, 1, 0, 0,
      LOOM_LOCATION_UNKNOWN, &store));

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  EXPECT_EQ(loom_view_region_table_root_access_flags(&table, buffer),
            LOOM_VIEW_ACCESS_READ | LOOM_VIEW_ACCESS_WRITE);
  EXPECT_FALSE(AccessIsStable(&table, view));
}

TEST_F(ViewRegionsTest, WriteWithoutComparableAliasPreventsStorageStability) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t view = BuildReadOnlyView(BuildNoAliasBuffer(buffer));
  loom_op_t* store = nullptr;
  IREE_ASSERT_OK(loom_buffer_store_i8_build(
      &builder_, DefineScalarArg(LOOM_SCALAR_TYPE_I32), DefineBufferArg(),
      loom_index_constant_result(BuildOffsetConstant(0)), LOOM_LOCATION_UNKNOWN,
      &store));

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  EXPECT_EQ(loom_view_region_table_root_access_flags(&table, buffer),
            LOOM_VIEW_ACCESS_READ);
  EXPECT_FALSE(AccessIsStable(&table, view));
}

TEST_F(ViewRegionsTest, PrecomputesReusedMemoryIndexExpression) {
  loom_value_id_t buffer = DefineBufferArg();
  loom_value_id_t source_index = DefineIndexArg();
  loom_value_id_t unrelated_index = DefineIndexArg();
  loom_value_id_t layout = BuildDenseLayout();
  loom_value_id_t zero = loom_index_constant_result(BuildOffsetConstant(0));
  loom_value_id_t one = loom_index_constant_result(BuildIndexConstant(1));

  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, zero,
                                        ViewType1D(4096, layout),
                                        LOOM_LOCATION_UNKNOWN, &view_op));

  loom_value_id_t deep_index = source_index;
  for (int i = 0; i < 40; ++i) {
    loom_op_t* add_op = nullptr;
    IREE_ASSERT_OK(loom_index_add_build(
        &builder_, deep_index, one, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
        LOOM_LOCATION_UNKNOWN, &add_op));
    deep_index = loom_index_add_result(add_op);
  }

  const loom_value_id_t dynamic_indices[] = {deep_index};
  const int64_t static_indices[] = {INT64_MIN};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_vector_load_build(
      &builder_, 0, /*instance_flags=*/0, loom_buffer_view_result(view_op),
      dynamic_indices, IREE_ARRAYSIZE(dynamic_indices), static_indices,
      IREE_ARRAYSIZE(static_indices), 0, 0, VectorType1D(1),
      LOOM_LOCATION_UNKNOWN, &load_op));
  loom_op_t* store_op = nullptr;
  IREE_ASSERT_OK(loom_vector_store_build(
      &builder_, 0, /*instance_flags=*/0, loom_vector_load_result(load_op),
      loom_buffer_view_result(view_op), dynamic_indices,
      IREE_ARRAYSIZE(dynamic_indices), static_indices,
      IREE_ARRAYSIZE(static_indices), 0, 0, LOOM_LOCATION_UNKNOWN, &store_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {0};
  Analyze(&facts, &table);

  loom_symbolic_expr_summary_t summary = {};
  ASSERT_TRUE(loom_symbolic_expr_context_try_lookup_summary(
      table.expression_context, deep_index, &summary));
  ASSERT_TRUE(loom_symbolic_expr_is_linear(&summary.expression));
  EXPECT_EQ(summary.expression.constant, 40);
  ASSERT_EQ(summary.expression.term_count, 1u);
  EXPECT_EQ(summary.expression.terms[0].value_id, source_index);
  loom_symbolic_expr_summary_t repeated_summary = {};
  EXPECT_TRUE(loom_symbolic_expr_context_try_lookup_summary(
      table.expression_context, deep_index, &repeated_summary));
  EXPECT_EQ(repeated_summary.expression.terms, summary.expression.terms);
  loom_symbolic_expr_summary_t unrelated_summary = {};
  EXPECT_FALSE(loom_symbolic_expr_context_try_lookup_summary(
      table.expression_context, unrelated_index, &unrelated_summary));
}

TEST_F(ViewRegionsTest, UnsolvedViewsRetainTheirExplicitOffsets) {
  const auto buffer = DefineBufferArg();
  const auto offset = DefineOffsetArg();
  const auto layout = BuildDenseLayout();
  const auto constant = loom_index_constant_result(BuildOffsetConstant(128));
  loom_op_t* fixed = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, constant,
                                        ViewType1D(4, layout),
                                        LOOM_LOCATION_UNKNOWN, &fixed));
  loom_op_t* varying = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, offset,
                                        ViewType1D(4, layout),
                                        LOOM_LOCATION_UNKNOWN, &varying));
  loom_value_fact_table_t facts;
  IREE_ASSERT_OK(loom_value_fact_table_initialize(&facts, &analysis_arena_, 0));
  loom_type_registry_configure_fact_context(&facts.context);
  IREE_ASSERT_OK(loom_value_fact_table_define(&facts, constant,
                                              loom_value_facts_exact_i64(128)));
  loom_view_region_table_t table;
  Analyze(&facts, &table);

  const loom_view_region_t* region = nullptr;
  ASSERT_TRUE(loom_view_region_table_try_lookup(
      &table, loom_buffer_view_result(fixed), &region));
  EXPECT_TRUE(loom_symbolic_expr_is_constant(&region->begin_byte_offset));
  EXPECT_EQ(region->begin_byte_offset.constant, 128);
  ASSERT_TRUE(loom_view_region_table_try_lookup(
      &table, loom_buffer_view_result(varying), &region));
  EXPECT_FALSE(loom_value_facts_is_exact(region->begin_byte_offset.facts));
  ASSERT_EQ(region->begin_byte_offset.term_count, 1u);
  EXPECT_EQ(region->begin_byte_offset.terms[0].value_id, offset);
}

TEST_F(ViewRegionsTest, ProvesCarrierSafeSymbolicOffsetCancellation) {
  loom_value_id_t buffer = DefineBufferArg();
  loom_value_id_t raw_base_offset = DefineOffsetArg();
  const loom_predicate_t base_range = {
      .kind = LOOM_PREDICATE_RANGE,
      .arg_count = 3,
      .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_CONST,
                   LOOM_PRED_ARG_CONST},
      .reserved = {},
      .args = {raw_base_offset, 0, 4096},
  };
  const loom_type_t offset_type = loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET);
  loom_op_t* assume_op = nullptr;
  IREE_ASSERT_OK(loom_index_assume_build(&builder_, &raw_base_offset, 1,
                                         &base_range, 1, &offset_type, 1,
                                         LOOM_LOCATION_UNKNOWN, &assume_op));
  const loom_value_id_t base_offset =
      loom_index_assume_results(assume_op).values[0];
  loom_value_id_t layout = BuildDenseLayout();
  loom_value_id_t sixty_four =
      loom_index_constant_result(BuildOffsetConstant(64));
  loom_op_t* second_offset_op = nullptr;
  IREE_ASSERT_OK(loom_index_add_build(&builder_, base_offset, sixty_four,
                                      loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET),
                                      LOOM_LOCATION_UNKNOWN,
                                      &second_offset_op));

  loom_op_t* first_view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, base_offset,
                                        ViewType1D(16, layout),
                                        LOOM_LOCATION_UNKNOWN, &first_view_op));
  loom_op_t* second_view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(
      &builder_, buffer, loom_index_add_result(second_offset_op),
      ViewType1D(16, layout), LOOM_LOCATION_UNKNOWN, &second_view_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {0};
  Analyze(&facts, &table);

  const loom_view_region_t* first_region = nullptr;
  IREE_ASSERT_OK(loom_view_region_table_get(
      &table, loom_buffer_view_result(first_view_op), &first_region));
  const loom_view_region_t* second_region = nullptr;
  IREE_ASSERT_OK(loom_view_region_table_get(
      &table, loom_buffer_view_result(second_view_op), &second_region));

  ASSERT_NE(first_region, nullptr);
  ASSERT_NE(second_region, nullptr);
  EXPECT_TRUE(loom_symbolic_expr_is_linear(&first_region->begin_byte_offset));
  ASSERT_EQ(first_region->begin_byte_offset.term_count, 1);
  EXPECT_EQ(first_region->begin_byte_offset.terms[0].value_id, raw_base_offset);
  EXPECT_EQ(first_region->begin_byte_offset.constant, 0);
  EXPECT_TRUE(loom_symbolic_expr_is_linear(&second_region->begin_byte_offset));
  ASSERT_EQ(second_region->begin_byte_offset.term_count, 1);
  EXPECT_EQ(second_region->begin_byte_offset.terms[0].value_id,
            raw_base_offset);
  EXPECT_EQ(second_region->begin_byte_offset.constant, 64);

  EXPECT_TRUE(loom_view_region_intervals_are_disjoint(&table, first_region,
                                                      second_region));
  EXPECT_TRUE(loom_view_region_intervals_are_disjoint(&table, second_region,
                                                      first_region));
  bool no_overlap = false;
  IREE_ASSERT_OK(loom_view_regions_prove_no_overlap(
      &table, first_region, second_region, &no_overlap));
  EXPECT_TRUE(no_overlap);
}

TEST_F(ViewRegionsTest, ProvesDisjointnessAcrossPotentialOffsetWrap) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t base_offset = DefineOffsetArg();
  const loom_value_id_t layout = BuildDenseLayout();
  const loom_value_id_t sixty_four =
      loom_index_constant_result(BuildOffsetConstant(64));
  loom_op_t* second_offset_op = nullptr;
  IREE_ASSERT_OK(loom_index_add_build(&builder_, base_offset, sixty_four,
                                      loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET),
                                      LOOM_LOCATION_UNKNOWN,
                                      &second_offset_op));
  const loom_value_id_t second_offset = loom_index_add_result(second_offset_op);

  loom_op_t* first_view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, base_offset,
                                        ViewType1D(16, layout),
                                        LOOM_LOCATION_UNKNOWN, &first_view_op));
  loom_op_t* second_view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(
      &builder_, buffer, second_offset, ViewType1D(16, layout),
      LOOM_LOCATION_UNKNOWN, &second_view_op));

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);

  const loom_view_region_t* first_region = nullptr;
  IREE_ASSERT_OK(loom_view_region_table_get(
      &table, loom_buffer_view_result(first_view_op), &first_region));
  const loom_view_region_t* second_region = nullptr;
  IREE_ASSERT_OK(loom_view_region_table_get(
      &table, loom_buffer_view_result(second_view_op), &second_region));

  ASSERT_NE(first_region, nullptr);
  ASSERT_NE(second_region, nullptr);
  ASSERT_TRUE(loom_symbolic_expr_is_linear(&second_region->begin_byte_offset));
  ASSERT_EQ(second_region->begin_byte_offset.term_count, 1);
  EXPECT_EQ(second_region->begin_byte_offset.terms[0].value_id, second_offset);
  EXPECT_EQ(second_region->begin_byte_offset.constant, 0);
  bool no_overlap = false;
  IREE_ASSERT_OK(loom_view_regions_prove_no_overlap(
      &table, first_region, second_region, &no_overlap));
  // Linear order is unavailable across the wrap boundary, but the retained
  // carrier congruence still proves that two 64-byte regions separated by 64
  // bytes cannot overlap.
  EXPECT_TRUE(loom_view_region_intervals_are_disjoint(&table, first_region,
                                                      second_region));
  EXPECT_TRUE(no_overlap);
}

TEST_F(ViewRegionsTest, KeepsOverlappingAndDifferentRootViewsConservative) {
  loom_value_id_t first_buffer = DefineBufferArg();
  loom_value_id_t second_buffer = DefineBufferArg();
  loom_value_id_t layout = BuildDenseLayout();
  loom_value_id_t zero = loom_index_constant_result(BuildOffsetConstant(0));
  loom_value_id_t thirty_two =
      loom_index_constant_result(BuildOffsetConstant(32));

  loom_op_t* first_view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, first_buffer, zero,
                                        ViewType1D(16, layout),
                                        LOOM_LOCATION_UNKNOWN, &first_view_op));
  loom_op_t* overlapping_view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(
      &builder_, first_buffer, thirty_two, ViewType1D(16, layout),
      LOOM_LOCATION_UNKNOWN, &overlapping_view_op));
  loom_op_t* other_root_view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(
      &builder_, second_buffer, zero, ViewType1D(16, layout),
      LOOM_LOCATION_UNKNOWN, &other_root_view_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {0};
  Analyze(&facts, &table);

  const loom_view_region_t* first_region = nullptr;
  IREE_ASSERT_OK(loom_view_region_table_get(
      &table, loom_buffer_view_result(first_view_op), &first_region));
  const loom_view_region_t* overlapping_region = nullptr;
  IREE_ASSERT_OK(loom_view_region_table_get(
      &table, loom_buffer_view_result(overlapping_view_op),
      &overlapping_region));
  const loom_view_region_t* other_root_region = nullptr;
  IREE_ASSERT_OK(loom_view_region_table_get(
      &table, loom_buffer_view_result(other_root_view_op), &other_root_region));

  EXPECT_FALSE(loom_view_region_intervals_are_disjoint(&table, first_region,
                                                       overlapping_region));
  EXPECT_FALSE(loom_view_region_intervals_are_disjoint(&table, first_region,
                                                       other_root_region));
  bool no_overlap = true;
  IREE_ASSERT_OK(loom_view_regions_prove_no_overlap(
      &table, first_region, overlapping_region, &no_overlap));
  EXPECT_FALSE(no_overlap);

  no_overlap = true;
  IREE_ASSERT_OK(loom_view_regions_prove_no_overlap(
      &table, first_region, other_root_region, &no_overlap));
  EXPECT_FALSE(no_overlap);
}

TEST_F(ViewRegionsTest, TypeDisjointObservationsDoNotConflict) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t floating = BuildView(buffer, LOOM_SCALAR_TYPE_F32);
  const loom_value_id_t integer = BuildView(buffer, LOOM_SCALAR_TYPE_I32);

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  const loom_view_region_t* floating_region = nullptr;
  const loom_view_region_t* integer_region = nullptr;
  IREE_ASSERT_OK(
      loom_view_region_table_get(&table, floating, &floating_region));
  IREE_ASSERT_OK(loom_view_region_table_get(&table, integer, &integer_region));

  const loom_view_region_observation_t floating_write = {
      .region = floating_region,
      .flags = LOOM_VIEW_ACCESS_WRITE,
      .alias_type = LOOM_SCALAR_TYPE_F32,
  };
  loom_view_region_observation_t integer_read = {
      .region = integer_region,
      .flags = LOOM_VIEW_ACCESS_READ,
      .alias_type = LOOM_SCALAR_TYPE_I32,
  };
  EXPECT_TRUE(loom_view_region_observations_are_nonconflicting(&floating_write,
                                                               &integer_read));
  integer_read.alias_type = LOOM_SCALAR_TYPE_F32;
  EXPECT_FALSE(loom_view_region_observations_are_nonconflicting(&floating_write,
                                                                &integer_read));
  integer_read.alias_type = LOOM_SCALAR_TYPE_NONE;
  EXPECT_FALSE(loom_view_region_observations_are_nonconflicting(&floating_write,
                                                                &integer_read));
}

TEST_F(ViewRegionsTest, AllocationFreshnessRelationships) {
  loom_value_id_t incoming = DefineBufferArg();
  loom_value_id_t other_incoming = DefineBufferArg();
  loom_value_id_t bytes = loom_index_constant_result(BuildOffsetConstant(256));
  loom_value_id_t zero = loom_index_constant_result(BuildOffsetConstant(0));
  loom_value_id_t separate_offset =
      loom_index_constant_result(BuildOffsetConstant(128));
  loom_value_id_t layout = BuildDenseLayout();
  loom_op_t* first_allocation = nullptr;
  loom_op_t* second_allocation = nullptr;
  IREE_ASSERT_OK(loom_buffer_alloca_build(
      &builder_, /*build_flags=*/0, LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP,
      LOOM_VALUE_ID_INVALID, 64, bytes, loom_type_buffer(),
      LOOM_LOCATION_UNKNOWN, &first_allocation));
  IREE_ASSERT_OK(loom_buffer_alloca_build(
      &builder_, /*build_flags=*/0, LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP,
      LOOM_VALUE_ID_INVALID, 64, bytes, loom_type_buffer(),
      LOOM_LOCATION_UNKNOWN, &second_allocation));
  const loom_value_id_t roots[] = {
      loom_buffer_alloca_result(first_allocation),
      loom_buffer_alloca_result(second_allocation),
      loom_buffer_alloca_result(first_allocation),
      incoming,
      other_incoming,
      incoming,
  };
  loom_op_t* views[IREE_ARRAYSIZE(roots)] = {};
  for (size_t i = 0; i < IREE_ARRAYSIZE(roots); ++i) {
    IREE_ASSERT_OK(loom_buffer_view_build(
        &builder_, roots[i], i == 5 ? separate_offset : zero,
        ViewType1D(16, layout), LOOM_LOCATION_UNKNOWN, &views[i]));
  }
  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  const loom_view_region_t* regions[IREE_ARRAYSIZE(roots)] = {};
  for (size_t i = 0; i < IREE_ARRAYSIZE(roots); ++i) {
    IREE_ASSERT_OK(loom_view_region_table_get(
        &table, loom_buffer_view_result(views[i]), &regions[i]));
    ASSERT_NE(regions[i], nullptr);
  }
  struct Comparison {
    // Relationship exercised by this pair.
    const char* name;
    // First region index.
    size_t left;
    // Second region index.
    size_t right;
    // Whether the storage/interval guarantees prove disjointness.
    bool expected_disjoint;
  };
  const Comparison comparisons[] = {
      {"two_fresh_allocations", 0, 1, true},
      {"two_overlapping_views_of_one_allocation", 0, 2, false},
      {"fresh_allocation_and_incoming_buffer", 0, 3, true},
      {"two_unmarked_incoming_buffers", 3, 4, false},
      {"disjoint_ranges_of_one_unmarked_buffer", 3, 5, true},
  };
  for (const auto& comparison : comparisons) {
    bool disjoint = false;
    IREE_ASSERT_OK(loom_view_regions_prove_no_overlap(
        &table, regions[comparison.left], regions[comparison.right],
        &disjoint));
    EXPECT_EQ(disjoint, comparison.expected_disjoint) << comparison.name;
  }
}

TEST_F(ViewRegionsTest, RestrictProvesAccessConflictsNotPhysicalDisjointness) {
  loom_value_id_t buffers[] = {
      DefineBufferArg(),
      DefineBufferArg(),
      DefineBufferArg(),
      DefineBufferArg(),
  };
  const loom_value_id_t layout = BuildDenseLayout();
  const loom_value_id_t zero =
      loom_index_constant_result(BuildOffsetConstant(0));
  loom_op_t* restricted_view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(
      &builder_, buffers[1], zero, ViewType1D(16, layout),
      LOOM_LOCATION_UNKNOWN, &restricted_view_op));
  loom_op_t* peer_view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffers[2], zero,
                                        ViewType1D(16, layout),
                                        LOOM_LOCATION_UNKNOWN, &peer_view_op));
  const loom_value_id_t references[] = {
      buffers[0], loom_buffer_view_result(restricted_view_op),
      loom_buffer_view_result(peer_view_op), buffers[3]};
  const loom_type_t reference_types[] = {
      loom_type_buffer(),
      loom_module_value_type(module_, references[1]),
      loom_module_value_type(module_, references[2]),
      loom_type_buffer(),
  };
  loom_op_t* begin_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_restrict_begin_build(
      &builder_, references, 2, references + 2, 2, reference_types,
      IREE_ARRAYSIZE(reference_types), LOOM_LOCATION_UNKNOWN, &begin_op));
  const loom_value_slice_t scoped =
      loom_buffer_restrict_begin_results(begin_op);
  ASSERT_EQ(scoped.count, IREE_ARRAYSIZE(references));

  loom_op_t* end_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_restrict_end_build(
      &builder_, scoped.values + 1, 1, reference_types + 1, 1,
      LOOM_LOCATION_UNKNOWN, &end_op));

  loom_op_t* scoped_buffer_view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(
      &builder_, scoped.values[0], zero, ViewType1D(16, layout),
      LOOM_LOCATION_UNKNOWN, &scoped_buffer_view_op));
  loom_op_t* peer_buffer_view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(
      &builder_, scoped.values[3], zero, ViewType1D(16, layout),
      LOOM_LOCATION_UNKNOWN, &peer_buffer_view_op));
  const loom_value_id_t views[] = {
      loom_buffer_view_result(scoped_buffer_view_op), scoped.values[1],
      scoped.values[2], loom_buffer_view_result(peer_buffer_view_op),
      loom_buffer_restrict_end_results(end_op).values[0]};

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  const loom_view_region_t* regions[IREE_ARRAYSIZE(views)] = {};
  for (size_t i = 0; i < IREE_ARRAYSIZE(regions); ++i) {
    IREE_ASSERT_OK(loom_view_region_table_get(&table, views[i], &regions[i]));
    ASSERT_NE(regions[i], nullptr);
  }

  const uint32_t domain =
      loom_value_fact_restrict_id_from_value(scoped.values[0]);
  EXPECT_EQ(regions[0]->restrict_access.domain_id, domain);
  EXPECT_EQ(regions[1]->restrict_access.domain_id, domain);
  EXPECT_EQ(regions[2]->restrict_access.domain_id, domain);
  EXPECT_EQ(regions[0]->restrict_access.scope_id,
            loom_value_fact_restrict_id_from_value(scoped.values[0]));
  EXPECT_EQ(regions[1]->restrict_access.scope_id,
            loom_value_fact_restrict_id_from_value(scoped.values[1]));
  EXPECT_EQ(regions[2]->restrict_access.scope_id, 0u);
  EXPECT_EQ(regions[4]->restrict_access.domain_id, 0u);
  EXPECT_EQ(regions[4]->restrict_access.scope_id, 0u);

  bool result = true;
  IREE_ASSERT_OK(loom_view_regions_prove_no_overlap(&table, regions[0],
                                                    regions[1], &result));
  EXPECT_FALSE(result);

  const auto prove_no_conflict = [&](const loom_view_region_t* left,
                                     loom_view_access_flags_t left_flags,
                                     const loom_view_region_t* right,
                                     loom_view_access_flags_t right_flags) {
    const loom_view_region_observation_t left_observation = {
        .region = left,
        .flags = left_flags,
    };
    const loom_view_region_observation_t right_observation = {
        .region = right,
        .flags = right_flags,
    };
    return loom_view_region_observations_prove_no_conflict(
        &table, &left_observation, &right_observation, &result);
  };

  IREE_ASSERT_OK(prove_no_conflict(regions[0], LOOM_VIEW_ACCESS_WRITE,
                                   regions[1], LOOM_VIEW_ACCESS_READ));
  EXPECT_TRUE(result);
  IREE_ASSERT_OK(prove_no_conflict(regions[0], LOOM_VIEW_ACCESS_WRITE,
                                   regions[2], LOOM_VIEW_ACCESS_READ));
  EXPECT_TRUE(result);
  IREE_ASSERT_OK(prove_no_conflict(regions[2], LOOM_VIEW_ACCESS_WRITE,
                                   regions[3], LOOM_VIEW_ACCESS_READ));
  EXPECT_FALSE(result);
  IREE_ASSERT_OK(prove_no_conflict(regions[4], LOOM_VIEW_ACCESS_WRITE,
                                   regions[1], LOOM_VIEW_ACCESS_READ));
  EXPECT_FALSE(result);
  IREE_ASSERT_OK(prove_no_conflict(regions[2], LOOM_VIEW_ACCESS_READ,
                                   regions[3], LOOM_VIEW_ACCESS_READ));
  EXPECT_TRUE(result);
}

TEST_F(ViewRegionsTest, RestrictPathsStabilizeReadsAgainstOtherPathWrites) {
  const loom_value_id_t buffers[] = {DefineBufferArg(), DefineBufferArg(),
                                     DefineBufferArg()};
  const loom_type_t types[] = {loom_type_buffer(), loom_type_buffer(),
                               loom_type_buffer()};
  loom_op_t* begin = nullptr;
  IREE_ASSERT_OK(loom_buffer_restrict_begin_build(
      &builder_, buffers, 2, buffers + 2, 1, types, IREE_ARRAYSIZE(types),
      LOOM_LOCATION_UNKNOWN, &begin));
  const loom_value_slice_t scoped = loom_buffer_restrict_begin_results(begin);
  ASSERT_EQ(scoped.count, IREE_ARRAYSIZE(buffers));

  const loom_value_id_t input = BuildView(scoped.values[0]);
  const loom_value_id_t output = BuildView(scoped.values[1]);
  const loom_value_id_t peer = BuildView(scoped.values[2]);
  const loom_value_id_t unenrolled_noalias =
      BuildReadOnlyView(BuildNoAliasBuffer(DefineBufferArg()));
  loom_op_t* input_load = BuildVectorLoad(input);
  BuildVectorLoad(peer);
  const int64_t indices[] = {0};
  loom_op_t* output_store = nullptr;
  IREE_ASSERT_OK(loom_vector_store_build(
      &builder_, 0, 0, loom_vector_load_result(input_load), output, nullptr, 0,
      indices, IREE_ARRAYSIZE(indices), 0, 0, LOOM_LOCATION_UNKNOWN,
      &output_store));
  loom_op_t* peer_store = nullptr;
  IREE_ASSERT_OK(loom_vector_store_build(
      &builder_, 0, 0, loom_vector_load_result(input_load), peer, nullptr, 0,
      indices, IREE_ARRAYSIZE(indices), 0, 0, LOOM_LOCATION_UNKNOWN,
      &peer_store));

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  EXPECT_TRUE(
      iree_any_bit_set(table.flags, LOOM_VIEW_REGION_TABLE_RESTRICT_ACCESS));
  EXPECT_NE(table.restrict_writes, nullptr);
  EXPECT_TRUE(AccessIsStable(&table, input));
  EXPECT_FALSE(AccessIsStable(&table, peer));
  EXPECT_FALSE(AccessIsStable(&table, output));
  EXPECT_FALSE(AccessIsStable(&table, unenrolled_noalias));
}

TEST_F(ViewRegionsTest, RestrictStabilityRejectsUnenrolledWrites) {
  const loom_value_id_t buffers[] = {DefineBufferArg(), DefineBufferArg()};
  const loom_type_t types[] = {loom_type_buffer(), loom_type_buffer()};
  loom_op_t* begin = nullptr;
  IREE_ASSERT_OK(loom_buffer_restrict_begin_build(
      &builder_, buffers, IREE_ARRAYSIZE(buffers), nullptr, 0, types,
      IREE_ARRAYSIZE(types), LOOM_LOCATION_UNKNOWN, &begin));
  const loom_value_slice_t scoped = loom_buffer_restrict_begin_results(begin);
  ASSERT_EQ(scoped.count, IREE_ARRAYSIZE(buffers));

  const loom_value_id_t input = BuildView(scoped.values[0]);
  const loom_value_id_t output = BuildView(scoped.values[1]);
  const loom_value_id_t external = BuildView(DefineBufferArg());
  loom_op_t* input_load = BuildVectorLoad(input);
  const int64_t indices[] = {0};
  for (loom_value_id_t destination : {output, external}) {
    loom_op_t* store = nullptr;
    IREE_ASSERT_OK(loom_vector_store_build(
        &builder_, 0, 0, loom_vector_load_result(input_load), destination,
        nullptr, 0, indices, IREE_ARRAYSIZE(indices), 0, 0,
        LOOM_LOCATION_UNKNOWN, &store));
  }

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);
  EXPECT_NE(table.restrict_writes, nullptr);
  EXPECT_FALSE(AccessIsStable(&table, input));
}

TEST_F(ViewRegionsTest, ProvesDistinctComparableRootsDisjoint) {
  loom_value_id_t first_buffer = DefineBufferArg();
  loom_value_id_t second_buffer = DefineBufferArg();
  loom_value_id_t buffers[] = {first_buffer, second_buffer};
  loom_type_t buffer_types[] = {loom_type_buffer(), loom_type_buffer()};
  loom_op_t* noalias_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_assume_noalias_build(
      &builder_, buffers, IREE_ARRAYSIZE(buffers), buffer_types,
      IREE_ARRAYSIZE(buffer_types), LOOM_LOCATION_UNKNOWN, &noalias_op));
  loom_value_slice_t noalias_buffers =
      loom_buffer_assume_noalias_results(noalias_op);
  ASSERT_EQ(noalias_buffers.count, 2);

  loom_value_id_t layout = BuildDenseLayout();
  loom_value_id_t zero = loom_index_constant_result(BuildOffsetConstant(0));
  loom_op_t* first_view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, noalias_buffers.values[0],
                                        zero, ViewType1D(16, layout),
                                        LOOM_LOCATION_UNKNOWN, &first_view_op));
  loom_op_t* second_view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(
      &builder_, noalias_buffers.values[1], zero, ViewType1D(16, layout),
      LOOM_LOCATION_UNKNOWN, &second_view_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {0};
  Analyze(&facts, &table);

  const loom_view_region_t* first_region = nullptr;
  IREE_ASSERT_OK(loom_view_region_table_get(
      &table, loom_buffer_view_result(first_view_op), &first_region));
  const loom_view_region_t* second_region = nullptr;
  IREE_ASSERT_OK(loom_view_region_table_get(
      &table, loom_buffer_view_result(second_view_op), &second_region));

  ASSERT_NE(first_region, nullptr);
  ASSERT_NE(second_region, nullptr);
  EXPECT_EQ(first_region->root_value_id, first_buffer);
  EXPECT_EQ(first_region->alias_scope_id, first_buffer);
  EXPECT_EQ(second_region->root_value_id, second_buffer);
  EXPECT_EQ(second_region->alias_scope_id, second_buffer);

  bool no_overlap = false;
  IREE_ASSERT_OK(loom_view_regions_prove_no_overlap(
      &table, first_region, second_region, &no_overlap));
  EXPECT_TRUE(no_overlap);
}

TEST_F(ViewRegionsTest, SubviewPreservesRootAndAddsLogicalOffset) {
  loom_value_id_t buffer = DefineBufferArg();
  loom_value_id_t base_offset = DefineOffsetArg();
  loom_value_id_t layout = BuildDenseLayout();

  loom_op_t* source_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, base_offset,
                                        ViewType2D(8, 16, layout),
                                        LOOM_LOCATION_UNKNOWN, &source_op));

  int64_t static_offsets[] = {2, 0};
  loom_op_t* subview_op = nullptr;
  const loom_type_t subview_type = ViewType2D(1, 16, layout);
  IREE_ASSERT_OK(loom_view_subview_build(
      &builder_, loom_buffer_view_result(source_op), NULL, 0, static_offsets,
      IREE_ARRAYSIZE(static_offsets), &subview_type, 1, LOOM_LOCATION_UNKNOWN,
      &subview_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {0};
  Analyze(&facts, &table);

  const loom_view_region_t* region = nullptr;
  IREE_ASSERT_OK(loom_view_region_table_get(
      &table, loom_view_subview_result(subview_op), &region));

  ASSERT_NE(region, nullptr);
  EXPECT_EQ(region->root_value_id, buffer);
  EXPECT_EQ(region->alias_scope_id, LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE);
  EXPECT_TRUE(loom_symbolic_expr_is_linear(&region->begin_byte_offset));
  ASSERT_EQ(region->begin_byte_offset.term_count, 1);
  EXPECT_EQ(region->begin_byte_offset.terms[0].value_id, base_offset);
  EXPECT_EQ(region->begin_byte_offset.constant, 128);
  EXPECT_TRUE(loom_symbolic_expr_is_constant(&region->byte_length));
  EXPECT_EQ(region->byte_length.constant, 64);
}

TEST_F(ViewRegionsTest, RetainsNestedOpaquePhysicalAddressProjection) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t base_offset = DefineOffsetArg();
  const loom_value_id_t row = DefineIndexArg();
  const loom_value_id_t storage = DefineStorageArg();

  loom_op_t* source_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, base_offset,
                                        ViewType2D(8, 16, storage),
                                        LOOM_LOCATION_UNKNOWN, &source_op));

  loom_value_id_t first_result_ids[2];
  IREE_ASSERT_OK(loom_builder_reserve_values(
      &builder_, IREE_ARRAYSIZE(first_result_ids), first_result_ids));
  loom_type_t first_view_type = ViewType2D(4, 4, first_result_ids[1]);
  const loom_type_t first_result_types[] = {
      first_view_type,
      loom_type_encoding_with_role(LOOM_ENCODING_ROLE_PHYSICAL_STORAGE),
  };
  const loom_value_id_t first_dynamic_offsets[] = {row};
  const int64_t first_static_offsets[] = {INT64_MIN, 2};
  loom_op_t* first_subview_op = nullptr;
  IREE_ASSERT_OK(loom_view_subview_build(
      &builder_, loom_buffer_view_result(source_op), first_dynamic_offsets,
      IREE_ARRAYSIZE(first_dynamic_offsets), first_static_offsets,
      IREE_ARRAYSIZE(first_static_offsets), first_result_types,
      IREE_ARRAYSIZE(first_result_types), LOOM_LOCATION_UNKNOWN,
      &first_subview_op));

  loom_value_id_t second_result_ids[2];
  IREE_ASSERT_OK(loom_builder_reserve_values(
      &builder_, IREE_ARRAYSIZE(second_result_ids), second_result_ids));
  loom_type_t second_view_type = ViewType2D(2, 2, second_result_ids[1]);
  const loom_type_t second_result_types[] = {
      second_view_type,
      loom_type_encoding_with_role(LOOM_ENCODING_ROLE_PHYSICAL_STORAGE),
  };
  const int64_t second_static_offsets[] = {1, 1};
  loom_op_t* second_subview_op = nullptr;
  IREE_ASSERT_OK(loom_view_subview_build(
      &builder_, loom_view_subview_result(first_subview_op), nullptr, 0,
      second_static_offsets, IREE_ARRAYSIZE(second_static_offsets),
      second_result_types, IREE_ARRAYSIZE(second_result_types),
      LOOM_LOCATION_UNKNOWN, &second_subview_op));

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {};
  Analyze(&facts, &table);

  const loom_view_region_t* region = nullptr;
  IREE_ASSERT_OK(loom_view_region_table_get(
      &table, loom_view_subview_result(second_subview_op), &region));
  ASSERT_NE(region, nullptr);
  EXPECT_FALSE(loom_symbolic_expr_is_linear(&region->projection_byte_offset));
  ASSERT_NE(region->address_projection, nullptr);
  EXPECT_TRUE(loom_symbolic_expr_is_constant(
      &region->address_projection->linear_byte_offset));
  EXPECT_EQ(region->address_projection->linear_byte_offset.constant, 0);
  ASSERT_EQ(region->address_projection->term_count, 4);

  const loom_view_address_projection_term_t* terms =
      region->address_projection->terms;
  EXPECT_EQ(terms[0].physical_encoding_value_id, storage);
  EXPECT_EQ(terms[0].axis, 0);
  EXPECT_EQ(terms[0].index_value_id, row);
  EXPECT_EQ(terms[0].coefficient, 4);
  EXPECT_EQ(terms[1].physical_encoding_value_id, storage);
  EXPECT_EQ(terms[1].axis, 1);
  EXPECT_EQ(terms[1].index_value_id, LOOM_VALUE_ID_INVALID);
  EXPECT_EQ(terms[1].coefficient, 8);
  EXPECT_EQ(terms[2].physical_encoding_value_id, storage);
  EXPECT_EQ(terms[2].axis, 0);
  EXPECT_EQ(terms[2].index_value_id, LOOM_VALUE_ID_INVALID);
  EXPECT_EQ(terms[2].coefficient, 4);
  EXPECT_EQ(terms[3].physical_encoding_value_id, storage);
  EXPECT_EQ(terms[3].axis, 1);
  EXPECT_EQ(terms[3].index_value_id, LOOM_VALUE_ID_INVALID);
  EXPECT_EQ(terms[3].coefficient, 4);
}

TEST_F(ViewRegionsTest, StridedFootprintIncludesPaddingGaps) {
  loom_value_id_t buffer = DefineBufferArg();
  int64_t strides[] = {8, 1};
  loom_value_id_t layout =
      BuildStaticStridedLayout(strides, IREE_ARRAYSIZE(strides));
  loom_value_id_t zero = loom_index_constant_result(BuildOffsetConstant(0));

  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, zero,
                                        ViewType2D(4, 4, layout),
                                        LOOM_LOCATION_UNKNOWN, &view_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {0};
  Analyze(&facts, &table);

  const loom_view_region_t* region = nullptr;
  IREE_ASSERT_OK(loom_view_region_table_get(
      &table, loom_buffer_view_result(view_op), &region));

  ASSERT_NE(region, nullptr);
  EXPECT_TRUE(loom_symbolic_expr_is_constant(&region->byte_length));
  EXPECT_EQ(region->byte_length.constant, 112);
  EXPECT_TRUE(loom_symbolic_expr_is_constant(&region->end_byte_offset));
  EXPECT_EQ(region->end_byte_offset.constant, 112);
}

TEST_F(ViewRegionsTest, DynamicStridedFootprintKeepsStrideExpression) {
  loom_value_id_t buffer = DefineBufferArg();
  loom_value_id_t row_stride = DefineIndexArg();
  loom_value_id_t layout = BuildDynamicStridedLayout(row_stride);
  loom_value_id_t zero = loom_index_constant_result(BuildOffsetConstant(0));

  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, zero,
                                        ViewType2D(4, 4, layout),
                                        LOOM_LOCATION_UNKNOWN, &view_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_view_region_table_t table = {0};
  Analyze(&facts, &table);

  const loom_view_region_t* region = nullptr;
  IREE_ASSERT_OK(loom_view_region_table_get(
      &table, loom_buffer_view_result(view_op), &region));

  ASSERT_NE(region, nullptr);
  EXPECT_TRUE(loom_symbolic_expr_is_linear(&region->byte_length));
  EXPECT_EQ(region->byte_length.constant, 16);
  ASSERT_EQ(region->byte_length.term_count, 1);
  EXPECT_EQ(region->byte_length.terms[0].coefficient, 12);
  EXPECT_EQ(region->byte_length.terms[0].value_id, row_stride);
}

TEST_F(ViewRegionsTest, SeededLayoutFactsForEncodingArgDriveFootprint) {
  loom_value_id_t buffer = DefineBufferArg();
  loom_value_id_t layout = DefineLayoutArg();
  loom_value_id_t zero = loom_index_constant_result(BuildOffsetConstant(0));

  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, zero,
                                        ViewType2D(4, 4, layout),
                                        LOOM_LOCATION_UNKNOWN, &view_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  DefineStaticStridedLayoutFacts(&facts, layout, /*row_stride=*/8,
                                 /*column_stride=*/1);
  loom_view_region_table_t table = {0};
  Analyze(&facts, &table);

  const loom_view_region_t* region = nullptr;
  IREE_ASSERT_OK(loom_view_region_table_get(
      &table, loom_buffer_view_result(view_op), &region));

  ASSERT_NE(region, nullptr);
  EXPECT_TRUE(loom_symbolic_expr_is_constant(&region->byte_length));
  EXPECT_EQ(region->byte_length.constant, 112);
}

}  // namespace
}  // namespace loom
