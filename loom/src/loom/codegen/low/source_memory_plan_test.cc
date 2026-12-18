// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/source_memory_plan_test_fixture.h"

namespace loom {
namespace {

TEST(SourceMemoryAccessPlanTest, ClassifiesRetainedRejectionBits) {
  const struct {
    loom_low_source_memory_access_rejection_flags_t bit;
    loom_low_source_memory_rejection_reason_t reason;
    iree_string_view_t key;
  } cases[] = {
      {LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_UNSUPPORTED_OP,
       LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_UNSUPPORTED_OP,
       IREE_SV("source_memory.unsupported_op")},
      {LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_DESCRIBE_FAILED,
       LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DESCRIBE_FAILED,
       IREE_SV("source_memory.describe_failed")},
      {LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_LAYOUT,
       LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_LAYOUT,
       IREE_SV("source_memory.layout")},
      {LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_ELEMENT_WIDTH,
       LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ELEMENT_WIDTH,
       IREE_SV("source_memory.element_width")},
      {LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VECTOR_RANK,
       LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VECTOR_RANK,
       IREE_SV("source_memory.vector_rank")},
      {LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VECTOR_LANE_COUNT,
       LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VECTOR_LANE_COUNT,
       IREE_SV("source_memory.vector_lane_count")},
      {LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VECTOR_AXIS_STRIDE,
       LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VECTOR_AXIS_STRIDE,
       IREE_SV("source_memory.vector_axis_stride")},
      {LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_STATIC_OFFSET,
       LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_STATIC_OFFSET,
       IREE_SV("source_memory.static_offset")},
      {LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_DYNAMIC_INDEX_COUNT,
       LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_INDEX_COUNT,
       IREE_SV("source_memory.dynamic_index_count")},
      {LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_DYNAMIC_AXIS,
       LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_AXIS,
       IREE_SV("source_memory.dynamic_axis")},
      {LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_DYNAMIC_STRIDE,
       LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_STRIDE,
       IREE_SV("source_memory.dynamic_stride")},
      {LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VIEW_SOURCE,
       LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VIEW_SOURCE,
       IREE_SV("source_memory.view_source")},
      {LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VIEW_BASE,
       LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VIEW_BASE,
       IREE_SV("source_memory.view_base")},
      {LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VIEW_BASE_OVERFLOW,
       LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VIEW_BASE_OVERFLOW,
       IREE_SV("source_memory.view_base_overflow")},
      {LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_CACHE_POLICY,
       LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_CACHE_POLICY,
       IREE_SV("source_memory.cache_policy")},
  };

  for (const auto& test_case : cases) {
    EXPECT_EQ(loom_low_source_memory_access_rejection_reason(test_case.bit),
              test_case.reason);
    EXPECT_TRUE(iree_string_view_equal(
        loom_low_source_memory_access_rejection_key(test_case.bit),
        test_case.key));
  }
  EXPECT_EQ(loom_low_source_memory_access_rejection_reason(0),
            LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_REPRESENTABILITY);
  EXPECT_EQ(loom_low_source_memory_access_rejection_reason(
                LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_LAYOUT |
                LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_CACHE_POLICY),
            LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_LAYOUT);
}

TEST(SourceMemoryAccessPlanTest, IncludesPhysicalRootByteOffset) {
  loom_low_source_memory_access_plan_t plan = {.static_byte_offset = 12};
  EXPECT_TRUE(
      loom_low_source_memory_access_plan_include_root_byte_offset(&plan, 20));
  EXPECT_EQ(plan.static_byte_offset, 32);
  EXPECT_EQ(plan.physical_root_byte_offset, 20);
  EXPECT_TRUE(
      loom_low_source_memory_access_plan_include_root_byte_offset(&plan, 8));
  EXPECT_EQ(plan.static_byte_offset - plan.physical_root_byte_offset, 12);
  EXPECT_EQ(plan.physical_root_byte_offset, 28);
}

TEST(SourceMemoryAccessPlanTest, RejectsPhysicalRootByteOffsetOverflow) {
  loom_low_source_memory_access_plan_t plan = {
      .static_byte_offset = INT64_MAX - 4,
  };
  EXPECT_FALSE(
      loom_low_source_memory_access_plan_include_root_byte_offset(&plan, 8));
  EXPECT_EQ(plan.static_byte_offset, INT64_MAX - 4);
  EXPECT_EQ(plan.physical_root_byte_offset, 0);
}

TEST_F(SourceMemoryPlanTest, DynamicViewOriginRetainsCompleteAddress) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t extent = DefineIndexArg();
  const loom_value_id_t base_offset = DefineOffsetArg();
  const loom_value_id_t layout = BuildDenseLayout();
  loom_type_t view_type = loom_type_shaped_1d(
      LOOM_TYPE_VIEW, LOOM_SCALAR_TYPE_F32, loom_dim_pack_dynamic(extent), 0);
  view_type.encoding_id = (uint16_t)layout;
  view_type.encoding_flags = LOOM_ENCODING_FLAG_SSA;

  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, base_offset,
                                        view_type, LOOM_LOCATION_UNKNOWN,
                                        &view_op));
  const auto source = loom_buffer_view_result(view_op);
  loom_op_t* assume = nullptr;
  IREE_ASSERT_OK(
      loom_view_assume_alignment_build(&builder_, &source, 1, 16, &view_type, 1,
                                       LOOM_LOCATION_UNKNOWN, &assume));
  const auto aligned = loom_view_assume_alignment_results(assume).values[0];
  const int64_t index = 2;
  loom_op_t* load = nullptr;
  IREE_ASSERT_OK(loom_view_load_build(
      &builder_, 0, 0, aligned, nullptr, 0, &index, 1, 0, 0,
      loom_type_scalar(LOOM_SCALAR_TYPE_F32), LOOM_LOCATION_UNKNOWN, &load));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  ASSERT_TRUE(BuildPlan(&facts, view_op, &plan, &diagnostic));
  EXPECT_EQ(plan.operation_kind, LOOM_LOW_SOURCE_MEMORY_OPERATION_VIEW_CARRIER);
  EXPECT_EQ(plan.view_value_id, loom_buffer_view_result(view_op));
  EXPECT_EQ(plan.root_value_id, buffer);
  EXPECT_EQ(plan.element_byte_count, 1u);
  EXPECT_EQ(plan.vector_lane_count, 1u);
  EXPECT_EQ(plan.vector_lane_byte_stride, 1);
  EXPECT_EQ(plan.static_byte_offset, 0);
  ASSERT_EQ(plan.dynamic_term_count, 1u);
  EXPECT_EQ(plan.dynamic_view_base_term_count, 1u);
  EXPECT_EQ(plan.dynamic_terms[0].index, base_offset);
  EXPECT_EQ(plan.dynamic_terms[0].byte_stride, 1);
  EXPECT_EQ(plan.dynamic_view_base_value_id, base_offset);
  EXPECT_EQ(plan.root_minimum_alignment, 1u);
  EXPECT_EQ(plan.minimum_alignment, 1u);

  ASSERT_TRUE(BuildPlan(&facts, load, &plan, &diagnostic));
  EXPECT_EQ(plan.byte_origin_value_id, buffer);
  EXPECT_EQ(plan.dynamic_view_base_value_id, base_offset);
  EXPECT_EQ(plan.static_byte_offset, 8);
  EXPECT_EQ(plan.root_minimum_alignment, 1u);
  EXPECT_EQ(plan.minimum_alignment, 8u);
}

TEST_F(SourceMemoryPlanTest, SubByteViewOriginUsesByteAddressGeometry) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t base_offset = DefineOffsetArg();
  const loom_type_t view_type = loom_type_shaped_1d(
      LOOM_TYPE_VIEW, LOOM_SCALAR_TYPE_I1, loom_dim_pack_static(129), 0);

  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, base_offset,
                                        view_type, LOOM_LOCATION_UNKNOWN,
                                        &view_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  ASSERT_TRUE(BuildPlan(&facts, view_op, &plan, &diagnostic));
  EXPECT_EQ(plan.operation_kind, LOOM_LOW_SOURCE_MEMORY_OPERATION_VIEW_CARRIER);
  EXPECT_EQ(plan.root_value_id, buffer);
  EXPECT_EQ(plan.element_byte_count, 1u);
  EXPECT_EQ(plan.vector_lane_count, 1u);
  EXPECT_EQ(plan.vector_lane_byte_stride, 1);
  ASSERT_EQ(plan.dynamic_term_count, 1u);
  EXPECT_EQ(plan.dynamic_terms[0].index, base_offset);
  EXPECT_EQ(plan.dynamic_terms[0].byte_stride, 1);
}

TEST_F(SourceMemoryPlanTest, StaticDenseLoadIncludesViewBase) {
  loom_value_id_t buffer = DefineBufferArg();
  loom_value_id_t layout = BuildDenseLayout();
  loom_value_id_t base_offset =
      loom_index_constant_result(BuildOffsetConstant(16));

  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, base_offset,
                                        ViewType1D(32, layout),
                                        LOOM_LOCATION_UNKNOWN, &view_op));
  int64_t static_indices[] = {3};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_vector_load_build(
      &builder_, 0, LOOM_MEMORY_ACCESS_FLAG_TYPE_DISJOINT,
      loom_buffer_view_result(view_op), nullptr, 0, static_indices,
      IREE_ARRAYSIZE(static_indices), 0, 0, VectorType1D(4),
      LOOM_LOCATION_UNKNOWN, &load_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  ASSERT_TRUE(BuildPlan(&facts, load_op, &plan, &diagnostic));
  EXPECT_EQ(plan.operation_kind, LOOM_LOW_SOURCE_MEMORY_OPERATION_LOAD);
  EXPECT_EQ(plan.view_value_id, loom_buffer_view_result(view_op));
  EXPECT_EQ(plan.base_view_value_id, loom_buffer_view_result(view_op));
  EXPECT_EQ(plan.root_value_id, buffer);
  EXPECT_EQ(plan.memory_space, LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN);
  EXPECT_EQ(plan.alias_type, LOOM_SCALAR_TYPE_F32);
  EXPECT_EQ(plan.address_layout,
            LOOM_LOW_SOURCE_MEMORY_ADDRESS_LAYOUT_COMPACT_ROW_MAJOR);
  EXPECT_EQ(plan.element_byte_count, 4u);
  EXPECT_EQ(plan.vector_lane_count, 4u);
  EXPECT_EQ(plan.vector_lane_byte_stride, 4);
  EXPECT_EQ(plan.vector_offset_kind, LOOM_LOW_SOURCE_MEMORY_VECTOR_OFFSET_NONE);
  EXPECT_EQ(plan.static_byte_offset, 28);
  EXPECT_EQ(plan.static_view_base_byte_offset, 16);
  EXPECT_EQ(plan.dynamic_view_base_value_id, LOOM_VALUE_ID_INVALID);
  EXPECT_EQ(plan.root_minimum_alignment, 1u);
  EXPECT_EQ(plan.minimum_alignment, 4u);
  EXPECT_EQ(plan.dynamic_term_count, 0u);
  EXPECT_EQ(plan.dynamic_view_base_term_count, 0u);
}

TEST_F(SourceMemoryPlanTest, PostIncrementRequiresTheExactNextViewAddress) {
  const auto view_type = ViewType1D(32, BuildDenseLayout());
  const auto root = DefineArg(view_type);
  const auto other_root = DefineArg(view_type);
  const auto offset = DefineIndexArg();
  const auto subview = [&](loom_value_id_t base, int64_t index) {
    loom_op_t* op = nullptr;
    const bool dynamic = index == INT64_MIN;
    IREE_EXPECT_OK(loom_view_subview_build(
        &builder_, base, dynamic ? &offset : nullptr, dynamic ? 1 : 0, &index,
        1, &view_type, 1, LOOM_LOCATION_UNKNOWN, &op));
    return loom_view_subview_result(op);
  };
  // Each load consumes four f32 values. Only the first projection starts
  // sixteen bytes beyond the loaded root.
  const loom_value_id_t next[] = {
      subview(root, 4), subview(root, -4),        subview(root, 3),
      subview(root, 5), subview(root, INT64_MIN), subview(other_root, 4),
  };
  const int64_t starts[] = {0, 1, INT64_MIN};
  loom_op_t* loads[IREE_ARRAYSIZE(starts)] = {};
  for (size_t i = 0; i < IREE_ARRAYSIZE(starts); ++i) {
    const bool dynamic = starts[i] == INT64_MIN;
    IREE_ASSERT_OK(loom_vector_load_build(
        &builder_, 0, 0, root, dynamic ? &offset : nullptr, dynamic ? 1 : 0,
        &starts[i], 1, 0, 0, VectorType1D(4), LOOM_LOCATION_UNKNOWN,
        &loads[i]));
  }

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_local_value_domain_t domain = {};
  IREE_ASSERT_OK(loom_local_value_domain_acquire_for_region(
      module_, loom_func_like_body(function_), &analysis_arena_, &domain));
  loom_symbolic_expr_context_t expressions = {};
  loom_symbolic_expr_context_initialize(module_, &domain, &facts,
                                        &analysis_arena_, &expressions);
  loom_view_region_table_t views = {};
  IREE_ASSERT_OK(
      loom_view_region_table_initialize(&domain, &expressions, &views));
  IREE_ASSERT_OK(loom_view_region_table_analyze(&views));
  for (size_t i = 0; i < IREE_ARRAYSIZE(loads); ++i) {
    loom_low_source_memory_access_plan_t plan = {};
    loom_low_source_memory_access_diagnostic_t diagnostic = {};
    ASSERT_TRUE(loom_low_source_memory_access_plan_build(
        &views, loads[i], nullptr, &plan, &diagnostic));
    for (size_t j = 0; j < IREE_ARRAYSIZE(next); ++j) {
      EXPECT_EQ(loom_low_source_memory_access_advances_root_to_view(
                    &plan, &views, next[j]),
                i == 0 && j == 0)
          << "load " << i << ", projection " << j;
    }
  }
  loom_local_value_domain_release(&domain);
}

TEST_F(SourceMemoryPlanTest, MaterializedCarrierKeepsStorageProvenance) {
  const auto root = DefineBufferArg();
  const auto view_type = loom_type_shaped_1d(
      LOOM_TYPE_VIEW, LOOM_SCALAR_TYPE_F32, loom_dim_pack_static(32), 0);
  const auto carrier = DefineArg(view_type);
  const int64_t indices[] = {0, 4, 16};
  const uint32_t alignments[] = {64, 16, 64};
  loom_op_t* loads[IREE_ARRAYSIZE(indices)] = {};
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(indices); ++i) {
    IREE_ASSERT_OK(loom_vector_load_build(&builder_, 0, 0, carrier, nullptr, 0,
                                          &indices[i], 1, 0, 0, VectorType1D(4),
                                          LOOM_LOCATION_UNKNOWN, &loads[i]));
  }
  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  auto root_facts = loom_value_fact_table_lookup(&facts, root);
  loom_value_facts_mark_uniform_at_scope(
      &root_facts, LOOM_VALUE_FACT_UNIFORM_SCOPE_WORKGROUP);
  IREE_ASSERT_OK(loom_value_fact_table_define(&facts, root, root_facts));

  // A loop's pointer is materialized even when its varying displacement from
  // the original storage has only range/divisibility facts, not an SSA offset.
  const loom_value_fact_view_reference_t reference = {
      .base_byte_offset = loom_value_facts_make(0, 8192, 64),
      .footprint_byte_length = loom_value_facts_exact_i64(128),
      .address_alignment_log2 = 6,
      .root_minimum_alignment_log2 = 6,
      .root_value_id = root,
      .byte_origin_value_id = root,
      .buffer_value_id = LOOM_VALUE_ID_INVALID,
      .alias_scope_id = 7,
      .restrict_access =
          {
              .domain_id = loom_value_fact_restrict_id_from_value(root),
              .scope_id = loom_value_fact_restrict_id_from_value(carrier),
          },
      .static_element_byte_count = 4,
      .memory_space = LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL,
  };
  auto carrier_facts = loom_value_facts_unknown();
  IREE_ASSERT_OK(loom_value_facts_make_view_reference(&facts.context, reference,
                                                      &carrier_facts));
  loom_value_facts_mark_uniform_at_scope(
      &carrier_facts, LOOM_VALUE_FACT_UNIFORM_SCOPE_SUBGROUP);
  IREE_ASSERT_OK(loom_value_fact_table_define(&facts, carrier, carrier_facts));

  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(indices); ++i) {
    SCOPED_TRACE(indices[i]);
    loom_low_source_memory_access_plan_t plan = {};
    loom_low_source_memory_access_diagnostic_t diagnostic = {};
    ASSERT_TRUE(BuildPlan(&facts, loads[i], &plan, &diagnostic));
    ASSERT_NE(plan.materialized_base_region, nullptr);
    EXPECT_EQ(plan.root_value_id, root);
    EXPECT_EQ(plan.alias_scope_id, reference.alias_scope_id);
    EXPECT_EQ(plan.restrict_access.domain_id,
              reference.restrict_access.domain_id);
    EXPECT_EQ(plan.restrict_access.scope_id,
              reference.restrict_access.scope_id);
    EXPECT_EQ(loom_low_source_memory_access_address_value_id(&plan), carrier);
    EXPECT_EQ(plan.static_byte_offset, indices[i] * 4);
    EXPECT_EQ(plan.dynamic_term_count, 0);
    EXPECT_EQ(plan.minimum_alignment, alignments[i]);
    EXPECT_EQ(plan.root_uniform_scope, LOOM_VALUE_FACT_UNIFORM_SCOPE_WORKGROUP);
    EXPECT_EQ(loom_low_source_memory_access_uniform_scope(&plan),
              LOOM_VALUE_FACT_UNIFORM_SCOPE_SUBGROUP);

    // The pointer already contains allocation placement. Adding that placement
    // again would shift every access, while claiming precise alias intervals
    // would confuse the carrier's displacement with storage-relative bytes.
    ASSERT_TRUE(loom_low_source_memory_access_plan_include_root_byte_offset(
        &plan, 256));
    EXPECT_EQ(plan.static_byte_offset, indices[i] * 4);
    EXPECT_EQ(plan.physical_root_byte_offset, 0);
    loom_low_byte_interval_t interval = {};
    loom_low_memory_access_summary_t summary = {};
    loom_low_source_memory_access_plan_make_summary(&plan, &interval, &summary);
    EXPECT_EQ(summary.memory_space, LOOM_LOW_MEMORY_SPACE_GLOBAL);
    EXPECT_EQ(summary.alias_root_id, reference.alias_scope_id);
    EXPECT_EQ(summary.precision_flags,
              LOOM_LOW_MEMORY_ACCESS_PRECISION_SPACE |
                  LOOM_LOW_MEMORY_ACCESS_PRECISION_ROOT);
    EXPECT_EQ(summary.byte_interval, nullptr);
  }
}

TEST_F(SourceMemoryPlanTest, ReducedAlignmentAppliesOnlyToTypedAccess) {
  const auto buffer = DefineBufferArg();
  const auto base_offset = DefineOffsetArg();
  for (uint8_t alignment : {1, 2, 4}) {
    const auto view_type = loom_type_view_with_alignment(
        loom_type_shaped_1d(LOOM_TYPE_VIEW, LOOM_SCALAR_TYPE_F32,
                            loom_dim_pack_static(8), 0),
        alignment);
    loom_op_t* view_op = nullptr;
    IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, base_offset,
                                          view_type, LOOM_LOCATION_UNKNOWN,
                                          &view_op));
    const int64_t indices[] = {0};
    loom_op_t* load_op = nullptr;
    IREE_ASSERT_OK(loom_vector_load_build(
        &builder_, 0, 0, loom_buffer_view_result(view_op), nullptr, 0, indices,
        1, 0, 0, VectorType1D(4), LOOM_LOCATION_UNKNOWN, &load_op));
    loom_op_t* prefetch_op = nullptr;
    IREE_ASSERT_OK(loom_view_prefetch_build(
        &builder_, loom_buffer_view_result(view_op), nullptr, 0, indices, 1,
        LOOM_VIEW_PREFETCH_INTENT_READ, LOOM_VIEW_PREFETCH_LOCALITY_L2,
        LOOM_LOCATION_UNKNOWN, &prefetch_op));
    loom_value_fact_table_t facts = {0};
    ComputeFacts(&facts);
    loom_low_source_memory_access_plan_t plan = {};
    loom_low_source_memory_access_diagnostic_t diagnostic = {};
    ASSERT_TRUE(BuildPlan(&facts, view_op, &plan, &diagnostic));
    EXPECT_EQ(plan.minimum_alignment, 1u);
    EXPECT_EQ(plan.root_minimum_alignment, 1u);
    ASSERT_TRUE(BuildPlan(&facts, prefetch_op, &plan, &diagnostic));
    EXPECT_EQ(plan.minimum_alignment, 1u);
    EXPECT_EQ(plan.root_minimum_alignment, 1u);
    ASSERT_TRUE(BuildPlan(&facts, load_op, &plan, &diagnostic));
    EXPECT_EQ(plan.minimum_alignment, alignment);
    EXPECT_EQ(plan.root_minimum_alignment, 1u);
    EXPECT_EQ(plan.vector_lane_count, 4u);
  }
}

TEST_F(SourceMemoryPlanTest, PackedSubviewRetainsStrongerAddressAlignment) {
  const auto root = DefineBufferArg();
  const auto buffer = BuildAligned(root, 64);
  const auto base = loom_index_constant_result(BuildOffsetConstant(0));
  for (uint8_t alignment : {1, 2, 4}) {
    SCOPED_TRACE(alignment);
    const auto source_type = loom_type_view_with_alignment(
        loom_type_shaped_1d(LOOM_TYPE_VIEW, LOOM_SCALAR_TYPE_F32,
                            loom_dim_pack_static(32), 0),
        alignment);
    const auto subview_type = loom_type_view_with_alignment(
        loom_type_shaped_1d(LOOM_TYPE_VIEW, LOOM_SCALAR_TYPE_F32,
                            loom_dim_pack_static(16), 0),
        alignment);
    loom_op_t* source = nullptr;
    IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, base, source_type,
                                          LOOM_LOCATION_UNKNOWN, &source));
    const int64_t subview_offset = 1;
    loom_op_t* subview = nullptr;
    IREE_ASSERT_OK(loom_view_subview_build(
        &builder_, loom_buffer_view_result(source), nullptr, 0, &subview_offset,
        1, &subview_type, 1, LOOM_LOCATION_UNKNOWN, &subview));
    const int64_t indices[] = {0, 3, 15};
    const uint32_t expected_alignments[] = {4, 16, 64};
    loom_op_t* loads[IREE_ARRAYSIZE(indices)] = {};
    for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(indices); ++i) {
      IREE_ASSERT_OK(loom_view_load_build(
          &builder_, 0, 0, loom_view_subview_result(subview), nullptr, 0,
          &indices[i], 1, 0, 0, loom_type_scalar(LOOM_SCALAR_TYPE_F32),
          LOOM_LOCATION_UNKNOWN, &loads[i]));
    }
    loom_value_fact_table_t facts = {};
    ComputeFacts(&facts);
    loom_low_source_memory_access_plan_t plan = {};
    loom_low_source_memory_access_diagnostic_t diagnostic = {};
    ASSERT_TRUE(BuildPlan(&facts, subview, &plan, &diagnostic));
    EXPECT_EQ(plan.root_minimum_alignment, 64u);
    EXPECT_EQ(plan.minimum_alignment, 4u);
    ASSERT_TRUE(BuildViewPlan(&facts, loom_view_subview_result(subview), &plan,
                              &diagnostic));
    EXPECT_EQ(plan.minimum_alignment, 4u);
    for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(indices); ++i) {
      SCOPED_TRACE(indices[i]);
      ASSERT_TRUE(BuildPlan(&facts, loads[i], &plan, &diagnostic));
      EXPECT_EQ(plan.root_value_id, root);
      EXPECT_EQ(plan.root_minimum_alignment, 64u);
      EXPECT_EQ(plan.static_byte_offset, (1 + indices[i]) * 4);
      EXPECT_EQ(plan.minimum_alignment, expected_alignments[i]);
    }
  }
}

TEST_F(SourceMemoryPlanTest, PhysicalByteLoadUsesBufferReferenceAndOffset) {
  const loom_value_id_t root_buffer = DefineBufferArg();
  const loom_value_id_t buffer = BuildAligned(root_buffer, 16);
  const loom_value_id_t byte_offset =
      loom_index_constant_result(BuildOffsetConstant(12));
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_load_i8_u_build(&builder_, buffer, byte_offset,
                                             LOOM_LOCATION_UNKNOWN, &load_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  ASSERT_TRUE(BuildPlan(&facts, load_op, &plan, &diagnostic));
  EXPECT_EQ(plan.operation_kind, LOOM_LOW_SOURCE_MEMORY_OPERATION_LOAD);
  EXPECT_EQ(plan.view_value_id, buffer);
  EXPECT_EQ(plan.base_view_value_id, buffer);
  EXPECT_EQ(plan.root_value_id, root_buffer);
  EXPECT_EQ(plan.address_layout,
            LOOM_LOW_SOURCE_MEMORY_ADDRESS_LAYOUT_COMPACT_ROW_MAJOR);
  EXPECT_EQ(plan.element_byte_count, 1u);
  EXPECT_EQ(plan.vector_lane_count, 1u);
  EXPECT_EQ(plan.vector_lane_byte_stride, 1);
  EXPECT_EQ(plan.static_byte_offset, 12);
  EXPECT_EQ(plan.root_minimum_alignment, 16u);
  EXPECT_EQ(plan.minimum_alignment, 4u);
  EXPECT_EQ(plan.dynamic_term_count, 0u);
}

class WideAlignmentSourceMemoryPlanTest
    : public SourceMemoryPlanTest,
      public ::testing::WithParamInterface<int> {};

TEST_P(WideAlignmentSourceMemoryPlanTest, RetainsPowerOfTwoDivisibility) {
  const int64_t root_alignment = INT64_C(1) << GetParam();
  const uint32_t retained_alignment = UINT32_C(1)
                                      << (GetParam() < 31 ? GetParam() : 31);
  const loom_value_id_t buffer =
      BuildAligned(DefineBufferArg(), root_alignment);
  const int64_t byte_offsets[] = {0, 3, 4, 5, 12, 15, 16};
  const uint32_t expected_alignments[] = {
      retained_alignment, 1, 4, 1, 4, 1, 16};
  const loom_type_t view_type =
      loom_type_shaped_1d(LOOM_TYPE_VIEW, LOOM_SCALAR_TYPE_I8, 1, 0);
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(byte_offsets); ++i) {
    SCOPED_TRACE(byte_offsets[i]);
    const loom_value_id_t byte_offset =
        loom_index_constant_result(BuildOffsetConstant(byte_offsets[i]));
    loom_op_t* byte_load_op = nullptr;
    IREE_ASSERT_OK(loom_buffer_load_i8_u_build(
        &builder_, buffer, byte_offset, LOOM_LOCATION_UNKNOWN, &byte_load_op));
    loom_op_t* view_op = nullptr;
    IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, byte_offset,
                                          view_type, LOOM_LOCATION_UNKNOWN,
                                          &view_op));
    const int64_t static_index = 0;
    loom_op_t* view_load_op = nullptr;
    IREE_ASSERT_OK(loom_view_load_build(&builder_, 0, /*instance_flags=*/0,
                                        loom_buffer_view_result(view_op),
                                        nullptr, 0, &static_index, 1, 0, 0,
                                        loom_type_scalar(LOOM_SCALAR_TYPE_I8),
                                        LOOM_LOCATION_UNKNOWN, &view_load_op));

    loom_value_fact_table_t facts = {0};
    ComputeFacts(&facts);
    for (const loom_op_t* op : {byte_load_op, view_load_op, view_op}) {
      loom_low_source_memory_access_plan_t plan = {};
      loom_low_source_memory_access_diagnostic_t diagnostic = {0};
      ASSERT_TRUE(BuildPlan(&facts, op, &plan, &diagnostic));
      EXPECT_EQ(plan.root_minimum_alignment, retained_alignment);
      EXPECT_EQ(plan.minimum_alignment, expected_alignments[i]);
    }

    loom_low_source_memory_access_plan_t plan = {};
    loom_low_source_memory_access_diagnostic_t diagnostic = {0};
    ASSERT_TRUE(BuildViewPlan(&facts, loom_buffer_view_result(view_op), &plan,
                              &diagnostic));
    EXPECT_EQ(plan.root_minimum_alignment, retained_alignment);
    EXPECT_EQ(plan.minimum_alignment, expected_alignments[i]);
  }
}

INSTANTIATE_TEST_SUITE_P(RootAlignment, WideAlignmentSourceMemoryPlanTest,
                         ::testing::Values(4, 31, 32, 40, 62));

TEST_F(SourceMemoryPlanTest, PhysicalByteStoreRetainsDynamicOffset) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t byte_offset = DefineOffsetArg();
  const loom_value_id_t value =
      DefineArg(loom_type_scalar(LOOM_SCALAR_TYPE_I32));
  loom_op_t* store_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_store_i8_build(
      &builder_, value, buffer, byte_offset, LOOM_LOCATION_UNKNOWN, &store_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  ASSERT_TRUE(BuildPlan(&facts, store_op, &plan, &diagnostic));
  EXPECT_EQ(plan.operation_kind, LOOM_LOW_SOURCE_MEMORY_OPERATION_STORE);
  EXPECT_EQ(plan.root_value_id, buffer);
  EXPECT_EQ(plan.static_byte_offset, 0);
  ASSERT_EQ(plan.dynamic_term_count, 1u);
  EXPECT_EQ(plan.dynamic_terms[0].index, byte_offset);
  EXPECT_EQ(plan.dynamic_terms[0].source,
            LOOM_LOW_SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_VALUE);
  EXPECT_EQ(plan.dynamic_terms[0].dimension, LOOM_KERNEL_DIMENSION_COUNT_);
  EXPECT_EQ(plan.dynamic_terms[0].axis,
            LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_AXIS_NONE);
  EXPECT_EQ(plan.dynamic_terms[0].byte_stride, 1);
  EXPECT_EQ(plan.dynamic_terms[0].byte_shift, 0u);
}

TEST_F(SourceMemoryPlanTest, UnsignedBytePositionProofBelongsToOneAccess) {
  const loom_type_t word = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  const loom_type_t offset = loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET);
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t input = DefineArg(word);
  loom_op_t* cast = nullptr;
  IREE_ASSERT_OK(loom_index_cast_build(&builder_, input, word, offset,
                                       LOOM_LOCATION_UNKNOWN, &cast));
  const loom_value_id_t position = loom_index_cast_result(cast);
  const loom_value_id_t bounded =
      BuildOffsetAssumeRange(position, 0, INT32_MAX);
  loom_op_t* load = nullptr;
  IREE_ASSERT_OK(loom_buffer_load_i8_u_build(&builder_, buffer, bounded,
                                             LOOM_LOCATION_UNKNOWN, &load));
  loom_op_t* store = nullptr;
  IREE_ASSERT_OK(loom_buffer_store_i8_build(
      &builder_, loom_buffer_load_i8_u_result(load), buffer, position,
      LOOM_LOCATION_UNKNOWN, &store));

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {};
  ASSERT_TRUE(BuildPlan(&facts, load, &plan, &diagnostic));
  ASSERT_EQ(plan.dynamic_term_count, 1u);
  EXPECT_EQ(plan.dynamic_terms[0].index, input);
  EXPECT_EQ(plan.dynamic_terms[0].byte_facts.range_hi, INT32_MAX);
  EXPECT_EQ(plan.dynamic_view_base_value_id, bounded);
  ASSERT_TRUE(BuildPlan(&facts, store, &plan, &diagnostic));
  ASSERT_EQ(plan.dynamic_term_count, 1u);
  EXPECT_EQ(plan.dynamic_view_base_numeric_value_id, position);
  EXPECT_EQ(plan.dynamic_terms[0].index, position);
  EXPECT_EQ(plan.dynamic_terms[0].byte_facts.range_hi, UINT32_MAX);
}

TEST_F(SourceMemoryPlanTest, BoundedBytePositionKeepsTruncatedInput) {
  const loom_type_t word = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  const loom_type_t offset = loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET);
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t input = DefineOffsetArg();
  loom_op_t* truncate = nullptr;
  IREE_ASSERT_OK(loom_index_cast_build(&builder_, input, offset, word,
                                       LOOM_LOCATION_UNKNOWN, &truncate));
  const loom_value_id_t low_word = loom_index_cast_result(truncate);
  loom_op_t* extend = nullptr;
  IREE_ASSERT_OK(loom_index_cast_build(&builder_, low_word, word, offset,
                                       LOOM_LOCATION_UNKNOWN, &extend));
  const loom_value_id_t position =
      BuildOffsetAssumeRange(loom_index_cast_result(extend), 0, 63);
  loom_op_t* load = nullptr;
  IREE_ASSERT_OK(loom_buffer_load_i8_u_build(&builder_, buffer, position,
                                             LOOM_LOCATION_UNKNOWN, &load));

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {};
  ASSERT_TRUE(BuildPlan(&facts, load, &plan, &diagnostic));
  ASSERT_EQ(plan.dynamic_term_count, 1u);
  EXPECT_EQ(plan.dynamic_terms[0].index, low_word);
  EXPECT_EQ(plan.dynamic_terms[0].byte_facts.range_hi, 63);
}

TEST_F(SourceMemoryPlanTest, StaticStridedLayoutClassifiesCompactness) {
  loom_value_id_t buffer = DefineBufferArg();
  loom_value_id_t base_offset =
      loom_index_constant_result(BuildOffsetConstant(0));
  const int64_t row_strides[] = {16, 32};
  const loom_low_source_memory_address_layout_t expected_layouts[] = {
      LOOM_LOW_SOURCE_MEMORY_ADDRESS_LAYOUT_COMPACT_ROW_MAJOR,
      LOOM_LOW_SOURCE_MEMORY_ADDRESS_LAYOUT_UNPROVEN,
  };
  loom_op_t* load_ops[IREE_ARRAYSIZE(row_strides)] = {};
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(row_strides); ++i) {
    loom_value_id_t layout = BuildStridedLayout(row_strides[i], 1);
    loom_op_t* view_op = nullptr;
    IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, base_offset,
                                          ViewType2D(8, 16, layout),
                                          LOOM_LOCATION_UNKNOWN, &view_op));
    const int64_t static_indices[] = {0, 0};
    IREE_ASSERT_OK(loom_vector_load_build(
        &builder_, 0, /*instance_flags=*/0, loom_buffer_view_result(view_op),
        nullptr, 0, static_indices, IREE_ARRAYSIZE(static_indices), 0, 0,
        VectorType1D(1), LOOM_LOCATION_UNKNOWN, &load_ops[i]));
  }

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(row_strides); ++i) {
    loom_low_source_memory_access_plan_t plan = {};
    loom_low_source_memory_access_diagnostic_t diagnostic = {0};
    ASSERT_TRUE(BuildPlan(&facts, load_ops[i], &plan, &diagnostic));
    EXPECT_EQ(plan.address_layout, expected_layouts[i]);
  }
}

TEST_F(SourceMemoryPlanTest, WholeViewPayloadPreservesEveryAxis) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t base_offset =
      loom_index_constant_result(BuildOffsetConstant(16));
  struct LayoutCase {
    // Number of source rows.
    int64_t rows;
    // Number of source columns.
    int64_t columns;
    // Element stride between source rows.
    int64_t row_stride;
    // Element stride between source columns.
    int64_t column_stride;
    // Whether the whole view forms one contiguous ordered payload.
    bool contiguous;
  };
  const LayoutCase cases[] = {
      {2, 2, 2, 1, true},  {1, 4, 32, 1, true}, {4, 1, 1, 32, true},
      {2, 2, 8, 1, false}, {2, 2, 1, 2, false}, {1, 4, 32, 2, false},
  };
  loom_value_id_t views[IREE_ARRAYSIZE(cases)] = {};
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(cases); ++i) {
    const LayoutCase& layout_case = cases[i];
    const loom_value_id_t layout =
        BuildStridedLayout(layout_case.row_stride, layout_case.column_stride);
    loom_op_t* view_op = nullptr;
    IREE_ASSERT_OK(loom_buffer_view_build(
        &builder_, buffer, base_offset,
        ViewType2D(layout_case.rows, layout_case.columns, layout),
        LOOM_LOCATION_UNKNOWN, &view_op));
    views[i] = loom_buffer_view_result(view_op);
  }

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(cases); ++i) {
    SCOPED_TRACE(i);
    loom_low_source_memory_access_plan_t plan = {};
    loom_low_source_memory_access_diagnostic_t diagnostic = {0};
    ASSERT_EQ(BuildViewPlan(&facts, views[i], &plan, &diagnostic),
              cases[i].contiguous);
    if (cases[i].contiguous) {
      EXPECT_EQ(plan.root_value_id, buffer);
      EXPECT_EQ(plan.static_byte_offset, 16);
      EXPECT_EQ(plan.element_byte_count, 4u);
      EXPECT_EQ(plan.vector_lane_count, 4u);
      EXPECT_EQ(plan.vector_lane_byte_stride, 4);
      EXPECT_EQ(diagnostic.rejection_bits, 0u);
    } else {
      EXPECT_EQ(diagnostic.rejection_bits,
                LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_LAYOUT);
    }
  }
}

TEST_F(SourceMemoryPlanTest, DynamicStridedLayoutScalesDynamicOrigin) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t row_stride = DefineIndexArg();
  const loom_value_id_t row = DefineIndexArg();
  const loom_value_id_t layout =
      BuildDynamicStridedLayout(row_stride, /*column_stride=*/1);
  const loom_value_id_t base_offset =
      loom_index_constant_result(BuildOffsetConstant(0));
  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, base_offset,
                                        ViewType2D(8, 16, layout),
                                        LOOM_LOCATION_UNKNOWN, &view_op));
  const int64_t static_indices[] = {INT64_MIN, 0};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_vector_load_build(
      &builder_, 0, /*instance_flags=*/0, loom_buffer_view_result(view_op),
      &row, 1, static_indices, IREE_ARRAYSIZE(static_indices), 0, 0,
      VectorType1D(1), LOOM_LOCATION_UNKNOWN, &load_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  ASSERT_TRUE(BuildPlan(&facts, load_op, &plan, &diagnostic));
  ASSERT_EQ(plan.dynamic_term_count, 1u);
  EXPECT_EQ(plan.dynamic_terms[0].index, row);
  EXPECT_EQ(plan.dynamic_terms[0].byte_stride, 4);
  ASSERT_EQ(plan.dynamic_terms[0].stride_value_count, 1u);
  EXPECT_EQ(plan.dynamic_terms[0].stride_values[0], row_stride);
  EXPECT_EQ(plan.source_index_byte_stride, 0);
}

TEST_F(SourceMemoryPlanTest, RetainsRuntimeStrideAtFoldedZeroOrigin) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t row_stride = DefineIndexArg();
  const loom_value_id_t layout = BuildDynamicStridedLayout(row_stride, 1);
  const loom_value_id_t base_offset =
      loom_index_constant_result(BuildOffsetConstant(0));
  const loom_value_id_t zero =
      loom_index_constant_result(BuildIndexConstant(0));
  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, base_offset,
                                        ViewType2D(16, 16, layout),
                                        LOOM_LOCATION_UNKNOWN, &view_op));
  const int64_t static_indices[] = {INT64_MIN, INT64_MIN};
  const loom_value_id_t indices[] = {zero, zero};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_vector_load_build(
      &builder_, 0, /*instance_flags=*/0, loom_buffer_view_result(view_op),
      indices, IREE_ARRAYSIZE(indices), static_indices,
      IREE_ARRAYSIZE(static_indices), 0, 0, VectorType1D(1),
      LOOM_LOCATION_UNKNOWN, &load_op));
  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_low_source_memory_axis_byte_stride_t strides[2];
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {};
  ASSERT_TRUE(BuildPlan(&facts, load_op, strides, &plan, &diagnostic));
  EXPECT_EQ(plan.dynamic_term_count, 0u);
  EXPECT_EQ(plan.static_byte_offset, 0);
  ASSERT_EQ(plan.view_rank, 2u);
  ASSERT_EQ(plan.axis_byte_strides, strides);
  EXPECT_EQ(strides[0].kind, LOOM_LOW_SOURCE_MEMORY_AXIS_BYTE_STRIDE_DYNAMIC);
  EXPECT_EQ(strides[0].static_byte_coefficient, 4);
  ASSERT_EQ(strides[0].dynamic_factor_count, 1u);
  EXPECT_EQ(strides[0].dynamic_factors[0], row_stride);
  EXPECT_EQ(strides[1].kind, LOOM_LOW_SOURCE_MEMORY_AXIS_BYTE_STRIDE_STATIC);
  EXPECT_EQ(strides[1].static_byte_coefficient, 4);
}

TEST_F(SourceMemoryPlanTest, DynamicStridedLayoutScalesStaticOrigin) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t row_stride = DefineIndexArg();
  const loom_value_id_t layout =
      BuildDynamicStridedLayout(row_stride, /*column_stride=*/1);
  const loom_value_id_t base_offset =
      loom_index_constant_result(BuildOffsetConstant(0));
  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, base_offset,
                                        ViewType2D(8, 16, layout),
                                        LOOM_LOCATION_UNKNOWN, &view_op));
  const int64_t static_indices[] = {3, 0};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_vector_load_build(
      &builder_, 0, /*instance_flags=*/0, loom_buffer_view_result(view_op),
      nullptr, 0, static_indices, IREE_ARRAYSIZE(static_indices), 0, 0,
      VectorType1D(1), LOOM_LOCATION_UNKNOWN, &load_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  ASSERT_TRUE(BuildPlan(&facts, load_op, &plan, &diagnostic));
  EXPECT_EQ(plan.static_byte_offset, 0);
  ASSERT_EQ(plan.dynamic_term_count, 1u);
  EXPECT_EQ(plan.dynamic_terms[0].index, row_stride);
  EXPECT_EQ(plan.dynamic_terms[0].byte_stride, 12);
  EXPECT_EQ(plan.dynamic_terms[0].stride_value_count, 0u);
}

TEST_F(SourceMemoryPlanTest, ExactDynamicStrideFoldsIntoStaticOffset) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t row_stride =
      loom_index_constant_result(BuildIndexConstant(64));
  const loom_value_id_t layout =
      BuildDynamicStridedLayout(row_stride, /*column_stride=*/1);
  const loom_value_id_t base_offset =
      loom_index_constant_result(BuildOffsetConstant(0));
  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, base_offset,
                                        ViewType2D(8, 16, layout),
                                        LOOM_LOCATION_UNKNOWN, &view_op));
  const int64_t static_indices[] = {3, 0};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_vector_load_build(
      &builder_, 0, /*instance_flags=*/0, loom_buffer_view_result(view_op),
      nullptr, 0, static_indices, IREE_ARRAYSIZE(static_indices), 0, 0,
      VectorType1D(1), LOOM_LOCATION_UNKNOWN, &load_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  ASSERT_TRUE(BuildPlan(&facts, load_op, &plan, &diagnostic));
  EXPECT_EQ(plan.static_byte_offset, 768);
  EXPECT_EQ(plan.dynamic_term_count, 0u);
}

TEST_F(SourceMemoryPlanTest, DenseAxisStrideRetainsMultipleRuntimeFactors) {
  const loom_value_id_t rows = DefineIndexArg();
  const loom_value_id_t exact_rows =
      loom_index_constant_result(BuildIndexConstant(8));
  const loom_value_id_t columns = DefineIndexArg();
  const loom_value_id_t layout = BuildDenseLayout();
  const loom_type_t view_type =
      ViewType3D(loom_dim_pack_static(4), loom_dim_pack_dynamic(rows),
                 loom_dim_pack_dynamic(columns), layout);
  const loom_type_t exact_row_view_type =
      ViewType3D(loom_dim_pack_static(4), loom_dim_pack_dynamic(exact_rows),
                 loom_dim_pack_dynamic(columns), layout);
  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_vector_memory_access_t access = {};
  ASSERT_TRUE(loom_vector_memory_access_describe(
      &facts.context, module_, view_type, VectorType1D(1), &access));

  loom_low_source_memory_axis_byte_stride_t block_stride = {};
  loom_low_source_memory_query_axis_byte_stride(&facts, &access, 0,
                                                &block_stride);
  EXPECT_EQ(block_stride.kind, LOOM_LOW_SOURCE_MEMORY_AXIS_BYTE_STRIDE_DYNAMIC);
  EXPECT_EQ(block_stride.static_byte_coefficient, 4);
  ASSERT_EQ(block_stride.dynamic_factor_count, 2u);
  EXPECT_EQ(block_stride.dynamic_factors[0], rows);
  EXPECT_EQ(block_stride.dynamic_factors[1], columns);

  loom_low_source_memory_axis_byte_stride_t row_stride = {};
  loom_low_source_memory_query_axis_byte_stride(&facts, &access, 1,
                                                &row_stride);
  EXPECT_EQ(row_stride.kind, LOOM_LOW_SOURCE_MEMORY_AXIS_BYTE_STRIDE_DYNAMIC);
  EXPECT_EQ(row_stride.static_byte_coefficient, 4);
  ASSERT_EQ(row_stride.dynamic_factor_count, 1u);
  EXPECT_EQ(row_stride.dynamic_factors[0], columns);

  loom_vector_memory_access_t exact_row_access = {};
  ASSERT_TRUE(loom_vector_memory_access_describe(
      &facts.context, module_, exact_row_view_type, VectorType1D(1),
      &exact_row_access));
  loom_low_source_memory_axis_byte_stride_t folded_block_stride = {};
  loom_low_source_memory_query_axis_byte_stride(&facts, &exact_row_access, 0,
                                                &folded_block_stride);
  EXPECT_EQ(folded_block_stride.static_byte_coefficient, 32);
  ASSERT_EQ(folded_block_stride.dynamic_factor_count, 1u);
  EXPECT_EQ(folded_block_stride.dynamic_factors[0], columns);
}

TEST_F(SourceMemoryPlanTest, FactOnlyRuntimeStrideIsNotMaterialized) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t unknown_layout = DefineArg(
      loom_type_encoding_with_role(LOOM_ENCODING_ROLE_ADDRESS_LAYOUT));
  loom_op_t* assume_op = nullptr;
  IREE_ASSERT_OK(loom_encoding_layout_assume_strided_build(
      &builder_, unknown_layout, 2,
      loom_type_encoding_with_role(LOOM_ENCODING_ROLE_ADDRESS_LAYOUT),
      LOOM_LOCATION_UNKNOWN, &assume_op));
  const loom_value_id_t layout =
      loom_encoding_layout_assume_strided_result(assume_op);
  const loom_value_id_t row = DefineIndexArg();
  const loom_value_id_t base_offset =
      loom_index_constant_result(BuildOffsetConstant(0));
  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, base_offset,
                                        ViewType2D(8, 16, layout),
                                        LOOM_LOCATION_UNKNOWN, &view_op));
  const int64_t static_indices[] = {INT64_MIN, 0};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_vector_load_build(
      &builder_, 0, /*instance_flags=*/0, loom_buffer_view_result(view_op),
      &row, 1, static_indices, IREE_ARRAYSIZE(static_indices), 0, 0,
      VectorType1D(1), LOOM_LOCATION_UNKNOWN, &load_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  EXPECT_FALSE(BuildPlan(&facts, load_op, &plan, &diagnostic));
  EXPECT_NE(diagnostic.rejection_bits &
                LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_DYNAMIC_STRIDE,
            0u);
}

TEST_F(SourceMemoryPlanTest, ViewMemoryOperationKindUsesInterfaceShape) {
  loom_value_id_t buffer = DefineBufferArg();
  loom_value_id_t value = DefineArg(loom_type_scalar(LOOM_SCALAR_TYPE_I32));
  loom_value_id_t replacement =
      DefineArg(loom_type_scalar(LOOM_SCALAR_TYPE_I32));
  loom_value_id_t layout = BuildDenseLayout();
  loom_value_id_t base_offset =
      loom_index_constant_result(BuildOffsetConstant(0));

  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(
      loom_buffer_view_build(&builder_, buffer, base_offset,
                             ViewType1D(LOOM_SCALAR_TYPE_I32, 16, layout),
                             LOOM_LOCATION_UNKNOWN, &view_op));
  int64_t static_indices[] = {0};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_view_load_build(
      &builder_, 0, /*instance_flags=*/0, loom_buffer_view_result(view_op),
      nullptr, 0, static_indices, IREE_ARRAYSIZE(static_indices), 0, 0,
      loom_type_scalar(LOOM_SCALAR_TYPE_I32), LOOM_LOCATION_UNKNOWN, &load_op));
  loom_op_t* store_op = nullptr;
  IREE_ASSERT_OK(loom_view_store_build(
      &builder_, 0, /*instance_flags=*/0, value,
      loom_buffer_view_result(view_op), nullptr, 0, static_indices,
      IREE_ARRAYSIZE(static_indices), 0, 0, LOOM_LOCATION_UNKNOWN, &store_op));
  loom_op_t* atomic_reduce_op = nullptr;
  IREE_ASSERT_OK(loom_view_atomic_reduce_build(
      &builder_, 0, LOOM_ATOMIC_KIND_ADDI, /*instance_flags=*/0, value,
      loom_buffer_view_result(view_op), nullptr, 0, static_indices,
      IREE_ARRAYSIZE(static_indices), LOOM_ATOMIC_ORDERING_RELAXED,
      LOOM_ATOMIC_SCOPE_WORKGROUP, 0, 0, LOOM_LOCATION_UNKNOWN,
      &atomic_reduce_op));
  loom_op_t* atomic_rmw_op = nullptr;
  IREE_ASSERT_OK(loom_view_atomic_rmw_build(
      &builder_, 0, LOOM_ATOMIC_KIND_ADDI, /*instance_flags=*/0, value,
      loom_buffer_view_result(view_op), nullptr, 0, static_indices,
      IREE_ARRAYSIZE(static_indices), LOOM_ATOMIC_ORDERING_RELAXED,
      LOOM_ATOMIC_SCOPE_WORKGROUP, 0, 0, loom_type_scalar(LOOM_SCALAR_TYPE_I32),
      LOOM_LOCATION_UNKNOWN, &atomic_rmw_op));
  loom_op_t* atomic_cmpxchg_op = nullptr;
  IREE_ASSERT_OK(loom_view_atomic_cmpxchg_build(
      &builder_, 0, /*instance_flags=*/0, value, replacement,
      loom_buffer_view_result(view_op), nullptr, 0, static_indices,
      IREE_ARRAYSIZE(static_indices), LOOM_ATOMIC_ORDERING_ACQ_REL,
      LOOM_ATOMIC_ORDERING_ACQUIRE, LOOM_ATOMIC_SCOPE_WORKGROUP, 0, 0,
      loom_type_scalar(LOOM_SCALAR_TYPE_I32), LOOM_LOCATION_UNKNOWN,
      &atomic_cmpxchg_op));
  loom_op_t* prefetch_op = nullptr;
  IREE_ASSERT_OK(loom_view_prefetch_build(
      &builder_, loom_buffer_view_result(view_op), nullptr, 0, static_indices,
      IREE_ARRAYSIZE(static_indices), LOOM_VIEW_PREFETCH_INTENT_READ,
      LOOM_VIEW_PREFETCH_LOCALITY_L2, LOOM_LOCATION_UNKNOWN, &prefetch_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  struct Case {
    const loom_op_t* op;
    loom_low_source_memory_operation_kind_t expected_kind;
  };
  const Case cases[] = {
      {load_op, LOOM_LOW_SOURCE_MEMORY_OPERATION_LOAD},
      {store_op, LOOM_LOW_SOURCE_MEMORY_OPERATION_STORE},
      {atomic_reduce_op, LOOM_LOW_SOURCE_MEMORY_OPERATION_ATOMIC_REDUCE},
      {atomic_rmw_op, LOOM_LOW_SOURCE_MEMORY_OPERATION_ATOMIC_RMW},
      {atomic_cmpxchg_op, LOOM_LOW_SOURCE_MEMORY_OPERATION_ATOMIC_CMPXCHG},
      {prefetch_op, LOOM_LOW_SOURCE_MEMORY_OPERATION_PREFETCH},
  };
  for (const Case& test_case : cases) {
    loom_low_source_memory_access_plan_t plan = {};
    loom_low_source_memory_access_diagnostic_t diagnostic = {0};
    ASSERT_TRUE(BuildPlan(&facts, test_case.op, &plan, &diagnostic));
    EXPECT_EQ(plan.operation_kind, test_case.expected_kind);
    EXPECT_EQ(plan.view_value_id, loom_buffer_view_result(view_op));
    EXPECT_EQ(plan.vector_lane_count, 1u);
  }
}

TEST_F(SourceMemoryPlanTest, VectorAtomicReduceTracksIdentityIotaOffsets) {
  loom_value_id_t root_buffer = DefineBufferArg();
  loom_value_id_t buffer = BuildAligned(root_buffer, 4);
  loom_value_id_t value = DefineArg(VectorType1D(LOOM_SCALAR_TYPE_F16, 2));
  loom_value_id_t layout = BuildDenseLayout();
  loom_value_id_t base_offset =
      loom_index_constant_result(BuildOffsetConstant(0));

  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(
      loom_buffer_view_build(&builder_, buffer, base_offset,
                             ViewType1D(LOOM_SCALAR_TYPE_F16, 16, layout),
                             LOOM_LOCATION_UNKNOWN, &view_op));
  loom_value_id_t offsets =
      BuildIndexIotaOffsets(0, 1, VectorType1D(LOOM_SCALAR_TYPE_INDEX, 2));
  int64_t static_indices[] = {0};
  loom_op_t* atomic_op = nullptr;
  IREE_ASSERT_OK(loom_vector_atomic_reduce_build(
      &builder_, 0, LOOM_ATOMIC_KIND_ADDF, /*instance_flags=*/0, value,
      loom_buffer_view_result(view_op), nullptr, 0, static_indices,
      IREE_ARRAYSIZE(static_indices), offsets, LOOM_ATOMIC_ORDERING_RELAXED,
      LOOM_ATOMIC_SCOPE_WORKGROUP, 0, 0, LOOM_LOCATION_UNKNOWN, &atomic_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  ASSERT_TRUE(BuildPlan(&facts, atomic_op, &plan, &diagnostic));
  EXPECT_EQ(plan.operation_kind,
            LOOM_LOW_SOURCE_MEMORY_OPERATION_ATOMIC_REDUCE);
  EXPECT_EQ(plan.view_value_id, loom_buffer_view_result(view_op));
  EXPECT_EQ(plan.base_view_value_id, loom_buffer_view_result(view_op));
  EXPECT_EQ(plan.root_value_id, root_buffer);
  EXPECT_EQ(plan.element_byte_count, 2u);
  EXPECT_EQ(plan.vector_lane_count, 2u);
  EXPECT_EQ(plan.vector_lane_byte_stride, 2);
  EXPECT_EQ(plan.vector_offset_kind,
            LOOM_LOW_SOURCE_MEMORY_VECTOR_OFFSET_IDENTITY_IOTA);
  EXPECT_EQ(plan.static_byte_offset, 0);
  EXPECT_EQ(plan.root_minimum_alignment, 4u);
  EXPECT_EQ(plan.minimum_alignment, 4u);
}

TEST_F(SourceMemoryPlanTest,
       VectorAtomicReduceTracksFromElementsIdentityOffsets) {
  loom_value_id_t root_buffer = DefineBufferArg();
  loom_value_id_t buffer = BuildAligned(root_buffer, 4);
  loom_value_id_t value = DefineArg(VectorType1D(LOOM_SCALAR_TYPE_BF16, 2));
  loom_value_id_t layout = BuildDenseLayout();
  loom_value_id_t base_offset =
      loom_index_constant_result(BuildOffsetConstant(0));

  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(
      loom_buffer_view_build(&builder_, buffer, base_offset,
                             ViewType1D(LOOM_SCALAR_TYPE_BF16, 16, layout),
                             LOOM_LOCATION_UNKNOWN, &view_op));
  loom_value_id_t offsets = BuildIndexFromElementOffsets(
      0, 1, VectorType1D(LOOM_SCALAR_TYPE_INDEX, 2));
  int64_t static_indices[] = {0};
  loom_op_t* atomic_op = nullptr;
  IREE_ASSERT_OK(loom_vector_atomic_reduce_build(
      &builder_, 0, LOOM_ATOMIC_KIND_ADDF, /*instance_flags=*/0, value,
      loom_buffer_view_result(view_op), nullptr, 0, static_indices,
      IREE_ARRAYSIZE(static_indices), offsets, LOOM_ATOMIC_ORDERING_RELAXED,
      LOOM_ATOMIC_SCOPE_WORKGROUP, 0, 0, LOOM_LOCATION_UNKNOWN, &atomic_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  ASSERT_TRUE(BuildPlan(&facts, atomic_op, &plan, &diagnostic));
  EXPECT_EQ(plan.operation_kind,
            LOOM_LOW_SOURCE_MEMORY_OPERATION_ATOMIC_REDUCE);
  EXPECT_EQ(plan.view_value_id, loom_buffer_view_result(view_op));
  EXPECT_EQ(plan.base_view_value_id, loom_buffer_view_result(view_op));
  EXPECT_EQ(plan.root_value_id, root_buffer);
  EXPECT_EQ(plan.element_byte_count, 2u);
  EXPECT_EQ(plan.vector_lane_count, 2u);
  EXPECT_EQ(plan.vector_lane_byte_stride, 2);
  EXPECT_EQ(plan.vector_offset_kind,
            LOOM_LOW_SOURCE_MEMORY_VECTOR_OFFSET_IDENTITY_IOTA);
  EXPECT_EQ(plan.static_byte_offset, 0);
  EXPECT_EQ(plan.root_minimum_alignment, 4u);
  EXPECT_EQ(plan.minimum_alignment, 4u);
}

TEST_F(SourceMemoryPlanTest, VectorAtomicRmwClassifiesNonIdentityOffsets) {
  loom_value_id_t buffer = BuildAligned(DefineBufferArg(), 4);
  loom_value_id_t value = DefineArg(VectorType1D(LOOM_SCALAR_TYPE_F16, 2));
  loom_value_id_t layout = BuildDenseLayout();
  loom_value_id_t base_offset =
      loom_index_constant_result(BuildOffsetConstant(0));

  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(
      loom_buffer_view_build(&builder_, buffer, base_offset,
                             ViewType1D(LOOM_SCALAR_TYPE_F16, 16, layout),
                             LOOM_LOCATION_UNKNOWN, &view_op));
  loom_value_id_t offsets =
      BuildIndexIotaOffsets(0, 2, VectorType1D(LOOM_SCALAR_TYPE_INDEX, 2));
  int64_t static_indices[] = {0};
  loom_op_t* atomic_op = nullptr;
  IREE_ASSERT_OK(loom_vector_atomic_rmw_build(
      &builder_, 0, LOOM_ATOMIC_KIND_ADDF, /*instance_flags=*/0, value,
      loom_buffer_view_result(view_op), nullptr, 0, static_indices,
      IREE_ARRAYSIZE(static_indices), offsets, LOOM_ATOMIC_ORDERING_RELAXED,
      LOOM_ATOMIC_SCOPE_WORKGROUP, 0, 0, VectorType1D(LOOM_SCALAR_TYPE_F16, 2),
      LOOM_LOCATION_UNKNOWN, &atomic_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  ASSERT_TRUE(BuildPlan(&facts, atomic_op, &plan, &diagnostic));
  EXPECT_EQ(plan.operation_kind, LOOM_LOW_SOURCE_MEMORY_OPERATION_ATOMIC_RMW);
  EXPECT_EQ(plan.vector_offset_kind,
            LOOM_LOW_SOURCE_MEMORY_VECTOR_OFFSET_OTHER);
  EXPECT_EQ(plan.element_byte_count, 2u);
  EXPECT_EQ(plan.vector_lane_count, 2u);
  EXPECT_EQ(plan.vector_lane_byte_stride, 2);
  EXPECT_EQ(plan.minimum_alignment, 4u);
}

TEST_F(SourceMemoryPlanTest, DynamicDenseLoadTracksViewBaseBoundary) {
  loom_value_id_t buffer = DefineBufferArg();
  loom_value_id_t raw_base = DefineOffsetArg();
  loom_value_id_t base = BuildOffsetAssumeRange(raw_base, 0, 4096);
  loom_value_id_t layout = BuildDenseLayout();
  loom_value_id_t header = loom_index_constant_result(BuildOffsetConstant(16));
  loom_op_t* base_op = nullptr;
  IREE_ASSERT_OK(loom_index_add_build(&builder_, base, header,
                                      loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET),
                                      LOOM_LOCATION_UNKNOWN, &base_op));

  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(
      &builder_, buffer, loom_index_add_result(base_op), ViewType1D(32, layout),
      LOOM_LOCATION_UNKNOWN, &view_op));
  int64_t static_indices[] = {3};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_vector_load_build(
      &builder_, 0, /*instance_flags=*/0, loom_buffer_view_result(view_op),
      nullptr, 0, static_indices, IREE_ARRAYSIZE(static_indices), 0, 0,
      VectorType1D(4), LOOM_LOCATION_UNKNOWN, &load_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  ASSERT_TRUE(BuildPlan(&facts, load_op, &plan, &diagnostic));
  EXPECT_EQ(plan.static_byte_offset, 28);
  EXPECT_EQ(plan.static_view_base_byte_offset, 16);
  EXPECT_EQ(plan.dynamic_view_base_value_id, base);
  EXPECT_EQ(plan.dynamic_view_base_value_static_byte_offset, 0);
  EXPECT_TRUE(
      loom_low_source_memory_access_dynamic_offset_has_materialized_view_base(
          &plan));
  ASSERT_EQ(plan.dynamic_term_count, 1u);
  EXPECT_EQ(plan.dynamic_view_base_term_count, 1u);
  EXPECT_EQ(plan.dynamic_terms[0].index, base);
  EXPECT_EQ(plan.dynamic_terms[0].source,
            LOOM_LOW_SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_VALUE);
  EXPECT_EQ(plan.dynamic_terms[0].dimension, LOOM_KERNEL_DIMENSION_COUNT_);
  EXPECT_EQ(plan.dynamic_terms[0].axis,
            LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_AXIS_NONE);
  EXPECT_EQ(plan.dynamic_terms[0].byte_stride, 1);
  EXPECT_EQ(plan.dynamic_terms[0].byte_shift, 0u);
}

TEST_F(SourceMemoryPlanTest, DynamicDenseLoadFactorsScaledViewBase) {
  loom_value_id_t buffer = DefineBufferArg();
  loom_value_id_t raw_element = DefineIndexArg();
  loom_value_id_t element = BuildIndexAssumeRange(raw_element, 0, 1023);
  loom_value_id_t layout = BuildDenseLayout();
  loom_value_id_t byte_stride =
      loom_index_constant_result(BuildOffsetConstant(4));
  loom_op_t* byte_offset_op = nullptr;
  IREE_ASSERT_OK(
      loom_index_scale_build(&builder_, element, byte_stride,
                             loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET),
                             LOOM_LOCATION_UNKNOWN, &byte_offset_op));

  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(
      &builder_, buffer, loom_index_scale_result(byte_offset_op),
      ViewType1D(LOOM_SCALAR_TYPE_I32, 1, layout), LOOM_LOCATION_UNKNOWN,
      &view_op));
  int64_t static_indices[] = {0};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_view_load_build(
      &builder_, 0, /*instance_flags=*/0, loom_buffer_view_result(view_op),
      nullptr, 0, static_indices, IREE_ARRAYSIZE(static_indices), 0, 0,
      loom_type_scalar(LOOM_SCALAR_TYPE_I32), LOOM_LOCATION_UNKNOWN, &load_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  ASSERT_TRUE(BuildPlan(&facts, load_op, &plan, &diagnostic));
  EXPECT_EQ(plan.dynamic_view_base_value_id,
            loom_index_scale_result(byte_offset_op));
  EXPECT_EQ(plan.dynamic_view_base_value_static_byte_offset, 0);
  ASSERT_EQ(plan.dynamic_term_count, 1u);
  EXPECT_EQ(plan.dynamic_view_base_term_count, 1u);
  EXPECT_EQ(plan.dynamic_terms[0].index, element);
  EXPECT_EQ(plan.dynamic_terms[0].byte_stride, 4);
  EXPECT_EQ(plan.dynamic_terms[0].byte_shift, 2u);
  EXPECT_EQ(plan.dynamic_view_base_byte_facts.range_lo, 0);
  EXPECT_EQ(plan.dynamic_view_base_byte_facts.range_hi, 4092);
  EXPECT_EQ(plan.dynamic_view_base_byte_facts.known_divisor, 4);
}

TEST_F(SourceMemoryPlanTest, RootBoundsPromiseConstrainsDynamicViewBase) {
  const loom_value_id_t byte_length =
      loom_index_constant_result(BuildOffsetConstant(64));
  loom_op_t* alloca_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_alloca_build(
      &builder_, /*build_flags=*/0, LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE,
      LOOM_VALUE_ID_INVALID, /*minimum_alignment=*/4, byte_length,
      loom_type_buffer(), LOOM_LOCATION_UNKNOWN, &alloca_op));
  const loom_value_id_t raw_element = DefineIndexArg();
  const loom_value_id_t element =
      BuildIndexAssumeRange(raw_element, 0, INT32_MAX);
  const loom_value_id_t layout = BuildDenseLayout();
  const loom_value_id_t byte_stride =
      loom_index_constant_result(BuildOffsetConstant(4));
  loom_op_t* byte_offset_op = nullptr;
  IREE_ASSERT_OK(
      loom_index_scale_build(&builder_, element, byte_stride,
                             loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET),
                             LOOM_LOCATION_UNKNOWN, &byte_offset_op));

  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(
      loom_buffer_view_build(&builder_, loom_buffer_alloca_result(alloca_op),
                             loom_index_scale_result(byte_offset_op),
                             ViewType1D(LOOM_SCALAR_TYPE_I32, 1, layout),
                             LOOM_LOCATION_UNKNOWN, &view_op));
  const int64_t static_indices[] = {0};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_view_load_build(
      &builder_, 0, LOOM_MEMORY_ACCESS_FLAG_ROOT_IN_BOUNDS,
      loom_buffer_view_result(view_op), nullptr, 0, static_indices,
      IREE_ARRAYSIZE(static_indices), 0, 0,
      loom_type_scalar(LOOM_SCALAR_TYPE_I32), LOOM_LOCATION_UNKNOWN, &load_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  ASSERT_TRUE(BuildPlan(&facts, load_op, &plan, &diagnostic));
  ASSERT_EQ(plan.dynamic_term_count, 1u);
  EXPECT_EQ(plan.dynamic_view_base_term_count, 1u);
  EXPECT_EQ(plan.dynamic_view_base_byte_facts.range_lo, 0);
  EXPECT_EQ(plan.dynamic_view_base_byte_facts.range_hi, 60);
  EXPECT_EQ(plan.dynamic_view_base_byte_facts.known_divisor, 4);
  EXPECT_TRUE(loom_low_source_memory_dynamic_offset_fits_unsigned_bit_count(
      &plan, plan.static_byte_offset, 32));
  EXPECT_EQ(plan.access_flags, 0u);
}

TEST_F(SourceMemoryPlanTest, RootBoundsFollowTheAddressedAllocation) {
  const auto external = DefineBufferArg();
  const auto displacement = DefineIndexArg();
  const auto condition = DefineArg(loom_type_scalar(LOOM_SCALAR_TYPE_I1));
  const uint8_t bytes[40] = {};
  loom_op_t* small = nullptr;
  loom_op_t* large = nullptr;
  IREE_ASSERT_OK(loom_buffer_constant_build(
      &builder_, 0, 0, iree_make_const_byte_span(bytes, 24), loom_type_buffer(),
      LOOM_LOCATION_UNKNOWN, &small));
  IREE_ASSERT_OK(loom_buffer_constant_build(
      &builder_, 0, 0, iree_make_const_byte_span(bytes, sizeof(bytes)),
      loom_type_buffer(), LOOM_LOCATION_UNKNOWN, &large));
  loom_op_t* selection = nullptr;
  IREE_ASSERT_OK(loom_scf_select_build(
      &builder_, condition, loom_buffer_constant_result(small),
      loom_buffer_constant_result(large), loom_type_buffer(),
      LOOM_LOCATION_UNKNOWN, &selection));
  const auto selected = loom_scf_select_result(selection);
  loom_op_t* alias = nullptr;
  IREE_ASSERT_OK(loom_buffer_assume_same_root_build(
      &builder_, external, selected, loom_type_buffer(), LOOM_LOCATION_UNKNOWN,
      &alias));

  const struct {
    // Handle whose address supplies the view base.
    loom_value_id_t buffer;
    // Allocation identity retained for memory effects.
    loom_value_id_t root;
    // Physical handle from which the load addresses bytes.
    loom_value_id_t origin;
    // Source promises attached to this load.
    loom_memory_access_flags_t flags;
    // Inclusive lower bound on the signed byte displacement.
    int64_t minimum;
    // Inclusive upper bound on the signed byte displacement.
    int64_t maximum;
  } cases[] = {
      {selected, selected, selected, LOOM_MEMORY_ACCESS_FLAG_ROOT_IN_BOUNDS, 0,
       39},
      {selected, selected, selected, 0, INT64_MIN, INT64_MAX},
      {external, external, external, LOOM_MEMORY_ACCESS_FLAG_ROOT_IN_BOUNDS,
       INT64_MIN, INT64_MAX},
      {loom_buffer_assume_same_root_result(alias), selected, external,
       LOOM_MEMORY_ACCESS_FLAG_ROOT_IN_BOUNDS, INT64_MIN, INT64_MAX},
  };
  const auto view_type = ViewType1D(LOOM_SCALAR_TYPE_I8, 1, BuildDenseLayout());
  const int64_t indices[] = {0};
  loom_op_t* loads[IREE_ARRAYSIZE(cases)] = {};
  for (size_t i = 0; i < IREE_ARRAYSIZE(cases); ++i) {
    loom_op_t* view = nullptr;
    IREE_ASSERT_OK(loom_buffer_view_build(&builder_, cases[i].buffer,
                                          displacement, view_type,
                                          LOOM_LOCATION_UNKNOWN, &view));
    IREE_ASSERT_OK(loom_view_load_build(
        &builder_, 0, cases[i].flags, loom_buffer_view_result(view), nullptr, 0,
        indices, IREE_ARRAYSIZE(indices), 0, 0,
        loom_type_scalar(LOOM_SCALAR_TYPE_I8), LOOM_LOCATION_UNKNOWN,
        &loads[i]));
  }
  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  for (size_t i = 0; i < IREE_ARRAYSIZE(cases); ++i) {
    SCOPED_TRACE(i);
    loom_low_source_memory_access_plan_t plan = {};
    loom_low_source_memory_access_diagnostic_t diagnostic = {};
    ASSERT_TRUE(BuildPlan(&facts, loads[i], &plan, &diagnostic));
    EXPECT_EQ(plan.root_value_id, cases[i].root);
    EXPECT_EQ(loom_low_source_memory_access_address_value_id(&plan),
              cases[i].origin);
    const auto offset = loom_low_source_memory_dynamic_offset_facts(
        &plan, plan.static_byte_offset);
    EXPECT_EQ(offset.range_lo, cases[i].minimum);
    EXPECT_EQ(offset.range_hi, cases[i].maximum);
  }
}

TEST_F(SourceMemoryPlanTest, DynamicDenseLoadPreservesWidePowerOfTwoStride) {
  loom_value_id_t buffer = DefineBufferArg();
  loom_value_id_t raw_element = DefineIndexArg();
  loom_value_id_t element = BuildIndexAssumeRange(raw_element, 0, 1023);
  loom_value_id_t layout = BuildDenseLayout();
  loom_value_id_t byte_stride =
      loom_index_constant_result(BuildOffsetConstant(INT64_C(1) << 40));
  loom_op_t* byte_offset_op = nullptr;
  IREE_ASSERT_OK(
      loom_index_scale_build(&builder_, element, byte_stride,
                             loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET),
                             LOOM_LOCATION_UNKNOWN, &byte_offset_op));

  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(
      &builder_, buffer, loom_index_scale_result(byte_offset_op),
      ViewType1D(LOOM_SCALAR_TYPE_I32, 1, layout), LOOM_LOCATION_UNKNOWN,
      &view_op));
  int64_t static_indices[] = {0};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_view_load_build(
      &builder_, 0, /*instance_flags=*/0, loom_buffer_view_result(view_op),
      nullptr, 0, static_indices, IREE_ARRAYSIZE(static_indices), 0, 0,
      loom_type_scalar(LOOM_SCALAR_TYPE_I32), LOOM_LOCATION_UNKNOWN, &load_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  ASSERT_TRUE(BuildPlan(&facts, load_op, &plan, &diagnostic));
  EXPECT_EQ(plan.dynamic_view_base_value_id,
            loom_index_scale_result(byte_offset_op));
  EXPECT_EQ(plan.dynamic_view_base_value_static_byte_offset, 0);
  ASSERT_EQ(plan.dynamic_term_count, 1u);
  EXPECT_EQ(plan.dynamic_view_base_term_count, 1u);
  EXPECT_EQ(plan.dynamic_terms[0].index, element);
  EXPECT_EQ(plan.dynamic_terms[0].byte_stride, INT64_C(1) << 40);
  EXPECT_EQ(plan.dynamic_terms[0].byte_shift, 40u);
}

TEST_F(SourceMemoryPlanTest, SubtractedViewBaseKeepsSignedByteTerms) {
  loom_value_id_t buffer = DefineBufferArg();
  loom_value_id_t raw_offset = DefineOffsetArg();
  loom_value_id_t offset = BuildOffsetAssumeRange(raw_offset, 0, 64);
  loom_value_id_t end = loom_index_constant_result(BuildOffsetConstant(64));
  loom_op_t* base_op = nullptr;
  IREE_ASSERT_OK(loom_index_sub_build(&builder_, end, offset,
                                      loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET),
                                      LOOM_LOCATION_UNKNOWN, &base_op));
  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(
      &builder_, buffer, loom_index_sub_result(base_op),
      ViewType1D(LOOM_SCALAR_TYPE_I32, 1, BuildDenseLayout()),
      LOOM_LOCATION_UNKNOWN, &view_op));
  int64_t indices[] = {0};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_view_load_build(
      &builder_, 0, /*instance_flags=*/0, loom_buffer_view_result(view_op),
      nullptr, 0, indices, IREE_ARRAYSIZE(indices), 0, 0,
      loom_type_scalar(LOOM_SCALAR_TYPE_I32), LOOM_LOCATION_UNKNOWN, &load_op));

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {};
  ASSERT_TRUE(BuildPlan(&facts, load_op, &plan, &diagnostic));
  EXPECT_EQ(plan.root_value_id, buffer);
  EXPECT_EQ(plan.static_byte_offset, 64);
  EXPECT_EQ(plan.dynamic_view_base_value_id, loom_index_sub_result(base_op));
  ASSERT_EQ(plan.dynamic_term_count, 1u);
  EXPECT_EQ(plan.dynamic_terms[0].index, offset);
  EXPECT_EQ(plan.dynamic_terms[0].byte_stride, -1);
  EXPECT_EQ(plan.dynamic_terms[0].byte_shift,
            LOOM_LOW_SOURCE_MEMORY_ACCESS_BYTE_SHIFT_NONE);
}

TEST_F(SourceMemoryPlanTest, PotentiallyWrappingViewBaseRetainsCompleteOrigin) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t offset = DefineOffsetArg();
  const loom_value_id_t end =
      loom_index_constant_result(BuildOffsetConstant(64));
  loom_op_t* base_op = nullptr;
  IREE_ASSERT_OK(loom_index_sub_build(&builder_, end, offset,
                                      loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET),
                                      LOOM_LOCATION_UNKNOWN, &base_op));
  const loom_value_id_t origin = loom_index_sub_result(base_op);
  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(
      &builder_, buffer, origin,
      ViewType1D(LOOM_SCALAR_TYPE_I32, 1, BuildDenseLayout()),
      LOOM_LOCATION_UNKNOWN, &view_op));
  int64_t indices[] = {0};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_view_load_build(
      &builder_, 0, /*instance_flags=*/0, loom_buffer_view_result(view_op),
      nullptr, 0, indices, IREE_ARRAYSIZE(indices), 0, 0,
      loom_type_scalar(LOOM_SCALAR_TYPE_I32), LOOM_LOCATION_UNKNOWN, &load_op));

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {};
  ASSERT_TRUE(BuildPlan(&facts, load_op, &plan, &diagnostic));
  EXPECT_EQ(plan.root_value_id, buffer);
  EXPECT_EQ(plan.static_byte_offset, 0);
  EXPECT_EQ(plan.static_view_base_byte_offset, 0);
  EXPECT_EQ(plan.dynamic_view_base_value_id, origin);
  EXPECT_EQ(plan.dynamic_view_base_value_static_byte_offset, 0);
  ASSERT_EQ(plan.dynamic_term_count, 1u);
  EXPECT_EQ(plan.dynamic_view_base_term_count, 1u);
  EXPECT_EQ(plan.dynamic_terms[0].index, origin);
  EXPECT_EQ(plan.dynamic_terms[0].byte_stride, 1);
  EXPECT_EQ(plan.dynamic_terms[0].byte_shift, 0u);
}

TEST_F(SourceMemoryPlanTest, RetreatingViewBaseRetainsCompleteOrigin) {
  const loom_value_id_t buffer = DefineBufferArg();
  const loom_value_id_t input = BuildIndexAssumeRange(DefineIndexArg(), 4, 64);
  const loom_type_t offset_type = loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET);
  loom_op_t* cast_op = nullptr;
  IREE_ASSERT_OK(loom_index_cast_build(
      &builder_, input, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX), offset_type,
      LOOM_LOCATION_UNKNOWN, &cast_op));
  const loom_value_id_t retreat =
      loom_index_constant_result(BuildOffsetConstant(4));
  loom_op_t* origin_op = nullptr;
  IREE_ASSERT_OK(
      loom_index_sub_build(&builder_, loom_index_cast_result(cast_op), retreat,
                           offset_type, LOOM_LOCATION_UNKNOWN, &origin_op));
  const loom_value_id_t origin = loom_index_sub_result(origin_op);
  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(
      &builder_, buffer, origin,
      ViewType1D(LOOM_SCALAR_TYPE_I32, 1, BuildDenseLayout()),
      LOOM_LOCATION_UNKNOWN, &view_op));
  int64_t indices[] = {0};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_view_load_build(
      &builder_, 0, 0, loom_buffer_view_result(view_op), nullptr, 0, indices,
      IREE_ARRAYSIZE(indices), 0, 0, loom_type_scalar(LOOM_SCALAR_TYPE_I32),
      LOOM_LOCATION_UNKNOWN, &load_op));

  loom_value_fact_table_t facts = {};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {};
  ASSERT_TRUE(BuildPlan(&facts, load_op, &plan, &diagnostic));
  EXPECT_EQ(plan.root_value_id, buffer);
  EXPECT_EQ(plan.base_view_value_id, loom_buffer_view_result(view_op));
  EXPECT_EQ(plan.static_byte_offset, 0);
  EXPECT_EQ(plan.static_view_base_byte_offset, 0);
  EXPECT_EQ(plan.dynamic_view_base_value_id, origin);
  EXPECT_EQ(plan.dynamic_view_base_value_static_byte_offset, 0);
  ASSERT_EQ(plan.dynamic_term_count, 1u);
  EXPECT_EQ(plan.dynamic_view_base_term_count, 1u);
  EXPECT_EQ(plan.dynamic_terms[0].index, origin);
  EXPECT_EQ(plan.dynamic_terms[0].byte_stride, 1);
  EXPECT_EQ(plan.dynamic_terms[0].byte_facts.range_lo, 0);
  EXPECT_EQ(plan.dynamic_terms[0].byte_facts.range_hi, 60);
}

TEST_F(SourceMemoryPlanTest,
       TypedAndRawLoadsPreserveConstrainedAffinePositionWithStaticSuffix) {
  loom_value_id_t buffer = DefineBufferArg();
  loom_value_id_t base = DefineIndexArg();
  loom_value_id_t local = DefineIndexArg();
  loom_value_id_t layout = BuildDenseLayout();
  loom_op_t* sum_op = nullptr;
  IREE_ASSERT_OK(loom_index_add_build(&builder_, base, local,
                                      loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
                                      LOOM_LOCATION_UNKNOWN, &sum_op));
  const loom_value_id_t bounded_sum =
      BuildIndexAssumeRange(loom_index_add_result(sum_op), 0, 1023);
  const loom_value_id_t byte_stride =
      loom_index_constant_result(BuildOffsetConstant(4));
  loom_op_t* byte_offset_op = nullptr;
  IREE_ASSERT_OK(
      loom_index_scale_build(&builder_, bounded_sum, byte_stride,
                             loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET),
                             LOOM_LOCATION_UNKNOWN, &byte_offset_op));
  const loom_value_id_t byte_offset = loom_index_scale_result(byte_offset_op);
  const loom_value_id_t header =
      loom_index_constant_result(BuildOffsetConstant(16));
  loom_op_t* payload_offset_op = nullptr;
  IREE_ASSERT_OK(loom_index_add_build(
      &builder_, byte_offset, header, loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET),
      LOOM_LOCATION_UNKNOWN, &payload_offset_op));
  const loom_value_id_t payload_offset =
      loom_index_add_result(payload_offset_op);

  loom_op_t* raw_load = nullptr;
  IREE_ASSERT_OK(loom_buffer_load_i8_u_build(&builder_, buffer, payload_offset,
                                             LOOM_LOCATION_UNKNOWN, &raw_load));
  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(
      loom_buffer_view_build(&builder_, buffer, payload_offset,
                             ViewType1D(LOOM_SCALAR_TYPE_I32, 1, layout),
                             LOOM_LOCATION_UNKNOWN, &view_op));
  int64_t static_indices[] = {0};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_view_load_build(
      &builder_, 0, /*instance_flags=*/0, loom_buffer_view_result(view_op),
      nullptr, 0, static_indices, IREE_ARRAYSIZE(static_indices), 0, 0,
      loom_type_scalar(LOOM_SCALAR_TYPE_I32), LOOM_LOCATION_UNKNOWN, &load_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  for (const loom_op_t* op : {load_op, raw_load}) {
    ASSERT_TRUE(BuildPlan(&facts, op, &plan, &diagnostic));
    EXPECT_EQ(plan.static_byte_offset, 16);
    EXPECT_EQ(plan.view_displacement_mask, op == raw_load ? (16 | 4) : 0);
    EXPECT_EQ(plan.dynamic_view_base_value_id, byte_offset);
    EXPECT_EQ(plan.dynamic_view_base_value_static_byte_offset, 0);
    ASSERT_EQ(plan.dynamic_term_count, 2u);
    EXPECT_EQ(plan.dynamic_view_base_term_count, 2u);
    EXPECT_EQ(plan.dynamic_terms[0].index, base);
    EXPECT_EQ(plan.dynamic_terms[0].byte_stride, 4);
    EXPECT_EQ(plan.dynamic_terms[1].index, local);
    EXPECT_EQ(plan.dynamic_terms[1].byte_stride, 4);
    EXPECT_FALSE(loom_low_source_memory_dynamic_term_fits_unsigned_bit_count(
        &plan.dynamic_terms[0], 13));
    EXPECT_FALSE(loom_low_source_memory_dynamic_term_fits_unsigned_bit_count(
        &plan.dynamic_terms[1], 13));
    EXPECT_EQ(plan.dynamic_realization_count, 0u);
    EXPECT_EQ(plan.dynamic_view_base_byte_facts.range_lo, 0);
    EXPECT_EQ(plan.dynamic_view_base_byte_facts.range_hi, 4092);
    const loom_value_facts_t offset_facts =
        loom_low_source_memory_dynamic_offset_facts(&plan,
                                                    plan.static_byte_offset);
    EXPECT_EQ(offset_facts.range_lo, 16);
    EXPECT_EQ(offset_facts.range_hi, 4108);
    EXPECT_EQ(offset_facts.known_divisor, 4);
    const loom_value_facts_t base_facts =
        loom_low_source_memory_dynamic_offset_facts(&plan, 0);
    EXPECT_EQ(base_facts.range_lo, 0);
    EXPECT_EQ(base_facts.range_hi, 4092);
    EXPECT_EQ(base_facts.known_divisor, 4);
    EXPECT_TRUE(loom_low_source_memory_dynamic_offset_fits_unsigned_bit_count(
        &plan, plan.static_byte_offset, 13));
  }
}

TEST_F(SourceMemoryPlanTest,
       DynamicDenseLoadRetainsUnsignedCastOfLoadedI32Base) {
  loom_value_id_t buffer = DefineBufferArg();
  loom_value_id_t layout = BuildDenseLayout();
  loom_value_id_t zero = loom_index_constant_result(BuildOffsetConstant(0));

  loom_op_t* header_view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(
      &builder_, buffer, zero, ViewType1D(LOOM_SCALAR_TYPE_I32, 8, layout),
      LOOM_LOCATION_UNKNOWN, &header_view_op));
  int64_t header_indices[] = {7};
  loom_op_t* base_load_op = nullptr;
  IREE_ASSERT_OK(loom_view_load_build(&builder_, 0, /*instance_flags=*/0,
                                      loom_buffer_view_result(header_view_op),
                                      nullptr, 0, header_indices,
                                      IREE_ARRAYSIZE(header_indices), 0, 0,
                                      loom_type_scalar(LOOM_SCALAR_TYPE_I32),
                                      LOOM_LOCATION_UNKNOWN, &base_load_op));
  loom_op_t* base_cast_op = nullptr;
  IREE_ASSERT_OK(
      loom_index_cast_build(&builder_, loom_view_load_result(base_load_op),
                            loom_type_scalar(LOOM_SCALAR_TYPE_I32),
                            loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET),
                            LOOM_LOCATION_UNKNOWN, &base_cast_op));

  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(
      &builder_, buffer, loom_index_cast_result(base_cast_op),
      ViewType1D(LOOM_SCALAR_TYPE_I32, 4, layout), LOOM_LOCATION_UNKNOWN,
      &view_op));
  int64_t static_indices[] = {2};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_view_load_build(
      &builder_, 0, /*instance_flags=*/0, loom_buffer_view_result(view_op),
      nullptr, 0, static_indices, IREE_ARRAYSIZE(static_indices), 0, 0,
      loom_type_scalar(LOOM_SCALAR_TYPE_I32), LOOM_LOCATION_UNKNOWN, &load_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  ASSERT_TRUE(BuildPlan(&facts, load_op, &plan, &diagnostic));
  EXPECT_EQ(plan.static_byte_offset, 8);
  EXPECT_EQ(plan.static_view_base_byte_offset, 0);
  EXPECT_EQ(plan.dynamic_view_base_value_id,
            loom_index_cast_result(base_cast_op));
  EXPECT_EQ(plan.dynamic_view_base_value_static_byte_offset, 0);
  ASSERT_EQ(plan.dynamic_term_count, 1u);
  EXPECT_EQ(plan.dynamic_view_base_term_count, 1u);
  // The loaded signed word and its unsigned byte offset can differ by 2^32.
  // Canonical address terms retain the cast that establishes that value.
  EXPECT_EQ(plan.dynamic_terms[0].index, loom_index_cast_result(base_cast_op));
  EXPECT_EQ(plan.dynamic_terms[0].axis,
            LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_AXIS_NONE);
  EXPECT_EQ(plan.dynamic_terms[0].byte_stride, 1);
  EXPECT_EQ(plan.dynamic_terms[0].byte_shift, 0u);
  EXPECT_EQ(plan.dynamic_terms[0].byte_facts.range_lo, 0);
  EXPECT_EQ(plan.dynamic_terms[0].byte_facts.range_hi, UINT32_MAX);
}

TEST_F(SourceMemoryPlanTest, StaticOffsetCombinesWithRootAlignment) {
  loom_value_id_t buffer = BuildAligned(DefineBufferArg(), 16);
  loom_value_id_t layout = BuildDenseLayout();
  loom_value_id_t base_offset =
      loom_index_constant_result(BuildOffsetConstant(8));

  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, base_offset,
                                        ViewType1D(32, layout),
                                        LOOM_LOCATION_UNKNOWN, &view_op));
  int64_t static_indices[] = {1};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_view_load_build(
      &builder_, 0, /*instance_flags=*/0, loom_buffer_view_result(view_op),
      nullptr, 0, static_indices, IREE_ARRAYSIZE(static_indices), 0, 0,
      loom_type_scalar(LOOM_SCALAR_TYPE_F32), LOOM_LOCATION_UNKNOWN, &load_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  ASSERT_TRUE(BuildPlan(&facts, load_op, &plan, &diagnostic));
  EXPECT_EQ(plan.root_minimum_alignment, 16u);
  EXPECT_EQ(plan.static_byte_offset, 12);
  EXPECT_EQ(plan.static_view_base_byte_offset, 8);
  EXPECT_EQ(plan.dynamic_view_base_value_id, LOOM_VALUE_ID_INVALID);
  EXPECT_EQ(plan.minimum_alignment, 4u);
}

TEST_F(SourceMemoryPlanTest, ExternalBufferArgHasNoComparableAliasScope) {
  loom_value_id_t buffer = DefineBufferArg();
  loom_value_id_t layout = BuildDenseLayout();
  loom_value_id_t base_offset =
      loom_index_constant_result(BuildOffsetConstant(16));

  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, base_offset,
                                        ViewType1D(32, layout),
                                        LOOM_LOCATION_UNKNOWN, &view_op));
  int64_t static_indices[] = {3};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_vector_load_build(
      &builder_, 0, /*instance_flags=*/0, loom_buffer_view_result(view_op),
      nullptr, 0, static_indices, IREE_ARRAYSIZE(static_indices), 0, 0,
      VectorType1D(4), LOOM_LOCATION_UNKNOWN, &load_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  ASSERT_TRUE(BuildPlan(&facts, load_op, &plan, &diagnostic));
  EXPECT_EQ(plan.root_value_id, buffer);
  EXPECT_EQ(plan.alias_scope_id, LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE);

  loom_low_byte_interval_t interval = {};
  loom_low_memory_access_summary_t summary = {};
  loom_low_source_memory_access_plan_make_summary(&plan, &interval, &summary);
  EXPECT_FALSE(iree_any_bit_set(summary.precision_flags,
                                LOOM_LOW_MEMORY_ACCESS_PRECISION_ROOT));
  EXPECT_FALSE(
      iree_any_bit_set(summary.precision_flags,
                       LOOM_LOW_MEMORY_ACCESS_PRECISION_STRIDED_INTERVAL));
  EXPECT_EQ(summary.alias_root_id, LOOM_LOW_MEMORY_ALIAS_ID_NONE);
}

TEST_F(SourceMemoryPlanTest, NoaliasBufferArgFeedsComparableAliasScope) {
  loom_value_id_t buffer = BuildNoalias(DefineBufferArg());
  loom_value_id_t layout = BuildDenseLayout();
  loom_value_id_t base_offset =
      loom_index_constant_result(BuildOffsetConstant(16));

  loom_op_t* view_op = nullptr;
  IREE_ASSERT_OK(loom_buffer_view_build(&builder_, buffer, base_offset,
                                        ViewType1D(32, layout),
                                        LOOM_LOCATION_UNKNOWN, &view_op));
  int64_t static_indices[] = {3};
  loom_op_t* load_op = nullptr;
  IREE_ASSERT_OK(loom_vector_load_build(
      &builder_, 0, /*instance_flags=*/0, loom_buffer_view_result(view_op),
      nullptr, 0, static_indices, IREE_ARRAYSIZE(static_indices), 0, 0,
      VectorType1D(4), LOOM_LOCATION_UNKNOWN, &load_op));

  loom_value_fact_table_t facts = {0};
  ComputeFacts(&facts);
  loom_low_source_memory_access_plan_t plan = {};
  loom_low_source_memory_access_diagnostic_t diagnostic = {0};
  ASSERT_TRUE(BuildPlan(&facts, load_op, &plan, &diagnostic));
  EXPECT_NE(plan.alias_scope_id, LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE);

  loom_low_byte_interval_t interval = {};
  loom_low_memory_access_summary_t summary = {};
  loom_low_source_memory_access_plan_make_summary(&plan, &interval, &summary);
  EXPECT_TRUE(iree_any_bit_set(summary.precision_flags,
                               LOOM_LOW_MEMORY_ACCESS_PRECISION_ROOT));
  EXPECT_EQ(summary.alias_root_id, plan.alias_scope_id);
}

TEST_F(SourceMemoryPlanTest, SummaryCapturesStridedPacketSlot) {
  loom_low_source_memory_access_plan_t plan = {
      .operation_kind = LOOM_LOW_SOURCE_MEMORY_OPERATION_STORE,
      .memory_space = LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP,
      .alias_type = LOOM_SCALAR_TYPE_F16,
      .alias_scope_id = 7,
      .element_byte_count = 2,
      .vector_lane_count = 8,
      .vector_lane_byte_stride = 2,
      .static_byte_offset = 16,
      .dynamic_term_count = 1,
  };
  plan.dynamic_terms[0].byte_stride = 64;
  plan.dynamic_terms[0].byte_facts = loom_value_facts_exact_i64(0);

  loom_low_byte_interval_t interval = {};
  loom_low_memory_access_summary_t summary = {};
  loom_low_source_memory_access_plan_make_summary(&plan, &interval, &summary);
  EXPECT_EQ(summary.alias_type, LOOM_SCALAR_TYPE_F16);
  EXPECT_TRUE(
      iree_any_bit_set(summary.precision_flags,
                       LOOM_LOW_MEMORY_ACCESS_PRECISION_STRIDED_INTERVAL));
  EXPECT_EQ(summary.strided_interval.stride_bytes, 64u);
  EXPECT_EQ(summary.strided_interval.begin_bytes, 16u);
  EXPECT_EQ(summary.strided_interval.end_bytes, 32u);

  ASSERT_TRUE(
      loom_low_source_memory_access_plan_include_root_byte_offset(&plan, 280));
  loom_low_byte_interval_t placed_interval = {};
  loom_low_memory_access_summary_t placed_summary = {};
  loom_low_source_memory_access_plan_make_summary(&plan, &placed_interval,
                                                  &placed_summary);
  EXPECT_EQ(placed_interval.begin_facts.range_lo, 16);
  EXPECT_EQ(placed_interval.end_facts.range_hi, 32);
  EXPECT_EQ(placed_summary.strided_interval.begin_bytes, 16u);
  EXPECT_EQ(placed_summary.strided_interval.end_bytes, 32u);

  plan.static_byte_offset = plan.physical_root_byte_offset;
  loom_low_byte_interval_t preceding_interval = {};
  loom_low_memory_access_summary_t preceding_summary = {};
  loom_low_source_memory_access_plan_make_summary(&plan, &preceding_interval,
                                                  &preceding_summary);
  EXPECT_FALSE(loom_low_memory_access_summaries_may_alias(
      &preceding_summary, &summary, LOOM_LOW_MEMORY_COMPARISON_INDEPENDENT));
}

TEST(SourceMemoryPlan, SummaryRetainsAtomicObservationSemantics) {
  const loom_low_source_memory_operation_kind_t atomic_observations[] = {
      LOOM_LOW_SOURCE_MEMORY_OPERATION_ATOMIC_LOAD,
      LOOM_LOW_SOURCE_MEMORY_OPERATION_ATOMIC_STORE,
  };
  for (const auto operation_kind : atomic_observations) {
    loom_low_source_memory_access_plan_t plan = {
        .operation_kind = operation_kind,
    };
    loom_low_byte_interval_t interval = {};
    loom_low_memory_access_summary_t summary = {};
    loom_low_source_memory_access_plan_make_summary(&plan, &interval, &summary);
    EXPECT_EQ(summary.source_flags,
              LOOM_LOW_MEMORY_ACCESS_SOURCE_FLAG_ATOMIC_OBSERVATION);
  }

  const loom_low_source_memory_operation_kind_t non_observations[] = {
      LOOM_LOW_SOURCE_MEMORY_OPERATION_LOAD,
      LOOM_LOW_SOURCE_MEMORY_OPERATION_STORE,
      LOOM_LOW_SOURCE_MEMORY_OPERATION_ATOMIC_RMW,
      LOOM_LOW_SOURCE_MEMORY_OPERATION_ATOMIC_CMPXCHG,
  };
  for (const auto operation_kind : non_observations) {
    loom_low_source_memory_access_plan_t plan = {
        .operation_kind = operation_kind,
    };
    loom_low_byte_interval_t interval = {};
    loom_low_memory_access_summary_t summary = {};
    loom_low_source_memory_access_plan_make_summary(&plan, &interval, &summary);
    EXPECT_EQ(summary.source_flags, 0);
  }
}

TEST(SourceMemoryPlan, DynamicPacketOffsetsPreserveDivisibility) {
  loom_low_source_memory_access_plan_t plan = {
      .operation_kind = LOOM_LOW_SOURCE_MEMORY_OPERATION_LOAD,
      .memory_space = LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL,
      .alias_scope_id = LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE,
      .element_byte_count = 4,
      .vector_lane_count = 4,
      .vector_lane_byte_stride = 4,
      .dynamic_term_count = 1,
  };
  plan.dynamic_terms[0].byte_stride = 16;
  plan.dynamic_terms[0].byte_facts = loom_value_facts_make(16, 64, 16);

  const loom_value_facts_t offset =
      loom_low_source_memory_dynamic_offset_facts(&plan, 0);
  EXPECT_EQ(offset.range_lo, 16);
  EXPECT_EQ(offset.range_hi, 64);
  EXPECT_EQ(offset.known_divisor, 16);

  loom_low_byte_interval_t interval = {};
  loom_low_memory_access_summary_t summary = {};
  loom_low_source_memory_access_plan_make_summary(&plan, &interval, &summary);
  ASSERT_EQ(summary.byte_interval, &interval);
  EXPECT_EQ(interval.begin_facts.range_lo, 16);
  EXPECT_EQ(interval.begin_facts.range_hi, 64);
  EXPECT_EQ(interval.begin_facts.known_divisor, 16);
  EXPECT_EQ(interval.end_facts.range_lo, 32);
  EXPECT_EQ(interval.end_facts.range_hi, 80);
  EXPECT_EQ(interval.end_facts.known_divisor, 16);

  // A scalar packet in the same slot has a less aligned exclusive end.
  plan.vector_lane_count = 1;
  loom_low_source_memory_access_plan_make_summary(&plan, &interval, &summary);
  EXPECT_EQ(interval.begin_facts.known_divisor, 16);
  EXPECT_EQ(interval.end_facts.range_lo, 20);
  EXPECT_EQ(interval.end_facts.range_hi, 68);
  EXPECT_EQ(interval.end_facts.known_divisor, 4);
}

TEST(SourceMemoryComponentTest, RetainedComponentConvertsExactCoordinateUnits) {
  loom_low_source_memory_dynamic_term_t term = {
      .byte_stride = 4,
  };
  loom_low_source_memory_access_plan_t access = {
      .retained_component = {&term, 0b1010},
  };
  EXPECT_EQ(loom_low_source_memory_access_retained_component(&access, 0, 1),
            &access.retained_component);
  EXPECT_EQ(loom_low_source_memory_access_retained_component(&access, 0, 4),
            &access.retained_component);
  EXPECT_EQ(loom_low_source_memory_access_retained_component(&access, 0, 8),
            nullptr);
  term.byte_stride = -4;
  EXPECT_EQ(loom_low_source_memory_access_retained_component(&access, 0, 4),
            &access.retained_component);
}

TEST(SourceMemoryComponentTest, MaterializedPrefixCannotOverlapComponent) {
  loom_low_source_memory_dynamic_term_t term = {.byte_stride = 4};
  loom_low_source_memory_access_plan_t access = {
      .retained_component = {&term, 0b1010},
  };
  EXPECT_EQ(loom_low_source_memory_access_retained_component(&access, 1, 1),
            &access.retained_component);
  EXPECT_EQ(loom_low_source_memory_access_retained_component(&access, 2, 1),
            nullptr);
  access.retained_component = {};
  EXPECT_EQ(loom_low_source_memory_access_retained_component(&access, 0, 1),
            nullptr);
}

}  // namespace
}  // namespace loom
