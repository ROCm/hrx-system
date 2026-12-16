// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/spirv/profile.h"

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/target/arch/spirv/cooperative_properties.h"
#include "loom/target/arch/spirv/records/target_records.h"
#include "loom/target/facts_builder.h"

namespace loom {
namespace {

TEST(SpirvTargetProfileTest, PreservesStructuredProfileFacts) {
  const loom_target_bundle_t target_bundle = {};
  const loom_spirv_cooperative_property_set_t cooperative_properties = {};
  loom_spirv_target_profile_t profile = {};

  loom_spirv_target_profile_initialize(&target_bundle, 0, {},
                                       &cooperative_properties, &profile);

  EXPECT_EQ(loom_spirv_target_profile_cast(&profile.base), &profile);
  EXPECT_EQ(loom_target_profile_bundle(&profile.base), &target_bundle);
  EXPECT_EQ(profile.cooperative_properties, &cooperative_properties);
}

TEST(SpirvTargetProfileTest, ProjectsOwnedCooperativePropertyFacts) {
  char matrix_name[] = "profile.matrix";
  loom_spirv_cooperative_matrix_property_t matrix_property = {
      .name = iree_make_cstring_view(matrix_name),
      .required_feature_bits = LOOM_SPIRV_FEATURE_COOPERATIVE_MATRIX_KHR,
      .m_size = 16,
      .n_size = 16,
      .k_size = 16,
  };
  const loom_spirv_cooperative_property_span_t matrix_span = {
      .shape_key = loom_spirv_cooperative_matrix_shape_key(16, 16, 16),
      .start = 0,
      .count = 1,
  };
  char vector_name[] = "profile.vector";
  loom_spirv_cooperative_vector_property_t vector_property = {
      .name = iree_make_cstring_view(vector_name),
      .required_feature_bits = LOOM_SPIRV_FEATURE_COOPERATIVE_VECTOR_NV,
      .m_size = 32,
      .k_size = 32,
  };
  const loom_spirv_cooperative_property_span_t vector_span = {
      .shape_key = (UINT64_C(32) << 16) | 32,
      .start = 0,
      .count = 1,
  };
  const loom_spirv_cooperative_property_set_t cooperative_properties = {
      .feature_bits = LOOM_SPIRV_FEATURE_COOPERATIVE_MATRIX_KHR |
                      LOOM_SPIRV_FEATURE_COOPERATIVE_VECTOR_NV,
      .matrix_properties = &matrix_property,
      .matrix_property_count = 1,
      .matrix_shape_spans = &matrix_span,
      .matrix_shape_span_count = 1,
      .vector_properties = &vector_property,
      .vector_property_count = 1,
      .vector_shape_spans = &vector_span,
      .vector_shape_span_count = 1,
  };
  loom_spirv_target_profile_t profile = {};
  loom_spirv_target_profile_initialize(&loom_spirv_low_target_bundle_vulkan1_3,
                                       0, {}, &cooperative_properties,
                                       &profile);

  iree_arena_block_pool_t block_pool;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &block_pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool, &arena);

  loom_target_facts_t* base_facts = nullptr;
  IREE_ASSERT_OK(
      loom_target_profile_project_facts(&profile.base, &arena, &base_facts));
  const loom_spirv_target_facts_t* facts =
      loom_spirv_target_facts_cast(base_facts);
  ASSERT_NE(facts, nullptr);
  EXPECT_EQ(facts->base.selector, LOOM_SPIRV_TARGET_KIND_VULKAN1_3);
  EXPECT_NE(facts->base.storage.bundle.snapshot,
            profile.base.target_bundle->snapshot);
  ASSERT_EQ(facts->cooperative_properties.matrix_property_count, 1);
  ASSERT_EQ(facts->cooperative_properties.vector_property_count, 1);
  EXPECT_NE(facts->cooperative_properties.matrix_properties, &matrix_property);
  EXPECT_NE(facts->cooperative_properties.matrix_shape_spans, &matrix_span);
  EXPECT_NE(facts->cooperative_properties.vector_properties, &vector_property);
  EXPECT_NE(facts->cooperative_properties.vector_shape_spans, &vector_span);
  EXPECT_NE(facts->cooperative_properties.matrix_properties[0].name.data,
            matrix_name);
  EXPECT_NE(facts->cooperative_properties.vector_properties[0].name.data,
            vector_name);

  matrix_name[0] = 'x';
  matrix_property.m_size = 8;
  vector_name[0] = 'x';
  vector_property.m_size = 8;
  EXPECT_TRUE(iree_string_view_equal(
      facts->cooperative_properties.matrix_properties[0].name,
      IREE_SV("profile.matrix")));
  EXPECT_EQ(facts->cooperative_properties.matrix_properties[0].m_size, 16);
  EXPECT_TRUE(iree_string_view_equal(
      facts->cooperative_properties.vector_properties[0].name,
      IREE_SV("profile.vector")));
  EXPECT_EQ(facts->cooperative_properties.vector_properties[0].m_size, 32);

  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&block_pool);
}

TEST(SpirvTargetProfileTest, ExactProfilesPreserveSubgroupCapabilities) {
  loom_spirv_target_profile_t first = {};
  loom_spirv_target_profile_initialize(&loom_spirv_low_target_bundle_vulkan1_3,
                                       0, {}, nullptr, &first);
  uint32_t loom_spirv_subgroup_properties_t::* const fields[] = {
      &loom_spirv_subgroup_properties_t::default_size,
      &loom_spirv_subgroup_properties_t::minimum_size,
      &loom_spirv_subgroup_properties_t::maximum_size,
      &loom_spirv_subgroup_properties_t::maximum_workgroup_subgroup_count,
  };
  for (auto field : fields) {
    auto second = first;
    EXPECT_TRUE(loom_target_profile_equal(&first.base, &second.base));
    second.subgroup.*field = 32;
    EXPECT_FALSE(loom_target_profile_equal(&first.base, &second.base));
  }
}

TEST(SpirvTargetProfileTest, ExactProfilesPreserveOwnedCooperativeRows) {
  iree_host_size_t matrix_count = 0, vector_count = 0;
  const auto* matrix_rows =
      loom_spirv_cooperative_matrix_model_properties(&matrix_count);
  const auto* vector_rows =
      loom_spirv_cooperative_vector_model_properties(&vector_count);
  ASSERT_GT(matrix_count, 0u);
  ASSERT_GT(vector_count, 0u);
  const auto matrix = matrix_rows[0];
  const auto vector = vector_rows[0];
  const auto feature_bits =
      matrix.required_feature_bits | vector.required_feature_bits;
  loom_spirv_cooperative_property_storage_t storage = {};
  IREE_ASSERT_OK(loom_spirv_cooperative_property_storage_initialize(
      feature_bits, &matrix, 1, &vector, 1, iree_allocator_system(), &storage));
  auto other_matrix = matrix;
  auto other_vector = vector;
  auto other_feature_bits = feature_bits;
  iree_host_size_t other_matrix_count = 1, other_vector_count = 1;
  loom_spirv_target_profile_t first = {};
  loom_spirv_target_profile_initialize(&loom_spirv_low_target_bundle_vulkan1_3,
                                       0, {}, &storage.set, &first);
  // Shape spans are producer-derived: rebuild them from valid rows instead of
  // manufacturing an inconsistent index just to change a comparison field.
  auto compare = [&](bool equal) {
    loom_spirv_cooperative_property_storage_t other_storage = {};
    IREE_ASSERT_OK(loom_spirv_cooperative_property_storage_initialize(
        other_feature_bits, &other_matrix, other_matrix_count, &other_vector,
        other_vector_count, iree_allocator_system(), &other_storage));
    auto second = first;
    second.cooperative_properties = &other_storage.set;
    EXPECT_EQ(loom_target_profile_equal(&first.base, &second.base), equal);
    EXPECT_EQ(loom_target_profile_equal(&second.base, &first.base), equal);
    loom_spirv_cooperative_property_storage_deinitialize(
        &other_storage, iree_allocator_system());
  };
  compare(true);
#define DIFFERENT(field, value)  \
  do {                           \
    SCOPED_TRACE(#field);        \
    const auto original = field; \
    field = value;               \
    compare(false);              \
    field = original;            \
  } while (false)
  DIFFERENT(other_matrix.name, IREE_SV("matrix"));
  DIFFERENT(other_matrix.required_feature_bits, 0);
  DIFFERENT(other_matrix.m_size, matrix.m_size * 2);
  DIFFERENT(other_matrix.n_size, matrix.n_size * 2);
  DIFFERENT(other_matrix.k_size, matrix.k_size * 2);
#define SCALAR(field)                                  \
  DIFFERENT(field, field == LOOM_SPIRV_SCALAR_TYPE_F16 \
                       ? LOOM_SPIRV_SCALAR_TYPE_F32    \
                       : LOOM_SPIRV_SCALAR_TYPE_F16)
  SCALAR(other_matrix.lhs_type);
  SCALAR(other_matrix.rhs_type);
  SCALAR(other_matrix.accumulator_type);
  SCALAR(other_matrix.result_type);
#undef SCALAR
  DIFFERENT(other_matrix.scope, matrix.scope == LOOM_SPIRV_SCOPE_SUBGROUP
                                    ? LOOM_SPIRV_SCOPE_WORKGROUP
                                    : LOOM_SPIRV_SCOPE_SUBGROUP);
  DIFFERENT(
      other_matrix.layout_flags,
      matrix.layout_flags ^ LOOM_SPIRV_COOPERATIVE_MATRIX_LAYOUT_ROW_MAJOR_BIT);
  DIFFERENT(
      other_matrix.storage_class_flags,
      matrix.storage_class_flags ^ LOOM_SPIRV_STORAGE_CLASS_BIT_WORKGROUP);
  DIFFERENT(other_matrix.operand_flags,
            matrix.operand_flags ^
                LOOM_SPIRV_COOPERATIVE_MATRIX_OPERAND_SATURATING_ACCUMULATION);
  DIFFERENT(other_matrix.mul_add_descriptor_ref, 0);
  DIFFERENT(other_vector.name, IREE_SV("vector"));
  DIFFERENT(other_vector.required_feature_bits, 0);
  DIFFERENT(other_vector.m_size, vector.m_size * 2);
  DIFFERENT(other_vector.k_size, vector.k_size * 2);
#define COMPONENT(field)                                         \
  DIFFERENT(field, field == LOOM_SPIRV_COMPONENT_TYPE_FLOAT16_NV \
                       ? LOOM_SPIRV_COMPONENT_TYPE_FLOAT32_NV    \
                       : LOOM_SPIRV_COMPONENT_TYPE_FLOAT16_NV)
  COMPONENT(other_vector.input_type);
  COMPONENT(other_vector.input_interpretation);
  COMPONENT(other_vector.matrix_interpretation);
  COMPONENT(other_vector.bias_interpretation);
  COMPONENT(other_vector.result_type);
#undef COMPONENT
  DIFFERENT(other_vector.matrix_layout_flags,
            vector.matrix_layout_flags ^
                LOOM_SPIRV_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_BIT);
  DIFFERENT(
      other_vector.storage_class_flags,
      vector.storage_class_flags ^ LOOM_SPIRV_STORAGE_CLASS_BIT_WORKGROUP);
  DIFFERENT(other_vector.flags,
            vector.flags ^ LOOM_SPIRV_COOPERATIVE_VECTOR_FLAG_TRANSPOSE);
  DIFFERENT(other_feature_bits, 0);
  DIFFERENT(other_matrix_count, 0);
  DIFFERENT(other_vector_count, 0);
#undef DIFFERENT
  auto second = first;
  second.cooperative_properties = nullptr;
  EXPECT_FALSE(loom_target_profile_equal(&first.base, &second.base));
  loom_spirv_cooperative_property_storage_deinitialize(&storage,
                                                       iree_allocator_system());
}

TEST(SpirvTargetProfileTest, SelectsImmutableVulkanProfile) {
  const loom_spirv_target_profile_t* profile = nullptr;
  IREE_ASSERT_OK(
      loom_spirv_target_profile_select(IREE_SV("vulkan1.3+bda"), &profile));
  ASSERT_NE(profile, nullptr);
  EXPECT_EQ(profile->base.target_bundle,
            &loom_spirv_low_target_bundle_vulkan1_3);
  EXPECT_EQ(profile->cooperative_properties, nullptr);

  const loom_spirv_target_profile_t* repeated_profile = nullptr;
  IREE_ASSERT_OK(loom_spirv_target_profile_select(IREE_SV("vulkan1.3+bda"),
                                                  &repeated_profile));
  EXPECT_EQ(repeated_profile, profile);
  const loom_spirv_target_profile_t* glsl450 = nullptr;
  IREE_ASSERT_OK(loom_spirv_target_profile_select(
      IREE_SV("vulkan1.3+bda+glsl450"), &glsl450));
  EXPECT_TRUE(glsl450->requires_glsl450);
  EXPECT_FALSE(loom_target_profile_equal(&profile->base, &glsl450->base));

  iree_arena_block_pool_t pool;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&pool, &arena);
  loom_target_facts_t* general = nullptr;
  loom_target_facts_t* restricted = nullptr;
  IREE_ASSERT_OK(
      loom_target_profile_project_facts(&profile->base, &arena, &general));
  IREE_ASSERT_OK(
      loom_target_profile_project_facts(&glsl450->base, &arena, &restricted));
  EXPECT_TRUE(loom_target_facts_satisfy_specialization_requirement(restricted,
                                                                   general));
  EXPECT_FALSE(loom_target_facts_satisfy_specialization_requirement(
      general, restricted));
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&pool);
}

TEST(SpirvTargetProfileTest, PreservesExplicitZeroAndPresetValues) {
  loom_target_fact_field_set_t explicit_fields = 0;
  loom_target_fact_field_set_insert(&explicit_fields,
                                    LOOM_TARGET_FACT_FIELD_LINKAGE);
  loom_target_fact_field_set_insert(&explicit_fields,
                                    LOOM_TARGET_FACT_FIELD_INDEX_BITWIDTH);
  const loom_spirv_cooperative_property_set_t no_cooperative_properties = {};
  loom_spirv_target_profile_t profile = {};
  loom_spirv_target_profile_initialize(&loom_spirv_low_target_bundle_vulkan1_3,
                                       explicit_fields, {},
                                       &no_cooperative_properties, &profile);

  iree_arena_block_pool_t block_pool;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &block_pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool, &arena);
  loom_target_facts_t* facts = nullptr;
  IREE_ASSERT_OK(
      loom_target_profile_project_facts(&profile.base, &arena, &facts));
  EXPECT_EQ(facts->explicit_fields, explicit_fields);
  EXPECT_EQ(facts->storage.export_plan.linkage, LOOM_TARGET_LINKAGE_DEFAULT);
  EXPECT_EQ(facts->storage.snapshot.index_bitwidth, 32u);
  EXPECT_EQ(facts->storage.snapshot.maximum_index_bitwidth, 64u);
  EXPECT_FALSE(loom_target_facts_field_is_explicit(
      facts, LOOM_TARGET_FACT_FIELD_DEFAULT_POINTER_BITWIDTH));
  const auto* spirv_facts = loom_spirv_target_facts_cast(facts);
  ASSERT_NE(spirv_facts, nullptr);
  EXPECT_EQ(spirv_facts->cooperative_properties.matrix_property_count, 0u);
  EXPECT_EQ(spirv_facts->cooperative_properties.vector_property_count, 0u);

  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&block_pool);
}

TEST(SpirvTargetProfileTest, SelectsExplicitTypeAndAbiRequirements) {
  const loom_spirv_target_profile_t* profile = nullptr;
  IREE_ASSERT_OK(loom_spirv_target_profile_select(
      IREE_SV("vulkan1.3+bda+device-atomics"), &profile));
  EXPECT_EQ(profile->base.target_bundle->config->contract_feature_bits,
            LOOM_SPIRV_FEATURE_PROFILE_VULKAN_1_3_BDA |
                LOOM_SPIRV_FEATURE_VULKAN_MEMORY_MODEL_DEVICE_SCOPE |
                LOOM_SPIRV_FEATURE_STORAGE_BUFFER_INT64_ATOMICS);

  IREE_ASSERT_OK(loom_spirv_target_profile_select(
      IREE_SV("vulkan1.3+bda+extended-types"), &profile));
  EXPECT_TRUE(loom_target_fact_field_set_contains(
      profile->base.explicit_fields,
      LOOM_TARGET_FACT_FIELD_CONTRACT_FEATURE_BITS));
  EXPECT_TRUE(iree_all_bits_set(
      profile->base.target_bundle->config->contract_feature_bits,
      LOOM_SPIRV_FEATURE_PROFILE_VULKAN_1_3_BDA | LOOM_SPIRV_FEATURE_FLOAT16 |
          LOOM_SPIRV_FEATURE_FLOAT64 | LOOM_SPIRV_FEATURE_INT8 |
          LOOM_SPIRV_FEATURE_INT16 |
          LOOM_SPIRV_FEATURE_STORAGE_BUFFER_8BIT_ACCESS |
          LOOM_SPIRV_FEATURE_STORAGE_BUFFER_16BIT_ACCESS |
          LOOM_SPIRV_FEATURE_BFLOAT16_TYPE_KHR |
          LOOM_SPIRV_FEATURE_FLOAT32_DENORM_PRESERVE));

  IREE_ASSERT_OK(
      loom_spirv_target_profile_select(IREE_SV("vulkan1.3+bda+hal"), &profile));
  EXPECT_TRUE(loom_target_fact_field_set_contains(profile->base.explicit_fields,
                                                  LOOM_TARGET_FACT_FIELD_ABI));
  EXPECT_EQ(profile->base.target_bundle->export_plan->abi_kind,
            LOOM_TARGET_ABI_HAL_KERNEL);

  IREE_ASSERT_OK(loom_spirv_target_profile_select(
      IREE_SV("vulkan1.3+bda+subgroup32+ballot+hal"), &profile));
  EXPECT_TRUE(loom_target_fact_field_set_contains(
      profile->base.explicit_fields, LOOM_TARGET_FACT_FIELD_SUBGROUP_SIZE));
  EXPECT_TRUE(loom_target_fact_field_set_contains(
      profile->base.explicit_fields,
      LOOM_TARGET_FACT_FIELD_CONTRACT_FEATURE_BITS));
  EXPECT_TRUE(loom_target_fact_field_set_contains(profile->base.explicit_fields,
                                                  LOOM_TARGET_FACT_FIELD_ABI));
  EXPECT_EQ(profile->base.target_bundle->snapshot->subgroup_size, 32u);
  EXPECT_TRUE(iree_all_bits_set(
      profile->base.target_bundle->config->contract_feature_bits,
      LOOM_SPIRV_FEATURE_GROUP_NON_UNIFORM_BALLOT));
  EXPECT_EQ(profile->base.target_bundle->export_plan->abi_kind,
            LOOM_TARGET_ABI_HAL_KERNEL);
}

TEST(SpirvTargetProfileTest, SelectsSupportedSubgroupsPerRoot) {
  loom_target_snapshot_t snapshot =
      *loom_spirv_low_target_bundle_vulkan1_3.snapshot;
  snapshot.max_flat_workgroup_size = 4096;
  loom_target_bundle_t bundle = loom_spirv_low_target_bundle_vulkan1_3;
  bundle.snapshot = &snapshot;
  const loom_spirv_subgroup_properties_t subgroup = {
      .default_size = 64,
      .minimum_size = 1,
      .maximum_size = 128,
      .maximum_workgroup_subgroup_count = 16,
  };
  loom_spirv_target_profile_t profile = {};
  loom_spirv_target_profile_initialize(&bundle, 0, subgroup, nullptr, &profile);
  iree_arena_block_pool_t block_pool;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &block_pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool, &arena);
  loom_target_facts_t* available = nullptr;
  IREE_ASSERT_OK(
      loom_target_profile_project_facts(&profile.base, &arena, &available));
  EXPECT_EQ(available->storage.snapshot.subgroup_size, 0u);
  const loom_target_facts_t* preferred = nullptr;
  IREE_ASSERT_OK(loom_target_facts_builder_select_execution(available, &arena,
                                                            &preferred));
  EXPECT_EQ(preferred->storage.snapshot.subgroup_size, 64u);
  EXPECT_EQ(preferred->storage.snapshot.subgroup_partition,
            LOOM_TARGET_SUBGROUP_PARTITION_WORKGROUP_X_ALIGNED);
  EXPECT_EQ(preferred->storage.snapshot.max_flat_workgroup_size, 4096u);
  EXPECT_TRUE(loom_target_facts_field_is_explicit(
      preferred, LOOM_TARGET_FACT_FIELD_SUBGROUP_SIZE));

  const loom_target_facts_t* required_32 = nullptr;
  IREE_ASSERT_OK(loom_target_facts_builder_refine_subgroup_size(
      available, 32, &arena, &required_32));
  ASSERT_NE(required_32, nullptr);
  EXPECT_EQ(required_32->storage.snapshot.subgroup_size, 32u);
  EXPECT_EQ(required_32->storage.snapshot.max_flat_workgroup_size, 512u);
  EXPECT_TRUE(loom_target_facts_field_is_explicit(
      required_32, LOOM_TARGET_FACT_FIELD_SUBGROUP_SIZE));

  const loom_target_facts_t* incompatible = nullptr;
  IREE_ASSERT_OK(loom_target_facts_builder_refine_subgroup_size(
      preferred, 32, &arena, &incompatible));
  EXPECT_EQ(incompatible, nullptr);
  IREE_ASSERT_OK(loom_target_facts_builder_refine_subgroup_size(
      available, 256, &arena, &incompatible));
  EXPECT_EQ(incompatible, nullptr);

  for (uint32_t width = 1; width <= 256; width *= 2) {
    SCOPED_TRACE(width);
    snapshot.subgroup_size = width;
    snapshot.max_flat_workgroup_size = 0;
    loom_spirv_target_profile_t required_profile = {};
    loom_spirv_target_profile_initialize(
        &bundle, UINT64_C(1) << LOOM_TARGET_FACT_FIELD_SUBGROUP_SIZE, {},
        nullptr, &required_profile);
    loom_target_facts_t* requirement = nullptr;
    IREE_ASSERT_OK(loom_target_profile_project_facts(&required_profile.base,
                                                     &arena, &requirement));
    EXPECT_EQ(loom_target_facts_satisfy_specialization_requirement(available,
                                                                   requirement),
              width <= 128);
    EXPECT_EQ(loom_target_facts_satisfy_specialization_requirement(preferred,
                                                                   requirement),
              width == 64);
    if (width > 128) {
      continue;
    }
    loom_target_facts_t* constrained = nullptr;
    IREE_ASSERT_OK(
        loom_target_facts_builder_clone(available, &arena, &constrained));
    loom_target_facts_builder_apply_requirement(requirement, constrained);
    EXPECT_EQ(constrained->storage.snapshot.subgroup_size, width);
    EXPECT_EQ(constrained->storage.snapshot.subgroup_partition,
              LOOM_TARGET_SUBGROUP_PARTITION_WORKGROUP_X_ALIGNED);
    EXPECT_EQ(constrained->storage.snapshot.max_flat_workgroup_size,
              width == 64 ? 4096u : width * 16);
    EXPECT_EQ(loom_target_facts_field_is_explicit(
                  constrained, LOOM_TARGET_FACT_FIELD_MAX_FLAT_WORKGROUP_SIZE),
              width != 64);
    const loom_target_facts_t* selected = nullptr;
    IREE_ASSERT_OK(loom_target_facts_builder_select_execution(
        constrained, &arena, &selected));
    EXPECT_EQ(selected, constrained);
  }
  EXPECT_EQ(available->storage.snapshot.subgroup_size, 0u);
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&block_pool);
}

TEST(SpirvTargetProfileTest, WidthDoesNotSatisfyDensePartitionRequirement) {
  loom_target_snapshot_t available =
      *loom_spirv_low_target_bundle_vulkan1_3.snapshot;
  available.subgroup_size = 32;
  loom_target_snapshot_t required = available;
  EXPECT_TRUE(loom_target_snapshot_satisfies_specialization_requirement(
      &available, &required));
  required.subgroup_partition = LOOM_TARGET_SUBGROUP_PARTITION_DENSE;
  EXPECT_FALSE(loom_target_snapshot_satisfies_specialization_requirement(
      &available, &required));
  available.subgroup_partition = LOOM_TARGET_SUBGROUP_PARTITION_DENSE;
  EXPECT_TRUE(loom_target_snapshot_satisfies_specialization_requirement(
      &available, &required));
  required.subgroup_partition =
      LOOM_TARGET_SUBGROUP_PARTITION_WORKGROUP_X_ALIGNED;
  EXPECT_TRUE(loom_target_snapshot_satisfies_specialization_requirement(
      &available, &required));
  available.subgroup_partition = LOOM_TARGET_SUBGROUP_PARTITION_UNSPECIFIED;
  EXPECT_FALSE(loom_target_snapshot_satisfies_specialization_requirement(
      &available, &required));
  required.subgroup_partition = LOOM_TARGET_SUBGROUP_PARTITION_UNSPECIFIED;
  EXPECT_TRUE(loom_target_snapshot_satisfies_specialization_requirement(
      &available, &required));
}

TEST(SpirvTargetProfileTest, IndexCarrierCapabilityMustMatch) {
  loom_target_snapshot_t available =
      *loom_spirv_low_target_bundle_vulkan1_3.snapshot;
  loom_target_snapshot_t required = available;
  EXPECT_TRUE(loom_target_snapshot_satisfies_specialization_requirement(
      &available, &required));

  EXPECT_EQ(available.maximum_index_bitwidth, 64u);
  available.maximum_index_bitwidth = 32;
  EXPECT_FALSE(loom_target_snapshot_satisfies_specialization_requirement(
      &available, &required));

  available.maximum_index_bitwidth = 64;
  EXPECT_TRUE(loom_target_snapshot_satisfies_specialization_requirement(
      &available, &required));
}

TEST(SpirvTargetProfileTest, SelectsNativeSubgroupPredicates) {
  const loom_spirv_target_profile_t* profile = nullptr;
  IREE_ASSERT_OK(loom_spirv_target_profile_select(
      IREE_SV("vulkan1.3+bda+subgroup32+ballot+vote+hal"), &profile));
  EXPECT_EQ(profile->base.target_bundle->snapshot->subgroup_size, 32u);
  EXPECT_EQ(profile->base.target_bundle->export_plan->abi_kind,
            LOOM_TARGET_ABI_HAL_KERNEL);
  EXPECT_TRUE(iree_all_bits_set(
      profile->base.target_bundle->config->contract_feature_bits,
      LOOM_SPIRV_FEATURE_GROUP_NON_UNIFORM_BALLOT |
          LOOM_SPIRV_FEATURE_GROUP_NON_UNIFORM_VOTE));
}

TEST(SpirvTargetProfileTest, RejectsUnknownNamedProfile) {
  const loom_spirv_target_profile_t* profile = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_spirv_target_profile_select(IREE_SV("vulkan1.2"), &profile));
  EXPECT_EQ(profile, nullptr);
}

TEST(SpirvTargetProfileTest, CheckedCastRejectsAnotherFamily) {
  static const loom_target_profile_type_t kOtherProfileType = {
      .name = IREE_SVL("other"),
      .storage_size = sizeof(loom_target_profile_t),
      .equal = loom_target_profile_equal_common,
  };
  const loom_target_profile_t other_profile = {
      .type = &kOtherProfileType,
      .target_bundle = nullptr,
  };

  EXPECT_EQ(loom_spirv_target_profile_cast(&other_profile), nullptr);
}

}  // namespace
}  // namespace loom
