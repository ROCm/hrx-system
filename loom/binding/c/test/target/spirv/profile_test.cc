// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loomc/target/spirv/profile.h"

#include <cstdint>
#include <memory>
#include <string>

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/target/profile.h"
#include "loomc/result.h"
#include "loomc/status.h"
#include "loomc/target.h"
#include "loomc/target/spirv/base.h"
#include "target.h"
#include "test/util.h"

namespace {

using loomc::testing::HandlePtr;

using ResultPtr = HandlePtr<loomc_result_t, loomc_result_release>;
using TargetEnvironmentPtr =
    HandlePtr<loomc_target_environment_t, loomc_target_environment_release>;
using TargetProfilePtr =
    HandlePtr<loomc_target_profile_t, loomc_target_profile_release>;

constexpr uint32_t kSpirvVersion10 = LOOMC_SPIRV_VERSION_1_0;
constexpr uint32_t kSpirvVersion13 = LOOMC_SPIRV_VERSION_1_3;
constexpr uint32_t kSpirvAddressingModelLogical = 0;
constexpr uint32_t kSpirvAddressingModelPhysicalStorageBuffer64 = 5348;
constexpr uint32_t kSpirvMemoryModelGlsl450 = 1;
constexpr uint32_t kSpirvMemoryModelVulkan = 3;
constexpr uint32_t kSpirvCapabilityShader = 1;
constexpr uint32_t kSpirvCapabilityFloat16 = 9;
constexpr uint32_t kSpirvCapabilityFloat64 = 10;
constexpr uint32_t kSpirvCapabilityInt64 = 11;
constexpr uint32_t kSpirvCapabilityGroupNonUniform = 61;
constexpr uint32_t kSpirvCapabilityVulkanMemoryModel = 5345;
constexpr uint32_t kSpirvCapabilityPhysicalStorageBufferAddresses = 5347;
constexpr uint32_t kSpirvStorageClassPhysicalStorageBuffer = 5349;
constexpr uint32_t kSpirvDecorationRestrictPointer = 5355;
constexpr uint32_t kSpirvDecorationAliasedPointer = 5356;
constexpr const char* kF16CooperativeMatrixRow =
    "khr.cooperative_matrix.f16.16x16x16.f32.subgroup";
constexpr const char* kPackedS8CooperativeVectorRow =
    "nv.cooperative_vector.u32.32x32.s8_packed";

std::string ToString(loomc_string_view_t value) {
  return value.data ? std::string(value.data, value.size) : std::string();
}

void ExpectSucceededResult(const loomc_result_t* result) {
  ASSERT_NE(result, nullptr);
  if (!loomc_result_succeeded(result) &&
      loomc_result_diagnostic_count(result) != 0) {
    const loomc_diagnostic_t* diagnostic =
        loomc_result_diagnostic_at(result, 0);
    ASSERT_NE(diagnostic, nullptr);
    ADD_FAILURE() << ToString(diagnostic->message);
  }
  EXPECT_TRUE(loomc_result_succeeded(result));
}

void ExpectFailedResult(const loomc_result_t* result, const char* code) {
  ASSERT_NE(result, nullptr);
  EXPECT_FALSE(loomc_result_succeeded(result));
  EXPECT_EQ(loomc_result_state(result), LOOMC_RESULT_STATE_FAILED);
  ASSERT_GE(loomc_result_diagnostic_count(result), 1u);
  const loomc_diagnostic_t* diagnostic = loomc_result_diagnostic_at(result, 0);
  ASSERT_NE(diagnostic, nullptr);
  EXPECT_EQ(diagnostic->severity, LOOMC_DIAGNOSTIC_SEVERITY_ERROR);
  EXPECT_EQ(ToString(diagnostic->code), code);
}

void ExpectDiagnosticParameter(const loomc_diagnostic_t* diagnostic,
                               const char* name, const char* value) {
  for (loomc_host_size_t i = 0; i < diagnostic->parameter_count; ++i) {
    if (ToString(diagnostic->parameters[i].name) == name) {
      EXPECT_EQ(ToString(diagnostic->parameters[i].value), value) << name;
      return;
    }
  }
  ADD_FAILURE() << "Missing diagnostic parameter: " << name;
}

TargetEnvironmentPtr CreateSpirvTargetEnvironment() {
  loomc_target_environment_t* target_environment = nullptr;
  loomc_status_t status = loomc_target_environment_create_spirv(
      loomc_allocator_system(), &target_environment);
  LOOMC_EXPECT_OK(status);
  return TargetEnvironmentPtr(target_environment);
}

TargetProfilePtr CreateSpirvProfile(
    loomc_target_environment_t* target_environment,
    const loomc_spirv_profile_options_t* options) {
  loomc_target_profile_t* profile = nullptr;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_target_profile_create_spirv(
      target_environment, options, loomc_allocator_system(), &profile, &result);
  LOOMC_EXPECT_OK(status);
  ResultPtr result_ptr(result);
  ExpectSucceededResult(result_ptr.get());
  return TargetProfilePtr(profile);
}

TargetProfilePtr RefineSpirvProfile(
    const loomc_target_profile_t* base_profile,
    const loomc_spirv_profile_options_t* options) {
  loomc_target_profile_t* profile = nullptr;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_spirv_target_profile_refine(
      base_profile, options, loomc_allocator_system(), &profile, &result);
  LOOMC_EXPECT_OK(status);
  ResultPtr result_ptr(result);
  ExpectSucceededResult(result_ptr.get());
  return TargetProfilePtr(profile);
}

bool ProfileHasExtension(const loomc_target_profile_t* profile,
                         const char* expected_extension) {
  loomc_spirv_profile_info_t info = {};
  LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_info(profile, &info));
  for (loomc_host_size_t i = 0; i < info.extension_count; ++i) {
    loomc_string_view_t extension = loomc_string_view_empty();
    LOOMC_EXPECT_OK(
        loomc_spirv_target_profile_extension_at(profile, i, &extension));
    if (ToString(extension) == expected_extension) {
      return true;
    }
  }
  return false;
}

bool ProfileHasCapability(const loomc_target_profile_t* profile,
                          uint32_t expected_capability) {
  loomc_spirv_profile_info_t info = {};
  LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_info(profile, &info));
  for (loomc_host_size_t i = 0; i < info.capability_count; ++i) {
    uint32_t capability = 0;
    LOOMC_EXPECT_OK(
        loomc_spirv_target_profile_capability_at(profile, i, &capability));
    if (capability == expected_capability) {
      return true;
    }
  }
  return false;
}

bool ProfileHasStorageClass(const loomc_target_profile_t* profile,
                            uint32_t expected_storage_class) {
  loomc_spirv_profile_info_t info = {};
  LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_info(profile, &info));
  for (loomc_host_size_t i = 0; i < info.storage_class_count; ++i) {
    uint32_t storage_class = 0;
    LOOMC_EXPECT_OK(loomc_spirv_target_profile_storage_class_at(
        profile, i, &storage_class));
    if (storage_class == expected_storage_class) {
      return true;
    }
  }
  return false;
}

bool ProfileHasDecoration(const loomc_target_profile_t* profile,
                          uint32_t expected_decoration) {
  loomc_spirv_profile_info_t info = {};
  LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_info(profile, &info));
  for (loomc_host_size_t i = 0; i < info.decoration_count; ++i) {
    uint32_t decoration = 0;
    LOOMC_EXPECT_OK(
        loomc_spirv_target_profile_decoration_at(profile, i, &decoration));
    if (decoration == expected_decoration) {
      return true;
    }
  }
  return false;
}

bool FindCooperativeMatrixRow(const loomc_target_profile_t* profile,
                              const char* expected_name,
                              loomc_spirv_cooperative_matrix_row_t* out_row) {
  loomc_spirv_profile_info_t info = {};
  loomc_status_t status = loomc_spirv_target_profile_query_info(profile, &info);
  const bool query_ok = loomc_status_is_ok(status);
  LOOMC_EXPECT_OK(status);
  if (!query_ok) {
    return false;
  }
  for (loomc_host_size_t i = 0; i < info.cooperative_matrix_row_count; ++i) {
    loomc_spirv_cooperative_matrix_row_t row = {};
    status =
        loomc_spirv_target_profile_cooperative_matrix_row_at(profile, i, &row);
    const bool row_ok = loomc_status_is_ok(status);
    LOOMC_EXPECT_OK(status);
    if (!row_ok) {
      return false;
    }
    if (ToString(row.name) == expected_name) {
      *out_row = row;
      return true;
    }
  }
  return false;
}

bool FindCooperativeVectorRow(const loomc_target_profile_t* profile,
                              const char* expected_name,
                              loomc_spirv_cooperative_vector_row_t* out_row) {
  loomc_spirv_profile_info_t info = {};
  loomc_status_t status = loomc_spirv_target_profile_query_info(profile, &info);
  const bool query_ok = loomc_status_is_ok(status);
  LOOMC_EXPECT_OK(status);
  if (!query_ok) {
    return false;
  }
  for (loomc_host_size_t i = 0; i < info.cooperative_vector_row_count; ++i) {
    loomc_spirv_cooperative_vector_row_t row = {};
    status =
        loomc_spirv_target_profile_cooperative_vector_row_at(profile, i, &row);
    const bool row_ok = loomc_status_is_ok(status);
    LOOMC_EXPECT_OK(status);
    if (!row_ok) {
      return false;
    }
    if (ToString(row.name) == expected_name) {
      *out_row = row;
      return true;
    }
  }
  return false;
}

loomc_spirv_cooperative_matrix_row_t MakeCustomMatrixRow(
    loomc_string_view_t name, loomc_target_fact_state_t state,
    loomc_string_view_t provenance) {
  return {
      .name = name,
      .state = state,
      .provenance = provenance,
      .required_features =
          loomc_spirv_feature_bit(LOOMC_SPIRV_FEATURE_COOPERATIVE_MATRIX_KHR) |
          loomc_spirv_feature_bit(LOOMC_SPIRV_FEATURE_FLOAT16),
      .m_size = 8,
      .n_size = 8,
      .k_size = 16,
      .lhs_type = LOOMC_SPIRV_SCALAR_TYPE_F16,
      .rhs_type = LOOMC_SPIRV_SCALAR_TYPE_F16,
      .accumulator_type = LOOMC_SPIRV_SCALAR_TYPE_F32,
      .result_type = LOOMC_SPIRV_SCALAR_TYPE_F32,
      .scope = LOOMC_SPIRV_SCOPE_SUBGROUP,
      .layout_flags = LOOMC_SPIRV_COOPERATIVE_MATRIX_LAYOUT_ROW_MAJOR_BIT,
      .storage_class_flags = LOOMC_SPIRV_STORAGE_CLASS_BIT_STORAGE_BUFFER,
      .operand_flags = 0,
  };
}

loomc_spirv_cooperative_vector_row_t MakeCustomVectorRow(
    loomc_string_view_t name, loomc_target_fact_state_t state,
    loomc_string_view_t provenance) {
  return {
      .name = name,
      .state = state,
      .provenance = provenance,
      .required_features =
          loomc_spirv_feature_bit(LOOMC_SPIRV_FEATURE_COOPERATIVE_VECTOR_NV),
      .m_size = 64,
      .k_size = 32,
      .input_type = LOOMC_SPIRV_COMPONENT_TYPE_UNSIGNED_INT32_NV,
      .input_interpretation = LOOMC_SPIRV_COMPONENT_TYPE_SIGNED_INT8_PACKED_NV,
      .matrix_interpretation = LOOMC_SPIRV_COMPONENT_TYPE_SIGNED_INT8_NV,
      .bias_interpretation = LOOMC_SPIRV_COMPONENT_TYPE_SIGNED_INT32_NV,
      .result_type = LOOMC_SPIRV_COMPONENT_TYPE_SIGNED_INT32_NV,
      .matrix_layout_flags =
          LOOMC_SPIRV_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_BIT,
      .storage_class_flags =
          LOOMC_SPIRV_STORAGE_CLASS_BIT_PHYSICAL_STORAGE_BUFFER,
      .flags = 0,
  };
}

void ExpectLimitValue(const loomc_target_profile_t* profile,
                      loomc_spirv_limit_t limit,
                      loomc_target_fact_state_t expected_state,
                      uint64_t expected_value) {
  loomc_spirv_limit_value_t value = {
      .state = LOOMC_TARGET_FACT_STATE_UNKNOWN,
      .value = 0,
  };
  LOOMC_EXPECT_OK(
      loomc_spirv_target_profile_query_limit(profile, limit, &value));
  EXPECT_EQ(value.state, expected_state);
  EXPECT_EQ(value.value, expected_value);
}

void ExpectEnvironmentValue(const loomc_target_profile_t* profile,
                            loomc_spirv_environment_t environment,
                            loomc_target_fact_state_t expected_state,
                            uint64_t expected_value) {
  loomc_spirv_environment_value_t value = {
      .state = LOOMC_TARGET_FACT_STATE_UNKNOWN,
      .value = 0,
  };
  LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_environment(
      profile, environment, &value));
  EXPECT_EQ(value.state, expected_state);
  EXPECT_EQ(value.value, expected_value);
}

void ExpectPartialProfile(const loomc_target_profile_t* profile) {
  const loom_target_profile_t* internal_profile =
      loomc_target_profile_loom_target_profile(profile);
  ASSERT_NE(internal_profile, nullptr);
  EXPECT_EQ(loom_target_profile_bundle(internal_profile), nullptr);
}

void ExpectVulkanBdaProfileBundle(const loomc_target_profile_t* profile) {
  const loom_target_profile_t* internal_profile =
      loomc_target_profile_loom_target_profile(profile);
  ASSERT_NE(internal_profile, nullptr);
  const loom_target_bundle_t* bundle =
      loom_target_profile_bundle(internal_profile);
  ASSERT_NE(bundle, nullptr);
  ASSERT_NE(bundle->snapshot, nullptr);
  ASSERT_NE(bundle->config, nullptr);
  EXPECT_EQ(bundle->snapshot->codegen_format, LOOM_TARGET_CODEGEN_FORMAT_SPIRV);
  EXPECT_EQ(bundle->snapshot->artifact_format,
            LOOM_TARGET_ARTIFACT_FORMAT_SPIRV_BINARY);
}

class TargetSpirvNamedProfileTest
    : public ::testing::TestWithParam<const char*> {};

TEST_P(TargetSpirvNamedProfileTest, QueriesAndRefinesWithoutChangingContract) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_target_profile_t* raw_profile = nullptr;
  LOOMC_ASSERT_OK(loomc_target_profile_select(
      target_environment.get(), loomc_make_cstring_view(GetParam()),
      loomc_allocator_system(), &raw_profile));
  TargetProfilePtr profile(raw_profile);
  const std::string selector(GetParam());
  const bool extended = selector.find("extended-types") != std::string::npos;
  const bool subgroup = selector.find("subgroup32") != std::string::npos;
  const bool hal = selector.find("+hal") != std::string::npos;
  const bool glsl450 = selector.find("+glsl450") != std::string::npos;
  loomc_target_fact_state_t state = LOOMC_TARGET_FACT_STATE_UNKNOWN;
  LOOMC_ASSERT_OK(loomc_spirv_target_profile_query_feature(
      profile.get(), LOOMC_SPIRV_FEATURE_VULKAN_SHADER, &state));
  EXPECT_EQ(state, LOOMC_TARGET_FACT_STATE_TRUE);
  LOOMC_ASSERT_OK(loomc_spirv_target_profile_query_feature(
      profile.get(), LOOMC_SPIRV_FEATURE_FLOAT16, &state));
  EXPECT_EQ(state, extended ? LOOMC_TARGET_FACT_STATE_TRUE
                            : LOOMC_TARGET_FACT_STATE_UNKNOWN);
  for (uint32_t i = LOOMC_SPIRV_LIMIT_UNKNOWN + 1; i < LOOMC_SPIRV_LIMIT_COUNT;
       ++i) {
    const bool supplied = subgroup && i == LOOMC_SPIRV_LIMIT_SUBGROUP_SIZE;
    ExpectLimitValue(profile.get(), static_cast<loomc_spirv_limit_t>(i),
                     supplied ? LOOMC_TARGET_FACT_STATE_TRUE
                              : LOOMC_TARGET_FACT_STATE_UNKNOWN,
                     supplied ? 32 : 0);
  }
  ExpectEnvironmentValue(profile.get(),
                         LOOMC_SPIRV_ENVIRONMENT_MAX_SPIRV_VERSION,
                         LOOMC_TARGET_FACT_STATE_UNKNOWN, 0);

  const loomc_spirv_limit_fact_t limit = {
      .limit = LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_SIZE_X,
      .state = LOOMC_TARGET_FACT_STATE_TRUE,
      .value = 256,
      .provenance = loomc_make_cstring_view("application:workgroup-limit"),
  };
  const loomc_spirv_profile_options_t options = {
      .limit_facts = &limit,
      .limit_fact_count = 1,
  };
  TargetProfilePtr refined = RefineSpirvProfile(profile.get(), &options);
  ASSERT_NE(refined, nullptr);
  for (uint32_t i = LOOMC_SPIRV_FEATURE_UNKNOWN + 1;
       i < LOOMC_SPIRV_FEATURE_COUNT; ++i) {
    const auto feature = static_cast<loomc_spirv_feature_t>(i);
    loomc_target_fact_state_t refined_state = LOOMC_TARGET_FACT_STATE_UNKNOWN;
    LOOMC_ASSERT_OK(loomc_spirv_target_profile_query_feature(profile.get(),
                                                             feature, &state));
    LOOMC_ASSERT_OK(loomc_spirv_target_profile_query_feature(
        refined.get(), feature, &refined_state));
    EXPECT_EQ(refined_state, state) << i;
  }

  loomc_spirv_profile_info_t info = {};
  LOOMC_ASSERT_OK(loomc_spirv_target_profile_query_info(profile.get(), &info));
  EXPECT_EQ(info.addressing_model,
            kSpirvAddressingModelPhysicalStorageBuffer64);
  EXPECT_EQ(info.memory_model,
            glsl450 ? kSpirvMemoryModelGlsl450 : kSpirvMemoryModelVulkan);
  EXPECT_EQ(!glsl450, ProfileHasCapability(profile.get(),
                                           kSpirvCapabilityVulkanMemoryModel));
  if (glsl450) {
    LOOMC_ASSERT_OK(loomc_spirv_target_profile_query_feature(
        refined.get(), LOOMC_SPIRV_FEATURE_VULKAN_MEMORY_MODEL_DEVICE_SCOPE,
        &state));
    EXPECT_EQ(LOOMC_TARGET_FACT_STATE_FALSE, state);
  }
  EXPECT_GT(info.minimum_spirv_version, 0u);
  // Model rows are enumerable even when their required features are absent.
  EXPECT_EQ(info.cooperative_matrix_row_count, 35u);
  EXPECT_EQ(info.cooperative_vector_row_count, 4u);
  for (loomc_host_size_t i = 0; i < info.extension_count; ++i) {
    loomc_string_view_t extension = {};
    LOOMC_ASSERT_OK(
        loomc_spirv_target_profile_extension_at(profile.get(), i, &extension));
    EXPECT_TRUE(
        ProfileHasExtension(refined.get(), ToString(extension).c_str()));
  }
  // Every indexed declaration query shares the same profile boundary, including
  // empty collections and their one-past-end diagnostics.
  struct DeclarationQuery {
    // Named profile's number of declarations.
    loomc_host_size_t count;
    // Public query for one declaration.
    loomc_status_t (*at)(const loomc_target_profile_t*, loomc_host_size_t,
                         uint32_t*);
  };
  const DeclarationQuery queries[] = {
      {info.capability_count, loomc_spirv_target_profile_capability_at},
      {info.opcode_count, loomc_spirv_target_profile_opcode_at},
      {info.storage_class_count, loomc_spirv_target_profile_storage_class_at},
      {info.decoration_count, loomc_spirv_target_profile_decoration_at},
  };
  for (const auto& query : queries) {
    for (loomc_host_size_t i = 0; i < query.count; ++i) {
      uint32_t value = 0;
      uint32_t refined_value = 0;
      LOOMC_ASSERT_OK(query.at(profile.get(), i, &value));
      LOOMC_ASSERT_OK(query.at(refined.get(), i, &refined_value));
      EXPECT_EQ(value, refined_value);
    }
    uint32_t value = 0;
    LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_OUT_OF_RANGE,
                           query.at(profile.get(), query.count, &value));
  }
  loomc_string_view_t extension = {};
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_OUT_OF_RANGE,
                         loomc_spirv_target_profile_extension_at(
                             profile.get(), info.extension_count, &extension));
  loomc_spirv_cooperative_matrix_row_t matrix = {};
  for (loomc_host_size_t i = 0; i < info.cooperative_matrix_row_count; ++i) {
    loomc_spirv_cooperative_matrix_row_t refined_matrix = {};
    LOOMC_ASSERT_OK(loomc_spirv_target_profile_cooperative_matrix_row_at(
        profile.get(), i, &matrix));
    LOOMC_ASSERT_OK(loomc_spirv_target_profile_cooperative_matrix_row_at(
        refined.get(), i, &refined_matrix));
    EXPECT_EQ(ToString(matrix.name), ToString(refined_matrix.name));
    EXPECT_EQ(matrix.state, LOOMC_TARGET_FACT_STATE_TRUE);
    EXPECT_EQ(matrix.required_features, refined_matrix.required_features);
  }
  LOOMC_EXPECT_STATUS_IS(
      LOOMC_STATUS_OUT_OF_RANGE,
      loomc_spirv_target_profile_cooperative_matrix_row_at(
          profile.get(), info.cooperative_matrix_row_count, &matrix));
  loomc_spirv_cooperative_vector_row_t vector = {};
  for (loomc_host_size_t i = 0; i < info.cooperative_vector_row_count; ++i) {
    loomc_spirv_cooperative_vector_row_t refined_vector = {};
    LOOMC_ASSERT_OK(loomc_spirv_target_profile_cooperative_vector_row_at(
        profile.get(), i, &vector));
    LOOMC_ASSERT_OK(loomc_spirv_target_profile_cooperative_vector_row_at(
        refined.get(), i, &refined_vector));
    EXPECT_EQ(ToString(vector.name), ToString(refined_vector.name));
    EXPECT_EQ(vector.state, LOOMC_TARGET_FACT_STATE_TRUE);
    EXPECT_EQ(vector.required_features, refined_vector.required_features);
  }
  LOOMC_EXPECT_STATUS_IS(
      LOOMC_STATUS_OUT_OF_RANGE,
      loomc_spirv_target_profile_cooperative_vector_row_at(
          profile.get(), info.cooperative_vector_row_count, &vector));

  profile.reset();
  ExpectLimitValue(refined.get(), LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_SIZE_X,
                   LOOMC_TARGET_FACT_STATE_TRUE, 256);
  ExpectLimitValue(
      refined.get(), LOOMC_SPIRV_LIMIT_SUBGROUP_SIZE,
      subgroup ? LOOMC_TARGET_FACT_STATE_TRUE : LOOMC_TARGET_FACT_STATE_UNKNOWN,
      subgroup ? 32 : 0);
  EXPECT_TRUE(ProfileHasCapability(refined.get(), kSpirvCapabilityShader));
  const auto* native = loomc_target_profile_loom_target_profile(refined.get());
  ASSERT_NE(native, nullptr);
  EXPECT_EQ(
      native->target_bundle->export_plan->abi_kind,
      hal ? LOOM_TARGET_ABI_HAL_KERNEL : LOOM_TARGET_ABI_SHADER_ENTRY_POINT);
  EXPECT_EQ(loom_target_fact_field_set_contains(native->explicit_fields,
                                                LOOM_TARGET_FACT_FIELD_ABI),
            hal);
  TargetProfilePtr cloned = RefineSpirvProfile(refined.get(), nullptr);
  refined.reset();
  EXPECT_EQ(
      loomc_target_profile_loom_target_profile(cloned.get())
          ->target_bundle->export_plan->abi_kind,
      hal ? LOOM_TARGET_ABI_HAL_KERNEL : LOOM_TARGET_ABI_SHADER_ENTRY_POINT);
  iree_arena_block_pool_t block_pool;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &block_pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool, &arena);
  loom_target_facts_t* facts = nullptr;
  IREE_ASSERT_OK(loom_target_profile_project_facts(
      loomc_target_profile_loom_target_profile(cloned.get()), &arena, &facts));
  EXPECT_EQ(
      facts->storage.export_plan.abi_kind,
      hal ? LOOM_TARGET_ABI_HAL_KERNEL : LOOM_TARGET_ABI_SHADER_ENTRY_POINT);
  EXPECT_EQ(facts->storage.snapshot.subgroup_size, subgroup ? 32u : 0u);
  EXPECT_EQ(facts->storage.snapshot.max_workgroup_size.x, 256u);
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&block_pool);
}

INSTANTIATE_TEST_SUITE_P(
    NamedPresets, TargetSpirvNamedProfileTest,
    ::testing::Values("spirv:vulkan1.3+bda", "spirv:vulkan1.3+bda+glsl450",
                      "spirv:vulkan1.3+bda+device-atomics",
                      "spirv:vulkan1.3+bda+extended-types",
                      "spirv:vulkan1.3+bda+hal",
                      "spirv:vulkan1.3+bda+subgroup32+ballot+hal"));

TEST(TargetSpirvProfileTest, NamedProfileRefinementReportsInheritedProvenance) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_target_profile_t* raw_profile = nullptr;
  LOOMC_ASSERT_OK(loomc_target_profile_select(
      target_environment.get(),
      loomc_make_cstring_view("spirv:vulkan1.3+bda+subgroup32+ballot+hal"),
      loomc_allocator_system(), &raw_profile));
  TargetProfilePtr profile(raw_profile);
  const loomc_spirv_limit_fact_t limit = {
      .limit = LOOMC_SPIRV_LIMIT_SUBGROUP_SIZE,
      .state = LOOMC_TARGET_FACT_STATE_TRUE,
      .value = 64,
      .provenance = loomc_make_cstring_view("application:subgroup64"),
  };
  const loomc_spirv_profile_options_t options = {
      .limit_facts = &limit,
      .limit_fact_count = 1,
  };
  loomc_target_profile_t* raw_refined = nullptr;
  loomc_result_t* raw_result = nullptr;
  LOOMC_ASSERT_OK(loomc_spirv_target_profile_refine(profile.get(), &options,
                                                    loomc_allocator_system(),
                                                    &raw_refined, &raw_result));
  TargetProfilePtr refined(raw_refined);
  ResultPtr result(raw_result);
  EXPECT_EQ(refined, nullptr);
  ExpectFailedResult(result.get(), "SPIRV/037");
  const std::string message =
      ToString(loomc_result_diagnostic_at(result.get(), 0)->message);
  EXPECT_THAT(message, ::testing::HasSubstr("subgroup32+ballot+hal"));
  EXPECT_THAT(message, ::testing::HasSubstr("application:subgroup64"));
}

TEST(TargetSpirvProfileTest, FeatureBitsIncludeTheLastIdentifier) {
  uint64_t seen = 0;
  for (uint32_t identifier = 1; identifier < LOOMC_SPIRV_FEATURE_COUNT;
       ++identifier) {
    const auto feature = static_cast<loomc_spirv_feature_t>(identifier);
    const auto bit = loomc_spirv_feature_bit(feature);
    ASSERT_NE(bit, 0u);
    EXPECT_EQ(seen & bit, 0u);
    seen |= bit;
  }
  EXPECT_EQ(seen, UINT64_MAX);
  EXPECT_EQ(loomc_spirv_feature_bit(LOOMC_SPIRV_FEATURE_UNKNOWN), 0u);
  EXPECT_EQ(loomc_spirv_feature_bit(LOOMC_SPIRV_FEATURE_COUNT), 0u);
}

TEST(TargetSpirvProfileTest, CreatesEmptyPartialProfile) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  TargetProfilePtr profile = CreateSpirvProfile(target_environment.get(),
                                                /*options=*/nullptr);
  ExpectPartialProfile(profile.get());

  loomc_target_fact_state_t state = LOOMC_TARGET_FACT_STATE_TRUE;
  LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_feature(
      profile.get(), LOOMC_SPIRV_FEATURE_VULKAN_SHADER, &state));
  EXPECT_EQ(state, LOOMC_TARGET_FACT_STATE_UNKNOWN);

  loomc_spirv_profile_info_t info = {};
  LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_info(profile.get(), &info));
  EXPECT_EQ(info.minimum_spirv_version, 0u);
  EXPECT_EQ(info.addressing_model, kSpirvAddressingModelLogical);
  EXPECT_EQ(info.memory_model, kSpirvMemoryModelGlsl450);
  EXPECT_EQ(info.extension_count, 0u);
  EXPECT_EQ(info.capability_count, 0u);
  ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_SIZE_X,
                   LOOMC_TARGET_FACT_STATE_UNKNOWN, 0);
  ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_SUBGROUP_SIZE,
                   LOOMC_TARGET_FACT_STATE_UNKNOWN, 0);
  ExpectEnvironmentValue(profile.get(),
                         LOOMC_SPIRV_ENVIRONMENT_MAX_SPIRV_VERSION,
                         LOOMC_TARGET_FACT_STATE_UNKNOWN, 0);
}

TEST(TargetSpirvProfileTest, PreservesExplicitNumericLimitFacts) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_spirv_limit_fact_t limits[] = {
      {
          .limit = LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_SIZE_X,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = 1024,
          .provenance =
              loomc_make_cstring_view("vulkaninfo:maxComputeWorkGroupSize[0]"),
      },
      {
          .limit = LOOMC_SPIRV_LIMIT_MAX_FLAT_WORKGROUP_SIZE,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = 1024,
          .provenance = loomc_make_cstring_view(
              "vulkaninfo:maxComputeWorkGroupInvocations"),
      },
      {
          .limit = LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_STORAGE_BYTES,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = UINT64_C(49152),
          .provenance =
              loomc_make_cstring_view("vulkaninfo:maxComputeSharedMemorySize"),
      },
      {
          .limit = LOOMC_SPIRV_LIMIT_SUBGROUP_SIZE,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = 32,
          .provenance = loomc_make_cstring_view("vulkaninfo:subgroupSize"),
      },
      {
          .limit = LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_COUNT_Z,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = 65535,
          .provenance =
              loomc_make_cstring_view("vulkaninfo:maxComputeWorkGroupCount[2]"),
      },
      {
          .limit = LOOMC_SPIRV_LIMIT_MAX_GRID_SIZE_X,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = 4096,
          .provenance = loomc_make_cstring_view("profile:maxGridSize[0]"),
      },
      {
          .limit = LOOMC_SPIRV_LIMIT_MAX_GRID_SIZE_Y,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = 2048,
          .provenance = loomc_make_cstring_view("profile:maxGridSize[1]"),
      },
      {
          .limit = LOOMC_SPIRV_LIMIT_MAX_FLAT_GRID_SIZE,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = UINT64_C(0x100000000),
          .provenance = loomc_make_cstring_view("profile:maxFlatGridSize"),
      },
  };
  loomc_spirv_profile_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("offline-vulkan13-limits"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_VULKAN_1_3_BDA,
      .feature_facts = nullptr,
      .feature_fact_count = 0,
      .limit_facts = limits,
      .limit_fact_count = 8,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
  };
  TargetProfilePtr profile =
      CreateSpirvProfile(target_environment.get(), &options);
  ExpectVulkanBdaProfileBundle(profile.get());
  const loom_target_bundle_t* bundle = loom_target_profile_bundle(
      loomc_target_profile_loom_target_profile(profile.get()));
  ASSERT_NE(bundle, nullptr);
  EXPECT_EQ(bundle->snapshot->max_workgroup_size.x, 1024u);
  EXPECT_EQ(bundle->snapshot->max_workgroup_size.y, 0u);
  EXPECT_EQ(bundle->snapshot->max_flat_workgroup_size, 1024u);
  EXPECT_EQ(bundle->snapshot->max_workgroup_storage_bytes, UINT64_C(49152));
  EXPECT_EQ(bundle->snapshot->subgroup_size, 32u);
  EXPECT_EQ(bundle->snapshot->max_workgroup_count.z, 65535u);
  EXPECT_EQ(bundle->snapshot->max_grid_size.x, 4096u);
  EXPECT_EQ(bundle->snapshot->max_grid_size.y, 2048u);
  EXPECT_EQ(bundle->snapshot->max_grid_size.z, 0u);
  EXPECT_EQ(bundle->snapshot->max_flat_grid_size, UINT64_C(0x100000000));

  // Public input presence survives projection into compiler-owned facts,
  // including the feature set when it exactly matches the selected preset.
  iree_arena_block_pool_t block_pool;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &block_pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool, &arena);
  loom_target_facts_t* facts = nullptr;
  IREE_ASSERT_OK(loom_target_profile_project_facts(
      loomc_target_profile_loom_target_profile(profile.get()), &arena, &facts));
  loom_target_fact_field_set_t expected_fields = 0;
  for (auto field : {LOOM_TARGET_FACT_FIELD_MAX_WORKGROUP_SIZE_X,
                     LOOM_TARGET_FACT_FIELD_MAX_FLAT_WORKGROUP_SIZE,
                     LOOM_TARGET_FACT_FIELD_MAX_WORKGROUP_STORAGE_BYTES,
                     LOOM_TARGET_FACT_FIELD_SUBGROUP_SIZE,
                     LOOM_TARGET_FACT_FIELD_MAX_WORKGROUP_COUNT_Z,
                     LOOM_TARGET_FACT_FIELD_MAX_GRID_SIZE_X,
                     LOOM_TARGET_FACT_FIELD_MAX_GRID_SIZE_Y,
                     LOOM_TARGET_FACT_FIELD_MAX_FLAT_GRID_SIZE,
                     LOOM_TARGET_FACT_FIELD_CONTRACT_FEATURE_BITS}) {
    loom_target_fact_field_set_insert(&expected_fields, field);
  }
  EXPECT_EQ(facts->explicit_fields, expected_fields);
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&block_pool);

  ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_SIZE_X,
                   LOOMC_TARGET_FACT_STATE_TRUE, 1024);
  ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_SIZE_Y,
                   LOOMC_TARGET_FACT_STATE_UNKNOWN, 0);
  ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_MAX_FLAT_WORKGROUP_SIZE,
                   LOOMC_TARGET_FACT_STATE_TRUE, 1024);
  ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_STORAGE_BYTES,
                   LOOMC_TARGET_FACT_STATE_TRUE, UINT64_C(49152));
  ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_SUBGROUP_SIZE,
                   LOOMC_TARGET_FACT_STATE_TRUE, 32);
  ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_COUNT_Z,
                   LOOMC_TARGET_FACT_STATE_TRUE, 65535);
  ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_MAX_GRID_SIZE_X,
                   LOOMC_TARGET_FACT_STATE_TRUE, 4096);
  ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_MAX_GRID_SIZE_Z,
                   LOOMC_TARGET_FACT_STATE_UNKNOWN, 0);
  ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_MAX_FLAT_GRID_SIZE,
                   LOOMC_TARGET_FACT_STATE_TRUE, UINT64_C(0x100000000));
}

TEST(TargetSpirvProfileTest, PreservesExplicitEnvironmentFacts) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_spirv_environment_fact_t environment[] = {
      {
          .environment = LOOMC_SPIRV_ENVIRONMENT_MAX_SPIRV_VERSION,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = kSpirvVersion13,
          .provenance = loomc_make_cstring_view("vulkaninfo:apiVersion"),
      },
  };
  loomc_spirv_profile_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("offline-vulkan13-environment"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_VULKAN_1_3_BDA,
      .feature_facts = nullptr,
      .feature_fact_count = 0,
      .limit_facts = nullptr,
      .limit_fact_count = 0,
      .environment_facts = environment,
      .environment_fact_count = 1,
  };
  TargetProfilePtr profile =
      CreateSpirvProfile(target_environment.get(), &options);
  ExpectVulkanBdaProfileBundle(profile.get());
  ExpectEnvironmentValue(profile.get(),
                         LOOMC_SPIRV_ENVIRONMENT_MAX_SPIRV_VERSION,
                         LOOMC_TARGET_FACT_STATE_TRUE, kSpirvVersion13);
}

TEST(TargetSpirvProfileTest, RefinesProfileWithAdditionalFacts) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_spirv_limit_fact_t base_limits[] = {
      {
          .limit = LOOMC_SPIRV_LIMIT_SUBGROUP_SIZE,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = 32,
          .provenance = loomc_make_cstring_view("base:subgroup"),
      },
  };
  loomc_spirv_profile_options_t base_options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(base_options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("base-profile"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_NONE,
      .feature_facts = nullptr,
      .feature_fact_count = 0,
      .limit_facts = base_limits,
      .limit_fact_count = 1,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
  };
  TargetProfilePtr base_profile =
      CreateSpirvProfile(target_environment.get(), &base_options);
  ExpectPartialProfile(base_profile.get());
  ExpectLimitValue(base_profile.get(), LOOMC_SPIRV_LIMIT_SUBGROUP_SIZE,
                   LOOMC_TARGET_FACT_STATE_TRUE, 32);

  loomc_spirv_environment_fact_t environment[] = {
      {
          .environment = LOOMC_SPIRV_ENVIRONMENT_MAX_SPIRV_VERSION,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = kSpirvVersion13,
          .provenance = loomc_make_cstring_view("refine:apiVersion"),
      },
  };
  loomc_spirv_profile_options_t refine_options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(refine_options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("refined-profile"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_VULKAN_1_3_BDA,
      .feature_facts = nullptr,
      .feature_fact_count = 0,
      .limit_facts = nullptr,
      .limit_fact_count = 0,
      .environment_facts = environment,
      .environment_fact_count = 1,
  };
  TargetProfilePtr refined_profile =
      RefineSpirvProfile(base_profile.get(), &refine_options);
  ExpectVulkanBdaProfileBundle(refined_profile.get());
  const loom_target_bundle_t* bundle = loom_target_profile_bundle(
      loomc_target_profile_loom_target_profile(refined_profile.get()));
  ASSERT_NE(bundle, nullptr);
  EXPECT_EQ(bundle->snapshot->subgroup_size, 32u);
  ExpectLimitValue(refined_profile.get(), LOOMC_SPIRV_LIMIT_SUBGROUP_SIZE,
                   LOOMC_TARGET_FACT_STATE_TRUE, 32);
  ExpectEnvironmentValue(refined_profile.get(),
                         LOOMC_SPIRV_ENVIRONMENT_MAX_SPIRV_VERSION,
                         LOOMC_TARGET_FACT_STATE_TRUE, kSpirvVersion13);

  ExpectPartialProfile(base_profile.get());
  ExpectEnvironmentValue(base_profile.get(),
                         LOOMC_SPIRV_ENVIRONMENT_MAX_SPIRV_VERSION,
                         LOOMC_TARGET_FACT_STATE_UNKNOWN, 0);
}

TEST(TargetSpirvProfileTest, RefinementCanCloneProfile) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_spirv_limit_fact_t limits[] = {
      {
          .limit = LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_SIZE_X,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = 256,
          .provenance = loomc_make_cstring_view("base:workgroup-x"),
      },
  };
  loomc_spirv_profile_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("clone-source"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_NONE,
      .feature_facts = nullptr,
      .feature_fact_count = 0,
      .limit_facts = limits,
      .limit_fact_count = 1,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
  };
  TargetProfilePtr base_profile =
      CreateSpirvProfile(target_environment.get(), &options);
  TargetProfilePtr cloned_profile =
      RefineSpirvProfile(base_profile.get(), /*options=*/nullptr);
  ExpectPartialProfile(cloned_profile.get());
  ExpectLimitValue(cloned_profile.get(), LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_SIZE_X,
                   LOOMC_TARGET_FACT_STATE_TRUE, 256);
}

TEST(TargetSpirvProfileTest, CreatesPresetProfileAndQueriesRows) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_spirv_profile_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("offline-vulkan13"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_VULKAN_1_3_BDA,
      .feature_facts = nullptr,
      .feature_fact_count = 0,
      .limit_facts = nullptr,
      .limit_fact_count = 0,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
  };
  TargetProfilePtr profile =
      CreateSpirvProfile(target_environment.get(), &options);
  ExpectVulkanBdaProfileBundle(profile.get());

  loomc_target_fact_state_t state = LOOMC_TARGET_FACT_STATE_UNKNOWN;
  LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_feature(
      profile.get(), LOOMC_SPIRV_FEATURE_VULKAN_SHADER, &state));
  EXPECT_EQ(state, LOOMC_TARGET_FACT_STATE_TRUE);
  LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_feature(
      profile.get(), LOOMC_SPIRV_FEATURE_PHYSICAL_STORAGE_BUFFER, &state));
  EXPECT_EQ(state, LOOMC_TARGET_FACT_STATE_TRUE);
  LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_feature(
      profile.get(), LOOMC_SPIRV_FEATURE_INT64, &state));
  EXPECT_EQ(state, LOOMC_TARGET_FACT_STATE_TRUE);
  LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_feature(
      profile.get(), LOOMC_SPIRV_FEATURE_GROUP_NON_UNIFORM, &state));
  EXPECT_EQ(state, LOOMC_TARGET_FACT_STATE_TRUE);
  LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_feature(
      profile.get(), LOOMC_SPIRV_FEATURE_FLOAT16, &state));
  EXPECT_EQ(state, LOOMC_TARGET_FACT_STATE_UNKNOWN);

  loomc_spirv_profile_info_t info = {};
  LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_info(profile.get(), &info));
  EXPECT_EQ(info.minimum_spirv_version, kSpirvVersion13);
  EXPECT_EQ(info.addressing_model,
            kSpirvAddressingModelPhysicalStorageBuffer64);
  EXPECT_EQ(info.memory_model, kSpirvMemoryModelVulkan);
  EXPECT_TRUE(
      ProfileHasCapability(profile.get(), kSpirvCapabilityGroupNonUniform));
  EXPECT_TRUE(
      ProfileHasExtension(profile.get(), "SPV_KHR_vulkan_memory_model"));
  EXPECT_TRUE(
      ProfileHasExtension(profile.get(), "SPV_KHR_physical_storage_buffer"));
  EXPECT_TRUE(ProfileHasCapability(profile.get(), kSpirvCapabilityShader));
  EXPECT_TRUE(
      ProfileHasCapability(profile.get(), kSpirvCapabilityVulkanMemoryModel));
  EXPECT_TRUE(ProfileHasCapability(
      profile.get(), kSpirvCapabilityPhysicalStorageBufferAddresses));
  EXPECT_TRUE(ProfileHasCapability(profile.get(), kSpirvCapabilityInt64));
  EXPECT_TRUE(ProfileHasStorageClass(profile.get(),
                                     kSpirvStorageClassPhysicalStorageBuffer));
  EXPECT_TRUE(
      ProfileHasDecoration(profile.get(), kSpirvDecorationRestrictPointer));
  EXPECT_TRUE(
      ProfileHasDecoration(profile.get(), kSpirvDecorationAliasedPointer));

  loomc_string_view_t extension = loomc_string_view_empty();
  loomc_status_t extension_status = loomc_spirv_target_profile_extension_at(
      profile.get(), info.extension_count, &extension);
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_OUT_OF_RANGE, extension_status);
}

TEST(TargetSpirvProfileTest, AcceptsEveryExtendedCompilerFeature) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  const loomc_spirv_feature_t features[] = {
      LOOMC_SPIRV_FEATURE_FMA_FLOAT16,
      LOOMC_SPIRV_FEATURE_FMA_FLOAT32,
      LOOMC_SPIRV_FEATURE_FMA_FLOAT64,
      LOOMC_SPIRV_FEATURE_FLOAT_CONTROLS2,
      LOOMC_SPIRV_FEATURE_FLOAT16_DENORM_PRESERVE,
      LOOMC_SPIRV_FEATURE_FLOAT64_DENORM_PRESERVE,
      LOOMC_SPIRV_FEATURE_FLOAT16_ROUNDING_RTE,
      LOOMC_SPIRV_FEATURE_FLOAT64_ROUNDING_RTE,
      LOOMC_SPIRV_FEATURE_FLOAT_ALL_DENORM_PRESERVE,
      LOOMC_SPIRV_FEATURE_FLOAT_ALL_ROUNDING_RTE,
      LOOMC_SPIRV_FEATURE_FLOAT16,
      LOOMC_SPIRV_FEATURE_FLOAT64,
      LOOMC_SPIRV_FEATURE_VULKAN_MEMORY_MODEL_DEVICE_SCOPE,
      LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_INT64_ATOMICS,
      LOOMC_SPIRV_FEATURE_WORKGROUP_INT64_ATOMICS,
      LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT16_ATOMICS,
      LOOMC_SPIRV_FEATURE_WORKGROUP_FLOAT16_ATOMICS,
      LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT16_ATOMIC_ADD,
      LOOMC_SPIRV_FEATURE_WORKGROUP_FLOAT16_ATOMIC_ADD,
      LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT32_ATOMICS,
      LOOMC_SPIRV_FEATURE_WORKGROUP_FLOAT32_ATOMICS,
      LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT32_ATOMIC_ADD,
      LOOMC_SPIRV_FEATURE_WORKGROUP_FLOAT32_ATOMIC_ADD,
      LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT64_ATOMICS,
      LOOMC_SPIRV_FEATURE_WORKGROUP_FLOAT64_ATOMICS,
      LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT64_ATOMIC_ADD,
      LOOMC_SPIRV_FEATURE_WORKGROUP_FLOAT64_ATOMIC_ADD,
      LOOMC_SPIRV_FEATURE_FLOAT32_DENORM_PRESERVE,
      LOOMC_SPIRV_FEATURE_GROUP_NON_UNIFORM_BALLOT,
      LOOMC_SPIRV_FEATURE_GROUP_NON_UNIFORM_VOTE,
      LOOMC_SPIRV_FEATURE_FLOAT16_64_DENORM_PRESERVE,
      LOOMC_SPIRV_FEATURE_FLOAT16_64_ROUNDING_RTE,
      LOOMC_SPIRV_FEATURE_FLOAT32_ROUNDING_RTE,
      LOOMC_SPIRV_FEATURE_FLOAT16_SIGNED_ZERO_INF_NAN_PRESERVE,
      LOOMC_SPIRV_FEATURE_FLOAT32_SIGNED_ZERO_INF_NAN_PRESERVE,
      LOOMC_SPIRV_FEATURE_FLOAT64_SIGNED_ZERO_INF_NAN_PRESERVE,
  };
  loomc_spirv_feature_fact_t facts[sizeof(features) / sizeof(features[0])] = {};
  for (size_t i = 0; i < sizeof(features) / sizeof(features[0]); ++i) {
    facts[i] = {
        .feature = features[i],
        .state = LOOMC_TARGET_FACT_STATE_TRUE,
        .provenance = loomc_make_cstring_view("programmatic-profile"),
    };
  }
  loomc_spirv_profile_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("all-compiler-features"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_VULKAN_1_3_BDA,
      .feature_facts = facts,
      .feature_fact_count = sizeof(facts) / sizeof(facts[0]),
      .limit_facts = nullptr,
      .limit_fact_count = 0,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
  };
  TargetProfilePtr profile =
      CreateSpirvProfile(target_environment.get(), &options);

  for (loomc_spirv_feature_t feature : features) {
    loomc_target_fact_state_t state = LOOMC_TARGET_FACT_STATE_UNKNOWN;
    LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_feature(profile.get(),
                                                             feature, &state));
    EXPECT_EQ(state, LOOMC_TARGET_FACT_STATE_TRUE);
  }
}

TEST(TargetSpirvProfileTest, RefinesPresetWithExplicitTrueFact) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_spirv_feature_fact_t facts[] = {
      {
          .feature = LOOMC_SPIRV_FEATURE_FLOAT16,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .provenance = loomc_make_cstring_view("vulkaninfo:shaderFloat16"),
      },
  };
  loomc_spirv_profile_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("offline-vulkan13-f16"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_VULKAN_1_3_BDA,
      .feature_facts = facts,
      .feature_fact_count = 1,
      .limit_facts = nullptr,
      .limit_fact_count = 0,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
  };
  TargetProfilePtr profile =
      CreateSpirvProfile(target_environment.get(), &options);
  const loom_target_bundle_t* bundle = loom_target_profile_bundle(
      loomc_target_profile_loom_target_profile(profile.get()));
  ASSERT_NE(bundle, nullptr);
  EXPECT_NE(bundle->config->contract_feature_bits &
                loomc_spirv_feature_bit(LOOMC_SPIRV_FEATURE_FLOAT16),
            0u);

  loomc_target_fact_state_t state = LOOMC_TARGET_FACT_STATE_UNKNOWN;
  LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_feature(
      profile.get(), LOOMC_SPIRV_FEATURE_FLOAT16, &state));
  EXPECT_EQ(state, LOOMC_TARGET_FACT_STATE_TRUE);
  EXPECT_TRUE(ProfileHasCapability(profile.get(), kSpirvCapabilityFloat16));
}

TEST(TargetSpirvProfileTest, QueriesCooperativePropertyRows) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_spirv_feature_fact_t facts[] = {
      {
          .feature = LOOMC_SPIRV_FEATURE_FLOAT16,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .provenance = loomc_make_cstring_view("vulkaninfo:shaderFloat16"),
      },
      {
          .feature = LOOMC_SPIRV_FEATURE_COOPERATIVE_MATRIX_KHR,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .provenance = loomc_make_cstring_view("vulkaninfo:cooperativeMatrix"),
      },
      {
          .feature = LOOMC_SPIRV_FEATURE_COOPERATIVE_VECTOR_NV,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .provenance =
              loomc_make_cstring_view("vulkaninfo:cooperativeVectorNV"),
      },
  };
  loomc_spirv_profile_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("offline-vulkan13-coop"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_VULKAN_1_3_BDA,
      .feature_facts = facts,
      .feature_fact_count = 3,
      .limit_facts = nullptr,
      .limit_fact_count = 0,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
  };
  TargetProfilePtr profile =
      CreateSpirvProfile(target_environment.get(), &options);

  loomc_spirv_profile_info_t info = {};
  LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_info(profile.get(), &info));
  EXPECT_GE(info.cooperative_matrix_row_count, 1u);
  EXPECT_GE(info.cooperative_vector_row_count, 1u);

  loomc_spirv_cooperative_matrix_row_t matrix_row = {};
  ASSERT_TRUE(FindCooperativeMatrixRow(profile.get(), kF16CooperativeMatrixRow,
                                       &matrix_row));
  EXPECT_EQ(matrix_row.state, LOOMC_TARGET_FACT_STATE_TRUE);
  EXPECT_TRUE(loomc_string_view_is_empty(matrix_row.provenance));
  EXPECT_EQ(
      matrix_row.required_features,
      loomc_spirv_feature_bit(LOOMC_SPIRV_FEATURE_COOPERATIVE_MATRIX_KHR) |
          loomc_spirv_feature_bit(LOOMC_SPIRV_FEATURE_FLOAT16));
  EXPECT_EQ(matrix_row.m_size, 16u);
  EXPECT_EQ(matrix_row.n_size, 16u);
  EXPECT_EQ(matrix_row.k_size, 16u);
  EXPECT_EQ(matrix_row.lhs_type, LOOMC_SPIRV_SCALAR_TYPE_F16);
  EXPECT_EQ(matrix_row.rhs_type, LOOMC_SPIRV_SCALAR_TYPE_F16);
  EXPECT_EQ(matrix_row.accumulator_type, LOOMC_SPIRV_SCALAR_TYPE_F32);
  EXPECT_EQ(matrix_row.result_type, LOOMC_SPIRV_SCALAR_TYPE_F32);
  EXPECT_EQ(matrix_row.scope, LOOMC_SPIRV_SCOPE_SUBGROUP);
  EXPECT_NE(matrix_row.layout_flags &
                LOOMC_SPIRV_COOPERATIVE_MATRIX_LAYOUT_ROW_MAJOR_BIT,
            0u);
  EXPECT_NE(matrix_row.layout_flags &
                LOOMC_SPIRV_COOPERATIVE_MATRIX_LAYOUT_COLUMN_MAJOR_BIT,
            0u);
  EXPECT_NE(matrix_row.storage_class_flags &
                LOOMC_SPIRV_STORAGE_CLASS_BIT_PHYSICAL_STORAGE_BUFFER,
            0u);
  EXPECT_EQ(matrix_row.operand_flags, 0u);

  loomc_spirv_cooperative_vector_row_t vector_row = {};
  ASSERT_TRUE(FindCooperativeVectorRow(
      profile.get(), kPackedS8CooperativeVectorRow, &vector_row));
  EXPECT_EQ(vector_row.state, LOOMC_TARGET_FACT_STATE_TRUE);
  EXPECT_TRUE(loomc_string_view_is_empty(vector_row.provenance));
  EXPECT_EQ(vector_row.required_features,
            loomc_spirv_feature_bit(LOOMC_SPIRV_FEATURE_COOPERATIVE_VECTOR_NV));
  EXPECT_EQ(vector_row.m_size, 32u);
  EXPECT_EQ(vector_row.k_size, 32u);
  EXPECT_EQ(vector_row.input_type,
            LOOMC_SPIRV_COMPONENT_TYPE_UNSIGNED_INT32_NV);
  EXPECT_EQ(vector_row.input_interpretation,
            LOOMC_SPIRV_COMPONENT_TYPE_SIGNED_INT8_PACKED_NV);
  EXPECT_EQ(vector_row.matrix_interpretation,
            LOOMC_SPIRV_COMPONENT_TYPE_SIGNED_INT8_NV);
  EXPECT_EQ(vector_row.bias_interpretation,
            LOOMC_SPIRV_COMPONENT_TYPE_SIGNED_INT32_NV);
  EXPECT_EQ(vector_row.result_type, LOOMC_SPIRV_COMPONENT_TYPE_SIGNED_INT32_NV);
  EXPECT_NE(
      vector_row.matrix_layout_flags &
          LOOMC_SPIRV_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_BIT,
      0u);
  EXPECT_NE(vector_row.storage_class_flags &
                LOOMC_SPIRV_STORAGE_CLASS_BIT_PHYSICAL_STORAGE_BUFFER,
            0u);
  EXPECT_EQ(vector_row.flags, 0u);

  loomc_spirv_cooperative_matrix_row_t out_of_range_matrix_row = {};
  loomc_status_t matrix_status =
      loomc_spirv_target_profile_cooperative_matrix_row_at(
          profile.get(), info.cooperative_matrix_row_count,
          &out_of_range_matrix_row);
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_OUT_OF_RANGE, matrix_status);

  loomc_spirv_cooperative_vector_row_t out_of_range_vector_row = {};
  loomc_status_t vector_status =
      loomc_spirv_target_profile_cooperative_vector_row_at(
          profile.get(), info.cooperative_vector_row_count,
          &out_of_range_vector_row);
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_OUT_OF_RANGE, vector_status);
}

TEST(TargetSpirvProfileTest, ExplicitCooperativeRowsAnnotateModelRows) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_spirv_feature_fact_t facts[] = {
      {
          .feature = LOOMC_SPIRV_FEATURE_FLOAT16,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .provenance = loomc_make_cstring_view("probe:float16"),
      },
      {
          .feature = LOOMC_SPIRV_FEATURE_COOPERATIVE_MATRIX_KHR,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .provenance = loomc_make_cstring_view("probe:matrix"),
      },
  };
  loomc_spirv_profile_options_t model_options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(model_options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("cooperative-row-model"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_VULKAN_1_3_BDA,
      .feature_facts = facts,
      .feature_fact_count = 2,
      .limit_facts = nullptr,
      .limit_fact_count = 0,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
      .cooperative_matrix_rows = nullptr,
      .cooperative_matrix_row_count = 0,
      .cooperative_vector_rows = nullptr,
      .cooperative_vector_row_count = 0,
  };
  TargetProfilePtr model_profile =
      CreateSpirvProfile(target_environment.get(), &model_options);
  loomc_spirv_profile_info_t model_info = {};
  LOOMC_EXPECT_OK(
      loomc_spirv_target_profile_query_info(model_profile.get(), &model_info));

  loomc_spirv_cooperative_matrix_row_t explicit_row = {};
  ASSERT_TRUE(FindCooperativeMatrixRow(
      model_profile.get(), kF16CooperativeMatrixRow, &explicit_row));
  explicit_row.provenance = loomc_make_cstring_view("vulkaninfo:row[0]");

  loomc_spirv_profile_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("cooperative-row-annotated"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_VULKAN_1_3_BDA,
      .feature_facts = facts,
      .feature_fact_count = 2,
      .limit_facts = nullptr,
      .limit_fact_count = 0,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
      .cooperative_matrix_rows = &explicit_row,
      .cooperative_matrix_row_count = 1,
      .cooperative_vector_rows = nullptr,
      .cooperative_vector_row_count = 0,
  };
  TargetProfilePtr profile =
      CreateSpirvProfile(target_environment.get(), &options);
  loomc_spirv_profile_info_t info = {};
  LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_info(profile.get(), &info));
  EXPECT_EQ(info.cooperative_matrix_row_count,
            model_info.cooperative_matrix_row_count);

  loomc_spirv_cooperative_matrix_row_t matrix_row = {};
  ASSERT_TRUE(FindCooperativeMatrixRow(profile.get(), kF16CooperativeMatrixRow,
                                       &matrix_row));
  EXPECT_EQ(matrix_row.state, LOOMC_TARGET_FACT_STATE_TRUE);
  EXPECT_EQ(ToString(matrix_row.provenance), "vulkaninfo:row[0]");
}

TEST(TargetSpirvProfileTest, MatrixOperandFlagsMatchEveryComponentType) {
  TargetEnvironmentPtr environment = CreateSpirvTargetEnvironment();
  const loomc_spirv_cooperative_matrix_operand_flags_t signed_flags[] = {
      LOOMC_SPIRV_COOPERATIVE_MATRIX_OPERAND_A_SIGNED_COMPONENTS,
      LOOMC_SPIRV_COOPERATIVE_MATRIX_OPERAND_B_SIGNED_COMPONENTS,
      LOOMC_SPIRV_COOPERATIVE_MATRIX_OPERAND_C_SIGNED_COMPONENTS,
      LOOMC_SPIRV_COOPERATIVE_MATRIX_OPERAND_RESULT_SIGNED_COMPONENTS};
  for (auto type : {LOOMC_SPIRV_SCALAR_TYPE_F16, LOOMC_SPIRV_SCALAR_TYPE_F32,
                    LOOMC_SPIRV_SCALAR_TYPE_F64, LOOMC_SPIRV_SCALAR_TYPE_BF16,
                    LOOMC_SPIRV_SCALAR_TYPE_S8, LOOMC_SPIRV_SCALAR_TYPE_S16,
                    LOOMC_SPIRV_SCALAR_TYPE_S32, LOOMC_SPIRV_SCALAR_TYPE_S64,
                    LOOMC_SPIRV_SCALAR_TYPE_U8, LOOMC_SPIRV_SCALAR_TYPE_U16,
                    LOOMC_SPIRV_SCALAR_TYPE_U32, LOOMC_SPIRV_SCALAR_TYPE_U64}) {
    SCOPED_TRACE(type);
    for (auto state :
         {LOOMC_TARGET_FACT_STATE_TRUE, LOOMC_TARGET_FACT_STATE_FALSE}) {
      SCOPED_TRACE(state);
      auto row = MakeCustomMatrixRow(loomc_make_cstring_view("custom.matrix"),
                                     state, loomc_string_view_empty());
      row.lhs_type = row.rhs_type = row.accumulator_type = row.result_type =
          type;
      if (type == LOOMC_SPIRV_SCALAR_TYPE_S8 ||
          type == LOOMC_SPIRV_SCALAR_TYPE_S16 ||
          type == LOOMC_SPIRV_SCALAR_TYPE_S32 ||
          type == LOOMC_SPIRV_SCALAR_TYPE_S64) {
        for (auto flag : signed_flags) {
          row.operand_flags |= flag;
        }
      }
      const loomc_spirv_profile_options_t options = {
          .preset = LOOMC_SPIRV_PROFILE_PRESET_VULKAN_1_3_BDA,
          .cooperative_matrix_rows = &row,
          .cooperative_matrix_row_count = 1,
      };
      auto valid = CreateSpirvProfile(environment.get(), &options);
      ASSERT_NE(valid.get(), nullptr);
      for (auto flag : signed_flags) {
        SCOPED_TRACE(flag);
        row.operand_flags ^= flag;
        loomc_target_profile_t* profile = nullptr;
        loomc_result_t* result = nullptr;
        LOOMC_EXPECT_STATUS_IS(
            LOOMC_STATUS_INVALID_ARGUMENT,
            loomc_target_profile_create_spirv(environment.get(), &options,
                                              loomc_allocator_system(),
                                              &profile, &result));
        EXPECT_EQ(profile, nullptr);
        EXPECT_EQ(result, nullptr);
        loomc_target_profile_release(profile);
        loomc_result_release(result);
        row.operand_flags ^= flag;
      }
    }
  }
}

TEST(TargetSpirvProfileTest, AppliesExplicitCooperativeRowFacts) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_spirv_feature_fact_t facts[] = {
      {
          .feature = LOOMC_SPIRV_FEATURE_FLOAT16,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .provenance = loomc_make_cstring_view("probe:float16"),
      },
      {
          .feature = LOOMC_SPIRV_FEATURE_COOPERATIVE_MATRIX_KHR,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .provenance = loomc_make_cstring_view("probe:matrix"),
      },
      {
          .feature = LOOMC_SPIRV_FEATURE_COOPERATIVE_VECTOR_NV,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .provenance = loomc_make_cstring_view("probe:vector"),
      },
  };
  loomc_spirv_cooperative_matrix_row_t matrix_rows[] = {
      MakeCustomMatrixRow(
          loomc_make_cstring_view("probe.matrix.f16.8x8x16.f32.subgroup"),
          LOOMC_TARGET_FACT_STATE_TRUE,
          loomc_make_cstring_view("vulkaninfo:matrix-row")),
  };
  loomc_spirv_cooperative_vector_row_t vector_rows[] = {
      MakeCustomVectorRow(
          loomc_make_cstring_view("probe.vector.u32.64x32.s8_packed"),
          LOOMC_TARGET_FACT_STATE_TRUE,
          loomc_make_cstring_view("vulkaninfo:vector-row")),
  };
  loomc_spirv_profile_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("explicit-cooperative-rows"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_VULKAN_1_3_BDA,
      .feature_facts = facts,
      .feature_fact_count = 3,
      .limit_facts = nullptr,
      .limit_fact_count = 0,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
      .cooperative_matrix_rows = matrix_rows,
      .cooperative_matrix_row_count = 1,
      .cooperative_vector_rows = vector_rows,
      .cooperative_vector_row_count = 1,
  };
  TargetProfilePtr profile =
      CreateSpirvProfile(target_environment.get(), &options);

  loomc_spirv_cooperative_matrix_row_t matrix_row = {};
  ASSERT_TRUE(FindCooperativeMatrixRow(
      profile.get(), "probe.matrix.f16.8x8x16.f32.subgroup", &matrix_row));
  EXPECT_EQ(matrix_row.state, LOOMC_TARGET_FACT_STATE_TRUE);
  EXPECT_EQ(ToString(matrix_row.provenance), "vulkaninfo:matrix-row");
  EXPECT_EQ(matrix_row.m_size, 8u);
  EXPECT_EQ(matrix_row.n_size, 8u);
  EXPECT_EQ(matrix_row.k_size, 16u);
  EXPECT_EQ(matrix_row.layout_flags,
            LOOMC_SPIRV_COOPERATIVE_MATRIX_LAYOUT_ROW_MAJOR_BIT);
  EXPECT_EQ(matrix_row.storage_class_flags,
            LOOMC_SPIRV_STORAGE_CLASS_BIT_STORAGE_BUFFER);

  loomc_spirv_cooperative_vector_row_t vector_row = {};
  ASSERT_TRUE(FindCooperativeVectorRow(
      profile.get(), "probe.vector.u32.64x32.s8_packed", &vector_row));
  EXPECT_EQ(vector_row.state, LOOMC_TARGET_FACT_STATE_TRUE);
  EXPECT_EQ(ToString(vector_row.provenance), "vulkaninfo:vector-row");
  EXPECT_EQ(vector_row.m_size, 64u);
  EXPECT_EQ(vector_row.k_size, 32u);
  EXPECT_EQ(
      vector_row.matrix_layout_flags,
      LOOMC_SPIRV_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_BIT);
  EXPECT_EQ(vector_row.storage_class_flags,
            LOOMC_SPIRV_STORAGE_CLASS_BIT_PHYSICAL_STORAGE_BUFFER);
}

TEST(TargetSpirvProfileTest, UnavailableCooperativeRowsSuppressModelRows) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_spirv_feature_fact_t facts[] = {
      {
          .feature = LOOMC_SPIRV_FEATURE_FLOAT16,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .provenance = loomc_make_cstring_view("probe:float16"),
      },
      {
          .feature = LOOMC_SPIRV_FEATURE_COOPERATIVE_MATRIX_KHR,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .provenance = loomc_make_cstring_view("probe:matrix"),
      },
  };
  loomc_spirv_profile_options_t model_options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(model_options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("cooperative-row-model"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_VULKAN_1_3_BDA,
      .feature_facts = facts,
      .feature_fact_count = 2,
      .limit_facts = nullptr,
      .limit_fact_count = 0,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
      .cooperative_matrix_rows = nullptr,
      .cooperative_matrix_row_count = 0,
      .cooperative_vector_rows = nullptr,
      .cooperative_vector_row_count = 0,
  };
  TargetProfilePtr model_profile =
      CreateSpirvProfile(target_environment.get(), &model_options);
  loomc_spirv_cooperative_matrix_row_t unavailable_row = {};
  ASSERT_TRUE(FindCooperativeMatrixRow(
      model_profile.get(), kF16CooperativeMatrixRow, &unavailable_row));
  unavailable_row.state = LOOMC_TARGET_FACT_STATE_FALSE;
  unavailable_row.provenance = loomc_make_cstring_view("override:no-f16-row");

  loomc_spirv_profile_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("cooperative-row-unavailable"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_VULKAN_1_3_BDA,
      .feature_facts = facts,
      .feature_fact_count = 2,
      .limit_facts = nullptr,
      .limit_fact_count = 0,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
      .cooperative_matrix_rows = &unavailable_row,
      .cooperative_matrix_row_count = 1,
      .cooperative_vector_rows = nullptr,
      .cooperative_vector_row_count = 0,
  };
  TargetProfilePtr profile =
      CreateSpirvProfile(target_environment.get(), &options);

  loomc_spirv_cooperative_matrix_row_t matrix_row = {};
  ASSERT_TRUE(FindCooperativeMatrixRow(profile.get(), kF16CooperativeMatrixRow,
                                       &matrix_row));
  EXPECT_EQ(matrix_row.state, LOOMC_TARGET_FACT_STATE_FALSE);
  EXPECT_EQ(ToString(matrix_row.provenance), "override:no-f16-row");
}

TEST(TargetSpirvProfileTest,
     ReportsContradictoryCooperativeRowsWithProvenance) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  for (bool matrix : {false, true}) {
    for (bool different_key : {false, true}) {
      SCOPED_TRACE(matrix ? "matrix" : "vector");
      SCOPED_TRACE(different_key ? "same name, different key"
                                 : "opposite state");
      const auto name = loomc_make_cstring_view("probe.row.conflict");
      const auto first_provenance = loomc_make_cstring_view("probe:row");
      const auto second_provenance = loomc_make_cstring_view("override:row");
      const auto second_state = different_key ? LOOMC_TARGET_FACT_STATE_TRUE
                                              : LOOMC_TARGET_FACT_STATE_FALSE;
      loomc_spirv_cooperative_matrix_row_t matrix_rows[] = {
          MakeCustomMatrixRow(name, LOOMC_TARGET_FACT_STATE_TRUE,
                              first_provenance),
          MakeCustomMatrixRow(name, second_state, second_provenance),
      };
      loomc_spirv_cooperative_vector_row_t vector_rows[] = {
          MakeCustomVectorRow(name, LOOMC_TARGET_FACT_STATE_TRUE,
                              first_provenance),
          MakeCustomVectorRow(name, second_state, second_provenance),
      };
      if (different_key) {
        matrix_rows[1].m_size *= 2;
        vector_rows[1].m_size *= 2;
      }
      loomc_spirv_profile_options_t options = {
          .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
          .structure_size = sizeof(options),
          .identifier = loomc_make_cstring_view("contradictory-rows"),
      };
      if (matrix) {
        options.cooperative_matrix_rows = matrix_rows;
        options.cooperative_matrix_row_count = 2;
      } else {
        options.cooperative_vector_rows = vector_rows;
        options.cooperative_vector_row_count = 2;
      }
      loomc_target_profile_t* profile = nullptr;
      loomc_result_t* result = nullptr;
      LOOMC_EXPECT_OK(loomc_target_profile_create_spirv(
          target_environment.get(), &options, loomc_allocator_system(),
          &profile, &result));
      TargetProfilePtr owned_profile(profile);
      ResultPtr owned_result(result);
      EXPECT_EQ(profile, nullptr);
      ExpectFailedResult(result, different_key ? "SPIRV/042" : "SPIRV/041");
      const loomc_diagnostic_t* diagnostic =
          loomc_result_diagnostic_at(result, 0);
      ASSERT_NE(diagnostic, nullptr);
      ExpectDiagnosticParameter(diagnostic, "row_kind",
                                matrix ? "matrix" : "vector");
      ExpectDiagnosticParameter(diagnostic, "first_provenance", "probe:row");
      ExpectDiagnosticParameter(diagnostic, "second_provenance",
                                "override:row");
      if (different_key) {
        ExpectDiagnosticParameter(diagnostic, "name", "probe.row.conflict");
      } else {
        ExpectDiagnosticParameter(diagnostic, "first_state", "true");
        ExpectDiagnosticParameter(diagnostic, "second_state", "false");
      }
    }
  }
}

TEST(TargetSpirvProfileTest, RefinesCooperativeRowsWithOwnedProvenance) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_spirv_feature_fact_t facts[] = {
      {
          .feature = LOOMC_SPIRV_FEATURE_FLOAT16,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .provenance = loomc_make_cstring_view("probe:float16"),
      },
      {
          .feature = LOOMC_SPIRV_FEATURE_COOPERATIVE_MATRIX_KHR,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .provenance = loomc_make_cstring_view("probe:matrix"),
      },
  };
  const loomc_spirv_feature_fact_t unavailable = {
      .feature = LOOMC_SPIRV_FEATURE_FLOAT64,
      .state = LOOMC_TARGET_FACT_STATE_FALSE,
      .provenance = loomc_make_cstring_view("device:no-f64"),
  };
  std::string provenance = "base:matrix-row";
  loomc_spirv_cooperative_matrix_row_t matrix_rows[] = {
      MakeCustomMatrixRow(
          loomc_make_cstring_view("probe.matrix.refine"),
          LOOMC_TARGET_FACT_STATE_TRUE,
          loomc_make_string_view(provenance.data(), provenance.size())),
  };
  loomc_spirv_profile_options_t base_options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(base_options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("base-cooperative-row"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_VULKAN_1_3_BDA,
      .feature_facts = facts,
      .feature_fact_count = 2,
      .limit_facts = nullptr,
      .limit_fact_count = 0,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
      .cooperative_matrix_rows = matrix_rows,
      .cooperative_matrix_row_count = 1,
      .cooperative_vector_rows = nullptr,
      .cooperative_vector_row_count = 0,
  };
  TargetProfilePtr base_profile =
      CreateSpirvProfile(target_environment.get(), &base_options);
  for (char& character : provenance) {
    character = 'x';
  }
  loomc_spirv_profile_options_t negative_options = {
      .feature_facts = &unavailable,
      .feature_fact_count = 1,
  };
  base_profile = RefineSpirvProfile(base_profile.get(), &negative_options);
  loomc_target_profile_t* raw_capacity = nullptr;
  LOOMC_ASSERT_OK(loomc_target_profile_refine_execution_unit_count(
      base_profile.get(), 40, loomc_allocator_system(), &raw_capacity));
  TargetProfilePtr capacity(raw_capacity);
  base_profile.reset();
  TargetProfilePtr refined_profile =
      RefineSpirvProfile(capacity.get(), /*options=*/nullptr);
  capacity.reset();
  EXPECT_EQ(loomc_target_profile_loom_target_profile(refined_profile.get())
                ->target_bundle->snapshot->execution_unit_count,
            40u);
  loomc_target_fact_state_t state = LOOMC_TARGET_FACT_STATE_UNKNOWN;
  LOOMC_ASSERT_OK(loomc_spirv_target_profile_query_feature(
      refined_profile.get(), LOOMC_SPIRV_FEATURE_FLOAT64, &state));
  EXPECT_EQ(state, LOOMC_TARGET_FACT_STATE_FALSE);

  loomc_spirv_cooperative_matrix_row_t matrix_row = {};
  ASSERT_TRUE(FindCooperativeMatrixRow(refined_profile.get(),
                                       "probe.matrix.refine", &matrix_row));
  EXPECT_EQ(matrix_row.state, LOOMC_TARGET_FACT_STATE_TRUE);
  EXPECT_EQ(ToString(matrix_row.provenance), "base:matrix-row");
}

TEST(TargetSpirvProfileTest, PreservesKnownFalseFeaturesThroughRefinement) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  for (uint32_t i = LOOMC_SPIRV_FEATURE_UNKNOWN + 1;
       i < LOOMC_SPIRV_FEATURE_COUNT; ++i) {
    SCOPED_TRACE(i);
    loomc_spirv_feature_fact_t fact = {
        .feature = static_cast<loomc_spirv_feature_t>(i),
        .state = LOOMC_TARGET_FACT_STATE_FALSE,
        .provenance = loomc_make_cstring_view("device:unsupported"),
    };
    loomc_spirv_profile_options_t options = {
        .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
        .structure_size = sizeof(options),
        .identifier = loomc_make_cstring_view("partial-profile"),
        .feature_facts = &fact,
        .feature_fact_count = 1,
    };
    TargetProfilePtr base_profile =
        CreateSpirvProfile(target_environment.get(), &options);
    TargetProfilePtr profile =
        RefineSpirvProfile(base_profile.get(), /*options=*/nullptr);
    base_profile.reset();

    for (uint32_t j = LOOMC_SPIRV_FEATURE_UNKNOWN + 1;
         j < LOOMC_SPIRV_FEATURE_COUNT; ++j) {
      loomc_target_fact_state_t state = LOOMC_TARGET_FACT_STATE_UNKNOWN;
      LOOMC_ASSERT_OK(loomc_spirv_target_profile_query_feature(
          profile.get(), static_cast<loomc_spirv_feature_t>(j), &state));
      EXPECT_EQ(state, i == j ? LOOMC_TARGET_FACT_STATE_FALSE
                              : LOOMC_TARGET_FACT_STATE_UNKNOWN);
    }
    EXPECT_FALSE(ProfileHasCapability(profile.get(), kSpirvCapabilityFloat64));

    // A conflicting refinement retains the original observation's provenance
    // after releasing the profile that first owned it.
    fact.state = LOOMC_TARGET_FACT_STATE_TRUE;
    fact.provenance = loomc_make_cstring_view("override:supported");
    loomc_target_profile_t* conflicting_profile = nullptr;
    loomc_result_t* result = nullptr;
    LOOMC_ASSERT_OK(loomc_spirv_target_profile_refine(
        profile.get(), &options, loomc_allocator_system(), &conflicting_profile,
        &result));
    TargetProfilePtr conflicting_profile_ptr(conflicting_profile);
    ResultPtr result_ptr(result);
    EXPECT_EQ(conflicting_profile, nullptr);
    ExpectFailedResult(result_ptr.get(), "SPIRV/035");
    const loomc_diagnostic_t* diagnostic =
        loomc_result_diagnostic_at(result_ptr.get(), 0);
    ASSERT_NE(diagnostic, nullptr);
    EXPECT_THAT(ToString(diagnostic->message),
                ::testing::HasSubstr("device:unsupported"));
    EXPECT_THAT(ToString(diagnostic->message),
                ::testing::HasSubstr("override:supported"));
  }
}

TEST(TargetSpirvProfileTest, ReportsContradictoryFactsWithProvenance) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_spirv_feature_fact_t facts[] = {
      {
          .feature = LOOMC_SPIRV_FEATURE_FLOAT16,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .provenance = loomc_make_cstring_view("probe:a"),
      },
      {
          .feature = LOOMC_SPIRV_FEATURE_FLOAT16,
          .state = LOOMC_TARGET_FACT_STATE_FALSE,
          .provenance = loomc_make_cstring_view("override:b"),
      },
  };
  loomc_spirv_profile_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("contradiction"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_NONE,
      .feature_facts = facts,
      .feature_fact_count = 2,
      .limit_facts = nullptr,
      .limit_fact_count = 0,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
  };
  loomc_target_profile_t* profile = nullptr;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_target_profile_create_spirv(
      target_environment.get(), &options, loomc_allocator_system(), &profile,
      &result);
  LOOMC_EXPECT_OK(status);
  TargetProfilePtr profile_ptr(profile);
  ResultPtr result_ptr(result);
  EXPECT_EQ(profile_ptr.get(), nullptr);
  ExpectFailedResult(result_ptr.get(), "SPIRV/035");
  const loomc_diagnostic_t* diagnostic =
      loomc_result_diagnostic_at(result_ptr.get(), 0);
  ASSERT_NE(diagnostic, nullptr);
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("contradictory facts"));
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("spirv.float16"));
  EXPECT_THAT(ToString(diagnostic->message), ::testing::HasSubstr("probe:a"));
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("override:b"));
}

TEST(TargetSpirvProfileTest, ReportsContradictoryLimitFactsWithProvenance) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_spirv_limit_fact_t limits[] = {
      {
          .limit = LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_STORAGE_BYTES,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = UINT64_C(49152),
          .provenance = loomc_make_cstring_view("probe:a"),
      },
      {
          .limit = LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_STORAGE_BYTES,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = UINT64_C(32768),
          .provenance = loomc_make_cstring_view("override:b"),
      },
  };
  loomc_spirv_profile_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("contradictory-limits"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_NONE,
      .feature_facts = nullptr,
      .feature_fact_count = 0,
      .limit_facts = limits,
      .limit_fact_count = 2,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
  };
  loomc_target_profile_t* profile = nullptr;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_target_profile_create_spirv(
      target_environment.get(), &options, loomc_allocator_system(), &profile,
      &result);
  LOOMC_EXPECT_OK(status);
  TargetProfilePtr profile_ptr(profile);
  ResultPtr result_ptr(result);
  EXPECT_EQ(profile_ptr.get(), nullptr);
  ExpectFailedResult(result_ptr.get(), "SPIRV/037");
  const loomc_diagnostic_t* diagnostic =
      loomc_result_diagnostic_at(result_ptr.get(), 0);
  ASSERT_NE(diagnostic, nullptr);
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("contradictory values"));
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("spirv.max_workgroup_storage_bytes"));
  EXPECT_THAT(ToString(diagnostic->message), ::testing::HasSubstr("probe:a"));
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("override:b"));
  EXPECT_THAT(ToString(diagnostic->message), ::testing::HasSubstr("49152"));
  EXPECT_THAT(ToString(diagnostic->message), ::testing::HasSubstr("32768"));
}

TEST(TargetSpirvProfileTest,
     ReportsRefinementContradictionsWithBaseProvenance) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  std::string base_provenance = "base:subgroup";
  loomc_spirv_limit_fact_t base_limits[] = {
      {
          .limit = LOOMC_SPIRV_LIMIT_SUBGROUP_SIZE,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = 32,
          .provenance = loomc_make_string_view(base_provenance.data(),
                                               base_provenance.size()),
      },
  };
  loomc_spirv_profile_options_t base_options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(base_options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("refine-contradiction-base"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_NONE,
      .feature_facts = nullptr,
      .feature_fact_count = 0,
      .limit_facts = base_limits,
      .limit_fact_count = 1,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
  };
  TargetProfilePtr base_profile =
      CreateSpirvProfile(target_environment.get(), &base_options);
  for (char& character : base_provenance) {
    character = 'x';
  }

  loomc_spirv_limit_fact_t refine_limits[] = {
      {
          .limit = LOOMC_SPIRV_LIMIT_SUBGROUP_SIZE,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = 64,
          .provenance = loomc_make_cstring_view("refine:subgroup"),
      },
  };
  loomc_spirv_profile_options_t refine_options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(refine_options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("refine-contradiction"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_NONE,
      .feature_facts = nullptr,
      .feature_fact_count = 0,
      .limit_facts = refine_limits,
      .limit_fact_count = 1,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
  };
  loomc_target_profile_t* refined_profile = nullptr;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_spirv_target_profile_refine(
      base_profile.get(), &refine_options, loomc_allocator_system(),
      &refined_profile, &result);
  LOOMC_EXPECT_OK(status);
  TargetProfilePtr refined_profile_ptr(refined_profile);
  ResultPtr result_ptr(result);
  EXPECT_EQ(refined_profile_ptr.get(), nullptr);
  ExpectFailedResult(result_ptr.get(), "SPIRV/037");
  const loomc_diagnostic_t* diagnostic =
      loomc_result_diagnostic_at(result_ptr.get(), 0);
  ASSERT_NE(diagnostic, nullptr);
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("contradictory values"));
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("base:subgroup"));
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("refine:subgroup"));
}

TEST(TargetSpirvProfileTest,
     ReportsContradictoryEnvironmentFactsWithProvenance) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_spirv_environment_fact_t environment[] = {
      {
          .environment = LOOMC_SPIRV_ENVIRONMENT_MAX_SPIRV_VERSION,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = kSpirvVersion13,
          .provenance = loomc_make_cstring_view("probe:a"),
      },
      {
          .environment = LOOMC_SPIRV_ENVIRONMENT_MAX_SPIRV_VERSION,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = kSpirvVersion10,
          .provenance = loomc_make_cstring_view("override:b"),
      },
  };
  loomc_spirv_profile_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("contradictory-environment"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_NONE,
      .feature_facts = nullptr,
      .feature_fact_count = 0,
      .limit_facts = nullptr,
      .limit_fact_count = 0,
      .environment_facts = environment,
      .environment_fact_count = 2,
  };
  loomc_target_profile_t* profile = nullptr;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_target_profile_create_spirv(
      target_environment.get(), &options, loomc_allocator_system(), &profile,
      &result);
  LOOMC_EXPECT_OK(status);
  TargetProfilePtr profile_ptr(profile);
  ResultPtr result_ptr(result);
  EXPECT_EQ(profile_ptr.get(), nullptr);
  ExpectFailedResult(result_ptr.get(), "SPIRV/037");
  const loomc_diagnostic_t* diagnostic =
      loomc_result_diagnostic_at(result_ptr.get(), 0);
  ASSERT_NE(diagnostic, nullptr);
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("contradictory values"));
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("spirv.max_spirv_version"));
  EXPECT_THAT(ToString(diagnostic->message), ::testing::HasSubstr("probe:a"));
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("override:b"));
}

TEST(TargetSpirvProfileTest, ValidatesSubgroupWidthFamily) {
  TargetEnvironmentPtr environment = CreateSpirvTargetEnvironment();
  for (auto identifier : {LOOMC_SPIRV_LIMIT_SUBGROUP_SIZE,
                          LOOMC_SPIRV_LIMIT_DEFAULT_SUBGROUP_SIZE,
                          LOOMC_SPIRV_LIMIT_MIN_SUBGROUP_SIZE,
                          LOOMC_SPIRV_LIMIT_MAX_SUBGROUP_SIZE}) {
    SCOPED_TRACE(identifier);
    for (uint32_t width : {0u, 1u, 2u, 4u, 8u, 16u, 32u, 48u, 64u, 128u}) {
      SCOPED_TRACE(width);
      const loomc_spirv_limit_fact_t limit = {
          .limit = identifier,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = width,
          .provenance = loomc_make_cstring_view("device:width"),
      };
      const loomc_spirv_profile_options_t options = {
          .preset = LOOMC_SPIRV_PROFILE_PRESET_VULKAN_1_3_BDA,
          .limit_facts = &limit,
          .limit_fact_count = 1,
      };
      loomc_target_profile_t* profile = nullptr;
      loomc_result_t* result = nullptr;
      LOOMC_EXPECT_OK(loomc_target_profile_create_spirv(
          environment.get(), &options, loomc_allocator_system(), &profile,
          &result));
      TargetProfilePtr owned_profile(profile);
      ResultPtr owned_result(result);
      if (width == 0 || width == 48) {
        EXPECT_EQ(profile, nullptr);
        ExpectFailedResult(result, width == 0 ? "SPIRV/036" : "SPIRV/039");
      } else {
        ASSERT_NE(profile, nullptr);
        ExpectSucceededResult(result);
        ExpectLimitValue(profile, identifier, LOOMC_TARGET_FACT_STATE_TRUE,
                         width);
      }
    }
  }
}

TEST(TargetSpirvProfileTest, ValidatesSubgroupRangeRelationships) {
  TargetEnvironmentPtr environment = CreateSpirvTargetEnvironment();
  for (auto identifier : {LOOMC_SPIRV_LIMIT_SUBGROUP_SIZE,
                          LOOMC_SPIRV_LIMIT_DEFAULT_SUBGROUP_SIZE}) {
    for (uint32_t width : {16u, 32u, 64u, 128u}) {
      SCOPED_TRACE(identifier);
      SCOPED_TRACE(width);
      const loomc_spirv_limit_fact_t limits[] = {
          {
              .limit = LOOMC_SPIRV_LIMIT_MIN_SUBGROUP_SIZE,
              .state = LOOMC_TARGET_FACT_STATE_TRUE,
              .value = 32,
          },
          {
              .limit = LOOMC_SPIRV_LIMIT_MAX_SUBGROUP_SIZE,
              .state = LOOMC_TARGET_FACT_STATE_TRUE,
              .value = 64,
          },
          {
              .limit = identifier,
              .state = LOOMC_TARGET_FACT_STATE_TRUE,
              .value = width,
          },
      };
      const loomc_spirv_profile_options_t options = {
          .preset = LOOMC_SPIRV_PROFILE_PRESET_VULKAN_1_3_BDA,
          .limit_facts = limits,
          .limit_fact_count = 3,
      };
      loomc_target_profile_t* profile = nullptr;
      loomc_result_t* result = nullptr;
      LOOMC_EXPECT_OK(loomc_target_profile_create_spirv(
          environment.get(), &options, loomc_allocator_system(), &profile,
          &result));
      TargetProfilePtr owned_profile(profile);
      ResultPtr owned_result(result);
      if (width < 32 || width > 64) {
        EXPECT_EQ(profile, nullptr);
        ExpectFailedResult(result, "SPIRV/040");
      } else {
        ASSERT_NE(profile, nullptr);
        ExpectSucceededResult(result);
      }
    }
  }
  const loomc_spirv_limit_fact_t reversed[] = {
      {
          .limit = LOOMC_SPIRV_LIMIT_MIN_SUBGROUP_SIZE,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = 64,
      },
      {
          .limit = LOOMC_SPIRV_LIMIT_MAX_SUBGROUP_SIZE,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = 32,
      },
  };
  const loomc_spirv_profile_options_t options = {
      .limit_facts = reversed,
      .limit_fact_count = 2,
  };
  loomc_target_profile_t* profile = nullptr;
  loomc_result_t* result = nullptr;
  LOOMC_EXPECT_OK(loomc_target_profile_create_spirv(environment.get(), &options,
                                                    loomc_allocator_system(),
                                                    &profile, &result));
  TargetProfilePtr owned_profile(profile);
  ResultPtr owned_result(result);
  EXPECT_EQ(profile, nullptr);
  ExpectFailedResult(result, "SPIRV/040");
}

TEST(TargetSpirvProfileTest, ReportsInvalidZeroLimitValuesAsResult) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_spirv_limit_fact_t limits[] = {
      {
          .limit = LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_SIZE_X,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = 0,
          .provenance = loomc_make_cstring_view("probe:zero"),
      },
  };
  loomc_spirv_profile_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("invalid-zero-limit"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_NONE,
      .feature_facts = nullptr,
      .feature_fact_count = 0,
      .limit_facts = limits,
      .limit_fact_count = 1,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
  };
  loomc_target_profile_t* profile = nullptr;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_target_profile_create_spirv(
      target_environment.get(), &options, loomc_allocator_system(), &profile,
      &result);
  LOOMC_EXPECT_OK(status);
  TargetProfilePtr profile_ptr(profile);
  ResultPtr result_ptr(result);
  EXPECT_EQ(profile_ptr.get(), nullptr);
  ExpectFailedResult(result_ptr.get(), "SPIRV/036");
  const loomc_diagnostic_t* diagnostic =
      loomc_result_diagnostic_at(result_ptr.get(), 0);
  ASSERT_NE(diagnostic, nullptr);
  EXPECT_THAT(ToString(diagnostic->message), ::testing::HasSubstr("value 0"));
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("spirv.max_workgroup_size_x"));
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("probe:zero"));
}

TEST(TargetSpirvProfileTest, ReportsOutOfRangeLimitValuesAsResult) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_spirv_limit_fact_t limits[] = {
      {
          .limit = LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_COUNT_X,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = UINT64_C(0x100000000),
          .provenance = loomc_make_cstring_view("probe:too-large"),
      },
  };
  loomc_spirv_profile_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("out-of-range-limit"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_NONE,
      .feature_facts = nullptr,
      .feature_fact_count = 0,
      .limit_facts = limits,
      .limit_fact_count = 1,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
  };
  loomc_target_profile_t* profile = nullptr;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_target_profile_create_spirv(
      target_environment.get(), &options, loomc_allocator_system(), &profile,
      &result);
  LOOMC_EXPECT_OK(status);
  TargetProfilePtr profile_ptr(profile);
  ResultPtr result_ptr(result);
  EXPECT_EQ(profile_ptr.get(), nullptr);
  ExpectFailedResult(result_ptr.get(), "SPIRV/036");
  const loomc_diagnostic_t* diagnostic =
      loomc_result_diagnostic_at(result_ptr.get(), 0);
  ASSERT_NE(diagnostic, nullptr);
  EXPECT_THAT(
      ToString(diagnostic->message),
      ::testing::HasSubstr("outside the supported range [1, 4294967295]"));
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("spirv.max_workgroup_count_x"));
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("probe:too-large"));
}

TEST(TargetSpirvProfileTest, NumericLimitRangesMatchIRRepresentation) {
  auto environment = CreateSpirvTargetEnvironment();
  for (int i = 1; i < LOOMC_SPIRV_LIMIT_COUNT; ++i) {
    const auto limit = static_cast<loomc_spirv_limit_t>(i);
    SCOPED_TRACE(limit);
    const uint64_t numeric_maximum =
        limit == LOOMC_SPIRV_LIMIT_MAX_FLAT_GRID_SIZE ||
                limit == LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_STORAGE_BYTES
            ? static_cast<uint64_t>(INT64_MAX)
            : UINT32_MAX;
    const bool subgroup_width =
        limit == LOOMC_SPIRV_LIMIT_SUBGROUP_SIZE ||
        limit == LOOMC_SPIRV_LIMIT_DEFAULT_SUBGROUP_SIZE ||
        limit == LOOMC_SPIRV_LIMIT_MIN_SUBGROUP_SIZE ||
        limit == LOOMC_SPIRV_LIMIT_MAX_SUBGROUP_SIZE;
    const uint64_t maximum =
        subgroup_width ? uint64_t{1} << 31 : numeric_maximum;
    loomc_spirv_limit_fact_t fact = {
        .limit = limit,
        .state = LOOMC_TARGET_FACT_STATE_TRUE,
        .value = maximum,
    };
    const loomc_spirv_profile_options_t options = {
        .preset = LOOMC_SPIRV_PROFILE_PRESET_VULKAN_1_3_BDA,
        .limit_facts = &fact,
        .limit_fact_count = 1,
    };
    auto valid = CreateSpirvProfile(environment.get(), &options);
    ASSERT_NE(valid.get(), nullptr);
    ExpectLimitValue(valid.get(), limit, LOOMC_TARGET_FACT_STATE_TRUE, maximum);
    fact.value = numeric_maximum + 1;
    loomc_target_profile_t* profile = nullptr;
    loomc_result_t* result = nullptr;
    LOOMC_ASSERT_OK(loomc_target_profile_create_spirv(
        environment.get(), &options, loomc_allocator_system(), &profile,
        &result));
    TargetProfilePtr profile_ptr(profile);
    ResultPtr result_ptr(result);
    EXPECT_EQ(profile, nullptr);
    ExpectFailedResult(result, "SPIRV/036");
    EXPECT_THAT(ToString(loomc_result_diagnostic_at(result, 0)->message),
                ::testing::HasSubstr("range"));
  }
}

TEST(TargetSpirvProfileTest, ReportsEnvironmentVersionTooLowAsResult) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_spirv_environment_fact_t environment[] = {
      {
          .environment = LOOMC_SPIRV_ENVIRONMENT_MAX_SPIRV_VERSION,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .value = kSpirvVersion10,
          .provenance = loomc_make_cstring_view("vulkaninfo:apiVersion"),
      },
  };
  loomc_spirv_profile_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("vulkan13-on-spirv10"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_VULKAN_1_3_BDA,
      .feature_facts = nullptr,
      .feature_fact_count = 0,
      .limit_facts = nullptr,
      .limit_fact_count = 0,
      .environment_facts = environment,
      .environment_fact_count = 1,
  };
  loomc_target_profile_t* profile = nullptr;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_target_profile_create_spirv(
      target_environment.get(), &options, loomc_allocator_system(), &profile,
      &result);
  LOOMC_EXPECT_OK(status);
  TargetProfilePtr profile_ptr(profile);
  ResultPtr result_ptr(result);
  EXPECT_EQ(profile_ptr.get(), nullptr);
  ExpectFailedResult(result_ptr.get(), "SPIRV/038");
  const loomc_diagnostic_t* diagnostic =
      loomc_result_diagnostic_at(result_ptr.get(), 0);
  ASSERT_NE(diagnostic, nullptr);
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("requires SPIR-V version"));
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("spirv.max_spirv_version"));
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("vulkaninfo:apiVersion"));
}

TEST(TargetSpirvProfileTest, ReportsMissingFeatureDependenciesAsResult) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  loomc_spirv_feature_fact_t facts[] = {
      {
          .feature = LOOMC_SPIRV_FEATURE_PHYSICAL_STORAGE_BUFFER,
          .state = LOOMC_TARGET_FACT_STATE_TRUE,
          .provenance =
              loomc_make_cstring_view("override:physical-storage-buffer"),
      },
  };
  loomc_spirv_profile_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_PROFILE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("missing-dependency"),
      .preset = LOOMC_SPIRV_PROFILE_PRESET_NONE,
      .feature_facts = facts,
      .feature_fact_count = 1,
      .limit_facts = nullptr,
      .limit_fact_count = 0,
      .environment_facts = nullptr,
      .environment_fact_count = 0,
  };
  loomc_target_profile_t* profile = nullptr;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_target_profile_create_spirv(
      target_environment.get(), &options, loomc_allocator_system(), &profile,
      &result);
  LOOMC_EXPECT_OK(status);
  TargetProfilePtr profile_ptr(profile);
  ResultPtr result_ptr(result);
  EXPECT_EQ(profile_ptr.get(), nullptr);
  ExpectFailedResult(result_ptr.get(), "SPIRV/034");
  const loomc_diagnostic_t* diagnostic =
      loomc_result_diagnostic_at(result_ptr.get(), 0);
  ASSERT_NE(diagnostic, nullptr);
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("requires feature"));
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("spirv.physical_storage_buffer"));
  EXPECT_THAT(ToString(diagnostic->message),
              ::testing::HasSubstr("spirv.vulkan.shader"));
}

}  // namespace
