// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/provider.h"

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/low_registry.h"
#include "loom/target/arch/amd/xdna/aie2/facts.h"
#include "loom/target/arch/amd/xdna/aie2/ir_provider.h"
#include "loom/target/arch/amd/xdna/aie2/legalization.h"
#include "loom/target/arch/amd/xdna/aie2/low_verify.h"
#include "loom/target/arch/amd/xdna/aie2/lower/lower.h"
#include "loom/target/arch/amd/xdna/aie2/profile.h"
#include "loom/target/arch/amd/xdna/aie2/records/target_records.h"
#include "loom/target/selection.h"

namespace loom {
namespace {

TEST(Aie2ProviderTest, SelectsNamedPhoenixProfileFromProviderEnvironment) {
  EXPECT_NE(loom_aie2_target_provider.profile_type, nullptr);
  EXPECT_NE(loom_aie2_target_provider.select_profile, nullptr);
  EXPECT_NE(loom_aie2_target_provider.target_fact_type, nullptr);
  EXPECT_NE(loom_aie2_target_provider.register_context, nullptr);
  EXPECT_NE(loom_aie2_target_provider.materialize_definition, nullptr);
  EXPECT_EQ(loom_aie2_target_provider.low_verify_provider_list.count, 2u);
  EXPECT_EQ(loom_aie2_target_provider.low_verify_provider_list.values[0],
            &loom_aie2_low_verify_provider);
  EXPECT_NE(loom_aie2_target_provider.initialize_low_lower_policy_registry,
            nullptr);
  EXPECT_EQ(loom_aie2_target_provider.legalizer_provider_list.count, 1u);
  EXPECT_EQ(loom_aie2_target_provider.legalizer_provider_list.values[0],
            &loom_aie2_target_legalizer_provider_storage);
  loom_low_lower_policy_registry_t policy_registry = {};
  loom_aie2_target_provider.initialize_low_lower_policy_registry(
      &policy_registry);
  EXPECT_EQ(loom_low_lower_policy_registry_lookup(&policy_registry,
                                                  AIE2_CORE_DESCRIPTOR_SET_ID),
            loom_aie2_core_low_lower_policy());
  EXPECT_EQ(loom_aie2_target_provider_set.provider_count, 1u);
  EXPECT_EQ(loom_aie2_target_provider_set.providers[0],
            &loom_aie2_target_provider);

  loom_target_environment_t environment = {};
  IREE_ASSERT_OK(loom_target_environment_initialize(
      &loom_aie2_target_provider_set, &environment));
  loom_target_specification_t specification = {};
  IREE_ASSERT_OK(loom_target_specification_parse(
      IREE_SV("amd.xdna.aie2:amd.xdna.phoenix.1502_00:2x6"), &specification));
  const loom_target_profile_t* profile = nullptr;
  IREE_ASSERT_OK(loom_target_environment_select_profile(
      &environment, &specification, &profile));
  ASSERT_NE(profile, nullptr);
  EXPECT_EQ(profile->type, &loom_aie2_target_profile_type);
  EXPECT_EQ(profile->target_bundle, &loom_aie2_array_target_bundle);
  const auto* target =
      reinterpret_cast<const loom_xdna_target_profile_t*>(profile);
  ASSERT_NE(target->deployment, nullptr);
  EXPECT_STREQ(target->deployment->key.data, "amd.xdna.phoenix.1502_00:2x6");
  ASSERT_NE(target->deployment->partition, nullptr);
  EXPECT_EQ(target->deployment->partition->column_count, 2u);

  IREE_ASSERT_OK(loom_target_specification_parse(IREE_SV("amd.xdna.aie2:core"),
                                                 &specification));
  IREE_ASSERT_OK(loom_target_environment_select_profile(
      &environment, &specification, &profile));
  ASSERT_NE(profile, nullptr);
  EXPECT_EQ(profile->target_bundle, &loom_aie2_core_target_bundle);
  EXPECT_EQ(loom_target_environment_lookup_profile_provider(
                &environment, &loom_aie2_target_profile_type),
            &loom_aie2_target_provider);
  EXPECT_EQ(loom_target_environment_lookup_fact_provider(
                &environment, &loom_aie2_target_fact_type),
            &loom_aie2_target_provider);
  loom_target_environment_deinitialize(&environment);
}

TEST(Aie2ProviderTest, RegistersOwnedLowDescriptorSet) {
  EXPECT_NE(loom_aie2_target_provider.initialize_low_descriptor_registry,
            nullptr);
  EXPECT_NE(loom_aie2_ir_target_provider.initialize_low_descriptor_registry,
            nullptr);
  loom_target_low_descriptor_registry_t target_registry = {};
  loom_aie2_low_descriptor_registry_initialize(&target_registry);
  EXPECT_EQ(target_registry.descriptor_set_provider_count, 2u);
  const loom_low_descriptor_set_t* descriptor_set =
      loom_low_descriptor_registry_lookup(&target_registry.registry,
                                          IREE_SV("amd.xdna.aie2.core"));
  ASSERT_NE(descriptor_set, nullptr);
  EXPECT_EQ(descriptor_set, loom_aie2_core_descriptor_set());
  EXPECT_NE(loom_low_descriptor_registry_lookup(&target_registry.registry,
                                                IREE_SV("amd.xdna.aie2.array")),
            nullptr);
  EXPECT_EQ(loom_aie2_low_structural_schedule_models().count, 0u);
}

TEST(Aie2ProviderTest, RejectsUnknownSelectorAndMissingFamily) {
  loom_target_environment_t environment = {};
  IREE_ASSERT_OK(loom_target_environment_initialize(
      &loom_aie2_target_provider_set, &environment));
  loom_target_specification_t specification = {};
  IREE_ASSERT_OK(loom_target_specification_parse(
      IREE_SV("amd.xdna.aie2:amd.xdna.phoenix.1502_00:5x6"), &specification));
  const loom_target_profile_t* profile = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_target_environment_select_profile(
                            &environment, &specification, &profile));
  EXPECT_EQ(profile, nullptr);
  IREE_ASSERT_OK(loom_target_specification_parse(IREE_SV("amd.xdna.aie2p:core"),
                                                 &specification));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_target_environment_select_profile(
                            &environment, &specification, &profile));
  loom_target_environment_deinitialize(&environment);
}

}  // namespace
}  // namespace loom
