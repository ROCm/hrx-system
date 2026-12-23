// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/profile.h"

#include <cstdio>

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/target/arch/amd/xdna/array/facts.h"
#include "loom/target/arch/amd/xdna/device/profile.h"
#include "loom/target/facts_builder.h"

namespace {

class Aie2ProfileTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool_);
    iree_arena_initialize(&pool_, &arena_);
  }

  void TearDown() override {
    iree_arena_deinitialize(&arena_);
    iree_arena_block_pool_deinitialize(&pool_);
  }

  iree_arena_block_pool_t pool_;
  iree_arena_allocator_t arena_;
};

TEST_F(Aie2ProfileTest, SelectsCoreEndpointAndExactPhoenixPartitions) {
  EXPECT_TRUE(iree_string_view_equal(loom_aie2_target_profile_type.name,
                                     IREE_SV("amd.xdna.aie2")));
  EXPECT_TRUE(iree_string_view_equal(loom_aie2_target_fact_type.name,
                                     IREE_SV("amd.xdna.aie2")));
  EXPECT_EQ(loom_aie2_target_bundles.count, 3u);
  EXPECT_EQ(loom_aie2_target_bundles.values[LOOM_AIE2_TARGET_KIND_CORE],
            &loom_aie2_core_target_bundle);
  EXPECT_EQ(loom_aie2_target_bundles.values[LOOM_AIE2_TARGET_KIND_ARRAY],
            &loom_aie2_array_target_bundle);

  const loom_target_profile_t* core = nullptr;
  IREE_ASSERT_OK(loom_aie2_select_profile(IREE_SV("core"), &core));
  ASSERT_NE(core, nullptr);
  EXPECT_EQ(core->type, &loom_aie2_target_profile_type);
  EXPECT_EQ(core->target_bundle, &loom_aie2_core_target_bundle);
  const auto* core_profile =
      reinterpret_cast<const loom_xdna_target_profile_t*>(core);
  EXPECT_EQ(core_profile->deployment, nullptr);
  EXPECT_EQ(loom_aie2_deployment(IREE_SV("core")), nullptr);
  EXPECT_EQ(loom_aie2_core_target_bundle.snapshot->artifact_format,
            LOOM_TARGET_ARTIFACT_FORMAT_XDNA_TRANSACTION);
  EXPECT_EQ(loom_aie2_core_target_bundle.snapshot->offset_bitwidth, 32);
  EXPECT_EQ(loom_aie2_array_target_bundle.snapshot->offset_bitwidth, 64);
  auto core_copy = *core_profile;
  EXPECT_TRUE(loom_target_profile_equal(core, &core_copy.base));

  const loom_target_profile_t* endpoint = nullptr;
  IREE_ASSERT_OK(loom_aie2_select_profile(IREE_SV(" amd.xdna.phoenix.1502_00 "),
                                          &endpoint));
  ASSERT_NE(endpoint, nullptr);
  EXPECT_EQ(endpoint->target_bundle, &loom_aie2_array_target_bundle);
  const auto* endpoint_profile =
      reinterpret_cast<const loom_xdna_target_profile_t*>(endpoint);
  ASSERT_NE(endpoint_profile->deployment, nullptr);
  EXPECT_EQ(endpoint_profile->deployment,
            loom_aie2_deployment(IREE_SV("amd.xdna.phoenix.1502_00")));
  EXPECT_STREQ(endpoint_profile->deployment->key.data,
               "amd.xdna.phoenix.1502_00");
  EXPECT_EQ(endpoint_profile->deployment->partition, nullptr);
  EXPECT_EQ(
      endpoint_profile->deployment->device,
      loom_xdna_device_profile_lookup(IREE_SV("amd.xdna.phoenix.1502_00")));
  EXPECT_FALSE(loom_target_profile_equal(core, endpoint));
  EXPECT_FALSE(loom_target_profile_equal(endpoint, core));

  const loom_target_profile_t* previous = endpoint;
  for (uint16_t columns = 1; columns <= 4; ++columns) {
    char selector[64];
    std::snprintf(selector, sizeof(selector), "amd.xdna.phoenix.1502_00:%ux6",
                  (unsigned)columns);
    const loom_target_profile_t* profile = nullptr;
    IREE_ASSERT_OK(
        loom_aie2_select_profile(iree_make_cstring_view(selector), &profile));
    ASSERT_NE(profile, nullptr);
    const auto* target =
        reinterpret_cast<const loom_xdna_target_profile_t*>(profile);
    ASSERT_NE(target->deployment, nullptr);
    EXPECT_EQ(target->deployment->device, endpoint_profile->deployment->device);
    EXPECT_EQ(target->deployment->partition,
              &loom_xdna_npu1_partitions[columns - 1]);
    EXPECT_EQ(target->deployment->partition->column_count, columns);
    EXPECT_FALSE(loom_target_profile_equal(previous, profile));
    previous = profile;
  }

  for (const char* name : {"0x6", "5x6", "4x7", "amd.xdna.aie2:1x6",
                           "amd.xdna.phoenix.1502_00:1x6:extra", "array"}) {
    SCOPED_TRACE(name);
    const loom_target_profile_t* profile = nullptr;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_aie2_select_profile(iree_make_cstring_view(name), &profile));
    EXPECT_EQ(profile, nullptr);
    EXPECT_EQ(loom_aie2_lookup_profile(iree_make_cstring_view(name)), nullptr);
  }
}

TEST_F(Aie2ProfileTest, ProjectedFactsRetainEndpointAndPartitionIdentity) {
  const loom_target_profile_t* endpoint_profile = nullptr;
  const loom_target_profile_t* partition_profile = nullptr;
  IREE_ASSERT_OK(loom_aie2_select_profile(IREE_SV("amd.xdna.phoenix.1502_00"),
                                          &endpoint_profile));
  IREE_ASSERT_OK(loom_aie2_select_profile(
      IREE_SV("amd.xdna.phoenix.1502_00:2x6"), &partition_profile));

  loom_target_facts_t* endpoint = nullptr;
  loom_target_facts_t* partition = nullptr;
  IREE_ASSERT_OK(
      loom_target_profile_project_facts(endpoint_profile, &arena_, &endpoint));
  IREE_ASSERT_OK(loom_target_profile_project_facts(partition_profile, &arena_,
                                                   &partition));
  const auto* endpoint_facts = loom_aie2_target_facts_cast(endpoint);
  const auto* partition_facts = loom_aie2_target_facts_cast(partition);
  ASSERT_NE(endpoint_facts, nullptr);
  ASSERT_NE(partition_facts, nullptr);
  EXPECT_EQ(endpoint->selector, LOOM_AIE2_TARGET_KIND_ARRAY);
  EXPECT_EQ(partition->selector, LOOM_AIE2_TARGET_KIND_ARRAY);
  EXPECT_EQ(endpoint_facts->deployment->partition, nullptr);
  EXPECT_EQ(partition_facts->deployment->partition,
            &loom_xdna_npu1_partitions[1]);
  EXPECT_EQ(loom_aie2_deployment_array(endpoint_facts->deployment),
            loom_xdna_npu1_array_family());
  EXPECT_EQ(loom_aie2_deployment_array(partition_facts->deployment),
            &loom_xdna_npu1_partitions[1]);
  EXPECT_TRUE(iree_string_view_equal(loom_target_facts_identity_name(endpoint),
                                     IREE_SV("amd.xdna.phoenix.1502_00")));
  EXPECT_TRUE(iree_string_view_equal(loom_target_facts_identity_name(partition),
                                     IREE_SV("amd.xdna.phoenix.1502_00:2x6")));

  loom_aie2_target_facts_t requirement = {};
  loom_target_facts_builder_initialize(&loom_aie2_target_fact_type,
                                       &loom_aie2_array_target_bundle,
                                       &requirement.base);
  requirement.base.selector = LOOM_AIE2_TARGET_KIND_ARRAY;
  requirement.deployment = endpoint_facts->deployment;
  EXPECT_TRUE(loom_target_facts_satisfy_specialization_requirement(
      partition, &requirement.base));
  EXPECT_TRUE(loom_target_facts_satisfy_specialization_requirement(
      endpoint, &requirement.base));
  requirement.deployment = partition_facts->deployment;
  EXPECT_TRUE(loom_target_facts_satisfy_specialization_requirement(
      partition, &requirement.base));
  EXPECT_FALSE(loom_target_facts_satisfy_specialization_requirement(
      endpoint, &requirement.base));

  const loom_target_profile_t* core_profile = nullptr;
  IREE_ASSERT_OK(loom_aie2_select_profile(IREE_SV("core"), &core_profile));
  loom_target_facts_t* core = nullptr;
  IREE_ASSERT_OK(
      loom_target_profile_project_facts(core_profile, &arena_, &core));
  const auto* core_facts = loom_aie2_target_facts_cast(core);
  ASSERT_NE(core_facts, nullptr);
  EXPECT_EQ(core->selector, LOOM_AIE2_TARGET_KIND_CORE);
  EXPECT_EQ(core_facts->deployment, nullptr);
  EXPECT_TRUE(iree_string_view_equal(loom_target_facts_identity_name(core),
                                     IREE_SV("aie2-core")));
}

TEST_F(Aie2ProfileTest, SelectedDeploymentMatchesGeneratedDeviceProfile) {
  const loom_target_profile_t* profile = nullptr;
  IREE_ASSERT_OK(loom_aie2_select_profile(
      IREE_SV("amd.xdna.phoenix.1502_00:4x6"), &profile));
  const auto* target =
      reinterpret_cast<const loom_xdna_target_profile_t*>(profile);
  ASSERT_NE(target->deployment, nullptr);
  const loom_xdna_device_profile_t* device = target->deployment->device;
  ASSERT_NE(device, nullptr);
  EXPECT_STREQ(device->key, "amd.xdna.phoenix.1502_00");
  EXPECT_EQ(device->array_family, loom_xdna_npu1_array_family());
  EXPECT_EQ(device->physical_column_origin, 1u);
  EXPECT_EQ(device->available_column_mask, UINT64_C(0xF));
  EXPECT_EQ(device->transaction_header_column_count, 5u);
  EXPECT_EQ(device->raw_column_count, 5u);
  EXPECT_EQ(device->raw_column_origin, 0u);
  EXPECT_EQ(device->raw_column_mask, UINT64_C(0x1F));
  EXPECT_EQ(device->raw_row_count, 6u);
  EXPECT_EQ(device->raw_memory_row_count, 1u);
  EXPECT_EQ(device->transaction_device_generation, 3u);
  EXPECT_EQ(device->transaction_format_major, 0u);
  EXPECT_EQ(device->transaction_format_minor, 1u);
  EXPECT_EQ(device->limits.instruction_address_alignment, 32u * 1024u);
  EXPECT_EQ(device->limits.instruction_byte_length_granularity, 4u);
  EXPECT_EQ(target->deployment->partition->column_count, 4u);
  EXPECT_EQ(target->deployment->partition->row_count, 6u);
}

}  // namespace
