// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/lower/lower.h"

#include <string.h>

#include "iree/testing/gtest.h"
#include "loom/ir/types.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2/lower/f32_representation.h"

namespace {

TEST(Aie2LowerPolicyTest, RegistersCoreContractAndCarrierPolicy) {
  const loom_low_lower_policy_t* policy = loom_aie2_core_low_lower_policy();
  ASSERT_NE(policy, nullptr);
  EXPECT_EQ(policy->name.size, strlen("amd-xdna-aie2-core-low-lower"));
  EXPECT_EQ(strncmp(policy->name.data, "amd-xdna-aie2-core-low-lower",
                    policy->name.size),
            0);
  ASSERT_NE(policy->vector_packet_policy, nullptr);
  EXPECT_EQ(policy->vector_packet_policy->native_bit_count_count, 4u);
  EXPECT_EQ(policy->vector_packet_policy->native_bit_counts[0], 1024u);
  EXPECT_EQ(policy->vector_packet_policy->native_lane_count_count, 7u);
  EXPECT_EQ(policy->vector_packet_policy->maximum_indexed_bit_count, 1024u);
  EXPECT_EQ(policy->vector_packet_policy->vector_register_units, 2u);
  EXPECT_EQ(policy->vector_packet_policy->vector_register_class,
            AIE2_CORE_REG_CLASS_ID_VEC512);
  EXPECT_EQ(policy->source_plan_observer,
            &loom_aie2_f32_representation_observer);
  EXPECT_NE(policy->contract.index, nullptr);

  loom_low_lower_policy_registry_t registry = {};
  loom_aie2_low_lower_policy_registry_initialize(&registry);
  EXPECT_EQ(loom_low_lower_policy_registry_lookup(&registry,
                                                  AIE2_CORE_DESCRIPTOR_SET_ID),
            policy);
}

TEST(Aie2LowerPolicyTest, RecognizesNativeF32PacketPacketShape) {
  const loom_type_t packet = loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_F32, loom_dim_pack_static(16), 0);
  EXPECT_TRUE(loom_aie2_f32_packet_type(packet));
  const loom_type_t narrow = loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_F32, loom_dim_pack_static(8), 0);
  EXPECT_FALSE(loom_aie2_f32_packet_type(narrow));
  const loom_type_t bf16 = loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_BF16, loom_dim_pack_static(16), 0);
  EXPECT_FALSE(loom_aie2_f32_packet_type(bf16));
}

}  // namespace
