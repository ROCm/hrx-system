// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/packet_plan.h"

#include <stdint.h>

#include "iree/testing/gtest.h"

namespace loom {
namespace {

TEST(VectorPacketPlan, ReadAheadUsesSpareNativeSnapshotSlots) {
  loom_target_vector_packet_policy_t policy = {
      .flags = LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_GROUP_NATIVE_READS,
  };
  loom_vector_packetization_t plan = {
      .policy = &policy,
      .selection_flags = LOOM_VECTOR_PACKET_SELECTION_FLAG_NATIVE_GROUP |
                         LOOM_VECTOR_PACKET_SELECTION_FLAG_NATIVE_TRANSFERS,
      .streamed_load_count = 2,
  };
  // A completed result retires a packet from each input. At the exact
  // budget both inputs fit. One more output occupies one of those slots.
  loom_vector_packet_shape_t shape = {128, 4, 32};
  EXPECT_EQ(32u, loom_vector_packet_capture_group_capacity(&plan, &shape));
  shape = {129, 4, 33};
  EXPECT_EQ(31u, loom_vector_packet_capture_group_capacity(&plan, &shape));

  // A split transfer or a composed expression needs room for intermediates.
  shape = {80, 4, 20};
  plan.streamed_load_count = 3;
  plan.selection_flags = LOOM_VECTOR_PACKET_SELECTION_FLAG_NATIVE_GROUP;
  EXPECT_EQ(16u, loom_vector_packet_capture_group_capacity(&plan, &shape));
  plan.selection_flags = LOOM_VECTOR_PACKET_SELECTION_FLAG_NATIVE_TRANSFERS;
  EXPECT_EQ(16u, loom_vector_packet_capture_group_capacity(&plan, &shape));
  policy.flags = 0;
  EXPECT_EQ(1u, loom_vector_packet_capture_group_capacity(&plan, &shape));
}

TEST(VectorPacketPlan, EveryReadGroupFitsTheCaptureTable) {
  constexpr uint32_t limit = LOOM_VECTOR_PACKET_STATIC_OP_LIMIT;
  const loom_target_vector_packet_policy_t policy = {
      .flags = LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_GROUP_NATIVE_READS,
  };
  loom_vector_packetization_t plan = {
      .policy = &policy,
      .selection_flags = LOOM_VECTOR_PACKET_SELECTION_FLAG_NATIVE_GROUP |
                         LOOM_VECTOR_PACKET_SELECTION_FLAG_NATIVE_TRANSFERS,
  };
  for (uint32_t count = 1; count <= 2 * limit; ++count) {
    const loom_vector_packet_shape_t shape = {4 * count, 4, count};
    for (uint32_t reads = 1; reads <= limit + 1; ++reads) {
      plan.streamed_load_count = reads;
      const uint32_t group =
          loom_vector_packet_capture_group_capacity(&plan, &shape);
      ASSERT_GT(group, 0u);
      ASSERT_LE(group, count);
      // A singleton streams each input directly. Larger groups keep all
      // their inputs in one fixed-size table, even past the snapshot limit.
      if (group > 1) {
        ASSERT_LE(group * reads, limit);
      }
    }
  }
}

}  // namespace
}  // namespace loom
