// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/replay/dispatch_params.h"

#include "iree/testing/gtest.h"

namespace {

TEST(ReplayDispatchParamsTest, CooperativeIndirectParametersRoundTrip) {
  iree_hal_dispatch_config_t source_config = {
      .workgroup_size = {64, 2, 1},
      .workgroup_count = {11, 13, 17},
      .dynamic_workgroup_local_memory = 4096,
      .workitem_count = {19, 23, 29},
  };
  const iree_hal_replay_buffer_ref_payload_t encoded_ref = {
      .buffer_id = 42,
      .offset = 16,
      .length = sizeof(iree_hal_dispatch_cooperative_indirect_parameters_t),
      .buffer_slot = 0,
      .reserved0 = 0,
  };
  const iree_hal_dispatch_flags_t flags =
      IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_PARAMETERS |
      IREE_HAL_DISPATCH_FLAG_COOPERATIVE;

  iree_hal_replay_dispatch_payload_t payload;
  iree_hal_replay_dispatch_payload_initialize(
      /*executable_id=*/7, /*function_ordinal=*/3, source_config, encoded_ref,
      flags, &payload);
  EXPECT_EQ(7u, payload.executable_id);
  EXPECT_EQ(3u, payload.function_ordinal);
  EXPECT_EQ(flags, payload.flags);
  EXPECT_EQ(encoded_ref.buffer_id, payload.workgroup_count_ref.buffer_id);
  EXPECT_EQ(encoded_ref.offset, payload.workgroup_count_ref.offset);
  EXPECT_EQ(encoded_ref.length, payload.workgroup_count_ref.length);
  EXPECT_EQ(encoded_ref.buffer_slot, payload.workgroup_count_ref.buffer_slot);

  iree_hal_buffer_t* resolved_buffer =
      reinterpret_cast<iree_hal_buffer_t*>(&payload);
  const iree_hal_buffer_ref_t resolved_ref = iree_hal_make_buffer_ref(
      resolved_buffer, payload.workgroup_count_ref.offset,
      payload.workgroup_count_ref.length);
  iree_hal_dispatch_config_t decoded_config;
  iree_hal_replay_dispatch_config_initialize(&payload, resolved_ref,
                                             &decoded_config);
  EXPECT_EQ(source_config.workgroup_size[0], decoded_config.workgroup_size[0]);
  EXPECT_EQ(source_config.workgroup_size[1], decoded_config.workgroup_size[1]);
  EXPECT_EQ(source_config.workgroup_size[2], decoded_config.workgroup_size[2]);
  EXPECT_EQ(source_config.workgroup_count[0],
            decoded_config.workgroup_count[0]);
  EXPECT_EQ(source_config.workgroup_count[1],
            decoded_config.workgroup_count[1]);
  EXPECT_EQ(source_config.workgroup_count[2],
            decoded_config.workgroup_count[2]);
  EXPECT_EQ(source_config.workitem_count[0], decoded_config.workitem_count[0]);
  EXPECT_EQ(source_config.workitem_count[1], decoded_config.workitem_count[1]);
  EXPECT_EQ(source_config.workitem_count[2], decoded_config.workitem_count[2]);
  EXPECT_EQ(resolved_buffer, decoded_config.workgroup_count_ref.buffer);
  EXPECT_EQ(encoded_ref.offset, decoded_config.workgroup_count_ref.offset);
  EXPECT_EQ(encoded_ref.length, decoded_config.workgroup_count_ref.length);
  EXPECT_EQ(source_config.dynamic_workgroup_local_memory,
            decoded_config.dynamic_workgroup_local_memory);
}

}  // namespace
