// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "binding/hip/stream_value.h"

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

TEST(StreamValueTest, DeviceScopeDoesNotDependOnPrivateHostVisibility) {
  iree_hal_streaming_buffer_t allocation = {
      .memory_kind = IREE_HAL_STREAMING_MEMORY_KIND_DEVICE,
  };
  iree_hal_streaming_retained_buffer_ref_t target = {
      .owner_wrapper = &allocation,
      .memory_type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
  };
  EXPECT_EQ(HRX_ATOMIC_FLAG_NONE, iree_hip_stream_value_target_scope(&target));

  // The same device allocation can have a CPU view for internal transfers,
  // including unified backing, without promising concurrent CPU atomics.
  target.memory_type |= IREE_HAL_MEMORY_TYPE_HOST_VISIBLE |
                        IREE_HAL_MEMORY_TYPE_HOST_COHERENT |
                        IREE_HAL_MEMORY_TYPE_HOST_LOCAL;
  EXPECT_EQ(HRX_ATOMIC_FLAG_NONE, iree_hip_stream_value_target_scope(&target));
}

TEST(StreamValueTest, HostAndManagedAllocationsRequireSystemScope) {
  iree_hal_streaming_buffer_t allocation = {
      .memory_kind = IREE_HAL_STREAMING_MEMORY_KIND_HOST,
  };
  iree_hal_streaming_retained_buffer_ref_t target = {
      .owner_wrapper = &allocation,
      .memory_type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL |
                     IREE_HAL_MEMORY_TYPE_HOST_LOCAL |
                     IREE_HAL_MEMORY_TYPE_HOST_VISIBLE |
                     IREE_HAL_MEMORY_TYPE_HOST_COHERENT,
  };
  EXPECT_EQ(HRX_ATOMIC_FLAG_SYSTEM_SCOPE,
            iree_hip_stream_value_target_scope(&target));
  allocation.memory_kind = IREE_HAL_STREAMING_MEMORY_KIND_MANAGED;
  EXPECT_EQ(HRX_ATOMIC_FLAG_SYSTEM_SCOPE,
            iree_hip_stream_value_target_scope(&target));
}

TEST(StreamValueTest, CrossContextDeviceAllocationsRequireSystemScope) {
  iree_hal_streaming_buffer_t allocation = {
      .memory_kind = IREE_HAL_STREAMING_MEMORY_KIND_DEVICE,
  };
  iree_hal_streaming_retained_buffer_ref_t target = {
      .owner_wrapper = &allocation,
      .memory_type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
      .is_cross_context = true,
  };
  EXPECT_EQ(HRX_ATOMIC_FLAG_SYSTEM_SCOPE,
            iree_hip_stream_value_target_scope(&target));
}

TEST(StreamValueTest, TranslatesGreaterEqualAndEqual) {
  hrx_atomic_operation_t operation;
  IREE_ASSERT_OK(iree_hip_stream_wait_value_operation_initialize(
      UINT64_C(0x100000002), UINT64_C(0x10000000F),
      IREE_HIP_STREAM_WAIT_VALUE_GTE, HRX_ATOMIC_WIDTH_32, &operation));
  EXPECT_EQ(HRX_ATOMIC_OPERATION_WAIT, operation.kind);
  EXPECT_EQ(HRX_ATOMIC_WIDTH_32, operation.width);
  EXPECT_EQ(2u, operation.params.wait.value);
  EXPECT_EQ(15u, operation.params.wait.mask);
  EXPECT_EQ(HRX_ATOMIC_FLAG_ACQUIRE | HRX_ATOMIC_FLAG_ZERO_COMPUTE,
            operation.flags);
  EXPECT_EQ(HRX_ATOMIC_WAIT_CONDITION_UNSIGNED_GREATER_EQUAL,
            operation.params.wait.condition);

  IREE_ASSERT_OK(iree_hip_stream_wait_value_operation_initialize(
      7, 15, IREE_HIP_STREAM_WAIT_VALUE_EQ, HRX_ATOMIC_WIDTH_64, &operation));
  EXPECT_EQ(7u, operation.params.wait.value);
  EXPECT_EQ(15u, operation.params.wait.mask);
  EXPECT_EQ(HRX_ATOMIC_FLAG_ACQUIRE | HRX_ATOMIC_FLAG_ZERO_COMPUTE,
            operation.flags);
  EXPECT_EQ(HRX_ATOMIC_WAIT_CONDITION_EQUAL, operation.params.wait.condition);
}

TEST(StreamValueTest, TranslatesAndPredicate) {
  hrx_atomic_operation_t operation;
  IREE_ASSERT_OK(iree_hip_stream_wait_value_operation_initialize(
      UINT64_C(0x35), UINT64_C(0x0F), IREE_HIP_STREAM_WAIT_VALUE_AND,
      HRX_ATOMIC_WIDTH_64, &operation));
  EXPECT_EQ(0u, operation.params.wait.value);
  EXPECT_EQ(5u, operation.params.wait.mask);
  EXPECT_EQ(HRX_ATOMIC_WAIT_CONDITION_NOT_EQUAL,
            operation.params.wait.condition);
}

TEST(StreamValueTest, TranslatesNorPredicateWithPartialMask) {
  hrx_atomic_operation_t operation;
  IREE_ASSERT_OK(iree_hip_stream_wait_value_operation_initialize(
      UINT64_C(0x05), UINT64_C(0x0F), IREE_HIP_STREAM_WAIT_VALUE_NOR,
      HRX_ATOMIC_WIDTH_64, &operation));
  EXPECT_EQ(10u, operation.params.wait.value);
  EXPECT_EQ(10u, operation.params.wait.mask);
  EXPECT_EQ(HRX_ATOMIC_WAIT_CONDITION_NOT_EQUAL,
            operation.params.wait.condition);
}

TEST(StreamValueTest, RejectsUnknownConditionAndWidth) {
  hrx_atomic_operation_t operation;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hip_stream_wait_value_operation_initialize(
                            0, 0, 4, HRX_ATOMIC_WIDTH_32, &operation));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hip_stream_wait_value_operation_initialize(
                            0, 0, IREE_HIP_STREAM_WAIT_VALUE_EQ,
                            (hrx_atomic_width_t)16, &operation));
}

TEST(StreamValueTest, TranslatesWriteOperations) {
  hrx_atomic_operation_t operation;
  IREE_ASSERT_OK(iree_hip_stream_write_value_operation_initialize(
      UINT64_C(0x100000002), IREE_HIP_STREAM_WRITE_VALUE_DEFAULT,
      HRX_ATOMIC_WIDTH_32, &operation));
  EXPECT_EQ(HRX_ATOMIC_OPERATION_STORE, operation.kind);
  EXPECT_EQ(HRX_ATOMIC_WIDTH_32, operation.width);
  EXPECT_EQ(2u, operation.params.store.value);
  EXPECT_EQ(HRX_ATOMIC_FLAG_RELEASE, operation.flags);

  IREE_ASSERT_OK(iree_hip_stream_write_value_operation_initialize(
      7, IREE_HIP_EXT_STREAM_WRITE_VALUE_INCREMENT, HRX_ATOMIC_WIDTH_64,
      &operation));
  EXPECT_EQ(HRX_ATOMIC_OPERATION_RMW, operation.kind);
  EXPECT_EQ(7u, operation.params.rmw.operand);
  EXPECT_EQ(HRX_ATOMIC_RMW_OPERATION_ADD, operation.params.rmw.operation);
  EXPECT_EQ(HRX_ATOMIC_FLAG_ACQUIRE | HRX_ATOMIC_FLAG_RELEASE, operation.flags);

  IREE_ASSERT_OK(iree_hip_stream_write_value_operation_initialize(
      11, IREE_HIP_EXT_STREAM_WRITE_VALUE_DECREMENT, HRX_ATOMIC_WIDTH_64,
      &operation));
  EXPECT_EQ(HRX_ATOMIC_OPERATION_RMW, operation.kind);
  EXPECT_EQ(11u, operation.params.rmw.operand);
  EXPECT_EQ(HRX_ATOMIC_RMW_OPERATION_SUBTRACT, operation.params.rmw.operation);
}

TEST(StreamValueTest, RejectsUnknownWriteOperationAndWidth) {
  hrx_atomic_operation_t operation;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hip_stream_write_value_operation_initialize(
                            0, 1, HRX_ATOMIC_WIDTH_32, &operation));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hip_stream_write_value_operation_initialize(
                            0, IREE_HIP_STREAM_WRITE_VALUE_DEFAULT,
                            (hrx_atomic_width_t)16, &operation));
}

}  // namespace
