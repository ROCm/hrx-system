// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include "atomic_operation.h"

#include "hrx_internal.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "stream_lane.h"

namespace {

hrx_atomic_operation_t MakeStore(hrx_buffer_t target) {
  return {
      .kind = HRX_ATOMIC_OPERATION_STORE,
      .width = HRX_ATOMIC_WIDTH_32,
      .target = target,
      .params = {.store = {.value = 7}},
  };
}

TEST(AtomicOperationTest, ValidatesQueueIndependentSemanticsAndRange) {
  hrx_buffer_s target = {.size = 8};
  hrx_atomic_operation_t operation = MakeStore(&target);
  IREE_EXPECT_OK(hrx_atomic_operation_validate(&operation));

  operation.width = 16;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        hrx_atomic_operation_validate(&operation));
  operation = MakeStore(&target);
  operation.flags = UINT32_MAX;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        hrx_atomic_operation_validate(&operation));
  operation = MakeStore(&target);
  operation.params.store.value = UINT64_C(1) << 32;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        hrx_atomic_operation_validate(&operation));
  operation = MakeStore(&target);
  operation.kind = UINT8_MAX;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        hrx_atomic_operation_validate(&operation));
  operation = MakeStore(&target);
  operation.target = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        hrx_atomic_operation_validate(&operation));
  operation = MakeStore(&target);
  operation.target_offset = 5;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        hrx_atomic_operation_validate(&operation));

  operation = MakeStore(&target);
  operation.kind = HRX_ATOMIC_OPERATION_RMW;
  operation.params.rmw.operation = UINT8_MAX;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        hrx_atomic_operation_validate(&operation));
}

TEST(AtomicOperationTest, AcceptsCompleteSemanticFamilyAndSharedOrderingMask) {
  hrx_buffer_s target = {.size = 16};
  const hrx_atomic_width_t widths[] = {HRX_ATOMIC_WIDTH_32,
                                       HRX_ATOMIC_WIDTH_64};
  const hrx_atomic_wait_condition_t conditions[] = {
      HRX_ATOMIC_WAIT_CONDITION_EQUAL,
      HRX_ATOMIC_WAIT_CONDITION_NOT_EQUAL,
      HRX_ATOMIC_WAIT_CONDITION_UNSIGNED_GREATER_EQUAL,
  };
  const hrx_atomic_rmw_operation_t rmw_operations[] = {
      HRX_ATOMIC_RMW_OPERATION_ADD, HRX_ATOMIC_RMW_OPERATION_SUBTRACT,
      HRX_ATOMIC_RMW_OPERATION_AND, HRX_ATOMIC_RMW_OPERATION_OR,
      HRX_ATOMIC_RMW_OPERATION_XOR,
  };
  const hrx_atomic_flags_t flags =
      HRX_ATOMIC_FLAG_ACQUIRE | HRX_ATOMIC_FLAG_RELEASE |
      HRX_ATOMIC_FLAG_SYSTEM_SCOPE | HRX_ATOMIC_FLAG_ZERO_COMPUTE;

  for (hrx_atomic_width_t width : widths) {
    SCOPED_TRACE(static_cast<uint32_t>(width));
    const uint64_t value =
        width == HRX_ATOMIC_WIDTH_32 ? UINT32_MAX : UINT64_MAX;
    for (hrx_atomic_wait_condition_t condition : conditions) {
      hrx_atomic_operation_t operation = {
          .kind = HRX_ATOMIC_OPERATION_WAIT,
          .width = width,
          .flags = flags,
          .target = &target,
          .params =
              {
                  .wait =
                      {
                          .value = value,
                          .mask = value,
                          .condition = condition,
                      },
              },
      };
      IREE_EXPECT_OK(hrx_atomic_operation_validate(&operation));
    }

    hrx_atomic_operation_t store = {
        .kind = HRX_ATOMIC_OPERATION_STORE,
        .width = width,
        .flags = flags,
        .target = &target,
        .params = {.store = {.value = value}},
    };
    IREE_EXPECT_OK(hrx_atomic_operation_validate(&store));

    for (hrx_atomic_rmw_operation_t rmw_operation : rmw_operations) {
      hrx_atomic_operation_t operation = {
          .kind = HRX_ATOMIC_OPERATION_RMW,
          .width = width,
          .flags = flags,
          .target = &target,
          .params = {.rmw = {.operand = value, .operation = rmw_operation}},
      };
      IREE_EXPECT_OK(hrx_atomic_operation_validate(&operation));
    }
  }
}

TEST(AtomicOperationTest, ValidatesAbsoluteNaturalAlignmentWithoutOverflow) {
  iree_hal_buffer_t hal_buffer = {.byte_offset = 1};
  hrx_buffer_s target = {
      .hal_buffer = &hal_buffer,
      .size = 16,
  };
  hrx_atomic_operation_t operation = MakeStore(&target);

  operation.target_offset = 1;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        hrx_atomic_operation_validate(&operation));
  operation.target_offset = 3;
  IREE_EXPECT_OK(hrx_atomic_operation_validate(&operation));

  hal_buffer.byte_offset = IREE_DEVICE_SIZE_MAX;
  operation.target_offset = 1;
  IREE_EXPECT_OK(hrx_atomic_operation_validate(&operation));
}

TEST(AtomicOperationTest, FiltersOnlyStructurallyUnavailableWaits) {
  const iree_hal_atomic_operation_flags_t operations =
      IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT |
      IREE_HAL_ATOMIC_OPERATION_FLAG_STORE |
      IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_ADD;
  iree_hal_queue_family_spec_t spec = {
      .provisioned_queue_count = 1,
      .maximum_queue_count = 2,
      .physical_device_affinity = 1,
      .role_flags = IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_ATOMIC,
      .atomic_capabilities =
          {
              .operations =
                  {
                      .device_scope_32 = operations,
                      .device_scope_64 = operations,
                      .system_scope_32 = operations,
                      .system_scope_64 = operations,
                  },
              .wait_conditions =
                  {
                      .device_scope_32 =
                          IREE_HAL_ATOMIC_WAIT_CONDITION_FLAGS_ALL,
                      .device_scope_64 =
                          IREE_HAL_ATOMIC_WAIT_CONDITION_FLAGS_ALL,
                      .system_scope_32 =
                          IREE_HAL_ATOMIC_WAIT_CONDITION_FLAGS_ALL,
                      .system_scope_64 =
                          IREE_HAL_ATOMIC_WAIT_CONDITION_FLAGS_ALL,
                  },
          },
      .zero_compute_atomic_capabilities =
          {
              .operations =
                  {
                      .device_scope_32 = operations,
                      .device_scope_64 = operations,
                      .system_scope_32 = operations,
                      .system_scope_64 = operations,
                  },
              .wait_conditions =
                  {
                      .device_scope_32 =
                          IREE_HAL_ATOMIC_WAIT_CONDITION_FLAGS_ALL,
                      .device_scope_64 =
                          IREE_HAL_ATOMIC_WAIT_CONDITION_FLAGS_ALL,
                      .system_scope_32 =
                          IREE_HAL_ATOMIC_WAIT_CONDITION_FLAGS_ALL,
                      .system_scope_64 =
                          IREE_HAL_ATOMIC_WAIT_CONDITION_FLAGS_ALL,
                  },
          },
      .flags = IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_DYNAMIC_ACQUISITION,
  };
  iree_hal_queue_family_t family = {.spec = &spec};
  iree_hal_queue_t hal_queue = {
      .queue_family = &family,
      .priority = IREE_HAL_QUEUE_PRIORITY_NORMAL,
      .placement = IREE_HAL_QUEUE_PLACEMENT_DEFAULT,
  };
  hrx_queue_s queue = {.hal_queue = &hal_queue};

  EXPECT_TRUE(hrx_stream_lane_queue_supports_independent_wait(&queue));
  hrx_atomic_capabilities_t capabilities =
      hrx_queue_query_atomic_capabilities(&queue);
  EXPECT_EQ(capabilities.operations.device_scope_32, operations);
  EXPECT_EQ(capabilities.operations.device_scope_64, operations);
  EXPECT_EQ(capabilities.operations.system_scope_32, operations);
  EXPECT_EQ(capabilities.operations.system_scope_64, operations);
  EXPECT_EQ(capabilities.wait_conditions.device_scope_32,
            IREE_HAL_ATOMIC_WAIT_CONDITION_FLAGS_ALL);
  EXPECT_EQ(capabilities.wait_conditions.device_scope_64,
            IREE_HAL_ATOMIC_WAIT_CONDITION_FLAGS_ALL);
  EXPECT_EQ(capabilities.wait_conditions.system_scope_32,
            IREE_HAL_ATOMIC_WAIT_CONDITION_FLAGS_ALL);
  EXPECT_EQ(capabilities.wait_conditions.system_scope_64,
            IREE_HAL_ATOMIC_WAIT_CONDITION_FLAGS_ALL);
  const auto expect_wait_filtered = [&]() {
    const hrx_atomic_capabilities_t filtered =
        hrx_queue_query_atomic_capabilities(&queue);
    const iree_hal_atomic_operation_flags_t nonwait_operations =
        operations & ~IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT;
    EXPECT_EQ(filtered.operations.device_scope_32, nonwait_operations);
    EXPECT_EQ(filtered.operations.device_scope_64, nonwait_operations);
    EXPECT_EQ(filtered.operations.system_scope_32, nonwait_operations);
    EXPECT_EQ(filtered.operations.system_scope_64, nonwait_operations);
    EXPECT_EQ(filtered.wait_conditions.device_scope_32, 0u);
    EXPECT_EQ(filtered.wait_conditions.device_scope_64, 0u);
    EXPECT_EQ(filtered.wait_conditions.system_scope_32, 0u);
    EXPECT_EQ(filtered.wait_conditions.system_scope_64, 0u);
  };

  hal_queue.features = IREE_HAL_QUEUE_FEATURE_FLAG_COOPERATIVE_DISPATCH;
  EXPECT_FALSE(hrx_stream_lane_queue_supports_independent_wait(&queue));
  expect_wait_filtered();
  hrx_atomic_capabilities_t zero_compute =
      hrx_queue_query_zero_compute_atomic_capabilities(&queue);
  EXPECT_EQ(zero_compute.operations.device_scope_32,
            operations & ~IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT);

  hal_queue.features = IREE_HAL_QUEUE_FEATURE_FLAG_NONE;
  spec.flags = IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_NONE;
  expect_wait_filtered();

  spec.flags = IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_DYNAMIC_ACQUISITION;
  spec.role_flags = IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER;
  expect_wait_filtered();

  spec.role_flags = IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_ATOMIC;
  spec.physical_device_affinity = 3;
  expect_wait_filtered();

  spec.physical_device_affinity = 1;
  spec.maximum_queue_count = spec.provisioned_queue_count;
  expect_wait_filtered();

  spec.provisioned_queue_count = 0;
  spec.maximum_queue_count = 1;
  expect_wait_filtered();

  EXPECT_EQ(
      hrx_queue_query_atomic_capabilities(nullptr).operations.device_scope_32,
      0u);
}

}  // namespace
