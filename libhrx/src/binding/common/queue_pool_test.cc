// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/queue_pool.h"

#include <vector>

#include "common/hrx_bridge.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

class QueuePoolTest : public ::testing::Test {
 protected:
  void SetUp() override {
    hrx_runtime_t runtime = nullptr;
    IREE_ASSERT_OK(HRX_CALL(
        hrx_runtime_create(nullptr, hrx_host_allocator_system(), &runtime)));
    const hrx_device_create_params_t params = {.uri = "task://"};
    hrx_status_t status = hrx_device_group_create(runtime, 1, &params, &group_);
    hrx_runtime_release(runtime);
    IREE_ASSERT_OK(HRX_CALL(status));
    device_ = hrx_device_group_get_device(group_, 0);
    IREE_ASSERT_OK(
        HRX_CALL(hrx_device_query_queue_family(device_, 0, &family_info_)));
    IREE_ASSERT_OK(iree_hal_streaming_queue_pool_create(
        device_, 0, iree_allocator_system(), &pool_));
  }

  void TearDown() override {
    iree_hal_streaming_queue_pool_release(pool_);
    hrx_device_group_release(group_);
  }

  uint32_t StableQueueCount() const {
    hrx_queue_t primary = hrx_device_get_queue(device_, 0, 0);
    return family_info_.maximum_queue_count -
           (iree_hal_streaming_queue_supports_value_waits(primary) ? 1 : 0);
  }

  hrx_device_group_t group_ = nullptr;
  hrx_device_t device_ = nullptr;
  hrx_queue_family_info_t family_info_ = {};
  iree_hal_streaming_queue_pool_t* pool_ = nullptr;
};

TEST_F(QueuePoolTest, BoundsAndRotatesOrdinaryAssignments) {
  const uint32_t stable_queue_count = StableQueueCount();
  ASSERT_GT(stable_queue_count, 0u);

  std::vector<iree_hal_streaming_queue_lease_t> leases(
      stable_queue_count * 2, IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY);
  std::vector<hrx_queue_t> first_rotation(stable_queue_count);
  for (uint32_t i = 0; i < stable_queue_count; ++i) {
    IREE_ASSERT_OK(
        iree_hal_streaming_queue_pool_acquire(pool_, nullptr, &leases[i]));
    first_rotation[i] = iree_hal_streaming_queue_lease_queue(&leases[i]);
    ASSERT_NE(first_rotation[i], nullptr);
    for (uint32_t j = 0; j < i; ++j) {
      EXPECT_NE(first_rotation[i], first_rotation[j]);
    }
  }

  for (uint32_t i = 0; i < stable_queue_count; ++i) {
    const uint32_t lease_ordinal = stable_queue_count + i;
    IREE_ASSERT_OK(iree_hal_streaming_queue_pool_acquire(
        pool_, nullptr, &leases[lease_ordinal]));
    EXPECT_EQ(iree_hal_streaming_queue_lease_queue(&leases[lease_ordinal]),
              first_rotation[i]);
  }

  for (auto& lease : leases) {
    iree_hal_streaming_queue_lease_release(&lease);
    EXPECT_EQ(lease.pool, nullptr);
    EXPECT_EQ(lease.slot_ordinal, UINT32_MAX);
  }
}

TEST_F(QueuePoolTest, CanonicalizesExplicitFullResourceSelection) {
  std::vector<uint32_t> ordinals(family_info_.execution_resource_count);
  for (uint32_t i = 0; i < ordinals.size(); ++i) {
    ordinals[i] = i;
  }

  iree_hal_streaming_queue_lease_t all_resources =
      IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;
  IREE_ASSERT_OK(
      iree_hal_streaming_queue_pool_acquire(pool_, nullptr, &all_resources));
  hrx_queue_t expected_queue =
      iree_hal_streaming_queue_lease_queue(&all_resources);
  iree_hal_streaming_queue_lease_release(&all_resources);

  const hrx_queue_params_t explicit_full = {
      .execution_resources =
          {
              .count = ordinals.size(),
              .ordinals = ordinals.data(),
          },
  };
  iree_hal_streaming_queue_lease_t explicit_resources =
      IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;
  IREE_ASSERT_OK(iree_hal_streaming_queue_pool_acquire(pool_, &explicit_full,
                                                       &explicit_resources));
  EXPECT_EQ(iree_hal_streaming_queue_lease_queue(&explicit_resources),
            expected_queue);
  iree_hal_streaming_queue_lease_release(&explicit_resources);
}

TEST_F(QueuePoolTest, ReusesReleasedCompatibleQueueWithoutGrowth) {
  iree_hal_streaming_queue_lease_t first = IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;
  IREE_ASSERT_OK(iree_hal_streaming_queue_pool_acquire(pool_, nullptr, &first));
  hrx_queue_t first_queue = iree_hal_streaming_queue_lease_queue(&first);
  ASSERT_NE(first_queue, nullptr);
  iree_hal_streaming_queue_lease_release(&first);

  iree_hal_streaming_queue_lease_t second =
      IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;
  IREE_ASSERT_OK(
      iree_hal_streaming_queue_pool_acquire(pool_, nullptr, &second));
  EXPECT_EQ(iree_hal_streaming_queue_lease_queue(&second), first_queue);
  iree_hal_streaming_queue_lease_release(&second);
}

TEST_F(QueuePoolTest, PrefersIdleProvisionedQueueAfterDynamicUse) {
  if (StableQueueCount() < 2) {
    GTEST_SKIP() << "queue family has no dynamic stable-placement slot";
  }

  iree_hal_streaming_queue_lease_t provisioned =
      IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;
  iree_hal_streaming_queue_lease_t dynamic =
      IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;
  IREE_ASSERT_OK(
      iree_hal_streaming_queue_pool_acquire(pool_, nullptr, &provisioned));
  IREE_ASSERT_OK(
      iree_hal_streaming_queue_pool_acquire(pool_, nullptr, &dynamic));
  hrx_queue_t provisioned_queue =
      iree_hal_streaming_queue_lease_queue(&provisioned);
  ASSERT_NE(provisioned_queue, iree_hal_streaming_queue_lease_queue(&dynamic));
  iree_hal_streaming_queue_lease_release(&dynamic);
  iree_hal_streaming_queue_lease_release(&provisioned);

  iree_hal_streaming_queue_lease_t next = IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;
  IREE_ASSERT_OK(iree_hal_streaming_queue_pool_acquire(pool_, nullptr, &next));
  EXPECT_EQ(provisioned_queue, iree_hal_streaming_queue_lease_queue(&next));
  iree_hal_streaming_queue_lease_release(&next);
}

TEST_F(QueuePoolTest, FailedAcquisitionLeavesLeaseEmpty) {
  const hrx_queue_params_t unsupported = {
      .features = UINT64_C(1) << 63,
  };
  iree_hal_streaming_queue_lease_t lease = IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_streaming_queue_pool_acquire(pool_, &unsupported, &lease));
  EXPECT_EQ(lease.pool, nullptr);
  EXPECT_EQ(lease.slot_ordinal, UINT32_MAX);
}

}  // namespace
