// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/queue_pool.h"

#include <thread>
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
    IREE_ASSERT_OK(iree_hal_streaming_queue_pool_acquire(pool_, nullptr,
                                                         nullptr, &leases[i]));
    first_rotation[i] = iree_hal_streaming_queue_lease_queue(&leases[i]);
    ASSERT_NE(first_rotation[i], nullptr);
    for (uint32_t j = 0; j < i; ++j) {
      EXPECT_NE(first_rotation[i], first_rotation[j]);
    }
  }

  for (uint32_t i = 0; i < stable_queue_count; ++i) {
    const uint32_t lease_ordinal = stable_queue_count + i;
    IREE_ASSERT_OK(iree_hal_streaming_queue_pool_acquire(
        pool_, nullptr, nullptr, &leases[lease_ordinal]));
    EXPECT_EQ(iree_hal_streaming_queue_lease_queue(&leases[lease_ordinal]),
              first_rotation[i]);
  }

  for (auto& lease : leases) {
    iree_hal_streaming_queue_lease_release(&lease);
    EXPECT_EQ(lease.pool, nullptr);
    EXPECT_EQ(lease.slot_ordinal, UINT32_MAX);
  }
}

TEST_F(QueuePoolTest, IsolatesOnlyThroughTheAcceptedBlockingPoint) {
  const uint32_t count = StableQueueCount();
  ASSERT_GT(count, family_info_.provisioned_queue_count);
  std::vector<iree_hal_streaming_queue_lease_t> leases(
      2 * count, IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY);
  for (uint32_t i = 0; i < count; ++i) {
    IREE_ASSERT_OK(iree_hal_streaming_queue_pool_acquire(pool_, nullptr,
                                                         nullptr, &leases[i]));
  }
  EXPECT_FALSE(iree_hal_streaming_queue_lease_try_isolate(&leases[0]));
  auto& lease = leases[family_info_.provisioned_queue_count];
  hrx_stream_t stream = nullptr;
  IREE_ASSERT_OK(HRX_CALL(hrx_stream_create(
      iree_hal_streaming_queue_lease_queue(&lease), 0, &stream)));
  hrx_semaphore_t gate = nullptr;
  IREE_ASSERT_OK(HRX_CALL(hrx_semaphore_create(device_, 0, &gate)));

  // Force all other queues to share while the reservation is in flight.
  ASSERT_TRUE(iree_hal_streaming_queue_lease_try_isolate(&lease));
  std::thread acquire([&] {
    for (uint32_t i = count; i < 2 * count - 1; ++i) {
      IREE_EXPECT_OK(iree_hal_streaming_queue_pool_acquire(
          pool_, nullptr, nullptr, &leases[i]));
      EXPECT_NE(leases[i].slot_ordinal, lease.slot_ordinal);
    }
  });
  IREE_EXPECT_OK(HRX_CALL(hrx_stream_wait_on(stream, {gate, 1})));
  hrx_timeline_point_t point = {};
  IREE_EXPECT_OK(HRX_CALL(hrx_stream_get_timeline_position(stream, &point)));
  acquire.join();
  iree_hal_streaming_queue_lease_finish_isolation(&lease, point, false,
                                                  nullptr);

  // Rolling back another reservation must preserve the first wait.
  EXPECT_TRUE(iree_hal_streaming_queue_lease_try_isolate(&lease));
  iree_hal_streaming_queue_lease_finish_isolation(&lease, {}, false, nullptr);
  IREE_EXPECT_OK(iree_hal_streaming_queue_pool_acquire(pool_, nullptr, nullptr,
                                                       &leases.back()));
  EXPECT_NE(leases.back().slot_ordinal, lease.slot_ordinal);
  iree_hal_streaming_queue_lease_release(&leases.back());

  // A later ordered transition stays pending even as placement reclaims
  // the exact blocking point. No stream synchronization drives reclamation.
  IREE_EXPECT_OK(HRX_CALL(hrx_stream_wait_on(stream, {gate, 2})));
  IREE_EXPECT_OK(HRX_CALL(hrx_semaphore_signal(gate, 1)));
  IREE_EXPECT_OK(HRX_CALL(hrx_semaphore_wait(point.semaphore, point.value,
                                             UINT64_MAX, HRX_WAIT_FLAG_NONE)));
  IREE_EXPECT_OK(iree_hal_streaming_queue_pool_acquire(pool_, nullptr, nullptr,
                                                       &leases.back()));
  EXPECT_EQ(leases.back().slot_ordinal, lease.slot_ordinal);
  EXPECT_FALSE(iree_hal_streaming_queue_lease_is_isolated(&lease));
  EXPECT_FALSE(iree_hal_streaming_queue_lease_try_isolate(&lease));
  bool complete = true;
  IREE_EXPECT_OK(HRX_CALL(hrx_stream_query(stream, &complete)));
  EXPECT_FALSE(complete);
  IREE_EXPECT_OK(HRX_CALL(hrx_semaphore_signal(gate, 2)));
  hrx_stream_release(stream);
  hrx_semaphore_release(gate);
  for (auto& owner : leases) {
    iree_hal_streaming_queue_lease_release(&owner);
  }
}

TEST_F(QueuePoolTest, CanonicalizesExplicitFullResourceSelection) {
  std::vector<uint32_t> ordinals(family_info_.execution_resource_count);
  for (uint32_t i = 0; i < ordinals.size(); ++i) {
    ordinals[i] = i;
  }

  iree_hal_streaming_queue_lease_t all_resources =
      IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;
  IREE_ASSERT_OK(iree_hal_streaming_queue_pool_acquire(pool_, nullptr, nullptr,
                                                       &all_resources));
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
  IREE_ASSERT_OK(iree_hal_streaming_queue_pool_acquire(
      pool_, &explicit_full, nullptr, &explicit_resources));
  EXPECT_EQ(iree_hal_streaming_queue_lease_queue(&explicit_resources),
            expected_queue);
  iree_hal_streaming_queue_lease_release(&explicit_resources);
}

TEST_F(QueuePoolTest, ReusesReleasedCompatibleQueueWithoutGrowth) {
  iree_hal_streaming_queue_lease_t first = IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;
  IREE_ASSERT_OK(
      iree_hal_streaming_queue_pool_acquire(pool_, nullptr, nullptr, &first));
  hrx_queue_t first_queue = iree_hal_streaming_queue_lease_queue(&first);
  ASSERT_NE(first_queue, nullptr);
  iree_hal_streaming_queue_lease_release(&first);

  iree_hal_streaming_queue_lease_t second =
      IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;
  IREE_ASSERT_OK(
      iree_hal_streaming_queue_pool_acquire(pool_, nullptr, nullptr, &second));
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
  IREE_ASSERT_OK(iree_hal_streaming_queue_pool_acquire(pool_, nullptr, nullptr,
                                                       &provisioned));
  IREE_ASSERT_OK(
      iree_hal_streaming_queue_pool_acquire(pool_, nullptr, nullptr, &dynamic));
  hrx_queue_t provisioned_queue =
      iree_hal_streaming_queue_lease_queue(&provisioned);
  ASSERT_NE(provisioned_queue, iree_hal_streaming_queue_lease_queue(&dynamic));
  iree_hal_streaming_queue_lease_release(&dynamic);
  iree_hal_streaming_queue_lease_release(&provisioned);

  iree_hal_streaming_queue_lease_t next = IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;
  IREE_ASSERT_OK(
      iree_hal_streaming_queue_pool_acquire(pool_, nullptr, nullptr, &next));
  EXPECT_EQ(provisioned_queue, iree_hal_streaming_queue_lease_queue(&next));
  iree_hal_streaming_queue_lease_release(&next);
}

TEST_F(QueuePoolTest, FailedAcquisitionLeavesLeaseEmpty) {
  const hrx_queue_params_t unsupported = {
      .features = UINT64_C(1) << 63,
  };
  iree_hal_streaming_queue_lease_t lease = IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hal_streaming_queue_pool_acquire(
                            pool_, &unsupported, nullptr, &lease));
  EXPECT_EQ(lease.pool, nullptr);
  EXPECT_EQ(lease.slot_ordinal, UINT32_MAX);
}

}  // namespace
