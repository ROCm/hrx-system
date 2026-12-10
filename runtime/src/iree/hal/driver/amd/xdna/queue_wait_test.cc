// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstdlib>

#include "iree/hal/driver/amd/xdna/testing/queue_test_util.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

using iree::hal::amd::xdna::testing::NativeProvider;
using iree::hal::amd::xdna::testing::Outcome;
using iree::hal::amd::xdna::testing::QueueHarness;

// Holds retirement while exercising the other progress paths. Release the
// gate even if an assertion fails before the normal release point.
class BlockedWait {
 public:
  explicit BlockedWait(NativeProvider& provider) : provider_(provider) {
    provider_.BlockWait();
  }
  ~BlockedWait() { provider_.ReleaseWait(); }

 private:
  // The native dependency owns the wait gate throughout the test scope.
  NativeProvider& provider_;
};

// Complete an independent host call after the native wait enters the driver.
// Polling the shared proactor here also runs any deferred publication.
static void AwaitNativeWait(QueueHarness& harness, uint64_t host_value) {
  auto call = iree_hal_make_host_call(
      +[](void* user_data, const uint64_t[4],
          iree_hal_host_call_context_t*) -> iree_status_t {
        static_cast<NativeProvider*>(user_data)->AwaitBlockedWait();
        return iree_ok_status();
      },
      &harness.native);
  const uint64_t arguments[4] = {};
  IREE_ASSERT_OK(iree_hal_queue_host_call(
      harness.queue, {}, {1, &harness.done, &host_value}, call, arguments,
      IREE_HAL_HOST_CALL_FLAG_NONE));
  ASSERT_NO_FATAL_FAILURE(harness.PollUntilValue(harness.done, host_value));
}

TEST(XdnaQueueWaitTest, NativeWaitLeavesHostWorkAndPublicationIndependent) {
  QueueHarness harness;
  harness.native.notification_types = 0;
  harness.native.pending_capacity = 2;
  harness.native.point_stride = 17;
  ASSERT_NO_FATAL_FAILURE(harness.Initialize());
  ASSERT_NO_FATAL_FAILURE(harness.SealDeviceGroup());
  iree_hal_semaphore_t* timeline = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      harness.device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_NONE, &timeline));

  for (uint64_t burst = 0; burst < 3; ++burst) {
    const uint64_t first = burst * 3 + 1;
    {
      BlockedWait hold(harness.native);
      ASSERT_NO_FATAL_FAILURE(harness.SubmitWithWaits({}, timeline, first));
      ASSERT_NO_FATAL_FAILURE(AwaitNativeWait(harness, burst + 1));
      ASSERT_NO_FATAL_FAILURE(
          harness.SubmitAfter(timeline, first, timeline, first + 1));
      ASSERT_NO_FATAL_FAILURE(harness.PollUntilSubmitted(first + 1));
      ASSERT_NO_FATAL_FAILURE(
          harness.SubmitAfter(timeline, first + 1, timeline, first + 2));
      EXPECT_EQ(harness.native.submission_count, first + 1);
      uint64_t value = 0;
      IREE_ASSERT_OK(iree_hal_semaphore_query(timeline, &value));
      EXPECT_EQ(value, first - 1);
    }
    // The first wait retires both accepted commands. That returns the credit
    // needed to publish the third and complete the burst autonomously.
    ASSERT_NO_FATAL_FAILURE(harness.PollUntilValue(timeline, first + 2));
    EXPECT_EQ(harness.native.wait_count, (burst + 1) * 2);
  }
  EXPECT_EQ(harness.native.notification_count, 0u);
  iree_hal_semaphore_release(timeline);
}

TEST(XdnaQueueWaitTest, DirectPollCanRetireAndReuseTheSlotDuringNativeWait) {
  QueueHarness harness;
  harness.native.notification_types = 0;
  ASSERT_NO_FATAL_FAILURE(harness.Initialize());
  iree_hal_semaphore_t* timeline = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      harness.device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_NONE, &timeline));
  {
    BlockedWait hold(harness.native);
    ASSERT_NO_FATAL_FAILURE(harness.Submit(timeline));
    ASSERT_NO_FATAL_FAILURE(AwaitNativeWait(harness, 1));
    IREE_ASSERT_OK(iree_hal_semaphore_wait(
        timeline, 1, iree_immediate_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
    EXPECT_EQ(harness.native.live_memories, 1u);
    ASSERT_NO_FATAL_FAILURE(harness.SubmitWithWaits({}, timeline, 2));
    ASSERT_NO_FATAL_FAILURE(harness.PollUntilSubmitted(2));
  }
  ASSERT_NO_FATAL_FAILURE(harness.PollUntilValue(timeline, 2));
  EXPECT_EQ(harness.native.live_memories, 1u);
  iree_hal_semaphore_release(timeline);
}

TEST(XdnaQueueWaitTest, CheckedCommandFailureReleasesCapture) {
  QueueHarness harness;
  harness.native.notification_types = 0;
  harness.native.outcome = Outcome::kRetiredFailure;
  ASSERT_NO_FATAL_FAILURE(harness.Initialize());
  {
    BlockedWait hold(harness.native);
    ASSERT_NO_FATAL_FAILURE(harness.Submit());
  }
  ASSERT_NO_FATAL_FAILURE(
      harness.PollUntilValue(harness.done, 1, IREE_STATUS_DATA_LOSS));
  harness.ReleaseDevice();
  EXPECT_EQ(harness.live_memories_at_completion, 1u);
  EXPECT_EQ(harness.native.queue_destroy_count, 1u);
}

static void RunFailedPointWaitChild() {
  QueueHarness harness;
  harness.native.notification_types = 0;
  harness.native.outcome = Outcome::kRefreshFailure;
  ASSERT_NO_FATAL_FAILURE(harness.Initialize());
  {
    BlockedWait hold(harness.native);
    ASSERT_NO_FATAL_FAILURE(harness.Submit());
  }
  // The cached snapshot is still active. The failed wait cannot be retried
  // indefinitely or used as evidence that the operands have been released.
  ASSERT_NO_FATAL_FAILURE(
      harness.PollUntilValue(harness.done, 1, IREE_STATUS_INTERNAL));
  harness.ReleaseDevice();
  EXPECT_EQ(harness.live_memories_at_completion, 3u);
  EXPECT_EQ(harness.native.queue_destroy_count, 0u);
  EXPECT_EQ(harness.native.context_destroy_count, 0u);
  std::_Exit(::testing::Test::HasFailure() ? 1 : 0);
}

TEST(XdnaQueueWaitDeathTest, FailedWaitWithholdsNativeOwnership) {
  ASSERT_EXIT(RunFailedPointWaitChild(), ::testing::ExitedWithCode(0), "");
}

}  // namespace
