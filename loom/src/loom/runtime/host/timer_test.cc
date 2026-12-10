// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/host/timer.h"

#include <atomic>
#include <thread>
#include <vector>

#include "iree/async/util/proactor_pool.h"
#include "iree/base/threading/notification.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

class TimerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_notification_initialize(&notification_);
    Initialize();
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        1, nullptr, iree_async_proactor_pool_options_default(),
        iree_allocator_system(), &pool_));
    IREE_ASSERT_OK(iree_async_proactor_pool_get(pool_, 0, &proactor_));
  }

  void TearDown() override {
    IREE_EXPECT_OK(Stop());
    loom_runtime_timer_deinitialize(&timer_);
    iree_async_proactor_pool_release(pool_);
    iree_notification_deinitialize(&notification_);
  }

  static void Wake(void* user_data) {
    auto* self = static_cast<TimerTest*>(user_data);
    self->wake_count_.fetch_add(1, std::memory_order_release);
    iree_notification_post(&self->notification_, IREE_ALL_WAITERS);
  }

  void Initialize() {
    loom_runtime_timer_initialize(&timer_);
    loom_runtime_timer_set_observer(&timer_, {Wake, this});
  }

  void Configure(iree_duration_t interval) {
    loom_runtime_timer_configure(&timer_, proactor_, interval);
  }

  void AwaitWake(uint32_t previous_count) {
    for (;;) {
      const auto token = iree_notification_prepare_wait(&notification_);
      if (wake_count_.load(std::memory_order_acquire) != previous_count) {
        iree_notification_cancel_wait(&notification_);
        return;
      }
      iree_notification_commit_wait(&notification_, token, IREE_DURATION_ZERO,
                                    IREE_TIME_INFINITE_FUTURE);
    }
  }

  iree_status_t Stop() {
    iree_status_t status = iree_ok_status();
    for (;;) {
      const auto token = iree_notification_prepare_wait(&notification_);
      bool progress = false;
      bool tick = false;
      status = iree_status_join(
          status,
          loom_runtime_timer_advance(&timer_, true, true, &progress, &tick));
      EXPECT_FALSE(tick);
      if (!loom_runtime_timer_is_pending(&timer_)) {
        iree_notification_cancel_wait(&notification_);
        return status;
      }
      if (progress) {
        iree_notification_cancel_wait(&notification_);
      } else {
        iree_notification_commit_wait(&notification_, token, IREE_DURATION_ZERO,
                                      IREE_TIME_INFINITE_FUTURE);
      }
    }
  }

  // Production timer with real intrusive proactor operations.
  loom_runtime_timer_t timer_ = {};
  // Shared I/O pool, released only after reporter callback retirement.
  iree_async_proactor_pool_t* pool_ = nullptr;
  // Borrowed proactor driven by the pool's normal poll owner.
  iree_async_proactor_t* proactor_ = nullptr;
  // Outer test-owner wake, never waited on by a task worker or callback.
  iree_notification_t notification_;
  // Callback count for explicit readiness, independent of wall-clock sleeps.
  std::atomic<uint32_t> wake_count_{0};
};

struct PollOwnerGate {
  iree_notification_t notification;
  std::atomic<bool> entered{false};
  std::atomic<bool> released{false};
};

static bool PollOwnerEntered(void* arg) {
  return static_cast<PollOwnerGate*>(arg)->entered.load();
}

static bool PollOwnerReleased(void* arg) {
  return static_cast<PollOwnerGate*>(arg)->released.load();
}

static void HoldPollOwner(void* user_data, iree_async_operation_t* operation,
                          iree_status_t status,
                          iree_async_completion_flags_t flags) {
  iree_status_ignore(status);
  auto* gate = static_cast<PollOwnerGate*>(user_data);
  gate->entered.store(true);
  iree_notification_post(&gate->notification, IREE_ALL_WAITERS);
  iree_notification_await(&gate->notification, PollOwnerReleased, gate,
                          iree_infinite_timeout());
}

static void FillerRetired(void* user_data, iree_async_operation_t* operation,
                          iree_status_t status,
                          iree_async_completion_flags_t flags) {
  iree_status_ignore(status);
  static_cast<std::atomic<size_t>*>(user_data)->fetch_add(1);
}

TEST_F(TimerTest, FullSubmissionQueueDelaysTheDeadlineWithoutFailing) {
  Configure(iree_make_duration_ms(1));
  PollOwnerGate gate;
  iree_notification_initialize(&gate.notification);
  iree_async_nop_operation_t hold = {};
  iree_async_operation_initialize(&hold.base, IREE_ASYNC_OPERATION_TYPE_NOP,
                                  IREE_ASYNC_OPERATION_FLAG_NONE,
                                  HoldPollOwner, &gate);
  IREE_ASSERT_OK(iree_async_proactor_submit_one(proactor_, &hold.base));
  iree_notification_await(&gate.notification, PollOwnerEntered, &gate,
                          iree_infinite_timeout());

  std::vector<iree_async_timer_operation_t> fillers(16384);
  std::atomic<size_t> retired{0};
  size_t submitted = 0;
  bool full = false;
  for (auto& filler : fillers) {
    filler = {};
    iree_async_operation_initialize(
        &filler.base, IREE_ASYNC_OPERATION_TYPE_TIMER,
        IREE_ASYNC_OPERATION_FLAG_NONE, FillerRetired, &retired);
    filler.deadline_ns =
        iree_relative_timeout_to_deadline_ns(iree_make_duration_ms(1));
    iree_status_t status =
        iree_async_proactor_submit_one(proactor_, &filler.base);
    if (iree_status_is_resource_exhausted(status)) {
      iree_status_ignore(status);
      full = true;
      break;
    }
    IREE_EXPECT_OK(status);
    ++submitted;
  }
  EXPECT_TRUE(full);

  const uint32_t previous_count = wake_count_.load(std::memory_order_acquire);
  bool progress = false;
  bool tick = false;
  IREE_EXPECT_OK(
      loom_runtime_timer_advance(&timer_, false, true, &progress, &tick));
  EXPECT_TRUE(tick);

  gate.released.store(true);
  iree_notification_post(&gate.notification, IREE_ALL_WAITERS);
  AwaitWake(previous_count);
  IREE_EXPECT_OK(
      loom_runtime_timer_advance(&timer_, false, true, &progress, &tick));
  EXPECT_TRUE(progress);
  while (retired.load() < submitted) {
    std::this_thread::yield();
  }
  iree_notification_deinitialize(&gate.notification);
}

TEST_F(TimerTest, DisabledReportingAcceptsNoWork) {
  Configure(IREE_DURATION_ZERO);
  bool progress = false;
  bool tick = false;
  IREE_ASSERT_OK(
      loom_runtime_timer_advance(&timer_, false, true, &progress, &tick));
  EXPECT_FALSE(progress);
  EXPECT_FALSE(tick);
  EXPECT_FALSE(loom_runtime_timer_is_pending(&timer_));
  EXPECT_EQ(wake_count_.load(), 0u);
}

TEST_F(TimerTest, DeadlineProducesPeriodicTicks) {
  Configure(iree_make_duration_ms(1));
  const uint32_t previous_count = wake_count_.load(std::memory_order_acquire);
  bool progress = false;
  bool tick = false;
  IREE_ASSERT_OK(
      loom_runtime_timer_advance(&timer_, false, true, &progress, &tick));
  EXPECT_TRUE(progress);
  EXPECT_TRUE(tick);
  AwaitWake(previous_count);
  IREE_ASSERT_OK(
      loom_runtime_timer_advance(&timer_, false, true, &progress, &tick));
  EXPECT_TRUE(progress);
  EXPECT_TRUE(tick);
}

TEST_F(TimerTest, FarFutureTimerStopsWithoutWaitingForItsDeadline) {
  for (const auto interval :
       {iree_make_duration_ms(3600000), IREE_DURATION_INFINITE - 1,
        IREE_DURATION_INFINITE}) {
    SCOPED_TRACE(interval);
    Configure(interval);
    bool progress = false;
    bool tick = false;
    IREE_ASSERT_OK(
        loom_runtime_timer_advance(&timer_, false, true, &progress, &tick));
    EXPECT_GT(timer_.operation.deadline_ns, iree_time_now());
    EXPECT_TRUE(loom_runtime_timer_is_pending(&timer_));
    IREE_ASSERT_OK(Stop());
    EXPECT_FALSE(loom_runtime_timer_is_pending(&timer_));
    loom_runtime_timer_deinitialize(&timer_);
    Initialize();
  }
}

TEST_F(TimerTest, IneligibleTimerParksAndResumesWithoutStopping) {
  Configure(iree_make_duration_ms(1));
  bool progress = false;
  bool tick = false;
  IREE_ASSERT_OK(
      loom_runtime_timer_advance(&timer_, false, false, &progress, &tick));
  EXPECT_FALSE(progress);
  EXPECT_FALSE(tick);
  EXPECT_FALSE(loom_runtime_timer_is_pending(&timer_));
  for (int iteration = 0; iteration < 2; ++iteration) {
    const uint32_t before = wake_count_.load(std::memory_order_acquire);
    IREE_ASSERT_OK(
        loom_runtime_timer_advance(&timer_, false, true, &progress, &tick));
    EXPECT_TRUE(tick);
    AwaitWake(before);
    // Consume the accepted alarm without rearming. Neither observing nor
    // remaining ineligible can manufacture another callback or refresh time.
    IREE_ASSERT_OK(
        loom_runtime_timer_advance(&timer_, false, false, &progress, &tick));
    EXPECT_TRUE(progress);
    EXPECT_FALSE(tick);
    EXPECT_FALSE(loom_runtime_timer_is_pending(&timer_));
    IREE_ASSERT_OK(
        loom_runtime_timer_advance(&timer_, false, false, &progress, &tick));
    EXPECT_FALSE(progress);
    EXPECT_FALSE(tick);
  }
}

TEST_F(TimerTest, ExpiredTimerStopsWithoutRearming) {
  Configure(iree_make_duration_ms(1));
  const uint32_t previous_count = wake_count_.load(std::memory_order_acquire);
  bool progress = false;
  bool tick = false;
  IREE_ASSERT_OK(
      loom_runtime_timer_advance(&timer_, false, true, &progress, &tick));
  AwaitWake(previous_count);
  IREE_ASSERT_OK(Stop());
  EXPECT_FALSE(loom_runtime_timer_is_pending(&timer_));
}

TEST_F(TimerTest, CancellationReceiptPermitsAddressReuse) {
  for (int iteration = 0; iteration < 32; ++iteration) {
    SCOPED_TRACE(iteration);
    Configure(iteration % 2 ? 1 : iree_make_duration_ms(3600000));
    bool progress = false;
    bool tick = false;
    IREE_ASSERT_OK(
        loom_runtime_timer_advance(&timer_, false, true, &progress, &tick));
    IREE_ASSERT_OK(Stop());
    loom_runtime_timer_deinitialize(&timer_);
    Initialize();
  }
}

}  // namespace
