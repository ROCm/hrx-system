// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/host/timer.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <mutex>

#include "iree/async/util/proactor_pool.h"
#include "iree/base/threading/notification.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

// Keeps the io_uring saturation witness bounded while remaining only a sizing
// hint on dynamically sized backends.
static constexpr size_t kProactorCapacity = 8;
static constexpr size_t kFillerLimit = kProactorCapacity * 8;

class TimerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_notification_initialize(&notification_);
    Initialize();
    iree_async_proactor_pool_options_t options =
        iree_async_proactor_pool_options_default();
    options.proactor_options.max_concurrent_operations = kProactorCapacity;
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        1, nullptr, options, iree_allocator_system(), &pool_));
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
  // Serializes the test owner with the held poll callback.
  std::mutex mutex;
  // Joins entry, release, and exit without a wall-clock deadline.
  std::condition_variable condition;
  // The poll owner has entered the callback and no longer makes progress.
  bool entered = false;
  // The test owner has permitted the callback to return.
  bool released = false;
  // The callback has finished accessing the gate storage.
  bool exited = false;
};

static void HoldPollOwner(void* user_data, iree_async_operation_t* operation,
                          iree_status_t status,
                          iree_async_completion_flags_t flags) {
  iree_status_ignore(status);
  auto* gate = static_cast<PollOwnerGate*>(user_data);
  std::unique_lock<std::mutex> lock(gate->mutex);
  gate->entered = true;
  gate->condition.notify_all();
  gate->condition.wait(lock, [&] { return gate->released; });
  gate->exited = true;
  gate->condition.notify_all();
}

static void AwaitPollOwner(PollOwnerGate* gate) {
  std::unique_lock<std::mutex> lock(gate->mutex);
  gate->condition.wait(lock, [&] { return gate->entered; });
}

static void ReleasePollOwner(PollOwnerGate* gate) {
  std::unique_lock<std::mutex> lock(gate->mutex);
  gate->released = true;
  gate->condition.notify_all();
  gate->condition.wait(lock, [&] { return gate->exited; });
}

struct FillerRetirement {
  // Serializes accepted filler retirement with the test owner.
  std::mutex mutex;
  // Joins every accepted callback without a wall-clock deadline.
  std::condition_variable condition;
  // Number of accepted filler operations whose callbacks have run.
  size_t retired = 0;
  // Number of operations accepted before the poll owner is released.
  size_t expected = 0;
};

static void FillerRetired(void* user_data, iree_async_operation_t* operation,
                          iree_status_t status,
                          iree_async_completion_flags_t flags) {
  iree_status_ignore(status);
  auto* retirement = static_cast<FillerRetirement*>(user_data);
  std::lock_guard<std::mutex> lock(retirement->mutex);
  ++retirement->retired;
  retirement->condition.notify_all();
}

TEST_F(TimerTest, FullSubmissionQueueDelaysTheDeadlineWithoutFailing) {
  Configure(iree_make_duration_ms(1));
  PollOwnerGate gate;
  iree_async_nop_operation_t hold = {};
  iree_async_operation_initialize(&hold.base, IREE_ASYNC_OPERATION_TYPE_NOP,
                                  IREE_ASYNC_OPERATION_FLAG_NONE, HoldPollOwner,
                                  &gate);
  IREE_ASSERT_OK(iree_async_proactor_submit_one(proactor_, &hold.base));
  AwaitPollOwner(&gate);

  std::array<iree_async_timer_operation_t, kFillerLimit> fillers = {};
  FillerRetirement retirement;
  iree_status_t filler_status = iree_ok_status();
  size_t submitted = 0;
  bool full = false;
  for (auto& filler : fillers) {
    iree_async_operation_initialize(
        &filler.base, IREE_ASYNC_OPERATION_TYPE_TIMER,
        IREE_ASYNC_OPERATION_FLAG_NONE, FillerRetired, &retirement);
    filler.deadline_ns = iree_time_now();
    iree_status_t status =
        iree_async_proactor_submit_one(proactor_, &filler.base);
    if (iree_status_is_resource_exhausted(status)) {
      iree_status_ignore(status);
      full = true;
      break;
    }
    if (!iree_status_is_ok(status)) {
      filler_status = status;
      break;
    }
    ++submitted;
  }

  const uint32_t previous_count = wake_count_.load(std::memory_order_acquire);
  bool progress = false;
  bool tick = false;
  iree_status_t timer_status = iree_ok_status();
  if (full) {
    timer_status =
        loom_runtime_timer_advance(&timer_, false, true, &progress, &tick);
  }
  const bool timer_accepted = iree_status_is_ok(timer_status);

  {
    std::lock_guard<std::mutex> lock(retirement.mutex);
    retirement.expected = submitted;
  }
  ReleasePollOwner(&gate);
  if (full && timer_accepted) {
    AwaitWake(previous_count);
  }
  if (submitted) {
    std::unique_lock<std::mutex> lock(retirement.mutex);
    retirement.condition.wait(
        lock, [&] { return retirement.retired == retirement.expected; });
  }

  IREE_ASSERT_OK(filler_status);
  if (!full) {
    GTEST_SKIP() << "platform proactor has no bounded native submission queue";
  }
  IREE_ASSERT_OK(timer_status);
  EXPECT_TRUE(progress);
  EXPECT_TRUE(tick);

  iree_status_t completion_status =
      loom_runtime_timer_advance(&timer_, false, false, &progress, &tick);
  IREE_EXPECT_OK(completion_status);
  EXPECT_TRUE(progress);
  EXPECT_FALSE(tick);
  EXPECT_FALSE(loom_runtime_timer_is_pending(&timer_));
}

TEST_F(TimerTest, StopBeforeArmHandoffLeavesNoDeadline) {
  Configure(IREE_DURATION_INFINITE);
  PollOwnerGate gate;
  iree_async_nop_operation_t hold = {};
  iree_async_operation_initialize(&hold.base, IREE_ASYNC_OPERATION_TYPE_NOP,
                                  IREE_ASYNC_OPERATION_FLAG_NONE, HoldPollOwner,
                                  &gate);
  IREE_ASSERT_OK(iree_async_proactor_submit_one(proactor_, &hold.base));
  AwaitPollOwner(&gate);

  bool arm_progress = false;
  bool arm_tick = false;
  iree_status_t arm_status = loom_runtime_timer_advance(
      &timer_, false, true, &arm_progress, &arm_tick);
  bool stop_progress = false;
  bool stop_tick = false;
  iree_status_t stop_request_status = loom_runtime_timer_advance(
      &timer_, true, true, &stop_progress, &stop_tick);
  iree_slim_mutex_lock(&timer_.mutex);
  const bool stop_requested = timer_.events.stop_requested;
  iree_slim_mutex_unlock(&timer_.mutex);
  const bool pending_before_release = loom_runtime_timer_is_pending(&timer_);

  ReleasePollOwner(&gate);
  iree_status_t retirement_status = Stop();

  IREE_EXPECT_OK(arm_status);
  IREE_EXPECT_OK(stop_request_status);
  IREE_EXPECT_OK(retirement_status);
  EXPECT_TRUE(arm_progress);
  EXPECT_TRUE(arm_tick);
  EXPECT_TRUE(stop_progress);
  EXPECT_FALSE(stop_tick);
  EXPECT_TRUE(stop_requested);
  EXPECT_TRUE(pending_before_release);
  EXPECT_FALSE(loom_runtime_timer_is_pending(&timer_));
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
