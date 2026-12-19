// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/async/semaphore.h"

#include <array>
#include <atomic>
#include <barrier>
#include <string>
#include <thread>
#include <vector>

#include "iree/async/frontier.h"
#include "iree/async/proactor_platform.h"
#include "iree/base/api.h"
#include "iree/base/threading/mutex.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree {
namespace {

//===----------------------------------------------------------------------===//
// Test proactor (shared by all tests in this file)
//===----------------------------------------------------------------------===//

// Returns a shared proactor for semaphore tests. Created on first use and
// released at process exit. Semaphores require a non-NULL proactor for async
// I/O integration (import_fence, export_fence).
static iree_async_proactor_t* test_proactor() {
  static iree_async_proactor_t* proactor = nullptr;
  if (!proactor) {
    IREE_CHECK_OK(iree_async_proactor_create_platform(
        iree_async_proactor_options_default(), iree_allocator_system(),
        &proactor));
    atexit([] {
      iree_async_proactor_release(proactor);
      proactor = nullptr;
    });
  }
  return proactor;
}

//===----------------------------------------------------------------------===//
// Test helpers
//===----------------------------------------------------------------------===//

// Test callback that records invocations.
struct TimepointCallback {
  std::atomic<int> call_count{0};
  std::atomic<uint64_t> last_value{0};
  iree_status_code_t last_status_code{IREE_STATUS_OK};

  static void Invoke(void* user_data,
                     iree_async_semaphore_timepoint_t* timepoint,
                     iree_status_t status) {
    auto* self = static_cast<TimepointCallback*>(user_data);
    self->call_count++;
    self->last_value = timepoint->minimum_value;
    self->last_status_code = iree_status_code(status);
    iree_status_free(status);
  }
};

//===----------------------------------------------------------------------===//
// Create / Destroy
//===----------------------------------------------------------------------===//

TEST(SemaphoreTest, CreateWithInitialValue) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 42, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));
  EXPECT_EQ(iree_async_semaphore_query(sem), 42u);
  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, CreateWithZeroInitialValue) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));
  EXPECT_EQ(iree_async_semaphore_query(sem), 0u);
  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, RetainRelease) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));
  iree_async_semaphore_retain(sem);
  iree_async_semaphore_release(sem);  // First release.
  iree_async_semaphore_release(sem);  // Second release, destroys.
}

//===----------------------------------------------------------------------===//
// Signal / Query
//===----------------------------------------------------------------------===//

TEST(SemaphoreTest, SignalAdvancesValue) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  IREE_ASSERT_OK(iree_async_semaphore_signal(sem, 5, nullptr));
  EXPECT_EQ(iree_async_semaphore_query(sem), 5u);

  IREE_ASSERT_OK(iree_async_semaphore_signal(sem, 10, nullptr));
  EXPECT_EQ(iree_async_semaphore_query(sem), 10u);

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, SignalLessThanCurrentFails) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 10, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_async_semaphore_signal(sem, 5, nullptr));

  // Value unchanged.
  EXPECT_EQ(iree_async_semaphore_query(sem), 10u);

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, SignalEqualToCurrentFails) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 10, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_async_semaphore_signal(sem, 10, nullptr));

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, SignalAfterFailurePreservesTimeline) {
  iree_async_semaphore_t* semaphore = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 10, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &semaphore));
  iree_async_semaphore_fail(
      semaphore, iree_make_status(IREE_STATUS_CANCELLED, "failed timeline"));

  IREE_EXPECT_STATUS_IS(IREE_STATUS_CANCELLED,
                        iree_async_semaphore_signal(semaphore, 11, nullptr));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_CANCELLED,
                        iree_async_semaphore_signal(semaphore, 10, nullptr));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_CANCELLED,
      iree_async_semaphore_signal_untainted(semaphore, 11, nullptr));
  EXPECT_EQ(iree_async_semaphore_query(semaphore), 10u);
  EXPECT_EQ(iree_async_semaphore_query_untainted_value(semaphore), 10u);

  iree_async_semaphore_release(semaphore);
}

TEST(SemaphoreTest, SignalLargeJump) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  IREE_ASSERT_OK(iree_async_semaphore_signal(sem, UINT64_MAX, nullptr));
  EXPECT_EQ(iree_async_semaphore_query(sem), UINT64_MAX);

  iree_async_semaphore_release(sem);
}

//===----------------------------------------------------------------------===//
// Timepoints
//===----------------------------------------------------------------------===//

TEST(SemaphoreTest, TimepointImmediatelySatisfied) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 10, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  TimepointCallback callback;
  iree_async_semaphore_timepoint_t timepoint;
  timepoint.callback = TimepointCallback::Invoke;
  timepoint.user_data = &callback;

  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem, 5, &timepoint));

  // Callback fired immediately (value 10 >= 5).
  EXPECT_EQ(callback.call_count, 1);
  EXPECT_EQ(callback.last_status_code, IREE_STATUS_OK);

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, TimepointPendsThenSatisfied) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  TimepointCallback callback;
  iree_async_semaphore_timepoint_t timepoint;
  timepoint.callback = TimepointCallback::Invoke;
  timepoint.user_data = &callback;

  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem, 10, &timepoint));

  // Not yet satisfied.
  EXPECT_EQ(callback.call_count, 0);

  // Signal to 5 — still not satisfied.
  IREE_ASSERT_OK(iree_async_semaphore_signal(sem, 5, nullptr));
  EXPECT_EQ(callback.call_count, 0);

  // Signal to 10 — now satisfied.
  IREE_ASSERT_OK(iree_async_semaphore_signal(sem, 10, nullptr));
  EXPECT_EQ(callback.call_count, 1);
  EXPECT_EQ(callback.last_status_code, IREE_STATUS_OK);

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, TimepointOvershoot) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  TimepointCallback callback;
  iree_async_semaphore_timepoint_t timepoint;
  timepoint.callback = TimepointCallback::Invoke;
  timepoint.user_data = &callback;

  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem, 10, &timepoint));
  EXPECT_EQ(callback.call_count, 0);

  // Signal to 100 — overshoots the target, still fires.
  IREE_ASSERT_OK(iree_async_semaphore_signal(sem, 100, nullptr));
  EXPECT_EQ(callback.call_count, 1);
  EXPECT_EQ(callback.last_status_code, IREE_STATUS_OK);

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, MultipleTimepoints) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  TimepointCallback cb1, cb2, cb3;
  iree_async_semaphore_timepoint_t tp1, tp2, tp3;
  tp1.callback = TimepointCallback::Invoke;
  tp1.user_data = &cb1;
  tp2.callback = TimepointCallback::Invoke;
  tp2.user_data = &cb2;
  tp3.callback = TimepointCallback::Invoke;
  tp3.user_data = &cb3;

  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem, 5, &tp1));
  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem, 10, &tp2));
  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem, 15, &tp3));

  EXPECT_EQ(cb1.call_count, 0);
  EXPECT_EQ(cb2.call_count, 0);
  EXPECT_EQ(cb3.call_count, 0);

  // Signal to 7 — only tp1 satisfied.
  IREE_ASSERT_OK(iree_async_semaphore_signal(sem, 7, nullptr));
  EXPECT_EQ(cb1.call_count, 1);
  EXPECT_EQ(cb2.call_count, 0);
  EXPECT_EQ(cb3.call_count, 0);

  // Signal to 15 — tp2 and tp3 satisfied.
  IREE_ASSERT_OK(iree_async_semaphore_signal(sem, 15, nullptr));
  EXPECT_EQ(cb1.call_count, 1);
  EXPECT_EQ(cb2.call_count, 1);
  EXPECT_EQ(cb3.call_count, 1);

  iree_async_semaphore_release(sem);
}

//===----------------------------------------------------------------------===//
// Cancel
//===----------------------------------------------------------------------===//

TEST(SemaphoreTest, CancelPendingTimepoint) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  TimepointCallback callback;
  iree_async_semaphore_timepoint_t timepoint;
  timepoint.callback = TimepointCallback::Invoke;
  timepoint.user_data = &callback;

  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem, 10, &timepoint));
  EXPECT_EQ(callback.call_count, 0);

  // Cancel before satisfaction — should succeed.
  EXPECT_TRUE(iree_async_semaphore_cancel_timepoint(sem, &timepoint));

  // Signal past the target — callback should NOT fire.
  IREE_ASSERT_OK(iree_async_semaphore_signal(sem, 100, nullptr));
  EXPECT_EQ(callback.call_count, 0);

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, CancelAlreadyFiredIsNoOp) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 10, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  TimepointCallback callback;
  iree_async_semaphore_timepoint_t timepoint;
  timepoint.callback = TimepointCallback::Invoke;
  timepoint.user_data = &callback;

  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem, 5, &timepoint));
  EXPECT_EQ(callback.call_count, 1);  // Already fired.

  // Cancel after firing — returns false (already dispatched), no crash.
  EXPECT_FALSE(iree_async_semaphore_cancel_timepoint(sem, &timepoint));

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, DoubleCancelIsSafe) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  TimepointCallback callback;
  iree_async_semaphore_timepoint_t timepoint;
  timepoint.callback = TimepointCallback::Invoke;
  timepoint.user_data = &callback;

  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem, 10, &timepoint));
  EXPECT_TRUE(iree_async_semaphore_cancel_timepoint(sem, &timepoint));
  EXPECT_FALSE(iree_async_semaphore_cancel_timepoint(sem, &timepoint));

  EXPECT_EQ(callback.call_count, 0);

  iree_async_semaphore_release(sem);
}

//===----------------------------------------------------------------------===//
// Failure
//===----------------------------------------------------------------------===//

TEST(SemaphoreTest, FailDispatchesPendingTimepoints) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  TimepointCallback cb1, cb2;
  iree_async_semaphore_timepoint_t tp1, tp2;
  tp1.callback = TimepointCallback::Invoke;
  tp1.user_data = &cb1;
  tp2.callback = TimepointCallback::Invoke;
  tp2.user_data = &cb2;

  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem, 10, &tp1));
  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem, 20, &tp2));

  EXPECT_EQ(cb1.call_count, 0);
  EXPECT_EQ(cb2.call_count, 0);

  // Fail the semaphore.
  iree_async_semaphore_fail(
      sem, iree_make_status(IREE_STATUS_ABORTED, "test failure"));

  // Both timepoints fired with failure.
  EXPECT_EQ(cb1.call_count, 1);
  EXPECT_EQ(cb1.last_status_code, IREE_STATUS_ABORTED);
  EXPECT_EQ(cb2.call_count, 1);
  EXPECT_EQ(cb2.last_status_code, IREE_STATUS_ABORTED);

  iree_async_semaphore_release(sem);
}

// Cancellation from a callback observes that ownership has already transferred
// from the pending index, including on the failure path.
TEST(SemaphoreTest, FailUnlinksTimepointsBeforeCallback) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  // Callback that checks the timepoint is unlinked when it fires.
  struct UnlinkChecker {
    std::atomic<int> call_count{0};
    std::atomic<bool> was_unlinked{true};
    static void Invoke(void* user_data,
                       iree_async_semaphore_timepoint_t* timepoint,
                       iree_status_t status) {
      auto* self = static_cast<UnlinkChecker*>(user_data);
      if (iree_async_semaphore_cancel_timepoint(timepoint->semaphore,
                                                timepoint)) {
        self->was_unlinked = false;
      }
      self->call_count++;
      iree_status_free(status);
    }
  };

  UnlinkChecker checker1, checker2;
  iree_async_semaphore_timepoint_t tp1, tp2;
  tp1.callback = UnlinkChecker::Invoke;
  tp1.user_data = &checker1;
  tp2.callback = UnlinkChecker::Invoke;
  tp2.user_data = &checker2;

  // Register two timepoints to exercise a detached callback batch.
  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem, 10, &tp1));
  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem, 20, &tp2));

  iree_async_semaphore_fail(
      sem, iree_make_status(IREE_STATUS_ABORTED, "test failure"));

  EXPECT_EQ(checker1.call_count, 1);
  EXPECT_EQ(checker2.call_count, 1);
  EXPECT_TRUE(checker1.was_unlinked);
  EXPECT_TRUE(checker2.was_unlinked);

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, FailThenAcquireTimepoint) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  // Fail first.
  iree_async_semaphore_fail(sem,
                            iree_make_status(IREE_STATUS_ABORTED, "failed"));

  // Then acquire timepoint — should fire immediately with failure.
  TimepointCallback callback;
  iree_async_semaphore_timepoint_t timepoint;
  timepoint.callback = TimepointCallback::Invoke;
  timepoint.user_data = &callback;

  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem, 10, &timepoint));
  EXPECT_EQ(callback.call_count, 1);
  EXPECT_EQ(callback.last_status_code, IREE_STATUS_ABORTED);

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, FirstFailureWins) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  // First failure.
  iree_async_semaphore_fail(sem,
                            iree_make_status(IREE_STATUS_ABORTED, "first"));

  // Second failure (should be ignored).
  iree_async_semaphore_fail(sem,
                            iree_make_status(IREE_STATUS_CANCELLED, "second"));

  // Acquire timepoint — should get the first failure status.
  TimepointCallback callback;
  iree_async_semaphore_timepoint_t timepoint;
  timepoint.callback = TimepointCallback::Invoke;
  timepoint.user_data = &callback;

  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem, 10, &timepoint));
  EXPECT_EQ(callback.last_status_code, IREE_STATUS_ABORTED);  // First failure.

  iree_async_semaphore_release(sem);
}

//===----------------------------------------------------------------------===//
// Destroy with pending timepoints
//===----------------------------------------------------------------------===//

TEST(SemaphoreTest, DestroyWithPendingTimepoints) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  TimepointCallback callback;
  iree_async_semaphore_timepoint_t timepoint;
  timepoint.callback = TimepointCallback::Invoke;
  timepoint.user_data = &callback;

  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem, 10, &timepoint));
  EXPECT_EQ(callback.call_count, 0);

  // Destroy while timepoint is pending.
  iree_async_semaphore_release(sem);

  // Callback fired with CANCELLED.
  EXPECT_EQ(callback.call_count, 1);
  EXPECT_EQ(callback.last_status_code, IREE_STATUS_CANCELLED);
}

//===----------------------------------------------------------------------===//
// Frontier tracking
//===----------------------------------------------------------------------===//

TEST(SemaphoreTest, SignalWithFrontier) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  iree_async_axis_t axis_a = iree_async_axis_make_queue(1, 0, 0, 0, 0);
  iree_async_axis_t axis_b = iree_async_axis_make_queue(1, 0, 1, 0, 0);

  iree_async_single_frontier_t position;
  iree_async_single_frontier_initialize(&position, axis_a, 10);
  const auto* frontier =
      iree_async_single_frontier_as_const_frontier(&position);
  IREE_ASSERT_OK(iree_async_semaphore_signal(sem, 1, frontier));

  IREE_ASYNC_FIXED_FRONTIER_TYPE(PairFrontier, 2);
  PairFrontier snapshot = {};
  auto* out = iree_async_fixed_frontier_as_frontier(&snapshot);
  uint8_t count = iree_async_semaphore_query_frontier(sem, 2, out);

  EXPECT_EQ(count, 1u);
  EXPECT_EQ(out->entry_count, 1u);
  EXPECT_EQ(out->entries[0].axis, axis_a);
  EXPECT_EQ(out->entries[0].epoch, 10u);

  // The second signal contributes only B. The snapshot must retain A.
  iree_async_single_frontier_initialize(&position, axis_b, 5);
  IREE_ASSERT_OK(iree_async_semaphore_signal(sem, 2, frontier));
  count = iree_async_semaphore_query_frontier(sem, 2, out);

  EXPECT_EQ(count, 2u);
  // Entries are sorted by axis.
  EXPECT_EQ(out->entries[0].axis, axis_a);
  EXPECT_EQ(out->entries[0].epoch, 10u);
  EXPECT_EQ(out->entries[1].axis, axis_b);
  EXPECT_EQ(out->entries[1].epoch, 5u);

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, FrontierMergeMaxEpoch) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  iree_async_axis_t axis = iree_async_axis_make_queue(1, 0, 0, 0, 0);

  iree_async_single_frontier_t position;
  iree_async_single_frontier_initialize(&position, axis, 10);
  const auto* frontier =
      iree_async_single_frontier_as_const_frontier(&position);
  IREE_ASSERT_OK(iree_async_semaphore_signal(sem, 1, frontier));
  iree_async_single_frontier_initialize(&position, axis, 5);
  IREE_ASSERT_OK(iree_async_semaphore_signal(sem, 2, frontier));

  iree_async_single_frontier_t snapshot = {};
  EXPECT_EQ(iree_async_semaphore_query_frontier(
                sem, 1, iree_async_single_frontier_as_frontier(&snapshot)),
            1u);
  EXPECT_EQ(snapshot.entries[0].epoch, 10u);

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, SignalWithNullFrontier) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  IREE_ASSERT_OK(iree_async_semaphore_signal(sem, 1, nullptr));

  // Frontier should be empty.
  EXPECT_EQ(iree_async_semaphore_query_frontier(sem, 0, nullptr), 0u);

  iree_async_semaphore_release(sem);
}

//===----------------------------------------------------------------------===//
// Tainting
//===----------------------------------------------------------------------===//

TEST(SemaphoreTest, InitialValueIsUntainted) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 10, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  EXPECT_EQ(iree_async_semaphore_query_untainted_value(sem), 10u);
  EXPECT_FALSE(iree_async_semaphore_is_value_tainted(sem, 10));
  EXPECT_FALSE(iree_async_semaphore_is_value_tainted(sem, 5));

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, RegularSignalDoesNotAdvanceUntainted) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  IREE_ASSERT_OK(iree_async_semaphore_signal(sem, 10, nullptr));

  // Regular signal doesn't advance untainted watermark.
  EXPECT_EQ(iree_async_semaphore_query_untainted_value(sem), 0u);
  EXPECT_TRUE(iree_async_semaphore_is_value_tainted(sem, 10));
  EXPECT_TRUE(iree_async_semaphore_is_value_tainted(sem, 1));
  EXPECT_FALSE(iree_async_semaphore_is_value_tainted(sem, 0));

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, SignalUntaintedAdvancesWatermark) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  IREE_ASSERT_OK(iree_async_semaphore_signal_untainted(sem, 10, nullptr));

  EXPECT_EQ(iree_async_semaphore_query_untainted_value(sem), 10u);
  EXPECT_FALSE(iree_async_semaphore_is_value_tainted(sem, 10));
  EXPECT_FALSE(iree_async_semaphore_is_value_tainted(sem, 5));
  EXPECT_TRUE(iree_async_semaphore_is_value_tainted(sem, 11));

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, PublishUntaintedDispatchesOnce) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  TimepointCallback callback;
  iree_async_semaphore_timepoint_t timepoint;
  timepoint.callback = TimepointCallback::Invoke;
  timepoint.user_data = &callback;
  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem, 10, &timepoint));

  IREE_ASSERT_OK(iree_async_semaphore_publish_untainted(sem, 10, nullptr));
  EXPECT_EQ(iree_async_semaphore_query(sem), 10u);
  EXPECT_EQ(iree_async_semaphore_query_untainted_value(sem), 10u);
  EXPECT_EQ(callback.call_count, 1);
  EXPECT_EQ(callback.last_status_code, IREE_STATUS_OK);

  IREE_ASSERT_OK(iree_async_semaphore_publish_untainted(sem, 10, nullptr));
  EXPECT_EQ(callback.call_count, 1);

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, LateSignalsLeaveFrontierUnchanged) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  IREE_ASSERT_OK(iree_async_semaphore_publish_untainted(sem, 10, nullptr));
  iree_async_single_frontier_t position;
  iree_async_single_frontier_initialize(
      &position, iree_async_axis_make_queue(1, 0, 0, 0, 0), 5);
  const auto* frontier =
      iree_async_single_frontier_as_const_frontier(&position);
  IREE_ASSERT_OK(iree_async_semaphore_publish_untainted(sem, 5, frontier));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_async_semaphore_signal_untainted(sem, 10, frontier));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_async_semaphore_signal(sem, 10, frontier));

  EXPECT_EQ(iree_async_semaphore_query(sem), 10u);
  EXPECT_EQ(iree_async_semaphore_query_untainted_value(sem), 10u);
  EXPECT_EQ(iree_async_semaphore_query_frontier(sem, 0, nullptr), 0u);

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, FrontierOverflowLeavesCompletionTainted) {
  iree_async_semaphore_t* semaphore = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, 1, iree_allocator_system(), &semaphore));
  const auto first = iree_async_axis_make_queue(1, 0, 0, 0, 0);
  const auto second = iree_async_axis_make_queue(1, 0, 1, 0, 0);
  iree_async_single_frontier_t position;
  iree_async_single_frontier_initialize(&position, first, 3);
  const auto* frontier =
      iree_async_single_frontier_as_const_frontier(&position);
  IREE_ASSERT_OK(iree_async_semaphore_signal_untainted(semaphore, 1, frontier));
  iree_async_single_frontier_initialize(&position, second, 8);
  IREE_ASSERT_OK(
      iree_async_semaphore_publish_untainted(semaphore, 2, frontier));

  EXPECT_EQ(iree_async_semaphore_query(semaphore), 2u);
  EXPECT_EQ(iree_async_semaphore_query_untainted_value(semaphore), 1u);
  iree_async_single_frontier_t snapshot = {};
  EXPECT_EQ(
      iree_async_semaphore_query_frontier(
          semaphore, 1, iree_async_single_frontier_as_frontier(&snapshot)),
      1u);
  EXPECT_EQ(snapshot.entries[0].axis, first);
  EXPECT_EQ(snapshot.entries[0].epoch, 3u);
  iree_async_semaphore_release(semaphore);
}

TEST(SemaphoreTest, PublishUntaintedFailedSemaphoreReturnsFailure) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  iree_async_semaphore_fail(sem,
                            iree_make_status(IREE_STATUS_ABORTED, "failed"));

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      iree_async_semaphore_publish_untainted(sem, 10, nullptr));

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, MarkTaintedAbove) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  // Advance timeline and untainted together.
  IREE_ASSERT_OK(iree_async_semaphore_signal_untainted(sem, 10, nullptr));
  EXPECT_EQ(iree_async_semaphore_query_untainted_value(sem), 10u);

  // Mark tainted above 5 (reduces the untainted watermark).
  iree_async_semaphore_mark_tainted_above(sem, 5);
  EXPECT_EQ(iree_async_semaphore_query_untainted_value(sem), 5u);

  EXPECT_FALSE(iree_async_semaphore_is_value_tainted(sem, 5));
  EXPECT_TRUE(iree_async_semaphore_is_value_tainted(sem, 6));
  EXPECT_TRUE(iree_async_semaphore_is_value_tainted(sem, 10));

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, MarkTaintedAboveOnlyDecreases) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  // Start at untainted 10.
  IREE_ASSERT_OK(iree_async_semaphore_signal_untainted(sem, 10, nullptr));

  // Try to mark tainted above 15 — should have no effect (15 > 10).
  iree_async_semaphore_mark_tainted_above(sem, 15);
  EXPECT_EQ(iree_async_semaphore_query_untainted_value(sem), 10u);

  iree_async_semaphore_release(sem);
}

//===----------------------------------------------------------------------===//
// Multi-wait
//===----------------------------------------------------------------------===//

// Observe registration and removal under the semaphore's index lock, so
// concurrency tests can order delivery without scheduler timing assumptions.
static void WaitForTimepointCount(iree_async_semaphore_t* semaphore,
                                  iree_host_size_t count) {
  bool reached = false;
  while (!reached) {
    iree_slim_mutex_lock(&semaphore->mutex);
    reached = semaphore->timepoints.count == count;
    iree_slim_mutex_unlock(&semaphore->mutex);
    if (!reached) {
      std::this_thread::yield();
    }
  }
}

TEST(MultiWaitTest, EmptyListSucceeds) {
  IREE_ASSERT_OK(iree_async_semaphore_multi_wait(
      IREE_ASYNC_WAIT_MODE_ALL, nullptr, nullptr, 0, iree_immediate_timeout(),
      IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_system()));
}

TEST(MultiWaitTest, SingleSemaphoreAlreadySatisfied) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 10, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  uint64_t value = 5;
  IREE_ASSERT_OK(iree_async_semaphore_multi_wait(
      IREE_ASYNC_WAIT_MODE_ALL, &sem, &value, 1, iree_immediate_timeout(),
      IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_system()));

  iree_async_semaphore_release(sem);
}

TEST(MultiWaitTest, SingleSemaphoreExactValue) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 10, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  uint64_t value = 10;
  IREE_ASSERT_OK(iree_async_semaphore_multi_wait(
      IREE_ASYNC_WAIT_MODE_ALL, &sem, &value, 1, iree_immediate_timeout(),
      IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_system()));

  iree_async_semaphore_release(sem);
}

TEST(MultiWaitTest, SingleSemaphoreTimesOut) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  uint64_t value = 10;
  const iree_async_wait_flags_t wait_flags[] = {
      IREE_ASYNC_WAIT_FLAG_NONE, IREE_ASYNC_WAIT_FLAG_YIELD,
      IREE_ASYNC_WAIT_FLAG_ACTIVE,
      IREE_ASYNC_WAIT_FLAG_ACTIVE | IREE_ASYNC_WAIT_FLAG_YIELD};
  for (iree_async_wait_flags_t flags : wait_flags) {
    SCOPED_TRACE(flags);
    iree_status_t status = iree_async_semaphore_multi_wait(
        IREE_ASYNC_WAIT_MODE_ALL, &sem, &value, 1, iree_make_timeout_ms(1),
        flags, iree_allocator_system());
    EXPECT_EQ(iree_status_code(status), IREE_STATUS_DEADLINE_EXCEEDED);
    iree_status_free(status);
  }

  // Expired waits must release their timepoints before returning to the caller.
  IREE_ASSERT_OK(iree_async_semaphore_signal(sem, value, nullptr));
  IREE_ASSERT_OK(iree_async_semaphore_multi_wait(
      IREE_ASYNC_WAIT_MODE_ALL, &sem, &value, 1, iree_immediate_timeout(),
      IREE_ASYNC_WAIT_FLAG_ACTIVE, iree_allocator_system()));

  iree_async_semaphore_release(sem);
}

TEST(MultiWaitTest, SingleSemaphoreImmediateTimeout) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  uint64_t value = 10;
  iree_status_t status = iree_async_semaphore_multi_wait(
      IREE_ASYNC_WAIT_MODE_ALL, &sem, &value, 1, iree_immediate_timeout(),
      IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_system());
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_DEADLINE_EXCEEDED);
  iree_status_free(status);

  iree_async_semaphore_release(sem);
}

TEST(MultiWaitTest, SingleSemaphoreImmediateTimeoutAlreadySatisfied) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 10, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  uint64_t value = 5;
  IREE_ASSERT_OK(iree_async_semaphore_multi_wait(
      IREE_ASYNC_WAIT_MODE_ALL, &sem, &value, 1, iree_immediate_timeout(),
      IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_system()));

  iree_async_semaphore_release(sem);
}

TEST(MultiWaitTest, AllModeAllAlreadySatisfied) {
  constexpr int kCount = 4;
  iree_async_semaphore_t* sems[kCount] = {};
  uint64_t values[kCount] = {5, 10, 15, 20};

  for (int i = 0; i < kCount; ++i) {
    IREE_ASSERT_OK(iree_async_semaphore_create(
        test_proactor(), values[i],
        IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY, iree_allocator_system(),
        &sems[i]));
  }

  IREE_ASSERT_OK(iree_async_semaphore_multi_wait(
      IREE_ASYNC_WAIT_MODE_ALL, sems, values, kCount, iree_immediate_timeout(),
      IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_system()));

  for (int i = 0; i < kCount; ++i) {
    iree_async_semaphore_release(sems[i]);
  }
}

TEST(MultiWaitTest, AllModeSignaledFromThread) {
  constexpr int kCount = 3;
  iree_async_semaphore_t* sems[kCount] = {};
  uint64_t values[kCount] = {10, 20, 30};

  for (int i = 0; i < kCount; ++i) {
    IREE_ASSERT_OK(iree_async_semaphore_create(
        test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
        iree_allocator_system(), &sems[i]));
  }

  // Signal all semaphores from a background thread.
  std::thread signaler([&]() {
    for (int i = 0; i < kCount; ++i) {
      IREE_ASSERT_OK(iree_async_semaphore_signal(sems[i], values[i], nullptr));
    }
  });

  IREE_ASSERT_OK(iree_async_semaphore_multi_wait(
      IREE_ASYNC_WAIT_MODE_ALL, sems, values, kCount, iree_infinite_timeout(),
      IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_system()));

  signaler.join();

  for (int i = 0; i < kCount; ++i) {
    iree_async_semaphore_release(sems[i]);
  }
}

TEST(MultiWaitTest, AnyModeFirstSatisfied) {
  constexpr int kCount = 3;
  iree_async_semaphore_t* sems[kCount] = {};
  uint64_t values[kCount] = {10, 20, 30};

  for (int i = 0; i < kCount; ++i) {
    IREE_ASSERT_OK(iree_async_semaphore_create(
        test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
        iree_allocator_system(), &sems[i]));
  }

  // Signal only the first semaphore.
  std::thread signaler([&]() {
    IREE_ASSERT_OK(iree_async_semaphore_signal(sems[0], 10, nullptr));
  });

  IREE_ASSERT_OK(iree_async_semaphore_multi_wait(
      IREE_ASYNC_WAIT_MODE_ANY, sems, values, kCount, iree_infinite_timeout(),
      IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_system()));

  signaler.join();

  for (int i = 0; i < kCount; ++i) {
    iree_async_semaphore_release(sems[i]);
  }
}

TEST(MultiWaitTest, AnyModeMiddleSatisfied) {
  constexpr int kCount = 3;
  iree_async_semaphore_t* sems[kCount] = {};
  uint64_t values[kCount] = {10, 20, 30};

  for (int i = 0; i < kCount; ++i) {
    IREE_ASSERT_OK(iree_async_semaphore_create(
        test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
        iree_allocator_system(), &sems[i]));
  }

  // Signal only the second semaphore.
  std::thread signaler([&]() {
    IREE_ASSERT_OK(iree_async_semaphore_signal(sems[1], 20, nullptr));
  });

  IREE_ASSERT_OK(iree_async_semaphore_multi_wait(
      IREE_ASYNC_WAIT_MODE_ANY, sems, values, kCount, iree_infinite_timeout(),
      IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_system()));

  signaler.join();

  for (int i = 0; i < kCount; ++i) {
    iree_async_semaphore_release(sems[i]);
  }
}

TEST(MultiWaitTest, AnyModeAlreadySatisfied) {
  constexpr int kCount = 3;
  iree_async_semaphore_t* sems[kCount] = {};
  uint64_t values[kCount] = {10, 20, 30};

  // Only the second semaphore is already satisfied.
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sems[0]));
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 100, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sems[1]));
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sems[2]));

  IREE_ASSERT_OK(iree_async_semaphore_multi_wait(
      IREE_ASYNC_WAIT_MODE_ANY, sems, values, kCount, iree_immediate_timeout(),
      IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_system()));

  for (int i = 0; i < kCount; ++i) {
    iree_async_semaphore_release(sems[i]);
  }
}

TEST(MultiWaitTest, EarlyResolutionJoinsDetachedCallback) {
  for (auto mode : {IREE_ASYNC_WAIT_MODE_ANY, IREE_ASYNC_WAIT_MODE_ALL}) {
    SCOPED_TRACE(mode);
    std::array<iree_async_semaphore_t*, 3> semaphores;
    for (auto& semaphore : semaphores) {
      IREE_ASSERT_OK(iree_async_semaphore_create(
          test_proactor(), 0, 0, iree_allocator_system(), &semaphore));
    }
    auto [delayed, trigger, pending] = semaphores;
    const uint64_t values[] = {2, 1, 1};

    // Both points on this timeline leave the index together. Pause dispatch
    // in the lower-valued callback before it reaches the waiter's storage.
    std::barrier<> gate(2);
    iree_async_semaphore_timepoint_t earlier = {
        .callback =
            [](void* user_data, iree_async_semaphore_timepoint_t*,
               iree_status_t status) {
              IREE_CHECK_OK(status);
              auto& gate = *static_cast<std::barrier<>*>(user_data);
              gate.arrive_and_wait();
              gate.arrive_and_wait();
            },
        .user_data = &gate,
    };
    IREE_ASSERT_OK(
        iree_async_semaphore_acquire_timepoint(delayed, 1, &earlier));
    std::atomic<bool> returned{false};
    iree_status_code_t result = IREE_STATUS_OK;
    std::thread waiter([&] {
      result = iree_status_consume_code(iree_async_semaphore_multi_wait(
          mode, semaphores.data(), values, semaphores.size(),
          iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE,
          iree_allocator_system()));
      returned.store(true);
    });
    WaitForTimepointCount(pending, 1);
    std::thread producer([&] {
      IREE_CHECK_OK(iree_async_semaphore_signal(delayed, 2, nullptr));
    });
    gate.arrive_and_wait();
    if (mode == IREE_ASYNC_WAIT_MODE_ANY) {
      IREE_CHECK_OK(iree_async_semaphore_signal(trigger, 1, nullptr));
    } else {
      iree_async_semaphore_fail(trigger,
                                iree_status_from_code(IREE_STATUS_ABORTED));
    }
    // Early resolution must remove pending entries before joining the batch
    // that already owns the first point. The caller cannot return yet.
    WaitForTimepointCount(pending, 0);
    EXPECT_FALSE(returned.load());
    gate.arrive_and_wait();
    producer.join();
    waiter.join();

    EXPECT_EQ(result, mode == IREE_ASYNC_WAIT_MODE_ANY ? IREE_STATUS_OK
                                                       : IREE_STATUS_ABORTED);
    for (auto* semaphore : semaphores) {
      iree_async_semaphore_release(semaphore);
    }
  }
}

TEST(MultiWaitTest, AllJoinsConcurrentBatchesOnSharedTimelines) {
  std::array<iree_async_semaphore_t*, 2> timelines;
  for (auto& timeline : timelines) {
    IREE_ASSERT_OK(iree_async_semaphore_create(
        test_proactor(), 0, 0, iree_allocator_system(), &timeline));
  }

  // Each producer detaches several points from the same wait. The last
  // callback on either producer can hand all the heap storage back.
  constexpr size_t kPointsPerTimeline = 8;
  constexpr size_t kCount = 2 * kPointsPerTimeline;
  std::array<iree_async_semaphore_t*, kCount> inputs;
  std::array<uint64_t, kCount> values;
  for (size_t i = 0; i < kCount; ++i) {
    inputs[i] = timelines[i % 2];
    values[i] = i / 2 + 1;
  }
  std::barrier<> start(2);
  auto signal_batch = [&](iree_async_semaphore_t* semaphore) {
    WaitForTimepointCount(semaphore, kPointsPerTimeline);
    start.arrive_and_wait();
    IREE_CHECK_OK(
        iree_async_semaphore_signal(semaphore, kPointsPerTimeline, nullptr));
  };
  std::thread first(signal_batch, timelines.front());
  std::thread second(signal_batch, timelines.back());
  IREE_CHECK_OK(iree_async_semaphore_multi_wait(
      IREE_ASYNC_WAIT_MODE_ALL, inputs.data(), values.data(), inputs.size(),
      iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE,
      iree_allocator_system()));
  first.join();
  second.join();
  for (auto* timeline : timelines) {
    iree_async_semaphore_release(timeline);
  }
}

TEST(MultiWaitTest, FailureAbortsWait) {
  constexpr int kCount = 2;
  iree_async_semaphore_t* sems[kCount] = {};
  uint64_t values[kCount] = {10, 10};

  for (int i = 0; i < kCount; ++i) {
    IREE_ASSERT_OK(iree_async_semaphore_create(
        test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
        iree_allocator_system(), &sems[i]));
  }

  // Fail the second semaphore from a background thread.
  std::thread fail_thread([&]() {
    iree_async_semaphore_fail(
        sems[1], iree_make_status(IREE_STATUS_INTERNAL, "gpu fault"));
  });

  iree_status_t status = iree_async_semaphore_multi_wait(
      IREE_ASYNC_WAIT_MODE_ALL, sems, values, kCount, iree_infinite_timeout(),
      IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_system());
  // multi_wait returns the actual failure code (not ABORTED) so the caller
  // knows the specific error without needing a follow-up query.
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_INTERNAL);
  iree_status_free(status);

  fail_thread.join();

  for (int i = 0; i < kCount; ++i) {
    iree_async_semaphore_release(sems[i]);
  }
}

TEST(MultiWaitTest, AlreadyFailedSemaphoreAbortsImmediately) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  iree_async_semaphore_fail(
      sem, iree_make_status(IREE_STATUS_INTERNAL, "already failed"));

  uint64_t value = 10;
  iree_status_t status = iree_async_semaphore_multi_wait(
      IREE_ASYNC_WAIT_MODE_ALL, &sem, &value, 1, iree_immediate_timeout(),
      IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_system());
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_INTERNAL);
  iree_status_free(status);

  iree_async_semaphore_release(sem);
}

TEST(MultiWaitTest, FailurePayloadOutlivesSemaphores) {
  enum class FailureTiming { kBeforePoll, kBeforeWait, kDuringWait };
  for (auto mode : {IREE_ASYNC_WAIT_MODE_ALL, IREE_ASYNC_WAIT_MODE_ANY}) {
    // Single fast path, inline multi-wait, and heap-backed multi-wait.
    for (size_t count : {1u, 2u, 9u}) {
      for (auto timing :
           {FailureTiming::kBeforePoll, FailureTiming::kBeforeWait,
            FailureTiming::kDuringWait}) {
        SCOPED_TRACE(mode);
        SCOPED_TRACE(count);
        SCOPED_TRACE(static_cast<int>(timing));
        std::vector<iree_async_semaphore_t*> semaphores(count);
        std::vector<uint64_t> values(count, 1);
        for (auto& semaphore : semaphores) {
          IREE_ASSERT_OK(iree_async_semaphore_create(
              test_proactor(), 0, 0, iree_allocator_system(), &semaphore));
        }
        iree_status_t failure = iree_status_annotate(
            iree_make_status(IREE_STATUS_UNAVAILABLE, "backing removal failed"),
            IREE_SV("while retiring accepted work"));
        const std::string expected = Status::ToString(failure);
        std::thread failer;
        if (timing == FailureTiming::kDuringWait) {
          failer = std::thread([&] {
            auto* semaphore = semaphores.back();
            WaitForTimepointCount(semaphore, 1);
            iree_async_semaphore_fail(semaphore, failure);
          });
        } else {
          iree_async_semaphore_fail(semaphores.back(), failure);
        }
        const auto timeout = timing == FailureTiming::kBeforePoll
                                 ? iree_immediate_timeout()
                                 : iree_infinite_timeout();
        iree_status_t status = iree_async_semaphore_multi_wait(
            mode, semaphores.data(), values.data(), count, timeout,
            IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_system());
        if (failer.joinable()) {
          failer.join();
        }
        for (auto* semaphore : semaphores) {
          iree_async_semaphore_release(semaphore);
        }
        EXPECT_EQ(iree_status_code(status), IREE_STATUS_UNAVAILABLE);
        EXPECT_EQ(Status::ToString(status), expected);
        iree_status_free(status);
      }
    }
  }
}

TEST(MultiWaitTest, ImmediateTimeoutPollAnyOneSatisfied) {
  constexpr int kCount = 3;
  iree_async_semaphore_t* sems[kCount] = {};
  uint64_t values[kCount] = {10, 10, 10};

  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sems[0]));
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 100, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sems[1]));
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sems[2]));

  IREE_ASSERT_OK(iree_async_semaphore_multi_wait(
      IREE_ASYNC_WAIT_MODE_ANY, sems, values, kCount, iree_immediate_timeout(),
      IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_system()));

  for (int i = 0; i < kCount; ++i) {
    iree_async_semaphore_release(sems[i]);
  }
}

TEST(MultiWaitTest, FailureOutranksSatisfiedPeerInEitherOrder) {
  for (const auto mode : {IREE_ASYNC_WAIT_MODE_ALL, IREE_ASYNC_WAIT_MODE_ANY}) {
    for (iree_host_size_t failed_index : {0u, 1u}) {
      SCOPED_TRACE(mode);
      SCOPED_TRACE(failed_index);
      std::array<iree_async_semaphore_t*, 2> semaphores = {};
      std::array<uint64_t, 2> values = {10, 10};
      for (auto& semaphore : semaphores) {
        IREE_ASSERT_OK(iree_async_semaphore_create(
            test_proactor(), 10, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
            iree_allocator_system(), &semaphore));
      }
      iree_async_semaphore_fail(
          semaphores[failed_index],
          iree_make_status(IREE_STATUS_ABORTED, "already failed"));
      for (const auto timeout :
           {iree_immediate_timeout(), iree_infinite_timeout()}) {
        IREE_EXPECT_STATUS_IS(
            IREE_STATUS_ABORTED,
            iree_async_semaphore_multi_wait(
                mode, semaphores.data(), values.data(), values.size(), timeout,
                IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_system()));
      }
      for (auto* semaphore : semaphores) {
        iree_async_semaphore_release(semaphore);
      }
    }
  }
}

TEST(MultiWaitTest, ImmediateTimeoutPollAllNoneSatisfied) {
  constexpr int kCount = 2;
  iree_async_semaphore_t* sems[kCount] = {};
  uint64_t values[kCount] = {10, 10};

  for (int i = 0; i < kCount; ++i) {
    IREE_ASSERT_OK(iree_async_semaphore_create(
        test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
        iree_allocator_system(), &sems[i]));
  }

  iree_status_t status = iree_async_semaphore_multi_wait(
      IREE_ASYNC_WAIT_MODE_ALL, sems, values, kCount, iree_immediate_timeout(),
      IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_system());
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_DEADLINE_EXCEEDED);
  iree_status_free(status);

  for (int i = 0; i < kCount; ++i) {
    iree_async_semaphore_release(sems[i]);
  }
}

TEST(MultiWaitTest, ReadySetsDoNotAllocate) {
  // Exceed inline capacity. A satisfied wait needs no callback storage, even
  // with an infinite timeout and pending peers in an ANY wait.
  constexpr int kCount = 16;
  iree_async_semaphore_t* sems[kCount] = {};
  uint64_t values[kCount] = {};

  for (int i = 0; i < kCount; ++i) {
    values[i] = 10;
    IREE_ASSERT_OK(iree_async_semaphore_create(
        test_proactor(), 10, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
        iree_allocator_system(), &sems[i]));
  }

  for (auto timeout : {iree_immediate_timeout(), iree_infinite_timeout()}) {
    IREE_EXPECT_OK(iree_async_semaphore_multi_wait(
        IREE_ASYNC_WAIT_MODE_ALL, sems, values, kCount, timeout,
        IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_null()));
  }

  // Only the suffix starting at the first pending ALL input needs storage.
  ++values[kCount - 1];
  IREE_EXPECT_STATUS_IS(IREE_STATUS_DEADLINE_EXCEEDED,
                        iree_async_semaphore_multi_wait(
                            IREE_ASYNC_WAIT_MODE_ALL, sems, values, kCount,
                            iree_make_deadline(iree_time_now()),
                            IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_null()));
  --values[kCount - 1];

  for (int i = 0; i < kCount - 1; ++i) {
    ++values[i];
  }
  IREE_EXPECT_OK(iree_async_semaphore_multi_wait(
      IREE_ASYNC_WAIT_MODE_ANY, sems, values, kCount, iree_infinite_timeout(),
      IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_null()));

  for (int i = 0; i < kCount; ++i) {
    iree_async_semaphore_release(sems[i]);
  }
}

TEST(MultiWaitTest, AllModeStaggeredSignals) {
  // Tests that ALL mode correctly waits for the last semaphore.
  constexpr int kCount = 4;
  iree_async_semaphore_t* sems[kCount] = {};
  uint64_t values[kCount] = {10, 20, 30, 40};

  for (int i = 0; i < kCount; ++i) {
    IREE_ASSERT_OK(iree_async_semaphore_create(
        test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
        iree_allocator_system(), &sems[i]));
  }

  // Signal semaphores one by one from a background thread.
  std::thread signaler([&]() {
    for (int i = 0; i < kCount; ++i) {
      IREE_ASSERT_OK(iree_async_semaphore_signal(sems[i], values[i], nullptr));
    }
  });

  IREE_ASSERT_OK(iree_async_semaphore_multi_wait(
      IREE_ASYNC_WAIT_MODE_ALL, sems, values, kCount, iree_infinite_timeout(),
      IREE_ASYNC_WAIT_FLAG_NONE, iree_allocator_system()));

  // Verify all semaphores reached their values.
  for (int i = 0; i < kCount; ++i) {
    EXPECT_GE(iree_async_semaphore_query(sems[i]), values[i]);
  }

  signaler.join();

  for (int i = 0; i < kCount; ++i) {
    iree_async_semaphore_release(sems[i]);
  }
}

//===----------------------------------------------------------------------===//
// Semaphore chaining
//===----------------------------------------------------------------------===//

// Callback that signals a different semaphore when the source fires.
// This exercises the key unlock-before-dispatch capability: callbacks can
// signal other semaphores without deadlock.
struct ChainingCallback {
  iree_async_semaphore_t* target_semaphore;
  uint64_t signal_value;
  std::atomic<int> call_count{0};

  static void Invoke(void* user_data,
                     iree_async_semaphore_timepoint_t* timepoint,
                     iree_status_t status) {
    auto* self = static_cast<ChainingCallback*>(user_data);
    self->call_count++;
    if (iree_status_is_ok(status)) {
      iree_status_t signal_status = iree_async_semaphore_signal(
          self->target_semaphore, self->signal_value, nullptr);
      iree_status_ignore(signal_status);
    }
    iree_status_free(status);
  }
};

TEST(SemaphoreTest, ChainSignalFromCallback) {
  iree_async_semaphore_t* sem_a = nullptr;
  iree_async_semaphore_t* sem_b = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem_a));
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem_b));

  // When sem_a reaches 10, signal sem_b to 20.
  ChainingCallback chain;
  chain.target_semaphore = sem_b;
  chain.signal_value = 20;

  iree_async_semaphore_timepoint_t timepoint;
  timepoint.callback = ChainingCallback::Invoke;
  timepoint.user_data = &chain;

  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem_a, 10, &timepoint));
  EXPECT_EQ(chain.call_count, 0);
  EXPECT_EQ(iree_async_semaphore_query(sem_b), 0u);

  // Signal sem_a — should trigger the chain to sem_b.
  IREE_ASSERT_OK(iree_async_semaphore_signal(sem_a, 10, nullptr));

  EXPECT_EQ(chain.call_count, 1);
  EXPECT_EQ(iree_async_semaphore_query(sem_b), 20u);

  iree_async_semaphore_release(sem_a);
  iree_async_semaphore_release(sem_b);
}

TEST(SemaphoreTest, ChainThreeSemaphores) {
  // A -> B -> C chain: A reaches 5 -> B signaled to 10 -> C signaled to 15.
  iree_async_semaphore_t* sems[3] = {};
  for (int i = 0; i < 3; ++i) {
    IREE_ASSERT_OK(iree_async_semaphore_create(
        test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
        iree_allocator_system(), &sems[i]));
  }

  // B -> C chain.
  ChainingCallback chain_bc;
  chain_bc.target_semaphore = sems[2];
  chain_bc.signal_value = 15;
  iree_async_semaphore_timepoint_t tp_bc;
  tp_bc.callback = ChainingCallback::Invoke;
  tp_bc.user_data = &chain_bc;
  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sems[1], 10, &tp_bc));

  // A -> B chain.
  ChainingCallback chain_ab;
  chain_ab.target_semaphore = sems[1];
  chain_ab.signal_value = 10;
  iree_async_semaphore_timepoint_t tp_ab;
  tp_ab.callback = ChainingCallback::Invoke;
  tp_ab.user_data = &chain_ab;
  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sems[0], 5, &tp_ab));

  // Signal A — the entire chain should propagate synchronously.
  IREE_ASSERT_OK(iree_async_semaphore_signal(sems[0], 5, nullptr));

  EXPECT_EQ(chain_ab.call_count, 1);
  EXPECT_EQ(chain_bc.call_count, 1);
  EXPECT_EQ(iree_async_semaphore_query(sems[0]), 5u);
  EXPECT_EQ(iree_async_semaphore_query(sems[1]), 10u);
  EXPECT_EQ(iree_async_semaphore_query(sems[2]), 15u);

  for (int i = 0; i < 3; ++i) {
    iree_async_semaphore_release(sems[i]);
  }
}

// Callback that conditionally signals based on a flag.
// Exercises the pipeline pattern: VAD -> maybe encoder.
struct ConditionalChainingCallback {
  iree_async_semaphore_t* target_semaphore;
  uint64_t signal_value;
  std::atomic<bool> should_signal{false};
  std::atomic<int> call_count{0};

  static void Invoke(void* user_data,
                     iree_async_semaphore_timepoint_t* timepoint,
                     iree_status_t status) {
    auto* self = static_cast<ConditionalChainingCallback*>(user_data);
    self->call_count++;
    if (iree_status_is_ok(status) && self->should_signal) {
      iree_status_t signal_status = iree_async_semaphore_signal(
          self->target_semaphore, self->signal_value, nullptr);
      iree_status_ignore(signal_status);
    }
    iree_status_free(status);
  }
};

TEST(SemaphoreTest, ConditionalChainSkipsSignal) {
  iree_async_semaphore_t* sem_a = nullptr;
  iree_async_semaphore_t* sem_b = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem_a));
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem_b));

  ConditionalChainingCallback chain;
  chain.target_semaphore = sem_b;
  chain.signal_value = 20;
  chain.should_signal = false;  // Don't signal.

  iree_async_semaphore_timepoint_t timepoint;
  timepoint.callback = ConditionalChainingCallback::Invoke;
  timepoint.user_data = &chain;

  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem_a, 10, &timepoint));
  IREE_ASSERT_OK(iree_async_semaphore_signal(sem_a, 10, nullptr));

  EXPECT_EQ(chain.call_count, 1);
  EXPECT_EQ(iree_async_semaphore_query(sem_b), 0u);  // Not signaled.

  iree_async_semaphore_release(sem_a);
  iree_async_semaphore_release(sem_b);
}

TEST(SemaphoreTest, ConditionalChainSignals) {
  iree_async_semaphore_t* sem_a = nullptr;
  iree_async_semaphore_t* sem_b = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem_a));
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem_b));

  ConditionalChainingCallback chain;
  chain.target_semaphore = sem_b;
  chain.signal_value = 20;
  chain.should_signal = true;  // Do signal.

  iree_async_semaphore_timepoint_t timepoint;
  timepoint.callback = ConditionalChainingCallback::Invoke;
  timepoint.user_data = &chain;

  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(sem_a, 10, &timepoint));
  IREE_ASSERT_OK(iree_async_semaphore_signal(sem_a, 10, nullptr));

  EXPECT_EQ(chain.call_count, 1);
  EXPECT_EQ(iree_async_semaphore_query(sem_b), 20u);  // Signaled.

  iree_async_semaphore_release(sem_a);
  iree_async_semaphore_release(sem_b);
}

//===----------------------------------------------------------------------===//
// Semaphore linking (caller-owned relay)
//===----------------------------------------------------------------------===//

TEST(LinkTest, BasicRelay) {
  iree_async_semaphore_t* source = nullptr;
  iree_async_semaphore_t* target = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &source));
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &target));

  // Link: when source reaches 10, signal target to 20.
  iree_async_semaphore_link_t link;
  IREE_ASSERT_OK(iree_async_semaphore_link(source, 10, target, 20, &link));

  // Target should still be at 0.
  EXPECT_EQ(iree_async_semaphore_query(target), 0u);

  // Signal source — target should be relayed to 20.
  IREE_ASSERT_OK(iree_async_semaphore_signal(source, 10, nullptr));
  EXPECT_EQ(iree_async_semaphore_query(target), 20u);

  iree_async_semaphore_release(source);
  iree_async_semaphore_release(target);
}

TEST(LinkTest, ImmediateRelay) {
  // Source already past the link value — link fires synchronously.
  iree_async_semaphore_t* source = nullptr;
  iree_async_semaphore_t* target = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 100, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &source));
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &target));

  iree_async_semaphore_link_t link;
  IREE_ASSERT_OK(iree_async_semaphore_link(source, 50, target, 42, &link));

  // Target should already be signaled.
  EXPECT_EQ(iree_async_semaphore_query(target), 42u);

  iree_async_semaphore_release(source);
  iree_async_semaphore_release(target);
}

TEST(LinkTest, FailurePropagation) {
  iree_async_semaphore_t* source = nullptr;
  iree_async_semaphore_t* target = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &source));
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &target));

  iree_async_semaphore_link_t link;
  IREE_ASSERT_OK(iree_async_semaphore_link(source, 10, target, 20, &link));

  // Fail source — failure should propagate to target.
  iree_async_semaphore_fail(
      source, iree_make_status(IREE_STATUS_INTERNAL, "gpu fault"));

  // Target should be failed with the same status code.
  iree_status_t target_failure = (iree_status_t)iree_atomic_load(
      &target->failure_status, iree_memory_order_acquire);
  EXPECT_EQ(iree_status_code(target_failure), IREE_STATUS_INTERNAL);

  iree_async_semaphore_release(source);
  iree_async_semaphore_release(target);
}

TEST(LinkTest, UnlinkBeforeFire) {
  iree_async_semaphore_t* source = nullptr;
  iree_async_semaphore_t* target = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &source));
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &target));

  iree_async_semaphore_link_t link;
  IREE_ASSERT_OK(iree_async_semaphore_link(source, 10, target, 20, &link));

  // Unlink before source reaches the value.
  EXPECT_TRUE(iree_async_semaphore_unlink(&link));

  // Signal source past the link value — target should NOT be signaled.
  IREE_ASSERT_OK(iree_async_semaphore_signal(source, 10, nullptr));
  EXPECT_EQ(iree_async_semaphore_query(target), 0u);

  iree_async_semaphore_release(source);
  iree_async_semaphore_release(target);
}

TEST(LinkTest, ThreeSemaphoreChain) {
  // A → B → C: when A reaches 5, B signals to 10; when B reaches 10, C
  // signals to 15. Same as ChainThreeSemaphores but with zero ceremony.
  iree_async_semaphore_t* sems[3] = {};
  for (int i = 0; i < 3; ++i) {
    IREE_ASSERT_OK(iree_async_semaphore_create(
        test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
        iree_allocator_system(), &sems[i]));
  }

  // Set up B→C first, then A→B.
  iree_async_semaphore_link_t link_bc;
  IREE_ASSERT_OK(iree_async_semaphore_link(sems[1], 10, sems[2], 15, &link_bc));

  iree_async_semaphore_link_t link_ab;
  IREE_ASSERT_OK(iree_async_semaphore_link(sems[0], 5, sems[1], 10, &link_ab));

  // Signal A — entire chain should propagate synchronously.
  IREE_ASSERT_OK(iree_async_semaphore_signal(sems[0], 5, nullptr));

  EXPECT_EQ(iree_async_semaphore_query(sems[0]), 5u);
  EXPECT_EQ(iree_async_semaphore_query(sems[1]), 10u);
  EXPECT_EQ(iree_async_semaphore_query(sems[2]), 15u);

  for (int i = 0; i < 3; ++i) {
    iree_async_semaphore_release(sems[i]);
  }
}

TEST(LinkTest, MultipleFanOut) {
  // Single source fans out to two targets.
  iree_async_semaphore_t* source = nullptr;
  iree_async_semaphore_t* target_a = nullptr;
  iree_async_semaphore_t* target_b = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &source));
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &target_a));
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &target_b));

  iree_async_semaphore_link_t link_a;
  IREE_ASSERT_OK(iree_async_semaphore_link(source, 10, target_a, 100, &link_a));

  iree_async_semaphore_link_t link_b;
  IREE_ASSERT_OK(iree_async_semaphore_link(source, 10, target_b, 200, &link_b));

  IREE_ASSERT_OK(iree_async_semaphore_signal(source, 10, nullptr));

  EXPECT_EQ(iree_async_semaphore_query(target_a), 100u);
  EXPECT_EQ(iree_async_semaphore_query(target_b), 200u);

  iree_async_semaphore_release(source);
  iree_async_semaphore_release(target_a);
  iree_async_semaphore_release(target_b);
}

TEST(LinkTest, SourceDestroyPropagatesCancelled) {
  // Destroying the source while a link is pending propagates CANCELLED
  // to the target as a failure.
  iree_async_semaphore_t* source = nullptr;
  iree_async_semaphore_t* target = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &source));
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &target));

  iree_async_semaphore_link_t link;
  IREE_ASSERT_OK(iree_async_semaphore_link(source, 10, target, 20, &link));

  // Destroy source without signaling.
  iree_async_semaphore_release(source);

  // Target should have been failed with CANCELLED.
  iree_status_t target_failure = (iree_status_t)iree_atomic_load(
      &target->failure_status, iree_memory_order_acquire);
  EXPECT_EQ(iree_status_code(target_failure), IREE_STATUS_CANCELLED);

  iree_async_semaphore_release(target);
}

TEST(LinkTest, AlreadyFailedSourcePropagatesImmediately) {
  iree_async_semaphore_t* source = nullptr;
  iree_async_semaphore_t* target = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &source));
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &target));

  // Fail source before creating the link.
  iree_async_semaphore_fail(source,
                            iree_make_status(IREE_STATUS_ABORTED, "aborted"));

  iree_async_semaphore_link_t link;
  IREE_ASSERT_OK(iree_async_semaphore_link(source, 10, target, 20, &link));

  // Target should be failed immediately.
  iree_status_t target_failure = (iree_status_t)iree_atomic_load(
      &target->failure_status, iree_memory_order_acquire);
  EXPECT_EQ(iree_status_code(target_failure), IREE_STATUS_ABORTED);

  iree_async_semaphore_release(source);
  iree_async_semaphore_release(target);
}

//===----------------------------------------------------------------------===//
// Indexed timepoint ownership
//===----------------------------------------------------------------------===//

TEST(SemaphoreTest, PendingOrderCancellationAndDuplicateValues) {
  constexpr size_t kCount = 512;
  for (uint64_t base :
       {uint64_t{0}, uint64_t{1} << 32, uint64_t{1} << 63, UINT64_MAX - 1024}) {
    for (size_t stride : {size_t{1}, size_t{511}, size_t{73}}) {
      for (uint64_t signal_step : {uint64_t{1}, uint64_t{19}}) {
        SCOPED_TRACE(::testing::Message()
                     << base << ":" << stride << ":" << signal_step);
        iree_async_semaphore_t* semaphore = nullptr;
        IREE_ASSERT_OK(iree_async_semaphore_create(
            test_proactor(), base, 0, iree_allocator_system(), &semaphore));
        std::vector<TimepointCallback> callbacks(kCount);
        std::vector<iree_async_semaphore_timepoint_t> points(kCount);
        for (size_t i = 0; i < kCount; ++i) {
          const size_t index = i * stride % kCount;
          points[index].callback = TimepointCallback::Invoke;
          points[index].user_data = &callbacks[index];
          IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(
              semaphore, base + index / 3 + 1, &points[index]));
        }
        // Mixed removals exercise both directions of heap repair. Repeated
        // cancellation must not accidentally remove a slot's new occupant.
        for (size_t i = 0; i < kCount; i += 5) {
          EXPECT_TRUE(
              iree_async_semaphore_cancel_timepoint(semaphore, &points[i]));
          EXPECT_FALSE(
              iree_async_semaphore_cancel_timepoint(semaphore, &points[i]));
        }
        for (uint64_t value = 1; value <= kCount; value += signal_step) {
          IREE_ASSERT_OK(
              iree_async_semaphore_signal(semaphore, base + value, nullptr));
          for (size_t i = 0; i < kCount; ++i) {
            const int expected = i % 5 != 0 && i / 3 + 1 <= value ? 1 : 0;
            EXPECT_EQ(callbacks[i].call_count.load(), expected);
            if (expected) {
              EXPECT_FALSE(
                  iree_async_semaphore_cancel_timepoint(semaphore, &points[i]));
            }
          }
        }
        iree_async_semaphore_release(semaphore);
      }
    }
  }
}

TEST(SemaphoreTest, WholeCallbackBatchIsDetachedBeforeAnyCallback) {
  enum class Completion { kSignal, kFailure, kDestroy };
  for (auto completion :
       {Completion::kSignal, Completion::kFailure, Completion::kDestroy}) {
    struct Batch {
      // Storage remains live through every callback and reentrant cancellation.
      std::array<iree_async_semaphore_timepoint_t, 64> points{};
      // Number of callbacks already invoked in this dispatch batch.
      size_t callbacks = 0;
      // Terminal status expected from the selected completion path.
      iree_status_code_t expected = IREE_STATUS_OK;
    } batch;
    batch.expected = completion == Completion::kSignal ? IREE_STATUS_OK
                     : completion == Completion::kFailure
                         ? IREE_STATUS_ABORTED
                         : IREE_STATUS_CANCELLED;
    iree_async_semaphore_t* semaphore = nullptr;
    IREE_ASSERT_OK(iree_async_semaphore_create(
        test_proactor(), 0, 0, iree_allocator_system(), &semaphore));
    for (auto& point : batch.points) {
      point.user_data = &batch;
      point.callback = [](void* user_data,
                          iree_async_semaphore_timepoint_t* current,
                          iree_status_t status) {
        auto& batch = *static_cast<Batch*>(user_data);
        EXPECT_EQ(iree_status_code(status), batch.expected);
        iree_status_free(status);
        if (batch.callbacks++ == 0) {
          // The rest of the batch has not been invoked yet, but its ownership
          // must already belong to dispatch. No callback blocks a signaler.
          for (auto& other : batch.points) {
            EXPECT_FALSE(iree_async_semaphore_cancel_timepoint(
                current->semaphore, &other));
          }
        }
      };
      IREE_ASSERT_OK(
          iree_async_semaphore_acquire_timepoint(semaphore, 1, &point));
    }
    if (completion == Completion::kSignal) {
      IREE_ASSERT_OK(iree_async_semaphore_signal(semaphore, 1, nullptr));
    } else if (completion == Completion::kFailure) {
      iree_async_semaphore_fail(semaphore,
                                iree_status_from_code(IREE_STATUS_ABORTED));
    }
    iree_async_semaphore_release(semaphore);
    EXPECT_EQ(batch.callbacks, batch.points.size());
  }
}

TEST(SemaphoreTest, CallbackReusesThenReleasesItsTimepoint) {
  iree_async_semaphore_t* semaphore = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, 0, iree_allocator_system(), &semaphore));
  size_t callbacks = 0;
  auto* point = new iree_async_semaphore_timepoint_t{};
  point->user_data = &callbacks;
  point->callback = [](void* user_data, iree_async_semaphore_timepoint_t* point,
                       iree_status_t status) {
    IREE_CHECK_OK(status);
    auto& callbacks = *static_cast<size_t*>(user_data);
    if (++callbacks < 128) {
      IREE_CHECK_OK(iree_async_semaphore_acquire_timepoint(
          point->semaphore, point->minimum_value + 1, point));
    } else {
      delete point;
    }
  };
  // The initial callback runs inside registration; later callbacks reuse the
  // same storage from deferred dispatch. The final callback frees it
  // immediately.
  IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(semaphore, 0, point));
  for (uint64_t value = 1; value < 128; ++value) {
    IREE_ASSERT_OK(iree_async_semaphore_signal(semaphore, value, nullptr));
  }
  EXPECT_EQ(callbacks, 128u);
  iree_async_semaphore_release(semaphore);
}

TEST(SemaphoreTest, IndexGrowthFailurePreservesPendingAndCallerOwnership) {
  struct Allocator {
    // Controlled failure at the real allocator boundary.
    bool fail = false;
    // Live allocations, including the semaphore and its shared index.
    size_t live = 0;
    static iree_status_t Control(void* self, iree_allocator_command_t command,
                                 const void* parameters, void** pointer) {
      auto& state = *static_cast<Allocator*>(self);
      if (command != IREE_ALLOCATOR_COMMAND_FREE && state.fail) {
        return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
      }
      const bool was_allocated = *pointer != nullptr;
      auto system = iree_allocator_system();
      iree_status_t status =
          system.ctl(system.self, command, parameters, pointer);
      if (iree_status_is_ok(status)) {
        if (command == IREE_ALLOCATOR_COMMAND_FREE) {
          state.live -= was_allocated;
        } else if (!was_allocated) {
          ++state.live;
        }
      }
      return status;
    }
  } allocator;
  iree_async_semaphore_t* semaphore = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, 0, {&allocator, Allocator::Control}, &semaphore));
  std::array<iree_async_semaphore_timepoint_t, 17> points{};
  TimepointCallback callback;
  for (auto& point : points) {
    point.callback = TimepointCallback::Invoke;
    point.user_data = &callback;
  }
  // Both inline-to-owned growth and realloc failure preserve the old index.
  for (size_t capacity : {size_t{4}, size_t{8}, size_t{16}}) {
    const size_t begin = capacity == 4 ? 0 : capacity / 2;
    for (size_t i = begin; i < capacity; ++i) {
      IREE_ASSERT_OK(
          iree_async_semaphore_acquire_timepoint(semaphore, i + 1, &points[i]));
    }
    allocator.fail = true;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                          iree_async_semaphore_acquire_timepoint(
                              semaphore, capacity + 1, &points[capacity]));
    EXPECT_EQ(callback.call_count.load(), 0);
    allocator.fail = false;
  }
  allocator.fail = true;
  // Admit one pending point and one inline result before rejection by the
  // full index. Neither timeline may retain the failed waiter's storage.
  iree_async_semaphore_t* peer = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(test_proactor(), 0, 0,
                                             iree_allocator_system(), &peer));
  iree_async_semaphore_t* inputs[] = {peer, semaphore, semaphore};
  const uint64_t values[] = {1, 0, 17};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      iree_async_semaphore_multi_wait(
          IREE_ASYNC_WAIT_MODE_ALL, inputs, values, IREE_ARRAYSIZE(inputs),
          iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE,
          iree_allocator_system()));
  EXPECT_EQ(peer->timepoints.count, 0u);
  IREE_ASSERT_OK(iree_async_semaphore_signal(peer, 1, nullptr));
  iree_async_semaphore_release(peer);

  // An active observer of one pending timeline needs no room in its index.
  const uint64_t target = 17;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DEADLINE_EXCEEDED,
      iree_async_semaphore_multi_wait(IREE_ASYNC_WAIT_MODE_ALL, &semaphore,
                                      &target, 1, iree_make_timeout_ns(1),
                                      IREE_ASYNC_WAIT_FLAG_ACTIVE,
                                      iree_allocator_null()));

  size_t resolve_callbacks = 0;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_async_semaphore_resolve(
                            semaphore, 17, iree_infinite_timeout(),
                            [](void* user_data, iree_status_t status) {
                              ++*static_cast<size_t*>(user_data);
                              iree_status_free(status);
                            },
                            &resolve_callbacks));
  iree_async_semaphore_link_t link;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      iree_async_semaphore_link(semaphore, 17, semaphore, 18, &link));
  EXPECT_EQ(resolve_callbacks, 0u);
  IREE_ASSERT_OK(iree_async_semaphore_signal(semaphore, 16, nullptr));
  EXPECT_EQ(callback.call_count.load(), 16);
  // Reusing retained index capacity still works while allocations are denied.
  IREE_ASSERT_OK(
      iree_async_semaphore_acquire_timepoint(semaphore, 17, &points[16]));
  IREE_ASSERT_OK(iree_async_semaphore_signal(semaphore, 17, nullptr));
  iree_async_semaphore_release(semaphore);
  EXPECT_EQ(allocator.live, 0u);
}

//===----------------------------------------------------------------------===//
// Concurrency
//===----------------------------------------------------------------------===//

TEST(SemaphoreTest, FrontierQueryAfterWaitIncludesSignal) {
  iree_async_semaphore_t* semaphore = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, 1, iree_allocator_system(), &semaphore));

  constexpr std::array kSignals = {iree_async_semaphore_signal,
                                   iree_async_semaphore_signal_untainted,
                                   iree_async_semaphore_publish_untainted};
  constexpr uint64_t kCount = 1024 * kSignals.size();
  const auto axis = iree_async_axis_make_queue(1, 0, 0, 0, 0);
  // Each timeline value carries the same queue epoch. A later signal may
  // contribute to the snapshot, but it cannot trail an observed value.
  std::thread producer([&] {
    for (uint64_t value = 1; value <= kCount; ++value) {
      iree_async_single_frontier_t frontier;
      iree_async_single_frontier_initialize(&frontier, axis, value);
      auto signal = kSignals[(value - 1) % kSignals.size()];
      IREE_CHECK_OK(
          signal(semaphore, value,
                 iree_async_single_frontier_as_const_frontier(&frontier)));
    }
  });
  for (uint64_t value = 1; value <= kCount; ++value) {
    IREE_CHECK_OK(iree_async_semaphore_multi_wait(
        IREE_ASYNC_WAIT_MODE_ALL, &semaphore, &value, 1,
        iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE,
        iree_allocator_system()));
    const uint64_t observed =
        iree_async_semaphore_query_published_value(semaphore);
    iree_async_single_frontier_t frontier = {};
    EXPECT_EQ(
        iree_async_semaphore_query_frontier(
            semaphore, 1, iree_async_single_frontier_as_frontier(&frontier)),
        1u);
    EXPECT_GE(frontier.entries[0].epoch, observed);
  }
  producer.join();
  iree_async_semaphore_release(semaphore);
}

TEST(SemaphoreTest, ConcurrentSignals) {
  iree_async_semaphore_t* sem = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      iree_allocator_system(), &sem));

  constexpr int kNumThreads = 8;
  constexpr int kSignalsPerThread = 1000;

  std::vector<std::thread> threads;
  for (int t = 0; t < kNumThreads; ++t) {
    threads.emplace_back([sem, t, kSignalsPerThread]() {
      for (int i = 0; i < kSignalsPerThread; ++i) {
        uint64_t value = t * kSignalsPerThread + i + 1;
        // Try to signal — may fail if another thread signaled higher.
        iree_status_t status = iree_async_semaphore_signal(sem, value, nullptr);
        iree_status_free(status);  // Ignore errors.
      }
    });
  }

  for (auto& thread : threads) {
    thread.join();
  }

  // Final value should be somewhere in the range, and query should work.
  uint64_t final_value = iree_async_semaphore_query(sem);
  EXPECT_GT(final_value, 0u);

  iree_async_semaphore_release(sem);
}

TEST(SemaphoreTest, ConcurrentRegistrationCancellationAndSignal) {
  iree_async_semaphore_t* semaphore = nullptr;
  IREE_ASSERT_OK(iree_async_semaphore_create(
      test_proactor(), 0, 0, iree_allocator_system(), &semaphore));
  constexpr size_t kCount = 1024;
  constexpr size_t kThreadCount = 4;
  struct Entry {
    // Callback result, read after all signal and registration threads join.
    TimepointCallback callback;
    // Stable registration storage kept live through cancellation and dispatch.
    iree_async_semaphore_timepoint_t timepoint{};
    // True if the registering thread recovered ownership before dispatch.
    bool cancelled = false;
  };
  std::vector<Entry> entries(kCount);
  std::barrier<> start(kThreadCount + 1);
  std::vector<std::thread> threads;
  for (size_t thread = 0; thread < kThreadCount; ++thread) {
    threads.emplace_back([&, thread] {
      start.arrive_and_wait();
      for (size_t i = thread; i < kCount; i += kThreadCount) {
        auto& entry = entries[i];
        entry.timepoint.callback = TimepointCallback::Invoke;
        entry.timepoint.user_data = &entry.callback;
        IREE_ASSERT_OK(iree_async_semaphore_acquire_timepoint(
            semaphore, (i * 73 % kCount) + 1, &entry.timepoint));
        if (i % 3 == 0) {
          entry.cancelled = iree_async_semaphore_cancel_timepoint(
              semaphore, &entry.timepoint);
        }
      }
    });
  }
  std::thread signaler([&] {
    start.arrive_and_wait();
    for (uint64_t value = 1; value <= kCount; ++value) {
      IREE_ASSERT_OK(iree_async_semaphore_signal(semaphore, value, nullptr));
    }
  });
  for (auto& thread : threads) {
    thread.join();
  }
  signaler.join();
  for (auto& entry : entries) {
    EXPECT_EQ(entry.callback.call_count.load(), entry.cancelled ? 0 : 1);
    EXPECT_FALSE(
        iree_async_semaphore_cancel_timepoint(semaphore, &entry.timepoint));
  }
  iree_async_semaphore_release(semaphore);
}

}  // namespace
}  // namespace iree
