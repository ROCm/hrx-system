// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <atomic>
#include <semaphore>
#include <utility>

#include "iree/base/threading/processor.h"
#include "iree/hal/driver/amd/gpu/completion_test.h"

namespace {

using ::iree::hal::amd::gpu::testing::CompletionTest;

class CompletionObservationTest : public CompletionTest,
                                  public ::testing::WithParamInterface<bool> {
 protected:
  void AwaitObservation() {
    // Before this fixture requests any stop, replacement, or callout, only
    // observation can publish a nonzero lifecycle state. The complete source
    // scan precedes that publication, including every passive hint snapshot.
    while (!iree_atomic_load(&completion_.state, iree_memory_order_acquire)) {
      iree_processor_yield();
    }
  }
};

TEST_P(CompletionObservationTest, PassivePublicationInterruptsObservation) {
  iree_atomic_int32_t pending_word = IREE_ATOMIC_VAR_INIT(0);
  iree_atomic_int32_t word32 = IREE_ATOMIC_VAR_INIT(0);
  iree_atomic_int64_t word64 = IREE_ATOMIC_VAR_INIT(0);
  const bool wide = GetParam();
  std::atomic<bool> pending{true};
  std::binary_semaphore retired{0};
  bool first_round = true;
  bool reported = false;
  WaitCallback outstanding = [&](amdf_status_t,
                                 iree_hal_amd_gpu_completion_wait_t* wait) {
    if (pending.load()) {
      *wait = {.address = &pending_word, .value = 0, .pending = true};
    }
    return std::exchange(first_round, false);
  };
  WaitCallback passive = [&](amdf_status_t,
                             iree_hal_amd_gpu_completion_wait_t* wait) {
    const int64_t value =
        wide ? iree_atomic_load(&word64, iree_memory_order_acquire)
             : iree_atomic_load(&word32, iree_memory_order_acquire);
    *wait = {
        .address = wide ? static_cast<const void*>(&word64)
                        : static_cast<const void*>(&word32),
        .value = value,
        .is_64_bit = wide,
    };
    if (value && !std::exchange(reported, true)) {
      retired.release();
      return true;
    }
    return false;
  };
  iree_hal_amd_gpu_completion_source_t sources[] = {Source(outstanding),
                                                    Source(passive)};
  IREE_ASSERT_OK(iree_hal_amd_gpu_completion_initialize(
      &context_, IREE_ARRAYSIZE(sources), sources, IREE_DURATION_INFINITE, {},
      iree_allocator_system(), &completion_));
  AwaitObservation();
  // The initially idle source changes after the worker has captured its hint.
  // Neither the older pending word nor a native event needs to change.
  if (wide) {
    iree_atomic_store(&word64, INT64_C(1) << 40, iree_memory_order_release);
  } else {
    iree_atomic_store(&word32, INT32_MIN, iree_memory_order_release);
  }
  retired.acquire();
  EXPECT_EQ(iree_atomic_load(&pending_word, iree_memory_order_relaxed), 0);
  EXPECT_EQ(event_.signal_count(), 0u);
  pending.store(false);
  EXPECT_EQ(iree_hal_amd_gpu_context_signal(&context_), AMDF_STATUS_OK);
  // The passive word remains installed. It cannot burn an infinite idle tail.
  event_.AwaitWaitCount(1);
  IREE_ASSERT_OK(iree_hal_amd_gpu_completion_deinitialize(&completion_));
}

TEST_P(CompletionObservationTest, HostWakeInterruptsObservation) {
  iree_atomic_int32_t word32 = IREE_ATOMIC_VAR_INIT(0);
  iree_atomic_int64_t word64 = IREE_ATOMIC_VAR_INIT(0);
  const bool wide = GetParam();
  std::atomic<bool> ready{false};
  std::binary_semaphore retired{0};
  bool first_round = true;
  WaitCallback outstanding = [&](amdf_status_t,
                                 iree_hal_amd_gpu_completion_wait_t* wait) {
    *wait = {
        .address = wide ? static_cast<const void*>(&word64)
                        : static_cast<const void*>(&word32),
        .value = 0,
        .is_64_bit = wide,
        .pending = true,
    };
    return std::exchange(first_round, false);
  };
  Callback other = [&](amdf_status_t) {
    if (ready.exchange(false)) {
      retired.release();
      return true;
    }
    return false;
  };
  iree_hal_amd_gpu_completion_source_t sources[] = {Source(outstanding),
                                                    Source(other)};
  IREE_ASSERT_OK(iree_hal_amd_gpu_completion_initialize(
      &context_, IREE_ARRAYSIZE(sources), sources, IREE_DURATION_INFINITE, {},
      iree_allocator_system(), &completion_));
  AwaitObservation();
  ready.store(true);
  EXPECT_EQ(iree_hal_amd_gpu_context_signal(&context_), AMDF_STATUS_OK);
  retired.acquire();
  EXPECT_EQ(iree_atomic_load(&word32, iree_memory_order_relaxed), 0);
  EXPECT_EQ(iree_atomic_load(&word64, iree_memory_order_relaxed), 0);
  IREE_ASSERT_OK(iree_hal_amd_gpu_completion_deinitialize(&completion_));
}

TEST_P(CompletionObservationTest, ServiceNotificationInterruptsObservation) {
  iree_atomic_int32_t word32 = IREE_ATOMIC_VAR_INIT(0);
  iree_atomic_int64_t word64 = IREE_ATOMIC_VAR_INIT(0);
  iree_atomic_int64_t notification = IREE_ATOMIC_VAR_INIT(0);
  const bool wide = GetParam();
  std::binary_semaphore servicing{0};
  bool first_round = true;
  bool service_pending = false;
  WaitCallback outstanding = [&](amdf_status_t,
                                 iree_hal_amd_gpu_completion_wait_t* wait) {
    const int64_t value =
        wide ? iree_atomic_load(&word64, iree_memory_order_acquire)
             : iree_atomic_load(&word32, iree_memory_order_acquire);
    if (value) {
      return false;
    }
    if (!service_pending &&
        iree_atomic_load(&notification, iree_memory_order_acquire)) {
      service_pending = true;
      servicing.release();
    }
    *wait = {
        .address = wide ? static_cast<const void*>(&word64)
                        : static_cast<const void*>(&word32),
        .value = 0,
        .notification_address =
            service_pending ? nullptr
                            : reinterpret_cast<const uint64_t*>(&notification),
        .is_64_bit = wide,
        .pending = true,
    };
    return std::exchange(first_round, false);
  };
  auto source = Source(outstanding);
  IREE_ASSERT_OK(iree_hal_amd_gpu_completion_initialize(
      &context_, 1, &source, IREE_DURATION_INFINITE, {},
      iree_allocator_system(), &completion_));
  AwaitObservation();
  // Firmware requests service after observation starts. Completion and the
  // host wake epoch stay unchanged, and no deadline can force a native query.
  iree_atomic_store(&notification, INT64_C(1) << 40, iree_memory_order_release);
  servicing.acquire();
  EXPECT_EQ(iree_atomic_load(&word32, iree_memory_order_relaxed), 0);
  EXPECT_EQ(iree_atomic_load(&word64, iree_memory_order_relaxed), 0);
  EXPECT_EQ(iree_atomic_load(&context_.wake_epoch, iree_memory_order_relaxed),
            0);
  EXPECT_EQ(event_.signal_count(), 0u);

  // Resumption clears the firmware request and allows execution to complete.
  iree_atomic_store(&notification, 0, iree_memory_order_release);
  if (wide) {
    iree_atomic_store(&word64, 1, iree_memory_order_release);
  } else {
    iree_atomic_store(&word32, 1, iree_memory_order_release);
  }
  event_.AwaitWaitCount(1);
  IREE_ASSERT_OK(iree_hal_amd_gpu_completion_deinitialize(&completion_));
}

TEST_F(CompletionTest, ServiceNotificationDuringSourceDrainRemainsObservable) {
  iree_atomic_int64_t completion_word = IREE_ATOMIC_VAR_INIT(0);
  iree_atomic_int64_t notification = IREE_ATOMIC_VAR_INIT(0);
  std::binary_semaphore queried{0};
  std::binary_semaphore resume{0};
  std::binary_semaphore servicing{0};
  uint32_t round = 0;
  bool reported = false;
  WaitCallout outstanding = [&](iree_hal_amd_gpu_completion_scope_t* scope,
                                iree_hal_amd_gpu_completion_wait_t* wait) {
    const int64_t request =
        iree_atomic_load(&notification, iree_memory_order_acquire);
    if (request) {
      if (!std::exchange(reported, true)) {
        servicing.release();
      }
      return false;
    }
    *wait = {
        .address = &completion_word,
        .value = 0,
        .notification_address =
            reinterpret_cast<const uint64_t*>(&notification),
        .is_64_bit = true,
        .pending = true,
    };
    const uint32_t current_round = round++;
    if (current_round == 1) {
      iree_hal_amd_gpu_completion_scope_unlock(scope);
      queried.release();
      resume.acquire();
    }
    return current_round == 0;
  };
  auto source = Source(outstanding);
  IREE_ASSERT_OK(iree_hal_amd_gpu_completion_initialize(
      &context_, 1, &source, IREE_DURATION_INFINITE, {},
      iree_allocator_system(), &completion_));
  queried.acquire();
  // Publication between the empty query and arming observation must not become
  // an already-consumed snapshot. Nonzero still requires an authoritative
  // query.
  iree_atomic_store(&notification, 1, iree_memory_order_release);
  resume.release();
  servicing.acquire();
  EXPECT_EQ(iree_atomic_load(&completion_word, iree_memory_order_relaxed), 0);
  EXPECT_EQ(event_.signal_count(), 0u);
  IREE_ASSERT_OK(iree_hal_amd_gpu_completion_deinitialize(&completion_));
}

TEST_F(CompletionTest, HostWakeDuringSourceDrainRemainsObservable) {
  iree_atomic_int32_t word = IREE_ATOMIC_VAR_INIT(0);
  std::atomic<bool> ready{false};
  std::binary_semaphore scanning{0};
  std::binary_semaphore resume{0};
  std::binary_semaphore retired{0};
  uint32_t round = 0;
  Callback other = [&](amdf_status_t) {
    if (ready.exchange(false)) {
      retired.release();
      return true;
    }
    return false;
  };
  WaitCallback outstanding = [&](amdf_status_t,
                                 iree_hal_amd_gpu_completion_wait_t* wait) {
    *wait = {.address = &word, .value = 0, .pending = true};
    const uint32_t current_round = round++;
    if (current_round == 1) {
      // The independent source has been inspected, but observation has not
      // started. A wake in this gap must survive the transition to observation.
      scanning.release();
      resume.acquire();
    }
    return current_round == 0;
  };
  iree_hal_amd_gpu_completion_source_t sources[] = {Source(other),
                                                    Source(outstanding)};
  IREE_ASSERT_OK(iree_hal_amd_gpu_completion_initialize(
      &context_, IREE_ARRAYSIZE(sources), sources, IREE_DURATION_INFINITE, {},
      iree_allocator_system(), &completion_));
  scanning.acquire();
  ready.store(true);
  EXPECT_EQ(iree_hal_amd_gpu_context_signal(&context_), AMDF_STATUS_OK);
  resume.release();
  retired.acquire();
  IREE_ASSERT_OK(iree_hal_amd_gpu_completion_deinitialize(&completion_));
}

TEST_P(CompletionObservationTest,
       ColdStartAndPostWakeEnterObservationWithoutPriorProgress) {
  iree_atomic_int32_t word32 = IREE_ATOMIC_VAR_INIT(0);
  iree_atomic_int64_t word64 = IREE_ATOMIC_VAR_INIT(0);
  const bool wide = GetParam();
  std::atomic<bool> pending{true};
  std::binary_semaphore cold_retired{0};
  std::binary_semaphore wake_retired{0};
  bool cold_reported = false;
  bool wake_reported = false;
  // Never returns true: both cold start and post-sleep wake must enter active
  // coherent observation without any prior-progress (first_round) workaround.
  WaitCallback source_cb = [&](amdf_status_t,
                               iree_hal_amd_gpu_completion_wait_t* wait) {
    if (!pending.load()) {
      return false;
    }
    const int64_t value =
        wide ? iree_atomic_load(&word64, iree_memory_order_acquire)
             : iree_atomic_load(&word32, iree_memory_order_acquire);
    if (value == 1 && !std::exchange(cold_reported, true)) {
      pending.store(false);
      cold_retired.release();
      return false;
    }
    if (value == 2 && !std::exchange(wake_reported, true)) {
      pending.store(false);
      wake_retired.release();
      return false;
    }
    *wait = {
        .address = wide ? static_cast<const void*>(&word64)
                        : static_cast<const void*>(&word32),
        .value = value,
        .is_64_bit = wide,
        .pending = true,
    };
    return false;
  };
  auto source = Source(source_cb);
  IREE_ASSERT_OK(iree_hal_amd_gpu_completion_initialize(
      &context_, 1, &source, IREE_DURATION_INFINITE, {},
      iree_allocator_system(), &completion_));
  // Cold start enters active observation directly without any native event.
  AwaitObservation();
  if (wide) {
    iree_atomic_store(&word64, 1, iree_memory_order_release);
  } else {
    iree_atomic_store(&word32, 1, iree_memory_order_release);
  }
  cold_retired.acquire();
  EXPECT_EQ(event_.signal_count(), 0u);
  // After going idle the worker parks on the native event.
  event_.AwaitWaitCount(1);

  // A post-sleep wake refreshes the spin window and re-enters observation.
  pending.store(true);
  EXPECT_EQ(iree_hal_amd_gpu_context_signal(&context_), AMDF_STATUS_OK);
  AwaitObservation();
  if (wide) {
    iree_atomic_store(&word64, 2, iree_memory_order_release);
  } else {
    iree_atomic_store(&word32, 2, iree_memory_order_release);
  }
  wake_retired.acquire();
  event_.AwaitWaitCount(2);
  IREE_ASSERT_OK(iree_hal_amd_gpu_completion_deinitialize(&completion_));
}

INSTANTIATE_TEST_SUITE_P(WordWidth, CompletionObservationTest,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "Int64" : "Int32";
                         });

}  // namespace
